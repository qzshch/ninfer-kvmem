#include "models/qwen4/state/qsa_kvmem.h"

#include "core/transfer.h"

#include <algorithm>
#include <bit>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>

#ifdef __linux__
#include <sys/mman.h>
#endif

namespace ninfer::models::qwen4 {

namespace {
std::size_t env_u64(const char* name, std::size_t fallback) {
    const char* v = std::getenv(name);
    if (!v || !*v) return fallback;
    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(v, &end, 10);
    return (end && *end == '\0' && parsed > 0) ? static_cast<std::size_t>(parsed) : fallback;
}
} // namespace

QsaKvMemConfig qsa_kvmem_config_from_env() {
    QsaKvMemConfig cfg{};
    const char* en = std::getenv("NINFER_QSA_KVMEM");
    cfg.enabled    = en && std::string_view(en) != "0" && std::string_view(en) != "false";
    if (!cfg.enabled) return cfg;
    cfg.hot_vram_bytes = env_u64("NINFER_QSA_KVMEM_HOT_MIB", 768) << 20;
    cfg.host_kv_bytes  = env_u64("NINFER_QSA_KVMEM_CAPACITY_GIB", 16) << 30;
    return cfg;
}

QsaKvMem::QsaKvMem(DeviceContext& device, const QsaCacheLayout& layout, std::size_t hot_vram_bytes,
                   std::size_t host_kv_bytes)
    : device_(&device), num_layers_(layout.layers), layer_stride_(layout.pages.page_bytes),
      record_bytes_(layout.record_bytes), max_rows_(layout.tables.spec.table_rows),
      logical_pages_(layout.tables.spec.logical_page_capacity),
      bitmap_words_((logical_pages_ + 31u) / 32u),
      max_misses_(static_cast<std::uint32_t>(max_rows_) * logical_pages_),
      num_slots_(static_cast<std::uint32_t>(hot_vram_bytes / layer_stride_)),
      hot_vram_(device.device(), static_cast<std::size_t>(num_slots_) * layer_stride_),
      host_backing_(host_kv_bytes, 4096), bounce_h2d_(kBounceBytes), bounce_d2h_(kBounceBytes),
      readback_done_(device),
      host_offsets_(static_cast<std::size_t>(max_rows_) * logical_pages_, -1),
      slots_(num_slots_) {
    if (!layout.split || num_layers_ == 0 || layer_stride_ == 0)
        throw std::invalid_argument("QsaKvMem requires a split QsaCacheLayout");
    if (num_slots_ < 4)
        throw std::invalid_argument("QsaKvMem hot VRAM pool is too small");
    if (host_kv_bytes < record_bytes_)
        throw std::invalid_argument("QsaKvMem host backing is smaller than one record");
#ifdef __linux__
    (void)madvise(host_backing_.data(), host_backing_.size(), MADV_HUGEPAGE);
#endif
    // Layout of collect_dev_ / collect_host_:
    //   [0]: uint32_t miss_count (4B, padded to 256B)
    //   [256]: uint32_t used_bitmap[max_rows_ * bitmap_words_] (padded to 256B)
    //   [...]: uint32_t miss_bitmap[max_rows_ * bitmap_words_] (padded to 256B, device-only)
    //   [...]: uint32_t miss_entries[max_misses_]
    const auto align256 = [](std::size_t n) { return (n + 255u) & ~std::size_t(255u); };
    const std::size_t bmp_bytes =
        align256(static_cast<std::size_t>(max_rows_) * bitmap_words_ * sizeof(std::uint32_t));
    const std::size_t miss_bytes = align256(static_cast<std::size_t>(max_misses_) * sizeof(std::uint32_t));
    collect_dev_  = DeviceBuffer(device.device(), 256 + 2 * bmp_bytes + miss_bytes);
    collect_host_ = PinnedHostBuffer(256 + bmp_bytes + miss_bytes);

    const std::size_t max_patches = std::max<std::size_t>(4096, std::size_t(max_rows_) * logical_pages_ * 2);
    patch_dev_  = DeviceBuffer(device.device(), max_patches * sizeof(ops::QsaKvMemTablePatch));
    patch_host_ = PinnedHostBuffer(max_patches * sizeof(ops::QsaKvMemTablePatch));

    resident_map_.reserve(num_slots_ * 2);
    for (auto& s : slots_) s.refs.reserve(4);
}

void QsaKvMem::bind_tables(context::ExecutionTableStorage& kv_tables) {
    if (kv_tables.layer_count() != num_layers_)
        throw std::invalid_argument("QsaKvMem bound to KV table with mismatched layer count");
    kv_tables_ = &kv_tables;
    // Initialize all GPU per-layer KV page tables to -1 (not resident in hot VRAM).
    CudaDeviceScope scope(device_->device());
    for (std::uint32_t l = 0; l < num_layers_; ++l) {
        const auto& m = kv_tables_->matrix(l);
        CUDA_CHECK(cudaMemsetAsync(m.data, 0xFF, m.bytes(), device_->stream()));
    }
    device_->synchronize();
}

void QsaKvMem::detach_ref(HotSlot& slot, std::int32_t row, std::uint32_t logical_page) {
    for (std::size_t i = 0; i < slot.refs.size(); ++i) {
        if (slot.refs[i].first == row && slot.refs[i].second == logical_page) {
            slot.refs[i] = slot.refs.back();
            slot.refs.pop_back();
            return;
        }
    }
}

void QsaKvMem::attach_ref(HotSlot& slot, std::int32_t row, std::uint32_t logical_page) {
    for (const auto& r : slot.refs) {
        if (r.first == row && r.second == logical_page) return;
    }
    slot.refs.emplace_back(row, logical_page);
}

void QsaKvMem::apply_patches(std::uint32_t layer,
                             std::span<const ops::QsaKvMemTablePatch> patches,
                             CudaExecutionView cuda) {
    if (patches.empty()) return;
    const std::size_t cap = patch_host_.size() / sizeof(ops::QsaKvMemTablePatch);
    std::size_t offset    = 0;
    auto& mat             = kv_tables_->matrix(layer);
    const auto stride     = mat.nb[1] / static_cast<std::int64_t>(sizeof(std::int64_t));
    while (offset < patches.size()) {
        if (patch_ring_pos_ >= cap) {
            readback_done_.record(cuda.stream());
            readback_done_.synchronize();
            patch_ring_pos_ = 0;
        }
        const std::size_t n = std::min(cap - patch_ring_pos_, patches.size() - offset);
        const std::size_t byte_off = patch_ring_pos_ * sizeof(ops::QsaKvMemTablePatch);
        const std::size_t bytes    = n * sizeof(ops::QsaKvMemTablePatch);
        std::memcpy(static_cast<std::byte*>(patch_host_.data()) + byte_off,
                    patches.data() + offset, bytes);
        copy_bytes_async(patch_dev_.span().subspan(byte_off, bytes),
                         patch_host_.span().subspan(byte_off, bytes), cuda);
        ops::qsa_kvmem_patch_table(
            static_cast<std::int64_t*>(mat.data), stride,
            reinterpret_cast<const ops::QsaKvMemTablePatch*>(
                static_cast<const std::byte*>(patch_dev_.data()) + byte_off),
            static_cast<std::uint32_t>(n), cuda);
        patch_ring_pos_ += n;
        offset += n;
    }
}

void QsaKvMem::flush_d2h_batch(std::span<const PendingCopy> items, CudaExecutionView cuda) {
    if (items.empty()) return;
    const std::size_t max_per_wave = std::max<std::size_t>(1, bounce_d2h_.size() / layer_stride_);
    std::size_t pos                = 0;
    while (pos < items.size()) {
        const std::size_t n = std::min(max_per_wave, items.size() - pos);
        for (std::size_t i = 0; i < n; ++i) {
            const auto& it = items[pos + i];
            copy_bytes_async(
                bounce_d2h_.span().subspan(i * layer_stride_, layer_stride_),
                hot_vram_.span().subspan(static_cast<std::size_t>(slot_byte_offset(it.slot_idx)),
                                         layer_stride_),
                cuda);
        }
        readback_done_.record(cuda.stream());
        readback_done_.synchronize();
        const auto* base = static_cast<const std::byte*>(bounce_d2h_.data());
        for (std::size_t i = 0; i < n; ++i) {
            const auto& it = items[pos + i];
            std::memcpy(host_layer_ptr(it.host_offset, it.layer), base + i * layer_stride_,
                        layer_stride_);
        }
        stats_.dirty_writebacks += n;
        stats_.d2h_bytes += n * layer_stride_;
        pos += n;
    }
}

void QsaKvMem::flush_h2d_batch(std::span<const PendingCopy> items, CudaExecutionView cuda) {
    if (items.empty()) return;
    const std::size_t max_per_wave = std::max<std::size_t>(1, bounce_h2d_.size() / layer_stride_);
    std::size_t pos                = 0;
    while (pos < items.size()) {
        if (pos > 0) {
            // Wait for previous wave's H2D DMA before reusing bounce_h2d_.
            readback_done_.record(cuda.stream());
            readback_done_.synchronize();
        }
        const std::size_t n = std::min(max_per_wave, items.size() - pos);
        auto* base          = static_cast<std::byte*>(bounce_h2d_.data());
        for (std::size_t i = 0; i < n; ++i) {
            const auto& it = items[pos + i];
            std::memcpy(base + i * layer_stride_, host_layer_ptr(it.host_offset, it.layer),
                        layer_stride_);
        }
        for (std::size_t i = 0; i < n; ++i) {
            const auto& it = items[pos + i];
            copy_bytes_async(
                hot_vram_.span().subspan(static_cast<std::size_t>(slot_byte_offset(it.slot_idx)),
                                         layer_stride_),
                bounce_h2d_.span().subspan(i * layer_stride_, layer_stride_), cuda);
        }
        stats_.h2d_bytes += n * layer_stride_;
        pos += n;
    }
    // Synchronize final wave before returning if another call might touch bounce_h2d_ immediately
    // on the CPU (next layer's materialize/prepare_write runs synchronously on CPU right after!).
    readback_done_.record(cuda.stream());
    readback_done_.synchronize();
}

std::uint32_t QsaKvMem::acquire_slot(
    std::uint32_t active_layer, std::vector<PendingCopy>& dirty_d2h,
    std::vector<std::vector<ops::QsaKvMemTablePatch>>& evict_patches) {
    // CLOCK sweep over unified hot pool; never evicts active_layer slots pinned in current_epoch_.
    std::uint32_t scanned = 0;
    const std::uint32_t limit = num_slots_ * 2 + 1;
    while (scanned < limit) {
        const std::uint32_t idx = clock_hand_;
        clock_hand_             = (clock_hand_ + 1) % num_slots_;
        ++scanned;
        auto& slot = slots_[idx];
        if (slot.host_offset < 0) return idx; // Free slot!
        if (slot.layer == active_layer && slot.pin_epoch == current_epoch_) continue;
        if (slot.ref_bit) {
            slot.ref_bit = false;
            continue;
        }
        // Evict this slot.
        if (slot.dirty) {
            dirty_d2h.push_back({idx, slot.layer, slot.host_offset});
            slot.dirty = false;
        }
        for (const auto& [r, p] : slot.refs) {
            evict_patches[slot.layer].push_back({r, p, -1});
        }
        slot.refs.clear();
        resident_map_.erase(make_key(slot.layer, slot.host_offset));
        slot.host_offset = -1;
        slot.layer       = UINT32_MAX;
        ++stats_.evictions;
        return idx;
    }
    throw std::runtime_error("QsaKvMem: all hot VRAM slots are pinned in the current step");
}

void QsaKvMem::on_mapping_update(std::int32_t row, std::uint32_t logical_begin,
                                 std::span<const std::int64_t> offsets,
                                 CudaExecutionView execution) {
    if (row < 0 || row >= max_rows_ || logical_begin > logical_pages_ ||
        offsets.size() > logical_pages_ - logical_begin) {
        throw std::out_of_range("QsaKvMem::on_mapping_update exceeds table bounds");
    }
    std::vector<std::vector<ops::QsaKvMemTablePatch>> patches(num_layers_);
    for (std::size_t i = 0; i < offsets.size(); ++i) {
        const std::uint32_t p    = logical_begin + static_cast<std::uint32_t>(i);
        const std::size_t idx    = static_cast<std::size_t>(row) * logical_pages_ + p;
        const std::int64_t old_o = host_offsets_[idx];
        const std::int64_t new_o = offsets[i];
        if (new_o >= 0 && static_cast<std::uint64_t>(new_o) > host_backing_.size() - record_bytes_) {
            throw std::out_of_range("QsaKvMem::on_mapping_update offset exceeds host backing");
        }
        if (old_o == new_o) continue;
        host_offsets_[idx] = new_o;
        for (std::uint32_t l = 0; l < num_layers_; ++l) {
            if (old_o >= 0) {
                if (const auto it = resident_map_.find(make_key(l, old_o));
                    it != resident_map_.end()) {
                    detach_ref(slots_[it->second], row, p);
                }
            }
            if (new_o >= 0) {
                if (const auto it = resident_map_.find(make_key(l, new_o));
                    it != resident_map_.end()) {
                    attach_ref(slots_[it->second], row, p);
                    patches[l].push_back({row, p, slot_byte_offset(it->second)});
                } else {
                    patches[l].push_back({row, p, -1});
                }
            } else {
                patches[l].push_back({row, p, -1});
            }
        }
    }
    for (std::uint32_t l = 0; l < num_layers_; ++l) {
        if (!patches[l].empty()) apply_patches(l, patches[l], execution);
    }
}

void QsaKvMem::flush_host_range(std::int64_t offset, std::size_t bytes,
                                CudaExecutionView execution) {
    if (bytes == 0 || offset < 0) return;
    const std::int64_t end = offset + static_cast<std::int64_t>(bytes);
    std::vector<PendingCopy> dirty_d2h;
    for (std::uint32_t idx = 0; idx < num_slots_; ++idx) {
        auto& s = slots_[idx];
        if (s.host_offset >= 0 && s.dirty && s.host_offset < end &&
            s.host_offset + static_cast<std::int64_t>(record_bytes_) > offset) {
            dirty_d2h.push_back({idx, s.layer, s.host_offset});
            s.dirty = false;
        }
    }
    if (!dirty_d2h.empty()) flush_d2h_batch(dirty_d2h, execution);
}

void QsaKvMem::invalidate_host_range(std::int64_t offset, std::size_t bytes,
                                     CudaExecutionView execution) {
    if (bytes == 0 || offset < 0) return;
    const std::int64_t end = offset + static_cast<std::int64_t>(bytes);
    std::vector<std::vector<ops::QsaKvMemTablePatch>> patches(num_layers_);
    for (std::uint32_t idx = 0; idx < num_slots_; ++idx) {
        auto& s = slots_[idx];
        if (s.host_offset >= 0 && s.host_offset < end &&
            s.host_offset + static_cast<std::int64_t>(record_bytes_) > offset) {
            for (const auto& [r, p] : s.refs) patches[s.layer].push_back({r, p, -1});
            s.refs.clear();
            resident_map_.erase(make_key(s.layer, s.host_offset));
            s.host_offset = -1;
            s.layer       = UINT32_MAX;
            s.dirty       = false;
            s.ref_bit     = false;
        }
    }
    for (std::uint32_t l = 0; l < num_layers_; ++l) {
        if (!patches[l].empty()) apply_patches(l, patches[l], execution);
    }
}

void QsaKvMem::on_host_copy(std::int64_t dst_offset, std::int64_t src_offset, std::size_t bytes,
                            CudaExecutionView execution) {
    if (bytes == 0 || dst_offset == src_offset) return;
    flush_host_range(src_offset, bytes, execution);
    invalidate_host_range(dst_offset, bytes, execution);
    auto* base = static_cast<std::byte*>(host_backing_.data());
    std::memmove(base + dst_offset, base + src_offset, bytes);
}

void QsaKvMem::prepare_write_pages(std::uint32_t layer, std::span<const QsaWriteWindow> windows,
                                   CudaExecutionView cuda) {
    ++current_epoch_;
    std::vector<PendingCopy> dirty_d2h;
    std::vector<PendingCopy> load_h2d;
    std::vector<std::vector<ops::QsaKvMemTablePatch>> patches(num_layers_);

    // First pass: pin any already-resident write pages so we never evict a sibling write page!
    for (const auto& w : windows) {
        if (w.table_row < 0 || w.table_row >= max_rows_ || w.pos_end <= w.pos_begin) continue;
        const std::uint32_t p_first = w.pos_begin / 64u;
        const std::uint32_t p_last  = (w.pos_end - 1u) / 64u;
        for (std::uint32_t p = p_first; p <= p_last; ++p) {
            const std::int64_t host_off =
                host_offsets_[static_cast<std::size_t>(w.table_row) * logical_pages_ + p];
            if (host_off < 0) continue;
            if (const auto it = resident_map_.find(make_key(layer, host_off));
                it != resident_map_.end()) {
                auto& slot     = slots_[it->second];
                slot.pin_epoch = current_epoch_;
                slot.ref_bit   = true;
                slot.dirty     = true;
            }
        }
    }

    // Second pass: allocate slots for missing write pages (loading partial pages if pos_begin%64 != 0).
    for (const auto& w : windows) {
        if (w.table_row < 0 || w.table_row >= max_rows_ || w.pos_end <= w.pos_begin) continue;
        const std::uint32_t p_first = w.pos_begin / 64u;
        const std::uint32_t p_last  = (w.pos_end - 1u) / 64u;
        for (std::uint32_t p = p_first; p <= p_last; ++p) {
            const std::int64_t host_off =
                host_offsets_[static_cast<std::size_t>(w.table_row) * logical_pages_ + p];
            if (host_off < 0)
                throw std::logic_error("QsaKvMem::prepare_write_pages: unmapped logical page");
            const auto key = make_key(layer, host_off);
            if (const auto it = resident_map_.find(key); it != resident_map_.end()) {
                auto& slot     = slots_[it->second];
                slot.pin_epoch = current_epoch_;
                slot.ref_bit   = true;
                slot.dirty     = true;
                attach_ref(slot, w.table_row, p);
                patches[layer].push_back({w.table_row, p, slot_byte_offset(it->second)});
                continue;
            }
            const std::uint32_t slot_idx = acquire_slot(layer, dirty_d2h, patches);
            auto& slot                   = slots_[slot_idx];
            slot.host_offset             = host_off;
            slot.layer                   = layer;
            slot.pin_epoch               = current_epoch_;
            slot.ref_bit                 = true;
            slot.dirty                   = true;
            attach_ref(slot, w.table_row, p);
            resident_map_.emplace(key, slot_idx);
            patches[layer].push_back({w.table_row, p, slot_byte_offset(slot_idx)});
            // Partial page continuation: preserve existing columns [0 .. pos_begin%64 - 1] from Host.
            if (p == p_first && (w.pos_begin % 64u) != 0u) {
                load_h2d.push_back({slot_idx, layer, host_off});
                ++stats_.write_page_loads;
            }
        }
    }

    if (!dirty_d2h.empty()) flush_d2h_batch(dirty_d2h, cuda);
    if (!load_h2d.empty()) flush_h2d_batch(load_h2d, cuda);
    for (std::uint32_t l = 0; l < num_layers_; ++l) {
        if (!patches[l].empty()) apply_patches(l, patches[l], cuda);
    }
}

void QsaKvMem::materialize(std::uint32_t layer, const ops::QsaBlockSelection& selection,
                           const ops::QsaBatchView& batch, CudaExecutionView cuda) {
    ops::QsaKvMemCollectArgs args{};
    args.block_ids     = static_cast<const std::int32_t*>(selection.block_ids.data);
    args.block_counts  = static_cast<const std::int32_t*>(selection.block_counts.data);
    args.table_rows    = static_cast<const std::int32_t*>(batch.table_rows.data);
    args.valid_columns = static_cast<const std::int32_t*>(batch.valid_columns.data);
    args.token_to_seq  = nullptr;
    args.budget        = selection.block_ids.ne[0];
    args.tokens        = selection.block_ids.ne[1];
    args.batch         = selection.block_ids.ne[2];
    materialize_impl(layer, args, cuda);
}

void QsaKvMem::materialize_ragged(std::uint32_t layer, const ops::QsaBlockSelection& selection,
                                  const ops::RaggedSequenceView& ragged, const Tensor& table_rows,
                                  CudaExecutionView cuda) {
    ops::QsaKvMemCollectArgs args{};
    args.block_ids     = static_cast<const std::int32_t*>(selection.block_ids.data);
    args.block_counts  = static_cast<const std::int32_t*>(selection.block_counts.data);
    args.table_rows    = static_cast<const std::int32_t*>(table_rows.data);
    args.valid_columns = nullptr;
    args.token_to_seq  = static_cast<const std::int32_t*>(ragged.token_to_seq.data);
    args.budget        = selection.block_ids.ne[0];
    args.tokens        = ragged.total_tokens();
    args.batch         = 1;
    materialize_impl(layer, args, cuda);
}

void QsaKvMem::materialize_impl(std::uint32_t layer, const ops::QsaKvMemCollectArgs& base_args,
                                CudaExecutionView cuda) {
    ++stats_.materialize_calls;
    const auto align256 = [](std::size_t n) { return (n + 255u) & ~std::size_t(255u); };
    const std::size_t bmp_bytes =
        align256(static_cast<std::size_t>(max_rows_) * bitmap_words_ * sizeof(std::uint32_t));
    auto* dev_base = static_cast<std::byte*>(collect_dev_.data());
    auto* hst_base = static_cast<std::byte*>(collect_host_.data());

    // Zero miss_count + used_bitmap + miss_bitmap on device in one small memset (~6 KiB).
    CUDA_CHECK(cudaMemsetAsync(dev_base, 0, 256 + 2 * bmp_bytes, cuda.stream()));

    auto& mat = kv_tables_->matrix(layer);
    ops::QsaKvMemCollectArgs args = base_args;
    args.page_offsets  = static_cast<const std::int64_t*>(mat.data);
    args.max_rows      = max_rows_;
    args.logical_pages = static_cast<std::int32_t>(logical_pages_);
    args.table_stride  = mat.nb[1] / static_cast<std::int64_t>(sizeof(std::int64_t));
    args.miss_count    = reinterpret_cast<std::uint32_t*>(dev_base);
    args.used_bitmap   = reinterpret_cast<std::uint32_t*>(dev_base + 256);
    args.miss_bitmap   = reinterpret_cast<std::uint32_t*>(dev_base + 256 + bmp_bytes);
    args.miss_entries  = reinterpret_cast<std::uint32_t*>(dev_base + 256 + 2 * bmp_bytes);
    args.max_misses    = max_misses_;

    ops::qsa_kvmem_collect_missing(args, cuda);

    // Copy miss_count + used_bitmap + first 256 miss_entries in ONE small D2H (~4 KiB).
    constexpr std::uint32_t kInlineMisses = 256;
    const std::uint32_t inline_n = std::min(kInlineMisses, max_misses_);
    copy_bytes_async(collect_host_.span().subspan(0, 256 + bmp_bytes),
                     collect_dev_.span().subspan(0, 256 + bmp_bytes), cuda);
    copy_bytes_async(collect_host_.span().subspan(256 + bmp_bytes, inline_n * sizeof(std::uint32_t)),
                     collect_dev_.span().subspan(256 + 2 * bmp_bytes, inline_n * sizeof(std::uint32_t)),
                     cuda);
    readback_done_.record(cuda.stream());
    readback_done_.synchronize();

    const std::uint32_t miss_count = *reinterpret_cast<const std::uint32_t*>(hst_base);
    if (miss_count == 0) {
        ++stats_.zero_miss_fastpaths;
        return;
    }
    if (miss_count > max_misses_) {
        throw std::runtime_error("QsaKvMem: miss_count exceeded max_misses capacity");
    }
    // If more than inline_n misses occurred (e.g. cold 512K prefill chunk), fetch the rest.
    if (miss_count > inline_n) {
        const std::size_t rem_bytes = (miss_count - inline_n) * sizeof(std::uint32_t);
        copy_bytes_async(
            collect_host_.span().subspan(256 + bmp_bytes + inline_n * sizeof(std::uint32_t),
                                         rem_bytes),
            collect_dev_.span().subspan(256 + 2 * bmp_bytes + inline_n * sizeof(std::uint32_t),
                                        rem_bytes),
            cuda);
        readback_done_.record(cuda.stream());
        readback_done_.synchronize();
    }

    // 1) Pin EVERY used page (hits + write pages) to current_epoch_ so eviction NEVER drops a
    //    page required by the upcoming qsa_sparse_gqa launch.
    const auto* used_bmp = reinterpret_cast<const std::uint32_t*>(hst_base + 256);
    for (std::int32_t r = 0; r < max_rows_; ++r) {
        const auto* row_bmp = used_bmp + static_cast<std::size_t>(r) * bitmap_words_;
        for (std::uint32_t w = 0; w < bitmap_words_; ++w) {
            std::uint32_t bits = row_bmp[w];
            while (bits) {
                const std::uint32_t bit = static_cast<std::uint32_t>(std::countr_zero(bits));
                bits &= bits - 1u;
                const std::uint32_t p = (w << 5) | bit;
                if (p >= logical_pages_) break;
                const std::int64_t host_off =
                    host_offsets_[static_cast<std::size_t>(r) * logical_pages_ + p];
                if (host_off < 0) continue;
                if (const auto it = resident_map_.find(make_key(layer, host_off));
                    it != resident_map_.end()) {
                    auto& slot     = slots_[it->second];
                    slot.pin_epoch = current_epoch_;
                    slot.ref_bit   = true;
                }
            }
        }
    }

    // 2) Allocate hot slots for every missing (row, logical_page), deduplicating shared prefixes!
    const auto* misses = reinterpret_cast<const std::uint32_t*>(hst_base + 256 + bmp_bytes);
    std::vector<PendingCopy> dirty_d2h;
    std::vector<PendingCopy> fetch_h2d;
    std::vector<std::vector<ops::QsaKvMemTablePatch>> patches(num_layers_);
    fetch_h2d.reserve(miss_count);

    for (std::uint32_t i = 0; i < miss_count; ++i) {
        const std::uint32_t packed = misses[i];
        const std::int32_t r       = static_cast<std::int32_t>(packed >> 20);
        const std::uint32_t p      = packed & 0xFFFFFu;
        const std::int64_t host_off =
            host_offsets_[static_cast<std::size_t>(r) * logical_pages_ + p];
        if (host_off < 0) {
            throw std::logic_error("QsaKvMem::materialize: indexer selected unmapped logical page");
        }
        const auto key = make_key(layer, host_off);
        if (const auto it = resident_map_.find(key); it != resident_map_.end()) {
            // Already fetched by another row sharing this prefix in the same step!
            auto& slot     = slots_[it->second];
            slot.pin_epoch = current_epoch_;
            slot.ref_bit   = true;
            attach_ref(slot, r, p);
            patches[layer].push_back({r, p, slot_byte_offset(it->second)});
            continue;
        }
        const std::uint32_t slot_idx = acquire_slot(layer, dirty_d2h, patches);
        auto& slot                   = slots_[slot_idx];
        slot.host_offset             = host_off;
        slot.layer                   = layer;
        slot.pin_epoch               = current_epoch_;
        slot.ref_bit                 = true;
        slot.dirty                   = false;
        attach_ref(slot, r, p);
        resident_map_.emplace(key, slot_idx);
        fetch_h2d.push_back({slot_idx, layer, host_off});
        patches[layer].push_back({r, p, slot_byte_offset(slot_idx)});
        ++stats_.page_misses;
    }

    // 3) Flush evicted dirty victims D2H FIRST, then stream missing pages H2D, then patch GPU tables!
    if (!dirty_d2h.empty()) flush_d2h_batch(dirty_d2h, cuda);
    if (!fetch_h2d.empty()) flush_h2d_batch(fetch_h2d, cuda);
    for (std::uint32_t l = 0; l < num_layers_; ++l) {
        if (!patches[l].empty()) apply_patches(l, patches[l], cuda);
    }
}

} // namespace ninfer::models::qwen4
