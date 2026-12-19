#include "models/qwen4/state/qsa_kvmem.h"

#include "core/transfer.h"
#include "ninfer/observability/kvmem_telemetry.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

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

bool env_bool(const char* name, bool fallback) noexcept {
    const char* v = std::getenv(name);
    if (!v || !*v) return fallback;
    const std::string_view sv(v);
    if (sv == "0" || sv == "false" || sv == "off") return false;
    if (sv == "1" || sv == "true" || sv == "on") return true;
    return fallback;
}

inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#endif
}
} // namespace

QsaKvMemConfig qsa_kvmem_config_from_env() {
    QsaKvMemConfig cfg{};
    const char* en = std::getenv("NINFER_QSA_KVMEM");
    cfg.enabled    = en && std::string_view(en) != "0" && std::string_view(en) != "false";
    if (!cfg.enabled) return cfg;
    cfg.hot_vram_bytes = env_u64("NINFER_QSA_KVMEM_HOT_MIB", 4608) << 20;
    cfg.host_kv_bytes  = env_u64("NINFER_QSA_KVMEM_CAPACITY_GIB", 16) << 30;
    return cfg;
}

QsaKvMem::QsaKvMem(DeviceContext& device, const QsaCacheLayout& layout, std::size_t hot_vram_bytes,
                   std::size_t host_kv_bytes)
    : device_(&device), num_layers_(layout.layers),
      page_tokens_(layout.pages.geometry.page_tokens),
      subpages_per_record_(kPagedKVPageSize / layout.pages.geometry.page_tokens),
      block_shift_(layout.pages.geometry.page_tokens == 16u ? 2 : 4),
      layer_stride_(layout.pages.page_bytes),
      record_bytes_(layout.record_bytes), max_rows_(layout.tables.spec.table_rows),
      logical_pages_(layout.tables.spec.logical_page_capacity),
      bitmap_words_((logical_pages_ + 31u) / 32u),
      max_misses_(static_cast<std::uint32_t>(max_rows_) * logical_pages_),
      num_slots_(static_cast<std::uint32_t>(hot_vram_bytes / layer_stride_)),
      hot_vram_(device.device(), static_cast<std::size_t>(num_slots_) * layer_stride_),
      host_backing_(host_kv_bytes, 4096), bounce_d2h_(kSyncD2HBytes),
      write_ready_event_(device), readback_done_(device), xfer_done_(device),
      host_offsets_(static_cast<std::size_t>(max_rows_) * logical_pages_, -1),
      table_resident_(static_cast<std::size_t>(num_layers_) * static_cast<std::size_t>(max_rows_) *
                          logical_pages_,
                      0),
      unmapped_count_(static_cast<std::size_t>(num_layers_) * static_cast<std::size_t>(max_rows_),
                      0),
      slots_(num_slots_), scratch_patches_(num_layers_) {
    if (!layout.split || num_layers_ == 0 || layer_stride_ == 0)
        throw std::invalid_argument("QsaKvMem requires a split QsaCacheLayout");
    if (num_slots_ < 4)
        throw std::invalid_argument("QsaKvMem hot VRAM pool is too small");
    if (host_kv_bytes < record_bytes_)
        throw std::invalid_argument("QsaKvMem host backing is smaller than one record");
#ifdef __linux__
    (void)madvise(host_backing_.data(), host_backing_.size(), MADV_HUGEPAGE);
#endif
    {
        CudaDeviceScope scope(device_->device());
        const std::size_t max_per_wave = std::max<std::size_t>(1, kH2DSlotBytes / layer_stride_);
        const std::size_t offs_bytes   = ((max_per_wave * sizeof(std::int64_t)) + 255u) & ~std::size_t(255u);
        bool all_mapped                = true;
        for (std::size_t i = 0; i < kH2DRingSlots; ++i) {
            void* hptr = nullptr;
            void* dptr = nullptr;
            if (cudaHostAlloc(&hptr, kH2DSlotBytes + offs_bytes,
                              cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
                cudaHostGetDevicePointer(&dptr, hptr, 0) == cudaSuccess) {
                mapped_h2d_[i].host_data = static_cast<std::byte*>(hptr);
                mapped_h2d_[i].dev_data  = static_cast<std::byte*>(dptr);
                mapped_h2d_[i].host_offs =
                    reinterpret_cast<std::int64_t*>(static_cast<std::byte*>(hptr) + kH2DSlotBytes);
                mapped_h2d_[i].dev_offs =
                    reinterpret_cast<std::int64_t*>(static_cast<std::byte*>(dptr) + kH2DSlotBytes);
            } else {
                if (hptr) (void)cudaFreeHost(hptr);
                all_mapped = false;
                break;
            }
        }
        if (all_mapped) {
            use_mapped_h2d_ = true;
        } else {
            for (std::size_t i = 0; i < kH2DRingSlots; ++i) {
                if (mapped_h2d_[i].host_data) {
                    (void)cudaFreeHost(mapped_h2d_[i].host_data);
                    mapped_h2d_[i] = {};
                }
                bounce_h2d_[i] = PinnedHostBuffer(kH2DSlotBytes);
            }
        }
        for (std::size_t i = 0; i < kH2DRingSlots; ++i) {
            h2d_slot_done_[i].emplace(device);
            h2d_slot_pending_[i] = false;
        }
    }
    for (std::size_t i = 0; i < kD2HRingSlots; ++i) {
        async_d2h_[i].buffer = PinnedHostBuffer(kD2HSlotBytes);
        async_d2h_[i].done.emplace(device);
        async_d2h_[i].items.reserve(kD2HSlotBytes / layer_stride_ + 1);
    }
    {
        CudaDeviceScope scope(device_->device());
        CUDA_CHECK(cudaStreamCreateWithFlags(&d2h_stream_, cudaStreamNonBlocking));
    }

    // Layout of collect_dev_:
    //   [0]:   uint32_t miss_count (4B)
    //   [4]:   uint32_t block_done_counter (4B)
    //   [256]: uint32_t used_bitmap[max_rows_ * bitmap_words_] (padded to 256B)
    //   [...]: uint32_t miss_bitmap[max_rows_ * bitmap_words_] (padded to 256B)
    //   [...]: uint32_t miss_entries[max_misses_]
    const auto align256 = [](std::size_t n) { return (n + 255u) & ~std::size_t(255u); };
    const std::size_t bmp_bytes =
        align256(static_cast<std::size_t>(max_rows_) * bitmap_words_ * sizeof(std::uint32_t));
    const std::size_t miss_bytes =
        align256(static_cast<std::size_t>(max_misses_) * sizeof(std::uint32_t));
    collect_dev_  = DeviceBuffer(device.device(), 256 + 2 * bmp_bytes + miss_bytes);
    collect_host_ = PinnedHostBuffer(256 + bmp_bytes + miss_bytes);

    // M2.2 Mapped zero-copy host buffer:
    //   [0]:   uint32_t seq_done
    //   [64]:  uint32_t miss_count
    //   [256]: uint32_t mapped_used_bitmap[bmp_bytes]
    //   [256 + bmp_bytes]: uint32_t mapped_inline_misses[kMappedInlineN]
    mapped_bmp_off_ = 256;
    mapped_mis_off_ = 256 + bmp_bytes;
    const std::size_t mapped_bytes =
        align256(mapped_mis_off_ + static_cast<std::size_t>(kMappedInlineN) * sizeof(std::uint32_t));
    {
        CudaDeviceScope scope(device_->device());
        void* hptr = nullptr;
        void* dptr = nullptr;
        if (cudaHostAlloc(&hptr, mapped_bytes, cudaHostAllocMapped | cudaHostAllocPortable) ==
                cudaSuccess &&
            cudaHostGetDevicePointer(&dptr, hptr, 0) == cudaSuccess) {
            std::memset(hptr, 0, mapped_bytes);
            mapped_host_ = static_cast<std::byte*>(hptr);
            mapped_dev_  = static_cast<std::byte*>(dptr);
        } else if (hptr) {
            (void)cudaFreeHost(hptr);
        }
    }

    const std::size_t max_patches = std::clamp<std::size_t>(
        std::size_t(max_rows_) * logical_pages_ * 2, 4096, 65536);
    patch_dev_       = DeviceBuffer(device.device(), max_patches * sizeof(ops::QsaKvMemTablePatch));
    patch_host_      = PinnedHostBuffer(max_patches * sizeof(ops::QsaKvMemTablePatch));
    xfer_patch_dev_  = DeviceBuffer(device.device(), max_patches * sizeof(ops::QsaKvMemTablePatch));
    xfer_patch_host_ = PinnedHostBuffer(max_patches * sizeof(ops::QsaKvMemTablePatch));

    prefill_bypass_enabled_ = env_bool("NINFER_QSA_KVMEM_PREFILL_BYPASS", true);
    twoq_enabled_           = env_bool("NINFER_QSA_KVMEM_2Q", true);
    prefill_warmup_enabled_ = env_bool("NINFER_QSA_KVMEM_PREFILL_WARMUP", true);
    recent_window_tokens_   = static_cast<std::uint32_t>(
        std::min<std::uint64_t>(env_u64("NINFER_QSA_KVMEM_RECENT_TOKENS", 512), 16384));
    recent_window_pages_    = recent_window_tokens_ > 0u
                                  ? (recent_window_tokens_ + page_tokens_ - 1u) / page_tokens_
                                  : 0u;
    copy_threads_ = static_cast<std::uint32_t>(
        std::clamp<std::size_t>(env_u64("NINFER_QSA_KVMEM_COPY_THREADS", 4), 1, 8));

    max_host_pages_    = host_backing_.size() / record_bytes_;
    max_host_subpages_ = max_host_pages_ * subpages_per_record_;
    page_to_slot_.assign(static_cast<std::size_t>(num_layers_) * max_host_subpages_, kInvalidSlot);
    row_frontier_page_.assign(static_cast<std::size_t>(max_rows_), 0u);
    free_slots_.reserve(num_slots_);
    for (std::uint32_t i = num_slots_; i > 0; --i) free_slots_.push_back(i - 1);

    for (auto& s : slots_) s.refs.reserve(4);
    scratch_dirty_d2h_.reserve(1024);
    scratch_fetch_h2d_.reserve(1024);
    scratch_async_d2h_.reserve(1024);
    for (auto& vp : scratch_patches_) vp.reserve(256);
    active_rows_.reserve(static_cast<std::size_t>(max_rows_));

    if (copy_threads_ > 1) {
        copy_workers_.reserve(copy_threads_ - 1);
        for (std::uint32_t w = 1; w < copy_threads_; ++w) {
            copy_workers_.emplace_back([this, w] { copy_worker_loop(w); });
        }
    }

    auto& live = ninfer::qsa_kvmem_live_telemetry();
    live.enabled.store(1, std::memory_order_relaxed);
    live.hot_cap_bytes.store(hot_vram_.size(), std::memory_order_relaxed);
    live.slots_total.store(num_slots_, std::memory_order_relaxed);
    live.host_cap_bytes.store(host_backing_.size(), std::memory_order_relaxed);
    live.prefill_bypass_enabled.store(prefill_bypass_enabled_ ? 1 : 0, std::memory_order_relaxed);
    live.twoq_enabled.store(twoq_enabled_ ? 1 : 0, std::memory_order_relaxed);
    live.copy_threads.store(copy_threads_, std::memory_order_relaxed);
    live.page_tokens.store(page_tokens_, std::memory_order_relaxed);
    live.prefill_warmup_enabled.store(prefill_warmup_enabled_ ? 1 : 0, std::memory_order_relaxed);
    live.recent_window_tokens.store(recent_window_tokens_, std::memory_order_relaxed);
}

QsaKvMem::~QsaKvMem() {
    try {
        drain_all_async_d2h();
        for (std::size_t i = 0; i < kH2DRingSlots; ++i) {
            if (h2d_slot_pending_[i]) {
                h2d_slot_done_[i]->synchronize();
                h2d_slot_pending_[i] = false;
            }
        }
    } catch (...) {
    }
    if (!copy_workers_.empty()) {
        {
            std::lock_guard<std::mutex> lock(copy_mutex_);
            copy_stop_ = true;
        }
        copy_cv_.notify_all();
        for (auto& t : copy_workers_) {
            if (t.joinable()) t.join();
        }
        copy_workers_.clear();
    }
    if (d2h_stream_) {
        try {
            CudaDeviceScope scope(device_->device());
            (void)cudaStreamSynchronize(d2h_stream_);
            (void)cudaStreamDestroy(d2h_stream_);
        } catch (...) {
        }
        d2h_stream_ = nullptr;
    }
    if (mapped_host_) {
        try {
            CudaDeviceScope scope(device_->device());
            (void)cudaFreeHost(mapped_host_);
        } catch (...) {
        }
        mapped_host_ = nullptr;
        mapped_dev_  = nullptr;
    }
    if (use_mapped_h2d_) {
        try {
            CudaDeviceScope scope(device_->device());
            for (auto& slot : mapped_h2d_) {
                if (slot.host_data) {
                    (void)cudaFreeHost(slot.host_data);
                    slot = {};
                }
            }
        } catch (...) {
        }
        use_mapped_h2d_ = false;
    }
}

void QsaKvMem::bind_tables(context::ExecutionTableStorage& kv_tables) {
    if (kv_tables.layer_count() != num_layers_)
        throw std::invalid_argument("QsaKvMem bound to KV table with mismatched layer count");
    kv_tables_ = &kv_tables;
    reset_tables();
}

void QsaKvMem::reset_tables() {
    if (!kv_tables_) return;
    CudaDeviceScope scope(device_->device());
    for (std::uint32_t l = 0; l < num_layers_; ++l) {
        const auto& m = kv_tables_->matrix(l);
        CUDA_CHECK(cudaMemsetAsync(m.data, 0xFF, m.bytes(), device_->stream()));
    }
    device_->synchronize();
}

void QsaKvMem::set_table_resident(std::uint32_t layer, std::int32_t row, std::uint32_t page,
                                  bool resident) noexcept {
    const std::size_t ridx     = resident_idx(layer, row, page);
    const std::uint8_t desired = resident ? 1u : 0u;
    if (table_resident_[ridx] == desired) return;
    table_resident_[ridx] = desired;
    auto& cnt = unmapped_count_[static_cast<std::size_t>(layer) * static_cast<std::size_t>(max_rows_) +
                                static_cast<std::size_t>(row)];
    if (resident) {
        if (cnt > 0) --cnt;
    } else {
        ++cnt;
    }
}

void QsaKvMem::set_active_rows(std::span<const std::int32_t> rows) {
    active_rows_.clear();
    for (const auto r : rows) {
        if (r >= 0 && r < max_rows_) active_rows_.push_back(r);
    }
}

bool QsaKvMem::has_unmapped(std::uint32_t layer) const noexcept {
    const std::size_t base =
        static_cast<std::size_t>(layer) * static_cast<std::size_t>(max_rows_);
    if (!active_rows_.empty()) {
        for (const auto r : active_rows_) {
            if (unmapped_count_[base + static_cast<std::size_t>(r)] > 0) return true;
        }
        return false;
    }
    for (std::int32_t r = 0; r < max_rows_; ++r) {
        if (unmapped_count_[base + static_cast<std::size_t>(r)] > 0) return true;
    }
    return false;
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

void QsaKvMem::copy_worker_loop(std::uint32_t worker_idx) {
    std::uint64_t seen_gen = 0;
    for (;;) {
        std::unique_lock<std::mutex> lock(copy_mutex_);
        copy_cv_.wait(lock, [&] { return copy_stop_ || copy_job_gen_ != seen_gen; });
        if (copy_stop_) return;
        seen_gen         = copy_job_gen_;
        const CopyJob job = copy_job_;
        lock.unlock();

        const std::size_t total_threads = copy_workers_.size() + 1;
        const std::size_t chunk         = (job.count + total_threads - 1) / total_threads;
        const std::size_t begin         = std::min(job.count, static_cast<std::size_t>(worker_idx) * chunk);
        const std::size_t end           = std::min(job.count, begin + chunk);
        if (job.is_h2d) {
            for (std::size_t i = begin; i < end; ++i) {
                const auto& it = job.items[i];
                std::memcpy(job.staging_base + i * layer_stride_,
                            host_layer_ptr(it.host_offset, it.layer), layer_stride_);
                if (job.host_offs) job.host_offs[i] = slot_byte_offset(it.slot_idx);
            }
        } else {
            for (std::size_t i = begin; i < end; ++i) {
                const auto& it = job.items[i];
                std::memcpy(host_layer_ptr(it.host_offset, it.layer),
                            job.staging_base + i * layer_stride_, layer_stride_);
            }
        }
        const std::uint32_t done = copy_workers_done_.fetch_add(1, std::memory_order_acq_rel) + 1;
        if (done == copy_workers_.size()) {
            std::lock_guard<std::mutex> dlock(copy_mutex_);
            copy_done_cv_.notify_one();
        }
    }
}

void QsaKvMem::run_parallel_copy(bool is_h2d, const PendingCopy* items, std::size_t count,
                                 std::byte* staging_base, std::int64_t* host_offs) {
    if (count == 0) return;
    if (copy_workers_.empty() || count < 64u) {
        if (is_h2d) {
            for (std::size_t i = 0; i < count; ++i) {
                const auto& it = items[i];
                std::memcpy(staging_base + i * layer_stride_,
                            host_layer_ptr(it.host_offset, it.layer), layer_stride_);
                if (host_offs) host_offs[i] = slot_byte_offset(it.slot_idx);
            }
        } else {
            for (std::size_t i = 0; i < count; ++i) {
                const auto& it = items[i];
                std::memcpy(host_layer_ptr(it.host_offset, it.layer),
                            staging_base + i * layer_stride_, layer_stride_);
            }
        }
        return;
    }
    const std::size_t total_threads = copy_workers_.size() + 1;
    const std::size_t chunk         = (count + total_threads - 1) / total_threads;
    const std::size_t self_end      = std::min(count, chunk);
    {
        std::lock_guard<std::mutex> lock(copy_mutex_);
        copy_job_ = {is_h2d, items, count, staging_base, host_offs};
        copy_workers_done_.store(0, std::memory_order_relaxed);
        ++copy_job_gen_;
    }
    copy_cv_.notify_all();

    if (is_h2d) {
        for (std::size_t i = 0; i < self_end; ++i) {
            const auto& it = items[i];
            std::memcpy(staging_base + i * layer_stride_,
                        host_layer_ptr(it.host_offset, it.layer), layer_stride_);
            if (host_offs) host_offs[i] = slot_byte_offset(it.slot_idx);
        }
    } else {
        for (std::size_t i = 0; i < self_end; ++i) {
            const auto& it = items[i];
            std::memcpy(host_layer_ptr(it.host_offset, it.layer),
                        staging_base + i * layer_stride_, layer_stride_);
        }
    }

    const std::uint32_t expected = static_cast<std::uint32_t>(copy_workers_.size());
    for (int spin = 0; spin < 256; ++spin) {
        if (copy_workers_done_.load(std::memory_order_acquire) == expected) return;
        cpu_relax();
    }
    std::unique_lock<std::mutex> lock(copy_mutex_);
    copy_done_cv_.wait(lock, [&] {
        return copy_workers_done_.load(std::memory_order_acquire) == expected;
    });
}

void QsaKvMem::complete_async_d2h_slot(AsyncD2HSlot& slot) {
    auto* base = static_cast<std::byte*>(slot.buffer.data());
    run_parallel_copy(/*is_h2d=*/false, slot.items.data(), slot.items.size(), base, nullptr);
    for (std::size_t i = 0; i < slot.items.size(); ++i) {
        const auto& it = slot.items[i];
        auto& hs       = slots_[it.slot_idx];
        if (hs.host_offset == it.host_offset && hs.layer == it.layer &&
            hs.d2h_inflight_gen == slot.gen) {
            hs.dirty            = false;
            hs.d2h_inflight_gen = 0;
            if (prefill_bypass_enabled_ && hs.prefill_cold && !hs.ref_bit && !hs.in_cold_queue) {
                hs.in_cold_queue = true;
                cold_free_queue_.emplace_back(it.slot_idx, hs.slot_gen);
            }
        }
    }
    stats_.async_writebacks += slot.items.size();
    stats_.d2h_bytes += slot.items.size() * layer_stride_;
    auto& live = ninfer::qsa_kvmem_live_telemetry();
    live.async_writebacks.store(stats_.async_writebacks, std::memory_order_relaxed);
    live.d2h_bytes.store(stats_.d2h_bytes, std::memory_order_relaxed);
    slot.items.clear();
    slot.active = false;
    slot.gen    = 0;
}

void QsaKvMem::poll_async_d2h() {
    for (auto& rs : async_d2h_) {
        if (rs.active && rs.done->ready()) {
            complete_async_d2h_slot(rs);
        }
    }
}

void QsaKvMem::drain_all_async_d2h() {
    for (auto& rs : async_d2h_) {
        if (rs.active) {
            rs.done->synchronize();
            complete_async_d2h_slot(rs);
        }
    }
}

void QsaKvMem::apply_patches(std::uint32_t layer,
                             std::span<const ops::QsaKvMemTablePatch> patches,
                             CudaExecutionView cuda) {
    if (patches.empty()) return;
    // Isolate transfer-stream patches from compute-stream patches to prevent dual-stream
    // overwrite of patch_host_/patch_dev_ when ContextMigration overlaps with compute=1.
    const bool on_transfer = (cuda.stream() != device_->stream());
    auto& p_host           = on_transfer ? xfer_patch_host_ : patch_host_;
    auto& p_dev            = on_transfer ? xfer_patch_dev_ : patch_dev_;
    auto& p_pos            = on_transfer ? xfer_patch_ring_pos_ : patch_ring_pos_;
    auto& p_done           = on_transfer ? xfer_done_ : readback_done_;

    const std::size_t cap = p_host.size() / sizeof(ops::QsaKvMemTablePatch);
    std::size_t offset    = 0;
    auto& mat             = kv_tables_->matrix(layer);
    const auto stride     = mat.nb[1] / static_cast<std::int64_t>(sizeof(std::int64_t));
    while (offset < patches.size()) {
        if (p_pos >= cap) {
            p_done.record(cuda.stream());
            p_done.synchronize();
            p_pos = 0;
        }
        const std::size_t n        = std::min(cap - p_pos, patches.size() - offset);
        const std::size_t byte_off = p_pos * sizeof(ops::QsaKvMemTablePatch);
        const std::size_t bytes    = n * sizeof(ops::QsaKvMemTablePatch);
        std::memcpy(static_cast<std::byte*>(p_host.data()) + byte_off,
                    patches.data() + offset, bytes);
        copy_bytes_async(p_dev.span().subspan(byte_off, bytes),
                         p_host.span().subspan(byte_off, bytes), cuda);
        ops::qsa_kvmem_patch_table(
            static_cast<std::int64_t*>(mat.data), stride,
            reinterpret_cast<const ops::QsaKvMemTablePatch*>(
                static_cast<const std::byte*>(p_dev.data()) + byte_off),
            static_cast<std::uint32_t>(n), cuda);
        p_pos += n;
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
        auto& done_ev = (cuda.stream() != device_->stream()) ? xfer_done_ : readback_done_;
        done_ev.record(cuda.stream());
        done_ev.synchronize();
        const auto* base = static_cast<const std::byte*>(bounce_d2h_.data());
        for (std::size_t i = 0; i < n; ++i) {
            const auto& it = items[pos + i];
            std::memcpy(host_layer_ptr(it.host_offset, it.layer), base + i * layer_stride_,
                        layer_stride_);
        }
        stats_.dirty_writebacks += n;
        stats_.d2h_bytes += n * layer_stride_;
        auto& live = ninfer::qsa_kvmem_live_telemetry();
        live.dirty_writebacks.store(stats_.dirty_writebacks, std::memory_order_relaxed);
        live.d2h_bytes.store(stats_.d2h_bytes, std::memory_order_relaxed);
        pos += n;
    }
}

void QsaKvMem::flush_h2d_batch(std::span<const PendingCopy> items, CudaExecutionView cuda) {
    if (items.empty()) return;
    const std::size_t max_per_wave = std::max<std::size_t>(1, kH2DSlotBytes / layer_stride_);
    std::size_t pos                = 0;
    while (pos < items.size()) {
        const std::size_t ring_idx = h2d_ring_pos_ % kH2DRingSlots;
        ++h2d_ring_pos_;
        if (h2d_slot_pending_[ring_idx]) {
            h2d_slot_done_[ring_idx]->synchronize();
            h2d_slot_pending_[ring_idx] = false;
        }
        const std::size_t n = std::min(max_per_wave, items.size() - pos);
        const auto copy_started = std::chrono::steady_clock::now();
        if (use_mapped_h2d_) {
            auto& slot = mapped_h2d_[ring_idx];
            run_parallel_copy(/*is_h2d=*/true, items.data() + pos, n, slot.host_data,
                              slot.host_offs);
            const auto copy_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                     std::chrono::steady_clock::now() - copy_started)
                                     .count();
            if (copy_ns > 0) stats_.h2d_copy_ns += static_cast<std::uint64_t>(copy_ns);
            ops::qsa_kvmem_scatter_h2d(hot_vram_.data(), slot.dev_data, slot.dev_offs,
                                       static_cast<std::uint32_t>(n), layer_stride_, cuda);
        } else {
            auto* base = static_cast<std::byte*>(bounce_h2d_[ring_idx].data());
            run_parallel_copy(/*is_h2d=*/true, items.data() + pos, n, base, nullptr);
            const auto copy_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                     std::chrono::steady_clock::now() - copy_started)
                                     .count();
            if (copy_ns > 0) stats_.h2d_copy_ns += static_cast<std::uint64_t>(copy_ns);
            for (std::size_t i = 0; i < n; ++i) {
                const auto& it = items[pos + i];
                copy_bytes_async(
                    hot_vram_.span().subspan(
                        static_cast<std::size_t>(slot_byte_offset(it.slot_idx)), layer_stride_),
                    bounce_h2d_[ring_idx].span().subspan(i * layer_stride_, layer_stride_), cuda);
            }
        }
        h2d_slot_done_[ring_idx]->record(cuda.stream());
        h2d_slot_pending_[ring_idx] = true;
        stats_.h2d_bytes += n * layer_stride_;
        auto& live = ninfer::qsa_kvmem_live_telemetry();
        live.h2d_bytes.store(stats_.h2d_bytes, std::memory_order_relaxed);
        live.h2d_copy_ns.store(stats_.h2d_copy_ns, std::memory_order_relaxed);
        pos += n;
    }
}

std::uint32_t QsaKvMem::acquire_slot(
    std::uint32_t active_layer, std::vector<PendingCopy>& dirty_d2h,
    std::vector<std::vector<ops::QsaKvMemTablePatch>>& evict_patches) {
    // 0) O(1) unoccupied free-list fastpath.
    while (!free_slots_.empty()) {
        const std::uint32_t idx = free_slots_.back();
        free_slots_.pop_back();
        auto& slot = slots_[idx];
        if (slot.host_offset < 0) {
            slot.prefill_cold  = false;
            slot.in_cold_queue = false;
            ++slot.slot_gen;
            return idx;
        }
    }

    // 1) Prefill Cold-Demote Bypass fastpath: reclaim clean post-D2H Prefill slots
    //    BEFORE touching clock_hand_ or evicting any Decode hot page.
    bool polled = false;
    if (prefill_bypass_enabled_) {
        if (cold_free_queue_.empty()) {
            poll_async_d2h();
            polled = true;
        }
        while (!cold_free_queue_.empty()) {
            const auto [idx, gen] = cold_free_queue_.front();
            cold_free_queue_.pop_front();
            auto& slot = slots_[idx];
            if (slot.slot_gen != gen) continue;
            slot.in_cold_queue = false;
            if (slot.host_offset < 0) continue;
            if (!slot.prefill_cold || slot.ref_bit || slot.dirty || slot.d2h_inflight_gen != 0)
                continue;
            if (slot.write_pin_epoch == current_write_epoch_) continue;
            if (slot.layer == active_layer && slot.pin_epoch == current_epoch_) continue;
            if (is_in_recent_window(slot)) {
                ++stats_.recent_window_skips;
                continue;
            }
            for (const auto& [r, p] : slot.refs) {
                set_table_resident(slot.layer, r, p, false);
                evict_patches[slot.layer].push_back({r, p, -1});
            }
            slot.refs.clear();
            clear_resident(slot.layer, slot.host_offset);
            slot.host_offset      = -1;
            slot.layer            = UINT32_MAX;
            slot.d2h_inflight_gen = 0;
            slot.prefill_cold     = false;
            ++slot.slot_gen;
            ++stats_.evictions;
            ++stats_.prefill_bypass_reclaims;
            return idx;
        }
    }

    // 2) 2Q CLOCK fallback scan.
    for (int pass = 0; pass < 2; ++pass) {
        std::uint32_t scanned     = 0;
        const std::uint32_t limit = num_slots_ * 2 + 1;
        while (scanned < limit) {
            const std::uint32_t idx = clock_hand_;
            clock_hand_             = (clock_hand_ + 1) % num_slots_;
            ++scanned;
            auto& slot = slots_[idx];
            if (slot.host_offset < 0) {
                slot.prefill_cold  = false;
                slot.in_cold_queue = false;
                return idx;
            }
            if (slot.write_pin_epoch == current_write_epoch_) continue;
            if (slot.layer == active_layer && slot.pin_epoch == current_epoch_) continue;
            if (slot.d2h_inflight_gen != 0) {
                if (!polled) {
                    poll_async_d2h();
                    polled = true;
                }
                if (slot.d2h_inflight_gen != 0) continue;
            }
            if (slot.ref_bit) {
                slot.ref_bit = false;
                continue;
            }
            if (pass == 0 && is_in_recent_window(slot)) {
                ++stats_.recent_window_skips;
                continue;
            }
            if (slot.dirty) {
                dirty_d2h.push_back({idx, slot.layer, slot.host_offset});
                slot.dirty = false;
            }
            for (const auto& [r, p] : slot.refs) {
                set_table_resident(slot.layer, r, p, false);
                evict_patches[slot.layer].push_back({r, p, -1});
            }
            slot.refs.clear();
            clear_resident(slot.layer, slot.host_offset);
            slot.host_offset      = -1;
            slot.layer            = UINT32_MAX;
            slot.d2h_inflight_gen = 0;
            slot.prefill_cold     = false;
            slot.in_cold_queue    = false;
            ++slot.slot_gen;
            ++stats_.evictions;
            return idx;
        }
        if (pass == 0) {
            drain_all_async_d2h();
            polled = true;
        }
    }
    throw std::runtime_error("QsaKvMem: all hot VRAM slots are pinned in the current step");
}

void QsaKvMem::on_mapping_update(std::int32_t row, std::uint32_t logical_begin,
                                 std::span<const std::int64_t> offsets,
                                 CudaExecutionView execution) {
    const std::uint32_t dir_pages = logical_pages_ / subpages_per_record_;
    if (row < 0 || row >= max_rows_ || logical_begin > dir_pages ||
        offsets.size() > dir_pages - logical_begin) {
        throw std::out_of_range("QsaKvMem::on_mapping_update exceeds table bounds");
    }
    for (auto& vp : scratch_patches_) vp.clear();
    for (std::size_t i = 0; i < offsets.size(); ++i) {
        const std::uint32_t dir_p  = logical_begin + static_cast<std::uint32_t>(i);
        const std::int64_t dir_off = offsets[i];
        if (dir_off >= 0 &&
            static_cast<std::uint64_t>(dir_off) > host_backing_.size() - record_bytes_) {
            throw std::out_of_range("QsaKvMem::on_mapping_update offset exceeds host backing");
        }
        for (std::uint32_t sub = 0; sub < subpages_per_record_; ++sub) {
            const std::uint32_t p    = dir_p * subpages_per_record_ + sub;
            const std::size_t idx    = static_cast<std::size_t>(row) * logical_pages_ + p;
            const std::int64_t old_o = host_offsets_[idx];
            const std::int64_t new_o =
                dir_off >= 0 ? dir_off + static_cast<std::int64_t>(sub * layer_stride_) : -1;
            if (old_o == new_o) continue;
            host_offsets_[idx] = new_o;
            for (std::uint32_t l = 0; l < num_layers_; ++l) {
                const std::size_t ridx = resident_idx(l, row, p);
                const std::size_t uidx =
                    static_cast<std::size_t>(l) * static_cast<std::size_t>(max_rows_) +
                    static_cast<std::size_t>(row);
                if (old_o >= 0) {
                    if (table_resident_[ridx] == 0 && unmapped_count_[uidx] > 0) {
                        --unmapped_count_[uidx];
                    }
                    table_resident_[ridx] = 0;
                    if (const std::uint32_t sidx = find_resident(l, old_o); sidx != kInvalidSlot) {
                        detach_ref(slots_[sidx], row, p);
                    }
                }
                if (new_o >= 0) {
                    if (const std::uint32_t sidx = find_resident(l, new_o); sidx != kInvalidSlot) {
                        attach_ref(slots_[sidx], row, p);
                        table_resident_[ridx] = 1;
                        scratch_patches_[l].push_back({row, p, slot_byte_offset(sidx)});
                    } else {
                        table_resident_[ridx] = 0;
                        ++unmapped_count_[uidx];
                        scratch_patches_[l].push_back({row, p, -1});
                    }
                } else {
                    scratch_patches_[l].push_back({row, p, -1});
                }
            }
        }
    }
    for (std::uint32_t l = 0; l < num_layers_; ++l) {
        if (!scratch_patches_[l].empty()) apply_patches(l, scratch_patches_[l], execution);
    }
}

void QsaKvMem::flush_host_range(std::int64_t offset, std::size_t bytes,
                                CudaExecutionView execution) {
    if (bytes == 0 || offset < 0) return;
    poll_async_d2h();
    const std::size_t begin_sub = (static_cast<std::size_t>(offset) / record_bytes_) * subpages_per_record_;
    const std::size_t end_sub   = std::min<std::size_t>(
        max_host_pages_,
        (static_cast<std::size_t>(offset) + bytes + record_bytes_ - 1u) / record_bytes_) *
        subpages_per_record_;
    bool needs_drain = false;
    for (std::uint32_t l = 0; l < num_layers_ && !needs_drain; ++l) {
        const std::size_t lbase = static_cast<std::size_t>(l) * max_host_subpages_;
        for (std::size_t p = begin_sub; p < end_sub; ++p) {
            const std::uint32_t sidx = page_to_slot_[lbase + p];
            if (sidx != kInvalidSlot && slots_[sidx].d2h_inflight_gen != 0) {
                needs_drain = true;
                break;
            }
        }
    }
    if (needs_drain) drain_all_async_d2h();
    scratch_dirty_d2h_.clear();
    for (std::uint32_t l = 0; l < num_layers_; ++l) {
        const std::size_t lbase = static_cast<std::size_t>(l) * max_host_subpages_;
        for (std::size_t p = begin_sub; p < end_sub; ++p) {
            const std::uint32_t sidx = page_to_slot_[lbase + p];
            if (sidx == kInvalidSlot) continue;
            auto& s = slots_[sidx];
            if (s.dirty) {
                scratch_dirty_d2h_.push_back({sidx, l, s.host_offset});
                s.dirty = false;
            }
        }
    }
    if (!scratch_dirty_d2h_.empty()) flush_d2h_batch(scratch_dirty_d2h_, execution);
}

void QsaKvMem::invalidate_host_range(std::int64_t offset, std::size_t bytes,
                                     CudaExecutionView execution) {
    if (bytes == 0 || offset < 0) return;
    poll_async_d2h();
    const std::size_t begin_sub = (static_cast<std::size_t>(offset) / record_bytes_) * subpages_per_record_;
    const std::size_t end_sub   = std::min<std::size_t>(
        max_host_pages_,
        (static_cast<std::size_t>(offset) + bytes + record_bytes_ - 1u) / record_bytes_) *
        subpages_per_record_;
    bool needs_drain = false;
    for (std::uint32_t l = 0; l < num_layers_ && !needs_drain; ++l) {
        const std::size_t lbase = static_cast<std::size_t>(l) * max_host_subpages_;
        for (std::size_t p = begin_sub; p < end_sub; ++p) {
            const std::uint32_t sidx = page_to_slot_[lbase + p];
            if (sidx != kInvalidSlot && slots_[sidx].d2h_inflight_gen != 0) {
                needs_drain = true;
                break;
            }
        }
    }
    if (needs_drain) drain_all_async_d2h();
    for (auto& vp : scratch_patches_) vp.clear();
    for (std::uint32_t l = 0; l < num_layers_; ++l) {
        const std::size_t lbase = static_cast<std::size_t>(l) * max_host_subpages_;
        for (std::size_t p = begin_sub; p < end_sub; ++p) {
            const std::uint32_t idx = page_to_slot_[lbase + p];
            if (idx == kInvalidSlot) continue;
            auto& s = slots_[idx];
            for (const auto& [r, lp] : s.refs) {
                set_table_resident(s.layer, r, lp, false);
                scratch_patches_[s.layer].push_back({r, lp, -1});
            }
            s.refs.clear();
            clear_resident(s.layer, s.host_offset);
            s.host_offset      = -1;
            s.layer            = UINT32_MAX;
            s.dirty            = false;
            s.ref_bit          = false;
            s.prefill_cold     = false;
            s.in_cold_queue    = false;
            s.d2h_inflight_gen = 0;
            ++s.slot_gen;
            free_slots_.push_back(idx);
        }
    }
    for (std::uint32_t l = 0; l < num_layers_; ++l) {
        if (!scratch_patches_[l].empty()) apply_patches(l, scratch_patches_[l], execution);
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

void QsaKvMem::prepare_write_layers(std::uint32_t layer_begin, std::uint32_t layer_end,
                                    std::span<const QsaWriteWindow> windows, bool pin_all_layers,
                                    CudaExecutionView cuda) {
    poll_async_d2h();
    ++current_epoch_;
    if (pin_all_layers) ++current_write_epoch_;

    scratch_dirty_d2h_.clear();
    scratch_fetch_h2d_.clear();
    for (auto& vp : scratch_patches_) vp.clear();

    for (const auto& w : windows) {
        if (w.table_row >= 0 && w.table_row < max_rows_ && w.pos_end > w.pos_begin) {
            row_frontier_page_[static_cast<std::size_t>(w.table_row)] =
                (w.pos_end - 1u) / page_tokens_;
        }
    }

    for (std::uint32_t layer = layer_begin; layer < layer_end; ++layer) {
        for (const auto& w : windows) {
            if (w.table_row < 0 || w.table_row >= max_rows_ || w.pos_end <= w.pos_begin) continue;
            const std::uint32_t p_first = w.pos_begin / page_tokens_;
            const std::uint32_t p_last  = (w.pos_end - 1u) / page_tokens_;
            for (std::uint32_t p = p_first; p <= p_last; ++p) {
                const std::int64_t host_off =
                    host_offsets_[static_cast<std::size_t>(w.table_row) * logical_pages_ + p];
                if (host_off < 0) continue;
                if (const std::uint32_t sidx = find_resident(layer, host_off); sidx != kInvalidSlot) {
                    auto& slot = slots_[sidx];
                    if (slot.d2h_inflight_gen != 0) drain_all_async_d2h();
                    slot.pin_epoch = current_epoch_;
                    if (pin_all_layers) slot.write_pin_epoch = current_write_epoch_;
                    slot.ref_bit      = true;
                    slot.prefill_cold = false;
                    slot.dirty        = true;
                }
            }
        }
    }

    for (std::uint32_t layer = layer_begin; layer < layer_end; ++layer) {
        for (const auto& w : windows) {
            if (w.table_row < 0 || w.table_row >= max_rows_ || w.pos_end <= w.pos_begin) continue;
            const std::uint32_t p_first = w.pos_begin / page_tokens_;
            const std::uint32_t p_last  = (w.pos_end - 1u) / page_tokens_;
            const bool is_prefill_win =
                prefill_bypass_enabled_ && (w.prefill || (w.pos_end - w.pos_begin >= 64u));
            const std::uint32_t sink_pages = 128u / page_tokens_;
            for (std::uint32_t p = p_first; p <= p_last; ++p) {
                const std::int64_t host_off =
                    host_offsets_[static_cast<std::size_t>(w.table_row) * logical_pages_ + p];
                if (host_off < 0)
                    throw std::logic_error("QsaKvMem::prepare_write_pages: unmapped logical page");
                if (const std::uint32_t sidx = find_resident(layer, host_off); sidx != kInvalidSlot) {
                    auto& slot = slots_[sidx];
                    if (slot.d2h_inflight_gen != 0) drain_all_async_d2h();
                    slot.pin_epoch = current_epoch_;
                    if (pin_all_layers) slot.write_pin_epoch = current_write_epoch_;
                    slot.ref_bit      = true;
                    slot.prefill_cold = false;
                    slot.dirty        = true;
                    if (!is_table_resident(layer, w.table_row, p)) {
                        attach_ref(slot, w.table_row, p);
                        set_table_resident(layer, w.table_row, p, true);
                        scratch_patches_[layer].push_back({w.table_row, p, slot_byte_offset(sidx)});
                    }
                    continue;
                }
                const std::uint32_t slot_idx =
                    acquire_slot(layer, scratch_dirty_d2h_, scratch_patches_);
                // Keep Attention Sinks (first 128 tok), recent tail window, and partial tail pages warm;
                // demote completed interior Prefill pages so post-D2H they recycle in cold_free_queue_.
                const bool in_tail_recent =
                    recent_window_pages_ > 0u && p <= p_last && (p_last - p) < recent_window_pages_;
                const bool cold_prefill_page =
                    is_prefill_win && (p >= sink_pages) && !in_tail_recent &&
                    ((p + 1u) * page_tokens_ <= w.pos_end);
                auto& slot         = slots_[slot_idx];
                slot.host_offset   = host_off;
                slot.layer         = layer;
                slot.pin_epoch     = current_epoch_;
                if (pin_all_layers) slot.write_pin_epoch = current_write_epoch_;
                slot.ref_bit       = !cold_prefill_page;
                slot.prefill_cold  = cold_prefill_page;
                slot.in_cold_queue = false;
                slot.dirty         = true;
                attach_ref(slot, w.table_row, p);
                set_table_resident(layer, w.table_row, p, true);
                set_resident(layer, host_off, slot_idx);
                scratch_patches_[layer].push_back({w.table_row, p, slot_byte_offset(slot_idx)});
                if (p == p_first && (w.pos_begin % page_tokens_) != 0u) {
                    scratch_fetch_h2d_.push_back({slot_idx, layer, host_off});
                    ++stats_.write_page_loads;
                }
            }
        }
    }

    if (!scratch_dirty_d2h_.empty()) flush_d2h_batch(scratch_dirty_d2h_, cuda);
    if (!scratch_fetch_h2d_.empty()) flush_h2d_batch(scratch_fetch_h2d_, cuda);
    for (std::uint32_t l = 0; l < num_layers_; ++l) {
        if (!scratch_patches_[l].empty()) apply_patches(l, scratch_patches_[l], cuda);
    }
}

void QsaKvMem::prepare_write_pages(std::uint32_t layer, std::span<const QsaWriteWindow> windows,
                                   CudaExecutionView cuda) {
    prepare_write_layers(layer, layer + 1, windows, /*pin_all_layers=*/false, cuda);
}

void QsaKvMem::prepare_write_pages_all_layers(std::span<const QsaWriteWindow> windows,
                                              CudaExecutionView cuda) {
    prepare_write_layers(0, num_layers_, windows, /*pin_all_layers=*/true, cuda);
}

void QsaKvMem::enqueue_completed_writebacks(std::span<const QsaWriteWindow> windows,
                                            CudaExecutionView cuda) {
    ++current_write_epoch_;
    poll_async_d2h();
    if (windows.empty()) return;

    scratch_async_d2h_.clear();
    for (std::uint32_t l = 0; l < num_layers_; ++l) {
        for (const auto& w : windows) {
            if (w.table_row < 0 || w.table_row >= max_rows_ || w.pos_end <= w.pos_begin) continue;
            const std::uint32_t p_first = w.pos_begin / page_tokens_;
            const std::uint32_t p_last  = (w.pos_end - 1u) / page_tokens_;
            for (std::uint32_t p = p_first; p <= p_last; ++p) {
                if ((p + 1u) * page_tokens_ > w.pos_end) continue;
                const std::int64_t host_off =
                    host_offsets_[static_cast<std::size_t>(w.table_row) * logical_pages_ + p];
                if (host_off < 0) continue;
                const std::uint32_t sidx = find_resident(l, host_off);
                if (sidx == kInvalidSlot) continue;
                auto& s = slots_[sidx];
                if (!s.dirty || s.d2h_inflight_gen != 0) continue;
                s.d2h_inflight_gen = UINT64_MAX;
                scratch_async_d2h_.push_back({sidx, l, host_off});
            }
        }
    }
    if (scratch_async_d2h_.empty()) return;

    const std::size_t max_per_slot = std::max<std::size_t>(1, kD2HSlotBytes / layer_stride_);
    std::size_t pos                = 0;
    bool event_recorded            = false;
    CudaDeviceScope scope(device_->device());

    for (auto& rs : async_d2h_) {
        if (pos >= scratch_async_d2h_.size()) break;
        if (rs.active) continue;
        if (!event_recorded) {
            write_ready_event_.record(cuda.stream());
            write_ready_event_.wait(d2h_stream_);
            event_recorded = true;
        }
        const std::size_t n     = std::min(max_per_slot, scratch_async_d2h_.size() - pos);
        const std::uint64_t gen = d2h_next_gen_++;
        rs.items.clear();
        rs.items.reserve(n);
        auto* dst_base = static_cast<std::byte*>(rs.buffer.data());
        auto* src_base = static_cast<const std::byte*>(hot_vram_.data());
        for (std::size_t i = 0; i < n; ++i) {
            const auto& it = scratch_async_d2h_[pos + i];
            CUDA_CHECK(cudaMemcpyAsync(
                dst_base + i * layer_stride_,
                src_base + static_cast<std::size_t>(slot_byte_offset(it.slot_idx)), layer_stride_,
                cudaMemcpyDeviceToHost, d2h_stream_));
            slots_[it.slot_idx].d2h_inflight_gen = gen;
            rs.items.push_back(it);
        }
        rs.done->record(d2h_stream_);
        rs.gen    = gen;
        rs.active = true;
        pos += n;
    }
    for (; pos < scratch_async_d2h_.size(); ++pos) {
        slots_[scratch_async_d2h_[pos].slot_idx].d2h_inflight_gen = 0;
    }
}

void QsaKvMem::materialize(std::uint32_t layer, const ops::QsaBlockSelection& selection,
                           const ops::QsaBatchView& batch, CudaExecutionView cuda) {
    if (!has_unmapped(layer) && !(prefill_warmup_enabled_ && final_prefill_chunk_)) {
        ++stats_.materialize_calls;
        ++stats_.zero_miss_fastpaths;
        ++stats_.zero_sync_fastpaths;
        if (layer == 0) {
            auto& live = ninfer::qsa_kvmem_live_telemetry();
            live.materialize_calls.store(stats_.materialize_calls, std::memory_order_relaxed);
            live.zero_miss_fast.store(stats_.zero_miss_fastpaths, std::memory_order_relaxed);
            live.zero_sync_fast.store(stats_.zero_sync_fastpaths, std::memory_order_relaxed);
            live.slots_used.store(resident_count_, std::memory_order_relaxed);
            live.hot_used_bytes.store(resident_count_ * layer_stride_,
                                      std::memory_order_relaxed);
        }
        return;
    }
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
    if (!has_unmapped(layer) && !(prefill_warmup_enabled_ && final_prefill_chunk_)) {
        ++stats_.materialize_calls;
        ++stats_.zero_miss_fastpaths;
        ++stats_.zero_sync_fastpaths;
        if (layer == 0) {
            auto& live = ninfer::qsa_kvmem_live_telemetry();
            live.materialize_calls.store(stats_.materialize_calls, std::memory_order_relaxed);
            live.zero_miss_fast.store(stats_.zero_miss_fastpaths, std::memory_order_relaxed);
            live.zero_sync_fast.store(stats_.zero_sync_fastpaths, std::memory_order_relaxed);
            live.slots_used.store(resident_count_, std::memory_order_relaxed);
            live.hot_used_bytes.store(resident_count_ * layer_stride_,
                                      std::memory_order_relaxed);
        }
        return;
    }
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
    poll_async_d2h();
    const std::int32_t total_cols = base_args.tokens * base_args.batch;
    if (total_cols <= 0) {
        ++stats_.zero_miss_fastpaths;
        return;
    }

    const auto align256 = [](std::size_t n) { return (n + 255u) & ~std::size_t(255u); };
    const std::size_t bmp_bytes =
        align256(static_cast<std::size_t>(max_rows_) * bitmap_words_ * sizeof(std::uint32_t));
    auto* dev_base = static_cast<std::byte*>(collect_dev_.data());
    auto* hst_base = static_cast<std::byte*>(collect_host_.data());

    auto& mat                     = kv_tables_->matrix(layer);
    ops::QsaKvMemCollectArgs args = base_args;
    args.page_offsets             = static_cast<const std::int64_t*>(mat.data);
    args.max_rows                 = max_rows_;
    args.logical_pages            = static_cast<std::int32_t>(logical_pages_);
    args.table_stride             = mat.nb[1] / static_cast<std::int64_t>(sizeof(std::int64_t));
    args.miss_count               = reinterpret_cast<std::uint32_t*>(dev_base);
    args.block_done_counter       = reinterpret_cast<std::uint32_t*>(dev_base + 4);
    args.used_bitmap              = reinterpret_cast<std::uint32_t*>(dev_base + 256);
    args.miss_bitmap              = reinterpret_cast<std::uint32_t*>(dev_base + 256 + bmp_bytes);
    args.miss_entries             = reinterpret_cast<std::uint32_t*>(dev_base + 256 + 2 * bmp_bytes);
    const bool do_prefill_warmup  = prefill_warmup_enabled_ && final_prefill_chunk_;
    args.max_misses               = max_misses_;
    args.block_shift              = block_shift_;
    args.force_publish_used_bitmap = do_prefill_warmup;

    std::uint32_t miss_count      = 0;
    const std::uint32_t* used_bmp = nullptr;
    const std::uint32_t* misses   = nullptr;

    if (mapped_host_ != nullptr) {
        // M2.2 Zero-copy mapped pinned fastpath!
        ++collect_seq_;
        if (collect_seq_ == 0u) collect_seq_ = 1u;
        const std::uint32_t expected = collect_seq_;

        args.mapped_seq_done      = reinterpret_cast<std::uint32_t*>(mapped_dev_);
        args.mapped_miss_count    = reinterpret_cast<std::uint32_t*>(mapped_dev_ + 64);
        args.mapped_used_bitmap   = reinterpret_cast<std::uint32_t*>(mapped_dev_ + mapped_bmp_off_);
        args.mapped_inline_misses = reinterpret_cast<std::uint32_t*>(mapped_dev_ + mapped_mis_off_);
        args.mapped_inline_cap    = kMappedInlineN;
        args.expected_seq         = expected;

        // Decode (total_cols <= 32) clears bitmaps & miss_count in-kernel -> 0 cudaMemsetAsync!
        if (total_cols > 32) {
            CUDA_CHECK(cudaMemsetAsync(dev_base, 0, 256 + 2 * bmp_bytes, cuda.stream()));
        }
        // [QSA-DIAG] 诊断开关 NINFER_QSA_DIAG=1（默认关闭，行为不变）；打印低频采样，避免拖慢/刷爆日志
        static const bool qsa_diag = [] {
            const char* e = std::getenv("NINFER_QSA_DIAG");
            return e != nullptr && e[0] == '1';
        }();
        bool qsa_diag_verbose = false;
        if (qsa_diag) {
            static std::atomic<std::uint64_t> qsa_diag_n{0};
            const std::uint64_t dn = qsa_diag_n.fetch_add(1, std::memory_order_relaxed);
            qsa_diag_verbose = (dn < 5u) || (dn % 2000u == 0u);
            if (qsa_diag_verbose) {
                std::fprintf(stderr,
                    "[QSA-DIAG] collect ENTER n=%llu seq=%u total_cols=%d bitmap_words=%d max_rows=%d "
                    "logical_pages=%d page_bytes=%zu bmp_bytes=%zu mis_off=%zu\n",
                    (unsigned long long)dn, expected, total_cols, (int)bitmap_words_, max_rows_,
                    (int)logical_pages_, (std::size_t)layer_stride_, (std::size_t)bmp_bytes,
                    (std::size_t)mapped_mis_off_);
                std::fprintf(stderr,
                    "[QSA-DIAG]   dev_base=%p mod16=%zu | mapped_dev=%p mod16=%zu | mapped_host=%p mod16=%zu\n",
                    (void*)dev_base, (std::size_t)(reinterpret_cast<std::uintptr_t>(dev_base) % 16u),
                    (void*)mapped_dev_, (std::size_t)(reinterpret_cast<std::uintptr_t>(mapped_dev_) % 16u),
                    (void*)mapped_host_, (std::size_t)(reinterpret_cast<std::uintptr_t>(mapped_host_) % 16u));
                std::fflush(stderr);
            }
            const cudaError_t pre = cudaStreamQuery(cuda.stream());
            if (pre != cudaSuccess && pre != cudaErrorNotReady) {
                std::fprintf(stderr,
                    "[QSA-DIAG] PRE-COLLECT STREAM DIRTY n=%llu: %s(%d) => 真凶在 collect 之前的 kernel\n",
                    (unsigned long long)dn, cudaGetErrorName(pre), (int)pre);
                std::fflush(stderr);
                throw std::runtime_error(std::string("QsaKvMem: pre-collect stream dirty: ") +
                                         cudaGetErrorString(pre));
            }
        }

        ops::qsa_kvmem_collect_missing(args, cuda);
#ifdef _WIN32
        // Force-flush Windows WDDM user-mode command buffer immediately so the GPU
        // executes the segment + collect kernel without waiting for WDDM batching.
        (void)cudaStreamQuery(cuda.stream());
#endif
        if (qsa_diag) {
            const cudaError_t la = cudaGetLastError();
            if (la != cudaSuccess) {
                std::fprintf(stderr, "[QSA-DIAG] collect LAUNCH error: %s(%d)\n",
                             cudaGetErrorName(la), (int)la);
                std::fflush(stderr);
            }
        }

        // Spin-poll mapped host seq_done (0 cudaMemcpyAsync, 0 cudaEventSynchronize!).
        auto* host_seq = reinterpret_cast<std::uint32_t*>(mapped_host_);
        std::atomic_ref<std::uint32_t> host_seq_ref(*host_seq);
        std::uint64_t spins = 0;
        while (host_seq_ref.load(std::memory_order_acquire) != expected) {
            cpu_relax();
            if ((++spins & 0x1FFFFFu) == 0u) {
                CudaDeviceScope scope(cuda.device());
                const cudaError_t q = cudaStreamQuery(cuda.stream());
                if (q == cudaSuccess) {
                    if (host_seq_ref.load(std::memory_order_acquire) == expected) break;
                    throw std::runtime_error("QsaKvMem: mapped collect completed without seq update");
                }
                if (q != cudaErrorNotReady) {
                    std::fprintf(stderr,
                        "[QSA-DIAG] collect FAIL @spins=%llu err=%s(%d) seq=%u total_cols=%d "
                        "bitmap_words=%d max_rows=%d logical_pages=%d\n",
                        (unsigned long long)spins, cudaGetErrorName(q), (int)q, expected,
                        total_cols, (int)bitmap_words_, max_rows_, (int)logical_pages_);
                    std::fprintf(stderr,
                        "[QSA-DIAG]   dev_base=%p mod16=%zu | mapped_dev=%p mod16=%zu | mapped_host=%p mod16=%zu\n",
                        (void*)dev_base, (std::size_t)(reinterpret_cast<std::uintptr_t>(dev_base) % 16u),
                        (void*)mapped_dev_, (std::size_t)(reinterpret_cast<std::uintptr_t>(mapped_dev_) % 16u),
                        (void*)mapped_host_, (std::size_t)(reinterpret_cast<std::uintptr_t>(mapped_host_) % 16u));
                    std::fflush(stderr);
                    throw std::runtime_error(std::string("QsaKvMem: stream error during collect: ") +
                                             cudaGetErrorString(q));
                }
            }
        }
        ++stats_.mapped_spin_waits;
        miss_count = std::atomic_ref<std::uint32_t>(
                         *reinterpret_cast<std::uint32_t*>(mapped_host_ + 64))
                         .load(std::memory_order_relaxed);
        if (miss_count == 0) {
            if (do_prefill_warmup) {
                used_bmp = reinterpret_cast<const std::uint32_t*>(
                    mapped_host_ ? (mapped_host_ + mapped_bmp_off_) : (hst_base + 256));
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
                            if (const std::uint32_t sidx = find_resident(layer, host_off);
                                sidx != kInvalidSlot) {
                                auto& slot = slots_[sidx];
                                if (slot.prefill_cold) ++stats_.prefill_warmup_promotions;
                                slot.ref_bit      = true;
                                slot.prefill_cold = false;
                            }
                        }
                    }
                }
                ninfer::qsa_kvmem_live_telemetry().prefill_warmup_promotions.store(
                    stats_.prefill_warmup_promotions, std::memory_order_relaxed);
            }
            ++stats_.zero_miss_fastpaths;
            return;
        }
        if (miss_count > max_misses_) {
            throw std::runtime_error("QsaKvMem: miss_count exceeded max_misses capacity");
        }
        used_bmp = reinterpret_cast<const std::uint32_t*>(mapped_host_ + mapped_bmp_off_);
        if (miss_count <= kMappedInlineN) {
            misses = reinterpret_cast<const std::uint32_t*>(mapped_host_ + mapped_mis_off_);
        } else {
            // Rare huge cold prefill > 4096 misses: copy full miss_entries from device.
            const std::size_t total_bytes = miss_count * sizeof(std::uint32_t);
            copy_bytes_async(collect_host_.span().subspan(256 + bmp_bytes, total_bytes),
                             collect_dev_.span().subspan(256 + 2 * bmp_bytes, total_bytes), cuda);
            readback_done_.record(cuda.stream());
            readback_done_.synchronize();
            misses = reinterpret_cast<const std::uint32_t*>(hst_base + 256 + bmp_bytes);
        }
    } else {
        // Legacy fallback if cudaHostAllocMapped unavailable.
        CUDA_CHECK(cudaMemsetAsync(dev_base, 0, 256 + 2 * bmp_bytes, cuda.stream()));
        ops::qsa_kvmem_collect_missing(args, cuda);
        const std::uint32_t inline_n = std::min<std::uint32_t>(max_misses_, kMappedInlineN);
        copy_bytes_async(collect_host_.span().subspan(0, 256 + bmp_bytes),
                         collect_dev_.span().subspan(0, 256 + bmp_bytes), cuda);
        copy_bytes_async(
            collect_host_.span().subspan(256 + bmp_bytes, inline_n * sizeof(std::uint32_t)),
            collect_dev_.span().subspan(256 + 2 * bmp_bytes, inline_n * sizeof(std::uint32_t)),
            cuda);
        readback_done_.record(cuda.stream());
        readback_done_.synchronize();
        miss_count = *reinterpret_cast<const std::uint32_t*>(hst_base);
        if (miss_count == 0) {
            if (do_prefill_warmup) {
                used_bmp = reinterpret_cast<const std::uint32_t*>(
                    mapped_host_ ? (mapped_host_ + mapped_bmp_off_) : (hst_base + 256));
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
                            if (const std::uint32_t sidx = find_resident(layer, host_off);
                                sidx != kInvalidSlot) {
                                auto& slot = slots_[sidx];
                                if (slot.prefill_cold) ++stats_.prefill_warmup_promotions;
                                slot.ref_bit      = true;
                                slot.prefill_cold = false;
                            }
                        }
                    }
                }
                ninfer::qsa_kvmem_live_telemetry().prefill_warmup_promotions.store(
                    stats_.prefill_warmup_promotions, std::memory_order_relaxed);
            }
            ++stats_.zero_miss_fastpaths;
            return;
        }
        if (miss_count > max_misses_) {
            throw std::runtime_error("QsaKvMem: miss_count exceeded max_misses capacity");
        }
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
        used_bmp = reinterpret_cast<const std::uint32_t*>(hst_base + 256);
        misses   = reinterpret_cast<const std::uint32_t*>(hst_base + 256 + bmp_bytes);
    }

    const auto cpu_started = std::chrono::steady_clock::now();
    // 1) Pin EVERY used page (hits + write pages) to current_epoch_ so eviction NEVER drops a
    //    page required by the upcoming qsa_sparse_gqa launch.
    ++current_epoch_;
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
                if (const std::uint32_t sidx = find_resident(layer, host_off); sidx != kInvalidSlot) {
                    auto& slot = slots_[sidx];
                    if (do_prefill_warmup && slot.prefill_cold) ++stats_.prefill_warmup_promotions;
                    if (!slot.ref_bit) ++stats_.twoq_promotions;
                    slot.pin_epoch    = current_epoch_;
                    slot.ref_bit      = true;
                    slot.prefill_cold = false;
                }
            }
        }
    }

    // 2) Allocate hot slots for every missing (row, logical_page), deduplicating shared prefixes!
    scratch_dirty_d2h_.clear();
    scratch_fetch_h2d_.clear();
    for (auto& vp : scratch_patches_) vp.clear();

    for (std::uint32_t i = 0; i < miss_count; ++i) {
        const std::uint32_t packed = misses[i];
        const std::int32_t r       = static_cast<std::int32_t>(packed >> 20);
        const std::uint32_t p      = packed & 0xFFFFFu;
        const std::int64_t host_off =
            host_offsets_[static_cast<std::size_t>(r) * logical_pages_ + p];
        if (host_off < 0) {
            throw std::logic_error("QsaKvMem::materialize: indexer selected unmapped logical page");
        }
        if (const std::uint32_t sidx = find_resident(layer, host_off); sidx != kInvalidSlot) {
            auto& slot = slots_[sidx];
            if (!slot.ref_bit) ++stats_.twoq_promotions;
            slot.pin_epoch    = current_epoch_;
            slot.ref_bit      = true;
            slot.prefill_cold = false;
            attach_ref(slot, r, p);
            set_table_resident(layer, r, p, true);
            scratch_patches_[layer].push_back({r, p, slot_byte_offset(sidx)});
            continue;
        }
        const std::uint32_t slot_idx =
            acquire_slot(layer, scratch_dirty_d2h_, scratch_patches_);
        auto& slot         = slots_[slot_idx];
        slot.host_offset   = host_off;
        slot.layer         = layer;
        slot.pin_epoch     = current_epoch_;
        // 2Q Probation: new misses start with ref_bit=false (protected this step by pin_epoch),
        // and promote to Protected (ref_bit=true) on their second hit!
        slot.ref_bit       = !twoq_enabled_;
        slot.prefill_cold  = false;
        slot.in_cold_queue = false;
        slot.dirty         = false;
        attach_ref(slot, r, p);
        set_table_resident(layer, r, p, true);
        set_resident(layer, host_off, slot_idx);
        scratch_fetch_h2d_.push_back({slot_idx, layer, host_off});
        scratch_patches_[layer].push_back({r, p, slot_byte_offset(slot_idx)});
        ++stats_.page_misses;
    }

    // 3) Flush evicted dirty victims D2H FIRST, then non-blocking H2D ring, then patch GPU tables!
    if (!scratch_dirty_d2h_.empty()) flush_d2h_batch(scratch_dirty_d2h_, cuda);
    if (!scratch_fetch_h2d_.empty()) flush_h2d_batch(scratch_fetch_h2d_, cuda);
    for (std::uint32_t l = 0; l < num_layers_; ++l) {
        if (!scratch_patches_[l].empty()) apply_patches(l, scratch_patches_[l], cuda);
    }
    const auto cpu_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now() - cpu_started)
                            .count();
    if (cpu_ns > 0) stats_.materialize_cpu_ns += static_cast<std::uint64_t>(cpu_ns);

    auto& live = ninfer::qsa_kvmem_live_telemetry();
    live.materialize_calls.store(stats_.materialize_calls, std::memory_order_relaxed);
    live.zero_miss_fast.store(stats_.zero_miss_fastpaths, std::memory_order_relaxed);
    live.zero_sync_fast.store(stats_.zero_sync_fastpaths, std::memory_order_relaxed);
    live.mapped_spin_waits.store(stats_.mapped_spin_waits, std::memory_order_relaxed);
    live.page_misses.store(stats_.page_misses, std::memory_order_relaxed);
    live.evictions.store(stats_.evictions, std::memory_order_relaxed);
    live.prefill_bypass_reclaims.store(stats_.prefill_bypass_reclaims, std::memory_order_relaxed);
    live.twoq_promotions.store(stats_.twoq_promotions, std::memory_order_relaxed);
    live.prefill_warmup_promotions.store(stats_.prefill_warmup_promotions, std::memory_order_relaxed);
    live.recent_window_skips.store(stats_.recent_window_skips, std::memory_order_relaxed);
    live.materialize_cpu_ns.store(stats_.materialize_cpu_ns, std::memory_order_relaxed);
    live.slots_used.store(resident_count_, std::memory_order_relaxed);
    live.hot_used_bytes.store(resident_count_ * layer_stride_, std::memory_order_relaxed);
}

} // namespace ninfer::models::qwen4
