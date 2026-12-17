#pragma once

#include "core/buffer.h"
#include "core/device.h"
#include "models/common/context/storage.h"
#include "models/qwen4/state/kv_cache.h"
#include "ninfer/ops/qsa.h"
#include "ninfer/ops/qsa_kvmem.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <span>
#include <thread>
#include <utility>
#include <vector>

namespace ninfer::models::qwen4 {

struct QsaWriteWindow {
    std::int32_t table_row  = -1;
    std::uint32_t pos_begin = 0;
    std::uint32_t pos_end   = 0;
    bool prefill            = false;
};

struct QsaKvMemStats {
    std::uint64_t materialize_calls   = 0;
    std::uint64_t zero_miss_fastpaths = 0;
    std::uint64_t zero_sync_fastpaths = 0;
    std::uint64_t mapped_spin_waits   = 0;
    std::uint64_t page_misses         = 0;
    std::uint64_t evictions           = 0;
    std::uint64_t dirty_writebacks    = 0;
    std::uint64_t async_writebacks    = 0;
    std::uint64_t write_page_loads    = 0;
    std::uint64_t h2d_bytes               = 0;
    std::uint64_t d2h_bytes               = 0;
    std::uint64_t prefill_bypass_reclaims = 0;
    std::uint64_t twoq_promotions         = 0;
    std::uint64_t h2d_copy_ns               = 0;
    std::uint64_t materialize_cpu_ns        = 0;
    std::uint64_t prefill_warmup_promotions = 0;
    std::uint64_t recent_window_skips       = 0;
};

struct QsaKvMemConfig {
    bool enabled               = false;
    std::size_t hot_vram_bytes = 4608ULL << 20; // 4.5 GiB unified single-layer hot KV VRAM pool
    std::size_t host_kv_bytes  = 16ULL << 30;   // 16 GiB canonical pageable Host KV backing (4x512K)
};

[[nodiscard]] QsaKvMemConfig qsa_kvmem_config_from_env();

// Unified per-layer dynamic KVMem manager for Qwen4 QSA (M2 / M2.1 / M2.2).
// - Canonical 10-layer K/V records (514 KiB/page) live in pageable Host RAM (`host_backing_`).
// - Hot single-layer K/V pages (51.4 KiB/layer) live in a unified VRAM pool (`hot_vram_`).
// - Indexer Keys (40 KiB/page) stay 100% resident in VRAM (`QsaCache::indexer_tables()`).
// - M2.1: O(1) zero-sync fastpath (`unmapped_count_ == 0`), 4-slot non-blocking H2D ring,
//   background `d2h_stream_` write-through of completed pages, and 11-segment CUDA Graph.
// - M2.2: Mapped pinned zero-copy GPU->CPU spin-poll (1 single decode kernel, 0 cudaMemsetAsync,
//   0 cudaMemcpyAsync, 0 cudaEventSynchronize on miss_count == 0 and <= 4096 misses).
class QsaKvMem final : public context::ContextKvMemHooks {
public:
    QsaKvMem(DeviceContext& device, const QsaCacheLayout& layout, std::size_t hot_vram_bytes,
             std::size_t host_kv_bytes);
    ~QsaKvMem() override;

    void bind_tables(context::ExecutionTableStorage& kv_tables);
    void reset_tables();

    [[nodiscard]] MemorySpan hot_vram() noexcept { return hot_vram_.span(); }
    [[nodiscard]] std::size_t hot_vram_bytes() const noexcept { return hot_vram_.size(); }
    [[nodiscard]] std::uint32_t slot_count() const noexcept { return num_slots_; }
    [[nodiscard]] const QsaKvMemStats& stats() const noexcept { return stats_; }

    // ContextKvMemHooks implementation:
    [[nodiscard]] std::uint32_t pool_id() const noexcept override { return kMainKvPool; }
    [[nodiscard]] MemorySpan host_backing() const noexcept override {
        return const_cast<HostBuffer&>(host_backing_).span();
    }
    void on_mapping_update(std::int32_t row, std::uint32_t logical_begin,
                           std::span<const std::int64_t> offsets,
                           CudaExecutionView execution) override;
    void on_host_copy(std::int64_t dst_offset, std::int64_t src_offset, std::size_t bytes,
                      CudaExecutionView execution) override;
    void flush_host_range(std::int64_t offset, std::size_t bytes,
                          CudaExecutionView execution) override;
    void invalidate_host_range(std::int64_t offset, std::size_t bytes,
                               CudaExecutionView execution) override;

    // Step-level active row hint for O(1) zero-sync fastpath in materialize().
    void set_active_rows(std::span<const std::int32_t> rows);
    void set_final_prefill_chunk(bool is_final) noexcept { final_prefill_chunk_ = is_final; }
    [[nodiscard]] bool has_unmapped(std::uint32_t layer) const noexcept;

    // Execution hooks (called on compute stream inside QsaRun or segmented CUDA Graph):
    void prepare_write_pages(std::uint32_t layer, std::span<const QsaWriteWindow> windows,
                             CudaExecutionView cuda);
    void prepare_write_pages_all_layers(std::span<const QsaWriteWindow> windows,
                                        CudaExecutionView cuda);
    void enqueue_completed_writebacks(std::span<const QsaWriteWindow> windows,
                                      CudaExecutionView cuda);
    void release_step_pins() noexcept { ++current_write_epoch_; }

    void materialize(std::uint32_t layer, const ops::QsaBlockSelection& selection,
                     const ops::QsaBatchView& batch, CudaExecutionView cuda);
    void materialize_ragged(std::uint32_t layer, const ops::QsaBlockSelection& selection,
                            const ops::RaggedSequenceView& ragged, const Tensor& table_rows,
                            CudaExecutionView cuda);

private:
    struct HotSlot {
        std::int64_t host_offset       = -1;
        std::uint32_t layer            = UINT32_MAX;
        std::uint64_t pin_epoch        = 0;
        std::uint64_t write_pin_epoch  = 0;
        std::uint64_t d2h_inflight_gen = 0;
        std::uint64_t slot_gen         = 0;
        bool dirty                     = false;
        bool ref_bit                   = false;
        bool prefill_cold              = false;
        bool in_cold_queue             = false;
        std::vector<std::pair<std::int32_t, std::uint32_t>> refs;
    };

    struct PendingCopy {
        std::uint32_t slot_idx;
        std::uint32_t layer;
        std::int64_t host_offset;
    };

    static constexpr std::uint32_t kInvalidSlot   = UINT32_MAX;
    static constexpr std::size_t kH2DRingSlots    = 4;
    static constexpr std::size_t kH2DSlotBytes    = 8ULL << 20;  // 8 MiB x 4 = 32 MiB ring
    static constexpr std::size_t kD2HRingSlots    = 3;
    static constexpr std::size_t kD2HSlotBytes    = 16ULL << 20; // 16 MiB x 3 = 48 MiB ring
    static constexpr std::size_t kSyncD2HBytes    = 16ULL << 20;
    static constexpr std::uint32_t kMappedInlineN = 4096u;

    struct AsyncD2HSlot {
        PinnedHostBuffer buffer;
        std::optional<CudaCompletionEvent> done;
        std::vector<PendingCopy> items;
        std::uint64_t gen = 0;
        bool active       = false;
    };

    [[nodiscard]] std::size_t subpage_index(std::int64_t host_offset) const noexcept {
        const std::size_t u   = static_cast<std::size_t>(host_offset);
        const std::size_t rec = u / record_bytes_;
        const std::size_t sub = (u % record_bytes_) / layer_stride_;
        return rec * subpages_per_record_ + sub;
    }

    [[nodiscard]] std::size_t flat_key(std::uint32_t layer,
                                       std::int64_t host_offset) const noexcept {
        return static_cast<std::size_t>(layer) * max_host_subpages_ + subpage_index(host_offset);
    }

    [[nodiscard]] std::uint32_t find_resident(std::uint32_t layer,
                                              std::int64_t host_offset) const noexcept {
        if (host_offset < 0 || layer >= num_layers_) return kInvalidSlot;
        const std::size_t sub_idx = subpage_index(host_offset);
        if (sub_idx >= max_host_subpages_) return kInvalidSlot;
        return page_to_slot_[static_cast<std::size_t>(layer) * max_host_subpages_ + sub_idx];
    }

    void set_resident(std::uint32_t layer, std::int64_t host_offset,
                      std::uint32_t slot_idx) noexcept {
        auto& entry = page_to_slot_[flat_key(layer, host_offset)];
        if (entry == kInvalidSlot) ++resident_count_;
        entry = slot_idx;
    }

    void clear_resident(std::uint32_t layer, std::int64_t host_offset) noexcept {
        auto& entry = page_to_slot_[flat_key(layer, host_offset)];
        if (entry != kInvalidSlot) {
            entry = kInvalidSlot;
            if (resident_count_ > 0) --resident_count_;
        }
    }

    [[nodiscard]] std::int64_t slot_byte_offset(std::uint32_t slot_idx) const noexcept {
        return static_cast<std::int64_t>(slot_idx) * static_cast<std::int64_t>(layer_stride_);
    }

    [[nodiscard]] std::byte* host_layer_ptr(std::int64_t host_offset,
                                            std::uint32_t layer) noexcept {
        const std::size_t u   = static_cast<std::size_t>(host_offset);
        const std::size_t rec = u / record_bytes_;
        const std::size_t sub = (u % record_bytes_) / layer_stride_;
        return static_cast<std::byte*>(host_backing_.data()) + rec * record_bytes_ +
               (static_cast<std::size_t>(layer) * subpages_per_record_ + sub) * layer_stride_;
    }

    [[nodiscard]] bool is_in_recent_window(const HotSlot& slot) const noexcept {
        if (recent_window_pages_ == 0u) return false;
        for (const auto& [r, p] : slot.refs) {
            if (r >= 0 && r < max_rows_) {
                const std::uint32_t frontier = row_frontier_page_[static_cast<std::size_t>(r)];
                if (p <= frontier && (frontier - p) < recent_window_pages_) return true;
            }
        }
        return false;
    }

    [[nodiscard]] std::size_t resident_idx(std::uint32_t layer, std::int32_t row,
                                           std::uint32_t page) const noexcept {
        return (static_cast<std::size_t>(layer) * static_cast<std::size_t>(max_rows_) +
                static_cast<std::size_t>(row)) *
                   logical_pages_ +
               page;
    }

    [[nodiscard]] bool is_table_resident(std::uint32_t layer, std::int32_t row,
                                         std::uint32_t page) const noexcept {
        return table_resident_[resident_idx(layer, row, page)] != 0;
    }

    void set_table_resident(std::uint32_t layer, std::int32_t row, std::uint32_t page,
                            bool resident) noexcept;

    void detach_ref(HotSlot& slot, std::int32_t row, std::uint32_t logical_page);
    void attach_ref(HotSlot& slot, std::int32_t row, std::uint32_t logical_page);
    void poll_async_d2h();
    void complete_async_d2h_slot(AsyncD2HSlot& slot);
    void drain_all_async_d2h();

    std::uint32_t acquire_slot(std::uint32_t active_layer, std::vector<PendingCopy>& dirty_d2h,
                               std::vector<std::vector<ops::QsaKvMemTablePatch>>& evict_patches);
    void flush_d2h_batch(std::span<const PendingCopy> items, CudaExecutionView cuda);
    void flush_h2d_batch(std::span<const PendingCopy> items, CudaExecutionView cuda);
    void run_parallel_copy(bool is_h2d, const PendingCopy* items, std::size_t count,
                           std::byte* staging_base, std::int64_t* host_offs);
    void copy_worker_loop(std::uint32_t worker_idx);
    void apply_patches(std::uint32_t layer, std::span<const ops::QsaKvMemTablePatch> patches,
                       CudaExecutionView cuda);
    void prepare_write_layers(std::uint32_t layer_begin, std::uint32_t layer_end,
                              std::span<const QsaWriteWindow> windows, bool pin_all_layers,
                              CudaExecutionView cuda);
    void materialize_impl(std::uint32_t layer, const ops::QsaKvMemCollectArgs& base_args,
                          CudaExecutionView cuda);

    DeviceContext* device_                     = nullptr;
    context::ExecutionTableStorage* kv_tables_ = nullptr;
    std::uint32_t num_layers_                  = 0;
    std::uint32_t page_tokens_                 = 64;
    std::uint32_t subpages_per_record_         = 1;
    std::int32_t block_shift_                  = 4;
    std::size_t layer_stride_                  = 0;
    std::size_t record_bytes_                  = 0;
    std::int32_t max_rows_                     = 0;
    std::uint32_t logical_pages_               = 0;
    std::uint32_t bitmap_words_                = 0;
    std::uint32_t max_misses_                  = 0;
    std::uint32_t num_slots_                   = 0;
    std::uint32_t clock_hand_                  = 0;
    std::uint64_t current_epoch_               = 0;
    std::uint64_t current_write_epoch_         = 1;
    std::size_t patch_ring_pos_                = 0;
    std::size_t xfer_patch_ring_pos_           = 0;
    std::size_t h2d_ring_pos_                  = 0;
    std::uint64_t d2h_next_gen_                = 1;
    std::uint32_t collect_seq_                 = 0;
    cudaStream_t d2h_stream_                   = nullptr;

    // M2.2 Mapped zero-copy collect readback buffer (cudaHostAllocMapped).
    std::byte* mapped_host_     = nullptr;
    std::byte* mapped_dev_      = nullptr;
    std::size_t mapped_bmp_off_ = 256;
    std::size_t mapped_mis_off_ = 0;

    struct MappedH2DSlot {
        std::byte* host_data     = nullptr;
        std::byte* dev_data      = nullptr;
        std::int64_t* host_offs  = nullptr;
        std::int64_t* dev_offs   = nullptr;
    };

    DeviceBuffer hot_vram_;
    HostBuffer host_backing_;
    std::array<PinnedHostBuffer, kH2DRingSlots> bounce_h2d_;
    std::array<MappedH2DSlot, kH2DRingSlots> mapped_h2d_{};
    bool use_mapped_h2d_ = false;
    std::array<std::optional<CudaCompletionEvent>, kH2DRingSlots> h2d_slot_done_;
    std::array<bool, kH2DRingSlots> h2d_slot_pending_{};
    PinnedHostBuffer bounce_d2h_;
    std::array<AsyncD2HSlot, kD2HRingSlots> async_d2h_;
    CudaCompletionEvent write_ready_event_;
    DeviceBuffer collect_dev_;
    PinnedHostBuffer collect_host_;
    DeviceBuffer patch_dev_;
    PinnedHostBuffer patch_host_;
    DeviceBuffer xfer_patch_dev_;
    PinnedHostBuffer xfer_patch_host_;
    CudaCompletionEvent readback_done_;
    CudaCompletionEvent xfer_done_;

    std::vector<std::int64_t> host_offsets_;
    std::vector<std::uint8_t> table_resident_;
    std::vector<std::uint32_t> unmapped_count_;
    std::vector<std::int32_t> active_rows_;

    std::vector<HotSlot> slots_;
    std::size_t max_host_pages_    = 0;
    std::size_t max_host_subpages_ = 0;
    std::size_t resident_count_    = 0;
    std::vector<std::uint32_t> page_to_slot_;
    std::vector<std::uint32_t> free_slots_;
    std::deque<std::pair<std::uint32_t, std::uint64_t>> cold_free_queue_;
    std::vector<std::uint32_t> row_frontier_page_;

    bool prefill_bypass_enabled_    = true;
    bool twoq_enabled_              = true;
    bool prefill_warmup_enabled_    = true;
    bool final_prefill_chunk_       = false;
    std::uint32_t recent_window_tokens_ = 512;
    std::uint32_t recent_window_pages_  = 0;
    std::uint32_t copy_threads_         = 4;

    struct CopyJob {
        bool is_h2d              = true;
        const PendingCopy* items = nullptr;
        std::size_t count        = 0;
        std::byte* staging_base  = nullptr;
        std::int64_t* host_offs  = nullptr;
    };
    CopyJob copy_job_{};
    std::mutex copy_mutex_;
    std::condition_variable copy_cv_;
    std::condition_variable copy_done_cv_;
    std::vector<std::thread> copy_workers_;
    std::uint64_t copy_job_gen_ = 0;
    bool copy_stop_             = false;
    std::atomic<std::uint32_t> copy_workers_done_{0};

    std::vector<PendingCopy> scratch_dirty_d2h_;
    std::vector<PendingCopy> scratch_fetch_h2d_;
    std::vector<PendingCopy> scratch_async_d2h_;
    std::vector<std::vector<ops::QsaKvMemTablePatch>> scratch_patches_;

    QsaKvMemStats stats_{};
};

} // namespace ninfer::models::qwen4
