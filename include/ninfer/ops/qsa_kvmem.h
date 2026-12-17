#pragma once

#include "core/device.h"

#include <cstdint>

namespace ninfer::ops {

struct QsaKvMemTablePatch {
    std::int32_t row           = 0;
    std::uint32_t logical_page = 0;
    std::int64_t offset        = -1;
};

struct QsaKvMemCollectArgs {
    const std::int32_t* block_ids     = nullptr; // [budget, T, B] or [budget, N]
    const std::int32_t* block_counts  = nullptr; // [T, B] or [N]
    const std::int32_t* table_rows    = nullptr; // [B] or [S]
    const std::int32_t* valid_columns = nullptr; // [B] (rect) or nullptr (ragged)
    const std::int32_t* token_to_seq  = nullptr; // nullptr (rect) or [N] (ragged)
    const std::int64_t* page_offsets  = nullptr; // [logical_pages, max_rows]
    std::int32_t budget               = 512;
    std::int32_t tokens               = 1;
    std::int32_t batch                = 1;
    std::int32_t max_rows             = 1;
    std::int32_t logical_pages        = 0;
    std::int64_t table_stride         = 0;
    std::uint32_t* used_bitmap        = nullptr; // [max_rows * bitmap_words]
    std::uint32_t* miss_bitmap        = nullptr; // [max_rows * bitmap_words]
    std::uint32_t* miss_count         = nullptr; // [1]
    std::uint32_t* miss_entries       = nullptr; // [max_misses], packed (row << 20) | logical_page
    std::uint32_t max_misses          = 0;

    // M2.2 Mapped pinned zero-copy fast sync (optional; nullptr uses legacy device-buffer path).
    std::uint32_t* mapped_seq_done      = nullptr; // device ptr to mapped host uint32_t
    std::uint32_t* mapped_miss_count    = nullptr; // device ptr to mapped host uint32_t
    std::uint32_t* mapped_used_bitmap   = nullptr; // device ptr to mapped host [max_rows * bitmap_words]
    std::uint32_t* mapped_inline_misses = nullptr; // device ptr to mapped host [mapped_inline_cap]
    std::uint32_t* block_done_counter   = nullptr; // device ptr to 1 uint32_t (zeroed before launch)
    std::uint32_t mapped_inline_cap     = 0;
    std::uint32_t expected_seq          = 0;
    std::int32_t block_shift            = 4; // 4 for 64-tok pages, 2 for 16-tok pages
    bool force_publish_used_bitmap      = false;
};

// Scans qsa_indexer block_ids on GPU, builds per-row used_bitmap, and collects deduplicated
// missing (row, logical_page) entries whose current GPU page_offsets entry is < 0.
void qsa_kvmem_collect_missing(const QsaKvMemCollectArgs& args, CudaExecutionView execution);

// Scatters batched (row, logical_page -> byte_offset) patches into a layer's GPU page_offsets matrix.
void qsa_kvmem_patch_table(std::int64_t* page_offsets, std::int64_t table_stride,
                           const QsaKvMemTablePatch* patches, std::uint32_t count,
                           CudaExecutionView execution);

// M2.2 Zero-copy GPU scatter of `num_pages` contiguous pages (each `page_bytes`) from
// `src_contiguous` (mapped pinned host memory) into `dst_pool` at `dst_offsets[p]`.
void qsa_kvmem_scatter_h2d(void* dst_pool, const void* src_contiguous,
                           const std::int64_t* dst_offsets, std::uint32_t num_pages,
                           std::size_t page_bytes, CudaExecutionView execution);

} // namespace ninfer::ops
