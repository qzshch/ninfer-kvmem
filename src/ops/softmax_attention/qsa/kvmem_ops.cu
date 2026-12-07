#include "ninfer/ops/qsa_kvmem.h"

#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

__global__ void collect_missing_kernel(QsaKvMemCollectArgs a, std::int32_t bitmap_words) {
    const std::int32_t col = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t total_cols = a.tokens * a.batch;
    if (col >= total_cols) return;

    std::int32_t row = -1;
    if (a.token_to_seq) {
        const std::int32_t seg = a.token_to_seq[col];
        if (seg < 0) return;
        row = a.table_rows[seg];
    } else {
        const std::int32_t b = col / a.tokens;
        const std::int32_t t = col % a.tokens;
        if (a.valid_columns && t >= a.valid_columns[b]) return;
        row = a.table_rows[b];
    }
    if (row < 0 || row >= a.max_rows) return;

    const std::int32_t raw_count = a.block_counts[col];
    const std::int32_t count = raw_count < a.budget ? raw_count : a.budget;
    if (count <= 0) return;

    const std::int32_t* ids = a.block_ids + static_cast<std::int64_t>(col) * a.budget;
    const std::int64_t row_table_base = static_cast<std::int64_t>(row) * a.table_stride;
    const std::int32_t row_bmp_base   = row * bitmap_words;

    for (std::int32_t i = static_cast<std::int32_t>(threadIdx.x); i < count;
         i += static_cast<std::int32_t>(blockDim.x)) {
        const std::int32_t blk = ids[i];
        if (blk < 0) continue;
        const std::int32_t page = blk >> 4; // 64 tokens/page = 16 four-token blocks
        if (page < 0 || page >= a.logical_pages) continue;

        const std::int32_t word_idx = row_bmp_base + (page >> 5);
        const std::uint32_t mask    = 1u << (page & 31);
        atomicOr(a.used_bitmap + word_idx, mask);

        if (a.page_offsets[row_table_base + page] < 0) {
            const std::uint32_t prev = atomicOr(a.miss_bitmap + word_idx, mask);
            if ((prev & mask) == 0u) {
                const std::uint32_t slot = atomicAdd(a.miss_count, 1u);
                if (slot < a.max_misses) {
                    a.miss_entries[slot] =
                        (static_cast<std::uint32_t>(row) << 20) | static_cast<std::uint32_t>(page);
                }
            }
        }
    }
}

__global__ void patch_table_kernel(std::int64_t* page_offsets, std::int64_t table_stride,
                                   const QsaKvMemTablePatch* patches, std::uint32_t count) {
    const std::uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    const auto p = patches[idx];
    page_offsets[static_cast<std::int64_t>(p.row) * table_stride + p.logical_page] = p.offset;
}

} // namespace

void qsa_kvmem_collect_missing(const QsaKvMemCollectArgs& args, CudaExecutionView execution) {
    const std::int32_t total_cols = args.tokens * args.batch;
    if (total_cols <= 0 || args.logical_pages <= 0 || args.max_rows <= 0) return;
    const std::int32_t bitmap_words = (args.logical_pages + 31) / 32;
    CudaDeviceScope scope(execution.device());
    collect_missing_kernel<<<static_cast<unsigned>(total_cols), 256, 0, execution.stream()>>>(
        args, bitmap_words);
    const auto err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("qsa_kvmem_collect_missing launch: ") +
                                 cudaGetErrorString(err));
    }
}

void qsa_kvmem_patch_table(std::int64_t* page_offsets, std::int64_t table_stride,
                           const QsaKvMemTablePatch* patches, std::uint32_t count,
                           CudaExecutionView execution) {
    if (!count) return;
    CudaDeviceScope scope(execution.device());
    const unsigned blocks = (count + 127u) / 128u;
    patch_table_kernel<<<blocks, 128, 0, execution.stream()>>>(page_offsets, table_stride, patches,
                                                               count);
    const auto err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("qsa_kvmem_patch_table launch: ") +
                                 cudaGetErrorString(err));
    }
}

} // namespace ninfer::ops
