#include "ninfer/ops/qsa_kvmem.h"

#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

// M2.2 Single-block fused decode kernel (total_cols <= 32):
// Zeroes bitmaps + miss_count in-kernel (0 cudaMemsetAsync), scans all columns, and writes
// miss_count (+ used_bitmap & inline misses ONLY when miss_count > 0) + seq_done directly to
// mapped pinned host memory with __threadfence_system() (0 cudaMemcpyAsync, 0 cudaEventSync!).
__global__ void collect_missing_decode_kernel(QsaKvMemCollectArgs a, std::int32_t bitmap_words) {
    const std::int32_t total_cols = a.tokens * a.batch;
    const std::int32_t bmp_total  = a.max_rows * bitmap_words;

    for (std::int32_t i = static_cast<std::int32_t>(threadIdx.x); i < bmp_total;
         i += static_cast<std::int32_t>(blockDim.x)) {
        a.used_bitmap[i] = 0u;
        a.miss_bitmap[i] = 0u;
    }
    if (threadIdx.x == 0) *a.miss_count = 0u;
    __syncthreads();

    for (std::int32_t col = 0; col < total_cols; ++col) {
        std::int32_t row = -1;
        if (a.token_to_seq) {
            const std::int32_t seg = a.token_to_seq[col];
            if (seg < 0) continue;
            row = a.table_rows[seg];
        } else {
            const std::int32_t b = col / a.tokens;
            const std::int32_t t = col % a.tokens;
            if (a.valid_columns && t >= a.valid_columns[b]) continue;
            row = a.table_rows[b];
        }
        if (row < 0 || row >= a.max_rows) continue;

        const std::int32_t raw_count = a.block_counts[col];
        const std::int32_t count     = raw_count < a.budget ? raw_count : a.budget;
        if (count <= 0) continue;

        const std::int32_t* ids           = a.block_ids + static_cast<std::int64_t>(col) * a.budget;
        const std::int64_t row_table_base = static_cast<std::int64_t>(row) * a.table_stride;
        const std::int32_t row_bmp_base   = row * bitmap_words;

        for (std::int32_t i = static_cast<std::int32_t>(threadIdx.x); i < count;
             i += static_cast<std::int32_t>(blockDim.x)) {
            const std::int32_t blk = ids[i];
            if (blk < 0) continue;
            const std::int32_t page = blk >> a.block_shift; // 4-tok blocks per page (shift 4=64tok, 2=16tok)
            if (page < 0 || page >= a.logical_pages) continue;

            const std::int32_t word_idx = row_bmp_base + (page >> 5);
            const std::uint32_t mask    = 1u << (page & 31);
            atomicOr(a.used_bitmap + word_idx, mask);

            if (a.page_offsets[row_table_base + page] < 0) {
                const std::uint32_t prev = atomicOr(a.miss_bitmap + word_idx, mask);
                if ((prev & mask) == 0u) {
                    const std::uint32_t slot = atomicAdd(a.miss_count, 1u);
                    const std::uint32_t packed =
                        (static_cast<std::uint32_t>(row) << 20) | static_cast<std::uint32_t>(page);
                    if (slot < a.max_misses) a.miss_entries[slot] = packed;
                    if (slot < a.mapped_inline_cap) a.mapped_inline_misses[slot] = packed;
                }
            }
        }
    }
    __syncthreads();

    const std::uint32_t mc = *a.miss_count;
    if ((mc > 0u || a.force_publish_used_bitmap) && a.mapped_used_bitmap) {
        for (std::int32_t i = static_cast<std::int32_t>(threadIdx.x); i < bmp_total;
             i += static_cast<std::int32_t>(blockDim.x)) {
            a.mapped_used_bitmap[i] = a.used_bitmap[i];
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        *a.mapped_miss_count = mc;
        __threadfence_system();
        *a.mapped_seq_done = a.expected_seq;
        __threadfence_system();
    }
}

__global__ void collect_missing_kernel(QsaKvMemCollectArgs a, std::int32_t bitmap_words) {
    const std::int32_t col        = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t total_cols = a.tokens * a.batch;
    if (col < total_cols) {
        std::int32_t row = -1;
        if (a.token_to_seq) {
            const std::int32_t seg = a.token_to_seq[col];
            if (seg >= 0) row = a.table_rows[seg];
        } else {
            const std::int32_t b = col / a.tokens;
            const std::int32_t t = col % a.tokens;
            if (!a.valid_columns || t < a.valid_columns[b]) row = a.table_rows[b];
        }
        if (row >= 0 && row < a.max_rows) {
            const std::int32_t raw_count = a.block_counts[col];
            const std::int32_t count     = raw_count < a.budget ? raw_count : a.budget;
            if (count > 0) {
                const std::int32_t* ids = a.block_ids + static_cast<std::int64_t>(col) * a.budget;
                const std::int64_t row_table_base =
                    static_cast<std::int64_t>(row) * a.table_stride;
                const std::int32_t row_bmp_base = row * bitmap_words;

                for (std::int32_t i = static_cast<std::int32_t>(threadIdx.x); i < count;
                     i += static_cast<std::int32_t>(blockDim.x)) {
                    const std::int32_t blk = ids[i];
                    if (blk < 0) continue;
                    const std::int32_t page = blk >> a.block_shift; // 4-tok blocks per page (shift 4=64tok, 2=16tok)
                    if (page < 0 || page >= a.logical_pages) continue;

                    const std::int32_t word_idx = row_bmp_base + (page >> 5);
                    const std::uint32_t mask    = 1u << (page & 31);
                    atomicOr(a.used_bitmap + word_idx, mask);

                    if (a.page_offsets[row_table_base + page] < 0) {
                        const std::uint32_t prev = atomicOr(a.miss_bitmap + word_idx, mask);
                        if ((prev & mask) == 0u) {
                            const std::uint32_t slot = atomicAdd(a.miss_count, 1u);
                            if (slot < a.max_misses) {
                                a.miss_entries[slot] = (static_cast<std::uint32_t>(row) << 20) |
                                                       static_cast<std::uint32_t>(page);
                            }
                        }
                    }
                }
            }
        }
    }

    // M2.2 Multi-block mapped completion: last finishing block publishes directly to mapped host.
    if (a.mapped_seq_done && a.block_done_counter) {
        __shared__ bool is_last;
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence();
            const std::uint32_t finished = atomicAdd(a.block_done_counter, 1u) + 1u;
            is_last                      = (finished == static_cast<std::uint32_t>(gridDim.x));
        }
        __syncthreads();
        if (is_last) {
            const std::uint32_t mc       = *a.miss_count;
            const std::int32_t bmp_total = a.max_rows * bitmap_words;
            if ((mc > 0u || a.force_publish_used_bitmap) && a.mapped_used_bitmap) {
                for (std::int32_t i = static_cast<std::int32_t>(threadIdx.x); i < bmp_total;
                     i += static_cast<std::int32_t>(blockDim.x)) {
                    a.mapped_used_bitmap[i] = a.used_bitmap[i];
                }
            }
            if (mc > 0u) {
                const std::uint32_t copy_n =
                    mc < a.mapped_inline_cap ? mc : a.mapped_inline_cap;
                const std::uint32_t bounded = copy_n < a.max_misses ? copy_n : a.max_misses;
                if (a.mapped_inline_misses) {
                    for (std::uint32_t i = threadIdx.x; i < bounded; i += blockDim.x) {
                        a.mapped_inline_misses[i] = a.miss_entries[i];
                    }
                }
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                *a.mapped_miss_count = mc;
                __threadfence_system();
                *a.mapped_seq_done = a.expected_seq;
                __threadfence_system();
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

__global__ void scatter_h2d_kernel(std::byte* __restrict__ dst_pool,
                                   const std::byte* __restrict__ src_contiguous,
                                   const std::int64_t* __restrict__ dst_offsets,
                                   std::uint32_t num_pages, std::size_t page_bytes) {
    const std::uint32_t p = blockIdx.x;
    if (p >= num_pages) return;
    const std::byte* src = src_contiguous + static_cast<std::size_t>(p) * page_bytes;
    std::byte* dst       = dst_pool + dst_offsets[p];
    const std::uintptr_t align_mask =
        reinterpret_cast<std::uintptr_t>(src) | reinterpret_cast<std::uintptr_t>(dst);
    if ((align_mask & 15u) == 0u) {
        const std::size_t n16 = page_bytes >> 4;
        const auto* s16       = reinterpret_cast<const uint4*>(src);
        auto* d16             = reinterpret_cast<uint4*>(dst);
        for (std::size_t i = threadIdx.x; i < n16; i += blockDim.x) {
            d16[i] = s16[i];
        }
        const std::size_t tail = n16 << 4;
        for (std::size_t i = tail + threadIdx.x; i < page_bytes; i += blockDim.x) {
            dst[i] = src[i];
        }
    } else if ((align_mask & 3u) == 0u) {
        const std::size_t n4 = page_bytes >> 2;
        const auto* s4       = reinterpret_cast<const std::uint32_t*>(src);
        auto* d4             = reinterpret_cast<std::uint32_t*>(dst);
        for (std::size_t i = threadIdx.x; i < n4; i += blockDim.x) {
            d4[i] = s4[i];
        }
        const std::size_t tail = n4 << 2;
        for (std::size_t i = tail + threadIdx.x; i < page_bytes; i += blockDim.x) {
            dst[i] = src[i];
        }
    } else {
        for (std::size_t i = threadIdx.x; i < page_bytes; i += blockDim.x) {
            dst[i] = src[i];
        }
    }
}

} // namespace

void qsa_kvmem_collect_missing(const QsaKvMemCollectArgs& args, CudaExecutionView execution) {
    const std::int32_t total_cols = args.tokens * args.batch;
    if (total_cols <= 0 || args.logical_pages <= 0 || args.max_rows <= 0) return;
    const std::int32_t bitmap_words = (args.logical_pages + 31) / 32;
    CudaDeviceScope scope(execution.device());
    if (total_cols <= 32 && args.mapped_seq_done != nullptr) {
        collect_missing_decode_kernel<<<1u, 256u, 0, execution.stream()>>>(args, bitmap_words);
    } else {
        collect_missing_kernel<<<static_cast<unsigned>(total_cols), 256u, 0, execution.stream()>>>(
            args, bitmap_words);
    }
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
    const unsigned blocks = (count + 127u) / 128u;
    CudaDeviceScope scope(execution.device());
    patch_table_kernel<<<blocks, 128u, 0, execution.stream()>>>(page_offsets, table_stride, patches,
                                                                count);
    const auto err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("qsa_kvmem_patch_table launch: ") +
                                 cudaGetErrorString(err));
    }
}

void qsa_kvmem_scatter_h2d(void* dst_pool, const void* src_contiguous,
                           const std::int64_t* dst_offsets, std::uint32_t num_pages,
                           std::size_t page_bytes, CudaExecutionView execution) {
    if (!num_pages || !page_bytes) return;
    CudaDeviceScope scope(execution.device());
    scatter_h2d_kernel<<<num_pages, 256u, 0, execution.stream()>>>(
        static_cast<std::byte*>(dst_pool), static_cast<const std::byte*>(src_contiguous),
        dst_offsets, num_pages, page_bytes);
    const auto err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("qsa_kvmem_scatter_h2d launch: ") +
                                 cudaGetErrorString(err));
    }
}

} // namespace ninfer::ops
