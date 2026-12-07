#pragma once

#include "ops/common/cuda/pipeline.cuh"
#include "ops/softmax_attention/qsa/indexer/arguments.h"
#include "ops/common/quant/fp8.cuh"

namespace ninfer::ops::detail::qsa {
inline constexpr int kIndexerSimtThreads = 256;

// A CTA scores 64-key tiles for one query. Two half-tile buffers overlap the
// next paged-key load with FP32 dot products, including on a one-tile stripe.
template <bool Vector, class Arguments, int IndexHeads = kIndexHeads,
          int IndexHeadDim = kIndexHeadDim, bool KeyFp8 = false>
__global__ __launch_bounds__(kIndexerSimtThreads) void indexer_score_simt_kernel(
    const __grid_constant__ Arguments a) {
    constexpr int Threads = kIndexerSimtThreads, Lanes = IndexHeadDim / 8;
    constexpr int Tile = kIndexerKeyTile, Stage = Tile / 2;
    static_assert(Lanes == 16 || Lanes == 32);
    const int slots = a.batch * a.width;
    const int slot = blockIdx.x % slots, first = blockIdx.x / slots * Tile;
    const int visible = a.visible(slot);
    if (visible <= kIndexerSelected || first >= visible) return;

    const int segment = indexer_segment(a, slot, slot / a.width);
    const int tid = threadIdx.x, slice = tid % Lanes;
    const auto* q = a.query + a.column(slot) * IndexHeads * IndexHeadDim;
    float2 query[IndexHeads][4];
#pragma unroll
    for (int h = 0; h < IndexHeads; ++h) {
        const auto words = common::load_vec<uint4>(q + h * IndexHeadDim + slice * 8);
#pragma unroll
        for (int j = 0; j < 4; ++j)
            query[h][j] = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&words)[j]);
    }

    using KeyElem = std::conditional_t<KeyFp8, std::uint8_t, __nv_bfloat16>;
    __shared__ __align__(16) KeyElem keys[2][Stage][IndexHeadDim];
    const auto load = [&](int base, int buffer) {
#pragma unroll
        for (int i = tid; i < Stage * Lanes; i += Threads) {
            const int key = base + i / Lanes;
            if (key >= visible) continue;
            auto* dst = keys[buffer][i / Lanes] + slice * 8;
            if constexpr (KeyFp8) {
                const auto* src = a.key_fp8(segment, key) + slice * 8;
                if constexpr (Vector)
                    common::cp_async<8, Cache::ca>(dst, src);
                else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) dst[j] = src[j];
                }
            } else {
                const auto* src = a.key(segment, key) + slice * 8;
                if constexpr (Vector)
                    common::cp_async<16, Cache::cg>(dst, src);
                else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) dst[j] = src[j];
                }
            }
        }
        common::cp_commit();
    };

    const int stride = (1 + (int(gridDim.x) - 1 - slot) / slots) * Tile;
    load(first, 0);
    for (int base = first, buffer = 0; base < visible; buffer ^= 1) {
        common::cp_wait<0>();
        __syncthreads();
        const int next = base % Tile == 0 ? base + Stage : base + stride - Stage;
        if (next < visible) load(next, buffer ^ 1);
#pragma unroll
        for (int row = tid / Lanes; row < Stage; row += Threads / Lanes) {
            const int key = base + row;
            if (key >= visible) continue;
            float dot[IndexHeads]{};
            if constexpr (KeyFp8) {
                const auto raw  = common::load_vec<uint2>(keys[buffer][row] + slice * 8);
                const auto* c16 = reinterpret_cast<const std::uint16_t*>(&raw);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const auto k = common::fp8_code2_to_float2(c16[j]);
#pragma unroll
                    for (int h = 0; h < IndexHeads; ++h) {
                        dot[h] = fmaf(query[h][j].x, k.x, dot[h]);
                        dot[h] = fmaf(query[h][j].y, k.y, dot[h]);
                    }
                }
            } else {
                const auto words = common::load_vec<uint4>(keys[buffer][row] + slice * 8);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const auto k =
                        __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&words)[j]);
#pragma unroll
                    for (int h = 0; h < IndexHeads; ++h) {
                        dot[h] = fmaf(query[h][j].x, k.x, dot[h]);
                        dot[h] = fmaf(query[h][j].y, k.y, dot[h]);
                    }
                }
            }
            constexpr unsigned subgroup = 0xffffffffu >> (32 - Lanes);
            const unsigned mask         = subgroup << ((tid % 32) / Lanes * Lanes);
            float score                 = 0;
#pragma unroll
            for (int h = 0; h < IndexHeads; ++h) {
#pragma unroll
                for (int delta = Lanes / 2; delta; delta /= 2)
                    dot[h] += __shfl_down_sync(mask, dot[h], delta, Lanes);
                score += fmaxf(0.F, dot[h]);
            }
            if (slice == 0) a.scores[std::int64_t(slot) * a.columns + key] = score;
        }
        base = next;
    }
}

} // namespace ninfer::ops::detail::qsa
