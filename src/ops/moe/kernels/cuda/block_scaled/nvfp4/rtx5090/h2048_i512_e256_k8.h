#pragma once

#include "ops/linear/kernels/fp8/fp8_a8_plan.h"
#include "ops/moe/kernels/cuda/block_scaled/clamped/launch.h"
#include "ops/moe/kernels/cuda/routing/launch.h"

#include <array>
#include <cuda_bf16.h>
#include <cstdlib>

namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048 {

using Shape       = SwiGLUH2048I512E256K8;
namespace grouped = block_scaled::clamped;

inline constexpr int kDecode = 1, kSmallBatch = 16, kSingleBlock = 32, kWide = 128;
inline constexpr int kShortLoad = 8, kMediumLoad = 32;
inline constexpr int kSharedA8 = 49;
// Every vector_batch_max() setting switches workspace families between 1 and 16
// tokens, so the sweep points bracket each candidate bound as well as the
// compile-time path changes.
inline constexpr std::array kAllocationBoundaries{kDecode + 1,  3,   5,   9,   12,
                                                  kSmallBatch + 1, kSingleBlock + 1, kSharedA8,
                                                  kWide};

// Largest token count that still uses the fused vector (SIMT) expert path. Above
// it the grouped block-scaled MMA path takes over, which streams the expert
// weights several times faster: an eight-token speculative verify round measured
// 22.8 ms on the vector path against 5.1 ms grouped, and four tokens 12.4 ms
// against 4.2 ms. The vector path therefore only stays enabled for the single
// token decode, where its one-kernel latency floor still wins.
//
// NINFER_MOE_VECTOR_MAX overrides the bound for A/B measurements; 0 also moves
// single-token decode onto the grouped path. It is read once, before any
// workspace is sized, so planning and launch always agree.
inline int vector_batch_max() {
    static const int bound = [] {
        const char* text = std::getenv("NINFER_MOE_VECTOR_MAX");
        int value        = text ? std::atoi(text) : kDecode;
        value            = value < 0 ? 0 : (value > kSmallBatch ? kSmallBatch : value);
        return value;
    }();
    return bound;
}

inline int job_columns(int tokens) { return tokens < kWide ? 32 : 64; }

inline int a4_columns(int tokens) {
    return tokens >= 3840 ? 160 : tokens >= 512 ? 128 : job_columns(tokens);
}

inline bool allow_a4(const SwiGLUProfile& profile) {
    return allows_a4(profile.gate_up_policy) && allows_a4(profile.down_policy);
}

inline bool shared_a8(int tokens, LinearPolicy policy) {
    return tokens >= kSharedA8 && allows_a8(policy);
}

struct alignas(16) SmallExpert {
    int expert;
    unsigned tokens, slots[2];
};

struct SmallGroups {
    SmallExpert* list;
    int* count;
};

struct PackedRows {
    std::uint8_t* codes;
    std::uint8_t* scales;
};

inline constexpr int kHistogramAssignments = 1024;

inline int histogram_tiles(int assignments) {
    return (assignments + kHistogramAssignments - 1) / kHistogramAssignments;
}

struct Storage {
    // The member cannot be named "small": on Windows every TU whose include chain
    // reaches the NVTX/Windows RPC headers gets rpcndr.h's legacy "#define small char".
    SmallGroups small_groups{};
    PackedRows small_input{}, small_product{};
    int* histograms = nullptr;
    grouped::Storage experts;
    __nv_bfloat16* decode_product = nullptr;
    float* vector_product         = nullptr;
    int* selected                 = nullptr;
    int* packed_routes            = nullptr;
    Tensor shared_product;
    Fp8A8Workspace shared_quantized;
};

template <class Arena>
Storage allocate(Arena& arena, const SwiGLUProfile& profile, const SwiGLUProfile* shared,
                 int tokens, ExpertSubsetKind subset) {
    Storage s;
    constexpr int H = Shape::hidden, I = Shape::intermediate, E = Shape::experts, K = Shape::top_k;
    const int assignments = K * tokens;
    if (shared) {
        s.shared_product    = arena.alloc(DType::BF16, {I, tokens});
        const int quantized = shared_a8(tokens, shared->gate_up_policy) ? H
                              : shared_a8(tokens, shared->down_policy)  ? I
                                                                        : 0;
        if (quantized) s.shared_quantized = allocate_fp8_a8_workspace(arena, tokens, quantized);
    }
    if (subset == ExpertSubsetKind::None) return s;

    const auto bytes = [&](std::size_t count) {
        return static_cast<std::uint8_t*>(arena.alloc_bytes(count).data);
    };
    const auto ints = [&](int count) {
        return static_cast<int*>(arena.alloc(DType::I32, {count}).data);
    };
    auto& e = s.experts;
    const bool vector_path = tokens <= vector_batch_max();
    if (vector_path) {
        s.decode_product =
            static_cast<__nv_bfloat16*>(arena.alloc(DType::BF16, {I, assignments}).data);
    }
    // The fused decode control kernel groups routes for every token count it
    // serves, so route groups stay allocated when experts use the path below.
    if (tokens > kDecode && tokens <= kSmallBatch) {
        s.small_groups = {static_cast<SmallExpert*>(
                              arena.alloc_bytes(sizeof(SmallExpert) * assignments).data),
                          ints(1)};
        if (vector_path && shared && allow_a4(profile)) {
            // Both precision paths share the product allocation. The packed path
            // also fits its token-major input in the retired BF16 capacity.
            static_assert(K * (I / 2 + I / 16) + H / 2 + H / 16 <=
                          K * I * sizeof(__nv_bfloat16));
            auto* data      = reinterpret_cast<std::uint8_t*>(s.decode_product);
            s.small_product = {data, data + assignments * (I / 2)};
            auto* input     = s.small_product.scales + assignments * (I / 16);
            s.small_input   = {input, input + tokens * (H / 2)};
        }
    }
    if (!vector_path) {
        const int jobs = assignments / job_columns(tokens) + E;
        e.groups       = {ints(E),           ints(E + 1), tokens > kSingleBlock ? ints(E) : nullptr,
                          ints(jobs),        ints(jobs),  ints(1),
                          ints(assignments), nullptr,     ints(3)};
        if (tokens <= kSingleBlock) s.selected = ints(1);
        // The vector and grouped projection paths use mutually exclusive representations.
        const auto product = bytes(std::size_t(assignments) * I * sizeof(float));
        // Per-CTA histograms retire at the prefix scan, before any expert writes a product.
        if (tokens > kSingleBlock) s.histograms = reinterpret_cast<int*>(product);
        s.vector_product = reinterpret_cast<float*>(product);
        e.a16_product    = {reinterpret_cast<std::uint16_t*>(product),
                            reinterpret_cast<std::uint16_t*>(product) + assignments * I};
        if (allow_a4(profile)) {
            // Packed input, product and inverse indices coexist only on the A4 route.
            static_assert((H + I) * 9 / 16 + sizeof(int) <= I * sizeof(float));
            e.product_codes      = product;
            auto* product_scales = product + assignments * (I / 2);
            e.product_scales     = product_scales;
            e.input_codes        = product_scales + assignments * (I / 16);
            auto* input_scales   = e.input_codes + assignments * (H / 2);
            e.input_scales       = input_scales;
            s.packed_routes      = reinterpret_cast<int*>(input_scales + assignments * (H / 16));
        }
    }
    if (!vector_path)
        e.routed_sum = static_cast<float*>(arena.alloc(DType::FP32, {H, tokens}).data);
    return s;
}

void launch(const Tensor& x, const SwiGLUProfile& profile, const CudaSwiGLUExperts& experts,
            const ExpertRoutes& routes, ExpertSubset subset, const ScaledSwiGLUTerm* shared,
            MoeEpilogue mode, Tensor& destination, const Storage& storage, TokenValidity validity,
            CudaExecutionView execution, bool programmatic = false, bool shared_prepared = false);

bool launch_decode_control_shared(const Tensor& x, const MoeWeights& weights,
                                  const ExpertRoutes& routes, const Tensor& coefficient,
                                  const routing::RouteStorage& router, const Storage& storage,
                                  TokenValidity validity, CudaExecutionView execution);

} // namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048
