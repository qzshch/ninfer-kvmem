#pragma once
// Windows port helper: MSVC rejects the alignas(128) CUtensorMap block as a by-value
// kernel parameter (C2719), so the port copies it into a device buffer and passes a
// pointer. Under CUDA graph capture two rules apply: (a) stream-ordered allocations must
// stay on the capturing stream, and (b) a captured H2D memcpy reads its host address at
// replay, when the function-local descriptor is long gone. Fill the block with a kernel
// whose plain-word parameters are baked into the graph node instead.
#ifdef _WIN32
#include "core/device.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>

struct alignas(8) NinferTmaDescriptorWords {
    std::uint64_t w[512];  // 4 KiB ceiling: covers the widest descriptor set in the repo
};

static __global__ void ninfer_tma_store_words_kernel(std::uint64_t* dst,
                                                     NinferTmaDescriptorWords words,
                                                     unsigned count) {
    if (threadIdx.x < count) { dst[threadIdx.x] = words.w[threadIdx.x]; }
}

inline void ninfer_tma_store_descriptor(void* device_block, const void* host_block,
                                        std::size_t bytes, cudaStream_t stream) {
    NinferTmaDescriptorWords words{};
    std::memcpy(words.w, host_block, bytes);
    const auto count = static_cast<unsigned>(bytes / 8U);
    ninfer_tma_store_words_kernel<<<1, count, 0, stream>>>(
        static_cast<std::uint64_t*>(device_block), words, count);
}

// One device-side descriptor block per launch. Ordinary captures use the stream-ordered pool,
// whose free lands after the consuming kernel. Bodies recorded to be embedded as a child graph
// node or a kernel patch take resident arena slots instead: cudaGraphAddChildGraphNode rejects a
// graph that owns memory nodes, which is what pool allocation inside a capture creates.
struct NinferTmaBlock {
    void* device = nullptr;
    cudaStream_t stream = nullptr;
    bool pooled = false;

    NinferTmaBlock(std::size_t bytes, cudaStream_t capture_stream) : stream(capture_stream) {
        if (ninfer::capture_scratch() == ninfer::CaptureScratch::Arena)
            device = ninfer::capture_arena_allocate(bytes);
        if (device == nullptr) {
            pooled = true;
            CUDA_CHECK(cudaMallocAsync(&device, bytes, stream));
        }
    }

    NinferTmaBlock(const NinferTmaBlock&)            = delete;
    NinferTmaBlock& operator=(const NinferTmaBlock&) = delete;

    ~NinferTmaBlock() {
        if (!pooled || device == nullptr) return;
        // Free on the allocating stream: a legacy-stream free is illegal while that stream is
        // capturing a graph.
        CUDA_CHECK(cudaFreeAsync(device, stream));
    }

    template <class T>
    [[nodiscard]] T* as() const noexcept {
        return static_cast<T*>(device);
    }
};
#endif
