#pragma once

#include <atomic>
#include <cstdint>

namespace ninfer {

struct QsaKvMemTelemetrySnapshot {
    bool enabled                    = false;
    std::uint64_t hot_cap_bytes     = 0;
    std::uint64_t hot_used_bytes    = 0;
    std::uint64_t slots_total       = 0;
    std::uint64_t slots_used        = 0;
    std::uint64_t host_cap_bytes    = 0;
    std::uint64_t materialize_calls = 0;
    std::uint64_t zero_sync_fast    = 0;
    std::uint64_t zero_miss_fast    = 0;
    std::uint64_t mapped_spin_waits = 0;
    std::uint64_t page_misses       = 0;
    std::uint64_t evictions         = 0;
    std::uint64_t dirty_writebacks  = 0;
    std::uint64_t async_writebacks  = 0;
    std::uint64_t h2d_bytes         = 0;
    std::uint64_t d2h_bytes         = 0;
};

struct QsaKvMemLiveTelemetry {
    std::atomic<std::uint64_t> enabled{0};
    std::atomic<std::uint64_t> hot_cap_bytes{0};
    std::atomic<std::uint64_t> hot_used_bytes{0};
    std::atomic<std::uint64_t> slots_total{0};
    std::atomic<std::uint64_t> slots_used{0};
    std::atomic<std::uint64_t> host_cap_bytes{0};
    std::atomic<std::uint64_t> materialize_calls{0};
    std::atomic<std::uint64_t> zero_sync_fast{0};
    std::atomic<std::uint64_t> zero_miss_fast{0};
    std::atomic<std::uint64_t> mapped_spin_waits{0};
    std::atomic<std::uint64_t> page_misses{0};
    std::atomic<std::uint64_t> evictions{0};
    std::atomic<std::uint64_t> dirty_writebacks{0};
    std::atomic<std::uint64_t> async_writebacks{0};
    std::atomic<std::uint64_t> h2d_bytes{0};
    std::atomic<std::uint64_t> d2h_bytes{0};

    [[nodiscard]] QsaKvMemTelemetrySnapshot snapshot() const noexcept {
        return {
            .enabled           = enabled.load(std::memory_order_relaxed) != 0,
            .hot_cap_bytes     = hot_cap_bytes.load(std::memory_order_relaxed),
            .hot_used_bytes    = hot_used_bytes.load(std::memory_order_relaxed),
            .slots_total       = slots_total.load(std::memory_order_relaxed),
            .slots_used        = slots_used.load(std::memory_order_relaxed),
            .host_cap_bytes    = host_cap_bytes.load(std::memory_order_relaxed),
            .materialize_calls = materialize_calls.load(std::memory_order_relaxed),
            .zero_sync_fast    = zero_sync_fast.load(std::memory_order_relaxed),
            .zero_miss_fast    = zero_miss_fast.load(std::memory_order_relaxed),
            .mapped_spin_waits = mapped_spin_waits.load(std::memory_order_relaxed),
            .page_misses       = page_misses.load(std::memory_order_relaxed),
            .evictions         = evictions.load(std::memory_order_relaxed),
            .dirty_writebacks  = dirty_writebacks.load(std::memory_order_relaxed),
            .async_writebacks  = async_writebacks.load(std::memory_order_relaxed),
            .h2d_bytes         = h2d_bytes.load(std::memory_order_relaxed),
            .d2h_bytes         = d2h_bytes.load(std::memory_order_relaxed),
        };
    }
};

inline QsaKvMemLiveTelemetry& qsa_kvmem_live_telemetry() noexcept {
    static QsaKvMemLiveTelemetry instance;
    return instance;
}

} // namespace ninfer
