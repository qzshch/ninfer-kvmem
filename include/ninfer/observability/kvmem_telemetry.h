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
    std::uint64_t h2d_bytes               = 0;
    std::uint64_t d2h_bytes               = 0;
    std::uint64_t prefill_bypass_reclaims = 0;
    std::uint64_t twoq_promotions         = 0;
    std::uint64_t h2d_copy_ns             = 0;
    std::uint64_t materialize_cpu_ns      = 0;
    bool prefill_bypass_enabled           = false;
    bool twoq_enabled                     = false;
    std::uint64_t copy_threads            = 1;
    std::uint64_t page_tokens             = 64;
    bool prefill_warmup_enabled           = false;
    std::uint64_t prefill_warmup_promotions = 0;
    std::uint64_t recent_window_tokens    = 0;
    std::uint64_t recent_window_skips     = 0;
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
    std::atomic<std::uint64_t> prefill_bypass_reclaims{0};
    std::atomic<std::uint64_t> twoq_promotions{0};
    std::atomic<std::uint64_t> h2d_copy_ns{0};
    std::atomic<std::uint64_t> materialize_cpu_ns{0};
    std::atomic<std::uint64_t> prefill_bypass_enabled{0};
    std::atomic<std::uint64_t> twoq_enabled{0};
    std::atomic<std::uint64_t> copy_threads{1};
    std::atomic<std::uint64_t> page_tokens{64};
    std::atomic<std::uint64_t> prefill_warmup_enabled{0};
    std::atomic<std::uint64_t> prefill_warmup_promotions{0};
    std::atomic<std::uint64_t> recent_window_tokens{0};
    std::atomic<std::uint64_t> recent_window_skips{0};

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
            .h2d_bytes               = h2d_bytes.load(std::memory_order_relaxed),
            .d2h_bytes               = d2h_bytes.load(std::memory_order_relaxed),
            .prefill_bypass_reclaims = prefill_bypass_reclaims.load(std::memory_order_relaxed),
            .twoq_promotions         = twoq_promotions.load(std::memory_order_relaxed),
            .h2d_copy_ns             = h2d_copy_ns.load(std::memory_order_relaxed),
            .materialize_cpu_ns      = materialize_cpu_ns.load(std::memory_order_relaxed),
            .prefill_bypass_enabled    = prefill_bypass_enabled.load(std::memory_order_relaxed) != 0,
            .twoq_enabled              = twoq_enabled.load(std::memory_order_relaxed) != 0,
            .copy_threads              = copy_threads.load(std::memory_order_relaxed),
            .page_tokens               = page_tokens.load(std::memory_order_relaxed),
            .prefill_warmup_enabled    = prefill_warmup_enabled.load(std::memory_order_relaxed) != 0,
            .prefill_warmup_promotions = prefill_warmup_promotions.load(std::memory_order_relaxed),
            .recent_window_tokens      = recent_window_tokens.load(std::memory_order_relaxed),
            .recent_window_skips       = recent_window_skips.load(std::memory_order_relaxed),
        };
    }
};

inline QsaKvMemLiveTelemetry& qsa_kvmem_live_telemetry() noexcept {
    static QsaKvMemLiveTelemetry instance;
    return instance;
}

struct OptimizationAttributionSnapshot {
    bool suffix_enabled                  = false;
    std::uint64_t suffix_rounds_full_skip = 0;
    std::uint64_t suffix_rounds_hybrid   = 0;
    std::uint64_t suffix_rounds_dflash   = 0;
    std::uint64_t suffix_rows            = 0;
    std::uint64_t dflash_rows            = 0;
    std::uint64_t suffix_draft_tokens    = 0;
    std::uint64_t suffix_accepted_tokens = 0;
    std::uint64_t dflash_draft_tokens    = 0;
    std::uint64_t dflash_accepted_tokens = 0;
    std::uint64_t suffix_lookup_ns       = 0;
    std::uint64_t step_ns_full_skip      = 0;
    std::uint64_t step_ns_hybrid         = 0;
    std::uint64_t step_ns_dflash         = 0;
    bool indexer_fp8_enabled               = false;
    std::uint64_t indexer_page_bytes       = 0;
    std::uint64_t ple_host_reserve_bytes   = 0;
    std::uint64_t suffix_max_probes        = 32;
    bool context_async_worker_enabled      = false;
    std::uint64_t context_async_submits    = 0;
    std::uint64_t context_sync_submits     = 0;
    std::uint64_t context_submit_ns        = 0;
    std::uint64_t context_worker_ns        = 0;
};

struct OptimizationAttributionTelemetry {
    std::atomic<std::uint64_t> suffix_enabled{0};
    std::atomic<std::uint64_t> suffix_rounds_full_skip{0};
    std::atomic<std::uint64_t> suffix_rounds_hybrid{0};
    std::atomic<std::uint64_t> suffix_rounds_dflash{0};
    std::atomic<std::uint64_t> suffix_rows{0};
    std::atomic<std::uint64_t> dflash_rows{0};
    std::atomic<std::uint64_t> suffix_draft_tokens{0};
    std::atomic<std::uint64_t> suffix_accepted_tokens{0};
    std::atomic<std::uint64_t> dflash_draft_tokens{0};
    std::atomic<std::uint64_t> dflash_accepted_tokens{0};
    std::atomic<std::uint64_t> suffix_lookup_ns{0};
    std::atomic<std::uint64_t> step_ns_full_skip{0};
    std::atomic<std::uint64_t> step_ns_hybrid{0};
    std::atomic<std::uint64_t> step_ns_dflash{0};
    std::atomic<std::uint64_t> indexer_fp8_enabled{0};
    std::atomic<std::uint64_t> indexer_page_bytes{0};
    std::atomic<std::uint64_t> ple_host_reserve_bytes{0};
    std::atomic<std::uint64_t> suffix_max_probes{32};
    std::atomic<std::uint64_t> context_async_worker_enabled{0};
    std::atomic<std::uint64_t> context_async_submits{0};
    std::atomic<std::uint64_t> context_sync_submits{0};
    std::atomic<std::uint64_t> context_submit_ns{0};
    std::atomic<std::uint64_t> context_worker_ns{0};

    [[nodiscard]] OptimizationAttributionSnapshot snapshot() const noexcept {
        return {
            .suffix_enabled          = suffix_enabled.load(std::memory_order_relaxed) != 0,
            .suffix_rounds_full_skip = suffix_rounds_full_skip.load(std::memory_order_relaxed),
            .suffix_rounds_hybrid    = suffix_rounds_hybrid.load(std::memory_order_relaxed),
            .suffix_rounds_dflash    = suffix_rounds_dflash.load(std::memory_order_relaxed),
            .suffix_rows             = suffix_rows.load(std::memory_order_relaxed),
            .dflash_rows             = dflash_rows.load(std::memory_order_relaxed),
            .suffix_draft_tokens     = suffix_draft_tokens.load(std::memory_order_relaxed),
            .suffix_accepted_tokens  = suffix_accepted_tokens.load(std::memory_order_relaxed),
            .dflash_draft_tokens     = dflash_draft_tokens.load(std::memory_order_relaxed),
            .dflash_accepted_tokens  = dflash_accepted_tokens.load(std::memory_order_relaxed),
            .suffix_lookup_ns        = suffix_lookup_ns.load(std::memory_order_relaxed),
            .step_ns_full_skip       = step_ns_full_skip.load(std::memory_order_relaxed),
            .step_ns_hybrid          = step_ns_hybrid.load(std::memory_order_relaxed),
            .step_ns_dflash          = step_ns_dflash.load(std::memory_order_relaxed),
            .indexer_fp8_enabled          = indexer_fp8_enabled.load(std::memory_order_relaxed) != 0,
            .indexer_page_bytes           = indexer_page_bytes.load(std::memory_order_relaxed),
            .ple_host_reserve_bytes       = ple_host_reserve_bytes.load(std::memory_order_relaxed),
            .suffix_max_probes            = suffix_max_probes.load(std::memory_order_relaxed),
            .context_async_worker_enabled = context_async_worker_enabled.load(std::memory_order_relaxed) != 0,
            .context_async_submits        = context_async_submits.load(std::memory_order_relaxed),
            .context_sync_submits         = context_sync_submits.load(std::memory_order_relaxed),
            .context_submit_ns            = context_submit_ns.load(std::memory_order_relaxed),
            .context_worker_ns            = context_worker_ns.load(std::memory_order_relaxed),
        };
    }
};

inline OptimizationAttributionTelemetry& optimization_attribution_telemetry() noexcept {
    static OptimizationAttributionTelemetry instance;
    return instance;
}

} // namespace ninfer
