#include "serve/metrics.h"
#include "ninfer/observability/kvmem_telemetry.h"

#include "product/speculative_options.h"
#include "product/statistics.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <locale>
#include <sstream>
#include <string_view>
#include <utility>

namespace ninfer::serve {
namespace {

std::string escape_label(std::string_view value) {
    std::string out;
    for (char c : value) {
        switch (c) {
        case '\\':
            out += "\\\\";
            break;
        case '"':
            out += "\\\"";
            break;
        case '\n':
            out += "\\n";
            break;
        default:
            out += c;
            break;
        }
    }
    return out;
}

} // namespace

void Metrics::configure(std::string model, const EngineOptions& options,
                        const StartupReport& startup, double start_seconds) {
    model_         = std::move(model);
    options_       = options;
    startup_       = startup;
    start_seconds_ = start_seconds;
}

std::string Metrics::render(const EngineSnapshot& snapshot, const ServiceSnapshot& service,
                            bool ready) const {
    const auto& stats    = snapshot.runtime;
    const auto& requests = service.counters;
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(17);
    const auto header = [&](std::string_view name, std::string_view type, std::string_view help) {
        out << "# HELP ninfer_" << name << ' ' << help << '\n'
            << "# TYPE ninfer_" << name << ' ' << type << '\n';
    };
    const auto gauge = [&](std::string_view name, auto value, std::string_view help) {
        header(name, "gauge", help);
        out << "ninfer_" << name << ' ' << value << '\n';
    };
    const auto counter = [&](std::string_view name, auto current, std::string_view help) {
        header(name, "counter", help);
        out << "ninfer_" << name << ' ' << current << '\n';
    };
    header("constraint_requests_total", "counter",
           "Settled constrained requests by language completion.");
    const char* outcomes[]    = {"terminated", "complete_interrupted", "incomplete_interrupted"};
    const char* cache_names[] = {"hit", "built", "waited"};
    for (std::size_t i = 0; i < 3; ++i)
        out << "ninfer_constraint_requests_total{outcome=\"" << outcomes[i] << "\"} "
            << requests.constraint_outcomes[i] << '\n';
    header("constraint_cache_total", "counter",
           "Compilation cache access for settled constrained requests.");
    for (std::size_t i = 0; i < 3; ++i)
        out << "ninfer_constraint_cache_total{result=\"" << cache_names[i] << "\"} "
            << requests.constraint_cache[i] << '\n';
    counter("constraint_prepare_seconds_total", requests.constraint_prepare_seconds,
            "Observed constraint preparation work.");
    counter("constraint_mask_seconds_total", requests.constraint_mask_seconds,
            "Observed CPU mask work, including lookahead rollback.");
    counter("constraint_matcher_seconds_total", requests.constraint_matcher_seconds,
            "Observed matcher acceptance and discard work.");
    counter("constraint_mask_positions_total", requests.constraint_positions,
            "Evaluated constrained prediction positions.");
    counter("constraint_mask_upload_bytes_total", requests.constraint_upload_bytes,
            "Submitted mask payload bytes.");
    counter("executor_flush_seconds_total", stats.host_work.executor_flush_ns * 1e-9,
            "Executor flush wall time, counted once per worker flush.");
    gauge("engine_ready", ready ? 1 : 0, "Whether Engine can accept work.");
    gauge("server_start_time_seconds", start_seconds_,
          "Unix time at service attachment after warmup.");
    header("model_info", "gauge", "Resident model, speculative backend and length policy.");
    out << "ninfer_model_info{model_name=\"" << escape_label(model_) << "\",speculative_backend=\""
        << product::speculative_backend_name(options_.speculative.backend)
        << "\",speculative_length_policy=\""
        << product::speculative_length_policy_name(options_.speculative.length_policy) << "\"} 1\n";
    gauge("max_concurrency", options_.max_concurrency, "Maximum resident execution lanes.");
    gauge("max_context_tokens", options_.max_context, "Per-request logical context limit.");
    gauge("spec_decode_draft_window", options_.speculative.draft_tokens,
          "Configured speculative draft window.");

#define GAUGE(field, name, help)   gauge(name, stats.field, help)
#define COUNTER(field, name, help) counter(name, stats.field, help)
    GAUGE(running_requests, "requests_running", "Resident requests, including prefill and decode.");
    GAUGE(waiting_requests, "requests_waiting", "Requests waiting for initial admission.");
    GAUGE(paused_requests, "requests_paused", "Paused requests waiting for recovery.");
    GAUGE(prefilling_requests, "requests_prefilling", "Resident requests in initial prefill.");
    GAUGE(decode_ready_requests, "requests_decode_ready", "Resident requests ready for decode.");
    GAUGE(replaying_requests, "requests_replaying",
          "Resident requests rebuilding committed history.");
    GAUGE(materializing_requests, "requests_materializing",
          "Requests with a binding transaction in progress.");
    COUNTER(prompt_tokens, "prompt_tokens_total",
            "Full input tokens counted once on initial binding.");
    COUNTER(reused_prompt_tokens, "prompt_tokens_cached_total",
            "Input tokens supplied by exact checkpoints.");
    COUNTER(computed_prefill_tokens, "prefill_tokens_total",
            "Initial input tokens actually computed, excluding Replay.");
    COUNTER(generated_tokens, "generation_tokens_total",
            "Committed output tokens, including first and control tokens.");
    COUNTER(committed_decode_tokens, "decode_tokens_total",
            "Committed decode/control tokens, excluding the first token.");
    COUNTER(replayed_tokens, "replayed_tokens_total", "History tokens recomputed during recovery.");
    COUNTER(decode_rounds, "decode_rounds_total", "Decode batch executions.");
    COUNTER(decode_row_rounds, "decode_row_rounds_total", "Sum of decode batch sizes.");
    COUNTER(preemptions, "preemptions_total", "Resource-pressure pauses.");
    COUNTER(snapshot_restores, "snapshot_restores_total",
            "Restores from complete paused snapshots.");
    COUNTER(direct_restores, "direct_restores_total",
            "Restorations needing neither a snapshot nor replay.");
    COUNTER(replay_restores, "replay_restores_total", "Recovery operations that rebuild history.");
    COUNTER(root_selections, "root_selections_total", "Initial bindings without checkpoint reuse.");
    COUNTER(checkpoint_selections, "checkpoint_selections_total",
            "Initial bindings with checkpoint reuse.");
    COUNTER(speculative_rounds, "spec_decode_rounds_total",
            "Native speculative verification rounds.");
    COUNTER(speculative_proposed_tokens, "spec_decode_proposed_tokens_total",
            "Draft candidates generated before target verification narrowing.");
    COUNTER(speculative_draft_tokens, "spec_decode_draft_tokens_total",
            "Draft tokens evaluated by native verification.");
    COUNTER(speculative_accepted_tokens, "spec_decode_accepted_tokens_total",
            "Draft tokens accepted by native verification.");
    COUNTER(speculative_bypass_steps, "spec_decode_bypass_steps_total",
            "Speculative decode row-steps with a draft grant and no verified drafts.");
    COUNTER(speculative_fallback_steps, "spec_decode_fallback_steps_total",
            "Speculative decode row-steps without a draft grant.");
    GAUGE(state_objects, "context_state_objects", "Live logical State objects.");
    GAUGE(history_objects, "context_history_objects", "Live logical histories.");
    header("context_pool_bytes", "gauge",
           "Context backing accounting by rank and domain; "
           "live/reserved/retirement/padding/free/tail are disjoint.");
    header("context_pool_reserved_detail_bytes", "gauge",
           "Relocation is part of reserved occupancy; future reservations have no physical target "
           "yet.");
    header("context_pool_live_bytes", "gauge",
           "Live Context storage by purpose; request use and cache are disjoint.");
    header("context_pool_peak_bytes", "gauge",
           "Lifetime peak physical Context occupancy by rank and domain.");
    for (const auto& pool : stats.context_pools) {
        const auto emit = [&](const char* metric, const char* kind, std::uint64_t bytes) {
            out << "ninfer_" << metric << "{rank=\"" << pool.rank << "\",domain=\""
                << product::context_domain_name(pool.domain) << "\",kind=\"" << kind << "\"} "
                << bytes << '\n';
        };
        emit("context_pool_bytes", "capacity", pool.capacity_bytes);
        emit("context_pool_bytes", "live", pool.live_bytes);
        emit("context_pool_live_bytes", "in_use", pool.in_use_bytes);
        emit("context_pool_live_bytes", "cached", pool.cached_bytes);
        emit("context_pool_bytes", "reserved", pool.reserved_bytes);
        emit("context_pool_bytes", "pending_retirement", pool.pending_retirement_bytes);
        emit("context_pool_bytes", "padding", pool.padding_bytes);
        emit("context_pool_bytes", "assigned_free", pool.assigned_free_bytes);
        emit("context_pool_bytes", "unassigned_free", pool.unassigned_free_bytes);
        emit("context_pool_bytes", "tail", pool.tail_bytes);
        emit("context_pool_reserved_detail_bytes", "relocation", pool.relocation_bytes);
        emit("context_pool_reserved_detail_bytes", "future", pool.future_reserved_bytes);
        out << "ninfer_context_pool_peak_bytes{rank=\"" << pool.rank << "\",domain=\""
            << product::context_domain_name(pool.domain) << "\"} " << pool.peak_occupied_bytes
            << '\n';
    }
    gauge("context_metadata_budget_bytes", stats.context_metadata.budget_bytes,
          "Coordinator budget for Context metadata.");
    gauge("context_metadata_allocated_bytes", stats.context_metadata.allocated_bytes,
          "Allocated Context metadata.");
    gauge("context_metadata_reserved_bytes", stats.context_metadata.reserved_bytes,
          "Reserved Context metadata.");
    header("context_kv_page_groups", "gauge", "Live logical KV page groups by history kind.");
    for (const auto& pool : stats.kv_pools)
        out << "ninfer_context_kv_page_groups{pool_id=\"" << pool.id << "\"} "
            << pool.occupied_page_groups << '\n';
#undef GAUGE
#undef COUNTER

    header("context_transfer_bytes_total", "counter", "Completed context payload transfers.");
    constexpr std::array directions{"d2h", "h2d", "d2d", "h2h", "peer_d2d"};
    for (std::size_t i = 0; i < directions.size(); ++i) {
        out << "ninfer_context_transfer_bytes_total{resource=\"state\",direction=\""
            << directions[i] << "\"} " << stats.context_transfers.state[i].bytes << '\n';
        for (const auto& pool : stats.kv_pools) {
            out << "ninfer_context_transfer_bytes_total{resource=\"kv\",pool_id=\"" << pool.id
                << "\",direction=\"" << directions[i] << "\"} "
                << stats.context_transfers.kv.at(pool.id)[i].bytes << '\n';
        }
    }
    counter("context_transfer_seconds_total", stats.actual_context_transfer_seconds,
            "Accumulated context transfer operation time.");
    header("host_work_seconds_total", "counter",
           "Coordinator call wall time, excluding scheduler yield/relock.");
    const auto host = [&](std::string_view phase, std::uint64_t value) {
        out << "ninfer_host_work_seconds_total{phase=\"" << phase << "\"} "
            << static_cast<double>(value) * 1e-9 << '\n';
    };
#define HOST(field) host(#field, stats.host_work.field##_ns)
    HOST(engine_boundary);
    HOST(session_call);
    HOST(executor_poll);
    HOST(executor_flush);
    HOST(engine_commit_output);
    HOST(engine_maintenance);
#undef HOST
    counter("scheduler_yield_seconds_total", stats.host_work.scheduler_yield_ns * 1e-9,
            "Scheduler yield/relock wall time; not a GPU interval.");
    header("requests_total", "counter",
           "Generation attempts entering preparation, by terminal outcome.");
    for (const auto& [outcome, count] : std::array{
             std::pair{"completed", requests.completed}, std::pair{"cancelled", requests.cancelled},
             std::pair{"failed", requests.failed}, std::pair{"rejected", requests.rejected}}) {
        out << "ninfer_requests_total{outcome=\"" << outcome << "\"} " << count << '\n';
    }
    counter("response_failures_total", requests.response_failures,
            "Response rendering, storage or transport failures after generation settlement.");
    const auto histogram = [&](std::string_view name, const RequestHistogram& value,
                               std::string_view help) {
        header(name, "histogram", help);
        std::uint64_t count = 0;
        for (std::size_t i = 0; i < value.bins.size(); ++i) {
            count += value.bins[i];
            out << "ninfer_" << name << "_bucket{le=\"";
            if (i == kRequestDurationBounds.size()) {
                out << "+Inf";
            } else {
                out << kRequestDurationBounds[i];
            }
            out << "\"} " << count << '\n';
        }
        out << "ninfer_" << name << "_sum " << value.sum << '\n'
            << "ninfer_" << name << "_count " << count << '\n';
    };
    histogram("time_to_first_token_seconds", requests.ttft,
              "Preparation through first committed token; observed once, before completion.");
    histogram("request_duration_seconds", requests.duration,
              "Generation request duration through settlement, including cancellation.");
    histogram("request_queue_seconds", requests.queue,
              "Initial Engine queue wait of settled generation requests.");
    header("memory_allocation_bytes", "gauge",
           "Owned backing bytes by rank, location and resource.");
    header("workspace_required_peak_bytes", "gauge",
           "Lifetime peak extent required by executed paths.");
    header("workspace_measurement_peak_bytes", "gauge",
           "Peak extent in the explicit measurement window.");
    header("memory_budget_bytes", "gauge", "Startup memory budget by rank.");
    header("memory_headroom_bytes", "gauge", "Planning headroom available to startup allocations.");
    header("memory_host_reservation_bytes", "gauge", "Required Host capacity after startup.");
    header("cuda_memory_free_bytes", "gauge", "Sampled CUDA free memory, not process-owned bytes.");
    header("system_memory_available_bytes", "gauge", "Linux MemAvailable, once per node.");
    header("resource_sample_age_seconds", "gauge",
           "Time since the coordinator received this resource sample.");
    header("ple_read_bytes_total", "counter", "Completed PLE reads, including alignment overhead.");
    header("ple_upload_bytes_total", "counter", "Submitted PLE uploads.");
    header("expert_upload_bytes_total", "counter", "Submitted expert cache uploads.");
    const auto now =
        static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                       std::chrono::steady_clock::now().time_since_epoch())
                                       .count());
    constexpr const char* kinds[] = {"prefill", "decode", "replay", "control", "score", "context"};
    header("execution_units_total", "counter",
           "Accepted execution units retired by all owning ranks.");
    header("execution_rows_total", "counter", "Rows participating in completed execution units.");
    header("execution_positions_total", "counter",
           "Scheduled model positions including draft verification.");
    header("execution_elapsed_seconds_total", "counter",
           "Coordinator accepted-to-all-rank-retired exposure.");
    for (std::size_t i = 0; i < snapshot.executions.size(); ++i) {
        const auto& value = snapshot.executions[i];
        const auto emit   = [&](const char* name, auto value) {
            out << "ninfer_" << name << "{kind=\"" << kinds[i] << "\"} " << value << '\n';
        };
        emit("execution_units_total", value.units);
        emit("execution_rows_total", value.rows);
        emit("execution_positions_total", value.scheduled_positions);
        emit("execution_elapsed_seconds_total", value.exposure.total.total_ns * 1e-9);
    }
    header("rank_gpu_interval_seconds_total", "counter",
           "Observed stream intervals; overlapping, not kernel-active time.");
    header("rank_gpu_interval_samples_total", "counter",
           "Measured executions; zero means no observation, not zero latency.");
    header("rank_host_call_seconds_total", "counter",
           "Rank execution-thread call wall time; overlaps coordinator calls.");
    header("rank_communication_calls_total", "counter",
           "Submitted communication operations across all rank groups.");
    header("rank_communication_payload_bytes_total", "counter",
           "Submitted collective API payload across all rank groups.");
    header("rank_compute_units_total", "counter",
           "Completed compute units by actual forward execution path.");
    header("communication_calls_total", "counter",
           "Successful eager enqueues or recorded graph replays, by rank and group.");
    header("communication_payload_bytes_total", "counter",
           "Collective API payload, not NIC wire traffic.");
    counter("score_jobs_total", snapshot.scoring.completed_jobs, "Completed causal scoring jobs.");
    counter("scored_tokens_total", snapshot.scoring.scored_tokens,
            "Scored targets, separate from generation.");
    counter("score_failed_jobs_total", snapshot.scoring.failed_jobs, "Failed causal scoring jobs.");
    counter("score_wall_seconds_total", snapshot.scoring.wall.total_ns * 1e-9,
            "Completed scoring-job wall time.");
    gauge("score_active_jobs", snapshot.scoring.active_jobs, "Active causal scoring jobs.");
    std::vector<std::uint32_t> sampled_nodes;
    for (const auto& rank : snapshot.ranks) {
        const auto labels =
            "rank=\"" + std::to_string(rank.rank) + "\",node=\"" + std::to_string(rank.node) + "\"";
        const auto emit = [&](std::string_view name, auto value) {
            out << "ninfer_" << name << '{' << labels << "} " << value << '\n';
        };
        const auto allocation = [&](std::string_view resource, std::string_view location,
                                    auto bytes) {
            out << "ninfer_memory_allocation_bytes{" << labels << ",resource=\"" << resource
                << "\",location=\"" << location << "\"} " << bytes << '\n';
        };
        for (std::size_t i = 0; i < rank.gpu_intervals.size(); ++i) {
            out << "ninfer_rank_gpu_interval_seconds_total{" << labels << ",interval=\""
                << kGpuIntervalNames[i] << "\"} " << rank.gpu_intervals[i].total_ns * 1e-9 << '\n';
            out << "ninfer_rank_gpu_interval_samples_total{" << labels << ",interval=\""
                << kGpuIntervalNames[i] << "\"} " << rank.gpu_intervals[i].count << '\n';
        }
        const auto host_call = [&](const char* name, auto field) {
            out << "ninfer_rank_host_call_seconds_total{" << labels << ",call=\"" << name << "\"} "
                << (rank.host.*field) * 1e-9 << '\n';
        };
        host_call("submit", &RankHostStatistics::submit_ns);
        host_call("progress", &RankHostStatistics::progress_ns);
        host_call("supply", &RankHostStatistics::supply_ns);
        host_call("commit", &RankHostStatistics::commit_ns);
        host_call("discard", &RankHostStatistics::discard_ns);
        constexpr const char* operations[] = {"all_reduce",     "broadcast", "all_gather",
                                              "reduce_scatter", "send",      "receive"};
        for (bool graph : {false, true}) {
            const auto& value = graph ? rank.communication_graph : rank.communication_eager;
            for (std::size_t i = 0; i < value.calls.size(); ++i) {
                const auto tags = labels + ",path=\"" + (graph ? "graph" : "eager") +
                                  "\",operation=\"" + operations[i] + "\"";
                out << "ninfer_rank_communication_calls_total{" << tags << "} " << value.calls[i]
                    << '\n';
                out << "ninfer_rank_communication_payload_bytes_total{" << tags << "} "
                    << value.payload_bytes[i] << '\n';
            }
        }
        constexpr const char* paths[] = {"eager", "graph", "mixed"};
        for (std::size_t i = 0; i < rank.compute_paths.size(); ++i)
            out << "ninfer_rank_compute_units_total{" << labels << ",path=\"" << paths[i] << "\"} "
                << rank.compute_paths[i] << '\n';
        for (const auto& group : rank.communication) {
            for (const auto& backend : group.backends) {
                for (auto path : {false, true}) {
                    const auto& value = path ? backend.graph : backend.eager;
                    for (std::size_t i = 0; i < value.calls.size(); ++i) {
                        const auto tags =
                            labels + ",group=\"" + std::to_string(group.group) + "\",size=\"" +
                            std::to_string(group.size) + "\",backend=\"" +
                            product::communication_backend_name(backend.backend) + "\",path=\"" +
                            (path ? "graph" : "eager") + "\",operation=\"" + operations[i] + "\"";
                        out << "ninfer_communication_calls_total{" << tags << "} " << value.calls[i]
                            << '\n';
                        out << "ninfer_communication_payload_bytes_total{" << tags << "} "
                            << value.payload_bytes[i] << '\n';
                    }
                }
            }
        }
        if (rank.rank < startup_.ranks.size()) {
            emit("memory_budget_bytes", startup_.ranks[rank.rank].limit_bytes);
            emit("memory_headroom_bytes", startup_.ranks[rank.rank].headroom_bytes);
            emit("memory_host_reservation_bytes", startup_.ranks[rank.rank].host_reservation_bytes);
        }
        const auto& a = rank.memory.allocations;
        allocation("weights", "device", a.device_weights_bytes);
        allocation("weights", "host", a.host_weights_bytes);
        allocation("persistent", "device", a.persistent_device_bytes);
        allocation("context", "device", a.context_device_bytes);
        allocation("workspace", "device", a.workspace_device_bytes);
        allocation("io", "host_pinned", a.io_pinned_bytes);
        allocation("context", "host_pinned", a.host_context_bytes);
        allocation("ple", "device", a.ple_device_bytes);
        allocation("ple", "host_pinned", a.ple_pinned_bytes);
        allocation("ple", "host", a.ple_host_bytes);
        allocation("experts", "device", a.expert_device_bytes);
        allocation("experts", "host_pinned", a.expert_pinned_bytes);
        allocation("experts", "host", a.expert_host_bytes);
        emit("workspace_required_peak_bytes", rank.memory.workspace.required_peak_bytes);
        emit("workspace_measurement_peak_bytes", rank.memory.workspace.measurement_peak_bytes);
        if (rank.received_ns && now >= rank.received_ns)
            emit("resource_sample_age_seconds", (now - rank.received_ns) * 1e-9);
        if (rank.physical_memory) {
            const auto& p = *rank.physical_memory;
            emit("cuda_memory_free_bytes", p.cuda_free_bytes);
            if (std::find(sampled_nodes.begin(), sampled_nodes.end(), rank.node) ==
                sampled_nodes.end()) {
                sampled_nodes.push_back(rank.node);
                out << "ninfer_system_memory_available_bytes{node=\"" << rank.node << "\"} "
                    << p.system_available_bytes << '\n';
            }
        }
        if (rank.memory.ple) {
            emit("ple_read_bytes_total", rank.memory.ple->read_bytes);
            emit("ple_upload_bytes_total", rank.memory.ple->uploaded_bytes);
        }
        if (rank.memory.experts) {
            emit("expert_upload_bytes_total", rank.memory.experts->uploaded_bytes);
        }
    }
    gauge("requests_preparing", service.preparing,
          "Serve requests acquiring and preparing inputs.");
    counter("requests_submitted_total", requests.submitted,
            "Parsed generation requests entering preparation.");
    counter("injected_control_tokens_total", stats.injected_control_tokens,
            "Committed Engine-injected control tokens, a subset of generated tokens.");
    counter("spec_decode_committed_draft_tokens_total", stats.speculative_committed_draft_tokens,
            "Accepted draft tokens retained after output limits, stops and cancellation.");
    header("engine_requests_total", "counter", "Engine submissions and terminal outcomes.");
    for (const auto& [name, count] : std::array{std::pair{"submitted", stats.requests.submitted},
                                                std::pair{"completed", stats.requests.completed},
                                                std::pair{"cancelled", stats.requests.cancelled},
                                                std::pair{"failed", stats.requests.failed}})
        out << "ninfer_engine_requests_total{outcome=\"" << name << "\"} " << count << '\n';
    header("spec_decode_position_tokens_total", "counter",
           "Draft and accepted tokens by zero-based position.");
    for (std::size_t i = 0; i < stats.speculative_attempted_per_position.size(); ++i) {
        out << "ninfer_spec_decode_position_tokens_total{position=\"" << i
            << "\",kind=\"attempted\"} " << stats.speculative_attempted_per_position[i] << '\n';
        out << "ninfer_spec_decode_position_tokens_total{position=\"" << i
            << "\",kind=\"accepted\"} " << stats.speculative_accepted_per_position.at(i) << '\n';
    }
    header("prefix_checkpoints", "gauge", "Advertised checkpoints by retention role.");
    header("prefix_checkpoints_total", "counter",
           "Published/released checkpoints; reclaimed is a subset of released.");
    header("prefix_adoptions_total", "counter", "Checkpoint sources adopted by new requests.");
    header("prefix_reused_tokens_total", "counter",
           "Prompt tokens reused by adopted checkpoint role.");
    for (const auto& [name, field] :
         std::array{std::pair{"input_replay", &PrefixCacheStatistics::input_replay},
                    std::pair{"long_anchor", &PrefixCacheStatistics::long_anchor},
                    std::pair{"shared_prefix", &PrefixCacheStatistics::shared_prefix},
                    std::pair{"continuation", &PrefixCacheStatistics::continuation}}) {
        const auto& value = stats.prefix_cache.*field;
        out << "ninfer_prefix_checkpoints{role=\"" << name << "\"} " << value.retained << '\n';
        out << "ninfer_prefix_adoptions_total{role=\"" << name << "\"} " << value.adopted << '\n';
        out << "ninfer_prefix_reused_tokens_total{role=\"" << name << "\"} " << value.reused_tokens
            << '\n';
        for (const auto& [action, count] : std::array{std::pair{"published", value.published},
                                                      std::pair{"released", value.released},
                                                      std::pair{"reclaimed", value.reclaimed}})
            out << "ninfer_prefix_checkpoints_total{role=\"" << name << "\",action=\"" << action
                << "\"} " << count << '\n';
    }
    header("context_resource_bytes", "gauge",
           "Physical KV/State replicas, independent of shared references.");
    header("context_resource_live_bytes", "gauge",
           "Live KV/State storage by purpose; request use and cache are disjoint.");
    for (const auto& value : stats.context_resources) {
        const auto labels =
            "rank=\"" + std::to_string(value.rank) + "\",domain=\"" +
            product::context_domain_name(value.domain) + "\",resource=\"" +
            (value.history_pool ? "kv" : "state") + "\"" +
            (value.history_pool ? ",pool_id=\"" + std::to_string(*value.history_pool) + "\"" : "");
        out << "ninfer_context_resource_bytes{" << labels << ",kind=\"live\"} " << value.live_bytes
            << '\n';
        out << "ninfer_context_resource_bytes{" << labels << ",kind=\"pending_retirement\"} "
            << value.pending_retirement_bytes << '\n';
        out << "ninfer_context_resource_live_bytes{" << labels << ",kind=\"in_use\"} "
            << value.in_use_bytes << '\n';
        out << "ninfer_context_resource_live_bytes{" << labels << ",kind=\"cached\"} "
            << value.cached_bytes << '\n';
    }
    header("placement_requests", "gauge", "Current scheduling state by attention placement.");
    header("placement_context_tokens", "gauge",
           "Logical request context lengths by placement, including paused requests.");
    for (const auto& p : stats.placements) {
        for (const auto& [name, count] :
             std::array{std::pair{"resident", p.resident}, std::pair{"prefilling", p.prefilling},
                        std::pair{"decoding", p.decoding}, std::pair{"replaying", p.replaying},
                        std::pair{"paused", p.paused}})
            out << "ninfer_placement_requests{placement=\"" << p.id << "\",kind=\"" << name
                << "\"} " << count << '\n';
        out << "ninfer_placement_context_tokens{placement=\"" << p.id << "\"} " << p.context_tokens
            << '\n';
    }
    header("execution_stage_seconds_total", "counter",
           "Coordinator execution intervals by boundary.");
    header("execution_stage_samples_total", "counter", "Observed coordinator boundary intervals.");
    header("decode_step_seconds", "histogram",
           "All-rank decode retirement latency by actual batch size; one sample per batch.");
    header("decode_stage_seconds_total", "counter",
           "Decode boundary exposure by actual batch size.");
    header("decode_stage_samples_total", "counter",
           "Decode boundary samples by actual batch size.");
    const auto stages = [&](const ExecutionCounters& value, const std::string& labels,
                            const char* prefix) {
        for (const auto& [name, field] :
             std::array{std::pair{"result", &ExecutionExposure::result},
                        std::pair{"resolution", &ExecutionExposure::resolution},
                        std::pair{"retirement", &ExecutionExposure::retirement},
                        std::pair{"total", &ExecutionExposure::total}}) {
            const auto& duration = value.exposure.*field;
            out << "ninfer_" << prefix << "_stage_seconds_total{" << labels << ",stage=\"" << name
                << "\"} " << duration.total_ns * 1e-9 << '\n';
            out << "ninfer_" << prefix << "_stage_samples_total{" << labels << ",stage=\"" << name
                << "\"} " << duration.count << '\n';
        }
    };
    header("execution_unit_seconds", "histogram", "All-rank retirement latency by execution kind.");
    const auto execution_histogram = [&](const ExecutionCounters& value, const std::string& labels,
                                         const char* name) {
        std::uint64_t count = 0;
        for (std::size_t bin = 0; bin < value.latency.bins.size(); ++bin) {
            count += value.latency.bins[bin];
            out << "ninfer_" << name << "_bucket{" << labels << ",le=\"";
            if (bin == kExecutionLatencyBoundsNs.size())
                out << "+Inf";
            else
                out << kExecutionLatencyBoundsNs[bin] * 1e-9;
            out << "\"} " << count << '\n';
        }
        out << "ninfer_" << name << "_sum{" << labels << "} "
            << value.exposure.total.total_ns * 1e-9 << '\n';
        out << "ninfer_" << name << "_count{" << labels << "} " << count << '\n';
    };
    for (std::size_t i = 0; i < snapshot.executions.size(); ++i) {
        const auto labels = "kind=\"" + std::string(kinds[i]) + "\"";
        stages(snapshot.executions[i], labels, "execution");
        execution_histogram(snapshot.executions[i], labels, "execution_unit_seconds");
    }
    for (std::size_t i = 0; i < snapshot.decode_by_batch.size(); ++i) {
        const auto labels = "batch=\"" + std::to_string(i + 1) + "\"";
        stages(snapshot.decode_by_batch[i], labels, "decode");
        execution_histogram(snapshot.decode_by_batch[i], labels, "decode_step_seconds");
    }
    header("rank_attention_work_total", "counter",
           "Target attention invocations, valid rows and valid/padded positions.");
    header("physical_memory_sample_age_seconds", "gauge",
           "Age of physical memory sample, including time retained at its producer.");
    header("vision_bytes", "gauge",
           "Vision budget and live output window by rank; subsets of owned backing.");
    header("ple_rows_total", "counter", "PLE requested, cached and shared rows.");
    header("ple_reads_total", "counter", "Completed PLE storage reads.");
    header("expert_cache_bytes", "gauge", "Expert cache capacity, used and ready bytes.");
    for (const auto& rank : snapshot.ranks) {
        for (std::size_t i = 0; i < rank.attention.size(); ++i) {
            const auto& a = rank.attention[i];
            for (const auto& [name, value] :
                 std::array{std::pair{"forwards", a.forwards}, std::pair{"rows", a.rows},
                            std::pair{"valid_positions", a.valid_positions},
                            std::pair{"scheduled_positions", a.scheduled_positions}})
                out << "ninfer_rank_attention_work_total{rank=\"" << rank.rank << "\",kind=\""
                    << kinds[i] << "\",work=\"" << name << "\"} " << value << '\n';
        }
        if (const auto age = product::physical_sample_age_ns(rank, now))
            out << "ninfer_physical_memory_sample_age_seconds{rank=\"" << rank.rank << "\"} "
                << *age * 1e-9 << '\n';
        if (rank.memory.vision) {
            const auto& v = *rank.memory.vision;
            for (const auto& [name, value] :
                 std::array{std::pair{"budget", v.budget_bytes},
                            std::pair{"output_capacity", v.output_capacity_bytes},
                            std::pair{"output_active", v.output_active_bytes}})
                out << "ninfer_vision_bytes{rank=\"" << rank.rank << "\",kind=\"" << name << "\"} "
                    << value << '\n';
        }
        if (rank.memory.ple) {
            const auto& p = *rank.memory.ple;
            for (const auto& [name, value] :
                 std::array{std::pair{"requested", p.rows}, std::pair{"cached", p.cache_hits},
                            std::pair{"shared", p.shared_rows}})
                out << "ninfer_ple_rows_total{rank=\"" << rank.rank << "\",kind=\"" << name
                    << "\"} " << value << '\n';
            out << "ninfer_ple_reads_total{rank=\"" << rank.rank << "\"} " << p.reads << '\n';
        }
        if (rank.memory.experts) {
            const auto& e = *rank.memory.experts;
            for (const auto& [name, value] :
                 std::array{std::pair{"capacity", e.cache_bytes}, std::pair{"used", e.used_bytes},
                            std::pair{"ready", e.ready_bytes}})
                out << "ninfer_expert_cache_bytes{rank=\"" << rank.rank << "\",kind=\"" << name
                    << "\"} " << value << '\n';
        }
    }
    gauge("media_live_bytes", snapshot.media.live_bytes,
          "Prepared media pinned by current consumers.");
    gauge("media_retained_bytes", snapshot.media.retained_bytes, "Retained reusable media.");
    gauge("media_queued_tasks", snapshot.media.queued_tasks, "Queued preprocessing tasks.");
    gauge("media_active_tasks", snapshot.media.active_tasks, "Active preprocessing tasks.");
    counter("media_hits_total", snapshot.media.hits, "Media cache hits.");
    counter("media_misses_total", snapshot.media.misses, "Media cache misses.");
    counter("media_singleflight_waits_total", snapshot.media.singleflight_waits,
            "Shared in-flight media preparations.");
    counter("media_evictions_total", snapshot.media.evictions, "Media cache evictions.");
    counter("context_evictions_total", stats.evicted_checkpoints,
            "Evicted checkpoints removed by reclaim.");
    counter("context_evicted_tokens_total", stats.evicted_tokens,
            "Non-overlapping prefix tokens evicted from cache.");
    counter("context_evicted_recomputed_tokens_total", stats.evicted_recomputed_tokens,
            "Input tokens recomputed after their cached prefix was previously evicted.");
    if (!stats.lanes.empty()) {
        header("lane_state", "gauge",
               "Per-lane state (0=idle,1=prefill,2=decode,3=control,4=replay).");
        for (const auto& l : stats.lanes)
            out << "ninfer_lane_state{lane=\"" << l.lane << "\"} " << static_cast<int>(l.state)
                << '\n';
        header("lane_prompt_tokens", "gauge", "Current prompt tokens on resident lane.");
        for (const auto& l : stats.lanes)
            out << "ninfer_lane_prompt_tokens{lane=\"" << l.lane << "\"} " << l.prompt_tokens
                << '\n';
        header("lane_cached_tokens", "gauge", "Current reused prompt tokens on resident lane.");
        for (const auto& l : stats.lanes)
            out << "ninfer_lane_cached_tokens{lane=\"" << l.lane << "\"} " << l.cached_tokens
                << '\n';
        header("lane_output_tokens", "gauge", "Current committed decode tokens on resident lane.");
        for (const auto& l : stats.lanes)
            out << "ninfer_lane_output_tokens{lane=\"" << l.lane << "\"} " << l.output_tokens
                << '\n';
        header("lane_prefill_tokens_total", "counter",
               "Cumulative computed prefill tokens per lane.");
        for (const auto& l : stats.lanes)
            out << "ninfer_lane_prefill_tokens_total{lane=\"" << l.lane << "\"} "
                << l.prefill_tokens_total << '\n';
        header("lane_decode_tokens_total", "counter",
               "Cumulative committed decode tokens per lane.");
        for (const auto& l : stats.lanes)
            out << "ninfer_lane_decode_tokens_total{lane=\"" << l.lane << "\"} "
                << l.decode_tokens_total << '\n';
    }
    const auto kvmem = ninfer::qsa_kvmem_live_telemetry().snapshot();
    if (kvmem.enabled) {
        header("kvmem_l1_bytes", "gauge", "QsaKvMem L1 hot VRAM pool capacity and used bytes.");
        out << "ninfer_kvmem_l1_bytes{kind=\"capacity\"} " << kvmem.hot_cap_bytes << '\n'
            << "ninfer_kvmem_l1_bytes{kind=\"used\"} " << kvmem.hot_used_bytes << '\n';
        header("kvmem_l1_slots", "gauge", "QsaKvMem L1 single-layer hot VRAM slots.");
        out << "ninfer_kvmem_l1_slots{kind=\"capacity\"} " << kvmem.slots_total << '\n'
            << "ninfer_kvmem_l1_slots{kind=\"used\"} " << kvmem.slots_used << '\n';
        gauge("kvmem_l1_host_capacity_bytes", kvmem.host_cap_bytes,
              "QsaKvMem L2 pageable Host RAM capacity bytes.");
        header("kvmem_l1_fastpaths_total", "counter", "QsaKvMem L1 materialize fastpath counters.");
        out << "ninfer_kvmem_l1_fastpaths_total{kind=\"materialize\"} " << kvmem.materialize_calls
            << '\n'
            << "ninfer_kvmem_l1_fastpaths_total{kind=\"zero_sync\"} " << kvmem.zero_sync_fast
            << '\n'
            << "ninfer_kvmem_l1_fastpaths_total{kind=\"zero_miss\"} " << kvmem.zero_miss_fast
            << '\n'
            << "ninfer_kvmem_l1_fastpaths_total{kind=\"mapped_spin\"} " << kvmem.mapped_spin_waits
            << '\n';
        counter("kvmem_l1_misses_total", kvmem.page_misses,
                "QsaKvMem L1 single-layer page misses.");
        counter("kvmem_l1_evictions_total", kvmem.evictions, "QsaKvMem L1 hot slot evictions.");
        header("kvmem_l1_transfer_bytes_total", "counter", "QsaKvMem L2<->L1 transfer bytes.");
        out << "ninfer_kvmem_l1_transfer_bytes_total{direction=\"h2d\"} " << kvmem.h2d_bytes << '\n'
            << "ninfer_kvmem_l1_transfer_bytes_total{direction=\"d2h\"} " << kvmem.d2h_bytes
            << '\n';
        counter("kvmem_l1_prefill_bypass_reclaims_total", kvmem.prefill_bypass_reclaims,
                "QsaKvMem L1 slots reclaimed from Prefill cold ring without evicting Decode hot pages.");
        counter("kvmem_l1_twoq_promotions_total", kvmem.twoq_promotions,
                "QsaKvMem L1 2Q probation-to-protected promotions.");
        out << "# HELP ninfer_kvmem_l1_h2d_copy_seconds_total Cumulative CPU memcpy seconds for L2->L1 H2D staging.\n"
            << "# TYPE ninfer_kvmem_l1_h2d_copy_seconds_total counter\n"
            << "ninfer_kvmem_l1_h2d_copy_seconds_total "
            << (static_cast<double>(kvmem.h2d_copy_ns) * 1e-9) << '\n';
        out << "# HELP ninfer_kvmem_l1_materialize_cpu_seconds_total Cumulative CPU seconds in QsaKvMem materialize post-readback.\n"
            << "# TYPE ninfer_kvmem_l1_materialize_cpu_seconds_total counter\n"
            << "ninfer_kvmem_l1_materialize_cpu_seconds_total "
            << (static_cast<double>(kvmem.materialize_cpu_ns) * 1e-9) << '\n';
        gauge("kvmem_l1_prefill_bypass_enabled", kvmem.prefill_bypass_enabled ? 1 : 0,
              "Whether QsaKvMem Prefill cold-demote bypass ring is enabled.");
        gauge("kvmem_l1_twoq_enabled", kvmem.twoq_enabled ? 1 : 0,
              "Whether QsaKvMem 2Q probation-to-protected admission is enabled.");
        gauge("kvmem_l1_page_tokens", kvmem.page_tokens,
              "QsaKvMem L1 KV page granularity in tokens (16 or 64).");
        gauge("kvmem_l1_prefill_warmup_enabled", kvmem.prefill_warmup_enabled ? 1 : 0,
              "Whether QsaKvMem final Prefill chunk hotspot warmup is enabled.");
        counter("kvmem_l1_prefill_warmup_promotions_total", kvmem.prefill_warmup_promotions,
                "QsaKvMem L1 cold Prefill slots promoted to hot during final Prefill chunk.");
        gauge("kvmem_l1_recent_window_tokens", kvmem.recent_window_tokens,
              "QsaKvMem L1 trailing local window protected from CLOCK eviction (tokens).");
        counter("kvmem_l1_recent_window_skips_total", kvmem.recent_window_skips,
                "QsaKvMem L1 CLOCK eviction skips due to recent/local window protection.");
        gauge("kvmem_l1_copy_threads", kvmem.copy_threads,
              "Configured QsaKvMem parallel CPU memcpy thread count.");
    }
    const auto attr = ninfer::optimization_attribution_telemetry().snapshot();
    gauge("qsa_indexer_key_fp8", attr.indexer_fp8_enabled ? 1 : 0,
          "Whether QSA Indexer Key FP8 E4M3 compression is enabled.");
    if (attr.indexer_page_bytes)
        gauge("qsa_indexer_page_bytes", attr.indexer_page_bytes,
              "QSA Pool-1 Indexer Key page size in bytes.");
    if (attr.ple_host_reserve_bytes)
        gauge("ple_host_reserve_bytes", attr.ple_host_reserve_bytes,
              "Configured PLE Host RAM reserve in bytes.");
    gauge("context_migration_async_worker_enabled", attr.context_async_worker_enabled ? 1 : 0,
          "Whether ContextMigration background NVMe/bounce worker thread is enabled.");
    header("context_migration_submits_total", "counter",
           "ContextMigration submit calls broken down by execution path.");
    out << "ninfer_context_migration_submits_total{mode=\"async\"} "
        << attr.context_async_submits << '\n'
        << "ninfer_context_migration_submits_total{mode=\"sync\"} "
        << attr.context_sync_submits << '\n';
    out << "# HELP ninfer_context_migration_submit_seconds_total Cumulative rank-thread seconds spent in ContextMigration::submit().\n"
        << "# TYPE ninfer_context_migration_submit_seconds_total counter\n"
        << "ninfer_context_migration_submit_seconds_total "
        << (static_cast<double>(attr.context_submit_ns) * 1e-9) << '\n';
    out << "# HELP ninfer_context_migration_worker_seconds_total Cumulative background worker seconds executing NVMe/bounce transfers.\n"
        << "# TYPE ninfer_context_migration_worker_seconds_total counter\n"
        << "ninfer_context_migration_worker_seconds_total "
        << (static_cast<double>(attr.context_worker_ns) * 1e-9) << '\n';
    gauge("spec_suffix_enabled", attr.suffix_enabled ? 1 : 0,
          "Whether CPU context suffix matching speculative drafting is enabled.");
    gauge("spec_suffix_max_probes", attr.suffix_max_probes,
          "Configured SuffixMatcher maximum hash-chain probe depth.");
    if (attr.suffix_enabled || attr.suffix_rounds_dflash || attr.suffix_rounds_hybrid ||
        attr.suffix_rounds_full_skip) {
        header("spec_suffix_rounds_total", "counter",
               "Speculative decode rounds broken down by draft source mode.");
        out << "ninfer_spec_suffix_rounds_total{mode=\"full_skip\"} "
            << attr.suffix_rounds_full_skip << '\n'
            << "ninfer_spec_suffix_rounds_total{mode=\"hybrid\"} "
            << attr.suffix_rounds_hybrid << '\n'
            << "ninfer_spec_suffix_rounds_total{mode=\"dflash_only\"} "
            << attr.suffix_rounds_dflash << '\n';
        header("spec_suffix_rows_total", "counter",
               "Speculative decode rows broken down by draft source.");
        out << "ninfer_spec_suffix_rows_total{source=\"suffix\"} " << attr.suffix_rows << '\n'
            << "ninfer_spec_suffix_rows_total{source=\"dflash\"} " << attr.dflash_rows << '\n';
        header("spec_suffix_draft_tokens_total", "counter",
               "Drafted speculative tokens broken down by source.");
        out << "ninfer_spec_suffix_draft_tokens_total{source=\"suffix\"} "
            << attr.suffix_draft_tokens << '\n'
            << "ninfer_spec_suffix_draft_tokens_total{source=\"dflash\"} "
            << attr.dflash_draft_tokens << '\n';
        header("spec_suffix_accepted_tokens_total", "counter",
               "Accepted speculative tokens broken down by source.");
        out << "ninfer_spec_suffix_accepted_tokens_total{source=\"suffix\"} "
            << attr.suffix_accepted_tokens << '\n'
            << "ninfer_spec_suffix_accepted_tokens_total{source=\"dflash\"} "
            << attr.dflash_accepted_tokens << '\n';
        out << "# HELP ninfer_spec_suffix_lookup_seconds_total Cumulative CPU time in suffix matcher.\n"
            << "# TYPE ninfer_spec_suffix_lookup_seconds_total counter\n"
            << "ninfer_spec_suffix_lookup_seconds_total "
            << (static_cast<double>(attr.suffix_lookup_ns) * 1e-9) << '\n';
        header("spec_suffix_step_seconds_total", "counter",
               "Cumulative speculative step wall seconds broken down by draft mode.");
        out << "ninfer_spec_suffix_step_seconds_total{mode=\"full_skip\"} "
            << (static_cast<double>(attr.step_ns_full_skip) * 1e-9) << '\n'
            << "ninfer_spec_suffix_step_seconds_total{mode=\"hybrid\"} "
            << (static_cast<double>(attr.step_ns_hybrid) * 1e-9) << '\n'
            << "ninfer_spec_suffix_step_seconds_total{mode=\"dflash_only\"} "
            << (static_cast<double>(attr.step_ns_dflash) * 1e-9) << '\n';
    }
    return out.str();
}

} // namespace ninfer::serve
