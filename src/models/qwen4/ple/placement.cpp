#include "models/qwen4/ple/placement.h"
#include "ninfer/observability/kvmem_telemetry.h"

#include <cstdlib>
#include <stdexcept>
#include <string>

namespace ninfer::models::qwen4::ple {

std::size_t host_reserve_bytes() noexcept {
    std::size_t bytes = kHostReserveBytes;
    if (const char* env = std::getenv("NINFER_HOST_RESERVE_GIB"); env && env[0]) {
        char* end   = nullptr;
        const long v = std::strtol(env, &end, 10);
        if (end && end != env && v >= 1 && v <= 64)
            bytes = static_cast<std::size_t>(v) << 30;
    }
    ninfer::optimization_attribution_telemetry().ple_host_reserve_bytes.store(
        bytes, std::memory_order_relaxed);
    return bytes;
}

std::size_t host_execution_budget(std::size_t offered, std::size_t required_runtime,
                                  std::size_t pending_table) {
    const auto reserve = host_reserve_bytes();
    const auto net     = offered >= required_runtime ? offered - required_runtime : 0;
    if (net < reserve || pending_table > net - reserve)
        throw HostRamBudgetError(
            "PLE Host RAM budget is insufficient: " + std::to_string(pending_table) +
            " bytes of pending table backing and the " + std::to_string(reserve >> 30) +
            " GiB reserve require more than " + std::to_string(net) +
            " bytes available after other allocations");
    return offered - reserve - pending_table;
}

} // namespace ninfer::models::qwen4::ple
