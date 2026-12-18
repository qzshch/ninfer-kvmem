#pragma once

#include "models/qwen3_5/definition.h"

#include <string>

namespace ninfer::models::moe {
// MSVC's ABI encodes the class/struct keyword in mangled names; the keyword must
// match schedule.h's `class Plan` definition or call sites fail to link (LNK2019).
class Plan;
}

namespace ninfer::models::qwen3_5 {

// Measurement applicability, independent of checkpoint names, object IDs, payload values and
// device addresses. This key never selects or admits an execution implementation.
[[nodiscard]] std::string prefill_signature(const ModelDefinition& model,
                                            const moe::Plan* moe = nullptr,
                                            std::uint32_t chunk  = 0);

} // namespace ninfer::models::qwen3_5
