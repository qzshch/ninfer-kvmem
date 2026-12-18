// MSVC (up to toolset 19.38) provides no AVX512-BF16 intrinsics
// (__m512bh, _mm512_dpbf16_ps), so the upstream avx512_bf16.cpp kernels cannot
// be compiled for Windows. The Windows build defines NINFER_MOE_CPU_FMA_ONLY,
// which makes select_isa() never choose the BF16 plan; these fallback entries
// exist purely so the switch tables in the shape dispatchers link. They
// delegate to the plain AVX512 path and are unreachable on MSVC builds.

#include "ops/moe/kernels/cpu/groupwise_int/work.h"
#include "ops/moe/kernels/cpu/nvfp4/work.h"

namespace ninfer::ops::detail::moe_cpu::groupwise_int {
const Kernel avx512_bf16 = avx512;
} // namespace ninfer::ops::detail::moe_cpu::groupwise_int

namespace ninfer::ops::detail::moe_cpu::nvfp4 {
void run_avx512_bf16(void* argument, const CpuWorkerContext& worker) noexcept {
    run_avx512(argument, worker);
}
} // namespace ninfer::ops::detail::moe_cpu::nvfp4
