#pragma once

#include <cmath>
#include <cstdint>
#include <limits>

namespace ninfer::ops::common::cpu {

// MSVC ships no F16C half-to-float conversion intrinsic (_cvtsh_ss), so decode
// the IEEE-754 binary16 word arithmetically. Both the normal path
// ((1 + mant * 2^-10) * 2^(exp - 15)) and the subnormal path (mant * 2^-14)
// carry at most 11 significant bits and are therefore exact in binary32.
inline float half_bits_to_float(std::uint16_t bits) noexcept {
    const std::uint32_t h    = bits;
    const float sign         = (h & 0x8000u) ? -1.F : 1.F;
    const std::uint32_t exp  = (h >> 10) & 0x1Fu;
    const std::uint32_t mant = h & 0x3FFu;
    if (exp == 31u) {
        return mant ? std::numeric_limits<float>::quiet_NaN()
                   : sign * std::numeric_limits<float>::infinity();
    }
    if (exp == 0u) return sign * float(mant) * 0x1p-14f;
    return sign * float(1u | mant) * std::ldexp(1.F, int(exp) - 25);
}

} // namespace ninfer::ops::common::cpu
