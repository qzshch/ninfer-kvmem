#pragma once

// Platform-independent unsigned 128-bit integer. On GCC/Clang this is the native
// __int128 type, so code using UInt128 is byte-for-byte the native path there.
// MSVC has no native 128-bit integer; the fallback below implements the engine's
// operation set (u64/u128 arithmetic, comparisons, shifts, division) on top of
// _umul128 and the carry intrinsics. Division is bit-at-a-time long division —
// startup-path arithmetic only, never a hot loop.

#include <cstdint>

#if defined(__SIZEOF_INT128__)

namespace ninfer {

using UInt128 = unsigned __int128;

} // namespace ninfer

#else

#include <stdexcept>

#include <intrin.h>
#include <type_traits>
#include <utility>

namespace ninfer {

class UInt128 {
public:
    UInt128() = default;
    constexpr UInt128(std::uint64_t hi, std::uint64_t lo) : hi_(hi), lo_(lo) {}
    constexpr UInt128(std::uint64_t value) : hi_(0), lo_(value) {}

    explicit operator std::uint64_t() const noexcept { return lo_; }

    [[nodiscard]] constexpr std::uint64_t hi() const noexcept { return hi_; }
    [[nodiscard]] constexpr std::uint64_t lo() const noexcept { return lo_; }

    constexpr UInt128 operator~() const noexcept { return {~hi_, ~lo_}; }

    // MSVC's carry intrinsics take the incoming carry first, write the low result through
    // the out-pointer, and return the outgoing carry — the reverse of __addcarry_u64.
    UInt128 operator+(const UInt128& other) const noexcept {
        std::uint64_t lo = 0;
        const unsigned char carry = _addcarry_u64(0, lo_, other.lo_, &lo);
        return {hi_ + other.hi_ + carry, lo};
    }

    UInt128 operator-(const UInt128& other) const noexcept {
        std::uint64_t lo = 0;
        const unsigned char borrow = _subborrow_u64(0, lo_, other.lo_, &lo);
        return {hi_ - other.hi_ - borrow, lo};
    }

    // Low 128 bits of the product, matching native wraparound semantics.
    UInt128 operator*(const UInt128& other) const noexcept {
        std::uint64_t product_hi = 0;
        const std::uint64_t lo_lo = _umul128(lo_, other.lo_, &product_hi);
        std::uint64_t cross_hi    = 0;
        const std::uint64_t cross1 = _umul128(lo_, other.hi_, &cross_hi);
        std::uint64_t cross2_hi   = 0;
        const std::uint64_t cross2 = _umul128(hi_, other.lo_, &cross2_hi);
        // The low part is exactly lo_*other.lo_ (the cross terms sit at bit 64). The high part
        // receives the low parts of the cross products; cross_hi/cross2_hi and hi_*other.hi_
        // sit at bit 128 and wrap away.
        return {product_hi + cross1 + cross2, lo_lo};
    }

    UInt128 operator<<(std::uint32_t shift) const noexcept {
        if (shift >= 128) return {};
        if (shift >= 64) return {lo_ << (shift - 64), 0};
        if (!shift) return *this;
        return {hi_ << shift | lo_ >> (64 - shift), lo_ << shift};
    }

    UInt128 operator>>(std::uint32_t shift) const noexcept {
        if (shift >= 128) return {};
        if (shift >= 64) return {0, hi_ >> (shift - 64)};
        if (!shift) return *this;
        return {hi_ >> shift, lo_ >> shift | hi_ << (64 - shift)};
    }

    UInt128& operator+=(const UInt128& other) noexcept { return *this = *this + other; }
    UInt128& operator-=(const UInt128& other) noexcept { return *this = *this - other; }
    UInt128& operator*=(const UInt128& other) noexcept { return *this = *this * other; }

    UInt128& operator/=(const UInt128& other) noexcept {
        *this = UInt128::divide(*this, other).first;
        return *this;
    }

    friend bool operator==(const UInt128& a, const UInt128& b) noexcept {
        return a.hi_ == b.hi_ && a.lo_ == b.lo_;
    }
    friend bool operator!=(const UInt128& a, const UInt128& b) noexcept {
        return !(a == b);
    }
    friend bool operator<(const UInt128& a, const UInt128& b) noexcept {
        return a.hi_ != b.hi_ ? a.hi_ < b.hi_ : a.lo_ < b.lo_;
    }
    friend bool operator<=(const UInt128& a, const UInt128& b) noexcept { return !(b < a); }
    friend bool operator>(const UInt128& a, const UInt128& b) noexcept { return b < a; }
    friend bool operator>=(const UInt128& a, const UInt128& b) noexcept { return !(a < b); }

    bool operator!() const noexcept { return hi_ == 0 && lo_ == 0; }

    // Bit-at-a-time long division. The denominator must be nonzero (throws otherwise).
    static std::pair<UInt128, UInt128> divide(UInt128 numerator, UInt128 denominator) {
        if (!denominator) throw std::domain_error("UInt128 division by zero");
        UInt128 quotient{}, remainder{};
        for (int bit = 127; bit >= 0; --bit) {
            remainder = remainder << 1;
            const bool numerator_bit = bit >= 64
                ? (numerator.hi_ >> (bit - 64)) & 1U
                : (numerator.lo_ >> bit) & 1U;
            if (numerator_bit) remainder.lo_ |= 1U;
            if (remainder >= denominator) {
                remainder -= denominator;
                if (bit >= 64)
                    quotient.hi_ |= std::uint64_t{1} << (bit - 64);
                else
                    quotient.lo_ |= std::uint64_t{1} << bit;
            }
        }
        return {quotient, remainder};
    }

private:
    std::uint64_t hi_ = 0;
    std::uint64_t lo_ = 0;
};

inline UInt128 operator/(const UInt128& a, const UInt128& b) {
    return UInt128::divide(a, b).first;
}

// Native __int128 accepts a scalar on the left-hand side (e.g. 2 * x); the member operator*
// only serves the reversed order, so mirror the native left-side case here. The integral
// constraint keeps UInt128 * UInt128 on the member operator.
template <class Scalar>
    requires(std::is_integral_v<Scalar>)
[[nodiscard]] inline UInt128 operator*(const Scalar& lhs, const UInt128& rhs) {
    return UInt128(static_cast<std::uint64_t>(lhs)) * rhs;
}

inline UInt128 operator%(const UInt128& a, const UInt128& b) noexcept {
    return UInt128::divide(a, b).second;
}

} // namespace ninfer

#endif
