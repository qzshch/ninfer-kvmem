#include "core/nf4.h"

#include <cstddef>
#include <cstdint>

#if defined(__x86_64__)
#    include <immintrin.h>
#endif

namespace ninfer {
namespace detail {

// AVX512BW + AVX512VL row decode. This is the only translation unit in
// ninfer_core that needs /arch:AVX512: MSVC has no per-function target("...")
// attributes, so the ISA has to be selected per source file (see
// src/core/CMakeLists.txt). Keeping the flag off the rest of the library
// matters because MSVC's optimizer otherwise emits EVEX instructions in every
// C++ source of ninfer_core, which faults on hosts whose CPUID does not
// advertise AVX-512.
void decode_nf4_row_avx512(const std::uint8_t* row, std::size_t width, const Nf4Bf16Lut& lut,
                           std::uint16_t* output) {
#if defined(__x86_64__)
    const auto nibble = _mm_set1_epi8(15);
    for (std::size_t group = 0; group < width / 16; ++group) {
        const auto scale   = row[width / 2 + group];
        const auto codes   = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(row + group * 8));
        const auto lo      = _mm_and_si128(codes, nibble);
        const auto hi      = _mm_and_si128(_mm_srli_epi16(codes, 4), nibble);
        const auto indices = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(lo, hi));
        const auto words =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lut.words.data() + 16 * scale));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(output + group * 16),
                            _mm256_permutexvar_epi16(indices, words));
    }
#else
    (void)row;
    (void)width;
    (void)lut;
    (void)output;
#endif
}

} // namespace detail
} // namespace ninfer
