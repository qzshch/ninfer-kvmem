#pragma once

// Upstream sources use GCC builtins that MSVC does not provide. This header is
// force-included into C++ translation units on Windows (/FI); it is a no-op
// elsewhere. CUDA translation units are excluded because nvcc's frontend
// defines __builtin_expect natively and would reject user redefinitions.

#ifdef _MSC_VER
#include <intrin.h>

#ifndef __builtin_unreachable
#define __builtin_unreachable() __assume(0)
#endif
#ifndef __builtin_prefetch
// MSVC's _mm_prefetch takes const char*; reinterpret_cast accepts every pointer
// type, where static_cast would reject unrelated fundamentals such as std::byte*.
#define __builtin_prefetch(address, is_write, locality) \
    _mm_prefetch(reinterpret_cast<const char*>(address), _MM_HINT_T0)
#endif

#endif // _MSC_VER
