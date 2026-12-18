cmake_minimum_required(VERSION 3.28)

include(cmake/NinferPlatform.cmake)

project(ninfer LANGUAGES C CXX CUDA)
ninfer_validate_platform()

# --- Global settings ---------------------------------------------------------
option(NINFER_BUILD_ENGINE "Build models, frontend and Engine" ON)
option(NINFER_BUILD_APPS "Build the NInfer CLI, server and perplexity evaluator" ON)
option(BUILD_TESTING "Build NInfer tests" OFF)
option(NINFER_BUILD_BENCHMARKS "Build NInfer benchmarks" OFF)
option(NINFER_ENABLE_DISTRIBUTED "Build distributed execution and NCCL communication" OFF)

if(NINFER_BUILD_APPS AND NOT NINFER_BUILD_ENGINE)
  message(FATAL_ERROR "NINFER_BUILD_APPS requires NINFER_BUILD_ENGINE")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)        # clangd / IDE tooling
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(CMAKE_GENERATOR MATCHES "Ninja")
  set_property(GLOBAL PROPERTY JOB_POOLS ninfer_link=1)
  set(CMAKE_JOB_POOL_LINK ninfer_link)
endif()

if(MSVC)
  # CUDA 13.3's CCCL headers require the standard-conforming preprocessor
  # (their macro state is corrupted under the traditional one: cub's
  # CUB_NAMESPACE_BEGIN expands empty and the CUB headers fail to parse), and
  # spdlog's bundled fmt hard-asserts a /utf-8 execution charset. The CCCL
  # suppression macro is kept so its #error stays quiet even if the
  # preprocessor flag is reverted.
  add_compile_definitions(CCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING)
  # windows.h's min/max macros collide with std::numeric_limits<...>::max()
  # and std::min/max under the standard-conforming preprocessor (the
  # traditional PP's post-'::' macro-skip quirk had masked the collision
  # tree-wide). Define NOMINMAX for every MSVC target; per-file guards
  # (request_log.cpp, context_cost.cpp, media_acquire) stay in place and are
  # now redundant but harmless.
  add_compile_definitions(NOMINMAX)
  # MSVC rejects formal parameters with alignment greater than 16 bytes
  # (C2719). The TMA descriptor kernels carry 128-byte-aligned CUtensorMap
  # blocks through device pointer parameters, so no over-aligned by-value
  # parameter remains; the flag is kept as insurance that any residual
  # over-aligned formal parameter still compiles. Every call site passes
  # properly aligned objects, so the guarantee the diagnostic enforces
  # holds by construction.
  add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/d2FH4->)
  # Upstream host sources use GCC builtins MSVC lacks (__builtin_unreachable,
  # __builtin_prefetch); force-include the compatibility shim into every C++
  # translation unit. CUDA translation units are excluded: nvcc's frontend
  # resolves __builtin_expect itself and would reject a user redefinition.
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/FI${PROJECT_SOURCE_DIR}/src/core/compat/gcc_builtins.h>)
  if(CUDAToolkit_VERSION VERSION_LESS "13.0")
    # Work around CUDA 12.9 Windows LLP64 bug in cuda/__ptx/instructions/generated/clusterlaunchcontrol.h (long2 vs longlong2)
    add_compile_definitions($<$<COMPILE_LANGUAGE:CUDA>:_CUDA_PTX_GENERATED_CLUSTERLAUNCHCONTROL_H_>)
  endif()
  # NOTE: /Zc:preprocessor (CUDA 13.3 CC/CUB macro corruption fix) and /utf-8
  # (spdlog fmt requirement) are delivered at build time via the CL
  # environment variable, not CMake flag variables — every CMake channel
  # for them is broken or dead under the CUDA 13.3 MSBuild target:
  #   - CMAKE_CXX_FLAGS / add_compile_options: raw tokens land on the nvcc
  #     command line, and nvcc treats unknown /-form tokens as input files
  #     ("single input file is required" fatal).
  #   - CMAKE_CUDA_FLAGS: items never reach the -Xcompiler value the CUDA
  #     target builds (dead channel); multi-item lists serialize ';'-joined
  #     and cl mangles them (D9002).
  # So: set CL in the build prompt before building:
  #   set "CL=/Zc:preprocessor /utf-8 /d2FH4-"
  # cl.exe (including the host step nvcc spawns) reads CL on every
  # invocation.
endif()

# Tests also exercise product input, logging and protocol adapters.
set(NINFER_BUILD_PRODUCT_SUPPORT OFF)
if(NINFER_BUILD_ENGINE AND (NINFER_BUILD_APPS OR BUILD_TESTING))
  set(NINFER_BUILD_PRODUCT_SUPPORT ON)
endif()

include(cmake/Dependencies.cmake)
include(cmake/NinferTargets.cmake)

# Project binaries share the same libraries and CUDA runtime. These defaults are
# set after third-party targets so their build policies remain independent.
if(WIN32)
  # Windows links cudart statically so the executable is self-contained.
  set(CMAKE_CUDA_RUNTIME_LIBRARY Static)
else()
  set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
endif()
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/lib")
set(CMAKE_BUILD_RPATH_USE_ORIGIN ON)
set(CMAKE_LINK_DEPENDS_NO_SHARED ON)

# --- Subdirectories ----------------------------------------------------------
add_subdirectory(src)
if(NINFER_BUILD_APPS)
  add_subdirectory(apps)
endif()
if(BUILD_TESTING)
  enable_testing()
  add_subdirectory(tests)
endif()
if(NINFER_BUILD_BENCHMARKS)
  add_subdirectory(bench)
endif()
