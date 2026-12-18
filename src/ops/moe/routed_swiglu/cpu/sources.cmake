if(NINFER_TARGET STREQUAL "dgx_spark")
  target_sources(ninfer_ops PRIVATE "${CMAKE_CURRENT_LIST_DIR}/unavailable.cpp")
  return()
endif()

# Baseline entry/grouping code never inherits worker ISA flags.
set(ninfer_moe_cpu_sources
  "${CMAKE_CURRENT_LIST_DIR}/entry.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/dispatch.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/q4_q5/shapes/h2048_i512_e256_k8/dispatch.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/q4_q6/shapes/h2048_i512_e256_k8/dispatch.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/nvfp4/shapes/h2560_i640_e512_k10/dispatch.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/../../kernels/cpu/groupwise_int/launch.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/../../kernels/cpu/nvfp4/launch.cpp")

foreach(isa IN ITEMS avx2 avx512 avx512_bf16)
  if(MSVC AND isa STREQUAL "avx512_bf16")
    # MSVC has no AVX512-BF16 intrinsics; the fallback translation unit
    # satisfies the dispatch tables at link time (see the NINFER_MOE_CPU_FMA_ONLY
    # definition below, which keeps select_isa() from ever picking it).
    set(isa_sources
      "${CMAKE_CURRENT_LIST_DIR}/../../kernels/cpu/msvc_avx512_bf16_fallback.cpp")
  else()
    set(isa_sources
      "${CMAKE_CURRENT_LIST_DIR}/../../kernels/cpu/groupwise_int/${isa}.cpp"
      "${CMAKE_CURRENT_LIST_DIR}/../../kernels/cpu/nvfp4/${isa}.cpp")
  endif()
  add_library(ninfer_moe_cpu_${isa} OBJECT ${isa_sources})
  ninfer_internal_includes(ninfer_moe_cpu_${isa})
  set_target_properties(ninfer_moe_cpu_${isa} PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_link_libraries(ninfer_moe_cpu_${isa} PRIVATE ninfer_core)
  if(MSVC)
    # MSVC has no per-instruction -m flags; /arch:AVX512 enables the AVX512
    # F/BW/DQ/VL instruction set in one switch.
    if(isa STREQUAL "avx2")
      target_compile_options(ninfer_moe_cpu_${isa} PRIVATE /arch:AVX2)
    else()
      target_compile_options(ninfer_moe_cpu_${isa} PRIVATE /arch:AVX512)
    endif()
  else()
    target_compile_options(ninfer_moe_cpu_${isa} PRIVATE -mavx2 -mfma -mf16c)
    if(NOT isa STREQUAL "avx2")
      target_compile_options(ninfer_moe_cpu_${isa} PRIVATE
        -mavx512f -mavx512bw -mavx512dq -mavx512vl)
    endif()
    if(isa STREQUAL "avx512_bf16")
      target_compile_options(ninfer_moe_cpu_${isa} PRIVATE -mavx512bf16)
    endif()
  endif()
endforeach()

add_library(ninfer_moe_cpu STATIC ${ninfer_moe_cpu_sources})
ninfer_internal_includes(ninfer_moe_cpu)
if(MSVC)
  # Never select the BF16 plan at runtime; its kernels are not compiled on
  # Windows (see msvc_avx512_bf16_fallback.cpp).
  target_compile_definitions(ninfer_moe_cpu PRIVATE NINFER_MOE_CPU_FMA_ONLY)
endif()
target_link_libraries(ninfer_moe_cpu PUBLIC ninfer_core PRIVATE ninfer_cpu_executor
  ninfer_moe_cpu_avx2 ninfer_moe_cpu_avx512 ninfer_moe_cpu_avx512_bf16)
target_link_libraries(ninfer_ops PUBLIC ninfer_moe_cpu)
