add_library(ninfer_cpu STATIC
  cpu/system.cpp
  cpu/task_pool.cpp
)
ninfer_internal_includes(ninfer_cpu)
target_link_libraries(ninfer_cpu PRIVATE ${NINFER_HWLOC_TARGET} Threads::Threads)

if(NINFER_TARGET STREQUAL "rtx5090")
  add_library(ninfer_cpu_executor STATIC cpu/executor.cpp cpu/x86.cpp)
  ninfer_internal_includes(ninfer_cpu_executor)
  target_link_libraries(ninfer_cpu_executor PUBLIC ninfer_cpu)
endif()

add_library(ninfer_core STATIC
  arena.cpp
  buffer.cpp
  buffer.cu
  memory.cpp
  transfer.cpp
  transfer.cu
  device.cu
  device_memory.cpp
  dtype.cpp
  nf4.cpp
  nf4_avx512.cpp
  io/file.cpp
  io/read_queue.cpp
  gdn_replay_records.cpp
  kda_replay_records.cpp
  cyclic_kv_cache.cpp
  context_pool.cpp
  paged_kv_cache.cpp
  paged_kv_geometry.cpp
  linear_attention_state.cpp
  state_image.cpp
  layout.cpp
  tensor.cpp
  weight_view.cpp
  weight_bank.cpp
  expert_cache.cpp
  decode_graph.cpp
  decode_graph.cu
)
ninfer_internal_includes(ninfer_core)
ninfer_cuda_library(ninfer_core)
if(MSVC)
  # nf4.cpp keeps the AVX2 body; nf4_avx512.cpp is the only source that needs
  # AVX512BW/VL intrinsics. MSVC has no per-function target("...") attributes,
  # so the ISA is selected per source file. A target-wide /arch:AVX512 would let
  # the optimizer emit EVEX instructions in every C++ source of this library,
  # which faults on hosts whose CPUID does not advertise AVX-512.
  target_compile_options(ninfer_core PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/arch:AVX2>)
  set_source_files_properties(nf4_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
else()
  set_source_files_properties(nf4_avx512.cpp PROPERTIES COMPILE_OPTIONS
    "-mavx512f;-mavx512bw;-mavx512dq;-mavx512vl")
endif()
target_link_libraries(ninfer_core PUBLIC ninfer_cpu ${NINFER_CUDART_TARGET} CUDA::nvtx3 Threads::Threads)
target_link_libraries(ninfer_core PRIVATE ${NINFER_URING_TARGET})
