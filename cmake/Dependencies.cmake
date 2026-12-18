find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)
if(NINFER_ENABLE_DISTRIBUTED)
  find_path(NCCL_INCLUDE_DIR nccl.h REQUIRED)
  find_library(NCCL_LIBRARY NAMES nccl REQUIRED)
  add_library(ninfer::nccl UNKNOWN IMPORTED GLOBAL)
  set_target_properties(ninfer::nccl PROPERTIES
    IMPORTED_LOCATION "${NCCL_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${NCCL_INCLUDE_DIR}")
endif()

# Platform-specific dependency resolution. Linux resolves hwloc/liburing via
# pkg-config; Windows has no port of either (the engine substitutes the
# Windows APIs: processor topology queries and IOCP), so link-less stub
# targets keep the source CMakeLists platform-neutral.
if(WIN32)
  # Windows links cudart statically so the executable is self-contained.
  set(NINFER_CUDART_TARGET CUDA::cudart_static)
  add_library(ninfer_hwloc_stub INTERFACE IMPORTED GLOBAL)
  add_library(ninfer_uring_stub INTERFACE IMPORTED GLOBAL)
  set(NINFER_HWLOC_TARGET ninfer_hwloc_stub)
  set(NINFER_URING_TARGET ninfer_uring_stub)
else()
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(HWLOC REQUIRED IMPORTED_TARGET hwloc>=2.5)
  pkg_check_modules(URING REQUIRED IMPORTED_TARGET liburing>=2.5)
  set(NINFER_CUDART_TARGET CUDA::cudart)
  set(NINFER_HWLOC_TARGET PkgConfig::HWLOC)
  set(NINFER_URING_TARGET PkgConfig::URING)
endif()

# Repository-pinned header dependencies. No configure-time downloads.
add_library(ninfer::json INTERFACE IMPORTED GLOBAL)
target_include_directories(ninfer::json INTERFACE
  ${PROJECT_SOURCE_DIR}/third_party)

if(NINFER_BUILD_ENGINE)
  find_package(JPEG REQUIRED)
  if(WIN32)
    if(DEFINED NINFER_WIN_FFMPEG_DIR AND EXISTS "${NINFER_WIN_FFMPEG_DIR}/include")
      foreach(_ff_lib avformat avcodec avutil swscale)
        add_library(FFMPEG::${_ff_lib} UNKNOWN IMPORTED GLOBAL)
        set_target_properties(FFMPEG::${_ff_lib} PROPERTIES
          IMPORTED_LOCATION "${NINFER_WIN_FFMPEG_DIR}/lib/${_ff_lib}.lib"
          INTERFACE_INCLUDE_DIRECTORIES "${NINFER_WIN_FFMPEG_DIR}/include")
      endforeach()
    else()
      find_package(FFMPEG REQUIRED CONFIG)
    endif()
    set(NINFER_FFMPEG_TARGET
      FFMPEG::avformat FFMPEG::avcodec FFMPEG::avutil FFMPEG::swscale)
  else()
    pkg_check_modules(FFMPEG REQUIRED IMPORTED_TARGET
      libavformat libavcodec libavutil libswscale)
    set(NINFER_FFMPEG_TARGET PkgConfig::FFMPEG)
  endif()
  add_subdirectory(third_party/llama-jinja EXCLUDE_FROM_ALL)
  add_subdirectory(third_party/xgrammar EXCLUDE_FROM_ALL)
endif()

if(NINFER_BUILD_PRODUCT_SUPPORT)
  add_library(ninfer::toml INTERFACE IMPORTED GLOBAL)
  target_include_directories(ninfer::toml INTERFACE
    ${PROJECT_SOURCE_DIR}/third_party/tomlplusplus)
  target_compile_features(ninfer::toml INTERFACE cxx_std_17)

  if(WIN32)
    # Media acquisition uses CURLOPT_PROTOCOLS_STR and CURLOPT_REDIR_PROTOCOLS_STR,
    # introduced in libcurl 7.85 (not merely the version of the maintainer environment).
    find_package(CURL REQUIRED)
    set(NINFER_CURL_TARGET CURL::libcurl)
  else()
    pkg_check_modules(LIBCURL REQUIRED IMPORTED_TARGET libcurl>=7.85)
    set(NINFER_CURL_TARGET PkgConfig::LIBCURL)
  endif()
  add_library(ninfer::httplib INTERFACE IMPORTED GLOBAL)
  target_include_directories(ninfer::httplib INTERFACE
    ${PROJECT_SOURCE_DIR}/third_party/cpp-httplib)
  add_subdirectory(third_party/spdlog)
endif()
