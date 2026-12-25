cmake_minimum_required(VERSION 3.26 FATAL_ERROR)

option(BLACKWELL_TURBO_CPU_ONLY "Build CPU-only extension (suffix matcher + schema registration, no CUDA)" OFF)
option(BLACKWELL_TURBO_INCLUDE_PTX "Embed compute_120a PTX alongside sm_120a SASS cubins" OFF)
option(BLACKWELL_TURBO_USE_STABLE_ABI "Opt in to PyTorch torch/csrc/stable ABI headers when present" OFF)
set(BLACKWELL_TURBO_NVCC_THREADS "4" CACHE STRING "Number of parallel threads per nvcc invocation")

if(BLACKWELL_TURBO_CPU_ONLY)
  project(blackwell_turbo LANGUAGES CXX)
else()
  project(blackwell_turbo LANGUAGES CXX CUDA)
endif()

include(${CMAKE_CURRENT_LIST_DIR}/cmake/cuda_arch.cmake)
blackwell_turbo_setup_ccache()

# PyTorch 2.14+ / 2.15 headers hard-error below C++20.
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT BLACKWELL_TURBO_CPU_ONLY)
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(CMAKE_CUDA_EXTENSIONS OFF)
  set(CMAKE_CUDA_ARCHITECTURES OFF)
endif()

# Locate Python (with Stable ABI component when scikit-build-core enables abi3).
if(DEFINED SKBUILD_SABI_COMPONENT AND NOT "${SKBUILD_SABI_COMPONENT}" STREQUAL "")
  find_package(Python COMPONENTS Interpreter Development.Module ${SKBUILD_SABI_COMPONENT} REQUIRED)
  set(BW_USE_SABI ON)
else()
  find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
  set(BW_USE_SABI OFF)
endif()

# Resolve Torch CMake prefix path from the active Python interpreter.
execute_process(
  COMMAND "${Python_EXECUTABLE}" -c "import torch; print(torch.utils.cmake_prefix_path)"
  OUTPUT_VARIABLE TORCH_CMAKE_PREFIX_PATH
  OUTPUT_STRIP_TRAILING_WHITESPACE
  RESULT_VARIABLE TORCH_PREFIX_RESULT
)
if(NOT TORCH_PREFIX_RESULT EQUAL 0 OR "${TORCH_CMAKE_PREFIX_PATH}" STREQUAL "")
  message(FATAL_ERROR "[blackwell-turbo] Could not locate torch.utils.cmake_prefix_path from ${Python_EXECUTABLE}")
endif()
list(PREPEND CMAKE_PREFIX_PATH "${TORCH_CMAKE_PREFIX_PATH}")

# Restrict PyTorch's Caffe2/public/cuda.cmake gencode injection strictly to sm_120a.
# Without this, CPU-only build hosts trigger PyTorch's fallback list (including
# compute_50, which CUDA 13.4+ nvcc rejects as unsupported).
if(NOT BLACKWELL_TURBO_CPU_ONLY)
  if(BLACKWELL_TURBO_INCLUDE_PTX)
    set(TORCH_CUDA_ARCH_LIST "12.0a+PTX" CACHE STRING "Target SM120a CUDA arch for TorchConfig" FORCE)
  else()
    set(TORCH_CUDA_ARCH_LIST "12.0a" CACHE STRING "Target SM120a CUDA arch for TorchConfig" FORCE)
  endif()
endif()

find_package(Torch REQUIRED)
# Preserve PyTorch's CXX11 ABI flags.
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")

# Optional detection of PyTorch LibTorch Stable ABI headers (PyTorch 2.10+).
set(BW_STABLE_ABI_ENABLED OFF)
if(BLACKWELL_TURBO_USE_STABLE_ABI)
  foreach(_inc ${TORCH_INCLUDE_DIRS})
    if(EXISTS "${_inc}/torch/csrc/stable/library.h")
      set(BW_STABLE_ABI_ENABLED ON)
      break()
    endif()
  endforeach()
  if(BW_STABLE_ABI_ENABLED)
    message(STATUS "[blackwell-turbo] Enabling PyTorch Stable ABI headers (torch/csrc/stable/library.h detected).")
  else()
    message(WARNING "[blackwell-turbo] BLACKWELL_TURBO_USE_STABLE_ABI=ON requested, but torch/csrc/stable/library.h was not found; falling back to standard TORCH_LIBRARY.")
  endif()
endif()

# Core C++ sources compiled by host compiler (no nvcc required).
set(BW_CPP_SOURCES
  csrc/bindings/register_ops.cpp
  csrc/cpu/suffix_matcher.cpp
  csrc/cpu/step_controller.cpp
)

set(BW_CUDA_GEMM_SOURCES
  csrc/bindings/w4a4_ops.cu
  csrc/bindings/w4a8_ops.cu
  csrc/bindings/w4a16_ops.cu
  csrc/bindings/nvfp4_attn_ops.cu
  csrc/bindings/vocab_topk_ops.cu
  csrc/bindings/cublaslt_nvfp4.cu
  csrc/bindings/precision_moe_ops.cu
  csrc/bindings/cond_graph_runner.cu
  csrc/bindings/mtp_gdn_ops.cu
  csrc/bindings/teal_ops.cu
  csrc/bindings/hadamard_kv_ops.cu
)

set(BW_CUDA_SPEC_SOURCES
  csrc/bindings/spec_tree_ops.cu
)

if(BLACKWELL_TURBO_CPU_ONLY)
  set(BW_ALL_SOURCES ${BW_CPP_SOURCES})
else()
  blackwell_turbo_configure_cuda_flags(BW_CUDA_GEMM_FLAGS BW_CUDA_SPEC_FLAGS)
  set(BW_ALL_SOURCES
    ${BW_CPP_SOURCES}
    ${BW_CUDA_GEMM_SOURCES}
    ${BW_CUDA_SPEC_SOURCES}
  )
endif()

if(BW_USE_SABI)
  Python_add_library(_C MODULE WITH_SOABI USE_SABI 3.11 ${BW_ALL_SOURCES})
else()
  Python_add_library(_C MODULE WITH_SOABI ${BW_ALL_SOURCES})
endif()

target_include_directories(_C PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/csrc"
  "${CMAKE_CURRENT_SOURCE_DIR}/csrc/common"
  "${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels"
  "${CMAKE_CURRENT_SOURCE_DIR}/csrc/cpu"
  ${TORCH_INCLUDE_DIRS}
)

target_compile_definitions(_C PRIVATE
  BLACKWELL_TURBO_WITH_TORCH=1
  $<$<BOOL:${BLACKWELL_TURBO_CPU_ONLY}>:BLACKWELL_TURBO_CPU_ONLY=1>
  $<$<BOOL:${BW_STABLE_ABI_ENABLED}>:BLACKWELL_TURBO_STABLE_ABI=1>
)

target_compile_options(_C PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O3>
  $<$<COMPILE_LANGUAGE:CXX>:-fPIC>
)

if(NOT BLACKWELL_TURBO_CPU_ONLY)
  # Apply exact per-file nvcc flags so GEMM TUs never receive --use_fast_math.
  set_source_files_properties(
    ${BW_CUDA_GEMM_SOURCES}
    PROPERTIES COMPILE_OPTIONS "${BW_CUDA_GEMM_FLAGS}"
  )
  set_source_files_properties(
    ${BW_CUDA_SPEC_SOURCES}
    PROPERTIES COMPILE_OPTIONS "${BW_CUDA_SPEC_FLAGS}"
  )
endif()

# Link libtorch / torch_python (avoid linking libpython on Linux/macOS wheel builds).
find_library(TORCH_PYTHON_LIBRARY torch_python PATHS "${TORCH_INSTALL_PREFIX}/lib")
target_link_libraries(_C PRIVATE "${TORCH_LIBRARIES}")
if(TORCH_PYTHON_LIBRARY)
  target_link_libraries(_C PRIVATE "${TORCH_PYTHON_LIBRARY}")
endif()
if(NOT BLACKWELL_TURBO_CPU_ONLY)
  target_link_libraries(_C PRIVATE CUDA::cudart CUDA::cublasLt)
endif()

if(APPLE)
  set_target_properties(_C PROPERTIES
    BUILD_RPATH "@loader_path"
    INSTALL_RPATH "@loader_path"
  )
elseif(UNIX)
  set_target_properties(_C PROPERTIES
    BUILD_RPATH "$ORIGIN"
    INSTALL_RPATH "$ORIGIN"
  )
endif()

install(TARGETS _C DESTINATION blackwell_turbo)
