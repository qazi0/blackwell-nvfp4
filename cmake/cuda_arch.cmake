# SM120a CUDA architecture validation, PTX ISA 9.1 detection, and ccache setup
# for blackwell-nvfp4.

include_guard(GLOBAL)

function(blackwell_nvfp4_setup_ccache)
  option(BLACKWELL_NVFP4_ENABLE_CCACHE "Enable ccache compiler launcher when available" ON)
  if(BLACKWELL_NVFP4_ENABLE_CCACHE)
    find_program(BW_CCACHE_PROGRAM ccache)
    if(BW_CCACHE_PROGRAM)
      message(STATUS "[blackwell-nvfp4] Using ccache: ${BW_CCACHE_PROGRAM}")
      set(CMAKE_CXX_COMPILER_LAUNCHER "${BW_CCACHE_PROGRAM}" PARENT_SCOPE)
      set(CMAKE_CUDA_COMPILER_LAUNCHER "${BW_CCACHE_PROGRAM}" PARENT_SCOPE)
    endif()
  endif()
endfunction()

function(blackwell_nvfp4_configure_cuda_flags OUT_GEMM_FLAGS OUT_SPEC_FLAGS)
  find_package(CUDAToolkit REQUIRED)
  message(STATUS "[blackwell-nvfp4] Detected CUDAToolkit version: ${CUDAToolkit_VERSION}")

  if(CUDAToolkit_VERSION VERSION_LESS "12.8")
    message(FATAL_ERROR
      "[blackwell-nvfp4] CUDA Toolkit >= 12.8 is required for sm_120a Blackwell "
      "block-scaled FP4 PTX instructions (mma.sync.aligned.kind::mxf4nvf4.block_scale). "
      "Found CUDA ${CUDAToolkit_VERSION}."
    )
  endif()

  # Core SM120a architecture-accelerated target. Plain sm_120 / sm_120f cannot
  # assemble kind::mxf4nvf4.block_scale or kind::mxf8f6f4.block_scale.
  # Avoid duplicating flags if TorchConfig already injected sm_120a via TORCH_CUDA_ARCH_LIST.
  set(_gencode_flags "")
  if(NOT CMAKE_CUDA_FLAGS MATCHES "sm_120a")
    list(APPEND _gencode_flags "-gencode=arch=compute_120a,code=sm_120a")
  endif()
  if(BLACKWELL_NVFP4_INCLUDE_PTX AND NOT CMAKE_CUDA_FLAGS MATCHES "code=compute_120a")
    list(APPEND _gencode_flags "-gencode=arch=compute_120a,code=compute_120a")
  endif()

  # PTX ISA 9.1 (CUDA >= 13.1) provides native cvt.rn.bf16x2.e2m1x2 for W4A16.
  # On CUDA 12.8..13.0, fall back cleanly to exact FP16 intermediate conversion.
  set(_ptx91_defs "")
  if(CUDAToolkit_VERSION VERSION_LESS "13.1")
    message(STATUS
      "[blackwell-nvfp4] CUDA ${CUDAToolkit_VERSION} < 13.1: enabling exact FP16->BF16 "
      "fallback for W4A16 e2m1 dequant (BLACKWELL_NVFP4_W4A16_NO_PTX91=1)."
    )
    list(APPEND _ptx91_defs "-DBLACKWELL_NVFP4_W4A16_NO_PTX91=1")
  else()
    message(STATUS "[blackwell-nvfp4] CUDA ${CUDAToolkit_VERSION} >= 13.1: native PTX 9.1 cvt.rn.bf16x2.e2m1x2 enabled.")
  endif()

  set(_nvcc_threads "${BLACKWELL_NVFP4_NVCC_THREADS}")
  if(NOT _nvcc_threads)
    set(_nvcc_threads "4")
  endif()

  # GEMM translation units MUST NOT pass --use_fast_math to keep bit-exact down_proj.
  set(_gemm_flags
    -O3
    -DNDEBUG
    -std=c++20
    ${_gencode_flags}
    ${_ptx91_defs}
    --extra-device-vectorization
    --expt-relaxed-constexpr
    --expt-extended-lambda
    "--threads=${_nvcc_threads}"
    -Xcompiler=-fPIC
    -Xcudafe=--diag_suppress=177
    -Xcudafe=--diag_suppress=2361
  )

  # Tree extractor uses expf/logf softmax over 16 candidates; --use_fast_math is safe there.
  set(_spec_flags
    ${_gemm_flags}
    --use_fast_math
  )

  set(${OUT_GEMM_FLAGS} "${_gemm_flags}" PARENT_SCOPE)
  set(${OUT_SPEC_FLAGS} "${_spec_flags}" PARENT_SCOPE)
endfunction()
