#pragma once
// Self-contained CUDA runtime, PDL, carveout, and SM-count utilities for
// blackwell-nvfp4 SM120a kernels. Zero SGLang or TVM-FFI header dependencies.

#include <atomic>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <mutex>

namespace blackwell_nvfp4 {

using bf16_t = __nv_bfloat16;
using bf16x2_t = __nv_bfloat162;
using fp16_t = __half;
using fp16x2_t = __half2;
using fp8_e4m3_t = __nv_fp8_e4m3;

// ============================================================================
// Programmatic Dependent Launch (PDL) Device Primitives (sm_90+ / sm_120a)
// ============================================================================
template <bool kUsePDL>
__device__ __forceinline__ void PDLWaitPrimary() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  if constexpr (kUsePDL) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
  }
#endif
}

template <bool kUsePDL>
__device__ __forceinline__ void PDLTriggerSecondary() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  if constexpr (kUsePDL) {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
#endif
}

// ============================================================================
// Runtime SM Count Detection (Supports 188-SM RTX PRO 6000, 170-SM RTX 5090,
// And Arbitrary SM120/SM121 SKUs Without Hardcoding)
// ============================================================================
inline uint32_t get_sm_count(int device_id) {
  static std::atomic<uint32_t> cached[16] = {};
  if (device_id >= 0 && device_id < 16) {
    const uint32_t v = cached[device_id].load(std::memory_order_acquire);
    if (v != 0u) {
      return v;
    }
  }
  int sms = 0;
  cudaError_t err = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device_id);
  const uint32_t res = (err == cudaSuccess && sms > 0) ? static_cast<uint32_t>(sms) : 170u;
  if (device_id >= 0 && device_id < 16) {
    cached[device_id].store(res, std::memory_order_release);
  }
  return res;
}

inline void warm_sm_counts() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
    return;
  }
  const int limit = (count < 16) ? count : 16;
  for (int dev = 0; dev < limit; ++dev) {
    (void)get_sm_count(dev);
  }
}

// ============================================================================
// CUDA-Graph-Safe Shared Memory Carveout Registration
//
// Calling cudaFuncSetAttribute lazily inside an active CUDA graph capture can
// fail with cudaErrorStreamCaptureUnsupported. This helper:
//   1. Returns in a single atomic acquire load after warmup() / init_carveouts().
//   2. Checks cudaStreamIsCapturing(stream) before touching driver state,
//      cleanly skipping registration during capture so graphs never fault.
// ============================================================================
template <auto Fn>
inline void ensure_max_shared_carveout(cudaStream_t stream = nullptr) {
  static std::atomic<bool> configured{false};
  if (configured.load(std::memory_order_acquire)) {
    return;
  }
  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
      cap_status != cudaStreamCaptureStatusNone) {
    return;
  }
  static std::mutex mtx;
  std::lock_guard<std::mutex> lock(mtx);
  if (!configured.load(std::memory_order_relaxed)) {
    (void)cudaFuncSetAttribute(
        reinterpret_cast<const void*>(Fn),
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared);
    configured.store(true, std::memory_order_release);
  }
}

// ============================================================================
// PDL-Aware Kernel Launcher Using cudaLaunchKernelEx On Active PyTorch Stream
// ============================================================================
template <typename KernelFn, typename... Args>
inline cudaError_t launch_kernel_pdl(
    dim3 grid,
    dim3 block,
    cudaStream_t stream,
    bool enable_pdl,
    KernelFn kernel,
    Args... args) {
  cudaLaunchConfig_t config{};
  config.gridDim = grid;
  config.blockDim = block;
  config.dynamicSmemBytes = 0;
  config.stream = stream;

  cudaLaunchAttribute attr{};
  if (enable_pdl) {
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    config.attrs = &attr;
    config.numAttrs = 1;
  } else {
    config.attrs = nullptr;
    config.numAttrs = 0;
  }
  return cudaLaunchKernelEx(&config, kernel, args...);
}

}  // namespace blackwell_nvfp4
