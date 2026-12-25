// PyTorch CUDA bindings for SM120a Dynamic 1x128 W4A8 (FP8 E4M3 x NVFP4) kernels.

#include "../kernels/sm120_w4a8_gemm.cuh"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

namespace blackwell_turbo {

void init_w4a8_carveouts() {
  w4a8::init_carveouts();
}

namespace {

inline void check_cuda_contiguous(const at::Tensor& t, const char* name, int dev_idx) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(t.get_device() == dev_idx, name, " must be on the same CUDA device");
}

inline void check_byte_tensor(const at::Tensor& t, const char* name, int dev_idx) {
  check_cuda_contiguous(t, name, dev_idx);
  TORCH_CHECK(t.element_size() == 1, name, " must be an 8-bit tensor (uint8/fp8/fp4x2)");
}

void quant_bf16_to_fp8_1x128_cuda(
    const at::Tensor& x,
    at::Tensor& out_fp8,
    at::Tensor& out_scale) {
  TORCH_CHECK(x.dim() == 2, "x must be 2D [M, K]");
  const int dev_idx = x.get_device();
  const c10::cuda::CUDAGuard device_guard(x.device());
  check_cuda_contiguous(x, "x", dev_idx);
  TORCH_CHECK(x.scalar_type() == at::kBFloat16, "x must have dtype bfloat16");
  check_byte_tensor(out_fp8, "out_fp8", dev_idx);
  check_cuda_contiguous(out_scale, "out_scale", dev_idx);
  TORCH_CHECK(out_scale.scalar_type() == at::kFloat, "out_scale must have dtype float32");

  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  const int64_t M_pad = (M + 3) & ~int64_t(3);
  TORCH_CHECK(M >= 1, "M must be >= 1");
  TORCH_CHECK(K % 128 == 0, "K must be multiple of 128, got ", K);
  TORCH_CHECK(out_fp8.dim() == 2 && out_fp8.size(0) == M && out_fp8.size(1) == K,
              "out_fp8 shape must be [M, K]");
  TORCH_CHECK(out_scale.dim() == 2 && out_scale.size(0) == K / 128 && out_scale.size(1) == M_pad,
              "out_scale shape must be [K/128, (M+3)&~3]");

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  C10_CUDA_CHECK(w4a8::launch_quant_bf16_to_fp8_1x128(
      reinterpret_cast<const bf16_t*>(x.data_ptr()),
      reinterpret_cast<uint8_t*>(out_fp8.data_ptr()),
      out_scale.data_ptr<float>(),
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(K),
      stream));
}

void w4a8_gemm_1x128_cuda(
    const at::Tensor& act_fp8,
    const at::Tensor& act_scale,
    const at::Tensor& w_fp4,
    const at::Tensor& w_sf,
    const at::Tensor& w_global_scale,
    at::Tensor& partials,
    at::Tensor& out,
    bool use_mxf8) {
  TORCH_CHECK(act_fp8.dim() == 2 && w_fp4.dim() == 2 && w_sf.dim() == 2 && out.dim() == 2,
              "act_fp8, w_fp4, w_sf, out must be 2D");
  const int dev_idx = act_fp8.get_device();
  const c10::cuda::CUDAGuard device_guard(act_fp8.device());
  check_byte_tensor(act_fp8, "act_fp8", dev_idx);
  check_cuda_contiguous(act_scale, "act_scale", dev_idx);
  TORCH_CHECK(act_scale.scalar_type() == at::kFloat, "act_scale must have dtype float32");
  check_byte_tensor(w_fp4, "w_fp4", dev_idx);
  check_byte_tensor(w_sf, "w_sf", dev_idx);
  check_cuda_contiguous(w_global_scale, "w_global_scale", dev_idx);
  TORCH_CHECK(w_global_scale.scalar_type() == at::kFloat && w_global_scale.numel() == 1,
              "w_global_scale must be a 1-element float32 tensor");
  check_cuda_contiguous(partials, "partials", dev_idx);
  TORCH_CHECK(partials.scalar_type() == at::kFloat, "partials must have dtype float32");
  check_cuda_contiguous(out, "out", dev_idx);
  TORCH_CHECK(out.scalar_type() == at::kBFloat16, "out must have dtype bfloat16");

  const int64_t M = out.size(0);
  const int64_t N = out.size(1);
  const int64_t K = act_fp8.size(1);
  const int64_t M_pad = (M + 3) & ~int64_t(3);
  TORCH_CHECK(M >= 1 && act_fp8.size(0) == M, "act_fp8 rows must match out rows");
  TORCH_CHECK(N % 64 == 0 && K % 128 == 0, "N % 64 == 0 and K % 128 == 0 required");
  TORCH_CHECK(w_fp4.size(0) == N && w_fp4.size(1) == K / 2, "w_fp4 must be raw [N, K/2]");
  TORCH_CHECK(w_sf.size(0) == N && w_sf.size(1) == K / 16, "w_sf must be raw [N, K/16]");
  TORCH_CHECK(act_scale.dim() == 2 && act_scale.size(0) == K / 128 && act_scale.size(1) == M_pad,
              "act_scale shape must be [K/128, M_pad]");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(w_fp4.data_ptr()) & 15u) == 0 &&
                  (reinterpret_cast<uintptr_t>(w_sf.data_ptr()) & 7u) == 0 &&
                  (reinterpret_cast<uintptr_t>(act_fp8.data_ptr()) & 15u) == 0 &&
                  (reinterpret_cast<uintptr_t>(act_scale.data_ptr()) & 15u) == 0 &&
                  (reinterpret_cast<uintptr_t>(partials.data_ptr()) & 15u) == 0,
              "operand pointer alignment check failed");

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  C10_CUDA_CHECK(w4a8::launch_w4a8_gemm_1x128(
      reinterpret_cast<const uint8_t*>(act_fp8.data_ptr()),
      act_scale.data_ptr<float>(),
      reinterpret_cast<const uint8_t*>(w_fp4.data_ptr()),
      reinterpret_cast<const uint8_t*>(w_sf.data_ptr()),
      w_global_scale.data_ptr<float>(),
      partials.data_ptr<float>(),
      partials.numel(),
      reinterpret_cast<bf16_t*>(out.data_ptr()),
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(N),
      static_cast<uint32_t>(K),
      use_mxf8,
      dev_idx,
      stream));
}

}  // namespace
}  // namespace blackwell_turbo

TORCH_LIBRARY_IMPL(blackwell_turbo, CUDA, m) {
  m.impl("quant_bf16_to_fp8_1x128", &blackwell_turbo::quant_bf16_to_fp8_1x128_cuda);
  m.impl("w4a8_gemm_1x128", &blackwell_turbo::w4a8_gemm_1x128_cuda);
}
