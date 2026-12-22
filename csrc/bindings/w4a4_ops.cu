// PyTorch CUDA bindings for SM120a Dense W4A4 NVFP4 Swap-AB + Split-K kernels.

#include "../kernels/sm120_nvfp4_swapab.cuh"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

namespace blackwell_nvfp4 {

void init_w4a4_carveouts() {
  w4a4::init_carveouts();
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

inline void check_bf16_tensor(const at::Tensor& t, const char* name, int dev_idx) {
  check_cuda_contiguous(t, name, dev_idx);
  TORCH_CHECK(t.scalar_type() == at::kBFloat16, name, " must have dtype bfloat16");
}

inline void check_scalar_f32(const at::Tensor& t, const char* name, int dev_idx) {
  check_cuda_contiguous(t, name, dev_idx);
  TORCH_CHECK(t.scalar_type() == at::kFloat, name, " must have dtype float32");
  TORCH_CHECK(t.numel() == 1, name, " must have exactly 1 element");
}

inline void check_f32_partials(const at::Tensor& t, const char* name, int dev_idx) {
  check_cuda_contiguous(t, name, dev_idx);
  TORCH_CHECK(t.scalar_type() == at::kFloat, name, " must have dtype float32");
}

void fused_rmsnorm_fp4_quant_cuda(
    const at::Tensor& x,
    const at::Tensor& norm_w,
    const at::Tensor& scale_inv,
    double eps,
    at::Tensor& out_fp4,
    at::Tensor& out_sf) {
  TORCH_CHECK(x.dim() == 2, "x must be 2D [M, H]");
  const int dev_idx = x.get_device();
  const c10::cuda::CUDAGuard device_guard(x.device());
  check_bf16_tensor(x, "x", dev_idx);
  check_bf16_tensor(norm_w, "norm_w", dev_idx);
  check_scalar_f32(scale_inv, "scale_inv", dev_idx);
  check_byte_tensor(out_fp4, "out_fp4", dev_idx);
  check_byte_tensor(out_sf, "out_sf", dev_idx);

  const int64_t M = x.size(0);
  const int64_t H = x.size(1);
  TORCH_CHECK(M >= 1 && M <= 128, "M must be in [1, 128], got ", M);
  TORCH_CHECK(H % 64 == 0 && H <= 8192, "H must be multiple of 64 and <= 8192, got ", H);
  TORCH_CHECK(norm_w.dim() == 1 && norm_w.size(0) == H, "norm_w shape must be [H]");
  TORCH_CHECK(out_fp4.dim() == 2 && out_fp4.size(0) == M && out_fp4.size(1) == H / 2,
              "out_fp4 shape mismatch");
  TORCH_CHECK(out_sf.numel() >= 128 * (H / 16), "out_sf too small");

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  C10_CUDA_CHECK(w4a4::launch_fused_rmsnorm_fp4_quant(
      reinterpret_cast<const bf16_t*>(x.data_ptr()),
      reinterpret_cast<const bf16_t*>(norm_w.data_ptr()),
      scale_inv.data_ptr<float>(),
      static_cast<float>(eps),
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(H),
      reinterpret_cast<uint8_t*>(out_fp4.data_ptr()),
      reinterpret_cast<uint8_t*>(out_sf.data_ptr()),
      stream));
}

void bf16_to_fp4_quant_cuda(
    const at::Tensor& x,
    const at::Tensor& scale_inv,
    at::Tensor& out_fp4,
    at::Tensor& out_sf) {
  TORCH_CHECK(x.dim() == 2, "x must be 2D [M, K]");
  const int dev_idx = x.get_device();
  const c10::cuda::CUDAGuard device_guard(x.device());
  check_bf16_tensor(x, "x", dev_idx);
  check_scalar_f32(scale_inv, "scale_inv", dev_idx);
  check_byte_tensor(out_fp4, "out_fp4", dev_idx);
  check_byte_tensor(out_sf, "out_sf", dev_idx);

  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  TORCH_CHECK(M >= 1 && M <= 128, "M must be in [1, 128], got ", M);
  TORCH_CHECK(K % 64 == 0, "K must be multiple of 64, got ", K);
  TORCH_CHECK(out_fp4.dim() == 2 && out_fp4.size(0) == M && out_fp4.size(1) == K / 2,
              "out_fp4 shape mismatch");
  TORCH_CHECK(out_sf.numel() >= 128 * (K / 16), "out_sf too small");

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  C10_CUDA_CHECK(w4a4::launch_bf16_to_fp4_quant(
      reinterpret_cast<const bf16_t*>(x.data_ptr()),
      scale_inv.data_ptr<float>(),
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(K),
      reinterpret_cast<uint8_t*>(out_fp4.data_ptr()),
      reinterpret_cast<uint8_t*>(out_sf.data_ptr()),
      stream));
}

void fused_gate_up_swiglu_fp4_cuda(
    const at::Tensor& act_fp4,
    const at::Tensor& act_sf,
    const at::Tensor& w_fp4,
    const at::Tensor& w_sf,
    const at::Tensor& alpha,
    const at::Tensor& down_in_scale_inv,
    at::Tensor& out_fp4,
    at::Tensor& out_sf) {
  TORCH_CHECK(act_fp4.dim() == 2 && w_fp4.dim() == 2, "act_fp4 and w_fp4 must be 2D");
  const int dev_idx = act_fp4.get_device();
  const c10::cuda::CUDAGuard device_guard(act_fp4.device());
  check_byte_tensor(act_fp4, "act_fp4", dev_idx);
  check_byte_tensor(act_sf, "act_sf", dev_idx);
  check_byte_tensor(w_fp4, "w_fp4", dev_idx);
  check_byte_tensor(w_sf, "w_sf", dev_idx);
  check_scalar_f32(alpha, "alpha", dev_idx);
  check_scalar_f32(down_in_scale_inv, "down_in_scale_inv", dev_idx);
  check_byte_tensor(out_fp4, "out_fp4", dev_idx);
  check_byte_tensor(out_sf, "out_sf", dev_idx);

  const int64_t M = act_fp4.size(0);
  const int64_t K = act_fp4.size(1) * 2;
  const int64_t N_OUT = w_fp4.size(0) / 2;
  TORCH_CHECK(M >= 1 && M <= 128, "M must be in [1, 128], got ", M);
  TORCH_CHECK(N_OUT % 128 == 0 && K % 256 == 0, "N_OUT % 128 == 0 and K % 256 == 0 required");
  TORCH_CHECK(w_fp4.size(0) == 2 * N_OUT && w_fp4.size(1) == K / 2, "w_fp4 shape mismatch");
  TORCH_CHECK(out_fp4.dim() == 2 && out_fp4.size(0) == M && out_fp4.size(1) == N_OUT / 2,
              "out_fp4 shape mismatch");
  TORCH_CHECK(act_sf.numel() >= 128 * (K / 16), "act_sf too small");
  TORCH_CHECK(w_sf.numel() >= ((2 * N_OUT + 127) / 128) * 128 * (K / 16),
              "w_sf too small for 128-row swizzled NVFP4 layout");
  TORCH_CHECK(out_sf.numel() >= 128 * (N_OUT / 16), "out_sf too small");

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  C10_CUDA_CHECK(w4a4::launch_fused_gate_up_swiglu_fp4(
      reinterpret_cast<const uint8_t*>(act_fp4.data_ptr()),
      reinterpret_cast<const uint8_t*>(act_sf.data_ptr()),
      reinterpret_cast<const uint8_t*>(w_fp4.data_ptr()),
      reinterpret_cast<const uint8_t*>(w_sf.data_ptr()),
      alpha.data_ptr<float>(),
      down_in_scale_inv.data_ptr<float>(),
      reinterpret_cast<uint8_t*>(out_fp4.data_ptr()),
      reinterpret_cast<uint8_t*>(out_sf.data_ptr()),
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(N_OUT),
      static_cast<uint32_t>(K),
      stream));
}

void w4a4_gemm_cuda(
    const at::Tensor& act_fp4,
    const at::Tensor& act_sf,
    const at::Tensor& w_fp4,
    const at::Tensor& w_sf,
    const at::Tensor& alpha,
    at::Tensor& partials,
    at::Tensor& out) {
  TORCH_CHECK(act_fp4.dim() == 2 && w_fp4.dim() == 2 && out.dim() == 2,
              "act_fp4, w_fp4, out must be 2D");
  const int dev_idx = act_fp4.get_device();
  const c10::cuda::CUDAGuard device_guard(act_fp4.device());
  check_byte_tensor(act_fp4, "act_fp4", dev_idx);
  check_byte_tensor(act_sf, "act_sf", dev_idx);
  check_byte_tensor(w_fp4, "w_fp4", dev_idx);
  check_byte_tensor(w_sf, "w_sf", dev_idx);
  check_scalar_f32(alpha, "alpha", dev_idx);
  check_f32_partials(partials, "partials", dev_idx);
  check_bf16_tensor(out, "out", dev_idx);

  const int64_t M = out.size(0);
  const int64_t N = out.size(1);
  const int64_t K = act_fp4.size(1) * 2;
  TORCH_CHECK(act_fp4.size(0) == M, "act_fp4 rows must match out rows");
  TORCH_CHECK(M >= 1 && M <= 128, "M must be in [1, 128], got ", M);
  TORCH_CHECK(N % 64 == 0 && K % 256 == 0, "N % 64 == 0 and K % 256 == 0 required");
  TORCH_CHECK(w_fp4.size(0) == N && w_fp4.size(1) == K / 2, "w_fp4 shape mismatch");
  TORCH_CHECK(act_sf.numel() >= 128 * (K / 16), "act_sf too small");
  TORCH_CHECK(w_sf.numel() >= ((N + 127) / 128) * 128 * (K / 16),
              "w_sf too small for 128-row swizzled NVFP4 layout");

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  C10_CUDA_CHECK(w4a4::launch_w4a4_gemm(
      reinterpret_cast<const uint8_t*>(act_fp4.data_ptr()),
      reinterpret_cast<const uint8_t*>(act_sf.data_ptr()),
      reinterpret_cast<const uint8_t*>(w_fp4.data_ptr()),
      reinterpret_cast<const uint8_t*>(w_sf.data_ptr()),
      alpha.data_ptr<float>(),
      partials.data_ptr<float>(),
      partials.numel(),
      reinterpret_cast<bf16_t*>(out.data_ptr()),
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(N),
      static_cast<uint32_t>(K),
      dev_idx,
      stream));
}

void w4a4_gemm_res_cuda(
    const at::Tensor& act_fp4,
    const at::Tensor& act_sf,
    const at::Tensor& w_fp4,
    const at::Tensor& w_sf,
    const at::Tensor& alpha,
    const at::Tensor& residual,
    at::Tensor& partials,
    at::Tensor& out) {
  TORCH_CHECK(act_fp4.dim() == 2 && w_fp4.dim() == 2 && residual.dim() == 2 && out.dim() == 2,
              "act_fp4, w_fp4, residual, out must be 2D");
  const int dev_idx = act_fp4.get_device();
  const c10::cuda::CUDAGuard device_guard(act_fp4.device());
  check_byte_tensor(act_fp4, "act_fp4", dev_idx);
  check_byte_tensor(act_sf, "act_sf", dev_idx);
  check_byte_tensor(w_fp4, "w_fp4", dev_idx);
  check_byte_tensor(w_sf, "w_sf", dev_idx);
  check_scalar_f32(alpha, "alpha", dev_idx);
  check_bf16_tensor(residual, "residual", dev_idx);
  check_f32_partials(partials, "partials", dev_idx);
  check_bf16_tensor(out, "out", dev_idx);

  const int64_t M = out.size(0);
  const int64_t N = out.size(1);
  const int64_t K = act_fp4.size(1) * 2;
  TORCH_CHECK(act_fp4.size(0) == M && residual.size(0) == M && residual.size(1) == N,
              "shape mismatch across act_fp4, residual, and out");
  TORCH_CHECK(M >= 1 && M <= 128, "M must be in [1, 128], got ", M);
  TORCH_CHECK(N % 64 == 0 && K % 256 == 0, "N % 64 == 0 and K % 256 == 0 required");
  TORCH_CHECK(w_fp4.size(0) == N && w_fp4.size(1) == K / 2, "w_fp4 shape mismatch");
  TORCH_CHECK(act_sf.numel() >= 128 * (K / 16), "act_sf too small");
  TORCH_CHECK(w_sf.numel() >= ((N + 127) / 128) * 128 * (K / 16),
              "w_sf too small for 128-row swizzled NVFP4 layout");
  TORCH_CHECK(partials.numel() >= M * N, "partials must hold at least M * N floats");

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  C10_CUDA_CHECK(w4a4::launch_w4a4_gemm_res(
      reinterpret_cast<const uint8_t*>(act_fp4.data_ptr()),
      reinterpret_cast<const uint8_t*>(act_sf.data_ptr()),
      reinterpret_cast<const uint8_t*>(w_fp4.data_ptr()),
      reinterpret_cast<const uint8_t*>(w_sf.data_ptr()),
      alpha.data_ptr<float>(),
      reinterpret_cast<const bf16_t*>(residual.data_ptr()),
      partials.data_ptr<float>(),
      partials.numel(),
      reinterpret_cast<bf16_t*>(out.data_ptr()),
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(N),
      static_cast<uint32_t>(K),
      dev_idx,
      stream));
}

void w4a4_gemm_postnorm_res_cuda(
    const at::Tensor& act_fp4,
    const at::Tensor& act_sf,
    const at::Tensor& w_fp4,
    const at::Tensor& w_sf,
    const at::Tensor& alpha,
    const at::Tensor& norm_w,
    const at::Tensor& residual,
    double eps,
    at::Tensor& partials,
    at::Tensor& out) {
  TORCH_CHECK(act_fp4.dim() == 2 && w_fp4.dim() == 2 && residual.dim() == 2 && out.dim() == 2,
              "act_fp4, w_fp4, residual, out must be 2D");
  const int dev_idx = act_fp4.get_device();
  const c10::cuda::CUDAGuard device_guard(act_fp4.device());
  check_byte_tensor(act_fp4, "act_fp4", dev_idx);
  check_byte_tensor(act_sf, "act_sf", dev_idx);
  check_byte_tensor(w_fp4, "w_fp4", dev_idx);
  check_byte_tensor(w_sf, "w_sf", dev_idx);
  check_scalar_f32(alpha, "alpha", dev_idx);
  check_bf16_tensor(norm_w, "norm_w", dev_idx);
  check_bf16_tensor(residual, "residual", dev_idx);
  check_f32_partials(partials, "partials", dev_idx);
  check_bf16_tensor(out, "out", dev_idx);

  const int64_t M = out.size(0);
  const int64_t H = out.size(1);
  const int64_t K = act_fp4.size(1) * 2;
  TORCH_CHECK(act_fp4.size(0) == M && residual.size(0) == M && residual.size(1) == H,
              "shape mismatch across act_fp4, residual, and out");
  TORCH_CHECK(norm_w.dim() == 1 && norm_w.size(0) == H, "norm_w must be 1D [H]");
  TORCH_CHECK(M >= 1 && M <= 128, "M must be in [1, 128], got ", M);
  TORCH_CHECK(H % 64 == 0 && H <= 8192 && K % 256 == 0,
              "H % 64 == 0 (<= 8192) and K % 256 == 0 required");
  TORCH_CHECK(w_fp4.size(0) == H && w_fp4.size(1) == K / 2, "w_fp4 shape mismatch");
  TORCH_CHECK(act_sf.numel() >= 128 * (K / 16), "act_sf too small");
  TORCH_CHECK(w_sf.numel() >= ((H + 127) / 128) * 128 * (K / 16),
              "w_sf too small for 128-row swizzled NVFP4 layout");
  TORCH_CHECK(partials.numel() >= M * H, "partials must hold at least M * H floats");

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  C10_CUDA_CHECK(w4a4::launch_w4a4_gemm_postnorm_res(
      reinterpret_cast<const uint8_t*>(act_fp4.data_ptr()),
      reinterpret_cast<const uint8_t*>(act_sf.data_ptr()),
      reinterpret_cast<const uint8_t*>(w_fp4.data_ptr()),
      reinterpret_cast<const uint8_t*>(w_sf.data_ptr()),
      alpha.data_ptr<float>(),
      reinterpret_cast<const bf16_t*>(norm_w.data_ptr()),
      reinterpret_cast<const bf16_t*>(residual.data_ptr()),
      static_cast<float>(eps),
      partials.data_ptr<float>(),
      partials.numel(),
      reinterpret_cast<bf16_t*>(out.data_ptr()),
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(H),
      static_cast<uint32_t>(K),
      dev_idx,
      stream));
}

}  // namespace
}  // namespace blackwell_nvfp4

TORCH_LIBRARY_IMPL(blackwell_nvfp4, CUDA, m) {
  m.impl("fused_rmsnorm_fp4_quant", &blackwell_nvfp4::fused_rmsnorm_fp4_quant_cuda);
  m.impl("bf16_to_fp4_quant", &blackwell_nvfp4::bf16_to_fp4_quant_cuda);
  m.impl("fused_gate_up_swiglu_fp4", &blackwell_nvfp4::fused_gate_up_swiglu_fp4_cuda);
  m.impl("w4a4_gemm", &blackwell_nvfp4::w4a4_gemm_cuda);
  m.impl("w4a4_gemm_res", &blackwell_nvfp4::w4a4_gemm_res_cuda);
  m.impl("w4a4_gemm_postnorm_res", &blackwell_nvfp4::w4a4_gemm_postnorm_res_cuda);
}
