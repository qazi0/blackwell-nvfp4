// PyTorch CUDA bindings for SM120a Dense W4A4 NVFP4 Swap-AB + Split-K kernels.

#include "../kernels/sm120_nvfp4_swapab.cuh"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <map>
#include <mutex>
#include <optional>
#include <torch/library.h>
#include <utility>
#include <vector>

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
  TORCH_CHECK(M >= 1, "M must be >= 1, got ", M);
  TORCH_CHECK(H % 64 == 0 && H <= 8192, "H must be multiple of 64 and <= 8192, got ", H);
  TORCH_CHECK(norm_w.dim() == 1 && norm_w.size(0) == H, "norm_w shape must be [H]");
  const int64_t M_pad = ((M + 127) / 128) * 128;
  TORCH_CHECK(out_fp4.dim() == 2 && out_fp4.size(0) == M && out_fp4.size(1) == H / 2,
              "out_fp4 shape mismatch");
  TORCH_CHECK(out_sf.numel() >= M_pad * (H / 16),
              "out_sf too small for 128x4 swizzled layout: need >= ", M_pad * (H / 16));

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
      stream,
      /*zero_pad_rows=*/true));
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
  TORCH_CHECK(M >= 1, "M must be >= 1, got ", M);
  TORCH_CHECK(K % 64 == 0, "K must be multiple of 64, got ", K);
  const int64_t M_pad = ((M + 127) / 128) * 128;
  TORCH_CHECK(out_fp4.dim() == 2 && out_fp4.size(0) == M && out_fp4.size(1) == K / 2,
              "out_fp4 shape mismatch");
  TORCH_CHECK(out_sf.numel() >= M_pad * (K / 16),
              "out_sf too small for 128x4 swizzled layout: need >= ", M_pad * (K / 16));

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  C10_CUDA_CHECK(w4a4::launch_bf16_to_fp4_quant(
      reinterpret_cast<const bf16_t*>(x.data_ptr()),
      scale_inv.data_ptr<float>(),
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(K),
      reinterpret_cast<uint8_t*>(out_fp4.data_ptr()),
      reinterpret_cast<uint8_t*>(out_sf.data_ptr()),
      stream,
      /*zero_pad_rows=*/true));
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

void fused_add_rmsnorm_fp4_quant_cuda(
    const at::Tensor& x,
    const at::Tensor& residual,
    const at::Tensor& norm_w,
    const at::Tensor& scale_inv,
    double eps,
    at::Tensor& residual_out,
    at::Tensor& out_fp4,
    at::Tensor& out_sf) {
  TORCH_CHECK(x.dim() == 2 && residual.dim() == 2 && residual_out.dim() == 2,
              "x, residual, residual_out must be 2D [M, H]");
  const int dev_idx = x.get_device();
  const c10::cuda::CUDAGuard device_guard(x.device());
  check_bf16_tensor(x, "x", dev_idx);
  check_bf16_tensor(residual, "residual", dev_idx);
  check_bf16_tensor(norm_w, "norm_w", dev_idx);
  check_scalar_f32(scale_inv, "scale_inv", dev_idx);
  check_bf16_tensor(residual_out, "residual_out", dev_idx);
  check_byte_tensor(out_fp4, "out_fp4", dev_idx);
  check_byte_tensor(out_sf, "out_sf", dev_idx);

  const int64_t M = x.size(0);
  const int64_t H = x.size(1);
  TORCH_CHECK(M >= 1, "M must be >= 1, got ", M);
  TORCH_CHECK(H % 64 == 0 && H <= 8192, "H must be multiple of 64 and <= 8192, got ", H);
  TORCH_CHECK(residual.size(0) == M && residual.size(1) == H, "residual shape must be [M, H]");
  TORCH_CHECK(residual_out.size(0) == M && residual_out.size(1) == H,
              "residual_out shape must be [M, H]");
  TORCH_CHECK(norm_w.dim() == 1 && norm_w.size(0) == H, "norm_w shape must be [H]");
  const int64_t M_pad = ((M + 127) / 128) * 128;
  TORCH_CHECK(out_fp4.dim() == 2 && out_fp4.size(0) == M && out_fp4.size(1) == H / 2,
              "out_fp4 shape mismatch");
  TORCH_CHECK(out_sf.numel() >= M_pad * (H / 16),
              "out_sf too small for 128x4 swizzled layout: need >= ", M_pad * (H / 16));

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  C10_CUDA_CHECK(w4a4::launch_fused_add_rmsnorm_fp4_quant(
      reinterpret_cast<const bf16_t*>(x.data_ptr()),
      reinterpret_cast<const bf16_t*>(residual.data_ptr()),
      reinterpret_cast<const bf16_t*>(norm_w.data_ptr()),
      scale_inv.data_ptr<float>(),
      static_cast<float>(eps),
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(H),
      reinterpret_cast<bf16_t*>(residual_out.data_ptr()),
      reinterpret_cast<uint8_t*>(out_fp4.data_ptr()),
      reinterpret_cast<uint8_t*>(out_sf.data_ptr()),
      stream,
      /*zero_pad_rows=*/true));
}

void w4a4_gemm_postnorm_res_next_prenorm_cuda(
    const at::Tensor& act_fp4,
    const at::Tensor& act_sf,
    const at::Tensor& w_fp4,
    const at::Tensor& w_sf,
    const at::Tensor& alpha,
    const at::Tensor& post_norm_w,
    const at::Tensor& residual,
    double post_eps,
    const at::Tensor& next_norm_w,
    double next_eps,
    at::Tensor& partials,
    at::Tensor& residual_out,
    at::Tensor& next_norm_out) {
  TORCH_CHECK(act_fp4.dim() == 2 && w_fp4.dim() == 2 && residual.dim() == 2 &&
                  residual_out.dim() == 2 && next_norm_out.dim() == 2,
              "act_fp4, w_fp4, residual, residual_out, next_norm_out must be 2D");
  const int dev_idx = act_fp4.get_device();
  const c10::cuda::CUDAGuard device_guard(act_fp4.device());
  check_byte_tensor(act_fp4, "act_fp4", dev_idx);
  check_byte_tensor(act_sf, "act_sf", dev_idx);
  check_byte_tensor(w_fp4, "w_fp4", dev_idx);
  check_byte_tensor(w_sf, "w_sf", dev_idx);
  check_scalar_f32(alpha, "alpha", dev_idx);
  check_bf16_tensor(post_norm_w, "post_norm_w", dev_idx);
  check_bf16_tensor(residual, "residual", dev_idx);
  check_bf16_tensor(next_norm_w, "next_norm_w", dev_idx);
  check_f32_partials(partials, "partials", dev_idx);
  check_bf16_tensor(residual_out, "residual_out", dev_idx);
  check_bf16_tensor(next_norm_out, "next_norm_out", dev_idx);

  const int64_t M = residual_out.size(0);
  const int64_t H = residual_out.size(1);
  const int64_t K = act_fp4.size(1) * 2;
  TORCH_CHECK(act_fp4.size(0) == M && residual.size(0) == M && residual.size(1) == H &&
                  next_norm_out.size(0) == M && next_norm_out.size(1) == H,
              "shape mismatch across act_fp4, residual, residual_out, and next_norm_out");
  TORCH_CHECK(post_norm_w.dim() == 1 && post_norm_w.size(0) == H, "post_norm_w must be 1D [H]");
  TORCH_CHECK(next_norm_w.dim() == 1 && next_norm_w.size(0) == H, "next_norm_w must be 1D [H]");
  TORCH_CHECK(M >= 1 && M <= 128, "M must be in [1, 128], got ", M);
  TORCH_CHECK(H % 64 == 0 && H <= 8192 && K % 256 == 0,
              "H % 64 == 0 (<= 8192) and K % 256 == 0 required");
  TORCH_CHECK(w_fp4.size(0) == H && w_fp4.size(1) == K / 2, "w_fp4 shape mismatch");
  TORCH_CHECK(act_sf.numel() >= 128 * (K / 16), "act_sf too small");
  TORCH_CHECK(w_sf.numel() >= ((H + 127) / 128) * 128 * (K / 16),
              "w_sf too small for 128-row swizzled NVFP4 layout");
  TORCH_CHECK(partials.numel() >= M * H, "partials must hold at least M * H floats");

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  C10_CUDA_CHECK(w4a4::launch_w4a4_gemm_postnorm_res_next_prenorm(
      reinterpret_cast<const uint8_t*>(act_fp4.data_ptr()),
      reinterpret_cast<const uint8_t*>(act_sf.data_ptr()),
      reinterpret_cast<const uint8_t*>(w_fp4.data_ptr()),
      reinterpret_cast<const uint8_t*>(w_sf.data_ptr()),
      alpha.data_ptr<float>(),
      reinterpret_cast<const bf16_t*>(post_norm_w.data_ptr()),
      reinterpret_cast<const bf16_t*>(residual.data_ptr()),
      static_cast<float>(post_eps),
      reinterpret_cast<const bf16_t*>(next_norm_w.data_ptr()),
      static_cast<float>(next_eps),
      partials.data_ptr<float>(),
      partials.numel(),
      reinterpret_cast<bf16_t*>(residual_out.data_ptr()),
      reinterpret_cast<bf16_t*>(next_norm_out.data_ptr()),
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(H),
      static_cast<uint32_t>(K),
      dev_idx,
      stream));
}

void w4a4_gemm_postnorm_res_next_prenorm_fp4_cuda(
    const at::Tensor& act_fp4,
    const at::Tensor& act_sf,
    const at::Tensor& w_fp4,
    const at::Tensor& w_sf,
    const at::Tensor& alpha,
    const at::Tensor& post_norm_w,
    const at::Tensor& residual,
    double post_eps,
    const at::Tensor& next_norm_w,
    double next_eps,
    const at::Tensor& next_scale_inv,
    at::Tensor& partials,
    at::Tensor& residual_out,
    at::Tensor& next_fp4,
    at::Tensor& next_sf) {
  TORCH_CHECK(act_fp4.dim() == 2 && w_fp4.dim() == 2 && residual.dim() == 2 &&
                  residual_out.dim() == 2 && next_fp4.dim() == 2,
              "act_fp4, w_fp4, residual, residual_out, next_fp4 must be 2D");
  const int dev_idx = act_fp4.get_device();
  const c10::cuda::CUDAGuard device_guard(act_fp4.device());
  check_byte_tensor(act_fp4, "act_fp4", dev_idx);
  check_byte_tensor(act_sf, "act_sf", dev_idx);
  check_byte_tensor(w_fp4, "w_fp4", dev_idx);
  check_byte_tensor(w_sf, "w_sf", dev_idx);
  check_scalar_f32(alpha, "alpha", dev_idx);
  check_bf16_tensor(post_norm_w, "post_norm_w", dev_idx);
  check_bf16_tensor(residual, "residual", dev_idx);
  check_bf16_tensor(next_norm_w, "next_norm_w", dev_idx);
  check_scalar_f32(next_scale_inv, "next_scale_inv", dev_idx);
  check_f32_partials(partials, "partials", dev_idx);
  check_bf16_tensor(residual_out, "residual_out", dev_idx);
  check_byte_tensor(next_fp4, "next_fp4", dev_idx);
  check_byte_tensor(next_sf, "next_sf", dev_idx);

  const int64_t M = residual_out.size(0);
  const int64_t H = residual_out.size(1);
  const int64_t K = act_fp4.size(1) * 2;
  TORCH_CHECK(act_fp4.size(0) == M && residual.size(0) == M && residual.size(1) == H &&
                  next_fp4.size(0) == M && next_fp4.size(1) == H / 2,
              "shape mismatch across act_fp4, residual, residual_out, and next_fp4");
  TORCH_CHECK(post_norm_w.dim() == 1 && post_norm_w.size(0) == H, "post_norm_w must be 1D [H]");
  TORCH_CHECK(next_norm_w.dim() == 1 && next_norm_w.size(0) == H, "next_norm_w must be 1D [H]");
  TORCH_CHECK(M >= 1 && M <= 128, "M must be in [1, 128], got ", M);
  TORCH_CHECK(H % 64 == 0 && H <= 8192 && K % 256 == 0,
              "H % 64 == 0 (<= 8192) and K % 256 == 0 required");
  TORCH_CHECK(w_fp4.size(0) == H && w_fp4.size(1) == K / 2, "w_fp4 shape mismatch");
  TORCH_CHECK(act_sf.numel() >= 128 * (K / 16), "act_sf too small");
  TORCH_CHECK(w_sf.numel() >= ((H + 127) / 128) * 128 * (K / 16),
              "w_sf too small for 128-row swizzled NVFP4 layout");
  TORCH_CHECK(next_sf.numel() >= 128 * (H / 16), "next_sf too small");
  TORCH_CHECK(partials.numel() >= M * H, "partials must hold at least M * H floats");

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  C10_CUDA_CHECK(w4a4::launch_w4a4_gemm_postnorm_res_next_prenorm_fp4(
      reinterpret_cast<const uint8_t*>(act_fp4.data_ptr()),
      reinterpret_cast<const uint8_t*>(act_sf.data_ptr()),
      reinterpret_cast<const uint8_t*>(w_fp4.data_ptr()),
      reinterpret_cast<const uint8_t*>(w_sf.data_ptr()),
      alpha.data_ptr<float>(),
      reinterpret_cast<const bf16_t*>(post_norm_w.data_ptr()),
      reinterpret_cast<const bf16_t*>(residual.data_ptr()),
      static_cast<float>(post_eps),
      reinterpret_cast<const bf16_t*>(next_norm_w.data_ptr()),
      static_cast<float>(next_eps),
      next_scale_inv.data_ptr<float>(),
      partials.data_ptr<float>(),
      partials.numel(),
      reinterpret_cast<bf16_t*>(residual_out.data_ptr()),
      reinterpret_cast<uint8_t*>(next_fp4.data_ptr()),
      reinterpret_cast<uint8_t*>(next_sf.data_ptr()),
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(H),
      static_cast<uint32_t>(K),
      dev_idx,
      stream));
}

// ============================================================================
// Single-Op C++ Composite Dispatch With Thread-Local (device, stream) Scratch
//   Collapses 3 Python torch.ops calls + workspace.py lookups into 1 C++ op.
// ============================================================================
struct T4ACppScratch {
  at::Tensor act_fp4;
  at::Tensor act_sf;
  at::Tensor mid_fp4;
  at::Tensor mid_sf;
  at::Tensor partials;
  uint8_t* act_fp4_ptr = nullptr;
  uint8_t* act_sf_ptr = nullptr;
  uint8_t* mid_fp4_ptr = nullptr;
  uint8_t* mid_sf_ptr = nullptr;
  float* partials_ptr = nullptr;
  int64_t partials_numel = 0;
};

constexpr int64_t kCppScratchMaxM = 128;
constexpr int64_t kCppScratchMaxK = 32768;
constexpr int64_t kCppScratchMaxPartialsFloats = 4 * kCppScratchMaxM * 12288;

using StreamKey = std::pair<int, cudaStream_t>;

std::mutex& cpp_scratch_mutex() {
  static std::mutex mtx;
  return mtx;
}

std::map<StreamKey, T4ACppScratch>& cpp_scratch_global_map() {
  static std::map<StreamKey, T4ACppScratch> m;
  return m;
}

T4ACppScratch allocate_t4a_cpp_scratch(int dev_idx) {
  const c10::cuda::CUDAGuard device_guard(dev_idx);
  const auto u8_opts = at::TensorOptions().dtype(at::kByte).device(at::kCUDA, dev_idx);
  const auto f32_opts = at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, dev_idx);
  T4ACppScratch s;
  s.act_fp4 = at::empty({kCppScratchMaxM * (kCppScratchMaxK / 2)}, u8_opts);
  s.act_sf = at::zeros({128 * (kCppScratchMaxK / 16)}, u8_opts);
  s.mid_fp4 = at::empty({kCppScratchMaxM * (kCppScratchMaxK / 2)}, u8_opts);
  s.mid_sf = at::zeros({128 * (kCppScratchMaxK / 16)}, u8_opts);
  s.partials = at::empty({kCppScratchMaxPartialsFloats}, f32_opts);
  s.act_fp4_ptr = reinterpret_cast<uint8_t*>(s.act_fp4.data_ptr());
  s.act_sf_ptr = reinterpret_cast<uint8_t*>(s.act_sf.data_ptr());
  s.mid_fp4_ptr = reinterpret_cast<uint8_t*>(s.mid_fp4.data_ptr());
  s.mid_sf_ptr = reinterpret_cast<uint8_t*>(s.mid_sf.data_ptr());
  s.partials_ptr = s.partials.data_ptr<float>();
  s.partials_numel = s.partials.numel();
  return s;
}

const T4ACppScratch& get_t4a_cpp_scratch(int dev_idx, cudaStream_t stream) {
  thread_local std::vector<std::pair<StreamKey, const T4ACppScratch*>> tl_cache;
  const StreamKey key{dev_idx, stream};
  for (const auto& kv : tl_cache) {
    if (kv.first == key) {
      return *kv.second;
    }
  }

  std::lock_guard<std::mutex> lock(cpp_scratch_mutex());
  auto& gmap = cpp_scratch_global_map();
  auto it = gmap.find(key);
  if (it != gmap.end()) {
    tl_cache.emplace_back(key, &it->second);
    return it->second;
  }

  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  const bool capturing =
      (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess) &&
      (cap_status != cudaStreamCaptureStatusNone);
  if (capturing) {
    const cudaStream_t def_stream = c10::cuda::getDefaultCUDAStream(dev_idx).stream();
    if (def_stream != stream) {
      auto def_it = gmap.find(StreamKey{dev_idx, def_stream});
      if (def_it != gmap.end()) {
        // Capture-safe default-stream fallback (matches workspace.py / muse_sm120_t4b.py):
        // do not cache under `stream` so future eager runs on `stream` stay isolated.
        return def_it->second;
      }
    }
    TORCH_CHECK(
        false,
        "blackwell_nvfp4 C++ composite W4A4 scratch pool was not pre-allocated for this CUDA "
        "stream (or the default stream) before graph capture. Call "
        "torch.ops.blackwell_nvfp4.w4a4_warmup_cpp_scratch(device_index) outside capture first.");
  }

  auto inserted = gmap.emplace(key, allocate_t4a_cpp_scratch(dev_idx));
  tl_cache.emplace_back(key, &inserted.first->second);
  return inserted.first->second;
}

struct DynAmaxScratch {
  static constexpr uint32_t kMaxBlocks = 512u;
  float* block_amax = nullptr;  // [kMaxBlocks]
  float* scale_inv = nullptr;   // [1]
};

std::mutex& dyn_amax_scratch_mutex() {
  static std::mutex mtx;
  return mtx;
}

std::map<StreamKey, DynAmaxScratch>& dyn_amax_scratch_map() {
  static std::map<StreamKey, DynAmaxScratch> m;
  return m;
}

DynAmaxScratch get_dyn_amax_scratch(int dev_idx, cudaStream_t stream) {
  thread_local std::vector<std::pair<StreamKey, DynAmaxScratch>> tl_cache;
  const StreamKey key{dev_idx, stream};
  for (const auto& kv : tl_cache) {
    if (kv.first == key) {
      return kv.second;
    }
  }

  std::lock_guard<std::mutex> lock(dyn_amax_scratch_mutex());
  auto& gmap = dyn_amax_scratch_map();
  auto it = gmap.find(key);
  if (it != gmap.end()) {
    tl_cache.emplace_back(key, it->second);
    return it->second;
  }

  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  const bool capturing =
      (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess) &&
      (cap_status != cudaStreamCaptureStatusNone);
  if (capturing) {
    const cudaStream_t def_stream = c10::cuda::getDefaultCUDAStream(dev_idx).stream();
    if (def_stream != stream) {
      auto def_it = gmap.find(StreamKey{dev_idx, def_stream});
      if (def_it != gmap.end()) {
        return def_it->second;
      }
    }
    TORCH_CHECK(
        false,
        "blackwell_nvfp4 dynamic-AMAX quant scratch was not pre-allocated for this CUDA stream "
        "(or the default stream) before graph capture. Call "
        "torch.ops.blackwell_nvfp4.w4a4_warmup_cpp_scratch(device_index) or run one eager "
        "bf16_to_fp4_dynamic_quant call outside capture first.");
  }

  const c10::cuda::CUDAGuard device_guard(dev_idx);
  float* ptr = nullptr;
  C10_CUDA_CHECK(cudaMalloc(&ptr, static_cast<size_t>(DynAmaxScratch::kMaxBlocks + 1u) * sizeof(float)));
  DynAmaxScratch s{ptr, ptr + DynAmaxScratch::kMaxBlocks};
  auto inserted = gmap.emplace(key, s);
  tl_cache.emplace_back(key, inserted.first->second);
  return inserted.first->second;
}

void bf16_to_fp4_dynamic_quant_cuda(
    const at::Tensor& x,
    const at::Tensor& w_global_scale,
    at::Tensor& out_fp4,
    at::Tensor& out_sf,
    at::Tensor& out_alpha) {
  TORCH_CHECK(x.dim() == 2, "x must be 2D [M, K]");
  const at::Tensor x_c = x.is_contiguous() ? x : x.contiguous();
  const int dev_idx = x_c.get_device();
  const c10::cuda::CUDAGuard device_guard(x_c.device());
  check_bf16_tensor(x_c, "x", dev_idx);
  check_scalar_f32(w_global_scale, "w_global_scale", dev_idx);
  check_byte_tensor(out_fp4, "out_fp4", dev_idx);
  check_byte_tensor(out_sf, "out_sf", dev_idx);
  check_scalar_f32(out_alpha, "out_alpha", dev_idx);

  const int64_t M = x_c.size(0);
  const int64_t K = x_c.size(1);
  TORCH_CHECK(M >= 1, "M must be >= 1, got ", M);
  TORCH_CHECK(K % 64 == 0, "K must be multiple of 64, got ", K);
  const int64_t M_pad = ((M + 127) / 128) * 128;
  TORCH_CHECK(out_fp4.dim() == 2 && out_fp4.size(0) == M && out_fp4.size(1) == K / 2,
              "out_fp4 shape mismatch");
  TORCH_CHECK(out_sf.numel() >= M_pad * (K / 16),
              "out_sf too small for 128x4 swizzled layout: need >= ", M_pad * (K / 16));

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  const DynAmaxScratch dyn_sc = get_dyn_amax_scratch(dev_idx, stream);
  C10_CUDA_CHECK(w4a4::launch_bf16_to_fp4_dynamic_quant(
      reinterpret_cast<const bf16_t*>(x_c.data_ptr()),
      w_global_scale.data_ptr<float>(),
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(K),
      dyn_sc.block_amax,
      DynAmaxScratch::kMaxBlocks,
      dyn_sc.scale_inv,
      reinterpret_cast<uint8_t*>(out_fp4.data_ptr()),
      reinterpret_cast<uint8_t*>(out_sf.data_ptr()),
      out_alpha.data_ptr<float>(),
      dev_idx,
      stream));
}

void w4a4_warmup_cpp_scratch_impl(int64_t device_index) {
  const int dev_idx =
      (device_index >= 0) ? static_cast<int>(device_index) : static_cast<int>(c10::cuda::current_device());
  const cudaStream_t cur_stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  const cudaStream_t def_stream = c10::cuda::getDefaultCUDAStream(dev_idx).stream();
  (void)get_t4a_cpp_scratch(dev_idx, cur_stream);
  (void)get_dyn_amax_scratch(dev_idx, cur_stream);
  if (def_stream != cur_stream) {
    (void)get_t4a_cpp_scratch(dev_idx, def_stream);
    (void)get_dyn_amax_scratch(dev_idx, def_stream);
  }
}

bool w4a4_is_cpp_scratch_warmed_impl(int64_t device_index) {
  const int dev_idx =
      (device_index >= 0) ? static_cast<int>(device_index) : static_cast<int>(c10::cuda::current_device());
  const cudaStream_t cur_stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  const cudaStream_t def_stream = c10::cuda::getDefaultCUDAStream(dev_idx).stream();
  std::lock_guard<std::mutex> lock(cpp_scratch_mutex());
  const auto& gmap = cpp_scratch_global_map();
  if (gmap.find(StreamKey{dev_idx, cur_stream}) != gmap.end()) {
    return true;
  }
  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  const bool capturing =
      (cudaStreamIsCapturing(cur_stream, &cap_status) == cudaSuccess) &&
      (cap_status != cudaStreamCaptureStatusNone);
  if (capturing && def_stream != cur_stream) {
    return gmap.find(StreamKey{dev_idx, def_stream}) != gmap.end();
  }
  return false;
}

at::Tensor w4a4_mlp_postnorm_fused_c_cuda(
    const at::Tensor& x,
    const at::Tensor& pre_norm_w,
    double pre_eps,
    const at::Tensor& gu_w,
    const at::Tensor& gu_sf,
    const at::Tensor& gu_alpha,
    const at::Tensor& gu_in_scale_inv,
    const at::Tensor& dn_w,
    const at::Tensor& dn_sf,
    const at::Tensor& dn_alpha,
    const at::Tensor& dn_in_scale_inv,
    const at::Tensor& post_norm_w,
    double post_eps,
    const std::optional<at::Tensor>& next_norm_w,
    double next_eps,
    const std::optional<at::Tensor>& next_norm_out) {
  TORCH_CHECK(x.dim() == 2 && gu_w.dim() == 2 && dn_w.dim() == 2,
              "x, gu_w, dn_w must be 2D");
  const at::Tensor x_c = x.is_contiguous() ? x : x.contiguous();
  const int dev_idx = x_c.get_device();
  const c10::cuda::CUDAGuard device_guard(x_c.device());
  check_bf16_tensor(x_c, "x", dev_idx);
  check_bf16_tensor(pre_norm_w, "pre_norm_w", dev_idx);
  check_byte_tensor(gu_w, "gu_w", dev_idx);
  check_byte_tensor(gu_sf, "gu_sf", dev_idx);
  check_scalar_f32(gu_alpha, "gu_alpha", dev_idx);
  check_scalar_f32(gu_in_scale_inv, "gu_in_scale_inv", dev_idx);
  check_byte_tensor(dn_w, "dn_w", dev_idx);
  check_byte_tensor(dn_sf, "dn_sf", dev_idx);
  check_scalar_f32(dn_alpha, "dn_alpha", dev_idx);
  check_scalar_f32(dn_in_scale_inv, "dn_in_scale_inv", dev_idx);
  check_bf16_tensor(post_norm_w, "post_norm_w", dev_idx);

  const int64_t M = x_c.size(0);
  const int64_t H = x_c.size(1);
  const int64_t I_DIM = dn_w.size(1) * 2;
  TORCH_CHECK(M >= 1 && M <= 128, "M must be in [1, 128], got ", M);
  TORCH_CHECK(H % 256 == 0 && H <= 8192, "H % 256 == 0 and H <= 8192 required");
  TORCH_CHECK(I_DIM % 256 == 0 && I_DIM <= kCppScratchMaxK,
              "I_DIM % 256 == 0 and I_DIM <= 32768 required");
  TORCH_CHECK(pre_norm_w.dim() == 1 && pre_norm_w.size(0) == H, "pre_norm_w shape must be [H]");
  TORCH_CHECK(post_norm_w.dim() == 1 && post_norm_w.size(0) == H, "post_norm_w shape must be [H]");
  TORCH_CHECK(gu_w.size(0) == 2 * I_DIM && gu_w.size(1) == H / 2, "gu_w shape mismatch");
  TORCH_CHECK(dn_w.size(0) == H && dn_w.size(1) == I_DIM / 2, "dn_w shape mismatch");
  TORCH_CHECK(gu_sf.numel() >= ((2 * I_DIM + 127) / 128) * 128 * (H / 16), "gu_sf too small");
  TORCH_CHECK(dn_sf.numel() >= ((H + 127) / 128) * 128 * (I_DIM / 16), "dn_sf too small");

  const bool has_next_w = next_norm_w.has_value() && next_norm_w->defined();
  const bool has_next_out = next_norm_out.has_value() && next_norm_out->defined();
  const bool fuse_next = has_next_w && has_next_out;
  TORCH_CHECK(
      has_next_w == has_next_out,
      "next_norm_w and next_norm_out must either both be provided or both be None");
  if (fuse_next) {
    check_bf16_tensor(*next_norm_w, "next_norm_w", dev_idx);
    check_bf16_tensor(*next_norm_out, "next_norm_out", dev_idx);
    TORCH_CHECK(next_norm_w->dim() == 1 && next_norm_w->size(0) == H, "next_norm_w must be [H]");
    TORCH_CHECK(next_norm_out->dim() == 2 && next_norm_out->size(0) == M &&
                    next_norm_out->size(1) == H,
                "next_norm_out must be [M, H]");
  }

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  const T4ACppScratch& sc = get_t4a_cpp_scratch(dev_idx, stream);
  at::Tensor out = at::empty_like(x_c);

  C10_CUDA_CHECK(w4a4::launch_fused_rmsnorm_fp4_quant(
      reinterpret_cast<const bf16_t*>(x_c.data_ptr()),
      reinterpret_cast<const bf16_t*>(pre_norm_w.data_ptr()),
      gu_in_scale_inv.data_ptr<float>(),
      static_cast<float>(pre_eps),
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(H),
      sc.act_fp4_ptr,
      sc.act_sf_ptr,
      stream,
      /*zero_pad_rows=*/false));

  C10_CUDA_CHECK(w4a4::launch_fused_gate_up_swiglu_fp4(
      sc.act_fp4_ptr,
      sc.act_sf_ptr,
      reinterpret_cast<const uint8_t*>(gu_w.data_ptr()),
      reinterpret_cast<const uint8_t*>(gu_sf.data_ptr()),
      gu_alpha.data_ptr<float>(),
      dn_in_scale_inv.data_ptr<float>(),
      sc.mid_fp4_ptr,
      sc.mid_sf_ptr,
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(I_DIM),
      static_cast<uint32_t>(H),
      stream));

  if (fuse_next) {
    C10_CUDA_CHECK(w4a4::launch_w4a4_gemm_postnorm_res_next_prenorm(
        sc.mid_fp4_ptr,
        sc.mid_sf_ptr,
        reinterpret_cast<const uint8_t*>(dn_w.data_ptr()),
        reinterpret_cast<const uint8_t*>(dn_sf.data_ptr()),
        dn_alpha.data_ptr<float>(),
        reinterpret_cast<const bf16_t*>(post_norm_w.data_ptr()),
        reinterpret_cast<const bf16_t*>(x_c.data_ptr()),
        static_cast<float>(post_eps),
        reinterpret_cast<const bf16_t*>(next_norm_w->data_ptr()),
        static_cast<float>(next_eps),
        sc.partials_ptr,
        sc.partials_numel,
        reinterpret_cast<bf16_t*>(out.data_ptr()),
        reinterpret_cast<bf16_t*>(next_norm_out->data_ptr()),
        static_cast<uint32_t>(M),
        static_cast<uint32_t>(H),
        static_cast<uint32_t>(I_DIM),
        dev_idx,
        stream));
  } else {
    C10_CUDA_CHECK(w4a4::launch_w4a4_gemm_postnorm_res(
        sc.mid_fp4_ptr,
        sc.mid_sf_ptr,
        reinterpret_cast<const uint8_t*>(dn_w.data_ptr()),
        reinterpret_cast<const uint8_t*>(dn_sf.data_ptr()),
        dn_alpha.data_ptr<float>(),
        reinterpret_cast<const bf16_t*>(post_norm_w.data_ptr()),
        reinterpret_cast<const bf16_t*>(x_c.data_ptr()),
        static_cast<float>(post_eps),
        sc.partials_ptr,
        sc.partials_numel,
        reinterpret_cast<bf16_t*>(out.data_ptr()),
        static_cast<uint32_t>(M),
        static_cast<uint32_t>(H),
        static_cast<uint32_t>(I_DIM),
        dev_idx,
        stream));
  }
  return out;
}

at::Tensor w4a4_mlp_postnorm_from_fp4_fused_c_cuda(
    const at::Tensor& act_fp4,
    const at::Tensor& act_sf,
    const at::Tensor& residual,
    const at::Tensor& gu_w,
    const at::Tensor& gu_sf,
    const at::Tensor& gu_alpha,
    const at::Tensor& dn_w,
    const at::Tensor& dn_sf,
    const at::Tensor& dn_alpha,
    const at::Tensor& dn_in_scale_inv,
    const at::Tensor& post_norm_w,
    double post_eps,
    const std::optional<at::Tensor>& next_norm_w,
    double next_eps,
    const std::optional<at::Tensor>& next_norm_out) {
  TORCH_CHECK(act_fp4.dim() == 2 && residual.dim() == 2 && gu_w.dim() == 2 && dn_w.dim() == 2,
              "act_fp4, residual, gu_w, dn_w must be 2D");
  const at::Tensor res_c = residual.is_contiguous() ? residual : residual.contiguous();
  const int dev_idx = act_fp4.get_device();
  const c10::cuda::CUDAGuard device_guard(act_fp4.device());
  check_byte_tensor(act_fp4, "act_fp4", dev_idx);
  check_byte_tensor(act_sf, "act_sf", dev_idx);
  check_bf16_tensor(res_c, "residual", dev_idx);
  check_byte_tensor(gu_w, "gu_w", dev_idx);
  check_byte_tensor(gu_sf, "gu_sf", dev_idx);
  check_scalar_f32(gu_alpha, "gu_alpha", dev_idx);
  check_byte_tensor(dn_w, "dn_w", dev_idx);
  check_byte_tensor(dn_sf, "dn_sf", dev_idx);
  check_scalar_f32(dn_alpha, "dn_alpha", dev_idx);
  check_scalar_f32(dn_in_scale_inv, "dn_in_scale_inv", dev_idx);
  check_bf16_tensor(post_norm_w, "post_norm_w", dev_idx);

  const int64_t M = res_c.size(0);
  const int64_t H = res_c.size(1);
  const int64_t I_DIM = dn_w.size(1) * 2;
  TORCH_CHECK(M >= 1 && M <= 128, "M must be in [1, 128], got ", M);
  TORCH_CHECK(H % 256 == 0 && H <= 8192, "H % 256 == 0 and H <= 8192 required");
  TORCH_CHECK(I_DIM % 256 == 0 && I_DIM <= kCppScratchMaxK,
              "I_DIM % 256 == 0 and I_DIM <= 32768 required");
  TORCH_CHECK(act_fp4.size(0) == M && act_fp4.size(1) == H / 2, "act_fp4 shape mismatch");
  TORCH_CHECK(act_sf.numel() >= 128 * (H / 16), "act_sf too small");
  TORCH_CHECK(post_norm_w.dim() == 1 && post_norm_w.size(0) == H, "post_norm_w shape must be [H]");
  TORCH_CHECK(gu_w.size(0) == 2 * I_DIM && gu_w.size(1) == H / 2, "gu_w shape mismatch");
  TORCH_CHECK(dn_w.size(0) == H && dn_w.size(1) == I_DIM / 2, "dn_w shape mismatch");
  TORCH_CHECK(gu_sf.numel() >= ((2 * I_DIM + 127) / 128) * 128 * (H / 16), "gu_sf too small");
  TORCH_CHECK(dn_sf.numel() >= ((H + 127) / 128) * 128 * (I_DIM / 16), "dn_sf too small");

  const bool has_next_w = next_norm_w.has_value() && next_norm_w->defined();
  const bool has_next_out = next_norm_out.has_value() && next_norm_out->defined();
  const bool fuse_next = has_next_w && has_next_out;
  TORCH_CHECK(
      has_next_w == has_next_out,
      "next_norm_w and next_norm_out must either both be provided or both be None");
  if (fuse_next) {
    check_bf16_tensor(*next_norm_w, "next_norm_w", dev_idx);
    check_bf16_tensor(*next_norm_out, "next_norm_out", dev_idx);
    TORCH_CHECK(next_norm_w->dim() == 1 && next_norm_w->size(0) == H, "next_norm_w must be [H]");
    TORCH_CHECK(next_norm_out->dim() == 2 && next_norm_out->size(0) == M &&
                    next_norm_out->size(1) == H,
                "next_norm_out must be [M, H]");
  }

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  const T4ACppScratch& sc = get_t4a_cpp_scratch(dev_idx, stream);
  at::Tensor out = at::empty_like(res_c);

  C10_CUDA_CHECK(w4a4::launch_fused_gate_up_swiglu_fp4(
      reinterpret_cast<const uint8_t*>(act_fp4.data_ptr()),
      reinterpret_cast<const uint8_t*>(act_sf.data_ptr()),
      reinterpret_cast<const uint8_t*>(gu_w.data_ptr()),
      reinterpret_cast<const uint8_t*>(gu_sf.data_ptr()),
      gu_alpha.data_ptr<float>(),
      dn_in_scale_inv.data_ptr<float>(),
      sc.mid_fp4_ptr,
      sc.mid_sf_ptr,
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(I_DIM),
      static_cast<uint32_t>(H),
      stream));

  if (fuse_next) {
    C10_CUDA_CHECK(w4a4::launch_w4a4_gemm_postnorm_res_next_prenorm(
        sc.mid_fp4_ptr,
        sc.mid_sf_ptr,
        reinterpret_cast<const uint8_t*>(dn_w.data_ptr()),
        reinterpret_cast<const uint8_t*>(dn_sf.data_ptr()),
        dn_alpha.data_ptr<float>(),
        reinterpret_cast<const bf16_t*>(post_norm_w.data_ptr()),
        reinterpret_cast<const bf16_t*>(res_c.data_ptr()),
        static_cast<float>(post_eps),
        reinterpret_cast<const bf16_t*>(next_norm_w->data_ptr()),
        static_cast<float>(next_eps),
        sc.partials_ptr,
        sc.partials_numel,
        reinterpret_cast<bf16_t*>(out.data_ptr()),
        reinterpret_cast<bf16_t*>(next_norm_out->data_ptr()),
        static_cast<uint32_t>(M),
        static_cast<uint32_t>(H),
        static_cast<uint32_t>(I_DIM),
        dev_idx,
        stream));
  } else {
    C10_CUDA_CHECK(w4a4::launch_w4a4_gemm_postnorm_res(
        sc.mid_fp4_ptr,
        sc.mid_sf_ptr,
        reinterpret_cast<const uint8_t*>(dn_w.data_ptr()),
        reinterpret_cast<const uint8_t*>(dn_sf.data_ptr()),
        dn_alpha.data_ptr<float>(),
        reinterpret_cast<const bf16_t*>(post_norm_w.data_ptr()),
        reinterpret_cast<const bf16_t*>(res_c.data_ptr()),
        static_cast<float>(post_eps),
        sc.partials_ptr,
        sc.partials_numel,
        reinterpret_cast<bf16_t*>(out.data_ptr()),
        static_cast<uint32_t>(M),
        static_cast<uint32_t>(H),
        static_cast<uint32_t>(I_DIM),
        dev_idx,
        stream));
  }
  return out;
}

at::Tensor w4a4_mlp_prenorm_fused_c_cuda(
    const at::Tensor& x,
    const at::Tensor& gu_w,
    const at::Tensor& gu_sf,
    const at::Tensor& gu_alpha,
    const at::Tensor& gu_in_scale_inv,
    const at::Tensor& dn_w,
    const at::Tensor& dn_sf,
    const at::Tensor& dn_alpha,
    const at::Tensor& dn_in_scale_inv,
    const std::optional<at::Tensor>& residual) {
  TORCH_CHECK(x.dim() == 2 && gu_w.dim() == 2 && dn_w.dim() == 2,
              "x, gu_w, dn_w must be 2D");
  const at::Tensor x_c = x.is_contiguous() ? x : x.contiguous();
  const int dev_idx = x_c.get_device();
  const c10::cuda::CUDAGuard device_guard(x_c.device());
  check_bf16_tensor(x_c, "x", dev_idx);
  check_byte_tensor(gu_w, "gu_w", dev_idx);
  check_byte_tensor(gu_sf, "gu_sf", dev_idx);
  check_scalar_f32(gu_alpha, "gu_alpha", dev_idx);
  check_scalar_f32(gu_in_scale_inv, "gu_in_scale_inv", dev_idx);
  check_byte_tensor(dn_w, "dn_w", dev_idx);
  check_byte_tensor(dn_sf, "dn_sf", dev_idx);
  check_scalar_f32(dn_alpha, "dn_alpha", dev_idx);
  check_scalar_f32(dn_in_scale_inv, "dn_in_scale_inv", dev_idx);

  const int64_t M = x_c.size(0);
  const int64_t H = x_c.size(1);
  const int64_t I_DIM = dn_w.size(1) * 2;
  TORCH_CHECK(M >= 1 && M <= 128, "M must be in [1, 128], got ", M);
  TORCH_CHECK(H % 256 == 0 && H <= 12288, "H % 256 == 0 and H <= 12288 required");
  TORCH_CHECK(I_DIM % 256 == 0 && I_DIM <= kCppScratchMaxK,
              "I_DIM % 256 == 0 and I_DIM <= 32768 required");
  TORCH_CHECK(gu_w.size(0) == 2 * I_DIM && gu_w.size(1) == H / 2, "gu_w shape mismatch");
  TORCH_CHECK(dn_w.size(0) == H && dn_w.size(1) == I_DIM / 2, "dn_w shape mismatch");
  TORCH_CHECK(gu_sf.numel() >= ((2 * I_DIM + 127) / 128) * 128 * (H / 16), "gu_sf too small");
  TORCH_CHECK(dn_sf.numel() >= ((H + 127) / 128) * 128 * (I_DIM / 16), "dn_sf too small");

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  const T4ACppScratch& sc = get_t4a_cpp_scratch(dev_idx, stream);
  at::Tensor out = at::empty_like(x_c);

  C10_CUDA_CHECK(w4a4::launch_bf16_to_fp4_quant(
      reinterpret_cast<const bf16_t*>(x_c.data_ptr()),
      gu_in_scale_inv.data_ptr<float>(),
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(H),
      sc.act_fp4_ptr,
      sc.act_sf_ptr,
      stream,
      /*zero_pad_rows=*/false));

  C10_CUDA_CHECK(w4a4::launch_fused_gate_up_swiglu_fp4(
      sc.act_fp4_ptr,
      sc.act_sf_ptr,
      reinterpret_cast<const uint8_t*>(gu_w.data_ptr()),
      reinterpret_cast<const uint8_t*>(gu_sf.data_ptr()),
      gu_alpha.data_ptr<float>(),
      dn_in_scale_inv.data_ptr<float>(),
      sc.mid_fp4_ptr,
      sc.mid_sf_ptr,
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(I_DIM),
      static_cast<uint32_t>(H),
      stream));

  if (residual.has_value() && residual->defined()) {
    const at::Tensor res_c = residual->is_contiguous() ? *residual : residual->contiguous();
    check_bf16_tensor(res_c, "residual", dev_idx);
    TORCH_CHECK(res_c.dim() == 2 && res_c.size(0) == M && res_c.size(1) == H,
                "residual shape must be [M, H]");
    C10_CUDA_CHECK(w4a4::launch_w4a4_gemm_res(
        sc.mid_fp4_ptr,
        sc.mid_sf_ptr,
        reinterpret_cast<const uint8_t*>(dn_w.data_ptr()),
        reinterpret_cast<const uint8_t*>(dn_sf.data_ptr()),
        dn_alpha.data_ptr<float>(),
        reinterpret_cast<const bf16_t*>(res_c.data_ptr()),
        sc.partials_ptr,
        sc.partials_numel,
        reinterpret_cast<bf16_t*>(out.data_ptr()),
        static_cast<uint32_t>(M),
        static_cast<uint32_t>(H),
        static_cast<uint32_t>(I_DIM),
        dev_idx,
        stream));
  } else {
    C10_CUDA_CHECK(w4a4::launch_w4a4_gemm(
        sc.mid_fp4_ptr,
        sc.mid_sf_ptr,
        reinterpret_cast<const uint8_t*>(dn_w.data_ptr()),
        reinterpret_cast<const uint8_t*>(dn_sf.data_ptr()),
        dn_alpha.data_ptr<float>(),
        sc.partials_ptr,
        sc.partials_numel,
        reinterpret_cast<bf16_t*>(out.data_ptr()),
        static_cast<uint32_t>(M),
        static_cast<uint32_t>(H),
        static_cast<uint32_t>(I_DIM),
        dev_idx,
        stream));
  }
  return out;
}

}  // namespace
}  // namespace blackwell_nvfp4

TORCH_LIBRARY_FRAGMENT(blackwell_nvfp4, m) {
  m.def(
      "bf16_to_fp4_dynamic_quant("
      "Tensor x, Tensor w_global_scale, "
      "Tensor(a!) out_fp4, Tensor(b!) out_sf, Tensor(c!) out_alpha) -> ()");
  m.def(
      "fused_add_rmsnorm_fp4_quant("
      "Tensor x, Tensor residual, Tensor norm_w, Tensor scale_inv, float eps, "
      "Tensor(a!) residual_out, Tensor(b!) out_fp4, Tensor(c!) out_sf) -> ()");
  m.def(
      "w4a4_gemm_postnorm_res_next_prenorm("
      "Tensor act_fp4, Tensor act_sf, Tensor w_fp4, Tensor w_sf, Tensor alpha, "
      "Tensor post_norm_w, Tensor residual, float post_eps, "
      "Tensor next_norm_w, float next_eps, "
      "Tensor(a!) partials, Tensor(b!) residual_out, Tensor(c!) next_norm_out) -> ()");
  m.def(
      "w4a4_gemm_postnorm_res_next_prenorm_fp4("
      "Tensor act_fp4, Tensor act_sf, Tensor w_fp4, Tensor w_sf, Tensor alpha, "
      "Tensor post_norm_w, Tensor residual, float post_eps, "
      "Tensor next_norm_w, float next_eps, Tensor next_scale_inv, "
      "Tensor(a!) partials, Tensor(b!) residual_out, "
      "Tensor(c!) next_fp4, Tensor(d!) next_sf) -> ()");
  m.def("w4a4_warmup_cpp_scratch(int device_index=-1) -> ()");
  m.def("w4a4_is_cpp_scratch_warmed(int device_index=-1) -> bool");
  m.def(
      "w4a4_mlp_postnorm_fused_c("
      "Tensor x, Tensor pre_norm_w, float pre_eps, "
      "Tensor gu_w, Tensor gu_sf, Tensor gu_alpha, Tensor gu_in_scale_inv, "
      "Tensor dn_w, Tensor dn_sf, Tensor dn_alpha, Tensor dn_in_scale_inv, "
      "Tensor post_norm_w, float post_eps, "
      "Tensor? next_norm_w=None, float next_eps=0.0, Tensor(a!)? next_norm_out=None) -> Tensor");
  m.def(
      "w4a4_mlp_postnorm_from_fp4_fused_c("
      "Tensor act_fp4, Tensor act_sf, Tensor residual, "
      "Tensor gu_w, Tensor gu_sf, Tensor gu_alpha, "
      "Tensor dn_w, Tensor dn_sf, Tensor dn_alpha, Tensor dn_in_scale_inv, "
      "Tensor post_norm_w, float post_eps, "
      "Tensor? next_norm_w=None, float next_eps=0.0, Tensor(a!)? next_norm_out=None) -> Tensor");
  m.def(
      "w4a4_mlp_prenorm_fused_c("
      "Tensor x, "
      "Tensor gu_w, Tensor gu_sf, Tensor gu_alpha, Tensor gu_in_scale_inv, "
      "Tensor dn_w, Tensor dn_sf, Tensor dn_alpha, Tensor dn_in_scale_inv, "
      "Tensor? residual=None) -> Tensor");
}

TORCH_LIBRARY_IMPL(blackwell_nvfp4, CompositeImplicitAutograd, m) {
  m.impl("w4a4_warmup_cpp_scratch", &blackwell_nvfp4::w4a4_warmup_cpp_scratch_impl);
  m.impl("w4a4_is_cpp_scratch_warmed", &blackwell_nvfp4::w4a4_is_cpp_scratch_warmed_impl);
}

TORCH_LIBRARY_IMPL(blackwell_nvfp4, CUDA, m) {
  m.impl("fused_rmsnorm_fp4_quant", &blackwell_nvfp4::fused_rmsnorm_fp4_quant_cuda);
  m.impl("bf16_to_fp4_quant", &blackwell_nvfp4::bf16_to_fp4_quant_cuda);
  m.impl("bf16_to_fp4_dynamic_quant", &blackwell_nvfp4::bf16_to_fp4_dynamic_quant_cuda);
  m.impl("fused_gate_up_swiglu_fp4", &blackwell_nvfp4::fused_gate_up_swiglu_fp4_cuda);
  m.impl("w4a4_gemm", &blackwell_nvfp4::w4a4_gemm_cuda);
  m.impl("w4a4_gemm_res", &blackwell_nvfp4::w4a4_gemm_res_cuda);
  m.impl("w4a4_gemm_postnorm_res", &blackwell_nvfp4::w4a4_gemm_postnorm_res_cuda);
  m.impl("fused_add_rmsnorm_fp4_quant", &blackwell_nvfp4::fused_add_rmsnorm_fp4_quant_cuda);
  m.impl("w4a4_gemm_postnorm_res_next_prenorm", &blackwell_nvfp4::w4a4_gemm_postnorm_res_next_prenorm_cuda);
  m.impl(
      "w4a4_gemm_postnorm_res_next_prenorm_fp4",
      &blackwell_nvfp4::w4a4_gemm_postnorm_res_next_prenorm_fp4_cuda);
  m.impl("w4a4_mlp_postnorm_fused_c", &blackwell_nvfp4::w4a4_mlp_postnorm_fused_c_cuda);
  m.impl(
      "w4a4_mlp_postnorm_from_fp4_fused_c",
      &blackwell_nvfp4::w4a4_mlp_postnorm_from_fp4_fused_c_cuda);
  m.impl("w4a4_mlp_prenorm_fused_c", &blackwell_nvfp4::w4a4_mlp_prenorm_fused_c_cuda);
}
