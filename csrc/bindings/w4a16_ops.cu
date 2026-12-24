// PyTorch CUDA bindings for SM120a Small-M (1 <= M <= 64) Swap-AB + Split-K
// W4A16_NVFP4 kernels (GEMM, Early-PDL RMSNorm+GEMM, GEMM+PostNorm(+Res), GateUp+SwiGLU).

#include "../kernels/sm120_w4a16_swapab.cuh"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

namespace blackwell_nvfp4 {

void init_w4a16_carveouts() {
  w4a16::init_carveouts();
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

void w4a16_gemm_cuda(
    const at::Tensor& x,
    const at::Tensor& w_fp4,
    const at::Tensor& w_sf,
    const at::Tensor& w_global_scale,
    at::Tensor& partials,
    at::Tensor& out) {
  TORCH_CHECK(x.dim() == 2 && w_fp4.dim() == 2 && w_sf.dim() == 2 && out.dim() == 2,
              "x, w_fp4, w_sf, out must be 2D");
  const int dev_idx = x.get_device();
  const c10::cuda::CUDAGuard device_guard(x.device());
  check_cuda_contiguous(x, "x", dev_idx);
  TORCH_CHECK(x.scalar_type() == at::kBFloat16, "x must have dtype bfloat16");
  check_byte_tensor(w_fp4, "w_fp4", dev_idx);
  check_byte_tensor(w_sf, "w_sf", dev_idx);
  check_cuda_contiguous(w_global_scale, "w_global_scale", dev_idx);
  TORCH_CHECK(w_global_scale.scalar_type() == at::kFloat && w_global_scale.numel() == 1,
              "w_global_scale must be a 1-element float32 tensor");
  check_cuda_contiguous(partials, "partials", dev_idx);
  TORCH_CHECK(partials.scalar_type() == at::kFloat, "partials must have dtype float32");
  check_cuda_contiguous(out, "out", dev_idx);
  TORCH_CHECK(out.scalar_type() == at::kBFloat16, "out must have dtype bfloat16");

  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  const int64_t N = out.size(1);
  TORCH_CHECK(out.size(0) == M, "out rows must match x rows");
  TORCH_CHECK(M >= 1 && M <= 64, "M must be in [1, 64], got ", M);
  TORCH_CHECK(N % 64 == 0 && K % 128 == 0, "N % 64 == 0 and K % 128 == 0 required");
  TORCH_CHECK(w_fp4.size(0) == N && w_fp4.size(1) == K / 2, "w_fp4 shape mismatch");
  TORCH_CHECK(w_sf.size(0) == N && w_sf.size(1) == K / 16, "w_sf shape mismatch");

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  C10_CUDA_CHECK(w4a16::launch_w4a16_gemm(
      reinterpret_cast<const bf16_t*>(x.data_ptr()),
      reinterpret_cast<const uint8_t*>(w_fp4.data_ptr()),
      reinterpret_cast<const uint8_t*>(w_sf.data_ptr()),
      w_global_scale.data_ptr<float>(),
      partials.data_ptr<float>(),
      partials.numel(),
      reinterpret_cast<bf16_t*>(out.data_ptr()),
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(N),
      static_cast<uint32_t>(K),
      dev_idx,
      stream));
}

void w4a16_rmsnorm_gemm_cuda(
    const at::Tensor& x,
    const at::Tensor& norm_w,
    double eps,
    at::Tensor& norm_buf,
    const at::Tensor& w_fp4,
    const at::Tensor& w_sf,
    const at::Tensor& w_global_scale,
    at::Tensor& partials,
    at::Tensor& out) {
  TORCH_CHECK(x.dim() == 2 && norm_buf.dim() == 2 && w_fp4.dim() == 2 &&
                  w_sf.dim() == 2 && out.dim() == 2,
              "x, norm_buf, w_fp4, w_sf, out must be 2D");
  const int dev_idx = x.get_device();
  const c10::cuda::CUDAGuard device_guard(x.device());
  check_cuda_contiguous(x, "x", dev_idx);
  TORCH_CHECK(x.scalar_type() == at::kBFloat16, "x must have dtype bfloat16");
  check_cuda_contiguous(norm_w, "norm_w", dev_idx);
  TORCH_CHECK(norm_w.scalar_type() == at::kBFloat16, "norm_w must have dtype bfloat16");
  check_cuda_contiguous(norm_buf, "norm_buf", dev_idx);
  TORCH_CHECK(norm_buf.scalar_type() == at::kBFloat16, "norm_buf must have dtype bfloat16");
  check_byte_tensor(w_fp4, "w_fp4", dev_idx);
  check_byte_tensor(w_sf, "w_sf", dev_idx);
  check_cuda_contiguous(w_global_scale, "w_global_scale", dev_idx);
  TORCH_CHECK(w_global_scale.scalar_type() == at::kFloat && w_global_scale.numel() == 1,
              "w_global_scale must be a 1-element float32 tensor");
  check_cuda_contiguous(partials, "partials", dev_idx);
  TORCH_CHECK(partials.scalar_type() == at::kFloat, "partials must have dtype float32");
  check_cuda_contiguous(out, "out", dev_idx);
  TORCH_CHECK(out.scalar_type() == at::kBFloat16, "out must have dtype bfloat16");

  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  const int64_t N = out.size(1);
  TORCH_CHECK(M >= 1 && M <= 64, "M must be in [1, 64], got ", M);
  TORCH_CHECK(N % 64 == 0 && K % 128 == 0 && K <= 8192,
              "N % 64 == 0 and K % 128 == 0 (<= 8192) required");
  TORCH_CHECK(norm_w.dim() == 1 && norm_w.size(0) == K, "norm_w shape must be [K]");
  TORCH_CHECK(norm_buf.size(0) == M && norm_buf.size(1) == K, "norm_buf shape must be [M, K]");
  TORCH_CHECK(out.size(0) == M, "out rows must match x rows");
  TORCH_CHECK(w_fp4.size(0) == N && w_fp4.size(1) == K / 2, "w_fp4 shape mismatch");
  TORCH_CHECK(w_sf.size(0) == N && w_sf.size(1) == K / 16, "w_sf shape mismatch");

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  C10_CUDA_CHECK(w4a16::launch_w4a16_rmsnorm_gemm(
      reinterpret_cast<const bf16_t*>(x.data_ptr()),
      reinterpret_cast<const bf16_t*>(norm_w.data_ptr()),
      static_cast<float>(eps),
      reinterpret_cast<bf16_t*>(norm_buf.data_ptr()),
      reinterpret_cast<const uint8_t*>(w_fp4.data_ptr()),
      reinterpret_cast<const uint8_t*>(w_sf.data_ptr()),
      w_global_scale.data_ptr<float>(),
      partials.data_ptr<float>(),
      partials.numel(),
      reinterpret_cast<bf16_t*>(out.data_ptr()),
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(N),
      static_cast<uint32_t>(K),
      dev_idx,
      stream));
}

void w4a16_gemm_postnorm_res_cuda(
    const at::Tensor& x,
    const at::Tensor& w_fp4,
    const at::Tensor& w_sf,
    const at::Tensor& w_global_scale,
    const at::Tensor& norm_w,
    const at::Tensor& residual,
    double eps,
    at::Tensor& partials,
    at::Tensor& out) {
  TORCH_CHECK(x.dim() == 2 && w_fp4.dim() == 2 && w_sf.dim() == 2 &&
                  residual.dim() == 2 && out.dim() == 2,
              "x, w_fp4, w_sf, residual, out must be 2D");
  const int dev_idx = x.get_device();
  const c10::cuda::CUDAGuard device_guard(x.device());
  check_cuda_contiguous(x, "x", dev_idx);
  TORCH_CHECK(x.scalar_type() == at::kBFloat16, "x must have dtype bfloat16");
  check_byte_tensor(w_fp4, "w_fp4", dev_idx);
  check_byte_tensor(w_sf, "w_sf", dev_idx);
  check_cuda_contiguous(w_global_scale, "w_global_scale", dev_idx);
  TORCH_CHECK(w_global_scale.scalar_type() == at::kFloat && w_global_scale.numel() == 1,
              "w_global_scale must be a 1-element float32 tensor");
  check_cuda_contiguous(norm_w, "norm_w", dev_idx);
  TORCH_CHECK(norm_w.scalar_type() == at::kBFloat16, "norm_w must have dtype bfloat16");
  check_cuda_contiguous(residual, "residual", dev_idx);
  TORCH_CHECK(residual.scalar_type() == at::kBFloat16, "residual must have dtype bfloat16");
  check_cuda_contiguous(partials, "partials", dev_idx);
  TORCH_CHECK(partials.scalar_type() == at::kFloat, "partials must have dtype float32");
  check_cuda_contiguous(out, "out", dev_idx);
  TORCH_CHECK(out.scalar_type() == at::kBFloat16, "out must have dtype bfloat16");

  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  const int64_t N = out.size(1);
  TORCH_CHECK(M >= 1 && M <= 64, "M must be in [1, 64], got ", M);
  TORCH_CHECK(N % 64 == 0 && N <= 8192 && K % 128 == 0,
              "N % 64 == 0 (<= 8192) and K % 128 == 0 required");
  TORCH_CHECK(norm_w.dim() == 1 && norm_w.size(0) == N, "norm_w shape must be [N]");
  TORCH_CHECK(residual.size(0) == M && residual.size(1) == N && out.size(0) == M,
              "residual and out shape must be [M, N]");
  TORCH_CHECK(w_fp4.size(0) == N && w_fp4.size(1) == K / 2, "w_fp4 shape mismatch");
  TORCH_CHECK(w_sf.size(0) == N && w_sf.size(1) == K / 16, "w_sf shape mismatch");
  TORCH_CHECK(partials.numel() >= M * N, "partials must hold at least M * N floats");

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  C10_CUDA_CHECK(w4a16::launch_w4a16_gemm_postnorm_res(
      reinterpret_cast<const bf16_t*>(x.data_ptr()),
      reinterpret_cast<const uint8_t*>(w_fp4.data_ptr()),
      reinterpret_cast<const uint8_t*>(w_sf.data_ptr()),
      w_global_scale.data_ptr<float>(),
      reinterpret_cast<const bf16_t*>(norm_w.data_ptr()),
      reinterpret_cast<const bf16_t*>(residual.data_ptr()),
      static_cast<float>(eps),
      partials.data_ptr<float>(),
      partials.numel(),
      reinterpret_cast<bf16_t*>(out.data_ptr()),
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(N),
      static_cast<uint32_t>(K),
      dev_idx,
      stream));
}

void w4a16_gemm_rmsnorm_cuda(
    const at::Tensor& x,
    const at::Tensor& w_fp4,
    const at::Tensor& w_sf,
    const at::Tensor& w_global_scale,
    const at::Tensor& norm_w,
    double eps,
    at::Tensor& partials,
    at::Tensor& out) {
  TORCH_CHECK(x.dim() == 2 && w_fp4.dim() == 2 && w_sf.dim() == 2 && out.dim() == 2,
              "x, w_fp4, w_sf, out must be 2D");
  const int dev_idx = x.get_device();
  const c10::cuda::CUDAGuard device_guard(x.device());
  check_cuda_contiguous(x, "x", dev_idx);
  TORCH_CHECK(x.scalar_type() == at::kBFloat16, "x must have dtype bfloat16");
  check_byte_tensor(w_fp4, "w_fp4", dev_idx);
  check_byte_tensor(w_sf, "w_sf", dev_idx);
  check_cuda_contiguous(w_global_scale, "w_global_scale", dev_idx);
  TORCH_CHECK(w_global_scale.scalar_type() == at::kFloat && w_global_scale.numel() == 1,
              "w_global_scale must be a 1-element float32 tensor");
  check_cuda_contiguous(norm_w, "norm_w", dev_idx);
  TORCH_CHECK(norm_w.scalar_type() == at::kBFloat16, "norm_w must have dtype bfloat16");
  check_cuda_contiguous(partials, "partials", dev_idx);
  TORCH_CHECK(partials.scalar_type() == at::kFloat, "partials must have dtype float32");
  check_cuda_contiguous(out, "out", dev_idx);
  TORCH_CHECK(out.scalar_type() == at::kBFloat16, "out must have dtype bfloat16");

  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  const int64_t N = out.size(1);
  TORCH_CHECK(M >= 1 && M <= 64, "M must be in [1, 64], got ", M);
  TORCH_CHECK(N % 64 == 0 && N <= 8192 && K % 128 == 0,
              "N % 64 == 0 (<= 8192) and K % 128 == 0 required");
  TORCH_CHECK(norm_w.dim() == 1 && norm_w.size(0) == N, "norm_w shape must be [N]");
  TORCH_CHECK(out.size(0) == M, "out shape must be [M, N]");
  TORCH_CHECK(w_fp4.size(0) == N && w_fp4.size(1) == K / 2, "w_fp4 shape mismatch");
  TORCH_CHECK(w_sf.size(0) == N && w_sf.size(1) == K / 16, "w_sf shape mismatch");
  TORCH_CHECK(partials.numel() >= M * N, "partials must hold at least M * N floats");

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  C10_CUDA_CHECK(w4a16::launch_w4a16_gemm_rmsnorm(
      reinterpret_cast<const bf16_t*>(x.data_ptr()),
      reinterpret_cast<const uint8_t*>(w_fp4.data_ptr()),
      reinterpret_cast<const uint8_t*>(w_sf.data_ptr()),
      w_global_scale.data_ptr<float>(),
      reinterpret_cast<const bf16_t*>(norm_w.data_ptr()),
      static_cast<float>(eps),
      partials.data_ptr<float>(),
      partials.numel(),
      reinterpret_cast<bf16_t*>(out.data_ptr()),
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(N),
      static_cast<uint32_t>(K),
      dev_idx,
      stream));
}

void w4a16_gate_up_swiglu_cuda(
    const at::Tensor& x,
    const at::Tensor& w_fp4,
    const at::Tensor& w_sf,
    const at::Tensor& w_global_scale,
    at::Tensor& out) {
  TORCH_CHECK(x.dim() == 2 && w_fp4.dim() == 2 && w_sf.dim() == 2 && out.dim() == 2,
              "x, w_fp4, w_sf, out must be 2D");
  const int dev_idx = x.get_device();
  const c10::cuda::CUDAGuard device_guard(x.device());
  check_cuda_contiguous(x, "x", dev_idx);
  TORCH_CHECK(x.scalar_type() == at::kBFloat16, "x must have dtype bfloat16");
  check_byte_tensor(w_fp4, "w_fp4", dev_idx);
  check_byte_tensor(w_sf, "w_sf", dev_idx);
  check_cuda_contiguous(w_global_scale, "w_global_scale", dev_idx);
  TORCH_CHECK(w_global_scale.scalar_type() == at::kFloat && w_global_scale.numel() == 1,
              "w_global_scale must be a 1-element float32 tensor");
  check_cuda_contiguous(out, "out", dev_idx);
  TORCH_CHECK(out.scalar_type() == at::kBFloat16, "out must have dtype bfloat16");

  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  const int64_t N_OUT = out.size(1);
  TORCH_CHECK(out.size(0) == M, "out rows must match x rows");
  TORCH_CHECK(M >= 1 && M <= 64, "M must be in [1, 64], got ", M);
  TORCH_CHECK(N_OUT % 64 == 0 && K % 256 == 0, "N_OUT % 64 == 0 and K % 256 == 0 required");
  TORCH_CHECK(w_fp4.size(0) == 2 * N_OUT && w_fp4.size(1) == K / 2, "w_fp4 shape mismatch");
  TORCH_CHECK(w_sf.size(0) == 2 * N_OUT && w_sf.size(1) == K / 16, "w_sf shape mismatch");

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  C10_CUDA_CHECK(w4a16::launch_w4a16_gate_up_swiglu(
      reinterpret_cast<const bf16_t*>(x.data_ptr()),
      reinterpret_cast<const uint8_t*>(w_fp4.data_ptr()),
      reinterpret_cast<const uint8_t*>(w_sf.data_ptr()),
      w_global_scale.data_ptr<float>(),
      reinterpret_cast<bf16_t*>(out.data_ptr()),
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(N_OUT),
      static_cast<uint32_t>(K),
      stream));
}

void w4a16_gemm_postnorm_res_rmsnorm_fp4_quant_cuda(
    const at::Tensor& x,
    const at::Tensor& w_fp4,
    const at::Tensor& w_sf,
    const at::Tensor& w_global_scale,
    const at::Tensor& post_attn_norm_w,
    const at::Tensor& residual,
    double post_attn_eps,
    const at::Tensor& ffn_pre_norm_w,
    double ffn_pre_eps,
    const at::Tensor& ffn_scale_inv,
    at::Tensor& partials,
    at::Tensor& residual_out,
    at::Tensor& out_fp4,
    at::Tensor& out_sf) {
  TORCH_CHECK(x.dim() == 2 && w_fp4.dim() == 2 && w_sf.dim() == 2 &&
                  residual.dim() == 2 && residual_out.dim() == 2 && out_fp4.dim() == 2,
              "x, w_fp4, w_sf, residual, residual_out, out_fp4 must be 2D");
  const int dev_idx = x.get_device();
  const c10::cuda::CUDAGuard device_guard(x.device());
  check_cuda_contiguous(x, "x", dev_idx);
  TORCH_CHECK(x.scalar_type() == at::kBFloat16, "x must have dtype bfloat16");
  check_byte_tensor(w_fp4, "w_fp4", dev_idx);
  check_byte_tensor(w_sf, "w_sf", dev_idx);
  check_cuda_contiguous(w_global_scale, "w_global_scale", dev_idx);
  TORCH_CHECK(w_global_scale.scalar_type() == at::kFloat && w_global_scale.numel() == 1,
              "w_global_scale must be a 1-element float32 tensor");
  check_cuda_contiguous(post_attn_norm_w, "post_attn_norm_w", dev_idx);
  TORCH_CHECK(post_attn_norm_w.scalar_type() == at::kBFloat16,
              "post_attn_norm_w must have dtype bfloat16");
  check_cuda_contiguous(residual, "residual", dev_idx);
  TORCH_CHECK(residual.scalar_type() == at::kBFloat16, "residual must have dtype bfloat16");
  check_cuda_contiguous(ffn_pre_norm_w, "ffn_pre_norm_w", dev_idx);
  TORCH_CHECK(ffn_pre_norm_w.scalar_type() == at::kBFloat16,
              "ffn_pre_norm_w must have dtype bfloat16");
  check_cuda_contiguous(ffn_scale_inv, "ffn_scale_inv", dev_idx);
  TORCH_CHECK(ffn_scale_inv.scalar_type() == at::kFloat && ffn_scale_inv.numel() == 1,
              "ffn_scale_inv must be a 1-element float32 tensor");
  check_cuda_contiguous(partials, "partials", dev_idx);
  TORCH_CHECK(partials.scalar_type() == at::kFloat, "partials must have dtype float32");
  check_cuda_contiguous(residual_out, "residual_out", dev_idx);
  TORCH_CHECK(residual_out.scalar_type() == at::kBFloat16, "residual_out must have dtype bfloat16");
  check_byte_tensor(out_fp4, "out_fp4", dev_idx);
  check_byte_tensor(out_sf, "out_sf", dev_idx);

  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  const int64_t N = residual_out.size(1);
  TORCH_CHECK(M >= 1 && M <= 64, "M must be in [1, 64], got ", M);
  TORCH_CHECK(N % 64 == 0 && N <= 8192 && K % 128 == 0,
              "N % 64 == 0 (<= 8192) and K % 128 == 0 required");
  TORCH_CHECK(post_attn_norm_w.dim() == 1 && post_attn_norm_w.size(0) == N,
              "post_attn_norm_w shape must be [N]");
  TORCH_CHECK(ffn_pre_norm_w.dim() == 1 && ffn_pre_norm_w.size(0) == N,
              "ffn_pre_norm_w shape must be [N]");
  TORCH_CHECK(residual.size(0) == M && residual.size(1) == N && residual_out.size(0) == M,
              "residual and residual_out shape must be [M, N]");
  TORCH_CHECK(out_fp4.size(0) == M && out_fp4.size(1) == N / 2, "out_fp4 shape must be [M, N/2]");
  TORCH_CHECK(out_sf.numel() >= 128 * (N / 16), "out_sf too small for 128x4 swizzled layout");
  TORCH_CHECK(w_fp4.size(0) == N && w_fp4.size(1) == K / 2, "w_fp4 shape mismatch");
  TORCH_CHECK(w_sf.size(0) == N && w_sf.size(1) == K / 16, "w_sf shape mismatch");
  TORCH_CHECK(partials.numel() >= M * N, "partials must hold at least M * N floats");

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  C10_CUDA_CHECK(w4a16::launch_w4a16_gemm_postnorm_res_rmsnorm_fp4_quant(
      reinterpret_cast<const bf16_t*>(x.data_ptr()),
      reinterpret_cast<const uint8_t*>(w_fp4.data_ptr()),
      reinterpret_cast<const uint8_t*>(w_sf.data_ptr()),
      w_global_scale.data_ptr<float>(),
      reinterpret_cast<const bf16_t*>(post_attn_norm_w.data_ptr()),
      reinterpret_cast<const bf16_t*>(residual.data_ptr()),
      static_cast<float>(post_attn_eps),
      reinterpret_cast<const bf16_t*>(ffn_pre_norm_w.data_ptr()),
      static_cast<float>(ffn_pre_eps),
      ffn_scale_inv.data_ptr<float>(),
      partials.data_ptr<float>(),
      partials.numel(),
      reinterpret_cast<bf16_t*>(residual_out.data_ptr()),
      reinterpret_cast<uint8_t*>(out_fp4.data_ptr()),
      reinterpret_cast<uint8_t*>(out_sf.data_ptr()),
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(N),
      static_cast<uint32_t>(K),
      dev_idx,
      stream));
}

}  // namespace
}  // namespace blackwell_nvfp4

TORCH_LIBRARY_FRAGMENT(blackwell_nvfp4, m) {
  m.def(
      "w4a16_rmsnorm_gemm(Tensor x, Tensor norm_w, float eps, Tensor(a!) norm_buf, "
      "Tensor w_fp4, Tensor w_sf, Tensor w_global_scale, Tensor(b!) partials, "
      "Tensor(c!) out) -> ()");
  m.def(
      "w4a16_gemm_rmsnorm(Tensor x, Tensor w_fp4, Tensor w_sf, Tensor w_global_scale, "
      "Tensor norm_w, float eps, Tensor(a!) partials, Tensor(b!) out) -> ()");
  m.def(
      "w4a16_gate_up_swiglu(Tensor x, Tensor w_fp4, Tensor w_sf, "
      "Tensor w_global_scale, Tensor(a!) out) -> ()");
  m.def(
      "w4a16_gemm_postnorm_res_rmsnorm_fp4_quant("
      "Tensor x, Tensor w_fp4, Tensor w_sf, Tensor w_global_scale, "
      "Tensor post_attn_norm_w, Tensor residual, float post_attn_eps, "
      "Tensor ffn_pre_norm_w, float ffn_pre_eps, Tensor ffn_scale_inv, "
      "Tensor(a!) partials, Tensor(b!) residual_out, "
      "Tensor(c!) out_fp4, Tensor(d!) out_sf) -> ()");
}

TORCH_LIBRARY_IMPL(blackwell_nvfp4, CUDA, m) {
  m.impl("w4a16_gemm", &blackwell_nvfp4::w4a16_gemm_cuda);
  m.impl("w4a16_rmsnorm_gemm", &blackwell_nvfp4::w4a16_rmsnorm_gemm_cuda);
  m.impl("w4a16_gemm_postnorm_res", &blackwell_nvfp4::w4a16_gemm_postnorm_res_cuda);
  m.impl("w4a16_gemm_rmsnorm", &blackwell_nvfp4::w4a16_gemm_rmsnorm_cuda);
  m.impl("w4a16_gate_up_swiglu", &blackwell_nvfp4::w4a16_gate_up_swiglu_cuda);
  m.impl(
      "w4a16_gemm_postnorm_res_rmsnorm_fp4_quant",
      &blackwell_nvfp4::w4a16_gemm_postnorm_res_rmsnorm_fp4_quant_cuda);
}
