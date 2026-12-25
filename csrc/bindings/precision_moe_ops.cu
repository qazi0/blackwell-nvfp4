// PyTorch CUDA bindings for SM120a v0.3 Precision & MoE Operators:
//   - Native FP8 E4M3 (2x mxf8f6f4 unit-scale, 1x128/128x128 block, OCP MXFP8)
//   - Native INT8 SmoothQuant (dp4a M=1 + s8 MMA 2 <= M <= 64)
//   - Universal MoE PDL Glue (Router + Shared + TopK + Permute + Quant, Finalize + Res + Norm)
//   - 100% Lossless Cross-Layer TMA Expert L2 Prefetch
//   - Certified Exact Two-Stage Screened lm_head (EC-Screen + CSV-Decode)
//
// Self-registers via TORCH_LIBRARY_FRAGMENT(blackwell_turbo, m) so no edits to
// register_ops.cpp are required.

#include "../kernels/sm120_fp8_swapab.cuh"
#include "../kernels/sm120_int8_swapab.cuh"
#include "../kernels/sm120_moe_glue.cuh"
#include "../kernels/sm120_screened_lmhead.cuh"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <map>
#include <mutex>
#include <optional>
#include <torch/library.h>
#include <utility>

namespace blackwell_turbo {

void init_precision_moe_carveouts() {
  fp8::init_carveouts();
  int8_w8a8::init_carveouts();
  moe_glue::init_carveouts();
  screened_lmhead::init_carveouts();
}

namespace {

inline void check_cuda_contiguous(const at::Tensor& t, const char* name, int dev_idx) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(t.get_device() == dev_idx, name, " must be on the same CUDA device");
}

inline void check_byte_tensor(const at::Tensor& t, const char* name, int dev_idx) {
  check_cuda_contiguous(t, name, dev_idx);
  TORCH_CHECK(t.element_size() == 1, name, " must be an 8-bit tensor (uint8/int8/fp8/fp4x2)");
}

inline void check_ptr_aligned_16(const at::Tensor& t, const char* name) {
  TORCH_CHECK(
      (reinterpret_cast<uintptr_t>(t.data_ptr()) & 15u) == 0u,
      name,
      " base pointer must be 16-byte aligned for vectorized uint4 loads");
}

// Per-(device, stream) 64-byte global bitmask scratch for parallel dim3(M) MoE prefetch
// prediction. During CUDA graph capture on a transient stream, falls back to a pre-warmed
// default-stream buffer if available; otherwise returns nullptr so the launcher safely
// falls back to the 2-token-tiled single-CTA kernel.
inline uint32_t* get_moe_prefetch_mask_scratch(int dev_idx, cudaStream_t stream) {
  static std::mutex mu;
  // Intentionally heap-allocated (never destroyed at process exit) so at::Tensor
  // destructors never run after PyTorch CUDACachingAllocator / CUDA teardown.
  static auto* cache = new std::map<std::pair<int, uintptr_t>, at::Tensor>();
  const std::pair<int, uintptr_t> key{dev_idx, reinterpret_cast<uintptr_t>(stream)};
  {
    std::lock_guard<std::mutex> lock(mu);
    auto it = cache->find(key);
    if (it != cache->end()) {
      return reinterpret_cast<uint32_t*>(it->second.data_ptr<int32_t>());
    }
  }
  cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &status) == cudaSuccess &&
      status != cudaStreamCaptureStatusNone) {
    const uintptr_t def_stream =
        reinterpret_cast<uintptr_t>(c10::cuda::getDefaultCUDAStream(dev_idx).stream());
    std::lock_guard<std::mutex> lock(mu);
    auto it = cache->find(std::make_pair(dev_idx, def_stream));
    if (it != cache->end()) {
      return reinterpret_cast<uint32_t*>(it->second.data_ptr<int32_t>());
    }
    auto it0 = cache->find(std::make_pair(dev_idx, uintptr_t(0)));
    if (it0 != cache->end()) {
      return reinterpret_cast<uint32_t*>(it0->second.data_ptr<int32_t>());
    }
    return nullptr;
  }
  auto opts = at::TensorOptions().dtype(at::kInt).device(at::Device(at::kCUDA, dev_idx));
  at::Tensor buf = at::empty({16}, opts);
  std::lock_guard<std::mutex> lock(mu);
  auto [it, inserted] = cache->emplace(key, std::move(buf));
  return reinterpret_cast<uint32_t*>(it->second.data_ptr<int32_t>());
}

// ============================================================================
// Group F: Native FP8 E4M3 Swap-AB + Split-K + Fused Norm / SwiGLU
// ============================================================================
void fp8_rmsnorm_quant_cuda(
    const at::Tensor& x,
    const std::optional<at::Tensor>& residual,
    const at::Tensor& norm_w,
    const std::optional<at::Tensor>& static_scale_inv,
    double eps,
    bool block128_scale,
    const std::optional<at::Tensor>& residual_out,
    at::Tensor& out_fp8,
    const std::optional<at::Tensor>& out_scale) {
  TORCH_CHECK(x.dim() == 2, "x must be 2D [M, H]");
  const int dev_idx = x.get_device();
  const c10::cuda::CUDAGuard device_guard(x.device());
  check_cuda_contiguous(x, "x", dev_idx);
  TORCH_CHECK(x.scalar_type() == at::kBFloat16, "x must be bfloat16");
  check_cuda_contiguous(norm_w, "norm_w", dev_idx);
  TORCH_CHECK(norm_w.scalar_type() == at::kBFloat16, "norm_w must be bfloat16");
  check_byte_tensor(out_fp8, "out_fp8", dev_idx);

  const int64_t M = x.size(0);
  const int64_t H = x.size(1);
  const int64_t M_pad = (M + 3) & ~int64_t(3);
  TORCH_CHECK(M >= 1, "M must be >= 1");
  TORCH_CHECK(H % 128 == 0 && H <= 8192, "H must be multiple of 128 and <= 8192, got ", H);
  TORCH_CHECK(norm_w.dim() == 1 && norm_w.size(0) == H, "norm_w shape must be [H]");
  TORCH_CHECK(out_fp8.dim() == 2 && out_fp8.size(0) == M && out_fp8.size(1) == H,
              "out_fp8 shape must be [M, H]");

  const bf16_t* res_ptr = nullptr;
  if (residual.has_value() && residual->defined()) {
    check_cuda_contiguous(*residual, "residual", dev_idx);
    TORCH_CHECK(residual->scalar_type() == at::kBFloat16, "residual must be bfloat16");
    TORCH_CHECK(residual->sizes() == x.sizes(), "residual shape must match x");
    res_ptr = reinterpret_cast<const bf16_t*>(residual->data_ptr());
  }

  bf16_t* res_out_ptr = nullptr;
  if (residual_out.has_value() && residual_out->defined()) {
    check_cuda_contiguous(*residual_out, "residual_out", dev_idx);
    TORCH_CHECK(residual_out->scalar_type() == at::kBFloat16, "residual_out must be bfloat16");
    TORCH_CHECK(residual_out->sizes() == x.sizes(), "residual_out shape must match x");
    res_out_ptr = reinterpret_cast<bf16_t*>(residual_out->data_ptr());
  }

  const float* static_inv_ptr = nullptr;
  if (static_scale_inv.has_value() && static_scale_inv->defined()) {
    check_cuda_contiguous(*static_scale_inv, "static_scale_inv", dev_idx);
    TORCH_CHECK(static_scale_inv->scalar_type() == at::kFloat && static_scale_inv->numel() == 1,
                "static_scale_inv must be a 1-element float32 tensor");
    static_inv_ptr = static_scale_inv->data_ptr<float>();
  }

  float* scale_ptr = nullptr;
  if (out_scale.has_value() && out_scale->defined()) {
    check_cuda_contiguous(*out_scale, "out_scale", dev_idx);
    TORCH_CHECK(out_scale->scalar_type() == at::kFloat, "out_scale must be float32");
    if (block128_scale) {
      TORCH_CHECK(out_scale->dim() == 2 && out_scale->size(0) == H / 128 && out_scale->size(1) == M_pad,
                  "block128 out_scale shape must be [H/128, M_pad]");
    } else {
      TORCH_CHECK(out_scale->numel() >= M, "per-token out_scale must have at least M elements");
    }
    scale_ptr = out_scale->data_ptr<float>();
  } else {
    TORCH_CHECK(!block128_scale && static_inv_ptr != nullptr,
                "out_scale is required unless !block128_scale and static_scale_inv is set");
  }

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  C10_CUDA_CHECK(fp8::launch_fp8_rmsnorm_quant(
      reinterpret_cast<const bf16_t*>(x.data_ptr()),
      res_ptr,
      reinterpret_cast<const bf16_t*>(norm_w.data_ptr()),
      static_inv_ptr,
      static_cast<float>(eps),
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(H),
      block128_scale,
      res_out_ptr,
      reinterpret_cast<uint8_t*>(out_fp8.data_ptr()),
      scale_ptr,
      stream));
}

void fp8_swapab_gemm_cuda(
    const at::Tensor& act_fp8,
    const at::Tensor& act_scale,
    const at::Tensor& w_fp8,
    const at::Tensor& w_scale,
    int64_t scale_mode,
    const std::optional<at::Tensor>& residual,
    at::Tensor& partials,
    at::Tensor& out) {
  TORCH_CHECK(act_fp8.dim() == 2 && w_fp8.dim() == 2 && out.dim() == 2,
              "act_fp8, w_fp8, out must be 2D");
  TORCH_CHECK(scale_mode >= 0 && scale_mode <= 2, "scale_mode must be 0, 1, or 2");
  const int dev_idx = act_fp8.get_device();
  const c10::cuda::CUDAGuard device_guard(act_fp8.device());
  check_byte_tensor(act_fp8, "act_fp8", dev_idx);
  check_byte_tensor(w_fp8, "w_fp8", dev_idx);
  check_cuda_contiguous(act_scale, "act_scale", dev_idx);
  check_cuda_contiguous(w_scale, "w_scale", dev_idx);
  check_cuda_contiguous(partials, "partials", dev_idx);
  TORCH_CHECK(partials.scalar_type() == at::kFloat, "partials must be float32");
  check_cuda_contiguous(out, "out", dev_idx);
  TORCH_CHECK(out.scalar_type() == at::kBFloat16, "out must be bfloat16");

  const int64_t M = out.size(0);
  const int64_t N = out.size(1);
  const int64_t K = act_fp8.size(1);
  const int64_t M_pad = (M + 3) & ~int64_t(3);
  TORCH_CHECK(M >= 1 && M <= 64 && act_fp8.size(0) == M,
              "M must be in [1, 64] and match act_fp8.size(0)");
  TORCH_CHECK(N % 64 == 0 && K % 128 == 0, "N % 64 == 0 and K % 128 == 0 required");
  TORCH_CHECK(w_fp8.size(0) == N && w_fp8.size(1) == K, "w_fp8 shape must be [N, K]");

  uint32_t w_scale_per_ch = 0u;
  if (scale_mode == 0) {
    TORCH_CHECK(act_scale.scalar_type() == at::kFloat && act_scale.numel() >= M,
                "scale_mode=0 requires float32 act_scale with >= M elements");
    TORCH_CHECK(w_scale.scalar_type() == at::kFloat &&
                    (w_scale.numel() == 1 || w_scale.numel() == N),
                "scale_mode=0 requires float32 w_scale of size 1 or N");
    w_scale_per_ch = (w_scale.numel() == N) ? 1u : 0u;
  } else if (scale_mode == 1) {
    TORCH_CHECK(act_scale.scalar_type() == at::kFloat && act_scale.dim() == 2 &&
                    act_scale.size(0) == K / 128 && act_scale.size(1) == M_pad,
                "scale_mode=1 requires float32 act_scale [K/128, M_pad]");
    TORCH_CHECK(w_scale.scalar_type() == at::kFloat && w_scale.dim() == 2 &&
                    w_scale.size(0) == (N + 127) / 128 && w_scale.size(1) == K / 128,
                "scale_mode=1 requires float32 w_scale [ceil(N/128), K/128]");
  } else {
    TORCH_CHECK(act_scale.element_size() == 1 && act_scale.dim() == 2 &&
                    act_scale.size(0) == M && act_scale.size(1) == K / 32,
                "scale_mode=2 (MXFP8) requires uint8 act_scale [M, K/32]");
    TORCH_CHECK(w_scale.element_size() == 1 && w_scale.dim() == 2 &&
                    w_scale.size(0) == N && w_scale.size(1) == K / 32,
                "scale_mode=2 (MXFP8) requires uint8 w_scale [N, K/32]");
  }

  const bf16_t* res_ptr = nullptr;
  if (residual.has_value() && residual->defined()) {
    check_cuda_contiguous(*residual, "residual", dev_idx);
    TORCH_CHECK(residual->scalar_type() == at::kBFloat16 && residual->sizes() == out.sizes(),
                "residual must be bfloat16 with shape [M, N]");
    TORCH_CHECK(partials.numel() >= M * N, "partials must hold at least M*N floats when residual is set");
    res_ptr = reinterpret_cast<const bf16_t*>(residual->data_ptr());
  }

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  C10_CUDA_CHECK(fp8::launch_fp8_swapab_gemm(
      reinterpret_cast<const uint8_t*>(act_fp8.data_ptr()),
      act_scale.data_ptr(),
      reinterpret_cast<const uint8_t*>(w_fp8.data_ptr()),
      w_scale.data_ptr(),
      w_scale_per_ch,
      static_cast<int>(scale_mode),
      res_ptr,
      partials.data_ptr<float>(),
      partials.numel(),
      reinterpret_cast<bf16_t*>(out.data_ptr()),
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(N),
      static_cast<uint32_t>(K),
      dev_idx,
      stream));
}

void fp8_fused_gate_up_swiglu_quant_cuda(
    const at::Tensor& act_fp8,
    const at::Tensor& act_scale,
    const at::Tensor& w_fp8,
    const at::Tensor& w_scale,
    const std::optional<at::Tensor>& down_in_scale_inv,
    bool block128_scale,
    at::Tensor& out_fp8,
    const std::optional<at::Tensor>& out_scale) {
  TORCH_CHECK(act_fp8.dim() == 2 && w_fp8.dim() == 2 && out_fp8.dim() == 2,
              "act_fp8, w_fp8, out_fp8 must be 2D");
  const int dev_idx = act_fp8.get_device();
  const c10::cuda::CUDAGuard device_guard(act_fp8.device());
  check_byte_tensor(act_fp8, "act_fp8", dev_idx);
  check_byte_tensor(w_fp8, "w_fp8", dev_idx);
  check_byte_tensor(out_fp8, "out_fp8", dev_idx);
  check_cuda_contiguous(act_scale, "act_scale", dev_idx);
  TORCH_CHECK(act_scale.scalar_type() == at::kFloat, "act_scale must be float32");
  check_cuda_contiguous(w_scale, "w_scale", dev_idx);
  TORCH_CHECK(w_scale.scalar_type() == at::kFloat, "w_scale must be float32");

  const int64_t M = act_fp8.size(0);
  const int64_t K = act_fp8.size(1);
  const int64_t N_OUT = out_fp8.size(1);
  const int64_t M_pad = (M + 3) & ~int64_t(3);
  TORCH_CHECK(M >= 1 && M <= 64 && out_fp8.size(0) == M, "M must be in [1, 64]");
  TORCH_CHECK(N_OUT % 128 == 0 && K % 128 == 0, "N_OUT % 128 == 0 and K % 128 == 0 required");
  TORCH_CHECK(w_fp8.size(0) == 2 * N_OUT && w_fp8.size(1) == K, "w_fp8 shape must be [2*N_OUT, K]");

  uint32_t w_scale_per_ch = 0u;
  if (block128_scale) {
    TORCH_CHECK(act_scale.dim() == 2 && act_scale.size(0) == K / 128 && act_scale.size(1) == M_pad,
                "block128 act_scale shape must be [K/128, M_pad]");
    TORCH_CHECK(w_scale.dim() == 2 && w_scale.size(0) == (2 * N_OUT) / 128 && w_scale.size(1) == K / 128,
                "block128 w_scale shape must be [2*N_OUT/128, K/128]");
  } else {
    TORCH_CHECK(act_scale.numel() >= M, "per-token act_scale must have >= M elements");
    TORCH_CHECK(w_scale.numel() == 1 || w_scale.numel() == 2 * N_OUT,
                "w_scale must have 1 or 2*N_OUT elements");
    w_scale_per_ch = (w_scale.numel() == 2 * N_OUT) ? 1u : 0u;
  }

  const float* down_inv_ptr = nullptr;
  if (down_in_scale_inv.has_value() && down_in_scale_inv->defined()) {
    check_cuda_contiguous(*down_in_scale_inv, "down_in_scale_inv", dev_idx);
    TORCH_CHECK(down_in_scale_inv->scalar_type() == at::kFloat && down_in_scale_inv->numel() == 1,
                "down_in_scale_inv must be a 1-element float32 tensor");
    down_inv_ptr = down_in_scale_inv->data_ptr<float>();
  }

  float* out_scale_ptr = nullptr;
  if (out_scale.has_value() && out_scale->defined()) {
    check_cuda_contiguous(*out_scale, "out_scale", dev_idx);
    TORCH_CHECK(out_scale->scalar_type() == at::kFloat, "out_scale must be float32");
    if (block128_scale) {
      TORCH_CHECK(out_scale->dim() == 2 && out_scale->size(0) == N_OUT / 128 && out_scale->size(1) == M_pad,
                  "block128 out_scale shape must be [N_OUT/128, M_pad]");
    } else {
      TORCH_CHECK(out_scale->numel() >= M,
                  "static-scale (!block128_scale) out_scale must have >= M elements (or pass None)");
    }
    out_scale_ptr = out_scale->data_ptr<float>();
  } else {
    TORCH_CHECK(!block128_scale, "out_scale is required when block128_scale=True");
  }

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  C10_CUDA_CHECK(fp8::launch_fp8_fused_gate_up_swiglu_quant(
      reinterpret_cast<const uint8_t*>(act_fp8.data_ptr()),
      act_scale.data_ptr<float>(),
      reinterpret_cast<const uint8_t*>(w_fp8.data_ptr()),
      w_scale.data_ptr<float>(),
      w_scale_per_ch,
      down_inv_ptr,
      block128_scale,
      reinterpret_cast<uint8_t*>(out_fp8.data_ptr()),
      out_scale_ptr,
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(N_OUT),
      static_cast<uint32_t>(K),
      stream));
}

// ============================================================================
// Group G: Native INT8 SmoothQuant (dp4a M=1 + s8 MMA 2 <= M <= 64)
// ============================================================================
void int8_rmsnorm_smooth_quant_cuda(
    const at::Tensor& x,
    const std::optional<at::Tensor>& residual,
    const at::Tensor& norm_w,
    const std::optional<at::Tensor>& smooth_scale,
    double eps,
    const std::optional<at::Tensor>& residual_out,
    at::Tensor& out_i8,
    at::Tensor& out_scale) {
  TORCH_CHECK(x.dim() == 2, "x must be 2D [M, H]");
  const int dev_idx = x.get_device();
  const c10::cuda::CUDAGuard device_guard(x.device());
  check_cuda_contiguous(x, "x", dev_idx);
  TORCH_CHECK(x.scalar_type() == at::kBFloat16, "x must be bfloat16");
  check_cuda_contiguous(norm_w, "norm_w", dev_idx);
  TORCH_CHECK(norm_w.scalar_type() == at::kBFloat16, "norm_w must be bfloat16");
  check_cuda_contiguous(out_i8, "out_i8", dev_idx);
  TORCH_CHECK(out_i8.scalar_type() == at::kChar, "out_i8 must be int8");
  check_cuda_contiguous(out_scale, "out_scale", dev_idx);
  TORCH_CHECK(out_scale.scalar_type() == at::kFloat, "out_scale must be float32");

  const int64_t M = x.size(0);
  const int64_t H = x.size(1);
  TORCH_CHECK(M >= 1, "M must be >= 1");
  TORCH_CHECK(H % 16 == 0 && H <= 8192, "H must be multiple of 16 and <= 8192");
  TORCH_CHECK(norm_w.dim() == 1 && norm_w.size(0) == H, "norm_w shape must be [H]");
  TORCH_CHECK(out_i8.sizes() == x.sizes(), "out_i8 shape must match x");
  TORCH_CHECK(out_scale.numel() >= M, "out_scale must have >= M elements");

  const bf16_t* res_ptr = nullptr;
  if (residual.has_value() && residual->defined()) {
    check_cuda_contiguous(*residual, "residual", dev_idx);
    TORCH_CHECK(residual->scalar_type() == at::kBFloat16 && residual->sizes() == x.sizes(),
                "residual must be bfloat16 matching x");
    res_ptr = reinterpret_cast<const bf16_t*>(residual->data_ptr());
  }

  bf16_t* res_out_ptr = nullptr;
  if (residual_out.has_value() && residual_out->defined()) {
    check_cuda_contiguous(*residual_out, "residual_out", dev_idx);
    TORCH_CHECK(residual_out->scalar_type() == at::kBFloat16 && residual_out->sizes() == x.sizes(),
                "residual_out must be bfloat16 matching x");
    res_out_ptr = reinterpret_cast<bf16_t*>(residual_out->data_ptr());
  }

  const float* smooth_ptr = nullptr;
  if (smooth_scale.has_value() && smooth_scale->defined()) {
    check_cuda_contiguous(*smooth_scale, "smooth_scale", dev_idx);
    TORCH_CHECK(smooth_scale->scalar_type() == at::kFloat && smooth_scale->numel() == H,
                "smooth_scale must be float32 [H]");
    smooth_ptr = smooth_scale->data_ptr<float>();
  }

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  C10_CUDA_CHECK(int8_w8a8::launch_int8_rmsnorm_smooth_quant(
      reinterpret_cast<const bf16_t*>(x.data_ptr()),
      res_ptr,
      reinterpret_cast<const bf16_t*>(norm_w.data_ptr()),
      smooth_ptr,
      static_cast<float>(eps),
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(H),
      res_out_ptr,
      out_i8.data_ptr<int8_t>(),
      out_scale.data_ptr<float>(),
      stream));
}

void int8_swapab_gemm_cuda(
    const at::Tensor& act_i8,
    const at::Tensor& act_scale,
    const at::Tensor& w_i8,
    const at::Tensor& w_scale,
    const std::optional<at::Tensor>& residual,
    at::Tensor& partials,
    at::Tensor& out) {
  TORCH_CHECK(act_i8.dim() == 2 && w_i8.dim() == 2 && out.dim() == 2,
              "act_i8, w_i8, out must be 2D");
  const int dev_idx = act_i8.get_device();
  const c10::cuda::CUDAGuard device_guard(act_i8.device());
  check_cuda_contiguous(act_i8, "act_i8", dev_idx);
  TORCH_CHECK(act_i8.scalar_type() == at::kChar, "act_i8 must be int8");
  check_cuda_contiguous(w_i8, "w_i8", dev_idx);
  TORCH_CHECK(w_i8.scalar_type() == at::kChar, "w_i8 must be int8");
  check_cuda_contiguous(act_scale, "act_scale", dev_idx);
  TORCH_CHECK(act_scale.scalar_type() == at::kFloat, "act_scale must be float32");
  check_cuda_contiguous(w_scale, "w_scale", dev_idx);
  TORCH_CHECK(w_scale.scalar_type() == at::kFloat, "w_scale must be float32");
  check_cuda_contiguous(partials, "partials", dev_idx);
  TORCH_CHECK(partials.scalar_type() == at::kFloat, "partials must be float32");
  check_cuda_contiguous(out, "out", dev_idx);
  TORCH_CHECK(out.scalar_type() == at::kBFloat16, "out must be bfloat16");

  const int64_t M = out.size(0);
  const int64_t N = out.size(1);
  const int64_t K = act_i8.size(1);
  TORCH_CHECK(M >= 1 && M <= 64 && act_i8.size(0) == M, "M must be in [1, 64]");
  TORCH_CHECK(N % 64 == 0 && K % 128 == 0, "N % 64 == 0 and K % 128 == 0 required");
  TORCH_CHECK(w_i8.size(0) == N && w_i8.size(1) == K, "w_i8 shape must be [N, K]");
  TORCH_CHECK(act_scale.numel() >= M, "act_scale must have >= M elements");
  TORCH_CHECK(w_scale.numel() == N, "w_scale must have N elements");

  const bf16_t* res_ptr = nullptr;
  if (residual.has_value() && residual->defined()) {
    check_cuda_contiguous(*residual, "residual", dev_idx);
    TORCH_CHECK(residual->scalar_type() == at::kBFloat16 && residual->sizes() == out.sizes(),
                "residual must be bfloat16 matching out");
    if (M > 1) {
      TORCH_CHECK(partials.numel() >= M * N, "partials must hold >= M*N floats for M > 1 residual");
    }
    res_ptr = reinterpret_cast<const bf16_t*>(residual->data_ptr());
  }

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  C10_CUDA_CHECK(int8_w8a8::launch_int8_swapab_gemm(
      act_i8.data_ptr<int8_t>(),
      act_scale.data_ptr<float>(),
      w_i8.data_ptr<int8_t>(),
      w_scale.data_ptr<float>(),
      res_ptr,
      partials.data_ptr<float>(),
      partials.numel(),
      reinterpret_cast<bf16_t*>(out.data_ptr()),
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(N),
      static_cast<uint32_t>(K),
      dev_idx,
      stream));
}

void int8_fused_gate_up_swiglu_cuda(
    const at::Tensor& act_i8,
    const at::Tensor& act_scale,
    const at::Tensor& w_i8,
    const at::Tensor& w_scale,
    const std::optional<at::Tensor>& down_in_scale_inv,
    bool emit_int8,
    at::Tensor& out) {
  TORCH_CHECK(act_i8.dim() == 2 && w_i8.dim() == 2 && out.dim() == 2,
              "act_i8, w_i8, out must be 2D");
  const int dev_idx = act_i8.get_device();
  const c10::cuda::CUDAGuard device_guard(act_i8.device());
  check_cuda_contiguous(act_i8, "act_i8", dev_idx);
  TORCH_CHECK(act_i8.scalar_type() == at::kChar, "act_i8 must be int8");
  check_cuda_contiguous(w_i8, "w_i8", dev_idx);
  TORCH_CHECK(w_i8.scalar_type() == at::kChar, "w_i8 must be int8");
  check_cuda_contiguous(act_scale, "act_scale", dev_idx);
  TORCH_CHECK(act_scale.scalar_type() == at::kFloat, "act_scale must be float32");
  check_cuda_contiguous(w_scale, "w_scale", dev_idx);
  TORCH_CHECK(w_scale.scalar_type() == at::kFloat, "w_scale must be float32");
  check_cuda_contiguous(out, "out", dev_idx);
  TORCH_CHECK(out.scalar_type() == (emit_int8 ? at::kChar : at::kBFloat16),
              "out dtype must be int8 when emit_int8=True else bfloat16");

  const int64_t M = act_i8.size(0);
  const int64_t K = act_i8.size(1);
  const int64_t N_OUT = out.size(1);
  TORCH_CHECK(M >= 1 && M <= 64 && out.size(0) == M, "M must be in [1, 64]");
  TORCH_CHECK(N_OUT % 32 == 0 && K % 128 == 0, "N_OUT % 32 == 0 and K % 128 == 0 required");
  TORCH_CHECK(w_i8.size(0) == 2 * N_OUT && w_i8.size(1) == K, "w_i8 shape must be [2*N_OUT, K]");
  TORCH_CHECK(act_scale.numel() >= M && w_scale.numel() == 2 * N_OUT, "scale shape mismatch");

  const float* down_inv_ptr = nullptr;
  if (down_in_scale_inv.has_value() && down_in_scale_inv->defined()) {
    check_cuda_contiguous(*down_in_scale_inv, "down_in_scale_inv", dev_idx);
    TORCH_CHECK(down_in_scale_inv->scalar_type() == at::kFloat && down_in_scale_inv->numel() == 1,
                "down_in_scale_inv must be 1-element float32");
    down_inv_ptr = down_in_scale_inv->data_ptr<float>();
  }

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  C10_CUDA_CHECK(int8_w8a8::launch_int8_fused_gate_up_swiglu(
      act_i8.data_ptr<int8_t>(),
      act_scale.data_ptr<float>(),
      w_i8.data_ptr<int8_t>(),
      w_scale.data_ptr<float>(),
      down_inv_ptr,
      emit_int8,
      out.data_ptr(),
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(N_OUT),
      static_cast<uint32_t>(K),
      stream));
}

void int8_per_token_quant_cuda(
    const at::Tensor& x,
    at::Tensor& out_i8,
    at::Tensor& out_scale) {
  TORCH_CHECK(x.dim() == 2, "x must be 2D [M, K]");
  const int dev_idx = x.get_device();
  const c10::cuda::CUDAGuard device_guard(x.device());
  check_cuda_contiguous(x, "x", dev_idx);
  TORCH_CHECK(x.scalar_type() == at::kBFloat16, "x must be bfloat16");
  check_cuda_contiguous(out_i8, "out_i8", dev_idx);
  TORCH_CHECK(out_i8.scalar_type() == at::kChar && out_i8.sizes() == x.sizes(),
              "out_i8 must be int8 matching x");
  check_cuda_contiguous(out_scale, "out_scale", dev_idx);
  TORCH_CHECK(out_scale.scalar_type() == at::kFloat && out_scale.numel() >= x.size(0),
              "out_scale must be float32 with >= M elements");
  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  TORCH_CHECK(M >= 1 && K >= 8 && (K % 8 == 0), "M >= 1 and K % 8 == 0 required");

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  C10_CUDA_CHECK(int8_w8a8::launch_int8_per_token_quant(
      reinterpret_cast<const bf16_t*>(x.data_ptr()),
      out_i8.data_ptr<int8_t>(),
      out_scale.data_ptr<float>(),
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(K),
      stream));
}

// ============================================================================
// Group H: Universal SM120a MoE PDL Glue + Cross-Layer TMA Expert L2 Prefetch
// ============================================================================
void moe_router_topk_shared_permute_quant_cuda(
    const at::Tensor& hidden_states,
    const at::Tensor& router_w,
    const std::optional<at::Tensor>& router_bias,
    const std::optional<at::Tensor>& correction_bias,
    const std::optional<at::Tensor>& shared_gate_w,
    double shared_gate_scale,
    double routed_scaling_factor,
    const std::optional<at::Tensor>& nvfp4_global_scale,
    int64_t scoring_mode,
    bool renormalize,
    int64_t quant_mode,
    int64_t top_k,
    int64_t num_shared_append,
    at::Tensor& topk_ids,
    at::Tensor& topk_weights,
    const std::optional<at::Tensor>& shared_gate_out,
    at::Tensor& expert_counts,
    at::Tensor& expert_offsets,
    at::Tensor& sorted_token_ids,
    at::Tensor& sorted_weights,
    at::Tensor& inv_perm,
    const std::optional<at::Tensor>& out_quant_bytes,
    const std::optional<at::Tensor>& out_quant_scales) {
  TORCH_CHECK(hidden_states.dim() == 2 && router_w.dim() == 2,
              "hidden_states [M, H] and router_w [E, H] must be 2D");
  const int dev_idx = hidden_states.get_device();
  const c10::cuda::CUDAGuard device_guard(hidden_states.device());
  check_cuda_contiguous(hidden_states, "hidden_states", dev_idx);
  check_cuda_contiguous(router_w, "router_w", dev_idx);
  TORCH_CHECK(hidden_states.scalar_type() == at::kBFloat16 && router_w.scalar_type() == at::kBFloat16,
              "hidden_states and router_w must be bfloat16");

  const int64_t M = hidden_states.size(0);
  const int64_t H = hidden_states.size(1);
  const int64_t E = router_w.size(0);
  const int64_t K_eff = top_k + num_shared_append;
  const int64_t E_total = E + num_shared_append;
  const int64_t M_pad = (M + 3) & ~int64_t(3);
  TORCH_CHECK(M >= 1, "M must be >= 1");
  TORCH_CHECK(H % 16 == 0 && H <= static_cast<int64_t>(moe_glue::kMaxHidden),
              "H must be multiple of 16 and <= 8192");
  TORCH_CHECK(router_w.size(1) == H, "router_w.size(1) must match H");
  TORCH_CHECK(E >= 1 && E <= static_cast<int64_t>(moe_glue::kMaxExperts),
              "E must be in [1, 512]");
  TORCH_CHECK(top_k >= 1 && top_k <= static_cast<int64_t>(moe_glue::kMaxTopK) && top_k <= E,
              "top_k must be in [1, min(16, E)]");
  TORCH_CHECK(num_shared_append >= 0 && E_total <= static_cast<int64_t>(moe_glue::kMaxTotalExperts),
              "E + num_shared_append must be <= 544");
  TORCH_CHECK(scoring_mode == 0 || scoring_mode == 1, "scoring_mode must be 0 (softmax) or 1 (sigmoid)");
  TORCH_CHECK(quant_mode >= 0 && quant_mode <= 3, "quant_mode must be 0..3");
  if (quant_mode == 1) {
    TORCH_CHECK(H % 128 == 0, "quant_mode=1 (fp8_1x128) requires H % 128 == 0");
  }

  check_cuda_contiguous(topk_ids, "topk_ids", dev_idx);
  check_cuda_contiguous(topk_weights, "topk_weights", dev_idx);
  check_cuda_contiguous(expert_counts, "expert_counts", dev_idx);
  check_cuda_contiguous(expert_offsets, "expert_offsets", dev_idx);
  check_cuda_contiguous(sorted_token_ids, "sorted_token_ids", dev_idx);
  check_cuda_contiguous(sorted_weights, "sorted_weights", dev_idx);
  check_cuda_contiguous(inv_perm, "inv_perm", dev_idx);
  TORCH_CHECK(topk_ids.scalar_type() == at::kInt && topk_ids.numel() == M * K_eff,
              "topk_ids must be int32 [M, K_eff]");
  TORCH_CHECK(topk_weights.scalar_type() == at::kFloat && topk_weights.numel() == M * K_eff,
              "topk_weights must be float32 [M, K_eff]");
  TORCH_CHECK(expert_counts.scalar_type() == at::kInt && expert_counts.numel() >= E_total,
              "expert_counts must be int32 [E_total]");
  TORCH_CHECK(expert_offsets.scalar_type() == at::kInt && expert_offsets.numel() >= E_total + 1,
              "expert_offsets must be int32 [E_total + 1]");
  TORCH_CHECK(sorted_token_ids.scalar_type() == at::kInt && sorted_token_ids.numel() >= M * K_eff,
              "sorted_token_ids must be int32 [M * K_eff]");
  TORCH_CHECK(sorted_weights.scalar_type() == at::kFloat && sorted_weights.numel() >= M * K_eff,
              "sorted_weights must be float32 [M * K_eff]");
  TORCH_CHECK(inv_perm.scalar_type() == at::kInt && inv_perm.numel() == M * K_eff,
              "inv_perm must be int32 [M, K_eff]");

  const float* rbias_ptr = nullptr;
  if (router_bias.has_value() && router_bias->defined()) {
    check_cuda_contiguous(*router_bias, "router_bias", dev_idx);
    TORCH_CHECK(router_bias->scalar_type() == at::kFloat && router_bias->numel() == E,
                "router_bias must be float32 [E]");
    rbias_ptr = router_bias->data_ptr<float>();
  }

  const float* cbias_ptr = nullptr;
  if (correction_bias.has_value() && correction_bias->defined()) {
    check_cuda_contiguous(*correction_bias, "correction_bias", dev_idx);
    TORCH_CHECK(correction_bias->scalar_type() == at::kFloat && correction_bias->numel() == E,
                "correction_bias must be float32 [E]");
    cbias_ptr = correction_bias->data_ptr<float>();
  }

  const bf16_t* sgw_ptr = nullptr;
  if (shared_gate_w.has_value() && shared_gate_w->defined()) {
    check_cuda_contiguous(*shared_gate_w, "shared_gate_w", dev_idx);
    TORCH_CHECK(shared_gate_w->scalar_type() == at::kBFloat16 && shared_gate_w->numel() == H,
                "shared_gate_w must be bfloat16 [H]");
    sgw_ptr = reinterpret_cast<const bf16_t*>(shared_gate_w->data_ptr());
  }

  float* sg_out_ptr = nullptr;
  if (shared_gate_out.has_value() && shared_gate_out->defined()) {
    check_cuda_contiguous(*shared_gate_out, "shared_gate_out", dev_idx);
    TORCH_CHECK(shared_gate_out->scalar_type() == at::kFloat && shared_gate_out->numel() >= M,
                "shared_gate_out must be float32 [M]");
    sg_out_ptr = shared_gate_out->data_ptr<float>();
  }

  const float* nvfp4_gs_ptr = nullptr;
  if (nvfp4_global_scale.has_value() && nvfp4_global_scale->defined()) {
    check_cuda_contiguous(*nvfp4_global_scale, "nvfp4_global_scale", dev_idx);
    TORCH_CHECK(nvfp4_global_scale->scalar_type() == at::kFloat && nvfp4_global_scale->numel() == 1,
                "nvfp4_global_scale must be 1-element float32");
    nvfp4_gs_ptr = nvfp4_global_scale->data_ptr<float>();
  }

  uint8_t* q_bytes_ptr = nullptr;
  void* q_scales_ptr = nullptr;
  if (quant_mode != 0) {
    TORCH_CHECK(out_quant_bytes.has_value() && out_quant_bytes->defined() &&
                    out_quant_scales.has_value() && out_quant_scales->defined(),
                "out_quant_bytes and out_quant_scales are required when quant_mode != 0");
    check_byte_tensor(*out_quant_bytes, "out_quant_bytes", dev_idx);
    check_cuda_contiguous(*out_quant_scales, "out_quant_scales", dev_idx);
    if (quant_mode == 1) {
      TORCH_CHECK(out_quant_bytes->numel() == M * H, "fp8_1x128 out_quant_bytes size mismatch");
      TORCH_CHECK(out_quant_scales->scalar_type() == at::kFloat &&
                      out_quant_scales->numel() == (H / 128) * M_pad,
                  "fp8_1x128 out_quant_scales must be float32 [H/128, M_pad]");
    } else if (quant_mode == 2) {
      const int64_t K_sf_pad = ((H / 16) + 3) & ~int64_t(3);
      const int64_t M_sf_pad = ((M + 127) / 128) * 128;
      TORCH_CHECK(out_quant_bytes->numel() == M * (H / 2), "nvfp4 out_quant_bytes size mismatch");
      TORCH_CHECK(out_quant_scales->element_size() == 1 &&
                      out_quant_scales->numel() >= M_sf_pad * K_sf_pad,
                  "nvfp4 out_quant_scales must be 128x4 swizzled uint8");
    } else if (quant_mode == 3) {
      TORCH_CHECK(out_quant_bytes->numel() == M * H, "fp8_per_token out_quant_bytes size mismatch");
      TORCH_CHECK(out_quant_scales->scalar_type() == at::kFloat && out_quant_scales->numel() >= M,
                  "fp8_per_token out_quant_scales must be float32 [M]");
    }
    q_bytes_ptr = reinterpret_cast<uint8_t*>(out_quant_bytes->data_ptr());
    q_scales_ptr = out_quant_scales->data_ptr();
  }

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  C10_CUDA_CHECK(moe_glue::launch_moe_router_topk_shared_permute_quant(
      reinterpret_cast<const bf16_t*>(hidden_states.data_ptr()),
      reinterpret_cast<const bf16_t*>(router_w.data_ptr()),
      rbias_ptr,
      cbias_ptr,
      sgw_ptr,
      static_cast<float>(shared_gate_scale),
      static_cast<float>(routed_scaling_factor),
      nvfp4_gs_ptr,
      static_cast<int>(scoring_mode),
      renormalize,
      static_cast<int>(quant_mode),
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(H),
      static_cast<uint32_t>(E),
      static_cast<uint32_t>(top_k),
      static_cast<uint32_t>(num_shared_append),
      topk_ids.data_ptr<int32_t>(),
      topk_weights.data_ptr<float>(),
      sg_out_ptr,
      expert_counts.data_ptr<int32_t>(),
      expert_offsets.data_ptr<int32_t>(),
      sorted_token_ids.data_ptr<int32_t>(),
      sorted_weights.data_ptr<float>(),
      inv_perm.data_ptr<int32_t>(),
      q_bytes_ptr,
      q_scales_ptr,
      stream));
}

void moe_finalize_shared_res_norm_cuda(
    const at::Tensor& routed_out,
    const std::optional<at::Tensor>& inv_perm,
    const std::optional<at::Tensor>& topk_weights,
    const std::optional<at::Tensor>& shared_out,
    const std::optional<at::Tensor>& shared_gate,
    const std::optional<at::Tensor>& residual,
    const std::optional<at::Tensor>& norm_w,
    double eps,
    int64_t k_eff,
    const std::optional<at::Tensor>& residual_out,
    at::Tensor& out) {
  TORCH_CHECK(out.dim() == 2, "out must be 2D [M, H]");
  const int dev_idx = out.get_device();
  const c10::cuda::CUDAGuard device_guard(out.device());
  check_cuda_contiguous(routed_out, "routed_out", dev_idx);
  check_cuda_contiguous(out, "out", dev_idx);
  TORCH_CHECK(routed_out.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16,
              "routed_out and out must be bfloat16");

  const int64_t M = out.size(0);
  const int64_t H = out.size(1);
  TORCH_CHECK(M >= 1 && H % 8 == 0 && H <= static_cast<int64_t>(moe_glue::kMaxHidden),
              "H must be multiple of 8 and <= 8192");
  TORCH_CHECK(k_eff >= 1 && k_eff <= 32, "k_eff must be in [1, 32]");
  TORCH_CHECK(routed_out.numel() == M * k_eff * H, "routed_out must have M * k_eff * H elements");

  const int32_t* perm_ptr = nullptr;
  if (inv_perm.has_value() && inv_perm->defined()) {
    check_cuda_contiguous(*inv_perm, "inv_perm", dev_idx);
    TORCH_CHECK(inv_perm->scalar_type() == at::kInt && inv_perm->numel() == M * k_eff,
                "inv_perm must be int32 [M, k_eff]");
    perm_ptr = inv_perm->data_ptr<int32_t>();
  }

  const float* w_ptr = nullptr;
  if (topk_weights.has_value() && topk_weights->defined()) {
    check_cuda_contiguous(*topk_weights, "topk_weights", dev_idx);
    TORCH_CHECK(topk_weights->scalar_type() == at::kFloat && topk_weights->numel() == M * k_eff,
                "topk_weights must be float32 [M, k_eff]");
    w_ptr = topk_weights->data_ptr<float>();
  }

  const bf16_t* sh_ptr = nullptr;
  if (shared_out.has_value() && shared_out->defined()) {
    check_cuda_contiguous(*shared_out, "shared_out", dev_idx);
    TORCH_CHECK(shared_out->scalar_type() == at::kBFloat16 && shared_out->sizes() == out.sizes(),
                "shared_out must be bfloat16 [M, H]");
    sh_ptr = reinterpret_cast<const bf16_t*>(shared_out->data_ptr());
  }

  const float* sg_ptr = nullptr;
  if (shared_gate.has_value() && shared_gate->defined()) {
    check_cuda_contiguous(*shared_gate, "shared_gate", dev_idx);
    TORCH_CHECK(shared_gate->scalar_type() == at::kFloat && shared_gate->numel() >= M,
                "shared_gate must be float32 [M]");
    sg_ptr = shared_gate->data_ptr<float>();
  }

  const bf16_t* res_ptr = nullptr;
  if (residual.has_value() && residual->defined()) {
    check_cuda_contiguous(*residual, "residual", dev_idx);
    TORCH_CHECK(residual->scalar_type() == at::kBFloat16 && residual->sizes() == out.sizes(),
                "residual must be bfloat16 [M, H]");
    res_ptr = reinterpret_cast<const bf16_t*>(residual->data_ptr());
  }

  const bf16_t* nw_ptr = nullptr;
  if (norm_w.has_value() && norm_w->defined()) {
    check_cuda_contiguous(*norm_w, "norm_w", dev_idx);
    TORCH_CHECK(norm_w->scalar_type() == at::kBFloat16 && norm_w->numel() == H,
                "norm_w must be bfloat16 [H]");
    nw_ptr = reinterpret_cast<const bf16_t*>(norm_w->data_ptr());
  }

  bf16_t* res_out_ptr = nullptr;
  if (residual_out.has_value() && residual_out->defined()) {
    check_cuda_contiguous(*residual_out, "residual_out", dev_idx);
    TORCH_CHECK(residual_out->scalar_type() == at::kBFloat16 && residual_out->sizes() == out.sizes(),
                "residual_out must be bfloat16 [M, H]");
    res_out_ptr = reinterpret_cast<bf16_t*>(residual_out->data_ptr());
  }

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  C10_CUDA_CHECK(moe_glue::launch_moe_finalize_shared_res_norm(
      reinterpret_cast<const bf16_t*>(routed_out.data_ptr()),
      perm_ptr,
      w_ptr,
      sh_ptr,
      sg_ptr,
      res_ptr,
      nw_ptr,
      static_cast<float>(eps),
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(H),
      static_cast<uint32_t>(k_eff),
      res_out_ptr,
      reinterpret_cast<bf16_t*>(out.data_ptr()),
      stream));
}

void moe_prefetch_experts_l2_cuda(
    const std::optional<at::Tensor>& hidden_states,
    const std::optional<at::Tensor>& next_router_w,
    const std::optional<at::Tensor>& next_router_bias,
    const at::Tensor& expert_weights_base,
    at::Tensor& expert_ids_buf,
    const std::optional<at::Tensor>& num_unique_scratch,
    int64_t num_experts,
    int64_t prefetch_k,
    int64_t max_unique_experts,
    int64_t expert_stride_bytes,
    int64_t prefetch_bytes_per_expert,
    int64_t max_total_bytes) {
  const int dev_idx = expert_weights_base.get_device();
  const c10::cuda::CUDAGuard device_guard(expert_weights_base.device());
  TORCH_CHECK(expert_weights_base.is_cuda() && expert_weights_base.is_contiguous(),
              "expert_weights_base must be a contiguous CUDA tensor");
  check_cuda_contiguous(expert_ids_buf, "expert_ids_buf", dev_idx);
  TORCH_CHECK(expert_ids_buf.scalar_type() == at::kInt &&
                  expert_ids_buf.numel() >= max_unique_experts,
              "expert_ids_buf must be int32 with >= max_unique_experts elements");
  TORCH_CHECK(num_experts >= 1 && num_experts <= static_cast<int64_t>(moe_glue::kMaxExperts),
              "num_experts must be in [1, 512]");
  TORCH_CHECK(max_unique_experts >= 1, "max_unique_experts must be >= 1");
  TORCH_CHECK(expert_stride_bytes > 0 && prefetch_bytes_per_expert > 0 && max_total_bytes > 0,
              "byte sizes must be positive");
  const uint64_t total_base_bytes =
      static_cast<uint64_t>(expert_weights_base.numel()) *
      static_cast<uint64_t>(expert_weights_base.element_size());
  const uint64_t stride_u64 = static_cast<uint64_t>(expert_stride_bytes);
  const uint64_t prefetch_u64 = static_cast<uint64_t>(prefetch_bytes_per_expert);
  TORCH_CHECK(
      prefetch_u64 <= total_base_bytes &&
          static_cast<uint64_t>(num_experts - 1) <= (total_base_bytes - prefetch_u64) / stride_u64,
      "TMA prefetch range exceeds expert_weights_base size (", total_base_bytes,
      " B): num_experts=", num_experts, ", expert_stride_bytes=", expert_stride_bytes,
      ", prefetch_bytes_per_expert=", prefetch_bytes_per_expert);

  const bf16_t* h_ptr = nullptr;
  const bf16_t* rw_ptr = nullptr;
  const float* rb_ptr = nullptr;
  int32_t* nu_ptr = nullptr;
  uint32_t M = 0u, H = 0u;

  if (hidden_states.has_value() && hidden_states->defined()) {
    TORCH_CHECK(next_router_w.has_value() && next_router_w->defined() &&
                    num_unique_scratch.has_value() && num_unique_scratch->defined(),
                "predicted prefetch mode requires next_router_w and num_unique_scratch");
    check_cuda_contiguous(*hidden_states, "hidden_states", dev_idx);
    check_cuda_contiguous(*next_router_w, "next_router_w", dev_idx);
    check_cuda_contiguous(*num_unique_scratch, "num_unique_scratch", dev_idx);
    TORCH_CHECK(hidden_states->dim() == 2 && next_router_w->dim() == 2,
                "hidden_states [M, H] and next_router_w [E, H] must be 2D");
    TORCH_CHECK(hidden_states->scalar_type() == at::kBFloat16 &&
                    next_router_w->scalar_type() == at::kBFloat16,
                "hidden_states and next_router_w must be bfloat16");
    TORCH_CHECK(num_unique_scratch->scalar_type() == at::kInt && num_unique_scratch->numel() >= 1,
                "num_unique_scratch must be int32 [1]");
    M = static_cast<uint32_t>(hidden_states->size(0));
    H = static_cast<uint32_t>(hidden_states->size(1));
    TORCH_CHECK(M >= 1 && M <= 64, "predicted prefetch supports 1 <= M <= 64");
    TORCH_CHECK(H % 8 == 0 && H <= moe_glue::kMaxHidden && next_router_w->size(1) == H,
                "H must be multiple of 8, <= 8192, and match next_router_w");
    TORCH_CHECK(next_router_w->size(0) == num_experts, "next_router_w.size(0) must match num_experts");
    TORCH_CHECK(prefetch_k >= 1 && prefetch_k <= num_experts, "prefetch_k out of range");
    h_ptr = reinterpret_cast<const bf16_t*>(hidden_states->data_ptr());
    rw_ptr = reinterpret_cast<const bf16_t*>(next_router_w->data_ptr());
    nu_ptr = num_unique_scratch->data_ptr<int32_t>();
    if (next_router_bias.has_value() && next_router_bias->defined()) {
      check_cuda_contiguous(*next_router_bias, "next_router_bias", dev_idx);
      TORCH_CHECK(next_router_bias->scalar_type() == at::kFloat && next_router_bias->numel() == num_experts,
                  "next_router_bias must be float32 [num_experts]");
      rb_ptr = next_router_bias->data_ptr<float>();
    }
  }

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  uint32_t* mask_scratch =
      (h_ptr != nullptr && rw_ptr != nullptr) ? get_moe_prefetch_mask_scratch(dev_idx, stream) : nullptr;
  C10_CUDA_CHECK(moe_glue::launch_moe_prefetch_experts_l2(
      h_ptr,
      rw_ptr,
      rb_ptr,
      reinterpret_cast<const uint8_t*>(expert_weights_base.data_ptr()),
      expert_ids_buf.data_ptr<int32_t>(),
      nu_ptr,
      M,
      H,
      static_cast<uint32_t>(num_experts),
      static_cast<uint32_t>(prefetch_k),
      static_cast<uint32_t>(max_unique_experts),
      static_cast<uint64_t>(expert_stride_bytes),
      static_cast<uint64_t>(prefetch_bytes_per_expert),
      static_cast<uint64_t>(max_total_bytes),
      stream,
      mask_scratch));
}

// ============================================================================
// Group I: Certified Exact Two-Stage Screened lm_head (EC-Screen + CSV-Decode)
// ============================================================================
void ec_screen_lmhead_cuda(
    const at::Tensor& x,
    const at::Tensor& w_exact,
    const at::Tensor& w_fp4,
    const at::Tensor& w_sf,
    const at::Tensor& w_global_scale,
    const at::Tensor& e_norms,
    const at::Tensor& w_norms,
    double gamma_h,
    int64_t cand_k,
    at::Tensor& x_norms_scratch,
    at::Tensor& upper_all_scratch,
    at::Tensor& tile_top_ids_scratch,
    at::Tensor& tile_top_upper_scratch,
    at::Tensor& tile_u_outside_scratch,
    at::Tensor& cand_ids_out,
    at::Tensor& cand_upper_out,
    const std::optional<at::Tensor>& cand_exact_logits_out,
    at::Tensor& u_outside_out,
    at::Tensor& out_token,
    at::Tensor& out_logit,
    const std::optional<at::Tensor>& certified_flag) {
  TORCH_CHECK(x.dim() == 2 && w_exact.dim() == 2, "x [M, H] and w_exact [V, H] must be 2D");
  const int dev_idx = x.get_device();
  const c10::cuda::CUDAGuard device_guard(x.device());
  check_cuda_contiguous(x, "x", dev_idx);
  check_cuda_contiguous(w_exact, "w_exact", dev_idx);
  check_byte_tensor(w_fp4, "w_fp4", dev_idx);
  check_ptr_aligned_16(x, "x");
  check_ptr_aligned_16(w_exact, "w_exact");
  check_ptr_aligned_16(w_fp4, "w_fp4");
  check_byte_tensor(w_sf, "w_sf", dev_idx);
  check_cuda_contiguous(w_global_scale, "w_global_scale", dev_idx);
  check_cuda_contiguous(e_norms, "e_norms", dev_idx);
  check_cuda_contiguous(w_norms, "w_norms", dev_idx);
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && w_exact.scalar_type() == at::kBFloat16,
              "x and w_exact must be bfloat16");
  TORCH_CHECK(w_global_scale.scalar_type() == at::kFloat && w_global_scale.numel() == 1,
              "w_global_scale must be 1-element float32");
  TORCH_CHECK(e_norms.scalar_type() == at::kFloat && w_norms.scalar_type() == at::kFloat,
              "e_norms and w_norms must be float32");

  const int64_t M = x.size(0);
  const int64_t H = x.size(1);
  const int64_t V = w_exact.size(0);
  const int64_t num_tiles = (V + static_cast<int64_t>(screened_lmhead::kRowsPerTile) - 1) /
                            static_cast<int64_t>(screened_lmhead::kRowsPerTile);
  TORCH_CHECK(M >= 1 && M <= 64, "M must be in [1, 64]");
  TORCH_CHECK(V >= 1 && H % 128 == 0 && w_exact.size(1) == H,
              "H % 128 == 0 and matching w_exact.size(1) required");
  TORCH_CHECK(w_fp4.dim() == 2 && w_fp4.size(0) == V && w_fp4.size(1) == H / 2,
              "w_fp4 shape must be [V, H/2]");
  TORCH_CHECK(w_sf.dim() == 2 && w_sf.size(0) == V && w_sf.size(1) == H / 16,
              "w_sf shape must be [V, H/16]");
  TORCH_CHECK(e_norms.dim() == 2 && e_norms.size(0) == V && e_norms.size(1) == 8,
              "e_norms shape must be [V, 8]");
  TORCH_CHECK(w_norms.dim() == 2 && w_norms.size(0) == V && w_norms.size(1) == 8,
              "w_norms shape must be [V, 8]");
  TORCH_CHECK(cand_k >= 1 && cand_k <= static_cast<int64_t>(screened_lmhead::kMaxCandK),
              "cand_k must be in [1, 64]");

  check_cuda_contiguous(x_norms_scratch, "x_norms_scratch", dev_idx);
  check_cuda_contiguous(upper_all_scratch, "upper_all_scratch", dev_idx);
  check_cuda_contiguous(tile_top_ids_scratch, "tile_top_ids_scratch", dev_idx);
  check_cuda_contiguous(tile_top_upper_scratch, "tile_top_upper_scratch", dev_idx);
  check_cuda_contiguous(tile_u_outside_scratch, "tile_u_outside_scratch", dev_idx);
  check_cuda_contiguous(cand_ids_out, "cand_ids_out", dev_idx);
  check_cuda_contiguous(cand_upper_out, "cand_upper_out", dev_idx);
  check_cuda_contiguous(u_outside_out, "u_outside_out", dev_idx);
  check_cuda_contiguous(out_token, "out_token", dev_idx);
  check_cuda_contiguous(out_logit, "out_logit", dev_idx);

  TORCH_CHECK(x_norms_scratch.scalar_type() == at::kFloat && x_norms_scratch.numel() >= M * 8,
              "x_norms_scratch must be float32 [M, 8]");
  TORCH_CHECK(upper_all_scratch.scalar_type() == at::kFloat && upper_all_scratch.numel() >= M * V,
              "upper_all_scratch must be float32 [M, V]");
  TORCH_CHECK(tile_top_ids_scratch.scalar_type() == at::kInt &&
                  tile_top_ids_scratch.numel() >= M * num_tiles * screened_lmhead::kTileTopK,
              "tile_top_ids_scratch size mismatch");
  TORCH_CHECK(tile_top_upper_scratch.scalar_type() == at::kFloat &&
                  tile_top_upper_scratch.numel() >= M * num_tiles * screened_lmhead::kTileTopK,
              "tile_top_upper_scratch size mismatch");
  TORCH_CHECK(tile_u_outside_scratch.scalar_type() == at::kFloat &&
                  tile_u_outside_scratch.numel() >= M * num_tiles,
              "tile_u_outside_scratch size mismatch");
  TORCH_CHECK(cand_ids_out.scalar_type() == at::kInt && cand_ids_out.numel() >= M * cand_k,
              "cand_ids_out must be int32 [M, cand_k]");
  TORCH_CHECK(cand_upper_out.scalar_type() == at::kFloat && cand_upper_out.numel() >= M * cand_k,
              "cand_upper_out must be float32 [M, cand_k]");
  TORCH_CHECK(u_outside_out.scalar_type() == at::kFloat && u_outside_out.numel() >= M,
              "u_outside_out must be float32 [M]");
  TORCH_CHECK(out_token.scalar_type() == at::kInt && out_token.numel() >= M,
              "out_token must be int32 [M]");
  TORCH_CHECK(out_logit.scalar_type() == at::kFloat && out_logit.numel() >= M,
              "out_logit must be float32 [M]");

  float* cand_exact_ptr = nullptr;
  if (cand_exact_logits_out.has_value() && cand_exact_logits_out->defined()) {
    check_cuda_contiguous(*cand_exact_logits_out, "cand_exact_logits_out", dev_idx);
    TORCH_CHECK(cand_exact_logits_out->scalar_type() == at::kFloat &&
                    cand_exact_logits_out->numel() >= M * cand_k,
                "cand_exact_logits_out must be float32 [M, cand_k]");
    cand_exact_ptr = cand_exact_logits_out->data_ptr<float>();
  }

  int32_t* cert_ptr = nullptr;
  if (certified_flag.has_value() && certified_flag->defined()) {
    check_cuda_contiguous(*certified_flag, "certified_flag", dev_idx);
    TORCH_CHECK(certified_flag->scalar_type() == at::kInt && certified_flag->numel() >= M,
                "certified_flag must be int32 [M]");
    cert_ptr = certified_flag->data_ptr<int32_t>();
  }

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  C10_CUDA_CHECK(screened_lmhead::launch_ec_screen_lmhead(
      reinterpret_cast<const bf16_t*>(x.data_ptr()),
      reinterpret_cast<const bf16_t*>(w_exact.data_ptr()),
      reinterpret_cast<const uint8_t*>(w_fp4.data_ptr()),
      reinterpret_cast<const uint8_t*>(w_sf.data_ptr()),
      w_global_scale.data_ptr<float>(),
      e_norms.data_ptr<float>(),
      w_norms.data_ptr<float>(),
      static_cast<float>(gamma_h),
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(V),
      static_cast<uint32_t>(H),
      static_cast<uint32_t>(cand_k),
      x_norms_scratch.data_ptr<float>(),
      upper_all_scratch.data_ptr<float>(),
      tile_top_ids_scratch.data_ptr<int32_t>(),
      tile_top_upper_scratch.data_ptr<float>(),
      tile_u_outside_scratch.data_ptr<float>(),
      cand_ids_out.data_ptr<int32_t>(),
      cand_upper_out.data_ptr<float>(),
      cand_exact_ptr,
      u_outside_out.data_ptr<float>(),
      out_token.data_ptr<int32_t>(),
      out_logit.data_ptr<float>(),
      cert_ptr,
      stream));
}

void csv_decode_lmhead_cuda(
    const at::Tensor& x,
    const at::Tensor& w_reordered,
    const std::optional<at::Tensor>& w_sf_reordered,
    const std::optional<at::Tensor>& w_global_scale,
    const at::Tensor& centroids,
    const at::Tensor& cluster_radii,
    const at::Tensor& cluster_offsets,
    const at::Tensor& cluster_orig_ids,
    const std::optional<at::Tensor>& seed_reordered_ids,
    bool is_nvfp4,
    at::Tensor& x_norm_scratch,
    at::Tensor& seed_best_id_scratch,
    at::Tensor& seed_best_logit_scratch,
    at::Tensor& active_mask_scratch,
    at::Tensor& cluster_best_id_scratch,
    at::Tensor& cluster_best_logit_scratch,
    at::Tensor& out_token,
    at::Tensor& out_logit,
    const std::optional<at::Tensor>& num_active_clusters) {
  TORCH_CHECK(x.dim() == 2 && w_reordered.dim() == 2 && centroids.dim() == 2,
              "x [M, H], w_reordered, and centroids [C, H] must be 2D");
  const int dev_idx = x.get_device();
  const c10::cuda::CUDAGuard device_guard(x.device());
  check_cuda_contiguous(x, "x", dev_idx);
  check_cuda_contiguous(w_reordered, "w_reordered", dev_idx);
  check_cuda_contiguous(centroids, "centroids", dev_idx);
  check_ptr_aligned_16(x, "x");
  check_ptr_aligned_16(w_reordered, "w_reordered");
  check_ptr_aligned_16(centroids, "centroids");
  check_cuda_contiguous(cluster_radii, "cluster_radii", dev_idx);
  check_cuda_contiguous(cluster_offsets, "cluster_offsets", dev_idx);
  check_cuda_contiguous(cluster_orig_ids, "cluster_orig_ids", dev_idx);
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && centroids.scalar_type() == at::kBFloat16,
              "x and centroids must be bfloat16");
  TORCH_CHECK(cluster_radii.scalar_type() == at::kFloat, "cluster_radii must be float32");
  TORCH_CHECK(cluster_offsets.scalar_type() == at::kInt && cluster_orig_ids.scalar_type() == at::kInt,
              "cluster_offsets and cluster_orig_ids must be int32");

  const int64_t M = x.size(0);
  const int64_t H = x.size(1);
  const int64_t V = w_reordered.size(0);
  const int64_t C = centroids.size(0);
  TORCH_CHECK(M >= 1 && M <= 64, "M must be in [1, 64]");
  TORCH_CHECK(V >= 1 && C >= 1 && H % 32 == 0 && centroids.size(1) == H,
              "H % 32 == 0 and matching centroids.size(1) required");
  TORCH_CHECK(cluster_radii.numel() == C && cluster_offsets.numel() == C + 1 &&
                  cluster_orig_ids.numel() == V,
              "cluster metadata shape mismatch");

  const uint8_t* wsf_ptr = nullptr;
  const float* wgs_ptr = nullptr;
  if (is_nvfp4) {
    TORCH_CHECK(w_reordered.element_size() == 1 && w_reordered.size(1) == H / 2,
                "NVFP4 w_reordered must be 8-bit [V, H/2]");
    TORCH_CHECK(w_sf_reordered.has_value() && w_sf_reordered->defined() &&
                    w_global_scale.has_value() && w_global_scale->defined(),
                "is_nvfp4=True requires w_sf_reordered and w_global_scale");
    check_byte_tensor(*w_sf_reordered, "w_sf_reordered", dev_idx);
    check_cuda_contiguous(*w_global_scale, "w_global_scale", dev_idx);
    TORCH_CHECK(w_sf_reordered->dim() == 2 && w_sf_reordered->size(0) == V &&
                    w_sf_reordered->size(1) == H / 16,
                "w_sf_reordered must be [V, H/16]");
    TORCH_CHECK(w_global_scale->scalar_type() == at::kFloat && w_global_scale->numel() == 1,
                "w_global_scale must be 1-element float32");
    wsf_ptr = reinterpret_cast<const uint8_t*>(w_sf_reordered->data_ptr());
    wgs_ptr = w_global_scale->data_ptr<float>();
  } else {
    TORCH_CHECK(w_reordered.scalar_type() == at::kBFloat16 && w_reordered.size(1) == H,
                "BF16 w_reordered must be bfloat16 [V, H]");
  }

  const int32_t* seed_ptr = nullptr;
  uint32_t K_seed = 0u;
  if (seed_reordered_ids.has_value() && seed_reordered_ids->defined()) {
    check_cuda_contiguous(*seed_reordered_ids, "seed_reordered_ids", dev_idx);
    TORCH_CHECK(seed_reordered_ids->scalar_type() == at::kInt && seed_reordered_ids->dim() == 2 &&
                    seed_reordered_ids->size(0) == M,
                "seed_reordered_ids must be int32 [M, K_seed]");
    K_seed = static_cast<uint32_t>(seed_reordered_ids->size(1));
    seed_ptr = seed_reordered_ids->data_ptr<int32_t>();
  }

  check_cuda_contiguous(x_norm_scratch, "x_norm_scratch", dev_idx);
  check_cuda_contiguous(seed_best_id_scratch, "seed_best_id_scratch", dev_idx);
  check_cuda_contiguous(seed_best_logit_scratch, "seed_best_logit_scratch", dev_idx);
  check_byte_tensor(active_mask_scratch, "active_mask_scratch", dev_idx);
  check_cuda_contiguous(cluster_best_id_scratch, "cluster_best_id_scratch", dev_idx);
  check_cuda_contiguous(cluster_best_logit_scratch, "cluster_best_logit_scratch", dev_idx);
  check_cuda_contiguous(out_token, "out_token", dev_idx);
  check_cuda_contiguous(out_logit, "out_logit", dev_idx);

  TORCH_CHECK(x_norm_scratch.scalar_type() == at::kFloat && x_norm_scratch.numel() >= M);
  TORCH_CHECK(seed_best_id_scratch.scalar_type() == at::kInt && seed_best_id_scratch.numel() >= M);
  TORCH_CHECK(seed_best_logit_scratch.scalar_type() == at::kFloat && seed_best_logit_scratch.numel() >= M);
  TORCH_CHECK(active_mask_scratch.numel() >= M * C);
  TORCH_CHECK(cluster_best_id_scratch.scalar_type() == at::kInt && cluster_best_id_scratch.numel() >= M * C);
  TORCH_CHECK(cluster_best_logit_scratch.scalar_type() == at::kFloat && cluster_best_logit_scratch.numel() >= M * C);
  TORCH_CHECK(out_token.scalar_type() == at::kInt && out_token.numel() >= M);
  TORCH_CHECK(out_logit.scalar_type() == at::kFloat && out_logit.numel() >= M);

  int32_t* active_cnt_ptr = nullptr;
  if (num_active_clusters.has_value() && num_active_clusters->defined()) {
    check_cuda_contiguous(*num_active_clusters, "num_active_clusters", dev_idx);
    TORCH_CHECK(num_active_clusters->scalar_type() == at::kInt && num_active_clusters->numel() >= M);
    active_cnt_ptr = num_active_clusters->data_ptr<int32_t>();
  }

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  C10_CUDA_CHECK(screened_lmhead::launch_csv_decode_lmhead(
      reinterpret_cast<const bf16_t*>(x.data_ptr()),
      w_reordered.data_ptr(),
      wsf_ptr,
      wgs_ptr,
      reinterpret_cast<const bf16_t*>(centroids.data_ptr()),
      cluster_radii.data_ptr<float>(),
      cluster_offsets.data_ptr<int32_t>(),
      cluster_orig_ids.data_ptr<int32_t>(),
      seed_ptr,
      is_nvfp4,
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(V),
      static_cast<uint32_t>(H),
      static_cast<uint32_t>(C),
      K_seed,
      x_norm_scratch.data_ptr<float>(),
      seed_best_id_scratch.data_ptr<int32_t>(),
      seed_best_logit_scratch.data_ptr<float>(),
      reinterpret_cast<uint8_t*>(active_mask_scratch.data_ptr()),
      cluster_best_id_scratch.data_ptr<int32_t>(),
      cluster_best_logit_scratch.data_ptr<float>(),
      out_token.data_ptr<int32_t>(),
      out_logit.data_ptr<float>(),
      active_cnt_ptr,
      stream));
}

}  // namespace
}  // namespace blackwell_turbo

TORCH_LIBRARY_FRAGMENT(blackwell_turbo, m) {
  m.def("init_precision_moe_carveouts() -> ()");

  // Group F: Native FP8 E4M3 Swap-AB + Split-K + Fused Norm / SwiGLU.
  m.def(
      "fp8_rmsnorm_quant("
      "Tensor x, Tensor? residual, Tensor norm_w, Tensor? static_scale_inv, "
      "float eps, bool block128_scale, "
      "Tensor(a!)? residual_out, Tensor(b!) out_fp8, Tensor(c!)? out_scale) -> ()");
  m.def(
      "fp8_swapab_gemm("
      "Tensor act_fp8, Tensor act_scale, Tensor w_fp8, Tensor w_scale, "
      "int scale_mode, Tensor? residual, Tensor(a!) partials, Tensor(b!) out) -> ()");
  m.def(
      "fp8_fused_gate_up_swiglu_quant("
      "Tensor act_fp8, Tensor act_scale, Tensor w_fp8, Tensor w_scale, "
      "Tensor? down_in_scale_inv, bool block128_scale, "
      "Tensor(a!) out_fp8, Tensor(b!)? out_scale) -> ()");

  // Group G: Native INT8 SmoothQuant (dp4a M=1 + s8 MMA 2 <= M <= 64).
  m.def(
      "int8_rmsnorm_smooth_quant("
      "Tensor x, Tensor? residual, Tensor norm_w, Tensor? smooth_scale, float eps, "
      "Tensor(a!)? residual_out, Tensor(b!) out_i8, Tensor(c!) out_scale) -> ()");
  m.def(
      "int8_swapab_gemm("
      "Tensor act_i8, Tensor act_scale, Tensor w_i8, Tensor w_scale, "
      "Tensor? residual, Tensor(a!) partials, Tensor(b!) out) -> ()");
  m.def(
      "int8_fused_gate_up_swiglu("
      "Tensor act_i8, Tensor act_scale, Tensor w_i8, Tensor w_scale, "
      "Tensor? down_in_scale_inv, bool emit_int8, Tensor(a!) out) -> ()");
  m.def(
      "int8_per_token_quant("
      "Tensor x, Tensor(a!) out_i8, Tensor(b!) out_scale) -> ()");

  // Group H: Universal SM120a MoE PDL Glue + Cross-Layer TMA Expert L2 Prefetch.
  m.def(
      "moe_router_topk_shared_permute_quant("
      "Tensor hidden_states, Tensor router_w, Tensor? router_bias, "
      "Tensor? correction_bias, Tensor? shared_gate_w, "
      "float shared_gate_scale, float routed_scaling_factor, "
      "Tensor? nvfp4_global_scale, int scoring_mode, bool renormalize, "
      "int quant_mode, int top_k, int num_shared_append, "
      "Tensor(a!) topk_ids, Tensor(b!) topk_weights, Tensor(c!)? shared_gate_out, "
      "Tensor(d!) expert_counts, Tensor(e!) expert_offsets, "
      "Tensor(f!) sorted_token_ids, Tensor(g!) sorted_weights, Tensor(h!) inv_perm, "
      "Tensor(i!)? out_quant_bytes, Tensor(j!)? out_quant_scales) -> ()");
  m.def(
      "moe_finalize_shared_res_norm("
      "Tensor routed_out, Tensor? inv_perm, Tensor? topk_weights, "
      "Tensor? shared_out, Tensor? shared_gate, Tensor? residual, "
      "Tensor? norm_w, float eps, int k_eff, "
      "Tensor(a!)? residual_out, Tensor(b!) out) -> ()");
  m.def(
      "moe_prefetch_experts_l2("
      "Tensor? hidden_states, Tensor? next_router_w, Tensor? next_router_bias, "
      "Tensor expert_weights_base, Tensor(a!) expert_ids_buf, "
      "Tensor(b!)? num_unique_scratch, int num_experts, int prefetch_k, "
      "int max_unique_experts, int expert_stride_bytes, "
      "int prefetch_bytes_per_expert, int max_total_bytes) -> ()");

  // Group I: Certified Exact Two-Stage Screened lm_head (EC-Screen + CSV-Decode).
  m.def(
      "ec_screen_lmhead("
      "Tensor x, Tensor w_exact, Tensor w_fp4, Tensor w_sf, Tensor w_global_scale, "
      "Tensor e_norms, Tensor w_norms, float gamma_h, int cand_k, "
      "Tensor(a!) x_norms_scratch, Tensor(b!) upper_all_scratch, "
      "Tensor(c!) tile_top_ids_scratch, Tensor(d!) tile_top_upper_scratch, "
      "Tensor(e!) tile_u_outside_scratch, Tensor(f!) cand_ids_out, "
      "Tensor(g!) cand_upper_out, Tensor(h!)? cand_exact_logits_out, "
      "Tensor(i!) u_outside_out, Tensor(j!) out_token, Tensor(k!) out_logit, "
      "Tensor(l!)? certified_flag) -> ()");
  m.def(
      "csv_decode_lmhead("
      "Tensor x, Tensor w_reordered, Tensor? w_sf_reordered, Tensor? w_global_scale, "
      "Tensor centroids, Tensor cluster_radii, Tensor cluster_offsets, "
      "Tensor cluster_orig_ids, Tensor? seed_reordered_ids, bool is_nvfp4, "
      "Tensor(a!) x_norm_scratch, Tensor(b!) seed_best_id_scratch, "
      "Tensor(c!) seed_best_logit_scratch, Tensor(d!) active_mask_scratch, "
      "Tensor(e!) cluster_best_id_scratch, Tensor(f!) cluster_best_logit_scratch, "
      "Tensor(g!) out_token, Tensor(h!) out_logit, Tensor(i!)? num_active_clusters) -> ()");
}

TORCH_LIBRARY_IMPL(blackwell_turbo, CompositeImplicitAutograd, m) {
  m.impl("init_precision_moe_carveouts", &blackwell_turbo::init_precision_moe_carveouts);
}

TORCH_LIBRARY_IMPL(blackwell_turbo, CUDA, m) {
  m.impl("fp8_rmsnorm_quant", &blackwell_turbo::fp8_rmsnorm_quant_cuda);
  m.impl("fp8_swapab_gemm", &blackwell_turbo::fp8_swapab_gemm_cuda);
  m.impl("fp8_fused_gate_up_swiglu_quant", &blackwell_turbo::fp8_fused_gate_up_swiglu_quant_cuda);

  m.impl("int8_rmsnorm_smooth_quant", &blackwell_turbo::int8_rmsnorm_smooth_quant_cuda);
  m.impl("int8_swapab_gemm", &blackwell_turbo::int8_swapab_gemm_cuda);
  m.impl("int8_fused_gate_up_swiglu", &blackwell_turbo::int8_fused_gate_up_swiglu_cuda);
  m.impl("int8_per_token_quant", &blackwell_turbo::int8_per_token_quant_cuda);

  m.impl("moe_router_topk_shared_permute_quant", &blackwell_turbo::moe_router_topk_shared_permute_quant_cuda);
  m.impl("moe_finalize_shared_res_norm", &blackwell_turbo::moe_finalize_shared_res_norm_cuda);
  m.impl("moe_prefetch_experts_l2", &blackwell_turbo::moe_prefetch_experts_l2_cuda);

  m.impl("ec_screen_lmhead", &blackwell_turbo::ec_screen_lmhead_cuda);
  m.impl("csv_decode_lmhead", &blackwell_turbo::csv_decode_lmhead_cuda);
}
