// PyTorch CUDA bindings for Opt-In Layer 12 TEAL Block-16/64 Activation Sparsity
// and 100% Lossless Layer 8 TEAL-50% Self-Drafting Mask Generation on SM120a.
//
// Self-registers via TORCH_LIBRARY_FRAGMENT(blackwell_turbo, m).

#include "../kernels/sm120_teal_sparse.cuh"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <optional>
#include <torch/library.h>

namespace blackwell_turbo {

void init_teal_carveouts() {
  teal::init_carveouts();
}

namespace {

inline void check_cuda_contiguous(const at::Tensor& t, const char* name, int dev_idx) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(t.get_device() == dev_idx, name, " must be on the same CUDA device");
}

inline void check_byte_tensor(const at::Tensor& t, const char* name, int dev_idx) {
  check_cuda_contiguous(t, name, dev_idx);
  TORCH_CHECK(t.element_size() == 1, name, " must be an 8-bit tensor");
}

void teal_block_mask_and_quant_cuda(
    const at::Tensor& x,
    const at::Tensor& scale_inv,
    double tau,
    int64_t block_size,
    at::Tensor& out_fp4,
    at::Tensor& out_sf,
    at::Tensor& block_mask_bits,
    at::Tensor& active_k64_ids,
    at::Tensor& num_active_k64) {
  TORCH_CHECK(x.dim() == 2, "x must be 2D [M, K]");
  const int dev_idx = x.get_device();
  const c10::cuda::CUDAGuard device_guard(x.device());
  check_cuda_contiguous(x, "x", dev_idx);
  TORCH_CHECK(x.scalar_type() == at::kBFloat16, "x must be bfloat16");
  check_cuda_contiguous(scale_inv, "scale_inv", dev_idx);
  TORCH_CHECK(scale_inv.scalar_type() == at::kFloat && scale_inv.numel() == 1,
              "scale_inv must be 1-element float32");
  check_byte_tensor(out_fp4, "out_fp4", dev_idx);
  check_byte_tensor(out_sf, "out_sf", dev_idx);
  check_cuda_contiguous(block_mask_bits, "block_mask_bits", dev_idx);
  check_cuda_contiguous(active_k64_ids, "active_k64_ids", dev_idx);
  check_cuda_contiguous(num_active_k64, "num_active_k64", dev_idx);

  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  TORCH_CHECK(M >= 1 && M <= static_cast<int64_t>(teal::kMaxTealM), "M must be in [1, 16]");
  TORCH_CHECK(K >= 64 && K <= static_cast<int64_t>(teal::kMaxTealK) && (K % 64) == 0,
              "K must be multiple of 64 in [64, 32768]");
  TORCH_CHECK(block_size == 16 || block_size == 64, "block_size must be 16 or 64");

  const int64_t num_k64 = K / 64;
  const int64_t num_blocks = (block_size == 16) ? (K / 16) : num_k64;
  const int64_t num_words = (num_blocks + 31) / 32;
  TORCH_CHECK(out_fp4.dim() == 2 && out_fp4.size(0) == M && out_fp4.size(1) == K / 2,
              "out_fp4 shape must be [M, K/2]");
  TORCH_CHECK(out_sf.numel() >= 128 * (K / 16), "out_sf must hold 128x4 swizzled scales");
  TORCH_CHECK(block_mask_bits.scalar_type() == at::kInt && block_mask_bits.numel() >= num_words,
              "block_mask_bits must be int32 with >= ceil(num_blocks/32) elements");
  TORCH_CHECK(active_k64_ids.scalar_type() == at::kInt && active_k64_ids.numel() >= num_k64,
              "active_k64_ids must be int32 with >= K/64 elements");
  TORCH_CHECK(num_active_k64.scalar_type() == at::kInt && num_active_k64.numel() >= 1,
              "num_active_k64 must be int32 [1]");

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  C10_CUDA_CHECK(teal::launch_teal_block_mask_and_quant(
      reinterpret_cast<const bf16_t*>(x.data_ptr()),
      scale_inv.data_ptr<float>(),
      static_cast<float>(tau),
      static_cast<uint32_t>(block_size),
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(K),
      reinterpret_cast<uint8_t*>(out_fp4.data_ptr()),
      reinterpret_cast<uint8_t*>(out_sf.data_ptr()),
      reinterpret_cast<uint32_t*>(block_mask_bits.data_ptr<int32_t>()),
      active_k64_ids.data_ptr<int32_t>(),
      num_active_k64.data_ptr<int32_t>(),
      stream));
}

void teal_self_draft_mask_cuda(
    const at::Tensor& x,
    double target_sparsity,
    int64_t block_size,
    at::Tensor& block_mask_bits,
    at::Tensor& active_k64_ids,
    at::Tensor& num_active_k64,
    const std::optional<at::Tensor>& tau_out) {
  TORCH_CHECK(x.dim() == 2, "x must be 2D [M, K]");
  const int dev_idx = x.get_device();
  const c10::cuda::CUDAGuard device_guard(x.device());
  check_cuda_contiguous(x, "x", dev_idx);
  TORCH_CHECK(x.scalar_type() == at::kBFloat16, "x must be bfloat16");
  check_cuda_contiguous(block_mask_bits, "block_mask_bits", dev_idx);
  check_cuda_contiguous(active_k64_ids, "active_k64_ids", dev_idx);
  check_cuda_contiguous(num_active_k64, "num_active_k64", dev_idx);

  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  TORCH_CHECK(M >= 1 && M <= static_cast<int64_t>(teal::kMaxTealM), "M must be in [1, 16]");
  TORCH_CHECK(K >= 64 && K <= static_cast<int64_t>(teal::kMaxTealK) && (K % 64) == 0,
              "K must be multiple of 64 in [64, 32768]");
  TORCH_CHECK(block_size == 16 || block_size == 64, "block_size must be 16 or 64");
  TORCH_CHECK(target_sparsity >= 0.0 && target_sparsity <= 0.95,
              "target_sparsity must be in [0.0, 0.95]");

  const int64_t num_k64 = K / 64;
  const int64_t num_blocks = (block_size == 16) ? (K / 16) : num_k64;
  const int64_t num_words = (num_blocks + 31) / 32;
  TORCH_CHECK(block_mask_bits.scalar_type() == at::kInt && block_mask_bits.numel() >= num_words);
  TORCH_CHECK(active_k64_ids.scalar_type() == at::kInt && active_k64_ids.numel() >= num_k64);
  TORCH_CHECK(num_active_k64.scalar_type() == at::kInt && num_active_k64.numel() >= 1);

  float* tau_ptr = nullptr;
  if (tau_out.has_value() && tau_out->defined()) {
    check_cuda_contiguous(*tau_out, "tau_out", dev_idx);
    TORCH_CHECK(tau_out->scalar_type() == at::kFloat && tau_out->numel() >= 1,
                "tau_out must be float32 [1]");
    tau_ptr = tau_out->data_ptr<float>();
  }

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  C10_CUDA_CHECK(teal::launch_teal_self_draft_mask(
      reinterpret_cast<const bf16_t*>(x.data_ptr()),
      static_cast<float>(target_sparsity),
      static_cast<uint32_t>(block_size),
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(K),
      reinterpret_cast<uint32_t*>(block_mask_bits.data_ptr<int32_t>()),
      active_k64_ids.data_ptr<int32_t>(),
      num_active_k64.data_ptr<int32_t>(),
      tau_ptr,
      stream));
}

void teal_self_draft_mask_and_quant_cuda(
    const at::Tensor& x,
    const at::Tensor& scale_inv,
    double target_sparsity,
    int64_t block_size,
    at::Tensor& out_fp4,
    at::Tensor& out_sf,
    at::Tensor& block_mask_bits,
    at::Tensor& active_k64_ids,
    at::Tensor& num_active_k64,
    const std::optional<at::Tensor>& tau_out) {
  TORCH_CHECK(x.dim() == 2, "x must be 2D [M, K]");
  const int dev_idx = x.get_device();
  const c10::cuda::CUDAGuard device_guard(x.device());
  check_cuda_contiguous(x, "x", dev_idx);
  TORCH_CHECK(x.scalar_type() == at::kBFloat16, "x must be bfloat16");
  check_cuda_contiguous(scale_inv, "scale_inv", dev_idx);
  TORCH_CHECK(scale_inv.scalar_type() == at::kFloat && scale_inv.numel() == 1,
              "scale_inv must be 1-element float32");
  check_byte_tensor(out_fp4, "out_fp4", dev_idx);
  check_byte_tensor(out_sf, "out_sf", dev_idx);
  check_cuda_contiguous(block_mask_bits, "block_mask_bits", dev_idx);
  check_cuda_contiguous(active_k64_ids, "active_k64_ids", dev_idx);
  check_cuda_contiguous(num_active_k64, "num_active_k64", dev_idx);

  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  TORCH_CHECK(M >= 1 && M <= static_cast<int64_t>(teal::kMaxTealM), "M must be in [1, 16]");
  TORCH_CHECK(K >= 64 && K <= static_cast<int64_t>(teal::kMaxTealK) && (K % 64) == 0,
              "K must be multiple of 64 in [64, 32768]");
  TORCH_CHECK(block_size == 16 || block_size == 64, "block_size must be 16 or 64");
  TORCH_CHECK(target_sparsity >= 0.0 && target_sparsity <= 0.95,
              "target_sparsity must be in [0.0, 0.95]");

  const int64_t num_k64 = K / 64;
  const int64_t num_blocks = (block_size == 16) ? (K / 16) : num_k64;
  const int64_t num_words = (num_blocks + 31) / 32;
  TORCH_CHECK(out_fp4.dim() == 2 && out_fp4.size(0) == M && out_fp4.size(1) == K / 2,
              "out_fp4 shape must be [M, K/2]");
  TORCH_CHECK(out_sf.numel() >= 128 * (K / 16), "out_sf must hold 128x4 swizzled scales");
  TORCH_CHECK(block_mask_bits.scalar_type() == at::kInt && block_mask_bits.numel() >= num_words);
  TORCH_CHECK(active_k64_ids.scalar_type() == at::kInt && active_k64_ids.numel() >= num_k64);
  TORCH_CHECK(num_active_k64.scalar_type() == at::kInt && num_active_k64.numel() >= 1);

  float* tau_ptr = nullptr;
  if (tau_out.has_value() && tau_out->defined()) {
    check_cuda_contiguous(*tau_out, "tau_out", dev_idx);
    TORCH_CHECK(tau_out->scalar_type() == at::kFloat && tau_out->numel() >= 1,
                "tau_out must be float32 [1]");
    tau_ptr = tau_out->data_ptr<float>();
  }

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  C10_CUDA_CHECK(teal::launch_teal_self_draft_mask_and_quant(
      reinterpret_cast<const bf16_t*>(x.data_ptr()),
      scale_inv.data_ptr<float>(),
      static_cast<float>(target_sparsity),
      static_cast<uint32_t>(block_size),
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(K),
      reinterpret_cast<uint8_t*>(out_fp4.data_ptr()),
      reinterpret_cast<uint8_t*>(out_sf.data_ptr()),
      reinterpret_cast<uint32_t*>(block_mask_bits.data_ptr<int32_t>()),
      active_k64_ids.data_ptr<int32_t>(),
      num_active_k64.data_ptr<int32_t>(),
      tau_ptr,
      stream));
}

void teal_sparse_w4a4_gemm_cuda(
    const at::Tensor& act_fp4,
    const at::Tensor& act_sf,
    const at::Tensor& w_fp4,
    const at::Tensor& w_sf,
    const at::Tensor& alpha,
    const at::Tensor& active_k64_ids,
    const at::Tensor& num_active_k64,
    const std::optional<at::Tensor>& residual,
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
  check_cuda_contiguous(alpha, "alpha", dev_idx);
  check_cuda_contiguous(active_k64_ids, "active_k64_ids", dev_idx);
  check_cuda_contiguous(num_active_k64, "num_active_k64", dev_idx);
  check_cuda_contiguous(partials, "partials", dev_idx);
  check_cuda_contiguous(out, "out", dev_idx);

  TORCH_CHECK(alpha.scalar_type() == at::kFloat && alpha.numel() == 1, "alpha must be float32 [1]");
  TORCH_CHECK(active_k64_ids.scalar_type() == at::kInt, "active_k64_ids must be int32");
  TORCH_CHECK(num_active_k64.scalar_type() == at::kInt && num_active_k64.numel() >= 1,
              "num_active_k64 must be int32 [1]");
  TORCH_CHECK(partials.scalar_type() == at::kFloat, "partials must be float32");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16, "out must be bfloat16");

  const int64_t M = out.size(0);
  const int64_t N = out.size(1);
  const int64_t K = act_fp4.size(1) * 2;
  TORCH_CHECK(M >= 1 && M <= static_cast<int64_t>(teal::kMaxTealM) && act_fp4.size(0) == M,
              "M must be in [1, 16]");
  TORCH_CHECK(N >= 64 && (N % 64) == 0 && K >= 64 && (K % 64) == 0 && K <= static_cast<int64_t>(teal::kMaxTealK),
              "N % 64 == 0 and K % 64 == 0 (<= 32768) required");
  TORCH_CHECK(w_fp4.size(0) == N && w_fp4.size(1) == K / 2, "w_fp4 shape mismatch");
  TORCH_CHECK(act_sf.numel() >= 128 * (K / 16), "act_sf must hold 128x4 swizzled scales");
  TORCH_CHECK(w_sf.numel() >= ((N + 127) / 128) * 128 * (K / 16),
              "w_sf must hold padded 128x4 swizzled scales");
  TORCH_CHECK(active_k64_ids.numel() >= K / 64, "active_k64_ids must hold >= K/64 elements");

  const bf16_t* res_ptr = nullptr;
  if (residual.has_value() && residual->defined()) {
    check_cuda_contiguous(*residual, "residual", dev_idx);
    TORCH_CHECK(residual->scalar_type() == at::kBFloat16 && residual->sizes() == out.sizes(),
                "residual must be bfloat16 [M, N]");
    TORCH_CHECK(partials.numel() >= M * N, "partials must hold >= M*N floats when residual is set");
    res_ptr = reinterpret_cast<const bf16_t*>(residual->data_ptr());
  }

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  C10_CUDA_CHECK(teal::launch_teal_sparse_w4a4_gemm(
      reinterpret_cast<const uint8_t*>(act_fp4.data_ptr()),
      reinterpret_cast<const uint8_t*>(act_sf.data_ptr()),
      reinterpret_cast<const uint8_t*>(w_fp4.data_ptr()),
      reinterpret_cast<const uint8_t*>(w_sf.data_ptr()),
      alpha.data_ptr<float>(),
      active_k64_ids.data_ptr<int32_t>(),
      num_active_k64.data_ptr<int32_t>(),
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

}  // namespace
}  // namespace blackwell_turbo

TORCH_LIBRARY_FRAGMENT(blackwell_turbo, m) {
  m.def("init_teal_carveouts() -> ()");
  m.def(
      "teal_block_mask_and_quant("
      "Tensor x, Tensor scale_inv, float tau, int block_size, "
      "Tensor(a!) out_fp4, Tensor(b!) out_sf, Tensor(c!) block_mask_bits, "
      "Tensor(d!) active_k64_ids, Tensor(e!) num_active_k64) -> ()");
  m.def(
      "teal_self_draft_mask("
      "Tensor x, float target_sparsity, int block_size, "
      "Tensor(a!) block_mask_bits, Tensor(b!) active_k64_ids, "
      "Tensor(c!) num_active_k64, Tensor(d!)? tau_out) -> ()");
  m.def(
      "teal_self_draft_mask_and_quant("
      "Tensor x, Tensor scale_inv, float target_sparsity, int block_size, "
      "Tensor(a!) out_fp4, Tensor(b!) out_sf, Tensor(c!) block_mask_bits, "
      "Tensor(d!) active_k64_ids, Tensor(e!) num_active_k64, Tensor(f!)? tau_out) -> ()");
  m.def(
      "teal_sparse_w4a4_gemm("
      "Tensor act_fp4, Tensor act_sf, Tensor w_fp4, Tensor w_sf, Tensor alpha, "
      "Tensor active_k64_ids, Tensor num_active_k64, Tensor? residual, "
      "Tensor(a!) partials, Tensor(b!) out) -> ()");
}

TORCH_LIBRARY_IMPL(blackwell_turbo, CompositeImplicitAutograd, m) {
  m.impl("init_teal_carveouts", &blackwell_turbo::init_teal_carveouts);
}

TORCH_LIBRARY_IMPL(blackwell_turbo, CUDA, m) {
  m.impl("teal_block_mask_and_quant", &blackwell_turbo::teal_block_mask_and_quant_cuda);
  m.impl("teal_self_draft_mask", &blackwell_turbo::teal_self_draft_mask_cuda);
  m.impl("teal_self_draft_mask_and_quant", &blackwell_turbo::teal_self_draft_mask_and_quant_cuda);
  m.impl("teal_sparse_w4a4_gemm", &blackwell_turbo::teal_sparse_w4a4_gemm_cuda);
}
