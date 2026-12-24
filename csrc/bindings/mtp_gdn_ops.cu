// PyTorch CUDA bindings for Snapshot-Free Ancestor-Masked GDN Tree Verification
// & Accepted-Path Recurrent State Commit (Qwen3.8-27B / Qwen3.6-27B / Qwen3.5).
// Self-registers via TORCH_LIBRARY_FRAGMENT(blackwell_nvfp4, m) with zero edits
// to register_ops.cpp.

#include "../kernels/sm120_gdn_tree_verify.cuh"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cmath>
#include <cstdlib>
#include <optional>
#include <torch/library.h>

namespace blackwell_nvfp4 {

namespace {

inline bool gdn_pdl_enabled() {
  static const bool enabled = []() {
    const char* env = std::getenv("BLACKWELL_NVFP4_PDL");
    if (env == nullptr) {
      return true;
    }
    return env[0] != '0';
  }();
  return enabled;
}

inline void check_gdn_same_cuda_device(const at::Tensor& t, int dev_idx, const char* name) {
  TORCH_CHECK(t.is_cuda(), "gdn_tree: ", name, " must be a CUDA tensor");
  TORCH_CHECK(t.get_device() == dev_idx, "gdn_tree: ", name, " device mismatch");
}

}  // namespace

void init_gdn_tree_carveouts() {
  // Pre-configure max dynamic SMEM for full kGdnMaxTreeV=64, kGdnMaxDk=256
  // (91,392 B verify / 75,280 B commit <= 99 KiB SM120a limit) ahead of CUDA graph capture.
  const size_t smem_v = gdn_tree_verify_smem_bytes(kGdnMaxTreeV, kGdnMaxDk);
  const size_t smem_c = gdn_tree_commit_smem_bytes(kGdnMaxTreeV, kGdnMaxDk);
  C10_CUDA_CHECK((ensure_gdn_dynamic_smem<sm120_gdn_tree_verify_kernel<bf16_t, true>>(smem_v)));
  C10_CUDA_CHECK((ensure_gdn_dynamic_smem<sm120_gdn_tree_verify_kernel<bf16_t, false>>(smem_v)));
  C10_CUDA_CHECK((ensure_gdn_dynamic_smem<sm120_gdn_tree_verify_kernel<fp16_t, true>>(smem_v)));
  C10_CUDA_CHECK((ensure_gdn_dynamic_smem<sm120_gdn_tree_verify_kernel<fp16_t, false>>(smem_v)));
  C10_CUDA_CHECK((ensure_gdn_dynamic_smem<sm120_gdn_tree_verify_kernel<float, true>>(smem_v)));
  C10_CUDA_CHECK((ensure_gdn_dynamic_smem<sm120_gdn_tree_verify_kernel<float, false>>(smem_v)));
  C10_CUDA_CHECK((ensure_gdn_dynamic_smem<sm120_gdn_tree_commit_kernel<bf16_t, true>>(smem_c)));
  C10_CUDA_CHECK((ensure_gdn_dynamic_smem<sm120_gdn_tree_commit_kernel<bf16_t, false>>(smem_c)));
  C10_CUDA_CHECK((ensure_gdn_dynamic_smem<sm120_gdn_tree_commit_kernel<fp16_t, true>>(smem_c)));
  C10_CUDA_CHECK((ensure_gdn_dynamic_smem<sm120_gdn_tree_commit_kernel<fp16_t, false>>(smem_c)));
  C10_CUDA_CHECK((ensure_gdn_dynamic_smem<sm120_gdn_tree_commit_kernel<float, true>>(smem_c)));
  C10_CUDA_CHECK((ensure_gdn_dynamic_smem<sm120_gdn_tree_commit_kernel<float, false>>(smem_c)));
}

void gdn_tree_verify_cuda(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& g,
    const at::Tensor& beta,
    const at::Tensor& state,
    const std::optional<at::Tensor>& state_indices,
    const at::Tensor& parent_idx,
    double scale,
    bool l2_norm_qk,
    at::Tensor& out,
    const std::optional<at::Tensor>& u_out) {
  TORCH_CHECK(q.is_cuda(), "gdn_tree_verify: q must be CUDA");
  const int dev_idx = q.get_device();
  check_gdn_same_cuda_device(k, dev_idx, "k");
  check_gdn_same_cuda_device(v, dev_idx, "v");
  check_gdn_same_cuda_device(g, dev_idx, "g");
  check_gdn_same_cuda_device(beta, dev_idx, "beta");
  check_gdn_same_cuda_device(state, dev_idx, "state");
  check_gdn_same_cuda_device(parent_idx, dev_idx, "parent_idx");
  check_gdn_same_cuda_device(out, dev_idx, "out");
  TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4,
              "gdn_tree_verify: q, k, v must be 4D [bs, V, H, D]");
  TORCH_CHECK(g.dim() == 3 && beta.dim() == 3,
              "gdn_tree_verify: g and beta must be 3D [bs, V, H_v]");
  TORCH_CHECK(state.dim() == 4 && state.scalar_type() == at::kFloat,
              "gdn_tree_verify: state must be float32 [num_slots, H_v, D_k, D_v]");
  TORCH_CHECK(parent_idx.dim() == 2 && parent_idx.scalar_type() == at::kInt,
              "gdn_tree_verify: parent_idx must be int32 [bs, V]");

  const int bs = static_cast<int>(q.size(0));
  const int V = static_cast<int>(q.size(1));
  const int H_k = static_cast<int>(q.size(2));
  const int D_k = static_cast<int>(q.size(3));
  const int H_v = static_cast<int>(v.size(2));
  const int D_v = static_cast<int>(v.size(3));
  const int64_t num_slots = state.size(0);

  TORCH_CHECK(bs >= 1, "gdn_tree_verify: bs must be >= 1");
  TORCH_CHECK(V >= 1 && V <= kGdnMaxTreeV,
              "gdn_tree_verify: V must be in [1, 64], got ", V);
  TORCH_CHECK(D_k >= 1 && D_k <= kGdnMaxDk,
              "gdn_tree_verify: D_k must be in [1, 256], got ", D_k);
  TORCH_CHECK(D_v >= 1, "gdn_tree_verify: D_v must be >= 1");
  TORCH_CHECK(H_k >= 1 && H_v >= H_k && (H_v % H_k) == 0,
              "gdn_tree_verify: H_v must be a positive multiple of H_k");
  TORCH_CHECK(k.sizes() == q.sizes(), "gdn_tree_verify: k shape must match q");
  TORCH_CHECK(v.size(0) == bs && v.size(1) == V, "gdn_tree_verify: v batch/V mismatch");
  TORCH_CHECK(g.size(0) == bs && g.size(1) == V && g.size(2) == H_v,
              "gdn_tree_verify: g shape must be [bs, V, H_v]");
  TORCH_CHECK(beta.size(0) == bs && beta.size(1) == V && beta.size(2) == H_v,
              "gdn_tree_verify: beta shape must be [bs, V, H_v]");
  TORCH_CHECK(state.size(1) == H_v && state.size(2) == D_k && state.size(3) == D_v,
              "gdn_tree_verify: state shape must be [num_slots, H_v, D_k, D_v]");
  TORCH_CHECK(out.sizes() == v.sizes() && out.scalar_type() == q.scalar_type(),
              "gdn_tree_verify: out shape/dtype mismatch");
  TORCH_CHECK(q.scalar_type() == k.scalar_type() && q.scalar_type() == v.scalar_type(),
              "gdn_tree_verify: q, k, v dtypes must match");
  TORCH_CHECK(g.scalar_type() == at::kFloat && beta.scalar_type() == at::kFloat,
              "gdn_tree_verify: g and beta must be float32");
  TORCH_CHECK(parent_idx.size(0) == bs && parent_idx.size(1) == V,
              "gdn_tree_verify: parent_idx shape mismatch");

  auto q_c = q.contiguous();
  auto k_c = k.contiguous();
  auto v_c = v.contiguous();
  auto g_c = g.contiguous();
  auto beta_c = beta.contiguous();
  auto state_c = state.contiguous();
  auto p_c = parent_idx.contiguous();
  TORCH_CHECK(out.is_contiguous(), "gdn_tree_verify: out must be contiguous");

  at::Tensor si_c;
  const int64_t* si_ptr = nullptr;
  if (state_indices.has_value() && state_indices->defined()) {
    check_gdn_same_cuda_device(*state_indices, dev_idx, "state_indices");
    TORCH_CHECK(state_indices->scalar_type() == at::kLong && state_indices->numel() >= bs,
                "gdn_tree_verify: state_indices must be int64 [>= bs]");
    si_c = state_indices->contiguous();
    si_ptr = si_c.data_ptr<int64_t>();
  } else {
    TORCH_CHECK(num_slots >= bs, "gdn_tree_verify: state.size(0) must be >= bs when state_indices is None");
  }

  at::Tensor u_tmp;
  float* u_ptr = nullptr;
  if (u_out.has_value() && u_out->defined()) {
    check_gdn_same_cuda_device(*u_out, dev_idx, "u_out");
    TORCH_CHECK(u_out->is_contiguous() && u_out->scalar_type() == at::kFloat &&
                    u_out->sizes() == v.sizes(),
                "gdn_tree_verify: u_out must be contiguous float32 [bs, V, H_v, D_v]");
    u_ptr = u_out->data_ptr<float>();
  } else {
    u_tmp = at::empty_like(v_c, v_c.options().dtype(at::kFloat));
    u_ptr = u_tmp.data_ptr<float>();
  }

  const float fscale = (scale > 0.0) ? static_cast<float>(scale)
                                     : (1.0f / std::sqrt(static_cast<float>(D_k)));
  const c10::cuda::CUDAGuard device_guard(q_c.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  const bool use_pdl = gdn_pdl_enabled();

  cudaError_t err = cudaSuccess;
  if (q_c.scalar_type() == at::kBFloat16) {
    err = launch_gdn_tree_verify<bf16_t>(
        reinterpret_cast<const bf16_t*>(q_c.data_ptr<at::BFloat16>()),
        reinterpret_cast<const bf16_t*>(k_c.data_ptr<at::BFloat16>()),
        reinterpret_cast<const bf16_t*>(v_c.data_ptr<at::BFloat16>()),
        g_c.data_ptr<float>(),
        beta_c.data_ptr<float>(),
        state_c.data_ptr<float>(),
        si_ptr,
        p_c.data_ptr<int32_t>(),
        reinterpret_cast<bf16_t*>(out.data_ptr<at::BFloat16>()),
        u_ptr,
        bs, V, H_k, H_v, D_k, D_v, num_slots, fscale, l2_norm_qk, use_pdl, stream);
  } else if (q_c.scalar_type() == at::kHalf) {
    err = launch_gdn_tree_verify<fp16_t>(
        reinterpret_cast<const fp16_t*>(q_c.data_ptr<at::Half>()),
        reinterpret_cast<const fp16_t*>(k_c.data_ptr<at::Half>()),
        reinterpret_cast<const fp16_t*>(v_c.data_ptr<at::Half>()),
        g_c.data_ptr<float>(),
        beta_c.data_ptr<float>(),
        state_c.data_ptr<float>(),
        si_ptr,
        p_c.data_ptr<int32_t>(),
        reinterpret_cast<fp16_t*>(out.data_ptr<at::Half>()),
        u_ptr,
        bs, V, H_k, H_v, D_k, D_v, num_slots, fscale, l2_norm_qk, use_pdl, stream);
  } else if (q_c.scalar_type() == at::kFloat) {
    err = launch_gdn_tree_verify<float>(
        q_c.data_ptr<float>(),
        k_c.data_ptr<float>(),
        v_c.data_ptr<float>(),
        g_c.data_ptr<float>(),
        beta_c.data_ptr<float>(),
        state_c.data_ptr<float>(),
        si_ptr,
        p_c.data_ptr<int32_t>(),
        out.data_ptr<float>(),
        u_ptr,
        bs, V, H_k, H_v, D_k, D_v, num_slots, fscale, l2_norm_qk, use_pdl, stream);
  } else {
    TORCH_CHECK(false, "gdn_tree_verify: unsupported dtype ", q_c.scalar_type());
  }
  C10_CUDA_CHECK(err);
}

void gdn_tree_commit_cuda(
    at::Tensor& state,
    const std::optional<at::Tensor>& state_indices,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& g,
    const at::Tensor& beta,
    const std::optional<at::Tensor>& u_cache,
    const at::Tensor& accept_path,
    const at::Tensor& accept_lens,
    bool l2_norm_qk) {
  TORCH_CHECK(state.is_cuda() && state.is_contiguous() && state.dim() == 4 &&
                  state.scalar_type() == at::kFloat,
              "gdn_tree_commit: state must be contiguous CUDA float32 [num_slots, H_v, D_k, D_v]");
  const int dev_idx = state.get_device();
  check_gdn_same_cuda_device(k, dev_idx, "k");
  check_gdn_same_cuda_device(v, dev_idx, "v");
  check_gdn_same_cuda_device(g, dev_idx, "g");
  check_gdn_same_cuda_device(beta, dev_idx, "beta");
  check_gdn_same_cuda_device(accept_path, dev_idx, "accept_path");
  check_gdn_same_cuda_device(accept_lens, dev_idx, "accept_lens");
  TORCH_CHECK(k.dim() == 4 && v.dim() == 4, "gdn_tree_commit: k and v must be 4D tensors");
  TORCH_CHECK(g.dim() == 3 && beta.dim() == 3 &&
                  g.scalar_type() == at::kFloat && beta.scalar_type() == at::kFloat,
              "gdn_tree_commit: g and beta must be 3D float32 [bs, V, H_v]");
  TORCH_CHECK(accept_path.dim() == 2 && accept_path.scalar_type() == at::kInt,
              "gdn_tree_commit: accept_path must be int32 [bs, max_depth]");
  TORCH_CHECK(accept_lens.dim() == 1 && accept_lens.scalar_type() == at::kInt,
              "gdn_tree_commit: accept_lens must be int32 [bs]");

  const int bs = static_cast<int>(k.size(0));
  const int V = static_cast<int>(k.size(1));
  const int H_k = static_cast<int>(k.size(2));
  const int D_k = static_cast<int>(k.size(3));
  const int H_v = static_cast<int>(v.size(2));
  const int D_v = static_cast<int>(v.size(3));
  const int max_depth = static_cast<int>(accept_path.size(1));
  const int64_t num_slots = state.size(0);

  TORCH_CHECK(bs >= 1, "gdn_tree_commit: bs must be >= 1");
  TORCH_CHECK(V >= 1 && V <= kGdnMaxTreeV, "gdn_tree_commit: V must be in [1, 64]");
  TORCH_CHECK(D_k >= 1 && D_k <= kGdnMaxDk, "gdn_tree_commit: D_k must be in [1, 256]");
  TORCH_CHECK(D_v >= 1, "gdn_tree_commit: D_v must be >= 1");
  TORCH_CHECK(H_k >= 1 && H_v >= H_k && (H_v % H_k) == 0,
              "gdn_tree_commit: H_v must be a positive multiple of H_k");
  TORCH_CHECK(v.size(0) == bs && v.size(1) == V, "gdn_tree_commit: v batch/V mismatch");
  TORCH_CHECK(g.size(0) == bs && g.size(1) == V && g.size(2) == H_v,
              "gdn_tree_commit: g shape mismatch");
  TORCH_CHECK(beta.size(0) == bs && beta.size(1) == V && beta.size(2) == H_v,
              "gdn_tree_commit: beta shape mismatch");
  TORCH_CHECK(state.size(1) == H_v && state.size(2) == D_k && state.size(3) == D_v,
              "gdn_tree_commit: state shape must be [num_slots, H_v, D_k, D_v]");
  TORCH_CHECK(accept_path.size(0) >= bs && max_depth >= 1,
              "gdn_tree_commit: accept_path shape must be [>=bs, >=1]");
  TORCH_CHECK(accept_lens.size(0) >= bs, "gdn_tree_commit: accept_lens size must be >= bs");
  TORCH_CHECK(k.scalar_type() == v.scalar_type(), "gdn_tree_commit: k and v dtypes must match");

  auto k_c = k.contiguous();
  auto v_c = v.contiguous();
  auto g_c = g.contiguous();
  auto beta_c = beta.contiguous();
  auto ap_c = accept_path.contiguous();
  auto al_c = accept_lens.contiguous();

  at::Tensor si_c;
  const int64_t* si_ptr = nullptr;
  if (state_indices.has_value() && state_indices->defined()) {
    check_gdn_same_cuda_device(*state_indices, dev_idx, "state_indices");
    TORCH_CHECK(state_indices->scalar_type() == at::kLong && state_indices->numel() >= bs,
                "gdn_tree_commit: state_indices must be int64 [>= bs]");
    si_c = state_indices->contiguous();
    si_ptr = si_c.data_ptr<int64_t>();
  } else {
    TORCH_CHECK(num_slots >= bs, "gdn_tree_commit: state.size(0) must be >= bs when state_indices is None");
  }

  at::Tensor uc_c;
  const float* uc_ptr = nullptr;
  if (u_cache.has_value() && u_cache->defined()) {
    check_gdn_same_cuda_device(*u_cache, dev_idx, "u_cache");
    TORCH_CHECK(u_cache->scalar_type() == at::kFloat && u_cache->sizes() == v.sizes(),
                "gdn_tree_commit: u_cache must be float32 [bs, V, H_v, D_v]");
    uc_c = u_cache->contiguous();
    uc_ptr = uc_c.data_ptr<float>();
  }

  const c10::cuda::CUDAGuard device_guard(state.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  const bool use_pdl = gdn_pdl_enabled();

  cudaError_t err = cudaSuccess;
  if (k_c.scalar_type() == at::kBFloat16) {
    err = launch_gdn_tree_commit<bf16_t>(
        state.data_ptr<float>(),
        si_ptr,
        reinterpret_cast<const bf16_t*>(k_c.data_ptr<at::BFloat16>()),
        reinterpret_cast<const bf16_t*>(v_c.data_ptr<at::BFloat16>()),
        g_c.data_ptr<float>(),
        beta_c.data_ptr<float>(),
        uc_ptr,
        ap_c.data_ptr<int32_t>(),
        al_c.data_ptr<int32_t>(),
        bs, V, max_depth, H_k, H_v, D_k, D_v, num_slots, l2_norm_qk, use_pdl, stream);
  } else if (k_c.scalar_type() == at::kHalf) {
    err = launch_gdn_tree_commit<fp16_t>(
        state.data_ptr<float>(),
        si_ptr,
        reinterpret_cast<const fp16_t*>(k_c.data_ptr<at::Half>()),
        reinterpret_cast<const fp16_t*>(v_c.data_ptr<at::Half>()),
        g_c.data_ptr<float>(),
        beta_c.data_ptr<float>(),
        uc_ptr,
        ap_c.data_ptr<int32_t>(),
        al_c.data_ptr<int32_t>(),
        bs, V, max_depth, H_k, H_v, D_k, D_v, num_slots, l2_norm_qk, use_pdl, stream);
  } else if (k_c.scalar_type() == at::kFloat) {
    err = launch_gdn_tree_commit<float>(
        state.data_ptr<float>(),
        si_ptr,
        k_c.data_ptr<float>(),
        v_c.data_ptr<float>(),
        g_c.data_ptr<float>(),
        beta_c.data_ptr<float>(),
        uc_ptr,
        ap_c.data_ptr<int32_t>(),
        al_c.data_ptr<int32_t>(),
        bs, V, max_depth, H_k, H_v, D_k, D_v, num_slots, l2_norm_qk, use_pdl, stream);
  } else {
    TORCH_CHECK(false, "gdn_tree_commit: unsupported dtype ", k_c.scalar_type());
  }
  C10_CUDA_CHECK(err);
}

}  // namespace blackwell_nvfp4

TORCH_LIBRARY_FRAGMENT(blackwell_nvfp4, m) {
  m.def("init_gdn_tree_carveouts() -> ()");
  m.def(
      "gdn_tree_verify("
      "Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor state, "
      "Tensor? state_indices, Tensor parent_idx, float scale, bool l2_norm_qk, "
      "Tensor(a!) out, Tensor(b!)? u_out) -> ()");
  m.def(
      "gdn_tree_commit("
      "Tensor(a!) state, Tensor? state_indices, Tensor k, Tensor v, Tensor g, "
      "Tensor beta, Tensor? u_cache, Tensor accept_path, Tensor accept_lens, "
      "bool l2_norm_qk) -> ()");
}

TORCH_LIBRARY_IMPL(blackwell_nvfp4, CompositeImplicitAutograd, m) {
  m.impl("init_gdn_tree_carveouts", &blackwell_nvfp4::init_gdn_tree_carveouts);
}

TORCH_LIBRARY_IMPL(blackwell_nvfp4, CUDA, m) {
  m.impl("gdn_tree_verify", &blackwell_nvfp4::gdn_tree_verify_cuda);
  m.impl("gdn_tree_commit", &blackwell_nvfp4::gdn_tree_commit_cuda);
}
