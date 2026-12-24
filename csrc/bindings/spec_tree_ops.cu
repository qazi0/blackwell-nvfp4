// PyTorch CUDA bindings for the GPU DFlash-2 best-first tree extractor (v0.2 + v0.3),
// Zero Entropy (ZE / MZE / DICE) tree verification, and < 2 MB GPU Token Recycling.
//
// Preserves 100% backward compatibility with v0.2.0 `extract_dflash_tree` while
// registering all new v0.3 ops via TORCH_LIBRARY_FRAGMENT(blackwell_nvfp4, m).

#include "../kernels/sm120_dflash_tree.cuh"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cctype>
#include <cstdlib>
#include <limits>
#include <optional>
#include <string>
#include <torch/library.h>

namespace blackwell_nvfp4 {
namespace {

inline bool spec_tree_pdl_enabled() {
  static const bool enabled = []() {
    const char* raw = std::getenv("BLACKWELL_NVFP4_PDL");
    if (raw == nullptr || *raw == '\0') {
      return true;
    }
    std::string s(raw);
    for (char& ch : s) {
      ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return !(s == "0" || s == "false" || s == "no" || s == "off");
  }();
  return enabled;
}

inline void check_cuda_contiguous(const at::Tensor& t, const char* name, int dev_idx) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(t.get_device() == dev_idx, name, " must be on the same CUDA device");
}

inline int validate_ze_mze_common_args(
    const at::Tensor& draft_tokens,
    const at::Tensor& positions,
    const at::Tensor& next_token,
    const at::Tensor& next_sibling,
    const at::Tensor& seeds,
    const at::Tensor& temperatures,
    const at::Tensor& top_ks,
    const at::Tensor& top_ps,
    int64_t accept_mode,
    const at::Tensor& out_accept_tokens,
    const at::Tensor& out_accept_index,
    const at::Tensor& out_accept_lens,
    const at::Tensor& out_bonus_tokens,
    int bs,
    int V,
    int dev_idx) {
  check_cuda_contiguous(draft_tokens, "draft_tokens", dev_idx);
  check_cuda_contiguous(positions, "positions", dev_idx);
  check_cuda_contiguous(next_token, "next_token", dev_idx);
  check_cuda_contiguous(next_sibling, "next_sibling", dev_idx);
  check_cuda_contiguous(seeds, "seeds", dev_idx);
  check_cuda_contiguous(temperatures, "temperatures", dev_idx);
  check_cuda_contiguous(top_ks, "top_ks", dev_idx);
  check_cuda_contiguous(top_ps, "top_ps", dev_idx);
  check_cuda_contiguous(out_accept_tokens, "out_accept_tokens", dev_idx);
  check_cuda_contiguous(out_accept_index, "out_accept_index", dev_idx);
  check_cuda_contiguous(out_accept_lens, "out_accept_lens", dev_idx);
  check_cuda_contiguous(out_bonus_tokens, "out_bonus_tokens", dev_idx);

  TORCH_CHECK(bs >= 1 && V >= 1 && V <= spec_tree::MAX_V,
              "Invalid bs/V for ze_mze_tree_accept");
  TORCH_CHECK(draft_tokens.dim() == 2 && draft_tokens.size(0) >= bs && draft_tokens.size(1) == V &&
                  draft_tokens.scalar_type() == at::kLong,
              "draft_tokens must be int64 [>=bs, V]");
  TORCH_CHECK(positions.dim() == 2 && positions.size(0) >= bs && positions.size(1) == V &&
                  positions.scalar_type() == at::kLong,
              "positions must be int64 [>=bs, V]");
  TORCH_CHECK(next_token.dim() == 2 && next_token.size(0) >= bs && next_token.size(1) == V &&
                  next_token.scalar_type() == at::kLong,
              "next_token must be int64 [>=bs, V]");
  TORCH_CHECK(next_sibling.dim() == 2 && next_sibling.size(0) >= bs && next_sibling.size(1) == V &&
                  next_sibling.scalar_type() == at::kLong,
              "next_sibling must be int64 [>=bs, V]");
  TORCH_CHECK(seeds.scalar_type() == at::kLong && seeds.numel() >= bs, "seeds must be int64");
  TORCH_CHECK(temperatures.scalar_type() == at::kFloat && temperatures.numel() >= bs,
              "temperatures must be float32");
  TORCH_CHECK(top_ks.scalar_type() == at::kInt && top_ks.numel() >= bs, "top_ks must be int32");
  TORCH_CHECK(top_ps.scalar_type() == at::kFloat && top_ps.numel() >= bs, "top_ps must be float32");
  TORCH_CHECK(accept_mode == 0 || accept_mode == 1, "accept_mode must be 0 (ZE) or 1 (MZE)");

  TORCH_CHECK(out_accept_tokens.dim() == 2 && out_accept_tokens.size(0) >= bs &&
                  out_accept_tokens.scalar_type() == at::kLong,
              "out_accept_tokens must be int64 [>=bs, max_depth]");
  const int max_depth = static_cast<int>(out_accept_tokens.size(1));
  TORCH_CHECK(max_depth >= 1 && max_depth <= spec_tree::MAX_V,
              "max_depth must be in [1, 64], got ", max_depth);
  TORCH_CHECK(out_accept_index.dim() == 2 && out_accept_index.size(0) >= bs &&
                  out_accept_index.size(1) == max_depth &&
                  out_accept_index.scalar_type() == at::kLong,
              "out_accept_index must be int64 [>=bs, max_depth]");
  TORCH_CHECK(out_accept_lens.scalar_type() == at::kInt && out_accept_lens.numel() >= bs,
              "out_accept_lens must be int32");
  TORCH_CHECK(out_bonus_tokens.scalar_type() == at::kLong && out_bonus_tokens.numel() >= bs,
              "out_bonus_tokens must be int64");
  return max_depth;
}

inline spec_tree::ScoreDtype resolve_score_dtype(const at::Tensor& t, const char* name) {
  if (t.scalar_type() == at::kFloat) {
    return spec_tree::ScoreDtype::kFloat32;
  } else if (t.scalar_type() == at::kBFloat16) {
    return spec_tree::ScoreDtype::kBFloat16;
  } else if (t.scalar_type() == at::kHalf) {
    return spec_tree::ScoreDtype::kFloat16;
  }
  TORCH_CHECK(false, name, " dtype must be float32, bfloat16, or float16");
}

void extract_dflash_tree_v3_cuda(
    const at::Tensor& anchor_ids,
    const std::optional<at::Tensor>& candidate_ids,
    const std::optional<at::Tensor>& scores,
    const std::optional<at::Tensor>& unary_lse,
    const std::optional<at::Tensor>& ff_tokens,
    const std::optional<at::Tensor>& ff_lens,
    const at::Tensor& suffix_tokens,
    const at::Tensor& suffix_lens,
    const at::Tensor& prefix_lens,
    const at::Tensor& tau_sel,
    const at::Tensor& spine_thresh,
    const std::optional<at::Tensor>& seeds,
    const std::optional<at::Tensor>& temperatures,
    const std::optional<at::Tensor>& ze_beta,
    int64_t score_mode,
    at::Tensor& out_draft_tokens,
    at::Tensor& out_positions,
    at::Tensor& out_ret_index,
    at::Tensor& out_next_token,
    at::Tensor& out_next_sibling,
    at::Tensor& out_local_mask) {
  const int dev_idx = anchor_ids.get_device();
  const c10::cuda::CUDAGuard device_guard(anchor_ids.device());

  check_cuda_contiguous(anchor_ids, "anchor_ids", dev_idx);
  check_cuda_contiguous(suffix_tokens, "suffix_tokens", dev_idx);
  check_cuda_contiguous(suffix_lens, "suffix_lens", dev_idx);
  check_cuda_contiguous(prefix_lens, "prefix_lens", dev_idx);
  check_cuda_contiguous(tau_sel, "tau_sel", dev_idx);
  check_cuda_contiguous(spine_thresh, "spine_thresh", dev_idx);
  check_cuda_contiguous(out_draft_tokens, "out_draft_tokens", dev_idx);
  check_cuda_contiguous(out_positions, "out_positions", dev_idx);
  check_cuda_contiguous(out_ret_index, "out_ret_index", dev_idx);
  check_cuda_contiguous(out_next_token, "out_next_token", dev_idx);
  check_cuda_contiguous(out_next_sibling, "out_next_sibling", dev_idx);
  check_cuda_contiguous(out_local_mask, "out_local_mask", dev_idx);

  TORCH_CHECK(anchor_ids.scalar_type() == at::kLong, "anchor_ids must be int64");
  TORCH_CHECK(suffix_tokens.scalar_type() == at::kLong, "suffix_tokens must be int64");
  TORCH_CHECK(suffix_lens.scalar_type() == at::kInt, "suffix_lens must be int32");
  TORCH_CHECK(prefix_lens.scalar_type() == at::kLong, "prefix_lens must be int64");
  TORCH_CHECK(tau_sel.scalar_type() == at::kFloat, "tau_sel must be float32");
  TORCH_CHECK(spine_thresh.scalar_type() == at::kFloat, "spine_thresh must be float32");
  TORCH_CHECK(out_draft_tokens.scalar_type() == at::kLong &&
                  out_positions.scalar_type() == at::kLong &&
                  out_ret_index.scalar_type() == at::kLong &&
                  out_next_token.scalar_type() == at::kLong &&
                  out_next_sibling.scalar_type() == at::kLong,
              "output tree index tensors must be int64");
  TORCH_CHECK(out_local_mask.scalar_type() == at::kBool, "out_local_mask must be bool");
  TORCH_CHECK(score_mode >= 0 && score_mode <= 2, "score_mode must be in [0, 2]");

  TORCH_CHECK(anchor_ids.dim() == 1, "anchor_ids must be 1D [bs]");
  TORCH_CHECK(out_draft_tokens.dim() == 2, "out_draft_tokens must be 2D [bs, V]");
  const int bs = static_cast<int>(anchor_ids.size(0));
  const int V = static_cast<int>(out_draft_tokens.size(1));
  TORCH_CHECK(bs >= 1, "bs must be >= 1");
  TORCH_CHECK(V >= 2 && V <= spec_tree::MAX_V, "V must be in [2, 64], got ", V);
  TORCH_CHECK(suffix_tokens.dim() == 2 && suffix_tokens.size(0) >= bs &&
                  suffix_tokens.size(1) == V - 1,
              "suffix_tokens must have shape [>=bs, V - 1]");
  TORCH_CHECK(suffix_lens.numel() >= bs && prefix_lens.numel() >= bs &&
                  tau_sel.numel() >= bs && spine_thresh.numel() >= bs,
              "per-request metadata tensors must have at least bs elements");
  TORCH_CHECK(out_draft_tokens.size(0) >= bs &&
                  out_positions.dim() == 2 && out_positions.size(0) >= bs && out_positions.size(1) == V &&
                  out_ret_index.dim() == 2 && out_ret_index.size(0) >= bs && out_ret_index.size(1) == V &&
                  out_next_token.dim() == 2 && out_next_token.size(0) >= bs && out_next_token.size(1) == V &&
                  out_next_sibling.dim() == 2 && out_next_sibling.size(0) >= bs && out_next_sibling.size(1) == V,
              "output tree tensors must have shape [>=bs, V]");
  TORCH_CHECK(out_local_mask.dim() == 3 &&
                  out_local_mask.size(0) >= bs &&
                  out_local_mask.size(1) == V &&
                  out_local_mask.size(2) == V,
              "out_local_mask must have shape [>=bs, V, V]");

  int gamma = 0;
  const int64_t* cand_ptr = nullptr;
  if (candidate_ids.has_value()) {
    check_cuda_contiguous(*candidate_ids, "candidate_ids", dev_idx);
    TORCH_CHECK(candidate_ids->scalar_type() == at::kLong, "candidate_ids must be int64");
    TORCH_CHECK(candidate_ids->dim() == 3 &&
                    candidate_ids->size(0) >= bs &&
                    candidate_ids->size(2) == spec_tree::TOP_K,
                "candidate_ids must have shape [>=bs, gamma, 16]");
    gamma = static_cast<int>(candidate_ids->size(1));
    TORCH_CHECK(gamma >= 0 && gamma <= spec_tree::MAX_GAMMA,
                "gamma must be in [0, ", spec_tree::MAX_GAMMA, "], got ", gamma);
    cand_ptr = candidate_ids->data_ptr<int64_t>();
  }

  const void* scores_ptr = nullptr;
  spec_tree::ScoreDtype score_dtype = spec_tree::ScoreDtype::kFloat32;
  if (scores.has_value()) {
    check_cuda_contiguous(*scores, "scores", dev_idx);
    TORCH_CHECK(scores->dim() == 4 &&
                    scores->size(0) >= bs &&
                    scores->size(2) == spec_tree::TOP_K &&
                    scores->size(3) == spec_tree::TOP_K,
                "scores must have shape [>=bs, gamma, 16, 16]");
    if (candidate_ids.has_value()) {
      TORCH_CHECK(scores->size(1) == gamma, "scores gamma dimension must match candidate_ids");
    } else {
      gamma = static_cast<int>(scores->size(1));
      TORCH_CHECK(gamma >= 0 && gamma <= spec_tree::MAX_GAMMA,
                  "gamma must be in [0, ", spec_tree::MAX_GAMMA, "], got ", gamma);
    }
    score_dtype = resolve_score_dtype(*scores, "scores");
    scores_ptr = scores->data_ptr();
  }

  const float* unary_lse_ptr = nullptr;
  if (unary_lse.has_value()) {
    check_cuda_contiguous(*unary_lse, "unary_lse", dev_idx);
    TORCH_CHECK(unary_lse->scalar_type() == at::kFloat, "unary_lse must be float32");
    TORCH_CHECK(unary_lse->dim() == 2 && unary_lse->size(0) >= bs &&
                    unary_lse->size(1) >= gamma,
                "unary_lse must have shape [>=bs, >=gamma]");
    unary_lse_ptr = unary_lse->data_ptr<float>();
  }

  const int64_t* ff_tok_ptr = nullptr;
  const int32_t* ff_len_ptr = nullptr;
  if (ff_tokens.has_value() && ff_lens.has_value()) {
    check_cuda_contiguous(*ff_tokens, "ff_tokens", dev_idx);
    check_cuda_contiguous(*ff_lens, "ff_lens", dev_idx);
    TORCH_CHECK(ff_tokens->scalar_type() == at::kLong, "ff_tokens must be int64");
    TORCH_CHECK(ff_lens->scalar_type() == at::kInt, "ff_lens must be int32");
    TORCH_CHECK(ff_tokens->dim() == 2 && ff_tokens->size(0) >= bs &&
                    ff_tokens->size(1) == V - 1,
                "ff_tokens must have shape [>=bs, V - 1]");
    TORCH_CHECK(ff_lens->numel() >= bs, "ff_lens must have at least bs elements");
    ff_tok_ptr = ff_tokens->data_ptr<int64_t>();
    ff_len_ptr = ff_lens->data_ptr<int32_t>();
  }

  const int64_t* seeds_ptr = nullptr;
  if (seeds.has_value()) {
    check_cuda_contiguous(*seeds, "seeds", dev_idx);
    TORCH_CHECK(seeds->scalar_type() == at::kLong && seeds->numel() >= bs,
                "seeds must be int64 with at least bs elements");
    seeds_ptr = seeds->data_ptr<int64_t>();
  }
  const float* temps_ptr = nullptr;
  if (temperatures.has_value()) {
    check_cuda_contiguous(*temperatures, "temperatures", dev_idx);
    TORCH_CHECK(temperatures->scalar_type() == at::kFloat && temperatures->numel() >= bs,
                "temperatures must be float32 with at least bs elements");
    temps_ptr = temperatures->data_ptr<float>();
  }
  const float* beta_ptr = nullptr;
  if (ze_beta.has_value()) {
    check_cuda_contiguous(*ze_beta, "ze_beta", dev_idx);
    TORCH_CHECK(ze_beta->scalar_type() == at::kFloat && ze_beta->numel() >= bs,
                "ze_beta must be float32 with at least bs elements");
    beta_ptr = ze_beta->data_ptr<float>();
  }

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  C10_CUDA_CHECK(spec_tree::launch_extract_dflash_tree_v3(
      anchor_ids.data_ptr<int64_t>(),
      cand_ptr,
      scores_ptr,
      score_dtype,
      unary_lse_ptr,
      ff_tok_ptr,
      ff_len_ptr,
      suffix_tokens.data_ptr<int64_t>(),
      suffix_lens.data_ptr<int32_t>(),
      prefix_lens.data_ptr<int64_t>(),
      tau_sel.data_ptr<float>(),
      spine_thresh.data_ptr<float>(),
      seeds_ptr,
      temps_ptr,
      beta_ptr,
      static_cast<spec_tree::TreeScoreMode>(score_mode),
      out_draft_tokens.data_ptr<int64_t>(),
      out_positions.data_ptr<int64_t>(),
      out_ret_index.data_ptr<int64_t>(),
      out_next_token.data_ptr<int64_t>(),
      out_next_sibling.data_ptr<int64_t>(),
      out_local_mask.data_ptr<bool>(),
      bs,
      gamma,
      V,
      stream,
      spec_tree_pdl_enabled()));
}

void extract_dflash_tree_cuda(
    const at::Tensor& anchor_ids,
    const std::optional<at::Tensor>& candidate_ids,
    const std::optional<at::Tensor>& scores,
    const at::Tensor& suffix_tokens,
    const at::Tensor& suffix_lens,
    const at::Tensor& prefix_lens,
    const at::Tensor& tau_sel,
    const at::Tensor& spine_thresh,
    at::Tensor& out_draft_tokens,
    at::Tensor& out_positions,
    at::Tensor& out_ret_index,
    at::Tensor& out_next_token,
    at::Tensor& out_next_sibling,
    at::Tensor& out_local_mask) {
  extract_dflash_tree_v3_cuda(
      anchor_ids,
      candidate_ids,
      scores,
      /*unary_lse=*/std::nullopt,
      /*ff_tokens=*/std::nullopt,
      /*ff_lens=*/std::nullopt,
      suffix_tokens,
      suffix_lens,
      prefix_lens,
      tau_sel,
      spine_thresh,
      /*seeds=*/std::nullopt,
      /*temperatures=*/std::nullopt,
      /*ze_beta=*/std::nullopt,
      /*score_mode=*/0,
      out_draft_tokens,
      out_positions,
      out_ret_index,
      out_next_token,
      out_next_sibling,
      out_local_mask);
}

void ze_mze_tree_accept_topk_cuda(
    const at::Tensor& topk_vals,
    const at::Tensor& topk_ids,
    const at::Tensor& draft_tokens,
    const at::Tensor& positions,
    const at::Tensor& next_token,
    const at::Tensor& next_sibling,
    const at::Tensor& seeds,
    const at::Tensor& temperatures,
    const at::Tensor& top_ks,
    const at::Tensor& top_ps,
    int64_t eos_token_id,
    int64_t accept_mode,
    at::Tensor& out_accept_tokens,
    at::Tensor& out_accept_index,
    at::Tensor& out_accept_lens,
    at::Tensor& out_bonus_tokens) {
  const int dev_idx = topk_vals.get_device();
  const c10::cuda::CUDAGuard device_guard(topk_vals.device());

  check_cuda_contiguous(topk_vals, "topk_vals", dev_idx);
  check_cuda_contiguous(topk_ids, "topk_ids", dev_idx);

  TORCH_CHECK(topk_vals.dim() == 3 && topk_ids.dim() == 3,
              "topk_vals and topk_ids must be 3D [bs, V, K_top]");
  const int bs = static_cast<int>(topk_vals.size(0));
  const int V = static_cast<int>(topk_vals.size(1));
  const int K_top = static_cast<int>(topk_vals.size(2));
  TORCH_CHECK(K_top >= 1 && K_top <= spec_tree::MAX_ACCEPT_TOPK,
              "K_top must be in [1, ", spec_tree::MAX_ACCEPT_TOPK, "], got ", K_top);
  TORCH_CHECK(topk_ids.sizes() == topk_vals.sizes() && topk_ids.scalar_type() == at::kLong,
              "topk_ids must be int64 with identical shape to topk_vals");

  const int max_depth = validate_ze_mze_common_args(
      draft_tokens,
      positions,
      next_token,
      next_sibling,
      seeds,
      temperatures,
      top_ks,
      top_ps,
      accept_mode,
      out_accept_tokens,
      out_accept_index,
      out_accept_lens,
      out_bonus_tokens,
      bs,
      V,
      dev_idx);

  const spec_tree::ScoreDtype vdt = resolve_score_dtype(topk_vals, "topk_vals");
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  C10_CUDA_CHECK(spec_tree::launch_ze_mze_tree_accept_topk(
      topk_vals.data_ptr(),
      vdt,
      topk_ids.data_ptr<int64_t>(),
      draft_tokens.data_ptr<int64_t>(),
      positions.data_ptr<int64_t>(),
      next_token.data_ptr<int64_t>(),
      next_sibling.data_ptr<int64_t>(),
      seeds.data_ptr<int64_t>(),
      temperatures.data_ptr<float>(),
      top_ks.data_ptr<int32_t>(),
      top_ps.data_ptr<float>(),
      eos_token_id,
      static_cast<spec_tree::AcceptMode>(accept_mode),
      out_accept_tokens.data_ptr<int64_t>(),
      out_accept_index.data_ptr<int64_t>(),
      out_accept_lens.data_ptr<int32_t>(),
      out_bonus_tokens.data_ptr<int64_t>(),
      bs,
      V,
      K_top,
      max_depth,
      stream,
      spec_tree_pdl_enabled()));
}

void ze_mze_tree_accept_cuda(
    const at::Tensor& logits,
    const at::Tensor& draft_tokens,
    const at::Tensor& positions,
    const at::Tensor& next_token,
    const at::Tensor& next_sibling,
    const at::Tensor& seeds,
    const at::Tensor& temperatures,
    const at::Tensor& top_ks,
    const at::Tensor& top_ps,
    int64_t max_top_k,
    int64_t eos_token_id,
    int64_t accept_mode,
    at::Tensor& out_accept_tokens,
    at::Tensor& out_accept_index,
    at::Tensor& out_accept_lens,
    at::Tensor& out_bonus_tokens) {
  const int dev_idx = logits.get_device();
  const c10::cuda::CUDAGuard device_guard(logits.device());

  check_cuda_contiguous(logits, "logits", dev_idx);
  TORCH_CHECK(logits.dim() == 3, "logits must be 3D [bs, V, vocab]");
  const int bs = static_cast<int>(logits.size(0));
  const int V = static_cast<int>(logits.size(1));
  const int vocab = static_cast<int>(logits.size(2));
  TORCH_CHECK(vocab >= 1, "logits vocab must be >= 1");

  const int max_depth = validate_ze_mze_common_args(
      draft_tokens,
      positions,
      next_token,
      next_sibling,
      seeds,
      temperatures,
      top_ks,
      top_ps,
      accept_mode,
      out_accept_tokens,
      out_accept_index,
      out_accept_lens,
      out_bonus_tokens,
      bs,
      V,
      dev_idx);

  // Fast path: caller certified every row has 1 <= top_k <= max_top_k <= 256.
  // Extract compact top-K and dispatch to the warp-level top-K ZE/MZE kernel
  // (which enforces both per-row top_ks and per-row top_ps).
  if (max_top_k > 0 && max_top_k <= spec_tree::MAX_ACCEPT_TOPK && max_top_k < vocab) {
    auto topk_out = at::topk(logits, max_top_k, /*dim=*/-1, /*largest=*/true, /*sorted=*/true);
    at::Tensor vals = std::get<0>(topk_out).contiguous();
    at::Tensor ids = std::get<1>(topk_out).to(at::kLong).contiguous();
    ze_mze_tree_accept_topk_cuda(
        vals, ids, draft_tokens, positions, next_token, next_sibling,
        seeds, temperatures, top_ks, top_ps, eos_token_id, accept_mode,
        out_accept_tokens, out_accept_index, out_accept_lens, out_bonus_tokens);
    return;
  }

  // Full-vocab unfiltered path: caller certified no row needs top_k or top_p truncation.
  const spec_tree::ScoreDtype ldt = resolve_score_dtype(logits, "logits");
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  if (max_top_k < 0) {
    C10_CUDA_CHECK(spec_tree::launch_ze_mze_tree_accept_full_logits(
        logits.data_ptr(),
        ldt,
        draft_tokens.data_ptr<int64_t>(),
        positions.data_ptr<int64_t>(),
        next_token.data_ptr<int64_t>(),
        next_sibling.data_ptr<int64_t>(),
        seeds.data_ptr<int64_t>(),
        temperatures.data_ptr<float>(),
        eos_token_id,
        static_cast<spec_tree::AcceptMode>(accept_mode),
        out_accept_tokens.data_ptr<int64_t>(),
        out_accept_index.data_ptr<int64_t>(),
        out_accept_lens.data_ptr<int32_t>(),
        out_bonus_tokens.data_ptr<int64_t>(),
        bs,
        V,
        vocab,
        max_depth,
        stream,
        spec_tree_pdl_enabled()));
    return;
  }

  // Zero-allocation two-step filtered full-vocab path (max_top_k == 0 or > 256):
  // Probes compact K_probe <= 256 (<0.5 MB) to cover >99.9% of default top_p < 1.0,
  // top_k = -1 rows in ~30 us without ever allocating full [bs, V, vocab] sort buffers,
  // falling back per-node to a 0-alloc 4-pass 256-bin IEEE-754 radix filter when needed.
  const int K_probe = std::min(spec_tree::MAX_ACCEPT_TOPK, vocab);
  auto topk_probe = at::topk(logits, K_probe, /*dim=*/-1, /*largest=*/true, /*sorted=*/true);
  at::Tensor probe_vals = std::get<0>(topk_probe).contiguous();
  at::Tensor probe_ids = std::get<1>(topk_probe).to(at::kLong).contiguous();
  at::Tensor node_z_tok =
      at::empty({bs, V}, logits.options().dtype(at::kLong));
  at::Tensor node_edge_ok =
      at::zeros({bs, V}, logits.options().dtype(at::kByte));
  C10_CUDA_CHECK(spec_tree::launch_ze_mze_tree_accept_filtered_full(
      logits.data_ptr(),
      ldt,
      probe_vals.data_ptr(),
      probe_ids.data_ptr<int64_t>(),
      draft_tokens.data_ptr<int64_t>(),
      positions.data_ptr<int64_t>(),
      next_token.data_ptr<int64_t>(),
      next_sibling.data_ptr<int64_t>(),
      seeds.data_ptr<int64_t>(),
      temperatures.data_ptr<float>(),
      top_ks.data_ptr<int32_t>(),
      top_ps.data_ptr<float>(),
      eos_token_id,
      static_cast<spec_tree::AcceptMode>(accept_mode),
      node_z_tok.data_ptr<int64_t>(),
      node_edge_ok.data_ptr<uint8_t>(),
      out_accept_tokens.data_ptr<int64_t>(),
      out_accept_index.data_ptr<int64_t>(),
      out_accept_lens.data_ptr<int32_t>(),
      out_bonus_tokens.data_ptr<int64_t>(),
      bs,
      V,
      vocab,
      K_probe,
      max_depth,
      stream,
      spec_tree_pdl_enabled()));
}

void token_recycling_update_cuda(
    const at::Tensor& prev_tokens,
    const at::Tensor& topk_next_ids,
    at::Tensor& adj_matrix,
    const std::optional<at::Tensor>& adj_keys) {
  const int dev_idx = prev_tokens.get_device();
  const c10::cuda::CUDAGuard device_guard(prev_tokens.device());

  check_cuda_contiguous(prev_tokens, "prev_tokens", dev_idx);
  check_cuda_contiguous(topk_next_ids, "topk_next_ids", dev_idx);
  check_cuda_contiguous(adj_matrix, "adj_matrix", dev_idx);
  TORCH_CHECK(prev_tokens.scalar_type() == at::kLong && prev_tokens.dim() == 1,
              "prev_tokens must be 1D int64 [N]");
  TORCH_CHECK(topk_next_ids.scalar_type() == at::kLong && topk_next_ids.dim() == 2,
              "topk_next_ids must be 2D int64 [N, K_in]");
  TORCH_CHECK(adj_matrix.scalar_type() == at::kInt && adj_matrix.dim() == 2 &&
                  adj_matrix.size(1) == spec_tree::TOKEN_RECYCLE_DEG,
              "adj_matrix must be 2D int32 [num_rows, 8]");
  const int N = static_cast<int>(prev_tokens.size(0));
  TORCH_CHECK(topk_next_ids.size(0) == N, "topk_next_ids row count mismatch");
  const int K_in = static_cast<int>(topk_next_ids.size(1));
  const int num_rows = static_cast<int>(adj_matrix.size(0));
  TORCH_CHECK(num_rows >= 1, "adj_matrix must have >= 1 row");

  int32_t* keys_ptr = nullptr;
  if (adj_keys.has_value()) {
    check_cuda_contiguous(*adj_keys, "adj_keys", dev_idx);
    TORCH_CHECK(adj_keys->scalar_type() == at::kInt && adj_keys->numel() >= num_rows,
                "adj_keys must be int32 [num_rows]");
    keys_ptr = adj_keys->data_ptr<int32_t>();
  }

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  C10_CUDA_CHECK(spec_tree::launch_token_recycling_update(
      prev_tokens.data_ptr<int64_t>(),
      topk_next_ids.data_ptr<int64_t>(),
      adj_matrix.data_ptr<int32_t>(),
      keys_ptr,
      N,
      K_in,
      num_rows,
      stream,
      spec_tree_pdl_enabled()));
}

void token_recycling_draft_linear_chain_cuda(
    const at::Tensor& anchor_ids,
    const at::Tensor& adj_matrix,
    const std::optional<at::Tensor>& adj_keys,
    at::Tensor& out_chain,
    at::Tensor& out_lens) {
  const int dev_idx = anchor_ids.get_device();
  const c10::cuda::CUDAGuard device_guard(anchor_ids.device());

  check_cuda_contiguous(anchor_ids, "anchor_ids", dev_idx);
  check_cuda_contiguous(adj_matrix, "adj_matrix", dev_idx);
  check_cuda_contiguous(out_chain, "out_chain", dev_idx);
  check_cuda_contiguous(out_lens, "out_lens", dev_idx);

  TORCH_CHECK(anchor_ids.dim() == 1 && anchor_ids.scalar_type() == at::kLong,
              "anchor_ids must be 1D int64 [bs]");
  TORCH_CHECK(adj_matrix.dim() == 2 && adj_matrix.scalar_type() == at::kInt &&
                  adj_matrix.size(1) == spec_tree::TOKEN_RECYCLE_DEG,
              "adj_matrix must be int32 [num_rows, 8]");
  TORCH_CHECK(out_chain.dim() == 2 && out_chain.scalar_type() == at::kLong,
              "out_chain must be 2D int64 [bs, max_len]");
  TORCH_CHECK(out_lens.scalar_type() == at::kInt, "out_lens must be int32 [>=bs]");

  const int bs = static_cast<int>(anchor_ids.size(0));
  const int max_len = static_cast<int>(out_chain.size(1));
  const int num_rows = static_cast<int>(adj_matrix.size(0));
  TORCH_CHECK(bs >= 1 && max_len >= 1 && max_len <= 32,
              "Invalid bs/max_len for token_recycling_draft_linear_chain");
  TORCH_CHECK(num_rows >= 1, "adj_matrix must have >= 1 row");
  TORCH_CHECK(out_chain.size(0) >= bs && out_lens.numel() >= bs,
              "out_chain/out_lens batch dimension too small");

  const int32_t* keys_ptr = nullptr;
  if (adj_keys.has_value()) {
    check_cuda_contiguous(*adj_keys, "adj_keys", dev_idx);
    TORCH_CHECK(adj_keys->scalar_type() == at::kInt && adj_keys->numel() >= num_rows,
                "adj_keys must be int32 [num_rows]");
    keys_ptr = adj_keys->data_ptr<int32_t>();
  }

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  C10_CUDA_CHECK(spec_tree::launch_token_recycling_draft_linear_chain(
      anchor_ids.data_ptr<int64_t>(),
      adj_matrix.data_ptr<int32_t>(),
      keys_ptr,
      out_chain.data_ptr<int64_t>(),
      out_lens.data_ptr<int32_t>(),
      bs,
      num_rows,
      max_len,
      stream,
      spec_tree_pdl_enabled()));
}

void token_recycling_draft_tree_cuda(
    const at::Tensor& anchor_ids,
    const at::Tensor& prefix_lens,
    const at::Tensor& adj_matrix,
    const std::optional<at::Tensor>& adj_keys,
    const std::optional<at::Tensor>& ff_tokens,
    const std::optional<at::Tensor>& ff_lens,
    const std::optional<at::Tensor>& suffix_tokens,
    const std::optional<at::Tensor>& suffix_lens,
    at::Tensor& out_draft_tokens,
    at::Tensor& out_positions,
    at::Tensor& out_ret_index,
    at::Tensor& out_next_token,
    at::Tensor& out_next_sibling,
    at::Tensor& out_local_mask,
    at::Tensor& out_valid_nodes) {
  const int dev_idx = anchor_ids.get_device();
  const c10::cuda::CUDAGuard device_guard(anchor_ids.device());

  check_cuda_contiguous(anchor_ids, "anchor_ids", dev_idx);
  check_cuda_contiguous(prefix_lens, "prefix_lens", dev_idx);
  check_cuda_contiguous(adj_matrix, "adj_matrix", dev_idx);
  check_cuda_contiguous(out_draft_tokens, "out_draft_tokens", dev_idx);
  check_cuda_contiguous(out_positions, "out_positions", dev_idx);
  check_cuda_contiguous(out_ret_index, "out_ret_index", dev_idx);
  check_cuda_contiguous(out_next_token, "out_next_token", dev_idx);
  check_cuda_contiguous(out_next_sibling, "out_next_sibling", dev_idx);
  check_cuda_contiguous(out_local_mask, "out_local_mask", dev_idx);
  check_cuda_contiguous(out_valid_nodes, "out_valid_nodes", dev_idx);

  TORCH_CHECK(anchor_ids.dim() == 1 && anchor_ids.scalar_type() == at::kLong,
              "anchor_ids must be 1D int64");
  TORCH_CHECK(prefix_lens.scalar_type() == at::kLong, "prefix_lens must be int64");
  TORCH_CHECK(out_draft_tokens.dim() == 2 && out_draft_tokens.scalar_type() == at::kLong,
              "out_draft_tokens must be 2D int64 [>=bs, V]");
  const int bs = static_cast<int>(anchor_ids.size(0));
  const int V = static_cast<int>(out_draft_tokens.size(1));
  const int num_rows = static_cast<int>(adj_matrix.size(0));
  TORCH_CHECK(bs >= 1 && V >= 2 && V <= spec_tree::MAX_V, "Invalid bs/V");
  TORCH_CHECK(prefix_lens.numel() >= bs, "prefix_lens must have at least bs elements");
  TORCH_CHECK(adj_matrix.scalar_type() == at::kInt && adj_matrix.dim() == 2 &&
                  adj_matrix.size(1) == spec_tree::TOKEN_RECYCLE_DEG && num_rows >= 1,
              "adj_matrix must be int32 [>=1, 8]");
  TORCH_CHECK(out_draft_tokens.size(0) >= bs &&
                  out_positions.dim() == 2 && out_positions.size(0) >= bs && out_positions.size(1) == V &&
                  out_positions.scalar_type() == at::kLong &&
                  out_ret_index.dim() == 2 && out_ret_index.size(0) >= bs && out_ret_index.size(1) == V &&
                  out_ret_index.scalar_type() == at::kLong &&
                  out_next_token.dim() == 2 && out_next_token.size(0) >= bs && out_next_token.size(1) == V &&
                  out_next_token.scalar_type() == at::kLong &&
                  out_next_sibling.dim() == 2 && out_next_sibling.size(0) >= bs && out_next_sibling.size(1) == V &&
                  out_next_sibling.scalar_type() == at::kLong,
              "output tree tensors must be int64 [>=bs, V]");
  TORCH_CHECK(out_local_mask.dim() == 3 && out_local_mask.size(0) >= bs &&
                  out_local_mask.size(1) == V && out_local_mask.size(2) == V &&
                  out_local_mask.scalar_type() == at::kBool,
              "out_local_mask must be bool [>=bs, V, V]");
  TORCH_CHECK(out_valid_nodes.scalar_type() == at::kInt && out_valid_nodes.numel() >= bs,
              "out_valid_nodes must be int32 [>=bs]");

  const int32_t* keys_ptr = nullptr;
  if (adj_keys.has_value()) {
    check_cuda_contiguous(*adj_keys, "adj_keys", dev_idx);
    TORCH_CHECK(adj_keys->scalar_type() == at::kInt && adj_keys->numel() >= num_rows,
                "adj_keys must be int32 [num_rows]");
    keys_ptr = adj_keys->data_ptr<int32_t>();
  }
  const int64_t* ff_tok_ptr = nullptr;
  const int32_t* ff_len_ptr = nullptr;
  if (ff_tokens.has_value() && ff_lens.has_value()) {
    check_cuda_contiguous(*ff_tokens, "ff_tokens", dev_idx);
    check_cuda_contiguous(*ff_lens, "ff_lens", dev_idx);
    TORCH_CHECK(ff_tokens->scalar_type() == at::kLong && ff_tokens->dim() == 2 &&
                    ff_tokens->size(0) >= bs && ff_tokens->size(1) == V - 1,
                "ff_tokens must be int64 [>=bs, V - 1]");
    TORCH_CHECK(ff_lens->scalar_type() == at::kInt && ff_lens->numel() >= bs,
                "ff_lens must be int32 [>=bs]");
    ff_tok_ptr = ff_tokens->data_ptr<int64_t>();
    ff_len_ptr = ff_lens->data_ptr<int32_t>();
  }
  const int64_t* suf_tok_ptr = nullptr;
  const int32_t* suf_len_ptr = nullptr;
  if (suffix_tokens.has_value() && suffix_lens.has_value()) {
    check_cuda_contiguous(*suffix_tokens, "suffix_tokens", dev_idx);
    check_cuda_contiguous(*suffix_lens, "suffix_lens", dev_idx);
    TORCH_CHECK(suffix_tokens->scalar_type() == at::kLong && suffix_tokens->dim() == 2 &&
                    suffix_tokens->size(0) >= bs && suffix_tokens->size(1) == V - 1,
                "suffix_tokens must be int64 [>=bs, V - 1]");
    TORCH_CHECK(suffix_lens->scalar_type() == at::kInt && suffix_lens->numel() >= bs,
                "suffix_lens must be int32 [>=bs]");
    suf_tok_ptr = suffix_tokens->data_ptr<int64_t>();
    suf_len_ptr = suffix_lens->data_ptr<int32_t>();
  }

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  C10_CUDA_CHECK(spec_tree::launch_token_recycling_draft_tree(
      anchor_ids.data_ptr<int64_t>(),
      prefix_lens.data_ptr<int64_t>(),
      adj_matrix.data_ptr<int32_t>(),
      keys_ptr,
      ff_tok_ptr,
      ff_len_ptr,
      suf_tok_ptr,
      suf_len_ptr,
      out_draft_tokens.data_ptr<int64_t>(),
      out_positions.data_ptr<int64_t>(),
      out_ret_index.data_ptr<int64_t>(),
      out_next_token.data_ptr<int64_t>(),
      out_next_sibling.data_ptr<int64_t>(),
      out_local_mask.data_ptr<bool>(),
      out_valid_nodes.data_ptr<int32_t>(),
      bs,
      num_rows,
      V,
      stream,
      spec_tree_pdl_enabled()));
}

}  // namespace
}  // namespace blackwell_nvfp4

TORCH_LIBRARY_FRAGMENT(blackwell_nvfp4, m) {
  m.def(
      "extract_dflash_tree_v3("
      "Tensor anchor_ids, Tensor? candidate_ids, Tensor? scores, "
      "Tensor? unary_lse, Tensor? ff_tokens, Tensor? ff_lens, "
      "Tensor suffix_tokens, Tensor suffix_lens, Tensor prefix_lens, "
      "Tensor tau_sel, Tensor spine_thresh, "
      "Tensor? seeds, Tensor? temperatures, Tensor? ze_beta, int score_mode, "
      "Tensor(a!) out_draft_tokens, Tensor(b!) out_positions, "
      "Tensor(c!) out_ret_index, Tensor(d!) out_next_token, "
      "Tensor(e!) out_next_sibling, Tensor(f!) out_local_mask) -> ()");
  m.def(
      "ze_mze_tree_accept_topk("
      "Tensor topk_vals, Tensor topk_ids, Tensor draft_tokens, Tensor positions, "
      "Tensor next_token, Tensor next_sibling, Tensor seeds, Tensor temperatures, "
      "Tensor top_ks, Tensor top_ps, int eos_token_id, int accept_mode, "
      "Tensor(a!) out_accept_tokens, Tensor(b!) out_accept_index, "
      "Tensor(c!) out_accept_lens, Tensor(d!) out_bonus_tokens) -> ()");
  m.def(
      "ze_mze_tree_accept("
      "Tensor logits, Tensor draft_tokens, Tensor positions, "
      "Tensor next_token, Tensor next_sibling, Tensor seeds, Tensor temperatures, "
      "Tensor top_ks, Tensor top_ps, int max_top_k, int eos_token_id, int accept_mode, "
      "Tensor(a!) out_accept_tokens, Tensor(b!) out_accept_index, "
      "Tensor(c!) out_accept_lens, Tensor(d!) out_bonus_tokens) -> ()");
  m.def(
      "token_recycling_update("
      "Tensor prev_tokens, Tensor topk_next_ids, "
      "Tensor(a!) adj_matrix, Tensor(b!)? adj_keys) -> ()");
  m.def(
      "token_recycling_draft_linear_chain("
      "Tensor anchor_ids, Tensor adj_matrix, Tensor? adj_keys, "
      "Tensor(a!) out_chain, Tensor(b!) out_lens) -> ()");
  m.def(
      "token_recycling_draft_tree("
      "Tensor anchor_ids, Tensor prefix_lens, Tensor adj_matrix, Tensor? adj_keys, "
      "Tensor? ff_tokens, Tensor? ff_lens, Tensor? suffix_tokens, Tensor? suffix_lens, "
      "Tensor(a!) out_draft_tokens, Tensor(b!) out_positions, "
      "Tensor(c!) out_ret_index, Tensor(d!) out_next_token, "
      "Tensor(e!) out_next_sibling, Tensor(f!) out_local_mask, "
      "Tensor(g!) out_valid_nodes) -> ()");
}

TORCH_LIBRARY_IMPL(blackwell_nvfp4, CUDA, m) {
  m.impl("extract_dflash_tree", &blackwell_nvfp4::extract_dflash_tree_cuda);
  m.impl("extract_dflash_tree_v3", &blackwell_nvfp4::extract_dflash_tree_v3_cuda);
  m.impl("ze_mze_tree_accept_topk", &blackwell_nvfp4::ze_mze_tree_accept_topk_cuda);
  m.impl("ze_mze_tree_accept", &blackwell_nvfp4::ze_mze_tree_accept_cuda);
  m.impl("token_recycling_update", &blackwell_nvfp4::token_recycling_update_cuda);
  m.impl("token_recycling_draft_linear_chain",
         &blackwell_nvfp4::token_recycling_draft_linear_chain_cuda);
  m.impl("token_recycling_draft_tree", &blackwell_nvfp4::token_recycling_draft_tree_cuda);
}
