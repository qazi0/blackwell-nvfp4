// PyTorch CUDA bindings for the GPU DFlash-2 best-first tree extractor.

#include "../kernels/sm120_dflash_tree.cuh"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <optional>
#include <torch/library.h>

namespace blackwell_nvfp4 {
namespace {

inline void check_cuda_contiguous(const at::Tensor& t, const char* name, int dev_idx) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(t.get_device() == dev_idx, name, " must be on the same CUDA device");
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
    if (scores->scalar_type() == at::kFloat) {
      score_dtype = spec_tree::ScoreDtype::kFloat32;
    } else if (scores->scalar_type() == at::kBFloat16) {
      score_dtype = spec_tree::ScoreDtype::kBFloat16;
    } else if (scores->scalar_type() == at::kHalf) {
      score_dtype = spec_tree::ScoreDtype::kFloat16;
    } else {
      TORCH_CHECK(false, "scores dtype must be float32, bfloat16, or float16");
    }
    scores_ptr = scores->data_ptr();
  }

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  C10_CUDA_CHECK(spec_tree::launch_extract_dflash_tree(
      anchor_ids.data_ptr<int64_t>(),
      cand_ptr,
      scores_ptr,
      score_dtype,
      suffix_tokens.data_ptr<int64_t>(),
      suffix_lens.data_ptr<int32_t>(),
      prefix_lens.data_ptr<int64_t>(),
      tau_sel.data_ptr<float>(),
      spine_thresh.data_ptr<float>(),
      out_draft_tokens.data_ptr<int64_t>(),
      out_positions.data_ptr<int64_t>(),
      out_ret_index.data_ptr<int64_t>(),
      out_next_token.data_ptr<int64_t>(),
      out_next_sibling.data_ptr<int64_t>(),
      out_local_mask.data_ptr<bool>(),
      bs,
      gamma,
      V,
      stream));
}

}  // namespace
}  // namespace blackwell_nvfp4

TORCH_LIBRARY_IMPL(blackwell_nvfp4, CUDA, m) {
  m.impl("extract_dflash_tree", &blackwell_nvfp4::extract_dflash_tree_cuda);
}
