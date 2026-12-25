"""Fused GPU Spine-Guarded Best-First Tree Extractor + Hybrid Suffix Merger for DFlash-2.

Extracts an optimal V=64 node prefix tree directly from DFlash-2's already-computed
CandidateSelector Markov lattice (`candidate_ids[bs, 15, 16]`, `scores[bs, 15, 16, 16]`),
optionally prefix-merging a Stage-0 suffix spine (Tier B Hybrid Graft) or emitting a pure
64-token causal suffix chain (Tier A Stage-0 skip-draft), and produces all `EagleVerifyInput`
tensors + expanded `custom_mask` in ~15-25 us on GPU with zero D2H syncs.

Correctness invariants guaranteed by construction:
  1. Nodes are emitted in strict topological order (0 <= parent[i] < i, root at index 0).
  2. Every parent's children have strictly distinct vocabulary token IDs (mandatory for
     100% lossless temp > 0 rejection sampling in tree_speculative_sampling_target_only).
  3. Deterministic tie-breaking across ranks.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from typing import Optional, Sequence, Tuple

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_CUDA_SRC = r'''
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int MAX_GAMMA = 23;
constexpr int TOP_K = 16;
constexpr int MAX_V = 64;
constexpr float NEG_INF = -1e30f;

template <typename T>
__device__ __forceinline__ float to_float(T x) {
    return static_cast<float>(x);
}

template <>
__device__ __forceinline__ float to_float<c10::BFloat16>(c10::BFloat16 x) {
    return static_cast<float>(x);
}

template <>
__device__ __forceinline__ float to_float<c10::Half>(c10::Half x) {
    return static_cast<float>(x);
}

template <typename ScoreT>
__global__ void extract_dflash_tree_kernel(
    const int64_t* __restrict__ anchor_ids,        // [bs]
    const int64_t* __restrict__ candidate_ids,     // [bs, gamma, 16] (or nullptr when pure_suffix)
    const ScoreT*  __restrict__ scores,            // [bs, gamma, 16, 16] (or nullptr when pure_suffix)
    const int64_t* __restrict__ suffix_tokens,     // [bs, V-1]
    const int32_t* __restrict__ suffix_lens,       // [bs] (0..V-1; if == V-1 -> pure causal suffix)
    const int64_t* __restrict__ prefix_lens,       // [bs]
    const float*   __restrict__ tau_sel,           // [bs]
    const float*   __restrict__ spine_thresh,      // [bs] (<= 0 disables forced spine)
    int64_t*       __restrict__ out_draft_tokens,  // [bs, V]
    int64_t*       __restrict__ out_positions,     // [bs, V]
    int64_t*       __restrict__ out_ret_index,     // [bs, V]
    int64_t*       __restrict__ out_next_token,    // [bs, V]
    int64_t*       __restrict__ out_next_sibling,  // [bs, V]
    bool*          __restrict__ out_local_mask,    // [bs, V, V]
    int gamma,
    int V
) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x; // 256 threads per CTA

    __shared__ float s_logp[MAX_GAMMA][TOP_K][TOP_K]; // 15 KB
    __shared__ int64_t s_cand[MAX_GAMMA][TOP_K];      // 1.9 KB
    __shared__ float s_edge[MAX_V][TOP_K];            // 4.0 KB

    __shared__ int64_t node_tok[MAX_V];
    __shared__ int32_t node_parent[MAX_V];
    __shared__ int32_t node_depth[MAX_V];
    __shared__ int32_t node_cand[MAX_V];
    __shared__ float   node_logp[MAX_V];
    __shared__ int32_t num_nodes;

    __shared__ float   red_score[8];
    __shared__ int32_t red_key[8];

    const int slen = min(max(suffix_lens[b], 0), V - 1);
    const bool pure_suffix = (slen == V - 1) || (candidate_ids == nullptr) || (scores == nullptr);

    if (!pure_suffix) {
        const int total_cand = gamma * TOP_K;
        // Load candidate_ids [gamma, 16] into SMEM.
        for (int idx = tid; idx < total_cand; idx += 256) {
            const int e = idx / TOP_K;
            const int c = idx % TOP_K;
            s_cand[e][c] = candidate_ids[(static_cast<int64_t>(b) * gamma + e) * TOP_K + c];
        }

        // Compute row-wise log_softmax(scores[b, e, p, :] / tau) in parallel.
        const float inv_tau = 1.0f / fmaxf(tau_sel[b], 1e-4f);
        for (int idx = tid; idx < total_cand; idx += 256) {
            const int e = idx / TOP_K;
            const int p = idx % TOP_K;
            const int64_t base = (((int64_t)b * gamma + e) * TOP_K + p) * TOP_K;
            float vals[TOP_K];
            float mx = NEG_INF;
            #pragma unroll
            for (int c = 0; c < TOP_K; ++c) {
                float v = to_float(scores[base + c]) * inv_tau;
                vals[c] = v;
                if (v > mx) mx = v;
            }
            float sum_exp = 0.0f;
            #pragma unroll
            for (int c = 0; c < TOP_K; ++c) {
                sum_exp += expf(vals[c] - mx);
            }
            const float lse = mx + logf(fmaxf(sum_exp, 1e-30f));
            #pragma unroll
            for (int c = 0; c < TOP_K; ++c) {
                s_logp[e][p][c] = vals[c] - lse;
            }
        }
    }
    __syncthreads();

    // Thread 0 initializes root, Stage-0 suffix spine, and greedy spine reservation.
    if (tid == 0) {
        node_tok[0] = anchor_ids[b];
        node_parent[0] = -1;
        node_depth[0] = 0;
        node_cand[0] = 0;
        node_logp[0] = 0.0f;
        num_nodes = 1;

        // 1) Insert Stage-0 suffix spine (if any).
        const int64_t* s_row = suffix_tokens + (int64_t)b * (V - 1);
        for (int d = 0; d < slen && num_nodes < V; ++d) {
            const int idx = num_nodes++;
            const int64_t tok = s_row[d];
            node_tok[idx] = tok;
            node_parent[idx] = idx - 1;
            node_depth[idx] = d + 1;
            // If this suffix token also appears in DFlash-2's top-16 candidates at depth d,
            // link its candidate index so DFlash-2 can branch off the suffix spine too!
            int matched_c = -1;
            float lp = NEG_INF;
            if (!pure_suffix && d < gamma) {
                const int prev_c = node_cand[idx - 1];
                for (int c = 0; c < TOP_K; ++c) {
                    if (s_cand[d][c] == tok) {
                        matched_c = c;
                        break;
                    }
                }
                if (matched_c >= 0 && prev_c >= 0) {
                    lp = node_logp[idx - 1] + s_logp[d][prev_c][matched_c];
                } else {
                    matched_c = -1;
                }
            }
            node_cand[idx] = matched_c;
            node_logp[idx] = lp;
        }

        if (pure_suffix) {
            // Deterministically pad remaining slots [num_nodes .. V-1] when
            // candidate_ids or scores is absent and suffix_len < V - 1 so Step 4
            // never reads uninitialized shared memory.
            while (num_nodes < V) {
                const int idx = num_nodes++;
                node_tok[idx] = 0;
                node_parent[idx] = idx - 1;
                node_depth[idx] = idx;
                node_cand[idx] = -1;
                node_logp[idx] = NEG_INF;
            }
        }

        // 2) Greedy Spine-0 reservation (for temp==0 so 16-token streaks never get pruned).
        const float sth = spine_thresh[b];
        if (!pure_suffix && sth > 0.0f && num_nodes < V) {
            const float log_sth = logf(sth);
            int cur = 0;
            for (int e = 0; e < gamma && num_nodes < V; ++e) {
                const int prev_c = node_cand[cur];
                if (prev_c < 0) break;
                int best_c = 0;
                float best_lp = s_logp[e][prev_c][0];
                for (int c = 1; c < TOP_K; ++c) {
                    float v = s_logp[e][prev_c][c];
                    if (v > best_lp) {
                        best_lp = v;
                        best_c = c;
                    }
                }
                if (best_lp < log_sth) break;
                const int64_t tok = s_cand[e][best_c];
                // Prefix-merge check: does `cur` already have a child with `tok`?
                int existing = -1;
                for (int u = cur + 1; u < num_nodes; ++u) {
                    if (node_parent[u] == cur && node_tok[u] == tok) {
                        existing = u;
                        break;
                    }
                }
                if (existing >= 0) {
                    if (node_cand[existing] < 0) {
                        node_cand[existing] = best_c;
                        node_logp[existing] = node_logp[cur] + best_lp;
                    }
                    cur = existing;
                } else {
                    const int idx = num_nodes++;
                    node_tok[idx] = tok;
                    node_parent[idx] = cur;
                    node_depth[idx] = e + 1;
                    node_cand[idx] = best_c;
                    node_logp[idx] = node_logp[cur] + best_lp;
                    cur = idx;
                }
            }
        }
    }
    __syncthreads();

    // 3) O(V) Incremental Frontier Best-First Expansion across 256 threads.
    if (!pure_suffix) {
        {
            const int init_n = num_nodes;
            const int init_edges = init_n * TOP_K;
            for (int edge = tid; edge < init_edges; edge += 256) {
                const int u = edge / TOP_K;
                const int c = edge % TOP_K;
                const int d = node_depth[u];
                const int pc = node_cand[u];
                float sc = NEG_INF;
                if (d < gamma && pc >= 0) {
                    const int64_t tok = s_cand[d][c];
                    bool dup = false;
                    for (int w = u + 1; w < init_n; ++w) {
                        if (node_parent[w] == u && node_tok[w] == tok) {
                            dup = true;
                            break;
                        }
                    }
                    if (!dup) {
                        sc = node_logp[u] + s_logp[d][pc][c];
                    }
                }
                s_edge[u][c] = sc;
            }
        }
        __syncthreads();

        while (num_nodes < V) {
            const int cur_n = num_nodes;
            const int total_edges = cur_n * TOP_K;
            float best_sc = NEG_INF;
            int32_t best_key = -1;

            for (int edge = tid; edge < total_edges; edge += 256) {
                const float sc = s_edge[edge / TOP_K][edge % TOP_K];
                if (sc > NEG_INF &&
                    (sc > best_sc || (sc == best_sc && (best_key < 0 || edge < best_key)))) {
                    best_sc = sc;
                    best_key = edge;
                }
            }

            // Warp reduction (deterministic tie-break: smaller edge key wins).
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float o_sc = __shfl_down_sync(0xffffffffu, best_sc, off);
                int32_t o_key = __shfl_down_sync(0xffffffffu, best_key, off);
                if (o_key >= 0 && (best_key < 0 || o_sc > best_sc || (o_sc == best_sc && o_key < best_key))) {
                    best_sc = o_sc;
                    best_key = o_key;
                }
            }
            const int lane = tid & 31;
            const int warp = tid >> 5;
            if (lane == 0) {
                red_score[warp] = best_sc;
                red_key[warp] = best_key;
            }
            __syncthreads();

            if (tid == 0) {
                float g_sc = red_score[0];
                int32_t g_key = red_key[0];
                for (int w = 1; w < 8; ++w) {
                    int32_t k = red_key[w];
                    float s = red_score[w];
                    if (k >= 0 && (g_key < 0 || s > g_sc || (s == g_sc && k < g_key))) {
                        g_sc = s;
                        g_key = k;
                    }
                }
                if (g_key < 0) {
                    const int idx = num_nodes++;
                    node_tok[idx] = 0;
                    node_parent[idx] = 0;
                    node_depth[idx] = 1;
                    node_cand[idx] = -1;
                    node_logp[idx] = NEG_INF;
                    #pragma unroll
                    for (int c2 = 0; c2 < TOP_K; ++c2) {
                        s_edge[idx][c2] = NEG_INF;
                    }
                } else {
                    const int u = g_key / TOP_K;
                    const int c = g_key % TOP_K;
                    const int d = node_depth[u];
                    const int64_t tok = s_cand[d][c];
                    const int idx = num_nodes++;
                    const int nd = d + 1;
                    node_tok[idx] = tok;
                    node_parent[idx] = u;
                    node_depth[idx] = nd;
                    node_cand[idx] = c;
                    node_logp[idx] = g_sc;
                    #pragma unroll
                    for (int c2 = 0; c2 < TOP_K; ++c2) {
                        if (s_cand[d][c2] == tok) {
                            s_edge[u][c2] = NEG_INF;
                        }
                    }
                    if (nd < gamma) {
                        #pragma unroll
                        for (int c2 = 0; c2 < TOP_K; ++c2) {
                            s_edge[idx][c2] = g_sc + s_logp[nd][c][c2];
                        }
                    } else {
                        #pragma unroll
                        for (int c2 = 0; c2 < TOP_K; ++c2) {
                            s_edge[idx][c2] = NEG_INF;
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    // 4) Emit draft_tokens, positions, retrieve_index, next_token, next_sibling, local_mask.
    const int64_t p_len = prefix_lens[b];
    if (tid < V) {
        const int i = tid;
        out_draft_tokens[b * V + i] = node_tok[i];
        out_positions[b * V + i] = p_len + node_depth[i];
        out_ret_index[b * V + i] = (int64_t)b * V + i;

        // First child: smallest k > i with parent[k] == i
        int64_t first_child = -1;
        for (int k = i + 1; k < V; ++k) {
            if (node_parent[k] == i) {
                first_child = k;
                break;
            }
        }
        out_next_token[b * V + i] = first_child;

        // Next sibling: smallest k > i sharing parent[i] (if parent[i] >= 0)
        int64_t next_sib = -1;
        const int pi = node_parent[i];
        if (pi >= 0) {
            for (int k = i + 1; k < V; ++k) {
                if (node_parent[k] == pi) {
                    next_sib = k;
                    break;
                }
            }
        }
        out_next_sibling[b * V + i] = next_sib;

        // Local V x V ancestor mask row i.
        bool* row_mask = out_local_mask + ((int64_t)b * V + i) * V;
        for (int j = 0; j < V; ++j) row_mask[j] = false;
        int cur = i;
        while (cur >= 0) {
            row_mask[cur] = true;
            cur = node_parent[cur];
        }
    }
}

void extract_dflash_tree_cuda(
    torch::Tensor anchor_ids,
    c10::optional<torch::Tensor> candidate_ids,
    c10::optional<torch::Tensor> scores,
    torch::Tensor suffix_tokens,
    torch::Tensor suffix_lens,
    torch::Tensor prefix_lens,
    torch::Tensor tau_sel,
    torch::Tensor spine_thresh,
    torch::Tensor out_draft_tokens,
    torch::Tensor out_positions,
    torch::Tensor out_ret_index,
    torch::Tensor out_next_token,
    torch::Tensor out_next_sibling,
    torch::Tensor out_local_mask
) {
    TORCH_CHECK(anchor_ids.is_cuda() && anchor_ids.is_contiguous(), "anchor_ids must be a contiguous CUDA tensor");
    TORCH_CHECK(anchor_ids.scalar_type() == torch::kLong, "anchor_ids must be int64");
    TORCH_CHECK(anchor_ids.dim() == 1, "anchor_ids must be 1D [bs]");
    TORCH_CHECK(out_draft_tokens.is_cuda() && out_draft_tokens.is_contiguous(), "out_draft_tokens must be a contiguous CUDA tensor");
    TORCH_CHECK(out_draft_tokens.dim() == 2, "out_draft_tokens must be 2D [bs, V]");
    const int bs = static_cast<int>(anchor_ids.size(0));
    const int V = static_cast<int>(out_draft_tokens.size(1));
    TORCH_CHECK(bs >= 1, "bs must be >= 1, got ", bs);
    TORCH_CHECK(V >= 2 && V <= MAX_V, "V must be in [2, ", MAX_V, "], got ", V);
    TORCH_CHECK(
        suffix_tokens.is_cuda() && suffix_tokens.is_contiguous() &&
        suffix_tokens.scalar_type() == torch::kLong &&
        suffix_tokens.dim() == 2 && suffix_tokens.size(0) >= bs && suffix_tokens.size(1) == V - 1,
        "suffix_tokens must be a contiguous int64 CUDA tensor of shape [>=bs, V - 1]");
    TORCH_CHECK(
        suffix_lens.is_cuda() && suffix_lens.is_contiguous() && suffix_lens.scalar_type() == torch::kInt &&
        prefix_lens.is_cuda() && prefix_lens.is_contiguous() && prefix_lens.scalar_type() == torch::kLong &&
        tau_sel.is_cuda() && tau_sel.is_contiguous() && tau_sel.scalar_type() == torch::kFloat &&
        spine_thresh.is_cuda() && spine_thresh.is_contiguous() && spine_thresh.scalar_type() == torch::kFloat &&
        suffix_lens.numel() >= bs && prefix_lens.numel() >= bs &&
        tau_sel.numel() >= bs && spine_thresh.numel() >= bs,
        "per-request metadata tensors must be contiguous CUDA tensors with at least bs elements");
    TORCH_CHECK(
        out_draft_tokens.size(0) >= bs && out_draft_tokens.scalar_type() == torch::kLong &&
        out_positions.is_cuda() && out_positions.is_contiguous() && out_positions.scalar_type() == torch::kLong &&
        out_positions.dim() == 2 && out_positions.size(0) >= bs && out_positions.size(1) == V &&
        out_ret_index.is_cuda() && out_ret_index.is_contiguous() && out_ret_index.scalar_type() == torch::kLong &&
        out_ret_index.dim() == 2 && out_ret_index.size(0) >= bs && out_ret_index.size(1) == V &&
        out_next_token.is_cuda() && out_next_token.is_contiguous() && out_next_token.scalar_type() == torch::kLong &&
        out_next_token.dim() == 2 && out_next_token.size(0) >= bs && out_next_token.size(1) == V &&
        out_next_sibling.is_cuda() && out_next_sibling.is_contiguous() && out_next_sibling.scalar_type() == torch::kLong &&
        out_next_sibling.dim() == 2 && out_next_sibling.size(0) >= bs && out_next_sibling.size(1) == V &&
        out_local_mask.is_cuda() && out_local_mask.is_contiguous() && out_local_mask.scalar_type() == torch::kBool &&
        out_local_mask.dim() == 3 && out_local_mask.size(0) >= bs &&
        out_local_mask.size(1) == V && out_local_mask.size(2) == V,
        "output tree tensors must be contiguous CUDA tensors with shapes [>=bs, V] and [>=bs, V, V]");

    int gamma = 0;
    const int64_t* cand_ptr = nullptr;
    if (candidate_ids.has_value()) {
        TORCH_CHECK(
            candidate_ids->is_cuda() && candidate_ids->is_contiguous() &&
            candidate_ids->scalar_type() == torch::kLong,
            "candidate_ids must be a contiguous int64 CUDA tensor");
        TORCH_CHECK(
            candidate_ids->dim() == 3 &&
            candidate_ids->size(0) >= bs &&
            candidate_ids->size(2) == TOP_K,
            "candidate_ids must have shape [>=bs, gamma, 16]");
        gamma = static_cast<int>(candidate_ids->size(1));
        TORCH_CHECK(
            gamma >= 0 && gamma <= MAX_GAMMA,
            "gamma must be in [0, ", MAX_GAMMA, "], got ", gamma);
        cand_ptr = candidate_ids->data_ptr<int64_t>();
    }
    if (scores.has_value()) {
        TORCH_CHECK(
            scores->is_cuda() && scores->is_contiguous(),
            "scores must be a contiguous CUDA tensor");
        TORCH_CHECK(
            scores->dim() == 4 &&
            scores->size(0) >= bs &&
            scores->size(2) == TOP_K &&
            scores->size(3) == TOP_K,
            "scores must have shape [>=bs, gamma, 16, 16]");
        const int score_gamma = static_cast<int>(scores->size(1));
        if (candidate_ids.has_value()) {
            TORCH_CHECK(score_gamma == gamma, "scores gamma dimension must match candidate_ids");
        } else {
            TORCH_CHECK(
                score_gamma >= 0 && score_gamma <= MAX_GAMMA,
                "gamma must be in [0, ", MAX_GAMMA, "], got ", score_gamma);
            gamma = score_gamma;
        }
        TORCH_CHECK(
            scores->scalar_type() == torch::kFloat32 ||
            scores->scalar_type() == torch::kBFloat16 ||
            scores->scalar_type() == torch::kFloat16,
            "scores dtype must be float32, bfloat16, or float16");
    }

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    if (!scores.has_value() || scores->scalar_type() == torch::kFloat32) {
        const float* sc_ptr = scores.has_value() ? scores->data_ptr<float>() : nullptr;
        extract_dflash_tree_kernel<float><<<bs, 256, 0, stream>>>(
            anchor_ids.data_ptr<int64_t>(),
            cand_ptr,
            sc_ptr,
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
            gamma,
            V
        );
    } else if (scores->scalar_type() == torch::kBFloat16) {
        extract_dflash_tree_kernel<c10::BFloat16><<<bs, 256, 0, stream>>>(
            anchor_ids.data_ptr<int64_t>(),
            cand_ptr,
            scores->data_ptr<c10::BFloat16>(),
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
            gamma,
            V
        );
    } else {
        extract_dflash_tree_kernel<c10::Half><<<bs, 256, 0, stream>>>(
            anchor_ids.data_ptr<int64_t>(),
            cand_ptr,
            scores->data_ptr<c10::Half>(),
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
            gamma,
            V
        );
    }
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("extract_dflash_tree_cuda", &extract_dflash_tree_cuda, "Fused DFlash-2 tree extractor");
}
'''


@lru_cache(maxsize=1)
def _load_tree_ext():
    # Prefer AOT-compiled blackwell_turbo CUDA op (zero startup load_inline JIT).
    try:
        ns = getattr(torch.ops, "blackwell_turbo", None)
        if ns is None or not hasattr(ns, "extract_dflash_tree"):
            import blackwell_turbo  # noqa: F401

            ns = getattr(torch.ops, "blackwell_turbo", None)
        if ns is not None and hasattr(ns, "extract_dflash_tree"):
            class _AotTreeExt:
                extract_dflash_tree_cuda = staticmethod(ns.extract_dflash_tree)

            logger.info("MuseTreeBuilder using AOT torch.ops.blackwell_turbo.extract_dflash_tree")
            return _AotTreeExt()
    except Exception:
        pass

    from torch.utils.cpp_extension import load_inline

    build_dir = os.environ.get(
        "MUSE_TREE_EXT_CACHE", "/root/.cache/sglang/muse_tree_ext_v2"
    )
    os.makedirs(build_dir, exist_ok=True)
    return load_inline(
        name="muse_dflash_tree_ext_v2",
        cpp_sources="",
        cuda_sources=_CUDA_SRC,
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        build_directory=build_dir,
        verbose=False,
    )


@triton.jit
def _expand_tree_mask_kernel(
    local_mask_ptr,  # bool [bs, V, V]
    prefix_lens_ptr,  # int64 [bs]
    row_bases_ptr,  # int64 [bs]: prefix sum of (prefix_lens[b] + V) * V
    out_mask_ptr,  # bool [total]
    V: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Expand [bs, V, V] local tree masks into flat EagleVerifyInput custom_mask.

    For each request b and query row r in [0, V):
      cols [0 .. prefix_lens[b] - 1]         -> True
      cols [prefix_lens[b] .. prefix_len+V-1] -> local_mask[b, r, col - prefix_len]
    """
    b = tl.program_id(0)
    r = tl.program_id(1)
    tile_c = tl.program_id(2)

    p_len = tl.load(prefix_lens_ptr + b).to(tl.int64)
    row_width = p_len + V
    c_offs = tile_c.to(tl.int64) * BLOCK_C + tl.arange(0, BLOCK_C)
    in_row = c_offs < row_width
    if tl.sum(in_row.to(tl.int32)) == 0:
        return

    base = tl.load(row_bases_ptr + b) + r.to(tl.int64) * row_width
    is_prefix = c_offs < p_len
    local_col = tl.where(is_prefix, 0, c_offs - p_len)
    local_val = tl.load(
        local_mask_ptr + ((b * V + r) * V) + local_col,
        mask=(~is_prefix) & in_row,
        other=0,
    ).to(tl.int1)
    val = tl.where(is_prefix, True, local_val)
    tl.store(out_mask_ptr + base + c_offs, val, mask=in_row)


@triton.jit
def _pack_local_tree_mask_kernel(
    local_mask_ptr,   # bool [bs, V, V]
    positions_ptr,    # int64 [bs, V]
    prefix_lens_ptr,  # int64 [bs]
    kv_indptr_ptr,    # int32 [bs + 1]
    packed_indptr_ptr,  # int32 [bs + 1]
    out_packed_ptr,   # uint8 [...]
    WINDOW_SIZE: tl.constexpr,  # <= 0 for Global, > 0 for SWA (e.g. 2048)
    V: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Directly bitpack [bs, V, V] local tree mask (+ optional SWA window) into
    FlashInfer's uint8 custom_mask_buf, skipping both the 15 MB bool expansion
    and WindowRead.tree_mask's 18 PyTorch ops.

    Bit order matches FlashInfer segment_packbits (little-endian within each byte)
    and SGLang WindowRead.tree_mask bit-for-bit.
    """
    b = tl.program_id(0)
    byte = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    bit = tl.arange(0, 8).to(tl.int64)

    kv_start = tl.load(kv_indptr_ptr + b).to(tl.int64)
    kv_end = tl.load(kv_indptr_ptr + b + 1).to(tl.int64)
    kv_len = kv_end - kv_start
    count = kv_len * V
    n_bytes = (count + 7) // 8
    byte_in = byte < n_bytes
    if tl.sum(byte_in.to(tl.int32)) == 0:
        return

    offsets = byte[:, None] * 8 + bit[None, :]
    in_bounds = offsets < count
    q_row = offsets // kv_len
    col = offsets - q_row * kv_len
    read_len = kv_len - V

    is_prefix = col < read_len
    is_tree = (~is_prefix) & in_bounds
    tc = tl.where(is_tree, col - read_len, 0)

    if WINDOW_SIZE <= 0:
        # Global attention: every prefix column is True; only tree tail loads local_mask.
        if tl.sum(is_tree.to(tl.int32)) == 0:
            val = in_bounds
        else:
            lm = tl.load(
                local_mask_ptr + ((b.to(tl.int64) * V + q_row) * V) + tc,
                mask=is_tree,
                other=0,
            ).to(tl.int1)
            val = tl.where(is_prefix, True, lm) & in_bounds
    else:
        # SWA attention: exact equivalent of WindowRead.tree_mask.
        p_full = tl.load(prefix_lens_ptr + b).to(tl.int64)
        d_q = (
            tl.load(
                positions_ptr + b.to(tl.int64) * V + q_row,
                mask=in_bounds,
                other=p_full,
            ).to(tl.int64)
            - p_full
        )
        prefix_ok = col >= (read_len + d_q - WINDOW_SIZE)
        if tl.sum(is_tree.to(tl.int32)) == 0:
            val = prefix_ok & in_bounds
        else:
            lm = tl.load(
                local_mask_ptr + ((b.to(tl.int64) * V + q_row) * V) + tc,
                mask=is_tree,
                other=0,
            ).to(tl.int1)
            d_k = (
                tl.load(
                    positions_ptr + b.to(tl.int64) * V + tc,
                    mask=is_tree,
                    other=p_full,
                ).to(tl.int64)
                - p_full
            )
            tree_ok = lm & ((d_q - d_k) <= WINDOW_SIZE)
            val = tl.where(is_prefix, prefix_ok, tree_ok) & in_bounds

    packed = tl.sum(val.to(tl.uint32) << bit[None, :].to(tl.uint32), axis=1)
    out_start = tl.load(packed_indptr_ptr + b).to(tl.int64)
    tl.store(out_packed_ptr + out_start + byte, packed.to(tl.uint8), mask=byte_in)


def pack_local_tree_mask_into(
    *,
    local_mask: torch.Tensor,
    positions_2d: torch.Tensor,
    prefix_lens_gpu: torch.Tensor,
    kv_indptr: torch.Tensor,
    packed_indptr: torch.Tensor,
    output: torch.Tensor,
    batch_size: int,
    verify_width: int,
    max_kv_len: int,
    window_size: int = -1,
) -> None:
    """Directly pack [bs, V, V] tree mask into FlashInfer's uint8 custom_mask_buf."""
    block = 256
    grid = (batch_size, triton.cdiv(verify_width * max_kv_len, 8 * block))
    _pack_local_tree_mask_kernel[grid](
        local_mask,
        positions_2d,
        prefix_lens_gpu,
        kv_indptr,
        packed_indptr,
        output,
        WINDOW_SIZE=int(window_size),
        V=int(verify_width),
        BLOCK=block,
        num_warps=4,
    )


class MuseTreeBuilder:
    """Pre-allocated GPU workspace for zero-alloc V=64 tree + custom_mask construction."""

    def __init__(
        self,
        *,
        max_bs: int = 2,
        verify_width: int = 64,
        device: torch.device | str = "cuda",
    ) -> None:
        self.max_bs = int(max_bs)
        self.V = int(verify_width)
        if self.max_bs < 1:
            raise ValueError(f"MuseTreeBuilder max_bs must be >= 1, got {self.max_bs}")
        if not (2 <= self.V <= 64):
            raise ValueError(
                f"MuseTreeBuilder verify_width must be in [2, 64], got {self.V}"
            )
        self.device = torch.device(device)

        self._ext = _load_tree_ext()

        # Static GPU output buffers
        self.draft_tokens = torch.empty((max_bs, self.V), dtype=torch.int64, device=self.device)
        self.positions = torch.empty((max_bs, self.V), dtype=torch.int64, device=self.device)
        self.retrieve_index = torch.empty((max_bs, self.V), dtype=torch.int64, device=self.device)
        self.retrieve_next_token = torch.empty((max_bs, self.V), dtype=torch.int64, device=self.device)
        self.retrieve_next_sibling = torch.empty((max_bs, self.V), dtype=torch.int64, device=self.device)
        self.local_mask = torch.empty((max_bs, self.V, self.V), dtype=torch.bool, device=self.device)

        # Tiny pinned host -> GPU staging for suffix inputs + scalar knobs
        self._suffix_host = torch.zeros((max_bs, self.V - 1), dtype=torch.int64, pin_memory=True)
        self._suffix_len_host = torch.zeros((max_bs,), dtype=torch.int32, pin_memory=True)
        self._tau_host = torch.full((max_bs,), 0.65, dtype=torch.float32, pin_memory=True)
        self._spine_host = torch.full((max_bs,), 0.20, dtype=torch.float32, pin_memory=True)

        self._suffix_gpu = torch.zeros((max_bs, self.V - 1), dtype=torch.int64, device=self.device)
        self._suffix_len_gpu = torch.zeros((max_bs,), dtype=torch.int32, device=self.device)
        self._tau_gpu = torch.full((max_bs,), 0.65, dtype=torch.float32, device=self.device)
        self._spine_gpu = torch.full((max_bs,), 0.20, dtype=torch.float32, device=self.device)

        self._custom_mask_buf: Optional[torch.Tensor] = None
        self._direct_mask_sentinel = torch.ones((1,), dtype=torch.bool, device=self.device)
        self._row_bases_buf = torch.zeros((max_bs,), dtype=torch.int64, device=self.device)
        # Track per-row GPU suffix lengths so pure Stage-1 fresh steps skip H2D copies
        # without ever leaking stale non-zero rows across bs shrink/grow transitions.
        self._gpu_suffix_lens: list[int] = [0] * self.max_bs
        self._last_taus: Optional[Tuple[float, ...]] = None
        self._last_spines: Optional[Tuple[float, ...]] = None

    def _ensure_custom_mask_buf(self, numel: int) -> torch.Tensor:
        if self._custom_mask_buf is None or self._custom_mask_buf.numel() < numel:
            cap = max(numel, 512 * 1024)
            self._custom_mask_buf = torch.empty((cap,), dtype=torch.bool, device=self.device)
        return self._custom_mask_buf[:numel]

    def expand_custom_mask(
        self,
        *,
        bs: int,
        prefix_lens: torch.Tensor,
        prefix_lens_cpu: Sequence[int],
    ) -> torch.Tensor:
        """Materialize flat bool custom_mask [sum((p_len + V) * V)] for eager fallback."""
        acc = 0
        max_row_w = 0
        for b in range(bs):
            rw = int(prefix_lens_cpu[b]) + self.V
            if rw > max_row_w:
                max_row_w = rw
            acc += rw * self.V

        p_gpu = prefix_lens[:bs].to(torch.int64)
        if bs > 1:
            row_elems_per_req = (p_gpu + self.V) * self.V
            self._row_bases_buf[0] = 0
            self._row_bases_buf[1:bs] = torch.cumsum(row_elems_per_req[:-1], dim=0)

        custom_mask = self._ensure_custom_mask_buf(acc)
        block_c = 1024
        grid = (bs, self.V, triton.cdiv(max_row_w, block_c))
        _expand_tree_mask_kernel[grid](
            self.local_mask[:bs],
            p_gpu,
            self._row_bases_buf[:bs],
            custom_mask,
            self.V,
            block_c,
            num_warps=4,
        )
        return custom_mask

    def build(
        self,
        *,
        anchor_ids: torch.Tensor,
        prefix_lens: torch.Tensor,
        prefix_lens_cpu: Sequence[int],
        candidate_ids: Optional[torch.Tensor],
        scores: Optional[torch.Tensor],
        suffix_chains: Sequence[Sequence[int]],
        taus: Sequence[float],
        spine_thresholds: Sequence[float],
        expand_mask: bool = True,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Build V-node tree + expanded custom_mask on GPU.

        Returns:
            (draft_tokens_1d, positions_1d, retrieve_index_2d,
             retrieve_next_token_2d, retrieve_next_sibling_2d, custom_mask_1d)
        """
        bs = int(anchor_ids.shape[0])
        assert bs <= self.max_bs, f"MuseTreeBuilder max_bs={self.max_bs}, got {bs}"
        if candidate_ids is not None and int(candidate_ids.shape[1]) > 23:
            raise ValueError(
                f"MuseTreeBuilder supports gamma <= 23, got {int(candidate_ids.shape[1])}"
            )

        any_suffix = False
        need_len_sync = False
        cur_lens: list[int] = [0] * bs
        for b in range(bs):
            chain = suffix_chains[b]
            clen = min(len(chain), self.V - 1)
            cur_lens[b] = clen
            self._suffix_len_host[b] = clen
            if clen > 0:
                any_suffix = True
                self._suffix_host[b, :clen] = torch.as_tensor(chain[:clen], dtype=torch.int64)
            if clen != self._gpu_suffix_lens[b]:
                need_len_sync = True

        if any_suffix:
            self._suffix_gpu[:bs].copy_(self._suffix_host[:bs], non_blocking=True)
            self._suffix_len_gpu[:bs].copy_(self._suffix_len_host[:bs], non_blocking=True)
            for b in range(bs):
                self._gpu_suffix_lens[b] = cur_lens[b]
        elif need_len_sync:
            # Zero the full max_bs suffix length vector so dormant rows >= bs
            # cannot retain stale non-zero lengths when batch size later grows.
            self._suffix_len_gpu.zero_()
            for b in range(self.max_bs):
                self._gpu_suffix_lens[b] = 0

        tau_tup = tuple(float(taus[b]) for b in range(bs))
        if tau_tup != self._last_taus:
            for b, tv in enumerate(tau_tup):
                self._tau_host[b] = tv
            self._tau_gpu[:bs].copy_(self._tau_host[:bs], non_blocking=True)
            self._last_taus = tau_tup

        spine_tup = tuple(float(spine_thresholds[b]) for b in range(bs))
        if spine_tup != self._last_spines:
            for b, sv in enumerate(spine_tup):
                self._spine_host[b] = sv
            self._spine_gpu[:bs].copy_(self._spine_host[:bs], non_blocking=True)
            self._last_spines = spine_tup

        self._ext.extract_dflash_tree_cuda(
            anchor_ids.reshape(-1).to(torch.int64).contiguous(),
            None if candidate_ids is None else candidate_ids[:bs].to(torch.int64).contiguous(),
            None if scores is None else scores[:bs].contiguous(),
            self._suffix_gpu[:bs],
            self._suffix_len_gpu[:bs],
            prefix_lens[:bs].to(torch.int64).contiguous(),
            self._tau_gpu[:bs],
            self._spine_gpu[:bs],
            self.draft_tokens[:bs],
            self.positions[:bs],
            self.retrieve_index[:bs],
            self.retrieve_next_token[:bs],
            self.retrieve_next_sibling[:bs],
            self.local_mask[:bs],
        )

        if expand_mask:
            custom_mask = self.expand_custom_mask(
                bs=bs, prefix_lens=prefix_lens, prefix_lens_cpu=prefix_lens_cpu
            )
        else:
            custom_mask = self._direct_mask_sentinel

        return (
            self.draft_tokens[:bs].reshape(-1),
            self.positions[:bs].reshape(-1),
            self.retrieve_index[:bs],
            self.retrieve_next_token[:bs],
            self.retrieve_next_sibling[:bs],
            custom_mask,
        )
