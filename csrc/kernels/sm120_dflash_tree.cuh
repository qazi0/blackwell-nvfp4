#pragma once
// Fused GPU Spine-Guarded Best-First Tree Extractor + Hybrid Suffix Merger
// for DFlash-2 speculative decoding.
//
// Extracted from sglang_overlays/python/muse_tree_extractor.py into AOT CUDA so
// server boot requires zero runtime torch.utils.cpp_extension.load_inline calls.
// Pure CUDA header: zero PyTorch, SGLang, or TVM-FFI dependencies.

#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace blackwell_nvfp4 {
namespace spec_tree {

constexpr int MAX_GAMMA = 23;
constexpr int TOP_K = 16;
constexpr int MAX_V = 64;
constexpr float NEG_INF = -1e30f;

enum class ScoreDtype : int {
  kFloat32 = 0,
  kBFloat16 = 1,
  kFloat16 = 2,
};

template <typename T>
__device__ __forceinline__ float to_float(T x) {
  return static_cast<float>(x);
}

template <>
__device__ __forceinline__ float to_float<__nv_bfloat16>(__nv_bfloat16 x) {
  return __bfloat162float(x);
}

template <>
__device__ __forceinline__ float to_float<__half>(__half x) {
  return __half2float(x);
}

template <typename ScoreT>
__global__ void extract_dflash_tree_kernel(
    const int64_t* __restrict__ anchor_ids,        // [bs]
    const int64_t* __restrict__ candidate_ids,     // [bs, gamma, 16] or nullptr
    const ScoreT*  __restrict__ scores,            // [bs, gamma, 16, 16] or nullptr
    const int64_t* __restrict__ suffix_tokens,     // [bs, V-1]
    const int32_t* __restrict__ suffix_lens,       // [bs] (0..V-1)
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
    int V) {
  const int b = blockIdx.x;
  const int tid = threadIdx.x;  // 256 threads per CTA

  __shared__ float s_logp[MAX_GAMMA][TOP_K][TOP_K];
  __shared__ int64_t s_cand[MAX_GAMMA][TOP_K];
  __shared__ float s_edge[MAX_V][TOP_K];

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
    for (int idx = tid; idx < total_cand; idx += 256) {
      const int e = idx / TOP_K;
      const int c = idx % TOP_K;
      s_cand[e][c] = candidate_ids[(static_cast<int64_t>(b) * gamma + e) * TOP_K + c];
    }

    const float inv_tau = 1.0f / fmaxf(tau_sel[b], 1e-4f);
    for (int idx = tid; idx < total_cand; idx += 256) {
      const int e = idx / TOP_K;
      const int p = idx % TOP_K;
      const int64_t base = ((static_cast<int64_t>(b) * gamma + e) * TOP_K + p) * TOP_K;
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

  if (tid == 0) {
    node_tok[0] = anchor_ids[b];
    node_parent[0] = -1;
    node_depth[0] = 0;
    node_cand[0] = 0;
    node_logp[0] = 0.0f;
    num_nodes = 1;

    // 1) Insert Stage-0 suffix spine (if any).
    const int64_t* s_row = suffix_tokens + static_cast<int64_t>(b) * (V - 1);
    for (int d = 0; d < slen && num_nodes < V; ++d) {
      const int idx = num_nodes++;
      const int64_t tok = s_row[d];
      node_tok[idx] = tok;
      node_parent[idx] = idx - 1;
      node_depth[idx] = d + 1;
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
      // Deterministically pad any remaining slots [num_nodes .. V-1] when
      // candidate_ids or scores is absent and suffix_len < V - 1 so Step 4
      // never reads uninitialized shared memory. Chaining off (idx - 1) keeps
      // strict topological order (0 <= parent[i] < i), at most one child per
      // node (distinct sibling tokens), and a valid causal ancestor walk.
      while (num_nodes < V) {
        const int idx = num_nodes++;
        node_tok[idx] = 0;
        node_parent[idx] = idx - 1;
        node_depth[idx] = idx;
        node_cand[idx] = -1;
        node_logp[idx] = NEG_INF;
      }
    }

    // 2) Greedy Spine-0 reservation.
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
  // Precompute valid frontier edge scores once for seeded nodes, then update
  // only the chosen parent row and newly added child row on each expansion.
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
          // Invalidate chosen edge and any duplicate-token sibling under u.
          #pragma unroll
          for (int c2 = 0; c2 < TOP_K; ++c2) {
            if (s_cand[d][c2] == tok) {
              s_edge[u][c2] = NEG_INF;
            }
          }
          // Populate outgoing candidate edges for the newly inserted node idx.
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
    out_ret_index[b * V + i] = static_cast<int64_t>(b) * V + i;

    int64_t first_child = -1;
    for (int k = i + 1; k < V; ++k) {
      if (node_parent[k] == i) {
        first_child = k;
        break;
      }
    }
    out_next_token[b * V + i] = first_child;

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

    bool* row_mask = out_local_mask + (static_cast<int64_t>(b) * V + i) * V;
    for (int j = 0; j < V; ++j) row_mask[j] = false;
    int cur = i;
    while (cur >= 0) {
      row_mask[cur] = true;
      cur = node_parent[cur];
    }
  }
}

inline cudaError_t launch_extract_dflash_tree(
    const int64_t* anchor_ids,
    const int64_t* candidate_ids,
    const void* scores,
    ScoreDtype score_dtype,
    const int64_t* suffix_tokens,
    const int32_t* suffix_lens,
    const int64_t* prefix_lens,
    const float* tau_sel,
    const float* spine_thresh,
    int64_t* out_draft_tokens,
    int64_t* out_positions,
    int64_t* out_ret_index,
    int64_t* out_next_token,
    int64_t* out_next_sibling,
    bool* out_local_mask,
    int bs,
    int gamma,
    int V,
    cudaStream_t stream) {
  if (scores == nullptr || score_dtype == ScoreDtype::kFloat32) {
    extract_dflash_tree_kernel<float><<<bs, 256, 0, stream>>>(
        anchor_ids, candidate_ids, static_cast<const float*>(scores),
        suffix_tokens, suffix_lens, prefix_lens, tau_sel, spine_thresh,
        out_draft_tokens, out_positions, out_ret_index,
        out_next_token, out_next_sibling, out_local_mask, gamma, V);
  } else if (score_dtype == ScoreDtype::kBFloat16) {
    extract_dflash_tree_kernel<__nv_bfloat16><<<bs, 256, 0, stream>>>(
        anchor_ids, candidate_ids, static_cast<const __nv_bfloat16*>(scores),
        suffix_tokens, suffix_lens, prefix_lens, tau_sel, spine_thresh,
        out_draft_tokens, out_positions, out_ret_index,
        out_next_token, out_next_sibling, out_local_mask, gamma, V);
  } else {
    extract_dflash_tree_kernel<__half><<<bs, 256, 0, stream>>>(
        anchor_ids, candidate_ids, static_cast<const __half*>(scores),
        suffix_tokens, suffix_lens, prefix_lens, tau_sel, spine_thresh,
        out_draft_tokens, out_positions, out_ret_index,
        out_next_token, out_next_sibling, out_local_mask, gamma, V);
  }
  return cudaGetLastError();
}

}  // namespace spec_tree
}  // namespace blackwell_nvfp4
