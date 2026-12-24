#pragma once
// Fused GPU Speculative Tree Extractor, Zero Entropy (ZE / MZE / DICE) Tree
// Verifier, and < 2 MB GPU Token Recycling Engine for Blackwell SM120a.
//
// Upgrades in v0.3:
//   1. PDL-enabled warp-resident (__shfl_xor_sync) frontier reduction cutting
//      block-wide __syncthreads() from ~128 down to 2 per CTA.
//   2. Tail-mass rho_e preservation (DForkTree Sec. 5.5) via optional unary_lse.
//   3. Exact Zero Entropy (ZE, arXiv:2612.25280 Alg. 1, beta=0.25) and DICE
//      Gumbel-max (arXiv:2611.27891 Eq. 3) tree scoring using register-only
//      SplitMix64 u = rng_u01(seed, pos, vocab_token_id), strictly gated to
//      temperature > 1e-5 so T=0 greedy decoding never receives spurious noise.
//   4. Fused ze_mze_tree_accept_topk_kernel and ze_mze_tree_accept_logits_kernel
//      supporting both mode=0 (ZE lossless exact, default ON for T > 1e-5) and
//      mode=1 (MZE counterfactual monotone certificate, opt-in --spec-mode mze),
//      eliminating the dense [bs, gamma, vocab] draft_probs scatter buffer.
//   5. Priority-0 Forced Grammar Spine (ff_tokens) with zero sibling branching
//      on depths 0..F-1 so all remaining V-1-F budget expands at depths >= F.
//   6. B=24 + V=64 bounds safety (MAX_GAMMA = 23 fits in 31.4 KiB static SMEM).
//   7. Layer 8 < 2 MB GPU Token Recycling (adj_matrix[num_rows, 8] + optional
//      adj_keys[num_rows]) for zero-head dense models (Qwen3-32B, Gemma-4-31B).
//
// Pure CUDA header: zero PyTorch, SGLang, or TVM-FFI dependencies.

#include "../common/sm120_common.cuh"

#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace blackwell_nvfp4 {
namespace spec_tree {

constexpr int MAX_GAMMA = 23;  // Supports single-shot wide blocks up to B = 24
constexpr int TOP_K = 16;
constexpr int MAX_V = 64;
constexpr int MAX_ACCEPT_TOPK = 256;
constexpr int TOKEN_RECYCLE_DEG = 8;
constexpr float NEG_INF = -1e30f;
constexpr float GREEDY_TEMP_EPS = 1e-5f;

enum class ScoreDtype : int {
  kFloat32 = 0,
  kBFloat16 = 1,
  kFloat16 = 2,
};

enum class TreeScoreMode : int {
  kStandard = 0,     // Untransformed softmax (T=0 greedy and MZE tree build)
  kZeroEntropy = 1,  // ZE Alg. 1: Phi_beta(q; u) proportional to exp(beta * log(u) / q)
  kDiceGumbel = 2,   // DICE Eq. 3: softmax((alpha * score + T * gumbel(u)) / sigma)
};

enum class AcceptMode : int {
  kZeroEntropy = 0,  // Exact lossless exponential-race verification (default T > 0)
  kMonotoneZE = 1,   // Opt-in MZE counterfactual monotone certificate p_v(a) >= p_v(z_v)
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

// ============================================================================
// Register-Only Deterministic PRNG Tape (Bit-Identical Across CUDA And Python)
// ============================================================================

__host__ __device__ __forceinline__ uint64_t splitmix64_step(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

// Returns strictly open-interval uniform u in (0, 1) keyed by (seed, pos, vocab_id).
// Using (u24 + 0.5) / 2^24 guarantees log(u) < 0 and -log(u) > 0 with zero NaN/Inf.
__host__ __device__ __forceinline__ float rng_u01(
    uint64_t seed,
    int64_t pos,
    int64_t vocab_id) {
  uint64_t h = splitmix64_step(seed ^ 0x517cc1b727220a95ULL);
  h = splitmix64_step(h ^ static_cast<uint64_t>(pos));
  h = splitmix64_step(h ^ (static_cast<uint64_t>(vocab_id) + 1ULL));
  const uint32_t u24 = static_cast<uint32_t>(h >> 40);
  return (static_cast<float>(u24) + 0.5f) * (1.0f / 16777216.0f);
}

__host__ __device__ __forceinline__ float gumbel_from_u01(float u) {
  return -logf(fmaxf(-logf(u), 1e-30f));
}

__host__ __device__ __forceinline__ uint32_t hash_tok_slot(
    int64_t tok,
    int32_t num_rows) {
  const uint64_t h = splitmix64_step(static_cast<uint64_t>(tok) + 0x243f6a8885a308d3ULL);
  return static_cast<uint32_t>(h % static_cast<uint64_t>(num_rows));
}

// ============================================================================
// 1. Upgraded PDL + Warp-Resident Best-First Tree Extractor (ZE / DICE / FF)
// ============================================================================

template <typename ScoreT, bool kUsePDL>
__global__ void extract_dflash_tree_v3_kernel(
    const int64_t* __restrict__ anchor_ids,        // [bs]
    const int64_t* __restrict__ candidate_ids,     // [bs, gamma, 16] or nullptr
    const ScoreT*  __restrict__ scores,            // [bs, gamma, 16, 16] or nullptr
    const float*   __restrict__ unary_lse,         // [bs, gamma] or nullptr (tail-mass rho_e)
    const int64_t* __restrict__ ff_tokens,         // [bs, V-1] or nullptr (Priority-0 forced grammar)
    const int32_t* __restrict__ ff_lens,           // [bs] or nullptr
    const int64_t* __restrict__ suffix_tokens,     // [bs, V-1]
    const int32_t* __restrict__ suffix_lens,       // [bs] (0..V-1)
    const int64_t* __restrict__ prefix_lens,       // [bs]
    const float*   __restrict__ tau_sel,           // [bs] (also DICE sigma when mode==kDiceGumbel)
    const float*   __restrict__ spine_thresh,      // [bs] (<= 0 disables forced greedy spine)
    const int64_t* __restrict__ seeds,             // [bs] or nullptr
    const float*   __restrict__ temperatures,      // [bs] or nullptr (<= 1e-5 => greedy)
    const float*   __restrict__ ze_beta,           // [bs] or nullptr (default 0.25; DICE alpha when DICE)
    int32_t score_mode,                            // TreeScoreMode
    int64_t*       __restrict__ out_draft_tokens,  // [bs, V]
    int64_t*       __restrict__ out_positions,     // [bs, V]
    int64_t*       __restrict__ out_ret_index,     // [bs, V]
    int64_t*       __restrict__ out_next_token,    // [bs, V]
    int64_t*       __restrict__ out_next_sibling,  // [bs, V]
    bool*          __restrict__ out_local_mask,    // [bs, V, V]
    int gamma,
    int V) {
  PDLWaitPrimary<kUsePDL>();

  const int b = blockIdx.x;
  const int tid = threadIdx.x;   // 256 threads per CTA
  const int lane = tid & 31;
  const int warp = tid >> 5;

  __shared__ float s_logp[MAX_GAMMA][TOP_K][TOP_K];  // 23.55 KiB
  __shared__ int64_t s_cand[MAX_GAMMA][TOP_K];       // 2.94 KiB
  __shared__ float s_edge[MAX_V][TOP_K];             // 4.00 KiB

  __shared__ int64_t node_tok[MAX_V];
  __shared__ int32_t node_parent[MAX_V];
  __shared__ int32_t node_depth[MAX_V];
  __shared__ int32_t node_cand[MAX_V];
  __shared__ float   node_logp[MAX_V];
  __shared__ int32_t num_nodes;

  const int64_t p_len = prefix_lens[b];
  const int flen = (ff_tokens != nullptr && ff_lens != nullptr)
                       ? min(max(ff_lens[b], 0), V - 1)
                       : 0;
  const int slen = min(max(suffix_lens[b], 0), V - 1);
  const bool pure_suffix =
      (flen >= V - 1) || (flen == 0 && slen >= V - 1) || (candidate_ids == nullptr) ||
      (scores == nullptr) || (gamma <= 0);

  const float row_temp =
      (temperatures != nullptr) ? temperatures[b] : 0.0f;
  const bool row_stochastic = (row_temp > GREEDY_TEMP_EPS);
  const int32_t eff_mode =
      (row_stochastic && seeds != nullptr) ? score_mode : static_cast<int32_t>(TreeScoreMode::kStandard);
  const uint64_t row_seed = (seeds != nullptr) ? static_cast<uint64_t>(seeds[b]) : 0ULL;
  const float row_beta =
      (ze_beta != nullptr)
          ? fmaxf(ze_beta[b], 1e-4f)
          : (eff_mode == static_cast<int32_t>(TreeScoreMode::kDiceGumbel) ? 1.0f : 0.25f);

  // Stage 0 (256 threads): Load candidates and compute s_logp[e][p][c].
  if (!pure_suffix) {
    const int total_cand = gamma * TOP_K;
    for (int idx = tid; idx < total_cand; idx += 256) {
      const int e = idx / TOP_K;
      const int c = idx % TOP_K;
      s_cand[e][c] = candidate_ids[(static_cast<int64_t>(b) * gamma + e) * TOP_K + c];
    }
    __syncthreads();

    const float inv_tau = 1.0f / fmaxf(tau_sel[b], 1e-4f);
    const float inv_temp = row_stochastic ? (1.0f / row_temp) : inv_tau;

    for (int idx = tid; idx < total_cand; idx += 256) {
      const int e = idx / TOP_K;
      const int p = idx % TOP_K;
      const int64_t base = ((static_cast<int64_t>(b) * gamma + e) * TOP_K + p) * TOP_K;

      float raw_unscaled[TOP_K];
      float raw_vals[TOP_K];
      float mx_raw = -INFINITY;
      float mx = NEG_INF;
      const float scale_in =
          (eff_mode == static_cast<int32_t>(TreeScoreMode::kZeroEntropy)) ? inv_temp : inv_tau;

      #pragma unroll
      for (int c = 0; c < TOP_K; ++c) {
        const float raw = to_float(scores[base + c]);
        const bool valid_raw = !isnan(raw) && (raw > -1e20f);
        raw_unscaled[c] = valid_raw ? raw : NEG_INF;
        if (valid_raw && raw > mx_raw) mx_raw = raw;
        const float v = valid_raw ? (raw * scale_in) : NEG_INF;
        raw_vals[c] = v;
        if (v > mx) mx = v;
      }

      if (mx <= -1e20f) {
        #pragma unroll
        for (int c = 0; c < TOP_K; ++c) {
          s_logp[e][p][c] = NEG_INF;
        }
        continue;
      }

      float sum_exp = 0.0f;
      #pragma unroll
      for (int c = 0; c < TOP_K; ++c) {
        sum_exp += (raw_vals[c] <= -1e20f) ? 0.0f : expf(raw_vals[c] - mx);
      }
      const float lse_16 = mx + logf(fmaxf(sum_exp, 1e-30f));

      // Tail-mass rho_e preservation (DForkTree Sec. 5.5):
      // unary_lse[b, e] is full-vocab log-sum-exp at raw logits (T=1).
      // Compute lse_raw_16 at matching raw scale so log_mass = min(lse_raw_16 - unary_lse, 0)
      // is temperature-consistent across Standard, ZE, and DICE modes.
      float log_mass = 0.0f;
      if (unary_lse != nullptr && mx_raw > -1e20f) {
        float sum_raw = 0.0f;
        #pragma unroll
        for (int c = 0; c < TOP_K; ++c) {
          sum_raw += (raw_unscaled[c] <= -1e20f) ? 0.0f : expf(raw_unscaled[c] - mx_raw);
        }
        const float lse_raw_16 = mx_raw + logf(fmaxf(sum_raw, 1e-30f));
        const float u_lse = unary_lse[static_cast<int64_t>(b) * gamma + e];
        if (!isnan(u_lse) && u_lse > lse_raw_16) {
          log_mass = lse_raw_16 - u_lse;
        }
      }

      if (eff_mode == static_cast<int32_t>(TreeScoreMode::kStandard)) {
        const float denom = lse_16 - log_mass;  // max(lse_16, unary_lse)
        #pragma unroll
        for (int c = 0; c < TOP_K; ++c) {
          s_logp[e][p][c] = (raw_vals[c] <= -1e20f) ? NEG_INF : (raw_vals[c] - denom);
        }
      } else if (eff_mode == static_cast<int32_t>(TreeScoreMode::kZeroEntropy)) {
        // Algorithm 1 (arXiv:2612.25280): Phi_beta(q; u_t)_c propto exp(beta * log(u_t,tok) / q_c).
        // Position key is p_len + e + 1 (exact match to target verify positions[parent] + 1).
        const int64_t pos_key = p_len + e + 1;
        const float denom_q = lse_16 - log_mass;
        float ze_scores[TOP_K];
        float ze_mx = NEG_INF;
        #pragma unroll
        for (int c = 0; c < TOP_K; ++c) {
          if (raw_vals[c] <= -1e20f) {
            ze_scores[c] = NEG_INF;
          } else {
            const float log_q = raw_vals[c] - denom_q;
            const float q_c = fmaxf(expf(fmaxf(log_q, -16.0f)), 1e-7f);
            const float u = rng_u01(row_seed, pos_key, s_cand[e][c]);
            const float sc = row_beta * logf(u) / q_c;
            ze_scores[c] = sc;
            if (sc > ze_mx) ze_mx = sc;
          }
        }
        if (ze_mx <= -1e20f) {
          #pragma unroll
          for (int c = 0; c < TOP_K; ++c) {
            s_logp[e][p][c] = NEG_INF;
          }
        } else {
          float ze_sum = 0.0f;
          #pragma unroll
          for (int c = 0; c < TOP_K; ++c) {
            ze_sum += (ze_scores[c] <= -1e20f) ? 0.0f : expf(ze_scores[c] - ze_mx);
          }
          const float ze_lse = ze_mx + logf(fmaxf(ze_sum, 1e-30f)) - log_mass;
          #pragma unroll
          for (int c = 0; c < TOP_K; ++c) {
            s_logp[e][p][c] = (ze_scores[c] <= -1e20f) ? NEG_INF : (ze_scores[c] - ze_lse);
          }
        }
      } else {
        // DICE (arXiv:2611.27891 Eq. 3): softmax((alpha * score + T * gumbel(u)) / sigma).
        // Here row_beta holds alpha and inv_tau holds 1 / sigma.
        const int64_t pos_key = p_len + e + 1;
        float dice_vals[TOP_K];
        float d_mx = NEG_INF;
        #pragma unroll
        for (int c = 0; c < TOP_K; ++c) {
          const float raw = raw_unscaled[c];
          if (raw <= -1e20f) {
            dice_vals[c] = NEG_INF;
          } else {
            const float u = rng_u01(row_seed, pos_key, s_cand[e][c]);
            const float g = gumbel_from_u01(u);
            const float sc = (row_beta * raw + row_temp * g) * inv_tau;
            dice_vals[c] = sc;
            if (sc > d_mx) d_mx = sc;
          }
        }
        if (d_mx <= -1e20f) {
          #pragma unroll
          for (int c = 0; c < TOP_K; ++c) {
            s_logp[e][p][c] = NEG_INF;
          }
        } else {
          float d_sum = 0.0f;
          #pragma unroll
          for (int c = 0; c < TOP_K; ++c) {
            d_sum += (dice_vals[c] <= -1e20f) ? 0.0f : expf(dice_vals[c] - d_mx);
          }
          const float d_lse = d_mx + logf(fmaxf(d_sum, 1e-30f));
          const float dice_mass_pen = log_mass * (row_beta * inv_tau);
          #pragma unroll
          for (int c = 0; c < TOP_K; ++c) {
            s_logp[e][p][c] =
                (dice_vals[c] <= -1e20f) ? NEG_INF : (dice_vals[c] - d_lse + dice_mass_pen);
          }
        }
      }
    }
  }
  __syncthreads();  // Barrier #1 of 2

  // Stages 1-3: Warp 0 executes spine seeding + full O(V) warp-resident best-first
  // frontier expansion using __shfl_xor_sync with ZERO block-wide __syncthreads().
  if (warp == 0) {
    if (lane == 0) {
      node_tok[0] = anchor_ids[b];
      node_parent[0] = -1;
      node_depth[0] = 0;
      node_cand[0] = 0;
      node_logp[0] = 0.0f;
      num_nodes = 1;

      // 1A) Priority-0 Forced Grammar Spine (ff_tokens[0..flen-1]).
      // Guaranteed 100% probability (logp = 0.0) and zero sibling branching on depths 0..flen-1.
      if (flen > 0) {
        const int64_t* f_row = ff_tokens + static_cast<int64_t>(b) * (V - 1);
        for (int d = 0; d < flen && num_nodes < V; ++d) {
          const int idx = num_nodes++;
          const int64_t tok = f_row[d];
          node_tok[idx] = tok;
          node_parent[idx] = idx - 1;
          node_depth[idx] = d + 1;
          int matched_c = -1;
          if (!pure_suffix && d < gamma) {
            for (int c = 0; c < TOP_K; ++c) {
              if (s_cand[d][c] == tok) {
                matched_c = c;
                break;
              }
            }
            // If the final forced token is outside DFlash-2's top-16, link to
            // candidate slot 0 so DFlash-2 can still branch at depth flen.
            if (matched_c < 0 && d == flen - 1) {
              matched_c = 0;
            }
          }
          node_cand[idx] = matched_c;
          node_logp[idx] = 0.0f;
        }
      }

      // 1B) Stage-0 Suffix Spine (attaches at root 0 if flen==0, or continues
      // after node flen if suffix agrees with the forced prefix).
      if (slen > 0 && num_nodes < V) {
        const int64_t* s_row = suffix_tokens + static_cast<int64_t>(b) * (V - 1);
        bool suffix_compatible = true;
        for (int d = 0; d < flen; ++d) {
          if (d >= slen || s_row[d] != node_tok[d + 1]) {
            suffix_compatible = false;
            break;
          }
        }
        if (suffix_compatible) {
          for (int d = flen; d < slen && num_nodes < V; ++d) {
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
                const float edge_lp = s_logp[d][prev_c][matched_c];
                if (edge_lp > -1e20f) {
                  lp = node_logp[idx - 1] + edge_lp;
                } else {
                  matched_c = -1;
                }
              } else {
                matched_c = -1;
              }
            }
            node_cand[idx] = matched_c;
            node_logp[idx] = lp;
          }
        }
      }

      if (pure_suffix) {
        while (num_nodes < V) {
          const int idx = num_nodes++;
          node_tok[idx] = 0;
          node_parent[idx] = idx - 1;
          node_depth[idx] = idx;
          node_cand[idx] = -1;
          node_logp[idx] = NEG_INF;
        }
      }

      // 2) Greedy Spine-0 reservation (starts at node flen so depths < flen stay unbranched).
      const float sth = spine_thresh[b];
      if (!pure_suffix && sth > 0.0f && num_nodes < V) {
        const float log_sth = logf(sth);
        int cur = flen;
        for (int e = flen; e < gamma && num_nodes < V; ++e) {
          const int prev_c = node_cand[cur];
          if (prev_c < 0) break;
          int best_c = -1;
          float best_lp = NEG_INF;
          for (int c = 0; c < TOP_K; ++c) {
            const float v = s_logp[e][prev_c][c];
            if (v > best_lp) {
              best_lp = v;
              best_c = c;
            }
          }
          if (best_c < 0 || best_lp < log_sth) break;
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
    __syncwarp(0xffffffffu);

    // 3) Warp-Resident O(V) Incremental Best-First Frontier Expansion.
    if (!pure_suffix) {
      const int init_n = num_nodes;
      const int init_edges = init_n * TOP_K;
      for (int edge = lane; edge < init_edges; edge += 32) {
        const int u = edge / TOP_K;
        const int c = edge % TOP_K;
        const int d = node_depth[u];
        const int pc = node_cand[u];
        float sc = NEG_INF;
        // Enforce ZERO sibling branching on forced grammar depths d < flen!
        if (d >= flen && d < gamma && pc >= 0) {
          const float elp = s_logp[d][pc][c];
          if (elp > -1e20f) {
            const int64_t tok = s_cand[d][c];
            bool dup = false;
            for (int w = u + 1; w < init_n; ++w) {
              if (node_parent[w] == u && node_tok[w] == tok) {
                dup = true;
                break;
              }
            }
            if (!dup) {
              sc = node_logp[u] + elp;
            }
          }
        }
        s_edge[u][c] = sc;
      }
      __syncwarp(0xffffffffu);

      int cur_n = init_n;
      while (cur_n < V) {
        const int total_edges = cur_n * TOP_K;
        float best_sc = NEG_INF;
        int32_t best_key = -1;

        for (int edge = lane; edge < total_edges; edge += 32) {
          const float sc = s_edge[edge / TOP_K][edge % TOP_K];
          if (sc > NEG_INF &&
              (sc > best_sc || (sc == best_sc && (best_key < 0 || edge < best_key)))) {
            best_sc = sc;
            best_key = edge;
          }
        }

        // Full butterfly warp reduction via __shfl_xor_sync: all 32 lanes
        // receive the exact global winner with deterministic tie-breaking.
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
          const float o_sc = __shfl_xor_sync(0xffffffffu, best_sc, mask);
          const int32_t o_key = __shfl_xor_sync(0xffffffffu, best_key, mask);
          if (o_key >= 0 &&
              (best_key < 0 || o_sc > best_sc || (o_sc == best_sc && o_key < best_key))) {
            best_sc = o_sc;
            best_key = o_key;
          }
        }

        const int idx = cur_n;
        if (best_key < 0) {
          if (lane == 0) {
            // Pad linearly so every parent preserves unique sibling tokens.
            const int pad_p = idx - 1;
            node_tok[idx] = 0;
            node_parent[idx] = pad_p;
            node_depth[idx] = node_depth[pad_p] + 1;
            node_cand[idx] = -1;
            node_logp[idx] = NEG_INF;
            num_nodes = idx + 1;
          }
          if (lane < TOP_K) {
            s_edge[idx][lane] = NEG_INF;
          }
        } else {
          const int u = best_key / TOP_K;
          const int c = best_key % TOP_K;
          const int d = node_depth[u];
          const int64_t tok = s_cand[d][c];
          const int nd = d + 1;
          if (lane == 0) {
            node_tok[idx] = tok;
            node_parent[idx] = u;
            node_depth[idx] = nd;
            node_cand[idx] = c;
            node_logp[idx] = best_sc;
            num_nodes = idx + 1;
          }
          if (lane < TOP_K) {
            if (s_cand[d][lane] == tok) {
              s_edge[u][lane] = NEG_INF;
            }
            if (nd < gamma) {
              const float elp = s_logp[nd][c][lane];
              s_edge[idx][lane] = (elp > -1e20f) ? (best_sc + elp) : NEG_INF;
            } else {
              s_edge[idx][lane] = NEG_INF;
            }
          }
        }
        cur_n = idx + 1;
        __syncwarp(0xffffffffu);
      }
    }
  }
  __syncthreads();  // Barrier #2 of 2

  // Stage 4: Emit EagleVerifyInput tensors and local V x V ancestor mask.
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

  PDLTriggerSecondary<kUsePDL>();
}

// ============================================================================
// 2. Fused ZE / MZE Tree Verification Kernel (Top-K Input, Zero Vocab Scatter)
// ============================================================================

template <typename ValT, bool kUsePDL>
__global__ void ze_mze_tree_accept_topk_kernel(
    const ValT*    __restrict__ topk_vals,           // [bs, V, K_top] sorted descending
    const int64_t* __restrict__ topk_ids,            // [bs, V, K_top] global vocab IDs
    const int64_t* __restrict__ draft_tokens,        // [bs, V]
    const int64_t* __restrict__ positions,           // [bs, V]
    const int64_t* __restrict__ next_token,          // [bs, V] first child local idx or -1
    const int64_t* __restrict__ next_sibling,        // [bs, V] next sibling local idx or -1
    const int64_t* __restrict__ seeds,               // [bs]
    const float*   __restrict__ temperatures,        // [bs]
    const int32_t* __restrict__ top_ks,              // [bs]
    const float*   __restrict__ top_ps,              // [bs]
    int64_t eos_token_id,                            // -1 disables EOS stop
    int32_t accept_mode,                             // 0=ZE exact, 1=MZE monotone
    int64_t*       __restrict__ out_accept_tokens,   // [bs, max_depth]
    int64_t*       __restrict__ out_accept_index,    // [bs, max_depth] global idx or -1
    int32_t*       __restrict__ out_accept_lens,     // [bs]
    int64_t*       __restrict__ out_bonus_tokens,    // [bs]
    int V,
    int K_top,
    int max_depth) {
  PDLWaitPrimary<kUsePDL>();

  const int b = blockIdx.x;
  const int tid = threadIdx.x;  // 256 threads = 8 warps
  const int lane = tid & 31;
  const int warp = tid >> 5;

  __shared__ int64_t s_z_tok[MAX_V];
  __shared__ float   s_z_prob[MAX_V];
  __shared__ uint8_t s_edge_ok[MAX_V];
  __shared__ int32_t s_parent[MAX_V];

  if (tid < V) {
    s_edge_ok[tid] = 0;
    s_parent[tid] = -1;
  }
  __syncthreads();

  // Derive parent[child] in parallel across V nodes.
  if (tid < V) {
    int64_t ch = next_token[static_cast<int64_t>(b) * V + tid];
    while (ch >= 0 && ch < V) {
      s_parent[ch] = tid;
      ch = next_sibling[static_cast<int64_t>(b) * V + ch];
    }
  }
  __syncthreads();

  const float temp = temperatures[b];
  const bool is_greedy = (temp <= GREEDY_TEMP_EPS);
  const int32_t req_topk = top_ks[b];
  const int K_eff = (req_topk > 0 && req_topk < K_top) ? req_topk : K_top;
  const float req_topp = top_ps[b];
  const uint64_t row_seed = static_cast<uint64_t>(seeds[b]);
  const bool do_mze = (!is_greedy) && (accept_mode == static_cast<int32_t>(AcceptMode::kMonotoneZE));

  // Each warp processes nodes v = warp, warp + 8, ...
  // Supports K_top <= MAX_ACCEPT_TOPK (256 -> max 8 elements per lane).
  for (int v = warp; v < V; v += 8) {
    const int64_t base = (static_cast<int64_t>(b) * V + v) * K_top;
    const int64_t pos_key = positions[static_cast<int64_t>(b) * V + v] + 1;

    if (is_greedy) {
      // Exact greedy argmax (T = 0): scan 0..K_eff-1 for max non-NaN (val, id)
      // with lowest-ID tie-break so rank-0 NaN from at::topk is never selected.
      float best_v = -INFINITY;
      int64_t best_id = -1;
      for (int k = lane; k < K_eff; k += 32) {
        const float raw_v = to_float(topk_vals[base + k]);
        if (!isnan(raw_v)) {
          const int64_t id = topk_ids[base + k];
          if (best_id < 0 || raw_v > best_v || (raw_v == best_v && id < best_id)) {
            best_v = raw_v;
            best_id = id;
          }
        }
      }
      #pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, mask);
        const int64_t oid = __shfl_xor_sync(0xffffffffu, best_id, mask);
        if (oid >= 0 && (best_id < 0 || ov > best_v || (ov == best_v && oid < best_id))) {
          best_v = ov;
          best_id = oid;
        }
      }
      if (lane == 0) {
        s_z_tok[v] = (best_id >= 0) ? best_id : topk_ids[base];
        s_z_prob[v] = 1.0f;
      }
      continue;
    }

    const float inv_t = 1.0f / temp;
    float local_v[8];
    int64_t local_id[8];
    float mx = -INFINITY;
    int n_local = 0;
    for (int k = lane; k < K_eff; k += 32) {
      const float raw_v = to_float(topk_vals[base + k]);
      const float sv = isnan(raw_v) ? -INFINITY : (raw_v * inv_t);
      local_v[n_local] = sv;
      local_id[n_local] = topk_ids[base + k];
      if (sv > mx) mx = sv;
      ++n_local;
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, mask));
    }

    float sum_exp = 0.0f;
    float local_p[8];
    for (int j = 0; j < n_local; ++j) {
      const float ev = (isfinite(mx) && isfinite(local_v[j])) ? expf(local_v[j] - mx) : 0.0f;
      local_p[j] = ev;
      sum_exp += ev;
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      sum_exp += __shfl_xor_sync(0xffffffffu, sum_exp, mask);
    }
    const float inv_sum = 1.0f / fmaxf(sum_exp, 1e-30f);
    for (int j = 0; j < n_local; ++j) {
      local_p[j] *= inv_sum;
    }

    // Optional top-p nucleus truncation (topk_vals is sorted descending by k).
    if (req_topp > 0.0f && req_topp < 1.0f) {
      float running_prefix = 0.0f;
      float kept_sum = 0.0f;
      const int n_chunks = (K_eff + 31) >> 5;
      for (int c = 0; c < n_chunks; ++c) {
        const int k = (c << 5) + lane;
        const float p_lane = (k < K_eff) ? local_p[c] : 0.0f;
        // Inclusive warp prefix scan.
        float scan = p_lane;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
          const float prev = __shfl_up_sync(0xffffffffu, scan, off);
          if (lane >= off) scan += prev;
        }
        const float excl_before = running_prefix + (scan - p_lane);
        const float chunk_tot = __shfl_sync(0xffffffffu, scan, 31);
        running_prefix += chunk_tot;
        if (k < K_eff) {
          const bool keep = (k == 0) || (excl_before < req_topp);
          if (!keep) {
            local_p[c] = 0.0f;
          } else {
            kept_sum += local_p[c];
          }
        }
      }
      #pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) {
        kept_sum += __shfl_xor_sync(0xffffffffu, kept_sum, mask);
      }
      const float inv_kept = 1.0f / fmaxf(kept_sum, 1e-30f);
      for (int j = 0; j < n_local; ++j) {
        local_p[j] *= inv_kept;
      }
    }

    // Exponential race: z_v = argmax_{k: p[k] > 0} log(u(seed, pos_key, id[k])) / p[k].
    // Initialize best_race = -INFINITY and best_id = -1 so valid small-pk candidates
    // (where log(u)/pk < -1e30) or NaN/Inf logits never collide with token 0.
    float best_race = -INFINITY;
    int64_t best_id = -1;
    float best_p = 0.0f;
    for (int j = 0; j < n_local; ++j) {
      const float pk = local_p[j];
      if (pk > 0.0f && isfinite(pk)) {
        const float u = rng_u01(row_seed, pos_key, local_id[j]);
        const float race = logf(u) / pk;
        if (best_id < 0 || race > best_race || (race == best_race && local_id[j] < best_id)) {
          best_race = race;
          best_id = local_id[j];
          best_p = pk;
        }
      }
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      const float o_race = __shfl_xor_sync(0xffffffffu, best_race, mask);
      const int64_t o_id = __shfl_xor_sync(0xffffffffu, best_id, mask);
      const float o_p = __shfl_xor_sync(0xffffffffu, best_p, mask);
      if (o_id >= 0 && (best_id < 0 || o_race > best_race || (o_race == best_race && o_id < best_id))) {
        best_race = o_race;
        best_id = o_id;
        best_p = o_p;
      }
    }
    if (best_id < 0) {
      best_id = topk_ids[base];
      best_p = 1.0f;
    }
    if (lane == 0) {
      s_z_tok[v] = best_id;
      s_z_prob[v] = best_p;
    }

    // For MZE (Algorithm 2): mark every child edge v -> ch admissible iff p_v(tok_ch) >= p_v(z_v).
    if (do_mze) {
      int64_t ch = next_token[static_cast<int64_t>(b) * V + v];
      while (ch >= 0 && ch < V) {
        const int64_t ch_tok = draft_tokens[static_cast<int64_t>(b) * V + ch];
        float found_p = -1.0f;
        for (int j = 0; j < n_local; ++j) {
          if (local_id[j] == ch_tok) {
            found_p = local_p[j];
            break;
          }
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
          found_p = fmaxf(found_p, __shfl_xor_sync(0xffffffffu, found_p, mask));
        }
        if (lane == 0) {
          if (ch_tok == best_id || (found_p >= 0.0f && found_p >= best_p)) {
            s_edge_ok[ch] = 1;
          }
        }
        ch = next_sibling[static_cast<int64_t>(b) * V + ch];
      }
    }
  }
  __syncthreads();

  // Final tree walk on thread 0 (O(V) <= 64 steps).
  if (tid == 0) {
    int64_t* tok_out = out_accept_tokens + static_cast<int64_t>(b) * max_depth;
    int64_t* idx_out = out_accept_index + static_cast<int64_t>(b) * max_depth;
    for (int d = 0; d < max_depth; ++d) {
      tok_out[d] = 0;
      idx_out[d] = -1;
    }

    if (!do_mze) {
      // Algorithm 1 (ZE exact lossless) and T=0 exact greedy.
      int v = 0;
      int len = 0;
      while (len < max_depth) {
        const int64_t z = s_z_tok[v];
        idx_out[len] = static_cast<int64_t>(b) * V + v;
        tok_out[len] = z;
        ++len;
        if ((eos_token_id >= 0 && z == eos_token_id) || len >= max_depth) {
          out_bonus_tokens[b] = z;
          break;
        }
        int64_t matched_ch = -1;
        int64_t ch = next_token[static_cast<int64_t>(b) * V + v];
        while (ch >= 0 && ch < V) {
          if (draft_tokens[static_cast<int64_t>(b) * V + ch] == z) {
            matched_ch = ch;
            break;
          }
          ch = next_sibling[static_cast<int64_t>(b) * V + ch];
        }
        if (matched_ch < 0) {
          out_bonus_tokens[b] = z;
          break;
        }
        v = static_cast<int>(matched_ch);
      }
      out_accept_lens[b] = len;
    } else {
      // Algorithm 2 (MZE): longest admissible path in strict topological order.
      // Tie-breaking by earliest best-first insertion is exact because nodes
      // 0..V-1 are ordered by best-first insertion index (strict > update).
      uint8_t reachable[MAX_V];
      int32_t depth[MAX_V];
      reachable[0] = 1;
      depth[0] = 0;
      int best_v = 0;
      int best_d = 0;

      for (int i = 1; i < V; ++i) {
        const int p = s_parent[i];
        if (p >= 0 && reachable[p] && s_edge_ok[i]) {
          const int64_t p_tok = draft_tokens[static_cast<int64_t>(b) * V + p];
          const bool p_is_eos = (p > 0) && (eos_token_id >= 0) && (p_tok == eos_token_id);
          const int nd = depth[p] + 1;
          if (!p_is_eos && nd < max_depth) {
            reachable[i] = 1;
            depth[i] = nd;
            if (nd > best_d) {
              best_d = nd;
              best_v = i;
            }
            continue;
          }
        }
        reachable[i] = 0;
        depth[i] = -1;
      }

      // Reconstruct path from root (0) to best_v.
      int32_t path[MAX_V];
      int cur = best_v;
      for (int d = best_d; d >= 0; --d) {
        path[d] = cur;
        cur = s_parent[cur];
      }

      int len = 0;
      for (int d = 0; d < best_d && len < max_depth; ++d) {
        idx_out[len] = static_cast<int64_t>(b) * V + path[d];
        tok_out[len] = draft_tokens[static_cast<int64_t>(b) * V + path[d + 1]];
        ++len;
      }
      const int64_t end_tok = draft_tokens[static_cast<int64_t>(b) * V + best_v];
      const bool end_is_eos = (best_d > 0) && (eos_token_id >= 0) && (end_tok == eos_token_id);
      if (end_is_eos || len >= max_depth) {
        out_bonus_tokens[b] = (len > 0) ? tok_out[len - 1] : s_z_tok[0];
      } else {
        const int64_t bonus = s_z_tok[best_v];
        idx_out[len] = static_cast<int64_t>(b) * V + best_v;
        tok_out[len] = bonus;
        ++len;
        out_bonus_tokens[b] = bonus;
      }
      out_accept_lens[b] = len;
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

// Direct full-vocab ZE / MZE accept kernel (for un-truncated full-vocab logits
// when top_k <= 0 and top_p >= 1.0, zero temporary allocation and zero scatter).
template <typename LogitT, bool kUsePDL>
__global__ void ze_mze_tree_accept_full_logits_kernel(
    const LogitT*  __restrict__ logits,              // [bs, V, vocab]
    const int64_t* __restrict__ draft_tokens,        // [bs, V]
    const int64_t* __restrict__ positions,           // [bs, V]
    const int64_t* __restrict__ next_token,          // [bs, V]
    const int64_t* __restrict__ next_sibling,        // [bs, V]
    const int64_t* __restrict__ seeds,               // [bs]
    const float*   __restrict__ temperatures,        // [bs]
    int64_t eos_token_id,
    int32_t accept_mode,
    int64_t*       __restrict__ out_accept_tokens,   // [bs, max_depth]
    int64_t*       __restrict__ out_accept_index,    // [bs, max_depth]
    int32_t*       __restrict__ out_accept_lens,     // [bs]
    int64_t*       __restrict__ out_bonus_tokens,    // [bs]
    int V,
    int vocab,
    int max_depth) {
  PDLWaitPrimary<kUsePDL>();

  const int b = blockIdx.x;
  const int tid = threadIdx.x;  // 256 threads
  const int lane = tid & 31;
  const int warp = tid >> 5;

  __shared__ int64_t s_z_tok[MAX_V];
  __shared__ float   s_z_logit[MAX_V];
  __shared__ uint8_t s_edge_ok[MAX_V];
  __shared__ int32_t s_parent[MAX_V];
  __shared__ float   s_red_f[8];
  __shared__ int64_t s_red_i[8];
  __shared__ float   s_red_l[8];

  if (tid < V) {
    s_edge_ok[tid] = 0;
    s_parent[tid] = -1;
  }
  __syncthreads();

  if (tid < V) {
    int64_t ch = next_token[static_cast<int64_t>(b) * V + tid];
    while (ch >= 0 && ch < V) {
      s_parent[ch] = tid;
      ch = next_sibling[static_cast<int64_t>(b) * V + ch];
    }
  }
  __syncthreads();

  const float temp = temperatures[b];
  const bool is_greedy = (temp <= GREEDY_TEMP_EPS);
  const float inv_t = is_greedy ? 1.0f : (1.0f / temp);
  const uint64_t row_seed = static_cast<uint64_t>(seeds[b]);
  const bool do_mze = (!is_greedy) && (accept_mode == static_cast<int32_t>(AcceptMode::kMonotoneZE));

  for (int v = 0; v < V; ++v) {
    const LogitT* row = logits + (static_cast<int64_t>(b) * V + v) * vocab;
    const int64_t pos_key = positions[static_cast<int64_t>(b) * V + v] + 1;

    // Pass 1: find max finite logit (and greedy argmax), ignoring NaN.
    float lmax = -INFINITY;
    int64_t larg = -1;
    for (int i = tid; i < vocab; i += 256) {
      const float x = to_float(row[i]);
      if (!isnan(x) && (larg < 0 || x > lmax || (x == lmax && i < larg))) {
        lmax = x;
        larg = i;
      }
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      const float ox = __shfl_xor_sync(0xffffffffu, lmax, mask);
      const int64_t oi = __shfl_xor_sync(0xffffffffu, larg, mask);
      if (oi >= 0 && (larg < 0 || ox > lmax || (ox == lmax && oi < larg))) {
        lmax = ox;
        larg = oi;
      }
    }
    if (lane == 0) {
      s_red_f[warp] = lmax;
      s_red_i[warp] = larg;
    }
    __syncthreads();
    if (tid == 0) {
      float gm = -INFINITY;
      int64_t gi = -1;
      for (int w = 0; w < 8; ++w) {
        if (s_red_i[w] >= 0 && (gi < 0 || s_red_f[w] > gm || (s_red_f[w] == gm && s_red_i[w] < gi))) {
          gm = s_red_f[w];
          gi = s_red_i[w];
        }
      }
      if (gi < 0) {
        gi = 0;
        gm = 0.0f;
      }
      s_red_f[0] = gm;
      s_red_i[0] = gi;
      if (is_greedy) {
        s_z_tok[v] = gi;
        s_z_logit[v] = gm;
      }
    }
    __syncthreads();

    if (is_greedy) {
      continue;
    }

    const float g_max_raw = s_red_f[0];
    const int64_t g_argmax = s_red_i[0];
    const float g_max_scaled = g_max_raw * inv_t;

    // Pass 2: exponential race with -INFINITY / -1 sentinel (NaN- and underflow-safe).
    float best_race = -INFINITY;
    int64_t best_id = -1;
    float best_raw = -INFINITY;
    if (isfinite(g_max_scaled)) {
      for (int i = tid; i < vocab; i += 256) {
        const float raw = to_float(row[i]);
        if (isnan(raw) || isinf(raw)) continue;
        const float diff = raw * inv_t - g_max_scaled;
        if (diff > -40.0f) {
          const float w_i = expf(diff);
          if (w_i > 0.0f) {
            const float u = rng_u01(row_seed, pos_key, i);
            const float race = logf(u) / w_i;
            if (best_id < 0 || race > best_race || (race == best_race && i < best_id)) {
              best_race = race;
              best_id = i;
              best_raw = raw;
            }
          }
        }
      }
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      const float orace = __shfl_xor_sync(0xffffffffu, best_race, mask);
      const int64_t oid = __shfl_xor_sync(0xffffffffu, best_id, mask);
      const float oraw = __shfl_xor_sync(0xffffffffu, best_raw, mask);
      if (oid >= 0 && (best_id < 0 || orace > best_race || (orace == best_race && oid < best_id))) {
        best_race = orace;
        best_id = oid;
        best_raw = oraw;
      }
    }
    if (lane == 0) {
      s_red_f[warp] = best_race;
      s_red_i[warp] = best_id;
      s_red_l[warp] = best_raw;
    }
    __syncthreads();
    if (tid == 0) {
      float gr = -INFINITY;
      int64_t gi = -1;
      float gl = -INFINITY;
      for (int w = 0; w < 8; ++w) {
        if (s_red_i[w] >= 0 && (gi < 0 || s_red_f[w] > gr || (s_red_f[w] == gr && s_red_i[w] < gi))) {
          gr = s_red_f[w];
          gi = s_red_i[w];
          gl = s_red_l[w];
        }
      }
      if (gi < 0) {
        gi = g_argmax;
        gl = g_max_raw;
      }
      s_z_tok[v] = gi;
      s_z_logit[v] = gl;
      if (do_mze) {
        int64_t ch = next_token[static_cast<int64_t>(b) * V + v];
        while (ch >= 0 && ch < V) {
          const int64_t ch_tok = draft_tokens[static_cast<int64_t>(b) * V + ch];
          if (ch_tok == gi) {
            s_edge_ok[ch] = 1;
          } else if (ch_tok >= 0 && ch_tok < vocab) {
            if (to_float(row[ch_tok]) >= gl) {
              s_edge_ok[ch] = 1;
            }
          }
          ch = next_sibling[static_cast<int64_t>(b) * V + ch];
        }
      }
    }
    __syncthreads();
  }

  if (tid == 0) {
    int64_t* tok_out = out_accept_tokens + static_cast<int64_t>(b) * max_depth;
    int64_t* idx_out = out_accept_index + static_cast<int64_t>(b) * max_depth;
    for (int d = 0; d < max_depth; ++d) {
      tok_out[d] = 0;
      idx_out[d] = -1;
    }
    if (!do_mze) {
      int v = 0;
      int len = 0;
      while (len < max_depth) {
        const int64_t z = s_z_tok[v];
        idx_out[len] = static_cast<int64_t>(b) * V + v;
        tok_out[len] = z;
        ++len;
        if ((eos_token_id >= 0 && z == eos_token_id) || len >= max_depth) {
          out_bonus_tokens[b] = z;
          break;
        }
        int64_t matched_ch = -1;
        int64_t ch = next_token[static_cast<int64_t>(b) * V + v];
        while (ch >= 0 && ch < V) {
          if (draft_tokens[static_cast<int64_t>(b) * V + ch] == z) {
            matched_ch = ch;
            break;
          }
          ch = next_sibling[static_cast<int64_t>(b) * V + ch];
        }
        if (matched_ch < 0) {
          out_bonus_tokens[b] = z;
          break;
        }
        v = static_cast<int>(matched_ch);
      }
      out_accept_lens[b] = len;
    } else {
      uint8_t reachable[MAX_V];
      int32_t depth[MAX_V];
      reachable[0] = 1;
      depth[0] = 0;
      int best_v = 0;
      int best_d = 0;
      for (int i = 1; i < V; ++i) {
        const int p = s_parent[i];
        if (p >= 0 && reachable[p] && s_edge_ok[i]) {
          const int64_t p_tok = draft_tokens[static_cast<int64_t>(b) * V + p];
          const bool p_is_eos = (p > 0) && (eos_token_id >= 0) && (p_tok == eos_token_id);
          const int nd = depth[p] + 1;
          if (!p_is_eos && nd < max_depth) {
            reachable[i] = 1;
            depth[i] = nd;
            if (nd > best_d) {
              best_d = nd;
              best_v = i;
            }
            continue;
          }
        }
        reachable[i] = 0;
        depth[i] = -1;
      }
      int32_t path[MAX_V];
      int cur = best_v;
      for (int d = best_d; d >= 0; --d) {
        path[d] = cur;
        cur = s_parent[cur];
      }
      int len = 0;
      for (int d = 0; d < best_d && len < max_depth; ++d) {
        idx_out[len] = static_cast<int64_t>(b) * V + path[d];
        tok_out[len] = draft_tokens[static_cast<int64_t>(b) * V + path[d + 1]];
        ++len;
      }
      const int64_t end_tok = draft_tokens[static_cast<int64_t>(b) * V + best_v];
      const bool end_is_eos = (best_d > 0) && (eos_token_id >= 0) && (end_tok == eos_token_id);
      if (end_is_eos || len >= max_depth) {
        out_bonus_tokens[b] = (len > 0) ? tok_out[len - 1] : s_z_tok[0];
      } else {
        const int64_t bonus = s_z_tok[best_v];
        idx_out[len] = static_cast<int64_t>(b) * V + best_v;
        tok_out[len] = bonus;
        ++len;
        out_bonus_tokens[b] = bonus;
      }
      out_accept_lens[b] = len;
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

// ============================================================================
// Zero-Allocation Two-Step Top-K / Top-P Filtered Full-Logits ZE/MZE Accept
//   Replaces the 1.15 GiB full-vocab sort on default top_p < 1.0, top_k = -1!
//   - Fast path (>99.9% of rows, ~30 us, <0.5 MB): checks if K_probe<=256
//     cumulative softmax mass >= top_p * Z_full and runs exact nucleus ZE/MZE
//     in SMEM with full-vocab denominator Z_full.
//   - Rare exact fallback (0 extra global VRAM, 0 host syncs): 4-pass 256-bin
//     IEEE-754 sortable radix select/mass-threshold over vocab with exact
//     ascending-ID tie budgets matching stable descending sort.
// ============================================================================
__device__ __forceinline__ uint32_t float_to_sortable_u32_tree(float x) {
  if (x == 0.0f) x = 0.0f;  // canonicalize -0.0f -> +0.0f
  const uint32_t u = __float_as_uint(x);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float sortable_u32_to_float_tree(uint32_t ord) {
  const uint32_t u = (ord & 0x80000000u) ? (ord & 0x7FFFFFFFu) : ~ord;
  return __uint_as_float(u);
}

template <typename ScoreT, bool kUsePDL>
__global__ void ze_mze_node_filtered_race_kernel(
    const ScoreT* __restrict__ logits,       // [bs, V, vocab]
    const ScoreT* __restrict__ topk_vals,    // [bs, V, K_probe] or nullptr
    const int64_t* __restrict__ topk_ids,    // [bs, V, K_probe] or nullptr
    const int64_t* __restrict__ draft_tokens,
    const int64_t* __restrict__ positions,
    const int64_t* __restrict__ next_token,
    const int64_t* __restrict__ next_sibling,
    const int64_t* __restrict__ seeds,
    const float* __restrict__ temperatures,
    const int32_t* __restrict__ top_ks,
    const float* __restrict__ top_ps,
    int accept_mode,
    int64_t* __restrict__ out_node_z_tok,    // [bs, V]
    uint8_t* __restrict__ out_node_edge_ok,  // [bs, V]
    int V,
    int vocab,
    int K_probe) {
  const int b = static_cast<int>(blockIdx.x);
  const int v = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  PDLWaitPrimary<kUsePDL>();

  const float temp = temperatures[b];
  const bool is_greedy = (temp <= GREEDY_TEMP_EPS);
  const float inv_t = is_greedy ? 1.0f : (1.0f / temp);
  const int req_tk = top_ks[b];
  const float req_tp = top_ps[b];
  const bool has_tk = (!is_greedy) && (req_tk > 0) && (req_tk < vocab);
  const bool has_tp = (!is_greedy) && (req_tp > 0.0f) && (req_tp < 1.0f);
  const bool do_mze = (accept_mode == static_cast<int>(AcceptMode::kMonotoneZE)) && !is_greedy;
  const int64_t row_seed = seeds[b];
  const int64_t pos_key = positions[static_cast<int64_t>(b) * V + v] + 1;

  const ScoreT* row =
      logits + (static_cast<int64_t>(b) * V + v) * static_cast<int64_t>(vocab);

  __shared__ float s_red_f[8];
  __shared__ int64_t s_red_i[8];
  __shared__ float s_red_l[8];
  __shared__ uint32_t s_cnt[256];
  __shared__ float s_mass[256];
  __shared__ float s_p256[256];
  __shared__ int s_warp_cnt[8];
  __shared__ int s_has_nan;
  __shared__ float s_gmax;
  __shared__ int64_t s_gargmax;
  __shared__ float s_z_full;
  __shared__ float s_z_surv;
  __shared__ int s_fast_ok;
  __shared__ uint32_t s_ord_tau_k;
  __shared__ int s_tk_tie_budget;
  __shared__ uint32_t s_ord_tau_p;
  __shared__ int s_tp_tie_budget;
  __shared__ uint32_t s_pref_val;
  __shared__ uint32_t s_pref_mask;
  __shared__ int s_rem_k;
  __shared__ float s_rem_mass;
  __shared__ float s_mass_gt;
  __shared__ int s_num_ch;
  __shared__ int s_ch_idx[MAX_V];
  __shared__ int64_t s_ch_tok[MAX_V];
  __shared__ uint8_t s_ch_kept[MAX_V];

  if (tid == 0) {
    s_has_nan = 0;
    s_fast_ok = 0;
    s_num_ch = 0;
    if (do_mze) {
      int64_t ch = next_token[static_cast<int64_t>(b) * V + v];
      while (ch >= 0 && ch < V && s_num_ch < MAX_V) {
        s_ch_idx[s_num_ch] = static_cast<int>(ch);
        s_ch_tok[s_num_ch] = draft_tokens[static_cast<int64_t>(b) * V + ch];
        s_ch_kept[s_num_ch] = 0;
        out_node_edge_ok[static_cast<int64_t>(b) * V + ch] = 0;
        ++s_num_ch;
        ch = next_sibling[static_cast<int64_t>(b) * V + ch];
      }
    }
  }
  __syncthreads();

  // Pass 1: find finite max logit, argmax, and detect any NaN in this row.
  float lmax = -INFINITY;
  int64_t larg = -1;
  int lnan = 0;
  for (int i = tid; i < vocab; i += 256) {
    const float x = to_float(row[i]);
    if (isnan(x)) {
      lnan = 1;
    } else if (isfinite(x)) {
      if (larg < 0 || x > lmax || (x == lmax && i < larg)) {
        lmax = x;
        larg = i;
      }
    }
  }
  if (lnan) {
    atomicOr(&s_has_nan, 1);
  }
  #pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    const float ox = __shfl_xor_sync(0xffffffffu, lmax, mask);
    const int64_t oi = __shfl_xor_sync(0xffffffffu, larg, mask);
    if (oi >= 0 && (larg < 0 || ox > lmax || (ox == lmax && oi < larg))) {
      lmax = ox;
      larg = oi;
    }
  }
  if (lane == 0) {
    s_red_f[warp] = lmax;
    s_red_i[warp] = larg;
  }
  __syncthreads();
  if (tid == 0) {
    float gm = -INFINITY;
    int64_t gi = -1;
    for (int w = 0; w < 8; ++w) {
      if (s_red_i[w] >= 0 &&
          (gi < 0 || s_red_f[w] > gm || (s_red_f[w] == gm && s_red_i[w] < gi))) {
        gm = s_red_f[w];
        gi = s_red_i[w];
      }
    }
    if (gi < 0) {
      gi = 0;
      gm = 0.0f;
    }
    s_gmax = gm;
    s_gargmax = gi;
    if (is_greedy) {
      out_node_z_tok[static_cast<int64_t>(b) * V + v] = gi;
    }
  }
  __syncthreads();

  if (is_greedy) {
    PDLTriggerSecondary<kUsePDL>();
    return;
  }

  const float g_max_raw = s_gmax;
  const int64_t g_argmax = s_gargmax;
  const float g_max_scaled = g_max_raw * inv_t;

  // Unfiltered stochastic row inside a mixed batch: direct 1-pass exponential race.
  if (!has_tk && !has_tp) {
    float best_race = -INFINITY;
    int64_t best_id = -1;
    float best_raw = -INFINITY;
    if (isfinite(g_max_scaled)) {
      for (int i = tid; i < vocab; i += 256) {
        const float raw = to_float(row[i]);
        if (!isfinite(raw)) continue;
        const float diff = raw * inv_t - g_max_scaled;
        if (diff > -40.0f) {
          const float w_i = expf(diff);
          if (w_i > 0.0f) {
            const float u = rng_u01(row_seed, pos_key, i);
            const float race = logf(u) / w_i;
            if (best_id < 0 || race > best_race || (race == best_race && i < best_id)) {
              best_race = race;
              best_id = i;
              best_raw = raw;
            }
          }
        }
      }
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      const float orace = __shfl_xor_sync(0xffffffffu, best_race, mask);
      const int64_t oid = __shfl_xor_sync(0xffffffffu, best_id, mask);
      const float oraw = __shfl_xor_sync(0xffffffffu, best_raw, mask);
      if (oid >= 0 && (best_id < 0 || orace > best_race || (orace == best_race && oid < best_id))) {
        best_race = orace;
        best_id = oid;
        best_raw = oraw;
      }
    }
    if (lane == 0) {
      s_red_f[warp] = best_race;
      s_red_i[warp] = best_id;
      s_red_l[warp] = best_raw;
    }
    __syncthreads();
    if (tid == 0) {
      float gr = -INFINITY;
      int64_t gi = -1;
      float gl = -INFINITY;
      for (int w = 0; w < 8; ++w) {
        if (s_red_i[w] >= 0 && (gi < 0 || s_red_f[w] > gr || (s_red_f[w] == gr && s_red_i[w] < gi))) {
          gr = s_red_f[w];
          gi = s_red_i[w];
          gl = s_red_l[w];
        }
      }
      if (gi < 0) {
        gi = g_argmax;
        gl = g_max_raw;
      }
      out_node_z_tok[static_cast<int64_t>(b) * V + v] = gi;
      if (do_mze) {
        for (int c = 0; c < s_num_ch; ++c) {
          const int64_t ct = s_ch_tok[c];
          if (ct == gi) {
            out_node_edge_ok[static_cast<int64_t>(b) * V + s_ch_idx[c]] = 1;
          } else if (ct >= 0 && ct < vocab) {
            const float cr = to_float(row[ct]);
            if (isfinite(cr) && cr >= gl) {
              out_node_edge_ok[static_cast<int64_t>(b) * V + s_ch_idx[c]] = 1;
            }
          }
        }
      }
    }
    __syncthreads();
    PDLTriggerSecondary<kUsePDL>();
    return;
  }

  // Compute full-vocab unnormalized softmax partition Z_full when top_p is active without top_k.
  if (has_tp && !has_tk) {
    float lsum = 0.0f;
    if (isfinite(g_max_scaled)) {
      for (int i = tid; i < vocab; i += 256) {
        const float raw = to_float(row[i]);
        if (!isfinite(raw)) continue;
        const float diff = raw * inv_t - g_max_scaled;
        if (diff > -80.0f) {
          lsum += expf(diff);
        }
      }
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      lsum += __shfl_xor_sync(0xffffffffu, lsum, mask);
    }
    if (lane == 0) s_red_f[warp] = lsum;
    __syncthreads();
    if (tid == 0) {
      float zf = 0.0f;
      for (int w = 0; w < 8; ++w) zf += s_red_f[w];
      s_z_full = fmaxf(zf, 1e-30f);
    }
    __syncthreads();
  }

  // Fast Path (covers >99.9% of top_p < 1.0, top_k = -1 AND all 1 <= top_k <= K_probe rows):
  // Test compact K_probe <= 256 in SMEM before ever touching the 4-pass radix fallback.
  const bool can_try_probe =
      (topk_vals != nullptr) && (topk_ids != nullptr) && (K_probe > 0) &&
      (s_has_nan == 0) && ((has_tk && req_tk <= K_probe) || (!has_tk && has_tp));
  if (can_try_probe) {
    const int64_t pbase = (static_cast<int64_t>(b) * V + v) * static_cast<int64_t>(K_probe);
    const int eff_k = has_tk ? req_tk : K_probe;
    float tv = -INFINITY;
    int64_t tid_tok = -1;
    float w = 0.0f;
    if (tid < eff_k) {
      tv = to_float(topk_vals[pbase + tid]);
      tid_tok = topk_ids[pbase + tid];
      if (isfinite(tv) && isfinite(g_max_scaled)) {
        const float diff = tv * inv_t - g_max_scaled;
        w = (diff > -80.0f) ? expf(diff) : 0.0f;
      }
    }
    s_p256[tid] = w;
    __syncthreads();
    if (tid == 0) {
      float running = 0.0f;
      for (int k = 0; k < eff_k; ++k) {
        s_mass[k] = running;  // exclusive prefix sum
        running += s_p256[k];
      }
      if (has_tk) {
        s_z_surv = fmaxf(running, 1e-30f);
        s_fast_ok = 1;
      } else {
        s_z_surv = s_z_full;
        s_fast_ok = (running >= req_tp * s_z_full * (1.0f + 1e-5f)) ? 1 : 0;
      }
    }
    __syncthreads();
    if (s_fast_ok) {
      const float target_mass = req_tp * s_z_surv;
      const bool kept =
          (tid < eff_k) && isfinite(tv) &&
          (!has_tp || tid == 0 || s_mass[tid] < target_mass);
      float race = -INFINITY;
      int64_t win_id = -1;
      float win_raw = -INFINITY;
      if (kept && w > 0.0f) {
        const float u = rng_u01(row_seed, pos_key, tid_tok);
        race = logf(u) / w;
        win_id = tid_tok;
        win_raw = tv;
      }
      #pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) {
        const float orace = __shfl_xor_sync(0xffffffffu, race, mask);
        const int64_t oid = __shfl_xor_sync(0xffffffffu, win_id, mask);
        const float oraw = __shfl_xor_sync(0xffffffffu, win_raw, mask);
        if (oid >= 0 && (win_id < 0 || orace > race || (orace == race && oid < win_id))) {
          race = orace;
          win_id = oid;
          win_raw = oraw;
        }
      }
      if (lane == 0) {
        s_red_f[warp] = race;
        s_red_i[warp] = win_id;
        s_red_l[warp] = win_raw;
      }
      if (do_mze && kept) {
        for (int c = 0; c < s_num_ch; ++c) {
          if (tid_tok == s_ch_tok[c]) {
            s_ch_kept[c] = 1;
          }
        }
      }
      __syncthreads();
      if (tid == 0) {
        float gr = -INFINITY;
        int64_t gi = -1;
        float gl = -INFINITY;
        for (int wk = 0; wk < 8; ++wk) {
          if (s_red_i[wk] >= 0 && (gi < 0 || s_red_f[wk] > gr || (s_red_f[wk] == gr && s_red_i[wk] < gi))) {
            gr = s_red_f[wk];
            gi = s_red_i[wk];
            gl = s_red_l[wk];
          }
        }
        if (gi < 0) {
          gi = g_argmax;
          gl = g_max_raw;
        }
        out_node_z_tok[static_cast<int64_t>(b) * V + v] = gi;
        if (do_mze) {
          for (int c = 0; c < s_num_ch; ++c) {
            const int64_t ct = s_ch_tok[c];
            if (ct == gi) {
              out_node_edge_ok[static_cast<int64_t>(b) * V + s_ch_idx[c]] = 1;
            } else if (s_ch_kept[c] && ct >= 0 && ct < vocab) {
              const float cr = to_float(row[ct]);
              if (isfinite(cr) && cr >= gl) {
                out_node_edge_ok[static_cast<int64_t>(b) * V + s_ch_idx[c]] = 1;
              }
            }
          }
        }
      }
      __syncthreads();
      PDLTriggerSecondary<kUsePDL>();
      return;
    }
  }

  // Rare Exact Fallback (0 extra global memory, 0 host syncs):
  // 4-pass 256-bin IEEE-754 sortable radix select for top_k and/or top_p.
  if (tid == 0) {
    s_ord_tau_k = 0u;
    s_tk_tie_budget = vocab;
    s_ord_tau_p = 0u;
    s_tp_tie_budget = vocab;
  }
  __syncthreads();

  if (has_tk) {
    if (tid == 0) {
      s_pref_val = 0u;
      s_pref_mask = 0u;
      s_rem_k = req_tk;
    }
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
      s_cnt[tid] = 0u;
      __syncthreads();
      const uint32_t pv = s_pref_val;
      const uint32_t pm = s_pref_mask;
      for (int i = tid; i < vocab; i += 256) {
        const float raw = to_float(row[i]);
        if (!isfinite(raw)) continue;
        const uint32_t ord = float_to_sortable_u32_tree(raw);
        if ((ord & pm) == pv) {
          atomicAdd(&s_cnt[(ord >> shift) & 0xFFu], 1u);
        }
      }
      __syncthreads();
      if (tid == 0) {
        int acc = 0;
        uint32_t chosen = 0u;
        for (int bin = 255; bin >= 0; --bin) {
          const int c = static_cast<int>(s_cnt[bin]);
          if (acc + c >= s_rem_k) {
            chosen = static_cast<uint32_t>(bin);
            break;
          }
          acc += c;
        }
        s_pref_val = pv | (chosen << shift);
        s_pref_mask = pm | (0xFFu << shift);
        s_rem_k -= acc;
      }
      __syncthreads();
    }
    if (tid == 0) {
      s_ord_tau_k = s_pref_val;
      s_tk_tie_budget = (s_rem_k > 0) ? s_rem_k : 0;
    }
    __syncthreads();
  }

  // Compute exact partition sum Z_surv over elements surviving top_k (when top_p is active).
  if (has_tp) {
    if (!has_tk) {
      if (tid == 0) s_z_surv = s_z_full;
      __syncthreads();
    } else {
      const uint32_t ord_k = s_ord_tau_k;
      const int tk_bud = s_tk_tie_budget;
      int tk_seen = 0;
      float lsum = 0.0f;
      for (int base = 0; base < vocab; base += 256) {
        const int i = base + tid;
        const float raw = (i < vocab) ? to_float(row[i]) : 0.0f;
        const bool fin = (i < vocab) && isfinite(raw);
        const uint32_t ord = fin ? float_to_sortable_u32_tree(raw) : 0u;
        const bool is_tie = fin && (ord == ord_k);
        const uint32_t ballot = __ballot_sync(0xffffffffu, is_tie);
        if (lane == 0) s_warp_cnt[warp] = __popc(ballot);
        __syncthreads();
        int w_off = 0;
        for (int w = 0; w < warp; ++w) w_off += s_warp_cnt[w];
        const int l_off = __popc(ballot & ((1u << lane) - 1u));
        const int tie_idx = tk_seen + w_off + l_off;
        int blk_ties = 0;
        for (int w = 0; w < 8; ++w) blk_ties += s_warp_cnt[w];
        tk_seen += blk_ties;
        if (fin && (ord > ord_k || (is_tie && tie_idx < tk_bud))) {
          const float diff = raw * inv_t - g_max_scaled;
          if (diff > -80.0f) lsum += expf(diff);
        }
        __syncthreads();
      }
      #pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) {
        lsum += __shfl_xor_sync(0xffffffffu, lsum, mask);
      }
      if (lane == 0) s_red_f[warp] = lsum;
      __syncthreads();
      if (tid == 0) {
        float zs = 0.0f;
        for (int w = 0; w < 8; ++w) zs += s_red_f[w];
        s_z_surv = fmaxf(zs, 1e-30f);
      }
      __syncthreads();
    }

    // 4-pass 256-bin radix mass threshold for top_p over top_k-surviving elements.
    if (tid == 0) {
      s_pref_val = 0u;
      s_pref_mask = 0u;
      s_rem_mass = req_tp * s_z_surv;
      s_mass_gt = 0.0f;
    }
    __syncthreads();
    const uint32_t ord_k = s_ord_tau_k;
    const int tk_bud = s_tk_tie_budget;
    for (int shift = 24; shift >= 0; shift -= 8) {
      s_mass[tid] = 0.0f;
      __syncthreads();
      const uint32_t pv = s_pref_val;
      const uint32_t pm = s_pref_mask;
      int tk_seen = 0;
      for (int base = 0; base < vocab; base += 256) {
        const int i = base + tid;
        const float raw = (i < vocab) ? to_float(row[i]) : 0.0f;
        const bool fin = (i < vocab) && isfinite(raw);
        const uint32_t ord = fin ? float_to_sortable_u32_tree(raw) : 0u;
        bool surv_k = fin;
        if (has_tk) {
          const bool is_tie = fin && (ord == ord_k);
          const uint32_t ballot = __ballot_sync(0xffffffffu, is_tie);
          if (lane == 0) s_warp_cnt[warp] = __popc(ballot);
          __syncthreads();
          int w_off = 0;
          for (int w = 0; w < warp; ++w) w_off += s_warp_cnt[w];
          const int l_off = __popc(ballot & ((1u << lane) - 1u));
          const int tie_idx = tk_seen + w_off + l_off;
          int blk_ties = 0;
          for (int w = 0; w < 8; ++w) blk_ties += s_warp_cnt[w];
          tk_seen += blk_ties;
          surv_k = fin && (ord > ord_k || (is_tie && tie_idx < tk_bud));
          __syncthreads();
        }
        if (surv_k && ((ord & pm) == pv)) {
          const float diff = raw * inv_t - g_max_scaled;
          const float w_i = (diff > -80.0f) ? expf(diff) : 0.0f;
          if (w_i > 0.0f) {
            atomicAdd(&s_mass[(ord >> shift) & 0xFFu], w_i);
          }
        }
      }
      __syncthreads();
      if (tid == 0) {
        float acc = 0.0f;
        uint32_t chosen = 0u;
        int last_nz = 0;
        bool found = false;
        for (int bin = 255; bin >= 0; --bin) {
          const float m = s_mass[bin];
          if (m > 0.0f) last_nz = bin;
          if (acc + m >= s_rem_mass) {
            chosen = static_cast<uint32_t>(bin);
            found = true;
            break;
          }
          acc += m;
        }
        if (!found) {
          chosen = static_cast<uint32_t>(last_nz);
          acc = 0.0f;
          for (int bin = 255; bin > last_nz; --bin) acc += s_mass[bin];
        }
        s_pref_val = pv | (chosen << shift);
        s_pref_mask = pm | (0xFFu << shift);
        s_rem_mass = fmaxf(0.0f, s_rem_mass - acc);
        s_mass_gt += acc;
      }
      __syncthreads();
    }
    if (tid == 0) {
      s_ord_tau_p = s_pref_val;
      const float tau_p = sortable_u32_to_float_tree(s_ord_tau_p);
      const float diff_t = tau_p * inv_t - g_max_scaled;
      const float w_tie = (diff_t > -80.0f) ? expf(diff_t) : 0.0f;
      const float target = req_tp * s_z_surv;
      if (s_mass_gt >= target) {
        s_tp_tie_budget = (s_mass_gt == 0.0f) ? 1 : 0;
      } else if (w_tie > 0.0f) {
        int bud = static_cast<int>(ceilf((target - s_mass_gt) / w_tie));
        if (bud < 1) bud = 1;
        while (bud > 1 && (s_mass_gt + static_cast<float>(bud - 1) * w_tie >= target)) {
          --bud;
        }
        s_tp_tie_budget = bud;
      } else {
        s_tp_tie_budget = 1;
      }
    }
    __syncthreads();
  }

  // Final coalesced pass: exact ZE exponential race + MZE child keep tracking.
  const uint32_t ord_k = s_ord_tau_k;
  const int tk_bud = s_tk_tie_budget;
  const uint32_t ord_p = s_ord_tau_p;
  const int tp_bud = s_tp_tie_budget;
  int tk_seen = 0;
  int tp_seen = 0;
  float best_race = -INFINITY;
  int64_t best_id = -1;
  float best_raw = -INFINITY;

  for (int base = 0; base < vocab; base += 256) {
    const int i = base + tid;
    const float raw = (i < vocab) ? to_float(row[i]) : 0.0f;
    const bool fin = (i < vocab) && isfinite(raw);
    const uint32_t ord = fin ? float_to_sortable_u32_tree(raw) : 0u;
    bool kept = fin;

    if (has_tk) {
      const bool is_tie_k = fin && (ord == ord_k);
      const uint32_t b_k = __ballot_sync(0xffffffffu, is_tie_k);
      if (lane == 0) s_warp_cnt[warp] = __popc(b_k);
      __syncthreads();
      int w_off = 0;
      for (int w = 0; w < warp; ++w) w_off += s_warp_cnt[w];
      const int l_off = __popc(b_k & ((1u << lane) - 1u));
      const int tie_idx = tk_seen + w_off + l_off;
      int blk_ties = 0;
      for (int w = 0; w < 8; ++w) blk_ties += s_warp_cnt[w];
      tk_seen += blk_ties;
      kept = fin && (ord > ord_k || (is_tie_k && tie_idx < tk_bud));
      __syncthreads();
    }
    if (has_tp) {
      const bool is_tie_p = kept && (ord == ord_p);
      const uint32_t b_p = __ballot_sync(0xffffffffu, is_tie_p);
      if (lane == 0) s_warp_cnt[warp] = __popc(b_p);
      __syncthreads();
      int w_off = 0;
      for (int w = 0; w < warp; ++w) w_off += s_warp_cnt[w];
      const int l_off = __popc(b_p & ((1u << lane) - 1u));
      const int tie_idx = tp_seen + w_off + l_off;
      int blk_ties = 0;
      for (int w = 0; w < 8; ++w) blk_ties += s_warp_cnt[w];
      tp_seen += blk_ties;
      kept = kept && (ord > ord_p || (is_tie_p && tie_idx < tp_bud));
      __syncthreads();
    }

    if (kept) {
      if (do_mze) {
        for (int c = 0; c < s_num_ch; ++c) {
          if (i == s_ch_tok[c]) {
            s_ch_kept[c] = 1;
          }
        }
      }
      const float diff = raw * inv_t - g_max_scaled;
      if (diff > -40.0f) {
        const float w_i = expf(diff);
        if (w_i > 0.0f) {
          const float u = rng_u01(row_seed, pos_key, i);
          const float race = logf(u) / w_i;
          if (best_id < 0 || race > best_race || (race == best_race && i < best_id)) {
            best_race = race;
            best_id = i;
            best_raw = raw;
          }
        }
      }
    }
  }

  #pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    const float orace = __shfl_xor_sync(0xffffffffu, best_race, mask);
    const int64_t oid = __shfl_xor_sync(0xffffffffu, best_id, mask);
    const float oraw = __shfl_xor_sync(0xffffffffu, best_raw, mask);
    if (oid >= 0 && (best_id < 0 || orace > best_race || (orace == best_race && oid < best_id))) {
      best_race = orace;
      best_id = oid;
      best_raw = oraw;
    }
  }
  if (lane == 0) {
    s_red_f[warp] = best_race;
    s_red_i[warp] = best_id;
    s_red_l[warp] = best_raw;
  }
  __syncthreads();

  if (tid == 0) {
    float gr = -INFINITY;
    int64_t gi = -1;
    float gl = -INFINITY;
    for (int w = 0; w < 8; ++w) {
      if (s_red_i[w] >= 0 && (gi < 0 || s_red_f[w] > gr || (s_red_f[w] == gr && s_red_i[w] < gi))) {
        gr = s_red_f[w];
        gi = s_red_i[w];
        gl = s_red_l[w];
      }
    }
    if (gi < 0) {
      gi = g_argmax;
      gl = g_max_raw;
    }
    out_node_z_tok[static_cast<int64_t>(b) * V + v] = gi;
    if (do_mze) {
      for (int c = 0; c < s_num_ch; ++c) {
        const int64_t ct = s_ch_tok[c];
        if (ct == gi) {
          out_node_edge_ok[static_cast<int64_t>(b) * V + s_ch_idx[c]] = 1;
        } else if (s_ch_kept[c] && ct >= 0 && ct < vocab) {
          const float cr = to_float(row[ct]);
          if (isfinite(cr) && cr >= gl) {
            out_node_edge_ok[static_cast<int64_t>(b) * V + s_ch_idx[c]] = 1;
          }
        }
      }
    }
  }
  __syncthreads();
  PDLTriggerSecondary<kUsePDL>();
}

template <bool kUsePDL>
__global__ void ze_mze_tree_walk_from_nodes_kernel(
    const int64_t* __restrict__ node_z_tok,
    const uint8_t* __restrict__ node_edge_ok,
    const int64_t* __restrict__ draft_tokens,
    const int64_t* __restrict__ next_token,
    const int64_t* __restrict__ next_sibling,
    const float* __restrict__ temperatures,
    int64_t eos_token_id,
    int accept_mode,
    int64_t* __restrict__ out_accept_tokens,
    int64_t* __restrict__ out_accept_index,
    int32_t* __restrict__ out_accept_lens,
    int64_t* __restrict__ out_bonus_tokens,
    int V,
    int max_depth) {
  const int b = static_cast<int>(blockIdx.x);
  PDLWaitPrimary<kUsePDL>();

  const bool do_mze =
      (accept_mode == static_cast<int>(AcceptMode::kMonotoneZE)) &&
      (temperatures[b] > GREEDY_TEMP_EPS);

  int64_t* tok_out = out_accept_tokens + static_cast<int64_t>(b) * max_depth;
  int64_t* idx_out = out_accept_index + static_cast<int64_t>(b) * max_depth;
  for (int d = 0; d < max_depth; ++d) {
    tok_out[d] = 0;
    idx_out[d] = -1;
  }

  const int64_t row_off = static_cast<int64_t>(b) * V;
  if (!do_mze) {
    int v = 0;
    int len = 0;
    while (len < max_depth) {
      const int64_t z = node_z_tok[row_off + v];
      idx_out[len] = row_off + v;
      tok_out[len] = z;
      ++len;
      if ((eos_token_id >= 0 && z == eos_token_id) || len >= max_depth) {
        out_bonus_tokens[b] = z;
        break;
      }
      int64_t matched_ch = -1;
      int64_t ch = next_token[row_off + v];
      while (ch >= 0 && ch < V) {
        if (draft_tokens[row_off + ch] == z) {
          matched_ch = ch;
          break;
        }
        ch = next_sibling[row_off + ch];
      }
      if (matched_ch < 0) {
        out_bonus_tokens[b] = z;
        break;
      }
      v = static_cast<int>(matched_ch);
    }
    out_accept_lens[b] = len;
  } else {
    int32_t parent[MAX_V];
    for (int i = 0; i < V; ++i) parent[i] = -1;
    for (int u = 0; u < V; ++u) {
      int64_t ch = next_token[row_off + u];
      while (ch >= 0 && ch < V) {
        parent[ch] = u;
        ch = next_sibling[row_off + ch];
      }
    }
    uint8_t reachable[MAX_V];
    int32_t depth[MAX_V];
    reachable[0] = 1;
    depth[0] = 0;
    int best_v = 0;
    int best_d = 0;
    for (int i = 1; i < V; ++i) {
      const int p = parent[i];
      if (p >= 0 && reachable[p] && node_edge_ok[row_off + i]) {
        const int64_t p_tok = draft_tokens[row_off + p];
        const bool p_is_eos = (p > 0) && (eos_token_id >= 0) && (p_tok == eos_token_id);
        const int nd = depth[p] + 1;
        if (!p_is_eos && nd < max_depth) {
          reachable[i] = 1;
          depth[i] = nd;
          if (nd > best_d) {
            best_d = nd;
            best_v = i;
          }
          continue;
        }
      }
      reachable[i] = 0;
      depth[i] = -1;
    }
    int32_t path[MAX_V];
    int cur = best_v;
    for (int d = best_d; d >= 0; --d) {
      path[d] = cur;
      cur = parent[cur];
    }
    int len = 0;
    for (int d = 0; d < best_d && len < max_depth; ++d) {
      idx_out[len] = row_off + path[d];
      tok_out[len] = draft_tokens[row_off + path[d + 1]];
      ++len;
    }
    const int64_t end_tok = draft_tokens[row_off + best_v];
    const bool end_is_eos = (best_d > 0) && (eos_token_id >= 0) && (end_tok == eos_token_id);
    if (end_is_eos || len >= max_depth) {
      out_bonus_tokens[b] = (len > 0) ? tok_out[len - 1] : node_z_tok[row_off];
    } else {
      const int64_t bonus = node_z_tok[row_off + best_v];
      idx_out[len] = row_off + best_v;
      tok_out[len] = bonus;
      ++len;
      out_bonus_tokens[b] = bonus;
    }
    out_accept_lens[b] = len;
  }
  PDLTriggerSecondary<kUsePDL>();
}

// ============================================================================
// 3. Layer 8: < 2 MB GPU Token Recycling (Update + BFS Tree Extraction)
// ============================================================================

// Deterministic race-free single-CTA chunked last-writer-wins update kernel.
// Processes N updates in chunks of 256, deduplicating target rows in SMEM so
// duplicate tokens or hash collisions never tear adj_keys[row] + adj_matrix[row].
template <bool kUsePDL>
__global__ void token_recycling_update_kernel(
    const int64_t* __restrict__ prev_tokens,     // [N]
    const int64_t* __restrict__ topk_next_ids,   // [N, K_in] (K_in <= 8)
    int32_t*       __restrict__ adj_matrix,      // [num_rows, 8]
    int32_t*       __restrict__ adj_keys,        // [num_rows] or nullptr (direct indexing)
    int N,
    int K_in,
    int num_rows) {
  PDLWaitPrimary<kUsePDL>();
  const int tid = threadIdx.x;  // 256 threads in a single CTA
  __shared__ int32_t s_rows[256];

  for (int base = 0; base < N; base += 256) {
    const int chunk_n = min(256, N - base);
    const int idx = base + tid;
    int64_t tok = -1;
    int32_t my_row = -1;
    if (tid < chunk_n) {
      tok = prev_tokens[idx];
      if (tok >= 0) {
        if (adj_keys != nullptr) {
          my_row = static_cast<int32_t>(hash_tok_slot(tok, num_rows));
        } else if (tok < num_rows) {
          my_row = static_cast<int32_t>(tok);
        }
      }
    }
    s_rows[tid] = my_row;
    __syncthreads();

    if (tid < chunk_n && my_row >= 0) {
      bool is_last_writer = true;
      for (int j = tid + 1; j < chunk_n; ++j) {
        if (s_rows[j] == my_row) {
          is_last_writer = false;
          break;
        }
      }
      if (is_last_writer) {
        if (adj_keys != nullptr) {
          adj_keys[my_row] = static_cast<int32_t>(tok);
        }
        int32_t* dst = adj_matrix + static_cast<int64_t>(my_row) * TOKEN_RECYCLE_DEG;
        const int64_t* src = topk_next_ids + static_cast<int64_t>(idx) * K_in;
        #pragma unroll
        for (int c = 0; c < TOKEN_RECYCLE_DEG; ++c) {
          dst[c] = (c < K_in) ? static_cast<int32_t>(src[c]) : -1;
        }
      }
    }
    __syncthreads();
  }
  PDLTriggerSecondary<kUsePDL>();
}

// Unified SplitMix64 linear chain extractor matching token_recycling_update_kernel
// and token_recycling_draft_tree_kernel bit-for-bit (zero Knuth hash mismatch).
template <bool kUsePDL>
__global__ void token_recycling_draft_linear_chain_kernel(
    const int64_t* __restrict__ anchor_ids,   // [bs]
    const int32_t* __restrict__ adj_matrix,   // [num_rows, 8]
    const int32_t* __restrict__ adj_keys,     // [num_rows] or nullptr
    int64_t*       __restrict__ out_chain,    // [bs, max_len]
    int32_t*       __restrict__ out_lens,     // [bs]
    int bs,
    int num_rows,
    int max_len) {
  PDLWaitPrimary<kUsePDL>();
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= bs) {
    PDLTriggerSecondary<kUsePDL>();
    return;
  }
  const int64_t anc = anchor_ids[b];
  int64_t* dst = out_chain + static_cast<int64_t>(b) * max_len;
  int64_t seen[MAX_V];
  const int cap = min(max_len, MAX_V - 1);
  int64_t cur = anc;
  seen[0] = anc;
  int written = 0;
  bool alive = (anc >= 0);

  for (int step = 0; step < max_len; ++step) {
    int64_t nxt = -1;
    if (alive && step < cap) {
      int32_t row = -1;
      if (adj_keys != nullptr) {
        const int32_t slot = static_cast<int32_t>(hash_tok_slot(cur, num_rows));
        if (adj_keys[slot] == static_cast<int32_t>(cur)) {
          row = slot;
        }
      } else if (cur >= 0 && cur < num_rows) {
        row = static_cast<int32_t>(cur);
      }
      if (row >= 0) {
        nxt = static_cast<int64_t>(adj_matrix[static_cast<int64_t>(row) * TOKEN_RECYCLE_DEG]);
      }
      if (nxt >= 0) {
        for (int s = 0; s <= written; ++s) {
          if (seen[s] == nxt) {
            nxt = -1;
            break;
          }
        }
      }
    }
    if (nxt >= 0) {
      dst[step] = nxt;
      ++written;
      seen[written] = nxt;
      cur = nxt;
    } else {
      dst[step] = anc;
      alive = false;
    }
  }
  out_lens[b] = written;
  PDLTriggerSecondary<kUsePDL>();
}

template <bool kUsePDL>
__global__ void token_recycling_draft_tree_kernel(
    const int64_t* __restrict__ anchor_ids,        // [bs]
    const int64_t* __restrict__ prefix_lens,       // [bs]
    const int32_t* __restrict__ adj_matrix,        // [num_rows, 8]
    const int32_t* __restrict__ adj_keys,          // [num_rows] or nullptr
    const int64_t* __restrict__ ff_tokens,         // [bs, V-1] or nullptr
    const int32_t* __restrict__ ff_lens,           // [bs] or nullptr
    const int64_t* __restrict__ suffix_tokens,     // [bs, V-1] or nullptr
    const int32_t* __restrict__ suffix_lens,       // [bs] or nullptr
    int64_t*       __restrict__ out_draft_tokens,  // [bs, V]
    int64_t*       __restrict__ out_positions,     // [bs, V]
    int64_t*       __restrict__ out_ret_index,     // [bs, V]
    int64_t*       __restrict__ out_next_token,    // [bs, V]
    int64_t*       __restrict__ out_next_sibling,  // [bs, V]
    bool*          __restrict__ out_local_mask,    // [bs, V, V]
    int32_t*       __restrict__ out_valid_nodes,   // [bs]
    int num_rows,
    int V) {
  PDLWaitPrimary<kUsePDL>();
  const int b = blockIdx.x;
  const int tid = threadIdx.x;  // 128 threads
  const int lane = tid & 31;
  const int warp = tid >> 5;

  __shared__ int64_t node_tok[MAX_V];
  __shared__ int32_t node_parent[MAX_V];
  __shared__ int32_t node_depth[MAX_V];
  __shared__ float   node_score[MAX_V];
  __shared__ float   s_edge[MAX_V][TOKEN_RECYCLE_DEG];
  __shared__ int64_t s_edge_tok[MAX_V][TOKEN_RECYCLE_DEG];
  __shared__ int32_t num_nodes;
  __shared__ int32_t valid_count;

  const float kRankLogW[TOKEN_RECYCLE_DEG] = {
      -0.43078f,  // log(0.65)
      -1.38629f,  // log(0.25)
      -1.96611f,  // log(0.14)
      -2.40795f,  // log(0.09)
      -2.81341f,  // log(0.06)
      -3.21888f,  // log(0.04)
      -3.50656f,  // log(0.03)
      -3.91202f,  // log(0.02)
  };

  auto load_adj_row = [&](int64_t tok, int32_t out_cands[TOKEN_RECYCLE_DEG]) {
    #pragma unroll
    for (int r = 0; r < TOKEN_RECYCLE_DEG; ++r) out_cands[r] = -1;
    if (tok < 0) return;
    int32_t row = -1;
    if (adj_keys != nullptr) {
      const int32_t slot = static_cast<int32_t>(hash_tok_slot(tok, num_rows));
      if (adj_keys[slot] == static_cast<int32_t>(tok)) {
        row = slot;
      }
    } else if (tok < num_rows) {
      row = static_cast<int32_t>(tok);
    }
    if (row >= 0) {
      const int32_t* src = adj_matrix + static_cast<int64_t>(row) * TOKEN_RECYCLE_DEG;
      #pragma unroll
      for (int r = 0; r < TOKEN_RECYCLE_DEG; ++r) {
        out_cands[r] = src[r];
      }
    }
  };

  if (warp == 0) {
    const int flen = (ff_tokens != nullptr && ff_lens != nullptr)
                         ? min(max(ff_lens[b], 0), V - 1)
                         : 0;
    const int slen = (suffix_tokens != nullptr && suffix_lens != nullptr)
                         ? min(max(suffix_lens[b], 0), V - 1)
                         : 0;

    if (lane == 0) {
      node_tok[0] = anchor_ids[b];
      node_parent[0] = -1;
      node_depth[0] = 0;
      node_score[0] = 0.0f;
      num_nodes = 1;

      if (flen > 0) {
        const int64_t* f_row = ff_tokens + static_cast<int64_t>(b) * (V - 1);
        for (int d = 0; d < flen && num_nodes < V; ++d) {
          const int idx = num_nodes++;
          node_tok[idx] = f_row[d];
          node_parent[idx] = idx - 1;
          node_depth[idx] = d + 1;
          node_score[idx] = 0.0f;
        }
      }
      if (slen > 0 && num_nodes < V) {
        const int64_t* s_row = suffix_tokens + static_cast<int64_t>(b) * (V - 1);
        bool compat = true;
        for (int d = 0; d < flen; ++d) {
          if (d >= slen || s_row[d] != node_tok[d + 1]) {
            compat = false;
            break;
          }
        }
        if (compat) {
          for (int d = flen; d < slen && num_nodes < V; ++d) {
            const int idx = num_nodes++;
            node_tok[idx] = s_row[d];
            node_parent[idx] = idx - 1;
            node_depth[idx] = d + 1;
            node_score[idx] = -0.15f * static_cast<float>(d - flen + 1);
          }
        }
      }
      valid_count = num_nodes;
    }
    __syncwarp(0xffffffffu);

    const int init_n = num_nodes;
    for (int edge = lane; edge < init_n * TOKEN_RECYCLE_DEG; edge += 32) {
      const int u = edge / TOKEN_RECYCLE_DEG;
      const int r = edge % TOKEN_RECYCLE_DEG;
      float sc = NEG_INF;
      int64_t ctok = -1;
      if (node_depth[u] >= flen) {
        int32_t cands[TOKEN_RECYCLE_DEG];
        load_adj_row(node_tok[u], cands);
        const int32_t cand = cands[r];
        if (cand >= 0) {
          bool dup = false;
          for (int w = u + 1; w < init_n; ++w) {
            if (node_parent[w] == u && node_tok[w] == cand) {
              dup = true;
              break;
            }
          }
          for (int prev_r = 0; prev_r < r; ++prev_r) {
            if (cands[prev_r] == cand) {
              dup = true;
              break;
            }
          }
          if (!dup) {
            sc = node_score[u] + kRankLogW[r];
            ctok = static_cast<int64_t>(cand);
          }
        }
      }
      s_edge[u][r] = sc;
      s_edge_tok[u][r] = ctok;
    }
    __syncwarp(0xffffffffu);

    int cur_n = init_n;
    while (cur_n < V) {
      const int total_edges = cur_n * TOKEN_RECYCLE_DEG;
      float best_sc = NEG_INF;
      int32_t best_key = -1;
      for (int edge = lane; edge < total_edges; edge += 32) {
        const float sc = s_edge[edge / TOKEN_RECYCLE_DEG][edge % TOKEN_RECYCLE_DEG];
        if (sc > NEG_INF &&
            (sc > best_sc || (sc == best_sc && (best_key < 0 || edge < best_key)))) {
          best_sc = sc;
          best_key = edge;
        }
      }
      #pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) {
        const float o_sc = __shfl_xor_sync(0xffffffffu, best_sc, mask);
        const int32_t o_key = __shfl_xor_sync(0xffffffffu, best_key, mask);
        if (o_key >= 0 &&
            (best_key < 0 || o_sc > best_sc || (o_sc == best_sc && o_key < best_key))) {
          best_sc = o_sc;
          best_key = o_key;
        }
      }

      const int idx = cur_n;
      if (best_key < 0) {
        if (lane == 0) {
          // Cold-start deterministic linear padding (distinct sibling guarantee).
          node_tok[idx] = anchor_ids[b];
          node_parent[idx] = idx - 1;
          node_depth[idx] = node_depth[idx - 1] + 1;
          node_score[idx] = NEG_INF;
          num_nodes = idx + 1;
        }
        if (lane < TOKEN_RECYCLE_DEG) {
          s_edge[idx][lane] = NEG_INF;
          s_edge_tok[idx][lane] = -1;
        }
      } else {
        const int u = best_key / TOKEN_RECYCLE_DEG;
        const int r = best_key % TOKEN_RECYCLE_DEG;
        const int64_t tok = s_edge_tok[u][r];
        if (lane == 0) {
          node_tok[idx] = tok;
          node_parent[idx] = u;
          node_depth[idx] = node_depth[u] + 1;
          node_score[idx] = best_sc;
          num_nodes = idx + 1;
          valid_count = valid_count + 1;
        }
        if (lane < TOKEN_RECYCLE_DEG) {
          if (s_edge_tok[u][lane] == tok) {
            s_edge[u][lane] = NEG_INF;
          }
          int32_t cands[TOKEN_RECYCLE_DEG];
          load_adj_row(tok, cands);
          const int32_t cand = cands[lane];
          bool dup = (cand < 0);
          for (int prev_r = 0; prev_r < lane && !dup; ++prev_r) {
            if (cands[prev_r] == cand) dup = true;
          }
          s_edge[idx][lane] = dup ? NEG_INF : (best_sc + kRankLogW[lane]);
          s_edge_tok[idx][lane] = dup ? -1 : static_cast<int64_t>(cand);
        }
      }
      cur_n = idx + 1;
      __syncwarp(0xffffffffu);
    }
  }
  __syncthreads();

  if (tid == 0 && out_valid_nodes != nullptr) {
    out_valid_nodes[b] = valid_count;
  }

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

  PDLTriggerSecondary<kUsePDL>();
}

// ============================================================================
// Host Launch Wrappers
// ============================================================================

inline cudaError_t launch_extract_dflash_tree_v3(
    const int64_t* anchor_ids,
    const int64_t* candidate_ids,
    const void* scores,
    ScoreDtype score_dtype,
    const float* unary_lse,
    const int64_t* ff_tokens,
    const int32_t* ff_lens,
    const int64_t* suffix_tokens,
    const int32_t* suffix_lens,
    const int64_t* prefix_lens,
    const float* tau_sel,
    const float* spine_thresh,
    const int64_t* seeds,
    const float* temperatures,
    const float* ze_beta,
    TreeScoreMode score_mode,
    int64_t* out_draft_tokens,
    int64_t* out_positions,
    int64_t* out_ret_index,
    int64_t* out_next_token,
    int64_t* out_next_sibling,
    bool* out_local_mask,
    int bs,
    int gamma,
    int V,
    cudaStream_t stream,
    bool enable_pdl = true) {
  const dim3 grid(bs);
  const dim3 block(256);
  const int32_t smode = static_cast<int32_t>(score_mode);
  if (scores == nullptr || score_dtype == ScoreDtype::kFloat32) {
    if (enable_pdl) {
      return launch_kernel_pdl(
          grid, block, stream, true,
          extract_dflash_tree_v3_kernel<float, true>,
          anchor_ids, candidate_ids, static_cast<const float*>(scores), unary_lse,
          ff_tokens, ff_lens, suffix_tokens, suffix_lens, prefix_lens,
          tau_sel, spine_thresh, seeds, temperatures, ze_beta, smode,
          out_draft_tokens, out_positions, out_ret_index,
          out_next_token, out_next_sibling, out_local_mask, gamma, V);
    }
    return launch_kernel_pdl(
        grid, block, stream, false,
        extract_dflash_tree_v3_kernel<float, false>,
        anchor_ids, candidate_ids, static_cast<const float*>(scores), unary_lse,
        ff_tokens, ff_lens, suffix_tokens, suffix_lens, prefix_lens,
        tau_sel, spine_thresh, seeds, temperatures, ze_beta, smode,
        out_draft_tokens, out_positions, out_ret_index,
        out_next_token, out_next_sibling, out_local_mask, gamma, V);
  } else if (score_dtype == ScoreDtype::kBFloat16) {
    if (enable_pdl) {
      return launch_kernel_pdl(
          grid, block, stream, true,
          extract_dflash_tree_v3_kernel<__nv_bfloat16, true>,
          anchor_ids, candidate_ids, static_cast<const __nv_bfloat16*>(scores), unary_lse,
          ff_tokens, ff_lens, suffix_tokens, suffix_lens, prefix_lens,
          tau_sel, spine_thresh, seeds, temperatures, ze_beta, smode,
          out_draft_tokens, out_positions, out_ret_index,
          out_next_token, out_next_sibling, out_local_mask, gamma, V);
    }
    return launch_kernel_pdl(
        grid, block, stream, false,
        extract_dflash_tree_v3_kernel<__nv_bfloat16, false>,
        anchor_ids, candidate_ids, static_cast<const __nv_bfloat16*>(scores), unary_lse,
        ff_tokens, ff_lens, suffix_tokens, suffix_lens, prefix_lens,
        tau_sel, spine_thresh, seeds, temperatures, ze_beta, smode,
        out_draft_tokens, out_positions, out_ret_index,
        out_next_token, out_next_sibling, out_local_mask, gamma, V);
  } else {
    if (enable_pdl) {
      return launch_kernel_pdl(
          grid, block, stream, true,
          extract_dflash_tree_v3_kernel<__half, true>,
          anchor_ids, candidate_ids, static_cast<const __half*>(scores), unary_lse,
          ff_tokens, ff_lens, suffix_tokens, suffix_lens, prefix_lens,
          tau_sel, spine_thresh, seeds, temperatures, ze_beta, smode,
          out_draft_tokens, out_positions, out_ret_index,
          out_next_token, out_next_sibling, out_local_mask, gamma, V);
    }
    return launch_kernel_pdl(
        grid, block, stream, false,
        extract_dflash_tree_v3_kernel<__half, false>,
        anchor_ids, candidate_ids, static_cast<const __half*>(scores), unary_lse,
        ff_tokens, ff_lens, suffix_tokens, suffix_lens, prefix_lens,
        tau_sel, spine_thresh, seeds, temperatures, ze_beta, smode,
        out_draft_tokens, out_positions, out_ret_index,
        out_next_token, out_next_sibling, out_local_mask, gamma, V);
  }
}

// 100% backward-compatible v0.2.0 entry point (automatically benefits from
// PDL + 2-barrier warp-resident frontier reduction).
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
  return launch_extract_dflash_tree_v3(
      anchor_ids, candidate_ids, scores, score_dtype,
      /*unary_lse=*/nullptr, /*ff_tokens=*/nullptr, /*ff_lens=*/nullptr,
      suffix_tokens, suffix_lens, prefix_lens, tau_sel, spine_thresh,
      /*seeds=*/nullptr, /*temperatures=*/nullptr, /*ze_beta=*/nullptr,
      TreeScoreMode::kStandard,
      out_draft_tokens, out_positions, out_ret_index,
      out_next_token, out_next_sibling, out_local_mask,
      bs, gamma, V, stream, /*enable_pdl=*/true);
}

inline cudaError_t launch_ze_mze_tree_accept_topk(
    const void* topk_vals,
    ScoreDtype val_dtype,
    const int64_t* topk_ids,
    const int64_t* draft_tokens,
    const int64_t* positions,
    const int64_t* next_token,
    const int64_t* next_sibling,
    const int64_t* seeds,
    const float* temperatures,
    const int32_t* top_ks,
    const float* top_ps,
    int64_t eos_token_id,
    AcceptMode accept_mode,
    int64_t* out_accept_tokens,
    int64_t* out_accept_index,
    int32_t* out_accept_lens,
    int64_t* out_bonus_tokens,
    int bs,
    int V,
    int K_top,
    int max_depth,
    cudaStream_t stream,
    bool enable_pdl = true) {
  const dim3 grid(bs);
  const dim3 block(256);
  const int32_t amode = static_cast<int32_t>(accept_mode);
  if (val_dtype == ScoreDtype::kFloat32) {
    if (enable_pdl) {
      return launch_kernel_pdl(
          grid, block, stream, true,
          ze_mze_tree_accept_topk_kernel<float, true>,
          static_cast<const float*>(topk_vals), topk_ids, draft_tokens, positions,
          next_token, next_sibling, seeds, temperatures, top_ks, top_ps,
          eos_token_id, amode, out_accept_tokens, out_accept_index,
          out_accept_lens, out_bonus_tokens, V, K_top, max_depth);
    }
    return launch_kernel_pdl(
        grid, block, stream, false,
        ze_mze_tree_accept_topk_kernel<float, false>,
        static_cast<const float*>(topk_vals), topk_ids, draft_tokens, positions,
        next_token, next_sibling, seeds, temperatures, top_ks, top_ps,
        eos_token_id, amode, out_accept_tokens, out_accept_index,
        out_accept_lens, out_bonus_tokens, V, K_top, max_depth);
  } else if (val_dtype == ScoreDtype::kBFloat16) {
    if (enable_pdl) {
      return launch_kernel_pdl(
          grid, block, stream, true,
          ze_mze_tree_accept_topk_kernel<__nv_bfloat16, true>,
          static_cast<const __nv_bfloat16*>(topk_vals), topk_ids, draft_tokens, positions,
          next_token, next_sibling, seeds, temperatures, top_ks, top_ps,
          eos_token_id, amode, out_accept_tokens, out_accept_index,
          out_accept_lens, out_bonus_tokens, V, K_top, max_depth);
    }
    return launch_kernel_pdl(
        grid, block, stream, false,
        ze_mze_tree_accept_topk_kernel<__nv_bfloat16, false>,
        static_cast<const __nv_bfloat16*>(topk_vals), topk_ids, draft_tokens, positions,
        next_token, next_sibling, seeds, temperatures, top_ks, top_ps,
        eos_token_id, amode, out_accept_tokens, out_accept_index,
        out_accept_lens, out_bonus_tokens, V, K_top, max_depth);
  } else {
    if (enable_pdl) {
      return launch_kernel_pdl(
          grid, block, stream, true,
          ze_mze_tree_accept_topk_kernel<__half, true>,
          static_cast<const __half*>(topk_vals), topk_ids, draft_tokens, positions,
          next_token, next_sibling, seeds, temperatures, top_ks, top_ps,
          eos_token_id, amode, out_accept_tokens, out_accept_index,
          out_accept_lens, out_bonus_tokens, V, K_top, max_depth);
    }
    return launch_kernel_pdl(
        grid, block, stream, false,
        ze_mze_tree_accept_topk_kernel<__half, false>,
        static_cast<const __half*>(topk_vals), topk_ids, draft_tokens, positions,
        next_token, next_sibling, seeds, temperatures, top_ks, top_ps,
        eos_token_id, amode, out_accept_tokens, out_accept_index,
        out_accept_lens, out_bonus_tokens, V, K_top, max_depth);
  }
}

inline cudaError_t launch_ze_mze_tree_accept_full_logits(
    const void* logits,
    ScoreDtype logit_dtype,
    const int64_t* draft_tokens,
    const int64_t* positions,
    const int64_t* next_token,
    const int64_t* next_sibling,
    const int64_t* seeds,
    const float* temperatures,
    int64_t eos_token_id,
    AcceptMode accept_mode,
    int64_t* out_accept_tokens,
    int64_t* out_accept_index,
    int32_t* out_accept_lens,
    int64_t* out_bonus_tokens,
    int bs,
    int V,
    int vocab,
    int max_depth,
    cudaStream_t stream,
    bool enable_pdl = true) {
  const dim3 grid(bs);
  const dim3 block(256);
  const int32_t amode = static_cast<int32_t>(accept_mode);
  if (logit_dtype == ScoreDtype::kFloat32) {
    if (enable_pdl) {
      return launch_kernel_pdl(
          grid, block, stream, true,
          ze_mze_tree_accept_full_logits_kernel<float, true>,
          static_cast<const float*>(logits), draft_tokens, positions,
          next_token, next_sibling, seeds, temperatures, eos_token_id, amode,
          out_accept_tokens, out_accept_index, out_accept_lens, out_bonus_tokens,
          V, vocab, max_depth);
    }
    return launch_kernel_pdl(
        grid, block, stream, false,
        ze_mze_tree_accept_full_logits_kernel<float, false>,
        static_cast<const float*>(logits), draft_tokens, positions,
        next_token, next_sibling, seeds, temperatures, eos_token_id, amode,
        out_accept_tokens, out_accept_index, out_accept_lens, out_bonus_tokens,
        V, vocab, max_depth);
  } else if (logit_dtype == ScoreDtype::kBFloat16) {
    if (enable_pdl) {
      return launch_kernel_pdl(
          grid, block, stream, true,
          ze_mze_tree_accept_full_logits_kernel<__nv_bfloat16, true>,
          static_cast<const __nv_bfloat16*>(logits), draft_tokens, positions,
          next_token, next_sibling, seeds, temperatures, eos_token_id, amode,
          out_accept_tokens, out_accept_index, out_accept_lens, out_bonus_tokens,
          V, vocab, max_depth);
    }
    return launch_kernel_pdl(
        grid, block, stream, false,
        ze_mze_tree_accept_full_logits_kernel<__nv_bfloat16, false>,
        static_cast<const __nv_bfloat16*>(logits), draft_tokens, positions,
        next_token, next_sibling, seeds, temperatures, eos_token_id, amode,
        out_accept_tokens, out_accept_index, out_accept_lens, out_bonus_tokens,
        V, vocab, max_depth);
  } else {
    if (enable_pdl) {
      return launch_kernel_pdl(
          grid, block, stream, true,
          ze_mze_tree_accept_full_logits_kernel<__half, true>,
          static_cast<const __half*>(logits), draft_tokens, positions,
          next_token, next_sibling, seeds, temperatures, eos_token_id, amode,
          out_accept_tokens, out_accept_index, out_accept_lens, out_bonus_tokens,
          V, vocab, max_depth);
    }
    return launch_kernel_pdl(
        grid, block, stream, false,
        ze_mze_tree_accept_full_logits_kernel<__half, false>,
        static_cast<const __half*>(logits), draft_tokens, positions,
        next_token, next_sibling, seeds, temperatures, eos_token_id, amode,
        out_accept_tokens, out_accept_index, out_accept_lens, out_bonus_tokens,
        V, vocab, max_depth);
  }
}

inline cudaError_t launch_ze_mze_tree_accept_filtered_full(
    const void* logits,
    ScoreDtype logits_dtype,
    const void* topk_vals,
    const int64_t* topk_ids,
    const int64_t* draft_tokens,
    const int64_t* positions,
    const int64_t* next_token,
    const int64_t* next_sibling,
    const int64_t* seeds,
    const float* temperatures,
    const int32_t* top_ks,
    const float* top_ps,
    int64_t eos_token_id,
    AcceptMode accept_mode,
    int64_t* node_z_tok_buf,
    uint8_t* node_edge_ok_buf,
    int64_t* out_accept_tokens,
    int64_t* out_accept_index,
    int32_t* out_accept_lens,
    int64_t* out_bonus_tokens,
    int bs,
    int V,
    int vocab,
    int K_probe,
    int max_depth,
    cudaStream_t stream,
    bool enable_pdl = true) {
  const dim3 grid_nodes(bs, V);
  const dim3 block_nodes(256);
  const int amode = static_cast<int>(accept_mode);
  cudaError_t err = cudaSuccess;
  if (logits_dtype == ScoreDtype::kFloat32) {
    err = enable_pdl
        ? launch_kernel_pdl(
              grid_nodes, block_nodes, stream, true,
              ze_mze_node_filtered_race_kernel<float, true>,
              static_cast<const float*>(logits), static_cast<const float*>(topk_vals),
              topk_ids, draft_tokens, positions, next_token, next_sibling,
              seeds, temperatures, top_ks, top_ps, amode,
              node_z_tok_buf, node_edge_ok_buf, V, vocab, K_probe)
        : launch_kernel_pdl(
              grid_nodes, block_nodes, stream, false,
              ze_mze_node_filtered_race_kernel<float, false>,
              static_cast<const float*>(logits), static_cast<const float*>(topk_vals),
              topk_ids, draft_tokens, positions, next_token, next_sibling,
              seeds, temperatures, top_ks, top_ps, amode,
              node_z_tok_buf, node_edge_ok_buf, V, vocab, K_probe);
  } else if (logits_dtype == ScoreDtype::kBFloat16) {
    err = enable_pdl
        ? launch_kernel_pdl(
              grid_nodes, block_nodes, stream, true,
              ze_mze_node_filtered_race_kernel<__nv_bfloat16, true>,
              static_cast<const __nv_bfloat16*>(logits),
              static_cast<const __nv_bfloat16*>(topk_vals),
              topk_ids, draft_tokens, positions, next_token, next_sibling,
              seeds, temperatures, top_ks, top_ps, amode,
              node_z_tok_buf, node_edge_ok_buf, V, vocab, K_probe)
        : launch_kernel_pdl(
              grid_nodes, block_nodes, stream, false,
              ze_mze_node_filtered_race_kernel<__nv_bfloat16, false>,
              static_cast<const __nv_bfloat16*>(logits),
              static_cast<const __nv_bfloat16*>(topk_vals),
              topk_ids, draft_tokens, positions, next_token, next_sibling,
              seeds, temperatures, top_ks, top_ps, amode,
              node_z_tok_buf, node_edge_ok_buf, V, vocab, K_probe);
  } else {
    err = enable_pdl
        ? launch_kernel_pdl(
              grid_nodes, block_nodes, stream, true,
              ze_mze_node_filtered_race_kernel<__half, true>,
              static_cast<const __half*>(logits), static_cast<const __half*>(topk_vals),
              topk_ids, draft_tokens, positions, next_token, next_sibling,
              seeds, temperatures, top_ks, top_ps, amode,
              node_z_tok_buf, node_edge_ok_buf, V, vocab, K_probe)
        : launch_kernel_pdl(
              grid_nodes, block_nodes, stream, false,
              ze_mze_node_filtered_race_kernel<__half, false>,
              static_cast<const __half*>(logits), static_cast<const __half*>(topk_vals),
              topk_ids, draft_tokens, positions, next_token, next_sibling,
              seeds, temperatures, top_ks, top_ps, amode,
              node_z_tok_buf, node_edge_ok_buf, V, vocab, K_probe);
  }
  if (err != cudaSuccess) return err;
  const dim3 grid_walk(bs);
  const dim3 block_walk(1);
  return enable_pdl
      ? launch_kernel_pdl(
            grid_walk, block_walk, stream, true,
            ze_mze_tree_walk_from_nodes_kernel<true>,
            node_z_tok_buf, node_edge_ok_buf, draft_tokens, next_token, next_sibling,
            temperatures, eos_token_id, amode,
            out_accept_tokens, out_accept_index, out_accept_lens, out_bonus_tokens,
            V, max_depth)
      : launch_kernel_pdl(
            grid_walk, block_walk, stream, false,
            ze_mze_tree_walk_from_nodes_kernel<false>,
            node_z_tok_buf, node_edge_ok_buf, draft_tokens, next_token, next_sibling,
            temperatures, eos_token_id, amode,
            out_accept_tokens, out_accept_index, out_accept_lens, out_bonus_tokens,
            V, max_depth);
}

inline cudaError_t launch_token_recycling_update(
    const int64_t* prev_tokens,
    const int64_t* topk_next_ids,
    int32_t* adj_matrix,
    int32_t* adj_keys,
    int N,
    int K_in,
    int num_rows,
    cudaStream_t stream,
    bool enable_pdl = true) {
  if (N <= 0) return cudaSuccess;
  // Single-CTA chunked deterministic update eliminates all cross-CTA / cross-thread races.
  const dim3 block(256);
  const dim3 grid(1);
  if (enable_pdl) {
    return launch_kernel_pdl(
        grid, block, stream, true,
        token_recycling_update_kernel<true>,
        prev_tokens, topk_next_ids, adj_matrix, adj_keys, N, K_in, num_rows);
  }
  return launch_kernel_pdl(
      grid, block, stream, false,
      token_recycling_update_kernel<false>,
      prev_tokens, topk_next_ids, adj_matrix, adj_keys, N, K_in, num_rows);
}

inline cudaError_t launch_token_recycling_draft_linear_chain(
    const int64_t* anchor_ids,
    const int32_t* adj_matrix,
    const int32_t* adj_keys,
    int64_t* out_chain,
    int32_t* out_lens,
    int bs,
    int num_rows,
    int max_len,
    cudaStream_t stream,
    bool enable_pdl = true) {
  if (bs <= 0 || max_len <= 0) return cudaSuccess;
  const dim3 block(128);
  const dim3 grid((bs + 127) / 128);
  if (enable_pdl) {
    return launch_kernel_pdl(
        grid, block, stream, true,
        token_recycling_draft_linear_chain_kernel<true>,
        anchor_ids, adj_matrix, adj_keys, out_chain, out_lens, bs, num_rows, max_len);
  }
  return launch_kernel_pdl(
      grid, block, stream, false,
      token_recycling_draft_linear_chain_kernel<false>,
      anchor_ids, adj_matrix, adj_keys, out_chain, out_lens, bs, num_rows, max_len);
}

inline cudaError_t launch_token_recycling_draft_tree(
    const int64_t* anchor_ids,
    const int64_t* prefix_lens,
    const int32_t* adj_matrix,
    const int32_t* adj_keys,
    const int64_t* ff_tokens,
    const int32_t* ff_lens,
    const int64_t* suffix_tokens,
    const int32_t* suffix_lens,
    int64_t* out_draft_tokens,
    int64_t* out_positions,
    int64_t* out_ret_index,
    int64_t* out_next_token,
    int64_t* out_next_sibling,
    bool* out_local_mask,
    int32_t* out_valid_nodes,
    int bs,
    int num_rows,
    int V,
    cudaStream_t stream,
    bool enable_pdl = true) {
  const dim3 grid(bs);
  const dim3 block(128);
  if (enable_pdl) {
    return launch_kernel_pdl(
        grid, block, stream, true,
        token_recycling_draft_tree_kernel<true>,
        anchor_ids, prefix_lens, adj_matrix, adj_keys,
        ff_tokens, ff_lens, suffix_tokens, suffix_lens,
        out_draft_tokens, out_positions, out_ret_index,
        out_next_token, out_next_sibling, out_local_mask, out_valid_nodes,
        num_rows, V);
  }
  return launch_kernel_pdl(
      grid, block, stream, false,
      token_recycling_draft_tree_kernel<false>,
      anchor_ids, prefix_lens, adj_matrix, adj_keys,
      ff_tokens, ff_lens, suffix_tokens, suffix_lens,
      out_draft_tokens, out_positions, out_ret_index,
      out_next_token, out_next_sibling, out_local_mask, out_valid_nodes,
      num_rows, V);
}

}  // namespace spec_tree
}  // namespace blackwell_nvfp4
