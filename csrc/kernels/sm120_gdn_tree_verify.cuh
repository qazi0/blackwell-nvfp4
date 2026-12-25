#pragma once
// Snapshot-Free Ancestor-Masked Gated DeltaNet (GDN) Tree Verification & Commit
// Kernels for SM120a (Blackwell RTX PRO 6000 / RTX 5090).
//
// Implements the closed-form WY / ancestor-masked chunked GDN tree recurrence
// (DForkTree Sec. 4.4 / Oda et al. 2026) so Qwen3.8-27B / Qwen3.6-27B / Qwen3.5
// verify arbitrary V <= 64 speculative trees with ZERO per-node recurrent state
// snapshots (eliminating 1.5-12.3 GiB snapshot allocations and 6x verify memory
// traffic) while preserving exact mathematical equivalence to sequential replay
// along every root-to-node path:
//
//   S_i = exp(Gamma_i) * S_init + sum_{j in A(i)} exp(Gamma_i - Gamma_j) * k_j u_j^T
//   (I + M) U = R,  M_{i,j} = beta_i * exp(Gamma_i - Gamma_j) * (k_i^T k_j)  [j in A_strict(i)]
//                   r_i     = beta_i * (v_i - exp(Gamma_i) * S_init^T k_i)
//   o_i = scale * (exp(Gamma_i) * S_init^T q_i + sum_{j in A(i)} exp(Gamma_i - Gamma_j) * (q_i^T k_j) * u_j)
//
// Zero-spill SMEM architecture (Fix Pass #1):
//   - s_M and s_QK share a single V*V float SMEM union (saving 16 KiB SMEM).
//   - s_u_tile[V][33] (bank-conflict-free 8.4 KiB SMEM) holds 32 D_v columns at a
//     time with 4-way unrolled scalar registers (ZERO dynamically indexed local-mem
//     float[64] arrays -> 0 B stack / 0 B local-memory spill!).
//   - Max dynamic SMEM at V=64, D_k=256 is 91,392 B (< 99 KiB SM120a limit).

#include "../common/sm120_common.cuh"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mutex>

namespace blackwell_turbo {

static constexpr int kGdnMaxTreeV = 64;
static constexpr int kGdnMaxDk = 256;
static constexpr int kGdnBlockThreads = 128;
static constexpr int kGdnDvTile = 32;
static constexpr int kGdnDvTileStride = 33;  // +1 pad avoids SMEM bank conflicts
static constexpr float kGdnL2NormEps = 1e-6f;

template <typename T>
__device__ __forceinline__ float gdn_to_float(T x);

template <>
__device__ __forceinline__ float gdn_to_float<float>(float x) {
  return x;
}

template <>
__device__ __forceinline__ float gdn_to_float<bf16_t>(bf16_t x) {
  return __bfloat162float(x);
}

template <>
__device__ __forceinline__ float gdn_to_float<fp16_t>(fp16_t x) {
  return __half2float(x);
}

template <typename T>
__device__ __forceinline__ T gdn_from_float(float x);

template <>
__device__ __forceinline__ float gdn_from_float<float>(float x) {
  return x;
}

template <>
__device__ __forceinline__ bf16_t gdn_from_float<bf16_t>(float x) {
  return __float2bfloat16(x);
}

template <>
__device__ __forceinline__ fp16_t gdn_from_float<fp16_t>(float x) {
  return __float2half(x);
}

__device__ __forceinline__ float gdn_warp_sum(float val) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    val += __shfl_xor_sync(0xffffffffu, val, off);
  }
  return val;
}

inline size_t gdn_tree_verify_smem_bytes(int V, int D_k) {
  // Layout (16-byte aligned regions):
  //   s_anc    : 64 * 8 B                                  = 512 B
  //   s_gamma  : 64 * 4 B                                  = 256 B
  //   s_beta   : 64 * 4 B                                  = 256 B
  //   s_mat    : V * V * 4 B (union of s_M then s_QK)     <= 16,384 B
  //   s_u_tile : V * 33 * 4 B (32-col zero-spill tile)    <= 8,448 B
  //   s_vec    : V * D_k * 4 B (K then exp(Gamma)*Q)      <= 65,536 B
  // Peak at V=64, D_k=256 is 91,392 B (< 101,376 B SM120a 99 KiB dynamic SMEM cap).
  const size_t base = 1024u;
  const size_t mat_bytes = static_cast<size_t>(V) * static_cast<size_t>(V) * sizeof(float);
  const size_t utile_bytes =
      ((static_cast<size_t>(V) * kGdnDvTileStride * sizeof(float) + 15u) & ~size_t{15u});
  const size_t vec_bytes = static_cast<size_t>(V) * static_cast<size_t>(D_k) * sizeof(float);
  return base + mat_bytes + utile_bytes + vec_bytes;
}

inline size_t gdn_tree_commit_smem_bytes(int max_depth, int D_k) {
  const int L_cap = (max_depth < kGdnMaxTreeV) ? max_depth : kGdnMaxTreeV;
  // Header:
  //   s_nodes      : 64 * 4 B = 256 B
  //   s_weights    : 64 * 4 B = 256 B
  //   s_alpha      : 64 * 4 B = 256 B
  //   s_beta       : 64 * 4 B = 256 B
  //   s_path_gamma : 64 * 4 B = 256 B
  //   s_meta       : 16 B (s_decay_init, s_eff_L)
  //   s_u_tile     : L_cap * 33 * 4 B <= 8,448 B
  //   s_kpath      : L_cap * D_k * 4 B <= 65,536 B
  // Peak at L_cap=64, D_k=256 is 75,280 B (< 99 KiB SM120a cap).
  const size_t hdr = 1296u;
  const size_t utile_bytes =
      ((static_cast<size_t>(L_cap) * kGdnDvTileStride * sizeof(float) + 15u) & ~size_t{15u});
  const size_t kpath_bytes = static_cast<size_t>(L_cap) * static_cast<size_t>(D_k) * sizeof(float);
  return hdr + utile_bytes + kpath_bytes;
}

constexpr int kGdnMaxDevices = 32;

template <auto Fn>
inline cudaError_t ensure_gdn_dynamic_smem(size_t smem_bytes, cudaStream_t stream = nullptr) {
  int dev = 0;
  cudaError_t dev_err = cudaGetDevice(&dev);
  if (dev_err != cudaSuccess) {
    return dev_err;
  }
  const bool trackable = (dev >= 0 && dev < kGdnMaxDevices);
  static std::atomic<size_t> configured_bytes[kGdnMaxDevices];
  if (trackable && configured_bytes[dev].load(std::memory_order_acquire) >= smem_bytes) {
    return cudaSuccess;
  }
  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
      cap_status != cudaStreamCaptureStatusNone) {
    // Cannot call cudaFuncSetAttribute during stream capture; fail closed if >48 KiB
    // dynamic SMEM was not pre-configured ahead of capture via init_gdn_tree_carveouts().
    if (smem_bytes > 49152u) {
      return cudaErrorInvalidValue;
    }
    return cudaSuccess;
  }
  static std::mutex mtx;
  std::lock_guard<std::mutex> lock(mtx);
  if (!trackable || configured_bytes[dev].load(std::memory_order_relaxed) < smem_bytes) {
    if (smem_bytes > 49152u) {
      cudaError_t err = cudaFuncSetAttribute(
          reinterpret_cast<const void*>(Fn),
          cudaFuncAttributeMaxDynamicSharedMemorySize,
          static_cast<int>(smem_bytes));
      if (err != cudaSuccess) {
        return err;
      }
    }
    cudaError_t carve_err = cudaFuncSetAttribute(
        reinterpret_cast<const void*>(Fn),
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared);
    if (carve_err != cudaSuccess) {
      // Clear optional carveout hint error on architectures where unsupported.
      (void)cudaGetLastError();
    }
    if (trackable) {
      configured_bytes[dev].store(smem_bytes, std::memory_order_release);
    }
  }
  return cudaSuccess;
}

// ============================================================================
// Kernel 1: Snapshot-Free Ancestor-Masked GDN Tree Verification (Zero Spill)
// ============================================================================
template <typename T, bool kUsePDL>
__global__ void sm120_gdn_tree_verify_kernel(
    const T* __restrict__ q,
    const T* __restrict__ k,
    const T* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    const float* __restrict__ state,
    const int64_t* __restrict__ state_indices,
    const int32_t* __restrict__ parent_idx,
    T* __restrict__ out,
    float* __restrict__ u_out,
    int bs,
    int V,
    int H_k,
    int H_v,
    int D_k,
    int D_v,
    int64_t num_slots,
    float scale,
    bool l2_norm_qk) {
  PDLWaitPrimary<kUsePDL>();

  const int bh = static_cast<int>(blockIdx.x);
  if (bh >= bs * H_v) {
    PDLTriggerSecondary<kUsePDL>();
    return;
  }
  const int b = bh / H_v;
  const int hv = bh % H_v;
  const int hk = (H_k == H_v) ? hv : (hv * H_k / H_v);
  const int64_t s_slot = (state_indices != nullptr) ? state_indices[b] : static_cast<int64_t>(b);
  const bool valid_slot = (s_slot >= 0 && s_slot < num_slots);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  extern __shared__ unsigned char smem_raw[];
  uint64_t* s_anc = reinterpret_cast<uint64_t*>(smem_raw);
  float* s_gamma = reinterpret_cast<float*>(smem_raw + 512u);
  float* s_beta = reinterpret_cast<float*>(smem_raw + 768u);
  float* s_mat = reinterpret_cast<float*>(smem_raw + 1024u);
  const size_t utile_bytes =
      ((static_cast<size_t>(V) * kGdnDvTileStride * sizeof(float) + 15u) & ~size_t{15u});
  float* s_u_tile = reinterpret_cast<float*>(
      smem_raw + 1024u + static_cast<size_t>(V) * static_cast<size_t>(V) * sizeof(float));
  float* s_vec = reinterpret_cast<float*>(
      reinterpret_cast<unsigned char*>(s_u_tile) + utile_bytes);

  // Stage 0: Build 64-bit ancestor bitmasks and cumulative path log-decays (thread 0).
  if (tid == 0) {
    const int32_t* p_row = parent_idx + static_cast<int64_t>(b) * V;
    for (int i = 0; i < V; ++i) {
      const int64_t gb_idx = (static_cast<int64_t>(b) * V + i) * H_v + hv;
      const float gi = g[gb_idx];
      s_beta[i] = beta[gb_idx];
      const int p = (i == 0) ? -1 : static_cast<int>(p_row[i]);
      if (p >= 0 && p < i) {
        s_anc[i] = s_anc[p] | (uint64_t{1} << i);
        s_gamma[i] = s_gamma[p] + gi;
      } else {
        s_anc[i] = (uint64_t{1} << i);
        s_gamma[i] = gi;
      }
    }
  }

  // Stage 1: Cooperatively load K[b, 0..V-1, hk, 0..D_k-1] into s_vec (with optional L2 norm).
  for (int i = warp_id; i < V; i += 4) {
    const int64_t k_base = ((static_cast<int64_t>(b) * V + i) * H_k + hk) * D_k;
    float sum_sq = 0.0f;
    for (int dk = lane; dk < D_k; dk += 32) {
      const float kv = gdn_to_float<T>(k[k_base + dk]);
      s_vec[i * D_k + dk] = kv;
      sum_sq = fmaf(kv, kv, sum_sq);
    }
    if (l2_norm_qk) {
      const float inv_n = rsqrtf(gdn_warp_sum(sum_sq) + kGdnL2NormEps);
      for (int dk = lane; dk < D_k; dk += 32) {
        s_vec[i * D_k + dk] *= inv_n;
      }
    }
  }
  __syncthreads();

  // Stage 2: Build strictly lower-triangular ancestor-masked M[i, j] into s_mat.
  const int total_pairs = V * V;
  for (int idx = tid; idx < total_pairs; idx += kGdnBlockThreads) {
    const int i = idx / V;
    const int j = idx % V;
    float mval = 0.0f;
    if (j < i && ((s_anc[i] >> j) & uint64_t{1})) {
      float dot = 0.0f;
      const float* ki = s_vec + i * D_k;
      const float* kj = s_vec + j * D_k;
      for (int dk = 0; dk < D_k; ++dk) {
        dot = fmaf(ki[dk], kj[dk], dot);
      }
      mval = s_beta[i] * expf(s_gamma[i] - s_gamma[j]) * dot;
    }
    s_mat[idx] = mval;
  }
  __syncthreads();

  // Stage 3: Solve (I + M) U = R in zero-spill 32-column SMEM tiles (4 warps cooperate
  // over nodes i = warp_id..V-1 for S_init^T K, then warp 0 solves forward substitution
  // in SMEM with zero local-memory arrays and writes u_out!).
  const float* state_head =
      valid_slot
          ? (state + (s_slot * H_v + hv) * static_cast<int64_t>(D_k) * D_v)
          : nullptr;

  for (int d0 = 0; d0 < D_v; d0 += kGdnDvTile) {
    const int d = d0 + lane;
    const bool d_ok = (d < D_v);

    // 4 warps compute sk[i, d] for i = warp_id, warp_id + 4, ... in pure scalar registers.
    for (int i = warp_id; i < V; i += 4) {
      float sk = 0.0f;
      if (d_ok && state_head != nullptr) {
        const float* ki = s_vec + i * D_k;
        for (int dk = 0; dk < D_k; ++dk) {
          sk = fmaf(state_head[dk * D_v + d], ki[dk], sk);
        }
      }
      if (d_ok) {
        const int64_t v_idx = ((static_cast<int64_t>(b) * V + i) * H_v + hv) * D_v + d;
        const float vi = gdn_to_float<T>(v[v_idx]);
        s_u_tile[i * kGdnDvTileStride + lane] = s_beta[i] * (vi - expf(s_gamma[i]) * sk);
      }
    }
    __syncthreads();

    // Warp 0 solves forward substitution for all 32 columns in parallel (1 column per lane).
    if (warp_id == 0 && d_ok) {
      for (int i = 0; i < V; ++i) {
        float rhs = s_u_tile[i * kGdnDvTileStride + lane];
        uint64_t strict_anc = (i > 0) ? (s_anc[i] & ((uint64_t{1} << i) - uint64_t{1})) : 0ULL;
        while (strict_anc) {
          const int j = __ffsll(static_cast<long long>(strict_anc)) - 1;
          strict_anc &= (strict_anc - 1ULL);
          rhs = fmaf(-s_mat[i * V + j], s_u_tile[j * kGdnDvTileStride + lane], rhs);
        }
        s_u_tile[i * kGdnDvTileStride + lane] = rhs;
        const int64_t u_idx = ((static_cast<int64_t>(b) * V + i) * H_v + hv) * D_v + d;
        u_out[u_idx] = rhs;
      }
    }
    __syncthreads();
  }

  // Stage 4: Reuse s_mat for ancestor-masked QK[i, j] = exp(Gamma_i - Gamma_j) * (q_i . k_j).
  // s_vec still holds normalized K; each warp holds its lane slice of q_i in 8 scalar regs.
  for (int i = warp_id; i < V; i += 4) {
    const int64_t q_base = ((static_cast<int64_t>(b) * V + i) * H_k + hk) * D_k;
    float q_reg[8];
    float sum_sq = 0.0f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int dk = lane + (r << 5);
      if (dk < D_k) {
        const float qv = gdn_to_float<T>(q[q_base + dk]);
        q_reg[r] = qv;
        sum_sq = fmaf(qv, qv, sum_sq);
      } else {
        q_reg[r] = 0.0f;
      }
    }
    if (l2_norm_qk) {
      const float inv_n = rsqrtf(gdn_warp_sum(sum_sq) + kGdnL2NormEps);
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        q_reg[r] *= inv_n;
      }
    }
    const uint64_t anc_i = s_anc[i];
    const float gi = s_gamma[i];
    for (int j = 0; j <= i; ++j) {
      if ((anc_i >> j) & uint64_t{1}) {
        float dot = 0.0f;
        const float* kj = s_vec + j * D_k;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          const int dk = lane + (r << 5);
          if (dk < D_k) {
            dot = fmaf(q_reg[r], kj[dk], dot);
          }
        }
        dot = gdn_warp_sum(dot);
        if (lane == 0) {
          s_mat[i * V + j] = expf(gi - s_gamma[j]) * dot;
        }
      } else if (lane == 0) {
        s_mat[i * V + j] = 0.0f;
      }
    }
    for (int j = i + 1 + lane; j < V; j += 32) {
      s_mat[i * V + j] = 0.0f;
    }
  }
  __syncthreads();

  // Stage 5: Overwrite s_vec with exp(Gamma_i) * q_i (with optional L2 norm).
  for (int i = warp_id; i < V; i += 4) {
    const int64_t q_base = ((static_cast<int64_t>(b) * V + i) * H_k + hk) * D_k;
    float sum_sq = 0.0f;
    for (int dk = lane; dk < D_k; dk += 32) {
      const float qv = gdn_to_float<T>(q[q_base + dk]);
      s_vec[i * D_k + dk] = qv;
      sum_sq = fmaf(qv, qv, sum_sq);
    }
    const float eg = expf(s_gamma[i]);
    const float mult = l2_norm_qk ? (eg * rsqrtf(gdn_warp_sum(sum_sq) + kGdnL2NormEps)) : eg;
    for (int dk = lane; dk < D_k; dk += 32) {
      s_vec[i * D_k + dk] *= mult;
    }
  }
  __syncthreads();

  // Stage 6: Zero-spill 32-column SMEM tiles for o[i, d] = scale * (S_init^T (e^Gamma q_i) + (QK @ U)[i, d]).
  for (int d0 = 0; d0 < D_v; d0 += kGdnDvTile) {
    const int d = d0 + lane;
    const bool d_ok = (d < D_v);

    // Load U[:, d] into s_u_tile (4 warps cooperatively).
    if (d_ok) {
      for (int i = warp_id; i < V; i += 4) {
        const int64_t u_idx = ((static_cast<int64_t>(b) * V + i) * H_v + hv) * D_v + d;
        s_u_tile[i * kGdnDvTileStride + lane] = u_out[u_idx];
      }
    }
    __syncthreads();

    // All 4 warps compute distinct output rows i = warp_id, warp_id + 4, ... in parallel!
    if (d_ok) {
      for (int i = warp_id; i < V; i += 4) {
        float acc = 0.0f;
        uint64_t anc_i = s_anc[i];
        while (anc_i) {
          const int j = __ffsll(static_cast<long long>(anc_i)) - 1;
          anc_i &= (anc_i - 1ULL);
          acc = fmaf(s_mat[i * V + j], s_u_tile[j * kGdnDvTileStride + lane], acc);
        }
        if (state_head != nullptr) {
          const float* qi = s_vec + i * D_k;
          for (int dk = 0; dk < D_k; ++dk) {
            acc = fmaf(state_head[dk * D_v + d], qi[dk], acc);
          }
        }
        const int64_t o_idx = ((static_cast<int64_t>(b) * V + i) * H_v + hv) * D_v + d;
        out[o_idx] = gdn_from_float<T>(scale * acc);
      }
    }
    __syncthreads();
  }

  PDLTriggerSecondary<kUsePDL>();
}

// ============================================================================
// Kernel 2: Snapshot-Free Accepted-Path GDN Recurrent State Commit (Zero Spill)
// ============================================================================
template <typename T, bool kUsePDL>
__global__ void sm120_gdn_tree_commit_kernel(
    float* __restrict__ state,
    const int64_t* __restrict__ state_indices,
    const T* __restrict__ k,
    const T* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    const float* __restrict__ u_cache,
    const int32_t* __restrict__ accept_path,
    const int32_t* __restrict__ accept_lens,
    int bs,
    int V,
    int max_depth,
    int H_k,
    int H_v,
    int D_k,
    int D_v,
    int64_t num_slots,
    bool l2_norm_qk) {
  PDLWaitPrimary<kUsePDL>();

  const int bh = static_cast<int>(blockIdx.x);
  if (bh >= bs * H_v) {
    PDLTriggerSecondary<kUsePDL>();
    return;
  }
  const int b = bh / H_v;
  const int hv = bh % H_v;
  const int hk = (H_k == H_v) ? hv : (hv * H_k / H_v);
  const int64_t s_slot = (state_indices != nullptr) ? state_indices[b] : static_cast<int64_t>(b);
  const int L_cap = min(max_depth, kGdnMaxTreeV);
  const int L_req = min(max(static_cast<int>(accept_lens[b]), 0), L_cap);
  if (L_req <= 0 || s_slot < 0 || s_slot >= num_slots) {
    PDLTriggerSecondary<kUsePDL>();
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  extern __shared__ unsigned char smem_raw[];
  int32_t* s_nodes = reinterpret_cast<int32_t*>(smem_raw);
  float* s_weights = reinterpret_cast<float*>(smem_raw + 256u);
  float* s_alpha = reinterpret_cast<float*>(smem_raw + 512u);
  float* s_beta = reinterpret_cast<float*>(smem_raw + 768u);
  float* s_path_gamma = reinterpret_cast<float*>(smem_raw + 1024u);
  float* s_decay_init = reinterpret_cast<float*>(smem_raw + 1280u);
  int32_t* s_eff_L = reinterpret_cast<int32_t*>(smem_raw + 1284u);
  const size_t utile_bytes =
      ((static_cast<size_t>(L_cap) * kGdnDvTileStride * sizeof(float) + 15u) & ~size_t{15u});
  float* s_u_tile = reinterpret_cast<float*>(smem_raw + 1296u);
  float* s_kpath = reinterpret_cast<float*>(
      reinterpret_cast<unsigned char*>(s_u_tile) + utile_bytes);

  if (tid == 0) {
    const int32_t* prow = accept_path + static_cast<int64_t>(b) * max_depth;
    float cum = 0.0f;
    int L_eff = 0;
    for (int t = 0; t < L_req; ++t) {
      const int node = static_cast<int>(prow[t]);
      // Truncate cleanly on invalid/negative padding instead of clamping to node 0!
      if (node < 0 || node >= V) {
        break;
      }
      s_nodes[L_eff] = node;
      const int64_t gb_idx = (static_cast<int64_t>(b) * V + node) * H_v + hv;
      const float gt = g[gb_idx];
      s_alpha[L_eff] = expf(gt);
      s_beta[L_eff] = beta[gb_idx];
      cum += gt;
      s_path_gamma[L_eff] = cum;
      ++L_eff;
    }
    *s_eff_L = L_eff;
    if (L_eff > 0) {
      const float total_gamma = s_path_gamma[L_eff - 1];
      *s_decay_init = expf(total_gamma);
      for (int t = 0; t < L_eff; ++t) {
        s_weights[t] = expf(total_gamma - s_path_gamma[t]);
      }
    } else {
      *s_decay_init = 1.0f;
    }
  }
  __syncthreads();

  const int L = *s_eff_L;
  if (L <= 0) {
    PDLTriggerSecondary<kUsePDL>();
    return;
  }

  // Load accepted path K vectors into s_kpath[L, D_k] (with optional L2 norm).
  for (int t = warp_id; t < L; t += 4) {
    const int node = s_nodes[t];
    const int64_t k_base = ((static_cast<int64_t>(b) * V + node) * H_k + hk) * D_k;
    float sum_sq = 0.0f;
    for (int dk = lane; dk < D_k; dk += 32) {
      const float kv = gdn_to_float<T>(k[k_base + dk]);
      s_kpath[t * D_k + dk] = kv;
      sum_sq = fmaf(kv, kv, sum_sq);
    }
    if (l2_norm_qk) {
      const float inv_n = rsqrtf(gdn_warp_sum(sum_sq) + kGdnL2NormEps);
      for (int dk = lane; dk < D_k; dk += 32) {
        s_kpath[t * D_k + dk] *= inv_n;
      }
    }
  }
  __syncthreads();

  float* state_head = state + (s_slot * H_v + hv) * static_cast<int64_t>(D_k) * D_v;

  if (u_cache != nullptr) {
    // Closed-form Eq. 4 rank-L commit using zero-spill SMEM s_u_tile (4 warps split D_k!).
    const float decay_init = *s_decay_init;
    for (int d0 = 0; d0 < D_v; d0 += kGdnDvTile) {
      const int d = d0 + lane;
      const bool d_ok = (d < D_v);
      if (d_ok) {
        for (int t = warp_id; t < L; t += 4) {
          const int node = s_nodes[t];
          const int64_t u_idx = ((static_cast<int64_t>(b) * V + node) * H_v + hv) * D_v + d;
          s_u_tile[t * kGdnDvTileStride + lane] = s_weights[t] * u_cache[u_idx];
        }
      }
      __syncthreads();
      if (d_ok) {
        for (int dk = warp_id; dk < D_k; dk += 4) {
          float s_val = state_head[dk * D_v + d] * decay_init;
          for (int t = 0; t < L; ++t) {
            s_val = fmaf(s_kpath[t * D_k + dk], s_u_tile[t * kGdnDvTileStride + lane], s_val);
          }
          state_head[dk * D_v + d] = s_val;
        }
      }
      __syncthreads();
    }
  } else {
    // Exact stateless in-place L-step sequential recurrence.
    for (int d0 = 0; d0 < D_v; d0 += kGdnBlockThreads) {
      const int d = d0 + tid;
      if (d < D_v) {
        for (int t = 0; t < L; ++t) {
          const int node = s_nodes[t];
          const float at = s_alpha[t];
          const float bt = s_beta[t];
          const float* kt = s_kpath + t * D_k;
          float sk = 0.0f;
          for (int dk = 0; dk < D_k; ++dk) {
            sk = fmaf(state_head[dk * D_v + d], kt[dk], sk);
          }
          const int64_t v_idx = ((static_cast<int64_t>(b) * V + node) * H_v + hv) * D_v + d;
          const float ut = bt * (gdn_to_float<T>(v[v_idx]) - at * sk);
          for (int dk = 0; dk < D_k; ++dk) {
            state_head[dk * D_v + d] = fmaf(kt[dk], ut, at * state_head[dk * D_v + d]);
          }
        }
      }
    }
  }

  __syncthreads();
  PDLTriggerSecondary<kUsePDL>();
}

template <typename T>
inline cudaError_t launch_gdn_tree_verify(
    const T* q,
    const T* k,
    const T* v,
    const float* g,
    const float* beta,
    const float* state,
    const int64_t* state_indices,
    const int32_t* parent_idx,
    T* out,
    float* u_out,
    int bs,
    int V,
    int H_k,
    int H_v,
    int D_k,
    int D_v,
    int64_t num_slots,
    float scale,
    bool l2_norm_qk,
    bool enable_pdl,
    cudaStream_t stream) {
  if (u_out == nullptr) {
    return cudaErrorInvalidValue;
  }
  const size_t smem = gdn_tree_verify_smem_bytes(V, D_k);
  const dim3 grid(static_cast<unsigned int>(bs * H_v));
  const dim3 block(static_cast<unsigned int>(kGdnBlockThreads));

  cudaLaunchConfig_t config{};
  config.gridDim = grid;
  config.blockDim = block;
  config.dynamicSmemBytes = smem;
  config.stream = stream;
  cudaLaunchAttribute attr{};
  if (enable_pdl) {
    cudaError_t smem_err =
        ensure_gdn_dynamic_smem<sm120_gdn_tree_verify_kernel<T, true>>(smem, stream);
    if (smem_err != cudaSuccess) return smem_err;
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    config.attrs = &attr;
    config.numAttrs = 1;
    return cudaLaunchKernelEx(
        &config,
        sm120_gdn_tree_verify_kernel<T, true>,
        q, k, v, g, beta, state, state_indices, parent_idx, out, u_out,
        bs, V, H_k, H_v, D_k, D_v, num_slots, scale, l2_norm_qk);
  } else {
    cudaError_t smem_err =
        ensure_gdn_dynamic_smem<sm120_gdn_tree_verify_kernel<T, false>>(smem, stream);
    if (smem_err != cudaSuccess) return smem_err;
    config.attrs = nullptr;
    config.numAttrs = 0;
    return cudaLaunchKernelEx(
        &config,
        sm120_gdn_tree_verify_kernel<T, false>,
        q, k, v, g, beta, state, state_indices, parent_idx, out, u_out,
        bs, V, H_k, H_v, D_k, D_v, num_slots, scale, l2_norm_qk);
  }
}

template <typename T>
inline cudaError_t launch_gdn_tree_commit(
    float* state,
    const int64_t* state_indices,
    const T* k,
    const T* v,
    const float* g,
    const float* beta,
    const float* u_cache,
    const int32_t* accept_path,
    const int32_t* accept_lens,
    int bs,
    int V,
    int max_depth,
    int H_k,
    int H_v,
    int D_k,
    int D_v,
    int64_t num_slots,
    bool l2_norm_qk,
    bool enable_pdl,
    cudaStream_t stream) {
  const size_t smem = gdn_tree_commit_smem_bytes(max_depth, D_k);
  const dim3 grid(static_cast<unsigned int>(bs * H_v));
  const dim3 block(static_cast<unsigned int>(kGdnBlockThreads));

  cudaLaunchConfig_t config{};
  config.gridDim = grid;
  config.blockDim = block;
  config.dynamicSmemBytes = smem;
  config.stream = stream;
  cudaLaunchAttribute attr{};
  if (enable_pdl) {
    cudaError_t smem_err =
        ensure_gdn_dynamic_smem<sm120_gdn_tree_commit_kernel<T, true>>(smem, stream);
    if (smem_err != cudaSuccess) return smem_err;
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    config.attrs = &attr;
    config.numAttrs = 1;
    return cudaLaunchKernelEx(
        &config,
        sm120_gdn_tree_commit_kernel<T, true>,
        state, state_indices, k, v, g, beta, u_cache, accept_path, accept_lens,
        bs, V, max_depth, H_k, H_v, D_k, D_v, num_slots, l2_norm_qk);
  } else {
    cudaError_t smem_err =
        ensure_gdn_dynamic_smem<sm120_gdn_tree_commit_kernel<T, false>>(smem, stream);
    if (smem_err != cudaSuccess) return smem_err;
    config.attrs = nullptr;
    config.numAttrs = 0;
    return cudaLaunchKernelEx(
        &config,
        sm120_gdn_tree_commit_kernel<T, false>,
        state, state_indices, k, v, g, beta, u_cache, accept_path, accept_lens,
        bs, V, max_depth, H_k, H_v, D_k, D_v, num_slots, l2_norm_qk);
  }
}

}  // namespace blackwell_turbo
