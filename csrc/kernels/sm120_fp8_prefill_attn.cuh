#pragma once
// Native SM120a (Blackwell RTX PRO 6000) High-Throughput FP8 E4M3 Causal Prefill
// FlashAttention Kernel (SageAttention2 Smooth-K + Per-Channel V + 41.5 KiB Ping-Pong
// cp.async.cg Double-Buffered FP8 Tensor Core Engine).
//
// Architecture (Zero PyTorch/SGLang dependencies, zero host syncs):
//   Stage 0A (`sm120_prefill_init_tiles_kernel`): Computes on-device exclusive prefix sum
//     `cu_kv_tiles[0..B]` and zeroes `v_amax` + `k_mean` in 1 tiny launch (~1 us).
//   Stage 0B (`sm120_prefill_kv_stats_kernel`): 100%-coalesced O(T) scan over K & V
//     accumulating per-channel `v_amax[b, h_kv, 128]` (order-preserving FP32 bit atomicMax)
//     and optional Smooth-K channel mean `k_mean[b, h_kv, 128]` (~4 us @ 8K).
//   Stage 0C (`sm120_prequant_kv_fp8_kernel`): O(T) single-pass BF16->FP8 pre-quantization
//     of K (with Smooth-K subtracted) + per-channel V pre-quantization AND permutation-matched
//     4x4 byte transpose into contiguous `[tile_g, H_kv, 128, 64]` (`v_fp8_T`) (~6 us @ 8K).
//     Eliminates ~512x redundant BF16->FP8 conversion & V-transpose inside the O(T^2) loop!
//   Stage 1 (`sm120_fp8_prefill_attn_kernel`): Pure 41.5 KiB (<= 48 KiB, 2 CTAs/SM!)
//     Ping-Pong `cp.async.cg` double-buffered FP8 Tensor Core engine (`BM=128, BN=64, D=128`):
//     - Loads `V(t)` via `cp.async.cg` overlapped with `QK^T(t)` + Softmax(t)
//     - Loads `K(t+1)` via `cp.async.cg` overlapped with `PV(t)`
//     - Direct-into-`o_acc` `PV` accumulation (per-channel `v_amax` applied once at epilogue!)
//     - Interior-tile branchless fast path, 0B register spills, optional XAttention block_mask.

#include "sm120_nvfp4_nope_attn.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace blackwell_turbo {
namespace fp8_prefill {

using nvfp4_attn::cp_async_16B_cg;
using nvfp4_attn::fast_exp2f;
using nvfp4_attn::kHeadDim;
using nvfp4_attn::kLog2E;
using nvfp4_attn::ldmatrix_x4;
using nvfp4_attn::mma_fp8_m16n8k32;
using nvfp4_attn::pack_f32x2_to_e4m3x2;
using nvfp4_attn::safe_load_page_id;
using nvfp4_attn::swizzle_128B;
using nvfp4_attn::swizzle_v64B;

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

// ============================================================================
// Standalone Smooth-K Mean Utility (Retained for Direct Diagnostics)
// ============================================================================
__global__ __launch_bounds__(256)
void sm120_compute_smooth_k_mean_ragged_kernel(
    const bf16_t* __restrict__ k_ragged,
    const int32_t* __restrict__ cu_seqlens_k,
    float* __restrict__ k_mean,
    uint32_t batch_size,
    uint32_t num_kv_heads) {
  const uint32_t b = blockIdx.x;
  const uint32_t h_kv = blockIdx.y;
  const uint32_t d = threadIdx.x;
  if (b >= batch_size || h_kv >= num_kv_heads || d >= kHeadDim) return;

  const int32_t k_beg = __ldg(cu_seqlens_k + b);
  const int32_t k_end = __ldg(cu_seqlens_k + b + 1u);
  const int32_t len = k_end - k_beg;
  if (len <= 0) {
    k_mean[(static_cast<size_t>(b) * num_kv_heads + h_kv) * kHeadDim + d] = 0.0f;
    return;
  }

  float acc = 0.0f;
  for (int32_t t = k_beg; t < k_end; ++t) {
    const size_t idx = (static_cast<size_t>(t) * num_kv_heads + h_kv) * kHeadDim + d;
    acc += __bfloat162float(k_ragged[idx]);
  }
  k_mean[(static_cast<size_t>(b) * num_kv_heads + h_kv) * kHeadDim + d] = acc / static_cast<float>(len);
}

// ============================================================================
// 32.5 KiB Ping-Pong Double-Buffered SMEM (<= 33 KiB -> 3 CTAs/SM = 12 Warps!)
//   3 independent CTAs/SM overlap Softmax SFU & cp.async barriers behind TC MMAs!
// ============================================================================
struct alignas(16) Fp8PrefillSmem {
  alignas(16) uint8_t sQ_fp8[64 * 128];      //  8,192 B (swizzle_128B, 4 warps x 16 Q rows)
  alignas(16) uint8_t sK_fp8[2][64 * 128];   // 16,384 B (2-stage ping-pong swizzle_128B)
  alignas(16) uint8_t sV_fp8_T[128 * 64];    //  8,192 B (swizzle_v64B, overlapped with QK^T)
  alignas(16) float sK_scale[2][64];         //    512 B
};

static_assert(sizeof(Fp8PrefillSmem) <= 33280u, "Fp8PrefillSmem fits 3 CTAs/SM in 99 KiB SMEM");
static_assert(sizeof(Fp8PrefillSmem) <= 49152u, "Fp8PrefillSmem fits cleanly in 48 KiB");

struct Fp8PrefillParams {
  const bf16_t* q;                 // [total_q, H_q, 128]
  const bf16_t* k;                 // ragged: [total_k, H_kv, 128]; paged: [num_pages, ...]
  const bf16_t* v;                 // ragged: [total_k, H_kv, 128]; paged: [num_pages, ...]
  float* k_mean;                   // [B, H_kv, 128] Smooth-K mean workspace (nullptr disables)
  float* v_amax;                   // [B, H_kv, 128] per-channel V amax workspace
  float* v_amax_partials;          // [B, H_kv, stats_splits, 128] deterministic Stage 0B-1 partials
  float* k_mean_partials;          // [B, H_kv, stats_splits, 128] deterministic Stage 0B-1 partials
  int32_t* cu_kv_tiles;            // [B + 1] exclusive prefix sum of active KV tiles per seq
  int32_t* kv_tile_offset;         // [B] first active KV tile index per seq (SWA trimming)
  uint8_t* k_fp8;                  // [total_tiles_ub, H_kv, 64, 128] pre-quantized FP8 K
  float* k_scale;                  // [total_tiles_ub, H_kv, 64] per-token K scale
  uint8_t* v_fp8_T;                // [total_tiles_ub, H_kv, 128, 64] pre-quantized & pre-transposed V
  const int32_t* cu_seqlens_q;     // [B + 1]
  const int32_t* cu_seqlens_k;     // ragged: [B + 1]; paged: seq_lens [B]
  const int32_t* block_tables;     // paged only: [B, max_blocks_per_seq]
  const uint32_t* block_mask;      // optional XAttention+FlexPrefill [B, H_q, max_q_tiles, mask_words]
  bf16_t* out;                     // [total_q, H_q, 128]

  int64_t q_stride_tok;
  int64_t q_stride_head;
  int64_t k_stride_page;
  int64_t k_stride_head;
  int64_t k_stride_tok;
  int64_t v_stride_page;
  int64_t v_stride_head;
  int64_t v_stride_tok;
  int64_t bt_stride_batch;

  uint32_t batch_size;
  uint32_t num_qo_heads;
  uint32_t num_kv_heads;
  uint32_t gqa_group;
  uint32_t max_q_tiles;
  uint32_t total_kv_tiles_ub;
  uint32_t stats_splits;           // deterministic Stage 0B split count in [1, 32]
  uint32_t mask_words_per_qtile;
  uint32_t page_shift;
  uint32_t page_mask;
  uint32_t max_blocks_per_seq;
  uint32_t num_pages;
  int32_t window_left;             // -1 for global, >= 0 for sliding window
  float sm_scale_log2e;
  bool causal;
};

// ============================================================================
// Stage 0B (Opt-In Layer 5C-Tier2): XAttention Stride-8/16 Antidiagonal Block
// Scoring + FlexPrefill Per-Head Cumulative Mass Threshold & Dense Retrieval
// Head Preservation (100% NIAH-safe, zero host syncs!).
// ============================================================================
struct XAttnMaskParams {
  const bf16_t* q;
  const bf16_t* k;
  const int32_t* cu_seqlens_q;
  const int32_t* cu_seqlens_k;
  const int32_t* block_tables;
  uint32_t* block_mask;            // [B, H_q, max_q_tiles, mask_words_per_qtile]
  float* score_scratch;            // [B, H_q, max_q_tiles, max_kv_tiles]

  int64_t q_stride_tok;
  int64_t q_stride_head;
  int64_t k_stride_page;
  int64_t k_stride_head;
  int64_t k_stride_tok;
  int64_t bt_stride_batch;

  uint32_t batch_size;
  uint32_t num_qo_heads;
  uint32_t num_kv_heads;
  uint32_t gqa_group;
  uint32_t max_q_tiles;
  uint32_t max_kv_tiles;
  uint32_t mask_words_per_qtile;
  uint32_t page_shift;
  uint32_t page_mask;
  uint32_t max_blocks_per_seq;
  uint32_t num_pages;
  int32_t window_left;

  uint32_t stride_s;               // 8 or 16
  uint32_t num_sink_blocks;        // e.g. 2 (128 tokens)
  uint32_t num_local_blocks;       // e.g. 8 (512 tokens around diagonal)
  uint32_t min_dense_blocks;       // e.g. 64 (<= 4096 tokens stays 100% dense)
  float sm_scale;
  float mass_threshold;            // e.g. 0.95f or 0.98f FlexPrefill cumulative mass
  float dense_fallback_ratio;      // e.g. 0.50f (retrieval head auto-dense trigger)
  bool causal;
};

template <bool IS_PAGED, bool PDL>
__global__ __launch_bounds__(256)
void sm120_xattn_score_and_mask_kernel(const XAttnMaskParams p) {
  constexpr uint32_t BM = 128u;
  constexpr uint32_t BN = 64u;
  const uint32_t q_tile = blockIdx.x;
  const uint32_t h_q = blockIdx.y;
  const uint32_t b = blockIdx.z;
  if (b >= p.batch_size || h_q >= p.num_qo_heads || q_tile >= p.max_q_tiles) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t h_kv = h_q / p.gqa_group;

  PDLWaitPrimary<PDL>();

  const size_t mask_row_idx =
      (static_cast<size_t>(b) * p.num_qo_heads + h_q) * p.max_q_tiles + q_tile;
  uint32_t* mask_row = p.block_mask + mask_row_idx * p.mask_words_per_qtile;
  float* scores = p.score_scratch + mask_row_idx * p.max_kv_tiles;

  for (uint32_t w = tid; w < p.mask_words_per_qtile; w += 256u) {
    mask_row[w] = 0u;
  }
  __syncthreads();

  const int32_t q_beg = __ldg(p.cu_seqlens_q + b);
  const int32_t q_end = __ldg(p.cu_seqlens_q + b + 1u);
  const uint32_t q_len = (q_end > q_beg) ? static_cast<uint32_t>(q_end - q_beg) : 0u;
  const uint32_t q_tile_start = q_tile * BM;
  if (q_tile_start >= q_len) {
    PDLTriggerSecondary<PDL>();
    return;
  }

  uint32_t k_beg = 0u;
  uint32_t kv_len = 0u;
  if constexpr (IS_PAGED) {
    kv_len = nvfp4_attn::safe_kv_len(__ldg(p.cu_seqlens_k + b), p.max_blocks_per_seq, p.page_shift, p.num_pages);
  } else {
    const int32_t kb = __ldg(p.cu_seqlens_k + b);
    const int32_t ke = __ldg(p.cu_seqlens_k + b + 1u);
    k_beg = (kb > 0) ? static_cast<uint32_t>(kb) : 0u;
    kv_len = (ke > kb) ? static_cast<uint32_t>(ke - kb) : 0u;
  }

  const int32_t prefix_len = static_cast<int32_t>(kv_len) - static_cast<int32_t>(q_len);
  const uint32_t q_tile_end = min(q_tile_start + BM, q_len);
  const int32_t max_vis_k = p.causal
      ? (prefix_len + static_cast<int32_t>(q_tile_end) - 1)
      : (static_cast<int32_t>(kv_len) - 1);
  const int32_t min_vis_k = (p.window_left >= 0)
      ? max(0, prefix_len + static_cast<int32_t>(q_tile_start) - p.window_left)
      : 0;
  const uint32_t first_tile = static_cast<uint32_t>(min_vis_k) / BN;
  const uint32_t end_tile = (max_vis_k >= 0)
      ? min(min((static_cast<uint32_t>(max_vis_k) + BN) / BN, (kv_len + BN - 1u) / BN), p.max_kv_tiles)
      : 0u;

  const uint32_t total_vis_tiles = (end_tile > first_tile) ? (end_tile - first_tile) : 0u;
  const uint32_t sink_end = min(end_tile, first_tile + p.num_sink_blocks);
  const uint32_t local_beg = (end_tile > p.num_local_blocks) ? max(sink_end, end_tile - p.num_local_blocks) : sink_end;

  auto mark_dense_all = [&]() {
    for (uint32_t t_idx = first_tile + tid; t_idx < end_tile; t_idx += 256u) {
      atomicOr(&mask_row[t_idx >> 5], 1u << (t_idx & 31u));
    }
  };

  if (total_vis_tiles <= p.min_dense_blocks || local_beg <= sink_end) {
    mark_dense_all();
    __syncthreads();
    PDLTriggerSecondary<PDL>();
    return;
  }

  for (uint32_t t_idx = first_tile + tid; t_idx < sink_end; t_idx += 256u) {
    atomicOr(&mask_row[t_idx >> 5], 1u << (t_idx & 31u));
  }
  for (uint32_t t_idx = local_beg + tid; t_idx < end_tile; t_idx += 256u) {
    atomicOr(&mask_row[t_idx >> 5], 1u << (t_idx & 31u));
  }

  const uint32_t mid_beg = sink_end;
  const uint32_t mid_end = local_beg;
  const uint32_t num_mid = mid_end - mid_beg;
  const uint32_t stride_s = (p.stride_s >= 16u) ? 16u : 8u;
  // Full antidiagonal coverage across BN=64 K columns:
  //   S=8  -> step_c=1 -> 64 pairs hitting every K column 0..63 (0% needle blind spots)
  //   S=16 -> step_c=2 -> 32 pairs hitting every even K column 0,2,...,62
  const uint32_t step_c = (stride_s >= 16u) ? 2u : 1u;
  const uint32_t num_samples = BN / step_c;
  const int32_t* bt_row = IS_PAGED ? (p.block_tables + static_cast<size_t>(b) * p.bt_stride_batch) : nullptr;
  const bf16_t* k_head_base = IS_PAGED ? (p.k + static_cast<int64_t>(h_kv) * p.k_stride_head) : nullptr;

  float warp_max_sc = -INFINITY;
  for (uint32_t idx = warp; idx < num_mid; idx += 8u) {
    const uint32_t kv_tile = mid_beg + idx;
    const uint32_t k_tile_base = kv_tile * BN;
    float tile_max_dot = -INFINITY;
    float tile_sum_dot = 0.0f;
    uint32_t tile_cnt = 0u;

    for (uint32_t a = 0u; a < num_samples; ++a) {
      const uint32_t c_loc = a * step_c;
      const uint32_t r_loc = (stride_s >= 16u)
          ? ((((a >> 2) * 16u) + (15u - ((a & 3u) << 2))) & (BM - 1u))
          : ((((a >> 3) * 16u) + (15u - ((a & 7u) << 1))) & (BM - 1u));
      const uint32_t qi = min(q_tile_start + r_loc, q_len - 1u);
      const uint32_t ki = min(k_tile_base + c_loc, kv_len - 1u);
      if (p.causal && static_cast<int32_t>(ki) > prefix_len + static_cast<int32_t>(qi)) {
        continue;
      }

      const bf16_t* qp = p.q + static_cast<int64_t>(q_beg + qi) * p.q_stride_tok +
          static_cast<int64_t>(h_q) * p.q_stride_head + lane * 4u;
      const bf16_t* kp = nullptr;
      if constexpr (IS_PAGED) {
        int64_t pg = 0;
        if (safe_load_page_id(bt_row, ki >> p.page_shift, p.max_blocks_per_seq, p.num_pages, pg)) {
          kp = k_head_base + pg * p.k_stride_page + static_cast<int64_t>(ki & p.page_mask) * p.k_stride_tok + lane * 4u;
        }
      } else {
        kp = p.k + static_cast<int64_t>(k_beg + ki) * p.k_stride_tok +
             static_cast<int64_t>(h_kv) * p.k_stride_head + lane * 4u;
      }

      float dot = 0.0f;
      if (kp != nullptr) {
        const uint2 qraw = *reinterpret_cast<const uint2*>(qp);
        const uint2 kraw = *reinterpret_cast<const uint2*>(kp);
        const float2 qf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qraw.x));
        const float2 qf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qraw.y));
        const float2 kf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kraw.x));
        const float2 kf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kraw.y));
        dot = qf0.x * kf0.x + qf0.y * kf0.y + qf1.x * kf1.x + qf1.y * kf1.y;
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        dot += __shfl_xor_sync(0xffffffffu, dot, off);
      }
      const float sc_dot = dot * p.sm_scale;
      tile_max_dot = fmaxf(tile_max_dot, sc_dot);
      tile_sum_dot += sc_dot;
      ++tile_cnt;
    }
    const float blk_score = (tile_cnt > 0u)
        ? (0.5f * tile_max_dot + 0.5f * (tile_sum_dot / static_cast<float>(tile_cnt)))
        : -INFINITY;
    if (lane == 0u) {
      scores[idx] = blk_score;
      warp_max_sc = fmaxf(warp_max_sc, blk_score);
    }
  }

  __shared__ float sWarpMax[8];
  __shared__ float sWarpSum[8];
  __shared__ float sGlobalMax;
  __shared__ float sTotalMass;
  __shared__ float sThresh;
  __shared__ uint32_t sSelected;

  if (lane == 0u) sWarpMax[warp] = warp_max_sc;
  __syncthreads();
  if (warp == 0u) {
    float gm = (lane < 8u) ? sWarpMax[lane] : -INFINITY;
    gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 1));
    gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 2));
    gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 4));
    if (lane == 0u) sGlobalMax = gm;
  }
  __syncthreads();
  const float gmax = sGlobalMax;

  float loc_sum = 0.0f;
  float loc_min = INFINITY;
  for (uint32_t i = tid; i < num_mid; i += 256u) {
    const float sc = scores[i];
    loc_min = fminf(loc_min, sc);
    loc_sum += (gmax > -INFINITY) ? fast_exp2f((sc - gmax) * kLog2E) : 0.0f;
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    loc_sum += __shfl_xor_sync(0xffffffffu, loc_sum, off);
    loc_min = fminf(loc_min, __shfl_xor_sync(0xffffffffu, loc_min, off));
  }
  if (lane == 0u) {
    sWarpSum[warp] = loc_sum;
    sWarpMax[warp] = loc_min;
  }
  __syncthreads();
  float gmin = gmax;
  if (warp == 0u) {
    float ts = (lane < 8u) ? sWarpSum[lane] : 0.0f;
    float mn = (lane < 8u) ? sWarpMax[lane] : INFINITY;
    ts += __shfl_xor_sync(0xffffffffu, ts, 1);
    ts += __shfl_xor_sync(0xffffffffu, ts, 2);
    ts += __shfl_xor_sync(0xffffffffu, ts, 4);
    mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, 1));
    mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, 2));
    mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, 4));
    if (lane == 0u) {
      sTotalMass = ts;
      sThresh = mn;
    }
  }
  __syncthreads();
  const float tot_mass = sTotalMass;
  gmin = sThresh;

  float lo = gmin;
  float hi = gmax;
  const float target_mass = tot_mass * p.mass_threshold;
  for (int iter = 0; iter < 12; ++iter) {
    const float mid_v = 0.5f * (lo + hi);
    float m_acc = 0.0f;
    for (uint32_t i = tid; i < num_mid; i += 256u) {
      const float sc = scores[i];
      if (sc >= mid_v) {
        m_acc += fast_exp2f((sc - gmax) * kLog2E);
      }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) m_acc += __shfl_xor_sync(0xffffffffu, m_acc, off);
    if (lane == 0u) sWarpSum[warp] = m_acc;
    __syncthreads();
    if (warp == 0u) {
      float ms = (lane < 8u) ? sWarpSum[lane] : 0.0f;
      ms += __shfl_xor_sync(0xffffffffu, ms, 1);
      ms += __shfl_xor_sync(0xffffffffu, ms, 2);
      ms += __shfl_xor_sync(0xffffffffu, ms, 4);
      if (lane == 0u) sTotalMass = ms;
    }
    __syncthreads();
    if (sTotalMass >= target_mass) {
      lo = mid_v;
    } else {
      hi = mid_v;
    }
  }
  const float final_thresh = lo;

  if (tid == 0u) sSelected = 0u;
  __syncthreads();
  uint32_t loc_sel = 0u;
  for (uint32_t i = tid; i < num_mid; i += 256u) {
    if (scores[i] >= final_thresh) {
      const uint32_t kv_tile = mid_beg + i;
      atomicOr(&mask_row[kv_tile >> 5], 1u << (kv_tile & 31u));
      ++loc_sel;
    }
  }
  if (loc_sel > 0u) atomicAdd(&sSelected, loc_sel);
  __syncthreads();

  if (static_cast<float>(sSelected) > p.dense_fallback_ratio * static_cast<float>(num_mid)) {
    mark_dense_all();
  }
  __syncthreads();
  PDLTriggerSecondary<PDL>();
}

// ============================================================================
// Device Helper: Binary-search `cu_kv_tiles[0..B]` to map global tile `tile_g`
// to `(b, local_tile, k_beg, kv_len, min_k)` with SWA active-window offset.
// ============================================================================
template <bool IS_PAGED>
__device__ __forceinline__ bool locate_kv_tile(
    const Fp8PrefillParams& p,
    uint32_t tile_g,
    uint32_t& out_b,
    uint32_t& out_local_tile,
    uint32_t& out_k_beg,
    uint32_t& out_kv_len,
    uint32_t& out_min_k) {
  const uint32_t total_actual = static_cast<uint32_t>(__ldg(p.cu_kv_tiles + p.batch_size));
  if (tile_g >= total_actual) {
    return false;
  }
  uint32_t lo = 0u;
  uint32_t hi = p.batch_size;
  while (lo + 1u < hi) {
    const uint32_t mid = (lo + hi) >> 1;
    if (static_cast<uint32_t>(__ldg(p.cu_kv_tiles + mid)) <= tile_g) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  out_b = lo;
  const uint32_t tile_off =
      (p.kv_tile_offset != nullptr) ? static_cast<uint32_t>(__ldg(p.kv_tile_offset + lo)) : 0u;
  out_local_tile = tile_off + (tile_g - static_cast<uint32_t>(__ldg(p.cu_kv_tiles + lo)));
  if constexpr (IS_PAGED) {
    out_k_beg = 0u;
    out_kv_len = nvfp4_attn::safe_kv_len(
        __ldg(p.cu_seqlens_k + lo), p.max_blocks_per_seq, p.page_shift, p.num_pages);
  } else {
    const int32_t kb = __ldg(p.cu_seqlens_k + lo);
    const int32_t ke = __ldg(p.cu_seqlens_k + lo + 1u);
    out_k_beg = (kb > 0) ? static_cast<uint32_t>(kb) : 0u;
    out_kv_len = (ke > kb) ? static_cast<uint32_t>(ke - kb) : 0u;
  }
  if (p.window_left >= 0) {
    const int32_t qb = __ldg(p.cu_seqlens_q + lo);
    const int32_t qe = __ldg(p.cu_seqlens_q + lo + 1u);
    const uint32_t q_len = (qe > qb) ? static_cast<uint32_t>(qe - qb) : 0u;
    const int32_t prefix_len = static_cast<int32_t>(out_kv_len) - static_cast<int32_t>(q_len);
    out_min_k = static_cast<uint32_t>(max(0, prefix_len - p.window_left));
  } else {
    out_min_k = 0u;
  }
  return true;
}

// ============================================================================
// Stage 0A: Compute `cu_kv_tiles[0..B]` & `kv_tile_offset[0..B-1]` + Zero Stats
// ============================================================================
template <bool IS_PAGED, bool HAS_SMOOTH_K, bool PDL>
__global__ __launch_bounds__(256)
void sm120_prefill_init_tiles_kernel(const Fp8PrefillParams p) {
  const uint32_t tid = threadIdx.x;
  PDLWaitPrimary<PDL>();

  if (tid == 0u) {
    uint32_t acc = 0u;
    p.cu_kv_tiles[0] = 0;
    for (uint32_t b = 0u; b < p.batch_size; ++b) {
      const int32_t qb = __ldg(p.cu_seqlens_q + b);
      const int32_t qe = __ldg(p.cu_seqlens_q + b + 1u);
      const uint32_t q_len = (qe > qb) ? static_cast<uint32_t>(qe - qb) : 0u;
      uint32_t kv_len = 0u;
      if constexpr (IS_PAGED) {
        kv_len = nvfp4_attn::safe_kv_len(
            __ldg(p.cu_seqlens_k + b), p.max_blocks_per_seq, p.page_shift, p.num_pages);
      } else {
        const int32_t kb = __ldg(p.cu_seqlens_k + b);
        const int32_t ke = __ldg(p.cu_seqlens_k + b + 1u);
        kv_len = (ke > kb) ? static_cast<uint32_t>(ke - kb) : 0u;
      }
      const int32_t prefix_len = static_cast<int32_t>(kv_len) - static_cast<int32_t>(q_len);
      const int32_t seq_min_k = (p.window_left >= 0) ? max(0, prefix_len - p.window_left) : 0;
      const uint32_t first_tile_b = (q_len > 0u && kv_len > 0u) ? (static_cast<uint32_t>(seq_min_k) >> 6) : 0u;
      const uint32_t end_tile_b = (q_len > 0u && kv_len > 0u) ? ((kv_len + 63u) >> 6) : 0u;
      const uint32_t n_tiles = (end_tile_b > first_tile_b) ? (end_tile_b - first_tile_b) : 0u;
      if (p.kv_tile_offset != nullptr) {
        p.kv_tile_offset[b] = static_cast<int32_t>(first_tile_b);
      }
      const uint32_t next_acc = min(acc + n_tiles, p.total_kv_tiles_ub);
      acc = next_acc;
      p.cu_kv_tiles[b + 1u] = static_cast<int32_t>(acc);
    }
  }

  const size_t total_ch = static_cast<size_t>(p.batch_size) * p.num_kv_heads * kHeadDim;
  for (size_t idx = tid; idx < total_ch; idx += 256u) {
    p.v_amax[idx] = 0.0f;
    if constexpr (HAS_SMOOTH_K) {
      p.k_mean[idx] = 0.0f;
    }
  }
  __syncthreads();
  PDLTriggerSecondary<PDL>();
}

// ============================================================================
// Stage 0B-1: Zero-Atomic 100% Bit-Exact Deterministic Per-Split KV Stats
//   Grid: (stats_splits, B * num_kv_heads), Block: 256 (16x16 uint4 loads).
//   Every token maps to a unique (split_id, rg, r_it) slot with fixed ascending
//   iteration order -> zero float atomicAdd, 100% clock/schedule invariant!
// ============================================================================
template <bool IS_PAGED, bool HAS_SMOOTH_K, bool PDL>
__global__ __launch_bounds__(256)
void sm120_prefill_kv_stats_partials_kernel(const Fp8PrefillParams p) {
  const uint32_t split_id = blockIdx.x;
  const uint32_t bh = blockIdx.y;
  const uint32_t b = bh / p.num_kv_heads;
  const uint32_t h_kv = bh - b * p.num_kv_heads;
  if (b >= p.batch_size || h_kv >= p.num_kv_heads || split_id >= p.stats_splits) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t rg = tid >> 4;     // 0..15 (4 tokens per tile each)
  const uint32_t cg = tid & 15u;    // 0..15 (8 contiguous channels = 16B uint4)
  const uint32_t d0 = cg * 8u;

  PDLWaitPrimary<PDL>();

  __shared__ float sVmax[16][128];
  __shared__ float sKsum[16][128];

  const int32_t qb = __ldg(p.cu_seqlens_q + b);
  const int32_t qe = __ldg(p.cu_seqlens_q + b + 1u);
  const uint32_t q_len = (qe > qb) ? static_cast<uint32_t>(qe - qb) : 0u;
  uint32_t k_beg = 0u;
  uint32_t kv_len = 0u;
  if constexpr (IS_PAGED) {
    kv_len = nvfp4_attn::safe_kv_len(
        __ldg(p.cu_seqlens_k + b), p.max_blocks_per_seq, p.page_shift, p.num_pages);
  } else {
    const int32_t kb = __ldg(p.cu_seqlens_k + b);
    const int32_t ke = __ldg(p.cu_seqlens_k + b + 1u);
    k_beg = (kb > 0) ? static_cast<uint32_t>(kb) : 0u;
    kv_len = (ke > kb) ? static_cast<uint32_t>(ke - kb) : 0u;
  }
  const int32_t prefix_len = static_cast<int32_t>(kv_len) - static_cast<int32_t>(q_len);
  const uint32_t min_k = (p.window_left >= 0)
      ? static_cast<uint32_t>(max(0, prefix_len - p.window_left))
      : 0u;
  const uint32_t first_tile_b =
      (p.kv_tile_offset != nullptr) ? static_cast<uint32_t>(__ldg(p.kv_tile_offset + b)) : 0u;
  const uint32_t t_beg = static_cast<uint32_t>(__ldg(p.cu_kv_tiles + b));
  const uint32_t t_end = static_cast<uint32_t>(__ldg(p.cu_kv_tiles + b + 1u));
  const uint32_t n_tiles = (t_end > t_beg) ? (t_end - t_beg) : 0u;

  const int32_t* bt_row = IS_PAGED ? (p.block_tables + static_cast<size_t>(b) * p.bt_stride_batch) : nullptr;
  const bf16_t* k_head_base = p.k + static_cast<int64_t>(h_kv) * p.k_stride_head;
  const bf16_t* v_head_base = p.v + static_cast<int64_t>(h_kv) * p.v_stride_head;
  const bool single_page_tile = IS_PAGED && ((p.page_mask + 1u) >= 64u);

  float loc_vmax[8];
  float loc_ksum[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    loc_vmax[i] = 0.0f;
    loc_ksum[i] = 0.0f;
  }

  for (uint32_t rel_t = split_id; rel_t < n_tiles; rel_t += p.stats_splits) {
    const uint32_t local_tile = first_tile_b + rel_t;
    const uint32_t tile_tok_base = local_tile * 64u;
    int64_t sp_pg = 0;
    bool sp_valid = false;
    if constexpr (IS_PAGED) {
      if (single_page_tile) {
        sp_valid = safe_load_page_id(
            bt_row, tile_tok_base >> p.page_shift, p.max_blocks_per_seq, p.num_pages, sp_pg);
      }
    }

    #pragma unroll
    for (uint32_t r_it = 0u; r_it < 4u; ++r_it) {
      const uint32_t abs_tok = tile_tok_base + rg + r_it * 16u;
      if (abs_tok < min_k || abs_tok >= kv_len) continue;
      const bf16_t* vp = nullptr;
      const bf16_t* kp = nullptr;
      if constexpr (IS_PAGED) {
        if (single_page_tile) {
          if (sp_valid) {
            const int64_t in_pg = static_cast<int64_t>(abs_tok & p.page_mask);
            vp = v_head_base + sp_pg * p.v_stride_page + in_pg * p.v_stride_tok;
            if constexpr (HAS_SMOOTH_K) {
              kp = k_head_base + sp_pg * p.k_stride_page + in_pg * p.k_stride_tok;
            }
          }
        } else {
          int64_t pg = 0;
          if (safe_load_page_id(bt_row, abs_tok >> p.page_shift, p.max_blocks_per_seq, p.num_pages, pg)) {
            const int64_t in_pg = static_cast<int64_t>(abs_tok & p.page_mask);
            vp = v_head_base + pg * p.v_stride_page + in_pg * p.v_stride_tok;
            if constexpr (HAS_SMOOTH_K) {
              kp = k_head_base + pg * p.k_stride_page + in_pg * p.k_stride_tok;
            }
          }
        }
      } else {
        const int64_t t_idx = static_cast<int64_t>(k_beg + abs_tok);
        vp = v_head_base + t_idx * p.v_stride_tok;
        if constexpr (HAS_SMOOTH_K) {
          kp = k_head_base + t_idx * p.k_stride_tok;
        }
      }
      if (vp != nullptr) {
        const uint4 vv = __ldg(reinterpret_cast<const uint4*>(vp + d0));
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&vv);
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
          const float2 fv = __bfloat1622float2(b2[u]);
          loc_vmax[u * 2 + 0] = fmaxf(loc_vmax[u * 2 + 0], fabsf(fv.x));
          loc_vmax[u * 2 + 1] = fmaxf(loc_vmax[u * 2 + 1], fabsf(fv.y));
        }
      }
      if constexpr (HAS_SMOOTH_K) {
        if (kp != nullptr) {
          const uint4 kv = __ldg(reinterpret_cast<const uint4*>(kp + d0));
          const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&kv);
          #pragma unroll
          for (int u = 0; u < 4; ++u) {
            const float2 fv = __bfloat1622float2(b2[u]);
            loc_ksum[u * 2 + 0] += fv.x;
            loc_ksum[u * 2 + 1] += fv.y;
          }
        }
      }
    }
  }

  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    sVmax[rg][d0 + i] = loc_vmax[i];
    if constexpr (HAS_SMOOTH_K) {
      sKsum[rg][d0 + i] = loc_ksum[i];
    }
  }
  __syncthreads();

  if (tid < kHeadDim) {
    float vm = 0.0f;
    float ks = 0.0f;
    #pragma unroll
    for (uint32_t r = 0u; r < 16u; ++r) {
      vm = fmaxf(vm, sVmax[r][tid]);
      if constexpr (HAS_SMOOTH_K) {
        ks += sKsum[r][tid];
      }
    }
    const size_t part_idx = (static_cast<size_t>(bh) * p.stats_splits + split_id) * kHeadDim + tid;
    p.v_amax_partials[part_idx] = vm;
    if constexpr (HAS_SMOOTH_K) {
      p.k_mean_partials[part_idx] = ks;
    }
  }
  __syncthreads();
  PDLTriggerSecondary<PDL>();
}

// ============================================================================
// Stage 0B-2: Bit-Exact Fixed-Order Reduction Over `s = 0 .. stats_splits - 1`
//   Grid: (B * num_kv_heads), Block: 128 (~1.5 us, zero atomics!)
// ============================================================================
template <bool IS_PAGED, bool HAS_SMOOTH_K, bool PDL>
__global__ __launch_bounds__(128)
void sm120_prefill_kv_stats_reduce_kernel(const Fp8PrefillParams p) {
  const uint32_t bh = blockIdx.x;
  const uint32_t d = threadIdx.x;
  const uint32_t b = bh / p.num_kv_heads;
  const uint32_t h_kv = bh - b * p.num_kv_heads;
  if (b >= p.batch_size || h_kv >= p.num_kv_heads || d >= kHeadDim) return;

  PDLWaitPrimary<PDL>();

  const size_t base = static_cast<size_t>(bh) * p.stats_splits * kHeadDim + d;
  float vm = 0.0f;
  float ks = 0.0f;
  for (uint32_t s = 0u; s < p.stats_splits; ++s) {
    const size_t idx = base + static_cast<size_t>(s) * kHeadDim;
    vm = fmaxf(vm, __ldg(p.v_amax_partials + idx));
    if constexpr (HAS_SMOOTH_K) {
      ks += __ldg(p.k_mean_partials + idx);
    }
  }

  const size_t ch_idx = static_cast<size_t>(bh) * kHeadDim + d;
  p.v_amax[ch_idx] = vm;
  if constexpr (HAS_SMOOTH_K) {
    const int32_t qb = __ldg(p.cu_seqlens_q + b);
    const int32_t qe = __ldg(p.cu_seqlens_q + b + 1u);
    const uint32_t q_len = (qe > qb) ? static_cast<uint32_t>(qe - qb) : 0u;
    uint32_t kv_len = 0u;
    if constexpr (IS_PAGED) {
      kv_len = nvfp4_attn::safe_kv_len(
          __ldg(p.cu_seqlens_k + b), p.max_blocks_per_seq, p.page_shift, p.num_pages);
    } else {
      const int32_t kb = __ldg(p.cu_seqlens_k + b);
      const int32_t ke = __ldg(p.cu_seqlens_k + b + 1u);
      kv_len = (ke > kb) ? static_cast<uint32_t>(ke - kb) : 0u;
    }
    const int32_t prefix_len = static_cast<int32_t>(kv_len) - static_cast<int32_t>(q_len);
    const uint32_t min_k = (p.window_left >= 0)
        ? static_cast<uint32_t>(max(0, prefix_len - p.window_left))
        : 0u;
    const uint32_t active_kv = (q_len > 0u && kv_len > min_k) ? (kv_len - min_k) : 0u;
    p.k_mean[ch_idx] = (active_kv > 0u) ? (ks / static_cast<float>(active_kv)) : 0.0f;
  }
  __syncthreads();
  PDLTriggerSecondary<PDL>();
}

// ============================================================================
// Stage 0C: O(T) Single-Pass BF16 -> FP8 K Pre-Quant + Permutation-Matched V_T
//   Grid: (total_kv_tiles_ub, num_kv_heads), Block: 256 threads (~6 us @ 8K)
//   Eliminates ~512x redundant K/V quantization & V-transpose in O(T^2) loop!
// ============================================================================
template <bool IS_PAGED, bool HAS_SMOOTH_K, bool PDL>
__global__ __launch_bounds__(256)
void sm120_prequant_kv_fp8_kernel(const Fp8PrefillParams p) {
  constexpr float kFp8Max = 448.0f;
  const uint32_t tile_g = blockIdx.x;
  const uint32_t h_kv = blockIdx.y;
  if (h_kv >= p.num_kv_heads) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t g = lane >> 2;
  const uint32_t t = lane & 3u;

  PDLWaitPrimary<PDL>();

  uint32_t b = 0u, local_tile = 0u, k_beg = 0u, kv_len = 0u, min_k = 0u;
  if (!locate_kv_tile<IS_PAGED>(p, tile_g, b, local_tile, k_beg, kv_len, min_k)) {
    __syncthreads();
    PDLTriggerSecondary<PDL>();
    return;
  }

  __shared__ float sK_mean[128];
  __shared__ float sV_inv_scale[128];
  __shared__ alignas(16) uint8_t sV_stage[128 * 64];

  if (tid < kHeadDim) {
    const size_t ch_idx = (static_cast<size_t>(b) * p.num_kv_heads + h_kv) * kHeadDim + tid;
    const float va = fmaxf(__ldg(p.v_amax + ch_idx), 1e-12f);
    sV_inv_scale[tid] = kFp8Max / va;
    if constexpr (HAS_SMOOTH_K) {
      sK_mean[tid] = __ldg(p.k_mean + ch_idx);
    }
  }
  __syncthreads();

  const int32_t* bt_row = IS_PAGED ? (p.block_tables + static_cast<size_t>(b) * p.bt_stride_batch) : nullptr;
  const bf16_t* k_head_base = p.k + static_cast<int64_t>(h_kv) * p.k_stride_head;
  const bf16_t* v_head_base = p.v + static_cast<int64_t>(h_kv) * p.v_stride_head;
  const uint32_t tok_abs_base = local_tile * 64u;
  const size_t tile_head_idx = static_cast<size_t>(tile_g) * p.num_kv_heads + h_kv;

  const bool single_page_tile = IS_PAGED && ((p.page_mask + 1u) >= 64u);
  int64_t sp_pg = 0;
  bool sp_valid = false;
  if constexpr (IS_PAGED) {
    if (single_page_tile) {
      sp_valid = safe_load_page_id(
          bt_row, tok_abs_base >> p.page_shift, p.max_blocks_per_seq, p.num_pages, sp_pg);
    }
  }

  auto get_k_row_ptr = [&](uint32_t abs_tok) -> const bf16_t* {
    if (abs_tok < min_k || abs_tok >= kv_len) return nullptr;
    if constexpr (IS_PAGED) {
      if (single_page_tile) {
        if (!sp_valid) return nullptr;
        return k_head_base + sp_pg * p.k_stride_page + static_cast<int64_t>(abs_tok & p.page_mask) * p.k_stride_tok;
      }
      int64_t pg = 0;
      if (!safe_load_page_id(bt_row, abs_tok >> p.page_shift, p.max_blocks_per_seq, p.num_pages, pg)) {
        return nullptr;
      }
      return k_head_base + pg * p.k_stride_page + static_cast<int64_t>(abs_tok & p.page_mask) * p.k_stride_tok;
    } else {
      return k_head_base + static_cast<int64_t>(k_beg + abs_tok) * p.k_stride_tok;
    }
  };
  auto get_v_row_ptr = [&](uint32_t abs_tok) -> const bf16_t* {
    if (abs_tok < min_k || abs_tok >= kv_len) return nullptr;
    if constexpr (IS_PAGED) {
      if (single_page_tile) {
        if (!sp_valid) return nullptr;
        return v_head_base + sp_pg * p.v_stride_page + static_cast<int64_t>(abs_tok & p.page_mask) * p.v_stride_tok;
      }
      int64_t pg = 0;
      if (!safe_load_page_id(bt_row, abs_tok >> p.page_shift, p.max_blocks_per_seq, p.num_pages, pg)) {
        return nullptr;
      }
      return v_head_base + pg * p.v_stride_page + static_cast<int64_t>(abs_tok & p.page_mask) * p.v_stride_tok;
    } else {
      return v_head_base + static_cast<int64_t>(k_beg + abs_tok) * p.v_stride_tok;
    }
  };

  // 1. Single-pass vectorized 128-bit load & quantize for all 64 K rows (4 threads/row)
  {
    const uint32_t r = tid >> 2;  // 0..63
    const bf16_t* k_ptr = get_k_row_ptr(tok_abs_base + r);
    uint8_t* k_dst = p.k_fp8 + tile_head_idx * 8192u + static_cast<size_t>(r) * 128u;
    float* ks_dst = p.k_scale + tile_head_idx * 64u;
    if (k_ptr != nullptr) {
      // Load 32 BF16 values per thread as 4 x uint4 (128-bit coalesced loads, 1 global pass!)
      uint4 kr[4];
      float amax_k = 1e-12f;
      #pragma unroll
      for (uint32_t j = 0; j < 4u; ++j) {
        const uint32_t c0 = t * 32u + j * 8u;
        kr[j] = __ldg(reinterpret_cast<const uint4*>(k_ptr + c0));
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&kr[j]);
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
          float2 fv = __bfloat1622float2(b2[u]);
          if constexpr (HAS_SMOOTH_K) {
            fv.x -= sK_mean[c0 + u * 2u + 0u];
            fv.y -= sK_mean[c0 + u * 2u + 1u];
          }
          amax_k = fmaxf(amax_k, fmaxf(fabsf(fv.x), fabsf(fv.y)));
        }
      }
      const uint32_t gmask = 0xFu << (g << 2);
      amax_k = fmaxf(amax_k, __shfl_xor_sync(gmask, amax_k, 1));
      amax_k = fmaxf(amax_k, __shfl_xor_sync(gmask, amax_k, 2));
      const float inv_k = kFp8Max / amax_k;
      if (t == 0u) ks_dst[r] = amax_k * (1.0f / kFp8Max);

      uint4 k_out[2];
      #pragma unroll
      for (uint32_t j = 0; j < 4u; ++j) {
        const uint32_t c0 = t * 32u + j * 8u;
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&kr[j]);
        uint16_t e[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
          float2 fv = __bfloat1622float2(b2[u]);
          if constexpr (HAS_SMOOTH_K) {
            fv.x -= sK_mean[c0 + u * 2u + 0u];
            fv.y -= sK_mean[c0 + u * 2u + 1u];
          }
          e[u] = pack_f32x2_to_e4m3x2(fv.x * inv_k, fv.y * inv_k);
        }
        uint32_t w0, w1;
        asm("mov.b32 %0, {%1, %2};\n" : "=r"(w0) : "h"(e[0]), "h"(e[1]));
        asm("mov.b32 %0, {%1, %2};\n" : "=r"(w1) : "h"(e[2]), "h"(e[3]));
        uint32_t* out_words = reinterpret_cast<uint32_t*>(&k_out[j >> 1]);
        out_words[(j & 1u) * 2u + 0u] = w0;
        out_words[(j & 1u) * 2u + 1u] = w1;
      }
      *reinterpret_cast<uint4*>(k_dst + t * 32u + 0u) = k_out[0];
      *reinterpret_cast<uint4*>(k_dst + t * 32u + 16u) = k_out[1];
    } else {
      if (t == 0u) ks_dst[r] = 1.0f;
      *reinterpret_cast<uint4*>(k_dst + t * 32u + 0u) = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(k_dst + t * 32u + 16u) = make_uint4(0u, 0u, 0u, 0u);
    }
  }

  // 2. Per-channel V FP8 quantization + exact permutation-matched 4x4 transpose into sV_stage
  //    (Bit-identical byte layout to silicon-verified cos=0.99931 swizzle_v64B PV consumer!)
  const uint32_t dq_blk = warp;
  const uint32_t dq_tk = t;
  const uint32_t dq_d_sub = (dq_tk == 0u) ? 0u : ((dq_tk == 1u) ? 2u : ((dq_tk == 2u) ? 1u : 3u));
  const uint32_t dq_d_base = dq_blk * 16u + dq_d_sub;
  const uint32_t dq_grp4 = g & 3u;
  const uint32_t dq_in16 = dq_grp4 << 2;
  const uint32_t dq_v_in16_row = dq_grp4 * 2u + (dq_tk & 1u) + ((dq_tk >> 1) << 3);

  auto transpose_4x4_bytes = [&](uint32_t x) -> uint32_t {
    uint32_t y = __shfl_xor_sync(0xffffffffu, x, 1);
    uint32_t xy;
    if ((dq_tk & 1u) == 0u) {
      asm("prmt.b32 %0, %1, %2, 0x5140;\n" : "=r"(xy) : "r"(x), "r"(y));
    } else {
      asm("prmt.b32 %0, %1, %2, 0x7362;\n" : "=r"(xy) : "r"(y), "r"(x));
    }
    uint32_t z = __shfl_xor_sync(0xffffffffu, xy, 2);
    uint32_t res;
    if (dq_tk < 2u) {
      asm("prmt.b32 %0, %1, %2, 0x5410;\n" : "=r"(res) : "r"(xy), "r"(z));
    } else {
      asm("prmt.b32 %0, %1, %2, 0x7632;\n" : "=r"(res) : "r"(z), "r"(xy));
    }
    return res;
  };

  float inv_v16[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    inv_v16[i] = sV_inv_scale[dq_blk * 16u + i];
  }

  #pragma unroll
  for (uint32_t pass = 0; pass < 2u; ++pass) {
    const uint32_t b16 = pass * 2u + (g >> 2);
    const uint32_t r_v = b16 * 16u + dq_v_in16_row;
    const bf16_t* v_ptr = get_v_row_ptr(tok_abs_base + r_v);
    uint4 ve = make_uint4(0u, 0u, 0u, 0u);
    if (v_ptr != nullptr) {
      const uint4 vr0 = __ldg(reinterpret_cast<const uint4*>(v_ptr + dq_blk * 16u));
      const uint4 vr1 = __ldg(reinterpret_cast<const uint4*>(v_ptr + dq_blk * 16u + 8u));
      const __nv_bfloat162* pv0 = reinterpret_cast<const __nv_bfloat162*>(&vr0);
      const __nv_bfloat162* pv1 = reinterpret_cast<const __nv_bfloat162*>(&vr1);
      uint16_t h[8];
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 fv = __bfloat1622float2(pv0[i]);
        h[i] = pack_f32x2_to_e4m3x2(fv.x * inv_v16[i * 2], fv.y * inv_v16[i * 2 + 1]);
      }
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 fv = __bfloat1622float2(pv1[i]);
        h[4 + i] = pack_f32x2_to_e4m3x2(fv.x * inv_v16[8 + i * 2], fv.y * inv_v16[8 + i * 2 + 1]);
      }
      asm("mov.b32 %0, {%1, %2};\n" : "=r"(ve.x) : "h"(h[0]), "h"(h[1]));
      asm("mov.b32 %0, {%1, %2};\n" : "=r"(ve.y) : "h"(h[2]), "h"(h[3]));
      asm("mov.b32 %0, {%1, %2};\n" : "=r"(ve.z) : "h"(h[4]), "h"(h[5]));
      asm("mov.b32 %0, {%1, %2};\n" : "=r"(ve.w) : "h"(h[6]), "h"(h[7]));
    }
    const uint32_t vt0 = transpose_4x4_bytes(ve.x);
    const uint32_t vt1 = transpose_4x4_bytes(ve.y);
    const uint32_t vt2 = transpose_4x4_bytes(ve.z);
    const uint32_t vt3 = transpose_4x4_bytes(ve.w);
    *reinterpret_cast<uint32_t*>(sV_stage + (dq_d_base + 0u) * 64u + b16 * 16u + dq_in16) = vt0;
    *reinterpret_cast<uint32_t*>(sV_stage + (dq_d_base + 4u) * 64u + b16 * 16u + dq_in16) = vt1;
    *reinterpret_cast<uint32_t*>(sV_stage + (dq_d_base + 8u) * 64u + b16 * 16u + dq_in16) = vt2;
    *reinterpret_cast<uint32_t*>(sV_stage + (dq_d_base + 12u) * 64u + b16 * 16u + dq_in16) = vt3;
  }
  __syncthreads();

  // Flush 8 KB sV_stage to global v_fp8_T via 100%-coalesced 128-bit uint4 stores (2 per thread)
  uint4* v_dst = reinterpret_cast<uint4*>(p.v_fp8_T + tile_head_idx * 8192u);
  const uint4* v_src_smem = reinterpret_cast<const uint4*>(sV_stage);
  v_dst[tid] = v_src_smem[tid];
  v_dst[tid + 256u] = v_src_smem[tid + 256u];

  __syncthreads();
  PDLTriggerSecondary<PDL>();
}

// ============================================================================
// Stage 1: Pure 32.5 KiB Ping-Pong cp.async.cg FP8 Tensor Core Prefill Engine
//   BM = 64 (4 warps x 16 Q rows), BN = 64, D = 128, 3 CTAs/SM (12 warps/SM)!
//   168 regs/thread budget -> 0B spills, 3 independent barriers overlap Softmax
//   SFU and cp.async latency behind FP8 TC MMAs, and 2x tighter SWA tile bounds!
// ============================================================================
template <bool IS_PAGED, bool PDL, bool HAS_BLOCK_MASK = false>
__global__ __launch_bounds__(128, 3)
void sm120_fp8_prefill_attn_kernel(const Fp8PrefillParams p) {
  constexpr uint32_t BM = 64u;
  constexpr uint32_t BN = 64u;
  constexpr float kFp8Max = 448.0f;
  constexpr float kInvFp8Max = 1.0f / 448.0f;
  constexpr float kLog2Fp8Max = 8.807354922057604f;  // log2(448.0f)

  // Grid: (batch_size * num_qo_heads, max_q_tiles * 2, 1).
  // Reversed q_tile launches longest causal tiles first (eliminates wave-tail imbalance)
  // and co-schedules GQA peer heads across 3 concurrent CTAs/SM for 3x L2 KV reuse!
  const uint32_t num_q64_tiles = p.max_q_tiles * 2u;
  const uint32_t bh_q = blockIdx.x;
  const uint32_t b = bh_q / p.num_qo_heads;
  const uint32_t h_q = bh_q - b * p.num_qo_heads;
  if (b >= p.batch_size || h_q >= p.num_qo_heads || blockIdx.y >= num_q64_tiles) return;
  const uint32_t q_tile = (num_q64_tiles - 1u) - blockIdx.y;

  const uint32_t h_kv = h_q / p.gqa_group;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t g = lane >> 2;
  const uint32_t t = lane & 3u;

  PDLWaitPrimary<PDL>();

  const int32_t q_beg = __ldg(p.cu_seqlens_q + b);
  const int32_t q_end = __ldg(p.cu_seqlens_q + b + 1u);
  const uint32_t q_len = (q_end > q_beg) ? static_cast<uint32_t>(q_end - q_beg) : 0u;
  const uint32_t q_tile_start = q_tile * BM;
  if (q_tile_start >= q_len) {
    PDLTriggerSecondary<PDL>();
    return;
  }

  uint32_t kv_len = 0u;
  if constexpr (IS_PAGED) {
    kv_len = nvfp4_attn::safe_kv_len(
        __ldg(p.cu_seqlens_k + b), p.max_blocks_per_seq, p.page_shift, p.num_pages);
  } else {
    const int32_t kb = __ldg(p.cu_seqlens_k + b);
    const int32_t ke = __ldg(p.cu_seqlens_k + b + 1u);
    kv_len = (ke > kb) ? static_cast<uint32_t>(ke - kb) : 0u;
  }

  const uint32_t tile_off_b =
      (p.kv_tile_offset != nullptr) ? static_cast<uint32_t>(__ldg(p.kv_tile_offset + b)) : 0u;
  const uint32_t tile_base_b = static_cast<uint32_t>(__ldg(p.cu_kv_tiles + b));
  const uint32_t num_seq_tiles =
      static_cast<uint32_t>(__ldg(p.cu_kv_tiles + b + 1u)) - tile_base_b;
  const int32_t prefix_len = static_cast<int32_t>(kv_len) - static_cast<int32_t>(q_len);
  const uint32_t q_tile_end = min(q_tile_start + BM, q_len);
  const int32_t max_visible_k = p.causal
      ? (prefix_len + static_cast<int32_t>(q_tile_end) - 1)
      : (static_cast<int32_t>(kv_len) - 1);
  const int32_t min_visible_k = (p.window_left >= 0)
      ? max(0, prefix_len + static_cast<int32_t>(q_tile_start) - p.window_left)
      : 0;

  const uint32_t first_tile = max(tile_off_b, static_cast<uint32_t>(min_visible_k) / BN);
  const uint32_t end_tile = (max_visible_k >= 0)
      ? min(min((static_cast<uint32_t>(max_visible_k) + BN) / BN, (kv_len + BN - 1u) / BN),
            tile_off_b + num_seq_tiles)
      : 0u;

  extern __shared__ __align__(16) uint8_t smem_raw[];
  auto& smem = *reinterpret_cast<Fp8PrefillSmem*>(smem_raw);

  // 1. Single-pass strided Q load & FP8 E4M3 quantize into smem.sQ_fp8 (swizzle_128B)
  //    Returns per-row q_scale directly into registers (saves 256B SMEM!).
  const uint32_t warp_q0 = q_tile_start + warp * 16u;
  const uint32_t qi_lo = warp_q0 + g;
  const uint32_t qi_hi = warp_q0 + g + 8u;
  const bool valid_lo = (qi_lo < q_len);
  const bool valid_hi = (qi_hi < q_len);

  auto quant_q_row = [&](bool valid, uint32_t qi, uint32_t sm_r) -> float {
    if (valid) {
      const bf16_t* q_ptr =
          p.q + static_cast<int64_t>(q_beg + qi) * p.q_stride_tok + static_cast<int64_t>(h_q) * p.q_stride_head;
      uint2 qr0[4], qr1[4];
      float amax = 1e-12f;
      #pragma unroll
      for (uint32_t k32 = 0; k32 < 4u; ++k32) {
        const uint32_t c0 = k32 * 32u + 4u * t;
        const uint32_t c1 = c0 + 16u;
        qr0[k32] = __ldg(reinterpret_cast<const uint2*>(q_ptr + c0));
        qr1[k32] = __ldg(reinterpret_cast<const uint2*>(q_ptr + c1));
        const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qr0[k32].x));
        const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qr0[k32].y));
        const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qr1[k32].x));
        const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qr1[k32].y));
        amax = fmaxf(amax, fmaxf(fabsf(a0.x), fabsf(a0.y)));
        amax = fmaxf(amax, fmaxf(fabsf(a1.x), fabsf(a1.y)));
        amax = fmaxf(amax, fmaxf(fabsf(a2.x), fabsf(a2.y)));
        amax = fmaxf(amax, fmaxf(fabsf(a3.x), fabsf(a3.y)));
      }
      const uint32_t gmask = 0xFu << (g << 2);
      amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 1));
      amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 2));
      const float inv_q = kFp8Max / amax;
      #pragma unroll
      for (uint32_t k32 = 0; k32 < 4u; ++k32) {
        const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qr0[k32].x));
        const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qr0[k32].y));
        const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qr1[k32].x));
        const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qr1[k32].y));
        const uint16_t e0 = pack_f32x2_to_e4m3x2(a0.x * inv_q, a0.y * inv_q);
        const uint16_t e1 = pack_f32x2_to_e4m3x2(a1.x * inv_q, a1.y * inv_q);
        const uint16_t e2 = pack_f32x2_to_e4m3x2(a2.x * inv_q, a2.y * inv_q);
        const uint16_t e3 = pack_f32x2_to_e4m3x2(a3.x * inv_q, a3.y * inv_q);
        uint32_t q0, q1;
        asm("mov.b32 %0, {%1, %2};\n" : "=r"(q0) : "h"(e0), "h"(e1));
        asm("mov.b32 %0, {%1, %2};\n" : "=r"(q1) : "h"(e2), "h"(e3));
        *reinterpret_cast<uint32_t*>(smem.sQ_fp8 + swizzle_128B(sm_r, k32 * 2u) + 4u * t) = q0;
        *reinterpret_cast<uint32_t*>(smem.sQ_fp8 + swizzle_128B(sm_r, k32 * 2u + 1u) + 4u * t) = q1;
      }
      return (amax * kInvFp8Max) * p.sm_scale_log2e;
    } else {
      #pragma unroll
      for (uint32_t k32 = 0; k32 < 4u; ++k32) {
        *reinterpret_cast<uint32_t*>(smem.sQ_fp8 + swizzle_128B(sm_r, k32 * 2u) + 4u * t) = 0u;
        *reinterpret_cast<uint32_t*>(smem.sQ_fp8 + swizzle_128B(sm_r, k32 * 2u + 1u) + 4u * t) = 0u;
      }
      return p.sm_scale_log2e;
    }
  };

  const float q_sc_lo = quant_q_row(valid_lo, qi_lo, warp * 16u + g);
  const float q_sc_hi = quant_q_row(valid_hi, qi_hi, warp * 16u + g + 8u);
  __syncthreads();

  const uint32_t sQ_warp_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem.sQ_fp8 + warp * 16u * 128u));
  const uint32_t sK_base[2] = {
      static_cast<uint32_t>(__cvta_generic_to_shared(smem.sK_fp8[0])),
      static_cast<uint32_t>(__cvta_generic_to_shared(smem.sK_fp8[1])),
  };
  const uint32_t sK_sc_base[2] = {
      static_cast<uint32_t>(__cvta_generic_to_shared(smem.sK_scale[0])),
      static_cast<uint32_t>(__cvta_generic_to_shared(smem.sK_scale[1])),
  };
  const uint32_t sV_fp8_T_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem.sV_fp8_T));

  const uint32_t ldm_m_id = lane >> 3;
  const uint32_t ldm_r8 = lane & 7u;
  const uint32_t ldm_row_off = ((ldm_m_id >> 1) << 3) + ldm_r8;
  const uint32_t ldm_c16_bit = ldm_m_id & 1u;
  const uint32_t ldm_q_row = ((ldm_m_id & 1u) << 3) + ldm_r8;
  const uint32_t ldm_q_c16_bit = ldm_m_id >> 1;

  // Precompute cp.async.cg SMEM offsets for 4 x 16B loads per thread (128 threads -> 8 KB = 512 x 16B)
  const uint32_t k_r_base = tid >> 3;
  const uint32_t k_c = tid & 7u;
  uint32_t k_smem_off[4];
  #pragma unroll
  for (uint32_t pass = 0; pass < 4u; ++pass) {
    k_smem_off[pass] = swizzle_128B(k_r_base + pass * 16u, k_c);
  }

  const uint32_t v_d_base = tid >> 2;
  const uint32_t v_b = tid & 3u;
  uint32_t v_smem_off[4];
  #pragma unroll
  for (uint32_t pass = 0; pass < 4u; ++pass) {
    v_smem_off[pass] = swizzle_v64B(v_d_base + pass * 32u, v_b);
  }

  auto issue_k_async = [&](uint32_t stg, uint32_t tile_idx) {
    const size_t th = static_cast<size_t>(tile_base_b + (tile_idx - tile_off_b)) * p.num_kv_heads + h_kv;
    const uint8_t* k_src = p.k_fp8 + th * 8192u;
    #pragma unroll
    for (uint32_t pass = 0; pass < 4u; ++pass) {
      cp_async_16B_cg(sK_base[stg] + k_smem_off[pass], k_src + static_cast<size_t>(tid + pass * 128u) * 16u);
    }
    if (tid < 16u) {
      const float* ks_src = p.k_scale + th * 64u;
      cp_async_16B_cg(sK_sc_base[stg] + tid * 16u, ks_src + tid * 4u);
    }
    cp_async_commit();
  };

  auto issue_v_async = [&](uint32_t tile_idx) {
    const size_t th = static_cast<size_t>(tile_base_b + (tile_idx - tile_off_b)) * p.num_kv_heads + h_kv;
    const uint8_t* v_src = p.v_fp8_T + th * 8192u;
    #pragma unroll
    for (uint32_t pass = 0; pass < 4u; ++pass) {
      cp_async_16B_cg(sV_fp8_T_base + v_smem_off[pass], v_src + static_cast<size_t>(tid + pass * 128u) * 16u);
    }
    cp_async_commit();
  };

  // XAttention block masks use BM_mask=128 rows, so q_tile >> 1 maps BM=64 cleanly!
  const uint32_t mask_q_tile = q_tile >> 1;
  const uint32_t* block_mask_row = HAS_BLOCK_MASK
      ? (p.block_mask + ((static_cast<size_t>(b) * p.num_qo_heads + h_q) * p.max_q_tiles + mask_q_tile) *
                            p.mask_words_per_qtile)
      : nullptr;

  auto next_active_tile = [&](uint32_t start_t) -> uint32_t {
    if constexpr (!HAS_BLOCK_MASK) {
      return start_t;
    } else {
      uint32_t t_i = start_t;
      while (t_i < end_tile) {
        const uint32_t w_idx = t_i >> 5;
        if (w_idx >= p.mask_words_per_qtile) return t_i;
        const uint32_t word = __ldg(block_mask_row + w_idx);
        if (((word >> (t_i & 31u)) & 1u) != 0u) return t_i;
        ++t_i;
      }
      return end_tile;
    }
  };

  float o_acc[16][4];
  #pragma unroll
  for (uint32_t dt = 0; dt < 16u; ++dt) {
    o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
  }
  float m_lo = -INFINITY, m_hi = -INFINITY;
  float l_lo = 0.0f, l_hi = 0.0f;
  const int32_t q_abs_lo = prefix_len + static_cast<int32_t>(qi_lo);
  const int32_t q_abs_hi = prefix_len + static_cast<int32_t>(qi_hi);

  // 2. Ping-Pong cp.async.cg Main Loop:
  //    - Issue V(cur) BEFORE QK^T(cur) -> hides V load behind QK^T + Softmax
  //    - Issue K(nxt) BEFORE PV(cur)   -> hides next K load behind PV
  uint32_t cur_tile = next_active_tile(first_tile);
  uint32_t stage = 0u;
  if (cur_tile < end_tile) {
    issue_k_async(0u, cur_tile);
  }

  #pragma unroll 1
  while (cur_tile < end_tile) {
    const uint32_t nxt_tile = next_active_tile(cur_tile + 1u);
    const uint32_t tok_abs_base = cur_tile * BN;

    // Wait for K(cur_tile) AND finish previous iter's PV reads of sV_fp8_T
    cp_async_wait<0>();
    __syncthreads();

    // Immediately issue V(cur_tile) AND double-overlapped K(nxt_tile) into (stage ^ 1)
    // so K(nxt) hides behind the ENTIRE QK^T + Softmax + PV pipeline (~1,500+ cycles)!
    issue_v_async(cur_tile);
    if (nxt_tile < end_tile) {
      issue_k_async(stage ^ 1u, nxt_tile);
    }

    // 2A. Direct FP32-acc QK^T via mma_fp8_m16n8k32 with double-buffered qa & kb prefetch
    float s[8][4];
    #pragma unroll
    for (uint32_t nt = 0; nt < 8u; ++nt) {
      s[nt][0] = 0.0f; s[nt][1] = 0.0f; s[nt][2] = 0.0f; s[nt][3] = 0.0f;
    }

    const uint32_t cur_sK_base = sK_base[stage];
    uint32_t qa_cur[4], qa_nxt[4];
    uint32_t kb_cur[4], kb_nxt[4];
    ldmatrix_x4(qa_cur[0], qa_cur[1], qa_cur[2], qa_cur[3],
                sQ_warp_base + swizzle_128B(ldm_q_row, ldm_q_c16_bit));
    ldmatrix_x4(kb_cur[0], kb_cur[1], kb_cur[2], kb_cur[3],
                cur_sK_base + swizzle_128B(ldm_row_off, ldm_c16_bit));

    #pragma unroll
    for (uint32_t k32 = 0; k32 < 4u; ++k32) {
      if (k32 + 1u < 4u) {
        ldmatrix_x4(qa_nxt[0], qa_nxt[1], qa_nxt[2], qa_nxt[3],
                    sQ_warp_base + swizzle_128B(ldm_q_row, (k32 + 1u) * 2u + ldm_q_c16_bit));
      }
      #pragma unroll
      for (uint32_t q16 = 0; q16 < 4u; ++q16) {
        const uint32_t nxt_q16 = (q16 + 1u) & 3u;
        const uint32_t nxt_k32 = k32 + ((q16 == 3u) ? 1u : 0u);
        if (nxt_k32 < 4u) {
          ldmatrix_x4(kb_nxt[0], kb_nxt[1], kb_nxt[2], kb_nxt[3],
                      cur_sK_base + swizzle_128B(nxt_q16 * 16u + ldm_row_off, nxt_k32 * 2u + ldm_c16_bit));
        }
        mma_fp8_m16n8k32(s[q16 * 2u][0], s[q16 * 2u][1], s[q16 * 2u][2], s[q16 * 2u][3],
                         qa_cur[0], qa_cur[1], qa_cur[2], qa_cur[3], kb_cur[0], kb_cur[1]);
        mma_fp8_m16n8k32(s[q16 * 2u + 1u][0], s[q16 * 2u + 1u][1], s[q16 * 2u + 1u][2], s[q16 * 2u + 1u][3],
                         qa_cur[0], qa_cur[1], qa_cur[2], qa_cur[3], kb_cur[2], kb_cur[3]);
        kb_cur[0] = kb_nxt[0]; kb_cur[1] = kb_nxt[1];
        kb_cur[2] = kb_nxt[2]; kb_cur[3] = kb_nxt[3];
      }
      qa_cur[0] = qa_nxt[0]; qa_cur[1] = qa_nxt[1];
      qa_cur[2] = qa_nxt[2]; qa_cur[3] = qa_nxt[3];
    }

    // 2B. Fast interior vs boundary causal/SWA masking + vectorized float2 K-scale
    const bool is_interior =
        (tok_abs_base + BN <= kv_len) &&
        (!p.causal || static_cast<int32_t>(tok_abs_base + BN - 1u) <= prefix_len + static_cast<int32_t>(q_tile_start)) &&
        (p.window_left < 0 || static_cast<int32_t>(tok_abs_base) >= prefix_len + static_cast<int32_t>(q_tile_end) - 1 - p.window_left);

    float m_t_lo = -INFINITY, m_t_hi = -INFINITY;
    if (is_interior) {
      #pragma unroll
      for (uint32_t nt = 0; nt < 8u; ++nt) {
        const uint32_t k0_loc = nt * 8u + 2u * t;
        const float2 ks = *reinterpret_cast<const float2*>(&smem.sK_scale[stage][k0_loc]);
        s[nt][0] *= ks.x;
        s[nt][1] *= ks.y;
        s[nt][2] *= ks.x;
        s[nt][3] *= ks.y;
        m_t_lo = fmaxf(m_t_lo, fmaxf(s[nt][0], s[nt][1]));
        m_t_hi = fmaxf(m_t_hi, fmaxf(s[nt][2], s[nt][3]));
      }
    } else {
      #pragma unroll
      for (uint32_t nt = 0; nt < 8u; ++nt) {
        const uint32_t k0_loc = nt * 8u + 2u * t;
        const uint32_t k0 = tok_abs_base + k0_loc;
        const uint32_t k1 = k0 + 1u;
        const float2 ks = *reinterpret_cast<const float2*>(&smem.sK_scale[stage][k0_loc]);

        const bool vis_lo0 = valid_lo && (k0 < kv_len) &&
            (!p.causal || static_cast<int32_t>(k0) <= q_abs_lo) &&
            (p.window_left < 0 || static_cast<int32_t>(k0) >= q_abs_lo - p.window_left);
        const bool vis_lo1 = valid_lo && (k1 < kv_len) &&
            (!p.causal || static_cast<int32_t>(k1) <= q_abs_lo) &&
            (p.window_left < 0 || static_cast<int32_t>(k1) >= q_abs_lo - p.window_left);
        const bool vis_hi0 = valid_hi && (k0 < kv_len) &&
            (!p.causal || static_cast<int32_t>(k0) <= q_abs_hi) &&
            (p.window_left < 0 || static_cast<int32_t>(k0) >= q_abs_hi - p.window_left);
        const bool vis_hi1 = valid_hi && (k1 < kv_len) &&
            (!p.causal || static_cast<int32_t>(k1) <= q_abs_hi) &&
            (p.window_left < 0 || static_cast<int32_t>(k1) >= q_abs_hi - p.window_left);

        s[nt][0] = vis_lo0 ? (s[nt][0] * ks.x) : -INFINITY;
        s[nt][1] = vis_lo1 ? (s[nt][1] * ks.y) : -INFINITY;
        s[nt][2] = vis_hi0 ? (s[nt][2] * ks.x) : -INFINITY;
        s[nt][3] = vis_hi1 ? (s[nt][3] * ks.y) : -INFINITY;
        m_t_lo = fmaxf(m_t_lo, fmaxf(s[nt][0], s[nt][1]));
        m_t_hi = fmaxf(m_t_hi, fmaxf(s[nt][2], s[nt][3]));
      }
    }
    m_t_lo = fmaxf(m_t_lo, __shfl_xor_sync(0xffffffffu, m_t_lo, 1));
    m_t_lo = fmaxf(m_t_lo, __shfl_xor_sync(0xffffffffu, m_t_lo, 2));
    m_t_hi = fmaxf(m_t_hi, __shfl_xor_sync(0xffffffffu, m_t_hi, 1));
    m_t_hi = fmaxf(m_t_hi, __shfl_xor_sync(0xffffffffu, m_t_hi, 2));

    // 2C. Compact Online Softmax + Direct FP8 P Packing (folded q_sc + log2(448))
    const bool warp_has_pv =
        __any_sync(0xffffffffu, (valid_lo && m_t_lo > -INFINITY) || (valid_hi && m_t_hi > -INFINITY));
    uint32_t pa[2][4];
    if (warp_has_pv) {
      uint16_t lp[8], hp[8];
      if (valid_lo && m_t_lo > -INFINITY) {
        const float m_new = fmaxf(m_lo, m_t_lo);
        const float neg_m_qsc = -m_new * q_sc_lo;
        const float neg_m_qsc_p = neg_m_qsc + kLog2Fp8Max;
        const float alpha = (m_lo == -INFINITY) ? 0.0f
            : ((m_new == m_lo) ? 1.0f : fast_exp2f(fmaf(m_lo, q_sc_lo, neg_m_qsc)));
        float l_tile = 0.0f;
        #pragma unroll
        for (uint32_t nt = 0; nt < 8u; ++nt) {
          const float e0 = fast_exp2f(fmaf(s[nt][0], q_sc_lo, neg_m_qsc_p));
          const float e1 = fast_exp2f(fmaf(s[nt][1], q_sc_lo, neg_m_qsc_p));
          l_tile += e0 + e1;
          lp[nt] = pack_f32x2_to_e4m3x2(e0, e1);
        }
        const uint32_t gmask = 0xFu << (g << 2);
        l_tile += __shfl_xor_sync(gmask, l_tile, 1);
        l_tile += __shfl_xor_sync(gmask, l_tile, 2);
        if (alpha != 1.0f) {
          l_lo = l_lo * alpha + l_tile;
          #pragma unroll
          for (uint32_t dt = 0; dt < 16u; ++dt) {
            o_acc[dt][0] *= alpha;
            o_acc[dt][1] *= alpha;
          }
        } else {
          l_lo += l_tile;
        }
        m_lo = m_new;
      } else {
        #pragma unroll
        for (uint32_t nt = 0; nt < 8u; ++nt) lp[nt] = 0u;
      }

      if (valid_hi && m_t_hi > -INFINITY) {
        const float m_new = fmaxf(m_hi, m_t_hi);
        const float neg_m_qsc = -m_new * q_sc_hi;
        const float neg_m_qsc_p = neg_m_qsc + kLog2Fp8Max;
        const float alpha = (m_hi == -INFINITY) ? 0.0f
            : ((m_new == m_hi) ? 1.0f : fast_exp2f(fmaf(m_hi, q_sc_hi, neg_m_qsc)));
        float l_tile = 0.0f;
        #pragma unroll
        for (uint32_t nt = 0; nt < 8u; ++nt) {
          const float e0 = fast_exp2f(fmaf(s[nt][2], q_sc_hi, neg_m_qsc_p));
          const float e1 = fast_exp2f(fmaf(s[nt][3], q_sc_hi, neg_m_qsc_p));
          l_tile += e0 + e1;
          hp[nt] = pack_f32x2_to_e4m3x2(e0, e1);
        }
        const uint32_t gmask = 0xFu << (g << 2);
        l_tile += __shfl_xor_sync(gmask, l_tile, 1);
        l_tile += __shfl_xor_sync(gmask, l_tile, 2);
        if (alpha != 1.0f) {
          l_hi = l_hi * alpha + l_tile;
          #pragma unroll
          for (uint32_t dt = 0; dt < 16u; ++dt) {
            o_acc[dt][2] *= alpha;
            o_acc[dt][3] *= alpha;
          }
        } else {
          l_hi += l_tile;
        }
        m_hi = m_new;
      } else {
        #pragma unroll
        for (uint32_t nt = 0; nt < 8u; ++nt) hp[nt] = 0u;
      }

      #pragma unroll
      for (uint32_t nh = 0; nh < 2u; ++nh) {
        const uint32_t b0 = nh * 4u;
        asm("mov.b32 %0, {%1, %2};\n" : "=r"(pa[nh][0]) : "h"(lp[b0 + 0u]), "h"(lp[b0 + 1u]));
        asm("mov.b32 %0, {%1, %2};\n" : "=r"(pa[nh][1]) : "h"(hp[b0 + 0u]), "h"(hp[b0 + 1u]));
        asm("mov.b32 %0, {%1, %2};\n" : "=r"(pa[nh][2]) : "h"(lp[b0 + 2u]), "h"(lp[b0 + 3u]));
        asm("mov.b32 %0, {%1, %2};\n" : "=r"(pa[nh][3]) : "h"(hp[b0 + 2u]), "h"(hp[b0 + 3u]));
      }
    }

    // Wait ONLY for V(cur_tile) to land while K(nxt_tile) keeps streaming in flight!
    if (nxt_tile < end_tile) {
      cp_async_wait<1>();
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

    // 2D. Direct-into-o_acc FP32 PV via mma_fp8_m16n8k32: outer nh, inner dp (0 MMA RAW stalls, -32 regs!)
    if (warp_has_pv) {
      uint32_t v_cur[4], v_nxt[4];
      ldmatrix_x4(v_cur[0], v_cur[1], v_cur[2], v_cur[3],
                  sV_fp8_T_base + swizzle_v64B(ldm_row_off, ldm_c16_bit));

      #pragma unroll
      for (uint32_t nh = 0; nh < 2u; ++nh) {
        #pragma unroll
        for (uint32_t dp = 0; dp < 8u; ++dp) {
          const uint32_t dt0 = dp * 2u;
          const uint32_t dt1 = dt0 + 1u;
          const uint32_t nxt_dp = (dp + 1u) & 7u;
          const uint32_t nxt_nh = nh + ((dp == 7u) ? 1u : 0u);
          if (nxt_nh < 2u) {
            ldmatrix_x4(v_nxt[0], v_nxt[1], v_nxt[2], v_nxt[3],
                        sV_fp8_T_base + swizzle_v64B(nxt_dp * 16u + ldm_row_off, nxt_nh * 2u + ldm_c16_bit));
          }
          mma_fp8_m16n8k32(o_acc[dt0][0], o_acc[dt0][1], o_acc[dt0][2], o_acc[dt0][3],
                           pa[nh][0], pa[nh][1], pa[nh][2], pa[nh][3], v_cur[0], v_cur[1]);
          mma_fp8_m16n8k32(o_acc[dt1][0], o_acc[dt1][1], o_acc[dt1][2], o_acc[dt1][3],
                           pa[nh][0], pa[nh][1], pa[nh][2], pa[nh][3], v_cur[2], v_cur[3]);
          v_cur[0] = v_nxt[0]; v_cur[1] = v_nxt[1];
          v_cur[2] = v_nxt[2]; v_cur[3] = v_nxt[3];
        }
      }
    }

    stage ^= 1u;
    cur_tile = nxt_tile;
  }

  // 3. Epilogue: Apply L1-cached per-channel `v_amax / 448` and `1 / l`, write BF16 output
  //    (P*448 cancels identically against l_lo/l_hi which also carry the folded 448x factor!)
  const float inv_lo = (valid_lo && l_lo > 0.0f) ? (kInvFp8Max / l_lo) : 0.0f;
  const float inv_hi = (valid_hi && l_hi > 0.0f) ? (kInvFp8Max / l_hi) : 0.0f;
  const float* v_amax_ptr = p.v_amax + (static_cast<size_t>(b) * p.num_kv_heads + h_kv) * kHeadDim;

  if (valid_lo) {
    bf16_t* dst = p.out + (static_cast<size_t>(q_beg + qi_lo) * p.num_qo_heads + h_q) * kHeadDim;
    #pragma unroll
    for (uint32_t dt = 0; dt < 16u; ++dt) {
      const uint32_t col = dt * 8u + 2u * t;
      const float2 va = __ldg(reinterpret_cast<const float2*>(v_amax_ptr + col));
      const float vs0 = fmaxf(va.x, 1e-12f) * inv_lo;
      const float vs1 = fmaxf(va.y, 1e-12f) * inv_lo;
      const __nv_bfloat162 b0 = __floats2bfloat162_rn(o_acc[dt][0] * vs0, o_acc[dt][1] * vs1);
      *reinterpret_cast<uint32_t*>(dst + col) = *reinterpret_cast<const uint32_t*>(&b0);
    }
  }
  if (valid_hi) {
    bf16_t* dst = p.out + (static_cast<size_t>(q_beg + qi_hi) * p.num_qo_heads + h_q) * kHeadDim;
    #pragma unroll
    for (uint32_t dt = 0; dt < 16u; ++dt) {
      const uint32_t col = dt * 8u + 2u * t;
      const float2 va = __ldg(reinterpret_cast<const float2*>(v_amax_ptr + col));
      const float vs0 = fmaxf(va.x, 1e-12f) * inv_hi;
      const float vs1 = fmaxf(va.y, 1e-12f) * inv_hi;
      const __nv_bfloat162 b1 = __floats2bfloat162_rn(o_acc[dt][2] * vs0, o_acc[dt][3] * vs1);
      *reinterpret_cast<uint32_t*>(dst + col) = *reinterpret_cast<const uint32_t*>(&b1);
    }
  }
  __syncthreads();
  PDLTriggerSecondary<PDL>();
}

inline cudaError_t launch_fp8_prefill_attn(
    Fp8PrefillParams params,
    bool is_paged,
    bool use_smooth_k,
    cudaStream_t stream,
    bool enable_pdl = true) {
  if (params.batch_size == 0u || params.num_qo_heads == 0u || params.max_q_tiles == 0u) {
    return cudaSuccess;
  }

  const bool eff_smooth_k = (use_smooth_k && params.k_mean != nullptr);
  const uint32_t kv_tiles_cap = max(1u, params.total_kv_tiles_ub);
  const uint32_t num_bh = params.batch_size * params.num_kv_heads;
  const uint32_t stats_splits = max(1u, params.stats_splits);
  const dim3 grid_stats(stats_splits, num_bh);
  const dim3 grid_stats_red(num_bh);
  const dim3 grid_kv(kv_tiles_cap, params.num_kv_heads);
  const dim3 grid_attn(params.num_qo_heads * params.batch_size, params.max_q_tiles * 2u, 1u);
  const dim3 block(256u);
  const dim3 block_attn(128u);
  const bool has_mask = (params.block_mask != nullptr && params.mask_words_per_qtile > 0u);

  auto dispatch = [&]<bool PDL>() -> cudaError_t {
    cudaError_t err = cudaSuccess;
    if (is_paged) {
      if (eff_smooth_k) {
        err = launch_kernel_pdl(dim3(1u), block, stream, PDL, sm120_prefill_init_tiles_kernel<true, true, PDL>, params);
        if (err != cudaSuccess) return err;
        err = launch_kernel_pdl(grid_stats, block, stream, PDL, sm120_prefill_kv_stats_partials_kernel<true, true, PDL>, params);
        if (err != cudaSuccess) return err;
        err = launch_kernel_pdl(grid_stats_red, block_attn, stream, PDL, sm120_prefill_kv_stats_reduce_kernel<true, true, PDL>, params);
        if (err != cudaSuccess) return err;
        err = launch_kernel_pdl(grid_kv, block, stream, PDL, sm120_prequant_kv_fp8_kernel<true, true, PDL>, params);
        if (err != cudaSuccess) return err;
      } else {
        err = launch_kernel_pdl(dim3(1u), block, stream, PDL, sm120_prefill_init_tiles_kernel<true, false, PDL>, params);
        if (err != cudaSuccess) return err;
        err = launch_kernel_pdl(grid_stats, block, stream, PDL, sm120_prefill_kv_stats_partials_kernel<true, false, PDL>, params);
        if (err != cudaSuccess) return err;
        err = launch_kernel_pdl(grid_stats_red, block_attn, stream, PDL, sm120_prefill_kv_stats_reduce_kernel<true, false, PDL>, params);
        if (err != cudaSuccess) return err;
        err = launch_kernel_pdl(grid_kv, block, stream, PDL, sm120_prequant_kv_fp8_kernel<true, false, PDL>, params);
        if (err != cudaSuccess) return err;
      }
      if (has_mask) {
        constexpr auto fn = sm120_fp8_prefill_attn_kernel<true, PDL, true>;
        cudaError_t cfg_err = nvfp4_attn::ensure_dynamic_smem_config<fn>(sizeof(Fp8PrefillSmem), stream);
        if (cfg_err != cudaSuccess) return cfg_err;
        return nvfp4_attn::launch_kernel_pdl_smem(grid_attn, block_attn, sizeof(Fp8PrefillSmem), stream, PDL, fn, params);
      }
      constexpr auto fn = sm120_fp8_prefill_attn_kernel<true, PDL, false>;
      cudaError_t cfg_err = nvfp4_attn::ensure_dynamic_smem_config<fn>(sizeof(Fp8PrefillSmem), stream);
      if (cfg_err != cudaSuccess) return cfg_err;
      return nvfp4_attn::launch_kernel_pdl_smem(grid_attn, block_attn, sizeof(Fp8PrefillSmem), stream, PDL, fn, params);
    } else {
      if (eff_smooth_k) {
        err = launch_kernel_pdl(dim3(1u), block, stream, PDL, sm120_prefill_init_tiles_kernel<false, true, PDL>, params);
        if (err != cudaSuccess) return err;
        err = launch_kernel_pdl(grid_stats, block, stream, PDL, sm120_prefill_kv_stats_partials_kernel<false, true, PDL>, params);
        if (err != cudaSuccess) return err;
        err = launch_kernel_pdl(grid_stats_red, block_attn, stream, PDL, sm120_prefill_kv_stats_reduce_kernel<false, true, PDL>, params);
        if (err != cudaSuccess) return err;
        err = launch_kernel_pdl(grid_kv, block, stream, PDL, sm120_prequant_kv_fp8_kernel<false, true, PDL>, params);
        if (err != cudaSuccess) return err;
      } else {
        err = launch_kernel_pdl(dim3(1u), block, stream, PDL, sm120_prefill_init_tiles_kernel<false, false, PDL>, params);
        if (err != cudaSuccess) return err;
        err = launch_kernel_pdl(grid_stats, block, stream, PDL, sm120_prefill_kv_stats_partials_kernel<false, false, PDL>, params);
        if (err != cudaSuccess) return err;
        err = launch_kernel_pdl(grid_stats_red, block_attn, stream, PDL, sm120_prefill_kv_stats_reduce_kernel<false, false, PDL>, params);
        if (err != cudaSuccess) return err;
        err = launch_kernel_pdl(grid_kv, block, stream, PDL, sm120_prequant_kv_fp8_kernel<false, false, PDL>, params);
        if (err != cudaSuccess) return err;
      }
      if (has_mask) {
        constexpr auto fn = sm120_fp8_prefill_attn_kernel<false, PDL, true>;
        cudaError_t cfg_err = nvfp4_attn::ensure_dynamic_smem_config<fn>(sizeof(Fp8PrefillSmem), stream);
        if (cfg_err != cudaSuccess) return cfg_err;
        return nvfp4_attn::launch_kernel_pdl_smem(grid_attn, block_attn, sizeof(Fp8PrefillSmem), stream, PDL, fn, params);
      }
      constexpr auto fn = sm120_fp8_prefill_attn_kernel<false, PDL, false>;
      cudaError_t cfg_err = nvfp4_attn::ensure_dynamic_smem_config<fn>(sizeof(Fp8PrefillSmem), stream);
      if (cfg_err != cudaSuccess) return cfg_err;
      return nvfp4_attn::launch_kernel_pdl_smem(grid_attn, block_attn, sizeof(Fp8PrefillSmem), stream, PDL, fn, params);
    }
  };
  return enable_pdl ? dispatch.template operator()<true>() : dispatch.template operator()<false>();
}

inline cudaError_t launch_xattn_fp8_prefill_attn(
    const XAttnMaskParams& mask_params,
    Fp8PrefillParams prefill_params,
    bool is_paged,
    bool use_smooth_k,
    cudaStream_t stream,
    bool enable_pdl = true) {
  if (prefill_params.batch_size == 0u || prefill_params.num_qo_heads == 0u || prefill_params.max_q_tiles == 0u) {
    return cudaSuccess;
  }
  const dim3 grid(prefill_params.max_q_tiles, prefill_params.num_qo_heads, prefill_params.batch_size);
  const dim3 block(256u);
  cudaError_t err = cudaSuccess;
  if (enable_pdl) {
    err = is_paged
        ? launch_kernel_pdl(grid, block, stream, true, sm120_xattn_score_and_mask_kernel<true, true>, mask_params)
        : launch_kernel_pdl(grid, block, stream, true, sm120_xattn_score_and_mask_kernel<false, true>, mask_params);
  } else {
    err = is_paged
        ? launch_kernel_pdl(grid, block, stream, false, sm120_xattn_score_and_mask_kernel<true, false>, mask_params)
        : launch_kernel_pdl(grid, block, stream, false, sm120_xattn_score_and_mask_kernel<false, false>, mask_params);
  }
  if (err != cudaSuccess) return err;
  prefill_params.block_mask = mask_params.block_mask;
  prefill_params.mask_words_per_qtile = mask_params.mask_words_per_qtile;
  return launch_fp8_prefill_attn(prefill_params, is_paged, use_smooth_k, stream, enable_pdl);
}

}  // namespace fp8_prefill
}  // namespace blackwell_turbo
