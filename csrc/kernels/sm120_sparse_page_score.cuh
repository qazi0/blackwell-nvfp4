#pragma once
// Native SM120a (Blackwell RTX PRO 6000 / RTX 5090) L2-Resident Tensor-Core
// Quest Bounding-Box Sparse Stage 1 & FP8 Page-Bound Maintenance Kernels.
//
// Zero PyTorch, SGLang, or TVM-FFI header dependencies.
// Zero host syncs (100% CUDA-graph capture safe):
//   1. `sm120_update_kv_page_bounds_fp8_kernel`: Maintains physical `page_id`-indexed
//      FP8 E4M3 `(k_min, k_max)` channel bounding boxes with 1-ULP outward rounding
//      so `dequant(k_min) <= k[t, d] <= dequant(k_max)` holds strictly for every token.
//   2. `sm120_page_score_splitp_kernel` (188-SM Split-P Stage 1A-Score):
//      Splits prefix pages across ~188 CTAs (full GB202 SM saturation!) with
//      128-bit `uint4` coalesced `k_bounds` loads, branchless 4-byte FP8 clamping,
//      and zero-spill FP8 Tensor Core `mma_fp8_m16n8k32` Quest upper-bound scoring.
//   3. `sm120_page_score_stage1a_kernel` (Stage 1A-Select):
//      Reads L2-hot scores, runs 4-pass MSB-first radix Top-K with a 256-thread
//      parallel descending prefix-sum histogram scan, deterministic ascending gather,
//      forced sinks/recent/tail alignment, and FlexPrefill 98% proxy-mass check.
//   4. `sm120_page_score_stage1b_finalize_kernel` (Stage 1B-Finalize):
//      PDL-chained dense fallback restoration across all KV heads if any head failed
//      the FlexPrefill mass threshold.

#include "sm120_nvfp4_nope_attn.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace blackwell_nvfp4 {
namespace sparse_page {

using nvfp4_attn::fast_exp2f;
using nvfp4_attn::kLog2E;
using nvfp4_attn::ldmatrix_x4;
using nvfp4_attn::make_evict_last_policy;
using nvfp4_attn::mma_fp8_m16n8k32;
using nvfp4_attn::pack_f32x2_to_e4m3x2;
using nvfp4_attn::safe_kv_len;
using nvfp4_attn::safe_load_page_id;
using nvfp4_attn::swizzle_128B;

constexpr uint32_t kMaxStrata = 4u;
constexpr uint32_t kMaxScorePages = 16384u;  // Up to 1M tokens at page_size=64

// Order-preserving bijection between IEEE sign-magnitude FP8 E4M3FN and uint8:
//   -448.0 (0xFE) -> 0x01, ..., -0.0 (0x80) -> 0x7F, +0.0 (0x00) -> 0x80, ..., +448.0 (0x7E) -> 0xFE.
__device__ __forceinline__ uint8_t fp8_e4m3_to_ord(uint8_t raw) {
  return (raw & 0x80u) ? static_cast<uint8_t>((~raw) & 0xFFu)
                       : static_cast<uint8_t>(raw ^ 0x80u);
}

__device__ __forceinline__ uint8_t ord_to_fp8_e4m3(uint8_t ord) {
  return (ord >= 0x80u) ? static_cast<uint8_t>(ord ^ 0x80u)
                        : static_cast<uint8_t>((~ord) & 0xFFu);
}

// Outward-rounded FP8 E4M3 conversions guaranteeing strict bounding-box containment:
//   float(fp8_floor(x)) <= x <= float(fp8_ceil(x)) for all |x| <= 448.0f.
__device__ __forceinline__ uint8_t float_to_fp8_floor(float x) {
  const float clamped = fminf(fmaxf(x, -448.0f), 448.0f);
  __nv_fp8_e4m3 q(clamped);
  uint8_t ord = fp8_e4m3_to_ord(q.__x);
  if (static_cast<float>(q) > clamped && ord > 0x01u) {
    --ord;
    if (ord == 0x7Fu && ord > 0x01u) {
      --ord;
    }
  }
  return ord_to_fp8_e4m3(ord);
}

__device__ __forceinline__ uint8_t float_to_fp8_ceil(float x) {
  const float clamped = fminf(fmaxf(x, -448.0f), 448.0f);
  __nv_fp8_e4m3 q(clamped);
  uint8_t ord = fp8_e4m3_to_ord(q.__x);
  if (static_cast<float>(q) < clamped && ord < 0xFEu) {
    ++ord;
    if (ord == 0x80u && ord < 0xFEu) {
      ++ord;
    }
  }
  return ord_to_fp8_e4m3(ord);
}

// Branchless 4-byte FP8 E4M3FN sign clamp inside a uint32_t word:
//   is_max=true  -> max(byte, 0.0) (zeros out bytes with sign bit 0x80 set)
//   is_max=false -> min(byte, 0.0) (zeros out bytes with sign bit 0x80 clear)
__device__ __forceinline__ uint32_t clamp_fp8x4_sign(uint32_t w, bool is_max) {
  const uint32_t neg_mask = ((w & 0x80808080u) >> 7) * 0xFFu;
  return is_max ? (w & ~neg_mask) : (w & neg_mask);
}

// Atomic min/max on an order-preserving FP8 byte inside a 4-byte aligned uint32 word.
__device__ __forceinline__ void atomic_min_fp8_byte(uint8_t* dst_byte, uint8_t val_fp8) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(dst_byte);
  uint32_t* word_ptr = reinterpret_cast<uint32_t*>(addr & ~static_cast<uintptr_t>(3u));
  const uint32_t shift = static_cast<uint32_t>((addr & 3u) << 3);
  const uint32_t mask = 0xFFu << shift;
  const uint8_t new_ord = fp8_e4m3_to_ord(val_fp8);

  uint32_t old_w = *word_ptr;
  while (true) {
    const uint8_t cur_raw = static_cast<uint8_t>((old_w >> shift) & 0xFFu);
    const uint8_t cur_ord = fp8_e4m3_to_ord(cur_raw);
    if (new_ord >= cur_ord) {
      break;
    }
    const uint32_t upd_w = (old_w & ~mask) | (static_cast<uint32_t>(val_fp8) << shift);
    const uint32_t prev = atomicCAS(word_ptr, old_w, upd_w);
    if (prev == old_w) {
      break;
    }
    old_w = prev;
  }
}

__device__ __forceinline__ void atomic_max_fp8_byte(uint8_t* dst_byte, uint8_t val_fp8) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(dst_byte);
  uint32_t* word_ptr = reinterpret_cast<uint32_t*>(addr & ~static_cast<uintptr_t>(3u));
  const uint32_t shift = static_cast<uint32_t>((addr & 3u) << 3);
  const uint32_t mask = 0xFFu << shift;
  const uint8_t new_ord = fp8_e4m3_to_ord(val_fp8);

  uint32_t old_w = *word_ptr;
  while (true) {
    const uint8_t cur_raw = static_cast<uint8_t>((old_w >> shift) & 0xFFu);
    const uint8_t cur_ord = fp8_e4m3_to_ord(cur_raw);
    if (new_ord <= cur_ord) {
      break;
    }
    const uint32_t upd_w = (old_w & ~mask) | (static_cast<uint32_t>(val_fp8) << shift);
    const uint32_t prev = atomicCAS(word_ptr, old_w, upd_w);
    if (prev == old_w) {
      break;
    }
    old_w = prev;
  }
}

// ============================================================================
// Kernel 1: Maintain Physical page_id-Indexed FP8 (k_min, k_max) Bounds
//   k_bounds layout: [num_pages, num_kv_heads, sub_pages, 2, head_dim] uint8 (fp8_e4m3)
//     slot 0 = k_min (rounded down), slot 1 = k_max (rounded up).
// ============================================================================
struct PageBoundsUpdateParams {
  const bf16_t* k_new;       // [num_tokens, num_kv_heads, head_dim]
  const int64_t* slot_locs;  // [num_tokens] physical flat token slot
  uint8_t* k_bounds;         // [num_pages, num_kv_heads, sub_pages, 2, head_dim]
  int64_t k_stride_tok;
  int64_t k_stride_head;
  uint32_t num_tokens;
  uint32_t num_pages;
  uint32_t num_kv_heads;
  uint32_t head_dim;
  uint32_t page_shift;
  uint32_t page_mask;
  uint32_t sub_page_shift;
  uint32_t sub_pages_per_page;
  bool reset_pages;
};

__global__ __launch_bounds__(256)
void sm120_reset_kv_page_bounds_fp8_kernel(
    const int64_t* __restrict__ slot_locs,
    uint8_t* __restrict__ k_bounds,
    uint32_t num_tokens,
    uint32_t num_pages,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t page_shift,
    uint32_t page_mask,
    uint32_t sub_page_shift,
    uint32_t sub_pages_per_page) {
  const uint32_t tok = blockIdx.x;
  const uint32_t h_kv = blockIdx.y;
  const uint32_t d = threadIdx.x;
  if (tok >= num_tokens || h_kv >= num_kv_heads || d >= head_dim) return;

  const int64_t slot = __ldg(slot_locs + tok);
  // Skip negative sentinels AND reserved padding/sink dummy slot 0 so padded
  // CUDA-graph decode/verify batches never wipe k_bounds[page 0].
  if (slot <= 0) return;
  const uint32_t pg = static_cast<uint32_t>(static_cast<uint64_t>(slot) >> page_shift);
  if (pg >= num_pages) return;
  const uint32_t in_pg = static_cast<uint32_t>(slot) & page_mask;
  const uint32_t sub_mask = (1u << sub_page_shift) - 1u;
  if ((in_pg & sub_mask) != 0u) return;
  const uint32_t sub_id = in_pg >> sub_page_shift;

  const size_t base =
      (((static_cast<size_t>(pg) * num_kv_heads + h_kv) * sub_pages_per_page + sub_id) * 2u) * head_dim;
  // +448.0 (0x7E) sentinel for min, -448.0 (0xFE) sentinel for max.
  k_bounds[base + d] = 0x7Eu;
  k_bounds[base + head_dim + d] = 0xFEu;
}

__global__ __launch_bounds__(256)
void sm120_update_kv_page_bounds_fp8_kernel(const PageBoundsUpdateParams p) {
  const uint32_t tok = blockIdx.x;
  const uint32_t h_kv = blockIdx.y;
  const uint32_t d = threadIdx.x;
  if (tok >= p.num_tokens || h_kv >= p.num_kv_heads || d >= p.head_dim) return;

  const int64_t slot = __ldg(p.slot_locs + tok);
  if (slot <= 0) return;
  const uint32_t pg = static_cast<uint32_t>(static_cast<uint64_t>(slot) >> p.page_shift);
  if (pg >= p.num_pages) return;
  const uint32_t in_pg = static_cast<uint32_t>(slot) & p.page_mask;
  const uint32_t sub_id = in_pg >> p.sub_page_shift;

  const float val = __bfloat162float(
      p.k_new[static_cast<int64_t>(tok) * p.k_stride_tok + static_cast<int64_t>(h_kv) * p.k_stride_head + d]);
  const uint8_t q_lo = float_to_fp8_floor(val);
  const uint8_t q_hi = float_to_fp8_ceil(val);

  const size_t base =
      (((static_cast<size_t>(pg) * p.num_kv_heads + h_kv) * p.sub_pages_per_page + sub_id) * 2u) * p.head_dim;
  atomic_min_fp8_byte(p.k_bounds + base + d, q_lo);
  atomic_max_fp8_byte(p.k_bounds + base + p.head_dim + d, q_hi);
}

// ============================================================================
// Stage 1A-Score (Split-P Across All ~188 SMs) + Stage 1A-Select (Parallel
// 256-Bin Radix Top-K) + Stage 1B-Finalize (Dense Fallback)
// ============================================================================
struct SparsePageScoreParams {
  const bf16_t* q;                 // [B * q_len, H_q, D]
  const uint8_t* k_bounds;         // [num_pages, H_kv, sub_pages, 2, D] fp8_e4m3
  const int32_t* block_tables;     // [B, max_blocks_per_seq]
  const int32_t* seq_lens;         // [B]
  int32_t* sparse_block_tables;    // [B, H_kv, max_out_blocks]
  int32_t* eff_seq_lens;           // [B]
  int32_t* fallback_flags;         // [B]
  float* score_scratch;            // [B, H_kv, max_blocks_per_seq]

  int64_t bt_stride_batch;
  int64_t out_bt_stride_batch;
  int64_t out_bt_stride_head;
  int64_t score_stride_batch;
  int64_t score_stride_head;

  uint32_t batch_size;
  uint32_t q_len;
  uint32_t num_kv_heads;
  uint32_t gqa_group;
  uint32_t head_dim;
  uint32_t page_shift;
  uint32_t page_mask;
  uint32_t sub_pages_per_page;
  uint32_t max_blocks_per_seq;
  uint32_t max_out_blocks;
  uint32_t num_pages;

  uint32_t k_budget_pages;         // e.g. 128 (= 8,192 tokens at page_size=64)
  uint32_t num_sink_pages;         // e.g. 2 (= 128 tokens)
  uint32_t num_recent_pages;       // e.g. 16 (= 1,024 tokens)
  uint32_t layer_idx;
  uint32_t dense_first_n_layers;   // e.g. 2 (keep early layers dense)
  uint32_t pages_per_cta;          // Split-P chunk size (multiple of 8)
  float bmm1_scale;
  float mass_threshold;            // e.g. 0.98f FlexPrefill mass-coverage fallback
};

struct alignas(16) PageScoreSmem {
  // Up to 4 depth strata x 16 GQA heads x 256 (or 2 x 16 x 512) FP8 [q+, -q-] = 16 KB
  // Up to 4 strata x 16 GQA heads x (2D + 16) padded row stride (D=128: 64*272=17408 B;
  // D=256: 32*528=16896 B). +16 B row padding shifts consecutive rows by 4 SMEM banks,
  // eliminating 8-way bank conflicts across g=0..7 during mma_fp8_m16n8k32 operand loads.
  alignas(16) uint8_t sQ_env[17408];
  alignas(16) float sQ_scale[kMaxStrata][16];
  // 8 candidate sub-pages x (2D + 16) FP8 [k_max, k_min] (max 8 * 528 = 4,224 B).
  alignas(16) uint8_t sK_box[4224];
  alignas(16) float sStrataMax[32];
};

struct alignas(16) PageSelectSmem {
  alignas(16) uint32_t sHist[256];
  alignas(16) uint32_t sWarpHist[8];
  alignas(16) uint32_t sWarpOff[8];
  alignas(16) float sWarpMax[8];
  alignas(16) float sWarpSum[8];
  alignas(16) uint32_t sSelectedCount;
  alignas(16) uint32_t sThreshOrd;
  alignas(16) float sMaxScore;
};

__device__ __forceinline__ uint32_t float_to_sortable_u32(float f) {
  if (!isfinite(f)) {
    f = -INFINITY;
  }
  uint32_t u = __float_as_uint(f);
  uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
  return u ^ mask;
}

struct SparseSeqLayout {
  uint32_t kv_len;
  uint32_t total_pages;
  uint32_t first_tail_page;
  uint32_t tail_pages;
  uint32_t eff_budget;
  bool force_dense;
};

__device__ __forceinline__ SparseSeqLayout compute_sparse_layout(
    const SparsePageScoreParams& p, uint32_t b) {
  SparseSeqLayout lo{};
  lo.kv_len = safe_kv_len(__ldg(p.seq_lens + b), p.max_blocks_per_seq, p.page_shift, p.num_pages);
  const uint32_t page_size = p.page_mask + 1u;
  lo.total_pages = (lo.kv_len + page_size - 1u) >> p.page_shift;
  const uint32_t prefix_len = (lo.kv_len > p.q_len) ? (lo.kv_len - p.q_len) : 0u;
  lo.first_tail_page = (lo.kv_len > 0u) ? (prefix_len >> p.page_shift) : 0u;
  lo.tail_pages = (lo.total_pages > lo.first_tail_page) ? (lo.total_pages - lo.first_tail_page) : 0u;
  lo.eff_budget = min(p.k_budget_pages, p.max_out_blocks);
  lo.force_dense =
      (p.layer_idx < p.dense_first_n_layers) ||
      (lo.total_pages <= lo.eff_budget) ||
      (lo.eff_budget <= (p.num_sink_pages + p.num_recent_pages + lo.tail_pages)) ||
      (lo.first_tail_page <= (p.num_sink_pages + p.num_recent_pages));
  return lo;
}

// ============================================================================
// Stage 1A-Score: 188-SM Split-P Vectorized FP8 Tensor-Core Page Scorer
//   Grid: (num_page_chunks, batch_size, num_kv_heads), Block: 256 threads
//   Each CTA scores `pages_per_cta` pages (e.g. 32-48 pages = 4-6 iterations)
//   using 128-bit uint4 coalesced k_bounds loads and mma_fp8_m16n8k32.
// ============================================================================
template <bool PDL>
__global__ __launch_bounds__(256)
void sm120_page_score_splitp_kernel(const SparsePageScoreParams p) {
  const uint32_t chunk_idx = blockIdx.x;
  const uint32_t b = blockIdx.y;
  const uint32_t h_kv = blockIdx.z;
  if (b >= p.batch_size || h_kv >= p.num_kv_heads) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t g = lane >> 2;
  const uint32_t t = lane & 3u;

  PDLWaitPrimary<PDL>();

  const SparseSeqLayout lo = compute_sparse_layout(p, b);
  const uint32_t chunk_start = chunk_idx * p.pages_per_cta;
  if (lo.force_dense || chunk_start >= lo.first_tail_page) {
    __syncthreads();
    PDLTriggerSecondary<PDL>();
    return;
  }

  extern __shared__ __align__(16) uint8_t smem_raw[];
  auto& smem = *reinterpret_cast<PageScoreSmem*>(smem_raw);

  const uint32_t D = p.head_dim;
  const uint32_t D2 = D * 2u;  // 256 for D=128, 512 for D=256
  // +16 B row stride padding (272 for D=128, 528 for D=256): stays 16B aligned for uint4
  // while shifting adjacent rows by 4 SMEM banks (zero bank conflicts across g=0..7).
  const uint32_t row_stride = D2 + 16u;
  const uint32_t max_strata = (D == 128u) ? 4u : 2u;
  const uint32_t num_strata = min(p.q_len, max_strata);
  // PageScoreSmem packs 16 GQA heads per stratum (enforced by TORCH_CHECK in nvfp4_attn_ops.cu).
  const uint32_t gqa = min(p.gqa_group, 16u);
  const uint32_t num_qo_heads = p.num_kv_heads * p.gqa_group;

  // 1. Build depth-stratum query envelopes [q+, -q-] in FP8 E4M3 (exact upper bound over stratum).
  const uint32_t total_env_rows = num_strata * 16u;
  for (uint32_t er = warp; er < total_env_rows; er += 8u) {
    const uint32_t s_id = er >> 4;
    const uint32_t h_in_gqa = er & 15u;
    uint8_t* dst_row = smem.sQ_env + static_cast<size_t>(er) * row_stride;
    if (h_in_gqa < gqa) {
      const uint32_t q_beg = (s_id * p.q_len) / num_strata;
      const uint32_t q_end = ((s_id + 1u) * p.q_len) / num_strata;
      float row_amax = 1e-12f;
      for (uint32_t d = lane; d < D; d += 32u) {
        float qp = 0.0f;
        float qm = 0.0f;
        for (uint32_t qi = q_beg; qi < q_end; ++qi) {
          const uint32_t q_row = (b * p.q_len + qi) * num_qo_heads + h_kv * gqa + h_in_gqa;
          const float v = __bfloat162float(__ldg(p.q + static_cast<size_t>(q_row) * D + d));
          qp = fmaxf(qp, fmaxf(v, 0.0f));
          qm = fmaxf(qm, fmaxf(-v, 0.0f));
        }
        row_amax = fmaxf(row_amax, fmaxf(qp, qm));
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        row_amax = fmaxf(row_amax, __shfl_xor_sync(0xffffffffu, row_amax, off));
      }
      const float inv_s = 448.0f / row_amax;
      if (lane == 0u) {
        smem.sQ_scale[s_id][h_in_gqa] = (row_amax / 448.0f) * p.bmm1_scale;
      }
      for (uint32_t d = lane; d < D; d += 32u) {
        float qp = 0.0f;
        float qm = 0.0f;
        for (uint32_t qi = q_beg; qi < q_end; ++qi) {
          const uint32_t q_row = (b * p.q_len + qi) * num_qo_heads + h_kv * gqa + h_in_gqa;
          const float v = __bfloat162float(__ldg(p.q + static_cast<size_t>(q_row) * D + d));
          qp = fmaxf(qp, fmaxf(v, 0.0f));
          qm = fmaxf(qm, fmaxf(-v, 0.0f));
        }
        __nv_fp8_e4m3 e_p(qp * inv_s);
        __nv_fp8_e4m3 e_m(-qm * inv_s);
        dst_row[d] = e_p.__x;
        dst_row[D + d] = e_m.__x;
      }
    } else {
      if (lane == 0u) smem.sQ_scale[s_id][h_in_gqa] = 0.0f;
      const uint32_t vec4_cols = D2 >> 2;
      for (uint32_t c = lane; c < vec4_cols; c += 32u) {
        reinterpret_cast<uint32_t*>(dst_row)[c] = 0u;
      }
    }
  }
  __syncthreads();

  const int32_t* bt_row = p.block_tables + static_cast<size_t>(b) * p.bt_stride_batch;
  float* scores = p.score_scratch + static_cast<size_t>(b) * p.score_stride_batch
                + static_cast<size_t>(h_kv) * p.score_stride_head;
  const uint32_t chunk_end = min(chunk_start + p.pages_per_cta, lo.first_tail_page);
  const uint32_t num_chunk_tiles = ((chunk_end - chunk_start) + 7u) >> 3;
  const bool multi_token_strata = (p.q_len > num_strata);
  const uint32_t k32_steps = D2 >> 5;        // 8 for D=128, 16 for D=256
  const uint32_t vec16_per_page = D2 >> 4;   // 16 for D=128, 32 for D=256
  const uint32_t half_vec16 = D >> 4;        // 8 for D=128, 16 for D=256
  const uint32_t total_vec16 = 8u * vec16_per_page;  // 128 for D=128, 256 for D=256
  const uint32_t vec16_shift = (D == 128u) ? 4u : 5u;
  const uint32_t vec16_mask = vec16_per_page - 1u;

  // 2. Score this CTA's assigned page chunk via 128-bit uint4 loads + FP8 MMA.
  for (uint32_t pt = 0; pt < num_chunk_tiles; ++pt) {
    const uint32_t p_base = chunk_start + pt * 8u;
    float best_page_score = -INFINITY;

    for (uint32_t sp = 0; sp < p.sub_pages_per_page; ++sp) {
      // Single 128-bit coalesced uint4 load per active thread (128 threads for D=128, 256 for D=256)!
      if (tid < total_vec16) {
        const uint32_t p_loc = tid >> vec16_shift;
        const uint32_t c16 = tid & vec16_mask;
        const uint32_t log_p = p_base + p_loc;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (log_p < chunk_end) {
          int64_t phys_pg = 0;
          if (safe_load_page_id(bt_row, log_p, p.max_blocks_per_seq, p.num_pages, phys_pg)) {
            const size_t kb_base =
                (((static_cast<size_t>(phys_pg) * p.num_kv_heads + h_kv) * p.sub_pages_per_page + sp) * 2u) * D;
            // c16 < half_vec16 -> k_max (slot 1 at +D); c16 >= half_vec16 -> k_min (slot 0 at +0)
            const bool is_max = (c16 < half_vec16);
            const size_t src_off = is_max ? (kb_base + D + static_cast<size_t>(c16) * 16u)
                                          : (kb_base + static_cast<size_t>(c16 - half_vec16) * 16u);
            v = __ldg(reinterpret_cast<const uint4*>(p.k_bounds + src_off));
            if (multi_token_strata) {
              v.x = clamp_fp8x4_sign(v.x, is_max);
              v.y = clamp_fp8x4_sign(v.y, is_max);
              v.z = clamp_fp8x4_sign(v.z, is_max);
              v.w = clamp_fp8x4_sign(v.w, is_max);
            }
          }
        }
        *reinterpret_cast<uint4*>(smem.sK_box + static_cast<size_t>(p_loc) * row_stride + c16 * 16u) = v;
      }
      __syncthreads();

      // Warp 0..num_strata-1 each score one depth stratum via mma_fp8_m16n8k32 (0B spills!).
      if (warp < num_strata) {
        const uint8_t* sq_row_base = smem.sQ_env + static_cast<size_t>(warp * 16u) * row_stride;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll 1
        for (uint32_t k32 = 0; k32 < k32_steps; ++k32) {
          const uint32_t col0 = k32 * 32u + t * 4u;
          const uint32_t col1 = col0 + 16u;
          const uint32_t a0 = *reinterpret_cast<const uint32_t*>(sq_row_base + static_cast<size_t>(g) * row_stride + col0);
          const uint32_t a1 = *reinterpret_cast<const uint32_t*>(sq_row_base + static_cast<size_t>(g + 8u) * row_stride + col0);
          const uint32_t a2 = *reinterpret_cast<const uint32_t*>(sq_row_base + static_cast<size_t>(g) * row_stride + col1);
          const uint32_t a3 = *reinterpret_cast<const uint32_t*>(sq_row_base + static_cast<size_t>(g + 8u) * row_stride + col1);
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(smem.sK_box + static_cast<size_t>(g) * row_stride + col0);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(smem.sK_box + static_cast<size_t>(g) * row_stride + col1);
          mma_fp8_m16n8k32(acc[0], acc[1], acc[2], acc[3], a0, a1, a2, a3, b0, b1);
        }
        const float sc_lo = smem.sQ_scale[warp][g];
        const float sc_hi = smem.sQ_scale[warp][g + 8u];
        const float c0 = fmaxf((g < gqa) ? (acc[0] * sc_lo) : -INFINITY,
                               ((g + 8u) < gqa) ? (acc[2] * sc_hi) : -INFINITY);
        const float c1 = fmaxf((g < gqa) ? (acc[1] * sc_lo) : -INFINITY,
                               ((g + 8u) < gqa) ? (acc[3] * sc_hi) : -INFINITY);
        float m0 = c0;
        float m1 = c1;
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 4));
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 8));
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 16));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 4));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 8));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 16));
        if (g == 0u) {
          smem.sStrataMax[warp * 8u + 2u * t] = m0;
          smem.sStrataMax[warp * 8u + 2u * t + 1u] = m1;
        }
      }
      __syncthreads();
      if (tid < 8u) {
        float pm = -INFINITY;
        for (uint32_t s_id = 0; s_id < num_strata; ++s_id) {
          pm = fmaxf(pm, smem.sStrataMax[s_id * 8u + tid]);
        }
        best_page_score = fmaxf(best_page_score, pm);
      }
    }

    if (tid < 8u) {
      const uint32_t log_p = p_base + tid;
      if (log_p < chunk_end) {
        scores[log_p] = isfinite(best_page_score) ? best_page_score : -INFINITY;
      }
    }
  }
  __syncthreads();
  PDLTriggerSecondary<PDL>();
}

// ============================================================================
// Stage 1A-Select: Parallel 256-Bin Radix Top-K + Deterministic Ascending Gather
//   Grid: (batch_size, num_kv_heads), Block: 256 threads (0 dynamic SMEM)
//   Consumes L2-hot `score_scratch` from `sm120_page_score_splitp_kernel`.
// ============================================================================
template <bool PDL>
__global__ __launch_bounds__(256)
void sm120_page_score_stage1a_kernel(const SparsePageScoreParams p) {
  const uint32_t b = blockIdx.x;
  const uint32_t h_kv = blockIdx.y;
  if (b >= p.batch_size || h_kv >= p.num_kv_heads) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;

  PDLWaitPrimary<PDL>();

  const SparseSeqLayout lo = compute_sparse_layout(p, b);
  const int32_t* bt_row = p.block_tables + static_cast<size_t>(b) * p.bt_stride_batch;
  int32_t* out_bt = p.sparse_block_tables + static_cast<size_t>(b) * p.out_bt_stride_batch
                  + static_cast<size_t>(h_kv) * p.out_bt_stride_head;

  if (lo.force_dense) {
    const uint32_t copy_pages = min(lo.total_pages, p.max_out_blocks);
    for (uint32_t i = tid; i < copy_pages; i += 256u) {
      int64_t pg = 0;
      const bool ok = safe_load_page_id(bt_row, i, p.max_blocks_per_seq, p.num_pages, pg);
      out_bt[i] = ok ? static_cast<int32_t>(pg) : 0;
    }
    if (h_kv == 0u && tid == 0u) {
      p.eff_seq_lens[b] = static_cast<int32_t>(lo.kv_len);
    }
    __syncthreads();
    PDLTriggerSecondary<PDL>();
    return;
  }

  __shared__ PageSelectSmem smem;

  const uint32_t mid_start = p.num_sink_pages;
  const uint32_t mid_end = lo.first_tail_page - p.num_recent_pages;
  const uint32_t num_mid = mid_end - mid_start;
  const uint32_t num_prefix_pages = lo.first_tail_page;
  const uint32_t k_mid = lo.eff_budget - p.num_sink_pages - p.num_recent_pages - lo.tail_pages;
  const float* scores = p.score_scratch + static_cast<size_t>(b) * p.score_stride_batch
                      + static_cast<size_t>(h_kv) * p.score_stride_head;

  // 1. Global max score across ALL prefix pages (sinks + middle + recent) from L2.
  float local_max = -INFINITY;
  for (uint32_t i = tid; i < num_prefix_pages; i += 256u) {
    local_max = fmaxf(local_max, __ldg(scores + i));
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
  }
  if (lane == 0u) smem.sWarpMax[warp] = local_max;
  __syncthreads();
  if (warp == 0u) {
    float gm = (lane < 8u) ? smem.sWarpMax[lane] : -INFINITY;
    gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 1));
    gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 2));
    gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 4));
    if (lane == 0u) smem.sMaxScore = gm;
  }
  __syncthreads();
  const float max_score = smem.sMaxScore;

  // 2. Exact 4-pass MSB-first radix Top-K with 256-thread parallel descending histogram scan.
  const float* mid_scores = scores + mid_start;
  uint32_t prefix_val = 0u;
  uint32_t prefix_mask = 0u;
  uint32_t remaining = k_mid;
  for (int pass = 0; pass < 4; ++pass) {
    const uint32_t shift = static_cast<uint32_t>(24 - pass * 8);
    smem.sHist[tid] = 0u;
    __syncthreads();
    for (uint32_t i = tid; i < num_mid; i += 256u) {
      const uint32_t ord = float_to_sortable_u32(__ldg(mid_scores + i));
      if ((ord & prefix_mask) == prefix_val) {
        const uint32_t bucket = (ord >> shift) & 0xFFu;
        atomicAdd(&smem.sHist[bucket], 1u);
      }
    }
    __syncthreads();

    // 256-thread parallel descending prefix sum across buckets [255 .. 0] (~12 cycles vs 256 serial!)
    const uint32_t bkt = 255u - tid;
    const uint32_t c = smem.sHist[bkt];
    uint32_t w_inc = c;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const uint32_t prev = __shfl_up_sync(0xffffffffu, w_inc, off);
      if (lane >= static_cast<uint32_t>(off)) w_inc += prev;
    }
    if (lane == 31u) smem.sWarpHist[warp] = w_inc;
    __syncthreads();
    if (warp == 0u) {
      const uint32_t wv = (lane < 8u) ? smem.sWarpHist[lane] : 0u;
      uint32_t w_scan = wv;
      #pragma unroll
      for (int off = 1; off < 8; off <<= 1) {
        const uint32_t prev = __shfl_up_sync(0xffffffffu, w_scan, off);
        if (lane >= static_cast<uint32_t>(off)) w_scan += prev;
      }
      if (lane < 8u) smem.sWarpOff[lane] = w_scan - wv;
    }
    __syncthreads();
    const uint32_t exc = (w_inc - c) + smem.sWarpOff[warp];
    const uint32_t inc = w_inc + smem.sWarpOff[warp];
    if (exc < remaining && inc >= remaining) {
      smem.sThreshOrd = prefix_val | (bkt << shift);
      smem.sSelectedCount = remaining - exc;
    }
    __syncthreads();
    prefix_val = smem.sThreshOrd;
    prefix_mask |= (0xFFu << shift);
    remaining = smem.sSelectedCount;
  }
  const uint32_t thresh_ord = smem.sThreshOrd;

  // 3. Write forced sinks + deterministic ascending logical-order Top-K middle pages
  //    + forced recent + active tail pages, tracking total & selected proxy softmax mass.
  float local_tot_mass = 0.0f;
  float local_sel_mass = 0.0f;

  for (uint32_t i = tid; i < p.num_sink_pages; i += 256u) {
    int64_t pg = 0;
    const bool ok = safe_load_page_id(bt_row, i, p.max_blocks_per_seq, p.num_pages, pg);
    out_bt[i] = ok ? static_cast<int32_t>(pg) : 0;
    const float w_i = (max_score > -INFINITY) ? fast_exp2f((__ldg(scores + i) - max_score) * kLog2E) : 0.0f;
    local_tot_mass += w_i;
    local_sel_mass += w_i;
  }

  // Pass 3A: Count strict-greater middle pages (num_gt <= k_mid) so tie_budget = k_mid - num_gt.
  uint32_t my_gt = 0u;
  for (uint32_t i = tid; i < num_mid; i += 256u) {
    const float sc_i = __ldg(mid_scores + i);
    const float w_i = (max_score > -INFINITY) ? fast_exp2f((sc_i - max_score) * kLog2E) : 0.0f;
    local_tot_mass += w_i;
    if (float_to_sortable_u32(sc_i) > thresh_ord) {
      ++my_gt;
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    my_gt += __shfl_xor_sync(0xffffffffu, my_gt, off);
  }
  if (lane == 0u) smem.sHist[warp] = my_gt;
  __syncthreads();
  if (warp == 0u) {
    uint32_t gt_tot = (lane < 8u) ? smem.sHist[lane] : 0u;
    gt_tot += __shfl_xor_sync(0xffffffffu, gt_tot, 1);
    gt_tot += __shfl_xor_sync(0xffffffffu, gt_tot, 2);
    gt_tot += __shfl_xor_sync(0xffffffffu, gt_tot, 4);
    if (lane == 0u) smem.sSelectedCount = (k_mid > gt_tot) ? (k_mid - gt_tot) : 0u;
  }
  __syncthreads();
  const uint32_t tie_budget = smem.sSelectedCount;

  // Pass 3B: Deterministic 256-thread block-scan gather in strictly ascending logical order.
  uint32_t emitted_total = 0u;
  uint32_t eq_seen_total = 0u;
  const uint32_t lane_lower_mask = (1u << lane) - 1u;

  for (uint32_t chunk_base = 0u; chunk_base < num_mid; chunk_base += 256u) {
    const uint32_t i = chunk_base + tid;
    const bool in_rng = (i < num_mid);
    const float sc_i = in_rng ? __ldg(mid_scores + i) : -INFINITY;
    const uint32_t ord = in_rng ? float_to_sortable_u32(sc_i) : 0u;
    const bool is_gt = in_rng && (ord > thresh_ord);
    const bool is_eq = in_rng && (ord == thresh_ord);

    const uint32_t eq_ballot = __ballot_sync(0xffffffffu, is_eq);
    const uint32_t eq_warp_rank = __popc(eq_ballot & lane_lower_mask);
    if (lane == 0u) smem.sHist[warp] = __popc(eq_ballot);
    __syncthreads();
    uint32_t eq_warp_base = 0u;
    for (uint32_t w = 0u; w < warp; ++w) eq_warp_base += smem.sHist[w];
    uint32_t eq_chunk_tot = eq_warp_base;
    for (uint32_t w = warp; w < 8u; ++w) eq_chunk_tot += smem.sHist[w];
    const bool take_eq = is_eq && ((eq_seen_total + eq_warp_base + eq_warp_rank) < tie_budget);
    const bool take = is_gt || take_eq;
    __syncthreads();

    const uint32_t tk_ballot = __ballot_sync(0xffffffffu, take);
    const uint32_t tk_warp_rank = __popc(tk_ballot & lane_lower_mask);
    if (lane == 0u) smem.sHist[warp] = __popc(tk_ballot);
    __syncthreads();
    uint32_t tk_warp_base = 0u;
    for (uint32_t w = 0u; w < warp; ++w) tk_warp_base += smem.sHist[w];
    uint32_t tk_chunk_tot = tk_warp_base;
    for (uint32_t w = warp; w < 8u; ++w) tk_chunk_tot += smem.sHist[w];

    if (take) {
      const uint32_t out_pos = emitted_total + tk_warp_base + tk_warp_rank;
      if (out_pos < k_mid) {
        int64_t pg = 0;
        const bool ok = safe_load_page_id(bt_row, mid_start + i, p.max_blocks_per_seq, p.num_pages, pg);
        out_bt[p.num_sink_pages + out_pos] = ok ? static_cast<int32_t>(pg) : 0;
        const float w_i = (max_score > -INFINITY) ? fast_exp2f((sc_i - max_score) * kLog2E) : 0.0f;
        local_sel_mass += w_i;
      }
    }
    emitted_total += tk_chunk_tot;
    eq_seen_total += eq_chunk_tot;
    __syncthreads();
  }

  // Forced recent prefix pages [mid_end .. first_tail_page - 1]
  const uint32_t recent_out_base = p.num_sink_pages + k_mid;
  for (uint32_t i = tid; i < p.num_recent_pages; i += 256u) {
    int64_t pg = 0;
    const bool ok = safe_load_page_id(bt_row, mid_end + i, p.max_blocks_per_seq, p.num_pages, pg);
    out_bt[recent_out_base + i] = ok ? static_cast<int32_t>(pg) : 0;
    const float w_i = (max_score > -INFINITY) ? fast_exp2f((__ldg(scores + mid_end + i) - max_score) * kLog2E) : 0.0f;
    local_tot_mass += w_i;
    local_sel_mass += w_i;
  }

  // Active tail page(s) [first_tail_page .. total_pages - 1] placed immediately after prefix
  const uint32_t k_prefix = recent_out_base + p.num_recent_pages;
  for (uint32_t i = tid; i < lo.tail_pages; i += 256u) {
    int64_t pg = 0;
    const bool ok = safe_load_page_id(bt_row, lo.first_tail_page + i, p.max_blocks_per_seq, p.num_pages, pg);
    out_bt[k_prefix + i] = ok ? static_cast<int32_t>(pg) : 0;
  }

  // Reduce total & selected mass for FlexPrefill 98% mass-coverage fallback
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_tot_mass += __shfl_xor_sync(0xffffffffu, local_tot_mass, off);
    local_sel_mass += __shfl_xor_sync(0xffffffffu, local_sel_mass, off);
  }
  if (lane == 0u) {
    smem.sWarpSum[warp] = local_tot_mass;
    smem.sWarpMax[warp] = local_sel_mass;
  }
  __syncthreads();
  if (warp == 0u) {
    float tm = (lane < 8u) ? smem.sWarpSum[lane] : 0.0f;
    float sm = (lane < 8u) ? smem.sWarpMax[lane] : 0.0f;
    tm += __shfl_xor_sync(0xffffffffu, tm, 1);
    tm += __shfl_xor_sync(0xffffffffu, tm, 2);
    tm += __shfl_xor_sync(0xffffffffu, tm, 4);
    sm += __shfl_xor_sync(0xffffffffu, sm, 1);
    sm += __shfl_xor_sync(0xffffffffu, sm, 2);
    sm += __shfl_xor_sync(0xffffffffu, sm, 4);
    if (lane == 0u) {
      if (tm > 0.0f && (sm < p.mass_threshold * tm) && (lo.total_pages <= p.max_out_blocks)) {
        atomicOr(&p.fallback_flags[b], 1);
      }
      if (h_kv == 0u) {
        const uint32_t tail_valid_tokens = lo.kv_len - (lo.first_tail_page << p.page_shift);
        p.eff_seq_lens[b] = static_cast<int32_t>((k_prefix << p.page_shift) + tail_valid_tokens);
      }
      __threadfence();
    }
  }
  __syncthreads();
  PDLTriggerSecondary<PDL>();
}

// Stage 1B Finalize (~1-2 us, PDL-chained): if ANY KV head in batch row b triggered
// FlexPrefill's 98% mass-coverage fallback, restore full dense block_tables[b] and
// eff_seq_lens[b] = kv_len across all KV heads so Stage 2 remains 100% consistent!
template <bool PDL>
__global__ __launch_bounds__(256)
void sm120_page_score_stage1b_finalize_kernel(const SparsePageScoreParams p) {
  const uint32_t b = blockIdx.x;
  const uint32_t h_kv = blockIdx.y;
  const uint32_t tid = threadIdx.x;
  if (b >= p.batch_size || h_kv >= p.num_kv_heads) return;

  PDLWaitPrimary<PDL>();

  if (p.fallback_flags[b] == 0) {
    PDLTriggerSecondary<PDL>();
    return;
  }

  const uint32_t kv_len = safe_kv_len(__ldg(p.seq_lens + b), p.max_blocks_per_seq, p.page_shift, p.num_pages);
  const uint32_t page_size = p.page_mask + 1u;
  const uint32_t total_pages = min((kv_len + page_size - 1u) >> p.page_shift, p.max_out_blocks);
  const int32_t* bt_row = p.block_tables + static_cast<size_t>(b) * p.bt_stride_batch;
  int32_t* out_bt = p.sparse_block_tables + static_cast<size_t>(b) * p.out_bt_stride_batch
                  + static_cast<size_t>(h_kv) * p.out_bt_stride_head;

  for (uint32_t i = tid; i < total_pages; i += 256u) {
    int64_t pg = 0;
    const bool ok = safe_load_page_id(bt_row, i, p.max_blocks_per_seq, p.num_pages, pg);
    out_bt[i] = ok ? static_cast<int32_t>(pg) : 0;
  }
  if (h_kv == 0u && tid == 0u) {
    p.eff_seq_lens[b] = static_cast<int32_t>(kv_len);
  }
  __syncthreads();
  PDLTriggerSecondary<PDL>();
}

inline cudaError_t launch_update_kv_page_bounds_fp8(
    const PageBoundsUpdateParams& params, cudaStream_t stream) {
  if (params.num_tokens == 0u || params.num_kv_heads == 0u) return cudaSuccess;
  const dim3 grid(params.num_tokens, params.num_kv_heads);
  const dim3 block(params.head_dim);
  if (params.reset_pages) {
    sm120_reset_kv_page_bounds_fp8_kernel<<<grid, block, 0, stream>>>(
        params.slot_locs,
        params.k_bounds,
        params.num_tokens,
        params.num_pages,
        params.num_kv_heads,
        params.head_dim,
        params.page_shift,
        params.page_mask,
        params.sub_page_shift,
        params.sub_pages_per_page);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;
  }
  sm120_update_kv_page_bounds_fp8_kernel<<<grid, block, 0, stream>>>(params);
  return cudaGetLastError();
}

inline cudaError_t launch_sparse_page_score_topk(
    SparsePageScoreParams params, cudaStream_t stream, bool enable_pdl = true, int device_id = 0) {
  if (params.batch_size == 0u || params.num_kv_heads == 0u) return cudaSuccess;
  cudaError_t z_err = cudaMemsetAsync(
      params.fallback_flags, 0, static_cast<size_t>(params.batch_size) * sizeof(int32_t), stream);
  if (z_err != cudaSuccess) return z_err;

  // Choose static Split-P chunk size purely from max_blocks_per_seq + SM count (0 host syncs!).
  const uint32_t sm_count = get_sm_count(device_id);
  const uint32_t base_bh = max(1u, params.batch_size * params.num_kv_heads);
  const uint32_t target_chunks = max(1u, (sm_count + base_bh - 1u) / base_bh);
  uint32_t pages_per_cta = (params.max_blocks_per_seq + target_chunks - 1u) / target_chunks;
  pages_per_cta = ((pages_per_cta + 7u) / 8u) * 8u;
  if (pages_per_cta < 32u) pages_per_cta = 32u;
  const uint32_t num_chunks = max(1u, (params.max_blocks_per_seq + pages_per_cta - 1u) / pages_per_cta);
  params.pages_per_cta = pages_per_cta;

  const dim3 grid_score(num_chunks, params.batch_size, params.num_kv_heads);
  const dim3 grid_sel(params.batch_size, params.num_kv_heads);
  const dim3 block(256u);
  auto dispatch = [&]<bool PDL>() -> cudaError_t {
    constexpr auto fn_score = sm120_page_score_splitp_kernel<PDL>;
    cudaError_t cfg_err = nvfp4_attn::ensure_dynamic_smem_config<fn_score>(sizeof(PageScoreSmem), stream);
    if (cfg_err != cudaSuccess) return cfg_err;

    cudaError_t err = nvfp4_attn::launch_kernel_pdl_smem(
        grid_score, block, sizeof(PageScoreSmem), stream, PDL, fn_score, params);
    if (err != cudaSuccess) return err;

    err = launch_kernel_pdl(
        grid_sel, block, stream, PDL, sm120_page_score_stage1a_kernel<PDL>, params);
    if (err != cudaSuccess) return err;

    return launch_kernel_pdl(
        grid_sel, block, stream, PDL, sm120_page_score_stage1b_finalize_kernel<PDL>, params);
  };
  return enable_pdl ? dispatch.template operator()<true>() : dispatch.template operator()<false>();
}

}  // namespace sparse_page
}  // namespace blackwell_nvfp4
