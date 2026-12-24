#pragma once
// Native SM120a (Blackwell RTX PRO 6000 / RTX 5090) Hadamard-Rotated Asymmetric KV
// Kernels: NVFP4-K (4.50 bits/elem) + 2-bit Symmetric Lloyd-Max V (2.125 bits/elem).
//
// Combined KV storage: (4.50 + 2.125) / 2 = 3.3125 bits/elem
//   -> 4.83x compression vs BF16, 1.36x compression vs NVFP4 KV!
//   -> Orthogonal transform invariance:
//        Q_rot K_rot^T = (Q H)(H^T K^T) = Q K^T  (exact!)
//        O = (P V_rot) H^T = P (V H H^T) = P V   (exact, 1 WHT on Q + 1 inverse WHT on O!)
//   -> High-bandwidth GQA-shared Split-KV decode (`GQA_CAP` in {4, 8, 16}, up to 128 splits):
//      Reads every KV token ONCE per KV head (up to 16x less KV traffic!), decodes NVFP4 K
//      via SM120a hardware `cvt.rn.f16x2.e2m1x2`, and saturates all 188 SMs at 0B spills!
//
// Zero PyTorch, SGLang, or TVM-FFI header dependencies. Zero host syncs (CUDA-graph safe).

#include "../common/sm120_common.cuh"
#include "sm120_nvfp4_nope_attn.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace blackwell_nvfp4 {
namespace hadamard_kv {

using nvfp4_attn::cvt_fp4x2_u32;
using nvfp4_attn::dequant_nvfp4x16_to_bf16x16;
using nvfp4_attn::fast_exp2f;
using nvfp4_attn::kHeadDim;
using nvfp4_attn::kLog2E;
using nvfp4_attn::rcp_approx_attn;
using nvfp4_attn::safe_kv_len;
using nvfp4_attn::safe_load_page_id;

constexpr uint32_t kHadamardMaxSplits = 128u;
constexpr float kInvSqrt128 = 0.08838834764831845f;  // 1 / sqrt(128)

// Exact 4-level symmetric Lloyd-Max quantizer for N(0, 1):
//   Centroids:  {-1.5104176, -0.4527800, +0.4527800, +1.5104176}
//   Thresholds: {-0.9815988,  0.0,       +0.9815988}
constexpr float kLmC0 = -1.5104176f;
constexpr float kLmC1 = -0.4527800f;
constexpr float kLmC2 = +0.4527800f;
constexpr float kLmC3 = +1.5104176f;
constexpr float kLmThresh = 0.9815988f;

// ============================================================================
// Zero-SMEM D=128 Normalized Walsh-Hadamard Transform in 7 Butterfly Stages
//   32 threads per warp; each lane holds 4 contiguous elements v[0..3] at
//   indices [4*lane + 0 .. 4*lane + 3].
//   2 in-register stages + 5 warp XOR shuffles = 7 stages, 0 SMEM, ~15 cycles!
// ============================================================================
__device__ __forceinline__ void warp_wht_d128(float (&v)[4], uint32_t lane) {
  // Stage 0 (stride 1, in-register)
  {
    const float a0 = v[0] + v[1], b0 = v[0] - v[1];
    const float a1 = v[2] + v[3], b1 = v[2] - v[3];
    v[0] = a0; v[1] = b0; v[2] = a1; v[3] = b1;
  }
  // Stage 1 (stride 2, in-register)
  {
    const float a0 = v[0] + v[2], b0 = v[0] - v[2];
    const float a1 = v[1] + v[3], b1 = v[1] - v[3];
    v[0] = a0; v[1] = a1; v[2] = b0; v[3] = b1;
  }
  // Stages 2..6 (strides 4, 8, 16, 32, 64 -> warp shuffle masks 1, 2, 4, 8, 16)
  #pragma unroll
  for (uint32_t mask = 1u; mask <= 16u; mask <<= 1) {
    const bool upper = (lane & mask) != 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float peer = __shfl_xor_sync(0xffffffffu, v[i], mask);
      v[i] = upper ? (peer - v[i]) : (v[i] + peer);
    }
  }
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[i] *= kInvSqrt128;
  }
}

__device__ __forceinline__ uint32_t quant_lloyd_max_2bit_elem(float x_norm) {
  if (x_norm < 0.0f) {
    return (x_norm < -kLmThresh) ? 0u : 1u;
  }
  return (x_norm >= kLmThresh) ? 3u : 2u;
}

__device__ __forceinline__ float dequant_lloyd_max_2bit_elem(uint32_t code) {
  const float mag = ((code == 0u) || (code == 3u)) ? kLmC3 : kLmC2;
  return (code >= 2u) ? mag : -mag;
}

// Hardware SM120a PTX 8.7+ E2M1x4 -> float4 decode from packed uint16_t (2 bytes = 4 nibbles).
__device__ __forceinline__ void dequant_e2m1x4_u16(
    uint16_t k16, float k_scale, float& k0, float& k1, float& k2, float& k3) {
  uint32_t h2_0, h2_1;
  asm("{ .reg .b8 q0, q1;\n\t"
      "  mov.b16 {q0, q1}, %2;\n\t"
      "  cvt.rn.f16x2.e2m1x2 %0, q0;\n\t"
      "  cvt.rn.f16x2.e2m1x2 %1, q1;\n\t"
      "}\n"
      : "=r"(h2_0), "=r"(h2_1)
      : "h"(k16));
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h2_0));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h2_1));
  k0 = f0.x * k_scale;
  k1 = f0.y * k_scale;
  k2 = f1.x * k_scale;
  k3 = f1.y * k_scale;
}

// ============================================================================
// Kernel 1: Standalone D=128 Walsh-Hadamard Transform (with optional Rademacher signs)
// ============================================================================
template <bool HAS_SIGNS, bool INVERSE, bool PDL>
__global__ __launch_bounds__(256)
void sm120_hadamard_transform_d128_kernel(
    const bf16_t* __restrict__ x,
    const float* __restrict__ signs,
    bf16_t* __restrict__ out,
    uint32_t num_rows) {
  const uint32_t warp_id = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t row = blockIdx.x * 8u + warp_id;

  PDLWaitPrimary<PDL>();

  if (row < num_rows) {
    const bf16_t* src = x + static_cast<size_t>(row) * kHeadDim + lane * 4u;
    const uint2 raw = *reinterpret_cast<const uint2*>(src);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    float v[4] = {f0.x, f0.y, f1.x, f1.y};

    float4 sv = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    if constexpr (HAS_SIGNS) {
      sv = *reinterpret_cast<const float4*>(signs + lane * 4u);
      if constexpr (!INVERSE) {
        v[0] *= sv.x; v[1] *= sv.y; v[2] *= sv.z; v[3] *= sv.w;
      }
    }

    warp_wht_d128(v, lane);

    if constexpr (HAS_SIGNS && INVERSE) {
      v[0] *= sv.x; v[1] *= sv.y; v[2] *= sv.z; v[3] *= sv.w;
    }

    const __nv_bfloat162 b0 = __floats2bfloat162_rn(v[0], v[1]);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(v[2], v[3]);
    bf16_t* dst = out + static_cast<size_t>(row) * kHeadDim + lane * 4u;
    *reinterpret_cast<uint2*>(dst) = make_uint2(
        *reinterpret_cast<const uint32_t*>(&b0),
        *reinterpret_cast<const uint32_t*>(&b1));
  }
  __syncthreads();
  PDLTriggerSecondary<PDL>();
}

// ============================================================================
// Kernel 2: Fused Hadamard-Rotate + NVFP4-K (4.5b) + 2-bit Lloyd-Max V (2.125b)
// ============================================================================
template <bool HAS_SIGNS, bool PDL>
__global__ __launch_bounds__(256)
void sm120_hadamard_quantize_kv2v_kernel(
    const bf16_t* __restrict__ k_in,
    const bf16_t* __restrict__ v_in,
    const float* __restrict__ signs,
    uint8_t* __restrict__ k_fp4_out,
    uint8_t* __restrict__ k_sf_out,
    uint8_t* __restrict__ v_q2_out,
    __half* __restrict__ v_scale_out,
    uint32_t num_rows) {
  const uint32_t warp_id = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t row = blockIdx.x * 8u + warp_id;

  PDLWaitPrimary<PDL>();

  if (row < num_rows) {
    float4 sv = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    if constexpr (HAS_SIGNS) {
      sv = *reinterpret_cast<const float4*>(signs + lane * 4u);
    }

    // 1. Hadamard-rotate K and quantize to block-16 NVFP4 (4.50 bits/elem)
    {
      const bf16_t* k_src = k_in + static_cast<size_t>(row) * kHeadDim + lane * 4u;
      const uint2 kraw = *reinterpret_cast<const uint2*>(k_src);
      const float2 kf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kraw.x));
      const float2 kf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kraw.y));
      float kv[4] = {kf0.x * sv.x, kf0.y * sv.y, kf1.x * sv.z, kf1.y * sv.w};
      warp_wht_d128(kv, lane);

      float blk_amax = fmaxf(fmaxf(fabsf(kv[0]), fabsf(kv[1])), fmaxf(fabsf(kv[2]), fabsf(kv[3])));
      blk_amax = fmaxf(blk_amax, __shfl_xor_sync(0xffffffffu, blk_amax, 1));
      blk_amax = fmaxf(blk_amax, __shfl_xor_sync(0xffffffffu, blk_amax, 2));

      __nv_fp8_e4m3 sf_e4m3(fminf(blk_amax * (1.0f / 6.0f), 448.0f));
      const float sf_val = static_cast<float>(sf_e4m3);
      const float inv_s = (sf_val > 0.0f) ? rcp_approx_attn(sf_val) : 0.0f;

      const uint32_t b0 = cvt_fp4x2_u32(kv[1] * inv_s, kv[0] * inv_s);
      const uint32_t b1 = cvt_fp4x2_u32(kv[3] * inv_s, kv[2] * inv_s);
      uint8_t* k_dst = k_fp4_out + static_cast<size_t>(row) * 64u + lane * 2u;
      k_dst[0] = static_cast<uint8_t>(b0);
      k_dst[1] = static_cast<uint8_t>(b1);
      if ((lane & 3u) == 0u) {
        k_sf_out[static_cast<size_t>(row) * 8u + (lane >> 2)] = sf_e4m3.__x;
      }
    }

    // 2. Hadamard-rotate V and quantize to 2-bit symmetric Lloyd-Max + FP16 RMS (2.125 bits/elem)
    {
      const bf16_t* v_src = v_in + static_cast<size_t>(row) * kHeadDim + lane * 4u;
      const uint2 vraw = *reinterpret_cast<const uint2*>(v_src);
      const float2 vf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vraw.x));
      const float2 vf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vraw.y));
      float vv[4] = {vf0.x * sv.x, vf0.y * sv.y, vf1.x * sv.z, vf1.y * sv.w};
      warp_wht_d128(vv, lane);

      float ss = vv[0] * vv[0] + vv[1] * vv[1] + vv[2] * vv[2] + vv[3] * vv[3];
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xffffffffu, ss, off);
      }
      const float sigma = sqrtf(ss * (1.0f / 128.0f));
      const __half sigma_h = __float2half_rn(sigma);
      const float sigma_q = __half2float(sigma_h);
      const float inv_sigma = (sigma_q > 1e-7f) ? rcp_approx_attn(sigma_q) : 0.0f;

      const uint32_t c0 = quant_lloyd_max_2bit_elem(vv[0] * inv_sigma);
      const uint32_t c1 = quant_lloyd_max_2bit_elem(vv[1] * inv_sigma);
      const uint32_t c2 = quant_lloyd_max_2bit_elem(vv[2] * inv_sigma);
      const uint32_t c3 = quant_lloyd_max_2bit_elem(vv[3] * inv_sigma);
      v_q2_out[static_cast<size_t>(row) * 32u + lane] =
          static_cast<uint8_t>(c0 | (c1 << 2) | (c2 << 4) | (c3 << 6));
      if (lane == 0u) {
        v_scale_out[row] = sigma_h;
      }
    }
  }
  __syncthreads();
  PDLTriggerSecondary<PDL>();
}

// ============================================================================
// Kernel 3: Dequantize 2-bit Lloyd-Max V (+ Optional Inverse WHT)
// ============================================================================
template <bool INVERSE_WHT, bool HAS_SIGNS, bool PDL>
__global__ __launch_bounds__(256)
void sm120_hadamard_dequantize_v2_kernel(
    const uint8_t* __restrict__ v_q2,
    const __half* __restrict__ v_scale,
    const float* __restrict__ signs,
    bf16_t* __restrict__ v_out,
    uint32_t num_rows) {
  const uint32_t warp_id = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t row = blockIdx.x * 8u + warp_id;

  PDLWaitPrimary<PDL>();

  if (row < num_rows) {
    const uint8_t packed = v_q2[static_cast<size_t>(row) * 32u + lane];
    const float sigma = __half2float(v_scale[row]);
    float v[4] = {
        dequant_lloyd_max_2bit_elem(packed & 3u) * sigma,
        dequant_lloyd_max_2bit_elem((packed >> 2) & 3u) * sigma,
        dequant_lloyd_max_2bit_elem((packed >> 4) & 3u) * sigma,
        dequant_lloyd_max_2bit_elem((packed >> 6) & 3u) * sigma,
    };

    if constexpr (INVERSE_WHT) {
      warp_wht_d128(v, lane);
      if constexpr (HAS_SIGNS) {
        const float4 sv = *reinterpret_cast<const float4*>(signs + lane * 4u);
        v[0] *= sv.x; v[1] *= sv.y; v[2] *= sv.z; v[3] *= sv.w;
      }
    }

    const __nv_bfloat162 b0 = __floats2bfloat162_rn(v[0], v[1]);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(v[2], v[3]);
    bf16_t* dst = v_out + static_cast<size_t>(row) * kHeadDim + lane * 4u;
    *reinterpret_cast<uint2*>(dst) = make_uint2(
        *reinterpret_cast<const uint32_t*>(&b0),
        *reinterpret_cast<const uint32_t*>(&b1));
  }
  __syncthreads();
  PDLTriggerSecondary<PDL>();
}

// ============================================================================
// Kernel 4: GQA-Shared Split-KV Hadamard NVFP4-K + 2-bit Lloyd-Max V Decode
//   1. Grid: `(batch_size * num_kv_heads * gqa_blocks, q_len, num_splits)`
//      Shares ONE KV stream across up to `GQA_CAP` Q heads (4 / 8 / 16x less KV traffic!)
//      and splits KV across up to `128` splits to saturate all 188 SM120a SMs!
//   2. Applies 7-shuffle WHT ONCE to each Q head at entry; NEVER runs WHT inside the
//      KV loop; runs ONE final inverse 7-shuffle WHT on the normalized output O_rot!
//   3. Uses coalesced 16-bit NVFP4 K loads + hardware `cvt.rn.f16x2.e2m1x2` dequant.
// ============================================================================
struct HadamardKv2vParams {
  const bf16_t* q;           // [B * q_len, H_q, 128]
  const uint8_t* k_fp4;      // [num_pages, H_kv, page_size, 64] (HND) or NHD
  const uint8_t* k_sf;       // [num_pages, H_kv, page_size, 8]
  const uint8_t* v_q2;       // [num_pages, H_kv, page_size, 32]
  const __half* v_scale;     // [num_pages, H_kv, page_size]
  const float* signs;        // optional [128]
  const int32_t* block_tables;
  const int32_t* seq_lens;
  float* o_partials;         // [B * q_len * H_q, num_splits, 128] (rotated space!)
  float* lse_partials;       // [B * q_len * H_q, num_splits]
  bf16_t* out;               // [B * q_len, H_q, 128]

  int64_t k_stride_page, k_stride_head, k_stride_tok;
  int64_t k_sf_stride_page, k_sf_stride_head, k_sf_stride_tok;
  int64_t v_stride_page, v_stride_head, v_stride_tok;
  int64_t v_sc_stride_page, v_sc_stride_head, v_sc_stride_tok;
  int64_t bt_stride_batch;

  uint32_t batch_size;
  uint32_t q_len;
  uint32_t num_qo_heads;
  uint32_t num_kv_heads;
  uint32_t gqa_group;
  uint32_t gqa_blocks;
  uint32_t page_shift;
  uint32_t page_mask;
  uint32_t max_blocks_per_seq;
  uint32_t num_pages;
  uint32_t num_splits;
  float bmm1_scale_log2e;
  float bmm2_scale;
  bool causal;
};

template <uint32_t GQA_CAP, bool HAS_SIGNS, bool WRITE_DIRECT, bool PDL>
__global__ __launch_bounds__(128, 2)
void sm120_hadamard_kv2v_decode_kernel(const HadamardKv2vParams p) {
  const uint32_t blk_x = blockIdx.x;
  const uint32_t qi = blockIdx.y;
  const uint32_t split_idx = blockIdx.z;

  const uint32_t gqa_blk = blk_x % p.gqa_blocks;
  const uint32_t bhkv = blk_x / p.gqa_blocks;
  const uint32_t b = bhkv / p.num_kv_heads;
  const uint32_t h_kv = bhkv - b * p.num_kv_heads;
  const uint32_t gqa_offset = gqa_blk * GQA_CAP;
  const uint32_t gqa_this = min(GQA_CAP, p.gqa_group - gqa_offset);
  const uint32_t h_q_base = h_kv * p.gqa_group + gqa_offset;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;

  PDLWaitPrimary<PDL>();

  const uint32_t kv_len = safe_kv_len(__ldg(p.seq_lens + b), p.max_blocks_per_seq, p.page_shift, p.num_pages);
  const int32_t prefix_len = static_cast<int32_t>(kv_len) - static_cast<int32_t>(p.q_len);
  const uint32_t visible_end = p.causal
      ? min(kv_len, static_cast<uint32_t>(max(0, prefix_len + static_cast<int32_t>(qi) + 1)))
      : kv_len;

  const uint32_t row_base = (b * p.q_len + qi) * p.num_qo_heads + h_q_base;
  const uint32_t num_splits = p.num_splits;
  const uint32_t base_tok = visible_end / num_splits;
  const uint32_t rem_tok = visible_end % num_splits;
  const uint32_t tok_start = split_idx * base_tok + (split_idx < rem_tok ? split_idx : rem_tok);
  const uint32_t tok_count = base_tok + (split_idx < rem_tok ? 1u : 0u);

  if (tok_count == 0u) {
    if constexpr (!WRITE_DIRECT) {
      if (tid < gqa_this) {
        p.lse_partials[static_cast<size_t>(row_base + tid) * num_splits + split_idx] = -INFINITY;
      }
    } else {
      for (uint32_t h = 0u; h < gqa_this; ++h) {
        p.out[static_cast<size_t>(row_base + h) * kHeadDim + tid] = __float2bfloat16_rn(0.0f);
      }
    }
    __syncthreads();
    PDLTriggerSecondary<PDL>();
    return;
  }

  __shared__ alignas(16) float sQ_rot[GQA_CAP][128];
  __shared__ alignas(16) float sM[4];
  __shared__ alignas(16) float sL[4];
  __shared__ alignas(16) float sO[4][128];

  // 1. Load & WHT-rotate all `gqa_this` Q heads ONCE into SMEM (4 warps cooperatively!)
  float4 sv = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
  if constexpr (HAS_SIGNS) {
    sv = __ldg(reinterpret_cast<const float4*>(p.signs + lane * 4u));
  }
  for (uint32_t h = warp; h < gqa_this; h += 4u) {
    const bf16_t* q_ptr = p.q + static_cast<size_t>(row_base + h) * kHeadDim + lane * 4u;
    const uint2 qraw = __ldg(reinterpret_cast<const uint2*>(q_ptr));
    const float2 qf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qraw.x));
    const float2 qf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qraw.y));
    float qv[4] = {qf0.x * sv.x, qf0.y * sv.y, qf1.x * sv.z, qf1.y * sv.w};
    warp_wht_d128(qv, lane);
    *reinterpret_cast<float4*>(&sQ_rot[h][lane * 4u]) = make_float4(qv[0], qv[1], qv[2], qv[3]);
  }
  __syncthreads();

  const int32_t* bt_row = p.block_tables + static_cast<size_t>(b) * p.bt_stride_batch;
  const uint8_t* k_base = p.k_fp4 + static_cast<int64_t>(h_kv) * p.k_stride_head;
  const uint8_t* ksf_base = p.k_sf + static_cast<int64_t>(h_kv) * p.k_sf_stride_head;
  const uint8_t* v_base = p.v_q2 + static_cast<int64_t>(h_kv) * p.v_stride_head;
  const __half* vsc_base = p.v_scale + static_cast<int64_t>(h_kv) * p.v_sc_stride_head;

  float o_acc[GQA_CAP][4];
  float m_run[GQA_CAP];
  float l_run[GQA_CAP];
  #pragma unroll
  for (uint32_t h = 0u; h < GQA_CAP; ++h) {
    o_acc[h][0] = 0.0f; o_acc[h][1] = 0.0f; o_acc[h][2] = 0.0f; o_acc[h][3] = 0.0f;
    m_run[h] = -INFINITY;
    l_run[h] = 0.0f;
  }

  const float sc = p.bmm1_scale_log2e;
  const uint32_t sf_blk = lane >> 2;  // block-16 index 0..7

  // 2. Main Split-KV Loop: load K + V ONCE per token, reuse across all `gqa_this` Q heads!
  for (uint32_t t_off = warp; t_off < tok_count; t_off += 4u) {
    const uint32_t abs_tok = tok_start + t_off;
    int64_t pg = 0;
    if (!safe_load_page_id(bt_row, abs_tok >> p.page_shift, p.max_blocks_per_seq, p.num_pages, pg)) {
      continue;
    }
    const int64_t in_pg = static_cast<int64_t>(abs_tok & p.page_mask);

    // Coalesced 16-bit NVFP4 K load + SM120a hardware cvt.rn.f16x2.e2m1x2 decode
    const uint16_t k16 = __ldg(reinterpret_cast<const uint16_t*>(
        k_base + pg * p.k_stride_page + in_pg * p.k_stride_tok + lane * 2u));
    const uint8_t ksf_raw = __ldg(ksf_base + pg * p.k_sf_stride_page + in_pg * p.k_sf_stride_tok + sf_blk);
    __nv_fp8_e4m3 ksf_fp8;
    ksf_fp8.__x = ksf_raw;
    const float k_scale = static_cast<float>(ksf_fp8);
    float k0, k1, k2, k3;
    dequant_e2m1x4_u16(k16, k_scale, k0, k1, k2, k3);

    // Coalesced 2-bit Lloyd-Max V load + dequant ONCE for all GQA heads
    const uint8_t vpack = __ldg(v_base + pg * p.v_stride_page + in_pg * p.v_stride_tok + lane);
    const float vsig = __half2float(__ldg(vsc_base + pg * p.v_sc_stride_page + in_pg * p.v_sc_stride_tok));
    const float v0 = dequant_lloyd_max_2bit_elem(vpack & 3u) * vsig;
    const float v1 = dequant_lloyd_max_2bit_elem((vpack >> 2) & 3u) * vsig;
    const float v2 = dequant_lloyd_max_2bit_elem((vpack >> 4) & 3u) * vsig;
    const float v3 = dequant_lloyd_max_2bit_elem((vpack >> 6) & 3u) * vsig;

    #pragma unroll
    for (uint32_t h = 0u; h < GQA_CAP; ++h) {
      if (h < gqa_this) {
        const float4 qv = *reinterpret_cast<const float4*>(&sQ_rot[h][lane * 4u]);
        float dot = fmaf(qv.x, k0, fmaf(qv.y, k1, fmaf(qv.z, k2, qv.w * k3)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }
        const float s_log2 = dot * sc;
        const float m_new = fmaxf(m_run[h], s_log2);
        const float alpha = (m_run[h] == -INFINITY) ? 0.0f : fast_exp2f(m_run[h] - m_new);
        const float p_w = fast_exp2f(s_log2 - m_new);
        l_run[h] = l_run[h] * alpha + p_w;
        m_run[h] = m_new;

        o_acc[h][0] = fmaf(p_w, v0, o_acc[h][0] * alpha);
        o_acc[h][1] = fmaf(p_w, v1, o_acc[h][1] * alpha);
        o_acc[h][2] = fmaf(p_w, v2, o_acc[h][2] * alpha);
        o_acc[h][3] = fmaf(p_w, v3, o_acc[h][3] * alpha);
      }
    }
  }

  // 3. Cross-warp reduction per Q head (4 warps -> warp 0)
  #pragma unroll
  for (uint32_t h = 0u; h < GQA_CAP; ++h) {
    if (h >= gqa_this) break;
    if (lane == 0u) {
      sM[warp] = m_run[h];
      sL[warp] = l_run[h];
    }
    *reinterpret_cast<float4*>(&sO[warp][lane * 4u]) =
        make_float4(o_acc[h][0], o_acc[h][1], o_acc[h][2], o_acc[h][3]);
    __syncthreads();

    if (warp == 0u) {
      const float m_max = fmaxf(fmaxf(sM[0], sM[1]), fmaxf(sM[2], sM[3]));
      float w[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float l_sum = 0.0f;
      if (m_max > -INFINITY) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          w[i] = (sM[i] > -INFINITY) ? fast_exp2f(sM[i] - m_max) : 0.0f;
          l_sum += w[i] * sL[i];
        }
      }
      const float inv_l = (l_sum > 0.0f) ? ((WRITE_DIRECT ? p.bmm2_scale : 1.0f) / l_sum) : 0.0f;
      float o_rot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float wi = w[i] * inv_l;
        const float4 ov = *reinterpret_cast<const float4*>(&sO[i][lane * 4u]);
        o_rot[0] = fmaf(wi, ov.x, o_rot[0]);
        o_rot[1] = fmaf(wi, ov.y, o_rot[1]);
        o_rot[2] = fmaf(wi, ov.z, o_rot[2]);
        o_rot[3] = fmaf(wi, ov.w, o_rot[3]);
      }

      const uint32_t row_id = row_base + h;
      if constexpr (!WRITE_DIRECT) {
        if (lane == 0u) {
          p.lse_partials[static_cast<size_t>(row_id) * num_splits + split_idx] =
              (l_sum > 0.0f) ? (m_max + log2f(l_sum)) : -INFINITY;
        }
        float* dst = p.o_partials + (static_cast<size_t>(row_id) * num_splits + split_idx) * kHeadDim + lane * 4u;
        *reinterpret_cast<float4*>(dst) = make_float4(o_rot[0], o_rot[1], o_rot[2], o_rot[3]);
      } else {
        warp_wht_d128(o_rot, lane);
        if constexpr (HAS_SIGNS) {
          o_rot[0] *= sv.x; o_rot[1] *= sv.y; o_rot[2] *= sv.z; o_rot[3] *= sv.w;
        }
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(o_rot[0], o_rot[1]);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(o_rot[2], o_rot[3]);
        bf16_t* dst = p.out + static_cast<size_t>(row_id) * kHeadDim + lane * 4u;
        *reinterpret_cast<uint2*>(dst) = make_uint2(
            *reinterpret_cast<const uint32_t*>(&b0),
            *reinterpret_cast<const uint32_t*>(&b1));
      }
    }
    __syncthreads();
  }
  __syncthreads();
  PDLTriggerSecondary<PDL>();
}

// Stage-2 Reduce + Final Inverse WHT for Split-KV Hadamard NVFP4-K/2-bit-V Decode
template <bool HAS_SIGNS, bool PDL>
__global__ __launch_bounds__(128)
void sm120_hadamard_kv2v_reduce_kernel(
    const float* __restrict__ o_partials,
    const float* __restrict__ lse_partials,
    const float* __restrict__ signs,
    bf16_t* __restrict__ out,
    uint32_t num_rows,
    uint32_t num_splits,
    float bmm2_scale) {
  const uint32_t row_id = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  if (row_id >= num_rows) return;

  __shared__ float s_lse[kHadamardMaxSplits];
  __shared__ float s_w[kHadamardMaxSplits];
  __shared__ float s_o[4][128];
  __shared__ float s_m;
  __shared__ float s_inv;

  PDLWaitPrimary<PDL>();

  const float* lse_row = lse_partials + static_cast<size_t>(row_id) * num_splits;
  if (warp == 0u) {
    float mx = -INFINITY;
    for (uint32_t s = lane; s < num_splits; s += 32u) {
      const float v = __ldg(lse_row + s);
      s_lse[s] = v;
      mx = fmaxf(mx, v);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    if (lane == 0u) s_m = mx;
  }
  __syncthreads();
  const float m_glob = s_m;

  if (warp == 0u) {
    float ls = 0.0f;
    for (uint32_t s = lane; s < num_splits; s += 32u) {
      const float v = s_lse[s];
      const float w = (m_glob > -INFINITY && v > -INFINITY) ? fast_exp2f(v - m_glob) : 0.0f;
      s_w[s] = w;
      ls += w;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ls += __shfl_xor_sync(0xffffffffu, ls, off);
    if (lane == 0u) s_inv = (ls > 0.0f) ? (bmm2_scale / ls) : 0.0f;
  }
  __syncthreads();

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const float* o_base = o_partials + static_cast<size_t>(row_id) * num_splits * kHeadDim;
  for (uint32_t s = warp; s < num_splits; s += 4u) {
    const float w = s_w[s];
    if (w != 0.0f) {
      const float4 v = __ldg(reinterpret_cast<const float4*>(o_base + static_cast<size_t>(s) * kHeadDim + lane * 4u));
      acc[0] = fmaf(w, v.x, acc[0]);
      acc[1] = fmaf(w, v.y, acc[1]);
      acc[2] = fmaf(w, v.z, acc[2]);
      acc[3] = fmaf(w, v.w, acc[3]);
    }
  }
  *reinterpret_cast<float4*>(&s_o[warp][lane * 4u]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
  __syncthreads();

  if (warp == 0u) {
    const float inv = s_inv;
    const float4 a0 = *reinterpret_cast<const float4*>(&s_o[0][lane * 4u]);
    const float4 a1 = *reinterpret_cast<const float4*>(&s_o[1][lane * 4u]);
    const float4 a2 = *reinterpret_cast<const float4*>(&s_o[2][lane * 4u]);
    const float4 a3 = *reinterpret_cast<const float4*>(&s_o[3][lane * 4u]);
    float o_rot[4] = {
        (a0.x + a1.x + a2.x + a3.x) * inv,
        (a0.y + a1.y + a2.y + a3.y) * inv,
        (a0.z + a1.z + a2.z + a3.z) * inv,
        (a0.w + a1.w + a2.w + a3.w) * inv,
    };
    warp_wht_d128(o_rot, lane);
    if constexpr (HAS_SIGNS) {
      const float4 sv = __ldg(reinterpret_cast<const float4*>(signs + lane * 4u));
      o_rot[0] *= sv.x; o_rot[1] *= sv.y; o_rot[2] *= sv.z; o_rot[3] *= sv.w;
    }
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(o_rot[0], o_rot[1]);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(o_rot[2], o_rot[3]);
    bf16_t* dst = out + static_cast<size_t>(row_id) * kHeadDim + lane * 4u;
    *reinterpret_cast<uint2*>(dst) = make_uint2(
        *reinterpret_cast<const uint32_t*>(&b0),
        *reinterpret_cast<const uint32_t*>(&b1));
  }
  __syncthreads();
  PDLTriggerSecondary<PDL>();
}

// ============================================================================
// Pure CUDA Host Launchers
// ============================================================================
inline cudaError_t launch_hadamard_transform_d128(
    const bf16_t* x,
    const float* signs,
    bf16_t* out,
    uint32_t num_rows,
    bool inverse,
    cudaStream_t stream,
    bool enable_pdl = true) {
  if (num_rows == 0u) return cudaSuccess;
  const dim3 grid((num_rows + 7u) / 8u);
  const dim3 block(256u);
  auto dispatch = [&]<bool PDL>() -> cudaError_t {
    if (signs != nullptr) {
      if (inverse) {
        return launch_kernel_pdl(grid, block, stream, PDL, sm120_hadamard_transform_d128_kernel<true, true, PDL>, x, signs, out, num_rows);
      }
      return launch_kernel_pdl(grid, block, stream, PDL, sm120_hadamard_transform_d128_kernel<true, false, PDL>, x, signs, out, num_rows);
    }
    return launch_kernel_pdl(grid, block, stream, PDL, sm120_hadamard_transform_d128_kernel<false, false, PDL>, x, nullptr, out, num_rows);
  };
  return enable_pdl ? dispatch.template operator()<true>() : dispatch.template operator()<false>();
}

inline cudaError_t launch_hadamard_quantize_kv2v(
    const bf16_t* k_in,
    const bf16_t* v_in,
    const float* signs,
    uint8_t* k_fp4_out,
    uint8_t* k_sf_out,
    uint8_t* v_q2_out,
    __half* v_scale_out,
    uint32_t num_rows,
    cudaStream_t stream,
    bool enable_pdl = true) {
  if (num_rows == 0u) return cudaSuccess;
  const dim3 grid((num_rows + 7u) / 8u);
  const dim3 block(256u);
  auto dispatch = [&]<bool PDL>() -> cudaError_t {
    if (signs != nullptr) {
      return launch_kernel_pdl(grid, block, stream, PDL, sm120_hadamard_quantize_kv2v_kernel<true, PDL>,
                               k_in, v_in, signs, k_fp4_out, k_sf_out, v_q2_out, v_scale_out, num_rows);
    }
    return launch_kernel_pdl(grid, block, stream, PDL, sm120_hadamard_quantize_kv2v_kernel<false, PDL>,
                             k_in, v_in, nullptr, k_fp4_out, k_sf_out, v_q2_out, v_scale_out, num_rows);
  };
  return enable_pdl ? dispatch.template operator()<true>() : dispatch.template operator()<false>();
}

inline cudaError_t launch_hadamard_dequantize_v2(
    const uint8_t* v_q2,
    const __half* v_scale,
    const float* signs,
    bf16_t* v_out,
    uint32_t num_rows,
    bool inverse_wht,
    cudaStream_t stream,
    bool enable_pdl = true) {
  if (num_rows == 0u) return cudaSuccess;
  const dim3 grid((num_rows + 7u) / 8u);
  const dim3 block(256u);
  auto dispatch = [&]<bool PDL>() -> cudaError_t {
    if (inverse_wht) {
      if (signs != nullptr) {
        return launch_kernel_pdl(grid, block, stream, PDL, sm120_hadamard_dequantize_v2_kernel<true, true, PDL>,
                                 v_q2, v_scale, signs, v_out, num_rows);
      }
      return launch_kernel_pdl(grid, block, stream, PDL, sm120_hadamard_dequantize_v2_kernel<true, false, PDL>,
                               v_q2, v_scale, nullptr, v_out, num_rows);
    }
    return launch_kernel_pdl(grid, block, stream, PDL, sm120_hadamard_dequantize_v2_kernel<false, false, PDL>,
                             v_q2, v_scale, nullptr, v_out, num_rows);
  };
  return enable_pdl ? dispatch.template operator()<true>() : dispatch.template operator()<false>();
}

inline cudaError_t launch_hadamard_kv2v_decode_attn(
    HadamardKv2vParams params,
    float* workspace_f32,
    int64_t workspace_floats,
    uint32_t max_seq_len_hint,
    int device_id,
    cudaStream_t stream,
    bool enable_pdl = true) {
  if (params.batch_size == 0u || params.num_qo_heads == 0u || params.num_kv_heads == 0u || params.q_len == 0u) {
    return cudaSuccess;
  }

  // Pick tight GQA_CAP in {4, 8, 16} so register arrays stay compile-time static (0B spills!).
  const uint32_t gqa_cap = (params.gqa_group <= 4u) ? 4u : ((params.gqa_group <= 8u) ? 8u : 16u);
  const uint32_t gqa_blocks = (params.gqa_group + gqa_cap - 1u) / gqa_cap;
  params.gqa_blocks = gqa_blocks;

  const uint32_t num_rows = params.batch_size * params.q_len * params.num_qo_heads;
  const uint32_t base_ctas = params.batch_size * params.num_kv_heads * gqa_blocks * params.q_len;
  const uint32_t sm_count = get_sm_count(device_id);
  const int64_t floats_per_split = static_cast<int64_t>(num_rows) * (kHeadDim + 1u);
  uint32_t cap_splits = (floats_per_split > 0)
      ? static_cast<uint32_t>(workspace_floats / floats_per_split)
      : 1u;
  if (cap_splits > kHadamardMaxSplits) cap_splits = kHadamardMaxSplits;
  if (cap_splits < 1u) cap_splits = 1u;

  // Target ~2x SM count CTAs for full GDDR7/L2 latency hiding!
  uint32_t num_splits = (2u * sm_count) / max(1u, base_ctas);
  if (num_splits < 1u) num_splits = 1u;
  if (max_seq_len_hint > 0u) {
    const uint32_t max_useful = (max_seq_len_hint + 127u) / 128u;
    if (num_splits > max_useful && max_useful >= 1u) num_splits = max_useful;
  }
  if (num_splits > cap_splits) num_splits = cap_splits;
  if (num_splits < 1u) num_splits = 1u;
  params.num_splits = num_splits;

  if (num_splits > 1u) {
    params.o_partials = workspace_f32;
    params.lse_partials = workspace_f32 + static_cast<size_t>(num_rows) * num_splits * kHeadDim;
  } else {
    params.o_partials = nullptr;
    params.lse_partials = nullptr;
  }

  const dim3 grid(params.batch_size * params.num_kv_heads * gqa_blocks, params.q_len, num_splits);
  const dim3 block(128u);
  const bool has_signs = (params.signs != nullptr);

  auto launch_stage1 = [&]<uint32_t CAP, bool HS, bool WD, bool PDL>() -> cudaError_t {
    return launch_kernel_pdl(
        grid, block, stream, PDL, sm120_hadamard_kv2v_decode_kernel<CAP, HS, WD, PDL>, params);
  };

  auto dispatch_cap = [&]<uint32_t CAP, bool PDL>() -> cudaError_t {
    cudaError_t err = cudaSuccess;
    if (num_splits == 1u) {
      return has_signs ? launch_stage1.template operator()<CAP, true, true, PDL>()
                       : launch_stage1.template operator()<CAP, false, true, PDL>();
    }
    if (has_signs) {
      err = launch_stage1.template operator()<CAP, true, false, PDL>();
      if (err != cudaSuccess) return err;
      return launch_kernel_pdl(
          dim3(num_rows), dim3(128u), stream, PDL, sm120_hadamard_kv2v_reduce_kernel<true, PDL>,
          params.o_partials, params.lse_partials, params.signs, params.out, num_rows, num_splits, params.bmm2_scale);
    }
    err = launch_stage1.template operator()<CAP, false, false, PDL>();
    if (err != cudaSuccess) return err;
    return launch_kernel_pdl(
        dim3(num_rows), dim3(128u), stream, PDL, sm120_hadamard_kv2v_reduce_kernel<false, PDL>,
        params.o_partials, params.lse_partials, nullptr, params.out, num_rows, num_splits, params.bmm2_scale);
  };

  auto dispatch_pdl = [&]<bool PDL>() -> cudaError_t {
    if (gqa_cap == 4u) return dispatch_cap.template operator()<4u, PDL>();
    if (gqa_cap == 8u) return dispatch_cap.template operator()<8u, PDL>();
    return dispatch_cap.template operator()<16u, PDL>();
  };
  return enable_pdl ? dispatch_pdl.template operator()<true>() : dispatch_pdl.template operator()<false>();
}

}  // namespace hadamard_kv
}  // namespace blackwell_nvfp4
