#pragma once
// Universal SM120a (Blackwell RTX PRO 6000 / RTX 5090) MoE PDL Glue And
// Cross-Layer TMA Expert L2 Prefetch Kernels.
//
// Provides three pure CUDA/PTX kernels for arbitrary MoE topologies
// (Qwen3-MoE, Qwen3.5-MoE, DeepSeek-V3, NemoChonk-Nano-95B-A7B, Mixtral, Llama-4):
//   1. sm120_moe_router_topk_shared_permute_quant:
//      Single PDL-chained pipeline fusing router GEMV (E <= 512) + optional
//      router_bias + optional DeepSeek correction_bias + optional shared_expert_gate
//      GEMV + softmax/sigmoid + deterministic lowest-ID TopK (<= 16) + renorm +
//      optional fused shared-expert append + token-to-expert permutation table
//      (expert_counts, expert_offsets, sorted_token_ids, sorted_weights, inv_perm)
//      + optional fused FP8 (1x128 or per-token) or NVFP4 (128x4 swizzled) quant
//      of hidden_states directly from SMEM (zero extra HBM read of hidden_states).
//   2. sm120_moe_finalize_shared_res_norm:
//      Arbitrary (H, top_k) PDL kernel fusing permuted/unpermuted routed scatter-add
//      + optional shared_gate * shared_out + optional residual add (+ residual_out)
//      + optional next-layer RMSNorm in a single pass.
//   3. sm120_moe_prefetch_experts_l2:
//      100% lossless non-blocking cross-layer TMA L2 prefetch using
//      cp.async.bulk.prefetch.L2.global driven by Layer L hidden state @ Layer L+1
//      router weights (or explicit expert_ids), bounded by max_total_bytes so L2
//      never thrashes.
//
// Pure CUDA/PTX header: zero PyTorch, SGLang, or TVM-FFI dependencies.
// 100% CUDA-graph safe: zero host syncs, zero dynamic allocations.

#include "../common/sm120_common.cuh"

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace blackwell_nvfp4 {
namespace moe_glue {

constexpr uint32_t kMaxExperts = 512u;
constexpr uint32_t kMaxTotalExperts = 544u;  // 512 routed + up to 32 appended shared
constexpr uint32_t kMaxTopK = 16u;
constexpr uint32_t kMaxHidden = 8192u;

__device__ __forceinline__ float rcp_approx(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ uint32_t cvt_f32x4_to_e4m3x4(float v0, float v1, float v2, float v3) {
  uint16_t q01, q23;
  uint32_t packed;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(q01) : "f"(v1), "f"(v0));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(q23) : "f"(v3), "f"(v2));
  asm("mov.b32 %0, {%1, %2};\n" : "=r"(packed) : "h"(q01), "h"(q23));
  return packed;
}

__device__ __forceinline__ uint8_t cvt_f32_to_e4m3(float v) {
  uint16_t q;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(q) : "f"(0.0f), "f"(v));
  return static_cast<uint8_t>(q & 0xffu);
}

__device__ __forceinline__ float decode_e4m3_pos(uint8_t b) {
  // Unsigned / positive E4M3FN byte to float32 (bias 7, 3-bit mantissa).
  const uint32_t exp = (b >> 3) & 0xfu;
  const uint32_t man = b & 0x7u;
  if (exp == 0u) {
    return ldexpf(static_cast<float>(man), -9);
  }
  if (exp == 15u && man == 7u) {
    // Intentional saturated scale clamp: map E4M3FN NaN encoding (0x7F) to max finite 448.0f
    // so corrupt or saturated scale bytes never inject NaN into dequantization.
    return 448.0f;
  }
  return ldexpf(1.0f + static_cast<float>(man) * 0.125f, static_cast<int>(exp) - 7);
}

__device__ __forceinline__ uint8_t quant_f32_pair_to_e2m1x2(float v0, float v1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  uint16_t packed = 0u;
  asm("{\n"
      "  .reg .b8 q;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 q, %1, %2;\n"
      "  cvt.u16.u8 %0, q;\n"
      "}\n"
      : "=h"(packed)
      : "f"(v1), "f"(v0));
  return static_cast<uint8_t>(packed & 0xffu);
#else
  auto q1 = [](float x) -> uint8_t {
    const uint8_t s = (x < 0.0f) ? 8u : 0u;
    const float a = fabsf(x);
    uint8_t code;
    if (a < 0.25f) code = 0u;
    else if (a < 0.75f) code = 1u;
    else if (a < 1.25f) code = 2u;
    else if (a < 1.75f) code = 3u;
    else if (a < 2.5f) code = 4u;
    else if (a < 3.5f) code = 5u;
    else if (a < 5.0f) code = 6u;
    else code = 7u;
    return static_cast<uint8_t>(s | code);
  };
  return static_cast<uint8_t>(q1(v0) | (q1(v1) << 4));
#endif
}

// Byte offset in Blackwell 128x4 swizzled NVFP4 scale layout (matches sm120_nvfp4_swapab.cuh).
__device__ __forceinline__ size_t sf_offset_128x4(uint32_t row, uint32_t group, uint32_t K_sf_pad) {
  const size_t block_n = row >> 7;
  const size_t block_k = group >> 2;
  const size_t r_mod32 = row & 31u;
  const size_t r_div32 = (row >> 5) & 3u;
  const size_t g_mod4 = group & 3u;
  return block_n * (static_cast<size_t>(128) * K_sf_pad)
       + (block_k << 9)
       + (r_mod32 << 4)
       + (r_div32 << 2)
       + g_mod4;
}

__device__ __forceinline__ void tma_prefetch_l2_chunk(const void* ptr, uint32_t size_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" :: "l"(ptr), "r"(size_bytes) : "memory");
#else
  const uint8_t* p = static_cast<const uint8_t*>(ptr);
  for (uint32_t off = 0u; off < size_bytes; off += 128u) {
    asm volatile("prefetch.global.L2 [%0];\n" :: "l"(p + off) : "memory");
  }
#endif
}

// ============================================================================
// Pipeline 1: Fused Router + Shared Gate + TopK + Permute + Optional Quant
//   Stage 0: Zero expert_counts [E_total] (CUDA-graph safe, 1 CTA)
//   Stage 1: Per-token router GEMV + shared gate + TopK + atomic slot + quant
//   Stage 2: Exclusive prefix sum expert_counts -> expert_offsets [E_total + 1]
//   Stage 3: Scatter sorted_token_ids, sorted_weights, finalize inv_perm
// ============================================================================
template <bool PDL>
__global__ __launch_bounds__(256) void sm120_moe_zero_counts_kernel(
    int32_t* __restrict__ expert_counts,
    uint32_t E_total) {
  PDLWaitPrimary<PDL>();
  for (uint32_t e = threadIdx.x; e < E_total; e += blockDim.x) {
    expert_counts[e] = 0;
  }
  PDLTriggerSecondary<PDL>();
}

// quant_mode:
//   0 = none
//   1 = fp8_1x128 (out_quant_bytes [M, H], out_quant_scales [H/128, M_pad] float32)
//   2 = nvfp4_128x4 (out_quant_bytes [M, H/2], out_quant_scales 128x4 uint8 E4M3)
//   3 = fp8_per_token (out_quant_bytes [M, H], out_quant_scales [M] float32)
template <int SCORING_MODE, bool RENORM, int QUANT_MODE, bool PDL>
__global__ __launch_bounds__(256) void sm120_moe_router_topk_quant_stage1_kernel(
    const bf16_t* __restrict__ hidden_states,    // [M, H]
    const bf16_t* __restrict__ router_w,         // [E, H]
    const float* __restrict__ router_bias,       // optional [E]
    const float* __restrict__ correction_bias,   // optional [E] (DeepSeek/NemoChonk selection bias)
    const bf16_t* __restrict__ shared_gate_w,    // optional [H]
    float shared_gate_scale,
    float routed_scaling_factor,
    // ModelOpt input_scale_inv (= 1.0 / input_global_scale) for QUANT_MODE == 2,
    // matching sm120_nvfp4_swapab.cuh: raw_sf = (amax / 6.0) * scale_inv.
    const float* __restrict__ nvfp4_scale_inv_ptr,
    uint32_t M,
    uint32_t M_pad,
    uint32_t H,
    uint32_t E,
    uint32_t top_k,
    uint32_t num_shared_append,
    int32_t* __restrict__ topk_ids,              // [M, top_k + num_shared_append]
    float* __restrict__ topk_weights,            // [M, top_k + num_shared_append]
    float* __restrict__ shared_gate_out,         // optional [M]
    int32_t* __restrict__ expert_counts,         // [E + num_shared_append]
    int32_t* __restrict__ inv_perm,              // [M, top_k + num_shared_append] (local slot -> global slot in Stage 3)
    uint8_t* __restrict__ out_quant_bytes,       // optional quantized activations
    void* __restrict__ out_quant_scales) {       // optional scales
  const uint32_t m = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t num_vec8 = H >> 3;
  const uint32_t K_eff = top_k + num_shared_append;

  __shared__ float s_h[kMaxHidden];
  __shared__ float s_logits[kMaxExperts];
  __shared__ float s_probs[kMaxExperts];
  __shared__ float s_sel[kMaxExperts];
  __shared__ float s_warp_reduce[8];
  __shared__ float s_sg_reduce[8];
  __shared__ uint32_t s_picked[16];  // 512-bit picked-expert mask (zero OOB/duplicates on NaN/-inf)
  __shared__ float s_shared_gate_val;

  PDLWaitPrimary<PDL>();

  // 1. Load hidden_states[m] ONCE into SMEM (vectorized 16B = 8 BF16).
  const size_t h_row_off = static_cast<size_t>(m) * H;
  float sg_acc = 0.0f;
  for (uint32_t v = tid; v < num_vec8; v += 256u) {
    const uint4 hv = *reinterpret_cast<const uint4*>(hidden_states + h_row_off + (v << 3));
    const __nv_bfloat162* bh = reinterpret_cast<const __nv_bfloat162*>(&hv);
    uint4 gwv;
    const __nv_bfloat162* bg = nullptr;
    if (shared_gate_w != nullptr) {
      gwv = *reinterpret_cast<const uint4*>(shared_gate_w + (v << 3));
      bg = reinterpret_cast<const __nv_bfloat162*>(&gwv);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 fh = __bfloat1622float2(bh[i]);
      s_h[(v << 3) + 2 * i] = fh.x;
      s_h[(v << 3) + 2 * i + 1] = fh.y;
      if (shared_gate_w != nullptr) {
        float2 fg = __bfloat1622float2(bg[i]);
        sg_acc = fmaf(fh.x, fg.x, sg_acc);
        sg_acc = fmaf(fh.y, fg.y, sg_acc);
      }
    }
  }

  // Reduce optional shared_expert_gate dot product across block using dedicated s_sg_reduce.
  if (shared_gate_w != nullptr) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      sg_acc += __shfl_xor_sync(0xffffffffu, sg_acc, off);
    }
    if (lane == 0u) s_sg_reduce[warp] = sg_acc;
  }
  __syncthreads();

  if (tid == 0u) {
    float gval = shared_gate_scale;
    if (shared_gate_w != nullptr) {
      float sum = 0.0f;
      #pragma unroll
      for (int w = 0; w < 8; ++w) sum += s_sg_reduce[w];
      gval = (1.0f / (1.0f + expf(-sum))) * shared_gate_scale;
    }
    s_shared_gate_val = gval;
    if (shared_gate_out != nullptr) {
      shared_gate_out[m] = gval;
    }
  }
  __syncthreads();

  // 2. Router GEMV: 8 warps process E experts (1 warp per expert, vectorized 8 BF16 loads).
  for (uint32_t e = warp; e < E; e += 8u) {
    const bf16_t* w_row = router_w + static_cast<size_t>(e) * H;
    float acc = 0.0f;
    for (uint32_t v = lane; v < num_vec8; v += 32u) {
      const uint4 wv = *reinterpret_cast<const uint4*>(w_row + (v << 3));
      const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&wv);
      const float4 h0 = *reinterpret_cast<const float4*>(s_h + (v << 3));
      const float4 h1 = *reinterpret_cast<const float4*>(s_h + (v << 3) + 4u);
      float2 fw0 = __bfloat1622float2(bw[0]);
      float2 fw1 = __bfloat1622float2(bw[1]);
      float2 fw2 = __bfloat1622float2(bw[2]);
      float2 fw3 = __bfloat1622float2(bw[3]);
      acc = fmaf(h0.x, fw0.x, acc);
      acc = fmaf(h0.y, fw0.y, acc);
      acc = fmaf(h0.z, fw1.x, acc);
      acc = fmaf(h0.w, fw1.y, acc);
      acc = fmaf(h1.x, fw2.x, acc);
      acc = fmaf(h1.y, fw2.y, acc);
      acc = fmaf(h1.z, fw3.x, acc);
      acc = fmaf(h1.w, fw3.y, acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      acc += __shfl_xor_sync(0xffffffffu, acc, off);
    }
    if (lane == 0u) {
      if (router_bias != nullptr) {
        acc += __ldg(router_bias + e);
      }
      s_logits[e] = acc;
    }
  }

  // 3. Fused activation quantization directly from SMEM s_h (zero extra HBM read).
  if constexpr (QUANT_MODE == 1) {
    // Dynamic 1x128 FP8 E4M3 quantization (K-major scales [H/128, M_pad]).
    const uint32_t num_k128 = H >> 7;
    float* scale_f32 = static_cast<float*>(out_quant_scales);
    for (uint32_t b = warp; b < num_k128; b += 8u) {
      const uint32_t col = (b << 7) + (lane << 2);
      const float4 fv = *reinterpret_cast<const float4*>(s_h + col);
      float amax = fmaxf(fmaxf(fabsf(fv.x), fabsf(fv.y)), fmaxf(fabsf(fv.z), fabsf(fv.w)));
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
      }
      const bool valid = (amax >= 1.0e-30f);
      const float scale = valid ? (amax * (1.0f / 448.0f)) : 0.0f;
      const float inv_s = valid ? (448.0f * rcp_approx(amax)) : 0.0f;
      if (lane == 0u) {
        float* s_row = scale_f32 + static_cast<size_t>(b) * M_pad;
        s_row[m] = scale;
        if (m + 1u == M) {
          for (uint32_t pm = M; pm < M_pad; ++pm) s_row[pm] = 0.0f;
        }
      }
      const uint32_t packed = cvt_f32x4_to_e4m3x4(
          fv.x * inv_s, fv.y * inv_s, fv.z * inv_s, fv.w * inv_s);
      *reinterpret_cast<uint32_t*>(out_quant_bytes + h_row_off + col) = packed;
    }
  } else if constexpr (QUANT_MODE == 2) {
    // Blackwell NVFP4 E2M1 quantization with 128x4 swizzled E4M3 block-16 scales.
    // nvfp4_scale_inv_ptr follows ModelOpt input_scale_inv (= 1 / input_global_scale).
    const uint32_t num_g16 = H >> 4;
    const uint32_t K_sf_pad = ((num_g16 + 3u) & ~3u);
    const float scale_inv = (nvfp4_scale_inv_ptr != nullptr) ? __ldg(nvfp4_scale_inv_ptr) : 1.0f;
    uint8_t* sf_u8 = static_cast<uint8_t*>(out_quant_scales);
    uint8_t* fp4_row = out_quant_bytes + static_cast<size_t>(m) * (H >> 1);
    for (uint32_t g16 = tid; g16 < num_g16; g16 += 256u) {
      const float* base = s_h + (g16 << 4);
      float vals[16];
      float amax = 0.0f;
      #pragma unroll
      for (int i = 0; i < 16; ++i) {
        vals[i] = base[i];
        amax = fmaxf(amax, fabsf(vals[i]));
      }
      const float raw_sf = (amax * (1.0f / 6.0f)) * scale_inv;
      const uint8_t sf_byte = cvt_f32_to_e4m3(raw_sf);
      sf_u8[sf_offset_128x4(m, g16, K_sf_pad)] = sf_byte;
      const float sf_decoded = decode_e4m3_pos(sf_byte);
      const float inv_eff = (sf_decoded > 0.0f && scale_inv > 0.0f) ? (scale_inv / sf_decoded) : 0.0f;
      uint8_t out_bytes[8];
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        out_bytes[i] = quant_f32_pair_to_e2m1x2(vals[2 * i] * inv_eff, vals[2 * i + 1] * inv_eff);
      }
      *reinterpret_cast<uint2*>(fp4_row + (g16 << 3)) = *reinterpret_cast<const uint2*>(out_bytes);
    }
    // Zero padded columns [num_g16, K_sf_pad) for this token when H % 64 != 0.
    for (uint32_t g16 = num_g16 + tid; g16 < K_sf_pad; g16 += 256u) {
      sf_u8[sf_offset_128x4(m, g16, K_sf_pad)] = 0u;
    }
    // Zero padded rows [M, M_sf_pad) across all K_sf_pad columns on the last token CTA.
    if (m + 1u == M) {
      const uint32_t M_sf_pad = (M + 127u) & ~127u;
      const uint32_t total_pad = (M_sf_pad - M) * K_sf_pad;
      for (uint32_t idx = tid; idx < total_pad; idx += 256u) {
        const uint32_t pm = M + (idx / K_sf_pad);
        const uint32_t pg = idx % K_sf_pad;
        sf_u8[sf_offset_128x4(pm, pg, K_sf_pad)] = 0u;
      }
    }
  } else if constexpr (QUANT_MODE == 3) {
    // Per-token dynamic FP8 E4M3 quantization (out_quant_scales [M]).
    float local_amax = 0.0f;
    for (uint32_t i = tid; i < (H >> 2); i += 256u) {
      const float4 fv = *reinterpret_cast<const float4*>(s_h + (i << 2));
      local_amax = fmaxf(local_amax, fmaxf(fmaxf(fabsf(fv.x), fabsf(fv.y)), fmaxf(fabsf(fv.z), fabsf(fv.w))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      local_amax = fmaxf(local_amax, __shfl_xor_sync(0xffffffffu, local_amax, off));
    }
    if (lane == 0u) s_warp_reduce[warp] = local_amax;
    __syncthreads();
    float amax = 0.0f;
    if (warp == 0u) {
      amax = (lane < 8u) ? s_warp_reduce[lane] : 0.0f;
      #pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
      }
      if (lane == 0u) s_warp_reduce[0] = amax;
    }
    __syncthreads();
    amax = s_warp_reduce[0];
    const bool valid = (amax >= 1.0e-30f);
    const float scale = valid ? (amax * (1.0f / 448.0f)) : 0.0f;
    const float inv_s = valid ? (448.0f * rcp_approx(amax)) : 0.0f;
    if (tid == 0u) {
      static_cast<float*>(out_quant_scales)[m] = scale;
    }
    for (uint32_t i = tid; i < (H >> 2); i += 256u) {
      const float4 fv = *reinterpret_cast<const float4*>(s_h + (i << 2));
      *reinterpret_cast<uint32_t*>(out_quant_bytes + h_row_off + (i << 2)) =
          cvt_f32x4_to_e4m3x4(fv.x * inv_s, fv.y * inv_s, fv.z * inv_s, fv.w * inv_s);
    }
  }

  __syncthreads();

  // 4. Scoring (Softmax or Sigmoid) + Optional Correction Bias + Deterministic Lowest-ID TopK.
  if constexpr (SCORING_MODE == 0) {
    // Softmax over E logits.
    float lmax = -FLT_MAX;
    for (uint32_t e = tid; e < E; e += 256u) {
      lmax = fmaxf(lmax, s_logits[e]);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, off));
    }
    if (lane == 0u) s_warp_reduce[warp] = lmax;
    __syncthreads();
    if (warp == 0u) {
      float wm = (lane < 8u) ? s_warp_reduce[lane] : -FLT_MAX;
      #pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, off));
      }
      if (lane == 0u) s_warp_reduce[0] = wm;
    }
    __syncthreads();
    const float max_logit = s_warp_reduce[0];

    float lsum = 0.0f;
    for (uint32_t e = tid; e < E; e += 256u) {
      const float lg = s_logits[e];
      const float ex = (isnan(lg) || isinf(max_logit)) ? 0.0f : expf(lg - max_logit);
      s_probs[e] = ex;
      lsum += ex;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      lsum += __shfl_xor_sync(0xffffffffu, lsum, off);
    }
    if (lane == 0u) s_warp_reduce[warp] = lsum;
    __syncthreads();
    if (warp == 0u) {
      float ws = (lane < 8u) ? s_warp_reduce[lane] : 0.0f;
      #pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        ws += __shfl_xor_sync(0xffffffffu, ws, off);
      }
      if (lane == 0u) s_warp_reduce[0] = (ws > 0.0f && isfinite(ws)) ? (1.0f / ws) : 0.0f;
    }
    __syncthreads();
    const float inv_sum = s_warp_reduce[0];

    for (uint32_t e = tid; e < E; e += 256u) {
      const float p = s_probs[e] * inv_sum;
      s_probs[e] = p;
      s_sel[e] = (correction_bias != nullptr) ? (p + __ldg(correction_bias + e)) : p;
    }
  } else {
    // Sigmoid scoring (DeepSeek-V3 / NemoChonk).
    for (uint32_t e = tid; e < E; e += 256u) {
      const float lg = s_logits[e];
      const float p = isnan(lg) ? 0.0f : (1.0f / (1.0f + expf(-lg)));
      s_probs[e] = p;
      s_sel[e] = (correction_bias != nullptr) ? (p + __ldg(correction_bias + e)) : p;
    }
  }
  __syncthreads();

  // Warp 0 performs exact iterative TopK (top_k <= 16) over E <= 512 with lowest-ID tie-break.
  // Picked experts are tracked via a 512-bit s_picked mask so NaN / -inf / -FLT_MAX scores
  // can never cause OOB expert_counts[E] corruption or duplicate expert selection.
  if (warp == 0u) {
    if (lane < 16u) s_picked[lane] = 0u;
    __syncwarp();

    int32_t chosen_ids[kMaxTopK];
    float chosen_w[kMaxTopK];
    float w_sum = 0.0f;

    for (uint32_t k = 0u; k < top_k; ++k) {
      float best_v = -INFINITY;
      int32_t best_e = static_cast<int32_t>(E);
      int32_t best_valid = 0;
      for (uint32_t e = lane; e < E; e += 32u) {
        if ((s_picked[e >> 5] >> (e & 31u)) & 1u) continue;
        const float raw_v = s_sel[e];
        const float v = isnan(raw_v) ? -INFINITY : raw_v;
        if (!best_valid || v > best_v || (v == best_v && static_cast<int32_t>(e) < best_e)) {
          best_v = v;
          best_e = static_cast<int32_t>(e);
          best_valid = 1;
        }
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        const int32_t oe = __shfl_xor_sync(0xffffffffu, best_e, off);
        const int32_t oval = __shfl_xor_sync(0xffffffffu, best_valid, off);
        if (oval && (!best_valid || ov > best_v || (ov == best_v && oe < best_e))) {
          best_v = ov;
          best_e = oe;
          best_valid = 1;
        }
      }
      if (lane == 0u) {
        if (!best_valid || best_e < 0 || best_e >= static_cast<int32_t>(E)) {
          for (uint32_t fb = 0u; fb < E; ++fb) {
            if (((s_picked[fb >> 5] >> (fb & 31u)) & 1u) == 0u) {
              best_e = static_cast<int32_t>(fb);
              break;
            }
          }
        }
        s_picked[best_e >> 5] |= (1u << (best_e & 31));
        chosen_ids[k] = best_e;
        const float pw = s_probs[best_e];
        const float safe_pw = isnan(pw) ? 0.0f : pw;
        chosen_w[k] = safe_pw;
        w_sum += safe_pw;
      }
      __syncwarp();
    }

    if (lane == 0u) {
      const float norm_mul = (RENORM && w_sum > 1.0e-20f)
                                 ? (routed_scaling_factor / w_sum)
                                 : routed_scaling_factor;
      const size_t base = static_cast<size_t>(m) * K_eff;
      for (uint32_t k = 0u; k < top_k; ++k) {
        const int32_t e = chosen_ids[k];
        topk_ids[base + k] = e;
        topk_weights[base + k] = chosen_w[k] * norm_mul;
        inv_perm[base + k] = atomicAdd(&expert_counts[e], 1);
      }
      const float sg = s_shared_gate_val;
      for (uint32_t s = 0u; s < num_shared_append; ++s) {
        const int32_t se = static_cast<int32_t>(E + s);
        topk_ids[base + top_k + s] = se;
        topk_weights[base + top_k + s] = sg;
        inv_perm[base + top_k + s] = atomicAdd(&expert_counts[se], 1);
      }
    }
  }

  PDLTriggerSecondary<PDL>();
}

// Stage 2: Exclusive prefix sum of expert_counts [E_total] -> expert_offsets [E_total + 1].
// Single CTA of 512 threads handles up to E_total <= 1024 (2 items/thread).
template <bool PDL>
__global__ __launch_bounds__(512) void sm120_moe_prefix_sum_kernel(
    const int32_t* __restrict__ expert_counts,
    int32_t* __restrict__ expert_offsets,
    uint32_t E_total) {
  __shared__ int32_t s_vals[1024];
  __shared__ int32_t s_warp_sums[32];

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;

  PDLWaitPrimary<PDL>();

  // Load 2 contiguous elements per thread: [2*tid, 2*tid + 1].
  const uint32_t i0 = tid << 1;
  const uint32_t i1 = i0 + 1u;
  const int32_t c0 = (i0 < E_total) ? expert_counts[i0] : 0;
  const int32_t c1 = (i1 < E_total) ? expert_counts[i1] : 0;
  int32_t pair_sum = c0 + c1;

  // Inclusive warp scan over pair_sum.
  int32_t scan = pair_sum;
  #pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int32_t up = __shfl_up_sync(0xffffffffu, scan, off);
    if (lane >= static_cast<uint32_t>(off)) scan += up;
  }
  if (lane == 31u) s_warp_sums[warp] = scan;
  __syncthreads();

  // Warp 0 scans the 16 warp totals (512 threads = 16 warps).
  if (warp == 0u) {
    int32_t ws = (lane < 16u) ? s_warp_sums[lane] : 0;
    #pragma unroll
    for (int off = 1; off < 16; off <<= 1) {
      const int32_t up = __shfl_up_sync(0xffffffffu, ws, off);
      if (lane >= static_cast<uint32_t>(off)) ws += up;
    }
    if (lane < 16u) s_warp_sums[lane] = ws;
  }
  __syncthreads();

  const int32_t warp_base = (warp > 0u) ? s_warp_sums[warp - 1u] : 0;
  const int32_t excl_pair = warp_base + scan - pair_sum;
  s_vals[i0] = excl_pair;
  s_vals[i1] = excl_pair + c0;
  __syncthreads();

  if (i0 < E_total) expert_offsets[i0] = s_vals[i0];
  if (i1 < E_total) expert_offsets[i1] = s_vals[i1];
  if (tid == 0u) {
    expert_offsets[E_total] = s_warp_sums[15];
  }

  PDLTriggerSecondary<PDL>();
}

// Stage 3: Finalize global permutation slots, sorted_token_ids, and sorted_weights.
template <bool PDL>
__global__ __launch_bounds__(256) void sm120_moe_scatter_perm_kernel(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ inv_perm,
    int32_t* __restrict__ sorted_token_ids,
    float* __restrict__ sorted_weights,
    uint32_t total_slots,
    uint32_t K_eff) {
  const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  PDLWaitPrimary<PDL>();
  if (idx < total_slots) {
    const int32_t e = topk_ids[idx];
    const int32_t local_slot = inv_perm[idx];
    const int32_t global_slot = expert_offsets[e] + local_slot;
    inv_perm[idx] = global_slot;
    sorted_token_ids[global_slot] = static_cast<int32_t>(idx / K_eff);
    sorted_weights[global_slot] = topk_weights[idx];
  }
  PDLTriggerSecondary<PDL>();
}

// ============================================================================
// Pipeline 2: Arbitrary (H, top_k) MoE Finalize + Shared + Residual + RMSNorm
// ============================================================================
template <bool HAS_INV_PERM, bool HAS_WEIGHTS, bool HAS_SHARED, bool HAS_RESIDUAL, bool HAS_NORM, bool PDL>
__global__ __launch_bounds__(512) void sm120_moe_finalize_shared_res_norm_kernel(
    const bf16_t* __restrict__ routed_out,     // [M * K_eff, H]
    const int32_t* __restrict__ inv_perm,      // optional [M, K_eff]
    const float* __restrict__ topk_weights,    // optional [M, K_eff]
    const bf16_t* __restrict__ shared_out,     // optional [M, H]
    const float* __restrict__ shared_gate,     // optional [M]
    const bf16_t* __restrict__ residual,       // optional [M, H]
    const bf16_t* __restrict__ norm_w,         // optional [H]
    float eps,
    float inv_h,
    uint32_t H,
    uint32_t K_eff,
    bf16_t* __restrict__ residual_out,         // optional [M, H]
    bf16_t* __restrict__ out) {                // [M, H]
  const uint32_t m = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t num_vec8 = H >> 3;

  __shared__ int32_t s_slots[32];
  __shared__ float s_weights[32];
  __shared__ float s_warp_sums[16];
  __shared__ float s_acc[kMaxHidden];  // used when HAS_NORM == true (32 KiB)

  PDLWaitPrimary<PDL>();

  if (tid < K_eff) {
    const size_t idx = static_cast<size_t>(m) * K_eff + tid;
    s_slots[tid] = HAS_INV_PERM ? inv_perm[idx] : static_cast<int32_t>(idx);
    s_weights[tid] = HAS_WEIGHTS ? topk_weights[idx] : 1.0f;
  }
  const float sg = (HAS_SHARED && shared_gate != nullptr) ? __ldg(shared_gate + m) : 1.0f;
  __syncthreads();

  float sum_sq = 0.0f;
  const size_t row_off = static_cast<size_t>(m) * H;
  for (uint32_t v = tid; v < num_vec8; v += 512u) {
    float a[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t k = 0u; k < K_eff; ++k) {
      const float w = s_weights[k];
      const size_t r_off = static_cast<size_t>(s_slots[k]) * H + (v << 3);
      const uint4 rv = *reinterpret_cast<const uint4*>(routed_out + r_off);
      const __nv_bfloat162* br = reinterpret_cast<const __nv_bfloat162*>(&rv);
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        float2 fr = __bfloat1622float2(br[i]);
        a[2 * i] = fmaf(fr.x, w, a[2 * i]);
        a[2 * i + 1] = fmaf(fr.y, w, a[2 * i + 1]);
      }
    }
    if constexpr (HAS_SHARED) {
      const uint4 sv = *reinterpret_cast<const uint4*>(shared_out + row_off + (v << 3));
      const __nv_bfloat162* bs = reinterpret_cast<const __nv_bfloat162*>(&sv);
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        float2 fs = __bfloat1622float2(bs[i]);
        a[2 * i] = fmaf(fs.x, sg, a[2 * i]);
        a[2 * i + 1] = fmaf(fs.y, sg, a[2 * i + 1]);
      }
    }
    if constexpr (HAS_RESIDUAL) {
      const uint4 resv = *reinterpret_cast<const uint4*>(residual + row_off + (v << 3));
      const __nv_bfloat162* bres = reinterpret_cast<const __nv_bfloat162*>(&resv);
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        float2 fres = __bfloat1622float2(bres[i]);
        a[2 * i] += fres.x;
        a[2 * i + 1] += fres.y;
      }
    }

    uint4 pack;
    __nv_bfloat162* bo = reinterpret_cast<__nv_bfloat162*>(&pack);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      bo[i] = __floats2bfloat162_rn(a[2 * i], a[2 * i + 1]);
    }
    if constexpr (HAS_NORM) {
      if (residual_out != nullptr) {
        // Standard fused-add-norm behavior: residual_out stores BF16-rounded sum while
        // RMSNorm below normalizes the full-precision FP32 sum (<= 1 ULP vs sequential).
        *reinterpret_cast<uint4*>(residual_out + row_off + (v << 3)) = pack;
      }
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        s_acc[(v << 3) + i] = a[i];
        sum_sq = fmaf(a[i], a[i], sum_sq);
      }
    } else {
      if (residual_out != nullptr) {
        *reinterpret_cast<uint4*>(residual_out + row_off + (v << 3)) = pack;
      }
      *reinterpret_cast<uint4*>(out + row_off + (v << 3)) = pack;
    }
  }

  if constexpr (HAS_NORM) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
    }
    if (lane == 0u) s_warp_sums[warp] = sum_sq;
    __syncthreads();
    if (warp == 0u) {
      float ws = (lane < 16u) ? s_warp_sums[lane] : 0.0f;
      #pragma unroll
      for (int off = 8; off > 0; off >>= 1) {
        ws += __shfl_xor_sync(0xffffffffu, ws, off);
      }
      if (lane == 0u) s_warp_sums[0] = rsqrtf(ws * inv_h + eps);
    }
    __syncthreads();
    const float rrms = s_warp_sums[0];

    for (uint32_t v = tid; v < num_vec8; v += 512u) {
      const uint4 wv = *reinterpret_cast<const uint4*>(norm_w + (v << 3));
      const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&wv);
      uint4 out_pack;
      __nv_bfloat162* bo = reinterpret_cast<__nv_bfloat162*>(&out_pack);
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        float2 fw = __bfloat1622float2(bw[i]);
        const float y0 = s_acc[(v << 3) + 2 * i] * rrms * fw.x;
        const float y1 = s_acc[(v << 3) + 2 * i + 1] * rrms * fw.y;
        bo[i] = __floats2bfloat162_rn(y0, y1);
      }
      *reinterpret_cast<uint4*>(out + row_off + (v << 3)) = out_pack;
    }
  }

  PDLTriggerSecondary<PDL>();
}

// ============================================================================
// Pipeline 3: 100% Lossless Cross-Layer TMA Expert L2 Prefetch
//   Mode A (Predicted): Layer L hidden state @ Layer L+1 router -> unique
//                       top-K experts -> cp.async.bulk.prefetch.L2.global
//                       Parallelized across dim3(M) CTAs updating a 64-byte
//                       global expert bitmask (zero serial 1-CTA bottleneck!).
//   Mode B (Direct):    Explicit expert_ids -> cp.async.bulk.prefetch.L2.global
// ============================================================================
template <bool PDL>
__global__ __launch_bounds__(32) void sm120_moe_zero_prefetch_mask_kernel(
    uint32_t* __restrict__ global_mask) {
  PDLWaitPrimary<PDL>();
  if (threadIdx.x < 16u) global_mask[threadIdx.x] = 0u;
  PDLTriggerSecondary<PDL>();
}

template <bool PDL>
__global__ __launch_bounds__(256) void sm120_moe_predict_prefetch_ids_parallel_kernel(
    const bf16_t* __restrict__ hidden_states,   // [M, H]
    const bf16_t* __restrict__ next_router_w,   // [E, H]
    const float* __restrict__ next_router_bias, // optional [E]
    uint32_t H,
    uint32_t E,
    uint32_t prefetch_k,
    uint32_t* __restrict__ global_mask) {       // [16] (512-bit expert bitmask)
  const uint32_t m = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t num_vec8 = H >> 3;

  __shared__ float s_h[kMaxHidden];
  __shared__ float s_logits[kMaxExperts];
  __shared__ uint32_t s_picked[16];

  PDLWaitPrimary<PDL>();

  const size_t h_off = static_cast<size_t>(m) * H;
  for (uint32_t v = tid; v < num_vec8; v += 256u) {
    const uint4 hv = *reinterpret_cast<const uint4*>(hidden_states + h_off + (v << 3));
    const __nv_bfloat162* bh = reinterpret_cast<const __nv_bfloat162*>(&hv);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 fh = __bfloat1622float2(bh[i]);
      s_h[(v << 3) + 2 * i] = fh.x;
      s_h[(v << 3) + 2 * i + 1] = fh.y;
    }
  }
  __syncthreads();

  for (uint32_t e = warp; e < E; e += 8u) {
    const bf16_t* w_row = next_router_w + static_cast<size_t>(e) * H;
    float acc = 0.0f;
    for (uint32_t v = lane; v < num_vec8; v += 32u) {
      const uint4 wv = *reinterpret_cast<const uint4*>(w_row + (v << 3));
      const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&wv);
      const float4 h0 = *reinterpret_cast<const float4*>(s_h + (v << 3));
      const float4 h1 = *reinterpret_cast<const float4*>(s_h + (v << 3) + 4u);
      float2 fw0 = __bfloat1622float2(bw[0]);
      float2 fw1 = __bfloat1622float2(bw[1]);
      float2 fw2 = __bfloat1622float2(bw[2]);
      float2 fw3 = __bfloat1622float2(bw[3]);
      acc = fmaf(h0.x, fw0.x, acc);
      acc = fmaf(h0.y, fw0.y, acc);
      acc = fmaf(h0.z, fw1.x, acc);
      acc = fmaf(h0.w, fw1.y, acc);
      acc = fmaf(h1.x, fw2.x, acc);
      acc = fmaf(h1.y, fw2.y, acc);
      acc = fmaf(h1.z, fw3.x, acc);
      acc = fmaf(h1.w, fw3.y, acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      acc += __shfl_xor_sync(0xffffffffu, acc, off);
    }
    if (lane == 0u) {
      if (next_router_bias != nullptr) acc += __ldg(next_router_bias + e);
      s_logits[e] = acc;
    }
  }
  __syncthreads();

  if (warp == 0u) {
    if (lane < 16u) s_picked[lane] = 0u;
    __syncwarp();

    for (uint32_t k = 0u; k < prefetch_k; ++k) {
      float best_v = -INFINITY;
      int32_t best_e = static_cast<int32_t>(E);
      int32_t best_valid = 0;
      for (uint32_t e = lane; e < E; e += 32u) {
        if ((s_picked[e >> 5] >> (e & 31u)) & 1u) continue;
        const float raw_v = s_logits[e];
        const float v = isnan(raw_v) ? -INFINITY : raw_v;
        if (!best_valid || v > best_v || (v == best_v && static_cast<int32_t>(e) < best_e)) {
          best_v = v;
          best_e = static_cast<int32_t>(e);
          best_valid = 1;
        }
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        const int32_t oe = __shfl_xor_sync(0xffffffffu, best_e, off);
        const int32_t oval = __shfl_xor_sync(0xffffffffu, best_valid, off);
        if (oval && (!best_valid || ov > best_v || (ov == best_v && oe < best_e))) {
          best_v = ov;
          best_e = oe;
          best_valid = 1;
        }
      }
      if (lane == 0u) {
        if (!best_valid || best_e < 0 || best_e >= static_cast<int32_t>(E)) {
          for (uint32_t fb = 0u; fb < E; ++fb) {
            if (((s_picked[fb >> 5] >> (fb & 31u)) & 1u) == 0u) {
              best_e = static_cast<int32_t>(fb);
              break;
            }
          }
        }
        s_picked[best_e >> 5] |= (1u << (best_e & 31));
      }
      __syncwarp();
    }

    if (lane < 16u && s_picked[lane] != 0u) {
      atomicOr(&global_mask[lane], s_picked[lane]);
    }
  }

  PDLTriggerSecondary<PDL>();
}

template <bool PDL>
__global__ __launch_bounds__(32) void sm120_moe_compact_prefetch_ids_kernel(
    const uint32_t* __restrict__ global_mask,
    uint32_t E,
    uint32_t max_unique_experts,
    int32_t* __restrict__ unique_expert_ids,
    int32_t* __restrict__ num_unique_out) {
  PDLWaitPrimary<PDL>();
  if (threadIdx.x == 0u) {
    uint32_t count = 0u;
    const uint32_t num_words = (E + 31u) >> 5;
    for (uint32_t w = 0u; w < num_words && count < max_unique_experts; ++w) {
      uint32_t bits = global_mask[w];
      while (bits != 0u && count < max_unique_experts) {
        const uint32_t bit = static_cast<uint32_t>(__ffs(static_cast<int>(bits)) - 1);
        const uint32_t e = (w << 5) + bit;
        if (e < E) {
          unique_expert_ids[count++] = static_cast<int32_t>(e);
        }
        bits &= (bits - 1u);
      }
    }
    num_unique_out[0] = static_cast<int32_t>(count);
  }
  PDLTriggerSecondary<PDL>();
}

// Fallback single-CTA predictor used only when caller passes mask_scratch == nullptr
// (e.g. uncached stream inside CUDA graph capture): tiles 4 tokens per next_router_w pass.
template <bool PDL>
__global__ __launch_bounds__(256) void sm120_moe_predict_prefetch_ids_kernel(
    const bf16_t* __restrict__ hidden_states,   // [M, H]
    const bf16_t* __restrict__ next_router_w,   // [E, H]
    const float* __restrict__ next_router_bias, // optional [E]
    uint32_t M,
    uint32_t H,
    uint32_t E,
    uint32_t prefetch_k,
    uint32_t max_unique_experts,
    int32_t* __restrict__ unique_expert_ids,    // [max_unique_experts]
    int32_t* __restrict__ num_unique_out) {     // [1]
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t num_vec8 = H >> 3;

  __shared__ bf16_t s_h2[2][kMaxHidden];  // 32 KiB static SMEM (fits 48 KiB default limit)
  __shared__ float s_logits[2][kMaxExperts];
  __shared__ uint32_t s_mask[16];
  __shared__ uint32_t s_picked[16];

  PDLWaitPrimary<PDL>();

  if (tid < 16u) s_mask[tid] = 0u;
  __syncthreads();

  for (uint32_t m0 = 0u; m0 < M; m0 += 2u) {
    const uint32_t m_cnt = (m0 + 2u <= M) ? 2u : 1u;
    for (uint32_t tm = 0u; tm < m_cnt; ++tm) {
      const size_t h_off = static_cast<size_t>(m0 + tm) * H;
      for (uint32_t v = tid; v < num_vec8; v += 256u) {
        *reinterpret_cast<uint4*>(&s_h2[tm][v << 3]) =
            *reinterpret_cast<const uint4*>(hidden_states + h_off + (v << 3));
      }
    }
    __syncthreads();

    for (uint32_t e = warp; e < E; e += 8u) {
      const bf16_t* w_row = next_router_w + static_cast<size_t>(e) * H;
      float acc0 = 0.0f;
      float acc1 = 0.0f;
      for (uint32_t v = lane; v < num_vec8; v += 32u) {
        const uint4 wv = *reinterpret_cast<const uint4*>(w_row + (v << 3));
        const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const uint4 h0v = *reinterpret_cast<const uint4*>(&s_h2[0][v << 3]);
        const __nv_bfloat162* bh0 = reinterpret_cast<const __nv_bfloat162*>(&h0v);
        uint4 h1v;
        const __nv_bfloat162* bh1 = nullptr;
        if (m_cnt == 2u) {
          h1v = *reinterpret_cast<const uint4*>(&s_h2[1][v << 3]);
          bh1 = reinterpret_cast<const __nv_bfloat162*>(&h1v);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 fw = __bfloat1622float2(bw[i]);
          const float2 fh0 = __bfloat1622float2(bh0[i]);
          acc0 = fmaf(fh0.x, fw.x, acc0);
          acc0 = fmaf(fh0.y, fw.y, acc0);
          if (m_cnt == 2u) {
            const float2 fh1 = __bfloat1622float2(bh1[i]);
            acc1 = fmaf(fh1.x, fw.x, acc1);
            acc1 = fmaf(fh1.y, fw.y, acc1);
          }
        }
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, off);
        if (m_cnt == 2u) acc1 += __shfl_xor_sync(0xffffffffu, acc1, off);
      }
      if (lane == 0u) {
        const float bval = (next_router_bias != nullptr) ? __ldg(next_router_bias + e) : 0.0f;
        s_logits[0][e] = acc0 + bval;
        if (m_cnt == 2u) s_logits[1][e] = acc1 + bval;
      }
    }
    __syncthreads();

    if (warp == 0u) {
      for (uint32_t tm = 0u; tm < m_cnt; ++tm) {
        if (lane < 16u) s_picked[lane] = 0u;
        __syncwarp();
        for (uint32_t k = 0u; k < prefetch_k; ++k) {
          float best_v = -INFINITY;
          int32_t best_e = static_cast<int32_t>(E);
          int32_t best_valid = 0;
          for (uint32_t e = lane; e < E; e += 32u) {
            if ((s_picked[e >> 5] >> (e & 31u)) & 1u) continue;
            const float raw_v = s_logits[tm][e];
            const float v = isnan(raw_v) ? -INFINITY : raw_v;
            if (!best_valid || v > best_v || (v == best_v && static_cast<int32_t>(e) < best_e)) {
              best_v = v;
              best_e = static_cast<int32_t>(e);
              best_valid = 1;
            }
          }
          #pragma unroll
          for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            const int32_t oe = __shfl_xor_sync(0xffffffffu, best_e, off);
            const int32_t oval = __shfl_xor_sync(0xffffffffu, best_valid, off);
            if (oval && (!best_valid || ov > best_v || (ov == best_v && oe < best_e))) {
              best_v = ov;
              best_e = oe;
              best_valid = 1;
            }
          }
          if (lane == 0u) {
            if (!best_valid || best_e < 0 || best_e >= static_cast<int32_t>(E)) {
              for (uint32_t fb = 0u; fb < E; ++fb) {
                if (((s_picked[fb >> 5] >> (fb & 31u)) & 1u) == 0u) {
                  best_e = static_cast<int32_t>(fb);
                  break;
                }
              }
            }
            s_picked[best_e >> 5] |= (1u << (best_e & 31));
            s_mask[best_e >> 5] |= (1u << (best_e & 31));
          }
          __syncwarp();
        }
      }
    }
    __syncthreads();
  }

  if (tid == 0u) {
    uint32_t count = 0u;
    for (uint32_t e = 0u; e < E && count < max_unique_experts; ++e) {
      if ((s_mask[e >> 5] >> (e & 31u)) & 1u) {
        unique_expert_ids[count++] = static_cast<int32_t>(e);
      }
    }
    num_unique_out[0] = static_cast<int32_t>(count);
  }

  PDLTriggerSecondary<PDL>();
}

template <bool PDL>
__global__ __launch_bounds__(128) void sm120_moe_tma_prefetch_l2_kernel(
    const uint8_t* __restrict__ expert_weights_base,
    const int32_t* __restrict__ expert_ids,     // [num_slots]
    const int32_t* __restrict__ num_active_ptr, // optional [1] device count (nullptr => use gridDim.x)
    uint32_t E,
    uint64_t expert_stride_bytes,
    uint64_t prefetch_bytes_per_expert,
    uint64_t max_total_bytes) {
  const uint32_t slot = blockIdx.x;
  const uint32_t warp = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  constexpr uint32_t kNumWarps = 4u;
  constexpr uint32_t kChunkBytes = 4096u;  // 4 KB TMA L2 bulk prefetch chunks (16B-aligned)

  PDLWaitPrimary<PDL>();

  const uint32_t active = (num_active_ptr != nullptr)
                              ? static_cast<uint32_t>(max(0, num_active_ptr[0]))
                              : gridDim.x;
  if (slot >= active) {
    PDLTriggerSecondary<PDL>();
    return;
  }

  const int32_t e = expert_ids[slot];
  if (e < 0 || static_cast<uint32_t>(e) >= E) {
    PDLTriggerSecondary<PDL>();
    return;
  }

  // Bound per-expert prefetch so total L2 footprint never exceeds max_total_bytes.
  const uint64_t budget_per_expert = (active > 0u) ? (max_total_bytes / active) : 0ull;
  uint64_t bytes = prefetch_bytes_per_expert < budget_per_expert
                       ? prefetch_bytes_per_expert
                       : budget_per_expert;
  bytes &= ~uint64_t(15);  // 16-byte multiple required by cp.async.bulk.prefetch.L2.global

  const uint8_t* base = expert_weights_base + static_cast<uint64_t>(e) * expert_stride_bytes;
  if (lane == 0u && (reinterpret_cast<uintptr_t>(base) & 15u) == 0u) {
    for (uint64_t off = static_cast<uint64_t>(warp) * kChunkBytes;
         off < bytes;
         off += static_cast<uint64_t>(kNumWarps) * kChunkBytes) {
      const uint64_t rem = bytes - off;
      const uint32_t sz = (rem < kChunkBytes) ? static_cast<uint32_t>(rem) : kChunkBytes;
      tma_prefetch_l2_chunk(base + off, sz);
    }
  }

  PDLTriggerSecondary<PDL>();
}

// ============================================================================
// Pure CUDA Host Launchers
// ============================================================================
inline cudaError_t launch_moe_router_topk_shared_permute_quant(
    const bf16_t* hidden_states,
    const bf16_t* router_w,
    const float* router_bias,
    const float* correction_bias,
    const bf16_t* shared_gate_w,
    float shared_gate_scale,
    float routed_scaling_factor,
    const float* nvfp4_scale_inv_ptr,
    int scoring_mode,
    bool renormalize,
    int quant_mode,
    uint32_t M,
    uint32_t H,
    uint32_t E,
    uint32_t top_k,
    uint32_t num_shared_append,
    int32_t* topk_ids,
    float* topk_weights,
    float* shared_gate_out,
    int32_t* expert_counts,
    int32_t* expert_offsets,
    int32_t* sorted_token_ids,
    float* sorted_weights,
    int32_t* inv_perm,
    uint8_t* out_quant_bytes,
    void* out_quant_scales,
    cudaStream_t stream) {
  const uint32_t M_pad = (M + 3u) & ~3u;
  const uint32_t E_total = E + num_shared_append;
  const uint32_t K_eff = top_k + num_shared_append;
  const uint32_t total_slots = M * K_eff;

  // Stage 0: Zero expert_counts on GPU (CUDA-graph safe).
  cudaError_t err = launch_kernel_pdl(
      dim3(1), dim3(256), stream, true,
      sm120_moe_zero_counts_kernel<true>,
      expert_counts, E_total);
  if (err != cudaSuccess) return err;

  // Stage 1: Fused router + shared gate + TopK + local slot + optional quant.
  auto launch_stage1 = [&]<int SMODE, bool REN, int QMODE>() -> cudaError_t {
    return launch_kernel_pdl(
        dim3(M), dim3(256), stream, true,
        sm120_moe_router_topk_quant_stage1_kernel<SMODE, REN, QMODE, true>,
        hidden_states, router_w, router_bias, correction_bias, shared_gate_w,
        shared_gate_scale, routed_scaling_factor, nvfp4_scale_inv_ptr,
        M, M_pad, H, E, top_k, num_shared_append,
        topk_ids, topk_weights, shared_gate_out, expert_counts, inv_perm,
        out_quant_bytes, out_quant_scales);
  };
  auto dispatch_q = [&]<int SMODE, bool REN>() -> cudaError_t {
    if (quant_mode == 1) return launch_stage1.template operator()<SMODE, REN, 1>();
    if (quant_mode == 2) return launch_stage1.template operator()<SMODE, REN, 2>();
    if (quant_mode == 3) return launch_stage1.template operator()<SMODE, REN, 3>();
    return launch_stage1.template operator()<SMODE, REN, 0>();
  };
  auto dispatch_ren = [&]<int SMODE>() -> cudaError_t {
    return renormalize ? dispatch_q.template operator()<SMODE, true>()
                       : dispatch_q.template operator()<SMODE, false>();
  };
  err = (scoring_mode == 1) ? dispatch_ren.template operator()<1>()
                            : dispatch_ren.template operator()<0>();
  if (err != cudaSuccess) return err;

  // Stage 2: Exclusive prefix sum -> expert_offsets [E_total + 1].
  err = launch_kernel_pdl(
      dim3(1), dim3(512), stream, true,
      sm120_moe_prefix_sum_kernel<true>,
      static_cast<const int32_t*>(expert_counts), expert_offsets, E_total);
  if (err != cudaSuccess) return err;

  // Stage 3: Scatter global sorted_token_ids, sorted_weights, inv_perm.
  return launch_kernel_pdl(
      dim3((total_slots + 255u) / 256u), dim3(256), stream, true,
      sm120_moe_scatter_perm_kernel<true>,
      static_cast<const int32_t*>(topk_ids),
      static_cast<const float*>(topk_weights),
      static_cast<const int32_t*>(expert_offsets),
      inv_perm, sorted_token_ids, sorted_weights, total_slots, K_eff);
}

inline cudaError_t launch_moe_finalize_shared_res_norm(
    const bf16_t* routed_out,
    const int32_t* inv_perm,
    const float* topk_weights,
    const bf16_t* shared_out,
    const float* shared_gate,
    const bf16_t* residual,
    const bf16_t* norm_w,
    float eps,
    uint32_t M,
    uint32_t H,
    uint32_t K_eff,
    bf16_t* residual_out,
    bf16_t* out,
    cudaStream_t stream) {
  const float inv_h = 1.0f / static_cast<float>(H);
  const bool h_perm = (inv_perm != nullptr);
  const bool h_w = (topk_weights != nullptr);
  const bool h_sh = (shared_out != nullptr);
  const bool h_res = (residual != nullptr);
  const bool h_norm = (norm_w != nullptr);

  auto launch_all = [&]<bool HP, bool HW, bool HS, bool HR, bool HN>() -> cudaError_t {
    return launch_kernel_pdl(
        dim3(M), dim3(512), stream, true,
        sm120_moe_finalize_shared_res_norm_kernel<HP, HW, HS, HR, HN, true>,
        routed_out, inv_perm, topk_weights, shared_out, shared_gate,
        residual, norm_w, eps, inv_h, H, K_eff, residual_out, out);
  };
  auto d_norm = [&]<bool HP, bool HW, bool HS, bool HR>() -> cudaError_t {
    return h_norm ? launch_all.template operator()<HP, HW, HS, HR, true>()
                  : launch_all.template operator()<HP, HW, HS, HR, false>();
  };
  auto d_res = [&]<bool HP, bool HW, bool HS>() -> cudaError_t {
    return h_res ? d_norm.template operator()<HP, HW, HS, true>()
                 : d_norm.template operator()<HP, HW, HS, false>();
  };
  auto d_sh = [&]<bool HP, bool HW>() -> cudaError_t {
    return h_sh ? d_res.template operator()<HP, HW, true>()
                : d_res.template operator()<HP, HW, false>();
  };
  auto d_w = [&]<bool HP>() -> cudaError_t {
    return h_w ? d_sh.template operator()<HP, true>()
               : d_sh.template operator()<HP, false>();
  };
  return h_perm ? d_w.template operator()<true>() : d_w.template operator()<false>();
}

inline cudaError_t launch_moe_prefetch_experts_l2(
    const bf16_t* hidden_states,      // nullptr => direct expert_ids mode
    const bf16_t* next_router_w,      // nullptr => direct expert_ids mode
    const float* next_router_bias,
    const uint8_t* expert_weights_base,
    int32_t* expert_ids_buf,          // input (direct mode) or scratch [max_unique] (predicted mode)
    int32_t* num_unique_scratch,      // [1] scratch for predicted mode (nullptr => direct mode)
    uint32_t M,
    uint32_t H,
    uint32_t E,
    uint32_t prefetch_k,
    uint32_t max_unique_experts,
    uint64_t expert_stride_bytes,
    uint64_t prefetch_bytes_per_expert,
    uint64_t max_total_bytes,
    cudaStream_t stream,
    uint32_t* mask_scratch = nullptr) {
  if (hidden_states != nullptr && next_router_w != nullptr) {
    cudaError_t err;
    if (mask_scratch != nullptr) {
      err = launch_kernel_pdl(
          dim3(1), dim3(32), stream, true,
          sm120_moe_zero_prefetch_mask_kernel<true>,
          mask_scratch);
      if (err != cudaSuccess) return err;
      err = launch_kernel_pdl(
          dim3(M), dim3(256), stream, true,
          sm120_moe_predict_prefetch_ids_parallel_kernel<true>,
          hidden_states, next_router_w, next_router_bias,
          H, E, prefetch_k, mask_scratch);
      if (err != cudaSuccess) return err;
      err = launch_kernel_pdl(
          dim3(1), dim3(32), stream, true,
          sm120_moe_compact_prefetch_ids_kernel<true>,
          static_cast<const uint32_t*>(mask_scratch),
          E, max_unique_experts, expert_ids_buf, num_unique_scratch);
      if (err != cudaSuccess) return err;
    } else {
      err = launch_kernel_pdl(
          dim3(1), dim3(256), stream, true,
          sm120_moe_predict_prefetch_ids_kernel<true>,
          hidden_states, next_router_w, next_router_bias,
          M, H, E, prefetch_k, max_unique_experts,
          expert_ids_buf, num_unique_scratch);
      if (err != cudaSuccess) return err;
    }
    return launch_kernel_pdl(
        dim3(max_unique_experts), dim3(128), stream, true,
        sm120_moe_tma_prefetch_l2_kernel<true>,
        expert_weights_base,
        static_cast<const int32_t*>(expert_ids_buf),
        static_cast<const int32_t*>(num_unique_scratch),
        E, expert_stride_bytes, prefetch_bytes_per_expert, max_total_bytes);
  }
  return launch_kernel_pdl(
      dim3(max_unique_experts), dim3(128), stream, true,
      sm120_moe_tma_prefetch_l2_kernel<true>,
      expert_weights_base,
      static_cast<const int32_t*>(expert_ids_buf),
      static_cast<const int32_t*>(nullptr),
      E, expert_stride_bytes, prefetch_bytes_per_expert, max_total_bytes);
}

inline void init_carveouts() {
  warm_sm_counts();
}

}  // namespace moe_glue
}  // namespace blackwell_nvfp4
