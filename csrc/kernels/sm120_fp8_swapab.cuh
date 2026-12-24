#pragma once
// Native SM120a (Blackwell RTX PRO 6000 / RTX 5090) W8A8 FP8 E4M3 Swap-AB + Split-K
// GEMM, Fused RMSNorm (+ Residual) -> FP8 Quantize, and Fused GateUp + SwiGLU -> FP8
// Quantize kernels.
//
// Key SM120a Microarchitecture Features:
//   1. Uses Blackwell's 2x FP8 Tensor Core path:
//        mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X
//          .m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0
//      with zero software dequantization ALU (unlocks full 778 TFLOPS 600 W /
//      538 TFLOPS 300 W SM120a FP8 ceiling).
//   2. Supports three real-world FP8 quantization layouts:
//      - Per-tensor / per-token dynamic FP8 (act_scale [M] or [1], w_scale [1] or [N])
//      - Block-scaled 1x128 x 128x128 FP8 (DeepSeek-V3, Qwen4-35B-A3B-FP8, Cascade-3-FP8)
//      - Native OCP MXFP8 (block-32 ue8m0 scale factors routed directly into MMA ports)
//   3. L2::evict_first streaming cache policy on single-use weights, conflict-free
//      XOR SMEM swizzling, runtime get_sm_count() wave-exact Split-K, and full PDL.
//   4. Pure CUDA/PTX header: zero PyTorch, SGLang, or TVM-FFI dependencies.

#include "../common/sm120_common.cuh"

#include <cstddef>
#include <cstdint>

namespace blackwell_nvfp4 {
namespace fp8 {

__device__ __forceinline__ float rcp_approx(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float fast_silu_mul(float g, float u) {
  float e;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(-g * 1.4426950408889634f));
  return (g * u) * rcp_approx(1.0f + e);
}

__device__ __forceinline__ uint64_t make_evict_first_policy() {
  uint64_t policy;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(policy));
  return policy;
}

__device__ __forceinline__ void cp_async_16B_evict_first(
    uint32_t smem_addr, const void* gmem_ptr, uint64_t policy) {
  asm volatile(
      "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
      :: "r"(smem_addr), "l"(gmem_ptr), "l"(policy)
      : "memory");
}

__device__ __forceinline__ void cp_async_16B_pred_zero(
    uint32_t smem_addr, const void* gmem_ptr, uint32_t src_bytes) {
  asm volatile(
      "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
      :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes)
      : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(smem_addr));
}

__device__ __forceinline__ void ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, uint32_t smem_addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
      : "=r"(r0), "=r"(r1)
      : "r"(smem_addr));
}

__device__ __forceinline__ uint32_t swizzle_128B(uint32_t row, uint32_t col16) {
  return (row << 7) + ((col16 ^ (row & 7u)) << 4);
}

__device__ __forceinline__ uint32_t swizzle_64B(uint32_t row, uint32_t col16) {
  return (row << 6) + ((col16 ^ (row & 3u)) << 4);
}

// 2x SM120a FP8 MMA: mxf8f6f4.block_scale.scale_vec::1X with ue8m0 scale ports.
// Pass sfa = 0x7fu, sfb = 0x7fu for unit-scaled FP8 (per-tensor or 1x128/128x128),
// or live block-32 ue8m0 exponents for OCP MXFP8.
__device__ __forceinline__ void mma_mxf8_m16n8k32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa_ue8m0 = 0x7fu,
    uint32_t sfb_ue8m0 = 0x7fu) {
  constexpr uint16_t bid = 0u;
  constexpr uint16_t tid = 0u;
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0, %1, %2, %3}, "
      "{%4, %5, %6, %7}, "
      "{%8, %9}, "
      "{%0, %1, %2, %3}, "
      "{%10}, {%11, %12}, "
      "{%13}, {%14, %15};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "r"(sfa_ue8m0), "h"(bid), "h"(tid),
        "r"(sfb_ue8m0), "h"(bid), "h"(tid));
}

__device__ __forceinline__ void mma_mxf8_m16n8k32_zero(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa_ue8m0 = 0x7fu,
    uint32_t sfb_ue8m0 = 0x7fu) {
  const float z = 0.0f;
  constexpr uint16_t bid = 0u;
  constexpr uint16_t tid = 0u;
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0, %1, %2, %3}, "
      "{%4, %5, %6, %7}, "
      "{%8, %9}, "
      "{%10, %10, %10, %10}, "
      "{%11}, {%12, %13}, "
      "{%14}, {%15, %16};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1), "f"(z),
        "r"(sfa_ue8m0), "h"(bid), "h"(tid),
        "r"(sfb_ue8m0), "h"(bid), "h"(tid));
}

__device__ __forceinline__ uint32_t cvt_f32x4_to_e4m3x4(float v0, float v1, float v2, float v3) {
  uint16_t q01, q23;
  uint32_t packed;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(q01) : "f"(v1), "f"(v0));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(q23) : "f"(v3), "f"(v2));
  asm("mov.b32 %0, {%1, %2};\n" : "=r"(packed) : "h"(q01), "h"(q23));
  return packed;
}

// ============================================================================
// Kernel 0: Fused (Optional Residual Add) + RMSNorm -> FP8 E4M3 Quantize
//
// Supports:
//   - BLOCK128_SCALE == false: per-token dynamic FP8 scale (out_scale [M]) or
//     static scale_inv_ptr != nullptr (writes 1.0/scale_inv or skips scale).
//   - BLOCK128_SCALE == true: 1x128 dynamic FP8 scales in K-major [K/128, M_pad].
// ============================================================================
template <bool HAS_RESIDUAL, bool BLOCK128_SCALE, bool PDL>
__global__ __launch_bounds__(512) void sm120_fp8_rmsnorm_quant_kernel(
    const bf16_t* __restrict__ x,
    const bf16_t* __restrict__ residual,  // nullptr if !HAS_RESIDUAL
    const bf16_t* __restrict__ norm_w,
    const float* __restrict__ static_scale_inv_ptr,  // optional static 1/scale
    float eps,
    float inv_h,
    uint32_t M,
    uint32_t M_pad,
    uint32_t H,
    bf16_t* __restrict__ residual_out,    // optional updated residual (nullptr ok)
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_scale) {
  const uint32_t m = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t num_vec8 = H >> 3;  // 8 BF16 (16B) per step

  __shared__ float warp_sums[16];
  __shared__ float warp_amax[16];
  __shared__ float s_normed[8192];  // H <= 8192 -> 32 KiB SMEM

  // Hoist static scale read ahead of PDL wait.
  const float static_inv_s = (static_scale_inv_ptr != nullptr) ? __ldg(static_scale_inv_ptr) : 0.0f;

  PDLWaitPrimary<PDL>();

  float sum_sq = 0.0f;
  const size_t row_off = static_cast<size_t>(m) * H;
  for (uint32_t v = tid; v < num_vec8; v += 512u) {
    const uint4 xv = *reinterpret_cast<const uint4*>(x + row_off + (v << 3));
    const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&xv);
    uint4 rv;
    const __nv_bfloat162* br = nullptr;
    if constexpr (HAS_RESIDUAL) {
      rv = *reinterpret_cast<const uint4*>(residual + row_off + (v << 3));
      br = reinterpret_cast<const __nv_bfloat162*>(&rv);
    }
    uint4 res_pack;
    __nv_bfloat162* bo = reinterpret_cast<__nv_bfloat162*>(&res_pack);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 fx = __bfloat1622float2(bx[i]);
      if constexpr (HAS_RESIDUAL) {
        float2 fr = __bfloat1622float2(br[i]);
        fx.x += fr.x;
        fx.y += fr.y;
        bo[i] = __floats2bfloat162_rn(fx.x, fx.y);
      }
      sum_sq += fx.x * fx.x + fx.y * fx.y;
      s_normed[(v << 3) + 2 * i] = fx.x;
      s_normed[(v << 3) + 2 * i + 1] = fx.y;
    }
    if constexpr (HAS_RESIDUAL) {
      if (residual_out != nullptr) {
        // Standard fused-add-norm behavior: residual_out stores BF16-rounded sum while
        // RMSNorm below normalizes the full-precision FP32 sum (<= 1 ULP vs sequential).
        *reinterpret_cast<uint4*>(residual_out + row_off + (v << 3)) = res_pack;
      }
    }
  }

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
  }
  if (lane == 0) warp_sums[warp] = sum_sq;
  __syncthreads();

  if (warp == 0) {
    float ws = (lane < 16u) ? warp_sums[lane] : 0.0f;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      ws += __shfl_xor_sync(0xffffffffu, ws, off);
    }
    if (lane == 0) {
      warp_sums[0] = rsqrtf(ws * inv_h + eps);
    }
  }
  __syncthreads();

  const float inv_rms = warp_sums[0];

  if constexpr (BLOCK128_SCALE) {
    // Each warp handles one or more 128-element K-blocks (4 elements per lane).
    const uint32_t num_k128 = H >> 7;
    PDLTriggerSecondary<PDL>();
    for (uint32_t k128 = warp; k128 < num_k128; k128 += 16u) {
      const uint32_t base_col = (k128 << 7) + (lane << 2);
      const uint2 wraw = *reinterpret_cast<const uint2*>(norm_w + base_col);
      const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&wraw);
      float2 fw0 = __bfloat1622float2(bw[0]);
      float2 fw1 = __bfloat1622float2(bw[1]);

      float v0 = (s_normed[base_col + 0] * inv_rms) * fw0.x;
      float v1 = (s_normed[base_col + 1] * inv_rms) * fw0.y;
      float v2 = (s_normed[base_col + 2] * inv_rms) * fw1.x;
      float v3 = (s_normed[base_col + 3] * inv_rms) * fw1.y;

      float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
      }
      const bool valid = (amax >= 1.0e-30f);
      const float scale = valid ? (amax * (1.0f / 448.0f)) : 0.0f;
      const float inv_scale = valid ? (448.0f * rcp_approx(amax)) : 0.0f;

      const uint32_t packed = cvt_f32x4_to_e4m3x4(
          v0 * inv_scale, v1 * inv_scale, v2 * inv_scale, v3 * inv_scale);
      *reinterpret_cast<uint32_t*>(out_fp8 + row_off + base_col) = packed;
      if (lane == 0) {
        float* s_row = out_scale + static_cast<size_t>(k128) * M_pad;
        s_row[m] = scale;
        if (m + 1u == M) {
          for (uint32_t pm = M; pm < M_pad; ++pm) {
            s_row[pm] = 0.0f;
          }
        }
      }
    }
  } else {
    // Per-token dynamic scale (or static scale_inv).
    float local_amax = 0.0f;
    for (uint32_t v = tid; v < num_vec8; v += 512u) {
      const uint32_t col = v << 3;
      const uint4 wv = *reinterpret_cast<const uint4*>(norm_w + col);
      const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&wv);
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        float2 fw = __bfloat1622float2(bw[i]);
        float y0 = (s_normed[col + 2 * i] * inv_rms) * fw.x;
        float y1 = (s_normed[col + 2 * i + 1] * inv_rms) * fw.y;
        s_normed[col + 2 * i] = y0;
        s_normed[col + 2 * i + 1] = y1;
        local_amax = fmaxf(local_amax, fmaxf(fabsf(y0), fabsf(y1)));
      }
    }

    float inv_scale = static_inv_s;
    if (static_scale_inv_ptr == nullptr) {
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        local_amax = fmaxf(local_amax, __shfl_xor_sync(0xffffffffu, local_amax, off));
      }
      if (lane == 0) warp_amax[warp] = local_amax;
      __syncthreads();
      if (warp == 0) {
        float wa = (lane < 16u) ? warp_amax[lane] : 0.0f;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
          wa = fmaxf(wa, __shfl_xor_sync(0xffffffffu, wa, off));
        }
        if (lane == 0) {
          const bool valid = (wa >= 1.0e-30f);
          out_scale[m] = valid ? (wa * (1.0f / 448.0f)) : 0.0f;
          warp_amax[0] = valid ? (448.0f * rcp_approx(wa)) : 0.0f;
        }
      }
      __syncthreads();
      inv_scale = warp_amax[0];
    } else if (tid == 0 && out_scale != nullptr) {
      out_scale[m] = (static_inv_s > 0.0f) ? (1.0f / static_inv_s) : 0.0f;
    }

    PDLTriggerSecondary<PDL>();

    for (uint32_t v = tid; v < num_vec8; v += 512u) {
      const uint32_t col = v << 3;
      uint32_t p0 = cvt_f32x4_to_e4m3x4(
          s_normed[col + 0] * inv_scale,
          s_normed[col + 1] * inv_scale,
          s_normed[col + 2] * inv_scale,
          s_normed[col + 3] * inv_scale);
      uint32_t p1 = cvt_f32x4_to_e4m3x4(
          s_normed[col + 4] * inv_scale,
          s_normed[col + 5] * inv_scale,
          s_normed[col + 6] * inv_scale,
          s_normed[col + 7] * inv_scale);
      *reinterpret_cast<uint2*>(out_fp8 + row_off + col) = make_uint2(p0, p1);
    }
  }
}

// ============================================================================
// Kernel 1: Native 2x FP8 Swap-AB + Split-K GEMM (1 <= M <= 64, N % 64 == 0, K % 128 == 0)
//
// SCALE_MODE:
//   0 = Per-token act_scale [M] * per-tensor (w_scale_stride == 0) or per-channel w_scale [N]
//   1 = Block-scaled 1x128 act_scale [K/128, M_pad] * 128x128 w_scale [N/128, K/128]
//   2 = Native OCP MXFP8: block-32 ue8m0 scales act_sf [M, K/32], w_sf [N, K/32]
// ============================================================================
template <uint32_t NT, uint32_t SPLIT_K, int SCALE_MODE, bool PDL>
__global__ __launch_bounds__(128, 3) void sm120_fp8_swapab_gemm_kernel(
    const uint8_t* __restrict__ act_fp8,
    const void* __restrict__ act_scale,
    const uint8_t* __restrict__ w_fp8,
    const void* __restrict__ w_scale,
    uint32_t w_scale_is_per_channel,
    float* __restrict__ partials,
    bf16_t* __restrict__ out_bf16,
    uint32_t M,
    uint32_t M_pad,
    uint32_t N,
    uint32_t K) {
  static_assert(NT == 1 || NT == 2 || NT == 4 || NT == 8);
  constexpr uint32_t BK = 128u;
  constexpr uint32_t M_TILE = NT * 8u;

  union SmemLayout {
    struct {
      alignas(16) uint8_t sW[2][64 * BK];
      alignas(16) uint8_t sB[2][M_TILE * BK];
      alignas(16) uint8_t sSFA[SCALE_MODE == 2 ? 2 : 1][SCALE_MODE == 2 ? 64 : 1][4];
      alignas(16) uint8_t sSFB[SCALE_MODE == 2 ? 2 : 1][SCALE_MODE == 2 ? M_TILE : 1][4];
    } main;
    alignas(16) float epi[M_TILE][64];
  };
  __shared__ SmemLayout smem;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t g = lane >> 2;
  const uint32_t t = lane & 3u;

  const uint32_t n0 = blockIdx.x << 6;
  const uint32_t num_k128 = K >> 7;
  const uint32_t sk = (SPLIT_K > 1u) ? blockIdx.y : 0u;
  const uint32_t base_st = num_k128 / SPLIT_K;
  const uint32_t rem_st = num_k128 % SPLIT_K;
  const uint32_t st_begin = sk * base_st + (sk < rem_st ? sk : rem_st);
  const uint32_t st_count = base_st + (sk < rem_st ? 1u : 0u);

  const uint64_t evict_first = make_evict_first_policy();
  const uint32_t ld_row = tid >> 3;  // 0..15
  const uint32_t ld_col16 = tid & 7u;
  const uint8_t* gW_base = w_fp8 + static_cast<size_t>(n0 + ld_row) * K + (ld_col16 << 4);

  auto issue_weights = [&](uint32_t k128, uint32_t buf) {
    const size_t k_off = static_cast<size_t>(k128) << 7;
    const uint32_t sW_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem.main.sW[buf]));
    #pragma unroll
    for (uint32_t pass = 0; pass < 4u; ++pass) {
      const uint32_t r = (pass << 4) + ld_row;
      cp_async_16B_evict_first(
          sW_base + swizzle_128B(r, ld_col16),
          gW_base + static_cast<size_t>(pass << 4) * K + k_off,
          evict_first);
    }
    if constexpr (SCALE_MODE == 2) {
      if (tid < 64u) {
        const uint8_t* wsf_u8 = static_cast<const uint8_t*>(w_scale);
        const uint32_t k_sf_stride = K >> 5;
        *reinterpret_cast<uint32_t*>(&smem.main.sSFA[buf][tid][0]) =
            *reinterpret_cast<const uint32_t*>(
                wsf_u8 + static_cast<size_t>(n0 + tid) * k_sf_stride + (static_cast<size_t>(k128) << 2));
      }
    }
  };

  auto issue_acts_and_commit = [&](uint32_t k128, uint32_t buf) {
    const size_t k_off = static_cast<size_t>(k128) << 7;
    const uint32_t sB_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem.main.sB[buf]));
    #pragma unroll
    for (uint32_t r_pass = 0; r_pass < M_TILE; r_pass += 16u) {
      const uint32_t tok = r_pass + ld_row;
      if (tok < M_TILE) {
        const uint32_t bytes = (tok < M) ? 16u : 0u;
        const uint8_t* src = act_fp8 + static_cast<size_t>(bytes ? tok : 0u) * K + k_off + (ld_col16 << 4);
        cp_async_16B_pred_zero(sB_base + swizzle_128B(tok, ld_col16), src, bytes);
      }
    }
    if constexpr (SCALE_MODE == 2) {
      if (tid < M_TILE) {
        const uint8_t* asf_u8 = static_cast<const uint8_t*>(act_scale);
        const uint32_t k_sf_stride = K >> 5;
        uint32_t v = 0x7f7f7f7fu;
        if (tid < M) {
          v = *reinterpret_cast<const uint32_t*>(
              asf_u8 + static_cast<size_t>(tid) * k_sf_stride + (static_cast<size_t>(k128) << 2));
        }
        *reinterpret_cast<uint32_t*>(&smem.main.sSFB[buf][tid][0]) = v;
      }
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  if (st_count > 0u) {
    issue_weights(st_begin, 0u);
  }
  PDLWaitPrimary<PDL>();
  if (st_count > 0u) {
    issue_acts_and_commit(st_begin, 0u);
  }

  const uint32_t a_row = (warp << 4) + (lane & 15u);
  const uint32_t a_col_hi = lane >> 4;
  const uint32_t b_tok_in8 = lane & 7u;
  const uint32_t b_col_hi = (lane >> 3) & 1u;
  const uint32_t sfa_row = (warp << 4) + g + ((lane & 1u) << 3);

  float acc[NT][4];
  #pragma unroll
  for (uint32_t nt = 0; nt < NT; ++nt) {
    #pragma unroll
    for (uint32_t j = 0; j < 4; ++j) acc[nt][j] = 0.0f;
  }

  #pragma unroll 1
  for (uint32_t it = 0; it < st_count; ++it) {
    const uint32_t k128 = st_begin + it;
    const uint32_t buf = it & 1u;
    if (it + 1u < st_count) {
      issue_weights(k128 + 1u, buf ^ 1u);
      issue_acts_and_commit(k128 + 1u, buf ^ 1u);
      asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __syncthreads();

    const uint32_t sW_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem.main.sW[buf]));
    const uint32_t sB_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem.main.sB[buf]));

    if constexpr (SCALE_MODE == 1) {
      float tile_d[NT][4];
      #pragma unroll
      for (uint32_t ik = 0; ik < 4u; ++ik) {
        uint32_t a0, a1, a2, a3;
        ldmatrix_x4(a0, a1, a2, a3, sW_base + swizzle_128B(a_row, (ik << 1) + a_col_hi));
        const uint32_t b_col16 = (ik << 1) + b_col_hi;
        #pragma unroll
        for (uint32_t nt = 0; nt < NT; ++nt) {
          uint32_t b0, b1;
          ldmatrix_x2(b0, b1, sB_base + swizzle_128B((nt << 3) + b_tok_in8, b_col16));
          if (ik == 0u) {
            mma_mxf8_m16n8k32_zero(
                tile_d[nt][0], tile_d[nt][1], tile_d[nt][2], tile_d[nt][3],
                a0, a1, a2, a3, b0, b1);
          } else {
            mma_mxf8_m16n8k32(
                tile_d[nt][0], tile_d[nt][1], tile_d[nt][2], tile_d[nt][3],
                a0, a1, a2, a3, b0, b1);
          }
        }
      }
      const float* ws_f32 = static_cast<const float*>(w_scale);
      const float* as_f32 = static_cast<const float*>(act_scale);
      const float ws = __ldg(ws_f32 + static_cast<size_t>(n0 >> 7) * num_k128 + k128);
      const float* as_row = as_f32 + static_cast<size_t>(k128) * M_pad;
      #pragma unroll
      for (uint32_t nt = 0; nt < NT; ++nt) {
        const uint32_t tok0 = (nt << 3) + (t << 1);
        const uint32_t tok1 = tok0 + 1u;
        const float s0 = (tok0 < M) ? (__ldg(as_row + tok0) * ws) : 0.0f;
        const float s1 = (tok1 < M) ? (__ldg(as_row + tok1) * ws) : 0.0f;
        acc[nt][0] = fmaf(tile_d[nt][0], s0, acc[nt][0]);
        acc[nt][1] = fmaf(tile_d[nt][1], s1, acc[nt][1]);
        acc[nt][2] = fmaf(tile_d[nt][2], s0, acc[nt][2]);
        acc[nt][3] = fmaf(tile_d[nt][3], s1, acc[nt][3]);
      }
    } else {
      #pragma unroll
      for (uint32_t ik = 0; ik < 4u; ++ik) {
        uint32_t a0, a1, a2, a3;
        ldmatrix_x4(a0, a1, a2, a3, sW_base + swizzle_128B(a_row, (ik << 1) + a_col_hi));
        uint32_t sfa = 0x7fu;
        if constexpr (SCALE_MODE == 2) {
          sfa = static_cast<uint32_t>(smem.main.sSFA[buf][sfa_row][ik]);
        }
        const uint32_t b_col16 = (ik << 1) + b_col_hi;
        #pragma unroll
        for (uint32_t nt = 0; nt < NT; ++nt) {
          uint32_t b0, b1;
          ldmatrix_x2(b0, b1, sB_base + swizzle_128B((nt << 3) + b_tok_in8, b_col16));
          uint32_t sfb = 0x7fu;
          if constexpr (SCALE_MODE == 2) {
            sfb = static_cast<uint32_t>(smem.main.sSFB[buf][(nt << 3) + g][ik]);
          }
          mma_mxf8_m16n8k32(
              acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
              a0, a1, a2, a3, b0, b1, sfa, sfb);
        }
      }
    }
    __syncthreads();
  }

  PDLTriggerSecondary<PDL>();

  // Stage registers into SMEM to emit 100% coalesced vectorized global stores (float4 / uint2).
  const uint32_t local_col0 = (warp << 4) + g;
  const uint32_t local_col8 = local_col0 + 8u;
  #pragma unroll
  for (uint32_t nt = 0; nt < NT; ++nt) {
    const uint32_t tok0 = (nt << 3) + (t << 1);
    const uint32_t tok1 = tok0 + 1u;
    if (tok0 < M) {
      smem.epi[tok0][local_col0] = acc[nt][0];
      smem.epi[tok0][local_col8] = acc[nt][2];
    }
    if (tok1 < M) {
      smem.epi[tok1][local_col0] = acc[nt][1];
      smem.epi[tok1][local_col8] = acc[nt][3];
    }
  }
  __syncthreads();

  const uint32_t epi_row_in8 = tid >> 4;
  const uint32_t epi_col4 = (tid & 15u) << 2;

  if constexpr (SPLIT_K == 1u) {
    if (out_bf16 != nullptr) {
      float4 ws_vec = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
      if constexpr (SCALE_MODE == 0) {
        const float* ws_f32 = static_cast<const float*>(w_scale);
        if (w_scale_is_per_channel) {
          ws_vec = *reinterpret_cast<const float4*>(ws_f32 + n0 + epi_col4);
        } else {
          const float ws_s = __ldg(ws_f32);
          ws_vec = make_float4(ws_s, ws_s, ws_s, ws_s);
        }
      }
      const float* as_f32 = static_cast<const float*>(act_scale);
      #pragma unroll
      for (uint32_t r_base = 0; r_base < M_TILE; r_base += 8u) {
        const uint32_t tok = r_base + epi_row_in8;
        if (tok < M) {
          float4 v = *reinterpret_cast<const float4*>(&smem.epi[tok][epi_col4]);
          if constexpr (SCALE_MODE == 0) {
            const float a_s = __ldg(as_f32 + tok);
            v.x *= a_s * ws_vec.x;
            v.y *= a_s * ws_vec.y;
            v.z *= a_s * ws_vec.z;
            v.w *= a_s * ws_vec.w;
          }
          __nv_bfloat162 o0 = __floats2bfloat162_rn(v.x, v.y);
          __nv_bfloat162 o1 = __floats2bfloat162_rn(v.z, v.w);
          *reinterpret_cast<uint2*>(out_bf16 + static_cast<size_t>(tok) * N + n0 + epi_col4) =
              make_uint2(*reinterpret_cast<uint32_t*>(&o0), *reinterpret_cast<uint32_t*>(&o1));
        }
      }
      return;
    }
  }

  const size_t sk_base = static_cast<size_t>(sk) * M * N;
  #pragma unroll
  for (uint32_t r_base = 0; r_base < M_TILE; r_base += 8u) {
    const uint32_t tok = r_base + epi_row_in8;
    if (tok < M) {
      const float4 v = *reinterpret_cast<const float4*>(&smem.epi[tok][epi_col4]);
      *reinterpret_cast<float4*>(partials + sk_base + static_cast<size_t>(tok) * N + n0 + epi_col4) = v;
    }
  }
}

template <uint32_t SPLIT_K, int SCALE_MODE, bool HAS_RESIDUAL, bool PDL>
__global__ void sm120_fp8_splitk_reduce_kernel(
    const float* __restrict__ partials,
    const float* __restrict__ act_scale,
    const float* __restrict__ w_scale,
    uint32_t w_scale_is_per_channel,
    const bf16_t* __restrict__ residual,
    bf16_t* __restrict__ out,
    uint32_t M,
    uint32_t N) {
  const uint32_t total_vec4 = (M * N) >> 2;
  const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  PDLWaitPrimary<PDL>();
  if (idx >= total_vec4) return;
  const float4* p4 = reinterpret_cast<const float4*>(partials);
  float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  #pragma unroll
  for (uint32_t sk = 0; sk < SPLIT_K; ++sk) {
    float4 v = p4[static_cast<size_t>(sk) * total_vec4 + idx];
    sum.x += v.x;
    sum.y += v.y;
    sum.z += v.z;
    sum.w += v.w;
  }
  if constexpr (SCALE_MODE == 0) {
    const uint32_t elem = idx << 2;
    const uint32_t tok = elem / N;
    const uint32_t col = elem % N;
    const float as = __ldg(act_scale + tok);
    if (w_scale_is_per_channel) {
      float4 ws = *reinterpret_cast<const float4*>(w_scale + col);
      sum.x *= as * ws.x;
      sum.y *= as * ws.y;
      sum.z *= as * ws.z;
      sum.w *= as * ws.w;
    } else {
      const float s = as * __ldg(w_scale);
      sum.x *= s;
      sum.y *= s;
      sum.z *= s;
      sum.w *= s;
    }
  }
  if constexpr (HAS_RESIDUAL) {
    const uint2 r_u2 = reinterpret_cast<const uint2*>(residual)[idx];
    const __nv_bfloat162* br = reinterpret_cast<const __nv_bfloat162*>(&r_u2);
    float2 fr0 = __bfloat1622float2(br[0]);
    float2 fr1 = __bfloat1622float2(br[1]);
    sum.x += fr0.x;
    sum.y += fr0.y;
    sum.z += fr1.x;
    sum.w += fr1.y;
  }
  __nv_bfloat162 o0 = __floats2bfloat162_rn(sum.x, sum.y);
  __nv_bfloat162 o1 = __floats2bfloat162_rn(sum.z, sum.w);
  PDLTriggerSecondary<PDL>();
  reinterpret_cast<uint2*>(out)[idx] =
      make_uint2(*reinterpret_cast<uint32_t*>(&o0), *reinterpret_cast<uint32_t*>(&o1));
}

// ============================================================================
// Kernel 2: Fused GateUp + SwiGLU -> FP8 E4M3 Quantize (1x128 Block Or Static)
//
// Each CTA owns 128 output channels (128 gate + 128 up rows) across 8 warps
// (256 threads) with BK=64 (sW=32 KB, sB<=8 KB -> 40 KB SMEM, 2 CTAs/SM),
// so an entire 1x128 FP8 quantization block fits inside one CTA with zero
// global barriers and zero BF16 intermediate DRAM round-trips.
// ============================================================================
template <uint32_t NT, bool BLOCK128_SCALE, bool PDL>
__global__ __launch_bounds__(256, 2) void sm120_fp8_fused_gate_up_swiglu_quant_kernel(
    const uint8_t* __restrict__ act_fp8,
    const float* __restrict__ act_scale,     // [M] (per-token) or [K/128, M_pad] (block128)
    const uint8_t* __restrict__ w_fp8,       // [2 * N_OUT, K]
    const float* __restrict__ w_scale,       // [1] or [2*N_OUT] (per-tok) or [2*N_OUT/128, K/128]
    uint32_t w_scale_is_per_channel,
    const float* __restrict__ down_in_scale_inv_ptr,  // used when !BLOCK128_SCALE
    uint8_t* __restrict__ out_fp8,           // [M, N_OUT]
    float* __restrict__ out_scale,           // [N_OUT/128, M_pad] when BLOCK128_SCALE
    uint32_t M,
    uint32_t M_pad,
    uint32_t N_OUT,
    uint32_t K) {
  static_assert(NT == 1 || NT == 2 || NT == 4 || NT == 8);
  constexpr uint32_t BK = 64u;
  constexpr uint32_t M_TILE = NT * 8u;

  union SmemUnion {
    struct {
      alignas(16) uint8_t sW[2][128 * BK];      // 16 KB (64 gate + 64 up per pass, or 128)
      alignas(16) uint8_t sB[2][M_TILE * BK];   // <= 8 KB
    } main;
    struct {
      alignas(16) float act_vals[M_TILE][128];  // <= 32 KB: exact 128-wide SwiGLU tile
    } epi;
  };
  __shared__ SmemUnion smem;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t g = lane >> 2;
  const uint32_t t = lane & 3u;

  const uint32_t n128 = blockIdx.x;
  const uint32_t n0_cta = n128 << 7;
  const uint32_t num_k64 = K >> 6;
  const uint32_t num_k128 = K >> 7;
  const uint64_t evict_first = make_evict_first_policy();
  const size_t UP_W_OFF = static_cast<size_t>(N_OUT) * K;

  const uint32_t ld_row = tid >> 2;   // 0..63
  const uint32_t ld_col16 = tid & 3u; // 0..3 (64B row)

  const uint32_t a_row = (warp << 4) + (lane & 15u);
  const uint32_t a_col_hi = lane >> 4;
  const uint32_t b_tok_in8 = lane & 7u;
  const uint32_t b_col_hi = (lane >> 3) & 1u;

  const float static_down_inv =
      (!BLOCK128_SCALE && down_in_scale_inv_ptr != nullptr) ? __ldg(down_in_scale_inv_ptr) : 1.0f;

  // Two sub-passes of 64 output channels each -> full 128-channel block in SMEM.
  // Warps 0..3 accumulate gate rows and warps 4..7 accumulate up rows in a single
  // shared accumulator array, cutting live FP32 registers in half vs separate arrays.
  float acc[2][NT][4];
  #pragma unroll
  for (int sub = 0; sub < 2; ++sub) {
    #pragma unroll
    for (uint32_t nt = 0; nt < NT; ++nt) {
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        acc[sub][nt][j] = 0.0f;
      }
    }
  }

  // Sub-pass loop over the two 64-row halves of the 128-row output tile.
  for (uint32_t sub = 0; sub < 2u; ++sub) {
    const uint32_t n0 = n0_cta + (sub << 6);
    const uint8_t* gW_gate = w_fp8 + static_cast<size_t>(n0 + ld_row) * K + (ld_col16 << 4);
    const uint8_t* gW_up = gW_gate + UP_W_OFF;

    auto issue_w = [&](uint32_t st, uint32_t buf) {
      const size_t k_off = static_cast<size_t>(st) << 6;
      const uint32_t sW_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem.main.sW[buf]));
      cp_async_16B_evict_first(sW_base + swizzle_64B(ld_row, ld_col16), gW_gate + k_off, evict_first);
      cp_async_16B_evict_first(sW_base + swizzle_64B(64u + ld_row, ld_col16), gW_up + k_off, evict_first);
    };

    auto issue_b = [&](uint32_t st, uint32_t buf) {
      const size_t k_off = static_cast<size_t>(st) << 6;
      const uint32_t sB_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem.main.sB[buf]));
      if (ld_row < M_TILE) {
        const uint32_t bytes = (ld_row < M) ? 16u : 0u;
        const uint8_t* src = act_fp8 + static_cast<size_t>(bytes ? ld_row : 0u) * K + k_off + (ld_col16 << 4);
        cp_async_16B_pred_zero(sB_base + swizzle_64B(ld_row, ld_col16), src, bytes);
      }
      asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    issue_w(0u, 0u);
    if (sub == 0u) {
      PDLWaitPrimary<PDL>();
    }
    issue_b(0u, 0u);

    #pragma unroll 1
    for (uint32_t st = 0; st < num_k64; ++st) {
      const uint32_t buf = st & 1u;
      if (st + 1u < num_k64) {
        issue_w(st + 1u, buf ^ 1u);
        issue_b(st + 1u, buf ^ 1u);
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
      } else {
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
      }
      __syncthreads();

      const uint32_t sW_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem.main.sW[buf]));
      const uint32_t sB_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem.main.sB[buf]));

      // Warps 0..3 compute gate[0..63], warps 4..7 compute up[0..63].
      float local_d[NT][4];
      #pragma unroll
      for (uint32_t ik = 0; ik < 2u; ++ik) {
        uint32_t a0, a1, a2, a3;
        ldmatrix_x4(a0, a1, a2, a3, sW_base + swizzle_64B(a_row, (ik << 1) + a_col_hi));
        const uint32_t b_col16 = (ik << 1) + b_col_hi;
        #pragma unroll
        for (uint32_t nt = 0; nt < NT; ++nt) {
          uint32_t b0, b1;
          ldmatrix_x2(b0, b1, sB_base + swizzle_64B((nt << 3) + b_tok_in8, b_col16));
          if constexpr (BLOCK128_SCALE) {
            if (ik == 0u) {
              mma_mxf8_m16n8k32_zero(
                  local_d[nt][0], local_d[nt][1], local_d[nt][2], local_d[nt][3],
                  a0, a1, a2, a3, b0, b1);
            } else {
              mma_mxf8_m16n8k32(
                  local_d[nt][0], local_d[nt][1], local_d[nt][2], local_d[nt][3],
                  a0, a1, a2, a3, b0, b1);
            }
          } else {
            float (&dst)[4] = acc[sub][nt];
            mma_mxf8_m16n8k32(dst[0], dst[1], dst[2], dst[3], a0, a1, a2, a3, b0, b1);
          }
        }
      }

      if constexpr (BLOCK128_SCALE) {
        const uint32_t k128 = st >> 1;
        const uint32_t ws_row = (warp < 4u) ? n128 : ((N_OUT >> 7) + n128);
        const float ws = __ldg(w_scale + static_cast<size_t>(ws_row) * num_k128 + k128);
        const float* as_row = act_scale + static_cast<size_t>(k128) * M_pad;
        #pragma unroll
        for (uint32_t nt = 0; nt < NT; ++nt) {
          const uint32_t tok0 = (nt << 3) + (t << 1);
          const uint32_t tok1 = tok0 + 1u;
          const float s0 = (tok0 < M) ? (__ldg(as_row + tok0) * ws) : 0.0f;
          const float s1 = (tok1 < M) ? (__ldg(as_row + tok1) * ws) : 0.0f;
          float (&dst)[4] = acc[sub][nt];
          dst[0] = fmaf(local_d[nt][0], s0, dst[0]);
          dst[1] = fmaf(local_d[nt][1], s1, dst[1]);
          dst[2] = fmaf(local_d[nt][2], s0, dst[2]);
          dst[3] = fmaf(local_d[nt][3], s1, dst[3]);
        }
      }
      __syncthreads();
    }
  }

  PDLTriggerSecondary<PDL>();

  // Exchange up accumulators from warps 4..7 via SMEM, compute SwiGLU in warps 0..3,
  // and write all 128 output channels into smem.epi.act_vals[tok][0..127].
  for (uint32_t sub = 0; sub < 2u; ++sub) {
    if (warp >= 4u) {
      const uint32_t w4 = warp - 4u;
      const uint32_t c0 = (sub << 6) + (w4 << 4) + g;
      const uint32_t c8 = c0 + 8u;
      #pragma unroll
      for (uint32_t nt = 0; nt < NT; ++nt) {
        const uint32_t tok0 = (nt << 3) + (t << 1);
        const uint32_t tok1 = tok0 + 1u;
        float u0 = acc[sub][nt][0], u1 = acc[sub][nt][1];
        float u2 = acc[sub][nt][2], u3 = acc[sub][nt][3];
        if constexpr (!BLOCK128_SCALE) {
          const uint32_t up_r0 = N_OUT + n0_cta + c0;
          const uint32_t up_r8 = N_OUT + n0_cta + c8;
          const float ws0 = w_scale_is_per_channel ? __ldg(w_scale + up_r0) : __ldg(w_scale);
          const float ws8 = w_scale_is_per_channel ? __ldg(w_scale + up_r8) : ws0;
          const float a0s = (tok0 < M) ? __ldg(act_scale + tok0) : 0.0f;
          const float a1s = (tok1 < M) ? __ldg(act_scale + tok1) : 0.0f;
          u0 *= a0s * ws0;
          u1 *= a1s * ws0;
          u2 *= a0s * ws8;
          u3 *= a1s * ws8;
        }
        smem.epi.act_vals[tok0][c0] = u0;
        smem.epi.act_vals[tok1][c0] = u1;
        smem.epi.act_vals[tok0][c8] = u2;
        smem.epi.act_vals[tok1][c8] = u3;
      }
    }
  }
  __syncthreads();

  for (uint32_t sub = 0; sub < 2u; ++sub) {
    if (warp < 4u) {
      const uint32_t c0 = (sub << 6) + (warp << 4) + g;
      const uint32_t c8 = c0 + 8u;
      #pragma unroll
      for (uint32_t nt = 0; nt < NT; ++nt) {
        const uint32_t tok0 = (nt << 3) + (t << 1);
        const uint32_t tok1 = tok0 + 1u;
        float g0 = acc[sub][nt][0], g1 = acc[sub][nt][1];
        float g2 = acc[sub][nt][2], g3 = acc[sub][nt][3];
        if constexpr (!BLOCK128_SCALE) {
          const uint32_t gr0 = n0_cta + c0;
          const uint32_t gr8 = n0_cta + c8;
          const float ws0 = w_scale_is_per_channel ? __ldg(w_scale + gr0) : __ldg(w_scale);
          const float ws8 = w_scale_is_per_channel ? __ldg(w_scale + gr8) : ws0;
          const float a0s = (tok0 < M) ? __ldg(act_scale + tok0) : 0.0f;
          const float a1s = (tok1 < M) ? __ldg(act_scale + tok1) : 0.0f;
          g0 *= a0s * ws0;
          g1 *= a1s * ws0;
          g2 *= a0s * ws8;
          g3 *= a1s * ws8;
        }
        smem.epi.act_vals[tok0][c0] = fast_silu_mul(g0, smem.epi.act_vals[tok0][c0]);
        smem.epi.act_vals[tok1][c0] = fast_silu_mul(g1, smem.epi.act_vals[tok1][c0]);
        smem.epi.act_vals[tok0][c8] = fast_silu_mul(g2, smem.epi.act_vals[tok0][c8]);
        smem.epi.act_vals[tok1][c8] = fast_silu_mul(g3, smem.epi.act_vals[tok1][c8]);
      }
    }
  }
  __syncthreads();

  // Quantize each token's 128-element SwiGLU vector to FP8 E4M3 (1 warp per token).
  for (uint32_t tok = warp; tok < M; tok += 8u) {
    const uint32_t col4 = lane << 2;
    float v0 = smem.epi.act_vals[tok][col4 + 0];
    float v1 = smem.epi.act_vals[tok][col4 + 1];
    float v2 = smem.epi.act_vals[tok][col4 + 2];
    float v3 = smem.epi.act_vals[tok][col4 + 3];

    float inv_s = static_down_inv;
    if constexpr (BLOCK128_SCALE) {
      float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
      }
      const bool valid = (amax >= 1.0e-30f);
      const float scale = valid ? (amax * (1.0f / 448.0f)) : 0.0f;
      inv_s = valid ? (448.0f * rcp_approx(amax)) : 0.0f;
      if (lane == 0) {
        float* s_row = out_scale + static_cast<size_t>(n128) * M_pad;
        s_row[tok] = scale;
        if (tok + 1u == M) {
          for (uint32_t pm = M; pm < M_pad; ++pm) {
            s_row[pm] = 0.0f;
          }
        }
      }
    } else if (n128 == 0u && lane == 0u && out_scale != nullptr) {
      // Static-scale mode: populate optional out_scale [M] so callers never read uninitialized memory.
      out_scale[tok] = (static_down_inv > 0.0f) ? (1.0f / static_down_inv) : 0.0f;
    }
    const uint32_t packed = cvt_f32x4_to_e4m3x4(v0 * inv_s, v1 * inv_s, v2 * inv_s, v3 * inv_s);
    *reinterpret_cast<uint32_t*>(out_fp8 + static_cast<size_t>(tok) * N_OUT + n0_cta + col4) = packed;
  }
}

// ============================================================================
// Pure CUDA Host Launchers
// ============================================================================
inline uint32_t select_split_k(
    uint32_t grid_x,
    uint32_t num_k128,
    int64_t partials_numel,
    uint32_t M,
    uint32_t N,
    int device_id) {
  auto fits = [&](uint32_t sk) {
    return partials_numel >= static_cast<int64_t>(sk) * M * N;
  };
  const uint32_t raw_sm = get_sm_count(device_id);
  const uint32_t sm_count = (raw_sm > 0u) ? raw_sm : 1u;
  const uint32_t target_slots = 3u * sm_count;
  uint32_t best_sk = 1u;
  uint64_t best_score =
      static_cast<uint64_t>((grid_x + sm_count - 1u) / sm_count) * num_k128 * 100ull;
  for (uint32_t sk = 2u; sk <= 4u; ++sk) {
    if (grid_x * sk > target_slots || num_k128 < 2u * sk || !fits(sk)) {
      continue;
    }
    const uint32_t waves = (grid_x * sk + sm_count - 1u) / sm_count;
    const uint32_t k_per_cta = (num_k128 + sk - 1u) / sk;
    // Minimize critical-path K-tiles per SM while accounting for reduce launch and partials traffic.
    const uint64_t reduce_pen = 100ull + 15ull * sk + (M > 8u ? 20ull * sk : 0ull);
    const uint64_t score = static_cast<uint64_t>(waves) * k_per_cta * 100ull + reduce_pen;
    if (score < best_score) {
      best_score = score;
      best_sk = sk;
    }
  }
  return best_sk;
}

inline cudaError_t launch_fp8_rmsnorm_quant(
    const bf16_t* x,
    const bf16_t* residual,
    const bf16_t* norm_w,
    const float* static_scale_inv,
    float eps,
    uint32_t M,
    uint32_t H,
    bool block128_scale,
    bf16_t* residual_out,
    uint8_t* out_fp8,
    float* out_scale,
    cudaStream_t stream) {
  const uint32_t M_pad = (M + 3u) & ~3u;
  const float inv_h = 1.0f / static_cast<float>(H);
  auto go = [&]<bool HAS_RES, bool BLK128>() -> cudaError_t {
    return launch_kernel_pdl(
        dim3(M), dim3(512), stream, true,
        sm120_fp8_rmsnorm_quant_kernel<HAS_RES, BLK128, true>,
        x, residual, norm_w, static_scale_inv, eps, inv_h, M, M_pad, H,
        residual_out, out_fp8, out_scale);
  };
  if (residual != nullptr) {
    return block128_scale ? go.template operator()<true, true>() : go.template operator()<true, false>();
  }
  return block128_scale ? go.template operator()<false, true>() : go.template operator()<false, false>();
}

inline cudaError_t launch_fp8_swapab_gemm(
    const uint8_t* act_fp8,
    const void* act_scale,
    const uint8_t* w_fp8,
    const void* w_scale,
    uint32_t w_scale_is_per_channel,
    int scale_mode,
    const bf16_t* residual,
    float* partials,
    int64_t partials_numel,
    bf16_t* out,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    int device_id,
    cudaStream_t stream) {
  const uint32_t M_pad = (M + 3u) & ~3u;
  const uint32_t grid_x = N >> 6;
  const uint32_t num_k128 = K >> 7;
  const uint32_t sk = select_split_k(grid_x, num_k128, partials_numel, M, N, device_id);
  const uint32_t total_vec4 = (M * N) >> 2;
  const bool has_res = (residual != nullptr);

  auto go_all = [&]<uint32_t NT, uint32_t SK, int SMODE>() -> cudaError_t {
    constexpr auto fn = sm120_fp8_swapab_gemm_kernel<NT, SK, SMODE, true>;
    ensure_max_shared_carveout<fn>(stream);
    if constexpr (SK == 1u) {
      if (!has_res) {
        return launch_kernel_pdl(
            dim3(grid_x, 1), dim3(128), stream, true, fn,
            act_fp8, act_scale, w_fp8, w_scale, w_scale_is_per_channel,
            static_cast<float*>(nullptr), out, M, M_pad, N, K);
      }
    }
    cudaError_t err = launch_kernel_pdl(
        dim3(grid_x, SK), dim3(128), stream, true, fn,
        act_fp8, act_scale, w_fp8, w_scale, w_scale_is_per_channel,
        partials, static_cast<bf16_t*>(nullptr), M, M_pad, N, K);
    if (err != cudaSuccess) return err;
    if (has_res) {
      return launch_kernel_pdl(
          dim3((total_vec4 + 255u) / 256u), dim3(256), stream, true,
          sm120_fp8_splitk_reduce_kernel<SK, SMODE, true, true>,
          static_cast<const float*>(partials),
          static_cast<const float*>(act_scale),
          static_cast<const float*>(w_scale),
          w_scale_is_per_channel, residual, out, M, N);
    }
    return launch_kernel_pdl(
        dim3((total_vec4 + 255u) / 256u), dim3(256), stream, true,
        sm120_fp8_splitk_reduce_kernel<SK, SMODE, false, true>,
        static_cast<const float*>(partials),
        static_cast<const float*>(act_scale),
        static_cast<const float*>(w_scale),
        w_scale_is_per_channel, static_cast<const bf16_t*>(nullptr), out, M, N);
  };

  auto dispatch_smode = [&]<uint32_t NT, uint32_t SK>() -> cudaError_t {
    if (scale_mode == 1) return go_all.template operator()<NT, SK, 1>();
    if (scale_mode == 2) return go_all.template operator()<NT, SK, 2>();
    return go_all.template operator()<NT, SK, 0>();
  };
  auto dispatch_sk = [&]<uint32_t NT>() -> cudaError_t {
    if (sk == 4u) return dispatch_smode.template operator()<NT, 4>();
    if (sk == 3u) return dispatch_smode.template operator()<NT, 3>();
    if (sk == 2u) return dispatch_smode.template operator()<NT, 2>();
    return dispatch_smode.template operator()<NT, 1>();
  };

  if (M <= 8u)       return dispatch_sk.template operator()<1>();
  else if (M <= 16u) return dispatch_sk.template operator()<2>();
  else if (M <= 32u) return dispatch_sk.template operator()<4>();
  return dispatch_sk.template operator()<8>();
}

inline cudaError_t launch_fp8_fused_gate_up_swiglu_quant(
    const uint8_t* act_fp8,
    const float* act_scale,
    const uint8_t* w_fp8,
    const float* w_scale,
    uint32_t w_scale_is_per_channel,
    const float* down_in_scale_inv,
    bool block128_scale,
    uint8_t* out_fp8,
    float* out_scale,
    uint32_t M,
    uint32_t N_OUT,
    uint32_t K,
    cudaStream_t stream) {
  const uint32_t M_pad = (M + 3u) & ~3u;
  const dim3 grid(N_OUT >> 7);
  auto go = [&]<uint32_t NT, bool BLK128>() -> cudaError_t {
    constexpr auto fn = sm120_fp8_fused_gate_up_swiglu_quant_kernel<NT, BLK128, true>;
    ensure_max_shared_carveout<fn>(stream);
    return launch_kernel_pdl(
        grid, dim3(256), stream, true, fn,
        act_fp8, act_scale, w_fp8, w_scale, w_scale_is_per_channel,
        down_in_scale_inv, out_fp8, out_scale, M, M_pad, N_OUT, K);
  };
  auto dispatch_blk = [&]<uint32_t NT>() -> cudaError_t {
    return block128_scale ? go.template operator()<NT, true>() : go.template operator()<NT, false>();
  };
  if (M <= 8u)       return dispatch_blk.template operator()<1>();
  else if (M <= 16u) return dispatch_blk.template operator()<2>();
  else if (M <= 32u) return dispatch_blk.template operator()<4>();
  return dispatch_blk.template operator()<8>();
}

template <uint32_t NT>
inline void init_carveouts_nt() {
  ensure_max_shared_carveout<sm120_fp8_swapab_gemm_kernel<NT, 1, 0, true>>();
  ensure_max_shared_carveout<sm120_fp8_swapab_gemm_kernel<NT, 2, 0, true>>();
  ensure_max_shared_carveout<sm120_fp8_swapab_gemm_kernel<NT, 3, 0, true>>();
  ensure_max_shared_carveout<sm120_fp8_swapab_gemm_kernel<NT, 4, 0, true>>();
  ensure_max_shared_carveout<sm120_fp8_swapab_gemm_kernel<NT, 1, 1, true>>();
  ensure_max_shared_carveout<sm120_fp8_swapab_gemm_kernel<NT, 2, 1, true>>();
  ensure_max_shared_carveout<sm120_fp8_swapab_gemm_kernel<NT, 3, 1, true>>();
  ensure_max_shared_carveout<sm120_fp8_swapab_gemm_kernel<NT, 4, 1, true>>();
  ensure_max_shared_carveout<sm120_fp8_swapab_gemm_kernel<NT, 1, 2, true>>();
  ensure_max_shared_carveout<sm120_fp8_swapab_gemm_kernel<NT, 2, 2, true>>();
  ensure_max_shared_carveout<sm120_fp8_swapab_gemm_kernel<NT, 3, 2, true>>();
  ensure_max_shared_carveout<sm120_fp8_swapab_gemm_kernel<NT, 4, 2, true>>();
  ensure_max_shared_carveout<sm120_fp8_fused_gate_up_swiglu_quant_kernel<NT, false, true>>();
  ensure_max_shared_carveout<sm120_fp8_fused_gate_up_swiglu_quant_kernel<NT, true, true>>();
}

inline void init_carveouts() {
  warm_sm_counts();
  init_carveouts_nt<1>();
  init_carveouts_nt<2>();
  init_carveouts_nt<4>();
  init_carveouts_nt<8>();
}

}  // namespace fp8
}  // namespace blackwell_nvfp4
