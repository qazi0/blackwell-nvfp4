#pragma once
// Decoupled SM120a (Blackwell RTX PRO 6000 / RTX 5090) Small-M (1 <= M <= 32)
// Swap-AB + Split-K W4A16_NVFP4 GEMM + Generalized Fused Split-K Reduce /
// Post-Attn RMSNorm / Residual Add.
//
// Portability Improvements Over Legacy Header:
//   1. Zero PyTorch, SGLang, or TVM-FFI header dependencies.
//   2. Runtime SM count via get_sm_count(device_id) for wave-exact Split-K on
//      both 188-SM RTX PRO 6000 and 170-SM RTX 5090 (zero hardcoded 188).
//   3. Generalized w4a16_gemm_postnorm_res supporting arbitrary N % 64 == 0,
//      N <= 8192, K % 128 == 0 (retaining compile-time N == 6656 fast path).
//   4. PTX ISA 9.1 guard (#if CUDART_VERSION < 13010) with mathematically exact
//      FP16 -> BF16 fallback when compiling on CUDA 12.8..13.0.

#include "../common/sm120_common.cuh"

#include <cstddef>
#include <cstdint>

namespace blackwell_nvfp4 {
namespace w4a16 {

__device__ __forceinline__ void cp_async_16B_plain(uint32_t smem_addr, const void* gmem_ptr) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void cp_async_8B_plain(uint32_t smem_addr, const void* gmem_ptr) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void cp_async_16B_pred_zero(
    uint32_t smem_addr, const void* gmem_ptr, uint32_t src_bytes) {
  asm volatile(
      "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
      :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes)
      : "memory");
}

__device__ __forceinline__ void dequant_nvfp4x16_to_bf16x16(
    uint32_t (&dst)[8], uint2 w8, uint8_t sf_byte) {
#if !defined(BLACKWELL_NVFP4_W4A16_NO_PTX91) && (!defined(CUDART_VERSION) || (CUDART_VERSION >= 13010))
  uint32_t s_bf16x2;
  const uint16_t sf_dup = static_cast<uint16_t>(sf_byte) * 0x0101u;
  asm("cvt.rn.bf16x2.e4m3x2 %0, %1;\n" : "=r"(s_bf16x2) : "h"(sf_dup));
  asm("{ .reg .b8 q0, q1, q2, q3, q4, q5, q6, q7;\n\t"
      "  mov.b32 {q0, q1, q2, q3}, %8;\n\t"
      "  mov.b32 {q4, q5, q6, q7}, %9;\n\t"
      "  cvt.rn.bf16x2.e2m1x2 %0, q0;\n\t"
      "  cvt.rn.bf16x2.e2m1x2 %1, q1;\n\t"
      "  cvt.rn.bf16x2.e2m1x2 %2, q2;\n\t"
      "  cvt.rn.bf16x2.e2m1x2 %3, q3;\n\t"
      "  cvt.rn.bf16x2.e2m1x2 %4, q4;\n\t"
      "  cvt.rn.bf16x2.e2m1x2 %5, q5;\n\t"
      "  cvt.rn.bf16x2.e2m1x2 %6, q6;\n\t"
      "  cvt.rn.bf16x2.e2m1x2 %7, q7;\n\t"
      "  mul.rn.bf16x2 %0, %0, %10;\n\t"
      "  mul.rn.bf16x2 %1, %1, %10;\n\t"
      "  mul.rn.bf16x2 %2, %2, %10;\n\t"
      "  mul.rn.bf16x2 %3, %3, %10;\n\t"
      "  mul.rn.bf16x2 %4, %4, %10;\n\t"
      "  mul.rn.bf16x2 %5, %5, %10;\n\t"
      "  mul.rn.bf16x2 %6, %6, %10;\n\t"
      "  mul.rn.bf16x2 %7, %7, %10;\n\t"
      "}\n"
      : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3]),
        "=r"(dst[4]), "=r"(dst[5]), "=r"(dst[6]), "=r"(dst[7])
      : "r"(w8.x), "r"(w8.y), "r"(s_bf16x2));
#else
  // Exact fallback for CUDA 12.8..13.0 (PTX < 9.1):
  // e2m1 * e4m3 has at most 6-bit significand and magnitude in [2^-10, 2688],
  // which represents with zero loss in FP16 before exact conversion to BF16.
  uint32_t s_f16x2;
  const uint16_t sf_dup = static_cast<uint16_t>(sf_byte) * 0x0101u;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(s_f16x2) : "h"(sf_dup));
  uint32_t h[8];
  asm("{ .reg .b8 q0, q1, q2, q3, q4, q5, q6, q7;\n\t"
      "  mov.b32 {q0, q1, q2, q3}, %8;\n\t"
      "  mov.b32 {q4, q5, q6, q7}, %9;\n\t"
      "  cvt.rn.f16x2.e2m1x2 %0, q0;\n\t"
      "  cvt.rn.f16x2.e2m1x2 %1, q1;\n\t"
      "  cvt.rn.f16x2.e2m1x2 %2, q2;\n\t"
      "  cvt.rn.f16x2.e2m1x2 %3, q3;\n\t"
      "  cvt.rn.f16x2.e2m1x2 %4, q4;\n\t"
      "  cvt.rn.f16x2.e2m1x2 %5, q5;\n\t"
      "  cvt.rn.f16x2.e2m1x2 %6, q6;\n\t"
      "  cvt.rn.f16x2.e2m1x2 %7, q7;\n\t"
      "  mul.rn.f16x2 %0, %0, %10;\n\t"
      "  mul.rn.f16x2 %1, %1, %10;\n\t"
      "  mul.rn.f16x2 %2, %2, %10;\n\t"
      "  mul.rn.f16x2 %3, %3, %10;\n\t"
      "  mul.rn.f16x2 %4, %4, %10;\n\t"
      "  mul.rn.f16x2 %5, %5, %10;\n\t"
      "  mul.rn.f16x2 %6, %6, %10;\n\t"
      "  mul.rn.f16x2 %7, %7, %10;\n\t"
      "}\n"
      : "=r"(h[0]), "=r"(h[1]), "=r"(h[2]), "=r"(h[3]),
        "=r"(h[4]), "=r"(h[5]), "=r"(h[6]), "=r"(h[7])
      : "r"(w8.x), "r"(w8.y), "r"(s_f16x2));
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h[i]));
    __nv_bfloat162 b = __floats2bfloat162_rn(f.x, f.y);
    dst[i] = *reinterpret_cast<const uint32_t*>(&b);
  }
#endif
}

// ============================================================================
// Core Kernel: Small-M Swap-AB + Split-K W4A16_NVFP4 GEMM (B_N = 64, 4 warps)
//   SPLIT_K == 1 && out_bf16 != nullptr: writes scaled BF16 directly (0 partials).
//   Otherwise: writes unscaled FP32 partials to [SPLIT_K, M, N] for PDL reduce.
// ============================================================================
template <uint32_t NT, uint32_t BK, uint32_t SPLIT_K, bool PDL>
__global__ __launch_bounds__(
    128,
    (BK == 128 && NT <= 2) ? 4 : ((BK == 128 || NT == 1) ? 3 : 2))
void sm120_w4a16_swapab_kernel(
    const bf16_t* __restrict__ act_bf16,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sf,
    const float* __restrict__ w_global_scale_ptr,
    float* __restrict__ partials,
    bf16_t* __restrict__ out_bf16,
    uint32_t M,
    uint32_t N,
    uint32_t K) {
  static_assert(BK == 128 || BK == 256, "BK must be 128 or 256");
  static_assert(NT == 1 || NT == 2 || NT == 4, "NT must be 1, 2, or 4");
  constexpr uint32_t M_TILE = NT * 8;
  constexpr uint32_t BK_W_BYTES = BK >> 1;
  constexpr uint32_t BK_SF_BYTES = BK >> 4;
  constexpr uint32_t W_STRIDE = (BK == 256) ? 160u : 96u;
  constexpr uint32_t B_STRIDE = BK + 8u;
  constexpr uint32_t HALVES = BK >> 6;

  const uint32_t total_stages = K / BK;
  const uint32_t sk = (SPLIT_K > 1) ? blockIdx.y : 0u;
  const uint32_t base_st  = total_stages / SPLIT_K;
  const uint32_t rem_st   = total_stages % SPLIT_K;
  const uint32_t st_begin = sk * base_st + (sk < rem_st ? sk : rem_st);
  const uint32_t st_count = base_st + (sk < rem_st ? 1u : 0u);

  __shared__ alignas(16) uint8_t sW[2][64][W_STRIDE];
  __shared__ alignas(16) bf16_t  sB[2][M_TILE][B_STRIDE];
  __shared__ alignas(16) uint8_t sSFW[2][64][BK_SF_BYTES];

  const uint32_t tid  = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t g    = lane >> 2;
  const uint32_t t    = lane & 3u;

  const uint32_t n0 = blockIdx.x * 64u;
  const uint32_t K_half = K >> 1;
  const uint32_t K_sf   = K >> 4;

  constexpr uint32_t W_CHUNKS = BK_W_BYTES >> 4;
  constexpr uint32_t W_ROWS_PER_PASS = 128u / W_CHUNKS;
  const uint32_t w_row_in_pass = tid / W_CHUNKS;
  const uint32_t w_col16       = tid & (W_CHUNKS - 1u);
  const uint8_t* gW_base = w_fp4 + static_cast<size_t>(n0 + w_row_in_pass) * K_half + (w_col16 << 4);
  const uint8_t* gSF_base = w_sf + static_cast<size_t>(n0 + tid) * K_sf;

  constexpr uint32_t B_CHUNKS = (BK * 2u) >> 4;
  constexpr uint32_t B_ROWS_PER_PASS = 128u / B_CHUNKS;
  const uint32_t b_row_in_pass = tid / B_CHUNKS;
  const uint32_t b_col16       = tid & (B_CHUNKS - 1u);

  auto issue_weights = [&](uint32_t st, uint32_t buf) {
    const size_t k_w_off = static_cast<size_t>(st) * BK_W_BYTES;
    #pragma unroll
    for (uint32_t pass = 0; pass < 64u / W_ROWS_PER_PASS; ++pass) {
      const uint32_t r = pass * W_ROWS_PER_PASS + w_row_in_pass;
      const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sW[buf][r][w_col16 << 4]));
      cp_async_16B_plain(dst, gW_base + static_cast<size_t>(pass * W_ROWS_PER_PASS) * K_half + k_w_off);
    }
    if (tid < 64u) {
      const uint32_t dst_sf = static_cast<uint32_t>(__cvta_generic_to_shared(&sSFW[buf][tid][0]));
      const uint8_t* src_sf = gSF_base + static_cast<size_t>(st) * BK_SF_BYTES;
      if constexpr (BK == 256) {
        cp_async_16B_plain(dst_sf, src_sf);
      } else {
        cp_async_8B_plain(dst_sf, src_sf);
      }
    }
  };

  auto issue_acts_and_commit = [&](uint32_t st, uint32_t buf) {
    const size_t k_act_off = static_cast<size_t>(st) * BK + (b_col16 << 3);
    #pragma unroll
    for (uint32_t r_pass = 0; r_pass < M_TILE; r_pass += B_ROWS_PER_PASS) {
      const uint32_t tok = r_pass + b_row_in_pass;
      if (tok < M_TILE) {
        const uint32_t bytes = (tok < M) ? 16u : 0u;
        const bf16_t* src = act_bf16 + static_cast<size_t>(bytes ? tok : 0u) * K + k_act_off;
        const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sB[buf][tok][b_col16 << 3]));
        cp_async_16B_pred_zero(dst, src, bytes);
      }
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  if (st_count > 0) {
    issue_weights(st_begin, 0);
  }
  PDLWaitPrimary<PDL>();
  if (st_count > 0) {
    issue_acts_and_commit(st_begin, 0);
  }

  float acc[NT][4];
  #pragma unroll
  for (uint32_t nt = 0; nt < NT; ++nt) {
    #pragma unroll
    for (uint32_t j = 0; j < 4; ++j) acc[nt][j] = 0.0f;
  }

  const uint32_t row_lo = (warp << 4) + g;
  const uint32_t row_hi = row_lo + 8u;

  #pragma unroll 1
  for (uint32_t it = 0; it < st_count; ++it) {
    const uint32_t st  = st_begin + it;
    const uint32_t buf = it & 1u;
    if (it + 1u < st_count) {
      issue_weights(st + 1u, buf ^ 1u);
      issue_acts_and_commit(st + 1u, buf ^ 1u);
      asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __syncthreads();

    #pragma unroll
    for (uint32_t k64 = 0; k64 < HALVES; ++k64) {
      const uint32_t w_off  = (k64 << 5) + (t << 3);
      const uint32_t sf_idx = (k64 << 2) + t;
      uint2 w_lo = *reinterpret_cast<const uint2*>(&sW[buf][row_lo][w_off]);
      uint2 w_hi = *reinterpret_cast<const uint2*>(&sW[buf][row_hi][w_off]);
      uint8_t sf_lo = sSFW[buf][row_lo][sf_idx];
      uint8_t sf_hi = sSFW[buf][row_hi][sf_idx];

      uint32_t wl[8], wh[8];
      dequant_nvfp4x16_to_bf16x16(wl, w_lo, sf_lo);
      dequant_nvfp4x16_to_bf16x16(wh, w_hi, sf_hi);

      const uint32_t b_off = (k64 << 6) + (t << 4);
      #pragma unroll
      for (uint32_t nt = 0; nt < NT; ++nt) {
        const uint32_t tok = (nt << 3) + g;
        const uint4* b_ptr = reinterpret_cast<const uint4*>(&sB[buf][tok][b_off]);
        uint4 b0 = b_ptr[0];
        uint4 b1 = b_ptr[1];
        const uint32_t xb[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          asm volatile(
              "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
              "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
              : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3])
              : "r"(wl[2 * i]), "r"(wh[2 * i]), "r"(wl[2 * i + 1]), "r"(wh[2 * i + 1]),
                "r"(xb[2 * i]), "r"(xb[2 * i + 1]));
        }
      }
    }
    __syncthreads();
  }

  PDLTriggerSecondary<PDL>();

  const uint32_t out_r0 = n0 + row_lo;
  const uint32_t out_r8 = n0 + row_hi;
  if constexpr (SPLIT_K == 1) {
    if (out_bf16 != nullptr) {
      const float wgs = __ldg(w_global_scale_ptr);
      #pragma unroll
      for (uint32_t nt = 0; nt < NT; ++nt) {
        const uint32_t tok0 = (nt << 3) + (t << 1);
        const uint32_t tok1 = tok0 + 1u;
        if (tok0 < M) {
          out_bf16[static_cast<size_t>(tok0) * N + out_r0] = __float2bfloat16_rn(acc[nt][0] * wgs);
          out_bf16[static_cast<size_t>(tok0) * N + out_r8] = __float2bfloat16_rn(acc[nt][2] * wgs);
        }
        if (tok1 < M) {
          out_bf16[static_cast<size_t>(tok1) * N + out_r0] = __float2bfloat16_rn(acc[nt][1] * wgs);
          out_bf16[static_cast<size_t>(tok1) * N + out_r8] = __float2bfloat16_rn(acc[nt][3] * wgs);
        }
      }
      return;
    }
  }

  const size_t sk_base = static_cast<size_t>(sk) * M * N;
  #pragma unroll
  for (uint32_t nt = 0; nt < NT; ++nt) {
    const uint32_t tok0 = (nt << 3) + (t << 1);
    const uint32_t tok1 = tok0 + 1u;
    if (tok0 < M) {
      partials[sk_base + static_cast<size_t>(tok0) * N + out_r0] = acc[nt][0];
      partials[sk_base + static_cast<size_t>(tok0) * N + out_r8] = acc[nt][2];
    }
    if (tok1 < M) {
      partials[sk_base + static_cast<size_t>(tok1) * N + out_r0] = acc[nt][1];
      partials[sk_base + static_cast<size_t>(tok1) * N + out_r8] = acc[nt][3];
    }
  }
}

// ============================================================================
// Split-K Reduce Kernels (Plain BF16 Or Generalized Post-Attn RMSNorm + Residual)
// ============================================================================
template <uint32_t SPLIT_K, bool PDL>
__global__ void sm120_w4a16_splitk_reduce_bf16_kernel(
    const float* __restrict__ partials,
    const float* __restrict__ w_global_scale_ptr,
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
  const float wgs = __ldg(w_global_scale_ptr);
  __nv_bfloat162 o0 = __floats2bfloat162_rn(sum.x * wgs, sum.y * wgs);
  __nv_bfloat162 o1 = __floats2bfloat162_rn(sum.z * wgs, sum.w * wgs);
  PDLTriggerSecondary<PDL>();
  reinterpret_cast<uint2*>(out)[idx] =
      make_uint2(*reinterpret_cast<uint32_t*>(&o0), *reinterpret_cast<uint32_t*>(&o1));
}

// Compile-time H_STATIC == 0 uses runtime H (supports any H % 64 == 0, H <= 8192).
// H_STATIC == 6656 preserves exact compile-time fast path for Muse-Glimmer-1.5.
template <uint32_t H_STATIC, uint32_t SPLIT_K, bool PDL>
__global__ __launch_bounds__(512) void sm120_w4a16_splitk_reduce_postnorm_res_kernel(
    const float* __restrict__ partials,
    const float* __restrict__ w_global_scale_ptr,
    const bf16_t* __restrict__ norm_w,
    const bf16_t* __restrict__ residual,
    float eps,
    float inv_h_rt,
    uint32_t H_rt,
    bf16_t* __restrict__ out,
    uint32_t M) {
  const uint32_t H = (H_STATIC != 0u) ? H_STATIC : H_rt;
  const float inv_h = (H_STATIC != 0u) ? (1.0f / static_cast<float>(H_STATIC)) : inv_h_rt;
  const uint32_t num_blocks = H >> 4;
  __shared__ float warp_sums[16];

  const uint32_t m = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;

  PDLWaitPrimary<PDL>();

  float v[16];
  float sum_sq = 0.0f;
  if (tid < num_blocks) {
    const float wgs = __ldg(w_global_scale_ptr);
    const size_t plane_vec4 = (static_cast<size_t>(M) * H) >> 2;
    const size_t row_vec4   = (static_cast<size_t>(m) * H + tid * 16u) >> 2;
    const float4* p4 = reinterpret_cast<const float4*>(partials);

    float4 s[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) s[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (uint32_t sk = 0; sk < SPLIT_K; ++sk) {
      const float4* src = p4 + sk * plane_vec4 + row_vec4;
      #pragma unroll
      for (int k = 0; k < 4; ++k) {
        float4 val = src[k];
        s[k].x += val.x;
        s[k].y += val.y;
        s[k].z += val.z;
        s[k].w += val.w;
      }
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      __nv_bfloat162 b0 = __floats2bfloat162_rn(s[k].x * wgs, s[k].y * wgs);
      __nv_bfloat162 b1 = __floats2bfloat162_rn(s[k].z * wgs, s[k].w * wgs);
      float2 f0 = __bfloat1622float2(b0);
      float2 f1 = __bfloat1622float2(b1);
      v[4 * k + 0] = f0.x;
      v[4 * k + 1] = f0.y;
      v[4 * k + 2] = f1.x;
      v[4 * k + 3] = f1.y;
      sum_sq += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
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

  PDLTriggerSecondary<PDL>();

  if (tid < num_blocks) {
    const float inv_rms = warp_sums[0];
    const uint4* w_u4 = reinterpret_cast<const uint4*>(norm_w + tid * 16u);
    const uint4* r_u4 = reinterpret_cast<const uint4*>(residual + static_cast<size_t>(m) * H + tid * 16u);
    uint4 w0 = w_u4[0], w1 = w_u4[1];
    uint4 r0 = r_u4[0], r1 = r_u4[1];
    const __nv_bfloat162* bw0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
    const __nv_bfloat162* bw1 = reinterpret_cast<const __nv_bfloat162*>(&w1);
    const __nv_bfloat162* br0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
    const __nv_bfloat162* br1 = reinterpret_cast<const __nv_bfloat162*>(&r1);

    uint4 out0, out1;
    __nv_bfloat162* bo0 = reinterpret_cast<__nv_bfloat162*>(&out0);
    __nv_bfloat162* bo1 = reinterpret_cast<__nv_bfloat162*>(&out1);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 fw0 = __bfloat1622float2(bw0[i]);
      float2 fw1 = __bfloat1622float2(bw1[i]);
      float2 fr0 = __bfloat1622float2(br0[i]);
      float2 fr1 = __bfloat1622float2(br1[i]);
      __nv_bfloat162 n0 = __floats2bfloat162_rn((v[2 * i] * inv_rms) * fw0.x, (v[2 * i + 1] * inv_rms) * fw0.y);
      __nv_bfloat162 n1 = __floats2bfloat162_rn((v[8 + 2 * i] * inv_rms) * fw1.x, (v[9 + 2 * i] * inv_rms) * fw1.y);
      float2 fn0 = __bfloat1622float2(n0);
      float2 fn1 = __bfloat1622float2(n1);
      bo0[i] = __floats2bfloat162_rn(fr0.x + fn0.x, fr0.y + fn0.y);
      bo1[i] = __floats2bfloat162_rn(fr1.x + fn1.x, fr1.y + fn1.y);
    }
    uint4* dst_u4 = reinterpret_cast<uint4*>(out + static_cast<size_t>(m) * H + tid * 16u);
    dst_u4[0] = out0;
    dst_u4[1] = out1;
  }
}

// ============================================================================
// Pure CUDA Host Launchers (Runtime SM-Count Wave-Exact Split-K)
// ============================================================================
inline void select_bk_sk(
    uint32_t M,
    uint32_t N,
    uint32_t K,
    int64_t partials_numel,
    int device_id,
    bool& out_use_bk256,
    uint32_t& out_sk) {
  const uint32_t num_sms = get_sm_count(device_id);
  const uint32_t grid_x = N / 64u;
  auto fits = [&](uint32_t sk) {
    return partials_numel >= static_cast<int64_t>(sk) * M * N;
  };

  // Large N (grid_x >= num_sms, e.g. draft_gate_up, lm_head): SK = 1, zero partials.
  if (grid_x >= num_sms) {
    out_use_bk256 = (M <= 16u) && (K % 256u == 0u);
    out_sk = 1u;
    return;
  }

  // Long K with small N (e.g. draft_fc, draft_down): BK=256, SK=3 fits 1 wave at 2 CTAs/SM.
  if ((M <= 16u) && (K % 256u == 0u) && (K >= 19968u) &&
      (grid_x * 3u <= 2u * num_sms) && (K / 256u >= 3u) && fits(3u)) {
    out_use_bk256 = true;
    out_sk = 3u;
    return;
  }

  out_use_bk256 = false;
  const uint32_t stages_128 = K / 128u;
  const uint32_t occ_ctas_per_sm = (M <= 16u) ? 4u : 3u;
  const uint32_t wave_slots = occ_ctas_per_sm * num_sms;

  if (grid_x * 4u <= wave_slots && stages_128 >= 4u && fits(4u)) {
    out_sk = 4u;
  } else if (grid_x * 3u <= wave_slots && stages_128 >= 3u && fits(3u)) {
    out_sk = 3u;
  } else if (grid_x * 2u <= wave_slots && stages_128 >= 2u && fits(2u)) {
    out_sk = 2u;
  } else {
    out_sk = 1u;
  }
}

inline void init_carveouts() {
  warm_sm_counts();
  ensure_max_shared_carveout<sm120_w4a16_swapab_kernel<1, 256, 1, true>>();
  ensure_max_shared_carveout<sm120_w4a16_swapab_kernel<2, 256, 1, true>>();
  ensure_max_shared_carveout<sm120_w4a16_swapab_kernel<1, 256, 2, true>>();
  ensure_max_shared_carveout<sm120_w4a16_swapab_kernel<2, 256, 2, true>>();
  ensure_max_shared_carveout<sm120_w4a16_swapab_kernel<1, 256, 3, true>>();
  ensure_max_shared_carveout<sm120_w4a16_swapab_kernel<2, 256, 3, true>>();
  ensure_max_shared_carveout<sm120_w4a16_swapab_kernel<1, 128, 1, true>>();
  ensure_max_shared_carveout<sm120_w4a16_swapab_kernel<2, 128, 1, true>>();
  ensure_max_shared_carveout<sm120_w4a16_swapab_kernel<4, 128, 1, true>>();
  ensure_max_shared_carveout<sm120_w4a16_swapab_kernel<1, 128, 2, true>>();
  ensure_max_shared_carveout<sm120_w4a16_swapab_kernel<2, 128, 2, true>>();
  ensure_max_shared_carveout<sm120_w4a16_swapab_kernel<4, 128, 2, true>>();
  ensure_max_shared_carveout<sm120_w4a16_swapab_kernel<1, 128, 3, true>>();
  ensure_max_shared_carveout<sm120_w4a16_swapab_kernel<2, 128, 3, true>>();
  ensure_max_shared_carveout<sm120_w4a16_swapab_kernel<4, 128, 3, true>>();
  ensure_max_shared_carveout<sm120_w4a16_swapab_kernel<1, 128, 4, true>>();
  ensure_max_shared_carveout<sm120_w4a16_swapab_kernel<2, 128, 4, true>>();
  ensure_max_shared_carveout<sm120_w4a16_swapab_kernel<4, 128, 4, true>>();
}

inline cudaError_t launch_w4a16_gemm(
    const bf16_t* act_bf16,
    const uint8_t* w_fp4,
    const uint8_t* w_sf,
    const float* w_global_scale,
    float* partials,
    int64_t partials_numel,
    bf16_t* out,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    int device_id,
    cudaStream_t stream) {
  const uint32_t grid_x = N / 64u;
  const uint32_t total_vec4 = (M * N) >> 2;
  bool use_bk256 = false;
  uint32_t sk = 1u;
  select_bk_sk(M, N, K, partials_numel, device_id, use_bk256, sk);

  auto dispatch = [&]<uint32_t NT, uint32_t BK, uint32_t SK>() -> cudaError_t {
    constexpr auto fn = sm120_w4a16_swapab_kernel<NT, BK, SK, true>;
    ensure_max_shared_carveout<fn>(stream);
    cudaError_t err = launch_kernel_pdl(
        dim3(grid_x, SK), dim3(128), stream, true, fn,
        act_bf16, w_fp4, w_sf, w_global_scale,
        (SK > 1) ? partials : static_cast<float*>(nullptr),
        out, M, N, K);
    if (err != cudaSuccess) return err;
    if constexpr (SK > 1) {
      return launch_kernel_pdl(
          dim3((total_vec4 + 255u) / 256u), dim3(256), stream, true,
          sm120_w4a16_splitk_reduce_bf16_kernel<SK, true>,
          static_cast<const float*>(partials), w_global_scale, out, M, N);
    }
    return cudaSuccess;
  };
  auto dispatch_nt_bk = [&]<uint32_t NT, uint32_t BK>() -> cudaError_t {
    if (sk == 1u)      return dispatch.template operator()<NT, BK, 1>();
    else if (sk == 2u) return dispatch.template operator()<NT, BK, 2>();
    else if (sk == 3u) return dispatch.template operator()<NT, BK, 3>();
    else {
      if constexpr (BK == 128) return dispatch.template operator()<NT, 128, 4>();
      else                     return dispatch.template operator()<NT, 256, 3>();
    }
  };

  if (M <= 8u) {
    return use_bk256 ? dispatch_nt_bk.template operator()<1, 256>()
                     : dispatch_nt_bk.template operator()<1, 128>();
  } else if (M <= 16u) {
    return use_bk256 ? dispatch_nt_bk.template operator()<2, 256>()
                     : dispatch_nt_bk.template operator()<2, 128>();
  }
  return dispatch_nt_bk.template operator()<4, 128>();
}

inline cudaError_t launch_w4a16_gemm_postnorm_res(
    const bf16_t* act_bf16,
    const uint8_t* w_fp4,
    const uint8_t* w_sf,
    const float* w_global_scale,
    const bf16_t* norm_w,
    const bf16_t* residual,
    float eps,
    float* partials,
    int64_t partials_numel,
    bf16_t* out,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    int device_id,
    cudaStream_t stream) {
  const uint32_t grid_x = N / 64u;
  bool use_bk256 = false;
  uint32_t sk = 1u;
  select_bk_sk(M, N, K, partials_numel, device_id, use_bk256, sk);

  auto launch = [&]<uint32_t NT, uint32_t BK, uint32_t SK>() -> cudaError_t {
    constexpr auto fn = sm120_w4a16_swapab_kernel<NT, BK, SK, true>;
    ensure_max_shared_carveout<fn>(stream);
    // Always pass out_bf16=nullptr so SK=1 also writes FP32 partials for the fused postnorm epilogue.
    cudaError_t err = launch_kernel_pdl(
        dim3(grid_x, SK), dim3(128), stream, true, fn,
        act_bf16, w_fp4, w_sf, w_global_scale,
        partials, static_cast<bf16_t*>(nullptr), M, N, K);
    if (err != cudaSuccess) return err;
    const float inv_h = 1.0f / static_cast<float>(N);
    if (N == 6656u) {
      return launch_kernel_pdl(
          dim3(M), dim3(512), stream, true,
          sm120_w4a16_splitk_reduce_postnorm_res_kernel<6656u, SK, true>,
          static_cast<const float*>(partials), w_global_scale,
          norm_w, residual, eps, inv_h, N, out, M);
    }
    return launch_kernel_pdl(
        dim3(M), dim3(512), stream, true,
        sm120_w4a16_splitk_reduce_postnorm_res_kernel<0u, SK, true>,
        static_cast<const float*>(partials), w_global_scale,
        norm_w, residual, eps, inv_h, N, out, M);
  };
  auto dispatch_nt_bk = [&]<uint32_t NT, uint32_t BK>() -> cudaError_t {
    if (sk == 4u) {
      if constexpr (BK == 128) return launch.template operator()<NT, 128, 4>();
      else                     return launch.template operator()<NT, 256, 3>();
    } else if (sk == 3u) {
      return launch.template operator()<NT, BK, 3>();
    } else if (sk == 2u) {
      return launch.template operator()<NT, BK, 2>();
    }
    return launch.template operator()<NT, BK, 1>();
  };

  if (M <= 8u) {
    return use_bk256 ? dispatch_nt_bk.template operator()<1, 256>()
                     : dispatch_nt_bk.template operator()<1, 128>();
  } else if (M <= 16u) {
    return use_bk256 ? dispatch_nt_bk.template operator()<2, 256>()
                     : dispatch_nt_bk.template operator()<2, 128>();
  }
  return dispatch_nt_bk.template operator()<4, 128>();
}

}  // namespace w4a16
}  // namespace blackwell_nvfp4
