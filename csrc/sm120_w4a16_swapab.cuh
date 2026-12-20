#pragma once
// Custom SM120a (Blackwell RTX PRO 6000) Small-M (1 <= M <= 32) Swap-AB + Split-K
// W4A16_NVFP4 GEMM + Fused Split-K Reduce / Post-Attn RMSNorm / Residual Add
// for Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2 (Tier 4C).
//
// Core SM120a Microarchitecture:
//   1. Zero-Shuffle Permutation-Matched m16n8k16.bf16:
//      Across K=64 (4 m16n8k16 steps), lane (g=lane>>2, t=lane&3) owns the exact 16
//      contiguous channels [16*t .. 16*t+15] in BOTH W and X -> 1-to-1 alignment with
//      NVFP4 group_size=16! One uint2 weight load + one e4m3 scale byte per lane.
//   2. CUDA 13.4 Native Direct BF16 Dequant:
//      cvt.rn.bf16x2.e4m3x2 + 8x cvt.rn.bf16x2.e2m1x2 + 8x mul.rn.bf16x2.
//      Mathematically exact (2-bit x 4-bit = 6-bit significand fits exactly in BF16's
//      8-bit significand, max 6*448 = 2688 << BF16 max, zero overflow/rounding error).
//   3. Zero-Bank-Conflict SMEM Strides + Plain cp.async (no L2::evict_first throttling):
//      B_N = 64 contiguous weight rows/CTA (4 warps x 16 rows, 0 Warp-Split-K):
//        BK=256 (NT<=2): sW stride 160B (32B mod 128 -> 0 LDS.64 conflicts),
//                        sB stride 264 BF16 (528B, 16B mod 32 -> 0 LDS.128 conflicts),
//                        39,424B SMEM -> 2 CTAs/SM (376 slots).
//        BK=128 (NT<=2): sW stride 96B, sB stride 136 BF16 (272B),
//                        22,016B SMEM -> 4 CTAs/SM (752 slots).
//        BK=128 (NT==4): 30,720B SMEM -> 3 CTAs/SM (564 slots).
//   4. Wave-Exact Split-K + Fused Post-Attn RMSNorm + Residual Add:
//      - attn_qkv_gate [8704, 6656]: BK=256, SK=2 (136*2=272 CTAs, 1 wave, 13 exact stages)
//      - attn_o_proj   [6656, 4096]: BK=128, SK=4 (104*4=416 CTAs, 1 wave, 8 exact stages)
//        + PDL-chained fused Split-K Reduce + post_attn_norm + residual add!
//      - wide shapes (draft_gate_up, lm_head): SK=1 direct BF16 store (zero partials!).
//   5. Zero Extra VRAM: consumes the exact raw [N, K/2] w_fp4, [N, K/16] w_sf, and
//      float32 w_global_scale already stashed by Tier 4B on ModelOptNvFp4A16LinearMethod.

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <mutex>

namespace muse_sm120_w4a16 {
using namespace sglang;
using namespace device;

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
}

template <auto Fn>
static inline void ensure_max_shared_carveout() {
  static std::once_flag once;
  std::call_once(once, []() {
    cudaFuncSetAttribute(
        reinterpret_cast<const void*>(Fn),
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared);
  });
}

// ============================================================================
// Core Kernel: Small-M Swap-AB + Split-K W4A16_NVFP4 GEMM (B_N = 64, 4 warps)
//   SPLIT_K == 1: writes directly to bf16_t* out (scaled by w_global_scale).
//   SPLIT_K  > 1: writes unscaled FP32 partials to [SPLIT_K, M, N] for PDL reduce.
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
  constexpr uint32_t BK_W_BYTES = BK >> 1;      // 128 (BK=256) or 64 (BK=128)
  constexpr uint32_t BK_SF_BYTES = BK >> 4;     // 16 (BK=256) or 8 (BK=128)
  constexpr uint32_t W_STRIDE = (BK == 256) ? 160u : 96u;    // mod 128 == +-32B -> 0 LDS.64 conflicts
  constexpr uint32_t B_STRIDE = BK + 8u;                      // (BK+8)*2 mod 32 == 16B -> 0 LDS.128 conflicts
  constexpr uint32_t HALVES = BK >> 6;          // 4 (BK=256) or 2 (BK=128)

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

  // Weight 16B cp.async geometry:
  //   BK=256: 8 threads/row -> 16 rows/pass -> 4 passes for 64 rows
  //   BK=128: 4 threads/row -> 32 rows/pass -> 2 passes for 64 rows
  constexpr uint32_t W_CHUNKS = BK_W_BYTES >> 4;         // 8 or 4
  constexpr uint32_t W_ROWS_PER_PASS = 128u / W_CHUNKS;  // 16 or 32
  const uint32_t w_row_in_pass = tid / W_CHUNKS;
  const uint32_t w_col16       = tid & (W_CHUNKS - 1u);
  const uint8_t* gW_base = w_fp4 + static_cast<size_t>(n0 + w_row_in_pass) * K_half + (w_col16 << 4);
  const uint8_t* gSF_base = w_sf + static_cast<size_t>(n0 + tid) * K_sf;

  // Activation 16B cp.async geometry (BF16 = 2B):
  //   BK=256: 32 chunks/row (512B) -> 4 rows/pass
  //   BK=128: 16 chunks/row (256B) -> 8 rows/pass
  constexpr uint32_t B_CHUNKS = (BK * 2u) >> 4;          // 32 or 16
  constexpr uint32_t B_ROWS_PER_PASS = 128u / B_CHUNKS;  // 4 or 8
  const uint32_t b_row_in_pass = tid / B_CHUNKS;
  const uint32_t b_col16       = tid & (B_CHUNKS - 1u);  // in 16B (= 8 BF16) units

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
      const uint32_t w_off  = (k64 << 5) + (t << 3);  // 32B/k64 + 8B*t
      const uint32_t sf_idx = (k64 << 2) + t;
      uint2 w_lo = *reinterpret_cast<const uint2*>(&sW[buf][row_lo][w_off]);
      uint2 w_hi = *reinterpret_cast<const uint2*>(&sW[buf][row_hi][w_off]);
      uint8_t sf_lo = sSFW[buf][row_lo][sf_idx];
      uint8_t sf_hi = sSFW[buf][row_hi][sf_idx];

      uint32_t wl[8], wh[8];
      dequant_nvfp4x16_to_bf16x16(wl, w_lo, sf_lo);
      dequant_nvfp4x16_to_bf16x16(wh, w_hi, sf_hi);

      const uint32_t b_off = (k64 << 6) + (t << 4);  // 64 BF16/k64 + 16 BF16*t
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
  } else {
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
}

// ============================================================================
// Split-K Reduce Kernels (plain BF16 or Fused Post-Attn RMSNorm + Residual Add)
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

template <uint32_t H, uint32_t SPLIT_K, bool PDL>
__global__ __launch_bounds__(512) void sm120_w4a16_splitk_reduce_postnorm_res_kernel(
    const float* __restrict__ partials,
    const float* __restrict__ w_global_scale_ptr,
    const bf16_t* __restrict__ norm_w,
    const bf16_t* __restrict__ residual,
    float eps,
    bf16_t* __restrict__ out,
    uint32_t M) {
  constexpr uint32_t NUM_BLOCKS = H / 16;
  __shared__ float warp_sums[16];

  const uint32_t m = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;

  PDLWaitPrimary<PDL>();

  float v[16];
  float sum_sq = 0.0f;
  if (tid < NUM_BLOCKS) {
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
      warp_sums[0] = rsqrtf(ws * (1.0f / static_cast<float>(H)) + eps);
    }
  }
  __syncthreads();

  PDLTriggerSecondary<PDL>();

  if (tid < NUM_BLOCKS) {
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
// TVM-FFI Host Dispatch Wrappers
// ============================================================================
static inline void check_byte_tensor(tvm::ffi::TensorView t, const char* name) {
  CHECK_HOST(t.is_contiguous()) << name << " must be contiguous";
  CHECK_HOST(t.device().device_type == kDLCUDA) << name << " must be on CUDA";
  CHECK_HOST(t.dtype().bits == 8) << name << " must be 8-bit";
}

static inline void check_scalar_f32(tvm::ffi::TensorView t, const char* name) {
  CHECK_HOST(t.numel() == 1) << name << " must have 1 element";
  CHECK_HOST(t.device().device_type == kDLCUDA) << name << " must be on CUDA";
  CHECK_HOST(t.dtype().bits == 32 && t.dtype().code == kDLFloat) << name << " must be float32";
}

struct MuseSm120W4A16Ops {
  static void init_carveouts() {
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

  static void w4a16_gemm(
      tvm::ffi::TensorView act_bf16,
      tvm::ffi::TensorView w_fp4,
      tvm::ffi::TensorView w_sf,
      tvm::ffi::TensorView w_global_scale,
      tvm::ffi::TensorView partials,
      tvm::ffi::TensorView out) {
    using namespace host;
    auto dev = SymbolicDevice{};
    dev.set_options<kDLCUDA>();
    auto rows = SymbolicSize{"M"};
    auto cols = SymbolicSize{"K"};
    auto nout = SymbolicSize{"N"};
    TensorMatcher({rows, cols}).with_dtype<bf16_t>().with_device(dev).verify(act_bf16);
    check_byte_tensor(w_fp4, "w_fp4");
    check_byte_tensor(w_sf, "w_sf");
    check_scalar_f32(w_global_scale, "w_global_scale");
    TensorMatcher({rows, nout}).with_dtype<bf16_t>().with_device(dev).verify(out);

    const uint32_t M = static_cast<uint32_t>(rows.unwrap());
    const uint32_t K = static_cast<uint32_t>(cols.unwrap());
    const uint32_t N = static_cast<uint32_t>(nout.unwrap());
    CHECK_HOST(M >= 1 && M <= 32) << "M must be in [1, 32], got " << M;
    CHECK_HOST(N % 64 == 0 && K % 128 == 0) << "N%64 and K%128 required";
    CHECK_HOST(w_fp4.size(0) == N && w_fp4.size(1) == K / 2) << "w_fp4 shape mismatch";
    CHECK_HOST(w_sf.size(0) == N && w_sf.size(1) == K / 16) << "w_sf shape mismatch";

    const uint32_t grid_x = N / 64u;
    const uint32_t total_vec4 = (M * N) >> 2;

    // Wave-exact (BK, SK) selection across all Muse-Glimmer & DFlash-2 W4A16 shapes:
    //   - Large N (grid_x >= 188, e.g. draft_gate_up 624, lm_head 3157): SK = 1 (zero partials!)
    //   - attn_qkv_gate (grid_x == 136, K == 6656): BK = 128, SK = 4
    //       (544 CTAs across 188 SMs = 1.037x wave balance, 52/4 = 13 exact stages/CTA!)
    //   - attn_o_proj (grid_x == 104, K == 4096) & small grid_x <= 96 (draft q/k/v): BK = 128, SK = 4
    //   - Long K (draft_fc 104x33280, draft_down 104x19968):
    //       M <= 16: BK = 256, SK = 3 (312 CTAs, 1 wave at 2 CTAs/SM)
    //       M >  16: BK = 128, SK = 4 (416 CTAs, 1 wave at 3 CTAs/SM)
    const bool use_bk256 = (M <= 16) && (K % 256 == 0) && (grid_x >= 188 || (grid_x <= 104 && K >= 19968));
    uint32_t sk = 1;
    if (grid_x >= 188) {
      sk = 1;
    } else if (use_bk256) {
      sk = 3u;
    } else {
      sk = (K / 128 >= 4) ? 4u : 2u;
    }
    if (sk > 1) {
      CHECK_HOST(partials.is_contiguous() && partials.dtype().code == kDLFloat && partials.dtype().bits == 32)
          << "partials must be contiguous float32";
      CHECK_HOST(partials.numel() >= static_cast<int64_t>(sk * M * N)) << "partials too small";
    }

    auto dispatch = [&]<uint32_t NT, uint32_t BK, uint32_t SK>() {
      constexpr auto fn = sm120_w4a16_swapab_kernel<NT, BK, SK, true>;
      ensure_max_shared_carveout<fn>();
      LaunchKernel({grid_x, SK}, 128, dev.unwrap()).enable_pdl(true)(
          fn,
          static_cast<const bf16_t*>(act_bf16.data_ptr()),
          static_cast<const uint8_t*>(w_fp4.data_ptr()),
          static_cast<const uint8_t*>(w_sf.data_ptr()),
          static_cast<const float*>(w_global_scale.data_ptr()),
          (SK > 1) ? static_cast<float*>(partials.data_ptr()) : nullptr,
          static_cast<bf16_t*>(out.data_ptr()),
          M, N, K);
      if constexpr (SK > 1) {
        LaunchKernel({(total_vec4 + 255u) / 256u}, 256, dev.unwrap()).enable_pdl(true)(
            sm120_w4a16_splitk_reduce_bf16_kernel<SK, true>,
            static_cast<const float*>(partials.data_ptr()),
            static_cast<const float*>(w_global_scale.data_ptr()),
            static_cast<bf16_t*>(out.data_ptr()),
            M, N);
      }
    };

    auto dispatch_nt_bk = [&]<uint32_t NT, uint32_t BK>() {
      if (sk == 1) {
        dispatch.template operator()<NT, BK, 1>();
      } else if (sk == 2) {
        dispatch.template operator()<NT, BK, 2>();
      } else if (sk == 3) {
        dispatch.template operator()<NT, BK, 3>();
      } else {
        if constexpr (BK == 128) {
          dispatch.template operator()<NT, 128, 4>();
        } else {
          dispatch.template operator()<NT, 256, 3>();
        }
      }
    };

    if (M <= 8) {
      if (use_bk256) dispatch_nt_bk.template operator()<1, 256>();
      else           dispatch_nt_bk.template operator()<1, 128>();
    } else if (M <= 16) {
      if (use_bk256) dispatch_nt_bk.template operator()<2, 256>();
      else           dispatch_nt_bk.template operator()<2, 128>();
    } else {
      dispatch_nt_bk.template operator()<4, 128>();
    }
  }

  // Fused o_proj [6656, 4096] + post_attn_norm (RMSNorm) + residual add (1 <= M <= 32).
  static void o_proj_postnorm_res(
      tvm::ffi::TensorView act_bf16,
      tvm::ffi::TensorView w_fp4,
      tvm::ffi::TensorView w_sf,
      tvm::ffi::TensorView w_global_scale,
      tvm::ffi::TensorView norm_w,
      tvm::ffi::TensorView residual,
      double eps,
      tvm::ffi::TensorView partials,
      tvm::ffi::TensorView out) {
    using namespace host;
    auto dev = SymbolicDevice{};
    dev.set_options<kDLCUDA>();
    auto rows = SymbolicSize{"M"};
    TensorMatcher({rows, 4096}).with_dtype<bf16_t>().with_device(dev).verify(act_bf16);
    check_byte_tensor(w_fp4, "w_fp4");
    check_byte_tensor(w_sf, "w_sf");
    check_scalar_f32(w_global_scale, "w_global_scale");
    TensorMatcher({6656}).with_dtype<bf16_t>().with_device(dev).verify(norm_w);
    TensorMatcher({rows, 6656}).with_dtype<bf16_t>().with_device(dev).verify(residual);
    TensorMatcher({rows, 6656}).with_dtype<bf16_t>().with_device(dev).verify(out);

    const uint32_t M = static_cast<uint32_t>(rows.unwrap());
    CHECK_HOST(M >= 1 && M <= 32) << "M must be in [1, 32], got " << M;
    CHECK_HOST(w_fp4.size(0) == 6656 && w_fp4.size(1) == 2048) << "o_proj w_fp4 mismatch";
    CHECK_HOST(w_sf.size(0) == 6656 && w_sf.size(1) == 256) << "o_proj w_sf mismatch";
    CHECK_HOST(partials.is_contiguous() && partials.dtype().code == kDLFloat && partials.dtype().bits == 32)
        << "partials must be contiguous float32";
    CHECK_HOST(partials.numel() >= static_cast<int64_t>(4 * M * 6656)) << "partials too small";

    constexpr uint32_t grid_x = 6656 / 64;  // 104 N-tiles x 4 SPLIT_K = 416 CTAs (1 wave!)
    constexpr uint32_t SK = 4;

    auto launch = [&]<uint32_t NT>() {
      constexpr auto fn = sm120_w4a16_swapab_kernel<NT, 128, SK, true>;
      ensure_max_shared_carveout<fn>();
      LaunchKernel({grid_x, SK}, 128, dev.unwrap()).enable_pdl(true)(
          fn,
          static_cast<const bf16_t*>(act_bf16.data_ptr()),
          static_cast<const uint8_t*>(w_fp4.data_ptr()),
          static_cast<const uint8_t*>(w_sf.data_ptr()),
          static_cast<const float*>(w_global_scale.data_ptr()),
          static_cast<float*>(partials.data_ptr()),
          nullptr,
          M, 6656u, 4096u);
      LaunchKernel({M}, 512, dev.unwrap()).enable_pdl(true)(
          sm120_w4a16_splitk_reduce_postnorm_res_kernel<6656, SK, true>,
          static_cast<const float*>(partials.data_ptr()),
          static_cast<const float*>(w_global_scale.data_ptr()),
          static_cast<const bf16_t*>(norm_w.data_ptr()),
          static_cast<const bf16_t*>(residual.data_ptr()),
          static_cast<float>(eps),
          static_cast<bf16_t*>(out.data_ptr()),
          M);
    };
    if (M <= 8) {
      launch.template operator()<1>();
    } else if (M <= 16) {
      launch.template operator()<2>();
    } else {
      launch.template operator()<4>();
    }
  }
};

}  // namespace muse_sm120_w4a16
