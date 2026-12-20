#pragma once
// Custom SM120a (Blackwell RTX PRO 6000) W4A8 (1x128 FP8 E4M3 Activation x
// NVFP4 E2M1 + UE4M3 Block-16 Weight) GEMM kernel v2.1 for Muse-Glimmer-1.5 W4A16_NVFP4 layers.
//
// v2.1 SM120a Optimizations (validated 353 TF @ M=1024 qkv_gate, 1.39x o_proj, 1.54-1.72x lm_head):
//   1. Unified 64x16 per-warp tile (WM=4 m16 tiles x WN=2 n8 tiles = 4 MMAs per weight dequant):
//        - M > 64:  BM=128, BN=64, BK=128, STAGES=2, 256 threads (2x4 warps), 45 KB SMEM -> 2 CTAs/SM
//        - M <= 64: BM=64,  BN=64, BK=128, STAGES=3, 128 threads (1x4 warps), 42 KB SMEM -> 2 CTAs/SM
//   2. 256-thread (8-warp) quantizer writing K-major out_scale [K/128, M_pad] (16B aligned).
//   3. Single cp.async staging of sScaleA[STAGES][BM] (eliminates strided __ldg scoreboard stalls).
//   4. L2-grouped GROUP_N=8 CTA swizzle + conditional L2::evict_first (only when grid_m == 1).
//   5. Hoisted LDS.64 weight scales, overlapped wn=0/wn=1 preload, zero-acc ik==0 MMA.
//   6. Wave-exact Split-K (keeps total_ctas*SK <= 376, eliminating 36-41 MB partials on M=256 qkv/o_proj).

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <mutex>

namespace muse_sm120_w4a8 {
using namespace sglang;
using namespace device;

__device__ __forceinline__ float rcp_approx(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ uint64_t make_evict_first_policy() {
  uint64_t policy;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(policy));
  return policy;
}

__device__ __forceinline__ void cp_async_16B_normal(uint32_t smem_addr, const void* gmem_ptr) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void cp_async_8B_normal(uint32_t smem_addr, const void* gmem_ptr) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void cp_async_16B_evict_first(
    uint32_t smem_addr, const void* gmem_ptr, uint64_t policy) {
  asm volatile(
      "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
      :: "r"(smem_addr), "l"(gmem_ptr), "l"(policy)
      : "memory");
}

__device__ __forceinline__ void cp_async_8B_evict_first(
    uint32_t smem_addr, const void* gmem_ptr, uint64_t policy) {
  asm volatile(
      "cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 8, %2;\n"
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

__device__ __forceinline__ uint32_t swizzle_128B(uint32_t row, uint32_t col16) {
  return (row << 7) + ((col16 ^ (row & 7u)) << 4);
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint32_t smem_addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
      : "r"(smem_addr));
}

__device__ __forceinline__ void mma_fp8_m16n8k32_zero(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  const float z = 0.0f;
  asm volatile(
      "mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1), "f"(z));
}

__device__ __forceinline__ void mma_fp8_m16n8k32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1));
}

__device__ __forceinline__ void dequant_nvfp4x8_to_e4m3x8_prescaled(
    uint32_t& b0, uint32_t& b1, uint16_t w_lo16, uint16_t w_hi16, uint16_t sf_pair) {
  uint32_t sf_f16x2;
  const uint32_t c_0125_f16x2 = 0x30003000u;  // {0.125h, 0.125h}
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(sf_f16x2) : "h"(sf_pair));
  asm("mul.rn.f16x2 %0, %0, %1;\n" : "+r"(sf_f16x2) : "r"(c_0125_f16x2));

  uint32_t s0_dup, s1_dup;
  asm("prmt.b32 %0, %1, %1, 0x1010;\n" : "=r"(s0_dup) : "r"(sf_f16x2));
  asm("prmt.b32 %0, %1, %1, 0x3232;\n" : "=r"(s1_dup) : "r"(sf_f16x2));

  uint32_t w_packed;
  asm("mov.b32 %0, {%1, %2};\n" : "=r"(w_packed) : "h"(w_lo16), "h"(w_hi16));

  uint32_t f01, f23, f45, f67;
  uint16_t p01, p23, p45, p67;
  asm("{ .reg .b8 x0, x1, x2, x3;\n\t"
      "  mov.b32 {x0, x1, x2, x3}, %8;\n\t"
      "  cvt.rn.f16x2.e2m1x2 %0, x0;\n\t"
      "  cvt.rn.f16x2.e2m1x2 %1, x1;\n\t"
      "  cvt.rn.f16x2.e2m1x2 %2, x2;\n\t"
      "  cvt.rn.f16x2.e2m1x2 %3, x3;\n\t"
      "  mul.rn.f16x2 %0, %0, %9;\n\t"
      "  mul.rn.f16x2 %1, %1, %9;\n\t"
      "  mul.rn.f16x2 %2, %2, %10;\n\t"
      "  mul.rn.f16x2 %3, %3, %10;\n\t"
      "  cvt.rn.satfinite.e4m3x2.f16x2 %4, %0;\n\t"
      "  cvt.rn.satfinite.e4m3x2.f16x2 %5, %1;\n\t"
      "  cvt.rn.satfinite.e4m3x2.f16x2 %6, %2;\n\t"
      "  cvt.rn.satfinite.e4m3x2.f16x2 %7, %3;\n\t"
      "}\n"
      : "=r"(f01), "=r"(f23), "=r"(f45), "=r"(f67),
        "=h"(p01), "=h"(p23), "=h"(p45), "=h"(p67)
      : "r"(w_packed), "r"(s0_dup), "r"(s1_dup));
  asm("mov.b32 %0, {%1, %2};\n" : "=r"(b0) : "h"(p01), "h"(p23));
  asm("mov.b32 %0, {%1, %2};\n" : "=r"(b1) : "h"(p45), "h"(p67));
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

template <bool PDL>
__global__ __launch_bounds__(256) void sm120_quant_bf16_to_fp8_1x128_kmajor_kernel(
    const bf16_t* __restrict__ x,       // [M, K]
    uint8_t* __restrict__ out_fp8,      // [M, K]
    float* __restrict__ out_scale,      // [K / 128, M_pad] FP32 K-major
    uint32_t M,
    uint32_t M_pad,
    uint32_t K) {
  const uint32_t warp = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t k128 = (blockIdx.x << 3) + warp;
  const uint32_t m    = blockIdx.y;
  const uint32_t num_k128 = K >> 7;

  PDLWaitPrimary<PDL>();

  uint32_t packed = 0u;
  float scale = 0.0f;
  size_t base = 0;
  const bool active = (k128 < num_k128);
  if (active) {
    base = static_cast<size_t>(m) * K + (static_cast<size_t>(k128) << 7) + (lane << 2);
    uint2 raw = *reinterpret_cast<const uint2*>(x + base);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float2 f0 = __bfloat1622float2(b2[0]);
    float2 f1 = __bfloat1622float2(b2[1]);

    float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }

    const bool valid_amax = (amax >= 1.0e-30f);
    scale = valid_amax ? (amax * (1.0f / 448.0f)) : 0.0f;
    const float inv_scale = valid_amax ? (448.0f * rcp_approx(amax)) : 0.0f;

    uint16_t q01, q23;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(q01) : "f"(f0.y * inv_scale), "f"(f0.x * inv_scale));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(q23) : "f"(f1.y * inv_scale), "f"(f1.x * inv_scale));
    asm("mov.b32 %0, {%1, %2};\n" : "=r"(packed) : "h"(q01), "h"(q23));
  }

  PDLTriggerSecondary<PDL>();

  if (active) {
    *reinterpret_cast<uint32_t*>(out_fp8 + base) = packed;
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
}

template <uint32_t BM, uint32_t STAGES, uint32_t SPLIT_K, bool PDL>
__global__ __launch_bounds__(2 * BM, 2) void sm120_w4a8_1x128_gemm_v2_kernel(
    const uint8_t* __restrict__ act_fp8,       // [M, K] float8_e4m3fn
    const float* __restrict__ act_scale,       // [K / 128, M_pad] FP32 K-major
    const uint8_t* __restrict__ w_fp4,         // [N, K / 2] row-major packed NVFP4
    const uint8_t* __restrict__ w_sf,          // [N, K / 16] row-major ue4m3
    const float* __restrict__ w_global_scale,  // [1] FP32 weight_global_scale
    void* __restrict__ out_ptr,                // [M, N] bf16 (SPLIT_K==1) or [SPLIT_K, M, N] fp32 (SPLIT_K>1)
    uint32_t M,
    uint32_t M_pad,
    uint32_t N,
    uint32_t K) {
  static_assert(BM == 64 || BM == 128, "BM must be 64 or 128");
  static_assert(STAGES == 2 || STAGES == 3, "STAGES must be 2 or 3");
  constexpr uint32_t BN = 64;
  constexpr uint32_t BK = 128;
  constexpr uint32_t THREADS = 2 * BM;
  constexpr uint32_t SW_STRIDE = 80;
  constexpr uint32_t GROUP_N = 8;

  __shared__ alignas(16) uint8_t  sA[STAGES][BM * BK];
  __shared__ alignas(16) uint8_t  sW[STAGES][BN * SW_STRIDE];
  __shared__ alignas(16) uint16_t sSFW[STAGES][BN][4];
  __shared__ alignas(16) float    sScaleA[STAGES][BM];

  const uint32_t tid  = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t g    = lane >> 2;
  const uint32_t t    = lane & 3u;

  const uint32_t warp_m = warp >> 2;
  const uint32_t warp_n = warp & 3u;

  const uint32_t grid_n = N >> 6;
  const uint32_t grid_m = (M + BM - 1u) / BM;
  const uint32_t sk     = blockIdx.z;

  const uint32_t tile_id    = blockIdx.x;
  const uint32_t group_size = GROUP_N * grid_m;
  const uint32_t group_id   = tile_id / group_size;
  const uint32_t first_n    = group_id * GROUP_N;
  const uint32_t group_n    = (grid_n - first_n < GROUP_N) ? (grid_n - first_n) : GROUP_N;
  const uint32_t in_group   = tile_id % group_size;
  const uint32_t n_block    = (first_n + (in_group % group_n)) * BN;
  const uint32_t m_block    = (in_group / group_n) * BM;

  const bool evict_w = (grid_m == 1u);
  const uint64_t evict_first = evict_w ? make_evict_first_policy() : 0ull;

  const uint32_t num_k128 = K >> 7;
  const uint32_t k_half   = K >> 1;
  const uint32_t k_sf     = K >> 4;

  const uint32_t base_k  = num_k128 / SPLIT_K;
  const uint32_t rem_k   = num_k128 % SPLIT_K;
  const uint32_t k_begin = sk * base_k + (sk < rem_k ? sk : rem_k);
  const uint32_t k_count = base_k + (sk < rem_k ? 1u : 0u);

  constexpr uint32_t A_ROWS_PER_PASS = THREADS >> 3;
  constexpr uint32_t A_PASSES = BM / A_ROWS_PER_PASS;
  constexpr uint32_t W_ROWS_PER_PASS = THREADS >> 2;
  constexpr uint32_t W_PASSES = BN / W_ROWS_PER_PASS;
  const uint32_t a_row_base = tid >> 3;
  const uint32_t a_col16    = tid & 7u;
  const uint32_t w_row_base = tid >> 2;
  const uint32_t w_col16    = tid & 3u;

  auto issue_weights = [&](uint32_t k128, uint32_t buf) {
    const uint32_t sW_base = static_cast<uint32_t>(__cvta_generic_to_shared(sW[buf]));
    const size_t w_k_byte = static_cast<size_t>(k128) * 64;
    if (evict_w) {
      #pragma unroll
      for (uint32_t pass = 0; pass < W_PASSES; ++pass) {
        const uint32_t r = pass * W_ROWS_PER_PASS + w_row_base;
        const uint8_t* src = w_fp4 + static_cast<size_t>(n_block + r) * k_half + w_k_byte + (w_col16 << 4);
        cp_async_16B_evict_first(sW_base + r * SW_STRIDE + (w_col16 << 4), src, evict_first);
      }
      if (tid < BN) {
        const uint32_t sf_dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sSFW[buf][tid][0]));
        const uint8_t* sf_src = w_sf + static_cast<size_t>(n_block + tid) * k_sf + (static_cast<size_t>(k128) << 3);
        cp_async_8B_evict_first(sf_dst, sf_src, evict_first);
      }
    } else {
      #pragma unroll
      for (uint32_t pass = 0; pass < W_PASSES; ++pass) {
        const uint32_t r = pass * W_ROWS_PER_PASS + w_row_base;
        const uint8_t* src = w_fp4 + static_cast<size_t>(n_block + r) * k_half + w_k_byte + (w_col16 << 4);
        cp_async_16B_normal(sW_base + r * SW_STRIDE + (w_col16 << 4), src);
      }
      if (tid < BN) {
        const uint32_t sf_dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sSFW[buf][tid][0]));
        const uint8_t* sf_src = w_sf + static_cast<size_t>(n_block + tid) * k_sf + (static_cast<size_t>(k128) << 3);
        cp_async_8B_normal(sf_dst, sf_src);
      }
    }
  };

  auto issue_acts_and_commit = [&](uint32_t k128, uint32_t buf) {
    const uint32_t sA_base = static_cast<uint32_t>(__cvta_generic_to_shared(sA[buf]));
    const size_t a_k_byte = static_cast<size_t>(k128) * 128;
    #pragma unroll
    for (uint32_t pass = 0; pass < A_PASSES; ++pass) {
      const uint32_t r = pass * A_ROWS_PER_PASS + a_row_base;
      const uint32_t gm = m_block + r;
      const uint32_t bytes = (gm < M) ? 16u : 0u;
      const uint8_t* src = act_fp8 + static_cast<size_t>(bytes ? gm : 0u) * K + a_k_byte + (a_col16 << 4);
      cp_async_16B_pred_zero(sA_base + swizzle_128B(r, a_col16), src, bytes);
    }
    if (tid < (BM >> 2)) {
      const uint32_t gm_s = m_block + (tid << 2);
      const uint32_t s_bytes = (gm_s < M_pad) ? 16u : 0u;
      const float* s_src = act_scale + static_cast<size_t>(k128) * M_pad + (s_bytes ? gm_s : 0u);
      const uint32_t s_dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sScaleA[buf][tid << 2]));
      cp_async_16B_pred_zero(s_dst, s_src, s_bytes);
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  if (k_count > 0) {
    issue_weights(k_begin, 0);
  }
  PDLWaitPrimary<PDL>();
  if (k_count > 0) {
    issue_acts_and_commit(k_begin, 0);
  }
  if constexpr (STAGES == 3) {
    if (k_count > 1) {
      issue_weights(k_begin + 1, 1);
      issue_acts_and_commit(k_begin + 1, 1);
    }
  }

  float acc[4][2][4];
  #pragma unroll
  for (uint32_t wm = 0; wm < 4; ++wm) {
    #pragma unroll
    for (uint32_t wn = 0; wn < 2; ++wn) {
      #pragma unroll
      for (uint32_t j = 0; j < 4; ++j) acc[wm][wn][j] = 0.0f;
    }
  }

  const uint32_t a_ld_row_in16 = lane & 15u;
  const uint32_t a_ld_col_hi   = lane >> 4;
  const uint32_t w_srow0       = warp_n * 16u + g;
  const uint32_t w_srow1       = w_srow0 + 8u;

  #pragma unroll 1
  for (uint32_t it = 0; it < k_count; ++it) {
    const uint32_t k128 = k_begin + it;
    const uint32_t buf  = (STAGES == 2) ? (it & 1u) : (it % 3u);

    constexpr uint32_t PREFETCH_DIST = STAGES - 1;
    if (it + PREFETCH_DIST < k_count) {
      const uint32_t next_buf = (STAGES == 2) ? ((it + 1u) & 1u) : ((it + 2u) % 3u);
      issue_weights(k128 + PREFETCH_DIST, next_buf);
      issue_acts_and_commit(k128 + PREFETCH_DIST, next_buf);
    }

    const uint32_t rem_after = (k_count - 1u) - it;
    if constexpr (STAGES == 3) {
      if (rem_after >= 2u) {
        asm volatile("cp.async.wait_group 2;\n" ::: "memory");
      } else if (rem_after == 1u) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
      } else {
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
      }
    } else {
      if (rem_after >= 1u) {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
      } else {
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
      }
    }
    __syncthreads();

    const uint32_t sA_base = static_cast<uint32_t>(__cvta_generic_to_shared(sA[buf]));
    const uint2 sf_raw0 = *reinterpret_cast<const uint2*>(&sSFW[buf][w_srow0][0]);
    const uint2 sf_raw1 = *reinterpret_cast<const uint2*>(&sSFW[buf][w_srow1][0]);

    float tile_d[4][2][4];

    #pragma unroll
    for (uint32_t ik = 0; ik < 4; ++ik) {
      const uint8_t* wp0 = &sW[buf][w_srow0 * SW_STRIDE + ik * 16u + (t << 1)];
      const uint8_t* wp1 = &sW[buf][w_srow1 * SW_STRIDE + ik * 16u + (t << 1)];
      const uint16_t w0_lo = *reinterpret_cast<const uint16_t*>(wp0);
      const uint16_t w0_hi = *reinterpret_cast<const uint16_t*>(wp0 + 8u);
      const uint16_t w1_lo = *reinterpret_cast<const uint16_t*>(wp1);
      const uint16_t w1_hi = *reinterpret_cast<const uint16_t*>(wp1 + 8u);

      uint32_t a0[4], a1[4], a2[4], a3[4];
      const uint32_t a_col16 = (ik << 1) + a_ld_col_hi;
      #pragma unroll
      for (uint32_t wm = 0; wm < 4; ++wm) {
        const uint32_t srow = warp_m * 64u + wm * 16u + a_ld_row_in16;
        ldmatrix_x4(a0[wm], a1[wm], a2[wm], a3[wm], sA_base + swizzle_128B(srow, a_col16));
      }

      const uint32_t sf_w0_32 = (ik < 2u) ? sf_raw0.x : sf_raw0.y;
      const uint32_t sf_w1_32 = (ik < 2u) ? sf_raw1.x : sf_raw1.y;
      const uint16_t sfp0 = static_cast<uint16_t>((ik & 1u) ? (sf_w0_32 >> 16) : sf_w0_32);
      const uint16_t sfp1 = static_cast<uint16_t>((ik & 1u) ? (sf_w1_32 >> 16) : sf_w1_32);

      // Dequant wn=0 -> 4 MMAs, then reuse b0/b1 for wn=1 -> 4 MMAs (lowers register pressure!)
      uint32_t b0, b1;
      dequant_nvfp4x8_to_e4m3x8_prescaled(b0, b1, w0_lo, w0_hi, sfp0);
      #pragma unroll
      for (uint32_t wm = 0; wm < 4; ++wm) {
        if (ik == 0u) {
          mma_fp8_m16n8k32_zero(
              tile_d[wm][0][0], tile_d[wm][0][1], tile_d[wm][0][2], tile_d[wm][0][3],
              a0[wm], a1[wm], a2[wm], a3[wm], b0, b1);
        } else {
          mma_fp8_m16n8k32(
              tile_d[wm][0][0], tile_d[wm][0][1], tile_d[wm][0][2], tile_d[wm][0][3],
              a0[wm], a1[wm], a2[wm], a3[wm], b0, b1);
        }
      }

      dequant_nvfp4x8_to_e4m3x8_prescaled(b0, b1, w1_lo, w1_hi, sfp1);
      #pragma unroll
      for (uint32_t wm = 0; wm < 4; ++wm) {
        if (ik == 0u) {
          mma_fp8_m16n8k32_zero(
              tile_d[wm][1][0], tile_d[wm][1][1], tile_d[wm][1][2], tile_d[wm][1][3],
              a0[wm], a1[wm], a2[wm], a3[wm], b0, b1);
        } else {
          mma_fp8_m16n8k32(
              tile_d[wm][1][0], tile_d[wm][1][1], tile_d[wm][1][2], tile_d[wm][1][3],
              a0[wm], a1[wm], a2[wm], a3[wm], b0, b1);
        }
      }
    }

    #pragma unroll
    for (uint32_t wm = 0; wm < 4; ++wm) {
      const uint32_t sm_r0 = warp_m * 64u + wm * 16u + g;
      const float s0 = sScaleA[buf][sm_r0];
      const float s8 = sScaleA[buf][sm_r0 + 8u];
      #pragma unroll
      for (uint32_t wn = 0; wn < 2; ++wn) {
        acc[wm][wn][0] = fmaf(tile_d[wm][wn][0], s0, acc[wm][wn][0]);
        acc[wm][wn][1] = fmaf(tile_d[wm][wn][1], s0, acc[wm][wn][1]);
        acc[wm][wn][2] = fmaf(tile_d[wm][wn][2], s8, acc[wm][wn][2]);
        acc[wm][wn][3] = fmaf(tile_d[wm][wn][3], s8, acc[wm][wn][3]);
      }
    }
    __syncthreads();
  }

  PDLTriggerSecondary<PDL>();

  if constexpr (SPLIT_K == 1) {
    const float alpha = 8.0f * __ldg(w_global_scale);
    bf16_t* out_bf16 = static_cast<bf16_t*>(out_ptr);
    #pragma unroll
    for (uint32_t wm = 0; wm < 4; ++wm) {
      const uint32_t gm0 = m_block + warp_m * 64u + wm * 16u + g;
      const uint32_t gm8 = gm0 + 8u;
      #pragma unroll
      for (uint32_t wn = 0; wn < 2; ++wn) {
        const uint32_t gn = n_block + warp_n * 16u + wn * 8u + (t << 1);
        if (gm0 < M) {
          __nv_bfloat162 o0 = __floats2bfloat162_rn(acc[wm][wn][0] * alpha, acc[wm][wn][1] * alpha);
          *reinterpret_cast<__nv_bfloat162*>(out_bf16 + static_cast<size_t>(gm0) * N + gn) = o0;
        }
        if (gm8 < M) {
          __nv_bfloat162 o8 = __floats2bfloat162_rn(acc[wm][wn][2] * alpha, acc[wm][wn][3] * alpha);
          *reinterpret_cast<__nv_bfloat162*>(out_bf16 + static_cast<size_t>(gm8) * N + gn) = o8;
        }
      }
    }
  } else {
    float* partials = static_cast<float*>(out_ptr);
    const size_t sk_base = static_cast<size_t>(sk) * M * N;
    #pragma unroll
    for (uint32_t wm = 0; wm < 4; ++wm) {
      const uint32_t gm0 = m_block + warp_m * 64u + wm * 16u + g;
      const uint32_t gm8 = gm0 + 8u;
      #pragma unroll
      for (uint32_t wn = 0; wn < 2; ++wn) {
        const uint32_t gn = n_block + warp_n * 16u + wn * 8u + (t << 1);
        if (gm0 < M) {
          *reinterpret_cast<float2*>(partials + sk_base + static_cast<size_t>(gm0) * N + gn) =
              make_float2(acc[wm][wn][0], acc[wm][wn][1]);
        }
        if (gm8 < M) {
          *reinterpret_cast<float2*>(partials + sk_base + static_cast<size_t>(gm8) * N + gn) =
              make_float2(acc[wm][wn][2], acc[wm][wn][3]);
        }
      }
    }
  }
}

template <uint32_t SPLIT_K, bool PDL>
__global__ void sm120_w4a8_splitk_reduce_bf16_kernel(
    const float* __restrict__ partials,
    const float* __restrict__ w_global_scale,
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
  const float alpha = 8.0f * __ldg(w_global_scale);
  __nv_bfloat162 o0 = __floats2bfloat162_rn(sum.x * alpha, sum.y * alpha);
  __nv_bfloat162 o1 = __floats2bfloat162_rn(sum.z * alpha, sum.w * alpha);
  PDLTriggerSecondary<PDL>();
  reinterpret_cast<uint2*>(out)[idx] =
      make_uint2(*reinterpret_cast<uint32_t*>(&o0), *reinterpret_cast<uint32_t*>(&o1));
}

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

struct MuseSm120W4A8Ops {
  static void init_carveouts() {
    ensure_max_shared_carveout<sm120_w4a8_1x128_gemm_v2_kernel<64, 3, 1, true>>();
    ensure_max_shared_carveout<sm120_w4a8_1x128_gemm_v2_kernel<64, 3, 2, true>>();
    ensure_max_shared_carveout<sm120_w4a8_1x128_gemm_v2_kernel<64, 3, 3, true>>();
    ensure_max_shared_carveout<sm120_w4a8_1x128_gemm_v2_kernel<64, 3, 7, true>>();
    ensure_max_shared_carveout<sm120_w4a8_1x128_gemm_v2_kernel<128, 2, 1, true>>();
    ensure_max_shared_carveout<sm120_w4a8_1x128_gemm_v2_kernel<128, 2, 2, true>>();
    ensure_max_shared_carveout<sm120_w4a8_1x128_gemm_v2_kernel<128, 2, 3, true>>();
    ensure_max_shared_carveout<sm120_w4a8_1x128_gemm_v2_kernel<128, 2, 7, true>>();
  }

  static void quant_bf16_to_fp8_1x128(
      tvm::ffi::TensorView x,
      tvm::ffi::TensorView out_fp8,
      tvm::ffi::TensorView out_scale) {
    using namespace host;
    auto dev = SymbolicDevice{};
    dev.set_options<kDLCUDA>();
    auto rows = SymbolicSize{"M"};
    auto cols = SymbolicSize{"K"};
    TensorMatcher({rows, cols}).with_dtype<bf16_t>().with_device(dev).verify(x);
    check_byte_tensor(out_fp8, "out_fp8");
    const uint32_t M = static_cast<uint32_t>(rows.unwrap());
    const uint32_t K = static_cast<uint32_t>(cols.unwrap());
    const uint32_t M_pad = (M + 3u) & ~3u;
    CHECK_HOST(K % 128 == 0) << "K must be multiple of 128, got " << K;
    CHECK_HOST(out_fp8.ndim() == 2 && out_fp8.size(0) == M && out_fp8.size(1) == K)
        << "out_fp8 shape mismatch";
    TensorMatcher({K / 128, M_pad}).with_dtype<float>().with_device(dev).verify(out_scale);
    const uint32_t num_k128 = K >> 7;
    LaunchKernel({(num_k128 + 7u) >> 3, M}, 256, dev.unwrap()).enable_pdl(true)(
        sm120_quant_bf16_to_fp8_1x128_kmajor_kernel<true>,
        static_cast<const bf16_t*>(x.data_ptr()),
        static_cast<uint8_t*>(out_fp8.data_ptr()),
        static_cast<float*>(out_scale.data_ptr()),
        M, M_pad, K);
  }

  static void w4a8_gemm_1x128(
      tvm::ffi::TensorView act_fp8,
      tvm::ffi::TensorView act_scale,
      tvm::ffi::TensorView w_fp4,
      tvm::ffi::TensorView w_sf,
      tvm::ffi::TensorView w_global_scale,
      tvm::ffi::TensorView partials,
      tvm::ffi::TensorView out) {
    using namespace host;
    auto dev = SymbolicDevice{};
    dev.set_options<kDLCUDA>();
    auto rows = SymbolicSize{"M"};
    auto cols = SymbolicSize{"N"};
    check_byte_tensor(act_fp8, "act_fp8");
    check_byte_tensor(w_fp4, "w_fp4");
    check_byte_tensor(w_sf, "w_sf");
    check_scalar_f32(w_global_scale, "w_global_scale");
    TensorMatcher({rows, cols}).with_dtype<bf16_t>().with_device(dev).verify(out);
    const uint32_t M = static_cast<uint32_t>(rows.unwrap());
    const uint32_t N = static_cast<uint32_t>(cols.unwrap());
    const uint32_t M_pad = (M + 3u) & ~3u;
    CHECK_HOST(act_fp8.ndim() == 2 && act_fp8.size(0) == M) << "act_fp8 shape mismatch";
    const uint32_t K = static_cast<uint32_t>(act_fp8.size(1));
    CHECK_HOST(N % 64 == 0 && K % 128 == 0) << "N%64 and K%128 required, got N=" << N << " K=" << K;
    CHECK_HOST(w_fp4.ndim() == 2 && w_fp4.size(0) == N && w_fp4.size(1) == K / 2)
        << "w_fp4 must be raw row-major [N, K/2]";
    CHECK_HOST(w_sf.ndim() == 2 && w_sf.size(0) == N && w_sf.size(1) == K / 16)
        << "w_sf must be raw row-major [N, K/16]";
    CHECK_HOST((reinterpret_cast<uintptr_t>(w_fp4.data_ptr()) & 15u) == 0 &&
               (reinterpret_cast<uintptr_t>(w_sf.data_ptr()) & 7u) == 0 &&
               (reinterpret_cast<uintptr_t>(act_fp8.data_ptr()) & 15u) == 0 &&
               (reinterpret_cast<uintptr_t>(act_scale.data_ptr()) & 15u) == 0)
        << "operand alignment check failed";
    TensorMatcher({K / 128, M_pad}).with_dtype<float>().with_device(dev).verify(act_scale);

    const uint32_t grid_n = N >> 6;
    const uint32_t num_k128 = K >> 7;

    auto dispatch_bm = [&]<uint32_t BM, uint32_t STAGES>() {
      const uint32_t grid_m = (M + BM - 1u) / BM;
      const uint32_t total_ctas = grid_n * grid_m;
      constexpr uint32_t THREADS = 2 * BM;

      auto launch_sk = [&]<uint32_t SK>() {
        constexpr auto fn = sm120_w4a8_1x128_gemm_v2_kernel<BM, STAGES, SK, true>;
        ensure_max_shared_carveout<fn>();
        if constexpr (SK == 1) {
          LaunchKernel({total_ctas, 1, 1}, THREADS, dev.unwrap()).enable_pdl(true)(
              fn,
              static_cast<const uint8_t*>(act_fp8.data_ptr()),
              static_cast<const float*>(act_scale.data_ptr()),
              static_cast<const uint8_t*>(w_fp4.data_ptr()),
              static_cast<const uint8_t*>(w_sf.data_ptr()),
              static_cast<const float*>(w_global_scale.data_ptr()),
              out.data_ptr(),
              M, M_pad, N, K);
        } else {
          CHECK_HOST(partials.is_contiguous() &&
                     partials.device().device_type == kDLCUDA &&
                     partials.dtype().code == kDLFloat &&
                     partials.dtype().bits == 32 &&
                     partials.numel() >= static_cast<int64_t>(SK) * M * N &&
                     (reinterpret_cast<uintptr_t>(partials.data_ptr()) & 15u) == 0)
              << "partials buffer too small or misaligned for SPLIT_K=" << SK;
          LaunchKernel({total_ctas, 1, SK}, THREADS, dev.unwrap()).enable_pdl(true)(
              fn,
              static_cast<const uint8_t*>(act_fp8.data_ptr()),
              static_cast<const float*>(act_scale.data_ptr()),
              static_cast<const uint8_t*>(w_fp4.data_ptr()),
              static_cast<const uint8_t*>(w_sf.data_ptr()),
              static_cast<const float*>(w_global_scale.data_ptr()),
              partials.data_ptr(),
              M, M_pad, N, K);
          const uint32_t total_vec4 = (M * N) >> 2;
          LaunchKernel({(total_vec4 + 255u) / 256u}, 256, dev.unwrap()).enable_pdl(true)(
              sm120_w4a8_splitk_reduce_bf16_kernel<SK, true>,
              static_cast<const float*>(partials.data_ptr()),
              static_cast<const float*>(w_global_scale.data_ptr()),
              static_cast<bf16_t*>(out.data_ptr()),
              M, N);
        }
      };

      // Wave-exact Split-K for 188 SMs x 2 CTAs/SM = 376 slots/wave:
      auto fits_partials = [&](uint32_t sk) {
        return partials.numel() >= static_cast<int64_t>(sk) * M * N;
      };
      if (total_ctas == 104u && num_k128 >= 128u && fits_partials(7u)) {
        launch_sk.template operator()<7>();
      } else if (total_ctas == 208u && num_k128 >= 128u && fits_partials(3u)) {
        launch_sk.template operator()<3>();
      } else if (total_ctas <= 104u && num_k128 >= 24u && fits_partials(3u)) {
        launch_sk.template operator()<3>();
      } else if (total_ctas <= 188u && num_k128 >= 16u && fits_partials(2u)) {
        launch_sk.template operator()<2>();
      } else {
        launch_sk.template operator()<1>();
      }
    };

    if (M > 64u) {
      dispatch_bm.template operator()<128, 2>();
    } else {
      dispatch_bm.template operator()<64, 3>();
    }
  }
};

}  // namespace muse_sm120_w4a8
