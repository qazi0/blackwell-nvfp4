#pragma once
// Decoupled SM120a (Blackwell RTX PRO 6000 / RTX 5090) Small-M (1 <= M <= 64)
// Swap-AB + Split-K W4A16_NVFP4 GEMM, Early-PDL Pre-RMSNorm + GEMM,
// Generalized Post-Norm / Residual Add, and Fused GateUp + SwiGLU (T4C v3).
//
// Core Microarchitecture:
//   1. Zero-Shuffle Permutation-Matched m16n8k16.bf16 + CUDA 13.4 Native
//      cvt.rn.bf16x2.e2m1x2 / cvt.rn.bf16x2.e4m3x2 (exact FP16->BF16 fallback
//      when CUDART_VERSION < 13010).
//   2. 45.0 KB 2-CTA/SM B_N=128 (8 warps, BK_W=256 full 128B cachelines, BK_B=64):
//      - M <= 32 (NT <= 4): interleaved quarter-pass cp.async (sB[2][M_TILE][72]).
//      - M <= 64 (NT == 8): decoupled cp.async sW + reg-pipelined sB[1][64][72]
//        (all 64 tokens in one pass, zero m_half split, 2 CTAs/SM = 16 warps/SM).
//   3. 27.0 KB 3-4 CTA/SM B_N=64 (4 warps, BK_W=256, BK_B=64) for optimal 1-wave
//      Split-K at M = 33..64 on qkv_gate (SK=4), o_proj (SK=5), draft_qkv (SK=5).
//   4. B_N=64, BK=128 (4 warps, 3-4 CTAs/SM) for K <= 4096 at M <= 32 (o_proj)
//      and full-range M <= 64 fallback when K % 256 != 0 (K % 128 == 0).
//   5. Early-PDL pre-RMSNorm + GEMM (0.0 us net RMSNorm cost), preloaded
//      post-RMSNorm (+ optional residual), and 1-wave fused GateUp + SwiGLU.
//   6. Zero PyTorch, SGLang, or TVM-FFI dependencies; runtime SM count via
//      get_sm_count(device_id).

#include "../common/sm120_common.cuh"

#include <cstddef>
#include <cstdint>

namespace blackwell_nvfp4 {
namespace w4a16 {

__device__ __forceinline__ uint32_t to_smem_u32(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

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
// Kernel 1A: 45.0 KB 2-CTA/SM B_N=128 (8 warps, BK_W=256, BK_B=64, M=1..64)
//   NT <= 4: interleaved quarter-pass cp.async (sB[2][M_TILE][72]).
//   NT == 8: decoupled cp.async sW + reg-pipelined sB[1][64][72] (all 64 toks).
//   SPLIT_K == 1 && out_bf16 != nullptr: writes scaled BF16 directly.
//   Otherwise: writes unscaled FP32 partials to [SPLIT_K, M, N].
// ============================================================================
template <uint32_t NT, uint32_t SPLIT_K, bool PDL>
__global__ __launch_bounds__(256, 2)
void sm120_w4a16_v3_bn128_kernel(
    const bf16_t* __restrict__ act_bf16,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sf,
    const float* __restrict__ w_global_scale_ptr,
    float* __restrict__ partials,
    bf16_t* __restrict__ out_bf16,
    uint32_t M,
    uint32_t N,
    uint32_t K) {
  static_assert(NT == 1 || NT == 2 || NT == 4 || NT == 8);
  constexpr uint32_t M_TILE = NT * 8u;
  constexpr uint32_t SB_BUFS = (NT == 8) ? 1u : 2u;
  constexpr uint32_t B_STRIDE = 72u;

  union SmemUnion {
    struct {
      alignas(16) uint8_t sW[2][128][128];               // 32,768 B
      alignas(16) uint8_t sSFW[2][128][16];              //  4,096 B
      alignas(16) bf16_t  sB[SB_BUFS][M_TILE][B_STRIDE]; // <= 9,216 B -> <= 45.0 KB
    } main;
    struct {
      alignas(16) float sPart[M_TILE][132];
    } epi_f;
    struct {
      alignas(16) bf16_t sOut[M_TILE][136];
    } epi_b;
  };
  __shared__ SmemUnion smem;

  const uint32_t tid  = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t g    = lane >> 2;
  const uint32_t t    = lane & 3u;

  const uint32_t n0 = blockIdx.x << 7;
  const uint32_t K_half = K >> 1;
  const uint32_t K_sf   = K >> 4;
  const uint32_t total_stages = K >> 8;

  const uint32_t sk = (SPLIT_K > 1u) ? blockIdx.y : 0u;
  const uint32_t base_st  = total_stages / SPLIT_K;
  const uint32_t rem_st   = total_stages % SPLIT_K;
  const uint32_t st_begin = sk * base_st + (sk < rem_st ? sk : rem_st);
  const uint32_t st_count = base_st + (sk < rem_st ? 1u : 0u);

  const uint32_t w_row_in_pass = tid >> 3;  // 0..31
  const uint32_t w_col16       = tid & 7u;
  const uint32_t b_row         = tid >> 3;  // 0..31
  const uint32_t b_col16       = tid & 7u;
  const bool full_block = (n0 + 128u <= N);

  const uint32_t row_lo  = (warp << 4) + g;
  const uint32_t row_hi  = row_lo + 8u;
  const uint32_t swiz_lo = (row_lo & 3u) << 1;
  const uint32_t t_hi    = t >> 1;
  const uint32_t sub8    = (t & 1u) << 3;
  const uint32_t b_off   = t << 4;

  float acc[NT][4];
  #pragma unroll
  for (uint32_t nt = 0; nt < NT; ++nt) {
    #pragma unroll
    for (uint32_t j = 0; j < 4; ++j) acc[nt][j] = 0.0f;
  }

  if constexpr (NT < 8) {
    auto issue_W_pass = [&](uint32_t st, uint32_t wb, uint32_t pass) {
      const size_t k_w_off = static_cast<size_t>(st) << 7;
      const uint32_t r = (pass << 5) + w_row_in_pass;
      const uint32_t swz = w_col16 ^ ((r & 3u) << 1);
      if (full_block) {
        cp_async_16B_plain(to_smem_u32(&smem.main.sW[wb][r][swz << 4]),
                           w_fp4 + static_cast<size_t>(n0 + r) * K_half + k_w_off + (w_col16 << 4));
        if (tid < 32u) {
          const uint32_t sf_r = (pass << 5) + tid;
          cp_async_16B_plain(to_smem_u32(&smem.main.sSFW[wb][sf_r][0]),
                             w_sf + static_cast<size_t>(n0 + sf_r) * K_sf + (static_cast<size_t>(st) << 4));
        }
      } else {
        const uint32_t gr = n0 + r;
        const uint32_t bytes = (gr < N) ? 16u : 0u;
        cp_async_16B_pred_zero(to_smem_u32(&smem.main.sW[wb][r][swz << 4]),
                               w_fp4 + static_cast<size_t>(bytes ? gr : 0u) * K_half + k_w_off + (w_col16 << 4), bytes);
        if (tid < 32u) {
          const uint32_t sf_r = (pass << 5) + tid;
          const uint32_t gsf = n0 + sf_r;
          const uint32_t sb = (gsf < N) ? 16u : 0u;
          cp_async_16B_pred_zero(to_smem_u32(&smem.main.sSFW[wb][sf_r][0]),
                                 w_sf + static_cast<size_t>(sb ? gsf : 0u) * K_sf + (static_cast<size_t>(st) << 4), sb);
        }
      }
    };

    auto issue_B = [&](uint32_t st, uint32_t k64, uint32_t bb) {
      if (b_row < M_TILE) {
        const uint32_t bytes = (b_row < M) ? 16u : 0u;
        const size_t k_act_off = (static_cast<size_t>(st) << 8) + (static_cast<size_t>(k64) << 6) + (b_col16 << 3);
        const bf16_t* src = act_bf16 + static_cast<size_t>(bytes ? b_row : 0u) * K + k_act_off;
        cp_async_16B_pred_zero(to_smem_u32(&smem.main.sB[bb][b_row][b_col16 << 3]), src, bytes);
      }
    };

    if (st_count > 0u) {
      #pragma unroll
      for (uint32_t pass = 0; pass < 4u; ++pass) issue_W_pass(st_begin, 0u, pass);
    }
    PDLWaitPrimary<PDL>();
    if (st_count > 0u) {
      issue_B(st_begin, 0u, 0u);
      asm volatile("cp.async.commit_group;\n" ::: "memory");
    }

    #pragma unroll 1
    for (uint32_t it = 0; it < st_count; ++it) {
      const uint32_t st   = st_begin + it;
      const uint32_t wbuf = it & 1u;
      const bool has_next_st = (it + 1u < st_count);

      #pragma unroll
      for (uint32_t k64 = 0; k64 < 4u; ++k64) {
        const uint32_t bbuf = k64 & 1u;
        const bool has_next = (k64 < 3u) || has_next_st;
        if (has_next) {
          if (has_next_st) issue_W_pass(st + 1u, wbuf ^ 1u, k64);
          if (k64 < 3u) issue_B(st, k64 + 1u, bbuf ^ 1u);
          else          issue_B(st + 1u, 0u, bbuf ^ 1u);
          asm volatile("cp.async.commit_group;\n" ::: "memory");
          asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
          asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();

        const uint32_t col16 = (k64 << 1) + t_hi;
        const uint32_t w_off = ((col16 ^ swiz_lo) << 4) + sub8;
        const uint32_t sf_idx = (k64 << 2) + t;
        uint2 w_lo = *reinterpret_cast<const uint2*>(&smem.main.sW[wbuf][row_lo][w_off]);
        uint2 w_hi = *reinterpret_cast<const uint2*>(&smem.main.sW[wbuf][row_hi][w_off]);
        uint8_t sf_lo = smem.main.sSFW[wbuf][row_lo][sf_idx];
        uint8_t sf_hi = smem.main.sSFW[wbuf][row_hi][sf_idx];
        uint32_t wl[8], wh[8];
        dequant_nvfp4x16_to_bf16x16(wl, w_lo, sf_lo);
        dequant_nvfp4x16_to_bf16x16(wh, w_hi, sf_hi);

        #pragma unroll
        for (uint32_t nt = 0; nt < NT; ++nt) {
          const uint32_t tok = (nt << 3) + g;
          const uint4* b_ptr = reinterpret_cast<const uint4*>(&smem.main.sB[bbuf][tok][b_off]);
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
        __syncthreads();
      }
    }
  } else {
    // NT == 8 (M = 33..64): decoupled cp.async sW + reg-pipelined sB[1][64][72]
    auto issue_W_all = [&](uint32_t st, uint32_t wb) {
      const size_t k_w_off = static_cast<size_t>(st) << 7;
      if (full_block) {
        #pragma unroll
        for (uint32_t pass = 0; pass < 4u; ++pass) {
          const uint32_t r = (pass << 5) + w_row_in_pass;
          const uint32_t swz = w_col16 ^ ((r & 3u) << 1);
          cp_async_16B_plain(to_smem_u32(&smem.main.sW[wb][r][swz << 4]),
                             w_fp4 + static_cast<size_t>(n0 + r) * K_half + k_w_off + (w_col16 << 4));
        }
        if (tid < 128u) {
          cp_async_16B_plain(to_smem_u32(&smem.main.sSFW[wb][tid][0]),
                             w_sf + static_cast<size_t>(n0 + tid) * K_sf + (static_cast<size_t>(st) << 4));
        }
      } else {
        #pragma unroll
        for (uint32_t pass = 0; pass < 4u; ++pass) {
          const uint32_t r = (pass << 5) + w_row_in_pass;
          const uint32_t swz = w_col16 ^ ((r & 3u) << 1);
          const uint32_t gr = n0 + r;
          const uint32_t bytes = (gr < N) ? 16u : 0u;
          cp_async_16B_pred_zero(to_smem_u32(&smem.main.sW[wb][r][swz << 4]),
                                 w_fp4 + static_cast<size_t>(bytes ? gr : 0u) * K_half + k_w_off + (w_col16 << 4), bytes);
        }
        if (tid < 128u) {
          const uint32_t gsf = n0 + tid;
          const uint32_t sb = (gsf < N) ? 16u : 0u;
          cp_async_16B_pred_zero(to_smem_u32(&smem.main.sSFW[wb][tid][0]),
                                 w_sf + static_cast<size_t>(sb ? gsf : 0u) * K_sf + (static_cast<size_t>(st) << 4), sb);
        }
      }
      asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    auto load_B_regs = [&](uint32_t st, uint32_t k64, uint4& r0, uint4& r1) {
      const size_t k_act_off = (static_cast<size_t>(st) << 8) + (static_cast<size_t>(k64) << 6) + (b_col16 << 3);
      r0 = (b_row < M)
               ? __ldg(reinterpret_cast<const uint4*>(act_bf16 + static_cast<size_t>(b_row) * K + k_act_off))
               : make_uint4(0u, 0u, 0u, 0u);
      const uint32_t tok1 = b_row + 32u;
      r1 = (tok1 < M)
               ? __ldg(reinterpret_cast<const uint4*>(act_bf16 + static_cast<size_t>(tok1) * K + k_act_off))
               : make_uint4(0u, 0u, 0u, 0u);
    };

    auto store_B_smem = [&](const uint4& r0, const uint4& r1) {
      *reinterpret_cast<uint4*>(&smem.main.sB[0][b_row][b_col16 << 3]) = r0;
      *reinterpret_cast<uint4*>(&smem.main.sB[0][b_row + 32u][b_col16 << 3]) = r1;
    };

    if (st_count > 0u) issue_W_all(st_begin, 0u);
    PDLWaitPrimary<PDL>();
    if (st_count > 0u) {
      uint4 b0 = make_uint4(0u, 0u, 0u, 0u), b1 = make_uint4(0u, 0u, 0u, 0u);
      load_B_regs(st_begin, 0u, b0, b1);
      store_B_smem(b0, b1);
    }

    #pragma unroll 1
    for (uint32_t it = 0; it < st_count; ++it) {
      const uint32_t st   = st_begin + it;
      const uint32_t wbuf = it & 1u;
      const bool has_next_st = (it + 1u < st_count);

      if (has_next_st) {
        issue_W_all(st + 1u, wbuf ^ 1u);
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
      } else {
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
      }
      __syncthreads();

      #pragma unroll
      for (uint32_t k64 = 0; k64 < 4u; ++k64) {
        const bool has_next_b = (k64 < 3u) || has_next_st;
        uint4 bn0 = make_uint4(0u, 0u, 0u, 0u), bn1 = make_uint4(0u, 0u, 0u, 0u);
        if (has_next_b) {
          if (k64 < 3u) load_B_regs(st, k64 + 1u, bn0, bn1);
          else          load_B_regs(st + 1u, 0u, bn0, bn1);
        }

        const uint32_t col16 = (k64 << 1) + t_hi;
        const uint32_t w_off = ((col16 ^ swiz_lo) << 4) + sub8;
        const uint32_t sf_idx = (k64 << 2) + t;
        uint2 w_lo = *reinterpret_cast<const uint2*>(&smem.main.sW[wbuf][row_lo][w_off]);
        uint2 w_hi = *reinterpret_cast<const uint2*>(&smem.main.sW[wbuf][row_hi][w_off]);
        uint8_t sf_lo = smem.main.sSFW[wbuf][row_lo][sf_idx];
        uint8_t sf_hi = smem.main.sSFW[wbuf][row_hi][sf_idx];
        uint32_t wl[8], wh[8];
        dequant_nvfp4x16_to_bf16x16(wl, w_lo, sf_lo);
        dequant_nvfp4x16_to_bf16x16(wh, w_hi, sf_hi);

        #pragma unroll
        for (uint32_t nt = 0; nt < 8u; ++nt) {
          const uint32_t tok = (nt << 3) + g;
          const uint4* b_ptr = reinterpret_cast<const uint4*>(&smem.main.sB[0][tok][b_off]);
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

        __syncthreads();
        if (has_next_b) {
          store_B_smem(bn0, bn1);
          if (k64 < 3u) __syncthreads();
        }
      }
    }
  }

  PDLTriggerSecondary<PDL>();

  const uint32_t valid_cols = full_block ? 128u : (N - n0);
  if constexpr (SPLIT_K == 1u) {
    if (out_bf16 != nullptr) {
      const float wgs = __ldg(w_global_scale_ptr);
      #pragma unroll
      for (uint32_t nt = 0; nt < NT; ++nt) {
        const uint32_t tok0 = (nt << 3) + (t << 1);
        const uint32_t tok1 = tok0 + 1u;
        smem.epi_b.sOut[tok0][row_lo] = __float2bfloat16_rn(acc[nt][0] * wgs);
        smem.epi_b.sOut[tok0][row_hi] = __float2bfloat16_rn(acc[nt][2] * wgs);
        smem.epi_b.sOut[tok1][row_lo] = __float2bfloat16_rn(acc[nt][1] * wgs);
        smem.epi_b.sOut[tok1][row_hi] = __float2bfloat16_rn(acc[nt][3] * wgs);
      }
      __syncthreads();
      const uint32_t vec8_per_row = valid_cols >> 3;
      const uint32_t total_vec8 = M * vec8_per_row;
      for (uint32_t idx = tid; idx < total_vec8; idx += 256u) {
        const uint32_t tok = idx / vec8_per_row;
        const uint32_t c8  = (idx % vec8_per_row) << 3;
        *reinterpret_cast<uint4*>(out_bf16 + static_cast<size_t>(tok) * N + n0 + c8) =
            *reinterpret_cast<const uint4*>(&smem.epi_b.sOut[tok][c8]);
      }
      return;
    }
  }

  const size_t sk_base = static_cast<size_t>(sk) * M * N;
  #pragma unroll
  for (uint32_t nt = 0; nt < NT; ++nt) {
    const uint32_t tok0 = (nt << 3) + (t << 1);
    const uint32_t tok1 = tok0 + 1u;
    smem.epi_f.sPart[tok0][row_lo] = acc[nt][0];
    smem.epi_f.sPart[tok0][row_hi] = acc[nt][2];
    smem.epi_f.sPart[tok1][row_lo] = acc[nt][1];
    smem.epi_f.sPart[tok1][row_hi] = acc[nt][3];
  }
  __syncthreads();
  const uint32_t vec4_per_row = valid_cols >> 2;
  const uint32_t total_vec4 = M * vec4_per_row;
  for (uint32_t idx = tid; idx < total_vec4; idx += 256u) {
    const uint32_t tok = idx / vec4_per_row;
    const uint32_t c4  = (idx % vec4_per_row) << 2;
    *reinterpret_cast<float4*>(partials + sk_base + static_cast<size_t>(tok) * N + n0 + c4) =
        *reinterpret_cast<const float4*>(&smem.epi_f.sPart[tok][c4]);
  }
}

// ============================================================================
// Kernel 1B: 27.0 KB 3-4 CTA/SM B_N=64 (4 warps, BK_W=256, BK_B=64, M=1..64)
//   Optimal for M=33..64 on qkv_gate (SK=4), o_proj (SK=5), draft_qkv (SK=5)
//   and M=1..8 on wide lm_head (SK=1).
// ============================================================================
template <uint32_t NT, uint32_t SPLIT_K, bool PDL>
__global__ __launch_bounds__(128, (NT <= 2) ? 4 : 3)
void sm120_w4a16_v3_bn64_kernel(
    const bf16_t* __restrict__ act_bf16,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sf,
    const float* __restrict__ w_global_scale_ptr,
    float* __restrict__ partials,
    bf16_t* __restrict__ out_bf16,
    uint32_t M,
    uint32_t N,
    uint32_t K) {
  static_assert(NT == 1 || NT == 2 || NT == 4 || NT == 8);
  constexpr uint32_t M_TILE = NT * 8u;
  constexpr uint32_t SB_BUFS = (NT == 8) ? 1u : 2u;
  constexpr uint32_t B_STRIDE = 72u;

  union SmemUnion {
    struct {
      alignas(16) uint8_t sW[2][64][128];                // 16,384 B
      alignas(16) uint8_t sSFW[2][64][16];               //  2,048 B
      alignas(16) bf16_t  sB[SB_BUFS][M_TILE][B_STRIDE]; // <= 9,216 B -> <= 27.0 KB
    } main;
    struct {
      alignas(16) float sPart[M_TILE][68];
    } epi_f;
    struct {
      alignas(16) bf16_t sOut[M_TILE][72];
    } epi_b;
  };
  __shared__ SmemUnion smem;

  const uint32_t tid  = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t g    = lane >> 2;
  const uint32_t t    = lane & 3u;

  const uint32_t n0 = blockIdx.x << 6;
  const uint32_t K_half = K >> 1;
  const uint32_t K_sf   = K >> 4;
  const uint32_t total_stages = K >> 8;

  const uint32_t sk = (SPLIT_K > 1u) ? blockIdx.y : 0u;
  const uint32_t base_st  = total_stages / SPLIT_K;
  const uint32_t rem_st   = total_stages % SPLIT_K;
  const uint32_t st_begin = sk * base_st + (sk < rem_st ? sk : rem_st);
  const uint32_t st_count = base_st + (sk < rem_st ? 1u : 0u);

  const uint32_t w_row_in_pass = tid >> 3;  // 0..15
  const uint32_t w_col16       = tid & 7u;
  const uint32_t b_row         = tid >> 3;  // 0..15
  const uint32_t b_col16       = tid & 7u;

  auto issue_W_all = [&](uint32_t st, uint32_t wb) {
    const size_t k_w_off = static_cast<size_t>(st) << 7;
    #pragma unroll
    for (uint32_t pass = 0; pass < 4u; ++pass) {
      const uint32_t r = (pass << 4) + w_row_in_pass;
      const uint32_t swz = w_col16 ^ ((r & 3u) << 1);
      cp_async_16B_plain(to_smem_u32(&smem.main.sW[wb][r][swz << 4]),
                         w_fp4 + static_cast<size_t>(n0 + r) * K_half + k_w_off + (w_col16 << 4));
    }
    if (tid < 64u) {
      cp_async_16B_plain(to_smem_u32(&smem.main.sSFW[wb][tid][0]),
                         w_sf + static_cast<size_t>(n0 + tid) * K_sf + (static_cast<size_t>(st) << 4));
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  constexpr uint32_t B_PASSES = (M_TILE + 15u) >> 4;  // 1 (M<=16), 2 (M<=32), 4 (M<=64)

  auto load_B_regs = [&](uint32_t st, uint32_t k64, uint4 (&rb)[B_PASSES]) {
    const size_t k_act_off = (static_cast<size_t>(st) << 8) + (static_cast<size_t>(k64) << 6) + (b_col16 << 3);
    #pragma unroll
    for (uint32_t p = 0; p < B_PASSES; ++p) {
      const uint32_t tok = (p << 4) + b_row;
      if (tok < M_TILE) {
        rb[p] = (tok < M)
                    ? __ldg(reinterpret_cast<const uint4*>(act_bf16 + static_cast<size_t>(tok) * K + k_act_off))
                    : make_uint4(0u, 0u, 0u, 0u);
      }
    }
  };

  auto store_B_smem = [&](uint32_t bb, const uint4 (&rb)[B_PASSES]) {
    #pragma unroll
    for (uint32_t p = 0; p < B_PASSES; ++p) {
      const uint32_t tok = (p << 4) + b_row;
      if (tok < M_TILE) {
        *reinterpret_cast<uint4*>(&smem.main.sB[bb][tok][b_col16 << 3]) = rb[p];
      }
    }
  };

  if (st_count > 0u) issue_W_all(st_begin, 0u);
  PDLWaitPrimary<PDL>();
  if (st_count > 0u) {
    uint4 b_init[B_PASSES];
    load_B_regs(st_begin, 0u, b_init);
    store_B_smem(0u, b_init);
  }

  const uint32_t row_lo  = (warp << 4) + g;
  const uint32_t row_hi  = row_lo + 8u;
  const uint32_t swiz_lo = (row_lo & 3u) << 1;
  const uint32_t t_hi    = t >> 1;
  const uint32_t sub8    = (t & 1u) << 3;
  const uint32_t b_off   = t << 4;

  float acc[NT][4];
  #pragma unroll
  for (uint32_t nt = 0; nt < NT; ++nt) {
    #pragma unroll
    for (uint32_t j = 0; j < 4; ++j) acc[nt][j] = 0.0f;
  }

  #pragma unroll 1
  for (uint32_t it = 0; it < st_count; ++it) {
    const uint32_t st   = st_begin + it;
    const uint32_t wbuf = it & 1u;
    const bool has_next_st = (it + 1u < st_count);

    if (has_next_st) {
      issue_W_all(st + 1u, wbuf ^ 1u);
      asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __syncthreads();

    #pragma unroll
    for (uint32_t k64 = 0; k64 < 4u; ++k64) {
      const bool has_next_b = (k64 < 3u) || has_next_st;
      uint4 b_next[B_PASSES];
      if (has_next_b) {
        if (k64 < 3u) load_B_regs(st, k64 + 1u, b_next);
        else          load_B_regs(st + 1u, 0u, b_next);
      }

      const uint32_t col16 = (k64 << 1) + t_hi;
      const uint32_t w_off = ((col16 ^ swiz_lo) << 4) + sub8;
      const uint32_t sf_idx = (k64 << 2) + t;
      uint2 w_lo = *reinterpret_cast<const uint2*>(&smem.main.sW[wbuf][row_lo][w_off]);
      uint2 w_hi = *reinterpret_cast<const uint2*>(&smem.main.sW[wbuf][row_hi][w_off]);
      uint8_t sf_lo = smem.main.sSFW[wbuf][row_lo][sf_idx];
      uint8_t sf_hi = smem.main.sSFW[wbuf][row_hi][sf_idx];
      uint32_t wl[8], wh[8];
      dequant_nvfp4x16_to_bf16x16(wl, w_lo, sf_lo);
      dequant_nvfp4x16_to_bf16x16(wh, w_hi, sf_hi);

      const uint32_t bbuf = (NT < 8) ? (k64 & 1u) : 0u;
      #pragma unroll
      for (uint32_t nt = 0; nt < NT; ++nt) {
        const uint32_t tok = (nt << 3) + g;
        const uint4* b_ptr = reinterpret_cast<const uint4*>(&smem.main.sB[bbuf][tok][b_off]);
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

      if constexpr (NT < 8) {
        if (has_next_b) store_B_smem(bbuf ^ 1u, b_next);
        __syncthreads();
      } else {
        __syncthreads();
        if (has_next_b) {
          store_B_smem(0u, b_next);
          if (k64 < 3u) __syncthreads();
        }
      }
    }
  }

  PDLTriggerSecondary<PDL>();

  if constexpr (SPLIT_K == 1u) {
    if (out_bf16 != nullptr) {
      const float wgs = __ldg(w_global_scale_ptr);
      #pragma unroll
      for (uint32_t nt = 0; nt < NT; ++nt) {
        const uint32_t tok0 = (nt << 3) + (t << 1);
        const uint32_t tok1 = tok0 + 1u;
        smem.epi_b.sOut[tok0][row_lo] = __float2bfloat16_rn(acc[nt][0] * wgs);
        smem.epi_b.sOut[tok0][row_hi] = __float2bfloat16_rn(acc[nt][2] * wgs);
        smem.epi_b.sOut[tok1][row_lo] = __float2bfloat16_rn(acc[nt][1] * wgs);
        smem.epi_b.sOut[tok1][row_hi] = __float2bfloat16_rn(acc[nt][3] * wgs);
      }
      __syncthreads();
      const uint32_t total_vec8 = M << 3;
      for (uint32_t idx = tid; idx < total_vec8; idx += 128u) {
        const uint32_t tok = idx >> 3;
        const uint32_t c8  = (idx & 7u) << 3;
        *reinterpret_cast<uint4*>(out_bf16 + static_cast<size_t>(tok) * N + n0 + c8) =
            *reinterpret_cast<const uint4*>(&smem.epi_b.sOut[tok][c8]);
      }
      return;
    }
  }

  const size_t sk_base = static_cast<size_t>(sk) * M * N;
  #pragma unroll
  for (uint32_t nt = 0; nt < NT; ++nt) {
    const uint32_t tok0 = (nt << 3) + (t << 1);
    const uint32_t tok1 = tok0 + 1u;
    smem.epi_f.sPart[tok0][row_lo] = acc[nt][0];
    smem.epi_f.sPart[tok0][row_hi] = acc[nt][2];
    smem.epi_f.sPart[tok1][row_lo] = acc[nt][1];
    smem.epi_f.sPart[tok1][row_hi] = acc[nt][3];
  }
  __syncthreads();
  const uint32_t total_vec4 = M << 4;
  for (uint32_t idx = tid; idx < total_vec4; idx += 128u) {
    const uint32_t tok = idx >> 4;
    const uint32_t c4  = (idx & 15u) << 2;
    *reinterpret_cast<float4*>(partials + sk_base + static_cast<size_t>(tok) * N + n0 + c4) =
        *reinterpret_cast<const float4*>(&smem.epi_f.sPart[tok][c4]);
  }
}

// ============================================================================
// Kernel 1C: B_N=64, BK=128 (4 warps, 3-4 CTAs/SM)
//   - Fast path for K <= 4096 at M <= 32 (e.g. attn_o_proj [6656, 4096]).
//   - Full M=1..64 fallback when K % 256 != 0 (K % 128 == 0).
// ============================================================================
template <uint32_t NT, uint32_t SPLIT_K, bool PDL>
__global__ __launch_bounds__(128, (NT <= 2) ? 4 : 3)
void sm120_w4a16_swapab_bk128_kernel(
    const bf16_t* __restrict__ act_bf16,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sf,
    const float* __restrict__ w_global_scale_ptr,
    float* __restrict__ partials,
    bf16_t* __restrict__ out_bf16,
    uint32_t M,
    uint32_t N,
    uint32_t K) {
  static_assert(NT == 1 || NT == 2 || NT == 4 || NT == 8);
  constexpr uint32_t M_TILE = NT * 8u;
  constexpr uint32_t SB_BUFS = (NT == 8) ? 1u : 2u;
  constexpr uint32_t W_STRIDE = 96u;
  constexpr uint32_t B_STRIDE = 136u;

  __shared__ alignas(16) uint8_t sW[2][64][W_STRIDE];
  __shared__ alignas(16) bf16_t  sB[SB_BUFS][M_TILE][B_STRIDE];
  __shared__ alignas(16) uint8_t sSFW[2][64][8];

  const uint32_t total_stages = K >> 7;
  const uint32_t sk = (SPLIT_K > 1u) ? blockIdx.y : 0u;
  const uint32_t base_st  = total_stages / SPLIT_K;
  const uint32_t rem_st   = total_stages % SPLIT_K;
  const uint32_t st_begin = sk * base_st + (sk < rem_st ? sk : rem_st);
  const uint32_t st_count = base_st + (sk < rem_st ? 1u : 0u);

  const uint32_t tid  = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t g    = lane >> 2;
  const uint32_t t    = lane & 3u;

  const uint32_t n0 = blockIdx.x << 6;
  const uint32_t K_half = K >> 1;
  const uint32_t K_sf   = K >> 4;

  const uint32_t w_row_in_pass = tid >> 2;  // 0..31 (4 threads/row -> 32 rows/pass -> 2 passes)
  const uint32_t w_col16       = tid & 3u;
  const uint8_t* gW_base = w_fp4 + static_cast<size_t>(n0 + w_row_in_pass) * K_half + (w_col16 << 4);
  const uint8_t* gSF_base = w_sf + static_cast<size_t>(n0 + tid) * K_sf;

  const uint32_t b_row_in_pass = tid >> 4;  // 0..7 (16 chunks/row -> 8 rows/pass)
  const uint32_t b_col16       = tid & 15u;

  auto issue_weights = [&](uint32_t st, uint32_t buf) {
    const size_t k_w_off = static_cast<size_t>(st) << 6;
    #pragma unroll
    for (uint32_t pass = 0; pass < 2u; ++pass) {
      const uint32_t r = (pass << 5) + w_row_in_pass;
      cp_async_16B_plain(to_smem_u32(&sW[buf][r][w_col16 << 4]),
                         gW_base + static_cast<size_t>(pass << 5) * K_half + k_w_off);
    }
    if (tid < 64u) {
      cp_async_8B_plain(to_smem_u32(&sSFW[buf][tid][0]),
                        gSF_base + (static_cast<size_t>(st) << 3));
    }
  };

  const uint32_t row_lo = (warp << 4) + g;
  const uint32_t row_hi = row_lo + 8u;

  float acc[NT][4];
  #pragma unroll
  for (uint32_t nt = 0; nt < NT; ++nt) {
    #pragma unroll
    for (uint32_t j = 0; j < 4; ++j) acc[nt][j] = 0.0f;
  }

  if constexpr (NT < 8) {
    auto issue_acts_and_commit = [&](uint32_t st, uint32_t buf) {
      const size_t k_act_off = (static_cast<size_t>(st) << 7) + (b_col16 << 3);
      #pragma unroll
      for (uint32_t r_pass = 0; r_pass < M_TILE; r_pass += 8u) {
        const uint32_t tok = r_pass + b_row_in_pass;
        if (tok < M_TILE) {
          const uint32_t bytes = (tok < M) ? 16u : 0u;
          const bf16_t* src = act_bf16 + static_cast<size_t>(bytes ? tok : 0u) * K + k_act_off;
          cp_async_16B_pred_zero(to_smem_u32(&sB[buf][tok][b_col16 << 3]), src, bytes);
        }
      }
      asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    if (st_count > 0u) issue_weights(st_begin, 0u);
    PDLWaitPrimary<PDL>();
    if (st_count > 0u) issue_acts_and_commit(st_begin, 0u);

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
      for (uint32_t k64 = 0; k64 < 2u; ++k64) {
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
  } else {
    // NT == 8 fallback when K % 256 != 0: single-buffered sB[1][64][136]
    auto load_B_stage = [&](uint32_t st, uint4 (&rb)[8]) {
      const size_t k_act_off = (static_cast<size_t>(st) << 7) + (b_col16 << 3);
      #pragma unroll
      for (uint32_t p = 0; p < 8u; ++p) {
        const uint32_t tok = (p << 3) + b_row_in_pass;
        rb[p] = (tok < M)
                    ? __ldg(reinterpret_cast<const uint4*>(act_bf16 + static_cast<size_t>(tok) * K + k_act_off))
                    : make_uint4(0u, 0u, 0u, 0u);
      }
    };
    auto store_B_stage = [&](const uint4 (&rb)[8]) {
      #pragma unroll
      for (uint32_t p = 0; p < 8u; ++p) {
        const uint32_t tok = (p << 3) + b_row_in_pass;
        *reinterpret_cast<uint4*>(&sB[0][tok][b_col16 << 3]) = rb[p];
      }
    };

    if (st_count > 0u) {
      issue_weights(st_begin, 0u);
      asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    PDLWaitPrimary<PDL>();
    if (st_count > 0u) {
      uint4 b_init[8];
      load_B_stage(st_begin, b_init);
      store_B_stage(b_init);
    }

    #pragma unroll 1
    for (uint32_t it = 0; it < st_count; ++it) {
      const uint32_t st  = st_begin + it;
      const uint32_t buf = it & 1u;
      const bool has_next = (it + 1u < st_count);
      if (has_next) {
        issue_weights(st + 1u, buf ^ 1u);
        asm volatile("cp.async.commit_group;\n" ::: "memory");
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
      } else {
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
      }
      __syncthreads();

      uint4 b_next[8];
      if (has_next) load_B_stage(st + 1u, b_next);

      #pragma unroll
      for (uint32_t k64 = 0; k64 < 2u; ++k64) {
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
        for (uint32_t nt = 0; nt < 8u; ++nt) {
          const uint32_t tok = (nt << 3) + g;
          const uint4* b_ptr = reinterpret_cast<const uint4*>(&sB[0][tok][b_off]);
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
      if (has_next) store_B_stage(b_next);
    }
  }

  PDLTriggerSecondary<PDL>();

  const uint32_t out_r0 = n0 + row_lo;
  const uint32_t out_r8 = n0 + row_hi;
  if constexpr (SPLIT_K == 1u) {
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
// Kernel 2: 45.0 KB 2-CTA/SM Fused GateUp + SwiGLU (B_N_OUT=64 -> 128 rows, 8 warps)
//   K % 256 == 0, N_OUT % 64 == 0, M in [1, 64].
//   NT <= 4: interleaved quarter-pass cp.async (108.5 us @ M=16 on draft_gate_up).
//   NT == 8: decoupled cp.async sW + reg-pipelined sB[1][64][72].
// ============================================================================
template <uint32_t NT, bool PDL>
__global__ __launch_bounds__(256, 2)
void sm120_w4a16_v3_gate_up_swiglu_kernel(
    const bf16_t* __restrict__ act_bf16,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sf,
    const float* __restrict__ w_global_scale_ptr,
    bf16_t* __restrict__ out_bf16,
    uint32_t M,
    uint32_t N_OUT,
    uint32_t K) {
  static_assert(NT == 1 || NT == 2 || NT == 4 || NT == 8);
  constexpr uint32_t M_TILE = NT * 8u;
  constexpr uint32_t SB_BUFS = (NT == 8) ? 1u : 2u;
  constexpr uint32_t B_STRIDE = 72u;

  union SmemUnion {
    struct {
      alignas(16) uint8_t sW[2][128][128];
      alignas(16) uint8_t sSFW[2][128][16];
      alignas(16) bf16_t  sB[SB_BUFS][M_TILE][B_STRIDE];
    } main;
    struct {
      alignas(16) float up_exch[4][NT][4][32];
      alignas(16) bf16_t sOut[M_TILE][72];
    } epi;
  };
  __shared__ SmemUnion smem;

  const uint32_t tid  = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t g    = lane >> 2;
  const uint32_t t    = lane & 3u;

  const uint32_t n0       = blockIdx.x << 6;
  const uint32_t K_half   = K >> 1;
  const uint32_t K_sf     = K >> 4;
  const uint32_t K_stages = K >> 8;

  const uint32_t w_row_in_pass = tid >> 3;
  const uint32_t w_col16       = tid & 7u;
  const uint32_t b_row         = tid >> 3;
  const uint32_t b_col16       = tid & 7u;
  const uint8_t* gW_gate = w_fp4 + static_cast<size_t>(n0 + w_row_in_pass) * K_half + (w_col16 << 4);
  const uint8_t* gW_up   = gW_gate + static_cast<size_t>(N_OUT) * K_half;

  const uint32_t row_lo  = (warp << 4) + g;
  const uint32_t row_hi  = row_lo + 8u;
  const uint32_t swiz_lo = (row_lo & 3u) << 1;
  const uint32_t t_hi    = t >> 1;
  const uint32_t sub8    = (t & 1u) << 3;
  const uint32_t b_off   = t << 4;

  float acc[NT][4];
  #pragma unroll
  for (uint32_t nt = 0; nt < NT; ++nt) {
    #pragma unroll
    for (uint32_t j = 0; j < 4; ++j) acc[nt][j] = 0.0f;
  }

  if constexpr (NT < 8) {
    const uint8_t* gSF_gate = w_sf + static_cast<size_t>(n0 + tid) * K_sf;
    const uint8_t* gSF_up   = gSF_gate + static_cast<size_t>(N_OUT) * K_sf;

    auto issue_W_pass = [&](uint32_t st, uint32_t wb, uint32_t pass) {
      const size_t k_w_off = static_cast<size_t>(st) << 7;
      const uint32_t r = (pass << 5) + w_row_in_pass;
      const uint32_t swz = w_col16 ^ ((r & 3u) << 1);
      const uint8_t* base = (pass < 2u) ? gW_gate : gW_up;
      const uint32_t lp = pass & 1u;
      cp_async_16B_plain(to_smem_u32(&smem.main.sW[wb][r][swz << 4]),
                         base + static_cast<size_t>(lp << 5) * K_half + k_w_off);
      if (tid < 32u) {
        const uint32_t sf_r = (pass << 5) + tid;
        const uint8_t* sf_base = (pass < 2u) ? gSF_gate : gSF_up;
        cp_async_16B_plain(to_smem_u32(&smem.main.sSFW[wb][sf_r][0]),
                           sf_base + static_cast<size_t>(lp << 5) * K_sf + (static_cast<size_t>(st) << 4));
      }
    };

    auto issue_B = [&](uint32_t st, uint32_t k64, uint32_t bb) {
      if (b_row < M_TILE) {
        const uint32_t bytes = (b_row < M) ? 16u : 0u;
        const size_t k_act_off = (static_cast<size_t>(st) << 8) + (static_cast<size_t>(k64) << 6) + (b_col16 << 3);
        const bf16_t* src = act_bf16 + static_cast<size_t>(bytes ? b_row : 0u) * K + k_act_off;
        cp_async_16B_pred_zero(to_smem_u32(&smem.main.sB[bb][b_row][b_col16 << 3]), src, bytes);
      }
    };

    if (K_stages > 0u) {
      #pragma unroll
      for (uint32_t pass = 0; pass < 4u; ++pass) issue_W_pass(0u, 0u, pass);
    }
    PDLWaitPrimary<PDL>();
    if (K_stages > 0u) {
      issue_B(0u, 0u, 0u);
      asm volatile("cp.async.commit_group;\n" ::: "memory");
    }

    #pragma unroll 1
    for (uint32_t st = 0; st < K_stages; ++st) {
      const uint32_t wbuf = st & 1u;
      const bool has_next_st = (st + 1u < K_stages);
      #pragma unroll
      for (uint32_t k64 = 0; k64 < 4u; ++k64) {
        const uint32_t bbuf = k64 & 1u;
        const bool has_next = (k64 < 3u) || has_next_st;
        if (has_next) {
          if (has_next_st) issue_W_pass(st + 1u, wbuf ^ 1u, k64);
          if (k64 < 3u) issue_B(st, k64 + 1u, bbuf ^ 1u);
          else          issue_B(st + 1u, 0u, bbuf ^ 1u);
          asm volatile("cp.async.commit_group;\n" ::: "memory");
          asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
          asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();

        const uint32_t col16 = (k64 << 1) + t_hi;
        const uint32_t w_off = ((col16 ^ swiz_lo) << 4) + sub8;
        const uint32_t sf_idx = (k64 << 2) + t;
        uint2 w_lo = *reinterpret_cast<const uint2*>(&smem.main.sW[wbuf][row_lo][w_off]);
        uint2 w_hi = *reinterpret_cast<const uint2*>(&smem.main.sW[wbuf][row_hi][w_off]);
        uint8_t sf_lo = smem.main.sSFW[wbuf][row_lo][sf_idx];
        uint8_t sf_hi = smem.main.sSFW[wbuf][row_hi][sf_idx];
        uint32_t wl[8], wh[8];
        dequant_nvfp4x16_to_bf16x16(wl, w_lo, sf_lo);
        dequant_nvfp4x16_to_bf16x16(wh, w_hi, sf_hi);

        #pragma unroll
        for (uint32_t nt = 0; nt < NT; ++nt) {
          const uint32_t tok = (nt << 3) + g;
          const uint4* b_ptr = reinterpret_cast<const uint4*>(&smem.main.sB[bbuf][tok][b_off]);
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
        __syncthreads();
      }
    }
  } else {
    auto issue_W_all = [&](uint32_t st, uint32_t wb) {
      const size_t k_w_off = static_cast<size_t>(st) << 7;
      #pragma unroll
      for (uint32_t pass = 0; pass < 4u; ++pass) {
        const uint32_t r = (pass << 5) + w_row_in_pass;
        const uint32_t swz = w_col16 ^ ((r & 3u) << 1);
        const uint8_t* base = (pass < 2u) ? gW_gate : gW_up;
        const uint32_t lp = pass & 1u;
        cp_async_16B_plain(to_smem_u32(&smem.main.sW[wb][r][swz << 4]),
                           base + static_cast<size_t>(lp << 5) * K_half + k_w_off);
      }
      if (tid < 64u) {
        cp_async_16B_plain(to_smem_u32(&smem.main.sSFW[wb][tid][0]),
                           w_sf + static_cast<size_t>(n0 + tid) * K_sf + (static_cast<size_t>(st) << 4));
      } else if (tid < 128u) {
        cp_async_16B_plain(to_smem_u32(&smem.main.sSFW[wb][tid][0]),
                           w_sf + static_cast<size_t>(N_OUT + n0 + (tid - 64u)) * K_sf + (static_cast<size_t>(st) << 4));
      }
      asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    auto load_B_regs = [&](uint32_t st, uint32_t k64, uint4& r0, uint4& r1) {
      const size_t k_act_off = (static_cast<size_t>(st) << 8) + (static_cast<size_t>(k64) << 6) + (b_col16 << 3);
      r0 = (b_row < M)
               ? __ldg(reinterpret_cast<const uint4*>(act_bf16 + static_cast<size_t>(b_row) * K + k_act_off))
               : make_uint4(0u, 0u, 0u, 0u);
      const uint32_t tok1 = b_row + 32u;
      r1 = (tok1 < M)
               ? __ldg(reinterpret_cast<const uint4*>(act_bf16 + static_cast<size_t>(tok1) * K + k_act_off))
               : make_uint4(0u, 0u, 0u, 0u);
    };

    auto store_B_smem = [&](const uint4& r0, const uint4& r1) {
      *reinterpret_cast<uint4*>(&smem.main.sB[0][b_row][b_col16 << 3]) = r0;
      *reinterpret_cast<uint4*>(&smem.main.sB[0][b_row + 32u][b_col16 << 3]) = r1;
    };

    if (K_stages > 0u) issue_W_all(0u, 0u);
    PDLWaitPrimary<PDL>();
    if (K_stages > 0u) {
      uint4 b0 = make_uint4(0u, 0u, 0u, 0u), b1 = make_uint4(0u, 0u, 0u, 0u);
      load_B_regs(0u, 0u, b0, b1);
      store_B_smem(b0, b1);
    }

    #pragma unroll 1
    for (uint32_t st = 0; st < K_stages; ++st) {
      const uint32_t wbuf = st & 1u;
      const bool has_next_st = (st + 1u < K_stages);
      if (has_next_st) {
        issue_W_all(st + 1u, wbuf ^ 1u);
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
      } else {
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
      }
      __syncthreads();

      #pragma unroll
      for (uint32_t k64 = 0; k64 < 4u; ++k64) {
        const bool has_next_b = (k64 < 3u) || has_next_st;
        uint4 bn0 = make_uint4(0u, 0u, 0u, 0u), bn1 = make_uint4(0u, 0u, 0u, 0u);
        if (has_next_b) {
          if (k64 < 3u) load_B_regs(st, k64 + 1u, bn0, bn1);
          else          load_B_regs(st + 1u, 0u, bn0, bn1);
        }

        const uint32_t col16 = (k64 << 1) + t_hi;
        const uint32_t w_off = ((col16 ^ swiz_lo) << 4) + sub8;
        const uint32_t sf_idx = (k64 << 2) + t;
        uint2 w_lo = *reinterpret_cast<const uint2*>(&smem.main.sW[wbuf][row_lo][w_off]);
        uint2 w_hi = *reinterpret_cast<const uint2*>(&smem.main.sW[wbuf][row_hi][w_off]);
        uint8_t sf_lo = smem.main.sSFW[wbuf][row_lo][sf_idx];
        uint8_t sf_hi = smem.main.sSFW[wbuf][row_hi][sf_idx];
        uint32_t wl[8], wh[8];
        dequant_nvfp4x16_to_bf16x16(wl, w_lo, sf_lo);
        dequant_nvfp4x16_to_bf16x16(wh, w_hi, sf_hi);

        #pragma unroll
        for (uint32_t nt = 0; nt < 8u; ++nt) {
          const uint32_t tok = (nt << 3) + g;
          const uint4* b_ptr = reinterpret_cast<const uint4*>(&smem.main.sB[0][tok][b_off]);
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

        __syncthreads();
        if (has_next_b) {
          store_B_smem(bn0, bn1);
          if (k64 < 3u) __syncthreads();
        }
      }
    }
  }

  PDLTriggerSecondary<PDL>();

  if (warp >= 4u) {
    const uint32_t ws = warp - 4u;
    #pragma unroll
    for (uint32_t nt = 0; nt < NT; ++nt) {
      #pragma unroll
      for (uint32_t j = 0; j < 4; ++j) smem.epi.up_exch[ws][nt][j][lane] = acc[nt][j];
    }
  }
  __syncthreads();

  if (warp < 4u) {
    const float wgs = __ldg(w_global_scale_ptr);
    auto silu_mul = [](float gv, float uv) -> bf16_t {
      return __float2bfloat16_rn((gv * uv) / (1.0f + __expf(-gv)));
    };
    #pragma unroll
    for (uint32_t nt = 0; nt < NT; ++nt) {
      const float u0 = smem.epi.up_exch[warp][nt][0][lane] * wgs;
      const float u1 = smem.epi.up_exch[warp][nt][1][lane] * wgs;
      const float u2 = smem.epi.up_exch[warp][nt][2][lane] * wgs;
      const float u3 = smem.epi.up_exch[warp][nt][3][lane] * wgs;
      const uint32_t tok0 = (nt << 3) + (t << 1);
      const uint32_t tok1 = tok0 + 1u;
      smem.epi.sOut[tok0][row_lo] = silu_mul(acc[nt][0] * wgs, u0);
      smem.epi.sOut[tok0][row_hi] = silu_mul(acc[nt][2] * wgs, u2);
      smem.epi.sOut[tok1][row_lo] = silu_mul(acc[nt][1] * wgs, u1);
      smem.epi.sOut[tok1][row_hi] = silu_mul(acc[nt][3] * wgs, u3);
    }
  }
  __syncthreads();

  const uint32_t total_vec8 = M << 3;
  for (uint32_t idx = tid; idx < total_vec8; idx += 256u) {
    const uint32_t tok = idx >> 3;
    const uint32_t c8  = (idx & 7u) << 3;
    *reinterpret_cast<uint4*>(out_bf16 + static_cast<size_t>(tok) * N_OUT + n0 + c8) =
        *reinterpret_cast<const uint4*>(&smem.epi.sOut[tok][c8]);
  }
}

// ============================================================================
// Auxiliary Kernels: Early-PDL Pre-RMSNorm, Split-K Reduce, PostNorm(+Res)
// ============================================================================
template <uint32_t H_STATIC, bool PDL>
__global__ __launch_bounds__(512) void sm120_rmsnorm_early_pdl_kernel(
    const bf16_t* __restrict__ x,
    const bf16_t* __restrict__ norm_w,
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

  // Prefetch only static norm_w before waiting on any upstream PDL producer of x.
  uint4 w0 = make_uint4(0, 0, 0, 0), w1 = make_uint4(0, 0, 0, 0);
  if (tid < num_blocks) {
    const uint4* w_u4 = reinterpret_cast<const uint4*>(norm_w + tid * 16u);
    w0 = w_u4[0]; w1 = w_u4[1];
  }
  // Never read producer-written x before PDLWaitPrimary; then trigger downstream GEMM weight prefetch.
  PDLWaitPrimary<PDL>();
  PDLTriggerSecondary<PDL>();

  float v[16];
  float sum_sq = 0.0f;
  if (tid < num_blocks) {
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * H + tid * 16u);
    uint4 x0 = x_u4[0], x1 = x_u4[1];
    const __nv_bfloat162* bx0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
    const __nv_bfloat162* bx1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 f0 = __bfloat1622float2(bx0[i]);
      float2 f1 = __bfloat1622float2(bx1[i]);
      v[2 * i + 0] = f0.x; v[2 * i + 1] = f0.y;
      v[8 + 2 * i + 0] = f1.x; v[8 + 2 * i + 1] = f1.y;
      sum_sq += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
  if (lane == 0u) warp_sums[warp] = sum_sq;
  __syncthreads();
  if (warp == 0u) {
    float ws = (lane < 16u) ? warp_sums[lane] : 0.0f;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) ws += __shfl_xor_sync(0xffffffffu, ws, off);
    if (lane == 0u) warp_sums[0] = rsqrtf(ws * inv_h + eps);
  }
  __syncthreads();
  if (tid < num_blocks) {
    const float inv_rms = warp_sums[0];
    const __nv_bfloat162* bw0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
    const __nv_bfloat162* bw1 = reinterpret_cast<const __nv_bfloat162*>(&w1);
    uint4 o0, o1;
    __nv_bfloat162* bo0 = reinterpret_cast<__nv_bfloat162*>(&o0);
    __nv_bfloat162* bo1 = reinterpret_cast<__nv_bfloat162*>(&o1);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 fw0 = __bfloat1622float2(bw0[i]);
      float2 fw1 = __bfloat1622float2(bw1[i]);
      bo0[i] = __floats2bfloat162_rn((v[2 * i] * inv_rms) * fw0.x, (v[2 * i + 1] * inv_rms) * fw0.y);
      bo1[i] = __floats2bfloat162_rn((v[8 + 2 * i] * inv_rms) * fw1.x, (v[9 + 2 * i] * inv_rms) * fw1.y);
    }
    uint4* dst = reinterpret_cast<uint4*>(out + static_cast<size_t>(m) * H + tid * 16u);
    dst[0] = o0; dst[1] = o1;
  }
}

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
    sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
  }
  const float wgs = __ldg(w_global_scale_ptr);
  __nv_bfloat162 o0 = __floats2bfloat162_rn(sum.x * wgs, sum.y * wgs);
  __nv_bfloat162 o1 = __floats2bfloat162_rn(sum.z * wgs, sum.w * wgs);
  PDLTriggerSecondary<PDL>();
  reinterpret_cast<uint2*>(out)[idx] =
      make_uint2(*reinterpret_cast<uint32_t*>(&o0), *reinterpret_cast<uint32_t*>(&o1));
}

template <uint32_t H_STATIC, uint32_t SPLIT_K, bool HAS_RES, bool PDL>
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

  uint4 w0 = make_uint4(0, 0, 0, 0), w1 = make_uint4(0, 0, 0, 0);
  uint4 r0 = make_uint4(0, 0, 0, 0), r1 = make_uint4(0, 0, 0, 0);
  if (tid < num_blocks) {
    const uint4* w_u4 = reinterpret_cast<const uint4*>(norm_w + tid * 16u);
    w0 = w_u4[0]; w1 = w_u4[1];
    if constexpr (HAS_RES) {
      const uint4* r_u4 = reinterpret_cast<const uint4*>(residual + static_cast<size_t>(m) * H + tid * 16u);
      r0 = r_u4[0]; r1 = r_u4[1];
    }
  }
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
        s[k].x += val.x; s[k].y += val.y; s[k].z += val.z; s[k].w += val.w;
      }
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      __nv_bfloat162 b0 = __floats2bfloat162_rn(s[k].x * wgs, s[k].y * wgs);
      __nv_bfloat162 b1 = __floats2bfloat162_rn(s[k].z * wgs, s[k].w * wgs);
      float2 f0 = __bfloat1622float2(b0);
      float2 f1 = __bfloat1622float2(b1);
      v[4 * k + 0] = f0.x; v[4 * k + 1] = f0.y; v[4 * k + 2] = f1.x; v[4 * k + 3] = f1.y;
      sum_sq += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
    }
  }

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
  if (lane == 0u) warp_sums[warp] = sum_sq;
  __syncthreads();
  if (warp == 0u) {
    float ws = (lane < 16u) ? warp_sums[lane] : 0.0f;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) ws += __shfl_xor_sync(0xffffffffu, ws, off);
    if (lane == 0u) warp_sums[0] = rsqrtf(ws * inv_h + eps);
  }
  __syncthreads();
  PDLTriggerSecondary<PDL>();

  if (tid < num_blocks) {
    const float inv_rms = warp_sums[0];
    const __nv_bfloat162* bw0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
    const __nv_bfloat162* bw1 = reinterpret_cast<const __nv_bfloat162*>(&w1);
    uint4 out0, out1;
    __nv_bfloat162* bo0 = reinterpret_cast<__nv_bfloat162*>(&out0);
    __nv_bfloat162* bo1 = reinterpret_cast<__nv_bfloat162*>(&out1);
    if constexpr (HAS_RES) {
      const __nv_bfloat162* br0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
      const __nv_bfloat162* br1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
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
    } else {
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        float2 fw0 = __bfloat1622float2(bw0[i]);
        float2 fw1 = __bfloat1622float2(bw1[i]);
        bo0[i] = __floats2bfloat162_rn((v[2 * i] * inv_rms) * fw0.x, (v[2 * i + 1] * inv_rms) * fw0.y);
        bo1[i] = __floats2bfloat162_rn((v[8 + 2 * i] * inv_rms) * fw1.x, (v[9 + 2 * i] * inv_rms) * fw1.y);
      }
    }
    uint4* dst_u4 = reinterpret_cast<uint4*>(out + static_cast<size_t>(m) * H + tid * 16u);
    dst_u4[0] = out0; dst_u4[1] = out1;
  }
}

// ============================================================================
// Pure CUDA Host Launchers (Runtime SM-Count Wave-Exact Selection)
// ============================================================================
enum class W4A16KernelKind : uint8_t {
  BN128 = 0,
  BN64 = 1,
  BK128 = 2,
};

struct W4A16LaunchPlan {
  W4A16KernelKind kind;
  uint32_t sk;
};

inline W4A16LaunchPlan select_w4a16_plan(
    uint32_t M,
    uint32_t N,
    uint32_t K,
    int64_t partials_numel,
    int device_id) {
  const uint32_t num_sms = get_sm_count(device_id);
  const uint32_t gx64 = N >> 6;
  const uint32_t gx128 = (N + 127u) >> 7;
  const uint32_t max_sk_mem =
      (M > 0u && N > 0u && partials_numel > 0)
          ? static_cast<uint32_t>(partials_numel / (static_cast<int64_t>(M) * static_cast<int64_t>(N)))
          : 0u;

  auto clamp_sk = [&](uint32_t raw_sk, uint32_t max_tpl_sk, uint32_t stages) -> uint32_t {
    uint32_t sk = raw_sk;
    if (sk > max_tpl_sk) sk = max_tpl_sk;
    if (sk > stages) sk = stages;
    if (sk > 1u && sk > max_sk_mem) sk = (max_sk_mem >= 1u) ? max_sk_mem : 1u;
    if (sk < 1u) sk = 1u;
    return sk;
  };

  // 1. K % 256 != 0 requires BK=128 fallback.
  if ((K & 255u) != 0u) {
    const uint32_t occ = (M <= 16u) ? 4u : 3u;
    const uint32_t raw = (gx64 > 0u) ? ((occ * num_sms) / gx64) : 1u;
    return {W4A16KernelKind::BK128, clamp_sk(raw, 4u, K >> 7)};
  }

  const uint32_t stages256 = K >> 8;

  // 2. Short-K (<= 4096) at M <= 32 (e.g. attn_o_proj [6656, 4096]): BK=128 SK=4 beats BK=256 by 2 us.
  if (K <= 4096u && M <= 32u && gx64 < num_sms) {
    const uint32_t occ = (M <= 16u) ? 4u : 3u;
    const uint32_t raw = (occ * num_sms) / gx64;
    return {W4A16KernelKind::BK128, clamp_sk(raw, 4u, K >> 7)};
  }

  // 3. Wide shapes (grid_x128 >= num_sms, e.g. draft_gate_up, lm_head): SK = 1 (zero partials).
  if (gx128 >= num_sms) {
    if (M <= 8u && gx64 >= 2u * num_sms) {
      return {W4A16KernelKind::BN64, 1u};
    }
    return {W4A16KernelKind::BN128, 1u};
  }

  // 4. High-M (33..64) on small/medium K (<= 8192): B_N=64 (3 CTAs/SM -> 564 slots) hits exact 1-wave
  //    on qkv_gate (SK=4, 43.0 us), o_proj (SK=5, 26.6/30.7 us), draft_qkv (SK=5, 34.8 us).
  if (M > 32u && K <= 8192u) {
    const uint32_t raw = (3u * num_sms) / gx64;
    return {W4A16KernelKind::BN64, clamp_sk(raw, 5u, stages256)};
  }

  // 5. All other small/medium-N shapes (qkv_gate M<=32, draft_qkv M<=32, draft_down, draft_fc):
  //    B_N=128 (2 CTAs/SM -> 376 slots). Cap SK <= 4 at M <= 8, K <= 8192 to cut reduce overhead.
  uint32_t max_sk = (M <= 8u && K <= 8192u) ? 4u : 7u;
  const uint32_t raw = (2u * num_sms) / gx128;
  return {W4A16KernelKind::BN128, clamp_sk(raw, max_sk, stages256)};
}

template <uint32_t NT>
inline void init_carveouts_for_nt() {
  ensure_max_shared_carveout<sm120_w4a16_v3_bn128_kernel<NT, 1, true>>();
  ensure_max_shared_carveout<sm120_w4a16_v3_bn128_kernel<NT, 2, true>>();
  ensure_max_shared_carveout<sm120_w4a16_v3_bn128_kernel<NT, 3, true>>();
  ensure_max_shared_carveout<sm120_w4a16_v3_bn128_kernel<NT, 4, true>>();
  ensure_max_shared_carveout<sm120_w4a16_v3_bn128_kernel<NT, 5, true>>();
  ensure_max_shared_carveout<sm120_w4a16_v3_bn128_kernel<NT, 6, true>>();
  ensure_max_shared_carveout<sm120_w4a16_v3_bn128_kernel<NT, 7, true>>();
  ensure_max_shared_carveout<sm120_w4a16_v3_bn64_kernel<NT, 1, true>>();
  ensure_max_shared_carveout<sm120_w4a16_v3_bn64_kernel<NT, 2, true>>();
  ensure_max_shared_carveout<sm120_w4a16_v3_bn64_kernel<NT, 3, true>>();
  ensure_max_shared_carveout<sm120_w4a16_v3_bn64_kernel<NT, 4, true>>();
  ensure_max_shared_carveout<sm120_w4a16_v3_bn64_kernel<NT, 5, true>>();
  ensure_max_shared_carveout<sm120_w4a16_swapab_bk128_kernel<NT, 1, true>>();
  ensure_max_shared_carveout<sm120_w4a16_swapab_bk128_kernel<NT, 2, true>>();
  ensure_max_shared_carveout<sm120_w4a16_swapab_bk128_kernel<NT, 3, true>>();
  ensure_max_shared_carveout<sm120_w4a16_swapab_bk128_kernel<NT, 4, true>>();
  ensure_max_shared_carveout<sm120_w4a16_v3_gate_up_swiglu_kernel<NT, true>>();
}

inline void init_carveouts() {
  warm_sm_counts();
  init_carveouts_for_nt<1>();
  init_carveouts_for_nt<2>();
  init_carveouts_for_nt<4>();
  init_carveouts_for_nt<8>();
}

template <uint32_t NT>
inline cudaError_t launch_gemm_stage_nt(
    W4A16LaunchPlan plan,
    const bf16_t* act_bf16,
    const uint8_t* w_fp4,
    const uint8_t* w_sf,
    const float* w_global_scale,
    float* partials,
    bf16_t* out_direct,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    cudaStream_t stream) {
  auto go_bn128 = [&]<uint32_t SK>() -> cudaError_t {
    constexpr auto fn = sm120_w4a16_v3_bn128_kernel<NT, SK, true>;
    ensure_max_shared_carveout<fn>(stream);
    return launch_kernel_pdl(
        dim3((N + 127u) >> 7, SK), dim3(256), stream, true, fn,
        act_bf16, w_fp4, w_sf, w_global_scale,
        (SK > 1u || out_direct == nullptr) ? partials : static_cast<float*>(nullptr),
        out_direct, M, N, K);
  };
  auto go_bn64 = [&]<uint32_t SK>() -> cudaError_t {
    constexpr auto fn = sm120_w4a16_v3_bn64_kernel<NT, SK, true>;
    ensure_max_shared_carveout<fn>(stream);
    return launch_kernel_pdl(
        dim3(N >> 6, SK), dim3(128), stream, true, fn,
        act_bf16, w_fp4, w_sf, w_global_scale,
        (SK > 1u || out_direct == nullptr) ? partials : static_cast<float*>(nullptr),
        out_direct, M, N, K);
  };
  auto go_bk128 = [&]<uint32_t SK>() -> cudaError_t {
    constexpr auto fn = sm120_w4a16_swapab_bk128_kernel<NT, SK, true>;
    ensure_max_shared_carveout<fn>(stream);
    return launch_kernel_pdl(
        dim3(N >> 6, SK), dim3(128), stream, true, fn,
        act_bf16, w_fp4, w_sf, w_global_scale,
        (SK > 1u || out_direct == nullptr) ? partials : static_cast<float*>(nullptr),
        out_direct, M, N, K);
  };

  if (plan.kind == W4A16KernelKind::BN128) {
    switch (plan.sk) {
      case 1u: return go_bn128.template operator()<1>();
      case 2u: return go_bn128.template operator()<2>();
      case 3u: return go_bn128.template operator()<3>();
      case 4u: return go_bn128.template operator()<4>();
      case 5u: return go_bn128.template operator()<5>();
      case 6u: return go_bn128.template operator()<6>();
      default: return go_bn128.template operator()<7>();
    }
  } else if (plan.kind == W4A16KernelKind::BN64) {
    switch (plan.sk) {
      case 1u: return go_bn64.template operator()<1>();
      case 2u: return go_bn64.template operator()<2>();
      case 3u: return go_bn64.template operator()<3>();
      case 4u: return go_bn64.template operator()<4>();
      default: return go_bn64.template operator()<5>();
    }
  } else {
    switch (plan.sk) {
      case 1u: return go_bk128.template operator()<1>();
      case 2u: return go_bk128.template operator()<2>();
      case 3u: return go_bk128.template operator()<3>();
      default: return go_bk128.template operator()<4>();
    }
  }
}

inline cudaError_t launch_gemm_stage(
    W4A16LaunchPlan plan,
    const bf16_t* act_bf16,
    const uint8_t* w_fp4,
    const uint8_t* w_sf,
    const float* w_global_scale,
    float* partials,
    bf16_t* out_direct,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    cudaStream_t stream) {
  if (M <= 8u)       return launch_gemm_stage_nt<1>(plan, act_bf16, w_fp4, w_sf, w_global_scale, partials, out_direct, M, N, K, stream);
  else if (M <= 16u) return launch_gemm_stage_nt<2>(plan, act_bf16, w_fp4, w_sf, w_global_scale, partials, out_direct, M, N, K, stream);
  else if (M <= 32u) return launch_gemm_stage_nt<4>(plan, act_bf16, w_fp4, w_sf, w_global_scale, partials, out_direct, M, N, K, stream);
  else               return launch_gemm_stage_nt<8>(plan, act_bf16, w_fp4, w_sf, w_global_scale, partials, out_direct, M, N, K, stream);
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
  const W4A16LaunchPlan plan = select_w4a16_plan(M, N, K, partials_numel, device_id);
  cudaError_t err = launch_gemm_stage(
      plan, act_bf16, w_fp4, w_sf, w_global_scale, partials,
      (plan.sk == 1u) ? out : static_cast<bf16_t*>(nullptr),
      M, N, K, stream);
  if (err != cudaSuccess || plan.sk == 1u) return err;

  const uint32_t total_vec4 = (M * N) >> 2;
  const dim3 rgrid((total_vec4 + 255u) / 256u);
  auto go_red = [&]<uint32_t SK>() -> cudaError_t {
    return launch_kernel_pdl(
        rgrid, dim3(256), stream, true,
        sm120_w4a16_splitk_reduce_bf16_kernel<SK, true>,
        static_cast<const float*>(partials), w_global_scale, out, M, N);
  };
  switch (plan.sk) {
    case 2u: return go_red.template operator()<2>();
    case 3u: return go_red.template operator()<3>();
    case 4u: return go_red.template operator()<4>();
    case 5u: return go_red.template operator()<5>();
    case 6u: return go_red.template operator()<6>();
    default: return go_red.template operator()<7>();
  }
}

inline cudaError_t launch_w4a16_rmsnorm_gemm(
    const bf16_t* x,
    const bf16_t* norm_w,
    float eps,
    bf16_t* norm_buf,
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
  const float inv_k = 1.0f / static_cast<float>(K);
  cudaError_t err;
  if (K == 6656u) {
    err = launch_kernel_pdl(
        dim3(M), dim3(512), stream, true,
        sm120_rmsnorm_early_pdl_kernel<6656u, true>,
        x, norm_w, eps, inv_k, K, norm_buf, M);
  } else {
    err = launch_kernel_pdl(
        dim3(M), dim3(512), stream, true,
        sm120_rmsnorm_early_pdl_kernel<0u, true>,
        x, norm_w, eps, inv_k, K, norm_buf, M);
  }
  if (err != cudaSuccess) return err;
  return launch_w4a16_gemm(
      norm_buf, w_fp4, w_sf, w_global_scale, partials, partials_numel, out, M, N, K, device_id, stream);
}

template <bool HAS_RES>
inline cudaError_t launch_w4a16_gemm_postnorm_impl(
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
  const W4A16LaunchPlan plan = select_w4a16_plan(M, N, K, partials_numel, device_id);
  // Always pass out_direct=nullptr so SK=1 also writes FP32 partials for fused postnorm epilogue.
  cudaError_t err = launch_gemm_stage(
      plan, act_bf16, w_fp4, w_sf, w_global_scale, partials, static_cast<bf16_t*>(nullptr),
      M, N, K, stream);
  if (err != cudaSuccess) return err;

  const float inv_h = 1.0f / static_cast<float>(N);
  auto go_pn = [&]<uint32_t SK>() -> cudaError_t {
    if (N == 6656u) {
      return launch_kernel_pdl(
          dim3(M), dim3(512), stream, true,
          sm120_w4a16_splitk_reduce_postnorm_res_kernel<6656u, SK, HAS_RES, true>,
          static_cast<const float*>(partials), w_global_scale,
          norm_w, residual, eps, inv_h, N, out, M);
    }
    return launch_kernel_pdl(
        dim3(M), dim3(512), stream, true,
        sm120_w4a16_splitk_reduce_postnorm_res_kernel<0u, SK, HAS_RES, true>,
        static_cast<const float*>(partials), w_global_scale,
        norm_w, residual, eps, inv_h, N, out, M);
  };
  switch (plan.sk) {
    case 1u: return go_pn.template operator()<1>();
    case 2u: return go_pn.template operator()<2>();
    case 3u: return go_pn.template operator()<3>();
    case 4u: return go_pn.template operator()<4>();
    case 5u: return go_pn.template operator()<5>();
    case 6u: return go_pn.template operator()<6>();
    default: return go_pn.template operator()<7>();
  }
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
  return launch_w4a16_gemm_postnorm_impl<true>(
      act_bf16, w_fp4, w_sf, w_global_scale, norm_w, residual, eps, partials, partials_numel, out,
      M, N, K, device_id, stream);
}

inline cudaError_t launch_w4a16_gemm_rmsnorm(
    const bf16_t* act_bf16,
    const uint8_t* w_fp4,
    const uint8_t* w_sf,
    const float* w_global_scale,
    const bf16_t* norm_w,
    float eps,
    float* partials,
    int64_t partials_numel,
    bf16_t* out,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    int device_id,
    cudaStream_t stream) {
  return launch_w4a16_gemm_postnorm_impl<false>(
      act_bf16, w_fp4, w_sf, w_global_scale, norm_w, static_cast<const bf16_t*>(nullptr), eps,
      partials, partials_numel, out, M, N, K, device_id, stream);
}

inline cudaError_t launch_w4a16_gate_up_swiglu(
    const bf16_t* act_bf16,
    const uint8_t* w_fp4,
    const uint8_t* w_sf,
    const float* w_global_scale,
    bf16_t* out,
    uint32_t M,
    uint32_t N_OUT,
    uint32_t K,
    cudaStream_t stream) {
  const dim3 grid(N_OUT >> 6);
  auto go = [&]<uint32_t NT>() -> cudaError_t {
    constexpr auto fn = sm120_w4a16_v3_gate_up_swiglu_kernel<NT, true>;
    ensure_max_shared_carveout<fn>(stream);
    return launch_kernel_pdl(
        grid, dim3(256), stream, true, fn,
        act_bf16, w_fp4, w_sf, w_global_scale, out, M, N_OUT, K);
  };
  if (M <= 8u)       return go.template operator()<1>();
  else if (M <= 16u) return go.template operator()<2>();
  else if (M <= 32u) return go.template operator()<4>();
  else               return go.template operator()<8>();
}

}  // namespace w4a16
}  // namespace blackwell_nvfp4
