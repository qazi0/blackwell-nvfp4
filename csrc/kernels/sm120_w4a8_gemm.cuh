#pragma once
// Decoupled SM120a (Blackwell RTX PRO 6000 / RTX 5090) Dynamic 1x128 W4A8
// (FP8 E4M3 Activation x NVFP4 E2M1 + UE4M3 Block-16 Weight) GEMM Kernel.
//
// Portability And Performance Improvements Over Legacy Header:
//   1. Zero PyTorch, SGLang, or TVM-FFI header dependencies.
//   2. Runtime SM count via get_sm_count(device_id) for wave-exact Split-K on
//      both 188-SM RTX PRO 6000 and 170-SM RTX 5090 (zero hardcoded 188/104/208).
//   3. Opt-in template path (USE_MXF8=true) emitting Blackwell's 2x FP8 MMA
//      instruction mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X
//      .m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 with hardware exponent scaling
//      (common block-32 ue8m0 exponent routed into the MMA scale port + 3-bit
//      mantissa PRMT/LOP3 LUT eliminating all FP16 CVT/MUL instructions in the
//      inner loop), while preserving the verified kind::f8f6f4 default
//      (USE_MXF8=false).

#include "../common/sm120_common.cuh"

#include <cstddef>
#include <cstdint>

namespace blackwell_nvfp4 {
namespace w4a8 {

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

template <bool USE_MXF8>
__device__ __forceinline__ void mma_fp8_m16n8k32_zero(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfb_ue8m0 = 0x7fu) {
  const float z = 0.0f;
  if constexpr (USE_MXF8) {
    // sfa stays unit 0x7F (activation 1x128 FP32 scales apply after K=128);
    // sfb carries the block-32 common ue8m0 exponent for weight row g = lane >> 2.
    constexpr uint32_t unit_ue8m0 = 0x7fu;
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
          "r"(unit_ue8m0), "h"(bid), "h"(tid),
          "r"(sfb_ue8m0), "h"(bid), "h"(tid));
  } else {
    (void)sfb_ue8m0;
    asm volatile(
        "mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1), "f"(z));
  }
}

template <bool USE_MXF8>
__device__ __forceinline__ void mma_fp8_m16n8k32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfb_ue8m0 = 0x7fu) {
  if constexpr (USE_MXF8) {
    constexpr uint32_t unit_ue8m0 = 0x7fu;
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
          "r"(unit_ue8m0), "h"(bid), "h"(tid),
          "r"(sfb_ue8m0), "h"(bid), "h"(tid));
  } else {
    (void)sfb_ue8m0;
    asm volatile(
        "mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1));
  }
}

// ============================================================================
// Pure INT32/PRMT/LOP3 NVFP4 -> E4M3 + Hardware UE8M0 Exponent Dequantizer
//
// Each 32-element K-chunk has two block-16 ue4m3 scale bytes (sf0, sf1).
// We factor out the larger base-2 exponent into sfb_ue8m0 = 115 + e_max
// (applying 2^(e_max - 12) = 2^(e_max - 7) * 2^-5 in the mxf8f6f4 scale port),
// while a 64-byte constant table maps the 3-bit scale mantissa m in [0..7]
// and 3-bit e2m1 magnitude [0..7] directly to e4m3 bytes prescaled by 2^5.
// Because every non-zero LUT byte has e4m3 exponent in [11..15], any relative
// half-block exponent shift delta_e in [1..10] is a single integer subtract
// on the 2-word LUT before a 1-cycle prmt.b32 4-way table lookup.
// Zero FP16 CVT or HMUL instructions; dual-issues cleanly with Tensor Cores.
// ============================================================================
__device__ __forceinline__ void normalize_ue4m3_scale(
    uint32_t sf_byte, int32_t& e_eff, uint32_t& m_eff, bool& is_zero) {
  uint32_t s = sf_byte & 0x7fu;
  if (s == 0u) {
    e_eff = -16;
    m_eff = 0u;
    is_zero = true;
    return;
  }
  if (s == 0x7fu) s = 0x7eu;  // Clamp non-finite NaN sentinel to max finite 448.0
  is_zero = false;
  const uint32_t e = s >> 3;
  const uint32_t m = s & 7u;
  if (e != 0u) {
    e_eff = static_cast<int32_t>(e);
    m_eff = m;
  } else if (m >= 4u) {
    e_eff = 0;
    m_eff = (m - 4u) << 1;
  } else if (m >= 2u) {
    e_eff = -1;
    m_eff = (m - 2u) << 2;
  } else {
    e_eff = -2;
    m_eff = 0u;
  }
}

__device__ __forceinline__ uint8_t shift_e4m3_byte_subnormal_safe(uint8_t b, int32_t delta_e) {
  if (b == 0u) return 0u;
  const int32_t exp = static_cast<int32_t>((b >> 3) & 0xFu);
  const int32_t man = static_cast<int32_t>(b & 7u);
  if (exp > delta_e) {
    return static_cast<uint8_t>(((exp - delta_e) << 3) | man);
  }
  const int32_t sh = (delta_e - exp) + 1;
  if (sh >= 5) return 0u;
  const int32_t sub_m = ((8 + man) + (1 << (sh - 1))) >> sh;
  return static_cast<uint8_t>(sub_m & 7);
}

__device__ __forceinline__ uint2 adjust_nvfp4_lut_for_delta(uint2 lut, int32_t delta_e) {
  if (delta_e == 0) {
    return lut;
  }
  if (delta_e <= 10) {
    const uint32_t d = static_cast<uint32_t>(delta_e);
    return make_uint2(lut.x - d * 0x08080800u, lut.y - d * 0x08080808u);
  }
  if (delta_e >= 14) {
    // Intentional underflow truncation: for delta_e in 14..17, the smaller adjacent block's
    // scale is < 2^-14 (~6.1e-5) relative to the larger block max, well below FP8 E4M3 precision.
    return make_uint2(0u, 0u);
  }
  // Rare 11 <= delta_e <= 13: exact subnormal rounding across 7 non-zero entries.
  uint32_t lo = 0u;
  uint32_t hi = 0u;
  #pragma unroll
  for (int i = 1; i < 4; ++i) {
    uint8_t nb = shift_e4m3_byte_subnormal_safe(static_cast<uint8_t>((lut.x >> (8 * i)) & 0xFFu), delta_e);
    lo |= static_cast<uint32_t>(nb) << (8 * i);
  }
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint8_t nb = shift_e4m3_byte_subnormal_safe(static_cast<uint8_t>((lut.y >> (8 * i)) & 0xFFu), delta_e);
    hi |= static_cast<uint32_t>(nb) << (8 * i);
  }
  return make_uint2(lo, hi);
}

__device__ __forceinline__ uint32_t prmt_dequant_4x_e2m1(uint16_t w16, uint2 lut) {
  const uint32_t w32 = static_cast<uint32_t>(w16);
  const uint32_t sel = w32 & 0x7777u;
  uint32_t mag, sp, out;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(mag) : "r"(lut.x), "r"(lut.y), "r"(sel));
  asm("prmt.b32 %0, %1, 0, 0x1100;\n" : "=r"(sp) : "r"(w32));
  // lop3 imm 0xF8 = A | (B & C): inject sign bits s1, s3 (bits 15, 31) and s0, s2 (bits 7, 23).
  asm("lop3.b32 %0, %1, %2, %3, 0xF8;\n" : "=r"(out) : "r"(mag), "r"(sp), "r"(0x80008000u));
  asm("lop3.b32 %0, %1, %2, %3, 0xF8;\n" : "=r"(out) : "r"(out), "r"(sp << 4), "r"(0x00800080u));
  return out;
}

__device__ __forceinline__ void dequant_nvfp4x8_to_e4m3x8_mxf8(
    uint32_t& b0, uint32_t& b1, uint32_t& sfb_ue8m0,
    uint16_t w_lo16, uint16_t w_hi16, uint16_t sf_pair) {
  static constexpr uint2 kNvfp4MantLut[8] = {
      {0x64605800u, 0x74706c68u},  // m=0: (1 + 0/8) * 32 * e2m1_mag
      {0x66615900u, 0x76716e69u},  // m=1: (1 + 1/8) * 32 * e2m1_mag
      {0x67625a00u, 0x77726f6au},  // m=2: (1 + 2/8) * 32 * e2m1_mag
      {0x68635b00u, 0x7873706bu},  // m=3: (1 + 3/8) * 32 * e2m1_mag
      {0x69645c00u, 0x7974716cu},  // m=4: (1 + 4/8) * 32 * e2m1_mag
      {0x6a655d00u, 0x7a75726du},  // m=5: (1 + 5/8) * 32 * e2m1_mag
      {0x6a665e00u, 0x7a76726eu},  // m=6: (1 + 6/8) * 32 * e2m1_mag
      {0x6b675f00u, 0x7b77736fu},  // m=7: (1 + 7/8) * 32 * e2m1_mag
  };

  int32_t e0, e1;
  uint32_t m0, m1;
  bool z0, z1;
  normalize_ue4m3_scale(static_cast<uint32_t>(sf_pair & 0xFFu), e0, m0, z0);
  normalize_ue4m3_scale(static_cast<uint32_t>(sf_pair >> 8), e1, m1, z1);

  if (z0 && z1) {
    b0 = 0u;
    b1 = 0u;
    sfb_ue8m0 = 0x7fu;
    return;
  }

  const int32_t e_max = z0 ? e1 : (z1 ? e0 : (e0 > e1 ? e0 : e1));
  sfb_ue8m0 = static_cast<uint32_t>(115 + e_max);

  const uint2 lut0 = z0 ? make_uint2(0u, 0u) : adjust_nvfp4_lut_for_delta(kNvfp4MantLut[m0], e_max - e0);
  const uint2 lut1 = z1 ? make_uint2(0u, 0u) : adjust_nvfp4_lut_for_delta(kNvfp4MantLut[m1], e_max - e1);

  b0 = prmt_dequant_4x_e2m1(w_lo16, lut0);
  b1 = prmt_dequant_4x_e2m1(w_hi16, lut1);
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

  uint16_t p01, p23, p45, p67;
  asm("{ .reg .b8 x0, x1, x2, x3;\n\t"
      "  .reg .b32 f0, f1, f2, f3;\n\t"
      "  mov.b32 {x0, x1, x2, x3}, %4;\n\t"
      "  cvt.rn.f16x2.e2m1x2 f0, x0;\n\t"
      "  cvt.rn.f16x2.e2m1x2 f1, x1;\n\t"
      "  cvt.rn.f16x2.e2m1x2 f2, x2;\n\t"
      "  cvt.rn.f16x2.e2m1x2 f3, x3;\n\t"
      "  mul.rn.f16x2 f0, f0, %5;\n\t"
      "  mul.rn.f16x2 f1, f1, %5;\n\t"
      "  mul.rn.f16x2 f2, f2, %6;\n\t"
      "  mul.rn.f16x2 f3, f3, %6;\n\t"
      "  cvt.rn.satfinite.e4m3x2.f16x2 %0, f0;\n\t"
      "  cvt.rn.satfinite.e4m3x2.f16x2 %1, f1;\n\t"
      "  cvt.rn.satfinite.e4m3x2.f16x2 %2, f2;\n\t"
      "  cvt.rn.satfinite.e4m3x2.f16x2 %3, f3;\n\t"
      "}\n"
      : "=h"(p01), "=h"(p23), "=h"(p45), "=h"(p67)
      : "r"(w_packed), "r"(s0_dup), "r"(s1_dup));
  asm("mov.b32 %0, {%1, %2};\n" : "=r"(b0) : "h"(p01), "h"(p23));
  asm("mov.b32 %0, {%1, %2};\n" : "=r"(b1) : "h"(p45), "h"(p67));
}

template <bool PDL>
__global__ __launch_bounds__(256) void sm120_quant_bf16_to_fp8_1x128_kmajor_kernel(
    const bf16_t* __restrict__ x,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_scale,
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

template <uint32_t BM, uint32_t STAGES, uint32_t SPLIT_K, bool PDL, bool USE_MXF8>
__global__ __launch_bounds__(2 * BM, 2) void sm120_w4a8_1x128_gemm_v2_kernel(
    const uint8_t* __restrict__ act_fp8,
    const float* __restrict__ act_scale,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sf,
    const float* __restrict__ w_global_scale,
    void* __restrict__ out_ptr,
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

      uint32_t b0, b1;
      uint32_t sfb0 = 0x7fu;
      if constexpr (USE_MXF8) {
        dequant_nvfp4x8_to_e4m3x8_mxf8(b0, b1, sfb0, w0_lo, w0_hi, sfp0);
      } else {
        dequant_nvfp4x8_to_e4m3x8_prescaled(b0, b1, w0_lo, w0_hi, sfp0);
      }
      #pragma unroll
      for (uint32_t wm = 0; wm < 4; ++wm) {
        if (ik == 0u) {
          mma_fp8_m16n8k32_zero<USE_MXF8>(
              tile_d[wm][0][0], tile_d[wm][0][1], tile_d[wm][0][2], tile_d[wm][0][3],
              a0[wm], a1[wm], a2[wm], a3[wm], b0, b1, sfb0);
        } else {
          mma_fp8_m16n8k32<USE_MXF8>(
              tile_d[wm][0][0], tile_d[wm][0][1], tile_d[wm][0][2], tile_d[wm][0][3],
              a0[wm], a1[wm], a2[wm], a3[wm], b0, b1, sfb0);
        }
      }

      uint32_t sfb1 = 0x7fu;
      if constexpr (USE_MXF8) {
        dequant_nvfp4x8_to_e4m3x8_mxf8(b0, b1, sfb1, w1_lo, w1_hi, sfp1);
      } else {
        dequant_nvfp4x8_to_e4m3x8_prescaled(b0, b1, w1_lo, w1_hi, sfp1);
      }
      #pragma unroll
      for (uint32_t wm = 0; wm < 4; ++wm) {
        if (ik == 0u) {
          mma_fp8_m16n8k32_zero<USE_MXF8>(
              tile_d[wm][1][0], tile_d[wm][1][1], tile_d[wm][1][2], tile_d[wm][1][3],
              a0[wm], a1[wm], a2[wm], a3[wm], b0, b1, sfb1);
        } else {
          mma_fp8_m16n8k32<USE_MXF8>(
              tile_d[wm][1][0], tile_d[wm][1][1], tile_d[wm][1][2], tile_d[wm][1][3],
              a0[wm], a1[wm], a2[wm], a3[wm], b0, b1, sfb1);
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
    const float alpha = (USE_MXF8 ? 1.0f : 8.0f) * __ldg(w_global_scale);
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

template <uint32_t SPLIT_K, bool PDL, bool USE_MXF8 = false>
__global__ void sm120_w4a8_splitk_reduce_bf16_kernel(
    const float* __restrict__ partials,
    const float* __restrict__ w_global_scale,
    bf16_t* __restrict__ out,
    uint32_t M,
    uint32_t N) {
  const uint32_t total_vec4 = (M * N) >> 2;
  const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  const float alpha = (USE_MXF8 ? 1.0f : 8.0f) * __ldg(w_global_scale);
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
  __nv_bfloat162 o0 = __floats2bfloat162_rn(sum.x * alpha, sum.y * alpha);
  __nv_bfloat162 o1 = __floats2bfloat162_rn(sum.z * alpha, sum.w * alpha);
  PDLTriggerSecondary<PDL>();
  reinterpret_cast<uint2*>(out)[idx] =
      make_uint2(*reinterpret_cast<uint32_t*>(&o0), *reinterpret_cast<uint32_t*>(&o1));
}

// ============================================================================
// Pure CUDA Host Launchers (Runtime SM-Count Wave-Exact Split-K)
// ============================================================================
inline uint32_t select_split_k(
    uint32_t total_ctas,
    uint32_t num_k128,
    int64_t partials_numel,
    uint32_t M,
    uint32_t N,
    int device_id) {
  const uint32_t num_sms = get_sm_count(device_id);
  const uint32_t wave_slots = 2u * num_sms;  // 2 CTAs/SM across BM=64 & BM=128
  auto fits = [&](uint32_t sk) {
    return partials_numel >= static_cast<int64_t>(sk) * M * N;
  };
  // Deep-K small-CTA shapes (e.g. draft_fc K=33280) saturate 2 waves with SK=7.
  if (total_ctas * 7u <= 2u * wave_slots && num_k128 >= 128u && fits(7u)) {
    return 7u;
  }
  // Deep-K medium-CTA shapes (2 waves) or standard small-CTA shapes (1 wave) with SK=3.
  if (total_ctas * 3u <= 2u * wave_slots && num_k128 >= 128u && fits(3u)) {
    return 3u;
  }
  if (total_ctas * 3u <= wave_slots && num_k128 >= 24u && fits(3u)) {
    return 3u;
  }
  if (total_ctas * 2u <= wave_slots && num_k128 >= 16u && fits(2u)) {
    return 2u;
  }
  return 1u;
}

template <bool USE_MXF8>
inline void init_carveouts_variant() {
  ensure_max_shared_carveout<sm120_w4a8_1x128_gemm_v2_kernel<64, 3, 1, true, USE_MXF8>>();
  ensure_max_shared_carveout<sm120_w4a8_1x128_gemm_v2_kernel<64, 3, 2, true, USE_MXF8>>();
  ensure_max_shared_carveout<sm120_w4a8_1x128_gemm_v2_kernel<64, 3, 3, true, USE_MXF8>>();
  ensure_max_shared_carveout<sm120_w4a8_1x128_gemm_v2_kernel<64, 3, 7, true, USE_MXF8>>();
  ensure_max_shared_carveout<sm120_w4a8_1x128_gemm_v2_kernel<128, 2, 1, true, USE_MXF8>>();
  ensure_max_shared_carveout<sm120_w4a8_1x128_gemm_v2_kernel<128, 2, 2, true, USE_MXF8>>();
  ensure_max_shared_carveout<sm120_w4a8_1x128_gemm_v2_kernel<128, 2, 3, true, USE_MXF8>>();
  ensure_max_shared_carveout<sm120_w4a8_1x128_gemm_v2_kernel<128, 2, 7, true, USE_MXF8>>();
}

inline void init_carveouts() {
  warm_sm_counts();
  init_carveouts_variant<false>();
  init_carveouts_variant<true>();
}

inline cudaError_t launch_quant_bf16_to_fp8_1x128(
    const bf16_t* x,
    uint8_t* out_fp8,
    float* out_scale,
    uint32_t M,
    uint32_t K,
    cudaStream_t stream) {
  const uint32_t M_pad = (M + 3u) & ~3u;
  const uint32_t num_k128 = K >> 7;
  return launch_kernel_pdl(
      dim3((num_k128 + 7u) >> 3, M), dim3(256), stream, true,
      sm120_quant_bf16_to_fp8_1x128_kmajor_kernel<true>,
      x, out_fp8, out_scale, M, M_pad, K);
}

inline cudaError_t launch_w4a8_gemm_1x128(
    const uint8_t* act_fp8,
    const float* act_scale,
    const uint8_t* w_fp4,
    const uint8_t* w_sf,
    const float* w_global_scale,
    float* partials,
    int64_t partials_numel,
    bf16_t* out,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    bool use_mxf8,
    int device_id,
    cudaStream_t stream) {
  const uint32_t M_pad = (M + 3u) & ~3u;
  const uint32_t grid_n = N >> 6;
  const uint32_t num_k128 = K >> 7;

  auto dispatch_all = [&]<uint32_t BM, uint32_t STAGES, bool USE_MXF8>() -> cudaError_t {
    const uint32_t grid_m = (M + BM - 1u) / BM;
    const uint32_t total_ctas = grid_n * grid_m;
    constexpr uint32_t THREADS = 2 * BM;
    const uint32_t sk = select_split_k(total_ctas, num_k128, partials_numel, M, N, device_id);

    auto launch_sk = [&]<uint32_t SK>() -> cudaError_t {
      constexpr auto fn = sm120_w4a8_1x128_gemm_v2_kernel<BM, STAGES, SK, true, USE_MXF8>;
      ensure_max_shared_carveout<fn>(stream);
      if constexpr (SK == 1) {
        return launch_kernel_pdl(
            dim3(total_ctas, 1, 1), dim3(THREADS), stream, true, fn,
            act_fp8, act_scale, w_fp4, w_sf, w_global_scale,
            static_cast<void*>(out), M, M_pad, N, K);
      } else {
        cudaError_t err = launch_kernel_pdl(
            dim3(total_ctas, 1, SK), dim3(THREADS), stream, true, fn,
            act_fp8, act_scale, w_fp4, w_sf, w_global_scale,
            static_cast<void*>(partials), M, M_pad, N, K);
        if (err != cudaSuccess) return err;
        const uint32_t total_vec4 = (M * N) >> 2;
        return launch_kernel_pdl(
            dim3((total_vec4 + 255u) / 256u), dim3(256), stream, true,
            sm120_w4a8_splitk_reduce_bf16_kernel<SK, true, USE_MXF8>,
            static_cast<const float*>(partials), w_global_scale, out, M, N);
      }
    };

    if (sk == 7u)      return launch_sk.template operator()<7>();
    else if (sk == 3u) return launch_sk.template operator()<3>();
    else if (sk == 2u) return launch_sk.template operator()<2>();
    return launch_sk.template operator()<1>();
  };

  if (use_mxf8) {
    if (M > 64u) return dispatch_all.template operator()<128, 2, true>();
    return dispatch_all.template operator()<64, 3, true>();
  } else {
    if (M > 64u) return dispatch_all.template operator()<128, 2, false>();
    return dispatch_all.template operator()<64, 3, false>();
  }
}

}  // namespace w4a8
}  // namespace blackwell_nvfp4
