#pragma once
// Generic SM120a (Blackwell RTX PRO 6000 / RTX 5090) Swap-AB + Split-K NVFP4 W4A4 GEMM v4,
// Fused RMSNorm + NVFP4 Quantize, Fused GateUp + SwiGLU + NVFP4 Quantize,
// Standalone BF16 -> NVFP4 Quantize, and Fused Split-K Reduce (+ Residual / Post-FFN RMSNorm)
// for arbitrary dense ModelOpt NVFP4 models (1 <= M <= 128, N % 64 == 0, K % 256 == 0).
//
// Core SM120a Microarchitecture:
//   1. Native mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64 (weights in A
//      M_mma=16, tokens in B N_mma=8 -> zero M-tile padding waste at small M=1..64).
//   2. B_K = 512 (256B contiguous GDDR7 bursts) for M <= 16 when K % 512 == 0,
//      B_K = 256 (128B bursts) for M = 17..64 or K % 512 != 0.
//   3. 64 contiguous weight rows/CTA, zero intra-CTA Warp-Split-K, 2-3 CTAs/SM,
//      plain cp.async.cg 16B / cp.async.ca 4B + SMEM-staged sSFB (0 global __ldg in K-loop).
//   4. Dynamic wave-exact Split-K in {1, 2, 3, 4} targeting 188 SMs x 2 CTAs/SM = 376 slots:
//        - N=5120  (Qwen3-32B down/o_proj):  80 x SK=4 = 320 CTAs (1 wave)
//        - N=6656  (Muse-Glimmer down_proj): 104 x SK=3 = 312 CTAs (1 wave)
//        - N=10240 (Qwen3-32B qkv_proj):     160 x SK=2 = 320 CTAs (1 wave)
//        - N>=12288 (wide projections):      SK=1 direct BF16 store (zero partials)

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <mutex>

namespace muse_sm120 {
using namespace sglang;
using namespace device;

__device__ __forceinline__ float rcp_approx(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ void cp_async_16B_plain(uint32_t smem_addr, const void* gmem_ptr) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void cp_async_4B_plain(uint32_t smem_addr, const void* gmem_ptr) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void cp_async_16B_pred_zero(
    uint32_t smem_addr, const void* gmem_ptr, uint32_t src_bytes) {
  asm volatile(
      "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
      :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes)
      : "memory");
}

__device__ __forceinline__ void cp_async_4B_pred_zero(
    uint32_t smem_addr, const void* gmem_ptr, uint32_t src_bytes) {
  asm volatile(
      "cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
      :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes)
      : "memory");
}

__device__ __forceinline__ void mma_nvfp4_m16n8k64(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
      "%10, {0, 0}, %11, {0, 0};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "r"(sfa), "r"(sfb));
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint32_t smem_addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
      : "r"(smem_addr));
}

__device__ __forceinline__ void ldmatrix_x2(
    uint32_t& b0, uint32_t& b1, uint32_t smem_addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
      : "=r"(b0), "=r"(b1)
      : "r"(smem_addr));
}

// Byte offset in 128x4 swizzled scale tensor for logical (row, group), where group = k / 16.
__device__ __forceinline__ size_t sf_offset_128x4(uint32_t row, uint32_t group, uint32_t K_sf_pad) {
  const size_t block_n = row >> 7;
  const size_t block_k = group >> 2;
  const size_t r_mod32 = row & 31u;
  const size_t r_div32 = (row >> 5) & 3u;
  const size_t g_mod4  = group & 3u;
  return block_n * (size_t(128) * K_sf_pad)
       + (block_k << 9)
       + (r_mod32 << 4)
       + (r_div32 << 2)
       + g_mod4;
}

// Conflict-free XOR swizzle for both 128B (B_K=256) and 256B (B_K=512) FP4 SMEM rows.
template <uint32_t BK_BYTES>
__device__ __forceinline__ uint32_t swizzle_row(uint32_t row, uint32_t col16) {
  static_assert(BK_BYTES == 128 || BK_BYTES == 256, "BK_BYTES must be 128 or 256");
  return row * BK_BYTES + ((col16 ^ (row & 7u)) << 4);
}

__device__ __forceinline__ uint32_t cvt_fp4x2_u32(float hi, float lo) {
  uint32_t d;
  asm volatile(
      "{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %1, %2; cvt.u32.u8 %0, t; }\n"
      : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}

__device__ __forceinline__ float fast_silu_mul(float g, float u) {
  float e;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(-g * 1.4426950408889634f));
  return (g * u) * rcp_approx(1.0f + e);
}

__device__ __forceinline__ void warp_quantize16_store(
    float v0, float v8, float scale_inv,
    uint32_t tok, uint32_t M, uint32_t n0, uint32_t N_out, uint32_t g,
    uint8_t* __restrict__ out_fp4, uint8_t* __restrict__ out_sf) {
  float amax = fmaxf(fabsf(v0), fabsf(v8));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));

  float raw_sf = amax * (0.16666666666666666f * scale_inv);
  __nv_fp8_e4m3 sf_fp8(raw_sf);
  uint8_t sf_byte = sf_fp8.__x;
  float sf_f32 = static_cast<float>(sf_fp8);
  float q_mul = (sf_f32 > 0.0f) ? (scale_inv * rcp_approx(sf_f32)) : 0.0f;

  float q0 = v0 * q_mul;
  float q8 = v8 * q_mul;

  float q0_pair = __shfl_xor_sync(0xffffffffu, q0, 4);
  float q8_pair = __shfl_xor_sync(0xffffffffu, q8, 4);

  uint32_t b_lo = cvt_fp4x2_u32(q0_pair, q0);
  uint32_t b_hi = cvt_fp4x2_u32(q8_pair, q8);

  uint32_t b_lo_2 = __shfl_xor_sync(0xffffffffu, b_lo, 8);
  uint32_t b_hi_2 = __shfl_xor_sync(0xffffffffu, b_hi, 8);
  uint32_t h_lo = b_lo | (b_lo_2 << 8);
  uint32_t h_hi = b_hi | (b_hi_2 << 8);

  uint32_t h_lo_4 = __shfl_xor_sync(0xffffffffu, h_lo, 16);
  uint32_t h_hi_4 = __shfl_xor_sync(0xffffffffu, h_hi, 16);
  uint32_t pack0 = h_lo | (h_lo_4 << 16);
  uint32_t pack1 = h_hi | (h_hi_4 << 16);

  if (g == 0 && tok < M) {
    uint2 packed = make_uint2(pack0, pack1);
    *reinterpret_cast<uint2*>(out_fp4 + static_cast<size_t>(tok) * (N_out >> 1) + (n0 >> 1)) = packed;
    out_sf[sf_offset_128x4(tok, n0 >> 4, N_out >> 4)] = sf_byte;
  }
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
// Kernel 0a: Generic Fused RMSNorm + NVFP4 Block-16 Quantize (any H % 16 == 0, H <= 8192)
// ============================================================================
template <bool PDL>
__global__ __launch_bounds__(512) void sm120_fused_rmsnorm_fp4_quant_kernel(
    const bf16_t* __restrict__ x,
    const bf16_t* __restrict__ norm_w,
    const float* __restrict__ scale_inv_ptr,
    float eps,
    float inv_h,
    uint32_t H,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sf) {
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
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * H + tid * 16u);
    uint4 r0 = x_u4[0];
    uint4 r1 = x_u4[1];
    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 f0 = __bfloat1622float2(b0[i]);
      float2 f1 = __bfloat1622float2(b1[i]);
      v[2 * i]      = f0.x;
      v[2 * i + 1]  = f0.y;
      v[8 + 2 * i]  = f1.x;
      v[9 + 2 * i]  = f1.y;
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
    const float scale_inv = __ldg(scale_inv_ptr);
    const uint4* w_u4 = reinterpret_cast<const uint4*>(norm_w + tid * 16u);
    uint4 w0 = w_u4[0];
    uint4 w1 = w_u4[1];
    const __nv_bfloat162* bw0 = reinterpret_cast<const __nv_bfloat162*>(&w0);
    const __nv_bfloat162* bw1 = reinterpret_cast<const __nv_bfloat162*>(&w1);

    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 fw0 = __bfloat1622float2(bw0[i]);
      float2 fw1 = __bfloat1622float2(bw1[i]);
      v[2 * i]     = (v[2 * i] * inv_rms) * fw0.x;
      v[2 * i + 1] = (v[2 * i + 1] * inv_rms) * fw0.y;
      v[8 + 2 * i] = (v[8 + 2 * i] * inv_rms) * fw1.x;
      v[9 + 2 * i] = (v[9 + 2 * i] * inv_rms) * fw1.y;
      amax = fmaxf(amax, fabsf(v[2 * i]));
      amax = fmaxf(amax, fabsf(v[2 * i + 1]));
      amax = fmaxf(amax, fabsf(v[8 + 2 * i]));
      amax = fmaxf(amax, fabsf(v[9 + 2 * i]));
    }

    float raw_sf = amax * (0.16666666666666666f * scale_inv);
    __nv_fp8_e4m3 sf_fp8(raw_sf);
    float sf_f32 = static_cast<float>(sf_fp8);
    float q_mul = (sf_f32 > 0.0f) ? (scale_inv * rcp_approx(sf_f32)) : 0.0f;

    uint32_t pack0 = 0u, pack1 = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      pack0 |= cvt_fp4x2_u32(v[2 * i + 1] * q_mul, v[2 * i] * q_mul) << (8 * i);
      pack1 |= cvt_fp4x2_u32(v[9 + 2 * i] * q_mul, v[8 + 2 * i] * q_mul) << (8 * i);
    }
    *reinterpret_cast<uint2*>(out_fp4 + static_cast<size_t>(m) * (H >> 1) + tid * 8u) = make_uint2(pack0, pack1);
    out_sf[sf_offset_128x4(m, tid, num_blocks)] = sf_fp8.__x;
  }
}

// ============================================================================
// Kernel 0b: Generic BF16 -> NVFP4 Block-16 Quantize (any K % 64 == 0, 1 <= M <= 128)
// Used for pre-norm models (Qwen3/Llama/Mistral) and standalone W4A4 linear projections.
// ============================================================================
template <bool PDL>
__global__ __launch_bounds__(256) void sm120_bf16_to_fp4_quant_kernel(
    const bf16_t* __restrict__ x,
    const float* __restrict__ scale_inv_ptr,
    uint32_t K,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sf) {
  const uint32_t num_blocks = K >> 4;
  const uint32_t m = blockIdx.y;
  const uint32_t blk = blockIdx.x * blockDim.x + threadIdx.x;

  PDLWaitPrimary<PDL>();
  if (blk >= num_blocks) return;

  const uint4* x_u4 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * K + blk * 16u);
  uint4 r0 = x_u4[0];
  uint4 r1 = x_u4[1];
  const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
  const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1);

  float v[16];
  float amax = 0.0f;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 f0 = __bfloat1622float2(b0[i]);
    float2 f1 = __bfloat1622float2(b1[i]);
    v[2 * i]      = f0.x;
    v[2 * i + 1]  = f0.y;
    v[8 + 2 * i]  = f1.x;
    v[9 + 2 * i]  = f1.y;
    amax = fmaxf(amax, fabsf(f0.x));
    amax = fmaxf(amax, fabsf(f0.y));
    amax = fmaxf(amax, fabsf(f1.x));
    amax = fmaxf(amax, fabsf(f1.y));
  }

  const float scale_inv = __ldg(scale_inv_ptr);
  float raw_sf = amax * (0.16666666666666666f * scale_inv);
  __nv_fp8_e4m3 sf_fp8(raw_sf);
  float sf_f32 = static_cast<float>(sf_fp8);
  float q_mul = (sf_f32 > 0.0f) ? (scale_inv * rcp_approx(sf_f32)) : 0.0f;

  uint32_t pack0 = 0u, pack1 = 0u;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    pack0 |= cvt_fp4x2_u32(v[2 * i + 1] * q_mul, v[2 * i] * q_mul) << (8 * i);
    pack1 |= cvt_fp4x2_u32(v[9 + 2 * i] * q_mul, v[8 + 2 * i] * q_mul) << (8 * i);
  }

  PDLTriggerSecondary<PDL>();
  *reinterpret_cast<uint2*>(out_fp4 + static_cast<size_t>(m) * (K >> 1) + blk * 8u) = make_uint2(pack0, pack1);
  out_sf[sf_offset_128x4(m, blk, num_blocks)] = sf_fp8.__x;
}

// ============================================================================
// Kernel 1 (v4): Generic 64-Row Zero-Warp-Split-K Fused GateUp + SwiGLU + FP4Quant
// Supports any N_OUT % 128 == 0 and K % BK == 0 (BK in {256, 512}).
// ============================================================================
template <uint32_t NT, uint32_t BK, bool PDL>
__global__ __launch_bounds__(128, 2) void sm120_fused_gate_up_swiglu_fp4_v3_kernel(
    const uint8_t* __restrict__ act_fp4,
    const uint8_t* __restrict__ act_sf,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sf,
    const float* __restrict__ alpha_ptr,
    const float* __restrict__ down_in_scale_inv_ptr,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sf,
    uint32_t M,
    uint32_t N_OUT,
    uint32_t K) {
  static_assert(BK == 256 || BK == 512, "BK must be 256 or 512");
  const uint32_t K_HALF = K >> 1;
  const uint32_t K_SF = K >> 4;
  constexpr uint32_t BK_BYTES = BK >> 1;   // 256 (BK=512) or 128 (BK=256)
  constexpr uint32_t HALVES = BK >> 6;     // 8 (BK=512) or 4 (BK=256)
  constexpr uint32_t M_TILE = NT * 8;
  const uint32_t NUM_STAGES = K / BK;
  const size_t UP_W_OFF = static_cast<size_t>(N_OUT) * K_HALF;
  const size_t UP_SF_OFF = static_cast<size_t>(N_OUT) * K_SF;

  union SmemUnion {
    struct {
      alignas(16) uint8_t  sW[2][64 * BK_BYTES];
      alignas(16) uint8_t  sB[2][M_TILE * BK_BYTES];
      alignas(16) uint32_t sSFA[2][HALVES][64];
      alignas(16) uint32_t sSFB[2][HALVES][M_TILE];
      alignas(16) uint8_t  occ_pad[(BK == 256 && NT == 4) ? 6144 : 16];
    } main;
    struct {
      alignas(16) float up_exch[2][NT][4][32];
    } epilogue;
  };
  __shared__ SmemUnion smem;

  const uint32_t tid  = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t g    = lane >> 2;
  const uint32_t t    = lane & 3u;

  const uint32_t n0 = blockIdx.x * 32u;  // 32 contiguous gate rows + 32 contiguous up rows

  constexpr uint32_t CHUNKS_PER_ROW = BK_BYTES >> 4;
  constexpr uint32_t ROWS_PER_PASS  = 128 / CHUNKS_PER_ROW;
  const uint32_t ld_row_in_pass = tid / CHUNKS_PER_ROW;
  const uint32_t ld_col16       = tid & (CHUNKS_PER_ROW - 1u);

  const uint8_t* gW_gate_base = w_fp4 + static_cast<size_t>(n0 + ld_row_in_pass) * K_HALF + (ld_col16 << 4);
  const uint8_t* gW_up_base   = gW_gate_base + UP_W_OFF;

  const uint32_t sfa_r32       = tid & 31u;
  const uint32_t sfa_half_base = tid >> 5;  // 0..3
  const size_t sfa_gate_base   = sf_offset_128x4(n0 + sfa_r32, sfa_half_base << 2, K_SF);
  const size_t sfa_up_base     = sfa_gate_base + UP_SF_OFF;

  auto issue_weights = [&](uint32_t st, uint32_t buf) {
    const size_t k_byte_off = static_cast<size_t>(st) * BK_BYTES;
    const uint32_t sW_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem.main.sW[buf]));
    #pragma unroll
    for (uint32_t pass = 0; pass < 32 / ROWS_PER_PASS; ++pass) {
      const uint32_t r32 = pass * ROWS_PER_PASS + ld_row_in_pass;
      const size_t row_off = static_cast<size_t>(pass * ROWS_PER_PASS) * K_HALF + k_byte_off;
      cp_async_16B_plain(sW_base + swizzle_row<BK_BYTES>(r32,       ld_col16), gW_gate_base + row_off);
      cp_async_16B_plain(sW_base + swizzle_row<BK_BYTES>(32u + r32, ld_col16), gW_up_base   + row_off);
    }
    const size_t st_sf_off = (static_cast<size_t>(st) * HALVES) << 9;
    #pragma unroll
    for (uint32_t hp = 0; hp < HALVES / 4; ++hp) {
      const uint32_t half = hp * 4u + sfa_half_base;
      const size_t h_off = st_sf_off + (static_cast<size_t>(hp * 4u) << 9);
      const uint32_t dst_g = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.main.sSFA[buf][half][sfa_r32]));
      const uint32_t dst_u = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.main.sSFA[buf][half][32u + sfa_r32]));
      cp_async_4B_plain(dst_g, w_sf + sfa_gate_base + h_off);
      cp_async_4B_plain(dst_u, w_sf + sfa_up_base   + h_off);
    }
  };

  auto issue_acts_and_commit = [&](uint32_t st, uint32_t buf) {
    const size_t k_byte_off = static_cast<size_t>(st) * BK_BYTES;
    const uint32_t sB_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem.main.sB[buf]));
    #pragma unroll
    for (uint32_t r_pass = 0; r_pass < M_TILE; r_pass += ROWS_PER_PASS) {
      const uint32_t tok = r_pass + ld_row_in_pass;
      if (tok < M_TILE) {
        const uint32_t bytes = (tok < M) ? 16u : 0u;
        const uint8_t* src = act_fp4 + static_cast<size_t>(bytes ? tok : 0u) * K_HALF + k_byte_off + (ld_col16 << 4);
        cp_async_16B_pred_zero(sB_base + swizzle_row<BK_BYTES>(tok, ld_col16), src, bytes);
      }
    }
    constexpr uint32_t TOTAL_SFB = HALVES * M_TILE;
    #pragma unroll
    for (uint32_t idx = tid; idx < TOTAL_SFB; idx += 128u) {
      const uint32_t half = idx / M_TILE;
      const uint32_t tok  = idx % M_TILE;
      const uint32_t k64_global = st * HALVES + half;
      const uint32_t bytes = (tok < M) ? 4u : 0u;
      const size_t src_off = (static_cast<size_t>(k64_global) << 9)
                           + ((tok & 31u) << 4)
                           + ((tok >> 5) << 2);
      const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.main.sSFB[buf][half][tok]));
      cp_async_4B_pred_zero(dst, act_sf + (bytes ? src_off : 0u), bytes);
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  issue_weights(0, 0);
  PDLWaitPrimary<PDL>();
  issue_acts_and_commit(0, 0);

  const uint32_t a_row     = (warp << 4) + (lane & 15u);
  const uint32_t sfa_row   = (warp << 4) + g + ((lane & 1u) << 3);
  const uint32_t a_col_hi  = lane >> 4;
  const uint32_t b_tok_in8 = lane & 7u;
  const uint32_t b_col_hi  = (lane >> 3) & 1u;

  float d[NT][4];
  #pragma unroll
  for (uint32_t nt = 0; nt < NT; ++nt) {
    #pragma unroll
    for (uint32_t j = 0; j < 4; ++j) d[nt][j] = 0.0f;
  }

  #pragma unroll 1
  for (uint32_t st = 0; st < NUM_STAGES; ++st) {
    const uint32_t buf = st & 1u;
    if (st + 1u < NUM_STAGES) {
      issue_weights(st + 1u, buf ^ 1u);
      issue_acts_and_commit(st + 1u, buf ^ 1u);
      asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __syncthreads();

    const uint32_t sW_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem.main.sW[buf]));
    const uint32_t sB_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem.main.sB[buf]));

    #pragma unroll
    for (uint32_t half = 0; half < HALVES; ++half) {
      uint32_t a0, a1, a2, a3;
      ldmatrix_x4(a0, a1, a2, a3, sW_base + swizzle_row<BK_BYTES>(a_row, (half << 1) + a_col_hi));
      const uint32_t sfa = smem.main.sSFA[buf][half][sfa_row];
      const uint32_t b_col16 = (half << 1) + b_col_hi;

      #pragma unroll
      for (uint32_t nt = 0; nt < NT; ++nt) {
        const uint32_t tok_ld = (nt << 3) + b_tok_in8;
        uint32_t b0, b1;
        ldmatrix_x2(b0, b1, sB_base + swizzle_row<BK_BYTES>(tok_ld, b_col16));
        const uint32_t sfb = smem.main.sSFB[buf][half][(nt << 3) + g];
        mma_nvfp4_m16n8k64(d[nt][0], d[nt][1], d[nt][2], d[nt][3],
                           a0, a1, a2, a3, b0, b1, sfa, sfb);
      }
    }
    __syncthreads();
  }

  PDLTriggerSecondary<PDL>();

  if (warp >= 2u) {
    const uint32_t w_slot = warp - 2u;
    #pragma unroll
    for (uint32_t nt = 0; nt < NT; ++nt) {
      #pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        smem.epilogue.up_exch[w_slot][nt][j][lane] = d[nt][j];
      }
    }
  }
  __syncthreads();

  if (warp < 2u) {
    const float alpha = __ldg(alpha_ptr);
    const float down_scale_inv = __ldg(down_in_scale_inv_ptr);
    const uint32_t out_n0 = n0 + (warp << 4);

    #pragma unroll
    for (uint32_t nt = 0; nt < NT; ++nt) {
      const float u0 = smem.epilogue.up_exch[warp][nt][0][lane];
      const float u1 = smem.epilogue.up_exch[warp][nt][1][lane];
      const float u2 = smem.epilogue.up_exch[warp][nt][2][lane];
      const float u3 = smem.epilogue.up_exch[warp][nt][3][lane];

      const uint32_t tok0 = (nt << 3) + (t << 1);
      const uint32_t tok1 = tok0 + 1u;
      {
        float v0 = (tok0 < M) ? fast_silu_mul(d[nt][0] * alpha, u0 * alpha) : 0.0f;
        float v8 = (tok0 < M) ? fast_silu_mul(d[nt][2] * alpha, u2 * alpha) : 0.0f;
        warp_quantize16_store(v0, v8, down_scale_inv, tok0, M, out_n0, N_OUT, g, out_fp4, out_sf);
      }
      {
        float v0 = (tok1 < M) ? fast_silu_mul(d[nt][1] * alpha, u1 * alpha) : 0.0f;
        float v8 = (tok1 < M) ? fast_silu_mul(d[nt][3] * alpha, u3 * alpha) : 0.0f;
        warp_quantize16_store(v0, v8, down_scale_inv, tok1, M, out_n0, N_OUT, g, out_fp4, out_sf);
      }
    }
  }
}

// ============================================================================
// Kernel 1b: 65..128-Token 3-Slot Activation Ring Fused GateUp + SwiGLU + FP4Quant
// ============================================================================
template <uint32_t NT1, bool PDL>
__global__ __launch_bounds__(128, 2) void sm120_fused_gate_up_swiglu_fp4_m128_kernel(
    const uint8_t* __restrict__ act_fp4,
    const uint8_t* __restrict__ act_sf,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sf,
    const float* __restrict__ alpha_ptr,
    const float* __restrict__ down_in_scale_inv_ptr,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sf,
    uint32_t M,
    uint32_t N_OUT,
    uint32_t K) {
  static_assert(NT1 == 4u || NT1 == 8u, "NT1 must be 4 (M<=96) or 8 (M<=128)");
  constexpr uint32_t BK = 256u;
  constexpr uint32_t BK_BYTES = 128u;
  constexpr uint32_t HALVES = 4u;
  constexpr uint32_t NT0 = 8u;
  constexpr uint32_t M_HALF1 = NT1 * 8u;
  constexpr uint32_t NT_TOT = NT0 + NT1;

  const uint32_t K_HALF = K >> 1;
  const uint32_t K_SF = K >> 4;
  const uint32_t NUM_STAGES = K / BK;
  const size_t UP_W_OFF = static_cast<size_t>(N_OUT) * K_HALF;
  const size_t UP_SF_OFF = static_cast<size_t>(N_OUT) * K_SF;

  union SmemUnion {
    struct {
      alignas(16) uint8_t  sW[2][64 * BK_BYTES];
      alignas(16) uint8_t  sB[3][64 * BK_BYTES];
      alignas(16) uint32_t sSFA[2][HALVES][64];
      alignas(16) uint32_t sSFB[3][HALVES][64];
    } main;
    struct {
      alignas(16) float up_exch[2][NT_TOT][4][32];
    } epilogue;
  };
  __shared__ SmemUnion smem;

  const uint32_t tid  = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t g    = lane >> 2;
  const uint32_t t    = lane & 3u;

  const uint32_t n0 = blockIdx.x * 32u;

  constexpr uint32_t CHUNKS_PER_ROW = BK_BYTES >> 4;
  constexpr uint32_t ROWS_PER_PASS  = 128u / CHUNKS_PER_ROW;
  const uint32_t ld_row_in_pass = tid >> 3;
  const uint32_t ld_col16       = tid & 7u;

  const uint8_t* gW_gate_base = w_fp4 + static_cast<size_t>(n0 + ld_row_in_pass) * K_HALF + (ld_col16 << 4);
  const uint8_t* gW_up_base   = gW_gate_base + UP_W_OFF;

  const uint32_t sfa_r32       = tid & 31u;
  const uint32_t sfa_half_base = tid >> 5;
  const size_t sfa_gate_base   = sf_offset_128x4(n0 + sfa_r32, sfa_half_base << 2, K_SF);
  const size_t sfa_up_base     = sfa_gate_base + UP_SF_OFF;

  auto issue_weights = [&](uint32_t st, uint32_t w_buf) {
    const size_t k_byte_off = static_cast<size_t>(st) * BK_BYTES;
    const uint32_t sW_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem.main.sW[w_buf]));
    #pragma unroll
    for (uint32_t pass = 0; pass < 32u / ROWS_PER_PASS; ++pass) {
      const uint32_t r32 = pass * ROWS_PER_PASS + ld_row_in_pass;
      const size_t row_off = static_cast<size_t>(pass * ROWS_PER_PASS) * K_HALF + k_byte_off;
      cp_async_16B_plain(sW_base + swizzle_row<BK_BYTES>(r32,       ld_col16), gW_gate_base + row_off);
      cp_async_16B_plain(sW_base + swizzle_row<BK_BYTES>(32u + r32, ld_col16), gW_up_base   + row_off);
    }
    const size_t st_sf_off = (static_cast<size_t>(st) * HALVES) << 9;
    const uint32_t dst_g = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.main.sSFA[w_buf][sfa_half_base][sfa_r32]));
    const uint32_t dst_u = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.main.sSFA[w_buf][sfa_half_base][32u + sfa_r32]));
    cp_async_4B_plain(dst_g, w_sf + sfa_gate_base + st_sf_off);
    cp_async_4B_plain(dst_u, w_sf + sfa_up_base   + st_sf_off);
  };

  auto issue_acts_m0_and_commit = [&](uint32_t st, uint32_t b_slot) {
    const size_t k_byte_off = static_cast<size_t>(st) * BK_BYTES;
    const uint32_t sB_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem.main.sB[b_slot]));
    #pragma unroll
    for (uint32_t r_pass = 0; r_pass < 64u; r_pass += ROWS_PER_PASS) {
      const uint32_t tok = r_pass + ld_row_in_pass;
      const uint8_t* src = act_fp4 + static_cast<size_t>(tok) * K_HALF + k_byte_off + (ld_col16 << 4);
      cp_async_16B_plain(sB_base + swizzle_row<BK_BYTES>(tok, ld_col16), src);
    }
    #pragma unroll
    for (uint32_t idx = tid; idx < HALVES * 64u; idx += 128u) {
      const uint32_t half = idx >> 6;
      const uint32_t tok  = idx & 63u;
      const uint32_t k64_global = st * HALVES + half;
      const size_t src_off = (static_cast<size_t>(k64_global) << 9)
                           + ((tok & 31u) << 4)
                           + ((tok >> 5) << 2);
      const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.main.sSFB[b_slot][half][tok]));
      cp_async_4B_plain(dst, act_sf + src_off);
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  auto issue_acts_m1_and_commit = [&](uint32_t st, uint32_t b_slot) {
    const size_t k_byte_off = static_cast<size_t>(st) * BK_BYTES;
    const uint32_t sB_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem.main.sB[b_slot]));
    #pragma unroll
    for (uint32_t r_pass = 0; r_pass < M_HALF1; r_pass += ROWS_PER_PASS) {
      const uint32_t local_tok = r_pass + ld_row_in_pass;
      const uint32_t global_tok = 64u + local_tok;
      const uint32_t bytes = (global_tok < M) ? 16u : 0u;
      const uint8_t* src = act_fp4 + static_cast<size_t>(bytes ? global_tok : 0u) * K_HALF + k_byte_off + (ld_col16 << 4);
      cp_async_16B_pred_zero(sB_base + swizzle_row<BK_BYTES>(local_tok, ld_col16), src, bytes);
    }
    constexpr uint32_t TOTAL_SFB1 = HALVES * M_HALF1;
    #pragma unroll
    for (uint32_t idx = tid; idx < TOTAL_SFB1; idx += 128u) {
      const uint32_t half = idx / M_HALF1;
      const uint32_t local_tok = idx % M_HALF1;
      const uint32_t global_tok = 64u + local_tok;
      const uint32_t k64_global = st * HALVES + half;
      const uint32_t bytes = (global_tok < M) ? 4u : 0u;
      const size_t src_off = (static_cast<size_t>(k64_global) << 9)
                           + ((global_tok & 31u) << 4)
                           + ((global_tok >> 5) << 2);
      const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.main.sSFB[b_slot][half][local_tok]));
      cp_async_4B_pred_zero(dst, act_sf + (bytes ? src_off : 0u), bytes);
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  issue_weights(0u, 0u);
  PDLWaitPrimary<PDL>();
  issue_acts_m0_and_commit(0u, 0u);
  issue_acts_m1_and_commit(0u, 1u);

  const uint32_t a_row     = (warp << 4) + (lane & 15u);
  const uint32_t sfa_row   = (warp << 4) + g + ((lane & 1u) << 3);
  const uint32_t a_col_hi  = lane >> 4;
  const uint32_t b_tok_in8 = lane & 7u;
  const uint32_t b_col_hi  = (lane >> 3) & 1u;

  float d0[NT0][4];
  float d1[NT1][4];
  #pragma unroll
  for (uint32_t nt = 0; nt < NT0; ++nt) {
    #pragma unroll
    for (uint32_t j = 0; j < 4; ++j) d0[nt][j] = 0.0f;
  }
  #pragma unroll
  for (uint32_t nt = 0; nt < NT1; ++nt) {
    #pragma unroll
    for (uint32_t j = 0; j < 4; ++j) d1[nt][j] = 0.0f;
  }

  uint32_t b0 = 0u, b1 = 1u, b2 = 2u;

  #pragma unroll 1
  for (uint32_t st = 0; st < NUM_STAGES; ++st) {
    const uint32_t w_buf = st & 1u;
    const bool has_next = (st + 1u < NUM_STAGES);

    if (has_next) {
      issue_weights(st + 1u, w_buf ^ 1u);
      issue_acts_m0_and_commit(st + 1u, b2);
      asm volatile("cp.async.wait_group 2;\n" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    }
    __syncthreads();

    const uint32_t sW_base  = static_cast<uint32_t>(__cvta_generic_to_shared(smem.main.sW[w_buf]));
    const uint32_t sB0_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem.main.sB[b0]));

    #pragma unroll
    for (uint32_t half = 0; half < HALVES; ++half) {
      uint32_t a0, a1, a2, a3;
      ldmatrix_x4(a0, a1, a2, a3, sW_base + swizzle_row<BK_BYTES>(a_row, (half << 1) + a_col_hi));
      const uint32_t sfa = smem.main.sSFA[w_buf][half][sfa_row];
      const uint32_t b_col16 = (half << 1) + b_col_hi;

      #pragma unroll
      for (uint32_t nt = 0; nt < NT0; ++nt) {
        const uint32_t tok_ld = (nt << 3) + b_tok_in8;
        uint32_t br0, br1;
        ldmatrix_x2(br0, br1, sB0_base + swizzle_row<BK_BYTES>(tok_ld, b_col16));
        const uint32_t sfb = smem.main.sSFB[b0][half][(nt << 3) + g];
        mma_nvfp4_m16n8k64(d0[nt][0], d0[nt][1], d0[nt][2], d0[nt][3],
                           a0, a1, a2, a3, br0, br1, sfa, sfb);
      }
    }
    __syncthreads();

    if (has_next) {
      issue_acts_m1_and_commit(st + 1u, b0);
      asm volatile("cp.async.wait_group 2;\n" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __syncthreads();

    const uint32_t sB1_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem.main.sB[b1]));

    #pragma unroll
    for (uint32_t half = 0; half < HALVES; ++half) {
      uint32_t a0, a1, a2, a3;
      ldmatrix_x4(a0, a1, a2, a3, sW_base + swizzle_row<BK_BYTES>(a_row, (half << 1) + a_col_hi));
      const uint32_t sfa = smem.main.sSFA[w_buf][half][sfa_row];
      const uint32_t b_col16 = (half << 1) + b_col_hi;

      #pragma unroll
      for (uint32_t nt = 0; nt < NT1; ++nt) {
        const uint32_t tok_ld = (nt << 3) + b_tok_in8;
        uint32_t br0, br1;
        ldmatrix_x2(br0, br1, sB1_base + swizzle_row<BK_BYTES>(tok_ld, b_col16));
        const uint32_t sfb = smem.main.sSFB[b1][half][(nt << 3) + g];
        mma_nvfp4_m16n8k64(d1[nt][0], d1[nt][1], d1[nt][2], d1[nt][3],
                           a0, a1, a2, a3, br0, br1, sfa, sfb);
      }
    }
    __syncthreads();

    const uint32_t tmp = b2;
    b2 = b1;
    b1 = b0;
    b0 = tmp;
  }

  PDLTriggerSecondary<PDL>();

  if (warp >= 2u) {
    const uint32_t w_slot = warp - 2u;
    #pragma unroll
    for (uint32_t nt = 0; nt < NT0; ++nt) {
      #pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        smem.epilogue.up_exch[w_slot][nt][j][lane] = d0[nt][j];
      }
    }
    #pragma unroll
    for (uint32_t nt = 0; nt < NT1; ++nt) {
      #pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
        smem.epilogue.up_exch[w_slot][NT0 + nt][j][lane] = d1[nt][j];
      }
    }
  }
  __syncthreads();

  if (warp < 2u) {
    const float alpha = __ldg(alpha_ptr);
    const float down_scale_inv = __ldg(down_in_scale_inv_ptr);
    const uint32_t out_n0 = n0 + (warp << 4);

    #pragma unroll
    for (uint32_t nt = 0; nt < NT0; ++nt) {
      const float u0 = smem.epilogue.up_exch[warp][nt][0][lane];
      const float u1 = smem.epilogue.up_exch[warp][nt][1][lane];
      const float u2 = smem.epilogue.up_exch[warp][nt][2][lane];
      const float u3 = smem.epilogue.up_exch[warp][nt][3][lane];

      const uint32_t tok0 = (nt << 3) + (t << 1);
      const uint32_t tok1 = tok0 + 1u;
      {
        float v0 = (tok0 < M) ? fast_silu_mul(d0[nt][0] * alpha, u0 * alpha) : 0.0f;
        float v8 = (tok0 < M) ? fast_silu_mul(d0[nt][2] * alpha, u2 * alpha) : 0.0f;
        warp_quantize16_store(v0, v8, down_scale_inv, tok0, M, out_n0, N_OUT, g, out_fp4, out_sf);
      }
      {
        float v0 = (tok1 < M) ? fast_silu_mul(d0[nt][1] * alpha, u1 * alpha) : 0.0f;
        float v8 = (tok1 < M) ? fast_silu_mul(d0[nt][3] * alpha, u3 * alpha) : 0.0f;
        warp_quantize16_store(v0, v8, down_scale_inv, tok1, M, out_n0, N_OUT, g, out_fp4, out_sf);
      }
    }
    #pragma unroll
    for (uint32_t nt = 0; nt < NT1; ++nt) {
      const float u0 = smem.epilogue.up_exch[warp][NT0 + nt][0][lane];
      const float u1 = smem.epilogue.up_exch[warp][NT0 + nt][1][lane];
      const float u2 = smem.epilogue.up_exch[warp][NT0 + nt][2][lane];
      const float u3 = smem.epilogue.up_exch[warp][NT0 + nt][3][lane];

      const uint32_t tok0 = 64u + (nt << 3) + (t << 1);
      const uint32_t tok1 = tok0 + 1u;
      {
        float v0 = (tok0 < M) ? fast_silu_mul(d1[nt][0] * alpha, u0 * alpha) : 0.0f;
        float v8 = (tok0 < M) ? fast_silu_mul(d1[nt][2] * alpha, u2 * alpha) : 0.0f;
        warp_quantize16_store(v0, v8, down_scale_inv, tok0, M, out_n0, N_OUT, g, out_fp4, out_sf);
      }
      {
        float v0 = (tok1 < M) ? fast_silu_mul(d1[nt][1] * alpha, u1 * alpha) : 0.0f;
        float v8 = (tok1 < M) ? fast_silu_mul(d1[nt][3] * alpha, u3 * alpha) : 0.0f;
        warp_quantize16_store(v0, v8, down_scale_inv, tok1, M, out_n0, N_OUT, g, out_fp4, out_sf);
      }
    }
  }
}

// ============================================================================
// Kernel 2 (v4): Generic 64-Row Zero-Warp-Split-K Swap-AB NVFP4 GEMM
// Supports any N % 64 == 0, K % BK == 0, SPLIT_K in {1, 2, 3, 4}.
// When SPLIT_K == 1 and out_bf16 != nullptr, writes scaled BF16 directly (0 partials).
// ============================================================================
template <uint32_t NT, uint32_t BK, uint32_t SPLIT_K, bool PDL>
__global__ __launch_bounds__(128, 2) void sm120_swapab_splitk_gemm_v3_kernel(
    const uint8_t* __restrict__ act_fp4,
    const uint8_t* __restrict__ act_sf,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sf,
    const float* __restrict__ alpha_ptr,
    float* __restrict__ partials,
    bf16_t* __restrict__ out_bf16,
    uint32_t M,
    uint32_t N,
    uint32_t K) {
  static_assert(BK == 256 || BK == 512, "BK must be 256 or 512");
  const uint32_t K_HALF = K >> 1;
  const uint32_t K_SF = K >> 4;
  constexpr uint32_t BK_BYTES = BK >> 1;
  constexpr uint32_t HALVES = BK >> 6;
  constexpr uint32_t M_TILE = NT * 8;
  const uint32_t TOTAL_STAGES = K / BK;

  const uint32_t sk = (SPLIT_K > 1) ? blockIdx.y : 0u;
  const uint32_t base_st  = TOTAL_STAGES / SPLIT_K;
  const uint32_t rem_st   = TOTAL_STAGES % SPLIT_K;
  const uint32_t st_begin = sk * base_st + (sk < rem_st ? sk : rem_st);
  const uint32_t st_count = base_st + (sk < rem_st ? 1u : 0u);

  struct DownSmem {
    alignas(16) uint8_t  sW[2][64 * BK_BYTES];
    alignas(16) uint8_t  sB[2][M_TILE * BK_BYTES];
    alignas(16) uint32_t sSFA[2][HALVES][64];
    alignas(16) uint32_t sSFB[2][HALVES][M_TILE];
    alignas(16) uint8_t  occ_pad[(BK == 256 && NT == 4) ? 6144 : 16];
  };
  __shared__ DownSmem dsmem;
  auto& sW   = dsmem.sW;
  auto& sB   = dsmem.sB;
  auto& sSFA = dsmem.sSFA;
  auto& sSFB = dsmem.sSFB;

  const uint32_t tid  = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t g    = lane >> 2;
  const uint32_t t    = lane & 3u;

  const uint32_t n0 = blockIdx.x * 64u;

  constexpr uint32_t CHUNKS_PER_ROW = BK_BYTES >> 4;
  constexpr uint32_t ROWS_PER_PASS  = 128 / CHUNKS_PER_ROW;
  const uint32_t ld_row_in_pass = tid / CHUNKS_PER_ROW;
  const uint32_t ld_col16       = tid & (CHUNKS_PER_ROW - 1u);
  const uint8_t* gW_base = w_fp4 + static_cast<size_t>(n0 + ld_row_in_pass) * K_HALF + (ld_col16 << 4);

  const uint32_t sfa_r64       = tid & 63u;
  const uint32_t sfa_half_base = tid >> 6;  // 0 or 1
  const size_t sfa_base_off    = sf_offset_128x4(n0 + sfa_r64, sfa_half_base << 2, K_SF);

  auto issue_weights = [&](uint32_t st, uint32_t buf) {
    const size_t k_byte_off = static_cast<size_t>(st) * BK_BYTES;
    const uint32_t sW_base = static_cast<uint32_t>(__cvta_generic_to_shared(sW[buf]));
    #pragma unroll
    for (uint32_t pass = 0; pass < 64 / ROWS_PER_PASS; ++pass) {
      const uint32_t r64 = pass * ROWS_PER_PASS + ld_row_in_pass;
      const size_t row_off = static_cast<size_t>(pass * ROWS_PER_PASS) * K_HALF + k_byte_off;
      cp_async_16B_plain(sW_base + swizzle_row<BK_BYTES>(r64, ld_col16), gW_base + row_off);
    }
    const size_t st_sf_off = (static_cast<size_t>(st) * HALVES) << 9;
    #pragma unroll
    for (uint32_t hp = 0; hp < HALVES / 2; ++hp) {
      const uint32_t half = hp * 2u + sfa_half_base;
      const size_t h_off = st_sf_off + (static_cast<size_t>(hp * 2u) << 9);
      const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sSFA[buf][half][sfa_r64]));
      cp_async_4B_plain(dst, w_sf + sfa_base_off + h_off);
    }
  };

  auto issue_acts_and_commit = [&](uint32_t st, uint32_t buf) {
    const size_t k_byte_off = static_cast<size_t>(st) * BK_BYTES;
    const uint32_t sB_base = static_cast<uint32_t>(__cvta_generic_to_shared(sB[buf]));
    #pragma unroll
    for (uint32_t r_pass = 0; r_pass < M_TILE; r_pass += ROWS_PER_PASS) {
      const uint32_t tok = r_pass + ld_row_in_pass;
      if (tok < M_TILE) {
        const uint32_t bytes = (tok < M) ? 16u : 0u;
        const uint8_t* src = act_fp4 + static_cast<size_t>(bytes ? tok : 0u) * K_HALF + k_byte_off + (ld_col16 << 4);
        cp_async_16B_pred_zero(sB_base + swizzle_row<BK_BYTES>(tok, ld_col16), src, bytes);
      }
    }
    constexpr uint32_t TOTAL_SFB = HALVES * M_TILE;
    #pragma unroll
    for (uint32_t idx = tid; idx < TOTAL_SFB; idx += 128u) {
      const uint32_t half = idx / M_TILE;
      const uint32_t tok  = idx % M_TILE;
      const uint32_t k64_global = st * HALVES + half;
      const uint32_t bytes = (tok < M) ? 4u : 0u;
      const size_t src_off = (static_cast<size_t>(k64_global) << 9)
                           + ((tok & 31u) << 4)
                           + ((tok >> 5) << 2);
      const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sSFB[buf][half][tok]));
      cp_async_4B_pred_zero(dst, act_sf + (bytes ? src_off : 0u), bytes);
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

  const uint32_t a_row     = (warp << 4) + (lane & 15u);
  const uint32_t sfa_row   = (warp << 4) + g + ((lane & 1u) << 3);
  const uint32_t a_col_hi  = lane >> 4;
  const uint32_t b_tok_in8 = lane & 7u;
  const uint32_t b_col_hi  = (lane >> 3) & 1u;

  float d[NT][4];
  #pragma unroll
  for (uint32_t nt = 0; nt < NT; ++nt) {
    #pragma unroll
    for (uint32_t j = 0; j < 4; ++j) d[nt][j] = 0.0f;
  }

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

    const uint32_t sW_base = static_cast<uint32_t>(__cvta_generic_to_shared(sW[buf]));
    const uint32_t sB_base = static_cast<uint32_t>(__cvta_generic_to_shared(sB[buf]));

    #pragma unroll
    for (uint32_t half = 0; half < HALVES; ++half) {
      uint32_t a0, a1, a2, a3;
      ldmatrix_x4(a0, a1, a2, a3, sW_base + swizzle_row<BK_BYTES>(a_row, (half << 1) + a_col_hi));
      const uint32_t sfa = sSFA[buf][half][sfa_row];
      const uint32_t b_col16 = (half << 1) + b_col_hi;

      #pragma unroll
      for (uint32_t nt = 0; nt < NT; ++nt) {
        const uint32_t tok_ld = (nt << 3) + b_tok_in8;
        uint32_t b0, b1;
        ldmatrix_x2(b0, b1, sB_base + swizzle_row<BK_BYTES>(tok_ld, b_col16));
        const uint32_t sfb = sSFB[buf][half][(nt << 3) + g];
        mma_nvfp4_m16n8k64(d[nt][0], d[nt][1], d[nt][2], d[nt][3],
                           a0, a1, a2, a3, b0, b1, sfa, sfb);
      }
    }
    __syncthreads();
  }

  PDLTriggerSecondary<PDL>();

  const uint32_t row0 = n0 + (warp << 4) + g;
  const uint32_t row8 = row0 + 8u;
  if constexpr (SPLIT_K == 1) {
    if (out_bf16 != nullptr) {
      const float alpha = __ldg(alpha_ptr);
      #pragma unroll
      for (uint32_t nt = 0; nt < NT; ++nt) {
        const uint32_t tok0 = (nt << 3) + (t << 1);
        const uint32_t tok1 = tok0 + 1u;
        if (tok0 < M) {
          out_bf16[static_cast<size_t>(tok0) * N + row0] = __float2bfloat16_rn(d[nt][0] * alpha);
          out_bf16[static_cast<size_t>(tok0) * N + row8] = __float2bfloat16_rn(d[nt][2] * alpha);
        }
        if (tok1 < M) {
          out_bf16[static_cast<size_t>(tok1) * N + row0] = __float2bfloat16_rn(d[nt][1] * alpha);
          out_bf16[static_cast<size_t>(tok1) * N + row8] = __float2bfloat16_rn(d[nt][3] * alpha);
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
      partials[sk_base + static_cast<size_t>(tok0) * N + row0] = d[nt][0];
      partials[sk_base + static_cast<size_t>(tok0) * N + row8] = d[nt][2];
    }
    if (tok1 < M) {
      partials[sk_base + static_cast<size_t>(tok1) * N + row0] = d[nt][1];
      partials[sk_base + static_cast<size_t>(tok1) * N + row8] = d[nt][3];
    }
  }
}

// ============================================================================
// Kernel 2b: 65..128-Token 3-Slot Activation Ring Swap-AB + Split-K NVFP4 GEMM
// ============================================================================
template <uint32_t NT1, uint32_t SPLIT_K, bool PDL>
__global__ __launch_bounds__(128, 2) void sm120_swapab_splitk_gemm_m128_kernel(
    const uint8_t* __restrict__ act_fp4,
    const uint8_t* __restrict__ act_sf,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sf,
    const float* __restrict__ alpha_ptr,
    float* __restrict__ partials,
    bf16_t* __restrict__ out_bf16,
    uint32_t M,
    uint32_t N,
    uint32_t K) {
  static_assert(NT1 == 4u || NT1 == 8u, "NT1 must be 4 (M<=96) or 8 (M<=128)");
  constexpr uint32_t BK = 256u;
  constexpr uint32_t BK_BYTES = 128u;
  constexpr uint32_t HALVES = 4u;
  constexpr uint32_t NT0 = 8u;
  constexpr uint32_t M_HALF1 = NT1 * 8u;

  const uint32_t K_HALF = K >> 1;
  const uint32_t K_SF = K >> 4;
  const uint32_t TOTAL_STAGES = K / BK;

  const uint32_t sk = (SPLIT_K > 1) ? blockIdx.y : 0u;
  const uint32_t base_st  = TOTAL_STAGES / SPLIT_K;
  const uint32_t rem_st   = TOTAL_STAGES % SPLIT_K;
  const uint32_t st_begin = sk * base_st + (sk < rem_st ? sk : rem_st);
  const uint32_t st_count = base_st + (sk < rem_st ? 1u : 0u);

  struct DownSmemM128 {
    alignas(16) uint8_t  sW[2][64 * BK_BYTES];
    alignas(16) uint8_t  sB[3][64 * BK_BYTES];
    alignas(16) uint32_t sSFA[2][HALVES][64];
    alignas(16) uint32_t sSFB[3][HALVES][64];
  };
  __shared__ DownSmemM128 dsmem;
  auto& sW   = dsmem.sW;
  auto& sB   = dsmem.sB;
  auto& sSFA = dsmem.sSFA;
  auto& sSFB = dsmem.sSFB;

  const uint32_t tid  = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t g    = lane >> 2;
  const uint32_t t    = lane & 3u;

  const uint32_t n0 = blockIdx.x * 64u;

  constexpr uint32_t CHUNKS_PER_ROW = BK_BYTES >> 4;
  constexpr uint32_t ROWS_PER_PASS  = 128u / CHUNKS_PER_ROW;
  const uint32_t ld_row_in_pass = tid >> 3;
  const uint32_t ld_col16       = tid & 7u;
  const uint8_t* gW_base = w_fp4 + static_cast<size_t>(n0 + ld_row_in_pass) * K_HALF + (ld_col16 << 4);

  const uint32_t sfa_r64       = tid & 63u;
  const uint32_t sfa_half_base = tid >> 6;
  const size_t sfa_base_off    = sf_offset_128x4(n0 + sfa_r64, sfa_half_base << 2, K_SF);

  auto issue_weights = [&](uint32_t st, uint32_t w_buf) {
    const size_t k_byte_off = static_cast<size_t>(st) * BK_BYTES;
    const uint32_t sW_base = static_cast<uint32_t>(__cvta_generic_to_shared(sW[w_buf]));
    #pragma unroll
    for (uint32_t pass = 0; pass < 64u / ROWS_PER_PASS; ++pass) {
      const uint32_t r64 = pass * ROWS_PER_PASS + ld_row_in_pass;
      const size_t row_off = static_cast<size_t>(pass * ROWS_PER_PASS) * K_HALF + k_byte_off;
      cp_async_16B_plain(sW_base + swizzle_row<BK_BYTES>(r64, ld_col16), gW_base + row_off);
    }
    const size_t st_sf_off = (static_cast<size_t>(st) * HALVES) << 9;
    #pragma unroll
    for (uint32_t hp = 0; hp < HALVES / 2u; ++hp) {
      const uint32_t half = hp * 2u + sfa_half_base;
      const size_t h_off = st_sf_off + (static_cast<size_t>(hp * 2u) << 9);
      const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sSFA[w_buf][half][sfa_r64]));
      cp_async_4B_plain(dst, w_sf + sfa_base_off + h_off);
    }
  };

  auto issue_acts_m0_and_commit = [&](uint32_t st, uint32_t b_slot) {
    const size_t k_byte_off = static_cast<size_t>(st) * BK_BYTES;
    const uint32_t sB_base = static_cast<uint32_t>(__cvta_generic_to_shared(sB[b_slot]));
    #pragma unroll
    for (uint32_t r_pass = 0; r_pass < 64u; r_pass += ROWS_PER_PASS) {
      const uint32_t tok = r_pass + ld_row_in_pass;
      const uint8_t* src = act_fp4 + static_cast<size_t>(tok) * K_HALF + k_byte_off + (ld_col16 << 4);
      cp_async_16B_plain(sB_base + swizzle_row<BK_BYTES>(tok, ld_col16), src);
    }
    #pragma unroll
    for (uint32_t idx = tid; idx < HALVES * 64u; idx += 128u) {
      const uint32_t half = idx >> 6;
      const uint32_t tok  = idx & 63u;
      const uint32_t k64_global = st * HALVES + half;
      const size_t src_off = (static_cast<size_t>(k64_global) << 9)
                           + ((tok & 31u) << 4)
                           + ((tok >> 5) << 2);
      const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sSFB[b_slot][half][tok]));
      cp_async_4B_plain(dst, act_sf + src_off);
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  auto issue_acts_m1_and_commit = [&](uint32_t st, uint32_t b_slot) {
    const size_t k_byte_off = static_cast<size_t>(st) * BK_BYTES;
    const uint32_t sB_base = static_cast<uint32_t>(__cvta_generic_to_shared(sB[b_slot]));
    #pragma unroll
    for (uint32_t r_pass = 0; r_pass < M_HALF1; r_pass += ROWS_PER_PASS) {
      const uint32_t local_tok = r_pass + ld_row_in_pass;
      const uint32_t global_tok = 64u + local_tok;
      const uint32_t bytes = (global_tok < M) ? 16u : 0u;
      const uint8_t* src = act_fp4 + static_cast<size_t>(bytes ? global_tok : 0u) * K_HALF + k_byte_off + (ld_col16 << 4);
      cp_async_16B_pred_zero(sB_base + swizzle_row<BK_BYTES>(local_tok, ld_col16), src, bytes);
    }
    constexpr uint32_t TOTAL_SFB1 = HALVES * M_HALF1;
    #pragma unroll
    for (uint32_t idx = tid; idx < TOTAL_SFB1; idx += 128u) {
      const uint32_t half = idx / M_HALF1;
      const uint32_t local_tok = idx % M_HALF1;
      const uint32_t global_tok = 64u + local_tok;
      const uint32_t k64_global = st * HALVES + half;
      const uint32_t bytes = (global_tok < M) ? 4u : 0u;
      const size_t src_off = (static_cast<size_t>(k64_global) << 9)
                           + ((global_tok & 31u) << 4)
                           + ((global_tok >> 5) << 2);
      const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sSFB[b_slot][half][local_tok]));
      cp_async_4B_pred_zero(dst, act_sf + (bytes ? src_off : 0u), bytes);
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  if (st_count > 0u) {
    issue_weights(st_begin, 0u);
  }
  PDLWaitPrimary<PDL>();
  if (st_count > 0u) {
    issue_acts_m0_and_commit(st_begin, 0u);
    issue_acts_m1_and_commit(st_begin, 1u);
  }

  const uint32_t a_row     = (warp << 4) + (lane & 15u);
  const uint32_t sfa_row   = (warp << 4) + g + ((lane & 1u) << 3);
  const uint32_t a_col_hi  = lane >> 4;
  const uint32_t b_tok_in8 = lane & 7u;
  const uint32_t b_col_hi  = (lane >> 3) & 1u;

  float d0[NT0][4];
  float d1[NT1][4];
  #pragma unroll
  for (uint32_t nt = 0; nt < NT0; ++nt) {
    #pragma unroll
    for (uint32_t j = 0; j < 4; ++j) d0[nt][j] = 0.0f;
  }
  #pragma unroll
  for (uint32_t nt = 0; nt < NT1; ++nt) {
    #pragma unroll
    for (uint32_t j = 0; j < 4; ++j) d1[nt][j] = 0.0f;
  }

  uint32_t b0 = 0u, b1 = 1u, b2 = 2u;

  #pragma unroll 1
  for (uint32_t it = 0; it < st_count; ++it) {
    const uint32_t st = st_begin + it;
    const uint32_t w_buf = it & 1u;
    const bool has_next = (it + 1u < st_count);

    if (has_next) {
      issue_weights(st + 1u, w_buf ^ 1u);
      issue_acts_m0_and_commit(st + 1u, b2);
      asm volatile("cp.async.wait_group 2;\n" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    }
    __syncthreads();

    const uint32_t sW_base  = static_cast<uint32_t>(__cvta_generic_to_shared(sW[w_buf]));
    const uint32_t sB0_base = static_cast<uint32_t>(__cvta_generic_to_shared(sB[b0]));

    #pragma unroll
    for (uint32_t half = 0; half < HALVES; ++half) {
      uint32_t a0, a1, a2, a3;
      ldmatrix_x4(a0, a1, a2, a3, sW_base + swizzle_row<BK_BYTES>(a_row, (half << 1) + a_col_hi));
      const uint32_t sfa = sSFA[w_buf][half][sfa_row];
      const uint32_t b_col16 = (half << 1) + b_col_hi;

      #pragma unroll
      for (uint32_t nt = 0; nt < NT0; ++nt) {
        const uint32_t tok_ld = (nt << 3) + b_tok_in8;
        uint32_t br0, br1;
        ldmatrix_x2(br0, br1, sB0_base + swizzle_row<BK_BYTES>(tok_ld, b_col16));
        const uint32_t sfb = sSFB[b0][half][(nt << 3) + g];
        mma_nvfp4_m16n8k64(d0[nt][0], d0[nt][1], d0[nt][2], d0[nt][3],
                           a0, a1, a2, a3, br0, br1, sfa, sfb);
      }
    }
    __syncthreads();

    if (has_next) {
      issue_acts_m1_and_commit(st + 1u, b0);
      asm volatile("cp.async.wait_group 2;\n" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __syncthreads();

    const uint32_t sB1_base = static_cast<uint32_t>(__cvta_generic_to_shared(sB[b1]));

    #pragma unroll
    for (uint32_t half = 0; half < HALVES; ++half) {
      uint32_t a0, a1, a2, a3;
      ldmatrix_x4(a0, a1, a2, a3, sW_base + swizzle_row<BK_BYTES>(a_row, (half << 1) + a_col_hi));
      const uint32_t sfa = sSFA[w_buf][half][sfa_row];
      const uint32_t b_col16 = (half << 1) + b_col_hi;

      #pragma unroll
      for (uint32_t nt = 0; nt < NT1; ++nt) {
        const uint32_t tok_ld = (nt << 3) + b_tok_in8;
        uint32_t br0, br1;
        ldmatrix_x2(br0, br1, sB1_base + swizzle_row<BK_BYTES>(tok_ld, b_col16));
        const uint32_t sfb = sSFB[b1][half][(nt << 3) + g];
        mma_nvfp4_m16n8k64(d1[nt][0], d1[nt][1], d1[nt][2], d1[nt][3],
                           a0, a1, a2, a3, br0, br1, sfa, sfb);
      }
    }
    __syncthreads();

    const uint32_t tmp = b2;
    b2 = b1;
    b1 = b0;
    b0 = tmp;
  }

  PDLTriggerSecondary<PDL>();

  const uint32_t row0 = n0 + (warp << 4) + g;
  const uint32_t row8 = row0 + 8u;
  if constexpr (SPLIT_K == 1) {
    if (out_bf16 != nullptr) {
      const float alpha = __ldg(alpha_ptr);
      #pragma unroll
      for (uint32_t nt = 0; nt < NT0; ++nt) {
        const uint32_t tok0 = (nt << 3) + (t << 1);
        const uint32_t tok1 = tok0 + 1u;
        out_bf16[static_cast<size_t>(tok0) * N + row0] = __float2bfloat16_rn(d0[nt][0] * alpha);
        out_bf16[static_cast<size_t>(tok0) * N + row8] = __float2bfloat16_rn(d0[nt][2] * alpha);
        out_bf16[static_cast<size_t>(tok1) * N + row0] = __float2bfloat16_rn(d0[nt][1] * alpha);
        out_bf16[static_cast<size_t>(tok1) * N + row8] = __float2bfloat16_rn(d0[nt][3] * alpha);
      }
      #pragma unroll
      for (uint32_t nt = 0; nt < NT1; ++nt) {
        const uint32_t tok0 = 64u + (nt << 3) + (t << 1);
        const uint32_t tok1 = tok0 + 1u;
        if (tok0 < M) {
          out_bf16[static_cast<size_t>(tok0) * N + row0] = __float2bfloat16_rn(d1[nt][0] * alpha);
          out_bf16[static_cast<size_t>(tok0) * N + row8] = __float2bfloat16_rn(d1[nt][2] * alpha);
        }
        if (tok1 < M) {
          out_bf16[static_cast<size_t>(tok1) * N + row0] = __float2bfloat16_rn(d1[nt][1] * alpha);
          out_bf16[static_cast<size_t>(tok1) * N + row8] = __float2bfloat16_rn(d1[nt][3] * alpha);
        }
      }
      return;
    }
  }

  const size_t sk_base = static_cast<size_t>(sk) * M * N;
  #pragma unroll
  for (uint32_t nt = 0; nt < NT0; ++nt) {
    const uint32_t tok0 = (nt << 3) + (t << 1);
    const uint32_t tok1 = tok0 + 1u;
    partials[sk_base + static_cast<size_t>(tok0) * N + row0] = d0[nt][0];
    partials[sk_base + static_cast<size_t>(tok0) * N + row8] = d0[nt][2];
    partials[sk_base + static_cast<size_t>(tok1) * N + row0] = d0[nt][1];
    partials[sk_base + static_cast<size_t>(tok1) * N + row8] = d0[nt][3];
  }
  #pragma unroll
  for (uint32_t nt = 0; nt < NT1; ++nt) {
    const uint32_t tok0 = 64u + (nt << 3) + (t << 1);
    const uint32_t tok1 = tok0 + 1u;
    if (tok0 < M) {
      partials[sk_base + static_cast<size_t>(tok0) * N + row0] = d1[nt][0];
      partials[sk_base + static_cast<size_t>(tok0) * N + row8] = d1[nt][2];
    }
    if (tok1 < M) {
      partials[sk_base + static_cast<size_t>(tok1) * N + row0] = d1[nt][1];
      partials[sk_base + static_cast<size_t>(tok1) * N + row8] = d1[nt][3];
    }
  }
}

// ============================================================================
// Kernel 3a, 3b, 3c: Split-K Reduce (plain BF16, Pre-Norm Residual, Post-Norm Residual)
// ============================================================================
template <uint32_t SPLIT_K, bool PDL>
__global__ void sm120_splitk_reduce_bf16_kernel(
    const float* __restrict__ partials,
    const float* __restrict__ alpha_ptr,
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
  const float alpha = __ldg(alpha_ptr);
  __nv_bfloat162 o0 = __floats2bfloat162_rn(sum.x * alpha, sum.y * alpha);
  __nv_bfloat162 o1 = __floats2bfloat162_rn(sum.z * alpha, sum.w * alpha);
  PDLTriggerSecondary<PDL>();
  reinterpret_cast<uint2*>(out)[idx] =
      make_uint2(*reinterpret_cast<uint32_t*>(&o0), *reinterpret_cast<uint32_t*>(&o1));
}

template <uint32_t SPLIT_K, bool PDL>
__global__ void sm120_splitk_reduce_res_bf16_kernel(
    const float* __restrict__ partials,
    const float* __restrict__ alpha_ptr,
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
  const float alpha = __ldg(alpha_ptr);
  const uint2 r_u2 = reinterpret_cast<const uint2*>(residual)[idx];
  const __nv_bfloat162* br = reinterpret_cast<const __nv_bfloat162*>(&r_u2);
  float2 fr0 = __bfloat1622float2(br[0]);
  float2 fr1 = __bfloat1622float2(br[1]);
  __nv_bfloat162 d0 = __floats2bfloat162_rn(sum.x * alpha, sum.y * alpha);
  __nv_bfloat162 d1 = __floats2bfloat162_rn(sum.z * alpha, sum.w * alpha);
  float2 fd0 = __bfloat1622float2(d0);
  float2 fd1 = __bfloat1622float2(d1);
  __nv_bfloat162 o0 = __floats2bfloat162_rn(fr0.x + fd0.x, fr0.y + fd0.y);
  __nv_bfloat162 o1 = __floats2bfloat162_rn(fr1.x + fd1.x, fr1.y + fd1.y);
  PDLTriggerSecondary<PDL>();
  reinterpret_cast<uint2*>(out)[idx] =
      make_uint2(*reinterpret_cast<uint32_t*>(&o0), *reinterpret_cast<uint32_t*>(&o1));
}

template <uint32_t SPLIT_K, bool PDL>
__global__ __launch_bounds__(512) void sm120_splitk_reduce_postnorm_res_kernel(
    const float* __restrict__ partials,
    const float* __restrict__ alpha_ptr,
    const bf16_t* __restrict__ norm_w,
    const bf16_t* __restrict__ residual,
    float eps,
    float inv_h,
    uint32_t H,
    bf16_t* __restrict__ out,
    uint32_t M) {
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
    const float alpha = __ldg(alpha_ptr);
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
      __nv_bfloat162 b0 = __floats2bfloat162_rn(s[k].x * alpha, s[k].y * alpha);
      __nv_bfloat162 b1 = __floats2bfloat162_rn(s[k].z * alpha, s[k].w * alpha);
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
// TVM-FFI Host Dispatch Wrappers (100% Runtime Shape-Generic!)
// ============================================================================
static inline void check_byte_tensor(tvm::ffi::TensorView t, const char* name) {
  CHECK_HOST(t.is_contiguous()) << name << " must be contiguous";
  CHECK_HOST(t.device().device_type == kDLCUDA) << name << " must be on CUDA";
  CHECK_HOST(t.dtype().bits == 8) << name << " must be 8-bit (uint8/fp8)";
}

static inline void check_scalar_f32(tvm::ffi::TensorView t, const char* name) {
  CHECK_HOST(t.numel() == 1) << name << " must have 1 element";
  CHECK_HOST(t.device().device_type == kDLCUDA) << name << " must be on CUDA";
  CHECK_HOST(t.dtype().bits == 32 && t.dtype().code == kDLFloat) << name << " must be float32";
}

static inline uint32_t get_sm_count(int device_id) {
  static uint32_t cached[16] = {0};
  if (device_id >= 0 && device_id < 16 && cached[device_id] != 0u) return cached[device_id];
  int sms = 188;
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device_id);
  uint32_t res = (sms > 0) ? static_cast<uint32_t>(sms) : 188u;
  if (device_id >= 0 && device_id < 16) cached[device_id] = res;
  return res;
}

static inline uint32_t select_split_k(
    uint32_t grid_x, uint32_t total_stages, int64_t partials_numel, uint32_t M, uint32_t N, int device_id) {
  auto fits = [&](uint32_t sk) {
    return partials_numel >= static_cast<int64_t>(sk) * M * N;
  };
  const uint32_t target_slots = 2u * get_sm_count(device_id);
  if (grid_x * 4u <= target_slots && total_stages >= 8u && fits(4u)) return 4u;
  if (grid_x * 3u <= target_slots && total_stages >= 6u && fits(3u)) return 3u;
  if (grid_x * 2u <= target_slots && total_stages >= 4u && fits(2u)) return 2u;
  return 1u;
}

struct MuseSm120Nvfp4Ops {
  static void init_carveouts() {
    ensure_max_shared_carveout<sm120_fused_gate_up_swiglu_fp4_v3_kernel<1, 512, true>>();
    ensure_max_shared_carveout<sm120_fused_gate_up_swiglu_fp4_v3_kernel<2, 512, true>>();
    ensure_max_shared_carveout<sm120_fused_gate_up_swiglu_fp4_v3_kernel<1, 256, true>>();
    ensure_max_shared_carveout<sm120_fused_gate_up_swiglu_fp4_v3_kernel<2, 256, true>>();
    ensure_max_shared_carveout<sm120_fused_gate_up_swiglu_fp4_v3_kernel<4, 256, true>>();
    ensure_max_shared_carveout<sm120_fused_gate_up_swiglu_fp4_v3_kernel<8, 256, true>>();

    ensure_max_shared_carveout<sm120_swapab_splitk_gemm_v3_kernel<1, 512, 1, true>>();
    ensure_max_shared_carveout<sm120_swapab_splitk_gemm_v3_kernel<2, 512, 1, true>>();
    ensure_max_shared_carveout<sm120_swapab_splitk_gemm_v3_kernel<1, 512, 2, true>>();
    ensure_max_shared_carveout<sm120_swapab_splitk_gemm_v3_kernel<2, 512, 2, true>>();
    ensure_max_shared_carveout<sm120_swapab_splitk_gemm_v3_kernel<1, 512, 3, true>>();
    ensure_max_shared_carveout<sm120_swapab_splitk_gemm_v3_kernel<2, 512, 3, true>>();
    ensure_max_shared_carveout<sm120_swapab_splitk_gemm_v3_kernel<1, 512, 4, true>>();
    ensure_max_shared_carveout<sm120_swapab_splitk_gemm_v3_kernel<2, 512, 4, true>>();

    ensure_max_shared_carveout<sm120_swapab_splitk_gemm_v3_kernel<1, 256, 1, true>>();
    ensure_max_shared_carveout<sm120_swapab_splitk_gemm_v3_kernel<2, 256, 1, true>>();
    ensure_max_shared_carveout<sm120_swapab_splitk_gemm_v3_kernel<4, 256, 1, true>>();
    ensure_max_shared_carveout<sm120_swapab_splitk_gemm_v3_kernel<8, 256, 1, true>>();
    ensure_max_shared_carveout<sm120_swapab_splitk_gemm_v3_kernel<1, 256, 2, true>>();
    ensure_max_shared_carveout<sm120_swapab_splitk_gemm_v3_kernel<2, 256, 2, true>>();
    ensure_max_shared_carveout<sm120_swapab_splitk_gemm_v3_kernel<4, 256, 2, true>>();
    ensure_max_shared_carveout<sm120_swapab_splitk_gemm_v3_kernel<8, 256, 2, true>>();
    ensure_max_shared_carveout<sm120_swapab_splitk_gemm_v3_kernel<1, 256, 3, true>>();
    ensure_max_shared_carveout<sm120_swapab_splitk_gemm_v3_kernel<2, 256, 3, true>>();
    ensure_max_shared_carveout<sm120_swapab_splitk_gemm_v3_kernel<4, 256, 3, true>>();
    ensure_max_shared_carveout<sm120_swapab_splitk_gemm_v3_kernel<8, 256, 3, true>>();
    ensure_max_shared_carveout<sm120_swapab_splitk_gemm_v3_kernel<1, 256, 4, true>>();
    ensure_max_shared_carveout<sm120_swapab_splitk_gemm_v3_kernel<2, 256, 4, true>>();
    ensure_max_shared_carveout<sm120_swapab_splitk_gemm_v3_kernel<4, 256, 4, true>>();
    ensure_max_shared_carveout<sm120_swapab_splitk_gemm_v3_kernel<8, 256, 4, true>>();

    ensure_max_shared_carveout<sm120_fused_gate_up_swiglu_fp4_m128_kernel<4, true>>();
    ensure_max_shared_carveout<sm120_fused_gate_up_swiglu_fp4_m128_kernel<8, true>>();
    ensure_max_shared_carveout<sm120_swapab_splitk_gemm_m128_kernel<4, 1, true>>();
    ensure_max_shared_carveout<sm120_swapab_splitk_gemm_m128_kernel<8, 1, true>>();
    ensure_max_shared_carveout<sm120_swapab_splitk_gemm_m128_kernel<4, 2, true>>();
    ensure_max_shared_carveout<sm120_swapab_splitk_gemm_m128_kernel<8, 2, true>>();
    ensure_max_shared_carveout<sm120_swapab_splitk_gemm_m128_kernel<4, 3, true>>();
    ensure_max_shared_carveout<sm120_swapab_splitk_gemm_m128_kernel<8, 3, true>>();
    ensure_max_shared_carveout<sm120_swapab_splitk_gemm_m128_kernel<4, 4, true>>();
    ensure_max_shared_carveout<sm120_swapab_splitk_gemm_m128_kernel<8, 4, true>>();
  }

  static void fused_rmsnorm_fp4_quant(
      tvm::ffi::TensorView x,
      tvm::ffi::TensorView norm_w,
      tvm::ffi::TensorView scale_inv,
      double eps,
      tvm::ffi::TensorView out_fp4,
      tvm::ffi::TensorView out_sf) {
    using namespace host;
    auto dev = SymbolicDevice{};
    dev.set_options<kDLCUDA>();
    auto rows = SymbolicSize{"M"};
    auto cols = SymbolicSize{"H"};
    TensorMatcher({rows, cols}).with_dtype<bf16_t>().with_device(dev).verify(x);
    TensorMatcher({cols}).with_dtype<bf16_t>().with_device(dev).verify(norm_w);
    check_scalar_f32(scale_inv, "scale_inv");
    check_byte_tensor(out_fp4, "out_fp4");
    check_byte_tensor(out_sf, "out_sf");
    const uint32_t M = static_cast<uint32_t>(rows.unwrap());
    const uint32_t H = static_cast<uint32_t>(cols.unwrap());
    CHECK_HOST(M >= 1 && M <= 128) << "M must be in [1, 128], got " << M;
    CHECK_HOST(H % 64 == 0 && H <= 8192) << "H must be multiple of 64 and <= 8192, got " << H;
    CHECK_HOST(out_fp4.size(0) == M && out_fp4.size(1) == H / 2) << "out_fp4 shape mismatch";
    CHECK_HOST(out_sf.numel() >= static_cast<int64_t>(128) * (H / 16)) << "out_sf too small";

    LaunchKernel({M}, 512, dev.unwrap()).enable_pdl(true)(
        sm120_fused_rmsnorm_fp4_quant_kernel<true>,
        static_cast<const bf16_t*>(x.data_ptr()),
        static_cast<const bf16_t*>(norm_w.data_ptr()),
        static_cast<const float*>(scale_inv.data_ptr()),
        static_cast<float>(eps),
        1.0f / static_cast<float>(H),
        H,
        static_cast<uint8_t*>(out_fp4.data_ptr()),
        static_cast<uint8_t*>(out_sf.data_ptr()));
  }

  static void bf16_to_fp4_quant(
      tvm::ffi::TensorView x,
      tvm::ffi::TensorView scale_inv,
      tvm::ffi::TensorView out_fp4,
      tvm::ffi::TensorView out_sf) {
    using namespace host;
    auto dev = SymbolicDevice{};
    dev.set_options<kDLCUDA>();
    auto rows = SymbolicSize{"M"};
    auto cols = SymbolicSize{"K"};
    TensorMatcher({rows, cols}).with_dtype<bf16_t>().with_device(dev).verify(x);
    check_scalar_f32(scale_inv, "scale_inv");
    check_byte_tensor(out_fp4, "out_fp4");
    check_byte_tensor(out_sf, "out_sf");
    const uint32_t M = static_cast<uint32_t>(rows.unwrap());
    const uint32_t K = static_cast<uint32_t>(cols.unwrap());
    CHECK_HOST(M >= 1 && M <= 128) << "M must be in [1, 128], got " << M;
    CHECK_HOST(K % 64 == 0) << "K must be multiple of 64, got " << K;
    CHECK_HOST(out_fp4.size(0) == M && out_fp4.size(1) == K / 2) << "out_fp4 shape mismatch";
    CHECK_HOST(out_sf.numel() >= static_cast<int64_t>(128) * (K / 16)) << "out_sf too small";

    const uint32_t num_blocks = K >> 4;
    LaunchKernel({(num_blocks + 255u) / 256u, M}, 256, dev.unwrap()).enable_pdl(true)(
        sm120_bf16_to_fp4_quant_kernel<true>,
        static_cast<const bf16_t*>(x.data_ptr()),
        static_cast<const float*>(scale_inv.data_ptr()),
        K,
        static_cast<uint8_t*>(out_fp4.data_ptr()),
        static_cast<uint8_t*>(out_sf.data_ptr()));
  }

  static void fused_gate_up_swiglu_fp4(
      tvm::ffi::TensorView act_fp4,
      tvm::ffi::TensorView act_sf,
      tvm::ffi::TensorView w_fp4,
      tvm::ffi::TensorView w_sf,
      tvm::ffi::TensorView alpha,
      tvm::ffi::TensorView down_in_scale_inv,
      tvm::ffi::TensorView out_fp4,
      tvm::ffi::TensorView out_sf) {
    using namespace host;
    auto dev = SymbolicDevice{};
    dev.set_options<kDLCUDA>();
    auto rows = SymbolicSize{"M"};
    auto khalf = SymbolicSize{"K_half"};
    TensorMatcher({rows, khalf}).with_dtype<uint8_t>().with_device(dev).verify(act_fp4);
    check_byte_tensor(act_sf, "act_sf");
    check_byte_tensor(w_fp4, "w_fp4");
    check_byte_tensor(w_sf, "w_sf");
    check_scalar_f32(alpha, "alpha");
    check_scalar_f32(down_in_scale_inv, "down_in_scale_inv");
    check_byte_tensor(out_fp4, "out_fp4");
    check_byte_tensor(out_sf, "out_sf");
    const uint32_t M = static_cast<uint32_t>(act_fp4.size(0));
    const uint32_t K = static_cast<uint32_t>(act_fp4.size(1)) * 2u;
    const uint32_t N_OUT = static_cast<uint32_t>(w_fp4.size(0)) / 2u;
    CHECK_HOST(M >= 1 && M <= 128) << "M must be in [1, 128], got " << M;
    CHECK_HOST(N_OUT % 128 == 0 && K % 256 == 0) << "N_OUT%128 and K%256 required";
    CHECK_HOST(w_fp4.size(0) == 2 * N_OUT && w_fp4.size(1) == K / 2) << "w_fp4 shape mismatch";
    CHECK_HOST(out_fp4.size(0) == M && out_fp4.size(1) == N_OUT / 2) << "out_fp4 shape mismatch";
    CHECK_HOST(act_sf.numel() >= static_cast<int64_t>(128) * (K / 16)) << "act_sf too small";
    CHECK_HOST(w_sf.numel() >= static_cast<int64_t>((2u * N_OUT + 127u) / 128u) * 128 * (K / 16))
        << "w_sf too small for 128-row swizzled NVFP4 layout";
    CHECK_HOST(out_sf.numel() >= static_cast<int64_t>(128) * (N_OUT / 16)) << "out_sf too small";

    const uint32_t grid_x = N_OUT / 32u;
    const bool use_bk512 = (M <= 16u) && (K % 512u == 0u);
    auto launch = [&]<uint32_t NT, uint32_t BK>() {
      constexpr auto fn = sm120_fused_gate_up_swiglu_fp4_v3_kernel<NT, BK, true>;
      ensure_max_shared_carveout<fn>();
      LaunchKernel({grid_x}, 128, dev.unwrap()).enable_pdl(true)(
          fn,
          static_cast<const uint8_t*>(act_fp4.data_ptr()),
          static_cast<const uint8_t*>(act_sf.data_ptr()),
          static_cast<const uint8_t*>(w_fp4.data_ptr()),
          static_cast<const uint8_t*>(w_sf.data_ptr()),
          static_cast<const float*>(alpha.data_ptr()),
          static_cast<const float*>(down_in_scale_inv.data_ptr()),
          static_cast<uint8_t*>(out_fp4.data_ptr()),
          static_cast<uint8_t*>(out_sf.data_ptr()),
          M, N_OUT, K);
    };
    auto launch_m128 = [&]<uint32_t NT1>() {
      constexpr auto fn = sm120_fused_gate_up_swiglu_fp4_m128_kernel<NT1, true>;
      ensure_max_shared_carveout<fn>();
      LaunchKernel({grid_x}, 128, dev.unwrap()).enable_pdl(true)(
          fn,
          static_cast<const uint8_t*>(act_fp4.data_ptr()),
          static_cast<const uint8_t*>(act_sf.data_ptr()),
          static_cast<const uint8_t*>(w_fp4.data_ptr()),
          static_cast<const uint8_t*>(w_sf.data_ptr()),
          static_cast<const float*>(alpha.data_ptr()),
          static_cast<const float*>(down_in_scale_inv.data_ptr()),
          static_cast<uint8_t*>(out_fp4.data_ptr()),
          static_cast<uint8_t*>(out_sf.data_ptr()),
          M, N_OUT, K);
    };
    if (M <= 8u) {
      if (use_bk512) launch.template operator()<1, 512>();
      else           launch.template operator()<1, 256>();
    } else if (M <= 16u) {
      if (use_bk512) launch.template operator()<2, 512>();
      else           launch.template operator()<2, 256>();
    } else if (M <= 32u) {
      launch.template operator()<4, 256>();
    } else if (M <= 64u) {
      launch.template operator()<8, 256>();
    } else if (M <= 96u) {
      launch_m128.template operator()<4>();
    } else {
      launch_m128.template operator()<8>();
    }
  }

  // Generic Swap-AB + Split-K W4A4 NVFP4 GEMM (works for down_proj, qkv_proj, o_proj, any N%64, K%256)
  static void down_proj_splitk(
      tvm::ffi::TensorView act_fp4,
      tvm::ffi::TensorView act_sf,
      tvm::ffi::TensorView w_fp4,
      tvm::ffi::TensorView w_sf,
      tvm::ffi::TensorView alpha,
      tvm::ffi::TensorView partials,
      tvm::ffi::TensorView out) {
    using namespace host;
    auto dev = SymbolicDevice{};
    dev.set_options<kDLCUDA>();
    auto rows = SymbolicSize{"M"};
    auto nout = SymbolicSize{"N"};
    check_byte_tensor(act_fp4, "act_fp4");
    check_byte_tensor(act_sf, "act_sf");
    check_byte_tensor(w_fp4, "w_fp4");
    check_byte_tensor(w_sf, "w_sf");
    check_scalar_f32(alpha, "alpha");
    TensorMatcher({rows, nout}).with_dtype<bf16_t>().with_device(dev).verify(out);
    const uint32_t M = static_cast<uint32_t>(rows.unwrap());
    const uint32_t N = static_cast<uint32_t>(nout.unwrap());
    const uint32_t K = static_cast<uint32_t>(act_fp4.size(1)) * 2u;
    CHECK_HOST(M >= 1 && M <= 128) << "M must be in [1, 128], got " << M;
    CHECK_HOST(N % 64 == 0 && K % 256 == 0) << "N%64 and K%256 required, got N=" << N << " K=" << K;
    CHECK_HOST(act_fp4.size(0) == M) << "act_fp4 rows must match out rows";
    CHECK_HOST(w_fp4.size(0) == N && w_fp4.size(1) == K / 2) << "w_fp4 shape mismatch";
    CHECK_HOST(act_sf.numel() >= static_cast<int64_t>(128) * (K / 16)) << "act_sf too small";
    CHECK_HOST(w_sf.numel() >= static_cast<int64_t>((N + 127u) / 128u) * 128 * (K / 16))
        << "w_sf too small for 128-row swizzled NVFP4 layout";

    const uint32_t grid_x = N / 64u;
    const bool use_bk512 = (M <= 16u) && (K % 512u == 0u);
    const uint32_t bk_val = use_bk512 ? 512u : 256u;
    const uint32_t sk = select_split_k(grid_x, K / bk_val, partials.numel(), M, N, dev.unwrap().device_id);
    const uint32_t total_vec4 = (M * N) >> 2;

    auto launch = [&]<uint32_t NT, uint32_t BK, uint32_t SK>() {
      constexpr auto fn = sm120_swapab_splitk_gemm_v3_kernel<NT, BK, SK, true>;
      ensure_max_shared_carveout<fn>();
      if constexpr (SK == 1) {
        LaunchKernel({grid_x, 1}, 128, dev.unwrap()).enable_pdl(true)(
            fn,
            static_cast<const uint8_t*>(act_fp4.data_ptr()),
            static_cast<const uint8_t*>(act_sf.data_ptr()),
            static_cast<const uint8_t*>(w_fp4.data_ptr()),
            static_cast<const uint8_t*>(w_sf.data_ptr()),
            static_cast<const float*>(alpha.data_ptr()),
            nullptr,
            static_cast<bf16_t*>(out.data_ptr()),
            M, N, K);
      } else {
        LaunchKernel({grid_x, SK}, 128, dev.unwrap()).enable_pdl(true)(
            fn,
            static_cast<const uint8_t*>(act_fp4.data_ptr()),
            static_cast<const uint8_t*>(act_sf.data_ptr()),
            static_cast<const uint8_t*>(w_fp4.data_ptr()),
            static_cast<const uint8_t*>(w_sf.data_ptr()),
            static_cast<const float*>(alpha.data_ptr()),
            static_cast<float*>(partials.data_ptr()),
            nullptr,
            M, N, K);
        LaunchKernel({(total_vec4 + 255u) / 256u}, 256, dev.unwrap()).enable_pdl(true)(
            sm120_splitk_reduce_bf16_kernel<SK, true>,
            static_cast<const float*>(partials.data_ptr()),
            static_cast<const float*>(alpha.data_ptr()),
            static_cast<bf16_t*>(out.data_ptr()),
            M, N);
      }
    };
    auto launch_m128 = [&]<uint32_t NT1, uint32_t SK>() {
      constexpr auto fn = sm120_swapab_splitk_gemm_m128_kernel<NT1, SK, true>;
      ensure_max_shared_carveout<fn>();
      if constexpr (SK == 1) {
        LaunchKernel({grid_x, 1}, 128, dev.unwrap()).enable_pdl(true)(
            fn,
            static_cast<const uint8_t*>(act_fp4.data_ptr()),
            static_cast<const uint8_t*>(act_sf.data_ptr()),
            static_cast<const uint8_t*>(w_fp4.data_ptr()),
            static_cast<const uint8_t*>(w_sf.data_ptr()),
            static_cast<const float*>(alpha.data_ptr()),
            nullptr,
            static_cast<bf16_t*>(out.data_ptr()),
            M, N, K);
      } else {
        LaunchKernel({grid_x, SK}, 128, dev.unwrap()).enable_pdl(true)(
            fn,
            static_cast<const uint8_t*>(act_fp4.data_ptr()),
            static_cast<const uint8_t*>(act_sf.data_ptr()),
            static_cast<const uint8_t*>(w_fp4.data_ptr()),
            static_cast<const uint8_t*>(w_sf.data_ptr()),
            static_cast<const float*>(alpha.data_ptr()),
            static_cast<float*>(partials.data_ptr()),
            nullptr,
            M, N, K);
        LaunchKernel({(total_vec4 + 255u) / 256u}, 256, dev.unwrap()).enable_pdl(true)(
            sm120_splitk_reduce_bf16_kernel<SK, true>,
            static_cast<const float*>(partials.data_ptr()),
            static_cast<const float*>(alpha.data_ptr()),
            static_cast<bf16_t*>(out.data_ptr()),
            M, N);
      }
    };
    auto dispatch_nt_bk = [&]<uint32_t NT, uint32_t BK>() {
      if (sk == 4u)      launch.template operator()<NT, BK, 4>();
      else if (sk == 3u) launch.template operator()<NT, BK, 3>();
      else if (sk == 2u) launch.template operator()<NT, BK, 2>();
      else               launch.template operator()<NT, BK, 1>();
    };
    auto dispatch_m128 = [&]<uint32_t NT1>() {
      if (sk == 4u)      launch_m128.template operator()<NT1, 4>();
      else if (sk == 3u) launch_m128.template operator()<NT1, 3>();
      else if (sk == 2u) launch_m128.template operator()<NT1, 2>();
      else               launch_m128.template operator()<NT1, 1>();
    };
    if (M <= 8u) {
      if (use_bk512) dispatch_nt_bk.template operator()<1, 512>();
      else           dispatch_nt_bk.template operator()<1, 256>();
    } else if (M <= 16u) {
      if (use_bk512) dispatch_nt_bk.template operator()<2, 512>();
      else           dispatch_nt_bk.template operator()<2, 256>();
    } else if (M <= 32u) {
      dispatch_nt_bk.template operator()<4, 256>();
    } else if (M <= 64u) {
      dispatch_nt_bk.template operator()<8, 256>();
    } else if (M <= 96u) {
      dispatch_m128.template operator()<4>();
    } else {
      dispatch_m128.template operator()<8>();
    }
  }

  // Generic Pre-Norm Fused DownProj + Split-K Reduce + Residual Add (Qwen3, Llama-3, Mistral)
  static void down_proj_splitk_res(
      tvm::ffi::TensorView act_fp4,
      tvm::ffi::TensorView act_sf,
      tvm::ffi::TensorView w_fp4,
      tvm::ffi::TensorView w_sf,
      tvm::ffi::TensorView alpha,
      tvm::ffi::TensorView residual,
      tvm::ffi::TensorView partials,
      tvm::ffi::TensorView out) {
    using namespace host;
    auto dev = SymbolicDevice{};
    dev.set_options<kDLCUDA>();
    auto rows = SymbolicSize{"M"};
    auto nout = SymbolicSize{"N"};
    check_byte_tensor(act_fp4, "act_fp4");
    check_byte_tensor(act_sf, "act_sf");
    check_byte_tensor(w_fp4, "w_fp4");
    check_byte_tensor(w_sf, "w_sf");
    check_scalar_f32(alpha, "alpha");
    TensorMatcher({rows, nout}).with_dtype<bf16_t>().with_device(dev).verify(residual);
    TensorMatcher({rows, nout}).with_dtype<bf16_t>().with_device(dev).verify(out);
    const uint32_t M = static_cast<uint32_t>(rows.unwrap());
    const uint32_t N = static_cast<uint32_t>(nout.unwrap());
    const uint32_t K = static_cast<uint32_t>(act_fp4.size(1)) * 2u;
    CHECK_HOST(M >= 1 && M <= 128) << "M must be in [1, 128], got " << M;
    CHECK_HOST(N % 64 == 0 && K % 256 == 0) << "N%64 and K%256 required";
    CHECK_HOST(act_fp4.size(0) == M) << "act_fp4 rows must match out rows";
    CHECK_HOST(w_fp4.size(0) == N && w_fp4.size(1) == K / 2) << "w_fp4 shape mismatch";
    CHECK_HOST(act_sf.numel() >= static_cast<int64_t>(128) * (K / 16)) << "act_sf too small";
    CHECK_HOST(w_sf.numel() >= static_cast<int64_t>((N + 127u) / 128u) * 128 * (K / 16))
        << "w_sf too small for 128-row swizzled NVFP4 layout";

    const uint32_t grid_x = N / 64u;
    const bool use_bk512 = (M <= 16u) && (K % 512u == 0u);
    const uint32_t bk_val = use_bk512 ? 512u : 256u;
    const uint32_t sk = select_split_k(grid_x, K / bk_val, partials.numel(), M, N, dev.unwrap().device_id);
    const uint32_t total_vec4 = (M * N) >> 2;
    CHECK_HOST(partials.numel() >= static_cast<int64_t>(sk) * M * N) << "partials too small";

    auto launch = [&]<uint32_t NT, uint32_t BK, uint32_t SK>() {
      constexpr auto fn = sm120_swapab_splitk_gemm_v3_kernel<NT, BK, SK, true>;
      ensure_max_shared_carveout<fn>();
      LaunchKernel({grid_x, SK}, 128, dev.unwrap()).enable_pdl(true)(
          fn,
          static_cast<const uint8_t*>(act_fp4.data_ptr()),
          static_cast<const uint8_t*>(act_sf.data_ptr()),
          static_cast<const uint8_t*>(w_fp4.data_ptr()),
          static_cast<const uint8_t*>(w_sf.data_ptr()),
          static_cast<const float*>(alpha.data_ptr()),
          static_cast<float*>(partials.data_ptr()),
          nullptr,
          M, N, K);
      LaunchKernel({(total_vec4 + 255u) / 256u}, 256, dev.unwrap()).enable_pdl(true)(
          sm120_splitk_reduce_res_bf16_kernel<SK, true>,
          static_cast<const float*>(partials.data_ptr()),
          static_cast<const float*>(alpha.data_ptr()),
          static_cast<const bf16_t*>(residual.data_ptr()),
          static_cast<bf16_t*>(out.data_ptr()),
          M, N);
    };
    auto launch_m128 = [&]<uint32_t NT1, uint32_t SK>() {
      constexpr auto fn = sm120_swapab_splitk_gemm_m128_kernel<NT1, SK, true>;
      ensure_max_shared_carveout<fn>();
      LaunchKernel({grid_x, SK}, 128, dev.unwrap()).enable_pdl(true)(
          fn,
          static_cast<const uint8_t*>(act_fp4.data_ptr()),
          static_cast<const uint8_t*>(act_sf.data_ptr()),
          static_cast<const uint8_t*>(w_fp4.data_ptr()),
          static_cast<const uint8_t*>(w_sf.data_ptr()),
          static_cast<const float*>(alpha.data_ptr()),
          static_cast<float*>(partials.data_ptr()),
          nullptr,
          M, N, K);
      LaunchKernel({(total_vec4 + 255u) / 256u}, 256, dev.unwrap()).enable_pdl(true)(
          sm120_splitk_reduce_res_bf16_kernel<SK, true>,
          static_cast<const float*>(partials.data_ptr()),
          static_cast<const float*>(alpha.data_ptr()),
          static_cast<const bf16_t*>(residual.data_ptr()),
          static_cast<bf16_t*>(out.data_ptr()),
          M, N);
    };
    auto dispatch_nt_bk = [&]<uint32_t NT, uint32_t BK>() {
      if (sk == 4u)      launch.template operator()<NT, BK, 4>();
      else if (sk == 3u) launch.template operator()<NT, BK, 3>();
      else if (sk == 2u) launch.template operator()<NT, BK, 2>();
      else               launch.template operator()<NT, BK, 1>();
    };
    auto dispatch_m128 = [&]<uint32_t NT1>() {
      if (sk == 4u)      launch_m128.template operator()<NT1, 4>();
      else if (sk == 3u) launch_m128.template operator()<NT1, 3>();
      else if (sk == 2u) launch_m128.template operator()<NT1, 2>();
      else               launch_m128.template operator()<NT1, 1>();
    };
    if (M <= 8u) {
      if (use_bk512) dispatch_nt_bk.template operator()<1, 512>();
      else           dispatch_nt_bk.template operator()<1, 256>();
    } else if (M <= 16u) {
      if (use_bk512) dispatch_nt_bk.template operator()<2, 512>();
      else           dispatch_nt_bk.template operator()<2, 256>();
    } else if (M <= 32u) {
      dispatch_nt_bk.template operator()<4, 256>();
    } else if (M <= 64u) {
      dispatch_nt_bk.template operator()<8, 256>();
    } else if (M <= 96u) {
      dispatch_m128.template operator()<4>();
    } else {
      dispatch_m128.template operator()<8>();
    }
  }

  // Generic Post-Norm Fused DownProj + Split-K Reduce + Post-FFN RMSNorm + Residual Add (Muse-Glimmer, Gemma-3)
  static void down_proj_splitk_postnorm_res(
      tvm::ffi::TensorView act_fp4,
      tvm::ffi::TensorView act_sf,
      tvm::ffi::TensorView w_fp4,
      tvm::ffi::TensorView w_sf,
      tvm::ffi::TensorView alpha,
      tvm::ffi::TensorView norm_w,
      tvm::ffi::TensorView residual,
      double eps,
      tvm::ffi::TensorView partials,
      tvm::ffi::TensorView out) {
    using namespace host;
    auto dev = SymbolicDevice{};
    dev.set_options<kDLCUDA>();
    auto rows = SymbolicSize{"M"};
    auto hdim = SymbolicSize{"H"};
    check_byte_tensor(act_fp4, "act_fp4");
    check_byte_tensor(act_sf, "act_sf");
    check_byte_tensor(w_fp4, "w_fp4");
    check_byte_tensor(w_sf, "w_sf");
    check_scalar_f32(alpha, "alpha");
    TensorMatcher({hdim}).with_dtype<bf16_t>().with_device(dev).verify(norm_w);
    TensorMatcher({rows, hdim}).with_dtype<bf16_t>().with_device(dev).verify(residual);
    TensorMatcher({rows, hdim}).with_dtype<bf16_t>().with_device(dev).verify(out);
    const uint32_t M = static_cast<uint32_t>(rows.unwrap());
    const uint32_t H = static_cast<uint32_t>(hdim.unwrap());
    const uint32_t K = static_cast<uint32_t>(act_fp4.size(1)) * 2u;
    CHECK_HOST(M >= 1 && M <= 128) << "M must be in [1, 128], got " << M;
    CHECK_HOST(H % 64 == 0 && H <= 8192 && K % 256 == 0) << "H%64 (<=8192) and K%256 required";
    CHECK_HOST(act_fp4.size(0) == M) << "act_fp4 rows must match out rows";
    CHECK_HOST(w_fp4.size(0) == H && w_fp4.size(1) == K / 2) << "w_fp4 shape mismatch";
    CHECK_HOST(act_sf.numel() >= static_cast<int64_t>(128) * (K / 16)) << "act_sf too small";
    CHECK_HOST(w_sf.numel() >= static_cast<int64_t>((H + 127u) / 128u) * 128 * (K / 16))
        << "w_sf too small for 128-row swizzled NVFP4 layout";

    const uint32_t grid_x = H / 64u;
    const bool use_bk512 = (M <= 16u) && (K % 512u == 0u);
    const uint32_t bk_val = use_bk512 ? 512u : 256u;
    const uint32_t sk = select_split_k(grid_x, K / bk_val, partials.numel(), M, H, dev.unwrap().device_id);
    CHECK_HOST(partials.numel() >= static_cast<int64_t>(sk) * M * H) << "partials too small";

    auto launch = [&]<uint32_t NT, uint32_t BK, uint32_t SK>() {
      constexpr auto fn = sm120_swapab_splitk_gemm_v3_kernel<NT, BK, SK, true>;
      ensure_max_shared_carveout<fn>();
      LaunchKernel({grid_x, SK}, 128, dev.unwrap()).enable_pdl(true)(
          fn,
          static_cast<const uint8_t*>(act_fp4.data_ptr()),
          static_cast<const uint8_t*>(act_sf.data_ptr()),
          static_cast<const uint8_t*>(w_fp4.data_ptr()),
          static_cast<const uint8_t*>(w_sf.data_ptr()),
          static_cast<const float*>(alpha.data_ptr()),
          static_cast<float*>(partials.data_ptr()),
          nullptr,
          M, H, K);
      LaunchKernel({M}, 512, dev.unwrap()).enable_pdl(true)(
          sm120_splitk_reduce_postnorm_res_kernel<SK, true>,
          static_cast<const float*>(partials.data_ptr()),
          static_cast<const float*>(alpha.data_ptr()),
          static_cast<const bf16_t*>(norm_w.data_ptr()),
          static_cast<const bf16_t*>(residual.data_ptr()),
          static_cast<float>(eps),
          1.0f / static_cast<float>(H),
          H,
          static_cast<bf16_t*>(out.data_ptr()),
          M);
    };
    auto launch_m128 = [&]<uint32_t NT1, uint32_t SK>() {
      constexpr auto fn = sm120_swapab_splitk_gemm_m128_kernel<NT1, SK, true>;
      ensure_max_shared_carveout<fn>();
      LaunchKernel({grid_x, SK}, 128, dev.unwrap()).enable_pdl(true)(
          fn,
          static_cast<const uint8_t*>(act_fp4.data_ptr()),
          static_cast<const uint8_t*>(act_sf.data_ptr()),
          static_cast<const uint8_t*>(w_fp4.data_ptr()),
          static_cast<const uint8_t*>(w_sf.data_ptr()),
          static_cast<const float*>(alpha.data_ptr()),
          static_cast<float*>(partials.data_ptr()),
          nullptr,
          M, H, K);
      LaunchKernel({M}, 512, dev.unwrap()).enable_pdl(true)(
          sm120_splitk_reduce_postnorm_res_kernel<SK, true>,
          static_cast<const float*>(partials.data_ptr()),
          static_cast<const float*>(alpha.data_ptr()),
          static_cast<const bf16_t*>(norm_w.data_ptr()),
          static_cast<const bf16_t*>(residual.data_ptr()),
          static_cast<float>(eps),
          1.0f / static_cast<float>(H),
          H,
          static_cast<bf16_t*>(out.data_ptr()),
          M);
    };
    auto dispatch_nt_bk = [&]<uint32_t NT, uint32_t BK>() {
      if (sk == 4u)      launch.template operator()<NT, BK, 4>();
      else if (sk == 3u) launch.template operator()<NT, BK, 3>();
      else if (sk == 2u) launch.template operator()<NT, BK, 2>();
      else               launch.template operator()<NT, BK, 1>();
    };
    auto dispatch_m128 = [&]<uint32_t NT1>() {
      if (sk == 4u)      launch_m128.template operator()<NT1, 4>();
      else if (sk == 3u) launch_m128.template operator()<NT1, 3>();
      else if (sk == 2u) launch_m128.template operator()<NT1, 2>();
      else               launch_m128.template operator()<NT1, 1>();
    };
    if (M <= 8u) {
      if (use_bk512) dispatch_nt_bk.template operator()<1, 512>();
      else           dispatch_nt_bk.template operator()<1, 256>();
    } else if (M <= 16u) {
      if (use_bk512) dispatch_nt_bk.template operator()<2, 512>();
      else           dispatch_nt_bk.template operator()<2, 256>();
    } else if (M <= 32u) {
      dispatch_nt_bk.template operator()<4, 256>();
    } else if (M <= 64u) {
      dispatch_nt_bk.template operator()<8, 256>();
    } else if (M <= 96u) {
      dispatch_m128.template operator()<4>();
    } else {
      dispatch_m128.template operator()<8>();
    }
  }
};

}  // namespace muse_sm120
