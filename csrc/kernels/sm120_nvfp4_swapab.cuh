#pragma once
// Decoupled SM120a (Blackwell RTX PRO 6000 / RTX 5090) Swap-AB + Split-K NVFP4 W4A4 GEMM,
// Fused RMSNorm + NVFP4 Quantize, Fused GateUp + SwiGLU + NVFP4 Quantize,
// Standalone BF16 -> NVFP4 Quantize, and Fused Split-K Reduce (+ Residual / Post-FFN RMSNorm)
// for arbitrary dense ModelOpt NVFP4 models (1 <= M <= 128, N % 64 == 0, K % 256 == 0).
//
// Pure CUDA/PTX header: zero PyTorch, SGLang, or TVM-FFI dependencies.

#include "../common/sm120_common.cuh"

#include <cstddef>
#include <cstdint>

namespace blackwell_nvfp4 {
namespace w4a4 {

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

__device__ __forceinline__ void cp_async_16B_plain(uint32_t smem_addr, const void* gmem_ptr) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void cp_async_16B_evict_first_256B(
    uint32_t smem_addr, const void* gmem_ptr, uint64_t policy) {
  asm volatile(
      "cp.async.cg.shared.global.L2::cache_hint.L2::256B [%0], [%1], 16, %2;\n"
      :: "r"(smem_addr), "l"(gmem_ptr), "l"(policy)
      : "memory");
}

__device__ __forceinline__ void cp_async_4B_plain(uint32_t smem_addr, const void* gmem_ptr) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void cp_async_4B_evict_first(
    uint32_t smem_addr, const void* gmem_ptr, uint64_t policy) {
  asm volatile(
      "cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 4, %2;\n"
      :: "r"(smem_addr), "l"(gmem_ptr), "l"(policy)
      : "memory");
}

// 256-bit (32-byte) global load/store helpers using PTX 8.8+ LDG.256/STG.256
// on Blackwell (sm_100+ / sm_120a) with runtime 32-byte alignment guard.
struct alignas(32) u32x8_t {
  uint4 lo;
  uint4 hi;
};

__device__ __forceinline__ u32x8_t ld_global_256b(const void* ptr) {
  u32x8_t out;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  if ((reinterpret_cast<uintptr_t>(ptr) & 31u) == 0u) {
    asm volatile(
        "ld.global.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];\n"
        : "=r"(out.lo.x), "=r"(out.lo.y), "=r"(out.lo.z), "=r"(out.lo.w),
          "=r"(out.hi.x), "=r"(out.hi.y), "=r"(out.hi.z), "=r"(out.hi.w)
        : "l"(ptr));
    return out;
  }
#endif
  const uint4* p = reinterpret_cast<const uint4*>(ptr);
  out.lo = p[0];
  out.hi = p[1];
  return out;
}

__device__ __forceinline__ void st_global_256b(void* ptr, const u32x8_t& v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  if ((reinterpret_cast<uintptr_t>(ptr) & 31u) == 0u) {
    asm volatile(
        "st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};\n"
        :: "l"(ptr),
           "r"(v.lo.x), "r"(v.lo.y), "r"(v.lo.z), "r"(v.lo.w),
           "r"(v.hi.x), "r"(v.hi.y), "r"(v.hi.z), "r"(v.hi.w)
        : "memory");
    return;
  }
#endif
  uint4* p = reinterpret_cast<uint4*>(ptr);
  p[0] = v.lo;
  p[1] = v.hi;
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

// ============================================================================
// Kernel 0a: Generic Fused RMSNorm + NVFP4 Block-16 Quantize
//   Supports H % 64 == 0, H <= 8192, and arbitrary M >= 1 (prefill + decode).
//   - ZERO_PAD_ROWS = true (M % 128 != 0 for standalone/cuBLASLt callers):
//     zeroes padded 128x4 scale rows [M, M_pad) in-kernel (zero cudaMemsetAsync).
//   - ZERO_PAD_ROWS = false (M % 128 == 0 or pre-zeroed decode scratch):
//     skips tail checks for zero overhead.
// ============================================================================
template <bool ZERO_PAD_ROWS, bool PDL>
__global__ __launch_bounds__(512) void sm120_fused_rmsnorm_fp4_quant_kernel(
    const bf16_t* __restrict__ x,
    const bf16_t* __restrict__ norm_w,
    const float* __restrict__ scale_inv_ptr,
    float eps,
    float inv_h,
    uint32_t M,
    uint32_t M_end,
    uint32_t H,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sf) {
  const uint32_t num_blocks = H >> 4;
  __shared__ float warp_sums[16];
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;

  // Hoist static norm_w and scale_inv loads ahead of PDLWaitPrimary, then
  // trigger downstream GEMM weight prefetch immediately once x is ready.
  u32x8_t w_vec = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
  const float scale_inv = __ldg(scale_inv_ptr);
  if (tid < num_blocks) {
    w_vec = ld_global_256b(norm_w + tid * 16u);
  }

  PDLWaitPrimary<PDL>();
  PDLTriggerSecondary<PDL>();

  for (uint32_t m = blockIdx.x; m < M_end; m += gridDim.x) {
    if constexpr (ZERO_PAD_ROWS) {
      if (m >= M) {
        if (tid < num_blocks) {
          out_sf[sf_offset_128x4(m, tid, num_blocks)] = 0u;
        }
        continue;
      }
    }

    float v[16];
    float sum_sq = 0.0f;
    if (tid < num_blocks) {
      const u32x8_t x_vec = ld_global_256b(x + static_cast<size_t>(m) * H + tid * 16u);
      const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&x_vec.lo);
      const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&x_vec.hi);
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
    if (lane == 0u) warp_sums[warp] = sum_sq;
    __syncthreads();

    if (warp == 0u) {
      float ws = (lane < 16u) ? warp_sums[lane] : 0.0f;
      #pragma unroll
      for (int off = 8; off > 0; off >>= 1) {
        ws += __shfl_xor_sync(0xffffffffu, ws, off);
      }
      if (lane == 0u) {
        warp_sums[0] = rsqrtf(ws * inv_h + eps);
      }
    }
    __syncthreads();

    const float inv_rms = warp_sums[0];
    if (m + gridDim.x < M) {
      __syncthreads();
    }

    if (tid < num_blocks) {
      const __nv_bfloat162* bw0 = reinterpret_cast<const __nv_bfloat162*>(&w_vec.lo);
      const __nv_bfloat162* bw1 = reinterpret_cast<const __nv_bfloat162*>(&w_vec.hi);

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
}

// ============================================================================
// Kernel 0b: Generic BF16 -> NVFP4 Block-16 Quantize (K % 64 == 0, arbitrary M >= 1)
//   - ZERO_PAD_ROWS = true: loops across M_end = ceil(M/128)*128 and zeroes
//     padded 128x4 scale rows [M, M_pad) in-kernel (zero cudaMemsetAsync).
//   - ZERO_PAD_ROWS = false: skips tail zeroing when M % 128 == 0 or inside
//     pre-zeroed decode scratch consumed exclusively by w4a4_gemm.
//   - DYNAMIC_SCALE = true: loads *scale_inv_ptr AFTER PDLWaitPrimary so a
//     preceding PDL dynamic-AMAX stage is guaranteed visible.
// ============================================================================
__device__ __forceinline__ float ld_global_coherent_f32(const float* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  float val;
  asm volatile("ld.global.f32 %0, [%1];" : "=f"(val) : "l"(ptr) : "memory");
  return val;
#else
  return *reinterpret_cast<const volatile float*>(ptr);
#endif
}

__device__ __forceinline__ float fmaxf_nan(float a, float b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  float out;
  asm("max.NaN.f32 %0, %1, %2;" : "=f"(out) : "f"(a), "f"(b));
  return out;
#else
  return (isnan(a) || isnan(b)) ? (a + b) : fmaxf(a, b);
#endif
}

template <bool ZERO_PAD_ROWS, bool DYNAMIC_SCALE, bool PDL>
__global__ __launch_bounds__(256) void sm120_bf16_to_fp4_quant_kernel(
    const bf16_t* __restrict__ x,
    const float* scale_inv_ptr,
    uint32_t M,
    uint32_t M_end,
    uint32_t K,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sf) {
  const uint32_t num_blocks = K >> 4;
  const uint32_t blk = blockIdx.x * blockDim.x + threadIdx.x;

  float scale_inv;
  if constexpr (DYNAMIC_SCALE) {
    PDLWaitPrimary<PDL>();
    scale_inv = ld_global_coherent_f32(scale_inv_ptr);
  } else {
    scale_inv = __ldg(scale_inv_ptr);
    PDLWaitPrimary<PDL>();
  }
  PDLTriggerSecondary<PDL>();
  if (blk >= num_blocks) return;

  for (uint32_t m = blockIdx.y; m < M_end; m += gridDim.y) {
    if constexpr (ZERO_PAD_ROWS) {
      if (m >= M) {
        out_sf[sf_offset_128x4(m, blk, num_blocks)] = 0u;
        continue;
      }
    }

    const u32x8_t x_vec = ld_global_256b(x + static_cast<size_t>(m) * K + blk * 16u);
    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&x_vec.lo);
    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&x_vec.hi);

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

    *reinterpret_cast<uint2*>(out_fp4 + static_cast<size_t>(m) * (K >> 1) + blk * 8u) = make_uint2(pack0, pack1);
    out_sf[sf_offset_128x4(m, blk, num_blocks)] = sf_fp8.__x;
  }
}

// ============================================================================
// Kernel 0b-dyn: Fast 256-bit BF16x2 AbsMax Reduction + Dynamic Scale Finalize
//   Pairs via PDL with sm120_bf16_to_fp4_quant_kernel<*, /*DYNAMIC_SCALE=*/true>
//   so dynamic-AMAX NVFP4 quantization runs with zero host syncs, zero
//   AbsFunctor, and zero cudaMemsetAsync while keeping x hot in GB202 128 MB L2.
// ============================================================================
__device__ __forceinline__ uint32_t bf16x2_absmax_u32(uint32_t a, uint32_t b) {
  const uint32_t abs_b = b & 0x7fff7fffu;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint32_t out;
  asm("max.NaN.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(a), "r"(abs_b));
  return out;
#else
  const float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a));
  const float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&abs_b));
  const __nv_bfloat162 res = __floats2bfloat162_rn(fmaxf_nan(fa.x, fb.x), fmaxf_nan(fa.y, fb.y));
  return *reinterpret_cast<const uint32_t*>(&res);
#endif
}

template <bool PDL>
__global__ __launch_bounds__(256) void sm120_bf16_absmax_stage1_kernel(
    const bf16_t* __restrict__ x,
    size_t total_vec16,
    float* __restrict__ block_amax) {
  __shared__ float warp_max[8];
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;

  PDLWaitPrimary<PDL>();

  uint32_t acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
  const size_t stride = static_cast<size_t>(gridDim.x) * 256u;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * 256u + tid;
       idx < total_vec16;
       idx += stride) {
    const u32x8_t v = ld_global_256b(x + (idx << 4));
    acc0 = bf16x2_absmax_u32(acc0, v.lo.x);
    acc1 = bf16x2_absmax_u32(acc1, v.lo.y);
    acc2 = bf16x2_absmax_u32(acc2, v.lo.z);
    acc3 = bf16x2_absmax_u32(acc3, v.lo.w);
    acc0 = bf16x2_absmax_u32(acc0, v.hi.x);
    acc1 = bf16x2_absmax_u32(acc1, v.hi.y);
    acc2 = bf16x2_absmax_u32(acc2, v.hi.z);
    acc3 = bf16x2_absmax_u32(acc3, v.hi.w);
  }

  acc0 = bf16x2_absmax_u32(acc0, acc1);
  acc2 = bf16x2_absmax_u32(acc2, acc3);
  acc0 = bf16x2_absmax_u32(acc0, acc2);
  const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&acc0));
  float local_max = fmaxf_nan(f.x, f.y);

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_max = fmaxf_nan(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
  }
  if (lane == 0u) warp_max[warp] = local_max;
  __syncthreads();

  if (warp == 0u) {
    float wm = (lane < 8u) ? warp_max[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      wm = fmaxf_nan(wm, __shfl_xor_sync(0xffffffffu, wm, off));
    }
    if (lane == 0u) {
      block_amax[blockIdx.x] = wm;
    }
  }
  __syncthreads();
  PDLTriggerSecondary<PDL>();
}

template <bool PDL>
__global__ __launch_bounds__(256) void sm120_bf16_absmax_stage2_scales_kernel(
    const float* block_amax,
    uint32_t num_blocks,
    const float* __restrict__ w_global_scale_ptr,
    float* __restrict__ d_scale_inv,
    float* __restrict__ out_alpha) {
  __shared__ float warp_max[8];
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;

  const float wgs = __ldg(w_global_scale_ptr);
  PDLWaitPrimary<PDL>();

  float local_max = 0.0f;
  for (uint32_t i = tid; i < num_blocks; i += 256u) {
    local_max = fmaxf_nan(local_max, ld_global_coherent_f32(block_amax + i));
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_max = fmaxf_nan(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
  }
  if (lane == 0u) warp_max[warp] = local_max;
  __syncthreads();

  if (warp == 0u) {
    float wm = (lane < 8u) ? warp_max[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      wm = fmaxf_nan(wm, __shfl_xor_sync(0xffffffffu, wm, off));
    }
    if (lane == 0u) {
      const float safe_amax = fmaxf_nan(wm, 1.0e-12f);
      constexpr float kFp4E4m3Max = 448.0f * 6.0f;
      d_scale_inv[0] = kFp4E4m3Max / safe_amax;
      out_alpha[0] = (safe_amax * (1.0f / kFp4E4m3Max)) * wgs;
    }
  }
  __syncthreads();
  PDLTriggerSecondary<PDL>();
}

// ============================================================================
// Kernel 0c: Fused Residual Add + RMSNorm + NVFP4 Block-16 Quantize
//   Supports H % 64 == 0, H <= 8192, and arbitrary M >= 1 (prefill + decode).
//   Computes residual_out = bf16(x + residual), then RMSNorm(residual_out) ->
//   NVFP4 (out_fp4, out_sf in 128x4 swizzled layout) in a single register pass.
//   Zeroes padded 128x4 scale rows [M, M_pad) in-kernel when M % 128 != 0.
// ============================================================================
template <bool ZERO_PAD_ROWS, bool PDL>
__global__ __launch_bounds__(512) void sm120_fused_add_rmsnorm_fp4_quant_kernel(
    const bf16_t* __restrict__ x,
    const bf16_t* __restrict__ residual,
    const bf16_t* __restrict__ norm_w,
    const float* __restrict__ scale_inv_ptr,
    float eps,
    float inv_h,
    uint32_t M,
    uint32_t M_end,
    uint32_t H,
    bf16_t* __restrict__ residual_out,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sf) {
  const uint32_t num_blocks = H >> 4;
  __shared__ float warp_sums[16];
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;

  // Hoist only static norm_w and scale_inv ahead of PDLWaitPrimary (x and
  // residual may be written by the immediately preceding kernel).
  u32x8_t w_vec = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
  const float scale_inv = __ldg(scale_inv_ptr);
  if (tid < num_blocks) {
    w_vec = ld_global_256b(norm_w + tid * 16u);
  }

  PDLWaitPrimary<PDL>();
  PDLTriggerSecondary<PDL>();

  for (uint32_t m = blockIdx.x; m < M_end; m += gridDim.x) {
    if constexpr (ZERO_PAD_ROWS) {
      if (m >= M) {
        if (tid < num_blocks) {
          out_sf[sf_offset_128x4(m, tid, num_blocks)] = 0u;
        }
        continue;
      }
    }

    float v[16];
    float sum_sq = 0.0f;
    if (tid < num_blocks) {
      const size_t row_off = static_cast<size_t>(m) * H + tid * 16u;
      const u32x8_t x_vec = ld_global_256b(x + row_off);
      const u32x8_t r_vec = ld_global_256b(residual + row_off);
      const __nv_bfloat162* bx0 = reinterpret_cast<const __nv_bfloat162*>(&x_vec.lo);
      const __nv_bfloat162* bx1 = reinterpret_cast<const __nv_bfloat162*>(&x_vec.hi);
      const __nv_bfloat162* br0 = reinterpret_cast<const __nv_bfloat162*>(&r_vec.lo);
      const __nv_bfloat162* br1 = reinterpret_cast<const __nv_bfloat162*>(&r_vec.hi);

      u32x8_t ro_vec;
      __nv_bfloat162* bro0 = reinterpret_cast<__nv_bfloat162*>(&ro_vec.lo);
      __nv_bfloat162* bro1 = reinterpret_cast<__nv_bfloat162*>(&ro_vec.hi);

      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        float2 fx0 = __bfloat1622float2(bx0[i]);
        float2 fx1 = __bfloat1622float2(bx1[i]);
        float2 fr0 = __bfloat1622float2(br0[i]);
        float2 fr1 = __bfloat1622float2(br1[i]);
        __nv_bfloat162 h0 = __floats2bfloat162_rn(fx0.x + fr0.x, fx0.y + fr0.y);
        __nv_bfloat162 h1 = __floats2bfloat162_rn(fx1.x + fr1.x, fx1.y + fr1.y);
        bro0[i] = h0;
        bro1[i] = h1;
        float2 fh0 = __bfloat1622float2(h0);
        float2 fh1 = __bfloat1622float2(h1);
        v[2 * i]      = fh0.x;
        v[2 * i + 1]  = fh0.y;
        v[8 + 2 * i]  = fh1.x;
        v[9 + 2 * i]  = fh1.y;
        sum_sq += fh0.x * fh0.x + fh0.y * fh0.y + fh1.x * fh1.x + fh1.y * fh1.y;
      }
      st_global_256b(residual_out + row_off, ro_vec);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
    }
    if (lane == 0u) warp_sums[warp] = sum_sq;
    __syncthreads();

    if (warp == 0u) {
      float ws = (lane < 16u) ? warp_sums[lane] : 0.0f;
      #pragma unroll
      for (int off = 8; off > 0; off >>= 1) {
        ws += __shfl_xor_sync(0xffffffffu, ws, off);
      }
      if (lane == 0u) {
        warp_sums[0] = rsqrtf(ws * inv_h + eps);
      }
    }
    __syncthreads();

    const float inv_rms = warp_sums[0];
    if (m + gridDim.x < M) {
      __syncthreads();
    }

    if (tid < num_blocks) {
      const __nv_bfloat162* bw0 = reinterpret_cast<const __nv_bfloat162*>(&w_vec.lo);
      const __nv_bfloat162* bw1 = reinterpret_cast<const __nv_bfloat162*>(&w_vec.hi);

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
}

// ============================================================================
// Kernel 1: Generic 64-Row Zero-Warp-Split-K Fused GateUp + SwiGLU + FP4Quant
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
  constexpr uint32_t BK_BYTES = BK >> 1;
  constexpr uint32_t HALVES = BK >> 6;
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

  // 4-CTA L2-aligned grouping: consecutive blockIdx.x values 4g+{0,1,2,3} share
  // the same 128x4 swizzled w_sf cache sectors (keep w_sf L2-cached while
  // streaming w_fp4 with L2::evict_first + L2::256B prefetch).
  const uint32_t n0 = blockIdx.x * 32u;
  const uint64_t w_evict_policy = make_evict_first_policy();

  constexpr uint32_t CHUNKS_PER_ROW = BK_BYTES >> 4;
  constexpr uint32_t ROWS_PER_PASS  = 128 / CHUNKS_PER_ROW;
  const uint32_t ld_row_in_pass = tid / CHUNKS_PER_ROW;
  const uint32_t ld_col16       = tid & (CHUNKS_PER_ROW - 1u);

  const uint8_t* gW_gate_base = w_fp4 + static_cast<size_t>(n0 + ld_row_in_pass) * K_HALF + (ld_col16 << 4);
  const uint8_t* gW_up_base   = gW_gate_base + UP_W_OFF;

  const uint32_t sfa_r32       = tid & 31u;
  const uint32_t sfa_half_base = tid >> 5;
  const size_t sfa_gate_base   = sf_offset_128x4(n0 + sfa_r32, sfa_half_base << 2, K_SF);
  const size_t sfa_up_base     = sfa_gate_base + UP_SF_OFF;

  auto issue_weights = [&](uint32_t st, uint32_t buf) {
    const size_t k_byte_off = static_cast<size_t>(st) * BK_BYTES;
    const uint32_t sW_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem.main.sW[buf]));
    #pragma unroll
    for (uint32_t pass = 0; pass < 32 / ROWS_PER_PASS; ++pass) {
      const uint32_t r32 = pass * ROWS_PER_PASS + ld_row_in_pass;
      const size_t row_off = static_cast<size_t>(pass * ROWS_PER_PASS) * K_HALF + k_byte_off;
      cp_async_16B_evict_first_256B(
          sW_base + swizzle_row<BK_BYTES>(r32, ld_col16), gW_gate_base + row_off, w_evict_policy);
      cp_async_16B_evict_first_256B(
          sW_base + swizzle_row<BK_BYTES>(32u + r32, ld_col16), gW_up_base + row_off, w_evict_policy);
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
      PDLTriggerSecondary<PDL>();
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

  if (NUM_STAGES == 0u) {
    PDLTriggerSecondary<PDL>();
  }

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
//
// Keeps M <= 64 hot path 100% untouched while reading W / W_sf from GDDR7 exactly
// once per CTA at full 128B bursts (BK=256) and 2 CTAs/SM (45 KB SMEM <= 49.5 KB):
//   - sW[2][64 * 128B]   = 16 KB (double-buffered weights)
//   - sB[3][64 * 128B]   = 24 KB (3-slot 64-token activation ring across M0/M1)
//   - sSFA[2][4][64]     =  2 KB (double-buffered weight scales)
//   - sSFB[3][4][64]     =  3 KB (3-slot activation scales)
//   Total SMEM = 46,080 B (45.0 KB) -> 2 CTAs/SM (8 warps/SM) with zero spills.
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
  const uint64_t w_evict_policy = make_evict_first_policy();

  constexpr uint32_t CHUNKS_PER_ROW = BK_BYTES >> 4;  // 8
  constexpr uint32_t ROWS_PER_PASS  = 128u / CHUNKS_PER_ROW;  // 16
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
      cp_async_16B_evict_first_256B(
          sW_base + swizzle_row<BK_BYTES>(r32, ld_col16), gW_gate_base + row_off, w_evict_policy);
      cp_async_16B_evict_first_256B(
          sW_base + swizzle_row<BK_BYTES>(32u + r32, ld_col16), gW_up_base + row_off, w_evict_policy);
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

    // Phase 1: Prefetch (W[st+1], B[st+1, m0]) into (w_buf^1, b2), compute M0 (tokens 0..63).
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

    // Phase 2: sB[b0] is now free; prefetch B[st+1, m1] into b0, compute M1 (tokens 64..M-1).
    if (has_next) {
      issue_acts_m1_and_commit(st + 1u, b0);
      asm volatile("cp.async.wait_group 2;\n" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
      PDLTriggerSecondary<PDL>();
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

    // Rotate 3-slot activation ring: next M0 is b2, next M1 is b0, next free is b1.
    const uint32_t tmp = b2;
    b2 = b1;
    b1 = b0;
    b0 = tmp;
  }

  if (NUM_STAGES == 0u) {
    PDLTriggerSecondary<PDL>();
  }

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
// Kernel 2: Generic 64-Row Zero-Warp-Split-K Swap-AB NVFP4 GEMM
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
  const uint64_t w_evict_policy = make_evict_first_policy();

  constexpr uint32_t CHUNKS_PER_ROW = BK_BYTES >> 4;
  constexpr uint32_t ROWS_PER_PASS  = 128 / CHUNKS_PER_ROW;
  const uint32_t ld_row_in_pass = tid / CHUNKS_PER_ROW;
  const uint32_t ld_col16       = tid & (CHUNKS_PER_ROW - 1u);
  const uint8_t* gW_base = w_fp4 + static_cast<size_t>(n0 + ld_row_in_pass) * K_HALF + (ld_col16 << 4);

  const uint32_t sfa_r64       = tid & 63u;
  const uint32_t sfa_half_base = tid >> 6;
  const size_t sfa_base_off    = sf_offset_128x4(n0 + sfa_r64, sfa_half_base << 2, K_SF);

  auto issue_weights = [&](uint32_t st, uint32_t buf) {
    const size_t k_byte_off = static_cast<size_t>(st) * BK_BYTES;
    const uint32_t sW_base = static_cast<uint32_t>(__cvta_generic_to_shared(sW[buf]));
    #pragma unroll
    for (uint32_t pass = 0; pass < 64 / ROWS_PER_PASS; ++pass) {
      const uint32_t r64 = pass * ROWS_PER_PASS + ld_row_in_pass;
      const size_t row_off = static_cast<size_t>(pass * ROWS_PER_PASS) * K_HALF + k_byte_off;
      cp_async_16B_evict_first_256B(
          sW_base + swizzle_row<BK_BYTES>(r64, ld_col16), gW_base + row_off, w_evict_policy);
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
      PDLTriggerSecondary<PDL>();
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

  if (st_count == 0u) {
    PDLTriggerSecondary<PDL>();
  }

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
//
// Reads W / W_sf once per CTA at full 128B bursts (BK=256) with 45 KB SMEM
// (2 CTAs/SM -> 376 CTA slots on RTX PRO 6000) and zero register spills.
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
  const uint64_t w_evict_policy = make_evict_first_policy();

  constexpr uint32_t CHUNKS_PER_ROW = BK_BYTES >> 4;  // 8
  constexpr uint32_t ROWS_PER_PASS  = 128u / CHUNKS_PER_ROW;  // 16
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
      cp_async_16B_evict_first_256B(
          sW_base + swizzle_row<BK_BYTES>(r64, ld_col16), gW_base + row_off, w_evict_policy);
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

    // Phase 1: Prefetch (W[st+1], B[st+1, m0]) into (w_buf^1, b2), compute M0 (tokens 0..63).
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

    // Phase 2: sB[b0] is now free; prefetch B[st+1, m1] into b0, compute M1 (tokens 64..M-1).
    if (has_next) {
      issue_acts_m1_and_commit(st + 1u, b0);
      asm volatile("cp.async.wait_group 2;\n" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
      PDLTriggerSecondary<PDL>();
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

  if (st_count == 0u) {
    PDLTriggerSecondary<PDL>();
  }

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
// Kernels 3a, 3b, 3c, 3d: Split-K Reduce (256-bit Vectorized, Multi-CTA Small-M,
//   Plain BF16, Pre-Norm Residual, Post-Norm Residual, Post-Norm + Next Pre-Norm)
// ============================================================================
template <uint32_t SPLIT_K, bool PDL>
__global__ void sm120_splitk_reduce_bf16_kernel(
    const float* __restrict__ partials,
    const float* __restrict__ alpha_ptr,
    bf16_t* __restrict__ out,
    uint32_t M,
    uint32_t N) {
  const uint32_t total_vec16 = (M * N) >> 4;
  const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  const float alpha = __ldg(alpha_ptr);
  PDLWaitPrimary<PDL>();
  PDLTriggerSecondary<PDL>();
  if (idx >= total_vec16) return;

  const size_t plane_floats = static_cast<size_t>(M) * N;
  const size_t base_off = static_cast<size_t>(idx) << 4;
  float s[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) s[i] = 0.0f;

  #pragma unroll
  for (uint32_t sk = 0; sk < SPLIT_K; ++sk) {
    const float* src = partials + static_cast<size_t>(sk) * plane_floats + base_off;
    const u32x8_t v0 = ld_global_256b(src);
    const u32x8_t v1 = ld_global_256b(src + 8u);
    const float* f0 = reinterpret_cast<const float*>(&v0);
    const float* f1 = reinterpret_cast<const float*>(&v1);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      s[i]      += f0[i];
      s[8 + i]  += f1[i];
    }
  }

  u32x8_t out_vec;
  __nv_bfloat162* bo0 = reinterpret_cast<__nv_bfloat162*>(&out_vec.lo);
  __nv_bfloat162* bo1 = reinterpret_cast<__nv_bfloat162*>(&out_vec.hi);
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    bo0[i] = __floats2bfloat162_rn(s[2 * i] * alpha, s[2 * i + 1] * alpha);
    bo1[i] = __floats2bfloat162_rn(s[8 + 2 * i] * alpha, s[9 + 2 * i] * alpha);
  }
  st_global_256b(out + base_off, out_vec);
}

template <uint32_t SPLIT_K, bool PDL>
__global__ void sm120_splitk_reduce_res_bf16_kernel(
    const float* __restrict__ partials,
    const float* __restrict__ alpha_ptr,
    const bf16_t* __restrict__ residual,
    bf16_t* __restrict__ out,
    uint32_t M,
    uint32_t N) {
  const uint32_t total_vec16 = (M * N) >> 4;
  const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  const size_t base_off = static_cast<size_t>(idx) << 4;
  const float alpha = __ldg(alpha_ptr);
  u32x8_t r_vec = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
  if (idx < total_vec16) {
    r_vec = ld_global_256b(residual + base_off);
  }
  PDLWaitPrimary<PDL>();
  PDLTriggerSecondary<PDL>();
  if (idx >= total_vec16) return;

  const size_t plane_floats = static_cast<size_t>(M) * N;
  float s[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) s[i] = 0.0f;

  #pragma unroll
  for (uint32_t sk = 0; sk < SPLIT_K; ++sk) {
    const float* src = partials + static_cast<size_t>(sk) * plane_floats + base_off;
    const u32x8_t v0 = ld_global_256b(src);
    const u32x8_t v1 = ld_global_256b(src + 8u);
    const float* f0 = reinterpret_cast<const float*>(&v0);
    const float* f1 = reinterpret_cast<const float*>(&v1);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      s[i]      += f0[i];
      s[8 + i]  += f1[i];
    }
  }

  const __nv_bfloat162* br0 = reinterpret_cast<const __nv_bfloat162*>(&r_vec.lo);
  const __nv_bfloat162* br1 = reinterpret_cast<const __nv_bfloat162*>(&r_vec.hi);
  u32x8_t out_vec;
  __nv_bfloat162* bo0 = reinterpret_cast<__nv_bfloat162*>(&out_vec.lo);
  __nv_bfloat162* bo1 = reinterpret_cast<__nv_bfloat162*>(&out_vec.hi);
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 fr0 = __bfloat1622float2(br0[i]);
    float2 fr1 = __bfloat1622float2(br1[i]);
    __nv_bfloat162 d0 = __floats2bfloat162_rn(s[2 * i] * alpha, s[2 * i + 1] * alpha);
    __nv_bfloat162 d1 = __floats2bfloat162_rn(s[8 + 2 * i] * alpha, s[9 + 2 * i] * alpha);
    float2 fd0 = __bfloat1622float2(d0);
    float2 fd1 = __bfloat1622float2(d1);
    bo0[i] = __floats2bfloat162_rn(fr0.x + fd0.x, fr0.y + fd0.y);
    bo1[i] = __floats2bfloat162_rn(fr1.x + fd1.x, fr1.y + fd1.y);
  }
  st_global_256b(out + base_off, out_vec);
}

// Deadlock-free 2-stage multi-CTA split-H reduce + postnorm + res for small M <= 8
// when out != residual and partials has >= 4*M spare floats past SK*M*H.
template <uint32_t SPLIT_K, bool PDL>
__global__ __launch_bounds__(128) void sm120_splitk_reduce_sumsq_stage1_kernel(
    const float* __restrict__ partials,
    const float* __restrict__ alpha_ptr,
    uint32_t H,
    bf16_t* __restrict__ tmp_bf16,
    float* __restrict__ chunk_sumsq,
    uint32_t M) {
  constexpr uint32_t NUM_CHUNKS = 4u;
  const uint32_t chunk = blockIdx.x;
  const uint32_t m = blockIdx.y;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t blocks_per_chunk = (H >> 4) / NUM_CHUNKS;
  __shared__ float warp_sums[4];

  const float alpha = __ldg(alpha_ptr);
  PDLWaitPrimary<PDL>();
  PDLTriggerSecondary<PDL>();

  float sum_sq = 0.0f;
  if (tid < blocks_per_chunk) {
    const uint32_t blk = chunk * blocks_per_chunk + tid;
    const size_t plane_floats = static_cast<size_t>(M) * H;
    const size_t row_off = static_cast<size_t>(m) * H + static_cast<size_t>(blk) * 16u;
    float s[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) s[i] = 0.0f;

    #pragma unroll
    for (uint32_t sk = 0; sk < SPLIT_K; ++sk) {
      const float* src = partials + static_cast<size_t>(sk) * plane_floats + row_off;
      const u32x8_t v0 = ld_global_256b(src);
      const u32x8_t v1 = ld_global_256b(src + 8u);
      const float* f0 = reinterpret_cast<const float*>(&v0);
      const float* f1 = reinterpret_cast<const float*>(&v1);
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        s[i]     += f0[i];
        s[8 + i] += f1[i];
      }
    }

    u32x8_t b_vec;
    __nv_bfloat162* b0 = reinterpret_cast<__nv_bfloat162*>(&b_vec.lo);
    __nv_bfloat162* b1 = reinterpret_cast<__nv_bfloat162*>(&b_vec.hi);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      b0[i] = __floats2bfloat162_rn(s[2 * i] * alpha, s[2 * i + 1] * alpha);
      b1[i] = __floats2bfloat162_rn(s[8 + 2 * i] * alpha, s[9 + 2 * i] * alpha);
      float2 f0 = __bfloat1622float2(b0[i]);
      float2 f1 = __bfloat1622float2(b1[i]);
      sum_sq += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
    }
    st_global_256b(tmp_bf16 + row_off, b_vec);
  }

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
  }
  if (lane == 0u) warp_sums[warp] = sum_sq;
  __syncthreads();
  if (tid == 0u) {
    chunk_sumsq[m * NUM_CHUNKS + chunk] = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
  }
}

template <bool PDL>
__global__ __launch_bounds__(128) void sm120_postnorm_res_stage2_kernel(
    const bf16_t* __restrict__ tmp_bf16,
    const float* __restrict__ chunk_sumsq,
    const bf16_t* __restrict__ norm_w,
    const bf16_t* __restrict__ residual,
    float eps,
    float inv_h,
    uint32_t H,
    bf16_t* __restrict__ out) {
  constexpr uint32_t NUM_CHUNKS = 4u;
  const uint32_t chunk = blockIdx.x;
  const uint32_t m = blockIdx.y;
  const uint32_t tid = threadIdx.x;
  const uint32_t blocks_per_chunk = (H >> 4) / NUM_CHUNKS;
  const uint32_t blk = chunk * blocks_per_chunk + tid;
  const size_t row_off = static_cast<size_t>(m) * H + static_cast<size_t>(blk) * 16u;

  u32x8_t w_vec = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
  u32x8_t r_vec = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
  if (tid < blocks_per_chunk) {
    w_vec = ld_global_256b(norm_w + static_cast<size_t>(blk) * 16u);
    r_vec = ld_global_256b(residual + row_off);
  }

  PDLWaitPrimary<PDL>();
  PDLTriggerSecondary<PDL>();
  if (tid >= blocks_per_chunk) return;

  const float4 cs = *reinterpret_cast<const float4*>(chunk_sumsq + m * NUM_CHUNKS);
  const float inv_rms = rsqrtf((cs.x + cs.y + cs.z + cs.w) * inv_h + eps);
  const u32x8_t x_vec = ld_global_256b(tmp_bf16 + row_off);

  const __nv_bfloat162* bx0 = reinterpret_cast<const __nv_bfloat162*>(&x_vec.lo);
  const __nv_bfloat162* bx1 = reinterpret_cast<const __nv_bfloat162*>(&x_vec.hi);
  const __nv_bfloat162* bw0 = reinterpret_cast<const __nv_bfloat162*>(&w_vec.lo);
  const __nv_bfloat162* bw1 = reinterpret_cast<const __nv_bfloat162*>(&w_vec.hi);
  const __nv_bfloat162* br0 = reinterpret_cast<const __nv_bfloat162*>(&r_vec.lo);
  const __nv_bfloat162* br1 = reinterpret_cast<const __nv_bfloat162*>(&r_vec.hi);

  u32x8_t out_vec;
  __nv_bfloat162* bo0 = reinterpret_cast<__nv_bfloat162*>(&out_vec.lo);
  __nv_bfloat162* bo1 = reinterpret_cast<__nv_bfloat162*>(&out_vec.hi);
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 fx0 = __bfloat1622float2(bx0[i]);
    float2 fx1 = __bfloat1622float2(bx1[i]);
    float2 fw0 = __bfloat1622float2(bw0[i]);
    float2 fw1 = __bfloat1622float2(bw1[i]);
    float2 fr0 = __bfloat1622float2(br0[i]);
    float2 fr1 = __bfloat1622float2(br1[i]);
    __nv_bfloat162 n0 = __floats2bfloat162_rn((fx0.x * inv_rms) * fw0.x, (fx0.y * inv_rms) * fw0.y);
    __nv_bfloat162 n1 = __floats2bfloat162_rn((fx1.x * inv_rms) * fw1.x, (fx1.y * inv_rms) * fw1.y);
    float2 fn0 = __bfloat1622float2(n0);
    float2 fn1 = __bfloat1622float2(n1);
    bo0[i] = __floats2bfloat162_rn(fr0.x + fn0.x, fr0.y + fn0.y);
    bo1[i] = __floats2bfloat162_rn(fr1.x + fn1.x, fr1.y + fn1.y);
  }
  st_global_256b(out + row_off, out_vec);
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

  // Hoist static norm_w, pre-GEMM residual, and alpha before PDLWaitPrimary.
  u32x8_t w_vec = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
  u32x8_t r_vec = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
  const float alpha = __ldg(alpha_ptr);
  if (tid < num_blocks) {
    w_vec = ld_global_256b(norm_w + tid * 16u);
    r_vec = ld_global_256b(residual + static_cast<size_t>(m) * H + tid * 16u);
  }

  PDLWaitPrimary<PDL>();
  PDLTriggerSecondary<PDL>();

  float v[16];
  float sum_sq = 0.0f;
  if (tid < num_blocks) {
    const size_t plane_floats = static_cast<size_t>(M) * H;
    const size_t row_off = static_cast<size_t>(m) * H + tid * 16u;

    float s[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) s[i] = 0.0f;
    #pragma unroll
    for (uint32_t sk = 0; sk < SPLIT_K; ++sk) {
      const float* src = partials + static_cast<size_t>(sk) * plane_floats + row_off;
      const u32x8_t v0 = ld_global_256b(src);
      const u32x8_t v1 = ld_global_256b(src + 8u);
      const float* f0 = reinterpret_cast<const float*>(&v0);
      const float* f1 = reinterpret_cast<const float*>(&v1);
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        s[i]     += f0[i];
        s[8 + i] += f1[i];
      }
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      __nv_bfloat162 b0 = __floats2bfloat162_rn(s[4 * k + 0] * alpha, s[4 * k + 1] * alpha);
      __nv_bfloat162 b1 = __floats2bfloat162_rn(s[4 * k + 2] * alpha, s[4 * k + 3] * alpha);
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

  if (tid < num_blocks) {
    const float inv_rms = warp_sums[0];
    const __nv_bfloat162* bw0 = reinterpret_cast<const __nv_bfloat162*>(&w_vec.lo);
    const __nv_bfloat162* bw1 = reinterpret_cast<const __nv_bfloat162*>(&w_vec.hi);
    const __nv_bfloat162* br0 = reinterpret_cast<const __nv_bfloat162*>(&r_vec.lo);
    const __nv_bfloat162* br1 = reinterpret_cast<const __nv_bfloat162*>(&r_vec.hi);

    u32x8_t out_vec;
    __nv_bfloat162* bo0 = reinterpret_cast<__nv_bfloat162*>(&out_vec.lo);
    __nv_bfloat162* bo1 = reinterpret_cast<__nv_bfloat162*>(&out_vec.hi);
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
    st_global_256b(out + static_cast<size_t>(m) * H + tid * 16u, out_vec);
  }
}

// ============================================================================
// Kernel 3d: Inter-Layer Fusion (Split-K Reduce + Post-FFN Norm + Residual Add
//   + Next Layer Input RMSNorm -> BF16 OR Swizzled NVFP4 in 1 Register Pass)
//   Eliminates 51 input_layernorm launches and 51 [M, H] BF16 round-trips
//   across Muse-Glimmer / Gemma-3 layer boundaries.
// ============================================================================
template <uint32_t SPLIT_K, bool EMIT_FP4, bool PDL>
__global__ __launch_bounds__(512) void sm120_splitk_reduce_postnorm_res_next_prenorm_kernel(
    const float* __restrict__ partials,
    const float* __restrict__ alpha_ptr,
    const bf16_t* __restrict__ post_norm_w,
    const bf16_t* __restrict__ residual,
    float post_eps,
    const bf16_t* __restrict__ next_norm_w,
    float next_eps,
    const float* __restrict__ next_scale_inv_ptr,
    float inv_h,
    uint32_t H,
    bf16_t* __restrict__ residual_out,
    bf16_t* __restrict__ next_norm_out,
    uint8_t* __restrict__ next_fp4_out,
    uint8_t* __restrict__ next_sf_out,
    uint32_t M) {
  const uint32_t num_blocks = H >> 4;
  __shared__ float warp_sums[16];

  const uint32_t m = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;

  if constexpr (EMIT_FP4) {
    if (m >= M) {
      PDLWaitPrimary<PDL>();
      PDLTriggerSecondary<PDL>();
      if (tid < num_blocks) {
        next_sf_out[sf_offset_128x4(m, tid, num_blocks)] = 0u;
      }
      return;
    }
  }

  u32x8_t pw_vec = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
  u32x8_t nw_vec = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
  u32x8_t r_vec  = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
  const float alpha = __ldg(alpha_ptr);
  float next_scale_inv = 1.0f;
  if constexpr (EMIT_FP4) {
    next_scale_inv = __ldg(next_scale_inv_ptr);
  }
  if (tid < num_blocks) {
    pw_vec = ld_global_256b(post_norm_w + tid * 16u);
    nw_vec = ld_global_256b(next_norm_w + tid * 16u);
    r_vec  = ld_global_256b(residual + static_cast<size_t>(m) * H + tid * 16u);
  }

  PDLWaitPrimary<PDL>();
  PDLTriggerSecondary<PDL>();

  float v[16];
  float sum_sq = 0.0f;
  if (tid < num_blocks) {
    const size_t plane_floats = static_cast<size_t>(M) * H;
    const size_t row_off = static_cast<size_t>(m) * H + tid * 16u;
    float s[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) s[i] = 0.0f;
    #pragma unroll
    for (uint32_t sk = 0; sk < SPLIT_K; ++sk) {
      const float* src = partials + static_cast<size_t>(sk) * plane_floats + row_off;
      const u32x8_t v0 = ld_global_256b(src);
      const u32x8_t v1 = ld_global_256b(src + 8u);
      const float* f0 = reinterpret_cast<const float*>(&v0);
      const float* f1 = reinterpret_cast<const float*>(&v1);
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        s[i]     += f0[i];
        s[8 + i] += f1[i];
      }
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      __nv_bfloat162 b0 = __floats2bfloat162_rn(s[4 * k + 0] * alpha, s[4 * k + 1] * alpha);
      __nv_bfloat162 b1 = __floats2bfloat162_rn(s[4 * k + 2] * alpha, s[4 * k + 3] * alpha);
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
  if (lane == 0u) warp_sums[warp] = sum_sq;
  __syncthreads();
  if (warp == 0u) {
    float ws = (lane < 16u) ? warp_sums[lane] : 0.0f;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      ws += __shfl_xor_sync(0xffffffffu, ws, off);
    }
    if (lane == 0u) warp_sums[0] = rsqrtf(ws * inv_h + post_eps);
  }
  __syncthreads();

  float sum_sq2 = 0.0f;
  if (tid < num_blocks) {
    const float inv_rms1 = warp_sums[0];
    const __nv_bfloat162* bw0 = reinterpret_cast<const __nv_bfloat162*>(&pw_vec.lo);
    const __nv_bfloat162* bw1 = reinterpret_cast<const __nv_bfloat162*>(&pw_vec.hi);
    const __nv_bfloat162* br0 = reinterpret_cast<const __nv_bfloat162*>(&r_vec.lo);
    const __nv_bfloat162* br1 = reinterpret_cast<const __nv_bfloat162*>(&r_vec.hi);

    u32x8_t res_out_vec;
    __nv_bfloat162* bo0 = reinterpret_cast<__nv_bfloat162*>(&res_out_vec.lo);
    __nv_bfloat162* bo1 = reinterpret_cast<__nv_bfloat162*>(&res_out_vec.hi);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 fw0 = __bfloat1622float2(bw0[i]);
      float2 fw1 = __bfloat1622float2(bw1[i]);
      float2 fr0 = __bfloat1622float2(br0[i]);
      float2 fr1 = __bfloat1622float2(br1[i]);
      __nv_bfloat162 n0 = __floats2bfloat162_rn((v[2 * i] * inv_rms1) * fw0.x, (v[2 * i + 1] * inv_rms1) * fw0.y);
      __nv_bfloat162 n1 = __floats2bfloat162_rn((v[8 + 2 * i] * inv_rms1) * fw1.x, (v[9 + 2 * i] * inv_rms1) * fw1.y);
      float2 fn0 = __bfloat1622float2(n0);
      float2 fn1 = __bfloat1622float2(n1);
      __nv_bfloat162 ro0 = __floats2bfloat162_rn(fr0.x + fn0.x, fr0.y + fn0.y);
      __nv_bfloat162 ro1 = __floats2bfloat162_rn(fr1.x + fn1.x, fr1.y + fn1.y);
      bo0[i] = ro0;
      bo1[i] = ro1;
      float2 fro0 = __bfloat1622float2(ro0);
      float2 fro1 = __bfloat1622float2(ro1);
      v[2 * i]     = fro0.x;
      v[2 * i + 1] = fro0.y;
      v[8 + 2 * i] = fro1.x;
      v[9 + 2 * i] = fro1.y;
      sum_sq2 += fro0.x * fro0.x + fro0.y * fro0.y + fro1.x * fro1.x + fro1.y * fro1.y;
    }
    st_global_256b(residual_out + static_cast<size_t>(m) * H + tid * 16u, res_out_vec);
  }

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sum_sq2 += __shfl_xor_sync(0xffffffffu, sum_sq2, off);
  }
  if (lane == 0u) warp_sums[warp] = sum_sq2;
  __syncthreads();
  if (warp == 0u) {
    float ws = (lane < 16u) ? warp_sums[lane] : 0.0f;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      ws += __shfl_xor_sync(0xffffffffu, ws, off);
    }
    if (lane == 0u) warp_sums[0] = rsqrtf(ws * inv_h + next_eps);
  }
  __syncthreads();

  if (tid < num_blocks) {
    const float inv_rms2 = warp_sums[0];
    const __nv_bfloat162* bnw0 = reinterpret_cast<const __nv_bfloat162*>(&nw_vec.lo);
    const __nv_bfloat162* bnw1 = reinterpret_cast<const __nv_bfloat162*>(&nw_vec.hi);
    if constexpr (!EMIT_FP4) {
      u32x8_t next_vec;
      __nv_bfloat162* bn0 = reinterpret_cast<__nv_bfloat162*>(&next_vec.lo);
      __nv_bfloat162* bn1 = reinterpret_cast<__nv_bfloat162*>(&next_vec.hi);
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        float2 fw0 = __bfloat1622float2(bnw0[i]);
        float2 fw1 = __bfloat1622float2(bnw1[i]);
        bn0[i] = __floats2bfloat162_rn((v[2 * i] * inv_rms2) * fw0.x, (v[2 * i + 1] * inv_rms2) * fw0.y);
        bn1[i] = __floats2bfloat162_rn((v[8 + 2 * i] * inv_rms2) * fw1.x, (v[9 + 2 * i] * inv_rms2) * fw1.y);
      }
      st_global_256b(next_norm_out + static_cast<size_t>(m) * H + tid * 16u, next_vec);
    } else {
      float amax = 0.0f;
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        float2 fw0 = __bfloat1622float2(bnw0[i]);
        float2 fw1 = __bfloat1622float2(bnw1[i]);
        v[2 * i]     = (v[2 * i] * inv_rms2) * fw0.x;
        v[2 * i + 1] = (v[2 * i + 1] * inv_rms2) * fw0.y;
        v[8 + 2 * i] = (v[8 + 2 * i] * inv_rms2) * fw1.x;
        v[9 + 2 * i] = (v[9 + 2 * i] * inv_rms2) * fw1.y;
        amax = fmaxf(amax, fabsf(v[2 * i]));
        amax = fmaxf(amax, fabsf(v[2 * i + 1]));
        amax = fmaxf(amax, fabsf(v[8 + 2 * i]));
        amax = fmaxf(amax, fabsf(v[9 + 2 * i]));
      }
      float raw_sf = amax * (0.16666666666666666f * next_scale_inv);
      __nv_fp8_e4m3 sf_fp8(raw_sf);
      float sf_f32 = static_cast<float>(sf_fp8);
      float q_mul = (sf_f32 > 0.0f) ? (next_scale_inv * rcp_approx(sf_f32)) : 0.0f;
      uint32_t pack0 = 0u, pack1 = 0u;
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        pack0 |= cvt_fp4x2_u32(v[2 * i + 1] * q_mul, v[2 * i] * q_mul) << (8 * i);
        pack1 |= cvt_fp4x2_u32(v[9 + 2 * i] * q_mul, v[8 + 2 * i] * q_mul) << (8 * i);
      }
      *reinterpret_cast<uint2*>(next_fp4_out + static_cast<size_t>(m) * (H >> 1) + tid * 8u) =
          make_uint2(pack0, pack1);
      next_sf_out[sf_offset_128x4(m, tid, num_blocks)] = sf_fp8.__x;
    }
  }
}

// ============================================================================
// Pure CUDA Host Launchers (Runtime SM-Count Split-K, Zero Framework Coupling)
// ============================================================================
inline uint32_t select_split_k(
    uint32_t grid_x,
    uint32_t total_stages,
    int64_t partials_numel,
    uint32_t M,
    uint32_t N,
    int device_id) {
  auto fits = [&](uint32_t sk) {
    return partials_numel >= static_cast<int64_t>(sk) * M * N;
  };
  const uint32_t target_slots = 2u * get_sm_count(device_id);
  if (grid_x * 4u <= target_slots && total_stages >= 8u && fits(4u)) return 4u;
  if (grid_x * 3u <= target_slots && total_stages >= 6u && fits(3u)) return 3u;
  if (grid_x * 2u <= target_slots && total_stages >= 4u && fits(2u)) return 2u;
  return 1u;
}

inline void init_carveouts() {
  warm_sm_counts();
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

inline cudaError_t launch_fused_rmsnorm_fp4_quant(
    const bf16_t* x,
    const bf16_t* norm_w,
    const float* scale_inv,
    float eps,
    uint32_t M,
    uint32_t H,
    uint8_t* out_fp4,
    uint8_t* out_sf,
    cudaStream_t stream,
    bool zero_pad_rows = true) {
  const uint32_t M_pad = ((M + 127u) / 128u) * 128u;
  if (zero_pad_rows && M_pad > M) {
    const uint32_t grid_x = (M_pad <= 2048u) ? M_pad : 2048u;
    return launch_kernel_pdl(
        dim3(grid_x), dim3(512), stream, true,
        sm120_fused_rmsnorm_fp4_quant_kernel<true, true>,
        x, norm_w, scale_inv, eps, 1.0f / static_cast<float>(H), M, M_pad, H, out_fp4, out_sf);
  }
  const uint32_t grid_x = (M <= 2048u) ? M : 2048u;
  return launch_kernel_pdl(
      dim3(grid_x), dim3(512), stream, true,
      sm120_fused_rmsnorm_fp4_quant_kernel<false, true>,
      x, norm_w, scale_inv, eps, 1.0f / static_cast<float>(H), M, M, H, out_fp4, out_sf);
}

inline cudaError_t launch_fused_add_rmsnorm_fp4_quant(
    const bf16_t* x,
    const bf16_t* residual,
    const bf16_t* norm_w,
    const float* scale_inv,
    float eps,
    uint32_t M,
    uint32_t H,
    bf16_t* residual_out,
    uint8_t* out_fp4,
    uint8_t* out_sf,
    cudaStream_t stream,
    bool zero_pad_rows = true) {
  const uint32_t M_pad = ((M + 127u) / 128u) * 128u;
  if (zero_pad_rows && M_pad > M) {
    const uint32_t grid_x = (M_pad <= 2048u) ? M_pad : 2048u;
    return launch_kernel_pdl(
        dim3(grid_x), dim3(512), stream, true,
        sm120_fused_add_rmsnorm_fp4_quant_kernel<true, true>,
        x, residual, norm_w, scale_inv, eps, 1.0f / static_cast<float>(H), M, M_pad, H,
        residual_out, out_fp4, out_sf);
  }
  const uint32_t grid_x = (M <= 2048u) ? M : 2048u;
  return launch_kernel_pdl(
      dim3(grid_x), dim3(512), stream, true,
      sm120_fused_add_rmsnorm_fp4_quant_kernel<false, true>,
      x, residual, norm_w, scale_inv, eps, 1.0f / static_cast<float>(H), M, M, H,
      residual_out, out_fp4, out_sf);
}

inline cudaError_t launch_bf16_to_fp4_quant(
    const bf16_t* x,
    const float* scale_inv,
    uint32_t M,
    uint32_t K,
    uint8_t* out_fp4,
    uint8_t* out_sf,
    cudaStream_t stream,
    bool zero_pad_rows = true) {
  const uint32_t num_blocks = K >> 4;
  const uint32_t M_pad = ((M + 127u) / 128u) * 128u;
  if (!zero_pad_rows || M_pad == M) {
    const uint32_t tpb = (M <= 16u && num_blocks >= 128u) ? 64u : 256u;
    const uint32_t grid_x = (num_blocks + tpb - 1u) / tpb;
    const uint32_t grid_y = (M <= 65535u) ? M : 65535u;
    return launch_kernel_pdl(
        dim3(grid_x, grid_y), dim3(tpb), stream, true,
        sm120_bf16_to_fp4_quant_kernel<false, false, true>,
        x, scale_inv, M, M, K, out_fp4, out_sf);
  }
  const uint32_t grid_x = (num_blocks + 255u) / 256u;
  const uint32_t grid_y = (M_pad <= 65535u) ? M_pad : 65535u;
  return launch_kernel_pdl(
      dim3(grid_x, grid_y), dim3(256u), stream, true,
      sm120_bf16_to_fp4_quant_kernel<true, false, true>,
      x, scale_inv, M, M_pad, K, out_fp4, out_sf);
}

inline cudaError_t launch_bf16_to_fp4_dynamic_quant(
    const bf16_t* x,
    const float* w_global_scale,
    uint32_t M,
    uint32_t K,
    float* scratch_block_amax,
    uint32_t max_scratch_blocks,
    float* scratch_scale_inv,
    uint8_t* out_fp4,
    uint8_t* out_sf,
    float* out_alpha,
    int device_id,
    cudaStream_t stream) {
  const size_t total_vec16 = (static_cast<size_t>(M) * static_cast<size_t>(K)) >> 4;
  const uint32_t sm_target = 2u * get_sm_count(device_id);
  const uint32_t cap_ctas = (sm_target < max_scratch_blocks) ? sm_target : max_scratch_blocks;
  const size_t needed_ctas = (total_vec16 + 255u) >> 8;
  uint32_t grid_s1 = (needed_ctas < static_cast<size_t>(cap_ctas))
                         ? static_cast<uint32_t>(needed_ctas)
                         : cap_ctas;
  if (grid_s1 == 0u) grid_s1 = 1u;

  cudaError_t err = launch_kernel_pdl(
      dim3(grid_s1), dim3(256u), stream, true,
      sm120_bf16_absmax_stage1_kernel<true>,
      x, total_vec16, scratch_block_amax);
  if (err != cudaSuccess) return err;

  err = launch_kernel_pdl(
      dim3(1u), dim3(256u), stream, true,
      sm120_bf16_absmax_stage2_scales_kernel<true>,
      static_cast<const float*>(scratch_block_amax), grid_s1, w_global_scale,
      scratch_scale_inv, out_alpha);
  if (err != cudaSuccess) return err;

  const uint32_t num_blocks = K >> 4;
  const uint32_t M_pad = ((M + 127u) / 128u) * 128u;
  const uint32_t grid_x = (num_blocks + 255u) / 256u;
  if (M_pad > M) {
    const uint32_t grid_y = (M_pad <= 65535u) ? M_pad : 65535u;
    return launch_kernel_pdl(
        dim3(grid_x, grid_y), dim3(256u), stream, true,
        sm120_bf16_to_fp4_quant_kernel<true, true, true>,
        x, static_cast<const float*>(scratch_scale_inv), M, M_pad, K, out_fp4, out_sf);
  }
  const uint32_t grid_y = (M <= 65535u) ? M : 65535u;
  return launch_kernel_pdl(
      dim3(grid_x, grid_y), dim3(256u), stream, true,
      sm120_bf16_to_fp4_quant_kernel<false, true, true>,
      x, static_cast<const float*>(scratch_scale_inv), M, M, K, out_fp4, out_sf);
}

inline cudaError_t launch_fused_gate_up_swiglu_fp4(
    const uint8_t* act_fp4,
    const uint8_t* act_sf,
    const uint8_t* w_fp4,
    const uint8_t* w_sf,
    const float* alpha,
    const float* down_in_scale_inv,
    uint8_t* out_fp4,
    uint8_t* out_sf,
    uint32_t M,
    uint32_t N_OUT,
    uint32_t K,
    cudaStream_t stream) {
  const uint32_t grid_x = N_OUT / 32u;
  const bool use_bk512 = (M <= 16u) && (K % 512u == 0u);
  auto launch = [&]<uint32_t NT, uint32_t BK>() -> cudaError_t {
    constexpr auto fn = sm120_fused_gate_up_swiglu_fp4_v3_kernel<NT, BK, true>;
    ensure_max_shared_carveout<fn>(stream);
    return launch_kernel_pdl(
        dim3(grid_x), dim3(128), stream, true, fn,
        act_fp4, act_sf, w_fp4, w_sf, alpha, down_in_scale_inv,
        out_fp4, out_sf, M, N_OUT, K);
  };
  auto launch_m128 = [&]<uint32_t NT1>() -> cudaError_t {
    constexpr auto fn = sm120_fused_gate_up_swiglu_fp4_m128_kernel<NT1, true>;
    ensure_max_shared_carveout<fn>(stream);
    return launch_kernel_pdl(
        dim3(grid_x), dim3(128), stream, true, fn,
        act_fp4, act_sf, w_fp4, w_sf, alpha, down_in_scale_inv,
        out_fp4, out_sf, M, N_OUT, K);
  };
  if (M <= 8u) {
    return use_bk512 ? launch.template operator()<1, 512>() : launch.template operator()<1, 256>();
  } else if (M <= 16u) {
    return use_bk512 ? launch.template operator()<2, 512>() : launch.template operator()<2, 256>();
  } else if (M <= 32u) {
    return launch.template operator()<4, 256>();
  } else if (M <= 64u) {
    return launch.template operator()<8, 256>();
  } else if (M <= 96u) {
    return launch_m128.template operator()<4>();
  }
  return launch_m128.template operator()<8>();
}

inline cudaError_t launch_w4a4_gemm(
    const uint8_t* act_fp4,
    const uint8_t* act_sf,
    const uint8_t* w_fp4,
    const uint8_t* w_sf,
    const float* alpha,
    float* partials,
    int64_t partials_numel,
    bf16_t* out,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    int device_id,
    cudaStream_t stream) {
  const uint32_t grid_x = N / 64u;
  const bool use_bk512 = (M <= 16u) && (K % 512u == 0u);
  const uint32_t bk_val = use_bk512 ? 512u : 256u;
  const uint32_t sk = select_split_k(grid_x, K / bk_val, partials_numel, M, N, device_id);
  const uint32_t total_vec16 = (M * N) >> 4;
  const uint32_t red_tpb = (total_vec16 <= 2048u) ? 64u : 256u;
  const uint32_t red_grid = (total_vec16 + red_tpb - 1u) / red_tpb;

  auto launch = [&]<uint32_t NT, uint32_t BK, uint32_t SK>() -> cudaError_t {
    constexpr auto fn = sm120_swapab_splitk_gemm_v3_kernel<NT, BK, SK, true>;
    ensure_max_shared_carveout<fn>(stream);
    if constexpr (SK == 1) {
      return launch_kernel_pdl(
          dim3(grid_x, 1), dim3(128), stream, true, fn,
          act_fp4, act_sf, w_fp4, w_sf, alpha,
          static_cast<float*>(nullptr), out, M, N, K);
    } else {
      cudaError_t err = launch_kernel_pdl(
          dim3(grid_x, SK), dim3(128), stream, true, fn,
          act_fp4, act_sf, w_fp4, w_sf, alpha,
          partials, static_cast<bf16_t*>(nullptr), M, N, K);
      if (err != cudaSuccess) return err;
      return launch_kernel_pdl(
          dim3(red_grid), dim3(red_tpb), stream, true,
          sm120_splitk_reduce_bf16_kernel<SK, true>,
          static_cast<const float*>(partials), alpha, out, M, N);
    }
  };
  auto launch_m128 = [&]<uint32_t NT1, uint32_t SK>() -> cudaError_t {
    constexpr auto fn = sm120_swapab_splitk_gemm_m128_kernel<NT1, SK, true>;
    ensure_max_shared_carveout<fn>(stream);
    if constexpr (SK == 1) {
      return launch_kernel_pdl(
          dim3(grid_x, 1), dim3(128), stream, true, fn,
          act_fp4, act_sf, w_fp4, w_sf, alpha,
          static_cast<float*>(nullptr), out, M, N, K);
    } else {
      cudaError_t err = launch_kernel_pdl(
          dim3(grid_x, SK), dim3(128), stream, true, fn,
          act_fp4, act_sf, w_fp4, w_sf, alpha,
          partials, static_cast<bf16_t*>(nullptr), M, N, K);
      if (err != cudaSuccess) return err;
      return launch_kernel_pdl(
          dim3(red_grid), dim3(red_tpb), stream, true,
          sm120_splitk_reduce_bf16_kernel<SK, true>,
          static_cast<const float*>(partials), alpha, out, M, N);
    }
  };
  auto dispatch_nt_bk = [&]<uint32_t NT, uint32_t BK>() -> cudaError_t {
    if (sk == 4u)      return launch.template operator()<NT, BK, 4>();
    else if (sk == 3u) return launch.template operator()<NT, BK, 3>();
    else if (sk == 2u) return launch.template operator()<NT, BK, 2>();
    else               return launch.template operator()<NT, BK, 1>();
  };
  auto dispatch_m128 = [&]<uint32_t NT1>() -> cudaError_t {
    if (sk == 4u)      return launch_m128.template operator()<NT1, 4>();
    else if (sk == 3u) return launch_m128.template operator()<NT1, 3>();
    else if (sk == 2u) return launch_m128.template operator()<NT1, 2>();
    else               return launch_m128.template operator()<NT1, 1>();
  };
  if (M <= 8u) {
    return use_bk512 ? dispatch_nt_bk.template operator()<1, 512>()
                     : dispatch_nt_bk.template operator()<1, 256>();
  } else if (M <= 16u) {
    return use_bk512 ? dispatch_nt_bk.template operator()<2, 512>()
                     : dispatch_nt_bk.template operator()<2, 256>();
  } else if (M <= 32u) {
    return dispatch_nt_bk.template operator()<4, 256>();
  } else if (M <= 64u) {
    return dispatch_nt_bk.template operator()<8, 256>();
  } else if (M <= 96u) {
    return dispatch_m128.template operator()<4>();
  }
  return dispatch_m128.template operator()<8>();
}

inline cudaError_t launch_w4a4_gemm_res(
    const uint8_t* act_fp4,
    const uint8_t* act_sf,
    const uint8_t* w_fp4,
    const uint8_t* w_sf,
    const float* alpha,
    const bf16_t* residual,
    float* partials,
    int64_t partials_numel,
    bf16_t* out,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    int device_id,
    cudaStream_t stream) {
  const uint32_t grid_x = N / 64u;
  const bool use_bk512 = (M <= 16u) && (K % 512u == 0u);
  const uint32_t bk_val = use_bk512 ? 512u : 256u;
  const uint32_t sk = select_split_k(grid_x, K / bk_val, partials_numel, M, N, device_id);
  const uint32_t total_vec16 = (M * N) >> 4;
  const uint32_t red_tpb = (total_vec16 <= 2048u) ? 64u : 256u;
  const uint32_t red_grid = (total_vec16 + red_tpb - 1u) / red_tpb;

  auto launch = [&]<uint32_t NT, uint32_t BK, uint32_t SK>() -> cudaError_t {
    constexpr auto fn = sm120_swapab_splitk_gemm_v3_kernel<NT, BK, SK, true>;
    ensure_max_shared_carveout<fn>(stream);
    cudaError_t err = launch_kernel_pdl(
        dim3(grid_x, SK), dim3(128), stream, true, fn,
        act_fp4, act_sf, w_fp4, w_sf, alpha,
        partials, static_cast<bf16_t*>(nullptr), M, N, K);
    if (err != cudaSuccess) return err;
    return launch_kernel_pdl(
        dim3(red_grid), dim3(red_tpb), stream, true,
        sm120_splitk_reduce_res_bf16_kernel<SK, true>,
        static_cast<const float*>(partials), alpha, residual, out, M, N);
  };
  auto launch_m128 = [&]<uint32_t NT1, uint32_t SK>() -> cudaError_t {
    constexpr auto fn = sm120_swapab_splitk_gemm_m128_kernel<NT1, SK, true>;
    ensure_max_shared_carveout<fn>(stream);
    cudaError_t err = launch_kernel_pdl(
        dim3(grid_x, SK), dim3(128), stream, true, fn,
        act_fp4, act_sf, w_fp4, w_sf, alpha,
        partials, static_cast<bf16_t*>(nullptr), M, N, K);
    if (err != cudaSuccess) return err;
    return launch_kernel_pdl(
        dim3(red_grid), dim3(red_tpb), stream, true,
        sm120_splitk_reduce_res_bf16_kernel<SK, true>,
        static_cast<const float*>(partials), alpha, residual, out, M, N);
  };
  auto dispatch_nt_bk = [&]<uint32_t NT, uint32_t BK>() -> cudaError_t {
    if (sk == 4u)      return launch.template operator()<NT, BK, 4>();
    else if (sk == 3u) return launch.template operator()<NT, BK, 3>();
    else if (sk == 2u) return launch.template operator()<NT, BK, 2>();
    else               return launch.template operator()<NT, BK, 1>();
  };
  auto dispatch_m128 = [&]<uint32_t NT1>() -> cudaError_t {
    if (sk == 4u)      return launch_m128.template operator()<NT1, 4>();
    else if (sk == 3u) return launch_m128.template operator()<NT1, 3>();
    else if (sk == 2u) return launch_m128.template operator()<NT1, 2>();
    else               return launch_m128.template operator()<NT1, 1>();
  };
  if (M <= 8u) {
    return use_bk512 ? dispatch_nt_bk.template operator()<1, 512>()
                     : dispatch_nt_bk.template operator()<1, 256>();
  } else if (M <= 16u) {
    return use_bk512 ? dispatch_nt_bk.template operator()<2, 512>()
                     : dispatch_nt_bk.template operator()<2, 256>();
  } else if (M <= 32u) {
    return dispatch_nt_bk.template operator()<4, 256>();
  } else if (M <= 64u) {
    return dispatch_nt_bk.template operator()<8, 256>();
  } else if (M <= 96u) {
    return dispatch_m128.template operator()<4>();
  }
  return dispatch_m128.template operator()<8>();
}

inline cudaError_t launch_w4a4_gemm_postnorm_res(
    const uint8_t* act_fp4,
    const uint8_t* act_sf,
    const uint8_t* w_fp4,
    const uint8_t* w_sf,
    const float* alpha,
    const bf16_t* norm_w,
    const bf16_t* residual,
    float eps,
    float* partials,
    int64_t partials_numel,
    bf16_t* out,
    uint32_t M,
    uint32_t H,
    uint32_t K,
    int device_id,
    cudaStream_t stream) {
  const uint32_t grid_x = H / 64u;
  const bool use_bk512 = (M <= 16u) && (K % 512u == 0u);
  const uint32_t bk_val = use_bk512 ? 512u : 256u;
  const uint32_t sk = select_split_k(grid_x, K / bk_val, partials_numel, M, H, device_id);
  const bool use_split_h =
      (M <= 8u) && (H >= 4096u) && ((H & 255u) == 0u) && (sk >= 2u) && (out != residual) &&
      (partials_numel >= static_cast<int64_t>(sk) * M * H + static_cast<int64_t>(M) * 4);

  auto launch_epilogue = [&]<uint32_t SK>() -> cudaError_t {
    if (use_split_h) {
      float* chunk_sumsq = partials + static_cast<size_t>(SK) * M * H;
      cudaError_t err = launch_kernel_pdl(
          dim3(4u, M), dim3(128), stream, true,
          sm120_splitk_reduce_sumsq_stage1_kernel<SK, true>,
          static_cast<const float*>(partials), alpha, H, out, chunk_sumsq, M);
      if (err != cudaSuccess) return err;
      return launch_kernel_pdl(
          dim3(4u, M), dim3(128), stream, true,
          sm120_postnorm_res_stage2_kernel<true>,
          static_cast<const bf16_t*>(out), static_cast<const float*>(chunk_sumsq),
          norm_w, residual, eps, 1.0f / static_cast<float>(H), H, out);
    }
    return launch_kernel_pdl(
        dim3(M), dim3(512), stream, true,
        sm120_splitk_reduce_postnorm_res_kernel<SK, true>,
        static_cast<const float*>(partials), alpha, norm_w, residual,
        eps, 1.0f / static_cast<float>(H), H, out, M);
  };

  auto launch = [&]<uint32_t NT, uint32_t BK, uint32_t SK>() -> cudaError_t {
    constexpr auto fn = sm120_swapab_splitk_gemm_v3_kernel<NT, BK, SK, true>;
    ensure_max_shared_carveout<fn>(stream);
    cudaError_t err = launch_kernel_pdl(
        dim3(grid_x, SK), dim3(128), stream, true, fn,
        act_fp4, act_sf, w_fp4, w_sf, alpha,
        partials, static_cast<bf16_t*>(nullptr), M, H, K);
    if (err != cudaSuccess) return err;
    return launch_epilogue.template operator()<SK>();
  };
  auto launch_m128 = [&]<uint32_t NT1, uint32_t SK>() -> cudaError_t {
    constexpr auto fn = sm120_swapab_splitk_gemm_m128_kernel<NT1, SK, true>;
    ensure_max_shared_carveout<fn>(stream);
    cudaError_t err = launch_kernel_pdl(
        dim3(grid_x, SK), dim3(128), stream, true, fn,
        act_fp4, act_sf, w_fp4, w_sf, alpha,
        partials, static_cast<bf16_t*>(nullptr), M, H, K);
    if (err != cudaSuccess) return err;
    return launch_epilogue.template operator()<SK>();
  };
  auto dispatch_nt_bk = [&]<uint32_t NT, uint32_t BK>() -> cudaError_t {
    if (sk == 4u)      return launch.template operator()<NT, BK, 4>();
    else if (sk == 3u) return launch.template operator()<NT, BK, 3>();
    else if (sk == 2u) return launch.template operator()<NT, BK, 2>();
    else               return launch.template operator()<NT, BK, 1>();
  };
  auto dispatch_m128 = [&]<uint32_t NT1>() -> cudaError_t {
    if (sk == 4u)      return launch_m128.template operator()<NT1, 4>();
    else if (sk == 3u) return launch_m128.template operator()<NT1, 3>();
    else if (sk == 2u) return launch_m128.template operator()<NT1, 2>();
    else               return launch_m128.template operator()<NT1, 1>();
  };
  if (M <= 8u) {
    return use_bk512 ? dispatch_nt_bk.template operator()<1, 512>()
                     : dispatch_nt_bk.template operator()<1, 256>();
  } else if (M <= 16u) {
    return use_bk512 ? dispatch_nt_bk.template operator()<2, 512>()
                     : dispatch_nt_bk.template operator()<2, 256>();
  } else if (M <= 32u) {
    return dispatch_nt_bk.template operator()<4, 256>();
  } else if (M <= 64u) {
    return dispatch_nt_bk.template operator()<8, 256>();
  } else if (M <= 96u) {
    return dispatch_m128.template operator()<4>();
  }
  return dispatch_m128.template operator()<8>();
}

template <bool EMIT_FP4>
inline cudaError_t launch_w4a4_gemm_postnorm_res_next_prenorm_impl(
    const uint8_t* act_fp4,
    const uint8_t* act_sf,
    const uint8_t* w_fp4,
    const uint8_t* w_sf,
    const float* alpha,
    const bf16_t* post_norm_w,
    const bf16_t* residual,
    float post_eps,
    const bf16_t* next_norm_w,
    float next_eps,
    const float* next_scale_inv,
    float* partials,
    int64_t partials_numel,
    bf16_t* residual_out,
    bf16_t* next_norm_out,
    uint8_t* next_fp4_out,
    uint8_t* next_sf_out,
    uint32_t M,
    uint32_t H,
    uint32_t K,
    int device_id,
    cudaStream_t stream) {
  const uint32_t grid_x = H / 64u;
  const bool use_bk512 = (M <= 16u) && (K % 512u == 0u);
  const uint32_t bk_val = use_bk512 ? 512u : 256u;
  const uint32_t sk = select_split_k(grid_x, K / bk_val, partials_numel, M, H, device_id);

  const uint32_t red_grid = EMIT_FP4 ? 128u : M;

  auto launch = [&]<uint32_t NT, uint32_t BK, uint32_t SK>() -> cudaError_t {
    constexpr auto fn = sm120_swapab_splitk_gemm_v3_kernel<NT, BK, SK, true>;
    ensure_max_shared_carveout<fn>(stream);
    cudaError_t err = launch_kernel_pdl(
        dim3(grid_x, SK), dim3(128), stream, true, fn,
        act_fp4, act_sf, w_fp4, w_sf, alpha,
        partials, static_cast<bf16_t*>(nullptr), M, H, K);
    if (err != cudaSuccess) return err;
    return launch_kernel_pdl(
        dim3(red_grid), dim3(512), stream, true,
        sm120_splitk_reduce_postnorm_res_next_prenorm_kernel<SK, EMIT_FP4, true>,
        static_cast<const float*>(partials), alpha, post_norm_w, residual, post_eps,
        next_norm_w, next_eps, next_scale_inv, 1.0f / static_cast<float>(H), H,
        residual_out, next_norm_out, next_fp4_out, next_sf_out, M);
  };
  auto launch_m128 = [&]<uint32_t NT1, uint32_t SK>() -> cudaError_t {
    constexpr auto fn = sm120_swapab_splitk_gemm_m128_kernel<NT1, SK, true>;
    ensure_max_shared_carveout<fn>(stream);
    cudaError_t err = launch_kernel_pdl(
        dim3(grid_x, SK), dim3(128), stream, true, fn,
        act_fp4, act_sf, w_fp4, w_sf, alpha,
        partials, static_cast<bf16_t*>(nullptr), M, H, K);
    if (err != cudaSuccess) return err;
    return launch_kernel_pdl(
        dim3(red_grid), dim3(512), stream, true,
        sm120_splitk_reduce_postnorm_res_next_prenorm_kernel<SK, EMIT_FP4, true>,
        static_cast<const float*>(partials), alpha, post_norm_w, residual, post_eps,
        next_norm_w, next_eps, next_scale_inv, 1.0f / static_cast<float>(H), H,
        residual_out, next_norm_out, next_fp4_out, next_sf_out, M);
  };
  auto dispatch_nt_bk = [&]<uint32_t NT, uint32_t BK>() -> cudaError_t {
    if (sk == 4u)      return launch.template operator()<NT, BK, 4>();
    else if (sk == 3u) return launch.template operator()<NT, BK, 3>();
    else if (sk == 2u) return launch.template operator()<NT, BK, 2>();
    else               return launch.template operator()<NT, BK, 1>();
  };
  auto dispatch_m128 = [&]<uint32_t NT1>() -> cudaError_t {
    if (sk == 4u)      return launch_m128.template operator()<NT1, 4>();
    else if (sk == 3u) return launch_m128.template operator()<NT1, 3>();
    else if (sk == 2u) return launch_m128.template operator()<NT1, 2>();
    else               return launch_m128.template operator()<NT1, 1>();
  };
  if (M <= 8u) {
    return use_bk512 ? dispatch_nt_bk.template operator()<1, 512>()
                     : dispatch_nt_bk.template operator()<1, 256>();
  } else if (M <= 16u) {
    return use_bk512 ? dispatch_nt_bk.template operator()<2, 512>()
                     : dispatch_nt_bk.template operator()<2, 256>();
  } else if (M <= 32u) {
    return dispatch_nt_bk.template operator()<4, 256>();
  } else if (M <= 64u) {
    return dispatch_nt_bk.template operator()<8, 256>();
  } else if (M <= 96u) {
    return dispatch_m128.template operator()<4>();
  }
  return dispatch_m128.template operator()<8>();
}

inline cudaError_t launch_w4a4_gemm_postnorm_res_next_prenorm(
    const uint8_t* act_fp4,
    const uint8_t* act_sf,
    const uint8_t* w_fp4,
    const uint8_t* w_sf,
    const float* alpha,
    const bf16_t* post_norm_w,
    const bf16_t* residual,
    float post_eps,
    const bf16_t* next_norm_w,
    float next_eps,
    float* partials,
    int64_t partials_numel,
    bf16_t* residual_out,
    bf16_t* next_norm_out,
    uint32_t M,
    uint32_t H,
    uint32_t K,
    int device_id,
    cudaStream_t stream) {
  return launch_w4a4_gemm_postnorm_res_next_prenorm_impl<false>(
      act_fp4, act_sf, w_fp4, w_sf, alpha, post_norm_w, residual, post_eps,
      next_norm_w, next_eps, static_cast<const float*>(nullptr),
      partials, partials_numel, residual_out, next_norm_out,
      static_cast<uint8_t*>(nullptr), static_cast<uint8_t*>(nullptr),
      M, H, K, device_id, stream);
}

inline cudaError_t launch_w4a4_gemm_postnorm_res_next_prenorm_fp4(
    const uint8_t* act_fp4,
    const uint8_t* act_sf,
    const uint8_t* w_fp4,
    const uint8_t* w_sf,
    const float* alpha,
    const bf16_t* post_norm_w,
    const bf16_t* residual,
    float post_eps,
    const bf16_t* next_norm_w,
    float next_eps,
    const float* next_scale_inv,
    float* partials,
    int64_t partials_numel,
    bf16_t* residual_out,
    uint8_t* next_fp4_out,
    uint8_t* next_sf_out,
    uint32_t M,
    uint32_t H,
    uint32_t K,
    int device_id,
    cudaStream_t stream) {
  return launch_w4a4_gemm_postnorm_res_next_prenorm_impl<true>(
      act_fp4, act_sf, w_fp4, w_sf, alpha, post_norm_w, residual, post_eps,
      next_norm_w, next_eps, next_scale_inv,
      partials, partials_numel, residual_out, static_cast<bf16_t*>(nullptr),
      next_fp4_out, next_sf_out,
      M, H, K, device_id, stream);
}

}  // namespace w4a4
}  // namespace blackwell_nvfp4
