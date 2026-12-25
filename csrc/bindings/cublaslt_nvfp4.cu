// CUDA 13.4+ Native cuBLASLt NVFP4 (M > 128 and Prefill) + Fused SwiGLU ->
// 128x4 Swizzled NVFP4 Quantization Kernel & PyTorch Bindings.
//
// Requires linking CUDA::cublasLt. Compiled WITHOUT --use_fast_math to keep
// SwiGLU activation quantization bit-exact across prefill and decode.

#include "../common/sm120_common.cuh"

#include <ATen/ATen.h>
#include <algorithm>
#include <atomic>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cublasLt.h>
#include <limits>
#include <map>
#include <mutex>
#include <torch/library.h>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace blackwell_turbo {
namespace {

// ============================================================================
// Device Kernel: swiglu_to_nvfp4_swizzled (Arbitrary M >= 1, I % 64 == 0)
//   Takes gate_up[M, 2 * I] (BF16, [gate | up]) -> SiLU(gate) * up ->
//   out_fp4[M, I / 2] (uint8, packed e2m1x2) +
//   out_sf[((M + 127) / 128) * 128, ((I / 16 + 3) / 4) * 4] (128x4 swizzled UE4M3).
//   Zeroes padded scale rows [M, M_pad) so callers can pass uninitialized tensors.
// ============================================================================
struct alignas(32) u32x8_t {
  uint4 lo;
  uint4 hi;
};

__device__ __forceinline__ uint64_t make_evict_first_policy() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  uint64_t policy;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(policy));
  return policy;
#else
  return 0ULL;
#endif
}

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

__device__ __forceinline__ u32x8_t ld_global_256b_evict_first(const void* ptr, uint64_t policy) {
  u32x8_t out;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) {
    const uint8_t* bp = reinterpret_cast<const uint8_t*>(ptr);
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;\n"
        : "=r"(out.lo.x), "=r"(out.lo.y), "=r"(out.lo.z), "=r"(out.lo.w)
        : "l"(bp), "l"(policy));
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;\n"
        : "=r"(out.hi.x), "=r"(out.hi.y), "=r"(out.hi.z), "=r"(out.hi.w)
        : "l"(bp + 16), "l"(policy));
    return out;
  }
#else
  (void)policy;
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
           "r"(v.hi.x), "r"(v.hi.y), "r"(v.hi.z), "r"(v.hi.w));
    return;
  }
#endif
  uint4* p = reinterpret_cast<uint4*>(ptr);
  p[0] = v.lo;
  p[1] = v.hi;
}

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

__device__ __forceinline__ float fast_sigmoid(float g) {
  float e;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(-g * 1.4426950408889634f));
  return rcp_approx(1.0f + e);
}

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

__device__ __forceinline__ uint32_t cvt_fp4x2_u32(float hi, float lo) {
  uint32_t d;
  asm volatile(
      "{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %1, %2; cvt.u32.u8 %0, t; }\n"
      : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}

__device__ __forceinline__ size_t sf_offset_128x4(
    uint32_t row, uint32_t group, uint32_t K_sf_pad) {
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

// Coalesced 4-byte store of 4 consecutive 128x4 swizzled scale bytes across a warp.
// Must be invoked unconditionally by all 32 lanes in a warp.
__device__ __forceinline__ void store_sf_128x4_coalesced4(
    uint8_t* __restrict__ out_sf,
    uint32_t row,
    uint32_t group,
    uint32_t num_blocks,
    uint32_t K_sf_pad,
    uint32_t sf_byte) {
  const uint32_t sf_pack2 = sf_byte | (__shfl_xor_sync(0xffffffffu, sf_byte, 1) << 8);
  const uint32_t sf_pack4 = sf_pack2 | (__shfl_xor_sync(0xffffffffu, sf_pack2, 2) << 16);
  if (group < num_blocks) {
    if ((group & 3u) == 0u && (group + 3u) < num_blocks &&
        ((reinterpret_cast<uintptr_t>(out_sf) & 3u) == 0u)) {
      *reinterpret_cast<uint32_t*>(out_sf + sf_offset_128x4(row, group, K_sf_pad)) = sf_pack4;
    } else if (((reinterpret_cast<uintptr_t>(out_sf) & 3u) != 0u) || ((group & ~3u) + 3u >= num_blocks)) {
      out_sf[sf_offset_128x4(row, group, K_sf_pad)] = static_cast<uint8_t>(sf_byte);
    }
  }
}

template <bool ZERO_PAD_ROWS, bool PDL>
__global__ __launch_bounds__(256) void sm120_swiglu_to_nvfp4_swizzled_kernel(
    const bf16_t* __restrict__ gate_up,
    const float* __restrict__ scale_inv_ptr,
    uint32_t M,
    uint32_t M_end,
    uint32_t I_dim,
    uint32_t K_sf_pad,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sf) {
  const uint32_t num_blocks = I_dim >> 4;
  const uint32_t blk = blockIdx.x * blockDim.x + threadIdx.x;
  const float scale_inv = __ldg(scale_inv_ptr);
  const uint64_t evict_policy = make_evict_first_policy();

  PDLWaitPrimary<PDL>();
  PDLTriggerSecondary<PDL>();

  // Only retire whole warps out of range so warp shuffles stay convergent.
  if ((blk & ~31u) >= num_blocks) return;

  const size_t row_stride_gu = static_cast<size_t>(I_dim) << 1;
  const size_t row_stride_fp4 = static_cast<size_t>(I_dim) >> 1;

  for (uint32_t m = blockIdx.y; m < M_end; m += gridDim.y) {
    if constexpr (ZERO_PAD_ROWS) {
      if (m >= M) {
        if (blk < num_blocks && (blk & 3u) == 0u &&
            ((reinterpret_cast<uintptr_t>(out_sf) & 3u) == 0u)) {
          *reinterpret_cast<uint32_t*>(out_sf + sf_offset_128x4(m, blk, K_sf_pad)) = 0u;
        } else if (blk < num_blocks && ((reinterpret_cast<uintptr_t>(out_sf) & 3u) != 0u)) {
          out_sf[sf_offset_128x4(m, blk, K_sf_pad)] = 0u;
        }
        continue;
      }
    }

    uint32_t sf_b = 0u;
    if (blk < num_blocks) {
      const bf16_t* row_ptr = gate_up + static_cast<size_t>(m) * row_stride_gu;
      const u32x8_t g_vec = ld_global_256b_evict_first(
          row_ptr + static_cast<size_t>(blk) * 16u, evict_policy);
      const u32x8_t u_vec = ld_global_256b_evict_first(
          row_ptr + static_cast<size_t>(I_dim) + static_cast<size_t>(blk) * 16u, evict_policy);

      const __nv_bfloat162* bg0 = reinterpret_cast<const __nv_bfloat162*>(&g_vec.lo);
      const __nv_bfloat162* bg1 = reinterpret_cast<const __nv_bfloat162*>(&g_vec.hi);
      const __nv_bfloat162* bu0 = reinterpret_cast<const __nv_bfloat162*>(&u_vec.lo);
      const __nv_bfloat162* bu1 = reinterpret_cast<const __nv_bfloat162*>(&u_vec.hi);

      float v[16];
      float amax = 0.0f;
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 fg0 = __bfloat1622float2(bg0[i]);
        const float2 fg1 = __bfloat1622float2(bg1[i]);
        const float2 fu0 = __bfloat1622float2(bu0[i]);
        const float2 fu1 = __bfloat1622float2(bu1[i]);

        const float y0 = fast_silu_mul(fg0.x, fu0.x);
        const float y1 = fast_silu_mul(fg0.y, fu0.y);
        const float y2 = fast_silu_mul(fg1.x, fu1.x);
        const float y3 = fast_silu_mul(fg1.y, fu1.y);

        v[2 * i]     = y0;
        v[2 * i + 1] = y1;
        v[8 + 2 * i] = y2;
        v[9 + 2 * i] = y3;

        amax = fmaxf(amax, fabsf(y0));
        amax = fmaxf(amax, fabsf(y1));
        amax = fmaxf(amax, fabsf(y2));
        amax = fmaxf(amax, fabsf(y3));
      }

      const float raw_sf = amax * (0.16666666666666666f * scale_inv);
      const __nv_fp8_e4m3 sf_fp8(raw_sf);
      const float sf_f32 = static_cast<float>(sf_fp8);
      const float q_mul = (sf_f32 > 0.0f) ? (scale_inv * rcp_approx(sf_f32)) : 0.0f;

      uint32_t pack0 = 0u, pack1 = 0u;
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        pack0 |= cvt_fp4x2_u32(v[2 * i + 1] * q_mul, v[2 * i] * q_mul) << (8 * i);
        pack1 |= cvt_fp4x2_u32(v[9 + 2 * i] * q_mul, v[8 + 2 * i] * q_mul) << (8 * i);
      }

      *reinterpret_cast<uint2*>(
          out_fp4 + static_cast<size_t>(m) * row_stride_fp4 + static_cast<size_t>(blk) * 8u) =
          make_uint2(pack0, pack1);
      sf_b = static_cast<uint32_t>(sf_fp8.__x);
    }
    store_sf_128x4_coalesced4(out_sf, m, blk, num_blocks, K_sf_pad, sf_b);
  }
}

// ============================================================================
// Prefill Fusion Kernels (Arbitrary M >= 1, H % 64 == 0, H <= 8192):
//   1. sm120_fused_postnorm_add_rmsnorm_fp4_quant_kernel:
//        x_norm = bf16(RMSNorm(x, post_norm_w, post_eps))
//        residual_out = bf16(residual + x_norm)
//        out_fp4, out_sf = NVFP4Quant(RMSNorm(residual_out, pre_norm_w, pre_eps), scale_inv)
//      Eliminates post_attn_norm BF16 HBM round-trip (52 layers * 770 MB = 40 GB at 29K).
//   2. sm120_fused_postnorm_add_kernel:
//        out = bf16(residual + bf16(RMSNorm(x, post_norm_w, post_eps)))
//   3. sm120_fused_postnorm_add_rmsnorm_amax_kernel (+ PDL stage2 + quant):
//        Fuses end-of-layer post_ffn_norm + residual + next-layer input_layernorm
//        + dynamic AMAX stage1 in 1 pass, writing next_norm in-place into x_inout
//        (zero extra [M, H] buffer), then PDL-quantizing straight to next qkv_gate FP4.
//   4. sm120_fused_sigmoid_mul_amax_kernel (+ PDL stage2 + quant):
//        Reads strided gate directly from qkvg (zero .contiguous() copy), computes
//        attn_out *= fast_sigmoid(gate) + block_amax in 1 pass, then PDL-quantizes
//        straight to o_proj FP4.
// ============================================================================
template <bool ZERO_PAD_ROWS, bool PDL>
__global__ __launch_bounds__(512) void sm120_fused_postnorm_add_rmsnorm_fp4_quant_kernel(
    const bf16_t* __restrict__ x,
    const bf16_t* __restrict__ post_norm_w,
    float post_eps,
    const bf16_t* __restrict__ residual,
    const bf16_t* __restrict__ pre_norm_w,
    float pre_eps,
    const float* __restrict__ scale_inv_ptr,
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

  u32x8_t pw_vec = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
  u32x8_t nw_vec = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
  const float scale_inv = __ldg(scale_inv_ptr);
  if (tid < num_blocks) {
    pw_vec = ld_global_256b(post_norm_w + tid * 16u);
    nw_vec = ld_global_256b(pre_norm_w + tid * 16u);
  }

  PDLWaitPrimary<PDL>();
  PDLTriggerSecondary<PDL>();

  for (uint32_t m = blockIdx.x; m < M_end; m += gridDim.x) {
    if constexpr (ZERO_PAD_ROWS) {
      if (m >= M) {
        if (tid < num_blocks && (tid & 3u) == 0u &&
            ((reinterpret_cast<uintptr_t>(out_sf) & 3u) == 0u)) {
          *reinterpret_cast<uint32_t*>(out_sf + sf_offset_128x4(m, tid, num_blocks)) = 0u;
        } else if (tid < num_blocks && ((reinterpret_cast<uintptr_t>(out_sf) & 3u) != 0u)) {
          out_sf[sf_offset_128x4(m, tid, num_blocks)] = 0u;
        }
        continue;
      }
    }

    float v[16];
    float sum_sq1 = 0.0f;
    if (tid < num_blocks) {
      const size_t row_off = static_cast<size_t>(m) * H + tid * 16u;
      const u32x8_t x_vec = ld_global_256b(x + row_off);
      const __nv_bfloat162* bx0 = reinterpret_cast<const __nv_bfloat162*>(&x_vec.lo);
      const __nv_bfloat162* bx1 = reinterpret_cast<const __nv_bfloat162*>(&x_vec.hi);
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f0 = __bfloat1622float2(bx0[i]);
        const float2 f1 = __bfloat1622float2(bx1[i]);
        v[2 * i]      = f0.x;
        v[2 * i + 1]  = f0.y;
        v[8 + 2 * i]  = f1.x;
        v[9 + 2 * i]  = f1.y;
        sum_sq1 += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
      }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      sum_sq1 += __shfl_xor_sync(0xffffffffu, sum_sq1, off);
    }
    if (lane == 0u) warp_sums[warp] = sum_sq1;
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
    const float inv_rms1 = warp_sums[0];

    float sum_sq2 = 0.0f;
    if (tid < num_blocks) {
      const size_t row_off = static_cast<size_t>(m) * H + tid * 16u;
      const u32x8_t r_vec = ld_global_256b(residual + row_off);
      const __nv_bfloat162* bpw0 = reinterpret_cast<const __nv_bfloat162*>(&pw_vec.lo);
      const __nv_bfloat162* bpw1 = reinterpret_cast<const __nv_bfloat162*>(&pw_vec.hi);
      const __nv_bfloat162* br0 = reinterpret_cast<const __nv_bfloat162*>(&r_vec.lo);
      const __nv_bfloat162* br1 = reinterpret_cast<const __nv_bfloat162*>(&r_vec.hi);

      u32x8_t ro_vec;
      __nv_bfloat162* bro0 = reinterpret_cast<__nv_bfloat162*>(&ro_vec.lo);
      __nv_bfloat162* bro1 = reinterpret_cast<__nv_bfloat162*>(&ro_vec.hi);
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 fw0 = __bfloat1622float2(bpw0[i]);
        const float2 fw1 = __bfloat1622float2(bpw1[i]);
        const float2 fr0 = __bfloat1622float2(br0[i]);
        const float2 fr1 = __bfloat1622float2(br1[i]);
        const __nv_bfloat162 n0 = __floats2bfloat162_rn(
            (v[2 * i] * inv_rms1) * fw0.x, (v[2 * i + 1] * inv_rms1) * fw0.y);
        const __nv_bfloat162 n1 = __floats2bfloat162_rn(
            (v[8 + 2 * i] * inv_rms1) * fw1.x, (v[9 + 2 * i] * inv_rms1) * fw1.y);
        const float2 fn0 = __bfloat1622float2(n0);
        const float2 fn1 = __bfloat1622float2(n1);
        const __nv_bfloat162 h0 = __floats2bfloat162_rn(fr0.x + fn0.x, fr0.y + fn0.y);
        const __nv_bfloat162 h1 = __floats2bfloat162_rn(fr1.x + fn1.x, fr1.y + fn1.y);
        bro0[i] = h0;
        bro1[i] = h1;
        const float2 fh0 = __bfloat1622float2(h0);
        const float2 fh1 = __bfloat1622float2(h1);
        v[2 * i]      = fh0.x;
        v[2 * i + 1]  = fh0.y;
        v[8 + 2 * i]  = fh1.x;
        v[9 + 2 * i]  = fh1.y;
        sum_sq2 += fh0.x * fh0.x + fh0.y * fh0.y + fh1.x * fh1.x + fh1.y * fh1.y;
      }
      st_global_256b(residual_out + row_off, ro_vec);
    }

    __syncthreads();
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
      if (lane == 0u) warp_sums[0] = rsqrtf(ws * inv_h + pre_eps);
    }
    __syncthreads();
    const float inv_rms2 = warp_sums[0];

    uint32_t sf_b = 0u;
    if (tid < num_blocks) {
      const __nv_bfloat162* bnw0 = reinterpret_cast<const __nv_bfloat162*>(&nw_vec.lo);
      const __nv_bfloat162* bnw1 = reinterpret_cast<const __nv_bfloat162*>(&nw_vec.hi);
      float amax = 0.0f;
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 fw0 = __bfloat1622float2(bnw0[i]);
        const float2 fw1 = __bfloat1622float2(bnw1[i]);
        v[2 * i]     = (v[2 * i] * inv_rms2) * fw0.x;
        v[2 * i + 1] = (v[2 * i + 1] * inv_rms2) * fw0.y;
        v[8 + 2 * i] = (v[8 + 2 * i] * inv_rms2) * fw1.x;
        v[9 + 2 * i] = (v[9 + 2 * i] * inv_rms2) * fw1.y;
        amax = fmaxf(amax, fabsf(v[2 * i]));
        amax = fmaxf(amax, fabsf(v[2 * i + 1]));
        amax = fmaxf(amax, fabsf(v[8 + 2 * i]));
        amax = fmaxf(amax, fabsf(v[9 + 2 * i]));
      }
      const float raw_sf = amax * (0.16666666666666666f * scale_inv);
      const __nv_fp8_e4m3 sf_fp8(raw_sf);
      const float sf_f32 = static_cast<float>(sf_fp8);
      const float q_mul = (sf_f32 > 0.0f) ? (scale_inv * rcp_approx(sf_f32)) : 0.0f;

      uint32_t pack0 = 0u, pack1 = 0u;
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        pack0 |= cvt_fp4x2_u32(v[2 * i + 1] * q_mul, v[2 * i] * q_mul) << (8 * i);
        pack1 |= cvt_fp4x2_u32(v[9 + 2 * i] * q_mul, v[8 + 2 * i] * q_mul) << (8 * i);
      }
      *reinterpret_cast<uint2*>(out_fp4 + static_cast<size_t>(m) * (H >> 1) + tid * 8u) =
          make_uint2(pack0, pack1);
      sf_b = static_cast<uint32_t>(sf_fp8.__x);
    }
    store_sf_128x4_coalesced4(out_sf, m, tid, num_blocks, num_blocks, sf_b);

    if (m + gridDim.x < M) {
      __syncthreads();
    }
  }
}

template <bool PDL>
__global__ __launch_bounds__(512) void sm120_fused_postnorm_add_kernel(
    const bf16_t* __restrict__ x,
    const bf16_t* __restrict__ post_norm_w,
    float post_eps,
    const bf16_t* __restrict__ residual,
    float inv_h,
    uint32_t M,
    uint32_t H,
    bf16_t* __restrict__ out) {
  const uint32_t num_blocks = H >> 4;
  __shared__ float warp_sums[16];
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;

  u32x8_t pw_vec = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
  if (tid < num_blocks) {
    pw_vec = ld_global_256b(post_norm_w + tid * 16u);
  }

  PDLWaitPrimary<PDL>();
  PDLTriggerSecondary<PDL>();

  for (uint32_t m = blockIdx.x; m < M; m += gridDim.x) {
    float v[16];
    float sum_sq = 0.0f;
    if (tid < num_blocks) {
      const size_t row_off = static_cast<size_t>(m) * H + tid * 16u;
      const u32x8_t x_vec = ld_global_256b(x + row_off);
      const __nv_bfloat162* bx0 = reinterpret_cast<const __nv_bfloat162*>(&x_vec.lo);
      const __nv_bfloat162* bx1 = reinterpret_cast<const __nv_bfloat162*>(&x_vec.hi);
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f0 = __bfloat1622float2(bx0[i]);
        const float2 f1 = __bfloat1622float2(bx1[i]);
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
      if (lane == 0u) warp_sums[0] = rsqrtf(ws * inv_h + post_eps);
    }
    __syncthreads();
    const float inv_rms = warp_sums[0];

    if (tid < num_blocks) {
      const size_t row_off = static_cast<size_t>(m) * H + tid * 16u;
      const u32x8_t r_vec = ld_global_256b(residual + row_off);
      const __nv_bfloat162* bpw0 = reinterpret_cast<const __nv_bfloat162*>(&pw_vec.lo);
      const __nv_bfloat162* bpw1 = reinterpret_cast<const __nv_bfloat162*>(&pw_vec.hi);
      const __nv_bfloat162* br0 = reinterpret_cast<const __nv_bfloat162*>(&r_vec.lo);
      const __nv_bfloat162* br1 = reinterpret_cast<const __nv_bfloat162*>(&r_vec.hi);
      u32x8_t o_vec;
      __nv_bfloat162* bo0 = reinterpret_cast<__nv_bfloat162*>(&o_vec.lo);
      __nv_bfloat162* bo1 = reinterpret_cast<__nv_bfloat162*>(&o_vec.hi);
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 fw0 = __bfloat1622float2(bpw0[i]);
        const float2 fw1 = __bfloat1622float2(bpw1[i]);
        const float2 fr0 = __bfloat1622float2(br0[i]);
        const float2 fr1 = __bfloat1622float2(br1[i]);
        const __nv_bfloat162 n0 = __floats2bfloat162_rn(
            (v[2 * i] * inv_rms) * fw0.x, (v[2 * i + 1] * inv_rms) * fw0.y);
        const __nv_bfloat162 n1 = __floats2bfloat162_rn(
            (v[8 + 2 * i] * inv_rms) * fw1.x, (v[9 + 2 * i] * inv_rms) * fw1.y);
        const float2 fn0 = __bfloat1622float2(n0);
        const float2 fn1 = __bfloat1622float2(n1);
        bo0[i] = __floats2bfloat162_rn(fr0.x + fn0.x, fr0.y + fn0.y);
        bo1[i] = __floats2bfloat162_rn(fr1.x + fn1.x, fr1.y + fn1.y);
      }
      st_global_256b(out + row_off, o_vec);
    }

    if (m + gridDim.x < M) {
      __syncthreads();
    }
  }
}

template <bool PDL>
__global__ __launch_bounds__(512) void sm120_fused_postnorm_add_rmsnorm_amax_kernel(
    bf16_t* __restrict__ x_inout,
    const bf16_t* __restrict__ post_norm_w,
    float post_eps,
    const bf16_t* __restrict__ residual,
    const bf16_t* __restrict__ next_norm_w,
    float next_eps,
    float inv_h,
    uint32_t M,
    uint32_t H,
    bf16_t* __restrict__ residual_out,
    float* __restrict__ block_amax) {
  const uint32_t num_blocks = H >> 4;
  __shared__ float warp_sums[16];
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;

  u32x8_t pw_vec = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
  u32x8_t nw_vec = {make_uint4(0u, 0u, 0u, 0u), make_uint4(0u, 0u, 0u, 0u)};
  if (tid < num_blocks) {
    pw_vec = ld_global_256b(post_norm_w + tid * 16u);
    nw_vec = ld_global_256b(next_norm_w + tid * 16u);
  }

  PDLWaitPrimary<PDL>();

  float thread_amax = 0.0f;
  for (uint32_t m = blockIdx.x; m < M; m += gridDim.x) {
    float v[16];
    float sum_sq1 = 0.0f;
    if (tid < num_blocks) {
      const size_t row_off = static_cast<size_t>(m) * H + tid * 16u;
      const u32x8_t x_vec = ld_global_256b(x_inout + row_off);
      const __nv_bfloat162* bx0 = reinterpret_cast<const __nv_bfloat162*>(&x_vec.lo);
      const __nv_bfloat162* bx1 = reinterpret_cast<const __nv_bfloat162*>(&x_vec.hi);
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f0 = __bfloat1622float2(bx0[i]);
        const float2 f1 = __bfloat1622float2(bx1[i]);
        v[2 * i]      = f0.x;
        v[2 * i + 1]  = f0.y;
        v[8 + 2 * i]  = f1.x;
        v[9 + 2 * i]  = f1.y;
        sum_sq1 += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
      }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      sum_sq1 += __shfl_xor_sync(0xffffffffu, sum_sq1, off);
    }
    if (lane == 0u) warp_sums[warp] = sum_sq1;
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
    const float inv_rms1 = warp_sums[0];

    float sum_sq2 = 0.0f;
    if (tid < num_blocks) {
      const size_t row_off = static_cast<size_t>(m) * H + tid * 16u;
      const u32x8_t r_vec = ld_global_256b(residual + row_off);
      const __nv_bfloat162* bpw0 = reinterpret_cast<const __nv_bfloat162*>(&pw_vec.lo);
      const __nv_bfloat162* bpw1 = reinterpret_cast<const __nv_bfloat162*>(&pw_vec.hi);
      const __nv_bfloat162* br0 = reinterpret_cast<const __nv_bfloat162*>(&r_vec.lo);
      const __nv_bfloat162* br1 = reinterpret_cast<const __nv_bfloat162*>(&r_vec.hi);
      u32x8_t ro_vec;
      __nv_bfloat162* bro0 = reinterpret_cast<__nv_bfloat162*>(&ro_vec.lo);
      __nv_bfloat162* bro1 = reinterpret_cast<__nv_bfloat162*>(&ro_vec.hi);
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 fw0 = __bfloat1622float2(bpw0[i]);
        const float2 fw1 = __bfloat1622float2(bpw1[i]);
        const float2 fr0 = __bfloat1622float2(br0[i]);
        const float2 fr1 = __bfloat1622float2(br1[i]);
        const __nv_bfloat162 n0 = __floats2bfloat162_rn(
            (v[2 * i] * inv_rms1) * fw0.x, (v[2 * i + 1] * inv_rms1) * fw0.y);
        const __nv_bfloat162 n1 = __floats2bfloat162_rn(
            (v[8 + 2 * i] * inv_rms1) * fw1.x, (v[9 + 2 * i] * inv_rms1) * fw1.y);
        const float2 fn0 = __bfloat1622float2(n0);
        const float2 fn1 = __bfloat1622float2(n1);
        const __nv_bfloat162 h0 = __floats2bfloat162_rn(fr0.x + fn0.x, fr0.y + fn0.y);
        const __nv_bfloat162 h1 = __floats2bfloat162_rn(fr1.x + fn1.x, fr1.y + fn1.y);
        bro0[i] = h0;
        bro1[i] = h1;
        const float2 fh0 = __bfloat1622float2(h0);
        const float2 fh1 = __bfloat1622float2(h1);
        v[2 * i]      = fh0.x;
        v[2 * i + 1]  = fh0.y;
        v[8 + 2 * i]  = fh1.x;
        v[9 + 2 * i]  = fh1.y;
        sum_sq2 += fh0.x * fh0.x + fh0.y * fh0.y + fh1.x * fh1.x + fh1.y * fh1.y;
      }
      st_global_256b(residual_out + row_off, ro_vec);
    }

    __syncthreads();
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
    const float inv_rms2 = warp_sums[0];

    if (tid < num_blocks) {
      const size_t row_off = static_cast<size_t>(m) * H + tid * 16u;
      const __nv_bfloat162* bnw0 = reinterpret_cast<const __nv_bfloat162*>(&nw_vec.lo);
      const __nv_bfloat162* bnw1 = reinterpret_cast<const __nv_bfloat162*>(&nw_vec.hi);
      u32x8_t no_vec;
      __nv_bfloat162* bno0 = reinterpret_cast<__nv_bfloat162*>(&no_vec.lo);
      __nv_bfloat162* bno1 = reinterpret_cast<__nv_bfloat162*>(&no_vec.hi);
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 fw0 = __bfloat1622float2(bnw0[i]);
        const float2 fw1 = __bfloat1622float2(bnw1[i]);
        const __nv_bfloat162 y0 = __floats2bfloat162_rn(
            (v[2 * i] * inv_rms2) * fw0.x, (v[2 * i + 1] * inv_rms2) * fw0.y);
        const __nv_bfloat162 y1 = __floats2bfloat162_rn(
            (v[8 + 2 * i] * inv_rms2) * fw1.x, (v[9 + 2 * i] * inv_rms2) * fw1.y);
        bno0[i] = y0;
        bno1[i] = y1;
        const float2 fy0 = __bfloat1622float2(y0);
        const float2 fy1 = __bfloat1622float2(y1);
        thread_amax = fmaxf_nan(thread_amax, fabsf(fy0.x));
        thread_amax = fmaxf_nan(thread_amax, fabsf(fy0.y));
        thread_amax = fmaxf_nan(thread_amax, fabsf(fy1.x));
        thread_amax = fmaxf_nan(thread_amax, fabsf(fy1.y));
      }
      st_global_256b(x_inout + row_off, no_vec);
    }

    if (m + gridDim.x < M) {
      __syncthreads();
    }
  }

  __syncthreads();
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    thread_amax = fmaxf_nan(thread_amax, __shfl_xor_sync(0xffffffffu, thread_amax, off));
  }
  if (lane == 0u) warp_sums[warp] = thread_amax;
  __syncthreads();
  if (warp == 0u) {
    float wm = (lane < 16u) ? warp_sums[lane] : 0.0f;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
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
__global__ __launch_bounds__(256) void sm120_fused_sigmoid_mul_amax_kernel(
    bf16_t* __restrict__ attn_out_inout,
    const bf16_t* __restrict__ gate,
    uint32_t M,
    uint32_t K,
    size_t gate_row_stride,
    float* __restrict__ block_amax) {
  __shared__ float warp_max[8];
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t vec16_per_row = K >> 4;
  const size_t total_vec16 = static_cast<size_t>(M) * static_cast<size_t>(vec16_per_row);
  const uint64_t evict_policy = make_evict_first_policy();

  PDLWaitPrimary<PDL>();

  float local_max = 0.0f;
  const size_t stride = static_cast<size_t>(gridDim.x) * 256u;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * 256u + tid;
       idx < total_vec16;
       idx += stride) {
    const size_t row = idx / vec16_per_row;
    const size_t col16 = (idx % vec16_per_row) << 4;
    bf16_t* a_ptr = attn_out_inout + row * static_cast<size_t>(K) + col16;
    const bf16_t* g_ptr = gate + row * gate_row_stride + col16;

    const u32x8_t a_vec = ld_global_256b(a_ptr);
    const u32x8_t g_vec = ld_global_256b_evict_first(g_ptr, evict_policy);
    const __nv_bfloat162* ba0 = reinterpret_cast<const __nv_bfloat162*>(&a_vec.lo);
    const __nv_bfloat162* ba1 = reinterpret_cast<const __nv_bfloat162*>(&a_vec.hi);
    const __nv_bfloat162* bg0 = reinterpret_cast<const __nv_bfloat162*>(&g_vec.lo);
    const __nv_bfloat162* bg1 = reinterpret_cast<const __nv_bfloat162*>(&g_vec.hi);

    u32x8_t o_vec;
    __nv_bfloat162* bo0 = reinterpret_cast<__nv_bfloat162*>(&o_vec.lo);
    __nv_bfloat162* bo1 = reinterpret_cast<__nv_bfloat162*>(&o_vec.hi);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 fa0 = __bfloat1622float2(ba0[i]);
      const float2 fa1 = __bfloat1622float2(ba1[i]);
      const float2 fg0 = __bfloat1622float2(bg0[i]);
      const float2 fg1 = __bfloat1622float2(bg1[i]);
      const __nv_bfloat162 y0 = __floats2bfloat162_rn(
          fa0.x * fast_sigmoid(fg0.x), fa0.y * fast_sigmoid(fg0.y));
      const __nv_bfloat162 y1 = __floats2bfloat162_rn(
          fa1.x * fast_sigmoid(fg1.x), fa1.y * fast_sigmoid(fg1.y));
      bo0[i] = y0;
      bo1[i] = y1;
      const float2 fy0 = __bfloat1622float2(y0);
      const float2 fy1 = __bfloat1622float2(y1);
      local_max = fmaxf_nan(local_max, fabsf(fy0.x));
      local_max = fmaxf_nan(local_max, fabsf(fy0.y));
      local_max = fmaxf_nan(local_max, fabsf(fy1.x));
      local_max = fmaxf_nan(local_max, fabsf(fy1.y));
    }
    st_global_256b(a_ptr, o_vec);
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
      block_amax[blockIdx.x] = wm;
    }
  }
  __syncthreads();
  PDLTriggerSecondary<PDL>();
}

template <bool PDL>
__global__ __launch_bounds__(256) void sm120_prefill_absmax_stage2_scales_kernel(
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

template <bool ZERO_PAD_ROWS, bool PDL>
__global__ __launch_bounds__(256) void sm120_prefill_bf16_to_fp4_dyn_kernel(
    const bf16_t* __restrict__ x,
    const float* scale_inv_ptr,
    uint32_t M,
    uint32_t M_end,
    uint32_t K,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sf) {
  const uint32_t num_blocks = K >> 4;
  const uint32_t blk = blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t evict_policy = make_evict_first_policy();

  PDLWaitPrimary<PDL>();
  const float scale_inv = ld_global_coherent_f32(scale_inv_ptr);
  PDLTriggerSecondary<PDL>();

  if ((blk & ~31u) >= num_blocks) return;

  for (uint32_t m = blockIdx.y; m < M_end; m += gridDim.y) {
    if constexpr (ZERO_PAD_ROWS) {
      if (m >= M) {
        if (blk < num_blocks && (blk & 3u) == 0u &&
            ((reinterpret_cast<uintptr_t>(out_sf) & 3u) == 0u)) {
          *reinterpret_cast<uint32_t*>(out_sf + sf_offset_128x4(m, blk, num_blocks)) = 0u;
        } else if (blk < num_blocks && ((reinterpret_cast<uintptr_t>(out_sf) & 3u) != 0u)) {
          out_sf[sf_offset_128x4(m, blk, num_blocks)] = 0u;
        }
        continue;
      }
    }

    uint32_t sf_b = 0u;
    if (blk < num_blocks) {
      const u32x8_t x_vec = ld_global_256b_evict_first(
          x + static_cast<size_t>(m) * K + static_cast<size_t>(blk) * 16u, evict_policy);
      const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&x_vec.lo);
      const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&x_vec.hi);

      float v[16];
      float amax = 0.0f;
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f0 = __bfloat1622float2(b0[i]);
        const float2 f1 = __bfloat1622float2(b1[i]);
        v[2 * i]      = f0.x;
        v[2 * i + 1]  = f0.y;
        v[8 + 2 * i]  = f1.x;
        v[9 + 2 * i]  = f1.y;
        amax = fmaxf(amax, fabsf(f0.x));
        amax = fmaxf(amax, fabsf(f0.y));
        amax = fmaxf(amax, fabsf(f1.x));
        amax = fmaxf(amax, fabsf(f1.y));
      }

      const float raw_sf = amax * (0.16666666666666666f * scale_inv);
      const __nv_fp8_e4m3 sf_fp8(raw_sf);
      const float sf_f32 = static_cast<float>(sf_fp8);
      const float q_mul = (sf_f32 > 0.0f) ? (scale_inv * rcp_approx(sf_f32)) : 0.0f;

      uint32_t pack0 = 0u, pack1 = 0u;
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        pack0 |= cvt_fp4x2_u32(v[2 * i + 1] * q_mul, v[2 * i] * q_mul) << (8 * i);
        pack1 |= cvt_fp4x2_u32(v[9 + 2 * i] * q_mul, v[8 + 2 * i] * q_mul) << (8 * i);
      }

      *reinterpret_cast<uint2*>(
          out_fp4 + static_cast<size_t>(m) * (K >> 1) + static_cast<size_t>(blk) * 8u) =
          make_uint2(pack0, pack1);
      sf_b = static_cast<uint32_t>(sf_fp8.__x);
    }
    store_sf_128x4_coalesced4(out_sf, m, blk, num_blocks, num_blocks, sf_b);
  }
}

struct PrefillDynAmaxScratch {
  static constexpr uint32_t kMaxBlocks = 512u;
  float* block_amax = nullptr;
  float* scale_inv = nullptr;
};

std::mutex& prefill_dyn_amax_mutex() {
  static std::mutex mtx;
  return mtx;
}

std::map<std::pair<int, cudaStream_t>, PrefillDynAmaxScratch>& prefill_dyn_amax_map() {
  static std::map<std::pair<int, cudaStream_t>, PrefillDynAmaxScratch> m;
  return m;
}

PrefillDynAmaxScratch get_prefill_dyn_amax_scratch(int dev_idx, cudaStream_t stream) {
  using SKey = std::pair<int, cudaStream_t>;
  thread_local std::vector<std::pair<SKey, PrefillDynAmaxScratch>> tl_cache;
  const SKey key{dev_idx, stream};
  for (const auto& kv : tl_cache) {
    if (kv.first == key) return kv.second;
  }
  std::lock_guard<std::mutex> lock(prefill_dyn_amax_mutex());
  auto& gmap = prefill_dyn_amax_map();
  auto it = gmap.find(key);
  if (it != gmap.end()) {
    tl_cache.emplace_back(key, it->second);
    return it->second;
  }
  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  const bool capturing =
      (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess) &&
      (cap_status != cudaStreamCaptureStatusNone);
  TORCH_CHECK(
      !capturing,
      "blackwell_turbo prefill dynamic-AMAX scratch was not pre-allocated for this "
      "CUDA stream before graph capture. Call cublaslt_nvfp4_warmup(device_index) on "
      "the capture stream outside capture first.");
  const c10::cuda::CUDAGuard device_guard(dev_idx);
  float* ptr = nullptr;
  C10_CUDA_CHECK(cudaMalloc(&ptr, static_cast<size_t>(PrefillDynAmaxScratch::kMaxBlocks + 1u) * sizeof(float)));
  PrefillDynAmaxScratch sc{ptr, ptr + PrefillDynAmaxScratch::kMaxBlocks};
  auto inserted = gmap.emplace(key, sc);
  tl_cache.emplace_back(key, inserted.first->second);
  return inserted.first->second;
}

// ============================================================================
// Native CUDA 12.8+ / 13.4+ cuBLASLt NVFP4 Per-Device State + Heuristic Cache
// ============================================================================
#define BW_CUBLASLT_CHECK(expr)                                                                  \
  do {                                                                                           \
    const cublasStatus_t _st = (expr);                                                           \
    TORCH_CHECK(_st == CUBLAS_STATUS_SUCCESS, #expr, " failed with cublasStatus_t=", int(_st));  \
  } while (0)

struct ShapeKey {
  int64_t M;
  int64_t N;
  int64_t K;
  bool operator==(const ShapeKey& o) const {
    return M == o.M && N == o.N && K == o.K;
  }
};

struct ShapeKeyHash {
  size_t operator()(const ShapeKey& k) const {
    size_t h = std::hash<int64_t>{}(k.M);
    h ^= std::hash<int64_t>{}(k.N) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= std::hash<int64_t>{}(k.K) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
  }
};

using StreamKey = std::pair<int, cudaStream_t>;

struct CachedAlgo {
  cublasLtMatmulAlgo_t algo{};
  bool tuned = false;
};

inline bool cublaslt_autotune_enabled() {
  static const bool enabled = []() {
    const char* raw = std::getenv("BLACKWELL_TURBO_CUBLASLT_AUTOTUNE");
    if (raw == nullptr || raw[0] == '\0') return true;
    return !(raw[0] == '0' && raw[1] == '\0');
  }();
  return enabled;
}

inline bool cublaslt_autotune_log_enabled() {
  static const bool enabled = []() {
    const char* raw = std::getenv("BLACKWELL_TURBO_CUBLASLT_AUTOTUNE_LOG");
    return raw != nullptr && raw[0] == '1';
  }();
  return enabled;
}

inline int64_t cublaslt_m_autotune_bucket(int64_t M) {
  int64_t base = 64;
  if (M >= 12288) base = 16384;
  else if (M >= 4096) base = 4096;
  else if (M >= 1024) base = 1024;
  else if (M >= 256) base = 256;
  // Separate M % 16 == 0 from unaligned M so alignCD4 nvjet algos and general algos
  // each keep their own fastest verified candidate.
  const int64_t align_tag = ((M & 15) == 0) ? 0 : 1;
  return (base << 1) | align_tag;
}

struct ScopedCudaBuf {
  void* ptr = nullptr;
  ~ScopedCudaBuf() {
    if (ptr != nullptr) (void)cudaFree(ptr);
  }
};

inline size_t align_up_256(size_t n) {
  return (n + 255u) & ~static_cast<size_t>(255u);
}

struct CublasLtDeviceState {
  static constexpr size_t kWorkspaceBytes = 32ULL * 1024ULL * 1024ULL;
  cublasLtHandle_t handle = nullptr;
  float* d_beta_zero = nullptr;
  std::atomic<bool> initialized{false};
  std::atomic<bool> allow_null_c{true};
  std::atomic<bool> use_null_cdesc{false};
  std::atomic<bool> skip_c_memset{false};
  std::atomic<bool> null_c_probed{false};
  std::mutex probe_mtx;
  std::mutex algo_mtx;
  std::unordered_map<ShapeKey, CachedAlgo, ShapeKeyHash> algo_cache;
  std::unordered_map<ShapeKey, cublasLtMatmulAlgo_t, ShapeKeyHash> bucket_algo_cache;
};

struct CublasLtStreamWorkspace {
  void* ptr = nullptr;
  size_t bytes = 0;
};

std::mutex& cublaslt_ws_mutex() {
  static std::mutex mtx;
  return mtx;
}

std::map<StreamKey, CublasLtStreamWorkspace>& cublaslt_ws_map() {
  static std::map<StreamKey, CublasLtStreamWorkspace> m;
  return m;
}

CublasLtDeviceState& get_cublaslt_state(int dev_idx, cudaStream_t stream) {
  static CublasLtDeviceState states[16];
  static std::mutex init_mtx;
  TORCH_CHECK(dev_idx >= 0 && dev_idx < 16, "Unsupported CUDA device index: ", dev_idx);
  CublasLtDeviceState& st = states[dev_idx];
  if (st.initialized.load(std::memory_order_acquire)) {
    return st;
  }

  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  const bool capturing =
      (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess) &&
      (cap_status != cudaStreamCaptureStatusNone);
  TORCH_CHECK(
      !capturing,
      "blackwell_turbo cuBLASLt NVFP4 handle was not pre-initialized before CUDA graph "
      "capture. Call torch.ops.blackwell_turbo.cublaslt_nvfp4_warmup(device_index) outside "
      "capture first.");

  std::lock_guard<std::mutex> lock(init_mtx);
  if (!st.initialized.load(std::memory_order_relaxed)) {
    const c10::cuda::CUDAGuard device_guard(dev_idx);
    BW_CUBLASLT_CHECK(cublasLtCreate(&st.handle));
    C10_CUDA_CHECK(cudaMalloc(&st.d_beta_zero, sizeof(float)));
    C10_CUDA_CHECK(cudaMemset(st.d_beta_zero, 0, sizeof(float)));
    st.initialized.store(true, std::memory_order_release);
  }
  return st;
}

void* get_cublaslt_stream_workspace(int dev_idx, cudaStream_t stream) {
  thread_local std::vector<std::pair<StreamKey, void*>> tl_ws;
  const StreamKey key{dev_idx, stream};
  for (const auto& kv : tl_ws) {
    if (kv.first == key) {
      return kv.second;
    }
  }

  std::lock_guard<std::mutex> lock(cublaslt_ws_mutex());
  auto& gmap = cublaslt_ws_map();
  auto it = gmap.find(key);
  if (it != gmap.end()) {
    tl_ws.emplace_back(key, it->second.ptr);
    return it->second.ptr;
  }

  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  const bool capturing =
      (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess) &&
      (cap_status != cudaStreamCaptureStatusNone);
  TORCH_CHECK(
      !capturing,
      "blackwell_turbo cuBLASLt NVFP4 per-stream workspace was not pre-allocated for this "
      "CUDA stream before graph capture. Call torch.ops.blackwell_turbo.cublaslt_nvfp4_warmup"
      "(device_index) on the capture stream outside capture first.");

  const c10::cuda::CUDAGuard device_guard(dev_idx);
  CublasLtStreamWorkspace ws;
  ws.bytes = CublasLtDeviceState::kWorkspaceBytes;
  C10_CUDA_CHECK(cudaMalloc(&ws.ptr, ws.bytes));
  auto inserted = gmap.emplace(key, ws);
  tl_ws.emplace_back(key, inserted.first->second.ptr);
  return inserted.first->second.ptr;
}

struct ScopedMatmulDesc {
  cublasLtMatmulDesc_t desc = nullptr;
  ~ScopedMatmulDesc() {
    if (desc != nullptr) (void)cublasLtMatmulDescDestroy(desc);
  }
};

struct ScopedMatrixLayout {
  cublasLtMatrixLayout_t layout = nullptr;
  ~ScopedMatrixLayout() {
    if (layout != nullptr) (void)cublasLtMatrixLayoutDestroy(layout);
  }
};

struct ScopedPreference {
  cublasLtMatmulPreference_t pref = nullptr;
  ~ScopedPreference() {
    if (pref != nullptr) (void)cublasLtMatmulPreferenceDestroy(pref);
  }
};

// Probe once outside graph capture whether this cuBLASLt driver accepts:
//   1. C == nullptr with Cdesc (zero memset),
//   2. C == nullptr with Cdesc == nullptr (zero memset), or
//   3. C == out with *d_beta_zero == 0.0f WITHOUT cudaMemsetAsync (verified live across
//      3 representative shape classes on quiet-NaN-prefilled BF16 buffers so 0.0 * NaN
//      contamination is impossible across small dense, Split-K/lm_head, and prefill algos).
// Never sets skip_c_memset = true on the C == nullptr branches where st3 never ran.
void probe_cublaslt_null_c_support(
    int dev_idx, CublasLtDeviceState& state, void* stream_workspace, cudaStream_t stream) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
  if (state.null_c_probed.load(std::memory_order_acquire)) {
    return;
  }
  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
      cap_status != cudaStreamCaptureStatusNone) {
    return;
  }
  std::lock_guard<std::mutex> lock(state.probe_mtx);
  if (state.null_c_probed.load(std::memory_order_relaxed)) {
    return;
  }
  const c10::cuda::CUDAGuard device_guard(dev_idx);
  const auto u8_opts = at::TensorOptions().dtype(at::kByte).device(at::kCUDA, dev_idx);
  const auto f32_opts = at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, dev_idx);
  const auto bf16_opts = at::TensorOptions().dtype(at::kBFloat16).device(at::kCUDA, dev_idx);
  at::Tensor alpha = at::ones({1}, f32_opts);

  ScopedMatmulDesc op_desc;
  if (cublasLtMatmulDescCreate(&op_desc.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
    return;
  }
  cublasOperation_t transa = CUBLAS_OP_T;
  cublasOperation_t transb = CUBLAS_OP_N;
  cublasLtPointerMode_t ptr_mode = CUBLASLT_POINTER_MODE_DEVICE;
  cublasLtMatmulMatrixScale_t scale_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
  if (cublasLtMatmulDescSetAttribute(op_desc.desc, CUBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(op_desc.desc, CUBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(op_desc.desc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &ptr_mode, sizeof(ptr_mode)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(op_desc.desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scale_mode, sizeof(scale_mode)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(op_desc.desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scale_mode, sizeof(scale_mode)) != CUBLAS_STATUS_SUCCESS) {
    return;
  }

  ScopedPreference pref;
  if (cublasLtMatmulPreferenceCreate(&pref.pref) != CUBLAS_STATUS_SUCCESS) {
    return;
  }
  const size_t max_ws = CublasLtDeviceState::kWorkspaceBytes;
  (void)cublasLtMatmulPreferenceSetAttribute(
      pref.pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws));

  constexpr int64_t M = 128, N = 128, K = 128;
  at::Tensor w_fp4 = at::zeros({N, K / 2}, u8_opts);
  at::Tensor act_fp4 = at::zeros({M, K / 2}, u8_opts);
  at::Tensor w_sf = at::zeros({128, K / 16}, u8_opts);
  at::Tensor act_sf = at::zeros({128, K / 16}, u8_opts);
  at::Tensor out = at::full({M, N}, std::numeric_limits<float>::quiet_NaN(), bf16_opts);

  const void* a_scale_ptr = w_sf.data_ptr();
  const void* b_scale_ptr = act_sf.data_ptr();
  if (cublasLtMatmulDescSetAttribute(op_desc.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_scale_ptr, sizeof(a_scale_ptr)) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatmulDescSetAttribute(op_desc.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_scale_ptr, sizeof(b_scale_ptr)) != CUBLAS_STATUS_SUCCESS) {
    return;
  }

  ScopedMatrixLayout a_desc, b_desc, c_desc, d_desc;
  if (cublasLtMatrixLayoutCreate(&a_desc.layout, CUDA_R_4F_E2M1, K, N, K) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&b_desc.layout, CUDA_R_4F_E2M1, K, M, K) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&c_desc.layout, CUDA_R_16BF, N, M, N) != CUBLAS_STATUS_SUCCESS ||
      cublasLtMatrixLayoutCreate(&d_desc.layout, CUDA_R_16BF, N, M, N) != CUBLAS_STATUS_SUCCESS) {
    return;
  }

  cublasLtMatmulHeuristicResult_t heur{};
  int returned_results = 0;
  if (cublasLtMatmulAlgoGetHeuristic(
          state.handle, op_desc.desc, a_desc.layout, b_desc.layout, c_desc.layout, d_desc.layout,
          pref.pref, 1, &heur, &returned_results) != CUBLAS_STATUS_SUCCESS ||
      returned_results <= 0) {
    return;
  }

  cublasStatus_t st = cublasLtMatmul(
      state.handle, op_desc.desc, alpha.data_ptr<float>(),
      w_fp4.data_ptr(), a_desc.layout, act_fp4.data_ptr(), b_desc.layout,
      state.d_beta_zero, nullptr, c_desc.layout, out.data_ptr(), d_desc.layout,
      &heur.algo, stream_workspace, CublasLtDeviceState::kWorkspaceBytes, stream);
  if (st == CUBLAS_STATUS_SUCCESS) {
    state.use_null_cdesc.store(false, std::memory_order_release);
    state.allow_null_c.store(true, std::memory_order_release);
    state.skip_c_memset.store(false, std::memory_order_release);
  } else if (st == CUBLAS_STATUS_INVALID_VALUE || st == CUBLAS_STATUS_NOT_SUPPORTED) {
    cublasStatus_t st2 = cublasLtMatmul(
        state.handle, op_desc.desc, alpha.data_ptr<float>(),
        w_fp4.data_ptr(), a_desc.layout, act_fp4.data_ptr(), b_desc.layout,
        state.d_beta_zero, nullptr, nullptr, out.data_ptr(), d_desc.layout,
        &heur.algo, stream_workspace, CublasLtDeviceState::kWorkspaceBytes, stream);
    if (st2 == CUBLAS_STATUS_SUCCESS) {
      state.use_null_cdesc.store(true, std::memory_order_release);
      state.allow_null_c.store(true, std::memory_order_release);
      state.skip_c_memset.store(false, std::memory_order_release);
    } else {
      state.use_null_cdesc.store(false, std::memory_order_release);
      state.allow_null_c.store(false, std::memory_order_release);
      // Probe whether C == out with *d_beta_zero == 0.0f skips loading C (0 NaNs)
      // across all 3 representative cuBLASLt algorithm classes.
      constexpr int64_t kProbeShapes[3][3] = {
          {128, 128, 128},      // Small dense tile
          {64, 1024, 4096},     // Small-M / Split-K / lm_head class
          {512, 2048, 2048},    // Large prefill GEMM class
      };
      bool all_nan_free = true;
      for (int s_idx = 0; s_idx < 3 && all_nan_free; ++s_idx) {
        const int64_t pM = kProbeShapes[s_idx][0];
        const int64_t pN = kProbeShapes[s_idx][1];
        const int64_t pK = kProbeShapes[s_idx][2];
        const int64_t pM_pad = ((pM + 127) / 128) * 128;
        const int64_t pN_pad = ((pN + 127) / 128) * 128;
        const int64_t pK_sf_pad = (((pK / 16) + 3) / 4) * 4;

        at::Tensor pw_fp4 = at::zeros({pN, pK / 2}, u8_opts);
        at::Tensor pact_fp4 = at::zeros({pM, pK / 2}, u8_opts);
        at::Tensor pw_sf = at::zeros({pN_pad, pK_sf_pad}, u8_opts);
        at::Tensor pact_sf = at::zeros({pM_pad, pK_sf_pad}, u8_opts);
        at::Tensor pout = at::full({pM, pN}, std::numeric_limits<float>::quiet_NaN(), bf16_opts);

        const void* pa_scale = pw_sf.data_ptr();
        const void* pb_scale = pact_sf.data_ptr();
        if (cublasLtMatmulDescSetAttribute(op_desc.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &pa_scale, sizeof(pa_scale)) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescSetAttribute(op_desc.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &pb_scale, sizeof(pb_scale)) != CUBLAS_STATUS_SUCCESS) {
          all_nan_free = false;
          break;
        }

        ScopedMatrixLayout pa_desc, pb_desc, pc_desc, pd_desc;
        if (cublasLtMatrixLayoutCreate(&pa_desc.layout, CUDA_R_4F_E2M1, static_cast<uint64_t>(pK), static_cast<uint64_t>(pN), pK) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&pb_desc.layout, CUDA_R_4F_E2M1, static_cast<uint64_t>(pK), static_cast<uint64_t>(pM), pK) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&pc_desc.layout, CUDA_R_16BF, static_cast<uint64_t>(pN), static_cast<uint64_t>(pM), pN) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&pd_desc.layout, CUDA_R_16BF, static_cast<uint64_t>(pN), static_cast<uint64_t>(pM), pN) != CUBLAS_STATUS_SUCCESS) {
          all_nan_free = false;
          break;
        }

        cublasLtMatmulHeuristicResult_t p_heurs[4]{};
        int p_ret = 0;
        if (cublasLtMatmulAlgoGetHeuristic(
                state.handle, op_desc.desc, pa_desc.layout, pb_desc.layout, pc_desc.layout, pd_desc.layout,
                pref.pref, 4, p_heurs, &p_ret) != CUBLAS_STATUS_SUCCESS ||
            p_ret <= 0) {
          all_nan_free = false;
          break;
        }

        for (int hi = 0; hi < p_ret && all_nan_free; ++hi) {
          if (p_heurs[hi].state != CUBLAS_STATUS_SUCCESS ||
              p_heurs[hi].workspaceSize > CublasLtDeviceState::kWorkspaceBytes) {
            continue;
          }
          pout.fill_(std::numeric_limits<float>::quiet_NaN());
          cublasStatus_t st3 = cublasLtMatmul(
              state.handle, op_desc.desc, alpha.data_ptr<float>(),
              pw_fp4.data_ptr(), pa_desc.layout, pact_fp4.data_ptr(), pb_desc.layout,
              state.d_beta_zero, pout.data_ptr(), pc_desc.layout, pout.data_ptr(), pd_desc.layout,
              &p_heurs[hi].algo, stream_workspace, CublasLtDeviceState::kWorkspaceBytes, stream);
          if (st3 != CUBLAS_STATUS_SUCCESS || cudaStreamSynchronize(stream) != cudaSuccess) {
            all_nan_free = false;
            break;
          }

          at::Tensor host_out = pout.to(at::kCPU);
          const uint16_t* bits = reinterpret_cast<const uint16_t*>(host_out.data_ptr());
          const int64_t n_elems = host_out.numel();
          for (int64_t i = 0; i < n_elems; ++i) {
            if ((bits[i] & 0x7fffu) != 0u) {
              all_nan_free = false;
              break;
            }
          }
        }
      }
      state.skip_c_memset.store(all_nan_free, std::memory_order_release);
    }
  }
  state.null_c_probed.store(true, std::memory_order_release);
#else
  (void)dev_idx;
  (void)state;
  (void)stream_workspace;
  (void)stream;
#endif
}

void cublaslt_nvfp4_warmup_impl(int64_t device_index) {
  const int dev_idx =
      (device_index >= 0) ? static_cast<int>(device_index) : static_cast<int>(c10::cuda::current_device());
  const cudaStream_t cur_stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  const cudaStream_t def_stream = c10::cuda::getDefaultCUDAStream(dev_idx).stream();
  CublasLtDeviceState& state = get_cublaslt_state(dev_idx, cur_stream);
  void* cur_ws = get_cublaslt_stream_workspace(dev_idx, cur_stream);
  (void)get_prefill_dyn_amax_scratch(dev_idx, cur_stream);
  if (def_stream != cur_stream) {
    (void)get_cublaslt_stream_workspace(dev_idx, def_stream);
    (void)get_prefill_dyn_amax_scratch(dev_idx, def_stream);
  }
  probe_cublaslt_null_c_support(dev_idx, state, cur_ws, cur_stream);
}

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
inline int select_best_cublaslt_algo_from_heurs(
    CublasLtDeviceState& state,
    cublasLtMatmulDesc_t op_desc,
    cublasLtMatrixLayout_t a_desc,
    cublasLtMatrixLayout_t b_desc,
    cublasLtMatrixLayout_t c_desc,
    cublasLtMatrixLayout_t d_desc,
    const cublasLtMatmulHeuristicResult_t* heurs,
    int returned_results,
    const float* d_alpha,
    const void* d_w_fp4,
    const void* d_act_fp4,
    void* d_out,
    int64_t M,
    int64_t N,
    int64_t K,
    void* stream_workspace,
    cudaStream_t stream,
    int timed_reps) {
  int best_idx = 0;
  if (returned_results <= 1) return best_idx;
  const bool use_null_c = state.allow_null_c.load(std::memory_order_acquire);
  const bool null_cdesc = state.use_null_cdesc.load(std::memory_order_acquire);
  const bool need_memset = (!use_null_c) && (!state.skip_c_memset.load(std::memory_order_acquire));
  cudaEvent_t ev_start = nullptr;
  cudaEvent_t ev_stop = nullptr;
  if (cudaEventCreate(&ev_start) == cudaSuccess && cudaEventCreate(&ev_stop) == cudaSuccess) {
    float best_ms = std::numeric_limits<float>::infinity();
    float first_ms = 0.0f;
    for (int hi = 0; hi < returned_results; ++hi) {
      if (heurs[hi].state != CUBLAS_STATUS_SUCCESS ||
          heurs[hi].workspaceSize > CublasLtDeviceState::kWorkspaceBytes) {
        continue;
      }
      const void* c_ptr = use_null_c ? nullptr : d_out;
      cublasLtMatrixLayout_t c_lay = (use_null_c && null_cdesc) ? nullptr : c_desc;
      if (need_memset) {
        (void)cudaMemsetAsync(
            d_out, 0, static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(bf16_t), stream);
      }
      cublasStatus_t wst = cublasLtMatmul(
          state.handle, op_desc, d_alpha, d_w_fp4, a_desc, d_act_fp4, b_desc,
          state.d_beta_zero, c_ptr, c_lay, d_out, d_desc,
          &heurs[hi].algo, stream_workspace, CublasLtDeviceState::kWorkspaceBytes, stream);
      if (wst != CUBLAS_STATUS_SUCCESS) continue;
      (void)cudaEventRecord(ev_start, stream);
      bool ok = true;
      for (int rep = 0; rep < timed_reps; ++rep) {
        cublasStatus_t tst = cublasLtMatmul(
            state.handle, op_desc, d_alpha, d_w_fp4, a_desc, d_act_fp4, b_desc,
            state.d_beta_zero, c_ptr, c_lay, d_out, d_desc,
            &heurs[hi].algo, stream_workspace, CublasLtDeviceState::kWorkspaceBytes, stream);
        if (tst != CUBLAS_STATUS_SUCCESS) {
          ok = false;
          break;
        }
      }
      if (!ok) continue;
      (void)cudaEventRecord(ev_stop, stream);
      if (cudaEventSynchronize(ev_stop) != cudaSuccess) continue;
      float ms = 0.0f;
      if (cudaEventElapsedTime(&ms, ev_start, ev_stop) != cudaSuccess) continue;
      if (hi == 0) first_ms = ms;
      if (ms < best_ms) {
        best_ms = ms;
        best_idx = hi;
      }
    }
    if (cublaslt_autotune_log_enabled() && std::isfinite(best_ms) && first_ms > 0.0f) {
      std::fprintf(
          stderr,
          "[blackwell-turbo] cuBLASLt autotune (M=%lld, N=%lld, K=%lld): winner=%d/%d "
          "best=%.3f ms vs heur0=%.3f ms (%.2fx)\n",
          static_cast<long long>(M), static_cast<long long>(N), static_cast<long long>(K),
          best_idx, returned_results, best_ms / static_cast<float>(timed_reps),
          first_ms / static_cast<float>(timed_reps), first_ms / best_ms);
    }
  }
  if (ev_start != nullptr) (void)cudaEventDestroy(ev_start);
  if (ev_stop != nullptr) (void)cudaEventDestroy(ev_stop);
  return best_idx;
}
#endif

int64_t cublaslt_nvfp4_prewarm_shapes_impl(
    int64_t device_index,
    c10::ArrayRef<int64_t> ms,
    c10::ArrayRef<int64_t> ns,
    c10::ArrayRef<int64_t> ks) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
  TORCH_CHECK(ms.size() == ns.size() && ns.size() == ks.size(),
              "ms, ns, ks must have identical lengths");
  const int dev_idx =
      (device_index >= 0) ? static_cast<int>(device_index) : static_cast<int>(c10::cuda::current_device());
  const cudaStream_t cur_stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(cur_stream, &cap_status) == cudaSuccess &&
      cap_status != cudaStreamCaptureStatusNone) {
    return -1;
  }

  CublasLtDeviceState& state = get_cublaslt_state(dev_idx, cur_stream);
  void* cur_ws = get_cublaslt_stream_workspace(dev_idx, cur_stream);
  const cudaStream_t def_stream = c10::cuda::getDefaultCUDAStream(dev_idx).stream();
  if (def_stream != cur_stream) {
    (void)get_cublaslt_stream_workspace(dev_idx, def_stream);
  }
  probe_cublaslt_null_c_support(dev_idx, state, cur_ws, cur_stream);

  const c10::cuda::CUDAGuard device_guard(dev_idx);
  ScopedMatmulDesc op_desc;
  BW_CUBLASLT_CHECK(cublasLtMatmulDescCreate(&op_desc.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  cublasOperation_t transa = CUBLAS_OP_T;
  cublasOperation_t transb = CUBLAS_OP_N;
  cublasLtPointerMode_t ptr_mode = CUBLASLT_POINTER_MODE_DEVICE;
  cublasLtMatmulMatrixScale_t scale_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
  const void* aligned_scale_placeholder = cur_ws;
  BW_CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(
      op_desc.desc, CUBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa)));
  BW_CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(
      op_desc.desc, CUBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb)));
  BW_CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(
      op_desc.desc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &ptr_mode, sizeof(ptr_mode)));
  BW_CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(
      op_desc.desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scale_mode, sizeof(scale_mode)));
  BW_CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(
      op_desc.desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scale_mode, sizeof(scale_mode)));
  BW_CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(
      op_desc.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
      &aligned_scale_placeholder, sizeof(aligned_scale_placeholder)));
  BW_CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(
      op_desc.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
      &aligned_scale_placeholder, sizeof(aligned_scale_placeholder)));

  ScopedPreference pref;
  BW_CUBLASLT_CHECK(cublasLtMatmulPreferenceCreate(&pref.pref));
  const size_t max_ws = CublasLtDeviceState::kWorkspaceBytes;
  BW_CUBLASLT_CHECK(cublasLtMatmulPreferenceSetAttribute(
      pref.pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws)));

  // Boot-time autotuning: pre-tune missing (M_bucket, N, K) buckets once at startup using
  // a single scoped cudaMalloc/cudaFree buffer (0 bytes persistent VRAM) so live 29K/agents_89
  // requests never pay mid-request multi-algo GPU timing loops!
  if (cublaslt_autotune_enabled()) {
    struct TuneReq {
      int64_t probe_m;
      int64_t N;
      int64_t K;
      ShapeKey bkey;
    };
    std::vector<TuneReq> pending_buckets;
    auto maybe_enqueue_bucket = [&](int64_t probe_m, int64_t N, int64_t K) {
      if (probe_m < 64 || N < 16 || (N % 16 != 0) || K < 64 || (K % 64 != 0)) return;
      if (N >= 100000 && probe_m > 256) return;
      const ShapeKey bkey{cublaslt_m_autotune_bucket(probe_m), N, K};
      {
        std::lock_guard<std::mutex> lock(state.algo_mtx);
        if (state.bucket_algo_cache.find(bkey) != state.bucket_algo_cache.end()) return;
      }
      for (const auto& q : pending_buckets) {
        if (q.bkey == bkey) return;
      }
      pending_buckets.push_back(TuneReq{probe_m, N, K, bkey});
    };

    size_t free_vram = 0, total_vram = 0;
    const bool allow_16k_probe =
        (cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess) &&
        (free_vram >= (4ULL << 30));

    for (size_t i = 0; i < ms.size(); ++i) {
      const int64_t M = ms[i];
      const int64_t N = ns[i];
      const int64_t K = ks[i];
      if (M < 64 || N < 16 || (N % 16 != 0) || K < 64 || (K % 64 != 0)) continue;
      if (N < 100000) {
        // Pre-autotune ALL 5 coarse M buckets x {16B-aligned, unaligned} once per unique (N, K)
        // at boot so every runtime M >= 64 (29K, agents_89, c=16, target + draft) hits
        // bucket_algo_cache via O(1) CPU cublasLtMatmulAlgoCheck with ZERO live timing loops!
        maybe_enqueue_bucket(128, N, K);
        maybe_enqueue_bucket(129, N, K);
        maybe_enqueue_bucket(512, N, K);
        maybe_enqueue_bucket(513, N, K);
        maybe_enqueue_bucket(1024, N, K);
        maybe_enqueue_bucket(1025, N, K);
        maybe_enqueue_bucket(4096, N, K);
        maybe_enqueue_bucket(4097, N, K);
        if (allow_16k_probe) {
          maybe_enqueue_bucket(16384, N, K);
          maybe_enqueue_bucket(16385, N, K);
        }
      } else {
        maybe_enqueue_bucket(M, N, K);
        if ((M & 15) == 0 && M <= 255) {
          maybe_enqueue_bucket(M + 1, N, K);
        }
      }
    }

    if (!pending_buckets.empty()) {
      size_t max_w_bytes = 0, max_wsf_bytes = 0, max_act_bytes = 0, max_asf_bytes = 0, max_out_bytes = 0;
      for (const auto& q : pending_buckets) {
        const int64_t mp = ((q.probe_m + 127) / 128) * 128;
        const int64_t np = ((q.N + 127) / 128) * 128;
        const int64_t ksf = (((q.K / 16) + 3) / 4) * 4;
        max_w_bytes = std::max(max_w_bytes, static_cast<size_t>(q.N) * static_cast<size_t>(q.K / 2));
        max_wsf_bytes = std::max(max_wsf_bytes, static_cast<size_t>(np) * static_cast<size_t>(ksf));
        max_act_bytes = std::max(max_act_bytes, static_cast<size_t>(q.probe_m) * static_cast<size_t>(q.K / 2));
        max_asf_bytes = std::max(max_asf_bytes, static_cast<size_t>(mp) * static_cast<size_t>(ksf));
        max_out_bytes = std::max(max_out_bytes, static_cast<size_t>(q.probe_m) * static_cast<size_t>(q.N) * sizeof(bf16_t));
      }
      const size_t off_w = 0;
      const size_t off_wsf = align_up_256(off_w + max_w_bytes);
      const size_t off_act = align_up_256(off_wsf + max_wsf_bytes);
      const size_t off_asf = align_up_256(off_act + max_act_bytes);
      const size_t off_alpha = align_up_256(off_asf + max_asf_bytes);
      const size_t off_out = align_up_256(off_alpha + sizeof(float));
      const size_t total_bytes = align_up_256(off_out + max_out_bytes);

      ScopedCudaBuf tmp_buf;
      if (cudaMalloc(&tmp_buf.ptr, total_bytes) == cudaSuccess && tmp_buf.ptr != nullptr) {
        uint8_t* base = reinterpret_cast<uint8_t*>(tmp_buf.ptr);
        void* d_w = base + off_w;
        const void* d_wsf = base + off_wsf;
        void* d_act = base + off_act;
        const void* d_asf = base + off_asf;
        float* d_alpha = reinterpret_cast<float*>(base + off_alpha);
        void* d_out = base + off_out;
        (void)cudaMemsetAsync(base, 0, total_bytes, cur_stream);
        const float one_f = 1.0f;
        (void)cudaMemcpyAsync(d_alpha, &one_f, sizeof(float), cudaMemcpyHostToDevice, cur_stream);

        (void)cublasLtMatmulDescSetAttribute(
            op_desc.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_wsf, sizeof(d_wsf));
        (void)cublasLtMatmulDescSetAttribute(
            op_desc.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_asf, sizeof(d_asf));

        for (const auto& q : pending_buckets) {
          ScopedMatrixLayout a_desc, b_desc, c_desc, d_desc;
          if (cublasLtMatrixLayoutCreate(&a_desc.layout, CUDA_R_4F_E2M1, static_cast<uint64_t>(q.K), static_cast<uint64_t>(q.N), q.K) != CUBLAS_STATUS_SUCCESS ||
              cublasLtMatrixLayoutCreate(&b_desc.layout, CUDA_R_4F_E2M1, static_cast<uint64_t>(q.K), static_cast<uint64_t>(q.probe_m), q.K) != CUBLAS_STATUS_SUCCESS ||
              cublasLtMatrixLayoutCreate(&c_desc.layout, CUDA_R_16BF, static_cast<uint64_t>(q.N), static_cast<uint64_t>(q.probe_m), q.N) != CUBLAS_STATUS_SUCCESS ||
              cublasLtMatrixLayoutCreate(&d_desc.layout, CUDA_R_16BF, static_cast<uint64_t>(q.N), static_cast<uint64_t>(q.probe_m), q.N) != CUBLAS_STATUS_SUCCESS) {
            continue;
          }
          constexpr int kMaxHeur = 16;
          cublasLtMatmulHeuristicResult_t heurs[kMaxHeur]{};
          int returned_results = 0;
          if (cublasLtMatmulAlgoGetHeuristic(
                  state.handle, op_desc.desc, a_desc.layout, b_desc.layout, c_desc.layout, d_desc.layout,
                  pref.pref, kMaxHeur, heurs, &returned_results) != CUBLAS_STATUS_SUCCESS ||
              returned_results <= 0) {
            continue;
          }
          const int best_idx = select_best_cublaslt_algo_from_heurs(
              state, op_desc.desc, a_desc.layout, b_desc.layout, c_desc.layout, d_desc.layout,
              heurs, returned_results, d_alpha, d_w, d_act, d_out,
              q.probe_m, q.N, q.K, cur_ws, cur_stream,
              /*timed_reps=*/(q.probe_m >= 12288) ? 1 : 2);
          const cublasLtMatmulAlgo_t best_algo = heurs[best_idx].algo;
          std::lock_guard<std::mutex> lock(state.algo_mtx);
          state.bucket_algo_cache[q.bkey] = best_algo;
          state.algo_cache[ShapeKey{q.probe_m, q.N, q.K}] = CachedAlgo{best_algo, /*tuned=*/true};
        }
        (void)cudaStreamSynchronize(cur_stream);
        // Restore placeholder pointer before tmp_buf is freed by RAII.
        (void)cublasLtMatmulDescSetAttribute(
            op_desc.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
            &aligned_scale_placeholder, sizeof(aligned_scale_placeholder));
        (void)cublasLtMatmulDescSetAttribute(
            op_desc.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
            &aligned_scale_placeholder, sizeof(aligned_scale_placeholder));
      }
    }
  }

  int64_t ready = 0;
  for (size_t i = 0; i < ms.size(); ++i) {
    const int64_t M = ms[i];
    const int64_t N = ns[i];
    const int64_t K = ks[i];
    if (M < 1 || N < 16 || (N % 16 != 0) || K < 64 || (K % 64 != 0)) {
      continue;
    }
    const ShapeKey key{M, N, K};
    const ShapeKey bkey{cublaslt_m_autotune_bucket(M), N, K};
    cublasLtMatmulAlgo_t bucket_algo{};
    bool has_bucket = false;
    {
      std::lock_guard<std::mutex> lock(state.algo_mtx);
      auto it = state.algo_cache.find(key);
      if (it != state.algo_cache.end() && it->second.tuned) {
        ++ready;
        continue;
      }
      auto bit = state.bucket_algo_cache.find(bkey);
      if (bit != state.bucket_algo_cache.end()) {
        bucket_algo = bit->second;
        has_bucket = true;
      }
    }

    ScopedMatrixLayout a_desc, b_desc, c_desc, d_desc;
    if (cublasLtMatrixLayoutCreate(
            &a_desc.layout, CUDA_R_4F_E2M1, static_cast<uint64_t>(K), static_cast<uint64_t>(N), K) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(
            &b_desc.layout, CUDA_R_4F_E2M1, static_cast<uint64_t>(K), static_cast<uint64_t>(M), K) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(
            &c_desc.layout, CUDA_R_16BF, static_cast<uint64_t>(N), static_cast<uint64_t>(M), N) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(
            &d_desc.layout, CUDA_R_16BF, static_cast<uint64_t>(N), static_cast<uint64_t>(M), N) != CUBLAS_STATUS_SUCCESS) {
      continue;
    }

    if (has_bucket) {
      cublasLtMatmulHeuristicResult_t chk{};
      if (cublasLtMatmulAlgoCheck(
              state.handle, op_desc.desc, a_desc.layout, b_desc.layout, c_desc.layout, d_desc.layout,
              &bucket_algo, &chk) == CUBLAS_STATUS_SUCCESS &&
          chk.state == CUBLAS_STATUS_SUCCESS &&
          chk.workspaceSize <= CublasLtDeviceState::kWorkspaceBytes) {
        std::lock_guard<std::mutex> lock(state.algo_mtx);
        state.algo_cache[key] = CachedAlgo{bucket_algo, /*tuned=*/true};
        ++ready;
        continue;
      }
    }

    cublasLtMatmulHeuristicResult_t heur{};
    int returned_results = 0;
    const cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
        state.handle, op_desc.desc, a_desc.layout, b_desc.layout, c_desc.layout, d_desc.layout,
        pref.pref, 1, &heur, &returned_results);
    if (st == CUBLAS_STATUS_SUCCESS && returned_results > 0) {
      std::lock_guard<std::mutex> lock(state.algo_mtx);
      state.algo_cache.emplace(key, CachedAlgo{heur.algo, /*tuned=*/false});
      ++ready;
    }
  }
  return ready;
#else
  (void)device_index;
  (void)ms;
  (void)ns;
  (void)ks;
  return -1;
#endif
}

void cublaslt_nvfp4_gemm_cuda(
    const at::Tensor& act_fp4,
    const at::Tensor& act_sf,
    const at::Tensor& w_fp4,
    const at::Tensor& w_sf,
    const at::Tensor& alpha,
    at::Tensor& out) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
  TORCH_CHECK(act_fp4.dim() == 2 && w_fp4.dim() == 2 && out.dim() == 2,
              "act_fp4, w_fp4, out must be 2D");
  const int dev_idx = act_fp4.get_device();
  const c10::cuda::CUDAGuard device_guard(act_fp4.device());

  auto check_u8 = [&](const at::Tensor& t, const char* name) {
    TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.get_device() == dev_idx,
                name, " must be a contiguous CUDA tensor on device ", dev_idx);
    TORCH_CHECK(t.element_size() == 1, name, " must be an 8-bit tensor");
  };
  check_u8(act_fp4, "act_fp4");
  check_u8(act_sf, "act_sf");
  check_u8(w_fp4, "w_fp4");
  check_u8(w_sf, "w_sf");
  TORCH_CHECK(alpha.is_cuda() && alpha.is_contiguous() && alpha.get_device() == dev_idx &&
                  alpha.scalar_type() == at::kFloat && alpha.numel() == 1,
              "alpha must be a 1-element CUDA float32 tensor");
  TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.get_device() == dev_idx &&
                  out.scalar_type() == at::kBFloat16,
              "out must be a contiguous CUDA bfloat16 tensor");

  const int64_t M = act_fp4.size(0);
  const int64_t K = act_fp4.size(1) * 2;
  const int64_t N = w_fp4.size(0);
  TORCH_CHECK(M >= 1 && N >= 16 && (N % 16 == 0) && K >= 64 && (K % 64 == 0),
              "cublaslt_nvfp4_gemm requires M >= 1, N % 16 == 0, K % 64 == 0; got M=",
              M, ", N=", N, ", K=", K);
  TORCH_CHECK(w_fp4.size(1) == K / 2, "w_fp4 shape mismatch");
  TORCH_CHECK(out.size(0) == M && out.size(1) == N, "out shape must be [M, N]");

  const int64_t M_pad = ((M + 127) / 128) * 128;
  const int64_t N_pad = ((N + 127) / 128) * 128;
  const int64_t K_sf_pad = (((K / 16) + 3) / 4) * 4;
  TORCH_CHECK(act_sf.numel() >= M_pad * K_sf_pad,
              "act_sf too small for 128x4 swizzled layout: need >= ", M_pad * K_sf_pad);
  TORCH_CHECK(w_sf.numel() >= N_pad * K_sf_pad,
              "w_sf too small for 128x4 swizzled layout: need >= ", N_pad * K_sf_pad);

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  CublasLtDeviceState& state = get_cublaslt_state(dev_idx, stream);
  void* stream_workspace = get_cublaslt_stream_workspace(dev_idx, stream);
  if (!state.null_c_probed.load(std::memory_order_acquire)) {
    probe_cublaslt_null_c_support(dev_idx, state, stream_workspace, stream);
  }

  // Row-major out[M, N] = act_fp4[M, K] @ w_fp4[N, K]^T maps to column-major
  // D_col[N, M] = A_col^T @ B_col with A_col = w_fp4[K, N], B_col = act_fp4[K, M].
  ScopedMatmulDesc op_desc;
  BW_CUBLASLT_CHECK(cublasLtMatmulDescCreate(&op_desc.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));

  cublasOperation_t transa = CUBLAS_OP_T;
  cublasOperation_t transb = CUBLAS_OP_N;
  cublasLtPointerMode_t ptr_mode = CUBLASLT_POINTER_MODE_DEVICE;
  cublasLtMatmulMatrixScale_t scale_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
  const void* a_scale_ptr = w_sf.data_ptr();
  const void* b_scale_ptr = act_sf.data_ptr();

  BW_CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(
      op_desc.desc, CUBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa)));
  BW_CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(
      op_desc.desc, CUBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb)));
  BW_CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(
      op_desc.desc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &ptr_mode, sizeof(ptr_mode)));
  BW_CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(
      op_desc.desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scale_mode, sizeof(scale_mode)));
  BW_CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(
      op_desc.desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scale_mode, sizeof(scale_mode)));
  BW_CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(
      op_desc.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_scale_ptr, sizeof(a_scale_ptr)));
  BW_CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(
      op_desc.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_scale_ptr, sizeof(b_scale_ptr)));

  ScopedMatrixLayout a_desc, b_desc, c_desc, d_desc;
  BW_CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(
      &a_desc.layout, CUDA_R_4F_E2M1, static_cast<uint64_t>(K), static_cast<uint64_t>(N), K));
  BW_CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(
      &b_desc.layout, CUDA_R_4F_E2M1, static_cast<uint64_t>(K), static_cast<uint64_t>(M), K));
  BW_CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(
      &c_desc.layout, CUDA_R_16BF, static_cast<uint64_t>(N), static_cast<uint64_t>(M), N));
  BW_CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(
      &d_desc.layout, CUDA_R_16BF, static_cast<uint64_t>(N), static_cast<uint64_t>(M), N));

  const ShapeKey key{M, N, K};
  const ShapeKey bucket_key{cublaslt_m_autotune_bucket(M), N, K};
  cublasLtMatmulAlgo_t algo{};
  bool found = false;
  bool tuned = false;
  {
    std::lock_guard<std::mutex> lock(state.algo_mtx);
    auto it = state.algo_cache.find(key);
    if (it != state.algo_cache.end()) {
      algo = it->second.algo;
      found = true;
      tuned = it->second.tuned;
    }
  }

  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  const bool capturing =
      (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess) &&
      (cap_status != cudaStreamCaptureStatusNone);
  const bool want_autotune = (!capturing) && cublaslt_autotune_enabled() && (M >= 64);

  if (!found || (want_autotune && !tuned)) {
    TORCH_CHECK(
        !capturing,
        "blackwell_turbo cuBLASLt NVFP4 heuristic cache miss during CUDA graph capture for "
        "M=", M, ", N=", N, ", K=", K,
        ". Run one eager warmup call for this shape outside graph capture first.");

    // Fast O(1) CPU reuse of an already-autotuned bucket algorithm via cublasLtMatmulAlgoCheck
    // so varying prompt lengths (e.g. 45 different agents in agents_89) pay zero GPU tuning.
    bool reused_bucket = false;
    if (want_autotune) {
      cublasLtMatmulAlgo_t bucket_algo{};
      bool has_bucket = false;
      {
        std::lock_guard<std::mutex> lock(state.algo_mtx);
        auto bit = state.bucket_algo_cache.find(bucket_key);
        if (bit == state.bucket_algo_cache.end() && (bucket_key.M & 1LL) != 0) {
          // Try the 16B-aligned twin bucket via cublasLtMatmulAlgoCheck before falling back.
          bit = state.bucket_algo_cache.find(ShapeKey{bucket_key.M & ~1LL, N, K});
        }
        if (bit != state.bucket_algo_cache.end()) {
          bucket_algo = bit->second;
          has_bucket = true;
        }
      }
      if (has_bucket) {
        cublasLtMatmulHeuristicResult_t chk{};
        if (cublasLtMatmulAlgoCheck(
                state.handle,
                op_desc.desc,
                a_desc.layout,
                b_desc.layout,
                c_desc.layout,
                d_desc.layout,
                &bucket_algo,
                &chk) == CUBLAS_STATUS_SUCCESS &&
            chk.state == CUBLAS_STATUS_SUCCESS &&
            chk.workspaceSize <= CublasLtDeviceState::kWorkspaceBytes) {
          algo = bucket_algo;
          reused_bucket = true;
          std::lock_guard<std::mutex> lock(state.algo_mtx);
          state.algo_cache[key] = CachedAlgo{algo, /*tuned=*/true};
        }
      }
    }

    if (!reused_bucket) {
      ScopedPreference pref;
      BW_CUBLASLT_CHECK(cublasLtMatmulPreferenceCreate(&pref.pref));
      const size_t max_ws = CublasLtDeviceState::kWorkspaceBytes;
      BW_CUBLASLT_CHECK(cublasLtMatmulPreferenceSetAttribute(
          pref.pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws)));

      constexpr int kMaxHeur = 16;
      cublasLtMatmulHeuristicResult_t heurs[kMaxHeur]{};
      int returned_results = 0;
      const int req_algos = want_autotune ? kMaxHeur : 1;
      BW_CUBLASLT_CHECK(cublasLtMatmulAlgoGetHeuristic(
          state.handle,
          op_desc.desc,
          a_desc.layout,
          b_desc.layout,
          c_desc.layout,
          d_desc.layout,
          pref.pref,
          req_algos,
          heurs,
          &returned_results));
      TORCH_CHECK(
          returned_results > 0,
          "cuBLASLt returned no valid NVFP4 algorithm for M=", M, ", N=", N, ", K=", K);

      int best_idx = 0;
      if (want_autotune && returned_results > 1) {
        best_idx = select_best_cublaslt_algo_from_heurs(
            state, op_desc.desc, a_desc.layout, b_desc.layout, c_desc.layout, d_desc.layout,
            heurs, returned_results, alpha.data_ptr<float>(),
            w_fp4.data_ptr(), act_fp4.data_ptr(), out.data_ptr(),
            M, N, K, stream_workspace, stream, /*timed_reps=*/1);
      }

      algo = heurs[best_idx].algo;
      std::lock_guard<std::mutex> lock(state.algo_mtx);
      state.algo_cache[key] = CachedAlgo{algo, /*tuned=*/true};
      if (want_autotune) {
        state.bucket_algo_cache[bucket_key] = algo;
      }
    }
  }

  // Pass C = nullptr so cuBLASLt ignores beta and never reads uninitialized out
  // (preventing 0.0 * NaN contamination on torch.empty outputs). If a driver build
  // rejects C == nullptr with Cdesc, retry C == nullptr with Cdesc == nullptr; if
  // both return INVALID_VALUE or NOT_SUPPORTED, zero out and fall back cleanly.
  cublasStatus_t mm_st = CUBLAS_STATUS_INVALID_VALUE;
  if (state.allow_null_c.load(std::memory_order_acquire)) {
    const bool null_cdesc = state.use_null_cdesc.load(std::memory_order_acquire);
    mm_st = cublasLtMatmul(
        state.handle,
        op_desc.desc,
        alpha.data_ptr<float>(),
        w_fp4.data_ptr(),
        a_desc.layout,
        act_fp4.data_ptr(),
        b_desc.layout,
        state.d_beta_zero,
        nullptr,
        null_cdesc ? nullptr : c_desc.layout,
        out.data_ptr(),
        d_desc.layout,
        &algo,
        stream_workspace,
        CublasLtDeviceState::kWorkspaceBytes,
        stream);
    if (mm_st == CUBLAS_STATUS_INVALID_VALUE || mm_st == CUBLAS_STATUS_NOT_SUPPORTED) {
      if (!null_cdesc) {
        cublasStatus_t mm_st2 = cublasLtMatmul(
            state.handle,
            op_desc.desc,
            alpha.data_ptr<float>(),
            w_fp4.data_ptr(),
            a_desc.layout,
            act_fp4.data_ptr(),
            b_desc.layout,
            state.d_beta_zero,
            nullptr,
            nullptr,
            out.data_ptr(),
            d_desc.layout,
            &algo,
            stream_workspace,
            CublasLtDeviceState::kWorkspaceBytes,
            stream);
        if (mm_st2 == CUBLAS_STATUS_SUCCESS) {
          state.use_null_cdesc.store(true, std::memory_order_release);
          mm_st = mm_st2;
        } else if (mm_st2 == CUBLAS_STATUS_INVALID_VALUE || mm_st2 == CUBLAS_STATUS_NOT_SUPPORTED) {
          state.allow_null_c.store(false, std::memory_order_release);
        } else {
          mm_st = mm_st2;
        }
      } else {
        state.allow_null_c.store(false, std::memory_order_release);
      }
    }
  }
  if (!state.allow_null_c.load(std::memory_order_acquire)) {
    if (!state.skip_c_memset.load(std::memory_order_acquire)) {
      C10_CUDA_CHECK(cudaMemsetAsync(
          out.data_ptr(), 0, static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(bf16_t), stream));
    }
    mm_st = cublasLtMatmul(
        state.handle,
        op_desc.desc,
        alpha.data_ptr<float>(),
        w_fp4.data_ptr(),
        a_desc.layout,
        act_fp4.data_ptr(),
        b_desc.layout,
        state.d_beta_zero,
        out.data_ptr(),
        c_desc.layout,
        out.data_ptr(),
        d_desc.layout,
        &algo,
        stream_workspace,
        CublasLtDeviceState::kWorkspaceBytes,
        stream);
  }
  BW_CUBLASLT_CHECK(mm_st);
#else
  TORCH_CHECK(false, "cublaslt_nvfp4_gemm requires CUDA Toolkit >= 12.8 (NVFP4 support).");
#endif
}

void swiglu_to_nvfp4_swizzled_cuda(
    const at::Tensor& gate_up,
    const at::Tensor& scale_inv,
    at::Tensor& out_fp4,
    at::Tensor& out_sf) {
  TORCH_CHECK(gate_up.dim() == 2, "gate_up must be 2D [M, 2 * I]");
  const bool gu_aligned =
      gate_up.is_contiguous() && ((reinterpret_cast<uintptr_t>(gate_up.data_ptr()) & 15u) == 0u);
  const at::Tensor gu_c =
      gu_aligned ? gate_up : gate_up.clone(at::MemoryFormat::Contiguous);
  const int dev_idx = gu_c.get_device();
  const c10::cuda::CUDAGuard device_guard(gu_c.device());
  TORCH_CHECK(gu_c.is_cuda() && gu_c.scalar_type() == at::kBFloat16,
              "gate_up must be a CUDA bfloat16 tensor");
  TORCH_CHECK(scale_inv.is_cuda() && scale_inv.is_contiguous() && scale_inv.get_device() == dev_idx &&
                  scale_inv.scalar_type() == at::kFloat && scale_inv.numel() == 1,
              "scale_inv must be a 1-element CUDA float32 tensor");
  TORCH_CHECK(out_fp4.is_cuda() && out_fp4.is_contiguous() && out_fp4.get_device() == dev_idx &&
                  out_fp4.element_size() == 1,
              "out_fp4 must be a contiguous 8-bit CUDA tensor");
  TORCH_CHECK(out_sf.is_cuda() && out_sf.is_contiguous() && out_sf.get_device() == dev_idx &&
                  out_sf.element_size() == 1,
              "out_sf must be a contiguous 8-bit CUDA tensor");

  const int64_t M = gu_c.size(0);
  const int64_t two_I = gu_c.size(1);
  TORCH_CHECK(M >= 1 && (two_I % 128 == 0),
              "gate_up requires M >= 1 and 2*I divisible by 128 (I % 64 == 0), got [",
              M, ", ", two_I, "]");
  const int64_t I_dim = two_I / 2;
  const int64_t M_pad = ((M + 127) / 128) * 128;
  const int64_t K_sf_pad = (((I_dim / 16) + 3) / 4) * 4;
  TORCH_CHECK(out_fp4.dim() == 2 && out_fp4.size(0) == M && out_fp4.size(1) == I_dim / 2,
              "out_fp4 shape must be [M, I/2]");
  TORCH_CHECK(out_sf.numel() >= M_pad * K_sf_pad,
              "out_sf too small for 128x4 swizzled layout: need >= ", M_pad * K_sf_pad);
  TORCH_CHECK(
      (reinterpret_cast<uintptr_t>(out_fp4.data_ptr()) & 7u) == 0u,
      "out_fp4 data_ptr must be 8-byte aligned");

  const uint32_t num_blocks = static_cast<uint32_t>(I_dim / 16);
  const uint32_t grid_x = (num_blocks + 255u) / 256u;
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();

  if (M_pad > M) {
    const uint32_t grid_y = (M_pad <= 65535) ? static_cast<uint32_t>(M_pad) : 65535u;
    C10_CUDA_CHECK(launch_kernel_pdl(
        dim3(grid_x, grid_y), dim3(256), stream, true,
        sm120_swiglu_to_nvfp4_swizzled_kernel<true, true>,
        reinterpret_cast<const bf16_t*>(gu_c.data_ptr()),
        scale_inv.data_ptr<float>(),
        static_cast<uint32_t>(M),
        static_cast<uint32_t>(M_pad),
        static_cast<uint32_t>(I_dim),
        static_cast<uint32_t>(K_sf_pad),
        reinterpret_cast<uint8_t*>(out_fp4.data_ptr()),
        reinterpret_cast<uint8_t*>(out_sf.data_ptr())));
  } else {
    const uint32_t grid_y = (M <= 65535) ? static_cast<uint32_t>(M) : 65535u;
    C10_CUDA_CHECK(launch_kernel_pdl(
        dim3(grid_x, grid_y), dim3(256), stream, true,
        sm120_swiglu_to_nvfp4_swizzled_kernel<false, true>,
        reinterpret_cast<const bf16_t*>(gu_c.data_ptr()),
        scale_inv.data_ptr<float>(),
        static_cast<uint32_t>(M),
        static_cast<uint32_t>(M),
        static_cast<uint32_t>(I_dim),
        static_cast<uint32_t>(K_sf_pad),
        reinterpret_cast<uint8_t*>(out_fp4.data_ptr()),
        reinterpret_cast<uint8_t*>(out_sf.data_ptr())));
  }
}

void fused_postnorm_add_rmsnorm_fp4_quant_cuda(
    const at::Tensor& x,
    const at::Tensor& post_norm_w,
    double post_eps,
    const at::Tensor& residual,
    const at::Tensor& pre_norm_w,
    double pre_eps,
    const at::Tensor& scale_inv,
    at::Tensor& residual_out,
    at::Tensor& out_fp4,
    at::Tensor& out_sf) {
  TORCH_CHECK(x.dim() == 2 && residual.dim() == 2 && residual_out.dim() == 2,
              "x, residual, residual_out must be 2D [M, H]");
  const at::Tensor x_c = x.is_contiguous() ? x : x.contiguous();
  const at::Tensor res_c = residual.is_contiguous() ? residual : residual.contiguous();
  const int dev_idx = x_c.get_device();
  const c10::cuda::CUDAGuard device_guard(x_c.device());
  auto check_bf16 = [&](const at::Tensor& t, const char* name) {
    TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.get_device() == dev_idx &&
                    t.scalar_type() == at::kBFloat16,
                name, " must be contiguous CUDA bfloat16 on device ", dev_idx);
  };
  auto check_u8 = [&](const at::Tensor& t, const char* name) {
    TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.get_device() == dev_idx &&
                    t.element_size() == 1,
                name, " must be contiguous 8-bit CUDA tensor on device ", dev_idx);
  };
  check_bf16(x_c, "x");
  check_bf16(post_norm_w, "post_norm_w");
  check_bf16(res_c, "residual");
  check_bf16(pre_norm_w, "pre_norm_w");
  check_bf16(residual_out, "residual_out");
  check_u8(out_fp4, "out_fp4");
  check_u8(out_sf, "out_sf");
  TORCH_CHECK(scale_inv.is_cuda() && scale_inv.is_contiguous() && scale_inv.get_device() == dev_idx &&
                  scale_inv.scalar_type() == at::kFloat && scale_inv.numel() == 1,
              "scale_inv must be 1-element CUDA float32");

  const int64_t M = x_c.size(0);
  const int64_t H = x_c.size(1);
  TORCH_CHECK(M >= 1 && H >= 64 && (H % 64 == 0) && H <= 8192,
              "requires M >= 1 and H % 64 == 0 (<= 8192), got M=", M, ", H=", H);
  TORCH_CHECK(res_c.size(0) == M && res_c.size(1) == H &&
                  residual_out.size(0) == M && residual_out.size(1) == H,
              "residual and residual_out shapes must match x [M, H]");
  TORCH_CHECK(post_norm_w.dim() == 1 && post_norm_w.size(0) == H &&
                  pre_norm_w.dim() == 1 && pre_norm_w.size(0) == H,
              "norm weights must be 1D [H]");
  const int64_t M_pad = ((M + 127) / 128) * 128;
  TORCH_CHECK(out_fp4.dim() == 2 && out_fp4.size(0) == M && out_fp4.size(1) == H / 2,
              "out_fp4 shape must be [M, H/2]");
  TORCH_CHECK(out_sf.numel() >= M_pad * (H / 16),
              "out_sf too small for 128x4 swizzled layout");
  TORCH_CHECK(
      (reinterpret_cast<uintptr_t>(x_c.data_ptr()) & 15u) == 0u &&
          (reinterpret_cast<uintptr_t>(post_norm_w.data_ptr()) & 15u) == 0u &&
          (reinterpret_cast<uintptr_t>(res_c.data_ptr()) & 15u) == 0u &&
          (reinterpret_cast<uintptr_t>(pre_norm_w.data_ptr()) & 15u) == 0u &&
          (reinterpret_cast<uintptr_t>(residual_out.data_ptr()) & 15u) == 0u,
      "x, post_norm_w, residual, pre_norm_w, and residual_out data_ptr must be 16-byte aligned");
  TORCH_CHECK(
      (reinterpret_cast<uintptr_t>(out_fp4.data_ptr()) & 7u) == 0u,
      "out_fp4 data_ptr must be 8-byte aligned");

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  if (M_pad > M) {
    const uint32_t grid_x = (M_pad <= 2048) ? static_cast<uint32_t>(M_pad) : 2048u;
    C10_CUDA_CHECK(launch_kernel_pdl(
        dim3(grid_x), dim3(512), stream, true,
        sm120_fused_postnorm_add_rmsnorm_fp4_quant_kernel<true, true>,
        reinterpret_cast<const bf16_t*>(x_c.data_ptr()),
        reinterpret_cast<const bf16_t*>(post_norm_w.data_ptr()),
        static_cast<float>(post_eps),
        reinterpret_cast<const bf16_t*>(res_c.data_ptr()),
        reinterpret_cast<const bf16_t*>(pre_norm_w.data_ptr()),
        static_cast<float>(pre_eps),
        scale_inv.data_ptr<float>(),
        1.0f / static_cast<float>(H),
        static_cast<uint32_t>(M),
        static_cast<uint32_t>(M_pad),
        static_cast<uint32_t>(H),
        reinterpret_cast<bf16_t*>(residual_out.data_ptr()),
        reinterpret_cast<uint8_t*>(out_fp4.data_ptr()),
        reinterpret_cast<uint8_t*>(out_sf.data_ptr())));
  } else {
    const uint32_t grid_x = (M <= 2048) ? static_cast<uint32_t>(M) : 2048u;
    C10_CUDA_CHECK(launch_kernel_pdl(
        dim3(grid_x), dim3(512), stream, true,
        sm120_fused_postnorm_add_rmsnorm_fp4_quant_kernel<false, true>,
        reinterpret_cast<const bf16_t*>(x_c.data_ptr()),
        reinterpret_cast<const bf16_t*>(post_norm_w.data_ptr()),
        static_cast<float>(post_eps),
        reinterpret_cast<const bf16_t*>(res_c.data_ptr()),
        reinterpret_cast<const bf16_t*>(pre_norm_w.data_ptr()),
        static_cast<float>(pre_eps),
        scale_inv.data_ptr<float>(),
        1.0f / static_cast<float>(H),
        static_cast<uint32_t>(M),
        static_cast<uint32_t>(M),
        static_cast<uint32_t>(H),
        reinterpret_cast<bf16_t*>(residual_out.data_ptr()),
        reinterpret_cast<uint8_t*>(out_fp4.data_ptr()),
        reinterpret_cast<uint8_t*>(out_sf.data_ptr())));
  }
}

void fused_postnorm_add_cuda(
    const at::Tensor& x,
    const at::Tensor& post_norm_w,
    double post_eps,
    const at::Tensor& residual,
    at::Tensor& out) {
  TORCH_CHECK(x.dim() == 2 && residual.dim() == 2 && out.dim() == 2,
              "x, residual, out must be 2D [M, H]");
  const at::Tensor x_c = x.is_contiguous() ? x : x.contiguous();
  const at::Tensor res_c = residual.is_contiguous() ? residual : residual.contiguous();
  const int dev_idx = x_c.get_device();
  const c10::cuda::CUDAGuard device_guard(x_c.device());
  auto check_bf16 = [&](const at::Tensor& t, const char* name) {
    TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.get_device() == dev_idx &&
                    t.scalar_type() == at::kBFloat16,
                name, " must be contiguous CUDA bfloat16 on device ", dev_idx);
  };
  check_bf16(x_c, "x");
  check_bf16(post_norm_w, "post_norm_w");
  check_bf16(res_c, "residual");
  check_bf16(out, "out");

  const int64_t M = x_c.size(0);
  const int64_t H = x_c.size(1);
  TORCH_CHECK(M >= 1 && H >= 64 && (H % 64 == 0) && H <= 8192,
              "requires M >= 1 and H % 64 == 0 (<= 8192), got M=", M, ", H=", H);
  TORCH_CHECK(res_c.size(0) == M && res_c.size(1) == H && out.size(0) == M && out.size(1) == H,
              "residual and out shapes must match x [M, H]");
  TORCH_CHECK(post_norm_w.dim() == 1 && post_norm_w.size(0) == H, "post_norm_w must be 1D [H]");
  TORCH_CHECK(
      (reinterpret_cast<uintptr_t>(x_c.data_ptr()) & 15u) == 0u &&
          (reinterpret_cast<uintptr_t>(post_norm_w.data_ptr()) & 15u) == 0u &&
          (reinterpret_cast<uintptr_t>(res_c.data_ptr()) & 15u) == 0u &&
          (reinterpret_cast<uintptr_t>(out.data_ptr()) & 15u) == 0u,
      "x, post_norm_w, residual, and out data_ptr must be 16-byte aligned");

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  const uint32_t grid_x = (M <= 2048) ? static_cast<uint32_t>(M) : 2048u;
  C10_CUDA_CHECK(launch_kernel_pdl(
      dim3(grid_x), dim3(512), stream, true,
      sm120_fused_postnorm_add_kernel<true>,
      reinterpret_cast<const bf16_t*>(x_c.data_ptr()),
      reinterpret_cast<const bf16_t*>(post_norm_w.data_ptr()),
      static_cast<float>(post_eps),
      reinterpret_cast<const bf16_t*>(res_c.data_ptr()),
      1.0f / static_cast<float>(H),
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(H),
      reinterpret_cast<bf16_t*>(out.data_ptr())));
}

void fused_postnorm_add_rmsnorm_dyn_fp4_quant_cuda(
    at::Tensor& x_inout,
    const at::Tensor& post_norm_w,
    double post_eps,
    const at::Tensor& residual,
    const at::Tensor& next_norm_w,
    double next_eps,
    const at::Tensor& next_w_global_scale,
    at::Tensor& residual_out,
    at::Tensor& next_fp4,
    at::Tensor& next_sf,
    at::Tensor& next_alpha) {
  TORCH_CHECK(x_inout.dim() == 2 && residual.dim() == 2 && residual_out.dim() == 2,
              "x_inout, residual, residual_out must be 2D [M, H]");
  const at::Tensor res_c = residual.is_contiguous() ? residual : residual.contiguous();
  const int dev_idx = x_inout.get_device();
  const c10::cuda::CUDAGuard device_guard(x_inout.device());
  auto check_bf16 = [&](const at::Tensor& t, const char* name) {
    TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.get_device() == dev_idx &&
                    t.scalar_type() == at::kBFloat16,
                name, " must be contiguous CUDA bfloat16 on device ", dev_idx);
  };
  auto check_u8 = [&](const at::Tensor& t, const char* name) {
    TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.get_device() == dev_idx &&
                    t.element_size() == 1,
                name, " must be contiguous 8-bit CUDA tensor on device ", dev_idx);
  };
  check_bf16(x_inout, "x_inout");
  check_bf16(post_norm_w, "post_norm_w");
  check_bf16(res_c, "residual");
  check_bf16(next_norm_w, "next_norm_w");
  check_bf16(residual_out, "residual_out");
  check_u8(next_fp4, "next_fp4");
  check_u8(next_sf, "next_sf");
  TORCH_CHECK(next_w_global_scale.is_cuda() && next_w_global_scale.is_contiguous() &&
                  next_w_global_scale.get_device() == dev_idx &&
                  next_w_global_scale.scalar_type() == at::kFloat &&
                  next_w_global_scale.numel() == 1,
              "next_w_global_scale must be 1-element CUDA float32");
  TORCH_CHECK(next_alpha.is_cuda() && next_alpha.is_contiguous() &&
                  next_alpha.get_device() == dev_idx &&
                  next_alpha.scalar_type() == at::kFloat && next_alpha.numel() == 1,
              "next_alpha must be 1-element CUDA float32");

  const int64_t M = x_inout.size(0);
  const int64_t H = x_inout.size(1);
  TORCH_CHECK(M >= 1 && H >= 64 && (H % 64 == 0) && H <= 8192,
              "requires M >= 1 and H % 64 == 0 (<= 8192), got M=", M, ", H=", H);
  TORCH_CHECK(res_c.size(0) == M && res_c.size(1) == H &&
                  residual_out.size(0) == M && residual_out.size(1) == H,
              "residual and residual_out shapes must match x_inout [M, H]");
  TORCH_CHECK(post_norm_w.dim() == 1 && post_norm_w.size(0) == H &&
                  next_norm_w.dim() == 1 && next_norm_w.size(0) == H,
              "norm weights must be 1D [H]");
  const int64_t M_pad = ((M + 127) / 128) * 128;
  TORCH_CHECK(next_fp4.dim() == 2 && next_fp4.size(0) == M && next_fp4.size(1) == H / 2,
              "next_fp4 shape must be [M, H/2]");
  TORCH_CHECK(next_sf.numel() >= M_pad * (H / 16),
              "next_sf too small for 128x4 swizzled layout");

  TORCH_CHECK(
      (reinterpret_cast<uintptr_t>(x_inout.data_ptr()) & 15u) == 0u &&
          (reinterpret_cast<uintptr_t>(post_norm_w.data_ptr()) & 15u) == 0u &&
          (reinterpret_cast<uintptr_t>(res_c.data_ptr()) & 15u) == 0u &&
          (reinterpret_cast<uintptr_t>(next_norm_w.data_ptr()) & 15u) == 0u &&
          (reinterpret_cast<uintptr_t>(residual_out.data_ptr()) & 15u) == 0u,
      "x_inout, post_norm_w, residual, next_norm_w, and residual_out data_ptr must be 16-byte aligned");
  TORCH_CHECK(
      (reinterpret_cast<uintptr_t>(next_fp4.data_ptr()) & 7u) == 0u,
      "next_fp4 data_ptr must be 8-byte aligned");
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  const PrefillDynAmaxScratch dyn_sc = get_prefill_dyn_amax_scratch(dev_idx, stream);
  const uint32_t grid_s1 =
      (M <= static_cast<int64_t>(PrefillDynAmaxScratch::kMaxBlocks))
          ? static_cast<uint32_t>(M)
          : PrefillDynAmaxScratch::kMaxBlocks;

  C10_CUDA_CHECK(launch_kernel_pdl(
      dim3(grid_s1), dim3(512), stream, true,
      sm120_fused_postnorm_add_rmsnorm_amax_kernel<true>,
      reinterpret_cast<bf16_t*>(x_inout.data_ptr()),
      reinterpret_cast<const bf16_t*>(post_norm_w.data_ptr()),
      static_cast<float>(post_eps),
      reinterpret_cast<const bf16_t*>(res_c.data_ptr()),
      reinterpret_cast<const bf16_t*>(next_norm_w.data_ptr()),
      static_cast<float>(next_eps),
      1.0f / static_cast<float>(H),
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(H),
      reinterpret_cast<bf16_t*>(residual_out.data_ptr()),
      dyn_sc.block_amax));

  C10_CUDA_CHECK(launch_kernel_pdl(
      dim3(1u), dim3(256u), stream, true,
      sm120_prefill_absmax_stage2_scales_kernel<true>,
      static_cast<const float*>(dyn_sc.block_amax),
      grid_s1,
      next_w_global_scale.data_ptr<float>(),
      dyn_sc.scale_inv,
      next_alpha.data_ptr<float>()));

  const uint32_t num_blocks = static_cast<uint32_t>(H / 16);
  const uint32_t grid_x = (num_blocks + 255u) / 256u;
  if (M_pad > M) {
    const uint32_t grid_y = (M_pad <= 65535) ? static_cast<uint32_t>(M_pad) : 65535u;
    C10_CUDA_CHECK(launch_kernel_pdl(
        dim3(grid_x, grid_y), dim3(256u), stream, true,
        sm120_prefill_bf16_to_fp4_dyn_kernel<true, true>,
        reinterpret_cast<const bf16_t*>(x_inout.data_ptr()),
        static_cast<const float*>(dyn_sc.scale_inv),
        static_cast<uint32_t>(M),
        static_cast<uint32_t>(M_pad),
        static_cast<uint32_t>(H),
        reinterpret_cast<uint8_t*>(next_fp4.data_ptr()),
        reinterpret_cast<uint8_t*>(next_sf.data_ptr())));
  } else {
    const uint32_t grid_y = (M <= 65535) ? static_cast<uint32_t>(M) : 65535u;
    C10_CUDA_CHECK(launch_kernel_pdl(
        dim3(grid_x, grid_y), dim3(256u), stream, true,
        sm120_prefill_bf16_to_fp4_dyn_kernel<false, true>,
        reinterpret_cast<const bf16_t*>(x_inout.data_ptr()),
        static_cast<const float*>(dyn_sc.scale_inv),
        static_cast<uint32_t>(M),
        static_cast<uint32_t>(M),
        static_cast<uint32_t>(H),
        reinterpret_cast<uint8_t*>(next_fp4.data_ptr()),
        reinterpret_cast<uint8_t*>(next_sf.data_ptr())));
  }
}

void fused_sigmoid_mul_dyn_fp4_quant_cuda(
    at::Tensor& attn_out_inout,
    const at::Tensor& gate,
    const at::Tensor& w_global_scale,
    at::Tensor& out_fp4,
    at::Tensor& out_sf,
    at::Tensor& out_alpha) {
  TORCH_CHECK(attn_out_inout.dim() == 2 && gate.dim() == 2,
              "attn_out_inout and gate must be 2D [M, K]");
  const int dev_idx = attn_out_inout.get_device();
  const c10::cuda::CUDAGuard device_guard(attn_out_inout.device());
  TORCH_CHECK(attn_out_inout.is_cuda() && attn_out_inout.is_contiguous() &&
                  attn_out_inout.scalar_type() == at::kBFloat16,
              "attn_out_inout must be contiguous CUDA bfloat16");
  TORCH_CHECK(gate.is_cuda() && gate.get_device() == dev_idx &&
                  gate.scalar_type() == at::kBFloat16 && gate.stride(1) == 1,
              "gate must be CUDA bfloat16 with stride(1) == 1");
  TORCH_CHECK(w_global_scale.is_cuda() && w_global_scale.is_contiguous() &&
                  w_global_scale.get_device() == dev_idx &&
                  w_global_scale.scalar_type() == at::kFloat && w_global_scale.numel() == 1,
              "w_global_scale must be 1-element CUDA float32");
  TORCH_CHECK(out_fp4.is_cuda() && out_fp4.is_contiguous() && out_fp4.get_device() == dev_idx &&
                  out_fp4.element_size() == 1,
              "out_fp4 must be contiguous 8-bit CUDA tensor");
  TORCH_CHECK(out_sf.is_cuda() && out_sf.is_contiguous() && out_sf.get_device() == dev_idx &&
                  out_sf.element_size() == 1,
              "out_sf must be contiguous 8-bit CUDA tensor");
  TORCH_CHECK(out_alpha.is_cuda() && out_alpha.is_contiguous() && out_alpha.get_device() == dev_idx &&
                  out_alpha.scalar_type() == at::kFloat && out_alpha.numel() == 1,
              "out_alpha must be 1-element CUDA float32");

  const int64_t M = attn_out_inout.size(0);
  const int64_t K = attn_out_inout.size(1);
  TORCH_CHECK(M >= 1 && K >= 64 && (K % 64 == 0),
              "requires M >= 1 and K % 64 == 0, got M=", M, ", K=", K);
  TORCH_CHECK(gate.size(0) == M && gate.size(1) == K && gate.stride(0) >= K,
              "gate shape/stride mismatch with attn_out_inout [M, K]");
  const int64_t M_pad = ((M + 127) / 128) * 128;
  TORCH_CHECK(out_fp4.dim() == 2 && out_fp4.size(0) == M && out_fp4.size(1) == K / 2,
              "out_fp4 shape must be [M, K/2]");
  TORCH_CHECK(out_sf.numel() >= M_pad * (K / 16),
              "out_sf too small for 128x4 swizzled layout");

  TORCH_CHECK(
      (reinterpret_cast<uintptr_t>(attn_out_inout.data_ptr()) & 15u) == 0u,
      "attn_out_inout data_ptr must be 16-byte aligned");
  TORCH_CHECK(
      (reinterpret_cast<uintptr_t>(out_fp4.data_ptr()) & 7u) == 0u,
      "out_fp4 data_ptr must be 8-byte aligned");

  // Ensure gate row pointers are 16-byte aligned (clone allocates fresh 256B-aligned
  // storage even when gate is an already-contiguous misaligned storage-offset view).
  const bool gate_aligned =
      ((reinterpret_cast<uintptr_t>(gate.data_ptr()) & 15u) == 0u) &&
      ((static_cast<size_t>(gate.stride(0)) & 7u) == 0u);
  const at::Tensor gate_eff =
      gate_aligned ? gate : gate.clone(at::MemoryFormat::Contiguous);

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  const PrefillDynAmaxScratch dyn_sc = get_prefill_dyn_amax_scratch(dev_idx, stream);
  const size_t total_vec16 = (static_cast<size_t>(M) * static_cast<size_t>(K)) >> 4;
  const uint32_t sm_target = 2u * get_sm_count(dev_idx);
  const uint32_t cap_ctas = (sm_target < PrefillDynAmaxScratch::kMaxBlocks)
                                ? sm_target
                                : PrefillDynAmaxScratch::kMaxBlocks;
  const size_t needed_ctas = (total_vec16 + 255u) >> 8;
  uint32_t grid_s1 = (needed_ctas < static_cast<size_t>(cap_ctas))
                         ? static_cast<uint32_t>(needed_ctas)
                         : cap_ctas;
  if (grid_s1 == 0u) grid_s1 = 1u;

  C10_CUDA_CHECK(launch_kernel_pdl(
      dim3(grid_s1), dim3(256u), stream, true,
      sm120_fused_sigmoid_mul_amax_kernel<true>,
      reinterpret_cast<bf16_t*>(attn_out_inout.data_ptr()),
      reinterpret_cast<const bf16_t*>(gate_eff.data_ptr()),
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(K),
      static_cast<size_t>(gate_eff.stride(0)),
      dyn_sc.block_amax));

  C10_CUDA_CHECK(launch_kernel_pdl(
      dim3(1u), dim3(256u), stream, true,
      sm120_prefill_absmax_stage2_scales_kernel<true>,
      static_cast<const float*>(dyn_sc.block_amax),
      grid_s1,
      w_global_scale.data_ptr<float>(),
      dyn_sc.scale_inv,
      out_alpha.data_ptr<float>()));

  const uint32_t num_blocks = static_cast<uint32_t>(K / 16);
  const uint32_t grid_x = (num_blocks + 255u) / 256u;
  if (M_pad > M) {
    const uint32_t grid_y = (M_pad <= 65535) ? static_cast<uint32_t>(M_pad) : 65535u;
    C10_CUDA_CHECK(launch_kernel_pdl(
        dim3(grid_x, grid_y), dim3(256u), stream, true,
        sm120_prefill_bf16_to_fp4_dyn_kernel<true, true>,
        reinterpret_cast<const bf16_t*>(attn_out_inout.data_ptr()),
        static_cast<const float*>(dyn_sc.scale_inv),
        static_cast<uint32_t>(M),
        static_cast<uint32_t>(M_pad),
        static_cast<uint32_t>(K),
        reinterpret_cast<uint8_t*>(out_fp4.data_ptr()),
        reinterpret_cast<uint8_t*>(out_sf.data_ptr())));
  } else {
    const uint32_t grid_y = (M <= 65535) ? static_cast<uint32_t>(M) : 65535u;
    C10_CUDA_CHECK(launch_kernel_pdl(
        dim3(grid_x, grid_y), dim3(256u), stream, true,
        sm120_prefill_bf16_to_fp4_dyn_kernel<false, true>,
        reinterpret_cast<const bf16_t*>(attn_out_inout.data_ptr()),
        static_cast<const float*>(dyn_sc.scale_inv),
        static_cast<uint32_t>(M),
        static_cast<uint32_t>(M),
        static_cast<uint32_t>(K),
        reinterpret_cast<uint8_t*>(out_fp4.data_ptr()),
        reinterpret_cast<uint8_t*>(out_sf.data_ptr())));
  }
}

// ============================================================================
// Device Kernel: sm120_nvfp4_embedding_gather_kernel (Arbitrary T >= 1, H % 16 == 0)
//   Zero-allocation fused NVFP4 token embedding gather + E2M1x2/E4M3FN dequant:
//   Replaces ModelOptNvFp4EmbeddingMethod's 4.4 GB multi-op PyTorch dequant at
//   M=28,908 (~300 ms expandable_segments stalls) with a single ~0.3 ms kernel
//   (100% bit-exact match for BF16 and FP16, int32 and int64 indices, CUDA-graph safe).
// ============================================================================
__device__ __forceinline__ float2 emb_decode_e2m1x2_f32(uint8_t byte_val) {
#if !defined(BLACKWELL_TURBO_W4A16_NO_PTX91) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && (!defined(CUDART_VERSION) || (CUDART_VERSION >= 13010))
  uint32_t bf2_raw;
  const uint16_t b16 = static_cast<uint16_t>(byte_val);
  asm("{\n"
      "  .reg .b8 q;\n"
      "  cvt.u8.u16 q, %1;\n"
      "  cvt.rn.bf16x2.e2m1x2 %0, q;\n"
      "}\n"
      : "=r"(bf2_raw)
      : "h"(b16));
  const __nv_bfloat162 bf2 = *reinterpret_cast<const __nv_bfloat162*>(&bf2_raw);
  return __bfloat1622float2(bf2);
#else
  static constexpr float kE2M1[16] = {
      0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
  return make_float2(kE2M1[byte_val & 0xfu], kE2M1[byte_val >> 4]);
#endif
}

template <typename IndexT, typename OutT, bool Aligned>
__global__ __launch_bounds__(256) void sm120_nvfp4_embedding_gather_kernel(
    const IndexT* __restrict__ indices,
    const uint8_t* __restrict__ weight,
    const uint8_t* __restrict__ weight_scale,
    const float* __restrict__ weight_scale_2,
    uint32_t T,
    uint32_t V,
    uint32_t H,
    OutT* __restrict__ out) {
  const uint32_t num_groups = H >> 4;
  const uint32_t g = blockIdx.x * blockDim.x + threadIdx.x;
  if (g >= num_groups) return;

  const float gscale = __ldg(weight_scale_2);
  const size_t w_stride = static_cast<size_t>(H >> 1);
  const size_t s_stride = static_cast<size_t>(num_groups);
  const size_t o_stride = static_cast<size_t>(H);

  for (uint32_t tok = blockIdx.y; tok < T; tok += gridDim.y) {
    int64_t row = static_cast<int64_t>(__ldg(indices + tok));
    if (row < 0) row += static_cast<int64_t>(V);
    OutT* dst_elem = out + static_cast<size_t>(tok) * o_stride + (g << 4);
    if (row < 0 || row >= static_cast<int64_t>(V)) {
      if constexpr (Aligned) {
        uint4* dst = reinterpret_cast<uint4*>(dst_elem);
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        dst[0] = z;
        dst[1] = z;
      } else {
        uint16_t* dst16 = reinterpret_cast<uint16_t*>(dst_elem);
        #pragma unroll
        for (int e = 0; e < 16; ++e) dst16[e] = 0u;
      }
      continue;
    }

    const uint8_t ws_byte = __ldg(weight_scale + static_cast<size_t>(row) * s_stride + g);
    const float sf = static_cast<float>(*reinterpret_cast<const fp8_e4m3_t*>(&ws_byte));
    const float eff = sf * gscale;

    const uint8_t* w_src = weight + static_cast<size_t>(row) * w_stride + (g << 3);
    uint32_t words[2];
    if constexpr (Aligned) {
      const uint2 packed = *reinterpret_cast<const uint2*>(w_src);
      words[0] = packed.x;
      words[1] = packed.y;
    } else {
      words[0] = static_cast<uint32_t>(__ldg(w_src + 0)) |
                 (static_cast<uint32_t>(__ldg(w_src + 1)) << 8) |
                 (static_cast<uint32_t>(__ldg(w_src + 2)) << 16) |
                 (static_cast<uint32_t>(__ldg(w_src + 3)) << 24);
      words[1] = static_cast<uint32_t>(__ldg(w_src + 4)) |
                 (static_cast<uint32_t>(__ldg(w_src + 5)) << 8) |
                 (static_cast<uint32_t>(__ldg(w_src + 6)) << 16) |
                 (static_cast<uint32_t>(__ldg(w_src + 7)) << 24);
    }

    uint32_t out_pairs[8];
    #pragma unroll
    for (int wi = 0; wi < 2; ++wi) {
      const uint32_t w32 = words[wi];
      #pragma unroll
      for (int bi = 0; bi < 4; ++bi) {
        const uint8_t b = static_cast<uint8_t>((w32 >> (bi * 8)) & 0xffu);
        const float2 f2 = emb_decode_e2m1x2_f32(b);
        const float v0 = f2.x * eff;
        const float v1 = f2.y * eff;
        if constexpr (std::is_same_v<OutT, bf16_t>) {
          const __nv_bfloat162 o2 = __float22bfloat162_rn(make_float2(v0, v1));
          out_pairs[wi * 4 + bi] = *reinterpret_cast<const uint32_t*>(&o2);
        } else {
          const __half2 o2 = __float22half2_rn(make_float2(v0, v1));
          out_pairs[wi * 4 + bi] = *reinterpret_cast<const uint32_t*>(&o2);
        }
      }
    }

    if constexpr (Aligned) {
      uint4* dst = reinterpret_cast<uint4*>(dst_elem);
      dst[0] = make_uint4(out_pairs[0], out_pairs[1], out_pairs[2], out_pairs[3]);
      dst[1] = make_uint4(out_pairs[4], out_pairs[5], out_pairs[6], out_pairs[7]);
    } else {
      uint16_t* dst16 = reinterpret_cast<uint16_t*>(dst_elem);
      #pragma unroll
      for (int p = 0; p < 8; ++p) {
        dst16[p * 2 + 0] = static_cast<uint16_t>(out_pairs[p] & 0xffffu);
        dst16[p * 2 + 1] = static_cast<uint16_t>(out_pairs[p] >> 16);
      }
    }
  }
}

void nvfp4_embedding_gather_cuda(
    const at::Tensor& indices,
    const at::Tensor& weight,
    const at::Tensor& weight_scale,
    const at::Tensor& weight_scale_2,
    at::Tensor& out) {
  TORCH_CHECK(weight.dim() == 2 && weight_scale.dim() == 2 && out.dim() == 2,
              "weight [V, H/2], weight_scale [V, H/16], and out [T, H] must be 2D");
  const int dev_idx = weight.get_device();
  const c10::cuda::CUDAGuard device_guard(weight.device());
  const at::Tensor idx_c = indices.is_contiguous() ? indices : indices.contiguous();
  TORCH_CHECK(idx_c.is_cuda() && idx_c.get_device() == dev_idx &&
                  (idx_c.scalar_type() == at::kLong || idx_c.scalar_type() == at::kInt),
              "indices must be CUDA int64 or int32 on device ", dev_idx);
  TORCH_CHECK(weight.is_cuda() && weight.is_contiguous() && weight.get_device() == dev_idx &&
                  weight.element_size() == 1,
              "weight must be contiguous 8-bit CUDA tensor");
  TORCH_CHECK(weight_scale.is_cuda() && weight_scale.is_contiguous() &&
                  weight_scale.get_device() == dev_idx && weight_scale.element_size() == 1,
              "weight_scale must be contiguous 8-bit CUDA tensor");
  TORCH_CHECK(weight_scale_2.is_cuda() && weight_scale_2.is_contiguous() &&
                  weight_scale_2.get_device() == dev_idx &&
                  weight_scale_2.scalar_type() == at::kFloat && weight_scale_2.numel() == 1,
              "weight_scale_2 must be 1-element CUDA float32");
  TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.get_device() == dev_idx &&
                  (out.scalar_type() == at::kBFloat16 || out.scalar_type() == at::kHalf),
              "out must be contiguous CUDA bfloat16 or float16");

  const int64_t T = idx_c.numel();
  const int64_t V = weight.size(0);
  const int64_t H = weight.size(1) * 2;
  TORCH_CHECK(H >= 16 && (H % 16 == 0), "H must be positive multiple of 16, got ", H);
  TORCH_CHECK(weight_scale.size(0) == V && weight_scale.size(1) == H / 16,
              "weight_scale shape mismatch");
  TORCH_CHECK(out.size(0) == T && out.size(1) == H, "out shape must be [T, H]");
  if (T == 0) return;

  const uint32_t num_groups = static_cast<uint32_t>(H >> 4);
  const uint32_t tpb = (num_groups <= 128u) ? 128u : 256u;
  const uint32_t grid_x = (num_groups + tpb - 1u) / tpb;
  const uint32_t grid_y = (T <= 65535) ? static_cast<uint32_t>(T) : 65535u;
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();

  const bool vec_aligned =
      ((reinterpret_cast<uintptr_t>(weight.data_ptr()) & 7u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(out.data_ptr()) & 15u) == 0u);

  auto launch = [&]<typename IndexT, typename OutT>() {
    if (vec_aligned) {
      sm120_nvfp4_embedding_gather_kernel<IndexT, OutT, true><<<dim3(grid_x, grid_y), dim3(tpb), 0, stream>>>(
          idx_c.data_ptr<IndexT>(),
          reinterpret_cast<const uint8_t*>(weight.data_ptr()),
          reinterpret_cast<const uint8_t*>(weight_scale.data_ptr()),
          weight_scale_2.data_ptr<float>(),
          static_cast<uint32_t>(T),
          static_cast<uint32_t>(V),
          static_cast<uint32_t>(H),
          reinterpret_cast<OutT*>(out.data_ptr()));
    } else {
      sm120_nvfp4_embedding_gather_kernel<IndexT, OutT, false><<<dim3(grid_x, grid_y), dim3(tpb), 0, stream>>>(
          idx_c.data_ptr<IndexT>(),
          reinterpret_cast<const uint8_t*>(weight.data_ptr()),
          reinterpret_cast<const uint8_t*>(weight_scale.data_ptr()),
          weight_scale_2.data_ptr<float>(),
          static_cast<uint32_t>(T),
          static_cast<uint32_t>(V),
          static_cast<uint32_t>(H),
          reinterpret_cast<OutT*>(out.data_ptr()));
    }
    C10_CUDA_CHECK(cudaGetLastError());
  };

  if (idx_c.scalar_type() == at::kLong) {
    if (out.scalar_type() == at::kBFloat16) {
      launch.template operator()<int64_t, bf16_t>();
    } else {
      launch.template operator()<int64_t, fp16_t>();
    }
  } else {
    if (out.scalar_type() == at::kBFloat16) {
      launch.template operator()<int32_t, bf16_t>();
    } else {
      launch.template operator()<int32_t, fp16_t>();
    }
  }
}

}  // namespace
}  // namespace blackwell_turbo

TORCH_LIBRARY_FRAGMENT(blackwell_turbo, m) {
  m.def("cublaslt_nvfp4_warmup(int device_index=-1) -> ()");
  m.def("cublaslt_nvfp4_prewarm_shapes(int device_index, int[] ms, int[] ns, int[] ks) -> int");
  m.def(
      "cublaslt_nvfp4_gemm("
      "Tensor act_fp4, Tensor act_sf, Tensor w_fp4, Tensor w_sf, "
      "Tensor alpha, Tensor(a!) out) -> ()");
  m.def(
      "swiglu_to_nvfp4_swizzled("
      "Tensor gate_up, Tensor scale_inv, "
      "Tensor(a!) out_fp4, Tensor(b!) out_sf) -> ()");
  m.def(
      "fused_postnorm_add_rmsnorm_fp4_quant("
      "Tensor x, Tensor post_norm_w, float post_eps, "
      "Tensor residual, Tensor pre_norm_w, float pre_eps, Tensor scale_inv, "
      "Tensor(a!) residual_out, Tensor(b!) out_fp4, Tensor(c!) out_sf) -> ()");
  m.def(
      "fused_postnorm_add("
      "Tensor x, Tensor post_norm_w, float post_eps, "
      "Tensor residual, Tensor(a!) out) -> ()");
  m.def(
      "fused_postnorm_add_rmsnorm_dyn_fp4_quant("
      "Tensor(a!) x_inout, Tensor post_norm_w, float post_eps, "
      "Tensor residual, Tensor next_norm_w, float next_eps, Tensor next_w_global_scale, "
      "Tensor(b!) residual_out, Tensor(c!) next_fp4, Tensor(d!) next_sf, Tensor(e!) next_alpha) -> ()");
  m.def(
      "fused_sigmoid_mul_dyn_fp4_quant("
      "Tensor(a!) attn_out_inout, Tensor gate, Tensor w_global_scale, "
      "Tensor(b!) out_fp4, Tensor(c!) out_sf, Tensor(d!) out_alpha) -> ()");
  m.def(
      "nvfp4_embedding_gather("
      "Tensor indices, Tensor weight, Tensor weight_scale, Tensor weight_scale_2, "
      "Tensor(a!) out) -> ()");
}

TORCH_LIBRARY_IMPL(blackwell_turbo, CompositeImplicitAutograd, m) {
  m.impl("cublaslt_nvfp4_warmup", &blackwell_turbo::cublaslt_nvfp4_warmup_impl);
  m.impl("cublaslt_nvfp4_prewarm_shapes", &blackwell_turbo::cublaslt_nvfp4_prewarm_shapes_impl);
}

TORCH_LIBRARY_IMPL(blackwell_turbo, CUDA, m) {
  m.impl("cublaslt_nvfp4_gemm", &blackwell_turbo::cublaslt_nvfp4_gemm_cuda);
  m.impl("swiglu_to_nvfp4_swizzled", &blackwell_turbo::swiglu_to_nvfp4_swizzled_cuda);
  m.impl("fused_postnorm_add_rmsnorm_fp4_quant", &blackwell_turbo::fused_postnorm_add_rmsnorm_fp4_quant_cuda);
  m.impl("fused_postnorm_add", &blackwell_turbo::fused_postnorm_add_cuda);
  m.impl(
      "fused_postnorm_add_rmsnorm_dyn_fp4_quant",
      &blackwell_turbo::fused_postnorm_add_rmsnorm_dyn_fp4_quant_cuda);
  m.impl("fused_sigmoid_mul_dyn_fp4_quant", &blackwell_turbo::fused_sigmoid_mul_dyn_fp4_quant_cuda);
  m.impl("nvfp4_embedding_gather", &blackwell_turbo::nvfp4_embedding_gather_cuda);
}
