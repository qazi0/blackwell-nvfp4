#pragma once
// Native SM120a (Blackwell RTX PRO 6000 / RTX 5090) W8A8 INT8 SmoothQuant Swap-AB
// + Split-K GEMM (dp4a.s32.s32 for M=1, mma.sync.aligned.m16n8k32.s32.s8.s8.s32
// for 2 <= M <= 64), Fused RMSNorm * SmoothScale -> Per-Token INT8 Quantize, and
// Fused GateUp + SwiGLU -> INT8 Quantize kernels.
//
// Pure CUDA/PTX header: zero PyTorch, SGLang, or TVM-FFI dependencies.

#include "../common/sm120_common.cuh"

#include <cstddef>
#include <cstdint>

namespace blackwell_nvfp4 {
namespace int8_w8a8 {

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

__device__ __forceinline__ int32_t dp4a_s8(int32_t a, int32_t b, int32_t c) {
  int32_t d;
  asm("dp4a.s32.s32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}

__device__ __forceinline__ void mma_s8_m16n8k32(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t quant_f32x4_to_i8x4(
    float v0, float v1, float v2, float v3, float inv_scale) {
  auto q1 = [&](float v) -> uint32_t {
    float s = fmaxf(-127.0f, fminf(127.0f, v * inv_scale));
    int32_t iv = __float2int_rn(s);
    return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(iv)));
  };
  return q1(v0) | (q1(v1) << 8) | (q1(v2) << 16) | (q1(v3) << 24);
}

// ============================================================================
// Kernel 0: Fused (Optional Residual Add) + RMSNorm * SmoothScale -> Per-Token INT8
//
// Computes y_i = RMSNorm(x + residual)_i * smooth_scale_i (if smooth_scale != nullptr),
// then symmetric dynamic per-token INT8 quantization:
//   act_scale[m] = max(|y|) / 127.0,  out_i8[m, i] = round_clamp(y_i / act_scale[m]).
// ============================================================================
template <bool HAS_RESIDUAL, bool HAS_SMOOTH, bool PDL>
__global__ __launch_bounds__(512) void sm120_int8_rmsnorm_smooth_quant_kernel(
    const bf16_t* __restrict__ x,
    const bf16_t* __restrict__ residual,
    const bf16_t* __restrict__ norm_w,
    const float* __restrict__ smooth_scale,  // optional [H] multiplier (e.g. 1 / s_smooth)
    float eps,
    float inv_h,
    uint32_t H,
    bf16_t* __restrict__ residual_out,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scale) {
  const uint32_t m = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t num_vec8 = H >> 3;

  __shared__ float warp_sums[16];
  __shared__ float warp_amax[16];
  __shared__ float s_buf[8192];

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
      s_buf[(v << 3) + 2 * i] = fx.x;
      s_buf[(v << 3) + 2 * i + 1] = fx.y;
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
  float local_amax = 0.0f;
  for (uint32_t v = tid; v < num_vec8; v += 512u) {
    const uint32_t col = v << 3;
    const uint4 wv = *reinterpret_cast<const uint4*>(norm_w + col);
    const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&wv);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 fw = __bfloat1622float2(bw[i]);
      float y0 = (s_buf[col + 2 * i] * inv_rms) * fw.x;
      float y1 = (s_buf[col + 2 * i + 1] * inv_rms) * fw.y;
      if constexpr (HAS_SMOOTH) {
        y0 *= __ldg(smooth_scale + col + 2 * i);
        y1 *= __ldg(smooth_scale + col + 2 * i + 1);
      }
      s_buf[col + 2 * i] = y0;
      s_buf[col + 2 * i + 1] = y1;
      local_amax = fmaxf(local_amax, fmaxf(fabsf(y0), fabsf(y1)));
    }
  }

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
      out_scale[m] = valid ? (wa * (1.0f / 127.0f)) : 0.0f;
      warp_amax[0] = valid ? (127.0f * rcp_approx(wa)) : 0.0f;
    }
  }
  __syncthreads();

  PDLTriggerSecondary<PDL>();

  const float inv_scale = warp_amax[0];
  for (uint32_t v = tid; v < num_vec8; v += 512u) {
    const uint32_t col = v << 3;
    uint32_t p0 = quant_f32x4_to_i8x4(
        s_buf[col + 0], s_buf[col + 1], s_buf[col + 2], s_buf[col + 3], inv_scale);
    uint32_t p1 = quant_f32x4_to_i8x4(
        s_buf[col + 4], s_buf[col + 5], s_buf[col + 6], s_buf[col + 7], inv_scale);
    *reinterpret_cast<uint2*>(out_i8 + row_off + col) = make_uint2(p0, p1);
  }
}

// ============================================================================
// Kernel 1A: M=1 Ultra-Fast dp4a.s32.s32 INT8 GEMV (Zero SMEM For Weights)
//
// Each warp computes 1 output row (4 rows per 128-thread CTA) using 16-byte
// vectorized global loads with L2::evict_first on streaming weights and 4x
// dp4a.s32.s32 MACs per 16B load. Saturates GDDR7 read bandwidth at M=1.
// ============================================================================
template <bool HAS_RESIDUAL, bool PDL>
__global__ __launch_bounds__(128, 4) void sm120_int8_gemv_dp4a_m1_kernel(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale,
    const int8_t* __restrict__ w_i8,
    const float* __restrict__ w_scale,
    const bf16_t* __restrict__ residual,
    bf16_t* __restrict__ out_bf16,
    uint32_t N,
    uint32_t K) {
  const uint32_t warp = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t row = (blockIdx.x << 2) + warp;
  if (row >= N) return;

  const uint64_t evict_first = make_evict_first_policy();
  const float ws = __ldg(w_scale + row);

  PDLWaitPrimary<PDL>();

  const uint32_t k_vec16 = K >> 4;
  const uint4* w_row = reinterpret_cast<const uint4*>(w_i8 + static_cast<size_t>(row) * K);
  const uint4* a_row = reinterpret_cast<const uint4*>(act_i8);

  int32_t acc = 0;
  for (uint32_t k = lane; k < k_vec16; k += 32u) {
    uint4 wv;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;\n"
        : "=r"(wv.x), "=r"(wv.y), "=r"(wv.z), "=r"(wv.w)
        : "l"(w_row + k), "l"(evict_first));
    // Standard coherent global load for dynamic activations written by upstream PDL stage.
    const uint4 av = a_row[k];
    acc = dp4a_s8(static_cast<int32_t>(wv.x), static_cast<int32_t>(av.x), acc);
    acc = dp4a_s8(static_cast<int32_t>(wv.y), static_cast<int32_t>(av.y), acc);
    acc = dp4a_s8(static_cast<int32_t>(wv.z), static_cast<int32_t>(av.z), acc);
    acc = dp4a_s8(static_cast<int32_t>(wv.w), static_cast<int32_t>(av.w), acc);
  }

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_xor_sync(0xffffffffu, acc, off);
  }

  PDLTriggerSecondary<PDL>();

  if (lane == 0) {
    const float as = act_scale[0];
    float val = static_cast<float>(acc) * (as * ws);
    // Load dynamic residual strictly after PDLWaitPrimary via coherent global load.
    if constexpr (HAS_RESIDUAL) {
      val += __bfloat162float(residual[row]);
    }
    out_bf16[row] = __float2bfloat16_rn(val);
  }
}

// ============================================================================
// Kernel 1B: Native s8 Tensor Core Swap-AB + Split-K GEMM (2 <= M <= 64)
// ============================================================================
template <uint32_t NT, uint32_t SPLIT_K, bool PDL>
__global__ __launch_bounds__(128, 3) void sm120_int8_swapab_mma_kernel(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale,
    const int8_t* __restrict__ w_i8,
    const float* __restrict__ w_scale,
    float* __restrict__ partials,
    bf16_t* __restrict__ out_bf16,
    uint32_t M,
    uint32_t N,
    uint32_t K) {
  static_assert(NT == 1 || NT == 2 || NT == 4 || NT == 8);
  constexpr uint32_t BK = 128u;
  constexpr uint32_t M_TILE = NT * 8u;

  struct SmemLayout {
    alignas(16) uint8_t sW[2][64 * BK];
    alignas(16) uint8_t sB[2][M_TILE * BK];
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
  const uint32_t ld_row = tid >> 3;
  const uint32_t ld_col16 = tid & 7u;
  const int8_t* gW_base = w_i8 + static_cast<size_t>(n0 + ld_row) * K + (ld_col16 << 4);

  auto issue_weights = [&](uint32_t k128, uint32_t buf) {
    const size_t k_off = static_cast<size_t>(k128) << 7;
    const uint32_t sW_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem.sW[buf]));
    #pragma unroll
    for (uint32_t pass = 0; pass < 4u; ++pass) {
      const uint32_t r = (pass << 4) + ld_row;
      cp_async_16B_evict_first(
          sW_base + swizzle_128B(r, ld_col16),
          gW_base + static_cast<size_t>(pass << 4) * K + k_off,
          evict_first);
    }
  };

  auto issue_acts_and_commit = [&](uint32_t k128, uint32_t buf) {
    const size_t k_off = static_cast<size_t>(k128) << 7;
    const uint32_t sB_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem.sB[buf]));
    #pragma unroll
    for (uint32_t r_pass = 0; r_pass < M_TILE; r_pass += 16u) {
      const uint32_t tok = r_pass + ld_row;
      if (tok < M_TILE) {
        const uint32_t bytes = (tok < M) ? 16u : 0u;
        const int8_t* src = act_i8 + static_cast<size_t>(bytes ? tok : 0u) * K + k_off + (ld_col16 << 4);
        cp_async_16B_pred_zero(sB_base + swizzle_128B(tok, ld_col16), src, bytes);
      }
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  if (st_count > 0u) issue_weights(st_begin, 0u);
  PDLWaitPrimary<PDL>();
  if (st_count > 0u) issue_acts_and_commit(st_begin, 0u);

  const uint32_t a_row = (warp << 4) + (lane & 15u);
  const uint32_t a_col_hi = lane >> 4;
  const uint32_t b_tok_in8 = lane & 7u;
  const uint32_t b_col_hi = (lane >> 3) & 1u;

  int32_t acc[NT][4];
  #pragma unroll
  for (uint32_t nt = 0; nt < NT; ++nt) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) acc[nt][j] = 0;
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

    const uint32_t sW_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem.sW[buf]));
    const uint32_t sB_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem.sB[buf]));

    #pragma unroll
    for (uint32_t ik = 0; ik < 4u; ++ik) {
      uint32_t a0, a1, a2, a3;
      ldmatrix_x4(a0, a1, a2, a3, sW_base + swizzle_128B(a_row, (ik << 1) + a_col_hi));
      const uint32_t b_col16 = (ik << 1) + b_col_hi;
      #pragma unroll
      for (uint32_t nt = 0; nt < NT; ++nt) {
        uint32_t b0, b1;
        ldmatrix_x2(b0, b1, sB_base + swizzle_128B((nt << 3) + b_tok_in8, b_col16));
        mma_s8_m16n8k32(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], a0, a1, a2, a3, b0, b1);
      }
    }
    __syncthreads();
  }

  PDLTriggerSecondary<PDL>();

  const uint32_t row0 = n0 + (warp << 4) + g;
  const uint32_t row8 = row0 + 8u;

  if constexpr (SPLIT_K == 1u) {
    if (out_bf16 != nullptr) {
      const float ws0 = __ldg(w_scale + row0);
      const float ws8 = __ldg(w_scale + row8);
      #pragma unroll
      for (uint32_t nt = 0; nt < NT; ++nt) {
        const uint32_t tok0 = (nt << 3) + (t << 1);
        const uint32_t tok1 = tok0 + 1u;
        if (tok0 < M) {
          const float as0 = __ldg(act_scale + tok0);
          out_bf16[static_cast<size_t>(tok0) * N + row0] = __float2bfloat16_rn(static_cast<float>(acc[nt][0]) * as0 * ws0);
          out_bf16[static_cast<size_t>(tok0) * N + row8] = __float2bfloat16_rn(static_cast<float>(acc[nt][2]) * as0 * ws8);
        }
        if (tok1 < M) {
          const float as1 = __ldg(act_scale + tok1);
          out_bf16[static_cast<size_t>(tok1) * N + row0] = __float2bfloat16_rn(static_cast<float>(acc[nt][1]) * as1 * ws0);
          out_bf16[static_cast<size_t>(tok1) * N + row8] = __float2bfloat16_rn(static_cast<float>(acc[nt][3]) * as1 * ws8);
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
      partials[sk_base + static_cast<size_t>(tok0) * N + row0] = static_cast<float>(acc[nt][0]);
      partials[sk_base + static_cast<size_t>(tok0) * N + row8] = static_cast<float>(acc[nt][2]);
    }
    if (tok1 < M) {
      partials[sk_base + static_cast<size_t>(tok1) * N + row0] = static_cast<float>(acc[nt][1]);
      partials[sk_base + static_cast<size_t>(tok1) * N + row8] = static_cast<float>(acc[nt][3]);
    }
  }
}

template <uint32_t SPLIT_K, bool HAS_RESIDUAL, bool PDL>
__global__ void sm120_int8_splitk_reduce_kernel(
    const float* __restrict__ partials,
    const float* __restrict__ act_scale,
    const float* __restrict__ w_scale,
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
  const uint32_t elem = idx << 2;
  const uint32_t tok = elem / N;
  const uint32_t col = elem % N;
  const float as = __ldg(act_scale + tok);
  const float4 ws = *reinterpret_cast<const float4*>(w_scale + col);
  sum.x *= as * ws.x;
  sum.y *= as * ws.y;
  sum.z *= as * ws.z;
  sum.w *= as * ws.w;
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
// Kernel 2: Fused GateUp + SwiGLU -> INT8 Quantize (Static Scale Or BF16 Out)
// ============================================================================
template <uint32_t NT, bool EMIT_INT8, bool PDL>
__global__ __launch_bounds__(128, 3) void sm120_int8_fused_gate_up_swiglu_kernel(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale,
    const int8_t* __restrict__ w_i8,         // [2 * N_OUT, K]
    const float* __restrict__ w_scale,       // [2 * N_OUT]
    const float* __restrict__ down_in_scale_inv_ptr,  // static 1 / down_scale (when EMIT_INT8)
    void* __restrict__ out_ptr,              // int8_t* (EMIT_INT8) or bf16_t*
    uint32_t M,
    uint32_t N_OUT,
    uint32_t K) {
  static_assert(NT == 1 || NT == 2 || NT == 4 || NT == 8);
  constexpr uint32_t BK = 128u;
  constexpr uint32_t M_TILE = NT * 8u;

  union SmemUnion {
    struct {
      alignas(16) uint8_t sW[2][64 * BK];
      alignas(16) uint8_t sB[2][M_TILE * BK];
    } main;
    struct {
      alignas(16) float up_exch[2][NT][4][32];
    } epi;
  };
  __shared__ SmemUnion smem;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t g = lane >> 2;
  const uint32_t t = lane & 3u;
  const uint32_t n0 = blockIdx.x << 5;  // 32 output cols per CTA (32 gate + 32 up)
  const uint32_t num_k128 = K >> 7;
  const size_t UP_W_OFF = static_cast<size_t>(N_OUT) * K;
  const uint64_t evict_first = make_evict_first_policy();

  const uint32_t ld_row = tid >> 3;  // 0..15
  const uint32_t ld_col16 = tid & 7u;
  const int8_t* gW_gate = w_i8 + static_cast<size_t>(n0 + ld_row) * K + (ld_col16 << 4);
  const int8_t* gW_up = gW_gate + UP_W_OFF;

  auto issue_weights = [&](uint32_t k128, uint32_t buf) {
    const size_t k_off = static_cast<size_t>(k128) << 7;
    const uint32_t sW_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem.main.sW[buf]));
    #pragma unroll
    for (uint32_t pass = 0; pass < 2u; ++pass) {
      const uint32_t r32 = (pass << 4) + ld_row;
      const size_t row_off = static_cast<size_t>(pass << 4) * K + k_off;
      cp_async_16B_evict_first(sW_base + swizzle_128B(r32, ld_col16), gW_gate + row_off, evict_first);
      cp_async_16B_evict_first(sW_base + swizzle_128B(32u + r32, ld_col16), gW_up + row_off, evict_first);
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
        const int8_t* src = act_i8 + static_cast<size_t>(bytes ? tok : 0u) * K + k_off + (ld_col16 << 4);
        cp_async_16B_pred_zero(sB_base + swizzle_128B(tok, ld_col16), src, bytes);
      }
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  issue_weights(0u, 0u);
  PDLWaitPrimary<PDL>();
  issue_acts_and_commit(0u, 0u);

  const uint32_t a_row = (warp << 4) + (lane & 15u);
  const uint32_t a_col_hi = lane >> 4;
  const uint32_t b_tok_in8 = lane & 7u;
  const uint32_t b_col_hi = (lane >> 3) & 1u;

  int32_t acc[NT][4];
  #pragma unroll
  for (uint32_t nt = 0; nt < NT; ++nt) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) acc[nt][j] = 0;
  }

  #pragma unroll 1
  for (uint32_t k128 = 0; k128 < num_k128; ++k128) {
    const uint32_t buf = k128 & 1u;
    if (k128 + 1u < num_k128) {
      issue_weights(k128 + 1u, buf ^ 1u);
      issue_acts_and_commit(k128 + 1u, buf ^ 1u);
      asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __syncthreads();

    const uint32_t sW_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem.main.sW[buf]));
    const uint32_t sB_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem.main.sB[buf]));
    #pragma unroll
    for (uint32_t ik = 0; ik < 4u; ++ik) {
      uint32_t a0, a1, a2, a3;
      ldmatrix_x4(a0, a1, a2, a3, sW_base + swizzle_128B(a_row, (ik << 1) + a_col_hi));
      const uint32_t b_col16 = (ik << 1) + b_col_hi;
      #pragma unroll
      for (uint32_t nt = 0; nt < NT; ++nt) {
        uint32_t b0, b1;
        ldmatrix_x2(b0, b1, sB_base + swizzle_128B((nt << 3) + b_tok_in8, b_col16));
        mma_s8_m16n8k32(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], a0, a1, a2, a3, b0, b1);
      }
    }
    __syncthreads();
  }

  PDLTriggerSecondary<PDL>();

  if (warp >= 2u) {
    const uint32_t ws = warp - 2u;
    const uint32_t ur0 = N_OUT + n0 + (ws << 4) + g;
    const uint32_t ur8 = ur0 + 8u;
    const float wsu0 = __ldg(w_scale + ur0);
    const float wsu8 = __ldg(w_scale + ur8);
    #pragma unroll
    for (uint32_t nt = 0; nt < NT; ++nt) {
      const uint32_t tok0 = (nt << 3) + (t << 1);
      const uint32_t tok1 = tok0 + 1u;
      const float a0s = (tok0 < M) ? __ldg(act_scale + tok0) : 0.0f;
      const float a1s = (tok1 < M) ? __ldg(act_scale + tok1) : 0.0f;
      smem.epi.up_exch[ws][nt][0][lane] = static_cast<float>(acc[nt][0]) * a0s * wsu0;
      smem.epi.up_exch[ws][nt][1][lane] = static_cast<float>(acc[nt][1]) * a1s * wsu0;
      smem.epi.up_exch[ws][nt][2][lane] = static_cast<float>(acc[nt][2]) * a0s * wsu8;
      smem.epi.up_exch[ws][nt][3][lane] = static_cast<float>(acc[nt][3]) * a1s * wsu8;
    }
  }
  __syncthreads();

  if (warp < 2u) {
    const uint32_t gr0 = n0 + (warp << 4) + g;
    const uint32_t gr8 = gr0 + 8u;
    const float wsg0 = __ldg(w_scale + gr0);
    const float wsg8 = __ldg(w_scale + gr8);
    const float down_inv = (EMIT_INT8 && down_in_scale_inv_ptr != nullptr) ? __ldg(down_in_scale_inv_ptr) : 1.0f;

    #pragma unroll
    for (uint32_t nt = 0; nt < NT; ++nt) {
      const uint32_t tok0 = (nt << 3) + (t << 1);
      const uint32_t tok1 = tok0 + 1u;
      const float a0s = (tok0 < M) ? __ldg(act_scale + tok0) : 0.0f;
      const float a1s = (tok1 < M) ? __ldg(act_scale + tok1) : 0.0f;
      const float u0 = smem.epi.up_exch[warp][nt][0][lane];
      const float u1 = smem.epi.up_exch[warp][nt][1][lane];
      const float u2 = smem.epi.up_exch[warp][nt][2][lane];
      const float u3 = smem.epi.up_exch[warp][nt][3][lane];

      if (tok0 < M) {
        const float y0 = fast_silu_mul(static_cast<float>(acc[nt][0]) * a0s * wsg0, u0);
        const float y8 = fast_silu_mul(static_cast<float>(acc[nt][2]) * a0s * wsg8, u2);
        if constexpr (EMIT_INT8) {
          int8_t* oi = static_cast<int8_t*>(out_ptr);
          oi[static_cast<size_t>(tok0) * N_OUT + gr0] =
              static_cast<int8_t>(__float2int_rn(fmaxf(-127.0f, fminf(127.0f, y0 * down_inv))));
          oi[static_cast<size_t>(tok0) * N_OUT + gr8] =
              static_cast<int8_t>(__float2int_rn(fmaxf(-127.0f, fminf(127.0f, y8 * down_inv))));
        } else {
          bf16_t* ob = static_cast<bf16_t*>(out_ptr);
          ob[static_cast<size_t>(tok0) * N_OUT + gr0] = __float2bfloat16_rn(y0);
          ob[static_cast<size_t>(tok0) * N_OUT + gr8] = __float2bfloat16_rn(y8);
        }
      }
      if (tok1 < M) {
        const float y0 = fast_silu_mul(static_cast<float>(acc[nt][1]) * a1s * wsg0, u1);
        const float y8 = fast_silu_mul(static_cast<float>(acc[nt][3]) * a1s * wsg8, u3);
        if constexpr (EMIT_INT8) {
          int8_t* oi = static_cast<int8_t*>(out_ptr);
          oi[static_cast<size_t>(tok1) * N_OUT + gr0] =
              static_cast<int8_t>(__float2int_rn(fmaxf(-127.0f, fminf(127.0f, y0 * down_inv))));
          oi[static_cast<size_t>(tok1) * N_OUT + gr8] =
              static_cast<int8_t>(__float2int_rn(fmaxf(-127.0f, fminf(127.0f, y8 * down_inv))));
        } else {
          bf16_t* ob = static_cast<bf16_t*>(out_ptr);
          ob[static_cast<size_t>(tok1) * N_OUT + gr0] = __float2bfloat16_rn(y0);
          ob[static_cast<size_t>(tok1) * N_OUT + gr8] = __float2bfloat16_rn(y8);
        }
      }
    }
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
  const uint32_t target_slots = 3u * get_sm_count(device_id);
  if (grid_x * 4u <= target_slots && num_k128 >= 8u && fits(4u)) return 4u;
  if (grid_x * 3u <= target_slots && num_k128 >= 6u && fits(3u)) return 3u;
  if (grid_x * 2u <= target_slots && num_k128 >= 4u && fits(2u)) return 2u;
  return 1u;
}

inline cudaError_t launch_int8_rmsnorm_smooth_quant(
    const bf16_t* x,
    const bf16_t* residual,
    const bf16_t* norm_w,
    const float* smooth_scale,
    float eps,
    uint32_t M,
    uint32_t H,
    bf16_t* residual_out,
    int8_t* out_i8,
    float* out_scale,
    cudaStream_t stream) {
  const float inv_h = 1.0f / static_cast<float>(H);
  auto go = [&]<bool HAS_RES, bool HAS_SM>() -> cudaError_t {
    return launch_kernel_pdl(
        dim3(M), dim3(512), stream, true,
        sm120_int8_rmsnorm_smooth_quant_kernel<HAS_RES, HAS_SM, true>,
        x, residual, norm_w, smooth_scale, eps, inv_h, H, residual_out, out_i8, out_scale);
  };
  const bool hr = (residual != nullptr);
  const bool hs = (smooth_scale != nullptr);
  if (hr && hs) return go.template operator()<true, true>();
  if (hr)       return go.template operator()<true, false>();
  if (hs)       return go.template operator()<false, true>();
  return go.template operator()<false, false>();
}

inline cudaError_t launch_int8_swapab_gemm(
    const int8_t* act_i8,
    const float* act_scale,
    const int8_t* w_i8,
    const float* w_scale,
    const bf16_t* residual,
    float* partials,
    int64_t partials_numel,
    bf16_t* out,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    int device_id,
    cudaStream_t stream) {
  const bool has_res = (residual != nullptr);
  // M == 1 fast path: dp4a.s32.s32 GEMV (zero SMEM weight staging, 95%+ GDDR7 BW).
  if (M == 1u) {
    const dim3 grid((N + 3u) >> 2);
    if (has_res) {
      return launch_kernel_pdl(
          grid, dim3(128), stream, true,
          sm120_int8_gemv_dp4a_m1_kernel<true, true>,
          act_i8, act_scale, w_i8, w_scale, residual, out, N, K);
    }
    return launch_kernel_pdl(
        grid, dim3(128), stream, true,
        sm120_int8_gemv_dp4a_m1_kernel<false, true>,
        act_i8, act_scale, w_i8, w_scale, static_cast<const bf16_t*>(nullptr), out, N, K);
  }

  const uint32_t grid_x = N >> 6;
  const uint32_t num_k128 = K >> 7;
  const uint32_t sk = select_split_k(grid_x, num_k128, partials_numel, M, N, device_id);
  const uint32_t total_vec4 = (M * N) >> 2;

  auto go = [&]<uint32_t NT, uint32_t SK>() -> cudaError_t {
    constexpr auto fn = sm120_int8_swapab_mma_kernel<NT, SK, true>;
    ensure_max_shared_carveout<fn>(stream);
    if constexpr (SK == 1u) {
      if (!has_res) {
        return launch_kernel_pdl(
            dim3(grid_x, 1), dim3(128), stream, true, fn,
            act_i8, act_scale, w_i8, w_scale, static_cast<float*>(nullptr), out, M, N, K);
      }
    }
    cudaError_t err = launch_kernel_pdl(
        dim3(grid_x, SK), dim3(128), stream, true, fn,
        act_i8, act_scale, w_i8, w_scale, partials, static_cast<bf16_t*>(nullptr), M, N, K);
    if (err != cudaSuccess) return err;
    if (has_res) {
      return launch_kernel_pdl(
          dim3((total_vec4 + 255u) / 256u), dim3(256), stream, true,
          sm120_int8_splitk_reduce_kernel<SK, true, true>,
          static_cast<const float*>(partials), act_scale, w_scale, residual, out, M, N);
    }
    return launch_kernel_pdl(
        dim3((total_vec4 + 255u) / 256u), dim3(256), stream, true,
        sm120_int8_splitk_reduce_kernel<SK, false, true>,
        static_cast<const float*>(partials), act_scale, w_scale,
        static_cast<const bf16_t*>(nullptr), out, M, N);
  };

  auto dispatch_sk = [&]<uint32_t NT>() -> cudaError_t {
    if (sk == 4u) return go.template operator()<NT, 4>();
    if (sk == 3u) return go.template operator()<NT, 3>();
    if (sk == 2u) return go.template operator()<NT, 2>();
    return go.template operator()<NT, 1>();
  };

  if (M <= 8u)       return dispatch_sk.template operator()<1>();
  else if (M <= 16u) return dispatch_sk.template operator()<2>();
  else if (M <= 32u) return dispatch_sk.template operator()<4>();
  return dispatch_sk.template operator()<8>();
}

inline cudaError_t launch_int8_fused_gate_up_swiglu(
    const int8_t* act_i8,
    const float* act_scale,
    const int8_t* w_i8,
    const float* w_scale,
    const float* down_in_scale_inv,
    bool emit_int8,
    void* out_ptr,
    uint32_t M,
    uint32_t N_OUT,
    uint32_t K,
    cudaStream_t stream) {
  const dim3 grid(N_OUT >> 5);
  auto go = [&]<uint32_t NT, bool EMIT_I8>() -> cudaError_t {
    constexpr auto fn = sm120_int8_fused_gate_up_swiglu_kernel<NT, EMIT_I8, true>;
    ensure_max_shared_carveout<fn>(stream);
    return launch_kernel_pdl(
        grid, dim3(128), stream, true, fn,
        act_i8, act_scale, w_i8, w_scale, down_in_scale_inv, out_ptr, M, N_OUT, K);
  };
  auto dispatch_emit = [&]<uint32_t NT>() -> cudaError_t {
    return emit_int8 ? go.template operator()<NT, true>() : go.template operator()<NT, false>();
  };
  if (M <= 8u)       return dispatch_emit.template operator()<1>();
  else if (M <= 16u) return dispatch_emit.template operator()<2>();
  else if (M <= 32u) return dispatch_emit.template operator()<4>();
  return dispatch_emit.template operator()<8>();
}

// ============================================================================
// Kernel 0B: Standalone Per-Token Dynamic BF16 -> INT8 Symmetric Quantization
//   Enables PDL-chained BF16 -> INT8 -> dp4a/s8 GEMM for SGLang/vLLM W8A8Int8
//   linear layers when activations arrive in BF16. Supports arbitrary K % 8 == 0.
// ============================================================================
template <bool PDL>
__global__ __launch_bounds__(256) void sm120_int8_per_token_quant_kernel(
    const bf16_t* __restrict__ x,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scale,
    uint32_t K) {
  const uint32_t m = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t num_vec8 = K >> 3;
  const size_t row_off = static_cast<size_t>(m) * K;

  __shared__ float s_warp_amax[8];

  PDLWaitPrimary<PDL>();

  float local_amax = 0.0f;
  for (uint32_t v = tid; v < num_vec8; v += 256u) {
    const uint4 xv = *reinterpret_cast<const uint4*>(x + row_off + (v << 3));
    const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&xv);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 fx = __bfloat1622float2(bx[i]);
      local_amax = fmaxf(local_amax, fmaxf(fabsf(fx.x), fabsf(fx.y)));
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_amax = fmaxf(local_amax, __shfl_xor_sync(0xffffffffu, local_amax, off));
  }
  if (lane == 0u) s_warp_amax[warp] = local_amax;
  __syncthreads();

  if (warp == 0u) {
    float wa = (lane < 8u) ? s_warp_amax[lane] : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      wa = fmaxf(wa, __shfl_xor_sync(0xffffffffu, wa, off));
    }
    if (lane == 0u) {
      const bool valid = (wa >= 1.0e-30f);
      out_scale[m] = valid ? (wa * (1.0f / 127.0f)) : 0.0f;
      s_warp_amax[0] = valid ? (127.0f * rcp_approx(wa)) : 0.0f;
    }
  }
  __syncthreads();

  PDLTriggerSecondary<PDL>();

  const float inv_scale = s_warp_amax[0];
  for (uint32_t v = tid; v < num_vec8; v += 256u) {
    const uint4 xv = *reinterpret_cast<const uint4*>(x + row_off + (v << 3));
    const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const float2 f0 = __bfloat1622float2(bx[0]);
    const float2 f1 = __bfloat1622float2(bx[1]);
    const float2 f2 = __bfloat1622float2(bx[2]);
    const float2 f3 = __bfloat1622float2(bx[3]);
    const uint32_t p0 = quant_f32x4_to_i8x4(f0.x, f0.y, f1.x, f1.y, inv_scale);
    const uint32_t p1 = quant_f32x4_to_i8x4(f2.x, f2.y, f3.x, f3.y, inv_scale);
    *reinterpret_cast<uint2*>(out_i8 + row_off + (v << 3)) = make_uint2(p0, p1);
  }
}

inline cudaError_t launch_int8_per_token_quant(
    const bf16_t* x,
    int8_t* out_i8,
    float* out_scale,
    uint32_t M,
    uint32_t K,
    cudaStream_t stream) {
  return launch_kernel_pdl(
      dim3(M), dim3(256), stream, true,
      sm120_int8_per_token_quant_kernel<true>,
      x, out_i8, out_scale, K);
}

template <uint32_t NT>
inline void init_carveouts_nt() {
  ensure_max_shared_carveout<sm120_int8_swapab_mma_kernel<NT, 1, true>>();
  ensure_max_shared_carveout<sm120_int8_swapab_mma_kernel<NT, 2, true>>();
  ensure_max_shared_carveout<sm120_int8_swapab_mma_kernel<NT, 3, true>>();
  ensure_max_shared_carveout<sm120_int8_swapab_mma_kernel<NT, 4, true>>();
  ensure_max_shared_carveout<sm120_int8_fused_gate_up_swiglu_kernel<NT, false, true>>();
  ensure_max_shared_carveout<sm120_int8_fused_gate_up_swiglu_kernel<NT, true, true>>();
}

inline void init_carveouts() {
  warm_sm_counts();
  init_carveouts_nt<1>();
  init_carveouts_nt<2>();
  init_carveouts_nt<4>();
  init_carveouts_nt<8>();
}

}  // namespace int8_w8a8
}  // namespace blackwell_nvfp4
