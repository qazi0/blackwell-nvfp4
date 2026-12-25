#pragma once
// Opt-In Layer 12 TEAL Block-16/64 Activation Sparsity Kernels for SM120a (Blackwell).
//
// Provides:
//   1. sm120_teal_block_mask_and_quant_kernel:
//      Fused BF16 -> block-16 or block-64 amax >= tau bitmask + NVFP4 128x4 swizzled
//      quantization + compacted active k64 tile index list (zero host syncs).
//   2. sm120_teal_self_draft_mask_kernel:
//      Computes quantile threshold tau for target_sparsity (e.g. 0.50 for 100% lossless
//      Layer 8 TEAL-50% self-speculative drafting where draft runs sparse and target
//      verifies 100% dense), outputting tau_out, block_mask_bits, active_k64_ids, and
//      num_active_k64 with zero host syncs.
//   3. sm120_teal_sparse_w4a4_gemm_kernel:
//      SM120a Swap-AB + Split-K NVFP4 GEMM (1 <= M <= 16) that loops ONLY over
//      active_k64_ids[0 .. num_active_k64[0] - 1], completely skipping DRAM loads of
//      inactive w_fp4 (32B-aligned per row) and w_sf (128x4 swizzled) K-tiles!
//
// Pure CUDA/PTX header: zero PyTorch, SGLang, or TVM-FFI dependencies.
// 100% CUDA-graph safe: fixed grid, device-side active count, zero host syncs.

#include "../common/sm120_common.cuh"

#include <cfloat>
#include <cstddef>
#include <cstdint>

namespace blackwell_turbo {
namespace teal {

constexpr uint32_t kMaxTealM = 16u;
constexpr uint32_t kMaxTealK = 32768u;
constexpr uint32_t kMaxK64Tiles = kMaxTealK / 64u;  // 512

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

__device__ __forceinline__ void cp_async_16B_evict_first_256B(
    uint32_t smem_addr, const void* gmem_ptr, uint64_t policy) {
  asm volatile(
      "cp.async.cg.shared.global.L2::cache_hint.L2::256B [%0], [%1], 16, %2;\n"
      :: "r"(smem_addr), "l"(gmem_ptr), "l"(policy)
      : "memory");
}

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

__device__ __forceinline__ void cp_async_4B_plain(uint32_t smem_addr, const void* gmem_ptr) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void cp_async_4B_pred_zero(
    uint32_t smem_addr, const void* gmem_ptr, uint32_t src_bytes) {
  asm volatile(
      "cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
      :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes)
      : "memory");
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

// Conflict-free XOR swizzle for 32-byte (BK=64 FP4) SMEM rows.
__device__ __forceinline__ uint32_t swizzle_32B(uint32_t row, uint32_t col16) {
  return (row << 5) + ((col16 ^ ((row >> 2) & 1u)) << 4);
}

// Blackwell 128x4 swizzled NVFP4 scale-factor byte offset (matches sm120_nvfp4_swapab.cuh).
__device__ __forceinline__ size_t sf_offset_128x4(uint32_t row, uint32_t group, uint32_t K_sf_pad) {
  const size_t block_n = row >> 7;
  const size_t block_k = group >> 2;
  const size_t r_mod32 = row & 31u;
  const size_t r_div32 = (row >> 5) & 3u;
  const size_t g_mod4 = group & 3u;
  return block_n * (static_cast<size_t>(128) * K_sf_pad)
       + (block_k << 9)
       + (r_mod32 << 4)
       + (r_div32 << 2)
       + g_mod4;
}

__device__ __forceinline__ uint8_t cvt_f32_to_e4m3(float v) {
  uint16_t q;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(q) : "f"(0.0f), "f"(v));
  return static_cast<uint8_t>(q & 0xffu);
}

__device__ __forceinline__ float decode_e4m3_pos(uint8_t b) {
  uint8_t clean = b & 0x7fu;
  if (clean == 0x7fu) clean = 0x7eu;
  __nv_fp8_e4m3 fp8_v;
  fp8_v.__x = clean;
  return static_cast<float>(fp8_v);
}

__device__ __forceinline__ uint8_t quant_f32_pair_to_e2m1x2(float v0, float v1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  uint16_t packed = 0u;
  asm("{\n"
      "  .reg .b8 q;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 q, %1, %2;\n"
      "  cvt.u16.u8 %0, q;\n"
      "}\n"
      : "=h"(packed)
      : "f"(v1), "f"(v0));
  return static_cast<uint8_t>(packed & 0xffu);
#else
  auto q1 = [](float x) -> uint8_t {
    const uint8_t s = (x < 0.0f) ? 8u : 0u;
    const float a = fabsf(x);
    uint8_t code;
    if (a < 0.25f) code = 0u;
    else if (a < 0.75f) code = 1u;
    else if (a < 1.25f) code = 2u;
    else if (a < 1.75f) code = 3u;
    else if (a < 2.5f) code = 4u;
    else if (a < 3.5f) code = 5u;
    else if (a < 5.0f) code = 6u;
    else code = 7u;
    return static_cast<uint8_t>(s | code);
  };
  return static_cast<uint8_t>(q1(v0) | (q1(v1) << 4));
#endif
}

// ============================================================================
// Kernel 1: Parallel 512-Thread TEAL Mask & Quantile Generator
//   - Fixed-tau mode (USE_QUANTILE=false): compares per-block amax >= tau
//   - Self-draft quantile mode (USE_QUANTILE=true): parallelizes 24-step
//     quantile bisection across all 512 threads (< 1 us vs 49,152 serial iters)
//   - Uses atomicOr on 16-word s_k64_mask (zero BLOCK16 non-atomic UB) and
//     parallel __popc prefix-sum compaction of active_k64_ids in ascending order
// ============================================================================
template <bool BLOCK16, bool USE_QUANTILE, bool PDL>
__global__ __launch_bounds__(512) void sm120_teal_mask_kernel(
    const bf16_t* __restrict__ x,          // [M, K]
    float tau_or_sparsity,                 // fixed tau when !USE_QUANTILE, else target_sparsity
    uint32_t M,
    uint32_t K,
    uint32_t* __restrict__ block_mask_bits,// [ceil(num_blocks / 32)]
    int32_t* __restrict__ active_k64_ids,  // [K / 64]
    int32_t* __restrict__ num_active_k64,  // [1]
    float* __restrict__ tau_out) {         // optional [1]
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t num_k64 = K >> 6;
  const uint32_t num_blocks = BLOCK16 ? (K >> 4) : num_k64;
  const uint32_t num_words = (num_blocks + 31u) >> 5;
  const uint32_t num_k64_words = (num_k64 + 31u) >> 5;

  __shared__ float s_amax[kMaxK64Tiles * 4u];        // up to 2048 floats = 8 KiB
  __shared__ uint32_t s_mask_words[kMaxK64Tiles / 8u];
  __shared__ uint32_t s_k64_mask[kMaxK64Tiles / 32u];  // 16 words = 512 k64 tiles
  __shared__ uint32_t s_k64_word_off[16];
  __shared__ float s_warp_max[16];
  __shared__ uint32_t s_warp_cnt[16];
  __shared__ float s_hi;
  __shared__ uint32_t s_pruned_total;
  __shared__ float s_tau;

  PDLWaitPrimary<PDL>();

  if (tid < num_words) s_mask_words[tid] = 0u;
  if (tid < 16u) s_k64_mask[tid] = 0u;

  // 1. Measure per-block amax across all M tokens in parallel across 512 threads.
  float local_hi = 0.0f;
  const uint32_t blk_len = BLOCK16 ? 16u : 64u;
  const uint32_t n_vec8 = blk_len >> 3;
  for (uint32_t b = tid; b < num_blocks; b += 512u) {
    float a = 0.0f;
    for (uint32_t m = 0u; m < M; ++m) {
      const bf16_t* ptr = x + static_cast<size_t>(m) * K + static_cast<size_t>(b) * blk_len;
      for (uint32_t v = 0u; v < n_vec8; ++v) {
        const uint4 xv = *reinterpret_cast<const uint4*>(ptr + (v << 3));
        const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&xv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          float2 fx = __bfloat1622float2(bx[i]);
          a = fmaxf(a, fmaxf(fabsf(fx.x), fabsf(fx.y)));
        }
      }
    }
    s_amax[b] = a;
    local_hi = fmaxf(local_hi, a);
  }
  __syncthreads();

  float tau = tau_or_sparsity;
  if constexpr (USE_QUANTILE) {
    // 2A. Parallel 512-thread max reduction for bisection upper bound hi.
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      local_hi = fmaxf(local_hi, __shfl_xor_sync(0xffffffffu, local_hi, off));
    }
    if (lane == 0u) s_warp_max[warp] = local_hi;
    __syncthreads();
    if (warp == 0u) {
      float wh = (lane < 16u) ? s_warp_max[lane] : 0.0f;
      #pragma unroll
      for (int off = 8; off > 0; off >>= 1) {
        wh = fmaxf(wh, __shfl_xor_sync(0xffffffffu, wh, off));
      }
      if (lane == 0u) s_hi = wh;
    }
    __syncthreads();

    float hi = s_hi;
    tau = 0.0f;
    if (tau_or_sparsity > 0.0f && hi > 0.0f) {
      const uint32_t target_pruned =
          static_cast<uint32_t>(tau_or_sparsity * static_cast<float>(num_blocks));
      float lo = 0.0f;
      // 2B. Parallel 512-thread 24-step quantile bisection (<= 4 blocks/thread/iter).
      for (int it = 0; it < 24; ++it) {
        const float mid = 0.5f * (lo + hi);
        uint32_t local_pruned = 0u;
        for (uint32_t b = tid; b < num_blocks; b += 512u) {
          if (s_amax[b] < mid) ++local_pruned;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          local_pruned += __shfl_xor_sync(0xffffffffu, local_pruned, off);
        }
        if (lane == 0u) s_warp_cnt[warp] = local_pruned;
        __syncthreads();
        if (warp == 0u) {
          uint32_t wc = (lane < 16u) ? s_warp_cnt[lane] : 0u;
          #pragma unroll
          for (int off = 8; off > 0; off >>= 1) {
            wc += __shfl_xor_sync(0xffffffffu, wc, off);
          }
          if (lane == 0u) s_pruned_total = wc;
        }
        __syncthreads();
        if (s_pruned_total < target_pruned) {
          lo = mid;
        } else {
          hi = mid;
        }
      }
      tau = hi;
    }
    if (tid == 0u) {
      s_tau = tau;
      if (tau_out != nullptr) tau_out[0] = tau;
    }
    __syncthreads();
    tau = s_tau;
  } else {
    if (tid == 0u && tau_out != nullptr) {
      tau_out[0] = tau;
    }
  }

  // 3. Atomic block mask and atomic k64-tile bitmask population (zero BLOCK16 data race).
  for (uint32_t b = tid; b < num_blocks; b += 512u) {
    if (tau <= 0.0f || s_amax[b] >= tau) {
      atomicOr(&s_mask_words[b >> 5], 1u << (b & 31u));
      const uint32_t k64 = BLOCK16 ? (b >> 2) : b;
      atomicOr(&s_k64_mask[k64 >> 5], 1u << (k64 & 31u));
    }
  }
  __syncthreads();

  if (tid < num_words) {
    block_mask_bits[tid] = s_mask_words[tid];
  }

  // 4. Parallel __popc exclusive scan over 16 k64-mask words -> ascending active_k64_ids.
  if (warp == 0u) {
    const uint32_t cnt = (lane < num_k64_words) ? static_cast<uint32_t>(__popc(s_k64_mask[lane])) : 0u;
    uint32_t incl = cnt;
    #pragma unroll
    for (int off = 1; off < 16; off <<= 1) {
      const uint32_t up = __shfl_up_sync(0xffffffffu, incl, off);
      if (lane >= static_cast<uint32_t>(off)) incl += up;
    }
    if (lane < 16u) {
      s_k64_word_off[lane] = incl - cnt;
    }
    if (lane == 15u) {
      num_active_k64[0] = static_cast<int32_t>(incl);
    }
  }
  __syncthreads();

  if (tid < num_k64) {
    const uint32_t w = tid >> 5;
    const uint32_t bit = tid & 31u;
    const uint32_t word = s_k64_mask[w];
    if ((word >> bit) & 1u) {
      const uint32_t lower_mask = (bit == 0u) ? 0u : ((1u << bit) - 1u);
      const uint32_t out_idx = s_k64_word_off[w] + static_cast<uint32_t>(__popc(word & lower_mask));
      active_k64_ids[out_idx] = static_cast<int32_t>(tid);
    }
  }
  __syncthreads();

  PDLTriggerSecondary<PDL>();
}

// ============================================================================
// Kernel 2: Multi-CTA Parallel NVFP4 128x4 Quantizer Driven By block_mask_bits
//   Grid = dim3(ceil(num_k64 / 16), M), Block = dim3(64) -> 1 thread per g16
//   sub-block across BOTH K and M (up to 256+ CTAs across 188 SMs). Zeroes
//   inactive sub-blocks inside active k64 tiles and zeroes padded out_sf rows
//   [M, 128) on the last token row so reused scratch is always clean.
// ============================================================================
template <bool BLOCK16, bool PDL>
__global__ __launch_bounds__(64) void sm120_teal_parallel_nvfp4_quant_kernel(
    const bf16_t* __restrict__ x,               // [M, K]
    const float* __restrict__ scale_inv_ptr,
    const uint32_t* __restrict__ block_mask_bits,
    uint32_t M,
    uint32_t K,
    uint8_t* __restrict__ out_fp4,              // [M, K / 2]
    uint8_t* __restrict__ out_sf) {             // [128, K / 16] swizzled 128x4
  const uint32_t m = blockIdx.y;
  const uint32_t k64 = (blockIdx.x << 4) + (threadIdx.x >> 2);
  const uint32_t sub = threadIdx.x & 3u;
  const uint32_t num_k64 = K >> 6;
  const float scale_inv = __ldg(scale_inv_ptr);

  PDLWaitPrimary<PDL>();
  if (k64 < num_k64) {
    const uint32_t g16 = (k64 << 2) + sub;
    const uint32_t K_sf = K >> 4;
    const uint32_t K_half = K >> 1;

    bool tile_keep = false;
    bool sub_keep = false;
    if constexpr (BLOCK16) {
      const uint32_t b0 = k64 << 2;
      const uint32_t w = block_mask_bits[b0 >> 5];
      const uint32_t nibble = (w >> (b0 & 31u)) & 0xFu;
      tile_keep = (nibble != 0u);
      sub_keep = ((nibble >> sub) & 1u) != 0u;
    } else {
      const uint32_t w = block_mask_bits[k64 >> 5];
      tile_keep = (((w >> (k64 & 31u)) & 1u) != 0u);
      sub_keep = tile_keep;
    }

    if (tile_keep) {
      uint8_t* fp4_out = out_fp4 + static_cast<size_t>(m) * K_half + (static_cast<size_t>(g16) << 3);
      if (!sub_keep) {
        out_sf[sf_offset_128x4(m, g16, K_sf)] = 0u;
        *reinterpret_cast<uint2*>(fp4_out) = make_uint2(0u, 0u);
      } else {
        const bf16_t* row = x + static_cast<size_t>(m) * K + (static_cast<size_t>(g16) << 4);
        const uint4 v0 = *reinterpret_cast<const uint4*>(row);
        const uint4 v1 = *reinterpret_cast<const uint4*>(row + 8u);
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
        float vals[16];
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          float2 f0 = __bfloat1622float2(b0[i]);
          float2 f1 = __bfloat1622float2(b1[i]);
          vals[2 * i] = f0.x;
          vals[2 * i + 1] = f0.y;
          vals[8 + 2 * i] = f1.x;
          vals[9 + 2 * i] = f1.y;
          amax = fmaxf(amax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
          amax = fmaxf(amax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
        }
        const uint8_t sf_b = cvt_f32_to_e4m3((amax * (1.0f / 6.0f)) * scale_inv);
        out_sf[sf_offset_128x4(m, g16, K_sf)] = sf_b;
        const float sf_dec = decode_e4m3_pos(sf_b);
        const float inv_eff = (sf_dec > 0.0f && scale_inv > 0.0f) ? (scale_inv * rcp_approx(sf_dec)) : 0.0f;
        uint8_t qbytes[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
          qbytes[i] = quant_f32_pair_to_e2m1x2(vals[2 * i] * inv_eff, vals[2 * i + 1] * inv_eff);
        }
        *reinterpret_cast<uint2*>(fp4_out) = *reinterpret_cast<const uint2*>(qbytes);
      }
    }

    if (m + 1u == M) {
      const uint32_t pad_end = (M <= 8u) ? 8u : 16u;
      for (uint32_t pm = M; pm < pad_end; ++pm) {
        out_sf[sf_offset_128x4(pm, g16, K_sf)] = 0u;
      }
    }
  }
  __syncthreads();

  PDLTriggerSecondary<PDL>();
}

// ============================================================================
// Kernel 3: High-Bandwidth Sparse NVFP4 Swap-AB + Split-K GEMM (BK_EFF = 256)
//   - Groups G = 4 active k64 tiles per macro-stage with a 3-stage ring buffer
//     (16 KiB weights in flight per CTA, matching T4A v0.3's GDDR7 pipeline!).
//   - Preloads active_k64_ids into SMEM s_k64[512] once at entry (zero global
//     indirect lookups inside the K-loop).
//   - Contiguous fast-path (k0..k0+3 consecutive): issues full 128-byte coalesced
//     cacheline bursts with cp.async.cg.L2::cache_hint.L2::256B (matching T4A v0.3
//     bandwidth at 0% sparsity while skipping inactive tiles at 25-50% sparsity!).
//   - 1 <= M <= 16 (NT = 1 or 2), BN = 64, 34.75 KiB SMEM (2 CTAs/SM), SK in {1..4}.
// ============================================================================
template <uint32_t NT, uint32_t SPLIT_K, bool PDL>
__global__ __launch_bounds__(128, 2) void sm120_teal_sparse_w4a4_gemm_kernel(
    const uint8_t* __restrict__ act_fp4,     // [M, K / 2]
    const uint8_t* __restrict__ act_sf,      // [128, K / 16] swizzled 128x4
    const uint8_t* __restrict__ w_fp4,       // [N, K / 2]
    const uint8_t* __restrict__ w_sf,        // [ceil(N/128)*128, K / 16] swizzled 128x4
    const float* __restrict__ alpha_ptr,
    const int32_t* __restrict__ active_k64_ids,
    const int32_t* __restrict__ num_active_k64_ptr,
    float* __restrict__ partials,            // [SPLIT_K, M, N] when SPLIT_K > 1 or residual
    bf16_t* __restrict__ out_bf16,           // [M, N] when SPLIT_K == 1 && !residual
    uint32_t M,
    uint32_t N,
    uint32_t K) {
  static_assert(NT == 1 || NT == 2);
  constexpr uint32_t M_TILE = NT * 8u;
  constexpr uint32_t BK_BYTES = 32u;
  constexpr uint32_t G = 4u;
  constexpr uint32_t STAGES = 3u;

  struct SmemLayout {
    alignas(16) uint8_t sW[STAGES][G][64 * BK_BYTES];      // 24 KiB
    alignas(16) uint8_t sB[STAGES][G][M_TILE * BK_BYTES];  // <= 6 KiB
    alignas(16) uint32_t sSFA[STAGES][G][64];              // 3 KiB
    alignas(16) uint32_t sSFB[STAGES][G][M_TILE];          // <= 768 B
    alignas(16) uint16_t s_k64[kMaxK64Tiles];              // 1 KiB
  };
  __shared__ SmemLayout smem;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t g = lane >> 2;
  const uint32_t t = lane & 3u;

  const uint32_t n0 = blockIdx.x << 6;
  const uint32_t K_HALF = K >> 1;
  const uint32_t K_SF = K >> 4;
  const uint32_t max_k64 = K >> 6;
  const uint32_t sk = (SPLIT_K > 1u) ? blockIdx.y : 0u;
  const uint64_t evict_first = make_evict_first_policy();

  // Contiguous 128B burst addressing (8 threads x 16B per row, 16 rows per pass).
  const uint32_t ld_r16 = tid >> 3;         // 0..15
  const uint32_t ld_c8 = tid & 7u;          // 0..7
  const uint32_t h_c = ld_c8 >> 1;          // 0..3
  const uint32_t c_in = ld_c8 & 1u;         // 0..1
  const uint32_t sfa_r64 = tid & 63u;       // 0..63
  const uint32_t sfa_h0 = tid >> 6;         // 0..1
  const size_t sfa_base_r64 = sf_offset_128x4(n0 + sfa_r64, 0u, K_SF);

  // Sparse / tail per-k64 addressing (2 threads x 16B per row, 64 rows at once).
  const uint32_t ld_row = tid >> 1;         // 0..63
  const uint32_t ld_col16 = tid & 1u;       // 0..1

  PDLWaitPrimary<PDL>();

  uint32_t num_active = static_cast<uint32_t>(max(0, num_active_k64_ptr[0]));
  if (num_active > max_k64) num_active = max_k64;
  const uint32_t base_st = num_active / SPLIT_K;
  const uint32_t rem_st = num_active % SPLIT_K;
  const uint32_t st_begin = sk * base_st + (sk < rem_st ? sk : rem_st);
  const uint32_t st_count = base_st + (sk < rem_st ? 1u : 0u);

  for (uint32_t i = tid; i < st_count; i += 128u) {
    int32_t raw_id = active_k64_ids[st_begin + i];
    if (raw_id < 0) raw_id = 0;
    if (raw_id >= static_cast<int32_t>(max_k64)) raw_id = static_cast<int32_t>(max_k64 - 1u);
    smem.s_k64[i] = static_cast<uint16_t>(raw_id);
  }
  __syncthreads();

  auto issue_macro_stage = [&](uint32_t m_idx, uint32_t buf) {
    const uint32_t i0 = m_idx << 2;
    const uint32_t rem = (i0 + G <= st_count) ? G : (st_count - i0);
    const uint32_t k0 = smem.s_k64[i0];
    const bool contiguous = (rem == G) &&
                            (smem.s_k64[i0 + 1u] == k0 + 1u) &&
                            (smem.s_k64[i0 + 2u] == k0 + 2u) &&
                            (smem.s_k64[i0 + 3u] == k0 + 3u);

    if (contiguous) {
      const size_t k_byte_off = (static_cast<size_t>(k0) << 5) + (static_cast<size_t>(ld_c8) << 4);
      const uint32_t sW_h_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem.sW[buf][h_c]));
      #pragma unroll
      for (uint32_t pass = 0u; pass < 4u; ++pass) {
        const uint32_t r64 = (pass << 4) + ld_r16;
        cp_async_16B_evict_first_256B(
            sW_h_base + swizzle_32B(r64, c_in),
            w_fp4 + static_cast<size_t>(n0 + r64) * K_HALF + k_byte_off,
            evict_first);
      }
      #pragma unroll
      for (uint32_t hp = 0u; hp < 2u; ++hp) {
        const uint32_t h = (hp << 1) + sfa_h0;
        const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.sSFA[buf][h][sfa_r64]));
        cp_async_4B_plain(dst, w_sf + sfa_base_r64 + (static_cast<size_t>(k0 + h) << 9));
      }
      if (ld_r16 < M_TILE) {
        const uint32_t bytes = (ld_r16 < M) ? 16u : 0u;
        const uint8_t* a_src = act_fp4 + static_cast<size_t>(bytes ? ld_r16 : 0u) * K_HALF + k_byte_off;
        const uint32_t sB_h_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem.sB[buf][h_c]));
        cp_async_16B_pred_zero(sB_h_base + swizzle_32B(ld_r16, c_in), a_src, bytes);
      }
      constexpr uint32_t TOTAL_SFB = G * M_TILE;
      if (tid < TOTAL_SFB) {
        const uint32_t h = tid / M_TILE;
        const uint32_t tok = tid % M_TILE;
        const uint32_t bytes = (tok < M) ? 4u : 0u;
        const size_t src_off = (static_cast<size_t>(k0 + h) << 9)
                             + ((tok & 31u) << 4)
                             + ((tok >> 5) << 2);
        const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.sSFB[buf][h][tok]));
        cp_async_4B_pred_zero(dst, act_sf + (bytes ? src_off : 0u), bytes);
      }
    } else {
      for (uint32_t h = 0u; h < rem; ++h) {
        const uint32_t k64 = smem.s_k64[i0 + h];
        const size_t k_byte_off = static_cast<size_t>(k64) << 5;
        const uint32_t sW_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem.sW[buf][h]));
        const uint32_t sB_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem.sB[buf][h]));

        const uint8_t* w_src = w_fp4 + static_cast<size_t>(n0 + ld_row) * K_HALF + k_byte_off + (ld_col16 << 4);
        cp_async_16B_evict_first_256B(sW_base + swizzle_32B(ld_row, ld_col16), w_src, evict_first);

        if (tid < 64u) {
          const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.sSFA[buf][h][tid]));
          cp_async_4B_plain(dst, w_sf + sfa_base_r64 + (static_cast<size_t>(k64) << 9));
        }

        if (ld_row < M_TILE) {
          const uint32_t bytes = (ld_row < M) ? 16u : 0u;
          const uint8_t* a_src = act_fp4 + static_cast<size_t>(bytes ? ld_row : 0u) * K_HALF + k_byte_off + (ld_col16 << 4);
          cp_async_16B_pred_zero(sB_base + swizzle_32B(ld_row, ld_col16), a_src, bytes);
        }

        if (tid < M_TILE) {
          const uint32_t bytes = (tid < M) ? 4u : 0u;
          const size_t src_off = (static_cast<size_t>(k64) << 9)
                               + ((tid & 31u) << 4)
                               + ((tid >> 5) << 2);
          const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.sSFB[buf][h][tid]));
          cp_async_4B_pred_zero(dst, act_sf + (bytes ? src_off : 0u), bytes);
        }
      }
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  float acc[NT][4];
  #pragma unroll
  for (uint32_t nt = 0u; nt < NT; ++nt) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) acc[nt][j] = 0.0f;
  }

  const uint32_t a_row = (warp << 4) + (lane & 15u);
  const uint32_t sfa_row = (warp << 4) + g + ((lane & 1u) << 3);
  const uint32_t a_col_hi = lane >> 4;
  const uint32_t b_tok_in8 = lane & 7u;
  const uint32_t b_col_hi = (lane >> 3) & 1u;

  const uint32_t num_macro = (st_count + (G - 1u)) >> 2;
  const uint32_t prefill = (num_macro < (STAGES - 1u)) ? num_macro : (STAGES - 1u);
  for (uint32_t p = 0u; p < prefill; ++p) {
    issue_macro_stage(p, p);
  }

  #pragma unroll 1
  for (uint32_t m_idx = 0u; m_idx < num_macro; ++m_idx) {
    const uint32_t buf = m_idx % STAGES;
    if (m_idx + 2u < num_macro) {
      issue_macro_stage(m_idx + 2u, (m_idx + 2u) % STAGES);
      asm volatile("cp.async.wait_group 2;\n" ::: "memory");
    } else if (m_idx + 1u < num_macro) {
      asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
      PDLTriggerSecondary<PDL>();
    }
    __syncthreads();

    const uint32_t i0 = m_idx << 2;
    const uint32_t cur_rem = (i0 + G <= st_count) ? G : (st_count - i0);
    if (cur_rem == G) {
      #pragma unroll
      for (uint32_t h = 0u; h < G; ++h) {
        const uint32_t sW_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem.sW[buf][h]));
        const uint32_t sB_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem.sB[buf][h]));
        uint32_t a0, a1, a2, a3;
        ldmatrix_x4(a0, a1, a2, a3, sW_base + swizzle_32B(a_row, a_col_hi));
        const uint32_t sfa = smem.sSFA[buf][h][sfa_row];
        #pragma unroll
        for (uint32_t nt = 0u; nt < NT; ++nt) {
          uint32_t b0, b1;
          ldmatrix_x2(b0, b1, sB_base + swizzle_32B((nt << 3) + b_tok_in8, b_col_hi));
          const uint32_t sfb = smem.sSFB[buf][h][(nt << 3) + g];
          mma_nvfp4_m16n8k64(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                             a0, a1, a2, a3, b0, b1, sfa, sfb);
        }
      }
    } else {
      for (uint32_t h = 0u; h < cur_rem; ++h) {
        const uint32_t sW_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem.sW[buf][h]));
        const uint32_t sB_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem.sB[buf][h]));
        uint32_t a0, a1, a2, a3;
        ldmatrix_x4(a0, a1, a2, a3, sW_base + swizzle_32B(a_row, a_col_hi));
        const uint32_t sfa = smem.sSFA[buf][h][sfa_row];
        #pragma unroll
        for (uint32_t nt = 0u; nt < NT; ++nt) {
          uint32_t b0, b1;
          ldmatrix_x2(b0, b1, sB_base + swizzle_32B((nt << 3) + b_tok_in8, b_col_hi));
          const uint32_t sfb = smem.sSFB[buf][h][(nt << 3) + g];
          mma_nvfp4_m16n8k64(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                             a0, a1, a2, a3, b0, b1, sfa, sfb);
        }
      }
    }
    __syncthreads();
  }

  if (num_macro == 0u) {
    PDLTriggerSecondary<PDL>();
  }

  const uint32_t row0 = n0 + (warp << 4) + g;
  const uint32_t row8 = row0 + 8u;
  if constexpr (SPLIT_K == 1u) {
    if (out_bf16 != nullptr) {
      const float alpha = __ldg(alpha_ptr);
      #pragma unroll
      for (uint32_t nt = 0u; nt < NT; ++nt) {
        const uint32_t tok0 = (nt << 3) + (t << 1);
        const uint32_t tok1 = tok0 + 1u;
        if (tok0 < M) {
          out_bf16[static_cast<size_t>(tok0) * N + row0] = __float2bfloat16_rn(acc[nt][0] * alpha);
          out_bf16[static_cast<size_t>(tok0) * N + row8] = __float2bfloat16_rn(acc[nt][2] * alpha);
        }
        if (tok1 < M) {
          out_bf16[static_cast<size_t>(tok1) * N + row0] = __float2bfloat16_rn(acc[nt][1] * alpha);
          out_bf16[static_cast<size_t>(tok1) * N + row8] = __float2bfloat16_rn(acc[nt][3] * alpha);
        }
      }
      return;
    }
  }

  const size_t sk_base = static_cast<size_t>(sk) * M * N;
  #pragma unroll
  for (uint32_t nt = 0u; nt < NT; ++nt) {
    const uint32_t tok0 = (nt << 3) + (t << 1);
    const uint32_t tok1 = tok0 + 1u;
    if (tok0 < M) {
      partials[sk_base + static_cast<size_t>(tok0) * N + row0] = acc[nt][0];
      partials[sk_base + static_cast<size_t>(tok0) * N + row8] = acc[nt][2];
    }
    if (tok1 < M) {
      partials[sk_base + static_cast<size_t>(tok1) * N + row0] = acc[nt][1];
      partials[sk_base + static_cast<size_t>(tok1) * N + row8] = acc[nt][3];
    }
  }
}

// 256-bit (16 BF16 = 32B) vectorized Split-K reduction matching T4A v0.3 bandwidth.
template <uint32_t SPLIT_K, bool HAS_RESIDUAL, bool PDL>
__global__ void sm120_teal_splitk_reduce_kernel(
    const float* __restrict__ partials,
    const float* __restrict__ alpha_ptr,
    const bf16_t* __restrict__ residual,
    bf16_t* __restrict__ out,
    uint32_t M,
    uint32_t N) {
  const uint32_t total_vec16 = (M * N) >> 4;
  const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  const float alpha = __ldg(alpha_ptr);
  PDLWaitPrimary<PDL>();
  if (idx >= total_vec16) {
    PDLTriggerSecondary<PDL>();
    return;
  }

  const size_t stride_f = static_cast<size_t>(M) * N;
  const size_t base_off = static_cast<size_t>(idx) << 4;
  float s[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) s[i] = 0.0f;

  #pragma unroll
  for (uint32_t sk = 0u; sk < SPLIT_K; ++sk) {
    const float* src = partials + static_cast<size_t>(sk) * stride_f + base_off;
    const u32x8_t v0 = ld_global_256b(src);
    const u32x8_t v1 = ld_global_256b(src + 8u);
    const float* f0 = reinterpret_cast<const float*>(&v0);
    const float* f1 = reinterpret_cast<const float*>(&v1);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      s[i] += f0[i];
      s[8 + i] += f1[i];
    }
  }

  if constexpr (HAS_RESIDUAL) {
    const u32x8_t r_vec = ld_global_256b(residual + base_off);
    const __nv_bfloat162* br0 = reinterpret_cast<const __nv_bfloat162*>(&r_vec.lo);
    const __nv_bfloat162* br1 = reinterpret_cast<const __nv_bfloat162*>(&r_vec.hi);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 fr0 = __bfloat1622float2(br0[i]);
      const float2 fr1 = __bfloat1622float2(br1[i]);
      s[2 * i] = fmaf(s[2 * i], alpha, fr0.x);
      s[2 * i + 1] = fmaf(s[2 * i + 1], alpha, fr0.y);
      s[8 + 2 * i] = fmaf(s[8 + 2 * i], alpha, fr1.x);
      s[9 + 2 * i] = fmaf(s[9 + 2 * i], alpha, fr1.y);
    }
  } else {
    #pragma unroll
    for (int i = 0; i < 16; ++i) s[i] *= alpha;
  }

  u32x8_t out_vec;
  __nv_bfloat162* bo0 = reinterpret_cast<__nv_bfloat162*>(&out_vec.lo);
  __nv_bfloat162* bo1 = reinterpret_cast<__nv_bfloat162*>(&out_vec.hi);
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    bo0[i] = __floats2bfloat162_rn(s[2 * i], s[2 * i + 1]);
    bo1[i] = __floats2bfloat162_rn(s[8 + 2 * i], s[9 + 2 * i]);
  }
  st_global_256b(out + base_off, out_vec);
  PDLTriggerSecondary<PDL>();
}

// ============================================================================
// Pure CUDA Host Launchers
// ============================================================================
inline cudaError_t launch_teal_block_mask_and_quant(
    const bf16_t* x,
    const float* scale_inv,
    float tau,
    uint32_t block_size,
    uint32_t M,
    uint32_t K,
    uint8_t* out_fp4,
    uint8_t* out_sf,
    uint32_t* block_mask_bits,
    int32_t* active_k64_ids,
    int32_t* num_active_k64,
    cudaStream_t stream) {
  const uint32_t num_k64 = K >> 6;
  const dim3 q_grid((num_k64 + 15u) >> 4, M);
  auto go = [&]<bool BLK16>() -> cudaError_t {
    cudaError_t err = launch_kernel_pdl(
        dim3(1), dim3(512), stream, true,
        sm120_teal_mask_kernel<BLK16, false, true>,
        x, tau, M, K, block_mask_bits, active_k64_ids, num_active_k64, static_cast<float*>(nullptr));
    if (err != cudaSuccess) return err;
    return launch_kernel_pdl(
        q_grid, dim3(64), stream, true,
        sm120_teal_parallel_nvfp4_quant_kernel<BLK16, true>,
        x, scale_inv, static_cast<const uint32_t*>(block_mask_bits), M, K, out_fp4, out_sf);
  };
  return (block_size == 16u) ? go.template operator()<true>() : go.template operator()<false>();
}

inline cudaError_t launch_teal_self_draft_mask(
    const bf16_t* x,
    float target_sparsity,
    uint32_t block_size,
    uint32_t M,
    uint32_t K,
    uint32_t* block_mask_bits,
    int32_t* active_k64_ids,
    int32_t* num_active_k64,
    float* tau_out,
    cudaStream_t stream) {
  if (block_size == 16u) {
    return launch_kernel_pdl(
        dim3(1), dim3(512), stream, true,
        sm120_teal_mask_kernel<true, true, true>,
        x, target_sparsity, M, K, block_mask_bits, active_k64_ids, num_active_k64, tau_out);
  }
  return launch_kernel_pdl(
      dim3(1), dim3(512), stream, true,
      sm120_teal_mask_kernel<false, true, true>,
      x, target_sparsity, M, K, block_mask_bits, active_k64_ids, num_active_k64, tau_out);
}

// Zero-host-sync fused quantile mask + parallel NVFP4 128x4 quantization (CUDA-graph safe).
inline cudaError_t launch_teal_self_draft_mask_and_quant(
    const bf16_t* x,
    const float* scale_inv,
    float target_sparsity,
    uint32_t block_size,
    uint32_t M,
    uint32_t K,
    uint8_t* out_fp4,
    uint8_t* out_sf,
    uint32_t* block_mask_bits,
    int32_t* active_k64_ids,
    int32_t* num_active_k64,
    float* tau_out,
    cudaStream_t stream) {
  const uint32_t num_k64 = K >> 6;
  const dim3 q_grid((num_k64 + 15u) >> 4, M);
  auto go = [&]<bool BLK16>() -> cudaError_t {
    cudaError_t err = launch_kernel_pdl(
        dim3(1), dim3(512), stream, true,
        sm120_teal_mask_kernel<BLK16, true, true>,
        x, target_sparsity, M, K, block_mask_bits, active_k64_ids, num_active_k64, tau_out);
    if (err != cudaSuccess) return err;
    return launch_kernel_pdl(
        q_grid, dim3(64), stream, true,
        sm120_teal_parallel_nvfp4_quant_kernel<BLK16, true>,
        x, scale_inv, static_cast<const uint32_t*>(block_mask_bits), M, K, out_fp4, out_sf);
  };
  return (block_size == 16u) ? go.template operator()<true>() : go.template operator()<false>();
}

inline uint32_t select_split_k(
    uint32_t grid_x,
    uint32_t num_k64,
    int64_t partials_numel,
    uint32_t M,
    uint32_t N,
    int device_id) {
  auto fits = [&](uint32_t sk) { return partials_numel >= static_cast<int64_t>(sk) * M * N; };
  // Wave-exact 2 CTAs/SM target matching T4A v0.3 (e.g. N=6656 -> grid_x=104 -> SK=3, 312 CTAs <= 376).
  const uint32_t target_slots = 2u * get_sm_count(device_id);
  const uint32_t num_macro = (num_k64 + 3u) >> 2;
  if (grid_x * 4u <= target_slots && num_macro >= 8u && fits(4u)) return 4u;
  if (grid_x * 3u <= target_slots && num_macro >= 6u && fits(3u)) return 3u;
  if (grid_x * 2u <= target_slots && num_macro >= 4u && fits(2u)) return 2u;
  return 1u;
}

inline cudaError_t launch_teal_sparse_w4a4_gemm(
    const uint8_t* act_fp4,
    const uint8_t* act_sf,
    const uint8_t* w_fp4,
    const uint8_t* w_sf,
    const float* alpha_ptr,
    const int32_t* active_k64_ids,
    const int32_t* num_active_k64_ptr,
    const bf16_t* residual,
    float* partials,
    int64_t partials_numel,
    bf16_t* out,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    int device_id,
    cudaStream_t stream) {
  const uint32_t grid_x = N >> 6;
  const uint32_t sk = select_split_k(grid_x, K >> 6, partials_numel, M, N, device_id);
  const bool has_res = (residual != nullptr);
  const uint32_t total_vec16 = (M * N) >> 4;
  const uint32_t red_tpb = (total_vec16 <= 2048u) ? 64u : 256u;
  const uint32_t red_grid = (total_vec16 + red_tpb - 1u) / red_tpb;

  auto go = [&]<uint32_t NT, uint32_t SK>() -> cudaError_t {
    constexpr auto fn = sm120_teal_sparse_w4a4_gemm_kernel<NT, SK, true>;
    ensure_max_shared_carveout<fn>(stream);
    if constexpr (SK == 1u) {
      if (!has_res) {
        return launch_kernel_pdl(
            dim3(grid_x, 1), dim3(128), stream, true, fn,
            act_fp4, act_sf, w_fp4, w_sf, alpha_ptr, active_k64_ids, num_active_k64_ptr,
            static_cast<float*>(nullptr), out, M, N, K);
      }
    }
    cudaError_t err = launch_kernel_pdl(
        dim3(grid_x, SK), dim3(128), stream, true, fn,
        act_fp4, act_sf, w_fp4, w_sf, alpha_ptr, active_k64_ids, num_active_k64_ptr,
        partials, static_cast<bf16_t*>(nullptr), M, N, K);
    if (err != cudaSuccess) return err;
    if (has_res) {
      return launch_kernel_pdl(
          dim3(red_grid), dim3(red_tpb), stream, true,
          sm120_teal_splitk_reduce_kernel<SK, true, true>,
          static_cast<const float*>(partials), alpha_ptr, residual, out, M, N);
    }
    return launch_kernel_pdl(
        dim3(red_grid), dim3(red_tpb), stream, true,
        sm120_teal_splitk_reduce_kernel<SK, false, true>,
        static_cast<const float*>(partials), alpha_ptr, static_cast<const bf16_t*>(nullptr), out, M, N);
  };

  auto dispatch_sk = [&]<uint32_t NT>() -> cudaError_t {
    if (sk == 4u) return go.template operator()<NT, 4>();
    if (sk == 3u) return go.template operator()<NT, 3>();
    if (sk == 2u) return go.template operator()<NT, 2>();
    return go.template operator()<NT, 1>();
  };

  return (M <= 8u) ? dispatch_sk.template operator()<1>() : dispatch_sk.template operator()<2>();
}

template <uint32_t NT>
inline void init_carveouts_nt() {
  ensure_max_shared_carveout<sm120_teal_sparse_w4a4_gemm_kernel<NT, 1, true>>();
  ensure_max_shared_carveout<sm120_teal_sparse_w4a4_gemm_kernel<NT, 2, true>>();
  ensure_max_shared_carveout<sm120_teal_sparse_w4a4_gemm_kernel<NT, 3, true>>();
  ensure_max_shared_carveout<sm120_teal_sparse_w4a4_gemm_kernel<NT, 4, true>>();
}

inline void init_carveouts() {
  warm_sm_counts();
  init_carveouts_nt<1>();
  init_carveouts_nt<2>();
}

}  // namespace teal
}  // namespace blackwell_turbo
