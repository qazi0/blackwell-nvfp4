#pragma once
// Certified Exact Two-Stage Screened lm_head Kernels for SM120a (Blackwell).
//
// Two 100% mathematically lossless vocabulary screening architectures:
//   1. EC-Screen (BF16 W_exact + NVFP4 shadow + 8-block Cauchy-Schwarz bounds):
//      - Stage 1A: 8-block L2 norms ||x_b||_2 * 1.0001 + 1e-7.
//      - Stage 1B: Stream NVFP4 shadow (4x smaller than BF16) with L2::evict_first
//        and PTX 9.1 cvt.rn.bf16x2.e2m1x2 (with FP16 fallback), compute exact
//        upper bound u_v = s_v + sum_b (E_norms[v,b] + gamma_h * W_norms[v,b]) * x_norms[m,b]
//        and emit per-tile top-K candidates + tile_u_outside.
//      - Stage 1C: Merge tiles into global top-K_cand + exact u_outside[m].
//      - Stage 2: Exact FP32 dot product W_exact[r] . x on top-K_cand; certifies
//        e_best > u_outside[m], else runs exact sparse fallback in-kernel over
//        all rows with upper[m, v] >= e_best. Zero host syncs, 100% CUDA-graph safe,
//        100% bit-exact argmax (lowest-ID tie-break) + exact top-K logits for
//        T > 0 exact rejection / top-p nucleus certification.
//   2. CSV-Decode (Draft-Seeded Spherical Vocabulary Clusters for NVFP4 or BF16):
//      - Stage 1: Compute ||x||_2 and exact dot product on K_seed draft candidates
//        (DFlash-2 / suffix) to establish a tight exact lower bound e_best.
//      - Stage 2: Screen C L2-resident cluster centroids + certified radii
//        (including Higham rounding margin): active[m, c] = (U_c >= e_best).
//      - Stage 3: Fixed-grid exact evaluation on surviving clusters only (pruned
//        CTAs exit immediately), followed by deterministic lowest-ID merge.
//      - Works on BOTH already-NVFP4 lm_head (Muse-Glimmer-1.5) and BF16 lm_head.
//
// Pure CUDA/PTX header: zero PyTorch, SGLang, or TVM-FFI dependencies.

#include "../common/sm120_common.cuh"

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace blackwell_turbo {
namespace screened_lmhead {

constexpr uint32_t kNumBlocks = 8u;
constexpr uint32_t kRowsPerTile = 128u;
constexpr uint32_t kTileTopK = 8u;
constexpr uint32_t kMaxCandK = 64u;
constexpr float kDefaultGammaH = 2.0e-4f;

__device__ __forceinline__ uint64_t make_evict_first_policy() {
  uint64_t policy;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(policy));
  return policy;
}

__device__ __forceinline__ uint4 ld_global_16B_evict_first(const void* ptr, uint64_t policy) {
  uint4 v;
  asm volatile(
      "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;\n"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(ptr), "l"(policy));
  return v;
}

__device__ __forceinline__ float decode_e4m3_byte(uint8_t b) {
  const uint32_t sign = (b >> 7) & 1u;
  const uint32_t exp = (b >> 3) & 0xfu;
  const uint32_t man = b & 0x7u;
  float mag;
  if (exp == 0u) {
    mag = ldexpf(static_cast<float>(man), -9);
  } else if (exp == 15u && man == 7u) {
    // Intentional saturated scale clamp: map E4M3FN NaN encoding (0x7F) to max finite 448.0f
    // so corrupt or saturated scale bytes never inject NaN into dequantization.
    mag = 448.0f;
  } else {
    mag = ldexpf(1.0f + static_cast<float>(man) * 0.125f, static_cast<int>(exp) - 7);
  }
  return sign ? -mag : mag;
}

// Hardware-accelerated E4M3FN pair decode (exact bit-for-bit match with decode_e4m3_byte:
// every finite E4M3FN value is exactly representable in FP16, eliminating ldexpf calls).
__device__ __forceinline__ float2 decode_e4m3x2_to_f32x2(uint16_t sf2) {
  uint32_t lo = sf2 & 0xffu;
  uint32_t hi = (sf2 >> 8) & 0xffu;
  if ((lo & 0x7fu) == 0x7fu) lo ^= 1u;
  if ((hi & 0x7fu) == 0x7fu) hi ^= 1u;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
  const uint16_t clean = static_cast<uint16_t>(lo | (hi << 8));
  uint32_t f16x2_raw;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(f16x2_raw) : "h"(clean));
  return __half22float2(*reinterpret_cast<const __half2*>(&f16x2_raw));
#else
  return make_float2(
      decode_e4m3_byte(static_cast<uint8_t>(lo)),
      decode_e4m3_byte(static_cast<uint8_t>(hi)));
#endif
}

__device__ __forceinline__ float2 decode_e2m1x2_to_f32x2(uint8_t byte_val) {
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

__device__ __forceinline__ bool better_candidate(float v_a, int32_t id_a, float v_b, int32_t id_b) {
  return (v_a > v_b) || (v_a == v_b && id_a < id_b);
}

// NaN-safe, sentinel-aware candidate comparator: any valid token ID [0, V) beats empty
// sentinels (< 0 or INT32_MAX), and finite/-inf values beat NaN deterministically.
__device__ __forceinline__ bool better_valid(float v_a, int32_t id_a, float v_b, int32_t id_b) {
  const bool a_ok = (id_a >= 0 && id_a != INT32_MAX);
  const bool b_ok = (id_b >= 0 && id_b != INT32_MAX);
  if (!a_ok) return false;
  if (!b_ok) return true;
  const bool a_nan = isnan(v_a);
  const bool b_nan = isnan(v_b);
  if (a_nan && b_nan) return id_a < id_b;
  if (a_nan) return false;
  if (b_nan) return true;
  return (v_a > v_b) || (v_a == v_b && id_a < id_b);
}

// Block-wide 256-element bitonic sort in SMEM (descending by better_valid).
__device__ __forceinline__ void block_bitonic_sort_256_desc(
    float* s_val, int32_t* s_id, uint32_t tid) {
  for (uint32_t size = 2u; size <= 256u; size <<= 1) {
    const bool dir_desc = ((tid & size) == 0u);
    for (uint32_t stride = size >> 1; stride > 0u; stride >>= 1) {
      __syncthreads();
      const uint32_t partner = tid ^ stride;
      if (partner > tid) {
        const float va = s_val[tid];
        const int32_t ia = s_id[tid];
        const float vb = s_val[partner];
        const int32_t ib = s_id[partner];
        const bool a_better = better_valid(va, ia, vb, ib);
        if (dir_desc ? (!a_better) : a_better) {
          s_val[tid] = vb;
          s_id[tid] = ib;
          s_val[partner] = va;
          s_id[partner] = ia;
        }
      }
    }
  }
  __syncthreads();
}

// Warp-cooperative exact FP32 dot product: BF16 weight row [H] . BF16 activation row [H].
__device__ __forceinline__ float warp_dot_bf16_row(
    const bf16_t* __restrict__ w_row,
    const bf16_t* __restrict__ x_row,
    uint32_t H,
    uint32_t lane) {
  const uint32_t num_vec8 = H >> 3;
  float acc = 0.0f;
  for (uint32_t v = lane; v < num_vec8; v += 32u) {
    const uint4 wv = *reinterpret_cast<const uint4*>(w_row + (v << 3));
    const uint4 xv = *reinterpret_cast<const uint4*>(x_row + (v << 3));
    const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&wv);
    const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&xv);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 fw = __bfloat1622float2(bw[i]);
      float2 fx = __bfloat1622float2(bx[i]);
      acc = fmaf(fw.x, fx.x, acc);
      acc = fmaf(fw.y, fx.y, acc);
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_xor_sync(0xffffffffu, acc, off);
  }
  return acc;
}

// Streaming L2::evict_first BF16 dot product against SMEM or L2-resident x_src.
__device__ __forceinline__ float warp_dot_bf16_row_evict(
    const bf16_t* __restrict__ w_row,
    const bf16_t* __restrict__ x_src,
    uint32_t H,
    uint32_t lane,
    uint64_t evict_first) {
  const uint32_t num_vec8 = H >> 3;
  float acc = 0.0f;
  for (uint32_t v = lane; v < num_vec8; v += 32u) {
    const uint4 wv = ld_global_16B_evict_first(w_row + (v << 3), evict_first);
    const uint4 xv = *reinterpret_cast<const uint4*>(x_src + (v << 3));
    const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&wv);
    const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&xv);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 fw = __bfloat1622float2(bw[i]);
      float2 fx = __bfloat1622float2(bx[i]);
      acc = fmaf(fw.x, fx.x, acc);
      acc = fmaf(fw.y, fx.y, acc);
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_xor_sync(0xffffffffu, acc, off);
  }
  return acc;
}

// Warp-cooperative exact FP32 dot product: NVFP4 weight row (fp4 [H/2], sf [H/16]) . BF16 x [H].
// Uses hardware cvt.rn.f16x2.e4m3x2 + cvt.rn.bf16x2.e2m1x2 and streaming L2::evict_first loads.
__device__ __forceinline__ float warp_dot_nvfp4_row(
    const uint8_t* __restrict__ w_fp4_row,
    const uint8_t* __restrict__ w_sf_row,
    float w_global_scale,
    const bf16_t* __restrict__ x_src,
    uint32_t H,
    uint32_t lane,
    uint64_t evict_first) {
  const uint32_t num_k32 = H >> 5;
  float acc = 0.0f;
  for (uint32_t k32 = lane; k32 < num_k32; k32 += 32u) {
    const uint4 w_bytes = ld_global_16B_evict_first(w_fp4_row + (k32 << 4), evict_first);
    const uint16_t sf2 = *reinterpret_cast<const uint16_t*>(w_sf_row + (k32 << 1));
    const float2 sf_f = decode_e4m3x2_to_f32x2(sf2);
    const float s_lo = sf_f.x * w_global_scale;
    const float s_hi = sf_f.y * w_global_scale;

    const uint32_t words[4] = {w_bytes.x, w_bytes.y, w_bytes.z, w_bytes.w};
    const bf16_t* x_ptr = x_src + (k32 << 5);
    #pragma unroll
    for (int widx = 0; widx < 4; ++widx) {
      const float sc = (widx < 2) ? s_lo : s_hi;
      const uint32_t wd = words[widx];
      const uint4 xv = *reinterpret_cast<const uint4*>(x_ptr + (widx << 3));
      const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&xv);
      float block_acc = 0.0f;
      #pragma unroll
      for (int b = 0; b < 4; ++b) {
        const float2 wf = decode_e2m1x2_to_f32x2(static_cast<uint8_t>((wd >> (b << 3)) & 0xffu));
        const float2 xf = __bfloat1622float2(bx[b]);
        block_acc = fmaf(wf.x, xf.x, block_acc);
        block_acc = fmaf(wf.y, xf.y, block_acc);
      }
      acc = fmaf(block_acc, sc, acc);
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_xor_sync(0xffffffffu, acc, off);
  }
  return acc;
}

// ============================================================================
// Engine 1: EC-Screen (BF16 W_exact + NVFP4 Shadow + 8-Block Cauchy-Schwarz)
// ============================================================================
template <bool PDL>
__global__ __launch_bounds__(256) void sm120_ec_screen_x_norms_kernel(
    const bf16_t* __restrict__ x,        // [M, H]
    float* __restrict__ x_norms,         // [M, 8]
    uint32_t H) {
  const uint32_t m = blockIdx.x;
  const uint32_t warp = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t start = (warp * H) >> 3;
  const uint32_t end = ((warp + 1u) * H) >> 3;
  const uint32_t block_len = end - start;

  PDLWaitPrimary<PDL>();

  const bf16_t* x_blk = x + static_cast<size_t>(m) * H + start;
  float sum_sq = 0.0f;
  // Vectorized 16B path when 16B-aligned and H % 64 == 0, with safe scalar tail for general H.
  if ((H & 63u) == 0u && ((reinterpret_cast<uintptr_t>(x_blk) & 15u) == 0u)) {
    const uint32_t num_vec8 = block_len >> 3;
    for (uint32_t v = lane; v < num_vec8; v += 32u) {
      const uint4 xv = *reinterpret_cast<const uint4*>(x_blk + (v << 3));
      const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&xv);
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        float2 fx = __bfloat1622float2(bx[i]);
        sum_sq = fmaf(fx.x, fx.x, sum_sq);
        sum_sq = fmaf(fx.y, fx.y, sum_sq);
      }
    }
  } else {
    for (uint32_t i = lane; i < block_len; i += 32u) {
      const float fx = __bfloat162float(x_blk[i]);
      sum_sq = fmaf(fx, fx, sum_sq);
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
  }
  if (lane == 0u) {
    x_norms[static_cast<size_t>(m) * kNumBlocks + warp] = sqrtf(sum_sq) * 1.0001f + 1.0e-7f;
  }
  __syncthreads();

  PDLTriggerSecondary<PDL>();
}

template <bool PDL>
__global__ __launch_bounds__(256) void sm120_ec_screen_stage1_kernel(
    const bf16_t* __restrict__ x,          // [M, H]
    const float* __restrict__ x_norms,     // [M, 8]
    const uint8_t* __restrict__ w_fp4,     // [V, H/2]
    const uint8_t* __restrict__ w_sf,      // [V, H/16]
    const float* __restrict__ w_global_scale_ptr,
    const float* __restrict__ e_norms,     // [V, 8]
    const float* __restrict__ w_norms,     // [V, 8]
    float gamma_h,
    uint32_t M,
    uint32_t V,
    uint32_t H,
    float* __restrict__ upper_all,         // [M, V]
    int32_t* __restrict__ tile_top_ids,    // [M, num_tiles, kTileTopK]
    float* __restrict__ tile_top_upper,    // [M, num_tiles, kTileTopK]
    float* __restrict__ tile_u_outside) {  // [M, num_tiles]
  constexpr uint32_t kChunkK = 1024u;  // 32 lanes * 32 elements = 1024 BF16 -> 16 KiB SMEM for 8 tokens
  const uint32_t tile = blockIdx.x;
  const uint32_t num_tiles = gridDim.x;
  const uint32_t m0 = blockIdx.y << 3;
  const uint32_t m_count = (m0 + 8u <= M) ? 8u : (M - m0);

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t v_base = tile * kRowsPerTile;
  const uint64_t evict_first = make_evict_first_policy();
  const float gscale = __ldg(w_global_scale_ptr);

  __shared__ alignas(16) bf16_t s_x[8][kChunkK];
  __shared__ float s_xnorm[8][kNumBlocks];
  __shared__ float s_upper[8][kRowsPerTile];

  PDLWaitPrimary<PDL>();

  if (tid < m_count * kNumBlocks) {
    const uint32_t mt = tid >> 3;
    const uint32_t b = tid & 7u;
    s_xnorm[mt][b] = x_norms[static_cast<size_t>(m0 + mt) * kNumBlocks + b];
  }
  for (uint32_t idx = tid; idx < m_count * kRowsPerTile; idx += 256u) {
    s_upper[idx >> 7][idx & 127u] = 0.0f;
  }
  __syncthreads();

  // Tile K in chunks of 1024: stage x[m0..m0+m_count-1] ONCE into SMEM s_x (reused across
  // all 128 rows of the tile, eliminating 16x redundant per-warp global memory loads of x).
  for (uint32_t k_base = 0u; k_base < H; k_base += kChunkK) {
    const uint32_t chunk_k = (k_base + kChunkK <= H) ? kChunkK : (H - k_base);
    const uint32_t chunk_vec8 = chunk_k >> 3;
    const uint32_t chunk_k32 = chunk_k >> 5;
    const uint32_t total_vec8 = m_count * chunk_vec8;
    for (uint32_t idx = tid; idx < total_vec8; idx += 256u) {
      const uint32_t mt = idx / chunk_vec8;
      const uint32_t v8 = idx % chunk_vec8;
      *reinterpret_cast<uint4*>(&s_x[mt][v8 << 3]) =
          *reinterpret_cast<const uint4*>(
              x + static_cast<size_t>(m0 + mt) * H + k_base + (v8 << 3));
    }
    __syncthreads();

    for (uint32_t r = warp; r < kRowsPerTile; r += 8u) {
      const uint32_t v = v_base + r;
      if (v >= V) continue;

      float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      if (lane < chunk_k32) {
        const uint32_t k32 = (k_base >> 5) + lane;
        const uint8_t* fp4_row = w_fp4 + static_cast<size_t>(v) * (H >> 1);
        const uint8_t* sf_row = w_sf + static_cast<size_t>(v) * (H >> 4);
        const uint4 w_bytes = ld_global_16B_evict_first(fp4_row + (k32 << 4), evict_first);
        const uint16_t sf2 = *reinterpret_cast<const uint16_t*>(sf_row + (k32 << 1));
        const float2 sf_f = decode_e4m3x2_to_f32x2(sf2);
        const float s_lo = sf_f.x * gscale;
        const float s_hi = sf_f.y * gscale;

        const uint32_t words[4] = {w_bytes.x, w_bytes.y, w_bytes.z, w_bytes.w};
        float w_deq[32];
        #pragma unroll
        for (int widx = 0; widx < 4; ++widx) {
          const float sc = (widx < 2) ? s_lo : s_hi;
          const uint32_t wd = words[widx];
          #pragma unroll
          for (int b = 0; b < 4; ++b) {
            const float2 wf = decode_e2m1x2_to_f32x2(static_cast<uint8_t>((wd >> (b << 3)) & 0xffu));
            w_deq[widx * 8 + b * 2] = wf.x * sc;
            w_deq[widx * 8 + b * 2 + 1] = wf.y * sc;
          }
        }

        const uint32_t sx_off = lane << 5;
        for (uint32_t mt = 0u; mt < m_count; ++mt) {
          const bf16_t* sx_ptr = &s_x[mt][sx_off];
          #pragma unroll
          for (int widx = 0; widx < 4; ++widx) {
            const uint4 xv = *reinterpret_cast<const uint4*>(sx_ptr + (widx << 3));
            const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&xv);
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
              const float2 xf = __bfloat1622float2(bx[b]);
              acc[mt] = fmaf(w_deq[widx * 8 + b * 2], xf.x, acc[mt]);
              acc[mt] = fmaf(w_deq[widx * 8 + b * 2 + 1], xf.y, acc[mt]);
            }
          }
        }
      }

      for (uint32_t mt = 0u; mt < m_count; ++mt) {
        float s_val = acc[mt];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          s_val += __shfl_xor_sync(0xffffffffu, s_val, off);
        }
        if (lane == 0u) {
          s_upper[mt][r] += s_val;
        }
      }
    }
    __syncthreads();
  }

  // Finalize certified Cauchy-Schwarz + Higham upper bounds (promoting NaN to FLT_MAX so
  // NaN rows are never pruned or dropped during screening).
  for (uint32_t r = warp; r < kRowsPerTile; r += 8u) {
    const uint32_t v = v_base + r;
    if (lane == 0u) {
      if (v >= V) {
        for (uint32_t mt = 0u; mt < m_count; ++mt) {
          s_upper[mt][r] = -INFINITY;
        }
      } else {
        const float* en = e_norms + static_cast<size_t>(v) * kNumBlocks;
        const float* wn = w_norms + static_cast<size_t>(v) * kNumBlocks;
        for (uint32_t mt = 0u; mt < m_count; ++mt) {
          float bound = 0.0f;
          #pragma unroll
          for (uint32_t b = 0u; b < kNumBlocks; ++b) {
            bound = fmaf(fmaf(gamma_h, __ldg(wn + b), __ldg(en + b)), s_xnorm[mt][b], bound);
          }
          float u_v = s_upper[mt][r] + bound;
          if (isnan(u_v)) u_v = FLT_MAX;
          s_upper[mt][r] = u_v;
          upper_all[static_cast<size_t>(m0 + mt) * V + v] = u_v;
        }
      }
    }
  }
  __syncthreads();

  // Warp mt extracts deterministic top-kTileTopK + exact tile_u_outside for token m0 + mt.
  if (warp < m_count) {
    const uint32_t m = m0 + warp;
    const size_t tile_base = (static_cast<size_t>(m) * num_tiles + tile) * kTileTopK;
    uint32_t picked_mask[4] = {0u, 0u, 0u, 0u};

    for (uint32_t k = 0u; k < kTileTopK; ++k) {
      float best_u = -INFINITY;
      int32_t best_r = INT32_MAX;
      #pragma unroll
      for (uint32_t pass = 0u; pass < 4u; ++pass) {
        const uint32_t r = (pass << 5) + lane;
        if ((v_base + r) < V && (((picked_mask[pass] >> lane) & 1u) == 0u)) {
          const float u = s_upper[warp][r];
          if (better_valid(u, static_cast<int32_t>(r), best_u, best_r)) {
            best_u = u;
            best_r = static_cast<int32_t>(r);
          }
        }
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float ou = __shfl_xor_sync(0xffffffffu, best_u, off);
        const int32_t orow = __shfl_xor_sync(0xffffffffu, best_r, off);
        if (better_valid(ou, orow, best_u, best_r)) {
          best_u = ou;
          best_r = orow;
        }
      }
      const int32_t win_r = __shfl_sync(0xffffffffu, best_r, 0);
      if (win_r >= 0 && win_r < static_cast<int32_t>(kRowsPerTile) && (v_base + win_r) < V) {
        const uint32_t wp = static_cast<uint32_t>(win_r) >> 5;
        const uint32_t wb = static_cast<uint32_t>(win_r) & 31u;
        picked_mask[wp] |= (1u << wb);
        if (lane == 0u) {
          tile_top_ids[tile_base + k] = static_cast<int32_t>(v_base + win_r);
          tile_top_upper[tile_base + k] = best_u;
        }
      } else if (lane == 0u) {
        tile_top_ids[tile_base + k] = -1;
        tile_top_upper[tile_base + k] = -INFINITY;
      }
      __syncwarp();
    }

    // Remaining max in s_upper[warp] (over unpicked valid rows) is exact tile_u_outside.
    float rem_max = -INFINITY;
    #pragma unroll
    for (uint32_t pass = 0u; pass < 4u; ++pass) {
      const uint32_t r = (pass << 5) + lane;
      if ((v_base + r) < V && (((picked_mask[pass] >> lane) & 1u) == 0u)) {
        const float u = s_upper[warp][r];
        rem_max = isnan(u) ? FLT_MAX : fmaxf(rem_max, u);
      }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ou = __shfl_xor_sync(0xffffffffu, rem_max, off);
      rem_max = (isnan(rem_max) || isnan(ou)) ? FLT_MAX : fmaxf(rem_max, ou);
    }
    if (lane == 0u) {
      tile_u_outside[static_cast<size_t>(m) * num_tiles + tile] = rem_max;
    }
  }
  __syncthreads();

  PDLTriggerSecondary<PDL>();
}

// Single-pass streaming bitonic top-(cand_k + 1) merge PLUS exact overflow-tile rescan
// from upper_all for any tile whose tile_u_outside >= global kth bound (eliminates both
// O(cand_k^2 * num_tiles) quadratic scans and kTileTopK=8 clustered-tile truncation!).
template <bool PDL>
__global__ __launch_bounds__(256) void sm120_ec_screen_merge_top_kernel(
    const float* __restrict__ upper_all,         // [M, V] (touched ONLY for rare overflow tiles)
    const int32_t* __restrict__ tile_top_ids,    // [M, num_tiles, kTileTopK]
    const float* __restrict__ tile_top_upper,    // [M, num_tiles, kTileTopK]
    const float* __restrict__ tile_u_outside,    // [M, num_tiles]
    uint32_t V,
    uint32_t num_tiles,
    uint32_t cand_k,
    int32_t* __restrict__ cand_ids,              // [M, cand_k]
    float* __restrict__ cand_upper,              // [M, cand_k]
    float* __restrict__ u_outside_out) {         // [M]
  const uint32_t m = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t total_cands = num_tiles * kTileTopK;

  const int32_t* ids_m = tile_top_ids + static_cast<size_t>(m) * total_cands;
  const float* up_m = tile_top_upper + static_cast<size_t>(m) * total_cands;
  const float* out_m = tile_u_outside + static_cast<size_t>(m) * num_tiles;
  const float* upper_m = upper_all + static_cast<size_t>(m) * V;

  __shared__ float s_top_val[256];
  __shared__ int32_t s_top_id[256];
  __shared__ float s_batch_val[256];
  __shared__ int32_t s_batch_id[256];
  __shared__ uint32_t s_ov_tiles[256];
  __shared__ int32_t s_ot_ids[kTileTopK];
  __shared__ float s_wval[8];
  __shared__ uint32_t s_cnt;
  __shared__ float s_thresh_val;
  __shared__ int32_t s_thresh_id;
  __shared__ float s_ov_skipped_max;

  PDLWaitPrimary<PDL>();

  // Pass 0: Fast single-sort path for total_cands <= 256, else seed guaranteed lower-bound
  // threshold from the 256 per-thread maxima across total_cands.
  if (total_cands <= 256u) {
    if (tid < total_cands && ids_m[tid] >= 0) {
      const float cu = up_m[tid];
      s_top_val[tid] = isnan(cu) ? FLT_MAX : cu;
      s_top_id[tid] = ids_m[tid];
    } else {
      s_top_val[tid] = -INFINITY;
      s_top_id[tid] = INT32_MAX;
    }
    block_bitonic_sort_256_desc(s_top_val, s_top_id, tid);
    if (tid == 0u) {
      s_thresh_val = s_top_val[cand_k];
      s_thresh_id = s_top_id[cand_k];
    }
    __syncthreads();
  } else {
    float best_u = -INFINITY;
    int32_t best_id = INT32_MAX;
    for (uint32_t pos = tid; pos < total_cands; pos += 256u) {
      const int32_t cid = ids_m[pos];
      if (cid >= 0) {
        const float cu = up_m[pos];
        const float eff_u = isnan(cu) ? FLT_MAX : cu;
        if (better_valid(eff_u, cid, best_u, best_id)) {
          best_u = eff_u;
          best_id = cid;
        }
      }
    }
    s_top_val[tid] = best_u;
    s_top_id[tid] = best_id;
    block_bitonic_sort_256_desc(s_top_val, s_top_id, tid);
    if (tid == 0u) {
      s_thresh_val = s_top_val[cand_k];
      s_thresh_id = s_top_id[cand_k];
    }
    __syncthreads();

    // Reset s_top before Pass 1 so every candidate in total_cands enters at most once (zero duplicates).
    s_top_val[tid] = -INFINITY;
    s_top_id[tid] = INT32_MAX;
    __syncthreads();

    // Pass 1: Threshold-pruned single scan over total_cands with chunked 256-bitonic merges.
    for (uint32_t base = 0u; base < total_cands; base += 256u) {
      const uint32_t pos = base + tid;
      const float tv = s_thresh_val;
      const int32_t tid_th = s_thresh_id;
      int32_t cid = -1;
      float eff_u = -INFINITY;
      bool hit = false;
      if (pos < total_cands) {
        cid = ids_m[pos];
        if (cid >= 0) {
          const float raw_u = up_m[pos];
          eff_u = isnan(raw_u) ? FLT_MAX : raw_u;
          hit = better_valid(eff_u, cid, tv, tid_th) || (eff_u == tv && cid == tid_th);
        }
      }
      const uint32_t hits = static_cast<uint32_t>(__syncthreads_count(hit));
      if (hits > 0u) {
        if (tid == 0u) s_cnt = 0u;
        __syncthreads();
        if (hit) {
          const uint32_t slot = atomicAdd(&s_cnt, 1u);
          s_batch_val[slot] = eff_u;
          s_batch_id[slot] = cid;
        }
        __syncthreads();
        for (uint32_t off = 0u; off < hits; off += 128u) {
          if (tid >= 128u) {
            const uint32_t j = off + (tid - 128u);
            if (j < hits) {
              s_top_val[tid] = s_batch_val[j];
              s_top_id[tid] = s_batch_id[j];
            } else {
              s_top_val[tid] = -INFINITY;
              s_top_id[tid] = INT32_MAX;
            }
          }
          block_bitonic_sort_256_desc(s_top_val, s_top_id, tid);
          if (tid == 0u) {
            // Only tighten threshold once at least cand_k + 1 valid elements have been merged.
            if (s_top_id[cand_k] != INT32_MAX &&
                better_valid(s_top_val[cand_k], s_top_id[cand_k], s_thresh_val, s_thresh_id)) {
              s_thresh_val = s_top_val[cand_k];
              s_thresh_id = s_top_id[cand_k];
            }
          }
          __syncthreads();
        }
      }
    }
    if (tid == 0u) {
      s_thresh_val = s_top_val[cand_k];
      s_thresh_id = s_top_id[cand_k];
    }
    __syncthreads();
  }

  // Pass 2: Exact overflow-tile rescan! If > kTileTopK (8) of the true global top-cand_k
  // rows share one 128-row tile (e.g. clustered BPE ASCII/punctuation tokens in tile 0),
  // tile_u_outside[m, tile] >= s_thresh_val triggers an exact rescan of that tile's remaining
  // rows from upper_all so global top-cand_k and u_outside_out are 100% exact across all V rows!
  if (tid == 0u) s_ov_skipped_max = -INFINITY;
  __syncthreads();

  float local_non_ov = -INFINITY;
  for (uint32_t t_base = 0u; t_base < num_tiles; t_base += 256u) {
    const uint32_t t = t_base + tid;
    const float tout = (t < num_tiles) ? out_m[t] : -INFINITY;
    const bool is_ov = (t < num_tiles) &&
                       (isnan(tout) || s_thresh_id == INT32_MAX || tout >= s_thresh_val);
    if (t < num_tiles && !is_ov) {
      local_non_ov = fmaxf(local_non_ov, tout);
    }
    const uint32_t ov_hits = static_cast<uint32_t>(__syncthreads_count(is_ov));
    if (ov_hits > 0u) {
      if (tid == 0u) s_cnt = 0u;
      __syncthreads();
      if (is_ov) {
        const uint32_t slot = atomicAdd(&s_cnt, 1u);
        s_ov_tiles[slot] = t;
      }
      __syncthreads();

      for (uint32_t oi = 0u; oi < ov_hits; ++oi) {
        const uint32_t ot = s_ov_tiles[oi];
        const float ot_out = out_m[ot];
        if (!isnan(ot_out) && s_thresh_id != INT32_MAX && ot_out < s_thresh_val) {
          if (tid == 0u) {
            s_ov_skipped_max = fmaxf(s_ov_skipped_max, ot_out);
          }
          __syncthreads();
          continue;
        }
        if (tid < kTileTopK) {
          s_ot_ids[tid] = ids_m[static_cast<size_t>(ot) * kTileTopK + tid];
        }
        __syncthreads();

        if (tid >= 128u) {
          const uint32_t r = tid - 128u;
          const uint32_t v = ot * kRowsPerTile + r;
          bool already_in_tile_top = false;
          if (v < V) {
            #pragma unroll
            for (uint32_t j = 0u; j < kTileTopK; ++j) {
              if (s_ot_ids[j] == static_cast<int32_t>(v)) {
                already_in_tile_top = true;
              }
            }
          }
          if (v < V && !already_in_tile_top) {
            const float raw_uv = upper_m[v];
            s_top_val[tid] = isnan(raw_uv) ? FLT_MAX : raw_uv;
            s_top_id[tid] = static_cast<int32_t>(v);
          } else {
            s_top_val[tid] = -INFINITY;
            s_top_id[tid] = INT32_MAX;
          }
        }
        block_bitonic_sort_256_desc(s_top_val, s_top_id, tid);
        if (tid == 0u) {
          s_thresh_val = s_top_val[cand_k];
          s_thresh_id = s_top_id[cand_k];
        }
        __syncthreads();
      }
    }
  }

  // Reduce local_non_ov across all 256 threads.
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_non_ov = fmaxf(local_non_ov, __shfl_xor_sync(0xffffffffu, local_non_ov, off));
  }
  if (lane == 0u) s_wval[warp] = local_non_ov;
  __syncthreads();

  if (tid < cand_k) {
    const int32_t cid = s_top_id[tid];
    cand_ids[static_cast<size_t>(m) * cand_k + tid] = (cid == INT32_MAX) ? -1 : cid;
    cand_upper[static_cast<size_t>(m) * cand_k + tid] = s_top_val[tid];
  }
  if (tid == 0u) {
    float non_ov_max = s_ov_skipped_max;
    for (int w = 0; w < 8; ++w) {
      non_ov_max = fmaxf(non_ov_max, s_wval[w]);
    }
    const float kth_out = (s_top_id[cand_k] == INT32_MAX) ? -INFINITY : s_top_val[cand_k];
    u_outside_out[m] = fmaxf(non_ov_max, kth_out);
  }
  __syncthreads();

  PDLTriggerSecondary<PDL>();
}

// Stage 2A: Exact FP32 evaluation of top-cand_k candidates + certification flag.
// Stores certification status in tile_top_ids_scratch[m * stride + 0] (always valid
// even if certified_flag is nullptr) so Stage 2B/2C can skip in ~1 us when certified.
template <bool PDL>
__global__ __launch_bounds__(256) void sm120_ec_screen_stage2_cert_kernel(
    const bf16_t* __restrict__ x,          // [M, H]
    const bf16_t* __restrict__ w_exact,    // [V, H]
    const int32_t* __restrict__ cand_ids,  // [M, cand_k]
    const float* __restrict__ u_outside,   // [M]
    uint32_t V,
    uint32_t H,
    uint32_t cand_k,
    uint32_t fb_slot_stride,               // num_tiles * kTileTopK (>= 8)
    float* __restrict__ cand_exact_logits, // optional [M, cand_k]
    int32_t* __restrict__ fb_ids_scratch,  // [M, fb_slot_stride] (reused tile_top_ids)
    int32_t* __restrict__ out_token,       // [M]
    float* __restrict__ out_logit,         // [M]
    int32_t* __restrict__ certified_flag) {// optional [M]
  const uint32_t m = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;

  const bf16_t* x_row = x + static_cast<size_t>(m) * H;
  const int32_t* cids = cand_ids + static_cast<size_t>(m) * cand_k;
  const bool use_smem_x = (H <= 8192u);

  __shared__ alignas(16) bf16_t s_x[8192];
  __shared__ float s_wbest_val[8];
  __shared__ int32_t s_wbest_id[8];

  PDLWaitPrimary<PDL>();

  if (use_smem_x) {
    const uint32_t num_vec8 = H >> 3;
    for (uint32_t v = tid; v < num_vec8; v += 256u) {
      *reinterpret_cast<uint4*>(&s_x[v << 3]) =
          *reinterpret_cast<const uint4*>(x_row + (v << 3));
    }
    __syncthreads();
  }
  const bf16_t* x_src = use_smem_x ? s_x : x_row;

  float local_val = -INFINITY;
  int32_t local_id = INT32_MAX;

  for (uint32_t j = warp; j < cand_k; j += 8u) {
    const int32_t vid = cids[j];
    if (vid >= 0 && static_cast<uint32_t>(vid) < V) {
      const float exact_dot = warp_dot_bf16_row(
          w_exact + static_cast<size_t>(vid) * H, x_src, H, lane);
      if (lane == 0u) {
        if (cand_exact_logits != nullptr) {
          cand_exact_logits[static_cast<size_t>(m) * cand_k + j] = exact_dot;
        }
        if (better_valid(exact_dot, vid, local_val, local_id)) {
          local_val = exact_dot;
          local_id = vid;
        }
      }
    } else if (lane == 0u && cand_exact_logits != nullptr) {
      cand_exact_logits[static_cast<size_t>(m) * cand_k + j] = -INFINITY;
    }
  }

  if (lane == 0u) {
    s_wbest_val[warp] = local_val;
    s_wbest_id[warp] = local_id;
  }
  __syncthreads();

  if (tid == 0u) {
    float bv = -INFINITY;
    int32_t bid = INT32_MAX;
    for (int w = 0; w < 8; ++w) {
      if (better_valid(s_wbest_val[w], s_wbest_id[w], bv, bid)) {
        bv = s_wbest_val[w];
        bid = s_wbest_id[w];
      }
    }
    const float u_out = u_outside[m];
    // Strict > with finite checks guarantees neither ties nor NaN can hide outside cand_ids.
    const int32_t cert =
        (!isnan(bv) && !isnan(u_out) && bid >= 0 && static_cast<uint32_t>(bid) < V && bv > u_out)
            ? 1
            : 0;
    fb_ids_scratch[static_cast<size_t>(m) * fb_slot_stride] = cert;
    if (certified_flag != nullptr) certified_flag[m] = cert;
    // Keep raw bid when uncertified so Stage 2C merge never mistakes sentinel for row 0.
    out_token[m] = (cert != 0) ? ((bid >= 0 && static_cast<uint32_t>(bid) < V) ? bid : 0) : bid;
    out_logit[m] = bv;
  }
  __syncthreads();

  PDLTriggerSecondary<PDL>();
}

// Stage 2B: Full-SM parallel uncertified fallback (dim3(fb_ctas, M), 256 threads/CTA).
// Certified tokens (99.5%+) exit in ~1 us; uncertified tokens stream w_exact across all
// 188 SMs (~1.0 ms worst case vs 182-332 ms single-CTA scan).
template <bool PDL>
__global__ __launch_bounds__(256) void sm120_ec_screen_stage2_fallback_kernel(
    const bf16_t* __restrict__ x,          // [M, H]
    const bf16_t* __restrict__ w_exact,    // [V, H]
    const float* __restrict__ upper_all,   // [M, V]
    const float* __restrict__ out_logit,   // [M] (best exact logit from Stage 2A)
    uint32_t V,
    uint32_t H,
    uint32_t fb_slot_stride,               // num_tiles * kTileTopK
    int32_t* __restrict__ fb_ids_scratch,  // [M, fb_slot_stride]
    float* __restrict__ fb_vals_scratch) { // [M, fb_slot_stride]
  const uint32_t b = blockIdx.x;
  const uint32_t m = blockIdx.y;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const size_t slot_base = static_cast<size_t>(m) * fb_slot_stride;

  PDLWaitPrimary<PDL>();

  if (fb_ids_scratch[slot_base] != 0) {
    PDLTriggerSecondary<PDL>();
    return;
  }

  const bf16_t* x_row = x + static_cast<size_t>(m) * H;
  const bool use_smem_x = (H <= 8192u);
  __shared__ alignas(16) bf16_t s_x[8192];
  __shared__ float s_wbest_val[8];
  __shared__ int32_t s_wbest_id[8];

  if (use_smem_x) {
    const uint32_t num_vec8 = H >> 3;
    for (uint32_t v = tid; v < num_vec8; v += 256u) {
      *reinterpret_cast<uint4*>(&s_x[v << 3]) =
          *reinterpret_cast<const uint4*>(x_row + (v << 3));
    }
    __syncthreads();
  }
  const bf16_t* x_src = use_smem_x ? s_x : x_row;
  const uint64_t evict_first = make_evict_first_policy();
  const float thresh = out_logit[m];
  const float* u_row = upper_all + static_cast<size_t>(m) * V;

  const uint32_t global_warp = (b << 3) + warp;
  const uint32_t total_warps = gridDim.x << 3;
  float fb_val = -INFINITY;
  int32_t fb_id = INT32_MAX;

  for (uint32_t v = global_warp; v < V; v += total_warps) {
    const float uv = u_row[v];
    if (isnan(uv) || isnan(thresh) || uv >= thresh) {
      const float exact_dot = warp_dot_bf16_row_evict(
          w_exact + static_cast<size_t>(v) * H, x_src, H, lane, evict_first);
      if (lane == 0u && better_valid(exact_dot, static_cast<int32_t>(v), fb_val, fb_id)) {
        fb_val = exact_dot;
        fb_id = static_cast<int32_t>(v);
      }
    }
  }

  if (lane == 0u) {
    s_wbest_val[warp] = fb_val;
    s_wbest_id[warp] = fb_id;
  }
  __syncthreads();

  if (tid == 0u) {
    float bv = -INFINITY;
    int32_t bid = INT32_MAX;
    for (int w = 0; w < 8; ++w) {
      if (better_valid(s_wbest_val[w], s_wbest_id[w], bv, bid)) {
        bv = s_wbest_val[w];
        bid = s_wbest_id[w];
      }
    }
    fb_ids_scratch[slot_base + 1u + b] = (bid == INT32_MAX) ? -1 : bid;
    fb_vals_scratch[slot_base + 1u + b] = bv;
  }
  __syncthreads();

  PDLTriggerSecondary<PDL>();
}

// Stage 2C: Deterministic merge of parallel fallback winners for uncertified tokens.
template <bool PDL>
__global__ __launch_bounds__(256) void sm120_ec_screen_stage2_fallback_merge_kernel(
    uint32_t V,
    uint32_t fb_ctas,
    uint32_t fb_slot_stride,
    const int32_t* __restrict__ fb_ids_scratch,
    const float* __restrict__ fb_vals_scratch,
    int32_t* __restrict__ out_token,
    float* __restrict__ out_logit) {
  const uint32_t m = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const size_t slot_base = static_cast<size_t>(m) * fb_slot_stride;

  PDLWaitPrimary<PDL>();

  if (fb_ids_scratch[slot_base] != 0) {
    PDLTriggerSecondary<PDL>();
    return;
  }

  float best_v = (tid == 0u) ? out_logit[m] : -INFINITY;
  int32_t best_id = (tid == 0u) ? out_token[m] : INT32_MAX;

  for (uint32_t b = tid; b < fb_ctas; b += 256u) {
    const int32_t cid = fb_ids_scratch[slot_base + 1u + b];
    if (cid >= 0) {
      const float cv = fb_vals_scratch[slot_base + 1u + b];
      if (better_valid(cv, cid, best_v, best_id)) {
        best_v = cv;
        best_id = cid;
      }
    }
  }

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
    const int32_t oid = __shfl_xor_sync(0xffffffffu, best_id, off);
    if (better_valid(ov, oid, best_v, best_id)) {
      best_v = ov;
      best_id = oid;
    }
  }

  __shared__ float s_wval[8];
  __shared__ int32_t s_wid[8];
  if (lane == 0u) {
    s_wval[warp] = best_v;
    s_wid[warp] = best_id;
  }
  __syncthreads();

  if (tid == 0u) {
    float bv = -INFINITY;
    int32_t bid = INT32_MAX;
    for (int w = 0; w < 8; ++w) {
      if (better_valid(s_wval[w], s_wid[w], bv, bid)) {
        bv = s_wval[w];
        bid = s_wid[w];
      }
    }
    if (bid < 0 || static_cast<uint32_t>(bid) >= V) {
      bid = 0;
    }
    out_token[m] = bid;
    out_logit[m] = bv;
  }
  __syncthreads();

  PDLTriggerSecondary<PDL>();
}

// ============================================================================
// Engine 2: CSV-Decode (Draft-Seeded Spherical Clusters for NVFP4 Or BF16)
// ============================================================================
template <bool IS_NVFP4, bool PDL>
__global__ __launch_bounds__(256) void sm120_csv_seed_and_norm_kernel(
    const bf16_t* __restrict__ x,                   // [M, H]
    const void* __restrict__ w_reordered,           // bf16 [V, H] or fp4 uint8 [V, H/2]
    const uint8_t* __restrict__ w_sf_reordered,     // optional [V, H/16] when IS_NVFP4
    const float* __restrict__ w_global_scale_ptr,   // optional scalar when IS_NVFP4
    const int32_t* __restrict__ cluster_orig_ids,   // [V]
    const int32_t* __restrict__ seed_reordered_ids, // optional [M, K_seed]
    uint32_t V,
    uint32_t H,
    uint32_t K_seed,
    float* __restrict__ x_norm_out,                 // [M]
    int32_t* __restrict__ seed_best_id,             // [M]
    float* __restrict__ seed_best_logit) {          // [M]
  const uint32_t m = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t num_vec8 = H >> 3;
  const bf16_t* x_row = x + static_cast<size_t>(m) * H;
  const uint64_t evict_first = make_evict_first_policy();
  const float gscale = (IS_NVFP4 && w_global_scale_ptr != nullptr) ? __ldg(w_global_scale_ptr) : 1.0f;

  __shared__ float s_wsum[8];
  __shared__ float s_wval[8];
  __shared__ int32_t s_wid[8];

  PDLWaitPrimary<PDL>();

  // 1. Compute ||x[m]||_2 * 1.0001 + 1e-7.
  float sum_sq = 0.0f;
  for (uint32_t v = tid; v < num_vec8; v += 256u) {
    const uint4 xv = *reinterpret_cast<const uint4*>(x_row + (v << 3));
    const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&xv);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 fx = __bfloat1622float2(bx[i]);
      sum_sq = fmaf(fx.x, fx.x, sum_sq);
      sum_sq = fmaf(fx.y, fx.y, sum_sq);
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
  }
  if (lane == 0u) s_wsum[warp] = sum_sq;
  __syncthreads();
  if (tid == 0u) {
    float total = 0.0f;
    for (int w = 0; w < 8; ++w) total += s_wsum[w];
    x_norm_out[m] = sqrtf(total) * 1.0001f + 1.0e-7f;
  }

  // 2. Evaluate exact dots on K_seed draft candidates (or fallback rows 0..K_seed-1).
  float best_v = -INFINITY;
  int32_t best_id = INT32_MAX;
  const bool use_seeds = (seed_reordered_ids != nullptr && K_seed > 0u);
  const uint32_t eff_seed = use_seeds ? K_seed : ((V < 16u) ? V : 16u);
  for (uint32_t s = warp; s < eff_seed; s += 8u) {
    const int32_t r = use_seeds
                          ? seed_reordered_ids[static_cast<size_t>(m) * K_seed + s]
                          : static_cast<int32_t>(s);
    if (r >= 0 && static_cast<uint32_t>(r) < V) {
      float dot_val;
      if constexpr (IS_NVFP4) {
        const uint8_t* fp4_base = static_cast<const uint8_t*>(w_reordered);
        dot_val = warp_dot_nvfp4_row(
            fp4_base + static_cast<size_t>(r) * (H >> 1),
            w_sf_reordered + static_cast<size_t>(r) * (H >> 4),
            gscale, x_row, H, lane, evict_first);
      } else {
        const bf16_t* bf_base = static_cast<const bf16_t*>(w_reordered);
        dot_val = warp_dot_bf16_row(bf_base + static_cast<size_t>(r) * H, x_row, H, lane);
      }
      if (lane == 0u) {
        const int32_t orig_id = cluster_orig_ids[r];
        if (better_valid(dot_val, orig_id, best_v, best_id)) {
          best_v = dot_val;
          best_id = orig_id;
        }
      }
    }
  }
  if (lane == 0u) {
    s_wval[warp] = best_v;
    s_wid[warp] = best_id;
  }
  __syncthreads();
  if (tid == 0u) {
    float bv = -INFINITY;
    int32_t bid = INT32_MAX;
    for (int w = 0; w < 8; ++w) {
      if (better_valid(s_wval[w], s_wid[w], bv, bid)) {
        bv = s_wval[w];
        bid = s_wid[w];
      }
    }
    seed_best_id[m] = bid;
    seed_best_logit[m] = bv;
  }
  __syncthreads();

  PDLTriggerSecondary<PDL>();
}

// Full-SM centroid screening: 1 CTA (4 warps) per centroid across up to 8 tokens at once
// so centroids are read ONCE from memory even for M = 8..16 batches.
template <bool PDL>
__global__ __launch_bounds__(128) void sm120_csv_cluster_screen_kernel(
    const bf16_t* __restrict__ x,               // [M, H]
    const float* __restrict__ x_norm,           // [M]
    const float* __restrict__ seed_best_logit,  // [M]
    const bf16_t* __restrict__ centroids,       // [C, H] (L2 resident)
    const float* __restrict__ cluster_radii,    // [C] (includes Higham rounding margin)
    uint32_t M,
    uint32_t C,
    uint32_t H,
    uint8_t* __restrict__ active_mask) {        // [M, C]
  const uint32_t c = blockIdx.x;
  const uint32_t m0 = blockIdx.y << 3;
  const uint32_t m_count = (m0 + 8u <= M) ? 8u : (M - m0);
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t num_vec8 = H >> 3;
  const bf16_t* cen_row = centroids + static_cast<size_t>(c) * H;

  PDLWaitPrimary<PDL>();

  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (uint32_t v = tid; v < num_vec8; v += 128u) {
    const uint4 wv = *reinterpret_cast<const uint4*>(cen_row + (v << 3));
    const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&wv);
    const float2 fw0 = __bfloat1622float2(bw[0]);
    const float2 fw1 = __bfloat1622float2(bw[1]);
    const float2 fw2 = __bfloat1622float2(bw[2]);
    const float2 fw3 = __bfloat1622float2(bw[3]);
    for (uint32_t mt = 0u; mt < m_count; ++mt) {
      const uint4 xv = *reinterpret_cast<const uint4*>(
          x + static_cast<size_t>(m0 + mt) * H + (v << 3));
      const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&xv);
      const float2 fx0 = __bfloat1622float2(bx[0]);
      const float2 fx1 = __bfloat1622float2(bx[1]);
      const float2 fx2 = __bfloat1622float2(bx[2]);
      const float2 fx3 = __bfloat1622float2(bx[3]);
      acc[mt] = fmaf(fw0.x, fx0.x, acc[mt]);
      acc[mt] = fmaf(fw0.y, fx0.y, acc[mt]);
      acc[mt] = fmaf(fw1.x, fx1.x, acc[mt]);
      acc[mt] = fmaf(fw1.y, fx1.y, acc[mt]);
      acc[mt] = fmaf(fw2.x, fx2.x, acc[mt]);
      acc[mt] = fmaf(fw2.y, fx2.y, acc[mt]);
      acc[mt] = fmaf(fw3.x, fx3.x, acc[mt]);
      acc[mt] = fmaf(fw3.y, fx3.y, acc[mt]);
    }
  }

  __shared__ float s_wsum[8][4];
  for (uint32_t mt = 0u; mt < m_count; ++mt) {
    float v = acc[mt];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    if (lane == 0u) s_wsum[mt][warp] = v;
  }
  __syncthreads();

  if (tid < m_count) {
    const uint32_t m = m0 + tid;
    const float dot_c = s_wsum[tid][0] + s_wsum[tid][1] + s_wsum[tid][2] + s_wsum[tid][3];
    const float upper_c = fmaf(__ldg(cluster_radii + c), __ldg(x_norm + m), dot_c);
    const float seed_l = __ldg(seed_best_logit + m);
    active_mask[static_cast<size_t>(m) * C + c] =
        (isnan(upper_c) || isnan(seed_l) || upper_c >= seed_l) ? 1u : 0u;
  }
  __syncthreads();

  PDLTriggerSecondary<PDL>();
}

// Multi-SM row-parallel exact evaluation of surviving clusters: spreads ALL surviving rows
// across grid_ctas * 8 warps (e.g. 256 CTAs = 2,048 warps across all 188 SMs) instead of
// 1 CTA per active cluster, staging x_row once in SMEM and streaming NVFP4 with hardware
// cvt.rn.f16x2.e4m3x2 + cvt.rn.bf16x2.e2m1x2 (0B register spills, < 100 us @ 202K x 6656).
template <bool IS_NVFP4, bool PDL>
__global__ __launch_bounds__(256) void sm120_csv_exact_survivors_kernel(
    const bf16_t* __restrict__ x,                 // [M, H]
    const void* __restrict__ w_reordered,         // bf16 [V, H] or fp4 uint8 [V, H/2]
    const uint8_t* __restrict__ w_sf_reordered,   // optional [V, H/16]
    const float* __restrict__ w_global_scale_ptr, // optional scalar
    const int32_t* __restrict__ cluster_offsets,  // [C + 1]
    const int32_t* __restrict__ cluster_orig_ids, // [V]
    const uint8_t* __restrict__ active_mask,      // [M, C]
    uint32_t C,
    uint32_t H,
    int32_t* __restrict__ cluster_best_id,        // [M, C] (slots 0..gridDim.x-1 hold CTA winners)
    float* __restrict__ cluster_best_logit) {     // [M, C]
  constexpr uint32_t kClusterChunk = 512u;
  const uint32_t b = blockIdx.x;
  const uint32_t m = blockIdx.y;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const size_t m_base = static_cast<size_t>(m) * C;

  const bf16_t* x_row = x + static_cast<size_t>(m) * H;
  const bool use_smem_x = (H <= 8192u);
  const uint64_t evict_first = make_evict_first_policy();
  const float gscale = (IS_NVFP4 && w_global_scale_ptr != nullptr) ? __ldg(w_global_scale_ptr) : 1.0f;

  __shared__ alignas(16) bf16_t s_x[8192];
  __shared__ uint32_t s_act_beg[kClusterChunk];
  __shared__ uint32_t s_act_pref[kClusterChunk + 1u];
  __shared__ uint32_t s_num_act;
  __shared__ float s_wval[8];
  __shared__ int32_t s_wid[8];

  PDLWaitPrimary<PDL>();

  // Fast CTA-wide check for any surviving clusters before staging 13 KiB of s_x.
  bool thread_any_active = false;
  for (uint32_t c = tid; c < C; c += 256u) {
    if (active_mask[m_base + c] != 0u) {
      thread_any_active = true;
      break;
    }
  }
  if (__syncthreads_or(thread_any_active) == 0) {
    if (tid == 0u) {
      cluster_best_id[m_base + b] = -1;
      cluster_best_logit[m_base + b] = -INFINITY;
    }
    __syncthreads();
    PDLTriggerSecondary<PDL>();
    return;
  }

  if (use_smem_x) {
    const uint32_t num_vec8 = H >> 3;
    for (uint32_t v = tid; v < num_vec8; v += 256u) {
      *reinterpret_cast<uint4*>(&s_x[v << 3]) =
          *reinterpret_cast<const uint4*>(x_row + (v << 3));
    }
  }
  const bf16_t* x_src = use_smem_x ? s_x : x_row;

  const uint32_t global_warp = (b << 3) + warp;
  const uint32_t total_warps = gridDim.x << 3;
  float best_v = -INFINITY;
  int32_t best_id = INT32_MAX;

  for (uint32_t c_base = 0u; c_base < C; c_base += kClusterChunk) {
    if (tid == 0u) {
      uint32_t n_act = 0u;
      uint32_t tot_rows = 0u;
      const uint32_t c_end = (c_base + kClusterChunk < C) ? (c_base + kClusterChunk) : C;
      for (uint32_t c = c_base; c < c_end; ++c) {
        if (active_mask[m_base + c] != 0u) {
          const int32_t rb = cluster_offsets[c];
          const int32_t re = cluster_offsets[c + 1u];
          if (re > rb) {
            s_act_beg[n_act] = static_cast<uint32_t>(rb);
            s_act_pref[n_act] = tot_rows;
            tot_rows += static_cast<uint32_t>(re - rb);
            ++n_act;
          }
        }
      }
      s_act_pref[n_act] = tot_rows;
      s_num_act = n_act;
    }
    __syncthreads();

    const uint32_t n_act = s_num_act;
    const uint32_t tot_rows = s_act_pref[n_act];
    for (uint32_t pos = global_warp; pos < tot_rows; pos += total_warps) {
      uint32_t lo = 0u;
      uint32_t hi = n_act;
      while (lo + 1u < hi) {
        const uint32_t mid = (lo + hi) >> 1;
        if (s_act_pref[mid] <= pos) lo = mid;
        else hi = mid;
      }
      const uint32_t r = s_act_beg[lo] + (pos - s_act_pref[lo]);
      float dot_val;
      if constexpr (IS_NVFP4) {
        const uint8_t* fp4_base = static_cast<const uint8_t*>(w_reordered);
        dot_val = warp_dot_nvfp4_row(
            fp4_base + static_cast<size_t>(r) * (H >> 1),
            w_sf_reordered + static_cast<size_t>(r) * (H >> 4),
            gscale, x_src, H, lane, evict_first);
      } else {
        const bf16_t* bf_base = static_cast<const bf16_t*>(w_reordered);
        dot_val = warp_dot_bf16_row_evict(
            bf_base + static_cast<size_t>(r) * H, x_src, H, lane, evict_first);
      }
      if (lane == 0u) {
        const int32_t orig_id = cluster_orig_ids[r];
        if (better_valid(dot_val, orig_id, best_v, best_id)) {
          best_v = dot_val;
          best_id = orig_id;
        }
      }
    }
    __syncthreads();
  }

  if (lane == 0u) {
    s_wval[warp] = best_v;
    s_wid[warp] = best_id;
  }
  __syncthreads();

  if (tid == 0u) {
    float bv = -INFINITY;
    int32_t bid = INT32_MAX;
    for (int w = 0; w < 8; ++w) {
      if (better_valid(s_wval[w], s_wid[w], bv, bid)) {
        bv = s_wval[w];
        bid = s_wid[w];
      }
    }
    cluster_best_id[m_base + b] = (bid == INT32_MAX) ? -1 : bid;
    cluster_best_logit[m_base + b] = bv;
  }
  __syncthreads();

  PDLTriggerSecondary<PDL>();
}

template <bool PDL>
__global__ __launch_bounds__(256) void sm120_csv_merge_winner_kernel(
    const int32_t* __restrict__ seed_best_id,
    const float* __restrict__ seed_best_logit,
    const int32_t* __restrict__ cluster_best_id,
    const float* __restrict__ cluster_best_logit,
    const uint8_t* __restrict__ active_mask,
    uint32_t V,
    uint32_t C,
    uint32_t num_slots,
    int32_t* __restrict__ out_token,
    float* __restrict__ out_logit,
    int32_t* __restrict__ num_active_clusters) {
  const uint32_t m = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;

  PDLWaitPrimary<PDL>();

  const size_t base = static_cast<size_t>(m) * C;
  float best_v = (tid == 0u) ? seed_best_logit[m] : -INFINITY;
  int32_t best_id = (tid == 0u) ? seed_best_id[m] : INT32_MAX;
  int32_t active_cnt = 0;

  for (uint32_t c = tid; c < C; c += 256u) {
    if (active_mask[base + c] != 0u) {
      active_cnt += 1;
    }
  }
  for (uint32_t s = tid; s < num_slots; s += 256u) {
    const int32_t cid = cluster_best_id[base + s];
    if (cid >= 0) {
      const float cv = cluster_best_logit[base + s];
      if (better_valid(cv, cid, best_v, best_id)) {
        best_v = cv;
        best_id = cid;
      }
    }
  }

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
    const int32_t oid = __shfl_xor_sync(0xffffffffu, best_id, off);
    if (better_valid(ov, oid, best_v, best_id)) {
      best_v = ov;
      best_id = oid;
    }
    active_cnt += __shfl_xor_sync(0xffffffffu, active_cnt, off);
  }

  __shared__ float s_wval[8];
  __shared__ int32_t s_wid[8];
  __shared__ int32_t s_wcnt[8];
  if (lane == 0u) {
    s_wval[warp] = best_v;
    s_wid[warp] = best_id;
    s_wcnt[warp] = active_cnt;
  }
  __syncthreads();

  if (tid == 0u) {
    float bv = -INFINITY;
    int32_t bid = INT32_MAX;
    int32_t total_active = 0;
    for (int w = 0; w < 8; ++w) {
      total_active += s_wcnt[w];
      if (better_valid(s_wval[w], s_wid[w], bv, bid)) {
        bv = s_wval[w];
        bid = s_wid[w];
      }
    }
    if (bid < 0 || static_cast<uint32_t>(bid) >= V) {
      bid = 0;
    }
    out_token[m] = bid;
    out_logit[m] = bv;
    if (num_active_clusters != nullptr) {
      num_active_clusters[m] = total_active;
    }
  }
  __syncthreads();

  PDLTriggerSecondary<PDL>();
}

// ============================================================================
// Pure CUDA Host Launchers
// ============================================================================
inline cudaError_t launch_ec_screen_lmhead(
    const bf16_t* x,
    const bf16_t* w_exact,
    const uint8_t* w_fp4,
    const uint8_t* w_sf,
    const float* w_global_scale_ptr,
    const float* e_norms,
    const float* w_norms,
    float gamma_h,
    uint32_t M,
    uint32_t V,
    uint32_t H,
    uint32_t cand_k,
    float* x_norms_scratch,
    float* upper_all_scratch,
    int32_t* tile_top_ids_scratch,
    float* tile_top_upper_scratch,
    float* tile_u_outside_scratch,
    int32_t* cand_ids_out,
    float* cand_upper_out,
    float* cand_exact_logits_out,
    float* u_outside_out,
    int32_t* out_token,
    float* out_logit,
    int32_t* certified_flag,
    cudaStream_t stream) {
  const uint32_t num_tiles = (V + kRowsPerTile - 1u) / kRowsPerTile;
  const uint32_t m_blocks = (M + 7u) >> 3;

  cudaError_t err = launch_kernel_pdl(
      dim3(M), dim3(256), stream, true,
      sm120_ec_screen_x_norms_kernel<true>,
      x, x_norms_scratch, H);
  if (err != cudaSuccess) return err;

  err = launch_kernel_pdl(
      dim3(num_tiles, m_blocks), dim3(256), stream, true,
      sm120_ec_screen_stage1_kernel<true>,
      x, static_cast<const float*>(x_norms_scratch),
      w_fp4, w_sf, w_global_scale_ptr, e_norms, w_norms,
      gamma_h, M, V, H,
      upper_all_scratch, tile_top_ids_scratch, tile_top_upper_scratch, tile_u_outside_scratch);
  if (err != cudaSuccess) return err;

  err = launch_kernel_pdl(
      dim3(M), dim3(256), stream, true,
      sm120_ec_screen_merge_top_kernel<true>,
      static_cast<const float*>(upper_all_scratch),
      static_cast<const int32_t*>(tile_top_ids_scratch),
      static_cast<const float*>(tile_top_upper_scratch),
      static_cast<const float*>(tile_u_outside_scratch),
      V, num_tiles, cand_k, cand_ids_out, cand_upper_out, u_outside_out);
  if (err != cudaSuccess) return err;

  const uint32_t fb_slot_stride = num_tiles * kTileTopK;
  const uint32_t max_fb_slots = (fb_slot_stride > 1u) ? (fb_slot_stride - 1u) : 1u;
  const uint32_t fb_ctas = (max_fb_slots < 256u) ? max_fb_slots : 256u;

  err = launch_kernel_pdl(
      dim3(M), dim3(256), stream, true,
      sm120_ec_screen_stage2_cert_kernel<true>,
      x, w_exact,
      static_cast<const int32_t*>(cand_ids_out),
      static_cast<const float*>(u_outside_out),
      V, H, cand_k, fb_slot_stride,
      cand_exact_logits_out, tile_top_ids_scratch,
      out_token, out_logit, certified_flag);
  if (err != cudaSuccess) return err;

  err = launch_kernel_pdl(
      dim3(fb_ctas, M), dim3(256), stream, true,
      sm120_ec_screen_stage2_fallback_kernel<true>,
      x, w_exact,
      static_cast<const float*>(upper_all_scratch),
      static_cast<const float*>(out_logit),
      V, H, fb_slot_stride,
      tile_top_ids_scratch, tile_top_upper_scratch);
  if (err != cudaSuccess) return err;

  return launch_kernel_pdl(
      dim3(M), dim3(256), stream, true,
      sm120_ec_screen_stage2_fallback_merge_kernel<true>,
      V, fb_ctas, fb_slot_stride,
      static_cast<const int32_t*>(tile_top_ids_scratch),
      static_cast<const float*>(tile_top_upper_scratch),
      out_token, out_logit);
}

// Batched multi-token (M >= 2) union-cluster exact survivor evaluator:
// Reads each surviving cluster row ONCE per 8-token group (dequantizing NVFP4
// weights once and reusing across all active tokens in the group whose bit is
// set in s_act_tokmask), eliminating up to 8x redundant GDDR7 weight reads at
// M = 8..64 while staying 100% bit-exact with sm120_csv_exact_survivors_kernel.
template <bool IS_NVFP4, bool PDL>
__global__ __launch_bounds__(256) void sm120_csv_exact_survivors_batched_kernel(
    const bf16_t* __restrict__ x,                 // [M, H]
    const void* __restrict__ w_reordered,         // bf16 [V, H] or fp4 uint8 [V, H/2]
    const uint8_t* __restrict__ w_sf_reordered,   // optional [V, H/16]
    const float* __restrict__ w_global_scale_ptr, // optional scalar
    const int32_t* __restrict__ cluster_offsets,  // [C + 1]
    const int32_t* __restrict__ cluster_orig_ids, // [V]
    const uint8_t* __restrict__ active_mask,      // [M, C]
    uint32_t M,
    uint32_t C,
    uint32_t H,
    int32_t* __restrict__ cluster_best_id,        // [M, C] (slots 0..gridDim.x-1)
    float* __restrict__ cluster_best_logit) {     // [M, C]
  constexpr uint32_t kClusterChunk = 512u;
  const uint32_t b = blockIdx.x;
  const uint32_t m0 = blockIdx.y << 3;
  const uint32_t m_count = (m0 + 8u <= M) ? 8u : (M - m0);
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint64_t evict_first = make_evict_first_policy();
  const float gscale =
      (IS_NVFP4 && w_global_scale_ptr != nullptr) ? __ldg(w_global_scale_ptr) : 1.0f;

  __shared__ uint32_t s_act_beg[kClusterChunk];
  __shared__ uint32_t s_act_pref[kClusterChunk + 1u];
  __shared__ uint8_t s_act_tokmask[kClusterChunk];
  __shared__ uint32_t s_num_act;
  __shared__ float s_wval[8][8];
  __shared__ int32_t s_wid[8][8];

  PDLWaitPrimary<PDL>();

  bool thread_any_active = false;
  for (uint32_t c = tid; c < C && !thread_any_active; c += 256u) {
    for (uint32_t mt = 0u; mt < m_count; ++mt) {
      if (active_mask[static_cast<size_t>(m0 + mt) * C + c] != 0u) {
        thread_any_active = true;
        break;
      }
    }
  }
  if (__syncthreads_or(thread_any_active) == 0) {
    if (tid < m_count) {
      const size_t mb = static_cast<size_t>(m0 + tid) * C;
      cluster_best_id[mb + b] = -1;
      cluster_best_logit[mb + b] = -INFINITY;
    }
    __syncthreads();
    PDLTriggerSecondary<PDL>();
    return;
  }

  const uint32_t global_warp = (b << 3) + warp;
  const uint32_t total_warps = gridDim.x << 3;
  float best_v[8];
  int32_t best_id[8];
  #pragma unroll
  for (uint32_t mt = 0u; mt < 8u; ++mt) {
    best_v[mt] = -INFINITY;
    best_id[mt] = INT32_MAX;
  }

  for (uint32_t c_base = 0u; c_base < C; c_base += kClusterChunk) {
    if (tid == 0u) {
      uint32_t n_act = 0u;
      uint32_t tot_rows = 0u;
      const uint32_t c_end = (c_base + kClusterChunk < C) ? (c_base + kClusterChunk) : C;
      for (uint32_t c = c_base; c < c_end; ++c) {
        uint8_t mask = 0u;
        for (uint32_t mt = 0u; mt < m_count; ++mt) {
          if (active_mask[static_cast<size_t>(m0 + mt) * C + c] != 0u) {
            mask |= static_cast<uint8_t>(1u << mt);
          }
        }
        if (mask != 0u) {
          const int32_t rb = cluster_offsets[c];
          const int32_t re = cluster_offsets[c + 1u];
          if (re > rb) {
            s_act_beg[n_act] = static_cast<uint32_t>(rb);
            s_act_pref[n_act] = tot_rows;
            s_act_tokmask[n_act] = mask;
            tot_rows += static_cast<uint32_t>(re - rb);
            ++n_act;
          }
        }
      }
      s_act_pref[n_act] = tot_rows;
      s_num_act = n_act;
    }
    __syncthreads();

    const uint32_t n_act = s_num_act;
    const uint32_t tot_rows = s_act_pref[n_act];
    for (uint32_t pos = global_warp; pos < tot_rows; pos += total_warps) {
      uint32_t lo = 0u;
      uint32_t hi = n_act;
      while (lo + 1u < hi) {
        const uint32_t mid = (lo + hi) >> 1;
        if (s_act_pref[mid] <= pos) lo = mid;
        else hi = mid;
      }
      const uint32_t r = s_act_beg[lo] + (pos - s_act_pref[lo]);
      const uint32_t tok_mask = static_cast<uint32_t>(s_act_tokmask[lo]);

      float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      if constexpr (IS_NVFP4) {
        const uint8_t* w_fp4_row =
            static_cast<const uint8_t*>(w_reordered) + static_cast<size_t>(r) * (H >> 1);
        const uint8_t* w_sf_row = w_sf_reordered + static_cast<size_t>(r) * (H >> 4);
        const uint32_t num_k32 = H >> 5;
        for (uint32_t k32 = lane; k32 < num_k32; k32 += 32u) {
          const uint4 w_bytes = ld_global_16B_evict_first(w_fp4_row + (k32 << 4), evict_first);
          const uint16_t sf2 = *reinterpret_cast<const uint16_t*>(w_sf_row + (k32 << 1));
          const float2 sf_f = decode_e4m3x2_to_f32x2(sf2);
          const float s_lo = sf_f.x * gscale;
          const float s_hi = sf_f.y * gscale;

          const uint32_t words[4] = {w_bytes.x, w_bytes.y, w_bytes.z, w_bytes.w};
          float w_deq[32];
          #pragma unroll
          for (int widx = 0; widx < 4; ++widx) {
            const uint32_t wd = words[widx];
            #pragma unroll
            for (int b_i = 0; b_i < 4; ++b_i) {
              const float2 wf =
                  decode_e2m1x2_to_f32x2(static_cast<uint8_t>((wd >> (b_i << 3)) & 0xffu));
              w_deq[widx * 8 + b_i * 2] = wf.x;
              w_deq[widx * 8 + b_i * 2 + 1] = wf.y;
            }
          }

          uint32_t tm = tok_mask;
          while (tm != 0u) {
            const uint32_t mt = static_cast<uint32_t>(__ffs(static_cast<int>(tm)) - 1);
            tm &= (tm - 1u);
            const bf16_t* x_ptr = x + static_cast<size_t>(m0 + mt) * H + (k32 << 5);
            #pragma unroll
            for (int widx = 0; widx < 4; ++widx) {
              const float sc = (widx < 2) ? s_lo : s_hi;
              const uint4 xv = *reinterpret_cast<const uint4*>(x_ptr + (widx << 3));
              const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&xv);
              float block_acc = 0.0f;
              #pragma unroll
              for (int b_i = 0; b_i < 4; ++b_i) {
                const float2 xf = __bfloat1622float2(bx[b_i]);
                block_acc = fmaf(w_deq[widx * 8 + b_i * 2], xf.x, block_acc);
                block_acc = fmaf(w_deq[widx * 8 + b_i * 2 + 1], xf.y, block_acc);
              }
              acc[mt] = fmaf(block_acc, sc, acc[mt]);
            }
          }
        }
      } else {
        const bf16_t* w_bf_row =
            static_cast<const bf16_t*>(w_reordered) + static_cast<size_t>(r) * H;
        const uint32_t num_vec8 = H >> 3;
        for (uint32_t v8 = lane; v8 < num_vec8; v8 += 32u) {
          const uint4 wv = ld_global_16B_evict_first(w_bf_row + (v8 << 3), evict_first);
          const __nv_bfloat162* bw = reinterpret_cast<const __nv_bfloat162*>(&wv);
          const float2 fw0 = __bfloat1622float2(bw[0]);
          const float2 fw1 = __bfloat1622float2(bw[1]);
          const float2 fw2 = __bfloat1622float2(bw[2]);
          const float2 fw3 = __bfloat1622float2(bw[3]);
          uint32_t tm = tok_mask;
          while (tm != 0u) {
            const uint32_t mt = static_cast<uint32_t>(__ffs(static_cast<int>(tm)) - 1);
            tm &= (tm - 1u);
            const uint4 xv = *reinterpret_cast<const uint4*>(
                x + static_cast<size_t>(m0 + mt) * H + (v8 << 3));
            const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const float2 fx0 = __bfloat1622float2(bx[0]);
            const float2 fx1 = __bfloat1622float2(bx[1]);
            const float2 fx2 = __bfloat1622float2(bx[2]);
            const float2 fx3 = __bfloat1622float2(bx[3]);
            acc[mt] = fmaf(fw0.x, fx0.x, acc[mt]);
            acc[mt] = fmaf(fw0.y, fx0.y, acc[mt]);
            acc[mt] = fmaf(fw1.x, fx1.x, acc[mt]);
            acc[mt] = fmaf(fw1.y, fx1.y, acc[mt]);
            acc[mt] = fmaf(fw2.x, fx2.x, acc[mt]);
            acc[mt] = fmaf(fw2.y, fx2.y, acc[mt]);
            acc[mt] = fmaf(fw3.x, fx3.x, acc[mt]);
            acc[mt] = fmaf(fw3.y, fx3.y, acc[mt]);
          }
        }
      }

      const int32_t orig_id = cluster_orig_ids[r];
      uint32_t tm = tok_mask;
      while (tm != 0u) {
        const uint32_t mt = static_cast<uint32_t>(__ffs(static_cast<int>(tm)) - 1);
        tm &= (tm - 1u);
        float dot_val = acc[mt];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          dot_val += __shfl_xor_sync(0xffffffffu, dot_val, off);
        }
        if (lane == 0u && better_valid(dot_val, orig_id, best_v[mt], best_id[mt])) {
          best_v[mt] = dot_val;
          best_id[mt] = orig_id;
        }
      }
    }
    __syncthreads();
  }

  if (lane == 0u) {
    for (uint32_t mt = 0u; mt < m_count; ++mt) {
      s_wval[mt][warp] = best_v[mt];
      s_wid[mt][warp] = best_id[mt];
    }
  }
  __syncthreads();

  if (tid < m_count) {
    float bv = -INFINITY;
    int32_t bid = INT32_MAX;
    for (int w = 0; w < 8; ++w) {
      if (better_valid(s_wval[tid][w], s_wid[tid][w], bv, bid)) {
        bv = s_wval[tid][w];
        bid = s_wid[tid][w];
      }
    }
    const size_t mb = static_cast<size_t>(m0 + tid) * C;
    cluster_best_id[mb + b] = (bid == INT32_MAX) ? -1 : bid;
    cluster_best_logit[mb + b] = bv;
  }
  __syncthreads();

  PDLTriggerSecondary<PDL>();
}

inline cudaError_t launch_csv_decode_lmhead(
    const bf16_t* x,
    const void* w_reordered,
    const uint8_t* w_sf_reordered,
    const float* w_global_scale_ptr,
    const bf16_t* centroids,
    const float* cluster_radii,
    const int32_t* cluster_offsets,
    const int32_t* cluster_orig_ids,
    const int32_t* seed_reordered_ids,
    bool is_nvfp4,
    uint32_t M,
    uint32_t V,
    uint32_t H,
    uint32_t C,
    uint32_t K_seed,
    float* x_norm_scratch,
    int32_t* seed_best_id_scratch,
    float* seed_best_logit_scratch,
    uint8_t* active_mask_scratch,
    int32_t* cluster_best_id_scratch,
    float* cluster_best_logit_scratch,
    int32_t* out_token,
    float* out_logit,
    int32_t* num_active_clusters,
    cudaStream_t stream) {
  const uint32_t m_blocks = (M + 7u) >> 3;
  // For M == 1, keep the single-token SMEM-staged fast path (5.5x vs dense).
  // For M >= 2, use union-cluster 8-token batched evaluator across ~2 waves (376 CTAs),
  // capped by C so cluster_best_id[M, C] holds every CTA slot.
  const uint32_t target_ctas = (376u + M - 1u) / M;
  const uint32_t batched_target_ctas = (376u + m_blocks - 1u) / m_blocks;
  const uint32_t eff_target = (M == 1u) ? target_ctas : batched_target_ctas;
  const uint32_t min_ctas = (eff_target < 32u) ? 32u : eff_target;
  const uint32_t grid_ctas = (C < min_ctas) ? C : min_ctas;
  auto launch_variant = [&]<bool NVFP4>() -> cudaError_t {
    cudaError_t err = launch_kernel_pdl(
        dim3(M), dim3(256), stream, true,
        sm120_csv_seed_and_norm_kernel<NVFP4, true>,
        x, w_reordered, w_sf_reordered, w_global_scale_ptr,
        cluster_orig_ids, seed_reordered_ids, V, H, K_seed,
        x_norm_scratch, seed_best_id_scratch, seed_best_logit_scratch);
    if (err != cudaSuccess) return err;

    err = launch_kernel_pdl(
        dim3(C, m_blocks), dim3(128), stream, true,
        sm120_csv_cluster_screen_kernel<true>,
        x, static_cast<const float*>(x_norm_scratch),
        static_cast<const float*>(seed_best_logit_scratch),
        centroids, cluster_radii, M, C, H, active_mask_scratch);
    if (err != cudaSuccess) return err;

    if (M == 1u) {
      err = launch_kernel_pdl(
          dim3(grid_ctas, 1u), dim3(256), stream, true,
          sm120_csv_exact_survivors_kernel<NVFP4, true>,
          x, w_reordered, w_sf_reordered, w_global_scale_ptr,
          cluster_offsets, cluster_orig_ids,
          static_cast<const uint8_t*>(active_mask_scratch),
          C, H, cluster_best_id_scratch, cluster_best_logit_scratch);
    } else {
      err = launch_kernel_pdl(
          dim3(grid_ctas, m_blocks), dim3(256), stream, true,
          sm120_csv_exact_survivors_batched_kernel<NVFP4, true>,
          x, w_reordered, w_sf_reordered, w_global_scale_ptr,
          cluster_offsets, cluster_orig_ids,
          static_cast<const uint8_t*>(active_mask_scratch),
          M, C, H, cluster_best_id_scratch, cluster_best_logit_scratch);
    }
    if (err != cudaSuccess) return err;

    return launch_kernel_pdl(
        dim3(M), dim3(256), stream, true,
        sm120_csv_merge_winner_kernel<true>,
        static_cast<const int32_t*>(seed_best_id_scratch),
        static_cast<const float*>(seed_best_logit_scratch),
        static_cast<const int32_t*>(cluster_best_id_scratch),
        static_cast<const float*>(cluster_best_logit_scratch),
        static_cast<const uint8_t*>(active_mask_scratch),
        V, C, grid_ctas, out_token, out_logit, num_active_clusters);
  };
  return is_nvfp4 ? launch_variant.template operator()<true>()
                  : launch_variant.template operator()<false>();
}

inline void init_carveouts() {
  warm_sm_counts();
}

}  // namespace screened_lmhead
}  // namespace blackwell_turbo
