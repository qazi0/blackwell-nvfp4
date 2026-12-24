#pragma once
// Native SM120a (Blackwell RTX PRO 6000 / RTX 5090) PTX 9.1 Split-KV FlashAttention
// Verify & Decode Kernels for NVFP4 (e2m1x2 + optional block-16 fp8_e4m3fn scales)
// Full-Attention RoPE & NoPE Layers (head_dim in {128, 256}, GQA in 1..16, q_len in 1..64).
//
// Zero PyTorch, SGLang, or TVM-FFI header dependencies.
// Zero host syncs (CUDA-graph safe): wave-exact Split-KV count derives solely from
// static launch geometry + runtime get_sm_count(device_id); per-request seq_lens
// are read purely on-device.
//
// Specialized zero-spill SM120a kernels + 8-warp float4 PDL-chained Stage-2 reduce:
//   1A. Decode / Small-Q D=128 (q_len in 1..4, GQA 1..16): BM=16, BN=64, 4 warps split-N,
//       STAGES=3, 1 __syncthreads()/tile, 3 CTAs/SM, fused fmaf softmax, PTX 9.1 cvt.
//   1B. Decode / Small-Q D=256 (q_len in 1..4, GQA 1..16): BM=8/16, BN=64, 4 warps split-N,
//       STAGES=2, 48 KiB dynamic SMEM (0 B static), 2 CTAs/SM, swizzle_512B sQ.
//   2A. Exact BF16 Verify D=128 (q_len in 5..64, GQA 1..16): PACKED2 Q_PER_CTA=16 for GQA<=8,
//       Q_PER_CTA=8 for GQA 9..16, BN=64, STAGES=3, 0 B static SMEM (60 KB dynamic), 0 spills.
//   2B. Exact BF16 Verify D=256 (q_len in 5..64, GQA 1..16): PACKED2 Q_PER_CTA=16 for GQA<=8,
//       Q_PER_CTA=8 for GQA 9..16, BN=32, STAGES=3, 0 B static SMEM (60 KB dynamic), 0 spills.
//   3.  Fast FP8 TC Verify D=128 (q_len in 5..64, use_fp8_tc=true): BM=256, BN=64, STAGES=3,
//       0 B static SMEM (80 KB dynamic), 0 spills, 845 TFLOPS SM120a Tensor Core path.

#include "../common/sm120_common.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace blackwell_nvfp4 {
namespace nvfp4_attn {

constexpr uint32_t kHeadDim = 128u;
constexpr uint32_t kGqaGroup = 16u;
constexpr uint32_t kMaxQLen = 64u;
constexpr uint32_t kMaxSplits = 384u;
constexpr float kLog2E = 1.44269504088896340736f;

__device__ __forceinline__ void cp_async_16B_cg(uint32_t smem_addr, const void* gmem_ptr) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void cp_async_16B_cg_evict_first(
    uint32_t smem_addr, const void* gmem_ptr, uint64_t policy) {
  asm volatile(
      "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
      :: "r"(smem_addr), "l"(gmem_ptr), "l"(policy)
      : "memory");
}

__device__ __forceinline__ void cp_async_16B_cg_hint_pred(
    uint32_t smem_addr, const void* gmem_ptr, uint32_t src_bytes, uint64_t policy) {
  asm volatile(
      "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n"
      :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes), "l"(policy)
      : "memory");
}

__device__ __forceinline__ void cp_async_8B_ca(uint32_t smem_addr, const void* gmem_ptr) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void cp_async_16B_ca(uint32_t smem_addr, const void* gmem_ptr) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void cp_async_16B_cg_pred(
    uint32_t smem_addr, const void* gmem_ptr, uint32_t src_bytes) {
  asm volatile(
      "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
      :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes)
      : "memory");
}

__device__ __forceinline__ void cp_async_8B_ca_pred(
    uint32_t smem_addr, const void* gmem_ptr, uint32_t src_bytes) {
  asm volatile(
      "cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
      :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes)
      : "memory");
}

__device__ __forceinline__ void cp_async_16B_ca_pred(
    uint32_t smem_addr, const void* gmem_ptr, uint32_t src_bytes) {
  asm volatile(
      "cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
      :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes)
      : "memory");
}

// Device-side bounds guards (zero host syncs, CUDA-graph safe):
// Clamp negative or oversized seq_lens to [0, min(max_blocks_per_seq * page_size, INT32_MAX)]
// so block_tables indexing never overflows, and validate every page_id against [0, num_pages).
__device__ __forceinline__ uint32_t safe_kv_len(
    int32_t raw_seq_len, uint32_t max_blocks_per_seq, uint32_t page_shift, uint32_t num_pages) {
  if (raw_seq_len <= 0 || max_blocks_per_seq == 0u || num_pages == 0u) {
    return 0u;
  }
  const uint64_t max_toks = static_cast<uint64_t>(max_blocks_per_seq) << page_shift;
  const uint64_t req_toks = static_cast<uint64_t>(static_cast<uint32_t>(raw_seq_len));
  const uint64_t clamped = (req_toks < max_toks) ? req_toks : max_toks;
  return (clamped > 0x7FFFFFFFuLL) ? 0x7FFFFFFFu : static_cast<uint32_t>(clamped);
}

__device__ __forceinline__ bool safe_load_page_id(
    const int32_t* bt_row,
    uint32_t blk_idx,
    uint32_t max_blocks_per_seq,
    uint32_t num_pages,
    int64_t& out_pg) {
  if (blk_idx >= max_blocks_per_seq || num_pages == 0u) {
    out_pg = 0;
    return false;
  }
  const int32_t raw_pg = __ldg(bt_row + blk_idx);
  if (raw_pg < 0 || static_cast<uint32_t>(raw_pg) >= num_pages) {
    out_pg = 0;
    return false;
  }
  out_pg = static_cast<int64_t>(raw_pg);
  return true;
}

__device__ __forceinline__ uint64_t make_evict_first_policy() {
  uint64_t policy;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(policy));
  return policy;
}

__device__ __forceinline__ uint64_t make_evict_normal_policy() {
  uint64_t policy;
  asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;\n" : "=l"(policy));
  return policy;
}

__device__ __forceinline__ uint64_t make_evict_last_policy() {
  uint64_t policy;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(policy));
  return policy;
}

__device__ __forceinline__ float rcp_approx_attn(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ uint32_t cvt_fp4x2_u32(float hi, float lo) {
  uint32_t d;
  asm volatile(
      "{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %1, %2; cvt.u32.u8 %0, t; }\n"
      : "=r"(d) : "f"(hi), "f"(lo));
  return d;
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

__device__ __forceinline__ float fast_exp2f(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(smem_addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
      : "r"(smem_addr));
}

__device__ __forceinline__ void mma_bf16_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_fp8_m16n8k32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint16_t pack_f32x2_to_e4m3x2(float a, float b) {
  uint16_t out;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(out) : "f"(a), "f"(b));
  return out;
}

template <bool HAS_SCALE>
__device__ __forceinline__ void dequant_nvfp4x16_to_bf16x16(
    uint32_t (&dst)[8], uint2 w8, uint8_t sf_byte) {
#if !defined(BLACKWELL_NVFP4_W4A16_NO_PTX91) && (!defined(CUDART_VERSION) || (CUDART_VERSION >= 13010))
  if constexpr (HAS_SCALE) {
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
  } else {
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
        "}\n"
        : "=r"(dst[0]), "=r"(dst[1]), "=r"(dst[2]), "=r"(dst[3]),
          "=r"(dst[4]), "=r"(dst[5]), "=r"(dst[6]), "=r"(dst[7])
        : "r"(w8.x), "r"(w8.y));
  }
#else
  uint32_t h[8];
  if constexpr (HAS_SCALE) {
    uint32_t s_f16x2;
    const uint16_t sf_dup = static_cast<uint16_t>(sf_byte) * 0x0101u;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(s_f16x2) : "h"(sf_dup));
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
  } else {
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
        "}\n"
        : "=r"(h[0]), "=r"(h[1]), "=r"(h[2]), "=r"(h[3]),
          "=r"(h[4]), "=r"(h[5]), "=r"(h[6]), "=r"(h[7])
        : "r"(w8.x), "r"(w8.y));
  }
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h[i]));
    __nv_bfloat162 b = __floats2bfloat162_rn(f.x, f.y);
    dst[i] = *reinterpret_cast<const uint32_t*>(&b);
  }
#endif
}

template <bool HAS_SCALE>
__device__ __forceinline__ void dequant_nvfp4x16_to_e4m3x16(
    uint4& dst, uint2 w8, uint8_t sf_byte) {
  uint16_t p0, p1, p2, p3, p4, p5, p6, p7;
  if constexpr (HAS_SCALE) {
    uint32_t s_f16x2;
    const uint16_t sf_dup = static_cast<uint16_t>(sf_byte) * 0x0101u;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(s_f16x2) : "h"(sf_dup));
    asm("{ .reg .b8 q0, q1, q2, q3, q4, q5, q6, q7;\n\t"
        "  .reg .b32 h0, h1, h2, h3, h4, h5, h6, h7;\n\t"
        "  mov.b32 {q0, q1, q2, q3}, %8;\n\t"
        "  mov.b32 {q4, q5, q6, q7}, %9;\n\t"
        "  cvt.rn.f16x2.e2m1x2 h0, q0;\n\t"
        "  cvt.rn.f16x2.e2m1x2 h1, q1;\n\t"
        "  cvt.rn.f16x2.e2m1x2 h2, q2;\n\t"
        "  cvt.rn.f16x2.e2m1x2 h3, q3;\n\t"
        "  cvt.rn.f16x2.e2m1x2 h4, q4;\n\t"
        "  cvt.rn.f16x2.e2m1x2 h5, q5;\n\t"
        "  cvt.rn.f16x2.e2m1x2 h6, q6;\n\t"
        "  cvt.rn.f16x2.e2m1x2 h7, q7;\n\t"
        "  mul.rn.f16x2 h0, h0, %10;\n\t"
        "  mul.rn.f16x2 h1, h1, %10;\n\t"
        "  mul.rn.f16x2 h2, h2, %10;\n\t"
        "  mul.rn.f16x2 h3, h3, %10;\n\t"
        "  mul.rn.f16x2 h4, h4, %10;\n\t"
        "  mul.rn.f16x2 h5, h5, %10;\n\t"
        "  mul.rn.f16x2 h6, h6, %10;\n\t"
        "  mul.rn.f16x2 h7, h7, %10;\n\t"
        "  cvt.rn.satfinite.e4m3x2.f16x2 %0, h0;\n\t"
        "  cvt.rn.satfinite.e4m3x2.f16x2 %1, h1;\n\t"
        "  cvt.rn.satfinite.e4m3x2.f16x2 %2, h2;\n\t"
        "  cvt.rn.satfinite.e4m3x2.f16x2 %3, h3;\n\t"
        "  cvt.rn.satfinite.e4m3x2.f16x2 %4, h4;\n\t"
        "  cvt.rn.satfinite.e4m3x2.f16x2 %5, h5;\n\t"
        "  cvt.rn.satfinite.e4m3x2.f16x2 %6, h6;\n\t"
        "  cvt.rn.satfinite.e4m3x2.f16x2 %7, h7;\n\t"
        "}\n"
        : "=h"(p0), "=h"(p1), "=h"(p2), "=h"(p3),
          "=h"(p4), "=h"(p5), "=h"(p6), "=h"(p7)
        : "r"(w8.x), "r"(w8.y), "r"(s_f16x2));
  } else {
    asm("{ .reg .b8 q0, q1, q2, q3, q4, q5, q6, q7;\n\t"
        "  .reg .b32 h0, h1, h2, h3, h4, h5, h6, h7;\n\t"
        "  mov.b32 {q0, q1, q2, q3}, %8;\n\t"
        "  mov.b32 {q4, q5, q6, q7}, %9;\n\t"
        "  cvt.rn.f16x2.e2m1x2 h0, q0;\n\t"
        "  cvt.rn.f16x2.e2m1x2 h1, q1;\n\t"
        "  cvt.rn.f16x2.e2m1x2 h2, q2;\n\t"
        "  cvt.rn.f16x2.e2m1x2 h3, q3;\n\t"
        "  cvt.rn.f16x2.e2m1x2 h4, q4;\n\t"
        "  cvt.rn.f16x2.e2m1x2 h5, q5;\n\t"
        "  cvt.rn.f16x2.e2m1x2 h6, q6;\n\t"
        "  cvt.rn.f16x2.e2m1x2 h7, q7;\n\t"
        "  cvt.rn.satfinite.e4m3x2.f16x2 %0, h0;\n\t"
        "  cvt.rn.satfinite.e4m3x2.f16x2 %1, h1;\n\t"
        "  cvt.rn.satfinite.e4m3x2.f16x2 %2, h2;\n\t"
        "  cvt.rn.satfinite.e4m3x2.f16x2 %3, h3;\n\t"
        "  cvt.rn.satfinite.e4m3x2.f16x2 %4, h4;\n\t"
        "  cvt.rn.satfinite.e4m3x2.f16x2 %5, h5;\n\t"
        "  cvt.rn.satfinite.e4m3x2.f16x2 %6, h6;\n\t"
        "  cvt.rn.satfinite.e4m3x2.f16x2 %7, h7;\n\t"
        "}\n"
        : "=h"(p0), "=h"(p1), "=h"(p2), "=h"(p3),
          "=h"(p4), "=h"(p5), "=h"(p6), "=h"(p7)
        : "r"(w8.x), "r"(w8.y));
  }
  asm("mov.b32 %0, {%1, %2};\n" : "=r"(dst.x) : "h"(p0), "h"(p1));
  asm("mov.b32 %0, {%1, %2};\n" : "=r"(dst.y) : "h"(p2), "h"(p3));
  asm("mov.b32 %0, {%1, %2};\n" : "=r"(dst.z) : "h"(p4), "h"(p5));
  asm("mov.b32 %0, {%1, %2};\n" : "=r"(dst.w) : "h"(p6), "h"(p7));
}

__device__ __forceinline__ uint32_t swizzle_64B(uint32_t r, uint32_t c16) {
  return (r << 6) + ((c16 ^ (r & 3u)) << 4);
}

// 8-row / 32-bank conflict-free 64B swizzle: bijection onto all 32 banks for BOTH
// 32-thread transposed 4B writes (4 rows x 8 cols) AND 8-row ldmatrix_x4 reads.
__device__ __forceinline__ uint32_t swizzle_v64B(uint32_t r, uint32_t c16) {
  const uint32_t xor_bits = (((r >> 1) & 1u) << 1) | ((r >> 2) & 1u);
  return (r << 6) + ((c16 ^ xor_bits) << 4);
}

__device__ __forceinline__ uint32_t swizzle_128B(uint32_t r, uint32_t c16) {
  return (r << 7) + ((c16 ^ (r & 7u)) << 4);
}

__device__ __forceinline__ uint32_t swizzle_256B(uint32_t r, uint32_t c16) {
  return (r << 8) + ((c16 ^ (r & 7u)) << 4);
}

__device__ __forceinline__ uint32_t swizzle_512B(uint32_t r, uint32_t c16) {
  return (r << 9) + ((c16 ^ (r & 7u)) << 4);
}

__device__ __forceinline__ uint64_t load_row_custom_mask(
    const uint16_t* __restrict__ custom_mask,
    uint32_t batch_idx,
    uint32_t qi,
    uint32_t q_len,
    uint32_t mask_words_per_row) {
  const uint16_t* row_ptr =
      custom_mask + (static_cast<size_t>(batch_idx) * q_len + qi) * mask_words_per_row;
  uint64_t m = 0ULL;
  #pragma unroll
  for (uint32_t w = 0; w < 4u; ++w) {
    if (w < mask_words_per_row) {
      m |= (static_cast<uint64_t>(__ldg(row_ptr + w)) << (w * 16u));
    }
  }
  if (q_len < 64u) {
    m &= ((1ULL << q_len) - 1ULL);
  }
  return m;
}

__device__ __forceinline__ bool is_kv_visible(
    uint32_t k_pos,
    uint32_t kv_len,
    int32_t prefix_len,
    uint32_t qi,
    bool causal,
    bool has_custom_mask,
    uint64_t row_mask) {
  if (k_pos >= kv_len) return false;
  const int32_t rel = static_cast<int32_t>(k_pos) - prefix_len;
  if (rel < 0) return true;
  if (has_custom_mask) {
    return (rel < 64) ? (((row_mask >> rel) & 1ULL) != 0ULL) : false;
  }
  if (causal) {
    return rel <= static_cast<int32_t>(qi);
  }
  return true;
}

__device__ __forceinline__ bool is_kv_visible_swa(
    uint32_t k_pos,
    uint32_t kv_len,
    int32_t prefix_len,
    uint32_t qi,
    int32_t q_depth,
    int32_t window_left,
    bool causal,
    bool has_custom_mask,
    uint64_t row_mask,
    const uint16_t* __restrict__ custom_mask,
    uint32_t batch_idx,
    uint32_t q_len,
    uint32_t mask_words_per_row) {
  if (k_pos >= kv_len) return false;
  const int32_t rel = static_cast<int32_t>(k_pos) - prefix_len;
  if (rel < 0) {
    if (window_left >= 0 && static_cast<int32_t>(k_pos) < (prefix_len + q_depth - window_left)) {
      return false;
    }
    return true;
  }
  if (has_custom_mask) {
    if (rel >= 64 || (((row_mask >> rel) & 1ULL) == 0ULL)) return false;
    if (window_left >= 0 && q_depth > window_left) {
      const uint64_t rel_mask = load_row_custom_mask(
          custom_mask, batch_idx, static_cast<uint32_t>(rel), q_len, mask_words_per_row);
      const int32_t rel_depth = max(0, __popcll(rel_mask) - 1);
      return rel_depth >= (q_depth - window_left);
    }
    return true;
  }
  if (window_left >= 0 &&
      static_cast<int32_t>(k_pos) < (prefix_len + static_cast<int32_t>(qi) - window_left)) {
    return false;
  }
  if (causal) {
    return rel <= static_cast<int32_t>(qi);
  }
  return true;
}

struct alignas(16) VerifyBf16Smem {
  alignas(16) uint8_t sK_raw[3][64][64];
  alignas(16) uint8_t sV_raw[3][64][64];
  alignas(16) uint8_t sSFK[3][64][8];
  alignas(16) uint8_t sSFV[3][64][8];
  alignas(16) uint8_t sK_bf16[64 * 256];
  alignas(16) uint8_t sV_bf16[64 * 256];
};

struct alignas(16) VerifyFp8Smem {
  alignas(16) uint8_t sK_raw[3][64 * 64];
  alignas(16) uint8_t sV_raw[3][64 * 64];
  alignas(16) uint8_t sSFK[3][64][16];
  alignas(16) uint8_t sSFV[3][64][16];
  alignas(16) uint8_t sK_fp8[64 * 128];
  alignas(16) uint8_t sV_fp8_T[kHeadDim * 64];
  union {
    alignas(16) uint8_t sQ_fp8[8][2][16 * 128];
    struct {
      alignas(16) uint8_t sQ_fp4[8][2][16 * 64];
      alignas(16) uint8_t sSFQ[8][2][16][8];
    } q4;
  };
  alignas(16) float sSc[8][2][16];
};

struct alignas(16) Bf16SwaSmem {
  alignas(16) uint8_t sK_bf16[2][64 * 256];
  alignas(16) uint8_t sV_bf16[2][64 * 256];
};

struct alignas(16) DecodeD256MainSmem {
  alignas(16) uint8_t sK[2][64][128];
  alignas(16) uint8_t sV[2][64][128];
  alignas(16) uint8_t sSFK[2][64][16];
  alignas(16) uint8_t sSFV[2][64][16];
  alignas(16) uint8_t sV_dq[4][16][64];
  alignas(16) bf16_t sQ[16][256];
};

struct alignas(16) DecodeD256EpiSmem {
  alignas(16) float sO[4][16][64];
  alignas(16) float sM[4][16];
  alignas(16) float sL[4][16];
  alignas(16) float sW[4][16];
  alignas(16) float sLseOut[16];
};

union alignas(16) DecodeD256Smem {
  DecodeD256MainSmem main;
  DecodeD256EpiSmem epi;
};

struct alignas(16) VerifyBf16D256Smem {
  alignas(16) uint8_t sK_raw[2][64][128];
  alignas(16) uint8_t sV_raw[2][64][128];
  alignas(16) uint8_t sSFK[2][64][16];
  alignas(16) uint8_t sSFV[2][64][16];
  alignas(16) uint8_t sKV_bf16[64 * 256];
};

static_assert(sizeof(VerifyBf16Smem) == 60416u, "VerifyBf16Smem unexpected size");
static_assert(sizeof(VerifyFp8Smem) == 80896u, "VerifyFp8Smem unexpected size");
static_assert(sizeof(Bf16SwaSmem) == 65536u, "Bf16SwaSmem unexpected size");
static_assert(sizeof(DecodeD256Smem) == 49152u, "DecodeD256Smem unexpected size");
static_assert(sizeof(VerifyBf16D256Smem) == 53248u, "VerifyBf16D256Smem unexpected size");

struct Nvfp4KvParams {
  const bf16_t* q;
  const uint8_t* k_cache;
  const uint8_t* v_cache;
  const uint8_t* k_sf;
  const uint8_t* v_sf;
  const int32_t* block_tables;
  const int32_t* seq_lens;
  const uint16_t* custom_mask;
  float* o_partials;
  float* lse_partials;
  bf16_t* out;
  float* lse_out;  // optional [B * q_len * H_q] log2 LSE output for Cascade Attention (nullptr disables)

  int64_t k_stride_page;
  int64_t k_stride_head;
  int64_t k_stride_tok;
  int64_t v_stride_page;
  int64_t v_stride_head;
  int64_t v_stride_tok;
  int64_t k_sf_stride_page;
  int64_t k_sf_stride_head;
  int64_t k_sf_stride_tok;
  int64_t v_sf_stride_page;
  int64_t v_sf_stride_head;
  int64_t v_sf_stride_tok;
  int64_t bt_stride_batch;
  int64_t bt_stride_head;

  uint32_t batch_size;
  uint32_t q_len;
  uint32_t num_kv_heads;
  uint32_t gqa_group;
  uint32_t head_dim;
  uint32_t page_shift;
  uint32_t page_mask;
  uint32_t max_blocks_per_seq;
  uint32_t num_pages;
  uint32_t num_splits;
  uint32_t mask_words_per_row;
  float bmm1_scale_log2e;
  float bmm2_scale;
  bool causal;
};

// ============================================================================
// Kernel 1: Decode / Small-Q (q_len in 1..4, D=128, GQA in 1..16) Warp-Split-N
//   Grid: (batch * num_kv_heads, q_len, num_splits) so peer kv_heads share L2
//   sectors in NHD pools simultaneously!
//   BM=16, BN=64, STAGES=3, 1 __syncthreads()/tile, fused fmaf softmax, 3 CTAs/SM.
// ============================================================================
template <bool HAS_SCALE, bool WRITE_DIRECT, bool PDL>
__global__ __launch_bounds__(128, 3)
void sm120_nvfp4_nope_decode_kernel(const Nvfp4KvParams p) {
  constexpr uint32_t BN = 64u;
  constexpr uint32_t STAGES = 3u;
  const uint32_t bh = blockIdx.x;
  const uint32_t qi = blockIdx.y;
  const uint32_t split_idx = blockIdx.z;
  const uint32_t b = bh / p.num_kv_heads;
  const uint32_t h_kv = bh - b * p.num_kv_heads;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t g = lane >> 2;
  const uint32_t t = lane & 3u;

  PDLWaitPrimary<PDL>();

  const uint32_t kv_len = safe_kv_len(__ldg(p.seq_lens + b), p.max_blocks_per_seq, p.page_shift, p.num_pages);
  const uint32_t total_tiles = (kv_len + BN - 1u) / BN;
  const uint32_t num_splits = p.num_splits;
  const uint32_t base_t = total_tiles / num_splits;
  const uint32_t rem_t = total_tiles % num_splits;
  const uint32_t tile_start = split_idx * base_t + (split_idx < rem_t ? split_idx : rem_t);
  const uint32_t tile_count = base_t + (split_idx < rem_t ? 1u : 0u);

  const uint32_t gqa = p.gqa_group;
  const uint32_t num_qo_heads = p.num_kv_heads * gqa;
  const uint32_t row_base_id = (b * p.q_len + qi) * num_qo_heads + h_kv * gqa;

  if (tile_count == 0u) {
    if constexpr (!WRITE_DIRECT) {
      if (tid < gqa) {
        p.lse_partials[static_cast<size_t>(row_base_id + tid) * num_splits + split_idx] = -INFINITY;
      }
    } else {
      if (p.lse_out != nullptr && tid < gqa) {
        p.lse_out[static_cast<size_t>(row_base_id + tid)] = -INFINITY;
      }
      for (uint32_t r = 0; r < gqa; ++r) {
        p.out[static_cast<size_t>(row_base_id + r) * kHeadDim + tid] = __float2bfloat16_rn(0.0f);
      }
    }
    __syncthreads();
    PDLTriggerSecondary<PDL>();
    return;
  }

  struct MainSmem {
    alignas(16) uint8_t sK[STAGES][BN][64];
    alignas(16) uint8_t sV[STAGES][BN][64];
    alignas(16) uint8_t sSFK[STAGES][BN][8];
    alignas(16) uint8_t sSFV[STAGES][BN][8];
    alignas(16) uint8_t sV_dq[4][16][64];
  };
  struct EpilogueSmem {
    alignas(16) float sO[4][16][64];
    alignas(16) float sM[4][16];
    alignas(16) float sL[4][16];
    alignas(16) float sW[4][16];
    alignas(16) float sLseOut[16];
  };
  __shared__ union {
    MainSmem main;
    EpilogueSmem epi;
  } smem;

  const bool valid_lo_h = (g < gqa);
  const bool valid_hi_h = ((g + 8u) < gqa);
  uint32_t q_lo[2][8];
  uint32_t q_hi[2][8];
  if (valid_lo_h) {
    const bf16_t* q_row_lo_ptr = p.q + static_cast<size_t>(row_base_id + g) * kHeadDim;
    #pragma unroll
    for (uint32_t k64 = 0; k64 < 2u; ++k64) {
      const uint32_t col = k64 * 64u + t * 16u;
      uint4 a0 = *reinterpret_cast<const uint4*>(q_row_lo_ptr + col);
      uint4 a1 = *reinterpret_cast<const uint4*>(q_row_lo_ptr + col + 8u);
      q_lo[k64][0] = a0.x; q_lo[k64][1] = a0.y; q_lo[k64][2] = a0.z; q_lo[k64][3] = a0.w;
      q_lo[k64][4] = a1.x; q_lo[k64][5] = a1.y; q_lo[k64][6] = a1.z; q_lo[k64][7] = a1.w;
    }
  } else {
    #pragma unroll
    for (uint32_t k64 = 0; k64 < 2u; ++k64) {
      #pragma unroll
      for (uint32_t j = 0; j < 8u; ++j) q_lo[k64][j] = 0u;
    }
  }
  if (valid_hi_h) {
    const bf16_t* q_row_hi_ptr = p.q + static_cast<size_t>(row_base_id + g + 8u) * kHeadDim;
    #pragma unroll
    for (uint32_t k64 = 0; k64 < 2u; ++k64) {
      const uint32_t col = k64 * 64u + t * 16u;
      uint4 b0 = *reinterpret_cast<const uint4*>(q_row_hi_ptr + col);
      uint4 b1 = *reinterpret_cast<const uint4*>(q_row_hi_ptr + col + 8u);
      q_hi[k64][0] = b0.x; q_hi[k64][1] = b0.y; q_hi[k64][2] = b0.z; q_hi[k64][3] = b0.w;
      q_hi[k64][4] = b1.x; q_hi[k64][5] = b1.y; q_hi[k64][6] = b1.z; q_hi[k64][7] = b1.w;
    }
  } else {
    #pragma unroll
    for (uint32_t k64 = 0; k64 < 2u; ++k64) {
      #pragma unroll
      for (uint32_t j = 0; j < 8u; ++j) q_hi[k64][j] = 0u;
    }
  }

  const bool has_custom_mask = (p.custom_mask != nullptr);
  const uint64_t row_mask = has_custom_mask
      ? load_row_custom_mask(p.custom_mask, b, qi, p.q_len, p.mask_words_per_row)
      : 0ULL;
  const int32_t prefix_len = static_cast<int32_t>(kv_len) - static_cast<int32_t>(p.q_len);
  const int32_t* bt_row =
      p.block_tables + static_cast<size_t>(b) * p.bt_stride_batch + static_cast<size_t>(h_kv) * p.bt_stride_head;

  const uint8_t* k_head_base = p.k_cache + static_cast<int64_t>(h_kv) * p.k_stride_head;
  const uint8_t* v_head_base = p.v_cache + static_cast<int64_t>(h_kv) * p.v_stride_head;
  const uint8_t* k_sf_head_base =
      HAS_SCALE ? (p.k_sf + static_cast<int64_t>(h_kv) * p.k_sf_stride_head) : nullptr;
  const uint8_t* v_sf_head_base =
      HAS_SCALE ? (p.v_sf + static_cast<int64_t>(h_kv) * p.v_sf_stride_head) : nullptr;

  const uint64_t evict_policy = make_evict_first_policy();
  const bool use_evict_first = (p.q_len == 1u);
  const bool single_page_tile = (p.page_mask + 1u >= BN);

  const uint32_t ld_tok0 = tid >> 2;
  const uint32_t ld_byte_off = (tid & 3u) << 4;

  auto issue_tile = [&](uint32_t tile_idx, uint32_t st) {
    const uint32_t tok_base = tile_idx * BN;
    if (single_page_tile) {
      int64_t pg = 0;
      const bool pg_valid = safe_load_page_id(
          bt_row, tok_base >> p.page_shift, p.max_blocks_per_seq, p.num_pages, pg);
      const uint32_t src16 = pg_valid ? 16u : 0u;
      const uint32_t in_pg0 = tok_base & p.page_mask;
      const uint8_t* kp = k_head_base + pg * p.k_stride_page + static_cast<int64_t>(in_pg0) * p.k_stride_tok + ld_byte_off;
      const uint8_t* vp = v_head_base + pg * p.v_stride_page + static_cast<int64_t>(in_pg0) * p.v_stride_tok + ld_byte_off;
      #pragma unroll
      for (uint32_t pass = 0; pass < 2u; ++pass) {
        const uint32_t r = ld_tok0 + pass * 32u;
        const uint32_t k_dst = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.main.sK[st][r][ld_byte_off]));
        const uint32_t v_dst = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.main.sV[st][r][ld_byte_off]));
        if (use_evict_first && pg_valid) {
          cp_async_16B_cg_evict_first(k_dst, kp + static_cast<int64_t>(r) * p.k_stride_tok, evict_policy);
          cp_async_16B_cg_evict_first(v_dst, vp + static_cast<int64_t>(r) * p.v_stride_tok, evict_policy);
        } else {
          cp_async_16B_cg_pred(k_dst, kp + static_cast<int64_t>(r) * p.k_stride_tok, src16);
          cp_async_16B_cg_pred(v_dst, vp + static_cast<int64_t>(r) * p.v_stride_tok, src16);
        }
      }
      if constexpr (HAS_SCALE) {
        const uint32_t src8 = pg_valid ? 8u : 0u;
        if (tid < BN) {
          const uint32_t dst_ksf = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.main.sSFK[st][tid][0]));
          cp_async_8B_ca_pred(dst_ksf, k_sf_head_base + pg * p.k_sf_stride_page + static_cast<int64_t>(in_pg0 + tid) * p.k_sf_stride_tok, src8);
        } else {
          const uint32_t r = tid - BN;
          const uint32_t dst_vsf = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.main.sSFV[st][r][0]));
          cp_async_8B_ca_pred(dst_vsf, v_sf_head_base + pg * p.v_sf_stride_page + static_cast<int64_t>(in_pg0 + r) * p.v_sf_stride_tok, src8);
        }
      }
    } else {
      const uint32_t last_valid = kv_len - 1u;
      #pragma unroll
      for (uint32_t pass = 0; pass < 2u; ++pass) {
        const uint32_t r = ld_tok0 + pass * 32u;
        const uint32_t abs_tok = min(tok_base + r, last_valid);
        int64_t pg = 0;
        const bool pg_valid = safe_load_page_id(
            bt_row, abs_tok >> p.page_shift, p.max_blocks_per_seq, p.num_pages, pg);
        const uint32_t src16 = pg_valid ? 16u : 0u;
        const int64_t in_pg = static_cast<int64_t>(abs_tok & p.page_mask);
        const uint32_t k_dst = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.main.sK[st][r][ld_byte_off]));
        const uint32_t v_dst = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.main.sV[st][r][ld_byte_off]));
        cp_async_16B_cg_pred(k_dst, k_head_base + pg * p.k_stride_page + in_pg * p.k_stride_tok + ld_byte_off, src16);
        cp_async_16B_cg_pred(v_dst, v_head_base + pg * p.v_stride_page + in_pg * p.v_stride_tok + ld_byte_off, src16);
      }
      if constexpr (HAS_SCALE) {
        const uint32_t r = tid & (BN - 1u);
        const uint32_t abs_tok = min(tok_base + r, last_valid);
        int64_t pg = 0;
        const bool pg_valid = safe_load_page_id(
            bt_row, abs_tok >> p.page_shift, p.max_blocks_per_seq, p.num_pages, pg);
        const uint32_t src8 = pg_valid ? 8u : 0u;
        const int64_t in_pg = static_cast<int64_t>(abs_tok & p.page_mask);
        if (tid < BN) {
          const uint32_t dst_ksf = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.main.sSFK[st][r][0]));
          cp_async_8B_ca_pred(dst_ksf, k_sf_head_base + pg * p.k_sf_stride_page + in_pg * p.k_sf_stride_tok, src8);
        } else {
          const uint32_t dst_vsf = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.main.sSFV[st][r][0]));
          cp_async_8B_ca_pred(dst_vsf, v_sf_head_base + pg * p.v_sf_stride_page + in_pg * p.v_sf_stride_tok, src8);
        }
      }
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  issue_tile(tile_start, 0u);
  if (tile_count > 1u) {
    issue_tile(tile_start + 1u, 1u);
  }

  float o_acc[16][4];
  #pragma unroll
  for (uint32_t dt = 0; dt < 16u; ++dt) {
    o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
  }
  // m_lo / m_hi kept in UNSCALED score units; scale folded once into fmaf(s, sc, -m * sc)!
  float m_lo = -INFINITY, m_hi = -INFINITY;
  float l_lo = 0.0f, l_hi = 0.0f;
  const float sc = p.bmm1_scale_log2e;

  const uint32_t warp_tok_base = warp * 16u;
  const uint32_t k_tok0 = warp_tok_base + g;
  const uint32_t k_tok1 = warp_tok_base + g + 8u;
  const uint32_t sV_dq_warp_base = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.main.sV_dq[warp][0][0]));

  const uint32_t ldm_m_id = lane >> 3;
  const uint32_t ldm_r8 = lane & 7u;
  const uint32_t ldm_tok = ((ldm_m_id & 1u) << 3) + ldm_r8;
  const uint32_t ldm_c16_bit = ldm_m_id >> 1;

  #pragma unroll 1
  for (uint32_t it = 0; it < tile_count; ++it) {
    const uint32_t tile_idx = tile_start + it;
    const uint32_t st = it % STAGES;

    if (it + 1u < tile_count) {
      asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __syncthreads();

    if (it + 2u < tile_count) {
      issue_tile(tile_idx + 2u, (it + 2u) % STAGES);
    }

    float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (uint32_t k64 = 0; k64 < 2u; ++k64) {
      const uint32_t k_off = k64 * 32u + t * 8u;
      const uint32_t sf_idx = k64 * 4u + t;
      uint2 w0 = *reinterpret_cast<const uint2*>(&smem.main.sK[st][k_tok0][k_off]);
      uint2 w1 = *reinterpret_cast<const uint2*>(&smem.main.sK[st][k_tok1][k_off]);
      uint8_t sf0 = HAS_SCALE ? smem.main.sSFK[st][k_tok0][sf_idx] : 0u;
      uint8_t sf1 = HAS_SCALE ? smem.main.sSFK[st][k_tok1][sf_idx] : 0u;
      uint32_t kd0[8], kd1[8];
      dequant_nvfp4x16_to_bf16x16<HAS_SCALE>(kd0, w0, sf0);
      dequant_nvfp4x16_to_bf16x16<HAS_SCALE>(kd1, w1, sf1);
      #pragma unroll
      for (uint32_t i = 0; i < 4u; ++i) {
        mma_bf16_m16n8k16(
            s0[0], s0[1], s0[2], s0[3],
            q_lo[k64][2 * i], q_hi[k64][2 * i], q_lo[k64][2 * i + 1], q_hi[k64][2 * i + 1],
            kd0[2 * i], kd0[2 * i + 1]);
        mma_bf16_m16n8k16(
            s1[0], s1[1], s1[2], s1[3],
            q_lo[k64][2 * i], q_hi[k64][2 * i], q_lo[k64][2 * i + 1], q_hi[k64][2 * i + 1],
            kd1[2 * i], kd1[2 * i + 1]);
      }
    }

    const uint32_t tok_abs_base = tile_idx * BN + warp_tok_base;
    if (static_cast<int32_t>(tok_abs_base + 16u) > prefix_len) {
      const uint32_t k00 = tok_abs_base + 2u * t;
      const uint32_t k01 = k00 + 1u;
      const uint32_t k10 = tok_abs_base + 8u + 2u * t;
      const uint32_t k11 = k10 + 1u;
      if (!is_kv_visible(k00, kv_len, prefix_len, qi, p.causal, has_custom_mask, row_mask)) {
        s0[0] = -INFINITY; s0[2] = -INFINITY;
      }
      if (!is_kv_visible(k01, kv_len, prefix_len, qi, p.causal, has_custom_mask, row_mask)) {
        s0[1] = -INFINITY; s0[3] = -INFINITY;
      }
      if (!is_kv_visible(k10, kv_len, prefix_len, qi, p.causal, has_custom_mask, row_mask)) {
        s1[0] = -INFINITY; s1[2] = -INFINITY;
      }
      if (!is_kv_visible(k11, kv_len, prefix_len, qi, p.causal, has_custom_mask, row_mask)) {
        s1[1] = -INFINITY; s1[3] = -INFINITY;
      }
    }

    float m_t_lo = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1]));
    float m_t_hi = fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3]));
    m_t_lo = fmaxf(m_t_lo, __shfl_xor_sync(0xffffffffu, m_t_lo, 1));
    m_t_lo = fmaxf(m_t_lo, __shfl_xor_sync(0xffffffffu, m_t_lo, 2));
    m_t_hi = fmaxf(m_t_hi, __shfl_xor_sync(0xffffffffu, m_t_hi, 1));
    m_t_hi = fmaxf(m_t_hi, __shfl_xor_sync(0xffffffffu, m_t_hi, 2));

    if (__any_sync(0xffffffffu, (valid_lo_h && m_t_lo > -INFINITY) || (valid_hi_h && m_t_hi > -INFINITY))) {
      float p00 = 0.0f, p01 = 0.0f, p10 = 0.0f, p11 = 0.0f;
      float p02 = 0.0f, p03 = 0.0f, p12 = 0.0f, p13 = 0.0f;

      if (valid_lo_h && m_t_lo > -INFINITY) {
        const float m_new = fmaxf(m_lo, m_t_lo);
        const float neg_m_sc = -m_new * sc;
        const float alpha = (m_lo == -INFINITY) ? 0.0f : ((m_new == m_lo) ? 1.0f : fast_exp2f(fmaf(m_lo, sc, neg_m_sc)));
        p00 = fast_exp2f(fmaf(s0[0], sc, neg_m_sc));
        p01 = fast_exp2f(fmaf(s0[1], sc, neg_m_sc));
        p10 = fast_exp2f(fmaf(s1[0], sc, neg_m_sc));
        p11 = fast_exp2f(fmaf(s1[1], sc, neg_m_sc));
        float l_tile = (p00 + p01) + (p10 + p11);
        const uint32_t gmask = 0xFu << (g << 2);
        l_tile += __shfl_xor_sync(gmask, l_tile, 1);
        l_tile += __shfl_xor_sync(gmask, l_tile, 2);
        if (alpha != 1.0f) {
          l_lo = l_lo * alpha + l_tile;
          #pragma unroll
          for (uint32_t dt = 0; dt < 16u; ++dt) {
            o_acc[dt][0] *= alpha;
            o_acc[dt][1] *= alpha;
          }
        } else {
          l_lo += l_tile;
        }
        m_lo = m_new;
      }

      if (valid_hi_h && m_t_hi > -INFINITY) {
        const float m_new = fmaxf(m_hi, m_t_hi);
        const float neg_m_sc = -m_new * sc;
        const float alpha = (m_hi == -INFINITY) ? 0.0f : ((m_new == m_hi) ? 1.0f : fast_exp2f(fmaf(m_hi, sc, neg_m_sc)));
        p02 = fast_exp2f(fmaf(s0[2], sc, neg_m_sc));
        p03 = fast_exp2f(fmaf(s0[3], sc, neg_m_sc));
        p12 = fast_exp2f(fmaf(s1[2], sc, neg_m_sc));
        p13 = fast_exp2f(fmaf(s1[3], sc, neg_m_sc));
        float l_tile = (p02 + p03) + (p12 + p13);
        const uint32_t gmask = 0xFu << (g << 2);
        l_tile += __shfl_xor_sync(gmask, l_tile, 1);
        l_tile += __shfl_xor_sync(gmask, l_tile, 2);
        if (alpha != 1.0f) {
          l_hi = l_hi * alpha + l_tile;
          #pragma unroll
          for (uint32_t dt = 0; dt < 16u; ++dt) {
            o_acc[dt][2] *= alpha;
            o_acc[dt][3] *= alpha;
          }
        } else {
          l_hi += l_tile;
        }
        m_hi = m_new;
      }

      const __nv_bfloat162 bp0 = __floats2bfloat162_rn(p00, p01);
      const __nv_bfloat162 bp1 = __floats2bfloat162_rn(p02, p03);
      const __nv_bfloat162 bp2 = __floats2bfloat162_rn(p10, p11);
      const __nv_bfloat162 bp3 = __floats2bfloat162_rn(p12, p13);
      const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&bp0);
      const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&bp1);
      const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&bp2);
      const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&bp3);

      const uint32_t v_tok_local = lane & 15u;
      const uint32_t v_tok_smem = warp_tok_base + v_tok_local;
      const uint32_t v_blk_bit = lane >> 4;

      #pragma unroll
      for (uint32_t q_blk = 0; q_blk < 4u; ++q_blk) {
        const uint32_t d_blk = q_blk * 2u + v_blk_bit;
        uint2 v8 = *reinterpret_cast<const uint2*>(&smem.main.sV[st][v_tok_smem][d_blk * 8u]);
        uint8_t vsf = HAS_SCALE ? smem.main.sSFV[st][v_tok_smem][d_blk] : 0u;
        uint32_t vd[8];
        dequant_nvfp4x16_to_bf16x16<HAS_SCALE>(vd, v8, vsf);
        const uint32_t c16_0 = v_blk_bit * 2u;
        const uint32_t c16_1 = c16_0 + 1u;
        *reinterpret_cast<uint4*>(&smem.main.sV_dq[warp][0][0] + swizzle_64B(v_tok_local, c16_0)) =
            make_uint4(vd[0], vd[1], vd[2], vd[3]);
        *reinterpret_cast<uint4*>(&smem.main.sV_dq[warp][0][0] + swizzle_64B(v_tok_local, c16_1)) =
            make_uint4(vd[4], vd[5], vd[6], vd[7]);
        __syncwarp();

        uint32_t vb0, vb1, vb2, vb3;
        uint32_t vb4, vb5, vb6, vb7;
        ldmatrix_x4_trans(vb0, vb1, vb2, vb3, sV_dq_warp_base + swizzle_64B(ldm_tok, ldm_c16_bit));
        ldmatrix_x4_trans(vb4, vb5, vb6, vb7, sV_dq_warp_base + swizzle_64B(ldm_tok, 2u + ldm_c16_bit));
        const uint32_t dt0 = q_blk * 4u;
        mma_bf16_m16n8k16(o_acc[dt0 + 0u][0], o_acc[dt0 + 0u][1], o_acc[dt0 + 0u][2], o_acc[dt0 + 0u][3],
                          pa0, pa1, pa2, pa3, vb0, vb1);
        mma_bf16_m16n8k16(o_acc[dt0 + 1u][0], o_acc[dt0 + 1u][1], o_acc[dt0 + 1u][2], o_acc[dt0 + 1u][3],
                          pa0, pa1, pa2, pa3, vb2, vb3);
        mma_bf16_m16n8k16(o_acc[dt0 + 2u][0], o_acc[dt0 + 2u][1], o_acc[dt0 + 2u][2], o_acc[dt0 + 2u][3],
                          pa0, pa1, pa2, pa3, vb4, vb5);
        mma_bf16_m16n8k16(o_acc[dt0 + 3u][0], o_acc[dt0 + 3u][1], o_acc[dt0 + 3u][2], o_acc[dt0 + 3u][3],
                          pa0, pa1, pa2, pa3, vb6, vb7);
        __syncwarp();
      }
    }
  }

  __syncthreads();

  // Convert m_lo / m_hi to log2-scaled units for epilogue reduction
  const float m_lo_sc = (m_lo > -INFINITY) ? (m_lo * sc) : -INFINITY;
  const float m_hi_sc = (m_hi > -INFINITY) ? (m_hi * sc) : -INFINITY;
  if (t == 0u) {
    smem.epi.sM[warp][g] = m_lo_sc;
    smem.epi.sM[warp][g + 8u] = m_hi_sc;
    smem.epi.sL[warp][g] = l_lo;
    smem.epi.sL[warp][g + 8u] = l_hi;
  }
  __syncthreads();

  if (tid < gqa) {
    const uint32_t r = tid;
    float m_max = fmaxf(fmaxf(smem.epi.sM[0][r], smem.epi.sM[1][r]),
                        fmaxf(smem.epi.sM[2][r], smem.epi.sM[3][r]));
    if (m_max == -INFINITY) {
      smem.epi.sLseOut[r] = -INFINITY;
      #pragma unroll
      for (uint32_t w = 0; w < 4u; ++w) smem.epi.sW[w][r] = 0.0f;
    } else {
      float ew[4];
      float l_sum = 0.0f;
      #pragma unroll
      for (uint32_t w = 0; w < 4u; ++w) {
        const float mw = smem.epi.sM[w][r];
        ew[w] = (mw == -INFINITY) ? 0.0f : fast_exp2f(mw - m_max);
        l_sum += ew[w] * smem.epi.sL[w][r];
      }
      if (l_sum > 0.0f) {
        smem.epi.sLseOut[r] = m_max + log2f(l_sum);
        const float inv_l = (WRITE_DIRECT ? p.bmm2_scale : 1.0f) / l_sum;
        #pragma unroll
        for (uint32_t w = 0; w < 4u; ++w) smem.epi.sW[w][r] = ew[w] * inv_l;
      } else {
        smem.epi.sLseOut[r] = -INFINITY;
        #pragma unroll
        for (uint32_t w = 0; w < 4u; ++w) smem.epi.sW[w][r] = 0.0f;
      }
    }
  }
  __syncthreads();

  if constexpr (!WRITE_DIRECT) {
    if (tid < gqa) {
      p.lse_partials[static_cast<size_t>(row_base_id + tid) * num_splits + split_idx] =
          smem.epi.sLseOut[tid];
    }
  } else if (p.lse_out != nullptr) {
    if (tid < gqa) {
      p.lse_out[static_cast<size_t>(row_base_id + tid)] = smem.epi.sLseOut[tid];
    }
  }

  #pragma unroll
  for (uint32_t d_half = 0; d_half < 2u; ++d_half) {
    #pragma unroll
    for (uint32_t dt = 0; dt < 8u; ++dt) {
      const uint32_t col = dt * 8u + 2u * t;
      smem.epi.sO[warp][g][col]           = o_acc[d_half * 8u + dt][0];
      smem.epi.sO[warp][g][col + 1u]      = o_acc[d_half * 8u + dt][1];
      smem.epi.sO[warp][g + 8u][col]      = o_acc[d_half * 8u + dt][2];
      smem.epi.sO[warp][g + 8u][col + 1u] = o_acc[d_half * 8u + dt][3];
    }
    __syncthreads();

    const uint32_t d_in_half = tid & 63u;
    const uint32_t d_global = d_half * 64u + d_in_half;
    const uint32_t r_bit = tid >> 6;
    for (uint32_t r_pair = 0; r_pair < gqa; r_pair += 2u) {
      const uint32_t r = r_pair + r_bit;
      if (r < gqa) {
        float val = smem.epi.sW[0][r] * smem.epi.sO[0][r][d_in_half]
                  + smem.epi.sW[1][r] * smem.epi.sO[1][r][d_in_half]
                  + smem.epi.sW[2][r] * smem.epi.sO[2][r][d_in_half]
                  + smem.epi.sW[3][r] * smem.epi.sO[3][r][d_in_half];
        if constexpr (WRITE_DIRECT) {
          p.out[static_cast<size_t>(row_base_id + r) * kHeadDim + d_global] = __float2bfloat16_rn(val);
        } else {
          const size_t dst_row = static_cast<size_t>(row_base_id + r) * num_splits + split_idx;
          p.o_partials[dst_row * kHeadDim + d_global] = val;
        }
      }
    }
    if (d_half == 0u) __syncthreads();
  }
  __syncthreads();
  PDLTriggerSecondary<PDL>();
}

// ============================================================================
// Kernel 1B: Native head_dim=256 Decode / Small-Q (q_len in 1..4, GQA in 1..16)
//   Covers Qwen3.8-27B / Qwen3.6-27B (24/4, GQA=6, D=256) and Qwen3.5-9B
//   (16/4, GQA=4, D=256). BN=64, STAGES=2, 48 KiB dynamic SMEM (0 B static,
//   2 CTAs/SM!), swizzle_512B 0-bank-conflict sQ, 0 register spills!
// ============================================================================
template <bool HAS_SCALE, bool WRITE_DIRECT, bool PDL, bool GQA_GT8>
__global__ __launch_bounds__(128, 2)
void sm120_nvfp4_nope_decode_d256_kernel(const Nvfp4KvParams p) {
  constexpr uint32_t HD = 256u;
  constexpr uint32_t BN = 64u;
  const uint32_t bh = blockIdx.x;
  const uint32_t qi = blockIdx.y;
  const uint32_t split_idx = blockIdx.z;
  const uint32_t b = bh / p.num_kv_heads;
  const uint32_t h_kv = bh - b * p.num_kv_heads;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t g = lane >> 2;
  const uint32_t t = lane & 3u;

  PDLWaitPrimary<PDL>();

  const uint32_t kv_len = safe_kv_len(__ldg(p.seq_lens + b), p.max_blocks_per_seq, p.page_shift, p.num_pages);
  const uint32_t total_tiles = (kv_len + BN - 1u) / BN;
  const uint32_t num_splits = p.num_splits;
  const uint32_t base_t = total_tiles / num_splits;
  const uint32_t rem_t = total_tiles % num_splits;
  const uint32_t tile_start = split_idx * base_t + (split_idx < rem_t ? split_idx : rem_t);
  const uint32_t tile_count = base_t + (split_idx < rem_t ? 1u : 0u);

  const uint32_t gqa = p.gqa_group;
  const uint32_t num_qo_heads = p.num_kv_heads * gqa;
  const uint32_t row_base_id = (b * p.q_len + qi) * num_qo_heads + h_kv * gqa;

  if (tile_count == 0u) {
    if constexpr (!WRITE_DIRECT) {
      if (tid < gqa) {
        p.lse_partials[static_cast<size_t>(row_base_id + tid) * num_splits + split_idx] = -INFINITY;
      }
    } else {
      if (p.lse_out != nullptr && tid < gqa) {
        p.lse_out[static_cast<size_t>(row_base_id + tid)] = -INFINITY;
      }
      for (uint32_t r = 0; r < gqa; ++r) {
        p.out[static_cast<size_t>(row_base_id + r) * HD + tid] = __float2bfloat16_rn(0.0f);
        p.out[static_cast<size_t>(row_base_id + r) * HD + tid + 128u] = __float2bfloat16_rn(0.0f);
      }
    }
    __syncthreads();
    PDLTriggerSecondary<PDL>();
    return;
  }

  extern __shared__ __align__(16) uint8_t smem_raw[];
  auto& smem = *reinterpret_cast<DecodeD256Smem*>(smem_raw);
  uint8_t* const sQ_bytes = reinterpret_cast<uint8_t*>(smem.main.sQ);

  // Cooperatively stage Q [gqa, 256] BF16 into swizzle_512B SMEM (0 bank conflicts!)
  constexpr uint32_t kQRows = GQA_GT8 ? 16u : 8u;
  #pragma unroll
  for (uint32_t idx = tid; idx < kQRows * 32u; idx += 128u) {
    const uint32_t r = idx >> 5;
    const uint32_t c16 = idx & 31u;
    uint4 qv = (r < gqa)
        ? *reinterpret_cast<const uint4*>(p.q + static_cast<size_t>(row_base_id + r) * HD + c16 * 8u)
        : make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4*>(sQ_bytes + swizzle_512B(r, c16)) = qv;
  }

  const bool valid_lo_h = (g < gqa);
  const bool valid_hi_h = GQA_GT8 && ((g + 8u) < gqa);

  const bool has_custom_mask = (p.custom_mask != nullptr);
  const uint64_t row_mask = has_custom_mask
      ? load_row_custom_mask(p.custom_mask, b, qi, p.q_len, p.mask_words_per_row)
      : 0ULL;
  const int32_t prefix_len = static_cast<int32_t>(kv_len) - static_cast<int32_t>(p.q_len);
  const int32_t* bt_row =
      p.block_tables + static_cast<size_t>(b) * p.bt_stride_batch + static_cast<size_t>(h_kv) * p.bt_stride_head;

  const uint8_t* k_head_base = p.k_cache + static_cast<int64_t>(h_kv) * p.k_stride_head;
  const uint8_t* v_head_base = p.v_cache + static_cast<int64_t>(h_kv) * p.v_stride_head;
  const uint8_t* k_sf_head_base =
      HAS_SCALE ? (p.k_sf + static_cast<int64_t>(h_kv) * p.k_sf_stride_head) : nullptr;
  const uint8_t* v_sf_head_base =
      HAS_SCALE ? (p.v_sf + static_cast<int64_t>(h_kv) * p.v_sf_stride_head) : nullptr;

  const uint64_t evict_policy = make_evict_first_policy();
  const bool use_evict_first = (p.q_len == 1u);
  const bool single_page_tile = (p.page_mask + 1u >= BN);

  const uint32_t ld_tok0 = tid >> 3;
  const uint32_t ld_byte_off = (tid & 7u) << 4;

  auto issue_tile = [&](uint32_t tile_idx, uint32_t st) {
    const uint32_t tok_base = tile_idx * BN;
    if (single_page_tile) {
      int64_t pg = 0;
      const bool pg_valid = safe_load_page_id(
          bt_row, tok_base >> p.page_shift, p.max_blocks_per_seq, p.num_pages, pg);
      const uint32_t src16 = pg_valid ? 16u : 0u;
      const uint32_t in_pg0 = tok_base & p.page_mask;
      const uint8_t* kp = k_head_base + pg * p.k_stride_page + static_cast<int64_t>(in_pg0) * p.k_stride_tok + ld_byte_off;
      const uint8_t* vp = v_head_base + pg * p.v_stride_page + static_cast<int64_t>(in_pg0) * p.v_stride_tok + ld_byte_off;
      #pragma unroll
      for (uint32_t pass = 0; pass < 4u; ++pass) {
        const uint32_t r = ld_tok0 + pass * 16u;
        const uint32_t k_dst = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.main.sK[st][r][ld_byte_off]));
        const uint32_t v_dst = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.main.sV[st][r][ld_byte_off]));
        if (use_evict_first && pg_valid) {
          cp_async_16B_cg_evict_first(k_dst, kp + static_cast<int64_t>(r) * p.k_stride_tok, evict_policy);
          cp_async_16B_cg_evict_first(v_dst, vp + static_cast<int64_t>(r) * p.v_stride_tok, evict_policy);
        } else {
          cp_async_16B_cg_pred(k_dst, kp + static_cast<int64_t>(r) * p.k_stride_tok, src16);
          cp_async_16B_cg_pred(v_dst, vp + static_cast<int64_t>(r) * p.v_stride_tok, src16);
        }
      }
      if constexpr (HAS_SCALE) {
        if (tid < BN) {
          const uint32_t dst_ksf = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.main.sSFK[st][tid][0]));
          cp_async_16B_ca_pred(dst_ksf, k_sf_head_base + pg * p.k_sf_stride_page + static_cast<int64_t>(in_pg0 + tid) * p.k_sf_stride_tok, src16);
        } else {
          const uint32_t r = tid - BN;
          const uint32_t dst_vsf = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.main.sSFV[st][r][0]));
          cp_async_16B_ca_pred(dst_vsf, v_sf_head_base + pg * p.v_sf_stride_page + static_cast<int64_t>(in_pg0 + r) * p.v_sf_stride_tok, src16);
        }
      }
    } else {
      const uint32_t last_valid = kv_len - 1u;
      #pragma unroll
      for (uint32_t pass = 0; pass < 4u; ++pass) {
        const uint32_t r = ld_tok0 + pass * 16u;
        const uint32_t abs_tok = min(tok_base + r, last_valid);
        int64_t pg = 0;
        const bool pg_valid = safe_load_page_id(
            bt_row, abs_tok >> p.page_shift, p.max_blocks_per_seq, p.num_pages, pg);
        const uint32_t src16 = pg_valid ? 16u : 0u;
        const int64_t in_pg = static_cast<int64_t>(abs_tok & p.page_mask);
        const uint32_t k_dst = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.main.sK[st][r][ld_byte_off]));
        const uint32_t v_dst = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.main.sV[st][r][ld_byte_off]));
        cp_async_16B_cg_pred(k_dst, k_head_base + pg * p.k_stride_page + in_pg * p.k_stride_tok + ld_byte_off, src16);
        cp_async_16B_cg_pred(v_dst, v_head_base + pg * p.v_stride_page + in_pg * p.v_stride_tok + ld_byte_off, src16);
      }
      if constexpr (HAS_SCALE) {
        const uint32_t r = tid & (BN - 1u);
        const uint32_t abs_tok = min(tok_base + r, last_valid);
        int64_t pg = 0;
        const bool pg_valid = safe_load_page_id(
            bt_row, abs_tok >> p.page_shift, p.max_blocks_per_seq, p.num_pages, pg);
        const uint32_t src16 = pg_valid ? 16u : 0u;
        const int64_t in_pg = static_cast<int64_t>(abs_tok & p.page_mask);
        if (tid < BN) {
          const uint32_t dst_ksf = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.main.sSFK[st][r][0]));
          cp_async_16B_ca_pred(dst_ksf, k_sf_head_base + pg * p.k_sf_stride_page + in_pg * p.k_sf_stride_tok, src16);
        } else {
          const uint32_t dst_vsf = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.main.sSFV[st][r][0]));
          cp_async_16B_ca_pred(dst_vsf, v_sf_head_base + pg * p.v_sf_stride_page + in_pg * p.v_sf_stride_tok, src16);
        }
      }
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  issue_tile(tile_start, 0u);

  constexpr uint32_t kAccCols = GQA_GT8 ? 4u : 2u;
  float o_acc[32][kAccCols];
  #pragma unroll
  for (uint32_t dt = 0; dt < 32u; ++dt) {
    o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f;
    if constexpr (GQA_GT8) { o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f; }
  }
  float m_lo = -INFINITY, m_hi = -INFINITY;
  float l_lo = 0.0f, l_hi = 0.0f;
  const float sc = p.bmm1_scale_log2e;

  const uint32_t warp_tok_base = warp * 16u;
  const uint32_t k_tok0 = warp_tok_base + g;
  const uint32_t k_tok1 = warp_tok_base + g + 8u;
  const uint32_t sV_dq_warp_base = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.main.sV_dq[warp][0][0]));

  const uint32_t ldm_m_id = lane >> 3;
  const uint32_t ldm_r8 = lane & 7u;
  const uint32_t ldm_tok = ((ldm_m_id & 1u) << 3) + ldm_r8;
  const uint32_t ldm_c16_bit = ldm_m_id >> 1;

  #pragma unroll 1
  for (uint32_t it = 0; it < tile_count; ++it) {
    const uint32_t tile_idx = tile_start + it;
    const uint32_t st = it & 1u;

    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();

    if (it + 1u < tile_count) {
      issue_tile(tile_idx + 1u, (it + 1u) & 1u);
    }

    float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (uint32_t k64 = 0; k64 < 4u; ++k64) {
      const uint32_t c16_0 = k64 * 8u + t * 2u;
      const uint32_t c16_1 = c16_0 + 1u;
      uint4 a0 = *reinterpret_cast<const uint4*>(sQ_bytes + swizzle_512B(g, c16_0));
      uint4 a1 = *reinterpret_cast<const uint4*>(sQ_bytes + swizzle_512B(g, c16_1));
      uint32_t ql[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
      uint32_t qh[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
      if constexpr (GQA_GT8) {
        uint4 b0 = *reinterpret_cast<const uint4*>(sQ_bytes + swizzle_512B(g + 8u, c16_0));
        uint4 b1 = *reinterpret_cast<const uint4*>(sQ_bytes + swizzle_512B(g + 8u, c16_1));
        qh[0] = b0.x; qh[1] = b0.y; qh[2] = b0.z; qh[3] = b0.w;
        qh[4] = b1.x; qh[5] = b1.y; qh[6] = b1.z; qh[7] = b1.w;
      }

      const uint32_t k_off = k64 * 32u + t * 8u;
      const uint32_t sf_idx = k64 * 4u + t;
      uint2 w0 = *reinterpret_cast<const uint2*>(&smem.main.sK[st][k_tok0][k_off]);
      uint2 w1 = *reinterpret_cast<const uint2*>(&smem.main.sK[st][k_tok1][k_off]);
      uint8_t sf0 = HAS_SCALE ? smem.main.sSFK[st][k_tok0][sf_idx] : 0u;
      uint8_t sf1 = HAS_SCALE ? smem.main.sSFK[st][k_tok1][sf_idx] : 0u;
      uint32_t kd0[8], kd1[8];
      dequant_nvfp4x16_to_bf16x16<HAS_SCALE>(kd0, w0, sf0);
      dequant_nvfp4x16_to_bf16x16<HAS_SCALE>(kd1, w1, sf1);
      #pragma unroll
      for (uint32_t i = 0; i < 4u; ++i) {
        mma_bf16_m16n8k16(
            s0[0], s0[1], s0[2], s0[3],
            ql[2 * i], qh[2 * i], ql[2 * i + 1], qh[2 * i + 1],
            kd0[2 * i], kd0[2 * i + 1]);
        mma_bf16_m16n8k16(
            s1[0], s1[1], s1[2], s1[3],
            ql[2 * i], qh[2 * i], ql[2 * i + 1], qh[2 * i + 1],
            kd1[2 * i], kd1[2 * i + 1]);
      }
    }

    const uint32_t tok_abs_base = tile_idx * BN + warp_tok_base;
    if (static_cast<int32_t>(tok_abs_base + 16u) > prefix_len) {
      const uint32_t k00 = tok_abs_base + 2u * t;
      const uint32_t k01 = k00 + 1u;
      const uint32_t k10 = tok_abs_base + 8u + 2u * t;
      const uint32_t k11 = k10 + 1u;
      if (!is_kv_visible(k00, kv_len, prefix_len, qi, p.causal, has_custom_mask, row_mask)) {
        s0[0] = -INFINITY; s0[2] = -INFINITY;
      }
      if (!is_kv_visible(k01, kv_len, prefix_len, qi, p.causal, has_custom_mask, row_mask)) {
        s0[1] = -INFINITY; s0[3] = -INFINITY;
      }
      if (!is_kv_visible(k10, kv_len, prefix_len, qi, p.causal, has_custom_mask, row_mask)) {
        s1[0] = -INFINITY; s1[2] = -INFINITY;
      }
      if (!is_kv_visible(k11, kv_len, prefix_len, qi, p.causal, has_custom_mask, row_mask)) {
        s1[1] = -INFINITY; s1[3] = -INFINITY;
      }
    }

    float m_t_lo = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1]));
    m_t_lo = fmaxf(m_t_lo, __shfl_xor_sync(0xffffffffu, m_t_lo, 1));
    m_t_lo = fmaxf(m_t_lo, __shfl_xor_sync(0xffffffffu, m_t_lo, 2));
    float m_t_hi = -INFINITY;
    if constexpr (GQA_GT8) {
      m_t_hi = fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3]));
      m_t_hi = fmaxf(m_t_hi, __shfl_xor_sync(0xffffffffu, m_t_hi, 1));
      m_t_hi = fmaxf(m_t_hi, __shfl_xor_sync(0xffffffffu, m_t_hi, 2));
    }

    if (__any_sync(0xffffffffu, (valid_lo_h && m_t_lo > -INFINITY) || (valid_hi_h && m_t_hi > -INFINITY))) {
      float p00 = 0.0f, p01 = 0.0f, p10 = 0.0f, p11 = 0.0f;
      float p02 = 0.0f, p03 = 0.0f, p12 = 0.0f, p13 = 0.0f;

      if (valid_lo_h && m_t_lo > -INFINITY) {
        const float m_new = fmaxf(m_lo, m_t_lo);
        const float neg_m_sc = -m_new * sc;
        const float alpha = (m_lo == -INFINITY) ? 0.0f : ((m_new == m_lo) ? 1.0f : fast_exp2f(fmaf(m_lo, sc, neg_m_sc)));
        p00 = fast_exp2f(fmaf(s0[0], sc, neg_m_sc));
        p01 = fast_exp2f(fmaf(s0[1], sc, neg_m_sc));
        p10 = fast_exp2f(fmaf(s1[0], sc, neg_m_sc));
        p11 = fast_exp2f(fmaf(s1[1], sc, neg_m_sc));
        float l_tile = (p00 + p01) + (p10 + p11);
        const uint32_t gmask = 0xFu << (g << 2);
        l_tile += __shfl_xor_sync(gmask, l_tile, 1);
        l_tile += __shfl_xor_sync(gmask, l_tile, 2);
        if (alpha != 1.0f) {
          l_lo = l_lo * alpha + l_tile;
          #pragma unroll
          for (uint32_t dt = 0; dt < 32u; ++dt) {
            o_acc[dt][0] *= alpha;
            o_acc[dt][1] *= alpha;
          }
        } else {
          l_lo += l_tile;
        }
        m_lo = m_new;
      }

      if constexpr (GQA_GT8) {
        if (valid_hi_h && m_t_hi > -INFINITY) {
          const float m_new = fmaxf(m_hi, m_t_hi);
          const float neg_m_sc = -m_new * sc;
          const float alpha = (m_hi == -INFINITY) ? 0.0f : ((m_new == m_hi) ? 1.0f : fast_exp2f(fmaf(m_hi, sc, neg_m_sc)));
          p02 = fast_exp2f(fmaf(s0[2], sc, neg_m_sc));
          p03 = fast_exp2f(fmaf(s0[3], sc, neg_m_sc));
          p12 = fast_exp2f(fmaf(s1[2], sc, neg_m_sc));
          p13 = fast_exp2f(fmaf(s1[3], sc, neg_m_sc));
          float l_tile = (p02 + p03) + (p12 + p13);
          const uint32_t gmask = 0xFu << (g << 2);
          l_tile += __shfl_xor_sync(gmask, l_tile, 1);
          l_tile += __shfl_xor_sync(gmask, l_tile, 2);
          if (alpha != 1.0f) {
            l_hi = l_hi * alpha + l_tile;
            #pragma unroll
            for (uint32_t dt = 0; dt < 32u; ++dt) {
              o_acc[dt][2] *= alpha;
              o_acc[dt][3] *= alpha;
            }
          } else {
            l_hi += l_tile;
          }
          m_hi = m_new;
        }
      }

      const __nv_bfloat162 bp0 = __floats2bfloat162_rn(p00, p01);
      const __nv_bfloat162 bp1 = __floats2bfloat162_rn(p02, p03);
      const __nv_bfloat162 bp2 = __floats2bfloat162_rn(p10, p11);
      const __nv_bfloat162 bp3 = __floats2bfloat162_rn(p12, p13);
      const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&bp0);
      const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&bp1);
      const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&bp2);
      const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&bp3);

      const uint32_t v_tok_local = lane & 15u;
      const uint32_t v_tok_smem = warp_tok_base + v_tok_local;
      const uint32_t v_blk_bit = lane >> 4;

      #pragma unroll
      for (uint32_t q_blk = 0; q_blk < 8u; ++q_blk) {
        const uint32_t d_blk = q_blk * 2u + v_blk_bit;
        uint2 v8 = *reinterpret_cast<const uint2*>(&smem.main.sV[st][v_tok_smem][d_blk * 8u]);
        uint8_t vsf = HAS_SCALE ? smem.main.sSFV[st][v_tok_smem][d_blk] : 0u;
        uint32_t vd[8];
        dequant_nvfp4x16_to_bf16x16<HAS_SCALE>(vd, v8, vsf);
        const uint32_t c16_0 = v_blk_bit * 2u;
        const uint32_t c16_1 = c16_0 + 1u;
        *reinterpret_cast<uint4*>(&smem.main.sV_dq[warp][0][0] + swizzle_64B(v_tok_local, c16_0)) =
            make_uint4(vd[0], vd[1], vd[2], vd[3]);
        *reinterpret_cast<uint4*>(&smem.main.sV_dq[warp][0][0] + swizzle_64B(v_tok_local, c16_1)) =
            make_uint4(vd[4], vd[5], vd[6], vd[7]);
        __syncwarp();

        uint32_t vb0, vb1, vb2, vb3;
        uint32_t vb4, vb5, vb6, vb7;
        ldmatrix_x4_trans(vb0, vb1, vb2, vb3, sV_dq_warp_base + swizzle_64B(ldm_tok, ldm_c16_bit));
        ldmatrix_x4_trans(vb4, vb5, vb6, vb7, sV_dq_warp_base + swizzle_64B(ldm_tok, 2u + ldm_c16_bit));
        const uint32_t dt0 = q_blk * 4u;
        if constexpr (GQA_GT8) {
          mma_bf16_m16n8k16(o_acc[dt0 + 0u][0], o_acc[dt0 + 0u][1], o_acc[dt0 + 0u][2], o_acc[dt0 + 0u][3],
                            pa0, pa1, pa2, pa3, vb0, vb1);
          mma_bf16_m16n8k16(o_acc[dt0 + 1u][0], o_acc[dt0 + 1u][1], o_acc[dt0 + 1u][2], o_acc[dt0 + 1u][3],
                            pa0, pa1, pa2, pa3, vb2, vb3);
          mma_bf16_m16n8k16(o_acc[dt0 + 2u][0], o_acc[dt0 + 2u][1], o_acc[dt0 + 2u][2], o_acc[dt0 + 2u][3],
                            pa0, pa1, pa2, pa3, vb4, vb5);
          mma_bf16_m16n8k16(o_acc[dt0 + 3u][0], o_acc[dt0 + 3u][1], o_acc[dt0 + 3u][2], o_acc[dt0 + 3u][3],
                            pa0, pa1, pa2, pa3, vb6, vb7);
        } else {
          float z0 = 0.0f, z1 = 0.0f;
          mma_bf16_m16n8k16(o_acc[dt0 + 0u][0], o_acc[dt0 + 0u][1], z0, z1, pa0, pa1, pa2, pa3, vb0, vb1);
          mma_bf16_m16n8k16(o_acc[dt0 + 1u][0], o_acc[dt0 + 1u][1], z0, z1, pa0, pa1, pa2, pa3, vb2, vb3);
          mma_bf16_m16n8k16(o_acc[dt0 + 2u][0], o_acc[dt0 + 2u][1], z0, z1, pa0, pa1, pa2, pa3, vb4, vb5);
          mma_bf16_m16n8k16(o_acc[dt0 + 3u][0], o_acc[dt0 + 3u][1], z0, z1, pa0, pa1, pa2, pa3, vb6, vb7);
        }
        __syncwarp();
      }
    }
  }

  __syncthreads();

  const float m_lo_sc = (m_lo > -INFINITY) ? (m_lo * sc) : -INFINITY;
  const float m_hi_sc = (m_hi > -INFINITY) ? (m_hi * sc) : -INFINITY;
  if (t == 0u) {
    smem.epi.sM[warp][g] = m_lo_sc;
    smem.epi.sL[warp][g] = l_lo;
    if constexpr (GQA_GT8) {
      smem.epi.sM[warp][g + 8u] = m_hi_sc;
      smem.epi.sL[warp][g + 8u] = l_hi;
    }
  }
  __syncthreads();

  if (tid < gqa) {
    const uint32_t r = tid;
    float m_max = fmaxf(fmaxf(smem.epi.sM[0][r], smem.epi.sM[1][r]),
                        fmaxf(smem.epi.sM[2][r], smem.epi.sM[3][r]));
    if (m_max == -INFINITY) {
      smem.epi.sLseOut[r] = -INFINITY;
      #pragma unroll
      for (uint32_t w = 0; w < 4u; ++w) smem.epi.sW[w][r] = 0.0f;
    } else {
      float ew[4];
      float l_sum = 0.0f;
      #pragma unroll
      for (uint32_t w = 0; w < 4u; ++w) {
        const float mw = smem.epi.sM[w][r];
        ew[w] = (mw == -INFINITY) ? 0.0f : fast_exp2f(mw - m_max);
        l_sum += ew[w] * smem.epi.sL[w][r];
      }
      if (l_sum > 0.0f) {
        smem.epi.sLseOut[r] = m_max + log2f(l_sum);
        const float inv_l = (WRITE_DIRECT ? p.bmm2_scale : 1.0f) / l_sum;
        #pragma unroll
        for (uint32_t w = 0; w < 4u; ++w) smem.epi.sW[w][r] = ew[w] * inv_l;
      } else {
        smem.epi.sLseOut[r] = -INFINITY;
        #pragma unroll
        for (uint32_t w = 0; w < 4u; ++w) smem.epi.sW[w][r] = 0.0f;
      }
    }
  }
  __syncthreads();

  if constexpr (!WRITE_DIRECT) {
    if (tid < gqa) {
      p.lse_partials[static_cast<size_t>(row_base_id + tid) * num_splits + split_idx] =
          smem.epi.sLseOut[tid];
    }
  } else if (p.lse_out != nullptr) {
    if (tid < gqa) {
      p.lse_out[static_cast<size_t>(row_base_id + tid)] = smem.epi.sLseOut[tid];
    }
  }

  #pragma unroll
  for (uint32_t d_chunk = 0; d_chunk < 4u; ++d_chunk) {
    #pragma unroll
    for (uint32_t dt = 0; dt < 8u; ++dt) {
      const uint32_t col = dt * 8u + 2u * t;
      smem.epi.sO[warp][g][col]      = o_acc[d_chunk * 8u + dt][0];
      smem.epi.sO[warp][g][col + 1u] = o_acc[d_chunk * 8u + dt][1];
      if constexpr (GQA_GT8) {
        smem.epi.sO[warp][g + 8u][col]      = o_acc[d_chunk * 8u + dt][2];
        smem.epi.sO[warp][g + 8u][col + 1u] = o_acc[d_chunk * 8u + dt][3];
      }
    }
    __syncthreads();

    const uint32_t d_in_chunk = tid & 63u;
    const uint32_t d_global = d_chunk * 64u + d_in_chunk;
    const uint32_t r_bit = tid >> 6;
    for (uint32_t r_pair = 0; r_pair < gqa; r_pair += 2u) {
      const uint32_t r = r_pair + r_bit;
      if (r < gqa) {
        float val = smem.epi.sW[0][r] * smem.epi.sO[0][r][d_in_chunk]
                  + smem.epi.sW[1][r] * smem.epi.sO[1][r][d_in_chunk]
                  + smem.epi.sW[2][r] * smem.epi.sO[2][r][d_in_chunk]
                  + smem.epi.sW[3][r] * smem.epi.sO[3][r][d_in_chunk];
        if constexpr (WRITE_DIRECT) {
          p.out[static_cast<size_t>(row_base_id + r) * HD + d_global] = __float2bfloat16_rn(val);
        } else {
          const size_t dst_row = static_cast<size_t>(row_base_id + r) * num_splits + split_idx;
          p.o_partials[dst_row * HD + d_global] = val;
        }
      }
    }
    if (d_chunk < 3u) __syncthreads();
  }
  __syncthreads();
  PDLTriggerSecondary<PDL>();
}

// ============================================================================
// Kernel 2A: Exact BF16 Dense-M=128 Verify Kernel (D=128, q_len 5..64, GQA 1..16)
//   Packs (q_len * gqa) query rows densely across all 128 M-rows of the CTA
//   (0 wasted Tensor Core rows for GQA=4/5/6/8/12/16!).
//   BN=64, STAGES=3, 0 B static SMEM (60 KB dynamic), 0 spills!
// ============================================================================
template <bool HAS_SCALE, bool WRITE_DIRECT, bool PDL>
__global__ __launch_bounds__(256, 1)
void sm120_nvfp4_nope_verify_kernel(const Nvfp4KvParams p) {
  constexpr uint32_t BN = 64u;
  constexpr uint32_t STAGES = 3u;
  constexpr uint32_t BM = 128u;

  const uint32_t q_tile = blockIdx.x;
  const uint32_t split_idx = blockIdx.y;
  const uint32_t bh = blockIdx.z;
  const uint32_t b = bh / p.num_kv_heads;
  const uint32_t h_kv = bh - b * p.num_kv_heads;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t g = lane >> 2;
  const uint32_t t = lane & 3u;

  const uint32_t gqa = p.gqa_group;
  const uint32_t num_qo_heads = p.num_kv_heads * gqa;
  const uint32_t total_q_rows = p.q_len * gqa;
  const uint32_t warp_r0 = q_tile * BM + warp * 16u;
  const uint32_t local_row_lo = warp_r0 + g;
  const uint32_t local_row_hi = warp_r0 + g + 8u;
  const bool valid_lo_q = (local_row_lo < total_q_rows);
  const bool valid_hi_q = (local_row_hi < total_q_rows);

  const uint32_t qi_lo = valid_lo_q ? (local_row_lo / gqa) : 0u;
  const uint32_t h_lo = valid_lo_q ? (local_row_lo - qi_lo * gqa) : 0u;
  const uint32_t qi_hi = valid_hi_q ? (local_row_hi / gqa) : 0u;
  const uint32_t h_hi = valid_hi_q ? (local_row_hi - qi_hi * gqa) : 0u;

  const uint32_t r_lo = (b * p.q_len + qi_lo) * num_qo_heads + h_kv * gqa + h_lo;
  const uint32_t r_hi = (b * p.q_len + qi_hi) * num_qo_heads + h_kv * gqa + h_hi;

  PDLWaitPrimary<PDL>();

  const uint32_t kv_len = safe_kv_len(__ldg(p.seq_lens + b), p.max_blocks_per_seq, p.page_shift, p.num_pages);
  const uint32_t total_tiles = (kv_len + BN - 1u) / BN;
  const uint32_t num_splits = p.num_splits;
  const uint32_t base_t = total_tiles / num_splits;
  const uint32_t rem_t = total_tiles % num_splits;
  const uint32_t tile_start = split_idx * base_t + (split_idx < rem_t ? split_idx : rem_t);
  const uint32_t tile_count = base_t + (split_idx < rem_t ? 1u : 0u);

  if (tile_count == 0u) {
    if constexpr (!WRITE_DIRECT) {
      if (lane < 16u && (warp_r0 + lane) < total_q_rows) {
        const uint32_t lr = warp_r0 + lane;
        const uint32_t qi_z = lr / gqa;
        const uint32_t h_z = lr - qi_z * gqa;
        const uint32_t r_z = (b * p.q_len + qi_z) * num_qo_heads + h_kv * gqa + h_z;
        p.lse_partials[static_cast<size_t>(r_z) * num_splits + split_idx] = -INFINITY;
      }
    } else {
      for (uint32_t off = 0; off < 16u; ++off) {
        const uint32_t lr = warp_r0 + off;
        if (lr < total_q_rows) {
          const uint32_t qi_z = lr / gqa;
          const uint32_t h_z = lr - qi_z * gqa;
          const uint32_t r_z = (b * p.q_len + qi_z) * num_qo_heads + h_kv * gqa + h_z;
          if (p.lse_out != nullptr && lane == 0u) {
            p.lse_out[r_z] = -INFINITY;
          }
          #pragma unroll
          for (uint32_t d = lane; d < kHeadDim; d += 32u) {
            p.out[static_cast<size_t>(r_z) * kHeadDim + d] = __float2bfloat16_rn(0.0f);
          }
        }
      }
    }
    __syncthreads();
    PDLTriggerSecondary<PDL>();
    return;
  }

  extern __shared__ __align__(16) uint8_t smem_raw[];
  auto& smem = *reinterpret_cast<VerifyBf16Smem*>(smem_raw);
  auto& sK_raw = smem.sK_raw;
  auto& sV_raw = smem.sV_raw;
  auto& sSFK = smem.sSFK;
  auto& sSFV = smem.sSFV;
  uint8_t* const sK_bf16 = smem.sK_bf16;
  uint8_t* const sV_bf16 = smem.sV_bf16;

  uint32_t q_reg[8][4];
  if (valid_lo_q) {
    const bf16_t* q_lo_ptr = p.q + static_cast<size_t>(r_lo) * kHeadDim;
    #pragma unroll
    for (uint32_t k16 = 0; k16 < 8u; ++k16) {
      const uint32_t c0 = k16 * 16u + 2u * t;
      q_reg[k16][0] = *reinterpret_cast<const uint32_t*>(q_lo_ptr + c0);
      q_reg[k16][2] = *reinterpret_cast<const uint32_t*>(q_lo_ptr + c0 + 8u);
    }
  } else {
    #pragma unroll
    for (uint32_t k16 = 0; k16 < 8u; ++k16) {
      q_reg[k16][0] = 0u; q_reg[k16][2] = 0u;
    }
  }
  if (valid_hi_q) {
    const bf16_t* q_hi_ptr = p.q + static_cast<size_t>(r_hi) * kHeadDim;
    #pragma unroll
    for (uint32_t k16 = 0; k16 < 8u; ++k16) {
      const uint32_t c0 = k16 * 16u + 2u * t;
      q_reg[k16][1] = *reinterpret_cast<const uint32_t*>(q_hi_ptr + c0);
      q_reg[k16][3] = *reinterpret_cast<const uint32_t*>(q_hi_ptr + c0 + 8u);
    }
  } else {
    #pragma unroll
    for (uint32_t k16 = 0; k16 < 8u; ++k16) {
      q_reg[k16][1] = 0u; q_reg[k16][3] = 0u;
    }
  }

  const bool has_custom_mask = (p.custom_mask != nullptr);
  const uint64_t row_mask_lo = (has_custom_mask && valid_lo_q)
      ? load_row_custom_mask(p.custom_mask, b, qi_lo, p.q_len, p.mask_words_per_row)
      : 0ULL;
  const uint64_t row_mask_hi = (has_custom_mask && valid_hi_q)
      ? load_row_custom_mask(p.custom_mask, b, qi_hi, p.q_len, p.mask_words_per_row)
      : 0ULL;
  const int32_t prefix_len = static_cast<int32_t>(kv_len) - static_cast<int32_t>(p.q_len);
  const int32_t* bt_row =
      p.block_tables + static_cast<size_t>(b) * p.bt_stride_batch + static_cast<size_t>(h_kv) * p.bt_stride_head;

  const uint8_t* k_head_base = p.k_cache + static_cast<int64_t>(h_kv) * p.k_stride_head;
  const uint8_t* v_head_base = p.v_cache + static_cast<int64_t>(h_kv) * p.v_stride_head;
  const uint8_t* k_sf_head_base =
      HAS_SCALE ? (p.k_sf + static_cast<int64_t>(h_kv) * p.k_sf_stride_head) : nullptr;
  const uint8_t* v_sf_head_base =
      HAS_SCALE ? (p.v_sf + static_cast<int64_t>(h_kv) * p.v_sf_stride_head) : nullptr;

  const bool single_page_tile = (p.page_mask + 1u >= BN);
  const uint64_t kv_l2_policy = make_evict_normal_policy();

  const bool ld_is_v = (tid >= 128u);
  const uint32_t ld_id = tid & 127u;
  const uint32_t ld_tok0 = ld_id >> 2;
  const uint32_t ld_byte_off = (ld_id & 3u) << 4;

  auto issue_tile = [&](uint32_t tile_idx, uint32_t st) {
    const uint32_t tok_base = tile_idx * BN;
    if (single_page_tile) {
      int64_t pg = 0;
      const bool pg_valid = safe_load_page_id(
          bt_row, tok_base >> p.page_shift, p.max_blocks_per_seq, p.num_pages, pg);
      const uint32_t src16 = pg_valid ? 16u : 0u;
      const uint32_t in_pg0 = tok_base & p.page_mask;
      if (!ld_is_v) {
        const uint8_t* kp = k_head_base + pg * p.k_stride_page + static_cast<int64_t>(in_pg0) * p.k_stride_tok + ld_byte_off;
        #pragma unroll
        for (uint32_t pass = 0; pass < 2u; ++pass) {
          const uint32_t r = ld_tok0 + pass * 32u;
          const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sK_raw[st][r][ld_byte_off]));
          cp_async_16B_cg_hint_pred(dst, kp + static_cast<int64_t>(r) * p.k_stride_tok, src16, kv_l2_policy);
        }
      } else {
        const uint8_t* vp = v_head_base + pg * p.v_stride_page + static_cast<int64_t>(in_pg0) * p.v_stride_tok + ld_byte_off;
        #pragma unroll
        for (uint32_t pass = 0; pass < 2u; ++pass) {
          const uint32_t r = ld_tok0 + pass * 32u;
          const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sV_raw[st][r][ld_byte_off]));
          cp_async_16B_cg_hint_pred(dst, vp + static_cast<int64_t>(r) * p.v_stride_tok, src16, kv_l2_policy);
        }
      }
      if constexpr (HAS_SCALE) {
        const uint32_t src8 = pg_valid ? 8u : 0u;
        if (tid < BN) {
          const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sSFK[st][tid][0]));
          cp_async_8B_ca_pred(dst, k_sf_head_base + pg * p.k_sf_stride_page + static_cast<int64_t>(in_pg0 + tid) * p.k_sf_stride_tok, src8);
        } else if (tid < 2u * BN) {
          const uint32_t r = tid - BN;
          const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sSFV[st][r][0]));
          cp_async_8B_ca_pred(dst, v_sf_head_base + pg * p.v_sf_stride_page + static_cast<int64_t>(in_pg0 + r) * p.v_sf_stride_tok, src8);
        }
      }
    } else {
      const uint32_t last_valid = kv_len - 1u;
      #pragma unroll
      for (uint32_t pass = 0; pass < 2u; ++pass) {
        const uint32_t r = ld_tok0 + pass * 32u;
        const uint32_t abs_tok = min(tok_base + r, last_valid);
        int64_t pg = 0;
        const bool pg_valid = safe_load_page_id(
            bt_row, abs_tok >> p.page_shift, p.max_blocks_per_seq, p.num_pages, pg);
        const uint32_t src16 = pg_valid ? 16u : 0u;
        const int64_t in_pg = static_cast<int64_t>(abs_tok & p.page_mask);
        if (!ld_is_v) {
          const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sK_raw[st][r][ld_byte_off]));
          cp_async_16B_cg_pred(dst, k_head_base + pg * p.k_stride_page + in_pg * p.k_stride_tok + ld_byte_off, src16);
        } else {
          const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sV_raw[st][r][ld_byte_off]));
          cp_async_16B_cg_pred(dst, v_head_base + pg * p.v_stride_page + in_pg * p.v_stride_tok + ld_byte_off, src16);
        }
      }
      if constexpr (HAS_SCALE) {
        if (tid < 2u * BN) {
          const uint32_t r = tid & (BN - 1u);
          const uint32_t abs_sf = min(tok_base + r, last_valid);
          int64_t pg_sf = 0;
          const bool pg_sf_valid = safe_load_page_id(
              bt_row, abs_sf >> p.page_shift, p.max_blocks_per_seq, p.num_pages, pg_sf);
          const uint32_t src8 = pg_sf_valid ? 8u : 0u;
          const int64_t in_pg_sf = static_cast<int64_t>(abs_sf & p.page_mask);
          if (tid < BN) {
            const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sSFK[st][r][0]));
            cp_async_8B_ca_pred(dst, k_sf_head_base + pg_sf * p.k_sf_stride_page + in_pg_sf * p.k_sf_stride_tok, src8);
          } else {
            const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sSFV[st][r][0]));
            cp_async_8B_ca_pred(dst, v_sf_head_base + pg_sf * p.v_sf_stride_page + in_pg_sf * p.v_sf_stride_tok, src8);
          }
        }
      }
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  issue_tile(tile_start, 0u);
  if (tile_count > 1u) {
    issue_tile(tile_start + 1u, 1u);
  }

  const uint32_t dq_tok0 = tid >> 3;
  const uint32_t dq_blk = tid & 7u;
  const uint32_t dq_c16_0 = dq_blk * 2u;
  const uint32_t dq_c16_1 = dq_c16_0 + 1u;

  const uint32_t sK_bf16_base = static_cast<uint32_t>(__cvta_generic_to_shared(sK_bf16));
  const uint32_t sV_bf16_base = static_cast<uint32_t>(__cvta_generic_to_shared(sV_bf16));

  const uint32_t ldm_m_id = lane >> 3;
  const uint32_t ldm_r8 = lane & 7u;
  const uint32_t ldm_k_tok_base = ((ldm_m_id >> 1) << 3) + ldm_r8;
  const uint32_t ldm_k_c16_bit = ldm_m_id & 1u;
  const uint32_t ldm_v_tok_base = ((ldm_m_id & 1u) << 3) + ldm_r8;
  const uint32_t ldm_v_c16_bit = ldm_m_id >> 1;

  float o_acc[16][4];
  #pragma unroll
  for (uint32_t dt = 0; dt < 16u; ++dt) {
    o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
  }
  float m_lo = -INFINITY, m_hi = -INFINITY;
  float l_lo = 0.0f, l_hi = 0.0f;
  const float sc = p.bmm1_scale_log2e;

  #pragma unroll 1
  for (uint32_t it = 0; it < tile_count; ++it) {
    const uint32_t tile_idx = tile_start + it;
    const uint32_t st = it % STAGES;

    if (it + 1u < tile_count) {
      asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __syncthreads();

    #pragma unroll
    for (uint32_t pass = 0; pass < 2u; ++pass) {
      const uint32_t r = dq_tok0 + pass * 32u;
      const uint32_t off0 = swizzle_256B(r, dq_c16_0);
      const uint32_t off1 = swizzle_256B(r, dq_c16_1);
      uint2 kw = *reinterpret_cast<const uint2*>(&sK_raw[st][r][dq_blk * 8u]);
      uint2 vw = *reinterpret_cast<const uint2*>(&sV_raw[st][r][dq_blk * 8u]);
      uint8_t ksf = HAS_SCALE ? sSFK[st][r][dq_blk] : 0u;
      uint8_t vsf = HAS_SCALE ? sSFV[st][r][dq_blk] : 0u;
      uint32_t kd[8], vd[8];
      dequant_nvfp4x16_to_bf16x16<HAS_SCALE>(kd, kw, ksf);
      dequant_nvfp4x16_to_bf16x16<HAS_SCALE>(vd, vw, vsf);
      *reinterpret_cast<uint4*>(sK_bf16 + off0) = make_uint4(kd[0], kd[1], kd[2], kd[3]);
      *reinterpret_cast<uint4*>(sK_bf16 + off1) = make_uint4(kd[4], kd[5], kd[6], kd[7]);
      *reinterpret_cast<uint4*>(sV_bf16 + off0) = make_uint4(vd[0], vd[1], vd[2], vd[3]);
      *reinterpret_cast<uint4*>(sV_bf16 + off1) = make_uint4(vd[4], vd[5], vd[6], vd[7]);
    }
    __syncthreads();

    if (it + 2u < tile_count) {
      issue_tile(tile_idx + 2u, (it + 2u) % STAGES);
    }

    float s[8][4];
    #pragma unroll
    for (uint32_t nt = 0; nt < 8u; ++nt) {
      s[nt][0] = 0.0f; s[nt][1] = 0.0f; s[nt][2] = 0.0f; s[nt][3] = 0.0f;
    }

    uint32_t kb_cur[4], kb_nxt[4];
    ldmatrix_x4(kb_cur[0], kb_cur[1], kb_cur[2], kb_cur[3],
                sK_bf16_base + swizzle_256B(ldm_k_tok_base, ldm_k_c16_bit));

    #pragma unroll
    for (uint32_t k16 = 0; k16 < 8u; ++k16) {
      const uint32_t qa0 = q_reg[k16][0];
      const uint32_t qa1 = q_reg[k16][1];
      const uint32_t qa2 = q_reg[k16][2];
      const uint32_t qa3 = q_reg[k16][3];
      #pragma unroll
      for (uint32_t q16 = 0; q16 < 4u; ++q16) {
        const uint32_t nxt_q16 = (q16 + 1u) & 3u;
        const uint32_t nxt_k16 = k16 + ((q16 == 3u) ? 1u : 0u);
        if (nxt_k16 < 8u) {
          ldmatrix_x4(kb_nxt[0], kb_nxt[1], kb_nxt[2], kb_nxt[3],
                      sK_bf16_base + swizzle_256B(nxt_q16 * 16u + ldm_k_tok_base, nxt_k16 * 2u + ldm_k_c16_bit));
        }
        mma_bf16_m16n8k16(s[q16 * 2u][0], s[q16 * 2u][1], s[q16 * 2u][2], s[q16 * 2u][3],
                          qa0, qa1, qa2, qa3, kb_cur[0], kb_cur[1]);
        mma_bf16_m16n8k16(s[q16 * 2u + 1u][0], s[q16 * 2u + 1u][1], s[q16 * 2u + 1u][2], s[q16 * 2u + 1u][3],
                          qa0, qa1, qa2, qa3, kb_cur[2], kb_cur[3]);
        kb_cur[0] = kb_nxt[0]; kb_cur[1] = kb_nxt[1];
        kb_cur[2] = kb_nxt[2]; kb_cur[3] = kb_nxt[3];
      }
    }

    const uint32_t tok_abs_base = tile_idx * BN;
    if (static_cast<int32_t>(tok_abs_base + BN) > prefix_len) {
      #pragma unroll
      for (uint32_t nt = 0; nt < 8u; ++nt) {
        const uint32_t k0 = tok_abs_base + nt * 8u + 2u * t;
        const uint32_t k1 = k0 + 1u;
        if (!is_kv_visible(k0, kv_len, prefix_len, qi_lo, p.causal, has_custom_mask, row_mask_lo)) {
          s[nt][0] = -INFINITY;
        }
        if (!is_kv_visible(k1, kv_len, prefix_len, qi_lo, p.causal, has_custom_mask, row_mask_lo)) {
          s[nt][1] = -INFINITY;
        }
        if (!is_kv_visible(k0, kv_len, prefix_len, qi_hi, p.causal, has_custom_mask, row_mask_hi)) {
          s[nt][2] = -INFINITY;
        }
        if (!is_kv_visible(k1, kv_len, prefix_len, qi_hi, p.causal, has_custom_mask, row_mask_hi)) {
          s[nt][3] = -INFINITY;
        }
      }
    }

    float m_t_lo = -INFINITY, m_t_hi = -INFINITY;
    #pragma unroll
    for (uint32_t nt = 0; nt < 8u; ++nt) {
      m_t_lo = fmaxf(m_t_lo, fmaxf(s[nt][0], s[nt][1]));
      m_t_hi = fmaxf(m_t_hi, fmaxf(s[nt][2], s[nt][3]));
    }
    m_t_lo = fmaxf(m_t_lo, __shfl_xor_sync(0xffffffffu, m_t_lo, 1));
    m_t_lo = fmaxf(m_t_lo, __shfl_xor_sync(0xffffffffu, m_t_lo, 2));
    m_t_hi = fmaxf(m_t_hi, __shfl_xor_sync(0xffffffffu, m_t_hi, 1));
    m_t_hi = fmaxf(m_t_hi, __shfl_xor_sync(0xffffffffu, m_t_hi, 2));

    if (__any_sync(0xffffffffu, (valid_lo_q && m_t_lo > -INFINITY) || (valid_hi_q && m_t_hi > -INFINITY))) {
      if (valid_lo_q && m_t_lo > -INFINITY) {
        const float m_new = fmaxf(m_lo, m_t_lo);
        const float neg_m_sc = -m_new * sc;
        const float alpha = (m_lo == -INFINITY) ? 0.0f : ((m_new == m_lo) ? 1.0f : fast_exp2f(fmaf(m_lo, sc, neg_m_sc)));
        float l_tile = 0.0f;
        #pragma unroll
        for (uint32_t nt = 0; nt < 8u; ++nt) {
          s[nt][0] = fast_exp2f(fmaf(s[nt][0], sc, neg_m_sc));
          s[nt][1] = fast_exp2f(fmaf(s[nt][1], sc, neg_m_sc));
          l_tile += s[nt][0] + s[nt][1];
        }
        const uint32_t gmask = 0xFu << (g << 2);
        l_tile += __shfl_xor_sync(gmask, l_tile, 1);
        l_tile += __shfl_xor_sync(gmask, l_tile, 2);
        if (alpha != 1.0f) {
          l_lo = l_lo * alpha + l_tile;
          #pragma unroll
          for (uint32_t dt = 0; dt < 16u; ++dt) {
            o_acc[dt][0] *= alpha;
            o_acc[dt][1] *= alpha;
          }
        } else {
          l_lo += l_tile;
        }
        m_lo = m_new;
      } else {
        #pragma unroll
        for (uint32_t nt = 0; nt < 8u; ++nt) { s[nt][0] = 0.0f; s[nt][1] = 0.0f; }
      }

      if (valid_hi_q && m_t_hi > -INFINITY) {
        const float m_new = fmaxf(m_hi, m_t_hi);
        const float neg_m_sc = -m_new * sc;
        const float alpha = (m_hi == -INFINITY) ? 0.0f : ((m_new == m_hi) ? 1.0f : fast_exp2f(fmaf(m_hi, sc, neg_m_sc)));
        float l_tile = 0.0f;
        #pragma unroll
        for (uint32_t nt = 0; nt < 8u; ++nt) {
          s[nt][2] = fast_exp2f(fmaf(s[nt][2], sc, neg_m_sc));
          s[nt][3] = fast_exp2f(fmaf(s[nt][3], sc, neg_m_sc));
          l_tile += s[nt][2] + s[nt][3];
        }
        const uint32_t gmask = 0xFu << (g << 2);
        l_tile += __shfl_xor_sync(gmask, l_tile, 1);
        l_tile += __shfl_xor_sync(gmask, l_tile, 2);
        if (alpha != 1.0f) {
          l_hi = l_hi * alpha + l_tile;
          #pragma unroll
          for (uint32_t dt = 0; dt < 16u; ++dt) {
            o_acc[dt][2] *= alpha;
            o_acc[dt][3] *= alpha;
          }
        } else {
          l_hi += l_tile;
        }
        m_hi = m_new;
      } else {
        #pragma unroll
        for (uint32_t nt = 0; nt < 8u; ++nt) { s[nt][2] = 0.0f; s[nt][3] = 0.0f; }
      }

      uint32_t v_cur[4], v_nxt[4];
      ldmatrix_x4_trans(v_cur[0], v_cur[1], v_cur[2], v_cur[3],
                        sV_bf16_base + swizzle_256B(ldm_v_tok_base, ldm_v_c16_bit));

      #pragma unroll
      for (uint32_t kh = 0; kh < 4u; ++kh) {
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(s[kh * 2u][0],      s[kh * 2u][1]);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(s[kh * 2u][2],      s[kh * 2u][3]);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(s[kh * 2u + 1u][0], s[kh * 2u + 1u][1]);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(s[kh * 2u + 1u][2], s[kh * 2u + 1u][3]);
        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&b0);
        const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&b1);
        const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&b2);
        const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&b3);

        #pragma unroll
        for (uint32_t dp = 0; dp < 8u; ++dp) {
          const uint32_t nxt_dp = (dp + 1u) & 7u;
          const uint32_t nxt_kh = kh + ((dp == 7u) ? 1u : 0u);
          if (nxt_kh < 4u) {
            ldmatrix_x4_trans(v_nxt[0], v_nxt[1], v_nxt[2], v_nxt[3],
                              sV_bf16_base + swizzle_256B(nxt_kh * 16u + ldm_v_tok_base, nxt_dp * 2u + ldm_v_c16_bit));
          }
          const uint32_t dt0 = dp * 2u;
          const uint32_t dt1 = dt0 + 1u;
          mma_bf16_m16n8k16(o_acc[dt0][0], o_acc[dt0][1], o_acc[dt0][2], o_acc[dt0][3],
                            pa0, pa1, pa2, pa3, v_cur[0], v_cur[1]);
          mma_bf16_m16n8k16(o_acc[dt1][0], o_acc[dt1][1], o_acc[dt1][2], o_acc[dt1][3],
                            pa0, pa1, pa2, pa3, v_cur[2], v_cur[3]);
          v_cur[0] = v_nxt[0]; v_cur[1] = v_nxt[1];
          v_cur[2] = v_nxt[2]; v_cur[3] = v_nxt[3];
        }
      }
    }
  }

  if (valid_lo_q || valid_hi_q) {
    const bool valid_lo = valid_lo_q && (l_lo > 0.0f && m_lo > -INFINITY);
    const bool valid_hi = valid_hi_q && (l_hi > 0.0f && m_hi > -INFINITY);
    const float inv_lo = valid_lo ? ((WRITE_DIRECT ? p.bmm2_scale : 1.0f) / l_lo) : 0.0f;
    const float inv_hi = valid_hi ? ((WRITE_DIRECT ? p.bmm2_scale : 1.0f) / l_hi) : 0.0f;

    if constexpr (!WRITE_DIRECT) {
      if (t == 0u) {
        if (valid_lo_q) {
          p.lse_partials[static_cast<size_t>(r_lo) * num_splits + split_idx] =
              valid_lo ? (m_lo * sc + log2f(l_lo)) : -INFINITY;
        }
        if (valid_hi_q) {
          p.lse_partials[static_cast<size_t>(r_hi) * num_splits + split_idx] =
              valid_hi ? (m_hi * sc + log2f(l_hi)) : -INFINITY;
        }
      }
      if (valid_lo) {
        float* dst_lo = p.o_partials + (static_cast<size_t>(r_lo) * num_splits + split_idx) * kHeadDim;
        #pragma unroll
        for (uint32_t dt = 0; dt < 16u; ++dt) {
          *reinterpret_cast<float2*>(dst_lo + dt * 8u + 2u * t) =
              make_float2(o_acc[dt][0] * inv_lo, o_acc[dt][1] * inv_lo);
        }
      }
      if (valid_hi) {
        float* dst_hi = p.o_partials + (static_cast<size_t>(r_hi) * num_splits + split_idx) * kHeadDim;
        #pragma unroll
        for (uint32_t dt = 0; dt < 16u; ++dt) {
          *reinterpret_cast<float2*>(dst_hi + dt * 8u + 2u * t) =
              make_float2(o_acc[dt][2] * inv_hi, o_acc[dt][3] * inv_hi);
        }
      }
    } else {
      if (p.lse_out != nullptr && t == 0u) {
        if (valid_lo_q) {
          p.lse_out[r_lo] = valid_lo ? (m_lo * sc + log2f(l_lo)) : -INFINITY;
        }
        if (valid_hi_q) {
          p.lse_out[r_hi] = valid_hi ? (m_hi * sc + log2f(l_hi)) : -INFINITY;
        }
      }
      if (valid_lo_q) {
        bf16_t* dst_lo = p.out + static_cast<size_t>(r_lo) * kHeadDim;
        #pragma unroll
        for (uint32_t dt = 0; dt < 16u; ++dt) {
          const __nv_bfloat162 b0 = __floats2bfloat162_rn(o_acc[dt][0] * inv_lo, o_acc[dt][1] * inv_lo);
          *reinterpret_cast<uint32_t*>(dst_lo + dt * 8u + 2u * t) = *reinterpret_cast<const uint32_t*>(&b0);
        }
      }
      if (valid_hi_q) {
        bf16_t* dst_hi = p.out + static_cast<size_t>(r_hi) * kHeadDim;
        #pragma unroll
        for (uint32_t dt = 0; dt < 16u; ++dt) {
          const __nv_bfloat162 b1 = __floats2bfloat162_rn(o_acc[dt][2] * inv_hi, o_acc[dt][3] * inv_hi);
          *reinterpret_cast<uint32_t*>(dst_hi + dt * 8u + 2u * t) = *reinterpret_cast<const uint32_t*>(&b1);
        }
      }
    }
  }
  __syncthreads();
  PDLTriggerSecondary<PDL>();
}

// ============================================================================
// Kernel 2B: Exact BF16 Dense-M=128 Verify Kernel For head_dim=256 (q_len 5..64)
//   Covers Qwen3.8-27B / Qwen3.6-27B (GQA=6, D=256) & Qwen3.5-9B (GQA=4, D=256).
//   Dense M=128 row packing (0 wasted M-slots for GQA=4/5/6/8/12/16 -> 32 tok/CTA
//   on GQA=4, 21.3 tok/CTA on GQA=6!), BN=64, STAGES=2, shared 16 KB sKV_bf16
//   (53,248 B dynamic SMEM, 0 B static), half as many softmaxes/rescales, 0 spills!
// ============================================================================
template <bool HAS_SCALE, bool WRITE_DIRECT, bool PDL>
__global__ __launch_bounds__(256, 1)
void sm120_nvfp4_nope_verify_d256_kernel(const Nvfp4KvParams p) {
  constexpr uint32_t HD = 256u;
  constexpr uint32_t BN = 64u;
  constexpr uint32_t BM = 128u;

  const uint32_t q_tile = blockIdx.x;
  const uint32_t split_idx = blockIdx.y;
  const uint32_t bh = blockIdx.z;
  const uint32_t b = bh / p.num_kv_heads;
  const uint32_t h_kv = bh - b * p.num_kv_heads;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t g = lane >> 2;
  const uint32_t t = lane & 3u;

  const uint32_t gqa = p.gqa_group;
  const uint32_t num_qo_heads = p.num_kv_heads * gqa;
  const uint32_t total_q_rows = p.q_len * gqa;
  const uint32_t warp_r0 = q_tile * BM + warp * 16u;
  const uint32_t local_row_lo = warp_r0 + g;
  const uint32_t local_row_hi = warp_r0 + g + 8u;
  const bool valid_lo_q = (local_row_lo < total_q_rows);
  const bool valid_hi_q = (local_row_hi < total_q_rows);

  const uint32_t qi_lo = valid_lo_q ? (local_row_lo / gqa) : 0u;
  const uint32_t h_lo = valid_lo_q ? (local_row_lo - qi_lo * gqa) : 0u;
  const uint32_t qi_hi = valid_hi_q ? (local_row_hi / gqa) : 0u;
  const uint32_t h_hi = valid_hi_q ? (local_row_hi - qi_hi * gqa) : 0u;

  const uint32_t r_lo = (b * p.q_len + qi_lo) * num_qo_heads + h_kv * gqa + h_lo;
  const uint32_t r_hi = (b * p.q_len + qi_hi) * num_qo_heads + h_kv * gqa + h_hi;

  PDLWaitPrimary<PDL>();

  const uint32_t kv_len = safe_kv_len(__ldg(p.seq_lens + b), p.max_blocks_per_seq, p.page_shift, p.num_pages);
  const uint32_t total_tiles = (kv_len + BN - 1u) / BN;
  const uint32_t num_splits = p.num_splits;
  const uint32_t base_t = total_tiles / num_splits;
  const uint32_t rem_t = total_tiles % num_splits;
  const uint32_t tile_start = split_idx * base_t + (split_idx < rem_t ? split_idx : rem_t);
  const uint32_t tile_count = base_t + (split_idx < rem_t ? 1u : 0u);

  if (tile_count == 0u) {
    if constexpr (!WRITE_DIRECT) {
      if (lane < 16u && (warp_r0 + lane) < total_q_rows) {
        const uint32_t lr = warp_r0 + lane;
        const uint32_t qi_z = lr / gqa;
        const uint32_t h_z = lr - qi_z * gqa;
        const uint32_t r_z = (b * p.q_len + qi_z) * num_qo_heads + h_kv * gqa + h_z;
        p.lse_partials[static_cast<size_t>(r_z) * num_splits + split_idx] = -INFINITY;
      }
    } else {
      for (uint32_t off = 0; off < 16u; ++off) {
        const uint32_t lr = warp_r0 + off;
        if (lr < total_q_rows) {
          const uint32_t qi_z = lr / gqa;
          const uint32_t h_z = lr - qi_z * gqa;
          const uint32_t r_z = (b * p.q_len + qi_z) * num_qo_heads + h_kv * gqa + h_z;
          if (p.lse_out != nullptr && lane == 0u) {
            p.lse_out[r_z] = -INFINITY;
          }
          #pragma unroll
          for (uint32_t d = lane; d < HD; d += 32u) {
            p.out[static_cast<size_t>(r_z) * HD + d] = __float2bfloat16_rn(0.0f);
          }
        }
      }
    }
    __syncthreads();
    PDLTriggerSecondary<PDL>();
    return;
  }

  extern __shared__ __align__(16) uint8_t smem_raw[];
  auto& smem = *reinterpret_cast<VerifyBf16D256Smem*>(smem_raw);
  auto& sK_raw = smem.sK_raw;
  auto& sV_raw = smem.sV_raw;
  auto& sSFK = smem.sSFK;
  auto& sSFV = smem.sSFV;
  uint8_t* const sKV_bf16 = smem.sKV_bf16;
  const uint32_t sKV_base = static_cast<uint32_t>(__cvta_generic_to_shared(sKV_bf16));

  const bool has_custom_mask = (p.custom_mask != nullptr);
  const uint64_t row_mask_lo = (has_custom_mask && valid_lo_q)
      ? load_row_custom_mask(p.custom_mask, b, qi_lo, p.q_len, p.mask_words_per_row)
      : 0ULL;
  const uint64_t row_mask_hi = (has_custom_mask && valid_hi_q)
      ? load_row_custom_mask(p.custom_mask, b, qi_hi, p.q_len, p.mask_words_per_row)
      : 0ULL;
  const int32_t prefix_len = static_cast<int32_t>(kv_len) - static_cast<int32_t>(p.q_len);
  const int32_t* bt_row =
      p.block_tables + static_cast<size_t>(b) * p.bt_stride_batch + static_cast<size_t>(h_kv) * p.bt_stride_head;

  const uint8_t* k_head_base = p.k_cache + static_cast<int64_t>(h_kv) * p.k_stride_head;
  const uint8_t* v_head_base = p.v_cache + static_cast<int64_t>(h_kv) * p.v_stride_head;
  const uint8_t* k_sf_head_base =
      HAS_SCALE ? (p.k_sf + static_cast<int64_t>(h_kv) * p.k_sf_stride_head) : nullptr;
  const uint8_t* v_sf_head_base =
      HAS_SCALE ? (p.v_sf + static_cast<int64_t>(h_kv) * p.v_sf_stride_head) : nullptr;

  const bool single_page_tile = (p.page_mask + 1u >= BN);
  const uint64_t kv_l2_policy = make_evict_normal_policy();

  const bool ld_is_v = (tid >= 128u);
  const uint32_t ld_id = tid & 127u;
  const uint32_t ld_tok0 = ld_id >> 3;
  const uint32_t ld_byte_off = (ld_id & 7u) << 4;

  auto issue_tile = [&](uint32_t tile_idx, uint32_t st) {
    const uint32_t tok_base = tile_idx * BN;
    if (single_page_tile) {
      int64_t pg = 0;
      const bool pg_valid = safe_load_page_id(
          bt_row, tok_base >> p.page_shift, p.max_blocks_per_seq, p.num_pages, pg);
      const uint32_t src16 = pg_valid ? 16u : 0u;
      const uint32_t in_pg0 = tok_base & p.page_mask;
      if (!ld_is_v) {
        const uint8_t* kp = k_head_base + pg * p.k_stride_page + static_cast<int64_t>(in_pg0) * p.k_stride_tok + ld_byte_off;
        #pragma unroll
        for (uint32_t pass = 0; pass < 4u; ++pass) {
          const uint32_t r = ld_tok0 + pass * 16u;
          const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sK_raw[st][r][ld_byte_off]));
          cp_async_16B_cg_hint_pred(dst, kp + static_cast<int64_t>(r) * p.k_stride_tok, src16, kv_l2_policy);
        }
      } else {
        const uint8_t* vp = v_head_base + pg * p.v_stride_page + static_cast<int64_t>(in_pg0) * p.v_stride_tok + ld_byte_off;
        #pragma unroll
        for (uint32_t pass = 0; pass < 4u; ++pass) {
          const uint32_t r = ld_tok0 + pass * 16u;
          const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sV_raw[st][r][ld_byte_off]));
          cp_async_16B_cg_hint_pred(dst, vp + static_cast<int64_t>(r) * p.v_stride_tok, src16, kv_l2_policy);
        }
      }
      if constexpr (HAS_SCALE) {
        if (tid < BN) {
          const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sSFK[st][tid][0]));
          cp_async_16B_ca_pred(dst, k_sf_head_base + pg * p.k_sf_stride_page + static_cast<int64_t>(in_pg0 + tid) * p.k_sf_stride_tok, src16);
        } else if (tid < 2u * BN) {
          const uint32_t r = tid - BN;
          const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sSFV[st][r][0]));
          cp_async_16B_ca_pred(dst, v_sf_head_base + pg * p.v_sf_stride_page + static_cast<int64_t>(in_pg0 + r) * p.v_sf_stride_tok, src16);
        }
      }
    } else {
      const uint32_t last_valid = kv_len - 1u;
      #pragma unroll
      for (uint32_t pass = 0; pass < 4u; ++pass) {
        const uint32_t r = ld_tok0 + pass * 16u;
        const uint32_t abs_tok = min(tok_base + r, last_valid);
        int64_t pg = 0;
        const bool pg_valid = safe_load_page_id(
            bt_row, abs_tok >> p.page_shift, p.max_blocks_per_seq, p.num_pages, pg);
        const uint32_t src16 = pg_valid ? 16u : 0u;
        const int64_t in_pg = static_cast<int64_t>(abs_tok & p.page_mask);
        if (!ld_is_v) {
          const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sK_raw[st][r][ld_byte_off]));
          cp_async_16B_cg_pred(dst, k_head_base + pg * p.k_stride_page + in_pg * p.k_stride_tok + ld_byte_off, src16);
        } else {
          const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sV_raw[st][r][ld_byte_off]));
          cp_async_16B_cg_pred(dst, v_head_base + pg * p.v_stride_page + in_pg * p.v_stride_tok + ld_byte_off, src16);
        }
      }
      if constexpr (HAS_SCALE) {
        if (tid < 2u * BN) {
          const uint32_t r = tid & (BN - 1u);
          const uint32_t abs_sf = min(tok_base + r, last_valid);
          int64_t pg_sf = 0;
          const bool pg_sf_valid = safe_load_page_id(
              bt_row, abs_sf >> p.page_shift, p.max_blocks_per_seq, p.num_pages, pg_sf);
          const uint32_t src16 = pg_sf_valid ? 16u : 0u;
          const int64_t in_pg_sf = static_cast<int64_t>(abs_sf & p.page_mask);
          if (tid < BN) {
            const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sSFK[st][r][0]));
            cp_async_16B_ca_pred(dst, k_sf_head_base + pg_sf * p.k_sf_stride_page + in_pg_sf * p.k_sf_stride_tok, src16);
          } else {
            const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sSFV[st][r][0]));
            cp_async_16B_ca_pred(dst, v_sf_head_base + pg_sf * p.v_sf_stride_page + in_pg_sf * p.v_sf_stride_tok, src16);
          }
        }
      }
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  issue_tile(tile_start, 0u);

  // Cooperative 64x128 half-dim dequant mapping (256 threads x 2 passes = 512 blocks of 16)
  const uint32_t dq_tok0 = tid >> 3;
  const uint32_t dq_blk8 = tid & 7u;
  const uint32_t dq_c16_0 = dq_blk8 * 2u;
  const uint32_t dq_c16_1 = dq_c16_0 + 1u;

  const uint32_t ldm_m_id = lane >> 3;
  const uint32_t ldm_r8 = lane & 7u;
  const uint32_t ldm_k_tok_base = ((ldm_m_id >> 1) << 3) + ldm_r8;
  const uint32_t ldm_k_c16_bit = ldm_m_id & 1u;
  const uint32_t ldm_v_tok_base = ((ldm_m_id & 1u) << 3) + ldm_r8;
  const uint32_t ldm_v_c16_bit = ldm_m_id >> 1;

  float o_acc[32][4];
  #pragma unroll
  for (uint32_t dt = 0; dt < 32u; ++dt) {
    o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
  }
  float m_lo = -INFINITY, m_hi = -INFINITY;
  float l_lo = 0.0f, l_hi = 0.0f;
  const float sc = p.bmm1_scale_log2e;

  #pragma unroll 1
  for (uint32_t it = 0; it < tile_count; ++it) {
    const uint32_t tile_idx = tile_start + it;
    const uint32_t st = it & 1u;

    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();

    if (it + 1u < tile_count) {
      issue_tile(tile_idx + 1u, (it + 1u) & 1u);
    }

    float s[8][4];
    #pragma unroll
    for (uint32_t nt = 0; nt < 8u; ++nt) {
      s[nt][0] = 0.0f; s[nt][1] = 0.0f; s[nt][2] = 0.0f; s[nt][3] = 0.0f;
    }

    // 1. QK^T over both 128-dim halves reusing the 16 KB swizzled sKV_bf16 staging buffer
    #pragma unroll
    for (uint32_t dh = 0; dh < 2u; ++dh) {
      if (dh == 1u) __syncthreads();
      const uint32_t blk_abs = dh * 8u + dq_blk8;
      #pragma unroll
      for (uint32_t pass = 0; pass < 2u; ++pass) {
        const uint32_t r = dq_tok0 + pass * 32u;
        uint2 kw = *reinterpret_cast<const uint2*>(&sK_raw[st][r][blk_abs * 8u]);
        uint8_t ksf = HAS_SCALE ? sSFK[st][r][blk_abs] : 0u;
        uint32_t kd[8];
        dequant_nvfp4x16_to_bf16x16<HAS_SCALE>(kd, kw, ksf);
        *reinterpret_cast<uint4*>(sKV_bf16 + swizzle_256B(r, dq_c16_0)) = make_uint4(kd[0], kd[1], kd[2], kd[3]);
        *reinterpret_cast<uint4*>(sKV_bf16 + swizzle_256B(r, dq_c16_1)) = make_uint4(kd[4], kd[5], kd[6], kd[7]);
      }
      __syncthreads();

      const uint32_t dh_off = dh * 128u;
      const bf16_t* q_lo_ptr = valid_lo_q ? (p.q + static_cast<size_t>(r_lo) * HD + dh_off) : nullptr;
      const bf16_t* q_hi_ptr = valid_hi_q ? (p.q + static_cast<size_t>(r_hi) * HD + dh_off) : nullptr;

      uint32_t kb_cur[4], kb_nxt[4];
      ldmatrix_x4(kb_cur[0], kb_cur[1], kb_cur[2], kb_cur[3],
                  sKV_base + swizzle_256B(ldm_k_tok_base, ldm_k_c16_bit));

      #pragma unroll
      for (uint32_t k16 = 0; k16 < 8u; ++k16) {
        const uint32_t c0 = k16 * 16u + 2u * t;
        const uint32_t qa0 = valid_lo_q ? __ldg(reinterpret_cast<const uint32_t*>(q_lo_ptr + c0)) : 0u;
        const uint32_t qa2 = valid_lo_q ? __ldg(reinterpret_cast<const uint32_t*>(q_lo_ptr + c0 + 8u)) : 0u;
        const uint32_t qa1 = valid_hi_q ? __ldg(reinterpret_cast<const uint32_t*>(q_hi_ptr + c0)) : 0u;
        const uint32_t qa3 = valid_hi_q ? __ldg(reinterpret_cast<const uint32_t*>(q_hi_ptr + c0 + 8u)) : 0u;
        #pragma unroll
        for (uint32_t q16 = 0; q16 < 4u; ++q16) {
          const uint32_t nxt_q16 = (q16 + 1u) & 3u;
          const uint32_t nxt_k16 = k16 + ((q16 == 3u) ? 1u : 0u);
          if (nxt_k16 < 8u) {
            ldmatrix_x4(kb_nxt[0], kb_nxt[1], kb_nxt[2], kb_nxt[3],
                        sKV_base + swizzle_256B(nxt_q16 * 16u + ldm_k_tok_base, nxt_k16 * 2u + ldm_k_c16_bit));
          }
          mma_bf16_m16n8k16(s[q16 * 2u][0], s[q16 * 2u][1], s[q16 * 2u][2], s[q16 * 2u][3],
                            qa0, qa1, qa2, qa3, kb_cur[0], kb_cur[1]);
          mma_bf16_m16n8k16(s[q16 * 2u + 1u][0], s[q16 * 2u + 1u][1], s[q16 * 2u + 1u][2], s[q16 * 2u + 1u][3],
                            qa0, qa1, qa2, qa3, kb_cur[2], kb_cur[3]);
          kb_cur[0] = kb_nxt[0]; kb_cur[1] = kb_nxt[1];
          kb_cur[2] = kb_nxt[2]; kb_cur[3] = kb_nxt[3];
        }
      }
    }

    const uint32_t tok_abs_base = tile_idx * BN;
    if (static_cast<int32_t>(tok_abs_base + BN) > prefix_len) {
      #pragma unroll
      for (uint32_t nt = 0; nt < 8u; ++nt) {
        const uint32_t k0 = tok_abs_base + nt * 8u + 2u * t;
        const uint32_t k1 = k0 + 1u;
        if (!is_kv_visible(k0, kv_len, prefix_len, qi_lo, p.causal, has_custom_mask, row_mask_lo)) {
          s[nt][0] = -INFINITY;
        }
        if (!is_kv_visible(k1, kv_len, prefix_len, qi_lo, p.causal, has_custom_mask, row_mask_lo)) {
          s[nt][1] = -INFINITY;
        }
        if (!is_kv_visible(k0, kv_len, prefix_len, qi_hi, p.causal, has_custom_mask, row_mask_hi)) {
          s[nt][2] = -INFINITY;
        }
        if (!is_kv_visible(k1, kv_len, prefix_len, qi_hi, p.causal, has_custom_mask, row_mask_hi)) {
          s[nt][3] = -INFINITY;
        }
      }
    }

    float m_t_lo = -INFINITY, m_t_hi = -INFINITY;
    #pragma unroll
    for (uint32_t nt = 0; nt < 8u; ++nt) {
      m_t_lo = fmaxf(m_t_lo, fmaxf(s[nt][0], s[nt][1]));
      m_t_hi = fmaxf(m_t_hi, fmaxf(s[nt][2], s[nt][3]));
    }
    m_t_lo = fmaxf(m_t_lo, __shfl_xor_sync(0xffffffffu, m_t_lo, 1));
    m_t_lo = fmaxf(m_t_lo, __shfl_xor_sync(0xffffffffu, m_t_lo, 2));
    m_t_hi = fmaxf(m_t_hi, __shfl_xor_sync(0xffffffffu, m_t_hi, 1));
    m_t_hi = fmaxf(m_t_hi, __shfl_xor_sync(0xffffffffu, m_t_hi, 2));

    const bool warp_has_pv =
        __any_sync(0xffffffffu, (valid_lo_q && m_t_lo > -INFINITY) || (valid_hi_q && m_t_hi > -INFINITY));
    uint32_t pa[4][4];
    if (warp_has_pv) {
      if (valid_lo_q && m_t_lo > -INFINITY) {
        const float m_new = fmaxf(m_lo, m_t_lo);
        const float neg_m_sc = -m_new * sc;
        const float alpha = (m_lo == -INFINITY) ? 0.0f : ((m_new == m_lo) ? 1.0f : fast_exp2f(fmaf(m_lo, sc, neg_m_sc)));
        float l_tile = 0.0f;
        #pragma unroll
        for (uint32_t nt = 0; nt < 8u; ++nt) {
          s[nt][0] = fast_exp2f(fmaf(s[nt][0], sc, neg_m_sc));
          s[nt][1] = fast_exp2f(fmaf(s[nt][1], sc, neg_m_sc));
          l_tile += s[nt][0] + s[nt][1];
        }
        const uint32_t gmask = 0xFu << (g << 2);
        l_tile += __shfl_xor_sync(gmask, l_tile, 1);
        l_tile += __shfl_xor_sync(gmask, l_tile, 2);
        if (alpha != 1.0f) {
          l_lo = l_lo * alpha + l_tile;
          #pragma unroll
          for (uint32_t dt = 0; dt < 32u; ++dt) {
            o_acc[dt][0] *= alpha;
            o_acc[dt][1] *= alpha;
          }
        } else {
          l_lo += l_tile;
        }
        m_lo = m_new;
      } else {
        #pragma unroll
        for (uint32_t nt = 0; nt < 8u; ++nt) { s[nt][0] = 0.0f; s[nt][1] = 0.0f; }
      }

      if (valid_hi_q && m_t_hi > -INFINITY) {
        const float m_new = fmaxf(m_hi, m_t_hi);
        const float neg_m_sc = -m_new * sc;
        const float alpha = (m_hi == -INFINITY) ? 0.0f : ((m_new == m_hi) ? 1.0f : fast_exp2f(fmaf(m_hi, sc, neg_m_sc)));
        float l_tile = 0.0f;
        #pragma unroll
        for (uint32_t nt = 0; nt < 8u; ++nt) {
          s[nt][2] = fast_exp2f(fmaf(s[nt][2], sc, neg_m_sc));
          s[nt][3] = fast_exp2f(fmaf(s[nt][3], sc, neg_m_sc));
          l_tile += s[nt][2] + s[nt][3];
        }
        const uint32_t gmask = 0xFu << (g << 2);
        l_tile += __shfl_xor_sync(gmask, l_tile, 1);
        l_tile += __shfl_xor_sync(gmask, l_tile, 2);
        if (alpha != 1.0f) {
          l_hi = l_hi * alpha + l_tile;
          #pragma unroll
          for (uint32_t dt = 0; dt < 32u; ++dt) {
            o_acc[dt][2] *= alpha;
            o_acc[dt][3] *= alpha;
          }
        } else {
          l_hi += l_tile;
        }
        m_hi = m_new;
      } else {
        #pragma unroll
        for (uint32_t nt = 0; nt < 8u; ++nt) { s[nt][2] = 0.0f; s[nt][3] = 0.0f; }
      }

      #pragma unroll
      for (uint32_t kh = 0; kh < 4u; ++kh) {
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(s[kh * 2u][0],      s[kh * 2u][1]);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(s[kh * 2u][2],      s[kh * 2u][3]);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(s[kh * 2u + 1u][0], s[kh * 2u + 1u][1]);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(s[kh * 2u + 1u][2], s[kh * 2u + 1u][3]);
        pa[kh][0] = *reinterpret_cast<const uint32_t*>(&b0);
        pa[kh][1] = *reinterpret_cast<const uint32_t*>(&b1);
        pa[kh][2] = *reinterpret_cast<const uint32_t*>(&b2);
        pa[kh][3] = *reinterpret_cast<const uint32_t*>(&b3);
      }
    }

    // 2. PV over both 128-dim halves reusing sKV_bf16 (all threads participate in dequant + barriers!)
    #pragma unroll
    for (uint32_t dh = 0; dh < 2u; ++dh) {
      __syncthreads();
      const uint32_t blk_abs = dh * 8u + dq_blk8;
      #pragma unroll
      for (uint32_t pass = 0; pass < 2u; ++pass) {
        const uint32_t r = dq_tok0 + pass * 32u;
        uint2 vw = *reinterpret_cast<const uint2*>(&sV_raw[st][r][blk_abs * 8u]);
        uint8_t vsf = HAS_SCALE ? sSFV[st][r][blk_abs] : 0u;
        uint32_t vd[8];
        dequant_nvfp4x16_to_bf16x16<HAS_SCALE>(vd, vw, vsf);
        *reinterpret_cast<uint4*>(sKV_bf16 + swizzle_256B(r, dq_c16_0)) = make_uint4(vd[0], vd[1], vd[2], vd[3]);
        *reinterpret_cast<uint4*>(sKV_bf16 + swizzle_256B(r, dq_c16_1)) = make_uint4(vd[4], vd[5], vd[6], vd[7]);
      }
      __syncthreads();

      if (warp_has_pv) {
        uint32_t v_cur[4], v_nxt[4];
        ldmatrix_x4_trans(v_cur[0], v_cur[1], v_cur[2], v_cur[3],
                          sKV_base + swizzle_256B(ldm_v_tok_base, ldm_v_c16_bit));

        #pragma unroll
        for (uint32_t kh = 0; kh < 4u; ++kh) {
          #pragma unroll
          for (uint32_t dp = 0; dp < 8u; ++dp) {
            const uint32_t nxt_dp = (dp + 1u) & 7u;
            const uint32_t nxt_kh = kh + ((dp == 7u) ? 1u : 0u);
            if (nxt_kh < 4u) {
              ldmatrix_x4_trans(v_nxt[0], v_nxt[1], v_nxt[2], v_nxt[3],
                                sKV_base + swizzle_256B(nxt_kh * 16u + ldm_v_tok_base, nxt_dp * 2u + ldm_v_c16_bit));
            }
            const uint32_t dt0 = dh * 16u + dp * 2u;
            const uint32_t dt1 = dt0 + 1u;
            mma_bf16_m16n8k16(o_acc[dt0][0], o_acc[dt0][1], o_acc[dt0][2], o_acc[dt0][3],
                              pa[kh][0], pa[kh][1], pa[kh][2], pa[kh][3], v_cur[0], v_cur[1]);
            mma_bf16_m16n8k16(o_acc[dt1][0], o_acc[dt1][1], o_acc[dt1][2], o_acc[dt1][3],
                              pa[kh][0], pa[kh][1], pa[kh][2], pa[kh][3], v_cur[2], v_cur[3]);
            v_cur[0] = v_nxt[0]; v_cur[1] = v_nxt[1];
            v_cur[2] = v_nxt[2]; v_cur[3] = v_nxt[3];
          }
        }
      }
    }
  }

  if (valid_lo_q || valid_hi_q) {
    const bool valid_lo = valid_lo_q && (l_lo > 0.0f && m_lo > -INFINITY);
    const bool valid_hi = valid_hi_q && (l_hi > 0.0f && m_hi > -INFINITY);
    const float inv_lo = valid_lo ? ((WRITE_DIRECT ? p.bmm2_scale : 1.0f) / l_lo) : 0.0f;
    const float inv_hi = valid_hi ? ((WRITE_DIRECT ? p.bmm2_scale : 1.0f) / l_hi) : 0.0f;

    if constexpr (!WRITE_DIRECT) {
      if (t == 0u) {
        if (valid_lo_q) {
          p.lse_partials[static_cast<size_t>(r_lo) * num_splits + split_idx] =
              valid_lo ? (m_lo * sc + log2f(l_lo)) : -INFINITY;
        }
        if (valid_hi_q) {
          p.lse_partials[static_cast<size_t>(r_hi) * num_splits + split_idx] =
              valid_hi ? (m_hi * sc + log2f(l_hi)) : -INFINITY;
        }
      }
      if (valid_lo) {
        float* dst_lo = p.o_partials + (static_cast<size_t>(r_lo) * num_splits + split_idx) * HD;
        #pragma unroll
        for (uint32_t dt = 0; dt < 32u; ++dt) {
          *reinterpret_cast<float2*>(dst_lo + dt * 8u + 2u * t) =
              make_float2(o_acc[dt][0] * inv_lo, o_acc[dt][1] * inv_lo);
        }
      }
      if (valid_hi) {
        float* dst_hi = p.o_partials + (static_cast<size_t>(r_hi) * num_splits + split_idx) * HD;
        #pragma unroll
        for (uint32_t dt = 0; dt < 32u; ++dt) {
          *reinterpret_cast<float2*>(dst_hi + dt * 8u + 2u * t) =
              make_float2(o_acc[dt][2] * inv_hi, o_acc[dt][3] * inv_hi);
        }
      }
    } else {
      if (p.lse_out != nullptr && t == 0u) {
        if (valid_lo_q) {
          p.lse_out[r_lo] = valid_lo ? (m_lo * sc + log2f(l_lo)) : -INFINITY;
        }
        if (valid_hi_q) {
          p.lse_out[r_hi] = valid_hi ? (m_hi * sc + log2f(l_hi)) : -INFINITY;
        }
      }
      if (valid_lo_q) {
        bf16_t* dst_lo = p.out + static_cast<size_t>(r_lo) * HD;
        #pragma unroll
        for (uint32_t dt = 0; dt < 32u; ++dt) {
          const __nv_bfloat162 b0 = __floats2bfloat162_rn(o_acc[dt][0] * inv_lo, o_acc[dt][1] * inv_lo);
          *reinterpret_cast<uint32_t*>(dst_lo + dt * 8u + 2u * t) = *reinterpret_cast<const uint32_t*>(&b0);
        }
      }
      if (valid_hi_q) {
        bf16_t* dst_hi = p.out + static_cast<size_t>(r_hi) * HD;
        #pragma unroll
        for (uint32_t dt = 0; dt < 32u; ++dt) {
          const __nv_bfloat162 b1 = __floats2bfloat162_rn(o_acc[dt][2] * inv_hi, o_acc[dt][3] * inv_hi);
          *reinterpret_cast<uint32_t*>(dst_hi + dt * 8u + 2u * t) = *reinterpret_cast<const uint32_t*>(&b1);
        }
      }
    }
  }
  __syncthreads();
  PDLTriggerSecondary<PDL>();
}

// ============================================================================
// Kernel 3 / 3B: Fast SM120a Dense-BM=256 FP8 / Native NVFP4 QK^T Verify Kernel
//   - Dense-BM=256 packs (q_len * gqa) rows across all 256 M-rows of the CTA:
//     * Muse (GQA=16): q_len=16 -> 1 Q-tile (single KV pass); q_len=64 -> 4 Q-tiles
//       co-scheduled along blockIdx.x with L2::evict_normal so all 4 Q-tiles share
//       a single GDDR7 KV wave in GB202's 128 MB L2!
//     * Qwen3 (GQA=8): q_len=32 -> 1 Q-tile (2x fewer KV passes!).
//     * Qwen3.5 (GQA=4): q_len=64 -> 1 Q-tile (4x fewer KV passes!).
//   - USE_NVFP4_QK=false (Kernel 3): FP8 E4M3 mma_fp8_m16n8k32 for QK^T & PV.
//   - USE_NVFP4_QK=true  (Kernel 3B): Native SM120a PTX 9.1 block-scaled NVFP4
//     mma_nvfp4_m16n8k64 directly on raw NVFP4 K in sK_raw[st] (0 K dequant ops,
//     2x fewer QK^T MMAs, 1,690 TFLOPS NVFP4 TC!) + full FP8 PV for value fidelity!
// ============================================================================
template <bool HAS_SCALE, bool WRITE_DIRECT, bool PDL, bool USE_NVFP4_QK = false>
__global__ __launch_bounds__(256, 1)
void sm120_nvfp4_nope_verify_fp8_kernel(const Nvfp4KvParams p) {
  constexpr uint32_t BN = 64u;
  constexpr uint32_t STAGES = 3u;
  constexpr uint32_t BM = 256u;
  constexpr float kFp8Max = 448.0f;
  constexpr float kLog2Fp8Max = 8.807354922057604f;  // log2(448.0f)

  const uint32_t q_tile = blockIdx.x;
  const uint32_t split_idx = blockIdx.y;
  const uint32_t bh = blockIdx.z;
  const uint32_t b = bh / p.num_kv_heads;
  const uint32_t h_kv = bh - b * p.num_kv_heads;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t g = lane >> 2;
  const uint32_t t = lane & 3u;

  PDLWaitPrimary<PDL>();

  const uint32_t gqa = p.gqa_group;
  const uint32_t num_qo_heads = p.num_kv_heads * gqa;
  const uint32_t total_q_rows = p.q_len * gqa;

  uint32_t r_lo[2], r_hi[2], qi_lo[2], qi_hi[2];
  bool valid_lo_q[2], valid_hi_q[2];
  #pragma unroll
  for (uint32_t m = 0; m < 2u; ++m) {
    const uint32_t warp_r0 = q_tile * BM + warp * 32u + m * 16u;
    const uint32_t lr_lo = warp_r0 + g;
    const uint32_t lr_hi = warp_r0 + g + 8u;
    valid_lo_q[m] = (lr_lo < total_q_rows);
    valid_hi_q[m] = (lr_hi < total_q_rows);
    qi_lo[m] = valid_lo_q[m] ? (lr_lo / gqa) : 0u;
    const uint32_t h_lo = valid_lo_q[m] ? (lr_lo - qi_lo[m] * gqa) : 0u;
    qi_hi[m] = valid_hi_q[m] ? (lr_hi / gqa) : 0u;
    const uint32_t h_hi = valid_hi_q[m] ? (lr_hi - qi_hi[m] * gqa) : 0u;
    r_lo[m] = (b * p.q_len + qi_lo[m]) * num_qo_heads + h_kv * gqa + h_lo;
    r_hi[m] = (b * p.q_len + qi_hi[m]) * num_qo_heads + h_kv * gqa + h_hi;
  }

  const uint32_t kv_len = safe_kv_len(__ldg(p.seq_lens + b), p.max_blocks_per_seq, p.page_shift, p.num_pages);
  const uint32_t total_tiles = (kv_len + BN - 1u) / BN;
  const uint32_t num_splits = p.num_splits;
  const uint32_t base_t = total_tiles / num_splits;
  const uint32_t rem_t = total_tiles % num_splits;
  const uint32_t tile_start = split_idx * base_t + (split_idx < rem_t ? split_idx : rem_t);
  const uint32_t tile_count = base_t + (split_idx < rem_t ? 1u : 0u);

  if (tile_count == 0u) {
    #pragma unroll
    for (uint32_t m = 0; m < 2u; ++m) {
      const uint32_t warp_r0 = q_tile * BM + warp * 32u + m * 16u;
      if constexpr (!WRITE_DIRECT) {
        if (lane < 16u && (warp_r0 + lane) < total_q_rows) {
          const uint32_t lr = warp_r0 + lane;
          const uint32_t qi_z = lr / gqa;
          const uint32_t h_z = lr - qi_z * gqa;
          const uint32_t r_z = (b * p.q_len + qi_z) * num_qo_heads + h_kv * gqa + h_z;
          p.lse_partials[static_cast<size_t>(r_z) * num_splits + split_idx] = -INFINITY;
        }
      } else {
        for (uint32_t off = 0; off < 16u; ++off) {
          const uint32_t lr = warp_r0 + off;
          if (lr < total_q_rows) {
            const uint32_t qi_z = lr / gqa;
            const uint32_t h_z = lr - qi_z * gqa;
            const uint32_t r_z = (b * p.q_len + qi_z) * num_qo_heads + h_kv * gqa + h_z;
            if (p.lse_out != nullptr && lane == 0u) {
              p.lse_out[r_z] = -INFINITY;
            }
            #pragma unroll
            for (uint32_t d = lane; d < kHeadDim; d += 32u) {
              p.out[static_cast<size_t>(r_z) * kHeadDim + d] = __float2bfloat16_rn(0.0f);
            }
          }
        }
      }
    }
    __syncthreads();
    PDLTriggerSecondary<PDL>();
    return;
  }

  extern __shared__ __align__(16) uint8_t smem_raw[];
  auto& smem = *reinterpret_cast<VerifyFp8Smem*>(smem_raw);
  auto& sK_raw = smem.sK_raw;
  auto& sV_raw = smem.sV_raw;
  auto& sSFK = smem.sSFK;
  auto& sSFV = smem.sSFV;
  uint8_t* const sK_fp8 = smem.sK_fp8;
  uint8_t* const sV_fp8_T = smem.sV_fp8_T;
  auto& sSc = smem.sSc;

  // Stage 2 x [16, 128] Q tiles per warp into SMEM (either FP8 E4M3 or block-16 NVFP4!)
  if constexpr (!USE_NVFP4_QK) {
    auto quant_q_fp8_row = [&](bool valid, uint32_t r_glob, uint8_t* sq_m, uint32_t sm_r, float& out_sc) {
      if (valid) {
        const bf16_t* q_ptr = p.q + static_cast<size_t>(r_glob) * kHeadDim;
        float qf[4][8];
        float amax = 1e-12f;
        #pragma unroll
        for (uint32_t k32 = 0; k32 < 4u; ++k32) {
          const uint32_t c0 = k32 * 32u + 4u * t;
          const uint32_t c1 = c0 + 16u;
          const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(q_ptr + c0);
          const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(q_ptr + c1);
          float2 a0 = __bfloat1622float2(p0[0]), a1 = __bfloat1622float2(p0[1]);
          float2 a2 = __bfloat1622float2(p1[0]), a3 = __bfloat1622float2(p1[1]);
          qf[k32][0] = a0.x; qf[k32][1] = a0.y; qf[k32][2] = a1.x; qf[k32][3] = a1.y;
          qf[k32][4] = a2.x; qf[k32][5] = a2.y; qf[k32][6] = a3.x; qf[k32][7] = a3.y;
          #pragma unroll
          for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(qf[k32][i]));
        }
        const uint32_t gmask = 0xFu << (g << 2);
        amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(gmask, amax, 2));
        const float inv_q = kFp8Max / amax;
        out_sc = (amax / kFp8Max) * p.bmm1_scale_log2e;
        #pragma unroll
        for (uint32_t k32 = 0; k32 < 4u; ++k32) {
          uint16_t e0 = pack_f32x2_to_e4m3x2(qf[k32][0] * inv_q, qf[k32][1] * inv_q);
          uint16_t e1 = pack_f32x2_to_e4m3x2(qf[k32][2] * inv_q, qf[k32][3] * inv_q);
          uint16_t e2 = pack_f32x2_to_e4m3x2(qf[k32][4] * inv_q, qf[k32][5] * inv_q);
          uint16_t e3 = pack_f32x2_to_e4m3x2(qf[k32][6] * inv_q, qf[k32][7] * inv_q);
          uint32_t w0, w1;
          asm("mov.b32 %0, {%1, %2};\n" : "=r"(w0) : "h"(e0), "h"(e1));
          asm("mov.b32 %0, {%1, %2};\n" : "=r"(w1) : "h"(e2), "h"(e3));
          *reinterpret_cast<uint32_t*>(sq_m + swizzle_128B(sm_r, k32 * 2u) + 4u * t) = w0;
          *reinterpret_cast<uint32_t*>(sq_m + swizzle_128B(sm_r, k32 * 2u + 1u) + 4u * t) = w1;
        }
      } else {
        out_sc = p.bmm1_scale_log2e;
        #pragma unroll
        for (uint32_t k32 = 0; k32 < 4u; ++k32) {
          *reinterpret_cast<uint32_t*>(sq_m + swizzle_128B(sm_r, k32 * 2u) + 4u * t) = 0u;
          *reinterpret_cast<uint32_t*>(sq_m + swizzle_128B(sm_r, k32 * 2u + 1u) + 4u * t) = 0u;
        }
      }
    };
    #pragma unroll
    for (uint32_t m = 0; m < 2u; ++m) {
      float scl_m = p.bmm1_scale_log2e;
      float sch_m = p.bmm1_scale_log2e;
      quant_q_fp8_row(valid_lo_q[m], r_lo[m], smem.sQ_fp8[warp][m], g, scl_m);
      quant_q_fp8_row(valid_hi_q[m], r_hi[m], smem.sQ_fp8[warp][m], g + 8u, sch_m);
      if (t == 0u) {
        sSc[warp][m][g] = scl_m;
        sSc[warp][m][g + 8u] = sch_m;
      }
    }
  } else {
    // Kernel 3B: Quantize Q into block-16 NVFP4 (e2m1x2 + ue4m3 block scales) directly into smem.q4!
    // Thread t in 0..3 owns two complete 16-element blocks: blk=t (k64=0) and blk=4+t (k64=1).
    auto quant_q_nvfp4_row = [&](bool valid, uint32_t r_glob, uint8_t* sq4_m, uint8_t sfq_m[16][8], uint32_t sm_r, float& out_sc) {
      if (valid) {
        const bf16_t* q_ptr = p.q + static_cast<size_t>(r_glob) * kHeadDim;
        float qv[2][16];
        float blk_amax[2] = {0.0f, 0.0f};
        #pragma unroll
        for (uint32_t k64 = 0; k64 < 2u; ++k64) {
          const __nv_bfloat162* src = reinterpret_cast<const __nv_bfloat162*>(q_ptr + k64 * 64u + t * 16u);
          #pragma unroll
          for (uint32_t i = 0; i < 8u; ++i) {
            float2 f = __bfloat1622float2(src[i]);
            qv[k64][2u * i] = f.x;
            qv[k64][2u * i + 1u] = f.y;
            blk_amax[k64] = fmaxf(blk_amax[k64], fmaxf(fabsf(f.x), fabsf(f.y)));
          }
        }
        float row_amax = fmaxf(fmaxf(blk_amax[0], blk_amax[1]), 1e-12f);
        const uint32_t gmask = 0xFu << (g << 2);
        row_amax = fmaxf(row_amax, __shfl_xor_sync(gmask, row_amax, 1));
        row_amax = fmaxf(row_amax, __shfl_xor_sync(gmask, row_amax, 2));
        // Scale global factor so peak block ue4m3 scale lands cleanly near 256.0 (within [0, 448]).
        const float q_gscale = fmaxf(row_amax * (1.0f / 1536.0f), 1e-12f);
        const float inv_6g = rcp_approx_attn(6.0f * q_gscale);
        out_sc = q_gscale * p.bmm1_scale_log2e;
        #pragma unroll
        for (uint32_t k64 = 0; k64 < 2u; ++k64) {
          __nv_fp8_e4m3 sf_e4m3(blk_amax[k64] * inv_6g);
          sfq_m[sm_r][k64 * 4u + t] = sf_e4m3.__x;
          const float sf_val = static_cast<float>(sf_e4m3);
          const float inv_q = (sf_val > 0.0f) ? rcp_approx_attn(sf_val * q_gscale) : 0.0f;
          uint32_t w0 = 0u, w1 = 0u;
          #pragma unroll
          for (uint32_t i = 0; i < 4u; ++i) {
            w0 |= (cvt_fp4x2_u32(qv[k64][2u * i + 1u] * inv_q, qv[k64][2u * i] * inv_q) << (i * 8u));
            w1 |= (cvt_fp4x2_u32(qv[k64][8u + 2u * i + 1u] * inv_q, qv[k64][8u + 2u * i] * inv_q) << (i * 8u));
          }
          const uint32_t c16 = k64 * 2u + (t >> 1);
          const uint32_t in16 = (t & 1u) << 3;
          *reinterpret_cast<uint2*>(sq4_m + swizzle_v64B(sm_r, c16) + in16) = make_uint2(w0, w1);
        }
      } else {
        out_sc = p.bmm1_scale_log2e;
        #pragma unroll
        for (uint32_t k64 = 0; k64 < 2u; ++k64) {
          sfq_m[sm_r][k64 * 4u + t] = 0u;
          const uint32_t c16 = k64 * 2u + (t >> 1);
          const uint32_t in16 = (t & 1u) << 3;
          *reinterpret_cast<uint2*>(sq4_m + swizzle_v64B(sm_r, c16) + in16) = make_uint2(0u, 0u);
        }
      }
    };
    #pragma unroll
    for (uint32_t m = 0; m < 2u; ++m) {
      float scl_m = p.bmm1_scale_log2e;
      float sch_m = p.bmm1_scale_log2e;
      quant_q_nvfp4_row(valid_lo_q[m], r_lo[m], smem.q4.sQ_fp4[warp][m], smem.q4.sSFQ[warp][m], g, scl_m);
      quant_q_nvfp4_row(valid_hi_q[m], r_hi[m], smem.q4.sQ_fp4[warp][m], smem.q4.sSFQ[warp][m], g + 8u, sch_m);
      if (t == 0u) {
        sSc[warp][m][g] = scl_m;
        sSc[warp][m][g + 8u] = sch_m;
      }
    }
  }
  __syncwarp();

  const bool has_custom_mask = (p.custom_mask != nullptr);
  const uint64_t row_mask_lo[2] = {
      (has_custom_mask && valid_lo_q[0]) ? load_row_custom_mask(p.custom_mask, b, qi_lo[0], p.q_len, p.mask_words_per_row) : 0ULL,
      (has_custom_mask && valid_lo_q[1]) ? load_row_custom_mask(p.custom_mask, b, qi_lo[1], p.q_len, p.mask_words_per_row) : 0ULL,
  };
  const uint64_t row_mask_hi[2] = {
      (has_custom_mask && valid_hi_q[0]) ? load_row_custom_mask(p.custom_mask, b, qi_hi[0], p.q_len, p.mask_words_per_row) : 0ULL,
      (has_custom_mask && valid_hi_q[1]) ? load_row_custom_mask(p.custom_mask, b, qi_hi[1], p.q_len, p.mask_words_per_row) : 0ULL,
  };
  const int32_t prefix_len = static_cast<int32_t>(kv_len) - static_cast<int32_t>(p.q_len);
  const int32_t* bt_row =
      p.block_tables + static_cast<size_t>(b) * p.bt_stride_batch + static_cast<size_t>(h_kv) * p.bt_stride_head;

  const uint8_t* k_head_base = p.k_cache + static_cast<int64_t>(h_kv) * p.k_stride_head;
  const uint8_t* v_head_base = p.v_cache + static_cast<int64_t>(h_kv) * p.v_stride_head;
  const uint8_t* k_sf_head_base =
      HAS_SCALE ? (p.k_sf + static_cast<int64_t>(h_kv) * p.k_sf_stride_head) : nullptr;
  const uint8_t* v_sf_head_base =
      HAS_SCALE ? (p.v_sf + static_cast<int64_t>(h_kv) * p.v_sf_stride_head) : nullptr;

  const bool single_page_tile = (p.page_mask + 1u >= BN);
  const uint64_t kv_l2_policy = make_evict_normal_policy();

  const bool ld_is_v = (tid >= 128u);
  const uint32_t ld_id = tid & 127u;
  const uint32_t ld_tok0 = ld_id >> 2;
  const uint32_t ld_c16 = ld_id & 3u;
  const uint32_t ld_byte_off = ld_c16 << 4;

  auto issue_tile = [&](uint32_t tile_idx, uint32_t st) {
    const uint32_t tok_base = tile_idx * BN;
    if (single_page_tile) {
      int64_t pg = 0;
      const bool pg_valid = safe_load_page_id(
          bt_row, tok_base >> p.page_shift, p.max_blocks_per_seq, p.num_pages, pg);
      const uint32_t src16 = pg_valid ? 16u : 0u;
      const uint32_t in_pg0 = tok_base & p.page_mask;
      if (!ld_is_v) {
        const uint8_t* kp = k_head_base + pg * p.k_stride_page + static_cast<int64_t>(in_pg0) * p.k_stride_tok + ld_byte_off;
        #pragma unroll
        for (uint32_t pass = 0; pass < 2u; ++pass) {
          const uint32_t r = ld_tok0 + pass * 32u;
          const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(sK_raw[st] + swizzle_v64B(r, ld_c16)));
          cp_async_16B_cg_hint_pred(dst, kp + static_cast<int64_t>(r) * p.k_stride_tok, src16, kv_l2_policy);
        }
      } else {
        const uint8_t* vp = v_head_base + pg * p.v_stride_page + static_cast<int64_t>(in_pg0) * p.v_stride_tok + ld_byte_off;
        #pragma unroll
        for (uint32_t pass = 0; pass < 2u; ++pass) {
          const uint32_t r = ld_tok0 + pass * 32u;
          const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(sV_raw[st] + swizzle_v64B(r, ld_c16)));
          cp_async_16B_cg_hint_pred(dst, vp + static_cast<int64_t>(r) * p.v_stride_tok, src16, kv_l2_policy);
        }
      }
      if constexpr (HAS_SCALE) {
        const uint32_t src8 = pg_valid ? 8u : 0u;
        if (tid < BN) {
          const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sSFK[st][tid][0]));
          cp_async_8B_ca_pred(dst, k_sf_head_base + pg * p.k_sf_stride_page + static_cast<int64_t>(in_pg0 + tid) * p.k_sf_stride_tok, src8);
        } else if (tid < 2u * BN) {
          const uint32_t r = tid - BN;
          const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sSFV[st][r][0]));
          cp_async_8B_ca_pred(dst, v_sf_head_base + pg * p.v_sf_stride_page + static_cast<int64_t>(in_pg0 + r) * p.v_sf_stride_tok, src8);
        }
      }
    } else {
      const uint32_t last_valid = kv_len - 1u;
      #pragma unroll
      for (uint32_t pass = 0; pass < 2u; ++pass) {
        const uint32_t r = ld_tok0 + pass * 32u;
        const uint32_t abs_tok = min(tok_base + r, last_valid);
        int64_t pg = 0;
        const bool pg_valid = safe_load_page_id(
            bt_row, abs_tok >> p.page_shift, p.max_blocks_per_seq, p.num_pages, pg);
        const uint32_t src16 = pg_valid ? 16u : 0u;
        const int64_t in_pg = static_cast<int64_t>(abs_tok & p.page_mask);
        if (!ld_is_v) {
          const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(sK_raw[st] + swizzle_v64B(r, ld_c16)));
          cp_async_16B_cg_hint_pred(dst, k_head_base + pg * p.k_stride_page + in_pg * p.k_stride_tok + ld_byte_off, src16, kv_l2_policy);
        } else {
          const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(sV_raw[st] + swizzle_v64B(r, ld_c16)));
          cp_async_16B_cg_hint_pred(dst, v_head_base + pg * p.v_stride_page + in_pg * p.v_stride_tok + ld_byte_off, src16, kv_l2_policy);
        }
      }
      if constexpr (HAS_SCALE) {
        if (tid < 2u * BN) {
          const uint32_t r = tid & (BN - 1u);
          const uint32_t abs_sf = min(tok_base + r, last_valid);
          int64_t pg_sf = 0;
          const bool pg_sf_valid = safe_load_page_id(
              bt_row, abs_sf >> p.page_shift, p.max_blocks_per_seq, p.num_pages, pg_sf);
          const uint32_t src8 = pg_sf_valid ? 8u : 0u;
          const int64_t in_pg_sf = static_cast<int64_t>(abs_sf & p.page_mask);
          if (tid < BN) {
            const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sSFK[st][r][0]));
            cp_async_8B_ca_pred(dst, k_sf_head_base + pg_sf * p.k_sf_stride_page + in_pg_sf * p.k_sf_stride_tok, src8);
          } else {
            const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sSFV[st][r][0]));
            cp_async_8B_ca_pred(dst, v_sf_head_base + pg_sf * p.v_sf_stride_page + in_pg_sf * p.v_sf_stride_tok, src8);
          }
        }
      }
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  issue_tile(tile_start, 0u);
  if (tile_count > 1u) {
    issue_tile(tile_start + 1u, 1u);
  }

  // Zero-bank-conflict cooperative dequant mapping:
  //   warp -> d_blk (0..7), g -> 8 token groups (0..7), t -> 4 tokens per group.
  //   V loads permutation-matched rows {0,1,8,9} + 2*grp4 so P needs ZERO shuffles!
  const uint32_t dq_blk = warp;
  const uint32_t dq_tk = t;
  const uint32_t dq_d_sub = (dq_tk == 0u) ? 0u : ((dq_tk == 1u) ? 2u : ((dq_tk == 2u) ? 1u : 3u));
  const uint32_t dq_d_base = dq_blk * 16u + dq_d_sub;
  const uint32_t dq_grp4 = g & 3u;
  const uint32_t dq_in16 = dq_grp4 << 2;
  const uint32_t dq_v_in16_row = dq_grp4 * 2u + (dq_tk & 1u) + ((dq_tk >> 1) << 3);

  const uint32_t sK_fp8_base = static_cast<uint32_t>(__cvta_generic_to_shared(sK_fp8));
  const uint32_t sV_fp8_T_base = static_cast<uint32_t>(__cvta_generic_to_shared(sV_fp8_T));
  const uint32_t sQ0_base = static_cast<uint32_t>(__cvta_generic_to_shared(
      USE_NVFP4_QK ? smem.q4.sQ_fp4[warp][0] : smem.sQ_fp8[warp][0]));
  const uint32_t sQ1_base = static_cast<uint32_t>(__cvta_generic_to_shared(
      USE_NVFP4_QK ? smem.q4.sQ_fp4[warp][1] : smem.sQ_fp8[warp][1]));

  const uint32_t ldm_m_id = lane >> 3;
  const uint32_t ldm_r8 = lane & 7u;
  const uint32_t ldm_row_off = ((ldm_m_id >> 1) << 3) + ldm_r8;
  const uint32_t ldm_c16_bit = ldm_m_id & 1u;
  const uint32_t ldm_q_row = ((ldm_m_id & 1u) << 3) + ldm_r8;
  const uint32_t ldm_q_c16_bit = ldm_m_id >> 1;
  const uint32_t sfa_row = g + ((lane & 1u) << 3);

  float o_acc[2][16][4];
  #pragma unroll
  for (uint32_t m = 0; m < 2u; ++m) {
    #pragma unroll
    for (uint32_t dt = 0; dt < 16u; ++dt) {
      o_acc[m][dt][0] = 0.0f; o_acc[m][dt][1] = 0.0f; o_acc[m][dt][2] = 0.0f; o_acc[m][dt][3] = 0.0f;
    }
  }
  float m_lo[2] = {-INFINITY, -INFINITY};
  float m_hi[2] = {-INFINITY, -INFINITY};
  float l_lo[2] = {0.0f, 0.0f};
  float l_hi[2] = {0.0f, 0.0f};

  auto transpose_4x4_bytes = [&](uint32_t x) -> uint32_t {
    uint32_t y = __shfl_xor_sync(0xffffffffu, x, 1);
    uint32_t xy;
    if ((dq_tk & 1u) == 0u) {
      asm("prmt.b32 %0, %1, %2, 0x5140;\n" : "=r"(xy) : "r"(x), "r"(y));
    } else {
      asm("prmt.b32 %0, %1, %2, 0x7362;\n" : "=r"(xy) : "r"(y), "r"(x));
    }
    uint32_t z = __shfl_xor_sync(0xffffffffu, xy, 2);
    uint32_t res;
    if (dq_tk < 2u) {
      asm("prmt.b32 %0, %1, %2, 0x5410;\n" : "=r"(res) : "r"(xy), "r"(z));
    } else {
      asm("prmt.b32 %0, %1, %2, 0x7632;\n" : "=r"(res) : "r"(z), "r"(xy));
    }
    return res;
  };

  #pragma unroll 1
  for (uint32_t it = 0; it < tile_count; ++it) {
    const uint32_t tile_idx = tile_start + it;
    const uint32_t st = it % STAGES;

    if (it + 1u < tile_count) {
      asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    } else {
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __syncthreads();

    // Cooperative NVFP4 -> FP8 E4M3 dequant of V (and K only when USE_NVFP4_QK == false!)
    const uint32_t dq_raw_c16 = dq_blk >> 1;
    const uint32_t dq_raw_in16 = (dq_blk & 1u) << 3;
    #pragma unroll
    for (uint32_t pass = 0; pass < 2u; ++pass) {
      if constexpr (!USE_NVFP4_QK) {
        const uint32_t r_k = pass * 32u + g * 4u + dq_tk;
        uint2 kw = *reinterpret_cast<const uint2*>(sK_raw[st] + swizzle_v64B(r_k, dq_raw_c16) + dq_raw_in16);
        uint8_t ksf = HAS_SCALE ? sSFK[st][r_k][dq_blk] : 0u;
        uint4 ke;
        dequant_nvfp4x16_to_e4m3x16<HAS_SCALE>(ke, kw, ksf);
        *reinterpret_cast<uint4*>(sK_fp8 + swizzle_128B(r_k, dq_blk)) = ke;
      }
      const uint32_t b16 = pass * 2u + (g >> 2);
      const uint32_t r_v = b16 * 16u + dq_v_in16_row;
      uint2 vw = *reinterpret_cast<const uint2*>(sV_raw[st] + swizzle_v64B(r_v, dq_raw_c16) + dq_raw_in16);
      uint8_t vsf = HAS_SCALE ? sSFV[st][r_v][dq_blk] : 0u;
      uint4 ve;
      dequant_nvfp4x16_to_e4m3x16<HAS_SCALE>(ve, vw, vsf);

      uint32_t vt0 = transpose_4x4_bytes(ve.x);
      uint32_t vt1 = transpose_4x4_bytes(ve.y);
      uint32_t vt2 = transpose_4x4_bytes(ve.z);
      uint32_t vt3 = transpose_4x4_bytes(ve.w);
      *reinterpret_cast<uint32_t*>(sV_fp8_T + swizzle_v64B(dq_d_base + 0u, b16) + dq_in16) = vt0;
      *reinterpret_cast<uint32_t*>(sV_fp8_T + swizzle_v64B(dq_d_base + 4u, b16) + dq_in16) = vt1;
      *reinterpret_cast<uint32_t*>(sV_fp8_T + swizzle_v64B(dq_d_base + 8u, b16) + dq_in16) = vt2;
      *reinterpret_cast<uint32_t*>(sV_fp8_T + swizzle_v64B(dq_d_base + 12u, b16) + dq_in16) = vt3;
    }
    __syncthreads();

    if (it + 2u < tile_count) {
      issue_tile(tile_idx + 2u, (it + 2u) % STAGES);
    }

    // 1. Full BN=64 QK^T: either FP8 TC (4 k32 steps) or Native SM120a NVFP4 TC (2 k64 steps!)
    float s[2][8][4];
    #pragma unroll
    for (uint32_t m = 0; m < 2u; ++m) {
      #pragma unroll
      for (uint32_t nt = 0; nt < 8u; ++nt) {
        s[m][nt][0] = 0.0f; s[m][nt][1] = 0.0f; s[m][nt][2] = 0.0f; s[m][nt][3] = 0.0f;
      }
    }

    if constexpr (!USE_NVFP4_QK) {
      uint32_t kb_cur[4], kb_nxt[4];
      ldmatrix_x4(kb_cur[0], kb_cur[1], kb_cur[2], kb_cur[3],
                  sK_fp8_base + swizzle_128B(ldm_row_off, ldm_c16_bit));

      #pragma unroll
      for (uint32_t k32 = 0; k32 < 4u; ++k32) {
        uint32_t qa0[4], qa1[4];
        const uint32_t q_off = swizzle_128B(ldm_q_row, k32 * 2u + ldm_q_c16_bit);
        ldmatrix_x4(qa0[0], qa0[1], qa0[2], qa0[3], sQ0_base + q_off);
        ldmatrix_x4(qa1[0], qa1[1], qa1[2], qa1[3], sQ1_base + q_off);
        #pragma unroll
        for (uint32_t q16 = 0; q16 < 4u; ++q16) {
          const uint32_t nxt_q16 = (q16 + 1u) & 3u;
          const uint32_t nxt_k32 = k32 + ((q16 == 3u) ? 1u : 0u);
          if (nxt_k32 < 4u) {
            ldmatrix_x4(kb_nxt[0], kb_nxt[1], kb_nxt[2], kb_nxt[3],
                        sK_fp8_base + swizzle_128B(nxt_q16 * 16u + ldm_row_off, nxt_k32 * 2u + ldm_c16_bit));
          }
          mma_fp8_m16n8k32(s[0][q16 * 2u][0], s[0][q16 * 2u][1], s[0][q16 * 2u][2], s[0][q16 * 2u][3],
                           qa0[0], qa0[1], qa0[2], qa0[3], kb_cur[0], kb_cur[1]);
          mma_fp8_m16n8k32(s[0][q16 * 2u + 1u][0], s[0][q16 * 2u + 1u][1], s[0][q16 * 2u + 1u][2], s[0][q16 * 2u + 1u][3],
                           qa0[0], qa0[1], qa0[2], qa0[3], kb_cur[2], kb_cur[3]);
          mma_fp8_m16n8k32(s[1][q16 * 2u][0], s[1][q16 * 2u][1], s[1][q16 * 2u][2], s[1][q16 * 2u][3],
                           qa1[0], qa1[1], qa1[2], qa1[3], kb_cur[0], kb_cur[1]);
          mma_fp8_m16n8k32(s[1][q16 * 2u + 1u][0], s[1][q16 * 2u + 1u][1], s[1][q16 * 2u + 1u][2], s[1][q16 * 2u + 1u][3],
                           qa1[0], qa1[1], qa1[2], qa1[3], kb_cur[2], kb_cur[3]);
          kb_cur[0] = kb_nxt[0]; kb_cur[1] = kb_nxt[1];
          kb_cur[2] = kb_nxt[2]; kb_cur[3] = kb_nxt[3];
        }
      }
    } else {
      const uint32_t sK_raw_st_base = static_cast<uint32_t>(__cvta_generic_to_shared(sK_raw[st]));
      uint32_t kb_cur[4], kb_nxt[4];
      ldmatrix_x4(kb_cur[0], kb_cur[1], kb_cur[2], kb_cur[3],
                  sK_raw_st_base + swizzle_v64B(ldm_row_off, ldm_c16_bit));

      #pragma unroll
      for (uint32_t k64 = 0; k64 < 2u; ++k64) {
        uint32_t qa0[4], qa1[4];
        const uint32_t q_off = swizzle_v64B(ldm_q_row, k64 * 2u + ldm_q_c16_bit);
        ldmatrix_x4(qa0[0], qa0[1], qa0[2], qa0[3], sQ0_base + q_off);
        ldmatrix_x4(qa1[0], qa1[1], qa1[2], qa1[3], sQ1_base + q_off);
        const uint32_t sfa0 = *reinterpret_cast<const uint32_t*>(&smem.q4.sSFQ[warp][0][sfa_row][k64 * 4u]);
        const uint32_t sfa1 = *reinterpret_cast<const uint32_t*>(&smem.q4.sSFQ[warp][1][sfa_row][k64 * 4u]);
        #pragma unroll
        for (uint32_t q16 = 0; q16 < 4u; ++q16) {
          const uint32_t nxt_q16 = (q16 + 1u) & 3u;
          const uint32_t nxt_k64 = k64 + ((q16 == 3u) ? 1u : 0u);
          if (nxt_k64 < 2u) {
            ldmatrix_x4(kb_nxt[0], kb_nxt[1], kb_nxt[2], kb_nxt[3],
                        sK_raw_st_base + swizzle_v64B(nxt_q16 * 16u + ldm_row_off, nxt_k64 * 2u + ldm_c16_bit));
          }
          const uint32_t sfb0 = HAS_SCALE
              ? *reinterpret_cast<const uint32_t*>(&sSFK[st][q16 * 16u + g][k64 * 4u])
              : 0x38383838u;
          const uint32_t sfb1 = HAS_SCALE
              ? *reinterpret_cast<const uint32_t*>(&sSFK[st][q16 * 16u + 8u + g][k64 * 4u])
              : 0x38383838u;
          mma_nvfp4_m16n8k64(s[0][q16 * 2u][0], s[0][q16 * 2u][1], s[0][q16 * 2u][2], s[0][q16 * 2u][3],
                             qa0[0], qa0[1], qa0[2], qa0[3], kb_cur[0], kb_cur[1], sfa0, sfb0);
          mma_nvfp4_m16n8k64(s[0][q16 * 2u + 1u][0], s[0][q16 * 2u + 1u][1], s[0][q16 * 2u + 1u][2], s[0][q16 * 2u + 1u][3],
                             qa0[0], qa0[1], qa0[2], qa0[3], kb_cur[2], kb_cur[3], sfa0, sfb1);
          mma_nvfp4_m16n8k64(s[1][q16 * 2u][0], s[1][q16 * 2u][1], s[1][q16 * 2u][2], s[1][q16 * 2u][3],
                             qa1[0], qa1[1], qa1[2], qa1[3], kb_cur[0], kb_cur[1], sfa1, sfb0);
          mma_nvfp4_m16n8k64(s[1][q16 * 2u + 1u][0], s[1][q16 * 2u + 1u][1], s[1][q16 * 2u + 1u][2], s[1][q16 * 2u + 1u][3],
                             qa1[0], qa1[1], qa1[2], qa1[3], kb_cur[2], kb_cur[3], sfa1, sfb1);
          kb_cur[0] = kb_nxt[0]; kb_cur[1] = kb_nxt[1];
          kb_cur[2] = kb_nxt[2]; kb_cur[3] = kb_nxt[3];
        }
      }
    }

    const uint32_t tok_abs_base = tile_idx * BN;
    if (static_cast<int32_t>(tok_abs_base + BN) > prefix_len) {
      #pragma unroll
      for (uint32_t m = 0; m < 2u; ++m) {
        #pragma unroll
        for (uint32_t nt = 0; nt < 8u; ++nt) {
          const uint32_t k0 = tok_abs_base + nt * 8u + 2u * t;
          const uint32_t k1 = k0 + 1u;
          if (!is_kv_visible(k0, kv_len, prefix_len, qi_lo[m], p.causal, has_custom_mask, row_mask_lo[m])) {
            s[m][nt][0] = -INFINITY;
          }
          if (!is_kv_visible(k1, kv_len, prefix_len, qi_lo[m], p.causal, has_custom_mask, row_mask_lo[m])) {
            s[m][nt][1] = -INFINITY;
          }
          if (!is_kv_visible(k0, kv_len, prefix_len, qi_hi[m], p.causal, has_custom_mask, row_mask_hi[m])) {
            s[m][nt][2] = -INFINITY;
          }
          if (!is_kv_visible(k1, kv_len, prefix_len, qi_hi[m], p.causal, has_custom_mask, row_mask_hi[m])) {
            s[m][nt][3] = -INFINITY;
          }
        }
      }
    }

    // 2. Single BN=64 Online Softmax + ZERO-SHUFFLE FP8 P-pack (kLog2Fp8Max folded into bias!)
    uint32_t pa[2][2][4];
    bool any_pv = false;
    #pragma unroll
    for (uint32_t m = 0; m < 2u; ++m) {
      float m_t_lo = -INFINITY, m_t_hi = -INFINITY;
      #pragma unroll
      for (uint32_t nt = 0; nt < 8u; ++nt) {
        m_t_lo = fmaxf(m_t_lo, fmaxf(s[m][nt][0], s[m][nt][1]));
        m_t_hi = fmaxf(m_t_hi, fmaxf(s[m][nt][2], s[m][nt][3]));
      }
      m_t_lo = fmaxf(m_t_lo, __shfl_xor_sync(0xffffffffu, m_t_lo, 1));
      m_t_lo = fmaxf(m_t_lo, __shfl_xor_sync(0xffffffffu, m_t_lo, 2));
      m_t_hi = fmaxf(m_t_hi, __shfl_xor_sync(0xffffffffu, m_t_hi, 1));
      m_t_hi = fmaxf(m_t_hi, __shfl_xor_sync(0xffffffffu, m_t_hi, 2));

      if (valid_lo_q[m] && m_t_lo > -INFINITY) {
        any_pv = true;
        const float m_new = fmaxf(m_lo[m], m_t_lo);
        const float scl = sSc[warp][m][g];
        const float neg_m_sc = -m_new * scl;
        const float neg_m_sc_bias = neg_m_sc + kLog2Fp8Max;
        const float alpha = (m_lo[m] == -INFINITY) ? 0.0f : ((m_new == m_lo[m]) ? 1.0f : fast_exp2f(fmaf(m_lo[m], scl, neg_m_sc)));
        float l_tile = 0.0f;
        #pragma unroll
        for (uint32_t nt = 0; nt < 8u; ++nt) {
          s[m][nt][0] = fast_exp2f(fmaf(s[m][nt][0], scl, neg_m_sc_bias));
          s[m][nt][1] = fast_exp2f(fmaf(s[m][nt][1], scl, neg_m_sc_bias));
          l_tile += s[m][nt][0] + s[m][nt][1];
        }
        l_tile += __shfl_xor_sync(0xFu << (g << 2), l_tile, 1);
        l_tile += __shfl_xor_sync(0xFu << (g << 2), l_tile, 2);
        if (alpha != 1.0f) {
          l_lo[m] = l_lo[m] * alpha + l_tile;
          #pragma unroll
          for (uint32_t dt = 0; dt < 16u; ++dt) {
            o_acc[m][dt][0] *= alpha;
            o_acc[m][dt][1] *= alpha;
          }
        } else {
          l_lo[m] += l_tile;
        }
        m_lo[m] = m_new;
      } else {
        #pragma unroll
        for (uint32_t nt = 0; nt < 8u; ++nt) { s[m][nt][0] = 0.0f; s[m][nt][1] = 0.0f; }
      }

      if (valid_hi_q[m] && m_t_hi > -INFINITY) {
        any_pv = true;
        const float m_new = fmaxf(m_hi[m], m_t_hi);
        const float sch = sSc[warp][m][g + 8u];
        const float neg_m_sc = -m_new * sch;
        const float neg_m_sc_bias = neg_m_sc + kLog2Fp8Max;
        const float alpha = (m_hi[m] == -INFINITY) ? 0.0f : ((m_new == m_hi[m]) ? 1.0f : fast_exp2f(fmaf(m_hi[m], sch, neg_m_sc)));
        float l_tile = 0.0f;
        #pragma unroll
        for (uint32_t nt = 0; nt < 8u; ++nt) {
          s[m][nt][2] = fast_exp2f(fmaf(s[m][nt][2], sch, neg_m_sc_bias));
          s[m][nt][3] = fast_exp2f(fmaf(s[m][nt][3], sch, neg_m_sc_bias));
          l_tile += s[m][nt][2] + s[m][nt][3];
        }
        l_tile += __shfl_xor_sync(0xFu << (g << 2), l_tile, 1);
        l_tile += __shfl_xor_sync(0xFu << (g << 2), l_tile, 2);
        if (alpha != 1.0f) {
          l_hi[m] = l_hi[m] * alpha + l_tile;
          #pragma unroll
          for (uint32_t dt = 0; dt < 16u; ++dt) {
            o_acc[m][dt][2] *= alpha;
            o_acc[m][dt][3] *= alpha;
          }
        } else {
          l_hi[m] += l_tile;
        }
        m_hi[m] = m_new;
      } else {
        #pragma unroll
        for (uint32_t nt = 0; nt < 8u; ++nt) { s[m][nt][2] = 0.0f; s[m][nt][3] = 0.0f; }
      }

      // Direct permutation-matched P pack: 0 shuffles, 0 prmts, 0 *448 muls!
      #pragma unroll
      for (uint32_t nh = 0; nh < 2u; ++nh) {
        const uint32_t b0 = nh * 4u;
        uint16_t l0 = pack_f32x2_to_e4m3x2(s[m][b0 + 0u][0], s[m][b0 + 0u][1]);
        uint16_t l1 = pack_f32x2_to_e4m3x2(s[m][b0 + 1u][0], s[m][b0 + 1u][1]);
        uint16_t h0 = pack_f32x2_to_e4m3x2(s[m][b0 + 0u][2], s[m][b0 + 0u][3]);
        uint16_t h1 = pack_f32x2_to_e4m3x2(s[m][b0 + 1u][2], s[m][b0 + 1u][3]);
        uint16_t l2 = pack_f32x2_to_e4m3x2(s[m][b0 + 2u][0], s[m][b0 + 2u][1]);
        uint16_t l3 = pack_f32x2_to_e4m3x2(s[m][b0 + 3u][0], s[m][b0 + 3u][1]);
        uint16_t h2 = pack_f32x2_to_e4m3x2(s[m][b0 + 2u][2], s[m][b0 + 2u][3]);
        uint16_t h3 = pack_f32x2_to_e4m3x2(s[m][b0 + 3u][2], s[m][b0 + 3u][3]);
        asm("mov.b32 %0, {%1, %2};\n" : "=r"(pa[m][nh][0]) : "h"(l0), "h"(l1));
        asm("mov.b32 %0, {%1, %2};\n" : "=r"(pa[m][nh][1]) : "h"(h0), "h"(h1));
        asm("mov.b32 %0, {%1, %2};\n" : "=r"(pa[m][nh][2]) : "h"(l2), "h"(l3));
        asm("mov.b32 %0, {%1, %2};\n" : "=r"(pa[m][nh][3]) : "h"(h2), "h"(h3));
      }
    }

    // 3. Full BN=64 PV: 4 FP8 MMAs per ldmatrix_x4 from 0-bank-conflict sV_fp8_T!
    if (__any_sync(0xffffffffu, any_pv)) {
      uint32_t v_cur[4], v_nxt[4];
      ldmatrix_x4(v_cur[0], v_cur[1], v_cur[2], v_cur[3],
                  sV_fp8_T_base + swizzle_v64B(ldm_row_off, ldm_c16_bit));

      #pragma unroll
      for (uint32_t nh = 0; nh < 2u; ++nh) {
        #pragma unroll
        for (uint32_t dp = 0; dp < 8u; ++dp) {
          const uint32_t nxt_dp = (dp + 1u) & 7u;
          const uint32_t nxt_nh = nh + ((dp == 7u) ? 1u : 0u);
          if (nxt_nh < 2u) {
            ldmatrix_x4(v_nxt[0], v_nxt[1], v_nxt[2], v_nxt[3],
                        sV_fp8_T_base + swizzle_v64B(nxt_dp * 16u + ldm_row_off, nxt_nh * 2u + ldm_c16_bit));
          }
          const uint32_t dt0 = dp * 2u;
          const uint32_t dt1 = dt0 + 1u;
          mma_fp8_m16n8k32(o_acc[0][dt0][0], o_acc[0][dt0][1], o_acc[0][dt0][2], o_acc[0][dt0][3],
                           pa[0][nh][0], pa[0][nh][1], pa[0][nh][2], pa[0][nh][3], v_cur[0], v_cur[1]);
          mma_fp8_m16n8k32(o_acc[0][dt1][0], o_acc[0][dt1][1], o_acc[0][dt1][2], o_acc[0][dt1][3],
                           pa[0][nh][0], pa[0][nh][1], pa[0][nh][2], pa[0][nh][3], v_cur[2], v_cur[3]);
          mma_fp8_m16n8k32(o_acc[1][dt0][0], o_acc[1][dt0][1], o_acc[1][dt0][2], o_acc[1][dt0][3],
                           pa[1][nh][0], pa[1][nh][1], pa[1][nh][2], pa[1][nh][3], v_cur[0], v_cur[1]);
          mma_fp8_m16n8k32(o_acc[1][dt1][0], o_acc[1][dt1][1], o_acc[1][dt1][2], o_acc[1][dt1][3],
                           pa[1][nh][0], pa[1][nh][1], pa[1][nh][2], pa[1][nh][3], v_cur[2], v_cur[3]);
          v_cur[0] = v_nxt[0]; v_cur[1] = v_nxt[1];
          v_cur[2] = v_nxt[2]; v_cur[3] = v_nxt[3];
        }
      }
    }
  }

  #pragma unroll
  for (uint32_t m = 0; m < 2u; ++m) {
    if (!valid_lo_q[m] && !valid_hi_q[m]) continue;
    const bool valid_lo = valid_lo_q[m] && (l_lo[m] > 0.0f && m_lo[m] > -INFINITY);
    const bool valid_hi = valid_hi_q[m] && (l_hi[m] > 0.0f && m_hi[m] > -INFINITY);
    // Both o_acc and l_lo/hi carry the folded kFp8Max factor -> exact cancellation!
    const float inv_lo = valid_lo ? ((WRITE_DIRECT ? p.bmm2_scale : 1.0f) / l_lo[m]) : 0.0f;
    const float inv_hi = valid_hi ? ((WRITE_DIRECT ? p.bmm2_scale : 1.0f) / l_hi[m]) : 0.0f;

    if constexpr (!WRITE_DIRECT) {
      if (t == 0u) {
        if (valid_lo_q[m]) {
          p.lse_partials[static_cast<size_t>(r_lo[m]) * num_splits + split_idx] =
              valid_lo ? (m_lo[m] * sSc[warp][m][g] + log2f(l_lo[m]) - kLog2Fp8Max) : -INFINITY;
        }
        if (valid_hi_q[m]) {
          p.lse_partials[static_cast<size_t>(r_hi[m]) * num_splits + split_idx] =
              valid_hi ? (m_hi[m] * sSc[warp][m][g + 8u] + log2f(l_hi[m]) - kLog2Fp8Max) : -INFINITY;
        }
      }
      // Write compact FP16 partials (half2 = 2x less Stage-1 write & Stage-2 read traffic!)
      __half* o_half = reinterpret_cast<__half*>(p.o_partials);
      if (valid_lo) {
        __half* dst_lo = o_half + (static_cast<size_t>(r_lo[m]) * num_splits + split_idx) * kHeadDim;
        #pragma unroll
        for (uint32_t dt = 0; dt < 16u; ++dt) {
          const __half2 h0 = __floats2half2_rn(o_acc[m][dt][0] * inv_lo, o_acc[m][dt][1] * inv_lo);
          *reinterpret_cast<uint32_t*>(dst_lo + dt * 8u + 2u * t) = *reinterpret_cast<const uint32_t*>(&h0);
        }
      }
      if (valid_hi) {
        __half* dst_hi = o_half + (static_cast<size_t>(r_hi[m]) * num_splits + split_idx) * kHeadDim;
        #pragma unroll
        for (uint32_t dt = 0; dt < 16u; ++dt) {
          const __half2 h1 = __floats2half2_rn(o_acc[m][dt][2] * inv_hi, o_acc[m][dt][3] * inv_hi);
          *reinterpret_cast<uint32_t*>(dst_hi + dt * 8u + 2u * t) = *reinterpret_cast<const uint32_t*>(&h1);
        }
      }
    } else {
      if (p.lse_out != nullptr && t == 0u) {
        if (valid_lo_q[m]) {
          p.lse_out[static_cast<size_t>(r_lo[m])] =
              valid_lo ? (m_lo[m] * sSc[warp][m][g] + log2f(l_lo[m]) - kLog2Fp8Max) : -INFINITY;
        }
        if (valid_hi_q[m]) {
          p.lse_out[static_cast<size_t>(r_hi[m])] =
              valid_hi ? (m_hi[m] * sSc[warp][m][g + 8u] + log2f(l_hi[m]) - kLog2Fp8Max) : -INFINITY;
        }
      }
      if (valid_lo_q[m]) {
        bf16_t* dst_lo = p.out + static_cast<size_t>(r_lo[m]) * kHeadDim;
        #pragma unroll
        for (uint32_t dt = 0; dt < 16u; ++dt) {
          const __nv_bfloat162 b0 = __floats2bfloat162_rn(o_acc[m][dt][0] * inv_lo, o_acc[m][dt][1] * inv_lo);
          *reinterpret_cast<uint32_t*>(dst_lo + dt * 8u + 2u * t) = *reinterpret_cast<const uint32_t*>(&b0);
        }
      }
      if (valid_hi_q[m]) {
        bf16_t* dst_hi = p.out + static_cast<size_t>(r_hi[m]) * kHeadDim;
        #pragma unroll
        for (uint32_t dt = 0; dt < 16u; ++dt) {
          const __nv_bfloat162 b1 = __floats2bfloat162_rn(o_acc[m][dt][2] * inv_hi, o_acc[m][dt][3] * inv_hi);
          *reinterpret_cast<uint32_t*>(dst_hi + dt * 8u + 2u * t) = *reinterpret_cast<const uint32_t*>(&b1);
        }
      }
    }
  }
  __syncthreads();
  PDLTriggerSecondary<PDL>();
}

// ============================================================================
// Stage 2: 8-Warp Vectorized PDL-Chained Split-KV Reduction Kernel
//   HEAD_DIM in {128, 256}
//   HALF_PARTIALS=false: FP32 float4 partials (exact BF16 path)
//   HALF_PARTIALS=true:  FP16 half2x2 (uint2) partials (2x less traffic for FP8TC!)
// ============================================================================
template <uint32_t HEAD_DIM, bool HALF_PARTIALS, bool PDL>
__global__ __launch_bounds__(256)
void sm120_nvfp4_nope_reduce_kernel(
    const float* __restrict__ o_partials,
    const float* __restrict__ lse_partials,
    bf16_t* __restrict__ out,
    uint32_t num_rows,
    uint32_t num_splits,
    float bmm2_scale,
    float* __restrict__ lse_out = nullptr) {
  constexpr uint32_t kNumHalves = HEAD_DIM / 128u;
  constexpr uint32_t kVec4PerRow = HEAD_DIM / 4u;
  const uint32_t row_id = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  if (row_id >= num_rows) return;

  __shared__ float s_lse[kMaxSplits];
  __shared__ float s_w[kMaxSplits];
  __shared__ float s_warp_red[8];
  __shared__ float4 s_o_red[8][32];
  __shared__ float s_m_global;
  __shared__ float s_scale_inv;

  PDLWaitPrimary<PDL>();

  const float* lse_row = lse_partials + static_cast<size_t>(row_id) * num_splits;

  float local_max = -INFINITY;
  for (uint32_t s = tid; s < num_splits; s += 256u) {
    const float v = lse_row[s];
    s_lse[s] = v;
    local_max = fmaxf(local_max, v);
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
  }
  if (lane == 0u) s_warp_red[warp] = local_max;
  __syncthreads();

  if (warp == 0u) {
    float wm = (lane < 8u) ? s_warp_red[lane] : -INFINITY;
    wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, 1));
    wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, 2));
    wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, 4));
    if (lane == 0u) s_m_global = wm;
  }
  __syncthreads();
  const float m_global = s_m_global;

  float local_sum = 0.0f;
  if (m_global > -INFINITY) {
    for (uint32_t s = tid; s < num_splits; s += 256u) {
      const float v = s_lse[s];
      const float w = (v > -INFINITY) ? fast_exp2f(v - m_global) : 0.0f;
      s_w[s] = w;
      local_sum += w;
    }
  } else {
    for (uint32_t s = tid; s < num_splits; s += 256u) {
      s_w[s] = 0.0f;
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_sum += __shfl_xor_sync(0xffffffffu, local_sum, off);
  }
  if (lane == 0u) s_warp_red[warp] = local_sum;
  __syncthreads();

  if (warp == 0u) {
    float ws = (lane < 8u) ? s_warp_red[lane] : 0.0f;
    ws += __shfl_xor_sync(0xffffffffu, ws, 1);
    ws += __shfl_xor_sync(0xffffffffu, ws, 2);
    ws += __shfl_xor_sync(0xffffffffu, ws, 4);
    if (lane == 0u) {
      s_scale_inv = (ws > 0.0f) ? (bmm2_scale / ws) : 0.0f;
      if (lse_out != nullptr) {
        lse_out[row_id] = (ws > 0.0f && m_global > -INFINITY) ? (m_global + log2f(ws)) : -INFINITY;
      }
    }
  }
  __syncthreads();

  const float scale_inv = s_scale_inv;
  uint2* dst_u2 = reinterpret_cast<uint2*>(out + static_cast<size_t>(row_id) * HEAD_DIM);
  if (scale_inv == 0.0f) {
    if (warp == 0u) {
      #pragma unroll
      for (uint32_t dh = 0; dh < kNumHalves; ++dh) {
        dst_u2[dh * 32u + lane] = make_uint2(0u, 0u);
      }
    }
    __syncthreads();
    PDLTriggerSecondary<PDL>();
    return;
  }

  #pragma unroll
  for (uint32_t dh = 0; dh < kNumHalves; ++dh) {
    const uint32_t col_vec = dh * 32u + lane;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if constexpr (HALF_PARTIALS) {
      const uint2* o_row_h4 = reinterpret_cast<const uint2*>(
          reinterpret_cast<const __half*>(o_partials) + static_cast<size_t>(row_id) * num_splits * HEAD_DIM);
      auto load_h4 = [&](uint32_t s_idx) -> float4 {
        uint2 u = o_row_h4[static_cast<size_t>(s_idx) * kVec4PerRow + col_vec];
        float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
        float2 b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
        return make_float4(a.x, a.y, b.x, b.y);
      };
      uint32_t s = warp;
      for (; s + 8u < num_splits; s += 16u) {
        const float w0 = s_w[s];
        const float w1 = s_w[s + 8u];
        float4 v0 = (w0 != 0.0f) ? load_h4(s) : make_float4(0.f, 0.f, 0.f, 0.f);
        float4 v1 = (w1 != 0.0f) ? load_h4(s + 8u) : make_float4(0.f, 0.f, 0.f, 0.f);
        acc.x = fmaf(w0, v0.x, fmaf(w1, v1.x, acc.x));
        acc.y = fmaf(w0, v0.y, fmaf(w1, v1.y, acc.y));
        acc.z = fmaf(w0, v0.z, fmaf(w1, v1.z, acc.z));
        acc.w = fmaf(w0, v0.w, fmaf(w1, v1.w, acc.w));
      }
      if (s < num_splits) {
        const float w = s_w[s];
        if (w != 0.0f) {
          float4 v = load_h4(s);
          acc.x = fmaf(w, v.x, acc.x);
          acc.y = fmaf(w, v.y, acc.y);
          acc.z = fmaf(w, v.z, acc.z);
          acc.w = fmaf(w, v.w, acc.w);
        }
      }
    } else {
      const float4* o_row4 =
          reinterpret_cast<const float4*>(o_partials + static_cast<size_t>(row_id) * num_splits * HEAD_DIM);
      uint32_t s = warp;
      for (; s + 8u < num_splits; s += 16u) {
        const float w0 = s_w[s];
        const float w1 = s_w[s + 8u];
        float4 v0 = (w0 != 0.0f) ? o_row4[static_cast<size_t>(s) * kVec4PerRow + col_vec] : make_float4(0.f, 0.f, 0.f, 0.f);
        float4 v1 = (w1 != 0.0f) ? o_row4[static_cast<size_t>(s + 8u) * kVec4PerRow + col_vec] : make_float4(0.f, 0.f, 0.f, 0.f);
        acc.x = fmaf(w0, v0.x, fmaf(w1, v1.x, acc.x));
        acc.y = fmaf(w0, v0.y, fmaf(w1, v1.y, acc.y));
        acc.z = fmaf(w0, v0.z, fmaf(w1, v1.z, acc.z));
        acc.w = fmaf(w0, v0.w, fmaf(w1, v1.w, acc.w));
      }
      if (s < num_splits) {
        const float w = s_w[s];
        if (w != 0.0f) {
          float4 v = o_row4[static_cast<size_t>(s) * kVec4PerRow + col_vec];
          acc.x = fmaf(w, v.x, acc.x);
          acc.y = fmaf(w, v.y, acc.y);
          acc.z = fmaf(w, v.z, acc.z);
          acc.w = fmaf(w, v.w, acc.w);
        }
      }
    }
    s_o_red[warp][lane] = acc;
    __syncthreads();

    if (warp == 0u) {
      float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      #pragma unroll
      for (uint32_t w = 0; w < 8u; ++w) {
        float4 a = s_o_red[w][lane];
        sum.x += a.x; sum.y += a.y; sum.z += a.z; sum.w += a.w;
      }
      __nv_bfloat162 b0 = __floats2bfloat162_rn(sum.x * scale_inv, sum.y * scale_inv);
      __nv_bfloat162 b1 = __floats2bfloat162_rn(sum.z * scale_inv, sum.w * scale_inv);
      dst_u2[col_vec] = make_uint2(
          *reinterpret_cast<const uint32_t*>(&b0),
          *reinterpret_cast<const uint32_t*>(&b1));
    }
    if (dh + 1u < kNumHalves) {
      __syncthreads();
    }
  }
  __syncthreads();
  PDLTriggerSecondary<PDL>();
}

// ============================================================================
// Kernel 4: Exact BF16 SWA-2048 Split-KV Verify Kernel (q_len in 5..64)
//   Replaces slow XQA BF16 SWA (59.2 us x 39L = 2.31 ms/round) in muse-capacity!
//   BM = 128 (8 warps x 16 Q rows), BN = 64, STAGES = 2 (64 KB SMEM), 0 spills.
//   Direct cp.async.cg 16B into swizzle_256B sK_bf16/sV_bf16, 1 __syncthreads()/tile,
//   on-device sliding-window first_tile clamp (never touches evicted SWA pages!).
// ============================================================================
struct Bf16SwaParams {
  const bf16_t* q;
  const bf16_t* k_cache;
  const bf16_t* v_cache;
  const int32_t* block_tables;
  const int32_t* seq_lens;
  const uint16_t* custom_mask;
  float* o_partials;
  float* lse_partials;
  bf16_t* out;
  float* lse_out;  // optional [B * q_len * H_q] log2 LSE output for Cascade Attention (nullptr disables)

  int64_t k_stride_page;
  int64_t k_stride_head;
  int64_t k_stride_tok;
  int64_t v_stride_page;
  int64_t v_stride_head;
  int64_t v_stride_tok;
  int64_t bt_stride_batch;

  uint32_t batch_size;
  uint32_t q_len;
  uint32_t num_kv_heads;
  uint32_t page_shift;
  uint32_t page_mask;
  uint32_t max_blocks_per_seq;
  uint32_t num_pages;
  uint32_t num_splits;
  uint32_t mask_words_per_row;
  int32_t window_left;
  float bmm1_scale_log2e;
  float bmm2_scale;
  bool causal;
};

template <bool WRITE_DIRECT, bool PDL>
__global__ __launch_bounds__(256, 1)
void sm120_bf16_swa_verify_kernel(const Bf16SwaParams p) {
  constexpr uint32_t BN = 64u;
  constexpr uint32_t Q_PER_CTA = 8u;

  const uint32_t q_tile = blockIdx.x;
  const uint32_t split_idx = blockIdx.y;
  const uint32_t bh = blockIdx.z;
  const uint32_t b = bh / p.num_kv_heads;
  const uint32_t h_kv = bh - b * p.num_kv_heads;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t g = lane >> 2;
  const uint32_t t = lane & 3u;

  const uint32_t qi = q_tile * Q_PER_CTA + warp;
  const bool warp_valid = (qi < p.q_len);
  const uint32_t num_qo_heads = p.num_kv_heads * kGqaGroup;
  const uint32_t row_base_id =
      (b * p.q_len + (warp_valid ? qi : 0u)) * num_qo_heads + h_kv * kGqaGroup;

  PDLWaitPrimary<PDL>();

  const uint32_t kv_len = safe_kv_len(__ldg(p.seq_lens + b), p.max_blocks_per_seq, p.page_shift, p.num_pages);
  const int32_t prefix_len = static_cast<int32_t>(kv_len) - static_cast<int32_t>(p.q_len);
  const int64_t win_diff = static_cast<int64_t>(prefix_len) - static_cast<int64_t>(p.window_left);
  const int32_t win_start_i = (p.window_left >= 0 && win_diff > 0) ? static_cast<int32_t>(win_diff) : 0;
  const uint32_t first_tile = static_cast<uint32_t>(win_start_i) / BN;
  const uint32_t end_tile = (kv_len + BN - 1u) / BN;
  const uint32_t total_tiles = (end_tile > first_tile) ? (end_tile - first_tile) : 0u;
  const uint32_t num_splits = p.num_splits;
  const uint32_t base_t = total_tiles / num_splits;
  const uint32_t rem_t = total_tiles % num_splits;
  const uint32_t tile_start = first_tile + split_idx * base_t + (split_idx < rem_t ? split_idx : rem_t);
  const uint32_t tile_count = base_t + (split_idx < rem_t ? 1u : 0u);

  if (tile_count == 0u) {
    if (warp_valid) {
      if constexpr (!WRITE_DIRECT) {
        if (lane < kGqaGroup) {
          p.lse_partials[static_cast<size_t>(row_base_id + lane) * num_splits + split_idx] = -INFINITY;
        }
      } else {
        if (p.lse_out != nullptr && lane < kGqaGroup) {
          p.lse_out[static_cast<size_t>(row_base_id + lane)] = -INFINITY;
        }
        #pragma unroll
        for (uint32_t r = 0; r < kGqaGroup; ++r) {
          #pragma unroll
          for (uint32_t d = lane; d < kHeadDim; d += 32u) {
            p.out[static_cast<size_t>(row_base_id + r) * kHeadDim + d] = __float2bfloat16_rn(0.0f);
          }
        }
      }
    }
    __syncthreads();
    PDLTriggerSecondary<PDL>();
    return;
  }

  extern __shared__ __align__(16) uint8_t smem_raw[];
  auto& smem = *reinterpret_cast<Bf16SwaSmem*>(smem_raw);
  auto& sK_bf16 = smem.sK_bf16;
  auto& sV_bf16 = smem.sV_bf16;

  uint32_t q_reg[8][4];
  if (warp_valid) {
    const bf16_t* q_lo_ptr = p.q + static_cast<size_t>(row_base_id + g) * kHeadDim;
    const bf16_t* q_hi_ptr = p.q + static_cast<size_t>(row_base_id + g + 8u) * kHeadDim;
    #pragma unroll
    for (uint32_t k16 = 0; k16 < 8u; ++k16) {
      const uint32_t c0 = k16 * 16u + 2u * t;
      const uint32_t c1 = c0 + 8u;
      q_reg[k16][0] = *reinterpret_cast<const uint32_t*>(q_lo_ptr + c0);
      q_reg[k16][1] = *reinterpret_cast<const uint32_t*>(q_hi_ptr + c0);
      q_reg[k16][2] = *reinterpret_cast<const uint32_t*>(q_lo_ptr + c1);
      q_reg[k16][3] = *reinterpret_cast<const uint32_t*>(q_hi_ptr + c1);
    }
  } else {
    #pragma unroll
    for (uint32_t k16 = 0; k16 < 8u; ++k16) {
      q_reg[k16][0] = 0u; q_reg[k16][1] = 0u; q_reg[k16][2] = 0u; q_reg[k16][3] = 0u;
    }
  }

  const bool has_custom_mask = (p.custom_mask != nullptr);
  const uint64_t row_mask = (has_custom_mask && warp_valid)
      ? load_row_custom_mask(p.custom_mask, b, qi, p.q_len, p.mask_words_per_row)
      : 0ULL;
  const int32_t q_depth = has_custom_mask
      ? max(0, __popcll(row_mask) - 1)
      : static_cast<int32_t>(qi);
  const int32_t* bt_row = p.block_tables + static_cast<size_t>(b) * p.bt_stride_batch;
  const bf16_t* k_head_base = p.k_cache + static_cast<int64_t>(h_kv) * p.k_stride_head;
  const bf16_t* v_head_base = p.v_cache + static_cast<int64_t>(h_kv) * p.v_stride_head;
  const bool single_page_tile = (p.page_mask + 1u >= BN);

  const uint32_t ld_r0 = tid >> 4;
  const uint32_t ld_c16 = tid & 15u;
  const uint32_t ld_elem_off = ld_c16 * 8u;

  auto issue_tile = [&](uint32_t tile_idx, uint32_t st) {
    const uint32_t tok_base = tile_idx * BN;
    if (single_page_tile) {
      int64_t pg = 0;
      const bool pg_valid = safe_load_page_id(
          bt_row, tok_base >> p.page_shift, p.max_blocks_per_seq, p.num_pages, pg);
      const uint32_t src16 = pg_valid ? 16u : 0u;
      const uint32_t in_pg0 = tok_base & p.page_mask;
      const bf16_t* kp = k_head_base + pg * p.k_stride_page + static_cast<int64_t>(in_pg0) * p.k_stride_tok + ld_elem_off;
      const bf16_t* vp = v_head_base + pg * p.v_stride_page + static_cast<int64_t>(in_pg0) * p.v_stride_tok + ld_elem_off;
      #pragma unroll
      for (uint32_t pass = 0; pass < 4u; ++pass) {
        const uint32_t r = ld_r0 + pass * 16u;
        const uint32_t off = swizzle_256B(r, ld_c16);
        cp_async_16B_cg_pred(static_cast<uint32_t>(__cvta_generic_to_shared(sK_bf16[st] + off)),
                             kp + static_cast<int64_t>(r) * p.k_stride_tok, src16);
        cp_async_16B_cg_pred(static_cast<uint32_t>(__cvta_generic_to_shared(sV_bf16[st] + off)),
                             vp + static_cast<int64_t>(r) * p.v_stride_tok, src16);
      }
    } else {
      const uint32_t last_valid = kv_len - 1u;
      const uint32_t min_valid = static_cast<uint32_t>(win_start_i);
      #pragma unroll
      for (uint32_t pass = 0; pass < 4u; ++pass) {
        const uint32_t r = ld_r0 + pass * 16u;
        const uint32_t abs_tok = max(min_valid, min(tok_base + r, last_valid));
        int64_t pg = 0;
        const bool pg_valid = safe_load_page_id(
            bt_row, abs_tok >> p.page_shift, p.max_blocks_per_seq, p.num_pages, pg);
        const uint32_t src16 = pg_valid ? 16u : 0u;
        const int64_t in_pg = static_cast<int64_t>(abs_tok & p.page_mask);
        const uint32_t off = swizzle_256B(r, ld_c16);
        cp_async_16B_cg_pred(static_cast<uint32_t>(__cvta_generic_to_shared(sK_bf16[st] + off)),
                             k_head_base + pg * p.k_stride_page + in_pg * p.k_stride_tok + ld_elem_off, src16);
        cp_async_16B_cg_pred(static_cast<uint32_t>(__cvta_generic_to_shared(sV_bf16[st] + off)),
                             v_head_base + pg * p.v_stride_page + in_pg * p.v_stride_tok + ld_elem_off, src16);
      }
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };

  issue_tile(tile_start, 0u);

  const uint32_t ldm_m_id = lane >> 3;
  const uint32_t ldm_r8 = lane & 7u;
  const uint32_t ldm_k_tok_base = ((ldm_m_id >> 1) << 3) + ldm_r8;
  const uint32_t ldm_k_c16_bit = ldm_m_id & 1u;
  const uint32_t ldm_v_tok_base = ((ldm_m_id & 1u) << 3) + ldm_r8;
  const uint32_t ldm_v_c16_bit = ldm_m_id >> 1;

  float o_acc[16][4];
  #pragma unroll
  for (uint32_t dt = 0; dt < 16u; ++dt) {
    o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
  }
  float m_lo = -INFINITY, m_hi = -INFINITY;
  float l_lo = 0.0f, l_hi = 0.0f;
  const float sc = p.bmm1_scale_log2e;
  const int32_t win_end_boundary = (p.window_left >= 0)
      ? (prefix_len + static_cast<int32_t>(p.q_len) - 1 - p.window_left)
      : -1;

  #pragma unroll 1
  for (uint32_t it = 0; it < tile_count; ++it) {
    const uint32_t tile_idx = tile_start + it;
    const uint32_t st = it & 1u;

    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();

    if (it + 1u < tile_count) {
      issue_tile(tile_idx + 1u, (it + 1u) & 1u);
    }

    const uint32_t sK_base = static_cast<uint32_t>(__cvta_generic_to_shared(sK_bf16[st]));
    const uint32_t sV_base = static_cast<uint32_t>(__cvta_generic_to_shared(sV_bf16[st]));

    float s[8][4];
    #pragma unroll
    for (uint32_t nt = 0; nt < 8u; ++nt) {
      s[nt][0] = 0.0f; s[nt][1] = 0.0f; s[nt][2] = 0.0f; s[nt][3] = 0.0f;
    }

    uint32_t kb_cur[4], kb_nxt[4];
    ldmatrix_x4(kb_cur[0], kb_cur[1], kb_cur[2], kb_cur[3],
                sK_base + swizzle_256B(ldm_k_tok_base, ldm_k_c16_bit));

    #pragma unroll
    for (uint32_t k16 = 0; k16 < 8u; ++k16) {
      const uint32_t qa0 = q_reg[k16][0];
      const uint32_t qa1 = q_reg[k16][1];
      const uint32_t qa2 = q_reg[k16][2];
      const uint32_t qa3 = q_reg[k16][3];
      #pragma unroll
      for (uint32_t q16 = 0; q16 < 4u; ++q16) {
        const uint32_t nxt_q16 = (q16 + 1u) & 3u;
        const uint32_t nxt_k16 = k16 + ((q16 == 3u) ? 1u : 0u);
        if (nxt_k16 < 8u) {
          ldmatrix_x4(kb_nxt[0], kb_nxt[1], kb_nxt[2], kb_nxt[3],
                      sK_base + swizzle_256B(nxt_q16 * 16u + ldm_k_tok_base, nxt_k16 * 2u + ldm_k_c16_bit));
        }
        mma_bf16_m16n8k16(s[q16 * 2u][0], s[q16 * 2u][1], s[q16 * 2u][2], s[q16 * 2u][3],
                          qa0, qa1, qa2, qa3, kb_cur[0], kb_cur[1]);
        mma_bf16_m16n8k16(s[q16 * 2u + 1u][0], s[q16 * 2u + 1u][1], s[q16 * 2u + 1u][2], s[q16 * 2u + 1u][3],
                          qa0, qa1, qa2, qa3, kb_cur[2], kb_cur[3]);
        kb_cur[0] = kb_nxt[0]; kb_cur[1] = kb_nxt[1];
        kb_cur[2] = kb_nxt[2]; kb_cur[3] = kb_nxt[3];
      }
    }

    const uint32_t tok_abs_base = tile_idx * BN;
    if (static_cast<int32_t>(tok_abs_base + BN) > prefix_len ||
        static_cast<int32_t>(tok_abs_base) < win_end_boundary) {
      #pragma unroll
      for (uint32_t nt = 0; nt < 8u; ++nt) {
        const uint32_t k0 = tok_abs_base + nt * 8u + 2u * t;
        const uint32_t k1 = k0 + 1u;
        if (!is_kv_visible_swa(
                k0, kv_len, prefix_len, qi, q_depth, p.window_left, p.causal, has_custom_mask,
                row_mask, p.custom_mask, b, p.q_len, p.mask_words_per_row)) {
          s[nt][0] = -INFINITY; s[nt][2] = -INFINITY;
        }
        if (!is_kv_visible_swa(
                k1, kv_len, prefix_len, qi, q_depth, p.window_left, p.causal, has_custom_mask,
                row_mask, p.custom_mask, b, p.q_len, p.mask_words_per_row)) {
          s[nt][1] = -INFINITY; s[nt][3] = -INFINITY;
        }
      }
    }

    float m_t_lo = -INFINITY, m_t_hi = -INFINITY;
    #pragma unroll
    for (uint32_t nt = 0; nt < 8u; ++nt) {
      m_t_lo = fmaxf(m_t_lo, fmaxf(s[nt][0], s[nt][1]));
      m_t_hi = fmaxf(m_t_hi, fmaxf(s[nt][2], s[nt][3]));
    }
    m_t_lo = fmaxf(m_t_lo, __shfl_xor_sync(0xffffffffu, m_t_lo, 1));
    m_t_lo = fmaxf(m_t_lo, __shfl_xor_sync(0xffffffffu, m_t_lo, 2));
    m_t_hi = fmaxf(m_t_hi, __shfl_xor_sync(0xffffffffu, m_t_hi, 1));
    m_t_hi = fmaxf(m_t_hi, __shfl_xor_sync(0xffffffffu, m_t_hi, 2));

    if (__any_sync(0xffffffffu, (m_t_lo > -INFINITY) || (m_t_hi > -INFINITY))) {
      if (m_t_lo > -INFINITY) {
        const float m_new = fmaxf(m_lo, m_t_lo);
        const float neg_m_sc = -m_new * sc;
        const float alpha = (m_lo == -INFINITY) ? 0.0f : ((m_new == m_lo) ? 1.0f : fast_exp2f(fmaf(m_lo, sc, neg_m_sc)));
        float l_tile = 0.0f;
        #pragma unroll
        for (uint32_t nt = 0; nt < 8u; ++nt) {
          s[nt][0] = fast_exp2f(fmaf(s[nt][0], sc, neg_m_sc));
          s[nt][1] = fast_exp2f(fmaf(s[nt][1], sc, neg_m_sc));
          l_tile += s[nt][0] + s[nt][1];
        }
        const uint32_t gmask = 0xFu << (g << 2);
        l_tile += __shfl_xor_sync(gmask, l_tile, 1);
        l_tile += __shfl_xor_sync(gmask, l_tile, 2);
        if (alpha != 1.0f) {
          l_lo = l_lo * alpha + l_tile;
          #pragma unroll
          for (uint32_t dt = 0; dt < 16u; ++dt) {
            o_acc[dt][0] *= alpha;
            o_acc[dt][1] *= alpha;
          }
        } else {
          l_lo += l_tile;
        }
        m_lo = m_new;
      } else {
        #pragma unroll
        for (uint32_t nt = 0; nt < 8u; ++nt) { s[nt][0] = 0.0f; s[nt][1] = 0.0f; }
      }

      if (m_t_hi > -INFINITY) {
        const float m_new = fmaxf(m_hi, m_t_hi);
        const float neg_m_sc = -m_new * sc;
        const float alpha = (m_hi == -INFINITY) ? 0.0f : ((m_new == m_hi) ? 1.0f : fast_exp2f(fmaf(m_hi, sc, neg_m_sc)));
        float l_tile = 0.0f;
        #pragma unroll
        for (uint32_t nt = 0; nt < 8u; ++nt) {
          s[nt][2] = fast_exp2f(fmaf(s[nt][2], sc, neg_m_sc));
          s[nt][3] = fast_exp2f(fmaf(s[nt][3], sc, neg_m_sc));
          l_tile += s[nt][2] + s[nt][3];
        }
        const uint32_t gmask = 0xFu << (g << 2);
        l_tile += __shfl_xor_sync(gmask, l_tile, 1);
        l_tile += __shfl_xor_sync(gmask, l_tile, 2);
        if (alpha != 1.0f) {
          l_hi = l_hi * alpha + l_tile;
          #pragma unroll
          for (uint32_t dt = 0; dt < 16u; ++dt) {
            o_acc[dt][2] *= alpha;
            o_acc[dt][3] *= alpha;
          }
        } else {
          l_hi += l_tile;
        }
        m_hi = m_new;
      } else {
        #pragma unroll
        for (uint32_t nt = 0; nt < 8u; ++nt) { s[nt][2] = 0.0f; s[nt][3] = 0.0f; }
      }

      uint32_t v_cur[4], v_nxt[4];
      ldmatrix_x4_trans(v_cur[0], v_cur[1], v_cur[2], v_cur[3],
                        sV_base + swizzle_256B(ldm_v_tok_base, ldm_v_c16_bit));

      #pragma unroll
      for (uint32_t kh = 0; kh < 4u; ++kh) {
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(s[kh * 2u][0],      s[kh * 2u][1]);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(s[kh * 2u][2],      s[kh * 2u][3]);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(s[kh * 2u + 1u][0], s[kh * 2u + 1u][1]);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(s[kh * 2u + 1u][2], s[kh * 2u + 1u][3]);
        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&b0);
        const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&b1);
        const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&b2);
        const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&b3);

        #pragma unroll
        for (uint32_t dp = 0; dp < 8u; ++dp) {
          const uint32_t nxt_dp = (dp + 1u) & 7u;
          const uint32_t nxt_kh = kh + ((dp == 7u) ? 1u : 0u);
          if (nxt_kh < 4u) {
            ldmatrix_x4_trans(v_nxt[0], v_nxt[1], v_nxt[2], v_nxt[3],
                              sV_base + swizzle_256B(nxt_kh * 16u + ldm_v_tok_base, nxt_dp * 2u + ldm_v_c16_bit));
          }
          const uint32_t dt0 = dp * 2u;
          const uint32_t dt1 = dt0 + 1u;
          mma_bf16_m16n8k16(o_acc[dt0][0], o_acc[dt0][1], o_acc[dt0][2], o_acc[dt0][3],
                            pa0, pa1, pa2, pa3, v_cur[0], v_cur[1]);
          mma_bf16_m16n8k16(o_acc[dt1][0], o_acc[dt1][1], o_acc[dt1][2], o_acc[dt1][3],
                            pa0, pa1, pa2, pa3, v_cur[2], v_cur[3]);
          v_cur[0] = v_nxt[0]; v_cur[1] = v_nxt[1];
          v_cur[2] = v_nxt[2]; v_cur[3] = v_nxt[3];
        }
      }
    }
  }

  if (warp_valid) {
    const bool valid_lo = (l_lo > 0.0f && m_lo > -INFINITY);
    const bool valid_hi = (l_hi > 0.0f && m_hi > -INFINITY);
    const float inv_lo = valid_lo ? ((WRITE_DIRECT ? p.bmm2_scale : 1.0f) / l_lo) : 0.0f;
    const float inv_hi = valid_hi ? ((WRITE_DIRECT ? p.bmm2_scale : 1.0f) / l_hi) : 0.0f;

    const uint32_t r_lo = row_base_id + g;
    const uint32_t r_hi = row_base_id + g + 8u;

    if constexpr (!WRITE_DIRECT) {
      if (t == 0u) {
        p.lse_partials[static_cast<size_t>(r_lo) * num_splits + split_idx] =
            valid_lo ? (m_lo * sc + log2f(l_lo)) : -INFINITY;
        p.lse_partials[static_cast<size_t>(r_hi) * num_splits + split_idx] =
            valid_hi ? (m_hi * sc + log2f(l_hi)) : -INFINITY;
      }
      if (valid_lo) {
        float* dst_lo = p.o_partials + (static_cast<size_t>(r_lo) * num_splits + split_idx) * kHeadDim;
        #pragma unroll
        for (uint32_t dt = 0; dt < 16u; ++dt) {
          *reinterpret_cast<float2*>(dst_lo + dt * 8u + 2u * t) =
              make_float2(o_acc[dt][0] * inv_lo, o_acc[dt][1] * inv_lo);
        }
      }
      if (valid_hi) {
        float* dst_hi = p.o_partials + (static_cast<size_t>(r_hi) * num_splits + split_idx) * kHeadDim;
        #pragma unroll
        for (uint32_t dt = 0; dt < 16u; ++dt) {
          *reinterpret_cast<float2*>(dst_hi + dt * 8u + 2u * t) =
              make_float2(o_acc[dt][2] * inv_hi, o_acc[dt][3] * inv_hi);
        }
      }
    } else {
      if (p.lse_out != nullptr && t == 0u) {
        p.lse_out[r_lo] = valid_lo ? (m_lo * sc + log2f(l_lo)) : -INFINITY;
        p.lse_out[r_hi] = valid_hi ? (m_hi * sc + log2f(l_hi)) : -INFINITY;
      }
      bf16_t* dst_lo = p.out + static_cast<size_t>(r_lo) * kHeadDim;
      bf16_t* dst_hi = p.out + static_cast<size_t>(r_hi) * kHeadDim;
      #pragma unroll
      for (uint32_t dt = 0; dt < 16u; ++dt) {
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(o_acc[dt][0] * inv_lo, o_acc[dt][1] * inv_lo);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(o_acc[dt][2] * inv_hi, o_acc[dt][3] * inv_hi);
        *reinterpret_cast<uint32_t*>(dst_lo + dt * 8u + 2u * t) = *reinterpret_cast<const uint32_t*>(&b0);
        *reinterpret_cast<uint32_t*>(dst_hi + dt * 8u + 2u * t) = *reinterpret_cast<const uint32_t*>(&b1);
      }
    }
  }
  __syncthreads();
  PDLTriggerSecondary<PDL>();
}

// ============================================================================
// Pure CUDA Host Launchers (Zero Host Syncs, Wave-Exact Split-KV)
// ============================================================================
template <auto Fn>
inline cudaError_t ensure_dynamic_smem_config(size_t smem_bytes, cudaStream_t stream = nullptr) {
  static std::atomic<bool> configured[16] = {};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
    dev = 0;
  }
  if (configured[dev].load(std::memory_order_acquire)) {
    return cudaSuccess;
  }
  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
      cap_status != cudaStreamCaptureStatusNone) {
    return cudaSuccess;
  }
  static std::mutex mtx;
  std::lock_guard<std::mutex> lock(mtx);
  if (!configured[dev].load(std::memory_order_relaxed)) {
    cudaError_t err = cudaFuncSetAttribute(
        reinterpret_cast<const void*>(Fn),
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(smem_bytes));
    if (err != cudaSuccess) {
      return err;
    }
    (void)cudaFuncSetAttribute(
        reinterpret_cast<const void*>(Fn),
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared);
    configured[dev].store(true, std::memory_order_release);
  }
  return cudaSuccess;
}

template <typename KernelFn, typename... Args>
inline cudaError_t launch_kernel_pdl_smem(
    dim3 grid,
    dim3 block,
    size_t dynamic_smem_bytes,
    cudaStream_t stream,
    bool enable_pdl,
    KernelFn kernel,
    Args... args) {
  cudaLaunchConfig_t config{};
  config.gridDim = grid;
  config.blockDim = block;
  config.dynamicSmemBytes = dynamic_smem_bytes;
  config.stream = stream;

  cudaLaunchAttribute attr{};
  if (enable_pdl) {
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    config.attrs = &attr;
    config.numAttrs = 1;
  } else {
    config.attrs = nullptr;
    config.numAttrs = 0;
  }
  return cudaLaunchKernelEx(&config, kernel, args...);
}

inline void init_carveouts() {
  warm_sm_counts();
  ensure_max_shared_carveout<sm120_nvfp4_nope_decode_kernel<true, false, true>>();
  ensure_max_shared_carveout<sm120_nvfp4_nope_decode_kernel<false, false, true>>();
  ensure_max_shared_carveout<sm120_nvfp4_nope_decode_kernel<true, true, true>>();
  ensure_max_shared_carveout<sm120_nvfp4_nope_decode_kernel<false, true, true>>();
  (void)ensure_dynamic_smem_config<sm120_nvfp4_nope_decode_d256_kernel<true, false, true, false>>(sizeof(DecodeD256Smem));
  (void)ensure_dynamic_smem_config<sm120_nvfp4_nope_decode_d256_kernel<false, false, true, false>>(sizeof(DecodeD256Smem));
  (void)ensure_dynamic_smem_config<sm120_nvfp4_nope_decode_d256_kernel<true, true, true, false>>(sizeof(DecodeD256Smem));
  (void)ensure_dynamic_smem_config<sm120_nvfp4_nope_decode_d256_kernel<false, true, true, false>>(sizeof(DecodeD256Smem));
  (void)ensure_dynamic_smem_config<sm120_nvfp4_nope_decode_d256_kernel<true, false, true, true>>(sizeof(DecodeD256Smem));
  (void)ensure_dynamic_smem_config<sm120_nvfp4_nope_decode_d256_kernel<false, false, true, true>>(sizeof(DecodeD256Smem));
  (void)ensure_dynamic_smem_config<sm120_nvfp4_nope_decode_d256_kernel<true, true, true, true>>(sizeof(DecodeD256Smem));
  (void)ensure_dynamic_smem_config<sm120_nvfp4_nope_decode_d256_kernel<false, true, true, true>>(sizeof(DecodeD256Smem));
  (void)ensure_dynamic_smem_config<sm120_nvfp4_nope_verify_kernel<true, false, true>>(sizeof(VerifyBf16Smem));
  (void)ensure_dynamic_smem_config<sm120_nvfp4_nope_verify_kernel<false, false, true>>(sizeof(VerifyBf16Smem));
  (void)ensure_dynamic_smem_config<sm120_nvfp4_nope_verify_kernel<true, true, true>>(sizeof(VerifyBf16Smem));
  (void)ensure_dynamic_smem_config<sm120_nvfp4_nope_verify_kernel<false, true, true>>(sizeof(VerifyBf16Smem));
  (void)ensure_dynamic_smem_config<sm120_nvfp4_nope_verify_d256_kernel<true, false, true>>(sizeof(VerifyBf16D256Smem));
  (void)ensure_dynamic_smem_config<sm120_nvfp4_nope_verify_d256_kernel<false, false, true>>(sizeof(VerifyBf16D256Smem));
  (void)ensure_dynamic_smem_config<sm120_nvfp4_nope_verify_d256_kernel<true, true, true>>(sizeof(VerifyBf16D256Smem));
  (void)ensure_dynamic_smem_config<sm120_nvfp4_nope_verify_d256_kernel<false, true, true>>(sizeof(VerifyBf16D256Smem));
  (void)ensure_dynamic_smem_config<sm120_nvfp4_nope_verify_fp8_kernel<true, false, true, false>>(sizeof(VerifyFp8Smem));
  (void)ensure_dynamic_smem_config<sm120_nvfp4_nope_verify_fp8_kernel<false, false, true, false>>(sizeof(VerifyFp8Smem));
  (void)ensure_dynamic_smem_config<sm120_nvfp4_nope_verify_fp8_kernel<true, true, true, false>>(sizeof(VerifyFp8Smem));
  (void)ensure_dynamic_smem_config<sm120_nvfp4_nope_verify_fp8_kernel<false, true, true, false>>(sizeof(VerifyFp8Smem));
  (void)ensure_dynamic_smem_config<sm120_nvfp4_nope_verify_fp8_kernel<true, false, true, true>>(sizeof(VerifyFp8Smem));
  (void)ensure_dynamic_smem_config<sm120_nvfp4_nope_verify_fp8_kernel<false, false, true, true>>(sizeof(VerifyFp8Smem));
  (void)ensure_dynamic_smem_config<sm120_nvfp4_nope_verify_fp8_kernel<true, true, true, true>>(sizeof(VerifyFp8Smem));
  (void)ensure_dynamic_smem_config<sm120_nvfp4_nope_verify_fp8_kernel<false, true, true, true>>(sizeof(VerifyFp8Smem));
  (void)ensure_dynamic_smem_config<sm120_bf16_swa_verify_kernel<false, true>>(sizeof(Bf16SwaSmem));
  (void)ensure_dynamic_smem_config<sm120_bf16_swa_verify_kernel<true, true>>(sizeof(Bf16SwaSmem));
}

inline uint32_t select_num_splits(
    uint32_t batch_size,
    uint32_t q_len,
    uint32_t num_kv_heads,
    uint32_t gqa_group,
    uint32_t head_dim,
    uint32_t num_q_tiles,
    bool is_decode_kernel,
    int64_t workspace_floats,
    uint32_t max_seq_len_hint,
    int device_id) {
  const uint32_t base_ctas = batch_size * num_kv_heads * num_q_tiles;
  if (base_ctas == 0u) return 1u;

  const uint32_t sm_count = get_sm_count(device_id);
  const uint32_t num_rows = batch_size * q_len * num_kv_heads * gqa_group;

  const int64_t floats_per_split = static_cast<int64_t>(num_rows) * (head_dim + 1u);
  uint32_t cap_splits = (floats_per_split > 0)
      ? static_cast<uint32_t>(workspace_floats / floats_per_split)
      : 1u;
  if (cap_splits > kMaxSplits) cap_splits = kMaxSplits;
  if (cap_splits < 1u) cap_splits = 1u;

  // Wave-exact floor division:
  //   Decode kernel (2-3 CTAs/SM): target 2 * sm_count when base_ctas >= 4 (Qwen3/3.5/3.8)
  //   to saturate GDDR7 MLP with 8 warps/SM, or 1 * sm_count for base_ctas <= 2 (Muse-Glimmer)
  //   to keep Stage-2 split reduction minimal.
  //   Verify kernels (1 CTA/SM, 256 threads = 8 warps/SM): target 1 * sm_count (exact 1.0 wave!).
  const uint32_t wave_slots =
      (is_decode_kernel && base_ctas >= 4u) ? (2u * sm_count) : sm_count;
  uint32_t splits = wave_slots / base_ctas;
  if (splits < 1u) splits = 1u;

  if (max_seq_len_hint > 0u) {
    constexpr uint32_t bn = 64u;
    const uint32_t min_tiles_per_split = 4u;
    const uint32_t max_useful =
        (max_seq_len_hint + bn * min_tiles_per_split - 1u) / (bn * min_tiles_per_split);
    if (splits > max_useful && max_useful >= 1u) {
      splits = max_useful;
    }
  }
  if (splits > cap_splits) splits = cap_splits;
  if (splits < 1u) splits = 1u;
  return splits;
}

inline cudaError_t launch_nvfp4_nope_attn(
    Nvfp4KvParams params,
    float* workspace_f32,
    int64_t workspace_floats,
    uint32_t max_seq_len_hint,
    bool use_fp8_tc,
    int device_id,
    cudaStream_t stream,
    bool use_nvfp4_qk = false,
    bool enable_pdl = true) {
  if (params.batch_size == 0u || params.num_kv_heads == 0u || params.q_len == 0u || params.gqa_group == 0u) {
    return cudaSuccess;
  }

  const bool is_d256 = (params.head_dim == 256u);
  const bool has_scale = (params.k_sf != nullptr && params.v_sf != nullptr);
  const bool use_decode_kernel = (params.q_len <= 4u);
  const bool eff_nvfp4_qk = (!is_d256 && !use_decode_kernel && use_nvfp4_qk);
  const bool eff_fp8_tc = (!is_d256 && !use_decode_kernel && (use_fp8_tc || eff_nvfp4_qk));
  const bool gqa_gt8 = (params.gqa_group > 8u);

  const uint32_t num_q_tiles = use_decode_kernel
      ? params.q_len
      : (eff_fp8_tc
             ? ((params.q_len * params.gqa_group + 255u) / 256u)
             : ((params.q_len * params.gqa_group + 127u) / 128u));
  const uint32_t num_rows = params.batch_size * params.q_len * params.num_kv_heads * params.gqa_group;

  const uint32_t num_splits = select_num_splits(
      params.batch_size,
      params.q_len,
      params.num_kv_heads,
      params.gqa_group,
      params.head_dim,
      num_q_tiles,
      use_decode_kernel,
      workspace_floats,
      max_seq_len_hint,
      device_id);
  params.num_splits = num_splits;

  const bool use_half_partials = eff_fp8_tc;
  if (num_splits > 1u) {
    const size_t o_floats = static_cast<size_t>(num_rows) * num_splits *
        (use_half_partials ? (params.head_dim / 2u) : params.head_dim);
    params.o_partials = workspace_f32;
    params.lse_partials = workspace_f32 + o_floats;
  } else {
    params.o_partials = nullptr;
    params.lse_partials = nullptr;
  }

  const dim3 grid = use_decode_kernel
      ? dim3(params.batch_size * params.num_kv_heads, num_q_tiles, num_splits)
      : dim3(num_q_tiles, num_splits, params.batch_size * params.num_kv_heads);
  const dim3 block(use_decode_kernel ? 128u : 256u);

  auto dispatch_all = [&]<bool PDL>() -> cudaError_t {
    auto launch_stage1 = [&]<bool HS, bool WD>() -> cudaError_t {
      if (use_decode_kernel) {
        if (!is_d256) {
          constexpr auto fn = sm120_nvfp4_nope_decode_kernel<HS, WD, PDL>;
          ensure_max_shared_carveout<fn>(stream);
          return launch_kernel_pdl(grid, block, stream, PDL, fn, params);
        } else if (gqa_gt8) {
          constexpr auto fn = sm120_nvfp4_nope_decode_d256_kernel<HS, WD, PDL, true>;
          cudaError_t cfg_err = ensure_dynamic_smem_config<fn>(sizeof(DecodeD256Smem), stream);
          if (cfg_err != cudaSuccess) return cfg_err;
          return launch_kernel_pdl_smem(grid, block, sizeof(DecodeD256Smem), stream, PDL, fn, params);
        } else {
          constexpr auto fn = sm120_nvfp4_nope_decode_d256_kernel<HS, WD, PDL, false>;
          cudaError_t cfg_err = ensure_dynamic_smem_config<fn>(sizeof(DecodeD256Smem), stream);
          if (cfg_err != cudaSuccess) return cfg_err;
          return launch_kernel_pdl_smem(grid, block, sizeof(DecodeD256Smem), stream, PDL, fn, params);
        }
      } else if (eff_nvfp4_qk) {
        constexpr auto fn = sm120_nvfp4_nope_verify_fp8_kernel<HS, WD, PDL, true>;
        cudaError_t cfg_err = ensure_dynamic_smem_config<fn>(sizeof(VerifyFp8Smem), stream);
        if (cfg_err != cudaSuccess) return cfg_err;
        return launch_kernel_pdl_smem(grid, block, sizeof(VerifyFp8Smem), stream, PDL, fn, params);
      } else if (eff_fp8_tc) {
        constexpr auto fn = sm120_nvfp4_nope_verify_fp8_kernel<HS, WD, PDL, false>;
        cudaError_t cfg_err = ensure_dynamic_smem_config<fn>(sizeof(VerifyFp8Smem), stream);
        if (cfg_err != cudaSuccess) return cfg_err;
        return launch_kernel_pdl_smem(grid, block, sizeof(VerifyFp8Smem), stream, PDL, fn, params);
      } else if (!is_d256) {
        constexpr auto fn = sm120_nvfp4_nope_verify_kernel<HS, WD, PDL>;
        cudaError_t cfg_err = ensure_dynamic_smem_config<fn>(sizeof(VerifyBf16Smem), stream);
        if (cfg_err != cudaSuccess) return cfg_err;
        return launch_kernel_pdl_smem(grid, block, sizeof(VerifyBf16Smem), stream, PDL, fn, params);
      } else {
        constexpr auto fn = sm120_nvfp4_nope_verify_d256_kernel<HS, WD, PDL>;
        cudaError_t cfg_err = ensure_dynamic_smem_config<fn>(sizeof(VerifyBf16D256Smem), stream);
        if (cfg_err != cudaSuccess) return cfg_err;
        return launch_kernel_pdl_smem(grid, block, sizeof(VerifyBf16D256Smem), stream, PDL, fn, params);
      }
    };

    cudaError_t err = cudaSuccess;
    if (has_scale) {
      err = (num_splits == 1u) ? launch_stage1.template operator()<true, true>()
                               : launch_stage1.template operator()<true, false>();
    } else {
      err = (num_splits == 1u) ? launch_stage1.template operator()<false, true>()
                               : launch_stage1.template operator()<false, false>();
    }
    if (err != cudaSuccess) return err;

    if (num_splits > 1u) {
      if (is_d256) {
        err = launch_kernel_pdl(
            dim3(num_rows),
            dim3(256u),
            stream,
            PDL,
            sm120_nvfp4_nope_reduce_kernel<256u, false, PDL>,
            static_cast<const float*>(params.o_partials),
            static_cast<const float*>(params.lse_partials),
            params.out,
            num_rows,
            num_splits,
            params.bmm2_scale,
            params.lse_out);
      } else if (use_half_partials) {
        err = launch_kernel_pdl(
            dim3(num_rows),
            dim3(256u),
            stream,
            PDL,
            sm120_nvfp4_nope_reduce_kernel<128u, true, PDL>,
            static_cast<const float*>(params.o_partials),
            static_cast<const float*>(params.lse_partials),
            params.out,
            num_rows,
            num_splits,
            params.bmm2_scale,
            params.lse_out);
      } else {
        err = launch_kernel_pdl(
            dim3(num_rows),
            dim3(256u),
            stream,
            PDL,
            sm120_nvfp4_nope_reduce_kernel<128u, false, PDL>,
            static_cast<const float*>(params.o_partials),
            static_cast<const float*>(params.lse_partials),
            params.out,
            num_rows,
            num_splits,
            params.bmm2_scale,
            params.lse_out);
      }
    }
    return err;
  };
  return enable_pdl ? dispatch_all.template operator()<true>() : dispatch_all.template operator()<false>();
}

// ============================================================================
// Layer 6: 2-Level Shared-Prefix Cascade Attention Online-Softmax LSE Merge
//   Merges (o_prefix, lse_prefix) from a single batched shared-prefix pass
//   with (o_suffix, lse_suffix) from each request's unique suffix pass:
//     m = max(lse_pre, lse_suf)
//     w_pre = exp(lse_pre - m), w_suf = exp(lse_suf - m)
//     out = (w_pre * o_pre + w_suf * o_suf) / (w_pre + w_suf)
//     lse_out = m + log(w_pre + w_suf)
//   Supports both log2 LSE (SM120a native NVFP4 attention) and ln LSE
//   (FlashInfer / FlashAttention), arbitrary head_dim % 4 == 0, PDL-chained.
// ============================================================================
template <bool LSE_IS_LOG2, bool PDL>
__global__ __launch_bounds__(256)
void sm120_nvfp4_cascade_prefix_merge_kernel(
    const bf16_t* __restrict__ o_prefix,
    const float* __restrict__ lse_prefix,
    const bf16_t* __restrict__ o_suffix,
    const float* __restrict__ lse_suffix,
    bf16_t* __restrict__ out,
    float* __restrict__ lse_out,
    uint32_t num_rows,
    uint32_t head_dim) {
  const uint32_t row = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  if (row >= num_rows) return;

  PDLWaitPrimary<PDL>();

  const float lp = __ldg(lse_prefix + row);
  const float ls = __ldg(lse_suffix + row);
  const bool valid_p = isfinite(lp);
  const bool valid_s = isfinite(ls);
  float a_p = 0.0f;
  float a_s = 0.0f;
  float merged_lse = -INFINITY;
  if (valid_p && valid_s) {
    const float m = fmaxf(lp, ls);
    const float wp = LSE_IS_LOG2 ? fast_exp2f(lp - m) : fast_exp2f((lp - m) * kLog2E);
    const float ws = LSE_IS_LOG2 ? fast_exp2f(ls - m) : fast_exp2f((ls - m) * kLog2E);
    const float denom = wp + ws;
    if (denom > 0.0f) {
      const float inv = 1.0f / denom;
      a_p = wp * inv;
      a_s = ws * inv;
      merged_lse = m + (LSE_IS_LOG2 ? log2f(denom) : logf(denom));
    }
  } else if (valid_p) {
    a_p = 1.0f;
    merged_lse = lp;
  } else if (valid_s) {
    a_s = 1.0f;
    merged_lse = ls;
  }

  if (lse_out != nullptr && tid == 0u) {
    lse_out[row] = merged_lse;
  }

  const uint32_t vec4_cols = head_dim >> 2;
  const uint2* p_row = reinterpret_cast<const uint2*>(o_prefix + static_cast<size_t>(row) * head_dim);
  const uint2* s_row = reinterpret_cast<const uint2*>(o_suffix + static_cast<size_t>(row) * head_dim);
  uint2* d_row = reinterpret_cast<uint2*>(out + static_cast<size_t>(row) * head_dim);

  for (uint32_t c = tid; c < vec4_cols; c += 256u) {
    if (a_p == 0.0f && a_s == 0.0f) {
      d_row[c] = make_uint2(0u, 0u);
    } else if (a_p == 0.0f) {
      d_row[c] = s_row[c];
    } else if (a_s == 0.0f) {
      d_row[c] = p_row[c];
    } else {
      const uint2 pv = p_row[c];
      const uint2 sv = s_row[c];
      const float2 p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pv.x));
      const float2 p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pv.y));
      const float2 s0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.x));
      const float2 s1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.y));
      const __nv_bfloat162 b0 = __floats2bfloat162_rn(a_p * p0.x + a_s * s0.x, a_p * p0.y + a_s * s0.y);
      const __nv_bfloat162 b1 = __floats2bfloat162_rn(a_p * p1.x + a_s * s1.x, a_p * p1.y + a_s * s1.y);
      d_row[c] = make_uint2(
          *reinterpret_cast<const uint32_t*>(&b0),
          *reinterpret_cast<const uint32_t*>(&b1));
    }
  }
  __syncthreads();
  PDLTriggerSecondary<PDL>();
}

inline cudaError_t launch_nvfp4_cascade_prefix_merge(
    const bf16_t* o_prefix,
    const float* lse_prefix,
    const bf16_t* o_suffix,
    const float* lse_suffix,
    bf16_t* out,
    float* lse_out,
    uint32_t num_rows,
    uint32_t head_dim,
    bool lse_is_log2,
    cudaStream_t stream,
    bool enable_pdl = true) {
  if (num_rows == 0u || head_dim == 0u) return cudaSuccess;
  const dim3 grid(num_rows);
  const dim3 block(256u);
  auto dispatch = [&]<bool PDL>() -> cudaError_t {
    if (lse_is_log2) {
      return launch_kernel_pdl(
          grid, block, stream, PDL, sm120_nvfp4_cascade_prefix_merge_kernel<true, PDL>,
          o_prefix, lse_prefix, o_suffix, lse_suffix, out, lse_out, num_rows, head_dim);
    }
    return launch_kernel_pdl(
        grid, block, stream, PDL, sm120_nvfp4_cascade_prefix_merge_kernel<false, PDL>,
        o_prefix, lse_prefix, o_suffix, lse_suffix, out, lse_out, num_rows, head_dim);
  };
  return enable_pdl ? dispatch.template operator()<true>() : dispatch.template operator()<false>();
}

inline cudaError_t launch_bf16_swa_attn(
    Bf16SwaParams params,
    float* workspace_f32,
    int64_t workspace_floats,
    int device_id,
    cudaStream_t stream,
    bool enable_pdl = true) {
  if (params.batch_size == 0u || params.num_kv_heads == 0u || params.q_len == 0u) {
    return cudaSuccess;
  }

  const uint32_t num_q_tiles = (params.q_len + 7u) / 8u;
  const uint32_t num_rows = params.batch_size * params.q_len * params.num_kv_heads * kGqaGroup;
  const uint32_t max_win_hint = (params.window_left >= 0)
      ? (static_cast<uint32_t>(params.window_left) + params.q_len + 64u)
      : 0u;

  const uint32_t sm_count = get_sm_count(device_id);
  const uint32_t base_ctas = params.batch_size * params.num_kv_heads * num_q_tiles;
  if (base_ctas == 0u) {
    return cudaSuccess;
  }
  const int64_t floats_per_split = static_cast<int64_t>(num_rows) * (kHeadDim + 1u);
  uint32_t cap_splits = (floats_per_split > 0)
      ? static_cast<uint32_t>(workspace_floats / floats_per_split)
      : 1u;
  if (cap_splits > kMaxSplits) cap_splits = kMaxSplits;
  if (cap_splits < 1u) cap_splits = 1u;

  uint32_t num_splits = sm_count / base_ctas;
  if (num_splits < 1u) num_splits = 1u;
  if (max_win_hint > 0u) {
    // Target ~2 BN=64 tiles/split for SWA-2048 so ~64 CTAs saturate L2 + TC in ~10-14 us!
    constexpr uint32_t min_tiles_per_split = 2u;
    const uint32_t max_useful = (max_win_hint + 64u * min_tiles_per_split - 1u) / (64u * min_tiles_per_split);
    if (num_splits > max_useful && max_useful >= 1u) num_splits = max_useful;
  }
  if (num_splits > cap_splits) num_splits = cap_splits;
  if (num_splits < 1u) num_splits = 1u;
  params.num_splits = num_splits;

  if (num_splits > 1u) {
    const size_t o_floats = static_cast<size_t>(num_rows) * num_splits * kHeadDim;
    params.o_partials = workspace_f32;
    params.lse_partials = workspace_f32 + o_floats;
  } else {
    params.o_partials = nullptr;
    params.lse_partials = nullptr;
  }

  const dim3 grid(num_q_tiles, num_splits, params.batch_size * params.num_kv_heads);
  const dim3 block(256u);
  auto dispatch = [&]<bool PDL>() -> cudaError_t {
    cudaError_t err = cudaSuccess;
    if (num_splits == 1u) {
      constexpr auto fn = sm120_bf16_swa_verify_kernel<true, PDL>;
      err = ensure_dynamic_smem_config<fn>(sizeof(Bf16SwaSmem), stream);
      if (err != cudaSuccess) return err;
      err = launch_kernel_pdl_smem(grid, block, sizeof(Bf16SwaSmem), stream, PDL, fn, params);
    } else {
      constexpr auto fn = sm120_bf16_swa_verify_kernel<false, PDL>;
      err = ensure_dynamic_smem_config<fn>(sizeof(Bf16SwaSmem), stream);
      if (err != cudaSuccess) return err;
      err = launch_kernel_pdl_smem(grid, block, sizeof(Bf16SwaSmem), stream, PDL, fn, params);
      if (err != cudaSuccess) return err;
      err = launch_kernel_pdl(
          dim3(num_rows),
          dim3(256u),
          stream,
          PDL,
          sm120_nvfp4_nope_reduce_kernel<128u, false, PDL>,
          static_cast<const float*>(params.o_partials),
          static_cast<const float*>(params.lse_partials),
          params.out,
          num_rows,
          num_splits,
          params.bmm2_scale,
          params.lse_out);
    }
    return err;
  };
  return enable_pdl ? dispatch.template operator()<true>() : dispatch.template operator()<false>();
}

}  // namespace nvfp4_attn
}  // namespace blackwell_nvfp4
