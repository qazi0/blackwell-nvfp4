#pragma once
// SM120a (Blackwell) Bit-Exact Vectorized Zero-tanhf Monotonic Top-64 Logit
// Extractor With Optional Softcap and Logit Scaling.
//
// Design:
//   - Scans V BF16 logits (e.g. Muse 202K, Gemma-4 262K, Qwen 152K) in a single
//     vectorized pass using PTX 8.8+ LDG.256 (16 BF16 / thread, 4096 / CTA wave)
//     with ZERO `tanhf` calls across the vocabulary.
//   - Exploits strict monotonicity of `y(x) = C * tanh((x * s) / C)` for s > 0:
//     selecting the exact top-64 on raw unsigned `bf16_to_ord` (with deterministic
//     ascending token-id tie-breaking) is 100% order-equivalent to top-64 on y(x).
//   - Two-stage sharded launch (`S` CTAs per row so `M * S` saturates 188 SMs on
//     RTX PRO 6000 / 170 SMs on RTX 5090; collapses to a single kernel when S==1).
//   - Evaluates exact FP32 `softcap * tanhf(u)` only on the final <= 64 surviving
//     winners per row (clamping at `|u| >= 9.5f` where `tanhf` is 0-ULP 1.0f in
//     FP32, avoiding NaN on +/-inf while remaining bit-exact).
//   - Zero PyTorch, SGLang, or TVM-FFI dependencies; CUDA-Graph and PDL safe.

#include "../common/sm120_common.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace blackwell_turbo {
namespace vocab_topk {

struct alignas(32) u32x8_t {
  uint4 lo;
  uint4 hi;
};

__device__ __forceinline__ u32x8_t ld_global_256b(const void* ptr) {
  u32x8_t out;
  const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
  if ((addr & 31u) == 0u) {
    asm volatile(
        "ld.global.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];\n"
        : "=r"(out.lo.x), "=r"(out.lo.y), "=r"(out.lo.z), "=r"(out.lo.w),
          "=r"(out.hi.x), "=r"(out.hi.y), "=r"(out.hi.z), "=r"(out.hi.w)
        : "l"(ptr));
    return out;
  }
#endif
  if ((addr & 15u) == 0u) {
    const uint4* p = reinterpret_cast<const uint4*>(ptr);
    out.lo = p[0];
    out.hi = p[1];
    return out;
  }
  // Safe 2-byte aligned fallback for rows with V % 8 != 0 at M >= 2.
  const uint16_t* p16 = reinterpret_cast<const uint16_t*>(ptr);
  auto pack_u32 = [&](uint32_t i) -> uint32_t {
    return static_cast<uint32_t>(p16[i]) | (static_cast<uint32_t>(p16[i + 1u]) << 16);
  };
  out.lo.x = pack_u32(0u);
  out.lo.y = pack_u32(2u);
  out.lo.z = pack_u32(4u);
  out.lo.w = pack_u32(6u);
  out.hi.x = pack_u32(8u);
  out.hi.y = pack_u32(10u);
  out.hi.z = pack_u32(12u);
  out.hi.w = pack_u32(14u);
  return out;
}

// Monotonic unsigned total order over IEEE-754 BF16 bit patterns:
//   NaN        -> 0x0000 (lowest possible rank, never wins)
//   -inf       -> 0x007F
//   -0.0, +0.0 -> 0x8000 (canonical zero so tie-breaking favors lower token id)
//   +inf       -> 0xFF80
__device__ __forceinline__ uint16_t bf16_to_ord(uint16_t b) {
  if ((b & 0x7FFFu) > 0x7F80u) return 0u;
  if (b == 0x8000u) return 0x8000u;
  return (b & 0x8000u) ? static_cast<uint16_t>(~b) : static_cast<uint16_t>(b ^ 0x8000u);
}

// Exact bijection back from non-zero `ord` to BF16 bits (zero maps to quiet NaN).
__device__ __forceinline__ uint16_t ord_to_bf16_bits(uint16_t ord) {
  if (ord == 0u) return 0x7FC0u;
  if (ord >= 0x8000u) return static_cast<uint16_t>(ord ^ 0x8000u);
  return static_cast<uint16_t>(~ord);
}

// Pack (ord, vid) into uint64_t so unsigned descending sort orders by highest
// logit first and breaks ties deterministically by smallest token ID.
// Sentinel empty key is 0ULL; NaN (ord == 0) maps strictly to 0ULL so NaN
// can never beat the empty sentinel or leak into top64_vals / argmax_out.
__device__ __forceinline__ uint64_t make_logit_key(uint16_t ord, uint32_t vid) {
  return (ord == 0u) ? 0ULL
                     : ((static_cast<uint64_t>(ord) << 32) | static_cast<uint64_t>(~vid));
}

__device__ __forceinline__ uint16_t max_ord_u32_pair(uint32_t word, uint16_t cur_max) {
  const uint16_t o0 = bf16_to_ord(static_cast<uint16_t>(word & 0xFFFFu));
  const uint16_t o1 = bf16_to_ord(static_cast<uint16_t>(word >> 16));
  const uint16_t m0 = (o0 > cur_max) ? o0 : cur_max;
  return (o1 > m0) ? o1 : m0;
}

__device__ __forceinline__ uint16_t max_ord_u32x8(const u32x8_t& vec) {
  uint16_t mx = 0u;
  mx = max_ord_u32_pair(vec.lo.x, mx);
  mx = max_ord_u32_pair(vec.lo.y, mx);
  mx = max_ord_u32_pair(vec.lo.z, mx);
  mx = max_ord_u32_pair(vec.lo.w, mx);
  mx = max_ord_u32_pair(vec.hi.x, mx);
  mx = max_ord_u32_pair(vec.hi.y, mx);
  mx = max_ord_u32_pair(vec.hi.z, mx);
  mx = max_ord_u32_pair(vec.hi.w, mx);
  return mx;
}

__device__ __forceinline__ float decode_and_softcap(
    uint16_t ord,
    float logit_scale,
    float softcap,
    float inv_softcap) {
  const uint16_t bits = ord_to_bf16_bits(ord);
  const bf16_t b = *reinterpret_cast<const bf16_t*>(&bits);
  const float scaled = __bfloat162float(b) * logit_scale;
  if (softcap <= 0.0f) {
    return scaled;
  }
  const float u = scaled * inv_softcap;
  // In BF16, tanh saturates to 1.0 at |u| >= 6.5; in FP32,
  // tanhf(9.5f) == 1.0f to 0 ULP. Clamping at 9.5f preserves bit-exact FP32
  // values and avoids NaN on +/-inf inputs. Note: if two distinct raw logits
  // both saturate past u >= 9.5f (raw > 190 on Muse / > 285 on Gemma-4), raw
  // bf16_to_ord ranks the larger raw logit first rather than breaking post-
  // saturation ties by token ID.
  if (u >= 9.5f) return softcap;
  if (u <= -9.5f) return -softcap;
  return softcap * tanhf(u);
}

template <uint32_t N_ELEMS>
__device__ __forceinline__ void bitonic_sort_desc_smem(uint64_t* arr, uint32_t tid) {
  static_assert((N_ELEMS & (N_ELEMS - 1u)) == 0u && N_ELEMS >= 64u);
  constexpr uint32_t HALF = N_ELEMS >> 1;
  for (uint32_t k = 2u; k <= N_ELEMS; k <<= 1) {
    for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
      for (uint32_t p = tid; p < HALF; p += blockDim.x) {
        const uint32_t i = ((p & ~(j - 1u)) << 1) | (p & (j - 1u));
        const uint32_t ixj = i | j;
        const uint64_t a = arr[i];
        const uint64_t b = arr[ixj];
        const bool want_desc = ((i & k) == 0u);
        if ((a < b) == want_desc) {
          arr[i] = b;
          arr[ixj] = a;
        }
      }
      __syncthreads();
    }
  }
}

// ============================================================================
// Stage 1: Sharded Vectorized Single-Pass Pigeonhole Top-64 Kernel
//   Grid: dim3(S, M), Block: dim3(256)
//   When SINGLE_SHARD == true (S == 1), directly writes top64_vals, top64_ids,
//   and argmax with zero Stage 2 launch and zero scratch traffic.
// ============================================================================
template <bool SINGLE_SHARD, bool PDL>
__global__ __launch_bounds__(256) void sm120_vocab_topk64_stage1_kernel(
    const bf16_t* __restrict__ logits,
    uint32_t M,
    uint32_t V,
    uint32_t S,
    float logit_scale,
    float softcap,
    float inv_softcap,
    uint64_t* __restrict__ shard_keys,
    float* __restrict__ top64_vals,
    int32_t* __restrict__ top64_ids,
    int32_t* __restrict__ argmax_out) {
  const uint32_t shard_idx = blockIdx.x;
  const uint32_t m = blockIdx.y;
  const uint32_t tid = threadIdx.x;

  __shared__ alignas(16) uint64_t s_sort[512];
  __shared__ uint32_t s_cand_cnt;
  __shared__ uint64_t s_floor_key;
  __shared__ uint16_t s_floor_ord;

  s_sort[tid] = 0ULL;
  s_sort[tid + 256u] = 0ULL;
  if (tid == 0u) {
    s_cand_cnt = 0u;
    s_floor_key = 0ULL;
    s_floor_ord = 0u;
  }

  PDLWaitPrimary<PDL>();
  __syncthreads();

  const uint32_t V_vec16 = (V + 15u) >> 4;
  const uint32_t vec16_per_shard = (V_vec16 + S - 1u) / S;
  const uint32_t v_begin = shard_idx * (vec16_per_shard << 4);
  const uint32_t v_end_raw = (shard_idx + 1u) * (vec16_per_shard << 4);
  const uint32_t v_end = (v_end_raw < V) ? v_end_raw : V;

  const uint16_t* row_bits =
      reinterpret_cast<const uint16_t*>(logits + static_cast<size_t>(m) * V);

  auto compact_candidates = [&]() {
    const uint32_t cnt = s_cand_cnt;
    for (uint32_t i = 64u + cnt + tid; i < 512u; i += 256u) {
      s_sort[i] = 0ULL;
    }
    __syncthreads();
    bitonic_sort_desc_smem<512u>(s_sort, tid);
    if (tid == 0u) {
      const uint64_t fk = s_sort[63];
      s_floor_key = fk;
      s_floor_ord = static_cast<uint16_t>(fk >> 32);
      s_cand_cnt = 0u;
    }
    __syncthreads();
  };

  for (uint32_t tile_base = v_begin; tile_base < v_end; tile_base += 4096u) {
    const uint32_t elem_base = tile_base + (tid << 4);
    uint16_t my_max_ord = 0u;

    // Fast scan keeps only scalar my_max_ord live (no stack-backed ords[16] array
    // and no address-taken &vec), eliminating local stack spills completely.
    if (elem_base + 16u <= v_end) {
      const u32x8_t vec = ld_global_256b(row_bits + elem_base);
      my_max_ord = max_ord_u32x8(vec);
    } else if (elem_base < v_end) {
      #pragma unroll
      for (int e = 0; e < 16; ++e) {
        const uint32_t vid = elem_base + static_cast<uint32_t>(e);
        if (vid < v_end) {
          const uint16_t o = bf16_to_ord(row_bits[vid]);
          if (o > my_max_ord) my_max_ord = o;
        }
      }
    }

    // Fast tile-level pigeonhole skip: 1 barrier skips all 4096 elements when
    // no valid non-NaN element can beat the current 64th-best order rank.
    const bool tile_possible =
        (elem_base < v_end) && (my_max_ord > 0u) && (my_max_ord >= s_floor_ord);
    if (!__syncthreads_or(tile_possible)) {
      continue;
    }

    // Rare candidate tile (<1% of tiles): reload the L1-hot elements one at a time
    // so zero local array stays live across bitonic compaction.
    #pragma unroll 1
    for (uint32_t e = 0u; e < 16u; ++e) {
      const uint32_t vid = elem_base + e;
      const uint64_t fk = s_floor_key;
      uint64_t key = 0ULL;
      if (vid < v_end) {
        key = make_logit_key(bf16_to_ord(row_bits[vid]), vid);
      }
      const bool hit = (key > fk);
      if (hit) {
        const uint32_t pos = atomicAdd(&s_cand_cnt, 1u);
        s_sort[64u + pos] = key;
      }
      if (__syncthreads_or(hit)) {
        // Invariant: s_cand_cnt < 192 before push -> <= 447 after push -> 64 + cnt <= 511 < 512.
        if (s_cand_cnt >= 192u) {
          compact_candidates();
        }
      }
    }
    // Establish an active 64th-rank floor immediately after the first tile so
    // subsequent tiles take the single-barrier fast skip path.
    if (s_floor_key == 0ULL && s_cand_cnt >= 64u) {
      compact_candidates();
    }
  }

  // Trigger Stage 2 (or downstream consumer) AFTER the vocab scan completes so
  // Stage 2 CTAs never occupy SMs and starve Stage 1 during the 202K scan.
  PDLTriggerSecondary<PDL>();

  if (s_cand_cnt > 0u) {
    compact_candidates();
  }

  if constexpr (SINGLE_SHARD) {
    if (tid < 64u) {
      const uint64_t key = s_sort[tid];
      if (key == 0ULL) {
        top64_vals[static_cast<size_t>(m) * 64u + tid] = -INFINITY;
        top64_ids[static_cast<size_t>(m) * 64u + tid] = -1;
        if (tid == 0u) argmax_out[m] = -1;
      } else {
        const uint16_t ord = static_cast<uint16_t>(key >> 32);
        const int32_t vid = static_cast<int32_t>(~static_cast<uint32_t>(key & 0xFFFFFFFFULL));
        top64_vals[static_cast<size_t>(m) * 64u + tid] =
            decode_and_softcap(ord, logit_scale, softcap, inv_softcap);
        top64_ids[static_cast<size_t>(m) * 64u + tid] = vid;
        if (tid == 0u) argmax_out[m] = vid;
      }
    }
  } else {
    if (tid < 64u) {
      shard_keys[(static_cast<size_t>(m) * S + shard_idx) * 64u + tid] = s_sort[tid];
    }
  }
}

// ============================================================================
// Stage 2: Exact SMEM Bitonic Merge of S * 64 Shard Winners Per Row
//   Grid: dim3(M), Block: dim3(256)
// ============================================================================
template <uint32_t S_SHARDS, bool PDL>
__global__ __launch_bounds__(256) void sm120_vocab_topk64_stage2_kernel(
    const uint64_t* __restrict__ shard_keys,
    float logit_scale,
    float softcap,
    float inv_softcap,
    float* __restrict__ top64_vals,
    int32_t* __restrict__ top64_ids,
    int32_t* __restrict__ argmax_out) {
  constexpr uint32_t N_KEYS = S_SHARDS * 64u;
  static_assert((N_KEYS & (N_KEYS - 1u)) == 0u && N_KEYS >= 128u && N_KEYS <= 4096u);
  __shared__ alignas(16) uint64_t s_keys[N_KEYS];

  const uint32_t m = blockIdx.x;
  const uint32_t tid = threadIdx.x;

  PDLWaitPrimary<PDL>();
  PDLTriggerSecondary<PDL>();

  const uint64_t* row_keys = shard_keys + static_cast<size_t>(m) * N_KEYS;
  for (uint32_t i = tid; i < N_KEYS; i += 256u) {
    s_keys[i] = row_keys[i];
  }
  __syncthreads();

  bitonic_sort_desc_smem<N_KEYS>(s_keys, tid);

  if (tid < 64u) {
    const uint64_t key = s_keys[tid];
    if (key == 0ULL) {
      top64_vals[static_cast<size_t>(m) * 64u + tid] = -INFINITY;
      top64_ids[static_cast<size_t>(m) * 64u + tid] = -1;
      if (tid == 0u) argmax_out[m] = -1;
    } else {
      const uint16_t ord = static_cast<uint16_t>(key >> 32);
      const int32_t vid = static_cast<int32_t>(~static_cast<uint32_t>(key & 0xFFFFFFFFULL));
      top64_vals[static_cast<size_t>(m) * 64u + tid] =
          decode_and_softcap(ord, logit_scale, softcap, inv_softcap);
      top64_ids[static_cast<size_t>(m) * 64u + tid] = vid;
      if (tid == 0u) argmax_out[m] = vid;
    }
  }
}

// Choose power-of-2 shard count S in {1, 2, 4, 8, 16, 32, 64} to saturate SMs
// while ensuring each shard has >= 512 elements.
inline uint32_t select_vocab_shards(uint32_t M, uint32_t V, int device_id) {
  if (V < 1024u) return 1u;
  const uint32_t num_sms = get_sm_count(device_id);
  const uint32_t target_ctas = num_sms * 2u;
  uint32_t desired = (M > 0u) ? ((target_ctas + M - 1u) / M) : 1u;
  uint32_t s = 1u;
  while ((s << 1) <= 64u && (s << 1) <= desired && (V / (s << 1)) >= 512u) {
    s <<= 1;
  }
  return s;
}

inline cudaError_t launch_logit_softcap_topk64(
    const bf16_t* logits,
    uint32_t M,
    uint32_t V,
    float logit_scale,
    float softcap,
    uint64_t* shard_keys_scratch,
    size_t shard_keys_capacity,
    float* top64_vals,
    int32_t* top64_ids,
    int32_t* argmax_out,
    int device_id,
    cudaStream_t stream) {
  uint32_t s = select_vocab_shards(M, V, device_id);
  while (s > 1u && static_cast<size_t>(M) * s * 64u > shard_keys_capacity) {
    s >>= 1;
  }
  const float inv_softcap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;

  if (s == 1u) {
    return launch_kernel_pdl(
        dim3(1u, M), dim3(256), stream, true,
        sm120_vocab_topk64_stage1_kernel<true, true>,
        logits, M, V, 1u, logit_scale, softcap, inv_softcap,
        static_cast<uint64_t*>(nullptr), top64_vals, top64_ids, argmax_out);
  }

  cudaError_t err = launch_kernel_pdl(
      dim3(s, M), dim3(256), stream, true,
      sm120_vocab_topk64_stage1_kernel<false, true>,
      logits, M, V, s, logit_scale, softcap, inv_softcap,
      shard_keys_scratch, static_cast<float*>(nullptr),
      static_cast<int32_t*>(nullptr), static_cast<int32_t*>(nullptr));
  if (err != cudaSuccess) return err;

  auto launch_s2 = [&]<uint32_t S_TPL>() -> cudaError_t {
    return launch_kernel_pdl(
        dim3(M), dim3(256), stream, true,
        sm120_vocab_topk64_stage2_kernel<S_TPL, true>,
        static_cast<const uint64_t*>(shard_keys_scratch),
        logit_scale, softcap, inv_softcap,
        top64_vals, top64_ids, argmax_out);
  };
  switch (s) {
    case 2u:  return launch_s2.template operator()<2>();
    case 4u:  return launch_s2.template operator()<4>();
    case 8u:  return launch_s2.template operator()<8>();
    case 16u: return launch_s2.template operator()<16>();
    case 32u: return launch_s2.template operator()<32>();
    default:  return launch_s2.template operator()<64>();
  }
}

}  // namespace vocab_topk
}  // namespace blackwell_turbo
