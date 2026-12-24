// CUDA 13.4+ Native cuBLASLt NVFP4 (M > 128 and Prefill) + Fused SwiGLU ->
// 128x4 Swizzled NVFP4 Quantization Kernel & PyTorch Bindings.
//
// Requires linking CUDA::cublasLt. Compiled WITHOUT --use_fast_math to keep
// SwiGLU activation quantization bit-exact across prefill and decode.

#include "../common/sm120_common.cuh"

#include <ATen/ATen.h>
#include <atomic>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cmath>
#include <cstdint>
#include <cublasLt.h>
#include <limits>
#include <map>
#include <mutex>
#include <torch/library.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace blackwell_nvfp4 {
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

__device__ __forceinline__ float rcp_approx(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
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

  PDLWaitPrimary<PDL>();
  PDLTriggerSecondary<PDL>();

  if (blk >= num_blocks) return;

  const size_t row_stride_gu = static_cast<size_t>(I_dim) << 1;
  const size_t row_stride_fp4 = static_cast<size_t>(I_dim) >> 1;

  for (uint32_t m = blockIdx.y; m < M_end; m += gridDim.y) {
    if constexpr (ZERO_PAD_ROWS) {
      if (m >= M) {
        out_sf[sf_offset_128x4(m, blk, K_sf_pad)] = 0u;
        continue;
      }
    }

    const bf16_t* row_ptr = gate_up + static_cast<size_t>(m) * row_stride_gu;
    const u32x8_t g_vec = ld_global_256b(row_ptr + static_cast<size_t>(blk) * 16u);
    const u32x8_t u_vec = ld_global_256b(row_ptr + static_cast<size_t>(I_dim) + static_cast<size_t>(blk) * 16u);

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

      const float y0 = (fg0.x / (1.0f + expf(-fg0.x))) * fu0.x;
      const float y1 = (fg0.y / (1.0f + expf(-fg0.y))) * fu0.y;
      const float y2 = (fg1.x / (1.0f + expf(-fg1.x))) * fu1.x;
      const float y3 = (fg1.y / (1.0f + expf(-fg1.y))) * fu1.y;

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
    out_sf[sf_offset_128x4(m, blk, K_sf_pad)] = sf_fp8.__x;
  }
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
  std::unordered_map<ShapeKey, cublasLtMatmulAlgo_t, ShapeKeyHash> algo_cache;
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
      "blackwell_nvfp4 cuBLASLt NVFP4 handle was not pre-initialized before CUDA graph "
      "capture. Call torch.ops.blackwell_nvfp4.cublaslt_nvfp4_warmup(device_index) outside "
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
      "blackwell_nvfp4 cuBLASLt NVFP4 per-stream workspace was not pre-allocated for this "
      "CUDA stream before graph capture. Call torch.ops.blackwell_nvfp4.cublaslt_nvfp4_warmup"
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

        cublasLtMatmulHeuristicResult_t p_heur{};
        int p_ret = 0;
        if (cublasLtMatmulAlgoGetHeuristic(
                state.handle, op_desc.desc, pa_desc.layout, pb_desc.layout, pc_desc.layout, pd_desc.layout,
                pref.pref, 1, &p_heur, &p_ret) != CUBLAS_STATUS_SUCCESS ||
            p_ret <= 0) {
          all_nan_free = false;
          break;
        }

        cublasStatus_t st3 = cublasLtMatmul(
            state.handle, op_desc.desc, alpha.data_ptr<float>(),
            pw_fp4.data_ptr(), pa_desc.layout, pact_fp4.data_ptr(), pb_desc.layout,
            state.d_beta_zero, pout.data_ptr(), pc_desc.layout, pout.data_ptr(), pd_desc.layout,
            &p_heur.algo, stream_workspace, CublasLtDeviceState::kWorkspaceBytes, stream);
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
  if (def_stream != cur_stream) {
    (void)get_cublaslt_stream_workspace(dev_idx, def_stream);
  }
  probe_cublaslt_null_c_support(dev_idx, state, cur_ws, cur_stream);
}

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
  // Pass 256B-aligned workspace pointer as non-null descriptor alignment placeholder;
  // cublasLtMatmulAlgoGetHeuristic never dereferences scale memory.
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

  int64_t ready = 0;
  for (size_t i = 0; i < ms.size(); ++i) {
    const int64_t M = ms[i];
    const int64_t N = ns[i];
    const int64_t K = ks[i];
    if (M < 1 || N < 16 || (N % 16 != 0) || K < 64 || (K % 64 != 0)) {
      continue;
    }
    const ShapeKey key{M, N, K};
    {
      std::lock_guard<std::mutex> lock(state.algo_mtx);
      if (state.algo_cache.find(key) != state.algo_cache.end()) {
        ++ready;
        continue;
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

    cublasLtMatmulHeuristicResult_t heur{};
    int returned_results = 0;
    const cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
        state.handle, op_desc.desc, a_desc.layout, b_desc.layout, c_desc.layout, d_desc.layout,
        pref.pref, 1, &heur, &returned_results);
    if (st == CUBLAS_STATUS_SUCCESS && returned_results > 0) {
      std::lock_guard<std::mutex> lock(state.algo_mtx);
      state.algo_cache.emplace(key, heur.algo);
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
  cublasLtMatmulAlgo_t algo{};
  bool found = false;
  {
    std::lock_guard<std::mutex> lock(state.algo_mtx);
    auto it = state.algo_cache.find(key);
    if (it != state.algo_cache.end()) {
      algo = it->second;
      found = true;
    }
  }

  if (!found) {
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool capturing =
        (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess) &&
        (cap_status != cudaStreamCaptureStatusNone);
    TORCH_CHECK(
        !capturing,
        "blackwell_nvfp4 cuBLASLt NVFP4 heuristic cache miss during CUDA graph capture for "
        "M=", M, ", N=", N, ", K=", K,
        ". Run one eager warmup call for this shape outside graph capture first.");

    ScopedPreference pref;
    BW_CUBLASLT_CHECK(cublasLtMatmulPreferenceCreate(&pref.pref));
    const size_t max_ws = CublasLtDeviceState::kWorkspaceBytes;
    BW_CUBLASLT_CHECK(cublasLtMatmulPreferenceSetAttribute(
        pref.pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws)));

    cublasLtMatmulHeuristicResult_t heur{};
    int returned_results = 0;
    BW_CUBLASLT_CHECK(cublasLtMatmulAlgoGetHeuristic(
        state.handle,
        op_desc.desc,
        a_desc.layout,
        b_desc.layout,
        c_desc.layout,
        d_desc.layout,
        pref.pref,
        1,
        &heur,
        &returned_results));
    TORCH_CHECK(
        returned_results > 0,
        "cuBLASLt returned no valid NVFP4 algorithm for M=", M, ", N=", N, ", K=", K);
    algo = heur.algo;
    std::lock_guard<std::mutex> lock(state.algo_mtx);
    state.algo_cache.emplace(key, algo);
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
  const at::Tensor gu_c = gate_up.is_contiguous() ? gate_up : gate_up.contiguous();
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

}  // namespace
}  // namespace blackwell_nvfp4

TORCH_LIBRARY_FRAGMENT(blackwell_nvfp4, m) {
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
}

TORCH_LIBRARY_IMPL(blackwell_nvfp4, CompositeImplicitAutograd, m) {
  m.impl("cublaslt_nvfp4_warmup", &blackwell_nvfp4::cublaslt_nvfp4_warmup_impl);
  m.impl("cublaslt_nvfp4_prewarm_shapes", &blackwell_nvfp4::cublaslt_nvfp4_prewarm_shapes_impl);
}

TORCH_LIBRARY_IMPL(blackwell_nvfp4, CUDA, m) {
  m.impl("cublaslt_nvfp4_gemm", &blackwell_nvfp4::cublaslt_nvfp4_gemm_cuda);
  m.impl("swiglu_to_nvfp4_swizzled", &blackwell_nvfp4::swiglu_to_nvfp4_swizzled_cuda);
}
