// PyTorch CUDA bindings for SM120a Hadamard-Rotated NVFP4-K / 2-bit Lloyd-Max V KV.
// Self-registers via TORCH_LIBRARY_FRAGMENT(blackwell_nvfp4, m) so register_ops.cpp stays untouched.

#include "../kernels/sm120_hadamard_kv.cuh"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cctype>
#include <cstdlib>
#include <optional>
#include <string>
#include <torch/library.h>

namespace blackwell_nvfp4 {
namespace {

inline bool hadamard_pdl_enabled() {
  static const bool enabled = []() {
    const char* raw = std::getenv("BLACKWELL_NVFP4_PDL");
    if (raw == nullptr || *raw == '\0') {
      return true;
    }
    std::string s(raw);
    for (char& ch : s) {
      ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return !(s == "0" || s == "false" || s == "no" || s == "off");
  }();
  return enabled;
}

inline void check_same_cuda_device(const at::Tensor& t, int dev_idx, const char* name) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.get_device() == dev_idx, name, " must be on CUDA device ", dev_idx, ", got ", t.get_device());
}

inline void check_ptr_aligned(const void* ptr, uintptr_t align_bytes, const char* name) {
  TORCH_CHECK(
      (reinterpret_cast<uintptr_t>(ptr) % align_bytes) == 0u,
      name,
      " data_ptr must be ",
      align_bytes,
      "-byte aligned");
}

inline bool is_pow2(int64_t x) {
  return x > 0 && ((x & (x - 1)) == 0);
}

inline uint32_t ctz32(uint32_t x) {
  uint32_t s = 0u;
  while ((x & 1u) == 0u) {
    x >>= 1;
    ++s;
  }
  return s;
}

void hadamard_transform_d128_cuda(
    const at::Tensor& x,
    const std::optional<at::Tensor>& signs,
    at::Tensor& out,
    bool inverse) {
  TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
  const int dev_idx = x.get_device();
  const c10::cuda::CUDAGuard guard(x.device());
  check_same_cuda_device(out, dev_idx, "out");
  TORCH_CHECK(x.is_contiguous() && x.scalar_type() == at::kBFloat16 && x.size(-1) == 128,
              "x must be contiguous BF16 [..., 128]");
  TORCH_CHECK(out.is_contiguous() && out.scalar_type() == at::kBFloat16 && out.sizes() == x.sizes(),
              "out must match x");
  check_ptr_aligned(x.data_ptr(), 8, "x");
  check_ptr_aligned(out.data_ptr(), 8, "out");
  const float* signs_ptr = nullptr;
  if (signs.has_value()) {
    check_same_cuda_device(*signs, dev_idx, "signs");
    TORCH_CHECK(signs->is_contiguous() && signs->scalar_type() == at::kFloat && signs->numel() == 128,
                "signs must be contiguous CUDA float32[128]");
    check_ptr_aligned(signs->data_ptr(), 16, "signs");
    signs_ptr = signs->data_ptr<float>();
  }
  const uint32_t num_rows = static_cast<uint32_t>(x.numel() / 128);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  C10_CUDA_CHECK(hadamard_kv::launch_hadamard_transform_d128(
      reinterpret_cast<const bf16_t*>(x.data_ptr()),
      signs_ptr,
      reinterpret_cast<bf16_t*>(out.data_ptr()),
      num_rows,
      inverse,
      stream,
      hadamard_pdl_enabled()));
}

void hadamard_quantize_kv2v_cuda(
    const at::Tensor& k_in,
    const at::Tensor& v_in,
    const std::optional<at::Tensor>& signs,
    at::Tensor& k_fp4_out,
    at::Tensor& k_sf_out,
    at::Tensor& v_q2_out,
    at::Tensor& v_scale_out) {
  TORCH_CHECK(k_in.is_cuda(), "k_in must be a CUDA tensor");
  const int dev_idx = k_in.get_device();
  const c10::cuda::CUDAGuard guard(k_in.device());
  check_same_cuda_device(v_in, dev_idx, "v_in");
  check_same_cuda_device(k_fp4_out, dev_idx, "k_fp4_out");
  check_same_cuda_device(k_sf_out, dev_idx, "k_sf_out");
  check_same_cuda_device(v_q2_out, dev_idx, "v_q2_out");
  check_same_cuda_device(v_scale_out, dev_idx, "v_scale_out");
  TORCH_CHECK(k_in.is_contiguous() && v_in.is_contiguous() &&
                  k_in.scalar_type() == at::kBFloat16 && v_in.scalar_type() == at::kBFloat16 &&
                  k_in.sizes() == v_in.sizes() && k_in.size(-1) == 128,
              "k_in and v_in must be contiguous BF16 [..., 128]");
  check_ptr_aligned(k_in.data_ptr(), 8, "k_in");
  check_ptr_aligned(v_in.data_ptr(), 8, "v_in");
  const int64_t num_rows = k_in.numel() / 128;
  TORCH_CHECK(k_fp4_out.is_contiguous() && k_fp4_out.element_size() == 1 &&
                  k_fp4_out.numel() == num_rows * 64,
              "k_fp4_out must be contiguous 8-bit [num_rows, 64]");
  TORCH_CHECK(k_sf_out.is_contiguous() && k_sf_out.element_size() == 1 &&
                  k_sf_out.numel() == num_rows * 8,
              "k_sf_out must be contiguous 8-bit [num_rows, 8]");
  TORCH_CHECK(v_q2_out.is_contiguous() && v_q2_out.element_size() == 1 &&
                  v_q2_out.numel() == num_rows * 32,
              "v_q2_out must be contiguous 8-bit [num_rows, 32]");
  TORCH_CHECK(v_scale_out.is_contiguous() &&
                  v_scale_out.scalar_type() == at::kHalf && v_scale_out.numel() == num_rows,
              "v_scale_out must be contiguous float16 [num_rows]");

  const float* signs_ptr = nullptr;
  if (signs.has_value()) {
    check_same_cuda_device(*signs, dev_idx, "signs");
    TORCH_CHECK(signs->is_contiguous() && signs->scalar_type() == at::kFloat && signs->numel() == 128,
                "signs must be contiguous CUDA float32[128]");
    check_ptr_aligned(signs->data_ptr(), 16, "signs");
    signs_ptr = signs->data_ptr<float>();
  }

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  C10_CUDA_CHECK(hadamard_kv::launch_hadamard_quantize_kv2v(
      reinterpret_cast<const bf16_t*>(k_in.data_ptr()),
      reinterpret_cast<const bf16_t*>(v_in.data_ptr()),
      signs_ptr,
      reinterpret_cast<uint8_t*>(k_fp4_out.data_ptr()),
      reinterpret_cast<uint8_t*>(k_sf_out.data_ptr()),
      reinterpret_cast<uint8_t*>(v_q2_out.data_ptr()),
      reinterpret_cast<__half*>(v_scale_out.data_ptr()),
      static_cast<uint32_t>(num_rows),
      stream,
      hadamard_pdl_enabled()));
}

void hadamard_dequantize_v2_cuda(
    const at::Tensor& v_q2,
    const at::Tensor& v_scale,
    const std::optional<at::Tensor>& signs,
    at::Tensor& v_out,
    bool inverse_wht) {
  TORCH_CHECK(v_q2.is_cuda(), "v_q2 must be a CUDA tensor");
  const int dev_idx = v_q2.get_device();
  const c10::cuda::CUDAGuard guard(v_q2.device());
  check_same_cuda_device(v_scale, dev_idx, "v_scale");
  check_same_cuda_device(v_out, dev_idx, "v_out");
  TORCH_CHECK(v_q2.is_contiguous() && v_q2.element_size() == 1 && v_q2.size(-1) == 32,
              "v_q2 must be contiguous 8-bit [..., 32]");
  const int64_t num_rows = v_q2.numel() / 32;
  TORCH_CHECK(v_scale.is_contiguous() && v_scale.scalar_type() == at::kHalf && v_scale.numel() == num_rows,
              "v_scale must be contiguous float16 [num_rows]");
  TORCH_CHECK(v_out.is_contiguous() && v_out.scalar_type() == at::kBFloat16 && v_out.numel() == num_rows * 128,
              "v_out must be contiguous BF16 [num_rows, 128]");
  check_ptr_aligned(v_out.data_ptr(), 8, "v_out");

  const float* signs_ptr = nullptr;
  if (signs.has_value()) {
    check_same_cuda_device(*signs, dev_idx, "signs");
    TORCH_CHECK(signs->is_contiguous() && signs->scalar_type() == at::kFloat && signs->numel() == 128,
                "signs must be contiguous CUDA float32[128]");
    check_ptr_aligned(signs->data_ptr(), 16, "signs");
    signs_ptr = signs->data_ptr<float>();
  }

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  C10_CUDA_CHECK(hadamard_kv::launch_hadamard_dequantize_v2(
      reinterpret_cast<const uint8_t*>(v_q2.data_ptr()),
      reinterpret_cast<const __half*>(v_scale.data_ptr()),
      signs_ptr,
      reinterpret_cast<bf16_t*>(v_out.data_ptr()),
      static_cast<uint32_t>(num_rows),
      inverse_wht,
      stream,
      hadamard_pdl_enabled()));
}

void hadamard_kv2v_decode_attn_cuda(
    const at::Tensor& q,
    const at::Tensor& k_fp4,
    const at::Tensor& k_sf,
    const at::Tensor& v_q2,
    const at::Tensor& v_scale,
    const std::optional<at::Tensor>& signs,
    const at::Tensor& block_tables,
    const at::Tensor& seq_lens,
    at::Tensor& workspace,
    at::Tensor& out,
    int64_t q_len,
    int64_t page_size,
    bool is_hnd,
    double bmm1_scale,
    double bmm2_scale,
    bool causal,
    int64_t max_seq_len_hint) {
  TORCH_CHECK(q.is_cuda(), "q must be CUDA");
  const int dev_idx = q.get_device();
  const c10::cuda::CUDAGuard guard(q.device());
  check_same_cuda_device(k_fp4, dev_idx, "k_fp4");
  check_same_cuda_device(k_sf, dev_idx, "k_sf");
  check_same_cuda_device(v_q2, dev_idx, "v_q2");
  check_same_cuda_device(v_scale, dev_idx, "v_scale");
  check_same_cuda_device(block_tables, dev_idx, "block_tables");
  check_same_cuda_device(seq_lens, dev_idx, "seq_lens");
  check_same_cuda_device(workspace, dev_idx, "workspace");
  check_same_cuda_device(out, dev_idx, "out");

  TORCH_CHECK(q.is_contiguous() && q.scalar_type() == at::kBFloat16 && q.dim() == 3 && q.size(2) == 128,
              "q must be contiguous BF16 [B * q_len, H_q, 128]");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(q.data_ptr()) & 7u) == 0u,
              "q must be 8-byte aligned for vectorized uint2 loads");
  TORCH_CHECK(out.is_contiguous() && out.scalar_type() == at::kBFloat16 && out.sizes() == q.sizes(),
              "out must match q");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(out.data_ptr()) & 7u) == 0u,
              "out must be 8-byte aligned for vectorized uint2 stores");
  TORCH_CHECK(q_len >= 1 && q_len <= 64 && (q.size(0) % q_len) == 0, "invalid q_len");
  TORCH_CHECK(is_pow2(page_size) && page_size >= 1 && page_size <= 256, "invalid page_size");
  const int64_t batch_size = q.size(0) / q_len;
  const int64_t num_qo_heads = q.size(1);
  TORCH_CHECK(k_fp4.dim() == 4 && k_sf.dim() == 4 && v_q2.dim() == 4 && v_scale.dim() == 3,
              "invalid paged cache dimensions");
  TORCH_CHECK(k_fp4.element_size() == 1 && k_fp4.stride(3) == 1 && k_fp4.size(3) == 64,
              "k_fp4 must be 8-bit with contiguous last dim 64");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(k_fp4.data_ptr()) & 1u) == 0u &&
                  (k_fp4.stride(0) & 1) == 0 && (k_fp4.stride(1) & 1) == 0 && (k_fp4.stride(2) & 1) == 0,
              "k_fp4 base pointer and page/head/token strides must be 2-byte aligned for uint16_t loads");
  TORCH_CHECK(k_sf.element_size() == 1 && k_sf.stride(3) == 1 && k_sf.size(3) == 8,
              "k_sf must be 8-bit with contiguous last dim 8");
  TORCH_CHECK(v_q2.element_size() == 1 && v_q2.stride(3) == 1 && v_q2.size(3) == 32,
              "v_q2 must be 8-bit with contiguous last dim 32");
  TORCH_CHECK(v_scale.scalar_type() == at::kHalf,
              "v_scale must be float16");
  const int64_t num_pages = k_fp4.size(0);
  const int64_t num_kv_heads = is_hnd ? k_fp4.size(1) : k_fp4.size(2);
  TORCH_CHECK(k_sf.size(0) == num_pages && v_q2.size(0) == num_pages && v_scale.size(0) == num_pages,
              "paged cache num_pages mismatch across k_fp4/k_sf/v_q2/v_scale");
  if (is_hnd) {
    TORCH_CHECK(k_fp4.size(2) == page_size &&
                    k_sf.size(1) == num_kv_heads && k_sf.size(2) == page_size &&
                    v_q2.size(1) == num_kv_heads && v_q2.size(2) == page_size &&
                    v_scale.size(1) == num_kv_heads && v_scale.size(2) == page_size,
                "HND paged cache shape mismatch across k_fp4/k_sf/v_q2/v_scale");
  } else {
    TORCH_CHECK(k_fp4.size(1) == page_size &&
                    k_sf.size(1) == page_size && k_sf.size(2) == num_kv_heads &&
                    v_q2.size(1) == page_size && v_q2.size(2) == num_kv_heads &&
                    v_scale.size(1) == page_size && v_scale.size(2) == num_kv_heads,
                "NHD paged cache shape mismatch across k_fp4/k_sf/v_q2/v_scale");
  }
  TORCH_CHECK(num_kv_heads > 0 && (num_qo_heads % num_kv_heads) == 0, "invalid GQA ratio");
  TORCH_CHECK(block_tables.scalar_type() == at::kInt && block_tables.dim() == 2 &&
                  block_tables.size(0) >= batch_size && block_tables.stride(1) == 1,
              "block_tables must be int32 [>=B, max_blocks]");
  TORCH_CHECK(seq_lens.is_contiguous() && seq_lens.scalar_type() == at::kInt && seq_lens.numel() >= batch_size,
              "seq_lens must be contiguous int32 [>=B]");
  TORCH_CHECK(workspace.is_contiguous(), "workspace must be contiguous");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(workspace.data_ptr()) & 15u) == 0u,
              "workspace must be 16-byte aligned for float4 partial reductions");
  const float* signs_ptr = nullptr;
  if (signs.has_value()) {
    check_same_cuda_device(*signs, dev_idx, "signs");
    TORCH_CHECK(signs->is_contiguous() && signs->scalar_type() == at::kFloat && signs->numel() == 128,
                "signs must be contiguous CUDA float32[128]");
    check_ptr_aligned(signs->data_ptr(), 16, "signs");
    signs_ptr = signs->data_ptr<float>();
  }
  const int64_t workspace_floats = (workspace.numel() * workspace.element_size()) / 4;

  hadamard_kv::HadamardKv2vParams hp{};
  hp.q = reinterpret_cast<const bf16_t*>(q.data_ptr());
  hp.k_fp4 = reinterpret_cast<const uint8_t*>(k_fp4.data_ptr());
  hp.k_sf = reinterpret_cast<const uint8_t*>(k_sf.data_ptr());
  hp.v_q2 = reinterpret_cast<const uint8_t*>(v_q2.data_ptr());
  hp.v_scale = reinterpret_cast<const __half*>(v_scale.data_ptr());
  hp.signs = signs_ptr;
  hp.block_tables = block_tables.data_ptr<int32_t>();
  hp.seq_lens = seq_lens.data_ptr<int32_t>();
  hp.out = reinterpret_cast<bf16_t*>(out.data_ptr());

  if (is_hnd) {
    hp.k_stride_page = k_fp4.stride(0); hp.k_stride_head = k_fp4.stride(1); hp.k_stride_tok = k_fp4.stride(2);
    hp.k_sf_stride_page = k_sf.stride(0); hp.k_sf_stride_head = k_sf.stride(1); hp.k_sf_stride_tok = k_sf.stride(2);
    hp.v_stride_page = v_q2.stride(0); hp.v_stride_head = v_q2.stride(1); hp.v_stride_tok = v_q2.stride(2);
    hp.v_sc_stride_page = v_scale.stride(0); hp.v_sc_stride_head = v_scale.stride(1); hp.v_sc_stride_tok = v_scale.stride(2);
  } else {
    hp.k_stride_page = k_fp4.stride(0); hp.k_stride_tok = k_fp4.stride(1); hp.k_stride_head = k_fp4.stride(2);
    hp.k_sf_stride_page = k_sf.stride(0); hp.k_sf_stride_tok = k_sf.stride(1); hp.k_sf_stride_head = k_sf.stride(2);
    hp.v_stride_page = v_q2.stride(0); hp.v_stride_tok = v_q2.stride(1); hp.v_stride_head = v_q2.stride(2);
    hp.v_sc_stride_page = v_scale.stride(0); hp.v_sc_stride_tok = v_scale.stride(1); hp.v_sc_stride_head = v_scale.stride(2);
  }
  hp.bt_stride_batch = block_tables.stride(0);
  hp.batch_size = static_cast<uint32_t>(batch_size);
  hp.q_len = static_cast<uint32_t>(q_len);
  hp.num_qo_heads = static_cast<uint32_t>(num_qo_heads);
  hp.num_kv_heads = static_cast<uint32_t>(num_kv_heads);
  hp.gqa_group = static_cast<uint32_t>(num_qo_heads / num_kv_heads);
  hp.page_shift = ctz32(static_cast<uint32_t>(page_size));
  hp.page_mask = static_cast<uint32_t>(page_size - 1);
  hp.max_blocks_per_seq = static_cast<uint32_t>(block_tables.size(1));
  hp.num_pages = static_cast<uint32_t>(num_pages);
  hp.bmm1_scale_log2e = static_cast<float>(bmm1_scale) * nvfp4_attn::kLog2E;
  hp.bmm2_scale = static_cast<float>(bmm2_scale);
  hp.causal = causal;

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  C10_CUDA_CHECK(hadamard_kv::launch_hadamard_kv2v_decode_attn(
      hp,
      reinterpret_cast<float*>(workspace.data_ptr()),
      workspace_floats,
      max_seq_len_hint > 0 ? static_cast<uint32_t>(max_seq_len_hint) : 0u,
      dev_idx,
      stream,
      hadamard_pdl_enabled()));
}

}  // namespace
}  // namespace blackwell_nvfp4

TORCH_LIBRARY_FRAGMENT(blackwell_nvfp4, m) {
  m.def(
      "hadamard_transform_d128("
      "Tensor x, Tensor? signs, Tensor(a!) out, bool inverse=False) -> ()");
  m.def(
      "hadamard_quantize_kv2v("
      "Tensor k_in, Tensor v_in, Tensor? signs, "
      "Tensor(a!) k_fp4_out, Tensor(b!) k_sf_out, "
      "Tensor(c!) v_q2_out, Tensor(d!) v_scale_out) -> ()");
  m.def(
      "hadamard_dequantize_v2("
      "Tensor v_q2, Tensor v_scale, Tensor? signs, "
      "Tensor(a!) v_out, bool inverse_wht=True) -> ()");
  m.def(
      "hadamard_kv2v_decode_attn("
      "Tensor q, Tensor k_fp4, Tensor k_sf, Tensor v_q2, Tensor v_scale, "
      "Tensor? signs, Tensor block_tables, Tensor seq_lens, "
      "Tensor(a!) workspace, Tensor(b!) out, "
      "int q_len, int page_size, bool is_hnd, "
      "float bmm1_scale, float bmm2_scale, bool causal, int max_seq_len_hint=0) -> ()");
}

TORCH_LIBRARY_IMPL(blackwell_nvfp4, CUDA, m) {
  m.impl("hadamard_transform_d128", &blackwell_nvfp4::hadamard_transform_d128_cuda);
  m.impl("hadamard_quantize_kv2v", &blackwell_nvfp4::hadamard_quantize_kv2v_cuda);
  m.impl("hadamard_dequantize_v2", &blackwell_nvfp4::hadamard_dequantize_v2_cuda);
  m.impl("hadamard_kv2v_decode_attn", &blackwell_nvfp4::hadamard_kv2v_decode_attn_cuda);
}
