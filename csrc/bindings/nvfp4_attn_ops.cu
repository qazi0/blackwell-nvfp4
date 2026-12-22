// PyTorch CUDA bindings for SM120a PTX 9.1 NVFP4 Global NoPE Split-KV FlashAttention.
// Uses its own TORCH_LIBRARY_FRAGMENT(blackwell_nvfp4, m) so register_ops.cpp stays untouched.

#include "../kernels/sm120_nvfp4_nope_attn.cuh"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <limits>
#include <optional>
#include <torch/library.h>

namespace blackwell_nvfp4 {

void init_nvfp4_attn_carveouts() {
  nvfp4_attn::init_carveouts();
}

namespace {

inline bool is_power_of_two(int64_t x) {
  return x > 0 && ((x & (x - 1)) == 0);
}

inline uint32_t ctz_u32(uint32_t x) {
  uint32_t s = 0u;
  while ((x & 1u) == 0u) {
    x >>= 1;
    ++s;
  }
  return s;
}

inline void check_same_cuda_device(const at::Tensor& t, int dev_idx, const char* name) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.get_device() == dev_idx, name, " must be on CUDA device ", dev_idx, ", got ", t.get_device());
}

inline void check_ptr_aligned(const void* ptr, uintptr_t align_bytes, const char* name) {
  TORCH_CHECK(
      (reinterpret_cast<uintptr_t>(ptr) % align_bytes) == 0,
      name,
      " data_ptr must be ",
      align_bytes,
      "-byte aligned");
}

inline void check_stride_aligned(
    int64_t dim_size, int64_t stride_elems, int64_t elem_bytes, int64_t align_bytes, const char* name, const char* dim_label) {
  if (dim_size > 1) {
    TORCH_CHECK(
        ((stride_elems * elem_bytes) % align_bytes) == 0,
        name,
        " ",
        dim_label,
        " byte stride must be a multiple of ",
        align_bytes,
        " (got stride_elems=",
        stride_elems,
        ", elem_bytes=",
        elem_bytes,
        ")");
  }
}

inline void extract_kv_strides(
    const at::Tensor& t,
    const char* name,
    bool is_hnd,
    int64_t expected_last_dim,
    int64_t expected_kv_heads,
    int64_t expected_page_size,
    int64_t align_bytes,
    int64_t& out_stride_page,
    int64_t& out_stride_head,
    int64_t& out_stride_tok) {
  TORCH_CHECK(t.dim() == 4, name, " must be 4D paged tensor");
  TORCH_CHECK(t.element_size() == 1, name, " must be an 8-bit tensor (uint8/fp8/fp4x2)");
  TORCH_CHECK(t.stride(3) == 1, name, " last dimension must be contiguous (stride=1)");
  TORCH_CHECK(t.size(3) == expected_last_dim, name, " last dim mismatch, expected ", expected_last_dim, " got ", t.size(3));
  check_ptr_aligned(t.data_ptr(), static_cast<uintptr_t>(align_bytes), name);
  if (is_hnd) {
    // [num_pages, num_kv_heads, page_size, last_dim]
    TORCH_CHECK(t.size(1) == expected_kv_heads, name, " HND num_kv_heads mismatch");
    TORCH_CHECK(t.size(2) == expected_page_size, name, " HND page_size mismatch");
    out_stride_page = t.stride(0);
    out_stride_head = t.stride(1);
    out_stride_tok = t.stride(2);
  } else {
    // [num_pages, page_size, num_kv_heads, last_dim]
    TORCH_CHECK(t.size(1) == expected_page_size, name, " NHD page_size mismatch");
    TORCH_CHECK(t.size(2) == expected_kv_heads, name, " NHD num_kv_heads mismatch");
    out_stride_page = t.stride(0);
    out_stride_tok = t.stride(1);
    out_stride_head = t.stride(2);
  }
  check_stride_aligned(t.size(0), out_stride_page, 1, align_bytes, name, "page");
  check_stride_aligned(expected_kv_heads, out_stride_head, 1, align_bytes, name, "head");
  check_stride_aligned(expected_page_size, out_stride_tok, 1, align_bytes, name, "token");
}

void nvfp4_nope_attn_cuda(
    const at::Tensor& q,
    const at::Tensor& k_cache,
    const at::Tensor& v_cache,
    const std::optional<at::Tensor>& k_sf,
    const std::optional<at::Tensor>& v_sf,
    const at::Tensor& block_tables,
    const at::Tensor& seq_lens,
    const std::optional<at::Tensor>& custom_mask,
    at::Tensor& workspace,
    at::Tensor& out,
    int64_t q_len,
    int64_t page_size,
    bool is_hnd,
    double bmm1_scale,
    double bmm2_scale,
    bool causal,
    int64_t max_seq_len_hint,
    bool use_fp8_tc) {
  TORCH_CHECK(q.is_cuda(), "q must be a CUDA tensor");
  const int dev_idx = q.get_device();
  const c10::cuda::CUDAGuard device_guard(q.device());

  check_same_cuda_device(k_cache, dev_idx, "k_cache");
  check_same_cuda_device(v_cache, dev_idx, "v_cache");
  check_same_cuda_device(block_tables, dev_idx, "block_tables");
  check_same_cuda_device(seq_lens, dev_idx, "seq_lens");
  check_same_cuda_device(workspace, dev_idx, "workspace");
  check_same_cuda_device(out, dev_idx, "out");

  TORCH_CHECK(q.is_contiguous() && q.scalar_type() == at::kBFloat16 && q.dim() == 3,
              "q must be contiguous BF16 [B * q_len, num_qo_heads, head_dim]");
  check_ptr_aligned(q.data_ptr(), 16, "q");
  TORCH_CHECK(out.is_contiguous() && out.scalar_type() == at::kBFloat16 &&
                  out.sizes() == q.sizes(),
              "out must be contiguous BF16 matching q shape");
  check_ptr_aligned(out.data_ptr(), 8, "out");
  const int64_t head_dim = q.size(2);
  TORCH_CHECK(head_dim == 128 || head_dim == 256,
              "head_dim must be 128 or 256, got ", head_dim);
  TORCH_CHECK(q_len >= 1 && q_len <= static_cast<int64_t>(nvfp4_attn::kMaxQLen),
              "q_len must be in [1, 64], got ", q_len);
  TORCH_CHECK(q.size(0) % q_len == 0, "q.size(0) must be divisible by q_len");
  const int64_t batch_size = q.size(0) / q_len;
  const int64_t num_qo_heads = q.size(1);
  TORCH_CHECK(k_cache.dim() == 4, "k_cache must be 4D paged tensor");
  const int64_t num_kv_heads = is_hnd ? k_cache.size(1) : k_cache.size(2);
  TORCH_CHECK(num_kv_heads > 0 && num_qo_heads > 0 && (num_qo_heads % num_kv_heads) == 0,
              "num_qo_heads (", num_qo_heads, ") must be a positive multiple of num_kv_heads (",
              num_kv_heads, ")");
  const int64_t gqa_group = num_qo_heads / num_kv_heads;
  TORCH_CHECK(gqa_group >= 1 && gqa_group <= static_cast<int64_t>(nvfp4_attn::kGqaGroup),
              "GQA group ratio (num_qo_heads / num_kv_heads) must be in [1, 16], got ", gqa_group);

  TORCH_CHECK(is_power_of_two(page_size) && page_size >= 1 && page_size <= 256,
              "page_size must be a power of two in [1, 256], got ", page_size);

  TORCH_CHECK(block_tables.scalar_type() == at::kInt &&
                  block_tables.dim() == 2 && block_tables.size(0) >= batch_size &&
                  block_tables.stride(1) == 1,
              "block_tables must be CUDA int32 [>=B, max_num_pages] with contiguous last dim");
  TORCH_CHECK(
      block_tables.size(1) <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()),
      "block_tables.size(1) exceeds uint32_t max");
  check_ptr_aligned(block_tables.data_ptr(), 4, "block_tables");
  TORCH_CHECK(max_seq_len_hint >= 0, "max_seq_len_hint must be >= 0, got ", max_seq_len_hint);
  TORCH_CHECK(seq_lens.is_contiguous() &&
                  seq_lens.scalar_type() == at::kInt && seq_lens.numel() >= batch_size,
              "seq_lens must be contiguous CUDA int32 [>=B]");
  check_ptr_aligned(seq_lens.data_ptr(), 4, "seq_lens");
  TORCH_CHECK(workspace.is_contiguous(), "workspace must be a contiguous CUDA tensor");
  const int64_t workspace_bytes = workspace.numel() * workspace.element_size();
  const int64_t workspace_floats = workspace_bytes / 4;
  check_ptr_aligned(workspace.data_ptr(), 16, "workspace");

  nvfp4_attn::Nvfp4KvParams params{};
  params.q = reinterpret_cast<const bf16_t*>(q.data_ptr());
  params.k_cache = reinterpret_cast<const uint8_t*>(k_cache.data_ptr());
  params.v_cache = reinterpret_cast<const uint8_t*>(v_cache.data_ptr());
  params.block_tables = block_tables.data_ptr<int32_t>();
  params.seq_lens = seq_lens.data_ptr<int32_t>();
  params.out = reinterpret_cast<bf16_t*>(out.data_ptr());

  const int64_t packed_dim = head_dim / 2;
  const int64_t sf_dim = head_dim / 16;
  extract_kv_strides(
      k_cache, "k_cache", is_hnd, packed_dim, num_kv_heads, page_size, 16,
      params.k_stride_page, params.k_stride_head, params.k_stride_tok);
  extract_kv_strides(
      v_cache, "v_cache", is_hnd, packed_dim, num_kv_heads, page_size, 16,
      params.v_stride_page, params.v_stride_head, params.v_stride_tok);
  TORCH_CHECK(k_cache.size(0) == v_cache.size(0),
              "k_cache and v_cache num_pages mismatch: ", k_cache.size(0), " vs ", v_cache.size(0));
  if (batch_size > 0) {
    TORCH_CHECK(k_cache.size(0) > 0, "k_cache/v_cache must have at least 1 page when batch_size > 0");
  }
  TORCH_CHECK(
      k_cache.size(0) <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()),
      "k_cache num_pages exceeds uint32_t max");

  TORCH_CHECK(k_sf.has_value() == v_sf.has_value(), "k_sf and v_sf must both be provided or both None");
  if (k_sf.has_value()) {
    check_same_cuda_device(*k_sf, dev_idx, "k_sf");
    check_same_cuda_device(*v_sf, dev_idx, "v_sf");
    params.k_sf = reinterpret_cast<const uint8_t*>(k_sf->data_ptr());
    params.v_sf = reinterpret_cast<const uint8_t*>(v_sf->data_ptr());
    extract_kv_strides(
        *k_sf, "k_sf", is_hnd, sf_dim, num_kv_heads, page_size, sf_dim,
        params.k_sf_stride_page, params.k_sf_stride_head, params.k_sf_stride_tok);
    extract_kv_strides(
        *v_sf, "v_sf", is_hnd, sf_dim, num_kv_heads, page_size, sf_dim,
        params.v_sf_stride_page, params.v_sf_stride_head, params.v_sf_stride_tok);
    TORCH_CHECK(k_sf->size(0) == k_cache.size(0),
                "k_sf num_pages mismatch: ", k_sf->size(0), " vs ", k_cache.size(0));
    TORCH_CHECK(v_sf->size(0) == v_cache.size(0),
                "v_sf num_pages mismatch: ", v_sf->size(0), " vs ", v_cache.size(0));
  } else {
    params.k_sf = nullptr;
    params.v_sf = nullptr;
  }

  if (custom_mask.has_value()) {
    const at::Tensor& cm = *custom_mask;
    check_same_cuda_device(cm, dev_idx, "custom_mask");
    const int64_t min_mask_words = (q_len + 15) / 16;
    const bool is_u16_or_i16 =
        cm.scalar_type() == at::kUInt16 || cm.scalar_type() == at::kShort;
    TORCH_CHECK(cm.is_contiguous() && cm.dim() == 3 &&
                    is_u16_or_i16 && cm.size(0) >= batch_size && cm.size(1) == q_len,
                "custom_mask must be contiguous 16-bit integer [>=B, q_len, words_per_row]");
    TORCH_CHECK(cm.size(2) >= min_mask_words && cm.size(2) <= 4,
                "custom_mask words_per_row must be in [", min_mask_words, ", 4] for q_len=", q_len,
                ", got ", cm.size(2));
    check_ptr_aligned(cm.data_ptr(), 2, "custom_mask");
    params.custom_mask = reinterpret_cast<const uint16_t*>(cm.data_ptr());
    params.mask_words_per_row = static_cast<uint32_t>(cm.size(2));
  } else {
    params.custom_mask = nullptr;
    params.mask_words_per_row = 0u;
  }

  if (batch_size == 0) {
    return;
  }

  params.bt_stride_batch = block_tables.stride(0);
  params.max_blocks_per_seq = static_cast<uint32_t>(block_tables.size(1));
  params.num_pages = static_cast<uint32_t>(k_cache.size(0));
  params.batch_size = static_cast<uint32_t>(batch_size);
  params.q_len = static_cast<uint32_t>(q_len);
  params.num_kv_heads = static_cast<uint32_t>(num_kv_heads);
  params.gqa_group = static_cast<uint32_t>(gqa_group);
  params.head_dim = static_cast<uint32_t>(head_dim);
  params.page_shift = ctz_u32(static_cast<uint32_t>(page_size));
  params.page_mask = static_cast<uint32_t>(page_size - 1);
  params.bmm1_scale_log2e = static_cast<float>(bmm1_scale) * nvfp4_attn::kLog2E;
  params.bmm2_scale = static_cast<float>(bmm2_scale);
  params.causal = causal;

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  C10_CUDA_CHECK(nvfp4_attn::launch_nvfp4_nope_attn(
      params,
      reinterpret_cast<float*>(workspace.data_ptr()),
      workspace_floats,
      max_seq_len_hint > 0 ? static_cast<uint32_t>(max_seq_len_hint) : 0u,
      use_fp8_tc,
      dev_idx,
      stream));
}

void bf16_swa_attn_cuda(
    const at::Tensor& q,
    const at::Tensor& k_cache,
    const at::Tensor& v_cache,
    const at::Tensor& block_tables,
    const at::Tensor& seq_lens,
    const std::optional<at::Tensor>& custom_mask,
    at::Tensor& workspace,
    at::Tensor& out,
    int64_t q_len,
    int64_t page_size,
    bool is_hnd,
    int64_t window_left,
    double bmm1_scale,
    double bmm2_scale,
    bool causal) {
  TORCH_CHECK(q.is_cuda(), "q must be a CUDA tensor");
  const int dev_idx = q.get_device();
  const c10::cuda::CUDAGuard device_guard(q.device());

  check_same_cuda_device(k_cache, dev_idx, "k_cache");
  check_same_cuda_device(v_cache, dev_idx, "v_cache");
  check_same_cuda_device(block_tables, dev_idx, "block_tables");
  check_same_cuda_device(seq_lens, dev_idx, "seq_lens");
  check_same_cuda_device(workspace, dev_idx, "workspace");
  check_same_cuda_device(out, dev_idx, "out");

  TORCH_CHECK(q.is_contiguous() && q.scalar_type() == at::kBFloat16 && q.dim() == 3,
              "q must be contiguous BF16 [B * q_len, num_qo_heads, 128]");
  check_ptr_aligned(q.data_ptr(), 16, "q");
  TORCH_CHECK(k_cache.scalar_type() == at::kBFloat16 && v_cache.scalar_type() == at::kBFloat16 &&
                  k_cache.dim() == 4 && v_cache.dim() == 4 &&
                  k_cache.size(3) == nvfp4_attn::kHeadDim && v_cache.size(3) == nvfp4_attn::kHeadDim &&
                  k_cache.stride(3) == 1 && v_cache.stride(3) == 1,
              "k_cache, v_cache must be 4D BF16 with contiguous head_dim=128");
  check_ptr_aligned(k_cache.data_ptr(), 16, "k_cache");
  check_ptr_aligned(v_cache.data_ptr(), 16, "v_cache");
  TORCH_CHECK(k_cache.size(0) == v_cache.size(0),
              "k_cache and v_cache num_pages mismatch: ", k_cache.size(0), " vs ", v_cache.size(0));
  TORCH_CHECK(out.is_contiguous() && out.scalar_type() == at::kBFloat16 &&
                  out.sizes() == q.sizes(),
              "out must be contiguous BF16 matching q shape");
  check_ptr_aligned(out.data_ptr(), 8, "out");
  TORCH_CHECK(q.size(2) == nvfp4_attn::kHeadDim, "head_dim must be 128");
  TORCH_CHECK(q_len >= 1 && q_len <= static_cast<int64_t>(nvfp4_attn::kMaxQLen),
              "q_len must be in [1, 64]");
  TORCH_CHECK(q.size(0) % q_len == 0, "q.size(0) must be divisible by q_len");
  const int64_t batch_size = q.size(0) / q_len;
  const int64_t num_qo_heads = q.size(1);
  TORCH_CHECK(num_qo_heads > 0 && num_qo_heads % nvfp4_attn::kGqaGroup == 0,
              "num_qo_heads must be a positive multiple of 16");
  const int64_t num_kv_heads = num_qo_heads / nvfp4_attn::kGqaGroup;
  TORCH_CHECK(is_power_of_two(page_size) && page_size >= 1 && page_size <= 256,
              "page_size must be power of two in [1, 256]");
  if (batch_size > 0) {
    TORCH_CHECK(k_cache.size(0) > 0, "k_cache/v_cache must have at least 1 page when batch_size > 0");
  }
  TORCH_CHECK(
      k_cache.size(0) <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()),
      "k_cache num_pages exceeds uint32_t max");
  TORCH_CHECK(block_tables.scalar_type() == at::kInt &&
                  block_tables.dim() == 2 && block_tables.size(0) >= batch_size &&
                  block_tables.stride(1) == 1,
              "block_tables must be CUDA int32 [>=B, max_num_pages]");
  TORCH_CHECK(
      block_tables.size(1) <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()),
      "block_tables.size(1) exceeds uint32_t max");
  check_ptr_aligned(block_tables.data_ptr(), 4, "block_tables");
  TORCH_CHECK(seq_lens.is_contiguous() &&
                  seq_lens.scalar_type() == at::kInt && seq_lens.numel() >= batch_size,
              "seq_lens must be contiguous CUDA int32 [>=B]");
  check_ptr_aligned(seq_lens.data_ptr(), 4, "seq_lens");
  TORCH_CHECK(workspace.is_contiguous(), "workspace must be contiguous CUDA tensor");
  check_ptr_aligned(workspace.data_ptr(), 16, "workspace");
  const int64_t workspace_floats = (workspace.numel() * workspace.element_size()) / 4;

  nvfp4_attn::Bf16SwaParams params{};
  params.q = reinterpret_cast<const bf16_t*>(q.data_ptr());
  params.k_cache = reinterpret_cast<const bf16_t*>(k_cache.data_ptr());
  params.v_cache = reinterpret_cast<const bf16_t*>(v_cache.data_ptr());
  params.block_tables = block_tables.data_ptr<int32_t>();
  params.seq_lens = seq_lens.data_ptr<int32_t>();
  params.out = reinterpret_cast<bf16_t*>(out.data_ptr());

  if (is_hnd) {
    TORCH_CHECK(k_cache.size(1) == num_kv_heads && k_cache.size(2) == page_size, "HND k_cache shape mismatch");
    TORCH_CHECK(v_cache.size(1) == num_kv_heads && v_cache.size(2) == page_size, "HND v_cache shape mismatch");
    params.k_stride_page = k_cache.stride(0);
    params.k_stride_head = k_cache.stride(1);
    params.k_stride_tok = k_cache.stride(2);
    params.v_stride_page = v_cache.stride(0);
    params.v_stride_head = v_cache.stride(1);
    params.v_stride_tok = v_cache.stride(2);
  } else {
    TORCH_CHECK(k_cache.size(1) == page_size && k_cache.size(2) == num_kv_heads, "NHD k_cache shape mismatch");
    TORCH_CHECK(v_cache.size(1) == page_size && v_cache.size(2) == num_kv_heads, "NHD v_cache shape mismatch");
    params.k_stride_page = k_cache.stride(0);
    params.k_stride_tok = k_cache.stride(1);
    params.k_stride_head = k_cache.stride(2);
    params.v_stride_page = v_cache.stride(0);
    params.v_stride_tok = v_cache.stride(1);
    params.v_stride_head = v_cache.stride(2);
  }
  check_stride_aligned(k_cache.size(0), params.k_stride_page, 2, 16, "k_cache", "page");
  check_stride_aligned(num_kv_heads, params.k_stride_head, 2, 16, "k_cache", "head");
  check_stride_aligned(page_size, params.k_stride_tok, 2, 16, "k_cache", "token");
  check_stride_aligned(v_cache.size(0), params.v_stride_page, 2, 16, "v_cache", "page");
  check_stride_aligned(num_kv_heads, params.v_stride_head, 2, 16, "v_cache", "head");
  check_stride_aligned(page_size, params.v_stride_tok, 2, 16, "v_cache", "token");

  if (custom_mask.has_value()) {
    const at::Tensor& cm = *custom_mask;
    check_same_cuda_device(cm, dev_idx, "custom_mask");
    const int64_t min_mask_words = (q_len + 15) / 16;
    const bool is_u16_or_i16 =
        cm.scalar_type() == at::kUInt16 || cm.scalar_type() == at::kShort;
    TORCH_CHECK(cm.is_contiguous() && cm.dim() == 3 &&
                    is_u16_or_i16 && cm.size(0) >= batch_size && cm.size(1) == q_len,
                "custom_mask must be contiguous 16-bit integer [>=B, q_len, words_per_row]");
    TORCH_CHECK(cm.size(2) >= min_mask_words && cm.size(2) <= 4,
                "custom_mask words_per_row must be in [", min_mask_words, ", 4] for q_len=", q_len,
                ", got ", cm.size(2));
    check_ptr_aligned(cm.data_ptr(), 2, "custom_mask");
    params.custom_mask = reinterpret_cast<const uint16_t*>(cm.data_ptr());
    params.mask_words_per_row = static_cast<uint32_t>(cm.size(2));
  } else {
    params.custom_mask = nullptr;
    params.mask_words_per_row = 0u;
  }

  if (batch_size == 0) {
    return;
  }

  params.bt_stride_batch = block_tables.stride(0);
  params.max_blocks_per_seq = static_cast<uint32_t>(block_tables.size(1));
  params.num_pages = static_cast<uint32_t>(k_cache.size(0));
  params.batch_size = static_cast<uint32_t>(batch_size);
  params.q_len = static_cast<uint32_t>(q_len);
  params.num_kv_heads = static_cast<uint32_t>(num_kv_heads);
  params.page_shift = ctz_u32(static_cast<uint32_t>(page_size));
  params.page_mask = static_cast<uint32_t>(page_size - 1);
  params.window_left = static_cast<int32_t>(window_left);
  params.bmm1_scale_log2e = static_cast<float>(bmm1_scale) * nvfp4_attn::kLog2E;
  params.bmm2_scale = static_cast<float>(bmm2_scale);
  params.causal = causal;

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  C10_CUDA_CHECK(nvfp4_attn::launch_bf16_swa_attn(
      params,
      reinterpret_cast<float*>(workspace.data_ptr()),
      workspace_floats,
      dev_idx,
      stream));
}

}  // namespace
}  // namespace blackwell_nvfp4

TORCH_LIBRARY_FRAGMENT(blackwell_nvfp4, m) {
  m.def("init_nvfp4_attn_carveouts() -> ()");
  m.def(
      "nvfp4_nope_attn("
      "Tensor q, Tensor k_cache, Tensor v_cache, "
      "Tensor? k_sf, Tensor? v_sf, "
      "Tensor block_tables, Tensor seq_lens, Tensor? custom_mask, "
      "Tensor(a!) workspace, Tensor(b!) out, "
      "int q_len, int page_size, bool is_hnd, "
      "float bmm1_scale, float bmm2_scale, bool causal, int max_seq_len_hint, bool use_fp8_tc=False) -> ()");
  m.def(
      "bf16_swa_attn("
      "Tensor q, Tensor k_cache, Tensor v_cache, "
      "Tensor block_tables, Tensor seq_lens, Tensor? custom_mask, "
      "Tensor(a!) workspace, Tensor(b!) out, "
      "int q_len, int page_size, bool is_hnd, int window_left, "
      "float bmm1_scale, float bmm2_scale, bool causal) -> ()");
}

TORCH_LIBRARY_IMPL(blackwell_nvfp4, CompositeImplicitAutograd, m) {
  m.impl("init_nvfp4_attn_carveouts", &blackwell_nvfp4::init_nvfp4_attn_carveouts);
}

TORCH_LIBRARY_IMPL(blackwell_nvfp4, CUDA, m) {
  m.impl("nvfp4_nope_attn", &blackwell_nvfp4::nvfp4_nope_attn_cuda);
  m.impl("bf16_swa_attn", &blackwell_nvfp4::bf16_swa_attn_cuda);
}
