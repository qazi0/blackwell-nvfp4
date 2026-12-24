// PyTorch CUDA bindings for SM120a PTX 9.1 NVFP4 Global NoPE Split-KV FlashAttention.
// Uses its own TORCH_LIBRARY_FRAGMENT(blackwell_nvfp4, m) so register_ops.cpp stays untouched.

#include "../kernels/sm120_nvfp4_nope_attn.cuh"
#include "../kernels/sm120_sparse_page_score.cuh"
#include "../kernels/sm120_fp8_prefill_attn.cuh"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cctype>
#include <cstdlib>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <torch/library.h>
#include <utility>
#include <vector>

namespace blackwell_nvfp4 {

void init_nvfp4_attn_carveouts() {
  nvfp4_attn::init_carveouts();
  (void)nvfp4_attn::ensure_dynamic_smem_config<sparse_page::sm120_page_score_splitp_kernel<true>>(
      sizeof(sparse_page::PageScoreSmem));
  (void)nvfp4_attn::ensure_dynamic_smem_config<fp8_prefill::sm120_fp8_prefill_attn_kernel<false, true, false>>(
      sizeof(fp8_prefill::Fp8PrefillSmem));
  (void)nvfp4_attn::ensure_dynamic_smem_config<fp8_prefill::sm120_fp8_prefill_attn_kernel<true, true, false>>(
      sizeof(fp8_prefill::Fp8PrefillSmem));
  (void)nvfp4_attn::ensure_dynamic_smem_config<fp8_prefill::sm120_fp8_prefill_attn_kernel<false, true, true>>(
      sizeof(fp8_prefill::Fp8PrefillSmem));
  (void)nvfp4_attn::ensure_dynamic_smem_config<fp8_prefill::sm120_fp8_prefill_attn_kernel<true, true, true>>(
      sizeof(fp8_prefill::Fp8PrefillSmem));
}

namespace {

inline bool attn_pdl_enabled() {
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

inline size_t align256(size_t n) {
  return (n + 255u) & ~static_cast<size_t>(255u);
}

// Maximum persistent per-(device, stream) FP8 prefill scratch cache size (128 MiB).
// Requests needing more than 128 MiB receive a caller-scoped temporary Tensor so
// massive prefills return VRAM immediately via PyTorch's caching allocator.
constexpr size_t kMaxCachedFp8PrefillScratchBytes = 128u * 1024u * 1024u;

// Reusable per-(device, stream) FP8 prefill pre-quantization scratch buffer.
// Heap-allocated maps/vectors avoid static ~at::Tensor destructor UB after CUDA teardown.
// Capture-safe: never mutates *cache or allocates under active CUDA graph capture, and
// retires any previously captured buffer before replacing it (zero CUDA-graph UAF).
inline at::Tensor get_fp8_prefill_scratch_bytes(
    int dev_idx, cudaStream_t stream, size_t need_bytes) {
  static std::mutex mtx;
  static auto* cache = new std::map<std::pair<int, uintptr_t>, at::Tensor>();
  static auto* captured_ptrs = new std::set<uintptr_t>();
  static auto* retired_bufs = new std::vector<at::Tensor>();
  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  const bool capturing =
      (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess) &&
      (cap_status != cudaStreamCaptureStatusNone);
  const std::pair<int, uintptr_t> key(dev_idx, reinterpret_cast<uintptr_t>(stream));
  {
    std::lock_guard<std::mutex> lock(mtx);
    auto it = cache->find(key);
    if (it != cache->end() && static_cast<size_t>(it->second.numel()) >= need_bytes) {
      if (capturing) {
        captured_ptrs->insert(reinterpret_cast<uintptr_t>(it->second.data_ptr()));
      }
      return it->second;
    }
    if (capturing) {
      const cudaStream_t default_stream = c10::cuda::getDefaultCUDAStream(dev_idx).stream();
      auto def_it = cache->find(std::make_pair(dev_idx, reinterpret_cast<uintptr_t>(default_stream)));
      if (def_it != cache->end() && static_cast<size_t>(def_it->second.numel()) >= need_bytes) {
        captured_ptrs->insert(reinterpret_cast<uintptr_t>(def_it->second.data_ptr()));
        return def_it->second;
      }
      auto null_it = cache->find(std::make_pair(dev_idx, static_cast<uintptr_t>(0)));
      if (null_it != cache->end() && static_cast<size_t>(null_it->second.numel()) >= need_bytes) {
        captured_ptrs->insert(reinterpret_cast<uintptr_t>(null_it->second.data_ptr()));
        return null_it->second;
      }
      TORCH_CHECK(
          false,
          "fp8_prefill_attn scratch was not pre-warmed before CUDA graph capture (need ",
          need_bytes,
          " bytes on device ",
          dev_idx,
          "); run an eager prefill or pre-warm before capture.");
    }
  }
  const size_t alloc_bytes = align256(need_bytes);
  auto opts = at::TensorOptions().dtype(at::kByte).device(at::kCUDA, dev_idx);
  at::Tensor buf = at::empty({static_cast<int64_t>(alloc_bytes)}, opts);
  if (alloc_bytes <= kMaxCachedFp8PrefillScratchBytes) {
    std::lock_guard<std::mutex> lock(mtx);
    auto it = cache->find(key);
    if (it == cache->end() || static_cast<size_t>(it->second.numel()) < alloc_bytes) {
      if (it != cache->end() &&
          captured_ptrs->count(reinterpret_cast<uintptr_t>(it->second.data_ptr())) != 0u) {
        retired_bufs->push_back(it->second);
      }
      (*cache)[key] = buf;
    }
  }
  return buf;
}

inline at::Tensor bind_fp8_prefill_scratch(
    fp8_prefill::Fp8PrefillParams& fp,
    int dev_idx,
    cudaStream_t stream,
    int64_t batch_size,
    int64_t num_kv_heads,
    uint32_t total_kv_tiles_ub,
    float* external_k_mean) {
  const size_t sz_cu = align256(static_cast<size_t>(batch_size + 1) * sizeof(int32_t));
  const size_t sz_kv_off = align256(static_cast<size_t>(batch_size) * sizeof(int32_t));
  const size_t sz_vamax = align256(static_cast<size_t>(batch_size * num_kv_heads) * 128u * sizeof(float));
  const size_t sz_kmean = (external_k_mean == nullptr)
      ? align256(static_cast<size_t>(batch_size * num_kv_heads) * 128u * sizeof(float))
      : 0u;
  const uint32_t stats_splits = std::min<uint32_t>(
      32u,
      std::max<uint32_t>(
          1u,
          static_cast<uint32_t>(
              (static_cast<uint64_t>(total_kv_tiles_ub) + static_cast<uint64_t>(batch_size) - 1u) /
              static_cast<uint64_t>(batch_size))));
  const size_t sz_stats_p = align256(
      static_cast<size_t>(batch_size * num_kv_heads) * static_cast<size_t>(stats_splits) * 128u * sizeof(float));
  const size_t tile_heads = static_cast<size_t>(total_kv_tiles_ub) * static_cast<size_t>(num_kv_heads);
  const size_t sz_kfp8 = align256(tile_heads * 8192u);
  const size_t sz_ksc = align256(tile_heads * 64u * sizeof(float));
  const size_t sz_vfp8 = align256(tile_heads * 8192u);
  const size_t total_bytes =
      sz_cu + sz_kv_off + sz_vamax + sz_kmean + 2u * sz_stats_p + sz_kfp8 + sz_ksc + sz_vfp8;

  at::Tensor scratch_buf = get_fp8_prefill_scratch_bytes(dev_idx, stream, total_bytes);
  uint8_t* base = reinterpret_cast<uint8_t*>(scratch_buf.data_ptr());
  size_t off = 0u;
  fp.cu_kv_tiles = reinterpret_cast<int32_t*>(base + off); off += sz_cu;
  fp.kv_tile_offset = reinterpret_cast<int32_t*>(base + off); off += sz_kv_off;
  fp.v_amax = reinterpret_cast<float*>(base + off); off += sz_vamax;
  if (external_k_mean != nullptr) {
    fp.k_mean = external_k_mean;
  } else {
    fp.k_mean = reinterpret_cast<float*>(base + off);
    off += sz_kmean;
  }
  fp.v_amax_partials = reinterpret_cast<float*>(base + off); off += sz_stats_p;
  fp.k_mean_partials = reinterpret_cast<float*>(base + off); off += sz_stats_p;
  fp.k_fp8 = base + off; off += sz_kfp8;
  fp.k_scale = reinterpret_cast<float*>(base + off); off += sz_ksc;
  fp.v_fp8_T = base + off;
  fp.total_kv_tiles_ub = total_kv_tiles_ub;
  fp.stats_splits = stats_splits;
  return scratch_buf;
}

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
  const int64_t max_v3_q_len =
      (!custom_mask.has_value() && !causal)
          ? 2048
          : static_cast<int64_t>(nvfp4_attn::kMaxQLen);
  TORCH_CHECK(q_len >= 1 && q_len <= max_v3_q_len,
              "q_len must be in [1, ", max_v3_q_len, "], got ", q_len);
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
  params.lse_out = nullptr;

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
  params.bt_stride_head = 0;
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
      stream,
      false,
      attn_pdl_enabled()));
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
    bool causal,
    const std::optional<at::Tensor>& lse_out) {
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
  const int64_t max_bf16_q_len =
      (!custom_mask.has_value() && !causal && window_left < 0)
          ? 2048
          : static_cast<int64_t>(nvfp4_attn::kMaxQLen);
  TORCH_CHECK(q_len >= 1 && q_len <= max_bf16_q_len,
              "q_len must be in [1, ", max_bf16_q_len, "], got ", q_len);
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
  if (lse_out.has_value()) {
    const at::Tensor& lo = *lse_out;
    check_same_cuda_device(lo, dev_idx, "lse_out");
    TORCH_CHECK(lo.is_contiguous() && lo.scalar_type() == at::kFloat &&
                    lo.numel() == batch_size * q_len * num_qo_heads,
                "lse_out must be contiguous CUDA float32 [B * q_len, num_qo_heads]");
    params.lse_out = lo.data_ptr<float>();
  } else {
    params.lse_out = nullptr;
  }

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
      stream,
      attn_pdl_enabled()));
}

void nvfp4_nope_attn_v3_cuda(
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
    bool use_fp8_tc,
    bool use_nvfp4_qk,
    const std::optional<at::Tensor>& lse_out) {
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
  const int64_t max_v3_q_len =
      (!custom_mask.has_value() && !causal)
          ? 2048
          : static_cast<int64_t>(nvfp4_attn::kMaxQLen);
  TORCH_CHECK(q_len >= 1 && q_len <= max_v3_q_len,
              "q_len must be in [1, ", max_v3_q_len, "], got ", q_len);
  TORCH_CHECK(q.size(0) % q_len == 0, "q.size(0) must be divisible by q_len");
  const int64_t batch_size = q.size(0) / q_len;
  const int64_t num_qo_heads = q.size(1);
  TORCH_CHECK(k_cache.dim() == 4, "k_cache must be 4D paged tensor");
  const int64_t num_kv_heads = is_hnd ? k_cache.size(1) : k_cache.size(2);
  TORCH_CHECK(num_kv_heads > 0 && num_qo_heads > 0 && (num_qo_heads % num_kv_heads) == 0,
              "num_qo_heads must be a positive multiple of num_kv_heads");
  const int64_t gqa_group = num_qo_heads / num_kv_heads;
  TORCH_CHECK(gqa_group >= 1 && gqa_group <= static_cast<int64_t>(nvfp4_attn::kGqaGroup),
              "GQA group ratio must be in [1, 16], got ", gqa_group);
  TORCH_CHECK(is_power_of_two(page_size) && page_size >= 1 && page_size <= 256,
              "page_size must be a power of two in [1, 256], got ", page_size);

  TORCH_CHECK(block_tables.scalar_type() == at::kInt &&
                  (block_tables.dim() == 2 || block_tables.dim() == 3) &&
                  block_tables.size(0) >= batch_size &&
                  block_tables.stride(block_tables.dim() - 1) == 1,
              "block_tables must be CUDA int32 [>=B, max_pages] or [>=B, H_kv, max_pages]");
  if (block_tables.dim() == 3) {
    TORCH_CHECK(block_tables.size(1) == num_kv_heads,
                "3D block_tables.size(1) must equal num_kv_heads");
  }
  const int64_t bt_cols = block_tables.size(block_tables.dim() - 1);
  TORCH_CHECK(bt_cols <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()),
              "block_tables cols exceeds uint32_t max");
  check_ptr_aligned(block_tables.data_ptr(), 4, "block_tables");
  TORCH_CHECK(max_seq_len_hint >= 0, "max_seq_len_hint must be >= 0");
  TORCH_CHECK(seq_lens.is_contiguous() && seq_lens.scalar_type() == at::kInt &&
                  seq_lens.numel() >= batch_size,
              "seq_lens must be contiguous CUDA int32 [>=B]");
  check_ptr_aligned(seq_lens.data_ptr(), 4, "seq_lens");
  TORCH_CHECK(workspace.is_contiguous(), "workspace must be contiguous CUDA tensor");
  const int64_t workspace_floats = (workspace.numel() * workspace.element_size()) / 4;
  check_ptr_aligned(workspace.data_ptr(), 16, "workspace");

  nvfp4_attn::Nvfp4KvParams v3p{};
  v3p.q = reinterpret_cast<const bf16_t*>(q.data_ptr());
  v3p.k_cache = reinterpret_cast<const uint8_t*>(k_cache.data_ptr());
  v3p.v_cache = reinterpret_cast<const uint8_t*>(v_cache.data_ptr());
  v3p.block_tables = block_tables.data_ptr<int32_t>();
  v3p.seq_lens = seq_lens.data_ptr<int32_t>();
  v3p.out = reinterpret_cast<bf16_t*>(out.data_ptr());
  if (lse_out.has_value()) {
    const at::Tensor& lo = *lse_out;
    check_same_cuda_device(lo, dev_idx, "lse_out");
    TORCH_CHECK(lo.is_contiguous() && lo.scalar_type() == at::kFloat &&
                    lo.numel() == batch_size * q_len * num_qo_heads,
                "lse_out must be contiguous CUDA float32 [B * q_len, num_qo_heads]");
    v3p.lse_out = lo.data_ptr<float>();
  } else {
    v3p.lse_out = nullptr;
  }

  const int64_t packed_dim = head_dim / 2;
  const int64_t sf_dim = head_dim / 16;
  extract_kv_strides(
      k_cache, "k_cache", is_hnd, packed_dim, num_kv_heads, page_size, 16,
      v3p.k_stride_page, v3p.k_stride_head, v3p.k_stride_tok);
  extract_kv_strides(
      v_cache, "v_cache", is_hnd, packed_dim, num_kv_heads, page_size, 16,
      v3p.v_stride_page, v3p.v_stride_head, v3p.v_stride_tok);
  TORCH_CHECK(k_cache.size(0) == v_cache.size(0), "k_cache and v_cache num_pages mismatch");
  if (batch_size > 0) {
    TORCH_CHECK(k_cache.size(0) > 0, "k_cache/v_cache must have at least 1 page");
  }
  TORCH_CHECK(k_cache.size(0) <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()),
              "k_cache num_pages exceeds uint32_t max");

  TORCH_CHECK(k_sf.has_value() == v_sf.has_value(), "k_sf and v_sf must both be provided or both None");
  if (k_sf.has_value()) {
    check_same_cuda_device(*k_sf, dev_idx, "k_sf");
    check_same_cuda_device(*v_sf, dev_idx, "v_sf");
    v3p.k_sf = reinterpret_cast<const uint8_t*>(k_sf->data_ptr());
    v3p.v_sf = reinterpret_cast<const uint8_t*>(v_sf->data_ptr());
    extract_kv_strides(
        *k_sf, "k_sf", is_hnd, sf_dim, num_kv_heads, page_size, sf_dim,
        v3p.k_sf_stride_page, v3p.k_sf_stride_head, v3p.k_sf_stride_tok);
    extract_kv_strides(
        *v_sf, "v_sf", is_hnd, sf_dim, num_kv_heads, page_size, sf_dim,
        v3p.v_sf_stride_page, v3p.v_sf_stride_head, v3p.v_sf_stride_tok);
    TORCH_CHECK(k_sf->size(0) == k_cache.size(0) && v_sf->size(0) == v_cache.size(0),
                "k_sf/v_sf num_pages mismatch");
  } else {
    v3p.k_sf = nullptr;
    v3p.v_sf = nullptr;
  }

  if (custom_mask.has_value()) {
    const at::Tensor& cm_v3 = *custom_mask;
    check_same_cuda_device(cm_v3, dev_idx, "custom_mask");
    const int64_t min_mask_words = (q_len + 15) / 16;
    const bool is_u16_or_i16 =
        cm_v3.scalar_type() == at::kUInt16 || cm_v3.scalar_type() == at::kShort;
    TORCH_CHECK(cm_v3.is_contiguous() && cm_v3.dim() == 3 &&
                    is_u16_or_i16 && cm_v3.size(0) >= batch_size && cm_v3.size(1) == q_len &&
                    cm_v3.size(2) >= min_mask_words && cm_v3.size(2) <= 4,
                "invalid custom_mask shape/dtype");
    check_ptr_aligned(cm_v3.data_ptr(), 2, "custom_mask");
    v3p.custom_mask = reinterpret_cast<const uint16_t*>(cm_v3.data_ptr());
    v3p.mask_words_per_row = static_cast<uint32_t>(cm_v3.size(2));
  } else {
    v3p.custom_mask = nullptr;
    v3p.mask_words_per_row = 0u;
  }

  if (batch_size == 0) {
    return;
  }

  v3p.bt_stride_batch = block_tables.stride(0);
  v3p.bt_stride_head = (block_tables.dim() == 3) ? block_tables.stride(1) : 0;
  v3p.max_blocks_per_seq = static_cast<uint32_t>(bt_cols);
  v3p.num_pages = static_cast<uint32_t>(k_cache.size(0));
  v3p.batch_size = static_cast<uint32_t>(batch_size);
  v3p.q_len = static_cast<uint32_t>(q_len);
  v3p.num_kv_heads = static_cast<uint32_t>(num_kv_heads);
  v3p.gqa_group = static_cast<uint32_t>(gqa_group);
  v3p.head_dim = static_cast<uint32_t>(head_dim);
  v3p.page_shift = ctz_u32(static_cast<uint32_t>(page_size));
  v3p.page_mask = static_cast<uint32_t>(page_size - 1);
  v3p.bmm1_scale_log2e = static_cast<float>(bmm1_scale) * nvfp4_attn::kLog2E;
  v3p.bmm2_scale = static_cast<float>(bmm2_scale);
  v3p.causal = causal;

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  C10_CUDA_CHECK(nvfp4_attn::launch_nvfp4_nope_attn(
      v3p,
      reinterpret_cast<float*>(workspace.data_ptr()),
      workspace_floats,
      max_seq_len_hint > 0 ? static_cast<uint32_t>(max_seq_len_hint) : 0u,
      use_fp8_tc,
      dev_idx,
      stream,
      use_nvfp4_qk,
      attn_pdl_enabled()));
}

void update_kv_page_bounds_fp8_cuda(
    const at::Tensor& k_new,
    const at::Tensor& slot_locs,
    at::Tensor& k_bounds,
    int64_t page_size,
    int64_t sub_page_size,
    bool reset_pages) {
  TORCH_CHECK(k_new.is_cuda(), "k_new must be a CUDA tensor");
  const int dev_idx = k_new.get_device();
  const c10::cuda::CUDAGuard device_guard(k_new.device());
  check_same_cuda_device(slot_locs, dev_idx, "slot_locs");
  check_same_cuda_device(k_bounds, dev_idx, "k_bounds");

  TORCH_CHECK(k_new.scalar_type() == at::kBFloat16 && k_new.dim() == 3 && k_new.stride(2) == 1,
              "k_new must be BF16 [N, H_kv, D] with contiguous last dim");
  TORCH_CHECK(slot_locs.is_contiguous() && slot_locs.scalar_type() == at::kLong &&
                  slot_locs.dim() == 1 && slot_locs.size(0) == k_new.size(0),
              "slot_locs must be contiguous int64 [N]");
  TORCH_CHECK(k_bounds.is_contiguous() && k_bounds.element_size() == 1 && k_bounds.dim() == 5,
              "k_bounds must be contiguous 8-bit [num_pages, H_kv, sub_pages, 2, D]");
  const int64_t num_tokens = k_new.size(0);
  const int64_t num_kv_heads = k_new.size(1);
  const int64_t head_dim = k_new.size(2);
  TORCH_CHECK(head_dim == 128 || head_dim == 256, "head_dim must be 128 or 256");
  TORCH_CHECK(is_power_of_two(page_size) && page_size >= 1 && page_size <= 256,
              "page_size must be power of two in [1, 256]");
  TORCH_CHECK(is_power_of_two(sub_page_size) && sub_page_size >= 1 && sub_page_size <= page_size,
              "sub_page_size must divide page_size and be power of two");
  const int64_t sub_pages_per_page = page_size / sub_page_size;
  TORCH_CHECK(k_bounds.size(1) == num_kv_heads &&
                  k_bounds.size(2) == sub_pages_per_page &&
                  k_bounds.size(3) == 2 &&
                  k_bounds.size(4) == head_dim,
              "k_bounds shape mismatch");
  check_ptr_aligned(k_bounds.data_ptr(), 4, "k_bounds");

  if (num_tokens == 0) return;

  sparse_page::PageBoundsUpdateParams bp{};
  bp.k_new = reinterpret_cast<const bf16_t*>(k_new.data_ptr());
  bp.slot_locs = slot_locs.data_ptr<int64_t>();
  bp.k_bounds = reinterpret_cast<uint8_t*>(k_bounds.data_ptr());
  bp.k_stride_tok = k_new.stride(0);
  bp.k_stride_head = k_new.stride(1);
  bp.num_tokens = static_cast<uint32_t>(num_tokens);
  bp.num_pages = static_cast<uint32_t>(k_bounds.size(0));
  bp.num_kv_heads = static_cast<uint32_t>(num_kv_heads);
  bp.head_dim = static_cast<uint32_t>(head_dim);
  bp.page_shift = ctz_u32(static_cast<uint32_t>(page_size));
  bp.page_mask = static_cast<uint32_t>(page_size - 1);
  bp.sub_page_shift = ctz_u32(static_cast<uint32_t>(sub_page_size));
  bp.sub_pages_per_page = static_cast<uint32_t>(sub_pages_per_page);
  bp.reset_pages = reset_pages;

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  C10_CUDA_CHECK(sparse_page::launch_update_kv_page_bounds_fp8(bp, stream));
}

void sparse_page_score_topk_cuda(
    const at::Tensor& q,
    const at::Tensor& k_bounds,
    const at::Tensor& block_tables,
    const at::Tensor& seq_lens,
    at::Tensor& sparse_block_tables,
    at::Tensor& eff_seq_lens,
    at::Tensor& fallback_flags,
    at::Tensor& score_scratch,
    int64_t q_len,
    int64_t page_size,
    int64_t k_budget_pages,
    int64_t num_sink_pages,
    int64_t num_recent_pages,
    int64_t layer_idx,
    int64_t dense_first_n_layers,
    double bmm1_scale,
    double mass_threshold) {
  TORCH_CHECK(q.is_cuda(), "q must be a CUDA tensor");
  const int dev_idx = q.get_device();
  const c10::cuda::CUDAGuard device_guard(q.device());
  check_same_cuda_device(k_bounds, dev_idx, "k_bounds");
  check_same_cuda_device(block_tables, dev_idx, "block_tables");
  check_same_cuda_device(seq_lens, dev_idx, "seq_lens");
  check_same_cuda_device(sparse_block_tables, dev_idx, "sparse_block_tables");
  check_same_cuda_device(eff_seq_lens, dev_idx, "eff_seq_lens");
  check_same_cuda_device(fallback_flags, dev_idx, "fallback_flags");
  check_same_cuda_device(score_scratch, dev_idx, "score_scratch");

  TORCH_CHECK(q.is_contiguous() && q.scalar_type() == at::kBFloat16 && q.dim() == 3,
              "q must be contiguous BF16 [B * q_len, H_q, D]");
  const int64_t head_dim = q.size(2);
  TORCH_CHECK(head_dim == 128 || head_dim == 256, "head_dim must be 128 or 256");
  TORCH_CHECK(q_len >= 1 && q_len <= static_cast<int64_t>(nvfp4_attn::kMaxQLen) &&
                  (q.size(0) % q_len) == 0,
              "invalid q_len");
  const int64_t batch_size = q.size(0) / q_len;
  const int64_t num_qo_heads = q.size(1);

  TORCH_CHECK(k_bounds.is_contiguous() && k_bounds.element_size() == 1 && k_bounds.dim() == 5 &&
                  k_bounds.size(3) == 2 && k_bounds.size(4) == head_dim,
              "k_bounds must be contiguous 8-bit [num_pages, H_kv, sub_pages, 2, D]");
  check_ptr_aligned(k_bounds.data_ptr(), 16, "k_bounds");
  const int64_t num_kv_heads = k_bounds.size(1);
  const int64_t sub_pages = k_bounds.size(2);
  TORCH_CHECK(num_kv_heads > 0 && (num_qo_heads % num_kv_heads) == 0, "invalid GQA ratio");
  const int64_t gqa_group = num_qo_heads / num_kv_heads;
  TORCH_CHECK(gqa_group >= 1 && gqa_group <= 16, "gqa_group must be in [1, 16]");
  TORCH_CHECK(is_power_of_two(page_size) && page_size >= 1 && page_size <= 256, "invalid page_size");
  TORCH_CHECK(block_tables.scalar_type() == at::kInt && block_tables.dim() == 2 &&
                  block_tables.size(0) >= batch_size && block_tables.stride(1) == 1,
              "block_tables must be int32 [>=B, max_blocks]");
  TORCH_CHECK(seq_lens.is_contiguous() && seq_lens.scalar_type() == at::kInt &&
                  seq_lens.numel() >= batch_size,
              "seq_lens must be contiguous int32 [>=B]");
  TORCH_CHECK(sparse_block_tables.scalar_type() == at::kInt && sparse_block_tables.dim() == 3 &&
                  sparse_block_tables.size(0) >= batch_size &&
                  sparse_block_tables.size(1) == num_kv_heads &&
                  sparse_block_tables.stride(2) == 1,
              "sparse_block_tables must be int32 [>=B, H_kv, max_out_blocks]");
  TORCH_CHECK(eff_seq_lens.is_contiguous() && eff_seq_lens.scalar_type() == at::kInt &&
                  eff_seq_lens.numel() >= batch_size,
              "eff_seq_lens must be contiguous int32 [>=B]");
  TORCH_CHECK(fallback_flags.is_contiguous() && fallback_flags.scalar_type() == at::kInt &&
                  fallback_flags.numel() >= batch_size,
              "fallback_flags must be contiguous int32 [>=B]");
  TORCH_CHECK(score_scratch.scalar_type() == at::kFloat && score_scratch.dim() == 3 &&
                  score_scratch.size(0) >= batch_size &&
                  score_scratch.size(1) == num_kv_heads &&
                  score_scratch.size(2) >= block_tables.size(1) &&
                  score_scratch.stride(2) == 1,
              "score_scratch must be float32 [>=B, H_kv, >=max_blocks]");

  if (batch_size == 0) return;

  sparse_page::SparsePageScoreParams sp{};
  sp.q = reinterpret_cast<const bf16_t*>(q.data_ptr());
  sp.k_bounds = reinterpret_cast<const uint8_t*>(k_bounds.data_ptr());
  sp.block_tables = block_tables.data_ptr<int32_t>();
  sp.seq_lens = seq_lens.data_ptr<int32_t>();
  sp.sparse_block_tables = sparse_block_tables.data_ptr<int32_t>();
  sp.eff_seq_lens = eff_seq_lens.data_ptr<int32_t>();
  sp.fallback_flags = fallback_flags.data_ptr<int32_t>();
  sp.score_scratch = score_scratch.data_ptr<float>();
  sp.bt_stride_batch = block_tables.stride(0);
  sp.out_bt_stride_batch = sparse_block_tables.stride(0);
  sp.out_bt_stride_head = sparse_block_tables.stride(1);
  sp.score_stride_batch = score_scratch.stride(0);
  sp.score_stride_head = score_scratch.stride(1);
  sp.batch_size = static_cast<uint32_t>(batch_size);
  sp.q_len = static_cast<uint32_t>(q_len);
  sp.num_kv_heads = static_cast<uint32_t>(num_kv_heads);
  sp.gqa_group = static_cast<uint32_t>(gqa_group);
  sp.head_dim = static_cast<uint32_t>(head_dim);
  sp.page_shift = ctz_u32(static_cast<uint32_t>(page_size));
  sp.page_mask = static_cast<uint32_t>(page_size - 1);
  sp.sub_pages_per_page = static_cast<uint32_t>(sub_pages);
  sp.max_blocks_per_seq = static_cast<uint32_t>(block_tables.size(1));
  sp.max_out_blocks = static_cast<uint32_t>(sparse_block_tables.size(2));
  sp.num_pages = static_cast<uint32_t>(k_bounds.size(0));
  sp.k_budget_pages = static_cast<uint32_t>(k_budget_pages > 0 ? k_budget_pages : 1);
  sp.num_sink_pages = static_cast<uint32_t>(num_sink_pages >= 0 ? num_sink_pages : 0);
  sp.num_recent_pages = static_cast<uint32_t>(num_recent_pages >= 0 ? num_recent_pages : 0);
  sp.layer_idx = static_cast<uint32_t>(layer_idx >= 0 ? layer_idx : 0);
  sp.dense_first_n_layers = static_cast<uint32_t>(dense_first_n_layers >= 0 ? dense_first_n_layers : 0);
  sp.bmm1_scale = static_cast<float>(bmm1_scale);
  sp.mass_threshold = static_cast<float>(mass_threshold);

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  C10_CUDA_CHECK(sparse_page::launch_sparse_page_score_topk(sp, stream, attn_pdl_enabled(), dev_idx));
}

void fp8_prefill_attn_cuda(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& cu_seqlens_q,
    const at::Tensor& cu_seqlens_k,
    const std::optional<at::Tensor>& block_tables,
    const std::optional<at::Tensor>& smooth_k_workspace,
    at::Tensor& out,
    int64_t max_q_len,
    int64_t page_size,
    bool is_hnd,
    int64_t window_left,
    double sm_scale,
    bool causal,
    bool use_smooth_k) {
  TORCH_CHECK(q.is_cuda(), "q must be a CUDA tensor");
  const int dev_idx = q.get_device();
  const c10::cuda::CUDAGuard device_guard(q.device());
  check_same_cuda_device(k, dev_idx, "k");
  check_same_cuda_device(v, dev_idx, "v");
  check_same_cuda_device(cu_seqlens_q, dev_idx, "cu_seqlens_q");
  check_same_cuda_device(cu_seqlens_k, dev_idx, "cu_seqlens_k");
  check_same_cuda_device(out, dev_idx, "out");

  TORCH_CHECK(q.scalar_type() == at::kBFloat16 && q.dim() == 3 && q.size(2) == 128 && q.stride(2) == 1,
              "q must be 3D BF16 [total_q, H_q, 128] with contiguous head_dim=128");
  TORCH_CHECK(out.is_contiguous() && out.scalar_type() == at::kBFloat16 && out.sizes() == q.sizes(),
              "out must be contiguous BF16 matching q");
  check_ptr_aligned(q.data_ptr(), 8, "q");
  check_stride_aligned(q.size(0), q.stride(0), 2, 8, "q", "token");
  check_stride_aligned(q.size(1), q.stride(1), 2, 8, "q", "head");
  check_ptr_aligned(out.data_ptr(), 8, "out");
  check_ptr_aligned(k.data_ptr(), 16, "k");
  check_ptr_aligned(v.data_ptr(), 16, "v");
  TORCH_CHECK(cu_seqlens_q.is_contiguous() && cu_seqlens_q.scalar_type() == at::kInt &&
                  cu_seqlens_q.dim() == 1 && cu_seqlens_q.size(0) >= 1,
              "cu_seqlens_q must be contiguous int32 [B + 1]");
  const int64_t batch_size = cu_seqlens_q.size(0) - 1;
  if (batch_size <= 0 || max_q_len <= 0) return;

  const int64_t num_qo_heads = q.size(1);
  const bool is_paged = block_tables.has_value();

  fp8_prefill::Fp8PrefillParams fp{};
  fp.q = reinterpret_cast<const bf16_t*>(q.data_ptr());
  fp.q_stride_tok = q.stride(0);
  fp.q_stride_head = q.stride(1);
  fp.k = reinterpret_cast<const bf16_t*>(k.data_ptr());
  fp.v = reinterpret_cast<const bf16_t*>(v.data_ptr());
  fp.cu_seqlens_q = cu_seqlens_q.data_ptr<int32_t>();
  fp.cu_seqlens_k = cu_seqlens_k.data_ptr<int32_t>();
  fp.out = reinterpret_cast<bf16_t*>(out.data_ptr());

  int64_t num_kv_heads = 0;
  uint32_t total_kv_tiles_ub = 1u;
  if (is_paged) {
    const at::Tensor& bt = *block_tables;
    check_same_cuda_device(bt, dev_idx, "block_tables");
    TORCH_CHECK(k.scalar_type() == at::kBFloat16 && v.scalar_type() == at::kBFloat16 &&
                    k.dim() == 4 && v.dim() == 4 && k.size(3) == 128 && v.size(3) == 128 &&
                    k.stride(3) == 1 && v.stride(3) == 1 && k.size(0) == v.size(0),
                "paged k/v must be 4D BF16 with contiguous head_dim=128");
    TORCH_CHECK(is_power_of_two(page_size) && page_size >= 1 && page_size <= 256, "invalid page_size");
    TORCH_CHECK(bt.scalar_type() == at::kInt && bt.dim() == 2 && bt.size(0) >= batch_size && bt.stride(1) == 1,
                "block_tables must be int32 [>=B, max_blocks]");
    TORCH_CHECK(cu_seqlens_k.is_contiguous() && cu_seqlens_k.scalar_type() == at::kInt &&
                    cu_seqlens_k.dim() == 1 && cu_seqlens_k.size(0) == batch_size,
                "paged fp8_prefill_attn expects seq_lens int32 [B] in cu_seqlens_k (got len ",
                cu_seqlens_k.numel(), ", expected ", batch_size, ")");
    num_kv_heads = is_hnd ? k.size(1) : k.size(2);
    if (is_hnd) {
      TORCH_CHECK(k.size(2) == page_size && v.size(1) == num_kv_heads && v.size(2) == page_size, "HND mismatch");
      fp.k_stride_page = k.stride(0); fp.k_stride_head = k.stride(1); fp.k_stride_tok = k.stride(2);
      fp.v_stride_page = v.stride(0); fp.v_stride_head = v.stride(1); fp.v_stride_tok = v.stride(2);
    } else {
      TORCH_CHECK(k.size(1) == page_size && v.size(1) == page_size && v.size(2) == num_kv_heads, "NHD mismatch");
      fp.k_stride_page = k.stride(0); fp.k_stride_tok = k.stride(1); fp.k_stride_head = k.stride(2);
      fp.v_stride_page = v.stride(0); fp.v_stride_tok = v.stride(1); fp.v_stride_head = v.stride(2);
    }
    check_stride_aligned(k.size(0), fp.k_stride_page, 2, 16, "k", "page");
    check_stride_aligned(num_kv_heads, fp.k_stride_head, 2, 16, "k", "head");
    check_stride_aligned(page_size, fp.k_stride_tok, 2, 16, "k", "token");
    check_stride_aligned(v.size(0), fp.v_stride_page, 2, 16, "v", "page");
    check_stride_aligned(num_kv_heads, fp.v_stride_head, 2, 16, "v", "head");
    check_stride_aligned(page_size, fp.v_stride_tok, 2, 16, "v", "token");
    fp.block_tables = bt.data_ptr<int32_t>();
    fp.bt_stride_batch = bt.stride(0);
    fp.page_shift = ctz_u32(static_cast<uint32_t>(page_size));
    fp.page_mask = static_cast<uint32_t>(page_size - 1);
    fp.max_blocks_per_seq = static_cast<uint32_t>(bt.size(1));
    fp.num_pages = static_cast<uint32_t>(k.size(0));
    const int64_t max_seq_ub = bt.size(1) * page_size;
    const int64_t swa_tiles_ub = (window_left >= 0)
        ? ((max_q_len + window_left + 127) / 64)
        : ((max_seq_ub + 63) / 64);
    const int64_t seq_tiles_ub = std::min<int64_t>((max_seq_ub + 63) / 64, swa_tiles_ub);
    total_kv_tiles_ub = static_cast<uint32_t>(std::max<int64_t>(1, batch_size * seq_tiles_ub));
  } else {
    TORCH_CHECK(k.scalar_type() == at::kBFloat16 && v.scalar_type() == at::kBFloat16 &&
                    k.dim() == 3 && v.dim() == 3 && k.sizes() == v.sizes() &&
                    k.size(2) == 128 && k.stride(2) == 1 && v.stride(2) == 1,
                "ragged k/v must be 3D BF16 [total_k, H_kv, 128] with contiguous head_dim");
    TORCH_CHECK(cu_seqlens_k.is_contiguous() && cu_seqlens_k.scalar_type() == at::kInt &&
                    cu_seqlens_k.dim() == 1 && cu_seqlens_k.size(0) == batch_size + 1,
                "ragged cu_seqlens_k must be contiguous int32 [B + 1]");
    num_kv_heads = k.size(1);
    fp.k_stride_tok = k.stride(0);
    fp.k_stride_head = k.stride(1);
    fp.v_stride_tok = v.stride(0);
    fp.v_stride_head = v.stride(1);
    check_stride_aligned(k.size(0), fp.k_stride_tok, 2, 16, "k", "token");
    check_stride_aligned(num_kv_heads, fp.k_stride_head, 2, 16, "k", "head");
    check_stride_aligned(v.size(0), fp.v_stride_tok, 2, 16, "v", "token");
    check_stride_aligned(num_kv_heads, fp.v_stride_head, 2, 16, "v", "head");
    fp.block_tables = nullptr;
    fp.bt_stride_batch = 0;
    fp.page_shift = 0;
    fp.page_mask = 0;
    fp.max_blocks_per_seq = 0;
    fp.num_pages = 0;
    total_kv_tiles_ub = static_cast<uint32_t>(std::max<int64_t>(1, (k.size(0) + 63) / 64 + batch_size));
  }

  TORCH_CHECK(num_kv_heads > 0 && (num_qo_heads % num_kv_heads) == 0, "invalid GQA ratio");
  float* smooth_ptr = nullptr;
  if (smooth_k_workspace.has_value() && use_smooth_k) {
    const at::Tensor& sw = *smooth_k_workspace;
    check_same_cuda_device(sw, dev_idx, "smooth_k_workspace");
    TORCH_CHECK(sw.is_contiguous() && sw.scalar_type() == at::kFloat &&
                    sw.numel() >= batch_size * num_kv_heads * 128,
                "smooth_k_workspace must be contiguous float32 with >= B * H_kv * 128 elements");
    smooth_ptr = sw.data_ptr<float>();
  }

  fp.batch_size = static_cast<uint32_t>(batch_size);
  fp.num_qo_heads = static_cast<uint32_t>(num_qo_heads);
  fp.num_kv_heads = static_cast<uint32_t>(num_kv_heads);
  fp.gqa_group = static_cast<uint32_t>(num_qo_heads / num_kv_heads);
  fp.max_q_tiles = static_cast<uint32_t>((max_q_len + 127) / 128);
  fp.window_left = static_cast<int32_t>(window_left);
  fp.sm_scale_log2e = static_cast<float>(sm_scale) * nvfp4_attn::kLog2E;
  fp.causal = causal;

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  at::Tensor scratch_guard = bind_fp8_prefill_scratch(
      fp, dev_idx, stream, batch_size, num_kv_heads, total_kv_tiles_ub, smooth_ptr);
  C10_CUDA_CHECK(fp8_prefill::launch_fp8_prefill_attn(
      fp, is_paged, use_smooth_k, stream, attn_pdl_enabled()));
}

void xattn_fp8_prefill_attn_cuda(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& cu_seqlens_q,
    const at::Tensor& cu_seqlens_k,
    const std::optional<at::Tensor>& block_tables,
    const std::optional<at::Tensor>& smooth_k_workspace,
    at::Tensor& block_mask,
    at::Tensor& score_scratch,
    at::Tensor& out,
    int64_t max_q_len,
    int64_t max_kv_len,
    int64_t page_size,
    bool is_hnd,
    int64_t window_left,
    double sm_scale,
    bool causal,
    bool use_smooth_k,
    int64_t stride_s,
    int64_t num_sink_blocks,
    int64_t num_local_blocks,
    int64_t min_dense_blocks,
    double mass_threshold,
    double dense_fallback_ratio) {
  TORCH_CHECK(q.is_cuda(), "q must be CUDA");
  const int dev_idx = q.get_device();
  const c10::cuda::CUDAGuard device_guard(q.device());
  check_same_cuda_device(k, dev_idx, "k");
  check_same_cuda_device(v, dev_idx, "v");
  check_same_cuda_device(cu_seqlens_q, dev_idx, "cu_seqlens_q");
  check_same_cuda_device(cu_seqlens_k, dev_idx, "cu_seqlens_k");
  check_same_cuda_device(block_mask, dev_idx, "block_mask");
  check_same_cuda_device(score_scratch, dev_idx, "score_scratch");
  check_same_cuda_device(out, dev_idx, "out");

  TORCH_CHECK(q.scalar_type() == at::kBFloat16 && q.dim() == 3 && q.size(2) == 128 && q.stride(2) == 1,
              "q must be 3D BF16 [total_q, H_q, 128] with contiguous head_dim=128");
  TORCH_CHECK(out.is_contiguous() && out.scalar_type() == at::kBFloat16 && out.sizes() == q.sizes(),
              "out must match q");
  check_ptr_aligned(q.data_ptr(), 8, "q");
  check_stride_aligned(q.size(0), q.stride(0), 2, 8, "q", "token");
  check_stride_aligned(q.size(1), q.stride(1), 2, 8, "q", "head");
  check_ptr_aligned(out.data_ptr(), 8, "out");
  check_ptr_aligned(k.data_ptr(), 16, "k");
  check_ptr_aligned(v.data_ptr(), 16, "v");
  TORCH_CHECK(cu_seqlens_q.is_contiguous() && cu_seqlens_q.scalar_type() == at::kInt && cu_seqlens_q.dim() == 1,
              "cu_seqlens_q must be contiguous int32 [B + 1]");
  const int64_t batch_size = cu_seqlens_q.size(0) - 1;
  if (batch_size <= 0 || max_q_len <= 0 || max_kv_len <= 0) return;

  const int64_t num_qo_heads = q.size(1);
  const bool is_paged = block_tables.has_value();
  const int64_t max_q_tiles = (max_q_len + 127) / 128;
  const int64_t max_kv_tiles = (max_kv_len + 63) / 64;
  const int64_t mask_words = (max_kv_tiles + 31) / 32;

  TORCH_CHECK(block_mask.is_contiguous() && block_mask.element_size() == 4 &&
                  block_mask.numel() >= batch_size * num_qo_heads * max_q_tiles * mask_words,
              "block_mask must be contiguous 32-bit [B, H_q, max_q_tiles, mask_words]");
  TORCH_CHECK(score_scratch.is_contiguous() && score_scratch.scalar_type() == at::kFloat &&
                  score_scratch.numel() >= batch_size * num_qo_heads * max_q_tiles * max_kv_tiles,
              "score_scratch must be contiguous float32 [B, H_q, max_q_tiles, max_kv_tiles]");

  fp8_prefill::Fp8PrefillParams xp{};
  fp8_prefill::XAttnMaskParams xm{};
  xp.q = reinterpret_cast<const bf16_t*>(q.data_ptr());
  xp.q_stride_tok = q.stride(0);
  xp.q_stride_head = q.stride(1);
  xp.k = reinterpret_cast<const bf16_t*>(k.data_ptr());
  xp.v = reinterpret_cast<const bf16_t*>(v.data_ptr());
  xp.cu_seqlens_q = cu_seqlens_q.data_ptr<int32_t>();
  xp.cu_seqlens_k = cu_seqlens_k.data_ptr<int32_t>();
  xp.out = reinterpret_cast<bf16_t*>(out.data_ptr());

  int64_t num_kv_heads = 0;
  uint32_t total_kv_tiles_ub = 1u;
  if (is_paged) {
    const at::Tensor& bt = *block_tables;
    check_same_cuda_device(bt, dev_idx, "block_tables");
    TORCH_CHECK(k.scalar_type() == at::kBFloat16 && v.scalar_type() == at::kBFloat16 &&
                    k.dim() == 4 && v.dim() == 4 && k.size(3) == 128 && v.size(3) == 128 &&
                    k.stride(3) == 1 && v.stride(3) == 1 && k.size(0) == v.size(0),
                "paged k/v must be 4D BF16 with contiguous head_dim=128");
    TORCH_CHECK(is_power_of_two(page_size) && page_size >= 1 && page_size <= 256, "invalid page_size");
    TORCH_CHECK(bt.scalar_type() == at::kInt && bt.dim() == 2 && bt.size(0) >= batch_size && bt.stride(1) == 1,
                "block_tables must be int32 [>=B, max_blocks]");
    TORCH_CHECK(cu_seqlens_k.is_contiguous() && cu_seqlens_k.scalar_type() == at::kInt &&
                    cu_seqlens_k.dim() == 1 && cu_seqlens_k.size(0) == batch_size,
                "paged xattn_fp8_prefill_attn expects seq_lens int32 [B] in cu_seqlens_k (got len ",
                cu_seqlens_k.numel(), ", expected ", batch_size, ")");
    num_kv_heads = is_hnd ? k.size(1) : k.size(2);
    if (is_hnd) {
      TORCH_CHECK(k.size(2) == page_size && v.size(1) == num_kv_heads && v.size(2) == page_size, "HND mismatch");
      xp.k_stride_page = k.stride(0); xp.k_stride_head = k.stride(1); xp.k_stride_tok = k.stride(2);
      xp.v_stride_page = v.stride(0); xp.v_stride_head = v.stride(1); xp.v_stride_tok = v.stride(2);
    } else {
      TORCH_CHECK(k.size(1) == page_size && v.size(1) == page_size && v.size(2) == num_kv_heads, "NHD mismatch");
      xp.k_stride_page = k.stride(0); xp.k_stride_tok = k.stride(1); xp.k_stride_head = k.stride(2);
      xp.v_stride_page = v.stride(0); xp.v_stride_tok = v.stride(1); xp.v_stride_head = v.stride(2);
    }
    check_stride_aligned(k.size(0), xp.k_stride_page, 2, 16, "k", "page");
    check_stride_aligned(num_kv_heads, xp.k_stride_head, 2, 16, "k", "head");
    check_stride_aligned(page_size, xp.k_stride_tok, 2, 16, "k", "token");
    check_stride_aligned(v.size(0), xp.v_stride_page, 2, 16, "v", "page");
    check_stride_aligned(num_kv_heads, xp.v_stride_head, 2, 16, "v", "head");
    check_stride_aligned(page_size, xp.v_stride_tok, 2, 16, "v", "token");
    xp.block_tables = bt.data_ptr<int32_t>();
    xp.bt_stride_batch = bt.stride(0);
    xp.page_shift = ctz_u32(static_cast<uint32_t>(page_size));
    xp.page_mask = static_cast<uint32_t>(page_size - 1);
    xp.max_blocks_per_seq = static_cast<uint32_t>(bt.size(1));
    xp.num_pages = static_cast<uint32_t>(k.size(0));
    const int64_t max_seq_ub = std::min<int64_t>(bt.size(1) * page_size, max_kv_len);
    const int64_t swa_tiles_ub = (window_left >= 0)
        ? ((max_q_len + window_left + 127) / 64)
        : ((max_seq_ub + 63) / 64);
    const int64_t seq_tiles_ub = std::min<int64_t>((max_seq_ub + 63) / 64, swa_tiles_ub);
    total_kv_tiles_ub = static_cast<uint32_t>(std::max<int64_t>(1, batch_size * seq_tiles_ub));
  } else {
    TORCH_CHECK(k.scalar_type() == at::kBFloat16 && v.scalar_type() == at::kBFloat16 &&
                    k.dim() == 3 && v.dim() == 3 && k.sizes() == v.sizes() &&
                    k.size(2) == 128 && k.stride(2) == 1 && v.stride(2) == 1,
                "ragged k/v must be 3D BF16 [total_k, H_kv, 128] with contiguous head_dim");
    TORCH_CHECK(cu_seqlens_k.is_contiguous() && cu_seqlens_k.scalar_type() == at::kInt &&
                    cu_seqlens_k.dim() == 1 && cu_seqlens_k.size(0) == batch_size + 1,
                "ragged cu_seqlens_k must be contiguous int32 [B + 1]");
    num_kv_heads = k.size(1);
    xp.k_stride_tok = k.stride(0);
    xp.k_stride_head = k.stride(1);
    xp.v_stride_tok = v.stride(0);
    xp.v_stride_head = v.stride(1);
    check_stride_aligned(k.size(0), xp.k_stride_tok, 2, 16, "k", "token");
    check_stride_aligned(num_kv_heads, xp.k_stride_head, 2, 16, "k", "head");
    check_stride_aligned(v.size(0), xp.v_stride_tok, 2, 16, "v", "token");
    check_stride_aligned(num_kv_heads, xp.v_stride_head, 2, 16, "v", "head");
    xp.block_tables = nullptr;
    xp.bt_stride_batch = 0;
    xp.page_shift = 0;
    xp.page_mask = 0;
    xp.max_blocks_per_seq = 0;
    xp.num_pages = 0;
    total_kv_tiles_ub = static_cast<uint32_t>(std::max<int64_t>(1, (k.size(0) + 63) / 64 + batch_size));
  }

  TORCH_CHECK(num_kv_heads > 0 && (num_qo_heads % num_kv_heads) == 0, "invalid GQA ratio");
  float* smooth_ptr = nullptr;
  if (smooth_k_workspace.has_value() && use_smooth_k) {
    const at::Tensor& sw = *smooth_k_workspace;
    check_same_cuda_device(sw, dev_idx, "smooth_k_workspace");
    TORCH_CHECK(sw.is_contiguous() && sw.scalar_type() == at::kFloat &&
                    sw.numel() >= batch_size * num_kv_heads * 128,
                "smooth_k_workspace must be contiguous float32 with >= B * H_kv * 128 elements");
    smooth_ptr = sw.data_ptr<float>();
  }

  xp.batch_size = static_cast<uint32_t>(batch_size);
  xp.num_qo_heads = static_cast<uint32_t>(num_qo_heads);
  xp.num_kv_heads = static_cast<uint32_t>(num_kv_heads);
  xp.gqa_group = static_cast<uint32_t>(num_qo_heads / num_kv_heads);
  xp.max_q_tiles = static_cast<uint32_t>(max_q_tiles);
  xp.window_left = static_cast<int32_t>(window_left);
  xp.sm_scale_log2e = static_cast<float>(sm_scale) * nvfp4_attn::kLog2E;
  xp.causal = causal;

  xm.q = xp.q;
  xm.k = xp.k;
  xm.cu_seqlens_q = xp.cu_seqlens_q;
  xm.cu_seqlens_k = xp.cu_seqlens_k;
  xm.block_tables = xp.block_tables;
  xm.block_mask = reinterpret_cast<uint32_t*>(block_mask.data_ptr());
  xm.score_scratch = score_scratch.data_ptr<float>();
  xm.q_stride_tok = xp.q_stride_tok;
  xm.q_stride_head = xp.q_stride_head;
  xm.k_stride_page = xp.k_stride_page;
  xm.k_stride_head = xp.k_stride_head;
  xm.k_stride_tok = xp.k_stride_tok;
  xm.bt_stride_batch = xp.bt_stride_batch;
  xm.batch_size = xp.batch_size;
  xm.num_qo_heads = xp.num_qo_heads;
  xm.num_kv_heads = xp.num_kv_heads;
  xm.gqa_group = xp.gqa_group;
  xm.max_q_tiles = xp.max_q_tiles;
  xm.max_kv_tiles = static_cast<uint32_t>(max_kv_tiles);
  xm.mask_words_per_qtile = static_cast<uint32_t>(mask_words);
  xm.page_shift = xp.page_shift;
  xm.page_mask = xp.page_mask;
  xm.max_blocks_per_seq = xp.max_blocks_per_seq;
  xm.num_pages = xp.num_pages;
  xm.window_left = xp.window_left;
  xm.stride_s = static_cast<uint32_t>(stride_s >= 16 ? 16 : 8);
  xm.num_sink_blocks = static_cast<uint32_t>(num_sink_blocks >= 0 ? num_sink_blocks : 2);
  xm.num_local_blocks = static_cast<uint32_t>(num_local_blocks >= 0 ? num_local_blocks : 8);
  xm.min_dense_blocks = static_cast<uint32_t>(min_dense_blocks >= 0 ? min_dense_blocks : 64);
  xm.sm_scale = static_cast<float>(sm_scale);
  xm.mass_threshold = static_cast<float>(mass_threshold);
  xm.dense_fallback_ratio = static_cast<float>(dense_fallback_ratio);
  xm.causal = causal;

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  at::Tensor scratch_guard = bind_fp8_prefill_scratch(
      xp, dev_idx, stream, batch_size, num_kv_heads, total_kv_tiles_ub, smooth_ptr);
  C10_CUDA_CHECK(fp8_prefill::launch_xattn_fp8_prefill_attn(
      xm, xp, is_paged, use_smooth_k, stream, attn_pdl_enabled()));
}

void nvfp4_cascade_prefix_merge_cuda(
    const at::Tensor& o_prefix,
    const at::Tensor& lse_prefix,
    const at::Tensor& o_suffix,
    const at::Tensor& lse_suffix,
    at::Tensor& out,
    const std::optional<at::Tensor>& lse_out,
    bool lse_is_log2) {
  TORCH_CHECK(o_prefix.is_cuda(), "o_prefix must be CUDA");
  const int dev_idx = o_prefix.get_device();
  const c10::cuda::CUDAGuard device_guard(o_prefix.device());
  check_same_cuda_device(lse_prefix, dev_idx, "lse_prefix");
  check_same_cuda_device(o_suffix, dev_idx, "o_suffix");
  check_same_cuda_device(lse_suffix, dev_idx, "lse_suffix");
  check_same_cuda_device(out, dev_idx, "out");

  TORCH_CHECK(o_prefix.is_contiguous() && o_suffix.is_contiguous() && out.is_contiguous() &&
                  o_prefix.scalar_type() == at::kBFloat16 &&
                  o_suffix.scalar_type() == at::kBFloat16 &&
                  out.scalar_type() == at::kBFloat16 &&
                  o_prefix.sizes() == o_suffix.sizes() &&
                  out.sizes() == o_prefix.sizes() &&
                  o_prefix.dim() >= 2,
              "o_prefix, o_suffix, out must be contiguous BF16 matching [..., head_dim]");
  const int64_t head_dim = o_prefix.size(-1);
  TORCH_CHECK(head_dim > 0 && (head_dim % 4) == 0, "head_dim must be positive multiple of 4");
  const int64_t num_rows = o_prefix.numel() / head_dim;
  TORCH_CHECK(lse_prefix.is_contiguous() && lse_prefix.scalar_type() == at::kFloat &&
                  lse_prefix.numel() == num_rows,
              "lse_prefix must be contiguous float32 [num_rows]");
  TORCH_CHECK(lse_suffix.is_contiguous() && lse_suffix.scalar_type() == at::kFloat &&
                  lse_suffix.numel() == num_rows,
              "lse_suffix must be contiguous float32 [num_rows]");

  float* lse_out_ptr = nullptr;
  if (lse_out.has_value()) {
    const at::Tensor& lo = *lse_out;
    check_same_cuda_device(lo, dev_idx, "lse_out");
    TORCH_CHECK(lo.is_contiguous() && lo.scalar_type() == at::kFloat && lo.numel() == num_rows,
                "lse_out must be contiguous float32 [num_rows]");
    lse_out_ptr = lo.data_ptr<float>();
  }

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  C10_CUDA_CHECK(nvfp4_attn::launch_nvfp4_cascade_prefix_merge(
      reinterpret_cast<const bf16_t*>(o_prefix.data_ptr()),
      lse_prefix.data_ptr<float>(),
      reinterpret_cast<const bf16_t*>(o_suffix.data_ptr()),
      lse_suffix.data_ptr<float>(),
      reinterpret_cast<bf16_t*>(out.data_ptr()),
      lse_out_ptr,
      static_cast<uint32_t>(num_rows),
      static_cast<uint32_t>(head_dim),
      lse_is_log2,
      stream,
      attn_pdl_enabled()));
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
      "float bmm1_scale, float bmm2_scale, bool causal, Tensor(c!)? lse_out=None) -> ()");
  m.def(
      "nvfp4_nope_attn_v3("
      "Tensor q, Tensor k_cache, Tensor v_cache, "
      "Tensor? k_sf, Tensor? v_sf, "
      "Tensor block_tables, Tensor seq_lens, Tensor? custom_mask, "
      "Tensor(a!) workspace, Tensor(b!) out, "
      "int q_len, int page_size, bool is_hnd, "
      "float bmm1_scale, float bmm2_scale, bool causal, int max_seq_len_hint, "
      "bool use_fp8_tc=False, bool use_nvfp4_qk=False, Tensor(c!)? lse_out=None) -> ()");
  m.def(
      "update_kv_page_bounds_fp8("
      "Tensor k_new, Tensor slot_locs, Tensor(a!) k_bounds, "
      "int page_size, int sub_page_size, bool reset_pages=False) -> ()");
  m.def(
      "sparse_page_score_topk("
      "Tensor q, Tensor k_bounds, Tensor block_tables, Tensor seq_lens, "
      "Tensor(a!) sparse_block_tables, Tensor(b!) eff_seq_lens, "
      "Tensor(c!) fallback_flags, Tensor(d!) score_scratch, "
      "int q_len, int page_size, int k_budget_pages, int num_sink_pages, "
      "int num_recent_pages, int layer_idx, int dense_first_n_layers, "
      "float bmm1_scale, float mass_threshold) -> ()");
  m.def(
      "fp8_prefill_attn("
      "Tensor q, Tensor k, Tensor v, Tensor cu_seqlens_q, Tensor cu_seqlens_k, "
      "Tensor? block_tables, Tensor? smooth_k_workspace, Tensor(a!) out, "
      "int max_q_len, int page_size, bool is_hnd, int window_left, "
      "float sm_scale, bool causal, bool use_smooth_k=True) -> ()");
  m.def(
      "xattn_fp8_prefill_attn("
      "Tensor q, Tensor k, Tensor v, Tensor cu_seqlens_q, Tensor cu_seqlens_k, "
      "Tensor? block_tables, Tensor? smooth_k_workspace, "
      "Tensor(a!) block_mask, Tensor(b!) score_scratch, Tensor(c!) out, "
      "int max_q_len, int max_kv_len, int page_size, bool is_hnd, int window_left, "
      "float sm_scale, bool causal, bool use_smooth_k=True, "
      "int stride_s=8, int num_sink_blocks=2, int num_local_blocks=8, "
      "int min_dense_blocks=64, float mass_threshold=0.95, float dense_fallback_ratio=0.50) -> ()");
  m.def(
      "nvfp4_cascade_prefix_merge("
      "Tensor o_prefix, Tensor lse_prefix, Tensor o_suffix, Tensor lse_suffix, "
      "Tensor(a!) out, Tensor(b!)? lse_out=None, bool lse_is_log2=True) -> ()");
}

TORCH_LIBRARY_IMPL(blackwell_nvfp4, CompositeImplicitAutograd, m) {
  m.impl("init_nvfp4_attn_carveouts", &blackwell_nvfp4::init_nvfp4_attn_carveouts);
}

TORCH_LIBRARY_IMPL(blackwell_nvfp4, CUDA, m) {
  m.impl("nvfp4_nope_attn", &blackwell_nvfp4::nvfp4_nope_attn_cuda);
  m.impl("bf16_swa_attn", &blackwell_nvfp4::bf16_swa_attn_cuda);
  m.impl("nvfp4_nope_attn_v3", &blackwell_nvfp4::nvfp4_nope_attn_v3_cuda);
  m.impl("update_kv_page_bounds_fp8", &blackwell_nvfp4::update_kv_page_bounds_fp8_cuda);
  m.impl("sparse_page_score_topk", &blackwell_nvfp4::sparse_page_score_topk_cuda);
  m.impl("fp8_prefill_attn", &blackwell_nvfp4::fp8_prefill_attn_cuda);
  m.impl("xattn_fp8_prefill_attn", &blackwell_nvfp4::xattn_fp8_prefill_attn_cuda);
  m.impl("nvfp4_cascade_prefix_merge", &blackwell_nvfp4::nvfp4_cascade_prefix_merge_cuda);
}
