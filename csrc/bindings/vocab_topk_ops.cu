// PyTorch CUDA bindings for SM120a bit-exact zero-tanhf monotonic
// `logit_softcap_topk64` (Muse 202K, Gemma-4 262K, Qwen 152K).

#include "../kernels/sm120_vocab_topk.cuh"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <map>
#include <mutex>
#include <torch/library.h>
#include <tuple>
#include <utility>
#include <vector>

namespace blackwell_turbo {
namespace {

constexpr int64_t kVocabScratchKeys = 262144;  // 2 MB: covers M*S <= 4096 shards

using StreamKey = std::pair<int, cudaStream_t>;

struct VocabTopkScratch {
  at::Tensor shard_keys;
  uint64_t* ptr = nullptr;
  size_t capacity = 0;
};

std::mutex& vocab_scratch_mutex() {
  static std::mutex mtx;
  return mtx;
}

std::map<StreamKey, VocabTopkScratch>& vocab_scratch_global_map() {
  static std::map<StreamKey, VocabTopkScratch> m;
  return m;
}

VocabTopkScratch allocate_vocab_scratch(int dev_idx) {
  const c10::cuda::CUDAGuard device_guard(dev_idx);
  const auto i64_opts = at::TensorOptions().dtype(at::kLong).device(at::kCUDA, dev_idx);
  VocabTopkScratch s;
  s.shard_keys = at::empty({kVocabScratchKeys}, i64_opts);
  s.ptr = reinterpret_cast<uint64_t*>(s.shard_keys.data_ptr());
  s.capacity = static_cast<size_t>(s.shard_keys.numel());
  return s;
}

const VocabTopkScratch& get_vocab_scratch(int dev_idx, cudaStream_t stream) {
  thread_local std::vector<std::pair<StreamKey, const VocabTopkScratch*>> tl_cache;
  const StreamKey key{dev_idx, stream};
  for (const auto& kv : tl_cache) {
    if (kv.first == key) {
      return *kv.second;
    }
  }

  std::lock_guard<std::mutex> lock(vocab_scratch_mutex());
  auto& gmap = vocab_scratch_global_map();
  auto it = gmap.find(key);
  if (it != gmap.end()) {
    tl_cache.emplace_back(key, &it->second);
    return it->second;
  }

  cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
  const bool capturing =
      (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess) &&
      (cap_status != cudaStreamCaptureStatusNone);
  if (capturing) {
    // Never alias default_stream scratch onto a non-default capture stream
    // (concurrent execution would corrupt shard_keys). Return empty scratch so
    // the launcher cleanly takes the race-free S=1 single-kernel path unless
    // vocab_topk_warmup was called on this capture stream beforehand.
    static const VocabTopkScratch kEmptyScratch{};
    return kEmptyScratch;
  }

  auto inserted = gmap.emplace(key, allocate_vocab_scratch(dev_idx));
  tl_cache.emplace_back(key, &inserted.first->second);
  return inserted.first->second;
}

void vocab_topk_warmup_impl(int64_t device_index) {
  const int dev_idx =
      (device_index >= 0) ? static_cast<int>(device_index) : static_cast<int>(c10::cuda::current_device());
  const cudaStream_t cur_stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  const cudaStream_t def_stream = c10::cuda::getDefaultCUDAStream(dev_idx).stream();
  (void)get_vocab_scratch(dev_idx, cur_stream);
  if (def_stream != cur_stream) {
    (void)get_vocab_scratch(dev_idx, def_stream);
  }
}

void logit_softcap_topk64_out_cuda(
    const at::Tensor& logits,
    double softcap,
    double logit_scale,
    at::Tensor& top64_vals,
    at::Tensor& top64_ids,
    at::Tensor& argmax_out) {
  TORCH_CHECK(logits.dim() == 2, "logits must be 2D [M, V]");
  const at::Tensor logits_c = logits.is_contiguous() ? logits : logits.contiguous();
  const int dev_idx = logits_c.get_device();
  const c10::cuda::CUDAGuard device_guard(logits_c.device());
  TORCH_CHECK(logits_c.is_cuda(), "logits must be a CUDA tensor");
  TORCH_CHECK(logits_c.scalar_type() == at::kBFloat16, "logits must have dtype bfloat16");
  TORCH_CHECK(logit_scale > 0.0, "logit_scale must be strictly positive, got ", logit_scale);
  TORCH_CHECK(softcap >= 0.0, "softcap must be >= 0 (0 disables softcap), got ", softcap);

  const int64_t M = logits_c.size(0);
  const int64_t V = logits_c.size(1);
  TORCH_CHECK(M >= 1 && V >= 1, "M and V must be >= 1, got M=", M, ", V=", V);

  TORCH_CHECK(
      top64_vals.is_cuda() && top64_vals.is_contiguous() && top64_vals.get_device() == dev_idx &&
          top64_vals.scalar_type() == at::kFloat && top64_vals.dim() == 2 &&
          top64_vals.size(0) == M && top64_vals.size(1) == 64,
      "top64_vals must be contiguous CUDA float32 [M, 64]");
  TORCH_CHECK(
      top64_ids.is_cuda() && top64_ids.is_contiguous() && top64_ids.get_device() == dev_idx &&
          top64_ids.scalar_type() == at::kInt && top64_ids.dim() == 2 &&
          top64_ids.size(0) == M && top64_ids.size(1) == 64,
      "top64_ids must be contiguous CUDA int32 [M, 64]");
  TORCH_CHECK(
      argmax_out.is_cuda() && argmax_out.is_contiguous() && argmax_out.get_device() == dev_idx &&
          argmax_out.scalar_type() == at::kInt && argmax_out.dim() == 1 &&
          argmax_out.size(0) == M,
      "argmax_out must be contiguous CUDA int32 [M]");

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_idx).stream();
  const VocabTopkScratch& sc = get_vocab_scratch(dev_idx, stream);
  C10_CUDA_CHECK(vocab_topk::launch_logit_softcap_topk64(
      reinterpret_cast<const bf16_t*>(logits_c.data_ptr()),
      static_cast<uint32_t>(M),
      static_cast<uint32_t>(V),
      static_cast<float>(logit_scale),
      static_cast<float>(softcap),
      sc.ptr,
      sc.capacity,
      top64_vals.data_ptr<float>(),
      top64_ids.data_ptr<int32_t>(),
      argmax_out.data_ptr<int32_t>(),
      dev_idx,
      stream));
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> logit_softcap_topk64_cuda(
    const at::Tensor& logits,
    double softcap,
    double logit_scale) {
  TORCH_CHECK(logits.dim() == 2 && logits.is_cuda(), "logits must be a 2D CUDA tensor");
  const int64_t M = logits.size(0);
  const auto dev = logits.device();
  at::Tensor top64_vals = at::empty({M, 64}, at::TensorOptions().dtype(at::kFloat).device(dev));
  at::Tensor top64_ids = at::empty({M, 64}, at::TensorOptions().dtype(at::kInt).device(dev));
  at::Tensor argmax_out = at::empty({M}, at::TensorOptions().dtype(at::kInt).device(dev));
  logit_softcap_topk64_out_cuda(logits, softcap, logit_scale, top64_vals, top64_ids, argmax_out);
  return std::make_tuple(top64_vals, top64_ids, argmax_out);
}

}  // namespace
}  // namespace blackwell_turbo

TORCH_LIBRARY_FRAGMENT(blackwell_turbo, m) {
  m.def("vocab_topk_warmup(int device_index=-1) -> ()");
  m.def(
      "logit_softcap_topk64_out("
      "Tensor logits, float softcap, float logit_scale, "
      "Tensor(a!) top64_vals, Tensor(b!) top64_ids, Tensor(c!) argmax_out) -> ()");
  m.def(
      "logit_softcap_topk64("
      "Tensor logits, float softcap=0.0, float logit_scale=1.0) -> (Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(blackwell_turbo, CompositeImplicitAutograd, m) {
  m.impl("vocab_topk_warmup", &blackwell_turbo::vocab_topk_warmup_impl);
}

TORCH_LIBRARY_IMPL(blackwell_turbo, CUDA, m) {
  m.impl("logit_softcap_topk64_out", &blackwell_turbo::logit_softcap_topk64_out_cuda);
  m.impl("logit_softcap_topk64", &blackwell_turbo::logit_softcap_topk64_cuda);
}
