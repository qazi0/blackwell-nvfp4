// CUDA 13.4+ (and 12.4+/12.8+) Conditional Graph (`While` + `Switch`) Multi-Round
// Speculative Decode Executor with Zero-Copy Pinned Token Streaming Ring Buffer.
//
// Features:
//   1. `cudaGraphCondTypeWhile` multi-round loop (N=4..8 rounds per single host
//      graph launch, zero Python/CPU round-trips between speculative rounds).
//   2. Nested `cudaGraphCondTypeSwitch` adaptive width branching (`0=K16, 1=V32,
//      2=V64, 3=Suffix`) driven on-device by BASTION spine confidence + seq_len
//      roofline with zero host synchronizations.
//   3. Zero-copy `cudaHostAllocMapped` ring buffer with `__threadfence_system()`
//      so host SSE streaming reads accepted tokens as each round commits while
//      subsequent rounds continue executing on GPU.
//   4. Instant device-side early exit via `cudaGraphSetConditional(while_handle, 0)`
//      on EOS token, max_new_tokens / max_total_tokens, KV page-table boundary,
//      or rounds_remaining == 0.
//   5. Clean compile and runtime capability guards (`CUDART_VERSION >= 12040` for
//      While, `>= 12080` for Switch, CUDA 13.0+ 6-arg `cudaGraphAddNode`).
//   6. Registers all ops via `TORCH_LIBRARY_FRAGMENT(blackwell_turbo, m)`.

#include "../common/sm120_common.cuh"

#include <ATen/ATen.h>
#include <atomic>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>
#include <memory>
#include <mutex>
#include <torch/library.h>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace blackwell_turbo {
namespace cond_graph {

inline constexpr int32_t kMaxCondBatch = 16;
inline constexpr int32_t kMaxCondAcceptK = 32;
inline constexpr int32_t kMaxSwitchBranches = 4;

inline constexpr uint32_t kStopNone = 0u;
inline constexpr uint32_t kStopEos = 1u << 0;
inline constexpr uint32_t kStopMaxTokens = 1u << 1;
inline constexpr uint32_t kStopPageBoundary = 1u << 2;
inline constexpr uint32_t kStopMaxRounds = 1u << 3;

inline constexpr int32_t kBucketK16 = 0;
inline constexpr int32_t kBucketV32 = 1;
inline constexpr int32_t kBucketV64 = 2;
inline constexpr int32_t kBucketSuffix = 3;

// Device + Host BASTION adaptive speculative width selector.
// Maps (spine_conf, max_seq_len, suffix_match_len, bs) -> {0=K16, 1=V32, 2=V64, 3=Suffix}.
__host__ __device__ __forceinline__ uint32_t select_bastion_switch_bucket(
    float spine_conf,
    int32_t max_seq_len,
    int32_t suffix_match_len,
    int32_t bs,
    int32_t num_branches,
    int32_t suffix_min_match,
    int32_t long_ctx_threshold,
    float high_conf_thresh,
    float med_conf_thresh) {
  if (num_branches <= 1) {
    return 0u;
  }
  if (num_branches >= 4 && suffix_match_len >= suffix_min_match) {
    return static_cast<uint32_t>(kBucketSuffix);
  }
  if (bs > 4) {
    return static_cast<uint32_t>(kBucketK16);
  }
  if (num_branches >= 3 && max_seq_len >= long_ctx_threshold && spine_conf >= high_conf_thresh) {
    return static_cast<uint32_t>(kBucketV64);
  }
  if (num_branches >= 2 && (spine_conf >= med_conf_thresh || max_seq_len >= (long_ctx_threshold >> 1))) {
    return static_cast<uint32_t>(kBucketV32);
  }
  return static_cast<uint32_t>(kBucketK16);
}

// Cache-line aligned zero-copy pinned ring buffer slot written by GPU after
// each speculative verify round and polled by host SSE streaming threads.
struct alignas(64) PinnedTokenRingSlot {
  volatile uint32_t seq_num;
  volatile uint32_t slot_gen;
  int32_t round_idx;
  int32_t bs;
  uint32_t stop_mask;
  int32_t bucket_chosen;
  int32_t reserved[2];
  int32_t accept_lens[kMaxCondBatch];
  int32_t accepted_tokens[kMaxCondBatch * kMaxCondAcceptK];
};

struct alignas(64) PinnedTokenRingHeader {
  volatile uint32_t launch_gen;
  volatile uint32_t write_seq;
  volatile uint32_t stop_reason;
  volatile uint32_t rounds_executed;
  volatile uint32_t active_bucket;
  uint32_t capacity;
  uint32_t max_k;
  uint32_t max_bs;
};

struct CondLoopConfig {
  const int32_t* seq_lens;
  const int32_t* kv_write_ptr;
  const int32_t* kv_page_capacity;
  const int32_t* generated_counts;
  const int32_t* max_new_tokens;
  const float* spine_conf;
  const int32_t* suffix_match_len;
  uint32_t launch_gen;
  int32_t max_rounds;
  int32_t bs;
  int32_t max_total_tokens;
  int32_t max_draft_len;
  int32_t num_branches;
  int32_t suffix_min_match;
  int32_t long_ctx_threshold;
  float high_conf_thresh;
  float med_conf_thresh;
};

struct CondLoopState {
  int32_t rounds_remaining;
  int32_t round_idx;
  uint32_t write_seq;
  uint32_t active_bucket;
};

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)

inline cudaError_t bw_graph_add_node(
    cudaGraphNode_t* pGraphNode,
    cudaGraph_t graph,
    const cudaGraphNode_t* pDependencies,
    size_t numDependencies,
    cudaGraphNodeParams* nodeParams) {
#if CUDART_VERSION >= 13000
  return cudaGraphAddNode(pGraphNode, graph, pDependencies, nullptr, numDependencies, nodeParams);
#else
  return cudaGraphAddNode(pGraphNode, graph, pDependencies, numDependencies, nodeParams);
#endif
}

__global__ void cond_while_init_kernel(
    const CondLoopConfig* __restrict__ cfg,
    CondLoopState* __restrict__ state,
    PinnedTokenRingHeader* __restrict__ ring_hdr,
    cudaGraphConditionalHandle while_handle,
    cudaGraphConditionalHandle switch_handle,
    int32_t has_switch) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;

  const int32_t max_rounds = cfg->max_rounds;
  const int32_t bs = (cfg->bs > kMaxCondBatch) ? kMaxCondBatch : cfg->bs;
  state->rounds_remaining = max_rounds;
  state->round_idx = 0;
  state->write_seq = 0u;

  uint32_t pre_stop = (max_rounds <= 0) ? kStopMaxRounds : kStopNone;
  int32_t max_seq = 0;
  if (bs > 0) {
    for (int32_t b = 0; b < bs; ++b) {
      if (cfg->seq_lens != nullptr) {
        const int32_t s = cfg->seq_lens[b];
        if (s > max_seq) max_seq = s;
        if (cfg->max_total_tokens > 0 && s >= cfg->max_total_tokens) {
          pre_stop |= kStopMaxTokens;
        }
      }
      if (cfg->generated_counts != nullptr && cfg->max_new_tokens != nullptr &&
          cfg->max_new_tokens[b] > 0 && cfg->generated_counts[b] >= cfg->max_new_tokens[b]) {
        pre_stop |= kStopMaxTokens;
      }
      if (cfg->kv_write_ptr != nullptr && cfg->kv_page_capacity != nullptr &&
          cfg->kv_page_capacity[b] > 0 &&
          (cfg->kv_write_ptr[b] + cfg->max_draft_len) > cfg->kv_page_capacity[b]) {
        pre_stop |= kStopPageBoundary;
      }
    }
  }
  const float conf = (cfg->spine_conf != nullptr) ? cfg->spine_conf[0] : 0.0f;
  const int32_t smatch = (cfg->suffix_match_len != nullptr) ? cfg->suffix_match_len[0] : 0;
  const uint32_t bucket = select_bastion_switch_bucket(
      conf,
      max_seq,
      smatch,
      bs,
      cfg->num_branches,
      cfg->suffix_min_match,
      cfg->long_ctx_threshold,
      cfg->high_conf_thresh,
      cfg->med_conf_thresh);

  state->active_bucket = bucket;
  ring_hdr->write_seq = 0u;
  ring_hdr->stop_reason = pre_stop;
  ring_hdr->rounds_executed = 0u;
  ring_hdr->active_bucket = bucket;
  __threadfence_system();
  // Publish launch_gen LAST so host pollers never observe stale slots from launch_gen - 1.
  ring_hdr->launch_gen = cfg->launch_gen;
  __threadfence_system();

  cudaGraphSetConditional(while_handle, (pre_stop == kStopNone) ? 1u : 0u);
  if (has_switch != 0) {
    cudaGraphSetConditional(switch_handle, bucket);
  }
}

// Note on `positions` contract: `positions[b]` stores the per-request scalar anchor
// position (`[bs]`) matching the start position of the next speculative draft round.
__global__ void cond_step_control_kernel(
    const CondLoopConfig* __restrict__ cfg,
    CondLoopState* __restrict__ state,
    PinnedTokenRingHeader* __restrict__ ring_hdr,
    PinnedTokenRingSlot* __restrict__ ring_slots,
    cudaGraphConditionalHandle while_handle,
    cudaGraphConditionalHandle switch_handle,
    int32_t has_switch,
    const int32_t* __restrict__ accepted_tokens,
    int32_t token_stride,
    const int32_t* __restrict__ accept_lens,
    int32_t* __restrict__ seq_lens,
    int32_t* __restrict__ positions,
    int32_t* __restrict__ kv_write_ptr,
    int32_t* __restrict__ anchor_tokens,
    int32_t* __restrict__ generated_counts,
    const int32_t* __restrict__ max_new_tokens,
    const int32_t* __restrict__ kv_page_capacity,
    const float* __restrict__ spine_conf,
    const int32_t* __restrict__ suffix_match_len,
    int32_t captured_bs,
    int32_t eos_token_id,
    int32_t max_total_tokens,
    int32_t max_draft_len,
    int32_t num_branches,
    int32_t suffix_min_match,
    int32_t long_ctx_threshold,
    float high_conf_thresh,
    float med_conf_thresh) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;

  int32_t dyn_bs = (cfg != nullptr && cfg->bs > 0) ? cfg->bs : captured_bs;
  if (dyn_bs > captured_bs) dyn_bs = captured_bs;
  if (dyn_bs > kMaxCondBatch) dyn_bs = kMaxCondBatch;
  if (dyn_bs < 1) dyn_bs = 1;
  const int32_t eff_bs = dyn_bs;
  const uint32_t cap = ring_hdr->capacity;
  const uint32_t slot_idx = state->write_seq & (cap - 1u);
  PinnedTokenRingSlot* slot = &ring_slots[slot_idx];

  const int32_t cur_round = state->round_idx;
  uint32_t stop_mask = kStopNone;
  int32_t max_seq = 0;

  slot->round_idx = cur_round;
  slot->bs = eff_bs;

  for (int32_t b = 0; b < eff_bs; ++b) {
    int32_t alen = accept_lens[b];
    if (alen < 0) alen = 0;
    if (alen > kMaxCondAcceptK) alen = kMaxCondAcceptK;
    if (alen > token_stride) alen = token_stride;
    slot->accept_lens[b] = alen;

    const int32_t* src_row = accepted_tokens + static_cast<size_t>(b) * token_stride;
    int32_t* dst_row = slot->accepted_tokens + b * kMaxCondAcceptK;
    int32_t last_tok = anchor_tokens[b];

    for (int32_t k = 0; k < alen; ++k) {
      const int32_t tok = src_row[k];
      dst_row[k] = tok;
      last_tok = tok;
      if (eos_token_id >= 0 && tok == eos_token_id) {
        stop_mask |= kStopEos;
      }
    }

    const int32_t new_seq = seq_lens[b] + alen;
    const int32_t new_kv = kv_write_ptr[b] + alen;
    const int32_t new_gen = generated_counts[b] + alen;

    seq_lens[b] = new_seq;
    positions[b] = new_seq;
    kv_write_ptr[b] = new_kv;
    anchor_tokens[b] = last_tok;
    generated_counts[b] = new_gen;

    if (new_seq > max_seq) max_seq = new_seq;
    if (max_new_tokens != nullptr && max_new_tokens[b] > 0 && new_gen >= max_new_tokens[b]) {
      stop_mask |= kStopMaxTokens;
    }
    if (max_total_tokens > 0 && new_seq >= max_total_tokens) {
      stop_mask |= kStopMaxTokens;
    }
    if (kv_page_capacity != nullptr && kv_page_capacity[b] > 0 &&
        (new_kv + max_draft_len) > kv_page_capacity[b]) {
      stop_mask |= kStopPageBoundary;
    }
  }

  const int32_t rem = state->rounds_remaining - 1;
  state->rounds_remaining = rem;
  state->round_idx = cur_round + 1;
  if (rem <= 0) {
    stop_mask |= kStopMaxRounds;
  }

  const float conf = (spine_conf != nullptr) ? spine_conf[0] : 0.0f;
  const int32_t smatch = (suffix_match_len != nullptr) ? suffix_match_len[0] : 0;
  const uint32_t next_bucket = select_bastion_switch_bucket(
      conf,
      max_seq,
      smatch,
      eff_bs,
      num_branches,
      suffix_min_match,
      long_ctx_threshold,
      high_conf_thresh,
      med_conf_thresh);

  const uint32_t next_seq = state->write_seq + 1u;
  state->write_seq = next_seq;
  state->active_bucket = next_bucket;

  slot->slot_gen = cfg->launch_gen;
  slot->stop_mask = stop_mask;
  slot->bucket_chosen = static_cast<int32_t>(next_bucket);
  ring_hdr->rounds_executed = next_seq;
  ring_hdr->active_bucket = next_bucket;

  // Release fence 1: all token payloads, slot_gen, and metadata are host-visible
  // BEFORE publishing slot->seq_num.
  __threadfence_system();
  slot->seq_num = next_seq;

  // Release fence 2: slot->seq_num and slot->slot_gen are host-visible BEFORE
  // advancing ring_hdr->write_seq.
  __threadfence_system();
  ring_hdr->write_seq = next_seq;

  // Release fence 3: ring_hdr->write_seq is host-visible BEFORE publishing
  // ring_hdr->stop_reason so a host poller that reads stop_reason -> acquire ->
  // write_seq can never exit early before draining the final round's tokens.
  __threadfence_system();
  ring_hdr->stop_reason = stop_mask;
  __threadfence_system();

  const uint32_t keep_going = (stop_mask == kStopNone) ? 1u : 0u;
  cudaGraphSetConditional(while_handle, keep_going);
  if (has_switch != 0) {
    cudaGraphSetConditional(switch_handle, next_bucket);
  }
}

struct CondWhileGraphExecutor {
  static constexpr uint32_t kConfigRingSlots = 8u;

  int dev_idx = 0;
  int32_t max_rounds = 4;
  int32_t max_bs = 1;
  int32_t captured_bs = 0;
  int32_t max_k = 16;
  int32_t num_switch_branches = 0;
  uint32_t ring_capacity = 64u;

  cudaGraph_t root_graph = nullptr;
  cudaGraph_t while_body_graph = nullptr;
  cudaGraphNode_t init_node = nullptr;
  cudaGraphNode_t while_node = nullptr;
  cudaGraphNode_t switch_node = nullptr;
  cudaGraph_t switch_graphs[kMaxSwitchBranches] = {};
  cudaGraphExec_t graph_exec = nullptr;

  cudaGraphConditionalHandle while_handle{};
  cudaGraphConditionalHandle switch_handle{};
  bool has_switch = false;
  bool instantiated = false;
  bool has_launched = false;
  uint32_t launch_gen = 0u;
  cudaEvent_t last_launch_event = nullptr;
  std::mutex launch_mtx;

  // Device state + pinned host ring for truly async non-blocking config H2D copies.
  CondLoopConfig* d_config = nullptr;
  CondLoopState* d_state = nullptr;
  CondLoopConfig* h_config_ring = nullptr;
  CondLoopConfig h_config_template{};

  // Zero-copy host-mapped pinned ring buffer.
  void* ring_host_raw = nullptr;
  void* ring_dev_raw = nullptr;
  PinnedTokenRingHeader* ring_hdr_host = nullptr;
  PinnedTokenRingSlot* ring_slots_host = nullptr;
  PinnedTokenRingHeader* ring_hdr_dev = nullptr;
  PinnedTokenRingSlot* ring_slots_dev = nullptr;

  ~CondWhileGraphExecutor() {
    const c10::cuda::CUDAGuard device_guard(dev_idx);
    if (has_launched && last_launch_event != nullptr) {
      (void)cudaEventSynchronize(last_launch_event);
    }
    if (last_launch_event != nullptr) {
      (void)cudaEventDestroy(last_launch_event);
    }
    if (graph_exec != nullptr) {
      (void)cudaGraphExecDestroy(graph_exec);
    }
    if (root_graph != nullptr) {
      (void)cudaGraphDestroy(root_graph);
    }
    if (d_config != nullptr) {
      (void)cudaFree(d_config);
    }
    if (d_state != nullptr) {
      (void)cudaFree(d_state);
    }
    if (h_config_ring != nullptr) {
      (void)cudaFreeHost(h_config_ring);
    }
    if (ring_host_raw != nullptr) {
      (void)cudaFreeHost(ring_host_raw);
    }
  }
};

std::mutex& exec_registry_mutex() {
  static std::mutex mtx;
  return mtx;
}

std::unordered_map<int64_t, std::shared_ptr<CondWhileGraphExecutor>>& exec_registry() {
  static std::unordered_map<int64_t, std::shared_ptr<CondWhileGraphExecutor>> reg;
  return reg;
}

std::shared_ptr<CondWhileGraphExecutor> lookup_executor(int64_t exec_id) {
  std::lock_guard<std::mutex> lock(exec_registry_mutex());
  auto& reg = exec_registry();
  auto it = reg.find(exec_id);
  TORCH_CHECK(it != reg.end(), "Unknown CondWhileGraphExecutor id=", exec_id);
  return it->second;
}

#endif  // CUDART_VERSION >= 12040

std::tuple<bool, bool, int64_t> cond_graph_capabilities_impl() {
  int drv_ver = 0;
  int rt_ver = 0;
  (void)cudaDriverGetVersion(&drv_ver);
  (void)cudaRuntimeGetVersion(&rt_ver);
  const int eff_ver = (drv_ver > 0 && rt_ver > 0) ? ((drv_ver < rt_ver) ? drv_ver : rt_ver) : 0;
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
  const bool has_while = (eff_ver >= 12040);
  const bool has_switch = (eff_ver >= 12080);
#elif defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
  const bool has_while = (eff_ver >= 12040);
  const bool has_switch = false;
#else
  const bool has_while = false;
  const bool has_switch = false;
#endif
  return std::make_tuple(has_while, has_switch, static_cast<int64_t>(eff_ver));
}

int64_t cond_while_create_impl(
    int64_t device_index,
    int64_t max_rounds,
    int64_t max_bs,
    int64_t max_k,
    int64_t num_switch_branches,
    int64_t ring_capacity) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
  auto caps = cond_graph_capabilities_impl();
  TORCH_CHECK(std::get<0>(caps), "CUDA driver/runtime >= 12.4 required for cudaGraphCondTypeWhile");
  if (num_switch_branches > 0) {
    TORCH_CHECK(
        std::get<1>(caps),
        "CUDA driver/runtime >= 12.8 required for cudaGraphCondTypeSwitch");
    TORCH_CHECK(
        num_switch_branches >= 2 && num_switch_branches <= kMaxSwitchBranches,
        "num_switch_branches must be 0 or in [2, 4], got ",
        num_switch_branches);
  }
  TORCH_CHECK(max_rounds >= 1 && max_rounds <= 64, "max_rounds must be in [1, 64]");
  TORCH_CHECK(max_bs >= 1 && max_bs <= kMaxCondBatch, "max_bs must be in [1, 16]");
  TORCH_CHECK(max_k >= 1 && max_k <= kMaxCondAcceptK, "max_k must be in [1, 32]");

  const uint32_t req_cap = (ring_capacity > max_rounds)
                               ? static_cast<uint32_t>(ring_capacity)
                               : static_cast<uint32_t>(max_rounds);
  uint32_t cap = 16u;
  while (cap < req_cap && cap < 1024u) {
    cap <<= 1;
  }

  const int dev_idx =
      (device_index >= 0) ? static_cast<int>(device_index) : static_cast<int>(c10::cuda::current_device());
  const c10::cuda::CUDAGuard device_guard(dev_idx);

  auto ex = std::make_shared<CondWhileGraphExecutor>();
  ex->dev_idx = dev_idx;
  ex->max_rounds = static_cast<int32_t>(max_rounds);
  ex->max_bs = static_cast<int32_t>(max_bs);
  ex->max_k = static_cast<int32_t>(max_k);
  ex->num_switch_branches = static_cast<int32_t>(num_switch_branches);
  ex->ring_capacity = cap;
  ex->has_switch = (num_switch_branches > 0);

  // Allocate zero-copy pinned ring buffer (header + power-of-2 slots).
  const size_t hdr_bytes = sizeof(PinnedTokenRingHeader);
  const size_t slots_bytes = static_cast<size_t>(cap) * sizeof(PinnedTokenRingSlot);
  const size_t total_bytes = hdr_bytes + slots_bytes;
  C10_CUDA_CHECK(cudaHostAlloc(&ex->ring_host_raw, total_bytes, cudaHostAllocMapped));
  std::memset(ex->ring_host_raw, 0, total_bytes);
  C10_CUDA_CHECK(cudaHostGetDevicePointer(&ex->ring_dev_raw, ex->ring_host_raw, 0));

  // Allocate pinned config staging ring so cudaMemcpyAsync never forces pageable host staging.
  const size_t cfg_ring_bytes =
      static_cast<size_t>(CondWhileGraphExecutor::kConfigRingSlots) * sizeof(CondLoopConfig);
  C10_CUDA_CHECK(cudaHostAlloc(
      reinterpret_cast<void**>(&ex->h_config_ring), cfg_ring_bytes, cudaHostAllocDefault));
  std::memset(ex->h_config_ring, 0, cfg_ring_bytes);
  C10_CUDA_CHECK(cudaEventCreateWithFlags(&ex->last_launch_event, cudaEventDisableTiming));

  ex->ring_hdr_host = reinterpret_cast<PinnedTokenRingHeader*>(ex->ring_host_raw);
  ex->ring_slots_host = reinterpret_cast<PinnedTokenRingSlot*>(
      static_cast<uint8_t*>(ex->ring_host_raw) + hdr_bytes);
  ex->ring_hdr_dev = reinterpret_cast<PinnedTokenRingHeader*>(ex->ring_dev_raw);
  ex->ring_slots_dev = reinterpret_cast<PinnedTokenRingSlot*>(
      static_cast<uint8_t*>(ex->ring_dev_raw) + hdr_bytes);

  ex->ring_hdr_host->capacity = cap;
  ex->ring_hdr_host->max_k = static_cast<uint32_t>(max_k);
  ex->ring_hdr_host->max_bs = static_cast<uint32_t>(max_bs);

  C10_CUDA_CHECK(cudaMalloc(&ex->d_config, sizeof(CondLoopConfig)));
  C10_CUDA_CHECK(cudaMemset(ex->d_config, 0, sizeof(CondLoopConfig)));
  C10_CUDA_CHECK(cudaMalloc(&ex->d_state, sizeof(CondLoopState)));
  C10_CUDA_CHECK(cudaMemset(ex->d_state, 0, sizeof(CondLoopState)));

  C10_CUDA_CHECK(cudaGraphCreate(&ex->root_graph, 0));
  C10_CUDA_CHECK(cudaGraphConditionalHandleCreate(
      &ex->while_handle, ex->root_graph, 1u, cudaGraphCondAssignDefault));

#if CUDART_VERSION >= 12080
  if (ex->has_switch) {
    C10_CUDA_CHECK(cudaGraphConditionalHandleCreate(
        &ex->switch_handle, ex->root_graph, 0u, cudaGraphCondAssignDefault));
  }
#endif

  // 1. Add upstream init kernel node on root_graph.
  int32_t has_switch_i32 = ex->has_switch ? 1 : 0;
  void* init_args[] = {
      &ex->d_config,
      &ex->d_state,
      &ex->ring_hdr_dev,
      &ex->while_handle,
      &ex->switch_handle,
      &has_switch_i32,
  };
  cudaKernelNodeParams kparams{};
  kparams.func = reinterpret_cast<void*>(cond_while_init_kernel);
  kparams.gridDim = dim3(1, 1, 1);
  kparams.blockDim = dim3(32, 1, 1);
  kparams.sharedMemBytes = 0;
  kparams.kernelParams = init_args;
  kparams.extra = nullptr;
  C10_CUDA_CHECK(cudaGraphAddKernelNode(&ex->init_node, ex->root_graph, nullptr, 0, &kparams));

  // 2. Add conditional WHILE node depending on init_node.
  cudaGraphNodeParams while_params{};
  while_params.type = cudaGraphNodeTypeConditional;
  while_params.conditional.handle = ex->while_handle;
  while_params.conditional.type = cudaGraphCondTypeWhile;
  while_params.conditional.size = 1u;
  C10_CUDA_CHECK(bw_graph_add_node(
      &ex->while_node, ex->root_graph, &ex->init_node, 1u, &while_params));
  ex->while_body_graph = while_params.conditional.phGraph_out[0];

#if CUDART_VERSION >= 12080
  // 3. Optionally add nested SWITCH node inside while_body_graph for adaptive width.
  if (ex->has_switch) {
    cudaGraphNodeParams sw_params{};
    sw_params.type = cudaGraphNodeTypeConditional;
    sw_params.conditional.handle = ex->switch_handle;
    sw_params.conditional.type = cudaGraphCondTypeSwitch;
    sw_params.conditional.size = static_cast<unsigned int>(ex->num_switch_branches);
    C10_CUDA_CHECK(bw_graph_add_node(
        &ex->switch_node, ex->while_body_graph, nullptr, 0u, &sw_params));
    for (int32_t b = 0; b < ex->num_switch_branches; ++b) {
      ex->switch_graphs[b] = sw_params.conditional.phGraph_out[b];
    }
  }
#endif

  static std::atomic<int64_t> next_id{1};
  const int64_t id = next_id.fetch_add(1, std::memory_order_relaxed);
  {
    std::lock_guard<std::mutex> lock(exec_registry_mutex());
    exec_registry().emplace(id, std::move(ex));
  }
  return id;
#else
  TORCH_CHECK(false, "blackwell_turbo was built with CUDA < 12.4; cudaGraphCondTypeWhile unavailable.");
#endif
}

void cond_while_destroy_impl(int64_t exec_id) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
  std::lock_guard<std::mutex> lock(exec_registry_mutex());
  exec_registry().erase(exec_id);
#else
  (void)exec_id;
#endif
}

void cond_while_begin_body_capture_impl(int64_t exec_id) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
  auto ex = lookup_executor(exec_id);
  TORCH_CHECK(!ex->has_switch, "Use begin_branch_capture / begin_post_switch_capture when switch is enabled");
  const c10::cuda::CUDAGuard device_guard(ex->dev_idx);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(ex->dev_idx).stream();
  C10_CUDA_CHECK(cudaStreamBeginCaptureToGraph(
      stream, ex->while_body_graph, nullptr, nullptr, 0u, cudaStreamCaptureModeThreadLocal));
#else
  (void)exec_id;
  TORCH_CHECK(false, "cudaGraphCondTypeWhile requires CUDA >= 12.4");
#endif
}

void cond_while_end_body_capture_impl(int64_t exec_id) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
  auto ex = lookup_executor(exec_id);
  const c10::cuda::CUDAGuard device_guard(ex->dev_idx);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(ex->dev_idx).stream();
  cudaGraph_t out_graph = nullptr;
  C10_CUDA_CHECK(cudaStreamEndCapture(stream, &out_graph));
#else
  (void)exec_id;
  TORCH_CHECK(false, "cudaGraphCondTypeWhile requires CUDA >= 12.4");
#endif
}

void cond_while_begin_branch_capture_impl(int64_t exec_id, int64_t branch_idx) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
  auto ex = lookup_executor(exec_id);
  TORCH_CHECK(ex->has_switch, "Switch node not configured on executor ", exec_id);
  TORCH_CHECK(branch_idx >= 0 && branch_idx < ex->num_switch_branches, "branch_idx out of range");
  const c10::cuda::CUDAGuard device_guard(ex->dev_idx);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(ex->dev_idx).stream();
  C10_CUDA_CHECK(cudaStreamBeginCaptureToGraph(
      stream, ex->switch_graphs[branch_idx], nullptr, nullptr, 0u, cudaStreamCaptureModeThreadLocal));
#else
  (void)exec_id;
  (void)branch_idx;
  TORCH_CHECK(false, "cudaGraphCondTypeSwitch requires CUDA >= 12.8");
#endif
}

void cond_while_end_branch_capture_impl(int64_t exec_id, int64_t branch_idx) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
  auto ex = lookup_executor(exec_id);
  TORCH_CHECK(ex->has_switch && branch_idx >= 0 && branch_idx < ex->num_switch_branches,
              "Invalid switch branch_idx");
  const c10::cuda::CUDAGuard device_guard(ex->dev_idx);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(ex->dev_idx).stream();
  cudaGraph_t out_graph = nullptr;
  C10_CUDA_CHECK(cudaStreamEndCapture(stream, &out_graph));
#else
  (void)exec_id;
  (void)branch_idx;
  TORCH_CHECK(false, "cudaGraphCondTypeSwitch requires CUDA >= 12.8");
#endif
}

void cond_while_begin_post_switch_capture_impl(int64_t exec_id) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
  auto ex = lookup_executor(exec_id);
  TORCH_CHECK(ex->has_switch, "Switch node not configured on executor ", exec_id);
  const c10::cuda::CUDAGuard device_guard(ex->dev_idx);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(ex->dev_idx).stream();
  C10_CUDA_CHECK(cudaStreamBeginCaptureToGraph(
      stream, ex->while_body_graph, &ex->switch_node, nullptr, 1u, cudaStreamCaptureModeThreadLocal));
#else
  (void)exec_id;
  TORCH_CHECK(false, "cudaGraphCondTypeSwitch requires CUDA >= 12.8");
#endif
}

void cond_while_end_post_switch_capture_impl(int64_t exec_id) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
  auto ex = lookup_executor(exec_id);
  const c10::cuda::CUDAGuard device_guard(ex->dev_idx);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(ex->dev_idx).stream();
  cudaGraph_t out_graph = nullptr;
  C10_CUDA_CHECK(cudaStreamEndCapture(stream, &out_graph));
#else
  (void)exec_id;
  TORCH_CHECK(false, "cudaGraphCondTypeSwitch requires CUDA >= 12.8");
#endif
}

void cond_while_record_step_control_cuda(
    int64_t exec_id,
    const at::Tensor& accepted_tokens,
    const at::Tensor& accept_lens,
    at::Tensor& seq_lens,
    at::Tensor& positions,
    at::Tensor& kv_write_ptr,
    at::Tensor& anchor_tokens,
    at::Tensor& generated_counts,
    const at::Tensor& max_new_tokens,
    const at::Tensor& kv_page_capacity,
    const at::Tensor& spine_conf,
    const at::Tensor& suffix_match_len,
    int64_t eos_token_id,
    int64_t max_total_tokens,
    int64_t max_draft_len,
    int64_t suffix_min_match,
    int64_t long_ctx_threshold,
    double high_conf_thresh,
    double med_conf_thresh) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
  auto ex = lookup_executor(exec_id);
  const c10::cuda::CUDAGuard device_guard(ex->dev_idx);
  auto check_i32 = [&](const at::Tensor& t, const char* name) {
    TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.get_device() == ex->dev_idx &&
                    t.scalar_type() == at::kInt,
                name, " must be contiguous CUDA int32 on device ", ex->dev_idx);
  };
  check_i32(accepted_tokens, "accepted_tokens");
  check_i32(accept_lens, "accept_lens");
  check_i32(seq_lens, "seq_lens");
  check_i32(positions, "positions");
  check_i32(kv_write_ptr, "kv_write_ptr");
  check_i32(anchor_tokens, "anchor_tokens");
  check_i32(generated_counts, "generated_counts");
  check_i32(max_new_tokens, "max_new_tokens");
  check_i32(kv_page_capacity, "kv_page_capacity");
  check_i32(suffix_match_len, "suffix_match_len");
  TORCH_CHECK(spine_conf.is_cuda() && spine_conf.is_contiguous() &&
                  spine_conf.get_device() == ex->dev_idx && spine_conf.scalar_type() == at::kFloat,
              "spine_conf must be contiguous CUDA float32");
  TORCH_CHECK(accepted_tokens.dim() == 2, "accepted_tokens must be 2D [bs, max_k]");

  const int32_t bs = static_cast<int32_t>(accepted_tokens.size(0));
  const int32_t token_stride = static_cast<int32_t>(accepted_tokens.size(1));
  TORCH_CHECK(bs >= 1 && bs <= ex->max_bs, "bs out of configured max_bs range");
  TORCH_CHECK(token_stride >= 1, "accepted_tokens.size(1) (token_stride) must be >= 1");
  auto check_min_numel = [](const at::Tensor& t, int64_t min_len, const char* name) {
    TORCH_CHECK(
        t.numel() >= min_len,
        name, " must have at least ", min_len, " elements, got ", t.numel());
  };
  check_min_numel(accept_lens, bs, "accept_lens");
  check_min_numel(seq_lens, bs, "seq_lens");
  check_min_numel(positions, bs, "positions");
  check_min_numel(kv_write_ptr, bs, "kv_write_ptr");
  check_min_numel(anchor_tokens, bs, "anchor_tokens");
  check_min_numel(generated_counts, bs, "generated_counts");
  check_min_numel(max_new_tokens, bs, "max_new_tokens");
  check_min_numel(kv_page_capacity, bs, "kv_page_capacity");
  check_min_numel(spine_conf, 1, "spine_conf");
  check_min_numel(suffix_match_len, 1, "suffix_match_len");
  ex->captured_bs = bs;

  // Persist pre-round capacity check pointers so cond_while_init_kernel enforces
  // KV page boundary and token limits before round 0 executes.
  ex->h_config_template.kv_write_ptr = kv_write_ptr.data_ptr<int32_t>();
  ex->h_config_template.kv_page_capacity = kv_page_capacity.data_ptr<int32_t>();
  ex->h_config_template.generated_counts = generated_counts.data_ptr<int32_t>();
  ex->h_config_template.max_new_tokens = max_new_tokens.data_ptr<int32_t>();
  ex->h_config_template.max_total_tokens = static_cast<int32_t>(max_total_tokens);
  ex->h_config_template.max_draft_len = static_cast<int32_t>(max_draft_len);

  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(ex->dev_idx).stream();
  cond_step_control_kernel<<<1, 32, 0, stream>>>(
      ex->d_config,
      ex->d_state,
      ex->ring_hdr_dev,
      ex->ring_slots_dev,
      ex->while_handle,
      ex->switch_handle,
      ex->has_switch ? 1 : 0,
      accepted_tokens.data_ptr<int32_t>(),
      token_stride,
      accept_lens.data_ptr<int32_t>(),
      seq_lens.data_ptr<int32_t>(),
      positions.data_ptr<int32_t>(),
      kv_write_ptr.data_ptr<int32_t>(),
      anchor_tokens.data_ptr<int32_t>(),
      generated_counts.data_ptr<int32_t>(),
      max_new_tokens.data_ptr<int32_t>(),
      kv_page_capacity.data_ptr<int32_t>(),
      spine_conf.data_ptr<float>(),
      suffix_match_len.data_ptr<int32_t>(),
      bs,
      static_cast<int32_t>(eos_token_id),
      static_cast<int32_t>(max_total_tokens),
      static_cast<int32_t>(max_draft_len),
      ex->num_switch_branches,
      static_cast<int32_t>(suffix_min_match),
      static_cast<int32_t>(long_ctx_threshold),
      static_cast<float>(high_conf_thresh),
      static_cast<float>(med_conf_thresh));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
#else
  TORCH_CHECK(false, "cudaGraphCondTypeWhile requires CUDA >= 12.4");
#endif
}

void cond_while_instantiate_cuda(
    int64_t exec_id,
    const at::Tensor& seq_lens,
    const at::Tensor& spine_conf,
    const at::Tensor& suffix_match_len,
    int64_t max_rounds,
    int64_t bs,
    int64_t suffix_min_match,
    int64_t long_ctx_threshold,
    double high_conf_thresh,
    double med_conf_thresh) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
  auto ex = lookup_executor(exec_id);
  const c10::cuda::CUDAGuard device_guard(ex->dev_idx);
  const int32_t max_allowed_bs = (ex->captured_bs > 0) ? ex->captured_bs : ex->max_bs;
  TORCH_CHECK(
      seq_lens.is_cuda() && seq_lens.is_contiguous() && seq_lens.get_device() == ex->dev_idx &&
          seq_lens.scalar_type() == at::kInt && seq_lens.numel() >= max_allowed_bs,
      "seq_lens must be contiguous CUDA int32 on device ", ex->dev_idx,
      " with >= ", max_allowed_bs, " elements");
  TORCH_CHECK(
      spine_conf.is_cuda() && spine_conf.is_contiguous() && spine_conf.get_device() == ex->dev_idx &&
          spine_conf.scalar_type() == at::kFloat && spine_conf.numel() >= 1,
      "spine_conf must be contiguous CUDA float32 on device ", ex->dev_idx, " with >= 1 element");
  TORCH_CHECK(
      suffix_match_len.is_cuda() && suffix_match_len.is_contiguous() &&
          suffix_match_len.get_device() == ex->dev_idx &&
          suffix_match_len.scalar_type() == at::kInt && suffix_match_len.numel() >= 1,
      "suffix_match_len must be contiguous CUDA int32 on device ", ex->dev_idx,
      " with >= 1 element");
  TORCH_CHECK(max_rounds >= 1 && max_rounds <= ex->max_rounds,
              "max_rounds must be in [1, ", ex->max_rounds, "]");
  TORCH_CHECK(bs >= 1 && bs <= max_allowed_bs,
              "bs must be in [1, ", max_allowed_bs, "]");

  std::lock_guard<std::mutex> lock(ex->launch_mtx);
  ex->h_config_template.seq_lens = seq_lens.data_ptr<int32_t>();
  ex->h_config_template.spine_conf = spine_conf.data_ptr<float>();
  ex->h_config_template.suffix_match_len = suffix_match_len.data_ptr<int32_t>();
  ex->h_config_template.max_rounds = static_cast<int32_t>(max_rounds);
  ex->h_config_template.bs = static_cast<int32_t>(bs);
  ex->h_config_template.num_branches = ex->num_switch_branches;
  ex->h_config_template.suffix_min_match = static_cast<int32_t>(suffix_min_match);
  ex->h_config_template.long_ctx_threshold = static_cast<int32_t>(long_ctx_threshold);
  ex->h_config_template.high_conf_thresh = static_cast<float>(high_conf_thresh);
  ex->h_config_template.med_conf_thresh = static_cast<float>(med_conf_thresh);

  if (ex->graph_exec != nullptr) {
    if (ex->has_launched && ex->last_launch_event != nullptr) {
      C10_CUDA_CHECK(cudaEventSynchronize(ex->last_launch_event));
    }
    C10_CUDA_CHECK(cudaGraphExecDestroy(ex->graph_exec));
    ex->graph_exec = nullptr;
  }
  C10_CUDA_CHECK(cudaGraphInstantiate(&ex->graph_exec, ex->root_graph, 0ULL));
  ex->instantiated = true;
#else
  TORCH_CHECK(false, "cudaGraphCondTypeWhile requires CUDA >= 12.4");
#endif
}

// Contract: single-stream, single-in-flight (or <= kConfigRingSlots=8 queued
// launches on the same CUDA stream before synchronizing) because ex->d_config
// and ex->h_config_ring[8] are shared per executor instance.
void cond_while_launch_impl(int64_t exec_id, int64_t max_rounds, int64_t bs) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
  auto ex = lookup_executor(exec_id);
  std::lock_guard<std::mutex> lock(ex->launch_mtx);
  TORCH_CHECK(ex->instantiated && ex->graph_exec != nullptr,
              "CondWhileGraphExecutor must be instantiated before launch");
  const int32_t max_allowed_bs = (ex->captured_bs > 0) ? ex->captured_bs : ex->max_bs;
  TORCH_CHECK(max_rounds == 0 || (max_rounds >= 1 && max_rounds <= ex->max_rounds),
              "max_rounds override must be 0 or in [1, ", ex->max_rounds, "]");
  TORCH_CHECK(bs == 0 || (bs >= 1 && bs <= max_allowed_bs),
              "bs override must be 0 or in [1, ", max_allowed_bs, "]");

  const c10::cuda::CUDAGuard device_guard(ex->dev_idx);
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(ex->dev_idx).stream();

  ex->launch_gen += 1u;
  const uint32_t cfg_slot = ex->launch_gen & (CondWhileGraphExecutor::kConfigRingSlots - 1u);
  CondLoopConfig* pinned_cfg = &ex->h_config_ring[cfg_slot];
  *pinned_cfg = ex->h_config_template;
  if (max_rounds > 0) pinned_cfg->max_rounds = static_cast<int32_t>(max_rounds);
  if (bs > 0) pinned_cfg->bs = static_cast<int32_t>(bs);
  pinned_cfg->launch_gen = ex->launch_gen;

  C10_CUDA_CHECK(cudaMemcpyAsync(
      ex->d_config, pinned_cfg, sizeof(CondLoopConfig), cudaMemcpyHostToDevice, stream));
  C10_CUDA_CHECK(cudaGraphLaunch(ex->graph_exec, stream));
  C10_CUDA_CHECK(cudaEventRecord(ex->last_launch_event, stream));
  ex->has_launched = true;
#else
  (void)exec_id;
  (void)max_rounds;
  (void)bs;
  TORCH_CHECK(false, "cudaGraphCondTypeWhile requires CUDA >= 12.4");
#endif
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, int64_t, int64_t, int64_t>
cond_while_poll_ring_impl(int64_t exec_id, int64_t last_seq) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
  auto ex = lookup_executor(exec_id);
  const auto i32_cpu = at::TensorOptions().dtype(at::kInt).device(at::kCPU);
  uint32_t expected_gen = 0u;
  {
    std::lock_guard<std::mutex> lock(ex->launch_mtx);
    expected_gen = ex->launch_gen;
  }

  // Load launch_gen FIRST, then acquire-fence before reading header fields so
  // weakly-ordered hosts (ARM64 / PCIe) can never pair launch N's launch_gen
  // with launch N-1's write_seq or stop_reason.
  const uint32_t hdr_gen = ex->ring_hdr_host->launch_gen;
  std::atomic_thread_fence(std::memory_order_acquire);
  if (expected_gen == 0u || hdr_gen != expected_gen) {
    return std::make_tuple(
        at::empty({0, ex->max_bs, ex->max_k}, i32_cpu),
        at::empty({0, ex->max_bs}, i32_cpu),
        at::empty({0}, i32_cpu),
        at::empty({0}, i32_cpu),
        static_cast<int64_t>(0),
        static_cast<int64_t>(0),
        static_cast<int64_t>(0));
  }
  // Read stop_reason BEFORE write_seq with an acquire fence in between:
  // GPU publishes write_seq -> fence -> stop_reason, so observing stop_reason != 0
  // guarantees write_seq already reflects the stopping round (zero lost tokens),
  // while round-0 pre-stop publishes write_seq=0, stop_reason=pre_stop before launch_gen.
  const uint32_t header_stop = ex->ring_hdr_host->stop_reason;
  std::atomic_thread_fence(std::memory_order_acquire);
  const uint32_t cur_seq = ex->ring_hdr_host->write_seq;
  const uint32_t active_bucket = ex->ring_hdr_host->active_bucket;
  const uint32_t start_seq = (last_seq > 0) ? static_cast<uint32_t>(last_seq) : 0u;

  if (cur_seq <= start_seq) {
    return std::make_tuple(
        at::empty({0, ex->max_bs, ex->max_k}, i32_cpu),
        at::empty({0, ex->max_bs}, i32_cpu),
        at::empty({0}, i32_cpu),
        at::empty({0}, i32_cpu),
        static_cast<int64_t>(cur_seq),
        static_cast<int64_t>(active_bucket),
        static_cast<int64_t>(header_stop));
  }

  const uint32_t cap = ex->ring_capacity;
  const uint32_t avail = cur_seq - start_seq;
  const uint32_t count = (avail > cap) ? cap : avail;
  const uint32_t first_seq = cur_seq - count;

  const int32_t bs_dim = ex->max_bs;
  const int32_t k_dim = ex->max_k;
  at::Tensor tokens_out = at::zeros({static_cast<int64_t>(count), bs_dim, k_dim}, i32_cpu);
  at::Tensor lens_out = at::zeros({static_cast<int64_t>(count), bs_dim}, i32_cpu);
  at::Tensor rounds_out = at::empty({static_cast<int64_t>(count)}, i32_cpu);
  at::Tensor stops_out = at::empty({static_cast<int64_t>(count)}, i32_cpu);

  int32_t* tok_p = tokens_out.data_ptr<int32_t>();
  int32_t* len_p = lens_out.data_ptr<int32_t>();
  int32_t* rnd_p = rounds_out.data_ptr<int32_t>();
  int32_t* stp_p = stops_out.data_ptr<int32_t>();

  uint32_t valid_count = 0u;
  for (uint32_t i = 0u; i < count; ++i) {
    const uint32_t expected_seq = first_seq + i + 1u;
    const uint32_t slot_idx = (first_seq + i) & (cap - 1u);
    const PinnedTokenRingSlot& slot = ex->ring_slots_host[slot_idx];

    // Seqlock-style before/after verification of BOTH seq_num and slot_gen
    // guarantees zero torn reads and zero stale Launch-(N-1) slot reuse.
    const uint32_t seq_before = slot.seq_num;
    std::atomic_thread_fence(std::memory_order_acquire);
    const uint32_t gen_before = slot.slot_gen;
    if (seq_before != expected_seq || gen_before != hdr_gen) {
      break;
    }

    rnd_p[i] = slot.round_idx;
    stp_p[i] = static_cast<int32_t>(slot.stop_mask);
    const int32_t s_bs = (slot.bs < bs_dim) ? ((slot.bs > 0) ? slot.bs : 0) : bs_dim;
    for (int32_t b = 0; b < s_bs; ++b) {
      const int32_t raw_alen = slot.accept_lens[b];
      const int32_t alen = (raw_alen < k_dim) ? ((raw_alen > 0) ? raw_alen : 0) : k_dim;
      len_p[static_cast<size_t>(i) * bs_dim + b] = alen;
      if (alen > 0) {
        std::memcpy(
            tok_p + (static_cast<size_t>(i) * bs_dim + b) * k_dim,
            slot.accepted_tokens + b * kMaxCondAcceptK,
            static_cast<size_t>(alen) * sizeof(int32_t));
      }
    }

    std::atomic_thread_fence(std::memory_order_acquire);
    const uint32_t seq_after = slot.seq_num;
    const uint32_t gen_after = slot.slot_gen;
    if (seq_after != expected_seq || gen_after != hdr_gen ||
        ex->ring_hdr_host->launch_gen != hdr_gen) {
      break;
    }
    valid_count = i + 1u;
  }

  // Only surface header_stop when every expected slot up to cur_seq was drained cleanly.
  const uint32_t effective_header_stop = (valid_count == count) ? header_stop : 0u;

  if (valid_count < count) {
    tokens_out = tokens_out.narrow(0, 0, static_cast<int64_t>(valid_count)).clone();
    lens_out = lens_out.narrow(0, 0, static_cast<int64_t>(valid_count)).clone();
    rounds_out = rounds_out.narrow(0, 0, static_cast<int64_t>(valid_count)).clone();
    stops_out = stops_out.narrow(0, 0, static_cast<int64_t>(valid_count)).clone();
  }

  return std::make_tuple(
      tokens_out,
      lens_out,
      rounds_out,
      stops_out,
      static_cast<int64_t>(first_seq + valid_count),
      static_cast<int64_t>(active_bucket),
      static_cast<int64_t>(effective_header_stop));
#else
  (void)exec_id;
  (void)last_seq;
  TORCH_CHECK(false, "cudaGraphCondTypeWhile requires CUDA >= 12.4");
#endif
}

}  // namespace cond_graph
}  // namespace blackwell_turbo

TORCH_LIBRARY_FRAGMENT(blackwell_turbo, m) {
  m.def("cond_graph_capabilities() -> (bool, bool, int)");
  m.def(
      "cond_while_create("
      "int device_index, int max_rounds, int max_bs, int max_k, "
      "int num_switch_branches=0, int ring_capacity=64) -> int");
  m.def("cond_while_destroy(int exec_id) -> ()");
  m.def("cond_while_begin_body_capture(int exec_id) -> ()");
  m.def("cond_while_end_body_capture(int exec_id) -> ()");
  m.def("cond_while_begin_branch_capture(int exec_id, int branch_idx) -> ()");
  m.def("cond_while_end_branch_capture(int exec_id, int branch_idx) -> ()");
  m.def("cond_while_begin_post_switch_capture(int exec_id) -> ()");
  m.def("cond_while_end_post_switch_capture(int exec_id) -> ()");
  m.def(
      "cond_while_record_step_control("
      "int exec_id, Tensor accepted_tokens, Tensor accept_lens, "
      "Tensor(a!) seq_lens, Tensor(b!) positions, Tensor(c!) kv_write_ptr, "
      "Tensor(d!) anchor_tokens, Tensor(e!) generated_counts, "
      "Tensor max_new_tokens, Tensor kv_page_capacity, "
      "Tensor spine_conf, Tensor suffix_match_len, "
      "int eos_token_id, int max_total_tokens, int max_draft_len, "
      "int suffix_min_match=8, int long_ctx_threshold=32768, "
      "float high_conf_thresh=0.72, float med_conf_thresh=0.45) -> ()");
  m.def(
      "cond_while_instantiate("
      "int exec_id, Tensor seq_lens, Tensor spine_conf, Tensor suffix_match_len, "
      "int max_rounds, int bs, "
      "int suffix_min_match=8, int long_ctx_threshold=32768, "
      "float high_conf_thresh=0.72, float med_conf_thresh=0.45) -> ()");
  m.def("cond_while_launch(int exec_id, int max_rounds=0, int bs=0) -> ()");
  m.def(
      "cond_while_poll_ring(int exec_id, int last_seq=0) -> "
      "(Tensor, Tensor, Tensor, Tensor, int, int, int)");
}

TORCH_LIBRARY_IMPL(blackwell_turbo, CompositeImplicitAutograd, m) {
  m.impl("cond_graph_capabilities", &blackwell_turbo::cond_graph::cond_graph_capabilities_impl);
  m.impl("cond_while_create", &blackwell_turbo::cond_graph::cond_while_create_impl);
  m.impl("cond_while_destroy", &blackwell_turbo::cond_graph::cond_while_destroy_impl);
  m.impl("cond_while_begin_body_capture", &blackwell_turbo::cond_graph::cond_while_begin_body_capture_impl);
  m.impl("cond_while_end_body_capture", &blackwell_turbo::cond_graph::cond_while_end_body_capture_impl);
  m.impl("cond_while_begin_branch_capture", &blackwell_turbo::cond_graph::cond_while_begin_branch_capture_impl);
  m.impl("cond_while_end_branch_capture", &blackwell_turbo::cond_graph::cond_while_end_branch_capture_impl);
  m.impl(
      "cond_while_begin_post_switch_capture",
      &blackwell_turbo::cond_graph::cond_while_begin_post_switch_capture_impl);
  m.impl(
      "cond_while_end_post_switch_capture",
      &blackwell_turbo::cond_graph::cond_while_end_post_switch_capture_impl);
  m.impl("cond_while_launch", &blackwell_turbo::cond_graph::cond_while_launch_impl);
  m.impl("cond_while_poll_ring", &blackwell_turbo::cond_graph::cond_while_poll_ring_impl);
}

TORCH_LIBRARY_IMPL(blackwell_turbo, CUDA, m) {
  m.impl(
      "cond_while_record_step_control",
      &blackwell_turbo::cond_graph::cond_while_record_step_control_cuda);
  m.impl("cond_while_instantiate", &blackwell_turbo::cond_graph::cond_while_instantiate_cuda);
}
