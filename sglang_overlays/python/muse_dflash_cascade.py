"""Frontier DFlash-2.5 Cascade, Multi-Future Fork Branching, and SM120a Persisting L2 Prototype.

Standalone, zero-collision prototype module exploring exact-verify algorithmic and hardware
ideas beyond standard K=16 DFlash-2 on NVIDIA Blackwell SM120a:

1. PersistingL2PinManager:
   Direct CUDA runtime bindings (via inline C++ extension using <cuda_runtime.h>) for
   RTX PRO 6000 Blackwell's 80 MB hardware persisting L2 cache using
   cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize) and
   cudaStreamSetAttribute(cudaStreamAttributeAccessPolicyWindow).

2. CascadeTreeBuilder:
   Generalized CUDA prefix-tree extractor supporting MAX_GAMMA=63 and V<=64:
   - Single-shot wide blocks (B=20/24/32)
   - Multi-block cascaded DFlash-2 Markov lattices (2-4 blocks, depth 31/46/61)
   - Coherent 2-future fork trees (branch-conditioned trajectories merged at fork k)
   - Adaptive-length intra-file self-suffix grafting

3. CascadeLinearCudaGraphRunner:
   Lightweight bs=1 causal TARGET_VERIFY CUDA graph runner for K in {16, 24, 32, 48, 64}
   with custom_mask=None (eliminating FlashInfer segment_packbits and KV compaction).

4. DFlashCascadeController + install_cascade_hooks():
   Non-invasive runtime hook for live SGLang DFlashWorkerV2 testing experimental modes:
   - telemetry_stock / telemetry_tree: per-step acceptance, ceiling hits, entropy,
     hidden-state cosine diagnostics, and CUDA event stage timings
   - cascade_kv_mask (Variant A): Block 2..N via captured B=16 graph over Pass-1 draft KV
   - cascade_embed_kv (Variant C1): overwrites [P..P+14] draft KV with embed(d) before Pass 2
   - cascade_hidden_kv (Variant C2): overwrites [P..P+14] draft KV with Pass-1 draft_hidden
   - cascade_denoised_joint (Variant B): 32-token unmasked-prefix [anchor, d_1..15, MASK*16]
   - cascade_target_kv_only (Variant D): Pass 2 attending only to [0..P-1] target KV
   - multi_future_fork (Variant E): adaptive 3-way dispatch (Cascade Depth vs Coherent
     2-Future Fork Width vs Fast Single-Block Exit)

Note on verification & synchronization:
   All verification paths use SGLang's exact target verification kernels, but changing
   verify width M (e.g. 16 -> 24/32/64) or tree masks can alter floating-point reduction
   order under greedy decoding (bit-identical SHA-256 parity across widths is not guaranteed).
   This prototype controller is NOT zero-sync: try_cascade_decode() performs per-step host
   synchronization (.cpu()/.item()) for spine metrics, anchor extraction, and accept_lens.
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. SM120a Hardware Persisting L2 Cache Control (exact <cuda_runtime.h> ABI)
# ---------------------------------------------------------------------------

_L2_PIN_CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>
#include <stdint.h>
#include <vector>

namespace {

std::vector<int64_t> query_l2_info(int device_id) {
    int l2_bytes = 0;
    int max_persist = 0;
    cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, device_id);
    cudaDeviceGetAttribute(&max_persist, cudaDevAttrMaxPersistingL2CacheSize, device_id);
    size_t cur_limit = 0;
    cudaDeviceGetLimit(&cur_limit, cudaLimitPersistingL2CacheSize);
    return {
        static_cast<int64_t>(l2_bytes),
        static_cast<int64_t>(max_persist),
        static_cast<int64_t>(cur_limit)
    };
}

int set_persisting_l2_limit(int64_t num_bytes) {
    cudaError_t err = cudaDeviceSetLimit(
        cudaLimitPersistingL2CacheSize,
        static_cast<size_t>(num_bytes > 0 ? num_bytes : 0)
    );
    return static_cast<int>(err);
}

int set_stream_access_policy(
    int64_t ptr_addr,
    int64_t num_bytes,
    float hit_ratio,
    bool persisting,
    int64_t stream_ptr
) {
    cudaStream_t stream = stream_ptr != 0
        ? reinterpret_cast<cudaStream_t>(stream_ptr)
        : c10::cuda::getCurrentCUDAStream().stream();
    cudaStreamAttrValue attr = {};
    attr.accessPolicyWindow.base_ptr = reinterpret_cast<void*>(ptr_addr);
    attr.accessPolicyWindow.num_bytes = static_cast<size_t>(num_bytes > 0 ? num_bytes : 0);
    attr.accessPolicyWindow.hitRatio = hit_ratio;
    attr.accessPolicyWindow.hitProp = persisting ? cudaAccessPropertyPersisting : cudaAccessPropertyNormal;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    cudaError_t err = cudaStreamSetAttribute(
        stream, cudaStreamAttributeAccessPolicyWindow, &attr
    );
    return static_cast<int>(err);
}

int clear_stream_access_policy(int64_t stream_ptr) {
    cudaStream_t stream = stream_ptr != 0
        ? reinterpret_cast<cudaStream_t>(stream_ptr)
        : c10::cuda::getCurrentCUDAStream().stream();
    cudaStreamAttrValue attr = {};
    attr.accessPolicyWindow.base_ptr = nullptr;
    attr.accessPolicyWindow.num_bytes = 0;
    attr.accessPolicyWindow.hitRatio = 0.0f;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyNormal;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
    cudaError_t err = cudaStreamSetAttribute(
        stream, cudaStreamAttributeAccessPolicyWindow, &attr
    );
    return static_cast<int>(err);
}

int reset_persisting_l2() {
    cudaError_t err = cudaCtxResetPersistingL2Cache();
    return static_cast<int>(err);
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("query_l2_info", &query_l2_info, "Query L2 and max persisting L2 bytes");
    m.def("set_persisting_l2_limit", &set_persisting_l2_limit, "Set cudaLimitPersistingL2CacheSize");
    m.def("set_stream_access_policy", &set_stream_access_policy, "Set cudaStreamAttributeAccessPolicyWindow");
    m.def("clear_stream_access_policy", &clear_stream_access_policy, "Clear stream access policy window");
    m.def("reset_persisting_l2", &reset_persisting_l2, "Reset persisting L2 cache lines");
}
"""


@lru_cache(maxsize=1)
def _load_l2_pin_ext():
    from torch.utils.cpp_extension import load_inline

    build_dir = os.environ.get(
        "MUSE_L2_PIN_EXT_CACHE", "/root/.cache/sglang/muse_l2_pin_ext_v1"
    )
    os.makedirs(build_dir, exist_ok=True)
    return load_inline(
        name="muse_l2_pin_ext_v1",
        cpp_sources="",
        cuda_sources=_L2_PIN_CUDA_SRC,
        extra_cuda_cflags=["-O3"],
        build_directory=build_dir,
        verbose=False,
    )


class PersistingL2PinManager:
    """Manages SM120a hardware persisting L2 cache partition and stream access policy windows."""

    def __init__(self, device: torch.device | int = 0) -> None:
        self.device_id = (
            int(device)
            if isinstance(device, int)
            else (device.index if device.index is not None else torch.cuda.current_device())
        )
        self._ext = _load_l2_pin_ext()
        l2_bytes, max_persist, cur_limit = self._ext.query_l2_info(self.device_id)
        self.l2_size_bytes = int(l2_bytes)
        self.max_persisting_bytes = int(max_persist)
        self.current_limit_bytes = int(cur_limit)

    def info(self) -> Dict[str, int]:
        l2_bytes, max_persist, cur_limit = self._ext.query_l2_info(self.device_id)
        self.current_limit_bytes = int(cur_limit)
        return {
            "device_id": self.device_id,
            "l2_size_bytes": int(l2_bytes),
            "max_persisting_bytes": int(max_persist),
            "current_limit_bytes": int(cur_limit),
        }

    def set_limit_bytes(self, num_bytes: int) -> int:
        clamped = max(0, min(int(num_bytes), self.max_persisting_bytes))
        err = int(self._ext.set_persisting_l2_limit(clamped))
        if err == 0:
            self.current_limit_bytes = clamped
        return err

    def pin_tensor(
        self,
        tensor: torch.Tensor,
        *,
        num_bytes: Optional[int] = None,
        hit_ratio: float = 1.0,
        stream: Optional[torch.cuda.Stream] = None,
    ) -> int:
        if not tensor.is_cuda:
            raise ValueError("PersistingL2PinManager.pin_tensor requires a CUDA tensor")
        total_bytes = tensor.numel() * tensor.element_size()
        win_bytes = total_bytes if num_bytes is None else min(int(num_bytes), total_bytes)
        stream_ptr = int(stream.cuda_stream) if stream is not None else 0
        return int(
            self._ext.set_stream_access_policy(
                int(tensor.data_ptr()),
                int(win_bytes),
                float(hit_ratio),
                True,
                stream_ptr,
            )
        )

    def pin_address(
        self,
        ptr_addr: int,
        num_bytes: int,
        *,
        hit_ratio: float = 1.0,
        stream: Optional[torch.cuda.Stream] = None,
    ) -> int:
        stream_ptr = int(stream.cuda_stream) if stream is not None else 0
        return int(
            self._ext.set_stream_access_policy(
                int(ptr_addr),
                int(num_bytes),
                float(hit_ratio),
                True,
                stream_ptr,
            )
        )

    def clear_stream(self, stream: Optional[torch.cuda.Stream] = None) -> int:
        stream_ptr = int(stream.cuda_stream) if stream is not None else 0
        return int(self._ext.clear_stream_access_policy(stream_ptr))

    def reset_lines(self) -> int:
        return int(self._ext.reset_persisting_l2())


# ---------------------------------------------------------------------------
# 2. Generalized Cascade Prefix-Tree Extractor (MAX_GAMMA=63, V<=64)
# ---------------------------------------------------------------------------

_CASCADE_TREE_CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int MAX_GAMMA = 63;
constexpr int TOP_K = 16;
constexpr int MAX_V = 64;
constexpr float NEG_INF = -1e30f;

template <typename T>
__device__ __forceinline__ float to_float(T x) {
    return static_cast<float>(x);
}

template <>
__device__ __forceinline__ float to_float<c10::BFloat16>(c10::BFloat16 x) {
    return static_cast<float>(x);
}

template <>
__device__ __forceinline__ float to_float<c10::Half>(c10::Half x) {
    return static_cast<float>(x);
}

template <typename ScoreT>
__global__ void extract_cascade_tree_kernel(
    const int64_t* __restrict__ anchor_ids,        // [bs]
    const int64_t* __restrict__ candidate_ids,     // [bs, gamma, 16]
    const ScoreT*  __restrict__ scores,            // [bs, gamma, 16, 16]
    const int64_t* __restrict__ suffix_tokens,     // [bs, V-1]
    const int32_t* __restrict__ suffix_lens,       // [bs]
    const int64_t* __restrict__ prefix_lens,       // [bs]
    const float*   __restrict__ tau_sel,           // [bs]
    const float*   __restrict__ spine_thresh,      // [bs]
    int64_t*       __restrict__ out_draft_tokens,  // [bs, V]
    int64_t*       __restrict__ out_positions,     // [bs, V]
    int64_t*       __restrict__ out_ret_index,     // [bs, V]
    int64_t*       __restrict__ out_next_token,    // [bs, V]
    int64_t*       __restrict__ out_next_sibling,  // [bs, V]
    bool*          __restrict__ out_local_mask,    // [bs, V, V]
    int gamma,
    int V
) {
    // Dynamic SMEM: logp[gamma][16][16] (up to 63*256*4 = 64.5 KB) + cand[gamma][16] (8 KB).
    extern __shared__ unsigned char smem_raw[];
    float* s_logp = reinterpret_cast<float*>(smem_raw);
    int64_t* s_cand = reinterpret_cast<int64_t*>(
        smem_raw + ((static_cast<size_t>(gamma) * TOP_K * TOP_K * sizeof(float) + 7) & ~size_t(7))
    );

    __shared__ int64_t node_tok[MAX_V];
    __shared__ int32_t node_parent[MAX_V];
    __shared__ int32_t node_depth[MAX_V];
    __shared__ int32_t node_cand[MAX_V];
    __shared__ float   node_logp[MAX_V];
    __shared__ int32_t num_nodes;

    __shared__ float   red_score[8];
    __shared__ int32_t red_key[8];

    const int b = blockIdx.x;
    const int tid = threadIdx.x;  // 256 threads
    const int slen = min(max(suffix_lens[b], 0), V - 1);
    const bool pure_suffix = (slen == V - 1) || (candidate_ids == nullptr) || (scores == nullptr) || (gamma <= 0);

    if (!pure_suffix) {
        const int total_rows = gamma * TOP_K;
        for (int idx = tid; idx < total_rows; idx += 256) {
            const int e = idx / TOP_K;
            const int c = idx % TOP_K;
            s_cand[e * TOP_K + c] = candidate_ids[(static_cast<int64_t>(b) * gamma + e) * TOP_K + c];
        }

        const float inv_tau = 1.0f / fmaxf(tau_sel[b], 1e-4f);
        for (int idx = tid; idx < total_rows; idx += 256) {
            const int e = idx / TOP_K;
            const int p = idx % TOP_K;
            const int64_t base = ((static_cast<int64_t>(b) * gamma + e) * TOP_K + p) * TOP_K;
            float vals[TOP_K];
            float mx = NEG_INF;
            #pragma unroll
            for (int c = 0; c < TOP_K; ++c) {
                float raw = to_float(scores[base + c]);
                float v = (raw <= -1e20f) ? NEG_INF : raw * inv_tau;
                vals[c] = v;
                if (v > mx) mx = v;
            }
            if (mx <= -1e20f) {
                #pragma unroll
                for (int c = 0; c < TOP_K; ++c) {
                    s_logp[(e * TOP_K + p) * TOP_K + c] = NEG_INF;
                }
            } else {
                float sum_exp = 0.0f;
                #pragma unroll
                for (int c = 0; c < TOP_K; ++c) {
                    sum_exp += (vals[c] <= -1e20f) ? 0.0f : expf(vals[c] - mx);
                }
                const float lse = mx + logf(fmaxf(sum_exp, 1e-30f));
                #pragma unroll
                for (int c = 0; c < TOP_K; ++c) {
                    s_logp[(e * TOP_K + p) * TOP_K + c] = (vals[c] <= -1e20f) ? NEG_INF : (vals[c] - lse);
                }
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        node_tok[0] = anchor_ids[b];
        node_parent[0] = -1;
        node_depth[0] = 0;
        node_cand[0] = 0;
        node_logp[0] = 0.0f;
        num_nodes = 1;

        // 1) Optional Stage-0 suffix graft
        const int64_t* s_row = suffix_tokens + static_cast<int64_t>(b) * (V - 1);
        for (int d = 0; d < slen && num_nodes < V; ++d) {
            const int idx = num_nodes++;
            const int64_t tok = s_row[d];
            node_tok[idx] = tok;
            node_parent[idx] = idx - 1;
            node_depth[idx] = d + 1;
            int matched_c = -1;
            float lp = NEG_INF;
            if (!pure_suffix && d < gamma) {
                const int prev_c = node_cand[idx - 1];
                for (int c = 0; c < TOP_K; ++c) {
                    if (s_cand[d * TOP_K + c] == tok) {
                        matched_c = c;
                        break;
                    }
                }
                if (matched_c >= 0 && prev_c >= 0) {
                    float edge_lp = s_logp[(d * TOP_K + prev_c) * TOP_K + matched_c];
                    if (edge_lp > -1e20f) {
                        lp = node_logp[idx - 1] + edge_lp;
                    } else {
                        matched_c = -1;
                    }
                } else {
                    matched_c = -1;
                }
            }
            node_cand[idx] = matched_c;
            node_logp[idx] = lp;
        }

        // 2) Greedy Spine-0 reservation across full cascaded depth (up to gamma)
        const float sth = spine_thresh[b];
        if (!pure_suffix && sth > 0.0f && num_nodes < V) {
            const float log_sth = logf(sth);
            int cur = 0;
            for (int e = 0; e < gamma && num_nodes < V; ++e) {
                const int prev_c = node_cand[cur];
                if (prev_c < 0) break;
                int best_c = -1;
                float best_lp = NEG_INF;
                for (int c = 0; c < TOP_K; ++c) {
                    float v = s_logp[(e * TOP_K + prev_c) * TOP_K + c];
                    if (v > best_lp) {
                        best_lp = v;
                        best_c = c;
                    }
                }
                if (best_c < 0 || best_lp < log_sth) break;
                const int64_t tok = s_cand[e * TOP_K + best_c];
                int existing = -1;
                for (int u = cur + 1; u < num_nodes; ++u) {
                    if (node_parent[u] == cur && node_tok[u] == tok) {
                        existing = u;
                        break;
                    }
                }
                if (existing >= 0) {
                    if (node_cand[existing] < 0) {
                        node_cand[existing] = best_c;
                        node_logp[existing] = node_logp[cur] + best_lp;
                    }
                    cur = existing;
                } else {
                    const int idx = num_nodes++;
                    node_tok[idx] = tok;
                    node_parent[idx] = cur;
                    node_depth[idx] = e + 1;
                    node_cand[idx] = best_c;
                    node_logp[idx] = node_logp[cur] + best_lp;
                    cur = idx;
                }
            }
        }
    }
    __syncthreads();

    // 3) Global Best-First Frontier Expansion across all cascaded blocks
    if (!pure_suffix) {
        while (num_nodes < V) {
            const int cur_n = num_nodes;
            const int total_edges = cur_n * TOP_K;
            float best_sc = NEG_INF;
            int32_t best_key = -1;

            for (int edge = tid; edge < total_edges; edge += 256) {
                const int u = edge / TOP_K;
                const int c = edge % TOP_K;
                const int d = node_depth[u];
                const int pc = node_cand[u];
                if (d >= gamma || pc < 0) continue;
                const float edge_lp = s_logp[(d * TOP_K + pc) * TOP_K + c];
                if (edge_lp <= -1e20f) continue;
                const int64_t tok = s_cand[d * TOP_K + c];
                bool dup = false;
                for (int w = u + 1; w < cur_n; ++w) {
                    if (node_parent[w] == u && node_tok[w] == tok) {
                        dup = true;
                        break;
                    }
                }
                if (dup) continue;
                const float sc = node_logp[u] + edge_lp;
                if (sc > best_sc || (sc == best_sc && (best_key < 0 || edge < best_key))) {
                    best_sc = sc;
                    best_key = edge;
                }
            }

            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float o_sc = __shfl_down_sync(0xffffffffu, best_sc, off);
                int32_t o_key = __shfl_down_sync(0xffffffffu, best_key, off);
                if (o_key >= 0 && (best_key < 0 || o_sc > best_sc || (o_sc == best_sc && o_key < best_key))) {
                    best_sc = o_sc;
                    best_key = o_key;
                }
            }
            const int lane = tid & 31;
            const int warp = tid >> 5;
            if (lane == 0) {
                red_score[warp] = best_sc;
                red_key[warp] = best_key;
            }
            __syncthreads();

            if (tid == 0) {
                float g_sc = red_score[0];
                int32_t g_key = red_key[0];
                for (int w = 1; w < 8; ++w) {
                    int32_t k = red_key[w];
                    float s = red_score[w];
                    if (k >= 0 && (g_key < 0 || s > g_sc || (s == g_sc && k < g_key))) {
                        g_sc = s;
                        g_key = k;
                    }
                }
                if (g_key < 0) {
                    const int idx = num_nodes++;
                    node_tok[idx] = 0;
                    node_parent[idx] = 0;
                    node_depth[idx] = 1;
                    node_cand[idx] = -1;
                    node_logp[idx] = NEG_INF;
                } else {
                    const int u = g_key / TOP_K;
                    const int c = g_key % TOP_K;
                    const int d = node_depth[u];
                    const int idx = num_nodes++;
                    node_tok[idx] = s_cand[d * TOP_K + c];
                    node_parent[idx] = u;
                    node_depth[idx] = d + 1;
                    node_cand[idx] = c;
                    node_logp[idx] = g_sc;
                }
            }
            __syncthreads();
        }
    }

    const int64_t p_len = prefix_lens[b];
    if (tid < V) {
        const int i = tid;
        out_draft_tokens[b * V + i] = node_tok[i];
        out_positions[b * V + i] = p_len + node_depth[i];
        out_ret_index[b * V + i] = static_cast<int64_t>(b) * V + i;

        int64_t first_child = -1;
        for (int k = i + 1; k < V; ++k) {
            if (node_parent[k] == i) {
                first_child = k;
                break;
            }
        }
        out_next_token[b * V + i] = first_child;

        int64_t next_sib = -1;
        const int pi = node_parent[i];
        if (pi >= 0) {
            for (int k = i + 1; k < V; ++k) {
                if (node_parent[k] == pi) {
                    next_sib = k;
                    break;
                }
            }
        }
        out_next_sibling[b * V + i] = next_sib;

        bool* row_mask = out_local_mask + (static_cast<int64_t>(b) * V + i) * V;
        for (int j = 0; j < V; ++j) row_mask[j] = false;
        int cur = i;
        while (cur >= 0) {
            row_mask[cur] = true;
            cur = node_parent[cur];
        }
    }
}

void extract_cascade_tree_cuda(
    torch::Tensor anchor_ids,
    c10::optional<torch::Tensor> candidate_ids,
    c10::optional<torch::Tensor> scores,
    torch::Tensor suffix_tokens,
    torch::Tensor suffix_lens,
    torch::Tensor prefix_lens,
    torch::Tensor tau_sel,
    torch::Tensor spine_thresh,
    torch::Tensor out_draft_tokens,
    torch::Tensor out_positions,
    torch::Tensor out_ret_index,
    torch::Tensor out_next_token,
    torch::Tensor out_next_sibling,
    torch::Tensor out_local_mask
) {
    const int bs = static_cast<int>(anchor_ids.size(0));
    const int V = static_cast<int>(out_draft_tokens.size(1));
    const int gamma = candidate_ids.has_value() ? static_cast<int>(candidate_ids->size(1)) : 0;
    TORCH_CHECK(gamma <= MAX_GAMMA, "extract_cascade_tree_cuda: gamma exceeds MAX_GAMMA=63");
    TORCH_CHECK(V <= MAX_V, "extract_cascade_tree_cuda: V exceeds MAX_V=64");
    const int64_t* cand_ptr = candidate_ids.has_value() ? candidate_ids->data_ptr<int64_t>() : nullptr;

    const size_t logp_bytes = (static_cast<size_t>(max(gamma, 1)) * TOP_K * TOP_K * sizeof(float) + 7) & ~size_t(7);
    const size_t cand_bytes = static_cast<size_t>(max(gamma, 1)) * TOP_K * sizeof(int64_t);
    const size_t smem_bytes = logp_bytes + cand_bytes;

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    if (!scores.has_value() || scores->scalar_type() == torch::kFloat32) {
        const float* sc_ptr = scores.has_value() ? scores->data_ptr<float>() : nullptr;
        if (smem_bytes > 48 * 1024) {
            cudaFuncSetAttribute(
                extract_cascade_tree_kernel<float>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(smem_bytes)
            );
        }
        extract_cascade_tree_kernel<float><<<bs, 256, smem_bytes, stream>>>(
            anchor_ids.data_ptr<int64_t>(), cand_ptr, sc_ptr,
            suffix_tokens.data_ptr<int64_t>(), suffix_lens.data_ptr<int32_t>(),
            prefix_lens.data_ptr<int64_t>(), tau_sel.data_ptr<float>(),
            spine_thresh.data_ptr<float>(), out_draft_tokens.data_ptr<int64_t>(),
            out_positions.data_ptr<int64_t>(), out_ret_index.data_ptr<int64_t>(),
            out_next_token.data_ptr<int64_t>(), out_next_sibling.data_ptr<int64_t>(),
            out_local_mask.data_ptr<bool>(), gamma, V
        );
    } else if (scores->scalar_type() == torch::kBFloat16) {
        if (smem_bytes > 48 * 1024) {
            cudaFuncSetAttribute(
                extract_cascade_tree_kernel<c10::BFloat16>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(smem_bytes)
            );
        }
        extract_cascade_tree_kernel<c10::BFloat16><<<bs, 256, smem_bytes, stream>>>(
            anchor_ids.data_ptr<int64_t>(), cand_ptr, scores->data_ptr<c10::BFloat16>(),
            suffix_tokens.data_ptr<int64_t>(), suffix_lens.data_ptr<int32_t>(),
            prefix_lens.data_ptr<int64_t>(), tau_sel.data_ptr<float>(),
            spine_thresh.data_ptr<float>(), out_draft_tokens.data_ptr<int64_t>(),
            out_positions.data_ptr<int64_t>(), out_ret_index.data_ptr<int64_t>(),
            out_next_token.data_ptr<int64_t>(), out_next_sibling.data_ptr<int64_t>(),
            out_local_mask.data_ptr<bool>(), gamma, V
        );
    } else {
        if (smem_bytes > 48 * 1024) {
            cudaFuncSetAttribute(
                extract_cascade_tree_kernel<c10::Half>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(smem_bytes)
            );
        }
        extract_cascade_tree_kernel<c10::Half><<<bs, 256, smem_bytes, stream>>>(
            anchor_ids.data_ptr<int64_t>(), cand_ptr, scores->data_ptr<c10::Half>(),
            suffix_tokens.data_ptr<int64_t>(), suffix_lens.data_ptr<int32_t>(),
            prefix_lens.data_ptr<int64_t>(), tau_sel.data_ptr<float>(),
            spine_thresh.data_ptr<float>(), out_draft_tokens.data_ptr<int64_t>(),
            out_positions.data_ptr<int64_t>(), out_ret_index.data_ptr<int64_t>(),
            out_next_token.data_ptr<int64_t>(), out_next_sibling.data_ptr<int64_t>(),
            out_local_mask.data_ptr<bool>(), gamma, V
        );
    }
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("extract_cascade_tree_cuda", &extract_cascade_tree_cuda, "Generalized Cascade DFlash-2 tree extractor");
}
"""


@lru_cache(maxsize=1)
def _load_cascade_tree_ext():
    from torch.utils.cpp_extension import load_inline

    build_dir = os.environ.get(
        "MUSE_CASCADE_TREE_EXT_CACHE", "/root/.cache/sglang/muse_cascade_tree_ext_v1"
    )
    os.makedirs(build_dir, exist_ok=True)
    return load_inline(
        name="muse_cascade_tree_ext_v1",
        cpp_sources="",
        cuda_sources=_CASCADE_TREE_CUDA_SRC,
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        build_directory=build_dir,
        verbose=False,
    )


def stitch_cascade_lattices(
    block_cands: List[torch.Tensor],
    block_scores: List[torch.Tensor],
    link_cand_indices: List[int],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Concatenate M block lattices [1, gamma_i, 16] / [1, gamma_i, 16, 16] into one unified lattice.

    At every block boundary m >= 1, slot 0 of block m was anchored on the exact token
    at candidate index `link_cand_indices[m-1]` of the final slot of block m-1.
    We place block m's anchor row `scores_m[:, 0, 0, :]` at predecessor row
    `p = link_cand_indices[m-1]` and mask all other predecessor rows to -1e30 so
    block m attaches strictly beneath its true conditioning token.
    """
    if len(block_cands) == 1:
        return block_cands[0], block_scores[0]

    out_cands = [block_cands[0]]
    out_scores = [block_scores[0].float()]
    for m in range(1, len(block_cands)):
        sc_m = block_scores[m].float().clone()
        anchor_row = sc_m[:, 0, 0, :].clone()
        sc_m[:, 0, :, :].fill_(-1e30)
        p_idx = int(link_cand_indices[m - 1])
        sc_m[:, 0, p_idx, :] = anchor_row
        out_cands.append(block_cands[m])
        out_scores.append(sc_m)
    return torch.cat(out_cands, dim=1).contiguous(), torch.cat(out_scores, dim=1).contiguous()


def build_two_future_tree_cpu(
    *,
    anchor_id: int,
    prefix_tokens: Sequence[int],
    fork_tok_a: int,
    fork_tok_b: int,
    prob_a: float,
    prob_b: float,
    cands_a: torch.Tensor,   # [rem_gamma, 16] on CPU
    scores_a: torch.Tensor,  # [rem_gamma, 16, 16] on CPU
    cands_b: torch.Tensor,   # [rem_gamma, 16] on CPU
    scores_b: torch.Tensor,  # [rem_gamma, 16, 16] on CPU
    V: int,
    tau: float = 0.65,
    prefix_len: int = 0,
) -> Tuple[List[int], List[int], List[int], List[int], List[int], List[List[bool]], int]:
    """Merge two coherent conditioned futures (A and B) diverging at fork depth k into a V-node tree.

    Guarantees:
      - Strict topological order (0 <= parent[i] < i)
      - Strictly distinct sibling vocab token IDs under every parent
      - Exact global best-first expansion across both conditioned lattices weighted by (prob_a, prob_b)
    """
    # Node arrays
    node_tok: List[int] = [int(anchor_id)]
    node_parent: List[int] = [-1]
    node_depth: List[int] = [0]
    node_branch: List[int] = [-1]  # -1 = shared prefix, 0 = future A, 1 = future B
    node_rel_step: List[int] = [-1]  # step index inside cands_{a,b} (-1 = branch root)
    node_cand: List[int] = [0]
    node_logp: List[float] = [0.0]

    # 1) Shared prefix [anchor -> prefix_tokens[0..k-1]]
    cur = 0
    for tok in prefix_tokens:
        if len(node_tok) >= V:
            break
        idx = len(node_tok)
        node_tok.append(int(tok))
        node_parent.append(cur)
        node_depth.append(node_depth[cur] + 1)
        node_branch.append(-1)
        node_rel_step.append(-1)
        node_cand.append(0)
        node_logp.append(0.0)
        cur = idx
    fork_parent = cur
    fork_depth = node_depth[fork_parent] + 1

    # Normalize branch priors
    pa = max(float(prob_a), 1e-6)
    pb = max(float(prob_b), 1e-6)
    tot_p = pa + pb
    log_pa = math.log(pa / tot_p)
    log_pb = math.log(pb / tot_p)

    # Precompute log_softmax on CPU for both branches
    inv_tau = 1.0 / max(float(tau), 1e-4)
    logp_a = F.log_softmax(scores_a.float() * inv_tau, dim=-1).tolist()
    logp_b = F.log_softmax(scores_b.float() * inv_tau, dim=-1).tolist()
    ca_list = cands_a.tolist()
    cb_list = cands_b.tolist()
    rem_gamma_a = len(ca_list)
    rem_gamma_b = len(cb_list)

    # 2) Add Branch A root and Branch B root (strictly distinct siblings under fork_parent)
    def add_node(tok: int, parent: int, branch: int, rel_step: int, cand: int, lp: float) -> int:
        idx = len(node_tok)
        node_tok.append(int(tok))
        node_parent.append(parent)
        node_depth.append(node_depth[parent] + 1)
        node_branch.append(branch)
        node_rel_step.append(rel_step)
        node_cand.append(cand)
        node_logp.append(lp)
        return idx

    root_a = add_node(int(fork_tok_a), fork_parent, 0, 0, 0, log_pa)
    if int(fork_tok_b) != int(fork_tok_a) and len(node_tok) < V:
        root_b = add_node(int(fork_tok_b), fork_parent, 1, 0, 0, log_pb)
    else:
        root_b = -1

    # 3) Reserve primary greedy spines on both A and B so both coherent futures reach deep!
    spine_a_budget = min(rem_gamma_a, max(8, (V - len(node_tok)) // 2))
    cur_a = root_a
    for step in range(spine_a_budget):
        if len(node_tok) >= V:
            break
        prev_c = node_cand[cur_a]
        row = logp_a[step][prev_c]
        best_c = max(range(len(row)), key=lambda c: row[c])
        if row[best_c] < math.log(0.15):
            break
        cur_a = add_node(ca_list[step][best_c], cur_a, 0, step + 1, best_c, node_logp[cur_a] + row[best_c])

    if root_b >= 0:
        spine_b_budget = min(rem_gamma_b, max(6, (V - len(node_tok)) // 2))
        cur_b = root_b
        for step in range(spine_b_budget):
            if len(node_tok) >= V:
                break
            prev_c = node_cand[cur_b]
            row = logp_b[step][prev_c]
            best_c = max(range(len(row)), key=lambda c: row[c])
            if row[best_c] < math.log(0.15):
                break
            cur_b = add_node(cb_list[step][best_c], cur_b, 1, step + 1, best_c, node_logp[cur_b] + row[best_c])

    # 4) Global Best-First Frontier Expansion across BOTH conditioned futures A and B
    children_toks: Dict[int, set] = {}
    for i in range(1, len(node_tok)):
        children_toks.setdefault(node_parent[i], set()).add(node_tok[i])

    while len(node_tok) < V:
        best_sc = -1e30
        best_choice = None
        for u in range(len(node_tok)):
            br = node_branch[u]
            if br < 0:
                continue
            step = node_rel_step[u]
            pc = node_cand[u]
            if br == 0:
                if step >= rem_gamma_a:
                    continue
                row = logp_a[step][pc]
                cands = ca_list[step]
            else:
                if step >= rem_gamma_b:
                    continue
                row = logp_b[step][pc]
                cands = cb_list[step]
            used = children_toks.get(u)
            base_lp = node_logp[u]
            for c, edge_lp in enumerate(row):
                tok = cands[c]
                if used is not None and tok in used:
                    continue
                sc = base_lp + edge_lp
                if sc > best_sc:
                    best_sc = sc
                    best_choice = (u, br, step + 1, c, tok, sc)
        if best_choice is None:
            add_node(0, 0, -1, -1, -1, -1e30)
        else:
            u, br, nxt_step, c, tok, sc = best_choice
            add_node(tok, u, br, nxt_step, c, sc)
            children_toks.setdefault(u, set()).add(tok)

    # 5) Emit topological verify metadata
    positions = [int(prefix_len) + d for d in node_depth]
    ret_index = list(range(V))
    next_token = [-1] * V
    next_sibling = [-1] * V
    for i in range(V):
        for k in range(i + 1, V):
            if node_parent[k] == i:
                next_token[i] = k
                break
        pi = node_parent[i]
        if pi >= 0:
            for k in range(i + 1, V):
                if node_parent[k] == pi:
                    next_sibling[i] = k
                    break
    local_mask: List[List[bool]] = [[False] * V for _ in range(V)]
    for i in range(V):
        c = i
        while c >= 0:
            local_mask[i][c] = True
            c = node_parent[c]
    max_depth = max(node_depth) + 1
    return node_tok, positions, ret_index, next_token, next_sibling, local_mask, max_depth


class CascadeTreeBuilder:
    """Zero-alloc GPU workspace for generalized MAX_GAMMA=63, V<=64 tree + custom_mask."""

    def __init__(
        self,
        *,
        max_bs: int = 1,
        verify_width: int = 64,
        device: torch.device | str = "cuda",
    ) -> None:
        self.max_bs = int(max_bs)
        self.V = int(verify_width)
        self.device = torch.device(device)
        self._ext = _load_cascade_tree_ext()

        # Import Triton mask expander from existing muse_tree_extractor (read-only reuse)
        from sglang.srt.speculative.muse_tree_extractor import _expand_tree_mask_kernel
        import triton

        self._expand_kernel = _expand_tree_mask_kernel
        self._triton = triton

        self.draft_tokens = torch.empty((max_bs, self.V), dtype=torch.int64, device=self.device)
        self.positions = torch.empty((max_bs, self.V), dtype=torch.int64, device=self.device)
        self.retrieve_index = torch.empty((max_bs, self.V), dtype=torch.int64, device=self.device)
        self.retrieve_next_token = torch.empty((max_bs, self.V), dtype=torch.int64, device=self.device)
        self.retrieve_next_sibling = torch.empty((max_bs, self.V), dtype=torch.int64, device=self.device)
        self.local_mask = torch.empty((max_bs, self.V, self.V), dtype=torch.bool, device=self.device)

        self._suffix_gpu = torch.zeros((max_bs, self.V - 1), dtype=torch.int64, device=self.device)
        self._suffix_len_gpu = torch.zeros((max_bs,), dtype=torch.int32, device=self.device)
        self._tau_gpu = torch.full((max_bs,), 0.65, dtype=torch.float32, device=self.device)
        self._spine_gpu = torch.full((max_bs,), 0.20, dtype=torch.float32, device=self.device)
        self._row_bases_buf = torch.zeros((max_bs,), dtype=torch.int64, device=self.device)
        self._custom_mask_buf: Optional[torch.Tensor] = None

    def _ensure_custom_mask_buf(self, numel: int) -> torch.Tensor:
        if self._custom_mask_buf is None or self._custom_mask_buf.numel() < numel:
            cap = max(numel, 512 * 1024)
            self._custom_mask_buf = torch.empty((cap,), dtype=torch.bool, device=self.device)
        return self._custom_mask_buf[:numel]

    def expand_custom_mask(
        self,
        *,
        local_mask: torch.Tensor,
        prefix_lens: torch.Tensor,
        prefix_lens_cpu: Sequence[int],
    ) -> torch.Tensor:
        bs = int(prefix_lens.shape[0])
        acc = 0
        max_row_w = 0
        for b in range(bs):
            rw = int(prefix_lens_cpu[b]) + self.V
            if rw > max_row_w:
                max_row_w = rw
            acc += rw * self.V
        p_gpu = prefix_lens[:bs].to(torch.int64)
        self._row_bases_buf[0] = 0
        if bs > 1:
            row_elems = (p_gpu + self.V) * self.V
            self._row_bases_buf[1:bs] = torch.cumsum(row_elems[:-1], dim=0)
        custom_mask = self._ensure_custom_mask_buf(acc)
        block_c = 256
        grid = (bs, self.V, self._triton.cdiv(max_row_w, block_c))
        self._expand_kernel[grid](
            local_mask[:bs],
            p_gpu,
            self._row_bases_buf[:bs],
            custom_mask,
            self.V,
            block_c,
            num_warps=4,
        )
        return custom_mask

    def build_from_lattice(
        self,
        *,
        anchor_ids: torch.Tensor,
        prefix_lens: torch.Tensor,
        prefix_lens_cpu: Sequence[int],
        candidate_ids: torch.Tensor,
        scores: torch.Tensor,
        suffix_chains: Sequence[Sequence[int]],
        taus: Sequence[float],
        spine_thresholds: Sequence[float],
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        bs = int(anchor_ids.shape[0])
        for b in range(bs):
            ch = suffix_chains[b]
            clen = min(len(ch), self.V - 1)
            self._suffix_len_gpu[b] = clen
            if clen > 0:
                self._suffix_gpu[b, :clen] = torch.as_tensor(
                    ch[:clen], dtype=torch.int64, device=self.device
                )
            self._tau_gpu[b] = float(taus[b])
            self._spine_gpu[b] = float(spine_thresholds[b])

        self._ext.extract_cascade_tree_cuda(
            anchor_ids.reshape(-1).to(torch.int64).contiguous(),
            candidate_ids[:bs].to(torch.int64).contiguous(),
            scores[:bs].contiguous(),
            self._suffix_gpu[:bs],
            self._suffix_len_gpu[:bs],
            prefix_lens[:bs].to(torch.int64).contiguous(),
            self._tau_gpu[:bs],
            self._spine_gpu[:bs],
            self.draft_tokens[:bs],
            self.positions[:bs],
            self.retrieve_index[:bs],
            self.retrieve_next_token[:bs],
            self.retrieve_next_sibling[:bs],
            self.local_mask[:bs],
        )
        custom_mask = self.expand_custom_mask(
            local_mask=self.local_mask[:bs],
            prefix_lens=prefix_lens,
            prefix_lens_cpu=prefix_lens_cpu,
        )
        return (
            self.draft_tokens[:bs].reshape(-1),
            self.positions[:bs].reshape(-1),
            self.retrieve_index[:bs],
            self.retrieve_next_token[:bs],
            self.retrieve_next_sibling[:bs],
            custom_mask,
        )

    def pack_cpu_tree(
        self,
        *,
        node_tok: Sequence[int],
        positions: Sequence[int],
        ret_index: Sequence[int],
        next_token: Sequence[int],
        next_sibling: Sequence[int],
        local_mask_2d: Sequence[Sequence[bool]],
        prefix_lens: torch.Tensor,
        prefix_lens_cpu: Sequence[int],
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        self.draft_tokens[0].copy_(torch.as_tensor(node_tok, dtype=torch.int64, device=self.device))
        self.positions[0].copy_(torch.as_tensor(positions, dtype=torch.int64, device=self.device))
        self.retrieve_index[0].copy_(torch.as_tensor(ret_index, dtype=torch.int64, device=self.device))
        self.retrieve_next_token[0].copy_(torch.as_tensor(next_token, dtype=torch.int64, device=self.device))
        self.retrieve_next_sibling[0].copy_(torch.as_tensor(next_sibling, dtype=torch.int64, device=self.device))
        self.local_mask[0].copy_(torch.as_tensor(local_mask_2d, dtype=torch.bool, device=self.device))
        custom_mask = self.expand_custom_mask(
            local_mask=self.local_mask[:1],
            prefix_lens=prefix_lens,
            prefix_lens_cpu=prefix_lens_cpu,
        )
        return (
            self.draft_tokens[:1].reshape(-1),
            self.positions[:1].reshape(-1),
            self.retrieve_index[:1],
            self.retrieve_next_token[:1],
            self.retrieve_next_sibling[:1],
            custom_mask,
        )


# ---------------------------------------------------------------------------
# 3. Generalized Linear Causal CUDA Graph Runner (K in {16, 24, 32, 48, 64})
# ---------------------------------------------------------------------------

def _build_cascade_linear_graph_runner(model_runner, verify_k: int):
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.forward_mode import CaptureHiddenMode
    from sglang.srt.model_executor.runner import decode_cuda_graph_runner as _dcgr_mod
    from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
        DecodeCudaGraphRunner,
    )
    from sglang.srt.speculative.dflash_info import DFlashVerifyInput
    from sglang.srt.speculative.muse_tree_graph_runner import _NoResetAttnBackendProxy
    from sglang.srt.speculative.spec_info import SpecInputType

    class _CascadeLinearGraphRunner(DecodeCudaGraphRunner):
        def __init__(self, mr, k: int) -> None:
            self._verify_k = int(k)
            real_attn = mr.attn_backend
            proxy_attn = _NoResetAttnBackendProxy(real_attn)
            orig_get_bs = _dcgr_mod.get_batch_sizes_to_capture

            def _get_bs(mr_, captured_req_width: int = 1, *, gathered_buffer_required=None):
                return [1], []

            _dcgr_mod.get_batch_sizes_to_capture = _get_bs
            try:
                super().__init__(
                    mr,
                    attn_backend=proxy_attn,
                    speculative_num_steps=self._verify_k - 1,
                    speculative_num_draft_tokens=self._verify_k,
                    record_nolora_graph=False,
                )
            finally:
                _dcgr_mod.get_batch_sizes_to_capture = orig_get_bs
                self.attn_backend = real_attn
            logger.info("CascadeLinearGraphRunner captured: bs=[1], K=%d", self._verify_k)

        def get_spec_info(self, num_tokens: int, ragged_verify_layout=None):
            return DFlashVerifyInput(
                draft_token=None,
                positions=None,
                draft_token_num=self.captured_req_width,
                custom_mask=None,
                capture_hidden_mode=CaptureHiddenMode.FULL,
            )

        def can_run_graph(self, forward_batch: ForwardBatch) -> bool:
            spec_info = forward_batch.spec_info
            if spec_info is None:
                return False
            if spec_info.spec_input_type != SpecInputType.DFLASH_VERIFY:
                return False
            if getattr(spec_info, "custom_mask", None) is not None:
                return False
            if int(spec_info.draft_token_num) != self.captured_req_width:
                return False
            if forward_batch.batch_size != 1:
                return False
            return super().can_run_graph(forward_batch)

    return _CascadeLinearGraphRunner(model_runner, verify_k)


# ---------------------------------------------------------------------------
# 4. DFlash-2.5 Cascade & Multi-Future Controller
# ---------------------------------------------------------------------------

@dataclass
class CascadeConfig:
    mode: str = "telemetry_stock"
    # Modes:
    #   telemetry_stock        - stock linear DFlash-2 (any block_size) + full telemetry
    #   cascade_kv_mask        - Variant A: Block 2..N via captured B=16 graph over Pass-1 draft KV
    #   cascade_embed_kv       - Variant C1: write embed(d) KV to [P..P+14], then captured B=16 Pass 2
    #   cascade_hidden_kv      - Variant C2: write draft_hidden KV to [P..P+14], then captured B=16 Pass 2
    #   cascade_denoised_joint - Variant B: Pass 2 runs 32-token [anchor, d_1..15, MASK*16]
    #   cascade_target_kv_only - Variant D: Pass 2 attends ONLY to [0..P-1] target KV
    #   multi_future_fork      - Variant E: 3-way adaptive (Cascade Depth / 2-Future Fork / Fast Exit)
    verify_mode: str = "linear"  # linear | tree | adaptive
    max_blocks: int = 2          # 2 -> 31 tokens (K=32), 3 -> 46 (K=48), 4 -> 61 (K=64)
    theta_b2: float = 0.20       # Spine-0 cumulative prob threshold to trigger Block 2
    theta_b3: float = 0.35       # Spine-0 cumulative prob threshold to trigger Block 3
    theta_b4: float = 0.50       # Spine-0 cumulative prob threshold to trigger Block 4
    gate_metric: str = "cum_prob"  # cum_prob | min_prob | geo_mean | always
    cal_tau: float = 0.65        # Selector calibration temperature
    spine_thresh: float = 0.20   # Tree spine reservation threshold
    tree_v: int = 64             # Tree verify width (32 or 64)
    fork_max_pos: int = 5        # Max fork depth k for Variant E 2-future branching
    fork_max_p1: float = 0.65    # Trigger 2-future fork when top-1 prob < this
    fork_min_p2: float = 0.18    # Trigger 2-future fork when top-2 prob >= this
    adaptive_suffix: bool = False  # Enable adaptive-length intra-file self-suffix graft
    persisting_l2_mb: int = 0    # Optional persisting L2 partition MB
    persisting_l2_target: str = "none"  # none | t4a_scratch | draft_conv | swa_kv
    telemetry_path: str = ""     # JSONL/JSON path for per-step diagnostics
    telemetry_run_id: str = ""   # Optional unique run ID stamped into each telemetry record
    diag_hidden_every: int = 20  # Compute ctx_hidden vs draft_hidden cosine every N steps
    capture_all_graphs: bool = False  # Pre-capture K=32,48,64 linear + V=32,64 tree for hot switching
    cfg_file: str = ""           # Optional JSON file polled on mtime for zero-restart mode switching

    @classmethod
    def from_env(cls) -> "CascadeConfig":
        return cls(
            mode=os.environ.get("MUSE_CASCADE_MODE", "telemetry_stock"),
            verify_mode=os.environ.get("MUSE_CASCADE_VERIFY", "linear"),
            max_blocks=int(os.environ.get("MUSE_CASCADE_MAX_BLOCKS", "2")),
            theta_b2=float(os.environ.get("MUSE_CASCADE_THETA_B2", "0.20")),
            theta_b3=float(os.environ.get("MUSE_CASCADE_THETA_B3", "0.35")),
            theta_b4=float(os.environ.get("MUSE_CASCADE_THETA_B4", "0.50")),
            gate_metric=os.environ.get("MUSE_CASCADE_GATE_METRIC", "cum_prob"),
            cal_tau=float(os.environ.get("MUSE_CASCADE_CAL_TAU", "0.65")),
            spine_thresh=float(os.environ.get("MUSE_CASCADE_SPINE_THRESH", "0.20")),
            tree_v=int(os.environ.get("MUSE_CASCADE_TREE_V", "64")),
            fork_max_pos=int(os.environ.get("MUSE_CASCADE_FORK_MAX_POS", "5")),
            fork_max_p1=float(os.environ.get("MUSE_CASCADE_FORK_MAX_P1", "0.65")),
            fork_min_p2=float(os.environ.get("MUSE_CASCADE_FORK_MIN_P2", "0.18")),
            adaptive_suffix=os.environ.get("MUSE_CASCADE_ADAPTIVE_SUFFIX", "0") == "1",
            persisting_l2_mb=int(os.environ.get("MUSE_PERSISTING_L2_MB", "0")),
            persisting_l2_target=os.environ.get("MUSE_PERSISTING_L2_TARGET", "none"),
            telemetry_path=os.environ.get("MUSE_CASCADE_TELEMETRY_PATH", ""),
            telemetry_run_id=os.environ.get("MUSE_CASCADE_TELEMETRY_RUN_ID", ""),
            diag_hidden_every=int(os.environ.get("MUSE_CASCADE_DIAG_HIDDEN_EVERY", "20")),
            capture_all_graphs=os.environ.get("MUSE_CASCADE_CAPTURE_ALL", "0") == "1",
            cfg_file=os.environ.get("MUSE_CASCADE_CFG_FILE", ""),
        )


def _spine_metrics_from_lattice(
    candidate_ids: torch.Tensor,  # [1, gamma, 16]
    scores: torch.Tensor,         # [1, gamma, 16, 16]
    tau: float = 0.65,
) -> Dict[str, Any]:
    """Walk greedy Spine-0 on CPU/GPU and return tokens, candidate indices, and confidence stats."""
    gamma = int(candidate_ids.shape[1])
    sc_cpu = scores[0].float().cpu()
    cand_cpu = candidate_ids[0].long().cpu()
    inv_tau = 1.0 / max(float(tau), 1e-4)

    tokens: List[int] = []
    cand_indices: List[int] = []
    step_probs: List[float] = []
    step_p2: List[float] = []
    step_tok2: List[int] = []
    step_entropies: List[float] = []

    prev_c = 0
    for e in range(gamma):
        row = sc_cpu[e, prev_c]
        probs = torch.softmax(row * inv_tau, dim=-1)
        top2_p, top2_c = torch.topk(probs, k=2)
        c1 = int(top2_c[0].item())
        c2 = int(top2_c[1].item())
        p1 = float(top2_p[0].item())
        p2 = float(top2_p[1].item())
        ent = float(-(probs * probs.clamp_min(1e-12).log()).sum().item())
        tokens.append(int(cand_cpu[e, c1].item()))
        cand_indices.append(c1)
        step_probs.append(p1)
        step_p2.append(p2)
        step_tok2.append(int(cand_cpu[e, c2].item()))
        step_entropies.append(ent)
        prev_c = c1

    log_cum = sum(math.log(max(p, 1e-12)) for p in step_probs)
    cum_prob = math.exp(log_cum)
    min_prob = min(step_probs) if step_probs else 0.0
    geo_mean = math.exp(log_cum / max(1, len(step_probs)))
    expected_len = 1.0
    running = 1.0
    for p in step_probs:
        running *= p
        expected_len += running

    return {
        "tokens": tokens,
        "cand_indices": cand_indices,
        "step_probs": step_probs,
        "step_p2": step_p2,
        "step_tok2": step_tok2,
        "step_entropies": step_entropies,
        "cum_prob": cum_prob,
        "min_prob": min_prob,
        "geo_mean": geo_mean,
        "expected_len": expected_len,
    }


def _passes_gate(metrics: Dict[str, Any], threshold: float, gate_metric: str) -> bool:
    if gate_metric == "always":
        return True
    if gate_metric == "min_prob":
        return metrics["min_prob"] >= threshold
    if gate_metric == "geo_mean":
        return metrics["geo_mean"] >= threshold
    return metrics["cum_prob"] >= threshold


class DFlashCascadeController:
    """Drives experimental DFlash-2.5 Cascade, Multi-Future Fork, and telemetry on DFlashWorkerV2."""

    def __init__(self, worker, cfg: CascadeConfig) -> None:
        self.worker = worker
        self.cfg = cfg
        self.device = worker.device
        self.block_size = int(worker.block_size)

        self.tree_builder: Optional[CascadeTreeBuilder] = None
        self.tree_graph_runner = None
        self.linear_graph_runners: Dict[int, Any] = {}
        self.kv_compactor = None
        self.l2_pin_mgr: Optional[PersistingL2PinManager] = None

        self._arange_max = torch.arange(128, dtype=torch.int64, device=self.device)
        self._draft_chain_buf = torch.zeros((1, 128), dtype=torch.int64, device=self.device)
        self._step_idx = 0
        self._records: List[Dict[str, Any]] = []
        self._last_cfg_mtime: float = -1.0
        self._last_draft_hidden_for_diag: Optional[torch.Tensor] = None
        self._last_block_tokens_for_diag: Optional[torch.Tensor] = None
        self._tree_builders_by_v: Dict[int, CascadeTreeBuilder] = {}
        self._tree_runners_by_v: Dict[int, Any] = {}

        # Preallocated CUDA events for low-overhead stage timing
        self._ev_start = torch.cuda.Event(enable_timing=True)
        self._ev_b1 = torch.cuda.Event(enable_timing=True)
        self._ev_b2 = torch.cuda.Event(enable_timing=True)
        self._ev_tree = torch.cuda.Event(enable_timing=True)
        self._ev_ver = torch.cuda.Event(enable_timing=True)
        self._ev_end = torch.cuda.Event(enable_timing=True)

        logger.info(
            "DFlashCascadeController initialized: mode=%s verify=%s max_blocks=%d "
            "gate=%s(%.2f/%.2f) V=%d persist_l2=%dMB(%s) telemetry=%s",
            cfg.mode,
            cfg.verify_mode,
            cfg.max_blocks,
            cfg.gate_metric,
            cfg.theta_b2,
            cfg.theta_b3,
            cfg.tree_v,
            cfg.persisting_l2_mb,
            cfg.persisting_l2_target,
            cfg.telemetry_path or "disabled",
        )

    def _maybe_reload_cfg(self) -> None:
        path = self.cfg.cfg_file
        if not path:
            return
        try:
            st = os.stat(path)
        except OSError:
            return
        if st.st_mtime == self._last_cfg_mtime:
            return
        self._flush_telemetry(force=True)
        try:
            with open(path, "r", encoding="utf-8") as f:
                upd = json.load(f)
            for k, v in upd.items():
                if hasattr(self.cfg, k):
                    setattr(self.cfg, k, v)
            self._last_cfg_mtime = st.st_mtime
            self._step_idx = 0
            # Rebind tree_builder & tree_graph_runner to active tree_v
            if self.cfg.tree_v in self._tree_builders_by_v:
                self.tree_builder = self._tree_builders_by_v[self.cfg.tree_v]
            if self.cfg.tree_v in self._tree_runners_by_v:
                self.tree_graph_runner = self._tree_runners_by_v[self.cfg.tree_v]
            logger.info(
                "DFlashCascadeController reloaded config: mode=%s verify=%s max_blocks=%d "
                "gate=%s(%.2f/%.2f) V=%d telemetry=%s",
                self.cfg.mode,
                self.cfg.verify_mode,
                self.cfg.max_blocks,
                self.cfg.gate_metric,
                self.cfg.theta_b2,
                self.cfg.theta_b3,
                self.cfg.tree_v,
                self.cfg.telemetry_path or "off",
            )
        except Exception as exc:
            logger.warning("Failed reloading cascade config %s: %s", path, exc)

    def init_cuda_graphs(self, capture_decode_cuda_graph: bool) -> None:
        self.block_size = int(self.worker.block_size)
        want_vs = [32, 64] if self.cfg.capture_all_graphs else (
            [self.cfg.tree_v]
            if (self.cfg.verify_mode in ("tree", "adaptive") or self.cfg.mode == "multi_future_fork")
            else []
        )
        for v in want_vs:
            self._tree_builders_by_v[v] = CascadeTreeBuilder(
                max_bs=1, verify_width=v, device=self.device
            )
        if self.cfg.tree_v in self._tree_builders_by_v:
            self.tree_builder = self._tree_builders_by_v[self.cfg.tree_v]

        if self.cfg.persisting_l2_mb > 0:
            self._init_persisting_l2()

        if not capture_decode_cuda_graph or (self.cfg.mode == "telemetry_stock" and not self.cfg.capture_all_graphs):
            return

        target_runner = self.worker.target_worker.model_runner
        primary_runner = target_runner.decode_cuda_graph_runner
        if primary_runner is None:
            return
        max_toks = int(getattr(primary_runner, "max_num_token", 0))

        # Capture bs=1 linear causal verify graphs for K=32, 48, 64 as needed
        if self.cfg.capture_all_graphs or self.cfg.verify_mode in ("linear", "adaptive"):
            if self.cfg.capture_all_graphs:
                want_ks = [32, 48, 64]
            else:
                want_ks = []
                if self.cfg.max_blocks >= 2:
                    want_ks.append(32)
                if self.cfg.max_blocks >= 3:
                    want_ks.append(48)
                if self.cfg.max_blocks >= 4:
                    want_ks.append(64)
            for k in sorted(set(want_ks)):
                if k == self.block_size:
                    continue
                if max_toks > 0 and k > max_toks:
                    logger.warning("CascadeLinearGraphRunner skipping K=%d > max_num_token=%d", k, max_toks)
                    continue
                try:
                    self.linear_graph_runners[k] = _build_cascade_linear_graph_runner(target_runner, k)
                except Exception as exc:
                    logger.warning("CascadeLinearGraphRunner K=%d capture failed: %s", k, exc)

        # Capture bs=1 tree verify graphs
        if want_vs:
            from sglang.srt.speculative.muse_tree_graph_runner import (
                MuseTreeDecodeCudaGraphRunner,
            )
            for v in want_vs:
                if max_toks > 0 and v > max_toks:
                    logger.warning("Cascade tree runner skipping V=%d > max_num_token=%d", v, max_toks)
                    continue
                try:
                    self._tree_runners_by_v[v] = MuseTreeDecodeCudaGraphRunner(
                        target_runner,
                        verify_width=v,
                        capture_bs=[1],
                    )
                except Exception as exc:
                    logger.warning("Cascade tree graph capture failed (V=%d): %s", v, exc)
            self.tree_graph_runner = self._tree_runners_by_v.get(self.cfg.tree_v)

    def _init_persisting_l2(self) -> None:
        try:
            self.l2_pin_mgr = PersistingL2PinManager(self.device)
            limit_bytes = self.cfg.persisting_l2_mb * 1024 * 1024
            err = self.l2_pin_mgr.set_limit_bytes(limit_bytes)
            logger.info(
                "PersistingL2PinManager: info=%s set_limit(%d MB) err=%d target=%s",
                self.l2_pin_mgr.info(),
                self.cfg.persisting_l2_mb,
                err,
                self.cfg.persisting_l2_target,
            )
            self._apply_persisting_l2_policy()
        except Exception as exc:
            logger.warning("PersistingL2PinManager init failed: %s", exc)
            self.l2_pin_mgr = None

    def _apply_persisting_l2_policy(self) -> None:
        if self.l2_pin_mgr is None or self.cfg.persisting_l2_mb <= 0:
            return
        tgt = self.cfg.persisting_l2_target
        budget = self.cfg.persisting_l2_mb * 1024 * 1024
        if tgt == "t4a_scratch":
            try:
                from sglang.srt.models import muse_sm120_t4a as t4a

                bufs = t4a._get_scratch(self.device)
                # Pin the 12 MB Split-K partials tensor (reused 52x per round)
                self.l2_pin_mgr.pin_tensor(bufs[-1], num_bytes=min(budget, bufs[-1].numel() * bufs[-1].element_size()))
            except Exception as exc:
                logger.warning("PersistingL2 t4a_scratch pin failed: %s", exc)
        elif tgt == "draft_conv":
            try:
                # Pin layer 0..N attention_conv / mlp_conv kernel_projection weights
                w = self.worker.draft_model.layers[0].attention_conv.kernel_projection.weight
                self.l2_pin_mgr.pin_tensor(w, num_bytes=min(budget, w.numel() * w.element_size()))
            except Exception as exc:
                logger.warning("PersistingL2 draft_conv pin failed: %s", exc)
        elif tgt == "swa_kv":
            try:
                pool = self.worker.target_worker.model_runner.token_to_kv_pool_allocator.get_kvcache()
                swa_pool = getattr(pool, "swa_kv_pool", pool)
                k0 = swa_pool.k_buffer[0]
                self.l2_pin_mgr.pin_tensor(k0, num_bytes=min(budget, k0.numel() * k0.element_size()))
            except Exception as exc:
                logger.warning("PersistingL2 swa_kv pin failed: %s", exc)

    def _ensure_kv_compactor(self):
        if self.kv_compactor is None:
            from sglang.srt.speculative.muse_kv_compact import TargetKVCompactor

            pool = self.worker.target_worker.model_runner.token_to_kv_pool_allocator.get_kvcache()
            self.kv_compactor = TargetKVCompactor(pool)
        return self.kv_compactor

    def _flush_telemetry(self, force: bool = False) -> None:
        path = self.cfg.telemetry_path
        if not path or not self._records:
            return
        try:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            is_new = not os.path.exists(path)
            with open(path, "a", encoding="utf-8") as f:
                for rec in self._records:
                    f.write(json.dumps(rec) + "\n")
            if is_new:
                try:
                    os.chmod(path, 0o666)
                except OSError:
                    pass
            self._records.clear()
        except Exception as exc:
            logger.warning("Telemetry flush failed: %s", exc)

    def _embed_block_ids(self, block_ids: torch.Tensor) -> torch.Tensor:
        from sglang.srt.speculative.dflash_worker_v2 import (
            _resolve_dflash_embedding_module,
            unwrap_lora_layer,
        )

        worker = self.worker
        if worker._full_embed_gpu is not None:
            noise_embedding = F.embedding(block_ids, worker._full_embed_gpu)
        else:
            target_model = worker.target_worker.model_runner.model
            embed_module = unwrap_lora_layer(
                _resolve_dflash_embedding_module(worker.draft_model, target_model)
            )
            noise_embedding = embed_module(block_ids)
        if worker._noise_embed_scale != 1.0:
            noise_embedding = noise_embedding * worker._noise_embed_scale
        return worker._condition_draft_embeds(
            noise_embedding.view(-1, noise_embedding.shape[-1])
        )

    def _run_draft_pass_bs1(
        self,
        *,
        batch,
        block_ids: torch.Tensor,          # [1, B]
        start_pos: torch.Tensor,          # [1] (starting RoPE position of block_ids[:, 0])
        kv_prefix_len: torch.Tensor,      # [1] (number of KV slots preceding write_start)
        kv_prefix_len_cpu: torch.Tensor,  # [1] CPU int64
        write_start: torch.Tensor,        # [1] (req_to_token offset where block K/V is written)
        allow_cuda_graph: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]:
        """Run one bs=1 DFlash-2 draft pass of arbitrary width B.

        Returns: (candidate_ids [1, B-1, 16], scores [1, B-1, 16, 16], draft_hidden [1, B, H], used_cg)
        """
        from sglang.kernels.ops.speculative.cache_locs import assign_extend_cache_locs_func
        from sglang.srt.model_executor.forward_batch_info import (
            ForwardBatch,
            enable_num_token_non_padded,
        )
        from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
        from sglang.srt.speculative.dflash_worker_v2 import (
            _selector_lattice,
            draft_tp_context,
        )
        from sglang.srt.speculative.draft_worker_common import make_draft_block_spec_info
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        worker = self.worker
        B = int(block_ids.shape[1])
        bs = 1
        positions_2d = start_pos[:, None].to(torch.int64) + self._arange_max[:B][None, :]
        positions = positions_2d.reshape(-1)
        input_embeds = self._embed_block_ids(block_ids)

        draft_out_cache_loc = assign_extend_cache_locs_func(
            req_pool_indices=batch.req_pool_indices,
            req_to_token=worker.model_runner.req_to_token_pool.req_to_token,
            start_offset=write_start,
            end_offset=write_start + B,
            batch_size=bs,
            draft_token_num=B,
            device=self.device,
        )
        iteration_ids = worker.target_worker.model_runner.runner_ids.plan(
            req_pool_indices=batch.req_pool_indices,
            seq_lens=kv_prefix_len,
            seq_lens_cpu=kv_prefix_len_cpu,
            write_virtual=draft_out_cache_loc,
            read_extent=B,
        )
        seq_lens_cpu_pass = (kv_prefix_len_cpu + B).to(dtype=torch.int64)
        draft_seq_lens_sum = int(seq_lens_cpu_pass.sum().item())

        use_cg = (
            allow_cuda_graph
            and B == int(worker.block_size)
            and bool(batch.can_run_decode_cuda_graph)
            and not worker.use_compact_draft_cache
        )
        spec_info = (
            worker._draft_block_spec_info
            if B == int(worker.block_size)
            else make_draft_block_spec_info(draft_token_num=B, device=self.device)
        )

        forward_batch = ForwardBatch(
            forward_mode=ForwardMode.TARGET_VERIFY,
            batch_size=bs,
            input_ids=block_ids.flatten(),
            req_pool_indices=batch.req_pool_indices,
            seq_lens=kv_prefix_len,
            out_cache_loc=draft_out_cache_loc,
            seq_lens_sum=draft_seq_lens_sum,
            seq_lens_cpu=seq_lens_cpu_pass,
            positions=positions,
            input_embeds=input_embeds,
            spec_algorithm=SpeculativeAlgorithm.DFLASH,
            spec_info=spec_info,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            num_token_non_padded=(
                torch.full((), B, dtype=torch.int32, device=self.device)
                if enable_num_token_non_padded()
                else None
            ),
            global_num_token_non_padded_cpu=B,
            can_run_decode_cuda_graph=use_cg,
        )
        draft_translator = worker.draft_model_runner.runner_ids
        iteration_ids.bind(forward_batch, draft_translator)
        if worker.draft_kv_ring is not None:
            ring_locs = worker.draft_kv_ring.block_locs(
                batch.req_pool_indices, positions, B
            )
            forward_batch.out_cache_loc = ring_locs
            forward_batch.out_cache_loc_virtual = None

        if worker._draft_sampler is not None and use_cg:
            worker._draft_sampler.prepare_step(bs=bs, sampling_info=batch.sampling_info)

        worker._join_aux()

        # Temporarily set conv block_size if B != worker.block_size
        orig_bs_model = int(worker.draft_model.block_size)
        if B != orig_bs_model:
            worker.draft_model.set_block_size(B)
        try:
            with torch.inference_mode(), draft_tp_context(worker.draft_parallel_layout):
                draft_out = worker.draft_model_runner.forward(forward_batch)
        finally:
            if B != orig_bs_model:
                worker.draft_model.set_block_size(orig_bs_model)

        draft_hidden = (
            draft_out.logits_output.hidden_states.view(1, B, -1)
            if draft_out.logits_output.hidden_states is not None
            else None
        )
        if (
            use_cg
            and worker._draft_sampler is not None
            and draft_out.can_run_graph
            and getattr(worker._draft_sampler, "scores_out", None) is not None
        ):
            if draft_hidden is None and getattr(worker._draft_sampler, "hidden_out", None) is not None:
                draft_hidden = worker._draft_sampler.hidden_out[:1].clone()
            elif draft_hidden is not None:
                draft_hidden = draft_hidden.clone()
            return (
                worker._draft_sampler.candidate_out[:1].clone(),
                worker._draft_sampler.scores_out[:1].clone(),
                draft_hidden,
                True,
            )

        assert draft_hidden is not None, "Eager DFlash draft forward returned hidden_states=None"
        with torch.inference_mode(), draft_tp_context(worker.draft_parallel_layout):
            worker.draft_model.lm_head = worker._sampling_lm_head
            candidate_ids, scores = _selector_lattice(
                worker.draft_model, draft_hidden, block_ids[:, 0]
            )
        return candidate_ids, scores, draft_hidden, bool(draft_out.can_run_graph)

    def _write_synthetic_draft_kv(
        self,
        *,
        batch,
        ctx_hidden: torch.Tensor,      # [N, H] already in draft hidden space (skip fc!)
        positions: torch.Tensor,       # [N]
        write_start: torch.Tensor,     # [1]
        write_start_cpu: torch.Tensor, # [1] CPU int64
    ) -> None:
        """Project [N, H] vectors into all 5 draft layers' KV cache at [write_start .. write_start+N-1]."""
        from sglang.kernels.ops.speculative.cache_locs import assign_extend_cache_locs_func
        from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
        from sglang.srt.speculative.dflash_worker_v2 import draft_tp_context

        worker = self.worker
        N = int(ctx_hidden.shape[0])
        virt_loc = assign_extend_cache_locs_func(
            req_pool_indices=batch.req_pool_indices,
            req_to_token=worker.model_runner.req_to_token_pool.req_to_token,
            start_offset=write_start,
            end_offset=write_start + N,
            batch_size=1,
            draft_token_num=N,
            device=self.device,
        )
        if worker.draft_kv_ring is not None:
            req_of_tok = batch.req_pool_indices[:1].to(torch.int64).expand(N)
            cache_loc = worker.draft_kv_ring.locs(req_of_tok, positions)
            swa_loc = None
        else:
            iter_ids = worker.target_worker.model_runner.runner_ids.plan(
                req_pool_indices=batch.req_pool_indices,
                seq_lens=write_start,
                seq_lens_cpu=write_start_cpu,
                write_virtual=virt_loc,
                read_extent=N,
            )
            cache_loc = worker._draft_write_ids(iter_ids)
            swa_loc = worker._draft_write_ids(iter_ids, IdSpaceKind.SLIDING_WINDOW)

        with torch.inference_mode(), draft_tp_context(worker.draft_parallel_layout):
            normed = worker.draft_model.hidden_norm(
                ctx_hidden.to(worker.draft_model.hidden_norm.weight.dtype)
            )
            worker._append_target_hidden_sequential(
                ctx_hidden=normed,
                ctx_positions=positions,
                ctx_cache_loc=cache_loc,
                ctx_swa_cache_loc=swa_loc,
            )

    def _run_two_future_draft_pass(
        self,
        *,
        batch,
        prefix_lens: torch.Tensor,
        prefix_lens_cpu: torch.Tensor,
        shared_prefix_tokens: Sequence[int],  # [anchor, d_1..d_{k-1}]
        tok_a: int,
        tok_b: int,
        block_len: int = 16,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run two branch-conditioned draft trajectories (A and B) at positions [P .. P+block_len-1].

        Each trajectory feeds [anchor, d_1..d_{k-1}, tok_{a|b}, MASK...] (length `block_len`)
        attending to [0..P-1] target KV + its own tokens bidirectionally across all 5 draft layers.
        Returns (cands_a, scores_a, cands_b, scores_b) sliced to the remaining slots after tok_{a|b}.
        """
        mask_id = int(self.worker._mask_token_id)
        k = len(shared_prefix_tokens)  # index of fork token inside [0..block_len-1]
        rem_masks = block_len - k - 1
        assert rem_masks >= 1

        ids_a = list(shared_prefix_tokens) + [int(tok_a)] + [mask_id] * rem_masks
        ids_b = list(shared_prefix_tokens) + [int(tok_b)] + [mask_id] * rem_masks
        t_a = torch.tensor([ids_a], dtype=torch.int64, device=self.device)
        t_b = torch.tensor([ids_b], dtype=torch.int64, device=self.device)

        # Note: both write temporarily to [P..P+block_len-1] (overwritten sequentially; target verify
        # later overwrites [P..P+accept_len-1] with exact target KV!).
        # We compute scores anchored at fork token (position k -> draft slots k+1..block_len-1).
        _, _, h_a, _ = self._run_draft_pass_bs1(
            batch=batch,
            block_ids=t_a,
            start_pos=prefix_lens,
            kv_prefix_len=prefix_lens,
            kv_prefix_len_cpu=prefix_lens_cpu,
            write_start=prefix_lens,
            allow_cuda_graph=True,
        )
        _, _, h_b, _ = self._run_draft_pass_bs1(
            batch=batch,
            block_ids=t_b,
            start_pos=prefix_lens,
            kv_prefix_len=prefix_lens,
            kv_prefix_len_cpu=prefix_lens_cpu,
            write_start=prefix_lens,
            allow_cuda_graph=True,
        )

        from sglang.srt.speculative.dflash_worker_v2 import (
            _selector_lattice,
            draft_tp_context,
        )

        # Slice hidden states starting at fork position k: [1, block_len - k, H]
        # Row 0 of the slice is fork token position k; rows 1.. are masked future slots!
        worker = self.worker
        with torch.inference_mode(), draft_tp_context(worker.draft_parallel_layout):
            worker.draft_model.lm_head = worker._sampling_lm_head
            anc_a = torch.tensor([int(tok_a)], dtype=torch.int64, device=self.device)
            anc_b = torch.tensor([int(tok_b)], dtype=torch.int64, device=self.device)
            cands_a, scores_a = _selector_lattice(worker.draft_model, h_a[:, k:, :].contiguous(), anc_a)
            cands_b, scores_b = _selector_lattice(worker.draft_model, h_b[:, k:, :].contiguous(), anc_b)
        return cands_a[0], scores_a[0], cands_b[0], scores_b[0]

    def _compute_hidden_diagnostics(
        self,
        *,
        target_hidden_accepted: torch.Tensor,  # [acc_len, 5*H]
        draft_hidden_b1: Optional[torch.Tensor],  # [1, B, H]
        block_tokens_b1: Optional[torch.Tensor],  # [1, B]
    ) -> Optional[Dict[str, float]]:
        """Measure cosine similarity between target ctx_hidden, draft_hidden, and embed(tokens)."""
        if draft_hidden_b1 is None or block_tokens_b1 is None:
            return None
        n = min(int(target_hidden_accepted.shape[0]), int(draft_hidden_b1.shape[1]))
        if n < 2:
            return None
        from sglang.srt.speculative.dflash_worker_v2 import draft_tp_context

        with torch.inference_mode(), draft_tp_context(self.worker.draft_parallel_layout):
            ctx_h = self.worker.draft_model.project_target_hidden(
                target_hidden_accepted[:n]
            ).float()
            dh = self.worker.draft_model.hidden_norm(
                draft_hidden_b1[0, :n].to(self.worker.draft_model.hidden_norm.weight.dtype)
            ).float()
            emb = self._embed_block_ids(block_tokens_b1[:, :n])
            emb_n = self.worker.draft_model.hidden_norm(
                emb.to(self.worker.draft_model.hidden_norm.weight.dtype)
            ).float()
            cos_dh = float(F.cosine_similarity(ctx_h, dh, dim=-1).mean().item())
            cos_emb = float(F.cosine_similarity(ctx_h, emb_n, dim=-1).mean().item())
            cos_dh_raw = float(
                F.cosine_similarity(ctx_h, draft_hidden_b1[0, :n].float(), dim=-1).mean().item()
            )
            norm_ctx = float(ctx_h.norm(dim=-1).mean().item())
            norm_dh = float(draft_hidden_b1[0, :n].float().norm(dim=-1).mean().item())
            norm_emb = float(emb.float().norm(dim=-1).mean().item())
        return {
            "cos_ctx_vs_draft_hidden_normed": round(cos_dh, 5),
            "cos_ctx_vs_draft_hidden_raw": round(cos_dh_raw, 5),
            "cos_ctx_vs_embed_normed": round(cos_emb, 5),
            "norm_ctx": round(norm_ctx, 3),
            "norm_draft_hidden": round(norm_dh, 3),
            "norm_embed": round(norm_emb, 3),
        }

    def _materialize_draft_kv_generic(
        self,
        *,
        batch,
        verify_iteration_ids,
        hidden_all: torch.Tensor,
        accept_index: Optional[torch.Tensor],
        accept_lens: torch.Tensor,
        prefix_lens: torch.Tensor,
        verify_width: int,
        commit_width: int,
    ) -> None:
        from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind

        worker = self.worker
        bs = 1
        hidden_all_3d = hidden_all.view(bs, verify_width, -1)
        if accept_index is not None:
            safe_idx = accept_index[:, :commit_width].clamp(min=0).reshape(-1)
            gathered_hidden = hidden_all[safe_idx]
        else:
            gathered_hidden = hidden_all_3d[:, :commit_width, :].reshape(-1, hidden_all_3d.shape[-1])

        positions_1d = (
            prefix_lens[:, None].to(torch.int64) + self._arange_max[:commit_width][None, :]
        ).reshape(-1)

        if worker.draft_kv_ring is not None:
            if commit_width == int(worker.block_size):
                ring_locs = worker.draft_kv_ring.block_locs(
                    batch.req_pool_indices, positions_1d, commit_width
                )
            else:
                req_of_tok = batch.req_pool_indices[:1].to(torch.int64).expand(commit_width)
                ring_locs = worker.draft_kv_ring.locs(req_of_tok, positions_1d)
            cache_loc_1d = ring_locs
            cache_loc_2d = ring_locs.view(1, commit_width)
            swa_loc_1d = None
        else:
            full_write = worker._draft_write_ids(verify_iteration_ids).view(1, verify_width)
            cache_loc_2d = full_write[:, :commit_width].contiguous()
            cache_loc_1d = cache_loc_2d.reshape(-1)
            raw_swa = worker._draft_write_ids(verify_iteration_ids, IdSpaceKind.SLIDING_WINDOW)
            swa_loc_1d = (
                raw_swa.view(1, verify_width)[:, :commit_width].contiguous().reshape(-1)
                if raw_swa is not None
                else None
            )

        worker._append_target_hidden_decode(
            target_hidden=gathered_hidden,
            cache_loc=cache_loc_1d,
            cache_loc_2d=cache_loc_2d,
            positions=positions_1d,
            commit_lens=accept_lens,
            swa_cache_loc=swa_loc_1d,
        )

    def _verify_linear_bs1(
        self,
        *,
        batch,
        draft_input,
        prefix_lens: torch.Tensor,
        prefix_lens_cpu: torch.Tensor,
        chain_tokens: List[int],
        verify_k: int,
        on_publish,
        diag_draft_hidden: Optional[torch.Tensor] = None,
    ):
        from sglang.kernels.ops.speculative.cache_locs import assign_extend_cache_locs_func
        from sglang.kernels.ops.speculative.dflash import (
            compute_dflash_correct_drafts_and_bonus,
        )
        from sglang.srt.managers.utils import GenerationBatchResult
        from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
        from sglang.srt.sampling.verify_accept import BlockAccept
        from sglang.srt.sampling.verify_rows import VerifyRows
        from sglang.srt.speculative.dflash_info import DFlashVerifyInput
        from sglang.srt.speculative.dflash_utils import (
            block_accept_tokens,
            compute_dflash_sampling_correct_drafts_and_bonus,
            is_dflash_sampling_verify_available,
        )

        worker = self.worker
        K = int(verify_k)
        # Pad chain to K (token 0 is always anchor!)
        padded = list(chain_tokens[:K])
        if len(padded) < K:
            padded.extend([0] * (K - len(padded)))
        self._draft_chain_buf[0, :K].copy_(
            torch.as_tensor(padded, dtype=torch.int64, device=self.device)
        )
        draft_tokens = self._draft_chain_buf[:, :K]
        positions_2d = prefix_lens[:, None].to(torch.int64) + self._arange_max[:K][None, :]
        positions = positions_2d.reshape(-1)

        verify_out_cache_loc = assign_extend_cache_locs_func(
            req_pool_indices=batch.req_pool_indices,
            req_to_token=worker.model_runner.req_to_token_pool.req_to_token,
            start_offset=prefix_lens,
            end_offset=prefix_lens + K,
            batch_size=1,
            draft_token_num=K,
            device=self.device,
        )
        iteration_ids = worker.target_worker.model_runner.runner_ids.plan(
            req_pool_indices=batch.req_pool_indices,
            seq_lens=prefix_lens,
            seq_lens_cpu=prefix_lens_cpu,
            write_virtual=verify_out_cache_loc,
            read_extent=K,
        )
        verify = worker.target_worker.model_runner.sampling_pipeline.bind_verify(
            batch, VerifyRows.block(draft_tokens, positions=positions_2d)
        )
        verify_input = DFlashVerifyInput(
            draft_token=draft_tokens.reshape(-1),
            positions=positions,
            draft_token_num=K,
            custom_mask=None,
            capture_hidden_mode=CaptureHiddenMode.FULL,
            iteration_ids=iteration_ids,
        )
        batch.out_cache_loc = verify_out_cache_loc

        seq_lens_cpu_backup = batch.seq_lens_cpu
        seq_lens_sum_backup = batch.seq_lens_sum
        target_runner = worker.target_worker.model_runner
        orig_graph_runner = target_runner.decode_cuda_graph_runner
        linear_runner = self.linear_graph_runners.get(K)
        verify_host_seq_lens = prefix_lens_cpu + K
        batch.seq_lens_cpu = verify_host_seq_lens
        batch.seq_lens_sum = int(verify_host_seq_lens.sum().item())
        try:
            if linear_runner is not None:
                target_runner.decode_cuda_graph_runner = linear_runner
            verify_forward_batch, _ = verify_input.prepare_for_verify(
                batch, worker.target_worker, defer_metadata_init=False
            )
            verify_forward_batch.mark_forward_metadata_ready()
            target_out = worker.target_worker.forward_batch_generation(
                batch=None,
                forward_batch=verify_forward_batch,
                is_verify=True,
            )
        finally:
            target_runner.decode_cuda_graph_runner = orig_graph_runner
            batch.seq_lens_cpu = seq_lens_cpu_backup
            batch.seq_lens_sum = seq_lens_sum_backup
            batch.forward_mode = ForwardMode.DECODE

        self._ev_ver.record()

        logits_output = target_out.logits_output
        target_lp = worker._target_logits_processor
        if (
            target_lp is not None
            and logits_output.next_token_logits_layout is not None
            and logits_output.next_token_logits_layout.kind == "vocab"
        ):
            target_lp.materialize_deferred_logits(logits_output)

        logits, sampling_info = verify.adjust(
            logits_output,
            host_tree=None,
            barrier=worker.target_worker.sampling_barrier,
        )
        if not sampling_info.facts.all_greedy and is_dflash_sampling_verify_available():
            num_correct_drafts, bonus_tokens = (
                compute_dflash_sampling_correct_drafts_and_bonus(
                    candidates=draft_tokens,
                    next_token_logits=logits,
                    sampling_info=sampling_info,
                    max_top_k=draft_input.max_top_k,
                    uniform_top_k_value=draft_input.uniform_top_k_value,
                )
            )
        else:
            target_predict = torch.argmax(logits, dim=-1).view(1, K)
            num_correct_drafts, bonus_tokens = compute_dflash_correct_drafts_and_bonus(
                candidates=draft_tokens,
                target_predict=target_predict,
            )

        accept_tokens, accept_lens = block_accept_tokens(
            draft_tokens, num_correct_drafts, bonus_tokens
        )
        new_seq_lens = prefix_lens + accept_lens.to(prefix_lens.dtype)
        block_accept = verify.commit(
            BlockAccept(
                num_correct_drafts=num_correct_drafts,
                bonus_tokens=bonus_tokens,
                accept_lens=accept_lens,
                tokens=accept_tokens,
                cap_trim_lens=None,
                new_seq_lens=new_seq_lens,
            ),
            logits_output=logits_output,
        )
        accept_tokens = block_accept.tokens
        accept_lens = block_accept.accept_lens
        bonus_tokens = block_accept.bonus_tokens
        new_seq_lens = block_accept.new_seq_lens

        if worker._muse_hybrid is not None:
            worker._muse_hybrid.stage_decode_before_publish(
                batch, accept_tokens, accept_lens, bonus_tokens, ["cascade_linear"], [0]
            )
        if on_publish is not None:
            on_publish(new_seq_lens)

        hidden_all, _ = worker._split_target_hidden(logits_output.hidden_states)
        hidden_diag = None
        if (
            self.cfg.telemetry_path
            and self.cfg.diag_hidden_every > 0
            and (self._step_idx % self.cfg.diag_hidden_every == 0)
            and diag_draft_hidden is not None
        ):
            acc_n = int(accept_lens[0].item())
            hidden_diag = self._compute_hidden_diagnostics(
                target_hidden_accepted=hidden_all[:acc_n],
                draft_hidden_b1=diag_draft_hidden,
                block_tokens_b1=draft_tokens[:, : int(diag_draft_hidden.shape[1])],
            )

        self._materialize_draft_kv_generic(
            batch=batch,
            verify_iteration_ids=iteration_ids,
            hidden_all=hidden_all,
            accept_index=None,
            accept_lens=accept_lens,
            prefix_lens=prefix_lens,
            verify_width=K,
            commit_width=K,
        )
        logits_output.hidden_states = None
        self._ev_end.record()

        next_draft_input = worker._make_next_draft_input_decode(
            bonus_tokens=bonus_tokens,
            new_seq_lens=new_seq_lens,
        )
        res = GenerationBatchResult(
            logits_output=logits_output,
            next_token_ids=accept_tokens.reshape(-1),
            accept_lens=accept_lens,
            can_run_cuda_graph=target_out.can_run_cuda_graph,
            next_draft_input=next_draft_input,
            side_stream_done=worker._aux_done if worker._aux_pending else None,
            speculative_num_draft_tokens=K,
            speculative_output_stride=K,
            new_seq_lens=new_seq_lens,
        )
        return res, int(accept_lens[0].item()), bool(target_out.can_run_cuda_graph), hidden_diag

    def _verify_tree_bs1(
        self,
        *,
        batch,
        draft_input,
        prefix_lens: torch.Tensor,
        prefix_lens_cpu: torch.Tensor,
        tree_tensors: Tuple[torch.Tensor, ...],
        max_tree_depth: int,
        on_publish,
        diag_draft_hidden: Optional[torch.Tensor] = None,
    ):
        from sglang.kernels.ops.speculative.cache_locs import assign_extend_cache_locs_func
        from sglang.srt.kernel_plugins.nvidia.speculative_runtime import (
            STOCK_SPECULATIVE_RUNTIME_HOOKS,
        )
        from sglang.srt.managers.utils import GenerationBatchResult
        from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
        from sglang.srt.sampling.verify_rows import VerifyRows
        from sglang.srt.speculative.eagle_info import EagleVerifyInput
        from sglang.srt.speculative.eagle_utils import eagle_prepare_for_verify
        from sglang.srt.speculative.eagle_worker_common import accept_draft_tree

        worker = self.worker
        V = self.cfg.tree_v
        (
            verify_input_ids,
            verify_positions,
            retrieve_index,
            retrieve_next_token,
            retrieve_next_sibling,
            custom_mask,
        ) = tree_tensors
        prefix_lens_sum = int(prefix_lens_cpu.sum().item())

        verify_out_cache_loc = assign_extend_cache_locs_func(
            req_pool_indices=batch.req_pool_indices,
            req_to_token=worker.model_runner.req_to_token_pool.req_to_token,
            start_offset=prefix_lens,
            end_offset=prefix_lens + V,
            batch_size=1,
            draft_token_num=V,
            device=self.device,
        )
        verify_iteration_ids = worker.target_worker.model_runner.runner_ids.plan(
            req_pool_indices=batch.req_pool_indices,
            seq_lens=prefix_lens,
            seq_lens_cpu=prefix_lens_cpu,
            write_virtual=verify_out_cache_loc,
            read_extent=V,
        )
        eagle_verify_input = EagleVerifyInput(
            draft_token=verify_input_ids,
            custom_mask=custom_mask,
            positions=verify_positions,
            retrieve_index=retrieve_index,
            retrieve_next_token=retrieve_next_token,
            retrieve_next_sibling=retrieve_next_sibling,
            retrieve_cum_len=None,
            spec_steps=max_tree_depth - 1,
            topk=-1,
            draft_token_num=V,
            capture_hidden_mode=CaptureHiddenMode.FULL,
            seq_lens_sum=prefix_lens_sum,
            seq_lens_cpu=prefix_lens_cpu,
            prepared_out_cache_loc=verify_out_cache_loc,
            iteration_ids=verify_iteration_ids,
        )
        verify = worker.target_worker.model_runner.sampling_pipeline.bind_verify(
            batch, VerifyRows.tree(eagle_verify_input, full_mask=True)
        )

        seq_lens_cpu_backup = batch.seq_lens_cpu
        seq_lens_sum_backup = batch.seq_lens_sum
        spec_info_backup = batch.spec_info
        target_runner = worker.target_worker.model_runner
        orig_graph_runner = target_runner.decode_cuda_graph_runner
        try:
            batch.seq_lens_cpu = prefix_lens_cpu
            batch.seq_lens_sum = prefix_lens_sum
            batch.spec_info = eagle_verify_input
            if self.tree_graph_runner is not None:
                target_runner.decode_cuda_graph_runner = self.tree_graph_runner
            verify_forward_batch, _ = eagle_prepare_for_verify(
                eagle_verify_input,
                worker.model_runner.req_to_token_pool,
                batch,
                worker.target_worker,
            )
            target_out = worker.target_worker.forward_batch_generation(
                batch=None,
                forward_batch=verify_forward_batch,
                is_verify=True,
            )
        finally:
            target_runner.decode_cuda_graph_runner = orig_graph_runner
            batch.seq_lens_cpu = seq_lens_cpu_backup
            batch.seq_lens_sum = seq_lens_sum_backup
            batch.spec_info = spec_info_backup
            batch.forward_mode = ForwardMode.DECODE

        self._ev_ver.record()

        logits_output = target_out.logits_output
        target_lp = worker._target_logits_processor
        if (
            target_lp is not None
            and logits_output.next_token_logits_layout is not None
            and logits_output.next_token_logits_layout.kind == "vocab"
        ):
            target_lp.materialize_deferred_logits(logits_output)

        logits, sampling_info = verify.adjust(
            logits_output,
            host_tree=None,
            barrier=worker.target_worker.sampling_barrier,
        )
        accept = accept_draft_tree(
            batch,
            logits,
            sampling_info,
            watermark=False,
            verify_input=eagle_verify_input,
            logits_output=logits_output,
            speculative_runtime_hooks=STOCK_SPECULATIVE_RUNTIME_HOOKS,
        )
        accept = verify.commit(accept, logits_output=logits_output)
        predict, accept_lens, accept_index = (
            accept.tokens,
            accept.accept_lens,
            accept.accept_index,
        )
        out_tokens_2d = predict[accept_index.clamp(min=0)].to(torch.int64)
        last_col = (accept_lens - 1).clamp(min=0).to(torch.int64)
        bonus_tokens = out_tokens_2d[torch.arange(1, device=self.device), last_col]
        new_seq_lens = prefix_lens + accept_lens.to(prefix_lens.dtype)

        self._ensure_kv_compactor().compact(
            out_cache_loc=verify_out_cache_loc,
            accept_index=accept_index,
            accept_lens=accept_lens,
            verify_width=V,
            is_linear_chain=False,
        )

        if worker._muse_hybrid is not None:
            worker._muse_hybrid.stage_decode_before_publish(
                batch, out_tokens_2d, accept_lens, bonus_tokens, ["cascade_tree"], [0]
            )
        if on_publish is not None:
            on_publish(new_seq_lens)

        hidden_all, _ = worker._split_target_hidden(logits_output.hidden_states)
        self._materialize_draft_kv_generic(
            batch=batch,
            verify_iteration_ids=verify_iteration_ids,
            hidden_all=hidden_all,
            accept_index=accept_index,
            accept_lens=accept_lens,
            prefix_lens=prefix_lens,
            verify_width=V,
            commit_width=max_tree_depth,
        )
        logits_output.hidden_states = None
        self._ev_end.record()

        next_draft_input = worker._make_next_draft_input_decode(
            bonus_tokens=bonus_tokens,
            new_seq_lens=new_seq_lens,
        )
        res = GenerationBatchResult(
            logits_output=logits_output,
            next_token_ids=out_tokens_2d.reshape(-1),
            accept_lens=accept_lens,
            can_run_cuda_graph=target_out.can_run_cuda_graph,
            next_draft_input=next_draft_input,
            side_stream_done=worker._aux_done if worker._aux_pending else None,
            speculative_num_draft_tokens=V,
            speculative_output_stride=int(out_tokens_2d.shape[1]),
            new_seq_lens=new_seq_lens,
        )
        return res, int(accept_lens[0].item()), bool(target_out.can_run_cuda_graph), None

    def try_cascade_decode(self, batch, draft_input, on_publish):
        """Intercept bs==1 decode step for frontier Cascade / Multi-Future / Telemetry."""
        worker = self.worker
        bs = len(batch.seq_lens)
        if (
            bs != 1
            or batch.sampling_info.facts.watermark
            or batch.return_logprob
            or worker._verify_planner is not None
            or worker._need_mamba_verify_commit
            or batch.hisparse_coordinator is not None
        ):
            return None

        self._maybe_reload_cfg()
        want_telemetry = bool(self.cfg.telemetry_path)
        t_wall0 = time.perf_counter() if want_telemetry else 0.0
        if want_telemetry:
            self._ev_start.record()

        prefix_lens = batch.seq_lens
        if batch.seq_lens_cpu is not None:
            prefix_lens_cpu = batch.seq_lens_cpu[:1].to(torch.int64)
        else:
            prefix_lens_cpu = prefix_lens[:1].to("cpu", dtype=torch.int64)

        anchor_id = int(draft_input.bonus_tokens[0].item())
        mask_id = int(worker._mask_token_id)
        B = int(worker.block_size)
        gamma = B - 1

        # --- Pass 1: Standard DFlash-2 draft block [anchor, MASK*(B-1)] ---
        block_ids_1 = torch.full((1, B), mask_id, dtype=torch.int64, device=self.device)
        block_ids_1[0, 0] = anchor_id
        cands_1, scores_1, hidden_1, cg_b1 = self._run_draft_pass_bs1(
            batch=batch,
            block_ids=block_ids_1,
            start_pos=prefix_lens,
            kv_prefix_len=prefix_lens,
            kv_prefix_len_cpu=prefix_lens_cpu,
            write_start=prefix_lens,
            allow_cuda_graph=True,
        )
        self._ev_b1.record()

        m1 = _spine_metrics_from_lattice(cands_1, scores_1, tau=self.cfg.cal_tau)
        spine_tokens = [anchor_id] + list(m1["tokens"])
        block_cands = [cands_1]
        block_scores = [scores_1]
        link_cands: List[int] = []
        blocks_run = 1
        step_mode = self.cfg.mode
        cg_b2 = False
        b2_metrics: Optional[Dict[str, Any]] = None
        fork_triggered = False
        fork_pos = -1

        # --- Mode Dispatch ---
        mode = self.cfg.mode
        if mode == "telemetry_stock":
            # Pure linear verification of single block B (16, 20, 24, 32)
            self._ev_b2.record()
            self._ev_tree.record()
            res, acc_len, ver_cg, hdiag = self._verify_linear_bs1(
                batch=batch,
                draft_input=draft_input,
                prefix_lens=prefix_lens,
                prefix_lens_cpu=prefix_lens_cpu,
                chain_tokens=spine_tokens,
                verify_k=B,
                on_publish=on_publish,
                diag_draft_hidden=hidden_1,
            )
        elif mode == "adaptive_skip_tree":
            # Zero-extra-draft-pass confidence-gated Skip-Tree:
            # High-confidence Block 1 -> fast zero-mask linear K=B (saves tree/packbits/M=64 cost)
            # Uncertain Block 1 -> V=32/64 CandidateSelector Tree (rescues early rejections!)
            self._ev_b2.record()
            if _passes_gate(m1, self.cfg.theta_b2, self.cfg.gate_metric) or self.tree_builder is None:
                step_mode = "skip_tree_linear"
                self._ev_tree.record()
                res, acc_len, ver_cg, hdiag = self._verify_linear_bs1(
                    batch=batch,
                    draft_input=draft_input,
                    prefix_lens=prefix_lens,
                    prefix_lens_cpu=prefix_lens_cpu,
                    chain_tokens=spine_tokens,
                    verify_k=B,
                    on_publish=on_publish,
                    diag_draft_hidden=hidden_1,
                )
            else:
                step_mode = f"skip_tree_v{self.cfg.tree_v}"
                tree_tensors = self.tree_builder.build_from_lattice(
                    anchor_ids=draft_input.bonus_tokens[:1],
                    prefix_lens=prefix_lens,
                    prefix_lens_cpu=prefix_lens_cpu.tolist(),
                    candidate_ids=cands_1,
                    scores=scores_1,
                    suffix_chains=[[]],
                    taus=[self.cfg.cal_tau],
                    spine_thresholds=[self.cfg.spine_thresh],
                )
                self._ev_tree.record()
                res, acc_len, ver_cg, hdiag = self._verify_tree_bs1(
                    batch=batch,
                    draft_input=draft_input,
                    prefix_lens=prefix_lens,
                    prefix_lens_cpu=prefix_lens_cpu,
                    tree_tensors=tree_tensors,
                    max_tree_depth=B,
                    on_publish=on_publish,
                    diag_draft_hidden=hidden_1,
                )
        else:
            # Check Cascade Depth trigger (Block 2..max_blocks)
            should_cascade = (
                mode.startswith("cascade_") or mode == "multi_future_fork"
            ) and self.cfg.max_blocks >= 2 and _passes_gate(
                m1, self.cfg.theta_b2, self.cfg.gate_metric
            )

            if should_cascade:
                step_mode = f"{mode}_b2"
                cur_prev_metrics = m1
                cur_prev_hidden = hidden_1
                cur_prev_tokens = [anchor_id] + list(m1["tokens"])  # len B
                thresholds = [self.cfg.theta_b2, self.cfg.theta_b3, self.cfg.theta_b4]

                for blk_idx in range(1, self.cfg.max_blocks):
                    if blk_idx > 1 and not _passes_gate(
                        cur_prev_metrics,
                        thresholds[min(blk_idx - 1, len(thresholds) - 1)],
                        self.cfg.gate_metric,
                    ):
                        break
                    prev_offset = blk_idx * gamma  # 15, 30, 45
                    next_anchor = cur_prev_metrics["tokens"][-1]
                    last_cand_idx = cur_prev_metrics["cand_indices"][-1]

                    if mode == "cascade_denoised_joint" and blk_idx == 1:
                        # Variant B: 32-token semi-denoised joint window [anchor, d_1..15, MASK*16]
                        joint_B = 32
                        joint_ids = torch.full((1, joint_B), mask_id, dtype=torch.int64, device=self.device)
                        joint_ids[0, :B] = torch.as_tensor(cur_prev_tokens, dtype=torch.int64, device=self.device)
                        c_j, s_j, h_j, cg_b2 = self._run_draft_pass_bs1(
                            batch=batch,
                            block_ids=joint_ids,
                            start_pos=prefix_lens,
                            kv_prefix_len=prefix_lens,
                            kv_prefix_len_cpu=prefix_lens_cpu,
                            write_start=prefix_lens,
                            allow_cuda_graph=False,
                        )
                        # Extract Block 2 slots (positions 16..31 -> draft slots 15..30 anchored at d_15!)
                        from sglang.srt.speculative.dflash_worker_v2 import (
                            _selector_lattice,
                            draft_tp_context,
                        )

                        with torch.inference_mode(), draft_tp_context(worker.draft_parallel_layout):
                            worker.draft_model.lm_head = worker._sampling_lm_head
                            anc_t = torch.tensor([next_anchor], dtype=torch.int64, device=self.device)
                            c_next, s_next = _selector_lattice(
                                worker.draft_model, h_j[:, gamma:, :].contiguous(), anc_t
                            )
                        h_next = h_j[:, gamma:, :]
                    else:
                        # Variants A / C1 / C2 / D: run captured B=16 pass on [next_anchor, MASK*15]
                        if mode == "cascade_embed_kv":
                            # Variant C1: overwrite [P+off-gamma .. P+off-1] draft KV with embed(tokens)
                            prev_start = prefix_lens + (prev_offset - gamma)
                            prev_start_cpu = prefix_lens_cpu + (prev_offset - gamma)
                            prev_pos = prev_start[:, None].to(torch.int64) + self._arange_max[:gamma][None, :]
                            prev_tok_t = torch.tensor(
                                [cur_prev_tokens[:gamma]], dtype=torch.int64, device=self.device
                            )
                            emb_vec = self._embed_block_ids(prev_tok_t)
                            self._write_synthetic_draft_kv(
                                batch=batch,
                                ctx_hidden=emb_vec,
                                positions=prev_pos.reshape(-1),
                                write_start=prev_start,
                                write_start_cpu=prev_start_cpu,
                            )
                        elif mode == "cascade_hidden_kv":
                            # Variant C2: overwrite [P+off-gamma .. P+off-1] draft KV with draft_hidden
                            prev_start = prefix_lens + (prev_offset - gamma)
                            prev_start_cpu = prefix_lens_cpu + (prev_offset - gamma)
                            prev_pos = prev_start[:, None].to(torch.int64) + self._arange_max[:gamma][None, :]
                            self._write_synthetic_draft_kv(
                                batch=batch,
                                ctx_hidden=cur_prev_hidden[0, :gamma].contiguous(),
                                positions=prev_pos.reshape(-1),
                                write_start=prev_start,
                                write_start_cpu=prev_start_cpu,
                            )

                        blk_ids = torch.full((1, B), mask_id, dtype=torch.int64, device=self.device)
                        blk_ids[0, 0] = next_anchor
                        if mode == "cascade_target_kv_only":
                            # Variant D: attend ONLY to [0..P-1] target KV; write temp KV at P..P+B-1
                            c_next, s_next, h_next, cg_b2 = self._run_draft_pass_bs1(
                                batch=batch,
                                block_ids=blk_ids,
                                start_pos=prefix_lens + prev_offset,
                                kv_prefix_len=prefix_lens,
                                kv_prefix_len_cpu=prefix_lens_cpu,
                                write_start=prefix_lens,
                                allow_cuda_graph=True,
                            )
                        else:
                            # Variants A / C1 / C2 / E: attend to [0..P+prev_offset-1]
                            c_next, s_next, h_next, cg_b2 = self._run_draft_pass_bs1(
                                batch=batch,
                                block_ids=blk_ids,
                                start_pos=prefix_lens + prev_offset,
                                kv_prefix_len=prefix_lens + prev_offset,
                                kv_prefix_len_cpu=prefix_lens_cpu + prev_offset,
                                write_start=prefix_lens + prev_offset,
                                allow_cuda_graph=True,
                            )

                    m_next = _spine_metrics_from_lattice(c_next, s_next, tau=self.cfg.cal_tau)
                    if blk_idx == 1:
                        b2_metrics = m_next
                    spine_tokens.extend(m_next["tokens"])
                    block_cands.append(c_next)
                    block_scores.append(s_next)
                    link_cands.append(last_cand_idx)
                    blocks_run += 1
                    cur_prev_metrics = m_next
                    cur_prev_hidden = h_next
                    cur_prev_tokens = [next_anchor] + list(m_next["tokens"])

                self._ev_b2.record()

                # Choose verify path: linear (K=32/48/64, 0 mask overhead!) or tree (V=64)
                use_linear = self.cfg.verify_mode in ("linear", "adaptive")
                if use_linear:
                    self._ev_tree.record()
                    verify_k = 32 if blocks_run == 2 else (48 if blocks_run == 3 else 64)
                    res, acc_len, ver_cg, hdiag = self._verify_linear_bs1(
                        batch=batch,
                        draft_input=draft_input,
                        prefix_lens=prefix_lens,
                        prefix_lens_cpu=prefix_lens_cpu,
                        chain_tokens=spine_tokens,
                        verify_k=verify_k,
                        on_publish=on_publish,
                        diag_draft_hidden=hidden_1,
                    )
                else:
                    assert self.tree_builder is not None
                    stitched_cands, stitched_scores = stitch_cascade_lattices(
                        block_cands, block_scores, link_cands
                    )
                    tree_tensors = self.tree_builder.build_from_lattice(
                        anchor_ids=draft_input.bonus_tokens[:1],
                        prefix_lens=prefix_lens,
                        prefix_lens_cpu=prefix_lens_cpu.tolist(),
                        candidate_ids=stitched_cands,
                        scores=stitched_scores,
                        suffix_chains=[[]],
                        taus=[self.cfg.cal_tau],
                        spine_thresholds=[self.cfg.spine_thresh],
                    )
                    self._ev_tree.record()
                    max_depth = min(self.cfg.tree_v, int(stitched_cands.shape[1]) + 1)
                    res, acc_len, ver_cg, hdiag = self._verify_tree_bs1(
                        batch=batch,
                        draft_input=draft_input,
                        prefix_lens=prefix_lens,
                        prefix_lens_cpu=prefix_lens_cpu,
                        tree_tensors=tree_tensors,
                        max_tree_depth=max_depth,
                        on_publish=on_publish,
                        diag_draft_hidden=hidden_1,
                    )
            else:
                # Did NOT cascade depth -> check Variant E Multi-Future Fork Branching!
                if mode == "multi_future_fork" and self.tree_builder is not None:
                    for e in range(min(self.cfg.fork_max_pos, gamma - 2)):
                        if (
                            m1["step_probs"][e] < self.cfg.fork_max_p1
                            and m1["step_p2"][e] >= self.cfg.fork_min_p2
                            and m1["step_tok2"][e] != m1["tokens"][e]
                        ):
                            fork_triggered = True
                            fork_pos = e
                            break

                if fork_triggered:
                    step_mode = "multi_future_fork_2branch"
                    shared_pref = [anchor_id] + m1["tokens"][:fork_pos]
                    tok_a = m1["tokens"][fork_pos]
                    tok_b = m1["step_tok2"][fork_pos]
                    cands_a, scores_a, cands_b, scores_b = self._run_two_future_draft_pass(
                        batch=batch,
                        prefix_lens=prefix_lens,
                        prefix_lens_cpu=prefix_lens_cpu,
                        shared_prefix_tokens=shared_pref,
                        tok_a=tok_a,
                        tok_b=tok_b,
                        block_len=B,
                    )
                    self._ev_b2.record()
                    (
                        ntok,
                        npos,
                        nret,
                        nnxt,
                        nsib,
                        nmask,
                        mdepth,
                    ) = build_two_future_tree_cpu(
                        anchor_id=anchor_id,
                        prefix_tokens=m1["tokens"][:fork_pos],
                        fork_tok_a=tok_a,
                        fork_tok_b=tok_b,
                        prob_a=m1["step_probs"][fork_pos],
                        prob_b=m1["step_p2"][fork_pos],
                        cands_a=cands_a.cpu(),
                        scores_a=scores_a.cpu(),
                        cands_b=cands_b.cpu(),
                        scores_b=scores_b.cpu(),
                        V=self.cfg.tree_v,
                        tau=self.cfg.cal_tau,
                        prefix_len=int(prefix_lens_cpu[0].item()),
                    )
                    tree_tensors = self.tree_builder.pack_cpu_tree(
                        node_tok=ntok,
                        positions=npos,
                        ret_index=nret,
                        next_token=nnxt,
                        next_sibling=nsib,
                        local_mask_2d=nmask,
                        prefix_lens=prefix_lens,
                        prefix_lens_cpu=prefix_lens_cpu.tolist(),
                    )
                    self._ev_tree.record()
                    res, acc_len, ver_cg, hdiag = self._verify_tree_bs1(
                        batch=batch,
                        draft_input=draft_input,
                        prefix_lens=prefix_lens,
                        prefix_lens_cpu=prefix_lens_cpu,
                        tree_tensors=tree_tensors,
                        max_tree_depth=mdepth,
                        on_publish=on_publish,
                        diag_draft_hidden=hidden_1,
                    )
                else:
                    # Fast single-block exit (0 ms extra draft cost!)
                    self._ev_b2.record()
                    step_mode = f"{mode}_b1_only"
                    if self.cfg.verify_mode == "linear" or self.tree_builder is None:
                        self._ev_tree.record()
                        res, acc_len, ver_cg, hdiag = self._verify_linear_bs1(
                            batch=batch,
                            draft_input=draft_input,
                            prefix_lens=prefix_lens,
                            prefix_lens_cpu=prefix_lens_cpu,
                            chain_tokens=spine_tokens,
                            verify_k=B,
                            on_publish=on_publish,
                            diag_draft_hidden=hidden_1,
                        )
                    else:
                        tree_tensors = self.tree_builder.build_from_lattice(
                            anchor_ids=draft_input.bonus_tokens[:1],
                            prefix_lens=prefix_lens,
                            prefix_lens_cpu=prefix_lens_cpu.tolist(),
                            candidate_ids=cands_1,
                            scores=scores_1,
                            suffix_chains=[[]],
                            taus=[self.cfg.cal_tau],
                            spine_thresholds=[self.cfg.spine_thresh],
                        )
                        self._ev_tree.record()
                        res, acc_len, ver_cg, hdiag = self._verify_tree_bs1(
                            batch=batch,
                            draft_input=draft_input,
                            prefix_lens=prefix_lens,
                            prefix_lens_cpu=prefix_lens_cpu,
                            tree_tensors=tree_tensors,
                            max_tree_depth=B,
                            on_publish=on_publish,
                            diag_draft_hidden=hidden_1,
                        )

        # Record per-step telemetry (only sync events if telemetry logging enabled!)
        if self.cfg.telemetry_path:
            self._ev_end.synchronize()
            wall_ms = (time.perf_counter() - t_wall0) * 1000.0
            rec: Dict[str, Any] = {
                "step": self._step_idx,
                "run_id": self.cfg.telemetry_run_id or None,
                "plen": int(prefix_lens_cpu[0].item()),
                "mode": step_mode,
                "block_size": B,
                "blocks_run": blocks_run,
                "fork_triggered": fork_triggered,
                "fork_pos": fork_pos,
                "accept_len": acc_len,
                "hit_b1_ceiling": acc_len >= B,
                "b1_cum_prob": round(m1["cum_prob"], 5),
                "b1_min_prob": round(m1["min_prob"], 5),
                "b1_geo_mean": round(m1["geo_mean"], 5),
                "b1_exp_len": round(m1["expected_len"], 3),
                "b1_p_first": round(m1["step_probs"][0], 4) if m1["step_probs"] else 0.0,
                "b1_p_last": round(m1["step_probs"][-1], 4) if m1["step_probs"] else 0.0,
                "b1_mean_ent": round(
                    sum(m1["step_entropies"]) / max(1, len(m1["step_entropies"])), 4
                ),
                "b2_cum_prob": round(b2_metrics["cum_prob"], 5) if b2_metrics else None,
                "b2_exp_len": round(b2_metrics["expected_len"], 3) if b2_metrics else None,
                "cg_b1": cg_b1,
                "cg_b2": cg_b2,
                "cg_ver": ver_cg,
                "b1_ms": round(self._ev_start.elapsed_time(self._ev_b1), 3),
                "b2_ms": round(self._ev_b1.elapsed_time(self._ev_b2), 3),
                "tree_ms": round(self._ev_b2.elapsed_time(self._ev_tree), 3),
                "ver_ms": round(self._ev_tree.elapsed_time(self._ev_ver), 3),
                "tail_ms": round(self._ev_ver.elapsed_time(self._ev_end), 3),
                "gpu_tot_ms": round(self._ev_start.elapsed_time(self._ev_end), 3),
                "wall_ms": round(wall_ms, 3),
            }
            if hdiag is not None:
                rec["hidden_diag"] = hdiag
            self._records.append(rec)
            self._flush_telemetry(force=False)

        self._step_idx += 1
        return res


# ---------------------------------------------------------------------------
# 5. Non-Invasive Runtime Monkeypatch Installer (ZERO edits to owned files!)
# ---------------------------------------------------------------------------

_PATCHED = False


def install_cascade_hooks() -> bool:
    """Install DFlashCascadeController into SGLang's DFlashWorkerV2 at runtime.

    Activated only when MUSE_CASCADE_ENABLE=1. Leaves all repository overlay files untouched.
    """
    global _PATCHED
    if _PATCHED or os.environ.get("MUSE_CASCADE_ENABLE", "0") != "1":
        return False

    from sglang.srt.speculative import dflash_worker_v2 as _dw_mod

    DFlashWorkerV2 = _dw_mod.DFlashWorkerV2
    DFlashDraftInputV2 = _dw_mod.DFlashDraftInputV2
    orig_init = DFlashWorkerV2.__init__
    orig_init_cg = DFlashWorkerV2.init_cuda_graphs
    orig_fwd_gen = DFlashWorkerV2.forward_batch_generation

    def _patched_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self._muse_cascade = None
        if getattr(self, "_hosts_draft", False) and self.selector is not None:
            cfg = CascadeConfig.from_env()
            self._muse_cascade = DFlashCascadeController(self, cfg)

    def _patched_init_cg(self, *args, **kwargs):
        out = orig_init_cg(self, *args, **kwargs)
        if getattr(self, "_muse_cascade", None) is not None:
            has_cg = (
                getattr(
                    getattr(self, "target_worker", None), "model_runner", None
                )
                is not None
                and self.target_worker.model_runner.decode_cuda_graph_runner is not None
            )
            self._muse_cascade.init_cuda_graphs(has_cg)
        return out

    def _patched_fwd_gen(self, batch, on_publish=None, pp_proxy_tensors=None):
        ctrl = getattr(self, "_muse_cascade", None)
        if (
            ctrl is not None
            and getattr(self, "_hosts_draft", False)
            and not batch.forward_mode.is_extend()
            and not batch.is_extend_in_batch
            and not batch.forward_mode.is_idle()
            and batch.forward_mode.is_decode()
            and isinstance(batch.spec_info, DFlashDraftInputV2)
            and len(batch.seq_lens) == 1
        ):
            self._validate_phase1_sampling_support(batch)
            batch.seq_lens.record_stream(
                torch.get_device_module(self.device).current_stream()
            )
            res = ctrl.try_cascade_decode(batch, batch.spec_info, on_publish)
            if res is not None:
                return res
        return orig_fwd_gen(
            self,
            batch,
            on_publish=on_publish,
            pp_proxy_tensors=pp_proxy_tensors,
        )

    # Also ensure SelectorDraftSampler exposes scores_out (and hidden_out) inside CUDA graphs!
    orig_sel_init = _dw_mod._SelectorDraftSampler.__init__
    orig_sel_call = _dw_mod._SelectorDraftSampler.__call__

    def _patched_sel_init(self, *args, **kwargs):
        orig_sel_init(self, *args, **kwargs)
        if self.scores_out is None:
            gamma = self.block_size - 1
            top_k = self.selector.top_k
            self.scores_out = torch.empty(
                (self.max_bs, gamma, top_k, top_k),
                dtype=torch.float32,
                device=self.out.device,
            )
        hidden_size = int(self.draft_model.config.hidden_size)
        self.hidden_out = torch.empty(
            (self.max_bs, self.block_size, hidden_size),
            dtype=torch.bfloat16,
            device=self.out.device,
        )

    def _patched_sel_call(self, hidden_states, input_ids, req_pool_indices):
        bs = hidden_states.shape[0] // self.block_size
        if getattr(self, "hidden_out", None) is not None and bs <= self.max_bs:
            self.hidden_out[:bs].copy_(
                hidden_states.view(bs, self.block_size, -1).to(self.hidden_out.dtype)
            )
        return orig_sel_call(self, hidden_states, input_ids, req_pool_indices)

    DFlashWorkerV2.__init__ = _patched_init
    DFlashWorkerV2.init_cuda_graphs = _patched_init_cg
    DFlashWorkerV2.forward_batch_generation = _patched_fwd_gen
    _dw_mod._SelectorDraftSampler.__init__ = _patched_sel_init
    _dw_mod._SelectorDraftSampler.__call__ = _patched_sel_call
    _PATCHED = True
    logger.info("muse_dflash_cascade hooks installed cleanly onto DFlashWorkerV2.")
    return True


def install_lazy_import_hook() -> None:
    """Pre-fork CUDA-clean meta_path hook that patches DFlashWorkerV2 upon import."""
    if os.environ.get("MUSE_CASCADE_ENABLE", "0") != "1":
        return
    import importlib.abc
    import sys

    target_name = "sglang.srt.speculative.dflash_worker_v2"
    if target_name in sys.modules:
        install_cascade_hooks()
        return

    class _PostImportLoader(importlib.abc.Loader):
        def __init__(self, orig_loader):
            self._orig = orig_loader

        def create_module(self, spec):
            return self._orig.create_module(spec) if hasattr(self._orig, "create_module") else None

        def exec_module(self, module):
            self._orig.exec_module(module)
            install_cascade_hooks()

    class _PostImportFinder(importlib.abc.MetaPathFinder):
        def __init__(self):
            self._busy = False

        def find_spec(self, fullname, path, target=None):
            if fullname != target_name or self._busy:
                return None
            self._busy = True
            try:
                for finder in sys.meta_path:
                    if finder is self:
                        continue
                    find_spec = getattr(finder, "find_spec", None)
                    if find_spec is None:
                        continue
                    spec = find_spec(fullname, path, target)
                    if spec is not None and spec.loader is not None:
                        spec.loader = _PostImportLoader(spec.loader)
                        return spec
                return None
            finally:
                self._busy = False

    if not any(type(f).__name__ == "_PostImportFinder" for f in sys.meta_path):
        sys.meta_path.insert(0, _PostImportFinder())
