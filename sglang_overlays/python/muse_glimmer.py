# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

import logging
import math
import os
import threading
from array import array
from typing import Dict, Iterable, List, Optional, Tuple

import torch
from torch import nn
from transformers.activations import ACT2FN
from transformers.vision_utils import (
    get_vision_cu_seqlens,
    get_vision_position_ids,
    get_vision_window_index,
)

from sglang.srt.layers.activation import SiluAndMul
from sglang.srt.layers.attention.vision import (
    VisionAttention,
    VisionAttentionMetadata,
    prepare_vision_attention_metadata,
)
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.qk_norm import apply_qk_norm
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.managers.mm_utils import (
    general_mm_embed_routine,
    pad_mm_tokens,
)
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_loader.auto_loader import WeightsMapper
from sglang.srt.model_loader.weight_utils import (
    default_weight_loader,
    maybe_remap_kv_scale_name,
)
from sglang.srt.models.utils import permute_inv
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import is_cpu, is_cuda

_is_cuda = is_cuda()
_is_cpu = is_cpu()

if _is_cuda:
    from sglang.kernels.ops.elementwise.elementwise import fused_sigmoid_mul
elif _is_cpu:
    _fused_sigmoid_mul_cpu = torch.ops.sgl_kernel.fused_sigmoid_mul_cpu

    def fused_sigmoid_mul(x, gate, inplace=True):
        if not inplace:
            x = x.clone()
        _fused_sigmoid_mul_cpu(x, gate)
        return x


logger = logging.getLogger(__name__)

# The four per-layer norms whose checkpoint weight is an offset from 1.0.
_OFFSET_NORM_SUFFIXES = (
    "input_layernorm.weight",
    "post_attn_norm.weight",
    "post_attention_layernorm.weight",
    "post_ffn_norm.weight",
)

_VISION_NAME_FRAGMENTS = (
    "vision_encoder",
    "vision_tower",
    "vision_adapter",
    "vision_projection",
    "perception_emb_norm",
)

# Shared by _vendor_weight_name and hf_to_sglang_mapper;
# a rule missing from one silently breaks the other.
_VENDOR_TO_SGLANG = WeightsMapper(
    orig_to_new_prefix={
        "model.language_model.": "model.",
        # The vision modules hang off the entry class, not off ``model``.
        "model.vision_": "vision_",
    },
    # Only the first matching substring is applied; keep these non-overlapping.
    orig_to_new_substr={
        "post_attention_layernorm": "post_attn_norm",
        "pre_feedforward_layernorm": "post_attention_layernorm",
        "post_feedforward_layernorm": "post_ffn_norm",
        "self_attn.gate_proj": "self_attn.output_gate_proj",
    },
)


def _vendor_weight_name(name: str) -> str:
    return _VENDOR_TO_SGLANG.apply_list([name])[0]


def get_attention_sliding_window_size(config) -> int:
    return config.sliding_window - 1


class MuseGlimmerMLP(nn.Module):
    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            config.hidden_size,
            [config.intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("gate_up_proj", prefix),
        )
        self.down_proj = RowParallelLinear(
            config.intermediate_size,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("down_proj", prefix),
        )
        if config.hidden_act != "silu":
            raise ValueError(
                f"Muse Glimmer expects hidden_act=silu, got {config.hidden_act}"
            )
        self.act_fn = SiluAndMul()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
        x, _ = self.down_proj(x)
        return x


class MuseGlimmerAttention(nn.Module):
    def __init__(
        self,
        config,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        tp_size = get_parallel().tp_size
        self.layer_id = layer_id
        self.hidden_size = config.hidden_size
        self.head_dim = config.head_dim

        self.total_num_heads = config.num_attention_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size

        self.total_num_kv_heads = config.num_key_value_heads
        if self.total_num_kv_heads >= tp_size:
            assert self.total_num_kv_heads % tp_size == 0
        else:
            assert tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)

        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim

        self.scaling = config.qk_scale_factor / self.head_dim

        self.use_rope = config.no_rope_layers[layer_id] == 1
        self.is_sliding = config.layer_types[layer_id] == "sliding_attention"
        self.use_qk_norm = config.use_qk_norm
        self.use_output_gate = config.use_attn_output_gate

        # Split q/k/v; one module holds one quant format.
        self.unfused_qkv = quant_config is not None
        self.fuse_qkv_gate = (
            os.environ.get("MUSE_TURBO_FUSED_QKV_GATE", "0") == "1"
            and self.unfused_qkv
            and self.use_output_gate
            and tp_size == 1
        )
        if self.fuse_qkv_gate:
            self.qkv_gate_proj = MergedColumnParallelLinear(
                config.hidden_size,
                [
                    self.total_num_heads * self.head_dim,
                    self.total_num_kv_heads * self.head_dim,
                    self.total_num_kv_heads * self.head_dim,
                    self.total_num_heads * self.head_dim,
                ],
                bias=False,
                quant_config=quant_config,
                prefix=add_prefix("qkv_gate_proj", prefix),
            )
        elif self.unfused_qkv:
            if self.total_num_kv_heads < tp_size:
                raise ValueError(
                    "Muse Glimmer unfused q/k/v needs num_key_value_heads >= tp_size "
                    f"(got {self.total_num_kv_heads} kv heads, tp_size={tp_size}); "
                    "the KV-head replication QKVParallelLinear does is not "
                    "reproduced here."
                )
            self.q_proj = ColumnParallelLinear(
                config.hidden_size,
                self.total_num_heads * self.head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=add_prefix("q_proj", prefix),
            )
            self.k_proj = ColumnParallelLinear(
                config.hidden_size,
                self.total_num_kv_heads * self.head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=add_prefix("k_proj", prefix),
            )
            self.v_proj = ColumnParallelLinear(
                config.hidden_size,
                self.total_num_kv_heads * self.head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=add_prefix("v_proj", prefix),
            )
        else:
            self.qkv_proj = QKVParallelLinear(
                config.hidden_size,
                self.head_dim,
                self.total_num_heads,
                self.total_num_kv_heads,
                bias=False,
                quant_config=quant_config,
                prefix=add_prefix("qkv_proj", prefix),
            )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("o_proj", prefix),
        )
        if self.use_output_gate and not self.fuse_qkv_gate:
            self.output_gate_proj = ColumnParallelLinear(
                config.hidden_size,
                self.total_num_heads * self.head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=add_prefix("output_gate_proj", prefix),
            )

        self.qk_norm = (
            RMSNorm(
                hidden_size=self.head_dim,
                eps=config.rms_norm_eps,
                has_weight=False,
            )
            if self.use_qk_norm
            else None
        )

        # Reference RoPE pairs adjacent elements (GPT-J), not NeoX.
        self.rotary_emb = (
            get_rope(
                self.head_dim,
                rotary_dim=self.head_dim,
                max_position=config.max_position_embeddings,
                base=config.rope_theta,
                is_neox_style=config.rope_is_neox_style,
            )
            if self.use_rope
            else None
        )

        self.attn = RadixAttention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            layer_id=layer_id,
            sliding_window_size=(
                get_attention_sliding_window_size(config) if self.is_sliding else -1
            ),
            quant_config=quant_config,
            prefix=add_prefix("attn", prefix),
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        return_pre_o_proj: bool = False,
        precomputed_qkvg: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if precomputed_qkvg is not None:
            q, k, v, gate = precomputed_qkvg.split(
                [self.q_size, self.kv_size, self.kv_size, self.q_size], dim=-1
            )
        elif self.fuse_qkv_gate:
            qkvg, _ = self.qkv_gate_proj(hidden_states)
            q, k, v, gate = qkvg.split(
                [self.q_size, self.kv_size, self.kv_size, self.q_size], dim=-1
            )
        elif self.unfused_qkv:
            q, _ = self.q_proj(hidden_states)
            k, _ = self.k_proj(hidden_states)
            v, _ = self.v_proj(hidden_states)
        else:
            qkv, _ = self.qkv_proj(hidden_states)
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

        if self.qk_norm is not None:
            q, k = apply_qk_norm(
                q,
                k,
                q_norm=self.qk_norm,
                k_norm=self.qk_norm,
                head_dim=self.head_dim,
            )

        if self.rotary_emb is not None:
            q, k = self.rotary_emb(positions, q, k)

        attn_out = self.attn(q, k, v, forward_batch)

        if self.use_output_gate:
            if not self.fuse_qkv_gate:
                gate, _ = self.output_gate_proj(hidden_states)
            if _is_cuda or _is_cpu:
                attn_out = fused_sigmoid_mul(attn_out, gate, inplace=True)
            else:
                attn_out = torch.sigmoid(gate) * attn_out

        if return_pre_o_proj:
            return attn_out

        out, _ = self.o_proj(attn_out)
        return out


_MUSE_ATTN_BRIDGE_WARMED_DEVICES: set[Tuple[int, int]] = set()
_MUSE_CUBLASLT_WARMED_DEVICES: set[int] = set()
_PREWARMED_CUBLASLT_SHAPES: set[Tuple[int, int, int, int]] = set()
_PREFILL_FFN_SCRATCH_LOCK = threading.Lock()
_PREFILL_FFN_SCRATCH: Dict[Tuple[int, int], Dict[str, torch.Tensor]] = {}
_PREFILL_FFN_CAPTURED_PTRS: set[int] = set()
_PREFILL_FFN_RETIRED_SCRATCH: List[torch.Tensor] = []
_PREFILL_FP4_POOL_MAX_M = 8192
_PREFILL_BF16_POOL_MAX_M = 1024
_FUSED_PREFILL_NORM_FP4_SUPPORTED: Optional[bool] = None


def _muse_attn_bridge_max_m() -> int:
    if os.environ.get("BLACKWELL_NVFP4_ATTN_BRIDGE", "1") != "1":
        return 0
    return max(0, min(64, int(os.environ.get("BLACKWELL_NVFP4_ATTN_BRIDGE_MAX_M", "64"))))


def _muse_cublaslt_prefill_enabled() -> bool:
    return os.environ.get("BLACKWELL_NVFP4_CUBLASLT_PREFILL", "1") == "1"


def _muse_dev_index(device: torch.device) -> int:
    if device.index is not None:
        return int(device.index)
    if torch.cuda.is_available():
        return int(torch.cuda.current_device())
    return 0


def _muse_stream_ptr(device: torch.device) -> int:
    if device.type != "cuda" or not torch.cuda.is_available():
        return 0
    return int(torch.cuda.current_stream(device).cuda_stream)


def _muse_default_stream_ptr(device: torch.device) -> int:
    if device.type != "cuda" or not torch.cuda.is_available():
        return 0
    return int(torch.cuda.default_stream(device).cuda_stream)


def _muse_is_capturing() -> bool:
    return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())


def _get_muse_prefill_ffn_scratch(
    device: torch.device,
    m: int,
    h: int,
    i_dim: int,
    *,
    need_res_buf: bool = False,
    fp4_only: bool = False,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    Optional[torch.Tensor],
    torch.Tensor,
    torch.Tensor,
    Optional[torch.Tensor],
    Optional[torch.Tensor],
]:
    """Return zero-memset per-(device, stream) growable scratch slices for prefill cuBLASLt FFN.

    Pools compact FP4/SF buffers persistently up to M <= 8192 (~117 MiB) and pools BF16
    buffers up to M <= 1024 (covering all 30 prefill CUDA graphs 4..512 with zero
    allocations during capture). Any pooled buffer whose raw address was read during
    CUDA graph capture is retired into `_PREFILL_FFN_RETIRED_SCRATCH` if ever replaced,
    preventing CUDA-graph use-after-free across later eager prefill chunks.
    """
    m_pad = ((m + 127) // 128) * 128
    h_sf_cols = (((h // 16) + 3) // 4) * 4
    i_sf_cols = (((i_dim // 16) + 3) // 4) * 4
    act_fp4_n = m * (h // 2)
    act_sf_n = m_pad * h_sf_cols
    mid_fp4_n = m * (i_dim // 2)
    mid_sf_n = m_pad * i_sf_cols
    gu_n = m * (2 * i_dim)
    dn_n = m * h

    dev_idx = _muse_dev_index(device)
    s_ptr = _muse_stream_ptr(device)
    capturing = _muse_is_capturing()
    key = (dev_idx, s_ptr)

    with _PREFILL_FFN_SCRATCH_LOCK:
        entry = _PREFILL_FFN_SCRATCH.get(key)
        default_entry = (
            _PREFILL_FFN_SCRATCH.get((dev_idx, _muse_default_stream_ptr(device)))
            if capturing
            else None
        )
        if entry is None and default_entry is not None:
            entry = default_entry
        if entry is None:
            entry = {}
            if not capturing:
                _PREFILL_FFN_SCRATCH[key] = entry

        def _ensure_u8(name: str, needed: int) -> torch.Tensor:
            buf = entry.get(name)
            if buf is None or buf.numel() < needed or buf.device != device:
                if capturing and default_entry is not None and default_entry is not entry:
                    def_buf = default_entry.get(name)
                    if def_buf is not None and def_buf.numel() >= needed and def_buf.device == device:
                        _PREFILL_FFN_CAPTURED_PTRS.add(int(def_buf.data_ptr()))
                        return def_buf[:needed]
                new_buf = torch.empty((needed,), dtype=torch.uint8, device=device)
                if not capturing:
                    if buf is not None and int(buf.data_ptr()) in _PREFILL_FFN_CAPTURED_PTRS:
                        _PREFILL_FFN_RETIRED_SCRATCH.append(buf)
                    entry[name] = new_buf
                return new_buf
            if capturing:
                _PREFILL_FFN_CAPTURED_PTRS.add(int(buf.data_ptr()))
            return buf[:needed]

        if m <= _PREFILL_FP4_POOL_MAX_M:
            act_fp4 = _ensure_u8("act_fp4", act_fp4_n).view(m, h // 2)
            act_sf = _ensure_u8("act_sf", act_sf_n).view(m_pad, h_sf_cols)
            mid_fp4 = _ensure_u8("mid_fp4", mid_fp4_n).view(m, i_dim // 2)
            mid_sf = _ensure_u8("mid_sf", mid_sf_n).view(m_pad, i_sf_cols)
        else:
            act_fp4 = torch.empty((m, h // 2), dtype=torch.uint8, device=device)
            act_sf = torch.empty((m_pad, h_sf_cols), dtype=torch.uint8, device=device)
            mid_fp4 = torch.empty((m, i_dim // 2), dtype=torch.uint8, device=device)
            mid_sf = torch.empty((m_pad, i_sf_cols), dtype=torch.uint8, device=device)

        if fp4_only:
            gate_up = None
            down_out = None
            res_buf = None
        elif m <= _PREFILL_BF16_POOL_MAX_M:
            def _ensure_bf16(name: str, needed: int) -> torch.Tensor:
                buf = entry.get(name)
                if buf is None or buf.numel() < needed or buf.device != device:
                    if capturing and default_entry is not None and default_entry is not entry:
                        def_buf = default_entry.get(name)
                        if def_buf is not None and def_buf.numel() >= needed and def_buf.device == device:
                            _PREFILL_FFN_CAPTURED_PTRS.add(int(def_buf.data_ptr()))
                            return def_buf[:needed]
                    new_buf = torch.empty((needed,), dtype=torch.bfloat16, device=device)
                    if not capturing:
                        if buf is not None and int(buf.data_ptr()) in _PREFILL_FFN_CAPTURED_PTRS:
                            _PREFILL_FFN_RETIRED_SCRATCH.append(buf)
                        entry[name] = new_buf
                    return new_buf
                if capturing:
                    _PREFILL_FFN_CAPTURED_PTRS.add(int(buf.data_ptr()))
                return buf[:needed]

            gate_up = _ensure_bf16("gate_up", gu_n).view(m, 2 * i_dim)
            down_out = _ensure_bf16("down_out", dn_n).view(m, h)
            res_buf = _ensure_bf16("res_buf", dn_n).view(m, h) if need_res_buf else None
        else:
            gate_up = torch.empty((m, 2 * i_dim), dtype=torch.bfloat16, device=device)
            down_out = torch.empty((m, h), dtype=torch.bfloat16, device=device)
            res_buf = torch.empty((m, h), dtype=torch.bfloat16, device=device) if need_res_buf else None

    return act_fp4, act_sf, gate_up, mid_fp4, mid_sf, down_out, res_buf


def _prewarm_muse_cublaslt_prefill(
    device: torch.device,
    h: int,
    i_dim: int,
    *,
    m_shapes: Tuple[int, ...] = (512, 4096, 8192),
) -> None:
    """Pre-warm cuBLASLt NVFP4 heuristics and default-stream scratch once per unique shape."""
    if not _muse_cublaslt_prefill_enabled() or _muse_is_capturing():
        return
    if h < 64 or (h % 64) != 0 or i_dim < 64 or (i_dim % 64) != 0:
        return
    try:
        from blackwell_nvfp4.ops import cublaslt_nvfp4 as _cublaslt_mod
    except Exception:
        return

    dev_idx = _muse_dev_index(device)
    if dev_idx not in _MUSE_CUBLASLT_WARMED_DEVICES:
        _cublaslt_mod.cublaslt_nvfp4_warmup(device)
        _MUSE_CUBLASLT_WARMED_DEVICES.add(dev_idx)

    # Pre-size default-stream FP4/SF scratch up to M=8192 (~117 MiB) so normal chunked
    # prefills never reallocate or replace buffers captured by prefill CUDA graphs, and
    # pre-size BF16 scratch up to M=512 (~55 MiB) for all 30 prefill CUDA graphs (4..512).
    if device.type == "cuda" and torch.cuda.is_available():
        _get_muse_prefill_ffn_scratch(
            device, _PREFILL_FP4_POOL_MAX_M, h, i_dim, fp4_only=True
        )
        _get_muse_prefill_ffn_scratch(device, 512, h, i_dim, need_res_buf=True)

    pending: List[Tuple[int, int, int]] = []
    for m_val in m_shapes:
        for n_val, k_val in ((2 * i_dim, h), (h, i_dim)):
            shape_key = (dev_idx, int(m_val), int(n_val), int(k_val))
            if shape_key not in _PREWARMED_CUBLASLT_SHAPES:
                pending.append((int(m_val), int(n_val), int(k_val)))
    if not pending:
        return
    prewarm_fn = getattr(_cublaslt_mod, "cublaslt_nvfp4_prewarm_shapes", None)
    if callable(prewarm_fn):
        prewarm_fn(device, pending)
        for m_val, n_val, k_val in pending:
            _PREWARMED_CUBLASLT_SHAPES.add((dev_idx, m_val, n_val, k_val))


def _has_swizzled_nvfp4_weights(proj: nn.Module, n: int, k: int) -> bool:
    w = getattr(proj, "weight", None)
    w_sf = getattr(proj, "weight_scale_interleaved", None)
    in_s = getattr(proj, "input_scale_inv", None)
    alpha = getattr(proj, "alpha", None)
    if getattr(proj, "bias", None) is not None:
        return False
    if getattr(proj, "weights_padding_cols", 0) != 0:
        return False
    if not (
        isinstance(w, torch.Tensor)
        and isinstance(w_sf, torch.Tensor)
        and isinstance(in_s, torch.Tensor)
        and isinstance(alpha, torch.Tensor)
    ):
        return False
    if not (w.is_cuda and w_sf.is_cuda and in_s.is_cuda and alpha.is_cuda):
        return False
    if not (w.is_contiguous() and w_sf.is_contiguous() and w.element_size() == 1 and w_sf.element_size() == 1):
        return False
    if w.shape != (n, k // 2):
        return False
    n_pad = ((n + 127) // 128) * 128
    k_sf_pad = (((k // 16) + 3) // 4) * 4
    return w_sf.numel() >= n_pad * k_sf_pad


def _can_run_muse_attn_bridge(
    layer: "MuseGlimmerDecoderLayer", attn_out: torch.Tensor, residual: torch.Tensor
) -> bool:
    """Check eligibility for Decode M<=64 Attention-Bridge (W4A16 o_proj -> W4A4 FFN)."""
    max_m = _muse_attn_bridge_max_m()
    if max_m <= 0:
        return False
    if not (
        isinstance(attn_out, torch.Tensor)
        and isinstance(residual, torch.Tensor)
        and attn_out.ndim == 2
        and residual.ndim == 2
        and attn_out.dtype == torch.bfloat16
        and residual.dtype == torch.bfloat16
        and attn_out.is_cuda
        and residual.is_cuda
    ):
        return False
    m, k_o = int(attn_out.shape[0]), int(attn_out.shape[1])
    h = int(residual.shape[1])
    if m < 1 or m > max_m or int(residual.shape[0]) != m:
        return False
    if h > 8192 or (h % 256) != 0 or (k_o % 128) != 0:
        return False
    op_ns = getattr(torch.ops, "blackwell_nvfp4", None)
    if op_ns is None or not (
        hasattr(op_ns, "w4a16_gemm_postnorm_res_rmsnorm_fp4_quant")
        and hasattr(op_ns, "w4a4_mlp_postnorm_from_fp4_fused_c")
    ):
        return False
    stream_key = (_muse_dev_index(residual.device), _muse_stream_ptr(residual.device))
    if _muse_is_capturing() and stream_key not in _MUSE_ATTN_BRIDGE_WARMED_DEVICES:
        return False

    o_proj = layer.self_attn.o_proj
    if getattr(o_proj, "tp_size", 1) != 1 or getattr(o_proj, "bias", None) is not None:
        return False
    w_o = getattr(o_proj, "_t4b_w", None)
    ws_o = getattr(o_proj, "_t4b_ws", None)
    wgs_o = getattr(o_proj, "_t4b_wgs", None)
    if not (
        isinstance(w_o, torch.Tensor)
        and isinstance(ws_o, torch.Tensor)
        and isinstance(wgs_o, torch.Tensor)
        and w_o.is_cuda
        and ws_o.is_cuda
        and wgs_o.is_cuda
        and w_o.is_contiguous()
        and ws_o.is_contiguous()
        and w_o.shape == (h, k_o // 2)
        and ws_o.shape == (h, k_o // 16)
    ):
        return False

    for norm_mod in (
        layer.post_attn_norm,
        layer.post_attention_layernorm,
        layer.post_ffn_norm,
    ):
        nw = getattr(norm_mod, "weight", None)
        if not (isinstance(nw, torch.Tensor) and nw.is_cuda and nw.dtype == torch.bfloat16 and nw.shape == (h,)):
            return False

    gu = layer.mlp.gate_up_proj
    dn = layer.mlp.down_proj
    if getattr(dn, "tp_size", 1) != 1:
        return False
    dn_w = getattr(dn, "weight", None)
    if not isinstance(dn_w, torch.Tensor) or dn_w.ndim != 2:
        return False
    i_dim = int(dn_w.shape[1]) * 2
    if i_dim > 32768 or (i_dim % 256) != 0:
        return False
    return _has_swizzled_nvfp4_weights(gu, 2 * i_dim, h) and _has_swizzled_nvfp4_weights(dn, h, i_dim)


def _run_muse_attn_bridge(
    layer: "MuseGlimmerDecoderLayer", attn_out: torch.Tensor, residual: torch.Tensor
) -> torch.Tensor:
    """Run fused Attention-Bridge: W4A16 o_proj + PostAttnNorm + Res + FFN PreNorm + FP4 -> W4A4 FFN."""
    from blackwell_nvfp4.ops.w4a4 import (
        w4a4_mlp_postnorm_from_fp4_fused_c,
        w4a4_warmup_cpp_scratch,
    )
    from blackwell_nvfp4.ops.w4a16 import w4a16_linear_postnorm_res_rmsnorm_fp4_quant
    from blackwell_nvfp4.workspace import get_t4c_partials

    stream_key = (_muse_dev_index(residual.device), _muse_stream_ptr(residual.device))
    if stream_key not in _MUSE_ATTN_BRIDGE_WARMED_DEVICES:
        if not _muse_is_capturing():
            get_t4c_partials(residual.device)
            w4a4_warmup_cpp_scratch(residual.device)
            _MUSE_ATTN_BRIDGE_WARMED_DEVICES.add(stream_key)

    o_proj = layer.self_attn.o_proj
    post_attn_norm = layer.post_attn_norm
    ffn_pre_norm = layer.post_attention_layernorm
    post_ffn_norm = layer.post_ffn_norm
    gu = layer.mlp.gate_up_proj
    dn = layer.mlp.down_proj

    post_attn_eps = float(getattr(post_attn_norm, "variance_epsilon", getattr(post_attn_norm, "eps", 1e-5)))
    ffn_pre_eps = float(getattr(ffn_pre_norm, "variance_epsilon", getattr(ffn_pre_norm, "eps", 1e-5)))
    post_ffn_eps = float(getattr(post_ffn_norm, "variance_epsilon", getattr(post_ffn_norm, "eps", 1e-5)))

    res_after_attn, act_fp4, act_sf = w4a16_linear_postnorm_res_rmsnorm_fp4_quant(
        attn_out,
        o_proj._t4b_w,
        o_proj._t4b_ws,
        o_proj._t4b_wgs,
        post_attn_norm.weight.data,
        residual,
        post_attn_eps,
        ffn_pre_norm.weight.data,
        ffn_pre_eps,
        gu.input_scale_inv.data,
    )
    return w4a4_mlp_postnorm_from_fp4_fused_c(
        act_fp4,
        act_sf,
        res_after_attn,
        gu.weight.data,
        gu.weight_scale_interleaved.data,
        gu.alpha.data,
        dn.weight.data,
        dn.weight_scale_interleaved.data,
        dn.alpha.data,
        dn.input_scale_inv.data,
        post_ffn_norm.weight.data,
        post_ffn_eps,
    )


def _can_run_muse_cublaslt_prefill_ffn(
    layer: "MuseGlimmerDecoderLayer", hidden_states: torch.Tensor
) -> bool:
    """Check eligibility for Prefill M>128 cuBLASLt NVFP4 + fused SwiGLU-to-NVFP4 FFN.

    Must return the same decision during eager pre-capture warmup and CUDA graph capture
    so SGLang's pre-capture warmup populates cuBLASLt's algo cache and captures the same
    cuBLASLt path (avoiding un-prepared fallback to flashinfer_cutedsl mid-capture).
    """
    if not _muse_cublaslt_prefill_enabled():
        return False
    if not (
        isinstance(hidden_states, torch.Tensor)
        and hidden_states.ndim == 2
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.is_cuda
    ):
        return False
    m, h = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    if m <= 128 or h < 64 or (h % 64) != 0:
        return False
    op_ns = getattr(torch.ops, "blackwell_nvfp4", None)
    if op_ns is None or not (
        hasattr(op_ns, "bf16_to_fp4_quant")
        and hasattr(op_ns, "cublaslt_nvfp4_gemm")
        and hasattr(op_ns, "swiglu_to_nvfp4_swizzled")
    ):
        return False
    gu = layer.mlp.gate_up_proj
    dn = layer.mlp.down_proj
    if getattr(dn, "tp_size", 1) != 1:
        return False
    dn_w = getattr(dn, "weight", None)
    if not isinstance(dn_w, torch.Tensor) or dn_w.ndim != 2:
        return False
    i_dim = int(dn_w.shape[1]) * 2
    if i_dim < 64 or (i_dim % 64) != 0:
        return False
    return _has_swizzled_nvfp4_weights(gu, 2 * i_dim, h) and _has_swizzled_nvfp4_weights(dn, h, i_dim)


def _run_muse_cublaslt_prefill_ffn(
    layer: "MuseGlimmerDecoderLayer",
    hidden_states: torch.Tensor,
    *,
    pre_add_residual: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run Prefill M>128 NVFP4 FFN via cuBLASLt + fused Norm->NVFP4 + SwiGLU->NVFP4.

    Eliminates per-layer torch.zeros/Memset via a per-(device, stream) growable scratch pool
    and fuses ResidualAdd + post_attention_layernorm + BF16->FP4 into one kernel when
    arbitrary-M `fused_add_rmsnorm_fp4_quant` / `fused_rmsnorm_fp4_quant` is available.
    """
    global _FUSED_PREFILL_NORM_FP4_SUPPORTED
    from blackwell_nvfp4.ops.cublaslt_nvfp4 import (
        cublaslt_nvfp4_gemm,
        cublaslt_nvfp4_warmup,
        swiglu_to_nvfp4_swizzled,
    )

    dev_idx = _muse_dev_index(hidden_states.device)
    if dev_idx not in _MUSE_CUBLASLT_WARMED_DEVICES:
        if not _muse_is_capturing():
            cublaslt_nvfp4_warmup(hidden_states.device)
            _MUSE_CUBLASLT_WARMED_DEVICES.add(dev_idx)

    gu = layer.mlp.gate_up_proj
    dn = layer.mlp.down_proj
    x_c = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
    m, h = int(x_c.shape[0]), int(x_c.shape[1])
    i_dim = int(dn.weight.shape[1]) * 2

    op_ns = torch.ops.blackwell_nvfp4
    pre_norm_mod = layer.post_attention_layernorm
    pre_norm_w = getattr(pre_norm_mod, "weight", None)
    can_try_fused_norm = (
        os.environ.get("BLACKWELL_NVFP4_FUSED_PREFILL_NORM", "1") != "0"
        and _FUSED_PREFILL_NORM_FP4_SUPPORTED is not False
        and not (_FUSED_PREFILL_NORM_FP4_SUPPORTED is None and _muse_is_capturing())
        and h <= 8192
        and (h % 64) == 0
        and isinstance(pre_norm_w, torch.Tensor)
        and pre_norm_w.is_cuda
        and pre_norm_w.dtype == torch.bfloat16
        and pre_norm_w.ndim == 1
        and int(pre_norm_w.shape[0]) == h
    )
    want_add_fused = (
        can_try_fused_norm
        and pre_add_residual is not None
        and hasattr(op_ns, "fused_add_rmsnorm_fp4_quant")
    )
    want_norm_fused = (
        can_try_fused_norm
        and pre_add_residual is None
        and hasattr(op_ns, "fused_rmsnorm_fp4_quant")
    )

    act_fp4, act_sf, gate_up, mid_fp4, mid_sf, down_out, res_buf = _get_muse_prefill_ffn_scratch(
        x_c.device, m, h, i_dim, need_res_buf=want_add_fused
    )

    quant_done = False
    residual: torch.Tensor
    if want_add_fused and res_buf is not None:
        res_in_c = pre_add_residual if pre_add_residual.is_contiguous() else pre_add_residual.contiguous()
        pre_eps = float(getattr(pre_norm_mod, "variance_epsilon", getattr(pre_norm_mod, "eps", 1e-5)))
        if _FUSED_PREFILL_NORM_FP4_SUPPORTED is True:
            op_ns.fused_add_rmsnorm_fp4_quant(
                x_c, res_in_c, pre_norm_w.data, gu.input_scale_inv.data, pre_eps, res_buf, act_fp4, act_sf
            )
            residual = res_buf
            quant_done = True
        else:
            try:
                op_ns.fused_add_rmsnorm_fp4_quant(
                    x_c, res_in_c, pre_norm_w.data, gu.input_scale_inv.data, pre_eps, res_buf, act_fp4, act_sf
                )
                _FUSED_PREFILL_NORM_FP4_SUPPORTED = True
                residual = res_buf
                quant_done = True
            except RuntimeError:
                _FUSED_PREFILL_NORM_FP4_SUPPORTED = False
    elif want_norm_fused:
        pre_eps = float(getattr(pre_norm_mod, "variance_epsilon", getattr(pre_norm_mod, "eps", 1e-5)))
        if _FUSED_PREFILL_NORM_FP4_SUPPORTED is True:
            op_ns.fused_rmsnorm_fp4_quant(
                x_c, pre_norm_w.data, gu.input_scale_inv.data, pre_eps, act_fp4, act_sf
            )
            residual = x_c
            quant_done = True
        else:
            try:
                op_ns.fused_rmsnorm_fp4_quant(
                    x_c, pre_norm_w.data, gu.input_scale_inv.data, pre_eps, act_fp4, act_sf
                )
                _FUSED_PREFILL_NORM_FP4_SUPPORTED = True
                residual = x_c
                quant_done = True
            except RuntimeError:
                _FUSED_PREFILL_NORM_FP4_SUPPORTED = False

    if not quant_done:
        residual = (pre_add_residual + x_c) if pre_add_residual is not None else x_c
        normed = pre_norm_mod(residual)
        normed_c = normed if normed.is_contiguous() else normed.contiguous()
        # Contract: M > 128 bf16_to_fp4_quant zeroes padded scale rows [M, M_pad) in-kernel.
        op_ns.bf16_to_fp4_quant(normed_c, gu.input_scale_inv.data, act_fp4, act_sf)

    gate_up = cublaslt_nvfp4_gemm(
        act_fp4,
        act_sf,
        gu.weight.data,
        gu.weight_scale_interleaved.data,
        gu.alpha.data,
        out=gate_up,
    )
    mid_fp4, mid_sf = swiglu_to_nvfp4_swizzled(
        gate_up,
        dn.input_scale_inv.data,
        out_fp4=mid_fp4,
        out_sf=mid_sf,
    )
    down_out = cublaslt_nvfp4_gemm(
        mid_fp4,
        mid_sf,
        dn.weight.data,
        dn.weight_scale_interleaved.data,
        dn.alpha.data,
        out=down_out,
    )
    return residual + layer.post_ffn_norm(down_out)


class MuseGlimmerDecoderLayer(nn.Module):
    def __init__(
        self,
        config,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = MuseGlimmerAttention(
            config,
            layer_id,
            quant_config=quant_config,
            prefix=add_prefix("self_attn", prefix),
        )
        self.post_attn_norm = RMSNorm(config.hidden_size, eps=config.post_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.mlp = MuseGlimmerMLP(
            config, quant_config=quant_config, prefix=add_prefix("mlp", prefix)
        )
        self.post_ffn_norm = RMSNorm(config.hidden_size, eps=config.post_norm_eps)
        self._use_t4a_ffn = os.environ.get("MUSE_TURBO_SM120_MLP_T4A", "0") == "1"
        self._use_t4c_o_proj = os.environ.get("MUSE_TURBO_SM120_W4A16_T4C", "0") == "1"

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        residual = hidden_states
        attn_post_normed: Optional[torch.Tensor] = None
        if self._use_t4c_o_proj:
            from sglang.srt.models.muse_sm120_t4c import (
                can_run_t4c_attn_bridge,
                can_run_t4c_o_proj_fused,
                can_run_t4c_qkv_gate_fused,
                run_t4c_attn_bridge,
                run_t4c_o_proj_postnorm_res,
                run_t4c_rmsnorm_qkv_gate,
            )

            precomputed_qkvg = None
            if can_run_t4c_qkv_gate_fused(self, hidden_states):
                precomputed_qkvg = run_t4c_rmsnorm_qkv_gate(self, hidden_states)
            else:
                hidden_states = self.input_layernorm(hidden_states)

            if can_run_t4c_o_proj_fused(self, hidden_states):
                attn_out = self.self_attn(
                    positions,
                    hidden_states,
                    forward_batch,
                    return_pre_o_proj=True,
                    precomputed_qkvg=precomputed_qkvg,
                )
                if self._use_t4a_ffn:
                    if can_run_t4c_attn_bridge(self, attn_out, residual):
                        return run_t4c_attn_bridge(self, attn_out, residual)
                    if not _muse_is_capturing() and _can_run_muse_attn_bridge(self, attn_out, residual):
                        return _run_muse_attn_bridge(self, attn_out, residual)
                hidden_states = run_t4c_o_proj_postnorm_res(self, attn_out, residual)
            else:
                hidden_states = self.self_attn(
                    positions,
                    hidden_states,
                    forward_batch,
                    precomputed_qkvg=precomputed_qkvg,
                )
                attn_post_normed = self.post_attn_norm(hidden_states)
        else:
            hidden_states = self.input_layernorm(hidden_states)
            hidden_states = self.self_attn(positions, hidden_states, forward_batch)
            attn_post_normed = self.post_attn_norm(hidden_states)

        if attn_post_normed is not None:
            if _can_run_muse_cublaslt_prefill_ffn(self, attn_post_normed):
                return _run_muse_cublaslt_prefill_ffn(
                    self, attn_post_normed, pre_add_residual=residual
                )
            hidden_states = residual + attn_post_normed

        if self._use_t4a_ffn:
            from sglang.srt.models.muse_sm120_t4a import can_run_t4a_ffn, run_t4a_ffn

            if can_run_t4a_ffn(self, hidden_states):
                return run_t4a_ffn(self, hidden_states)

        if _can_run_muse_cublaslt_prefill_ffn(self, hidden_states):
            return _run_muse_cublaslt_prefill_ffn(self, hidden_states)

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + self.post_ffn_norm(hidden_states)
        return hidden_states


def _try_muse_sparse_last_layer(
    layer: MuseGlimmerDecoderLayer,
    final_norm: nn.Module,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    forward_batch: ForwardBatch,
    logit_indices: torch.Tensor,
) -> Optional[torch.Tensor]:
    """Lossless Exact Sparse Final Layer (L=last) execution for Muse-Glimmer prefill.

    Stores K/V for all T tokens (via zero-copy [K, V] weight slice when dense) and runs
    attention, output_gate, o_proj, post-attn norm, MLP, post-ffn norm, and final_norm
    ONLY on `logit_indices` (0 tokens when `num_logits == 0`, B tokens when `0 < B <= T//2`),
    scattering the exact final-normed rows back so LogitsProcessor slices cleanly once.
    """
    try:
        from blackwell_nvfp4.ops.nvfp4_attn import (
            build_dense_kv_prefix_reader,
            is_standard_rotary_emb_safe,
            project_kv_zero_copy,
            project_q_and_gate_zero_copy,
            sparse_last_layer_single_query_attn,
            store_kv_only_for_sparse_last_layer,
        )
    except Exception:
        return None

    attn = layer.self_attn
    if not is_standard_rotary_emb_safe(getattr(attn, "rotary_emb", None), positions):
        return None
    num_logits = int(logit_indices.numel())
    prefix_reader = None
    if num_logits > 0:
        prefix_reader = build_dense_kv_prefix_reader(attn.attn, forward_batch)
        if prefix_reader is None:
            return None

    residual = hidden_states
    normed_all = layer.input_layernorm(hidden_states)

    q_sub = None
    gate_sub = None
    if attn.fuse_qkv_gate:
        kv_pair = project_kv_zero_copy(
            attn.qkv_gate_proj,
            normed_all,
            q_size=attn.q_size,
            kv_size=attn.kv_size,
            has_gate=True,
        )
        if kv_pair is not None:
            k, v = kv_pair
            if num_logits > 0:
                qg_pair = project_q_and_gate_zero_copy(
                    attn.qkv_gate_proj,
                    normed_all[logit_indices],
                    q_size=attn.q_size,
                    kv_size=attn.kv_size,
                    has_gate=True,
                )
                if qg_pair is None:
                    return None
                q_sub, gate_sub = qg_pair
        else:
            qkvg, _ = attn.qkv_gate_proj(normed_all)
            q_all, k, v, gate_all = qkvg.split(
                [attn.q_size, attn.kv_size, attn.kv_size, attn.q_size], dim=-1
            )
            if num_logits > 0:
                q_sub = q_all[logit_indices]
                gate_sub = gate_all[logit_indices]
    elif attn.unfused_qkv:
        k, _ = attn.k_proj(normed_all)
        v, _ = attn.v_proj(normed_all)
        if num_logits > 0:
            normed_sub = normed_all[logit_indices]
            q_sub, _ = attn.q_proj(normed_sub)
            if attn.use_output_gate:
                gate_sub, _ = attn.output_gate_proj(normed_sub)
    else:
        kv_pair = project_kv_zero_copy(
            attn.qkv_proj,
            normed_all,
            q_size=attn.q_size,
            kv_size=attn.kv_size,
            has_gate=False,
        )
        if kv_pair is not None:
            k, v = kv_pair
            if num_logits > 0:
                qg_pair = project_q_and_gate_zero_copy(
                    attn.qkv_proj,
                    normed_all[logit_indices],
                    q_size=attn.q_size,
                    kv_size=attn.kv_size,
                    has_gate=False,
                )
                if qg_pair is None:
                    return None
                q_sub, _ = qg_pair
        else:
            qkv, _ = attn.qkv_proj(normed_all)
            q_all, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
            if num_logits > 0:
                q_sub = q_all[logit_indices]
        if num_logits > 0 and attn.use_output_gate:
            gate_sub, _ = attn.output_gate_proj(normed_all[logit_indices])

    if attn.qk_norm is not None:
        k_normed = attn.qk_norm(k.reshape(-1, attn.head_dim)).reshape_as(k)
        k = k_normed
        if num_logits > 0 and q_sub is not None:
            q_sub = attn.qk_norm(q_sub.reshape(-1, attn.head_dim)).reshape_as(q_sub)

    if attn.rotary_emb is not None:
        try:
            q_dummy = k.new_zeros((k.shape[0], attn.head_dim))
            _, k = attn.rotary_emb(positions, q_dummy, k)
            if num_logits > 0 and q_sub is not None:
                pos_sub = positions[logit_indices]
                k_dummy = q_sub.new_zeros((q_sub.shape[0], attn.head_dim))
                q_sub, _ = attn.rotary_emb(pos_sub, q_sub, k_dummy)
        except (ValueError, RuntimeError, AssertionError):
            return None

    stored = store_kv_only_for_sparse_last_layer(
        attn.attn,
        k,
        v,
        forward_batch,
        num_kv_heads=attn.num_kv_heads,
        head_dim=attn.head_dim,
    )
    if not stored:
        return None

    if num_logits == 0:
        return hidden_states

    attn_sub = sparse_last_layer_single_query_attn(
        q_sub,
        k,
        v,
        logit_indices=logit_indices,
        extend_seq_lens=forward_batch.extend_seq_lens,
        extend_prefix_lens=getattr(forward_batch, "extend_prefix_lens", None),
        scaling=attn.scaling,
        num_heads=attn.num_heads,
        num_kv_heads=attn.num_kv_heads,
        head_dim=attn.head_dim,
        window_left=attn.attn.sliding_window_size,
        logit_cap=float(getattr(attn.attn, "logit_cap", 0.0) or 0.0),
        kv_prefix_reader=prefix_reader,
    )
    if attn_sub is None:
        return None

    if attn.use_output_gate and gate_sub is not None:
        if _is_cuda or _is_cpu:
            attn_sub = fused_sigmoid_mul(attn_sub, gate_sub, inplace=True)
        else:
            attn_sub = torch.sigmoid(gate_sub) * attn_sub

    o_sub, _ = attn.o_proj(attn_sub)
    h_sub = residual[logit_indices] + layer.post_attn_norm(o_sub)
    mlp_sub = layer.mlp(layer.post_attention_layernorm(h_sub))
    h_sub = h_sub + layer.post_ffn_norm(mlp_sub)
    h_sub = final_norm(h_sub)

    out_hidden = hidden_states.clone()
    out_hidden[logit_indices] = h_sub
    return out_hidden


class MuseGlimmerModel(nn.Module):
    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.config = config
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=add_prefix("embed_tokens", prefix),
        )
        self.embed_norm = (
            RMSNorm(config.hidden_size, eps=config.rms_norm_eps, has_weight=False)
            if config.normalize_tok_embeddings
            else None
        )
        self.layers = nn.ModuleList(
            [
                MuseGlimmerDecoderLayer(
                    config,
                    i,
                    quant_config=quant_config,
                    prefix=add_prefix(f"layers.{i}", prefix),
                )
                for i in range(config.num_hidden_layers)
            ]
        )
        # Reference MuseGlimmerFinalRMSNorm: weight is the scale, not an offset.
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self.layers_to_capture: List[int] = []

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        hidden_states = (
            self.embed_tokens(input_ids) if input_embeds is None else input_embeds
        )
        if self.embed_norm is not None:
            hidden_states = self.embed_norm(hidden_states)

        aux_hidden_states = []
        last_idx = len(self.layers) - 1
        sparse_last_done = False
        for i, layer in enumerate(self.layers):
            if i in self.layers_to_capture:
                aux_hidden_states.append(hidden_states)
            if i == last_idx and os.environ.get("BLACKWELL_NVFP4_SPARSE_LAST_LAYER", "0") == "1":
                try:
                    from blackwell_nvfp4.ops.nvfp4_attn import (
                        resolve_sparse_last_layer_indices,
                    )
                    logit_indices = resolve_sparse_last_layer_indices(
                        forward_batch,
                        int(hidden_states.shape[0]),
                        last_layer_id=i,
                        layers_to_capture=self.layers_to_capture,
                        tp_size=get_parallel().tp_size,
                    )
                except Exception:
                    logit_indices = None
                if logit_indices is not None:
                    sparse_out = _try_muse_sparse_last_layer(
                        layer,
                        self.norm,
                        positions,
                        hidden_states,
                        forward_batch,
                        logit_indices,
                    )
                    if sparse_out is not None:
                        hidden_states = sparse_out
                        sparse_last_done = True
                        continue
            hidden_states = layer(positions, hidden_states, forward_batch)

        if not sparse_last_done:
            hidden_states = self.norm(hidden_states)
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states


def muse_glimmer_bilinear_pos_embed_lookup(
    grid_thw: torch.Tensor,
    num_grid_per_side: int,
    use_ij_pos_encoding: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Bilinear resample of the position-embedding grid; returns (indices, weights) to gather-and-sum."""
    side = num_grid_per_side
    device = grid_thw.device
    index_parts: List[List[torch.Tensor]] = [[] for _ in range(4)]
    weight_parts: List[List[torch.Tensor]] = [[] for _ in range(4)]

    for t, h, w in grid_thw.tolist():
        # 1.0 samples the position grid with `meshgrid(pos_h, pos_w, indexing="xy")`
        # (height and width swap roles); 1.5+ (`use_ij_pos_encoding=True`) uses `indexing="ij"`.
        if use_ij_pos_encoding:
            t, h, w = int(t), int(h), int(w)
        else:
            t, h, w = int(t), int(w), int(h)
        h_grid = (torch.arange(h, device=device).float() + 0.5) * (side / h) - 0.5
        w_grid = (torch.arange(w, device=device).float() + 0.5) * (side / w) - 0.5

        h_floor = torch.floor(h_grid).long()
        w_floor = torch.floor(w_grid).long()
        h_ceil = h_floor + 1
        w_ceil = w_floor + 1
        h_frac = h_grid - h_floor.float()
        w_frac = w_grid - w_floor.float()

        h_floor_valid = (h_floor >= 0) & (h_floor <= side - 1)
        h_ceil_valid = (h_ceil >= 0) & (h_ceil <= side - 1)
        w_floor_valid = (w_floor >= 0) & (w_floor <= side - 1)
        w_ceil_valid = (w_ceil >= 0) & (w_ceil <= side - 1)
        h_floor = h_floor.clamp(0, side - 1)
        h_ceil = h_ceil.clamp(0, side - 1)
        w_floor = w_floor.clamp(0, side - 1)
        w_ceil = w_ceil.clamp(0, side - 1)

        h_floor_offset = h_floor * side
        h_ceil_offset = h_ceil * side
        corner_indices = [
            (h_floor_offset[:, None] + w_floor[None, :]).flatten(),
            (h_floor_offset[:, None] + w_ceil[None, :]).flatten(),
            (h_ceil_offset[:, None] + w_floor[None, :]).flatten(),
            (h_ceil_offset[:, None] + w_ceil[None, :]).flatten(),
        ]
        corner_weights = [
            (
                (1 - h_frac)[:, None]
                * (1 - w_frac)[None, :]
                * (h_floor_valid[:, None] & w_floor_valid[None, :])
            ).flatten(),
            (
                (1 - h_frac)[:, None]
                * w_frac[None, :]
                * (h_floor_valid[:, None] & w_ceil_valid[None, :])
            ).flatten(),
            (
                h_frac[:, None]
                * (1 - w_frac)[None, :]
                * (h_ceil_valid[:, None] & w_floor_valid[None, :])
            ).flatten(),
            (
                h_frac[:, None]
                * w_frac[None, :]
                * (h_ceil_valid[:, None] & w_ceil_valid[None, :])
            ).flatten(),
        ]
        for corner in range(4):
            index_parts[corner].append(corner_indices[corner].repeat(t))
            weight_parts[corner].append(corner_weights[corner].repeat(t))

    indices = torch.stack([torch.cat(part) for part in index_parts])
    weights = torch.stack([torch.cat(part) for part in weight_parts])
    return indices, weights


class MuseGlimmerVisionPatchEmbedder(nn.Module):
    """Linear patch projection plus a bilinearly resampled learned position grid."""

    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.num_grid_per_side = config.pos_emb_height
        self.use_ij_pos_encoding = bool(getattr(config, "use_ij_pos_encoding", False))
        self.patch_embedding = ReplicatedLinear(
            config.patch_temporal * 3 * config.patch_size**2,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("patch_embedding", prefix),
        )
        self.position_embedding_table = nn.Embedding(
            config.pos_emb_height * config.pos_emb_width, config.hidden_size
        )

    def forward(
        self, pixel_values: torch.Tensor, grid_thw: torch.Tensor
    ) -> torch.Tensor:
        embeddings, _ = self.patch_embedding(pixel_values)
        indices, weights = muse_glimmer_bilinear_pos_embed_lookup(
            grid_thw,
            self.num_grid_per_side,
            use_ij_pos_encoding=self.use_ij_pos_encoding,
        )
        indices = indices.to(embeddings.device)
        weights = weights.to(device=embeddings.device, dtype=torch.float32)
        pos_embeds = (
            self.position_embedding_table(indices).float() * weights[:, :, None]
        ).sum(0)
        return embeddings + pos_embeds.to(embeddings.dtype)


class MuseGlimmerVisionRotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, theta: float):
        super().__init__()
        spatial_dim = head_dim // 2
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, spatial_dim, 2, dtype=torch.float) / spatial_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, position_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # position_ids: (total_patches, 2) laid out as (width, height).
        freqs = position_ids.float()[:, :, None] * self.inv_freq[None, None, :]
        freq = torch.cat([freqs[:, 0], freqs[:, 1]], dim=-1)
        return freq.cos(), freq.sin()


class MuseGlimmerVisionMLP(nn.Module):
    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.fc1 = ColumnParallelLinear(
            config.hidden_size,
            config.intermediate_size,
            bias=True,
            quant_config=quant_config,
            prefix=add_prefix("fc1", prefix),
        )
        self.fc2 = RowParallelLinear(
            config.intermediate_size,
            config.hidden_size,
            bias=True,
            quant_config=quant_config,
            prefix=add_prefix("fc2", prefix),
        )
        self.act = ACT2FN[config.hidden_act]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, _ = self.fc1(x)
        x = self.act(x)
        x, _ = self.fc2(x)
        return x


class MuseGlimmerVisionEncoderLayer(nn.Module):
    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.attn = VisionAttention(
            embed_dim=config.hidden_size,
            num_heads=config.num_attention_heads,
            head_dim=config.head_dim,
            projection_size=config.num_attention_heads * config.head_dim,
            use_qkv_parallel=True,
            qkv_bias=True,
            proj_bias=True,
            flatten_batch=True,
            quant_config=quant_config,
            prefix=add_prefix("attn", prefix),
        )
        self.mlp = MuseGlimmerVisionMLP(
            config, quant_config=quant_config, prefix=add_prefix("mlp", prefix)
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        forward_metadata: VisionAttentionMetadata,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(
            self.norm1(hidden_states),
            cu_seqlens=cu_seqlens,
            position_embeddings=position_embeddings,
            forward_metadata=forward_metadata,
        )
        return hidden_states + self.mlp(self.norm2(hidden_states))


class MuseGlimmerVisionModel(nn.Module):
    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.config = config
        self.merge_size = config.merge_size
        self.patch_size = config.patch_size
        self.video_compression_ratio = int(getattr(config, "video_compression_ratio", 1))
        self.video_pool_factor = math.isqrt(self.video_compression_ratio)
        # Square position grid; the window is the full extent of that grid.
        self.window_size = config.pos_emb_height * config.patch_size
        self.attention_types = config.attention_types

        self.patch_embedder = MuseGlimmerVisionPatchEmbedder(
            config,
            quant_config=quant_config,
            prefix=add_prefix("patch_embedder", prefix),
        )
        self.rotary_emb = MuseGlimmerVisionRotaryEmbedding(
            config.head_dim, config.rope_theta
        )
        self.ln_pre = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.layers = nn.ModuleList(
            [
                MuseGlimmerVisionEncoderLayer(
                    config,
                    quant_config=quant_config,
                    prefix=add_prefix(f"layers.{i}", prefix),
                )
                for i in range(config.num_hidden_layers)
            ]
        )
        self.ln_post = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    @property
    def dtype(self) -> torch.dtype:
        return self.ln_pre.weight.dtype

    @property
    def device(self) -> torch.device:
        return self.ln_pre.weight.device

    def pixel_shuffle(
        self, hidden_states: torch.Tensor, grid_thw: torch.Tensor
    ) -> torch.Tensor:
        """Fold each ``merge_size x merge_size`` patch block into one wider token."""
        factor = self.merge_size
        dim = hidden_states.shape[-1]
        outputs = []
        offset = 0

        for t, h, w in grid_thw.tolist():
            t, h, w = int(t), int(h), int(w)
            num_tokens = t * h * w
            chunk = hidden_states[offset : offset + num_tokens]
            offset += num_tokens

            num_out_per_frame = (h // factor) * (w // factor)
            block_perm = torch.arange(h * w, device=hidden_states.device)
            block_perm = (
                block_perm.view(h // factor, factor, w // factor, factor)
                .permute(0, 2, 1, 3)
                .reshape(-1)
            )
            if t > 1:
                frame_offsets = (
                    torch.arange(t, device=hidden_states.device) * h * w
                ).view(t, 1)
                block_perm = (block_perm.unsqueeze(0) + frame_offsets).reshape(-1)

            merged = chunk[block_perm].view(t * num_out_per_frame, factor * factor, dim)
            merged = (
                merged.permute(0, 2, 1)
                .contiguous()
                .view(t * num_out_per_frame, dim * factor * factor)
            )
            outputs.append(merged)

        return torch.cat(outputs, dim=0)

    def _pool_video_features(
        self, hidden_states: torch.Tensor, grid_thw: torch.Tensor, pool_factor: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Average contiguous ``pool_factor x pool_factor`` blocks before pixel shuffle."""
        dim = hidden_states.shape[-1]
        pooled_chunks = []
        offset = 0
        for frames, height, width in grid_thw.tolist():
            frames, height, width = int(frames), int(height), int(width)
            if height % pool_factor != 0 or width % pool_factor != 0:
                raise ValueError(
                    f"Video patch grid ({height}, {width}) must be divisible by "
                    f"pool_factor={pool_factor}."
                )
            n = frames * height * width
            chunk = hidden_states[offset : offset + n]
            chunk = (
                chunk.view(
                    frames,
                    height // pool_factor,
                    pool_factor,
                    width // pool_factor,
                    pool_factor,
                    dim,
                )
                .float()
                .mean(dim=(2, 4))
                .to(hidden_states.dtype)
                .reshape(-1, dim)
            )
            pooled_chunks.append(chunk)
            offset += n
        pooled_grid_thw = torch.stack(
            [
                grid_thw[:, 0],
                grid_thw[:, 1] // pool_factor,
                grid_thw[:, 2] // pool_factor,
            ],
            dim=-1,
        )
        return torch.cat(pooled_chunks, dim=0), pooled_grid_thw

    def _forward_chunk(
        self, pixel_values: torch.Tensor, grid_thw: torch.Tensor, pool_factor: int = 1
    ) -> torch.Tensor:
        pixel_values = pixel_values.to(device=self.device, dtype=self.dtype)
        hidden_states = self.patch_embedder(pixel_values, grid_thw)
        hidden_states = self.ln_pre(hidden_states)

        cu_seqlens = get_vision_cu_seqlens(grid_thw).to(self.device)
        window_index, cu_window_seqlens = get_vision_window_index(
            grid_thw,
            spatial_merge_size=1,
            window_size=self.window_size,
            patch_size=self.patch_size,
        )
        window_index = window_index.to(self.device)
        cu_window_seqlens = cu_window_seqlens.to(self.device)

        # The reference offsets patch coordinates by 1 and orders them (w, h).
        position_ids = get_vision_position_ids(grid_thw, spatial_merge_size=1)
        position_ids = (position_ids.flip(-1) + 1).to(self.device)

        hidden_states = hidden_states[window_index]
        cos, sin = self.rotary_emb(position_ids[window_index])
        position_embeddings = (
            cos.to(self.dtype),
            sin.to(self.dtype),
        )

        metadata_by_type = {
            "full_attention": prepare_vision_attention_metadata(
                cu_seqlens, device=self.device
            ),
            "window_attention": prepare_vision_attention_metadata(
                cu_window_seqlens, device=self.device
            ),
        }
        cu_seqlens_by_type = {
            "full_attention": cu_seqlens,
            "window_attention": cu_window_seqlens,
        }

        hidden_states = hidden_states.unsqueeze(0)
        for i, layer in enumerate(self.layers):
            attention_type = self.attention_types[i]
            hidden_states = layer(
                hidden_states,
                cu_seqlens=cu_seqlens_by_type[attention_type],
                position_embeddings=position_embeddings,
                forward_metadata=metadata_by_type[attention_type],
            )
        hidden_states = hidden_states.squeeze(0)

        hidden_states = hidden_states[permute_inv(window_index)]
        hidden_states = self.ln_post(hidden_states)
        if pool_factor > 1:
            hidden_states, grid_thw = self._pool_video_features(
                hidden_states, grid_thw, pool_factor
            )
        return self.pixel_shuffle(hidden_states, grid_thw)

    def forward(
        self, pixel_values: torch.Tensor, grid_thw: torch.Tensor, pool_factor: int = 1
    ) -> torch.Tensor:
        max_patches_per_chunk = 16384
        total_patches = int(pixel_values.shape[0])
        if total_patches <= max_patches_per_chunk:
            return self._forward_chunk(pixel_values, grid_thw, pool_factor=pool_factor)

        # Each temporal group attends only to itself; chunk along temporal-group
        # boundaries to bound peak VRAM on long videos without altering math.
        outputs = []
        offset = 0
        for t, h, w in grid_thw.tolist():
            t, h, w = int(t), int(h), int(w)
            patches_per_group = h * w
            groups_per_chunk = max(1, max_patches_per_chunk // patches_per_group)
            rem = t
            while rem > 0:
                g = min(rem, groups_per_chunk)
                n = g * patches_per_group
                chunk_grid = torch.tensor([[g, h, w]], dtype=grid_thw.dtype)
                outputs.append(
                    self._forward_chunk(
                        pixel_values[offset : offset + n],
                        chunk_grid,
                        pool_factor=pool_factor,
                    )
                )
                offset += n
                rem -= g
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)


class MuseGlimmerVisionAdapter(nn.Module):
    """Two-layer projector between the shuffled ViT output and the decoder width."""

    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        sharded_size = config.padded_projector_hidden_size
        self.fc1 = ColumnParallelLinear(
            config.out_hidden_size,
            sharded_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("fc1", prefix),
        )
        self.fc2 = RowParallelLinear(
            sharded_size,
            config.projector_hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("fc2", prefix),
        )
        self.act = ACT2FN[config.projector_hidden_act]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, _ = self.fc1(x)
        x = self.act(x)
        x, _ = self.fc2(x)
        return self.act(x)


class MuseGlimmerForCausalLM(nn.Module):
    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "qkv_gate_proj": ["q_proj", "k_proj", "v_proj", "output_gate_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }

    checkpoint_uses_vendor_names = False

    builds_vision_tower = False

    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.config = config
        self.quant_config = quant_config
        self.checkpoint_norms_are_absolute = (
            quant_config is not None and quant_config.get_name() == "gguf"
        )

        if config.output_soft_cap_temp is not None:
            config.final_logit_softcapping = config.output_soft_cap_temp

        self.model = MuseGlimmerModel(
            config, quant_config=quant_config, prefix=add_prefix("model", prefix)
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            # Pad vocab to 128-align for the MXFP8 kernel.
            padding_size=128,
            quant_config=quant_config,
            prefix=add_prefix("lm_head", prefix),
        )
        self.logits_processor = LogitsProcessor(
            config, logit_scale=config.output_multiplier
        )
        self.capture_aux_hidden_states = False

    def get_attention_sliding_window_size(self):
        return get_attention_sliding_window_size(self.config)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.embed_tokens

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ):
        hidden_states = self.model(input_ids, positions, forward_batch, input_embeds)

        aux_hidden_states = None
        if self.capture_aux_hidden_states:
            hidden_states, aux_hidden_states = hidden_states

        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch, aux_hidden_states
        )

    def set_dflash_layers_to_capture(self, layer_ids: List[int]):
        if layer_ids is None:
            raise ValueError(
                "DFLASH requires explicit layer_ids for aux hidden capture."
            )
        num_layers = len(self.model.layers)
        bad = [i for i in layer_ids if not 0 <= i < num_layers]
        if bad:
            raise ValueError(
                f"DFLASH target layer ids {bad} are out of range for a "
                f"{num_layers}-layer Muse Glimmer target."
            )
        self.capture_aux_hidden_states = True
        self.model.layers_to_capture = list(layer_ids)

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        if os.environ.get("MUSE_TURBO_FUSED_QKV_GATE", "0") == "1":
            stacked_params_mapping = [
                # (param_name, shard_name, shard_id)
                ("qkv_gate_proj", "output_gate_proj", 3),
                ("qkv_gate_proj", "q_proj", 0),
                ("qkv_gate_proj", "k_proj", 1),
                ("qkv_gate_proj", "v_proj", 2),
                ("qkv_proj", "q_proj", "q"),
                ("qkv_proj", "k_proj", "k"),
                ("qkv_proj", "v_proj", "v"),
                ("gate_up_proj", "gate_proj", 0),
                ("gate_up_proj", "up_proj", 1),
            ]
        else:
            stacked_params_mapping = [
                # (param_name, shard_name, shard_id)
                ("qkv_proj", "q_proj", "q"),
                ("qkv_proj", "k_proj", "k"),
                ("qkv_proj", "v_proj", "v"),
                ("gate_up_proj", "gate_proj", 0),
                ("gate_up_proj", "up_proj", 1),
            ]
        params_dict = dict(self.named_parameters())
        loaded = 0

        for name, loaded_weight in weights:
            # SGLang derives RoPE itself; the checkpoint ships a cached freqs buffer.
            if "rotary_emb.freqs" in name or "rotary_emb.inv_freq" in name:
                continue
            if not self.builds_vision_tower and any(
                fragment in name for fragment in _VISION_NAME_FRAGMENTS
            ):
                continue

            if self.checkpoint_uses_vendor_names:
                name = _vendor_weight_name(name)

            # Fold the reference's +1; model.norm is exempt.
            if not self.checkpoint_norms_are_absolute and name.endswith(
                _OFFSET_NORM_SUFFIXES
            ):
                loaded_weight = loaded_weight + 1.0

            # ModelOpt holds KV scales on self_attn, not self_attn.attn.
            if name.endswith((".k_scale", ".v_scale")):
                remapped = maybe_remap_kv_scale_name(name, params_dict)
                if remapped is None:
                    continue
                name = remapped

            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                if weight_name != "output_gate_proj" and "output_gate_proj" in name:
                    continue
                mapped = name.replace(weight_name, param_name)
                if mapped not in params_dict:
                    continue
                param = params_dict[mapped]
                param.weight_loader(param, loaded_weight, shard_id)
                loaded += 1
                break
            else:
                if name not in params_dict:
                    logger.warning(
                        "Muse Glimmer: unexpected checkpoint weight %s", name
                    )
                    continue
                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight)
                loaded += 1

        logger.info("Muse Glimmer: loaded %d weight tensors", loaded)
        model_dev = next(self.parameters()).device
        if os.environ.get("MUSE_TURBO_SM120_MLP_T4A", "0") == "1":
            from sglang.srt.models.muse_sm120_t4a import warmup_t4a

            warmup_t4a(model_dev)
            logger.info("Muse Glimmer: Tier 4A SM120a custom FFN kernels compiled and warmed.")
        if os.environ.get("MUSE_TURBO_SM120_W4A16_T4C", "0") == "1":
            from sglang.srt.models.muse_sm120_t4c import warmup_t4c

            warmup_t4c(model_dev)
            logger.info("Muse Glimmer: Tier 4C SM120a W4A16 & Attention-Bridge scratch warmed.")
        if _muse_cublaslt_prefill_enabled():
            h_sz = int(getattr(self.config, "hidden_size", 0) or 0)
            i_sz = int(getattr(self.config, "intermediate_size", 0) or 0)
            if len(self.model.layers) > 0:
                dn_w0 = getattr(self.model.layers[0].mlp.down_proj, "weight", None)
                if isinstance(dn_w0, torch.Tensor) and dn_w0.ndim == 2:
                    h_sz = int(dn_w0.shape[0])
                    i_sz = int(dn_w0.shape[1]) * (2 if dn_w0.element_size() == 1 else 1)
            _prewarm_muse_cublaslt_prefill(model_dev, h_sz, i_sz)


class MuseGlimmerForConditionalGeneration(MuseGlimmerForCausalLM):
    """Vendor multimodal HF export: the MuseGlimmerForCausalLM decoder plus the image tower."""

    # Only this class reads vendor-named checkpoints, so only it needs the mapper.
    hf_to_sglang_mapper = _VENDOR_TO_SGLANG
    checkpoint_uses_vendor_names = True
    builds_vision_tower = True

    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__(config, quant_config=quant_config, prefix=prefix)
        self.language_model_only = bool(config.language_model_only)
        if self.language_model_only:
            self.builds_vision_tower = False
            self.vision_tower = None
            self.vision_adapter = None
            self.vision_projection = None
            self.perception_emb_norm = None
            return
        if config.vision_config is None:
            raise ValueError(
                "MuseGlimmerForConditionalGeneration needs a vision_config; a checkpoint "
                "with no vision tower should declare MuseGlimmerForCausalLM instead."
            )
        self.vision_tower = MuseGlimmerVisionModel(
            config.vision_config,
            quant_config=quant_config,
            prefix=add_prefix("vision_tower", prefix),
        )
        self.vision_adapter = MuseGlimmerVisionAdapter(
            config,
            quant_config=quant_config,
            prefix=add_prefix("vision_adapter", prefix),
        )
        self.vision_projection = ReplicatedLinear(
            config.projector_hidden_size,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("vision_projection", prefix),
        )
        self.perception_emb_norm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, has_weight=False
        )

    def pad_input_ids(self, input_ids: array, mm_inputs: MultimodalInputs) -> array:
        return pad_mm_tokens(input_ids, mm_inputs)

    def get_image_feature(self, items: List[MultimodalDataItem]) -> torch.Tensor:
        pixel_values = torch.cat([item.feature for item in items], dim=0)
        image_grid_thw = torch.cat([item.image_grid_thw for item in items], dim=0).cpu()
        assert pixel_values.dim() == 2, pixel_values.dim()
        assert image_grid_thw.dim() == 2, image_grid_thw.dim()

        features = self.vision_tower(pixel_values, image_grid_thw)
        features = self.vision_adapter(features)
        features, _ = self.vision_projection(features)
        return self.perception_emb_norm(features)

    def get_video_feature(self, items: List[MultimodalDataItem]) -> torch.Tensor:
        pixel_values = torch.cat([item.feature for item in items], dim=0)
        video_grid_thw = torch.cat([item.video_grid_thw for item in items], dim=0).cpu()
        assert pixel_values.dim() == 2, pixel_values.dim()
        assert video_grid_thw.dim() == 2, video_grid_thw.dim()

        features = self.vision_tower(
            pixel_values,
            video_grid_thw,
            pool_factor=self.vision_tower.video_pool_factor,
        )
        features = self.vision_adapter(features)
        features, _ = self.vision_projection(features)
        return self.perception_emb_norm(features)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ):
        if self.language_model_only:
            # Embed here: prefill BCG captures input_embeds.
            if input_embeds is None:
                input_embeds = self.get_input_embeddings()(input_ids)
                if forward_batch.input_embeds is not None:
                    forward_batch.input_embeds.copy_(input_embeds)
                    input_embeds = forward_batch.input_embeds
            hidden_states = self.model(None, positions, forward_batch, input_embeds)
        else:
            hidden_states = general_mm_embed_routine(
                input_ids=input_ids,
                forward_batch=forward_batch,
                language_model=self.model,
                multimodal_model=self,
                positions=positions,
            )

        aux_hidden_states = None
        if self.capture_aux_hidden_states:
            hidden_states, aux_hidden_states = hidden_states

        return self.logits_processor(
            input_ids, hidden_states, self.lm_head, forward_batch, aux_hidden_states
        )


EntryClass = [MuseGlimmerForCausalLM, MuseGlimmerForConditionalGeneration]
