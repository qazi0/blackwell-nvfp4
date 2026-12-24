# Copyright 2023-2024 SGLang Team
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

# Adapted from llama2.py
# Modify details for the adaptation of Qwen2 model.
"""Inference-only Qwen2 model compatible with HuggingFace weights."""

import logging
import os
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import torch
from torch import nn

from sglang.srt.distributed import (
    get_pp_indices,
)
from sglang.srt.hf_transformers import get_rope_config
from sglang.srt.layers.activation import SiluAndMul
from sglang.srt.layers.aux_hidden_states import AuxHiddenStateList
from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.layers.dual_gemm import DualGemm
from sglang.srt.layers.layer_boundary import (
    append_stages,
    declare_attn,
    declare_ffn,
)
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.layer_boundary.residual.add_norm import NORM_QUANT_READOUT
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
    resolve_linear_parallel_group,
)
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.pooler import Pooler, PoolingType
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.fp8_activation import DenseSiluAndMulQuant
from sglang.srt.layers.quantization.silu_fp4_quant_fusion import (
    can_run_silu_fp4_quant_fusion,
    silu_and_mul_fp4_quant,
)
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.layers.utils import PPMissingLayer, get_layer_id
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.utils.layer_list import make_pp_layers
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.model_loader.weight_utils import (
    default_weight_loader,
    kv_cache_scales_loader,
    supports_quantized_rl_reload,
)
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import get_exec, get_parallel

Qwen2Config = None


logger = logging.getLogger(__name__)


class Qwen2MLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        reduce_results: bool = True,
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("gate_up_proj", prefix),
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=reduce_results,
            prefix=add_prefix("down_proj", prefix),
        )
        if hidden_act != "silu":
            raise ValueError(
                f"Unsupported activation: {hidden_act}. Only silu is supported for now."
            )
        self.act_fn = SiluAndMul()
        self.dual_gemm = DualGemm(self.gate_up_proj, self.down_proj, hidden_size)
        self.activation_quant = DenseSiluAndMulQuant(self.down_proj)
        # Off unless the decoder layer enables the fused SiLU+mul+NVFP4 quant path.
        self._enable_silu_fp4_quant_fusion = False
        self._masked_m_cache: dict = {}
        self._down_input_scale_inv_1d = None

    def forward(
        self,
        x: torch.Tensor,
        forward_batch: ForwardBatch = None,
    ) -> torch.Tensor:
        if get_exec().deterministic.rl_on_policy_target is not None:
            x = x.bfloat16()

        from sglang.srt.models.muse_sm120_t4a import (
            can_run_sm120_mlp,
            run_sm120_mlp,
        )

        if can_run_sm120_mlp(self, x):
            return run_sm120_mlp(self, x)

        if self.dual_gemm.can_run(x, self.gate_up_proj):
            x = self.dual_gemm(x, self.gate_up_proj)
        else:
            gate_up, _ = self.gate_up_proj(x)
            if can_run_silu_fp4_quant_fusion(self, gate_up):
                x = silu_and_mul_fp4_quant(self, gate_up)
            elif forward_batch is not None and forward_batch.forward_mode.is_decode():
                x = self.activation_quant.forward_decode(
                    gate_up, self.act_fn, self.down_proj
                )
            else:
                x = self.act_fn(gate_up)
        x, _ = self.down_proj(x, forward_batch=forward_batch)
        return x

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> set[str]:
        """Load weights with centralized gate_up_proj stacked dispatch."""
        from sglang.srt.model_loader.auto_loader import STANDARD_GATE_UP_MAPPING

        loaded: set[str] = set()
        params_dict = dict(self.named_parameters())
        for name, tensor in weights:
            target = STANDARD_GATE_UP_MAPPING.try_load(name, tensor, params_dict)
            if target is not None:
                loaded.add(target)
                continue
            # Direct params: down_proj, scales, etc.
            if name in params_dict:
                wl = getattr(params_dict[name], "weight_loader", default_weight_loader)
                wl(params_dict[name], tensor)
                loaded.add(name)
        return loaded


class Qwen2Attention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: Optional[int] = None,
        layer_id: int = 0,
        rope_theta: float = 1000000,
        rope_scaling: Optional[Dict[str, Any]] = None,
        max_position_embeddings: int = 32768,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        tp_size = get_parallel().tp_size
        self.total_num_heads = num_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = num_kv_heads
        if self.total_num_kv_heads >= tp_size:
            # Number of KV heads is greater than TP size, so we partition
            # the KV heads across multiple tensor parallel GPUs.
            assert self.total_num_kv_heads % tp_size == 0
        else:
            # Number of KV heads is less than TP size, so we replicate
            # the KV heads across multiple tensor parallel GPUs.
            assert tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        if head_dim is not None:
            self.head_dim = head_dim
        else:
            self.head_dim = hidden_size // self.total_num_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.rope_theta = rope_theta
        self.max_position_embeddings = max_position_embeddings

        self.qkv_proj = QKVParallelLinear(
            hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=True,
            quant_config=quant_config,
            prefix=add_prefix("qkv_proj", prefix),
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=False,
            prefix=add_prefix("o_proj", prefix),
        )

        self.rotary_emb = get_rope(
            self.head_dim,
            rotary_dim=self.head_dim,
            max_position=max_position_embeddings,
            base=rope_theta,
            rope_scaling=rope_scaling,
        )
        self.attn = RadixAttention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            layer_id=layer_id,
            quant_config=quant_config,
            prefix=add_prefix("attn", prefix),
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q, k = self.rotary_emb(positions, q, k)
        attn_output = self.attn(q, k, v, forward_batch)
        output, _ = self.o_proj(attn_output)
        return output

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> set[str]:
        """Load weights with centralized qkv_proj stacked dispatch."""
        from sglang.srt.model_loader.auto_loader import STANDARD_QKV_MAPPING

        loaded: set[str] = set()
        params_dict = dict(self.named_parameters())
        for name, tensor in weights:
            target = STANDARD_QKV_MAPPING.try_load(name, tensor, params_dict)
            if target is not None:
                loaded.add(target)
                continue
            # Direct params: o_proj, scales, biases
            if name in params_dict:
                wl = getattr(params_dict[name], "weight_loader", default_weight_loader)
                wl(params_dict[name], tensor)
                loaded.add(name)
            elif not (name.endswith(".bias") or name.endswith(".kv_scale")):
                # Don't warn for optional bias or legacy kv_scale
                pass
        return loaded


class Qwen2DecoderLayer(nn.Module):
    def __init__(
        self,
        config: Qwen2Config,
        layer_id: int = 0,
        start_layer: int = 0,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        alt_stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.start_layer = start_layer
        rope_theta, rope_scaling = get_rope_config(config)
        max_position_embeddings = getattr(config, "max_position_embeddings", 32768)
        if hasattr(config, "original_num_attention_heads"):
            head_dim = config.hidden_size // config.original_num_attention_heads
        else:
            head_dim = getattr(config, "head_dim", None)
        self.self_attn = Qwen2Attention(
            hidden_size=self.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            head_dim=head_dim,
            layer_id=layer_id,
            rope_theta=rope_theta,
            rope_scaling=rope_scaling,
            max_position_embeddings=max_position_embeddings,
            quant_config=quant_config,
            prefix=add_prefix("self_attn", prefix),
        )
        self.mlp = Qwen2MLP(
            hidden_size=self.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            quant_config=quant_config,
            prefix=add_prefix("mlp", prefix),
            reduce_results=False,
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.input_layernorm.fuse_input_quant(self.self_attn.qkv_proj)
        self.post_attention_layernorm.fuse_input_quant(self.mlp.gate_up_proj)
        attn, ffn = self.stage_facts(config, layer_id)
        self.attn_boundary, self.ffn_boundary = append_stages(
            (attn, self.input_layernorm),
            (ffn, self.post_attention_layernorm),
        )

    @classmethod
    def stage_facts(cls, config: Qwen2Config, layer_id: int):
        """The stages a layer of this class declares, from the config alone:
        the model's shared declaration function, which the layer declares
        with too (see make_layers). A subclass's attention read takes part."""
        return (
            declare_attn(read=cls._attn_readout(layer_id)),
            declare_ffn(sparse=False, next_layer_sparse=False),
        )

    @classmethod
    def _attn_readout(cls, layer_id: int):
        return NORM_QUANT_READOUT

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        capture_output=None,
    ) -> torch.Tensor:
        # Self Attention
        hidden_states = self.attn_boundary.prepare(
            hidden_states, forward_batch, capture=capture_output
        )
        hidden_states = self.self_attn(
            positions=positions,
            hidden_states=hidden_states,
            forward_batch=forward_batch,
        )

        # Fully Connected
        hidden_states = self.attn_boundary.finish(hidden_states, forward_batch)
        hidden_states = self.ffn_boundary.prepare(hidden_states, forward_batch)
        hidden_states = self.mlp(hidden_states, forward_batch=forward_batch)
        return self.ffn_boundary.finish(hidden_states, forward_batch)


class Qwen2Model(nn.Module):
    def __init__(
        self,
        config: Qwen2Config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        decoder_layer_type: type[nn.Module] = Qwen2DecoderLayer,
        alt_stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.padding_idx = getattr(config, "pad_token_id", None)
        self.vocab_size = config.vocab_size
        self.pp_group = get_parallel().pp_group
        self._kv_cache_parallel_layout = resolve_linear_parallel_group("tp")

        if self.pp_group.is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                quant_config=quant_config,
                use_attn_tp_group=is_dp_attention_enabled(),
                prefix=add_prefix("embed_tokens", prefix),
                params_dtype=(
                    torch.float32
                    if get_exec().deterministic.rl_on_policy_target is not None
                    else None
                ),
            )
        else:
            self.embed_tokens = PPMissingLayer()

        # Use the provided decoder layer type or default to Qwen2DecoderLayer
        decoder_layer_type = decoder_layer_type or Qwen2DecoderLayer
        pp_start_layer, _ = get_pp_indices(
            config.num_hidden_layers,
            self.pp_group.rank_in_group,
            self.pp_group.world_size,
        )
        self.layers, self.start_layer, self.end_layer = make_pp_layers(
            config.num_hidden_layers,
            lambda idx, prefix: decoder_layer_type(
                layer_id=idx,
                start_layer=pp_start_layer,
                config=config,
                quant_config=quant_config,
                prefix=prefix,
                alt_stream=alt_stream,
            ),
            prefix=add_prefix("layers", prefix),
            stage_facts=lambda idx: decoder_layer_type.stage_facts(config, idx),
        )
        if self.pp_group.is_last_rank:
            norm_kwargs = (
                dict(
                    weight_dtype=torch.float32,
                    cast_x_before_out_mul=True,
                    override_orig_dtype=torch.float32,
                    fp32_residual=True,
                )
                if get_exec().deterministic.rl_on_policy_target is not None
                else {}
            )
            self.norm = RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps, **norm_kwargs
            )
        else:
            self.norm = PPMissingLayer(return_tuple=True)

        # For EAGLE3 support
        self.layers_to_capture = []

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed_tokens

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor = None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
        get_embedding: bool = False,
    ) -> Union[torch.Tensor, PPProxyTensors]:

        if self.pp_group.is_first_rank:
            if input_embeds is None:
                hidden_states = self.embed_tokens(input_ids)
            else:
                hidden_states = input_embeds
            residual_batch.start(forward_batch)
        else:
            assert pp_proxy_tensors is not None
            hidden_states = self.layers[self.start_layer].attn_boundary.from_pp(
                pp_proxy_tensors, forward_batch
            )

        aux_hidden_states = AuxHiddenStateList()
        last_global_idx = self.config.num_hidden_layers - 1
        sparse_last_done = False
        for i in range(self.start_layer, self.end_layer):
            if (
                i == last_global_idx
                and self.pp_group.is_last_rank
                and os.environ.get("BLACKWELL_NVFP4_SPARSE_LAST_LAYER", "0") == "1"
            ):
                sparse_out = self._try_sparse_last_layer(
                    self.layers[i],
                    positions,
                    hidden_states,
                    forward_batch,
                    last_layer_id=i,
                    get_embedding=get_embedding,
                )
                if sparse_out is not None:
                    hidden_states = sparse_out
                    sparse_last_done = True
                    continue
            hidden_states = self.layers[i](
                positions,
                hidden_states,
                forward_batch,
                capture_output=aux_hidden_states.capture
                if i in self.layers_to_capture
                else None,
            )

        if not self.pp_group.is_last_rank:
            return residual_batch.to_pp(hidden_states, forward_batch)
        if not sparse_last_done:
            hidden_states = residual_batch.final_norm(
                hidden_states, forward_batch, self.norm, skip_empty=True
            )

        if len(aux_hidden_states) == 0:
            return hidden_states

        return hidden_states, aux_hidden_states

    def _try_sparse_last_layer(
        self,
        layer: Qwen2DecoderLayer,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        *,
        last_layer_id: int,
        get_embedding: bool = False,
    ) -> Optional[torch.Tensor]:
        """Lossless Exact Sparse Final Layer (L=last) execution for Qwen2/Qwen3 prefill."""
        try:
            from blackwell_nvfp4.ops.nvfp4_attn import (
                IdentityResidualNorm,
                build_dense_kv_prefix_reader,
                is_standard_rotary_emb_safe,
                project_kv_zero_copy,
                project_q_and_gate_zero_copy,
                resolve_sparse_last_layer_indices,
                sparse_last_layer_single_query_attn,
                store_kv_only_for_sparse_last_layer,
            )
        except Exception:
            return None

        logit_indices = resolve_sparse_last_layer_indices(
            forward_batch,
            int(hidden_states.shape[0]),
            last_layer_id=last_layer_id,
            layers_to_capture=self.layers_to_capture,
            get_embedding=get_embedding,
            is_last_pp_rank=self.pp_group.is_last_rank,
            tp_size=get_parallel().tp_size,
        )
        if logit_indices is None:
            return None

        attn = layer.self_attn
        num_logits = int(logit_indices.numel())
        if getattr(forward_batch, "out_cache_loc", None) is None:
            return None
        # Fail closed BEFORE flushing residual_batch if RMSNorm has fused input quantization
        # (e.g. FP8/NVFP4 fused norm-quant returning quantized tensors/tuples).
        for _ln in (
            getattr(layer, "input_layernorm", None),
            getattr(layer, "post_attention_layernorm", None),
        ):
            if _ln is not None and (
                getattr(_ln, "_fused_input_quant", None) is not None
                or getattr(_ln, "fused_input_quant", None) is not None
                or getattr(_ln, "quant_method", None) is not None
                or getattr(_ln, "input_scale", None) is not None
                or bool(getattr(_ln, "is_quant_fused", False))
            ):
                return None
        if not (
            hasattr(getattr(forward_batch, "attn_backend", None), "kv_layers")
            or hasattr(getattr(forward_batch, "token_to_kv_pool", None), "set_kv_buffer")
        ):
            return None
        if not is_standard_rotary_emb_safe(getattr(attn, "rotary_emb", None), positions):
            return None
        prefix_reader = None
        if num_logits > 0:
            prefix_reader = build_dense_kv_prefix_reader(attn.attn, forward_batch)
            if prefix_reader is None:
                return None

        pre_res = residual_batch.final_norm(
            hidden_states, forward_batch, IdentityResidualNorm(), skip_empty=True
        )
        normed_all = layer.input_layernorm(pre_res)

        def _plain_rmsnorm(norm_mod: nn.Module, x_in: torch.Tensor) -> torch.Tensor:
            out_n = norm_mod(x_in)
            if isinstance(out_n, torch.Tensor):
                return out_n
            if (
                isinstance(out_n, tuple)
                and len(out_n) >= 1
                and isinstance(out_n[0], torch.Tensor)
                and out_n[0].shape == x_in.shape
                and out_n[0].dtype == x_in.dtype
            ):
                return out_n[0]
            eps = float(getattr(norm_mod, "variance_epsilon", getattr(norm_mod, "eps", 1e-6)))
            x_f = x_in.float()
            y = (x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x_in.dtype)
            w = getattr(norm_mod, "weight", None)
            if isinstance(w, torch.Tensor):
                y = y * w.to(device=y.device, dtype=y.dtype)
            return y

        def _dense_fallback_from_pre_res() -> torch.Tensor:
            if isinstance(normed_all, torch.Tensor):
                attn_in = normed_all
            else:
                attn_in = _plain_rmsnorm(layer.input_layernorm, pre_res)
            attn_out = attn(
                positions=positions,
                hidden_states=attn_in,
                forward_batch=forward_batch,
            )
            mid = pre_res + attn_out
            mlp_in = _plain_rmsnorm(layer.post_attention_layernorm, mid)
            mlp_all = layer.mlp(mlp_in, forward_batch=forward_batch)
            return self.norm(mid + mlp_all)

        if not isinstance(normed_all, torch.Tensor):
            return _dense_fallback_from_pre_res()

        q_sub = None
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
                    return _dense_fallback_from_pre_res()
                q_sub, _ = qg_pair
        else:
            qkv, _ = attn.qkv_proj(normed_all)
            q_all, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
            if num_logits > 0:
                q_sub = q_all[logit_indices]

        # Support Qwen3 subclasses with per-head QK-Norm (q_norm / k_norm / qk_norm) before RoPE.
        k_norm = getattr(attn, "k_norm", None) or getattr(attn, "qk_norm", None)
        q_norm = getattr(attn, "q_norm", None) or getattr(attn, "qk_norm", None)
        if k_norm is not None:
            k = k_norm(k.reshape(-1, attn.head_dim)).reshape_as(k)
        if num_logits > 0 and q_sub is not None and q_norm is not None:
            q_sub = q_norm(q_sub.reshape(-1, attn.head_dim)).reshape_as(q_sub)

        if getattr(attn, "rotary_emb", None) is not None:
            try:
                q_dummy = k.new_zeros((k.shape[0], attn.head_dim))
                _, k = attn.rotary_emb(positions, q_dummy, k)
                if num_logits > 0 and q_sub is not None:
                    k_dummy = q_sub.new_zeros((q_sub.shape[0], attn.head_dim))
                    q_sub, _ = attn.rotary_emb(positions[logit_indices], q_sub, k_dummy)
            except (ValueError, RuntimeError, AssertionError):
                return _dense_fallback_from_pre_res()

        if not store_kv_only_for_sparse_last_layer(
            attn.attn,
            k,
            v,
            forward_batch,
            num_kv_heads=attn.num_kv_heads,
            head_dim=attn.head_dim,
        ):
            return _dense_fallback_from_pre_res()

        if num_logits == 0:
            return pre_res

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
            window_left=getattr(attn.attn, "sliding_window_size", -1),
            logit_cap=float(getattr(attn.attn, "logit_cap", 0.0) or 0.0),
            kv_prefix_reader=prefix_reader,
        )
        if attn_sub is None:
            return _dense_fallback_from_pre_res()

        o_sub, _ = attn.o_proj(attn_sub)
        res_mid = pre_res[logit_indices] + o_sub
        mlp_out = layer.mlp(layer.post_attention_layernorm(res_mid), forward_batch=None)
        final_sub = self.norm(res_mid + mlp_out)
        out_hidden = pre_res.clone()
        out_hidden[logit_indices] = final_sub
        return out_hidden

    # If this function is called, it should always initialize KV cache scale
    # factors (or else raise an exception). Thus, handled exceptions should
    # make sure to leave KV cache scale factors in a known good (dummy) state
    def load_kv_cache_scales(self, quantization_param_path: str) -> None:
        tp_rank, tp_size = self._kv_cache_parallel_layout
        for layer_idx, scaling_factor in kv_cache_scales_loader(
            quantization_param_path,
            tp_rank,
            tp_size,
            self.config.num_hidden_layers,
            self.config.__class__.model_type,
        ):
            if not isinstance(self.layers[layer_idx], nn.Identity):
                layer_self_attn = self.layers[layer_idx].self_attn
            if hasattr(layer_self_attn.attn, "k_scale"):
                layer_self_attn.attn.k_scale = scaling_factor
                layer_self_attn.attn.v_scale = scaling_factor
            else:
                raise RuntimeError(
                    "Self attention has no KV cache scaling factor attribute!"
                )


class Qwen2ForCausalLM(nn.Module):
    # Startup weight-loading overlap; a subclass does not inherit it.
    supports_startup_weight_overlap = True

    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }

    # BitandBytes specific attributes
    default_bitsandbytes_target_modules = [
        ".gate_proj.",
        ".down_proj.",
        ".up_proj.",
        ".q_proj.",
        ".k_proj.",
        ".v_proj.",
        ".o_proj.",
    ]
    bitsandbytes_stacked_params_mapping = {
        # shard_name, weight_name, index
        "q_proj": ("qkv_proj", 0),
        "k_proj": ("qkv_proj", 1),
        "v_proj": ("qkv_proj", 2),
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
    }

    def __init__(
        self,
        config: Qwen2Config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.pp_group = get_parallel().pp_group
        self.config = config
        self.quant_config = quant_config
        self.model = Qwen2Model(
            config, quant_config=quant_config, prefix=add_prefix("model", prefix)
        )

        # handle the lm head on different pp ranks
        if self.pp_group.is_last_rank:
            if self.pp_group.world_size == 1 and config.tie_word_embeddings:
                self.lm_head = self.model.embed_tokens
            else:
                self.lm_head = ParallelLMHead(
                    config.vocab_size,
                    config.hidden_size,
                    quant_config=quant_config,
                    prefix=add_prefix("lm_head", prefix),
                )
        else:
            # ranks other than the last rank will have a placeholder layer
            self.lm_head = PPMissingLayer()

        self.logits_processor = LogitsProcessor(config)
        self.pooler = Pooler(pooling_type=PoolingType.LAST, normalize=True)
        # For EAGLE3 support
        self.capture_aux_hidden_states = False

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.embed_tokens

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor = None,
        get_embedding: bool = False,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> torch.Tensor:
        hidden_states = self.model(
            input_ids,
            positions,
            forward_batch,
            input_embeds,
            pp_proxy_tensors=pp_proxy_tensors,
            get_embedding=get_embedding,
        )
        aux_hidden_states = None
        if self.capture_aux_hidden_states:
            hidden_states, aux_hidden_states = hidden_states

        if self.pp_group.is_last_rank:
            if not get_embedding:
                return self.logits_processor(
                    input_ids,
                    hidden_states,
                    self.lm_head,
                    forward_batch,
                    aux_hidden_states,
                )
            else:
                return self.pooler(hidden_states, forward_batch)
        else:
            return hidden_states

    @property
    def start_layer(self):
        return self.model.start_layer

    @property
    def end_layer(self):
        return self.model.end_layer

    @supports_quantized_rl_reload
    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        from sglang.srt.environ import envs

        if envs.SGLANG_ENABLE_WEIGHT_LOADER_V2.get():
            return self._load_weights_v2(weights)
        return self._legacy_load_weights(weights)

    def _legacy_load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            ("qkv_proj", "q_proj", "q"),
            ("qkv_proj", "k_proj", "k"),
            ("qkv_proj", "v_proj", "v"),
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
        ]

        params_dict = dict(self.named_parameters())
        for name, loaded_weight in weights:
            layer_id = get_layer_id(name)
            if (
                layer_id is not None
                and hasattr(self.model, "start_layer")
                and (
                    layer_id < self.model.start_layer
                    or layer_id >= self.model.end_layer
                )
            ):
                continue

            if name == "model.embed_tokens.weight":
                if (
                    not hasattr(self, "pp_group") or self.pp_group.is_last_rank
                ) and self.config.tie_word_embeddings:
                    if "lm_head.weight" in params_dict:
                        param = params_dict["lm_head.weight"]
                        weight_loader = getattr(
                            param, "weight_loader", default_weight_loader
                        )
                        weight_loader(param, loaded_weight)

            if "rotary_emb.inv_freq" in name or "projector" in name:
                continue
            if "rotary_emb.cos_cached" in name or "rotary_emb.sin_cached" in name:
                # Models trained using ColossalAI may include these tensors in
                # the checkpoint. Skip them.
                continue
            if name.startswith("model.vision_tower") and name not in params_dict:
                continue

            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                mapped_name = name.replace(weight_name, param_name)
                # Skip loading extra bias for GPTQ models.
                if mapped_name.endswith(".bias") and mapped_name not in params_dict:
                    continue
                if mapped_name not in params_dict:
                    continue
                param = params_dict[mapped_name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                break
            else:
                # Skip loading extra bias for GPTQ models.
                if name.endswith(".bias") and name not in params_dict:
                    continue

                if name in params_dict.keys():
                    param = params_dict[name]
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    weight_loader(param, loaded_weight)
                else:
                    logger.warning(f"Parameter {name} not found in params_dict")

    def _load_weights_v2(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> set[str]:
        """AutoWeightsLoader-based weight loading.

        Stacked params (qkv_proj, gate_up_proj) are handled by module-local
        load_weights on Qwen2Attention and Qwen2MLP via walker delegation.
        Quantization is handled entirely inside param.weight_loader.
        """
        from sglang.srt.model_loader.auto_loader import (
            AutoWeightsLoader,
            filter_pp_weights,
        )

        # 1. PP layer filter: drop layers outside this rank's range.
        if hasattr(self.model, "start_layer"):
            weights = filter_pp_weights(
                weights, self.model.start_layer, self.model.end_layer
            )

        # 2. Tied embeddings: skip lm_head from walker; we copy from
        #    embed_tokens after loading completes.
        skip_prefixes = []
        if self.config.tie_word_embeddings:
            skip_prefixes.append("lm_head.")

        # 3. Walk the module tree.
        loader = AutoWeightsLoader(
            self,
            skip_prefixes=skip_prefixes,
            skip_substrs=["projector", "model.vision_tower"],
            ignore_unexpected_suffixes=[".bias", ".kv_scale"],
        )
        loaded = loader.load_weights(weights)

        # 4. Tied embedding post-copy: replicate embed_tokens → lm_head.
        if self.config.tie_word_embeddings:
            params_dict = dict(self.named_parameters())
            if "lm_head.weight" in params_dict:
                embed = dict(self.model.named_parameters()).get("embed_tokens.weight")
                if embed is not None:
                    lm_head = params_dict["lm_head.weight"]
                    wl = getattr(lm_head, "weight_loader", default_weight_loader)
                    wl(lm_head, embed.data)
                    loaded.add("lm_head.weight")

        return loaded

    def get_embed_and_head(self):
        return self.model.embed_tokens.weight, self.lm_head.weight

    def set_embed_and_head(self, embed, head):
        del self.model.embed_tokens.weight
        del self.lm_head.weight
        self.model.embed_tokens.weight = embed
        self.lm_head.weight = head
        current_platform.empty_cache()
        current_platform.synchronize()

    def load_kv_cache_scales(self, quantization_param_path: str) -> None:
        self.model.load_kv_cache_scales(quantization_param_path)

    def set_eagle3_layers_to_capture(self, layer_ids: Optional[List[int]] = None):
        if not self.pp_group.is_last_rank:
            return

        self.capture_aux_hidden_states = True
        if layer_ids is None:
            num_layers = self.config.num_hidden_layers
            self.model.layers_to_capture = [
                2,
                num_layers // 2,
                num_layers - 3,
            ]  # Specific layers for EAGLE3 support
        else:
            self.model.layers_to_capture = [val + 1 for val in layer_ids]


EntryClass = Qwen2ForCausalLM
