"""SGLang `HookRegistry` fused dense W4A4 MLP and post-norm FFN hooks."""

from __future__ import annotations

import inspect
import logging
import os

import torch

from ...ops.w4a4 import (
    can_run_w4a4_mlp_postnorm,
    can_run_w4a4_mlp_prenorm,
    w4a4_mlp_postnorm,
    w4a4_mlp_prenorm,
)
from ...ops.w4a16 import can_run_w4a16_postnorm_res, w4a16_linear_postnorm_res
from ...workspace import T4A_MAX_M, is_sm120_device

logger = logging.getLogger(__name__)
_SM120_DEV_CACHE: dict[int, bool] = {}
_LOGGED_EVENTS: set[str] = set()
_W4A4_MAX_M: int = T4A_MAX_M


def _is_sm120_cached(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    idx = 0 if device.index is None else int(device.index)
    res = _SM120_DEV_CACHE.get(idx)
    if res is None:
        res = is_sm120_device(device)
        _SM120_DEV_CACHE[idx] = res
    return res


def _log_once(tag: str, msg: str, *args) -> None:
    if tag not in _LOGGED_EVENTS:
        _LOGGED_EVENTS.add(tag)
        logger.info("[blackwell-nvfp4] " + msg, *args)


def _flag(name: str, legacy: str = "", default: str = "1") -> bool:
    val = os.environ.get(name)
    if val is None and legacy:
        val = os.environ.get(legacy)
    if val is None:
        val = default
    return val.strip().lower() in ("1", "true", "yes", "on")


def _can_run_sglang_prenorm_mlp(mlp: torch.nn.Module, x: torch.Tensor) -> bool:
    cached = getattr(mlp, "_bw_prenorm_mlp_ok", None)
    if cached is not None:
        return bool(cached) and x.dtype == torch.bfloat16 and int(x.shape[1]) == mlp._bw_prenorm_h
    gu = getattr(mlp, "gate_up_proj", None)
    dn = getattr(mlp, "down_proj", None)
    if gu is None or dn is None:
        mlp._bw_prenorm_mlp_ok = False
        return False
    if getattr(dn, "tp_size", 1) != 1:
        mlp._bw_prenorm_mlp_ok = False
        return False
    if not (
        hasattr(gu, "weight_scale_interleaved")
        and hasattr(dn, "weight_scale_interleaved")
        and hasattr(gu, "input_scale_inv")
        and hasattr(dn, "input_scale_inv")
        and hasattr(gu, "alpha")
        and hasattr(dn, "alpha")
        and getattr(gu, "bias", None) is None
        and getattr(dn, "bias", None) is None
        and getattr(gu, "weights_padding_cols", 0) == 0
        and getattr(dn, "weights_padding_cols", 0) == 0
    ):
        mlp._bw_prenorm_mlp_ok = False
        return False
    ok = can_run_w4a4_mlp_prenorm(
        x,
        gu.weight,
        dn.weight,
        gu_sf=gu.weight_scale_interleaved,
        dn_sf=dn.weight_scale_interleaved,
        max_m=_W4A4_MAX_M,
    )
    if ok:
        mlp._bw_prenorm_mlp_ok = True
        mlp._bw_prenorm_h = int(x.shape[1])
    elif x.dtype == torch.bfloat16 and x.is_cuda and 1 <= int(x.shape[0]) <= _W4A4_MAX_M:
        mlp._bw_prenorm_mlp_ok = False
    return ok


def _around_prenorm_mlp_forward(original_fn, self, x: torch.Tensor, *args, **kwargs):
    # Fast-path exit for M > _W4A4_MAX_M (prefill / encoder batches) before any attribute lookups.
    if (
        isinstance(x, torch.Tensor)
        and x.ndim == 2
        and 1 <= int(x.shape[0]) <= _W4A4_MAX_M
        and _is_sm120_cached(x.device)
        and _can_run_sglang_prenorm_mlp(self, x)
    ):
        gu = self.gate_up_proj
        dn = self.down_proj
        _log_once(
            "sglang_mlp_prenorm",
            "Dispatched torch.ops.blackwell_nvfp4.w4a4_mlp_prenorm in SGLang (M=%d, H=%d, I=%d).",
            int(x.shape[0]),
            int(x.shape[1]),
            int(dn.weight.shape[1]) * 2,
        )
        return w4a4_mlp_prenorm(
            x,
            gu.weight.data,
            gu.weight_scale_interleaved.data,
            gu.alpha.data,
            gu.input_scale_inv.data,
            dn.weight.data,
            dn.weight_scale_interleaved.data,
            dn.alpha.data,
            dn.input_scale_inv.data,
        )
    return original_fn(self, x, *args, **kwargs)


def _can_run_postnorm_ffn(layer: torch.nn.Module, x: torch.Tensor) -> bool:
    mlp = getattr(layer, "mlp", None)
    if mlp is None:
        return False
    gu = getattr(mlp, "gate_up_proj", None)
    dn = getattr(mlp, "down_proj", None)
    if gu is None or dn is None or getattr(dn, "tp_size", 1) != 1:
        return False
    if not (
        hasattr(layer, "post_attention_layernorm")
        and hasattr(layer, "post_ffn_norm")
        and hasattr(gu, "weight_scale_interleaved")
        and hasattr(dn, "weight_scale_interleaved")
        and hasattr(gu, "input_scale_inv")
        and hasattr(dn, "input_scale_inv")
        and getattr(gu, "bias", None) is None
        and getattr(dn, "bias", None) is None
    ):
        return False
    return can_run_w4a4_mlp_postnorm(
        x,
        gu.weight,
        dn.weight,
        gu_sf=gu.weight_scale_interleaved,
        dn_sf=dn.weight_scale_interleaved,
        max_m=_W4A4_MAX_M,
    )


def _attn_supports_pre_o_proj(attn_mod: torch.nn.Module) -> bool:
    cached = getattr(attn_mod, "_bw_supports_pre_o_proj", None)
    if cached is not None:
        return bool(cached)
    try:
        sig = inspect.signature(attn_mod.forward)
        supported = "return_pre_o_proj" in sig.parameters
    except (TypeError, ValueError):
        supported = False
    try:
        setattr(attn_mod, "_bw_supports_pre_o_proj", supported)
    except Exception:
        pass
    return supported


def _around_muse_decoder_layer_forward(
    original_fn,
    self,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    forward_batch,
):
    use_t4a = _flag("BLACKWELL_NVFP4_MLP", "MUSE_TURBO_SM120_MLP_T4A", "1")
    use_t4c = _flag("BLACKWELL_NVFP4_W4A16", "MUSE_TURBO_SM120_W4A16_T4C", "1")
    if not (use_t4a or use_t4c) or not _is_sm120_cached(hidden_states.device):
        return original_fn(self, positions, hidden_states, forward_batch)

    residual = hidden_states
    normed = self.input_layernorm(hidden_states)

    o_proj = getattr(self.self_attn, "o_proj", None)
    post_attn_norm = getattr(self, "post_attn_norm", None)
    if (
        use_t4c
        and o_proj is not None
        and post_attn_norm is not None
        and hasattr(o_proj, "_bw_raw_w")
        and getattr(o_proj, "tp_size", 1) == 1
        and getattr(o_proj, "bias", None) is None
        and _attn_supports_pre_o_proj(self.self_attn)
    ):
        attn_out = self.self_attn(positions, normed, forward_batch, return_pre_o_proj=True)
        if can_run_w4a16_postnorm_res(attn_out, o_proj._bw_raw_w, o_proj._bw_raw_ws, residual):
            eps = float(getattr(post_attn_norm, "variance_epsilon", getattr(post_attn_norm, "eps", 1e-5)))
            hidden_states = w4a16_linear_postnorm_res(
                attn_out,
                o_proj._bw_raw_w,
                o_proj._bw_raw_ws,
                o_proj._bw_raw_wgs,
                post_attn_norm.weight.data,
                residual,
                eps,
            )
        else:
            out, _ = o_proj(attn_out)
            hidden_states = residual + post_attn_norm(out)
    else:
        hidden_states = self.self_attn(positions, normed, forward_batch)
        hidden_states = residual + self.post_attn_norm(hidden_states)

    if use_t4a and _can_run_postnorm_ffn(self, hidden_states):
        gu = self.mlp.gate_up_proj
        dn = self.mlp.down_proj
        pre_norm = self.post_attention_layernorm
        post_norm = self.post_ffn_norm
        pre_eps = float(getattr(pre_norm, "variance_epsilon", getattr(pre_norm, "eps", 1e-5)))
        post_eps = float(getattr(post_norm, "variance_epsilon", getattr(post_norm, "eps", 1e-5)))
        _log_once(
            "sglang_mlp_postnorm",
            "Dispatched torch.ops.blackwell_nvfp4.w4a4_mlp_postnorm in SGLang (M=%d, H=%d, I=%d).",
            int(hidden_states.shape[0]),
            int(hidden_states.shape[1]),
            int(dn.weight.shape[1]) * 2,
        )
        return w4a4_mlp_postnorm(
            hidden_states,
            pre_norm.weight.data,
            pre_eps,
            gu.weight.data,
            gu.weight_scale_interleaved.data,
            gu.alpha.data,
            gu.input_scale_inv.data,
            dn.weight.data,
            dn.weight_scale_interleaved.data,
            dn.alpha.data,
            dn.input_scale_inv.data,
            post_norm.weight.data,
            post_eps,
        )

    residual = hidden_states
    hidden_states = self.post_attention_layernorm(hidden_states)
    hidden_states = self.mlp(hidden_states)
    return residual + self.post_ffn_norm(hidden_states)


def register_mlp_hooks() -> None:
    """Attach `HookRegistry` AROUND hooks onto dense Qwen2, Qwen2Moe, Llama, and Muse MLPs."""
    global _W4A4_MAX_M
    if not _flag("BLACKWELL_NVFP4_MLP", "SM120_NVFP4_MLP", "1"):
        return
    _W4A4_MAX_M = min(
        T4A_MAX_M,
        int(
            os.environ.get(
                "BLACKWELL_NVFP4_MAX_M",
                os.environ.get("SM120_NVFP4_MAX_M", os.environ.get("MUSE_TURBO_T4A_MAX_M", "128")),
            )
        ),
    )

    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    for target in (
        "sglang.srt.models.qwen2.Qwen2MLP.forward",
        "sglang.srt.models.qwen3.Qwen3MLP.forward",
        "sglang.srt.models.qwen2_moe.Qwen2MoeMLP.forward",
        "sglang.srt.models.llama.LlamaMLP.forward",
    ):
        HookRegistry.register(target, _around_prenorm_mlp_forward, HookType.AROUND, required=False)

    HookRegistry.register(
        "sglang.srt.models.muse_glimmer.MuseGlimmerDecoderLayer.forward",
        _around_muse_decoder_layer_forward,
        HookType.AROUND,
        required=False,
    )
