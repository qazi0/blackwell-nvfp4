"""SGLang `HookRegistry` fused dense W4A4 MLP and post-norm FFN hooks."""

from __future__ import annotations

import ast
import importlib
import importlib.util
import inspect
import logging
import os
import sys
import weakref
from typing import Optional

import torch

from ...ops import w4a4 as _w4a4_ops
from ...ops.w4a4 import (
    can_run_w4a4_mlp_postnorm,
    can_run_w4a4_mlp_prenorm,
    w4a4_mlp_postnorm,
    w4a4_mlp_prenorm,
)
from ...ops.w4a16 import can_run_w4a16_postnorm_res, w4a16_linear_postnorm_res
from ...workspace import T4A_MAX_K, T4A_MAX_M, is_sm120_device

logger = logging.getLogger(__name__)
_SM120_DEV_CACHE: dict[int, bool] = {}
_LOGGED_EVENTS: set[str] = set()
_W4A4_MAX_M: int = T4A_MAX_M
_MOE_LAST_BLOCK_BY_TYPE: dict[str, "weakref.ref"] = {}
_MOE_PREFETCH_SCRATCH: dict[tuple[int, int, int], tuple[torch.Tensor, torch.Tensor]] = {}
_W4A4_CPP_PRENORM_FN = getattr(_w4a4_ops, "w4a4_mlp_prenorm_fused_c", None)
_W4A4_CPP_POSTNORM_FN = getattr(_w4a4_ops, "w4a4_mlp_postnorm_fused_c", None)
_TRUTHY_ENV: frozenset[str] = frozenset(("1", "true", "True", "TRUE", "yes", "Yes", "YES", "on", "On", "ON"))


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


def _try_import_v03_op(mod_name: str):
    full_name = f"blackwell_nvfp4.ops.{mod_name}"
    mod = sys.modules.get(full_name)
    if mod is not None:
        return mod
    try:
        return importlib.import_module(full_name)
    except Exception:
        return None


def _has_native_op(op_name: str) -> bool:
    ns = getattr(getattr(torch, "ops", None), "blackwell_nvfp4", None)
    return ns is not None and hasattr(ns, op_name)


def try_fused_add_rmsnorm_fp4_quant(
    x: torch.Tensor,
    residual: torch.Tensor,
    norm_w: torch.Tensor,
    scale_inv: torch.Tensor,
    eps: float,
):
    """Run single-pass Residual Add + RMSNorm + NVFP4 Quantize when enabled and eligible."""
    if not _flag("BLACKWELL_NVFP4_FUSED_ADD_NORM_FP4", "", "1"):
        return None
    if not _has_native_op("fused_add_rmsnorm_fp4_quant"):
        return None
    w4a4_mod = _try_import_v03_op("w4a4")
    if w4a4_mod is None or not hasattr(w4a4_mod, "can_run_fused_add_rmsnorm_fp4_quant"):
        return None
    if not w4a4_mod.can_run_fused_add_rmsnorm_fp4_quant(x, residual, norm_w, max_m=_W4A4_MAX_M):
        return None
    _log_once(
        "sglang_fused_add_norm_fp4",
        "Dispatched SM120a fused_add_rmsnorm_fp4_quant in SGLang (M=%d, H=%d).",
        int(x.shape[0]),
        int(x.shape[1]),
    )
    return w4a4_mod.fused_add_rmsnorm_fp4_quant(x, residual, norm_w, scale_inv, float(eps))


def run_moe_pdl_router_glue(
    hidden_states: torch.Tensor,
    router_w: torch.Tensor,
    top_k: int,
    *,
    router_bias=None,
    correction_bias=None,
    shared_gate_w=None,
    shared_gate_scale: float = 1.0,
    routed_scaling_factor: float = 1.0,
    nvfp4_global_scale=None,
    scoring_mode: int = 0,
    renormalize: bool = True,
    quant_mode: int = 0,
    num_shared_append: int = 0,
    out_buffers=None,
):
    """Run SM120a MoE PDL router + shared gate + TopK + permute + quant around FlashInfer b12x."""
    if not _flag("BLACKWELL_NVFP4_MOE_GLUE", "", "1") or not _has_native_op(
        "moe_router_topk_shared_permute_quant"
    ):
        return None
    moe_mod = _try_import_v03_op("moe_glue")
    if moe_mod is None:
        return None
    m, h = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    e = int(router_w.shape[0])
    if not moe_mod.is_moe_glue_eligible(m, h, e, top_k, num_shared_append):
        return None
    _log_once(
        "sglang_moe_router_pdl",
        "Dispatched SM120a moe_router_topk_shared_permute_quant (M=%d, H=%d, E=%d, K=%d).",
        m,
        h,
        e,
        top_k,
    )
    return moe_mod.moe_router_topk_shared_permute_quant(
        hidden_states,
        router_w,
        top_k=top_k,
        router_bias=router_bias,
        correction_bias=correction_bias,
        shared_gate_w=shared_gate_w,
        shared_gate_scale=shared_gate_scale,
        routed_scaling_factor=routed_scaling_factor,
        nvfp4_global_scale=nvfp4_global_scale,
        scoring_mode=scoring_mode,
        renormalize=renormalize,
        quant_mode=quant_mode,
        num_shared_append=num_shared_append,
        out_buffers=out_buffers,
    )


def run_moe_pdl_finalize_glue(
    routed_out: torch.Tensor,
    m: int,
    k_eff: int,
    *,
    inv_perm=None,
    topk_weights=None,
    shared_out=None,
    shared_gate=None,
    residual=None,
    norm_w=None,
    eps: float = 1e-6,
    residual_out=None,
):
    """Run SM120a MoE PDL finalize + shared gate + residual + optional next RMSNorm."""
    if not _flag("BLACKWELL_NVFP4_MOE_GLUE", "", "1") or not _has_native_op(
        "moe_finalize_shared_res_norm"
    ):
        return None
    moe_mod = _try_import_v03_op("moe_glue")
    if moe_mod is None:
        return None
    _log_once(
        "sglang_moe_finalize_pdl",
        "Dispatched SM120a moe_finalize_shared_res_norm (M=%d, H=%d, K_eff=%d).",
        m,
        int(routed_out.shape[-1]),
        k_eff,
    )
    return moe_mod.moe_finalize_shared_res_norm(
        routed_out,
        M=m,
        k_eff=k_eff,
        inv_perm=inv_perm,
        topk_weights=topk_weights,
        shared_out=shared_out,
        shared_gate=shared_gate,
        residual=residual,
        norm_w=norm_w,
        eps=eps,
        residual_out=residual_out,
    )


def run_moe_cross_layer_prefetch(
    expert_weights_base: torch.Tensor,
    num_experts: int,
    expert_stride_bytes: int,
    prefetch_bytes_per_expert: int,
    *,
    hidden_states=None,
    next_router_w=None,
    next_router_bias=None,
    prefetch_k: int = 8,
    max_unique_experts: int = 16,
    max_total_bytes: int = 32 * 1024 * 1024,
):
    """Issue 100% lossless SM120a cross-layer TMA L2 expert weight prefetch."""
    if not _flag("BLACKWELL_NVFP4_MOE_PREFETCH", "", "1") or not _has_native_op(
        "moe_prefetch_experts_l2"
    ):
        return None
    moe_mod = _try_import_v03_op("moe_glue")
    if moe_mod is None:
        return None
    return moe_mod.moe_prefetch_experts_l2(
        expert_weights_base,
        num_experts=num_experts,
        expert_stride_bytes=expert_stride_bytes,
        prefetch_bytes_per_expert=prefetch_bytes_per_expert,
        max_total_bytes=max_total_bytes,
        hidden_states=hidden_states,
        next_router_w=next_router_w,
        next_router_bias=next_router_bias,
        prefetch_k=prefetch_k,
        max_unique_experts=max_unique_experts,
    )


def _try_run_teal_sparse_down_proj(
    mid_bf16: torch.Tensor,
    dn: torch.nn.Module,
    *,
    residual=None,
    force_self_draft_sparsity: Optional[float] = None,
):
    """Run opt-in TEAL block-16/64 sparse NVFP4 down_proj when explicitly enabled."""
    teal_mod = _try_import_v03_op("teal")
    if teal_mod is None:
        return None
    sparsity = (
        float(force_self_draft_sparsity)
        if force_self_draft_sparsity is not None
        else teal_mod.get_teal_sparsity_target()
    )
    if sparsity <= 0.0:
        return None
    if not (
        _has_native_op("teal_block_mask_and_quant")
        and _has_native_op("teal_sparse_w4a4_gemm")
        and hasattr(dn, "weight_scale_interleaved")
        and hasattr(dn, "alpha")
        and hasattr(dn, "input_scale_inv")
    ):
        return None
    m, k = int(mid_bf16.shape[0]), int(mid_bf16.shape[1])
    n = int(dn.weight.shape[0])
    if not teal_mod.is_teal_eligible(m, n, k, block_size=64):
        return None
    tau = float(getattr(dn, "_bw_teal_tau", 0.0))
    if tau <= 0.0:
        # Zero-host-sync CUDA-graph-safe fused quantile mask + parallel NVFP4 quantization.
        if not _has_native_op("teal_self_draft_mask_and_quant"):
            return None
        act_fp4, act_sf, _, active_ids, num_active, _ = teal_mod.teal_self_draft_mask_and_quant(
            mid_bf16, dn.input_scale_inv.data, target_sparsity=sparsity, block_size=64
        )
    else:
        act_fp4, act_sf, _, active_ids, num_active = teal_mod.teal_block_mask_and_quant(
            mid_bf16, dn.input_scale_inv.data, tau=tau, block_size=64
        )
    return teal_mod.teal_sparse_w4a4_gemm(
        act_fp4,
        act_sf,
        dn.weight.data,
        dn.weight_scale_interleaved.data,
        dn.alpha.data,
        active_ids,
        num_active,
        residual=residual,
    )


def _is_swiglu_mlp_module(mlp: torch.nn.Module) -> bool:
    """Strictly verify an MLP uses SwiGLU (`silu` + gated `gate_up_proj`).

    Rejects GeGLU (`Gemma4MLP` / `gelu_pytorch_tanh`) and non-gated squared-ReLU
    (`NemotronH` / `relu2`) even if a subclass inherits from a hooked base class.
    """
    cls_name = type(mlp).__name__.lower()
    for forbidden_cls in ("gemma", "nemotron", "relu", "geglu"):
        if forbidden_cls in cls_name:
            return False
    hidden_act = getattr(mlp, "hidden_act", getattr(mlp, "hidden_activation", None))
    if isinstance(hidden_act, str) and hidden_act.strip().lower() not in ("silu", "swiglu"):
        return False
    act_fn = getattr(mlp, "act_fn", None)
    if act_fn is not None:
        act_name = type(act_fn).__name__.lower()
        if any(bad in act_name for bad in ("gelu", "relu", "geglu", "quickgelu")):
            return False
        if "silu" not in act_name and "swiglu" not in act_name:
            return False
    return True


def _can_run_sglang_prenorm_mlp(mlp: torch.nn.Module, x: torch.Tensor) -> bool:
    cached = getattr(mlp, "_bw_prenorm_mlp_ok", None)
    if cached is not None:
        return bool(cached) and x.dtype == torch.bfloat16 and int(x.shape[1]) == mlp._bw_prenorm_h
    if not _is_swiglu_mlp_module(mlp):
        mlp._bw_prenorm_mlp_ok = False
        return False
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
        cpp_env = os.environ.get("BLACKWELL_NVFP4_CPP_FUSED_MLP")
        use_cpp_fused = (cpp_env is None) or (cpp_env in _TRUTHY_ENV) or (cpp_env.strip().lower() in ("1", "true", "yes", "on"))
        if use_cpp_fused and _W4A4_CPP_PRENORM_FN is not None and _has_native_op("w4a4_mlp_prenorm_fused_c"):
            _log_once(
                "sglang_mlp_prenorm_cpp",
                "Dispatched single-op C++ w4a4_mlp_prenorm_fused_c in SGLang (M=%d, H=%d, I=%d).",
                int(x.shape[0]),
                int(x.shape[1]),
                int(dn.weight.shape[1]) * 2,
            )
            return _W4A4_CPP_PRENORM_FN(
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

    # Native SM120a FP8 1x128 fused MLP path (Qwen4 / Cascade-3 FP8 dense layers, 1 <= M <= 64).
    # Fast-skip once a layer is known to be non-FP8-1x128 (zero per-step env/op overhead on W4A4/BF16 MLPs).
    if getattr(self, "_bw_fp8_mlp_elig", None) is not False:
        gu = getattr(self, "gate_up_proj", None)
        dn = getattr(self, "down_proj", None)
        if not (
            gu is not None
            and dn is not None
            and getattr(gu, "_bw_fp8_1x128_nk_ok", False)
            and getattr(dn, "_bw_fp8_1x128_nk_ok", False)
        ):
            # Only cache negative once weights are loaded (avoid prematurely caching before load).
            if gu is not None and getattr(gu, "weight", None) is not None and hasattr(gu, "weight_scale_interleaved"):
                self._bw_fp8_mlp_elig = False
        elif (
            isinstance(x, torch.Tensor)
            and x.ndim == 2
            and 1 <= int(x.shape[0]) <= 64
            and x.dtype == torch.bfloat16
            and _is_sm120_cached(x.device)
            and _flag("BLACKWELL_NVFP4_FP8", "", "1")
            and _is_swiglu_mlp_module(self)
            and _has_native_op("fp8_fused_gate_up_swiglu_quant")
            and _has_native_op("fp8_swapab_gemm")
            and _has_native_op("quant_bf16_to_fp8_1x128")
            and getattr(dn, "tp_size", 1) == 1
            and getattr(gu, "bias", None) is None
            and getattr(dn, "bias", None) is None
            and getattr(gu.weight, "element_size", lambda: 0)() == 1
            and getattr(dn.weight, "element_size", lambda: 0)() == 1
            and gu.weight.is_contiguous()
            and dn.weight.is_contiguous()
            and not hasattr(gu, "weight_scale_interleaved")
        ):
            fp8_mod = _try_import_v03_op("fp8")
            gu_ws = getattr(gu, "_bw_fp8_scale", getattr(gu, "weight_scale_inv", getattr(gu, "weight_scale", None)))
            dn_ws = getattr(dn, "_bw_fp8_scale", getattr(dn, "weight_scale_inv", getattr(dn, "weight_scale", None)))
            m, h = int(x.shape[0]), int(x.shape[1])
            i_dim = int(dn.weight.shape[1])
            if (
                fp8_mod is not None
                and isinstance(gu_ws, torch.Tensor)
                and isinstance(dn_ws, torch.Tensor)
                and gu_ws.is_cuda
                and dn_ws.is_cuda
                and gu_ws.dtype == torch.float32
                and dn_ws.dtype == torch.float32
                and gu_ws.ndim == 2
                and dn_ws.ndim == 2
                and fp8_mod.is_fp8_swapab_eligible(m, h, i_dim)
                and (h % 128) == 0
                and (i_dim % 128) == 0
                and int(gu.weight.shape[0]) == 2 * i_dim
                and int(gu.weight.shape[1]) == h
                and int(dn.weight.shape[0]) == h
                and tuple(gu_ws.shape) == ((2 * i_dim) // 128, h // 128)
                and tuple(dn_ws.shape) == ((h + 127) // 128, i_dim // 128)
            ):
                mlp_scratch = fp8_mod.get_fp8_mlp_scratch(x.device, m, h, i_dim)
                act_fp8 = mlp_scratch["act_fp8"]
                act_sc = mlp_scratch["act_sc"]
                x_c = x if x.is_contiguous() else x.contiguous()
                torch.ops.blackwell_nvfp4.quant_bf16_to_fp8_1x128(x_c, act_fp8, act_sc)
                gu_ws_c = gu_ws if gu_ws.is_contiguous() else gu_ws.contiguous()
                dn_ws_c = dn_ws if dn_ws.is_contiguous() else dn_ws.contiguous()
                mid_fp8, mid_sc = fp8_mod.fp8_fused_gate_up_swiglu_quant(
                    act_fp8,
                    act_sc,
                    gu.weight.data,
                    gu_ws_c,
                    block128_scale=True,
                    out_fp8=mlp_scratch["mid_fp8"],
                    out_scale=mlp_scratch["mid_sc"],
                )
                _log_once(
                    "sglang_fp8_fused_mlp",
                    "Dispatched SM120a FP8 1x128 fused MLP in SGLang (M=%d, H=%d, I=%d).",
                    m,
                    h,
                    i_dim,
                )
                return fp8_mod.fp8_swapab_gemm(
                    mid_fp8,
                    mid_sc,
                    dn.weight.data,
                    dn_ws_c,
                    scale_mode=fp8_mod.SCALE_MODE_BLOCK_1X128,
                    partials=mlp_scratch["partials"],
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
    # Delegate to the native overlay forward when sglang_overlays/python/muse_glimmer.py
    # already manages fused RMSNorm+qkv_gate, Attention-Bridge, T4A FFN, and M > 128
    # cuBLASLt prefill FFN so the plugin hook never shadows overlay optimizations.
    if (
        hasattr(self, "_use_t4a_ffn")
        or hasattr(self, "_use_t4c_o_proj")
        or int(hidden_states.shape[0]) > _W4A4_MAX_M
    ):
        return original_fn(self, positions, hidden_states, forward_batch)

    use_t4a = _flag("BLACKWELL_NVFP4_MLP", "MUSE_TURBO_SM120_MLP_T4A", "1")
    use_t4c = _flag("BLACKWELL_NVFP4_W4A16", "MUSE_TURBO_SM120_W4A16_T4C", "1")
    use_cpp_fused = _flag("BLACKWELL_NVFP4_CPP_FUSED_MLP", "", "1")
    use_attn_bridge = _flag("BLACKWELL_NVFP4_ATTN_BRIDGE", "", "1")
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
        # Attention-Bridge single-pass fusion: o_proj + post_attn_norm + residual + FFN pre_norm + NVFP4 quant
        # feeding directly into w4a4_mlp_postnorm_from_fp4_fused_c (zero [M, H] BF16 round-trip!).
        if (
            use_attn_bridge
            and use_t4a
            and _has_native_op("w4a16_gemm_postnorm_res_rmsnorm_fp4_quant")
            and _has_native_op("w4a4_mlp_postnorm_from_fp4_fused_c")
            and _can_run_postnorm_ffn(self, residual)
        ):
            w4a16_mod = _try_import_v03_op("w4a16")
            w4a4_mod = _try_import_v03_op("w4a4")
            pre_norm = self.post_attention_layernorm
            if (
                w4a16_mod is not None
                and w4a4_mod is not None
                and hasattr(w4a16_mod, "can_run_w4a16_postnorm_res_rmsnorm_fp4_quant")
                and w4a16_mod.can_run_w4a16_postnorm_res_rmsnorm_fp4_quant(
                    attn_out, o_proj._bw_raw_w, o_proj._bw_raw_ws, residual, pre_norm.weight.data
                )
            ):
                gu = self.mlp.gate_up_proj
                dn = self.mlp.down_proj
                post_norm = self.post_ffn_norm
                pa_eps = float(getattr(post_attn_norm, "variance_epsilon", getattr(post_attn_norm, "eps", 1e-5)))
                pre_eps = float(getattr(pre_norm, "variance_epsilon", getattr(pre_norm, "eps", 1e-5)))
                post_eps = float(getattr(post_norm, "variance_epsilon", getattr(post_norm, "eps", 1e-5)))
                _log_once(
                    "sglang_attn_bridge_fused",
                    "Dispatched SM120a Attention-Bridge + w4a4_mlp_postnorm_from_fp4_fused_c (M=%d, H=%d).",
                    int(residual.shape[0]),
                    int(residual.shape[1]),
                )
                res_mid, act_fp4, act_sf = w4a16_mod.w4a16_linear_postnorm_res_rmsnorm_fp4_quant(
                    attn_out,
                    o_proj._bw_raw_w,
                    o_proj._bw_raw_ws,
                    o_proj._bw_raw_wgs,
                    post_attn_norm.weight.data,
                    residual,
                    pa_eps,
                    pre_norm.weight.data,
                    pre_eps,
                    gu.input_scale_inv.data,
                )
                return w4a4_mod.w4a4_mlp_postnorm_from_fp4_fused_c(
                    act_fp4,
                    act_sf,
                    res_mid,
                    gu.weight.data,
                    gu.weight_scale_interleaved.data,
                    gu.alpha.data,
                    dn.weight.data,
                    dn.weight_scale_interleaved.data,
                    dn.alpha.data,
                    dn.input_scale_inv.data,
                    post_norm.weight.data,
                    post_eps,
                )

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
        if use_cpp_fused and _has_native_op("w4a4_mlp_postnorm_fused_c"):
            w4a4_mod = _try_import_v03_op("w4a4")
            if w4a4_mod is not None and hasattr(w4a4_mod, "w4a4_mlp_postnorm_fused_c"):
                _log_once(
                    "sglang_mlp_postnorm_cpp",
                    "Dispatched single-op C++ w4a4_mlp_postnorm_fused_c in SGLang (M=%d, H=%d, I=%d).",
                    int(hidden_states.shape[0]),
                    int(hidden_states.shape[1]),
                    int(dn.weight.shape[1]) * 2,
                )
                return w4a4_mod.w4a4_mlp_postnorm_fused_c(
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


def _is_sparse_last_layer_struct_safe(layer: torch.nn.Module) -> bool:
    """Strictly verify a decoder layer matches standard pre-norm QKV self-attention + MLP.

    Fails closed on post-norm 4-norm layers (Gemma-4), k_eq_v attention, hybrid linear_attn /
    Mamba layers, or fused-quantization RMSNorm modules so zero-overlay Sparse L=last never
    diverges from exact dense prefill.
    """
    for forbidden_attr in (
        "post_feedforward_layernorm",
        "pre_feedforward_layernorm",
        "post_attn_norm",
        "post_ffn_norm",
        "layer_scalar",
        "linear_attn",
        "mamba",
        "mixer",
    ):
        if getattr(layer, forbidden_attr, None) is not None:
            return False
    attn = getattr(layer, "self_attn", None)
    mlp = getattr(layer, "mlp", None)
    in_ln = getattr(layer, "input_layernorm", None)
    post_ln = getattr(layer, "post_attention_layernorm", None)
    if attn is None or mlp is None or in_ln is None or post_ln is None:
        return False
    if bool(getattr(attn, "k_eq_v", False)) or bool(getattr(attn, "attention_k_eq_v", False)):
        return False
    if bool(getattr(attn, "attn_output_gate", False)) or bool(getattr(attn, "use_output_gate", False)):
        return False
    for req_attn in ("qkv_proj", "o_proj", "attn", "q_size", "kv_size", "scaling", "num_heads", "num_kv_heads", "head_dim"):
        if not hasattr(attn, req_attn):
            return False
    if (
        int(attn.q_size) != int(attn.num_heads) * int(attn.head_dim)
        or int(attn.kv_size) != int(attn.num_kv_heads) * int(attn.head_dim)
    ):
        return False
    for ln in (in_ln, post_ln):
        if (
            getattr(ln, "_fused_input_quant", None) is not None
            or getattr(ln, "fused_input_quant", None) is not None
            or getattr(ln, "quant_method", None) is not None
            or getattr(ln, "input_scale", None) is not None
            or bool(getattr(ln, "is_quant_fused", False))
        ):
            return False
    return True


def _plain_rmsnorm_fallback(norm_mod: torch.nn.Module, x_in: torch.Tensor) -> torch.Tensor:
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


def _execute_sparse_last_layer_from_pre_res(
    layer: torch.nn.Module,
    final_norm: torch.nn.Module,
    positions: torch.Tensor,
    pre_res: torch.Tensor,
    forward_batch,
    logit_indices: torch.Tensor,
    *,
    prefix_reader=None,
) -> torch.Tensor:
    """Bit-exact zero-overlay Sparse Final Layer (L=last) execution with exact dense fallback."""
    from ...ops.nvfp4_attn import (
        project_kv_zero_copy,
        project_q_and_gate_zero_copy,
        sparse_last_layer_single_query_attn,
        store_kv_only_for_sparse_last_layer,
    )

    attn = layer.self_attn
    num_logits = int(logit_indices.numel())
    normed_all = layer.input_layernorm(pre_res)

    def _call_mlp(mlp_mod, x_in: torch.Tensor, fb):
        try:
            return mlp_mod(x_in, forward_batch=fb)
        except TypeError:
            return mlp_mod(x_in)

    def _dense_fallback() -> torch.Tensor:
        attn_in = normed_all if isinstance(normed_all, torch.Tensor) else _plain_rmsnorm_fallback(layer.input_layernorm, pre_res)
        attn_out = attn(positions=positions, hidden_states=attn_in, forward_batch=forward_batch)
        if isinstance(attn_out, tuple):
            attn_out = attn_out[0]
        mid = pre_res + attn_out
        mlp_in = _plain_rmsnorm_fallback(layer.post_attention_layernorm, mid)
        mlp_all = _call_mlp(layer.mlp, mlp_in, forward_batch)
        if isinstance(mlp_all, tuple):
            mlp_all = mlp_all[0]
        return final_norm(mid + mlp_all)

    if not isinstance(normed_all, torch.Tensor):
        return _dense_fallback()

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
                return _dense_fallback()
            q_sub, _ = qg_pair
    else:
        qkv_out = attn.qkv_proj(normed_all)
        qkv = qkv_out[0] if isinstance(qkv_out, tuple) else qkv_out
        q_all, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
        if num_logits > 0:
            q_sub = q_all[logit_indices]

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
            return _dense_fallback()

    if not store_kv_only_for_sparse_last_layer(
        attn.attn,
        k,
        v,
        forward_batch,
        num_kv_heads=attn.num_kv_heads,
        head_dim=attn.head_dim,
    ):
        return _dense_fallback()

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
        return _dense_fallback()

    o_res = attn.o_proj(attn_sub)
    o_sub = o_res[0] if isinstance(o_res, tuple) else o_res
    res_mid = pre_res[logit_indices] + o_sub
    mlp_in_sub = _plain_rmsnorm_fallback(layer.post_attention_layernorm, res_mid)
    mlp_out = _call_mlp(layer.mlp, mlp_in_sub, None)
    if isinstance(mlp_out, tuple):
        mlp_out = mlp_out[0]
    final_sub = final_norm(res_mid + mlp_out)
    out_hidden = pre_res.clone()
    out_hidden[logit_indices] = final_sub
    return out_hidden


def _around_model_forward_sparse_last(
    original_fn,
    self,
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    forward_batch,
    *args,
    **kwargs,
):
    """Zero-overlay Exact Sparse Final Layer (L=last) prefill hook for stock SGLang models.

    Strictly fail-closed on decode, verify, CUDA graph capture, multimodal inputs,
    `return_logprob`, `return_hidden_states`, `capture_hidden_mode.is_full()`,
    `layers_to_capture`, pipeline parallelism, TP > 1, and non-standard last layers.
    Delegates immediately when a model overlay already implements `_try_sparse_last_layer`.
    """
    # Ultra-fast exit on decode / verify / draft steps before ANY env, attr, or import checks.
    fmode = getattr(forward_batch, "forward_mode", None)
    is_ext_fn = getattr(fmode, "is_extend", None)
    if not (callable(is_ext_fn) and is_ext_fn()):
        return original_fn(self, input_ids, positions, forward_batch, *args, **kwargs)

    input_embeds = args[0] if len(args) >= 1 else kwargs.get("input_embeds", None)
    pp_proxy_tensors = args[1] if len(args) >= 2 else kwargs.get("pp_proxy_tensors", None)
    get_embedding = bool(args[2]) if len(args) >= 3 else bool(kwargs.get("get_embedding", False))
    if (
        not _flag("BLACKWELL_NVFP4_SPARSE_LAST_LAYER", "", "1")
        or hasattr(self, "_try_sparse_last_layer")
        or getattr(forward_batch, "_bw_sparse_last_active", False)
        or input_embeds is not None
        or pp_proxy_tensors is not None
        or get_embedding
        or len(args) > 3
        or bool(getattr(forward_batch, "can_run_tbo", False))
    ):
        return original_fn(self, input_ids, positions, forward_batch, *args, **kwargs)

    # Extra explicit multimodal guard (vision/audio/video batches).
    mm_inputs = getattr(forward_batch, "mm_inputs", None)
    if mm_inputs is not None and any(x is not None for x in mm_inputs):
        return original_fn(self, input_ids, positions, forward_batch, *args, **kwargs)

    layers = getattr(self, "layers", None)
    embed_tokens = getattr(self, "embed_tokens", None)
    final_norm = getattr(self, "norm", None)
    if layers is None or embed_tokens is None or final_norm is None or len(layers) == 0:
        return original_fn(self, input_ids, positions, forward_batch, *args, **kwargs)

    if getattr(self, "layers_to_capture", None):
        return original_fn(self, input_ids, positions, forward_batch, *args, **kwargs)

    pp_group = getattr(self, "pp_group", None)
    if pp_group is not None and not (
        bool(getattr(pp_group, "is_first_rank", True)) and bool(getattr(pp_group, "is_last_rank", True))
    ):
        return original_fn(self, input_ids, positions, forward_batch, *args, **kwargs)

    start_layer = int(getattr(self, "start_layer", 0))
    end_layer = int(getattr(self, "end_layer", len(layers)))
    if start_layer != 0 or end_layer != len(layers) or end_layer <= 0:
        return original_fn(self, input_ids, positions, forward_batch, *args, **kwargs)

    last_idx = end_layer - 1
    last_layer = layers[last_idx]
    if not _is_sparse_last_layer_struct_safe(last_layer):
        return original_fn(self, input_ids, positions, forward_batch, *args, **kwargs)

    if not isinstance(input_ids, torch.Tensor) or input_ids.ndim == 0:
        return original_fn(self, input_ids, positions, forward_batch, *args, **kwargs)

    try:
        from ...ops.nvfp4_attn import (
            IdentityResidualNorm,
            build_dense_kv_prefix_reader,
            is_standard_rotary_emb_safe,
            resolve_sparse_last_layer_indices,
        )
    except Exception:
        return original_fn(self, input_ids, positions, forward_batch, *args, **kwargs)

    tp_size = 1
    try:
        from sglang.srt.runtime_context import get_parallel

        tp_size = int(get_parallel().tp_size)
    except Exception:
        tp_size = int(getattr(getattr(last_layer.self_attn, "o_proj", None), "tp_size", 1) or 1)

    num_tokens = int(input_ids.shape[0])
    logit_indices = resolve_sparse_last_layer_indices(
        forward_batch,
        num_tokens,
        last_layer_id=last_idx,
        layers_to_capture=(),
        get_embedding=False,
        is_last_pp_rank=True,
        tp_size=tp_size,
        enable=True,
    )
    if logit_indices is None:
        return original_fn(self, input_ids, positions, forward_batch, *args, **kwargs)

    if getattr(forward_batch, "out_cache_loc", None) is None:
        return original_fn(self, input_ids, positions, forward_batch, *args, **kwargs)
    if not (
        hasattr(getattr(forward_batch, "attn_backend", None), "kv_layers")
        or hasattr(getattr(forward_batch, "token_to_kv_pool", None), "set_kv_buffer")
    ):
        return original_fn(self, input_ids, positions, forward_batch, *args, **kwargs)

    attn = last_layer.self_attn
    if not is_standard_rotary_emb_safe(getattr(attn, "rotary_emb", None), positions):
        return original_fn(self, input_ids, positions, forward_batch, *args, **kwargs)

    prefix_reader = None
    if int(logit_indices.numel()) > 0:
        prefix_reader = build_dense_kv_prefix_reader(attn.attn, forward_batch)
        if prefix_reader is None:
            return original_fn(self, input_ids, positions, forward_batch, *args, **kwargs)

    # Detect SGLang layer convention BEFORE executing layer 0 (residual_batch vs (h, residual) tuple).
    use_residual_batch = hasattr(last_layer, "attn_boundary")
    residual_batch_mod = None
    if use_residual_batch:
        try:
            from sglang.srt.layers.layer_boundary.residual import batch as residual_batch_mod
        except Exception:
            return original_fn(self, input_ids, positions, forward_batch, *args, **kwargs)
    else:
        try:
            sig = inspect.signature(last_layer.forward)
            accepts_residual = "residual" in sig.parameters
        except (TypeError, ValueError):
            accepts_residual = False
        if not accepts_residual:
            return original_fn(self, input_ids, positions, forward_batch, *args, **kwargs)

    forward_batch._bw_sparse_last_active = True
    try:
        hidden_states = embed_tokens(input_ids)
        if use_residual_batch:
            residual_batch_mod.start(forward_batch)
            for i in range(start_layer, last_idx):
                hidden_states = layers[i](positions, hidden_states, forward_batch)
            pre_res = residual_batch_mod.final_norm(
                hidden_states, forward_batch, IdentityResidualNorm(), skip_empty=True
            )
        else:
            residual = None
            for i in range(start_layer, last_idx):
                out_i = layers[i](positions, hidden_states, forward_batch, residual)
                if isinstance(out_i, tuple) and len(out_i) == 2:
                    hidden_states, residual = out_i
                else:
                    hidden_states, residual = out_i, None
            pre_res = hidden_states if residual is None else (hidden_states + residual)

        _log_once(
            "sglang_zero_overlay_sparse_last",
            "Dispatched zero-overlay Exact Sparse L=last prefill on %s (T=%d -> B=%d).",
            type(self).__name__,
            num_tokens,
            int(logit_indices.numel()),
        )
        return _execute_sparse_last_layer_from_pre_res(
            last_layer,
            final_norm,
            positions,
            pre_res,
            forward_batch,
            logit_indices,
            prefix_reader=prefix_reader,
        )
    finally:
        forward_batch._bw_sparse_last_active = False


def _resolve_moe_next_prefetch_meta(block: torch.nn.Module) -> Optional[dict]:
    """Lazily resolve next MoE layer's contiguous weight slab and router for TMA L2 prefetch."""
    cached = getattr(block, "_bw_moe_prefetch_meta", None)
    if cached is not None:
        return None if cached is False else cached
    next_ref = getattr(block, "_bw_next_moe_block", None)
    next_block = next_ref() if callable(next_ref) else None
    if next_block is None or next_block is block:
        block._bw_moe_prefetch_meta = False
        return None

    # Locate contiguous 3D expert weight slab ([E, ...]) and router weight ([E, H]).
    experts_obj = getattr(next_block, "experts", getattr(next_block, "moe_block", next_block))
    w_base = getattr(experts_obj, "w13_weight", None)
    if w_base is None:
        w_base = getattr(experts_obj, "w1_weight", None)
    gate_obj = getattr(next_block, "gate", getattr(next_block, "router", None))
    router_w = getattr(gate_obj, "weight", None) if gate_obj is not None else None
    router_b = getattr(gate_obj, "bias", None) if gate_obj is not None else None

    if not (
        isinstance(w_base, torch.Tensor)
        and w_base.is_cuda
        and w_base.is_contiguous()
        and w_base.ndim >= 2
        and isinstance(router_w, torch.Tensor)
        and router_w.is_cuda
        and router_w.is_contiguous()
        and router_w.ndim == 2
        and router_w.dtype == torch.bfloat16
    ):
        block._bw_moe_prefetch_meta = False
        return None

    num_experts = int(w_base.shape[0])
    h_dim = int(router_w.shape[1])
    if (
        num_experts < 1
        or num_experts > 512
        or int(router_w.shape[0]) != num_experts
        or h_dim <= 0
        or (h_dim % 8) != 0
        or h_dim > 8192
    ):
        block._bw_moe_prefetch_meta = False
        return None

    expert_stride_bytes = int(w_base[0].numel() * w_base.element_size())
    if expert_stride_bytes <= 0:
        block._bw_moe_prefetch_meta = False
        return None

    max_prefetch_per_exp = int(os.environ.get("BLACKWELL_NVFP4_MOE_PREFETCH_BYTES", str(expert_stride_bytes)))
    prefetch_bytes = max(1, min(expert_stride_bytes, max_prefetch_per_exp))
    top_k_attr = getattr(next_block, "top_k", getattr(getattr(next_block, "topk", None), "top_k", 8))
    prefetch_k = max(1, min(num_experts, int(top_k_attr or 8)))
    max_unique = max(prefetch_k, min(num_experts, int(os.environ.get("BLACKWELL_NVFP4_MOE_PREFETCH_MAX_UNIQUE", "16"))))

    rb_f32 = None
    if (
        isinstance(router_b, torch.Tensor)
        and router_b.is_cuda
        and router_b.dtype == torch.float32
        and router_b.numel() == num_experts
    ):
        rb_f32 = router_b.data.contiguous()

    meta = {
        "w_base": w_base.data,
        "router_w": router_w.data,
        "router_bias": rb_f32,
        "num_experts": num_experts,
        "h_dim": h_dim,
        "expert_stride_bytes": expert_stride_bytes,
        "prefetch_bytes": prefetch_bytes,
        "prefetch_k": prefetch_k,
        "max_unique": max_unique,
    }
    block._bw_moe_prefetch_meta = meta
    return meta


def _get_moe_prefetch_scratch(
    device: torch.device,
    max_unique: int,
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    dev_idx = 0 if device.index is None else int(device.index)
    stream_id = (
        int(torch.cuda.current_stream(device).cuda_stream)
        if (device.type == "cuda" and torch.cuda.is_available())
        else 0
    )
    key = (dev_idx, stream_id, max_unique)
    bufs = _MOE_PREFETCH_SCRATCH.get(key)
    if bufs is not None:
        return bufs
    capturing = bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    if capturing:
        def_stream = (
            int(torch.cuda.default_stream(device).cuda_stream)
            if (device.type == "cuda" and torch.cuda.is_available())
            else 0
        )
        return _MOE_PREFETCH_SCRATCH.get((dev_idx, def_stream, max_unique)) or _MOE_PREFETCH_SCRATCH.get(
            (dev_idx, 0, max_unique)
        )
    expert_ids_buf = torch.empty((max_unique,), dtype=torch.int32, device=device)
    num_unique_buf = torch.empty((1,), dtype=torch.int32, device=device)
    bufs = (expert_ids_buf, num_unique_buf)
    _MOE_PREFETCH_SCRATCH[key] = bufs
    return bufs


def _maybe_issue_moe_cross_layer_prefetch(block: torch.nn.Module, hidden_states: torch.Tensor) -> bool:
    """Issue opt-in 100% lossless TMA L2 prefetch for the next MoE layer (default OFF)."""
    if not _flag("BLACKWELL_NVFP4_MOE_GLUE", "", "0"):
        return False
    if not (
        isinstance(hidden_states, torch.Tensor)
        and hidden_states.ndim == 2
        and hidden_states.is_cuda
        and hidden_states.dtype == torch.bfloat16
        and 1 <= int(hidden_states.shape[0]) <= 64
        and _is_sm120_cached(hidden_states.device)
        and _has_native_op("moe_prefetch_experts_l2")
    ):
        return False
    meta = _resolve_moe_next_prefetch_meta(block)
    if meta is None or int(hidden_states.shape[1]) != meta["h_dim"]:
        return False
    scratch = _get_moe_prefetch_scratch(hidden_states.device, meta["max_unique"])
    if scratch is None:
        return False
    moe_mod = _try_import_v03_op("moe_glue")
    if moe_mod is None:
        return False
    h_c = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
    expert_ids_buf, num_unique_buf = scratch
    moe_mod.moe_prefetch_experts_l2(
        meta["w_base"],
        num_experts=meta["num_experts"],
        expert_stride_bytes=meta["expert_stride_bytes"],
        prefetch_bytes_per_expert=meta["prefetch_bytes"],
        hidden_states=h_c,
        next_router_w=meta["router_w"],
        next_router_bias=meta["router_bias"],
        prefetch_k=meta["prefetch_k"],
        max_unique_experts=meta["max_unique"],
        expert_ids_buf=expert_ids_buf,
        num_unique_scratch=num_unique_buf,
    )
    _log_once(
        "sglang_moe_tma_prefetch",
        "Dispatched SM120a cross-layer MoE TMA L2 prefetch on %s (E=%d, K=%d, bytes=%d).",
        type(block).__name__,
        meta["num_experts"],
        meta["prefetch_k"],
        meta["prefetch_bytes"],
    )
    return True


def _ast_module_has_class_attr(
    mod_name: str,
    cls_name: str,
    attr_name: str,
    *,
    _depth: int = 0,
    _visited: Optional[set[tuple[str, str]]] = None,
) -> bool:
    """Zero-import AST check verifying `mod_name.cls_name` exists and exposes `attr_name`.

    Never executes `importlib.import_module` pre-fork (preserving zero pre-fork CUDA init).
    Ignores comments, docstrings, string literals, and `if TYPE_CHECKING:` blocks, and
    follows top-level class inheritance and `from ... import ...` aliases up to 3 hops.
    """
    if _depth > 3:
        return False
    if _visited is None:
        _visited = set()
    visit_key = (mod_name, cls_name)
    if visit_key in _visited:
        return False
    _visited.add(visit_key)

    loaded = sys.modules.get(mod_name)
    if loaded is not None:
        cls_obj = getattr(loaded, cls_name, None)
        return cls_obj is not None and hasattr(cls_obj, attr_name)
    try:
        spec = importlib.util.find_spec(mod_name)
    except (ImportError, ModuleNotFoundError, ValueError):
        return False
    if spec is None:
        return False
    origin = getattr(spec, "origin", None)
    if not (isinstance(origin, str) and origin.endswith(".py") and os.path.isfile(origin)):
        try:
            mod = importlib.import_module(mod_name)
            cls_obj = getattr(mod, cls_name, None)
            return cls_obj is not None and hasattr(cls_obj, attr_name)
        except Exception:
            return False
    try:
        with open(origin, "r", encoding="utf-8", errors="ignore") as f:
            src = f.read()
        tree = ast.parse(src, filename=origin)
    except (OSError, SyntaxError):
        return False

    classes: dict[str, ast.ClassDef] = {}
    imports: dict[str, tuple[str, str]] = {}
    aliases: dict[str, str] = {}

    def _resolve_import_mod(node: ast.ImportFrom) -> Optional[str]:
        if node.level == 0:
            return node.module
        pkg_parts = mod_name.split(".")
        is_pkg = bool(spec.submodule_search_locations)
        base_parts = pkg_parts if is_pkg else pkg_parts[:-1]
        up = node.level - 1
        if up > len(base_parts):
            return None
        prefix = base_parts[: len(base_parts) - up] if up > 0 else base_parts
        if node.module:
            prefix = prefix + node.module.split(".")
        return ".".join(prefix)

    def _is_type_checking_guard(test: ast.expr) -> bool:
        if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
            return True
        if isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING":
            return True
        return False

    def _collect(stmts: list[ast.stmt]) -> None:
        for stmt in stmts:
            if isinstance(stmt, ast.ClassDef):
                classes[stmt.name] = stmt
            elif isinstance(stmt, ast.ImportFrom):
                resolved_mod = _resolve_import_mod(stmt)
                if resolved_mod:
                    for al in stmt.names:
                        if al.name != "*":
                            imports[al.asname or al.name] = (resolved_mod, al.name)
            elif isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Name):
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name):
                        aliases[tgt.id] = stmt.value.id
            elif isinstance(stmt, ast.If) and not _is_type_checking_guard(stmt.test):
                _collect(stmt.body)
                _collect(stmt.orelse)

    _collect(tree.body)

    seen_alias: set[str] = set()
    cur_name = cls_name
    while cur_name in aliases and cur_name not in classes and cur_name not in seen_alias:
        seen_alias.add(cur_name)
        cur_name = aliases[cur_name]

    if cur_name in classes:
        cls_node = classes[cur_name]
        if attr_name == "__init__":
            return True
        for item in cls_node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == attr_name:
                return True
            if isinstance(item, ast.Assign):
                for tgt in item.targets:
                    if isinstance(tgt, ast.Name) and tgt.id == attr_name:
                        return True
        for base in cls_node.bases:
            base_name = (
                base.id
                if isinstance(base, ast.Name)
                else (base.attr if isinstance(base, ast.Attribute) else None)
            )
            if not base_name or base_name in ("object", "Module", "ABC", "LinearMethodBase"):
                continue
            if base_name in classes:
                if _ast_module_has_class_attr(
                    mod_name, base_name, attr_name, _depth=_depth + 1, _visited=_visited
                ):
                    return True
            elif base_name in imports:
                b_mod, b_cls = imports[base_name]
                if _ast_module_has_class_attr(
                    b_mod, b_cls, attr_name, _depth=_depth + 1, _visited=_visited
                ):
                    return True
        return False

    if cur_name in imports:
        imp_mod, imp_cls = imports[cur_name]
        return _ast_module_has_class_attr(
            imp_mod, imp_cls, attr_name, _depth=_depth + 1, _visited=_visited
        )

    return False


def _should_register_sglang_target(target: str) -> bool:
    """Guard optional SGLang HookRegistry targets to eliminate boot-log AttributeError tracebacks.

    When running inside a real SGLang installation (where `sglang.srt.models` is an importable
    package), parses the module's AST WITHOUT executing `importlib.import_module` pre-fork
    (preserving zero pre-fork CUDA initialization) to verify `cls_name` is a real top-level
    class/alias exposing `attr_name` (never false-matching comments, strings, or classes
    lacking `forward`). In stubbed CPU unit tests where `sglang.srt.models` has no package
    spec, returns True so HookRegistry registration tests continue to work.
    """
    parts = target.rsplit(".", 2)
    if len(parts) != 3:
        return True
    mod_name, cls_name, attr_name = parts
    try:
        if importlib.util.find_spec("sglang.srt.models") is None:
            return True
    except (ImportError, ModuleNotFoundError, ValueError):
        return True
    return _ast_module_has_class_attr(mod_name, cls_name, attr_name)


def register_mlp_hooks() -> None:
    """Attach `HookRegistry` AROUND hooks onto dense Qwen2/3/3.5, Llama, Muse MLPs, Sparse L=last, and MoE."""
    global _W4A4_MAX_M
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    def _reg(target: str, fn, hook_type) -> None:
        if _should_register_sglang_target(target):
            HookRegistry.register(target, fn, hook_type, required=False)

    if _flag("BLACKWELL_NVFP4_MLP", "SM120_NVFP4_MLP", "1"):
        _W4A4_MAX_M = min(
            T4A_MAX_M,
            int(
                os.environ.get(
                    "BLACKWELL_NVFP4_MAX_M",
                    os.environ.get("SM120_NVFP4_MAX_M", os.environ.get("MUSE_TURBO_T4A_MAX_M", "128")),
                )
            ),
        )

        for target in (
            "sglang.srt.models.qwen2.Qwen2MLP.forward",
            "sglang.srt.models.qwen3.Qwen3MLP.forward",
            "sglang.srt.models.qwen3_5.Qwen3_5MLP.forward",
            "sglang.srt.models.qwen3_next.Qwen3NextMLP.forward",
            "sglang.srt.models.qwen2_moe.Qwen2MoeMLP.forward",
            "sglang.srt.models.llama.LlamaMLP.forward",
        ):
            _reg(target, _around_prenorm_mlp_forward, HookType.AROUND)

        _reg(
            "sglang.srt.models.muse_glimmer.MuseGlimmerDecoderLayer.forward",
            _around_muse_decoder_layer_forward,
            HookType.AROUND,
        )

        # NOTE: Never call w4a4_warmup_cpp_scratch() here during register_mlp_hooks()!
        # SGLang runs register() inside parent HTTP server, tokenizer, and detokenizer
        # processes; touching CUDA there creates extra ~1.45 GB/process CUDA contexts
        # under CUDA_MODULE_LOADING=EAGER (~2.94 GB VRAM stolen from TP worker pools).
        # Worker-side weight loading in linear_hooks.py warms up C++ MLP scratch once per GPU.

    # Zero-overlay Exact Sparse Final Layer (L=last) prefill hook (default ON, strictly fail-closed).
    for target in (
        "sglang.srt.models.qwen2.Qwen2Model.forward",
        "sglang.srt.models.qwen3.Qwen3Model.forward",
        "sglang.srt.models.qwen3_5.Qwen3_5TextModel.forward",
        "sglang.srt.models.gemma4.Gemma4TextModel.forward",
        "sglang.srt.models.gemma4.Gemma4Model.forward",
        "sglang.srt.models.llama.LlamaModel.forward",
    ):
        _reg(target, _around_model_forward_sparse_last, HookType.AROUND)

    # Opt-in cross-layer MoE TMA L2 prefetch & PDL glue hook registration (forward path default OFF
    # via BLACKWELL_NVFP4_MOE_GLUE=0 until Phase 4D A/B benchmarking completes).
    def _after_moe_init(result, self, *args, **kwargs):
        try:
            self._bw_moe_pdl_glue_armed = True
            key = f"{type(self).__module__}.{type(self).__qualname__}"
            prev_ref = _MOE_LAST_BLOCK_BY_TYPE.get(key)
            prev_block = prev_ref() if prev_ref is not None else None
            if prev_block is not None and prev_block is not self:
                prev_lid = getattr(prev_block, "layer_id", None)
                cur_lid = getattr(self, "layer_id", None)
                if prev_lid is None or cur_lid is None or int(cur_lid) > int(prev_lid):
                    prev_block._bw_next_moe_block = weakref.ref(self)
                    prev_block._bw_moe_prefetch_meta = None
            _MOE_LAST_BLOCK_BY_TYPE[key] = weakref.ref(self)
        except Exception:
            pass
        return result

    def _around_moe_forward(original_fn, self, hidden_states, *args, **kwargs):
        out = original_fn(self, hidden_states, *args, **kwargs)
        moe_env = os.environ.get("BLACKWELL_NVFP4_MOE_GLUE")
        if moe_env is not None and (moe_env in _TRUTHY_ENV or moe_env.strip().lower() in ("1", "true", "yes", "on")):
            probe_h = out[0] if isinstance(out, tuple) and len(out) > 0 else out
            if not isinstance(probe_h, torch.Tensor) or probe_h.ndim != 2:
                probe_h = hidden_states
            _maybe_issue_moe_cross_layer_prefetch(self, probe_h)
        return out

    moe_classes = (
        "sglang.srt.models.qwen3_moe.Qwen3MoeSparseMoeBlock",
        "sglang.srt.models.qwen2_moe.Qwen2MoeSparseMoeBlock",
        "sglang.srt.models.qwen4_moe.Qwen4MoeSparseMoeBlock",
        "sglang.srt.models.nemotron_h.NemotronHMoE",
        "sglang.srt.models.nemotron_h.NemotronHMOE",
        "sglang.srt.models.deepseek_v2.DeepseekV2MoE",
        "sglang.srt.layers.moe.fused_moe_triton.layer.FusedMoE",
    )
    for cls_path in moe_classes:
        _reg(f"{cls_path}.__init__", _after_moe_init, HookType.AFTER)
        _reg(f"{cls_path}.forward", _around_moe_forward, HookType.AROUND)
