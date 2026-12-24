"""Drop-in vLLM `NvFp4LinearKernel` subclasses for Blackwell SM120a.

Consumes vLLM's exact in-memory NVFP4 weight & 128x4 swizzled blockscale layout
(`layer.weight`, `layer.weight_scale`, `layer.alpha`, `layer.input_global_scale_inv`)
with zero weight repacking and clean fallback to vLLM's CUTLASS / Marlin kernels
for M > layer_max_m (128 for N <= 8192, 64 for N > 8192) or unaligned shapes.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
from typing import Optional

import torch

from ...ops.w4a4 import can_run_w4a4_linear, w4a4_linear
from ...ops.w4a8 import can_run_w4a8_linear, w4a8_linear
from ...ops.w4a16 import can_run_w4a16_linear, w4a16_linear
from ...workspace import T4A_MAX_K, T4A_MAX_M, get_t4a_scratch, warmup


def _get_vllm_logger(name: str):
    try:
        from vllm.logger import init_logger

        return init_logger(name)
    except Exception:
        return logging.getLogger(name)


logger = _get_vllm_logger("vllm.plugins.blackwell_nvfp4.linear_kernel")
_LOGGED_EVENTS: set[str] = set()
_VLLM_CUSTOM_OP_REGISTERED = False
_VLLM_W4A16_CUSTOM_OP_REGISTERED = False
_VLLM_CUBLASLT_PREWARM_LOCK = threading.Lock()
_PREWARMED_VLLM_CUBLASLT_SHAPES: set[tuple[int, int, int, int]] = set()
_DEFAULT_VLLM_PREWARM_MS: tuple[int, ...] = (512, 4096, 8192)


def _prewarm_vllm_cublaslt_shapes(
    device: torch.device,
    n_out: int,
    k_in: int,
    clt_mod,
    *,
    m_buckets: tuple[int, ...] = _DEFAULT_VLLM_PREWARM_MS,
) -> int:
    """Deduplicated zero-alloc cuBLASLt heuristic boot pre-warm per unique (dev, M, N, K)."""
    if not _env_flag("BLACKWELL_NVFP4_CUBLASLT_PREWARM", "1"):
        return 0
    if (n_out % 16) != 0 or (k_in % 64) != 0 or n_out < 16 or k_in < 64:
        return 0
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return 0
    prewarm_fn = getattr(clt_mod, "cublaslt_nvfp4_prewarm_shapes", None)
    if not callable(prewarm_fn):
        return 0
    dev_idx = 0 if device.index is None else int(device.index)
    with _VLLM_CUBLASLT_PREWARM_LOCK:
        missing = [
            int(m)
            for m in m_buckets
            if (dev_idx, int(m), int(n_out), int(k_in)) not in _PREWARMED_VLLM_CUBLASLT_SHAPES
        ]
        if not missing:
            return 0
        for m_val in missing:
            _PREWARMED_VLLM_CUBLASLT_SHAPES.add((dev_idx, m_val, int(n_out), int(k_in)))
    shapes = [(m_val, int(n_out), int(k_in)) for m_val in missing]
    try:
        ret = prewarm_fn(device, shapes)
        if ret is not None and int(ret) < 0:
            raise RuntimeError(f"cublaslt_nvfp4_prewarm_shapes returned {ret}")
        return len(missing)
    except Exception:
        with _VLLM_CUBLASLT_PREWARM_LOCK:
            for m_val in missing:
                _PREWARMED_VLLM_CUBLASLT_SHAPES.discard((dev_idx, m_val, int(n_out), int(k_in)))
        return 0


def _env_flag(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


def _try_import_v03_op(mod_name: str):
    full_name = f"blackwell_nvfp4.ops.{mod_name}"
    mod = sys.modules.get(full_name)
    if mod is not None:
        return mod
    try:
        import importlib

        return importlib.import_module(full_name)
    except Exception:
        return None


def _has_native_op(op_name: str) -> bool:
    ns = getattr(getattr(torch, "ops", None), "blackwell_nvfp4", None)
    return ns is not None and hasattr(ns, op_name)


def _select_cublaslt_min_m() -> int:
    raw = os.environ.get("BLACKWELL_NVFP4_CUBLASLT_MIN_M", "129")
    try:
        return max(129, int(raw))
    except ValueError:
        return 129


def _screened_lmhead_mode() -> str:
    raw = os.environ.get("BLACKWELL_NVFP4_SCREENED_LMHEAD")
    if raw is None or raw == "off" or raw == "0":
        return "off"
    low = raw.strip().lower()
    if low in ("1", "true", "yes", "on"):
        return "ec_screen"
    if low == "csv":
        return "csv_decode"
    return low


def _select_csv_decode_max_m() -> int:
    raw = os.environ.get("BLACKWELL_NVFP4_CSV_DECODE_MAX_M", "8")
    try:
        return max(1, min(64, int(raw)))
    except ValueError:
        return 8


def _get_csv_lmhead_scratch(
    lm_head_module: torch.nn.Module,
    device: torch.device,
    m: int,
    c: int,
) -> Optional[dict[str, torch.Tensor]]:
    """Return reusable CUDA-graph-safe scratch for `csv_decode_lmhead` (zero per-step allocs)."""
    cache = getattr(lm_head_module, "_bw_csv_scratch_cache", None)
    dev_idx = 0 if device.index is None else int(device.index)
    is_cuda = device.type == "cuda" and torch.cuda.is_available()
    stream_id = int(torch.cuda.current_stream(device).cuda_stream) if is_cuda else 0
    key = (dev_idx, stream_id, m, c)
    if isinstance(cache, dict):
        buf = cache.get(key)
        if buf is not None:
            return buf
    capturing = bool(is_cuda and torch.cuda.is_current_stream_capturing())
    if capturing:
        return None
    buf = {
        "x_norm": torch.empty((m,), dtype=torch.float32, device=device),
        "seed_best_id": torch.empty((m,), dtype=torch.int32, device=device),
        "seed_best_logit": torch.empty((m,), dtype=torch.float32, device=device),
        "active_mask": torch.empty((m, c), dtype=torch.uint8, device=device),
        "cluster_best_id": torch.empty((m, c), dtype=torch.int32, device=device),
        "cluster_best_logit": torch.empty((m, c), dtype=torch.float32, device=device),
        "out_token": torch.empty((m,), dtype=torch.int32, device=device),
        "out_logit": torch.empty((m,), dtype=torch.float32, device=device),
        "num_active_clusters": torch.empty((m,), dtype=torch.int32, device=device),
    }
    if not isinstance(cache, dict):
        cache = {}
        try:
            lm_head_module._bw_csv_scratch_cache = cache
        except Exception:
            return buf
    cache[key] = buf
    return buf


def apply_vllm_vocab_topk_or_screened(
    hidden_or_logits: torch.Tensor,
    *,
    lm_head_module: Optional[torch.nn.Module] = None,
    softcap: float = 0.0,
    logit_scale: float = 1.0,
    seed_reordered_ids: Optional[torch.Tensor] = None,
):
    """Drop-in vLLM helper dispatching certified EC-Screen/CSV-Decode or logit_softcap_topk64.

    When `lm_head_module` is passed, `hidden_or_logits` are hidden states `[M, H]` and this
    helper NEVER falls through to `logit_softcap_topk64` (returns `None` when disabled or
    unprepared). Only when `lm_head_module is None` (pre-computed `[M, V]` logits) is
    `logit_softcap_topk64` dispatched.
    """
    if lm_head_module is not None:
        mode = _screened_lmhead_mode()
        if mode in ("ec_screen", "csv_decode"):
            if getattr(lm_head_module, "bias", None) is not None or float(logit_scale) <= 0.0:
                return None
            scr_mod = _try_import_v03_op("screened_lmhead")
            if (
                scr_mod is not None
                and hidden_or_logits.ndim == 2
                and hidden_or_logits.dtype == torch.bfloat16
            ):
                if (
                    mode == "ec_screen"
                    and _has_native_op("ec_screen_lmhead")
                    and hasattr(lm_head_module, "_bw_ec_w_fp4")
                ):
                    m, h = int(hidden_or_logits.shape[0]), int(hidden_or_logits.shape[1])
                    v = int(lm_head_module.weight.shape[0])
                    if scr_mod.is_ec_screen_eligible(m, v, h):
                        return scr_mod.ec_screen_lmhead(
                            hidden_or_logits,
                            lm_head_module.weight.data,
                            lm_head_module._bw_ec_w_fp4,
                            lm_head_module._bw_ec_w_sf,
                            lm_head_module._bw_ec_w_global_scale,
                            lm_head_module._bw_ec_e_norms,
                            lm_head_module._bw_ec_w_norms,
                        )
                if (
                    mode == "csv_decode"
                    and _has_native_op("csv_decode_lmhead")
                    and hasattr(lm_head_module, "_bw_csv_centroids")
                ):
                    m, h = int(hidden_or_logits.shape[0]), int(hidden_or_logits.shape[1])
                    v = int(lm_head_module._bw_csv_w_reordered.shape[0])
                    c = int(lm_head_module._bw_csv_centroids.shape[0])
                    if m <= _select_csv_decode_max_m() and scr_mod.is_csv_decode_eligible(m, v, h, c):
                        csv_scratch = _get_csv_lmhead_scratch(
                            lm_head_module, hidden_or_logits.device, m, c
                        )
                        return scr_mod.csv_decode_lmhead(
                            hidden_or_logits,
                            lm_head_module._bw_csv_w_reordered,
                            lm_head_module._bw_csv_centroids,
                            lm_head_module._bw_csv_radii,
                            lm_head_module._bw_csv_offsets,
                            lm_head_module._bw_csv_orig_ids,
                            is_nvfp4=bool(getattr(lm_head_module, "_bw_csv_is_nvfp4", False)),
                            w_sf_reordered=getattr(lm_head_module, "_bw_csv_w_sf_reordered", None),
                            w_global_scale=getattr(lm_head_module, "_bw_csv_w_global_scale", None),
                            seed_reordered_ids=seed_reordered_ids,
                            scratch=csv_scratch,
                        )
        # Never run logit_softcap_topk64 on hidden states when lm_head_module was passed.
        return None

    if _env_flag("BLACKWELL_NVFP4_VOCAB_TOPK", "1"):
        vtopk_mod = _try_import_v03_op("vocab_topk")
        if vtopk_mod is not None and vtopk_mod.can_run_logit_softcap_topk64(
            hidden_or_logits, softcap=softcap, logit_scale=logit_scale
        ):
            return vtopk_mod.logit_softcap_topk64(
                hidden_or_logits, softcap=softcap, logit_scale=logit_scale
            )
    return None


def _log_once(tag: str, msg: str, *args) -> None:
    if tag not in _LOGGED_EVENTS:
        _LOGGED_EVENTS.add(tag)
        logger.info("[blackwell-nvfp4] " + msg, *args)


def _is_non_generative_encoder_model() -> tuple[bool, Optional[str]]:
    """Detect non-generative / pooling / bidirectional encoder models (e.g. NemotronForDecision)
    where forward passes run single-step full-prompt batches (M > 64) with zero autoregressive
    decode, so hooking small-M decode kernels adds no decode benefit.
    """
    if not _env_flag("BLACKWELL_NVFP4_VLLM_SKIP_ENCODERS", "1"):
        return False, None
    try:
        from vllm.config import get_current_vllm_config

        vllm_cfg = get_current_vllm_config()
        model_cfg = getattr(vllm_cfg, "model_config", None)
        if model_cfg is None:
            return False, None
        runner_type = getattr(model_cfg, "runner_type", None) or getattr(model_cfg, "runner", None)
        if isinstance(runner_type, str) and runner_type.lower() not in ("", "auto", "generate"):
            return True, f"non-generative runner_type={runner_type}"
        if getattr(model_cfg, "pooler_config", None) is not None:
            return True, "pooling model (pooler_config is set)"
        hf_cfg = getattr(model_cfg, "hf_config", None)
        if hf_cfg is not None and getattr(hf_cfg, "is_causal", True) is False:
            return True, "non-causal encoder model (is_causal=False)"
        archs = list(getattr(model_cfg, "architectures", None) or ())
        arch_single = getattr(model_cfg, "architecture", None)
        if arch_single:
            archs.append(str(arch_single))
        for arch in archs:
            if (
                "ForDecision" in arch
                or "ForSequenceClassification" in arch
                or "ForEmbedding" in arch
            ):
                return True, f"encoder/decision architecture={arch}"
    except Exception:
        return False, None
    return False, None


def _can_run_w4a4_prequant(
    x_fp4: torch.Tensor,
    x_sf: torch.Tensor,
    w_fp4: torch.Tensor,
    w_sf: torch.Tensor,
    *,
    max_m: int = 64,
    bias: Optional[torch.Tensor] = None,
) -> bool:
    """Validate eligibility for direct SM120a W4A4 GEMM on pre-quantized FP4 activations."""
    if bias is not None:
        return False
    if (
        not isinstance(x_fp4, torch.Tensor)
        or x_fp4.ndim != 2
        or x_fp4.element_size() != 1
        or not x_fp4.is_cuda
    ):
        return False
    if not isinstance(x_sf, torch.Tensor) or x_sf.element_size() != 1 or not x_sf.is_cuda:
        return False
    if (
        not isinstance(w_fp4, torch.Tensor)
        or w_fp4.ndim != 2
        or w_fp4.element_size() != 1
        or not w_fp4.is_cuda
        or not w_fp4.is_contiguous()
    ):
        return False
    if (
        not isinstance(w_sf, torch.Tensor)
        or w_sf.element_size() != 1
        or not w_sf.is_cuda
        or not w_sf.is_contiguous()
    ):
        return False
    limit_m = min(T4A_MAX_M, int(max_m))
    m = int(x_fp4.shape[0])
    k = int(x_fp4.shape[1]) * 2
    n = int(w_fp4.shape[0])
    if m < 1 or m > limit_m or k <= 0 or k > T4A_MAX_K or (k % 256) != 0:
        return False
    if n <= 0 or (n % 64) != 0 or int(w_fp4.shape[1]) != k // 2:
        return False
    if x_sf.numel() < 128 * (k // 16):
        return False
    if w_sf.numel() < ((n + 127) // 128) * 128 * (k // 16):
        return False
    return True


def _ensure_vllm_dispatch_op() -> None:
    """Register opaque custom_ops so vLLM V1 torch.compile (SymInt M) and eager
    Breakable CUDA graphs dispatch blackwell_nvfp4 for M <= max_m (both BF16 and
    pre-quantized QuantizedActivation inputs) and stock FlashInfer/CUTLASS for
    M > max_m or unsupported shapes without specializing out the SM120a path.
    """
    global _VLLM_CUSTOM_OP_REGISTERED
    if _VLLM_CUSTOM_OP_REGISTERED:
        return

    from vllm._custom_ops import cutlass_scaled_fp4_mm, scaled_fp4_quant
    from vllm.model_executor.layers.quantization.utils.nvfp4_utils import slice_nvfp4_output

    try:
        from vllm.utils.flashinfer import flashinfer_scaled_fp4_mm
    except ImportError:
        flashinfer_scaled_fp4_mm = None

    def _fallback_fp4_mm(
        data: torch.Tensor,
        weight: torch.Tensor,
        scale: torch.Tensor,
        weight_scale: torch.Tensor,
        alpha: torch.Tensor,
        out_dtype: torch.dtype,
        output_size: int,
        use_flashinfer_fallback: bool,
        bias: Optional[torch.Tensor] = None,
        bias_epilogue: bool = False,
    ) -> torch.Tensor:
        if use_flashinfer_fallback and flashinfer_scaled_fp4_mm is not None:
            out = flashinfer_scaled_fp4_mm(
                data,
                weight,
                scale,
                weight_scale,
                alpha,
                out_dtype,
                backend="cutlass",
            )
            out = slice_nvfp4_output(out, output_size)
            if bias is not None:
                out = out + bias
            return out

        fuse_bias = bias is not None and bias_epilogue and int(weight.shape[0]) == int(output_size)
        out = cutlass_scaled_fp4_mm(
            data,
            weight,
            scale,
            weight_scale,
            alpha,
            out_dtype,
            bias=bias if fuse_bias else None,
        )
        out = slice_nvfp4_output(out, output_size)
        if bias is not None and not fuse_bias:
            out = out + bias
        return out

    @torch.library.custom_op("blackwell_nvfp4::vllm_w4a4_linear", mutates_args=())
    def _vllm_w4a4_linear(
        x_2d: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        alpha: torch.Tensor,
        input_global_scale_inv: torch.Tensor,
        output_size: int,
        max_m: int,
        bias: Optional[torch.Tensor] = None,
        bias_epilogue: bool = False,
        use_flashinfer_fallback: bool = False,
    ) -> torch.Tensor:
        m_val = int(x_2d.shape[0])
        if (
            m_val <= max_m
            and bias is None
            and int(weight.shape[0]) == int(output_size)
            and can_run_w4a4_linear(x_2d, weight, w_sf=weight_scale, max_m=max_m, bias=None)
        ):
            _log_once(
                f"vllm_w4a4_dispatch_m{m_val}",
                "Dispatched torch.ops.blackwell_nvfp4.w4a4_linear in vLLM (M=%d, K=%d, N=%d).",
                m_val,
                int(x_2d.shape[1]),
                int(weight.shape[0]),
            )
            return w4a4_linear(x_2d, weight, weight_scale, alpha, input_global_scale_inv)

        data, scale = scaled_fp4_quant(
            x_2d,
            input_global_scale_inv,
            is_sf_swizzled_layout=True,
            padded_n=int(weight.shape[1]) * 2,
        )
        cublaslt_min_m = _select_cublaslt_min_m()
        if (
            _env_flag("BLACKWELL_NVFP4_CUBLASLT", "1")
            and m_val >= cublaslt_min_m
            and bias is None
            and int(weight.shape[0]) == int(output_size)
            and _has_native_op("cublaslt_nvfp4_gemm")
        ):
            clt_mod = _try_import_v03_op("cublaslt_nvfp4")
            if clt_mod is not None and clt_mod.can_run_cublaslt_nvfp4_gemm(
                data, scale, weight, weight_scale, min_m=cublaslt_min_m
            ):
                _log_once(
                    "vllm_cublaslt_nvfp4_dispatch",
                    "Dispatched CUDA 13.4+ cuBLASLt NVFP4 in vLLM (M=%d, K=%d, N=%d).",
                    m_val,
                    int(x_2d.shape[1]),
                    int(weight.shape[0]),
                )
                return clt_mod.cublaslt_nvfp4_gemm(data, scale, weight, weight_scale, alpha)
        return _fallback_fp4_mm(
            data,
            weight,
            scale,
            weight_scale,
            alpha,
            x_2d.dtype,
            output_size,
            use_flashinfer_fallback,
            bias=bias,
            bias_epilogue=bias_epilogue,
        )

    @_vllm_w4a4_linear.register_fake
    def _fake_vllm_w4a4_linear(
        x_2d: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        alpha: torch.Tensor,
        input_global_scale_inv: torch.Tensor,
        output_size: int,
        max_m: int,
        bias: Optional[torch.Tensor] = None,
        bias_epilogue: bool = False,
        use_flashinfer_fallback: bool = False,
    ) -> torch.Tensor:
        return x_2d.new_empty((x_2d.shape[0], output_size), dtype=x_2d.dtype)

    @torch.library.custom_op("blackwell_nvfp4::vllm_w4a4_prequant_linear", mutates_args=())
    def _vllm_w4a4_prequant_linear(
        x_fp4: torch.Tensor,
        x_sf: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        alpha: torch.Tensor,
        output_size: int,
        max_m: int,
        bias: Optional[torch.Tensor] = None,
        bias_epilogue: bool = False,
        use_flashinfer_fallback: bool = False,
    ) -> torch.Tensor:
        m_val = int(x_fp4.shape[0])
        if (
            m_val <= max_m
            and bias is None
            and int(weight.shape[0]) == int(output_size)
            and _can_run_w4a4_prequant(x_fp4, x_sf, weight, weight_scale, max_m=max_m, bias=None)
        ):
            k_val = int(x_fp4.shape[1]) * 2
            n_val = int(weight.shape[0])
            _log_once(
                f"vllm_w4a4_prequant_dispatch_m{m_val}",
                "Dispatched torch.ops.blackwell_nvfp4.w4a4_gemm (prequant) in vLLM (M=%d, K=%d, N=%d).",
                m_val,
                k_val,
                n_val,
            )
            act_fp4 = x_fp4 if x_fp4.is_contiguous() else x_fp4.contiguous()
            act_sf = x_sf if x_sf.is_contiguous() else x_sf.contiguous()
            _, _, _, _, partials = get_t4a_scratch(act_fp4.device)
            out = torch.empty((m_val, n_val), dtype=torch.bfloat16, device=act_fp4.device)
            torch.ops.blackwell_nvfp4.w4a4_gemm(act_fp4, act_sf, weight, weight_scale, alpha, partials, out)
            return out

        cublaslt_min_m = _select_cublaslt_min_m()
        if (
            _env_flag("BLACKWELL_NVFP4_CUBLASLT", "1")
            and m_val >= cublaslt_min_m
            and bias is None
            and int(weight.shape[0]) == int(output_size)
            and _has_native_op("cublaslt_nvfp4_gemm")
        ):
            clt_mod = _try_import_v03_op("cublaslt_nvfp4")
            act_fp4 = x_fp4 if x_fp4.is_contiguous() else x_fp4.contiguous()
            act_sf = x_sf if x_sf.is_contiguous() else x_sf.contiguous()
            if clt_mod is not None and clt_mod.can_run_cublaslt_nvfp4_gemm(
                act_fp4, act_sf, weight, weight_scale, min_m=cublaslt_min_m
            ):
                _log_once(
                    "vllm_cublaslt_nvfp4_prequant",
                    "Dispatched CUDA 13.4+ cuBLASLt NVFP4 prequant in vLLM (M=%d, K=%d, N=%d).",
                    m_val,
                    int(act_fp4.shape[1]) * 2,
                    int(weight.shape[0]),
                )
                return clt_mod.cublaslt_nvfp4_gemm(act_fp4, act_sf, weight, weight_scale, alpha)

        return _fallback_fp4_mm(
            x_fp4,
            weight,
            x_sf,
            weight_scale,
            alpha,
            torch.bfloat16,
            output_size,
            use_flashinfer_fallback,
            bias=bias,
            bias_epilogue=bias_epilogue,
        )

    @_vllm_w4a4_prequant_linear.register_fake
    def _fake_vllm_w4a4_prequant_linear(
        x_fp4: torch.Tensor,
        x_sf: torch.Tensor,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        alpha: torch.Tensor,
        output_size: int,
        max_m: int,
        bias: Optional[torch.Tensor] = None,
        bias_epilogue: bool = False,
        use_flashinfer_fallback: bool = False,
    ) -> torch.Tensor:
        return x_fp4.new_empty((x_fp4.shape[0], output_size), dtype=torch.bfloat16)

    _VLLM_CUSTOM_OP_REGISTERED = True


def _ensure_vllm_w4a16_dispatch_op() -> None:
    """Register an opaque custom_op so vLLM V1 torch.compile (SymInt M) dispatches
    blackwell_nvfp4 W4A16 for M <= max_m and Marlin for M > max_m at runtime without
    specializing out the SM120a path during symbolic compilation.
    """
    global _VLLM_W4A16_CUSTOM_OP_REGISTERED
    if _VLLM_W4A16_CUSTOM_OP_REGISTERED:
        return

    from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
        apply_fp4_marlin_linear,
    )

    @torch.library.custom_op("blackwell_nvfp4::vllm_w4a16_linear", mutates_args=())
    def _vllm_w4a16_linear(
        x_2d: torch.Tensor,
        raw_w: torch.Tensor,
        raw_ws: torch.Tensor,
        raw_wgs: torch.Tensor,
        marlin_w: torch.Tensor,
        marlin_ws: torch.Tensor,
        marlin_wgs: torch.Tensor,
        size_n: int,
        size_k: int,
        max_m: int,
        use_w4a8: bool,
        w4a8_min_m: int,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if bias is None:
            m_val = int(x_2d.shape[0])
            if m_val <= max_m and can_run_w4a16_linear(x_2d, raw_w, raw_ws, max_m=max_m):
                _log_once(
                    f"vllm_w4a16_dispatch_m{m_val}",
                    "Dispatched torch.ops.blackwell_nvfp4.w4a16_linear in vLLM (M=%d, K=%d, N=%d).",
                    m_val,
                    int(x_2d.shape[1]),
                    int(raw_w.shape[0]),
                )
                return w4a16_linear(x_2d, raw_w, raw_ws, raw_wgs)
            if use_w4a8 and m_val >= w4a8_min_m and can_run_w4a8_linear(x_2d, raw_w, raw_ws, min_m=w4a8_min_m):
                _log_once(
                    f"vllm_w4a8_dispatch_m{m_val}" if m_val <= 256 else "vllm_w4a8_dispatch_large",
                    "Dispatched torch.ops.blackwell_nvfp4.w4a8_linear in vLLM (M=%d, K=%d, N=%d).",
                    m_val,
                    int(x_2d.shape[1]),
                    int(raw_w.shape[0]),
                )
                return w4a8_linear(x_2d, raw_w, raw_ws, raw_wgs)

        return apply_fp4_marlin_linear(
            input=x_2d,
            weight=marlin_w,
            weight_scale=marlin_ws,
            weight_global_scale=marlin_wgs,
            workspace=None,
            size_n=size_n,
            size_k=size_k,
            bias=bias,
        )

    @_vllm_w4a16_linear.register_fake
    def _fake_vllm_w4a16_linear(
        x_2d: torch.Tensor,
        raw_w: torch.Tensor,
        raw_ws: torch.Tensor,
        raw_wgs: torch.Tensor,
        marlin_w: torch.Tensor,
        marlin_ws: torch.Tensor,
        marlin_wgs: torch.Tensor,
        size_n: int,
        size_k: int,
        max_m: int,
        use_w4a8: bool,
        w4a8_min_m: int,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return x_2d.new_empty((x_2d.shape[0], size_n), dtype=x_2d.dtype)

    _VLLM_W4A16_CUSTOM_OP_REGISTERED = True


def _build_kernel_classes():
    from vllm.model_executor.kernels.linear.nvfp4.base import (
        NvFp4LinearKernel,
        NvFp4LinearLayerConfig,
        QuantizedActivation,
        as_quantized_activation,
    )
    from vllm.model_executor.kernels.linear.nvfp4.cutlass import (
        CutlassNvFp4LinearKernel,
    )
    from vllm.model_executor.kernels.linear.nvfp4.marlin import (
        MarlinNvFp4LinearKernel,
    )
    from vllm.model_executor.layers.quantization.utils.nvfp4_utils import (
        nvfp4_weight_padding_bytes,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        QuantKey,
        kNvfp4Dynamic,
    )
    from vllm.platforms import current_platform

    try:
        from vllm.model_executor.kernels.linear.nvfp4.flashinfer import (
            FlashInferCutlassNvFp4LinearKernel,
        )
    except ImportError:
        FlashInferCutlassNvFp4LinearKernel = None  # type: ignore[assignment]

    _use_flashinfer_base = False
    _w4a4_base_cls = CutlassNvFp4LinearKernel
    if FlashInferCutlassNvFp4LinearKernel is not None:
        try:
            fi_ok, _ = FlashInferCutlassNvFp4LinearKernel.is_supported(120)
            if fi_ok:
                _w4a4_base_cls = FlashInferCutlassNvFp4LinearKernel
                _use_flashinfer_base = True
        except Exception:
            pass

    class BlackwellNvFp4W4A4LinearKernel(_w4a4_base_cls):  # type: ignore[valid-type,misc]
        """SM120a Swap-AB + Split-K W4A4 NVFP4 linear kernel with stock FlashInfer/CUTLASS fallback."""

        def __init__(self, config: NvFp4LinearLayerConfig) -> None:
            super().__init__(config)
            env_max_m = os.environ.get("BLACKWELL_NVFP4_MAX_M")
            if env_max_m is not None:
                self._explicit_max_m: Optional[int] = min(T4A_MAX_M, int(env_max_m))
                self._max_m = self._explicit_max_m
            else:
                self._explicit_max_m = None
                self._max_m = 64
            self._use_flashinfer_fallback = _use_flashinfer_base

        def _resolve_layer_max_m(self, output_size: int) -> int:
            if self._explicit_max_m is not None:
                return self._explicit_max_m
            # Silicon-verified Go/No-Go on SM120a (600 W): narrow N <= 8192 (down_proj, o_proj)
            # strictly beats FlashInfer CUTLASS 1.25x-1.86x at M=65..128 (cos=1.0, max_err=0.0),
            # while wide N > 8192 (qkv, unfused gate_up) stays at M <= 64 to avoid regressions.
            return 128 if int(output_size) <= 8192 else 64

        def input_quant_key(self) -> QuantKey:
            return kNvfp4Dynamic

        @classmethod
        def is_supported(
            cls, compute_capability: Optional[int] = None
        ) -> tuple[bool, Optional[str]]:
            if compute_capability is None:
                cc = current_platform.get_device_capability()
                compute_capability = cc.to_int() if cc is not None else -1
            if compute_capability != 120:
                return False, "blackwell-nvfp4 W4A4 requires SM120a (cc=120)"
            return _w4a4_base_cls.is_supported(compute_capability)

        @classmethod
        def can_implement(
            cls, config: NvFp4LinearLayerConfig
        ) -> tuple[bool, Optional[str]]:
            skip, reason = _is_non_generative_encoder_model()
            if skip:
                _log_once(
                    "vllm_w4a4_skip_encoder",
                    "Skipping BlackwellNvFp4W4A4LinearKernel on %s; deferring to stock vLLM.",
                    reason,
                )
                return False, f"blackwell-nvfp4 skipped: {reason}"
            return _w4a4_base_cls.can_implement(config)

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            _ensure_vllm_dispatch_op()
            super().process_weights_after_loading(layer)
            if layer.weight.is_cuda:
                warmup(layer.weight.device, include_w4a4=True, include_w4a16=False)
                if _env_flag("BLACKWELL_NVFP4_CUBLASLT", "1"):
                    clt_mod = _try_import_v03_op("cublaslt_nvfp4")
                    if clt_mod is not None:
                        clt_mod.cublaslt_nvfp4_warmup(layer.weight.device)
                        _prewarm_vllm_cublaslt_shapes(
                            layer.weight.device,
                            int(layer.weight.shape[0]),
                            int(layer.weight.shape[1]) * 2,
                            clt_mod,
                        )
                if _env_flag("BLACKWELL_NVFP4_VOCAB_TOPK", "1") and _has_native_op("vocab_topk_warmup"):
                    vtopk_mod = _try_import_v03_op("vocab_topk")
                    if vtopk_mod is not None and hasattr(vtopk_mod, "vocab_topk_warmup"):
                        try:
                            vtopk_mod.vocab_topk_warmup()
                        except Exception:
                            pass
                _log_once(
                    "vllm_w4a4_ready",
                    "vLLM BlackwellNvFp4W4A4LinearKernel armed on %s (shape=%s, fallback=%s).",
                    layer.weight.device,
                    tuple(layer.weight.shape),
                    "flashinfer_cutlass" if self._use_flashinfer_fallback else "cutlass",
                )

        def apply_weights(
            self,
            layer: torch.nn.Module,
            x,
            bias: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            if (
                hasattr(layer, "alpha")
                and nvfp4_weight_padding_bytes(layer) == 0
                and (
                    (
                        isinstance(x, torch.Tensor)
                        and x.dtype == torch.bfloat16
                        and hasattr(layer, "input_global_scale_inv")
                    )
                    or not isinstance(x, torch.Tensor)
                )
            ):
                # Always run prepare_input() in the FX graph (matching FlashInferCutlassNvFp4LinearKernel)
                # so vLLM Inductor FusedAddRMSNormNvfp4Quant and SiluMulNvfp4Quant passes match and
                # input quantization is bit-identical to stock vLLM across all M.
                qa = self.prepare_input(layer, x)
                if qa.orig_dtype == torch.bfloat16:
                    x_fp4 = qa.data.reshape(-1, qa.data.shape[-1])
                    output_size = int(layer.output_size_per_partition)
                    layer_max_m = self._resolve_layer_max_m(output_size)
                    out = torch.ops.blackwell_nvfp4.vllm_w4a4_prequant_linear(
                        x_fp4,
                        qa.scale,
                        layer.weight,
                        layer.weight_scale,
                        layer.alpha,
                        output_size,
                        layer_max_m,
                        bias,
                        bool(getattr(self, "bias_epilogue", False)),
                        self._use_flashinfer_fallback,
                    )
                    return out.view(*qa.orig_shape[:-1], output_size)
                return super().apply_weights(layer, qa, bias=bias)
            return super().apply_weights(layer, x, bias=bias)

    class BlackwellNvFp4W4A16LinearKernel(MarlinNvFp4LinearKernel):
        """SM120a W4A16 (small-M) + optional W4A8 (high-M) kernel with Marlin fallback."""

        def __init__(self, config: NvFp4LinearLayerConfig) -> None:
            super().__init__(config)
            self._max_m = min(
                64,
                int(
                    os.environ.get(
                        "BLACKWELL_NVFP4_W4A16_MAX_M",
                        os.environ.get("MUSE_TURBO_T4C_MAX_M", "64"),
                    )
                ),
            )
            self._use_w4a8 = _env_flag("BLACKWELL_NVFP4_W4A8", "0")
            self._w4a8_min_m = int(os.environ.get("BLACKWELL_NVFP4_W4A8_MIN_M", "48"))
            self._include_lm_head = _env_flag("BLACKWELL_NVFP4_INCLUDE_LM_HEAD", "0")

        @classmethod
        def is_supported(
            cls, compute_capability: Optional[int] = None
        ) -> tuple[bool, Optional[str]]:
            if compute_capability is None:
                cc = current_platform.get_device_capability()
                compute_capability = cc.to_int() if cc is not None else -1
            if compute_capability != 120:
                return False, "blackwell-nvfp4 W4A16 requires SM120a (cc=120)"
            return MarlinNvFp4LinearKernel.is_supported(compute_capability)

        @classmethod
        def can_implement(
            cls, config: NvFp4LinearLayerConfig
        ) -> tuple[bool, Optional[str]]:
            if config.act_dtype is not None and config.act_dtype != torch.bfloat16:
                return False, "blackwell-nvfp4 W4A16/W4A8 requires bfloat16 activations"
            skip, reason = _is_non_generative_encoder_model()
            if skip:
                _log_once(
                    "vllm_w4a16_skip_encoder",
                    "Skipping BlackwellNvFp4W4A16LinearKernel on %s; deferring to stock Marlin.",
                    reason,
                )
                return False, f"blackwell-nvfp4 W4A16 skipped: {reason}"
            return MarlinNvFp4LinearKernel.can_implement(config)

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            _ensure_vllm_w4a16_dispatch_op()
            n_part = int(getattr(layer, "output_size_per_partition", 0))
            k_part = int(getattr(layer, "input_size_per_partition", 0))
            wgs = getattr(layer, "weight_global_scale", getattr(layer, "weight_scale_2", None))
            eligible = (
                wgs is not None
                and layer.weight.is_cuda
                and (n_part % 64) == 0
                and (k_part % 128) == 0
                and (self._include_lm_head or n_part < 100000)
                and tuple(layer.weight.shape) == (n_part, k_part // 2)
                and tuple(layer.weight_scale.shape) == (n_part, k_part // 16)
                and (wgs.numel() == 1 or int(torch.unique(wgs.data).numel()) == 1)
            )
            if eligible:
                raw_w = layer.weight.data.clone().contiguous()
                raw_ws = layer.weight_scale.data.view(torch.uint8).clone().contiguous()
                raw_wgs = wgs.data.max().reshape(1).to(torch.float32).clone().contiguous()
                layer.register_buffer("_bw_raw_w", raw_w, persistent=False)
                layer.register_buffer("_bw_raw_ws", raw_ws, persistent=False)
                layer.register_buffer("_bw_raw_wgs", raw_wgs, persistent=False)
                layer._bw_w4a16_ready = True
                # Cap wide unfused gate_up_proj (24576 <= N < 100000) to M<=8 where T4C v3 wins;
                # Marlin beats unfused T4C v3 at M>=16 on wide N.
                layer._bw_w4a16_max_m = min(8, self._max_m) if 24576 <= n_part < 100000 else self._max_m
                warmup(
                    layer.weight.device,
                    include_w4a4=False,
                    include_w4a8=self._use_w4a8,
                    include_w4a16=True,
                )
                _log_once(
                    "vllm_w4a16_ready",
                    "vLLM BlackwellNvFp4W4A16LinearKernel armed on %s (shape=%s).",
                    layer.weight.device,
                    tuple(raw_w.shape),
                )
            else:
                layer._bw_w4a16_ready = False
            super().process_weights_after_loading(layer)

        def apply_weights(
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            if (
                getattr(layer, "_bw_w4a16_ready", False)
                and isinstance(x, torch.Tensor)
                and x.dtype == torch.bfloat16
                and hasattr(layer, "weight_global_scale")
            ):
                orig_shape = x.shape
                x_2d = x.reshape(-1, x.shape[-1])
                size_n = int(layer.output_size_per_partition)
                size_k = int(layer.input_size_per_partition)
                out = torch.ops.blackwell_nvfp4.vllm_w4a16_linear(
                    x_2d,
                    layer._bw_raw_w,
                    layer._bw_raw_ws,
                    layer._bw_raw_wgs,
                    layer.weight,
                    layer.weight_scale,
                    layer.weight_global_scale,
                    size_n,
                    size_k,
                    int(getattr(layer, "_bw_w4a16_max_m", self._max_m)),
                    self._use_w4a8,
                    self._w4a8_min_m,
                    bias,
                )
                return out.view(*orig_shape[:-1], size_n)
            return super().apply_weights(layer, x, bias=bias)

    return BlackwellNvFp4W4A4LinearKernel, BlackwellNvFp4W4A16LinearKernel


def register_sm120_linear_kernels() -> None:
    """Prepend SM120a NVFP4 W4A4 and W4A16 linear kernels into vLLM's CUDA kernel dispatch."""
    try:
        from vllm.model_executor.kernels import linear as linear_mod
        from vllm.model_executor.kernels.linear.nvfp4.base import (
            NvFp4LinearLayerConfig,
        )
        from vllm.platforms import PlatformEnum
    except ImportError:
        logger.debug("[blackwell-nvfp4] vLLM linear kernel registry not found; skipping auto-insert.")
        return

    w4a4_cls, w4a16_cls = _build_kernel_classes()
    possible = getattr(linear_mod, "_POSSIBLE_NVFP4_KERNELS", None)
    if isinstance(possible, dict):
        cuda_list = list(possible.get(PlatformEnum.CUDA, ()))
        if w4a4_cls not in cuda_list:
            possible[PlatformEnum.CUDA] = [w4a4_cls] + cuda_list
            logger.info("[blackwell-nvfp4] Prepended BlackwellNvFp4W4A4LinearKernel to vLLM CUDA NVFP4 kernels.")

    orig_init = getattr(linear_mod, "init_nvfp4_linear_kernel", None)
    if (
        orig_init is not None
        and not getattr(orig_init, "_bw_nvfp4_w4a16_wrapped", False)
        and _env_flag("BLACKWELL_NVFP4_W4A16", "1")
    ):
        def _wrapped_init_nvfp4_linear_kernel(
            use_a16: bool = False,
            act_dtype: Optional[torch.dtype] = None,
        ):
            if use_a16 and _env_flag("BLACKWELL_NVFP4_W4A16", "1"):
                oracle = getattr(linear_mod, "LinearKernelOracle", None)
                if oracle is not None and oracle.maybe_skip_for_requantization_source():
                    return orig_init(use_a16=use_a16, act_dtype=act_dtype)
                try:
                    from vllm import envs as vllm_envs

                    if getattr(vllm_envs, "VLLM_BATCH_INVARIANT", False):
                        return orig_init(use_a16=use_a16, act_dtype=act_dtype)
                except Exception:
                    pass
                try:
                    get_lb = getattr(linear_mod, "_get_linear_backend", None)
                    if get_lb is not None and get_lb(quantization="nvfp4_w4a16") != "auto":
                        return orig_init(use_a16=use_a16, act_dtype=act_dtype)
                except Exception:
                    pass
                cfg = NvFp4LinearLayerConfig(act_dtype=act_dtype)
                ok, _ = w4a16_cls.is_supported()
                if ok:
                    ok, _ = w4a16_cls.can_implement(cfg)
                if ok:
                    return w4a16_cls(cfg)
            return orig_init(use_a16=use_a16, act_dtype=act_dtype)

        _wrapped_init_nvfp4_linear_kernel._bw_nvfp4_w4a16_wrapped = True  # type: ignore[attr-defined]
        linear_mod.init_nvfp4_linear_kernel = _wrapped_init_nvfp4_linear_kernel

        # Rebind any vLLM modules that already imported init_nvfp4_linear_kernel by value.
        for mod_name in (
            "vllm.model_executor.layers.quantization.modelopt",
            "vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w4a4_nvfp4",
            "vllm.model_executor.layers.quantization.online.nvfp4",
            "vllm.model_executor.layers.quantization.quark.schemes.quark_nvfp4",
        ):
            mod = sys.modules.get(mod_name)
            if mod is not None and getattr(mod, "init_nvfp4_linear_kernel", None) is orig_init:
                setattr(mod, "init_nvfp4_linear_kernel", _wrapped_init_nvfp4_linear_kernel)

        logger.info("[blackwell-nvfp4] Hooked vLLM init_nvfp4_linear_kernel for SM120a W4A16_NVFP4.")


class BlackwellFp8LinearAdapter:
    """Drop-in vLLM adapter for SM120a 2x mxf8f6f4 FP8 Swap-AB linear projections (1 <= M <= 64)."""

    @staticmethod
    def can_apply(x_2d: torch.Tensor, w_fp8: torch.Tensor, w_scale: torch.Tensor) -> bool:
        if not _env_flag("BLACKWELL_NVFP4_FP8", "1") or not _has_native_op("fp8_swapab_gemm"):
            return False
        fp8_mod = _try_import_v03_op("fp8")
        if fp8_mod is None or not (x_2d.is_cuda and w_fp8.is_cuda and w_scale.is_cuda):
            return False
        m, k = int(x_2d.shape[0]), int(x_2d.shape[1])
        n = int(w_fp8.shape[0])
        return fp8_mod.is_fp8_swapab_eligible(m, n, k) and int(w_fp8.shape[1]) == k

    @staticmethod
    def apply(
        act_fp8: torch.Tensor,
        act_scale: torch.Tensor,
        w_fp8: torch.Tensor,
        w_scale: torch.Tensor,
        scale_mode: int = 0,
        residual: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        fp8_mod = _try_import_v03_op("fp8")
        if fp8_mod is None:
            raise RuntimeError("blackwell_nvfp4.ops.fp8 unavailable")
        return fp8_mod.fp8_swapab_gemm(
            act_fp8, act_scale, w_fp8, w_scale, scale_mode=scale_mode, residual=residual
        )


class BlackwellInt8LinearAdapter:
    """Drop-in vLLM adapter for SM120a SmoothQuant INT8 (dp4a M=1 / s8 MMA 2 <= M <= 64)."""

    @staticmethod
    def can_apply(x_i8: torch.Tensor, w_i8: torch.Tensor, w_scale: torch.Tensor) -> bool:
        if not _env_flag("BLACKWELL_NVFP4_INT8", "1") or not _has_native_op("int8_swapab_gemm"):
            return False
        int8_mod = _try_import_v03_op("int8")
        if int8_mod is None or not (x_i8.is_cuda and w_i8.is_cuda and w_scale.is_cuda):
            return False
        m, k = int(x_i8.shape[0]), int(x_i8.shape[1])
        n = int(w_i8.shape[0])
        return int8_mod.is_int8_swapab_eligible(m, n, k) and int(w_i8.shape[1]) == k

    @staticmethod
    def apply(
        act_i8: torch.Tensor,
        act_scale: torch.Tensor,
        w_i8: torch.Tensor,
        w_scale: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        int8_mod = _try_import_v03_op("int8")
        if int8_mod is None:
            raise RuntimeError("blackwell_nvfp4.ops.int8 unavailable")
        return int8_mod.int8_swapab_gemm(act_i8, act_scale, w_i8, w_scale, residual=residual)
