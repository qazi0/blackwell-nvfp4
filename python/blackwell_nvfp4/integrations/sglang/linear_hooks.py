"""SGLang `HookRegistry` linear quantization hooks for ModelOpt NVFP4 & NVFP4A16."""

from __future__ import annotations

import logging
import os
from typing import Optional

import torch

from ...ops.w4a4 import w4a4_linear
from ...ops.w4a8 import w4a8_linear
from ...ops.w4a16 import w4a16_linear
from ...workspace import T4A_MAX_K, T4A_MAX_M, is_sm120_device, warmup

logger = logging.getLogger(__name__)
_LOGGED_EVENTS: set[str] = set()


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


_W4A4_WIDE_N_THRESHOLD = 8192
_W4A4_DEFAULT_WIDE_MAX_M = 64


def _select_w4a4_max_m() -> int:
    env_max_m = os.environ.get(
        "BLACKWELL_NVFP4_MAX_M",
        os.environ.get("SM120_NVFP4_MAX_M", os.environ.get("MUSE_TURBO_T4A_MAX_M")),
    )
    if env_max_m is not None:
        return max(0, min(T4A_MAX_M, int(env_max_m)))
    return T4A_MAX_M


def _select_w4a4_wide_max_m() -> int:
    env_wide_max_m = os.environ.get(
        "BLACKWELL_NVFP4_W4A4_WIDE_MAX_M",
        os.environ.get("SM120_NVFP4_WIDE_MAX_M"),
    )
    if env_wide_max_m is not None:
        return max(0, min(T4A_MAX_M, int(env_wide_max_m)))
    return _W4A4_DEFAULT_WIDE_MAX_M


def _select_w4a4_linear_max_m(n_out: int) -> int:
    """Return shape-aware M ceiling for standalone W4A4 linear projections.

    Silicon-verified Go/No-Go on SM120a (600 W): narrow N <= 8192 (down_proj, o_proj)
    strictly beats CuTe-DSL at M=65..128, while wide N > 8192 (e.g. Qwen3.5-9B QKV)
    stays capped at M <= 64 by default unless explicitly overridden via
    BLACKWELL_NVFP4_W4A4_WIDE_MAX_M / SM120_NVFP4_WIDE_MAX_M.
    """
    overall = _select_w4a4_max_m()
    if n_out <= _W4A4_WIDE_N_THRESHOLD:
        return overall
    return min(overall, _select_w4a4_wide_max_m())


def _select_w4a8_min_m(n_part: int, k_part: int) -> int:
    env_min = os.environ.get(
        "BLACKWELL_NVFP4_W4A8_MIN_M", os.environ.get("MUSE_TURBO_W4A8_MIN_M", "")
    )
    if env_min:
        return int(env_min)
    if n_part == 6656 and k_part == 4096:
        return 48
    if n_part >= 100000 or n_part >= 16384:
        return 64
    return 128


def _select_w4a16_range(n_part: int, k_part: int) -> tuple[int, int]:
    max_m = min(
        64,
        int(
            os.environ.get(
                "BLACKWELL_NVFP4_W4A16_MAX_M", os.environ.get("MUSE_TURBO_T4C_MAX_M", "64")
            )
        ),
    )
    if n_part == 8704 and k_part == 6656:
        return (1, max_m)
    if n_part >= 100000 and k_part == 6656:
        return (48, max_m) if max_m >= 48 else (1, 0)
    if n_part >= 24576:
        # Wide unfused gate_up_proj (e.g. Qwen3.6-27B [34816, 5120]): T4C v3 wins M<=8;
        # Marlin beats unfused T4C v3 at M>=16 on wide N.
        return (1, min(8, max_m))
    return (1, max_m)


def register_linear_hooks() -> None:
    """Attach `HookRegistry` AROUND/AFTER hooks onto SGLang ModelOpt linear methods."""
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    use_w4a4_gemm = _flag("BLACKWELL_NVFP4_GEMM", "SM120_NVFP4_GEMM", "1")
    w4a4_narrow_max_m = _select_w4a4_max_m()
    w4a4_wide_max_m = min(w4a4_narrow_max_m, _select_w4a4_wide_max_m())
    w4a4_max_m_upper = w4a4_narrow_max_m
    use_w4a8 = _flag("BLACKWELL_NVFP4_W4A8", "MUSE_TURBO_SM120_W4A8_T4B", "0")
    use_w4a16 = _flag("BLACKWELL_NVFP4_W4A16", "MUSE_TURBO_SM120_W4A16_T4C", "1")
    include_lm_head = _flag("BLACKWELL_NVFP4_INCLUDE_LM_HEAD", "MUSE_TURBO_W4A8_INCLUDE_LM_HEAD", "0")
    drop_marlin = _flag("BLACKWELL_NVFP4_DROP_MARLIN", "", "0")

    def _after_w4a4_process_weights(result, self, layer: torch.nn.Module):
        layer._bw_sm120_w4a4_fast = False
        if (
            getattr(self, "quant_mode", None) == "w4a4"
            and not getattr(getattr(self, "quant_config", None), "is_awq", False)
            and layer.weight.is_cuda
            and is_sm120_device(layer.weight.device)
        ):
            layer._bw_sm120_w4a4_ok = True
            w = layer.weight
            w_sf = getattr(layer, "weight_scale_interleaved", None)
            if (
                w.ndim == 2
                and w.is_contiguous()
                and w_sf is not None
                and w_sf.is_cuda
                and w_sf.is_contiguous()
                and hasattr(layer, "input_scale_inv")
                and hasattr(layer, "alpha")
                and getattr(layer, "weights_padding_cols", 0) == 0
            ):
                n_out = int(w.shape[0])
                k_in = int(w.shape[1]) * 2
                min_w_sf = ((n_out + 127) // 128) * 128 * (k_in // 16)
                if (
                    n_out > 0
                    and (n_out % 64) == 0
                    and n_out == int(getattr(layer, "output_size_per_partition", n_out))
                    and k_in > 0
                    and k_in <= T4A_MAX_K
                    and (k_in % 256) == 0
                    and w_sf.numel() >= min_w_sf
                ):
                    layer._bw_sm120_w4a4_fast = True
                    layer._bw_sm120_w4a4_k = k_in
                    layer._bw_sm120_w4a4_n = n_out
                    # Silicon-verified Go/No-Go on SM120a (600 W): narrow N <= 8192 (down_proj, o_proj)
                    # strictly beats CuTe-DSL 1.34x-2.07x at M=65..128; wide N > 8192 stays at M <= 64
                    # by default even when SM120_NVFP4_MAX_M=128 is set.
                    layer._bw_sm120_w4a4_max_m = (
                        w4a4_narrow_max_m if n_out <= _W4A4_WIDE_N_THRESHOLD else w4a4_wide_max_m
                    )
            warmup(layer.weight.device, include_w4a4=True, include_w4a8=use_w4a8, include_w4a16=use_w4a16)
            _log_once(
                "sglang_w4a4_ready",
                "SGLang W4A4 hook armed on %s (shape=%s).",
                layer.weight.device,
                tuple(layer.weight.shape),
            )
        return result

    def _around_w4a4_apply(
        original_fn,
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ):
        # Fast-path exit for M > w4a4_max_m_upper (prefill / encoder batches) with a single integer compare.
        if use_w4a4_gemm and bias is None and isinstance(x, torch.Tensor) and x.dtype == torch.bfloat16:
            if x.ndim == 2:
                m = int(x.shape[0])
                k = int(x.shape[1])
                x_2d = x
            else:
                k = int(x.shape[-1])
                m = x.numel() // k if k > 0 else 0
                x_2d = None
            if (
                1 <= m <= w4a4_max_m_upper
                and getattr(layer, "_bw_sm120_w4a4_fast", False)
                and m <= layer._bw_sm120_w4a4_max_m
                and k == layer._bw_sm120_w4a4_k
                and x.is_cuda
            ):
                if x_2d is None:
                    x_2d = x.reshape(m, k)
                n_out = layer._bw_sm120_w4a4_n
                _log_once(
                    "sglang_w4a4_dispatch",
                    "Dispatched torch.ops.blackwell_nvfp4.w4a4_linear in SGLang (M=%d, K=%d, N=%d).",
                    m,
                    k,
                    n_out,
                )
                out = w4a4_linear(
                    x_2d,
                    layer.weight.data,
                    layer.weight_scale_interleaved.data,
                    layer.alpha.data,
                    layer.input_scale_inv.data,
                )
                return out if x.ndim == 2 else out.reshape(*x.shape[:-1], n_out)
        return original_fn(self, layer, x, bias)

    HookRegistry.register(
        "sglang.srt.layers.quantization.modelopt_quant.ModelOptFp4LinearMethod.process_weights_after_loading",
        _after_w4a4_process_weights,
        HookType.AFTER,
        required=False,
    )
    HookRegistry.register(
        "sglang.srt.layers.quantization.modelopt_quant.ModelOptFp4LinearMethod.apply",
        _around_w4a4_apply,
        HookType.AROUND,
        required=False,
    )

    if not (use_w4a8 or use_w4a16):
        return

    def _around_a16_process_weights(original_fn, self, layer: torch.nn.Module):
        n_part = int(getattr(layer, "output_size_per_partition", 0))
        k_part = int(getattr(layer, "input_size_per_partition", 0))
        w4a8_elig = use_w4a8 and (n_part % 64 == 0) and (k_part % 128 == 0) and (include_lm_head or n_part < 100000)
        w4a16_elig = use_w4a16 and (n_part % 64 == 0) and (k_part % 128 == 0) and (include_lm_head or n_part < 100000)

        raw_w = raw_ws = raw_wgs = None
        single_wgs = False
        if (
            (w4a8_elig or w4a16_elig)
            and layer.weight.is_cuda
            and is_sm120_device(layer.weight.device)
        ):
            wgs_src = getattr(layer, "weight_global_scale", getattr(layer, "weight_scale_2", None))
            if wgs_src is not None and (
                wgs_src.numel() == 1 or int(torch.unique(wgs_src.data).numel()) == 1
            ):
                single_wgs = True
                raw_w = layer.weight.data.clone().contiguous()
                raw_ws = layer.weight_scale.data.clone().contiguous()
                raw_wgs = wgs_src.data.max().reshape(1).to(torch.float32).clone().contiguous()

        # When BLACKWELL_NVFP4_DROP_MARLIN=1 and a layer is covered for ALL M by T4C (<=32) + T4B (>=33)
        # with a single uniform global scale, skip Marlin repacking to reclaim up to ~4.3 GB VRAM.
        fully_covered = (
            drop_marlin
            and single_wgs
            and w4a16_elig
            and w4a8_elig
            and raw_w is not None
            and raw_wgs is not None
        )
        if fully_covered:
            if hasattr(layer, "input_scale"):
                del layer.input_scale
            if hasattr(layer, "weight_scale_2"):
                del layer.weight_scale_2
            layer.quant_config = self.quant_config
            layer._bw_raw_w = raw_w
            layer._bw_raw_ws = raw_ws
            layer._bw_raw_wgs = raw_wgs
            layer._bw_w4a16_range = (1, 32)
            layer._bw_w4a8_min_m = 33
            layer._bw_marlin_dropped = True
            layer.weight.data = torch.empty(0, dtype=layer.weight.dtype, device=layer.weight.device)
            layer.weight_scale.data = torch.empty(0, dtype=layer.weight_scale.dtype, device=layer.weight_scale.device)
            warmup(raw_w.device, include_w4a4=True, include_w4a8=True, include_w4a16=True)
            return None

        res = original_fn(self, layer)
        if raw_w is not None and raw_ws is not None and raw_wgs is not None:
            layer._bw_raw_w = raw_w
            layer._bw_raw_ws = raw_ws
            layer._bw_raw_wgs = raw_wgs
            layer._bw_marlin_dropped = False
            if w4a8_elig:
                layer._bw_w4a8_min_m = _select_w4a8_min_m(n_part, k_part)
            if w4a16_elig:
                layer._bw_w4a16_range = _select_w4a16_range(n_part, k_part)
            warmup(raw_w.device, include_w4a4=True, include_w4a8=w4a8_elig, include_w4a16=w4a16_elig)
        return res

    def _around_a16_apply(
        original_fn,
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ):
        if hasattr(layer, "_bw_raw_w") and x.dtype == torch.bfloat16:
            if x.ndim == 2:
                m = int(x.shape[0])
                x_2d = x
            else:
                k = int(x.shape[-1])
                m = x.numel() // k if k > 0 else 0
                x_2d = None
            w4a16_range = getattr(layer, "_bw_w4a16_range", None)
            if w4a16_range is not None and w4a16_range[0] <= m <= w4a16_range[1]:
                if x_2d is None:
                    x_2d = x.reshape(m, -1)
                _log_once(
                    "sglang_w4a16_dispatch",
                    "Dispatched torch.ops.blackwell_nvfp4.w4a16_linear in SGLang (M=%d, K=%d, N=%d).",
                    m,
                    int(x_2d.shape[1]),
                    int(layer._bw_raw_w.shape[0]),
                )
                out = w4a16_linear(x_2d, layer._bw_raw_w, layer._bw_raw_ws, layer._bw_raw_wgs)
                if bias is not None:
                    out = out + bias
                return out if x.ndim == 2 else out.reshape(x.shape[:-1] + (layer.output_size_per_partition,))
            w4a8_min_m = getattr(layer, "_bw_w4a8_min_m", None)
            if w4a8_min_m is not None and m >= w4a8_min_m:
                if x_2d is None:
                    x_2d = x.reshape(m, -1)
                _log_once(
                    "sglang_w4a8_dispatch",
                    "Dispatched torch.ops.blackwell_nvfp4.w4a8_linear in SGLang (M=%d, K=%d, N=%d).",
                    m,
                    int(x_2d.shape[1]),
                    int(layer._bw_raw_w.shape[0]),
                )
                out = w4a8_linear(x_2d, layer._bw_raw_w, layer._bw_raw_ws, layer._bw_raw_wgs)
                if bias is not None:
                    out = out + bias
                return out if x.ndim == 2 else out.reshape(x.shape[:-1] + (layer.output_size_per_partition,))
        return original_fn(self, layer, x, bias)

    HookRegistry.register(
        "sglang.srt.layers.quantization.modelopt_quant.ModelOptNvFp4A16LinearMethod.process_weights_after_loading",
        _around_a16_process_weights,
        HookType.AROUND,
        required=False,
    )
    HookRegistry.register(
        "sglang.srt.layers.quantization.modelopt_quant.ModelOptNvFp4A16LinearMethod.apply",
        _around_a16_apply,
        HookType.AROUND,
        required=False,
    )
