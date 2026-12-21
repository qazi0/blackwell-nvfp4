"""SGLang `HookRegistry` linear quantization hooks for ModelOpt NVFP4 & NVFP4A16."""

from __future__ import annotations

import logging
import os
from typing import Optional

import torch

from ...ops.w4a4 import can_run_w4a4_linear, w4a4_linear
from ...ops.w4a8 import w4a8_linear
from ...ops.w4a16 import w4a16_linear
from ...workspace import is_sm120_device, warmup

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
    max_m = int(
        os.environ.get(
            "BLACKWELL_NVFP4_W4A16_MAX_M", os.environ.get("MUSE_TURBO_T4C_MAX_M", "32")
        )
    )
    if n_part == 8704 and k_part == 6656:
        return (17, min(32, max_m))
    if n_part >= 100000 and k_part == 6656:
        return (1, min(8, max_m))
    return (1, min(32, max_m))


def register_linear_hooks() -> None:
    """Attach `HookRegistry` AROUND/AFTER hooks onto SGLang ModelOpt linear methods."""
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    use_w4a4_gemm = _flag("BLACKWELL_NVFP4_GEMM", "SM120_NVFP4_GEMM", "1")
    use_w4a8 = _flag("BLACKWELL_NVFP4_W4A8", "MUSE_TURBO_SM120_W4A8_T4B", "0")
    use_w4a16 = _flag("BLACKWELL_NVFP4_W4A16", "MUSE_TURBO_SM120_W4A16_T4C", "1")
    include_lm_head = _flag("BLACKWELL_NVFP4_INCLUDE_LM_HEAD", "MUSE_TURBO_W4A8_INCLUDE_LM_HEAD", "0")
    drop_marlin = _flag("BLACKWELL_NVFP4_DROP_MARLIN", "", "0")

    def _after_w4a4_process_weights(result, self, layer: torch.nn.Module):
        if (
            getattr(self, "quant_mode", None) == "w4a4"
            and layer.weight.is_cuda
            and is_sm120_device(layer.weight.device)
        ):
            layer._bw_sm120_w4a4_ok = True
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
        if (
            use_w4a4_gemm
            and getattr(layer, "_bw_sm120_w4a4_ok", False)
            and getattr(self, "quant_mode", None) == "w4a4"
            and not getattr(getattr(self, "quant_config", None), "is_awq", False)
            and isinstance(x, torch.Tensor)
            and hasattr(layer, "weight_scale_interleaved")
            and hasattr(layer, "input_scale_inv")
            and hasattr(layer, "alpha")
            and int(layer.weight.shape[0]) == int(getattr(layer, "output_size_per_partition", layer.weight.shape[0]))
        ):
            orig_shape = x.shape
            x_2d = x if x.ndim == 2 else x.reshape(-1, x.shape[-1])
            if can_run_w4a4_linear(
                x_2d,
                layer.weight,
                bias=bias,
                weights_padding_cols=getattr(layer, "weights_padding_cols", 0),
            ):
                _log_once(
                    "sglang_w4a4_dispatch",
                    "Dispatched torch.ops.blackwell_nvfp4.w4a4_linear in SGLang (M=%d, K=%d, N=%d).",
                    int(x_2d.shape[0]),
                    int(x_2d.shape[1]),
                    int(layer.weight.shape[0]),
                )
                out = w4a4_linear(
                    x_2d,
                    layer.weight.data,
                    layer.weight_scale_interleaved.data,
                    layer.alpha.data,
                    layer.input_scale_inv.data,
                )
                return out if x.ndim == 2 else out.reshape(*orig_shape[:-1], int(layer.weight.shape[0]))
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
            x_2d = x.reshape(-1, x.shape[-1])
            m = int(x_2d.shape[0])
            w4a16_range = getattr(layer, "_bw_w4a16_range", None)
            if w4a16_range is not None and w4a16_range[0] <= m <= w4a16_range[1]:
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
                return out.reshape(x.shape[:-1] + (layer.output_size_per_partition,))
            w4a8_min_m = getattr(layer, "_bw_w4a8_min_m", None)
            if w4a8_min_m is not None and m >= w4a8_min_m:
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
                return out.reshape(x.shape[:-1] + (layer.output_size_per_partition,))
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
