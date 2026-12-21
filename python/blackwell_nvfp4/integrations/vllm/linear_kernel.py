"""Drop-in vLLM `NvFp4LinearKernel` subclasses for Blackwell SM120a.

Consumes vLLM's exact in-memory NVFP4 weight & 128x4 swizzled blockscale layout
(`layer.weight`, `layer.weight_scale`, `layer.alpha`, `layer.input_global_scale_inv`)
with zero weight repacking and clean fallback to vLLM's CUTLASS / Marlin kernels
for M > 64 or unaligned shapes.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import torch

from ...ops.w4a4 import can_run_w4a4_linear, w4a4_linear
from ...ops.w4a8 import can_run_w4a8_linear, w4a8_linear
from ...ops.w4a16 import can_run_w4a16_linear, w4a16_linear
from ...workspace import warmup


def _get_vllm_logger(name: str):
    try:
        from vllm.logger import init_logger

        return init_logger(name)
    except Exception:
        return logging.getLogger(name)


logger = _get_vllm_logger("vllm.plugins.blackwell_nvfp4.linear_kernel")
_LOGGED_EVENTS: set[str] = set()
_VLLM_CUSTOM_OP_REGISTERED = False


def _log_once(tag: str, msg: str, *args) -> None:
    if tag not in _LOGGED_EVENTS:
        _LOGGED_EVENTS.add(tag)
        logger.info("[blackwell-nvfp4] " + msg, *args)


def _ensure_vllm_dispatch_op() -> None:
    """Register an opaque custom_op so vLLM V1 torch.compile (SymInt M) dispatches
    blackwell_nvfp4 for M <= max_m and CUTLASS for M > max_m at runtime without
    specializing out the SM120a path during symbolic compilation.
    """
    global _VLLM_CUSTOM_OP_REGISTERED
    if _VLLM_CUSTOM_OP_REGISTERED:
        return

    from vllm._custom_ops import cutlass_scaled_fp4_mm, scaled_fp4_quant
    from vllm.model_executor.layers.quantization.utils.nvfp4_utils import slice_nvfp4_output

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
    ) -> torch.Tensor:
        if (
            bias is None
            and int(weight.shape[0]) == int(output_size)
            and can_run_w4a4_linear(x_2d, weight, max_m=max_m, bias=None)
        ):
            _log_once(
                "vllm_w4a4_dispatch",
                "Dispatched torch.ops.blackwell_nvfp4.w4a4_linear in vLLM (M=%d, K=%d, N=%d).",
                int(x_2d.shape[0]),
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
        fuse_bias = bias is not None and bias_epilogue and int(weight.shape[0]) == int(output_size)
        out = cutlass_scaled_fp4_mm(
            data,
            weight,
            scale,
            weight_scale,
            alpha,
            x_2d.dtype,
            bias=bias if fuse_bias else None,
        )
        out = slice_nvfp4_output(out, output_size)
        if bias is not None and not fuse_bias:
            out = out + bias
        return out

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
    ) -> torch.Tensor:
        return x_2d.new_empty((x_2d.shape[0], output_size), dtype=x_2d.dtype)

    _VLLM_CUSTOM_OP_REGISTERED = True


def _build_kernel_classes():
    from vllm.model_executor.kernels.linear.nvfp4.base import (
        NvFp4LinearKernel,
        NvFp4LinearLayerConfig,
    )
    from vllm.model_executor.kernels.linear.nvfp4.cutlass import (
        CutlassNvFp4LinearKernel,
    )
    from vllm.model_executor.layers.quantization.utils.nvfp4_utils import (
        nvfp4_weight_padding_bytes,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        QuantKey,
        kNvfp4Dynamic,
    )
    from vllm.platforms import current_platform

    class BlackwellNvFp4W4A4LinearKernel(CutlassNvFp4LinearKernel):
        """SM120a Swap-AB + Split-K W4A4 NVFP4 linear kernel with CUTLASS fallback."""

        def __init__(self, config: NvFp4LinearLayerConfig) -> None:
            super().__init__(config)
            self._max_m = int(os.environ.get("BLACKWELL_NVFP4_MAX_M", "64"))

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
            return CutlassNvFp4LinearKernel.is_supported(compute_capability)

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            _ensure_vllm_dispatch_op()
            super().process_weights_after_loading(layer)
            if layer.weight.is_cuda:
                warmup(layer.weight.device, include_w4a4=True, include_w4a16=False)
                _log_once(
                    "vllm_w4a4_ready",
                    "vLLM BlackwellNvFp4W4A4LinearKernel armed on %s (shape=%s).",
                    layer.weight.device,
                    tuple(layer.weight.shape),
                )

        def apply_weights(
            self,
            layer: torch.nn.Module,
            x,
            bias: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            if (
                isinstance(x, torch.Tensor)
                and x.dtype == torch.bfloat16
                and hasattr(layer, "input_global_scale_inv")
                and hasattr(layer, "alpha")
                and nvfp4_weight_padding_bytes(layer) == 0
            ):
                orig_shape = x.shape
                x_2d = x.reshape(-1, x.shape[-1])
                output_size = int(layer.output_size_per_partition)
                out = torch.ops.blackwell_nvfp4.vllm_w4a4_linear(
                    x_2d,
                    layer.weight,
                    layer.weight_scale,
                    layer.alpha,
                    layer.input_global_scale_inv,
                    output_size,
                    self._max_m,
                    bias,
                    bool(getattr(self, "bias_epilogue", False)),
                )
                return out.view(*orig_shape[:-1], output_size)
            return super().apply_weights(layer, x, bias=bias)

    class BlackwellNvFp4W4A16LinearKernel(NvFp4LinearKernel):
        """SM120a W4A16 (small-M) + W4A8 (high-M) kernel over raw NVFP4 weights."""

        def __init__(self, config: NvFp4LinearLayerConfig) -> None:
            super().__init__(config)
            self._use_w4a8 = os.environ.get("BLACKWELL_NVFP4_W4A8", "1") == "1"
            self._w4a8_min_m = int(os.environ.get("BLACKWELL_NVFP4_W4A8_MIN_M", "48"))
            self._fallback_kernel = None

        @classmethod
        def is_supported(
            cls, compute_capability: Optional[int] = None
        ) -> tuple[bool, Optional[str]]:
            if compute_capability is None:
                cc = current_platform.get_device_capability()
                compute_capability = cc.to_int() if cc is not None else -1
            if compute_capability != 120:
                return False, "blackwell-nvfp4 W4A16 requires SM120a (cc=120)"
            return True, None

        @classmethod
        def can_implement(
            cls, config: NvFp4LinearLayerConfig
        ) -> tuple[bool, Optional[str]]:
            if config.act_dtype is not None and config.act_dtype != torch.bfloat16:
                return False, "blackwell-nvfp4 W4A16/W4A8 requires bfloat16 activations"
            return True, None

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            layer._bw_raw_w = layer.weight.data.clone().contiguous()
            layer._bw_raw_ws = layer.weight_scale.data.clone().contiguous()
            wgs = getattr(layer, "weight_global_scale", getattr(layer, "weight_scale_2", None))
            if wgs is not None:
                layer._bw_raw_wgs = wgs.data.max().reshape(1).to(torch.float32).clone().contiguous()
            if layer.weight.is_cuda:
                warmup(
                    layer.weight.device,
                    include_w4a4=False,
                    include_w4a8=self._use_w4a8,
                    include_w4a16=True,
                )
            try:
                from vllm.model_executor.kernels.linear.nvfp4.marlin import (
                    MarlinNvFp4LinearKernel,
                )

                self._fallback_kernel = MarlinNvFp4LinearKernel(self.config)
                self._fallback_kernel.process_weights_after_loading(layer)
            except Exception:
                self._fallback_kernel = None

        def apply_weights(
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            if isinstance(x, torch.Tensor) and x.dtype == torch.bfloat16 and hasattr(layer, "_bw_raw_wgs"):
                orig_shape = x.shape
                x_2d = x.reshape(-1, x.shape[-1])
                if can_run_w4a16_linear(x_2d, layer._bw_raw_w, layer._bw_raw_ws):
                    out = w4a16_linear(x_2d, layer._bw_raw_w, layer._bw_raw_ws, layer._bw_raw_wgs)
                    if bias is not None:
                        out = out + bias
                    return out.view(*orig_shape[:-1], layer.output_size_per_partition)
                if self._use_w4a8 and can_run_w4a8_linear(
                    x_2d, layer._bw_raw_w, layer._bw_raw_ws, min_m=self._w4a8_min_m
                ):
                    out = w4a8_linear(x_2d, layer._bw_raw_w, layer._bw_raw_ws, layer._bw_raw_wgs)
                    if bias is not None:
                        out = out + bias
                    return out.view(*orig_shape[:-1], layer.output_size_per_partition)
            if self._fallback_kernel is not None:
                return self._fallback_kernel.apply_weights(layer, x, bias=bias)
            raise RuntimeError(
                "blackwell-nvfp4 W4A16 received unsupported shape/M and Marlin fallback is unavailable."
            )

    return BlackwellNvFp4W4A4LinearKernel, BlackwellNvFp4W4A16LinearKernel


def register_sm120_linear_kernels() -> None:
    """Prepend SM120a NVFP4 linear kernel into vLLM's CUDA NVFP4 kernel priority table."""
    try:
        from vllm.model_executor.kernels import linear as linear_mod
        from vllm.platforms import PlatformEnum
    except ImportError:
        logger.debug("[blackwell-nvfp4] vLLM linear kernel registry not found; skipping auto-insert.")
        return

    w4a4_cls, _w4a16_cls = _build_kernel_classes()
    possible = getattr(linear_mod, "_POSSIBLE_NVFP4_KERNELS", None)
    if isinstance(possible, dict):
        cuda_list = list(possible.get(PlatformEnum.CUDA, ()))
        if w4a4_cls not in cuda_list:
            possible[PlatformEnum.CUDA] = [w4a4_cls] + cuda_list
            logger.info("[blackwell-nvfp4] Prepended BlackwellNvFp4W4A4LinearKernel to vLLM CUDA NVFP4 kernels.")
