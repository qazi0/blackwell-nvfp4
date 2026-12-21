"""vLLM `@register_quantization_config("blackwell_nvfp4")` out-of-tree quant config."""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional


def _get_vllm_logger(name: str):
    try:
        from vllm.logger import init_logger

        return init_logger(name)
    except Exception:
        return logging.getLogger(name)


logger = _get_vllm_logger("vllm.plugins.blackwell_nvfp4.quant_config")

_QUANT_REGISTERED = False


def register_blackwell_quant_config() -> None:
    """Register `--quantization blackwell_nvfp4` in vLLM's quantization registry."""
    global _QUANT_REGISTERED
    if _QUANT_REGISTERED:
        return

    try:
        from vllm.model_executor.layers.quantization import (
            register_quantization_config,
        )
        from vllm.model_executor.layers.quantization.modelopt import (
            ModelOptNvFp4Config,
        )
    except ImportError:
        logger.debug("[blackwell-nvfp4] vLLM ModelOptNvFp4Config unavailable; skipping quant registration.")
        return

    from .linear_kernel import _build_kernel_classes

    w4a4_cls, w4a16_cls = _build_kernel_classes()

    @register_quantization_config("blackwell_nvfp4")
    class BlackwellNvFp4QuantConfig(ModelOptNvFp4Config):
        """ModelOpt NVFP4 config dispatching dense linears through `blackwell-nvfp4` SM120a kernels."""

        def get_name(self) -> str:
            return "blackwell_nvfp4"

        @classmethod
        def from_config(cls, config: Dict[str, Any]) -> "BlackwellNvFp4QuantConfig":
            base = ModelOptNvFp4Config.from_config(config)
            base.__class__ = cls
            return base

        def get_quant_method(self, layer, prefix: str) -> Optional[Any]:
            method = super().get_quant_method(layer, prefix)
            if method is not None and hasattr(method, "kernel"):
                from vllm.model_executor.kernels.linear.nvfp4.base import (
                    NvFp4LinearLayerConfig,
                )

                use_a16 = getattr(self, "quant_method", "NVFP4") == "W4A16_NVFP4"
                cfg = NvFp4LinearLayerConfig(act_dtype=getattr(method, "input_dtype", None))
                method.kernel = w4a16_cls(cfg) if use_a16 else w4a4_cls(cfg)
            return method

    _QUANT_REGISTERED = True
    logger.info("[blackwell-nvfp4] Registered vLLM quantization config: blackwell_nvfp4.")
