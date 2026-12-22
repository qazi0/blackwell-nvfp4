"""vLLM `vllm.general_plugins` entry point for `blackwell-nvfp4`.

Discovered automatically across all vLLM worker processes via
`[project.entry-points."vllm.general_plugins"]`. Idempotent across repeated
calls as required by `vllm/plugins/__init__.py`.
"""

from __future__ import annotations

import logging
import os


def _get_vllm_logger(name: str):
    try:
        from vllm.logger import init_logger

        return init_logger(name)
    except Exception:
        return logging.getLogger(name)


logger = _get_vllm_logger("vllm.plugins.blackwell_nvfp4")

_REGISTERED = False


def _env_flag(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


def _mark_frontend_neutral() -> None:
    """Declare blackwell-nvfp4 frontend-neutral so vLLM keeps the vllm-rs Rust frontend."""
    try:
        import vllm.entrypoints.launchers.frontend_selection as fs

        neutral = getattr(fs, "_FRONTEND_NEUTRAL_GENERAL_PLUGINS", None)
        if isinstance(neutral, frozenset):
            entry = ("blackwell-nvfp4", "blackwell_nvfp4")
            if entry not in neutral:
                fs._FRONTEND_NEUTRAL_GENERAL_PLUGINS = neutral | frozenset({entry})
    except Exception:
        pass


def register() -> None:
    """Register blackwell-nvfp4 quantization config and SM120a linear kernels in vLLM."""
    global _REGISTERED
    if _REGISTERED:
        return

    # blackwell-nvfp4 only hooks CUDA linear kernels and never registers HTTP routes.
    _mark_frontend_neutral()

    if not _env_flag("BLACKWELL_NVFP4_ENABLE", "1"):
        logger.info("[blackwell-nvfp4] vLLM plugin disabled via BLACKWELL_NVFP4_ENABLE=0.")
        return

    import blackwell_nvfp4

    if not blackwell_nvfp4.has_cuda_kernels():
        logger.debug("[blackwell-nvfp4] Native SM120a CUDA kernels unavailable; skipping vLLM hooks.")
        return

    # Defer SM120 capability checks to kernel.is_supported() so load_general_plugins()
    # in the parent vLLM process never initializes CUDA before worker fork/spawn.
    from .quant_config import register_blackwell_quant_config
    from .linear_kernel import register_sm120_linear_kernels
    from .suffix_proposer import register_vllm_suffix_proposer

    register_blackwell_quant_config()
    if _env_flag("BLACKWELL_NVFP4_VLLM_AUTO_KERNEL", "1"):
        register_sm120_linear_kernels()
    if _env_flag("BLACKWELL_NVFP4_VLLM_SUFFIX", "1"):
        register_vllm_suffix_proposer()

    _REGISTERED = True
    logger.info("[blackwell-nvfp4] Registered vLLM SM120a general plugin.")
