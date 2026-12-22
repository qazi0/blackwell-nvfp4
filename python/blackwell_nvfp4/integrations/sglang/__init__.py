"""SGLang `sglang.srt.plugins` entry point for `blackwell-nvfp4`.

Discovered automatically via `[project.entry-points."sglang.srt.plugins"]` when
`blackwell-nvfp4` is installed alongside SGLang. Controlled by environment
variables:
  - `BLACKWELL_NVFP4_ENABLE=1` (default `1` on SM120 GPUs; set `0` to disable)
  - `BLACKWELL_NVFP4_MLP=1` (fused pre-norm & post-norm W4A4 MLPs)
  - `BLACKWELL_NVFP4_GEMM=1` (standalone W4A4 Swap-AB linear fast path)
  - `BLACKWELL_NVFP4_W4A8=1` (W4A8 FP8xNVFP4 high-M linear path)
  - `BLACKWELL_NVFP4_W4A16=1` (W4A16 Swap-AB small-M linear & postnorm path)
  - `BLACKWELL_NVFP4_DROP_MARLIN=1` (skip Marlin repacking on fully covered W4A16 layers)
  - `BLACKWELL_NVFP4_HYBRID_SPEC=1` (register `MUSE_HYBRID` speculative algorithm)
  - `BLACKWELL_NVFP4_SGLANG_SUFFIX=1` (256K C++20 suffix + zero-regression miss bypass on NGRAM)
"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

_REGISTERED = False


def _env_flag(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


def register() -> None:
    """Register blackwell-nvfp4 SGLang hooks and speculative algorithm plugin."""
    global _REGISTERED
    if _REGISTERED:
        return

    if not _env_flag("BLACKWELL_NVFP4_ENABLE", "1"):
        logger.info("[blackwell-nvfp4] SGLang plugin disabled via BLACKWELL_NVFP4_ENABLE=0.")
        return

    import blackwell_nvfp4

    if not blackwell_nvfp4.has_cuda_kernels():
        logger.debug("[blackwell-nvfp4] Native SM120a CUDA kernels unavailable; skipping SGLang hooks.")
        return

    # Defer SM120 GPU capability checks to worker-side weight loading so
    # load_plugins() in the parent HTTP server never initializes CUDA pre-fork.
    from .attn_hooks import register_attn_hooks
    from .linear_hooks import register_linear_hooks
    from .mlp_hooks import register_mlp_hooks

    register_linear_hooks()
    register_mlp_hooks()
    register_attn_hooks()

    if _env_flag("BLACKWELL_NVFP4_HYBRID_SPEC", "1"):
        from .hybrid_spec import register_hybrid_spec_algorithm

        register_hybrid_spec_algorithm()

    if _env_flag("BLACKWELL_NVFP4_SGLANG_SUFFIX", "1"):
        from .suffix_hooks import register_suffix_hooks

        register_suffix_hooks()

    _REGISTERED = True
    logger.info("[blackwell-nvfp4] Registered SGLang SM120a plugin hooks.")
