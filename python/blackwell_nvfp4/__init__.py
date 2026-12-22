"""Standalone SM120a Blackwell Dense NVFP4 PTX Kernels And Hybrid Speculative Ops.

Exposes `torch.ops.blackwell_nvfp4.*` custom operators (W4A4 Swap-AB MLP/GEMM,
W4A8 1x128 FP8xNVFP4, W4A16 Swap-AB, GPU DFlash-2 tree extractor, and bare-metal
C++ Stage-0 suffix matcher) with full FakeTensor/Meta registrations and CUDA
graph capture safety.
"""

from __future__ import annotations

import logging
from typing import Optional

__version__ = "0.2.0"

logger = logging.getLogger(__name__)

_NATIVE_LOADED: bool = False
_NATIVE_LOAD_ERROR: Optional[BaseException] = None

try:
    import torch  # noqa: F401

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    _HAS_TORCH = False

if _HAS_TORCH:
    try:
        from . import _C as _C  # noqa: F401

        _NATIVE_LOADED = True
    except ImportError as exc:
        _NATIVE_LOAD_ERROR = exc
        logger.debug(
            "blackwell_nvfp4._C native extension not loaded (%s); "
            "pure-Python fallbacks remain available.",
            exc,
        )

    # Register high-level composite custom ops and FakeTensor/Meta kernels.
    from .ops import w4a4 as _w4a4_ops  # noqa: F401
    from .ops import w4a8 as _w4a8_ops  # noqa: F401
    from .ops import w4a16 as _w4a16_ops  # noqa: F401
    from .ops import nvfp4_attn as _nvfp4_attn_ops  # noqa: F401
    from . import _meta as _meta  # noqa: F401

    _meta.register_all_fake_impls()
    _nvfp4_attn_ops._register_fake_if_needed()

    from .ops.w4a4 import (
        w4a4_linear,
        w4a4_mlp_postnorm,
        w4a4_mlp_prenorm,
    )
    from .ops.w4a8 import w4a8_linear
    from .ops.w4a16 import (
        w4a16_gate_up_swiglu,
        w4a16_linear,
        w4a16_linear_postnorm_res,
        w4a16_linear_rmsnorm,
        w4a16_rmsnorm_linear,
    )
    from .ops.nvfp4_attn import (
        bf16_swa_attn,
        nvfp4_nope_attn,
        warmup_nvfp4_attn,
    )
else:
    w4a4_linear = None  # type: ignore[assignment]
    w4a4_mlp_postnorm = None  # type: ignore[assignment]
    w4a4_mlp_prenorm = None  # type: ignore[assignment]
    w4a8_linear = None  # type: ignore[assignment]
    w4a16_gate_up_swiglu = None  # type: ignore[assignment]
    w4a16_linear = None  # type: ignore[assignment]
    w4a16_linear_postnorm_res = None  # type: ignore[assignment]
    w4a16_linear_rmsnorm = None  # type: ignore[assignment]
    w4a16_rmsnorm_linear = None  # type: ignore[assignment]
    bf16_swa_attn = None  # type: ignore[assignment]
    nvfp4_nope_attn = None  # type: ignore[assignment]
    warmup_nvfp4_attn = None  # type: ignore[assignment]

from .workspace import (  # noqa: E402
    get_t4a_scratch,
    get_t4b_scratch,
    get_t4c_partials,
    is_sm120_device,
    release_workspaces,
    warmup,
)
from .ops.suffix import SuffixMatcher  # noqa: E402


def is_native_available() -> bool:
    """Return True when the compiled `_C` extension is loaded."""
    return _NATIVE_LOADED


def has_cuda_kernels() -> bool:
    """Return True when `_C` was built with SM120a CUDA kernels enabled."""
    if not (_HAS_TORCH and _NATIVE_LOADED):
        return False
    import torch

    op = getattr(getattr(torch.ops, "blackwell_nvfp4", None), "has_cuda_kernels", None)
    return bool(op()) if op is not None else False


__all__ = [
    "__version__",
    "SuffixMatcher",
    "bf16_swa_attn",
    "get_t4a_scratch",
    "get_t4b_scratch",
    "get_t4c_partials",
    "has_cuda_kernels",
    "is_native_available",
    "is_sm120_device",
    "nvfp4_nope_attn",
    "release_workspaces",
    "w4a4_linear",
    "w4a4_mlp_postnorm",
    "w4a4_mlp_prenorm",
    "w4a8_linear",
    "w4a16_gate_up_swiglu",
    "w4a16_linear",
    "w4a16_linear_postnorm_res",
    "w4a16_linear_rmsnorm",
    "w4a16_rmsnorm_linear",
    "warmup",
    "warmup_nvfp4_attn",
]
