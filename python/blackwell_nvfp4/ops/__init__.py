"""High-level Python operator wrappers over `torch.ops.blackwell_nvfp4.*`."""

from .suffix import SuffixMatcher

try:
    import torch as _torch  # noqa: F401

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    _HAS_TORCH = False

if _HAS_TORCH:
    from .w4a4 import (
        can_run_w4a4_linear,
        can_run_w4a4_mlp_postnorm,
        can_run_w4a4_mlp_prenorm,
        w4a4_linear,
        w4a4_mlp_postnorm,
        w4a4_mlp_prenorm,
    )
    from .w4a8 import can_run_w4a8_linear, w4a8_linear
    from .w4a16 import (
        can_run_w4a16_linear,
        can_run_w4a16_postnorm_res,
        w4a16_linear,
        w4a16_linear_postnorm_res,
    )
    from .tree import DFlashTreeBuilder

    __all__ = [
        "DFlashTreeBuilder",
        "SuffixMatcher",
        "can_run_w4a4_linear",
        "can_run_w4a4_mlp_postnorm",
        "can_run_w4a4_mlp_prenorm",
        "can_run_w4a8_linear",
        "can_run_w4a16_linear",
        "can_run_w4a16_postnorm_res",
        "w4a4_linear",
        "w4a4_mlp_postnorm",
        "w4a4_mlp_prenorm",
        "w4a8_linear",
        "w4a16_linear",
        "w4a16_linear_postnorm_res",
    ]
else:
    __all__ = ["SuffixMatcher"]
