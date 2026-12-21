"""High-level Small-M Swap-AB + Split-K W4A16_NVFP4 operators."""

from __future__ import annotations

import os
from typing import Optional

import torch

from ..workspace import get_t4c_partials

T4C_MAX_M = 32


def _default_max_m() -> int:
    return int(
        os.environ.get(
            "BLACKWELL_NVFP4_W4A16_MAX_M",
            os.environ.get("MUSE_TURBO_T4C_MAX_M", "32"),
        )
    )


@torch.library.custom_op("blackwell_nvfp4::w4a16_linear", mutates_args=())
def _w4a16_linear_op(
    x: torch.Tensor,
    w_fp4: torch.Tensor,
    w_sf: torch.Tensor,
    w_global_scale: torch.Tensor,
) -> torch.Tensor:
    m = int(x.shape[0])
    n = int(w_fp4.shape[0])
    x_c = x if x.is_contiguous() else x.contiguous()
    partials = get_t4c_partials(x_c.device)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x_c.device)
    torch.ops.blackwell_nvfp4.w4a16_gemm(x_c, w_fp4, w_sf, w_global_scale, partials, out)
    return out


@torch.library.custom_op("blackwell_nvfp4::w4a16_linear_postnorm_res", mutates_args=())
def _w4a16_linear_postnorm_res_op(
    x: torch.Tensor,
    w_fp4: torch.Tensor,
    w_sf: torch.Tensor,
    w_global_scale: torch.Tensor,
    norm_w: torch.Tensor,
    residual: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    x_c = x if x.is_contiguous() else x.contiguous()
    res_c = residual if residual.is_contiguous() else residual.contiguous()
    partials = get_t4c_partials(x_c.device)
    out = torch.empty_like(res_c)
    torch.ops.blackwell_nvfp4.w4a16_gemm_postnorm_res(
        x_c, w_fp4, w_sf, w_global_scale, norm_w, res_c, float(eps), partials, out
    )
    return out


def w4a16_linear(
    x: torch.Tensor,
    w_fp4: torch.Tensor,
    w_sf: torch.Tensor,
    w_global_scale: torch.Tensor,
) -> torch.Tensor:
    """Run SM120a Small-M Swap-AB + Split-K W4A16_NVFP4 linear projection."""
    return torch.ops.blackwell_nvfp4.w4a16_linear(x, w_fp4, w_sf, w_global_scale)


def w4a16_linear_postnorm_res(
    x: torch.Tensor,
    w_fp4: torch.Tensor,
    w_sf: torch.Tensor,
    w_global_scale: torch.Tensor,
    norm_w: torch.Tensor,
    residual: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Run fused SM120a W4A16 GEMM + Split-K Reduce + Post-Attn RMSNorm + Residual Add."""
    return torch.ops.blackwell_nvfp4.w4a16_linear_postnorm_res(
        x, w_fp4, w_sf, w_global_scale, norm_w, residual, float(eps)
    )


def can_run_w4a16_linear(
    x: torch.Tensor,
    w_fp4: torch.Tensor,
    w_sf: torch.Tensor,
    *,
    max_m: Optional[int] = None,
) -> bool:
    """Validate eligibility for SM120a W4A16 Swap-AB GEMM."""
    if not isinstance(x, torch.Tensor) or x.ndim != 2 or x.dtype != torch.bfloat16 or not x.is_cuda:
        return False
    limit_m = min(T4C_MAX_M, _default_max_m() if max_m is None else int(max_m))
    m, k = int(x.shape[0]), int(x.shape[1])
    if m < 1 or m > limit_m or (k % 128) != 0:
        return False
    if w_fp4.ndim != 2 or w_sf.ndim != 2 or not (w_fp4.is_contiguous() and w_sf.is_contiguous()):
        return False
    n = int(w_fp4.shape[0])
    return (n % 64) == 0 and int(w_fp4.shape[1]) == k // 2 and w_sf.shape == (n, k // 16)


def can_run_w4a16_postnorm_res(
    x: torch.Tensor,
    w_fp4: torch.Tensor,
    w_sf: torch.Tensor,
    residual: torch.Tensor,
    *,
    max_m: Optional[int] = None,
) -> bool:
    """Validate eligibility for fused W4A16 GEMM + Post-Norm + Residual Add."""
    if not can_run_w4a16_linear(x, w_fp4, w_sf, max_m=max_m):
        return False
    n = int(w_fp4.shape[0])
    if n > 8192:
        return False
    return (
        isinstance(residual, torch.Tensor)
        and residual.is_cuda
        and residual.dtype == torch.bfloat16
        and residual.shape == (int(x.shape[0]), n)
    )
