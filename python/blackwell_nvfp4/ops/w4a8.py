"""High-level Dynamic 1x128 W4A8 (FP8 E4M3 x NVFP4) operators."""

from __future__ import annotations

import os
from typing import Optional

import torch

from ..workspace import T4B_STATIC_MAX_K, T4B_STATIC_MAX_M, get_t4b_scratch


def _default_use_mxf8() -> bool:
    return os.environ.get("BLACKWELL_NVFP4_W4A8_MXF8", "0") == "1"


@torch.library.custom_op("blackwell_nvfp4::w4a8_linear", mutates_args=())
def _w4a8_linear_op(
    x: torch.Tensor,
    w_fp4: torch.Tensor,
    w_sf: torch.Tensor,
    w_global_scale: torch.Tensor,
    use_mxf8: bool = False,
) -> torch.Tensor:
    m, k = int(x.shape[0]), int(x.shape[1])
    n = int(w_fp4.shape[0])
    x_c = x if x.is_contiguous() else x.contiguous()
    act_fp8_pool, act_sc_pool, partials = get_t4b_scratch(x_c.device)

    m_pad = (m + 3) & ~3
    num_k128 = k // 128
    if (
        m * k <= T4B_STATIC_MAX_M * T4B_STATIC_MAX_K
        and m_pad * num_k128 <= T4B_STATIC_MAX_M * (T4B_STATIC_MAX_K // 128)
    ):
        act_fp8 = act_fp8_pool[: m * k].view(m, k)
        act_sc = act_sc_pool[: num_k128 * m_pad].view(num_k128, m_pad)
    else:
        act_fp8 = torch.empty((m, k), dtype=torch.uint8, device=x_c.device)
        act_sc = torch.empty((num_k128, m_pad), dtype=torch.float32, device=x_c.device)

    out = torch.empty((m, n), dtype=torch.bfloat16, device=x_c.device)
    torch.ops.blackwell_nvfp4.quant_bf16_to_fp8_1x128(x_c, act_fp8, act_sc)
    torch.ops.blackwell_nvfp4.w4a8_gemm_1x128(
        act_fp8, act_sc, w_fp4, w_sf, w_global_scale, partials, out, bool(use_mxf8)
    )
    return out


def w4a8_linear(
    x: torch.Tensor,
    w_fp4: torch.Tensor,
    w_sf: torch.Tensor,
    w_global_scale: torch.Tensor,
    *,
    use_mxf8: Optional[bool] = None,
) -> torch.Tensor:
    """Run SM120a Dynamic 1x128 W4A8 linear projection.

    Set `use_mxf8=True` (or `BLACKWELL_NVFP4_W4A8_MXF8=1`) to select the
    opt-in unit-scale `kind::mxf8f6f4.block_scale` 2x FP8 MMA path.
    """
    mxf8 = _default_use_mxf8() if use_mxf8 is None else bool(use_mxf8)
    return torch.ops.blackwell_nvfp4.w4a8_linear(x, w_fp4, w_sf, w_global_scale, mxf8)


def can_run_w4a8_linear(
    x: torch.Tensor,
    w_fp4: torch.Tensor,
    w_sf: torch.Tensor,
    *,
    min_m: int = 48,
) -> bool:
    """Validate eligibility for SM120a W4A8 linear projection."""
    if not isinstance(x, torch.Tensor) or x.ndim != 2 or x.dtype != torch.bfloat16 or not x.is_cuda:
        return False
    m, k = int(x.shape[0]), int(x.shape[1])
    if m < int(min_m) or (k % 128) != 0:
        return False
    if w_fp4.ndim != 2 or w_sf.ndim != 2 or not (w_fp4.is_contiguous() and w_sf.is_contiguous()):
        return False
    n = int(w_fp4.shape[0])
    if (n % 64) != 0 or int(w_fp4.shape[1]) != k // 2 or w_sf.shape != (n, k // 16):
        return False
    return True
