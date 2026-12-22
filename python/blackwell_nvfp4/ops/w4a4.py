"""High-level W4A4 NVFP4 Swap-AB + Split-K operators over `torch.ops.blackwell_nvfp4`."""

from __future__ import annotations

import os
from typing import Optional

import torch

from ..workspace import T4A_MAX_K, T4A_MAX_M, get_t4a_scratch


def _explicit_max_m() -> Optional[int]:
    val = os.environ.get(
        "BLACKWELL_NVFP4_MAX_M",
        os.environ.get("SM120_NVFP4_MAX_M", os.environ.get("MUSE_TURBO_T4A_MAX_M")),
    )
    return int(val) if val is not None else None


def _default_max_m() -> int:
    explicit = _explicit_max_m()
    return explicit if explicit is not None else T4A_MAX_M


def _default_linear_max_m(n_out: int) -> int:
    explicit = _explicit_max_m()
    if explicit is not None:
        return explicit
    return T4A_MAX_M if int(n_out) <= 8192 else 64


@torch.library.custom_op("blackwell_nvfp4::w4a4_linear", mutates_args=())
def _w4a4_linear_op(
    x: torch.Tensor,
    w_fp4: torch.Tensor,
    w_sf: torch.Tensor,
    alpha: torch.Tensor,
    input_scale_inv: torch.Tensor,
) -> torch.Tensor:
    m, k = int(x.shape[0]), int(x.shape[1])
    n = int(w_fp4.shape[0])
    x_c = x if x.is_contiguous() else x.contiguous()
    act_fp4_pool, act_sf_pool, _, _, partials = get_t4a_scratch(x_c.device)
    act_fp4 = act_fp4_pool[: m * (k // 2)].view(m, k // 2)
    act_sf = act_sf_pool[: 128 * (k // 16)].view(128, k // 16)

    out = torch.empty((m, n), dtype=torch.bfloat16, device=x_c.device)
    torch.ops.blackwell_nvfp4.bf16_to_fp4_quant(x_c, input_scale_inv, act_fp4, act_sf)
    torch.ops.blackwell_nvfp4.w4a4_gemm(act_fp4, act_sf, w_fp4, w_sf, alpha, partials, out)
    return out


@torch.library.custom_op("blackwell_nvfp4::w4a4_mlp_prenorm", mutates_args=())
def _w4a4_mlp_prenorm_op(
    x: torch.Tensor,
    gu_w: torch.Tensor,
    gu_sf: torch.Tensor,
    gu_alpha: torch.Tensor,
    gu_in_scale_inv: torch.Tensor,
    dn_w: torch.Tensor,
    dn_sf: torch.Tensor,
    dn_alpha: torch.Tensor,
    dn_in_scale_inv: torch.Tensor,
    residual: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    m, h = int(x.shape[0]), int(x.shape[1])
    i_dim = int(dn_w.shape[1]) * 2
    x_c = x if x.is_contiguous() else x.contiguous()

    act_fp4_pool, act_sf_pool, mid_fp4_pool, mid_sf_pool, partials = get_t4a_scratch(x_c.device)
    act_fp4 = act_fp4_pool[: m * (h // 2)].view(m, h // 2)
    act_sf = act_sf_pool[: 128 * (h // 16)].view(128, h // 16)
    mid_fp4 = mid_fp4_pool[: m * (i_dim // 2)].view(m, i_dim // 2)
    mid_sf = mid_sf_pool[: 128 * (i_dim // 16)].view(128, i_dim // 16)

    out = torch.empty_like(x_c)
    torch.ops.blackwell_nvfp4.bf16_to_fp4_quant(x_c, gu_in_scale_inv, act_fp4, act_sf)
    torch.ops.blackwell_nvfp4.fused_gate_up_swiglu_fp4(
        act_fp4, act_sf, gu_w, gu_sf, gu_alpha, dn_in_scale_inv, mid_fp4, mid_sf
    )
    if residual is None:
        torch.ops.blackwell_nvfp4.w4a4_gemm(
            mid_fp4, mid_sf, dn_w, dn_sf, dn_alpha, partials, out
        )
    else:
        res_c = residual if residual.is_contiguous() else residual.contiguous()
        torch.ops.blackwell_nvfp4.w4a4_gemm_res(
            mid_fp4, mid_sf, dn_w, dn_sf, dn_alpha, res_c, partials, out
        )
    return out


@torch.library.custom_op("blackwell_nvfp4::w4a4_mlp_postnorm", mutates_args=())
def _w4a4_mlp_postnorm_op(
    x: torch.Tensor,
    pre_norm_w: torch.Tensor,
    pre_eps: float,
    gu_w: torch.Tensor,
    gu_sf: torch.Tensor,
    gu_alpha: torch.Tensor,
    gu_in_scale_inv: torch.Tensor,
    dn_w: torch.Tensor,
    dn_sf: torch.Tensor,
    dn_alpha: torch.Tensor,
    dn_in_scale_inv: torch.Tensor,
    post_norm_w: torch.Tensor,
    post_eps: float,
) -> torch.Tensor:
    m, h = int(x.shape[0]), int(x.shape[1])
    i_dim = int(dn_w.shape[1]) * 2
    x_c = x if x.is_contiguous() else x.contiguous()

    act_fp4_pool, act_sf_pool, mid_fp4_pool, mid_sf_pool, partials = get_t4a_scratch(x_c.device)
    act_fp4 = act_fp4_pool[: m * (h // 2)].view(m, h // 2)
    act_sf = act_sf_pool[: 128 * (h // 16)].view(128, h // 16)
    mid_fp4 = mid_fp4_pool[: m * (i_dim // 2)].view(m, i_dim // 2)
    mid_sf = mid_sf_pool[: 128 * (i_dim // 16)].view(128, i_dim // 16)

    out = torch.empty_like(x_c)
    torch.ops.blackwell_nvfp4.fused_rmsnorm_fp4_quant(
        x_c, pre_norm_w, gu_in_scale_inv, float(pre_eps), act_fp4, act_sf
    )
    torch.ops.blackwell_nvfp4.fused_gate_up_swiglu_fp4(
        act_fp4, act_sf, gu_w, gu_sf, gu_alpha, dn_in_scale_inv, mid_fp4, mid_sf
    )
    torch.ops.blackwell_nvfp4.w4a4_gemm_postnorm_res(
        mid_fp4,
        mid_sf,
        dn_w,
        dn_sf,
        dn_alpha,
        post_norm_w,
        x_c,
        float(post_eps),
        partials,
        out,
    )
    return out


def w4a4_linear(
    x: torch.Tensor,
    w_fp4: torch.Tensor,
    w_sf: torch.Tensor,
    alpha: torch.Tensor,
    input_scale_inv: torch.Tensor,
) -> torch.Tensor:
    """Run standalone SM120a Swap-AB + Split-K W4A4 NVFP4 linear projection."""
    return torch.ops.blackwell_nvfp4.w4a4_linear(x, w_fp4, w_sf, alpha, input_scale_inv)


def w4a4_mlp_prenorm(
    x: torch.Tensor,
    gu_w: torch.Tensor,
    gu_sf: torch.Tensor,
    gu_alpha: torch.Tensor,
    gu_in_scale_inv: torch.Tensor,
    dn_w: torch.Tensor,
    dn_sf: torch.Tensor,
    dn_alpha: torch.Tensor,
    dn_in_scale_inv: torch.Tensor,
    residual: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run fused 3-op pre-norm W4A4 NVFP4 MLP (Qwen3, Qwen2.5, Qwen2, Llama-3, Mistral)."""
    return torch.ops.blackwell_nvfp4.w4a4_mlp_prenorm(
        x,
        gu_w,
        gu_sf,
        gu_alpha,
        gu_in_scale_inv,
        dn_w,
        dn_sf,
        dn_alpha,
        dn_in_scale_inv,
        residual,
    )


def w4a4_mlp_postnorm(
    x: torch.Tensor,
    pre_norm_w: torch.Tensor,
    pre_eps: float,
    gu_w: torch.Tensor,
    gu_sf: torch.Tensor,
    gu_alpha: torch.Tensor,
    gu_in_scale_inv: torch.Tensor,
    dn_w: torch.Tensor,
    dn_sf: torch.Tensor,
    dn_alpha: torch.Tensor,
    dn_in_scale_inv: torch.Tensor,
    post_norm_w: torch.Tensor,
    post_eps: float,
) -> torch.Tensor:
    """Run fused 4-op post-norm W4A4 NVFP4 FFN (Muse-Glimmer, Gemma-3)."""
    return torch.ops.blackwell_nvfp4.w4a4_mlp_postnorm(
        x,
        pre_norm_w,
        float(pre_eps),
        gu_w,
        gu_sf,
        gu_alpha,
        gu_in_scale_inv,
        dn_w,
        dn_sf,
        dn_alpha,
        dn_in_scale_inv,
        post_norm_w,
        float(post_eps),
    )


def can_run_w4a4_linear(
    x: torch.Tensor,
    w_fp4: torch.Tensor,
    *,
    w_sf: Optional[torch.Tensor] = None,
    max_m: Optional[int] = None,
    bias: Optional[torch.Tensor] = None,
    weights_padding_cols: int = 0,
) -> bool:
    """Validate eligibility for standalone W4A4 Swap-AB linear projection."""
    if bias is not None or weights_padding_cols != 0:
        return False
    if not isinstance(x, torch.Tensor) or x.ndim != 2 or x.dtype != torch.bfloat16 or not x.is_cuda:
        return False
    if w_fp4.ndim != 2 or not w_fp4.is_contiguous():
        return False
    n = int(w_fp4.shape[0])
    limit_m = min(T4A_MAX_M, _default_linear_max_m(n) if max_m is None else int(max_m))
    m, k = int(x.shape[0]), int(x.shape[1])
    if m < 1 or m > limit_m or k > T4A_MAX_K or (k % 256) != 0:
        return False
    if n <= 0 or (n % 64) != 0 or int(w_fp4.shape[1]) != k // 2:
        return False
    if w_sf is not None:
        if not isinstance(w_sf, torch.Tensor) or not w_sf.is_cuda or not w_sf.is_contiguous():
            return False
        min_w_sf = ((n + 127) // 128) * 128 * (k // 16)
        if w_sf.numel() < min_w_sf:
            return False
    elif (n % 128) != 0:
        # sf_offset_128x4 indexes 128-row swizzled tiles; without w_sf capacity proof, require N % 128 == 0.
        return False
    return True


def can_run_w4a4_mlp_prenorm(
    x: torch.Tensor,
    gu_w: torch.Tensor,
    dn_w: torch.Tensor,
    *,
    gu_sf: Optional[torch.Tensor] = None,
    dn_sf: Optional[torch.Tensor] = None,
    max_m: Optional[int] = None,
) -> bool:
    """Validate eligibility for fused pre-norm W4A4 MLP."""
    if not isinstance(x, torch.Tensor) or x.ndim != 2 or x.dtype != torch.bfloat16 or not x.is_cuda:
        return False
    limit_m = min(T4A_MAX_M, _default_max_m() if max_m is None else int(max_m))
    m, h = int(x.shape[0]), int(x.shape[1])
    if m < 1 or m > limit_m or h > 12288 or (h % 256) != 0:
        return False
    if not (gu_w.is_contiguous() and dn_w.is_contiguous() and gu_w.ndim == 2 and dn_w.ndim == 2):
        return False
    i_dim = int(dn_w.shape[1]) * 2
    if i_dim > T4A_MAX_K or (i_dim % 256) != 0:
        return False
    if not (gu_w.shape == (2 * i_dim, h // 2) and dn_w.shape == (h, i_dim // 2)):
        return False
    if gu_sf is not None:
        if not isinstance(gu_sf, torch.Tensor) or not gu_sf.is_cuda or not gu_sf.is_contiguous():
            return False
        if gu_sf.numel() < ((2 * i_dim + 127) // 128) * 128 * (h // 16):
            return False
    if dn_sf is not None:
        if not isinstance(dn_sf, torch.Tensor) or not dn_sf.is_cuda or not dn_sf.is_contiguous():
            return False
        if dn_sf.numel() < ((h + 127) // 128) * 128 * (i_dim // 16):
            return False
    return True


def can_run_w4a4_mlp_postnorm(
    x: torch.Tensor,
    gu_w: torch.Tensor,
    dn_w: torch.Tensor,
    *,
    gu_sf: Optional[torch.Tensor] = None,
    dn_sf: Optional[torch.Tensor] = None,
    max_m: Optional[int] = None,
) -> bool:
    """Validate eligibility for fused post-norm 4-op W4A4 FFN (H <= 8192)."""
    if not can_run_w4a4_mlp_prenorm(x, gu_w, dn_w, gu_sf=gu_sf, dn_sf=dn_sf, max_m=max_m):
        return False
    return int(x.shape[1]) <= 8192
