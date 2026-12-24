"""High-level Small-M (1 <= M <= 64) Swap-AB + Split-K W4A16_NVFP4 operators."""

from __future__ import annotations

import os
from typing import Dict, Optional

import torch

from ..workspace import get_t4c_partials

T4C_MAX_M = 64

_EXTENDED_PARTIALS_FLOATS = 4 * 1024 * 1024  # 16 MB: covers M <= 64, N <= 16384, SK <= 7
_EXTENDED_PARTIALS_BY_DEVICE: Dict[int, torch.Tensor] = {}
_NORM_BUF_BY_DEVICE: Dict[int, torch.Tensor] = {}


def _default_max_m() -> int:
    return min(
        T4C_MAX_M,
        int(
            os.environ.get(
                "BLACKWELL_NVFP4_W4A16_MAX_M",
                os.environ.get("MUSE_TURBO_T4C_MAX_M", "64"),
            )
        ),
    )


def _dev_index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.cuda.current_device()


def _get_w4a16_partials(device: torch.device, m: int, n: int) -> torch.Tensor:
    base = get_t4c_partials(device)
    needed = 7 * m * n
    if base.numel() >= needed:
        return base
    idx = _dev_index(device)
    buf = _EXTENDED_PARTIALS_BY_DEVICE.get(idx)
    if buf is not None and buf.numel() >= needed:
        return buf
    if torch.cuda.is_current_stream_capturing():
        return base
    alloc = max(_EXTENDED_PARTIALS_FLOATS, needed)
    buf = torch.empty((alloc,), dtype=torch.float32, device=device)
    _EXTENDED_PARTIALS_BY_DEVICE[idx] = buf
    return buf


def _get_w4a16_norm_buf(device: torch.device, m: int, k: int) -> torch.Tensor:
    needed = m * k
    idx = _dev_index(device)
    buf = _NORM_BUF_BY_DEVICE.get(idx)
    if buf is not None and buf.numel() >= needed:
        return buf[:needed].view(m, k)
    if torch.cuda.is_current_stream_capturing():
        return torch.empty((m, k), dtype=torch.bfloat16, device=device)
    buf = torch.empty((max(T4C_MAX_M * 8192, needed),), dtype=torch.bfloat16, device=device)
    _NORM_BUF_BY_DEVICE[idx] = buf
    return buf[:needed].view(m, k)


# Register FakeTensor/Meta impls for the new raw C++ ops (without modifying _meta.py).
def _register_v3_raw_fakes() -> None:
    ns = getattr(torch.ops, "blackwell_nvfp4", None)
    if ns is None:
        return
    if hasattr(ns, "w4a16_rmsnorm_gemm"):

        @torch.library.register_fake("blackwell_nvfp4::w4a16_rmsnorm_gemm")
        def _fake_w4a16_rmsnorm_gemm(
            x: torch.Tensor,
            norm_w: torch.Tensor,
            eps: float,
            norm_buf: torch.Tensor,
            w_fp4: torch.Tensor,
            w_sf: torch.Tensor,
            w_global_scale: torch.Tensor,
            partials: torch.Tensor,
            out: torch.Tensor,
        ) -> None:
            return None

    if hasattr(ns, "w4a16_gemm_rmsnorm"):

        @torch.library.register_fake("blackwell_nvfp4::w4a16_gemm_rmsnorm")
        def _fake_w4a16_gemm_rmsnorm(
            x: torch.Tensor,
            w_fp4: torch.Tensor,
            w_sf: torch.Tensor,
            w_global_scale: torch.Tensor,
            norm_w: torch.Tensor,
            eps: float,
            partials: torch.Tensor,
            out: torch.Tensor,
        ) -> None:
            return None

    if hasattr(ns, "w4a16_gate_up_swiglu"):

        @torch.library.register_fake("blackwell_nvfp4::w4a16_gate_up_swiglu")
        def _fake_w4a16_gate_up_swiglu(
            x: torch.Tensor,
            w_fp4: torch.Tensor,
            w_sf: torch.Tensor,
            w_global_scale: torch.Tensor,
            out: torch.Tensor,
        ) -> None:
            return None

    if hasattr(ns, "w4a16_gemm_postnorm_res_rmsnorm_fp4_quant"):

        @torch.library.register_fake("blackwell_nvfp4::w4a16_gemm_postnorm_res_rmsnorm_fp4_quant")
        def _fake_w4a16_gemm_postnorm_res_rmsnorm_fp4_quant(
            x: torch.Tensor,
            w_fp4: torch.Tensor,
            w_sf: torch.Tensor,
            w_global_scale: torch.Tensor,
            post_attn_norm_w: torch.Tensor,
            residual: torch.Tensor,
            post_attn_eps: float,
            ffn_pre_norm_w: torch.Tensor,
            ffn_pre_eps: float,
            ffn_scale_inv: torch.Tensor,
            partials: torch.Tensor,
            residual_out: torch.Tensor,
            out_fp4: torch.Tensor,
            out_sf: torch.Tensor,
        ) -> None:
            return None


_register_v3_raw_fakes()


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
    partials = _get_w4a16_partials(x_c.device, m, n)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x_c.device)
    torch.ops.blackwell_nvfp4.w4a16_gemm(x_c, w_fp4, w_sf, w_global_scale, partials, out)
    return out


@torch.library.custom_op("blackwell_nvfp4::w4a16_rmsnorm_linear", mutates_args=())
def _w4a16_rmsnorm_linear_op(
    x: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
    w_fp4: torch.Tensor,
    w_sf: torch.Tensor,
    w_global_scale: torch.Tensor,
) -> torch.Tensor:
    m, k = int(x.shape[0]), int(x.shape[1])
    n = int(w_fp4.shape[0])
    x_c = x if x.is_contiguous() else x.contiguous()
    norm_buf = _get_w4a16_norm_buf(x_c.device, m, k)
    partials = _get_w4a16_partials(x_c.device, m, n)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x_c.device)
    torch.ops.blackwell_nvfp4.w4a16_rmsnorm_gemm(
        x_c, norm_w, float(eps), norm_buf, w_fp4, w_sf, w_global_scale, partials, out
    )
    return out


@_w4a16_rmsnorm_linear_op.register_fake
def _fake_w4a16_rmsnorm_linear(
    x: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
    w_fp4: torch.Tensor,
    w_sf: torch.Tensor,
    w_global_scale: torch.Tensor,
) -> torch.Tensor:
    return x.new_empty((x.shape[0], w_fp4.shape[0]), dtype=torch.bfloat16)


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
    m = int(x.shape[0])
    n = int(w_fp4.shape[0])
    x_c = x if x.is_contiguous() else x.contiguous()
    res_c = residual if residual.is_contiguous() else residual.contiguous()
    partials = _get_w4a16_partials(x_c.device, m, n)
    out = torch.empty_like(res_c)
    torch.ops.blackwell_nvfp4.w4a16_gemm_postnorm_res(
        x_c, w_fp4, w_sf, w_global_scale, norm_w, res_c, float(eps), partials, out
    )
    return out


@torch.library.custom_op("blackwell_nvfp4::w4a16_linear_rmsnorm", mutates_args=())
def _w4a16_linear_rmsnorm_op(
    x: torch.Tensor,
    w_fp4: torch.Tensor,
    w_sf: torch.Tensor,
    w_global_scale: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    m = int(x.shape[0])
    n = int(w_fp4.shape[0])
    x_c = x if x.is_contiguous() else x.contiguous()
    partials = _get_w4a16_partials(x_c.device, m, n)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x_c.device)
    torch.ops.blackwell_nvfp4.w4a16_gemm_rmsnorm(
        x_c, w_fp4, w_sf, w_global_scale, norm_w, float(eps), partials, out
    )
    return out


@_w4a16_linear_rmsnorm_op.register_fake
def _fake_w4a16_linear_rmsnorm(
    x: torch.Tensor,
    w_fp4: torch.Tensor,
    w_sf: torch.Tensor,
    w_global_scale: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    return x.new_empty((x.shape[0], w_fp4.shape[0]), dtype=torch.bfloat16)


@torch.library.custom_op("blackwell_nvfp4::w4a16_gate_up_swiglu_linear", mutates_args=())
def _w4a16_gate_up_swiglu_linear_op(
    x: torch.Tensor,
    w_fp4: torch.Tensor,
    w_sf: torch.Tensor,
    w_global_scale: torch.Tensor,
) -> torch.Tensor:
    m = int(x.shape[0])
    n_out = int(w_fp4.shape[0]) // 2
    x_c = x if x.is_contiguous() else x.contiguous()
    out = torch.empty((m, n_out), dtype=torch.bfloat16, device=x_c.device)
    torch.ops.blackwell_nvfp4.w4a16_gate_up_swiglu(x_c, w_fp4, w_sf, w_global_scale, out)
    return out


@_w4a16_gate_up_swiglu_linear_op.register_fake
def _fake_w4a16_gate_up_swiglu_linear(
    x: torch.Tensor,
    w_fp4: torch.Tensor,
    w_sf: torch.Tensor,
    w_global_scale: torch.Tensor,
) -> torch.Tensor:
    return x.new_empty((x.shape[0], w_fp4.shape[0] // 2), dtype=torch.bfloat16)


def w4a16_linear(
    x: torch.Tensor,
    w_fp4: torch.Tensor,
    w_sf: torch.Tensor,
    w_global_scale: torch.Tensor,
) -> torch.Tensor:
    """Run SM120a Small-M (1 <= M <= 64) Swap-AB + Split-K W4A16_NVFP4 linear projection."""
    return torch.ops.blackwell_nvfp4.w4a16_linear(x, w_fp4, w_sf, w_global_scale)


def w4a16_rmsnorm_linear(
    x: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
    w_fp4: torch.Tensor,
    w_sf: torch.Tensor,
    w_global_scale: torch.Tensor,
) -> torch.Tensor:
    """Run Early-PDL fused Pre-RMSNorm + SM120a W4A16_NVFP4 linear projection."""
    return torch.ops.blackwell_nvfp4.w4a16_rmsnorm_linear(
        x, norm_w, float(eps), w_fp4, w_sf, w_global_scale
    )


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


def w4a16_linear_rmsnorm(
    x: torch.Tensor,
    w_fp4: torch.Tensor,
    w_sf: torch.Tensor,
    w_global_scale: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Run fused SM120a W4A16 GEMM + Split-K Reduce + RMSNorm (no residual)."""
    return torch.ops.blackwell_nvfp4.w4a16_linear_rmsnorm(
        x, w_fp4, w_sf, w_global_scale, norm_w, float(eps)
    )


def w4a16_gate_up_swiglu(
    x: torch.Tensor,
    w_fp4: torch.Tensor,
    w_sf: torch.Tensor,
    w_global_scale: torch.Tensor,
) -> torch.Tensor:
    """Run fused SM120a W4A16 Gate+Up Projection + SwiGLU."""
    return torch.ops.blackwell_nvfp4.w4a16_gate_up_swiglu_linear(
        x, w_fp4, w_sf, w_global_scale
    )


def can_run_w4a16_linear(
    x: torch.Tensor,
    w_fp4: torch.Tensor,
    w_sf: torch.Tensor,
    *,
    max_m: Optional[int] = None,
) -> bool:
    """Validate eligibility for SM120a W4A16 Swap-AB GEMM (1 <= M <= 64)."""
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


def can_run_w4a16_rmsnorm_linear(
    x: torch.Tensor,
    norm_w: torch.Tensor,
    w_fp4: torch.Tensor,
    w_sf: torch.Tensor,
    *,
    max_m: Optional[int] = None,
) -> bool:
    """Validate eligibility for Early-PDL fused Pre-RMSNorm + W4A16 linear."""
    if not can_run_w4a16_linear(x, w_fp4, w_sf, max_m=max_m):
        return False
    k = int(x.shape[1])
    if k > 8192:
        return False
    return (
        isinstance(norm_w, torch.Tensor)
        and norm_w.is_cuda
        and norm_w.dtype == torch.bfloat16
        and norm_w.shape == (k,)
    )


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


def can_run_w4a16_linear_rmsnorm(
    x: torch.Tensor,
    w_fp4: torch.Tensor,
    w_sf: torch.Tensor,
    norm_w: torch.Tensor,
    *,
    max_m: Optional[int] = None,
) -> bool:
    """Validate eligibility for fused W4A16 GEMM + RMSNorm."""
    if not can_run_w4a16_linear(x, w_fp4, w_sf, max_m=max_m):
        return False
    n = int(w_fp4.shape[0])
    if n > 8192:
        return False
    return (
        isinstance(norm_w, torch.Tensor)
        and norm_w.is_cuda
        and norm_w.dtype == torch.bfloat16
        and norm_w.shape == (n,)
    )


def can_run_w4a16_gate_up_swiglu(
    x: torch.Tensor,
    w_fp4: torch.Tensor,
    w_sf: torch.Tensor,
    *,
    max_m: Optional[int] = None,
) -> bool:
    """Validate eligibility for fused W4A16 Gate+Up + SwiGLU."""
    if not can_run_w4a16_linear(x, w_fp4, w_sf, max_m=max_m):
        return False
    k = int(x.shape[1])
    n = int(w_fp4.shape[0])
    return (k % 256) == 0 and (n % 128) == 0


@torch.library.custom_op(
    "blackwell_nvfp4::w4a16_linear_postnorm_res_rmsnorm_fp4_quant",
    mutates_args=(),
)
def _w4a16_linear_postnorm_res_rmsnorm_fp4_quant_op(
    x: torch.Tensor,
    w_fp4: torch.Tensor,
    w_sf: torch.Tensor,
    w_global_scale: torch.Tensor,
    post_attn_norm_w: torch.Tensor,
    residual: torch.Tensor,
    post_attn_eps: float,
    ffn_pre_norm_w: torch.Tensor,
    ffn_pre_eps: float,
    ffn_scale_inv: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m = int(x.shape[0])
    n = int(w_fp4.shape[0])
    x_c = x if x.is_contiguous() else x.contiguous()
    res_c = residual if residual.is_contiguous() else residual.contiguous()
    partials = _get_w4a16_partials(x_c.device, m, n)
    residual_out = torch.empty_like(res_c)
    out_fp4 = torch.empty((m, n // 2), dtype=torch.uint8, device=x_c.device)
    out_sf = torch.zeros((128, n // 16), dtype=torch.uint8, device=x_c.device)
    torch.ops.blackwell_nvfp4.w4a16_gemm_postnorm_res_rmsnorm_fp4_quant(
        x_c,
        w_fp4,
        w_sf,
        w_global_scale,
        post_attn_norm_w,
        res_c,
        float(post_attn_eps),
        ffn_pre_norm_w,
        float(ffn_pre_eps),
        ffn_scale_inv,
        partials,
        residual_out,
        out_fp4,
        out_sf,
    )
    return residual_out, out_fp4, out_sf


@_w4a16_linear_postnorm_res_rmsnorm_fp4_quant_op.register_fake
def _fake_w4a16_linear_postnorm_res_rmsnorm_fp4_quant(
    x: torch.Tensor,
    w_fp4: torch.Tensor,
    w_sf: torch.Tensor,
    w_global_scale: torch.Tensor,
    post_attn_norm_w: torch.Tensor,
    residual: torch.Tensor,
    post_attn_eps: float,
    ffn_pre_norm_w: torch.Tensor,
    ffn_pre_eps: float,
    ffn_scale_inv: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m = x.shape[0]
    n = w_fp4.shape[0]
    return (
        residual.new_empty((m, n), dtype=torch.bfloat16),
        x.new_empty((m, n // 2), dtype=torch.uint8),
        x.new_empty((128, n // 16), dtype=torch.uint8),
    )


def w4a16_linear_postnorm_res_rmsnorm_fp4_quant(
    x: torch.Tensor,
    w_fp4: torch.Tensor,
    w_sf: torch.Tensor,
    w_global_scale: torch.Tensor,
    post_attn_norm_w: torch.Tensor,
    residual: torch.Tensor,
    post_attn_eps: float,
    ffn_pre_norm_w: torch.Tensor,
    ffn_pre_eps: float,
    ffn_scale_inv: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run Attention-Bridge fused W4A16 GEMM + Post-Attn RMSNorm + Residual + FFN Pre-RMSNorm + NVFP4 Quant.

    Returns `(residual_out, out_fp4, out_sf)` where `(out_fp4, out_sf)` is
    128x4 swizzled NVFP4 ready for `fused_gate_up_swiglu_fp4` / `w4a4_mlp_postnorm_from_fp4_fused_c`.
    """
    return torch.ops.blackwell_nvfp4.w4a16_linear_postnorm_res_rmsnorm_fp4_quant(
        x,
        w_fp4,
        w_sf,
        w_global_scale,
        post_attn_norm_w,
        residual,
        float(post_attn_eps),
        ffn_pre_norm_w,
        float(ffn_pre_eps),
        ffn_scale_inv,
    )


def can_run_w4a16_postnorm_res_rmsnorm_fp4_quant(
    x: torch.Tensor,
    w_fp4: torch.Tensor,
    w_sf: torch.Tensor,
    residual: torch.Tensor,
    ffn_pre_norm_w: torch.Tensor,
    *,
    max_m: Optional[int] = None,
) -> bool:
    """Validate eligibility for Attention-Bridge fused o_proj + Post-Attn Norm + Res + FFN Pre-Norm + FP4 Quant."""
    if not can_run_w4a16_postnorm_res(x, w_fp4, w_sf, residual, max_m=max_m):
        return False
    n = int(w_fp4.shape[0])
    return (
        isinstance(ffn_pre_norm_w, torch.Tensor)
        and ffn_pre_norm_w.is_cuda
        and ffn_pre_norm_w.dtype == torch.bfloat16
        and ffn_pre_norm_w.shape == (n,)
    )
