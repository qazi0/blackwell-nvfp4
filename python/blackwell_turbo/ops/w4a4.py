"""High-level W4A4 NVFP4 Swap-AB + Split-K operators over `torch.ops.blackwell_turbo`."""

from __future__ import annotations

import os
from typing import Optional, Tuple

import torch

from ..workspace import T4A_MAX_K, T4A_MAX_M, get_t4a_scratch


def _register_v03_w4a4_fakes() -> None:
    ns = getattr(torch.ops, "blackwell_turbo", None)
    if ns is None:
        return
    if hasattr(ns, "bf16_to_fp4_dynamic_quant"):

        @torch.library.register_fake("blackwell_turbo::bf16_to_fp4_dynamic_quant")
        def _fake_bf16_to_fp4_dynamic_quant(
            x: torch.Tensor,
            w_global_scale: torch.Tensor,
            out_fp4: torch.Tensor,
            out_sf: torch.Tensor,
            out_alpha: torch.Tensor,
        ) -> None:
            return None

    if hasattr(ns, "fused_add_rmsnorm_fp4_quant"):

        @torch.library.register_fake("blackwell_turbo::fused_add_rmsnorm_fp4_quant")
        def _fake_fused_add_rmsnorm_fp4_quant(
            x: torch.Tensor,
            residual: torch.Tensor,
            norm_w: torch.Tensor,
            scale_inv: torch.Tensor,
            eps: float,
            residual_out: torch.Tensor,
            out_fp4: torch.Tensor,
            out_sf: torch.Tensor,
        ) -> None:
            return None

    if hasattr(ns, "w4a4_gemm_postnorm_res_next_prenorm"):

        @torch.library.register_fake("blackwell_turbo::w4a4_gemm_postnorm_res_next_prenorm")
        def _fake_w4a4_gemm_postnorm_res_next_prenorm(
            act_fp4: torch.Tensor,
            act_sf: torch.Tensor,
            w_fp4: torch.Tensor,
            w_sf: torch.Tensor,
            alpha: torch.Tensor,
            post_norm_w: torch.Tensor,
            residual: torch.Tensor,
            post_eps: float,
            next_norm_w: torch.Tensor,
            next_eps: float,
            partials: torch.Tensor,
            residual_out: torch.Tensor,
            next_norm_out: torch.Tensor,
        ) -> None:
            return None

    if hasattr(ns, "w4a4_gemm_postnorm_res_next_prenorm_fp4"):

        @torch.library.register_fake("blackwell_turbo::w4a4_gemm_postnorm_res_next_prenorm_fp4")
        def _fake_w4a4_gemm_postnorm_res_next_prenorm_fp4(
            act_fp4: torch.Tensor,
            act_sf: torch.Tensor,
            w_fp4: torch.Tensor,
            w_sf: torch.Tensor,
            alpha: torch.Tensor,
            post_norm_w: torch.Tensor,
            residual: torch.Tensor,
            post_eps: float,
            next_norm_w: torch.Tensor,
            next_eps: float,
            next_scale_inv: torch.Tensor,
            partials: torch.Tensor,
            residual_out: torch.Tensor,
            next_fp4: torch.Tensor,
            next_sf: torch.Tensor,
        ) -> None:
            return None

    if hasattr(ns, "w4a4_mlp_postnorm_fused_c"):

        @torch.library.register_fake("blackwell_turbo::w4a4_mlp_postnorm_fused_c")
        def _fake_w4a4_mlp_postnorm_fused_c(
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
            next_norm_w: Optional[torch.Tensor] = None,
            next_eps: float = 0.0,
            next_norm_out: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            return torch.empty_like(x)

    if hasattr(ns, "w4a4_mlp_postnorm_from_fp4_fused_c"):

        @torch.library.register_fake("blackwell_turbo::w4a4_mlp_postnorm_from_fp4_fused_c")
        def _fake_w4a4_mlp_postnorm_from_fp4_fused_c(
            act_fp4: torch.Tensor,
            act_sf: torch.Tensor,
            residual: torch.Tensor,
            gu_w: torch.Tensor,
            gu_sf: torch.Tensor,
            gu_alpha: torch.Tensor,
            dn_w: torch.Tensor,
            dn_sf: torch.Tensor,
            dn_alpha: torch.Tensor,
            dn_in_scale_inv: torch.Tensor,
            post_norm_w: torch.Tensor,
            post_eps: float,
            next_norm_w: Optional[torch.Tensor] = None,
            next_eps: float = 0.0,
            next_norm_out: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            return torch.empty_like(residual)

    if hasattr(ns, "w4a4_mlp_prenorm_fused_c"):

        @torch.library.register_fake("blackwell_turbo::w4a4_mlp_prenorm_fused_c")
        def _fake_w4a4_mlp_prenorm_fused_c(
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
            return torch.empty_like(x)


_register_v03_w4a4_fakes()


def _explicit_max_m() -> Optional[int]:
    val = os.environ.get(
        "BLACKWELL_TURBO_MAX_M",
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


@torch.library.custom_op("blackwell_turbo::w4a4_linear", mutates_args=())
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
    torch.ops.blackwell_turbo.bf16_to_fp4_quant(x_c, input_scale_inv, act_fp4, act_sf)
    torch.ops.blackwell_turbo.w4a4_gemm(act_fp4, act_sf, w_fp4, w_sf, alpha, partials, out)
    return out


@torch.library.custom_op("blackwell_turbo::w4a4_mlp_prenorm", mutates_args=())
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
    torch.ops.blackwell_turbo.bf16_to_fp4_quant(x_c, gu_in_scale_inv, act_fp4, act_sf)
    torch.ops.blackwell_turbo.fused_gate_up_swiglu_fp4(
        act_fp4, act_sf, gu_w, gu_sf, gu_alpha, dn_in_scale_inv, mid_fp4, mid_sf
    )
    if residual is None:
        torch.ops.blackwell_turbo.w4a4_gemm(
            mid_fp4, mid_sf, dn_w, dn_sf, dn_alpha, partials, out
        )
    else:
        res_c = residual if residual.is_contiguous() else residual.contiguous()
        torch.ops.blackwell_turbo.w4a4_gemm_res(
            mid_fp4, mid_sf, dn_w, dn_sf, dn_alpha, res_c, partials, out
        )
    return out


@torch.library.custom_op("blackwell_turbo::w4a4_mlp_postnorm", mutates_args=())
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
    torch.ops.blackwell_turbo.fused_rmsnorm_fp4_quant(
        x_c, pre_norm_w, gu_in_scale_inv, float(pre_eps), act_fp4, act_sf
    )
    torch.ops.blackwell_turbo.fused_gate_up_swiglu_fp4(
        act_fp4, act_sf, gu_w, gu_sf, gu_alpha, dn_in_scale_inv, mid_fp4, mid_sf
    )
    torch.ops.blackwell_turbo.w4a4_gemm_postnorm_res(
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
    return torch.ops.blackwell_turbo.w4a4_linear(x, w_fp4, w_sf, alpha, input_scale_inv)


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
    return torch.ops.blackwell_turbo.w4a4_mlp_prenorm(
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
    return torch.ops.blackwell_turbo.w4a4_mlp_postnorm(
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


def w4a4_warmup_cpp_scratch(device: Optional[object] = None) -> None:
    """Pre-allocate per-(device, stream) C++ composite W4A4 scratch outside CUDA graph capture."""
    if not torch.cuda.is_available():
        return
    op_ns = getattr(torch.ops, "blackwell_turbo", None)
    fn = getattr(op_ns, "w4a4_warmup_cpp_scratch", None)
    if fn is None:
        return
    if device is None:
        idx = int(torch.cuda.current_device())
    elif isinstance(device, int):
        idx = device
    else:
        dev = torch.device(device)
        idx = int(dev.index) if dev.index is not None else int(torch.cuda.current_device())
    fn(idx)


def w4a4_is_cpp_scratch_warmed(device: Optional[object] = None) -> bool:
    """Return True iff C++ composite W4A4 scratch is pre-allocated for the active stream (or default during capture)."""
    if not torch.cuda.is_available():
        return False
    op_ns = getattr(torch.ops, "blackwell_turbo", None)
    fn = getattr(op_ns, "w4a4_is_cpp_scratch_warmed", None)
    if fn is None:
        return False
    if device is None:
        idx = int(torch.cuda.current_device())
    elif isinstance(device, int):
        idx = device
    else:
        dev = torch.device(device)
        idx = int(dev.index) if dev.index is not None else int(torch.cuda.current_device())
    return bool(fn(idx))


def bf16_to_fp4_dynamic_quant(
    x: torch.Tensor,
    w_global_scale: torch.Tensor,
    *,
    out_fp4: Optional[torch.Tensor] = None,
    out_sf: Optional[torch.Tensor] = None,
    out_alpha: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run PDL-chained dynamic-AMAX BF16 -> 128x4 swizzled NVFP4 quantization (zero memset, zero host sync).

    Computes `amax = max(|x|)`, writes `out_alpha = (max(amax, 1e-12) / (448 * 6)) * w_global_scale`,
    and quantizes `x` into `(out_fp4, out_sf)` with in-kernel zeroing of padded scale rows
    `[M, M_pad)` whenever `M % 128 != 0`.
    """
    x_c = x if x.is_contiguous() else x.contiguous()
    w_gs = w_global_scale if w_global_scale.is_contiguous() else w_global_scale.contiguous()
    m, k = int(x_c.shape[0]), int(x_c.shape[1])
    m_pad = ((m + 127) // 128) * 128
    if out_fp4 is None:
        out_fp4 = torch.empty((m, k // 2), dtype=torch.uint8, device=x_c.device)
    if out_sf is None:
        out_sf = torch.empty((m_pad, k // 16), dtype=torch.uint8, device=x_c.device)
    if out_alpha is None:
        out_alpha = torch.empty((1,), dtype=torch.float32, device=x_c.device)
    torch.ops.blackwell_turbo.bf16_to_fp4_dynamic_quant(x_c, w_gs, out_fp4, out_sf, out_alpha)
    return out_fp4, out_sf, out_alpha


def can_run_bf16_to_fp4_dynamic_quant(
    x: torch.Tensor,
    w_global_scale: torch.Tensor,
) -> bool:
    """Validate eligibility for PDL dynamic-AMAX BF16 -> NVFP4 quantization (arbitrary M >= 1)."""
    if not (isinstance(x, torch.Tensor) and isinstance(w_global_scale, torch.Tensor)):
        return False
    if x.ndim != 2 or x.dtype != torch.bfloat16 or not x.is_cuda:
        return False
    m, k = int(x.shape[0]), int(x.shape[1])
    if m < 1 or k < 64 or (k % 64) != 0:
        return False
    if not w_global_scale.is_cuda or w_global_scale.dtype != torch.float32 or w_global_scale.numel() != 1:
        return False
    op_ns = getattr(getattr(torch, "ops", None), "blackwell_turbo", None)
    return op_ns is not None and hasattr(op_ns, "bf16_to_fp4_dynamic_quant")


def fused_rmsnorm_fp4_quant(
    x: torch.Tensor,
    norm_w: torch.Tensor,
    scale_inv: torch.Tensor,
    eps: float,
    *,
    out_fp4: Optional[torch.Tensor] = None,
    out_sf: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run fused RMSNorm + 128x4 swizzled NVFP4 Quantize for arbitrary M >= 1 (zero memset)."""
    x_c = x if x.is_contiguous() else x.contiguous()
    m, h = int(x_c.shape[0]), int(x_c.shape[1])
    m_pad = ((m + 127) // 128) * 128
    if out_fp4 is None:
        out_fp4 = torch.empty((m, h // 2), dtype=torch.uint8, device=x_c.device)
    if out_sf is None:
        out_sf = torch.empty((m_pad, h // 16), dtype=torch.uint8, device=x_c.device)
    torch.ops.blackwell_turbo.fused_rmsnorm_fp4_quant(
        x_c, norm_w, scale_inv, float(eps), out_fp4, out_sf
    )
    return out_fp4, out_sf


def can_run_fused_rmsnorm_fp4_quant(
    x: torch.Tensor,
    norm_w: torch.Tensor,
    *,
    max_m: Optional[int] = None,
) -> bool:
    """Validate eligibility for fused RMSNorm + NVFP4 Quantize (arbitrary prefill + decode M >= 1)."""
    if not (isinstance(x, torch.Tensor) and isinstance(norm_w, torch.Tensor)):
        return False
    if x.ndim != 2 or x.dtype != torch.bfloat16 or not x.is_cuda:
        return False
    m, h = int(x.shape[0]), int(x.shape[1])
    if m < 1 or (max_m is not None and m > int(max_m)) or h > 8192 or (h % 64) != 0:
        return False
    return norm_w.is_cuda and norm_w.dtype == torch.bfloat16 and norm_w.shape == (h,)


def fused_add_rmsnorm_fp4_quant(
    x: torch.Tensor,
    residual: torch.Tensor,
    norm_w: torch.Tensor,
    scale_inv: torch.Tensor,
    eps: float,
    *,
    residual_out: Optional[torch.Tensor] = None,
    out_fp4: Optional[torch.Tensor] = None,
    out_sf: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run fused Residual Add + RMSNorm + 128x4 swizzled NVFP4 Quantize in 1 pass (arbitrary M >= 1, zero memset)."""
    x_c = x if x.is_contiguous() else x.contiguous()
    res_c = residual if residual.is_contiguous() else residual.contiguous()
    m, h = int(x_c.shape[0]), int(x_c.shape[1])
    m_pad = ((m + 127) // 128) * 128
    if residual_out is None:
        residual_out = torch.empty_like(x_c)
    if out_fp4 is None:
        out_fp4 = torch.empty((m, h // 2), dtype=torch.uint8, device=x_c.device)
    if out_sf is None:
        out_sf = torch.empty((m_pad, h // 16), dtype=torch.uint8, device=x_c.device)
    torch.ops.blackwell_turbo.fused_add_rmsnorm_fp4_quant(
        x_c, res_c, norm_w, scale_inv, float(eps), residual_out, out_fp4, out_sf
    )
    return residual_out, out_fp4, out_sf


def w4a4_gemm_postnorm_res_next_prenorm(
    act_fp4: torch.Tensor,
    act_sf: torch.Tensor,
    w_fp4: torch.Tensor,
    w_sf: torch.Tensor,
    alpha: torch.Tensor,
    post_norm_w: torch.Tensor,
    residual: torch.Tensor,
    post_eps: float,
    next_norm_w: torch.Tensor,
    next_eps: float,
    *,
    residual_out: Optional[torch.Tensor] = None,
    next_norm_out: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run inter-layer fused W4A4 GEMM + Post-FFN Norm + Residual + Next Layer Input RMSNorm."""
    res_c = residual if residual.is_contiguous() else residual.contiguous()
    _, _, _, _, partials = get_t4a_scratch(res_c.device)
    if residual_out is None:
        residual_out = torch.empty_like(res_c)
    if next_norm_out is None:
        next_norm_out = torch.empty_like(res_c)
    torch.ops.blackwell_turbo.w4a4_gemm_postnorm_res_next_prenorm(
        act_fp4,
        act_sf,
        w_fp4,
        w_sf,
        alpha,
        post_norm_w,
        res_c,
        float(post_eps),
        next_norm_w,
        float(next_eps),
        partials,
        residual_out,
        next_norm_out,
    )
    return residual_out, next_norm_out


def w4a4_gemm_postnorm_res_next_prenorm_fp4(
    act_fp4: torch.Tensor,
    act_sf: torch.Tensor,
    w_fp4: torch.Tensor,
    w_sf: torch.Tensor,
    alpha: torch.Tensor,
    post_norm_w: torch.Tensor,
    residual: torch.Tensor,
    post_eps: float,
    next_norm_w: torch.Tensor,
    next_eps: float,
    next_scale_inv: torch.Tensor,
    *,
    residual_out: Optional[torch.Tensor] = None,
    next_fp4: Optional[torch.Tensor] = None,
    next_sf: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run inter-layer fused W4A4 GEMM + Post-FFN Norm + Residual + Next Layer Input RMSNorm + FP4 Quant."""
    res_c = residual if residual.is_contiguous() else residual.contiguous()
    m, h = int(res_c.shape[0]), int(res_c.shape[1])
    _, _, _, _, partials = get_t4a_scratch(res_c.device)
    if residual_out is None:
        residual_out = torch.empty_like(res_c)
    if next_fp4 is None:
        next_fp4 = torch.empty((m, h // 2), dtype=torch.uint8, device=res_c.device)
    if next_sf is None:
        next_sf = torch.empty((128, h // 16), dtype=torch.uint8, device=res_c.device)
    torch.ops.blackwell_turbo.w4a4_gemm_postnorm_res_next_prenorm_fp4(
        act_fp4,
        act_sf,
        w_fp4,
        w_sf,
        alpha,
        post_norm_w,
        res_c,
        float(post_eps),
        next_norm_w,
        float(next_eps),
        next_scale_inv,
        partials,
        residual_out,
        next_fp4,
        next_sf,
    )
    return residual_out, next_fp4, next_sf


def w4a4_mlp_postnorm_fused_c(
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
    *,
    next_norm_w: Optional[torch.Tensor] = None,
    next_eps: float = 0.0,
    next_norm_out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Single-op C++ composite post-norm W4A4 FFN bypassing Python workspace dispatch."""
    return torch.ops.blackwell_turbo.w4a4_mlp_postnorm_fused_c(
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
        next_norm_w,
        float(next_eps),
        next_norm_out,
    )


def w4a4_mlp_postnorm_from_fp4_fused_c(
    act_fp4: torch.Tensor,
    act_sf: torch.Tensor,
    residual: torch.Tensor,
    gu_w: torch.Tensor,
    gu_sf: torch.Tensor,
    gu_alpha: torch.Tensor,
    dn_w: torch.Tensor,
    dn_sf: torch.Tensor,
    dn_alpha: torch.Tensor,
    dn_in_scale_inv: torch.Tensor,
    post_norm_w: torch.Tensor,
    post_eps: float,
    *,
    next_norm_w: Optional[torch.Tensor] = None,
    next_eps: float = 0.0,
    next_norm_out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Single-op C++ composite post-norm W4A4 FFN consuming pre-quantized FP4 from Attention-Bridge."""
    return torch.ops.blackwell_turbo.w4a4_mlp_postnorm_from_fp4_fused_c(
        act_fp4,
        act_sf,
        residual,
        gu_w,
        gu_sf,
        gu_alpha,
        dn_w,
        dn_sf,
        dn_alpha,
        dn_in_scale_inv,
        post_norm_w,
        float(post_eps),
        next_norm_w,
        float(next_eps),
        next_norm_out,
    )


def w4a4_mlp_prenorm_fused_c(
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
    """Single-op C++ composite pre-norm W4A4 MLP bypassing Python workspace dispatch."""
    return torch.ops.blackwell_turbo.w4a4_mlp_prenorm_fused_c(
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


def can_run_fused_add_rmsnorm_fp4_quant(
    x: torch.Tensor,
    residual: torch.Tensor,
    norm_w: torch.Tensor,
    *,
    max_m: Optional[int] = None,
) -> bool:
    """Validate eligibility for fused Residual Add + RMSNorm + NVFP4 Quantize (arbitrary M >= 1)."""
    if not (
        isinstance(x, torch.Tensor)
        and isinstance(residual, torch.Tensor)
        and isinstance(norm_w, torch.Tensor)
    ):
        return False
    if x.ndim != 2 or x.dtype != torch.bfloat16 or not x.is_cuda:
        return False
    if residual.shape != x.shape or residual.dtype != torch.bfloat16 or not residual.is_cuda:
        return False
    m, h = int(x.shape[0]), int(x.shape[1])
    if m < 1 or (max_m is not None and m > int(max_m)) or h > 8192 or (h % 64) != 0:
        return False
    return norm_w.is_cuda and norm_w.dtype == torch.bfloat16 and norm_w.shape == (h,)
