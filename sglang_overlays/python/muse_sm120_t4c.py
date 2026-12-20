"""Tier 4C SM120a custom PTX Small-M (1 <= M <= 32) Swap-AB + Split-K W4A16_NVFP4 runner.

Uses CUDA 13.4 native cvt.rn.bf16x2.e2m1x2 + permutation-matched m16n8k16.bf16
(100% mathematically exact W4A16, zero extra VRAM) for target qkv_gate, fused
o_proj + post_attn_norm + residual, and DFlash-2 draft W4A16_NVFP4 linears.
"""

from __future__ import annotations

import os
from typing import Dict

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

_PARTIALS_BY_DEVICE: Dict[int, torch.Tensor] = {}
# Max Split-K partial size for M <= 32: SK=4 * 32 * 8704 = 1,114,112 floats (~4.5 MB).
# Allocate 2M floats (8 MB) to cover any N <= 16384 with SK <= 4.
_STATIC_PARTIALS_FLOATS = 2 * 1024 * 1024


@cache_once
def get_t4c_module():
    return load_jit(
        "muse_sm120_w4a16_swapab",
        cuda_files=["gemm/sm120_w4a16_swapab.cuh"],
        cuda_wrappers=[
            (
                "init_carveouts",
                "muse_sm120_w4a16::MuseSm120W4A16Ops::init_carveouts",
            ),
            (
                "w4a16_gemm",
                "muse_sm120_w4a16::MuseSm120W4A16Ops::w4a16_gemm",
            ),
            (
                "o_proj_postnorm_res",
                "muse_sm120_w4a16::MuseSm120W4A16Ops::o_proj_postnorm_res",
            ),
        ],
        extra_cuda_cflags=["-O3"],
    )


def _get_partials(device: torch.device) -> torch.Tensor:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    buf = _PARTIALS_BY_DEVICE.get(idx)
    if buf is None:
        buf = torch.empty((_STATIC_PARTIALS_FLOATS,), dtype=torch.float32, device=device)
        _PARTIALS_BY_DEVICE[idx] = buf
    return buf


def warmup_t4c(device: torch.device) -> None:
    """Compile JIT module, set SMEM carveouts, and allocate partials outside CUDA graph capture."""
    mod = get_t4c_module()
    mod.init_carveouts()
    _get_partials(device)


def run_t4c_w4a16(
    x_2d: torch.Tensor,
    w_fp4: torch.Tensor,
    w_sf: torch.Tensor,
    w_global_scale: torch.Tensor,
) -> torch.Tensor:
    m = int(x_2d.shape[0])
    n = int(w_fp4.shape[0])
    x_c = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
    mod = get_t4c_module()
    partials = _get_partials(x_c.device)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x_c.device)
    mod.w4a16_gemm(x_c, w_fp4, w_sf, w_global_scale, partials, out)
    return out


_T4C_MAX_M = int(os.environ.get("MUSE_TURBO_T4C_MAX_M", "32"))


def can_run_t4c_o_proj_fused(layer, hidden_states: torch.Tensor) -> bool:
    if hidden_states.ndim != 2 or hidden_states.dtype != torch.bfloat16 or not hidden_states.is_cuda:
        return False
    m = int(hidden_states.shape[0])
    if m < 1 or m > _T4C_MAX_M:
        return False
    o_proj = layer.self_attn.o_proj
    if getattr(o_proj, "tp_size", 1) != 1 or getattr(o_proj, "bias", None) is not None:
        return False
    if not (
        hasattr(o_proj, "_t4b_w")
        and o_proj._t4b_w.shape == (6656, 2048)
        and o_proj._t4b_ws.shape == (6656, 256)
    ):
        return False
    return True


def run_t4c_o_proj_postnorm_res(
    layer, attn_out: torch.Tensor, residual: torch.Tensor
) -> torch.Tensor:
    x_c = attn_out if attn_out.is_contiguous() else attn_out.contiguous()
    res_c = residual if residual.is_contiguous() else residual.contiguous()
    o_proj = layer.self_attn.o_proj
    post_norm = layer.post_attn_norm
    eps = float(getattr(post_norm, "variance_epsilon", getattr(post_norm, "eps", 1e-5)))
    mod = get_t4c_module()
    partials = _get_partials(x_c.device)
    out = torch.empty_like(res_c)
    mod.o_proj_postnorm_res(
        x_c,
        o_proj._t4b_w,
        o_proj._t4b_ws,
        o_proj._t4b_wgs,
        post_norm.weight.data,
        res_c,
        eps,
        partials,
        out,
    )
    return out
