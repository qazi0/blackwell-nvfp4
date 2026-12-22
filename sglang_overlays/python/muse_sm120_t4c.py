"""Tier 4C v3 SM120a custom PTX Small-M (1 <= M <= 64) Swap-AB + Split-K W4A16_NVFP4 runner.

Uses CUDA 13.4 native cvt.rn.bf16x2.e2m1x2 + permutation-matched m16n8k16.bf16
(100% mathematically exact W4A16, zero extra VRAM) for:
  - Target Early-PDL fused input_layernorm + qkv_gate_proj (M = 1..64)
  - Target fused o_proj + post_attn_norm + residual add (M = 1..64)
  - DFlash-2 draft qkv_proj, o_proj, down_proj (M = 1..64)
  - DFlash-2 fused gate_up_proj + SwiGLU (M = 1..16)
  - DFlash-2 fused fc + hidden_norm (M = 17..32)
"""

from __future__ import annotations

import os
from typing import Dict

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

_PARTIALS_BY_DEVICE: Dict[int, torch.Tensor] = {}
_NORM_BUF_BY_DEVICE: Dict[int, torch.Tensor] = {}

# Max Split-K partial size for M <= 64:
#   SK=5 * 64 * 8704 = 2,785,280 floats (~11.1 MB)
#   SK=7 * 64 * 6656 = 2,981,888 floats (~11.9 MB)
# Allocate 4M floats (16 MB) to cover any N <= 16384 with SK <= 7 at M <= 64.
_STATIC_PARTIALS_FLOATS = 4 * 1024 * 1024
_T4C_MAX_M = min(64, int(os.environ.get("MUSE_TURBO_T4C_MAX_M", "64")))


@cache_once
def get_t4c_module():
    return load_jit(
        "muse_sm120_w4a16_swapab_v3",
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
                "rmsnorm_w4a16_gemm",
                "muse_sm120_w4a16::MuseSm120W4A16Ops::rmsnorm_w4a16_gemm",
            ),
            (
                "o_proj_postnorm_res",
                "muse_sm120_w4a16::MuseSm120W4A16Ops::o_proj_postnorm_res",
            ),
            (
                "w4a16_gemm_rmsnorm",
                "muse_sm120_w4a16::MuseSm120W4A16Ops::w4a16_gemm_rmsnorm",
            ),
            (
                "w4a16_gate_up_swiglu",
                "muse_sm120_w4a16::MuseSm120W4A16Ops::w4a16_gate_up_swiglu",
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


def _get_norm_buf(device: torch.device, m: int, k: int) -> torch.Tensor:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    buf = _NORM_BUF_BY_DEVICE.get(idx)
    if buf is None:
        buf = torch.empty((64, 6656), dtype=torch.bfloat16, device=device)
        _NORM_BUF_BY_DEVICE[idx] = buf
    if k == buf.shape[1] and m <= buf.shape[0]:
        return buf[:m]
    return torch.empty((m, k), dtype=torch.bfloat16, device=device)


def warmup_t4c(device: torch.device) -> None:
    """Compile JIT module, set SMEM carveouts, and allocate scratch outside CUDA graph capture."""
    mod = get_t4c_module()
    mod.init_carveouts()
    _get_partials(device)
    _get_norm_buf(device, 64, 6656)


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


def can_run_t4c_qkv_gate_fused(layer, hidden_states: torch.Tensor) -> bool:
    if (
        hidden_states.ndim != 2
        or hidden_states.dtype != torch.bfloat16
        or not hidden_states.is_cuda
    ):
        return False
    m, k = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    if m < 1 or m > _T4C_MAX_M or k != 6656:
        return False
    attn = layer.self_attn
    if not getattr(attn, "fuse_qkv_gate", False):
        return False
    qkvg = getattr(attn, "qkv_gate_proj", None)
    if qkvg is None or getattr(qkvg, "tp_size", 1) != 1 or getattr(qkvg, "bias", None) is not None:
        return False
    if not (
        hasattr(qkvg, "_t4b_w")
        and qkvg._t4b_w.shape == (8704, 3328)
        and qkvg._t4b_ws.shape == (8704, 416)
    ):
        return False
    in_norm = layer.input_layernorm
    if getattr(in_norm, "weight", None) is None or in_norm.weight.dtype != torch.bfloat16:
        return False
    return True


def run_t4c_rmsnorm_qkv_gate(layer, hidden_states: torch.Tensor) -> torch.Tensor:
    x_c = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
    m, k = int(x_c.shape[0]), int(x_c.shape[1])
    qkvg = layer.self_attn.qkv_gate_proj
    in_norm = layer.input_layernorm
    eps = float(getattr(in_norm, "variance_epsilon", getattr(in_norm, "eps", 1e-5)))
    mod = get_t4c_module()
    norm_buf = _get_norm_buf(x_c.device, m, k)
    partials = _get_partials(x_c.device)
    out = torch.empty((m, 8704), dtype=torch.bfloat16, device=x_c.device)
    mod.rmsnorm_w4a16_gemm(
        x_c,
        in_norm.weight.data,
        eps,
        norm_buf,
        qkvg._t4b_w,
        qkvg._t4b_ws,
        qkvg._t4b_wgs,
        partials,
        out,
    )
    return out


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


def can_run_t4c_gate_up_swiglu(gate_up_proj, x: torch.Tensor) -> bool:
    if x.ndim != 2 or x.dtype != torch.bfloat16 or not x.is_cuda:
        return False
    m, k = int(x.shape[0]), int(x.shape[1])
    # Clean-RO 256 MiB L2 proved fused GateUp+SwiGLU beats Marlin+SiluAndMul at M <= 16.
    if m < 1 or m > min(16, _T4C_MAX_M) or (k % 256) != 0:
        return False
    if getattr(gate_up_proj, "tp_size", 1) != 1 or getattr(gate_up_proj, "bias", None) is not None:
        return False
    if not hasattr(gate_up_proj, "_t4b_w"):
        return False
    n2 = int(gate_up_proj._t4b_w.shape[0])
    return (n2 % 128) == 0 and int(gate_up_proj._t4b_w.shape[1]) == k // 2


def run_t4c_gate_up_swiglu(gate_up_proj, x: torch.Tensor) -> torch.Tensor:
    x_c = x if x.is_contiguous() else x.contiguous()
    m = int(x_c.shape[0])
    n_out = int(gate_up_proj._t4b_w.shape[0]) // 2
    mod = get_t4c_module()
    out = torch.empty((m, n_out), dtype=torch.bfloat16, device=x_c.device)
    mod.w4a16_gate_up_swiglu(
        x_c,
        gate_up_proj._t4b_w,
        gate_up_proj._t4b_ws,
        gate_up_proj._t4b_wgs,
        out,
    )
    return out


def can_run_t4c_fc_norm(fc_layer, norm_layer, x: torch.Tensor) -> bool:
    if x.ndim != 2 or x.dtype != torch.bfloat16 or not x.is_cuda:
        return False
    m, k = int(x.shape[0]), int(x.shape[1])
    # Clean-RO 256 MiB L2 proved fused draft_fc + hidden_norm beats Marlin+RMSNorm at M in [17, 32].
    if m < 17 or m > min(32, _T4C_MAX_M) or (k % 256) != 0:
        return False
    if getattr(fc_layer, "tp_size", 1) != 1 or getattr(fc_layer, "bias", None) is not None:
        return False
    if not hasattr(fc_layer, "_t4b_w"):
        return False
    n = int(fc_layer._t4b_w.shape[0])
    if n > 8192 or (n % 64) != 0 or int(fc_layer._t4b_w.shape[1]) != k // 2:
        return False
    w = getattr(norm_layer, "weight", None)
    return w is not None and w.dtype == torch.bfloat16 and int(w.shape[0]) == n


def run_t4c_gemm_rmsnorm(fc_layer, norm_layer, x: torch.Tensor) -> torch.Tensor:
    x_c = x if x.is_contiguous() else x.contiguous()
    m = int(x_c.shape[0])
    n = int(fc_layer._t4b_w.shape[0])
    eps = float(getattr(norm_layer, "variance_epsilon", getattr(norm_layer, "eps", 1e-6)))
    mod = get_t4c_module()
    partials = _get_partials(x_c.device)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x_c.device)
    mod.w4a16_gemm_rmsnorm(
        x_c,
        fc_layer._t4b_w,
        fc_layer._t4b_ws,
        fc_layer._t4b_wgs,
        norm_layer.weight.data,
        eps,
        partials,
        out,
    )
    return out
