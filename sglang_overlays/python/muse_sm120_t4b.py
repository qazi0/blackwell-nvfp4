"""Tier 4B SM120a custom PTX W4A8 (1x128) runner for Muse-Glimmer-1.5 W4A16_NVFP4 layers.

Dispatches W4A16_NVFP4 layers (qkv_gate_proj, o_proj, draft layers, optionally lm_head)
for M >= min_m (default 48) onto SM120a FP8 Tensor Cores (537.7 TFLOPS @ 300 W, 2.19x BF16 Marlin)
using prescaled in-register e2m1 * (0.125 * ue4m3) -> e4m3 expansion and 1x128 FP32 act scales.
"""

from __future__ import annotations

import os
from typing import Dict, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

_SCRATCH_BY_DEVICE: Dict[int, Tuple[torch.Tensor, ...]] = {}
_STATIC_MAX_M = 512
_STATIC_MAX_K = 33280
_STATIC_PARTIALS_FLOATS = 8 * 1024 * 1024  # 32 MB covers all Split-K regimes (max ~24 MB)


@cache_once
def get_t4b_module():
    return load_jit(
        "muse_sm120_w4a8_gemm",
        cuda_files=["gemm/sm120_w4a8_gemm.cuh"],
        cuda_wrappers=[
            (
                "init_carveouts",
                "muse_sm120_w4a8::MuseSm120W4A8Ops::init_carveouts",
            ),
            (
                "quant_bf16_to_fp8_1x128",
                "muse_sm120_w4a8::MuseSm120W4A8Ops::quant_bf16_to_fp8_1x128",
            ),
            (
                "w4a8_gemm_1x128",
                "muse_sm120_w4a8::MuseSm120W4A8Ops::w4a8_gemm_1x128",
            ),
        ],
        extra_cuda_cflags=["-O3"],
    )


def _get_scratch(device: torch.device) -> Tuple[torch.Tensor, ...]:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    bufs = _SCRATCH_BY_DEVICE.get(idx)
    if bufs is None:
        act_fp8 = torch.empty((_STATIC_MAX_M * _STATIC_MAX_K,), dtype=torch.uint8, device=device)
        act_sc = torch.empty((_STATIC_MAX_M * (_STATIC_MAX_K // 128),), dtype=torch.float32, device=device)
        partials = torch.empty((_STATIC_PARTIALS_FLOATS,), dtype=torch.float32, device=device)
        bufs = (act_fp8, act_sc, partials)
        _SCRATCH_BY_DEVICE[idx] = bufs
    return bufs


def warmup_t4b(device: torch.device) -> None:
    mod = get_t4b_module()
    mod.init_carveouts()
    _get_scratch(device)


def run_t4b_w4a8(
    x_2d: torch.Tensor,
    w_fp4: torch.Tensor,
    w_sf: torch.Tensor,
    w_global_scale: torch.Tensor,
) -> torch.Tensor:
    m, k = int(x_2d.shape[0]), int(x_2d.shape[1])
    n = int(w_fp4.shape[0])
    x_c = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
    mod = get_t4b_module()
    act_fp8_pool, act_sc_pool, partials = _get_scratch(x_c.device)

    m_pad = (m + 3) & ~3
    num_k128 = k // 128
    if m * k <= _STATIC_MAX_M * _STATIC_MAX_K and m_pad * num_k128 <= _STATIC_MAX_M * (_STATIC_MAX_K // 128):
        act_fp8 = act_fp8_pool[: m * k].view(m, k)
        act_sc = act_sc_pool[: num_k128 * m_pad].view(num_k128, m_pad)
    else:
        act_fp8 = torch.empty((m, k), dtype=torch.uint8, device=x_c.device)
        act_sc = torch.empty((num_k128, m_pad), dtype=torch.float32, device=x_c.device)

    out = torch.empty((m, n), dtype=torch.bfloat16, device=x_c.device)
    mod.quant_bf16_to_fp8_1x128(x_c, act_fp8, act_sc)
    mod.w4a8_gemm_1x128(act_fp8, act_sc, w_fp4, w_sf, w_global_scale, partials, out)
    return out
