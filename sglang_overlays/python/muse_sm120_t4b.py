"""Tier 4B SM120a custom PTX W4A8 (1x128) runner for Muse-Glimmer-1.5 W4A16_NVFP4 layers.

Dispatches W4A16_NVFP4 layers (qkv_gate_proj, o_proj, draft layers, optionally lm_head)
for M >= min_m (default 48) onto SM120a FP8 Tensor Cores using either:
  1. Compiled `blackwell_turbo` native ops (`quant_bf16_to_fp8_1x128` + `w4a8_gemm_1x128`)
     with runtime SM count and opt-in `BLACKWELL_TURBO_W4A8_MXF8=1` (2x `mxf8f6f4` PRMT/LOP3
     exponent-routed MMA path), OR
  2. Legacy SGLang JIT `muse_sm120_w4a8_gemm` fallback when native `_C` ops are absent.

Maintains a thread-safe per-(device, stream) growable scratch pool sized for full prefill
chunks (up to M=8192, zero per-layer `torch.empty` churn) with default-stream fallback
during CUDA graph capture.
"""

from __future__ import annotations

import os
import threading
from typing import Dict, Optional, Tuple

import torch

_LOCK = threading.Lock()
_SCRATCH_BY_STREAM: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_RETIRED_SCRATCH_REFS: list[torch.Tensor] = []
_NATIVE_WARMED = False

# Initial static capacities cover full 8192-token prefill chunks on K<=8192 (64 MiB act_fp8)
# as well as M<=2048 on K=33280 (draft_fc), and dynamically grow outside graph capture if larger.
_STATIC_MAX_M = 8192
_STATIC_MAX_K = 8192
_STATIC_ACT_FP8_BYTES = max(512 * 33280, _STATIC_MAX_M * _STATIC_MAX_K)
_STATIC_ACT_SC_FLOATS = max(512 * (33280 // 128), _STATIC_MAX_M * (_STATIC_MAX_K // 128))
_STATIC_PARTIALS_FLOATS = 8 * 1024 * 1024  # 32 MB covers all Split-K regimes


def _flag(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


def _use_mxf8() -> bool:
    return _flag("BLACKWELL_TURBO_W4A8_MXF8", "0")


def _has_native_w4a8_ops() -> bool:
    if _flag("MUSE_TURBO_T4B_FORCE_JIT", "0"):
        return False
    ns = getattr(getattr(torch, "ops", None), "blackwell_turbo", None)
    return (
        ns is not None
        and hasattr(ns, "quant_bf16_to_fp8_1x128")
        and hasattr(ns, "w4a8_gemm_1x128")
    )


def _resolve_device(device: torch.device) -> torch.device:
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return dev


def _stream_key(dev: torch.device) -> Tuple[int, int]:
    idx = int(dev.index) if dev.index is not None else 0
    if dev.type != "cuda" or not torch.cuda.is_available():
        return (idx, 0)
    return (idx, int(torch.cuda.current_stream(dev).cuda_stream))


def _default_stream_key(dev: torch.device) -> Tuple[int, int]:
    idx = int(dev.index) if dev.index is not None else 0
    if dev.type != "cuda" or not torch.cuda.is_available():
        return (idx, 0)
    return (idx, int(torch.cuda.default_stream(dev).cuda_stream))


def _is_capturing() -> bool:
    try:
        return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    except Exception:
        return False


def get_t4b_module():
    from sglang.kernels.jit.utils import cache_once, load_jit

    @cache_once
    def _load():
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

    return _load()


def _get_scratch(
    device: torch.device,
    req_fp8: int = _STATIC_ACT_FP8_BYTES,
    req_sc: int = _STATIC_ACT_SC_FLOATS,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dev = _resolve_device(device)
    key = _stream_key(dev)
    capturing = _is_capturing()
    bufs = _SCRATCH_BY_STREAM.get(key)
    if bufs is None and capturing:
        bufs = _SCRATCH_BY_STREAM.get(_default_stream_key(dev))
        if bufs is None:
            idx = int(dev.index) if dev.index is not None else 0
            bufs = _SCRATCH_BY_STREAM.get((idx, 0))

    if bufs is not None and bufs[0].numel() >= req_fp8 and bufs[1].numel() >= req_sc:
        return bufs

    if capturing:
        act_fp8 = bufs[0] if (bufs is not None and bufs[0].numel() >= req_fp8) else torch.empty(
            (req_fp8,), dtype=torch.uint8, device=dev
        )
        act_sc = bufs[1] if (bufs is not None and bufs[1].numel() >= req_sc) else torch.empty(
            (req_sc,), dtype=torch.float32, device=dev
        )
        partials = bufs[2] if bufs is not None else torch.empty(
            (_STATIC_PARTIALS_FLOATS,), dtype=torch.float32, device=dev
        )
        return (act_fp8, act_sc, partials)

    with _LOCK:
        bufs = _SCRATCH_BY_STREAM.get(key)
        need_fp8 = max(_STATIC_ACT_FP8_BYTES, req_fp8)
        need_sc = max(_STATIC_ACT_SC_FLOATS, req_sc)
        if bufs is None:
            act_fp8 = torch.empty((need_fp8,), dtype=torch.uint8, device=dev)
            act_sc = torch.empty((need_sc,), dtype=torch.float32, device=dev)
            partials = torch.empty((_STATIC_PARTIALS_FLOATS,), dtype=torch.float32, device=dev)
            bufs = (act_fp8, act_sc, partials)
            _SCRATCH_BY_STREAM[key] = bufs
        elif bufs[0].numel() < req_fp8 or bufs[1].numel() < req_sc:
            if bufs[0].numel() >= req_fp8:
                act_fp8 = bufs[0]
            else:
                _RETIRED_SCRATCH_REFS.append(bufs[0])
                act_fp8 = torch.empty((need_fp8,), dtype=torch.uint8, device=dev)
            if bufs[1].numel() >= req_sc:
                act_sc = bufs[1]
            else:
                _RETIRED_SCRATCH_REFS.append(bufs[1])
                act_sc = torch.empty((need_sc,), dtype=torch.float32, device=dev)
            bufs = (act_fp8, act_sc, bufs[2])
            _SCRATCH_BY_STREAM[key] = bufs
        return bufs


def warmup_t4b(device: torch.device) -> None:
    global _NATIVE_WARMED
    if _has_native_w4a8_ops():
        if not _NATIVE_WARMED:
            ns = torch.ops.blackwell_turbo
            if hasattr(ns, "init_carveouts"):
                ns.init_carveouts()
            _NATIVE_WARMED = True
    else:
        mod = get_t4b_module()
        mod.init_carveouts()
    _get_scratch(device)


def run_t4b_w4a8(
    x_2d: torch.Tensor,
    w_fp4: torch.Tensor,
    w_sf: torch.Tensor,
    w_global_scale: torch.Tensor,
    *,
    use_mxf8: Optional[bool] = None,
) -> torch.Tensor:
    m, k = int(x_2d.shape[0]), int(x_2d.shape[1])
    n = int(w_fp4.shape[0])
    x_c = x_2d if x_2d.is_contiguous() else x_2d.contiguous()

    m_pad = (m + 3) & ~3
    num_k128 = k // 128
    req_fp8 = m * k
    req_sc = num_k128 * m_pad
    act_fp8_pool, act_sc_pool, partials = _get_scratch(x_c.device, req_fp8=req_fp8, req_sc=req_sc)

    act_fp8 = act_fp8_pool[:req_fp8].view(m, k)
    act_sc = act_sc_pool[:req_sc].view(num_k128, m_pad)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x_c.device)

    if _has_native_w4a8_ops():
        mxf8 = _use_mxf8() if use_mxf8 is None else bool(use_mxf8)
        torch.ops.blackwell_turbo.quant_bf16_to_fp8_1x128(x_c, act_fp8, act_sc)
        torch.ops.blackwell_turbo.w4a8_gemm_1x128(
            act_fp8, act_sc, w_fp4, w_sf, w_global_scale, partials, out, mxf8
        )
        return out

    mod = get_t4b_module()
    mod.quant_bf16_to_fp8_1x128(x_c, act_fp8, act_sc)
    mod.w4a8_gemm_1x128(act_fp8, act_sc, w_fp4, w_sf, w_global_scale, partials, out)
    return out
