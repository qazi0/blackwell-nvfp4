"""Per-device static L2-resident scratch pools and pre-capture warmup helpers.

Every workspace buffer is allocated once outside CUDA graph capture via
`warmup(device)` so captured graph replays perform zero scratch allocations and
zero `cudaFuncSetAttribute` driver calls.
"""

from __future__ import annotations

import logging
import threading
from typing import Dict, Optional, Tuple, Union

logger = logging.getLogger(__name__)

# W4A4 scratch dimensions (14.5 MB total per device; covers H<=8192, I<=32768, N<=12288, M<=64, SK<=4).
T4A_MAX_M = 64
T4A_MAX_K = 32768
T4A_MAX_PARTIALS_FLOATS = 4 * T4A_MAX_M * 12288

# W4A8 scratch dimensions (~48 MB total per device; lazy-allocated only when W4A8 is used or warmed).
T4B_STATIC_MAX_M = 512
T4B_STATIC_MAX_K = 33280
T4B_STATIC_PARTIALS_FLOATS = 8 * 1024 * 1024

# W4A16 partials buffer (8 MB per device; covers N<=16384, M<=32, SK<=4).
T4C_STATIC_PARTIALS_FLOATS = 2 * 1024 * 1024

_LOCK = threading.Lock()
_T4A_SCRATCH_BY_DEVICE: Dict[int, Tuple["torch.Tensor", ...]] = {}
_T4B_SCRATCH_BY_DEVICE: Dict[int, Tuple["torch.Tensor", ...]] = {}
_T4C_PARTIALS_BY_DEVICE: Dict[int, "torch.Tensor"] = {}
_WARMED_DEVICES: set[int] = set()


def _resolve_device(device: Optional[Union[str, int, "torch.device"]] = None) -> "torch.device":
    import torch

    if device is None:
        return torch.device("cuda", torch.cuda.current_device())
    if isinstance(device, int):
        return torch.device("cuda", device)
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return dev


def is_sm120_device(device: Optional[Union[str, int, "torch.device"]] = None) -> bool:
    """Return True iff `device` is an SM120 Blackwell GPU (compute capability 12.x)."""
    import torch

    if not torch.cuda.is_available():
        return False
    dev = _resolve_device(device)
    if dev.type != "cuda":
        return False
    major, _minor = torch.cuda.get_device_capability(dev)
    return major == 12


def get_t4a_scratch(device: "torch.device") -> Tuple["torch.Tensor", ...]:
    """Return `(act_fp4, act_sf, mid_fp4, mid_sf, partials)` pre-allocated for `device`."""
    import torch

    dev = _resolve_device(device)
    idx = int(dev.index)
    bufs = _T4A_SCRATCH_BY_DEVICE.get(idx)
    if bufs is not None:
        return bufs
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "blackwell_nvfp4 W4A4 scratch pool was not pre-allocated before CUDA graph capture. "
            "Call blackwell_nvfp4.warmup(device) prior to graph capture."
        )
    with _LOCK:
        bufs = _T4A_SCRATCH_BY_DEVICE.get(idx)
        if bufs is None:
            act_fp4 = torch.empty((T4A_MAX_M * (T4A_MAX_K // 2),), dtype=torch.uint8, device=dev)
            act_sf = torch.zeros((128 * (T4A_MAX_K // 16),), dtype=torch.uint8, device=dev)
            mid_fp4 = torch.empty((T4A_MAX_M * (T4A_MAX_K // 2),), dtype=torch.uint8, device=dev)
            mid_sf = torch.zeros((128 * (T4A_MAX_K // 16),), dtype=torch.uint8, device=dev)
            partials = torch.empty((T4A_MAX_PARTIALS_FLOATS,), dtype=torch.float32, device=dev)
            bufs = (act_fp4, act_sf, mid_fp4, mid_sf, partials)
            _T4A_SCRATCH_BY_DEVICE[idx] = bufs
    return bufs


def get_t4b_scratch(device: "torch.device") -> Tuple["torch.Tensor", ...]:
    """Return `(act_fp8, act_sc, partials)` pre-allocated for W4A8 on `device`."""
    import torch

    dev = _resolve_device(device)
    idx = int(dev.index)
    bufs = _T4B_SCRATCH_BY_DEVICE.get(idx)
    if bufs is not None:
        return bufs
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "blackwell_nvfp4 W4A8 scratch pool was not pre-allocated before CUDA graph capture. "
            "Call blackwell_nvfp4.warmup(device, include_w4a8=True) prior to graph capture."
        )
    with _LOCK:
        bufs = _T4B_SCRATCH_BY_DEVICE.get(idx)
        if bufs is None:
            act_fp8 = torch.empty(
                (T4B_STATIC_MAX_M * T4B_STATIC_MAX_K,), dtype=torch.uint8, device=dev
            )
            act_sc = torch.empty(
                (T4B_STATIC_MAX_M * (T4B_STATIC_MAX_K // 128),), dtype=torch.float32, device=dev
            )
            partials = torch.empty(
                (T4B_STATIC_PARTIALS_FLOATS,), dtype=torch.float32, device=dev
            )
            bufs = (act_fp8, act_sc, partials)
            _T4B_SCRATCH_BY_DEVICE[idx] = bufs
    return bufs


def get_t4c_partials(device: "torch.device") -> "torch.Tensor":
    """Return the 8 MB FP32 Split-K partials tensor for W4A16 on `device`."""
    import torch

    dev = _resolve_device(device)
    idx = int(dev.index)
    buf = _T4C_PARTIALS_BY_DEVICE.get(idx)
    if buf is not None:
        return buf
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "blackwell_nvfp4 W4A16 partials buffer was not pre-allocated before CUDA graph capture. "
            "Call blackwell_nvfp4.warmup(device) prior to graph capture."
        )
    with _LOCK:
        buf = _T4C_PARTIALS_BY_DEVICE.get(idx)
        if buf is None:
            buf = torch.empty((T4C_STATIC_PARTIALS_FLOATS,), dtype=torch.float32, device=dev)
            _T4C_PARTIALS_BY_DEVICE[idx] = buf
    return buf


def warmup(
    device: Optional[Union[str, int, "torch.device"]] = None,
    *,
    include_w4a4: bool = True,
    include_w4a8: bool = False,
    include_w4a16: bool = True,
) -> None:
    """Pre-register all SMEM carveouts, cache SM counts, and allocate static scratch pools.

    Call once per GPU device before any CUDA graph capture begins.
    """
    import torch

    if not torch.cuda.is_available():
        return
    dev = _resolve_device(device)
    idx = int(dev.index)
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("blackwell_nvfp4.warmup() must be called outside CUDA graph capture.")

    op_ns = getattr(torch.ops, "blackwell_nvfp4", None)
    init_fn = getattr(op_ns, "init_carveouts", None)
    if init_fn is not None:
        with torch.cuda.device(dev):
            init_fn()

    if include_w4a4:
        get_t4a_scratch(dev)
    if include_w4a8:
        get_t4b_scratch(dev)
    if include_w4a16:
        get_t4c_partials(dev)

    with _LOCK:
        _WARMED_DEVICES.add(idx)


def release_workspaces(device: Optional[Union[str, int, "torch.device"]] = None) -> None:
    """Release cached static workspace buffers (for testing or device teardown)."""
    with _LOCK:
        if device is None:
            _T4A_SCRATCH_BY_DEVICE.clear()
            _T4B_SCRATCH_BY_DEVICE.clear()
            _T4C_PARTIALS_BY_DEVICE.clear()
            _WARMED_DEVICES.clear()
            return
        dev = _resolve_device(device)
        idx = int(dev.index)
        _T4A_SCRATCH_BY_DEVICE.pop(idx, None)
        _T4B_SCRATCH_BY_DEVICE.pop(idx, None)
        _T4C_PARTIALS_BY_DEVICE.pop(idx, None)
        _WARMED_DEVICES.discard(idx)
