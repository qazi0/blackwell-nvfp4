"""Per-(device, stream) static L2-resident scratch pools and pre-capture warmup helpers.

Concurrency and CUDA graph capture/replay contract:
  1. Mutable static scratch buffers are keyed by `(device_index, cuda_stream)` so
     concurrent eager streams on the same GPU never alias or race on shared scratch.
  2. Call `warmup(device)` outside CUDA graph capture on each stream that will
     capture or replay graphs.
  3. During CUDA graph capture (`torch.cuda.is_current_stream_capturing()`), lookup
     checks `(device_index, current_stream)` first and falls back only to a
     pre-warmed `(device_index, default_stream)` pool (supporting PyTorch's
     `with torch.cuda.graph(g):` transient capture stream). Graphs sharing the
     default-stream workspace must be replayed serialized on the default stream;
     for concurrent multi-stream graph replay, warm and capture each graph on its
     own dedicated `torch.cuda.Stream`.
"""

from __future__ import annotations

import logging
import threading
from typing import Dict, Optional, Tuple, Union

logger = logging.getLogger(__name__)

# W4A4 scratch dimensions (28.5 MB total per (device, stream); covers H<=8192, I<=32768, N<=12288, M<=128, SK<=4).
T4A_MAX_M = 128
T4A_MAX_K = 32768
T4A_MAX_PARTIALS_FLOATS = 4 * T4A_MAX_M * 12288

# W4A8 scratch dimensions (~48 MB total per (device, stream); lazy-allocated only when W4A8 is used or warmed).
T4B_STATIC_MAX_M = 512
T4B_STATIC_MAX_K = 33280
T4B_STATIC_PARTIALS_FLOATS = 8 * 1024 * 1024

# W4A16 partials buffer (8 MB per (device, stream); covers N<=16384, M<=32, SK<=4).
T4C_STATIC_PARTIALS_FLOATS = 2 * 1024 * 1024

_LOCK = threading.Lock()
_T4A_SCRATCH_BY_DEVICE: Dict[Tuple[int, int], Tuple["torch.Tensor", ...]] = {}
_T4B_SCRATCH_BY_DEVICE: Dict[Tuple[int, int], Tuple["torch.Tensor", ...]] = {}
_T4C_PARTIALS_BY_DEVICE: Dict[Tuple[int, int], "torch.Tensor"] = {}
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


def _current_stream_ptr(dev: "torch.device") -> int:
    import torch

    if dev.type != "cuda" or not torch.cuda.is_available():
        return 0
    return int(torch.cuda.current_stream(dev).cuda_stream)


def _default_stream_ptr(dev: "torch.device") -> int:
    import torch

    if dev.type != "cuda" or not torch.cuda.is_available():
        return 0
    return int(torch.cuda.default_stream(dev).cuda_stream)


def _stream_key(dev: "torch.device") -> Tuple[int, int]:
    idx = int(dev.index) if dev.index is not None else 0
    return (idx, _current_stream_ptr(dev))


def _default_stream_key(dev: "torch.device") -> Tuple[int, int]:
    idx = int(dev.index) if dev.index is not None else 0
    return (idx, _default_stream_ptr(dev))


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
    """Return `(act_fp4, act_sf, mid_fp4, mid_sf, partials)` pre-allocated for `(device, current_stream)`."""
    import torch

    dev = _resolve_device(device)
    key = _stream_key(dev)
    bufs = _T4A_SCRATCH_BY_DEVICE.get(key)
    if bufs is not None:
        return bufs
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        default_bufs = _T4A_SCRATCH_BY_DEVICE.get(_default_stream_key(dev))
        if default_bufs is not None:
            return default_bufs
        raise RuntimeError(
            "blackwell_turbo W4A4 scratch pool was not pre-allocated before CUDA graph capture. "
            "Call blackwell_turbo.warmup(device) on the capture or default stream prior to capture."
        )
    with _LOCK:
        bufs = _T4A_SCRATCH_BY_DEVICE.get(key)
        if bufs is None:
            act_fp4 = torch.empty((T4A_MAX_M * (T4A_MAX_K // 2),), dtype=torch.uint8, device=dev)
            act_sf = torch.zeros((128 * (T4A_MAX_K // 16),), dtype=torch.uint8, device=dev)
            mid_fp4 = torch.empty((T4A_MAX_M * (T4A_MAX_K // 2),), dtype=torch.uint8, device=dev)
            mid_sf = torch.zeros((128 * (T4A_MAX_K // 16),), dtype=torch.uint8, device=dev)
            partials = torch.empty((T4A_MAX_PARTIALS_FLOATS,), dtype=torch.float32, device=dev)
            bufs = (act_fp4, act_sf, mid_fp4, mid_sf, partials)
            _T4A_SCRATCH_BY_DEVICE[key] = bufs
    return bufs


def get_t4b_scratch(device: "torch.device") -> Tuple["torch.Tensor", ...]:
    """Return `(act_fp8, act_sc, partials)` pre-allocated for W4A8 on `(device, current_stream)`."""
    import torch

    dev = _resolve_device(device)
    key = _stream_key(dev)
    bufs = _T4B_SCRATCH_BY_DEVICE.get(key)
    if bufs is not None:
        return bufs
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        default_bufs = _T4B_SCRATCH_BY_DEVICE.get(_default_stream_key(dev))
        if default_bufs is not None:
            return default_bufs
        raise RuntimeError(
            "blackwell_turbo W4A8 scratch pool was not pre-allocated before CUDA graph capture. "
            "Call blackwell_turbo.warmup(device, include_w4a8=True) on the capture or default stream prior to capture."
        )
    with _LOCK:
        bufs = _T4B_SCRATCH_BY_DEVICE.get(key)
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
            _T4B_SCRATCH_BY_DEVICE[key] = bufs
    return bufs


def get_t4c_partials(device: "torch.device") -> "torch.Tensor":
    """Return the 8 MB FP32 Split-K partials tensor for W4A16 on `(device, current_stream)`."""
    import torch

    dev = _resolve_device(device)
    key = _stream_key(dev)
    buf = _T4C_PARTIALS_BY_DEVICE.get(key)
    if buf is not None:
        return buf
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        default_buf = _T4C_PARTIALS_BY_DEVICE.get(_default_stream_key(dev))
        if default_buf is not None:
            return default_buf
        raise RuntimeError(
            "blackwell_turbo W4A16 partials buffer was not pre-allocated before CUDA graph capture. "
            "Call blackwell_turbo.warmup(device) on the capture or default stream prior to capture."
        )
    with _LOCK:
        buf = _T4C_PARTIALS_BY_DEVICE.get(key)
        if buf is None:
            buf = torch.empty((T4C_STATIC_PARTIALS_FLOATS,), dtype=torch.float32, device=dev)
            _T4C_PARTIALS_BY_DEVICE[key] = buf
    return buf


def warmup(
    device: Optional[Union[str, int, "torch.device"]] = None,
    *,
    include_w4a4: bool = True,
    include_w4a8: bool = False,
    include_w4a16: bool = True,
) -> None:
    """Pre-register all SMEM carveouts, cache SM counts, and allocate static scratch pools.

    Allocates scratch for `(device, current_stream)`. Call outside CUDA graph capture
    on the active stream (or on each dedicated stream for concurrent multi-stream
    graph replays).
    """
    import torch

    if not torch.cuda.is_available():
        return
    dev = _resolve_device(device)
    idx = int(dev.index) if dev.index is not None else 0
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("blackwell_turbo.warmup() must be called outside CUDA graph capture.")

    op_ns = getattr(torch.ops, "blackwell_turbo", None)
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
    """Release cached static workspace buffers across all streams (for testing or teardown)."""
    with _LOCK:
        if device is None:
            _T4A_SCRATCH_BY_DEVICE.clear()
            _T4B_SCRATCH_BY_DEVICE.clear()
            _T4C_PARTIALS_BY_DEVICE.clear()
            _WARMED_DEVICES.clear()
            return
        dev = _resolve_device(device)
        idx = int(dev.index) if dev.index is not None else 0
        for cache in (_T4A_SCRATCH_BY_DEVICE, _T4B_SCRATCH_BY_DEVICE, _T4C_PARTIALS_BY_DEVICE):
            for k in [key for key in cache if key[0] == idx]:
                cache.pop(k, None)
        _WARMED_DEVICES.discard(idx)
