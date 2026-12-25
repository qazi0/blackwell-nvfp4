"""Python wrappers, eligibility guards, and CPU references for SM120a native INT8 SmoothQuant kernels.

Dispatches:
  - M == 1: dp4a.s32.s32 GEMV with L2::evict_first streaming loads (95%+ GDDR7 BW)
  - 2 <= M <= 64: mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 Swap-AB + Split-K
"""

from __future__ import annotations

import math
import threading
from typing import List, Optional, Sequence, Tuple

try:
    import torch

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False


def _round_half_even_clamp_i8(v: float) -> int:
    clamped = max(-127.0, min(127.0, v))
    return int(round(clamped))


def int8_rmsnorm_smooth_quant_ref(
    x: Sequence[Sequence[float]],
    norm_w: Sequence[float],
    eps: float = 1e-6,
    residual: Optional[Sequence[Sequence[float]]] = None,
    smooth_scale: Optional[Sequence[float]] = None,
) -> Tuple[List[List[int]], List[float], Optional[List[List[float]]]]:
    """Pure-Python reference for sm120_int8_rmsnorm_smooth_quant_kernel."""
    M = len(x)
    H = len(x[0])
    out_i8: List[List[int]] = [[0] * H for _ in range(M)]
    out_scale: List[float] = [0.0] * M
    res_out: Optional[List[List[float]]] = [[0.0] * H for _ in range(M)] if residual is not None else None

    for m in range(M):
        row = [x[m][i] + (residual[m][i] if residual is not None else 0.0) for i in range(H)]
        if res_out is not None:
            res_out[m] = list(row)
        inv_rms = 1.0 / math.sqrt(sum(v * v for v in row) / H + eps)
        y = [
            row[i] * inv_rms * norm_w[i] * (smooth_scale[i] if smooth_scale is not None else 1.0)
            for i in range(H)
        ]
        amax = max(abs(v) for v in y)
        scale = (amax / 127.0) if amax >= 1e-30 else 0.0
        inv_s = (127.0 / amax) if amax >= 1e-30 else 0.0
        out_scale[m] = scale
        out_i8[m] = [_round_half_even_clamp_i8(v * inv_s) for v in y]
    return out_i8, out_scale, res_out


def int8_gemm_ref(
    act_i8: Sequence[Sequence[int]],
    act_scale: Sequence[float],
    w_i8: Sequence[Sequence[int]],
    w_scale: Sequence[float],
    residual: Optional[Sequence[Sequence[float]]] = None,
) -> List[List[float]]:
    """Pure-Python reference for SM120a INT8 dp4a M=1 / s8 MMA Swap-AB GEMM."""
    M = len(act_i8)
    K = len(act_i8[0])
    N = len(w_i8)
    out = [[0.0] * N for _ in range(M)]
    for m in range(M):
        as_m = act_scale[m]
        for n in range(N):
            acc = sum(int(act_i8[m][k]) * int(w_i8[n][k]) for k in range(K))
            val = float(acc) * as_m * w_scale[n]
            if residual is not None:
                val += residual[m][n]
            out[m][n] = val
    return out


def int8_fused_gate_up_swiglu_ref(
    act_i8: Sequence[Sequence[int]],
    act_scale: Sequence[float],
    w_i8: Sequence[Sequence[int]],
    w_scale: Sequence[float],
    emit_int8: bool = False,
    down_in_scale_inv: float = 1.0,
) -> List[List[float]] | List[List[int]]:
    """Pure-Python reference for sm120_int8_fused_gate_up_swiglu_kernel."""
    M = len(act_i8)
    N_OUT = len(w_i8) // 2
    full = int8_gemm_ref(act_i8, act_scale, w_i8, w_scale)
    if emit_int8:
        out_i8: List[List[int]] = [[0] * N_OUT for _ in range(M)]
        for m in range(M):
            for n in range(N_OUT):
                g = full[m][n]
                u = full[m][N_OUT + n]
                y = (g / (1.0 + math.exp(-g))) * u
                out_i8[m][n] = _round_half_even_clamp_i8(y * down_in_scale_inv)
        return out_i8
    out_f: List[List[float]] = [[0.0] * N_OUT for _ in range(M)]
    for m in range(M):
        for n in range(N_OUT):
            g = full[m][n]
            u = full[m][N_OUT + n]
            out_f[m][n] = (g / (1.0 + math.exp(-g))) * u
    return out_f


def int8_per_token_quant_ref(
    x: Sequence[Sequence[float]],
) -> Tuple[List[List[int]], List[float]]:
    """Pure-Python reference for sm120_int8_per_token_quant_kernel."""
    M = len(x)
    K = len(x[0])
    out_i8: List[List[int]] = [[0] * K for _ in range(M)]
    out_scale: List[float] = [0.0] * M
    for m in range(M):
        amax = max(abs(v) for v in x[m])
        scale = (amax / 127.0) if amax >= 1e-30 else 0.0
        inv_s = (127.0 / amax) if amax >= 1e-30 else 0.0
        out_scale[m] = scale
        out_i8[m] = [_round_half_even_clamp_i8(v * inv_s) for v in x[m]]
    return out_i8, out_scale


def is_int8_swapab_eligible(M: int, N: int, K: int) -> bool:
    """Return True when (M, N, K) satisfies SM120a INT8 SmoothQuant constraints."""
    return 1 <= M <= 64 and N >= 64 and (N % 64 == 0) and K >= 128 and (K % 128 == 0)


if _HAS_TORCH:
    def _register_int8_fakes() -> None:
        try:
            @torch.library.register_fake("blackwell_turbo::int8_rmsnorm_smooth_quant")
            def _fake_int8_rmsnorm_smooth_quant(
                x, residual, norm_w, smooth_scale, eps, residual_out, out_i8, out_scale,
            ):
                return None

            @torch.library.register_fake("blackwell_turbo::int8_swapab_gemm")
            def _fake_int8_swapab_gemm(
                act_i8, act_scale, w_i8, w_scale, residual, partials, out,
            ):
                return None

            @torch.library.register_fake("blackwell_turbo::int8_fused_gate_up_swiglu")
            def _fake_int8_fused_gate_up_swiglu(
                act_i8, act_scale, w_i8, w_scale, down_in_scale_inv, emit_int8, out,
            ):
                return None

            @torch.library.register_fake("blackwell_turbo::int8_per_token_quant")
            def _fake_int8_per_token_quant(x, out_i8, out_scale):
                return None
        except RuntimeError:
            pass

    _register_int8_fakes()


_INT8_LOCK = threading.Lock()
_INT8_SCRATCH_CACHE: dict[tuple[int, int], dict[str, "torch.Tensor"]] = {}
# Pin replaced scratch buffers so raw data_ptr()s captured by CUDA graphs are never freed (UAF guard).
_RETIRED_INT8_REFS: list["torch.Tensor"] = []


def _int8_resolve_device(device) -> "torch.device":
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return dev


def _int8_stream_key(device) -> tuple[int, int]:
    dev = _int8_resolve_device(device)
    dev_idx = 0 if dev.index is None else int(dev.index)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return (dev_idx, 0)
    try:
        stream_id = int(torch.cuda.current_stream(dev).cuda_stream)
    except Exception:
        stream_id = 0
    return (dev_idx, stream_id)


def _int8_default_stream_key(device) -> tuple[int, int]:
    dev = _int8_resolve_device(device)
    dev_idx = 0 if dev.index is None else int(dev.index)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return (dev_idx, 0)
    try:
        stream_id = int(torch.cuda.default_stream(dev).cuda_stream)
    except Exception:
        stream_id = 0
    return (dev_idx, stream_id)


def _is_capturing() -> bool:
    try:
        return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    except Exception:
        return False


def warmup_int8_scratch(device, max_m: int = 64, max_k: int = 32768, max_n: int = 32768) -> None:
    """Idempotently pre-allocate per-(device, stream) INT8 scratch outside CUDA graph capture."""
    if not _HAS_TORCH or _is_capturing():
        return
    dev = _int8_resolve_device(device)
    key = _int8_stream_key(dev)
    req = {
        "act_i8": (max_m * max_k, torch.int8),
        "act_sc": (max_m, torch.float32),
        "partials": (4 * max_m * max_n, torch.float32),
    }
    with _INT8_LOCK:
        entry = _INT8_SCRATCH_CACHE.get(key)
        if entry is None:
            entry = {}
            _INT8_SCRATCH_CACHE[key] = entry
        for name, (numel, dtype) in req.items():
            buf = entry.get(name)
            if buf is None or buf.numel() < numel:
                if buf is not None:
                    _RETIRED_INT8_REFS.append(buf)
                entry[name] = torch.empty((numel,), dtype=dtype, device=dev)


def get_int8_scratch(device, m: int, n: int, k: int) -> dict[str, "torch.Tensor"]:
    """Return sliced per-(device, stream) INT8 scratch views with zero per-call allocation churn."""
    if not _HAS_TORCH:
        raise RuntimeError("PyTorch is required for INT8 scratch allocation")
    dev = _int8_resolve_device(device)
    need_act = m * k
    need_part = 4 * m * n
    key = _int8_stream_key(dev)
    capturing = _is_capturing()
    entry = _INT8_SCRATCH_CACHE.get(key)

    if entry is None:
        if capturing:
            entry = _INT8_SCRATCH_CACHE.get(_int8_default_stream_key(dev))
            if entry is None:
                dev_idx = 0 if dev.index is None else int(dev.index)
                entry = _INT8_SCRATCH_CACHE.get((dev_idx, 0))
        else:
            with _INT8_LOCK:
                entry = _INT8_SCRATCH_CACHE.get(key)
                if entry is None:
                    entry = {}
                    _INT8_SCRATCH_CACHE[key] = entry

    def _ensure_1d(name: str, req: int, dtype) -> "torch.Tensor":
        if entry is not None:
            buf = entry.get(name)
            if buf is not None and buf.numel() >= req:
                return buf[:req]
        if capturing:
            return torch.empty((req,), dtype=dtype, device=dev)
        with _INT8_LOCK:
            assert entry is not None
            buf = entry.get(name)
            if buf is None or buf.numel() < req:
                if buf is not None:
                    _RETIRED_INT8_REFS.append(buf)
                cap = max(req, 64 * 16384 if dtype == torch.int8 else req)
                buf = torch.empty((cap,), dtype=dtype, device=dev)
                entry[name] = buf
            return buf[:req]

    return {
        "act_i8": _ensure_1d("act_i8", need_act, torch.int8).view(m, k),
        "act_sc": _ensure_1d("act_sc", m, torch.float32),
        "partials": _ensure_1d("partials", need_part, torch.float32),
    }


def int8_per_token_quant(x, out_i8=None, out_scale=None):
    """Dynamic per-token symmetric BF16 -> INT8 quantization (PDL-chained to INT8 GEMM)."""
    if not _HAS_TORCH:
        raise RuntimeError("PyTorch is required to call CUDA op int8_per_token_quant")
    M, K = int(x.shape[0]), int(x.shape[1])
    if out_i8 is None:
        out_i8 = torch.empty((M, K), dtype=torch.int8, device=x.device)
    if out_scale is None:
        out_scale = torch.empty((M,), dtype=torch.float32, device=x.device)
    torch.ops.blackwell_turbo.int8_per_token_quant(x, out_i8, out_scale)
    return out_i8, out_scale


def int8_rmsnorm_smooth_quant(
    x,
    norm_w,
    eps: float = 1e-6,
    residual=None,
    smooth_scale=None,
    residual_out=None,
    out_i8=None,
    out_scale=None,
):
    """Fused (optional residual) + RMSNorm * SmoothScale -> per-token INT8 quantize."""
    if not _HAS_TORCH:
        raise RuntimeError("PyTorch is required to call CUDA op int8_rmsnorm_smooth_quant")
    M, H = x.shape
    if out_i8 is None:
        out_i8 = torch.empty((M, H), dtype=torch.int8, device=x.device)
    if out_scale is None:
        out_scale = torch.empty((M,), dtype=torch.float32, device=x.device)
    torch.ops.blackwell_turbo.int8_rmsnorm_smooth_quant(
        x, residual, norm_w, smooth_scale, float(eps), residual_out, out_i8, out_scale,
    )
    return out_i8, out_scale, residual_out


def int8_swapab_gemm(
    act_i8,
    act_scale,
    w_i8,
    w_scale,
    residual=None,
    partials=None,
    out=None,
):
    """SM120a INT8 GEMM (dp4a GEMV for M=1, s8 Swap-AB MMA + Split-K for 2 <= M <= 64)."""
    if not _HAS_TORCH:
        raise RuntimeError("PyTorch is required to call CUDA op int8_swapab_gemm")
    M, K = act_i8.shape
    N = w_i8.shape[0]
    if not is_int8_swapab_eligible(M, N, K):
        raise ValueError(f"Ineligible INT8 Swap-AB shape (M={M}, N={N}, K={K})")
    if out is None:
        out = torch.empty((M, N), dtype=torch.bfloat16, device=act_i8.device)
    if partials is None:
        partials = get_int8_scratch(act_i8.device, M, N, K)["partials"]
    torch.ops.blackwell_turbo.int8_swapab_gemm(
        act_i8, act_scale, w_i8, w_scale, residual, partials, out,
    )
    return out


def int8_fused_gate_up_swiglu(
    act_i8,
    act_scale,
    w_i8,
    w_scale,
    down_in_scale_inv=None,
    emit_int8: bool = False,
    out=None,
):
    """SM120a INT8 Fused GateUp + SwiGLU (static INT8 or BF16 output)."""
    if not _HAS_TORCH:
        raise RuntimeError("PyTorch is required to call CUDA op int8_fused_gate_up_swiglu")
    M, _ = act_i8.shape
    N_OUT = w_i8.shape[0] // 2
    if out is None:
        dtype = torch.int8 if emit_int8 else torch.bfloat16
        out = torch.empty((M, N_OUT), dtype=dtype, device=act_i8.device)
    torch.ops.blackwell_turbo.int8_fused_gate_up_swiglu(
        act_i8, act_scale, w_i8, w_scale, down_in_scale_inv, bool(emit_int8), out,
    )
    return out
