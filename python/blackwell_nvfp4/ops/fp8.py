"""Python wrappers, eligibility guards, and CPU references for SM120a native FP8 E4M3 kernels.

Supports all three real-world Blackwell FP8 quantization layouts:
  - SCALE_MODE_PER_TENSOR_OR_CHANNEL (0): per-token dynamic FP8 x per-tensor/per-channel W
  - SCALE_MODE_BLOCK_1X128 (1): 1x128 dynamic activation x 128x128 weight scales
  - SCALE_MODE_MXFP8 (2): native OCP MXFP8 with block-32 ue8m0 exponent scale factors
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

SCALE_MODE_PER_TENSOR_OR_CHANNEL = 0
SCALE_MODE_BLOCK_1X128 = 1
SCALE_MODE_MXFP8 = 2

FP8_E4M3_MAX = 448.0


def encode_e4m3fn_scalar(x: float) -> int:
    """Encode a Python float into an IEEE/OCP FP8 E4M3FN byte (0..255, round-to-nearest-even)."""
    sign = 0x80 if (x < 0.0 or math.copysign(1.0, x) < 0.0) else 0x00
    ax = abs(x)
    if ax == 0.0:
        return sign
    if ax >= FP8_E4M3_MAX:
        return sign | 0x7E
    # Subnormal range: exp == 0, value = man * 2^-9, max subnormal = 7 * 2^-9 = 0.013671875
    min_normal = 2.0 ** -6
    if ax < min_normal:
        q = int(round(ax * (2.0 ** 9)))
        if q >= 8:
            return sign | (1 << 3)
        return sign | q
    exp_unbiased = int(math.floor(math.log2(ax)))
    exp_field = exp_unbiased + 7
    frac = ax / (2.0 ** exp_unbiased) - 1.0
    man = int(round(frac * 8.0))
    if man == 8:
        man = 0
        exp_field += 1
    if exp_field >= 15 and man >= 7:
        return sign | 0x7E
    return sign | (exp_field << 3) | man


def decode_e4m3fn_scalar(byte_val: int) -> float:
    """Decode an FP8 E4M3FN byte to Python float."""
    b = byte_val & 0xFF
    sign = -1.0 if (b & 0x80) else 1.0
    exp = (b >> 3) & 0x0F
    man = b & 0x07
    if exp == 0:
        mag = float(man) * (2.0 ** -9)
    elif exp == 15 and man == 7:
        # Intentional saturated scale clamp: map E4M3FN NaN encoding (0x7F) to 448.0.
        mag = FP8_E4M3_MAX
    else:
        mag = (1.0 + man * 0.125) * (2.0 ** (exp - 7))
    return sign * mag


def decode_ue8m0_scalar(byte_val: int) -> float:
    """Decode an OCP MX ue8m0 exponent byte (bias 127) to Python float."""
    b = byte_val & 0xFF
    if b == 0xFF:
        return 0.0
    return math.ldexp(1.0, b - 127)


def fp8_rmsnorm_quant_ref(
    x: Sequence[Sequence[float]],
    norm_w: Sequence[float],
    eps: float = 1e-6,
    residual: Optional[Sequence[Sequence[float]]] = None,
    block128_scale: bool = False,
    static_scale_inv: Optional[float] = None,
) -> Tuple[List[List[int]], List[List[float]] | List[float], Optional[List[List[float]]]]:
    """Pure-Python reference for sm120_fp8_rmsnorm_quant_kernel."""
    M = len(x)
    H = len(x[0])
    M_pad = (M + 3) & ~3
    out_fp8: List[List[int]] = [[0] * H for _ in range(M)]
    res_out: Optional[List[List[float]]] = [[0.0] * H for _ in range(M)] if residual is not None else None
    if block128_scale:
        out_scale_2d: List[List[float]] = [[0.0] * M_pad for _ in range(H // 128)]
    else:
        out_scale_1d: List[float] = [0.0] * M

    for m in range(M):
        row = [x[m][i] + (residual[m][i] if residual is not None else 0.0) for i in range(H)]
        if res_out is not None:
            res_out[m] = list(row)
        inv_rms = 1.0 / math.sqrt(sum(v * v for v in row) / H + eps)
        normed = [row[i] * inv_rms * norm_w[i] for i in range(H)]
        if block128_scale:
            for b in range(H // 128):
                blk = normed[b * 128 : (b + 1) * 128]
                amax = max(abs(v) for v in blk)
                scale = (amax / FP8_E4M3_MAX) if amax >= 1e-30 else 0.0
                inv_s = (FP8_E4M3_MAX / amax) if amax >= 1e-30 else 0.0
                out_scale_2d[b][m] = scale
                for j, v in enumerate(blk):
                    out_fp8[m][b * 128 + j] = encode_e4m3fn_scalar(v * inv_s)
        else:
            if static_scale_inv is not None and static_scale_inv > 0.0:
                inv_s = static_scale_inv
                out_scale_1d[m] = 1.0 / static_scale_inv
            else:
                amax = max(abs(v) for v in normed)
                out_scale_1d[m] = (amax / FP8_E4M3_MAX) if amax >= 1e-30 else 0.0
                inv_s = (FP8_E4M3_MAX / amax) if amax >= 1e-30 else 0.0
            for j, v in enumerate(normed):
                out_fp8[m][j] = encode_e4m3fn_scalar(v * inv_s)

    return out_fp8, (out_scale_2d if block128_scale else out_scale_1d), res_out


def fp8_gemm_ref(
    act_fp8: Sequence[Sequence[int]],
    act_scale: Sequence,
    w_fp8: Sequence[Sequence[int]],
    w_scale: Sequence,
    scale_mode: int = SCALE_MODE_PER_TENSOR_OR_CHANNEL,
    residual: Optional[Sequence[Sequence[float]]] = None,
) -> List[List[float]]:
    """Pure-Python reference for sm120_fp8_swapab_gemm_kernel across all 3 scale modes."""
    M = len(act_fp8)
    K = len(act_fp8[0])
    N = len(w_fp8)
    out = [[0.0] * N for _ in range(M)]
    for m in range(M):
        a_dec = [decode_e4m3fn_scalar(b) for b in act_fp8[m]]
        for n in range(N):
            w_dec = [decode_e4m3fn_scalar(b) for b in w_fp8[n]]
            if scale_mode == SCALE_MODE_PER_TENSOR_OR_CHANNEL:
                acc = sum(a_dec[k] * w_dec[k] for k in range(K))
                ws = w_scale[n] if len(w_scale) == N else w_scale[0]
                val = acc * act_scale[m] * ws
            elif scale_mode == SCALE_MODE_BLOCK_1X128:
                val = 0.0
                for kb in range(K // 128):
                    sub = sum(a_dec[kb * 128 + j] * w_dec[kb * 128 + j] for j in range(128))
                    val += sub * act_scale[kb][m] * w_scale[n // 128][kb]
            elif scale_mode == SCALE_MODE_MXFP8:
                val = 0.0
                for kb in range(K // 32):
                    sub = sum(a_dec[kb * 32 + j] * w_dec[kb * 32 + j] for j in range(32))
                    sfa = decode_ue8m0_scalar(w_scale[n][kb])
                    sfb = decode_ue8m0_scalar(act_scale[m][kb])
                    val += sub * sfa * sfb
            else:
                raise ValueError(f"Unsupported scale_mode={scale_mode}")
            if residual is not None:
                val += residual[m][n]
            out[m][n] = val
    return out


def fp8_fused_gate_up_swiglu_quant_ref(
    act_fp8: Sequence[Sequence[int]],
    act_scale: Sequence,
    w_fp8: Sequence[Sequence[int]],
    w_scale: Sequence,
    block128_scale: bool = True,
    down_in_scale_inv: float = 1.0,
) -> Tuple[List[List[int]], Optional[List[List[float]]]]:
    """Pure-Python reference for sm120_fp8_fused_gate_up_swiglu_quant_kernel."""
    M = len(act_fp8)
    N_OUT = len(w_fp8) // 2
    M_pad = (M + 3) & ~3
    mode = SCALE_MODE_BLOCK_1X128 if block128_scale else SCALE_MODE_PER_TENSOR_OR_CHANNEL
    full = fp8_gemm_ref(act_fp8, act_scale, w_fp8, w_scale, scale_mode=mode)

    swiglu = [[0.0] * N_OUT for _ in range(M)]
    for m in range(M):
        for n in range(N_OUT):
            g = full[m][n]
            u = full[m][N_OUT + n]
            swiglu[m][n] = (g / (1.0 + math.exp(-g))) * u

    out_fp8 = [[0] * N_OUT for _ in range(M)]
    if block128_scale:
        out_scale = [[0.0] * M_pad for _ in range(N_OUT // 128)]
        for b in range(N_OUT // 128):
            for m in range(M):
                blk = swiglu[m][b * 128 : (b + 1) * 128]
                amax = max(abs(v) for v in blk)
                scale = (amax / FP8_E4M3_MAX) if amax >= 1e-30 else 0.0
                inv_s = (FP8_E4M3_MAX / amax) if amax >= 1e-30 else 0.0
                out_scale[b][m] = scale
                for j, v in enumerate(blk):
                    out_fp8[m][b * 128 + j] = encode_e4m3fn_scalar(v * inv_s)
        return out_fp8, out_scale

    for m in range(M):
        for n in range(N_OUT):
            out_fp8[m][n] = encode_e4m3fn_scalar(swiglu[m][n] * down_in_scale_inv)
    return out_fp8, None


def is_fp8_swapab_eligible(M: int, N: int, K: int) -> bool:
    """Return True when (M, N, K) satisfies native SM120a FP8 Swap-AB constraints."""
    return 1 <= M <= 64 and N >= 64 and (N % 64 == 0) and K >= 128 and (K % 128 == 0)


if _HAS_TORCH:
    def _register_fp8_fakes() -> None:
        try:
            @torch.library.register_fake("blackwell_nvfp4::fp8_rmsnorm_quant")
            def _fake_fp8_rmsnorm_quant(
                x, residual, norm_w, static_scale_inv, eps, block128_scale,
                residual_out, out_fp8, out_scale,
            ):
                return None

            @torch.library.register_fake("blackwell_nvfp4::fp8_swapab_gemm")
            def _fake_fp8_swapab_gemm(
                act_fp8, act_scale, w_fp8, w_scale, scale_mode, residual, partials, out,
            ):
                return None

            @torch.library.register_fake("blackwell_nvfp4::fp8_fused_gate_up_swiglu_quant")
            def _fake_fp8_gate_up_swiglu_quant(
                act_fp8, act_scale, w_fp8, w_scale, down_in_scale_inv, block128_scale,
                out_fp8, out_scale,
            ):
                return None
        except RuntimeError:
            pass

    _register_fp8_fakes()


def fp8_rmsnorm_quant(
    x,
    norm_w,
    eps: float = 1e-6,
    residual=None,
    static_scale_inv=None,
    block128_scale: bool = False,
    residual_out=None,
    out_fp8=None,
    out_scale=None,
):
    """Fused (optional residual add) + RMSNorm -> FP8 E4M3 quantize."""
    if not _HAS_TORCH:
        raise RuntimeError("PyTorch is required to call CUDA op fp8_rmsnorm_quant")
    M, H = x.shape
    M_pad = (M + 3) & ~3
    if out_fp8 is None:
        out_fp8 = torch.empty((M, H), dtype=torch.uint8, device=x.device)
    if out_scale is None and (block128_scale or static_scale_inv is None):
        shape = (H // 128, M_pad) if block128_scale else (M,)
        out_scale = torch.empty(shape, dtype=torch.float32, device=x.device)
    torch.ops.blackwell_nvfp4.fp8_rmsnorm_quant(
        x, residual, norm_w, static_scale_inv, float(eps), bool(block128_scale),
        residual_out, out_fp8, out_scale,
    )
    return out_fp8, out_scale, residual_out


_FP8_LOCK = threading.Lock()
_FP8_SCRATCH_CACHE: dict[tuple[int, int], dict[str, "torch.Tensor"]] = {}
# Pin replaced scratch buffers so raw data_ptr()s captured by CUDA graphs are never freed (UAF guard).
_RETIRED_FP8_REFS: list["torch.Tensor"] = []


def _fp8_resolve_device(device) -> "torch.device":
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return dev


def _fp8_stream_key(device) -> tuple[int, int]:
    dev = _fp8_resolve_device(device)
    dev_idx = 0 if dev.index is None else int(dev.index)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return (dev_idx, 0)
    try:
        stream_id = int(torch.cuda.current_stream(dev).cuda_stream)
    except Exception:
        stream_id = 0
    return (dev_idx, stream_id)


def _fp8_default_stream_key(device) -> tuple[int, int]:
    dev = _fp8_resolve_device(device)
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


def warmup_fp8_scratch(device, max_m: int = 64, max_k: int = 32768, max_n: int = 32768) -> None:
    """Idempotently pre-allocate per-(device, stream) FP8 scratch outside CUDA graph capture."""
    if not _HAS_TORCH or _is_capturing():
        return
    dev = _fp8_resolve_device(device)
    key = _fp8_stream_key(dev)
    m_pad = (max_m + 3) & ~3
    req = {
        "act_fp8": (max_m * max_k, torch.uint8),
        "act_sc": ((max_k // 128) * m_pad, torch.float32),
        "mid_fp8": (max_m * max_k, torch.uint8),
        "mid_sc": ((max_k // 128) * m_pad, torch.float32),
        "partials": (4 * max_m * max_n, torch.float32),
    }
    with _FP8_LOCK:
        entry = _FP8_SCRATCH_CACHE.get(key)
        if entry is None:
            entry = {}
            _FP8_SCRATCH_CACHE[key] = entry
        for name, (numel, dtype) in req.items():
            buf = entry.get(name)
            if buf is None or buf.numel() < numel:
                if buf is not None:
                    _RETIRED_FP8_REFS.append(buf)
                entry[name] = torch.empty((numel,), dtype=dtype, device=dev)


def _lookup_fp8_entry(dev: "torch.device", capturing: bool) -> Optional[dict[str, "torch.Tensor"]]:
    key = _fp8_stream_key(dev)
    entry = _FP8_SCRATCH_CACHE.get(key)
    if entry is not None:
        return entry
    if capturing:
        # Mirror workspace.py: support PyTorch `with torch.cuda.graph(g):` transient capture stream
        # by falling back to the pre-warmed (dev_idx, default_stream_id) scratch pool.
        def_key = _fp8_default_stream_key(dev)
        entry = _FP8_SCRATCH_CACHE.get(def_key)
        if entry is not None:
            return entry
        dev_idx = 0 if dev.index is None else int(dev.index)
        return _FP8_SCRATCH_CACHE.get((dev_idx, 0))
    with _FP8_LOCK:
        entry = _FP8_SCRATCH_CACHE.get(key)
        if entry is None:
            entry = {}
            _FP8_SCRATCH_CACHE[key] = entry
        return entry


def _slice_fp8_buf(
    entry: Optional[dict[str, "torch.Tensor"]],
    name: str,
    req: int,
    dtype,
    dev: "torch.device",
    capturing: bool,
) -> "torch.Tensor":
    if entry is not None:
        buf = entry.get(name)
        if buf is not None and buf.numel() >= req:
            return buf[:req]
    if capturing:
        return torch.empty((req,), dtype=dtype, device=dev)
    with _FP8_LOCK:
        assert entry is not None
        buf = entry.get(name)
        if buf is None or buf.numel() < req:
            if buf is not None:
                _RETIRED_FP8_REFS.append(buf)
            cap = max(req, 64 * 16384 if dtype == torch.uint8 else req)
            buf = torch.empty((cap,), dtype=dtype, device=dev)
            entry[name] = buf
        return buf[:req]


def get_fp8_scratch(device, m: int, n: int, k: int, *, need_mid: bool = False) -> dict[str, "torch.Tensor"]:
    """Return sliced per-(device, stream) FP8 scratch views with zero per-call allocation churn."""
    if not _HAS_TORCH:
        raise RuntimeError("PyTorch is required for FP8 scratch allocation")
    dev = _fp8_resolve_device(device)
    m_pad = (m + 3) & ~3
    need_act = m * k
    need_sc = (k // 128) * m_pad
    need_part = 4 * m * n
    capturing = _is_capturing()
    entry = _lookup_fp8_entry(dev, capturing)

    out = {
        "act_fp8": _slice_fp8_buf(entry, "act_fp8", need_act, torch.uint8, dev, capturing).view(m, k),
        "act_sc": _slice_fp8_buf(entry, "act_sc", need_sc, torch.float32, dev, capturing).view(k // 128, m_pad),
        "partials": _slice_fp8_buf(entry, "partials", need_part, torch.float32, dev, capturing),
    }
    if need_mid:
        need_mid_bytes = m * n
        need_mid_sc = (n // 128) * m_pad
        out["mid_fp8"] = _slice_fp8_buf(entry, "mid_fp8", need_mid_bytes, torch.uint8, dev, capturing).view(m, n)
        out["mid_sc"] = _slice_fp8_buf(entry, "mid_sc", need_mid_sc, torch.float32, dev, capturing).view(n // 128, m_pad)
    return out


def get_fp8_mlp_scratch(device, m: int, h: int, i_dim: int) -> dict[str, "torch.Tensor"]:
    """Return single-lookup FP8 fused MLP scratch (`act_fp8`, `act_sc`, `mid_fp8`, `mid_sc`, `partials`).

    Avoids redundant double scratch lookups and only sizes `partials` for `down_proj` (`4 * m * h`).
    """
    if not _HAS_TORCH:
        raise RuntimeError("PyTorch is required for FP8 scratch allocation")
    dev = _fp8_resolve_device(device)
    m_pad = (m + 3) & ~3
    capturing = _is_capturing()
    entry = _lookup_fp8_entry(dev, capturing)
    return {
        "act_fp8": _slice_fp8_buf(entry, "act_fp8", m * h, torch.uint8, dev, capturing).view(m, h),
        "act_sc": _slice_fp8_buf(entry, "act_sc", (h // 128) * m_pad, torch.float32, dev, capturing).view(h // 128, m_pad),
        "mid_fp8": _slice_fp8_buf(entry, "mid_fp8", m * i_dim, torch.uint8, dev, capturing).view(m, i_dim),
        "mid_sc": _slice_fp8_buf(entry, "mid_sc", (i_dim // 128) * m_pad, torch.float32, dev, capturing).view(i_dim // 128, m_pad),
        "partials": _slice_fp8_buf(entry, "partials", 4 * m * h, torch.float32, dev, capturing),
    }


def fp8_swapab_gemm(
    act_fp8,
    act_scale,
    w_fp8,
    w_scale,
    scale_mode: int = SCALE_MODE_PER_TENSOR_OR_CHANNEL,
    residual=None,
    partials=None,
    out=None,
):
    """SM120a 2x mxf8f6f4 Swap-AB + Split-K FP8 GEMM (BF16 output)."""
    if not _HAS_TORCH:
        raise RuntimeError("PyTorch is required to call CUDA op fp8_swapab_gemm")
    M, K = act_fp8.shape
    N = w_fp8.shape[0]
    if not is_fp8_swapab_eligible(M, N, K):
        raise ValueError(f"Ineligible FP8 Swap-AB shape (M={M}, N={N}, K={K})")
    if out is None:
        out = torch.empty((M, N), dtype=torch.bfloat16, device=act_fp8.device)
    if partials is None:
        partials = get_fp8_scratch(act_fp8.device, M, N, K)["partials"]
    torch.ops.blackwell_nvfp4.fp8_swapab_gemm(
        act_fp8, act_scale, w_fp8, w_scale, int(scale_mode), residual, partials, out,
    )
    return out


def fp8_fused_gate_up_swiglu_quant(
    act_fp8,
    act_scale,
    w_fp8,
    w_scale,
    down_in_scale_inv=None,
    block128_scale: bool = True,
    out_fp8=None,
    out_scale=None,
):
    """SM120a Fused GateUp + SwiGLU -> FP8 E4M3 quantize."""
    if not _HAS_TORCH:
        raise RuntimeError("PyTorch is required to call CUDA op fp8_fused_gate_up_swiglu_quant")
    M, _ = act_fp8.shape
    N_OUT = w_fp8.shape[0] // 2
    M_pad = (M + 3) & ~3
    if out_fp8 is None:
        out_fp8 = torch.empty((M, N_OUT), dtype=torch.uint8, device=act_fp8.device)
    if out_scale is None and block128_scale:
        out_scale = torch.empty((N_OUT // 128, M_pad), dtype=torch.float32, device=act_fp8.device)
    torch.ops.blackwell_nvfp4.fp8_fused_gate_up_swiglu_quant(
        act_fp8, act_scale, w_fp8, w_scale, down_in_scale_inv, bool(block128_scale),
        out_fp8, out_scale,
    )
    return out_fp8, out_scale
