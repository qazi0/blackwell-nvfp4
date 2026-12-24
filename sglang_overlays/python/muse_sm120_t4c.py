"""Tier 4C v3 SM120a custom PTX Small-M (1 <= M <= 64) Swap-AB + Split-K W4A16_NVFP4 runner.

Routes 100% directly to precompiled AOT `torch.ops.blackwell_nvfp4.*` kernels
(zero TVM-FFI JIT compile) using CUDA 13.4 native cvt.rn.bf16x2.e2m1x2 +
permutation-matched m16n8k16.bf16 (100% mathematically exact W4A16, zero extra VRAM):
  - Target Early-PDL fused input_layernorm + qkv_gate_proj (M = 1..64)
  - Target fused o_proj + post_attn_norm + residual add (M = 1..64)
  - Target Attention-Bridge (M = 1..64):
      o_proj + post_attn_norm + residual + FFN pre-norm + NVFP4 quant
      -> single-op C++ w4a4_mlp_postnorm_from_fp4_fused_c (zero per-layer bridge allocs)
  - DFlash-2 draft qkv_proj, o_proj, down_proj (M = 1..64)
  - DFlash-2 fused gate_up_proj + SwiGLU (M = 1..16)
  - DFlash-2 fused fc + hidden_norm (M = 17..32)

All scratch buffers (partials, pre-norm staging, Attention-Bridge FP4/SF pools)
are isolated per `(device_index, cuda_stream)` with capture-safe default-stream
reuse when warmed before CUDA graph capture.
"""

from __future__ import annotations

import os
import threading
from typing import Any, Dict, Optional, Set, Tuple

import torch

_STATE_LOCK = threading.Lock()
_PARTIALS_BY_DEVICE: Dict[Tuple[int, int], torch.Tensor] = {}
_NORM_BUF_BY_DEVICE: Dict[Tuple[int, int], torch.Tensor] = {}
_BRIDGE_SCRATCH_BY_DEVICE: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]] = {}
_CPP_WARMED_STREAMS: Set[Tuple[int, int]] = set()
_NATIVE_IMPORT_ATTEMPTED = False
_CARVEOUTS_INIT = False

# Max Split-K partial size for M <= 64:
#   SK=5 * 64 * 8704 = 2,785,280 floats (~11.1 MB)
#   SK=7 * 64 * 6656 = 2,981,888 floats (~11.9 MB)
# Allocate 4M floats (16 MB) to cover any N <= 16384 with SK <= 7 at M <= 64.
_STATIC_PARTIALS_FLOATS = 4 * 1024 * 1024
_STATIC_NORM_MAX_H = 8192
_T4C_MAX_M = min(64, int(os.environ.get("MUSE_TURBO_T4C_MAX_M", "64")))


def _t4c_max_m() -> int:
    val = os.environ.get(
        "BLACKWELL_NVFP4_W4A16_MAX_M",
        os.environ.get("MUSE_TURBO_T4C_MAX_M"),
    )
    if val is not None:
        return max(0, min(64, int(val)))
    return _T4C_MAX_M


def _t4c_attn_bridge_max_m() -> int:
    if os.environ.get("BLACKWELL_NVFP4_ATTN_BRIDGE", "1") == "0":
        return 0
    val = os.environ.get("BLACKWELL_NVFP4_ATTN_BRIDGE_MAX_M")
    if val is not None:
        return max(0, min(64, int(val)))
    return _t4c_max_m()


def _ensure_native_ops_ns() -> Optional[Any]:
    global _NATIVE_IMPORT_ATTEMPTED
    ops = getattr(torch, "ops", None)
    op_ns = getattr(ops, "blackwell_nvfp4", None) if ops is not None else None
    if op_ns is not None and hasattr(op_ns, "w4a16_gemm"):
        return op_ns
    if not _NATIVE_IMPORT_ATTEMPTED:
        _NATIVE_IMPORT_ATTEMPTED = True
        try:
            import blackwell_nvfp4  # noqa: F401
        except Exception:
            pass
    ops = getattr(torch, "ops", None)
    op_ns = getattr(ops, "blackwell_nvfp4", None) if ops is not None else None
    if op_ns is not None and hasattr(op_ns, "w4a16_gemm"):
        return op_ns
    return None


def _require_native_ops_ns(caller: str) -> Any:
    op_ns = _ensure_native_ops_ns()
    if op_ns is None:
        raise RuntimeError(
            f"muse_sm120_t4c.{caller} requires precompiled AOT `blackwell_nvfp4` CUDA ops "
            "(torch.ops.blackwell_nvfp4.w4a16_gemm not found). Install the blackwell_nvfp4 wheel."
        )
    return op_ns


class _AotT4CModule:
    """Thin backward-compatible adapter exposing AOT `torch.ops.blackwell_nvfp4` W4A16 ops."""

    def __init__(self, op_ns: Any) -> None:
        self._ns = op_ns

    def init_carveouts(self) -> None:
        init_fn = getattr(self._ns, "init_carveouts", None)
        if init_fn is not None:
            init_fn()

    def w4a16_gemm(self, *args: Any) -> None:
        self._ns.w4a16_gemm(*args)

    def rmsnorm_w4a16_gemm(self, *args: Any) -> None:
        self._ns.w4a16_rmsnorm_gemm(*args)

    def o_proj_postnorm_res(self, *args: Any) -> None:
        self._ns.w4a16_gemm_postnorm_res(*args)

    def w4a16_gemm_rmsnorm(self, *args: Any) -> None:
        self._ns.w4a16_gemm_rmsnorm(*args)

    def w4a16_gate_up_swiglu(self, *args: Any) -> None:
        self._ns.w4a16_gate_up_swiglu(*args)


def get_t4c_module() -> _AotT4CModule:
    """Return an AOT adapter over `torch.ops.blackwell_nvfp4` (zero TVM-FFI JIT)."""
    return _AotT4CModule(_require_native_ops_ns("get_t4c_module"))


def _dev_index(device: torch.device) -> int:
    if device.index is not None:
        return int(device.index)
    if torch.cuda.is_available():
        return int(torch.cuda.current_device())
    return 0


def _current_stream_ptr(device: torch.device) -> int:
    if device.type != "cuda" or not torch.cuda.is_available():
        return 0
    return int(torch.cuda.current_stream(device).cuda_stream)


def _default_stream_ptr(device: torch.device) -> int:
    if device.type != "cuda" or not torch.cuda.is_available():
        return 0
    return int(torch.cuda.default_stream(device).cuda_stream)


def _is_capturing() -> bool:
    try:
        return bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    except Exception:
        return False


def _tensor_data(t: Any) -> Any:
    return getattr(t, "data", t)


def _tensor_sig(t: Any) -> Optional[Tuple[int, Tuple[int, ...]]]:
    """Return `(data_ptr, shape)` so in-place `.data` swaps / sleep-wake invalidate caches."""
    if t is None:
        return None
    data = getattr(t, "data", t)
    ptr_fn = getattr(data, "data_ptr", None)
    ptr = int(ptr_fn()) if callable(ptr_fn) else id(data)
    shape = getattr(data, "shape", None)
    return (ptr, tuple(shape) if shape is not None else ())


def _is_cpp_scratch_warmed(op_ns: Any, device: torch.device) -> bool:
    """Query unified C++ scratch warmth when available, else local per-stream tracking."""
    idx = _dev_index(device)
    query_fn = getattr(op_ns, "w4a4_is_cpp_scratch_warmed", None)
    if query_fn is not None:
        return bool(query_fn(idx))
    key = (idx, _current_stream_ptr(device))
    with _STATE_LOCK:
        return key in _CPP_WARMED_STREAMS


def _mark_cpp_stream_warmed(device: torch.device) -> None:
    """Record stream warmth only AFTER a C++ composite op or warmup call succeeds."""
    if _is_capturing():
        return
    key = (_dev_index(device), _current_stream_ptr(device))
    with _STATE_LOCK:
        _CPP_WARMED_STREAMS.add(key)


def _get_partials(device: torch.device) -> torch.Tensor:
    idx = _dev_index(device)
    key = (idx, _current_stream_ptr(device))
    with _STATE_LOCK:
        buf = _PARTIALS_BY_DEVICE.get(key)
        if buf is not None:
            return buf
        if _is_capturing():
            default_buf = _PARTIALS_BY_DEVICE.get((idx, _default_stream_ptr(device)))
            if default_buf is not None:
                return default_buf
            raise RuntimeError(
                "muse_sm120_t4c partials pool was not pre-allocated before CUDA graph capture. "
                "Call warmup_t4c(device) on the capture or default stream prior to capture."
            )
    buf = torch.empty((_STATIC_PARTIALS_FLOATS,), dtype=torch.float32, device=device)
    with _STATE_LOCK:
        return _PARTIALS_BY_DEVICE.setdefault(key, buf)


def _get_norm_buf(device: torch.device, m: int, k: int) -> torch.Tensor:
    idx = _dev_index(device)
    key = (idx, _current_stream_ptr(device))
    needed = m * k
    with _STATE_LOCK:
        buf = _NORM_BUF_BY_DEVICE.get(key)
        if buf is None and _is_capturing():
            buf = _NORM_BUF_BY_DEVICE.get((idx, _default_stream_ptr(device)))
    if buf is None:
        if _is_capturing():
            raise RuntimeError(
                "muse_sm120_t4c norm staging buffer was not pre-allocated before CUDA graph capture. "
                "Call warmup_t4c(device) on the capture or default stream prior to capture."
            )
        new_buf = torch.empty((64 * _STATIC_NORM_MAX_H,), dtype=torch.bfloat16, device=device)
        with _STATE_LOCK:
            buf = _NORM_BUF_BY_DEVICE.setdefault(key, new_buf)
    if needed <= buf.numel():
        return buf[:needed].view(m, k)
    return torch.empty((m, k), dtype=torch.bfloat16, device=device)


def _get_bridge_scratch(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return per-(device, stream) static FP4 activation and 128x4 scale pools for Attention-Bridge."""
    idx = _dev_index(device)
    key = (idx, _current_stream_ptr(device))
    with _STATE_LOCK:
        bufs = _BRIDGE_SCRATCH_BY_DEVICE.get(key)
        if bufs is not None:
            return bufs
        if _is_capturing():
            default_bufs = _BRIDGE_SCRATCH_BY_DEVICE.get((idx, _default_stream_ptr(device)))
            if default_bufs is not None:
                return default_bufs
            raise RuntimeError(
                "muse_sm120_t4c Attention-Bridge scratch pool was not pre-allocated before CUDA graph capture. "
                "Call warmup_t4c(device) on the capture or default stream prior to capture."
            )
    bridge_fp4 = torch.empty((64 * (_STATIC_NORM_MAX_H // 2),), dtype=torch.uint8, device=device)
    bridge_sf = torch.zeros((128 * (_STATIC_NORM_MAX_H // 16),), dtype=torch.uint8, device=device)
    bufs = (bridge_fp4, bridge_sf)
    with _STATE_LOCK:
        return _BRIDGE_SCRATCH_BY_DEVICE.setdefault(key, bufs)


def warmup_t4c(device: torch.device) -> None:
    """Set AOT SMEM carveouts and pre-allocate T4C + Attention-Bridge scratch outside capture."""
    global _CARVEOUTS_INIT
    op_ns = _require_native_ops_ns("warmup_t4c")
    with _STATE_LOCK:
        need_carveouts = not _CARVEOUTS_INIT
    if need_carveouts:
        init_fn = getattr(op_ns, "init_carveouts", None)
        if init_fn is not None:
            init_fn()
        with _STATE_LOCK:
            _CARVEOUTS_INIT = True
    idx = _dev_index(device)
    cpp_warm = getattr(op_ns, "w4a4_warmup_cpp_scratch", None)
    if cpp_warm is not None and not _is_capturing():
        cpp_warm(idx)
        cur_ptr = _current_stream_ptr(device)
        def_ptr = _default_stream_ptr(device)
        with _STATE_LOCK:
            _CPP_WARMED_STREAMS.add((idx, cur_ptr))
            _CPP_WARMED_STREAMS.add((idx, def_ptr))
    _get_partials(device)
    _get_norm_buf(device, 64, 6656)
    _get_bridge_scratch(device)


def get_t4c_norm_buf(device: torch.device, m: int, k: int) -> torch.Tensor:
    """Return pre-allocated capture-safe BF16 norm staging buffer [m, k] for inter-layer fusion."""
    return _get_norm_buf(device, m, k)


def get_t4c_input_norm_eps(layer) -> float:
    """Return cached input_layernorm epsilon for a Muse-Glimmer decoder layer."""
    eps = getattr(layer, "_t4c_in_norm_eps", None)
    if eps is None:
        in_norm = layer.input_layernorm
        eps = float(getattr(in_norm, "variance_epsilon", getattr(in_norm, "eps", 1e-5)))
        try:
            layer._t4c_in_norm_eps = eps
        except Exception:
            pass
    return eps


def run_t4c_w4a16(
    x_2d: torch.Tensor,
    w_fp4: torch.Tensor,
    w_sf: torch.Tensor,
    w_global_scale: torch.Tensor,
) -> torch.Tensor:
    op_ns = _require_native_ops_ns("run_t4c_w4a16")
    m = int(x_2d.shape[0])
    n = int(w_fp4.shape[0])
    x_c = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
    partials = _get_partials(x_c.device)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x_c.device)
    op_ns.w4a16_gemm(x_c, w_fp4, w_sf, w_global_scale, partials, out)
    return out


def can_run_t4c_qkv_gate_fused(layer, hidden_states: torch.Tensor) -> bool:
    if (
        hidden_states.ndim != 2
        or hidden_states.dtype != torch.bfloat16
        or not hidden_states.is_cuda
    ):
        return False
    m, k = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    if m < 1 or m > _t4c_max_m() or k != 6656:
        return False

    attn = layer.self_attn
    qkvg = getattr(attn, "qkv_gate_proj", None)
    in_norm = getattr(layer, "input_layernorm", None)
    sig = (
        _tensor_sig(getattr(qkvg, "_t4b_w", None)),
        _tensor_sig(getattr(qkvg, "_t4b_ws", None)),
        _tensor_sig(getattr(qkvg, "_t4b_wgs", None)),
        _tensor_sig(getattr(in_norm, "weight", None)),
    )
    cache = getattr(layer, "_t4c_qkvg_static_cache", None)
    if cache is not None and cache == (qkvg, sig):
        return True

    if not getattr(attn, "fuse_qkv_gate", False):
        return False
    if qkvg is None or getattr(qkvg, "tp_size", 1) != 1 or getattr(qkvg, "bias", None) is not None:
        return False
    if not (
        hasattr(qkvg, "_t4b_w")
        and qkvg._t4b_w.shape == (8704, 3328)
        and qkvg._t4b_ws.shape == (8704, 416)
    ):
        return False
    if in_norm is None or getattr(in_norm, "weight", None) is None or in_norm.weight.dtype != torch.bfloat16:
        return False
    try:
        layer._t4c_qkvg_static_cache = (qkvg, sig)
    except Exception:
        pass
    return True


def run_t4c_rmsnorm_qkv_gate(layer, hidden_states: torch.Tensor) -> torch.Tensor:
    op_ns = _require_native_ops_ns("run_t4c_rmsnorm_qkv_gate")
    x_c = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
    m, k = int(x_c.shape[0]), int(x_c.shape[1])
    qkvg = layer.self_attn.qkv_gate_proj
    in_norm = layer.input_layernorm
    eps = getattr(layer, "_t4c_in_norm_eps", None)
    if eps is None:
        eps = float(getattr(in_norm, "variance_epsilon", getattr(in_norm, "eps", 1e-5)))
        try:
            layer._t4c_in_norm_eps = eps
        except Exception:
            pass
    norm_buf = _get_norm_buf(x_c.device, m, k)
    partials = _get_partials(x_c.device)
    out = torch.empty((m, 8704), dtype=torch.bfloat16, device=x_c.device)
    op_ns.w4a16_rmsnorm_gemm(
        x_c,
        _tensor_data(in_norm.weight),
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
    if m < 1 or m > _t4c_max_m():
        return False

    o_proj = layer.self_attn.o_proj
    post_norm = getattr(layer, "post_attn_norm", None)
    sig = (
        _tensor_sig(getattr(o_proj, "_t4b_w", None)),
        _tensor_sig(getattr(o_proj, "_t4b_ws", None)),
        _tensor_sig(getattr(o_proj, "_t4b_wgs", None)),
        _tensor_sig(getattr(post_norm, "weight", None)),
    )
    cache = getattr(layer, "_t4c_oproj_static_cache", None)
    if cache is not None and cache == (o_proj, sig):
        return True

    if getattr(o_proj, "tp_size", 1) != 1 or getattr(o_proj, "bias", None) is not None:
        return False
    if not (
        hasattr(o_proj, "_t4b_w")
        and o_proj._t4b_w.shape == (6656, 2048)
        and o_proj._t4b_ws.shape == (6656, 256)
    ):
        return False
    try:
        layer._t4c_oproj_static_cache = (o_proj, sig)
    except Exception:
        pass
    return True


def run_t4c_o_proj_postnorm_res(
    layer, attn_out: torch.Tensor, residual: torch.Tensor
) -> torch.Tensor:
    op_ns = _require_native_ops_ns("run_t4c_o_proj_postnorm_res")
    x_c = attn_out if attn_out.is_contiguous() else attn_out.contiguous()
    res_c = residual if residual.is_contiguous() else residual.contiguous()
    o_proj = layer.self_attn.o_proj
    post_norm = layer.post_attn_norm
    eps = getattr(layer, "_t4c_post_attn_eps", None)
    if eps is None:
        eps = float(getattr(post_norm, "variance_epsilon", getattr(post_norm, "eps", 1e-5)))
        try:
            layer._t4c_post_attn_eps = eps
        except Exception:
            pass
    partials = _get_partials(x_c.device)
    out = torch.empty_like(res_c)
    op_ns.w4a16_gemm_postnorm_res(
        x_c,
        o_proj._t4b_w,
        o_proj._t4b_ws,
        o_proj._t4b_wgs,
        _tensor_data(post_norm.weight),
        res_c,
        eps,
        partials,
        out,
    )
    return out


def _has_swizzled_nvfp4_proj(proj: Any, n: int, k: int) -> bool:
    if getattr(proj, "bias", None) is not None or getattr(proj, "weights_padding_cols", 0) != 0:
        return False
    w = getattr(proj, "weight", None)
    w_sf = getattr(proj, "weight_scale_interleaved", None)
    in_s = getattr(proj, "input_scale_inv", None)
    alpha = getattr(proj, "alpha", None)
    if not (
        isinstance(w, torch.Tensor)
        and isinstance(w_sf, torch.Tensor)
        and isinstance(in_s, torch.Tensor)
        and isinstance(alpha, torch.Tensor)
    ):
        return False
    if not (w.is_cuda and w_sf.is_cuda and in_s.is_cuda and alpha.is_cuda):
        return False
    if not (w.is_contiguous() and w_sf.is_contiguous() and w.element_size() == 1 and w_sf.element_size() == 1):
        return False
    if w.shape != (n, k // 2):
        return False
    min_elems = ((n + 127) // 128) * 128 * (k // 16)
    return w_sf.numel() >= min_elems


def can_run_t4c_attn_bridge(layer, attn_out: torch.Tensor, residual: torch.Tensor) -> bool:
    """Check eligibility for Attention-Bridge (1 <= M <= 64): W4A16 o_proj -> W4A4 FFN."""
    max_m = _t4c_attn_bridge_max_m()
    if max_m <= 0:
        return False
    if not (
        isinstance(attn_out, torch.Tensor)
        and isinstance(residual, torch.Tensor)
        and attn_out.ndim == 2
        and residual.ndim == 2
        and attn_out.dtype == torch.bfloat16
        and residual.dtype == torch.bfloat16
        and attn_out.is_cuda
        and residual.is_cuda
    ):
        return False
    m, k_o = int(attn_out.shape[0]), int(attn_out.shape[1])
    h = int(residual.shape[1])
    if m < 1 or m > max_m or int(residual.shape[0]) != m:
        return False
    if h > _STATIC_NORM_MAX_H or (h % 256) != 0 or (k_o % 128) != 0:
        return False

    if os.environ.get("BLACKWELL_NVFP4_CPP_FUSED_MLP", "1") == "0":
        return False
    op_ns = _ensure_native_ops_ns()
    if op_ns is None or not (
        hasattr(op_ns, "w4a16_gemm_postnorm_res_rmsnorm_fp4_quant")
        and hasattr(op_ns, "w4a4_mlp_postnorm_from_fp4_fused_c")
    ):
        return False

    if _is_capturing() and not _is_cpp_scratch_warmed(op_ns, residual.device):
        return False

    o_proj = layer.self_attn.o_proj
    gu = layer.mlp.gate_up_proj
    dn = layer.mlp.down_proj
    post_attn_norm = getattr(layer, "post_attn_norm", None)
    ffn_pre_norm = getattr(layer, "post_attention_layernorm", None)
    post_ffn_norm = getattr(layer, "post_ffn_norm", None)
    sig = (
        _tensor_sig(getattr(o_proj, "_t4b_w", None)),
        _tensor_sig(getattr(o_proj, "_t4b_ws", None)),
        _tensor_sig(getattr(o_proj, "_t4b_wgs", None)),
        _tensor_sig(getattr(post_attn_norm, "weight", None)),
        _tensor_sig(getattr(ffn_pre_norm, "weight", None)),
        _tensor_sig(getattr(post_ffn_norm, "weight", None)),
        _tensor_sig(getattr(gu, "weight", None)),
        _tensor_sig(getattr(gu, "weight_scale_interleaved", None)),
        _tensor_sig(getattr(gu, "input_scale_inv", None)),
        _tensor_sig(getattr(gu, "alpha", None)),
        _tensor_sig(getattr(dn, "weight", None)),
        _tensor_sig(getattr(dn, "weight_scale_interleaved", None)),
        _tensor_sig(getattr(dn, "input_scale_inv", None)),
        _tensor_sig(getattr(dn, "alpha", None)),
    )
    cache = getattr(layer, "_t4c_bridge_static_cache", None)
    if cache is not None and cache == ((h, k_o), o_proj, gu, dn, sig):
        return True

    if getattr(o_proj, "tp_size", 1) != 1 or getattr(o_proj, "bias", None) is not None:
        return False
    w_o = getattr(o_proj, "_t4b_w", None)
    ws_o = getattr(o_proj, "_t4b_ws", None)
    wgs_o = getattr(o_proj, "_t4b_wgs", None)
    if not (
        isinstance(w_o, torch.Tensor)
        and isinstance(ws_o, torch.Tensor)
        and isinstance(wgs_o, torch.Tensor)
        and w_o.is_cuda
        and ws_o.is_cuda
        and wgs_o.is_cuda
        and w_o.is_contiguous()
        and ws_o.is_contiguous()
        and w_o.shape == (h, k_o // 2)
        and ws_o.shape == (h, k_o // 16)
    ):
        return False

    for norm_mod in (post_attn_norm, ffn_pre_norm, post_ffn_norm):
        nw = getattr(norm_mod, "weight", None) if norm_mod is not None else None
        if not (isinstance(nw, torch.Tensor) and nw.is_cuda and nw.dtype == torch.bfloat16 and nw.shape == (h,)):
            return False

    if getattr(dn, "tp_size", 1) != 1 or getattr(gu, "tp_size", 1) != 1:
        return False
    dn_w = getattr(dn, "weight", None)
    if not isinstance(dn_w, torch.Tensor) or dn_w.ndim != 2:
        return False
    i_dim = int(dn_w.shape[1]) * 2
    if i_dim > 32768 or (i_dim % 256) != 0:
        return False
    if not (_has_swizzled_nvfp4_proj(gu, 2 * i_dim, h) and _has_swizzled_nvfp4_proj(dn, h, i_dim)):
        return False

    try:
        layer._t4c_bridge_static_cache = ((h, k_o), o_proj, gu, dn, sig)
    except Exception:
        pass
    return True


def run_t4c_attn_bridge(
    layer,
    attn_out: torch.Tensor,
    residual: torch.Tensor,
    *,
    next_norm_w: Optional[torch.Tensor] = None,
    next_eps: float = 0.0,
    next_norm_out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run Attention-Bridge (1 <= M <= 64) with zero per-layer FP4/SF scratch allocations.

    Chains:
      1. `w4a16_gemm_postnorm_res_rmsnorm_fp4_quant` (o_proj + PostAttnNorm + Res + FFN PreNorm + 128x4 FP4)
      2. `w4a4_mlp_postnorm_from_fp4_fused_c` (GateUp+SwiGLU+FP4 -> DownProj+PostFFNNorm+Res)
    """
    op_ns = _require_native_ops_ns("run_t4c_attn_bridge")
    x_c = attn_out if attn_out.is_contiguous() else attn_out.contiguous()
    res_c = residual if residual.is_contiguous() else residual.contiguous()
    m, h = int(res_c.shape[0]), int(res_c.shape[1])

    o_proj = layer.self_attn.o_proj
    gu = layer.mlp.gate_up_proj
    dn = layer.mlp.down_proj
    post_attn_norm = layer.post_attn_norm
    ffn_pre_norm = layer.post_attention_layernorm
    post_ffn_norm = layer.post_ffn_norm

    eps_triple = getattr(layer, "_t4c_bridge_eps_cache", None)
    if eps_triple is None:
        eps_triple = (
            float(getattr(post_attn_norm, "variance_epsilon", getattr(post_attn_norm, "eps", 1e-5))),
            float(getattr(ffn_pre_norm, "variance_epsilon", getattr(ffn_pre_norm, "eps", 1e-5))),
            float(getattr(post_ffn_norm, "variance_epsilon", getattr(post_ffn_norm, "eps", 1e-5))),
        )
        try:
            layer._t4c_bridge_eps_cache = eps_triple
        except Exception:
            pass
    post_attn_eps, ffn_pre_eps, post_ffn_eps = eps_triple

    partials = _get_partials(res_c.device)
    fp4_pool, sf_pool = _get_bridge_scratch(res_c.device)
    bridge_fp4 = fp4_pool[: m * (h // 2)].view(m, h // 2)
    bridge_sf = sf_pool[: 128 * (h // 16)].view(128, h // 16)
    residual_out = torch.empty_like(res_c)

    op_ns.w4a16_gemm_postnorm_res_rmsnorm_fp4_quant(
        x_c,
        o_proj._t4b_w,
        o_proj._t4b_ws,
        o_proj._t4b_wgs,
        _tensor_data(post_attn_norm.weight),
        res_c,
        post_attn_eps,
        _tensor_data(ffn_pre_norm.weight),
        ffn_pre_eps,
        _tensor_data(gu.input_scale_inv),
        partials,
        residual_out,
        bridge_fp4,
        bridge_sf,
    )

    if next_norm_w is not None and next_norm_out is not None:
        out = op_ns.w4a4_mlp_postnorm_from_fp4_fused_c(
            bridge_fp4,
            bridge_sf,
            residual_out,
            _tensor_data(gu.weight),
            _tensor_data(gu.weight_scale_interleaved),
            _tensor_data(gu.alpha),
            _tensor_data(dn.weight),
            _tensor_data(dn.weight_scale_interleaved),
            _tensor_data(dn.alpha),
            _tensor_data(dn.input_scale_inv),
            _tensor_data(post_ffn_norm.weight),
            post_ffn_eps,
            _tensor_data(next_norm_w),
            float(next_eps),
            next_norm_out,
        )
    else:
        out = op_ns.w4a4_mlp_postnorm_from_fp4_fused_c(
            bridge_fp4,
            bridge_sf,
            residual_out,
            _tensor_data(gu.weight),
            _tensor_data(gu.weight_scale_interleaved),
            _tensor_data(gu.alpha),
            _tensor_data(dn.weight),
            _tensor_data(dn.weight_scale_interleaved),
            _tensor_data(dn.alpha),
            _tensor_data(dn.input_scale_inv),
            _tensor_data(post_ffn_norm.weight),
            post_ffn_eps,
        )
    _mark_cpp_stream_warmed(res_c.device)
    return out


def can_run_t4c_gate_up_swiglu(gate_up_proj, x: torch.Tensor) -> bool:
    if x.ndim != 2 or x.dtype != torch.bfloat16 or not x.is_cuda:
        return False
    m, k = int(x.shape[0]), int(x.shape[1])
    # Clean-RO 256 MiB L2 proved fused GateUp+SwiGLU beats Marlin+SiluAndMul at M <= 16.
    if m < 1 or m > min(16, _t4c_max_m()) or (k % 256) != 0:
        return False

    sig = (
        _tensor_sig(getattr(gate_up_proj, "_t4b_w", None)),
        _tensor_sig(getattr(gate_up_proj, "_t4b_ws", None)),
        _tensor_sig(getattr(gate_up_proj, "_t4b_wgs", None)),
    )
    cache = getattr(gate_up_proj, "_t4c_gu_static_cache", None)
    if cache is not None and cache == (k, sig):
        return True

    if getattr(gate_up_proj, "tp_size", 1) != 1 or getattr(gate_up_proj, "bias", None) is not None:
        return False
    if not hasattr(gate_up_proj, "_t4b_w"):
        return False
    n2 = int(gate_up_proj._t4b_w.shape[0])
    ok = (n2 % 128) == 0 and int(gate_up_proj._t4b_w.shape[1]) == k // 2
    if ok:
        try:
            gate_up_proj._t4c_gu_static_cache = (k, sig)
        except Exception:
            pass
    return ok


def run_t4c_gate_up_swiglu(gate_up_proj, x: torch.Tensor) -> torch.Tensor:
    op_ns = _require_native_ops_ns("run_t4c_gate_up_swiglu")
    x_c = x if x.is_contiguous() else x.contiguous()
    m = int(x_c.shape[0])
    n_out = int(gate_up_proj._t4b_w.shape[0]) // 2
    out = torch.empty((m, n_out), dtype=torch.bfloat16, device=x_c.device)
    op_ns.w4a16_gate_up_swiglu(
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
    if m < 17 or m > min(32, _t4c_max_m()) or (k % 256) != 0:
        return False

    sig = (
        _tensor_sig(getattr(fc_layer, "_t4b_w", None)),
        _tensor_sig(getattr(fc_layer, "_t4b_ws", None)),
        _tensor_sig(getattr(fc_layer, "_t4b_wgs", None)),
        _tensor_sig(getattr(norm_layer, "weight", None)),
    )
    cache = getattr(fc_layer, "_t4c_fc_static_cache", None)
    if cache is not None and cache == (k, norm_layer, sig):
        return True

    if getattr(fc_layer, "tp_size", 1) != 1 or getattr(fc_layer, "bias", None) is not None:
        return False
    if not hasattr(fc_layer, "_t4b_w"):
        return False
    n = int(fc_layer._t4b_w.shape[0])
    if n > _STATIC_NORM_MAX_H or (n % 64) != 0 or int(fc_layer._t4b_w.shape[1]) != k // 2:
        return False
    w = getattr(norm_layer, "weight", None)
    ok = w is not None and w.dtype == torch.bfloat16 and int(w.shape[0]) == n
    if ok:
        try:
            fc_layer._t4c_fc_static_cache = (k, norm_layer, sig)
        except Exception:
            pass
    return ok


def run_t4c_gemm_rmsnorm(fc_layer, norm_layer, x: torch.Tensor) -> torch.Tensor:
    op_ns = _require_native_ops_ns("run_t4c_gemm_rmsnorm")
    x_c = x if x.is_contiguous() else x.contiguous()
    m = int(x_c.shape[0])
    n = int(fc_layer._t4b_w.shape[0])
    eps = getattr(norm_layer, "_t4c_norm_eps", None)
    if eps is None:
        eps = float(getattr(norm_layer, "variance_epsilon", getattr(norm_layer, "eps", 1e-6)))
        try:
            norm_layer._t4c_norm_eps = eps
        except Exception:
            pass
    partials = _get_partials(x_c.device)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x_c.device)
    op_ns.w4a16_gemm_rmsnorm(
        x_c,
        fc_layer._t4b_w,
        fc_layer._t4b_ws,
        fc_layer._t4b_wgs,
        _tensor_data(norm_layer.weight),
        eps,
        partials,
        out,
    )
    return out
