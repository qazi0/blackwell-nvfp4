"""SM120a custom PTX Swap-AB + Split-K NVFP4 (W4A4) FFN and linear runner (1 <= M <= 128).

Supports:
  1. Post-norm fused 4-op FFN (Muse-Glimmer-1.5, Gemma-3):
       post_attention_layernorm + fp4_quant -> gate_up + SwiGLU + fp4_quant -> down_proj + post_ffn_norm + residual
  2. Pre-norm fused 3-op MLP (Qwen3, Qwen2.5, Qwen2, Llama-3, Mistral):
       fp4_quant -> gate_up + SwiGLU + fp4_quant -> down_proj
  3. Standalone Swap-AB + Split-K W4A4 NVFP4 linear (qkv_proj, o_proj, any N % 64 == 0, K % 256 == 0)

Routes 100% directly to precompiled AOT `torch.ops.blackwell_turbo.*` kernels
(zero TVM-FFI JIT compile), preferring single-op C++ composite FFN/MLP entrypoints
(`w4a4_mlp_postnorm_fused_c`, `w4a4_mlp_prenorm_fused_c`) when the active CUDA
stream is warmed or outside graph capture, with capture-safe fallback to the
3-op AOT primitive sequence backed by a per-(device, stream) static scratch pool.
"""

from __future__ import annotations

import os
import threading
from typing import Any, Dict, Optional, Set, Tuple

import torch

_STATE_LOCK = threading.Lock()
_SCRATCH_BY_DEVICE: Dict[Tuple[int, int], Tuple[torch.Tensor, ...]] = {}
_CPP_WARMED_STREAMS: Set[Tuple[int, int]] = set()
_NATIVE_IMPORT_ATTEMPTED = False
_CARVEOUTS_INIT = False

_MAX_M = 128
_MAX_K = 32768
_MAX_PARTIALS_FLOATS = 4 * _MAX_M * 12288  # 24 MB: covers SK <= 4, M <= 128, N <= 12288


def _ensure_native_ops_ns() -> Optional[Any]:
    global _NATIVE_IMPORT_ATTEMPTED
    ops = getattr(torch, "ops", None)
    op_ns = getattr(ops, "blackwell_turbo", None) if ops is not None else None
    if op_ns is not None and hasattr(op_ns, "w4a4_gemm"):
        return op_ns
    if not _NATIVE_IMPORT_ATTEMPTED:
        _NATIVE_IMPORT_ATTEMPTED = True
        try:
            import blackwell_turbo  # noqa: F401
        except Exception:
            pass
    ops = getattr(torch, "ops", None)
    op_ns = getattr(ops, "blackwell_turbo", None) if ops is not None else None
    if op_ns is not None and hasattr(op_ns, "w4a4_gemm"):
        return op_ns
    return None


def _require_native_ops_ns(caller: str) -> Any:
    op_ns = _ensure_native_ops_ns()
    if op_ns is None:
        raise RuntimeError(
            f"muse_sm120_t4a.{caller} requires precompiled AOT `blackwell_turbo` CUDA ops "
            "(torch.ops.blackwell_turbo.w4a4_gemm not found). Install the blackwell_turbo wheel."
        )
    return op_ns


class _AotT4AModule:
    """Thin backward-compatible adapter exposing AOT `torch.ops.blackwell_turbo` W4A4 ops."""

    def __init__(self, op_ns: Any) -> None:
        self._ns = op_ns

    def init_carveouts(self) -> None:
        init_fn = getattr(self._ns, "init_carveouts", None)
        if init_fn is not None:
            init_fn()

    def fused_rmsnorm_fp4_quant(self, *args: Any) -> None:
        self._ns.fused_rmsnorm_fp4_quant(*args)

    def bf16_to_fp4_quant(self, *args: Any) -> None:
        self._ns.bf16_to_fp4_quant(*args)

    def fused_gate_up_swiglu_fp4(self, *args: Any) -> None:
        self._ns.fused_gate_up_swiglu_fp4(*args)

    def down_proj_splitk(self, *args: Any) -> None:
        self._ns.w4a4_gemm(*args)

    def down_proj_splitk_res(self, *args: Any) -> None:
        self._ns.w4a4_gemm_res(*args)

    def down_proj_splitk_postnorm_res(self, *args: Any) -> None:
        self._ns.w4a4_gemm_postnorm_res(*args)


def get_t4a_module() -> _AotT4AModule:
    """Return an AOT adapter over `torch.ops.blackwell_turbo` (zero TVM-FFI JIT)."""
    return _AotT4AModule(_require_native_ops_ns("get_t4a_module"))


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


def _get_scratch(device: torch.device) -> Tuple[torch.Tensor, ...]:
    idx = _dev_index(device)
    stream_ptr = _current_stream_ptr(device)
    key = (idx, stream_ptr)
    with _STATE_LOCK:
        bufs = _SCRATCH_BY_DEVICE.get(key)
        if bufs is not None:
            return bufs
        if _is_capturing():
            default_bufs = _SCRATCH_BY_DEVICE.get((idx, _default_stream_ptr(device)))
            if default_bufs is not None:
                return default_bufs
            raise RuntimeError(
                "muse_sm120_t4a scratch pool was not pre-allocated before CUDA graph capture. "
                "Call warmup_t4a(device) on the capture or default stream prior to capture."
            )
    # Allocate once per (device, stream) outside CUDA graph capture; covers any H <= 8192, I <= 32768, N <= 12288.
    act_fp4 = torch.empty((_MAX_M * (_MAX_K // 2),), dtype=torch.uint8, device=device)
    act_sf = torch.zeros((128 * (_MAX_K // 16),), dtype=torch.uint8, device=device)
    mid_fp4 = torch.empty((_MAX_M * (_MAX_K // 2),), dtype=torch.uint8, device=device)
    mid_sf = torch.zeros((128 * (_MAX_K // 16),), dtype=torch.uint8, device=device)
    partials = torch.empty((_MAX_PARTIALS_FLOATS,), dtype=torch.float32, device=device)
    bufs = (act_fp4, act_sf, mid_fp4, mid_sf, partials)
    with _STATE_LOCK:
        return _SCRATCH_BY_DEVICE.setdefault(key, bufs)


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


def _get_cpp_fused_op(op_name: str, device: torch.device) -> Optional[Any]:
    """Return single-op C++ composite MLP kernel iff safe for the active CUDA stream."""
    if os.environ.get("BLACKWELL_TURBO_CPP_FUSED_MLP", "1") == "0":
        return None
    op_ns = _ensure_native_ops_ns()
    fn = getattr(op_ns, op_name, None) if op_ns is not None else None
    if fn is None:
        return None
    if _is_capturing() and not _is_cpp_scratch_warmed(op_ns, device):
        # C++ get_t4a_cpp_scratch fails closed on unwarmed capture streams; fall back
        # to the 3-op AOT path which reuses pre-allocated default-stream scratch.
        return None
    return fn


def _has_padded_w_sf(layer, n: int, k: int) -> bool:
    """Verify 128-row padded 128x4 swizzled NVFP4 weight scale capacity.

    SM120a sf_offset_128x4 indexes padded 128-row blocks even when N % 128 == 64
    (e.g. N=64, K=256 accesses up to byte 2,039 and requires >= 2,048 bytes).
    """
    w_sf = getattr(layer, "weight_scale_interleaved", None)
    if not isinstance(w_sf, torch.Tensor) or not w_sf.is_cuda or not w_sf.is_contiguous():
        return False
    if w_sf.element_size() != 1:
        return False
    min_elems = ((n + 127) // 128) * 128 * (k // 16)
    return w_sf.numel() >= min_elems


def warmup_t4a(device: torch.device) -> None:
    """Set AOT SMEM carveouts and pre-allocate C++ and Python scratch outside CUDA graph capture."""
    global _CARVEOUTS_INIT
    op_ns = _require_native_ops_ns("warmup_t4a")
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
    _get_scratch(device)


_WIDE_N_THRESHOLD = 8192
_DEFAULT_WIDE_MAX_M = 64


def _t4a_explicit_max_m() -> int | None:
    val = os.environ.get(
        "BLACKWELL_TURBO_MAX_M",
        os.environ.get("SM120_NVFP4_MAX_M", os.environ.get("MUSE_TURBO_T4A_MAX_M")),
    )
    return max(0, min(_MAX_M, int(val))) if val is not None else None


def _t4a_max_m() -> int:
    explicit = _t4a_explicit_max_m()
    return explicit if explicit is not None else _MAX_M


def _t4a_wide_max_m() -> int:
    val = os.environ.get(
        "BLACKWELL_TURBO_W4A4_WIDE_MAX_M",
        os.environ.get("SM120_NVFP4_WIDE_MAX_M"),
    )
    if val is not None:
        return max(0, min(_MAX_M, int(val)))
    return _DEFAULT_WIDE_MAX_M


def _t4a_linear_max_m(n: int) -> int:
    overall = _t4a_max_m()
    if n <= _WIDE_N_THRESHOLD:
        return overall
    return min(overall, _t4a_wide_max_m())


def _t4a_mlp_enabled() -> bool:
    return (
        os.environ.get("SM120_NVFP4_MLP", "0") == "1"
        or os.environ.get("MUSE_TURBO_SM120_MLP_T4A", "0") == "1"
    )


def _t4a_gemm_enabled() -> bool:
    return os.environ.get("SM120_NVFP4_GEMM", "0") == "1"


def can_run_t4a_ffn(layer, x: torch.Tensor) -> bool:
    """Check eligibility for Post-Norm 4-op fused FFN (Muse-Glimmer, Gemma-3)."""
    if x.ndim != 2 or x.dtype != torch.bfloat16 or not x.is_cuda:
        return False
    m, h = int(x.shape[0]), int(x.shape[1])
    if m < 1 or m > _t4a_max_m() or h > 8192 or (h % 256) != 0:
        return False

    gu = layer.mlp.gate_up_proj
    dn = layer.mlp.down_proj
    if getattr(dn, "tp_size", 1) != 1 or getattr(gu, "tp_size", 1) != 1:
        return False
    if getattr(gu, "weights_padding_cols", 0) != 0 or getattr(dn, "weights_padding_cols", 0) != 0:
        return False
    sig = (
        _tensor_sig(getattr(gu, "weight", None)),
        _tensor_sig(getattr(gu, "weight_scale_interleaved", None)),
        _tensor_sig(getattr(gu, "input_scale_inv", None)),
        _tensor_sig(getattr(gu, "alpha", None)),
        _tensor_sig(getattr(dn, "weight", None)),
        _tensor_sig(getattr(dn, "weight_scale_interleaved", None)),
        _tensor_sig(getattr(dn, "input_scale_inv", None)),
        _tensor_sig(getattr(dn, "alpha", None)),
    )
    cache = getattr(layer, "_t4a_ffn_static_cache", None)
    if cache is not None and cache == (h, gu, dn, sig):
        return True

    if not (
        hasattr(gu, "weight_scale_interleaved")
        and hasattr(dn, "weight_scale_interleaved")
        and hasattr(gu, "input_scale_inv")
        and hasattr(dn, "input_scale_inv")
        and getattr(gu, "bias", None) is None
        and getattr(dn, "bias", None) is None
        and gu.weight.is_contiguous()
        and dn.weight.is_contiguous()
    ):
        return False
    i_dim = int(dn.weight.shape[1]) * 2
    if i_dim > _MAX_K or (i_dim % 256) != 0:
        return False
    if gu.weight.shape != (2 * i_dim, h // 2) or dn.weight.shape != (h, i_dim // 2):
        return False
    if not (
        hasattr(gu, "alpha")
        and hasattr(dn, "alpha")
        and _has_padded_w_sf(gu, 2 * i_dim, h)
        and _has_padded_w_sf(dn, h, i_dim)
    ):
        return False
    try:
        layer._t4a_ffn_static_cache = (h, gu, dn, sig)
    except Exception:
        pass
    return True


def _get_ffn_norm_eps(layer) -> Tuple[float, float]:
    eps_pair = getattr(layer, "_t4a_ffn_eps_cache", None)
    if eps_pair is not None:
        return eps_pair
    pre_norm = layer.post_attention_layernorm
    post_norm = layer.post_ffn_norm
    eps_pair = (
        float(getattr(pre_norm, "variance_epsilon", getattr(pre_norm, "eps", 1e-5))),
        float(getattr(post_norm, "variance_epsilon", getattr(post_norm, "eps", 1e-5))),
    )
    try:
        layer._t4a_ffn_eps_cache = eps_pair
    except Exception:
        pass
    return eps_pair


def run_t4a_ffn(
    layer,
    hidden_states: torch.Tensor,
    *,
    next_norm_w: Optional[torch.Tensor] = None,
    next_eps: float = 0.0,
    next_norm_out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run Post-Norm 4-op fused FFN: RMSNorm+FP4 -> GateUp+SwiGLU+FP4 -> DownProj+PostNorm+Residual.

    Prefers single-op C++ `w4a4_mlp_postnorm_fused_c` (zero Python slice/view churn)
    when warmed or outside CUDA graph capture, falling back cleanly to the 3-op AOT
    sequence if capturing on an unwarmed stream.
    """
    x = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
    gu = layer.mlp.gate_up_proj
    dn = layer.mlp.down_proj
    pre_norm = layer.post_attention_layernorm
    post_norm = layer.post_ffn_norm
    pre_eps, post_eps = _get_ffn_norm_eps(layer)

    fused_c = _get_cpp_fused_op("w4a4_mlp_postnorm_fused_c", x.device)
    if fused_c is not None:
        if next_norm_w is not None and next_norm_out is not None:
            out = fused_c(
                x,
                _tensor_data(pre_norm.weight),
                pre_eps,
                _tensor_data(gu.weight),
                _tensor_data(gu.weight_scale_interleaved),
                _tensor_data(gu.alpha),
                _tensor_data(gu.input_scale_inv),
                _tensor_data(dn.weight),
                _tensor_data(dn.weight_scale_interleaved),
                _tensor_data(dn.alpha),
                _tensor_data(dn.input_scale_inv),
                _tensor_data(post_norm.weight),
                post_eps,
                _tensor_data(next_norm_w),
                float(next_eps),
                next_norm_out,
            )
        else:
            out = fused_c(
                x,
                _tensor_data(pre_norm.weight),
                pre_eps,
                _tensor_data(gu.weight),
                _tensor_data(gu.weight_scale_interleaved),
                _tensor_data(gu.alpha),
                _tensor_data(gu.input_scale_inv),
                _tensor_data(dn.weight),
                _tensor_data(dn.weight_scale_interleaved),
                _tensor_data(dn.alpha),
                _tensor_data(dn.input_scale_inv),
                _tensor_data(post_norm.weight),
                post_eps,
            )
        _mark_cpp_stream_warmed(x.device)
        return out

    op_ns = _require_native_ops_ns("run_t4a_ffn")
    m, h = int(x.shape[0]), int(x.shape[1])
    i_dim = int(dn.weight.shape[1]) * 2
    act_fp4_pool, act_sf_pool, mid_fp4_pool, mid_sf_pool, partials = _get_scratch(x.device)
    act_fp4 = act_fp4_pool[: m * (h // 2)].view(m, h // 2)
    act_sf = act_sf_pool[: 128 * (h // 16)].view(128, h // 16)
    mid_fp4 = mid_fp4_pool[: m * (i_dim // 2)].view(m, i_dim // 2)
    mid_sf = mid_sf_pool[: 128 * (i_dim // 16)].view(128, i_dim // 16)

    out = torch.empty_like(x)
    op_ns.fused_rmsnorm_fp4_quant(
        x,
        _tensor_data(pre_norm.weight),
        _tensor_data(gu.input_scale_inv),
        pre_eps,
        act_fp4,
        act_sf,
    )
    op_ns.fused_gate_up_swiglu_fp4(
        act_fp4,
        act_sf,
        _tensor_data(gu.weight),
        _tensor_data(gu.weight_scale_interleaved),
        _tensor_data(gu.alpha),
        _tensor_data(dn.input_scale_inv),
        mid_fp4,
        mid_sf,
    )
    if next_norm_w is not None and next_norm_out is not None and hasattr(
        op_ns, "w4a4_gemm_postnorm_res_next_prenorm"
    ):
        op_ns.w4a4_gemm_postnorm_res_next_prenorm(
            mid_fp4,
            mid_sf,
            _tensor_data(dn.weight),
            _tensor_data(dn.weight_scale_interleaved),
            _tensor_data(dn.alpha),
            _tensor_data(post_norm.weight),
            x,
            post_eps,
            _tensor_data(next_norm_w),
            float(next_eps),
            partials,
            out,
            next_norm_out,
        )
    else:
        op_ns.w4a4_gemm_postnorm_res(
            mid_fp4,
            mid_sf,
            _tensor_data(dn.weight),
            _tensor_data(dn.weight_scale_interleaved),
            _tensor_data(dn.alpha),
            _tensor_data(post_norm.weight),
            x,
            post_eps,
            partials,
            out,
        )
    return out


def can_run_sm120_mlp(mlp, x: torch.Tensor) -> bool:
    """Check eligibility for generic Pre-Norm fused MLP (Qwen3, Qwen2.5, Qwen2, Llama-3, Mistral)."""
    if not _t4a_mlp_enabled():
        return False
    if not isinstance(x, torch.Tensor) or x.ndim != 2 or x.dtype != torch.bfloat16 or not x.is_cuda:
        return False
    m, h = int(x.shape[0]), int(x.shape[1])
    if m < 1 or m > _t4a_max_m() or h > 12288 or (h % 256) != 0:
        return False

    gu = mlp.gate_up_proj
    dn = mlp.down_proj
    if getattr(dn, "tp_size", 1) != 1 or getattr(gu, "tp_size", 1) != 1:
        return False
    if getattr(gu, "weights_padding_cols", 0) != 0 or getattr(dn, "weights_padding_cols", 0) != 0:
        return False
    sig = (
        _tensor_sig(getattr(gu, "weight", None)),
        _tensor_sig(getattr(gu, "weight_scale_interleaved", None)),
        _tensor_sig(getattr(gu, "input_scale_inv", None)),
        _tensor_sig(getattr(gu, "alpha", None)),
        _tensor_sig(getattr(dn, "weight", None)),
        _tensor_sig(getattr(dn, "weight_scale_interleaved", None)),
        _tensor_sig(getattr(dn, "input_scale_inv", None)),
        _tensor_sig(getattr(dn, "alpha", None)),
    )
    cache = getattr(mlp, "_t4a_mlp_static_cache", None)
    if cache is not None and cache == (h, gu, dn, sig):
        return True

    if not (
        hasattr(gu, "weight_scale_interleaved")
        and hasattr(dn, "weight_scale_interleaved")
        and hasattr(gu, "input_scale_inv")
        and hasattr(dn, "input_scale_inv")
        and getattr(gu, "bias", None) is None
        and getattr(dn, "bias", None) is None
        and gu.weight.is_contiguous()
        and dn.weight.is_contiguous()
    ):
        return False
    i_dim = int(dn.weight.shape[1]) * 2
    if i_dim > _MAX_K or (i_dim % 256) != 0:
        return False
    if gu.weight.shape != (2 * i_dim, h // 2) or dn.weight.shape != (h, i_dim // 2):
        return False
    if not (
        hasattr(gu, "alpha")
        and hasattr(dn, "alpha")
        and _has_padded_w_sf(gu, 2 * i_dim, h)
        and _has_padded_w_sf(dn, h, i_dim)
    ):
        return False
    try:
        mlp._t4a_mlp_static_cache = (h, gu, dn, sig)
    except Exception:
        pass
    return True


def run_sm120_mlp(
    mlp,
    hidden_states: torch.Tensor,
    *,
    residual: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run generic Pre-Norm fused MLP: FP4Quant -> GateUp+SwiGLU+FP4 -> DownProj Split-K."""
    x = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
    gu = mlp.gate_up_proj
    dn = mlp.down_proj

    fused_c = _get_cpp_fused_op("w4a4_mlp_prenorm_fused_c", x.device)
    if fused_c is not None:
        if residual is not None:
            res_c = residual if residual.is_contiguous() else residual.contiguous()
            out = fused_c(
                x,
                _tensor_data(gu.weight),
                _tensor_data(gu.weight_scale_interleaved),
                _tensor_data(gu.alpha),
                _tensor_data(gu.input_scale_inv),
                _tensor_data(dn.weight),
                _tensor_data(dn.weight_scale_interleaved),
                _tensor_data(dn.alpha),
                _tensor_data(dn.input_scale_inv),
                res_c,
            )
        else:
            out = fused_c(
                x,
                _tensor_data(gu.weight),
                _tensor_data(gu.weight_scale_interleaved),
                _tensor_data(gu.alpha),
                _tensor_data(gu.input_scale_inv),
                _tensor_data(dn.weight),
                _tensor_data(dn.weight_scale_interleaved),
                _tensor_data(dn.alpha),
                _tensor_data(dn.input_scale_inv),
            )
        _mark_cpp_stream_warmed(x.device)
        return out

    op_ns = _require_native_ops_ns("run_sm120_mlp")
    m, h = int(x.shape[0]), int(x.shape[1])
    i_dim = int(dn.weight.shape[1]) * 2
    act_fp4_pool, act_sf_pool, mid_fp4_pool, mid_sf_pool, partials = _get_scratch(x.device)
    act_fp4 = act_fp4_pool[: m * (h // 2)].view(m, h // 2)
    act_sf = act_sf_pool[: 128 * (h // 16)].view(128, h // 16)
    mid_fp4 = mid_fp4_pool[: m * (i_dim // 2)].view(m, i_dim // 2)
    mid_sf = mid_sf_pool[: 128 * (i_dim // 16)].view(128, i_dim // 16)

    out = torch.empty_like(x)
    op_ns.bf16_to_fp4_quant(x, _tensor_data(gu.input_scale_inv), act_fp4, act_sf)
    op_ns.fused_gate_up_swiglu_fp4(
        act_fp4,
        act_sf,
        _tensor_data(gu.weight),
        _tensor_data(gu.weight_scale_interleaved),
        _tensor_data(gu.alpha),
        _tensor_data(dn.input_scale_inv),
        mid_fp4,
        mid_sf,
    )
    if residual is not None:
        res_c = residual if residual.is_contiguous() else residual.contiguous()
        op_ns.w4a4_gemm_res(
            mid_fp4,
            mid_sf,
            _tensor_data(dn.weight),
            _tensor_data(dn.weight_scale_interleaved),
            _tensor_data(dn.alpha),
            res_c,
            partials,
            out,
        )
    else:
        op_ns.w4a4_gemm(
            mid_fp4,
            mid_sf,
            _tensor_data(dn.weight),
            _tensor_data(dn.weight_scale_interleaved),
            _tensor_data(dn.alpha),
            partials,
            out,
        )
    return out


def can_run_sm120_w4a4_linear(layer, x: torch.Tensor, bias) -> bool:
    """Check eligibility for standalone Swap-AB + Split-K W4A4 NVFP4 GEMM (e.g. qkv_proj, o_proj)."""
    if not _t4a_gemm_enabled() or bias is not None:
        return False
    if not isinstance(x, torch.Tensor) or x.ndim != 2 or x.dtype != torch.bfloat16 or not x.is_cuda:
        return False
    m, k = int(x.shape[0]), int(x.shape[1])
    if getattr(layer, "weights_padding_cols", 0) != 0:
        return False
    n = int(layer.output_size_per_partition)
    if m < 1 or m > _t4a_linear_max_m(n) or k > _MAX_K or (k % 256) != 0:
        return False
    if n > 12288 or (n % 64) != 0:
        return False

    sig = (
        _tensor_sig(getattr(layer, "weight", None)),
        _tensor_sig(getattr(layer, "weight_scale_interleaved", None)),
        _tensor_sig(getattr(layer, "input_scale_inv", None)),
        _tensor_sig(getattr(layer, "alpha", None)),
    )
    cache = getattr(layer, "_t4a_lin_static_cache", None)
    if cache is not None and cache == ((n, k), sig):
        return True

    if layer.weight.shape != (n, k // 2) or not layer.weight.is_contiguous():
        return False
    if not (
        hasattr(layer, "input_scale_inv")
        and hasattr(layer, "alpha")
        and _has_padded_w_sf(layer, n, k)
    ):
        return False
    try:
        layer._t4a_lin_static_cache = ((n, k), sig)
    except Exception:
        pass
    return True


def run_sm120_w4a4_linear(layer, x: torch.Tensor) -> torch.Tensor:
    """Run standalone Swap-AB + Split-K W4A4 NVFP4 GEMM via precompiled AOT ops."""
    op_ns = _require_native_ops_ns("run_sm120_w4a4_linear")
    m, k = int(x.shape[0]), int(x.shape[1])
    n = int(layer.output_size_per_partition)
    x_c = x if x.is_contiguous() else x.contiguous()

    act_fp4_pool, act_sf_pool, _, _, partials = _get_scratch(x_c.device)
    act_fp4 = act_fp4_pool[: m * (k // 2)].view(m, k // 2)
    act_sf = act_sf_pool[: 128 * (k // 16)].view(128, k // 16)

    out = torch.empty((m, n), dtype=torch.bfloat16, device=x_c.device)
    op_ns.bf16_to_fp4_quant(x_c, _tensor_data(layer.input_scale_inv), act_fp4, act_sf)
    op_ns.w4a4_gemm(
        act_fp4,
        act_sf,
        _tensor_data(layer.weight),
        _tensor_data(layer.weight_scale_interleaved),
        _tensor_data(layer.alpha),
        partials,
        out,
    )
    return out
