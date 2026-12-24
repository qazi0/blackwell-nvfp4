"""SGLang `HookRegistry` linear quantization hooks for ModelOpt NVFP4 & NVFP4A16."""

from __future__ import annotations

import ast
import importlib
import importlib.util
import logging
import os
import sys
import threading
from typing import Optional

import torch

from ...ops.w4a4 import w4a4_linear
from ...ops.w4a8 import w4a8_linear
from ...ops.w4a16 import w4a16_linear
from ...workspace import T4A_MAX_K, T4A_MAX_M, is_sm120_device, warmup

logger = logging.getLogger(__name__)
_LOGGED_EVENTS: set[str] = set()
_SM120_DEV_CACHE: dict[tuple[str, int, int], bool] = {}
_WARMED_VOCAB_TOPK_DEVS: set[int] = set()
_WARMED_CPP_MLP_DEVS: set[int] = set()
_BF16_TO_FP4_LARGE_M_OK: Optional[bool] = None
_A16_CUBLASLT_LOCK = threading.Lock()
_A16_CUBLASLT_SCRATCH: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_A16_CUBLASLT_RETIRED_REFS: list[torch.Tensor] = []
_PREWARMED_CUBLASLT_SHAPES: set[tuple[int, int, int, int]] = set()
_A16_CUBLASLT_WARMED_SHAPES = _PREWARMED_CUBLASLT_SHAPES
_DYN_AMAX_WARMED_STREAMS: set[tuple[int, int]] = set()
_DEFAULT_PREFILL_PREWARM_MS: tuple[int, ...] = (512, 4096, 8192)
_DEFAULT_LM_HEAD_PREWARM_MS: tuple[int, ...] = (64, 112, 128)


def _is_sm120_cached(device: torch.device) -> bool:
    idx = 0 if device.index is None else int(device.index)
    key = (device.type, idx, id(is_sm120_device))
    res = _SM120_DEV_CACHE.get(key)
    if res is None:
        res = bool(is_sm120_device(device))
        _SM120_DEV_CACHE[key] = res
    return res


def _warmup_worker_v03_ops(
    device: torch.device,
    *,
    include_vocab_topk: bool = False,
    include_cpp_mlp: bool = False,
) -> None:
    """Warm up worker-side CUDA scratch ONCE per GPU device during weight loading.

    Never called inside `register_linear_hooks()` so parent HTTP server, tokenizer, and
    detokenizer processes NEVER create CUDA contexts or steal VRAM under CUDA_MODULE_LOADING=EAGER.
    """
    if device.type != "cuda":
        return
    dev_idx = 0 if device.index is None else int(device.index)
    if include_vocab_topk and dev_idx not in _WARMED_VOCAB_TOPK_DEVS and _has_native_op("vocab_topk_warmup"):
        vtopk_mod = _try_import_v03_op("vocab_topk")
        if vtopk_mod is not None and hasattr(vtopk_mod, "vocab_topk_warmup"):
            try:
                vtopk_mod.vocab_topk_warmup()
                _WARMED_VOCAB_TOPK_DEVS.add(dev_idx)
            except Exception:
                pass
    if include_cpp_mlp and dev_idx not in _WARMED_CPP_MLP_DEVS and _has_native_op("w4a4_warmup_cpp_scratch"):
        w4a4_mod = _try_import_v03_op("w4a4")
        if w4a4_mod is not None and hasattr(w4a4_mod, "w4a4_warmup_cpp_scratch"):
            try:
                w4a4_mod.w4a4_warmup_cpp_scratch(dev_idx)
                _WARMED_CPP_MLP_DEVS.add(dev_idx)
            except Exception:
                pass


def _log_once(tag: str, msg: str, *args) -> None:
    if tag not in _LOGGED_EVENTS:
        _LOGGED_EVENTS.add(tag)
        logger.info("[blackwell-nvfp4] " + msg, *args)


def _flag(name: str, legacy: str = "", default: str = "1") -> bool:
    val = os.environ.get(name)
    if val is None and legacy:
        val = os.environ.get(legacy)
    if val is None:
        val = default
    return val.strip().lower() in ("1", "true", "yes", "on")


def _try_import_v03_op(mod_name: str):
    """Lazily import a v0.3 ops submodule so CPU/minimal stub environments never fail."""
    full_name = f"blackwell_nvfp4.ops.{mod_name}"
    try:
        import importlib
        import sys

        mod = sys.modules.get(full_name)
        if mod is not None:
            return mod
        return importlib.import_module(full_name)
    except Exception:
        return None


def _has_native_op(op_name: str) -> bool:
    ns = getattr(getattr(torch, "ops", None), "blackwell_nvfp4", None)
    return ns is not None and hasattr(ns, op_name)


def _select_cublaslt_min_m() -> int:
    raw = os.environ.get("BLACKWELL_NVFP4_CUBLASLT_MIN_M", "129")
    try:
        return max(129, int(raw))
    except ValueError:
        return 129


def _select_a16_cublaslt_min_m(n_part: int) -> int:
    if n_part >= 100000:
        raw = os.environ.get("BLACKWELL_NVFP4_A16_CUBLASLT_LM_HEAD_MIN_M", "64")
        try:
            return max(16, int(raw))
        except ValueError:
            return 64
    raw = os.environ.get("BLACKWELL_NVFP4_A16_CUBLASLT_MIN_M", "129")
    try:
        return max(16, int(raw))
    except ValueError:
        return 129


def swizzle_nvfp4_scale_128x4(w_sf_rm: torch.Tensor) -> torch.Tensor:
    """Convert row-major `[N, K // 16]` NVFP4 UE4M3 scales into 128x4 swizzled layout.

    Exact byte-offset match with `blackwell_nvfp4.ops.cublaslt_nvfp4.sf_offset_128x4`:
      block_n * (128 * K_sf_pad) + (block_k << 9) + (r_mod32 << 4) + (r_div32 << 2) + g_mod4.
    """
    sf_u8 = w_sf_rm.contiguous().view(torch.uint8)
    n_rows, k_sf = int(sf_u8.shape[0]), int(sf_u8.shape[1])
    n_pad = ((n_rows + 127) // 128) * 128
    k_sf_pad = ((k_sf + 3) // 4) * 4
    if n_pad != n_rows or k_sf_pad != k_sf:
        padded = torch.zeros((n_pad, k_sf_pad), dtype=torch.uint8, device=sf_u8.device)
        padded[:n_rows, :k_sf] = sf_u8
    else:
        padded = sf_u8
    return (
        padded.view(n_pad // 128, 4, 32, k_sf_pad // 4, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .view(n_pad, k_sf_pad)
    )


def compute_dynamic_nvfp4_scales(
    x_2d: torch.Tensor,
    w_global_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute device-only dynamic activation `scale_inv` and cuBLASLt `alpha` (zero host sync).

    ModelOpt W4A16_NVFP4 stores `W_real = (W_e2m1 * W_sf) * w_global_scale` (verified in
    `sm120_w4a16_swapab.cuh` and `sm120_w4a8_gemm.cuh`). `bf16_to_fp4_quant` encodes
    `x_q * x_sf = x_2d * scale_inv`, so setting `scale_inv = (448.0 * 6.0) / safe_amax`
    and `alpha = (safe_amax / (448.0 * 6.0)) * w_global_scale` yields exact cancellation:
      `alpha * (x_q * x_sf) @ (W_q * W_sf)^T = x_2d @ W_real^T`.
    """
    amax = x_2d.abs().amax().to(torch.float32)
    safe_amax = amax.clamp(min=1.0e-12)
    scale_inv = ((448.0 * 6.0) / safe_amax).reshape(1)
    act_global_scale = safe_amax * (1.0 / (448.0 * 6.0))
    alpha = (act_global_scale * w_global_scale.reshape(1).to(torch.float32)).reshape(1)
    return scale_inv, alpha


def _a16_stream_key(device: torch.device) -> tuple[int, int]:
    dev_idx = 0 if device.index is None else int(device.index)
    if device.type != "cuda" or not torch.cuda.is_available():
        return (dev_idx, 0)
    return (dev_idx, int(torch.cuda.current_stream(device).cuda_stream))


def _a16_default_stream_key(device: torch.device) -> tuple[int, int]:
    dev_idx = 0 if device.index is None else int(device.index)
    if device.type != "cuda" or not torch.cuda.is_available():
        return (dev_idx, 0)
    return (dev_idx, int(torch.cuda.default_stream(device).cuda_stream))


def _select_cublaslt_prewarm_ms(n_part: int) -> tuple[int, ...]:
    if n_part >= 100000:
        env_key = "BLACKWELL_NVFP4_CUBLASLT_PREWARM_LM_HEAD_MS"
        default_ms = _DEFAULT_LM_HEAD_PREWARM_MS
    else:
        env_key = "BLACKWELL_NVFP4_CUBLASLT_PREWARM_MS"
        default_ms = _DEFAULT_PREFILL_PREWARM_MS
    raw = os.environ.get(env_key, "").strip()
    if not raw:
        return default_ms
    parsed: list[int] = []
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        try:
            v = int(tok)
            if v >= 1:
                parsed.append(v)
        except ValueError:
            continue
    return tuple(parsed) if parsed else default_ms


def _get_a16_cublaslt_act_scratch(
    device: torch.device,
    m: int,
    k: int,
    *,
    need_zero_pad: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return reusable per-(device, stream) `(act_fp4, act_sf, alpha_buf)` scratch views.

    Zero-Memset contract: NEVER calls `torch.zeros` or `.zero_()` when `m % 128 == 0`, when
    `m > 128` (where `bf16_to_fp4_quant` zeroes padded rows `[m, m_pad)` in-kernel), or when
    `need_zero_pad=False` (where `bf16_to_fp4_dynamic_quant` zeroes padded rows in-kernel for
    all M >= 1). Only zeroes the single 128-row scale tile in legacy fallback when
    `need_zero_pad and (m % 128) != 0 and m < 128`.
    """
    m_pad = ((m + 127) // 128) * 128
    k_sf_pad = (((k // 16) + 3) // 4) * 4
    req_fp4 = m * (k // 2)
    req_sf = m_pad * k_sf_pad
    must_zero = bool(need_zero_pad and (m % 128) != 0 and m < 128)
    capturing = bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    key = _a16_stream_key(device)
    bufs = _A16_CUBLASLT_SCRATCH.get(key)
    if bufs is not None and bufs[0].numel() >= req_fp4 and bufs[1].numel() >= req_sf:
        act_fp4 = bufs[0][:req_fp4].view(m, k // 2)
        act_sf = bufs[1][:req_sf].view(m_pad, k_sf_pad)
        if must_zero:
            act_sf.zero_()
        return act_fp4, act_sf, bufs[2]
    if capturing:
        act_fp4 = torch.empty((m, k // 2), dtype=torch.uint8, device=device)
        act_sf = (
            torch.zeros((m_pad, k_sf_pad), dtype=torch.uint8, device=device)
            if must_zero
            else torch.empty((m_pad, k_sf_pad), dtype=torch.uint8, device=device)
        )
        alpha_buf = (
            bufs[2]
            if bufs is not None
            else torch.empty((1,), dtype=torch.float32, device=device)
        )
        return act_fp4, act_sf, alpha_buf
    with _A16_CUBLASLT_LOCK:
        bufs = _A16_CUBLASLT_SCRATCH.get(key)
        # Pre-size default pool to cover M=8192 on wide K up to 20480 (80 MB fp4 + 10 MB sf)
        # so prefill chunks never reallocate after prefill CUDA graph capture. If a larger
        # shape ever grows the pool, pin the replaced tensors in _A16_CUBLASLT_RETIRED_REFS
        # so any CUDA graph that captured their raw data_ptr() can never hit a use-after-free.
        cap_fp4 = max(req_fp4, 8192 * 10240)
        cap_sf = max(req_sf, 8192 * 1280)
        if bufs is None or bufs[0].numel() < req_fp4 or bufs[1].numel() < req_sf:
            if bufs is not None and bufs[0].numel() >= req_fp4:
                fp4_buf = bufs[0]
            else:
                if bufs is not None:
                    _A16_CUBLASLT_RETIRED_REFS.append(bufs[0])
                fp4_buf = torch.empty((cap_fp4,), dtype=torch.uint8, device=device)
            if bufs is not None and bufs[1].numel() >= req_sf:
                sf_buf = bufs[1]
            else:
                if bufs is not None:
                    _A16_CUBLASLT_RETIRED_REFS.append(bufs[1])
                sf_buf = torch.empty((cap_sf,), dtype=torch.uint8, device=device)
            alpha_buf = (
                bufs[2]
                if bufs is not None
                else torch.empty((1,), dtype=torch.float32, device=device)
            )
            bufs = (fp4_buf, sf_buf, alpha_buf)
            _A16_CUBLASLT_SCRATCH[key] = bufs
    act_fp4 = bufs[0][:req_fp4].view(m, k // 2)
    act_sf = bufs[1][:req_sf].view(m_pad, k_sf_pad)
    if must_zero:
        act_sf.zero_()
    return act_fp4, act_sf, bufs[2]


def prewarm_cublaslt_layer_shapes(
    device: torch.device,
    n_part: int,
    k_part: int,
    *,
    w_fp4: Optional[torch.Tensor] = None,
    w_sf_swiz: Optional[torch.Tensor] = None,
    alpha_or_wgs: Optional[torch.Tensor] = None,
    clt_mod=None,
    m_buckets: Optional[tuple[int, ...]] = None,
    preallocate_scratch: bool = True,
) -> int:
    """Pre-warm cuBLASLt NVFP4 heuristics once per unique `(device, M, N, K)` outside capture.

    Deduplicates across all identical transformer layers via `_PREWARMED_CUBLASLT_SHAPES` so a
    52-layer model warms each unique `(M, N, K)` shape exactly once (< 10 ms total). Prefers
    zero-allocation `cublaslt_nvfp4_prewarm_shapes(device, shapes)` when present, falling back
    to one warm `cublaslt_nvfp4_gemm` call per unique missing shape otherwise.
    """
    if not _flag("BLACKWELL_NVFP4_CUBLASLT_PREWARM", "", "1"):
        return 0
    if (n_part % 16) != 0 or (k_part % 64) != 0 or n_part < 16 or k_part < 64:
        return 0
    is_cuda_dev = (device.type == "cuda") or (w_fp4 is not None and bool(w_fp4.is_cuda))
    if not is_cuda_dev:
        return 0
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return 0
    if clt_mod is None:
        clt_mod = _try_import_v03_op("cublaslt_nvfp4")
        if clt_mod is None:
            return 0

    dev_idx = 0 if device.index is None else int(device.index)
    buckets = tuple(m_buckets) if m_buckets is not None else _select_cublaslt_prewarm_ms(n_part)
    if not buckets:
        return 0

    with _A16_CUBLASLT_LOCK:
        missing_ms = [
            int(m)
            for m in buckets
            if (dev_idx, int(m), int(n_part), int(k_part)) not in _PREWARMED_CUBLASLT_SHAPES
        ]
        if not missing_ms:
            return 0
        for m_int in missing_ms:
            _PREWARMED_CUBLASLT_SHAPES.add((dev_idx, m_int, int(n_part), int(k_part)))

    if preallocate_scratch and device.type == "cuda":
        try:
            _get_a16_cublaslt_act_scratch(
                device,
                min(max(max(missing_ms), 8192), 8192),
                min(int(k_part), 32768),
                need_zero_pad=False,
            )
        except Exception:
            pass
    if device.type == "cuda" and _has_native_op("w4a4_warmup_cpp_scratch"):
        try:
            torch.ops.blackwell_nvfp4.w4a4_warmup_cpp_scratch(dev_idx)
            skey = _a16_stream_key(device)
            dkey = _a16_default_stream_key(device)
            with _A16_CUBLASLT_LOCK:
                _DYN_AMAX_WARMED_STREAMS.add(skey)
                _DYN_AMAX_WARMED_STREAMS.add(dkey)
        except Exception:
            pass

    shapes = [(m_int, int(n_part), int(k_part)) for m_int in missing_ms]
    warmed_ok: set[tuple[int, int, int, int]] = set()
    try:
        prewarm_fn = getattr(clt_mod, "cublaslt_nvfp4_prewarm_shapes", None)
        use_fast_prewarm = prewarm_fn is not None and (
            _has_native_op("cublaslt_nvfp4_prewarm_shapes")
            or _has_native_op("cublaslt_nvfp4_prewarm")
            or _has_native_op("cublaslt_nvfp4_prewarm_shape")
            or not getattr(clt_mod, "__file__", None)
        )
        if use_fast_prewarm:
            ret = prewarm_fn(device, shapes)
            # Treat ret >= 0 (including 0 when another caller like muse_glimmer.py already
            # populated C++ algo_cache) as cached; only ret < 0 signals skipped/unsupported.
            if ret is None or int(ret) >= 0:
                for m_int in missing_ms:
                    warmed_ok.add((dev_idx, m_int, int(n_part), int(k_part)))
                return len(warmed_ok)

        if (
            w_fp4 is not None
            and w_sf_swiz is not None
            and alpha_or_wgs is not None
            and w_fp4.is_cuda
        ):
            alpha = alpha_or_wgs.reshape(1).to(torch.float32).contiguous()
            has_dyn = _has_native_op("bf16_to_fp4_dynamic_quant")
            for m_int in missing_ms:
                act_fp4, act_sf, _ = _get_a16_cublaslt_act_scratch(
                    w_fp4.device, m_int, int(k_part), need_zero_pad=(m_int < 128 and not has_dyn)
                )
                if clt_mod.can_run_cublaslt_nvfp4_gemm(act_fp4, act_sf, w_fp4, w_sf_swiz, min_m=1):
                    out_tmp = clt_mod.cublaslt_nvfp4_gemm(act_fp4, act_sf, w_fp4, w_sf_swiz, alpha)
                    del out_tmp
                    warmed_ok.add((dev_idx, m_int, int(n_part), int(k_part)))
    except Exception:
        pass
    finally:
        failed = {(dev_idx, m_int, int(n_part), int(k_part)) for m_int in missing_ms} - warmed_ok
        if failed:
            with _A16_CUBLASLT_LOCK:
                _PREWARMED_CUBLASLT_SHAPES.difference_update(failed)
    return len(warmed_ok)


def _prewarm_a16_cublaslt_lm_head_shapes(
    w_fp4: torch.Tensor,
    w_sf_swiz: torch.Tensor,
    w_global_scale: torch.Tensor,
    clt_mod,
) -> None:
    """Pre-warm cuBLASLt heuristics for decode/verify M buckets (64, 112, 128) on lm_head."""
    if not w_fp4.is_cuda:
        return
    n, k = int(w_fp4.shape[0]), int(w_fp4.shape[1]) * 2
    prewarm_cublaslt_layer_shapes(
        w_fp4.device,
        n,
        k,
        w_fp4=w_fp4,
        w_sf_swiz=w_sf_swiz,
        alpha_or_wgs=w_global_scale,
        clt_mod=clt_mod,
        m_buckets=_select_cublaslt_prewarm_ms(max(n, 100000)),
    )


def run_a16_dynamic_cublaslt_nvfp4(
    x_2d: torch.Tensor,
    w_fp4: torch.Tensor,
    w_sf_swiz: torch.Tensor,
    w_global_scale: torch.Tensor,
    *,
    min_m: int = 1,
) -> Optional[torch.Tensor]:
    """Execute zero-sync Dynamic-AMAX BF16->NVFP4 + CUDA 13.4+ cuBLASLt NVFP4 GEMM on W4A16 weights."""
    has_dyn = _has_native_op("bf16_to_fp4_dynamic_quant")
    if not (
        x_2d.is_cuda
        and x_2d.dtype == torch.bfloat16
        and (has_dyn or _has_native_op("bf16_to_fp4_quant"))
        and _has_native_op("cublaslt_nvfp4_gemm")
    ):
        return None
    clt_mod = _try_import_v03_op("cublaslt_nvfp4")
    if clt_mod is None:
        return None
    m, k = int(x_2d.shape[0]), int(x_2d.shape[1])
    n = int(w_fp4.shape[0])
    if m < int(min_m) or (k % 64) != 0 or (n % 16) != 0 or int(w_fp4.shape[1]) != (k // 2):
        return None
    dev_idx = 0 if x_2d.device.index is None else int(x_2d.device.index)
    shape_key = (dev_idx, m, n, k)
    capturing = bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    skey = _a16_stream_key(x_2d.device)
    with _A16_CUBLASLT_LOCK:
        shape_warmed = shape_key in _PREWARMED_CUBLASLT_SHAPES
        dyn_warmed = skey in _DYN_AMAX_WARMED_STREAMS
    if capturing and not shape_warmed:
        return None

    x_c = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
    use_dyn = has_dyn and ((not capturing) or dyn_warmed)
    if use_dyn:
        # Single-op 2-stage PDL dynamic-AMAX quantizer: zero AbsFunctor, zero reduce,
        # zero Memset (zeroes padded scale rows [M, M_pad) in-kernel), zero temp allocs.
        act_fp4, act_sf, alpha = _get_a16_cublaslt_act_scratch(
            x_c.device, m, k, need_zero_pad=False
        )
        wgs_f32 = (
            w_global_scale
            if (
                w_global_scale.dtype == torch.float32
                and w_global_scale.ndim == 1
                and w_global_scale.numel() == 1
                and w_global_scale.is_contiguous()
            )
            else w_global_scale.reshape(1).to(torch.float32).contiguous()
        )
        torch.ops.blackwell_nvfp4.bf16_to_fp4_dynamic_quant(
            x_c, wgs_f32, act_fp4, act_sf, alpha
        )
        if not capturing and skey not in _DYN_AMAX_WARMED_STREAMS:
            with _A16_CUBLASLT_LOCK:
                _DYN_AMAX_WARMED_STREAMS.add(skey)
    else:
        scale_inv, alpha = compute_dynamic_nvfp4_scales(x_c, w_global_scale)
        act_fp4, act_sf, _ = _get_a16_cublaslt_act_scratch(
            x_c.device, m, k, need_zero_pad=(m < 128)
        )
        torch.ops.blackwell_nvfp4.bf16_to_fp4_quant(x_c, scale_inv, act_fp4, act_sf)
    if not clt_mod.can_run_cublaslt_nvfp4_gemm(act_fp4, act_sf, w_fp4, w_sf_swiz, min_m=1):
        return None
    out = clt_mod.cublaslt_nvfp4_gemm(act_fp4, act_sf, w_fp4, w_sf_swiz, alpha)
    if not capturing and not shape_warmed:
        with _A16_CUBLASLT_LOCK:
            _PREWARMED_CUBLASLT_SHAPES.add(shape_key)
    return out


def _screened_lmhead_mode() -> str:
    raw = os.environ.get("BLACKWELL_NVFP4_SCREENED_LMHEAD")
    if raw is None or raw == "off" or raw == "0":
        return "off"
    low = raw.strip().lower()
    if low in ("1", "true", "yes", "on"):
        return "ec_screen"
    if low == "csv":
        return "csv_decode"
    return low


def _select_csv_decode_max_m() -> int:
    raw = os.environ.get("BLACKWELL_NVFP4_CSV_DECODE_MAX_M", "8")
    try:
        return max(1, min(64, int(raw)))
    except ValueError:
        return 8


def _get_csv_lmhead_scratch(
    lm_head_module: torch.nn.Module,
    device: torch.device,
    m: int,
    c: int,
) -> Optional[dict[str, torch.Tensor]]:
    """Return reusable CUDA-graph-safe scratch for `csv_decode_lmhead` (zero per-step allocs)."""
    cache = getattr(lm_head_module, "_bw_csv_scratch_cache", None)
    dev_idx = 0 if device.index is None else int(device.index)
    is_cuda = device.type == "cuda" and torch.cuda.is_available()
    stream_id = int(torch.cuda.current_stream(device).cuda_stream) if is_cuda else 0
    key = (dev_idx, stream_id, m, c)
    if isinstance(cache, dict):
        buf = cache.get(key)
        if buf is not None:
            return buf
    capturing = bool(is_cuda and torch.cuda.is_current_stream_capturing())
    if capturing:
        return None
    buf = {
        "x_norm": torch.empty((m,), dtype=torch.float32, device=device),
        "seed_best_id": torch.empty((m,), dtype=torch.int32, device=device),
        "seed_best_logit": torch.empty((m,), dtype=torch.float32, device=device),
        "active_mask": torch.empty((m, c), dtype=torch.uint8, device=device),
        "cluster_best_id": torch.empty((m, c), dtype=torch.int32, device=device),
        "cluster_best_logit": torch.empty((m, c), dtype=torch.float32, device=device),
        "out_token": torch.empty((m,), dtype=torch.int32, device=device),
        "out_logit": torch.empty((m,), dtype=torch.float32, device=device),
        "num_active_clusters": torch.empty((m,), dtype=torch.int32, device=device),
    }
    if not isinstance(cache, dict):
        cache = {}
        try:
            lm_head_module._bw_csv_scratch_cache = cache
        except Exception:
            return buf
    cache[key] = buf
    return buf


def apply_vocab_topk_or_screened_lmhead(
    hidden_or_logits: torch.Tensor,
    *,
    lm_head_module: Optional[torch.nn.Module] = None,
    softcap: float = 0.0,
    logit_scale: float = 1.0,
    seed_reordered_ids: Optional[torch.Tensor] = None,
    max_vocab_size: Optional[int] = None,
):
    """Dispatch opt-in EC-Screen/CSV-Decode screened lm_head or bit-exact logit_softcap_topk64.

    When `lm_head_module` is provided, `hidden_or_logits` is treated strictly as hidden states
    `[M, H]` and this helper NEVER falls through to `logit_softcap_topk64` (returns `None` when
    screened lm_head is off or unprepared). Only when `lm_head_module is None` (pre-computed
    logits `[M, V]`) is `logit_softcap_topk64` eligible.
    """
    if lm_head_module is not None:
        mode = _screened_lmhead_mode()
        if mode in ("ec_screen", "csv_decode"):
            if getattr(lm_head_module, "bias", None) is not None or float(logit_scale) <= 0.0:
                return None
            scr_mod = _try_import_v03_op("screened_lmhead")
            if (
                scr_mod is not None
                and hidden_or_logits.ndim == 2
                and hidden_or_logits.dtype == torch.bfloat16
            ):
                if (
                    mode == "ec_screen"
                    and _has_native_op("ec_screen_lmhead")
                    and hasattr(lm_head_module, "_bw_ec_w_fp4")
                ):
                    m, h = int(hidden_or_logits.shape[0]), int(hidden_or_logits.shape[1])
                    v = int(lm_head_module.weight.shape[0])
                    if (max_vocab_size is None or v <= int(max_vocab_size)) and scr_mod.is_ec_screen_eligible(m, v, h):
                        _log_once(
                            "sglang_ec_screen",
                            "Dispatched certified exact EC-Screen lm_head (M=%d, V=%d, H=%d).",
                            m,
                            v,
                            h,
                        )
                        return scr_mod.ec_screen_lmhead(
                            hidden_or_logits,
                            lm_head_module.weight.data,
                            lm_head_module._bw_ec_w_fp4,
                            lm_head_module._bw_ec_w_sf,
                            lm_head_module._bw_ec_w_global_scale,
                            lm_head_module._bw_ec_e_norms,
                            lm_head_module._bw_ec_w_norms,
                        )
                if (
                    mode == "csv_decode"
                    and _has_native_op("csv_decode_lmhead")
                    and hasattr(lm_head_module, "_bw_csv_centroids")
                ):
                    m, h = int(hidden_or_logits.shape[0]), int(hidden_or_logits.shape[1])
                    v = int(lm_head_module._bw_csv_w_reordered.shape[0])
                    c = int(lm_head_module._bw_csv_centroids.shape[0])
                    if (
                        m <= _select_csv_decode_max_m()
                        and (max_vocab_size is None or v <= int(max_vocab_size))
                        and scr_mod.is_csv_decode_eligible(m, v, h, c)
                    ):
                        _log_once(
                            "sglang_csv_decode",
                            "Dispatched certified exact CSV-Decode lm_head (M=%d, V=%d, C=%d).",
                            m,
                            v,
                            c,
                        )
                        csv_scratch = _get_csv_lmhead_scratch(
                            lm_head_module, hidden_or_logits.device, m, c
                        )
                        return scr_mod.csv_decode_lmhead(
                            hidden_or_logits,
                            lm_head_module._bw_csv_w_reordered,
                            lm_head_module._bw_csv_centroids,
                            lm_head_module._bw_csv_radii,
                            lm_head_module._bw_csv_offsets,
                            lm_head_module._bw_csv_orig_ids,
                            is_nvfp4=bool(getattr(lm_head_module, "_bw_csv_is_nvfp4", False)),
                            w_sf_reordered=getattr(lm_head_module, "_bw_csv_w_sf_reordered", None),
                            w_global_scale=getattr(lm_head_module, "_bw_csv_w_global_scale", None),
                            seed_reordered_ids=seed_reordered_ids,
                            scratch=csv_scratch,
                        )
        # Never run logit_softcap_topk64 on hidden states when lm_head_module was passed.
        return None

    if _flag("BLACKWELL_NVFP4_VOCAB_TOPK", "", "1"):
        vtopk_mod = _try_import_v03_op("vocab_topk")
        if vtopk_mod is not None and vtopk_mod.can_run_logit_softcap_topk64(
            hidden_or_logits, softcap=softcap, logit_scale=logit_scale
        ):
            _log_once(
                "sglang_vocab_topk64",
                "Dispatched SM120a zero-tanhf logit_softcap_topk64 (shape=%s, softcap=%.1f).",
                tuple(hidden_or_logits.shape),
                float(softcap),
            )
            return vtopk_mod.logit_softcap_topk64(
                hidden_or_logits, softcap=softcap, logit_scale=logit_scale
            )
    return None


def _capture_rowmajor_probes(w: torch.Tensor) -> Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Snapshot 3 small slices of [N, K] 8-bit weight before process_weights_after_loading.

    Comparing these slices after process_weights_after_loading mathematically proves whether
    SGLang preserved [N, K] row-major layout or transposed [K, N] / repacked the weights
    (eliminating silent W^T corruption on square N == K layers such as 4096x4096 o_proj).
    """
    try:
        if not (isinstance(w, torch.Tensor) and w.ndim == 2 and w.element_size() == 1 and w.is_contiguous()):
            return None
        n, k = int(w.shape[0]), int(w.shape[1])
        if n < 2 or k < 2:
            return None
        w_u8 = w.data.view(torch.uint8)
        cols = min(16, k)
        return (
            w_u8[0, :cols].clone(),
            w_u8[1, :cols].clone(),
            w_u8[n - 1, :cols].clone(),
        )
    except Exception:
        return None


def _matches_rowmajor_probes(
    w: torch.Tensor, probes: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
) -> bool:
    if probes is None:
        return False
    try:
        if not (isinstance(w, torch.Tensor) and w.ndim == 2 and w.element_size() == 1 and w.is_contiguous()):
            return False
        n, k = int(w.shape[0]), int(w.shape[1])
        cols = int(probes[0].numel())
        if n < 2 or k < cols:
            return False
        w_u8 = w.data.view(torch.uint8)
        return bool(
            torch.equal(w_u8[0, :cols], probes[0])
            and torch.equal(w_u8[1, :cols], probes[1])
            and torch.equal(w_u8[n - 1, :cols], probes[2])
        )
    except Exception:
        return False


def _quantize_bf16_to_nvfp4_for_cublaslt(
    x_c: torch.Tensor,
    input_scale_inv: torch.Tensor,
    m: int,
    k: int,
    clt_mod,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Quantize arbitrary-M BF16 activations into 128x4 swizzled NVFP4 for cuBLASLt.

    Uses blackwell_nvfp4.bf16_to_fp4_quant (with M_pad = ((m + 127) // 128) * 128 rows),
    falling back gracefully to sgl_kernel.scaled_fp4_quant or (None, None) if an older
    compiled extension rejects M > 128.
    """
    global _BF16_TO_FP4_LARGE_M_OK
    m_pad, k_sf_pad = clt_mod.swizzled_sf_shape(m, k)
    if _has_native_op("bf16_to_fp4_quant") and (_BF16_TO_FP4_LARGE_M_OK is not False or m <= 128):
        need_zero_pad = (m < 128) and (not _has_native_op("bf16_to_fp4_dynamic_quant"))
        act_fp4, act_sf, _ = _get_a16_cublaslt_act_scratch(
            x_c.device, m, k, need_zero_pad=need_zero_pad
        )
        try:
            torch.ops.blackwell_nvfp4.bf16_to_fp4_quant(x_c, input_scale_inv, act_fp4, act_sf)
            if m > 128:
                _BF16_TO_FP4_LARGE_M_OK = True
            return act_fp4, act_sf
        except RuntimeError:
            if m > 128:
                _BF16_TO_FP4_LARGE_M_OK = False

    # Fallback to SGLang arbitrary-M NVFP4 quantizer when available.
    try:
        from sgl_kernel import scaled_fp4_quant

        act_fp4, act_sf = scaled_fp4_quant(x_c, input_scale_inv)
        if (
            isinstance(act_fp4, torch.Tensor)
            and isinstance(act_sf, torch.Tensor)
            and act_sf.numel() >= m_pad * k_sf_pad
        ):
            return act_fp4, act_sf
    except Exception:
        pass
    return None, None


_W4A4_WIDE_N_THRESHOLD = 8192
_W4A4_DEFAULT_WIDE_MAX_M = 64


def _select_w4a4_max_m() -> int:
    env_max_m = os.environ.get(
        "BLACKWELL_NVFP4_MAX_M",
        os.environ.get("SM120_NVFP4_MAX_M", os.environ.get("MUSE_TURBO_T4A_MAX_M")),
    )
    if env_max_m is not None:
        return max(0, min(T4A_MAX_M, int(env_max_m)))
    return T4A_MAX_M


def _select_w4a4_wide_max_m() -> int:
    env_wide_max_m = os.environ.get(
        "BLACKWELL_NVFP4_W4A4_WIDE_MAX_M",
        os.environ.get("SM120_NVFP4_WIDE_MAX_M"),
    )
    if env_wide_max_m is not None:
        return max(0, min(T4A_MAX_M, int(env_wide_max_m)))
    return _W4A4_DEFAULT_WIDE_MAX_M


def _select_w4a4_linear_max_m(n_out: int) -> int:
    """Return shape-aware M ceiling for standalone W4A4 linear projections.

    Silicon-verified Go/No-Go on SM120a (600 W): narrow N <= 8192 (down_proj, o_proj)
    strictly beats CuTe-DSL at M=65..128, while wide N > 8192 (e.g. Qwen3.5-9B QKV)
    stays capped at M <= 64 by default unless explicitly overridden via
    BLACKWELL_NVFP4_W4A4_WIDE_MAX_M / SM120_NVFP4_WIDE_MAX_M.
    """
    overall = _select_w4a4_max_m()
    if n_out <= _W4A4_WIDE_N_THRESHOLD:
        return overall
    return min(overall, _select_w4a4_wide_max_m())


def _select_w4a8_min_m(n_part: int, k_part: int) -> int:
    env_min = os.environ.get(
        "BLACKWELL_NVFP4_W4A8_MIN_M", os.environ.get("MUSE_TURBO_W4A8_MIN_M", "")
    )
    if env_min:
        return int(env_min)
    if n_part == 6656 and k_part == 4096:
        return 48
    if n_part >= 100000 or n_part >= 16384:
        return 64
    return 128


def _select_w4a16_range(n_part: int, k_part: int) -> tuple[int, int]:
    max_m = min(
        64,
        int(
            os.environ.get(
                "BLACKWELL_NVFP4_W4A16_MAX_M", os.environ.get("MUSE_TURBO_T4C_MAX_M", "64")
            )
        ),
    )
    if n_part == 8704 and k_part == 6656:
        return (1, max_m)
    if n_part >= 100000 and k_part == 6656:
        return (48, max_m) if max_m >= 48 else (1, 0)
    if n_part >= 24576:
        # Wide unfused gate_up_proj (e.g. Qwen3.6-27B [34816, 5120]): T4C v3 wins M<=8;
        # Marlin beats unfused T4C v3 at M>=16 on wide N.
        return (1, min(8, max_m))
    return (1, max_m)


def _resolve_modelopt_fp8_nk_weight(
    w: torch.Tensor,
    n_part: int,
    k_part: int,
    probes: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> Optional[torch.Tensor]:
    """Recover contiguous row-major `[N, K]` FP8 weight after ModelOptFp8LinearMethod load.

    SGLang's `ModelOptFp8LinearMethod.process_weights_after_loading` wraps
    `quantized_weight.t()` as a column-major `[K, N]` view with strides `(1, K)`.
    Taking `.t()` recovers the exact zero-copy contiguous `[N, K]` tensor without
    allocating extra VRAM. Handles physically transposed `[K, N]` and square
    `N == K` weights with probe verification (fail-closed if orientation is ambiguous).
    """
    if not (isinstance(w, torch.Tensor) and w.ndim == 2 and w.element_size() == 1):
        return None
    if n_part <= 0 or k_part <= 0:
        return None
    shape = tuple(int(d) for d in w.shape)
    strides = tuple(int(s) for s in w.stride())

    # Case 1: Standard SGLang column-major view `quantized_weight.t()` -> strides (1, K).
    # Unambiguous for both square and non-square weights; `.t()` is zero-copy contiguous [N, K].
    if shape == (k_part, n_part) and strides == (1, k_part):
        w_nk = w.data.t()
        if w_nk.is_contiguous() and tuple(int(d) for d in w_nk.shape) == (n_part, k_part):
            return w_nk

    # Case 2: Non-square weights where shape alone distinguishes [N, K] vs [K, N].
    if n_part != k_part:
        if shape == (k_part, n_part):
            return w.data.t().contiguous()
        if shape == (n_part, k_part):
            return w.data if w.is_contiguous() else w.data.contiguous()
        return None

    # Case 3: Square contiguous [N, N] weight -> require probe proof to prevent silent W^T corruption.
    if shape == (n_part, k_part) and w.is_contiguous():
        if _matches_rowmajor_probes(w, probes):
            return w.data
        w_t = w.data.t().contiguous()
        if _matches_rowmajor_probes(w_t, probes):
            return w_t
    return None


_SGL_SCALED_FP8_QUANT = None
_SGL_SCALED_FP8_QUANT_TRIED = False


def _quantize_bf16_to_fp8_static(
    x_c: torch.Tensor,
    in_scale: torch.Tensor,
    inv_in_scale: torch.Tensor,
) -> Optional[torch.Tensor]:
    """Quantize contiguous BF16 `[M, K]` to contiguous 8-bit FP8 E4M3 using static `in_scale`."""
    global _SGL_SCALED_FP8_QUANT, _SGL_SCALED_FP8_QUANT_TRIED
    if not _SGL_SCALED_FP8_QUANT_TRIED:
        _SGL_SCALED_FP8_QUANT_TRIED = True
        try:
            from sglang.kernels.ops.quantization.fp8_kernel import scaled_fp8_quant

            _SGL_SCALED_FP8_QUANT = scaled_fp8_quant
        except Exception:
            _SGL_SCALED_FP8_QUANT = None

    if _SGL_SCALED_FP8_QUANT is not None:
        try:
            q_fp8, _ = _SGL_SCALED_FP8_QUANT(x_c, in_scale)
            if (
                isinstance(q_fp8, torch.Tensor)
                and q_fp8.ndim == 2
                and q_fp8.element_size() == 1
                and tuple(q_fp8.shape) == tuple(x_c.shape)
            ):
                return q_fp8 if q_fp8.is_contiguous() else q_fp8.contiguous()
        except Exception:
            pass

    fp8_dtype = getattr(torch, "float8_e4m3fn", None)
    if fp8_dtype is None:
        return None
    q = (x_c.float() * inv_in_scale).clamp(-448.0, 448.0).to(fp8_dtype)
    return q if q.is_contiguous() else q.contiguous()


_SGL_GET_EXEC = None
_SGL_GET_EXEC_TRIED = False


def _is_sglang_deterministic_enabled() -> bool:
    global _SGL_GET_EXEC, _SGL_GET_EXEC_TRIED
    if not _SGL_GET_EXEC_TRIED:
        _SGL_GET_EXEC_TRIED = True
        try:
            from sglang.srt.runtime_context import get_exec

            _SGL_GET_EXEC = get_exec
        except Exception:
            _SGL_GET_EXEC = None
    if _SGL_GET_EXEC is None:
        return False
    try:
        return bool(_SGL_GET_EXEC().deterministic.enable_deterministic_inference)
    except Exception:
        return False


def _get_fp8_partials_only(fp8_mod, device: torch.device, m: int, n: int, k: int) -> torch.Tensor:
    """Fetch only the Split-K partials scratch tensor (avoiding unused act/dict allocs)."""
    lookup = getattr(fp8_mod, "_lookup_fp8_entry", None)
    slicer = getattr(fp8_mod, "_slice_fp8_buf", None)
    resolver = getattr(fp8_mod, "_fp8_resolve_device", None)
    is_cap = getattr(fp8_mod, "_is_capturing", None)
    if lookup is not None and slicer is not None and resolver is not None and is_cap is not None:
        dev = resolver(device)
        capturing = is_cap()
        entry = lookup(dev, capturing)
        return slicer(entry, "partials", 4 * m * n, torch.float32, dev, capturing)
    return fp8_mod.get_fp8_scratch(device, m, n, k)["partials"]


def _sampling_info_allows_fast_topk(sampling_info) -> bool:
    """Return True when `sampling_info` has no penalties, grammars, watermarks, or custom processors."""
    if sampling_info is None:
        return False
    if getattr(sampling_info, "has_custom_logit_processor", False):
        return False
    if getattr(sampling_info, "custom_logit_processor", None) is not None:
        return False
    if getattr(sampling_info, "grammars", None) is not None:
        return False
    penalizer = getattr(sampling_info, "penalizer_orchestrator", None)
    if penalizer is not None and bool(getattr(penalizer, "is_required", True)):
        return False
    facts = getattr(sampling_info, "facts", None)
    if facts is not None and bool(getattr(facts, "watermark", False)):
        return False
    return True


def _sampling_info_is_all_greedy(sampling_info) -> bool:
    if sampling_info is None:
        return False
    facts = getattr(sampling_info, "facts", None)
    if facts is not None and hasattr(facts, "all_greedy"):
        return bool(facts.all_greedy)
    if hasattr(sampling_info, "is_all_greedy"):
        return bool(sampling_info.is_all_greedy)
    return False


def _sampling_info_max_topk_leq_64(sampling_info) -> bool:
    """Host-only check (zero GPU->CPU sync) that all active requests use 1 <= top_k <= 64."""
    if sampling_info is None:
        return False
    facts = getattr(sampling_info, "facts", None)
    if facts is not None:
        if bool(getattr(facts, "need_min_p", False)):
            return False
        if not bool(getattr(facts, "need_top_k", False)):
            return False
    else:
        if bool(getattr(sampling_info, "need_min_p_sampling", False)):
            return False
    if getattr(sampling_info, "sampling_seeds", None) is not None:
        return False
    max_tk = getattr(sampling_info, "max_top_k", None)
    if isinstance(max_tk, int):
        return 1 <= max_tk <= 64
    top_ks_cpu = getattr(sampling_info, "top_ks_cpu", None)
    if isinstance(top_ks_cpu, (list, tuple)) and len(top_ks_cpu) > 0:
        try:
            vals = [int(k) for k in top_ks_cpu]
            return all(1 <= k <= 64 for k in vals)
        except Exception:
            return False
    return False


def _sample_from_top64_exact(
    top64_vals: torch.Tensor,
    top64_ids: torch.Tensor,
    sampling_info,
) -> Optional[torch.Tensor]:
    """Exact temperature + top_k + optional top_p multinomial sampling over `[B, 64]` candidates."""
    bs = int(top64_vals.shape[0])
    temps = getattr(sampling_info, "temperatures", None)
    top_ks = getattr(sampling_info, "top_ks", None)
    if not (isinstance(temps, torch.Tensor) and isinstance(top_ks, torch.Tensor)):
        return None
    if int(temps.numel()) < bs or int(top_ks.numel()) < bs:
        return None

    t_col = temps.reshape(-1)[:bs].to(device=top64_vals.device, dtype=torch.float32).unsqueeze(1)
    k_col = top_ks.reshape(-1)[:bs].to(device=top64_vals.device, dtype=torch.int64).clamp(min=1, max=64).unsqueeze(1)
    ranks = torch.arange(64, device=top64_vals.device, dtype=torch.int64).unsqueeze(0)
    valid = (ranks < k_col) & (top64_ids >= 0)

    scaled = top64_vals / t_col.clamp_min(1.0e-6)
    masked = torch.where(valid, scaled, torch.full_like(scaled, float("-inf")))
    probs = torch.softmax(masked, dim=-1)

    facts = getattr(sampling_info, "facts", None)
    need_top_p = (
        bool(getattr(facts, "need_top_p", False))
        if facts is not None
        else bool(getattr(sampling_info, "need_top_p_sampling", False))
    )
    top_ps = getattr(sampling_info, "top_ps", None)
    if need_top_p and isinstance(top_ps, torch.Tensor) and int(top_ps.numel()) >= bs:
        p_col = top_ps.reshape(-1)[:bs].to(device=probs.device, dtype=torch.float32).unsqueeze(1)
        cdf = torch.cumsum(probs, dim=-1)
        keep = (cdf - probs) < p_col
        keep[:, 0] = True
        probs = torch.where(keep & valid, probs, torch.zeros_like(probs))
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1.0e-30)

    sampled_idx = torch.multinomial(probs, num_samples=1)
    sampled_ids = torch.gather(top64_ids.to(torch.int64), 1, sampled_idx).squeeze(1)
    greedy_ids = top64_ids[:, 0].to(torch.int64)
    is_greedy_row = t_col.squeeze(1) <= 1.0e-5
    return torch.where(is_greedy_row, greedy_ids, sampled_ids)


def _materialize_deferred_softcap_inplace(logits_output) -> None:
    """Fail-closed materializer if deferred softcap was attached but Sampler fast path fell back."""
    softcap = float(getattr(logits_output, "_bw_deferred_softcap", 0.0) or 0.0)
    logit_scale = float(getattr(logits_output, "_bw_deferred_logit_scale", 1.0) or 1.0)
    logits = getattr(logits_output, "next_token_logits", None)
    if logits is None or not isinstance(logits, torch.Tensor):
        return
    if softcap <= 0.0 and logit_scale == 1.0:
        return
    x = logits.float()
    if logit_scale != 1.0:
        x = x * logit_scale
    if softcap > 0.0:
        x = torch.tanh(x / softcap) * softcap
    logits_output.next_token_logits = x.to(logits.dtype)
    logits_output._bw_deferred_softcap = 0.0
    logits_output._bw_deferred_logit_scale = 1.0


def _select_fp8_max_m() -> int:
    raw = os.environ.get("BLACKWELL_NVFP4_FP8_MAX_M", "64")
    try:
        return max(0, min(64, int(raw)))
    except ValueError:
        return 64


def _select_modelopt_fp8_max_m() -> int:
    """Default M ceiling for ModelOpt static per-tensor/per-channel FP8 Swap-AB.

    Silicon-verified on SM120a (Phase 4D): M <= 16 delivers up to +13.7% on c=1
    (cascade3-fp8), while M >= 32 (batch_c16) is faster on stock cuBLAS FP8.
    """
    raw = os.environ.get("BLACKWELL_NVFP4_MODELOPT_FP8_MAX_M", "16")
    try:
        return max(0, min(64, int(raw)))
    except ValueError:
        return 16


def _select_modelopt_fp8_min_dim() -> int:
    """Minimum N and K dimension for ModelOpt static FP8 Swap-AB (default 2048).

    Covers wide projections (Cascade-3 shared experts N=3712/K=2688, Qwen3.8-27B
    H=5120) while leaving narrow projections (e.g. N=1024 k_proj/v_proj) on cuBLAS FP8.
    """
    raw = os.environ.get("BLACKWELL_NVFP4_MODELOPT_FP8_MIN_DIM", "2048")
    try:
        return max(0, int(raw))
    except ValueError:
        return 2048


def _ast_module_has_class_attr(
    mod_name: str,
    cls_name: str,
    attr_name: str,
    *,
    _depth: int = 0,
    _visited: Optional[set[tuple[str, str]]] = None,
) -> bool:
    """Zero-import AST check verifying `mod_name.cls_name` exists and exposes `attr_name`."""
    if _depth > 3:
        return False
    if _visited is None:
        _visited = set()
    visit_key = (mod_name, cls_name)
    if visit_key in _visited:
        return False
    _visited.add(visit_key)

    loaded = sys.modules.get(mod_name)
    if loaded is not None:
        cls_obj = getattr(loaded, cls_name, None)
        return cls_obj is not None and hasattr(cls_obj, attr_name)
    try:
        spec = importlib.util.find_spec(mod_name)
    except (ImportError, ModuleNotFoundError, ValueError):
        return False
    if spec is None:
        return False
    origin = getattr(spec, "origin", None)
    if not (isinstance(origin, str) and origin.endswith(".py") and os.path.isfile(origin)):
        try:
            mod = importlib.import_module(mod_name)
            cls_obj = getattr(mod, cls_name, None)
            return cls_obj is not None and hasattr(cls_obj, attr_name)
        except Exception:
            return False
    try:
        with open(origin, "r", encoding="utf-8", errors="ignore") as f:
            src = f.read()
        tree = ast.parse(src, filename=origin)
    except (OSError, SyntaxError):
        return False

    classes: dict[str, ast.ClassDef] = {}
    imports: dict[str, tuple[str, str]] = {}
    aliases: dict[str, str] = {}

    def _resolve_import_mod(node: ast.ImportFrom) -> Optional[str]:
        if node.level == 0:
            return node.module
        pkg_parts = mod_name.split(".")
        is_pkg = bool(spec.submodule_search_locations)
        base_parts = pkg_parts if is_pkg else pkg_parts[:-1]
        up = node.level - 1
        if up > len(base_parts):
            return None
        prefix = base_parts[: len(base_parts) - up] if up > 0 else base_parts
        if node.module:
            prefix = prefix + node.module.split(".")
        return ".".join(prefix)

    def _is_type_checking(test: ast.expr) -> bool:
        return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
            isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
        )

    def _collect(stmts: list[ast.stmt]) -> None:
        for stmt in stmts:
            if isinstance(stmt, ast.ClassDef):
                classes[stmt.name] = stmt
            elif isinstance(stmt, ast.ImportFrom):
                rmod = _resolve_import_mod(stmt)
                if rmod:
                    for al in stmt.names:
                        if al.name != "*":
                            imports[al.asname or al.name] = (rmod, al.name)
            elif isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Name):
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name):
                        aliases[tgt.id] = stmt.value.id
            elif isinstance(stmt, ast.If) and not _is_type_checking(stmt.test):
                _collect(stmt.body)
                _collect(stmt.orelse)

    _collect(tree.body)

    seen_alias: set[str] = set()
    cur_name = cls_name
    while cur_name in aliases and cur_name not in classes and cur_name not in seen_alias:
        seen_alias.add(cur_name)
        cur_name = aliases[cur_name]

    if cur_name in classes:
        cls_node = classes[cur_name]
        if attr_name == "__init__":
            return True
        for item in cls_node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == attr_name:
                return True
            if isinstance(item, ast.Assign):
                for tgt in item.targets:
                    if isinstance(tgt, ast.Name) and tgt.id == attr_name:
                        return True
        for base in cls_node.bases:
            bname = (
                base.id
                if isinstance(base, ast.Name)
                else (base.attr if isinstance(base, ast.Attribute) else None)
            )
            if not bname or bname in ("object", "Module", "ABC", "LinearMethodBase"):
                continue
            if bname in classes:
                if _ast_module_has_class_attr(
                    mod_name, bname, attr_name, _depth=_depth + 1, _visited=_visited
                ):
                    return True
            elif bname in imports:
                bmod, bcls = imports[bname]
                if _ast_module_has_class_attr(
                    bmod, bcls, attr_name, _depth=_depth + 1, _visited=_visited
                ):
                    return True
        return False

    if cur_name in imports:
        imod, icls = imports[cur_name]
        return _ast_module_has_class_attr(
            imod, icls, attr_name, _depth=_depth + 1, _visited=_visited
        )
    return False


def _should_register_sglang_target(target: str) -> bool:
    """Return True iff an optional SGLang HookRegistry target exists without pre-fork imports."""
    parts = target.rsplit(".", 2)
    if len(parts) != 3:
        return True
    mod_name, cls_name, attr_name = parts
    try:
        if importlib.util.find_spec("sglang.srt.layers") is None:
            return True
    except (ImportError, ModuleNotFoundError, ValueError):
        return True
    return _ast_module_has_class_attr(mod_name, cls_name, attr_name)


def register_linear_hooks() -> None:
    """Attach `HookRegistry` AROUND/AFTER hooks onto SGLang ModelOpt linear methods."""
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    def _reg(target: str, fn, hook_type) -> None:
        if _should_register_sglang_target(target):
            HookRegistry.register(target, fn, hook_type, required=False)

    use_w4a4_gemm = _flag("BLACKWELL_NVFP4_GEMM", "SM120_NVFP4_GEMM", "1")
    use_cublaslt = _flag("BLACKWELL_NVFP4_CUBLASLT", "", "1")
    cublaslt_min_m = _select_cublaslt_min_m()
    use_fp8 = _flag("BLACKWELL_NVFP4_FP8", "", "1")
    use_fp8_swapab = _flag("BLACKWELL_NVFP4_FP8_SWAPAB", "", "1")
    fp8_max_m = _select_fp8_max_m()
    modelopt_fp8_max_m = _select_modelopt_fp8_max_m()
    modelopt_fp8_min_dim = _select_modelopt_fp8_min_dim()
    use_int8 = _flag("BLACKWELL_NVFP4_INT8", "", "1")
    use_vocab_topk = _flag("BLACKWELL_NVFP4_VOCAB_TOPK", "", "1")
    w4a4_narrow_max_m = _select_w4a4_max_m()
    w4a4_wide_max_m = min(w4a4_narrow_max_m, _select_w4a4_wide_max_m())
    w4a4_max_m_upper = w4a4_narrow_max_m
    use_w4a8 = _flag("BLACKWELL_NVFP4_W4A8", "MUSE_TURBO_SM120_W4A8_T4B", "0")
    use_w4a16 = _flag("BLACKWELL_NVFP4_W4A16", "MUSE_TURBO_SM120_W4A16_T4C", "1")
    use_a16_cublaslt = _flag("BLACKWELL_NVFP4_A16_CUBLASLT_PREFILL", "", "1")
    include_lm_head = _flag("BLACKWELL_NVFP4_INCLUDE_LM_HEAD", "MUSE_TURBO_W4A8_INCLUDE_LM_HEAD", "0")
    drop_marlin = _flag("BLACKWELL_NVFP4_DROP_MARLIN", "", "0")

    def _after_w4a4_process_weights(result, self, layer: torch.nn.Module):
        layer._bw_sm120_w4a4_fast = False
        layer._bw_sm120_cublaslt_ok = False
        if (
            getattr(self, "quant_mode", None) == "w4a4"
            and not getattr(getattr(self, "quant_config", None), "is_awq", False)
            and layer.weight.is_cuda
            and is_sm120_device(layer.weight.device)
        ):
            layer._bw_sm120_w4a4_ok = True
            w = layer.weight
            w_sf = getattr(layer, "weight_scale_interleaved", None)
            if (
                w.ndim == 2
                and w.is_contiguous()
                and w_sf is not None
                and w_sf.is_cuda
                and w_sf.is_contiguous()
                and hasattr(layer, "input_scale_inv")
                and hasattr(layer, "alpha")
                and getattr(layer, "weights_padding_cols", 0) == 0
            ):
                n_out = int(w.shape[0])
                k_in = int(w.shape[1]) * 2
                k_sf_pad = (((k_in // 16) + 3) // 4) * 4
                min_w_sf = ((n_out + 127) // 128) * 128 * k_sf_pad
                if (
                    n_out > 0
                    and n_out == int(getattr(layer, "output_size_per_partition", n_out))
                    and k_in > 0
                    and w_sf.numel() >= min_w_sf
                ):
                    layer._bw_sm120_w4a4_k = k_in
                    layer._bw_sm120_w4a4_n = n_out
                    # T4A Swap-AB requires N % 64 == 0, K % 256 == 0, K <= T4A_MAX_K.
                    if (n_out % 64) == 0 and k_in <= T4A_MAX_K and (k_in % 256) == 0:
                        layer._bw_sm120_w4a4_fast = True
                        # Silicon-verified Go/No-Go on SM120a (600 W): narrow N <= 8192 (down_proj, o_proj)
                        # strictly beats CuTe-DSL 1.34x-2.07x at M=65..128; wide N > 8192 stays at M <= 64
                        # by default even when SM120_NVFP4_MAX_M=128 is set.
                        layer._bw_sm120_w4a4_max_m = (
                            w4a4_narrow_max_m if n_out <= _W4A4_WIDE_N_THRESHOLD else w4a4_wide_max_m
                        )
                    # Decoupled cuBLASLt NVFP4 eligibility: N % 16 == 0 and K % 64 == 0
                    # (unlocks 1,448 TF prefill on K % 256 != 0 models such as Cascade-3 H=2688, shared_I=3712).
                    if n_out >= 16 and (n_out % 16) == 0 and k_in >= 64 and (k_in % 64) == 0:
                        layer._bw_sm120_cublaslt_ok = True
            warmup(layer.weight.device, include_w4a4=True, include_w4a8=use_w4a8, include_w4a16=use_w4a16)
            _warmup_worker_v03_ops(
                layer.weight.device,
                include_vocab_topk=use_vocab_topk,
                include_cpp_mlp=_flag("BLACKWELL_NVFP4_CPP_FUSED_MLP", "", "1"),
            )
            if use_cublaslt:
                clt_mod = _try_import_v03_op("cublaslt_nvfp4")
                if clt_mod is not None:
                    clt_mod.cublaslt_nvfp4_warmup(layer.weight.device)
                    if getattr(layer, "_bw_sm120_cublaslt_ok", False):
                        prewarm_cublaslt_layer_shapes(
                            layer.weight.device,
                            int(layer._bw_sm120_w4a4_n),
                            int(layer._bw_sm120_w4a4_k),
                            w_fp4=layer.weight.data,
                            w_sf_swiz=layer.weight_scale_interleaved.data,
                            alpha_or_wgs=layer.alpha.data,
                            clt_mod=clt_mod,
                        )
            _log_once(
                "sglang_w4a4_ready",
                "SGLang W4A4 hook armed on %s (shape=%s).",
                layer.weight.device,
                tuple(layer.weight.shape),
            )
        return result

    def _around_w4a4_apply(
        original_fn,
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ):
        # Fast-path exit for non-BF16 / biased calls with a single guard.
        if (use_w4a4_gemm or use_cublaslt) and bias is None and isinstance(x, torch.Tensor) and x.dtype == torch.bfloat16:
            if x.ndim == 2:
                m = int(x.shape[0])
                k = int(x.shape[1])
                x_2d = x
            else:
                k = int(x.shape[-1])
                m = x.numel() // k if k > 0 else 0
                x_2d = None
            if (
                use_w4a4_gemm
                and 1 <= m <= w4a4_max_m_upper
                and getattr(layer, "_bw_sm120_w4a4_fast", False)
                and m <= layer._bw_sm120_w4a4_max_m
                and k == layer._bw_sm120_w4a4_k
                and x.is_cuda
            ):
                if x_2d is None:
                    x_2d = x.reshape(m, k)
                n_out = layer._bw_sm120_w4a4_n
                _log_once(
                    "sglang_w4a4_dispatch",
                    "Dispatched torch.ops.blackwell_nvfp4.w4a4_linear in SGLang (M=%d, K=%d, N=%d).",
                    m,
                    k,
                    n_out,
                )
                out = w4a4_linear(
                    x_2d,
                    layer.weight.data,
                    layer.weight_scale_interleaved.data,
                    layer.alpha.data,
                    layer.input_scale_inv.data,
                )
                return out if x.ndim == 2 else out.reshape(*x.shape[:-1], n_out)
            if (
                use_cublaslt
                and m >= cublaslt_min_m
                and getattr(layer, "_bw_sm120_cublaslt_ok", False)
                and k == layer._bw_sm120_w4a4_k
                and x.is_cuda
                and _has_native_op("cublaslt_nvfp4_gemm")
            ):
                clt_mod = _try_import_v03_op("cublaslt_nvfp4")
                if clt_mod is not None:
                    if x_2d is None:
                        x_2d = x.reshape(m, k)
                    x_c = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
                    act_fp4, act_sf = _quantize_bf16_to_nvfp4_for_cublaslt(
                        x_c, layer.input_scale_inv.data, m, k, clt_mod
                    )
                    if (
                        act_fp4 is not None
                        and act_sf is not None
                        and clt_mod.can_run_cublaslt_nvfp4_gemm(
                            act_fp4,
                            act_sf,
                            layer.weight.data,
                            layer.weight_scale_interleaved.data,
                            min_m=cublaslt_min_m,
                        )
                    ):
                        n_out = layer._bw_sm120_w4a4_n
                        _log_once(
                            "sglang_cublaslt_nvfp4_dispatch",
                            "Dispatched CUDA 13.4+ cuBLASLt NVFP4 in SGLang (M=%d, K=%d, N=%d).",
                            m,
                            k,
                            n_out,
                        )
                        out = clt_mod.cublaslt_nvfp4_gemm(
                            act_fp4,
                            act_sf,
                            layer.weight.data,
                            layer.weight_scale_interleaved.data,
                            layer.alpha.data,
                        )
                        return out if x.ndim == 2 else out.reshape(*x.shape[:-1], n_out)
        return original_fn(self, layer, x, bias)

    HookRegistry.register(
        "sglang.srt.layers.quantization.modelopt_quant.ModelOptFp4LinearMethod.process_weights_after_loading",
        _after_w4a4_process_weights,
        HookType.AFTER,
        required=False,
    )
    HookRegistry.register(
        "sglang.srt.layers.quantization.modelopt_quant.ModelOptFp4LinearMethod.apply",
        _around_w4a4_apply,
        HookType.AROUND,
        required=False,
    )

    if use_w4a8 or use_w4a16 or use_a16_cublaslt:
        def _around_a16_process_weights(original_fn, self, layer: torch.nn.Module):
            n_part = int(getattr(layer, "output_size_per_partition", 0))
            k_part = int(getattr(layer, "input_size_per_partition", 0))
            w4a8_elig = use_w4a8 and (n_part % 64 == 0) and (k_part % 128 == 0) and (include_lm_head or n_part < 100000)
            w4a16_elig = use_w4a16 and (n_part % 64 == 0) and (k_part % 128 == 0) and (include_lm_head or n_part < 100000)
            a16_clt_elig = (
                use_a16_cublaslt
                and (n_part % 16 == 0)
                and (k_part % 64 == 0)
                and _has_native_op("cublaslt_nvfp4_gemm")
                and (_has_native_op("bf16_to_fp4_dynamic_quant") or _has_native_op("bf16_to_fp4_quant"))
            )

            raw_w = raw_ws = raw_wgs = None
            single_wgs = False
            # Avoid a +672 MB peak-VRAM double-clone on lm_head when the overlay
            # modelopt_quant.py already stashes layer._t4b_w / _t4b_ws / _t4b_wgs
            # and we are not skipping Marlin repacking.
            overlay_stashes_raw = (
                (not drop_marlin)
                and ("_t4b_w" in getattr(getattr(original_fn, "__code__", None), "co_names", ()))
                and (
                    _flag("BLACKWELL_NVFP4_A16_CUBLASLT_PREFILL", "", "1")
                    or os.environ.get("MUSE_TURBO_SM120_W4A8_T4B", "0") == "1"
                    or os.environ.get("MUSE_TURBO_SM120_W4A16_T4C", "0") == "1"
                )
            )
            if (
                (not overlay_stashes_raw)
                and (w4a8_elig or w4a16_elig or a16_clt_elig)
                and layer.weight.is_cuda
                and is_sm120_device(layer.weight.device)
            ):
                wgs_src = getattr(layer, "weight_global_scale", getattr(layer, "weight_scale_2", None))
                if wgs_src is not None and (
                    wgs_src.numel() == 1 or int(torch.unique(wgs_src.data).numel()) == 1
                ):
                    single_wgs = True
                    raw_w = layer.weight.data.clone().contiguous()
                    raw_ws = layer.weight_scale.data.clone().contiguous()
                    raw_wgs = wgs_src.data.max().reshape(1).to(torch.float32).clone().contiguous()

            # When BLACKWELL_NVFP4_DROP_MARLIN=1 and a layer is covered for ALL M by T4C (<=32) + T4B (>=33)
            # with a single uniform global scale, skip Marlin repacking to reclaim up to ~4.3 GB VRAM.
            fully_covered = (
                drop_marlin
                and single_wgs
                and w4a16_elig
                and w4a8_elig
                and raw_w is not None
                and raw_wgs is not None
            )
            if fully_covered:
                if hasattr(layer, "input_scale"):
                    del layer.input_scale
                if hasattr(layer, "weight_scale_2"):
                    del layer.weight_scale_2
                layer.quant_config = self.quant_config
                layer._bw_raw_w = raw_w
                layer._bw_raw_ws = raw_ws
                layer._bw_raw_wgs = raw_wgs
                layer._bw_w4a16_range = (1, 32)
                layer._bw_w4a8_min_m = 33
                layer._bw_marlin_dropped = True
                if a16_clt_elig:
                    layer._bw_a16_cublaslt_ws = swizzle_nvfp4_scale_128x4(raw_ws)
                    layer._bw_a16_cublaslt_min_m = _select_a16_cublaslt_min_m(n_part)
                    clt_mod = _try_import_v03_op("cublaslt_nvfp4")
                    if clt_mod is not None:
                        clt_mod.cublaslt_nvfp4_warmup(raw_w.device)
                        prewarm_cublaslt_layer_shapes(
                            raw_w.device,
                            n_part,
                            k_part,
                            w_fp4=raw_w,
                            w_sf_swiz=layer._bw_a16_cublaslt_ws,
                            alpha_or_wgs=raw_wgs,
                            clt_mod=clt_mod,
                        )
                layer.weight.data = torch.empty(0, dtype=layer.weight.dtype, device=layer.weight.device)
                layer.weight_scale.data = torch.empty(0, dtype=layer.weight_scale.dtype, device=layer.weight_scale.device)
                warmup(raw_w.device, include_w4a4=True, include_w4a8=True, include_w4a16=True)
                _warmup_worker_v03_ops(raw_w.device, include_vocab_topk=use_vocab_topk)
                return None

            res = original_fn(self, layer)
            # Reuse overlay-stashed tensors when present to avoid duplicating weight copies in VRAM.
            eff_w = getattr(layer, "_t4b_w", raw_w)
            eff_ws = getattr(layer, "_t4b_ws", raw_ws)
            eff_wgs = getattr(layer, "_t4b_wgs", raw_wgs)
            if eff_w is not None and eff_ws is not None and eff_wgs is not None:
                layer._bw_raw_w = eff_w
                layer._bw_raw_ws = eff_ws
                layer._bw_raw_wgs = eff_wgs
                layer._bw_marlin_dropped = False
                if w4a8_elig:
                    layer._bw_w4a8_min_m = _select_w4a8_min_m(n_part, k_part)
                if w4a16_elig:
                    layer._bw_w4a16_range = _select_w4a16_range(n_part, k_part)
                if a16_clt_elig:
                    existing_ws = getattr(layer, "_a16_cublaslt_ws", None)
                    layer._bw_a16_cublaslt_ws = (
                        existing_ws if existing_ws is not None else swizzle_nvfp4_scale_128x4(layer._bw_raw_ws)
                    )
                    layer._bw_a16_cublaslt_min_m = _select_a16_cublaslt_min_m(n_part)
                    clt_mod = _try_import_v03_op("cublaslt_nvfp4")
                    if clt_mod is not None:
                        clt_mod.cublaslt_nvfp4_warmup(layer._bw_raw_w.device)
                        prewarm_cublaslt_layer_shapes(
                            layer._bw_raw_w.device,
                            n_part,
                            k_part,
                            w_fp4=layer._bw_raw_w,
                            w_sf_swiz=layer._bw_a16_cublaslt_ws,
                            alpha_or_wgs=layer._bw_raw_wgs,
                            clt_mod=clt_mod,
                        )
                warmup(layer._bw_raw_w.device, include_w4a4=True, include_w4a8=w4a8_elig, include_w4a16=w4a16_elig)
                _warmup_worker_v03_ops(layer._bw_raw_w.device, include_vocab_topk=use_vocab_topk)
            return res

        def _around_a16_apply(
            original_fn,
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: Optional[torch.Tensor] = None,
        ):
            # When the overlay modelopt_quant.py already manages _t4b_w / _a16_cublaslt_ws
            # (and Marlin was not dropped by linear_hooks), delegate directly to avoid
            # double-dispatch collisions between hook and overlay.
            if hasattr(layer, "_t4b_w") and not getattr(layer, "_bw_marlin_dropped", False):
                return original_fn(self, layer, x, bias)
            if hasattr(layer, "_bw_raw_w") and x.dtype == torch.bfloat16:
                if x.ndim == 2:
                    m = int(x.shape[0])
                    x_2d = x
                else:
                    k = int(x.shape[-1])
                    m = x.numel() // k if k > 0 else 0
                    x_2d = None
                a16_clt_ws = getattr(layer, "_bw_a16_cublaslt_ws", None)
                a16_clt_min_m = getattr(layer, "_bw_a16_cublaslt_min_m", None)
                if a16_clt_ws is not None and a16_clt_min_m is not None and m >= a16_clt_min_m:
                    if x_2d is None:
                        x_2d = x.reshape(m, -1)
                    out = run_a16_dynamic_cublaslt_nvfp4(
                        x_2d, layer._bw_raw_w, a16_clt_ws, layer._bw_raw_wgs, min_m=a16_clt_min_m
                    )
                    if out is not None:
                        _log_once(
                            "sglang_a16_cublaslt_dispatch",
                            "Dispatched Dynamic-AMAX cuBLASLt NVFP4 on W4A16 layer in SGLang (M=%d, K=%d, N=%d).",
                            m,
                            int(x_2d.shape[1]),
                            int(layer._bw_raw_w.shape[0]),
                        )
                        if bias is not None:
                            out = out + bias
                        return out if x.ndim == 2 else out.reshape(x.shape[:-1] + (layer.output_size_per_partition,))
                w4a16_range = getattr(layer, "_bw_w4a16_range", None)
                if w4a16_range is not None and w4a16_range[0] <= m <= w4a16_range[1]:
                    if x_2d is None:
                        x_2d = x.reshape(m, -1)
                    _log_once(
                        "sglang_w4a16_dispatch",
                        "Dispatched torch.ops.blackwell_nvfp4.w4a16_linear in SGLang (M=%d, K=%d, N=%d).",
                        m,
                        int(x_2d.shape[1]),
                        int(layer._bw_raw_w.shape[0]),
                    )
                    out = w4a16_linear(x_2d, layer._bw_raw_w, layer._bw_raw_ws, layer._bw_raw_wgs)
                    if bias is not None:
                        out = out + bias
                    return out if x.ndim == 2 else out.reshape(x.shape[:-1] + (layer.output_size_per_partition,))
                w4a8_min_m = getattr(layer, "_bw_w4a8_min_m", None)
                if w4a8_min_m is not None and m >= w4a8_min_m:
                    if x_2d is None:
                        x_2d = x.reshape(m, -1)
                    _log_once(
                        "sglang_w4a8_dispatch",
                        "Dispatched torch.ops.blackwell_nvfp4.w4a8_linear in SGLang (M=%d, K=%d, N=%d).",
                        m,
                        int(x_2d.shape[1]),
                        int(layer._bw_raw_w.shape[0]),
                    )
                    out = w4a8_linear(x_2d, layer._bw_raw_w, layer._bw_raw_ws, layer._bw_raw_wgs)
                    if bias is not None:
                        out = out + bias
                    return out if x.ndim == 2 else out.reshape(x.shape[:-1] + (layer.output_size_per_partition,))
            return original_fn(self, layer, x, bias)

        HookRegistry.register(
            "sglang.srt.layers.quantization.modelopt_quant.ModelOptNvFp4A16LinearMethod.process_weights_after_loading",
            _around_a16_process_weights,
            HookType.AROUND,
            required=False,
        )
        HookRegistry.register(
            "sglang.srt.layers.quantization.modelopt_quant.ModelOptNvFp4A16LinearMethod.apply",
            _around_a16_apply,
            HookType.AROUND,
            required=False,
        )

    # Native SM120a FP8 (2x mxf8f6f4: 1x128/128x128 block-scaled) linear hooks.
    if use_fp8:
        def _around_fp8_process_weights(original_fn, self, layer: torch.nn.Module):
            layer._bw_fp8_1x128_nk_ok = False
            pre_w = getattr(layer, "weight", None)
            probes = _capture_rowmajor_probes(pre_w) if pre_w is not None else None
            pre_shape = tuple(pre_w.shape) if (isinstance(pre_w, torch.Tensor) and pre_w.ndim == 2) else None
            res = original_fn(self, layer)
            try:
                w = getattr(layer, "weight", None)
                w_scale = getattr(layer, "weight_scale_inv", getattr(layer, "weight_scale", None))
                qcfg = getattr(self, "quant_config", None)
                wbs = getattr(qcfg, "weight_block_size", getattr(self, "weight_block_size", None))
                is_block_128 = (wbs is not None and list(wbs) == [128, 128])
                if (
                    is_block_128
                    and not bool(getattr(self, "use_marlin", False))
                    and isinstance(w, torch.Tensor)
                    and w.is_cuda
                    and is_sm120_device(w.device)
                    and w.ndim == 2
                    and w.element_size() == 1
                    and w.is_contiguous()
                    and pre_shape is not None
                    and tuple(w.shape) == pre_shape
                    and _matches_rowmajor_probes(w, probes)
                    and isinstance(w_scale, torch.Tensor)
                    and w_scale.is_cuda
                    and w_scale.dtype == torch.float32
                    and w_scale.ndim == 2
                ):
                    n, k = int(w.shape[0]), int(w.shape[1])
                    if (
                        (n % 64) == 0
                        and (k % 128) == 0
                        and tuple(w_scale.shape) == ((n + 127) // 128, k // 128)
                    ):
                        layer._bw_fp8_1x128_nk_ok = True
                        layer._bw_fp8_n = n
                        layer._bw_fp8_k = k
                        layer._bw_fp8_scale = w_scale.data.contiguous()
                        fp8_mod = _try_import_v03_op("fp8")
                        if fp8_mod is not None and hasattr(fp8_mod, "warmup_fp8_scratch"):
                            fp8_mod.warmup_fp8_scratch(w.device)
                        _warmup_worker_v03_ops(w.device, include_vocab_topk=use_vocab_topk)
            except Exception:
                layer._bw_fp8_1x128_nk_ok = False
            return res

        def _around_fp8_apply(
            original_fn,
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: Optional[torch.Tensor] = None,
        ):
            if (
                bias is None
                and getattr(layer, "_bw_fp8_1x128_nk_ok", False)
                and isinstance(x, torch.Tensor)
                and x.is_cuda
                and x.dtype == torch.bfloat16
                and is_sm120_device(x.device)
                and _has_native_op("fp8_swapab_gemm")
                and _has_native_op("quant_bf16_to_fp8_1x128")
                and hasattr(layer, "weight")
                and layer.weight.element_size() == 1
                and layer.weight.ndim == 2
                and layer.weight.is_contiguous()
            ):
                fp8_mod = _try_import_v03_op("fp8")
                w_scale = getattr(
                    layer,
                    "_bw_fp8_scale",
                    getattr(layer, "weight_scale_inv", getattr(layer, "weight_scale", None)),
                )
                if fp8_mod is not None and isinstance(w_scale, torch.Tensor) and w_scale.is_cuda:
                    x_2d = x if x.ndim == 2 else x.reshape(-1, x.shape[-1])
                    m, k = int(x_2d.shape[0]), int(x_2d.shape[1])
                    n = int(layer.weight.shape[0])
                    if (
                        1 <= m <= fp8_max_m
                        and fp8_mod.is_fp8_swapab_eligible(m, n, k)
                        and int(layer.weight.shape[1]) == k
                        and w_scale.dtype == torch.float32
                        and w_scale.ndim == 2
                        and tuple(w_scale.shape) == ((n + 127) // 128, k // 128)
                    ):
                        scratch = fp8_mod.get_fp8_scratch(x_2d.device, m, n, k)
                        act_fp8 = scratch["act_fp8"]
                        act_sc = scratch["act_sc"]
                        x_c = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
                        torch.ops.blackwell_nvfp4.quant_bf16_to_fp8_1x128(x_c, act_fp8, act_sc)
                        _log_once(
                            "sglang_fp8_1x128_dispatch",
                            "Dispatched SM120a 2x mxf8f6f4 FP8 1x128 linear in SGLang (M=%d, N=%d, K=%d).",
                            m,
                            n,
                            k,
                        )
                        w_sc_c = w_scale if w_scale.is_contiguous() else w_scale.contiguous()
                        out = fp8_mod.fp8_swapab_gemm(
                            act_fp8,
                            act_sc,
                            layer.weight.data,
                            w_sc_c,
                            scale_mode=fp8_mod.SCALE_MODE_BLOCK_1X128,
                            partials=scratch["partials"],
                        )
                        return out if x.ndim == 2 else out.reshape(*x.shape[:-1], n)
            return original_fn(self, layer, x, bias)

        for target in (
            "sglang.srt.layers.quantization.fp8.Fp8LinearMethod.process_weights_after_loading",
            "sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_fp8.CompressedTensorsW8A8Fp8.process_weights_after_loading",
        ):
            _reg(target, _around_fp8_process_weights, HookType.AROUND)

        for target in (
            "sglang.srt.layers.quantization.fp8.Fp8LinearMethod.apply",
            "sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_fp8.CompressedTensorsW8A8Fp8.apply_weights",
        ):
            _reg(target, _around_fp8_apply, HookType.AROUND)

        # Native SM120a 2x mxf8f6f4 FP8 Swap-AB hook for ModelOpt static per-tensor / per-channel
        # FP8 layers (e.g. Qwen3.8-27B wide FP8 GDN/attn layers, Cascade-3-FP8 46 shared-expert linears).
        if use_fp8_swapab and modelopt_fp8_max_m > 0:
            def _around_modelopt_fp8_process_weights(original_fn, self, layer: torch.nn.Module):
                layer._bw_fp8_pt_ok = False
                layer._bw_fp8_pt_w = None
                pre_w = getattr(layer, "weight", None)
                pre_shape = (
                    tuple(int(d) for d in pre_w.shape)
                    if (isinstance(pre_w, torch.Tensor) and pre_w.ndim == 2)
                    else None
                )
                probes = _capture_rowmajor_probes(pre_w) if pre_w is not None else None
                res = original_fn(self, layer)
                try:
                    if bool(getattr(self, "use_marlin", False)):
                        return res
                    w = getattr(layer, "weight", None)
                    w_scale = getattr(layer, "weight_scale", None)
                    in_scale = getattr(layer, "input_scale", None)
                    n_part = int(
                        getattr(layer, "output_size_per_partition", 0)
                        or (pre_shape[0] if pre_shape is not None else 0)
                    )
                    k_part = int(
                        getattr(layer, "input_size_per_partition", 0)
                        or (pre_shape[1] if pre_shape is not None else 0)
                    )
                    min_n = max(64, modelopt_fp8_min_dim)
                    min_k = max(128, modelopt_fp8_min_dim)
                    if (
                        isinstance(w, torch.Tensor)
                        and w.is_cuda
                        and is_sm120_device(w.device)
                        and w.ndim == 2
                        and w.element_size() == 1
                        and n_part >= min_n
                        and (n_part % 64) == 0
                        and k_part >= min_k
                        and (k_part % 128) == 0
                        and isinstance(w_scale, torch.Tensor)
                        and w_scale.is_cuda
                        and w_scale.numel() in (1, n_part)
                        and isinstance(in_scale, torch.Tensor)
                        and in_scale.is_cuda
                        and in_scale.numel() == 1
                    ):
                        w_nk = _resolve_modelopt_fp8_nk_weight(w, n_part, k_part, probes)
                        if w_nk is not None:
                            w_sc_f32 = w_scale.data.reshape(-1).to(torch.float32).contiguous()
                            in_sc_f32 = in_scale.data.reshape(1).to(torch.float32).contiguous()
                            act_sc_64 = in_sc_f32.expand(64).contiguous()
                            inv_in_sc = (1.0 / in_sc_f32.clamp_min(1.0e-30)).contiguous()
                            layer._bw_fp8_pt_ok = True
                            layer._bw_fp8_pt_w = w_nk
                            layer._bw_fp8_pt_w_scale = w_sc_f32
                            layer._bw_fp8_pt_in_scale = in_sc_f32
                            layer._bw_fp8_pt_act_scale_64 = act_sc_64
                            layer._bw_fp8_pt_inv_in_scale = inv_in_sc
                            layer._bw_fp8_pt_n = n_part
                            layer._bw_fp8_pt_k = k_part
                            layer._bw_fp8_pt_max_m = modelopt_fp8_max_m
                            fp8_mod = _try_import_v03_op("fp8")
                            layer._bw_fp8_pt_mod = fp8_mod
                            if fp8_mod is not None and hasattr(fp8_mod, "warmup_fp8_scratch"):
                                try:
                                    fp8_mod.warmup_fp8_scratch(
                                        w.device,
                                        max_m=modelopt_fp8_max_m,
                                        max_k=max(k_part, 4096),
                                        max_n=max(n_part, 4096),
                                    )
                                except TypeError:
                                    fp8_mod.warmup_fp8_scratch(w.device)
                            _warmup_worker_v03_ops(w.device, include_vocab_topk=use_vocab_topk)
                            _log_once(
                                "sglang_modelopt_fp8_ready",
                                "SGLang ModelOptFp8LinearMethod SM120a Swap-AB hook armed on %s (N=%d, K=%d, max_m=%d).",
                                w.device,
                                n_part,
                                k_part,
                                modelopt_fp8_max_m,
                            )
                except Exception:
                    layer._bw_fp8_pt_ok = False
                    layer._bw_fp8_pt_w = None
                return res

            def _around_modelopt_fp8_apply(
                original_fn,
                self,
                layer: torch.nn.Module,
                x: torch.Tensor,
                bias: Optional[torch.Tensor] = None,
            ):
                # Ultra-fast exit on M > max_m, biased, or non-armed layers (zero import/CUDA/op lookups).
                if (
                    bias is None
                    and getattr(layer, "_bw_fp8_pt_ok", False)
                    and isinstance(x, torch.Tensor)
                    and x.dtype == torch.bfloat16
                ):
                    if x.ndim == 2:
                        m = x.shape[0]
                        k = x.shape[1]
                        x_2d = x
                    else:
                        k = x.shape[-1]
                        m = x.numel() // k if k > 0 else 0
                        x_2d = None
                    if (
                        1 <= m <= layer._bw_fp8_pt_max_m
                        and k == layer._bw_fp8_pt_k
                        and x.is_cuda
                        and not _is_sglang_deterministic_enabled()
                        and _has_native_op("fp8_swapab_gemm")
                    ):
                        fp8_mod = getattr(layer, "_bw_fp8_pt_mod", None) or _try_import_v03_op("fp8")
                        if fp8_mod is not None:
                            n = layer._bw_fp8_pt_n
                            if x_2d is None:
                                x_2d = x.reshape(m, k)
                            x_c = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
                            q_fp8 = _quantize_bf16_to_fp8_static(
                                x_c,
                                layer._bw_fp8_pt_in_scale,
                                layer._bw_fp8_pt_inv_in_scale,
                            )
                            if q_fp8 is not None:
                                partials = _get_fp8_partials_only(fp8_mod, x_2d.device, m, n, k)
                                act_sc = layer._bw_fp8_pt_act_scale_64[:m]
                                _log_once(
                                    "sglang_modelopt_fp8_dispatch",
                                    "Dispatched SM120a 2x mxf8f6f4 ModelOpt FP8 Swap-AB in SGLang (M=%d, N=%d, K=%d).",
                                    m,
                                    n,
                                    k,
                                )
                                out = fp8_mod.fp8_swapab_gemm(
                                    q_fp8,
                                    act_sc,
                                    layer._bw_fp8_pt_w,
                                    layer._bw_fp8_pt_w_scale,
                                    scale_mode=fp8_mod.SCALE_MODE_PER_TENSOR_OR_CHANNEL,
                                    partials=partials,
                                )
                                return out if x.ndim == 2 else out.reshape(*x.shape[:-1], n)
                return original_fn(self, layer, x, bias)

            _reg(
                "sglang.srt.layers.quantization.modelopt_quant.ModelOptFp8LinearMethod.process_weights_after_loading",
                _around_modelopt_fp8_process_weights,
                HookType.AROUND,
            )
            _reg(
                "sglang.srt.layers.quantization.modelopt_quant.ModelOptFp8LinearMethod.apply",
                _around_modelopt_fp8_apply,
                HookType.AROUND,
            )

    # Native SM120a INT8 SmoothQuant (dp4a M=1 + s8 MMA 2 <= M <= 64) linear hooks.
    if use_int8:
        def _around_int8_process_weights(original_fn, self, layer: torch.nn.Module):
            layer._bw_int8_nk_ok = False
            pre_w = getattr(layer, "weight", None)
            probes = _capture_rowmajor_probes(pre_w) if pre_w is not None else None
            pre_shape = tuple(pre_w.shape) if (isinstance(pre_w, torch.Tensor) and pre_w.ndim == 2) else None
            res = original_fn(self, layer)
            try:
                w = getattr(layer, "weight", None)
                w_scale = getattr(layer, "weight_scale", None)
                is_static = bool(getattr(self, "is_static_input_scheme", False))
                is_sym = bool(getattr(self, "input_symmetric", True))
                if (
                    not is_static
                    and is_sym
                    and getattr(layer, "input_scale", None) is None
                    and isinstance(w, torch.Tensor)
                    and w.is_cuda
                    and is_sm120_device(w.device)
                    and w.dtype == torch.int8
                    and w.ndim == 2
                    and w.is_contiguous()
                    and pre_shape is not None
                    and tuple(w.shape) == pre_shape
                    and _matches_rowmajor_probes(w, probes)
                    and isinstance(w_scale, torch.Tensor)
                    and w_scale.is_cuda
                ):
                    n, k = int(w.shape[0]), int(w.shape[1])
                    if (n % 64) == 0 and (k % 128) == 0 and w_scale.numel() == n:
                        layer._bw_int8_nk_ok = True
                        layer._bw_int8_w_scale = w_scale.data.reshape(n).to(torch.float32).contiguous()
                        int8_mod = _try_import_v03_op("int8")
                        if int8_mod is not None and hasattr(int8_mod, "warmup_int8_scratch"):
                            int8_mod.warmup_int8_scratch(w.device)
                        _warmup_worker_v03_ops(w.device, include_vocab_topk=use_vocab_topk)
            except Exception:
                layer._bw_int8_nk_ok = False
            return res

        def _around_int8_apply(
            original_fn,
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: Optional[torch.Tensor] = None,
        ):
            if (
                bias is None
                and isinstance(x, torch.Tensor)
                and x.is_cuda
                and is_sm120_device(x.device)
                and _has_native_op("int8_swapab_gemm")
                and hasattr(layer, "weight")
                and layer.weight.dtype == torch.int8
                and layer.weight.ndim == 2
                and layer.weight.is_contiguous()
            ):
                int8_mod = _try_import_v03_op("int8")
                if int8_mod is not None:
                    x_2d = x if x.ndim == 2 else x.reshape(-1, x.shape[-1])
                    m, k = int(x_2d.shape[0]), int(x_2d.shape[1])
                    n = int(layer.weight.shape[0])
                    if int8_mod.is_int8_swapab_eligible(m, n, k) and int(layer.weight.shape[1]) == k:
                        w_scale = getattr(layer, "_bw_int8_w_scale", getattr(layer, "weight_scale", None))
                        if (
                            isinstance(w_scale, torch.Tensor)
                            and w_scale.is_cuda
                            and w_scale.dtype == torch.float32
                            and w_scale.numel() == n
                        ):
                            if x.dtype == torch.bfloat16 and getattr(layer, "_bw_int8_nk_ok", False):
                                scratch = int8_mod.get_int8_scratch(x_2d.device, m, n, k)
                                act_i8 = scratch["act_i8"]
                                act_sc = scratch["act_sc"]
                                x_c = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
                                if _has_native_op("int8_per_token_quant"):
                                    torch.ops.blackwell_nvfp4.int8_per_token_quant(x_c, act_i8, act_sc)
                                else:
                                    xf = x_c.float()
                                    amax = xf.abs().amax(dim=-1, keepdim=True)
                                    valid = amax >= 1.0e-30
                                    act_sc.copy_(torch.where(valid, amax * (1.0 / 127.0), 0.0).squeeze(-1))
                                    inv_s = torch.where(valid, 127.0 / amax.clamp_min(1.0e-30), 0.0)
                                    act_i8.copy_((xf * inv_s).round().clamp(-127.0, 127.0).to(torch.int8))
                                _log_once(
                                    "sglang_int8_bf16_dispatch",
                                    "Dispatched SM120a INT8 SmoothQuant (BF16->INT8) in SGLang (M=%d, N=%d, K=%d).",
                                    m,
                                    n,
                                    k,
                                )
                                w_sc_c = w_scale if w_scale.is_contiguous() else w_scale.contiguous()
                                out = int8_mod.int8_swapab_gemm(
                                    act_i8,
                                    act_sc,
                                    layer.weight.data,
                                    w_sc_c,
                                    partials=scratch["partials"],
                                )
                                return out if x.ndim == 2 else out.reshape(*x.shape[:-1], n)
                            if x.dtype == torch.int8 and getattr(layer, "_bw_int8_nk_ok", False):
                                act_scale = getattr(layer, "_bw_act_scale", None)
                                if (
                                    isinstance(act_scale, torch.Tensor)
                                    and act_scale.is_cuda
                                    and act_scale.dtype == torch.float32
                                    and act_scale.numel() >= m
                                ):
                                    scratch = int8_mod.get_int8_scratch(x_2d.device, m, n, k)
                                    _log_once(
                                        "sglang_int8_dispatch",
                                        "Dispatched SM120a INT8 SmoothQuant (prequant) in SGLang (M=%d, N=%d, K=%d).",
                                        m,
                                        n,
                                        k,
                                    )
                                    out = int8_mod.int8_swapab_gemm(
                                        x_2d.contiguous(),
                                        act_scale.contiguous(),
                                        layer.weight.data,
                                        w_scale.data.contiguous(),
                                        partials=scratch["partials"],
                                    )
                                    return out if x.ndim == 2 else out.reshape(*x.shape[:-1], n)
            return original_fn(self, layer, x, bias)

        for target in (
            "sglang.srt.layers.quantization.w8a8_int8.W8A8Int8LinearMethod.process_weights_after_loading",
            "sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_int8.CompressedTensorsW8A8Int8.process_weights_after_loading",
        ):
            _reg(target, _around_int8_process_weights, HookType.AROUND)

        for target in (
            "sglang.srt.layers.quantization.w8a8_int8.W8A8Int8LinearMethod.apply",
            "sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_int8.CompressedTensorsW8A8Int8.apply_weights",
        ):
            _reg(target, _around_int8_apply, HookType.AROUND)

    # NOTE: Never call vocab_topk_warmup() here during register_linear_hooks()!
    # SGLang calls register() in parent HTTP server, tokenizer, and detokenizer processes;
    # initializing CUDA there creates ~1.45 GB/process extra CUDA contexts under
    # CUDA_MODULE_LOADING=EAGER (~2.94 GB VRAM stolen from TP worker KV/Mamba pools).
    # Worker-side weight loaders call _warmup_worker_v03_ops(dev) instead.

    # Safe LogitsProcessor + Sampler hooks for bit-exact logit_softcap_topk64 (e.g. Gemma-4
    # softcap=30.0, V=262144) and opt-in EC-Screen / CSV-Decode screened lm_head (default OFF).
    # Preserves full [B, V] next_token_logits shape contracts across SGLang.
    def _around_logits_processor_forward(
        original_fn,
        self,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        lm_head: torch.nn.Module,
        logits_metadata,
        aux_hidden_states=None,
        *args,
        **kwargs,
    ):
        scr_mode = _screened_lmhead_mode()
        cfg = getattr(self, "config", None)
        softcap = float(
            getattr(
                self,
                "soft_cap",
                getattr(
                    self,
                    "final_logit_softcapping",
                    getattr(cfg, "final_logit_softcapping", 0.0) if cfg is not None else 0.0,
                ),
            )
            or 0.0
        )
        # Fast-exit with zero CUDA/SM120 checks when neither screened lm_head nor softcap applies.
        if (
            (scr_mode in ("ec_screen", "csv_decode") or (use_vocab_topk and softcap > 0.0))
            and aux_hidden_states is None
            and isinstance(hidden_states, torch.Tensor)
            and hidden_states.ndim == 2
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.is_cuda
            and not bool(getattr(logits_metadata, "return_logprob", False))
            and not bool(getattr(logits_metadata, "return_hidden_states", False))
            and getattr(logits_metadata, "spec_info", None) is None
            and _is_sm120_cached(hidden_states.device)
        ):
            fmode = getattr(logits_metadata, "forward_mode", None)
            is_decode_fn = getattr(fmode, "is_decode", None)
            sampling_info = getattr(logits_metadata, "sampling_info", None)
            is_pure_greedy_decode = (
                callable(is_decode_fn)
                and bool(is_decode_fn())
                and _sampling_info_allows_fast_topk(sampling_info)
                and _sampling_info_is_all_greedy(sampling_info)
            )
            if is_pure_greedy_decode:
                tp_size = int(getattr(self, "tp_size", getattr(lm_head, "tp_size", 1)) or 1)
                m = int(hidden_states.shape[0])
                logit_scale = float(
                    getattr(
                        self,
                        "logit_scale",
                        getattr(cfg, "logit_scale", 1.0) if cfg is not None else 1.0,
                    )
                    or 1.0
                )
                cfg_vocab = getattr(cfg, "vocab_size", None) if cfg is not None else None
                # 1) Opt-in certified exact EC-Screen (M <= 4) / CSV-Decode (M <= 8) (default OFF).
                scr_max_m = 4 if scr_mode == "ec_screen" else _select_csv_decode_max_m()
                if (
                    1 <= m <= scr_max_m
                    and tp_size == 1
                    and scr_mode in ("ec_screen", "csv_decode")
                    and getattr(lm_head, "bias", None) is None
                    and logit_scale > 0.0
                ):
                    scr_res = apply_vocab_topk_or_screened_lmhead(
                        hidden_states,
                        lm_head_module=lm_head,
                        logit_scale=logit_scale,
                        max_vocab_size=int(cfg_vocab) if cfg_vocab is not None else None,
                    )
                    if isinstance(scr_res, dict) and isinstance(scr_res.get("out_token"), torch.Tensor):
                        try:
                            from sglang.srt.layers.logits_processor import LogitsProcessorOutput

                            lp_out = LogitsProcessorOutput(next_token_logits=None)
                            lp_out._bw_screened_token_ids = scr_res["out_token"].to(torch.int64).reshape(m)
                            lp_out._bw_screened_result = scr_res
                            return lp_out
                        except Exception:
                            pass

                # 2) Bit-exact zero-tanhf deferred softcap path (e.g. Gemma-4 softcap=30.0, V=262144):
                #    avoids full-vocab FP32 cast + tanhf while keeping exact [B, V] next_token_logits shape!
                qmethod = getattr(lm_head, "quant_method", None)
                is_unquant = (qmethod is None) or ("unquant" in type(qmethod).__name__.lower())
                lm_w = getattr(lm_head, "weight", None)
                vocab_ok = (
                    isinstance(lm_w, torch.Tensor)
                    and lm_w.ndim == 2
                    and lm_w.dtype == torch.bfloat16
                    and (cfg_vocab is None or int(lm_w.shape[0]) >= int(cfg_vocab))
                )
                if (
                    use_vocab_topk
                    and softcap > 0.0
                    and tp_size == 1
                    and getattr(lm_head, "bias", None) is None
                    and is_unquant
                    and vocab_ok
                    and _has_native_op("logit_softcap_topk64")
                ):
                    raw_logits = torch.nn.functional.linear(hidden_states, lm_w)
                    if cfg_vocab is not None and int(raw_logits.shape[1]) > int(cfg_vocab):
                        raw_logits = raw_logits[:, : int(cfg_vocab)].contiguous()
                    topk_res = apply_vocab_topk_or_screened_lmhead(
                        raw_logits,
                        softcap=softcap,
                        logit_scale=logit_scale,
                    )
                    if topk_res is not None:
                        _, _, argmax_i32 = topk_res
                        try:
                            from sglang.srt.layers.logits_processor import LogitsProcessorOutput

                            lp_out = LogitsProcessorOutput(next_token_logits=raw_logits)
                            lp_out._bw_screened_token_ids = argmax_i32.to(torch.int64).reshape(m)
                            lp_out._bw_deferred_softcap = softcap
                            lp_out._bw_deferred_logit_scale = logit_scale
                            return lp_out
                        except Exception:
                            pass

        return original_fn(
            self,
            input_ids,
            hidden_states,
            lm_head,
            logits_metadata,
            aux_hidden_states,
            *args,
            **kwargs,
        )

    def _around_sampler_forward(
        original_fn,
        self,
        logits_output,
        sampling_info,
        return_logprob: bool = False,
        top_logprobs_nums=None,
        token_ids_logprobs=None,
        *args,
        **kwargs,
    ):
        no_logprobs = (
            not bool(return_logprob)
            and not top_logprobs_nums
            and not token_ids_logprobs
        )
        # Fast-path 1: pre-computed bit-exact token IDs from screened lm_head or deferred softcap.
        precomputed_ids = getattr(logits_output, "_bw_screened_token_ids", None)
        if (
            isinstance(precomputed_ids, torch.Tensor)
            and no_logprobs
            and _sampling_info_allows_fast_topk(sampling_info)
            and _sampling_info_is_all_greedy(sampling_info)
        ):
            return precomputed_ids

        # Fast-path 2: SM120a bit-exact pigeonhole top-64 on BF16 [B, V] logits (greedy or top_k <= 64).
        logits = getattr(logits_output, "next_token_logits", None)
        softcap = float(getattr(logits_output, "_bw_deferred_softcap", 0.0) or 0.0)
        logit_scale = float(getattr(logits_output, "_bw_deferred_logit_scale", 1.0) or 1.0)
        if (
            use_vocab_topk
            and no_logprobs
            and isinstance(logits, torch.Tensor)
            and logits.ndim == 2
            and logits.dtype == torch.bfloat16
            and logits.is_cuda
            and int(logits.shape[1]) >= 64
            and _is_sm120_cached(logits.device)
            and _has_native_op("logit_softcap_topk64")
            and _sampling_info_allows_fast_topk(sampling_info)
        ):
            if _sampling_info_is_all_greedy(sampling_info):
                topk_res = apply_vocab_topk_or_screened_lmhead(
                    logits,
                    softcap=softcap,
                    logit_scale=logit_scale,
                )
                if topk_res is not None:
                    _, _, argmax_i32 = topk_res
                    return argmax_i32.to(torch.int64)
            elif _sampling_info_max_topk_leq_64(sampling_info):
                topk_res = apply_vocab_topk_or_screened_lmhead(
                    logits,
                    softcap=softcap,
                    logit_scale=logit_scale,
                )
                if topk_res is not None:
                    top64_vals, top64_ids, _ = topk_res
                    sampled = _sample_from_top64_exact(top64_vals, top64_ids, sampling_info)
                    if sampled is not None:
                        return sampled

        # Fail-closed safety: materialize deferred softcap before delegating to stock Sampler.
        _materialize_deferred_softcap_inplace(logits_output)
        return original_fn(
            self,
            logits_output,
            sampling_info,
            return_logprob,
            top_logprobs_nums,
            token_ids_logprobs,
            *args,
            **kwargs,
        )

    HookRegistry.register(
        "sglang.srt.layers.logits_processor.LogitsProcessor.forward",
        _around_logits_processor_forward,
        HookType.AROUND,
        required=False,
    )
    HookRegistry.register(
        "sglang.srt.layers.sampler.Sampler.forward",
        _around_sampler_forward,
        HookType.AROUND,
        required=False,
    )
