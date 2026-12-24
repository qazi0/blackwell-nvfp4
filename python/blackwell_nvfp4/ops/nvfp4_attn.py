"""SM120a PTX 9.1 NVFP4 Global NoPE Split-KV FlashAttention operator wrapper.

Supports:
  1. Direct dispatch via `torch.ops.blackwell_nvfp4.nvfp4_nope_attn` when compiled
     into `_C` (or loaded via our cached JIT extension loader).
  2. Automatic CUDA-graph-safe pre-allocated workspace and carveout warmup.
  3. Zero-copy consumption of SGLang's exact paged NVFP4 KV buffers (both NHD and
     strided HND views, with block-16 fp8_e4m3fn scales or unit-scale fast path).
"""

from __future__ import annotations

import logging
import math
import os
import threading
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import torch

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()
_LOADED = False
_LOAD_FAILED = False
_WORKSPACE_BY_DEVICE: Dict[Tuple[int, int], torch.Tensor] = {}
_CAPTURED_WORKSPACE_PTRS: set[int] = set()
_RETIRED_WORKSPACES: List[torch.Tensor] = []
_WARMED_DEVICES: set[int] = set()
_FAKE_REGISTERED = False

# 64 MB static FP32 scratch per (device, stream) (16M floats): covers B=1..16, q_len=1..64 with Split-KV.
DEFAULT_WORKSPACE_BYTES = 64 * 1024 * 1024


def _find_csrc_root() -> Optional[Path]:
    """Locate the blackwell-nvfp4 csrc directory for on-demand JIT compilation."""
    candidates = [
        Path(__file__).resolve().parents[3] / "csrc",
        Path("/opt/blackwell-nvfp4/csrc"),
    ]
    env_root = os.environ.get("BLACKWELL_NVFP4_CSRC_DIR")
    if env_root:
        candidates.insert(0, Path(env_root))
    for p in candidates:
        if (p / "bindings" / "nvfp4_attn_ops.cu").is_file() and (
            p / "kernels" / "sm120_nvfp4_nope_attn.cuh"
        ).is_file():
            return p
    return None


def _has_registered_op() -> bool:
    ns = getattr(torch.ops, "blackwell_nvfp4", None)
    return ns is not None and hasattr(ns, "nvfp4_nope_attn")


def _register_fake_if_needed() -> None:
    global _FAKE_REGISTERED
    if _FAKE_REGISTERED or not _has_registered_op():
        return
    try:

        @torch.library.register_fake("blackwell_nvfp4::nvfp4_nope_attn")
        def _fake_nvfp4_nope_attn(
            q: torch.Tensor,
            k_cache: torch.Tensor,
            v_cache: torch.Tensor,
            k_sf: Optional[torch.Tensor],
            v_sf: Optional[torch.Tensor],
            block_tables: torch.Tensor,
            seq_lens: torch.Tensor,
            custom_mask: Optional[torch.Tensor],
            workspace: torch.Tensor,
            out: torch.Tensor,
            q_len: int,
            page_size: int,
            is_hnd: bool,
            bmm1_scale: float,
            bmm2_scale: float,
            causal: bool,
            max_seq_len_hint: int,
            use_fp8_tc: bool = False,
        ) -> None:
            torch._check(q.ndim == 3 and q.dtype == torch.bfloat16, lambda: "q must be 3D bf16")
            torch._check(out.shape == q.shape and out.dtype == torch.bfloat16, lambda: "out matches q")

        @torch.library.register_fake("blackwell_nvfp4::bf16_swa_attn")
        def _fake_bf16_swa_attn(
            q: torch.Tensor,
            k_cache: torch.Tensor,
            v_cache: torch.Tensor,
            block_tables: torch.Tensor,
            seq_lens: torch.Tensor,
            custom_mask: Optional[torch.Tensor],
            workspace: torch.Tensor,
            out: torch.Tensor,
            q_len: int,
            page_size: int,
            is_hnd: bool,
            window_left: int,
            bmm1_scale: float,
            bmm2_scale: float,
            causal: bool,
            lse_out: Optional[torch.Tensor] = None,
        ) -> None:
            torch._check(q.ndim == 3 and q.dtype == torch.bfloat16, lambda: "q must be 3D bf16")
            torch._check(out.shape == q.shape and out.dtype == torch.bfloat16, lambda: "out matches q")

        ns = getattr(torch.ops, "blackwell_nvfp4", None)
        if ns is not None and hasattr(ns, "nvfp4_nope_attn_v3"):

            @torch.library.register_fake("blackwell_nvfp4::nvfp4_nope_attn_v3")
            def _fake_nvfp4_nope_attn_v3(
                q: torch.Tensor,
                k_cache: torch.Tensor,
                v_cache: torch.Tensor,
                k_sf: Optional[torch.Tensor],
                v_sf: Optional[torch.Tensor],
                block_tables: torch.Tensor,
                seq_lens: torch.Tensor,
                custom_mask: Optional[torch.Tensor],
                workspace: torch.Tensor,
                out: torch.Tensor,
                q_len: int,
                page_size: int,
                is_hnd: bool,
                bmm1_scale: float,
                bmm2_scale: float,
                causal: bool,
                max_seq_len_hint: int,
                use_fp8_tc: bool = False,
                use_nvfp4_qk: bool = False,
                lse_out: Optional[torch.Tensor] = None,
            ) -> None:
                torch._check(q.ndim == 3 and q.dtype == torch.bfloat16, lambda: "q must be 3D bf16")
                torch._check(out.shape == q.shape and out.dtype == torch.bfloat16, lambda: "out matches q")

        if ns is not None and hasattr(ns, "update_kv_page_bounds_fp8"):

            @torch.library.register_fake("blackwell_nvfp4::update_kv_page_bounds_fp8")
            def _fake_update_kv_page_bounds_fp8(
                k_new: torch.Tensor,
                slot_locs: torch.Tensor,
                k_bounds: torch.Tensor,
                page_size: int,
                sub_page_size: int,
                reset_pages: bool = False,
            ) -> None:
                torch._check(k_new.ndim == 3 and k_new.dtype == torch.bfloat16, lambda: "k_new must be 3D bf16")
                torch._check(k_bounds.ndim == 5, lambda: "k_bounds must be 5D")

        if ns is not None and hasattr(ns, "sparse_page_score_topk"):

            @torch.library.register_fake("blackwell_nvfp4::sparse_page_score_topk")
            def _fake_sparse_page_score_topk(
                q: torch.Tensor,
                k_bounds: torch.Tensor,
                block_tables: torch.Tensor,
                seq_lens: torch.Tensor,
                sparse_block_tables: torch.Tensor,
                eff_seq_lens: torch.Tensor,
                fallback_flags: torch.Tensor,
                score_scratch: torch.Tensor,
                q_len: int,
                page_size: int,
                k_budget_pages: int,
                num_sink_pages: int,
                num_recent_pages: int,
                layer_idx: int,
                dense_first_n_layers: int,
                bmm1_scale: float,
                mass_threshold: float,
            ) -> None:
                torch._check(q.ndim == 3 and q.dtype == torch.bfloat16, lambda: "q must be 3D bf16")
                torch._check(sparse_block_tables.ndim == 3, lambda: "sparse_block_tables must be 3D")

        if ns is not None and hasattr(ns, "fp8_prefill_attn"):

            @torch.library.register_fake("blackwell_nvfp4::fp8_prefill_attn")
            def _fake_fp8_prefill_attn(
                q: torch.Tensor,
                k: torch.Tensor,
                v: torch.Tensor,
                cu_seqlens_q: torch.Tensor,
                cu_seqlens_k: torch.Tensor,
                block_tables: Optional[torch.Tensor],
                smooth_k_workspace: Optional[torch.Tensor],
                out: torch.Tensor,
                max_q_len: int,
                page_size: int,
                is_hnd: bool,
                window_left: int,
                sm_scale: float,
                causal: bool,
                use_smooth_k: bool = True,
            ) -> None:
                torch._check(q.ndim == 3 and q.dtype == torch.bfloat16, lambda: "q must be 3D bf16")
                torch._check(out.shape == q.shape and out.dtype == torch.bfloat16, lambda: "out matches q")

        if ns is not None and hasattr(ns, "xattn_fp8_prefill_attn"):

            @torch.library.register_fake("blackwell_nvfp4::xattn_fp8_prefill_attn")
            def _fake_xattn_fp8_prefill_attn(
                q: torch.Tensor,
                k: torch.Tensor,
                v: torch.Tensor,
                cu_seqlens_q: torch.Tensor,
                cu_seqlens_k: torch.Tensor,
                block_tables: Optional[torch.Tensor],
                smooth_k_workspace: Optional[torch.Tensor],
                block_mask: torch.Tensor,
                score_scratch: torch.Tensor,
                out: torch.Tensor,
                max_q_len: int,
                max_kv_len: int,
                page_size: int,
                is_hnd: bool,
                window_left: int,
                sm_scale: float,
                causal: bool,
                use_smooth_k: bool = True,
                stride_s: int = 8,
                num_sink_blocks: int = 2,
                num_local_blocks: int = 8,
                min_dense_blocks: int = 64,
                mass_threshold: float = 0.95,
                dense_fallback_ratio: float = 0.50,
            ) -> None:
                torch._check(q.ndim == 3 and q.dtype == torch.bfloat16, lambda: "q must be 3D bf16")
                torch._check(out.shape == q.shape and out.dtype == torch.bfloat16, lambda: "out matches q")

        if ns is not None and hasattr(ns, "nvfp4_cascade_prefix_merge"):

            @torch.library.register_fake("blackwell_nvfp4::nvfp4_cascade_prefix_merge")
            def _fake_nvfp4_cascade_prefix_merge(
                o_prefix: torch.Tensor,
                lse_prefix: torch.Tensor,
                o_suffix: torch.Tensor,
                lse_suffix: torch.Tensor,
                out: torch.Tensor,
                lse_out: Optional[torch.Tensor] = None,
                lse_is_log2: bool = True,
            ) -> None:
                torch._check(out.shape == o_prefix.shape, lambda: "out matches o_prefix")

        _FAKE_REGISTERED = True
    except RuntimeError:
        _FAKE_REGISTERED = True


def ensure_nvfp4_attn_loaded() -> bool:
    """Ensure `torch.ops.blackwell_nvfp4.nvfp4_nope_attn` is loaded and ready."""
    global _LOADED, _LOAD_FAILED
    if _LOADED and _has_registered_op():
        return True
    if _LOAD_FAILED:
        return False

    with _LOCK:
        if _has_registered_op():
            _register_fake_if_needed()
            _LOADED = True
            return True
        if _LOAD_FAILED:
            return False

        csrc = _find_csrc_root()
        if csrc is None:
            _LOAD_FAILED = True
            return False

        try:
            from torch.utils.cpp_extension import load

            build_dir = os.environ.get(
                "BLACKWELL_NVFP4_ATTN_BUILD_DIR",
                os.path.join(os.path.expanduser("~"), ".cache", "blackwell_nvfp4", "nvfp4_attn_ext"),
            )
            os.makedirs(build_dir, exist_ok=True)
            extra_cuda_cflags = [
                "-O3",
                "-DNDEBUG",
                "-std=c++20",
                "-gencode=arch=compute_120a,code=sm_120a",
                "--expt-relaxed-constexpr",
                "--expt-extended-lambda",
                "-Xcudafe=--diag_suppress=177",
                "-Xcudafe=--diag_suppress=2361",
            ]
            load(
                name="blackwell_nvfp4_attn_ext",
                sources=[str(csrc / "bindings" / "nvfp4_attn_ops.cu")],
                extra_include_paths=[str(csrc), str(csrc / "common"), str(csrc / "kernels")],
                extra_cflags=["-O3", "-std=c++20"],
                extra_cuda_cflags=extra_cuda_cflags,
                build_directory=build_dir,
                is_python_module=False,
                verbose=False,
            )
            _register_fake_if_needed()
            _LOADED = _has_registered_op()
            return _LOADED
        except Exception as exc:
            logger.warning("Failed to JIT-compile blackwell_nvfp4 nvfp4_nope_attn: %s", exc)
            _LOAD_FAILED = True
            return False


def resolve_nvfp4_qk_enabled(
    q_len_per_req: int,
    *,
    head_dim: int = 128,
    device: Optional[torch.device] = None,
    explicit_override: Optional[bool] = None,
) -> bool:
    """Resolve whether Kernel 3B (native NVFP4 Q*K^T verify, `use_nvfp4_qk=True`) should run.

    Defaults to ON on SM120+ when `nvfp4_nope_attn_v3` is registered, `head_dim == 128`,
    and `q_len_per_req >= 8` (covering K=8, K=16, B=24, and V=64). Honors both
    `BLACKWELL_NVFP4_USE_NVFP4_QK` and legacy `BLACKWELL_NVFP4_NVFP4_QK` (`0`/`false`/`no`/`off`
    disables as an explicit escape hatch; `1`/`true`/`yes`/`on` enables for any `q_len >= 5`).
    """
    if int(head_dim) != 128 or int(q_len_per_req) <= 4:
        return False
    op_ns = getattr(torch.ops, "blackwell_nvfp4", None)
    if op_ns is None or not hasattr(op_ns, "nvfp4_nope_attn_v3"):
        return False
    if explicit_override is not None:
        return bool(explicit_override)
    raw = os.environ.get(
        "BLACKWELL_NVFP4_USE_NVFP4_QK",
        os.environ.get("BLACKWELL_NVFP4_NVFP4_QK"),
    )
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "no", "off")
    if int(q_len_per_req) < 8:
        return False
    if device is not None and getattr(device, "type", None) == "cuda" and torch.cuda.is_available():
        try:
            major, _ = torch.cuda.get_device_capability(device)
            if major < 12:
                return False
        except Exception:
            pass
    return True


def _current_stream_ptr(dev: torch.device) -> int:
    if dev.type != "cuda" or not torch.cuda.is_available():
        return 0
    return int(torch.cuda.current_stream(dev).cuda_stream)


def _default_stream_ptr(dev: torch.device) -> int:
    if dev.type != "cuda" or not torch.cuda.is_available():
        return 0
    return int(torch.cuda.default_stream(dev).cuda_stream)


def _resolve_dev(device: Union[torch.device, str, int]) -> Tuple[torch.device, int]:
    dev = torch.device("cuda", device) if isinstance(device, int) else torch.device(device)
    if dev.type == "cuda":
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        dev = torch.device("cuda", idx)
    else:
        idx = dev.index if dev.index is not None else 0
    return dev, int(idx)


def _ws_ptr(t: torch.Tensor) -> int:
    fn = getattr(t, "data_ptr", None)
    return int(fn()) if callable(fn) else id(t)


def get_nvfp4_attn_workspace(
    device: Union[torch.device, str, int], min_bytes: int = DEFAULT_WORKSPACE_BYTES
) -> torch.Tensor:
    """Return a pre-allocated static uint8 workspace for Split-KV partials.

    Workspaces are keyed by `(device_index, cuda_stream)` so concurrent streams never
    alias mutable partials. During CUDA graph capture, falls back only to a pre-warmed
    `(device_index, default_stream)` workspace (supporting PyTorch's transient capture
    stream for serialized default-stream replay); for concurrent multi-stream graph
    replay, warm and capture each graph on its own dedicated `torch.cuda.Stream` or
    pass an explicit `workspace_buffer`. Any workspace whose address was captured is
    retired rather than freed if a later eager call grows the cache (zero graph UAF).
    """
    dev, idx = _resolve_dev(device)
    key = (idx, _current_stream_ptr(dev))
    capturing = bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
    buf = _WORKSPACE_BY_DEVICE.get(key)
    if buf is not None and buf.numel() >= min_bytes:
        if capturing:
            with _LOCK:
                _CAPTURED_WORKSPACE_PTRS.add(_ws_ptr(buf))
        return buf
    if capturing:
        default_buf = _WORKSPACE_BY_DEVICE.get((idx, _default_stream_ptr(dev)))
        if default_buf is not None and default_buf.numel() >= min_bytes:
            with _LOCK:
                _CAPTURED_WORKSPACE_PTRS.add(_ws_ptr(default_buf))
            return default_buf
        raise RuntimeError(
            "nvfp4_nope_attn workspace was not pre-allocated before CUDA graph capture. "
            "Call warmup_nvfp4_attn(device) on the capture or default stream prior to capture."
        )
    with _LOCK:
        buf = _WORKSPACE_BY_DEVICE.get(key)
        if buf is None or buf.numel() < min_bytes:
            if buf is not None and _ws_ptr(buf) in _CAPTURED_WORKSPACE_PTRS:
                _RETIRED_WORKSPACES.append(buf)
            buf = torch.empty((max(min_bytes, DEFAULT_WORKSPACE_BYTES),), dtype=torch.uint8, device=dev)
            _WORKSPACE_BY_DEVICE[key] = buf
    return buf


def release_nvfp4_attn_workspaces(device: Optional[Union[torch.device, str, int]] = None) -> None:
    """Release cached Split-KV attention workspaces across all streams."""
    with _LOCK:
        if device is None:
            _WORKSPACE_BY_DEVICE.clear()
            _CAPTURED_WORKSPACE_PTRS.clear()
            _RETIRED_WORKSPACES.clear()
            _WARMED_DEVICES.clear()
            return
        _dev, idx = _resolve_dev(device)
        for k in [key for key in _WORKSPACE_BY_DEVICE if key[0] == idx]:
            _WORKSPACE_BY_DEVICE.pop(k, None)
        _WARMED_DEVICES.discard(idx)


def warmup_nvfp4_attn(device: Optional[Union[torch.device, str, int]] = None) -> bool:
    """Load extension, register SMEM carveouts, and pre-allocate stream-local workspace."""
    if not torch.cuda.is_available():
        return False
    dev, idx = _resolve_dev(torch.cuda.current_device() if device is None else device)
    major, _ = torch.cuda.get_device_capability(dev)
    if major != 12:
        return False
    if not ensure_nvfp4_attn_loaded():
        return False
    if not torch.cuda.is_current_stream_capturing():
        if idx not in _WARMED_DEVICES:
            with torch.cuda.device(dev):
                torch.ops.blackwell_nvfp4.init_nvfp4_attn_carveouts()
            with _LOCK:
                _WARMED_DEVICES.add(idx)
        get_nvfp4_attn_workspace(dev)
    return True


def _allowed_packed_mask_dtypes() -> Tuple[torch.dtype, ...]:
    dtypes = []
    for name in ("uint16", "int16"):
        dt = getattr(torch, name, None)
        if dt is not None:
            dtypes.append(dt)
    return tuple(dtypes)


def resolve_spec_custom_mask(
    mask: Optional[torch.Tensor],
    *,
    bs: int,
    q_len: int,
    default_causal_masks: Tuple[Any, ...] = (),
) -> Optional[torch.Tensor]:
    """Validate and resolve a speculative custom mask for SM120a attention kernels.

    Returns ``None`` when ``mask`` is absent or is one of SGLang's default
    lower-triangular causal masks (allowing our kernels to apply exact causal
    masking natively without reading mask memory).

    For any non-default custom mask, validates strictly and raises ``ValueError``
    on malformed dtypes (such as ``float16``/``bfloat16``), non-3D shapes (such
    as flattened 1D Eagle masks), insufficient batch rows, or width mismatches so
    invalid masks fail closed instead of falling back or corrupting attention.
    """
    if mask is None:
        return None
    for cached in default_causal_masks:
        if cached is not None and mask is cached:
            return None
    if not isinstance(mask, torch.Tensor):
        raise ValueError(f"custom_mask must be a torch.Tensor, got {type(mask).__name__}")
    if mask.ndim != 3:
        raise ValueError(
            f"custom_mask must be 3D [>=B, q_len, q_len|words], got shape {tuple(mask.shape)}"
        )
    if mask.shape[0] < bs or mask.shape[1] != q_len:
        raise ValueError(
            f"custom_mask shape {tuple(mask.shape)} incompatible with bs={bs}, q_len={q_len}"
        )
    if mask.dtype == torch.bool:
        if mask.shape[2] != q_len:
            raise ValueError(
                f"bool custom_mask must have shape [>=B, {q_len}, {q_len}], got {tuple(mask.shape)}"
            )
        return mask[:bs]
    if mask.dtype not in _allowed_packed_mask_dtypes():
        raise ValueError(
            f"packed custom_mask must be uint16/int16 (or bool), got dtype={mask.dtype}"
        )
    min_words = (q_len + 15) // 16
    if mask.shape[2] < min_words or mask.shape[2] > 4:
        raise ValueError(
            f"packed custom_mask words_per_row must be in [{min_words}, 4] for q_len={q_len}, "
            f"got {mask.shape[2]}"
        )
    return mask[:bs]


def pack_bool_tree_mask_to_u16(local_mask: torch.Tensor) -> torch.Tensor:
    """Convert a [B, q_len, q_len] bool mask into XQA-compatible [B, q_len, words] uint16 bitmask."""
    if local_mask.ndim != 3 or local_mask.shape[1] != local_mask.shape[2]:
        raise ValueError(f"Expected [B, q_len, q_len] bool mask, got {tuple(local_mask.shape)}")
    bs, q_len, _ = local_mask.shape
    words_per_row = ((q_len + 31) // 32) * 2
    padded_bits = words_per_row * 16
    mask_u8 = local_mask.to(torch.uint8)
    if padded_bits > q_len:
        pad = torch.zeros((bs, q_len, padded_bits - q_len), dtype=torch.uint8, device=local_mask.device)
        mask_u8 = torch.cat([mask_u8, pad], dim=-1)
    bits = mask_u8.view(bs, q_len, words_per_row, 16)
    shifts = (1 << torch.arange(16, dtype=torch.int32, device=local_mask.device)).view(1, 1, 1, 16)
    packed_i32 = (bits.to(torch.int32) * shifts).sum(dim=-1)
    return packed_i32.to(torch.uint16).contiguous()


def can_run_nvfp4_nope_attn(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    *,
    q_len_per_req: int = 1,
    window_left: int = -1,
    sinks: Optional[torch.Tensor] = None,
    kv_layout: str = "HND",
) -> bool:
    """Check whether inputs are eligible for SM120a PTX 9.1 NVFP4 Split-KV attention.

    Supports both RoPE and NoPE models (since RoPE is applied prior to KV cache
    quantization) with head_dim in {128, 256} and GQA group ratio in [1, 16].
    """
    if window_left >= 0 or sinks is not None:
        return False
    if not (isinstance(q, torch.Tensor) and q.is_cuda and q.dtype == torch.bfloat16):
        return False
    if q.ndim != 3 or q.shape[2] not in (128, 256):
        return False
    head_dim = int(q.shape[2])
    if q_len_per_req < 1 or q_len_per_req > 64 or (q.shape[0] % q_len_per_req) != 0:
        return False
    if q.shape[1] <= 0:
        return False
    if k_cache.device != q.device or v_cache.device != q.device:
        return False
    if k_cache.ndim != 4 or v_cache.ndim != 4 or k_cache.shape != v_cache.shape:
        return False
    if k_cache.element_size() != 1 or k_cache.shape[3] != (head_dim // 2) or k_cache.stride(3) != 1:
        return False
    is_hnd = kv_layout.upper() == "HND"
    num_kv_heads = int(k_cache.shape[1] if is_hnd else k_cache.shape[2])
    page_size = int(k_cache.shape[2] if is_hnd else k_cache.shape[1])
    if num_kv_heads <= 0 or (q.shape[1] % num_kv_heads) != 0:
        return False
    gqa = int(q.shape[1]) // num_kv_heads
    if gqa < 1 or gqa > 16:
        return False
    if page_size < 1 or page_size > 256 or (page_size & (page_size - 1)) != 0:
        return False
    return True


def nvfp4_nope_attn(
    q: torch.Tensor,
    kv_cache: Tuple[torch.Tensor, torch.Tensor],
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    kv_cache_sf: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    q_len_per_req: int = 1,
    kv_layout: str = "HND",
    bmm1_scale: Optional[float] = None,
    bmm2_scale: float = 1.0,
    causal: bool = True,
    custom_mask: Optional[torch.Tensor] = None,
    workspace_buffer: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    max_seq_len_hint: int = 0,
    use_fp8_tc: bool = False,
    use_nvfp4_qk: bool = False,
    lse_out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run SM120a PTX 9.1 NVFP4 Global NoPE Split-KV FlashAttention.

    Parameters match SGLang's `TRTLLMHAAttnBackend._run_fixed_q_len_decode` directly
    so no format conversions or buffer copies are required. Supports both 2D
    `[B, max_pages]` dense block tables and 3D `[B, H_kv, max_pages]` per-KV-head
    sparse block tables produced by `sparse_page_score_topk`.
    """
    if not ensure_nvfp4_attn_loaded():
        raise RuntimeError("blackwell_nvfp4 nvfp4_nope_attn CUDA extension is not available.")

    q_c = q if q.is_contiguous() else q.contiguous()
    k_cache, v_cache = kv_cache
    k_u8 = k_cache.view(torch.uint8)
    v_u8 = v_cache.view(torch.uint8)

    k_sf_u8: Optional[torch.Tensor] = None
    v_sf_u8: Optional[torch.Tensor] = None
    if kv_cache_sf is not None:
        k_sf_u8 = kv_cache_sf[0].view(torch.uint8)
        v_sf_u8 = kv_cache_sf[1].view(torch.uint8)

    is_hnd = kv_layout.upper() == "HND"
    page_size = int(k_u8.shape[2] if is_hnd else k_u8.shape[1])
    if bmm1_scale is None:
        bmm1_scale = 1.0 / math.sqrt(float(q_c.shape[2]))

    mask_u16: Optional[torch.Tensor] = None
    if custom_mask is not None:
        bs = int(seq_lens.shape[0])
        validated = resolve_spec_custom_mask(custom_mask, bs=bs, q_len=int(q_len_per_req))
        if validated is not None:
            if validated.dtype == torch.bool:
                mask_u16 = pack_bool_tree_mask_to_u16(validated)
            else:
                mask_u16 = validated if validated.is_contiguous() else validated.contiguous()

    ws = workspace_buffer if workspace_buffer is not None else get_nvfp4_attn_workspace(q_c.device)
    if out is None:
        out_buf = torch.empty_like(q_c)
    else:
        out_buf = out if out.is_contiguous() else torch.empty_like(q_c)

    need_v3 = bool(use_nvfp4_qk) or (block_tables.ndim == 3) or (lse_out is not None)
    if need_v3:
        if not hasattr(torch.ops.blackwell_nvfp4, "nvfp4_nope_attn_v3"):
            raise RuntimeError(
                "use_nvfp4_qk, 3D per-KV-head sparse block_tables, and lse_out "
                "require blackwell_nvfp4::nvfp4_nope_attn_v3."
            )
        torch.ops.blackwell_nvfp4.nvfp4_nope_attn_v3(
            q_c,
            k_u8,
            v_u8,
            k_sf_u8,
            v_sf_u8,
            block_tables,
            seq_lens.contiguous(),
            mask_u16,
            ws,
            out_buf,
            int(q_len_per_req),
            page_size,
            is_hnd,
            float(bmm1_scale),
            float(bmm2_scale),
            bool(causal),
            int(max_seq_len_hint),
            bool(use_fp8_tc),
            bool(use_nvfp4_qk),
            lse_out,
        )
    else:
        torch.ops.blackwell_nvfp4.nvfp4_nope_attn(
            q_c,
            k_u8,
            v_u8,
            k_sf_u8,
            v_sf_u8,
            block_tables,
            seq_lens.contiguous(),
            mask_u16,
            ws,
            out_buf,
            int(q_len_per_req),
            page_size,
            is_hnd,
            float(bmm1_scale),
            float(bmm2_scale),
            bool(causal),
            int(max_seq_len_hint),
            bool(use_fp8_tc),
        )

    if out is not None and out_buf.data_ptr() != out.data_ptr():
        out.copy_(out_buf)
        return out
    return out_buf



def can_run_bf16_swa_attn(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    *,
    q_len_per_req: int = 16,
    window_left: int = 2047,
    sinks: Optional[torch.Tensor] = None,
    kv_layout: str = "HND",
) -> bool:
    """Check whether inputs are eligible for SM120a exact BF16 SWA Split-KV verify attention."""
    if window_left < 0 or sinks is not None:
        return False
    if not (isinstance(q, torch.Tensor) and q.is_cuda and q.dtype == torch.bfloat16):
        return False
    if q.ndim != 3 or q.shape[2] != 128:
        return False
    if q_len_per_req < 5 or q_len_per_req > 64 or (q.shape[0] % q_len_per_req) != 0:
        return False
    if q.shape[1] <= 0 or (q.shape[1] % 16) != 0:
        return False
    if k_cache.device != q.device or v_cache.device != q.device:
        return False
    if (
        k_cache.ndim != 4
        or v_cache.ndim != 4
        or k_cache.shape != v_cache.shape
        or k_cache.dtype != torch.bfloat16
        or v_cache.dtype != torch.bfloat16
        or k_cache.shape[3] != 128
        or k_cache.stride(3) != 1
        or v_cache.stride(3) != 1
    ):
        return False
    is_hnd = kv_layout.upper() == "HND"
    num_kv_heads = k_cache.shape[1] if is_hnd else k_cache.shape[2]
    page_size = k_cache.shape[2] if is_hnd else k_cache.shape[1]
    if num_kv_heads * 16 != q.shape[1]:
        return False
    if page_size < 1 or page_size > 256 or (page_size & (page_size - 1)) != 0:
        return False
    return True


def bf16_swa_attn(
    q: torch.Tensor,
    kv_cache: Tuple[torch.Tensor, torch.Tensor],
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    q_len_per_req: int = 16,
    window_left: int = 2047,
    kv_layout: str = "HND",
    bmm1_scale: Optional[float] = None,
    bmm2_scale: float = 1.0,
    causal: bool = True,
    custom_mask: Optional[torch.Tensor] = None,
    workspace_buffer: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    lse_out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run SM120a exact BF16 SWA Split-KV verify attention (zero host syncs, CUDA-graph safe)."""
    if not ensure_nvfp4_attn_loaded():
        raise RuntimeError("blackwell_nvfp4 bf16_swa_attn CUDA extension is not available.")

    q_c = q if q.is_contiguous() else q.contiguous()
    k_cache, v_cache = kv_cache
    is_hnd = kv_layout.upper() == "HND"
    page_size = int(k_cache.shape[2] if is_hnd else k_cache.shape[1])
    if bmm1_scale is None:
        bmm1_scale = 1.0 / math.sqrt(128.0)

    mask_u16: Optional[torch.Tensor] = None
    if custom_mask is not None:
        bs = int(seq_lens.shape[0])
        validated = resolve_spec_custom_mask(custom_mask, bs=bs, q_len=int(q_len_per_req))
        if validated is not None:
            if validated.dtype == torch.bool:
                mask_u16 = pack_bool_tree_mask_to_u16(validated)
            else:
                mask_u16 = validated if validated.is_contiguous() else validated.contiguous()

    ws = workspace_buffer if workspace_buffer is not None else get_nvfp4_attn_workspace(q_c.device)
    if out is None:
        out_buf = torch.empty_like(q_c)
    else:
        out_buf = out if out.is_contiguous() else torch.empty_like(q_c)

    if lse_out is not None:
        torch.ops.blackwell_nvfp4.bf16_swa_attn(
            q_c,
            k_cache,
            v_cache,
            block_tables,
            seq_lens.contiguous(),
            mask_u16,
            ws,
            out_buf,
            int(q_len_per_req),
            page_size,
            is_hnd,
            int(window_left),
            float(bmm1_scale),
            float(bmm2_scale),
            bool(causal),
            lse_out,
        )
    else:
        torch.ops.blackwell_nvfp4.bf16_swa_attn(
            q_c,
            k_cache,
            v_cache,
            block_tables,
            seq_lens.contiguous(),
            mask_u16,
            ws,
            out_buf,
            int(q_len_per_req),
            page_size,
            is_hnd,
            int(window_left),
            float(bmm1_scale),
            float(bmm2_scale),
            bool(causal),
        )

    if out is not None and out_buf.data_ptr() != out.data_ptr():
        out.copy_(out_buf)
        return out
    return out_buf



# =============================================================================
# Wave 1 v0.3.0 Operators: L2-Resident Quest Sparse KV + SM120a FP8 Prefill
# =============================================================================


def allocate_kv_page_bounds_fp8(
    num_pages: int,
    num_kv_heads: int,
    head_dim: int,
    *,
    page_size: int = 64,
    sub_page_size: int = 64,
    device: Union[torch.device, str, int] = "cuda",
) -> torch.Tensor:
    """Allocate physical page_id-indexed FP8 E4M3 `(k_min, k_max)` bounds tensor.

    Shape: `[num_pages, num_kv_heads, page_size // sub_page_size, 2, head_dim]` uint8.
    Initialized to sentinel `(+448.0, -448.0)` (`0x7E`, `0xFE`) so atomic min/max
    updates tighten cleanly from the first written token.
    """
    if page_size % sub_page_size != 0 or sub_page_size <= 0:
        raise ValueError(f"sub_page_size ({sub_page_size}) must divide page_size ({page_size})")
    sub_pages = page_size // sub_page_size
    buf = torch.empty(
        (num_pages, num_kv_heads, sub_pages, 2, head_dim),
        dtype=torch.uint8,
        device=device,
    )
    buf[..., 0, :].fill_(0x7E)
    buf[..., 1, :].fill_(0xFE)
    return buf


def update_kv_page_bounds_fp8(
    k_new: torch.Tensor,
    slot_locs: torch.Tensor,
    k_bounds: torch.Tensor,
    *,
    page_size: int = 64,
    sub_page_size: int = 64,
    reset_pages: bool = False,
) -> torch.Tensor:
    """Update physical `page_id`-indexed FP8 `(k_min, k_max)` bounding boxes in place."""
    if not ensure_nvfp4_attn_loaded() or not hasattr(torch.ops.blackwell_nvfp4, "update_kv_page_bounds_fp8"):
        raise RuntimeError("blackwell_nvfp4 update_kv_page_bounds_fp8 CUDA extension is not available.")
    torch.ops.blackwell_nvfp4.update_kv_page_bounds_fp8(
        k_new,
        slot_locs.to(torch.int64).contiguous(),
        k_bounds.view(torch.uint8),
        int(page_size),
        int(sub_page_size),
        bool(reset_pages),
    )
    return k_bounds


def sparse_page_score_topk(
    q: torch.Tensor,
    k_bounds: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    q_len_per_req: int = 1,
    page_size: int = 64,
    k_budget_pages: int = 128,
    num_sink_pages: int = 2,
    num_recent_pages: int = 16,
    layer_idx: int = 2,
    dense_first_n_layers: int = 2,
    bmm1_scale: Optional[float] = None,
    mass_threshold: float = 0.98,
    sparse_block_tables: Optional[torch.Tensor] = None,
    eff_seq_lens: Optional[torch.Tensor] = None,
    fallback_flags: Optional[torch.Tensor] = None,
    score_scratch: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run L2-resident FP8 Tensor-Core Quest bounding-box Stage 1 page selection.

    Returns `(sparse_block_tables [B, H_kv, max_out], eff_seq_lens [B], fallback_flags [B])`.
    """
    if not ensure_nvfp4_attn_loaded() or not hasattr(torch.ops.blackwell_nvfp4, "sparse_page_score_topk"):
        raise RuntimeError("blackwell_nvfp4 sparse_page_score_topk CUDA extension is not available.")

    q_c = q if q.is_contiguous() else q.contiguous()
    bs = int(q_c.shape[0] // q_len_per_req)
    num_kv_heads = int(k_bounds.shape[1])
    max_blocks = int(block_tables.shape[1])
    dev = q_c.device

    if bmm1_scale is None:
        bmm1_scale = 1.0 / math.sqrt(float(q_c.shape[2]))
    if sparse_block_tables is None:
        sparse_block_tables = torch.empty((bs, num_kv_heads, max_blocks), dtype=torch.int32, device=dev)
    if eff_seq_lens is None:
        eff_seq_lens = torch.empty((bs,), dtype=torch.int32, device=dev)
    if fallback_flags is None:
        fallback_flags = torch.empty((bs,), dtype=torch.int32, device=dev)
    if score_scratch is None:
        score_scratch = torch.empty((bs, num_kv_heads, max_blocks), dtype=torch.float32, device=dev)

    torch.ops.blackwell_nvfp4.sparse_page_score_topk(
        q_c,
        k_bounds.view(torch.uint8).contiguous(),
        block_tables,
        seq_lens.contiguous(),
        sparse_block_tables,
        eff_seq_lens,
        fallback_flags,
        score_scratch,
        int(q_len_per_req),
        int(page_size),
        int(k_budget_pages),
        int(num_sink_pages),
        int(num_recent_pages),
        int(layer_idx),
        int(dense_first_n_layers),
        float(bmm1_scale),
        float(mass_threshold),
    )
    return sparse_block_tables, eff_seq_lens, fallback_flags


def nvfp4_sparse_decode_attn(
    q: torch.Tensor,
    kv_cache: Tuple[torch.Tensor, torch.Tensor],
    k_bounds: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    kv_cache_sf: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    q_len_per_req: int = 1,
    kv_layout: str = "HND",
    k_budget_pages: int = 128,
    num_sink_pages: int = 2,
    num_recent_pages: int = 16,
    layer_idx: int = 2,
    dense_first_n_layers: int = 2,
    bmm1_scale: Optional[float] = None,
    bmm2_scale: float = 1.0,
    causal: bool = True,
    mass_threshold: float = 0.98,
    custom_mask: Optional[torch.Tensor] = None,
    workspace_buffer: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    use_fp8_tc: bool = False,
    use_nvfp4_qk: bool = False,
    sparse_block_tables: Optional[torch.Tensor] = None,
    eff_seq_lens: Optional[torch.Tensor] = None,
    fallback_flags: Optional[torch.Tensor] = None,
    score_scratch: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Two-stage PDL-chained L2-resident Quest Sparse NVFP4 Decode / Tree-Verify Attention.

    Stage 1 selects `k_budget_pages` pages per `(batch, kv_head)` from L2-resident FP8
    bounding boxes (`k_bounds`) with forced sinks + recent + active tail pages and
    automatic FlexPrefill 98% proxy-mass dense fallback. Stage 2 dispatches directly to
    `nvfp4_nope_attn` over the 3D `[B, H_kv, max_blocks]` sparse page table.
    """
    is_hnd = kv_layout.upper() == "HND"
    page_size = int(kv_cache[0].shape[2] if is_hnd else kv_cache[0].shape[1])
    if bmm1_scale is None:
        bmm1_scale = 1.0 / math.sqrt(float(q.shape[2]))

    # Short-circuit early dense layers directly to dense NVFP4 attention so Stage 1
    # launch overhead is eliminated and Split-KV gets full SM wave occupancy.
    if int(layer_idx) < int(dense_first_n_layers):
        return nvfp4_nope_attn(
            q,
            kv_cache,
            block_tables,
            seq_lens,
            kv_cache_sf=kv_cache_sf,
            q_len_per_req=q_len_per_req,
            kv_layout=kv_layout,
            bmm1_scale=bmm1_scale,
            bmm2_scale=bmm2_scale,
            causal=causal,
            custom_mask=custom_mask,
            workspace_buffer=workspace_buffer,
            out=out,
            max_seq_len_hint=0,
            use_fp8_tc=use_fp8_tc,
            use_nvfp4_qk=use_nvfp4_qk,
        )

    sparse_bt, sparse_seq_lens, _ = sparse_page_score_topk(
        q,
        k_bounds,
        block_tables,
        seq_lens,
        q_len_per_req=q_len_per_req,
        page_size=page_size,
        k_budget_pages=k_budget_pages,
        num_sink_pages=num_sink_pages,
        num_recent_pages=num_recent_pages,
        layer_idx=layer_idx,
        dense_first_n_layers=dense_first_n_layers,
        bmm1_scale=bmm1_scale,
        mass_threshold=mass_threshold,
        sparse_block_tables=sparse_block_tables,
        eff_seq_lens=eff_seq_lens,
        fallback_flags=fallback_flags,
        score_scratch=score_scratch,
    )
    # When FlexPrefill mass_threshold > 0 can fall back to full dense seq_len, pass a
    # fallback-safe hint (0 = dynamic wave-exact splits) instead of capping splits to
    # k_budget_pages * page_size and starving SM occupancy on fallback steps.
    stage2_hint = 0 if float(mass_threshold) > 0.0 else int(k_budget_pages * page_size)
    return nvfp4_nope_attn(
        q,
        kv_cache,
        sparse_bt,
        sparse_seq_lens,
        kv_cache_sf=kv_cache_sf,
        q_len_per_req=q_len_per_req,
        kv_layout=kv_layout,
        bmm1_scale=bmm1_scale,
        bmm2_scale=bmm2_scale,
        causal=causal,
        custom_mask=custom_mask,
        workspace_buffer=workspace_buffer,
        out=out,
        max_seq_len_hint=stage2_hint,
        use_fp8_tc=use_fp8_tc,
        use_nvfp4_qk=use_nvfp4_qk,
    )


def _is_aligned_ragged_kv(t: torch.Tensor) -> bool:
    """Return True if a 3D ragged BF16 K/V view is 16-byte aligned for zero-copy kernel reads."""
    if t.ndim != 3 or t.stride(2) != 1:
        return False
    elem_bytes = int(t.element_size())
    if (int(t.data_ptr()) % 16) != 0:
        return False
    if t.shape[0] > 1 and ((int(t.stride(0)) * elem_bytes) % 16) != 0:
        return False
    if t.shape[1] > 1 and ((int(t.stride(1)) * elem_bytes) % 16) != 0:
        return False
    return True


def _is_aligned_ragged_q(t: torch.Tensor) -> bool:
    """Return True if a 3D BF16 Q view is 8-byte aligned for zero-copy FP8 prefill reads."""
    if t.ndim != 3 or t.stride(2) != 1:
        return False
    elem_bytes = int(t.element_size())
    if (int(t.data_ptr()) % 8) != 0:
        return False
    if t.shape[0] > 1 and ((int(t.stride(0)) * elem_bytes) % 8) != 0:
        return False
    if t.shape[1] > 1 and ((int(t.stride(1)) * elem_bytes) % 8) != 0:
        return False
    return True


def fp8_prefill_reject_reason(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    max_q_len: int = 0,
    min_extend_len: int = 512,
    sinks: Optional[torch.Tensor] = None,
    kv_layout: str = "HND",
    is_paged: Optional[bool] = None,
) -> Optional[str]:
    """Return None if inputs are eligible for SM120a FP8 prefill, else a concise reason string."""
    if sinks is not None:
        return "attention_sinks_unsupported"
    if max_q_len < min_extend_len:
        return f"max_q_len({max_q_len})<min_extend_len({min_extend_len})"
    if not (isinstance(q, torch.Tensor) and q.is_cuda and q.dtype == torch.bfloat16):
        return f"q_type_or_device({getattr(q, 'dtype', None)},cuda={getattr(q, 'is_cuda', False)})"
    if q.ndim != 3 or q.shape[2] != 128 or q.shape[0] <= 0:
        return f"q_shape({tuple(q.shape)})"
    if k.device != q.device or v.device != q.device:
        return "kv_device_mismatch"
    if k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
        return f"kv_dtype({k.dtype},{v.dtype})"
    if is_paged is True and (k.ndim != 4 or v.ndim != 4):
        return f"paged_kv_ndim({k.ndim},{v.ndim})"
    if is_paged is False and (k.ndim != 3 or v.ndim != 3):
        return f"ragged_kv_ndim({k.ndim},{v.ndim})"
    if k.ndim == 3 and v.ndim == 3:
        if k.shape != v.shape or k.shape[2] != 128:
            return f"ragged_kv_shape({tuple(k.shape)},{tuple(v.shape)})"
        num_kv_heads = int(k.shape[1])
    elif k.ndim == 4 and v.ndim == 4:
        if k.shape != v.shape or k.shape[3] != 128 or k.stride(3) != 1 or v.stride(3) != 1:
            return f"paged_kv_shape_or_stride({tuple(k.shape)},{tuple(v.shape)})"
        is_hnd = kv_layout.upper() == "HND"
        num_kv_heads = int(k.shape[1] if is_hnd else k.shape[2])
        page_size = int(k.shape[2] if is_hnd else k.shape[1])
        if page_size < 1 or page_size > 256 or (page_size & (page_size - 1)) != 0:
            return f"invalid_page_size({page_size},layout={kv_layout})"
    else:
        return f"unsupported_kv_ndim({k.ndim},{v.ndim})"
    if num_kv_heads <= 0 or (int(q.shape[1]) % num_kv_heads) != 0:
        return f"gqa_mismatch(hq={int(q.shape[1])},hkv={num_kv_heads})"
    return None


def can_run_fp8_prefill_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    max_q_len: int = 0,
    min_extend_len: int = 512,
    sinks: Optional[torch.Tensor] = None,
    kv_layout: str = "HND",
    is_paged: Optional[bool] = None,
) -> bool:
    """Check whether inputs are eligible for SM120a native FP8 E4M3 causal prefill attention."""
    return (
        fp8_prefill_reject_reason(
            q,
            k,
            v,
            max_q_len=max_q_len,
            min_extend_len=min_extend_len,
            sinks=sinks,
            kv_layout=kv_layout,
            is_paged=is_paged,
        )
        is None
    )


def _normalize_prefill_k_lens(
    cu_seqlens_k: torch.Tensor, *, bs: int, is_paged: bool
) -> torch.Tensor:
    """Normalize `cu_seqlens_k` for SM120a FP8 prefill bindings (zero host syncs).

    - Ragged (`is_paged=False`): expects cumulative int32 `[B + 1]`.
    - Paged (`is_paged=True`): C++ op expects per-request `seq_lens` int32 `[B]`;
      if a caller passes cumulative `[B + 1]` (e.g. `[0, S]`), automatically
      converts via `cu_seqlens_k[1:] - cu_seqlens_k[:-1]` on-device!
    """
    k_i32 = cu_seqlens_k.to(torch.int32).reshape(-1).contiguous()
    if is_paged:
        n = int(k_i32.numel())
        if n == bs:
            return k_i32
        if n == bs + 1:
            return (k_i32[1:] - k_i32[:-1]).contiguous()
        raise ValueError(
            f"Paged fp8_prefill_attn expects seq_lens [B={bs}] or cumulative cu_seqlens_k [B+1={bs + 1}], got {n}."
        )
    if int(k_i32.numel()) != bs + 1:
        raise ValueError(
            f"Ragged fp8_prefill_attn expects cumulative cu_seqlens_k [B+1={bs + 1}], got {int(k_i32.numel())}."
        )
    return k_i32


def fp8_prefill_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    *,
    max_q_len: int,
    block_tables: Optional[torch.Tensor] = None,
    kv_layout: str = "HND",
    window_left: int = -1,
    sm_scale: Optional[float] = None,
    causal: bool = True,
    use_smooth_k: bool = True,
    smooth_k_workspace: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run SM120a native FP8 E4M3 causal prefill FlashAttention (41.5 KiB Ping-Pong cp.async TC).

    In ragged mode (`block_tables is None`), `cu_seqlens_k` is cumulative int32 `[B + 1]`.
    In paged mode (`block_tables is not None`), `cu_seqlens_k` accepts either per-request
    `seq_lens` `[B]` (native C++ contract) or cumulative `[B + 1]` (auto-converted on-device).
    """
    if not ensure_nvfp4_attn_loaded() or not hasattr(torch.ops.blackwell_nvfp4, "fp8_prefill_attn"):
        raise RuntimeError("blackwell_nvfp4 fp8_prefill_attn CUDA extension is not available.")

    q_c = q if (q.is_contiguous() or _is_aligned_ragged_q(q)) else q.contiguous()
    is_paged = block_tables is not None
    is_hnd = kv_layout.upper() == "HND"
    if is_paged:
        k_in = k
        v_in = v
        page_size = int(k.shape[2] if is_hnd else k.shape[1])
        num_kv_heads = int(k.shape[1] if is_hnd else k.shape[2])
    else:
        k_in = k if (k.is_contiguous() or _is_aligned_ragged_kv(k)) else k.contiguous()
        v_in = v if (v.is_contiguous() or _is_aligned_ragged_kv(v)) else v.contiguous()
        page_size = 1
        num_kv_heads = int(k_in.shape[1])

    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(float(q_c.shape[2]))

    cu_q_i32 = cu_seqlens_q.to(torch.int32).reshape(-1).contiguous()
    bs = int(cu_q_i32.shape[0]) - 1
    k_lens_i32 = _normalize_prefill_k_lens(cu_seqlens_k, bs=bs, is_paged=is_paged) if bs > 0 else cu_seqlens_k.to(torch.int32).contiguous()

    if out is None:
        out_buf = torch.empty(q_c.shape, dtype=q_c.dtype, device=q_c.device)
    else:
        out_buf = out if out.is_contiguous() else torch.empty(q_c.shape, dtype=q_c.dtype, device=q_c.device)

    torch.ops.blackwell_nvfp4.fp8_prefill_attn(
        q_c,
        k_in,
        v_in,
        cu_q_i32,
        k_lens_i32,
        block_tables,
        smooth_k_workspace,
        out_buf,
        int(max_q_len),
        int(page_size),
        bool(is_hnd),
        int(window_left),
        float(sm_scale),
        bool(causal),
        bool(use_smooth_k),
    )

    if out is not None and out_buf.data_ptr() != out.data_ptr():
        out.copy_(out_buf)
        return out
    return out_buf


# =============================================================================
# Wave 1 v0.3.0 Deliverable 4: Exact Sparse Final Layer (L=last) Prefill Helpers
# =============================================================================


def sparse_last_layer_enabled() -> bool:
    """Return True when Exact Sparse Final Layer (L=last) prefill skipping is enabled."""
    return os.environ.get("BLACKWELL_NVFP4_SPARSE_LAST_LAYER", "0") == "1"


def resolve_sparse_last_layer_indices(
    forward_batch: Any,
    num_tokens: int,
    *,
    last_layer_id: int,
    layers_to_capture: Any = (),
    get_embedding: bool = False,
    is_last_pp_rank: bool = True,
    tp_size: int = 1,
    enable: Optional[bool] = None,
) -> Optional[torch.Tensor]:
    """Check all safety invariants for Exact Sparse Final Layer (L=last) skipping.

    Returns:
      - Empty int64 tensor (`shape (0,)`) when `num_logits == 0` (full L=last skip after KV store).
      - 1D int64 tensor of unique logit token indices (`0 < B <= num_tokens // 2`).
      - `None` whenever any safety invariant fails or dense execution is cheaper/safer.
    """
    is_enabled = sparse_last_layer_enabled() if enable is None else bool(enable)
    if not is_enabled or num_tokens <= 0 or not is_last_pp_rank or int(tp_size) != 1:
        return None
    if get_embedding or getattr(forward_batch, "return_embedding", False):
        return None
    ext_lp_starts = getattr(forward_batch, "extend_logprob_start_lens", None)
    has_ext_lp_starts = False
    if isinstance(ext_lp_starts, torch.Tensor):
        has_ext_lp_starts = ext_lp_starts.numel() > 0
    elif isinstance(ext_lp_starts, (list, tuple)):
        has_ext_lp_starts = any(x is not None for x in ext_lp_starts)
    elif ext_lp_starts:
        has_ext_lp_starts = True
    if (
        getattr(forward_batch, "return_logprob", False)
        or getattr(forward_batch, "return_hidden_states", False)
        or getattr(forward_batch, "extend_return_logprob", False)
        or getattr(forward_batch, "return_input_logprob", False)
        or has_ext_lp_starts
    ):
        return None
    if getattr(forward_batch, "attn_cp_metadata", None) is not None:
        return None

    # Never capture a dynamic sparse path inside a static CUDA graph.
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return None

    # Must be pure prefill/extend (never decode, idle, target verify, draft extend, or dllm).
    mode = getattr(forward_batch, "forward_mode", None)
    if mode is None:
        return None
    is_extend = getattr(mode, "is_extend", None)
    if not (callable(is_extend) and bool(is_extend())):
        return None
    for forbidden in (
        "is_target_verify",
        "is_draft_extend",
        "is_draft_extend_v2",
        "is_dllm_extend",
        "is_decode_or_idle",
        "is_decode",
    ):
        fn = getattr(mode, forbidden, None)
        if callable(fn) and bool(fn()):
            return None

    # Never skip L=last if speculative drafting or aux capture reads L=last output.
    capture_set = set(layers_to_capture) if layers_to_capture else set()
    if last_layer_id in capture_set:
        return None
    cap_mode = getattr(forward_batch, "capture_hidden_mode", None)
    if cap_mode is not None:
        need_full = getattr(cap_mode, "is_full", None)
        need_cap = getattr(cap_mode, "need_capture", None)
        if callable(need_full) and bool(need_full()):
            # Full hidden capture requires ALL T tokens' final-layer hidden states
            # regardless of whether intermediate layers_to_capture is non-empty.
            return None
        if callable(need_cap) and bool(need_cap()) and (not capture_set or last_layer_id in capture_set):
            # MTP / EAGLE-1 prefill captures the final layer's full hidden states.
            return None

    device = None
    for attr in ("positions", "input_ids", "extend_seq_lens", "seq_lens"):
        t = getattr(forward_batch, attr, None)
        if isinstance(t, torch.Tensor):
            device = t.device
            break
    if device is None:
        device = torch.device("cpu")

    # Case 1: Explicit zero-logit chunked prefill (num_logits == 0).
    explicit_idx = getattr(forward_batch, "logit_indices", None)
    if explicit_idx is None:
        explicit_idx = getattr(forward_batch, "logits_indices", None)
    if (
        getattr(forward_batch, "is_chunked_prefill_only", False)
        or getattr(forward_batch, "skip_logits", False)
        or (isinstance(explicit_idx, torch.Tensor) and explicit_idx.numel() == 0)
    ):
        return torch.empty((0,), dtype=torch.int64, device=device)

    # Case 2: Explicit non-empty logit indices or standard last-token-per-request extend.
    if isinstance(explicit_idx, torch.Tensor):
        logit_indices = explicit_idx.to(device=device, dtype=torch.int64).reshape(-1)
    else:
        ext_lens = getattr(forward_batch, "extend_seq_lens", None)
        if not isinstance(ext_lens, torch.Tensor) or ext_lens.numel() == 0:
            return None
        ext_lens_i64 = ext_lens.to(device=device, dtype=torch.int64).reshape(-1)
        ends = torch.cumsum(ext_lens_i64, dim=0)
        if int(ends[-1].item()) != num_tokens:
            return None
        logit_indices = ends - 1

    num_logits = int(logit_indices.numel())
    if num_logits == 0:
        return logit_indices
    if num_logits > (num_tokens // 2):
        return None
    if int(logit_indices.min().item()) < 0 or int(logit_indices.max().item()) >= num_tokens:
        return None
    return logit_indices


def _is_zero_copy_dense_linear(proj: Any, expected_out_features: int) -> bool:
    """Return True if `proj.weight` is a plain unquantized 2D row-major `[out, in]` weight."""
    w = getattr(proj, "weight", None)
    if not isinstance(w, torch.Tensor) or w.ndim != 2:
        return False
    if int(w.shape[0]) != int(expected_out_features):
        return False
    if w.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False
    qm = getattr(proj, "quant_method", None)
    if qm is not None and "unquantized" not in type(qm).__name__.lower():
        return False
    return True


def project_kv_zero_copy(
    qkv_linear: Any,
    normed_x: torch.Tensor,
    *,
    q_size: int,
    kv_size: int,
    has_gate: bool = False,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Compute `(K, V)` for all tokens via zero-copy weight slicing `[q_size : q_size + 2*kv_size]`.

    Returns `None` when `qkv_linear` uses a packed quantized layout (caller safely falls
    back to full `qkv_linear(normed_x)` while still skipping O/MLP/norm on non-logit tokens).
    """
    expected_out = (2 * q_size + 2 * kv_size) if has_gate else (q_size + 2 * kv_size)
    if not _is_zero_copy_dense_linear(qkv_linear, expected_out):
        return None
    w = qkv_linear.weight
    b = getattr(qkv_linear, "bias", None)
    w_kv = w[q_size : q_size + 2 * kv_size]
    b_kv = b[q_size : q_size + 2 * kv_size] if isinstance(b, torch.Tensor) else None
    kv = torch.nn.functional.linear(normed_x, w_kv, b_kv)
    k, v = kv.split([kv_size, kv_size], dim=-1)
    return k, v


def project_q_and_gate_zero_copy(
    qkv_linear: Any,
    normed_sub: torch.Tensor,
    *,
    q_size: int,
    kv_size: int,
    has_gate: bool = False,
) -> Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]]:
    """Compute `(Q_sub, gate_sub)` for only the `B` logit tokens via zero-copy weight slices."""
    expected_out = (2 * q_size + 2 * kv_size) if has_gate else (q_size + 2 * kv_size)
    if not _is_zero_copy_dense_linear(qkv_linear, expected_out):
        return None
    w = qkv_linear.weight
    b = getattr(qkv_linear, "bias", None)
    w_q = w[:q_size]
    b_q = b[:q_size] if isinstance(b, torch.Tensor) else None
    q_sub = torch.nn.functional.linear(normed_sub, w_q, b_q)
    gate_sub = None
    if has_gate:
        g_off = q_size + 2 * kv_size
        w_g = w[g_off : g_off + q_size]
        b_g = b[g_off : g_off + q_size] if isinstance(b, torch.Tensor) else None
        gate_sub = torch.nn.functional.linear(normed_sub, w_g, b_g)
    return q_sub, gate_sub


def sparse_last_layer_single_query_attn(
    q_sub: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    *,
    logit_indices: torch.Tensor,
    extend_seq_lens: torch.Tensor,
    extend_prefix_lens: Optional[torch.Tensor] = None,
    scaling: float,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    window_left: int = -1,
    logit_cap: float = 0.0,
    kv_prefix_reader: Optional[Any] = None,
) -> Optional[torch.Tensor]:
    """Compute exact causal single-query attention for the `B` logit tokens of L=last.

    Supports arbitrary GQA, sliding window (`window_left >= 0`), optional softcap
    (`logit_cap > 0`), and both cold prefill (`prefix_len == 0`) and prefix-cached
    prefill (via `kv_prefix_reader(req_idx, start_pos, prefix_len)`). Returns `None`
    if any request needs a cached prefix that cannot be read cleanly in full precision.
    """
    bs = int(logit_indices.numel())
    if bs == 0:
        return torch.empty((0, num_heads * head_dim), dtype=q_sub.dtype, device=q_sub.device)

    ext_lens_list = [int(x) for x in extend_seq_lens.detach().cpu().tolist()]
    if extend_prefix_lens is not None:
        pre_lens_list = [int(x) for x in extend_prefix_lens.detach().cpu().tolist()]
    else:
        pre_lens_list = [0] * len(ext_lens_list)
    idx_list = [int(x) for x in logit_indices.detach().cpu().tolist()]

    # Map each logit index to its owning request span [req_start, req_end).
    req_spans = []
    cursor = 0
    for r_idx, ext_l in enumerate(ext_lens_list):
        req_spans.append((r_idx, cursor, cursor + ext_l, pre_lens_list[r_idx]))
        cursor += ext_l

    q_3d = q_sub.reshape(bs, num_heads, head_dim)
    k_3d = k_all.reshape(-1, num_kv_heads, head_dim)
    v_3d = v_all.reshape(-1, num_kv_heads, head_dim)
    gqa = num_heads // num_kv_heads
    outputs = []

    for out_i, tok_idx in enumerate(idx_list):
        owner = None
        for span in req_spans:
            if span[1] <= tok_idx < span[2]:
                owner = span
                break
        if owner is None:
            return None
        r_idx, req_start, _req_end, pre_len = owner
        local_q_pos = tok_idx - req_start
        abs_q_pos = pre_len + local_q_pos
        win_start_abs = max(0, abs_q_pos - window_left) if window_left >= 0 else 0

        # Active extend KV slice: [max(0, win_start_abs - pre_len) .. local_q_pos]
        ext_k_start = max(0, win_start_abs - pre_len)
        ext_k_end = local_q_pos + 1
        k_ext = k_3d[req_start + ext_k_start : req_start + ext_k_end]
        v_ext = v_3d[req_start + ext_k_start : req_start + ext_k_end]

        if win_start_abs < pre_len:
            if kv_prefix_reader is None:
                return None
            pre_kv = kv_prefix_reader(r_idx, win_start_abs, pre_len)
            if pre_kv is None:
                return None
            k_pre, v_pre = pre_kv
            k_seq = torch.cat([k_pre.to(k_ext.dtype), k_ext], dim=0)
            v_seq = torch.cat([v_pre.to(v_ext.dtype), v_ext], dim=0)
        else:
            k_seq = k_ext
            v_seq = v_ext

        # Exact float32 softmax over [H_q, 1, S_kv] to guarantee bit-exact parity.
        q_h = q_3d[out_i].float().unsqueeze(1)  # [H_q, 1, D]
        k_h = k_seq.transpose(0, 1).float()  # [H_kv, S_kv, D]
        v_h = v_seq.transpose(0, 1).float()  # [H_kv, S_kv, D]
        if gqa > 1:
            k_h = k_h.repeat_interleave(gqa, dim=0)
            v_h = v_h.repeat_interleave(gqa, dim=0)
        scores = torch.matmul(q_h, k_h.transpose(-1, -2)) * float(scaling)
        if logit_cap and logit_cap > 0.0:
            scores = float(logit_cap) * torch.tanh(scores / float(logit_cap))
        probs = torch.softmax(scores, dim=-1)
        out_h = torch.matmul(probs, v_h).squeeze(1).to(q_sub.dtype)  # [H_q, D]
        outputs.append(out_h.reshape(num_heads * head_dim))

    return torch.stack(outputs, dim=0)


class IdentityResidualNorm:
    """Identity callable matching SGLang's `RMSNorm(x, residual)` return contract.

    Used with `residual_batch.final_norm(..., IdentityResidualNorm())` to flush and
    materialize the exact pre-attention residual tensor cleanly before L=last.
    Implemented without subclassing `torch.nn.Module` so stub-torch imports succeed.
    """

    def forward(
        self, x: torch.Tensor, residual: Optional[torch.Tensor] = None
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        if residual is not None:
            combined = x + residual
            return combined, combined
        return x

    def __call__(
        self, x: torch.Tensor, residual: Optional[torch.Tensor] = None
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        return self.forward(x, residual)


def store_kv_only_for_sparse_last_layer(
    attn_module: Any,
    k: torch.Tensor,
    v: torch.Tensor,
    forward_batch: Any,
    *,
    num_kv_heads: int,
    head_dim: int,
) -> bool:
    """Store `(K, V)` into SGLang's KV cache for L=last without running full attention.

    Supports both SGLang's `attn_backend.kv_layers` abstraction and direct
    `token_to_kv_pool.set_kv_buffer(...)`. Returns False if storage cannot be performed
    safely (caller falls back to dense L=last).
    """
    out_cache_loc = getattr(forward_batch, "out_cache_loc", None)
    if out_cache_loc is None:
        return False

    k_3d = k.reshape(-1, num_kv_heads, head_dim)
    v_3d = v.reshape(-1, num_kv_heads, head_dim)

    attn_backend = getattr(forward_batch, "attn_backend", None)
    def _maybe_update_sparse_k_bounds() -> None:
        if attn_backend is None:
            return
        for cand_bk in (
            attn_backend,
            getattr(attn_backend, "decode_backend", None),
            getattr(attn_backend, "prefill_backend", None),
        ):
            upd_fn = getattr(cand_bk, "_update_sm120_sparse_k_bounds", None)
            if callable(upd_fn) and getattr(cand_bk, "_sm120_sparse_kv_enabled", False):
                try:
                    upd_fn(attn_module, k_3d, forward_batch, None)
                except Exception:
                    pass
                return

    if attn_backend is not None and hasattr(attn_backend, "kv_layers"):
        try:
            kv_layers = attn_backend.kv_layers
            layer_id = attn_module.layer_id
            scales_fn = getattr(attn_backend, "_kv_write_scales", None)
            k_scale, v_scale = (
                scales_fn(attn_module)
                if callable(scales_fn)
                else (
                    getattr(attn_module, "k_scale", None),
                    getattr(attn_module, "v_scale", None),
                )
            )
            fwd_meta = getattr(attn_backend, "forward_metadata", None)
            swa_loc = getattr(fwd_meta, "swa_out_cache_loc", None) if fwd_meta is not None else None
            runner_ids = getattr(attn_backend, "runner_ids", None)
            from sglang.srt.mem_cache.kv.write_loc import KVWriteLoc, window_write_locs

            w_locs = (
                window_write_locs(runner_ids, swa_loc)
                if runner_ids is not None and swa_loc is not None
                else None
            )
            kv_layers.layer(layer_id).store(
                attn_module,
                KVWriteLoc.for_layer(forward_batch, attn_module, window_locs=w_locs),
                k_3d,
                v_3d,
                k_scale,
                v_scale,
            )
            _maybe_update_sparse_k_bounds()
            return True
        except Exception:
            pass

    pool = getattr(forward_batch, "token_to_kv_pool", None)
    if pool is not None and hasattr(pool, "set_kv_buffer"):
        try:
            k_scale = getattr(attn_module, "k_scale", None)
            v_scale = getattr(attn_module, "v_scale", None)
            pool.set_kv_buffer(attn_module, out_cache_loc, k_3d, v_3d, k_scale, v_scale)
            _maybe_update_sparse_k_bounds()
            return True
        except Exception:
            return False
    return False


def build_dense_kv_prefix_reader(
    attn_module: Any,
    forward_batch: Any,
) -> Optional[Any]:
    """Return a prefix reader `(req_idx, start_pos, end_pos) -> (k_pre, v_pre)` for BF16/FP16 KV pools.

    Returns `None` if any request has a non-zero prefix and the underlying KV pool uses a
    quantized/packed layout that cannot be gathered directly as dense floats, allowing the
    caller to fall back cleanly to dense L=last without losing precision.
    """
    ext_pre = getattr(forward_batch, "extend_prefix_lens", None)
    if ext_pre is None or not isinstance(ext_pre, torch.Tensor) or int(ext_pre.max().item()) == 0:
        return lambda _r, _s, _e: None

    pool = getattr(forward_batch, "token_to_kv_pool", None)
    req_to_token_pool = getattr(forward_batch, "req_to_token_pool", None)
    req_pool_indices = getattr(forward_batch, "req_pool_indices", None)
    if pool is None or req_to_token_pool is None or req_pool_indices is None:
        return None
    if not hasattr(pool, "get_kv_buffer"):
        return None

    try:
        k_buf, v_buf = pool.get_kv_buffer(attn_module.layer_id)
    except Exception:
        return None

    if not (
        isinstance(k_buf, torch.Tensor)
        and isinstance(v_buf, torch.Tensor)
        and k_buf.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and k_buf.ndim in (3, 4)
        and v_buf.shape == k_buf.shape
    ):
        return None

    is_4d = k_buf.ndim == 4
    k_view = k_buf
    v_view = v_buf
    page_size = 1
    if is_4d:
        kv_layout = str(getattr(pool, "kv_layout", "") or "").upper()
        page_size_attr = getattr(pool, "page_size", None)
        h_kv_attr = getattr(attn_module, "tp_k_head_num", None)
        if h_kv_attr is None:
            h_kv_attr = getattr(attn_module, "num_kv_heads", None)
        if kv_layout == "NHD":
            is_hnd = False
        elif kv_layout == "HND":
            is_hnd = True
        elif page_size_attr is not None:
            ps_i = int(page_size_attr)
            if int(k_buf.shape[2]) == ps_i and (h_kv_attr is None or int(k_buf.shape[1]) == int(h_kv_attr)):
                is_hnd = True
            elif int(k_buf.shape[1]) == ps_i and (h_kv_attr is None or int(k_buf.shape[2]) == int(h_kv_attr)):
                is_hnd = False
            else:
                return None
        elif h_kv_attr is not None:
            hk_i = int(h_kv_attr)
            if int(k_buf.shape[1]) == hk_i and int(k_buf.shape[2]) != hk_i:
                is_hnd = True
            elif int(k_buf.shape[2]) == hk_i and int(k_buf.shape[1]) != hk_i:
                is_hnd = False
            else:
                is_hnd = True
        else:
            is_hnd = True
        page_size = int(k_buf.shape[2] if is_hnd else k_buf.shape[1])
        if page_size <= 0:
            return None
        if is_hnd:
            # Zero-copy metadata view: [num_pages, H_kv, page_size, D] -> [num_pages, page_size, H_kv, D]
            k_view = k_buf.permute(0, 2, 1, 3)
            v_view = v_buf.permute(0, 2, 1, 3)

    req_to_token = req_to_token_pool.req_to_token
    is_swa = getattr(attn_module, "sliding_window_size", -1) >= 0
    full_to_swa = getattr(pool, "full_to_swa_index_mapping", None) if is_swa else None

    def _read_prefix(req_idx: int, start_pos: int, end_pos: int) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        slot_row = int(req_pool_indices[req_idx].item())
        tok_locs = req_to_token[slot_row, start_pos:end_pos].to(torch.int64)
        if full_to_swa is not None:
            tok_locs = full_to_swa[tok_locs].to(torch.int64)
            if bool((tok_locs <= 0).any().item()):
                return None
        if is_4d:
            page_ids = torch.div(tok_locs, page_size, rounding_mode="floor")
            in_page = tok_locs - page_ids * page_size
            return k_view[page_ids, in_page], v_view[page_ids, in_page]
        return k_view[tok_locs], v_view[tok_locs]

    return _read_prefix


def is_standard_rotary_emb_safe(rotary_emb: Any, positions: torch.Tensor) -> bool:
    """Return False for multimodal MRotaryEmbedding (3D positions) or incompatible custom RoPE."""
    if rotary_emb is None:
        return True
    if not isinstance(positions, torch.Tensor) or positions.ndim != 1:
        return False
    if getattr(rotary_emb, "mrope_section", None) is not None:
        return False
    cls_name = type(rotary_emb).__name__.lower()
    if "mrotary" in cls_name or "mrope" in cls_name:
        return False
    return True


# =============================================================================
# Wave 2D: Layer 6 2-Level Shared-Prefix Cascade Attention + XAttention Prefill
# =============================================================================


def nvfp4_cascade_prefix_merge(
    o_prefix: torch.Tensor,
    lse_prefix: torch.Tensor,
    o_suffix: torch.Tensor,
    lse_suffix: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    *,
    lse_out: Optional[torch.Tensor] = None,
    lse_is_log2: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact online-softmax LSE merge for 2-Level Shared-Prefix Cascade Attention.

    Combines `(o_prefix, lse_prefix)` from a single batched shared-prefix pass across
    `B = 16..45` concurrent agents with `(o_suffix, lse_suffix)` from each agent's
    unique suffix pass:
      m = max(lse_prefix, lse_suffix)
      w_p = base^(lse_prefix - m), w_s = base^(lse_suffix - m)
      out = (w_p * o_prefix + w_s * o_suffix) / (w_p + w_s)
      lse_merged = m + log_base(w_p + w_s)
    Supports both `log2` LSE (native SM120a NVFP4 attention) and `ln` LSE (FlashInfer).
    """
    if o_prefix.shape != o_suffix.shape:
        raise ValueError(f"o_prefix {tuple(o_prefix.shape)} != o_suffix {tuple(o_suffix.shape)}")
    head_dim = int(o_prefix.shape[-1])
    lse_shape = o_prefix.shape[:-1]

    if (
        o_prefix.is_cuda
        and o_prefix.dtype == torch.bfloat16
        and o_suffix.dtype == torch.bfloat16
        and (head_dim % 4) == 0
        and ensure_nvfp4_attn_loaded()
        and hasattr(torch.ops.blackwell_nvfp4, "nvfp4_cascade_prefix_merge")
    ):
        op_c = o_prefix if o_prefix.is_contiguous() else o_prefix.contiguous()
        os_c = o_suffix if o_suffix.is_contiguous() else o_suffix.contiguous()
        lp_c = lse_prefix.to(torch.float32).contiguous()
        ls_c = lse_suffix.to(torch.float32).contiguous()
        out_buf = torch.empty_like(op_c) if out is None else (out if out.is_contiguous() else torch.empty_like(op_c))
        lse_buf = (
            torch.empty(lse_shape, dtype=torch.float32, device=op_c.device)
            if lse_out is None
            else (lse_out if lse_out.is_contiguous() else torch.empty(lse_shape, dtype=torch.float32, device=op_c.device))
        )
        torch.ops.blackwell_nvfp4.nvfp4_cascade_prefix_merge(
            op_c, lp_c, os_c, ls_c, out_buf, lse_buf, bool(lse_is_log2)
        )
        if out is not None and out_buf.data_ptr() != out.data_ptr():
            out.copy_(out_buf)
            out_buf = out
        if lse_out is not None and lse_buf.data_ptr() != lse_out.data_ptr():
            lse_out.copy_(lse_buf)
            lse_buf = lse_out
        return out_buf, lse_buf

    # Exact PyTorch CPU / generic fallback (NaN/Inf-proof; never evaluates 0.0 * NaN)
    lp = lse_prefix.to(torch.float32).reshape(lse_shape)
    ls = lse_suffix.to(torch.float32).reshape(lse_shape)
    vp = torch.isfinite(lp)
    vs = torch.isfinite(ls)
    neg_inf = torch.full_like(lp, float("-inf"))
    lp_safe = torch.where(vp, lp, neg_inf)
    ls_safe = torch.where(vs, ls, neg_inf)
    m = torch.maximum(lp_safe, ls_safe)
    valid_m = torch.isfinite(m)
    safe_m = torch.where(valid_m, m, torch.zeros_like(m))
    if lse_is_log2:
        wp = torch.where(vp, torch.exp2(lp_safe - safe_m), torch.zeros_like(lp))
        ws = torch.where(vs, torch.exp2(ls_safe - safe_m), torch.zeros_like(ls))
        denom = wp + ws
        merged_lse = torch.where(denom > 0.0, safe_m + torch.log2(denom.clamp_min(1e-38)), neg_inf)
    else:
        wp = torch.where(vp, torch.exp(lp_safe - safe_m), torch.zeros_like(lp))
        ws = torch.where(vs, torch.exp(ls_safe - safe_m), torch.zeros_like(ls))
        denom = wp + ws
        merged_lse = torch.where(denom > 0.0, safe_m + torch.log(denom.clamp_min(1e-38)), neg_inf)

    inv = torch.where(denom > 0.0, 1.0 / denom.clamp_min(1e-38), torch.zeros_like(denom))
    a_p = (wp * inv).unsqueeze(-1)
    a_s = (ws * inv).unsqueeze(-1)
    op_f = o_prefix.to(torch.float32)
    os_f = o_suffix.to(torch.float32)
    zeros_f = torch.zeros_like(op_f)
    both_zero = (a_p == 0.0) & (a_s == 0.0)
    only_s = (a_p == 0.0) & (a_s != 0.0)
    only_p = (a_s == 0.0) & (a_p != 0.0)
    # Mask unused operand before multiplying so 0.0 * NaN / 0.0 * Inf never propagates.
    op_clean = torch.where(a_p == 0.0, zeros_f, op_f)
    os_clean = torch.where(a_s == 0.0, zeros_f, os_f)
    blended = a_p * op_clean + a_s * os_clean
    merged_o_f = torch.where(both_zero, zeros_f, torch.where(only_s, os_f, torch.where(only_p, op_f, blended)))
    merged_o = merged_o_f.to(o_prefix.dtype)
    if out is not None:
        out.copy_(merged_o)
        merged_o = out
    if lse_out is not None:
        lse_out.copy_(merged_lse)
        merged_lse = lse_out
    return merged_o, merged_lse


def cascade_attn_enabled() -> bool:
    """Return True when 2-Level Shared-Prefix Cascade Attention is enabled."""
    raw = os.environ.get("BLACKWELL_NVFP4_CASCADE_ATTN", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def detect_shared_prefix_pages(
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    page_size: int,
    q_len_per_req: int = 1,
    min_shared_pages: int = 4,
    min_batch_size: int = 4,
    seq_lens_cpu: Optional[Any] = None,
) -> Optional[Tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Detect common leading physical KV pages across all requests in an eager batch.

    Returns ``(shared_pages, shared_prefix_bt, shared_prefix_len_t, suffix_bt, suffix_seq_lens)``
    when ``bs >= min_batch_size`` and all requests share at least ``min_shared_pages`` full
    leading pages strictly preceding their query tokens, else ``None``. Never runs during
    CUDA graph capture and returns immediately in O(1) when ``bs < min_batch_size`` (zero
    c=1 overhead).
    """
    if block_tables.ndim != 2 or seq_lens.ndim != 1:
        return None
    bs = int(seq_lens.shape[0])
    if bs < int(min_batch_size) or int(page_size) <= 0:
        return None
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return None
    max_cols = int(block_tables.shape[1])
    if max_cols < int(min_shared_pages):
        return None

    min_seq_len: Optional[int] = None
    if seq_lens_cpu is not None:
        if isinstance(seq_lens_cpu, torch.Tensor):
            if seq_lens_cpu.device.type == "cpu" and seq_lens_cpu.numel() >= bs:
                min_seq_len = int(seq_lens_cpu[:bs].min().item())
        elif len(seq_lens_cpu) >= bs:
            min_seq_len = min(int(x) for x in seq_lens_cpu[:bs])
    if min_seq_len is None:
        min_seq_len = int(seq_lens[:bs].min().item())

    max_prefix_pages = min(max_cols, max(0, (min_seq_len - int(q_len_per_req)) // int(page_size)))
    if max_prefix_pages < int(min_shared_pages):
        return None

    bt_prefix = block_tables[:bs, :max_prefix_pages]
    # All requests must match row 0 and reference a valid non-negative page id.
    col_match = (bt_prefix == bt_prefix[0:1]).all(dim=0) & (bt_prefix[0] >= 0)
    mismatches = (~col_match).nonzero(as_tuple=False)
    shared_pages = int(mismatches[0].item()) if mismatches.numel() > 0 else max_prefix_pages
    if shared_pages < int(min_shared_pages):
        return None

    shared_tokens = int(shared_pages) * int(page_size)
    shared_prefix_bt = block_tables[0:1, :shared_pages].contiguous()
    shared_prefix_len = torch.tensor(
        [shared_tokens], dtype=torch.int32, device=seq_lens.device
    )
    suffix_bt = block_tables[:bs, shared_pages:].contiguous()
    suffix_seq_lens = (seq_lens[:bs].to(torch.int32) - shared_tokens).contiguous()
    return (
        shared_pages,
        shared_prefix_bt,
        shared_prefix_len,
        suffix_bt,
        suffix_seq_lens,
    )


def bf16_cascade_max_q_len() -> int:
    """Maximum per-request query length for BF16 Cascade decode/verify.

    Silicon microbench (`B=45, L_pre=4096`): `K=1` gains `1.30x`, whereas `K=8`
    (`360` queries) already achieves full L2 reuse of the shared prefix inside a
    single pass (`0.71x` with 2-pass Cascade). Default `2` captures decode speedups
    with zero regression on batched speculative verify (`K=8`/`K=16`).
    """
    raw = os.environ.get("BLACKWELL_NVFP4_BF16_CASCADE_MAX_Q_LEN", "2").strip()
    try:
        return max(1, int(raw))
    except ValueError:
        return 2


def can_run_bf16_cascade_attn(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    *,
    q_len_per_req: int = 1,
    window_left: int = -1,
    sinks: Optional[torch.Tensor] = None,
    kv_layout: str = "HND",
    max_q_len_per_req: Optional[int] = None,
) -> bool:
    """Check whether BF16 global KV inputs are eligible for SM120a 2-level Cascade Attention."""
    if window_left >= 0 or sinks is not None:
        return False
    if not (isinstance(q, torch.Tensor) and q.is_cuda and q.dtype == torch.bfloat16):
        return False
    if q.ndim != 3 or q.shape[2] != 128:
        return False
    ql_cap = bf16_cascade_max_q_len() if max_q_len_per_req is None else int(max_q_len_per_req)
    if q_len_per_req < 1 or q_len_per_req > min(64, ql_cap) or (q.shape[0] % q_len_per_req) != 0:
        return False
    if q.shape[1] <= 0 or (q.shape[1] % 16) != 0:
        return False
    if k_cache.device != q.device or v_cache.device != q.device:
        return False
    if (
        k_cache.ndim != 4
        or v_cache.ndim != 4
        or k_cache.shape != v_cache.shape
        or k_cache.dtype != torch.bfloat16
        or v_cache.dtype != torch.bfloat16
        or k_cache.shape[3] != 128
        or k_cache.stride(3) != 1
        or v_cache.stride(3) != 1
    ):
        return False
    is_hnd = kv_layout.upper() == "HND"
    num_kv_heads = int(k_cache.shape[1] if is_hnd else k_cache.shape[2])
    page_size = int(k_cache.shape[2] if is_hnd else k_cache.shape[1])
    if num_kv_heads * 16 != int(q.shape[1]):
        return False
    if page_size < 1 or page_size > 256 or (page_size & (page_size - 1)) != 0:
        return False
    return True


def nvfp4_cascade_shared_prefix_attn(
    q: torch.Tensor,
    kv_cache: Tuple[torch.Tensor, torch.Tensor],
    shared_prefix_block_table: torch.Tensor,
    shared_prefix_len: torch.Tensor,
    suffix_block_tables: torch.Tensor,
    suffix_seq_lens: torch.Tensor,
    *,
    kv_cache_sf: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    q_len_per_req: int = 1,
    kv_layout: str = "HND",
    bmm1_scale: Optional[float] = None,
    bmm2_scale: float = 1.0,
    custom_mask: Optional[torch.Tensor] = None,
    workspace_buffer: Optional[torch.Tensor] = None,
    use_fp8_tc: bool = False,
    use_nvfp4_qk: bool = False,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """2-Level Shared-Prefix Cascade Decode/Verify across `B` agents sharing one prefix.

    Reads the shared prefix KV ONCE across all `B * q_len_per_req` query rows
    (`batch=1, q_len=B*q_len_per_req, causal=False`), then reads each request's unique
    suffix KV (`batch=B, q_len=q_len_per_req, causal=True`), and merges both levels via
    exact `nvfp4_cascade_prefix_merge` (log2 LSE).
    """
    total_q = int(q.shape[0])
    num_qo_heads = int(q.shape[1])
    ql = int(q_len_per_req)
    if ql <= 0:
        raise ValueError(f"q_len_per_req must be positive, got {ql}")
    if total_q <= 0:
        return q.clone() if out is None else out
    if total_q % ql != 0:
        raise ValueError(f"q.shape[0] ({total_q}) must be divisible by q_len_per_req ({ql})")
    bs = total_q // ql
    max_wave_q = 2048
    if total_q > max_wave_q:
        if ql > max_wave_q:
            raise ValueError(
                f"q_len_per_req ({ql}) exceeds max_wave_q ({max_wave_q}) for nvfp4_cascade_shared_prefix_attn"
            )
        reqs_per_wave = max(1, max_wave_q // ql)
        chunks = []
        for s_req in range(0, bs, reqs_per_wave):
            e_req = min(bs, s_req + reqs_per_wave)
            chunks.append(
                nvfp4_cascade_shared_prefix_attn(
                    q[s_req * ql : e_req * ql],
                    kv_cache,
                    shared_prefix_block_table,
                    shared_prefix_len,
                    suffix_block_tables[s_req:e_req],
                    suffix_seq_lens[s_req:e_req],
                    kv_cache_sf=kv_cache_sf,
                    q_len_per_req=ql,
                    kv_layout=kv_layout,
                    bmm1_scale=bmm1_scale,
                    bmm2_scale=bmm2_scale,
                    custom_mask=None if custom_mask is None else custom_mask[s_req:e_req],
                    workspace_buffer=workspace_buffer,
                    use_fp8_tc=use_fp8_tc,
                    use_nvfp4_qk=use_nvfp4_qk,
                )
            )
        merged = torch.cat(chunks, dim=0)
        if out is not None:
            out.copy_(merged)
            return out
        return merged

    lse_prefix = torch.empty((total_q, num_qo_heads), dtype=torch.float32, device=q.device)
    o_prefix = nvfp4_nope_attn(
        q,
        kv_cache,
        shared_prefix_block_table,
        shared_prefix_len,
        kv_cache_sf=kv_cache_sf,
        q_len_per_req=total_q,
        kv_layout=kv_layout,
        bmm1_scale=bmm1_scale,
        bmm2_scale=bmm2_scale,
        causal=False,
        workspace_buffer=workspace_buffer,
        use_fp8_tc=use_fp8_tc,
        use_nvfp4_qk=use_nvfp4_qk,
        lse_out=lse_prefix,
    )
    lse_suffix = torch.empty((total_q, num_qo_heads), dtype=torch.float32, device=q.device)
    o_suffix = nvfp4_nope_attn(
        q,
        kv_cache,
        suffix_block_tables,
        suffix_seq_lens,
        kv_cache_sf=kv_cache_sf,
        q_len_per_req=ql,
        kv_layout=kv_layout,
        bmm1_scale=bmm1_scale,
        bmm2_scale=bmm2_scale,
        causal=True,
        custom_mask=custom_mask,
        workspace_buffer=workspace_buffer,
        use_fp8_tc=use_fp8_tc if ql >= 5 else False,
        use_nvfp4_qk=use_nvfp4_qk if ql >= 5 else False,
        lse_out=lse_suffix,
    )
    merged_out, _ = nvfp4_cascade_prefix_merge(
        o_prefix, lse_prefix, o_suffix, lse_suffix, out=out, lse_is_log2=True
    )
    return merged_out


def bf16_cascade_shared_prefix_attn(
    q: torch.Tensor,
    kv_cache: Tuple[torch.Tensor, torch.Tensor],
    shared_prefix_block_table: torch.Tensor,
    shared_prefix_len: torch.Tensor,
    suffix_block_tables: torch.Tensor,
    suffix_seq_lens: torch.Tensor,
    *,
    q_len_per_req: int = 1,
    kv_layout: str = "HND",
    bmm1_scale: Optional[float] = None,
    bmm2_scale: float = 1.0,
    custom_mask: Optional[torch.Tensor] = None,
    workspace_buffer: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """2-Level Shared-Prefix Cascade Decode/Verify for BF16 global KV caches (GQA=16, D=128).

    Reads the shared prefix KV ONCE across all `B * q_len_per_req` query rows via
    `bf16_swa_attn(..., window_left=-1, causal=False, lse_out=...)`, reads each request's
    unique suffix KV via `bf16_swa_attn(..., window_left=-1, causal=True, lse_out=...)`,
    and merges both levels via exact `nvfp4_cascade_prefix_merge(..., lse_is_log2=True)`.
    """
    total_q = int(q.shape[0])
    num_qo_heads = int(q.shape[1])
    ql = int(q_len_per_req)
    if ql <= 0:
        raise ValueError(f"q_len_per_req must be positive, got {ql}")
    if total_q <= 0:
        return q.clone() if out is None else out
    if total_q % ql != 0:
        raise ValueError(f"q.shape[0] ({total_q}) must be divisible by q_len_per_req ({ql})")
    bs = total_q // ql
    max_wave_q = 2048
    if total_q > max_wave_q:
        if ql > max_wave_q:
            raise ValueError(
                f"q_len_per_req ({ql}) exceeds max_wave_q ({max_wave_q}) for bf16_cascade_shared_prefix_attn"
            )
        reqs_per_wave = max(1, max_wave_q // ql)
        chunks = []
        for s_req in range(0, bs, reqs_per_wave):
            e_req = min(bs, s_req + reqs_per_wave)
            chunks.append(
                bf16_cascade_shared_prefix_attn(
                    q[s_req * ql : e_req * ql],
                    kv_cache,
                    shared_prefix_block_table,
                    shared_prefix_len,
                    suffix_block_tables[s_req:e_req],
                    suffix_seq_lens[s_req:e_req],
                    q_len_per_req=ql,
                    kv_layout=kv_layout,
                    bmm1_scale=bmm1_scale,
                    bmm2_scale=bmm2_scale,
                    custom_mask=None if custom_mask is None else custom_mask[s_req:e_req],
                    workspace_buffer=workspace_buffer,
                )
            )
        merged = torch.cat(chunks, dim=0)
        if out is not None:
            out.copy_(merged)
            return out
        return merged

    lse_prefix = torch.empty((total_q, num_qo_heads), dtype=torch.float32, device=q.device)
    o_prefix = bf16_swa_attn(
        q,
        kv_cache,
        shared_prefix_block_table,
        shared_prefix_len,
        q_len_per_req=total_q,
        window_left=-1,
        kv_layout=kv_layout,
        bmm1_scale=bmm1_scale,
        bmm2_scale=bmm2_scale,
        causal=False,
        workspace_buffer=workspace_buffer,
        lse_out=lse_prefix,
    )
    lse_suffix = torch.empty((total_q, num_qo_heads), dtype=torch.float32, device=q.device)
    o_suffix = bf16_swa_attn(
        q,
        kv_cache,
        suffix_block_tables,
        suffix_seq_lens,
        q_len_per_req=ql,
        window_left=-1,
        kv_layout=kv_layout,
        bmm1_scale=bmm1_scale,
        bmm2_scale=bmm2_scale,
        causal=True,
        custom_mask=custom_mask,
        workspace_buffer=workspace_buffer,
        lse_out=lse_suffix,
    )
    merged_out, _ = nvfp4_cascade_prefix_merge(
        o_prefix, lse_prefix, o_suffix, lse_suffix, out=out, lse_is_log2=True
    )
    return merged_out


def xattn_fp8_prefill_enabled() -> bool:
    """Return True when opt-in XAttention + FlexPrefill sparse FP8 prefill is enabled."""
    return os.environ.get("BLACKWELL_NVFP4_XATTN_PREFILL", "0") == "1"


def xattn_score_and_mask_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    *,
    sm_scale: Optional[float] = None,
    stride_s: int = 8,
    num_sink_blocks: int = 2,
    num_local_blocks: int = 8,
    min_dense_blocks: int = 64,
    mass_threshold: float = 0.95,
    dense_fallback_ratio: float = 0.50,
    bm: int = 128,
    bn: int = 64,
) -> torch.Tensor:
    """Reference XAttention stride-S antidiagonal scoring + FlexPrefill dense-head fallback.

    Input: `q: [Q_len, H_q, D]`, `k: [K_len, H_kv, D]`.
    Returns bool block mask `[H_q, num_q_tiles, num_kv_tiles]`.
    """
    q_len, h_q, d = q.shape
    k_len, h_kv, _ = k.shape
    gqa = h_q // h_kv
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(float(d))
    num_q_tiles = (q_len + bm - 1) // bm
    num_kv_tiles = (k_len + bn - 1) // bn
    mask = torch.zeros((h_q, num_q_tiles, num_kv_tiles), dtype=torch.bool, device=q.device)
    prefix_len = k_len - q_len
    stride = 16 if stride_s >= 16 else 8
    step_c = 2 if stride >= 16 else 1
    num_samples = bn // step_c  # 64 pairs @ S=8 (100% K-col coverage), 32 @ S=16

    qf = q.to(torch.float32)
    kf = k.to(torch.float32)

    for h in range(h_q):
        hk = h // gqa
        for qt in range(num_q_tiles):
            q_start = qt * bm
            q_end = min(q_start + bm, q_len)
            max_vis_k = prefix_len + q_end - 1
            end_tile = min((max_vis_k + bn) // bn, num_kv_tiles) if max_vis_k >= 0 else 0
            if end_tile <= 0:
                continue
            sink_end = min(end_tile, num_sink_blocks)
            local_beg = max(sink_end, end_tile - num_local_blocks)
            if end_tile <= min_dense_blocks or local_beg <= sink_end:
                mask[h, qt, :end_tile] = True
                continue
            mask[h, qt, :sink_end] = True
            mask[h, qt, local_beg:end_tile] = True

            mid_tiles = list(range(sink_end, local_beg))
            scores = []
            for kt in mid_tiles:
                k_base = kt * bn
                dots = []
                for a in range(num_samples):
                    c_loc = a * step_c
                    if stride >= 16:
                        r_loc = (((a >> 2) * 16) + (15 - ((a & 3) << 2))) & (bm - 1)
                    else:
                        r_loc = (((a >> 3) * 16) + (15 - ((a & 7) << 1))) & (bm - 1)
                    qi = min(q_start + r_loc, q_len - 1)
                    ki = min(k_base + c_loc, k_len - 1)
                    if ki > prefix_len + qi:
                        continue
                    dots.append(float(torch.dot(qf[qi, h], kf[ki, hk]).item()) * float(sm_scale))
                if dots:
                    scores.append(0.5 * max(dots) + 0.5 * (sum(dots) / len(dots)))
                else:
                    scores.append(float("-inf"))

            sc_t = torch.tensor(scores, dtype=torch.float32)
            probs = torch.softmax(sc_t, dim=0)
            order = torch.argsort(sc_t, descending=True)
            cum_mass = 0.0
            kept = []
            for idx_i in order.tolist():
                kept.append(idx_i)
                cum_mass += float(probs[idx_i].item())
                if cum_mass >= mass_threshold:
                    break
            if len(kept) > dense_fallback_ratio * len(mid_tiles):
                mask[h, qt, :end_tile] = True
            else:
                for idx_i in kept:
                    mask[h, qt, mid_tiles[idx_i]] = True
    return mask


def xattn_fp8_prefill_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    *,
    max_q_len: int,
    max_kv_len: int,
    block_tables: Optional[torch.Tensor] = None,
    kv_layout: str = "HND",
    window_left: int = -1,
    sm_scale: Optional[float] = None,
    causal: bool = True,
    use_smooth_k: bool = True,
    stride_s: int = 8,
    num_sink_blocks: int = 2,
    num_local_blocks: int = 8,
    min_dense_blocks: int = 64,
    mass_threshold: float = 0.95,
    dense_fallback_ratio: float = 0.50,
    smooth_k_workspace: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run opt-in SM120a XAttention stride-8/16 + FlexPrefill sparse FP8 causal prefill."""
    if not ensure_nvfp4_attn_loaded() or not hasattr(torch.ops.blackwell_nvfp4, "xattn_fp8_prefill_attn"):
        raise RuntimeError("blackwell_nvfp4 xattn_fp8_prefill_attn CUDA extension is not available.")

    q_c = q if (q.is_contiguous() or _is_aligned_ragged_q(q)) else q.contiguous()
    is_paged = block_tables is not None
    is_hnd = kv_layout.upper() == "HND"
    if is_paged:
        k_in, v_in = k, v
        page_size = int(k.shape[2] if is_hnd else k.shape[1])
        num_kv_heads = int(k.shape[1] if is_hnd else k.shape[2])
    else:
        k_in = k if (k.is_contiguous() or _is_aligned_ragged_kv(k)) else k.contiguous()
        v_in = v if (v.is_contiguous() or _is_aligned_ragged_kv(v)) else v.contiguous()
        page_size = 1
        num_kv_heads = int(k_in.shape[1])

    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(float(q_c.shape[2]))
    cu_q_i32 = cu_seqlens_q.to(torch.int32).reshape(-1).contiguous()
    bs = int(cu_q_i32.shape[0]) - 1
    k_lens_i32 = _normalize_prefill_k_lens(cu_seqlens_k, bs=bs, is_paged=is_paged) if bs > 0 else cu_seqlens_k.to(torch.int32).contiguous()
    num_qo_heads = int(q_c.shape[1])
    max_q_tiles = (int(max_q_len) + 127) // 128
    max_kv_tiles = (int(max_kv_len) + 63) // 64
    mask_words = (max_kv_tiles + 31) // 32

    block_mask = torch.empty(
        (bs, num_qo_heads, max_q_tiles, mask_words), dtype=torch.int32, device=q_c.device
    )
    score_scratch = torch.empty(
        (bs, num_qo_heads, max_q_tiles, max_kv_tiles), dtype=torch.float32, device=q_c.device
    )
    out_buf = (
        torch.empty(q_c.shape, dtype=q_c.dtype, device=q_c.device)
        if out is None
        else (out if out.is_contiguous() else torch.empty(q_c.shape, dtype=q_c.dtype, device=q_c.device))
    )

    torch.ops.blackwell_nvfp4.xattn_fp8_prefill_attn(
        q_c,
        k_in,
        v_in,
        cu_q_i32,
        k_lens_i32,
        block_tables,
        smooth_k_workspace,
        block_mask,
        score_scratch,
        out_buf,
        int(max_q_len),
        int(max_kv_len),
        int(page_size),
        bool(is_hnd),
        int(window_left),
        float(sm_scale),
        bool(causal),
        bool(use_smooth_k),
        int(stride_s),
        int(num_sink_blocks),
        int(num_local_blocks),
        int(min_dense_blocks),
        float(mass_threshold),
        float(dense_fallback_ratio),
    )
    if out is not None and out_buf.data_ptr() != out.data_ptr():
        out.copy_(out_buf)
        return out
    return out_buf
