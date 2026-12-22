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
        ) -> None:
            torch._check(q.ndim == 3 and q.dtype == torch.bfloat16, lambda: "q must be 3D bf16")
            torch._check(out.shape == q.shape and out.dtype == torch.bfloat16, lambda: "out matches q")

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


def get_nvfp4_attn_workspace(
    device: Union[torch.device, str, int], min_bytes: int = DEFAULT_WORKSPACE_BYTES
) -> torch.Tensor:
    """Return a pre-allocated static uint8 workspace for Split-KV partials.

    Workspaces are keyed by `(device_index, cuda_stream)` so concurrent streams never
    alias mutable partials. During CUDA graph capture, falls back only to a pre-warmed
    `(device_index, default_stream)` workspace (supporting PyTorch's transient capture
    stream for serialized default-stream replay); for concurrent multi-stream graph
    replay, warm and capture each graph on its own dedicated `torch.cuda.Stream` or
    pass an explicit `workspace_buffer`.
    """
    dev, idx = _resolve_dev(device)
    key = (idx, _current_stream_ptr(dev))
    buf = _WORKSPACE_BY_DEVICE.get(key)
    if buf is not None and buf.numel() >= min_bytes:
        return buf
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        default_buf = _WORKSPACE_BY_DEVICE.get((idx, _default_stream_ptr(dev)))
        if default_buf is not None and default_buf.numel() >= min_bytes:
            return default_buf
        raise RuntimeError(
            "nvfp4_nope_attn workspace was not pre-allocated before CUDA graph capture. "
            "Call warmup_nvfp4_attn(device) on the capture or default stream prior to capture."
        )
    with _LOCK:
        buf = _WORKSPACE_BY_DEVICE.get(key)
        if buf is None or buf.numel() < min_bytes:
            buf = torch.empty((max(min_bytes, DEFAULT_WORKSPACE_BYTES),), dtype=torch.uint8, device=dev)
            _WORKSPACE_BY_DEVICE[key] = buf
    return buf


def release_nvfp4_attn_workspaces(device: Optional[Union[torch.device, str, int]] = None) -> None:
    """Release cached Split-KV attention workspaces across all streams."""
    with _LOCK:
        if device is None:
            _WORKSPACE_BY_DEVICE.clear()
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
) -> torch.Tensor:
    """Run SM120a PTX 9.1 NVFP4 Global NoPE Split-KV FlashAttention.

    Parameters match SGLang's `TRTLLMHAAttnBackend._run_fixed_q_len_decode` directly
    so no format conversions or buffer copies are required.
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
