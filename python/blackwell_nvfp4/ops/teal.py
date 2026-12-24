"""Opt-In Layer 12 TEAL Block-16/64 Activation Sparsity & Lossless Layer 8 Self-Drafting Ops.

Strictly opt-in for target verification: `BLACKWELL_NVFP4_TEAL_SPARSITY` defaults to `0.0` (OFF).
Also exposes `teal_self_draft_mask` for 100% lossless Layer 8 self-speculative drafting where
the draft pass runs TEAL-50% sparse `down_proj` and the target pass verifies 100% dense.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

try:
    import torch

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False

TEAL_MAX_M = 16
TEAL_MAX_K = 32768


def get_teal_sparsity_target() -> float:
    """Return configured TEAL sparsity in [0.0, 0.95] (strictly 0.0 / OFF by default)."""
    raw = os.environ.get("BLACKWELL_NVFP4_TEAL_SPARSITY", "0.0").strip()
    try:
        val = float(raw)
    except ValueError:
        return 0.0
    if val <= 0.0:
        return 0.0
    return min(0.95, val)


def is_teal_enabled() -> bool:
    """Return True only when user explicitly opted into TEAL sparsity (> 0.0)."""
    return get_teal_sparsity_target() > 0.0


def is_teal_eligible(M: int, N: int, K: int, block_size: int = 64) -> bool:
    """Return True when (M, N, K, block_size) satisfies SM120a TEAL sparse GEMM constraints."""
    return (
        1 <= M <= TEAL_MAX_M
        and N >= 64
        and (N % 64 == 0)
        and 64 <= K <= TEAL_MAX_K
        and (K % 64 == 0)
        and block_size in (16, 64)
    )


@dataclass
class TealMaskRefResult:
    block_mask_bits: List[int]
    active_k64_ids: List[int]
    num_active_k64: int
    tau: float
    pruned_fraction: float


def teal_block_mask_ref(
    x: Sequence[Sequence[float]],
    tau: float,
    block_size: int = 64,
) -> TealMaskRefResult:
    """Pure-Python exact reference for sm120_teal_block_mask_and_quant_kernel masking."""
    if block_size not in (16, 64):
        raise ValueError(f"block_size must be 16 or 64, got {block_size}")
    M = len(x)
    K = len(x[0])
    num_k64 = K // 64
    num_blocks = K // block_size
    num_words = (num_blocks + 31) // 32
    words = [0] * num_words
    k64_active = [False] * num_k64
    active_blocks = 0

    for b in range(num_blocks):
        start = b * block_size
        end = start + block_size
        amax = 0.0
        for m in range(M):
            for k in range(start, end):
                av = abs(x[m][k])
                if av > amax:
                    amax = av
        if tau <= 0.0 or amax >= tau:
            words[b >> 5] |= 1 << (b & 31)
            k64_idx = (b >> 2) if block_size == 16 else b
            k64_active[k64_idx] = True
            active_blocks += 1

    active_ids = [i for i, flag in enumerate(k64_active) if flag]
    return TealMaskRefResult(
        block_mask_bits=words,
        active_k64_ids=active_ids,
        num_active_k64=len(active_ids),
        tau=float(tau),
        pruned_fraction=1.0 - (active_blocks / num_blocks if num_blocks else 1.0),
    )


def teal_self_draft_mask_ref(
    x: Sequence[Sequence[float]],
    target_sparsity: float = 0.50,
    block_size: int = 64,
) -> TealMaskRefResult:
    """Pure-Python reference for sm120_teal_self_draft_mask_kernel (24-step bisection)."""
    if block_size not in (16, 64):
        raise ValueError(f"block_size must be 16 or 64, got {block_size}")
    M = len(x)
    K = len(x[0])
    num_blocks = K // block_size
    amaxes = [0.0] * num_blocks
    for b in range(num_blocks):
        start = b * block_size
        end = start + block_size
        a = 0.0
        for m in range(M):
            for k in range(start, end):
                av = abs(x[m][k])
                if av > a:
                    a = av
        amaxes[b] = a

    hi = max(amaxes) if amaxes else 0.0
    tau = 0.0
    if target_sparsity > 0.0 and hi > 0.0:
        target_pruned = int(target_sparsity * num_blocks)
        lo = 0.0
        for _ in range(24):
            mid = 0.5 * (lo + hi)
            pruned = sum(1 for a in amaxes if a < mid)
            if pruned < target_pruned:
                lo = mid
            else:
                hi = mid
        tau = hi
    return teal_block_mask_ref(x, tau=tau, block_size=block_size)


def teal_sparse_gemm_ref(
    x: Sequence[Sequence[float]],
    w: Sequence[Sequence[float]],
    block_mask_bits: Sequence[int],
    active_k64_ids: Sequence[int],
    block_size: int = 64,
    residual: Optional[Sequence[Sequence[float]]] = None,
) -> Tuple[List[List[float]], float]:
    """Pure-Python reference for TEAL sparse GEMM skipping inactive K64 tiles.

    Returns (out [M, N], dram_weight_fraction_read).
    """
    M = len(x)
    K = len(x[0])
    N = len(w)
    num_k64 = K // 64
    out = [[0.0] * N for _ in range(M)]
    active_set = set(active_k64_ids)

    for m in range(M):
        for n in range(N):
            acc = 0.0
            for k64 in active_k64_ids:
                if block_size == 64:
                    base = k64 * 64
                    for j in range(64):
                        acc += x[m][base + j] * w[n][base + j]
                else:
                    for sub in range(4):
                        b = k64 * 4 + sub
                        if (block_mask_bits[b >> 5] >> (b & 31)) & 1:
                            base = b * 16
                            for j in range(16):
                                acc += x[m][base + j] * w[n][base + j]
            if residual is not None:
                acc += residual[m][n]
            out[m][n] = acc
    return out, (len(active_set) / num_k64 if num_k64 else 0.0)


if _HAS_TORCH:
    def _register_teal_fakes() -> None:
        try:
            @torch.library.register_fake("blackwell_nvfp4::teal_block_mask_and_quant")
            def _fake_teal_block_mask_and_quant(*args):
                return None

            @torch.library.register_fake("blackwell_nvfp4::teal_self_draft_mask")
            def _fake_teal_self_draft_mask(*args):
                return None

            @torch.library.register_fake("blackwell_nvfp4::teal_self_draft_mask_and_quant")
            def _fake_teal_self_draft_mask_and_quant(*args):
                return None

            @torch.library.register_fake("blackwell_nvfp4::teal_sparse_w4a4_gemm")
            def _fake_teal_sparse_w4a4_gemm(*args):
                return None
        except RuntimeError:
            pass

    _register_teal_fakes()


def teal_block_mask_and_quant(
    x,
    scale_inv,
    tau: float,
    block_size: int = 64,
    out_buffers: Optional[dict] = None,
):
    """CUDA op: BF16 -> TEAL block-16/64 bitmask + NVFP4 128x4 quant + active k64 tile list."""
    if not _HAS_TORCH:
        raise RuntimeError("PyTorch is required to call CUDA op teal_block_mask_and_quant")
    M, K = int(x.shape[0]), int(x.shape[1])
    num_k64 = K // 64
    num_blocks = (K // 16) if block_size == 16 else num_k64
    num_words = (num_blocks + 31) // 32
    dev = x.device
    buf = out_buffers if out_buffers is not None else {}

    out_fp4 = buf["out_fp4"] if "out_fp4" in buf else torch.empty((M, K // 2), dtype=torch.uint8, device=dev)
    out_sf = buf["out_sf"] if "out_sf" in buf else torch.empty((128, K // 16), dtype=torch.uint8, device=dev)
    mask_bits = buf["block_mask_bits"] if "block_mask_bits" in buf else torch.empty((num_words,), dtype=torch.int32, device=dev)
    active_ids = buf["active_k64_ids"] if "active_k64_ids" in buf else torch.empty((num_k64,), dtype=torch.int32, device=dev)
    num_active = buf["num_active_k64"] if "num_active_k64" in buf else torch.empty((1,), dtype=torch.int32, device=dev)

    torch.ops.blackwell_nvfp4.teal_block_mask_and_quant(
        x, scale_inv, float(tau), int(block_size),
        out_fp4, out_sf, mask_bits, active_ids, num_active,
    )
    return out_fp4, out_sf, mask_bits, active_ids, num_active


def teal_self_draft_mask(
    x,
    target_sparsity: float = 0.50,
    block_size: int = 64,
    out_buffers: Optional[dict] = None,
):
    """CUDA op: Generate quantile TEAL mask for lossless Layer 8 TEAL-50% self-drafting."""
    if not _HAS_TORCH:
        raise RuntimeError("PyTorch is required to call CUDA op teal_self_draft_mask")
    K = int(x.shape[1])
    num_k64 = K // 64
    num_blocks = (K // 16) if block_size == 16 else num_k64
    num_words = (num_blocks + 31) // 32
    dev = x.device
    buf = out_buffers if out_buffers is not None else {}

    mask_bits = buf["block_mask_bits"] if "block_mask_bits" in buf else torch.empty((num_words,), dtype=torch.int32, device=dev)
    active_ids = buf["active_k64_ids"] if "active_k64_ids" in buf else torch.empty((num_k64,), dtype=torch.int32, device=dev)
    num_active = buf["num_active_k64"] if "num_active_k64" in buf else torch.empty((1,), dtype=torch.int32, device=dev)
    tau_out = buf["tau_out"] if "tau_out" in buf else torch.empty((1,), dtype=torch.float32, device=dev)

    torch.ops.blackwell_nvfp4.teal_self_draft_mask(
        x, float(target_sparsity), int(block_size),
        mask_bits, active_ids, num_active, tau_out,
    )
    return mask_bits, active_ids, num_active, tau_out


def teal_self_draft_mask_and_quant(
    x,
    scale_inv,
    target_sparsity: float = 0.50,
    block_size: int = 64,
    out_buffers: Optional[dict] = None,
):
    """CUDA op: Zero-host-sync fused quantile TEAL mask + parallel NVFP4 128x4 quantization."""
    if not _HAS_TORCH:
        raise RuntimeError("PyTorch is required to call CUDA op teal_self_draft_mask_and_quant")
    M, K = int(x.shape[0]), int(x.shape[1])
    num_k64 = K // 64
    num_blocks = (K // 16) if block_size == 16 else num_k64
    num_words = (num_blocks + 31) // 32
    dev = x.device
    buf = out_buffers if out_buffers is not None else {}

    out_fp4 = buf["out_fp4"] if "out_fp4" in buf else torch.empty((M, K // 2), dtype=torch.uint8, device=dev)
    out_sf = buf["out_sf"] if "out_sf" in buf else torch.empty((128, K // 16), dtype=torch.uint8, device=dev)
    mask_bits = buf["block_mask_bits"] if "block_mask_bits" in buf else torch.empty((num_words,), dtype=torch.int32, device=dev)
    active_ids = buf["active_k64_ids"] if "active_k64_ids" in buf else torch.empty((num_k64,), dtype=torch.int32, device=dev)
    num_active = buf["num_active_k64"] if "num_active_k64" in buf else torch.empty((1,), dtype=torch.int32, device=dev)
    tau_out = buf["tau_out"] if "tau_out" in buf else None

    torch.ops.blackwell_nvfp4.teal_self_draft_mask_and_quant(
        x, scale_inv, float(target_sparsity), int(block_size),
        out_fp4, out_sf, mask_bits, active_ids, num_active, tau_out,
    )
    return out_fp4, out_sf, mask_bits, active_ids, num_active, tau_out


def teal_sparse_w4a4_gemm(
    act_fp4,
    act_sf,
    w_fp4,
    w_sf,
    alpha,
    active_k64_ids,
    num_active_k64,
    residual=None,
    partials=None,
    out=None,
):
    """CUDA op: SM120a Swap-AB + Split-K NVFP4 GEMM skipping inactive K64 weight tiles."""
    if not _HAS_TORCH:
        raise RuntimeError("PyTorch is required to call CUDA op teal_sparse_w4a4_gemm")
    M = int(act_fp4.shape[0])
    N = int(w_fp4.shape[0])
    dev = act_fp4.device
    if out is None:
        out = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
    if partials is None:
        partials = torch.empty((4 * M * N,), dtype=torch.float32, device=dev)
    torch.ops.blackwell_nvfp4.teal_sparse_w4a4_gemm(
        act_fp4, act_sf, w_fp4, w_sf, alpha,
        active_k64_ids, num_active_k64, residual, partials, out,
    )
    return out
