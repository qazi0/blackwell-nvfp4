"""Fused C++20 Speculative Step Controller Python Wrapper & Reference Implementation.

Calls `torch.ops.blackwell_turbo.fused_spec_step_prepare(_out)` (compiled from
`csrc/cpu/step_controller.cpp`) to build `qo_indptr`, `kv_indptr`, `swa_kv_indptr`,
`positions`, optional compact `active_tokens_out`, and concurrency-aware dynamic `K`
bucket (`bs * K <= 192`) directly over pinned CPU tensor memory in < 8 us with
zero `.tolist()`, `.item()`, or Python `torch.cumsum` overhead.

Supports:
  1. Native PyTorch `_C` extension (`torch.ops.blackwell_turbo.fused_spec_step_prepare_out`).
  2. Optional standalone C-ABI shared library via `ctypes` (`bwnvfp4_fused_spec_step_prepare_i32`).
  3. Exact pure-Python / PyTorch CPU reference fallback when the extension is absent.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

try:
    import torch
except ImportError:  # pragma: no cover - CPU-only developer host without torch
    torch = None  # type: ignore[assignment]

DEFAULT_SPEC_TOKEN_BUDGET = 192


@dataclass(frozen=True)
class SpecStepMetadata:
    """Output bundle returned by `fused_spec_step_prepare`."""

    qo_indptr: object
    kv_indptr: object
    swa_kv_indptr: object
    positions: object
    effective_k: int
    k_bucket_id: int
    total_qo_tokens: int
    total_kv_tokens: int


def select_dynamic_spec_k(
    bs: int,
    requested_k: int,
    *,
    adaptive_k: bool = True,
    max_token_budget: int = DEFAULT_SPEC_TOKEN_BUDGET,
) -> int:
    """Bit-exact Python mirror of `blackwell_turbo::select_dynamic_spec_k`."""
    if requested_k <= 1:
        return 1
    if not adaptive_k or bs <= 0:
        return int(requested_k)
    if bs <= 2:
        tier_cap = 64
    elif bs <= 8:
        tier_cap = 16
    elif bs <= 16:
        tier_cap = 8
    else:
        tier_cap = 4
    budget = max_token_budget if max_token_budget > 0 else DEFAULT_SPEC_TOKEN_BUDGET
    budget_cap = (budget // bs) if budget >= bs else 1
    cap = max(1, min(tier_cap, budget_cap))
    return min(int(requested_k), cap)


def spec_k_to_bucket_id(effective_k: int) -> int:
    """Map effective speculative width `K` to discrete CUDA graph bucket ID in [0, 4]."""
    if effective_k <= 4:
        return 0
    if effective_k <= 8:
        return 1
    if effective_k <= 16:
        return 2
    if effective_k <= 32:
        return 3
    return 4


def fused_spec_step_prepare_ref_py(
    pinned_tokens: Optional[Sequence[int]],
    pinned_lens: Sequence[int],
    prefix_lens: Optional[Sequence[int]],
    max_kv_len: int,
    bs: int,
    requested_k: int,
    swa_window: int,
    *,
    token_stride: Optional[int] = None,
    adaptive_k: bool = True,
    lens_include_draft: bool = False,
    max_token_budget: int = DEFAULT_SPEC_TOKEN_BUDGET,
) -> Tuple[List[int], List[int], List[int], List[int], Optional[List[int]], int, int]:
    """Pure-Python bit-exact reference matching `csrc/cpu/step_controller.cpp`."""
    eff_k = select_dynamic_spec_k(
        bs, requested_k, adaptive_k=adaptive_k, max_token_budget=max_token_budget
    )
    bucket_id = spec_k_to_bucket_id(eff_k)
    if bs <= 0:
        return [0], [0], [0], [], ([] if pinned_tokens is not None else None), eff_k, bucket_id

    stride = int(token_stride) if token_stride is not None else int(requested_k)
    copy_tokens = pinned_tokens is not None and stride >= eff_k and len(pinned_tokens) >= bs * stride
    swa_span = (swa_window + eff_k - 1) if swa_window > 0 else 0

    qo_indptr = [0]
    kv_indptr = [0]
    swa_kv_indptr = [0]
    positions: List[int] = []
    active_tokens: Optional[List[int]] = [] if copy_tokens else None

    qo_acc = 0
    kv_acc = 0
    swa_acc = 0
    for i in range(bs):
        raw_len = int(pinned_lens[i])
        seq_kv = raw_len if lens_include_draft else (raw_len + eff_k)
        if seq_kv < eff_k:
            seq_kv = eff_k
        if max_kv_len > 0 and seq_kv > max_kv_len:
            seq_kv = max_kv_len

        swa_kv = swa_span if (swa_span > 0 and seq_kv > swa_span) else seq_kv

        base_pos = seq_kv - eff_k
        if prefix_lens is not None and i < len(prefix_lens) and int(prefix_lens[i]) >= 0:
            base_pos = int(prefix_lens[i])

        for j in range(eff_k):
            positions.append(base_pos + j)

        if copy_tokens and active_tokens is not None and pinned_tokens is not None:
            row_start = i * stride
            for j in range(eff_k):
                active_tokens.append(int(pinned_tokens[row_start + j]))

        qo_acc += eff_k
        kv_acc += seq_kv
        swa_acc += swa_kv
        qo_indptr.append(qo_acc)
        kv_indptr.append(kv_acc)
        swa_kv_indptr.append(swa_acc)

    return qo_indptr, kv_indptr, swa_kv_indptr, positions, active_tokens, eff_k, bucket_id


def fused_verify_plan_prepare_ref_py(
    prefix_lens: Sequence[int],
    bs: int,
    verify_width: int,
    eff_window: int = -1,
    *,
    need_kv_indptr: bool = False,
    need_packed_indptr: bool = False,
) -> Tuple[List[int], Optional[List[int]], Optional[List[int]], int, int, int]:
    """Pure-Python bit-exact reference matching `fused_verify_plan_prepare_impl`."""
    _I32_MIN = -(1 << 31)
    _I32_MAX = 0x7FFFFFFF
    b_cnt = int(bs)
    vw = int(verify_width)
    win = int(eff_window)
    if b_cnt < 0 or b_cnt > _I32_MAX:
        raise ValueError(f"bs must be in [0, {_I32_MAX}], got {b_cnt}")
    if vw < _I32_MIN or vw > _I32_MAX:
        raise ValueError(f"verify_width overflows int32: {vw}")
    if win < _I32_MIN or win > _I32_MAX:
        raise ValueError(f"eff_window overflows int32: {win}")
    kv_indptr: Optional[List[int]] = [0] if need_kv_indptr else None
    packed_indptr: Optional[List[int]] = [0] if need_packed_indptr else None
    if b_cnt == 0:
        return [], kv_indptr, packed_indptr, 0, 0, 0

    kv_lens: List[int] = []
    max_kv = 0
    kv_acc = 0
    packed_acc = 0
    for i in range(b_cnt):
        p = int(prefix_lens[i])
        if p < _I32_MIN or p > _I32_MAX:
            raise ValueError(f"prefix_lens[{i}] overflows int32: {p}")
        if win > 0 and p > win:
            p = win
        kv_len = p + vw
        if kv_len < _I32_MIN or kv_len > _I32_MAX:
            raise ValueError(f"kv_len overflows int32 at i={i}: {kv_len}")
        if i == 0 or kv_len > max_kv:
            max_kv = kv_len
        kv_lens.append(kv_len)
        kv_acc += kv_len
        if kv_indptr is not None:
            if kv_acc < _I32_MIN or kv_acc > _I32_MAX:
                raise ValueError(f"kv_indptr overflows int32 at i={i}: {kv_acc}")
            kv_indptr.append(kv_acc)
        if packed_indptr is not None:
            bits = kv_len * vw if (kv_len > 0 and vw > 0) else 0
            p_bytes = ((bits + 7) >> 3) if bits > 0 else 0
            packed_acc += p_bytes
            if packed_acc > _I32_MAX:
                raise ValueError(f"packed_indptr overflows int32 at i={i}: {packed_acc}")
            packed_indptr.append(packed_acc)
    return kv_lens, kv_indptr, packed_indptr, max_kv, kv_acc, packed_acc


def _register_step_controller_fakes() -> None:
    if torch is None:
        return
    ns = getattr(torch.ops, "blackwell_turbo", None)
    if ns is None:
        return

    if hasattr(ns, "fused_spec_step_prepare_out"):

        @torch.library.register_fake("blackwell_turbo::fused_spec_step_prepare_out")
        def _fake_fused_spec_step_prepare_out(
            pinned_tokens: "torch.Tensor",
            pinned_lens: "torch.Tensor",
            prefix_lens: Optional["torch.Tensor"],
            max_kv_len: int,
            bs: int,
            K: int,
            swa_window: int,
            qo_indptr: "torch.Tensor",
            kv_indptr: "torch.Tensor",
            swa_kv_indptr: "torch.Tensor",
            positions: "torch.Tensor",
            active_tokens_out: Optional["torch.Tensor"] = None,
            adaptive_k: bool = True,
            lens_include_draft: bool = False,
            max_token_budget: int = DEFAULT_SPEC_TOKEN_BUDGET,
        ) -> Tuple[int, int, int, int]:
            eff_k = select_dynamic_spec_k(
                bs, K, adaptive_k=adaptive_k, max_token_budget=max_token_budget
            )
            return (eff_k, spec_k_to_bucket_id(eff_k), bs * eff_k, 0)

    if hasattr(ns, "fused_spec_step_prepare"):

        @torch.library.register_fake("blackwell_turbo::fused_spec_step_prepare")
        def _fake_fused_spec_step_prepare(
            pinned_tokens: "torch.Tensor",
            pinned_lens: "torch.Tensor",
            prefix_lens: Optional["torch.Tensor"],
            max_kv_len: int,
            bs: int,
            K: int,
            swa_window: int,
            adaptive_k: bool = True,
            lens_include_draft: bool = False,
            max_token_budget: int = DEFAULT_SPEC_TOKEN_BUDGET,
        ) -> Tuple[
            "torch.Tensor",
            "torch.Tensor",
            "torch.Tensor",
            "torch.Tensor",
            int,
            int,
        ]:
            eff_k = select_dynamic_spec_k(
                bs, K, adaptive_k=adaptive_k, max_token_budget=max_token_budget
            )
            return (
                pinned_lens.new_empty((bs + 1,), dtype=torch.int32),
                pinned_lens.new_empty((bs + 1,), dtype=torch.int32),
                pinned_lens.new_empty((bs + 1,), dtype=torch.int32),
                pinned_lens.new_empty((bs * eff_k,), dtype=torch.int32),
                eff_k,
                spec_k_to_bucket_id(eff_k),
            )

    if hasattr(ns, "fused_verify_plan_prepare_out"):

        @torch.library.register_fake("blackwell_turbo::fused_verify_plan_prepare_out")
        def _fake_fused_verify_plan_prepare_out(
            prefix_lens: "torch.Tensor",
            bs: int,
            verify_width: int,
            eff_window: int,
            kv_lens_out: Optional["torch.Tensor"] = None,
            kv_indptr_out: Optional["torch.Tensor"] = None,
            packed_indptr_out: Optional["torch.Tensor"] = None,
        ) -> Tuple[int, int, int]:
            return (0, 0, 0)


_register_step_controller_fakes()


def has_native_step_controller() -> bool:
    """Return True iff the compiled C++20 `fused_spec_step_prepare_out` op is loaded."""
    if torch is None:
        return False
    ns = getattr(torch.ops, "blackwell_turbo", None)
    return ns is not None and hasattr(ns, "fused_spec_step_prepare_out")


def has_native_verify_plan_controller() -> bool:
    """Return True iff the compiled C++20 `fused_verify_plan_prepare_out` op is loaded."""
    if torch is None:
        return False
    ns = getattr(torch.ops, "blackwell_turbo", None)
    return ns is not None and hasattr(ns, "fused_verify_plan_prepare_out")


def bind_step_controller_cdll(lib_path: str) -> ctypes.CDLL:
    """Load standalone C-ABI shared library exporting `bwnvfp4_fused_spec_step_prepare_i32`."""
    lib = ctypes.CDLL(lib_path)
    i32_p = ctypes.POINTER(ctypes.c_int32)
    lib.bwnvfp4_fused_spec_step_prepare_i32.argtypes = [
        i32_p,  # pinned_tokens
        ctypes.c_int32,  # token_stride
        i32_p,  # pinned_lens
        i32_p,  # prefix_lens
        ctypes.c_int32,  # max_kv_len
        ctypes.c_int32,  # bs
        ctypes.c_int32,  # requested_k
        ctypes.c_int32,  # swa_window
        i32_p,  # qo_indptr
        i32_p,  # kv_indptr
        i32_p,  # swa_kv_indptr
        i32_p,  # positions
        i32_p,  # active_tokens_out
        ctypes.c_int32,  # adaptive_k
        ctypes.c_int32,  # lens_include_draft
        ctypes.c_int32,  # max_token_budget
        i32_p,  # out_effective_k
        i32_p,  # out_k_bucket_id
        i32_p,  # out_total_qo_tokens
        i32_p,  # out_total_kv_tokens
    ]
    lib.bwnvfp4_fused_spec_step_prepare_i32.restype = None
    i64_p = ctypes.POINTER(ctypes.c_int64)
    if hasattr(lib, "bwnvfp4_fused_verify_plan_prepare_i32"):
        lib.bwnvfp4_fused_verify_plan_prepare_i32.argtypes = [
            i32_p,  # prefix_lens
            ctypes.c_int32,  # bs
            ctypes.c_int32,  # verify_width
            ctypes.c_int32,  # eff_window
            i32_p,  # kv_lens_out
            i32_p,  # kv_indptr_out
            i32_p,  # packed_indptr_out
            i32_p,  # out_max_kv_len
            i64_p,  # out_total_kv_tokens
            i64_p,  # out_packed_total_bytes
        ]
        lib.bwnvfp4_fused_verify_plan_prepare_i32.restype = None
    if hasattr(lib, "bwnvfp4_fused_verify_plan_prepare_i64"):
        lib.bwnvfp4_fused_verify_plan_prepare_i64.argtypes = [
            i64_p,  # prefix_lens
            ctypes.c_int32,  # bs
            ctypes.c_int32,  # verify_width
            ctypes.c_int32,  # eff_window
            i32_p,  # kv_lens_out
            i32_p,  # kv_indptr_out
            i32_p,  # packed_indptr_out
            i32_p,  # out_max_kv_len
            i64_p,  # out_total_kv_tokens
            i64_p,  # out_packed_total_bytes
        ]
        lib.bwnvfp4_fused_verify_plan_prepare_i64.restype = None
    return lib


def fused_verify_plan_prepare_out(
    prefix_lens: "torch.Tensor",
    bs: int,
    verify_width: int,
    eff_window: int = -1,
    *,
    kv_lens_out: Optional["torch.Tensor"] = None,
    kv_indptr_out: Optional["torch.Tensor"] = None,
    packed_indptr_out: Optional["torch.Tensor"] = None,
) -> Tuple[int, int, int]:
    """Single-call C++20 FlashInfer verify-plan & draft host metadata preparation.

    Computes `kv_lens_out`, `kv_indptr_out`, and `packed_indptr_out` in-place
    directly over pinned CPU `int32`/`int64` tensors and returns
    `(max_kv_len, total_kv_tokens, packed_total_bytes)` with zero allocations
    and zero `.item()` / `.tolist()` calls when native `_C` is loaded.
    """
    if torch is None:
        raise RuntimeError("PyTorch is required for fused_verify_plan_prepare_out")
    if has_native_verify_plan_controller():
        p_cpu = prefix_lens if prefix_lens.device.type == "cpu" else prefix_lens.to(device="cpu")
        if p_cpu.dtype not in (torch.int32, torch.int64):
            p_cpu = p_cpu.to(dtype=torch.int64)
        max_kv, total_kv, packed_total = (
            torch.ops.blackwell_turbo.fused_verify_plan_prepare_out(
                p_cpu,
                int(bs),
                int(verify_width),
                int(eff_window),
                kv_lens_out,
                kv_indptr_out,
                packed_indptr_out,
            )
        )
        return int(max_kv), int(total_kv), int(packed_total)

    p_cpu = prefix_lens if prefix_lens.device.type == "cpu" else prefix_lens.to(device="cpu")
    kv_lens, kv_indptr, packed_indptr, max_kv, total_kv, packed_total = (
        fused_verify_plan_prepare_ref_py(
            p_cpu[: int(bs)].tolist(),
            int(bs),
            int(verify_width),
            int(eff_window),
            need_kv_indptr=(kv_indptr_out is not None),
            need_packed_indptr=(packed_indptr_out is not None),
        )
    )
    if kv_lens_out is not None and int(bs) > 0:
        kv_lens_out[: int(bs)].copy_(torch.tensor(kv_lens, dtype=torch.int32))
    if kv_indptr_out is not None and kv_indptr is not None:
        kv_indptr_out[: int(bs) + 1].copy_(torch.tensor(kv_indptr, dtype=torch.int32))
    if packed_indptr_out is not None and packed_indptr is not None:
        packed_indptr_out[: int(bs) + 1].copy_(
            torch.tensor(packed_indptr, dtype=torch.int32)
        )
    return int(max_kv), int(total_kv), int(packed_total)


def fused_spec_step_prepare_out(
    pinned_tokens: "torch.Tensor",
    pinned_lens: "torch.Tensor",
    prefix_lens: Optional["torch.Tensor"],
    max_kv_len: int,
    bs: int,
    K: int,
    swa_window: int,
    *,
    qo_indptr: "torch.Tensor",
    kv_indptr: "torch.Tensor",
    swa_kv_indptr: "torch.Tensor",
    positions: "torch.Tensor",
    active_tokens_out: Optional["torch.Tensor"] = None,
    adaptive_k: bool = True,
    lens_include_draft: bool = False,
    max_token_budget: int = DEFAULT_SPEC_TOKEN_BUDGET,
) -> Tuple[int, int, int, int]:
    """Zero-allocation C++20 speculative step preparation into pre-allocated pinned buffers.

    Returns `(effective_k, k_bucket_id, total_qo_tokens, total_kv_tokens)`.
    """
    if torch is None:
        raise RuntimeError("PyTorch is required for fused_spec_step_prepare_out")

    if has_native_step_controller():
        eff_k, bucket_id, total_qo, total_kv = (
            torch.ops.blackwell_turbo.fused_spec_step_prepare_out(
                pinned_tokens,
                pinned_lens,
                prefix_lens,
                int(max_kv_len),
                int(bs),
                int(K),
                int(swa_window),
                qo_indptr,
                kv_indptr,
                swa_kv_indptr,
                positions,
                active_tokens_out,
                bool(adaptive_k),
                bool(lens_include_draft),
                int(max_token_budget),
            )
        )
        return int(eff_k), int(bucket_id), int(total_qo), int(total_kv)

    # Exact fallback when native extension is not loaded.
    lens_list = pinned_lens[:bs].tolist()
    pref_list = prefix_lens[:bs].tolist() if prefix_lens is not None else None
    tok_stride = int(pinned_tokens.shape[1]) if pinned_tokens.ndim >= 2 else int(K)
    tok_list = (
        pinned_tokens.reshape(-1).tolist()
        if active_tokens_out is not None and pinned_tokens.numel() > 0
        else None
    )
    qo, kv, swa, pos, act_toks, eff_k, bucket_id = fused_spec_step_prepare_ref_py(
        tok_list,
        lens_list,
        pref_list,
        int(max_kv_len),
        int(bs),
        int(K),
        int(swa_window),
        token_stride=tok_stride,
        adaptive_k=adaptive_k,
        lens_include_draft=lens_include_draft,
        max_token_budget=max_token_budget,
    )
    qo_indptr[: bs + 1].copy_(torch.tensor(qo, dtype=torch.int32))
    kv_indptr[: bs + 1].copy_(torch.tensor(kv, dtype=torch.int32))
    swa_kv_indptr[: bs + 1].copy_(torch.tensor(swa, dtype=torch.int32))
    positions[: bs * eff_k].copy_(torch.tensor(pos, dtype=torch.int32))
    if active_tokens_out is not None and act_toks is not None:
        active_tokens_out[: bs * eff_k].copy_(torch.tensor(act_toks, dtype=torch.int32))
    return eff_k, bucket_id, qo[-1], kv[-1]


def fused_spec_step_prepare(
    pinned_tokens: "torch.Tensor",
    pinned_lens: "torch.Tensor",
    prefix_lens: Optional["torch.Tensor"],
    max_kv_len: int,
    bs: int,
    K: int,
    swa_window: int,
    *,
    adaptive_k: bool = True,
    lens_include_draft: bool = False,
    max_token_budget: int = DEFAULT_SPEC_TOKEN_BUDGET,
) -> SpecStepMetadata:
    """Allocating convenience wrapper over `fused_spec_step_prepare`."""
    if torch is None:
        raise RuntimeError("PyTorch is required for fused_spec_step_prepare")
    if has_native_step_controller():
        qo, kv, swa, pos, eff_k, bucket_id = (
            torch.ops.blackwell_turbo.fused_spec_step_prepare(
                pinned_tokens,
                pinned_lens,
                prefix_lens,
                int(max_kv_len),
                int(bs),
                int(K),
                int(swa_window),
                bool(adaptive_k),
                bool(lens_include_draft),
                int(max_token_budget),
            )
        )
        return SpecStepMetadata(
            qo_indptr=qo,
            kv_indptr=kv,
            swa_kv_indptr=swa,
            positions=pos,
            effective_k=int(eff_k),
            k_bucket_id=int(bucket_id),
            total_qo_tokens=int(qo[-1]),
            total_kv_tokens=int(kv[-1]),
        )

    eff_k = select_dynamic_spec_k(
        int(bs), int(K), adaptive_k=adaptive_k, max_token_budget=max_token_budget
    )
    qo = torch.empty((bs + 1,), dtype=torch.int32)
    kv = torch.empty((bs + 1,), dtype=torch.int32)
    swa = torch.empty((bs + 1,), dtype=torch.int32)
    pos = torch.empty((bs * eff_k,), dtype=torch.int32)
    eff_k, bucket_id, total_qo, total_kv = fused_spec_step_prepare_out(
        pinned_tokens,
        pinned_lens,
        prefix_lens,
        max_kv_len,
        bs,
        K,
        swa_window,
        qo_indptr=qo,
        kv_indptr=kv,
        swa_kv_indptr=swa,
        positions=pos,
        adaptive_k=adaptive_k,
        lens_include_draft=lens_include_draft,
        max_token_budget=max_token_budget,
    )
    return SpecStepMetadata(
        qo_indptr=qo,
        kv_indptr=kv,
        swa_kv_indptr=swa,
        positions=pos,
        effective_k=eff_k,
        k_bucket_id=bucket_id,
        total_qo_tokens=total_qo,
        total_kv_tokens=total_kv,
    )


class PinnedSpecStepController:
    """Reusable zero-allocation pinned-buffer step controller for hot decode loops."""

    def __init__(
        self,
        max_bs: int = 64,
        max_k: int = 64,
        *,
        pin_memory: bool = True,
        max_token_budget: int = DEFAULT_SPEC_TOKEN_BUDGET,
    ) -> None:
        if torch is None:
            raise RuntimeError("PyTorch is required for PinnedSpecStepController")
        use_pin = bool(pin_memory and torch.cuda.is_available())
        self.max_bs = int(max_bs)
        self.max_k = int(max_k)
        self.max_token_budget = int(max_token_budget)
        self.qo_indptr = torch.empty((self.max_bs + 1,), dtype=torch.int32, pin_memory=use_pin)
        self.kv_indptr = torch.empty((self.max_bs + 1,), dtype=torch.int32, pin_memory=use_pin)
        self.swa_kv_indptr = torch.empty((self.max_bs + 1,), dtype=torch.int32, pin_memory=use_pin)
        self.positions = torch.empty(
            (self.max_bs * self.max_k,), dtype=torch.int32, pin_memory=use_pin
        )
        self.active_tokens = torch.empty(
            (self.max_bs * self.max_k,), dtype=torch.int32, pin_memory=use_pin
        )
        self.kv_lens = torch.empty((self.max_bs,), dtype=torch.int32, pin_memory=use_pin)
        self.packed_indptr = torch.empty(
            (self.max_bs + 1,), dtype=torch.int32, pin_memory=use_pin
        )
        self.verify_host_seq_lens = torch.empty(
            (self.max_bs,), dtype=torch.int32, pin_memory=use_pin
        )
        self.draft_host_seq_lens = torch.empty(
            (self.max_bs,), dtype=torch.int32, pin_memory=use_pin
        )
        self.primary_prefix_lens = torch.empty(
            (self.max_bs,), dtype=torch.int32, pin_memory=use_pin
        )

    def prepare_verify_plan(
        self,
        prefix_lens: "torch.Tensor",
        bs: int,
        verify_width: int,
        *,
        eff_window: int = -1,
        need_kv_indptr: bool = True,
        need_packed_indptr: bool = False,
        kv_lens_out: Optional["torch.Tensor"] = None,
        kv_indptr_out: Optional["torch.Tensor"] = None,
        packed_indptr_out: Optional["torch.Tensor"] = None,
    ) -> Tuple[int, int, int]:
        """Zero-allocation C++20 verify-plan host metadata prep over pinned buffers."""
        if int(bs) > self.max_bs:
            raise ValueError(f"bs={bs} exceeds controller max_bs={self.max_bs}")
        kvl = self.kv_lens if kv_lens_out is None else kv_lens_out
        kvi = (
            (self.kv_indptr if kv_indptr_out is None else kv_indptr_out)
            if need_kv_indptr
            else None
        )
        pki = (
            (self.packed_indptr if packed_indptr_out is None else packed_indptr_out)
            if need_packed_indptr
            else None
        )
        return fused_verify_plan_prepare_out(
            prefix_lens,
            int(bs),
            int(verify_width),
            int(eff_window),
            kv_lens_out=kvl,
            kv_indptr_out=kvi,
            packed_indptr_out=pki,
        )

    def prepare(
        self,
        pinned_tokens: "torch.Tensor",
        pinned_lens: "torch.Tensor",
        prefix_lens: Optional["torch.Tensor"],
        max_kv_len: int,
        bs: int,
        K: int,
        swa_window: int,
        *,
        copy_active_tokens: bool = False,
        adaptive_k: bool = True,
        lens_include_draft: bool = False,
    ) -> SpecStepMetadata:
        if bs > self.max_bs:
            raise ValueError(f"bs={bs} exceeds controller max_bs={self.max_bs}")
        eff_k, bucket_id, total_qo, total_kv = fused_spec_step_prepare_out(
            pinned_tokens,
            pinned_lens,
            prefix_lens,
            max_kv_len,
            bs,
            K,
            swa_window,
            qo_indptr=self.qo_indptr,
            kv_indptr=self.kv_indptr,
            swa_kv_indptr=self.swa_kv_indptr,
            positions=self.positions,
            active_tokens_out=(self.active_tokens if copy_active_tokens else None),
            adaptive_k=adaptive_k,
            lens_include_draft=lens_include_draft,
            max_token_budget=self.max_token_budget,
        )
        return SpecStepMetadata(
            qo_indptr=self.qo_indptr[: bs + 1],
            kv_indptr=self.kv_indptr[: bs + 1],
            swa_kv_indptr=self.swa_kv_indptr[: bs + 1],
            positions=self.positions[:total_qo],
            effective_k=eff_k,
            k_bucket_id=bucket_id,
            total_qo_tokens=total_qo,
            total_kv_tokens=total_kv,
        )
