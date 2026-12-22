"""Stage-0 zero-cost per-request suffix / prompt-lookup matcher for Muse-Glimmer-1.5.

Maintains a lightweight 3-gram-indexed token history per active request (covering the
full prompt up to `max_prompt_index_tokens` plus all generated output tokens, including
in-flight overlap tokens) to find the longest exact suffix match in sub-microsecond
time via the bare-metal C++20 engine (`torch.ops.blackwell_nvfp4.suffix_store_*` or
C-ABI shared library) with automatic pure-Python fallback.

Zero-copy tensor fast paths (`seed_prompt_tensor` and `sync_and_match_tensors`) allow
callers such as `MuseHybridSpecController` to pass already-allocated pinned CPU
tensors directly to C++ and write matched continuations straight into pinned host
buffers ready for `non_blocking=True` H2D copy without any `.tolist()` round-trip.

Three-tier adaptive dispatch state per request:
  - Tier C (K=128 mega-match): bs==1, stage0_streak >= 1, match_len >= 5, cont >= 80
  - Tier A (K=64 pure causal, skip DFlash-2): streak-gated or ml >= 10 & cont >= 48
  - Tier B (V=32/64 Hybrid Branch-0 graft alongside DFlash-2 tree): match_len >= 3
  - Stage 1 (V=32/64 pure DFlash-2 CandidateSelector tree): no suffix match
"""

from __future__ import annotations

import array
import ctypes
import os
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# 21 bits per token supports vocab up to 2,097,151 (63-bit packed 3-gram key).
_SHIFT1 = 21
_SHIFT2 = 42
_TOKEN_MASK = (1 << 21) - 1
_MAX_POS_PER_3GRAM = 16
_MAX_BACK_MATCH = 64

_I64_ARRAY_CODE = "q" if array.array("q").itemsize == 8 else "l"
_C_I64 = ctypes.c_int64
_C_I32 = ctypes.c_int32
_C_I64_P = ctypes.POINTER(ctypes.c_int64)
_C_I32_P = ctypes.POINTER(ctypes.c_int32)
_CTYPES_ARRAY = ctypes.Array
_CTYPES_PTR = ctypes._Pointer

MODE_NONE = 0
MODE_STAGE0_LINEAR = 1
MODE_TIER_B_GRAFT = 2
MODE_STAGE1_TREE = 3


def mode_to_id(mode: Optional[str]) -> int:
    if not mode or mode in ("none", "prefill"):
        return MODE_NONE
    if mode in ("tier_a", "tier_c", "tier_d", "tier_e", "stage0_linear"):
        return MODE_STAGE0_LINEAR
    if mode in ("tier_b", "tier_b_graft"):
        return MODE_TIER_B_GRAFT
    return MODE_STAGE1_TREE


def _pack3(a: int, b: int, c: int) -> int:
    return ((a & _TOKEN_MASK) << _SHIFT2) | ((b & _TOKEN_MASK) << _SHIFT1) | (c & _TOKEN_MASK)


def _is_torch_tensor(obj: Any) -> bool:
    return hasattr(obj, "data_ptr") and hasattr(obj, "numel") and hasattr(obj, "dtype")


def _canonical_rid(rid: Any) -> Tuple[str, Any]:
    """Separate bool, int, str, and arbitrary request ID namespaces cleanly."""
    if isinstance(rid, bool):
        return ("bool", rid)
    if isinstance(rid, int):
        return ("int", int(rid))
    if isinstance(rid, str):
        return ("str", rid)
    return (type(rid).__qualname__, rid)


@dataclass
class RequestSuffixState:
    req_key: int = 0
    tokens: List[int] = field(default_factory=list)
    gram3: Dict[int, List[int]] = field(default_factory=dict)
    shadow_arenas: List[Tuple[List[int], Dict[int, List[int]]]] = field(
        default_factory=list
    )
    prompt_seeded: bool = False
    synced_output_len: int = 0
    stage0_cooldown: int = 0
    stage0_streak: int = 0

    def append_tokens(self, new_tokens: Sequence[int]) -> None:
        if not new_tokens:
            return
        toks = self.tokens
        g3 = self.gram3
        start = len(toks)
        toks.extend(int(t) for t in new_tokens)
        end = len(toks)
        # Index every 3-gram ending at position p in [max(2, start), end - 1].
        p0 = 2 if start < 2 else start
        for p in range(p0, end):
            key = _pack3(toks[p - 2], toks[p - 1], toks[p])
            lst = g3.get(key)
            if lst is None:
                g3[key] = [p]
            else:
                if len(lst) >= _MAX_POS_PER_3GRAM:
                    del lst[0]
                lst.append(p)

    def add_shadow_tokens(self, shadow_tokens: Sequence[int], max_cap: int) -> None:
        seg: List[int] = []

        def _commit(chunk: List[int]) -> None:
            if len(chunk) < 3 or len(self.shadow_arenas) >= 8:
                return
            if max_cap > 0 and len(chunk) > max_cap:
                chunk = chunk[-max_cap:]
            framed = [-1] + chunk + [-1]
            g3: Dict[int, List[int]] = {}
            for p in range(3, len(framed) - 1):
                key = _pack3(framed[p - 2], framed[p - 1], framed[p])
                lst = g3.get(key)
                if lst is None:
                    g3[key] = [p]
                else:
                    if len(lst) >= _MAX_POS_PER_3GRAM:
                        del lst[0]
                    lst.append(p)
            self.shadow_arenas.append((framed, g3))

        for t in shadow_tokens:
            ti = int(t)
            if ti < 0:
                _commit(seg)
                seg = []
            else:
                seg.append(ti)
        _commit(seg)


@dataclass
class _NativeReqMeta:
    req_key: int
    prompt_seeded: bool = False
    synced_output_len: int = 0


def _try_get_torch_ops() -> Optional[Any]:
    try:
        import torch  # type: ignore
    except Exception:
        return None
    ns = getattr(torch.ops, "blackwell_nvfp4", None)
    if ns is not None and hasattr(ns, "suffix_store_create"):
        return torch
    try:
        import blackwell_nvfp4  # type: ignore  # noqa: F401
    except Exception:
        return None
    ns = getattr(torch.ops, "blackwell_nvfp4", None)
    if ns is not None and hasattr(ns, "suffix_store_create"):
        return torch
    return None


def _candidate_ctypes_paths(lib_path: Optional[str]) -> List[Path]:
    paths: List[Path] = []
    if lib_path:
        paths.append(Path(lib_path))
    env_path = os.environ.get("BLACKWELL_NVFP4_SUFFIX_LIB")
    if env_path:
        paths.append(Path(env_path))
    here = Path(__file__).resolve().parent
    repo_root = here.parent.parent
    for base in (here, repo_root / "build", repo_root / "csrc" / "cpu"):
        for fname in ("libsuffix_matcher.so", "libsuffix_matcher.dylib"):
            p = base / fname
            if p not in paths:
                paths.append(p)
    return paths


def _try_load_ctypes_lib(lib_path: Optional[str]) -> Optional[ctypes.CDLL]:
    for cand in _candidate_ctypes_paths(lib_path):
        if not cand.is_file():
            continue
        try:
            lib = ctypes.CDLL(str(cand))
            _configure_ctypes_signatures(lib)
            return lib
        except OSError:
            continue
    return None


def _configure_ctypes_signatures(lib: ctypes.CDLL) -> None:
    c_i64 = ctypes.c_int64
    c_i32 = ctypes.c_int32
    c_i64_p = ctypes.POINTER(c_i64)
    c_i32_p = ctypes.POINTER(c_i32)

    lib.bwnvfp4_suffix_store_create.argtypes = [c_i64, c_i64]
    lib.bwnvfp4_suffix_store_create.restype = c_i64

    lib.bwnvfp4_suffix_store_destroy.argtypes = [c_i64]
    lib.bwnvfp4_suffix_store_destroy.restype = None

    lib.bwnvfp4_suffix_store_clear.argtypes = [c_i64]
    lib.bwnvfp4_suffix_store_clear.restype = None

    lib.bwnvfp4_suffix_store_erase.argtypes = [c_i64, c_i64]
    lib.bwnvfp4_suffix_store_erase.restype = None

    lib.bwnvfp4_suffix_store_seed_i64.argtypes = [c_i64, c_i64, c_i64_p, c_i64]
    lib.bwnvfp4_suffix_store_seed_i64.restype = None

    lib.bwnvfp4_suffix_store_seed_i32.argtypes = [c_i64, c_i64, c_i32_p, c_i64]
    lib.bwnvfp4_suffix_store_seed_i32.restype = None

    if hasattr(lib, "bwnvfp4_suffix_store_seed_shadow_i64"):
        lib.bwnvfp4_suffix_store_seed_shadow_i64.argtypes = [c_i64, c_i64, c_i64_p, c_i64]
        lib.bwnvfp4_suffix_store_seed_shadow_i64.restype = None
    if hasattr(lib, "bwnvfp4_suffix_store_seed_shadow_i32"):
        lib.bwnvfp4_suffix_store_seed_shadow_i32.argtypes = [c_i64, c_i64, c_i32_p, c_i64]
        lib.bwnvfp4_suffix_store_seed_shadow_i32.restype = None
    if hasattr(lib, "bwnvfp4_suffix_store_configure_markers"):
        lib.bwnvfp4_suffix_store_configure_markers.argtypes = [
            c_i64,
            c_i64_p,
            c_i64,
            c_i32_p,
            c_i64,
            c_i64_p,
            c_i64,
            c_i32_p,
            c_i64,
            c_i64_p,
            c_i64,
            c_i64_p,
            c_i64,
        ]
        lib.bwnvfp4_suffix_store_configure_markers.restype = None
    if hasattr(lib, "bwnvfp4_suffix_store_shadow_count"):
        lib.bwnvfp4_suffix_store_shadow_count.argtypes = [c_i64, c_i64]
        lib.bwnvfp4_suffix_store_shadow_count.restype = c_i64

    lib.bwnvfp4_suffix_store_append_i64.argtypes = [c_i64, c_i64, c_i64_p, c_i64]
    lib.bwnvfp4_suffix_store_append_i64.restype = None

    lib.bwnvfp4_suffix_store_append_i32.argtypes = [c_i64, c_i64, c_i32_p, c_i64]
    lib.bwnvfp4_suffix_store_append_i32.restype = None

    lib.bwnvfp4_suffix_store_record_outcome.argtypes = [
        c_i64,
        c_i64,
        c_i32,
        c_i32,
        c_i32,
    ]
    lib.bwnvfp4_suffix_store_record_outcome.restype = None

    lib.bwnvfp4_suffix_store_match_batch.argtypes = [
        c_i64,
        c_i64,
        c_i64_p,
        c_i64_p,
        c_i32,
        c_i32,
        c_i64_p,
        c_i32_p,
    ]
    lib.bwnvfp4_suffix_store_match_batch.restype = None

    lib.bwnvfp4_suffix_store_sync_and_match_batch.argtypes = [
        c_i64,
        c_i64,
        c_i64_p,
        c_i64_p,
        c_i64,
        c_i32_p,
        c_i32_p,
        c_i32_p,
        c_i64_p,
        c_i32,
        c_i32,
        c_i64_p,
        c_i32_p,
    ]
    lib.bwnvfp4_suffix_store_sync_and_match_batch.restype = None

    lib.bwnvfp4_suffix_store_active_requests.argtypes = [c_i64]
    lib.bwnvfp4_suffix_store_active_requests.restype = c_i64

    lib.bwnvfp4_suffix_store_request_len.argtypes = [c_i64, c_i64]
    lib.bwnvfp4_suffix_store_request_len.restype = c_i64


def _buffer_ptr_i64(buf: Any) -> Tuple[Any, Any]:
    """Return `(POINTER(c_int64) compatible arg, keepalive_ref)` with zero extra casts."""
    if buf is None:
        return None, None
    if isinstance(buf, _CTYPES_ARRAY):
        if buf._type_ is _C_I64:
            return buf, None
        return ctypes.cast(buf, _C_I64_P), buf
    if isinstance(buf, _CTYPES_PTR):
        return buf, None
    data_ptr = getattr(buf, "data_ptr", None)
    if data_ptr is not None:
        t = buf
        if t.device.type != "cpu" or t.element_size() != 8 or not t.is_contiguous():
            t = t.detach().to("cpu").long().contiguous()
        if t.numel() == 0:
            return None, t
        return ctypes.cast(t.data_ptr(), _C_I64_P), t
    if isinstance(buf, array.array) and buf.itemsize == 8:
        addr, _ = buf.buffer_info()
        return ctypes.cast(addr, _C_I64_P), buf
    arr = array.array(_I64_ARRAY_CODE, (int(x) for x in buf))
    if len(arr) == 0:
        return None, arr
    addr, _ = arr.buffer_info()
    return ctypes.cast(addr, _C_I64_P), arr


def _buffer_ptr_i32(buf: Any) -> Tuple[Any, Any]:
    """Return `(POINTER(c_int32) compatible arg, keepalive_ref)` with zero extra casts."""
    if buf is None:
        return None, None
    if isinstance(buf, _CTYPES_ARRAY):
        if buf._type_ is _C_I32:
            return buf, None
        return ctypes.cast(buf, _C_I32_P), buf
    if isinstance(buf, _CTYPES_PTR):
        return buf, None
    data_ptr = getattr(buf, "data_ptr", None)
    if data_ptr is not None:
        t = buf
        if t.device.type != "cpu" or t.element_size() != 4 or not t.is_contiguous():
            t = t.detach().to("cpu").int().contiguous()
        if t.numel() == 0:
            return None, t
        return ctypes.cast(t.data_ptr(), _C_I32_P), t
    if isinstance(buf, array.array) and buf.itemsize == 4:
        addr, _ = buf.buffer_info()
        return ctypes.cast(addr, _C_I32_P), buf
    arr = array.array("i", (int(x) for x in buf))
    if len(arr) == 0:
        return None, arr
    addr, _ = arr.buffer_info()
    return ctypes.cast(addr, _C_I32_P), arr


class _TorchSuffixBackend:
    """Delegates suffix operations to `torch.ops.blackwell_nvfp4.suffix_store_*`."""

    name = "torch"

    def __init__(self, torch_mod: Any, max_requests: int, max_prompt_tokens: int) -> None:
        self._torch = torch_mod
        self._ops = torch_mod.ops.blackwell_nvfp4
        self.max_requests = int(max_requests)
        self.max_prompt_tokens = int(max_prompt_tokens)
        self.store_id = int(
            self._ops.suffix_store_create(self.max_requests, self.max_prompt_tokens)
        )
        self._req_keys_buf = torch_mod.zeros((4,), dtype=torch_mod.int64)
        self._out_cont_buf = torch_mod.empty((4, 512), dtype=torch_mod.int64)
        self._out_meta_buf = torch_mod.empty((4, 5), dtype=torch_mod.int32)
        self._empty_prev_2d = torch_mod.empty((4, 0), dtype=torch_mod.int64)

    def close(self) -> None:
        if self.store_id > 0:
            try:
                self._ops.suffix_store_destroy(self.store_id)
            except Exception:
                pass
            self.store_id = 0

    def reset_store(self) -> None:
        old_id = self.store_id
        self.store_id = int(
            self._ops.suffix_store_create(self.max_requests, self.max_prompt_tokens)
        )
        if old_id > 0:
            self._ops.suffix_store_destroy(old_id)

    def erase(self, req_key: int) -> None:
        self._ops.suffix_store_erase(self.store_id, int(req_key))

    def _to_1d_cpu_tensor(self, tokens: Any) -> Any:
        torch = self._torch
        if isinstance(tokens, torch.Tensor):
            t = tokens.detach()
            if t.device.type != "cpu":
                t = t.to("cpu")
            if t.dtype not in (torch.int64, torch.int32):
                t = t.to(torch.int64)
            return t.contiguous().view(-1)
        return torch.tensor(list(tokens), dtype=torch.int64)

    def seed(self, req_key: int, tokens: Any) -> None:
        t = self._to_1d_cpu_tensor(tokens)
        self._ops.suffix_store_seed(self.store_id, int(req_key), t)

    def seed_tensor(self, req_key: int, tokens_cpu: Any) -> None:
        t = self._to_1d_cpu_tensor(tokens_cpu)
        if t.numel() > self.max_prompt_tokens and self.max_prompt_tokens > 0:
            t = t[-self.max_prompt_tokens :].contiguous()
        self._ops.suffix_store_seed(self.store_id, int(req_key), t)

    def seed_shadow(self, req_key: int, tokens: Any) -> None:
        if not hasattr(self._ops, "suffix_store_seed_shadow"):
            return
        t = self._to_1d_cpu_tensor(tokens)
        if t.numel() > 0:
            self._ops.suffix_store_seed_shadow(self.store_id, int(req_key), t)

    def configure_markers(
        self,
        json_open_flat: Sequence[int],
        json_open_lens: Sequence[int],
        divider_flat: Sequence[int],
        divider_lens: Sequence[int],
        newline_ids: Sequence[int],
        newline_pairs_flat: Sequence[int],
    ) -> None:
        if not hasattr(self._ops, "suffix_store_configure_markers"):
            return
        torch = self._torch
        self._ops.suffix_store_configure_markers(
            self.store_id,
            torch.tensor(list(json_open_flat), dtype=torch.int64),
            torch.tensor(list(json_open_lens), dtype=torch.int32),
            torch.tensor(list(divider_flat), dtype=torch.int64),
            torch.tensor(list(divider_lens), dtype=torch.int32),
            torch.tensor(list(newline_ids), dtype=torch.int64),
            torch.tensor(list(newline_pairs_flat), dtype=torch.int64),
        )

    def append(self, req_key: int, tokens: Any) -> None:
        if tokens is None or len(tokens) == 0:
            return
        t = self._to_1d_cpu_tensor(tokens)
        self._ops.suffix_store_append(self.store_id, int(req_key), t)

    def record_outcome(
        self, req_key: int, mode_id: int, match_len: int, accept_len: int
    ) -> None:
        self._ops.suffix_store_record_outcome(
            self.store_id, int(req_key), int(mode_id), int(match_len), int(accept_len)
        )

    def _ensure_out_buffers(self, bs: int, max_draft: int) -> Tuple[Any, Any]:
        torch = self._torch
        need_w = max(1, int(max_draft))
        if self._out_cont_buf.size(0) < bs or self._out_cont_buf.size(1) < need_w:
            self._out_cont_buf = torch.empty(
                (max(bs, self._out_cont_buf.size(0)), max(need_w, self._out_cont_buf.size(1))),
                dtype=torch.int64,
            )
        if self._out_meta_buf.size(0) < bs:
            self._out_meta_buf = torch.empty((bs, 5), dtype=torch.int32)
        out_cont = self._out_cont_buf[:bs, :need_w]
        if not out_cont.is_contiguous():
            out_cont = torch.empty((bs, need_w), dtype=torch.int64)
        out_meta = self._out_meta_buf[:bs]
        return out_cont, out_meta

    def _ensure_req_keys_buf(self, bs: int) -> Any:
        torch = self._torch
        if self._req_keys_buf.size(0) < bs:
            self._req_keys_buf = torch.zeros((bs,), dtype=torch.int64)
        return self._req_keys_buf[:bs]

    def match_batch(
        self,
        req_keys: Sequence[int],
        anchor_ids: Sequence[int],
        max_draft: int,
        min_match: int,
    ) -> Tuple[List[bool], List[int], List[List[int]], List[int], List[int]]:
        torch = self._torch
        bs = len(req_keys)
        if bs == 0:
            return [], [], [], [], []
        out_cont, out_meta = self._ensure_out_buffers(bs, max_draft)
        keys_t = self._ensure_req_keys_buf(bs)
        for i, k in enumerate(req_keys):
            keys_t[i] = int(k)
        anchors_t = torch.tensor(list(anchor_ids), dtype=torch.int64)
        self._ops.suffix_store_match_batch(
            self.store_id,
            keys_t,
            anchors_t,
            int(max_draft),
            int(min_match),
            out_cont,
            out_meta,
        )
        return self._unpack_outputs(bs, out_cont, out_meta)

    def sync_and_match_tensors(
        self,
        bs: int,
        req_keys: Optional[Sequence[int]],
        prev_tokens_cpu: Any,
        prev_lens_cpu: Any,
        prev_mode_ids_cpu: Any,
        prev_match_lens_cpu: Any,
        anchor_ids_cpu: Any,
        max_draft: int,
        min_match: int,
        out_cont_tokens: Any = None,
        out_meta: Any = None,
        req_keys_cpu: Any = None,
    ) -> Tuple[Any, Any]:
        if bs == 0:
            if out_cont_tokens is None or out_meta is None:
                def_cont, def_meta = self._ensure_out_buffers(1, max_draft)
                return (
                    def_cont[:0] if out_cont_tokens is None else out_cont_tokens,
                    def_meta[:0] if out_meta is None else out_meta,
                )
            return out_cont_tokens, out_meta

        # Hot zero-copy path: all preallocated CPU/pinned tensors provided by caller.
        if (
            req_keys_cpu is not None
            and prev_tokens_cpu is not None
            and out_cont_tokens is not None
            and out_meta is not None
        ):
            self._ops.suffix_store_sync_and_match_batch(
                self.store_id,
                req_keys_cpu,
                prev_tokens_cpu,
                prev_lens_cpu,
                prev_mode_ids_cpu,
                prev_match_lens_cpu,
                anchor_ids_cpu,
                max_draft,
                min_match,
                out_cont_tokens,
                out_meta,
            )
            return out_cont_tokens, out_meta

        torch = self._torch
        if out_cont_tokens is None or out_meta is None:
            def_cont, def_meta = self._ensure_out_buffers(bs, max_draft)
            if out_cont_tokens is None:
                out_cont_tokens = def_cont[:bs]
            if out_meta is None:
                out_meta = def_meta[:bs]

        if req_keys_cpu is None:
            keys_t = self._ensure_req_keys_buf(bs)
            assert req_keys is not None
            for i, k in enumerate(req_keys):
                keys_t[i] = int(k)
        else:
            keys_t = req_keys_cpu[:bs]

        if prev_tokens_cpu is None:
            if self._empty_prev_2d.size(0) < bs:
                self._empty_prev_2d = torch.empty((bs, 0), dtype=torch.int64)
            prev_t = self._empty_prev_2d[:bs]
        else:
            prev_t = prev_tokens_cpu

        self._ops.suffix_store_sync_and_match_batch(
            self.store_id,
            keys_t,
            prev_t,
            prev_lens_cpu,
            prev_mode_ids_cpu,
            prev_match_lens_cpu,
            anchor_ids_cpu,
            int(max_draft),
            int(min_match),
            out_cont_tokens,
            out_meta,
        )
        return out_cont_tokens, out_meta

    def sync_and_match_batch(
        self,
        req_keys: Sequence[int],
        prev_tokens_2d: Any,
        prev_lens: Sequence[int],
        prev_mode_ids: Sequence[int],
        prev_match_lens: Sequence[int],
        anchor_ids: Sequence[int],
        max_draft: int,
        min_match: int,
    ) -> Tuple[List[bool], List[int], List[List[int]], List[int], List[int]]:
        torch = self._torch
        bs = len(req_keys)
        if bs == 0:
            return [], [], [], [], []
        out_cont, out_meta = self._ensure_out_buffers(bs, max_draft)
        if prev_tokens_2d is None:
            prev_t = None
        elif isinstance(prev_tokens_2d, torch.Tensor):
            prev_t = prev_tokens_2d.contiguous()
        else:
            prev_t = torch.tensor(prev_tokens_2d, dtype=torch.int64)
        lens_t = (
            prev_lens
            if isinstance(prev_lens, torch.Tensor)
            else torch.tensor(list(prev_lens), dtype=torch.int32)
        )
        modes_t = torch.tensor(list(prev_mode_ids), dtype=torch.int32)
        mls_t = torch.tensor(list(prev_match_lens), dtype=torch.int32)
        anchors_t = (
            anchor_ids
            if isinstance(anchor_ids, torch.Tensor)
            else torch.tensor(list(anchor_ids), dtype=torch.int64)
        )
        out_cont, out_meta = self.sync_and_match_tensors(
            bs,
            req_keys,
            prev_t,
            lens_t,
            modes_t,
            mls_t,
            anchors_t,
            max_draft,
            min_match,
            out_cont_tokens=out_cont,
            out_meta=out_meta,
        )
        return self._unpack_outputs(bs, out_cont, out_meta)

    @staticmethod
    def _unpack_outputs(
        bs: int, out_cont: Any, out_meta: Any
    ) -> Tuple[List[bool], List[int], List[List[int]], List[int], List[int]]:
        meta_list = out_meta[:bs].tolist()
        aligned: List[bool] = []
        match_lens: List[int] = []
        conts: List[List[int]] = []
        cooldowns: List[int] = []
        streaks: List[int] = []
        for i in range(bs):
            al, ml, cl, cd, st = meta_list[i]
            aligned.append(bool(al))
            match_lens.append(int(ml))
            conts.append(out_cont[i, :cl].tolist() if cl > 0 else [])
            cooldowns.append(int(cd))
            streaks.append(int(st))
        return aligned, match_lens, conts, cooldowns, streaks


class _CtypesSuffixBackend:
    """Delegates suffix operations to the compiled C-ABI shared library via ctypes."""

    name = "ctypes"

    def __init__(
        self, lib: ctypes.CDLL, max_requests: int, max_prompt_tokens: int
    ) -> None:
        self._lib = lib
        self.max_requests = int(max_requests)
        self.max_prompt_tokens = int(max_prompt_tokens)
        self.store_id = int(
            lib.bwnvfp4_suffix_store_create(self.max_requests, self.max_prompt_tokens)
        )
        self._sync_match_fn = lib.bwnvfp4_suffix_store_sync_and_match_batch
        self._match_fn = lib.bwnvfp4_suffix_store_match_batch
        self._cap_bs = 4
        self._cap_draft = 512
        self._keys_buf = (ctypes.c_int64 * self._cap_bs)()
        self._anchors_buf = (ctypes.c_int64 * self._cap_bs)()
        self._lens_buf = (ctypes.c_int32 * self._cap_bs)()
        self._modes_buf = (ctypes.c_int32 * self._cap_bs)()
        self._mls_buf = (ctypes.c_int32 * self._cap_bs)()
        self._prev_tokens_buf = (ctypes.c_int64 * (self._cap_bs * self._cap_draft))()
        self._out_cont_buf = (ctypes.c_int64 * (self._cap_bs * self._cap_draft))()
        self._out_meta_buf = (ctypes.c_int32 * (self._cap_bs * 5))()

    def close(self) -> None:
        if self.store_id > 0:
            try:
                self._lib.bwnvfp4_suffix_store_destroy(self.store_id)
            except Exception:
                pass
            self.store_id = 0

    def reset_store(self) -> None:
        self._lib.bwnvfp4_suffix_store_clear(self.store_id)

    def erase(self, req_key: int) -> None:
        self._lib.bwnvfp4_suffix_store_erase(self.store_id, int(req_key))

    @staticmethod
    def _seq_to_c_i64(tokens: Sequence[int]) -> Tuple[Any, int, Any]:
        n = len(tokens)
        if n == 0:
            return None, 0, None
        arr = array.array(_I64_ARRAY_CODE, tokens)
        addr, length = arr.buffer_info()
        return ctypes.cast(addr, ctypes.POINTER(ctypes.c_int64)), length, arr

    def seed(self, req_key: int, tokens: Sequence[int]) -> None:
        if _is_torch_tensor(tokens) or isinstance(tokens, (ctypes.Array, array.array)):
            self.seed_tensor(req_key, tokens)
            return
        ptr, n, _keep = self._seq_to_c_i64(tokens)
        self._lib.bwnvfp4_suffix_store_seed_i64(self.store_id, int(req_key), ptr, n)

    def seed_tensor(self, req_key: int, tokens_cpu: Any) -> None:
        if _is_torch_tensor(tokens_cpu):
            t = tokens_cpu.detach()
            if t.device.type != "cpu":
                t = t.to("cpu")
            t = t.contiguous().view(-1)
            n = int(t.numel())
            if n > self.max_prompt_tokens and self.max_prompt_tokens > 0:
                t = t[-self.max_prompt_tokens :].contiguous()
                n = int(t.numel())
            if n == 0:
                self._lib.bwnvfp4_suffix_store_seed_i64(self.store_id, int(req_key), None, 0)
                return
            if t.element_size() == 4:
                ptr32 = ctypes.cast(t.data_ptr(), ctypes.POINTER(ctypes.c_int32))
                self._lib.bwnvfp4_suffix_store_seed_i32(self.store_id, int(req_key), ptr32, n)
                return
            if t.element_size() != 8:
                t = t.long().contiguous()
            ptr64 = ctypes.cast(t.data_ptr(), ctypes.POINTER(ctypes.c_int64))
            self._lib.bwnvfp4_suffix_store_seed_i64(self.store_id, int(req_key), ptr64, n)
            return
        if isinstance(tokens_cpu, ctypes.Array):
            n = len(tokens_cpu)
            if tokens_cpu._type_ == ctypes.c_int32:
                self._lib.bwnvfp4_suffix_store_seed_i32(
                    self.store_id, int(req_key), tokens_cpu, n
                )
            else:
                ptr64 = ctypes.cast(tokens_cpu, ctypes.POINTER(ctypes.c_int64))
                self._lib.bwnvfp4_suffix_store_seed_i64(
                    self.store_id, int(req_key), ptr64, n
                )
            return
        if isinstance(tokens_cpu, array.array):
            addr, n = tokens_cpu.buffer_info()
            if tokens_cpu.itemsize == 4:
                self._lib.bwnvfp4_suffix_store_seed_i32(
                    self.store_id,
                    int(req_key),
                    ctypes.cast(addr, ctypes.POINTER(ctypes.c_int32)),
                    n,
                )
            else:
                self._lib.bwnvfp4_suffix_store_seed_i64(
                    self.store_id,
                    int(req_key),
                    ctypes.cast(addr, ctypes.POINTER(ctypes.c_int64)),
                    n,
                )
            return
        self.seed(req_key, tokens_cpu)

    def seed_shadow(self, req_key: int, tokens: Any) -> None:
        if not hasattr(self._lib, "bwnvfp4_suffix_store_seed_shadow_i64"):
            return
        if tokens is None or len(tokens) == 0:
            return
        ptr, n, _keep = self._seq_to_c_i64(tokens)
        self._lib.bwnvfp4_suffix_store_seed_shadow_i64(self.store_id, int(req_key), ptr, n)

    def configure_markers(
        self,
        json_open_flat: Sequence[int],
        json_open_lens: Sequence[int],
        divider_flat: Sequence[int],
        divider_lens: Sequence[int],
        newline_ids: Sequence[int],
        newline_pairs_flat: Sequence[int],
    ) -> None:
        if not hasattr(self._lib, "bwnvfp4_suffix_store_configure_markers"):
            return
        j_ptr, j_n, _k1 = self._seq_to_c_i64(json_open_flat)
        jl_ptr, jl_k = _buffer_ptr_i32(list(json_open_lens)) if json_open_lens else (None, None)
        d_ptr, d_n, _k2 = self._seq_to_c_i64(divider_flat)
        dl_ptr, dl_k = _buffer_ptr_i32(list(divider_lens)) if divider_lens else (None, None)
        nl_ptr, nl_n, _k3 = self._seq_to_c_i64(newline_ids)
        np_ptr, np_n, _k4 = self._seq_to_c_i64(newline_pairs_flat)
        self._lib.bwnvfp4_suffix_store_configure_markers(
            self.store_id,
            j_ptr,
            j_n,
            jl_ptr,
            len(json_open_lens),
            d_ptr,
            d_n,
            dl_ptr,
            len(divider_lens),
            nl_ptr,
            nl_n,
            np_ptr,
            np_n // 2,
        )
        if _k1 or jl_k or _k2 or dl_k or _k3 or _k4:
            pass

    def shadow_count(self, req_key: int) -> int:
        if not hasattr(self._lib, "bwnvfp4_suffix_store_shadow_count"):
            return 0
        return int(self._lib.bwnvfp4_suffix_store_shadow_count(self.store_id, int(req_key)))

    def append(self, req_key: int, tokens: Any) -> None:
        if tokens is None:
            return
        if _is_torch_tensor(tokens):
            t = tokens.detach()
            if t.device.type != "cpu":
                t = t.to("cpu")
            t = t.contiguous().view(-1)
            n = int(t.numel())
            if n == 0:
                return
            if t.element_size() == 4:
                ptr32 = ctypes.cast(t.data_ptr(), ctypes.POINTER(ctypes.c_int32))
                self._lib.bwnvfp4_suffix_store_append_i32(
                    self.store_id, int(req_key), ptr32, n
                )
                return
            if t.element_size() != 8:
                t = t.long().contiguous()
            ptr64 = ctypes.cast(t.data_ptr(), ctypes.POINTER(ctypes.c_int64))
            self._lib.bwnvfp4_suffix_store_append_i64(
                self.store_id, int(req_key), ptr64, n
            )
            return
        if len(tokens) == 0:
            return
        ptr, n, _keep = self._seq_to_c_i64(tokens)
        self._lib.bwnvfp4_suffix_store_append_i64(self.store_id, int(req_key), ptr, n)

    def record_outcome(
        self, req_key: int, mode_id: int, match_len: int, accept_len: int
    ) -> None:
        self._lib.bwnvfp4_suffix_store_record_outcome(
            self.store_id, int(req_key), int(mode_id), int(match_len), int(accept_len)
        )

    def _ensure_buffers(self, bs: int, max_draft: int) -> None:
        need_w = max(1, int(max_draft))
        if bs > self._cap_bs or need_w > self._cap_draft:
            self._cap_bs = max(bs, self._cap_bs)
            self._cap_draft = max(need_w, self._cap_draft)
            self._keys_buf = (ctypes.c_int64 * self._cap_bs)()
            self._anchors_buf = (ctypes.c_int64 * self._cap_bs)()
            self._lens_buf = (ctypes.c_int32 * self._cap_bs)()
            self._modes_buf = (ctypes.c_int32 * self._cap_bs)()
            self._mls_buf = (ctypes.c_int32 * self._cap_bs)()
            self._prev_tokens_buf = (ctypes.c_int64 * (self._cap_bs * self._cap_draft))()
            self._out_cont_buf = (ctypes.c_int64 * (self._cap_bs * self._cap_draft))()
            self._out_meta_buf = (ctypes.c_int32 * (self._cap_bs * 5))()

    def match_batch(
        self,
        req_keys: Sequence[int],
        anchor_ids: Sequence[int],
        max_draft: int,
        min_match: int,
    ) -> Tuple[List[bool], List[int], List[List[int]], List[int], List[int]]:
        bs = len(req_keys)
        if bs == 0:
            return [], [], [], [], []
        self._ensure_buffers(bs, max_draft)
        for i in range(bs):
            self._keys_buf[i] = int(req_keys[i])
            self._anchors_buf[i] = int(anchor_ids[i])
        out_ptr = self._out_cont_buf if max_draft > 0 else None
        self._lib.bwnvfp4_suffix_store_match_batch(
            self.store_id,
            bs,
            self._keys_buf,
            self._anchors_buf,
            int(max_draft),
            int(min_match),
            out_ptr,
            self._out_meta_buf,
        )
        return self._unpack_outputs(bs, max_draft)

    def sync_and_match_tensors(
        self,
        bs: int,
        req_keys: Optional[Sequence[int]],
        prev_tokens_cpu: Any,
        prev_lens_cpu: Any,
        prev_mode_ids_cpu: Any,
        prev_match_lens_cpu: Any,
        anchor_ids_cpu: Any,
        max_draft: int,
        min_match: int,
        out_cont_tokens: Any = None,
        out_meta: Any = None,
        req_keys_cpu: Any = None,
        prev_tokens_stride: Optional[int] = None,
    ) -> Tuple[Any, Any]:
        if bs == 0:
            return (
                self._out_cont_buf if out_cont_tokens is None else out_cont_tokens,
                self._out_meta_buf if out_meta is None else out_meta,
            )

        # Hot zero-copy fast path when caller supplies preallocated ctypes arrays directly.
        if (
            req_keys_cpu is not None
            and prev_tokens_stride is not None
            and out_cont_tokens is not None
            and out_meta is not None
            and isinstance(req_keys_cpu, _CTYPES_ARRAY)
            and isinstance(out_cont_tokens, _CTYPES_ARRAY)
            and isinstance(out_meta, _CTYPES_ARRAY)
            and isinstance(prev_lens_cpu, _CTYPES_ARRAY)
            and isinstance(prev_mode_ids_cpu, _CTYPES_ARRAY)
            and isinstance(prev_match_lens_cpu, _CTYPES_ARRAY)
            and isinstance(anchor_ids_cpu, _CTYPES_ARRAY)
            and (prev_tokens_cpu is None or isinstance(prev_tokens_cpu, _CTYPES_ARRAY))
        ):
            self._sync_match_fn(
                self.store_id,
                bs,
                req_keys_cpu,
                prev_tokens_cpu if prev_tokens_stride > 0 else None,
                prev_tokens_stride,
                prev_lens_cpu,
                prev_mode_ids_cpu,
                prev_match_lens_cpu,
                anchor_ids_cpu,
                max_draft,
                min_match,
                out_cont_tokens if max_draft > 0 else None,
                out_meta,
            )
            return out_cont_tokens, out_meta

        if out_cont_tokens is None or out_meta is None:
            self._ensure_buffers(bs, max_draft)
            if out_cont_tokens is None:
                out_cont_tokens = self._out_cont_buf
            if out_meta is None:
                out_meta = self._out_meta_buf

        if req_keys_cpu is None:
            if bs > self._cap_bs:
                self._ensure_buffers(bs, max_draft)
            assert req_keys is not None
            for i in range(bs):
                self._keys_buf[i] = req_keys[i]
            keys_ptr, k_keep = self._keys_buf, None
        else:
            keys_ptr, k_keep = _buffer_ptr_i64(req_keys_cpu)

        if prev_tokens_cpu is None:
            stride = 0
            prev_ptr, p_keep = None, None
        elif prev_tokens_stride is not None:
            stride = prev_tokens_stride
            prev_ptr, p_keep = _buffer_ptr_i64(prev_tokens_cpu) if stride > 0 else (None, None)
        elif hasattr(prev_tokens_cpu, "shape"):
            stride = (
                int(prev_tokens_cpu.shape[1])
                if prev_tokens_cpu.ndim >= 2
                else int(prev_tokens_cpu.numel() // bs)
            )
            prev_ptr, p_keep = _buffer_ptr_i64(prev_tokens_cpu) if stride > 0 else (None, None)
        else:
            stride = len(prev_tokens_cpu) // bs if hasattr(prev_tokens_cpu, "__len__") else 0
            prev_ptr, p_keep = _buffer_ptr_i64(prev_tokens_cpu) if stride > 0 else (None, None)

        lens_ptr, l_keep = _buffer_ptr_i32(prev_lens_cpu)
        modes_ptr, md_keep = _buffer_ptr_i32(prev_mode_ids_cpu)
        mls_ptr, ml_keep = _buffer_ptr_i32(prev_match_lens_cpu)
        anc_ptr, a_keep = _buffer_ptr_i64(anchor_ids_cpu)
        out_cont_ptr, oc_keep = (
            _buffer_ptr_i64(out_cont_tokens) if max_draft > 0 else (None, None)
        )
        out_meta_ptr, om_keep = _buffer_ptr_i32(out_meta)

        self._sync_match_fn(
            self.store_id,
            bs,
            keys_ptr,
            prev_ptr,
            stride,
            lens_ptr,
            modes_ptr,
            mls_ptr,
            anc_ptr,
            max_draft,
            min_match,
            out_cont_ptr,
            out_meta_ptr,
        )
        # Keep any temporary backing references alive across the C call.
        if k_keep or p_keep or l_keep or md_keep or ml_keep or a_keep or oc_keep or om_keep:
            pass
        return out_cont_tokens, out_meta

    def sync_and_match_batch(
        self,
        req_keys: Sequence[int],
        prev_tokens_rows: Optional[Sequence[Sequence[int]]],
        prev_lens: Sequence[int],
        prev_mode_ids: Sequence[int],
        prev_match_lens: Sequence[int],
        anchor_ids: Sequence[int],
        max_draft: int,
        min_match: int,
    ) -> Tuple[List[bool], List[int], List[List[int]], List[int], List[int]]:
        bs = len(req_keys)
        if bs == 0:
            return [], [], [], [], []
        stride = 0
        if prev_tokens_rows is not None:
            stride = max((len(r) for r in prev_tokens_rows), default=0)
        self._ensure_buffers(bs, max(max_draft, stride))
        for i in range(bs):
            self._keys_buf[i] = int(req_keys[i])
            self._lens_buf[i] = int(prev_lens[i])
            self._modes_buf[i] = int(prev_mode_ids[i])
            self._mls_buf[i] = int(prev_match_lens[i])
            self._anchors_buf[i] = int(anchor_ids[i])

        prev_ptr = None
        if prev_tokens_rows is not None and stride > 0:
            prev_buf = self._prev_tokens_buf
            for i, row in enumerate(prev_tokens_rows):
                n_row = len(row)
                if n_row > 0:
                    base = i * stride
                    prev_buf[base : base + n_row] = row
            prev_ptr = prev_buf

        out_ptr = self._out_cont_buf if max_draft > 0 else None
        self._lib.bwnvfp4_suffix_store_sync_and_match_batch(
            self.store_id,
            bs,
            self._keys_buf,
            prev_ptr,
            stride,
            self._lens_buf,
            self._modes_buf,
            self._mls_buf,
            self._anchors_buf,
            int(max_draft),
            int(min_match),
            out_ptr,
            self._out_meta_buf,
        )
        return self._unpack_outputs(bs, max_draft)

    def _unpack_outputs(
        self, bs: int, max_draft: int
    ) -> Tuple[List[bool], List[int], List[List[int]], List[int], List[int]]:
        aligned: List[bool] = []
        match_lens: List[int] = []
        conts: List[List[int]] = []
        cooldowns: List[int] = []
        streaks: List[int] = []
        stride = max(0, int(max_draft))
        meta = self._out_meta_buf
        cont = self._out_cont_buf
        for i in range(bs):
            m0 = i * 5
            al = bool(meta[m0])
            ml = int(meta[m0 + 1])
            cl = int(meta[m0 + 2])
            cd = int(meta[m0 + 3])
            st = int(meta[m0 + 4])
            aligned.append(al)
            match_lens.append(ml)
            if cl > 0 and stride > 0:
                base = i * stride
                conts.append(cont[base : base + cl])
            else:
                conts.append([])
            cooldowns.append(cd)
            streaks.append(st)
        return aligned, match_lens, conts, cooldowns, streaks


class MuseSuffixLookup:
    """Bounded LRU store of per-request suffix matchers.

    Automatically delegates to `torch.ops.blackwell_nvfp4.suffix_store_*` or the
    compiled C-ABI shared library (`ctypes`) when available, with a bit-identical
    pure-Python fallback.
    """

    def __init__(
        self,
        *,
        max_requests: int = 256,
        max_prompt_index_tokens: int = 262144,
        backend: str = "auto",
        lib_path: Optional[str] = None,
    ) -> None:
        self.max_requests = max(1, int(max_requests))
        self.max_prompt_index_tokens = max(0, int(max_prompt_index_tokens))
        self._lock = threading.RLock()
        self._states: "OrderedDict[Tuple[str, Any], RequestSuffixState]" = OrderedDict()
        self._py_key_to_state: Dict[int, RequestSuffixState] = {}
        self._native_reqs: "OrderedDict[Tuple[str, Any], _NativeReqMeta]" = OrderedDict()
        self._next_req_key: int = 1
        self._native: Optional[Any] = None

        req_backend = backend
        if req_backend == "auto":
            req_backend = os.environ.get("MUSE_SUFFIX_BACKEND", "auto").strip().lower()

        if req_backend == "torch":
            torch_mod = _try_get_torch_ops()
            if torch_mod is None:
                raise RuntimeError(
                    "torch.ops.blackwell_nvfp4.suffix_store_* is not available"
                )
            self._native = _TorchSuffixBackend(
                torch_mod, self.max_requests, self.max_prompt_index_tokens
            )
        elif req_backend in ("ctypes", "c_abi"):
            lib = _try_load_ctypes_lib(lib_path)
            if lib is None:
                raise RuntimeError(
                    "Could not load libsuffix_matcher shared library for ctypes backend"
                )
            self._native = _CtypesSuffixBackend(
                lib, self.max_requests, self.max_prompt_index_tokens
            )
        elif req_backend == "python":
            self._native = None
        else:
            # Auto: prefer torch.ops -> ctypes shared lib -> pure Python fallback.
            torch_mod = _try_get_torch_ops()
            if torch_mod is not None:
                self._native = _TorchSuffixBackend(
                    torch_mod, self.max_requests, self.max_prompt_index_tokens
                )
            else:
                lib = _try_load_ctypes_lib(lib_path)
                if lib is not None:
                    self._native = _CtypesSuffixBackend(
                        lib, self.max_requests, self.max_prompt_index_tokens
                    )

    @property
    def backend_name(self) -> str:
        return self._native.name if self._native is not None else "python"

    @property
    def is_native(self) -> bool:
        return self._native is not None

    def close(self) -> None:
        if self._native is not None:
            self._native.close()
            self._native = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _get_or_create(self, rid: Any) -> RequestSuffixState:
        ck = _canonical_rid(rid)
        with self._lock:
            st = self._states.get(ck)
            if st is not None:
                self._states.move_to_end(ck)
                return st
            key = self._next_req_key
            self._next_req_key += 1
            st = RequestSuffixState(req_key=key)
            self._states[ck] = st
            self._py_key_to_state[key] = st
            while len(self._states) > self.max_requests:
                _, evicted = self._states.popitem(last=False)
                self._py_key_to_state.pop(evicted.req_key, None)
            return st

    def _get_or_create_native(self, rid: Any) -> _NativeReqMeta:
        ck = _canonical_rid(rid)
        with self._lock:
            meta = self._native_reqs.get(ck)
            if meta is not None:
                self._native_reqs.move_to_end(ck)
                return meta
            key = self._next_req_key
            self._next_req_key += 1
            meta = _NativeReqMeta(req_key=key)
            self._native_reqs[ck] = meta
            while len(self._native_reqs) > self.max_requests:
                _, evicted = self._native_reqs.popitem(last=False)
                self._native.erase(evicted.req_key)
            return meta

    def get_req_key(self, rid: Any) -> Optional[int]:
        """Return the immutable monotonic request handle currently bound to `rid`."""
        ck = _canonical_rid(rid)
        with self._lock:
            if self._native is not None:
                meta = self._native_reqs.get(ck)
                return None if meta is None else int(meta.req_key)
            st = self._states.get(ck)
            return None if st is None else int(st.req_key)

    def get_req_meta(self, rid: Any) -> Optional[_NativeReqMeta]:
        ck = _canonical_rid(rid)
        with self._lock:
            if self._native is not None:
                return self._native_reqs.get(ck)
            return None

    def ensure_native_meta(self, rid: Any) -> _NativeReqMeta:
        return self._get_or_create_native(rid)

    def append_tokens(self, rid: Any, new_tokens: Any) -> None:
        if new_tokens is None:
            return
        if self._native is not None:
            meta = self._get_or_create_native(rid)
            self._native.append(meta.req_key, new_tokens)
            return
        seq = new_tokens.tolist() if _is_torch_tensor(new_tokens) else new_tokens
        with self._lock:
            st = self._get_or_create(rid)
            st.append_tokens(seq)

    def erase(self, rid: Any) -> None:
        ck = _canonical_rid(rid)
        with self._lock:
            if self._native is not None:
                meta = self._native_reqs.pop(ck, None)
                if meta is not None:
                    self._native.erase(meta.req_key)
                return
            st = self._states.pop(ck, None)
            if st is not None:
                self._py_key_to_state.pop(st.req_key, None)

    def clear(self) -> None:
        with self._lock:
            if self._native is not None:
                self._native_reqs.clear()
                self._native.reset_store()
                return
            self._states.clear()
            self._py_key_to_state.clear()

    def seed_prompt(self, rid: str, prompt_tokens: Sequence[int]) -> None:
        if self._native is not None:
            meta = self._get_or_create_native(rid)
            if meta.prompt_seeded:
                return
            if _is_torch_tensor(prompt_tokens) or isinstance(
                prompt_tokens, (ctypes.Array, array.array)
            ):
                self._native.seed_tensor(meta.req_key, prompt_tokens)
            else:
                if len(prompt_tokens) > self.max_prompt_index_tokens:
                    tail = prompt_tokens[-self.max_prompt_index_tokens :]
                else:
                    tail = prompt_tokens
                self._native.seed(meta.req_key, tail)
            meta.prompt_seeded = True
            return

        st = self._get_or_create(rid)
        if st.prompt_seeded:
            return
        seq = prompt_tokens.tolist() if _is_torch_tensor(prompt_tokens) else prompt_tokens
        if len(seq) > self.max_prompt_index_tokens:
            tail = seq[-self.max_prompt_index_tokens :]
        else:
            tail = seq
        st.append_tokens(tail)
        st.prompt_seeded = True

    def seed_prompt_tensor(self, rid: str, prompt_tokens_cpu: Any) -> None:
        """Zero-copy tensor/buffer prompt seeding (falls back cleanly on Python backend)."""
        if self._native is not None:
            meta = self._get_or_create_native(rid)
            if meta.prompt_seeded:
                return
            self._native.seed_tensor(meta.req_key, prompt_tokens_cpu)
            meta.prompt_seeded = True
            return
        if _is_torch_tensor(prompt_tokens_cpu):
            seq = prompt_tokens_cpu.detach().to("cpu").view(-1).tolist()
        elif isinstance(prompt_tokens_cpu, (ctypes.Array, array.array)):
            seq = list(prompt_tokens_cpu)
        else:
            seq = prompt_tokens_cpu
        self.seed_prompt(rid, seq)

    def seed_shadow_for_key(self, req_key: int, shadow_tokens: Sequence[int]) -> None:
        """Append 1..N `-1`-delimited shadow token arenas to an exact monotonic `req_key`."""
        if req_key <= 0:
            return
        native = self._native
        if native is not None:
            if hasattr(native, "seed_shadow"):
                native.seed_shadow(int(req_key), shadow_tokens)
            return
        with self._lock:
            st = self._py_key_to_state.get(int(req_key))
            if st is None:
                return
            st.add_shadow_tokens(shadow_tokens, self.max_prompt_index_tokens + 32768)

    def seed_shadow(self, rid: str, shadow_tokens: Sequence[int]) -> None:
        """Append 1..N `-1`-delimited shadow token arenas for a live request."""
        key = self.get_req_key(rid)
        if key is None:
            return
        self.seed_shadow_for_key(key, shadow_tokens)

    def configure_markers(
        self,
        json_open_flat: Sequence[int],
        json_open_lens: Sequence[int],
        divider_flat: Sequence[int],
        divider_lens: Sequence[int],
        newline_ids: Sequence[int],
        newline_pairs_flat: Sequence[int],
    ) -> None:
        if self._native is not None and hasattr(self._native, "configure_markers"):
            self._native.configure_markers(
                json_open_flat,
                json_open_lens,
                divider_flat,
                divider_lens,
                newline_ids,
                newline_pairs_flat,
            )

    def configure_markers_from_profile(self, profile: Any) -> None:
        j_flat, j_lens, d_flat, d_lens, nl_ids, nl_pairs = (
            profile.flattened_marker_args()
        )
        self.configure_markers(j_flat, j_lens, d_flat, d_lens, nl_ids, nl_pairs)

    def shadow_arena_count(self, rid: Any) -> int:
        ck = _canonical_rid(rid)
        with self._lock:
            if self._native is not None and hasattr(self._native, "shadow_count"):
                meta = self._native_reqs.get(ck)
                if meta is None:
                    return 0
                return int(self._native.shadow_count(meta.req_key))
            st = self._states.get(ck)
            return 0 if st is None else len(st.shadow_arenas)

    def sync_request(
        self,
        rid: str,
        prompt_tokens: Sequence[int],
        committed_output_ids: Sequence[int],
        inflight_tokens: Optional[Sequence[int]] = None,
        anchor_token_id: Optional[int] = None,
    ) -> Tuple[Optional[RequestSuffixState], bool]:
        """Bring request suffix history up to the exact live token sequence ending at
        `anchor_token_id` (including previous step's in-flight overlap tokens).

        Returns `(state, aligned)` where `aligned` is True iff the state's last token
        matches `anchor_token_id` (or `anchor_token_id` is None).
        """
        if self._native is not None:
            meta = self._get_or_create_native(rid)
            if not meta.prompt_seeded:
                self.seed_prompt(rid, prompt_tokens)

            cur_out_len = len(committed_output_ids)
            if cur_out_len > meta.synced_output_len:
                self._native.append(
                    meta.req_key, committed_output_ids[meta.synced_output_len : cur_out_len]
                )
                meta.synced_output_len = cur_out_len

            if inflight_tokens is not None and len(inflight_tokens) > 0:
                if cur_out_len >= meta.synced_output_len:
                    self._native.append(meta.req_key, inflight_tokens)
                    meta.synced_output_len = cur_out_len + len(inflight_tokens)

            if anchor_token_id is None:
                return None, True
            aligned_list, _, _, _, _ = self._native.match_batch(
                [meta.req_key], [int(anchor_token_id)], 0, 3
            )
            return None, aligned_list[0]

        st = self._get_or_create(rid)
        if not st.prompt_seeded:
            self.seed_prompt(rid, prompt_tokens)

        cur_out_len = len(committed_output_ids)
        if cur_out_len > st.synced_output_len:
            st.append_tokens(committed_output_ids[st.synced_output_len : cur_out_len])
            st.synced_output_len = cur_out_len

        if inflight_tokens:
            # In overlap scheduling, inflight_tokens are step t-1's accepted tokens
            # not yet committed to req.output_ids. Only append if the last token does
            # not already match a previously spliced copy (guarded by synced_output_len
            # vs cur_out_len and the anchor_token_id check below).
            if cur_out_len >= st.synced_output_len:
                st.append_tokens(inflight_tokens)
                st.synced_output_len = cur_out_len + len(inflight_tokens)

        aligned = True
        if anchor_token_id is not None:
            if not st.tokens or st.tokens[-1] != int(anchor_token_id):
                # Hard self-heal: never allow a misaligned suffix match.
                aligned = False
        return st, aligned

    def match(
        self,
        rid: Any,
        *,
        max_draft: int = 63,
        min_match: int = 3,
    ) -> Tuple[int, List[int], int, int]:
        """Find longest exact suffix match ending at the last token of `rid`.

        Returns:
            (best_match_len, continuation_tokens, stage0_cooldown, stage0_streak)
        """
        ck = _canonical_rid(rid)
        if self._native is not None:
            with self._lock:
                meta = self._native_reqs.get(ck)
                if meta is None:
                    return 0, [], 0, 0
                self._native_reqs.move_to_end(ck)
                req_key = meta.req_key
            _, mls, conts, cds, streaks = self._native.match_batch(
                [req_key], [-1], int(max_draft), int(min_match)
            )
            return mls[0], conts[0], cds[0], streaks[0]

        with self._lock:
            st = self._states.get(ck)
            if st is None:
                return 0, [], 0, 0
            self._states.move_to_end(ck)
            toks = st.tokens
            n = len(toks)
            if n < 4 or max_draft <= 0:
                return 0, [], st.stage0_cooldown, st.stage0_streak

            last_idx = n - 1
            key = _pack3(toks[last_idx - 2], toks[last_idx - 1], toks[last_idx])
            best_len = 0
            best_pos = -1
            best_arena = -1  # -1 = raw prompt+output, >=0 = shadow_arenas[best_arena]

            candidates = st.gram3.get(key)
            if candidates:
                # Scan newest positions first so ties prefer the most recent occurrence.
                for pos in reversed(candidates):
                    if pos >= last_idx:
                        continue
                    # Need at least 1 continuation token after pos.
                    mlen = 3
                    while (
                        mlen < _MAX_BACK_MATCH
                        and pos - mlen >= 0
                        and toks[pos - mlen] == toks[last_idx - mlen]
                    ):
                        mlen += 1
                    if mlen > best_len:
                        best_len = mlen
                        best_pos = pos
                        best_arena = -1
                        if best_len >= _MAX_BACK_MATCH:
                            break

            if best_len < _MAX_BACK_MATCH and st.shadow_arenas:
                for a_idx, (stoks, sg3) in enumerate(st.shadow_arenas):
                    scands = sg3.get(key)
                    if not scands:
                        continue
                    slen = len(stoks)
                    for pos in reversed(scands):
                        if pos < 3 or pos >= slen - 1:
                            continue
                        mlen = 3
                        while (
                            mlen < _MAX_BACK_MATCH
                            and pos - mlen >= 0
                            and last_idx - mlen >= 0
                            and stoks[pos - mlen] >= 0
                            and stoks[pos - mlen] == toks[last_idx - mlen]
                        ):
                            mlen += 1
                        if mlen > best_len:
                            best_len = mlen
                            best_pos = pos
                            best_arena = a_idx
                            if best_len >= _MAX_BACK_MATCH:
                                break
                    if best_len >= _MAX_BACK_MATCH:
                        break

            if best_len < min_match or best_pos < 0:
                return 0, [], st.stage0_cooldown, st.stage0_streak

            if best_arena < 0:
                start = best_pos + 1
                end = min(start + max_draft, n)
                cont = toks[start:end]
                return best_len, cont, st.stage0_cooldown, st.stage0_streak

            stoks = st.shadow_arenas[best_arena][0]
            start = best_pos + 1
            end = min(start + max_draft, len(stoks))
            cont = []
            for p in range(start, end):
                if stoks[p] < 0:
                    break
                cont.append(stoks[p])
            return best_len, cont, st.stage0_cooldown, st.stage0_streak

    def _record_outcome_py(
        self, st: RequestSuffixState, mode_id: int, accept_len: int
    ) -> None:
        if mode_id == MODE_NONE:
            return
        if mode_id == MODE_STAGE0_LINEAR:
            if accept_len < 16:
                # Dense inline edits (e.g. per-line type annotations): cool down to
                # CUDA-graphed V=32 Hybrid Graft instead of thrashing eager K=64..256.
                st.stage0_cooldown = 4 if accept_len <= 8 else 2
                st.stage0_streak = 0
            elif accept_len >= 48:
                st.stage0_streak += 1
                st.stage0_cooldown = 0
            elif accept_len >= 24:
                st.stage0_cooldown = 0
                st.stage0_streak = max(st.stage0_streak, 1) if accept_len >= 32 else 0
            else:
                st.stage0_streak = 0
                st.stage0_cooldown = 1
        else:
            if st.stage0_cooldown > 0:
                st.stage0_cooldown -= 1
            if mode_id == MODE_TIER_B_GRAFT and accept_len >= 16:
                st.stage0_cooldown = 0
                st.stage0_streak = 1
            else:
                st.stage0_streak = 0

    def record_outcome(
        self,
        rid: Any,
        *,
        mode: str,
        accept_len: int,
        match_len: int = 0,
    ) -> None:
        """Update per-request cooldown and streak based on actual verified acceptance.

        mode in {"tier_e", "tier_d", "tier_c", "tier_a", "tier_b", "stage1", "fallback"}.
        """
        ck = _canonical_rid(rid)
        if self._native is not None:
            with self._lock:
                meta = self._native_reqs.get(ck)
                if meta is None:
                    return
                self._native_reqs.move_to_end(ck)
                req_key = meta.req_key
            self._native.record_outcome(
                req_key, mode_to_id(mode), int(match_len), int(accept_len)
            )
            return

        with self._lock:
            st = self._states.get(ck)
            if st is None:
                return
            self._states.move_to_end(ck)
            self._record_outcome_py(st, mode_to_id(mode), int(accept_len))

    def sync_and_match_tensors(
        self,
        rids: Sequence[str],
        prev_tokens_cpu: Any,
        prev_lens_cpu: Any,
        prev_mode_ids_cpu: Any,
        prev_match_lens_cpu: Any,
        anchor_ids_cpu: Any,
        *,
        max_draft: int = 63,
        min_match: int = 3,
        out_cont_tokens: Any = None,
        out_meta: Any = None,
        req_keys_cpu: Any = None,
        prev_tokens_stride: Optional[int] = None,
    ) -> Tuple[Any, Any]:
        """Zero-copy tensor/buffer fast path for fused outcome-record + append + match.

        Writes matched continuation tokens directly into `out_cont_tokens` (e.g. a
        preallocated pinned CPU tensor `[bs, max_draft]` ready for `non_blocking=True`
        H2D copy) and `[aligned, best_match_len, cont_len, cooldown, streak]` into
        `out_meta` (`[bs, 5]` int32), with zero `.tolist()` round-trip on native
        `torch` and `ctypes` backends.
        """
        bs = len(rids)
        native = self._native
        if native is not None:
            reqs = self._native_reqs
            if req_keys_cpu is not None:
                if bs == 1:
                    rid0 = rids[0]
                    ck0 = _canonical_rid(rid0)
                    meta0 = reqs.get(ck0)
                    if meta0 is None:
                        meta0 = self._get_or_create_native(rid0)
                    elif len(reqs) > 1:
                        reqs.move_to_end(ck0)
                    req_keys_cpu[0] = meta0.req_key
                else:
                    for i, rid in enumerate(rids):
                        ck = _canonical_rid(rid)
                        meta = reqs.get(ck)
                        if meta is None:
                            meta = self._get_or_create_native(rid)
                        elif len(reqs) > 1:
                            reqs.move_to_end(ck)
                        req_keys_cpu[i] = meta.req_key
                req_keys = None
            else:
                req_keys = [self._get_or_create_native(rid).req_key for rid in rids]

            if native.name == "torch":
                return native.sync_and_match_tensors(
                    bs,
                    req_keys,
                    prev_tokens_cpu,
                    prev_lens_cpu,
                    prev_mode_ids_cpu,
                    prev_match_lens_cpu,
                    anchor_ids_cpu,
                    max_draft,
                    min_match,
                    out_cont_tokens=out_cont_tokens,
                    out_meta=out_meta,
                    req_keys_cpu=req_keys_cpu,
                )
            return native.sync_and_match_tensors(
                bs,
                req_keys,
                prev_tokens_cpu,
                prev_lens_cpu,
                prev_mode_ids_cpu,
                prev_match_lens_cpu,
                anchor_ids_cpu,
                max_draft,
                min_match,
                out_cont_tokens=out_cont_tokens,
                out_meta=out_meta,
                req_keys_cpu=req_keys_cpu,
                prev_tokens_stride=prev_tokens_stride,
            )

        # Pure-Python reference implementation writing into caller buffers if supplied.
        is_torch_out = _is_torch_tensor(out_cont_tokens) or _is_torch_tensor(out_meta)
        if out_cont_tokens is None:
            out_cont_tokens = (ctypes.c_int64 * (max(1, bs) * max(1, int(max_draft))))()
        if out_meta is None:
            out_meta = (ctypes.c_int32 * (max(1, bs) * 5))()

        stride = 0
        if prev_tokens_cpu is not None:
            if _is_torch_tensor(prev_tokens_cpu):
                stride = int(prev_tokens_cpu.shape[1]) if prev_tokens_cpu.ndim >= 2 else 0
            elif prev_tokens_stride is not None:
                stride = int(prev_tokens_stride)
            elif hasattr(prev_tokens_cpu, "__len__") and bs > 0:
                stride = len(prev_tokens_cpu) // bs

        for i in range(bs):
            rid = rids[i]
            ck = _canonical_rid(rid)
            plen = int(prev_lens_cpu[i].item()) if _is_torch_tensor(prev_lens_cpu) else int(prev_lens_cpu[i])
            mid = int(prev_mode_ids_cpu[i].item()) if _is_torch_tensor(prev_mode_ids_cpu) else int(prev_mode_ids_cpu[i])
            anc = int(anchor_ids_cpu[i].item()) if _is_torch_tensor(anchor_ids_cpu) else int(anchor_ids_cpu[i])

            if mid != MODE_NONE:
                st_existing = self._states.get(ck)
                if st_existing is not None:
                    self._states.move_to_end(ck)
                    self._record_outcome_py(st_existing, mid, plen)

            if prev_tokens_cpu is not None and stride > 0 and plen > 0:
                n_app = min(plen, stride)
                st = self._get_or_create(rid)
                if _is_torch_tensor(prev_tokens_cpu):
                    st.append_tokens(prev_tokens_cpu[i, :n_app].tolist())
                else:
                    base = i * stride
                    st.append_tokens(prev_tokens_cpu[base : base + n_app])

            st = self._states.get(ck)
            if st is None:
                al, ml, cont, cd, streak = 0, 0, [], 0, 0
            else:
                self._states.move_to_end(ck)
                aligned = (anc == -1) or (len(st.tokens) > 0 and st.tokens[-1] == anc)
                if aligned:
                    ml, cont, cd, streak = self.match(
                        rid, max_draft=int(max_draft), min_match=int(min_match)
                    )
                    al = 1
                else:
                    al, ml, cont, cd, streak = 0, 0, [], st.stage0_cooldown, st.stage0_streak

            if is_torch_out:
                out_meta[i, 0] = al
                out_meta[i, 1] = ml
                out_meta[i, 2] = len(cont)
                out_meta[i, 3] = cd
                out_meta[i, 4] = streak
                if cont:
                    for j, tok in enumerate(cont):
                        out_cont_tokens[i, j] = tok
            else:
                m0 = i * 5
                out_meta[m0] = al
                out_meta[m0 + 1] = ml
                out_meta[m0 + 2] = len(cont)
                out_meta[m0 + 3] = cd
                out_meta[m0 + 4] = streak
                if cont:
                    base = i * int(max_draft)
                    out_cont_tokens[base : base + len(cont)] = cont

        return out_cont_tokens, out_meta

    def sync_and_match_batch(
        self,
        rids: Sequence[str],
        prompts: Sequence[Sequence[int]],
        committed_outputs: Sequence[Sequence[int]],
        *,
        inflight_tokens: Optional[Sequence[Optional[Sequence[int]]]] = None,
        prev_modes: Optional[Sequence[Optional[str]]] = None,
        prev_accept_lens: Optional[Sequence[int]] = None,
        prev_match_lens: Optional[Sequence[int]] = None,
        anchor_token_ids: Optional[Sequence[Optional[int]]] = None,
        max_draft: int = 63,
        min_match: int = 3,
    ) -> Tuple[List[bool], List[int], List[List[int]], List[int], List[int]]:
        """Batched sync, outcome recording, anchor verification, and suffix matching."""
        bs = len(rids)
        if bs == 0:
            return [], [], [], [], []

        if self._native is None:
            aligned_list: List[bool] = []
            match_lens: List[int] = []
            conts: List[List[int]] = []
            cooldowns: List[int] = []
            streaks: List[int] = []
            for i in range(bs):
                rid = rids[i]
                pmode = None if prev_modes is None else prev_modes[i]
                plen = 0 if prev_accept_lens is None else int(prev_accept_lens[i])
                pml = 0 if prev_match_lens is None else int(prev_match_lens[i])
                if pmode and mode_to_id(pmode) != MODE_NONE:
                    self.record_outcome(rid, mode=pmode, accept_len=plen, match_len=pml)
                infl = None if inflight_tokens is None else inflight_tokens[i]
                anc = None if anchor_token_ids is None else anchor_token_ids[i]
                st, aligned = self.sync_request(
                    rid,
                    prompts[i],
                    committed_outputs[i],
                    inflight_tokens=infl,
                    anchor_token_id=anc,
                )
                aligned_list.append(aligned)
                if aligned:
                    ml, cont, cd, streak = self.match(
                        rid, max_draft=max_draft, min_match=min_match
                    )
                else:
                    ml = 0
                    cont = []
                    cd = st.stage0_cooldown if st is not None else 0
                    streak = st.stage0_streak if st is not None else 0
                match_lens.append(ml)
                conts.append(cont)
                cooldowns.append(cd)
                streaks.append(streak)
            return aligned_list, match_lens, conts, cooldowns, streaks

        req_keys: List[int] = []
        mode_ids: List[int] = []
        accept_lens_list: List[int] = []
        match_lens_in: List[int] = []
        anchors: List[int] = []
        pending_inflight: List[Optional[Sequence[int]]] = []
        can_fuse_inflight = True

        for i in range(bs):
            rid = rids[i]
            meta = self._get_or_create_native(rid)
            if not meta.prompt_seeded:
                self.seed_prompt(rid, prompts[i])

            cur_out_len = len(committed_outputs[i])
            if cur_out_len > meta.synced_output_len:
                self._native.append(
                    meta.req_key,
                    committed_outputs[i][meta.synced_output_len : cur_out_len],
                )
                meta.synced_output_len = cur_out_len

            pmode = None if prev_modes is None else prev_modes[i]
            mid = mode_to_id(pmode)
            plen = 0 if prev_accept_lens is None else int(prev_accept_lens[i])
            pml = 0 if prev_match_lens is None else int(prev_match_lens[i])
            anc = (
                -1
                if (anchor_token_ids is None or anchor_token_ids[i] is None)
                else int(anchor_token_ids[i])
            )

            infl = None if inflight_tokens is None else inflight_tokens[i]
            if infl is not None and len(infl) > 0 and cur_out_len >= meta.synced_output_len:
                meta.synced_output_len = cur_out_len + len(infl)
                pending_inflight.append(infl)
                if len(infl) != plen:
                    can_fuse_inflight = False
            else:
                pending_inflight.append(None)
                if plen != 0 and mid != MODE_NONE:
                    # Outcome recording needs plen > 0 without appending tokens.
                    can_fuse_inflight = False

            req_keys.append(meta.req_key)
            mode_ids.append(mid)
            accept_lens_list.append(plen)
            match_lens_in.append(pml)
            anchors.append(anc)

        if can_fuse_inflight and any(x is not None for x in pending_inflight):
            if self._native.name == "torch":
                torch = self._native._torch
                stride = max((len(x) for x in pending_inflight if x is not None), default=0)
                prev_2d = torch.zeros((bs, stride), dtype=torch.int64)
                for i, row in enumerate(pending_inflight):
                    if row is not None and len(row) > 0:
                        if isinstance(row, torch.Tensor):
                            prev_2d[i, : len(row)].copy_(
                                row.to(dtype=torch.int64, device="cpu")
                            )
                        else:
                            prev_2d[i, : len(row)] = torch.tensor(
                                list(row), dtype=torch.int64
                            )
                return self._native.sync_and_match_batch(
                    req_keys,
                    prev_2d,
                    accept_lens_list,
                    mode_ids,
                    match_lens_in,
                    anchors,
                    int(max_draft),
                    int(min_match),
                )
            rows = [list(x) if x is not None else [] for x in pending_inflight]
            return self._native.sync_and_match_batch(
                req_keys,
                rows,
                accept_lens_list,
                mode_ids,
                match_lens_in,
                anchors,
                int(max_draft),
                int(min_match),
            )

        # Fallback when inflight append length differs from accept_len:
        # append inflight tokens directly, then fuse record_outcome + match in one call.
        for i, row in enumerate(pending_inflight):
            if row is not None and len(row) > 0:
                self._native.append(req_keys[i], row)

        return self._native.sync_and_match_batch(
            req_keys,
            None,
            accept_lens_list,
            mode_ids,
            match_lens_in,
            anchors,
            int(max_draft),
            int(min_match),
        )
