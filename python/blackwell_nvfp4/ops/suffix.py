"""Python facade over bare-metal C++20 `torch.ops.blackwell_nvfp4.suffix_store_*` ops.

Maps arbitrary string request IDs (`rid`) to monotonically allocated int64
`req_key` handles and provides both single-request and zero-overhead batched
`match_batch` / `sync_and_match_batch` APIs. Falls back cleanly to a 21-bit
pure-Python reference implementation when `_C` is not loaded.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

try:
    import torch

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None
    _HAS_TORCH = False

# Mode IDs matching csrc/cpu/suffix_matcher.hpp
MODE_NONE = 0
MODE_STAGE0_LINEAR = 1
MODE_TIER_B_GRAFT = 2
MODE_STAGE1_TREE = 3

MODE_STR_TO_ID: Dict[str, int] = {
    "none": MODE_NONE,
    "prefill": MODE_NONE,
    "fallback": MODE_NONE,
    "tier_a": MODE_STAGE0_LINEAR,
    "tier_c": MODE_STAGE0_LINEAR,
    "tier_d": MODE_STAGE0_LINEAR,
    "tier_e": MODE_STAGE0_LINEAR,
    "stage0_linear": MODE_STAGE0_LINEAR,
    "tier_b": MODE_TIER_B_GRAFT,
    "tier_b_graft": MODE_TIER_B_GRAFT,
    "stage1": MODE_STAGE1_TREE,
    "stage1_tree": MODE_STAGE1_TREE,
}

_SHIFT1 = 21
_SHIFT2 = 42
_TOKEN_MASK = (1 << 21) - 1
_MAX_POS_PER_3GRAM = 16
_MAX_BACK_MATCH = 64


def _pack3(a: int, b: int, c: int) -> int:
    return ((a & _TOKEN_MASK) << _SHIFT2) | ((b & _TOKEN_MASK) << _SHIFT1) | (c & _TOKEN_MASK)


def _has_torch_suffix_ops() -> bool:
    if not _HAS_TORCH:
        return False
    ns = getattr(torch.ops, "blackwell_nvfp4", None)
    return ns is not None and hasattr(ns, "suffix_store_create")


@dataclass
class _PyRequestState:
    tokens: List[int] = field(default_factory=list)
    gram3: Dict[int, List[int]] = field(default_factory=dict)
    shadow_arenas: List[Tuple[List[int], Dict[int, List[int]]]] = field(
        default_factory=list
    )
    prompt_seeded: bool = False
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
            if len(chunk) > max_cap > 0:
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


class SuffixMatcher:
    """Bounded LRU Stage-0 suffix matcher backed by `torch.ops.blackwell_nvfp4.suffix_store_*`."""

    def __init__(
        self,
        *,
        max_requests: int = 256,
        max_prompt_tokens: int = 262144,
        use_native: bool = True,
    ) -> None:
        self.max_requests = int(max_requests)
        self.max_prompt_tokens = int(max_prompt_tokens)
        self._lock = threading.RLock()
        self._rid_to_key: OrderedDict[Tuple[str, Any], int] = OrderedDict()
        self._max_rid_map = max(self.max_requests * 2, 512)
        self._next_key: int = 1
        self._store_id: Optional[int] = None
        self._py_states: Optional[OrderedDict[int, _PyRequestState]] = None

        if use_native and _has_torch_suffix_ops():
            self._store_id = int(
                torch.ops.blackwell_nvfp4.suffix_store_create(
                    self.max_requests, self.max_prompt_tokens
                )
            )
        else:
            self._py_states = OrderedDict()

    @staticmethod
    def _canonical_rid(rid: Any) -> Tuple[str, Any]:
        """Separate int, str, and bool request ID namespaces cleanly."""
        if isinstance(rid, bool):
            return ("bool", rid)
        if isinstance(rid, int):
            return ("int", int(rid))
        if isinstance(rid, str):
            return ("str", rid)
        return (type(rid).__qualname__, rid)

    @property
    def is_native(self) -> bool:
        return self._store_id is not None

    def close(self) -> None:
        with self._lock:
            if self._store_id is not None and _has_torch_suffix_ops():
                torch.ops.blackwell_nvfp4.suffix_store_destroy(self._store_id)
                self._store_id = None
            if self._py_states is not None:
                self._py_states.clear()
            self._rid_to_key.clear()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _erase_key_locked(self, key: int) -> None:
        if self._store_id is not None:
            torch.ops.blackwell_nvfp4.suffix_store_erase(self._store_id, int(key))
        elif self._py_states is not None:
            self._py_states.pop(int(key), None)

    def _resolve_key(self, rid: Union[str, int], *, create: bool = True) -> Optional[int]:
        canon = self._canonical_rid(rid)
        with self._lock:
            key = self._rid_to_key.get(canon)
            if key is not None:
                self._rid_to_key.move_to_end(canon)
                return key
            if create:
                key = self._next_key
                self._next_key += 1
                self._rid_to_key[canon] = key
                while len(self._rid_to_key) > self._max_rid_map:
                    _, evicted_key = self._rid_to_key.popitem(last=False)
                    self._erase_key_locked(evicted_key)
            return key

    def get_req_key(self, rid: Union[str, int]) -> Optional[int]:
        """Return the immutable monotonic native handle currently bound to `rid`."""
        return self._resolve_key(rid, create=False)

    def erase(self, rid: Union[str, int]) -> None:
        canon = self._canonical_rid(rid)
        with self._lock:
            key = self._rid_to_key.pop(canon, None)
            if key is None:
                return
            self._erase_key_locked(key)

    def seed(self, rid: Union[str, int], prompt_tokens: Union[Sequence[int], "torch.Tensor"]) -> None:
        key = self._resolve_key(rid, create=True)
        assert key is not None
        if self._store_id is not None:
            if isinstance(prompt_tokens, torch.Tensor):
                toks = prompt_tokens.detach().to(device="cpu", dtype=torch.int64).contiguous().view(-1)
            else:
                toks = torch.as_tensor(prompt_tokens, dtype=torch.int64, device="cpu").contiguous().view(-1)
            torch.ops.blackwell_nvfp4.suffix_store_seed(self._store_id, int(key), toks)
            return

        with self._lock:
            assert self._py_states is not None
            st = self._py_get_or_create(int(key))
            if st.prompt_seeded:
                return
            seq = prompt_tokens.tolist() if (_HAS_TORCH and isinstance(prompt_tokens, torch.Tensor)) else prompt_tokens
            if len(seq) > self.max_prompt_tokens:
                seq = seq[-self.max_prompt_tokens :]
            st.append_tokens(seq)
            st.prompt_seeded = True

    def seed_shadow_for_key(
        self, key: int, shadow_tokens: Union[Sequence[int], "torch.Tensor"]
    ) -> None:
        """Append 1..N `-1`-delimited shadow arenas to an exact immutable `req_key`."""
        if key <= 0:
            return
        store_id = self._store_id
        if store_id is not None:
            ns = getattr(torch.ops, "blackwell_nvfp4", None)
            if ns is None or not hasattr(ns, "suffix_store_seed_shadow"):
                return
            if isinstance(shadow_tokens, torch.Tensor):
                toks = (
                    shadow_tokens.detach()
                    .to(device="cpu", dtype=torch.int64)
                    .contiguous()
                    .view(-1)
                )
            else:
                toks = torch.as_tensor(
                    shadow_tokens, dtype=torch.int64, device="cpu"
                ).contiguous().view(-1)
            if toks.numel() > 0:
                ns.suffix_store_seed_shadow(store_id, int(key), toks)
            return

        seq = (
            shadow_tokens.tolist()
            if (_HAS_TORCH and isinstance(shadow_tokens, torch.Tensor))
            else list(shadow_tokens)
        )
        with self._lock:
            assert self._py_states is not None
            st = self._py_states.get(int(key))
            if st is None:
                return
            st.add_shadow_tokens(seq, self.max_prompt_tokens + 32768)

    def seed_shadow(
        self, rid: Union[str, int], shadow_tokens: Union[Sequence[int], "torch.Tensor"]
    ) -> None:
        """Append 1..N `-1`-delimited shadow token arenas for an existing request."""
        key = self._resolve_key(rid, create=False)
        if key is None:
            return
        self.seed_shadow_for_key(int(key), shadow_tokens)

    def configure_markers(
        self,
        json_open_flat: Sequence[int],
        json_open_lens: Sequence[int],
        divider_flat: Sequence[int],
        divider_lens: Sequence[int],
        newline_ids: Sequence[int],
        newline_pairs_flat: Sequence[int],
    ) -> None:
        """Configure tokenizer-derived structural markers on the C++20 engine."""
        if self._store_id is None:
            return
        ns = getattr(torch.ops, "blackwell_nvfp4", None)
        if ns is None or not hasattr(ns, "suffix_store_configure_markers"):
            return
        ns.suffix_store_configure_markers(
            self._store_id,
            torch.as_tensor(json_open_flat, dtype=torch.int64, device="cpu").contiguous(),
            torch.as_tensor(json_open_lens, dtype=torch.int32, device="cpu").contiguous(),
            torch.as_tensor(divider_flat, dtype=torch.int64, device="cpu").contiguous(),
            torch.as_tensor(divider_lens, dtype=torch.int32, device="cpu").contiguous(),
            torch.as_tensor(newline_ids, dtype=torch.int64, device="cpu").contiguous(),
            torch.as_tensor(newline_pairs_flat, dtype=torch.int64, device="cpu").contiguous(),
        )

    def configure_markers_from_profile(self, profile: object) -> None:
        j_flat, j_lens, d_flat, d_lens, nl_ids, nl_pairs = (
            profile.flattened_marker_args()  # type: ignore[attr-defined]
        )
        self.configure_markers(j_flat, j_lens, d_flat, d_lens, nl_ids, nl_pairs)

    def _py_append_by_key(
        self, key: int, new_tokens: Union[Sequence[int], "torch.Tensor"]
    ) -> None:
        seq = (
            new_tokens.tolist()
            if (_HAS_TORCH and isinstance(new_tokens, torch.Tensor))
            else new_tokens
        )
        with self._lock:
            assert self._py_states is not None
            st = self._py_get_or_create(int(key))
            st.append_tokens(seq)

    def append(self, rid: Union[str, int], new_tokens: Union[Sequence[int], "torch.Tensor"]) -> None:
        key = self._resolve_key(rid, create=True)
        assert key is not None
        if self._store_id is not None:
            if isinstance(new_tokens, torch.Tensor):
                toks = new_tokens.detach().to(device="cpu", dtype=torch.int64).contiguous().view(-1)
            else:
                toks = torch.as_tensor(new_tokens, dtype=torch.int64, device="cpu").contiguous().view(-1)
            if toks.numel() > 0:
                torch.ops.blackwell_nvfp4.suffix_store_append(self._store_id, int(key), toks)
            return

        self._py_append_by_key(int(key), new_tokens)

    def _py_record_outcome_by_key(self, key: int, mode_id: int, accept_len: int) -> None:
        with self._lock:
            assert self._py_states is not None
            st = self._py_states.get(int(key))
            if st is None:
                return
            if mode_id == MODE_STAGE0_LINEAR:
                if accept_len < 16:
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
            elif mode_id != MODE_NONE:
                if st.stage0_cooldown > 0:
                    st.stage0_cooldown -= 1
                if mode_id == MODE_TIER_B_GRAFT and accept_len >= 16:
                    st.stage0_cooldown = 0
                    st.stage0_streak = 1
                else:
                    st.stage0_streak = 0

    def record_outcome(
        self,
        rid: Union[str, int],
        *,
        mode: Union[str, int],
        accept_len: int,
        match_len: int = 0,
    ) -> None:
        key = self._resolve_key(rid, create=False)
        if key is None:
            return
        mode_id = int(mode) if isinstance(mode, int) else MODE_STR_TO_ID.get(mode, MODE_NONE)
        if self._store_id is not None:
            torch.ops.blackwell_nvfp4.suffix_store_record_outcome(
                self._store_id, int(key), mode_id, int(match_len), int(accept_len)
            )
            return

        self._py_record_outcome_by_key(int(key), mode_id, int(accept_len))

    def match(
        self,
        rid: Union[str, int],
        *,
        anchor_id: int = -1,
        max_draft: int = 63,
        min_match: int = 3,
    ) -> Tuple[bool, int, List[int], int, int]:
        """Match a single request without requiring PyTorch on the Python fallback."""
        key = self._resolve_key(rid, create=False)
        if key is None:
            return False, 0, [], 0, 0
        if self._store_id is not None:
            out_cont, out_meta = self.match_batch(
                [rid],
                [anchor_id],
                max_draft=max_draft,
                min_match=min_match,
            )
            aligned = bool(int(out_meta[0, 0].item()))
            mlen = int(out_meta[0, 1].item())
            clen = int(out_meta[0, 2].item())
            cd = int(out_meta[0, 3].item())
            streak = int(out_meta[0, 4].item())
            cont = out_cont[0, :clen].tolist() if clen > 0 else []
            return aligned, mlen, cont, cd, streak
        with self._lock:
            return self._py_match_one(int(key), int(anchor_id), int(max_draft), int(min_match))

    def match_batch(
        self,
        rids: Sequence[Union[str, int]],
        anchor_ids: Optional[Sequence[int]] = None,
        *,
        max_draft: int = 63,
        min_match: int = 3,
        out_cont_tokens: Optional["torch.Tensor"] = None,
        out_meta: Optional["torch.Tensor"] = None,
    ) -> Tuple["torch.Tensor", "torch.Tensor"]:
        """Match a batch of requests in one C++ call.

        Returns `(out_cont_tokens [bs, max_draft] int64, out_meta [bs, 5] int32)`
        where each `out_meta` row is `[aligned, best_match_len, cont_len, cooldown, streak]`.
        """
        if not _HAS_TORCH:
            raise RuntimeError("match_batch requires PyTorch.")
        bs = len(rids)
        resolved = [self._resolve_key(r, create=False) for r in rids]
        keys = [-1 if k is None else int(k) for k in resolved]
        anchors = [-1] * bs if anchor_ids is None else [int(a) for a in anchor_ids]
        req_keys_t = torch.tensor(keys, dtype=torch.int64, device="cpu")
        anchors_t = torch.tensor(anchors, dtype=torch.int64, device="cpu")
        if out_cont_tokens is None:
            out_cont_tokens = torch.zeros((bs, int(max_draft)), dtype=torch.int64, device="cpu")
        if out_meta is None:
            out_meta = torch.zeros((bs, 5), dtype=torch.int32, device="cpu")

        if self._store_id is not None:
            torch.ops.blackwell_nvfp4.suffix_store_match_batch(
                self._store_id,
                req_keys_t,
                anchors_t,
                int(max_draft),
                int(min_match),
                out_cont_tokens,
                out_meta,
            )
            return out_cont_tokens, out_meta

        with self._lock:
            for i in range(bs):
                aligned, mlen, cont, cd, streak = self._py_match_one(
                    keys[i], anchors[i], int(max_draft), int(min_match)
                )
                out_meta[i, 0] = 1 if aligned else 0
                out_meta[i, 1] = mlen
                out_meta[i, 2] = len(cont)
                out_meta[i, 3] = cd
                out_meta[i, 4] = streak
                if cont:
                    out_cont_tokens[i, : len(cont)] = torch.tensor(cont, dtype=torch.int64)
        return out_cont_tokens, out_meta

    def sync_and_match_batch(
        self,
        rids: Sequence[Union[str, int]],
        prev_tokens_cpu: "torch.Tensor",
        prev_lens_cpu: "torch.Tensor",
        prev_mode_ids_cpu: "torch.Tensor",
        prev_match_lens_cpu: "torch.Tensor",
        anchor_ids_cpu: "torch.Tensor",
        *,
        max_draft: int = 63,
        min_match: int = 3,
        out_cont_tokens: Optional["torch.Tensor"] = None,
        out_meta: Optional["torch.Tensor"] = None,
    ) -> Tuple["torch.Tensor", "torch.Tensor"]:
        """Fused outcome-record + token-append + suffix-match across a batch in one call."""
        if not _HAS_TORCH:
            raise RuntimeError("sync_and_match_batch requires PyTorch.")
        bs = len(rids)
        resolved = [self._resolve_key(r, create=True) for r in rids]
        keys = [-1 if k is None else int(k) for k in resolved]
        req_keys_t = torch.tensor(keys, dtype=torch.int64, device="cpu")
        if out_cont_tokens is None:
            out_cont_tokens = torch.zeros((bs, int(max_draft)), dtype=torch.int64, device="cpu")
        if out_meta is None:
            out_meta = torch.zeros((bs, 5), dtype=torch.int32, device="cpu")

        if self._store_id is not None:
            torch.ops.blackwell_nvfp4.suffix_store_sync_and_match_batch(
                self._store_id,
                req_keys_t,
                prev_tokens_cpu,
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

        with self._lock:
            for i in range(bs):
                plen = int(prev_lens_cpu[i].item())
                pmode = int(prev_mode_ids_cpu[i].item())
                if pmode != MODE_NONE:
                    self._py_record_outcome_by_key(keys[i], pmode, plen)
                if plen > 0:
                    self._py_append_by_key(keys[i], prev_tokens_cpu[i, :plen])
        return self.match_batch(
            rids,
            anchor_ids_cpu.tolist(),
            max_draft=max_draft,
            min_match=min_match,
            out_cont_tokens=out_cont_tokens,
            out_meta=out_meta,
        )

    def _py_get_or_create(self, key: int) -> _PyRequestState:
        assert self._py_states is not None
        st = self._py_states.get(key)
        if st is not None:
            self._py_states.move_to_end(key)
            return st
        st = _PyRequestState()
        self._py_states[key] = st
        while len(self._py_states) > self.max_requests:
            self._py_states.popitem(last=False)
        return st

    def _py_match_one(
        self, key: int, anchor_id: int, max_draft: int, min_match: int
    ) -> Tuple[bool, int, List[int], int, int]:
        assert self._py_states is not None
        st = self._py_states.get(key)
        if st is None:
            return False, 0, [], 0, 0
        toks = st.tokens
        n = len(toks)
        aligned = anchor_id < 0 or (n > 0 and toks[-1] == anchor_id)
        if not aligned or n < 4:
            return aligned, 0, [], st.stage0_cooldown, st.stage0_streak
        last_idx = n - 1
        gkey = _pack3(toks[last_idx - 2], toks[last_idx - 1], toks[last_idx])
        best_len = 0
        best_pos = -1
        best_arena = -1  # -1 = raw, >=0 = shadow_arenas[best_arena]

        cands = st.gram3.get(gkey)
        if cands:
            for pos in reversed(cands):
                if pos >= last_idx:
                    continue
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
                scands = sg3.get(gkey)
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
            return True, 0, [], st.stage0_cooldown, st.stage0_streak
        if best_arena < 0:
            start = best_pos + 1
            end = min(start + max_draft, n)
            return True, best_len, toks[start:end], st.stage0_cooldown, st.stage0_streak
        stoks = st.shadow_arenas[best_arena][0]
        start = best_pos + 1
        end = min(start + max_draft, len(stoks))
        cont: List[int] = []
        for p in range(start, end):
            if stoks[p] < 0:
                break
            cont.append(stoks[p])
        return True, best_len, cont, st.stage0_cooldown, st.stage0_streak
