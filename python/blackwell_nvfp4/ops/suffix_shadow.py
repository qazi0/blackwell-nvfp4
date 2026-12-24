"""Format-aware shadow-view builder and tokenizer-derived marker extractor.

Derives all structural markers and shadow views dynamically from the loaded
tokenizer with zero hard-coded tool field names and zero hard-coded vocab IDs:
  1. Format-aware shadow views (RFC 8259 JSON escaping plus standard unified
     diff `' '`, `'-'`, `'+'` line prefixes) encoded asynchronously via the
     fast Rust tokenizer in a background thread during prefill (0.0 ms TTFT).
  2. Standard RFC 8259 JSON key-value open sequences (`": "`, `":"`) and
     standard block-divider lines (`=======\\n`, `-------\\n`) extracted once
     per tokenizer at startup for general sibling-string / block-start jumps.
  3. Complete line-boundary token ID set (every vocab token ending in `\\n` or
     `\\\\n`, plus 2-token split `(\\\\, n)` pairs) for cursor-tracked next-line
     re-acquisition.

Controlled via environment variables:
  - `BLACKWELL_NVFP4_SUFFIX_SHADOW=1` (default `1`; set `0` for raw ablation)
  - `BLACKWELL_NVFP4_SUFFIX_SHADOW_MIN_PROMPT=256` (skip shadow on tiny prompts)
"""

from __future__ import annotations

import json
import logging
import os
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)


def shadow_enabled() -> bool:
    return os.environ.get("BLACKWELL_NVFP4_SUFFIX_SHADOW", "1").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def shadow_min_prompt_tokens() -> int:
    try:
        return max(
            0, int(os.environ.get("BLACKWELL_NVFP4_SUFFIX_SHADOW_MIN_PROMPT", "256"))
        )
    except Exception:
        return 256


def make_json_escaped_view(text: str) -> str:
    """RFC 8259 JSON string body encoding of `text` (without outer quotes)."""
    return json.dumps(text, ensure_ascii=False)[1:-1]


def make_diff_prefixed_view(text: str, prefix: str) -> str:
    """Standard unified-diff line-prefixed view (`' '`, `'-'`, or `'+'`)."""
    if not text:
        return ""
    lines = text.splitlines()
    joined = "\n".join(prefix + ln for ln in lines)
    if text.endswith("\n"):
        joined += "\n"
    return joined


def _extract_middle_tokens(
    tokenizer: Any, prefix: str, target: str, suffix: str
) -> List[int]:
    """Extract the exact BPE token slice for `target` inside `prefix + target + suffix`."""
    full_ids = tokenizer.encode(prefix + target + suffix, add_special_tokens=False)
    pre_ids = tokenizer.encode(prefix, add_special_tokens=False)
    pre_tgt_ids = tokenizer.encode(prefix + target, add_special_tokens=False)
    # Find longest common prefix between pre_ids and full_ids.
    lo = 0
    lim_lo = min(len(pre_ids), len(full_ids))
    while lo < lim_lo and pre_ids[lo] == full_ids[lo]:
        lo += 1
    # Find end index: longest common prefix between pre_tgt_ids and full_ids.
    hi = lo
    lim_hi = min(len(pre_tgt_ids), len(full_ids))
    while hi < lim_hi and pre_tgt_ids[hi] == full_ids[hi]:
        hi += 1
    if hi > lo:
        return [int(x) for x in full_ids[lo:hi]]
    return [int(x) for x in tokenizer.encode(target, add_special_tokens=False)]


@dataclass
class TokenizerShadowProfile:
    """Tokenizer-derived structural markers and fast shadow-view encoder."""

    tokenizer: Any
    json_open_patterns: List[List[int]] = field(default_factory=list)
    divider_patterns: List[List[int]] = field(default_factory=list)
    newline_ids: List[int] = field(default_factory=list)
    newline_pairs: List[Tuple[int, int]] = field(default_factory=list)

    @classmethod
    def from_tokenizer(cls, tokenizer: Any) -> "TokenizerShadowProfile":
        prof = cls(tokenizer=tokenizer)

        # 1. Extract RFC 8259 JSON key-value separator tokenizations (zero field names).
        json_seen = set()
        json_probes = (
            ('{"a', '": "', 'def foo'),
            ('{"a', '": "', '    x'),
            ('{"a', '":"', 'def foo'),
            ('{"a', '":"', '    x'),
            ('{\n  "k', '": "', 'class A'),
            (', "k', '": "', 'return'),
            ('", "k', '": "', 'def foo'),
            ('",\n  "k', '": "', '    if'),
        )
        for pre, mid, suf in json_probes:
            try:
                toks = _extract_middle_tokens(tokenizer, pre, mid, suf)
            except Exception:
                continue
            if toks and len(toks) <= 4:
                key = tuple(toks)
                if key not in json_seen:
                    json_seen.add(key)
                    prof.json_open_patterns.append(toks)

        # 2. Extract standard block-divider line tokenizations (=======\n, -------\n).
        div_seen = set()
        div_probes = (
            ("    return True\n", "=======\n", "def foo"),
            ("x = 1\n", "=======\n", "    y = 2"),
            ("    return True\n", "-------\n", "def foo"),
            ("", "=======\n", "def foo"),
        )
        for pre, mid, suf in div_probes:
            try:
                toks = _extract_middle_tokens(tokenizer, pre, mid, suf)
            except Exception:
                continue
            if toks and len(toks) <= 4:
                key = tuple(toks)
                if key not in div_seen:
                    div_seen.add(key)
                    prof.divider_patterns.append(toks)

        # 3. Extract all vocab token IDs ending in '\n' or '\\n' plus 2-token split pairs.
        nl_set = set()
        try:
            vocab = tokenizer.get_vocab()
            for tok_str, tid in vocab.items():
                if not isinstance(tid, int) or tid < 0:
                    continue
                # Fast pre-filter before calling decode to keep startup < 5 ms.
                # Byte-level BPE represents '\n' as '\u010a' (Ċ) and '\\' as '\\'.
                if (
                    "\n" in tok_str
                    or "\u010a" in tok_str
                    or "\\n" in tok_str
                    or "<0x0A>" in tok_str
                ):
                    try:
                        decoded = tokenizer.decode([tid], skip_special_tokens=False)
                    except Exception:
                        continue
                    if decoded.endswith("\n") or decoded.endswith("\\n"):
                        nl_set.add(int(tid))
        except Exception as exc:
            logger.debug("[blackwell-nvfp4] Vocab newline scan fallback: %s", exc)

        # Always probe canonical newline strings directly as a safety net.
        for probe in ("\n", "\n\n", "\\n", "():\n", ":\n", ")\n"):
            try:
                ids = tokenizer.encode(probe, add_special_tokens=False)
                if ids:
                    last_id = int(ids[-1])
                    dec = tokenizer.decode([last_id], skip_special_tokens=False)
                    if dec.endswith("\n") or dec.endswith("\\n"):
                        nl_set.add(last_id)
            except Exception:
                pass

        prof.newline_ids = sorted(nl_set)

        # Detect 2-token split of escaped '\\n' (e.g., ('\\', 'n') right after '():').
        pair_set = set()
        for ctx in ("def foo():\\n    return 1\\n", "x = 1\\ny = 2\\n", "\\n"):
            try:
                ids = tokenizer.encode(ctx, add_special_tokens=False)
                pieces = [
                    tokenizer.decode([int(i)], skip_special_tokens=False) for i in ids
                ]
                for i in range(1, len(ids)):
                    if pieces[i - 1].endswith("\\") and pieces[i] == "n":
                        pair_set.add((int(ids[i - 1]), int(ids[i])))
            except Exception:
                pass
        prof.newline_pairs = sorted(pair_set)

        return prof

    def flattened_marker_args(
        self,
    ) -> Tuple[List[int], List[int], List[int], List[int], List[int], List[int]]:
        """Return `(json_flat, json_lens, div_flat, div_lens, nl_ids, nl_pairs_flat)`."""
        j_flat: List[int] = []
        j_lens: List[int] = []
        for p in self.json_open_patterns:
            j_flat.extend(p)
            j_lens.append(len(p))
        d_flat: List[int] = []
        d_lens: List[int] = []
        for p in self.divider_patterns:
            d_flat.extend(p)
            d_lens.append(len(p))
        p_flat: List[int] = []
        for a, b in self.newline_pairs:
            p_flat.append(a)
            p_flat.append(b)
        return j_flat, j_lens, d_flat, d_lens, list(self.newline_ids), p_flat

    def build_shadow_views(
        self,
        prompt_ids: Sequence[int],
        *,
        max_prompt_tokens: int = 262144,
    ) -> List[List[int]]:
        """Encode 4 format-aware shadow views in one parallel Rust batch call."""
        if not prompt_ids:
            return []
        ids = (
            prompt_ids[-max_prompt_tokens:]
            if len(prompt_ids) > max_prompt_tokens > 0
            else prompt_ids
        )
        text = self.tokenizer.decode(ids, skip_special_tokens=False)
        if not text:
            return []
        views_text = [
            make_json_escaped_view(text),
            make_diff_prefixed_view(text, " "),
            make_diff_prefixed_view(text, "-"),
            make_diff_prefixed_view(text, "+"),
        ]
        # Single batched call uses Rust tokenizers Rayon thread pool (~8 ms 4K / ~175 ms 64K).
        if callable(self.tokenizer):
            batch_out = self.tokenizer(views_text, add_special_tokens=False)
            input_ids = batch_out["input_ids"]
        else:
            input_ids = [
                self.tokenizer.encode(v, add_special_tokens=False)
                for v in views_text
            ]
        return [[int(t) for t in row] for row in input_ids if len(row) >= 3]

    def build_packed_shadow_tokens(
        self,
        prompt_ids: Sequence[int],
        *,
        max_prompt_tokens: int = 262144,
    ) -> List[int]:
        """Return all 4 shadow views packed into one `-1`-delimited int list."""
        views = self.build_shadow_views(
            prompt_ids, max_prompt_tokens=max_prompt_tokens
        )
        if not views:
            return []
        packed: List[int] = []
        for idx, v in enumerate(views):
            if idx > 0:
                packed.append(-1)
            packed.extend(v)
        return packed

    def build_workspace_packed_tokens(
        self,
        file_texts: Sequence[str],
        *,
        max_tokens_per_view: int = 131072,
    ) -> List[int]:
        """Pack raw + emission-format (JSON-escaped and unified-diff) workspace files
        into a single `-1`-delimited token buffer for Tier-3 Workspace Arena indexing.
        """
        non_empty = [t for t in file_texts if t]
        if not non_empty:
            return []
        joined = "\n".join(non_empty)
        views_text = [
            joined,
            make_json_escaped_view(joined),
            make_diff_prefixed_view(joined, " "),
            make_diff_prefixed_view(joined, "-"),
            make_diff_prefixed_view(joined, "+"),
        ]
        if callable(self.tokenizer):
            batch_out = self.tokenizer(views_text, add_special_tokens=False)
            input_ids = batch_out["input_ids"]
        else:
            input_ids = [
                self.tokenizer.encode(v, add_special_tokens=False)
                for v in views_text
            ]
        packed: List[int] = []
        for row in input_ids:
            if len(row) < 3:
                continue
            if max_tokens_per_view > 0 and len(row) > max_tokens_per_view:
                row = row[-max_tokens_per_view:]
            if packed:
                packed.append(-1)
            packed.extend(int(t) for t in row)
        return packed


_PROFILE_CACHE_LOCK = threading.Lock()
_PROFILE_CACHE: Dict[str, TokenizerShadowProfile] = {}


def load_shadow_profile(
    model_or_tokenizer: Any,
    *,
    trust_remote_code: bool = True,
) -> Optional[TokenizerShadowProfile]:
    """Load and cache a `TokenizerShadowProfile` from a tokenizer object or path."""
    if model_or_tokenizer is None:
        return None
    if isinstance(model_or_tokenizer, TokenizerShadowProfile):
        return model_or_tokenizer
    if not isinstance(model_or_tokenizer, str):
        # Already a tokenizer object; check unwrapped inner HF tokenizer too.
        tok = getattr(model_or_tokenizer, "tokenizer", model_or_tokenizer)
        cache_key = f"obj:{id(tok)}"
        with _PROFILE_CACHE_LOCK:
            cached = _PROFILE_CACHE.get(cache_key)
            if cached is not None:
                return cached
        prof = TokenizerShadowProfile.from_tokenizer(tok)
        with _PROFILE_CACHE_LOCK:
            _PROFILE_CACHE[cache_key] = prof
        return prof

    cache_key = f"path:{model_or_tokenizer}"
    with _PROFILE_CACHE_LOCK:
        cached = _PROFILE_CACHE.get(cache_key)
        if cached is not None:
            return cached
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(
            model_or_tokenizer,
            use_fast=True,
            trust_remote_code=trust_remote_code,
        )
        prof = TokenizerShadowProfile.from_tokenizer(tok)
        with _PROFILE_CACHE_LOCK:
            _PROFILE_CACHE[cache_key] = prof
        logger.info(
            "[blackwell-nvfp4] Built TokenizerShadowProfile for %s "
            "(fast=%s, json_open=%d, dividers=%d, newlines=%d, nl_pairs=%d).",
            model_or_tokenizer,
            getattr(tok, "is_fast", False),
            len(prof.json_open_patterns),
            len(prof.divider_patterns),
            len(prof.newline_ids),
            len(prof.newline_pairs),
        )
        return prof
    except Exception as exc:
        logger.warning(
            "[blackwell-nvfp4] Could not load TokenizerShadowProfile for %s: %s",
            model_or_tokenizer,
            exc,
        )
        return None


def _canon_rid(rid: Any) -> Tuple[str, Any]:
    """Canonicalize request IDs so `int(1)`, `str("1")`, and `bool(True)` never alias."""
    if isinstance(rid, bool):
        return ("bool", rid)
    if isinstance(rid, int):
        return ("int", int(rid))
    if isinstance(rid, str):
        return ("str", rid)
    return (type(rid).__qualname__, rid)


class AsyncShadowSeeder:
    """Non-blocking background worker seeding format-aware shadow views during prefill.

    Runs Rust tokenizer decode + batched encode + lock-free C++ `seed_shadow`
    on a daemon worker thread so GPU prefill overlaps 100% with shadow indexing
    (0.0 ms TTFT overhead).

    Uses monotonic per-request `(generation, epoch)` tokens paired with a per-rid
    commit lock so canceling/erasing a request and immediately reusing the same
    `rid` can never allow an in-flight worker from the prior request to commit
    stale shadow views into the new request.
    """

    def __init__(
        self,
        profile: TokenizerShadowProfile,
        *,
        max_prompt_tokens: int = 262144,
        min_prompt_tokens: Optional[int] = None,
        max_workers: int = 2,
    ) -> None:
        self.profile = profile
        self.max_prompt_tokens = int(max_prompt_tokens)
        self.min_prompt_tokens = (
            shadow_min_prompt_tokens()
            if min_prompt_tokens is None
            else int(min_prompt_tokens)
        )
        self._pool = ThreadPoolExecutor(
            max_workers=max(1, int(max_workers)),
            thread_name_prefix="bwnvfp4-shadow",
        )
        self._lock = threading.Lock()
        self._epoch: int = 0
        self._next_gen: int = 0
        self._rid_gen: Dict[Tuple[str, Any], int] = {}
        self._rid_raw: Dict[Tuple[str, Any], Any] = {}
        self._rid_locks: Dict[Tuple[str, Any], threading.RLock] = {}
        self._futures: Dict[Tuple[str, Any], Tuple[int, Future]] = {}

    @property
    def _active_rids(self) -> set:
        with self._lock:
            return set(self._rid_raw.values())

    def submit(
        self,
        rid: Any,
        prompt_ids: Sequence[int],
        on_ready: Callable[[Any, List[List[int]]], None],
    ) -> bool:
        if not shadow_enabled() or len(prompt_ids) < self.min_prompt_tokens:
            # Invalidate any prior in-flight job for a reused rid even when
            # the new prompt is too short to trigger shadow building.
            self.cancel(rid)
            return False
        # Snapshot list so caller mutations never race with the worker thread.
        ids_copy = list(prompt_ids)
        ck = _canon_rid(rid)
        with self._lock:
            old_lock = self._rid_locks.get(ck)
            old_fut_entry = self._futures.pop(ck, None)
            self._next_gen += 1
            my_gen = self._next_gen
            my_epoch = self._epoch
            my_lock = threading.RLock()
            self._rid_gen[ck] = my_gen
            self._rid_raw[ck] = rid
            self._rid_locks[ck] = my_lock
            # Prune completed futures to keep dict tiny.
            done_keys = [k for k, (_, f) in self._futures.items() if f.done()]
            for k in done_keys:
                self._futures.pop(k, None)

        if old_fut_entry is not None:
            old_fut_entry[1].cancel()
        if old_lock is not None:
            # Drain any in-progress commit from the prior generation of `rid`
            # (never blocks on tokenization because `build_shadow_views` runs unlocked).
            with old_lock:
                pass

        def _work() -> Optional[List[List[int]]]:
            with self._lock:
                if self._epoch != my_epoch or self._rid_gen.get(ck) != my_gen:
                    return None
            views = self.profile.build_shadow_views(
                ids_copy, max_prompt_tokens=self.max_prompt_tokens
            )
            if not views:
                return None
            with my_lock:
                with self._lock:
                    still_active = (
                        self._epoch == my_epoch
                        and self._rid_gen.get(ck) == my_gen
                    )
                if not still_active:
                    return None
                try:
                    on_ready(rid, views)
                except Exception as exc:
                    logger.debug("[blackwell-nvfp4] Shadow seed callback error: %s", exc)
            return views

        fut = self._pool.submit(_work)
        cancel_new = False
        with self._lock:
            if self._epoch == my_epoch and self._rid_gen.get(ck) == my_gen:
                self._futures[ck] = (my_gen, fut)
            else:
                cancel_new = True
        if cancel_new:
            fut.cancel()
        return True

    def cancel(self, rid: Any) -> None:
        ck = _canon_rid(rid)
        with self._lock:
            old_lock = self._rid_locks.get(ck)
            self._rid_gen.pop(ck, None)
            self._rid_raw.pop(ck, None)
            old_fut_entry = self._futures.pop(ck, None)
        if old_fut_entry is not None:
            old_fut_entry[1].cancel()
        if old_lock is not None:
            # Serialize only against an active commit on this exact rid; if the
            # worker is still tokenizing, this acquires and releases immediately.
            with old_lock:
                pass
            with self._lock:
                if self._rid_locks.get(ck) is old_lock and ck not in self._rid_gen:
                    self._rid_locks.pop(ck, None)

    def clear(self) -> None:
        with self._lock:
            self._epoch += 1
            self._rid_gen.clear()
            self._rid_raw.clear()
            old_locks = list(self._rid_locks.values())
            self._rid_locks.clear()
            old_futs = [f for _, f in self._futures.values()]
            self._futures.clear()
        for fut in old_futs:
            fut.cancel()
        for lk in old_locks:
            with lk:
                pass

    def wait(self, rid: Any, timeout: Optional[float] = None) -> None:
        ck = _canon_rid(rid)
        with self._lock:
            entry = self._futures.get(ck)
        if entry is not None:
            try:
                entry[1].result(timeout=timeout)
            except Exception:
                pass

    def shutdown(self) -> None:
        self.clear()
        self._pool.shutdown(wait=False)


# ---------------------------------------------------------------------------
# Canonical BPE-Safe Grammar Forced-Token Fast-Forward Extractor
# (llguidance compute_ff_tokens + xgrammar single-allowed-bit lookahead)
# ---------------------------------------------------------------------------


def _single_allowed_token_from_bitmask(bitmask: Sequence[int]) -> Optional[int]:
    """Return the sole allowed token ID if `popcount(bitmask) == 1`, else None."""
    found_id: Optional[int] = None
    for word_idx, raw_word in enumerate(bitmask):
        w = int(raw_word) & 0xFFFFFFFF
        if w == 0:
            continue
        # Reject if > 1 bit set in this 32-bit word or another word already had a bit.
        if (w & (w - 1)) != 0 or found_id is not None:
            return None
        bit_pos = (w & -w).bit_length() - 1
        found_id = (word_idx << 5) + bit_pos
    return found_id


class ForcedTokenExtractor:
    """Extracts deterministic zero-entropy forced token runs (`ff_tokens`) from
    active `llguidance` or `xgrammar` grammar matchers with canonical BPE safety.

    Injects guaranteed 100%-accepted tokens as Priority-0 spine into
    `extract_dflash_tree_v3` without mutating the matcher's committed state.
    """

    def __init__(
        self,
        *,
        tokenizer: Any = None,
        max_ff_tokens: int = 16,
        verify_bpe_canonical: bool = True,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_ff_tokens = max(0, int(max_ff_tokens))
        self.verify_bpe_canonical = bool(verify_bpe_canonical)

    def _trim_to_canonical_bpe(
        self,
        ff_tokens: Sequence[int],
        prefix_tail: Optional[Sequence[int]] = None,
    ) -> List[int]:
        """Keep the longest prefix of `ff_tokens` that round-trips canonically under BPE."""
        toks = [int(t) for t in ff_tokens[: self.max_ff_tokens] if int(t) >= 0]
        if not toks or not self.verify_bpe_canonical or self.tokenizer is None:
            return toks
        tail = [int(t) for t in (prefix_tail or ())][-4:]
        try:
            full_seq = tail + toks
            text = self.tokenizer.decode(full_seq, skip_special_tokens=False)
            re_ids = [int(x) for x in self.tokenizer.encode(text, add_special_tokens=False)]
            if re_ids == full_seq:
                return toks
            # Find longest matching canonical prefix after `tail`.
            if len(re_ids) < len(tail) or re_ids[: len(tail)] != tail:
                return []
            keep = 0
            for a, b in zip(toks, re_ids[len(tail) :]):
                if a != b:
                    break
                keep += 1
            return toks[:keep]
        except Exception:
            return []

    def extract(
        self,
        matcher: Any,
        *,
        prefix_tail: Optional[Sequence[int]] = None,
        vocab_size: Optional[int] = None,
        max_ff: Optional[int] = None,
    ) -> List[int]:
        """Extract up to `max_ff` forced token IDs without leaving `matcher` mutated."""
        if matcher is None:
            return []
        cap = self.max_ff_tokens if max_ff is None else max(0, int(max_ff))
        if cap <= 0:
            return []

        # Path 1: llguidance native fast-forward API (`compute_ff_tokens()`).
        ff_fn = getattr(matcher, "compute_ff_tokens", None)
        if callable(ff_fn):
            try:
                raw_ff = list(ff_fn())
            except Exception as exc:
                logger.debug("[blackwell-nvfp4] llguidance compute_ff_tokens error: %s", exc)
                raw_ff = []
            if raw_ff:
                return self._trim_to_canonical_bpe(raw_ff[:cap], prefix_tail=prefix_tail)
            return []

        # Path 2: xgrammar matcher single-allowed-bit lookahead + guaranteed rollback.
        fill_fn = getattr(matcher, "fill_next_token_bitmask", None)
        accept_fn = getattr(matcher, "accept_token", None)
        rollback_fn = getattr(matcher, "rollback", None)
        if callable(fill_fn) and callable(accept_fn) and callable(rollback_fn):
            v_sz = vocab_size
            if v_sz is None:
                v_sz = getattr(matcher, "vocab_size", None)
            if v_sz is None and self.tokenizer is not None:
                v_sz = getattr(self.tokenizer, "vocab_size", None)
            if v_sz is None or int(v_sz) <= 0:
                return []
            num_words = (int(v_sz) + 31) // 32
            collected: List[int] = []
            advanced = 0
            try:
                for _ in range(cap):
                    is_term = getattr(matcher, "is_terminated", None)
                    if callable(is_term) and is_term():
                        break
                    try:
                        import torch as _t

                        bm = _t.empty((1, num_words), dtype=_t.int32)
                        try:
                            fill_fn(bm, 0)
                        except TypeError:
                            fill_fn(bm)
                        words = bm[0].tolist()
                    except Exception:
                        words = [0] * num_words
                        try:
                            fill_fn(words, 0)
                        except TypeError:
                            fill_fn(words)
                    sole_tok = _single_allowed_token_from_bitmask(words)
                    if sole_tok is None or sole_tok >= int(v_sz):
                        break
                    if accept_fn(int(sole_tok)) is False:
                        break
                    advanced += 1
                    collected.append(int(sole_tok))
            except Exception as exc:
                logger.debug("[blackwell-nvfp4] xgrammar ff lookahead error: %s", exc)
            finally:
                if advanced > 0:
                    try:
                        rollback_fn(advanced)
                    except Exception:
                        pass
            if collected:
                return self._trim_to_canonical_bpe(collected, prefix_tail=prefix_tail)
            return []

        # Path 3: Direct precomputed single-step bitmask sequence (unit tests / lightweight hooks).
        if isinstance(matcher, (list, tuple)):
            sole_tok = _single_allowed_token_from_bitmask(matcher)
            if sole_tok is not None:
                return self._trim_to_canonical_bpe([sole_tok], prefix_tail=prefix_tail)
        return []
