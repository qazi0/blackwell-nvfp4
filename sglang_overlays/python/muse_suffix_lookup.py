"""Stage-0 zero-cost per-request suffix / prompt-lookup matcher for Muse-Glimmer-1.5.

Maintains a lightweight 3-gram-indexed token history per active request (covering the
full prompt up to `max_prompt_index_tokens` plus all generated output tokens, including
in-flight overlap tokens) to find the longest exact suffix match in ~4-10 us per step.

Three-tier adaptive dispatch state per request:
  - Tier C (K=128 mega-match): bs==1, stage0_streak >= 1, match_len >= 6, cont >= 96
  - Tier A (V=64 pure causal, skip DFlash-2): match_len >= 5, cont >= 32, cooldown == 0
  - Tier B (V=64 Hybrid Branch-0 graft alongside DFlash-2 tree): match_len >= 3
  - Stage 1 (V=64 pure DFlash-2 CandidateSelector tree): no suffix match
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

# 18 bits per token supports vocab up to 262,143 (Muse-Glimmer vocab is 202,048).
_SHIFT1 = 18
_SHIFT2 = 36
_TOKEN_MASK = (1 << 18) - 1
_MAX_POS_PER_3GRAM = 16
_MAX_BACK_MATCH = 64


def _pack3(a: int, b: int, c: int) -> int:
    return ((a & _TOKEN_MASK) << _SHIFT2) | ((b & _TOKEN_MASK) << _SHIFT1) | (c & _TOKEN_MASK)


@dataclass
class RequestSuffixState:
    tokens: List[int] = field(default_factory=list)
    gram3: Dict[int, List[int]] = field(default_factory=dict)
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


class MuseSuffixLookup:
    """Bounded LRU store of per-request suffix matchers."""

    def __init__(
        self,
        *,
        max_requests: int = 256,
        max_prompt_index_tokens: int = 65536,
    ) -> None:
        self.max_requests = int(max_requests)
        self.max_prompt_index_tokens = int(max_prompt_index_tokens)
        self._states: "OrderedDict[str, RequestSuffixState]" = OrderedDict()

    def _get_or_create(self, rid: str) -> RequestSuffixState:
        st = self._states.get(rid)
        if st is not None:
            self._states.move_to_end(rid)
            return st
        st = RequestSuffixState()
        self._states[rid] = st
        while len(self._states) > self.max_requests:
            self._states.popitem(last=False)
        return st

    def erase(self, rid: str) -> None:
        self._states.pop(rid, None)

    def clear(self) -> None:
        self._states.clear()

    def seed_prompt(self, rid: str, prompt_tokens: Sequence[int]) -> None:
        st = self._get_or_create(rid)
        if st.prompt_seeded:
            return
        if len(prompt_tokens) > self.max_prompt_index_tokens:
            tail = prompt_tokens[-self.max_prompt_index_tokens :]
        else:
            tail = prompt_tokens
        st.append_tokens(tail)
        st.prompt_seeded = True

    def sync_request(
        self,
        rid: str,
        prompt_tokens: Sequence[int],
        committed_output_ids: Sequence[int],
        inflight_tokens: Optional[Sequence[int]] = None,
        anchor_token_id: Optional[int] = None,
    ) -> Tuple[RequestSuffixState, bool]:
        """Bring request suffix history up to the exact live token sequence ending at
        `anchor_token_id` (including previous step's in-flight overlap tokens).

        Returns `(state, aligned)` where `aligned` is True iff the state's last token
        matches `anchor_token_id` (or `anchor_token_id` is None).
        """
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
        rid: str,
        *,
        max_draft: int = 63,
        min_match: int = 3,
    ) -> Tuple[int, List[int], int, int]:
        """Find longest exact suffix match ending at the last token of `rid`.

        Returns:
            (best_match_len, continuation_tokens, stage0_cooldown, stage0_streak)
        """
        st = self._states.get(rid)
        if st is None:
            return 0, [], 0, 0
        toks = st.tokens
        n = len(toks)
        if n < 4:
            return 0, [], st.stage0_cooldown, st.stage0_streak

        last_idx = n - 1
        key = _pack3(toks[last_idx - 2], toks[last_idx - 1], toks[last_idx])
        candidates = st.gram3.get(key)
        if not candidates:
            return 0, [], st.stage0_cooldown, st.stage0_streak

        best_len = 0
        best_pos = -1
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
                if best_len >= _MAX_BACK_MATCH:
                    break

        if best_len < min_match or best_pos < 0:
            return 0, [], st.stage0_cooldown, st.stage0_streak

        start = best_pos + 1
        end = min(start + max_draft, n)
        cont = toks[start:end]
        return best_len, cont, st.stage0_cooldown, st.stage0_streak

    def record_outcome(
        self,
        rid: str,
        *,
        mode: str,
        accept_len: int,
        match_len: int = 0,
    ) -> None:
        """Update per-request cooldown and streak based on actual verified acceptance.

        mode in {"tier_d", "tier_c", "tier_a", "tier_b", "stage1", "fallback"}.
        """
        st = self._states.get(rid)
        if st is None:
            return
        if mode in ("tier_a", "tier_c", "tier_d", "tier_e"):
            if accept_len <= 3 and match_len <= 6:
                # Likely a spurious short n-gram match; briefly cool down to Tier B graft.
                st.stage0_cooldown = 2
                st.stage0_streak = 0
            elif accept_len >= 48:
                st.stage0_streak += 1
                st.stage0_cooldown = 0
            elif accept_len >= 16:
                st.stage0_cooldown = 0
                st.stage0_streak = max(st.stage0_streak, 1) if accept_len >= 32 else 0
            else:
                # Edit boundary on a strong match: reset streak but do not block next match.
                st.stage0_streak = 0
                if accept_len <= 2:
                    st.stage0_cooldown = 1
        else:
            if st.stage0_cooldown > 0:
                st.stage0_cooldown -= 1
            if mode == "tier_b" and accept_len >= 16:
                st.stage0_cooldown = 0
                st.stage0_streak = 1
            else:
                st.stage0_streak = 0
