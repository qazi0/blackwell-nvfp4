"""Blackwell SM120a calibrated GPU suffix speculator for stock vLLM (`v1`).

Registers the custom speculative method `"blackwell_suffix"` via vLLM's
official `vllm.v1.worker.gpu.spec_decode.speculator_config.register_speculative_method`
API (zero overlays, frontend-neutral so `vllm-rs` Rust frontend stays active).

Design:
  1. Inherits vLLM's native 100% GPU Triton `SuffixSpeculator` (zero host sync,
     full request history scanning, online `_suffix_observe_kernel` tracking,
     and full `AdaptiveVerificationManager` compatibility).
  2. Fixes stock `SuffixSpeculator`'s cold-start Laplace prior bug
     (`(accepted + 1) / (observed + 2) = 0.50` -> `0.50^k` exponential decay)
     by pre-seeding `accept_stats` with match-length-calibrated Beta priors:
       - `L == 1..2` (noisy single/bigram coincidences): low prior (`0.05..0.15`),
         so `AdaptiveVerificationManager` trims noisy misses immediately on
         fresh code generation (`F_fresh`) for zero regression.
       - `L == 3` (trigram match): moderate prior (`0.70`).
       - `L == 4..6` (verbatim code-edit prefix lock): strong prior (`0.90..0.94`).
       - `L >= 7` (deep verbatim suffix lock): high prior (`0.97..0.98`),
         admitting full `K = 31` / `K = 63` draft windows from step 1 while
         preserving online Bayesian adaptation via `_suffix_observe_kernel`.
  3. Phase 6 Format-Aware Shadow Views + General Sibling-String / Block-Divider
     Anchor Jump + Cursor-Tracked Next-Line Re-Acquisition (zero host sync,
     zero hard-coded tool field names, zero hard-coded vocab IDs, controlled
     by `BLACKWELL_TURBO_SUFFIX_SHADOW=1/0`):
       - Asynchronous Rust fast-tokenizer shadow views (`json_escaped`,
         `diff_space`, `diff_minus`, `diff_plus`) encoded during prefill
         (0.0 ms TTFT overhead) and ingested into vLLM's GPU `corpus` + `table`
         via `_suffix_ingest_kernel` (raw prompt retains strict tie priority).
       - Lightweight zero-sync GPU Triton post-pass tracking long copied spans
         (>= 20 tokens) for general RFC 8259 sibling-string / block-divider
         Step-0 jumps plus bounded (`max 2` miss backoff) cursor-tracked
         next-line re-acquisition after localized edits.
"""

from __future__ import annotations

import logging
import os
import threading
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

_REGISTERED = False

# Bucket layout matches vllm.v1.worker.gpu.spec_decode.suffix.speculator._len_bucket:
#   0: L==1, 1: L==2, 2: L==3, 3: L==4, 4: L==5, 5: L==6,
#   6: 7<=L<=10, 7: 11<=L<=20, 8: L>=21
# Each entry is (accepted_prior, observed_prior) -> conf = (acc + 1) / (obs + 2).
_CALIBRATED_LENGTH_PRIORS: List[Tuple[int, int]] = [
    (0, 18),   # L == 1   -> 0.050 (trim noisy 1-gram hits on fresh gen)
    (2, 18),   # L == 2   -> 0.150 (trim noisy bigram hits on fresh gen)
    (13, 18),  # L == 3   -> 0.700 (moderate trigram lock)
    (26, 28),  # L == 4   -> 0.900 (verbatim edit lock)
    (36, 38),  # L == 5   -> 0.925
    (46, 48),  # L == 6   -> 0.940
    (62, 63),  # 7..10    -> 0.969 (deep verbatim lock: 0.969^31 = 0.38)
    (96, 97),  # 11..20   -> 0.980 (0.980^31 = 0.53, 0.980^63 = 0.28)
    (97, 98),  # 21+      -> 0.980 (full draft window admitted immediately)
]

_MAX_MARKER_PATTERNS = 8
_MAX_MARKER_LEN = 4
_TR_NUM_ROWS = 49152
_TR_DEG = 8


def _token_recycling_enabled() -> bool:
    return os.environ.get("BLACKWELL_TURBO_TOKEN_RECYCLING", "1").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _resolve_effective_draft_cap(
    configured_k: int,
    num_speculative_tokens: Optional[int],
    drafts_width: Optional[int] = None,
) -> int:
    """Compute runtime draft cap <= configured max K and <= returned draft width."""
    cap = max(0, int(configured_k))
    if num_speculative_tokens is not None:
        cap = min(cap, max(0, int(num_speculative_tokens)))
    if drafts_width is not None:
        cap = min(cap, max(0, int(drafts_width)))
    return cap


class _VllmShadowQueue:
    """Generation-tagged async shadow view queue for vLLM slot reuse and resets.

    Tags every submitted shadow job with `(req_index, slot_gen, store_epoch)`.
    If a slot is reused via `add_request(req_index, ...)` or `reset_state()`
    runs while tokenization is in flight, stale shadow views are discarded on
    both callback arrival and GPU ingestion drain.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._epoch: int = 0
        self._slot_gen: Dict[int, int] = {}
        self._ready: Deque[Tuple[int, int, int, List[List[int]]]] = deque()

    @property
    def epoch(self) -> int:
        with self._lock:
            return self._epoch

    def _purge_slot_locked(self, req_index: int) -> None:
        if not self._ready:
            return
        self._ready = deque(
            item for item in self._ready if item[0] != req_index
        )

    def invalidate_slot(
        self, req_index: int, seeder: Optional[Any] = None
    ) -> None:
        idx = int(req_index)
        if seeder is not None:
            seeder.cancel(idx)
        with self._lock:
            self._slot_gen[idx] = self._slot_gen.get(idx, 0) + 1
            self._purge_slot_locked(idx)

    def submit_slot(
        self,
        seeder: Any,
        req_index: int,
        prompt_ids: Sequence[int],
    ) -> bool:
        idx = int(req_index)
        # Cancel any prior in-flight worker on this slot first (drains any
        # active commit for the previous occupant without waiting on tokenization).
        seeder.cancel(idx)
        with self._lock:
            slot_gen = self._slot_gen.get(idx, 0) + 1
            self._slot_gen[idx] = slot_gen
            epoch = self._epoch
            self._purge_slot_locked(idx)

        def _on_ready(
            _rid: Any,
            views: List[List[int]],
            _idx: int = idx,
            _gen: int = slot_gen,
            _ep: int = epoch,
        ) -> None:
            with self._lock:
                if self._epoch != _ep or self._slot_gen.get(_idx) != _gen:
                    return
                self._ready.append((_idx, _gen, _ep, views))

        return bool(seeder.submit(idx, prompt_ids, _on_ready))

    def reset(self, seeder: Optional[Any] = None) -> None:
        with self._lock:
            self._epoch += 1
            self._slot_gen.clear()
            self._ready.clear()
        if seeder is not None:
            seeder.clear()
        with self._lock:
            self._ready.clear()

    def drain_valid(self) -> List[List[int]]:
        """Pop all queued views belonging to still-current `(slot_gen, epoch)` pairs."""
        valid: List[List[int]] = []
        with self._lock:
            cur_ep = self._epoch
            while self._ready:
                idx, gen, ep, views = self._ready.popleft()
                if ep == cur_ep and self._slot_gen.get(idx) == gen:
                    valid.extend(views)
        return valid

    def pending_count(self) -> int:
        with self._lock:
            return len(self._ready)


def _seed_calibrated_priors(accept_stats: torch.Tensor) -> None:
    """Populate `accept_stats [2 * 9, K, 2]` with match-length-calibrated Beta priors."""
    if accept_stats.ndim != 3 or accept_stats.shape[2] != 2:
        return
    num_buckets = int(accept_stats.shape[0])
    n_priors = len(_CALIBRATED_LENGTH_PRIORS)
    # Build on CPU once and copy to device to avoid per-bucket CUDA launches.
    init_cpu = torch.zeros(accept_stats.shape, dtype=accept_stats.dtype)
    for src_offset in (0, n_priors):
        if src_offset + n_priors > num_buckets:
            break
        for b_idx, (acc, obs) in enumerate(_CALIBRATED_LENGTH_PRIORS):
            init_cpu[src_offset + b_idx, :, 0] = acc
            init_cpu[src_offset + b_idx, :, 1] = obs
    accept_stats.copy_(init_cpu.to(device=accept_stats.device))


def _pack_marker_table(
    patterns: List[List[int]], device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Pack up to 8 short token patterns into fixed `[8, 4]` int32 GPU tensors."""
    pat_cpu = torch.full(
        (_MAX_MARKER_PATTERNS, _MAX_MARKER_LEN), -1, dtype=torch.int32
    )
    len_cpu = torch.zeros((_MAX_MARKER_PATTERNS,), dtype=torch.int32)
    count = 0
    for p in patterns:
        if 0 < len(p) <= _MAX_MARKER_LEN and count < _MAX_MARKER_PATTERNS:
            for j, tid in enumerate(p):
                pat_cpu[count, j] = int(tid)
            len_cpu[count] = len(p)
            count += 1
    return pat_cpu.to(device=device), len_cpu.to(device=device), count


def _build_anchor_cursor_triton_kernel():
    """Lazily define zero-sync GPU Triton post-pass for general anchor + cursor jumps."""
    import triton
    import triton.language as tl

    @triton.jit
    def _bw_anchor_cursor_kernel(
        token_ids_ptr,  # *int32 [max_num_reqs, token_ids_stride]
        token_ids_stride,
        idx_mapping_ptr,  # *int32 [B]
        total_len_ptr,  # *int32 [max_num_reqs]
        prompt_len_ptr,  # *int32 [max_num_reqs]
        num_sampled_ptr,  # *int32 [B]
        last_sampled_ptr,  # *int64 [max_num_reqs]
        scratch_ptr,  # *int64 [B, scratch_stride]
        scratch_stride,
        num_blocks,
        Lp1,
        drafts_ptr,  # *int64 [B, K] (in/out)
        num_valid_ptr,  # *int32 [B] (in/out)
        conf_ptr,  # *fp32 [B, K] (in/out)
        last_bucket_ptr,  # *int32 [max_num_reqs]
        # Per-request GPU state [max_num_reqs]
        span_start_ptr,
        span_len_ptr,
        span_miss_ptr,
        last_json_open_ptr,
        anchor_start_ptr,
        anchor_end_ptr,
        anchor_consumed_ptr,
        cursor_pos_ptr,
        cursor_last_len_ptr,
        cursor_misses_ptr,
        last_was_cursor_ptr,
        # Tokenizer-derived marker tables (zero hard-coded field names)
        json_pat_ptr,  # *int32 [8, 4]
        json_len_ptr,  # *int32 [8]
        num_json_pats,
        div_pat_ptr,  # *int32 [8, 4]
        div_len_ptr,  # *int32 [8]
        num_div_pats,
        nl_mask_ptr,  # *uint8 [nl_mask_len]
        nl_mask_len,
        nl_pair0_a,
        nl_pair0_b,
        drafts_stride,
        conf_stride,
        max_draft_len,
        ADAPTIVE: tl.constexpr,
        K: tl.constexpr,
        K_PO2: tl.constexpr,
        NB_PO2: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        req = tl.load(idx_mapping_ptr + b).to(tl.int64)
        seq_len = tl.load(total_len_ptr + req).to(tl.int64)
        prompt_len = tl.load(prompt_len_ptr + req).to(tl.int64)
        nsamp = tl.load(num_sampled_ptr + b).to(tl.int64)
        if (nsamp <= 0) | (seq_len < 4):
            return

        row = token_ids_ptr + req * token_ids_stride
        last_tok = tl.load(last_sampled_ptr + req).to(tl.int64)
        cur_valid = tl.load(num_valid_ptr + b).to(tl.int32)

        # Read local match length & position already computed by _suffix_local_scan_kernel.
        nb = tl.arange(0, NB_PO2).to(tl.int64)
        l_score = tl.max(
            tl.load(scratch_ptr + b * scratch_stride + nb, mask=nb < num_blocks, other=0),
            axis=0,
        )
        l_len = l_score // Lp1
        l_pos = l_score - l_len * Lp1

        # Bucket encodes source * 9 + len_bucket; len_bucket >= 2 => match_len >= 3.
        lbucket = tl.load(last_bucket_ptr + req).to(tl.int32)
        len_bkt = lbucket % 9
        has_strong_hit = (cur_valid > 0) & (
            (l_len >= 3) | ((lbucket >= 0) & (len_bkt >= 2))
        )

        # Load per-request anchor and cursor state.
        span_start = tl.load(span_start_ptr + req).to(tl.int64)
        span_len = tl.load(span_len_ptr + req).to(tl.int64)
        span_miss = tl.load(span_miss_ptr + req).to(tl.int32)
        last_jopen = tl.load(last_json_open_ptr + req).to(tl.int64)
        anc_start = tl.load(anchor_start_ptr + req).to(tl.int64)
        anc_end = tl.load(anchor_end_ptr + req).to(tl.int64)
        anc_consumed = tl.load(anchor_consumed_ptr + req).to(tl.int32)
        cpos = tl.load(cursor_pos_ptr + req).to(tl.int64)
        clast_len = tl.load(cursor_last_len_ptr + req).to(tl.int64)
        cmisses = tl.load(cursor_misses_ptr + req).to(tl.int32)
        last_was_cur = tl.load(last_was_cursor_ptr + req).to(tl.int32)

        # Update cursor miss counter from previous step's acceptance.
        was_cur = last_was_cur != 0
        cmisses = tl.where(was_cur, tl.where(nsamp <= 1, cmisses + 1, 0), cmisses)
        last_was_cur = tl.where(was_cur, 0, last_was_cur)
        cpos = tl.where((cpos >= 0) & (nsamp > 1), cpos + (nsamp - 1), cpos)

        # Promote active copied span on multi-token accepted burst ONLY when
        # previous step was a suffix hit (nsamp >= 2 implies draft acceptance).
        matched_end = seq_len - 1
        do_promote = (
            (span_start >= prompt_len)
            & (nsamp >= 2)
            & (matched_end > span_start)
            & (span_miss == 0)
        )
        new_slen = tl.where(do_promote, matched_end - span_start, span_len)
        span_len = new_slen
        promote_anc = do_promote & (span_len >= 20)
        anc_consumed = tl.where(
            promote_anc & (anc_start != span_start), 0, anc_consumed
        )
        anc_start = tl.where(promote_anc, span_start, anc_start)
        anc_end = tl.where(promote_anc, matched_end, anc_end)

        # Check recent RFC 8259 JSON key-value open boundary & block-divider triggers at tip.
        scan_steps = tl.minimum(nsamp, 8)
        tip_is_json_open = tl.full((), 0, dtype=tl.int32)
        j_iota = tl.arange(0, 4).to(tl.int64)
        for off in tl.static_range(8):
            in_off = off < scan_steps
            end_pos = seq_len - (scan_steps - 1 - off)
            for pi in tl.static_range(8):
                plen = tl.load(json_len_ptr + pi, mask=(pi < num_json_pats), other=0).to(tl.int64)
                valid_p = in_off & (pi < num_json_pats) & (plen > 0) & (end_pos >= plen)
                j_m = valid_p & (j_iota < plen)
                t_got = tl.load(
                    row + (end_pos - plen) + j_iota, mask=j_m, other=-1
                ).to(tl.int32)
                t_exp = tl.load(
                    json_pat_ptr + pi * 4 + j_iota, mask=j_m, other=-1
                ).to(tl.int32)
                n_mismatch = tl.sum(
                    tl.where(j_m & (t_got != t_exp), 1, 0), axis=0
                )
                hit_p = valid_p & (n_mismatch == 0)
                last_jopen = tl.where(hit_p, end_pos, last_jopen)
                tip_is_json_open = tl.where(
                    hit_p & (end_pos == seq_len), 1, tip_is_json_open
                )

        tip_is_divider = tl.full((), 0, dtype=tl.int32)
        for pi in tl.static_range(8):
            plen = tl.load(div_len_ptr + pi, mask=(pi < num_div_pats), other=0).to(tl.int64)
            valid_p = (pi < num_div_pats) & (plen > 0) & (seq_len >= plen)
            j_m = valid_p & (j_iota < plen)
            t_got = tl.load(
                row + (seq_len - plen) + j_iota, mask=j_m, other=-1
            ).to(tl.int32)
            t_exp = tl.load(
                div_pat_ptr + pi * 4 + j_iota, mask=j_m, other=-1
            ).to(tl.int32)
            n_mismatch = tl.sum(tl.where(j_m & (t_got != t_exp), 1, 0), axis=0)
            tip_is_divider = tl.where(valid_p & (n_mismatch == 0), 1, tip_is_divider)

        # Mechanism 2: General sibling-string / block-divider Step-0 jump.
        k_iota = tl.arange(0, K_PO2).to(tl.int64)
        k_mask = k_iota < K
        zero64 = tl.full((), 0, dtype=tl.int64)
        k64 = tl.full((), K, dtype=tl.int64)
        eff_cap = tl.minimum(tl.maximum(zero64 + max_draft_len, zero64), k64)
        write_mask = k_mask & (k_iota < eff_cap)
        gap = seq_len - anc_end
        can_anc = (
            (anc_consumed == 0)
            & (anc_start >= prompt_len)
            & (anc_end > anc_start)
            & (eff_cap > 0)
        )
        fire_div = (tip_is_divider == 1) & (gap >= 1) & (gap <= 48)
        fire_json = (tip_is_json_open == 1) & (gap >= 2) & (gap <= 32)
        fire_anc = can_anc & (fire_div | fire_json)
        jumped = tl.full((), 0, dtype=tl.int32)
        if fire_anc:
            anc_consumed = tl.full((), 1, dtype=tl.int32)
            # Skip any leading newline captured from `<<<<<<< SEARCH\n` when
            # triggered by a newline-terminated divider (`=======\n`).
            eff_start = anc_start
            if (tip_is_divider == 1) & (nl_mask_len > 0) & (eff_start < anc_end):
                t0 = tl.load(row + eff_start).to(tl.int32)
                t0_in = (t0 >= 0) & (t0 < nl_mask_len)
                t0_nl = tl.load(
                    nl_mask_ptr + tl.where(t0_in, t0, 0), mask=t0_in, other=0
                ).to(tl.int32)
                eff_start = tl.where(t0_nl == 1, eff_start + 1, eff_start)
            avail = tl.minimum(anc_end - eff_start, eff_cap)
            if avail > 0:
                j_ok = write_mask & (k_iota < avail)
                j_tok = tl.load(
                    row + eff_start + k_iota, mask=j_ok, other=last_tok
                ).to(tl.int64)
                out_tok = tl.where(j_ok, j_tok, last_tok)
                tl.store(
                    drafts_ptr + b * drafts_stride + k_iota,
                    out_tok,
                    mask=write_mask,
                )
                tl.store(num_valid_ptr + b, avail.to(tl.int32))
                if ADAPTIVE:
                    cval = tl.where(j_ok, 0.98, 0.0).to(tl.float32)
                    tl.store(
                        conf_ptr + b * conf_stride + k_iota,
                        cval,
                        mask=write_mask,
                    )
                cpos = eff_start
                clast_len = seq_len
                cmisses = tl.full((), 0, dtype=tl.int32)
                last_was_cur = tl.full((), 0, dtype=tl.int32)
                span_len = tl.full((), 0, dtype=tl.int64)
                span_start = tl.full((), -1, dtype=tl.int64)
                jumped = tl.full((), 1, dtype=tl.int32)

        # Update span tracker and local cursor on normal suffix hit.
        if (jumped == 0) & has_strong_hit:
            est_ml = tl.where(l_len >= 3, l_len, 4)
            out_cand = seq_len - est_ml
            snap_ok = (
                (last_jopen >= prompt_len)
                & (last_jopen <= out_cand)
                & ((out_cand - last_jopen) <= 6)
            )
            snapped = tl.where(snap_ok, last_jopen, out_cand)
            init_span = (span_len == 0) & (snapped >= prompt_len)
            cont_span = (span_len > 0) & (span_start >= prompt_len)
            span_start = tl.where(init_span, snapped, span_start)
            span_len = tl.where(
                init_span,
                seq_len - snapped,
                tl.where(cont_span, seq_len - span_start, span_len),
            )
            span_miss = tl.full((), 0, dtype=tl.int32)
            prom_hit = (span_len >= 20) & (span_start >= prompt_len)
            anc_consumed = tl.where(
                prom_hit & (anc_start != span_start), 0, anc_consumed
            )
            anc_start = tl.where(prom_hit, span_start, anc_start)
            anc_end = tl.where(prom_hit, seq_len, anc_end)

            upd_cur = ((l_len >= 12) & (span_len >= 16)) | ((cpos >= 0) & (l_len >= 3))
            cpos = tl.where(upd_cur, l_pos - 1, cpos)
            clast_len = tl.where(upd_cur, seq_len, clast_len)
            cmisses = tl.where(upd_cur, 0, cmisses)
            last_was_cur = tl.where(upd_cur, 0, last_was_cur)
        elif jumped == 0:
            span_miss = span_miss + 1
            reset_sp = span_miss > 8
            span_len = tl.where(reset_sp, 0, span_len)
            span_start = tl.where(reset_sp, -1, span_start)

            # Mechanism 3: Cursor-tracked next-line re-acquisition on local miss
            # (bounded max 2 misses so fresh code gen pays zero overhead).
            can_cur = (
                (cur_valid == 0)
                & (eff_cap > 0)
                & (cpos >= 0)
                & (cmisses < 2)
                & ((seq_len - clast_len) <= 128)
                & (nl_mask_len > 0)
            )
            if can_cur:
                t_last = tl.load(row + (seq_len - 1)).to(tl.int32)
                t_prev = tl.load(row + (seq_len - 2)).to(tl.int32)
                t_prev2 = tl.load(row + (seq_len - 3)).to(tl.int32)
                last_in = (t_last >= 0) & (t_last < nl_mask_len)
                prev_in = (t_prev >= 0) & (t_prev < nl_mask_len)
                last_is_nl = tl.load(
                    nl_mask_ptr + tl.where(last_in, t_last, 0), mask=last_in, other=0
                ).to(tl.int32)
                last_is_nl = tl.where(
                    (nl_pair0_a >= 0) & (t_prev == nl_pair0_a) & (t_last == nl_pair0_b),
                    1,
                    last_is_nl,
                )
                prev_is_nl = tl.load(
                    nl_mask_ptr + tl.where(prev_in, t_prev, 0), mask=prev_in, other=0
                ).to(tl.int32)
                prev_is_nl = tl.where(
                    (nl_pair0_a >= 0) & (t_prev2 == nl_pair0_a) & (t_prev == nl_pair0_b),
                    1,
                    prev_is_nl,
                )

                cbuf_lim = seq_len - 3
                jump_pos = tl.full((), -1, dtype=tl.int64)
                jump_conf = tl.full((), 0.90, dtype=tl.float32)

                # Vectorized 128-token forward window scan (zero dynamic while-loops!).
                w_iota = tl.arange(0, 128).to(tl.int64)
                # Case 3A: 2-token re-acquire [nl, cur_tok] (catches 1..N line deletions).
                if (prev_is_nl == 1) & (cpos + 1 < cbuf_lim):
                    p_lo = tl.maximum(cpos, 1)
                    p_vec = p_lo + w_iota
                    p_m = p_vec < cbuf_lim
                    tok_p = tl.load(row + p_vec, mask=p_m, other=-1).to(tl.int32)
                    tok_pm1 = tl.load(row + (p_vec - 1), mask=p_m, other=-1).to(tl.int32)
                    pm1_in = p_m & (tok_pm1 >= 0) & (tok_pm1 < nl_mask_len)
                    pm1_nl = tl.load(
                        nl_mask_ptr + tl.where(pm1_in, tok_pm1, 0), mask=pm1_in, other=0
                    ).to(tl.int32)
                    hit3a = p_m & (tok_p == t_last) & ((pm1_nl == 1) | (tok_pm1 == t_prev))
                    first3a = tl.min(tl.where(hit3a, p_vec, cbuf_lim), axis=0)
                    found3a = first3a < cbuf_lim
                    jump_pos = tl.where(found3a, first3a, jump_pos)
                    jump_conf = tl.where(found3a, 0.94, jump_conf)

                # Case 3B: 1-token Step-0 jump right after finishing an edited line
                # (single-shot inside an active replacement block).
                if (
                    (jump_pos < 0)
                    & (cmisses == 0)
                    & (anc_consumed == 1)
                    & (last_is_nl == 1)
                    & (cpos + 1 < cbuf_lim)
                ):
                    p_vec = (cpos + 1) + w_iota
                    p_m = p_vec < cbuf_lim
                    tok_p = tl.load(row + p_vec, mask=p_m, other=-1).to(tl.int32)
                    hit3b = p_m & (tok_p == t_last)
                    first3b = tl.min(tl.where(hit3b, p_vec, cbuf_lim), axis=0)
                    found3b = first3b < cbuf_lim
                    jump_pos = tl.where(found3b, first3b, jump_pos)
                    jump_conf = tl.where(found3b, 0.90, jump_conf)

                if (jump_pos >= 0) & (jump_pos + 1 < cbuf_lim):
                    avail = tl.minimum(cbuf_lim - (jump_pos + 1), eff_cap)
                    if avail > 0:
                        j_ok = write_mask & (k_iota < avail)
                        j_tok = tl.load(
                            row + (jump_pos + 1) + k_iota, mask=j_ok, other=last_tok
                        ).to(tl.int64)
                        out_tok = tl.where(j_ok, j_tok, last_tok)
                        tl.store(
                            drafts_ptr + b * drafts_stride + k_iota,
                            out_tok,
                            mask=write_mask,
                        )
                        tl.store(num_valid_ptr + b, avail.to(tl.int32))
                        if ADAPTIVE:
                            cval = tl.where(j_ok, jump_conf, 0.0).to(tl.float32)
                            tl.store(
                                conf_ptr + b * conf_stride + k_iota,
                                cval,
                                mask=write_mask,
                            )
                        cpos = jump_pos
                        last_was_cur = tl.full((), 1, dtype=tl.int32)

        # Store updated per-request GPU state.
        tl.store(span_start_ptr + req, span_start.to(tl.int32))
        tl.store(span_len_ptr + req, span_len.to(tl.int32))
        tl.store(span_miss_ptr + req, span_miss.to(tl.int32))
        tl.store(last_json_open_ptr + req, last_jopen.to(tl.int32))
        tl.store(anchor_start_ptr + req, anc_start.to(tl.int32))
        tl.store(anchor_end_ptr + req, anc_end.to(tl.int32))
        tl.store(anchor_consumed_ptr + req, anc_consumed.to(tl.int32))
        tl.store(cursor_pos_ptr + req, cpos.to(tl.int32))
        tl.store(cursor_last_len_ptr + req, clast_len.to(tl.int32))
        tl.store(cursor_misses_ptr + req, cmisses.to(tl.int32))
        tl.store(last_was_cursor_ptr + req, last_was_cur.to(tl.int32))

    return _bw_anchor_cursor_kernel


def _build_token_recycling_triton_kernel():
    """Zero-sync < 2 MB GPU Token Recycling update + miss fallback kernels for vLLM.

    Split into:
      1. `_bw_token_recycling_update_kernel[(1,)]`: single-program serialized update
         eliminating cross-CTA data races on `(keys_ptr[slot], adj_ptr[slot])`.
      2. `_bw_token_recycling_draft_kernel[(num_reqs,)]`: parallel read-only drafting.

    Both kernels use bit-exact unsigned 64-bit SplitMix64 matching CUDA
    `spec_tree::hash_tok_slot` so `observe_target_topk` (CUDA) and Triton share
    identical table rows.
    """
    import triton
    import triton.language as tl

    @triton.jit
    def _bw_token_recycling_update_kernel(
        token_ids_ptr,  # *int32 [max_num_reqs, token_ids_stride]
        token_ids_stride,
        idx_mapping_ptr,  # *int32 [B]
        total_len_ptr,  # *int32 [max_num_reqs]
        num_sampled_ptr,  # *int32 [B]
        adj_ptr,  # *int32 [TR_ROWS, 8] (in/out)
        keys_ptr,  # *int32 [TR_ROWS] (in/out)
        num_reqs,  # runtime int32 B
        TR_ROWS: tl.constexpr,
    ):
        # Single CTA (1,) updates sequentially across batch requests -> zero data races.
        c_init = tl.full((), 0x243F6A8885A308D3, dtype=tl.uint64)
        c_inc = tl.full((), 0x9E3779B97F4A7C15, dtype=tl.uint64)
        c_mul1 = tl.full((), 0xBF58476D1CE4E5B9, dtype=tl.uint64)
        c_mul2 = tl.full((), 0x94D049BB133111EB, dtype=tl.uint64)
        c_rows = tl.full((), TR_ROWS, dtype=tl.uint64)

        for b in range(num_reqs):
            b64 = b.to(tl.int64)
            req = tl.load(idx_mapping_ptr + b64).to(tl.int64)
            seq_len = tl.load(total_len_ptr + req).to(tl.int64)
            nsamp = tl.load(num_sampled_ptr + b64).to(tl.int64)
            if (nsamp > 0) & (seq_len >= 2):
                row = token_ids_ptr + req * token_ids_stride
                up_steps = tl.minimum(nsamp, tl.minimum(seq_len - 1, 8))
                for off in tl.static_range(8):
                    if off < up_steps:
                        # Iterate chronologically (oldest -> newest) so the newest
                        # observed transition always lands at rank 0 (adj[slot, 0]).
                        pos = seq_len - up_steps + off
                        prev_tok = tl.load(row + (pos - 1)).to(tl.int64)
                        next_tok = tl.load(row + pos).to(tl.int32)
                        if prev_tok >= 0:
                            x = prev_tok.to(tl.uint64) + c_init + c_inc
                            x = (x ^ (x >> 30)) * c_mul1
                            x = (x ^ (x >> 27)) * c_mul2
                            x = x ^ (x >> 31)
                            slot = (x % c_rows).to(tl.int64)
                            old_key = tl.load(keys_ptr + slot).to(tl.int64)
                            if old_key != prev_tok:
                                tl.store(keys_ptr + slot, prev_tok.to(tl.int32))
                                tl.store(adj_ptr + slot * 8 + 0, next_tok)
                                tl.store(adj_ptr + slot * 8 + 1, -1)
                                tl.store(adj_ptr + slot * 8 + 2, -1)
                                tl.store(adj_ptr + slot * 8 + 3, -1)
                                tl.store(adj_ptr + slot * 8 + 4, -1)
                                tl.store(adj_ptr + slot * 8 + 5, -1)
                                tl.store(adj_ptr + slot * 8 + 6, -1)
                                tl.store(adj_ptr + slot * 8 + 7, -1)
                            else:
                                c0 = tl.load(adj_ptr + slot * 8 + 0).to(tl.int32)
                                if c0 != next_tok:
                                    c1 = tl.load(adj_ptr + slot * 8 + 1).to(tl.int32)
                                    c2 = tl.load(adj_ptr + slot * 8 + 2).to(tl.int32)
                                    c3 = tl.load(adj_ptr + slot * 8 + 3).to(tl.int32)
                                    c4 = tl.load(adj_ptr + slot * 8 + 4).to(tl.int32)
                                    c5 = tl.load(adj_ptr + slot * 8 + 5).to(tl.int32)
                                    c6 = tl.load(adj_ptr + slot * 8 + 6).to(tl.int32)
                                    # Deduplicate across all 8 degree slots (MRU move-to-front).
                                    tl.store(adj_ptr + slot * 8 + 0, next_tok)
                                    tl.store(adj_ptr + slot * 8 + 1, c0)
                                    s2 = tl.where(c1 == next_tok, c2, c1)
                                    s3 = tl.where((c1 == next_tok) | (c2 == next_tok), c3, c2)
                                    s4 = tl.where(
                                        (c1 == next_tok) | (c2 == next_tok) | (c3 == next_tok),
                                        c4,
                                        c3,
                                    )
                                    s5 = tl.where(
                                        (c1 == next_tok)
                                        | (c2 == next_tok)
                                        | (c3 == next_tok)
                                        | (c4 == next_tok),
                                        c5,
                                        c4,
                                    )
                                    s6 = tl.where(
                                        (c1 == next_tok)
                                        | (c2 == next_tok)
                                        | (c3 == next_tok)
                                        | (c4 == next_tok)
                                        | (c5 == next_tok),
                                        c6,
                                        c5,
                                    )
                                    c7 = tl.load(adj_ptr + slot * 8 + 7).to(tl.int32)
                                    s7 = tl.where(
                                        (c1 == next_tok)
                                        | (c2 == next_tok)
                                        | (c3 == next_tok)
                                        | (c4 == next_tok)
                                        | (c5 == next_tok)
                                        | (c6 == next_tok),
                                        c7,
                                        c6,
                                    )
                                    tl.store(adj_ptr + slot * 8 + 2, s2)
                                    tl.store(adj_ptr + slot * 8 + 3, s3)
                                    tl.store(adj_ptr + slot * 8 + 4, s4)
                                    tl.store(adj_ptr + slot * 8 + 5, s5)
                                    tl.store(adj_ptr + slot * 8 + 6, s6)
                                    tl.store(adj_ptr + slot * 8 + 7, s7)

    @triton.jit
    def _bw_token_recycling_draft_kernel(
        idx_mapping_ptr,  # *int32 [B]
        total_len_ptr,  # *int32 [max_num_reqs]
        num_sampled_ptr,  # *int32 [B]
        last_sampled_ptr,  # *int64 [max_num_reqs]
        drafts_ptr,  # *int64 [B, K] (in/out)
        num_valid_ptr,  # *int32 [B] (in/out)
        conf_ptr,  # *fp32 [B, K] (in/out)
        adj_ptr,  # *int32 [TR_ROWS, 8] (read-only)
        keys_ptr,  # *int32 [TR_ROWS] (read-only)
        drafts_stride,
        conf_stride,
        max_draft_len,
        ADAPTIVE: tl.constexpr,
        TR_ROWS: tl.constexpr,
        K: tl.constexpr,
        K_PO2: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        req = tl.load(idx_mapping_ptr + b).to(tl.int64)
        seq_len = tl.load(total_len_ptr + req).to(tl.int64)
        nsamp = tl.load(num_sampled_ptr + b).to(tl.int64)
        if (nsamp <= 0) | (seq_len < 2):
            return

        # On Stage-0 suffix + anchor/cursor miss (num_valid == 0), draft up to min(eff_cap, 8)
        # greedy recycled transitions with decaying confidence for AdaptiveVerificationManager.
        cur_valid = tl.load(num_valid_ptr + b).to(tl.int32)
        eff_cap = tl.minimum(max_draft_len, tl.minimum(K, 8))
        if (cur_valid > 0) | (eff_cap <= 0):
            return

        c_init = tl.full((), 0x243F6A8885A308D3, dtype=tl.uint64)
        c_inc = tl.full((), 0x9E3779B97F4A7C15, dtype=tl.uint64)
        c_mul1 = tl.full((), 0xBF58476D1CE4E5B9, dtype=tl.uint64)
        c_mul2 = tl.full((), 0x94D049BB133111EB, dtype=tl.uint64)
        c_rows = tl.full((), TR_ROWS, dtype=tl.uint64)

        last_tok = tl.load(last_sampled_ptr + req).to(tl.int64)
        cur = last_tok
        written = tl.full((), 0, dtype=tl.int32)
        alive = tl.full((), 1, dtype=tl.int32)
        conf_val = tl.full((), 0.72, dtype=tl.float32)
        # Track the full <=8-token seen set in registers to eliminate 2-cycles (B, C, B, C, ...)
        # and match CUDA token_recycling_draft_linear_chain_kernel cycle termination.
        seen0 = tl.full((), -1, dtype=tl.int64)
        seen1 = tl.full((), -1, dtype=tl.int64)
        seen2 = tl.full((), -1, dtype=tl.int64)
        seen3 = tl.full((), -1, dtype=tl.int64)
        seen4 = tl.full((), -1, dtype=tl.int64)
        seen5 = tl.full((), -1, dtype=tl.int64)
        seen6 = tl.full((), -1, dtype=tl.int64)

        for step in tl.static_range(8):
            if (alive == 1) & (step < eff_cap) & (cur >= 0):
                x = cur.to(tl.uint64) + c_init + c_inc
                x = (x ^ (x >> 30)) * c_mul1
                x = (x ^ (x >> 27)) * c_mul2
                x = x ^ (x >> 31)
                slot = (x % c_rows).to(tl.int64)
                k_stored = tl.load(keys_ptr + slot).to(tl.int64)
                cand = tl.load(adj_ptr + slot * 8 + 0).to(tl.int64)
                revisited = (
                    (cand == cur)
                    | (cand == last_tok)
                    | (cand == seen0)
                    | (cand == seen1)
                    | (cand == seen2)
                    | (cand == seen3)
                    | (cand == seen4)
                    | (cand == seen5)
                    | (cand == seen6)
                )
                if (k_stored == cur) & (cand >= 0) & (~revisited):
                    tl.store(drafts_ptr + b * drafts_stride + step, cand)
                    if ADAPTIVE:
                        tl.store(conf_ptr + b * conf_stride + step, conf_val)
                    if step == 0:
                        seen0 = cand
                    elif step == 1:
                        seen1 = cand
                    elif step == 2:
                        seen2 = cand
                    elif step == 3:
                        seen3 = cand
                    elif step == 4:
                        seen4 = cand
                    elif step == 5:
                        seen5 = cand
                    elif step == 6:
                        seen6 = cand
                    cur = cand
                    written = written + 1
                    conf_val = conf_val * 0.78
                else:
                    alive = tl.full((), 0, dtype=tl.int32)

        if written >= 2:
            tl.store(num_valid_ptr + b, written)
        elif (written == 1) & ADAPTIVE:
            tl.store(conf_ptr + b * conf_stride + 0, tl.full((), 0.0, dtype=tl.float32))

    return _bw_token_recycling_update_kernel, _bw_token_recycling_draft_kernel


def _make_speculator_classes():
    import triton
    from vllm.v1.worker.gpu.spec_decode.suffix.config import SuffixSpeculatorConfig
    from vllm.v1.worker.gpu.spec_decode.suffix.speculator import (
        _BUCKET_SLOTS,
        _HASH_MUL,
        _INGEST_BLOCK,
        SuffixSpeculator,
        _suffix_ingest_kernel,
    )
    from vllm.v1.worker.utils import async_tensor_h2d

    from blackwell_turbo.ops.suffix_shadow import (
        AsyncShadowSeeder,
        load_shadow_profile,
        shadow_enabled,
    )

    anchor_cursor_kernel = _build_anchor_cursor_triton_kernel()
    token_recycling_update_kernel, token_recycling_draft_kernel = (
        _build_token_recycling_triton_kernel()
    )

    class BlackwellSuffixSpeculator(SuffixSpeculator):
        """Native GPU Triton suffix speculator with calibrated priors + Phase 6 shadow/anchor/cursor."""

        def __init__(self, vllm_config: Any, device: torch.device, req_states: Any):
            super().__init__(vllm_config, device, req_states)
            _seed_calibrated_priors(self.accept_stats)

            self._bw_shadow_on = shadow_enabled()
            self._bw_token_recycling_on = _token_recycling_enabled()
            self._bw_shadow_seeder: Optional[AsyncShadowSeeder] = None
            self._bw_shadow_queue = _VllmShadowQueue()
            self._bw_reset_slots: List[int] = []
            self._bw_anchor_cursor_on = False

            # Layer 8 < 2 MB GPU Token Recycling table (49152 x 8 + 49152 int32 = 1.69 MB).
            self._bw_tr_adj = torch.full(
                (_TR_NUM_ROWS, _TR_DEG), -1, dtype=torch.int32, device=device
            )
            self._bw_tr_keys = torch.full(
                (_TR_NUM_ROWS,), -1, dtype=torch.int32, device=device
            )

            # Per-request GPU state for general anchor jump + cursor re-acquisition.
            n_req = self.max_num_reqs
            self._bw_span_start = torch.full((n_req,), -1, dtype=torch.int32, device=device)
            self._bw_span_len = torch.zeros((n_req,), dtype=torch.int32, device=device)
            self._bw_span_miss = torch.zeros((n_req,), dtype=torch.int32, device=device)
            self._bw_last_jopen = torch.full((n_req,), -1, dtype=torch.int32, device=device)
            self._bw_anc_start = torch.full((n_req,), -1, dtype=torch.int32, device=device)
            self._bw_anc_end = torch.full((n_req,), -1, dtype=torch.int32, device=device)
            self._bw_anc_consumed = torch.zeros((n_req,), dtype=torch.int32, device=device)
            self._bw_cpos = torch.full((n_req,), -1, dtype=torch.int32, device=device)
            self._bw_clast_len = torch.zeros((n_req,), dtype=torch.int32, device=device)
            self._bw_cmisses = torch.zeros((n_req,), dtype=torch.int32, device=device)
            self._bw_last_was_cur = torch.zeros((n_req,), dtype=torch.int32, device=device)

            self._bw_json_pat = torch.full((8, 4), -1, dtype=torch.int32, device=device)
            self._bw_json_len = torch.zeros((8,), dtype=torch.int32, device=device)
            self._bw_num_json_pats = 0
            self._bw_div_pat = torch.full((8, 4), -1, dtype=torch.int32, device=device)
            self._bw_div_len = torch.zeros((8,), dtype=torch.int32, device=device)
            self._bw_num_div_pats = 0
            self._bw_nl_mask = torch.zeros((1,), dtype=torch.uint8, device=device)
            self._bw_nl_mask_len = 0
            self._bw_nl_pair0 = (-1, -1)

            if self._bw_shadow_on:
                mc = vllm_config.model_config
                tok_src = getattr(mc, "tokenizer", None) or getattr(mc, "model", None)
                prof = load_shadow_profile(
                    tok_src,
                    trust_remote_code=bool(getattr(mc, "trust_remote_code", True)),
                )
                if prof is not None:
                    self._bw_shadow_seeder = AsyncShadowSeeder(
                        prof, max_prompt_tokens=self.max_model_len
                    )
                    self._bw_json_pat, self._bw_json_len, self._bw_num_json_pats = (
                        _pack_marker_table(prof.json_open_patterns, device)
                    )
                    self._bw_div_pat, self._bw_div_len, self._bw_num_div_pats = (
                        _pack_marker_table(prof.divider_patterns, device)
                    )
                    if prof.newline_ids:
                        nl_cap = max(prof.newline_ids) + 1
                        nl_cpu = torch.zeros((nl_cap,), dtype=torch.uint8)
                        for tid in prof.newline_ids:
                            if 0 <= tid < nl_cap:
                                nl_cpu[tid] = 1
                        self._bw_nl_mask = nl_cpu.to(device=device)
                        self._bw_nl_mask_len = nl_cap
                    if prof.newline_pairs:
                        self._bw_nl_pair0 = (
                            int(prof.newline_pairs[0][0]),
                            int(prof.newline_pairs[0][1]),
                        )
                    self._bw_anchor_cursor_on = True

            logger.info(
                "[blackwell-turbo] Initialized BlackwellSuffixSpeculator "
                "(K=%d, max_depth=%d, adaptive=%s, max_model_len=%d, "
                "corpus_len=%d, shadow=%s, anchor_cursor=%s, token_recycling=%s).",
                self.num_speculative_steps,
                self.max_depth,
                self.enable_adaptive_verification,
                self.max_model_len,
                self.corpus_len,
                self._bw_shadow_seeder is not None and self.has_corpus,
                self._bw_anchor_cursor_on,
                self._bw_token_recycling_on,
            )

        def observe_target_topk(
            self, prev_tokens: torch.Tensor, topk_next_ids: torch.Tensor
        ) -> None:
            """Optional hook to populate the < 2 MB Token Recycling table from target top-8 logits."""
            if not self._bw_token_recycling_on:
                return
            ns = getattr(torch.ops, "blackwell_turbo", None)
            if ns is not None and hasattr(ns, "token_recycling_update"):
                ns.token_recycling_update(
                    prev_tokens.reshape(-1).to(dtype=torch.int64, device=self.device).contiguous(),
                    topk_next_ids.to(dtype=torch.int64, device=self.device).contiguous(),
                    self._bw_tr_adj,
                    self._bw_tr_keys,
                )

        def reset_state(self) -> None:
            super().reset_state()
            _seed_calibrated_priors(self.accept_stats)
            self._bw_span_start.fill_(-1)
            self._bw_span_len.zero_()
            self._bw_span_miss.zero_()
            self._bw_last_jopen.fill_(-1)
            self._bw_anc_start.fill_(-1)
            self._bw_anc_end.fill_(-1)
            self._bw_anc_consumed.zero_()
            self._bw_cpos.fill_(-1)
            self._bw_clast_len.zero_()
            self._bw_cmisses.zero_()
            self._bw_last_was_cur.zero_()
            self._bw_tr_adj.fill_(-1)
            self._bw_tr_keys.fill_(-1)
            self._bw_reset_slots.clear()
            self._bw_shadow_queue.reset(self._bw_shadow_seeder)

        def shutdown(self) -> None:
            self._bw_shadow_queue.reset(None)
            if self._bw_shadow_seeder is not None:
                self._bw_shadow_seeder.shutdown()
            super().shutdown()

        def add_request(self, req_index: int, new_req_data: Any) -> None:
            super().add_request(req_index, new_req_data)
            idx = int(req_index)
            self._bw_reset_slots.append(idx)
            if self._bw_shadow_seeder is not None and self.has_corpus:
                prompt_ids = getattr(new_req_data, "prompt_token_ids", None)
                if prompt_ids:
                    self._bw_shadow_queue.submit_slot(
                        self._bw_shadow_seeder, idx, prompt_ids
                    )
                else:
                    self._bw_shadow_queue.invalidate_slot(
                        idx, self._bw_shadow_seeder
                    )
            else:
                self._bw_shadow_queue.invalidate_slot(idx, self._bw_shadow_seeder)

        def _bw_ingest_ready_shadow_views(self) -> None:
            """Non-blocking async GPU ingestion of completed shadow views into corpus."""
            if not self.has_corpus:
                return
            batch_views = self._bw_shadow_queue.drain_valid()
            if not batch_views:
                return

            num_docs = len(batch_views)
            max_vlen = max(len(v) for v in batch_views)
            if max_vlen < 3:
                return
            # Cap single view length strictly below corpus_len - 1.
            cap_vlen = min(max_vlen, max(3, self.corpus_len - 2))
            host_2d = torch.zeros((num_docs, cap_vlen), dtype=torch.int32, pin_memory=True)
            lens_list: List[int] = []
            docs_flat: List[int] = []
            for idx, v in enumerate(batch_views):
                use_v = v[-cap_vlen:] if len(v) > cap_vlen else v
                n_v = len(use_v)
                host_2d[idx, :n_v] = torch.as_tensor(use_v, dtype=torch.int32)
                lens_list.append(n_v)
                docs_flat.extend((idx, 0))

            if self.num_docs + num_docs >= (1 << 31):
                self.table.fill_(-1)
                self.doc_seq.zero_()
                self.num_docs = 0
            self.num_docs += num_docs

            tok_gpu = host_2d.to(device=self.device, non_blocking=True)
            docs_gpu = async_tensor_h2d(docs_flat, self.device, torch.int32)
            lens_gpu = async_tensor_h2d(lens_list, self.device, torch.int32)
            _suffix_ingest_kernel[
                (num_docs, triton.cdiv(cap_vlen, _INGEST_BLOCK))
            ](
                tok_gpu,
                tok_gpu.stride(0),
                docs_gpu,
                num_docs,
                lens_gpu,
                self.corpus,
                self.corpus_len,
                self.corpus_head,
                self.doc_seq,
                self.ingest_out[0:1],
                self.ingest_out[1:2],
                self.table,
                HASH_MUL=_HASH_MUL,
                NUM_BUCKETS=self.num_buckets,
                SLOTS=_BUCKET_SLOTS,
                BLOCK=_INGEST_BLOCK,
                num_warps=4,
            )
            self.corpus_head.copy_(self.ingest_out[0:1])
            self.doc_seq.copy_(self.ingest_out[1:2])

        def _bw_flush_reset_slots(self) -> None:
            if not self._bw_reset_slots:
                return
            slots = async_tensor_h2d(self._bw_reset_slots, self.device, torch.int64)
            self._bw_reset_slots.clear()
            self._bw_span_start.index_fill_(0, slots, -1)
            self._bw_span_len.index_fill_(0, slots, 0)
            self._bw_span_miss.index_fill_(0, slots, 0)
            self._bw_last_jopen.index_fill_(0, slots, -1)
            self._bw_anc_start.index_fill_(0, slots, -1)
            self._bw_anc_end.index_fill_(0, slots, -1)
            self._bw_anc_consumed.index_fill_(0, slots, 0)
            self._bw_cpos.index_fill_(0, slots, -1)
            self._bw_clast_len.index_fill_(0, slots, 0)
            self._bw_cmisses.index_fill_(0, slots, 0)
            self._bw_last_was_cur.index_fill_(0, slots, 0)

        @torch.inference_mode()
        def propose(
            self,
            input_batch: Any,
            attn_metadata: Any,
            slot_mappings: Any,
            last_hidden_states: torch.Tensor,
            aux_hidden_states: Any,
            num_sampled: torch.Tensor,
            num_rejected: torch.Tensor,
            last_sampled: torch.Tensor,
            next_prefill_tokens: torch.Tensor,
            temperature: torch.Tensor,
            seeds: torch.Tensor,
            dp_sync_state: Any = None,
            dummy_run: bool = False,
            skip_attn_for_dummy_run: bool = False,
            mm_inputs: Any = None,
            is_profile: bool = False,
            num_speculative_tokens: Optional[int] = None,
        ) -> torch.Tensor:
            if not dummy_run:
                self._bw_flush_reset_slots()
                self._bw_ingest_ready_shadow_views()

            drafts = super().propose(
                input_batch=input_batch,
                attn_metadata=attn_metadata,
                slot_mappings=slot_mappings,
                last_hidden_states=last_hidden_states,
                aux_hidden_states=aux_hidden_states,
                num_sampled=num_sampled,
                num_rejected=num_rejected,
                last_sampled=last_sampled,
                next_prefill_tokens=next_prefill_tokens,
                temperature=temperature,
                seeds=seeds,
                dp_sync_state=dp_sync_state,
                dummy_run=dummy_run,
                skip_attn_for_dummy_run=skip_attn_for_dummy_run,
                mm_inputs=mm_inputs,
                is_profile=is_profile,
                num_speculative_tokens=num_speculative_tokens,
            )
            if dummy_run or (not self._bw_anchor_cursor_on and not self._bw_token_recycling_on):
                return drafts

            num_reqs = int(input_batch.num_reqs)
            if num_reqs <= 0:
                return drafts

            drafts_width = int(drafts.shape[1]) if drafts.ndim >= 2 else None
            eff_k = _resolve_effective_draft_cap(
                self.num_speculative_steps, num_speculative_tokens, drafts_width
            )
            k_po2 = max(1, triton.next_power_of_2(self.num_speculative_steps))
            token_ids = self.req_states.all_token_ids.gpu
            if self._bw_anchor_cursor_on:
                nb_po2 = max(1, triton.next_power_of_2(self.n_blocks))
                anchor_cursor_kernel[(num_reqs,)](
                    token_ids,
                    token_ids.stride(0),
                    input_batch.idx_mapping,
                    self.req_states.total_len.gpu,
                    self.req_states.prompt_len.gpu,
                    num_sampled,
                    last_sampled.view(-1),
                    self.scratch,
                    self.scratch.stride(0),
                    self.n_blocks,
                    self.max_model_len + 1,
                    self.drafts,
                    self.num_valid,
                    self.draft_token_confidence_probs,
                    self.last_bucket,
                    self._bw_span_start,
                    self._bw_span_len,
                    self._bw_span_miss,
                    self._bw_last_jopen,
                    self._bw_anc_start,
                    self._bw_anc_end,
                    self._bw_anc_consumed,
                    self._bw_cpos,
                    self._bw_clast_len,
                    self._bw_cmisses,
                    self._bw_last_was_cur,
                    self._bw_json_pat,
                    self._bw_json_len,
                    self._bw_num_json_pats,
                    self._bw_div_pat,
                    self._bw_div_len,
                    self._bw_num_div_pats,
                    self._bw_nl_mask,
                    self._bw_nl_mask_len,
                    self._bw_nl_pair0[0],
                    self._bw_nl_pair0[1],
                    int(self.drafts.stride(0)),
                    int(self.draft_token_confidence_probs.stride(0)),
                    eff_k,
                    ADAPTIVE=self.enable_adaptive_verification,
                    K=self.num_speculative_steps,
                    K_PO2=k_po2,
                    NB_PO2=nb_po2,
                    num_warps=4,
                )
            if self._bw_token_recycling_on:
                token_recycling_update_kernel[(1,)](
                    token_ids,
                    token_ids.stride(0),
                    input_batch.idx_mapping,
                    self.req_states.total_len.gpu,
                    num_sampled,
                    self._bw_tr_adj,
                    self._bw_tr_keys,
                    num_reqs,
                    TR_ROWS=_TR_NUM_ROWS,
                    num_warps=1,
                )
                token_recycling_draft_kernel[(num_reqs,)](
                    input_batch.idx_mapping,
                    self.req_states.total_len.gpu,
                    num_sampled,
                    last_sampled.view(-1),
                    self.drafts,
                    self.num_valid,
                    self.draft_token_confidence_probs,
                    self._bw_tr_adj,
                    self._bw_tr_keys,
                    int(self.drafts.stride(0)),
                    int(self.draft_token_confidence_probs.stride(0)),
                    eff_k,
                    ADAPTIVE=self.enable_adaptive_verification,
                    TR_ROWS=_TR_NUM_ROWS,
                    K=self.num_speculative_steps,
                    K_PO2=k_po2,
                    num_warps=2,
                )
            return drafts

    class BlackwellSuffixSpeculatorConfig(SuffixSpeculatorConfig):
        base_method = "suffix"
        speculator_class = (
            "blackwell_turbo.integrations.vllm.suffix_proposer."
            "BlackwellSuffixSpeculator"
        )

        @classmethod
        def configure(cls, spec: Any) -> None:
            # Default to K=31 (M=32 verify fits exact SM120a TILE_M=32 without
            # spilling to a 2-pass M=33 tail tile) and ensure corpus capacity
            # accommodates all 4 shadow views on 64K+ repos when shadow is ON.
            if spec.num_speculative_tokens is None:
                spec.num_speculative_tokens = min(
                    31, max(1, int(spec.suffix_decoding_max_tree_depth))
                )
            if shadow_enabled():
                cur_cap = int(getattr(spec, "suffix_decoding_corpus_tokens", 0) or 0)
                if cur_cap < 1048576:
                    spec.suffix_decoding_corpus_tokens = 1048576
                cur_reqs = int(
                    getattr(spec, "suffix_decoding_max_cached_requests", 0) or 0
                )
                if cur_reqs == 0:
                    spec.suffix_decoding_max_cached_requests = 16
            super().configure(spec)

    return BlackwellSuffixSpeculatorConfig, BlackwellSuffixSpeculator


# Module-level lazy export target for `resolve_obj_by_qualname`.
_LAZY_CLASSES = None


def _ensure_classes():
    global _LAZY_CLASSES
    if _LAZY_CLASSES is None:
        _LAZY_CLASSES = _make_speculator_classes()
    return _LAZY_CLASSES


def __getattr__(name: str):
    if name == "BlackwellSuffixSpeculatorConfig":
        return _ensure_classes()[0]
    if name == "BlackwellSuffixSpeculator":
        return _ensure_classes()[1]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def register_vllm_suffix_proposer() -> None:
    """Register `"blackwell_suffix"` custom speculative method in vLLM."""
    global _REGISTERED
    if _REGISTERED:
        return

    if os.environ.get("BLACKWELL_TURBO_VLLM_SUFFIX", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return

    try:
        from vllm.v1.worker.gpu.spec_decode.speculator_config import (
            register_speculative_method,
            registered_speculative_methods,
        )
    except Exception as exc:
        logger.debug("[blackwell-turbo] Skipping vLLM suffix registration: %s", exc)
        return

    try:
        cfg_cls, _ = _ensure_classes()
        if "blackwell_suffix" not in registered_speculative_methods():
            register_speculative_method("blackwell_suffix", cfg_cls)
        _REGISTERED = True
        logger.info(
            "[blackwell-turbo] Registered vLLM custom speculative method: blackwell_suffix."
        )
    except Exception as exc:
        logger.warning(
            "[blackwell-turbo] Failed to register blackwell_suffix in vLLM: %s", exc
        )
