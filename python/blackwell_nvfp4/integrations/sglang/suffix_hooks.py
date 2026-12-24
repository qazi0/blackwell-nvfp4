"""Universal 256K bare-metal C++20 suffix speculative plugin for stock SGLang.

Hooks SGLang's built-in `NGRAMWorker` (`--speculative-algorithm NGRAM`) via
`sglang.srt.plugins` with zero overlays and zero draft model required, giving
any dense model (Qwen3, Qwen3.5, Qwen3.8, Gemma-4, Llama, Mistral):

  1. Full 256K-token per-request C++20 suffix indexing via
     `torch.ops.blackwell_nvfp4.suffix_store_*` (vs stock SGLang's 1,024-token
     `NGRAM_EXTEND_PROMPT_WINDOW` and shared cross-request trie).
  2. Zero-regression 1-token CUDA-graphed `DECODE` miss bypass: when no request
     in the batch matches a prompt/history suffix (fresh code generation), skip
     `TARGET_VERIFY` and replay a captured 1-token `DECODE` CUDA graph so fresh
     generation suffers zero speculative verification penalty.
  3. Zero-overhead linear causal `TARGET_VERIFY` on suffix hits: pre-allocated
     constant linear-chain verify indices + flat reusable `bool` mask (no
     per-step FP32 `torch.ones` allocation, no `reconstruct_indices`, no host
     tree link derivation, and no redundant KV copy since accepted linear slots
     are already contiguous), feeding directly into our SM120a `M <= 64` W4A4
     Swap-AB verify kernels.

Controlled via environment variables:
  - `BLACKWELL_NVFP4_SGLANG_SUFFIX=1` (default `1`; set `0` to disable)
  - `BLACKWELL_NVFP4_SUFFIX_MAX_PROMPT=262144` (max indexed prompt tokens)
  - `BLACKWELL_NVFP4_SUFFIX_MIN_MATCH=4` (cold-start min suffix match tokens)
  - `BLACKWELL_NVFP4_SUFFIX_MIN_MATCH_HOT=3` (active-streak min match tokens)
  - `BLACKWELL_NVFP4_SUFFIX_MIN_CONT=4` (min continuation tokens to draft)
  - `BLACKWELL_NVFP4_SUFFIX_DECODE_BYPASS=1` (1-token CUDA graph miss bypass)
  - `BLACKWELL_NVFP4_TOKEN_RECYCLING=1` (Layer 8 < 2 MB GPU Token Recycling on miss)
"""

from __future__ import annotations

import array
from collections import OrderedDict
from collections.abc import MutableMapping, MutableSet
import hashlib
import logging
import os
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

_PATCHED = False


def _env_flag(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)).strip())
    except Exception:
        return default


def _canonical_rid(rid: Any) -> Tuple[str, Any]:
    """Separate bool, int, str, and arbitrary request ID namespaces cleanly."""
    if isinstance(rid, bool):
        return ("bool", rid)
    if isinstance(rid, int):
        return ("int", int(rid))
    if isinstance(rid, str):
        return ("str", rid)
    return (type(rid).__qualname__, rid)


class _TypedRidOrderedDict(MutableMapping):
    """Insertion-ordered mapping keyed by canonical `(type_tag, value)` request IDs."""

    def __init__(self) -> None:
        self._data: "OrderedDict[Tuple[str, Any], Tuple[Any, Any]]" = OrderedDict()

    def __getitem__(self, key: Any) -> Any:
        return self._data[_canonical_rid(key)][1]

    def __setitem__(self, key: Any, value: Any) -> None:
        self._data[_canonical_rid(key)] = (key, value)

    def __delitem__(self, key: Any) -> None:
        del self._data[_canonical_rid(key)]

    def __contains__(self, key: object) -> bool:
        return _canonical_rid(key) in self._data

    def __iter__(self) -> Iterator[Any]:
        for raw_key, _ in self._data.values():
            yield raw_key

    def __len__(self) -> int:
        return len(self._data)

    def move_to_end(self, key: Any, last: bool = True) -> None:
        self._data.move_to_end(_canonical_rid(key), last=last)

    def clear(self) -> None:
        self._data.clear()


class _TypedRidSet(MutableSet):
    """Set of request IDs separating `bool`, `int`, and `str` keys (`True != 1`)."""

    def __init__(self, items: Iterable[Any] = ()) -> None:
        self._data: Dict[Tuple[str, Any], Any] = {}
        for item in items:
            self.add(item)

    def __contains__(self, value: object) -> bool:
        return _canonical_rid(value) in self._data

    def __iter__(self) -> Iterator[Any]:
        return iter(self._data.values())

    def __len__(self) -> int:
        return len(self._data)

    def add(self, value: Any) -> None:
        self._data[_canonical_rid(value)] = value

    def discard(self, value: Any) -> None:
        self._data.pop(_canonical_rid(value), None)

    def clear(self) -> None:
        self._data.clear()


_I64_ARRAY_CODE = "q" if array.array("q").itemsize == 8 else "l"


def _prompt_to_seq(prompt_ids: Any) -> Sequence[int]:
    if prompt_ids is None:
        return ()
    if hasattr(prompt_ids, "detach") and hasattr(prompt_ids, "tolist"):
        return prompt_ids.detach().to("cpu").view(-1).tolist()
    return prompt_ids


def _prefix_digest(seq: Sequence[int], n: int) -> bytes:
    """Compute a full-prefix BLAKE2b-128 digest over the first `n` int64 tokens."""
    if n <= 0:
        return hashlib.blake2b(b"", digest_size=16).digest()
    buf = array.array(_I64_ARRAY_CODE, (int(x) for x in seq[:n]))
    return hashlib.blake2b(buf.tobytes(), digest_size=16).digest()


def _prompt_signature(prompt_ids: Any) -> Tuple[int, bytes]:
    """Return `(indexed_len, full_prefix_digest)` for exact collision-free prefix verification."""
    seq = _prompt_to_seq(prompt_ids)
    n = len(seq)
    return (n, _prefix_digest(seq, n))


class _SglangSuffixLifecycleTracker:
    """Bounded per-request lifecycle tracker for SGLang suffix + shadow state.

    Prevents memory and async-seeder leaks when requests finish on their first
    prefill token (`max_tokens=1` / immediate EOS) or abort during prefill
    before ever entering a `DECODE` batch, separates `bool`/`int`/`str` request
    ID namespaces (`True != 1`), enforces isolation on same-ID reuse before
    decode cleanup, and isolates async shadow commits by immutable `req_key`.
    """

    def __init__(
        self,
        suffix: Any,
        *,
        max_reqs: int = 256,
        shadow_seeder: Optional[Any] = None,
        prefill_orphan_ttl: Optional[int] = None,
    ) -> None:
        self.suffix = suffix
        self.max_reqs = max(1, int(max_reqs))
        self.shadow_seeder = shadow_seeder
        self.prefill_orphan_ttl = (
            max(32, min(self.max_reqs, 128))
            if prefill_orphan_ttl is None
            else max(1, int(prefill_orphan_ttl))
        )
        self.seeded_rids = _TypedRidOrderedDict()
        self.prefill_pending = _TypedRidOrderedDict()
        self.prev_decode_rids = _TypedRidSet()
        self.total_appended = _TypedRidOrderedDict()
        self.cooldown = _TypedRidOrderedDict()
        self.streak = _TypedRidOrderedDict()
        self.last_was_verify = _TypedRidOrderedDict()
        self._prompt_sigs = _TypedRidOrderedDict()
        self._chunked_rids = _TypedRidSet()
        self._req_session_keys = _TypedRidOrderedDict()
        self._req_last_out_ids = _TypedRidOrderedDict()
        self.step_counter: int = 0

    def get_req_key(self, rid: Any) -> Optional[int]:
        """Return the immutable monotonic suffix handle bound to `rid`, if tracked."""
        if rid not in self.seeded_rids:
            return None
        return self.suffix.get_req_key(rid)

    def _maybe_bind_req_arenas(self, req: Any) -> None:
        """Bind optional AgSpec Session and Workspace arenas on the underlying SuffixMatcher."""
        rid = req.rid
        sp = getattr(req, "sampling_params", None)
        custom = getattr(sp, "custom_params", None) if sp is not None else None
        sess_raw = getattr(req, "session_id", None)
        if sess_raw is None and isinstance(custom, dict):
            sess_raw = custom.get("session_id")
        if sess_raw is not None and hasattr(self.suffix, "bind_session"):
            try:
                sess_key = (
                    int(sess_raw)
                    if isinstance(sess_raw, int)
                    else (abs(hash(str(sess_raw))) & 0x7FFFFFFFFFFFFFFF)
                )
                if sess_key > 0:
                    self.suffix.bind_session(rid, sess_key)
                    self._req_session_keys[rid] = sess_key
            except Exception:
                pass
        ws_raw = getattr(req, "workspace_id", None)
        if ws_raw is None and isinstance(custom, dict):
            ws_raw = custom.get("workspace_id")
        if ws_raw is not None and hasattr(self.suffix, "bind_workspace"):
            try:
                ws_key = (
                    int(ws_raw)
                    if isinstance(ws_raw, int)
                    else (abs(hash(str(ws_raw))) & 0x7FFFFFFFFFFFFFFF)
                )
                if ws_key > 0:
                    self.suffix.bind_workspace(rid, ws_key)
            except Exception:
                pass

    def record_output_ref(self, rid: Any, output_ids: Any) -> None:
        if output_ids is not None:
            self._req_last_out_ids[rid] = output_ids

    def evict(self, rid: Any) -> None:
        sess_key = self._req_session_keys.pop(rid, None)
        last_out = self._req_last_out_ids.pop(rid, None)
        if sess_key is not None and last_out and hasattr(self.suffix, "session_append"):
            try:
                self.suffix.session_append(int(sess_key), last_out)
            except Exception:
                pass
        if self.shadow_seeder is not None:
            self.shadow_seeder.cancel(rid)
        self.suffix.erase(rid)
        self.seeded_rids.pop(rid, None)
        self.prefill_pending.pop(rid, None)
        self.prev_decode_rids.discard(rid)
        self.total_appended.pop(rid, None)
        self.cooldown.pop(rid, None)
        self.streak.pop(rid, None)
        self.last_was_verify.pop(rid, None)
        self._prompt_sigs.pop(rid, None)
        self._chunked_rids.discard(rid)

    def _evict_lru_to_capacity(self, protected: _TypedRidSet) -> None:
        while len(self.seeded_rids) >= self.max_reqs:
            victim = None
            for cand in self.seeded_rids:
                if cand not in protected:
                    victim = cand
                    break
            if victim is None:
                victim = next(iter(self.seeded_rids))
            self.evict(victim)

    def reap_prefill_orphans(self, active_rids: Iterable[Any]) -> int:
        if not self.prefill_pending:
            return 0
        active_set = (
            active_rids
            if isinstance(active_rids, _TypedRidSet)
            else _TypedRidSet(active_rids)
        )
        cutoff = self.step_counter - self.prefill_orphan_ttl
        stale = [
            rid
            for rid, seen_step in self.prefill_pending.items()
            if rid not in active_set
            and rid not in self.prev_decode_rids
            and seen_step < cutoff
        ]
        for rid in stale:
            self.evict(rid)
        return len(stale)

    def seed_request(
        self,
        req: Any,
        *,
        is_extend: bool = False,
        is_chunked: bool = False,
        protected: Optional[Iterable[Any]] = None,
    ) -> bool:
        rid = req.rid
        prompt_ids = req.origin_input_ids_unpadded
        prompt_seq = _prompt_to_seq(prompt_ids)
        if rid in self.seeded_rids:
            if is_extend:
                # Detect same-ID reuse before decode cleanup (or after prefill abort):
                # 1) Already reached decode (`rid not in prefill_pending` or in `prev_decode_rids`),
                # 2) Previous non-chunked extend completed in an earlier step, OR
                # 3) Full-prefix BLAKE2b digest does not match `new_ids[:old_len]` (or shrunk).
                old_step = self.seeded_rids[rid]
                old_sig = self._prompt_sigs.get(rid)
                already_decoded = (
                    rid in self.prev_decode_rids or rid not in self.prefill_pending
                )
                prior_nonchunked_extend = (
                    rid not in self._chunked_rids and old_step < self.step_counter
                )
                new_len = len(prompt_seq)
                old_len = 0 if old_sig is None else old_sig[0]
                old_digest = None if old_sig is None else old_sig[1]
                prompt_changed = False
                if old_sig is not None:
                    if new_len < old_len:
                        prompt_changed = True
                    elif _prefix_digest(prompt_seq, old_len) != old_digest:
                        prompt_changed = True
                if already_decoded or prior_nonchunked_extend or prompt_changed:
                    self.evict(rid)
                else:
                    # Genuine duplicate or chunked prefill continuation:
                    # preserve key and actually index any newly extended tokens.
                    if new_len > old_len:
                        self.suffix.append(rid, prompt_seq[old_len:])
                        self._prompt_sigs[rid] = (
                            new_len,
                            _prefix_digest(prompt_seq, new_len),
                        )
                    self.seeded_rids.move_to_end(rid)
                    self.seeded_rids[rid] = self.step_counter
                    if rid in self.prefill_pending:
                        self.prefill_pending[rid] = self.step_counter
                    if is_chunked:
                        self._chunked_rids.add(rid)
                    else:
                        self._chunked_rids.discard(rid)
                    return False
            else:
                self.seeded_rids.move_to_end(rid)
                self.seeded_rids[rid] = self.step_counter
                return False

        keep = _TypedRidSet(self.prev_decode_rids)
        if protected is not None:
            for prid in protected:
                keep.add(prid)
        self._evict_lru_to_capacity(keep)

        self.suffix.seed(rid, prompt_ids)
        self._maybe_bind_req_arenas(req)
        req_key = self.suffix.get_req_key(rid)
        if self.shadow_seeder is not None and req_key is not None:
            suffix_ref = self.suffix

            def _on_shadow_ready(
                _rid: Any, views: List[List[int]], _key: int = int(req_key)
            ) -> None:
                packed: List[int] = []
                for idx, v in enumerate(views):
                    if idx > 0:
                        packed.append(-1)
                    packed.extend(v)
                if packed:
                    suffix_ref.seed_shadow_for_key(_key, packed)

            self.shadow_seeder.submit(rid, prompt_ids, _on_shadow_ready)

        out_ids = getattr(req, "output_ids", None) or ()
        if out_ids:
            self.suffix.append(rid, out_ids)
        self.seeded_rids[rid] = self.step_counter
        self.total_appended[rid] = len(out_ids)
        self.cooldown[rid] = 0
        self.streak[rid] = 0
        self.last_was_verify[rid] = False
        self._prompt_sigs[rid] = (len(prompt_seq), _prefix_digest(prompt_seq, len(prompt_seq)))
        if is_extend:
            self.prefill_pending[rid] = self.step_counter
            if is_chunked:
                self._chunked_rids.add(rid)
            else:
                self._chunked_rids.discard(rid)
        return True

    def on_extend_begin(
        self, reqs: Sequence[Any], chunked_req: Any = None
    ) -> int:
        self.step_counter += 1
        cur_rids = _TypedRidSet(req.rid for req in reqs)
        seeded = 0
        for req in reqs:
            is_chunk = req is chunked_req
            if self.seed_request(
                req, is_extend=True, is_chunked=is_chunk, protected=cur_rids
            ):
                seeded += 1
            elif is_chunk and req.rid in self.prefill_pending:
                self.prefill_pending[req.rid] = self.step_counter
        self.reap_prefill_orphans(cur_rids)
        return seeded

    def on_extend_end(
        self, reqs: Sequence[Any], chunked_req: Any = None
    ) -> int:
        cur_rids = _TypedRidSet(req.rid for req in reqs)
        seeded = 0
        for req in reqs:
            if req is chunked_req:
                continue
            finished_attr = getattr(req, "finished", None)
            is_finished = (
                bool(finished_attr())
                if callable(finished_attr)
                else bool(finished_attr)
            )
            if is_finished:
                self.evict(req.rid)
                continue
            if self.seed_request(
                req, is_extend=True, is_chunked=False, protected=cur_rids
            ):
                seeded += 1
        return seeded

    def on_decode_step_done(self, cur_rids: Iterable[Any]) -> None:
        self.step_counter += 1
        cur_set = _TypedRidSet(cur_rids)
        for rid in cur_set:
            self.prefill_pending.pop(rid, None)
            self._chunked_rids.discard(rid)
            if rid in self.seeded_rids:
                self.seeded_rids.move_to_end(rid)
                self.seeded_rids[rid] = self.step_counter
        departed = [rid for rid in self.prev_decode_rids if rid not in cur_set]
        for rid in departed:
            self.evict(rid)
        self.prev_decode_rids = cur_set
        self.reap_prefill_orphans(cur_set)

    def on_idle(self) -> None:
        self.step_counter += 1
        for rid in list(self.prev_decode_rids):
            self.evict(rid)
        self.prev_decode_rids.clear()
        self.reap_prefill_orphans(_TypedRidSet())

    def clear(self) -> None:
        if self.shadow_seeder is not None:
            self.shadow_seeder.clear()
        for rid in list(self.seeded_rids.keys()):
            self.suffix.erase(rid)
        self.seeded_rids.clear()
        self.prefill_pending.clear()
        self.prev_decode_rids.clear()
        self.total_appended.clear()
        self.cooldown.clear()
        self.streak.clear()
        self.last_was_verify.clear()
        self._prompt_sigs.clear()
        self._chunked_rids.clear()
        self._req_session_keys.clear()
        self._req_last_out_ids.clear()


def _build_single_token_decode_graph_runner(model_runner):
    """Capture a lightweight 1-token DECODE CUDA graph runner for miss bypass.

    Temporarily presents `SpeculativeAlgorithm.NONE` during runner init and
    capture so `DecodeCudaGraphRunner` captures `ForwardMode.DECODE` with
    `captured_req_width = 1` using the target backend's decode wrappers without
    colliding with `NGRAM`'s `TARGET_VERIFY` wrappers.
    """
    from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
        DecodeCudaGraphRunner,
    )
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    orig_runner = getattr(model_runner, "decode_cuda_graph_runner", None)
    if orig_runner is None:
        return None

    orig_spec_algo = model_runner.spec_algorithm
    max_bypass_bs = min(
        _env_int("BLACKWELL_NVFP4_SUFFIX_BYPASS_MAX_BS", 8),
        int(getattr(orig_runner, "max_bs", 8) or 8),
    )
    wanted_bs = [b for b in (1, 2, 4, 8, 16, 32) if b <= max_bypass_bs]
    if not wanted_bs:
        wanted_bs = [1]

    class _SuffixSingleTokenDecodeGraphRunner(DecodeCudaGraphRunner):
        def __init__(self, mr):
            super().__init__(
                mr,
                speculative_num_steps=0,
                speculative_num_draft_tokens=1,
            )
            narrowed = [b for b in self.capture_bs if b <= max_bypass_bs]
            if not narrowed:
                narrowed = [min(self.capture_bs)] if self.capture_bs else [1]
            self.capture_bs = narrowed
            self.max_bs = max(narrowed)

        def can_run(self, forward_batch):
            if not forward_batch.forward_mode.is_decode():
                return False
            bs = int(forward_batch.batch_size)
            if bs > self.max_bs:
                return False
            if int(forward_batch.input_ids.numel()) != bs:
                return False
            return True

    # Preserve the primary TARGET_VERIFY runner's CUDA graph metadata/buffers:
    # FlashInferAttnBackend.init_cuda_graph_state() wipes prefill_cuda_graph_metadata
    # and reallocates cuda_graph_kv_indices, which would invalidate primary graphs.
    # The primary runner already allocated buffers large enough for K >= 1 tokens/req.
    saved_init_fns = []

    def _collect_backends(root_backend):
        seen = set()
        stack = [root_backend]
        out = []
        while stack:
            b = stack.pop()
            if b is None or id(b) in seen:
                continue
            seen.add(id(b))
            out.append(b)
            for attr in (
                "prefill_backend",
                "decode_backend",
                "full_attn_backend",
                "attn_backend",
                "linear_attn_backend",
            ):
                sub = getattr(b, attr, None)
                if sub is not None and id(sub) not in seen:
                    stack.append(sub)
        return out

    try:
        for bk in _collect_backends(model_runner.attn_backend):
            if hasattr(bk, "init_cuda_graph_state"):
                saved_init_fns.append((bk, bk.init_cuda_graph_state))
                bk.init_cuda_graph_state = lambda *a, **kw: None
        model_runner.spec_algorithm = SpeculativeAlgorithm.NONE
        runner = _SuffixSingleTokenDecodeGraphRunner(model_runner)
        runner.capture()
        logger.info(
            "[blackwell-nvfp4] Captured 1-token DECODE bypass CUDA graphs for "
            "SGLang suffix miss path (bs=%s).",
            runner.capture_bs,
        )
        return runner
    except Exception as exc:
        logger.warning(
            "[blackwell-nvfp4] 1-token DECODE bypass CUDA graph capture skipped: %s",
            exc,
        )
        return None
    finally:
        model_runner.spec_algorithm = orig_spec_algo
        for bk, orig_fn in saved_init_fns:
            bk.init_cuda_graph_state = orig_fn


def register_suffix_hooks() -> None:
    """Hook stock SGLang `NGRAMWorker` to use our 256K C++20 SuffixMatcher."""
    global _PATCHED
    if _PATCHED:
        return

    if not _env_flag("BLACKWELL_NVFP4_SGLANG_SUFFIX", "1"):
        return

    try:
        from sglang.kernels.ops.speculative.cache_locs import (
            assign_extend_cache_locs_func,
        )
        from sglang.srt.managers.utils import GenerationBatchResult
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.observability.req_time_stats import set_time_batch
        from sglang.srt.sampling.host_verify_tree import HostVerifyTree
        from sglang.srt.sampling.verify_rows import VerifyRows
        from sglang.srt.speculative import ngram_worker as nw_mod
        from sglang.srt.speculative.eagle_worker_common import accept_draft_tree
        from sglang.srt.speculative.ngram_info import NgramVerifyInput
        from sglang.srt.speculative.ngram_worker import NGRAMWorker
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
        from sglang.srt.speculative.spec_utils import (
            commit_mamba_states_after_verify,
            prepare_mamba_track_for_verify,
            record_stream_for_v2_verify,
        )
    except Exception as exc:
        logger.debug("[blackwell-nvfp4] Skipping SGLang suffix hook: %s", exc)
        return

    from blackwell_nvfp4.ops.suffix import SuffixMatcher
    from blackwell_nvfp4.ops.suffix_shadow import (
        AsyncShadowSeeder,
        load_shadow_profile,
        shadow_enabled,
    )
    from blackwell_nvfp4.ops.tree import TokenRecyclingTable

    orig_init = NGRAMWorker.__init__
    orig_alloc = NGRAMWorker.alloc_memory_pool
    orig_clear = NGRAMWorker.clear_cache_pool
    orig_init_cg = getattr(NGRAMWorker, "init_cuda_graphs", None)

    def _bw_init(self, server_args, gpu_id, nccl_port, target_worker):
        orig_init(self, server_args, gpu_id, nccl_port, target_worker)
        max_reqs = max(
            256, int(getattr(server_args, "max_running_requests", 256) or 256)
        )
        max_prompt = _env_int("BLACKWELL_NVFP4_SUFFIX_MAX_PROMPT", 262144)
        self._bw_suffix = SuffixMatcher(
            max_requests=max_reqs,
            max_prompt_tokens=max_prompt,
            use_native=True,
        )
        self._bw_min_match_cold = _env_int("BLACKWELL_NVFP4_SUFFIX_MIN_MATCH", 3)
        self._bw_min_match_hot = _env_int("BLACKWELL_NVFP4_SUFFIX_MIN_MATCH_HOT", 3)
        self._bw_min_cont = _env_int("BLACKWELL_NVFP4_SUFFIX_MIN_CONT", 1)
        self._bw_miss_cooldown = _env_int("BLACKWELL_NVFP4_SUFFIX_MISS_COOLDOWN", 0)
        self._bw_enable_bypass = _env_flag("BLACKWELL_NVFP4_SUFFIX_DECODE_BYPASS", "1")
        self._bw_enable_token_recycling = _env_flag(
            "BLACKWELL_NVFP4_TOKEN_RECYCLING", "1"
        )
        self._bw_token_recycling_min_len = _env_int(
            "BLACKWELL_NVFP4_TOKEN_RECYCLING_MIN_LEN", 2
        )
        self._bw_token_recycling_max_len = _env_int(
            "BLACKWELL_NVFP4_TOKEN_RECYCLING_MAX_LEN", 8
        )
        self._bw_recycle_table: Optional[TokenRecyclingTable] = None
        # Bounded CPU transition mirror updated exclusively from already-CPU
        # accepted tokens so miss gating executes with zero GPU->CPU syncs.
        self._bw_tr_cpu_next: OrderedDict[int, int] = OrderedDict()
        self._bw_tr_cpu_max_entries = 8192
        self._bw_tr_cpu_last_tok = _TypedRidOrderedDict()
        self._bw_enable_shadow = shadow_enabled()
        self._bw_decode_graph_runner = None
        self._bw_decode_cg_attempted = False
        self._bw_shadow_seeder = None
        if self._bw_enable_shadow:
            tok_src = (
                getattr(server_args, "tokenizer_path", None)
                or getattr(server_args, "model_path", None)
            )
            profile = load_shadow_profile(
                tok_src,
                trust_remote_code=bool(
                    getattr(server_args, "trust_remote_code", True)
                ),
            )
            if profile is not None:
                self._bw_suffix.configure_markers_from_profile(profile)
                self._bw_shadow_seeder = AsyncShadowSeeder(
                    profile, max_prompt_tokens=max_prompt
                )

        # Per-request bounded lifecycle tracker (prevents prefill-abort leaks).
        self._bw_tracker = _SglangSuffixLifecycleTracker(
            self._bw_suffix,
            max_reqs=max_reqs,
            shadow_seeder=self._bw_shadow_seeder,
        )
        self._bw_seeded_rids = self._bw_tracker.seeded_rids
        self._bw_total_appended = self._bw_tracker.total_appended
        self._bw_cooldown = self._bw_tracker.cooldown
        self._bw_streak = self._bw_tracker.streak
        self._bw_last_was_verify = self._bw_tracker.last_was_verify

        # Pre-allocated linear verify buffers (populated in alloc_memory_pool).
        self._bw_lin_ret_idx: Optional[torch.Tensor] = None
        self._bw_lin_next_tok: Optional[torch.Tensor] = None
        self._bw_lin_next_sib: Optional[torch.Tensor] = None
        self._bw_lin_tril: Optional[torch.Tensor] = None
        self._bw_lin_pos_offsets: Optional[torch.Tensor] = None
        self._bw_lin_host_next_tok: Optional[torch.Tensor] = None
        self._bw_lin_host_next_sib: Optional[torch.Tensor] = None
        self._bw_mask_buf: Optional[torch.Tensor] = None
        self._bw_out_cont: Optional[torch.Tensor] = None
        self._bw_out_meta: Optional[torch.Tensor] = None
        self._bw_draft_host: Optional[torch.Tensor] = None
        self._bw_anchor_host: Optional[torch.Tensor] = None
        self._bw_anchor_gpu: Optional[torch.Tensor] = None
        self._bw_tr_top64_vals: Optional[torch.Tensor] = None
        self._bw_tr_top64_ids_i32: Optional[torch.Tensor] = None
        self._bw_tr_top64_argmax: Optional[torch.Tensor] = None

        self._bw_stats = {
            "seed_reqs": 0,
            "verify_steps": 0,
            "decode_bypass_steps": 0,
            "token_recycling_steps": 0,
            "verify_hits": 0,
            "verify_misses": 0,
            "total_accepted_tokens": 0,
        }
        logger.info(
            "[blackwell-nvfp4] Activated 256K C++20 SuffixMatcher on SGLang "
            "NGRAMWorker (native=%s, max_prompt=%d, draft_k=%d, min_match=%d/%d, "
            "decode_bypass=%s, shadow=%s, token_recycling=%s).",
            self._bw_suffix.is_native,
            max_prompt,
            self.draft_token_num,
            self._bw_min_match_cold,
            self._bw_min_match_hot,
            self._bw_enable_bypass,
            self._bw_shadow_seeder is not None,
            self._bw_enable_token_recycling,
        )

    def _bw_alloc_memory_pool(self, **kwargs):
        orig_alloc(self, **kwargs)
        k = int(self.draft_token_num)
        max_bs = max(int(self.max_batch_size), 1)
        dev = self.device

        row_base = torch.arange(max_bs, dtype=torch.int64, device=dev)[:, None] * k
        col = torch.arange(k, dtype=torch.int64, device=dev)[None, :]
        self._bw_lin_ret_idx = (row_base + col).contiguous()

        nt_row = torch.arange(1, k + 1, dtype=torch.int64, device=dev)
        nt_row[-1] = -1
        self._bw_lin_next_tok = nt_row.unsqueeze(0).expand(max_bs, k).contiguous()
        self._bw_lin_next_sib = torch.full((max_bs, k), -1, dtype=torch.int64, device=dev)
        self._bw_lin_tril = torch.tril(torch.ones((k, k), dtype=torch.bool, device=dev))
        self._bw_lin_pos_offsets = torch.arange(k, dtype=torch.int64, device=dev)

        self._bw_lin_host_next_tok = self._bw_lin_next_tok.cpu()
        self._bw_lin_host_next_sib = self._bw_lin_next_sib.cpu()

        max_draft = max(k - 1, 1)
        self._bw_out_cont = torch.zeros((max_bs, max_draft), dtype=torch.int64, device="cpu")
        self._bw_out_meta = torch.zeros((max_bs, 5), dtype=torch.int32, device="cpu")
        self._bw_draft_host = torch.zeros(
            (max_bs, k), dtype=torch.int64, pin_memory=True
        )
        self._bw_anchor_host = torch.zeros((max_bs,), dtype=torch.int64, pin_memory=True)
        self._bw_anchor_gpu = torch.zeros((max_bs,), dtype=torch.int64, device=dev)
        if self._bw_enable_token_recycling:
            # 49152 x 8 int32 adj + 49152 int32 keys = 1.69 MB (< 2 MB GPU budget).
            self._bw_recycle_table = TokenRecyclingTable(
                num_rows=49152, tagged=True, device=dev
            )

    def _bw_init_cuda_graphs(self):
        if orig_init_cg is not None:
            orig_init_cg(self)
        if self._bw_enable_bypass and not self._bw_decode_cg_attempted:
            self._bw_decode_cg_attempted = True
            self._bw_decode_graph_runner = _build_single_token_decode_graph_runner(
                self.model_runner
            )

    def _bw_clear_cache_pool(self):
        orig_clear(self)
        self._bw_tracker.clear()
        self._bw_tr_cpu_next.clear()
        self._bw_tr_cpu_last_tok.clear()
        if self._bw_recycle_table is not None:
            self._bw_recycle_table.reset()

    def _bw_tr_cpu_record_transitions(self, rid: Any, tokens: Sequence[int]) -> None:
        if not self._bw_enable_token_recycling or not tokens:
            return
        prev = self._bw_tr_cpu_last_tok.get(rid)
        tbl = self._bw_tr_cpu_next
        cap = self._bw_tr_cpu_max_entries
        for raw_t in tokens:
            t = int(raw_t)
            if t < 0:
                prev = None
                continue
            if prev is not None and prev >= 0 and prev != t:
                tbl[prev] = t
                tbl.move_to_end(prev)
                while len(tbl) > cap:
                    tbl.popitem(last=False)
            prev = t
        if prev is not None:
            self._bw_tr_cpu_last_tok[rid] = prev

    def _bw_tr_cpu_has_warm_chain(
        self, anchors: List[int], max_len: int, min_len: int
    ) -> bool:
        tbl = self._bw_tr_cpu_next
        if not tbl:
            return False
        for a in anchors:
            cur = int(a)
            seen = {cur}
            length = 0
            for _ in range(max_len):
                nxt = tbl.get(cur)
                if nxt is None or nxt < 0 or nxt in seen:
                    break
                seen.add(nxt)
                cur = nxt
                length += 1
                if length >= min_len:
                    return True
        return False

    def _bw_observe_token_recycling(
        self,
        prev_tokens: torch.Tensor,
        logits_output: Any,
        *,
        pos_indices: Optional[torch.Tensor] = None,
    ) -> None:
        """Update the < 2 MB GPU Token Recycling adjacency table from accepted positions only."""
        table = self._bw_recycle_table
        if not self._bw_enable_token_recycling or table is None or logits_output is None:
            return
        logits = getattr(logits_output, "next_token_logits", None)
        if logits is None or not isinstance(logits, torch.Tensor) or logits.ndim < 2:
            return
        try:
            flat_prev = prev_tokens.reshape(-1)
            flat_logits = logits.reshape(-1, logits.shape[-1])
            if pos_indices is not None:
                safe_pos = pos_indices.reshape(-1).clamp(min=0, max=max(0, int(flat_logits.shape[0]) - 1))
                sel_logits = flat_logits.index_select(0, safe_pos)
            else:
                sel_logits = flat_logits
            n = min(int(flat_prev.shape[0]), int(sel_logits.shape[0]))
            vocab_n = int(sel_logits.shape[-1])
            if n <= 0 or vocab_n <= 0:
                return
            k_top = min(8, vocab_n)
            bw_ns = getattr(torch.ops, "blackwell_nvfp4", None)
            if (
                sel_logits.is_cuda
                and sel_logits.dtype == torch.bfloat16
                and vocab_n >= 64
                and bw_ns is not None
                and hasattr(bw_ns, "logit_softcap_topk64_out")
            ):
                if (
                    self._bw_tr_top64_vals is None
                    or int(self._bw_tr_top64_vals.shape[0]) < n
                ):
                    cap_n = max(n, 64)
                    self._bw_tr_top64_vals = torch.empty(
                        (cap_n, 64), dtype=torch.float32, device=sel_logits.device
                    )
                    self._bw_tr_top64_ids_i32 = torch.empty(
                        (cap_n, 64), dtype=torch.int32, device=sel_logits.device
                    )
                    self._bw_tr_top64_argmax = torch.empty(
                        (cap_n,), dtype=torch.int32, device=sel_logits.device
                    )
                logits_n = sel_logits[:n]
                bw_ns.logit_softcap_topk64_out(
                    logits_n if logits_n.is_contiguous() else logits_n.contiguous(),
                    0.0,
                    1.0,
                    self._bw_tr_top64_vals[:n],
                    self._bw_tr_top64_ids_i32[:n],
                    self._bw_tr_top64_argmax[:n],
                )
                topk_ids = self._bw_tr_top64_ids_i32[:n, :k_top].to(torch.int64)
            else:
                topk_ids = torch.topk(sel_logits[:n], k=k_top, dim=-1).indices
            table.update(flat_prev[:n], topk_ids)
        except Exception:
            pass

    def _bw_try_token_recycling_draft(
        self, anchors: List[int], bs: int, k: int
    ) -> Optional[torch.Tensor]:
        """Build a linear causal draft block `[bs, k]` from the < 2 MB GPU recycling table.

        Uses the bounded CPU accepted-transition mirror for zero-sync miss gating
        (eliminating any `.item()` GPU->CPU sync on fresh code generation).
        """
        table = self._bw_recycle_table
        if not self._bw_enable_token_recycling or table is None or k <= 1:
            return None
        max_len = min(k - 1, max(1, self._bw_token_recycling_max_len))
        if max_len < self._bw_token_recycling_min_len:
            return None
        if not self._bw_tr_cpu_has_warm_chain(
            anchors, max_len, self._bw_token_recycling_min_len
        ):
            return None
        for i, a in enumerate(anchors):
            self._bw_anchor_host[i] = int(a)
        anchor_gpu = self._bw_anchor_gpu[:bs]
        anchor_gpu.copy_(self._bw_anchor_host[:bs], non_blocking=True)
        chain, _ = table.draft_linear_chain(anchor_gpu, max_len=max_len)
        draft_2d = anchor_gpu.unsqueeze(1).expand(bs, k).clone()
        draft_2d[:, 1 : 1 + max_len] = chain
        return draft_2d

    def _bw_seed_request(self, req, *, is_extend: bool = False) -> None:
        if self._bw_tracker.seed_request(req, is_extend=is_extend):
            self._bw_stats["seed_reqs"] += 1

    def _bw_insert_prompt_tails(self, batch) -> None:
        self._bw_stats["seed_reqs"] += self._bw_tracker.on_extend_end(
            batch.reqs, chunked_req=batch.chunked_req
        )

    def _bw_ensure_mask_buf(self, numel: int) -> torch.Tensor:
        buf = self._bw_mask_buf
        if buf is None or buf.numel() < numel:
            cap = max(numel, 512 * 1024)
            self._bw_mask_buf = torch.empty((cap,), dtype=torch.bool, device=self.device)
            buf = self._bw_mask_buf
        return buf[:numel]

    def _bw_build_linear_custom_mask(self, batch, bs: int, k: int) -> torch.Tensor:
        seq_lens_cpu = batch.seq_lens_cpu
        if seq_lens_cpu is None:
            seq_lens_cpu = batch.seq_lens.detach().to("cpu")
        if bs == 1:
            slen = int(seq_lens_cpu[0].item())
            row_w = slen + k
            m2d = self._bw_ensure_mask_buf(k * row_w).view(k, row_w)
            if slen > 0:
                m2d[:, :slen].fill_(True)
            m2d[:, slen:].copy_(self._bw_lin_tril)
            return m2d.view(-1)

        total = sum((int(seq_lens_cpu[i].item()) + k) * k for i in range(bs))
        flat = self._bw_ensure_mask_buf(total)
        off = 0
        for i in range(bs):
            slen = int(seq_lens_cpu[i].item())
            row_w = slen + k
            seg = k * row_w
            m2d = flat[off : off + seg].view(k, row_w)
            if slen > 0:
                m2d[:, :slen].fill_(True)
            m2d[:, slen:].copy_(self._bw_lin_tril)
            off += seg
        return flat

    def _bw_sync_and_match(self, batch) -> Tuple[bool, List[int], torch.Tensor]:
        """Synchronize incremental accepted tokens into C++20 store and match batch.

        Returns `(any_hit, anchor_ids, draft_tokens_cpu_2d [bs, K])`.
        """
        reqs = batch.reqs
        bs = len(reqs)
        k = int(self.draft_token_num)
        pending = [req.inflight_steps > 1 for req in reqs]

        prev_toks_list: List[int] = []
        prev_lens_list: List[int] = [0] * bs
        if any(pending):
            spec_info = batch.spec_info
            prev_toks = spec_info.accept_tokens
            prev_lens = spec_info.accept_lens
            if not prev_toks.is_cpu:
                prev_toks = prev_toks.cpu()
                prev_lens = prev_lens.cpu()
            prev_toks_list = prev_toks.tolist()
            raw_lens = prev_lens.tolist()
            prev_lens_list = [n if p else 0 for n, p in zip(raw_lens, pending)]

        rids: List[str] = []
        anchors: List[int] = []
        for i, req in enumerate(reqs):
            self._bw_seed_request(req)
            rid = req.rid
            rids.append(rid)

            plen = prev_lens_list[i]
            inflight_toks = (
                prev_toks_list[i * k : i * k + plen] if plen > 0 else []
            )
            out_ids = req.output_ids
            self._bw_tracker.record_output_ref(rid, out_ids)
            total_out = len(out_ids) + len(inflight_toks)
            prev_appended = self._bw_total_appended.get(rid, 0)
            delta = total_out - prev_appended

            if delta > 0:
                if delta <= len(inflight_toks):
                    new_toks = inflight_toks[len(inflight_toks) - delta :]
                else:
                    from_out = delta - len(inflight_toks)
                    new_toks = list(out_ids[len(out_ids) - from_out :]) + inflight_toks
                self._bw_suffix.append(rid, new_toks)
                self._bw_total_appended[rid] = total_out
                if rid not in self._bw_tr_cpu_last_tok:
                    prompt_ids = getattr(req, "origin_input_ids_unpadded", None)
                    if prompt_ids is not None and len(prompt_ids) > 0:
                        self._bw_tr_cpu_last_tok[rid] = int(prompt_ids[-1])
                self._bw_tr_cpu_record_transitions(rid, new_toks)

                # Update lightweight standalone cooldown/streak from previous step.
                if self._bw_last_was_verify.get(rid, False):
                    if delta <= 1:
                        self._bw_cooldown[rid] = self._bw_miss_cooldown
                        self._bw_streak[rid] = 0
                    else:
                        self._bw_cooldown[rid] = 0
                        self._bw_streak[rid] = self._bw_streak.get(rid, 0) + 1
                else:
                    cd = self._bw_cooldown.get(rid, 0)
                    if cd > 0:
                        self._bw_cooldown[rid] = cd - 1

            if inflight_toks:
                anchor = int(inflight_toks[-1])
            elif out_ids:
                anchor = int(out_ids[-1])
            else:
                anchor = int(req.origin_input_ids_unpadded[-1])
            anchors.append(anchor)

        max_draft = max(k - 1, 1)
        out_cont = self._bw_out_cont[:bs]
        out_meta = self._bw_out_meta[:bs]
        self._bw_suffix.match_batch(
            rids,
            anchors,
            max_draft=max_draft,
            min_match=min(self._bw_min_match_cold, self._bw_min_match_hot),
            out_cont_tokens=out_cont,
            out_meta=out_meta,
        )

        any_hit = False
        draft_host = self._bw_draft_host[:bs]
        for i, rid in enumerate(rids):
            anchor = anchors[i]
            draft_host[i, 0] = anchor
            aligned = int(out_meta[i, 0].item())
            mlen = int(out_meta[i, 1].item())
            clen = int(out_meta[i, 2].item())
            cd = self._bw_cooldown.get(rid, 0)
            streak = self._bw_streak.get(rid, 0)
            req_min_match = (
                self._bw_min_match_hot if streak >= 1 else self._bw_min_match_cold
            )
            if (
                aligned
                and cd == 0
                and mlen >= req_min_match
                and clen >= self._bw_min_cont
                and k > 1
            ):
                any_hit = True
                use_n = min(clen, k - 1)
                draft_host[i, 1 : 1 + use_n] = out_cont[i, :use_n]
                if 1 + use_n < k:
                    draft_host[i, 1 + use_n :].fill_(anchor)
            else:
                if k > 1:
                    draft_host[i, 1:].fill_(anchor)

        return any_hit, anchors, draft_host

    def _bw_forward_decode_bypass(
        self, batch, anchors: List[int], on_publish, pp_proxy_tensors
    ):
        """Zero-regression 1-token CUDA-graphed DECODE bypass on suffix miss."""
        bs = len(batch.reqs)
        k = int(self.draft_token_num)
        dev = self.device
        prefix_lens = batch.seq_lens
        prefix_lens_cpu = batch.seq_lens_cpu
        prefix_lens_sum = batch.seq_lens_sum
        orig_seq_lens = batch.orig_seq_lens
        orig_spec_info = batch.spec_info

        for i, a in enumerate(anchors):
            self._bw_anchor_host[i] = a
        anchor_gpu = self._bw_anchor_gpu[:bs]
        anchor_gpu.copy_(self._bw_anchor_host[:bs], non_blocking=True)

        # Slot 0 of the pre-allocated K-token verify window is the exact 1-token
        # decode write location; unused slots [1..K-1] are reclaimed by the
        # scheduler when new_seq_lens = prefix_lens + 1.
        one_loc = assign_extend_cache_locs_func(
            req_pool_indices=batch.req_pool_indices,
            req_to_token=batch.req_to_token_pool.req_to_token,
            start_offset=prefix_lens,
            end_offset=prefix_lens + 1,
            batch_size=bs,
            draft_token_num=1,
            device=dev,
        )

        mr = self.model_runner
        orig_cg_runner = mr.decode_cuda_graph_runner
        orig_spec_algo = mr.spec_algorithm
        try:
            batch.forward_mode = ForwardMode.DECODE
            batch.input_ids = anchor_gpu
            batch.out_cache_loc = one_loc
            batch.spec_info = None
            batch.seq_lens = prefix_lens + 1
            batch.seq_lens_cpu = (
                None if prefix_lens_cpu is None else (prefix_lens_cpu + 1)
            )
            batch.seq_lens_sum = (
                None if prefix_lens_sum is None else int(prefix_lens_sum) + bs
            )
            if orig_seq_lens is not None:
                batch.orig_seq_lens = orig_seq_lens + 1

            mr.decode_cuda_graph_runner = self._bw_decode_graph_runner
            mr.spec_algorithm = SpeculativeAlgorithm.NONE
            batch_result = self.target_worker.forward_batch_generation(
                batch, pp_proxy_tensors=pp_proxy_tensors, is_verify=False
            )
        finally:
            mr.decode_cuda_graph_runner = orig_cg_runner
            mr.spec_algorithm = orig_spec_algo
            batch.seq_lens = prefix_lens
            batch.seq_lens_cpu = prefix_lens_cpu
            batch.seq_lens_sum = prefix_lens_sum
            batch.orig_seq_lens = orig_seq_lens
            batch.spec_info = orig_spec_info
            batch.forward_mode = ForwardMode.DECODE

        predict = batch_result.next_token_ids
        self._bw_observe_token_recycling(anchor_gpu, batch_result.logits_output)
        accept_lens = torch.ones((bs,), dtype=torch.int32, device=dev)
        new_seq_lens = prefix_lens + 1
        accept_tokens_2d = torch.zeros((bs, k), dtype=torch.int32, device=dev)
        accept_tokens_2d[:, 0] = predict.to(torch.int32)
        accept_tokens = accept_tokens_2d.flatten()

        if on_publish is not None:
            on_publish(new_seq_lens)

        for req in batch.reqs:
            self._bw_last_was_verify[req.rid] = False
        self._bw_stats["decode_bypass_steps"] += 1
        self._bw_stats["verify_misses"] += 1
        self._bw_stats["total_accepted_tokens"] += bs

        next_draft_input = NgramVerifyInput(
            draft_token_num=k,
            new_seq_lens=new_seq_lens,
            accept_tokens=accept_tokens,
            accept_lens=accept_lens,
        )
        return GenerationBatchResult(
            logits_output=batch_result.logits_output,
            next_token_ids=accept_tokens,
            can_run_cuda_graph=batch_result.can_run_cuda_graph,
            accept_lens=accept_lens,
            new_seq_lens=new_seq_lens,
            next_draft_input=next_draft_input,
            speculative_num_draft_tokens=self.speculative_num_draft_tokens,
        )

    def _bw_cleanup_departed(self, batch) -> None:
        cur_rids = [req.rid for req in batch.reqs]
        cur_set = _TypedRidSet(cur_rids)
        for rid in list(self._bw_tr_cpu_last_tok.keys()):
            if rid not in cur_set:
                self._bw_tr_cpu_last_tok.pop(rid, None)
        self._bw_tracker.on_decode_step_done(cur_rids)
        self._prev_decode_rids = cur_set

    def _bw_forward_batch_generation(
        self, batch, on_publish=None, pp_proxy_tensors=None
    ):
        fwd_stream = torch.get_device_module(self.device).current_stream()
        record_stream_for_v2_verify(batch, None, fwd_stream)
        bs = len(batch.reqs)
        k = int(self.draft_token_num)

        if batch.forward_mode.is_decode():
            set_time_batch(batch.reqs, "set_spec_draft_start_time", trace_only=True)
            any_hit, anchors, draft_host = self._bw_sync_and_match(batch)
            set_time_batch(batch.reqs, "set_spec_draft_end_time", trace_only=True)

            recycle_draft_gpu = None
            if not any_hit:
                recycle_draft_gpu = self._bw_try_token_recycling_draft(
                    anchors, bs, k
                )

            can_bypass = (
                not any_hit
                and recycle_draft_gpu is None
                and self._bw_enable_bypass
                and self._bw_decode_graph_runner is not None
                and bs <= self._bw_decode_graph_runner.max_bs
            )
            if can_bypass:
                res = self._bw_forward_decode_bypass(
                    batch, anchors, on_publish, pp_proxy_tensors
                )
                self._bw_cleanup_departed(batch)
                return res

            # Linear causal TARGET_VERIFY path using constant pre-allocated indices.
            draft_tokens = self.draft_tokens_batch[bs]
            if recycle_draft_gpu is not None:
                draft_tokens.copy_(recycle_draft_gpu.reshape(-1), non_blocking=True)
                self._bw_stats["token_recycling_steps"] += 1
            else:
                draft_tokens.copy_(draft_host.reshape(-1), non_blocking=True)
            positions = self.positions_batch[bs]
            positions.copy_(
                (batch.seq_lens[:, None] + self._bw_lin_pos_offsets[None, :]).reshape(-1)
            )
            retrieve_index = self._bw_lin_ret_idx[:bs]
            retrieve_next_token = self._bw_lin_next_tok[:bs]
            retrieve_next_sibling = self._bw_lin_next_sib[:bs]
            custom_mask = self._bw_build_linear_custom_mask(batch, bs, k)

            batch.forward_mode = ForwardMode.TARGET_VERIFY
            batch.input_ids = draft_tokens
            batch.out_cache_loc = assign_extend_cache_locs_func(
                req_pool_indices=batch.req_pool_indices,
                req_to_token=batch.req_to_token_pool.req_to_token,
                start_offset=batch.seq_lens,
                end_offset=batch.seq_lens + k,
                batch_size=bs,
                draft_token_num=k,
                device=self.device,
            )
            prepare_mamba_track_for_verify(batch)

            verify_input = NgramVerifyInput(
                draft_token=draft_tokens,
                custom_mask=custom_mask,
                positions=positions,
                retrieve_index=retrieve_index,
                retrieve_next_token=retrieve_next_token,
                retrieve_next_sibling=retrieve_next_sibling,
                draft_token_num=k,
            )
            batch.spec_info = verify_input

            verify = self.model_runner.sampling_pipeline.bind_verify(
                batch, VerifyRows.tree(verify_input, full_mask=True)
            )
            batch_result = self.target_worker.forward_batch_generation(
                batch, pp_proxy_tensors=pp_proxy_tensors, is_verify=True
            )
            logits_output, can_run_cuda_graph = (
                batch_result.logits_output,
                batch_result.can_run_cuda_graph,
            )

            host_tree = None
            if verify.needs_host_tree:
                host_draft = (
                    recycle_draft_gpu.detach().to("cpu")
                    if recycle_draft_gpu is not None
                    else draft_host.clone()
                )
                host_tree = HostVerifyTree.from_host(
                    self._bw_lin_host_next_tok[:bs],
                    self._bw_lin_host_next_sib[:bs],
                    host_draft,
                )
            logits, sampling_info = verify.adjust(
                logits_output,
                host_tree=host_tree,
                barrier=None,
            )
            accept = accept_draft_tree(
                batch,
                logits,
                sampling_info,
                watermark=verify.watermark is not None,
                verify_input=verify_input,
                logits_output=logits_output,
                speculative_runtime_hooks=self._speculative_runtime_hooks,
            )
            accept = verify.commit(accept, logits_output=logits_output)
            predict, accept_lens, accept_index = (
                accept.tokens,
                accept.accept_lens,
                accept.accept_index,
            )
            # Update GPU Token Recycling table ONLY from accepted positions (skipping
            # rejected/padded slots via prev_tok = -1 sentinel, with zero GPU->CPU syncs).
            if self._bw_enable_token_recycling and self._bw_recycle_table is not None:
                flat_acc_idx = accept_index.reshape(-1).to(torch.int64)
                valid_acc = flat_acc_idx >= 0
                safe_acc_idx = flat_acc_idx.clamp(min=0)
                acc_prev = torch.where(
                    valid_acc,
                    draft_tokens.index_select(0, safe_acc_idx),
                    torch.full_like(safe_acc_idx, -1, dtype=draft_tokens.dtype),
                )
                self._bw_observe_token_recycling(
                    acc_prev, logits_output, pos_indices=safe_acc_idx
                )
            new_seq_lens = batch.seq_lens + accept_lens
            commit_mamba_states_after_verify(
                self.target_worker,
                batch,
                accept_lens,
                accept_index,
                k,
            )
            accept_tokens = predict[accept_index.clamp(min=0)].flatten()
            next_token_ids = accept_tokens

            # Accepted linear chain slots are already contiguous [0..accept_len-1],
            # so KV compaction is a strict no-op (zero DRAM traffic).
            if on_publish is not None:
                on_publish(new_seq_lens)

            for req in batch.reqs:
                self._bw_last_was_verify[req.rid] = True
            self._bw_stats["verify_steps"] += 1
            if any_hit:
                self._bw_stats["verify_hits"] += 1
            else:
                self._bw_stats["verify_misses"] += 1
            self._bw_cleanup_departed(batch)
            batch.forward_mode = ForwardMode.DECODE

            next_draft_input = NgramVerifyInput(
                draft_token_num=k,
                new_seq_lens=new_seq_lens,
                accept_tokens=accept_tokens,
                accept_lens=accept_lens,
            )
            return GenerationBatchResult(
                logits_output=logits_output,
                next_token_ids=next_token_ids,
                can_run_cuda_graph=can_run_cuda_graph,
                accept_lens=accept_lens,
                new_seq_lens=new_seq_lens,
                next_draft_input=next_draft_input,
                speculative_num_draft_tokens=self.speculative_num_draft_tokens,
            )

        # Extend / idle path: kick off async shadow view indexing BEFORE target
        # prefill so Rust batch encoding overlaps 100% with GPU prefill, and
        # clean up prefill-only / aborted requests cleanly.
        if batch.forward_mode.is_extend():
            self._bw_stats["seed_reqs"] += self._bw_tracker.on_extend_begin(
                batch.reqs, chunked_req=batch.chunked_req
            )
        elif batch.forward_mode.is_idle():
            self._bw_tracker.on_idle()
            self._prev_decode_rids = set()
            self._bw_tr_cpu_last_tok.clear()
        accept_lens = torch.ones(bs, dtype=torch.int32, device=self.device)
        batch_result = self.target_worker.forward_batch_generation(
            batch, pp_proxy_tensors=pp_proxy_tensors
        )
        if batch.forward_mode.is_extend():
            self.insert_prompt_tails(batch)
        logits_output, predict, can_run_cuda_graph = (
            batch_result.logits_output,
            batch_result.next_token_ids,
            batch_result.can_run_cuda_graph,
        )
        new_seq_lens = batch.seq_lens.clone()
        accept_tokens = torch.zeros(bs, k, dtype=torch.int32, device=self.device)
        accept_tokens[:, 0] = predict
        accept_tokens = accept_tokens.flatten()

        if on_publish is not None:
            on_publish(new_seq_lens)

        next_draft_input = NgramVerifyInput(
            draft_token_num=k,
            new_seq_lens=new_seq_lens,
            accept_tokens=accept_tokens,
            accept_lens=accept_lens,
        )
        return GenerationBatchResult(
            logits_output=logits_output,
            next_token_ids=predict,
            can_run_cuda_graph=can_run_cuda_graph,
            accept_lens=accept_lens,
            new_seq_lens=new_seq_lens,
            next_draft_input=next_draft_input,
            speculative_num_draft_tokens=self.speculative_num_draft_tokens,
        )

    NGRAMWorker.__init__ = _bw_init
    NGRAMWorker.alloc_memory_pool = _bw_alloc_memory_pool
    NGRAMWorker.init_cuda_graphs = _bw_init_cuda_graphs
    NGRAMWorker.clear_cache_pool = _bw_clear_cache_pool
    NGRAMWorker._bw_tr_cpu_record_transitions = _bw_tr_cpu_record_transitions
    NGRAMWorker._bw_tr_cpu_has_warm_chain = _bw_tr_cpu_has_warm_chain
    NGRAMWorker._bw_observe_token_recycling = _bw_observe_token_recycling
    NGRAMWorker._bw_try_token_recycling_draft = _bw_try_token_recycling_draft
    NGRAMWorker._bw_seed_request = _bw_seed_request
    NGRAMWorker.insert_prompt_tails = _bw_insert_prompt_tails
    NGRAMWorker._bw_ensure_mask_buf = _bw_ensure_mask_buf
    NGRAMWorker._bw_build_linear_custom_mask = _bw_build_linear_custom_mask
    NGRAMWorker._bw_sync_and_match = _bw_sync_and_match
    NGRAMWorker._bw_forward_decode_bypass = _bw_forward_decode_bypass
    NGRAMWorker._bw_cleanup_departed = _bw_cleanup_departed
    NGRAMWorker.forward_batch_generation = _bw_forward_batch_generation
    nw_mod._BLACKWELL_NVFP4_SUFFIX_PATCHED = True

    _PATCHED = True
    logger.info(
        "[blackwell-nvfp4] Registered SGLang 256K C++20 suffix hook on NGRAMWorker."
    )
