"""Unified Stage-0 Suffix Lookup + Stage-1 DFlash-2 CandidateSelector Tree controller.

Plugs cleanly into DFlashWorkerV2 via 4 minimal hooks:
  1. `init_cuda_graphs`: captures bs=1..2 V=64 MuseTreeDecodeCudaGraphRunner.
  2. `on_prefill_done`: seeds prompt tokens + stages prefill's first token in pinned ring.
  3. `try_hybrid_decode`: runs Tier C (K=128 causal), Tier A (V=64 causal, 0 ms draft),
     Tier B (V=64 Hybrid Branch-0 suffix graft + DFlash-2 tree), or Stage-1 (V=64 pure
     DFlash-2 CandidateSelector tree) for bs <= 2; returns None for bs >= 3 so multi-user
     batches stay 100% on the untouched K=16 async overlap path.
  4. `stage_stock_decode_result`: keeps the pinned D2H ring populated when Stage-0 is
     enabled without Stage-1 tree (Phase 1 ablation) and a step falls back to stock K=16.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import torch

from sglang.kernels.ops.speculative.cache_locs import assign_extend_cache_locs_func
from sglang.kernels.ops.speculative.dflash import (
    compute_dflash_correct_drafts_and_bonus,
)
from sglang.srt.kernel_plugins.nvidia.speculative_runtime import (
    STOCK_SPECULATIVE_RUNTIME_HOOKS,
)
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.runtime_context import get_parallel
from sglang.srt.sampling.verify_accept import BlockAccept
from sglang.srt.sampling.verify_rows import VerifyRows
from sglang.srt.speculative.dflash_info import DFlashVerifyInput
from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
from sglang.srt.speculative.dflash_utils import (
    block_accept_tokens,
    compute_dflash_sampling_correct_drafts_and_bonus,
    is_dflash_sampling_verify_available,
)
from sglang.srt.speculative.eagle_info import EagleVerifyInput
from sglang.srt.speculative.eagle_utils import eagle_prepare_for_verify
from sglang.srt.speculative.eagle_worker_common import accept_draft_tree
from sglang.srt.speculative.muse_kv_compact import TargetKVCompactor
from sglang.srt.speculative.muse_suffix_lookup import MuseSuffixLookup, mode_to_id
from sglang.srt.speculative.muse_tree_extractor import MuseTreeBuilder
from sglang.srt.speculative.muse_tree_graph_runner import (
    MuseLinearStage0CudaGraphRunner,
    MuseTreeDecodeCudaGraphRunner,
)

logger = logging.getLogger(__name__)


class MuseHybridSpecController:
    """Orchestrates Stage-0 suffix lookup and Stage-1 V=64 DFlash-2 tree verification."""

    def __init__(self, worker) -> None:
        self.worker = worker
        self.device = worker.device
        self.stage0_suffix = os.environ.get("MUSE_TURBO_STAGE0_SUFFIX", "1") == "1"
        self.stage1_tree = os.environ.get("MUSE_TURBO_STAGE1_TREE", "1") == "1"
        self.tier_c_k128 = os.environ.get("MUSE_TURBO_TIER_C_K128", "1") == "1"
        self.tree_v = int(os.environ.get("MUSE_TURBO_TREE_V", "32"))
        self.mega_k = int(os.environ.get("MUSE_TURBO_MAX_VERIFY_TOKENS", "512"))
        self.max_bs = int(os.environ.get("MUSE_TURBO_HYBRID_MAX_BS", "2"))
        self.greedy_tau = float(os.environ.get("MUSE_TURBO_TREE_TAU", "0.65"))
        self.spine_thresh = float(os.environ.get("MUSE_TURBO_SPINE_THRESH", "0.20"))
        self.hybrid_graft_max = int(
            os.environ.get("MUSE_TURBO_GRAFT_MAX", str(min(24, max(12, self.tree_v // 2))))
        )
        self.tier_a_min_match = int(os.environ.get("MUSE_TURBO_TIER_A_MATCH", "4"))
        self.tier_a_min_cont = int(
            os.environ.get(
                "MUSE_TURBO_TIER_A_CONT", "28" if self.stage1_tree else "20"
            )
        )

        self.suffix_lookup = MuseSuffixLookup() if self.stage0_suffix else None
        self.tree_builder: Optional[MuseTreeBuilder] = None
        self.tree_graph_runner: Optional[MuseTreeDecodeCudaGraphRunner] = None
        self.linear_graph_runners: Dict[int, MuseLinearStage0CudaGraphRunner] = {}
        self.kv_compactor: Optional[TargetKVCompactor] = None

        # 2-slot rid-keyed pinned host staging ring for zero-stall overlap readback.
        self._stage_slot = 0
        self._pinned_tokens = [
            torch.zeros((self.max_bs, self.mega_k), dtype=torch.int64, pin_memory=True)
            for _ in range(2)
        ]
        self._pinned_lens = [
            torch.zeros((self.max_bs,), dtype=torch.int32, pin_memory=True)
            for _ in range(2)
        ]
        self._pinned_anchor = [
            torch.zeros((self.max_bs,), dtype=torch.int64, pin_memory=True)
            for _ in range(2)
        ]
        # rid -> (slot, row_idx, mode, match_len)
        self._prev_staged: Dict[str, Tuple[int, int, str, int]] = {}
        self._active_rids: set[str] = set()

        # Preallocated tiny helper tensors
        self._arange_mega = torch.arange(
            self.mega_k, dtype=torch.int64, device=self.device
        )
        self._linear_draft_buf = torch.zeros(
            (1, self.mega_k), dtype=torch.int64, device=self.device
        )
        self._linear_host_buf = torch.zeros(
            (1, self.mega_k), dtype=torch.int64, pin_memory=True
        )
        # Preallocated zero-copy CPU/pinned buffers for native C++ suffix matching.
        self._out_cont_slot = 0
        self._suffix_out_cont = [
            torch.zeros(
                (self.max_bs, max(1, self.mega_k - 1)),
                dtype=torch.int64,
                pin_memory=True,
            )
            for _ in range(2)
        ]
        self._suffix_out_meta = torch.zeros((self.max_bs, 5), dtype=torch.int32)
        self._suffix_req_keys = torch.zeros((self.max_bs,), dtype=torch.int64)
        self._suffix_prev_tokens = torch.zeros(
            (self.max_bs, self.mega_k), dtype=torch.int64
        )
        self._suffix_prev_lens = torch.zeros((self.max_bs,), dtype=torch.int32)
        self._suffix_prev_modes = torch.zeros((self.max_bs,), dtype=torch.int32)
        self._suffix_prev_mls = torch.zeros((self.max_bs,), dtype=torch.int32)
        self._suffix_anchors = torch.zeros((self.max_bs,), dtype=torch.int64)
        self._suffix_empty_prev = torch.empty((self.max_bs, 0), dtype=torch.int64)
        self._step_counters = {
            "tier_e": 0,
            "tier_d": 0,
            "tier_c": 0,
            "tier_a": 0,
            "tier_b": 0,
            "stage1": 0,
            "fallback": 0,
        }
        self._linear_cg_hits: Dict[int, int] = {}
        self._linear_eager_hits: Dict[int, int] = {}

        logger.info(
            "MuseHybridSpecController initialized: stage0=%s suffix_backend=%s "
            "stage1_tree=%s tier_c_k128=%s V=%d mega_K=%d max_bs=%d tau=%.2f spine=%.2f",
            self.stage0_suffix,
            self.suffix_lookup.backend_name if self.suffix_lookup is not None else "disabled",
            self.stage1_tree,
            self.tier_c_k128,
            self.tree_v,
            self.mega_k,
            self.max_bs,
            self.greedy_tau,
            self.spine_thresh,
        )

    def init_cuda_graphs(self, capture_decode_cuda_graph: bool) -> None:
        self.tree_builder = MuseTreeBuilder(
            max_bs=self.max_bs,
            verify_width=self.tree_v,
            device=self.device,
        )
        if not capture_decode_cuda_graph:
            return
        if not (self.stage1_tree or self.stage0_suffix):
            return
        target_runner = self.worker.target_worker.model_runner
        primary_runner = target_runner.decode_cuda_graph_runner
        if primary_runner is None:
            return
        try:
            self.tree_graph_runner = MuseTreeDecodeCudaGraphRunner(
                target_runner,
                verify_width=self.tree_v,
                capture_bs=[b for b in (1, 2) if b <= self.max_bs],
            )
        except Exception as e:
            logger.warning(
                "MuseTreeDecodeCudaGraphRunner capture failed; falling back to eager V=%d verify: %s",
                self.tree_v,
                e,
                exc_info=True,
            )
            self.tree_graph_runner = None

        if self.stage0_suffix:
            primary_max_tokens = int(getattr(primary_runner, "max_num_token", 0))
            min_free_bytes = int(0.5 * 1024 * 1024 * 1024)
            for linear_k in (64, 128):
                if linear_k > self.mega_k:
                    continue
                if linear_k > primary_max_tokens:
                    logger.info(
                        "Skipping Stage-0 K=%d CUDA graph capture: exceeds primary max_num_token=%d",
                        linear_k,
                        primary_max_tokens,
                    )
                    continue
                try:
                    free_bytes, _ = torch.cuda.mem_get_info(self.device)
                except Exception:
                    free_bytes = min_free_bytes
                if free_bytes < min_free_bytes:
                    logger.warning(
                        "Skipping Stage-0 K=%d CUDA graph capture: free VRAM %.2f GiB < 0.50 GiB",
                        linear_k,
                        free_bytes / (1024.0**3),
                    )
                    continue
                try:
                    self.linear_graph_runners[linear_k] = (
                        MuseLinearStage0CudaGraphRunner(
                            target_runner,
                            verify_k=linear_k,
                            capture_bs=[1],
                        )
                    )
                except Exception as e:
                    logger.warning(
                        "MuseLinearStage0CudaGraphRunner K=%d capture failed; falling back to eager verify: %s",
                        linear_k,
                        e,
                        exc_info=True,
                    )
            logger.info(
                "MuseHybridSpecController Stage-0 linear CUDA graphs ready: captured_K=%s",
                sorted(self.linear_graph_runners.keys()),
            )

    def _ensure_kv_compactor(self) -> TargetKVCompactor:
        if self.kv_compactor is None:
            pool = self.worker.target_worker.model_runner.token_to_kv_pool_allocator.get_kvcache()
            self.kv_compactor = TargetKVCompactor(pool)
        return self.kv_compactor

    def on_prefill_before_publish(
        self, batch: ScheduleBatch, next_token_ids: torch.Tensor
    ) -> None:
        if self.suffix_lookup is None or batch.forward_mode.is_idle():
            return
        bs = len(batch.reqs)
        for req in batch.reqs:
            if req is batch.chunked_req:
                continue
            prompt_ids = req.origin_input_ids_unpadded
            if isinstance(prompt_ids, torch.Tensor):
                self.suffix_lookup.seed_prompt_tensor(req.rid, prompt_ids)
            else:
                self.suffix_lookup.seed_prompt(req.rid, prompt_ids)
        if bs <= self.max_bs:
            slot = self._stage_slot
            self._stage_slot ^= 1
            self._pinned_tokens[slot][:bs, 0].copy_(
                next_token_ids[:bs].to(torch.int64), non_blocking=True
            )
            self._pinned_lens[slot][:bs].fill_(1)
            self._pinned_anchor[slot][:bs].copy_(
                next_token_ids[:bs].to(torch.int64), non_blocking=True
            )
            for i, req in enumerate(batch.reqs):
                if req is not batch.chunked_req:
                    self._prev_staged[req.rid] = (slot, i, "prefill", 0)

    def stage_decode_before_publish(
        self,
        batch: ScheduleBatch,
        out_tokens_2d: torch.Tensor,
        accept_lens: torch.Tensor,
        bonus_tokens: torch.Tensor,
        modes: List[str],
        match_lens: Optional[List[int]] = None,
    ) -> None:
        """Enqueue non-blocking pinned D2H of accepted tokens right before on_publish()."""
        if self.suffix_lookup is None:
            return
        bs = len(batch.reqs)
        if bs > self.max_bs:
            return
        slot = self._stage_slot
        self._stage_slot ^= 1
        w = min(int(out_tokens_2d.shape[1]), self.mega_k)
        self._pinned_tokens[slot][:bs, :w].copy_(
            out_tokens_2d[:bs, :w].to(torch.int64), non_blocking=True
        )
        self._pinned_lens[slot][:bs].copy_(
            accept_lens[:bs].to(torch.int32), non_blocking=True
        )
        self._pinned_anchor[slot][:bs].copy_(
            bonus_tokens[:bs].to(torch.int64), non_blocking=True
        )
        for i, req in enumerate(batch.reqs):
            ml = 0 if match_lens is None else int(match_lens[i])
            self._prev_staged[req.rid] = (slot, i, modes[i], ml)

    def _sync_and_query_suffix(
        self, batch: ScheduleBatch
    ) -> Tuple[List[bool], List[int], List[Any], List[int], List[int]]:
        bs = len(batch.reqs)
        if self.suffix_lookup is None:
            return [False] * bs, [0] * bs, [[] for _ in range(bs)], [0] * bs, [0] * bs

        cur_rids = {req.rid for req in batch.reqs}
        departed = self._active_rids - cur_rids
        for rid in departed:
            self.suffix_lookup.erase(rid)
            self._prev_staged.pop(rid, None)
        self._active_rids = cur_rids

        # Zero-copy native tensor fast path: pass already-allocated pinned CPU
        # tensors straight into torch.ops.blackwell_nvfp4.suffix_store_sync_and_match_batch
        # (or ctypes C-ABI via data_ptr()) and write continuations directly into a
        # 2-slot pinned output ring with zero `.tolist()` round-trip.
        if self.suffix_lookup.is_native:
            rids: List[str] = []
            staged_entries = []
            can_direct_pinned = True
            shared_slot: Optional[int] = None
            all_append_inflight = True

            for i, req in enumerate(batch.reqs):
                rid = req.rid
                rids.append(rid)
                meta = self.suffix_lookup.ensure_native_meta(rid)
                if not meta.prompt_seeded:
                    prompt_ids = req.origin_input_ids_unpadded
                    if isinstance(prompt_ids, torch.Tensor):
                        self.suffix_lookup.seed_prompt_tensor(rid, prompt_ids)
                    else:
                        self.suffix_lookup.seed_prompt(rid, prompt_ids)

                cur_out_len = len(req.output_ids)
                if cur_out_len > meta.synced_output_len:
                    self.suffix_lookup.append_tokens(
                        rid, req.output_ids[meta.synced_output_len : cur_out_len]
                    )
                    meta.synced_output_len = cur_out_len

                staged = self._prev_staged.pop(rid, None)
                staged_entries.append((req, meta, cur_out_len, staged))
                if staged is None:
                    can_direct_pinned = False
                    all_append_inflight = False
                else:
                    slot, row_idx, prev_mode, prev_ml = staged
                    if shared_slot is None:
                        shared_slot = slot
                    elif shared_slot != slot:
                        can_direct_pinned = False
                    if row_idx != i:
                        can_direct_pinned = False
                    if not (req.inflight_steps > 1 and cur_out_len >= meta.synced_output_len):
                        can_direct_pinned = False
                        all_append_inflight = False

            out_slot = self._out_cont_slot
            self._out_cont_slot ^= 1
            out_cont_buf = self._suffix_out_cont[out_slot][:bs]
            out_meta_buf = self._suffix_out_meta[:bs]
            req_keys_buf = self._suffix_req_keys[:bs]
            modes_buf = self._suffix_prev_modes[:bs]
            mls_buf = self._suffix_prev_mls[:bs]

            if can_direct_pinned and shared_slot is not None:
                pinned_lens = self._pinned_lens[shared_slot][:bs]
                for i, (req, meta, cur_out_len, staged) in enumerate(staged_entries):
                    _, _, prev_mode, prev_ml = staged
                    prev_len = int(pinned_lens[i].item())
                    if prev_len > 0:
                        meta.synced_output_len = cur_out_len + prev_len
                    modes_buf[i] = mode_to_id(prev_mode)
                    mls_buf[i] = int(prev_ml)
                self.suffix_lookup.sync_and_match_tensors(
                    rids,
                    self._pinned_tokens[shared_slot][:bs],
                    pinned_lens,
                    modes_buf,
                    mls_buf,
                    self._pinned_anchor[shared_slot][:bs],
                    max_draft=self.mega_k - 1,
                    min_match=3,
                    out_cont_tokens=out_cont_buf,
                    out_meta=out_meta_buf,
                    req_keys_cpu=req_keys_buf,
                )
            else:
                lens_buf = self._suffix_prev_lens[:bs]
                anc_buf = self._suffix_anchors[:bs]
                prev_tok_buf = self._suffix_prev_tokens[:bs] if all_append_inflight else None
                for i, (req, meta, cur_out_len, staged) in enumerate(staged_entries):
                    if staged is None:
                        lens_buf[i] = 0
                        modes_buf[i] = 0
                        mls_buf[i] = 0
                        anc_buf[i] = -1
                        continue
                    slot, row_idx, prev_mode, prev_ml = staged
                    prev_len = int(self._pinned_lens[slot][row_idx].item())
                    anchor_id = int(self._pinned_anchor[slot][row_idx].item())
                    lens_buf[i] = prev_len
                    modes_buf[i] = mode_to_id(prev_mode)
                    mls_buf[i] = int(prev_ml)
                    anc_buf[i] = anchor_id
                    if (
                        req.inflight_steps > 1
                        and prev_len > 0
                        and cur_out_len >= meta.synced_output_len
                    ):
                        meta.synced_output_len = cur_out_len + prev_len
                        if prev_tok_buf is not None:
                            prev_tok_buf[i, :prev_len].copy_(
                                self._pinned_tokens[slot][row_idx, :prev_len]
                            )
                        else:
                            self.suffix_lookup.append_tokens(
                                req.rid, self._pinned_tokens[slot][row_idx, :prev_len]
                            )
                self.suffix_lookup.sync_and_match_tensors(
                    rids,
                    prev_tok_buf if prev_tok_buf is not None else self._suffix_empty_prev[:bs],
                    lens_buf,
                    modes_buf,
                    mls_buf,
                    anc_buf,
                    max_draft=self.mega_k - 1,
                    min_match=3,
                    out_cont_tokens=out_cont_buf,
                    out_meta=out_meta_buf,
                    req_keys_cpu=req_keys_buf,
                )

            meta_rows = out_meta_buf.tolist()
            aligned_list: List[bool] = []
            match_lens: List[int] = []
            conts: List[Any] = []
            cooldowns: List[int] = []
            streaks: List[int] = []
            for i in range(bs):
                al, ml, cl, cd, st = meta_rows[i]
                aligned_list.append(bool(al))
                match_lens.append(int(ml))
                conts.append(out_cont_buf[i, :cl])
                cooldowns.append(int(cd))
                streaks.append(int(st))
            return aligned_list, match_lens, conts, cooldowns, streaks

        rids = []
        prompts = []
        committed_outputs = []
        inflight_list: List[Optional[List[int]]] = []
        prev_modes: List[Optional[str]] = []
        prev_accept_lens: List[int] = []
        prev_match_lens: List[int] = []
        anchor_ids: List[Optional[int]] = []

        for req in batch.reqs:
            staged = self._prev_staged.pop(req.rid, None)
            inflight: Optional[List[int]] = None
            anchor_id: Optional[int] = None
            prev_mode: Optional[str] = None
            prev_len = 0
            prev_ml = 0
            if staged is not None:
                slot, row_idx, prev_mode, prev_ml = staged
                # Because FlashInfer has needs_cpu_seq_lens=True, FutureMap already
                # synchronized on_publish() before this step started.
                prev_len = int(self._pinned_lens[slot][row_idx].item())
                anchor_id = int(self._pinned_anchor[slot][row_idx].item())
                if req.inflight_steps > 1 and prev_len > 0:
                    inflight = self._pinned_tokens[slot][row_idx, :prev_len].tolist()
            rids.append(req.rid)
            prompts.append(req.origin_input_ids_unpadded)
            committed_outputs.append(req.output_ids)
            inflight_list.append(inflight)
            prev_modes.append(prev_mode)
            prev_accept_lens.append(prev_len)
            prev_match_lens.append(prev_ml)
            anchor_ids.append(anchor_id)

        return self.suffix_lookup.sync_and_match_batch(
            rids,
            prompts,
            committed_outputs,
            inflight_tokens=inflight_list,
            prev_modes=prev_modes,
            prev_accept_lens=prev_accept_lens,
            prev_match_lens=prev_match_lens,
            anchor_token_ids=anchor_ids,
            max_draft=self.mega_k - 1,
            min_match=3,
        )

    def _is_tier_a_eligible(
        self, match_len: int, cont_len: int, cooldown: int, streak: int
    ) -> bool:
        if cooldown != 0:
            return False
        return (
            streak >= 1
            and match_len >= self.tier_a_min_match
            and cont_len >= self.tier_a_min_cont
        ) or (match_len >= 10 and cont_len >= 48)

    def _resolve_prefix_lens_cpu(
        self, batch: ScheduleBatch, draft_input: DFlashDraftInputV2, prefix_lens: torch.Tensor
    ) -> Tuple[torch.Tensor, int]:
        bs = len(batch.reqs)
        if batch.seq_lens_cpu is not None:
            p = batch.seq_lens_cpu[:bs].to(torch.int64)
            return p, int(p.sum().item())
        p = prefix_lens[:bs].to("cpu", dtype=torch.int64)
        return p, int(p.sum().item())

    def _materialize_draft_kv(
        self,
        *,
        batch: ScheduleBatch,
        verify_iteration_ids,
        hidden_all: torch.Tensor,  # [bs * V, D_aux]
        accept_index: Optional[torch.Tensor],  # [bs, max_depth] or None if contiguous
        accept_lens: torch.Tensor,  # [bs]
        prefix_lens: torch.Tensor,  # [bs]
        verify_width: int,
        commit_width: int,
    ) -> None:
        """Project and write accepted target aux hidden states into DFlash-2 draft KV."""
        worker = self.worker
        bs = int(prefix_lens.shape[0])
        hidden_all_3d = hidden_all.view(bs, verify_width, -1)

        if accept_index is not None:
            # Gather along the accepted tree path [bs, commit_width].
            safe_idx = accept_index[:, :commit_width].clamp(min=0).reshape(-1)
            gathered_hidden = hidden_all[safe_idx]
        else:
            gathered_hidden = hidden_all_3d[:, :commit_width, :].reshape(
                -1, hidden_all_3d.shape[-1]
            )

        positions_2d = prefix_lens[:, None].to(torch.int64) + self._arange_mega[
            :commit_width
        ][None, :]
        positions_1d = positions_2d.reshape(-1)

        if worker.draft_kv_ring is not None:
            if commit_width == int(worker.block_size):
                ring_locs = worker.draft_kv_ring.block_locs(
                    batch.req_pool_indices, positions_1d, commit_width
                )
            else:
                req_of_token = (
                    batch.req_pool_indices[:bs]
                    .to(torch.int64)[:, None]
                    .expand(bs, commit_width)
                    .reshape(-1)
                )
                ring_locs = worker.draft_kv_ring.locs(req_of_token, positions_1d)
            cache_loc_1d = ring_locs
            cache_loc_2d = ring_locs.view(bs, commit_width)
            swa_loc_1d = None
        else:
            full_write = worker._draft_write_ids(verify_iteration_ids).view(
                bs, verify_width
            )
            cache_loc_2d = full_write[:, :commit_width].contiguous()
            cache_loc_1d = cache_loc_2d.reshape(-1)
            raw_swa = worker._draft_write_ids(
                verify_iteration_ids, IdSpaceKind.SLIDING_WINDOW
            )
            if raw_swa is not None:
                swa_loc_1d = (
                    raw_swa.view(bs, verify_width)[:, :commit_width]
                    .contiguous()
                    .reshape(-1)
                )
            else:
                swa_loc_1d = None

        worker._append_target_hidden_decode(
            target_hidden=gathered_hidden,
            cache_loc=cache_loc_1d,
            cache_loc_2d=cache_loc_2d,
            positions=positions_1d,
            commit_lens=accept_lens,
            swa_cache_loc=swa_loc_1d,
        )

    def _run_linear_stage0(
        self,
        *,
        batch: ScheduleBatch,
        draft_input: DFlashDraftInputV2,
        prefix_lens: torch.Tensor,
        prefix_lens_cpu: torch.Tensor,
        cont: Any,
        verify_k: int,
        mode_name: str,
        match_len: int,
        on_publish,
    ) -> GenerationBatchResult:
        """Pure causal Stage-0 verify for K in {64, 128, 256} (0 ms draft, no custom_mask)."""
        worker = self.worker
        K = int(verify_k)
        device = self.device
        bs = 1

        # Build [1, K] draft tokens: [anchor, cont[0..K-2]]
        if isinstance(cont, torch.Tensor):
            clen = min(int(cont.shape[0]), K - 1)
            if clen > 0:
                self._linear_draft_buf[0, 1 : 1 + clen].copy_(
                    cont[:clen], non_blocking=True
                )
            if 1 + clen < K:
                self._linear_draft_buf[0, 1 + clen : K].zero_()
        else:
            clen = min(len(cont), K - 1)
            self._linear_host_buf[0, 1 : 1 + clen] = torch.as_tensor(
                cont[:clen], dtype=torch.int64
            )
            if 1 + clen < K:
                self._linear_host_buf[0, 1 + clen : K].zero_()
            self._linear_draft_buf[0, 1:K].copy_(
                self._linear_host_buf[0, 1:K], non_blocking=True
            )
        self._linear_draft_buf[0, 0].copy_(draft_input.bonus_tokens[0])
        draft_tokens = self._linear_draft_buf[:, :K]  # [1, K]

        positions_2d = prefix_lens[:, None].to(torch.int64) + self._arange_mega[:K][
            None, :
        ]
        positions = positions_2d.reshape(-1)
        verify_out_cache_loc = assign_extend_cache_locs_func(
            req_pool_indices=batch.req_pool_indices,
            req_to_token=worker.model_runner.req_to_token_pool.req_to_token,
            start_offset=prefix_lens,
            end_offset=prefix_lens + K,
            batch_size=bs,
            draft_token_num=K,
            device=device,
        )
        iteration_ids = worker.target_worker.model_runner.runner_ids.plan(
            req_pool_indices=batch.req_pool_indices,
            seq_lens=prefix_lens,
            seq_lens_cpu=prefix_lens_cpu,
            write_virtual=verify_out_cache_loc,
            read_extent=K,
        )

        verify = worker.target_worker.model_runner.sampling_pipeline.bind_verify(
            batch, VerifyRows.block(draft_tokens, positions=positions_2d)
        )
        verify_input = DFlashVerifyInput(
            draft_token=draft_tokens.reshape(-1),
            positions=positions,
            draft_token_num=K,
            custom_mask=None,
            capture_hidden_mode=CaptureHiddenMode.FULL,
            iteration_ids=iteration_ids,
        )
        batch.out_cache_loc = verify_out_cache_loc

        seq_lens_cpu_backup = batch.seq_lens_cpu
        seq_lens_sum_backup = batch.seq_lens_sum
        target_runner = worker.target_worker.model_runner
        orig_graph_runner = target_runner.decode_cuda_graph_runner
        linear_runner = self.linear_graph_runners.get(K)
        verify_host_seq_lens = prefix_lens_cpu + K
        batch.seq_lens_cpu = verify_host_seq_lens
        batch.seq_lens_sum = int(verify_host_seq_lens.sum().item())
        try:
            if linear_runner is not None:
                target_runner.decode_cuda_graph_runner = linear_runner
            verify_forward_batch, _ = verify_input.prepare_for_verify(
                batch, worker.target_worker, defer_metadata_init=False
            )
            verify_forward_batch.mark_forward_metadata_ready()
            target_out = worker.target_worker.forward_batch_generation(
                batch=None,
                forward_batch=verify_forward_batch,
                is_verify=True,
            )
        finally:
            target_runner.decode_cuda_graph_runner = orig_graph_runner
            batch.seq_lens_cpu = seq_lens_cpu_backup
            batch.seq_lens_sum = seq_lens_sum_backup
            batch.forward_mode = ForwardMode.DECODE

        logits_output = target_out.logits_output
        target_lp = worker._target_logits_processor
        if (
            target_lp is not None
            and logits_output.next_token_logits_layout is not None
            and logits_output.next_token_logits_layout.kind == "vocab"
        ):
            target_lp.materialize_deferred_logits(logits_output)

        logits, sampling_info = verify.adjust(
            logits_output,
            host_tree=None,
            barrier=worker.target_worker.sampling_barrier,
        )
        if not sampling_info.facts.all_greedy and is_dflash_sampling_verify_available():
            num_correct_drafts, bonus_tokens = (
                compute_dflash_sampling_correct_drafts_and_bonus(
                    candidates=draft_tokens,
                    next_token_logits=logits,
                    sampling_info=sampling_info,
                    max_top_k=draft_input.max_top_k,
                    uniform_top_k_value=draft_input.uniform_top_k_value,
                )
            )
        else:
            target_predict = torch.argmax(logits, dim=-1).view(bs, K)
            num_correct_drafts, bonus_tokens = compute_dflash_correct_drafts_and_bonus(
                candidates=draft_tokens,
                target_predict=target_predict,
            )

        accept_tokens, accept_lens = block_accept_tokens(
            draft_tokens, num_correct_drafts, bonus_tokens
        )
        new_seq_lens = prefix_lens + accept_lens.to(prefix_lens.dtype)
        block_accept = verify.commit(
            BlockAccept(
                num_correct_drafts=num_correct_drafts,
                bonus_tokens=bonus_tokens,
                accept_lens=accept_lens,
                tokens=accept_tokens,
                cap_trim_lens=None,
                new_seq_lens=new_seq_lens,
            ),
            logits_output=logits_output,
        )
        accept_tokens = block_accept.tokens
        accept_lens = block_accept.accept_lens
        bonus_tokens = block_accept.bonus_tokens
        new_seq_lens = block_accept.new_seq_lens

        self.stage_decode_before_publish(
            batch, accept_tokens, accept_lens, bonus_tokens, [mode_name], [match_len]
        )
        if on_publish is not None:
            on_publish(new_seq_lens)

        hidden, _ = worker._split_target_hidden(logits_output.hidden_states)
        self._materialize_draft_kv(
            batch=batch,
            verify_iteration_ids=iteration_ids,
            hidden_all=hidden,
            accept_index=None,
            accept_lens=accept_lens,
            prefix_lens=prefix_lens,
            verify_width=K,
            commit_width=K,
        )
        logits_output.hidden_states = None

        next_draft_input = worker._make_next_draft_input_decode(
            bonus_tokens=bonus_tokens,
            new_seq_lens=new_seq_lens,
        )
        self._step_counters[mode_name] += 1
        if target_out.can_run_cuda_graph:
            self._linear_cg_hits[K] = self._linear_cg_hits.get(K, 0) + 1
        else:
            self._linear_eager_hits[K] = self._linear_eager_hits.get(K, 0) + 1
        total_steps = sum(self._step_counters.values())
        if total_steps % 50 == 0:
            logger.info(
                "MuseHybridSpec steps=%s linear_cg_hits=%s linear_eager_hits=%s",
                self._step_counters,
                self._linear_cg_hits,
                self._linear_eager_hits,
            )
        return GenerationBatchResult(
            logits_output=logits_output,
            next_token_ids=accept_tokens.reshape(-1),
            accept_lens=accept_lens,
            can_run_cuda_graph=target_out.can_run_cuda_graph,
            next_draft_input=next_draft_input,
            side_stream_done=worker._aux_done if worker._aux_pending else None,
            speculative_num_draft_tokens=K,
            speculative_output_stride=K,
            new_seq_lens=new_seq_lens,
        )

    def _run_draft_block_for_lattice(
        self,
        *,
        batch: ScheduleBatch,
        draft_input: DFlashDraftInputV2,
        prefix_lens: torch.Tensor,
        prefix_lens_cpu: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run the stock block_size=16 DFlash-2 draft CUDA graph and return
        (candidate_ids[bs, 15, 16], scores[bs, 15, 16, 16])."""
        from sglang.srt.model_executor.forward_batch_info import (
            ForwardBatch,
            enable_num_token_non_padded,
        )
        from sglang.srt.speculative.dflash_worker_v2 import (
            _prepare_dflash_draft_block_unchecked,
            _resolve_dflash_embedding_module,
            _selector_lattice,
            draft_tp_context,
            unwrap_lora_layer,
        )
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        worker = self.worker
        bs = len(batch.seq_lens)
        device = self.device
        block_size = int(worker.block_size)

        worker._ensure_draft_block_buffers(bs)
        block_ids = worker._draft_block_ids_buf[:bs]
        positions_2d = worker._draft_block_positions_buf[:bs]
        verify_out_cache_loc_2d = worker._draft_verify_out_cache_loc_buf[:bs]

        if worker._use_triton_prepare_block:
            _prepare_dflash_draft_block_unchecked(
                bonus_tokens=draft_input.bonus_tokens.view(-1),
                prefix_lens=prefix_lens.view(-1),
                req_pool_indices=batch.req_pool_indices.view(-1),
                req_to_token=worker.model_runner.req_to_token_pool.req_to_token,
                block_ids_out=block_ids,
                positions_out=positions_2d,
                cache_loc_out=verify_out_cache_loc_2d,
                mask_token_id=int(worker._mask_token_id),
            )
        else:
            block_ids.fill_(int(worker._mask_token_id))
            block_ids[:, 0].copy_(draft_input.bonus_tokens)
            torch.add(
                prefix_lens.unsqueeze(1), worker._block_pos_offsets, out=positions_2d
            )
            loc = assign_extend_cache_locs_func(
                req_pool_indices=batch.req_pool_indices,
                req_to_token=worker.model_runner.req_to_token_pool.req_to_token,
                start_offset=prefix_lens,
                end_offset=prefix_lens + block_size,
                batch_size=bs,
                draft_token_num=block_size,
                device=device,
            )
            verify_out_cache_loc_2d.copy_(loc.view(bs, block_size))

        target_model = worker.target_worker.model_runner.model
        embed_module = unwrap_lora_layer(
            _resolve_dflash_embedding_module(worker.draft_model, target_model)
        )
        if worker._full_embed_gpu is not None:
            noise_embedding = torch.nn.functional.embedding(
                block_ids, worker._full_embed_gpu
            )
        else:
            noise_embedding = embed_module(block_ids)
        if worker._noise_embed_scale != 1.0:
            noise_embedding = noise_embedding * worker._noise_embed_scale
        input_embeds = worker._condition_draft_embeds(
            noise_embedding.view(-1, noise_embedding.shape[-1])
        )

        positions = positions_2d.reshape(-1)
        draft_out_cache_loc = verify_out_cache_loc_2d.reshape(-1)
        iteration_ids = worker.target_worker.model_runner.runner_ids.plan(
            req_pool_indices=batch.req_pool_indices,
            seq_lens=prefix_lens,
            seq_lens_cpu=prefix_lens_cpu,
            write_virtual=draft_out_cache_loc,
            read_extent=block_size,
        )

        seq_lens_cpu = worker._draft_seq_lens_cpu_buf[:bs]
        if worker.use_compact_draft_cache:
            draft_prefix_lens = worker._compute_compact_draft_seq_lens(prefix_lens)
            worker._fill_compact_seq_lens_cpu_bound(
                batch_seq_lens_cpu=prefix_lens_cpu,
                nxt_kv_lens_cpu=draft_input.nxt_kv_lens_cpu,
                out=seq_lens_cpu,
            )
            worker._rebuild_compact_draft_cache(
                req_pool_indices=batch.req_pool_indices,
                prefix_lens=prefix_lens,
                draft_prefix_lens=draft_prefix_lens,
                verify_out_cache_loc_2d=verify_out_cache_loc_2d,
                bs=bs,
                block_size=block_size,
            )
            draft_seq_lens = draft_prefix_lens
            draft_seq_lens_sum = int(seq_lens_cpu.sum().item())
        else:
            draft_seq_lens = prefix_lens
            seq_lens_cpu.copy_(prefix_lens_cpu)
            seq_lens_cpu.add_(block_size)
            draft_seq_lens_sum = int(seq_lens_cpu.sum().item())

        forward_batch = ForwardBatch(
            forward_mode=ForwardMode.TARGET_VERIFY,
            batch_size=bs,
            input_ids=block_ids.flatten(),
            req_pool_indices=batch.req_pool_indices,
            seq_lens=draft_seq_lens,
            out_cache_loc=draft_out_cache_loc,
            seq_lens_sum=draft_seq_lens_sum,
            seq_lens_cpu=seq_lens_cpu,
            positions=positions,
            input_embeds=input_embeds,
            spec_algorithm=SpeculativeAlgorithm.DFLASH,
            spec_info=worker._draft_block_spec_info,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            num_token_non_padded=(
                torch.full((), bs * block_size, dtype=torch.int32, device=device)
                if enable_num_token_non_padded()
                else None
            ),
            global_num_token_non_padded_cpu=bs * block_size,
            can_run_decode_cuda_graph=batch.can_run_decode_cuda_graph,
        )
        draft_translator = worker.draft_model_runner.runner_ids
        draft_plan = (
            iteration_ids.reads_from(
                draft_translator,
                seq_lens=draft_seq_lens,
                seq_lens_cpu=seq_lens_cpu,
                read_extent=block_size,
            )
            if worker.use_compact_draft_cache
            else iteration_ids
        )
        draft_plan.bind(forward_batch, draft_translator)
        if worker.draft_kv_ring is not None:
            ring_locs = worker.draft_kv_ring.block_locs(
                batch.req_pool_indices, positions, block_size
            )
            forward_batch.out_cache_loc = ring_locs
            forward_batch.out_cache_loc_virtual = None

        if worker._draft_sampler is not None:
            worker._draft_sampler.prepare_step(bs=bs, sampling_info=batch.sampling_info)

        worker._join_aux()
        with torch.inference_mode(), draft_tp_context(worker.draft_parallel_layout):
            draft_out = worker.draft_model_runner.forward(forward_batch)

        if (
            worker._draft_sampler is not None
            and draft_out.can_run_graph
            and getattr(worker._draft_sampler, "scores_out", None) is not None
        ):
            return (
                worker._draft_sampler.candidate_out[:bs],
                worker._draft_sampler.scores_out[:bs],
            )

        # Eager fallback if draft CUDA graph did not run.
        draft_hidden = draft_out.logits_output.hidden_states.view(bs, block_size, -1)
        with torch.inference_mode(), draft_tp_context(worker.draft_parallel_layout):
            worker.draft_model.lm_head = worker._sampling_lm_head
            candidate_ids, scores = _selector_lattice(
                worker.draft_model, draft_hidden, block_ids[:, 0]
            )
        return candidate_ids, scores

    def try_hybrid_decode(
        self,
        batch: ScheduleBatch,
        draft_input: DFlashDraftInputV2,
        on_publish,
    ) -> Optional[GenerationBatchResult]:
        """Run hybrid Stage-0 / Stage-1 decode when eligible, else return None for stock K=16."""
        worker = self.worker
        bs = len(batch.seq_lens)
        if (
            bs == 0
            or bs > self.max_bs
            or batch.sampling_info.facts.watermark
            or batch.return_logprob
            or worker._verify_planner is not None
            or worker._need_mamba_verify_commit
            or batch.hisparse_coordinator is not None
            or self.tree_builder is None
        ):
            return None

        prefix_lens = batch.seq_lens
        prefix_lens_cpu, prefix_lens_sum = self._resolve_prefix_lens_cpu(
            batch, draft_input, prefix_lens
        )

        # Step 1: Sync Stage-0 suffix history and query longest matches.
        aligned, match_lens, conts, cooldowns, streaks = self._sync_and_query_suffix(
            batch
        )

        # Step 2: Check bs==1 pure causal Stage-0 tiers (K=512, K=256, K=128, K=64).
        # Native FlashInfer causal path (custom_mask=None) skips both DFlash-2 draft
        # and custom_mask bitpacking!
        if self.stage0_suffix and bs == 1 and aligned[0] and cooldowns[0] == 0:
            ml0 = match_lens[0]
            cl0 = len(conts[0])
            if (
                self.tier_c_k128
                and self.mega_k >= 512
                and streaks[0] >= 2
                and ml0 >= 8
                and cl0 >= 320
            ):
                return self._run_linear_stage0(
                    batch=batch,
                    draft_input=draft_input,
                    prefix_lens=prefix_lens,
                    prefix_lens_cpu=prefix_lens_cpu,
                    cont=conts[0],
                    verify_k=512,
                    mode_name="tier_e",
                    match_len=ml0,
                    on_publish=on_publish,
                )
            if (
                self.tier_c_k128
                and self.mega_k >= 256
                and streaks[0] >= 1
                and ml0 >= 6
                and cl0 >= 160
            ):
                return self._run_linear_stage0(
                    batch=batch,
                    draft_input=draft_input,
                    prefix_lens=prefix_lens,
                    prefix_lens_cpu=prefix_lens_cpu,
                    cont=conts[0],
                    verify_k=256,
                    mode_name="tier_d",
                    match_len=ml0,
                    on_publish=on_publish,
                )
            if (
                self.tier_c_k128
                and self.mega_k >= 128
                and streaks[0] >= 1
                and ml0 >= 5
                and cl0 >= 80
            ):
                return self._run_linear_stage0(
                    batch=batch,
                    draft_input=draft_input,
                    prefix_lens=prefix_lens,
                    prefix_lens_cpu=prefix_lens_cpu,
                    cont=conts[0],
                    verify_k=128,
                    mode_name="tier_c",
                    match_len=ml0,
                    on_publish=on_publish,
                )
            if self._is_tier_a_eligible(ml0, cl0, cooldowns[0], streaks[0]):
                if (
                    64 not in self.linear_graph_runners
                    and self.tree_v >= 64
                    and cl0 >= 48
                ):
                    pass  # Fall through to unified V=64 CUDA graph Tier A below!
                else:
                    if 64 in self.linear_graph_runners:
                        vk = 64
                    else:
                        vk = 64 if cl0 >= 40 else min(64, max(32, ((cl0 + 1 + 15) // 16) * 16))
                    return self._run_linear_stage0(
                        batch=batch,
                        draft_input=draft_input,
                        prefix_lens=prefix_lens,
                        prefix_lens_cpu=prefix_lens_cpu,
                        cont=conts[0],
                        verify_k=vk,
                        mode_name="tier_a",
                        match_len=ml0,
                        on_publish=on_publish,
                    )

        # Step 3: Check Tier A (V=64 pure causal Stage-0 suffix verify, 0 ms draft).
        # Uses the identical streak/cold-start guard as Step 2 so cold-start
        # ml in [4..9] cannot fall through past Step 2 into Tier A.
        all_tier_a = (
            self.stage0_suffix
            and all(aligned)
            and all(
                self._is_tier_a_eligible(
                    match_lens[i], len(conts[i]), cooldowns[i], streaks[i]
                )
                for i in range(bs)
            )
        )

        if not all_tier_a and not self.stage1_tree:
            # Phase-1 Stage-0-only ablation: fall back to stock K=16 DFlash-2 on miss.
            self._step_counters["fallback"] += 1
            return None

        V = self.tree_v
        if all_tier_a:
            # Pure Stage-0 causal chain of length V=64 (skip DFlash-2 draft completely!).
            suffix_chains = []
            for i in range(bs):
                c = conts[i][: V - 1]
                if isinstance(c, torch.Tensor):
                    c = c.tolist()
                if len(c) < V - 1:
                    c = list(c) + [0] * (V - 1 - len(c))
                suffix_chains.append(c)
            candidate_ids = None
            scores = None
            modes = ["tier_a"] * bs
            max_tree_depth = V
            is_linear_chain = True
            self._step_counters["tier_a"] += 1
        else:
            # Run stock block_size=16 DFlash-2 draft CUDA graph -> full [bs, 15, 16, 16] lattice!
            candidate_ids, scores = self._run_draft_block_for_lattice(
                batch=batch,
                draft_input=draft_input,
                prefix_lens=prefix_lens,
                prefix_lens_cpu=prefix_lens_cpu,
            )
            suffix_chains = []
            modes = []
            max_slen = 0
            for i in range(bs):
                if (
                    self.stage0_suffix
                    and aligned[i]
                    and match_lens[i] >= 3
                    and len(conts[i]) >= 1
                ):
                    graft = conts[i][: self.hybrid_graft_max]
                    if isinstance(graft, torch.Tensor):
                        graft = graft.tolist()
                    suffix_chains.append(graft)
                    modes.append("tier_b")
                    if len(graft) > max_slen:
                        max_slen = len(graft)
                else:
                    suffix_chains.append([])
                    modes.append("stage1")
            max_tree_depth = max(int(worker.block_size), max_slen + 1)
            is_linear_chain = False
            if "tier_b" in modes:
                self._step_counters["tier_b"] += 1
            else:
                self._step_counters["stage1"] += 1
        total_steps = sum(self._step_counters.values())
        if total_steps % 50 == 0:
            logger.info(
                "MuseHybridSpec steps=%s linear_cg_hits=%s linear_eager_hits=%s",
                self._step_counters,
                self._linear_cg_hits,
                self._linear_eager_hits,
            )

        # Step 4: Per-row calibration temperature and greedy spine threshold.
        taus: List[float] = []
        spine_thresholds: List[float] = []
        all_greedy = bool(batch.sampling_info.facts.all_greedy)
        for req in batch.reqs:
            temp = float(req.sampling_params.temperature)
            if all_greedy or temp <= 1e-5:
                taus.append(self.greedy_tau)
                spine_thresholds.append(self.spine_thresh)
            else:
                taus.append(max(0.75, temp))
                spine_thresholds.append(0.0)

        # Step 5: Build V=64 prefix tree + custom_mask on GPU in ~20 us.
        (
            verify_input_ids,
            verify_positions,
            retrieve_index,
            retrieve_next_token,
            retrieve_next_sibling,
            custom_mask,
        ) = self.tree_builder.build(
            anchor_ids=draft_input.bonus_tokens[:bs],
            prefix_lens=prefix_lens,
            prefix_lens_cpu=prefix_lens_cpu.tolist(),
            candidate_ids=candidate_ids,
            scores=scores,
            suffix_chains=suffix_chains,
            taus=taus,
            spine_thresholds=spine_thresholds,
        )

        # Step 6: Allocate V=64 verify KV slots and run unified V=64 CUDA graph!
        verify_out_cache_loc = assign_extend_cache_locs_func(
            req_pool_indices=batch.req_pool_indices,
            req_to_token=worker.model_runner.req_to_token_pool.req_to_token,
            start_offset=prefix_lens,
            end_offset=prefix_lens + V,
            batch_size=bs,
            draft_token_num=V,
            device=self.device,
        )
        verify_iteration_ids = worker.target_worker.model_runner.runner_ids.plan(
            req_pool_indices=batch.req_pool_indices,
            seq_lens=prefix_lens,
            seq_lens_cpu=prefix_lens_cpu,
            write_virtual=verify_out_cache_loc,
            read_extent=V,
        )
        eagle_verify_input = EagleVerifyInput(
            draft_token=verify_input_ids,
            custom_mask=custom_mask,
            positions=verify_positions,
            retrieve_index=retrieve_index,
            retrieve_next_token=retrieve_next_token,
            retrieve_next_sibling=retrieve_next_sibling,
            retrieve_cum_len=None,
            spec_steps=max_tree_depth - 1,
            topk=-1,
            draft_token_num=V,
            capture_hidden_mode=CaptureHiddenMode.FULL,
            seq_lens_sum=prefix_lens_sum,
            seq_lens_cpu=prefix_lens_cpu,
            prepared_out_cache_loc=verify_out_cache_loc,
            iteration_ids=verify_iteration_ids,
        )

        verify = worker.target_worker.model_runner.sampling_pipeline.bind_verify(
            batch, VerifyRows.tree(eagle_verify_input, full_mask=True)
        )

        # Keep batch.seq_lens_cpu == prefix_lens_cpu (do NOT add +V; EagleVerifyInput
        # widens paged_kernel_lens internally while keeping window.tree_mask exact!).
        seq_lens_cpu_backup = batch.seq_lens_cpu
        seq_lens_sum_backup = batch.seq_lens_sum
        spec_info_backup = batch.spec_info
        target_runner = worker.target_worker.model_runner
        orig_graph_runner = target_runner.decode_cuda_graph_runner
        try:
            batch.seq_lens_cpu = prefix_lens_cpu
            batch.seq_lens_sum = prefix_lens_sum
            batch.spec_info = eagle_verify_input
            if self.tree_graph_runner is not None:
                target_runner.decode_cuda_graph_runner = self.tree_graph_runner
            verify_forward_batch, _ = eagle_prepare_for_verify(
                eagle_verify_input,
                worker.model_runner.req_to_token_pool,
                batch,
                worker.target_worker,
            )
            target_out = worker.target_worker.forward_batch_generation(
                batch=None,
                forward_batch=verify_forward_batch,
                is_verify=True,
            )
        finally:
            target_runner.decode_cuda_graph_runner = orig_graph_runner
            batch.seq_lens_cpu = seq_lens_cpu_backup
            batch.seq_lens_sum = seq_lens_sum_backup
            batch.spec_info = spec_info_backup
            batch.forward_mode = ForwardMode.DECODE

        logits_output = target_out.logits_output
        target_lp = worker._target_logits_processor
        if (
            target_lp is not None
            and logits_output.next_token_logits_layout is not None
            and logits_output.next_token_logits_layout.kind == "vocab"
        ):
            target_lp.materialize_deferred_logits(logits_output)

        logits, sampling_info = verify.adjust(
            logits_output,
            host_tree=None,
            barrier=worker.target_worker.sampling_barrier,
        )
        accept = accept_draft_tree(
            batch,
            logits,
            sampling_info,
            watermark=False,
            verify_input=eagle_verify_input,
            logits_output=logits_output,
            speculative_runtime_hooks=STOCK_SPECULATIVE_RUNTIME_HOOKS,
        )
        accept = verify.commit(accept, logits_output=logits_output)
        predict, accept_lens, accept_index = (
            accept.tokens,
            accept.accept_lens,
            accept.accept_index,
        )

        # Extract [bs, max_tree_depth] accepted tokens and per-request bonus token.
        # accept_index[b, k] is global node index in [0, bs*V), or -1 for k >= accept_lens[b].
        out_tokens_2d = predict[accept_index.clamp(min=0)].to(torch.int64)
        last_col = (accept_lens - 1).clamp(min=0).to(torch.int64)
        bonus_tokens = out_tokens_2d[
            torch.arange(bs, device=self.device), last_col
        ]
        new_seq_lens = prefix_lens + accept_lens.to(prefix_lens.dtype)

        # Step 7: Race-free target KV compaction (skipped automatically on linear Tier A).
        if not is_linear_chain:
            self._ensure_kv_compactor().compact(
                out_cache_loc=verify_out_cache_loc,
                accept_index=accept_index,
                accept_lens=accept_lens,
                verify_width=V,
                is_linear_chain=False,
            )

        # Step 8: Stage pinned D2H right before on_publish (0 us extra GPU stall).
        self.stage_decode_before_publish(
            batch, out_tokens_2d, accept_lens, bonus_tokens, modes, match_lens
        )
        if on_publish is not None:
            on_publish(new_seq_lens)

        # Step 9: Gather accepted target aux hidden states & write to DFlash-2 draft KV!
        # For pure Stage-1 tree, max_tree_depth == 16 -> replays DFlashAuxGraphRunner!
        hidden_all, _ = worker._split_target_hidden(logits_output.hidden_states)
        self._materialize_draft_kv(
            batch=batch,
            verify_iteration_ids=verify_iteration_ids,
            hidden_all=hidden_all,
            accept_index=None if is_linear_chain else accept_index,
            accept_lens=accept_lens,
            prefix_lens=prefix_lens,
            verify_width=V,
            commit_width=max_tree_depth,
        )
        logits_output.hidden_states = None

        next_draft_input = worker._make_next_draft_input_decode(
            bonus_tokens=bonus_tokens,
            new_seq_lens=new_seq_lens,
        )
        return GenerationBatchResult(
            logits_output=logits_output,
            next_token_ids=out_tokens_2d.reshape(-1),
            accept_lens=accept_lens,
            can_run_cuda_graph=target_out.can_run_cuda_graph,
            next_draft_input=next_draft_input,
            side_stream_done=worker._aux_done if worker._aux_pending else None,
            speculative_num_draft_tokens=V,
            speculative_output_stride=int(out_tokens_2d.shape[1]),
            new_seq_lens=new_seq_lens,
        )
