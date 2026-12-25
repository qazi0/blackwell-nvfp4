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
import statistics
import time
from typing import Any, Dict, List, Optional, Tuple

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover - CPU-only local test environments
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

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
from sglang.srt.speculative.muse_tree_extractor import (
    MuseTreeBuilder,
    pack_local_tree_mask_into,
)
from sglang.srt.speculative.muse_tree_graph_runner import (
    MuseDirectMaskVerifyInput,
    MuseLinearStage0CudaGraphRunner,
    MuseTreeDecodeCudaGraphRunner,
    install_primary_k16_sync_free_plan,
)

try:
    from blackwell_turbo.ops.tree import (
        ACCEPT_MODE_MZE as _BW_ACCEPT_MODE_MZE,
        ACCEPT_MODE_ZE as _BW_ACCEPT_MODE_ZE,
        TREE_SCORE_DICE as _BW_TREE_SCORE_DICE,
        TREE_SCORE_STANDARD as _BW_TREE_SCORE_STANDARD,
        TREE_SCORE_ZE as _BW_TREE_SCORE_ZE,
        DFlashTreeBuilder as _BWDFlashTreeBuilder,
        resolve_adaptive_k_enabled as _bw_resolve_adaptive_k,
        resolve_spec_mode as _bw_resolve_spec_mode,
        resolve_ze_beta as _bw_resolve_ze_beta,
    )
    from blackwell_turbo.ops.suffix import (
        compute_proportional_graft_cap as _bw_compute_graft_cap,
    )
    from blackwell_turbo.ops.suffix_shadow import (
        ForcedTokenExtractor as _BWForcedTokenExtractor,
    )
    from blackwell_turbo.ops.step_controller import (
        PinnedSpecStepController as _BWPinnedSpecStepController,
        fused_verify_plan_prepare_out as _bw_fused_verify_plan_prepare_out,
    )

    _HAS_BW_V03_SPEC = True
except Exception:  # pragma: no cover - standalone overlay fallback
    _HAS_BW_V03_SPEC = False
    _BW_ACCEPT_MODE_ZE = 0
    _BW_ACCEPT_MODE_MZE = 1
    _BW_TREE_SCORE_STANDARD = 0
    _BW_TREE_SCORE_ZE = 1
    _BW_TREE_SCORE_DICE = 2
    _BWDFlashTreeBuilder = None  # type: ignore[assignment]
    _BWForcedTokenExtractor = None  # type: ignore[assignment]
    _BWPinnedSpecStepController = None  # type: ignore[assignment]
    _bw_fused_verify_plan_prepare_out = None  # type: ignore[assignment]

    def _bw_resolve_spec_mode() -> str:
        raw = os.environ.get("BLACKWELL_TURBO_SPEC_MODE", "ze").strip().lower()
        return raw if raw in ("standard", "ze", "mze", "dice") else "ze"

    def _bw_resolve_ze_beta() -> float:
        try:
            return float(os.environ.get("BLACKWELL_TURBO_ZE_BETA", "0.25"))
        except Exception:
            return 0.25

    def _bw_resolve_adaptive_k() -> bool:
        return os.environ.get("BLACKWELL_TURBO_ADAPTIVE_K", "1").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )

    def _bw_compute_graft_cap(
        match_len: int, max_graft: int = 24, alpha: float = 2.0
    ) -> int:
        if match_len <= 0 or max_graft <= 0:
            return 0
        return max(1, min(int(max_graft), int(round(float(alpha) * int(match_len)))))

logger = logging.getLogger(__name__)


if _HAS_TRITON:

    @triton.jit
    def _fused_tree_accept_extract_kernel(
        predict_ptr,
        accept_index_ptr,
        accept_lens_ptr,
        prefix_lens_ptr,
        out_tokens_ptr,
        bonus_ptr,
        new_seq_lens_ptr,
        safe_idx_ptr,
        positions_ptr,
        stride_ai_b,
        stride_ai_d,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Fused 1-CTA-per-row extraction of tree accepted tokens, bonus token,
        new_seq_lens, clamped safe_idx, and commit positions (replaces 13 eager ops)."""
        b = tl.program_id(0).to(tl.int64)
        k = tl.arange(0, BLOCK_D).to(tl.int64)
        mask = k < D

        raw_idx = tl.load(
            accept_index_ptr + b * stride_ai_b + k * stride_ai_d,
            mask=mask,
            other=0,
        ).to(tl.int64)
        safe_idx = tl.where(raw_idx < 0, 0, raw_idx)
        tl.store(safe_idx_ptr + b * D + k, safe_idx, mask=mask)

        tok = tl.load(predict_ptr + safe_idx, mask=mask, other=0).to(tl.int64)
        tl.store(out_tokens_ptr + b * D + k, tok, mask=mask)

        pref_native = tl.load(prefix_lens_ptr + b)
        pref_i64 = pref_native.to(tl.int64)
        tl.store(positions_ptr + b * D + k, pref_i64 + k, mask=mask)

        acc_len = tl.load(accept_lens_ptr + b).to(tl.int64)
        last_col = tl.where(acc_len > 0, acc_len - 1, 0)
        last_col = tl.where(last_col < D, last_col, D - 1)
        raw_last = tl.load(
            accept_index_ptr + b * stride_ai_b + last_col * stride_ai_d
        ).to(tl.int64)
        safe_last = tl.where(raw_last < 0, 0, raw_last)
        bon = tl.load(predict_ptr + safe_last).to(tl.int64)
        tl.store(bonus_ptr + b, bon)
        tl.store(new_seq_lens_ptr + b, pref_native + acc_len.to(pref_native.dtype))


def _extract_tree_accept_and_positions_py(
    *,
    predict: torch.Tensor,
    accept_index: torch.Tensor,
    accept_lens: torch.Tensor,
    prefix_lens: torch.Tensor,
    bs_arange: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference PyTorch implementation of fused tree accept/position extraction."""
    bs = int(accept_index.shape[0])
    depth = int(accept_index.shape[1])
    safe_idx = accept_index.clamp(min=0).to(torch.int64)
    out_tokens_2d = predict[safe_idx].to(torch.int64)
    last_col = (accept_lens - 1).clamp(min=0, max=max(0, depth - 1)).to(torch.int64)
    bonus_tokens = out_tokens_2d[bs_arange[:bs], last_col]
    new_seq_lens = prefix_lens + accept_lens.to(prefix_lens.dtype)
    positions_2d = (
        prefix_lens[:, None].to(torch.int64)
        + torch.arange(depth, dtype=torch.int64, device=prefix_lens.device)[None, :]
    )
    return out_tokens_2d, bonus_tokens, new_seq_lens, safe_idx, positions_2d


class MuseHybridSpecController:
    """Orchestrates Stage-0 suffix lookup and Stage-1 V=64 DFlash-2 tree verification."""

    def __init__(self, worker) -> None:
        self.worker = worker
        self.device = worker.device
        self._is_cuda_device = torch.device(self.device).type == "cuda"
        self.stage0_suffix = os.environ.get("MUSE_TURBO_STAGE0_SUFFIX", "1") == "1"
        self.stage1_tree = os.environ.get("MUSE_TURBO_STAGE1_TREE", "1") == "1"
        spec_attn_mode = getattr(
            getattr(worker, "server_args", None), "speculative_attention_mode", None
        )
        self._decode_spec_attn_mode = spec_attn_mode == "decode"
        if self.stage1_tree and self._decode_spec_attn_mode:
            logger.warning(
                "Disabling Stage-1 Eagle tree verification because "
                "speculative_attention_mode=decode (TRTLLMHAAttnBackend) does not "
                "support flattened 1D Eagle tree masks on hybrid SWA/NVFP4 layers; "
                "keeping Stage-0 linear suffix and linear DFlash-2 active."
            )
            self.stage1_tree = False
        self.tier_c_k128 = os.environ.get("MUSE_TURBO_TIER_C_K128", "1") == "1"
        self.tree_v = int(
            os.environ.get("MUSE_HYBRID_TREE_V")
            or os.environ.get("MUSE_TURBO_TREE_V", "64")
        )
        # At long context (>=16K), stock K=16 linear DFlash-2 uses 1 FlashInfer Q-tile
        # pass over the 233K KV cache (vs 2-4x for V=32/64) at 0 MB extra VRAM, while
        # Stage-0 256K C++ suffix still fires K=64/128/256/512 on codebase edits.
        self.long_ctx_linear_k16 = (
            os.environ.get("MUSE_HYBRID_LONG_CTX_LINEAR_K16", "1") == "1"
        )
        self.long_ctx_thresh = int(
            os.environ.get("MUSE_HYBRID_LONG_CTX_THRESH", "16384")
        )
        self.direct_tree_mask = (
            os.environ.get("MUSE_TURBO_DIRECT_TREE_MASK", "1") == "1"
        )
        self.mega_k = int(os.environ.get("MUSE_TURBO_MAX_VERIFY_TOKENS", "512"))
        self.max_bs = int(os.environ.get("MUSE_TURBO_HYBRID_MAX_BS", "2"))
        self.greedy_tau = float(os.environ.get("MUSE_TURBO_TREE_TAU", "0.65"))
        self.spine_thresh = float(os.environ.get("MUSE_TURBO_SPINE_THRESH", "0.20"))
        self.hybrid_graft_max = int(
            os.environ.get("MUSE_TURBO_GRAFT_MAX", str(min(24, max(12, self.tree_v // 2))))
        )
        self.spec_mode = _bw_resolve_spec_mode()
        self.ze_beta = _bw_resolve_ze_beta()
        self.adaptive_k_enabled = _bw_resolve_adaptive_k()
        self.proportional_graft = (
            os.environ.get("MUSE_TURBO_PROPORTIONAL_GRAFT", "1") == "1"
        )
        self.enable_ff_grammar = (
            os.environ.get("MUSE_TURBO_FF_GRAMMAR", "1") == "1"
        )
        self._graft_alpha: Dict[str, float] = {}
        self._req_seeds: Dict[str, int] = {}
        self._req_session_keys: Dict[str, int] = {}
        self._req_last_out_ids: Dict[str, Any] = {}
        self._v3_tree_builder: Optional[Any] = None
        self._v3_gpu_suffix_lens: List[int] = [0] * self.max_bs
        self._v3_gpu_ff_lens: List[int] = [0] * self.max_bs
        self._v3_last_taus: Optional[Tuple[float, ...]] = None
        self._v3_last_spines: Optional[Tuple[float, ...]] = None
        self._v3_last_seeds: Optional[Tuple[int, ...]] = None
        self._v3_last_temps: Optional[Tuple[float, ...]] = None
        self._v3_last_betas: Optional[Tuple[float, ...]] = None
        self._v3_last_topks: Optional[Tuple[int, ...]] = None
        self._v3_last_topps: Optional[Tuple[float, ...]] = None
        self._step_controller: Optional[Any] = (
            _BWPinnedSpecStepController(
                max_bs=max(self.max_bs, 16),
                max_k=max(self.mega_k, 64),
                pin_memory=torch.cuda.is_available(),
            )
            if _BWPinnedSpecStepController is not None
            else None
        )
        self._ff_extractor: Optional[Any] = None
        self._ze_commit_warned: bool = False
        self._scalar_eos_id, self._has_multi_eos = self._resolve_model_eos_ids(worker)
        self.tier_a_min_match = int(os.environ.get("MUSE_TURBO_TIER_A_MATCH", "4"))
        self.tier_a_min_cont = int(
            os.environ.get(
                "MUSE_TURBO_TIER_A_CONT", "28" if self.stage1_tree else "20"
            )
        )

        self.suffix_max_prompt = int(
            os.environ.get("MUSE_TURBO_SUFFIX_MAX_PROMPT", "262144")
        )
        self.suffix_lookup = (
            MuseSuffixLookup(max_prompt_index_tokens=self.suffix_max_prompt)
            if self.stage0_suffix
            else None
        )
        self._shadow_seeder = None
        if self.suffix_lookup is not None:
            try:
                from blackwell_turbo.ops.suffix_shadow import (
                    AsyncShadowSeeder,
                    load_shadow_profile,
                    shadow_enabled,
                )

                if shadow_enabled():
                    s_args = getattr(worker, "server_args", None) or getattr(
                        getattr(worker, "target_worker", None), "server_args", None
                    )
                    tok_src = (
                        getattr(s_args, "tokenizer_path", None)
                        or getattr(s_args, "model_path", None)
                    )
                    if tok_src is None:
                        mc = getattr(
                            getattr(
                                getattr(worker, "target_worker", None),
                                "model_runner",
                                None,
                            ),
                            "model_config",
                            None,
                        )
                        tok_src = getattr(mc, "path", None)
                    prof = load_shadow_profile(tok_src, trust_remote_code=True)
                    if prof is not None:
                        self.suffix_lookup.configure_markers_from_profile(prof)
                        self._shadow_seeder = AsyncShadowSeeder(
                            prof, max_prompt_tokens=self.suffix_max_prompt
                        )
                        if (
                            self.enable_ff_grammar
                            and _BWForcedTokenExtractor is not None
                            and getattr(prof, "tokenizer", None) is not None
                        ):
                            self._ff_extractor = _BWForcedTokenExtractor(
                                tokenizer=prof.tokenizer,
                                max_ff_tokens=min(16, max(1, self.tree_v - 1)),
                            )
            except Exception as exc:
                logger.warning(
                    "MuseHybridSpecController shadow seeder disabled: %s", exc
                )
        self.tree_builder: Optional[MuseTreeBuilder] = None
        self.tree_graph_runner: Optional[MuseTreeDecodeCudaGraphRunner] = None
        self._primary_replay_prefix_lens_cpu: Optional[torch.Tensor] = None
        self._primary_sync_free_wrappers: int = 0
        self.linear_graph_runners: Dict[int, MuseLinearStage0CudaGraphRunner] = {}
        self.kv_compactor: Optional[TargetKVCompactor] = None
        self._draft_block_deps = None
        self._cached_embed_module = None
        self._cached_enable_num_token_non_padded: Optional[bool] = None
        self._last_draft_ring_locs: Optional[Tuple[int, int, torch.Tensor]] = None
        self._logged_direct_mask_status: bool = False
        self._gathered_hidden_buf: Optional[torch.Tensor] = None
        self._accept_extract_slot: int = 0
        self._accept_out_tokens_bufs: List[Optional[torch.Tensor]] = [None, None]
        self._accept_bonus_bufs: List[torch.Tensor] = [
            torch.empty((self.max_bs,), dtype=torch.int64, device=self.device)
            for _ in range(2)
        ]
        self._accept_new_seq_lens_bufs_i32: List[torch.Tensor] = [
            torch.empty((self.max_bs,), dtype=torch.int32, device=self.device)
            for _ in range(2)
        ]
        self._accept_new_seq_lens_bufs_i64: List[torch.Tensor] = [
            torch.empty((self.max_bs,), dtype=torch.int64, device=self.device)
            for _ in range(2)
        ]
        self._accept_safe_idx_buf: Optional[torch.Tensor] = None
        self._accept_positions_buf: Optional[torch.Tensor] = None
        self._bs_arange = torch.arange(
            self.max_bs, dtype=torch.int64, device=self.device
        )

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
        self._prefill_pending: Dict[str, int] = {}
        self._lifecycle_step: int = 0
        self._prefill_orphan_ttl: int = 128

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
        # Preallocated zero-alloc buffers for draft/verify prep (Phase 0B gap elimination).
        self._prefix_lens_gpu_i64_buf = torch.zeros(
            (self.max_bs,), dtype=torch.int64, device=self.device
        )
        self._prefix_lens_cpu_i64_buf = torch.zeros(
            (self.max_bs,), dtype=torch.int64, pin_memory=torch.cuda.is_available()
        )
        self._end_offset_buf_i32 = torch.zeros(
            (self.max_bs,), dtype=torch.int32, device=self.device
        )
        self._end_offset_buf_i64 = torch.zeros(
            (self.max_bs,), dtype=torch.int64, device=self.device
        )
        self._num_tok_non_padded_cache: Dict[Tuple[int, int], torch.Tensor] = {}
        # Preallocated top-64 buffers for SM120a bit-exact logit_softcap_topk64_out (3-6x faster than at::topk).
        self._ze_top64_vals_buf: Optional[torch.Tensor] = None
        self._ze_top64_ids_i32_buf: Optional[torch.Tensor] = None
        self._ze_top64_ids_i64_buf: Optional[torch.Tensor] = None
        self._ze_top64_argmax_buf: Optional[torch.Tensor] = None
        # 2-slot double-buffered zero-sync ZE/MZE commit buffers:
        # +1 dummy sink slot absorbs invalid (-1) indices without at::nonzero syncs.
        self._ze_predict_slot: int = 0
        cap_ze = max(1, self.max_bs * self.tree_v)
        self._ze_predict_pad_bufs: List[torch.Tensor] = [
            torch.zeros((cap_ze + 1,), dtype=torch.int32, device=self.device)
            for _ in range(2)
        ]
        self._ze_accept_index_i32_bufs: List[torch.Tensor] = [
            torch.empty((cap_ze,), dtype=torch.int32, device=self.device)
            for _ in range(2)
        ]
        self._ze_safe_idx_buf: torch.Tensor = torch.empty(
            (cap_ze,), dtype=torch.int64, device=self.device
        )
        self._ze_src_i32_buf: torch.Tensor = torch.empty(
            (cap_ze,), dtype=torch.int32, device=self.device
        )
        self._step_counters = {
            "tier_e": 0,
            "tier_d": 0,
            "tier_c": 0,
            "tier_a": 0,
            "tier_b": 0,
            "stage1": 0,
            "ze_accept": 0,
            "mze_accept": 0,
            "ff_grammar": 0,
            "fallback": 0,
        }
        self._linear_cg_hits: Dict[int, int] = {}
        self._linear_eager_hits: Dict[int, int] = {}
        self._profile_steps = os.environ.get("MUSE_TURBO_PROFILE_STEPS", "0") == "1"
        self._prof_last_t: Optional[float] = None
        self._prof_ring: List[Tuple[Any, ...]] = []
        self._prof_window = int(os.environ.get("MUSE_TURBO_PROFILE_WINDOW", "25"))
        self._prof_events: List[Tuple[torch.cuda.Event, ...]] = (
            [
                tuple(torch.cuda.Event(enable_timing=True) for _ in range(8))
                for _ in range(self._prof_window + 4)
            ]
            if self._profile_steps
            else []
        )
        self._prof_ev_idx = 0

        lm_head = getattr(worker, "_sampling_lm_head", None)
        lm_head_w = getattr(lm_head, "weight", None)
        lm_head_desc = (
            f"{type(lm_head).__name__}(shape={tuple(lm_head_w.shape)},dtype={lm_head_w.dtype})"
            if lm_head_w is not None
            else str(type(lm_head).__name__)
        )
        draft_model = getattr(worker, "draft_model", None)
        draft_lm = getattr(draft_model, "lm_head", None)
        draft_lm_w = getattr(draft_lm, "weight", None)
        draft_lm_desc = (
            f"{type(draft_lm).__name__}(shape={tuple(draft_lm_w.shape)},dtype={draft_lm_w.dtype})"
            if draft_lm_w is not None
            else str(type(draft_lm).__name__)
        )
        logger.info(
            "MuseHybridSpecController initialized: stage0=%s suffix_backend=%s "
            "stage1_tree=%s tier_c_k128=%s V=%d spec_mode=%s ze_beta=%.2f prop_graft=%s ff_grammar=%s "
            "long_k16=%s@%d direct_mask=%s mega_K=%d max_bs=%d tau=%.2f spine=%.2f "
            "sampling_lm_head=%s draft_lm_head=%s profile=%s",
            self.stage0_suffix,
            self.suffix_lookup.backend_name if self.suffix_lookup is not None else "disabled",
            self.stage1_tree,
            self.tier_c_k128,
            self.tree_v,
            self.spec_mode,
            self.ze_beta,
            self.proportional_graft,
            self._ff_extractor is not None,
            self.long_ctx_linear_k16,
            self.long_ctx_thresh,
            self.direct_tree_mask,
            self.mega_k,
            self.max_bs,
            self.greedy_tau,
            self.spine_thresh,
            lm_head_desc,
            draft_lm_desc,
            self._profile_steps,
        )

    def set_primary_replay_prefix_lens_cpu(
        self, prefix_lens_cpu: Optional[torch.Tensor]
    ) -> None:
        self._primary_replay_prefix_lens_cpu = prefix_lens_cpu

    def init_cuda_graphs(self, capture_decode_cuda_graph: bool) -> None:
        self.tree_builder = MuseTreeBuilder(
            max_bs=self.max_bs,
            verify_width=self.tree_v,
            device=self.device,
        )
        if _HAS_BW_V03_SPEC and _BWDFlashTreeBuilder is not None:
            try:
                self._v3_tree_builder = _BWDFlashTreeBuilder(
                    max_bs=self.max_bs,
                    verify_width=self.tree_v,
                    device=self.device,
                )
            except Exception as exc:
                logger.warning("v0.3 DFlashTreeBuilder init skipped: %s", exc)
                self._v3_tree_builder = None
        if not capture_decode_cuda_graph:
            return
        if not (self.stage1_tree or self.stage0_suffix):
            return
        target_runner = self.worker.target_worker.model_runner
        primary_runner = target_runner.decode_cuda_graph_runner
        if primary_runner is None:
            return
        if self.stage1_tree:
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
        else:
            self.tree_graph_runner = None

        if os.environ.get("MUSE_TURBO_FAST_VERIFY_PLAN", "1") == "1":
            try:
                self._primary_sync_free_wrappers = install_primary_k16_sync_free_plan(
                    primary_runner,
                    get_prefix_lens_cpu=lambda: self._primary_replay_prefix_lens_cpu,
                )
                logger.info(
                    "MuseHybridSpecController primary K=%d sync-free verify wrappers hooked: %d",
                    int(getattr(primary_runner, "captured_req_width", 0)),
                    self._primary_sync_free_wrappers,
                )
            except Exception as e:
                logger.warning("Primary K=16 sync-free plan hook skipped: %s", e)

        if self.stage1_tree and self.direct_tree_mask and self.tree_builder is not None:
            # Pre-compile direct Triton mask packer for Global & SWA (both int32 & int64
            # prefix_lens) and fused tree-accept extractor so first request pays 0 JIT latency.
            try:
                sw_sz = getattr(target_runner, "sliding_window_size", None)
                V = self.tree_v
                dummy_kvi = torch.tensor([0, V], dtype=torch.int32, device=self.device)
                dummy_pi = torch.tensor(
                    [0, (V * V + 7) // 8], dtype=torch.int32, device=self.device
                )
                dummy_out = torch.empty(
                    ((V * V + 7) // 8 + 16,), dtype=torch.uint8, device=self.device
                )
                for pl_dtype in (torch.int64, torch.int32):
                    dummy_pl = torch.zeros((1,), dtype=pl_dtype, device=self.device)
                    pack_local_tree_mask_into(
                        local_mask=self.tree_builder.local_mask[:1],
                        positions_2d=self.tree_builder.positions[:1],
                        prefix_lens_gpu=dummy_pl,
                        kv_indptr=dummy_kvi,
                        packed_indptr=dummy_pi,
                        output=dummy_out,
                        batch_size=1,
                        verify_width=V,
                        max_kv_len=V,
                        window_size=-1,
                    )
                    if sw_sz is not None and int(sw_sz) > 0:
                        pack_local_tree_mask_into(
                            local_mask=self.tree_builder.local_mask[:1],
                            positions_2d=self.tree_builder.positions[:1],
                            prefix_lens_gpu=dummy_pl,
                            kv_indptr=dummy_kvi,
                            packed_indptr=dummy_pi,
                            output=dummy_out,
                            batch_size=1,
                            verify_width=V,
                            max_kv_len=V,
                            window_size=int(sw_sz),
                        )
                if _HAS_TRITON and self._is_cuda_device:
                    dummy_pred = torch.zeros((V,), dtype=torch.int32, device=self.device)
                    dummy_al = torch.ones((1,), dtype=torch.int32, device=self.device)
                    for d_warm in (int(self.worker.block_size), min(V, 32), V):
                        if d_warm <= 0 or d_warm > V:
                            continue
                        dummy_ai = torch.zeros(
                            (1, d_warm), dtype=torch.int32, device=self.device
                        )
                        for pl_dtype in (torch.int32, torch.int64):
                            dummy_pl = torch.zeros((1,), dtype=pl_dtype, device=self.device)
                            self._extract_tree_accept_fast(
                                predict=dummy_pred,
                                accept_index=dummy_ai,
                                accept_lens=dummy_al,
                                prefix_lens=dummy_pl,
                            )
                torch.cuda.synchronize(self.device)
            except Exception as e:
                logger.warning("Direct tree mask Triton warmup skipped: %s", e)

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

    def _native_suffix_handle(self) -> Tuple[int, Optional[Any]]:
        if self.suffix_lookup is None or not getattr(self.suffix_lookup, "is_native", False):
            return 0, None
        backend = getattr(self.suffix_lookup, "_backend", None)
        store_id = int(getattr(backend, "store_id", 0) or 0)
        ns = getattr(torch.ops, "blackwell_turbo", None)
        return store_id, ns

    @staticmethod
    def _resolve_model_eos_ids(worker) -> Tuple[int, bool]:
        """Resolve scalar EOS token ID and whether the model defines multiple EOS IDs."""
        eos_raw = None
        try:
            mc = worker.target_worker.model_runner.model_config
            hf_cfg = getattr(mc, "hf_config", None)
            eos_raw = getattr(hf_cfg, "eos_token_id", None)
            if eos_raw is None:
                eos_raw = getattr(mc, "eos_token_id", None)
        except Exception:
            eos_raw = None
        if isinstance(eos_raw, int):
            return int(eos_raw), False
        if isinstance(eos_raw, (list, tuple, set)):
            uniq = sorted({int(x) for x in eos_raw if isinstance(x, int)})
            if len(uniq) == 1:
                return uniq[0], False
            if len(uniq) > 1:
                return -1, True
        return -1, False

    def _sampling_supports_ze_mze(
        self, batch: ScheduleBatch, sampling_info: Any, *, is_mze: bool
    ) -> bool:
        """Check whether active sampling parameters are supported by fused ZE/MZE kernels."""
        facts = getattr(sampling_info, "facts", None)
        if facts is not None:
            if getattr(facts, "need_min_p", False) or getattr(facts, "need_penalties", False):
                return False
            if getattr(facts, "watermark", False):
                return False
        if is_mze and self._has_multi_eos:
            return False
        for req in batch.reqs:
            sp = getattr(req, "sampling_params", None)
            if sp is None:
                continue
            if float(getattr(sp, "min_p", 0.0) or 0.0) > 0.0:
                return False
            if float(getattr(sp, "frequency_penalty", 0.0) or 0.0) != 0.0:
                return False
            if float(getattr(sp, "presence_penalty", 0.0) or 0.0) != 0.0:
                return False
            if float(getattr(sp, "repetition_penalty", 1.0) or 1.0) != 1.0:
                return False
            if is_mze:
                stop_ids = getattr(sp, "stop_token_ids", None)
                if stop_ids:
                    return False
        return True

    def _get_req_seed(self, req: Any) -> int:
        rid = req.rid
        cached = self._req_seeds.get(rid)
        if cached is not None:
            return cached
        sp = getattr(req, "sampling_params", None)
        sp_seed = getattr(sp, "seed", None) if sp is not None else None
        if sp_seed is not None:
            seed = int(sp_seed) & 0x7FFFFFFFFFFFFFFF
        else:
            # Stable deterministic seed from request ID string so all rounds of a
            # request share the exact same Gumbel / exponential-race coupling stream.
            h = 0x517CC1B727220A95
            for ch in str(rid):
                h = ((h ^ ord(ch)) * 0x100000001B3) & 0x7FFFFFFFFFFFFFFF
            seed = h if h != 0 else 1
        self._req_seeds[rid] = seed
        return seed

    def _maybe_bind_req_arenas(self, req: Any) -> None:
        store_id, ns = self._native_suffix_handle()
        if store_id <= 0 or ns is None or self.suffix_lookup is None:
            return
        req_key = self.suffix_lookup.get_req_key(req.rid)
        if req_key is None:
            return
        sp = getattr(req, "sampling_params", None)
        custom = getattr(sp, "custom_params", None) if sp is not None else None
        sess_raw = getattr(req, "session_id", None)
        if sess_raw is None and isinstance(custom, dict):
            sess_raw = custom.get("session_id")
        if sess_raw is not None and hasattr(ns, "suffix_store_bind_session"):
            sess_key = (
                int(sess_raw)
                if isinstance(sess_raw, int)
                else (abs(hash(str(sess_raw))) & 0x7FFFFFFFFFFFFFFF)
            )
            if sess_key > 0:
                try:
                    ns.suffix_store_bind_session(store_id, int(req_key), sess_key)
                    self._req_session_keys[req.rid] = sess_key
                except Exception:
                    pass
        ws_raw = getattr(req, "workspace_id", None)
        if ws_raw is None and isinstance(custom, dict):
            ws_raw = custom.get("workspace_id")
        if ws_raw is not None and hasattr(ns, "suffix_store_bind_workspace"):
            ws_key = (
                int(ws_raw)
                if isinstance(ws_raw, int)
                else (abs(hash(str(ws_raw))) & 0x7FFFFFFFFFFFFFFF)
            )
            if ws_key > 0:
                try:
                    ns.suffix_store_bind_workspace(store_id, int(req_key), ws_key)
                except Exception:
                    pass

    def _compute_graft_cap(self, rid: str, match_len: int, max_graft: int) -> int:
        if not self.proportional_graft:
            return int(max_graft)
        store_id, ns = self._native_suffix_handle()
        if (
            store_id > 0
            and ns is not None
            and hasattr(ns, "suffix_store_graft_cap")
            and self.suffix_lookup is not None
        ):
            req_key = self.suffix_lookup.get_req_key(rid)
            if req_key is not None:
                try:
                    return int(
                        ns.suffix_store_graft_cap(
                            store_id, int(req_key), int(match_len), int(max_graft)
                        )
                    )
                except Exception:
                    pass
        alpha = self._graft_alpha.get(rid, 2.0)
        return _bw_compute_graft_cap(match_len, max_graft=max_graft, alpha=alpha)

    def _update_fallback_graft_ema(
        self, rid: str, prev_mode: Optional[str], prev_accept_len: int, prev_match_len: int
    ) -> None:
        if prev_mode != "tier_b" or prev_match_len <= 0:
            return
        cur = self._graft_alpha.get(rid, 2.0)
        ratio = max(0.0, float(max(0, int(prev_accept_len) - 1)) / float(prev_match_len))
        nxt = max(0.5, min(8.0, 0.75 * cur + 0.25 * ratio))
        self._graft_alpha[rid] = nxt

    def _extract_ff_chains(self, batch: ScheduleBatch, max_ff: int) -> List[List[int]]:
        bs = len(batch.reqs)
        if not self.enable_ff_grammar or self._ff_extractor is None or max_ff <= 0:
            return [[] for _ in range(bs)]
        chains: List[List[int]] = []
        for req in batch.reqs:
            grammar = getattr(req, "grammar", None)
            if grammar is None:
                chains.append([])
                continue
            try:
                out_ids = getattr(req, "output_ids", None)
                tail = out_ids[-4:] if out_ids else None
                ff = self._ff_extractor.extract(
                    grammar, prefix_tail=tail, max_ff=max_ff
                )
                chains.append(ff[:max_ff] if ff else [])
            except Exception:
                chains.append([])
        return chains

    def _evict_request_state(self, rid: str) -> None:
        sess_key = self._req_session_keys.pop(rid, None)
        last_out = self._req_last_out_ids.pop(rid, None)
        if sess_key is not None and last_out:
            store_id, ns = self._native_suffix_handle()
            if store_id > 0 and ns is not None and hasattr(ns, "suffix_store_session_append"):
                try:
                    t = torch.as_tensor(last_out, dtype=torch.int64, device="cpu").contiguous()
                    ns.suffix_store_session_append(store_id, int(sess_key), t)
                except Exception:
                    pass
        if self._shadow_seeder is not None:
            self._shadow_seeder.cancel(rid)
        if self.suffix_lookup is not None:
            self.suffix_lookup.erase(rid)
        self._prev_staged.pop(rid, None)
        self._prefill_pending.pop(rid, None)
        self._graft_alpha.pop(rid, None)
        self._req_seeds.pop(rid, None)

    def _reap_prefill_orphans(self, active_rids: set) -> None:
        if not self._prefill_pending:
            return
        cutoff = self._lifecycle_step - self._prefill_orphan_ttl
        stale = [
            rid
            for rid, step in self._prefill_pending.items()
            if rid not in active_rids and rid not in self._active_rids and step < cutoff
        ]
        for rid in stale:
            self._evict_request_state(rid)

    def _submit_shadow_seed(self, rid: str, prompt_ids: Any) -> None:
        seeder = self._shadow_seeder
        lookup = self.suffix_lookup
        if seeder is None or lookup is None:
            return
        req_key = lookup.get_req_key(rid)
        if req_key is None:
            return
        ids_seq = (
            prompt_ids.detach().to("cpu").view(-1).tolist()
            if isinstance(prompt_ids, torch.Tensor)
            else prompt_ids
        )

        def _on_ready(_rid: str, views: List[List[int]], _key: int = int(req_key)) -> None:
            packed: List[int] = []
            for idx, v in enumerate(views):
                if idx > 0:
                    packed.append(-1)
                packed.extend(v)
            if packed:
                lookup.seed_shadow_for_key(_key, packed)

        seeder.submit(rid, ids_seq, _on_ready)

    def on_prefill_before_publish(
        self, batch: ScheduleBatch, next_token_ids: torch.Tensor
    ) -> None:
        if self._profile_steps and self._prof_ring:
            self._prof_flush()
        if self.suffix_lookup is None or batch.forward_mode.is_idle():
            return
        self._lifecycle_step += 1
        bs = len(batch.reqs)
        cur_batch_rids = {req.rid for req in batch.reqs}
        for req in batch.reqs:
            if req is batch.chunked_req:
                if req.rid in self._prefill_pending:
                    self._prefill_pending[req.rid] = self._lifecycle_step
                continue
            prompt_ids = req.origin_input_ids_unpadded
            if isinstance(prompt_ids, torch.Tensor):
                self.suffix_lookup.seed_prompt_tensor(req.rid, prompt_ids)
            else:
                self.suffix_lookup.seed_prompt(req.rid, prompt_ids)
            self._prefill_pending[req.rid] = self._lifecycle_step
            self._maybe_bind_req_arenas(req)
            self._submit_shadow_seed(req.rid, prompt_ids)
        self._reap_prefill_orphans(cur_batch_rids)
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
        tok_src = out_tokens_2d[:bs, :w]
        if tok_src.dtype != torch.int64:
            tok_src = tok_src.to(torch.int64)
        self._pinned_tokens[slot][:bs, :w].copy_(tok_src, non_blocking=True)
        len_src = accept_lens[:bs]
        if len_src.dtype != torch.int32:
            len_src = len_src.to(torch.int32)
        self._pinned_lens[slot][:bs].copy_(len_src, non_blocking=True)
        # bonus_tokens[b] == out_tokens_2d[b, accept_lens[b] - 1] whenever the full
        # accepted width fits inside mega_k (512 >= V=64), eliminating 1 D2H copy/rd.
        if w < int(out_tokens_2d.shape[1]):
            bon_src = bonus_tokens[:bs]
            if bon_src.dtype != torch.int64:
                bon_src = bon_src.to(torch.int64)
            self._pinned_anchor[slot][:bs].copy_(bon_src, non_blocking=True)
        for i, req in enumerate(batch.reqs):
            ml = 0 if match_lens is None else int(match_lens[i])
            self._prev_staged[req.rid] = (slot, i, modes[i], ml)

    def _sync_and_query_suffix(
        self, batch: ScheduleBatch
    ) -> Tuple[List[bool], List[int], List[Any], List[int], List[int]]:
        bs = len(batch.reqs)
        if self.suffix_lookup is None:
            return [False] * bs, [0] * bs, [[] for _ in range(bs)], [0] * bs, [0] * bs

        self._lifecycle_step += 1
        cur_rids = {req.rid for req in batch.reqs}
        for rid in cur_rids:
            self._prefill_pending.pop(rid, None)
        departed = self._active_rids - cur_rids
        for rid in departed:
            self._evict_request_state(rid)
        self._active_rids = cur_rids
        self._reap_prefill_orphans(cur_rids)

        # Zero-copy native tensor fast path: pass already-allocated pinned CPU
        # tensors straight into torch.ops.blackwell_turbo.suffix_store_sync_and_match_batch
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
                self._req_last_out_ids[rid] = req.output_ids
                meta = self.suffix_lookup.ensure_native_meta(rid)
                if not meta.prompt_seeded:
                    prompt_ids = req.origin_input_ids_unpadded
                    if isinstance(prompt_ids, torch.Tensor):
                        self.suffix_lookup.seed_prompt_tensor(rid, prompt_ids)
                    else:
                        self.suffix_lookup.seed_prompt(rid, prompt_ids)
                    self._maybe_bind_req_arenas(req)
                    self._submit_shadow_seed(rid, prompt_ids)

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
                pinned_toks = self._pinned_tokens[shared_slot]
                pinned_anc = self._pinned_anchor[shared_slot]
                for i, (req, meta, cur_out_len, staged) in enumerate(staged_entries):
                    _, _, prev_mode, prev_ml = staged
                    prev_len = int(pinned_lens[i].item())
                    if prev_len > 0:
                        meta.synced_output_len = cur_out_len + prev_len
                        if prev_len <= self.mega_k:
                            pinned_anc[i] = pinned_toks[i, prev_len - 1]
                    modes_buf[i] = mode_to_id(prev_mode)
                    mls_buf[i] = int(prev_ml)
                self.suffix_lookup.sync_and_match_tensors(
                    rids,
                    pinned_toks[:bs],
                    pinned_lens,
                    modes_buf,
                    mls_buf,
                    pinned_anc[:bs],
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
                    if 0 < prev_len <= self.mega_k:
                        anchor_id = int(
                            self._pinned_tokens[slot][row_idx, prev_len - 1].item()
                        )
                    else:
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
                if 0 < prev_len <= self.mega_k:
                    anchor_id = int(
                        self._pinned_tokens[slot][row_idx, prev_len - 1].item()
                    )
                else:
                    anchor_id = int(self._pinned_anchor[slot][row_idx].item())
                self._update_fallback_graft_ema(req.rid, prev_mode, prev_len, prev_ml)
                if req.inflight_steps > 1 and prev_len > 0:
                    inflight = self._pinned_tokens[slot][row_idx, :prev_len].tolist()
            self._req_last_out_ids[req.rid] = req.output_ids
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

    def _get_end_offset_buf(
        self, prefix_lens: torch.Tensor, delta: int
    ) -> torch.Tensor:
        bs = int(prefix_lens.shape[0])
        if prefix_lens.dtype == torch.int32 and bs <= self.max_bs:
            out = self._end_offset_buf_i32[:bs]
            torch.add(prefix_lens, delta, out=out)
            return out
        if prefix_lens.dtype == torch.int64 and bs <= self.max_bs:
            out = self._end_offset_buf_i64[:bs]
            torch.add(prefix_lens, delta, out=out)
            return out
        return prefix_lens + delta

    def _get_num_tok_non_padded(self, bs: int, width: int) -> torch.Tensor:
        key = (int(bs), int(width))
        cached = self._num_tok_non_padded_cache.get(key)
        if cached is None:
            cached = torch.full(
                (), int(bs) * int(width), dtype=torch.int32, device=self.device
            )
            self._num_tok_non_padded_cache[key] = cached
        return cached

    def _resolve_prefix_lens_cpu(
        self, batch: ScheduleBatch, draft_input: DFlashDraftInputV2, prefix_lens: torch.Tensor
    ) -> Tuple[torch.Tensor, int]:
        bs = len(batch.reqs)
        if batch.seq_lens_cpu is not None:
            src = batch.seq_lens_cpu[:bs]
            if src.dtype == torch.int64:
                p = src
            else:
                p = self._prefix_lens_cpu_i64_buf[:bs]
                p.copy_(src)
            if _bw_fused_verify_plan_prepare_out is not None:
                _, total_kv, _ = _bw_fused_verify_plan_prepare_out(p, bs, 0, -1)
                return p, int(total_kv)
            return p, int(sum(p.tolist()))
        p = self._prefix_lens_cpu_i64_buf[:bs]
        p.copy_(prefix_lens[:bs])
        if _bw_fused_verify_plan_prepare_out is not None:
            _, total_kv, _ = _bw_fused_verify_plan_prepare_out(p, bs, 0, -1)
            return p, int(total_kv)
        return p, int(sum(p.tolist()))

    def _extract_tree_accept_fast(
        self,
        *,
        predict: torch.Tensor,
        accept_index: torch.Tensor,
        accept_lens: torch.Tensor,
        prefix_lens: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract [bs, D] accepted tokens, bonus tokens, new_seq_lens, safe_idx,
        and commit positions in one 1-CTA/row Triton launch (zero per-round allocs)."""
        bs = int(accept_index.shape[0])
        depth = int(accept_index.shape[1])
        if (
            not _HAS_TRITON
            or not self._is_cuda_device
            or not predict.is_cuda
            or not accept_index.is_cuda
            or not accept_lens.is_cuda
            or not prefix_lens.is_cuda
            or bs <= 0
            or bs > self.max_bs
            or depth <= 0
            or depth > 64
            or prefix_lens.dtype not in (torch.int32, torch.int64)
        ):
            return _extract_tree_accept_and_positions_py(
                predict=predict,
                accept_index=accept_index,
                accept_lens=accept_lens,
                prefix_lens=prefix_lens,
                bs_arange=self._bs_arange,
            )

        need_elems = bs * depth
        slot = self._accept_extract_slot
        self._accept_extract_slot ^= 1
        tok_buf = self._accept_out_tokens_bufs[slot]
        if tok_buf is None or int(tok_buf.numel()) < need_elems:
            cap_elems = max(need_elems, self.max_bs * max(self.tree_v, depth))
            tok_buf = torch.empty((cap_elems,), dtype=torch.int64, device=self.device)
            self._accept_out_tokens_bufs[slot] = tok_buf
        if (
            self._accept_safe_idx_buf is None
            or int(self._accept_safe_idx_buf.numel()) < need_elems
        ):
            cap_elems = max(need_elems, self.max_bs * max(self.tree_v, depth))
            self._accept_safe_idx_buf = torch.empty(
                (cap_elems,), dtype=torch.int64, device=self.device
            )
            self._accept_positions_buf = torch.empty(
                (cap_elems,), dtype=torch.int64, device=self.device
            )

        out_tokens_2d = tok_buf[:need_elems].view(bs, depth)
        bonus_tokens = self._accept_bonus_bufs[slot][:bs]
        new_seq_lens = (
            self._accept_new_seq_lens_bufs_i32[slot][:bs]
            if prefix_lens.dtype == torch.int32
            else self._accept_new_seq_lens_bufs_i64[slot][:bs]
        )
        safe_idx_2d = self._accept_safe_idx_buf[:need_elems].view(bs, depth)
        positions_2d = self._accept_positions_buf[:need_elems].view(bs, depth)

        pred_1d = predict.reshape(-1)
        if not pred_1d.is_contiguous():
            pred_1d = pred_1d.contiguous()
        al_1d = accept_lens.reshape(-1)
        if not al_1d.is_contiguous():
            al_1d = al_1d.contiguous()
        pl_1d = prefix_lens.reshape(-1)
        if not pl_1d.is_contiguous():
            pl_1d = pl_1d.contiguous()

        block_d = 1 << (depth - 1).bit_length()
        if block_d < 16:
            block_d = 16
        _fused_tree_accept_extract_kernel[(bs,)](
            pred_1d,
            accept_index,
            al_1d,
            pl_1d,
            out_tokens_2d,
            bonus_tokens,
            new_seq_lens,
            safe_idx_2d,
            positions_2d,
            int(accept_index.stride(0)),
            int(accept_index.stride(1)),
            D=depth,
            BLOCK_D=block_d,
            num_warps=1,
        )
        return out_tokens_2d, bonus_tokens, new_seq_lens, safe_idx_2d, positions_2d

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
        precomputed_safe_idx: Optional[torch.Tensor] = None,
        precomputed_positions_2d: Optional[torch.Tensor] = None,
        precomputed_ring_locs: Optional[torch.Tensor] = None,
    ) -> None:
        """Project and write accepted target aux hidden states into DFlash-2 draft KV."""
        worker = self.worker
        bs = int(prefix_lens.shape[0])
        hidden_all_3d = hidden_all.view(bs, verify_width, -1)
        d_aux = int(hidden_all_3d.shape[-1])

        if accept_index is not None:
            # Gather along the accepted tree path [bs, commit_width] into a reusable buffer.
            if (
                precomputed_safe_idx is not None
                and int(precomputed_safe_idx.shape[0]) == bs
                and int(precomputed_safe_idx.shape[1]) >= commit_width
            ):
                safe_idx = (
                    precomputed_safe_idx[:, :commit_width].reshape(-1)
                    if int(precomputed_safe_idx.shape[1]) == commit_width
                    else precomputed_safe_idx[:, :commit_width].contiguous().reshape(-1)
                )
            else:
                safe_idx = accept_index[:, :commit_width].clamp(min=0).reshape(-1)
            need_rows = bs * commit_width
            if (
                self._gathered_hidden_buf is None
                or int(self._gathered_hidden_buf.shape[0]) < need_rows
                or int(self._gathered_hidden_buf.shape[1]) != d_aux
                or self._gathered_hidden_buf.dtype != hidden_all.dtype
            ):
                cap_rows = max(need_rows, self.max_bs * max(self.tree_v, commit_width))
                self._gathered_hidden_buf = torch.empty(
                    (cap_rows, d_aux),
                    dtype=hidden_all.dtype,
                    device=hidden_all.device,
                )
            gathered_hidden = self._gathered_hidden_buf[:need_rows]
            torch.index_select(hidden_all, 0, safe_idx, out=gathered_hidden)
        else:
            gathered_hidden = hidden_all_3d[:, :commit_width, :].reshape(-1, d_aux)

        if (
            precomputed_positions_2d is not None
            and int(precomputed_positions_2d.shape[0]) == bs
            and int(precomputed_positions_2d.shape[1]) >= commit_width
        ):
            positions_1d = (
                precomputed_positions_2d[:, :commit_width].reshape(-1)
                if int(precomputed_positions_2d.shape[1]) == commit_width
                else precomputed_positions_2d[:, :commit_width].contiguous().reshape(-1)
            )
        else:
            positions_2d = prefix_lens[:, None].to(torch.int64) + self._arange_mega[
                :commit_width
            ][None, :]
            positions_1d = positions_2d.reshape(-1)

        if worker.draft_kv_ring is not None:
            if (
                precomputed_ring_locs is not None
                and int(precomputed_ring_locs.numel()) == bs * commit_width
            ):
                ring_locs = precomputed_ring_locs
            elif commit_width == int(worker.block_size):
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
            end_offset=self._get_end_offset_buf(prefix_lens, K),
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
        if (
            isinstance(prefix_lens_cpu, torch.Tensor)
            and prefix_lens_cpu.device.type == "cpu"
            and int(prefix_lens_cpu.numel()) >= bs
        ):
            verify_input.live_seq_lens_cpu = prefix_lens_cpu[:bs]
        batch.out_cache_loc = verify_out_cache_loc

        seq_lens_cpu_backup = batch.seq_lens_cpu
        seq_lens_sum_backup = batch.seq_lens_sum
        target_runner = worker.target_worker.model_runner
        orig_graph_runner = target_runner.decode_cuda_graph_runner
        linear_runner = self.linear_graph_runners.get(K)
        if self._step_controller is not None and bs <= self._step_controller.max_bs:
            _, verify_host_sum, _ = self._step_controller.prepare_verify_plan(
                prefix_lens_cpu,
                bs,
                K,
                need_kv_indptr=False,
                kv_lens_out=self._step_controller.verify_host_seq_lens,
            )
            batch.seq_lens_cpu = self._step_controller.verify_host_seq_lens[:bs]
            batch.seq_lens_sum = int(verify_host_sum)
        else:
            verify_host_seq_lens = prefix_lens_cpu + K
            batch.seq_lens_cpu = verify_host_seq_lens
            batch.seq_lens_sum = int(sum(verify_host_seq_lens.tolist()))
        try:
            if linear_runner is not None:
                linear_runner.set_replay_prefix_lens_cpu(prefix_lens_cpu)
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
            if linear_runner is not None:
                linear_runner.set_replay_prefix_lens_cpu(None)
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
        prefix_lens_sum: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run the stock block_size=16 DFlash-2 draft CUDA graph and return
        (candidate_ids[bs, 15, 16], scores[bs, 15, 16, 16])."""
        if self._draft_block_deps is None:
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

            self._draft_block_deps = (
                ForwardBatch,
                enable_num_token_non_padded,
                _prepare_dflash_draft_block_unchecked,
                _resolve_dflash_embedding_module,
                _selector_lattice,
                draft_tp_context,
                unwrap_lora_layer,
                SpeculativeAlgorithm,
            )
        (
            ForwardBatch,
            enable_num_token_non_padded,
            _prepare_dflash_draft_block_unchecked,
            _resolve_dflash_embedding_module,
            _selector_lattice,
            draft_tp_context,
            unwrap_lora_layer,
            SpeculativeAlgorithm,
        ) = self._draft_block_deps

        worker = self.worker
        bs = len(batch.seq_lens)
        device = self.device
        block_size = int(worker.block_size)
        self._last_draft_ring_locs = None

        worker._ensure_draft_block_buffers(bs)
        if self._cached_embed_module is None and worker._full_embed_gpu is None:
            target_model = worker.target_worker.model_runner.model
            self._cached_embed_module = unwrap_lora_layer(
                _resolve_dflash_embedding_module(worker.draft_model, target_model)
            )

        prep_runner = getattr(worker, "_draft_prep_graph_runner", None)
        prep_graph_res = (
            prep_runner.run(
                bs=bs,
                bonus_tokens=draft_input.bonus_tokens,
                prefix_lens=prefix_lens,
                req_pool_indices=batch.req_pool_indices,
                req_to_token=worker.model_runner.req_to_token_pool.req_to_token,
                embed_module=self._cached_embed_module,
                include_ring=(worker.draft_kv_ring is not None),
            )
            if prep_runner is not None
            else None
        )
        if prep_graph_res is not None:
            (
                block_ids,
                positions_2d,
                verify_out_cache_loc_2d,
                input_embeds,
                ring_locs,
            ) = prep_graph_res
        else:
            ring_locs = None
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
                    end_offset=self._get_end_offset_buf(prefix_lens, block_size),
                    batch_size=bs,
                    draft_token_num=block_size,
                    device=device,
                )
                verify_out_cache_loc_2d.copy_(loc.view(bs, block_size))

            if worker._full_embed_gpu is not None:
                noise_embedding = torch.nn.functional.embedding(
                    block_ids, worker._full_embed_gpu
                )
            else:
                noise_embedding = self._cached_embed_module(block_ids)
            if worker._noise_embed_scale != 1.0:
                noise_embedding = noise_embedding * worker._noise_embed_scale
            input_embeds = worker._condition_draft_embeds(
                noise_embedding.view(-1, noise_embedding.shape[-1])
            )

        positions = positions_2d.reshape(-1)
        draft_out_cache_loc = verify_out_cache_loc_2d.reshape(-1)
        draft_translator = worker.draft_model_runner.runner_ids
        draft_cg_runner = getattr(
            worker.draft_model_runner, "decode_cuda_graph_runner", None
        )
        draft_capture_bs = (
            getattr(draft_cg_runner, "capture_bs", None)
            if draft_cg_runner is not None
            else None
        )
        skip_draft_runner_ids_plan = (
            worker.draft_kv_ring is not None
            and not worker.use_compact_draft_cache
            and not getattr(draft_translator, "is_translating", True)
            and getattr(batch, "can_run_decode_cuda_graph", True) is not False
            and draft_capture_bs is not None
            and bs in draft_capture_bs
        )
        iteration_ids = (
            None
            if skip_draft_runner_ids_plan
            else worker.target_worker.model_runner.runner_ids.plan(
                req_pool_indices=batch.req_pool_indices,
                seq_lens=prefix_lens,
                seq_lens_cpu=prefix_lens_cpu,
                write_virtual=draft_out_cache_loc,
                read_extent=block_size,
            )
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
            draft_seq_lens_sum = int(sum(seq_lens_cpu.tolist()))
        else:
            draft_seq_lens = prefix_lens
            if _bw_fused_verify_plan_prepare_out is not None:
                _, draft_seq_lens_sum, _ = _bw_fused_verify_plan_prepare_out(
                    prefix_lens_cpu, bs, block_size, -1, kv_lens_out=seq_lens_cpu
                )
            else:
                seq_lens_cpu.copy_(prefix_lens_cpu)
                seq_lens_cpu.add_(block_size)
                draft_seq_lens_sum = (
                    int(prefix_lens_sum)
                    if prefix_lens_sum is not None
                    else int(sum(prefix_lens_cpu.tolist()))
                ) + bs * block_size

        if self._cached_enable_num_token_non_padded is None:
            self._cached_enable_num_token_non_padded = bool(
                enable_num_token_non_padded()
            )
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
                self._get_num_tok_non_padded(bs, block_size)
                if self._cached_enable_num_token_non_padded
                else None
            ),
            global_num_token_non_padded_cpu=bs * block_size,
            can_run_decode_cuda_graph=batch.can_run_decode_cuda_graph,
        )
        if iteration_ids is not None:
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
            if ring_locs is None:
                ring_locs = worker.draft_kv_ring.block_locs(
                    batch.req_pool_indices, positions, block_size
                )
            forward_batch.out_cache_loc = ring_locs
            forward_batch.out_cache_loc_virtual = None
            self._last_draft_ring_locs = (bs, block_size, ring_locs)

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

    def _prof_flush(self) -> None:
        if not self._prof_ring:
            return
        torch.cuda.synchronize(self.device)
        wall_rounds = []
        wall_insides = []
        suffix_ms = []
        draft_ms = []
        tree_ms = []
        prep_ms = []
        verify_ms = []
        accept_ms = []
        compact_ms = []
        draftkv_ms = []
        gpu_tot_ms = []
        host_bubble_ms = []
        taus = []
        cg_hits = 0
        modes_seen: Dict[str, int] = {}
        last_plen = 0
        for rec in self._prof_ring:
            (
                mode_tag,
                plen,
                wall_r,
                wall_in,
                suf_m,
                cg_ok,
                acc_len_t,
                evs,
            ) = rec
            e0, e1, e2, e3, e4, e5, e6, e7 = evs
            modes_seen[mode_tag] = modes_seen.get(mode_tag, 0) + 1
            last_plen = plen
            if cg_ok:
                cg_hits += 1
            d_ms = e0.elapsed_time(e1)
            tr_ms = e1.elapsed_time(e2)
            pr_ms = e2.elapsed_time(e3)
            vr_ms = e3.elapsed_time(e4)
            ac_ms = e4.elapsed_time(e5)
            cm_ms = e5.elapsed_time(e6)
            dk_ms = e6.elapsed_time(e7)
            gt_ms = e0.elapsed_time(e7)
            draft_ms.append(d_ms)
            tree_ms.append(tr_ms)
            prep_ms.append(pr_ms)
            verify_ms.append(vr_ms)
            accept_ms.append(ac_ms)
            compact_ms.append(cm_ms)
            draftkv_ms.append(dk_ms)
            gpu_tot_ms.append(gt_ms)
            wall_insides.append(wall_in)
            suffix_ms.append(suf_m)
            taus.append(float(acc_len_t.item()))
            if wall_r is not None:
                wall_rounds.append(wall_r)
                host_bubble_ms.append(wall_r - gt_ms)
        med = statistics.median
        avg_tau = statistics.mean(taus)
        med_wall = med(wall_rounds) if wall_rounds else med(gpu_tot_ms)
        eff_tps = (avg_tau / max(med_wall * 1e-3, 1e-6)) if med_wall > 0 else 0.0
        logger.info(
            "[MUSE_STEP_PROF] n=%d plen~%d modes=%s cg=%d/%d avg_tau=%.3f eff_tps=%.1f | "
            "wall_round=%.3fms wall_in=%.3fms gpu_tot=%.3fms host_bubble=%.3fms suffix=%.3fms | "
            "draft=%.3fms tree=%.3fms prep=%.3fms verify=%.3fms accept=%.3fms compact=%.3fms draftkv=%.3fms",
            len(self._prof_ring),
            last_plen,
            modes_seen,
            cg_hits,
            len(self._prof_ring),
            avg_tau,
            eff_tps,
            med_wall,
            med(wall_insides),
            med(gpu_tot_ms),
            med(host_bubble_ms) if host_bubble_ms else 0.0,
            med(suffix_ms),
            med(draft_ms),
            med(tree_ms),
            med(prep_ms),
            med(verify_ms),
            med(accept_ms),
            med(compact_ms),
            med(draftkv_ms),
        )
        self._prof_ring.clear()
        self._prof_ev_idx = 0
        self._prof_last_t = None

    def _build_v3_tree_cached(
        self,
        *,
        step_builder: Any,
        anchor_ids: torch.Tensor,
        prefix_lens: torch.Tensor,
        prefix_lens_cpu: torch.Tensor,
        candidate_ids: Optional[torch.Tensor],
        scores: Optional[torch.Tensor],
        suffix_chains: List[Any],
        taus: List[float],
        spine_thresholds: List[float],
        ff_chains: Optional[List[List[int]]],
        seeds: Optional[List[int]],
        temperatures: Optional[List[float]],
        ze_betas: Optional[List[float]],
        score_mode: int,
        expand_mask: bool,
    ):
        """Invoke `extract_dflash_tree_v3` with dirty-tracked GPU staging buffers.

        Eliminates 7-9 redundant per-round `cudaMemcpyAsync` H2D copies in steady-state
        T=1.0 ZE/MZE decode while preserving bit-exact outputs and fallback parity.
        """
        ns = getattr(torch.ops, "blackwell_turbo", None)
        can_direct = (
            getattr(self, "_is_cuda_device", torch.device(self.device).type == "cuda")
            and ns is not None
            and hasattr(ns, "extract_dflash_tree_v3")
            and hasattr(step_builder, "_suffix_gpu")
            and hasattr(step_builder, "_tau_gpu")
            and hasattr(step_builder, "_seed_gpu")
            and hasattr(step_builder, "draft_tokens")
        )
        if not can_direct:
            return step_builder.build_v3(
                anchor_ids=anchor_ids,
                prefix_lens=prefix_lens,
                prefix_lens_cpu=prefix_lens_cpu.tolist(),
                candidate_ids=candidate_ids,
                scores=scores,
                suffix_chains=suffix_chains,
                taus=taus,
                spine_thresholds=spine_thresholds,
                ff_chains=ff_chains,
                seeds=seeds,
                temperatures=temperatures,
                ze_betas=ze_betas,
                score_mode=score_mode,
                expand_mask=expand_mask,
            )

        bs = int(anchor_ids.shape[0])
        V = int(step_builder.V)
        any_suffix = False
        need_len_sync = False
        cur_lens: List[int] = [0] * bs
        for b in range(bs):
            chain = suffix_chains[b]
            clen = min(len(chain), V - 1)
            cur_lens[b] = clen
            step_builder._suffix_len_host[b] = clen
            if clen > 0:
                any_suffix = True
                if isinstance(chain, torch.Tensor):
                    step_builder._suffix_host[b, :clen].copy_(chain[:clen])
                else:
                    step_builder._suffix_host[b, :clen] = torch.as_tensor(
                        chain[:clen], dtype=torch.int64
                    )
            if clen != self._v3_gpu_suffix_lens[b]:
                need_len_sync = True
        if any_suffix:
            step_builder._suffix_gpu[:bs].copy_(
                step_builder._suffix_host[:bs], non_blocking=True
            )
            step_builder._suffix_len_gpu[:bs].copy_(
                step_builder._suffix_len_host[:bs], non_blocking=True
            )
            for b in range(bs):
                self._v3_gpu_suffix_lens[b] = cur_lens[b]
        elif need_len_sync:
            step_builder._suffix_len_gpu.zero_()
            for b in range(self.max_bs):
                self._v3_gpu_suffix_lens[b] = 0

        ff_tok_arg = None
        ff_len_arg = None
        has_ff = ff_chains is not None and any(len(c) > 0 for c in ff_chains)
        if has_ff and ff_chains is not None:
            for b in range(bs):
                fc = ff_chains[b]
                flen = min(len(fc), V - 1)
                step_builder._ff_len_host[b] = flen
                if flen > 0:
                    step_builder._ff_host[b, :flen] = torch.as_tensor(
                        fc[:flen], dtype=torch.int64
                    )
                self._v3_gpu_ff_lens[b] = flen
            step_builder._ff_gpu[:bs].copy_(
                step_builder._ff_host[:bs], non_blocking=True
            )
            step_builder._ff_len_gpu[:bs].copy_(
                step_builder._ff_len_host[:bs], non_blocking=True
            )
            ff_tok_arg = step_builder._ff_gpu[:bs]
            ff_len_arg = step_builder._ff_len_gpu[:bs]

        tau_tup = tuple(float(taus[b]) for b in range(bs))
        if tau_tup != self._v3_last_taus:
            for b, tv in enumerate(tau_tup):
                step_builder._tau_host[b] = tv
            step_builder._tau_gpu[:bs].copy_(
                step_builder._tau_host[:bs], non_blocking=True
            )
            self._v3_last_taus = tau_tup

        spine_tup = tuple(float(spine_thresholds[b]) for b in range(bs))
        if spine_tup != self._v3_last_spines:
            for b, sv in enumerate(spine_tup):
                step_builder._spine_host[b] = sv
            step_builder._spine_gpu[:bs].copy_(
                step_builder._spine_host[:bs], non_blocking=True
            )
            self._v3_last_spines = spine_tup

        seeds_arg = None
        if seeds is not None:
            seed_tup = tuple(int(seeds[b]) for b in range(bs))
            if seed_tup != self._v3_last_seeds:
                for b, sv in enumerate(seed_tup):
                    step_builder._seed_host[b] = sv
                step_builder._seed_gpu[:bs].copy_(
                    step_builder._seed_host[:bs], non_blocking=True
                )
                self._v3_last_seeds = seed_tup
            seeds_arg = step_builder._seed_gpu[:bs]

        temps_arg = None
        if temperatures is not None:
            temp_tup = tuple(float(temperatures[b]) for b in range(bs))
            if temp_tup != self._v3_last_temps:
                for b, tv in enumerate(temp_tup):
                    step_builder._temp_host[b] = tv
                step_builder._temp_gpu[:bs].copy_(
                    step_builder._temp_host[:bs], non_blocking=True
                )
                self._v3_last_temps = temp_tup
            temps_arg = step_builder._temp_gpu[:bs]

        betas_arg = None
        if ze_betas is not None:
            beta_tup = tuple(float(ze_betas[b]) for b in range(bs))
            if beta_tup != self._v3_last_betas:
                for b, bv in enumerate(beta_tup):
                    step_builder._beta_host[b] = bv
                step_builder._beta_gpu[:bs].copy_(
                    step_builder._beta_host[:bs], non_blocking=True
                )
                self._v3_last_betas = beta_tup
            betas_arg = step_builder._beta_gpu[:bs]

        anc = anchor_ids.reshape(-1)
        if anc.dtype != torch.int64:
            anc = anc.to(torch.int64)
        if not anc.is_contiguous():
            anc = anc.contiguous()
        cand_arg = None
        if candidate_ids is not None:
            cand_arg = candidate_ids[:bs]
            if cand_arg.dtype != torch.int64:
                cand_arg = cand_arg.to(torch.int64)
            if not cand_arg.is_contiguous():
                cand_arg = cand_arg.contiguous()
        scores_arg = None
        if scores is not None:
            scores_arg = scores[:bs]
            if not scores_arg.is_contiguous():
                scores_arg = scores_arg.contiguous()
        pref_arg = prefix_lens[:bs]
        if pref_arg.dtype != torch.int64:
            pref_arg = pref_arg.to(torch.int64)
        if not pref_arg.is_contiguous():
            pref_arg = pref_arg.contiguous()

        ns.extract_dflash_tree_v3(
            anc,
            cand_arg,
            scores_arg,
            None,
            ff_tok_arg,
            ff_len_arg,
            step_builder._suffix_gpu[:bs],
            step_builder._suffix_len_gpu[:bs],
            pref_arg,
            step_builder._tau_gpu[:bs],
            step_builder._spine_gpu[:bs],
            seeds_arg,
            temps_arg,
            betas_arg,
            int(score_mode),
            step_builder.draft_tokens[:bs],
            step_builder.positions[:bs],
            step_builder.retrieve_index[:bs],
            step_builder.retrieve_next_token[:bs],
            step_builder.retrieve_next_sibling[:bs],
            step_builder.local_mask[:bs],
        )
        custom_mask = (
            step_builder._expand_mask(bs, prefix_lens, prefix_lens_cpu.tolist())
            if expand_mask
            else step_builder._dummy_mask
        )
        return (
            step_builder.draft_tokens[:bs].reshape(-1),
            step_builder.positions[:bs].reshape(-1),
            step_builder.retrieve_index[:bs],
            step_builder.retrieve_next_token[:bs],
            step_builder.retrieve_next_sibling[:bs],
            custom_mask,
        )

    def _accept_tree_ze_mze_cached(
        self,
        *,
        step_builder: Any,
        bs: int,
        seeds: List[int],
        temperatures: List[float],
        top_ks: List[int],
        top_ps: List[float],
        logits: Optional[torch.Tensor],
        topk_vals: Optional[torch.Tensor],
        topk_ids: Optional[torch.Tensor],
        max_depth: int,
        eos_token_id: int,
        accept_mode: int,
    ):
        """Invoke `ze_mze_tree_accept(_topk)` reusing dirty-tracked GPU parameter buffers.

        Eliminates 4 redundant H2D `cudaMemcpyAsync` calls per round on steady-state T=1.0.
        """
        ns = getattr(torch.ops, "blackwell_turbo", None)
        can_direct = (
            getattr(self, "_is_cuda_device", torch.device(self.device).type == "cuda")
            and ns is not None
            and hasattr(step_builder, "_seed_gpu")
            and hasattr(step_builder, "_topk_gpu")
            and hasattr(step_builder, "_accept_tokens_buf")
            and (
                (
                    topk_vals is not None
                    and topk_ids is not None
                    and hasattr(ns, "ze_mze_tree_accept_topk")
                )
                or (logits is not None and hasattr(ns, "ze_mze_tree_accept"))
            )
        )
        if not can_direct:
            return step_builder.accept_tree_ze_mze(
                bs=bs,
                seeds=seeds,
                temperatures=temperatures,
                top_ks=top_ks,
                top_ps=top_ps,
                logits=logits,
                topk_vals=topk_vals,
                topk_ids=topk_ids,
                max_depth=max_depth,
                eos_token_id=eos_token_id,
                accept_mode=accept_mode,
            )

        seed_tup = tuple(int(seeds[b]) for b in range(bs))
        if seed_tup != self._v3_last_seeds:
            for b, sv in enumerate(seed_tup):
                step_builder._seed_host[b] = sv
            step_builder._seed_gpu[:bs].copy_(
                step_builder._seed_host[:bs], non_blocking=True
            )
            self._v3_last_seeds = seed_tup

        temp_tup = tuple(float(temperatures[b]) for b in range(bs))
        if temp_tup != self._v3_last_temps:
            for b, tv in enumerate(temp_tup):
                step_builder._temp_host[b] = tv
            step_builder._temp_gpu[:bs].copy_(
                step_builder._temp_host[:bs], non_blocking=True
            )
            self._v3_last_temps = temp_tup

        tk_tup = tuple(int(top_ks[b]) for b in range(bs))
        if tk_tup != self._v3_last_topks:
            for b, kv in enumerate(tk_tup):
                step_builder._topk_host[b] = kv
            step_builder._topk_gpu[:bs].copy_(
                step_builder._topk_host[:bs], non_blocking=True
            )
            self._v3_last_topks = tk_tup

        tp_tup = tuple(float(top_ps[b]) for b in range(bs))
        if tp_tup != self._v3_last_topps:
            for b, pv in enumerate(tp_tup):
                step_builder._topp_host[b] = pv
            step_builder._topp_gpu[:bs].copy_(
                step_builder._topp_host[:bs], non_blocking=True
            )
            self._v3_last_topps = tp_tup

        V = int(step_builder.V)
        depth_cap = min(V, int(max_depth))
        out_tok = step_builder._accept_tokens_buf.view(-1)[: bs * depth_cap].view(
            bs, depth_cap
        )
        out_idx = step_builder._accept_index_buf.view(-1)[: bs * depth_cap].view(
            bs, depth_cap
        )
        out_len = step_builder._accept_lens_buf[:bs]
        out_bon = step_builder._bonus_tokens_buf[:bs]

        if topk_vals is not None and topk_ids is not None:
            tk_i64 = topk_ids if topk_ids.dtype == torch.int64 else topk_ids.to(torch.int64)
            ns.ze_mze_tree_accept_topk(
                topk_vals if topk_vals.is_contiguous() else topk_vals.contiguous(),
                tk_i64 if tk_i64.is_contiguous() else tk_i64.contiguous(),
                step_builder.draft_tokens[:bs],
                step_builder.positions[:bs],
                step_builder.retrieve_next_token[:bs],
                step_builder.retrieve_next_sibling[:bs],
                step_builder._seed_gpu[:bs],
                step_builder._temp_gpu[:bs],
                step_builder._topk_gpu[:bs],
                step_builder._topp_gpu[:bs],
                int(eos_token_id),
                int(accept_mode),
                out_tok,
                out_idx,
                out_len,
                out_bon,
            )
            return out_tok, out_idx, out_len, out_bon

        assert logits is not None
        vocab = int(logits.shape[-1])
        all_bounded_tk = all(1 <= k <= 256 and k < vocab for k in tk_tup)
        any_filter = any(1 <= k < vocab for k in tk_tup) or any(
            0.0 < p < 1.0 for p in tp_tup
        )
        if all_bounded_tk:
            max_tk = max(tk_tup)
        elif not any_filter:
            max_tk = -1
        else:
            max_tk = 0
        logits_3d = logits.view(bs, V, -1)
        ns.ze_mze_tree_accept(
            logits_3d if logits_3d.is_contiguous() else logits_3d.contiguous(),
            step_builder.draft_tokens[:bs],
            step_builder.positions[:bs],
            step_builder.retrieve_next_token[:bs],
            step_builder.retrieve_next_sibling[:bs],
            step_builder._seed_gpu[:bs],
            step_builder._temp_gpu[:bs],
            step_builder._topk_gpu[:bs],
            step_builder._topp_gpu[:bs],
            int(max_tk),
            int(eos_token_id),
            int(accept_mode),
            out_tok,
            out_idx,
            out_len,
            out_bon,
        )
        return out_tok, out_idx, out_len, out_bon

    def _scatter_ze_predict_flat(
        self,
        ze_tokens_2d: torch.Tensor,
        ze_index: torch.Tensor,
        bs: int,
        V: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Scatter [bs, D] ZE/MZE accepted tokens into [bs * V] int32 with zero host syncs.

        Avoids boolean-mask indexing on CUDA tensors, which triggered two blocking
        `at::nonzero` cudaStreamSynchronize calls per decode round.
        Returns `(predict_flat[bs * V], accept_index_i32[bs, D])` backed by a 2-slot ring.
        """
        n_slots = int(bs) * int(V)
        flat_n = int(ze_index.numel())
        need_cap = max(n_slots, flat_n)
        if int(self._ze_predict_pad_bufs[0].numel()) < need_cap + 1:
            self._ze_predict_pad_bufs = [
                torch.zeros((need_cap + 1,), dtype=torch.int32, device=self.device)
                for _ in range(2)
            ]
        if int(self._ze_accept_index_i32_bufs[0].numel()) < flat_n:
            self._ze_accept_index_i32_bufs = [
                torch.empty((need_cap,), dtype=torch.int32, device=self.device)
                for _ in range(2)
            ]
        if int(self._ze_safe_idx_buf.numel()) < flat_n:
            self._ze_safe_idx_buf = torch.empty(
                (need_cap,), dtype=torch.int64, device=self.device
            )
            self._ze_src_i32_buf = torch.empty(
                (need_cap,), dtype=torch.int32, device=self.device
            )

        slot = self._ze_predict_slot
        self._ze_predict_slot ^= 1
        predict_pad = self._ze_predict_pad_bufs[slot][: n_slots + 1]
        predict_pad.zero_()
        idx_i32 = self._ze_accept_index_i32_bufs[slot][:flat_n].view_as(ze_index)
        if flat_n > 0:
            ze_idx_flat = ze_index.reshape(-1)
            idx_i32.reshape(-1).copy_(ze_idx_flat)
            safe_idx = self._ze_safe_idx_buf[:flat_n]
            safe_idx.copy_(ze_idx_flat)
            invalid_mask = (safe_idx < 0) | (safe_idx >= n_slots)
            safe_idx.masked_fill_(invalid_mask, n_slots)
            src_i32 = self._ze_src_i32_buf[:flat_n]
            src_i32.copy_(ze_tokens_2d.reshape(-1))
            predict_pad.scatter_(0, safe_idx, src_i32)
        return predict_pad[:n_slots], idx_i32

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

        prof = self._profile_steps
        t_enter = time.perf_counter() if prof else 0.0
        wall_round_ms = (
            (t_enter - self._prof_last_t) * 1e3
            if (prof and self._prof_last_t is not None)
            else None
        )
        if prof:
            self._prof_last_t = t_enter

        prefix_lens = batch.seq_lens
        prefix_lens_cpu, prefix_lens_sum = self._resolve_prefix_lens_cpu(
            batch, draft_input, prefix_lens
        )

        # Step 1: Sync Stage-0 suffix history and query longest matches.
        t_suf0 = time.perf_counter() if prof else 0.0
        aligned, match_lens, conts, cooldowns, streaks = self._sync_and_query_suffix(
            batch
        )
        suf_ms = (time.perf_counter() - t_suf0) * 1e3 if prof else 0.0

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
                    not self._decode_spec_attn_mode
                    and self.stage1_tree
                    and 64 not in self.linear_graph_runners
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

        # Decode-mode target_verify (TRTLLMHAAttnBackend) cannot execute flattened 1D
        # Eagle masks. Single-request Stage-0 already returned via _run_linear_stage0
        # above; multi-request decode batches fall back cleanly to stock K=16 DFlash-2.
        if self._decode_spec_attn_mode:
            self._step_counters["fallback"] += 1
            return None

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

        # At long context (>=16K) without a Stage-0 linear match, delegate to the
        # sync-free primary K=16 linear DFlash-2 CUDA graph (1 Q-tile pass over the
        # 233K KV cache vs 4 passes for V=64, at 0 MB extra VRAM). Stage-0 256K C++
        # suffix remains live via stage_decode_before_publish and immediately triggers
        # K=64/128/256/512 when a codebase edit matches.
        if (
            not all_tier_a
            and self.long_ctx_linear_k16
            and bs == 1
            and int(prefix_lens_sum) >= self.long_ctx_thresh
        ):
            self._step_counters["fallback"] += 1
            return None

        V = self.tree_v
        active_builder = self.tree_builder
        active_runner = self.tree_graph_runner
        active_graft_max = min(self.hybrid_graft_max, max(1, V // 2))
        prof_evs = None
        if prof:
            prof_evs = self._prof_events[self._prof_ev_idx]
            self._prof_ev_idx += 1
            prof_evs[0].record()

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
                prefix_lens_sum=prefix_lens_sum,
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
                    cap_i = self._compute_graft_cap(
                        batch.reqs[i].rid, match_lens[i], active_graft_max
                    )
                    graft = conts[i][:cap_i]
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

        # Step 4: Per-row calibration temperature, grammar forced-token chains, and ZE/MZE params.
        if prof_evs is not None:
            prof_evs[1].record()
        taus: List[float] = []
        spine_thresholds: List[float] = []
        row_temps: List[float] = []
        row_top_ks: List[int] = []
        row_top_ps: List[float] = []
        row_seeds: List[int] = []
        all_greedy = bool(batch.sampling_info.facts.all_greedy)
        for req in batch.reqs:
            sp = req.sampling_params
            temp = float(sp.temperature)
            row_temps.append(0.0 if all_greedy else temp)
            row_top_ks.append(int(getattr(sp, "top_k", 0) or 0))
            row_top_ps.append(float(getattr(sp, "top_p", 1.0) or 1.0))
            row_seeds.append(self._get_req_seed(req))
            if all_greedy or temp <= 1e-5:
                taus.append(self.greedy_tau)
                spine_thresholds.append(self.spine_thresh)
            else:
                taus.append(max(0.75, temp))
                spine_thresholds.append(0.0)

        ff_chains = (
            self._extract_ff_chains(batch, max_ff=min(16, max(1, V - 1)))
            if not all_tier_a
            else [[] for _ in range(bs)]
        )
        any_ff = any(len(c) > 0 for c in ff_chains)
        if any_ff:
            self._step_counters["ff_grammar"] += 1
            max_ff_len = max(len(c) for c in ff_chains)
            max_tree_depth = min(V, max(max_tree_depth, max_ff_len + 1))

        use_ze_mode = (
            not all_greedy
            and self.spec_mode in ("ze", "mze", "dice")
            and self._v3_tree_builder is not None
            and self._sampling_supports_ze_mze(
                batch, batch.sampling_info, is_mze=(self.spec_mode == "mze")
            )
        )
        use_v3_tree = (
            self._v3_tree_builder is not None and (use_ze_mode or any_ff)
        )

        # Note: ScheduleBatch.can_run_decode_cuda_graph can be None or False on
        # speculative decode entry before eagle_prepare_for_verify checks active_runner;
        # active_runner.supports_direct_mask(bs) gates graph eligibility and
        # MuseDirectMaskVerifyInput auto-expands custom_mask on any eager fallback.
        use_direct_mask = (
            self.direct_tree_mask
            and active_runner is not None
            and active_runner.supports_direct_mask(bs)
            and not batch.forward_mode.is_idle()
        )
        if not self._logged_direct_mask_status:
            self._logged_direct_mask_status = True
            logger.info(
                "MuseHybridSpec direct_tree_mask=%s (cfg=%s, runner=%s, supports_bs=%s, batch_cg=%r, hooked=%s, bs=%d, V=%d)",
                use_direct_mask,
                self.direct_tree_mask,
                active_runner is not None,
                active_runner.supports_direct_mask(bs) if active_runner is not None else False,
                getattr(batch, "can_run_decode_cuda_graph", "<missing>"),
                getattr(active_runner, "_sync_free_wrappers_hooked", 0)
                if active_runner is not None
                else 0,
                bs,
                V,
            )
        prefix_lens_cpu_list = None if use_direct_mask else prefix_lens_cpu.tolist()

        # Step 5: Build V-node prefix tree on GPU in ~20 us (skip flat bool mask when direct-packing).
        if use_v3_tree:
            step_builder = self._v3_tree_builder
            if not use_ze_mode or self.spec_mode == "mze":
                tree_score_mode = _BW_TREE_SCORE_STANDARD
            elif self.spec_mode == "dice":
                tree_score_mode = _BW_TREE_SCORE_DICE
            else:
                tree_score_mode = _BW_TREE_SCORE_ZE
            (
                verify_input_ids,
                verify_positions,
                retrieve_index,
                retrieve_next_token,
                retrieve_next_sibling,
                custom_mask,
            ) = self._build_v3_tree_cached(
                step_builder=step_builder,
                anchor_ids=draft_input.bonus_tokens[:bs],
                prefix_lens=prefix_lens,
                prefix_lens_cpu=prefix_lens_cpu,
                candidate_ids=candidate_ids,
                scores=scores,
                suffix_chains=suffix_chains,
                taus=taus,
                spine_thresholds=spine_thresholds,
                ff_chains=ff_chains if any_ff else None,
                seeds=row_seeds if use_ze_mode else None,
                temperatures=row_temps if use_ze_mode else None,
                ze_betas=(
                    ([1.0] * bs if self.spec_mode == "dice" else [self.ze_beta] * bs)
                    if use_ze_mode
                    else None
                ),
                score_mode=tree_score_mode,
                expand_mask=not use_direct_mask,
            )
            active_builder = step_builder
        else:
            (
                verify_input_ids,
                verify_positions,
                retrieve_index,
                retrieve_next_token,
                retrieve_next_sibling,
                custom_mask,
            ) = active_builder.build(
                anchor_ids=draft_input.bonus_tokens[:bs],
                prefix_lens=prefix_lens,
                prefix_lens_cpu=(
                    prefix_lens_cpu_list if prefix_lens_cpu_list is not None else []
                ),
                candidate_ids=candidate_ids,
                scores=scores,
                suffix_chains=suffix_chains,
                taus=taus,
                spine_thresholds=spine_thresholds,
                expand_mask=not use_direct_mask,
            )

        # Step 6: Allocate V verify KV slots and run unified V CUDA graph!
        if prof_evs is not None:
            prof_evs[2].record()
        verify_out_cache_loc = assign_extend_cache_locs_func(
            req_pool_indices=batch.req_pool_indices,
            req_to_token=worker.model_runner.req_to_token_pool.req_to_token,
            start_offset=prefix_lens,
            end_offset=self._get_end_offset_buf(prefix_lens, V),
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
        verify_cls = MuseDirectMaskVerifyInput if use_direct_mask else EagleVerifyInput
        eagle_verify_input = verify_cls(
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
        direct_ctx = None
        if use_direct_mask:
            # _pack_local_tree_mask_kernel loads prefix_lens_gpu and casts .to(tl.int64)
            # in registers, so contiguous int32/int64 avoids a per-round cast kernel.
            if (
                prefix_lens.dtype in (torch.int32, torch.int64)
                and prefix_lens.is_contiguous()
            ):
                p_gpu_direct = prefix_lens[:bs]
            else:
                p_gpu_direct = self._prefix_lens_gpu_i64_buf[:bs]
                p_gpu_direct.copy_(prefix_lens[:bs])
            eagle_verify_input.attach_direct_mask(
                runner=active_runner,
                builder=active_builder,
                prefix_lens_gpu=p_gpu_direct,
                prefix_lens_cpu=prefix_lens_cpu,
            )
            direct_ctx = (
                active_builder.local_mask[:bs],
                active_builder.positions[:bs],
                p_gpu_direct,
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
            if active_runner is not None:
                active_runner.set_replay_prefix_lens_cpu(
                    prefix_lens_cpu, direct_mask_ctx=direct_ctx
                )
                target_runner.decode_cuda_graph_runner = active_runner
            verify_forward_batch, _ = eagle_prepare_for_verify(
                eagle_verify_input,
                worker.model_runner.req_to_token_pool,
                batch,
                worker.target_worker,
            )
            if active_runner is not None:
                # Clear before forward_batch_generation so any eager fallback expands full custom_mask.
                active_runner.set_replay_prefix_lens_cpu(None, direct_mask_ctx=None)
            if prof_evs is not None:
                prof_evs[3].record()
            target_out = worker.target_worker.forward_batch_generation(
                batch=None,
                forward_batch=verify_forward_batch,
                is_verify=True,
            )
            if prof_evs is not None:
                prof_evs[4].record()
        finally:
            if active_runner is not None:
                active_runner.set_replay_prefix_lens_cpu(None, direct_mask_ctx=None)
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
        ze_accepted = False
        ze_direct_tokens_2d: Optional[torch.Tensor] = None
        ze_direct_bonus: Optional[torch.Tensor] = None
        ze_predict_flat_ref: Optional[torch.Tensor] = None
        ze_index_i32_ref: Optional[torch.Tensor] = None
        ze_lens_i32_ref: Optional[torch.Tensor] = None
        if (
            use_ze_mode
            and self._v3_tree_builder is not None
            and self._sampling_supports_ze_mze(
                batch, sampling_info, is_mze=(self.spec_mode == "mze")
            )
        ):
            try:
                from sglang.srt.sampling.verify_accept import TreeAccept

                accept_mode = (
                    _BW_ACCEPT_MODE_MZE
                    if self.spec_mode == "mze"
                    else _BW_ACCEPT_MODE_ZE
                )
                ze_topk_vals = None
                ze_topk_ids = None
                ze_logits_arg = logits
                logits_2d = logits.view(bs * V, -1)
                vocab_n = int(logits_2d.shape[-1])
                bw_ns = getattr(torch.ops, "blackwell_turbo", None)
                if (
                    logits_2d.is_cuda
                    and logits_2d.dtype == torch.bfloat16
                    and vocab_n >= 64
                    and all(1 <= k <= 64 for k in row_top_ks)
                    and bw_ns is not None
                    and hasattr(bw_ns, "logit_softcap_topk64_out")
                ):
                    m_rows = bs * V
                    if (
                        self._ze_top64_vals_buf is None
                        or int(self._ze_top64_vals_buf.shape[0]) < m_rows
                    ):
                        cap_rows = max(m_rows, self.max_bs * V)
                        self._ze_top64_vals_buf = torch.empty(
                            (cap_rows, 64), dtype=torch.float32, device=self.device
                        )
                        self._ze_top64_ids_i32_buf = torch.empty(
                            (cap_rows, 64), dtype=torch.int32, device=self.device
                        )
                        self._ze_top64_ids_i64_buf = torch.empty(
                            (cap_rows, 64), dtype=torch.int64, device=self.device
                        )
                        self._ze_top64_argmax_buf = torch.empty(
                            (cap_rows,), dtype=torch.int32, device=self.device
                        )
                    tv = self._ze_top64_vals_buf[:m_rows]
                    ti32 = self._ze_top64_ids_i32_buf[:m_rows]
                    ti64 = self._ze_top64_ids_i64_buf[:m_rows]
                    am = self._ze_top64_argmax_buf[:m_rows]
                    bw_ns.logit_softcap_topk64_out(
                        logits_2d if logits_2d.is_contiguous() else logits_2d.contiguous(),
                        0.0,
                        1.0,
                        tv,
                        ti32,
                        am,
                    )
                    ti64.copy_(ti32)
                    ze_topk_vals = tv.view(bs, V, 64)
                    ze_topk_ids = ti64.view(bs, V, 64)
                    ze_logits_arg = None
                ze_tokens_2d, ze_index, ze_lens, ze_bonus = (
                    self._accept_tree_ze_mze_cached(
                        step_builder=self._v3_tree_builder,
                        bs=bs,
                        seeds=row_seeds,
                        temperatures=row_temps,
                        top_ks=row_top_ks,
                        top_ps=row_top_ps,
                        logits=ze_logits_arg,
                        topk_vals=ze_topk_vals,
                        topk_ids=ze_topk_ids,
                        max_depth=max_tree_depth,
                        eos_token_id=self._scalar_eos_id,
                        accept_mode=accept_mode,
                    )
                )
                predict_flat, ze_index_i32 = self._scatter_ze_predict_flat(
                    ze_tokens_2d=ze_tokens_2d,
                    ze_index=ze_index,
                    bs=bs,
                    V=V,
                )
                ze_lens_i32 = (
                    ze_lens if ze_lens.dtype == torch.int32 else ze_lens.to(torch.int32)
                )
                accept = verify.commit(
                    TreeAccept(
                        tokens=predict_flat,
                        accept_lens=ze_lens_i32,
                        accept_index=ze_index_i32,
                    ),
                    logits_output=logits_output,
                )
                ze_accepted = True
                ze_direct_tokens_2d = ze_tokens_2d
                ze_direct_bonus = ze_bonus
                ze_predict_flat_ref = predict_flat
                ze_index_i32_ref = ze_index_i32
                ze_lens_i32_ref = ze_lens_i32
                if accept_mode == _BW_ACCEPT_MODE_MZE:
                    self._step_counters["mze_accept"] += 1
                else:
                    self._step_counters["ze_accept"] += 1
            except Exception as exc:
                if not self._ze_commit_warned:
                    logger.warning(
                        "ZE/MZE tree accept fell back to stock accept_draft_tree: %s",
                        exc,
                    )
                    self._ze_commit_warned = True
                ze_accepted = False

        if not ze_accepted:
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
        # When verify.commit returned the ZE/MZE TreeAccept untouched, reuse the
        # kernel's direct outputs to skip 7 redundant eager CUDA gather kernels.
        precomputed_safe_idx: Optional[torch.Tensor] = None
        precomputed_positions_2d: Optional[torch.Tensor] = None
        if (
            ze_accepted
            and ze_direct_tokens_2d is not None
            and ze_direct_bonus is not None
            and predict is ze_predict_flat_ref
            and accept_index is ze_index_i32_ref
            and accept_lens is ze_lens_i32_ref
        ):
            out_tokens_2d = (
                ze_direct_tokens_2d
                if ze_direct_tokens_2d.dtype == torch.int64
                else ze_direct_tokens_2d.to(torch.int64)
            )
            bonus_tokens = (
                ze_direct_bonus
                if ze_direct_bonus.dtype == torch.int64
                else ze_direct_bonus.to(torch.int64)
            )
            new_seq_lens = prefix_lens + accept_lens.to(prefix_lens.dtype)
        else:
            # Single-launch fused Triton extraction (replaces 13 eager CUDA kernels
            # + 12 GPU allocations across accept extraction and draftkv prep).
            (
                out_tokens_2d,
                bonus_tokens,
                new_seq_lens,
                precomputed_safe_idx,
                precomputed_positions_2d,
            ) = self._extract_tree_accept_fast(
                predict=predict,
                accept_index=accept_index,
                accept_lens=accept_lens,
                prefix_lens=prefix_lens,
            )

        # Step 7: Race-free target KV compaction (skipped automatically on linear Tier A).
        if prof_evs is not None:
            prof_evs[5].record()
        if not is_linear_chain:
            self._ensure_kv_compactor().compact(
                out_cache_loc=verify_out_cache_loc,
                accept_index=accept_index,
                accept_lens=accept_lens,
                verify_width=V,
                is_linear_chain=False,
            )
        if prof_evs is not None:
            prof_evs[6].record()

        # Step 8: Stage pinned D2H right before on_publish (0 us extra GPU stall).
        self.stage_decode_before_publish(
            batch, out_tokens_2d, accept_lens, bonus_tokens, modes, match_lens
        )
        if on_publish is not None:
            on_publish(new_seq_lens)

        # Step 9: Gather accepted target aux hidden states & write to DFlash-2 draft KV!
        # For pure Stage-1 tree, max_tree_depth == 16 -> replays DFlashAuxGraphRunner!
        cached_ring = self._last_draft_ring_locs
        reuse_ring_locs = (
            cached_ring[2]
            if (
                not is_linear_chain
                and cached_ring is not None
                and cached_ring[0] == bs
                and cached_ring[1] == max_tree_depth
            )
            else None
        )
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
            precomputed_safe_idx=None if is_linear_chain else precomputed_safe_idx,
            precomputed_positions_2d=precomputed_positions_2d,
            precomputed_ring_locs=reuse_ring_locs,
        )
        logits_output.hidden_states = None

        if prof_evs is not None:
            prof_evs[7].record()
            wall_in_ms = (time.perf_counter() - t_enter) * 1e3
            self._prof_ring.append(
                (
                    modes[0] if modes else "unknown",
                    int(prefix_lens_cpu.tolist()[0]),
                    wall_round_ms,
                    wall_in_ms,
                    suf_ms,
                    bool(target_out.can_run_cuda_graph),
                    accept_lens[0].detach().clone(),
                    prof_evs,
                )
            )
            if len(self._prof_ring) >= self._prof_window:
                self._prof_flush()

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
