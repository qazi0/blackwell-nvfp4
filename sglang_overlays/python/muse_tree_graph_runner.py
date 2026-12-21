"""Secondary bs=1..2 V=64 EagleVerifyInput CUDA graph runner for Muse-Glimmer-1.5.

Captures a unified V=64 target-verify CUDA graph (with FlashInfer `custom_mask` enabled
for both global and SWA-2048 layers) exclusively for `bs in [1, 2]`, while leaving the
primary `DecodeCudaGraphRunner` (`K=16`, `custom_mask=None`) completely untouched for
`bs >= 3` multi-user batches.

One captured graph serves all three `bs <= 2` execution modes with zero graph switching:
  1. Stage-1 Pure DFlash-2 CandidateSelector tree (V=64, max_depth=16)
  2. Tier B Hybrid Branch-0 suffix graft + DFlash-2 tree (V=64, max_depth <= 25)
  3. Tier A Stage-0 pure causal suffix verify (V=64, custom_mask=tril(64,64), 0 ms draft)
"""

from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import torch

from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode
from sglang.srt.model_executor.runner import decode_cuda_graph_runner as _dcgr_mod
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.srt.speculative.dflash_info import DFlashVerifyInput
from sglang.srt.speculative.eagle_info import EagleVerifyInput
from sglang.srt.speculative.spec_info import SpecInputType

logger = logging.getLogger(__name__)


class _NoResetAttnBackendProxy:
    """Forwards everything to the target attention backend except `init_cuda_graph_state`,
    preserving the primary K=16 DecodeCudaGraphRunner's captured wrappers and buffers."""

    def __init__(self, backend):
        self._backend = backend

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int, *args, **kwargs):
        # Primary K=16 runner already initialized shared CUDA graph buffers with
        # max_bs >= 2 and max_num_tokens >= 2 * 64. Keep them intact.
        return None

    def __getattr__(self, name: str):
        return getattr(self._backend, name)


class MuseTreeDecodeCudaGraphRunner(DecodeCudaGraphRunner):
    """Captures bs in [1, 2] TARGET_VERIFY graphs with EagleVerifyInput (V=64, custom_mask)."""

    def __init__(
        self,
        model_runner,
        *,
        verify_width: int = 64,
        capture_bs: Optional[List[int]] = None,
    ) -> None:
        self._muse_verify_width = int(verify_width)
        req_bs = [1, 2] if capture_bs is None else [int(b) for b in capture_bs]
        max_avail = int(
            getattr(getattr(model_runner, "decode_cuda_graph_runner", None), "max_bs", 2)
        )
        self._muse_capture_bs = [b for b in req_bs if 1 <= b <= max(1, max_avail)]
        if not self._muse_capture_bs:
            self._muse_capture_bs = [1]

        self._tree_custom_mask_capture: Optional[torch.Tensor] = None
        real_attn = model_runner.attn_backend
        proxy_attn = _NoResetAttnBackendProxy(real_attn)

        orig_get_bs = _dcgr_mod.get_batch_sizes_to_capture

        def _muse_get_bs(
            mr,
            captured_req_width: int = 1,
            *,
            gathered_buffer_required=None,
        ) -> Tuple[List[int], List[int]]:
            return list(self._muse_capture_bs), []

        _dcgr_mod.get_batch_sizes_to_capture = _muse_get_bs
        try:
            super().__init__(
                model_runner,
                attn_backend=proxy_attn,
                speculative_num_steps=self._muse_verify_width - 1,
                speculative_num_draft_tokens=self._muse_verify_width,
                record_nolora_graph=False,
            )
        finally:
            _dcgr_mod.get_batch_sizes_to_capture = orig_get_bs
            # Restore direct reference to the real attention backend for fast replay.
            self.attn_backend = real_attn

        logger.info(
            "MuseTreeDecodeCudaGraphRunner captured: bs=%s, verify_width=%d",
            self.capture_bs,
            self.captured_req_width,
        )

    def get_spec_info(self, num_tokens: int, ragged_verify_layout=None):
        V = self.captured_req_width
        bs = max(1, num_tokens // V)
        # During capture, seq_lens are filled with self.seq_len_fill_value (1), so
        # each request's mask has (seq_len_fill_value + V) * V booleans.
        mask_numel = bs * (self.seq_len_fill_value + V) * V
        if (
            self._tree_custom_mask_capture is None
            or self._tree_custom_mask_capture.numel() < mask_numel
        ):
            self._tree_custom_mask_capture = torch.full(
                (mask_numel,), True, dtype=torch.bool, device=self.device
            )
        return EagleVerifyInput(
            draft_token=None,
            custom_mask=self._tree_custom_mask_capture[:mask_numel],
            positions=None,
            retrieve_index=None,
            retrieve_next_token=None,
            retrieve_next_sibling=None,
            retrieve_cum_len=None,
            spec_steps=self.speculative_num_steps,
            topk=-1,
            draft_token_num=V,
            capture_hidden_mode=CaptureHiddenMode.FULL,
            seq_lens_sum=None,
            seq_lens_cpu=None,
        )

    def can_run_graph(self, forward_batch: ForwardBatch) -> bool:
        spec_info = forward_batch.spec_info
        if spec_info is None:
            return False
        if spec_info.spec_input_type != SpecInputType.EAGLE_VERIFY:
            return False
        if getattr(spec_info, "custom_mask", None) is None:
            return False
        if int(spec_info.draft_token_num) != self.captured_req_width:
            return False
        if forward_batch.batch_size not in self.capture_bs:
            return False
        return super().can_run_graph(forward_batch)


class MuseLinearStage0CudaGraphRunner(DecodeCudaGraphRunner):
    """Captures bs=1 causal TARGET_VERIFY CUDA graphs for Stage-0 K in (64, 128).

    Uses DFlashVerifyInput with `custom_mask=None` so FlashInfer dispatches its
    native causal prefill path with dedicated `(bs, K)` wrapper metadata, avoiding
    any CTA Q-tile collision with the primary `K=16` graph runner.
    """

    def __init__(
        self,
        model_runner,
        *,
        verify_k: int = 64,
        capture_bs: Optional[List[int]] = None,
    ) -> None:
        self._muse_verify_k = int(verify_k)
        if self._muse_verify_k not in (64, 128):
            raise ValueError(
                f"MuseLinearStage0CudaGraphRunner supports verify_k in (64, 128), got {self._muse_verify_k}"
            )
        req_bs = [1] if capture_bs is None else [int(b) for b in capture_bs]
        primary = getattr(model_runner, "decode_cuda_graph_runner", None)
        max_avail_bs = int(getattr(primary, "max_bs", 1))
        max_avail_tokens = int(getattr(primary, "max_num_token", 0))
        filtered_bs = [
            b
            for b in req_bs
            if 1 <= b <= max(1, max_avail_bs)
            and (max_avail_tokens <= 0 or b * self._muse_verify_k <= max_avail_tokens)
        ]
        if not filtered_bs:
            raise RuntimeError(
                f"Primary runner max_num_token={max_avail_tokens} cannot fit "
                f"MuseLinearStage0CudaGraphRunner verify_k={self._muse_verify_k}"
            )
        self._muse_capture_bs = filtered_bs

        real_attn = model_runner.attn_backend
        proxy_attn = _NoResetAttnBackendProxy(real_attn)
        orig_get_bs = _dcgr_mod.get_batch_sizes_to_capture

        def _muse_get_bs(
            mr,
            captured_req_width: int = 1,
            *,
            gathered_buffer_required=None,
        ) -> Tuple[List[int], List[int]]:
            return list(self._muse_capture_bs), []

        _dcgr_mod.get_batch_sizes_to_capture = _muse_get_bs
        try:
            super().__init__(
                model_runner,
                attn_backend=proxy_attn,
                speculative_num_steps=self._muse_verify_k - 1,
                speculative_num_draft_tokens=self._muse_verify_k,
                record_nolora_graph=False,
            )
        finally:
            _dcgr_mod.get_batch_sizes_to_capture = orig_get_bs
            self.attn_backend = real_attn

        logger.info(
            "MuseLinearStage0CudaGraphRunner captured: bs=%s, verify_k=%d",
            self.capture_bs,
            self.captured_req_width,
        )

    def get_spec_info(self, num_tokens: int, ragged_verify_layout=None):
        return DFlashVerifyInput(
            draft_token=None,
            positions=None,
            draft_token_num=self.captured_req_width,
            custom_mask=None,
            capture_hidden_mode=CaptureHiddenMode.FULL,
        )

    def can_run_graph(self, forward_batch: ForwardBatch) -> bool:
        spec_info = forward_batch.spec_info
        if spec_info is None:
            return False
        if spec_info.spec_input_type != SpecInputType.DFLASH_VERIFY:
            return False
        if getattr(spec_info, "custom_mask", None) is not None:
            return False
        if int(spec_info.draft_token_num) != self.captured_req_width:
            return False
        if forward_batch.batch_size not in self.capture_bs:
            return False
        return super().can_run_graph(forward_batch)
