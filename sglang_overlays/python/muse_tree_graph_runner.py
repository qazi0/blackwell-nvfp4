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
import os
from typing import Callable, List, Optional, Tuple

import torch

from sglang.srt.layers.attention.flashinfer_backend import fast_prefill_plan
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode
from sglang.srt.model_executor.runner import decode_cuda_graph_runner as _dcgr_mod
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.srt.speculative.dflash_info import DFlashVerifyInput
from sglang.srt.speculative.eagle_info import EagleVerifyInput
from sglang.srt.speculative.muse_tree_extractor import pack_local_tree_mask_into
from sglang.srt.speculative.spec_info import SpecInputType

logger = logging.getLogger(__name__)


def _resolve_flashinfer_prefill_backend(attn, model_runner):
    """Unwrap HybridAttnBackend -> FlashInferAttnBackend and resolve sliding_window_size."""
    cur = attn
    while cur is not None and not isinstance(
        getattr(cur, "prefill_backend", None), str
    ):
        nxt = getattr(cur, "prefill_backend", None)
        if nxt is None or nxt is cur:
            break
        cur = nxt
    sw_size = getattr(model_runner, "sliding_window_size", None)
    if sw_size is None and cur is not None:
        upd = getattr(cur, "indices_updater_prefill", None)
        sw_size = getattr(upd, "sliding_window_size", None)
    return cur, sw_size


def install_primary_k16_sync_free_plan(
    primary_runner,
    *,
    get_prefix_lens_cpu: Callable[[], Optional[torch.Tensor]],
) -> int:
    """Install sync-free `fast_prefill_plan` hooks on the primary K=16
    DFlashVerifyInput CUDA-graph wrappers (SWA + Global) at 0 MB extra VRAM.
    """
    attn, sw_size = _resolve_flashinfer_prefill_backend(
        getattr(primary_runner, "attn_backend", None),
        getattr(primary_runner, "model_runner", None),
    )
    meta_map = getattr(attn, "prefill_cuda_graph_metadata", None)
    if not isinstance(meta_map, dict):
        return 0
    if getattr(attn, "prefill_backend", None) != "fa2":
        return 0
    K = int(getattr(primary_runner, "captured_req_width", 0))
    if K <= 0:
        return 0
    capture_bs = list(getattr(primary_runner, "capture_bs", []) or [])
    hooked = 0
    for bs in capture_bs:
        wrappers = meta_map.get((bs, K)) or meta_map.get(bs)
        if not wrappers:
            continue
        for idx, w in enumerate(wrappers):
            is_swa = (
                len(wrappers) == 2
                and idx == 0
                and sw_size is not None
                and int(sw_size) > 0
            )
            if _wrap_wrapper_sync_free_plan(
                w,
                bs=int(bs),
                verify_width=K,
                is_swa=is_swa,
                sliding_window_size=int(sw_size) if sw_size is not None else None,
                expect_custom_mask=False,
                get_prefix_lens_cpu=get_prefix_lens_cpu,
            ):
                hooked += 1
    return hooked


def _wrap_wrapper_sync_free_plan(
    wrapper,
    *,
    bs: int,
    verify_width: int,
    is_swa: bool,
    sliding_window_size: Optional[int],
    expect_custom_mask: bool,
    get_prefix_lens_cpu: Callable[[], Optional[torch.Tensor]],
    get_direct_mask_ctx: Optional[
        Callable[[], Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]
    ] = None,
) -> bool:
    """Install a sync-free `fast_prefill_plan` wrapper on a captured FlashInfer
    fa2 verify wrapper so SWA and Global layers skip blocking `.to("cpu")` D2H
    readbacks and pack directly from `[bs, V, V]` local_mask when available.
    """
    if not getattr(wrapper, "is_cuda_graph_enabled", False):
        return False
    if getattr(wrapper, "_backend", None) != "fa2":
        return False
    if getattr(wrapper, "_cached_module", None) is None:
        return False
    if expect_custom_mask and (
        getattr(wrapper, "_custom_mask_buf", None) is None
        or getattr(wrapper, "_mask_indptr_buf", None) is None
    ):
        return False

    orig_begin_forward = wrapper.begin_forward
    # Avoid double-wrapping if already hooked.
    if getattr(orig_begin_forward, "_muse_sync_free", False):
        return True

    qo_indptr_host = torch.arange(
        0,
        (bs + 1) * verify_width,
        step=verify_width,
        dtype=torch.int32,
        device="cpu",
    )
    kv_indptr_host = torch.zeros(bs + 1, dtype=torch.int32, device="cpu")
    kv_lens_host_buf = torch.zeros(bs, dtype=torch.int32, device="cpu")
    packed_indptr_host = (
        torch.zeros(bs + 1, dtype=torch.int32, device="cpu", pin_memory=True)
        if expect_custom_mask
        else None
    )
    eff_window = (
        int(sliding_window_size)
        if (is_swa and sliding_window_size is not None and sliding_window_size > 0)
        else -1
    )

    def _muse_sync_free_begin_forward(*args, **kwargs):
        p_cpu = get_prefix_lens_cpu()
        if p_cpu is None or int(p_cpu.numel()) != bs:
            return orig_begin_forward(*args, **kwargs)
        # Skip fast path if caller already passed host metadata (e.g. upstream fast_prefill_plan).
        if "qo_indptr_host" in kwargs:
            return orig_begin_forward(*args, **kwargs)
        if expect_custom_mask and kwargs.get("custom_mask", None) is None:
            return orig_begin_forward(*args, **kwargs)

        p_i32 = (
            p_cpu
            if (p_cpu.dtype == torch.int32 and p_cpu.device.type == "cpu")
            else p_cpu.to(dtype=torch.int32, device="cpu")
        )
        if eff_window > 0:
            torch.clamp(p_i32, max=eff_window, out=kv_lens_host_buf)
            kv_lens_host_buf.add_(verify_width)
        else:
            kv_lens_host_buf.copy_(p_i32)
            kv_lens_host_buf.add_(verify_width)

        torch.cumsum(kv_lens_host_buf, dim=0, out=kv_indptr_host[1:])
        max_kv_len = int(kv_lens_host_buf.max().item())

        direct_ctx = (
            get_direct_mask_ctx()
            if (expect_custom_mask and get_direct_mask_ctx is not None)
            else None
        )
        if expect_custom_mask:
            packed_lengths = (kv_lens_host_buf * verify_width + 7) // 8
            torch.cumsum(packed_lengths, dim=0, out=packed_indptr_host[1:])
            packed_total = int(packed_indptr_host[-1].item())
            if packed_total + 8 > int(wrapper._custom_mask_buf.numel()):
                return orig_begin_forward(*args, **kwargs)

        call_kwargs = dict(kwargs)
        call_kwargs["qo_indptr_host"] = qo_indptr_host
        call_kwargs["kv_indptr_host"] = kv_indptr_host
        call_kwargs["kv_lens_host"] = kv_lens_host_buf
        call_kwargs["max_q_len"] = verify_width
        call_kwargs["max_kv_len"] = max_kv_len
        if expect_custom_mask:
            if direct_ctx is not None:
                local_mask, positions_2d, prefix_lens_gpu = direct_ctx
                wrapper._mask_indptr_buf.copy_(packed_indptr_host, non_blocking=True)
                pack_local_tree_mask_into(
                    local_mask=local_mask,
                    positions_2d=positions_2d,
                    prefix_lens_gpu=prefix_lens_gpu,
                    kv_indptr=args[1],
                    packed_indptr=wrapper._mask_indptr_buf,
                    output=wrapper._custom_mask_buf,
                    batch_size=bs,
                    verify_width=verify_width,
                    max_kv_len=max_kv_len,
                    window_size=eff_window,
                )
                # Mask buffer and indptr are already packed on GPU; skip fast_prefill_plan's
                # flat-bool pack_verify_mask_into pass while refreshing all other plan buffers.
                call_kwargs["custom_mask"] = None
            else:
                call_kwargs["uniform_verify_width"] = verify_width
        return fast_prefill_plan(wrapper, *args, **call_kwargs)

    _muse_sync_free_begin_forward._muse_sync_free = True
    wrapper.begin_forward = _muse_sync_free_begin_forward
    return True


class MuseDirectMaskVerifyInput(EagleVerifyInput):
    """EagleVerifyInput subclass that bypasses flat-bool custom_mask expansion and
    WindowRead.tree_mask (18 PyTorch ops) when MuseTreeDecodeCudaGraphRunner packs
    directly from `[bs, V, V]` local_mask into FlashInfer's uint8 custom_mask_buf.

    Falls back automatically to full flat-bool mask expansion if called outside a
    direct-mask CUDA graph replay.
    """

    def attach_direct_mask(
        self,
        *,
        runner: "MuseTreeDecodeCudaGraphRunner",
        builder,
        prefix_lens_gpu: torch.Tensor,
        prefix_lens_cpu: List[int],
    ) -> None:
        self._muse_runner = runner
        self._muse_builder = builder
        self._muse_prefix_lens_gpu = prefix_lens_gpu
        self._muse_prefix_lens_cpu = prefix_lens_cpu

    def generate_attn_arg_prefill(
        self,
        *,
        req_pool_indices: torch.Tensor,
        paged_kernel_lens: torch.Tensor,
        paged_kernel_lens_sum: int,
        runner_ids,
        plan,
        kind: IdSpaceKind = IdSpaceKind.FULL,
        window=None,
    ):
        runner = getattr(self, "_muse_runner", None)
        if runner is None or not runner.is_direct_replay_active:
            builder = getattr(self, "_muse_builder", None)
            if builder is not None and self.custom_mask is not None and self.custom_mask.numel() == 1:
                self.custom_mask = builder.expand_custom_mask(
                    bs=int(req_pool_indices.numel()),
                    prefix_lens=self._muse_prefix_lens_gpu,
                    prefix_lens_cpu=self._muse_prefix_lens_cpu,
                )
            return super().generate_attn_arg_prefill(
                req_pool_indices=req_pool_indices,
                paged_kernel_lens=paged_kernel_lens,
                paged_kernel_lens_sum=paged_kernel_lens_sum,
                runner_ids=runner_ids,
                plan=plan,
                kind=kind,
                window=window,
            )

        device = req_pool_indices.device
        batch_size = int(req_pool_indices.numel())
        qo_indptr, cum_kv_seq_len = runner.get_direct_indptr_bufs(
            batch_size, is_swa=(window is not None)
        )
        widened_lens = paged_kernel_lens + self.draft_token_num
        torch.cumsum(widened_lens, dim=0, dtype=torch.int32, out=cum_kv_seq_len[1:])

        total_tokens = paged_kernel_lens_sum + self.draft_token_num * batch_size
        kv_indices = torch.empty(total_tokens, dtype=torch.int32, device=device)
        runner_ids.pack_read_stream(
            plan,
            req_pool_indices=req_pool_indices,
            seq_lens=widened_lens,
            indptr=cum_kv_seq_len,
            out=kv_indices,
            kind=kind,
            kv_start_idx=None if window is None else window.start,
            num_token_blocks=None,
            kv_lens_sum=paged_kernel_lens_sum,
        )
        return kv_indices, cum_kv_seq_len, qo_indptr, self.custom_mask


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
        self._replay_prefix_lens_cpu: Optional[torch.Tensor] = None
        self._replay_direct_mask_ctx: Optional[
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ] = None
        self._sync_free_wrappers_hooked: int = 0
        self._sync_free_bs_set: set[int] = set()
        self._direct_qo_indptr_bufs: dict[int, torch.Tensor] = {}
        self._direct_kv_indptr_bufs: dict[Tuple[int, bool], torch.Tensor] = {}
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

        if os.environ.get("MUSE_TURBO_FAST_VERIFY_PLAN", "1") == "1":
            self._install_sync_free_verify_plan()

        logger.info(
            "MuseTreeDecodeCudaGraphRunner captured: bs=%s, verify_width=%d, sync_free_wrappers=%d",
            self.capture_bs,
            self.captured_req_width,
            self._sync_free_wrappers_hooked,
        )

    def set_replay_prefix_lens_cpu(
        self,
        prefix_lens_cpu: Optional[torch.Tensor],
        direct_mask_ctx: Optional[
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ] = None,
    ) -> None:
        self._replay_prefix_lens_cpu = prefix_lens_cpu
        self._replay_direct_mask_ctx = direct_mask_ctx

    @property
    def is_direct_replay_active(self) -> bool:
        return (
            self._replay_prefix_lens_cpu is not None
            and self._replay_direct_mask_ctx is not None
        )

    def supports_direct_mask(self, bs: int) -> bool:
        return int(bs) in self._sync_free_bs_set

    def get_direct_indptr_bufs(
        self, bs: int, *, is_swa: bool
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        qo = self._direct_qo_indptr_bufs.get(bs)
        if qo is None:
            V = self.captured_req_width
            qo = torch.arange(
                0, (bs + 1) * V, step=V, dtype=torch.int32, device=self.device
            )
            self._direct_qo_indptr_bufs[bs] = qo
        key = (bs, bool(is_swa))
        kv = self._direct_kv_indptr_bufs.get(key)
        if kv is None:
            kv = torch.zeros((bs + 1,), dtype=torch.int32, device=self.device)
            self._direct_kv_indptr_bufs[key] = kv
        return qo, kv

    def _install_sync_free_verify_plan(self) -> None:
        attn, sw_size = _resolve_flashinfer_prefill_backend(
            self.attn_backend, self.model_runner
        )
        meta_map = getattr(attn, "prefill_cuda_graph_metadata", None)
        if not isinstance(meta_map, dict):
            return
        if getattr(attn, "prefill_backend", None) != "fa2":
            return
        V = self.captured_req_width
        hooked = 0
        for bs in self.capture_bs:
            wrappers = meta_map.get((bs, V, True)) or meta_map.get((bs, True))
            if not wrappers:
                continue
            bs_hooked = 0
            for idx, w in enumerate(wrappers):
                is_swa = (
                    len(wrappers) == 2
                    and idx == 0
                    and sw_size is not None
                    and int(sw_size) > 0
                )
                if _wrap_wrapper_sync_free_plan(
                    w,
                    bs=bs,
                    verify_width=V,
                    is_swa=is_swa,
                    sliding_window_size=int(sw_size) if sw_size is not None else None,
                    expect_custom_mask=True,
                    get_prefix_lens_cpu=lambda: self._replay_prefix_lens_cpu,
                    get_direct_mask_ctx=lambda: self._replay_direct_mask_ctx,
                ):
                    hooked += 1
                    bs_hooked += 1
            if bs_hooked == len(wrappers):
                self._sync_free_bs_set.add(int(bs))
        self._sync_free_wrappers_hooked = hooked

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
        self._replay_prefix_lens_cpu: Optional[torch.Tensor] = None
        self._sync_free_wrappers_hooked: int = 0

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

        if os.environ.get("MUSE_TURBO_FAST_VERIFY_PLAN", "1") == "1":
            self._install_sync_free_verify_plan()

        logger.info(
            "MuseLinearStage0CudaGraphRunner captured: bs=%s, verify_k=%d, sync_free_wrappers=%d",
            self.capture_bs,
            self.captured_req_width,
            self._sync_free_wrappers_hooked,
        )

    def set_replay_prefix_lens_cpu(
        self, prefix_lens_cpu: Optional[torch.Tensor]
    ) -> None:
        self._replay_prefix_lens_cpu = prefix_lens_cpu

    def _install_sync_free_verify_plan(self) -> None:
        attn, sw_size = _resolve_flashinfer_prefill_backend(
            self.attn_backend, self.model_runner
        )
        meta_map = getattr(attn, "prefill_cuda_graph_metadata", None)
        if not isinstance(meta_map, dict):
            return
        if getattr(attn, "prefill_backend", None) != "fa2":
            return
        K = self.captured_req_width
        hooked = 0
        for bs in self.capture_bs:
            wrappers = meta_map.get((bs, K))
            if not wrappers:
                continue
            for idx, w in enumerate(wrappers):
                is_swa = (
                    len(wrappers) == 2
                    and idx == 0
                    and sw_size is not None
                    and int(sw_size) > 0
                )
                if _wrap_wrapper_sync_free_plan(
                    w,
                    bs=bs,
                    verify_width=K,
                    is_swa=is_swa,
                    sliding_window_size=int(sw_size) if sw_size is not None else None,
                    expect_custom_mask=False,
                    get_prefix_lens_cpu=lambda: self._replay_prefix_lens_cpu,
                ):
                    hooked += 1
        self._sync_free_wrappers_hooked = hooked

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
