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

try:
    from blackwell_nvfp4.ops.step_controller import (
        fused_verify_plan_prepare_out as _bw_fused_verify_plan_prepare_out,
    )
except Exception:  # pragma: no cover - standalone overlay fallback
    _bw_fused_verify_plan_prepare_out = None

logger = logging.getLogger(__name__)

# FlashInferAttnBackend shares self.cuda_graph_qo_indptr[i] across K=16, V=64,
# and Stage-0 K=64/128 runners. Track (verify_width, bs) per qo_buf data_ptr so
# steady-state replays do 0 copies while mode switches refresh qo_buf cleanly.
_LAST_QO_INDPTR_STATE: dict[int, Tuple[int, int]] = {}


def _fast_prefill_plan_zero_copy(
    wrapper,
    qo_indptr: torch.Tensor,
    paged_kv_indptr: torch.Tensor,
    paged_kv_indices: torch.Tensor,
    paged_kv_last_page_len: torch.Tensor,
    num_qo_heads: int,
    num_kv_heads: int,
    head_dim_qk: int,
    page_size: int,
    head_dim_vo: Optional[int] = None,
    custom_mask: Optional[torch.Tensor] = None,
    causal: bool = False,
    window_left: int = -1,
    q_data_type="float16",
    kv_data_type=None,
    o_data_type=None,
    non_blocking: bool = True,
    fixed_split_size: Optional[int] = None,
    prefix_len_ptr: Optional[torch.Tensor] = None,
    token_pos_in_items_ptr: Optional[torch.Tensor] = None,
    token_pos_in_items_len: int = 0,
    max_item_len_ptr: Optional[torch.Tensor] = None,
    *,
    qo_indptr_host: torch.Tensor,
    kv_indptr_host: torch.Tensor,
    kv_lens_host: torch.Tensor,
    max_q_len: int,
    max_kv_len: int,
    total_num_rows: int,
    uniform_q_len: int = 0,
    skip_last_page_copy: bool = False,
) -> None:
    """Zero-copy fast_prefill_plan skipping D2D self-copies when direct-packed in place."""
    if head_dim_vo is None:
        head_dim_vo = head_dim_qk
    batch_size = int(paged_kv_last_page_len.shape[0])

    wrapper._qo_indptr_last = total_num_rows
    wrapper._max_q_len = max_q_len
    wrapper._max_kv_len = max_kv_len
    wrapper._window_left = window_left

    if wrapper._max_total_num_rows is None:
        wrapper._max_total_num_rows = total_num_rows

    wrapper._batch_size = batch_size
    wrapper._num_qo_heads = num_qo_heads
    wrapper._num_kv_heads = num_kv_heads
    wrapper._prefix_len_ptr = prefix_len_ptr
    wrapper._token_pos_in_items_ptr = token_pos_in_items_ptr
    wrapper._token_pos_in_items_len = token_pos_in_items_len
    wrapper._max_item_len_ptr = max_item_len_ptr

    if qo_indptr.data_ptr() != wrapper._qo_indptr_buf.data_ptr():
        wrapper._qo_indptr_buf.copy_(qo_indptr, non_blocking=non_blocking)
    if paged_kv_indptr.data_ptr() != wrapper._paged_kv_indptr_buf.data_ptr():
        wrapper._paged_kv_indptr_buf.copy_(paged_kv_indptr, non_blocking=non_blocking)
    if (
        not skip_last_page_copy
        and paged_kv_last_page_len.data_ptr()
        != wrapper._paged_kv_last_page_len_buf.data_ptr()
    ):
        wrapper._paged_kv_last_page_len_buf.copy_(
            paged_kv_last_page_len, non_blocking=non_blocking
        )
    if paged_kv_indices.data_ptr() != wrapper._paged_kv_indices_buf.data_ptr():
        wrapper._paged_kv_indices_buf[: len(paged_kv_indices)].copy_(
            paged_kv_indices,
            non_blocking=(paged_kv_indices.device == wrapper.device) and non_blocking,
        )

    wrapper._cached_q_data_type = q_data_type
    wrapper._cached_kv_data_type = (
        kv_data_type if kv_data_type is not None else q_data_type
    )
    wrapper._cached_o_data_type = o_data_type
    wrapper._block_tables = None
    wrapper._eagle_verify_fp8kv_sm90_state = None

    wrapper._plan_info = wrapper._cached_module.plan(
        wrapper._float_workspace_buffer,
        wrapper._int_workspace_buffer,
        wrapper._pin_memory_int_workspace_buffer,
        qo_indptr_host,
        kv_indptr_host,
        kv_lens_host,
        wrapper._max_total_num_rows or total_num_rows,
        batch_size,
        num_qo_heads,
        num_kv_heads,
        page_size,
        wrapper.is_cuda_graph_enabled,
        head_dim_qk,
        head_dim_vo,
        causal,
        window_left,
        fixed_split_size if fixed_split_size is not None else -1,
        False,  # disable_split_kv
        0,  # num_colocated_ctas
        uniform_q_len,
        False,  # fixed_uniform_q_len
    )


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

    use_pin_cpu = bool(torch.cuda.is_available())
    qo_indptr_host = torch.empty(
        bs + 1, dtype=torch.int32, device="cpu", pin_memory=use_pin_cpu
    )
    torch.arange(
        0,
        (bs + 1) * verify_width,
        step=verify_width,
        dtype=torch.int32,
        out=qo_indptr_host,
    )
    kv_indptr_host = torch.zeros(
        bs + 1, dtype=torch.int32, device="cpu", pin_memory=use_pin_cpu
    )
    kv_lens_host_buf = torch.zeros(
        bs, dtype=torch.int32, device="cpu", pin_memory=use_pin_cpu
    )
    packed_indptr_host = (
        torch.zeros(bs + 1, dtype=torch.int32, device="cpu", pin_memory=use_pin_cpu)
        if expect_custom_mask
        else None
    )
    eff_window = (
        int(sliding_window_size)
        if (is_swa and sliding_window_size is not None and sliding_window_size > 0)
        else -1
    )
    total_q_rows = int(bs) * int(verify_width)
    # Pre-seed constant qo_indptr_buf and page_size=1 last_page_len_buf once so
    # direct-mask replay skips constant D2D/H2D buffer copies every round.
    qo_buf = getattr(wrapper, "_qo_indptr_buf", None)
    qo_buf_ptr = (
        int(qo_buf.data_ptr())
        if (
            isinstance(qo_buf, torch.Tensor)
            and int(qo_buf.numel()) == bs + 1
            and qo_buf.dtype == torch.int32
        )
        else 0
    )
    if qo_buf_ptr != 0:
        qo_buf.copy_(qo_indptr_host, non_blocking=True)
        _LAST_QO_INDPTR_STATE[qo_buf_ptr] = (int(verify_width), int(bs))
    last_page_buf = getattr(wrapper, "_paged_kv_last_page_len_buf", None)
    last_page_preseeded = False
    if (
        isinstance(last_page_buf, torch.Tensor)
        and int(last_page_buf.numel()) == bs
        and last_page_buf.dtype == torch.int32
    ):
        last_page_buf.fill_(1)
        last_page_preseeded = True

    def _muse_sync_free_begin_forward(*args, **kwargs):
        p_cpu = get_prefix_lens_cpu()
        if p_cpu is None or int(p_cpu.numel()) != bs:
            return orig_begin_forward(*args, **kwargs)
        # Skip fast path if caller already passed host metadata (e.g. upstream fast_prefill_plan).
        if "qo_indptr_host" in kwargs:
            return orig_begin_forward(*args, **kwargs)
        if expect_custom_mask and kwargs.get("custom_mask", None) is None:
            return orig_begin_forward(*args, **kwargs)

        if _bw_fused_verify_plan_prepare_out is not None:
            max_kv_len, _total_kv, packed_total = _bw_fused_verify_plan_prepare_out(
                p_cpu,
                bs,
                verify_width,
                eff_window,
                kv_lens_out=kv_lens_host_buf,
                kv_indptr_out=kv_indptr_host,
                packed_indptr_out=packed_indptr_host,
            )
            if expect_custom_mask and packed_total + 8 > int(
                wrapper._custom_mask_buf.numel()
            ):
                return orig_begin_forward(*args, **kwargs)
        else:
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

            if expect_custom_mask:
                packed_lengths = (kv_lens_host_buf * verify_width + 7) // 8
                torch.cumsum(packed_lengths, dim=0, out=packed_indptr_host[1:])
                packed_total = int(packed_indptr_host[-1].item())
                if packed_total + 8 > int(wrapper._custom_mask_buf.numel()):
                    return orig_begin_forward(*args, **kwargs)

        direct_ctx = (
            get_direct_mask_ctx()
            if (expect_custom_mask and get_direct_mask_ctx is not None)
            else None
        )
        if expect_custom_mask and direct_ctx is not None:
            if qo_buf_ptr != 0:
                prev_qo = _LAST_QO_INDPTR_STATE.get(qo_buf_ptr)
                if prev_qo is None or prev_qo[0] != verify_width or prev_qo[1] < bs:
                    qo_buf.copy_(qo_indptr_host, non_blocking=True)
                    _LAST_QO_INDPTR_STATE[qo_buf_ptr] = (int(verify_width), int(bs))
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
            call_kwargs = kwargs.copy()
            call_kwargs["custom_mask"] = None
            page_sz = int(args[7]) if len(args) > 7 else int(kwargs.get("page_size", 1))
            return _fast_prefill_plan_zero_copy(
                wrapper,
                *args,
                qo_indptr_host=qo_indptr_host,
                kv_indptr_host=kv_indptr_host,
                kv_lens_host=kv_lens_host_buf,
                max_q_len=verify_width,
                max_kv_len=max_kv_len,
                total_num_rows=total_q_rows,
                skip_last_page_copy=(last_page_preseeded and page_sz == 1),
                **call_kwargs,
            )

        if not expect_custom_mask:
            if qo_buf_ptr != 0:
                _LAST_QO_INDPTR_STATE[qo_buf_ptr] = (int(verify_width), int(bs))
            page_sz = int(args[7]) if len(args) > 7 else int(kwargs.get("page_size", 1))
            return _fast_prefill_plan_zero_copy(
                wrapper,
                *args,
                qo_indptr_host=qo_indptr_host,
                kv_indptr_host=kv_indptr_host,
                kv_lens_host=kv_lens_host_buf,
                max_q_len=verify_width,
                max_kv_len=max_kv_len,
                total_num_rows=total_q_rows,
                skip_last_page_copy=(last_page_preseeded and page_sz == 1),
                **kwargs,
            )

        if qo_buf_ptr != 0:
            _LAST_QO_INDPTR_STATE[qo_buf_ptr] = (int(verify_width), int(bs))

        call_kwargs = dict(kwargs)
        call_kwargs["qo_indptr_host"] = qo_indptr_host
        call_kwargs["kv_indptr_host"] = kv_indptr_host
        call_kwargs["kv_lens_host"] = kv_lens_host_buf
        call_kwargs["max_q_len"] = verify_width
        call_kwargs["max_kv_len"] = max_kv_len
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
        prefix_lens_cpu,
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
                p_cpu = self._muse_prefix_lens_cpu
                p_cpu_list = (
                    p_cpu.tolist() if isinstance(p_cpu, torch.Tensor) else p_cpu
                )
                self.custom_mask = builder.expand_custom_mask(
                    bs=int(req_pool_indices.numel()),
                    prefix_lens=self._muse_prefix_lens_gpu,
                    prefix_lens_cpu=p_cpu_list,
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

        batch_size = int(req_pool_indices.numel())
        is_swa = window is not None
        total_tokens = paged_kernel_lens_sum + self.draft_token_num * batch_size
        qo_indptr, cum_kv_seq_len, widened_lens, kv_indices = (
            runner.get_direct_target_bufs(
                batch_size,
                total_tokens,
                is_swa=is_swa,
                lens_dtype=paged_kernel_lens.dtype,
            )
        )
        if batch_size == 1 and paged_kernel_lens.dtype == torch.int32:
            # For bs=1 int32 lengths, cum_kv_seq_len[1:] IS widened_lens; skip
            # the separate widened_lens write and CUB DeviceScan cumsum kernel.
            torch.add(paged_kernel_lens, self.draft_token_num, out=cum_kv_seq_len[1:])
            pack_seq_lens = cum_kv_seq_len[1:]
        elif batch_size == 1:
            torch.add(paged_kernel_lens, self.draft_token_num, out=widened_lens)
            cum_kv_seq_len[1:].copy_(widened_lens)
            pack_seq_lens = widened_lens
        else:
            torch.add(paged_kernel_lens, self.draft_token_num, out=widened_lens)
            torch.cumsum(widened_lens, dim=0, dtype=torch.int32, out=cum_kv_seq_len[1:])
            pack_seq_lens = widened_lens

        runner_ids.pack_read_stream(
            plan,
            req_pool_indices=req_pool_indices,
            seq_lens=pack_seq_lens,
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
        self._direct_widened_lens_bufs: dict[Tuple[int, bool, torch.dtype], torch.Tensor] = {}
        self._direct_kv_indices_bufs: dict[Tuple[int, bool], torch.Tensor] = {}
        self._direct_wrappers: dict[Tuple[int, bool], object] = {}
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

    def replay_prepare(self, forward_batch: ForwardBatch, *args, **kwargs):
        # Guarantee host-known seq_lens_cpu is present during replay_prepare so
        # FlashInfer update_sliding_window never falls back to blocking .sum().item().
        if (
            getattr(forward_batch, "seq_lens_cpu", None) is None
            and self._replay_prefix_lens_cpu is not None
        ):
            forward_batch.seq_lens_cpu = self._replay_prefix_lens_cpu
        return super().replay_prepare(forward_batch, *args, **kwargs)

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

    def get_direct_target_bufs(
        self,
        bs: int,
        total_tokens: int,
        *,
        is_swa: bool,
        lens_dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return zero-alloc `(qo_indptr, kv_indptr, widened_lens, kv_indices)` directly
        aliasing the captured FlashInfer wrapper buffers when capacity fits, eliminating
        per-step GPU allocations and redundant D2D buffer copies."""
        key = (int(bs), bool(is_swa))
        w_key = (int(bs), bool(is_swa), lens_dtype)
        widened_lens = self._direct_widened_lens_bufs.get(w_key)
        if widened_lens is None:
            widened_lens = torch.empty((bs,), dtype=lens_dtype, device=self.device)
            self._direct_widened_lens_bufs[w_key] = widened_lens

        wrapper = self._direct_wrappers.get(key)
        if wrapper is not None:
            qo_buf = getattr(wrapper, "_qo_indptr_buf", None)
            kv_ind_buf = getattr(wrapper, "_paged_kv_indptr_buf", None)
            kv_idx_buf = getattr(wrapper, "_paged_kv_indices_buf", None)
            if (
                isinstance(qo_buf, torch.Tensor)
                and isinstance(kv_ind_buf, torch.Tensor)
                and isinstance(kv_idx_buf, torch.Tensor)
                and int(qo_buf.numel()) == bs + 1
                and int(kv_ind_buf.numel()) == bs + 1
                and int(kv_idx_buf.numel()) >= int(total_tokens)
            ):
                return qo_buf, kv_ind_buf, widened_lens, kv_idx_buf[:total_tokens]

        qo, kv_ind = self.get_direct_indptr_bufs(bs, is_swa=is_swa)
        kv_idx = self._direct_kv_indices_bufs.get(key)
        if kv_idx is None or int(kv_idx.numel()) < int(total_tokens):
            cap = max(int(total_tokens), 4096 if is_swa else 16384)
            kv_idx = torch.empty((cap,), dtype=torch.int32, device=self.device)
            self._direct_kv_indices_bufs[key] = kv_idx
        return qo, kv_ind, widened_lens, kv_idx[:total_tokens]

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
                    self._direct_wrappers[(int(bs), bool(is_swa))] = w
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

    def replay_prepare(self, forward_batch: ForwardBatch, *args, **kwargs):
        if (
            getattr(forward_batch, "seq_lens_cpu", None) is None
            and self._replay_prefix_lens_cpu is not None
        ):
            forward_batch.seq_lens_cpu = self._replay_prefix_lens_cpu
        return super().replay_prepare(forward_batch, *args, **kwargs)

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
