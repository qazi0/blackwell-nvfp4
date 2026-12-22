"""Race-free single-launch target KV cache compaction for tree speculative decoding.

In BFS/topological speculative trees, accepting a non-first sibling can alias physical
KV slot L_k in both `src` and `tgt` (e.g. accept_index=[0, 2, 7] copies L_2 -> L_1 and
L_7 -> L_2). Multi-warp Triton copy kernels without an intra-CTA barrier have a WAR
race when src and tgt alias.

This module compacts all layers of a KV pool (full + SWA) with a single CTA per
(batch_row, layer_buf, element_tile), loading every needed source row into registers,
executing a hardware CTA barrier (`tl.debug_barrier()`, i.e. `bar.sync 0`), and then
storing to destination rows. Self-copies (src == tgt) and unaccepted slots (k >= L)
are skipped cleanly, so linear Spine-0 / Stage-0 hits touch zero DRAM.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import triton
import triton.language as tl


@triton.jit
def _safe_compact_kv_pool_kernel(
    buf_ptrs_ptr,  # int64 [num_bufs]: device pointers to contiguous [slots, row_elems]
    row_stride_elems: tl.constexpr,  # stride between adjacent KV token slots in elements
    row_elems: tl.constexpr,  # valid elements per slot (H_kv * head_dim)
    slot_table_ptr,  # int64 [bs * V]: physical slots for each verify node (full or swa)
    accept_index_ptr,  # int64 [bs * max_depth]: global verify node indices (-1 sentinel)
    accept_lens_ptr,  # int32/int64 [bs]: accepted tokens per request
    verify_width: tl.constexpr,  # V (e.g. 64)
    max_depth: tl.constexpr,  # accept_index.shape[1] (<= MAX_K)
    MAX_K: tl.constexpr,  # power-of-2 >= max_depth (16 or 32)
    BLOCK_E: tl.constexpr,  # tile size along row_elems (e.g. 64)
    ELEM_DTYPE: tl.constexpr,  # tl.bfloat16 / tl.float16 / tl.uint8 / tl.float8e4nv
):
    b = tl.program_id(0)
    buf_id = tl.program_id(1)
    tile_e = tl.program_id(2)

    acc_len = tl.load(accept_lens_ptr + b).to(tl.int32)
    if acc_len <= 1:
        return

    k_offs = tl.arange(0, MAX_K)
    k_in = (k_offs >= 1) & (k_offs < acc_len) & (k_offs < max_depth)

    # accept_index holds global verify indices in [0, bs * V).
    raw_idx = tl.load(
        accept_index_ptr + b * max_depth + k_offs, mask=k_in, other=-1
    ).to(tl.int64)
    tgt_idx = b * verify_width + k_offs.to(tl.int64)

    need_move = k_in & (raw_idx >= 0) & (raw_idx != tgt_idx)
    if tl.sum(need_move.to(tl.int32)) == 0:
        return

    src_slots = tl.load(slot_table_ptr + raw_idx, mask=need_move, other=0).to(tl.int64)
    tgt_slots = tl.load(slot_table_ptr + tgt_idx, mask=need_move, other=0).to(tl.int64)
    valid = need_move & (src_slots != tgt_slots) & (src_slots > 0) & (tgt_slots > 0)
    if tl.sum(valid.to(tl.int32)) == 0:
        return

    buf_addr = tl.load(buf_ptrs_ptr + buf_id).to(tl.uint64)
    buf_ptr = buf_addr.to(tl.pointer_type(ELEM_DTYPE))

    e_offs = tile_e * BLOCK_E + tl.arange(0, BLOCK_E)
    e_mask = e_offs < row_elems

    # Phase 1: load every source slice into registers before ANY store executes.
    src_ptrs = buf_ptr + src_slots[:, None] * row_stride_elems + e_offs[None, :]
    vals = tl.load(src_ptrs, mask=valid[:, None] & e_mask[None, :], other=0)

    # Hardware CTA barrier (bar.sync 0): guarantees all warps complete reads before writes.
    tl.debug_barrier()

    # Phase 2: write from registers to destination slots.
    tgt_ptrs = buf_ptr + tgt_slots[:, None] * row_stride_elems + e_offs[None, :]
    tl.store(tgt_ptrs, vals, mask=valid[:, None] & e_mask[None, :])


_TORCH_TO_TL_DTYPE = {
    torch.bfloat16: tl.bfloat16,
    torch.float16: tl.float16,
    torch.uint8: tl.uint8,
    torch.int8: tl.int8,
    torch.float32: tl.float32,
}
if hasattr(torch, "float8_e4m3fn"):
    _TORCH_TO_TL_DTYPE[torch.float8_e4m3fn] = tl.float8e4nv


class TargetKVCompactor:
    """Caches layer pointer tables for zero-overhead race-free target KV compaction."""

    def __init__(self, kv_pool) -> None:
        self.kv_pool = kv_pool
        self._pool_groups: List[Tuple[str, torch.Tensor, int, int, object, List[torch.Tensor]]] = []
        self._unsupported_reason: Optional[str] = None
        self._triton_supported = False
        self._init_groups()

    def _validate_split_scale_subpool(
        self, name: str, subpool, k_bufs: List[torch.Tensor], v_bufs: List[torch.Tensor]
    ) -> Optional[List[torch.Tensor]]:
        """Validate split-scale / quantized KV subpool buffers.

        Returns per-slot scale buffers (k_scale_buffer + v_scale_buffer) when they
        can be compacted 1:1 alongside K/V, returns None for unquantized / scalar-scale
        pools, or sets `self._unsupported_reason` when a swizzled or incompatible
        quantized scale layout would risk pairing compacted K/V with stale scales.
        """
        native_k = getattr(subpool, "native_k_scale_buffer", None)
        native_v = getattr(subpool, "native_v_scale_buffer", None)
        if native_k is not None or native_v is not None:
            self._unsupported_reason = (
                f"TargetKVCompactor cannot compact split-scale KV pool ({name}) with "
                "swizzled native_k_scale_buffer/native_v_scale_buffer; refusing to "
                "pair compacted K/V slots with stale FP4 block scales."
            )
            return None

        k_scales = getattr(subpool, "k_scale_buffer", None)
        v_scales = getattr(subpool, "v_scale_buffer", None)
        has_k_scales = k_scales is not None
        has_v_scales = v_scales is not None
        if has_k_scales != has_v_scales:
            self._unsupported_reason = (
                f"TargetKVCompactor found mismatched split-scale buffers on ({name}): "
                f"k_scale_buffer={has_k_scales}, v_scale_buffer={has_v_scales}."
            )
            return None

        if has_k_scales:
            if (
                not isinstance(k_scales, (list, tuple))
                or not isinstance(v_scales, (list, tuple))
                or len(k_scales) != len(k_bufs)
                or len(v_scales) != len(v_bufs)
                or len(k_scales) == 0
            ):
                self._unsupported_reason = (
                    f"TargetKVCompactor requires per-layer list/tuple k_scale_buffer/"
                    f"v_scale_buffer matching k_buffer/v_buffer on ({name})."
                )
                return None
            num_slots = int(k_bufs[0].shape[0])
            scale_bufs = list(k_scales) + list(v_scales)
            for sb in scale_bufs:
                if (
                    not isinstance(sb, torch.Tensor)
                    or sb.ndim < 2
                    or int(sb.shape[0]) != num_slots
                    or not sb[0].is_contiguous()
                ):
                    self._unsupported_reason = (
                        f"TargetKVCompactor requires 1:1 per-slot [num_slots={num_slots}, ...] "
                        f"k_scale_buffer/v_scale_buffer on ({name}); refusing to compact "
                        "incompatible split-scale NVFP4 KV layout."
                    )
                    return None
            return scale_bufs

        # Reject quantized/split-scale KV pools whose scale storage is unknown
        # (e.g. a custom FP4 quant_method without per-slot k_scale_buffer/v_scale_buffer).
        is_quant_kv = bool(getattr(subpool, "is_quantized_kv_cache", False))
        quant_method = getattr(subpool, "quant_method", None)
        quant_name = type(quant_method).__name__ if quant_method is not None else ""
        if is_quant_kv or (quant_method is not None and quant_name != "UnquantizedKVCacheMethod"):
            self._unsupported_reason = (
                f"TargetKVCompactor detected quantized KV subpool ({name}, "
                f"quant_method={quant_name or 'unknown'}) without supported per-slot "
                "k_scale_buffer/v_scale_buffer; refusing to risk stale block scales."
            )
            return None

        return None

    def _register_buffer_group(self, name: str, bufs: List[torch.Tensor]) -> bool:
        ref = bufs[0]
        if ref.ndim < 2 or not ref.is_cuda:
            return False
        # Require uniform dtype, contiguous trailing dims, and uniform slot stride.
        dtype = ref.dtype
        tl_dtype = _TORCH_TO_TL_DTYPE.get(dtype)
        if tl_dtype is None:
            return False
        row_elems = ref[0].numel()
        row_stride = ref.stride(0)
        for b in bufs:
            if (
                b.dtype != dtype
                or b.stride(0) != row_stride
                or b[0].numel() != row_elems
                or not b[0].is_contiguous()
            ):
                return False
        ptrs = torch.tensor(
            [b.data_ptr() for b in bufs], dtype=torch.int64, device=ref.device
        )
        self._pool_groups.append((name, ptrs, int(row_stride), int(row_elems), tl_dtype, bufs))
        return True

    def _inspect_subpool(self, name: str, subpool) -> bool:
        k_bufs = getattr(subpool, "k_buffer", None)
        v_bufs = getattr(subpool, "v_buffer", None)
        k_list = list(k_bufs) if isinstance(k_bufs, (list, tuple)) else []
        v_list = list(v_bufs) if isinstance(v_bufs, (list, tuple)) else []
        scale_bufs = self._validate_split_scale_subpool(name, subpool, k_list, v_list)
        if self._unsupported_reason is not None:
            return False
        if not k_list or not v_list:
            return False
        ok_kv = self._register_buffer_group(name, k_list + v_list)
        if not ok_kv:
            return False
        if scale_bufs is not None:
            ok_scales = self._register_buffer_group(name, scale_bufs)
            if not ok_scales:
                return False
        return True

    def _init_groups(self) -> None:
        pool = self.kv_pool
        if hasattr(pool, "full_kv_pool") and hasattr(pool, "swa_kv_pool"):
            ok_full = self._inspect_subpool("full", pool.full_kv_pool)
            ok_swa = self._inspect_subpool("swa", pool.swa_kv_pool)
            self._triton_supported = (
                self._unsupported_reason is None and ok_full and ok_swa
            )
        else:
            ok_full = self._inspect_subpool("full", pool)
            self._triton_supported = self._unsupported_reason is None and ok_full

    @staticmethod
    def _subpool_all_buffers(subpool) -> List[torch.Tensor]:
        bufs = list(subpool.k_buffer) + list(subpool.v_buffer)
        k_scales = getattr(subpool, "k_scale_buffer", None)
        v_scales = getattr(subpool, "v_scale_buffer", None)
        if k_scales is not None and v_scales is not None:
            bufs.extend(list(k_scales))
            bufs.extend(list(v_scales))
        return bufs

    def _compact_fallback_out_of_place(
        self,
        out_cache_loc: torch.Tensor,
        accept_index: torch.Tensor,
        accept_lens: torch.Tensor,
        verify_width: int,
    ) -> None:
        """100% WAR-race-free PyTorch out-of-place gather + scatter fallback."""
        if self._unsupported_reason is not None:
            raise RuntimeError(self._unsupported_reason)
        bs, max_depth = accept_index.shape
        device = out_cache_loc.device
        k = torch.arange(max_depth, device=device)[None, :]
        valid = (k >= 1) & (k < accept_lens[:, None]) & (accept_index >= 0)
        tgt_idx = (
            torch.arange(bs, device=device)[:, None] * verify_width + k
        )
        need = valid & (accept_index != tgt_idx)
        if not bool(need.any()):
            return
        src_full = out_cache_loc[accept_index[need]]
        tgt_full = out_cache_loc[tgt_idx[need]]
        mask_nz = (src_full != tgt_full) & (src_full > 0) & (tgt_full > 0)
        if not bool(mask_nz.any()):
            return
        src_full = src_full[mask_nz].long()
        tgt_full = tgt_full[mask_nz].long()

        pool = self.kv_pool
        if hasattr(pool, "full_kv_pool") and hasattr(pool, "swa_kv_pool"):
            for buf in self._subpool_all_buffers(pool.full_kv_pool):
                tmp = buf[src_full].clone()
                buf[tgt_full] = tmp
            src_swa = pool.translate_loc_from_full_to_swa(src_full).long()
            tgt_swa = pool.translate_loc_from_full_to_swa(tgt_full).long()
            swa_ok = (src_swa > 0) & (tgt_swa > 0) & (src_swa != tgt_swa)
            if bool(swa_ok.any()):
                s_s = src_swa[swa_ok]
                t_s = tgt_swa[swa_ok]
                for buf in self._subpool_all_buffers(pool.swa_kv_pool):
                    tmp = buf[s_s].clone()
                    buf[t_s] = tmp
        else:
            for buf in self._subpool_all_buffers(pool):
                tmp = buf[src_full].clone()
                buf[tgt_full] = tmp

    def compact(
        self,
        *,
        out_cache_loc: torch.Tensor,
        accept_index: torch.Tensor,
        accept_lens: torch.Tensor,
        verify_width: int,
        is_linear_chain: bool = False,
    ) -> None:
        """Compact accepted tree KV rows to contiguous prefix slots [0..accept_len-1]."""
        if is_linear_chain:
            # Linear causal verify writes accepted tokens in contiguous positions already.
            return
        if self._unsupported_reason is not None:
            raise RuntimeError(self._unsupported_reason)
        bs, max_depth = int(accept_index.shape[0]), int(accept_index.shape[1])
        if bs == 0 or max_depth <= 1:
            return
        if not self._triton_supported or max_depth > 32:
            self._compact_fallback_out_of_place(
                out_cache_loc, accept_index, accept_lens, verify_width
            )
            return

        max_k = 16 if max_depth <= 16 else 32
        full_slots = out_cache_loc.reshape(-1).to(torch.int64)
        acc_idx_flat = accept_index.reshape(-1).to(torch.int64)
        acc_lens_i32 = accept_lens.reshape(-1).to(torch.int32)
        block_e = 64

        for name, ptrs, row_stride, row_elems, tl_dtype, _ in self._pool_groups:
            if name == "swa":
                slots = self.kv_pool.translate_loc_from_full_to_swa(full_slots).to(
                    torch.int64
                )
            else:
                slots = full_slots
            grid = (bs, int(ptrs.numel()), triton.cdiv(row_elems, block_e))
            _safe_compact_kv_pool_kernel[grid](
                ptrs,
                row_stride,
                row_elems,
                slots,
                acc_idx_flat,
                acc_lens_i32,
                verify_width,
                max_depth,
                max_k,
                block_e,
                tl_dtype,
                num_warps=4,
            )
