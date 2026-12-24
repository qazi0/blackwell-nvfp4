import collections
import ctypes
from dataclasses import dataclass
import logging
import math
import os
import sys
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.kv.router import KVLayerRouter
from sglang.srt.mem_cache.memory_pool import (
    DSATokenToKVPool,
    KVCache,
    MHATokenToKVPool,
    MLATokenToKVPool,
    unwrap_write_loc,
)
from sglang.srt.mem_cache.utils import maybe_init_custom_mem_pool

logger = logging.getLogger(__name__)
GB = 1024 * 1024 * 1024
DEFAULT_PINNED_SLAB_BYTES = 2 * 1024 * 1024  # 2 MiB hugepage-aligned slab
_MADV_HUGEPAGE = 14

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _masked_scatter_rows_u8_kernel(
        dst_ptr,
        src_ptr,
        dst_idx_ptr,
        mask_ptr,
        n_rows,
        row_bytes,
        stride_dst_row,
        stride_src_row,
        BLOCK_BYTES: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= n_rows:
            return
        is_valid = tl.load(mask_ptr + row)
        if is_valid == 0:
            return
        dst_row = tl.load(dst_idx_ptr + row)
        if dst_row <= 0:
            return
        col_blk = tl.program_id(1)
        cols = col_blk * BLOCK_BYTES + tl.arange(0, BLOCK_BYTES)
        in_bounds = cols < row_bytes
        vals = tl.load(src_ptr + row * stride_src_row + cols, mask=in_bounds)
        tl.store(dst_ptr + dst_row * stride_dst_row + cols, vals, mask=in_bounds)

    _HAS_TRITON_MASKED_SCATTER = True
except Exception:
    _masked_scatter_rows_u8_kernel = None
    _HAS_TRITON_MASKED_SCATTER = False


def _try_advise_hugepage(data_ptr: int, num_bytes: int) -> bool:
    """Best-effort Linux madvise(MADV_HUGEPAGE) hint on a preallocated host slab arena."""
    if not sys.platform.startswith("linux") or data_ptr <= 0 or num_bytes <= 0:
        return False
    try:
        libc = ctypes.CDLL("libc.so.6")
        page_align = 4096
        aligned_ptr = data_ptr & ~(page_align - 1)
        aligned_len = num_bytes + (data_ptr - aligned_ptr)
        ret = libc.madvise(
            ctypes.c_void_p(aligned_ptr),
            ctypes.c_size_t(aligned_len),
            ctypes.c_int(_MADV_HUGEPAGE),
        )
        return ret == 0
    except Exception:
        return False


@dataclass
class SlabCopyHandle:
    """Metadata for an asynchronous GPU <-> PinnedSlabPool copy (zero host syncs)."""

    slab_ids: Tuple[int, ...]
    tensor_specs: Tuple[Tuple[Tuple[int, ...], torch.dtype, int], ...]
    total_bytes: int
    event: Optional[Any] = None


@dataclass
class SWATailSlabOffload:
    """Handle for zero-sync asymmetric SWA-tail (or full+SWA) slab offload."""

    swa_handle: Optional[SlabCopyHandle]
    full_handle: Optional[SlabCopyHandle]
    swa_positions: Optional[torch.Tensor]
    num_tokens: int
    include_full: bool
    include_swa: bool
    last_h2d_event: Optional[Any] = None


class PinnedSlabPool:
    """Startup-preallocated fixed-size pinned host slab pool for zero-sync KV offload.

    Eliminates lazy `cudaHostAlloc` stalls, per-request `torch.cat` copies, and
    blocking `.cpu()` / `torch.any()` synchronizations when offloading KV prefixes
    or idle-agent SWA tails across PCIe Gen5 into host RAM.
    """

    def __init__(
        self,
        num_slabs: int,
        slab_bytes: int = DEFAULT_PINNED_SLAB_BYTES,
        *,
        pin_memory: Optional[bool] = None,
        advise_hugepage: bool = True,
    ) -> None:
        if num_slabs <= 0 or slab_bytes <= 0:
            raise ValueError(
                f"num_slabs ({num_slabs}) and slab_bytes ({slab_bytes}) must be positive."
            )
        self.num_slabs = int(num_slabs)
        self.slab_bytes = int(slab_bytes)
        self.total_bytes = self.num_slabs * self.slab_bytes
        use_pin = torch.cuda.is_available() if pin_memory is None else bool(pin_memory)
        self.pinned = False
        if use_pin:
            try:
                self._arena = torch.empty(
                    (self.num_slabs, self.slab_bytes),
                    dtype=torch.uint8,
                    pin_memory=True,
                )
                self.pinned = True
            except Exception as exc:
                logger.warning(
                    "PinnedSlabPool falling back to pageable host arena: %s", exc
                )
                self._arena = torch.empty(
                    (self.num_slabs, self.slab_bytes), dtype=torch.uint8
                )
        else:
            self._arena = torch.empty(
                (self.num_slabs, self.slab_bytes), dtype=torch.uint8
            )

        self.hugepage_advised = (
            _try_advise_hugepage(self._arena.data_ptr(), self.total_bytes)
            if advise_hugepage
            else False
        )
        self._lock = threading.Lock()
        self._free: collections.deque[int] = collections.deque(range(self.num_slabs))
        self._in_use: set[int] = set()
        self._slab_events: Dict[int, Any] = {}
        self._d2h_bytes = 0
        self._h2d_bytes = 0
        self._acquire_hits = 0
        self._acquire_misses = 0

    def slabs_needed(self, num_bytes: int) -> int:
        if num_bytes <= 0:
            return 0
        return int(math.ceil(num_bytes / self.slab_bytes))

    def acquire(self, n_slabs: int) -> Optional[Tuple[int, ...]]:
        """Acquire `n_slabs` slab IDs in O(n_slabs) without allocating host memory."""
        if n_slabs <= 0:
            return ()
        with self._lock:
            if len(self._free) < n_slabs:
                self._acquire_misses += 1
                return None
            ids = tuple(self._free.popleft() for _ in range(n_slabs))
            self._in_use.update(ids)
            self._acquire_hits += 1
            return ids

    def _pop_slab_events(self, slab_ids: Sequence[int]) -> List[Any]:
        evs: List[Any] = []
        with self._lock:
            for sid in slab_ids:
                ev = self._slab_events.pop(int(sid), None)
                if ev is not None:
                    evs.append(ev)
        return evs

    def release(self, slab_ids: Sequence[int], *, event: Optional[Any] = None) -> None:
        """Return slab IDs to the free list in O(len(slab_ids)) with optional CUDA event fence."""
        if not slab_ids:
            return
        with self._lock:
            for sid in slab_ids:
                if sid in self._in_use:
                    self._in_use.remove(sid)
                    if event is not None:
                        self._slab_events[int(sid)] = event
                    self._free.append(sid)

    def slab_view(self, slab_id: int) -> torch.Tensor:
        return self._arena[slab_id]

    def copy_d2h_async(
        self,
        tensors: Sequence[torch.Tensor],
        *,
        stream: Optional[Any] = None,
    ) -> Optional[SlabCopyHandle]:
        """Pack and copy `tensors` into preallocated pinned slabs with zero host sync."""
        specs: List[Tuple[Tuple[int, ...], torch.dtype, int]] = []
        flat_u8: List[torch.Tensor] = []
        total_bytes = 0
        has_cuda = False
        for t in tensors:
            c = t if t.is_contiguous() else t.contiguous()
            nbytes = int(c.numel() * c.element_size())
            specs.append((tuple(c.shape), c.dtype, nbytes))
            flat_u8.append(c.view(-1).view(torch.uint8))
            total_bytes += nbytes
            if c.is_cuda:
                has_cuda = True

        n_slabs = self.slabs_needed(total_bytes)
        slab_ids = self.acquire(n_slabs)
        if slab_ids is None:
            return None

        pending_evs = self._pop_slab_events(slab_ids)
        event = None
        if has_cuda and torch.cuda.is_available():
            cur_stream = torch.cuda.current_stream()
            copy_stream = stream if stream is not None else cur_stream
            if copy_stream is not cur_stream:
                copy_stream.wait_stream(cur_stream)
            for ev in pending_evs:
                copy_stream.wait_event(ev)
            ctx = torch.cuda.stream(copy_stream)
        else:
            for ev in pending_evs:
                if hasattr(ev, "synchronize"):
                    ev.synchronize()
            cur_stream = None
            copy_stream = None
            ctx = None

        def _do_copy() -> None:
            slab_cursor = 0
            slab_offset = 0
            for src in flat_u8:
                if copy_stream is not None and copy_stream is not cur_stream and src.is_cuda:
                    src.record_stream(copy_stream)
                rem = int(src.numel())
                src_off = 0
                while rem > 0:
                    room = self.slab_bytes - slab_offset
                    take = min(rem, room)
                    dst_slice = self._arena[slab_ids[slab_cursor]][
                        slab_offset : slab_offset + take
                    ]
                    dst_slice.copy_(
                        src[src_off : src_off + take], non_blocking=self.pinned
                    )
                    src_off += take
                    slab_offset += take
                    rem -= take
                    if slab_offset == self.slab_bytes:
                        slab_cursor += 1
                        slab_offset = 0

        if ctx is not None:
            with ctx:
                _do_copy()
                event = torch.cuda.Event()
                event.record(copy_stream)
        else:
            _do_copy()

        with self._lock:
            self._d2h_bytes += total_bytes
        return SlabCopyHandle(
            slab_ids=slab_ids,
            tensor_specs=tuple(specs),
            total_bytes=total_bytes,
            event=event,
        )

    def copy_h2d_async(
        self,
        handle: SlabCopyHandle,
        dst_tensors: Sequence[torch.Tensor],
        *,
        stream: Optional[Any] = None,
        release_after: bool = False,
    ) -> Optional[Any]:
        """Restore tensors from pinned slabs into `dst_tensors` asynchronously."""
        if len(dst_tensors) != len(handle.tensor_specs):
            raise ValueError(
                f"Expected {len(handle.tensor_specs)} dst_tensors, got {len(dst_tensors)}"
            )
        has_cuda = any(t.is_cuda for t in dst_tensors)
        event = None
        if has_cuda and torch.cuda.is_available():
            cur_stream = torch.cuda.current_stream()
            copy_stream = stream if stream is not None else cur_stream
            if copy_stream is not cur_stream:
                copy_stream.wait_stream(cur_stream)
            if handle.event is not None:
                copy_stream.wait_event(handle.event)
            ctx = torch.cuda.stream(copy_stream)
        else:
            cur_stream = None
            copy_stream = None
            ctx = None

        def _do_copy() -> None:
            slab_cursor = 0
            slab_offset = 0
            for dst, (shape, dtype, nbytes) in zip(dst_tensors, handle.tensor_specs):
                if tuple(dst.shape) != shape or dst.dtype != dtype:
                    raise ValueError(
                        f"Destination tensor mismatch: got {tuple(dst.shape)} {dst.dtype}, "
                        f"expected {shape} {dtype}"
                    )
                if not dst.is_contiguous():
                    raise ValueError("Destination tensors for copy_h2d_async must be contiguous.")
                if copy_stream is not None and copy_stream is not cur_stream and dst.is_cuda:
                    dst.record_stream(copy_stream)
                dst_u8 = dst.view(-1).view(torch.uint8)
                rem = nbytes
                dst_off = 0
                while rem > 0:
                    room = self.slab_bytes - slab_offset
                    take = min(rem, room)
                    src_slice = self._arena[handle.slab_ids[slab_cursor]][
                        slab_offset : slab_offset + take
                    ]
                    dst_u8[dst_off : dst_off + take].copy_(
                        src_slice, non_blocking=self.pinned
                    )
                    dst_off += take
                    slab_offset += take
                    rem -= take
                    if slab_offset == self.slab_bytes:
                        slab_cursor += 1
                        slab_offset = 0

        if ctx is not None:
            with ctx:
                _do_copy()
                event = torch.cuda.Event()
                event.record(copy_stream)
        else:
            _do_copy()

        with self._lock:
            self._h2d_bytes += handle.total_bytes
        if release_after:
            # Event-fence released slabs on CUDA so they are never overwritten before H2D finishes.
            self.release(handle.slab_ids, event=event)
        return event

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {
                "num_slabs": self.num_slabs,
                "free_slabs": len(self._free),
                "used_slabs": len(self._in_use),
                "slab_bytes": self.slab_bytes,
                "total_bytes": self.total_bytes,
                "d2h_bytes": self._d2h_bytes,
                "h2d_bytes": self._h2d_bytes,
                "acquire_hits": self._acquire_hits,
                "acquire_misses": self._acquire_misses,
            }


def filter_window_cpu_copy(window_pool, *, swa_kv_cpu, row_mask: torch.Tensor):
    """The rows of a window sub-pool's CPU copy that ``row_mask`` keeps, rechunked
    as the sub-pool chunks its copies."""
    if swa_kv_cpu is None:
        return None
    if row_mask is None or bool(torch.all(row_mask).item()):
        return swa_kv_cpu

    chunk_size = getattr(window_pool, "cpu_offloading_chunk_size", len(row_mask))
    filtered = []
    for layer_chunks in swa_kv_cpu:
        if len(layer_chunks) == 0:
            filtered.append([])
            continue

        # A chunk is whatever the sub-pool produced: k/v, plus the block
        # scales for a quantized pool. Filter every tensor it carries.
        num_tensors = len(layer_chunks[0])
        tensors = [
            torch.cat([chunk[t] for chunk in layer_chunks], dim=0)[row_mask]
            for t in range(num_tensors)
        ]

        filtered_layer = []
        for i in range(0, len(tensors[0]), chunk_size):
            filtered_layer.append([t[i : i + chunk_size] for t in tensors])
        filtered.append(filtered_layer)
    return filtered


class SWAKVPool(BaseSWAKVPool):
    """Hybrid full/SWA cache composed from independently configurable pools.

    The default remains two MHA pools. Supplying ``full_kv_pool_class`` and
    ``swa_kv_pool_class`` enables other KV cache families, including MLA/DSA,
    without adding model-specific behavior to the pool selector.
    """

    def __init__(
        self,
        size: int,
        size_swa: int,
        page_size: int,
        dtype: torch.dtype,
        head_num: int,
        head_dim: int,
        swa_attention_layer_ids: List[int],
        full_attention_layer_ids: List[int],
        device: str,
        token_to_kv_pool_class: KVCache = MHATokenToKVPool,
        full_kv_pool_class: Optional[type] = None,
        swa_kv_pool_class: Optional[type] = None,
        full_kv_pool_kwargs: Optional[dict] = None,
        swa_kv_pool_kwargs: Optional[dict] = None,
        enable_memory_saver: bool = False,
        **kwargs,
    ):
        self.size = size
        self.size_swa = size_swa
        self.dtype = dtype
        self.head_num = head_num
        self.head_dim = head_dim
        self.device = device
        self.swa_layer_nums = len(swa_attention_layer_ids)
        self.full_layer_nums = len(full_attention_layer_ids)
        self.layer_num = self.full_layer_nums + self.swa_layer_nums
        # Layer ids are global under pipeline parallelism; start at this stage's first.
        self.start_layer = min(
            [*swa_attention_layer_ids, *full_attention_layer_ids], default=0
        )
        self.page_size = page_size
        self.layer_transfer_counter = None

        # for disagg with nvlink
        self.enable_custom_mem_pool, self.custom_mem_pool, _ = (
            maybe_init_custom_mem_pool(device=self.device)
        )

        full_kv_pool_class = full_kv_pool_class or token_to_kv_pool_class
        swa_kv_pool_class = swa_kv_pool_class or token_to_kv_pool_class
        # Both sub-pools must allocate inside the torch_memory_saver region, otherwise
        # release_memory_occupation(kv_cache) cannot unmap the KV cache of SWA models
        # and a colocated trainer never gets that memory back.
        common_kwargs = {
            "page_size": page_size,
            "enable_memory_saver": enable_memory_saver,
            "device": device,
        }
        if full_kv_pool_kwargs is None:
            full_kv_pool_kwargs = {
                **common_kwargs,
                "head_num": head_num,
                "head_dim": head_dim,
                "allocation_label": "Full",
                **kwargs,
            }
            full_kv_pool_kwargs.pop("swa_head_num", None)
            full_kv_pool_kwargs.pop("swa_head_dim", None)
            full_kv_pool_kwargs.pop("swa_v_head_dim", None)
        if swa_kv_pool_kwargs is None:
            swa_kv_pool_kwargs = {
                **common_kwargs,
                "head_num": head_num,
                "head_dim": head_dim,
                "allocation_label": "SWA",
                **kwargs,
            }

        self.hybrid_nvfp4_full_bf16_swa = (
            os.environ.get("MUSE_TURBO_HYBRID_NVFP4_KV", "0") == "1"
            and full_kv_pool_kwargs.get("quant_method") is not None
        )
        swa_dtype = dtype
        if self.hybrid_nvfp4_full_bf16_swa:
            swa_kv_pool_kwargs = dict(swa_kv_pool_kwargs)
            swa_kv_pool_kwargs.pop("quant_method", None)
            swa_dtype = torch.bfloat16
            logger.info(
                "SWAKVPool: MUSE_TURBO_HYBRID_NVFP4_KV=1 -> full layers=%s (quantized), SWA layers=bfloat16",
                dtype,
            )

        self.full_kv_pool = full_kv_pool_class(
            size=size,
            dtype=dtype,
            layer_num=self.full_layer_nums,
            **full_kv_pool_kwargs,
        )
        self.swa_kv_pool = swa_kv_pool_class(
            size=size_swa,
            dtype=swa_dtype,
            layer_num=self.swa_layer_nums,
            **swa_kv_pool_kwargs,
        )
        for pool, layer_ids in (
            (self.full_kv_pool, full_attention_layer_ids),
            (self.swa_kv_pool, swa_attention_layer_ids),
        ):
            if isinstance(pool, MHATokenToKVPool):
                pool.model_layer_ids = tuple(layer_ids)
        self.dsa_kv_cache_store_fp8 = False
        self.kv_scale_ue8m0 = False
        self.kv_cache_dim = None
        self.index_head_dim = None
        if isinstance(self.full_kv_pool, MLATokenToKVPool):
            self.dsa_kv_cache_store_fp8 = self.full_kv_pool.dsa_kv_cache_store_fp8
            self.kv_scale_ue8m0 = self.full_kv_pool.kv_scale_ue8m0
            self.kv_cache_dim = self.full_kv_pool.kv_cache_dim
        if isinstance(self.full_kv_pool, DSATokenToKVPool):
            self.index_head_dim = self.full_kv_pool.index_head_dim
        # {layer_id: (index, is_swa_layer)}
        self.layers_mapping: Dict[int, Tuple[int, bool]] = {}
        for full_attn_layer_id, global_layer_id in enumerate(full_attention_layer_ids):
            self.layers_mapping[global_layer_id] = (full_attn_layer_id, False)
        for swa_layer_id, global_layer_id in enumerate(swa_attention_layer_ids):
            self.layers_mapping[global_layer_id] = (swa_layer_id, True)
        self.full_to_swa_index_mapping: Optional[torch.Tensor] = None

        k_size, v_size = self.get_kv_size_bytes()
        self.mem_usage = (k_size + v_size) / GB
        logger.info(
            f"SWAKVPool {'VA upper bound' if self.post_capture_active else 'mem usage'}: {self.mem_usage:.2f} GB, swa size: {self.size_swa}, full size: {self.size}"
        )

    @property
    def post_capture_active(self) -> bool:
        """True iff the sub-pools took the post-capture VA-backed path (both share the flag)."""
        return self.full_kv_pool.post_capture_active

    @property
    def post_capture_backed_bytes(self) -> int:
        """Physically-backed KV bytes across both sub-pools (post-capture only)."""
        return (
            self.full_kv_pool.post_capture_backed_bytes
            + self.swa_kv_pool.post_capture_backed_bytes
        )

    def ensure_backed_tokens(self, num_tokens: int) -> None:
        self.full_kv_pool.ensure_backed_tokens(num_tokens)
        self.swa_kv_pool.ensure_backed_tokens(num_tokens)

    def finalize_backing(self, config) -> None:
        """Back both sub-pools to their post-capture final sizes and record them."""
        self.full_kv_pool._finalize_backing_tokens(config.full_max_total_num_tokens)
        self.swa_kv_pool._finalize_backing_tokens(config.swa_max_total_num_tokens)
        self.size = int(config.full_max_total_num_tokens)
        self.size_swa = int(config.swa_max_total_num_tokens)

    def register_mapping(self, full_to_swa_index_mapping: torch.Tensor):
        self.full_to_swa_index_mapping = full_to_swa_index_mapping

    def register_layer_transfer_counter(self, layer_transfer_counter):
        # Wait happens at this wrapper. Inner pools must not wait again.
        self.layer_transfer_counter = layer_transfer_counter
        self.full_kv_pool.register_layer_transfer_counter(None)
        self.swa_kv_pool.register_layer_transfer_counter(None)

    def _wait_for_layer(self, layer_id: int):
        if self.layer_transfer_counter is not None:
            self.layer_transfer_counter.wait_until(layer_id - self.start_layer)

    def _build_layer_router(self) -> KVLayerRouter:
        # Each side is indexed 0..n-1 in its own layer order, the index this
        # pool's forwarding passes the side (`layers_mapping`).
        full, swa = {}, {}
        for layer_id, (index, is_swa_layer) in self.layers_mapping.items():
            (swa if is_swa_layer else full)[layer_id] = index
        return KVLayerRouter.from_layer_maps(
            self,
            [
                (IdSpaceKind.FULL, self.full_kv_pool, full),
                (IdSpaceKind.SLIDING_WINDOW, self.swa_kv_pool, swa),
            ],
        )

    def get_kv_size_bytes(self):
        def split_size(pool):
            size = pool.get_kv_size_bytes()
            return size if isinstance(size, tuple) else (size, 0)

        k_size, v_size = split_size(self.full_kv_pool)
        k_size_swa, v_size_swa = split_size(self.swa_kv_pool)
        return k_size + k_size_swa, v_size + v_size_swa

    def is_mla(self) -> bool:
        return isinstance(self.full_kv_pool, MLATokenToKVPool) and isinstance(
            self.swa_kv_pool, MLATokenToKVPool
        )

    def get_contiguous_buf_infos(self):
        full_kv_data_ptrs, full_kv_data_lens, full_kv_item_lens = (
            self.full_kv_pool.get_contiguous_buf_infos()
        )
        return (
            full_kv_data_ptrs,
            full_kv_data_lens,
            full_kv_item_lens,
        )

    def get_kv_scale_buf_infos(self):
        return self.full_kv_pool.get_kv_scale_buf_infos()

    def get_state_buf_infos(self):
        swa_kv_data_ptrs, swa_kv_data_lens, swa_kv_item_lens = (
            self.swa_kv_pool.get_contiguous_buf_infos()
        )

        return swa_kv_data_ptrs, swa_kv_data_lens, swa_kv_item_lens

    def get_key_buffer(self, layer_id: int):
        self._wait_for_layer(layer_id)
        layer_id_pool, is_swa_layer = self.layers_mapping[layer_id]
        if is_swa_layer:
            return self.swa_kv_pool.get_key_buffer(layer_id_pool)
        else:
            return self.full_kv_pool.get_key_buffer(layer_id_pool)

    def get_value_buffer(self, layer_id: int):
        self._wait_for_layer(layer_id)
        layer_id_pool, is_swa_layer = self.layers_mapping[layer_id]
        if is_swa_layer:
            return self.swa_kv_pool.get_value_buffer(layer_id_pool)
        else:
            return self.full_kv_pool.get_value_buffer(layer_id_pool)

    def get_v_head_dim(self):
        # The FULL side's dim, as HybridLinearKVPool.get_v_head_dim(): a caller
        # asking a pool for "the" v_head_dim wants the full-attention geometry.
        # A window-only pool (a sliding-window MTP depth) has no full side;
        # its swa side is the only geometry there is.
        # `start_layer`, not 0, so pipeline parallelism (start_layer > 0) works,
        # and because layer 0 need not be a full-attention layer.
        lead = self.full_kv_pool if self.full_layer_nums > 0 else self.swa_kv_pool
        return lead.get_value_buffer(lead.start_layer).shape[-1]

    def get_kv_buffer(self, layer_id: int):
        self._wait_for_layer(layer_id)
        layer_id_pool, is_swa_layer = self.layers_mapping[layer_id]
        if is_swa_layer:
            return self.swa_kv_pool.get_kv_buffer(layer_id_pool)
        else:
            return self.full_kv_pool.get_kv_buffer(layer_id_pool)

    def get_kv_scale_buffer(self, layer_id: int):
        self._wait_for_layer(layer_id)
        layer_id_pool, is_swa_layer = self.layers_mapping[layer_id]
        if is_swa_layer:
            return self.swa_kv_pool.get_kv_scale_buffer(layer_id_pool)
        else:
            return self.full_kv_pool.get_kv_scale_buffer(layer_id_pool)

    def get_raw_kv_buffer(self, layer_id: int):
        self._wait_for_layer(layer_id)
        layer_id_pool, is_swa_layer = self.layers_mapping[layer_id]
        pool = self.swa_kv_pool if is_swa_layer else self.full_kv_pool
        return pool.get_raw_kv_buffer(layer_id_pool)

    def get_dequant_workspace(self):
        return self.full_kv_pool.get_dequant_workspace()

    def get_flashinfer_dequant_workspace_kv_buffer(self, layer, *args, **kwargs):
        layer_id_pool, is_swa_layer = self.layers_mapping[layer.layer_id]
        pool = self.swa_kv_pool if is_swa_layer else self.full_kv_pool
        return pool.get_flashinfer_dequant_workspace_kv_buffer(
            layer, *args, layer_id_override=layer_id_pool, **kwargs
        )

    def translate_loc_from_full_to_swa(self, kv_indices: torch.Tensor) -> torch.Tensor:
        assert self.full_to_swa_index_mapping is not None
        # -1 in kv_indices maps to -1 via the sentinel appended to the mapping.
        return self.full_to_swa_index_mapping[kv_indices]

    def _window_loc(self, window_locs):
        assert window_locs is not None and self.WINDOW_SUB_POOL in window_locs, (
            f"a sliding-window layer's write loc carries no ids for "
            f"{self.WINDOW_SUB_POOL!r} (it carries {sorted(window_locs or ())})"
        )
        return window_locs[self.WINDOW_SUB_POOL]

    def set_kv_buffer(
        self,
        layer: RadixAttention,
        loc_info,
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
        k_scale: float = 1.0,
        v_scale: float = 1.0,
    ):
        # loc_info bundles the full loc and the pre-translated window locs.
        loc, window_locs, _ = unwrap_write_loc(loc_info)
        layer_id = layer.layer_id
        layer_id_pool, is_swa_layer = self.layers_mapping[layer_id]
        pool = self.swa_kv_pool if is_swa_layer else self.full_kv_pool
        if is_swa_layer:
            # The window's write ids are the full->SWA translation, computed
            # once per forward by the attention backend; set_kv_buffer never
            # translates internally.
            loc = self._window_loc(window_locs)
        if isinstance(pool, MLATokenToKVPool):
            pool.set_kv_buffer(
                None,
                loc,
                cache_k,
                cache_v,
                layer_id_override=layer_id_pool,
            )
        else:
            pool.set_kv_buffer(
                layer,
                loc,
                cache_k,
                cache_v,
                k_scale,
                v_scale,
                layer_id_override=layer_id_pool,
            )

    def set_mla_kv_buffer(
        self,
        layer: RadixAttention,
        loc_info,
        cache_k_nope: torch.Tensor,
        cache_k_rope: torch.Tensor,
    ):
        loc, window_locs, _ = unwrap_write_loc(loc_info)
        layer_id_pool, is_swa_layer = self.layers_mapping[layer.layer_id]
        pool = self.swa_kv_pool if is_swa_layer else self.full_kv_pool
        if is_swa_layer:
            loc = self._window_loc(window_locs)
        if not isinstance(pool, MLATokenToKVPool):
            raise TypeError(f"Layer {layer.layer_id} is not backed by an MLA KV pool")
        pool.set_mla_kv_buffer(
            None,
            loc,
            cache_k_nope,
            cache_k_rope,
            layer_id_override=layer_id_pool,
        )

    def get_index_k_with_scale_buffer(self, layer_id: int) -> torch.Tensor:
        layer_id_pool, is_swa_layer = self.layers_mapping[layer_id]
        assert not is_swa_layer
        return self.full_kv_pool.get_index_k_with_scale_buffer(layer_id_pool)

    def get_index_k_scale_buffer(self, layer_id: int, *args, **kwargs):
        layer_id_pool, is_swa_layer = self.layers_mapping[layer_id]
        assert not is_swa_layer
        return self.full_kv_pool.get_index_k_scale_buffer(
            layer_id_pool, *args, **kwargs
        )

    def set_index_k_scale_buffer(self, layer_id: int, *args, **kwargs):
        layer_id_pool, is_swa_layer = self.layers_mapping[layer_id]
        assert not is_swa_layer
        return self.full_kv_pool.set_index_k_scale_buffer(
            layer_id_pool, *args, **kwargs
        )

    def move_kv_cache(self, tgt_loc: torch.Tensor, src_loc: torch.Tensor):
        self.full_kv_pool.move_kv_cache(tgt_loc, src_loc)
        tgt_loc_swa = self.translate_loc_from_full_to_swa(tgt_loc)
        src_loc_swa = self.translate_loc_from_full_to_swa(src_loc)
        self.swa_kv_pool.move_kv_cache(tgt_loc_swa, src_loc_swa)

    def get_cpu_copy(self, indices, mamba_indices=None, req_pool_index=None):
        # For SWA, we need to copy KV cache from both full and SWA pools
        # The indices are for the full pool, and we use mapping to get SWA indices
        full_kv_cpu = self.full_kv_pool.get_cpu_copy(
            indices, req_pool_index=req_pool_index
        )

        swa_mask = None
        if self.full_to_swa_index_mapping is not None:
            swa_indices = self.full_to_swa_index_mapping[indices]
            # Slot 0 is reserved as a dummy slot. Tail-only SWA allocations leave
            # the out-of-window full KV indices unmapped, so only copy mapped SWA
            # tokens and keep their positions for load_cpu_copy().
            swa_mask = swa_indices > 0
            if torch.any(swa_mask):
                swa_kv_cpu = self.swa_kv_pool.get_cpu_copy(swa_indices[swa_mask])
                swa_mask = swa_mask.cpu()
            else:
                swa_kv_cpu = None
        else:
            swa_kv_cpu = None

        return {"full": full_kv_cpu, "swa": swa_kv_cpu, "swa_mask": swa_mask}

    def load_cpu_copy(
        self, kv_cache_cpu, indices, mamba_indices=None, req_pool_index=None
    ):
        # Load KV cache back from CPU to both full and SWA pools
        # Note: indices here are NEW indices (newly allocated), different from get_cpu_copy indices
        full_kv_cpu = kv_cache_cpu["full"]
        swa_kv_cpu = kv_cache_cpu["swa"]

        # Load full KV cache to the new indices
        self.full_kv_pool.load_cpu_copy(
            full_kv_cpu, indices, req_pool_index=req_pool_index
        )

        # Load SWA KV cache if it exists
        if swa_kv_cpu is not None and self.full_to_swa_index_mapping is not None:
            swa_indices = self.full_to_swa_index_mapping[indices]
            new_swa_mask = swa_indices > 0
            old_swa_mask = kv_cache_cpu.get("swa_mask")
            if old_swa_mask is not None:
                old_swa_mask = old_swa_mask.to(indices.device)
                row_mask = new_swa_mask[old_swa_mask].cpu()
                swa_indices = swa_indices[old_swa_mask][row_mask.to(indices.device)]
            else:
                row_mask = new_swa_mask.cpu()
                swa_indices = swa_indices[new_swa_mask]

            if swa_indices.numel() == 0:
                return

            swa_kv_cpu = filter_window_cpu_copy(
                self.swa_kv_pool, swa_kv_cpu=swa_kv_cpu, row_mask=row_mask
            )
            self.swa_kv_pool.load_cpu_copy(swa_kv_cpu, swa_indices)

    def attach_pinned_slab_pool(self, slab_pool: PinnedSlabPool) -> None:
        """Attach a preallocated `PinnedSlabPool` for zero-sync async KV offload."""
        self._pinned_slab_pool = slab_pool

    @staticmethod
    def _gather_pool_rows(pool, indices: torch.Tensor) -> List[torch.Tensor]:
        """Gather per-layer `(K, V[, scales])` tensors for `indices` without host sync."""
        gathered: List[torch.Tensor] = []
        idx = indices.to(dtype=torch.int64)
        for attr in ("k_buffer", "v_buffer", "k_scale_buffer", "v_scale_buffer"):
            bufs = getattr(pool, attr, None)
            if not bufs:
                continue
            for buf in bufs:
                if isinstance(buf, torch.Tensor):
                    gathered.append(buf.index_select(0, idx))
        return gathered

    @staticmethod
    def _scatter_pool_rows(
        pool, dst_indices: torch.Tensor, tensors: Sequence[torch.Tensor]
    ) -> None:
        """Scatter reloaded per-layer tensors back into `pool` at `dst_indices`."""
        idx = dst_indices.to(dtype=torch.int64)
        cursor = 0
        for attr in ("k_buffer", "v_buffer", "k_scale_buffer", "v_scale_buffer"):
            bufs = getattr(pool, attr, None)
            if not bufs:
                continue
            for buf in bufs:
                if isinstance(buf, torch.Tensor):
                    buf.index_copy_(0, idx, tensors[cursor])
                    cursor += 1

    @staticmethod
    def _scatter_pool_rows_masked(
        pool,
        dst_indices: torch.Tensor,
        valid_mask: torch.Tensor,
        tensors: Sequence[torch.Tensor],
    ) -> None:
        """Scatter reloaded per-layer tensors where `valid_mask & (dst_indices > 0)` (0-sync on CUDA+Triton)."""
        idx_i64 = dst_indices.to(dtype=torch.int64).contiguous()
        mask_u8 = valid_mask.to(device=idx_i64.device, dtype=torch.uint8).contiguous()
        n_rows = int(idx_i64.numel())
        if n_rows == 0:
            return

        bufs_flat: List[torch.Tensor] = []
        for attr in ("k_buffer", "v_buffer", "k_scale_buffer", "v_scale_buffer"):
            bufs = getattr(pool, attr, None)
            if not bufs:
                continue
            for buf in bufs:
                if isinstance(buf, torch.Tensor):
                    bufs_flat.append(buf)

        if (
            _HAS_TRITON_MASKED_SCATTER
            and idx_i64.is_cuda
            and _masked_scatter_rows_u8_kernel is not None
        ):
            all_triton_ok = True
            for buf, src in zip(bufs_flat, tensors):
                if not (buf.is_cuda and src.is_cuda and buf.is_contiguous() and src.is_contiguous()):
                    all_triton_ok = False
                    break
            if all_triton_ok:
                block_bytes = 1024
                for buf, src in zip(bufs_flat, tensors):
                    buf_u8 = buf.view(int(buf.shape[0]), -1).view(torch.uint8)
                    src_u8 = src.view(n_rows, -1).view(torch.uint8)
                    row_bytes = int(src_u8.shape[1])
                    if row_bytes == 0:
                        continue
                    grid = (n_rows, (row_bytes + block_bytes - 1) // block_bytes)
                    _masked_scatter_rows_u8_kernel[grid](
                        buf_u8,
                        src_u8,
                        idx_i64,
                        mask_u8,
                        n_rows,
                        row_bytes,
                        int(buf_u8.stride(0)),
                        int(src_u8.stride(0)),
                        BLOCK_BYTES=block_bytes,
                    )
                return

        # Fallback (CPU or non-Triton CUDA): compute nonzero ONCE (<= 1 sync instead of 79x).
        eff_mask = (mask_u8 != 0) & (idx_i64 > 0)
        valid_pos = torch.nonzero(eff_mask, as_tuple=False).squeeze(-1)
        if valid_pos.numel() == 0:
            return
        valid_dst = idx_i64.index_select(0, valid_pos)
        for buf, src in zip(bufs_flat, tensors):
            buf.index_copy_(0, valid_dst, src.index_select(0, valid_pos))

    def offload_kv_slabs_async(
        self,
        indices: torch.Tensor,
        *,
        include_full: bool = True,
        include_swa: bool = True,
        slab_pool: Optional[PinnedSlabPool] = None,
        stream: Optional[Any] = None,
    ) -> Optional[SWATailSlabOffload]:
        """Asynchronously offload full and/or SWA KV rows into `PinnedSlabPool` (0 host syncs).

        For asymmetric idle-agent offloading on hybrid models (e.g. Muse-Glimmer 39 SWA + 13
        Global NVFP4), pass `include_full=False, include_swa=True` to keep tiny Global NVFP4
        KV GPU-resident while freeing 160 MB of BF16 SWA KV per idle tool-waiting agent.
        """
        pool = slab_pool if slab_pool is not None else getattr(self, "_pinned_slab_pool", None)
        if pool is None:
            raise RuntimeError("No PinnedSlabPool attached; call attach_pinned_slab_pool() first.")

        full_handle = None
        swa_handle = None
        swa_positions = None

        if include_full:
            full_tensors = self._gather_pool_rows(self.full_kv_pool, indices)
            full_handle = pool.copy_d2h_async(full_tensors, stream=stream)
            if full_handle is None:
                return None

        if include_swa and self.full_to_swa_index_mapping is not None:
            swa_indices = self.full_to_swa_index_mapping[indices]
            # Avoid blocking `torch.any(swa_mask)` host sync: gather only mapped slots via
            # direct nonzero on GPU only if needed, OR when indices are already the active
            # tail window (e.g. last 2048 tokens) clamp slot 0 cleanly on-device.
            swa_positions = swa_indices > 0
            safe_swa_idx = torch.where(swa_positions, swa_indices, torch.zeros_like(swa_indices))
            swa_tensors = self._gather_pool_rows(self.swa_kv_pool, safe_swa_idx)
            swa_handle = pool.copy_d2h_async(swa_tensors, stream=stream)
            if swa_handle is None:
                if full_handle is not None:
                    pool.release(full_handle.slab_ids, event=full_handle.event)
                return None

        return SWATailSlabOffload(
            swa_handle=swa_handle,
            full_handle=full_handle,
            swa_positions=swa_positions,
            num_tokens=int(indices.numel()),
            include_full=bool(include_full),
            include_swa=bool(include_swa),
        )

    def offload_swa_tail_async(
        self,
        tail_full_indices: torch.Tensor,
        *,
        slab_pool: Optional[PinnedSlabPool] = None,
        stream: Optional[Any] = None,
    ) -> Optional[SWATailSlabOffload]:
        """Asymmetric idle-agent offload: offload ONLY SWA tail rows, keep Global KV on GPU."""
        return self.offload_kv_slabs_async(
            tail_full_indices,
            include_full=False,
            include_swa=True,
            slab_pool=slab_pool,
            stream=stream,
        )

    def reload_kv_slabs_async(
        self,
        offload: SWATailSlabOffload,
        dst_indices: torch.Tensor,
        *,
        slab_pool: Optional[PinnedSlabPool] = None,
        stream: Optional[Any] = None,
    ) -> Optional[Any]:
        """Asynchronously restore slabs back into `dst_indices` without racing or corrupting slot 0."""
        pool = slab_pool if slab_pool is not None else getattr(self, "_pinned_slab_pool", None)
        if pool is None:
            raise RuntimeError("No PinnedSlabPool attached; call attach_pinned_slab_pool() first.")
        last_event = None
        device = dst_indices.device
        is_cuda_dev = device.type == "cuda" and torch.cuda.is_available()
        cur_stream = torch.cuda.current_stream() if is_cuda_dev else None

        if offload.full_handle is not None:
            dst_full = [
                torch.empty(shape, dtype=dtype, device=device)
                for shape, dtype, _ in offload.full_handle.tensor_specs
            ]
            ev_full = pool.copy_h2d_async(offload.full_handle, dst_full, stream=stream)
            if is_cuda_dev and ev_full is not None and cur_stream is not None:
                cur_stream.wait_event(ev_full)
                if stream is not None and stream is not cur_stream:
                    for t in dst_full:
                        t.record_stream(cur_stream)
            self._scatter_pool_rows(self.full_kv_pool, dst_indices, dst_full)
            last_event = ev_full

        if offload.swa_handle is not None and self.full_to_swa_index_mapping is not None:
            dst_swa_idx = self.full_to_swa_index_mapping[dst_indices]
            dst_swa = [
                torch.empty(shape, dtype=dtype, device=device)
                for shape, dtype, _ in offload.swa_handle.tensor_specs
            ]
            ev_swa = pool.copy_h2d_async(offload.swa_handle, dst_swa, stream=stream)
            if is_cuda_dev and ev_swa is not None and cur_stream is not None:
                cur_stream.wait_event(ev_swa)
                if stream is not None and stream is not cur_stream:
                    for t in dst_swa:
                        t.record_stream(cur_stream)
            # Strictly mask out unmapped indices (<= 0) so SWA reserved sink slot 0 is NEVER overwritten,
            # without triggering 79x blocking CUDA boolean-mask host syncs.
            valid_mask = dst_swa_idx > 0
            if offload.swa_positions is not None:
                valid_mask = valid_mask & offload.swa_positions.to(device=device)
            self._scatter_pool_rows_masked(
                self.swa_kv_pool, dst_swa_idx, valid_mask, dst_swa
            )
            last_event = ev_swa

        offload.last_h2d_event = last_event
        return last_event

    def release_kv_slabs(
        self,
        offload: SWATailSlabOffload,
        *,
        slab_pool: Optional[PinnedSlabPool] = None,
    ) -> None:
        """Release host slabs held by `offload` back into `PinnedSlabPool` with event fencing."""
        pool = slab_pool if slab_pool is not None else getattr(self, "_pinned_slab_pool", None)
        if pool is None:
            return
        fence_ev = getattr(offload, "last_h2d_event", None)
        if offload.full_handle is not None:
            pool.release(
                offload.full_handle.slab_ids,
                event=fence_ev if fence_ev is not None else offload.full_handle.event,
            )
        if offload.swa_handle is not None:
            pool.release(
                offload.swa_handle.slab_ids,
                event=fence_ev if fence_ev is not None else offload.swa_handle.event,
            )
