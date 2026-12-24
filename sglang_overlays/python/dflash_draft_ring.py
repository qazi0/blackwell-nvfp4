"""A per-request ring of draft KV rows for an all-sliding-window DFLASH draft.

The draft reads only the last ``window_left + 1`` positions, and a position's
draft KV depends on its own target hidden state alone, so each request keeps
``rows_per_req`` rows per DCP rank, the window plus a verify block:

    local row(req, pos) = 1 + req * rows_per_req + (pos // dcp) % rows_per_req
    loc(req, pos)       = local row * dcp + pos % dcp

``loc % dcp`` stays the owner rank, so the draft pool's sharded writers work
unchanged. Row 0 takes the writes no window reads. ``DFlashDraftKVRing.locs``,
``dflash_ring_block_locs`` and ``mla_window_sparse_indices(ring_rows_per_req=)``
compute this layout and change together.

``min_pos`` floors each request's window at its prefix-cache hit, whose draft
KV the ring never had.

An MHA draft reads its keys through a page table, which has no per-request
start. Its ring is paged instead: ``sink_rows = page_size``, ``rows_per_req`` a
whole number of pages, no DCP, and positions taken relative to ``min_pos``, so
the draft attends ``seq_len - min_pos`` keys from page ``j`` at ring page
``1 + req * pages_per_req + j % pages_per_req``.

Under PD disaggregation prefill sends a request's last window of ring rows
(``transfer_rows``, positionally matched like the SWA_RING state) and its
``min_pos`` row; a decode rank keeps the positions it owns. A paged ring sends
its request's whole row block in ring order instead: decode learns the floor
its rows are relative to only from that transfer.
"""

import array
import collections
from contextlib import nullcontext
from dataclasses import dataclass
import hashlib
import os
import threading
from typing import Any, Callable, Dict, Hashable, List, Optional, Tuple

import numpy as np
import torch

from sglang.kernels.ops.speculative.dflash_ring_locs import dflash_ring_block_locs
from sglang.srt.arg_groups.choices import DFLASH_MLA_ONLY_DRAFT_BACKENDS
from sglang.srt.runtime_context import (
    get_parallel,
    get_platform,
    get_schedule,
    get_spec,
)

DFLASH_MHA_RING_DRAFT_BACKENDS = ("trtllm_mha", "fa3", "fa4")


def dflash_dcp_mla_draft_backend() -> str:
    """The draft backend of a DFLASH MLA draft under DCP; on gfx950, triton's
    rank-local MLA window verify."""
    return "triton" if get_platform().is_gfx95 else "cutedsl_mla"


def dflash_draft_reads_rows_by_position(
    draft_backend: Optional[str], dcp_size: int
) -> bool:
    """Whether an MLA draft on ``draft_backend`` reads its ``req_to_token`` rows by
    absolute position, as the MLA-only backends do."""
    return draft_backend in DFLASH_MLA_ONLY_DRAFT_BACKENDS or (
        dcp_size > 1 and draft_backend == dflash_dcp_mla_draft_backend()
    )


def draft_kv_ring_unsupported_reason(
    load_draft_hf_config: Callable[[], Any],
    *,
    draft_backend: Optional[str],
    page_size: Optional[int] = None,
    disaggregation_mode: str = "null",
    disaggregation_transfer_backend: str = "mooncake",
    disaggregation_decode_host_receive_threshold: float = 1.0,
    enable_unified_memory: bool = False,
    dcp_size: int = 1,
    attn_cp_size: int = 1,
    enable_cp_tp_group_sharing: bool = False,
    enable_dp_attention: bool = False,
    draft_window_size: Optional[int] = None,
    is_cuda: bool = True,
) -> Optional[str]:
    """Why a ring cannot serve this draft, or None. Loads the draft config only
    once the launch flags allow a ring."""
    if disaggregation_mode != "null" and disaggregation_transfer_backend not in (
        "mooncake",
        "nixl",
    ):
        return (
            f"the {disaggregation_transfer_backend} PD transfer backend does not "
            "send the ring"
        )
    if disaggregation_decode_host_receive_threshold < 1:
        return "decode host KV buffering receives only SWA state"
    if enable_unified_memory:
        return "--enable-unified-memory places the draft KV in the target's pool"
    if draft_backend in DFLASH_MHA_RING_DRAFT_BACKENDS:
        return _mha_ring_unsupported_reason(
            load_draft_hf_config,
            draft_backend=draft_backend,
            page_size=page_size,
            disaggregation_mode=disaggregation_mode,
            dcp_size=dcp_size,
            attn_cp_size=attn_cp_size,
            enable_cp_tp_group_sharing=enable_cp_tp_group_sharing,
            enable_dp_attention=enable_dp_attention,
            draft_window_size=draft_window_size,
            is_cuda=is_cuda,
        )
    if not dflash_draft_reads_rows_by_position(draft_backend, dcp_size):
        return f"draft backend {draft_backend!r} has no window index path"
    if draft_window_size is not None:
        return "--speculative-draft-window-size keeps the compact draft table"

    from sglang.srt.configs.model_config import mla_attention_dcp_size
    from sglang.srt.speculative.dflash_utils import (
        get_dflash_layer_types,
        parse_dflash_draft_config,
    )

    draft_hf_config = load_draft_hf_config()
    if not parse_dflash_draft_config(draft_hf_config=draft_hf_config).is_mla:
        return "the draft is not MLA"
    layer_types = get_dflash_layer_types(draft_hf_config)
    if not layer_types or any(t != "sliding_attention" for t in layer_types):
        return f"not every draft layer is sliding_attention ({layer_types})"
    if dcp_size > 1 and (
        mla_attention_dcp_size(draft_hf_config, dcp_size=dcp_size, is_nextn=True)
        != dcp_size
    ):
        return "the draft does not run DCP, so its rows are not DCP-collapsed"
    return None


def _mha_ring_unsupported_reason(
    load_draft_hf_config: Callable[[], Any],
    *,
    draft_backend: str,
    page_size: Optional[int],
    disaggregation_mode: str,
    dcp_size: int,
    attn_cp_size: int,
    enable_cp_tp_group_sharing: bool,
    enable_dp_attention: bool,
    draft_window_size: Optional[int],
    is_cuda: bool,
) -> Optional[str]:
    if not is_cuda:
        return f"draft backend {draft_backend!r} reads a paged ring only on CUDA"
    if draft_backend == "trtllm_mha" and page_size is not None and page_size > 128:
        return f"trtllm_mha splits {page_size}-token pages into 64-token kernel pages"
    if dcp_size > 1:
        return "an MHA draft's ring has no context-parallel layout"
    # Under CP-TP group sharing the draft runs plain TP over the CP group
    # (draft_attn_parallel_group), and a PD prefill pairs CP rank r with decode
    # TP rank r, so its ring rows hold the head shard a TP decode's ring holds.
    if attn_cp_size > 1 and not (
        enable_cp_tp_group_sharing and disaggregation_mode == "prefill"
    ):
        return (
            "an MHA draft's ring has no context-parallel layout outside a "
            "CP-TP group-sharing PD prefill"
        )
    if enable_dp_attention:
        return "an MHA draft's ring is not supported with DP attention"
    if draft_window_size is not None:
        return "--speculative-draft-window-size keeps its own compact draft table"

    from sglang.srt.speculative.dflash_utils import (
        get_dflash_layer_types,
        parse_dflash_draft_config,
    )

    draft_hf_config = load_draft_hf_config()
    layer_types = get_dflash_layer_types(draft_hf_config)
    if not layer_types or any(t != "sliding_attention" for t in layer_types):
        return f"not every draft layer is sliding_attention ({layer_types})"
    if parse_dflash_draft_config(draft_hf_config=draft_hf_config).is_mla:
        return f"draft backend {draft_backend!r} does not serve an MLA draft"
    return None


def draft_kv_ring_is_paged(draft_hf_config) -> bool:
    from sglang.srt.speculative.dflash_utils import parse_dflash_draft_config

    return not parse_dflash_draft_config(draft_hf_config=draft_hf_config).is_mla


def draft_kv_ring_rows_per_req(
    *, window_left: int, block_size: int, dcp_size: int
) -> int:
    """Rows per request per DCP rank: a window plus one verify block, plus one
    row so the block never lands on a key the window still reads."""
    span = window_left + 1 + block_size
    return -(-span // dcp_size) + 1


def draft_kv_ring_paged_rows_per_req(
    *, window_left: int, block_size: int, page_size: int
) -> int:
    """A spare page keeps a mid-page read from aliasing the verify block."""
    span = window_left + 1 + block_size
    return (-(-span // page_size) + 1) * page_size


def draft_kv_ring_rows_per_req_from_config(draft_hf_config) -> int:
    """For this launch's draft, block size and DCP; the draft pool's size and
    the ring's locs both take it from here."""
    from sglang.srt.speculative.dflash_utils import (
        get_dflash_attention_sliding_window_size,
    )

    window_left = get_dflash_attention_sliding_window_size(draft_hf_config)
    from sglang.srt.runtime_context import max_speculative_num_draft_tokens

    block_size = int(
        max_speculative_num_draft_tokens() or get_spec().speculative_num_draft_tokens
    )
    if draft_kv_ring_is_paged(draft_hf_config):
        return draft_kv_ring_paged_rows_per_req(
            window_left=window_left,
            block_size=block_size,
            page_size=int(get_schedule().page_size),
        )
    return draft_kv_ring_rows_per_req(
        window_left=window_left,
        block_size=block_size,
        dcp_size=get_parallel().attn_dcp_size,
    )


def draft_kv_ring_pool_rows(
    *, req_to_token_rows: int, rows_per_req: int, page_size: int
) -> int:
    rows = 1 + req_to_token_rows * rows_per_req
    return -(-rows // page_size) * page_size


def draft_kv_ring_pool_rows_from_config(
    draft_hf_config, *, req_to_token_rows: int, page_size: int
) -> int:
    """The target's budget charge and the draft's allocation both size the
    ring pool here."""
    return draft_kv_ring_pool_rows(
        req_to_token_rows=req_to_token_rows,
        rows_per_req=draft_kv_ring_rows_per_req_from_config(draft_hf_config),
        page_size=page_size,
    )


class DFlashDraftKVRing:
    def __init__(
        self,
        *,
        rows_per_req: int,
        dcp_size: int,
        req_to_token_rows: int,
        device: torch.device,
        window_left: int,
        dcp_rank: int,
        pool,
        page_size: Optional[int] = None,
    ):
        self.rows_per_req = rows_per_req
        self.dcp_size = dcp_size
        self.window_left = window_left
        self.dcp_rank = dcp_rank
        self.pool = pool
        self.paged = page_size is not None
        self.sink_rows = page_size if self.paged else 1
        if self.paged:
            if dcp_size != 1 or rows_per_req % page_size != 0:
                raise ValueError(
                    f"A paged DFLASH draft KV ring needs DCP 1 and whole pages, got "
                    f"dcp={dcp_size}, rows_per_req={rows_per_req}, page={page_size}."
                )
            self.pages_per_req = rows_per_req // page_size
        # Positions a ring holds without wrapping onto each other.
        self.span = rows_per_req * dcp_size
        # PD writes min_pos rows remotely; Mooncake's NVLink transport only
        # reaches memory from the KV pools' cuMemCreate pool.
        mem_pool = pool.maybe_get_custom_mem_pool()
        with torch.cuda.use_mem_pool(mem_pool) if mem_pool else nullcontext():
            self.min_pos = torch.zeros(
                req_to_token_rows, dtype=torch.int32, device=device
            )
        # The req_generation each slot's floor was recorded at.
        self._floor_generation = torch.full((req_to_token_rows,), -1, dtype=torch.int64)
        # Zero-sync CPU mirror of `min_pos` so DraftRingSnapshotCache reads exact
        # paged ring floors without any blocking GPU-to-CPU synchronization.
        self._min_pos_cpu = torch.zeros(req_to_token_rows, dtype=torch.int32)

    def get_min_pos_cpu(self, req_pool_idx: int) -> int:
        """Return the current floor `min_pos[req_pool_idx]` from the CPU mirror (0 D2H sync)."""
        return int(self._min_pos_cpu[int(req_pool_idx)].item())

    def locs(
        self, req_pool_indices: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        """Ring locs of ``positions``, ``req_pool_indices`` given per row."""
        positions = positions.to(torch.int64)
        if self.paged:
            positions = positions - self.min_pos[req_pool_indices].to(torch.int64)
        local = (
            self.sink_rows
            + req_pool_indices.to(torch.int64) * self.rows_per_req
            + torch.remainder(positions // self.dcp_size, self.rows_per_req)
        )
        return local * self.dcp_size + torch.remainder(positions, self.dcp_size)

    def block_locs(
        self, req_pool_indices: torch.Tensor, positions: torch.Tensor, block_size: int
    ) -> torch.Tensor:
        """Ring locs of a draft block: ``block_size`` positions per request, in
        one launch (bitwise equal to ``locs`` on the repeated indices)."""
        if self.paged:
            positions = (
                positions.reshape(-1, block_size)
                - self.min_pos[req_pool_indices].to(positions.dtype)[:, None]
            ).reshape(-1)
        locs = dflash_ring_block_locs(
            req_pool_indices,
            positions,
            block_size=block_size,
            rows_per_req=self.rows_per_req,
            dcp_size=self.dcp_size,
        )
        # The kernel's sink is one row.
        return locs + (self.sink_rows - 1) if self.paged else locs

    def warm_block_locs(self, max_bs: int, block_size: int) -> None:
        device = self.min_pos.device
        req_pool_indices = torch.zeros(max_bs, dtype=torch.int64, device=device)
        positions = torch.zeros(max_bs * block_size, dtype=torch.int64, device=device)
        # Precompile every batch size to avoid first-request JIT stalls.
        for bs in range(1, max_bs + 1):
            self.block_locs(
                req_pool_indices[:bs], positions[: bs * block_size], block_size
            )

    def relative_seq_lens(
        self, req_pool_indices: torch.Tensor, seq_lens: torch.Tensor
    ) -> torch.Tensor:
        rel = seq_lens - self.min_pos[req_pool_indices].to(seq_lens.dtype)
        # A padded row's slot may carry another request's floor.
        return torch.clamp_min(rel, 0)

    def fill_page_table(
        self,
        req_pool_indices: torch.Tensor,
        page_cols: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        # page_cols is arange(out.shape[1]) % pages_per_req in int32.
        base = req_pool_indices.to(torch.int32) * self.pages_per_req + 1
        torch.add(page_cols, base[:, None], out=out)

    def extend_locs(
        self,
        *,
        req_pool_indices: torch.Tensor,
        positions: torch.Tensor,
        extend_lens: torch.Tensor,
        seq_ends: torch.Tensor,
    ) -> torch.Tensor:
        """Ring locs for one extend's tokens (request-major); a chunk longer than
        the ring keeps only its last ``span`` positions, the rest go to row 0."""
        num_tokens = int(positions.numel())
        req_of_token = torch.repeat_interleave(
            req_pool_indices.to(torch.int64), extend_lens, output_size=num_tokens
        )
        end_of_token = torch.repeat_interleave(
            seq_ends.to(torch.int64), extend_lens, output_size=num_tokens
        )
        locs = self.locs(req_of_token, positions)
        keep = positions.to(torch.int64) >= end_of_token - self.span
        return torch.where(keep, locs, torch.zeros_like(locs))

    def record_floors(self, reqs, prefix_lens, req_generation: torch.Tensor) -> None:
        """Sets a slot's floor on the first extend after the slot is allocated;
        ``req_generation`` is the req pool's per-slot allocation count."""
        slots = torch.tensor([req.kv.req_pool_idx for req in reqs], dtype=torch.int64)
        generation = req_generation[slots]
        fresh = self._floor_generation[slots] != generation
        if not bool(fresh.any()):
            return
        slots = slots[fresh]
        self._floor_generation[slots] = generation[fresh]
        floors = torch.tensor([int(p) for p in prefix_lens], dtype=torch.int32)[fresh]
        self._min_pos_cpu[slots] = floors
        device = self.min_pos.device
        self.min_pos[slots.to(device, non_blocking=True)] = floors.to(
            device, non_blocking=True
        )

    def transfer_rows(self, req_pool_idx: int, seq_len: int) -> np.ndarray:
        """This rank's ring rows of the last window before ``seq_len``, in
        position order; row 0 (the sink) for a position another rank owns. A
        paged ring sends its whole block because decode learns its floor on
        transfer."""
        if self.paged:
            start = self.sink_rows + req_pool_idx * self.rows_per_req
            return np.arange(start, start + self.rows_per_req, dtype=np.int32)
        positions = torch.arange(
            max(0, seq_len - self.window_left - 1), seq_len, dtype=torch.int64
        )
        rows = self.locs(torch.full_like(positions, req_pool_idx), positions)
        rows = rows // self.dcp_size
        rows[positions % self.dcp_size != self.dcp_rank] = 0
        return rows.to(torch.int32).numpy()

    def reset_floor(self, req_pool_idx: int, seq_len: int) -> None:
        """PD decode, only for a request no transfer sends a floor to: prefill's
        remote write must be the floor's only writer."""
        self._min_pos_cpu[int(req_pool_idx)] = int(seq_len)
        self.min_pos[req_pool_idx].fill_(seq_len)

    def ring_buf_infos(self) -> Tuple[List[int], List[int], List[int]]:
        """The draft pool's buffers with one item per ring row."""
        ptrs, lens, item_lens = self.pool.get_contiguous_buf_infos()
        return ptrs, lens, [n // self.pool.page_size for n in item_lens]

    def floor_buf_infos(self) -> Tuple[List[int], List[int], List[int]]:
        """``min_pos`` with one item per req pool row."""
        return (
            [self.min_pos.data_ptr()],
            [self.min_pos.nbytes],
            [self.min_pos.element_size()],
        )


@dataclass
class _DraftRingSnapshotEntry:
    slot_idx: int
    prefix_len: int
    min_pos: int
    pinned: bool
    paged: bool
    row_count: int
    tensor_specs: Tuple[Tuple[Tuple[int, ...], torch.dtype, int], ...]
    event: Optional[Any] = None
    restore_event: Optional[Any] = None


class DraftRingSnapshotCache:
    """Pinned host-RAM snapshot cache for `DFlashDraftKVRing` across multi-turn prefixes.

    Solves the multi-turn DFlash-2 draft KV floor drop: without persistence, returning
    to a cached turn sets `ring.min_pos = prefix_len`, truncating the draft model's
    context to 0 tokens (`alpha` drops from 6-8 down to ~2 on the first verify rounds).

    Key design guarantees:
      - Preallocated contiguous pinned host slab arena (zero lazy `cudaHostAlloc`).
      - Async D2H save and H2D restore with optional CUDA event chaining (zero host sync).
      - Updates BOTH `ring.min_pos[req_pool_idx]` AND `ring._floor_generation[req_pool_idx]`
        on restore so `DFlashDraftKVRing.record_floors()` never clobbers the restored window.
      - LRU eviction with explicit checkpoint pinning (`pin=True`) for shared system
        prompts and `<|eot|>` multi-agent prefix checkpoints.
    """

    def __init__(
        self,
        *,
        max_snapshots: int = 256,
        bytes_per_snapshot: int,
        pin_memory: Optional[bool] = None,
    ) -> None:
        if max_snapshots <= 0 or bytes_per_snapshot <= 0:
            raise ValueError(
                f"max_snapshots ({max_snapshots}) and bytes_per_snapshot ({bytes_per_snapshot}) "
                "must be positive."
            )
        self.max_snapshots = int(max_snapshots)
        self.bytes_per_snapshot = int(bytes_per_snapshot)
        use_pin = torch.cuda.is_available() if pin_memory is None else bool(pin_memory)
        self.pinned = False
        if use_pin:
            try:
                self._arena = torch.empty(
                    (self.max_snapshots, self.bytes_per_snapshot),
                    dtype=torch.uint8,
                    pin_memory=True,
                )
                self.pinned = True
            except Exception:
                self._arena = torch.empty(
                    (self.max_snapshots, self.bytes_per_snapshot), dtype=torch.uint8
                )
        else:
            self._arena = torch.empty(
                (self.max_snapshots, self.bytes_per_snapshot), dtype=torch.uint8
            )

        self._lock = threading.Lock()
        self._free_slots: collections.deque[int] = collections.deque(
            range(self.max_snapshots)
        )
        self._entries: collections.OrderedDict[Hashable, _DraftRingSnapshotEntry] = (
            collections.OrderedDict()
        )
        self._slot_events: Dict[int, Any] = {}
        self._in_flight_keys: set[Hashable] = set()
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    @classmethod
    def estimate_snapshot_bytes(cls, ring: DFlashDraftKVRing) -> int:
        """Compute exact byte footprint of one request's draft ring rows across all layers."""
        pool = ring.pool
        total = 0
        for attr in ("k_buffer", "v_buffer", "k_scale_buffer", "v_scale_buffer"):
            bufs = getattr(pool, attr, None)
            if not bufs:
                continue
            for buf in bufs:
                if isinstance(buf, torch.Tensor) and buf.ndim >= 1:
                    row_elems = int(buf.numel() // max(1, int(buf.shape[0])))
                    total += ring.rows_per_req * row_elems * int(buf.element_size())
        return max(total, 1)

    @classmethod
    def from_env(
        cls,
        ring: Optional[DFlashDraftKVRing],
    ) -> Optional["DraftRingSnapshotCache"]:
        """Instantiate from `BLACKWELL_NVFP4_DRAFT_RING_SNAPSHOTS=1` (default OFF)."""
        if ring is None or os.environ.get("BLACKWELL_NVFP4_DRAFT_RING_SNAPSHOTS", "0") != "1":
            return None
        max_snaps = int(os.environ.get("BLACKWELL_NVFP4_DRAFT_RING_MAX_SNAPSHOTS", "256"))
        return cls(
            max_snapshots=max_snaps,
            bytes_per_snapshot=cls.estimate_snapshot_bytes(ring),
        )

    @staticmethod
    def _ring_row_slice(
        ring: DFlashDraftKVRing, req_pool_idx: int
    ) -> slice:
        start = ring.sink_rows + int(req_pool_idx) * ring.rows_per_req
        return slice(start, start + ring.rows_per_req)

    @staticmethod
    def _iter_pool_buffers(pool: Any) -> List[torch.Tensor]:
        out: List[torch.Tensor] = []
        for attr in ("k_buffer", "v_buffer", "k_scale_buffer", "v_scale_buffer"):
            bufs = getattr(pool, attr, None)
            if not bufs:
                continue
            for buf in bufs:
                if isinstance(buf, torch.Tensor):
                    out.append(buf)
        return out

    def _acquire_slot_locked(self, key: Hashable) -> Tuple[Optional[int], Optional[Any]]:
        if key in self._entries:
            existing = self._entries.pop(key)
            pending = existing.restore_event or existing.event or self._slot_events.pop(existing.slot_idx, None)
            return existing.slot_idx, pending
        if self._free_slots:
            sid = self._free_slots.popleft()
            return sid, self._slot_events.pop(sid, None)
        # Evict oldest unpinned entry (LRU order).
        for cand_key, cand_entry in list(self._entries.items()):
            if not cand_entry.pinned:
                del self._entries[cand_key]
                self._evictions += 1
                pending = cand_entry.restore_event or cand_entry.event or self._slot_events.pop(cand_entry.slot_idx, None)
                return cand_entry.slot_idx, pending
        return None, None

    @staticmethod
    def _extract_prefix_tokens(req: Any, pre_len_i: int) -> Optional[List[int]]:
        """Extract exact first `pre_len_i` tokens from a stock SGLang Req (prompt or prompt+output)."""
        for attr in ("origin_input_ids_unpadded", "origin_input_ids", "fill_ids"):
            cand = getattr(req, attr, None)
            if cand is not None and len(cand) >= pre_len_i:
                if isinstance(cand, torch.Tensor):
                    return cand[:pre_len_i].detach().to("cpu").view(-1).tolist()
                return [int(x) for x in cand[:pre_len_i]]
        # Turn-end snapshots (prefix_len = len(origin_input_ids) + len(output_ids)):
        # concatenate prompt + generated output IDs so Turn-1 save matches Turn-2 restore.
        out_ids = getattr(req, "output_ids", None)
        if out_ids:
            for attr in ("origin_input_ids_unpadded", "origin_input_ids"):
                base = getattr(req, attr, None)
                if base is not None and (len(base) + len(out_ids)) >= pre_len_i:
                    need_out = pre_len_i - len(base)
                    base_list = (
                        base.detach().to("cpu").view(-1).tolist()
                        if isinstance(base, torch.Tensor)
                        else [int(x) for x in base]
                    )
                    if need_out <= 0:
                        return base_list[:pre_len_i]
                    out_slice = (
                        out_ids[:need_out].detach().to("cpu").view(-1).tolist()
                        if isinstance(out_ids, torch.Tensor)
                        else [int(x) for x in out_ids[:need_out]]
                    )
                    return base_list + out_slice
        return None

    @staticmethod
    def default_prefix_key(req: Any, prefix_len: int) -> Optional[Hashable]:
        """Derive a collision-free, eviction-stable cross-turn prefix cache key from a stock SGLang Req.

        Priority:
          1. Explicit `req.prefix_cache_hash` if present.
          2. Full-prefix BLAKE2b-128 digest of the first `prefix_len` token IDs
             (memoized on `req.last_node` for O(1) repeated lookups while surviving
             GPU RadixCache eviction and re-insertion with new TreeNode IDs).
        Never keys by ephemeral `last_node.id` or `req.rid`.
        """
        pre_len_i = int(prefix_len)
        if pre_len_i <= 0:
            return None
        prefix_hash = getattr(req, "prefix_cache_hash", None)
        if prefix_hash is not None:
            return (prefix_hash, pre_len_i)

        last_node = getattr(req, "last_node", None)
        if last_node is not None:
            memo = getattr(last_node, "_bw_ring_prefix_digests", None)
            if isinstance(memo, dict):
                cached_key = memo.get(pre_len_i)
                if cached_key is not None:
                    return cached_key

        seq = DraftRingSnapshotCache._extract_prefix_tokens(req, pre_len_i)
        if seq is None:
            return None
        arr_code = "q" if array.array("q").itemsize == 8 else "l"
        digest = hashlib.blake2b(
            array.array(arr_code, (int(x) for x in seq)).tobytes(), digest_size=16
        ).digest()
        key = ("tok_blake2b", digest, pre_len_i)
        if last_node is not None:
            try:
                memo = getattr(last_node, "_bw_ring_prefix_digests", None)
                if not isinstance(memo, dict):
                    memo = {}
                    setattr(last_node, "_bw_ring_prefix_digests", memo)
                memo[pre_len_i] = key
            except Exception:
                pass
        return key

    def save_snapshot(
        self,
        key: Hashable,
        ring: DFlashDraftKVRing,
        req_pool_idx: int,
        *,
        prefix_len: int,
        min_pos: Optional[int] = None,
        pin: bool = False,
        stream: Optional[Any] = None,
    ) -> bool:
        """Asynchronously snapshot `req_pool_idx`'s draft ring rows into pinned host RAM.

        When `stream` differs from the current CUDA stream, stages the static ring slices
        into a contiguous device temporary on `cur_stream` before launching async D2H on
        `stream` (protected via `record_stream`), so reusing or freeing `req_pool_idx` on
        `cur_stream` immediately after return can never race with the in-flight D2H copy.
        """
        row_sl = self._ring_row_slice(ring, req_pool_idx)
        pool_bufs = self._iter_pool_buffers(ring.pool)
        if not pool_bufs:
            return False

        specs: List[Tuple[Tuple[int, ...], torch.dtype, int]] = []
        src_views: List[torch.Tensor] = []
        total_bytes = 0
        has_cuda = False
        first_cuda_dev = None
        for buf in pool_bufs:
            sub = buf[row_sl]
            if not sub.is_contiguous():
                sub = sub.contiguous()
            nbytes = int(sub.numel() * sub.element_size())
            specs.append((tuple(sub.shape), sub.dtype, nbytes))
            src_views.append(sub.view(-1).view(torch.uint8))
            total_bytes += nbytes
            if sub.is_cuda:
                has_cuda = True
                if first_cuda_dev is None:
                    first_cuda_dev = sub.device

        if total_bytes > self.bytes_per_snapshot:
            raise ValueError(
                f"Snapshot requires {total_bytes} bytes > bytes_per_snapshot ({self.bytes_per_snapshot})."
            )

        with self._lock:
            if key in self._in_flight_keys:
                return False
            slot_idx, pending_slot_ev = self._acquire_slot_locked(key)
            if slot_idx is None:
                return False
            self._in_flight_keys.add(key)

        try:
            # Save exact ring.min_pos[req_pool_idx] from CPU mirror (zero D2H sync) so
            # paged ring `(pos - min_pos) % rows_per_req` indexing stays 100% intact across turns.
            if min_pos is not None:
                saved_min_pos = int(min_pos)
            elif hasattr(ring, "get_min_pos_cpu"):
                saved_min_pos = int(ring.get_min_pos_cpu(req_pool_idx))
            elif hasattr(ring, "_min_pos_cpu"):
                saved_min_pos = int(ring._min_pos_cpu[int(req_pool_idx)].item())
            else:
                saved_min_pos = max(0, int(prefix_len) - int(ring.window_left))

            slot_buf = self._arena[slot_idx]
            event = None
            if has_cuda and torch.cuda.is_available():
                cur_stream = torch.cuda.current_stream()
                copy_stream = stream if stream is not None else cur_stream
                if copy_stream is not cur_stream:
                    # Stage static ring rows into a contiguous GPU temp on cur_stream so
                    # immediate static ring slot reuse on cur_stream is 100% race-free.
                    staging = torch.empty((total_bytes,), dtype=torch.uint8, device=first_cuda_dev)
                    off = 0
                    for src in src_views:
                        n = int(src.numel())
                        staging[off : off + n].copy_(src, non_blocking=True)
                        off += n
                    copy_stream.wait_stream(cur_stream)
                    if pending_slot_ev is not None:
                        copy_stream.wait_event(pending_slot_ev)
                    with torch.cuda.stream(copy_stream):
                        staging.record_stream(copy_stream)
                        slot_buf[:total_bytes].copy_(staging, non_blocking=self.pinned)
                        event = torch.cuda.Event()
                        event.record(copy_stream)
                else:
                    if pending_slot_ev is not None:
                        copy_stream.wait_event(pending_slot_ev)
                    off = 0
                    for src in src_views:
                        n = int(src.numel())
                        slot_buf[off : off + n].copy_(src, non_blocking=self.pinned)
                        off += n
                    event = torch.cuda.Event()
                    event.record(copy_stream)
            else:
                if pending_slot_ev is not None and hasattr(pending_slot_ev, "synchronize"):
                    pending_slot_ev.synchronize()
                off = 0
                for src in src_views:
                    n = int(src.numel())
                    slot_buf[off : off + n].copy_(src, non_blocking=False)
                    off += n

            entry = _DraftRingSnapshotEntry(
                slot_idx=slot_idx,
                prefix_len=int(prefix_len),
                min_pos=saved_min_pos,
                pinned=bool(pin),
                paged=bool(ring.paged),
                row_count=int(ring.rows_per_req),
                tensor_specs=tuple(specs),
                event=event,
            )
            with self._lock:
                self._entries[key] = entry
                self._entries.move_to_end(key)
                if event is not None:
                    self._slot_events[slot_idx] = event
                self._in_flight_keys.discard(key)
            return True
        except Exception:
            with self._lock:
                self._in_flight_keys.discard(key)
                self._free_slots.append(slot_idx)
            raise

    def restore_snapshot(
        self,
        key: Hashable,
        ring: DFlashDraftKVRing,
        req_pool_idx: int,
        *,
        req_generation: Optional[torch.Tensor] = None,
        stream: Optional[Any] = None,
    ) -> bool:
        """Restore a cached draft ring snapshot into `req_pool_idx` and preserve its floor.

        Sets BOTH `ring.min_pos[req_pool_idx]` AND `ring._floor_generation[req_pool_idx]`
        (when `req_generation` is passed) so a subsequent `ring.record_floors()` call
        recognizes the slot as already initialized and does not overwrite `min_pos`
        back to `prefix_len`.
        """
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self._misses += 1
                return False
            self._entries.move_to_end(key)
            self._hits += 1

        row_sl = self._ring_row_slice(ring, req_pool_idx)
        pool_bufs = self._iter_pool_buffers(ring.pool)
        if len(pool_bufs) != len(entry.tensor_specs):
            return False

        slot_buf = self._arena[entry.slot_idx]
        has_cuda = any(buf.is_cuda for buf in pool_bufs)

        def _do_restore() -> None:
            off = 0
            for buf, (shape, dtype, nbytes) in zip(pool_bufs, entry.tensor_specs):
                dst = buf[row_sl]
                if tuple(dst.shape) != shape or dst.dtype != dtype:
                    raise ValueError(
                        f"Draft ring buffer mismatch on restore: {tuple(dst.shape)} {dst.dtype} "
                        f"vs snapshot {shape} {dtype}"
                    )
                if dst.is_contiguous():
                    dst.view(-1).view(torch.uint8).copy_(
                        slot_buf[off : off + nbytes], non_blocking=self.pinned
                    )
                else:
                    tmp = (
                        slot_buf[off : off + nbytes]
                        .view(dtype)
                        .view(shape)
                        .to(dst.device, non_blocking=self.pinned)
                    )
                    dst.copy_(tmp, non_blocking=self.pinned)
                off += nbytes

        if has_cuda and torch.cuda.is_available():
            cur_stream = torch.cuda.current_stream()
            copy_stream = stream if stream is not None else cur_stream
            if copy_stream is not cur_stream:
                copy_stream.wait_stream(cur_stream)
            if entry.event is not None:
                copy_stream.wait_event(entry.event)
            with torch.cuda.stream(copy_stream):
                _do_restore()
                restore_ev = torch.cuda.Event()
                restore_ev.record(copy_stream)
            if copy_stream is not cur_stream:
                cur_stream.wait_stream(copy_stream)
            with self._lock:
                entry.restore_event = restore_ev
                self._slot_events[entry.slot_idx] = restore_ev
        else:
            _do_restore()

        slot = int(req_pool_idx)
        restored_floor = max(0, min(entry.min_pos, entry.prefix_len))
        ring.min_pos[slot] = restored_floor
        if hasattr(ring, "_min_pos_cpu"):
            ring._min_pos_cpu[slot] = restored_floor
        if req_generation is not None:
            ring._floor_generation[slot] = req_generation[slot]
        return True

    def restore_batch(
        self,
        reqs: Any,
        prefix_lens: Any,
        ring: DFlashDraftKVRing,
        req_generation: torch.Tensor,
        *,
        key_fn: Optional[Callable[[Any, int], Optional[Hashable]]] = None,
        stream: Optional[Any] = None,
    ) -> int:
        """Restore snapshots for all cache-hit requests in an extend batch before `record_floors`."""
        restored = 0
        for req, pre_len in zip(reqs, prefix_lens):
            pre_len_i = int(pre_len)
            if pre_len_i <= 0:
                continue
            if key_fn is not None:
                key = key_fn(req, pre_len_i)
            else:
                key = self.default_prefix_key(req, pre_len_i)
            if key is None:
                continue
            slot = int(req.kv.req_pool_idx)
            if self.restore_snapshot(
                key,
                ring,
                slot,
                req_generation=req_generation,
                stream=stream,
            ):
                restored += 1
        return restored

    def pin(self, key: Hashable) -> bool:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return False
            entry.pinned = True
            return True

    def unpin(self, key: Hashable) -> bool:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return False
            entry.pinned = False
            return True

    def evict(self, key: Hashable) -> bool:
        with self._lock:
            entry = self._entries.pop(key, None)
            if entry is None:
                return False
            pending = entry.restore_event or entry.event
            if pending is not None:
                self._slot_events[entry.slot_idx] = pending
            self._free_slots.append(entry.slot_idx)
            return True

    def __contains__(self, key: Hashable) -> bool:
        with self._lock:
            return key in self._entries

    def stats(self) -> Dict[str, int]:
        with self._lock:
            pinned_count = sum(1 for e in self._entries.values() if e.pinned)
            return {
                "capacity": self.max_snapshots,
                "entries": len(self._entries),
                "pinned": pinned_count,
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
                "bytes_per_snapshot": self.bytes_per_snapshot,
            }
