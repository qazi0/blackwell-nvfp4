"""AOT GPU DFlash-2 Best-First Tree Extractor + Mask Expansion Helper.

Calls `torch.ops.blackwell_nvfp4.extract_dflash_tree` (compiled AOT in `_C`) so
server startup triggers zero runtime `torch.utils.cpp_extension.load_inline`.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _expand_tree_mask_kernel(
        local_mask_ptr,
        prefix_lens_ptr,
        row_bases_ptr,
        out_mask_ptr,
        V: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        b = tl.program_id(0)
        r = tl.program_id(1)
        tile_c = tl.program_id(2)

        p_len = tl.load(prefix_lens_ptr + b).to(tl.int64)
        row_width = p_len + V
        c_offs = tile_c.to(tl.int64) * BLOCK_C + tl.arange(0, BLOCK_C)
        in_row = c_offs < row_width
        if tl.sum(in_row.to(tl.int32)) == 0:
            return

        base = tl.load(row_bases_ptr + b) + r.to(tl.int64) * row_width
        is_prefix = c_offs < p_len
        local_col = tl.where(is_prefix, 0, c_offs - p_len)
        local_val = tl.load(
            local_mask_ptr + ((b * V + r) * V) + local_col,
            mask=(~is_prefix) & in_row,
            other=0,
        ).to(tl.int1)
        val = tl.where(is_prefix, True, local_val)
        tl.store(out_mask_ptr + base + c_offs, val, mask=in_row)


def expand_tree_mask_fallback(
    local_mask: torch.Tensor,
    prefix_lens_cpu: Sequence[int],
    verify_width: int,
) -> torch.Tensor:
    """Pure-PyTorch fallback for expanding [bs, V, V] masks when Triton is unavailable."""
    parts = []
    bs = int(local_mask.shape[0])
    dev = local_mask.device
    for b in range(bs):
        p = int(prefix_lens_cpu[b])
        if p > 0:
            prefix_part = torch.ones((verify_width, p), dtype=torch.bool, device=dev)
            row = torch.cat((prefix_part, local_mask[b]), dim=1)
        else:
            row = local_mask[b]
        parts.append(row.reshape(-1))
    return torch.cat(parts, dim=0)


class DFlashTreeBuilder:
    """Pre-allocated GPU workspace for zero-alloc V-node tree + custom_mask construction."""

    def __init__(
        self,
        *,
        max_bs: int = 2,
        verify_width: int = 32,
        device: torch.device | str = "cuda",
    ) -> None:
        self.max_bs = int(max_bs)
        self.V = int(verify_width)
        self.device = torch.device(device)

        self.draft_tokens = torch.empty((self.max_bs, self.V), dtype=torch.int64, device=self.device)
        self.positions = torch.empty((self.max_bs, self.V), dtype=torch.int64, device=self.device)
        self.retrieve_index = torch.empty((self.max_bs, self.V), dtype=torch.int64, device=self.device)
        self.retrieve_next_token = torch.empty((self.max_bs, self.V), dtype=torch.int64, device=self.device)
        self.retrieve_next_sibling = torch.empty((self.max_bs, self.V), dtype=torch.int64, device=self.device)
        self.local_mask = torch.empty((self.max_bs, self.V, self.V), dtype=torch.bool, device=self.device)

        pin = self.device.type == "cuda"
        self._suffix_host = torch.zeros((self.max_bs, self.V - 1), dtype=torch.int64, pin_memory=pin)
        self._suffix_len_host = torch.zeros((self.max_bs,), dtype=torch.int32, pin_memory=pin)
        self._tau_host = torch.full((self.max_bs,), 0.65, dtype=torch.float32, pin_memory=pin)
        self._spine_host = torch.full((self.max_bs,), 0.20, dtype=torch.float32, pin_memory=pin)

        self._suffix_gpu = torch.zeros((self.max_bs, self.V - 1), dtype=torch.int64, device=self.device)
        self._suffix_len_gpu = torch.zeros((self.max_bs,), dtype=torch.int32, device=self.device)
        self._tau_gpu = torch.full((self.max_bs,), 0.65, dtype=torch.float32, device=self.device)
        self._spine_gpu = torch.full((self.max_bs,), 0.20, dtype=torch.float32, device=self.device)

        self._custom_mask_buf: Optional[torch.Tensor] = None
        self._row_bases_buf = torch.zeros((self.max_bs,), dtype=torch.int64, device=self.device)

    def _ensure_custom_mask_buf(self, numel: int) -> torch.Tensor:
        if self._custom_mask_buf is None or self._custom_mask_buf.numel() < numel:
            cap = max(numel, 512 * 1024)
            self._custom_mask_buf = torch.empty((cap,), dtype=torch.bool, device=self.device)
        return self._custom_mask_buf[:numel]

    def build(
        self,
        *,
        anchor_ids: torch.Tensor,
        prefix_lens: torch.Tensor,
        prefix_lens_cpu: Sequence[int],
        candidate_ids: Optional[torch.Tensor],
        scores: Optional[torch.Tensor],
        suffix_chains: Sequence[Sequence[int]],
        taus: Sequence[float],
        spine_thresholds: Sequence[float],
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        bs = int(anchor_ids.shape[0])
        if bs > self.max_bs:
            raise ValueError(f"DFlashTreeBuilder max_bs={self.max_bs}, got {bs}")

        for b in range(bs):
            chain = suffix_chains[b]
            clen = min(len(chain), self.V - 1)
            self._suffix_len_host[b] = clen
            if clen > 0:
                self._suffix_host[b, :clen] = torch.as_tensor(chain[:clen], dtype=torch.int64)
            self._tau_host[b] = float(taus[b])
            self._spine_host[b] = float(spine_thresholds[b])

        self._suffix_gpu[:bs].copy_(self._suffix_host[:bs], non_blocking=True)
        self._suffix_len_gpu[:bs].copy_(self._suffix_len_host[:bs], non_blocking=True)
        self._tau_gpu[:bs].copy_(self._tau_host[:bs], non_blocking=True)
        self._spine_gpu[:bs].copy_(self._spine_host[:bs], non_blocking=True)

        torch.ops.blackwell_nvfp4.extract_dflash_tree(
            anchor_ids.reshape(-1).to(torch.int64).contiguous(),
            None if candidate_ids is None else candidate_ids[:bs].to(torch.int64).contiguous(),
            None if scores is None else scores[:bs].contiguous(),
            self._suffix_gpu[:bs],
            self._suffix_len_gpu[:bs],
            prefix_lens[:bs].to(torch.int64).contiguous(),
            self._tau_gpu[:bs],
            self._spine_gpu[:bs],
            self.draft_tokens[:bs],
            self.positions[:bs],
            self.retrieve_index[:bs],
            self.retrieve_next_token[:bs],
            self.retrieve_next_sibling[:bs],
            self.local_mask[:bs],
        )

        acc = 0
        max_row_w = 0
        for b in range(bs):
            rw = int(prefix_lens_cpu[b]) + self.V
            if rw > max_row_w:
                max_row_w = rw
            acc += rw * self.V

        if _HAS_TRITON and self.device.type == "cuda":
            p_gpu = prefix_lens[:bs].to(torch.int64)
            row_elems_per_req = (p_gpu + self.V) * self.V
            self._row_bases_buf[0] = 0
            if bs > 1:
                self._row_bases_buf[1:bs] = torch.cumsum(row_elems_per_req[:-1], dim=0)
            custom_mask = self._ensure_custom_mask_buf(acc)
            block_c = 256
            grid = (bs, self.V, triton.cdiv(max_row_w, block_c))
            _expand_tree_mask_kernel[grid](
                self.local_mask[:bs],
                p_gpu,
                self._row_bases_buf[:bs],
                custom_mask,
                self.V,
                block_c,
                num_warps=4,
            )
        else:
            custom_mask = expand_tree_mask_fallback(self.local_mask[:bs], prefix_lens_cpu, self.V)

        return (
            self.draft_tokens[:bs].reshape(-1),
            self.positions[:bs].reshape(-1),
            self.retrieve_index[:bs],
            self.retrieve_next_token[:bs],
            self.retrieve_next_sibling[:bs],
            custom_mask,
        )
