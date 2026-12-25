"""Numerical accuracy, CUDA graph bit-exactness, and cold-L2 benchmark suite
for SM120a PTX 9.1 NVFP4 Global NoPE Split-KV FlashAttention.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pytest
import torch
import torch.nn.functional as F

from blackwell_turbo.ops.nvfp4_attn import (
    bf16_swa_attn,
    ensure_nvfp4_attn_loaded,
    nvfp4_nope_attn,
    pack_bool_tree_mask_to_u16,
    warmup_nvfp4_attn,
)

E2M1_LUT = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


def _is_sm120() -> bool:
    if not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability(0)[0] == 12


pytestmark = pytest.mark.skipif(
    not _is_sm120(),
    reason="Requires SM120a Blackwell GPU",
)


def quantize_nvfp4_ref(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize [..., D] (D in {128, 256}) BF16 tensor to NVFP4 (uint8 packed,
    uint8 fp8_e4m3fn scales) and return (fp4_u8, sf_u8, dq_bf16).
    Uses flashinfer.nvfp4_kv_quantize when present.
    """
    orig_shape = x.shape
    head_dim = int(orig_shape[-1])
    packed_dim = head_dim // 2
    sf_dim = head_dim // 16
    x_2d = x.reshape(-1, head_dim).contiguous()
    try:
        import flashinfer

        gs = torch.ones((1,), dtype=torch.float32, device=x.device)
        fp4_2d, sf_2d = flashinfer.nvfp4_kv_quantize(x_2d, gs)
        dq_2d = flashinfer.nvfp4_kv_dequantize(fp4_2d, sf_2d, gs, output_dtype=torch.bfloat16)
        return (
            fp4_2d.view(*orig_shape[:-1], packed_dim),
            sf_2d.view(*orig_shape[:-1], sf_dim),
            dq_2d.view(*orig_shape),
        )
    except Exception:
        # Pure PyTorch fallback matching NVFP4KVQuantizeUtil
        x_blk = x_2d.float().view(-1, sf_dim, 16)
        amax = x_blk.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
        sf_f32 = (amax / 6.0).clamp(min=2.0**-9, max=448.0).to(torch.float8_e4m3fn).float()
        sf_u8 = sf_f32.squeeze(-1).to(torch.float8_e4m3fn).view(torch.uint8)
        scaled = x_blk / sf_f32
        sign = (scaled < 0).to(torch.uint8) << 3
        bounds = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=x.device)
        mag = (scaled.abs().unsqueeze(-1) >= bounds).sum(dim=-1).to(torch.uint8)
        nib = (sign | mag).view(-1, head_dim)
        fp4_2d = (nib[:, 0::2] | (nib[:, 1::2] << 4)).contiguous()
        lut = torch.tensor(E2M1_LUT, dtype=torch.float32, device=x.device)
        dq_2d = (lut[nib.long()].view(-1, sf_dim, 16) * sf_f32).view(-1, head_dim).to(torch.bfloat16)
        return (
            fp4_2d.view(*orig_shape[:-1], packed_dim),
            sf_u8.view(*orig_shape[:-1], sf_dim),
            dq_2d.view(*orig_shape),
        )


def dequant_unit_scale_ref(fp4_u8: torch.Tensor) -> torch.Tensor:
    """Dequantize [..., D//2] e2m1x2 with unit (1.0) block scales to BF16 [..., D]."""
    head_dim = int(fp4_u8.shape[-1]) * 2
    lut = torch.tensor(E2M1_LUT, dtype=torch.float32, device=fp4_u8.device)
    lo = lut[(fp4_u8 & 0x0F).long()]
    hi = lut[((fp4_u8 >> 4) & 0x0F).long()]
    return torch.stack([lo, hi], dim=-1).reshape(*fp4_u8.shape[:-1], head_dim).to(torch.bfloat16)


def sdpa_reference(
    q: torch.Tensor,
    k_dq: torch.Tensor,
    v_dq: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    q_len: int,
    page_size: int,
    bmm1_scale: float,
    bmm2_scale: float,
    causal: bool = True,
    local_tree_mask: Optional[torch.Tensor] = None,
    window_left: int = -1,
) -> torch.Tensor:
    """Exact FP32-accumulated PyTorch SDPA reference on BF16-dequanted paged KV.

    k_dq, v_dq have NHD shape [num_pages, page_size, H_kv, head_dim].
    """
    bs = seq_lens.shape[0]
    h_qo = q.shape[1]
    head_dim = q.shape[2]
    h_kv = k_dq.shape[2]
    gqa = h_qo // h_kv
    out = torch.empty_like(q)

    for b in range(bs):
        kv_len = int(seq_lens[b].item())
        n_pages = (kv_len + page_size - 1) // page_size
        pages = block_tables[b, :n_pages].long()
        k_b = k_dq[pages].reshape(-1, h_kv, head_dim)[:kv_len]
        v_b = v_dq[pages].reshape(-1, h_kv, head_dim)[:kv_len]

        # [H_qo, q_len, D], [H_qo, kv_len, D]
        q_b = q[b * q_len : (b + 1) * q_len].transpose(0, 1).float()
        k_rep = k_b.transpose(0, 1).repeat_interleave(gqa, dim=0).float()
        v_rep = v_b.transpose(0, 1).repeat_interleave(gqa, dim=0).float()

        # Chunked streaming FP32 softmax so seq_len=233,103 fits comfortably in VRAM!
        prefix_len = kv_len - q_len
        chunk = 8192 if head_dim == 256 else 16384
        m_acc = torch.full((h_qo, q_len, 1), float("-inf"), dtype=torch.float32, device=q.device)
        l_acc = torch.zeros((h_qo, q_len, 1), dtype=torch.float32, device=q.device)
        o_acc = torch.zeros((h_qo, q_len, head_dim), dtype=torch.float32, device=q.device)

        for k0 in range(0, kv_len, chunk):
            k1 = min(k0 + chunk, kv_len)
            s = torch.bmm(q_b, k_rep[:, k0:k1, :].transpose(1, 2)) * bmm1_scale
            if k1 > prefix_len or window_left >= 0:
                k_pos = torch.arange(k0, k1, device=q.device)
                rel = k_pos - prefix_len
                q_idx = torch.arange(q_len, device=q.device)[:, None]
                if local_tree_mask is not None:
                    tree_depth = (local_tree_mask[b].to(torch.int32).sum(dim=-1) - 1).clamp(min=0)
                    q_logical_pos = prefix_len + tree_depth[:, None]
                    in_tail = rel >= 0
                    rel_clamped = rel.clamp(0, q_len - 1)
                    k_logical_pos = torch.where(in_tail, prefix_len + tree_depth[rel_clamped], k_pos)
                else:
                    q_logical_pos = prefix_len + q_idx
                    k_logical_pos = k_pos
                vis = torch.ones((q_len, k1 - k0), dtype=torch.bool, device=q.device)
                if window_left >= 0:
                    vis = vis & (k_logical_pos[None, :] >= (q_logical_pos - window_left))
                if k1 > prefix_len:
                    if local_tree_mask is not None:
                        tail_vis = torch.where(
                            in_tail[None, :],
                            local_tree_mask[b, q_idx, rel_clamped[None, :]],
                            torch.ones((q_len, k1 - k0), dtype=torch.bool, device=q.device),
                        )
                        vis = vis & tail_vis
                    elif causal:
                        vis = vis & (k_pos[None, :] <= (prefix_len + q_idx))
                s = s.masked_fill(~vis.unsqueeze(0), float("-inf"))

            m_tile = s.amax(dim=-1, keepdim=True)
            m_new = torch.maximum(m_acc, m_tile)
            valid_tile = torch.isfinite(m_tile)
            alpha = torch.where(torch.isfinite(m_acc), torch.exp(m_acc - m_new), torch.zeros_like(m_acc))
            p = torch.where(valid_tile, torch.exp(s - m_new), torch.zeros_like(s))
            l_acc = l_acc * alpha + p.sum(dim=-1, keepdim=True)
            o_acc = o_acc * alpha + torch.bmm(p, v_rep[:, k0:k1, :])
            m_acc = m_new

        o_b = (o_acc / l_acc.clamp(min=1e-12) * bmm2_scale).transpose(0, 1).to(torch.bfloat16)
        out[b * q_len : (b + 1) * q_len] = o_b

    return out


def make_random_tree_mask(bs: int, q_len: int, device: torch.device, seed: int = 123) -> torch.Tensor:
    """Build a valid random speculative prefix tree mask [bs, q_len, q_len] (bool)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    mask = torch.zeros((bs, q_len, q_len), dtype=torch.bool)
    for b in range(bs):
        parents = [-1] * q_len
        mask[b, 0, 0] = True
        for node in range(1, q_len):
            parent = int(torch.randint(0, node, (1,), generator=gen).item())
            parents[node] = parent
            mask[b, node] = mask[b, parent]
            mask[b, node, node] = True
    return mask.to(device)


def make_paged_kv(
    seq_lens_list: list[int],
    page_size: int,
    h_kv: int,
    device: torch.device,
    *,
    head_dim: int = 128,
    unit_scale: bool = False,
    layout: str = "SGLANG_STRIDED_HND",
    seed: int = 42,
):
    torch.manual_seed(seed)
    bs = len(seq_lens_list)
    pages_per_req = [(s + page_size - 1) // page_size for s in seq_lens_list]
    total_pages = sum(pages_per_req) + 4
    max_pages = max(pages_per_req)
    packed_dim = head_dim // 2

    # Shuffled physical page table to stress non-contiguous paging
    perm = torch.randperm(total_pages, dtype=torch.int32, device=device)
    block_tables = torch.zeros((bs, max_pages), dtype=torch.int32, device=device)
    off = 0
    for b, npg in enumerate(pages_per_req):
        block_tables[b, :npg] = perm[off : off + npg]
        off += npg

    if unit_scale:
        k_fp4_nhd = torch.randint(0, 256, (total_pages, page_size, h_kv, packed_dim), dtype=torch.uint8, device=device)
        v_fp4_nhd = torch.randint(0, 256, (total_pages, page_size, h_kv, packed_dim), dtype=torch.uint8, device=device)
        k_sf_nhd = None
        v_sf_nhd = None
        k_dq_nhd = dequant_unit_scale_ref(k_fp4_nhd)
        v_dq_nhd = dequant_unit_scale_ref(v_fp4_nhd)
    else:
        k_bf16 = torch.randn((total_pages, page_size, h_kv, head_dim), dtype=torch.bfloat16, device=device) * 0.35
        v_bf16 = torch.randn((total_pages, page_size, h_kv, head_dim), dtype=torch.bfloat16, device=device) * 0.35
        k_fp4_nhd, k_sf_nhd, k_dq_nhd = quantize_nvfp4_ref(k_bf16)
        v_fp4_nhd, v_sf_nhd, v_dq_nhd = quantize_nvfp4_ref(v_bf16)

    if layout == "SGLANG_STRIDED_HND":
        # Exact SGLang TRTLLMHAAttnBackend._reshape_paged_kv_cache view (non-contiguous!)
        k_in = k_fp4_nhd.permute(0, 2, 1, 3)
        v_in = v_fp4_nhd.permute(0, 2, 1, 3)
        sf_in = None if unit_scale else (k_sf_nhd.permute(0, 2, 1, 3), v_sf_nhd.permute(0, 2, 1, 3))
        kv_layout = "HND"
    elif layout == "CONTIGUOUS_HND":
        k_in = k_fp4_nhd.permute(0, 2, 1, 3).contiguous()
        v_in = v_fp4_nhd.permute(0, 2, 1, 3).contiguous()
        sf_in = None if unit_scale else (
            k_sf_nhd.permute(0, 2, 1, 3).contiguous(),
            v_sf_nhd.permute(0, 2, 1, 3).contiguous(),
        )
        kv_layout = "HND"
    else:
        k_in = k_fp4_nhd
        v_in = v_fp4_nhd
        sf_in = None if unit_scale else (k_sf_nhd, v_sf_nhd)
        kv_layout = "NHD"

    seq_lens = torch.tensor(seq_lens_list, dtype=torch.int32, device=device)
    return (k_in, v_in), sf_in, k_dq_nhd, v_dq_nhd, block_tables, seq_lens, kv_layout


def _check_parity(out: torch.Tensor, ref: torch.Tensor, label: str) -> Tuple[float, float]:
    diff = (out.float() - ref.float()).abs()
    max_err = float(diff.max().item())
    cos = float(F.cosine_similarity(out.float().reshape(-1), ref.float().reshape(-1), dim=0).item())
    assert torch.isfinite(out).all(), f"{label}: non-finite output detected"
    assert max_err < 1e-2, f"{label}: max_abs_err={max_err:.6f} >= 1e-2 (cos={cos:.6f})"
    assert cos > 0.9999, f"{label}: cos={cos:.6f} <= 0.9999 (max_abs_err={max_err:.6f})"
    return max_err, cos


@pytest.mark.parametrize("seq_len", [128, 4096, 32768, 233103])
@pytest.mark.parametrize("q_len", [1, 16, 32, 64])
def test_causal_accuracy_grid(seq_len: int, q_len: int):
    dev = torch.device("cuda")
    assert warmup_nvfp4_attn(dev)
    H_q, H_kv, page_size = 32, 2, 64
    sm_scale = 1.0 / math.sqrt(128.0)

    kv, sf, k_dq, v_dq, bt, sl, kv_layout = make_paged_kv(
        [seq_len], page_size, H_kv, dev, layout="SGLANG_STRIDED_HND", seed=100 + q_len
    )
    q = torch.randn((q_len, H_q, 128), dtype=torch.bfloat16, device=dev) * 0.4

    out = nvfp4_nope_attn(
        q, kv, bt, sl, kv_cache_sf=sf, q_len_per_req=q_len, kv_layout=kv_layout,
        bmm1_scale=sm_scale, bmm2_scale=1.0, causal=True,
    )
    ref = sdpa_reference(q, k_dq, v_dq, bt, sl, q_len, page_size, sm_scale, 1.0, causal=True)
    _check_parity(out, ref, f"causal seq={seq_len} q={q_len}")


@pytest.mark.parametrize("q_len", [16, 32, 64])
@pytest.mark.parametrize("seq_len", [128, 4096, 32768])
def test_custom_tree_mask_accuracy(seq_len: int, q_len: int):
    dev = torch.device("cuda")
    assert warmup_nvfp4_attn(dev)
    H_q, H_kv, page_size = 32, 2, 64
    sm_scale = 1.0 / math.sqrt(128.0)

    kv, sf, k_dq, v_dq, bt, sl, kv_layout = make_paged_kv(
        [seq_len, max(q_len + 17, seq_len - 137)], page_size, H_kv, dev, seed=77 + q_len
    )
    q = torch.randn((2 * q_len, H_q, 128), dtype=torch.bfloat16, device=dev) * 0.4
    bool_mask = make_random_tree_mask(2, q_len, dev, seed=99 + q_len)
    u16_mask = pack_bool_tree_mask_to_u16(bool_mask)

    out_u16 = nvfp4_nope_attn(
        q, kv, bt, sl, kv_cache_sf=sf, q_len_per_req=q_len, kv_layout=kv_layout,
        bmm1_scale=sm_scale, bmm2_scale=1.0, causal=True, custom_mask=u16_mask,
    )
    out_bool = nvfp4_nope_attn(
        q, kv, bt, sl, kv_cache_sf=sf, q_len_per_req=q_len, kv_layout=kv_layout,
        bmm1_scale=sm_scale, bmm2_scale=1.0, causal=True, custom_mask=bool_mask,
    )
    assert torch.equal(out_u16, out_bool)
    ref = sdpa_reference(
        q, k_dq, v_dq, bt, sl, q_len, page_size, sm_scale, 1.0,
        causal=True, local_tree_mask=bool_mask,
    )
    _check_parity(out_u16, ref, f"tree seq={seq_len} q={q_len}")


@pytest.mark.parametrize("page_size", [1, 16, 32, 64])
@pytest.mark.parametrize("layout", ["SGLANG_STRIDED_HND", "CONTIGUOUS_HND", "NHD"])
@pytest.mark.parametrize("unit_scale", [False, True])
def test_layouts_page_sizes_and_unit_scale(page_size: int, layout: str, unit_scale: bool):
    dev = torch.device("cuda")
    assert warmup_nvfp4_attn(dev)
    H_q, H_kv = 32, 2
    sm_scale = 1.0 / math.sqrt(128.0)

    for q_len in [1, 3, 13, 16]:
        seq_lens_list = [517, 1029]
        kv, sf, k_dq, v_dq, bt, sl, kv_layout = make_paged_kv(
            seq_lens_list, page_size, H_kv, dev, unit_scale=unit_scale, layout=layout, seed=55 + q_len
        )
        q = torch.randn((2 * q_len, H_q, 128), dtype=torch.bfloat16, device=dev) * 0.25
        out = nvfp4_nope_attn(
            q, kv, bt, sl, kv_cache_sf=sf, q_len_per_req=q_len, kv_layout=kv_layout,
            bmm1_scale=sm_scale * 0.9, bmm2_scale=1.15, causal=True,
        )
        ref = sdpa_reference(
            q, k_dq, v_dq, bt, sl, q_len, page_size, sm_scale * 0.9, 1.15, causal=True
        )
        _check_parity(out, ref, f"ps={page_size} {layout} unit={unit_scale} q={q_len}")


@pytest.mark.parametrize("q_len", [16, 32, 64])
@pytest.mark.parametrize("seq_len", [128, 4096, 32768])
def test_fp8_tc_verify_accuracy_and_tree_mask(seq_len: int, q_len: int):
    dev = torch.device("cuda")
    assert warmup_nvfp4_attn(dev)
    H_q, H_kv, page_size = 32, 2, 64
    sm_scale = 1.0 / math.sqrt(128.0)

    kv, sf, k_dq, v_dq, bt, sl, kv_layout = make_paged_kv(
        [seq_len], page_size, H_kv, dev, layout="SGLANG_STRIDED_HND", seed=300 + q_len
    )
    q = torch.randn((q_len, H_q, 128), dtype=torch.bfloat16, device=dev) * 0.35
    bool_mask = make_random_tree_mask(1, q_len, dev, seed=19 + q_len)
    u16_mask = pack_bool_tree_mask_to_u16(bool_mask)

    out_fp8 = nvfp4_nope_attn(
        q, kv, bt, sl, kv_cache_sf=sf, q_len_per_req=q_len, kv_layout=kv_layout,
        bmm1_scale=sm_scale, bmm2_scale=1.0, causal=True, custom_mask=u16_mask,
        use_fp8_tc=True,
    )
    ref = sdpa_reference(
        q, k_dq, v_dq, bt, sl, q_len, page_size, sm_scale, 1.0,
        causal=True, local_tree_mask=bool_mask,
    )
    diff = (out_fp8.float() - ref.float()).abs()
    cos = float(F.cosine_similarity(out_fp8.float().reshape(-1), ref.float().reshape(-1), dim=0).item())
    assert torch.isfinite(out_fp8).all()
    assert cos > 0.999, f"FP8 TC tree seq={seq_len} q={q_len}: cos={cos:.6f}, max_err={diff.max().item():.5f}"


@pytest.mark.parametrize("q_len", [1, 16, 32, 64])
@pytest.mark.parametrize("use_fp8_tc", [False, True])
def test_cuda_graph_capture_replay_bit_exact(q_len: int, use_fp8_tc: bool):
    dev = torch.device("cuda")
    assert warmup_nvfp4_attn(dev)
    H_q, H_kv, page_size = 32, 2, 64
    sm_scale = 1.0 / math.sqrt(128.0)

    kv, sf, k_dq, v_dq, bt, sl_full, kv_layout = make_paged_kv(
        [8192], page_size, H_kv, dev, seed=2026 + q_len
    )
    q_static = torch.randn((q_len, H_q, 128), dtype=torch.bfloat16, device=dev) * 0.35
    sl_static = torch.tensor([256], dtype=torch.int32, device=dev)
    out_static = torch.empty_like(q_static)
    mask_static = pack_bool_tree_mask_to_u16(make_random_tree_mask(1, q_len, dev, seed=7)) if q_len > 1 else None

    # Warmup outside capture
    ref_256 = nvfp4_nope_attn(
        q_static, kv, bt, sl_static, kv_cache_sf=sf, q_len_per_req=q_len, kv_layout=kv_layout,
        bmm1_scale=sm_scale, bmm2_scale=1.0, causal=True, custom_mask=mask_static,
        use_fp8_tc=use_fp8_tc,
    )
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        nvfp4_nope_attn(
            q_static, kv, bt, sl_static, kv_cache_sf=sf, q_len_per_req=q_len, kv_layout=kv_layout,
            bmm1_scale=sm_scale, bmm2_scale=1.0, causal=True, custom_mask=mask_static,
            out=out_static, use_fp8_tc=use_fp8_tc,
        )

    # Replay 1: seq_len = 256 -> bit-exact vs eager
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_static, ref_256), f"CUDA graph replay mismatch at seq=256 q={q_len} fp8={use_fp8_tc}"

    # Replay 2: mutate GPU seq_lens in-place to 7913 WITHOUT recapturing -> bit-exact vs eager!
    sl_static.fill_(7913)
    ref_7913 = nvfp4_nope_attn(
        q_static, kv, bt, sl_static, kv_cache_sf=sf, q_len_per_req=q_len, kv_layout=kv_layout,
        bmm1_scale=sm_scale, bmm2_scale=1.0, causal=True, custom_mask=mask_static,
        use_fp8_tc=use_fp8_tc,
    )
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_static, ref_7913), f"CUDA graph dynamic seq_len replay mismatch q={q_len} fp8={use_fp8_tc}"


@pytest.mark.parametrize("seq_len", [512, 2048, 8192, 233103])
@pytest.mark.parametrize("q_len", [16, 32])
def test_bf16_swa_2048_accuracy_and_evicted_prefix(seq_len: int, q_len: int):
    """Verify exact BF16 SWA-2048 verify kernel including evicted pre-window pages (SWAKVPool)."""
    dev = torch.device("cuda")
    assert warmup_nvfp4_attn(dev)
    H_q, H_kv, page_size, window_left = 32, 2, 64, 2047
    sm_scale = 1.0 / math.sqrt(128.0)

    # Allocate only the active window pages (+ small margin), zeroing pre-window page table
    # entries just like SWAKVPool eviction!
    n_pages_total = (seq_len + page_size - 1) // page_size
    win_start = max(0, seq_len - q_len - window_left)
    first_live_page = win_start // page_size
    live_pages = n_pages_total - first_live_page
    k_nhd = torch.randn((live_pages + 2, page_size, H_kv, 128), dtype=torch.bfloat16, device=dev) * 0.35
    v_nhd = torch.randn((live_pages + 2, page_size, H_kv, 128), dtype=torch.bfloat16, device=dev) * 0.35
    # Poison page 0 with NaNs so any illegal access to evicted pre-window pages fails immediately!
    k_nhd[0].fill_(float("nan"))
    v_nhd[0].fill_(float("nan"))

    bt = torch.zeros((1, n_pages_total), dtype=torch.int32, device=dev)
    bt[0, first_live_page:] = torch.arange(1, live_pages + 1, dtype=torch.int32, device=dev)
    sl = torch.tensor([seq_len], dtype=torch.int32, device=dev)
    q = torch.randn((q_len, H_q, 128), dtype=torch.bfloat16, device=dev) * 0.35
    bool_mask = make_random_tree_mask(1, q_len, dev, seed=404 + q_len)
    u16_mask = pack_bool_tree_mask_to_u16(bool_mask)

    k_hnd = k_nhd.permute(0, 2, 1, 3)
    v_hnd = v_nhd.permute(0, 2, 1, 3)

    # Causal check
    out_c = bf16_swa_attn(
        q, (k_hnd, v_hnd), bt, sl, q_len_per_req=q_len, window_left=window_left,
        kv_layout="HND", bmm1_scale=sm_scale, bmm2_scale=1.0, causal=True,
    )
    # Reference on the live window slice only
    live_len = seq_len - first_live_page * page_size
    bt_live = bt[:, first_live_page:].contiguous()
    sl_live = torch.tensor([live_len], dtype=torch.int32, device=dev)
    ref_c = sdpa_reference(
        q, k_nhd, v_nhd, bt_live, sl_live, q_len, page_size, sm_scale, 1.0,
        causal=True, window_left=window_left,
    )
    _check_parity(out_c, ref_c, f"bf16_swa causal seq={seq_len} q={q_len}")

    # Tree mask check
    out_t = bf16_swa_attn(
        q, (k_hnd, v_hnd), bt, sl, q_len_per_req=q_len, window_left=window_left,
        kv_layout="HND", bmm1_scale=sm_scale, bmm2_scale=1.0, causal=True, custom_mask=u16_mask,
    )
    ref_t = sdpa_reference(
        q, k_nhd, v_nhd, bt_live, sl_live, q_len, page_size, sm_scale, 1.0,
        causal=True, local_tree_mask=bool_mask, window_left=window_left,
    )
    _check_parity(out_t, ref_t, f"bf16_swa tree seq={seq_len} q={q_len}")


@pytest.mark.parametrize("q_len", [16, 32])
def test_bf16_swa_branching_tree_logical_depth(q_len: int):
    """Verify SWA window boundaries use logical tree depth (not physical row qi).

    Constructs a wide star tree where qi=1..q_len-1 are all depth-1 siblings of root 0,
    and amplifies prefix boundary tokens [2..q_len] so any kernel using physical row qi
    instead of logical depth produces a massive mismatch on sibling branches!
    Also verifies multi-level branching trees with tiny window_left < q_len.
    """
    dev = torch.device("cuda")
    assert warmup_nvfp4_attn(dev)
    H_q, H_kv, page_size, window_left = 32, 2, 64, 2047
    sm_scale = 1.0 / math.sqrt(128.0)

    prefix_len = 2048
    seq_len = prefix_len + q_len
    n_pages = (seq_len + page_size - 1) // page_size
    torch.manual_seed(700 + q_len)
    k_nhd = torch.randn((n_pages, page_size, H_kv, 128), dtype=torch.bfloat16, device=dev) * 0.25
    v_nhd = torch.randn((n_pages, page_size, H_kv, 128), dtype=torch.bfloat16, device=dev) * 0.25

    # Strongly amplify prefix tokens 2..q_len-1 (which ARE inside window_left=2047 for depth-1 siblings
    # since prefix_len + 1 - 2047 = 2, but ALL would be dropped at qi=q_len-1 if physical qi were used!).
    k_flat = k_nhd.view(-1, H_kv, 128)
    v_flat = v_nhd.view(-1, H_kv, 128)
    k_flat[2:q_len] = 2.5
    v_flat[2:q_len] = 4.0

    bt = torch.arange(n_pages, dtype=torch.int32, device=dev).unsqueeze(0)
    sl = torch.tensor([seq_len], dtype=torch.int32, device=dev)
    q = torch.ones((q_len, H_q, 128), dtype=torch.bfloat16, device=dev) * 0.25

    # Wide star tree: root 0 at depth 0, all siblings 1..q_len-1 at depth 1
    star_mask = torch.zeros((1, q_len, q_len), dtype=torch.bool, device=dev)
    star_mask[0, :, 0] = True
    star_mask[0, torch.arange(q_len, device=dev), torch.arange(q_len, device=dev)] = True

    k_hnd = k_nhd.permute(0, 2, 1, 3)
    v_hnd = v_nhd.permute(0, 2, 1, 3)
    out = bf16_swa_attn(
        q, (k_hnd, v_hnd), bt, sl, q_len_per_req=q_len, window_left=window_left,
        kv_layout="HND", bmm1_scale=sm_scale, bmm2_scale=1.0, causal=True, custom_mask=star_mask,
    )
    ref = sdpa_reference(
        q, k_nhd, v_nhd, bt, sl, q_len, page_size, sm_scale, 1.0,
        causal=True, local_tree_mask=star_mask, window_left=window_left,
    )
    _check_parity(out, ref, f"bf16_swa star-tree logical-depth q={q_len}")

    # Deterministically test tiny window_left=3 on a deep branching tree (depth up to 6 > tiny_win)
    # with sibling branches off every depth so both prefix and ancestor-depth windowing are stressed!
    tiny_win = 3
    branch_mask = torch.zeros((1, q_len, q_len), dtype=torch.bool, device=dev)
    branch_mask[0, 0, 0] = True
    # Spine 0 -> 1 -> 2 -> 3 -> 4 -> 5 -> 6 (depths 0..6), remaining nodes branch off depths 0..3
    for node in range(1, min(7, q_len)):
        branch_mask[0, node] = branch_mask[0, node - 1]
        branch_mask[0, node, node] = True
    for node in range(7, q_len):
        parent = (node - 7) % 4
        branch_mask[0, node] = branch_mask[0, parent]
        branch_mask[0, node, node] = True
    q_rand = torch.randn((q_len, H_q, 128), dtype=torch.bfloat16, device=dev) * 0.35
    out_tiny = bf16_swa_attn(
        q_rand, (k_hnd, v_hnd), bt, sl, q_len_per_req=q_len, window_left=tiny_win,
        kv_layout="HND", bmm1_scale=sm_scale, bmm2_scale=1.0, causal=True, custom_mask=branch_mask,
    )
    ref_tiny = sdpa_reference(
        q_rand, k_nhd, v_nhd, bt, sl, q_len, page_size, sm_scale, 1.0,
        causal=True, local_tree_mask=branch_mask, window_left=tiny_win,
    )
    _check_parity(out_tiny, ref_tiny, f"bf16_swa tiny-win={tiny_win} deep-branching tree q={q_len}")


def test_input_validation_and_empty_batch():
    """Negative validation tests (short custom_mask, page-count mismatch, misalignment)
    and safe zero-batch handling for both nvfp4_nope_attn and bf16_swa_attn.
    """
    dev = torch.device("cuda")
    assert warmup_nvfp4_attn(dev)
    H_q, H_kv, page_size = 32, 2, 64
    sm_scale = 1.0 / math.sqrt(128.0)

    # 1. Empty batch (batch_size=0) must return cleanly without dividing by zero.
    kv, sf, _, _, _, _, kv_layout = make_paged_kv([128], page_size, H_kv, dev, seed=11)
    q_empty = torch.empty((0, H_q, 128), dtype=torch.bfloat16, device=dev)
    bt_empty = torch.empty((0, 4), dtype=torch.int32, device=dev)
    sl_empty = torch.empty((0,), dtype=torch.int32, device=dev)
    out_empty = nvfp4_nope_attn(
        q_empty, kv, bt_empty, sl_empty, kv_cache_sf=sf, q_len_per_req=16,
        kv_layout=kv_layout, bmm1_scale=sm_scale,
    )
    assert out_empty.shape == (0, H_q, 128)

    k_bf16 = torch.randn((4, page_size, H_kv, 128), dtype=torch.bfloat16, device=dev).permute(0, 2, 1, 3)
    v_bf16 = torch.randn((4, page_size, H_kv, 128), dtype=torch.bfloat16, device=dev).permute(0, 2, 1, 3)
    out_swa_empty = bf16_swa_attn(
        q_empty, (k_bf16, v_bf16), bt_empty, sl_empty, q_len_per_req=16,
        window_left=2047, kv_layout="HND", bmm1_scale=sm_scale,
    )
    assert out_swa_empty.shape == (0, H_q, 128)

    # 2. Short custom_mask width (words_per_row < ceil(q_len / 16)) must be rejected.
    q32 = torch.randn((32, H_q, 128), dtype=torch.bfloat16, device=dev)
    bt1 = torch.arange(4, dtype=torch.int32, device=dev).unsqueeze(0)
    sl1 = torch.tensor([128], dtype=torch.int32, device=dev)
    short_mask = torch.ones((1, 32, 1), dtype=torch.uint16, device=dev)
    with pytest.raises((RuntimeError, ValueError), match="custom_mask words_per_row"):
        nvfp4_nope_attn(
            q32, kv, bt1, sl1, kv_cache_sf=sf, q_len_per_req=32,
            kv_layout=kv_layout, bmm1_scale=sm_scale, custom_mask=short_mask,
        )
    with pytest.raises((RuntimeError, ValueError), match="custom_mask words_per_row"):
        bf16_swa_attn(
            q32, (k_bf16, v_bf16), bt1, sl1, q_len_per_req=32,
            window_left=2047, kv_layout="HND", bmm1_scale=sm_scale, custom_mask=short_mask,
        )

    # 3. Mismatched k_cache/v_cache and sf page counts must be rejected.
    k_in, v_in = kv
    k_sf_in, v_sf_in = sf
    with pytest.raises(RuntimeError, match="num_pages mismatch"):
        nvfp4_nope_attn(
            q32, (k_in, v_in[:-1]), bt1, sl1, kv_cache_sf=sf, q_len_per_req=32,
            kv_layout=kv_layout, bmm1_scale=sm_scale,
        )
    with pytest.raises(RuntimeError, match="k_sf num_pages mismatch"):
        nvfp4_nope_attn(
            q32, kv, bt1, sl1, kv_cache_sf=(k_sf_in[:-1], v_sf_in), q_len_per_req=32,
            kv_layout=kv_layout, bmm1_scale=sm_scale,
        )
    with pytest.raises(RuntimeError, match="num_pages mismatch"):
        bf16_swa_attn(
            q32, (k_bf16, v_bf16[:-1]), bt1, sl1, q_len_per_req=32,
            window_left=2047, kv_layout="HND", bmm1_scale=sm_scale,
        )

    # 4. Misaligned workspace (not 16-byte aligned) and misaligned k_cache must be rejected.
    ws_raw = torch.empty((1024 * 1024 + 8,), dtype=torch.uint8, device=dev)
    ws_misaligned = ws_raw[4:]
    with pytest.raises(RuntimeError, match="16-byte aligned"):
        nvfp4_nope_attn(
            q32, kv, bt1, sl1, kv_cache_sf=sf, q_len_per_req=32,
            kv_layout=kv_layout, bmm1_scale=sm_scale, workspace_buffer=ws_misaligned,
        )
    with pytest.raises(RuntimeError, match="16-byte aligned"):
        bf16_swa_attn(
            q32, (k_bf16, v_bf16), bt1, sl1, q_len_per_req=32,
            window_left=2047, kv_layout="HND", bmm1_scale=sm_scale, workspace_buffer=ws_misaligned,
        )

    k_pad = torch.empty((k_in.numel() + 16,), dtype=torch.uint8, device=dev)
    k_misaligned = k_pad[4 : 4 + k_in.numel()].view(k_in.shape)
    with pytest.raises(RuntimeError, match="16-byte aligned"):
        nvfp4_nope_attn(
            q32, (k_misaligned, v_in), bt1, sl1, kv_cache_sf=sf, q_len_per_req=32,
            kv_layout=kv_layout, bmm1_scale=sm_scale,
        )

    # Misaligned k_sf (not 8-byte aligned) and misaligned token byte stride (not multiple of 16)
    ksf_pad = torch.empty((k_sf_in.numel() + 16,), dtype=torch.uint8, device=dev)
    ksf_misaligned = ksf_pad[4 : 4 + k_sf_in.numel()].view(k_sf_in.shape)
    with pytest.raises(RuntimeError, match="8-byte aligned"):
        nvfp4_nope_attn(
            q32, kv, bt1, sl1, kv_cache_sf=(ksf_misaligned, v_sf_in), q_len_per_req=32,
            kv_layout=kv_layout, bmm1_scale=sm_scale,
        )

    k_strided_buf = torch.empty((k_in.shape[0], H_kv, page_size, 68), dtype=torch.uint8, device=dev)
    k_bad_stride = k_strided_buf[..., :64]
    with pytest.raises(RuntimeError, match="byte stride must be a multiple of 16"):
        nvfp4_nope_attn(
            q32, (k_bad_stride, v_in), bt1, sl1, kv_cache_sf=sf, q_len_per_req=32,
            kv_layout="HND", bmm1_scale=sm_scale,
        )

    # 5. CPU tensor mismatch must be rejected.
    with pytest.raises(RuntimeError, match="CUDA tensor"):
        nvfp4_nope_attn(
            q32, kv, bt1.cpu(), sl1, kv_cache_sf=sf, q_len_per_req=32,
            kv_layout=kv_layout, bmm1_scale=sm_scale,
        )


UNIVERSAL_MODEL_SHAPES = [
    # (label, head_dim, num_qo_heads, num_kv_heads)
    ("d128_gqa4", 128, 16, 4),
    ("qwen3_14b_d128_gqa5", 128, 40, 8),
    ("d128_gqa6", 128, 24, 4),
    ("qwen3_32b_d128_gqa8", 128, 64, 8),
    ("mistral_128b_d128_gqa12", 128, 96, 8),
    ("muse_d128_gqa16", 128, 32, 2),
    ("qwen35_9b_d256_gqa4", 256, 16, 4),
    ("qwen38_27b_d256_gqa6", 256, 24, 4),
    ("d256_gqa8", 256, 32, 4),
    ("d256_gqa16", 256, 32, 2),
]


@pytest.mark.parametrize(
    "label,head_dim,h_q,h_kv",
    UNIVERSAL_MODEL_SHAPES,
    ids=[x[0] for x in UNIVERSAL_MODEL_SHAPES],
)
@pytest.mark.parametrize("seq_len", [128, 4096])
@pytest.mark.parametrize("q_len", [1, 16, 32, 64])
def test_universal_gqa_and_head_dim_accuracy(label: str, head_dim: int, h_q: int, h_kv: int, seq_len: int, q_len: int):
    """Exact BF16 accuracy across GQA in {4, 5, 6, 8, 12, 16} and head_dim in {128, 256},
    both causal and custom speculative tree masks, batched with uneven seq_lens.
    """
    dev = torch.device("cuda")
    assert warmup_nvfp4_attn(dev)
    page_size = 64
    sm_scale = 1.0 / math.sqrt(float(head_dim))

    seq_lens_list = [seq_len, max(q_len + 13, seq_len - 79)]
    kv, sf, k_dq, v_dq, bt, sl, kv_layout = make_paged_kv(
        seq_lens_list, page_size, h_kv, dev, head_dim=head_dim, layout="SGLANG_STRIDED_HND", seed=500 + q_len + head_dim + h_q
    )
    q = torch.randn((2 * q_len, h_q, head_dim), dtype=torch.bfloat16, device=dev) * 0.35

    # Causal check
    out = nvfp4_nope_attn(
        q, kv, bt, sl, kv_cache_sf=sf, q_len_per_req=q_len, kv_layout=kv_layout,
        bmm1_scale=sm_scale, bmm2_scale=1.0, causal=True,
    )
    ref = sdpa_reference(q, k_dq, v_dq, bt, sl, q_len, page_size, sm_scale, 1.0, causal=True)
    _check_parity(out, ref, f"{label} causal seq={seq_len} q={q_len}")

    # Custom speculative prefix tree mask check for verify q_lens
    if q_len >= 16:
        bool_mask = make_random_tree_mask(2, q_len, dev, seed=800 + q_len + h_q)
        u16_mask = pack_bool_tree_mask_to_u16(bool_mask)
        out_t = nvfp4_nope_attn(
            q, kv, bt, sl, kv_cache_sf=sf, q_len_per_req=q_len, kv_layout=kv_layout,
            bmm1_scale=sm_scale, bmm2_scale=1.0, causal=True, custom_mask=u16_mask,
        )
        ref_t = sdpa_reference(
            q, k_dq, v_dq, bt, sl, q_len, page_size, sm_scale, 1.0,
            causal=True, local_tree_mask=bool_mask,
        )
        _check_parity(out_t, ref_t, f"{label} tree seq={seq_len} q={q_len}")


@pytest.mark.parametrize(
    "label,head_dim,h_q,h_kv",
    [
        ("qwen3_32b_d128_gqa8", 128, 64, 8),
        ("qwen3_14b_d128_gqa5", 128, 40, 8),
        ("qwen38_27b_d256_gqa6", 256, 24, 4),
        ("qwen35_9b_d256_gqa4", 256, 16, 4),
    ],
    ids=["qwen3_32b", "qwen3_14b", "qwen38_27b", "qwen35_9b"],
)
@pytest.mark.parametrize("q_len", [1, 16, 32])
def test_universal_long_context_131k_accuracy(label: str, head_dim: int, h_q: int, h_kv: int, q_len: int):
    """Exact BF16 accuracy at full 131,072-token long context for Qwen3 / Qwen3.5 / Qwen3.8 shapes."""
    dev = torch.device("cuda")
    assert warmup_nvfp4_attn(dev)
    seq_len = 131072
    page_size = 64
    sm_scale = 1.0 / math.sqrt(float(head_dim))

    kv, sf, k_dq, v_dq, bt, sl, kv_layout = make_paged_kv(
        [seq_len], page_size, h_kv, dev, head_dim=head_dim, layout="SGLANG_STRIDED_HND", seed=900 + q_len + h_q
    )
    q = torch.randn((q_len, h_q, head_dim), dtype=torch.bfloat16, device=dev) * 0.35

    bool_mask = make_random_tree_mask(1, q_len, dev, seed=950 + q_len) if q_len == 16 else None
    u16_mask = pack_bool_tree_mask_to_u16(bool_mask) if bool_mask is not None else None

    out = nvfp4_nope_attn(
        q, kv, bt, sl, kv_cache_sf=sf, q_len_per_req=q_len, kv_layout=kv_layout,
        bmm1_scale=sm_scale, bmm2_scale=1.0, causal=True, custom_mask=u16_mask,
    )
    ref = sdpa_reference(
        q, k_dq, v_dq, bt, sl, q_len, page_size, sm_scale, 1.0,
        causal=True, local_tree_mask=bool_mask,
    )
    _check_parity(out, ref, f"{label} 131K q={q_len}")


@pytest.mark.parametrize("h_q,h_kv", [(24, 4), (48, 4)], ids=["d256_gqa6", "d256_gqa12"])
@pytest.mark.parametrize("page_size", [1, 16, 64])
@pytest.mark.parametrize("layout", ["SGLANG_STRIDED_HND", "NHD"])
@pytest.mark.parametrize("unit_scale", [False, True])
def test_universal_d256_layouts_page_sizes_and_unit_scale(
    h_q: int, h_kv: int, page_size: int, layout: str, unit_scale: bool
):
    dev = torch.device("cuda")
    assert warmup_nvfp4_attn(dev)
    head_dim = 256
    sm_scale = 1.0 / math.sqrt(float(head_dim))

    for q_len in [1, 3, 13, 16]:
        kv, sf, k_dq, v_dq, bt, sl, kv_layout = make_paged_kv(
            [389, 773], page_size, h_kv, dev, head_dim=head_dim, unit_scale=unit_scale, layout=layout, seed=600 + q_len
        )
        q = torch.randn((2 * q_len, h_q, head_dim), dtype=torch.bfloat16, device=dev) * 0.25
        out = nvfp4_nope_attn(
            q, kv, bt, sl, kv_cache_sf=sf, q_len_per_req=q_len, kv_layout=kv_layout,
            bmm1_scale=sm_scale * 0.9, bmm2_scale=1.1, causal=True,
        )
        ref = sdpa_reference(
            q, k_dq, v_dq, bt, sl, q_len, page_size, sm_scale * 0.9, 1.1, causal=True
        )
        _check_parity(out, ref, f"d256 gqa={h_q//h_kv} ps={page_size} {layout} unit={unit_scale} q={q_len}")


@pytest.mark.parametrize(
    "label,head_dim,h_q,h_kv",
    [
        ("qwen3_32b", 128, 64, 8),
        ("qwen3_14b", 128, 40, 8),
        ("qwen38_27b", 256, 24, 4),
        ("qwen35_9b", 256, 16, 4),
    ],
    ids=["qwen3_32b", "qwen3_14b", "qwen38_27b", "qwen35_9b"],
)
@pytest.mark.parametrize("q_len", [1, 16, 32, 64])
def test_universal_cuda_graph_bit_exact(label: str, head_dim: int, h_q: int, h_kv: int, q_len: int):
    dev = torch.device("cuda")
    assert warmup_nvfp4_attn(dev)
    page_size = 64
    sm_scale = 1.0 / math.sqrt(float(head_dim))

    kv, sf, _, _, bt, _, kv_layout = make_paged_kv(
        [8192], page_size, h_kv, dev, head_dim=head_dim, seed=2100 + q_len + h_q
    )
    q_static = torch.randn((q_len, h_q, head_dim), dtype=torch.bfloat16, device=dev) * 0.35
    sl_static = torch.tensor([256], dtype=torch.int32, device=dev)
    out_static = torch.empty_like(q_static)
    mask_static = pack_bool_tree_mask_to_u16(make_random_tree_mask(1, q_len, dev, seed=17)) if q_len > 1 else None

    ref_256 = nvfp4_nope_attn(
        q_static, kv, bt, sl_static, kv_cache_sf=sf, q_len_per_req=q_len, kv_layout=kv_layout,
        bmm1_scale=sm_scale, bmm2_scale=1.0, causal=True, custom_mask=mask_static,
    )
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        nvfp4_nope_attn(
            q_static, kv, bt, sl_static, kv_cache_sf=sf, q_len_per_req=q_len, kv_layout=kv_layout,
            bmm1_scale=sm_scale, bmm2_scale=1.0, causal=True, custom_mask=mask_static,
            out=out_static,
        )

    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_static, ref_256), f"{label} CUDA graph replay mismatch at seq=256 q={q_len}"

    sl_static.fill_(7913)
    ref_7913 = nvfp4_nope_attn(
        q_static, kv, bt, sl_static, kv_cache_sf=sf, q_len_per_req=q_len, kv_layout=kv_layout,
        bmm1_scale=sm_scale, bmm2_scale=1.0, causal=True, custom_mask=mask_static,
    )
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_static, ref_7913), f"{label} CUDA graph dynamic seq_len replay mismatch q={q_len}"


def run_benchmark_model(
    name: str,
    h_q: int,
    h_kv: int,
    head_dim: int,
    num_layers: int,
    seq_len: int,
    page_size: int = 64,
    q_lens: Tuple[int, ...] = (1, 16, 32, 64),
) -> Dict[str, object]:
    import flashinfer

    dev = torch.device("cuda")
    assert warmup_nvfp4_attn(dev)
    sm_scale = 1.0 / math.sqrt(float(head_dim))
    num_pages = (seq_len + page_size - 1) // page_size

    print(
        f"\n=== {name}: seq_len={seq_len}, H_q={h_q}, H_kv={h_kv} (GQA={h_q//h_kv}), "
        f"D={head_dim}, page_size={page_size}, {num_layers} full-attn layers ==="
    )

    flush_buf = torch.ones((64 * 1024 * 1024,), dtype=torch.float32, device=dev)

    def flush_l2():
        _ = flush_buf.sum()

    def bench_us(fn, warmup=5, iters=25) -> float:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        times = []
        for _ in range(iters):
            flush_l2()
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            fn()
            e1.record()
            torch.cuda.synchronize()
            times.append(e0.elapsed_time(e1) * 1000.0)
        times.sort()
        return times[len(times) // 2]

    gs = torch.ones((1,), dtype=torch.float32, device=dev)
    k_bf16_nhd = torch.randn((num_pages, page_size, h_kv, head_dim), dtype=torch.bfloat16, device=dev) * 0.25
    v_bf16_nhd = torch.randn((num_pages, page_size, h_kv, head_dim), dtype=torch.bfloat16, device=dev) * 0.25

    k_fp4_flat, k_sf_flat = flashinfer.nvfp4_kv_quantize(k_bf16_nhd.reshape(-1, head_dim), gs)
    v_fp4_flat, v_sf_flat = flashinfer.nvfp4_kv_quantize(v_bf16_nhd.reshape(-1, head_dim), gs)
    k_fp4_hnd = k_fp4_flat.view(num_pages, page_size, h_kv, head_dim // 2).permute(0, 2, 1, 3)
    v_fp4_hnd = v_fp4_flat.view(num_pages, page_size, h_kv, head_dim // 2).permute(0, 2, 1, 3)
    k_sf_hnd = k_sf_flat.view(num_pages, page_size, h_kv, head_dim // 16).permute(0, 2, 1, 3)
    v_sf_hnd = v_sf_flat.view(num_pages, page_size, h_kv, head_dim // 16).permute(0, 2, 1, 3)
    k_dq_nhd = flashinfer.nvfp4_kv_dequantize(k_fp4_flat, k_sf_flat, gs, output_dtype=torch.bfloat16).view(
        num_pages, page_size, h_kv, head_dim
    )
    v_dq_nhd = flashinfer.nvfp4_kv_dequantize(v_fp4_flat, v_sf_flat, gs, output_dtype=torch.bfloat16).view(
        num_pages, page_size, h_kv, head_dim
    )

    ws = torch.zeros((512 * 1024 * 1024,), dtype=torch.uint8, device=dev)
    bt = torch.arange(num_pages, dtype=torch.int32, device=dev).unsqueeze(0)
    sl = torch.tensor([seq_len], dtype=torch.int32, device=dev)

    bytes_nvfp4_1l = seq_len * h_kv * (head_dim + head_dim // 8)
    bytes_bf16_1l = seq_len * h_kv * head_dim * 4

    header = (
        f"{'q_len':>5} | {'Ours BF16 (us / L ms / GB/s)':>31} | "
        f"{'FI BF16 (us / L ms)':>22} | "
        f"{'XQA NVFP4 (us / L ms)':>24} | {'vs FI BF16':>10} | {'vs XQA':>10}"
    )
    print(header)
    print("-" * len(header))

    rows: List[Dict[str, object]] = []
    for q_len in q_lens:
        q = torch.randn((q_len, h_q, head_dim), dtype=torch.bfloat16, device=dev) * 0.25
        out_ours = torch.empty_like(q)

        mask = None
        if q_len > 1:
            words_per_row = (q_len + 31) // 32 * 2
            row_idx = torch.arange(q_len, dtype=torch.int32)[:, None]
            word_idx = torch.arange(words_per_row, dtype=torch.int32)[None, :]
            bits = (row_idx + 1 - 16 * word_idx).clamp(0, 16)
            mask = ((1 << bits) - 1).to(torch.uint16).unsqueeze(0).contiguous().to(dev)

        nvfp4_nope_attn(
            q, (k_fp4_hnd, v_fp4_hnd), bt, sl, kv_cache_sf=(k_sf_hnd, v_sf_hnd),
            q_len_per_req=q_len, kv_layout="HND", bmm1_scale=sm_scale, bmm2_scale=1.0,
            causal=True, custom_mask=mask, workspace_buffer=ws[8 * 1024 * 1024 :], out=out_ours,
            max_seq_len_hint=seq_len, use_fp8_tc=False,
        )
        ref = sdpa_reference(q, k_dq_nhd, v_dq_nhd, bt, sl, q_len, page_size, sm_scale, 1.0, causal=True)
        max_err, cos = _check_parity(out_ours, ref, f"bench {name} seq={seq_len} q={q_len}")

        t_ours = bench_us(
            lambda: nvfp4_nope_attn(
                q, (k_fp4_hnd, v_fp4_hnd), bt, sl, kv_cache_sf=(k_sf_hnd, v_sf_hnd),
                q_len_per_req=q_len, kv_layout="HND", bmm1_scale=sm_scale, bmm2_scale=1.0,
                causal=True, custom_mask=mask, workspace_buffer=ws[8 * 1024 * 1024 :], out=out_ours,
                max_seq_len_hint=seq_len, use_fp8_tc=False,
            )
        )

        wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws[8 * 1024 * 1024 :], kv_layout="NHD")
        qo_indptr = torch.tensor([0, q_len], dtype=torch.int32, device=dev)
        kv_indptr = torch.tensor([0, num_pages], dtype=torch.int32, device=dev)
        kv_indices = torch.arange(num_pages, dtype=torch.int32, device=dev)
        kv_last_page_len = torch.tensor([seq_len - (num_pages - 1) * page_size], dtype=torch.int32, device=dev)
        wrapper.plan(
            qo_indptr, kv_indptr, kv_indices, kv_last_page_len,
            h_q, h_kv, head_dim, page_size, causal=True,
            q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16,
        )
        t_fi = bench_us(lambda: wrapper.run(q, (k_bf16_nhd, v_bf16_nhd)))

        t_xqa: Optional[float] = None
        xqa_err: Optional[str] = None
        try:
            t_xqa = bench_us(
                lambda: flashinfer.decode.xqa_batch_decode_with_kv_cache(
                    q, (k_fp4_hnd, v_fp4_hnd), ws, bt, sl, seq_len,
                    bmm1_scale=sm_scale, bmm2_scale=1.0, kv_layout="HND",
                    q_len_per_req=q_len, mask=mask, kv_cache_sf=(k_sf_hnd, v_sf_hnd),
                )
            )
        except Exception as exc:
            xqa_err = f"{type(exc).__name__}: {str(exc).splitlines()[0][:120]}"

        bw = (bytes_nvfp4_1l / 1e9) / (t_ours / 1e6)
        xqa_str = f"{t_xqa:6.1f} us / {t_xqa*num_layers/1000:5.2f} ms" if t_xqa is not None else "UNSUPPORTED"
        vs_xqa_str = f"{t_xqa/t_ours:5.2f}x" if t_xqa is not None else "N/A"
        print(
            f"{q_len:5d} | {t_ours:6.1f} us / {t_ours*num_layers/1000:5.2f} ms / {bw:6.1f} GB/s | "
            f"{t_fi:6.1f} us / {t_fi*num_layers/1000:5.2f} ms  | "
            f"{xqa_str:>24} | {t_fi/t_ours:9.2f}x | {vs_xqa_str:>10}"
        )
        print(f"        -> max_err={max_err:.6f} cos={cos:.6f}" + (f" | xqa_err={xqa_err}" if xqa_err else ""))
        rows.append(
            {
                "q_len": q_len,
                "ours_bf16_us": round(t_ours, 3),
                "ours_bf16_model_ms": round(t_ours * num_layers / 1000.0, 3),
                "ours_nvfp4_gb_s": round(bw, 2),
                "flashinfer_bf16_us": round(t_fi, 3),
                "flashinfer_bf16_model_ms": round(t_fi * num_layers / 1000.0, 3),
                "xqa_nvfp4_us": round(t_xqa, 3) if t_xqa is not None else None,
                "xqa_nvfp4_model_ms": round(t_xqa * num_layers / 1000.0, 3) if t_xqa is not None else None,
                "xqa_error": xqa_err,
                "speedup_vs_fi_bf16": round(t_fi / t_ours, 3),
                "speedup_vs_xqa_nvfp4": round(t_xqa / t_ours, 3) if t_xqa is not None else None,
                "max_abs_err": round(max_err, 6),
                "cosine_sim": round(cos, 6),
            }
        )

    return {
        "model": name,
        "seq_len": seq_len,
        "page_size": page_size,
        "num_qo_heads": h_q,
        "num_kv_heads": h_kv,
        "gqa_group": h_q // h_kv,
        "head_dim": head_dim,
        "num_full_attn_layers": num_layers,
        "bf16_kv_bytes_all_layers": bytes_bf16_1l * num_layers,
        "nvfp4_kv_bytes_all_layers": bytes_nvfp4_1l * num_layers,
        "kv_compression_ratio": round(bytes_bf16_1l / bytes_nvfp4_1l, 3),
        "results": rows,
    }


def run_benchmark_matrix(page_size: int = 64, json_out: Optional[str] = None) -> None:
    print(f"GPU: {torch.cuda.get_device_name(0)} (CC {torch.cuda.get_device_capability(0)})")
    specs = [
        ("Qwen3-32B", 64, 8, 128, 64, 131072),
        ("Qwen3-14B", 40, 8, 128, 40, 131072),
        ("Qwen3.8-27B", 24, 4, 256, 16, 131072),
        ("Qwen3.5-9B", 16, 4, 256, 8, 131072),
        ("Muse-Glimmer-1.5", 32, 2, 128, 13, 233103),
    ]
    payload: Dict[str, object] = {
        "gpu": torch.cuda.get_device_name(0),
        "cc": list(torch.cuda.get_device_capability(0)),
        "cold_l2_flush_mib": 256,
        "page_size": page_size,
        "models": [],
    }
    for name, h_q, h_kv, d, layers, sl in specs:
        res = run_benchmark_model(name, h_q, h_kv, d, layers, sl, page_size=page_size)
        payload["models"].append(res)
        torch.cuda.empty_cache()

    if json_out:
        out_path = Path(json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"\nSaved cold-L2 benchmark receipt to {out_path}")


def run_benchmark(seq_len: int = 233103, page_size: int = 64) -> None:
    import flashinfer

    dev = torch.device("cuda")
    assert warmup_nvfp4_attn(dev)
    H_q, H_kv, D = 32, 2, 128
    sm_scale = 1.0 / math.sqrt(D)
    num_pages = (seq_len + page_size - 1) // page_size

    print(f"GPU: {torch.cuda.get_device_name(0)} (CC {torch.cuda.get_device_capability(0)})")
    print(f"Benchmark: seq_len={seq_len}, H_q={H_q}, H_kv={H_kv}, D={D}, page_size={page_size}, 13 Global layers")

    flush_buf = torch.ones((64 * 1024 * 1024,), dtype=torch.float32, device=dev)

    def flush_l2():
        _ = flush_buf.sum()

    def bench_us(fn, warmup=5, iters=25) -> float:
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        times = []
        for _ in range(iters):
            flush_l2()
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            fn()
            e1.record()
            torch.cuda.synchronize()
            times.append(e0.elapsed_time(e1) * 1000.0)
        times.sort()
        return times[len(times) // 2]

    gs = torch.ones((1,), dtype=torch.float32, device=dev)
    k_bf16_nhd = torch.randn((num_pages, page_size, H_kv, D), dtype=torch.bfloat16, device=dev) * 0.25
    v_bf16_nhd = torch.randn((num_pages, page_size, H_kv, D), dtype=torch.bfloat16, device=dev) * 0.25

    k_fp4_flat, k_sf_flat = flashinfer.nvfp4_kv_quantize(k_bf16_nhd.reshape(-1, D), gs)
    v_fp4_flat, v_sf_flat = flashinfer.nvfp4_kv_quantize(v_bf16_nhd.reshape(-1, D), gs)
    k_fp4_hnd = k_fp4_flat.view(num_pages, page_size, H_kv, D // 2).permute(0, 2, 1, 3)
    v_fp4_hnd = v_fp4_flat.view(num_pages, page_size, H_kv, D // 2).permute(0, 2, 1, 3)
    k_sf_hnd = k_sf_flat.view(num_pages, page_size, H_kv, D // 16).permute(0, 2, 1, 3)
    v_sf_hnd = v_sf_flat.view(num_pages, page_size, H_kv, D // 16).permute(0, 2, 1, 3)
    k_dq_nhd = flashinfer.nvfp4_kv_dequantize(k_fp4_flat, k_sf_flat, gs, output_dtype=torch.bfloat16).view(
        num_pages, page_size, H_kv, D
    )
    v_dq_nhd = flashinfer.nvfp4_kv_dequantize(v_fp4_flat, v_sf_flat, gs, output_dtype=torch.bfloat16).view(
        num_pages, page_size, H_kv, D
    )

    ws = torch.zeros((512 * 1024 * 1024,), dtype=torch.uint8, device=dev)
    bt = torch.arange(num_pages, dtype=torch.int32, device=dev).unsqueeze(0)
    sl = torch.tensor([seq_len], dtype=torch.int32, device=dev)

    bytes_nvfp4_1l = seq_len * H_kv * (64 + 64 + 8 + 8)
    bytes_unit_1l = seq_len * H_kv * (64 + 64)

    header = (
        f"{'q_len':>5} | {'Ours BF16 (us / 13L ms / GB/s)':>32} | "
        f"{'Ours FP8TC (us / 13L ms / cos)':>32} | "
        f"{'FI BF16 (us / 13L ms)':>23} | "
        f"{'XQA NVFP4 (us / 13L ms)':>23} | {'BF16 vs FI/XQA':>15} | {'FP8 vs FI/XQA':>14}"
    )
    print("\n" + header)
    print("-" * len(header))

    for q_len in [1, 16, 32, 64]:
        q = torch.randn((q_len, H_q, D), dtype=torch.bfloat16, device=dev) * 0.25
        out_ours = torch.empty_like(q)
        out_fp8 = torch.empty_like(q)

        mask = None
        if q_len > 1:
            words_per_row = (q_len + 31) // 32 * 2
            row = torch.arange(q_len, dtype=torch.int32)[:, None]
            word = torch.arange(words_per_row, dtype=torch.int32)[None, :]
            bits = (row + 1 - 16 * word).clamp(0, 16)
            mask = ((1 << bits) - 1).to(torch.uint16).unsqueeze(0).contiguous().to(dev)

        # Accuracy check vs SDPA ref at full 233K!
        nvfp4_nope_attn(
            q, (k_fp4_hnd, v_fp4_hnd), bt, sl, kv_cache_sf=(k_sf_hnd, v_sf_hnd),
            q_len_per_req=q_len, kv_layout="HND", bmm1_scale=sm_scale, bmm2_scale=1.0,
            causal=True, custom_mask=mask, workspace_buffer=ws[8 * 1024 * 1024 :], out=out_ours,
            max_seq_len_hint=seq_len, use_fp8_tc=False,
        )
        nvfp4_nope_attn(
            q, (k_fp4_hnd, v_fp4_hnd), bt, sl, kv_cache_sf=(k_sf_hnd, v_sf_hnd),
            q_len_per_req=q_len, kv_layout="HND", bmm1_scale=sm_scale, bmm2_scale=1.0,
            causal=True, custom_mask=mask, workspace_buffer=ws[8 * 1024 * 1024 :], out=out_fp8,
            max_seq_len_hint=seq_len, use_fp8_tc=True,
        )
        ref = sdpa_reference(q, k_dq_nhd, v_dq_nhd, bt, sl, q_len, page_size, sm_scale, 1.0, causal=True)
        max_err, cos = _check_parity(out_ours, ref, f"bench seq={seq_len} q={q_len}")
        cos_fp8 = float(F.cosine_similarity(out_fp8.float().reshape(-1), ref.float().reshape(-1), dim=0).item())
        err_fp8 = float((out_fp8.float() - ref.float()).abs().max().item())

        t_ours = bench_us(
            lambda: nvfp4_nope_attn(
                q, (k_fp4_hnd, v_fp4_hnd), bt, sl, kv_cache_sf=(k_sf_hnd, v_sf_hnd),
                q_len_per_req=q_len, kv_layout="HND", bmm1_scale=sm_scale, bmm2_scale=1.0,
                causal=True, custom_mask=mask, workspace_buffer=ws[8 * 1024 * 1024 :], out=out_ours,
                max_seq_len_hint=seq_len, use_fp8_tc=False,
            )
        )
        t_fp8 = bench_us(
            lambda: nvfp4_nope_attn(
                q, (k_fp4_hnd, v_fp4_hnd), bt, sl, kv_cache_sf=(k_sf_hnd, v_sf_hnd),
                q_len_per_req=q_len, kv_layout="HND", bmm1_scale=sm_scale, bmm2_scale=1.0,
                causal=True, custom_mask=mask, workspace_buffer=ws[8 * 1024 * 1024 :], out=out_fp8,
                max_seq_len_hint=seq_len, use_fp8_tc=True,
            )
        )

        wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws[8 * 1024 * 1024 :], kv_layout="NHD")
        qo_indptr = torch.tensor([0, q_len], dtype=torch.int32, device=dev)
        kv_indptr = torch.tensor([0, num_pages], dtype=torch.int32, device=dev)
        kv_indices = torch.arange(num_pages, dtype=torch.int32, device=dev)
        kv_last_page_len = torch.tensor([seq_len - (num_pages - 1) * page_size], dtype=torch.int32, device=dev)
        wrapper.plan(
            qo_indptr, kv_indptr, kv_indices, kv_last_page_len,
            H_q, H_kv, D, page_size, causal=True,
            q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16,
        )
        t_fi = bench_us(lambda: wrapper.run(q, (k_bf16_nhd, v_bf16_nhd)))

        t_xqa = bench_us(
            lambda: flashinfer.decode.xqa_batch_decode_with_kv_cache(
                q, (k_fp4_hnd, v_fp4_hnd), ws, bt, sl, seq_len,
                bmm1_scale=sm_scale, bmm2_scale=1.0, kv_layout="HND",
                q_len_per_req=q_len, mask=mask, kv_cache_sf=(k_sf_hnd, v_sf_hnd),
            )
        )

        bw = (bytes_nvfp4_1l / 1e9) / (t_ours / 1e6)
        print(
            f"{q_len:5d} | {t_ours:6.1f} us / {t_ours*13/1000:4.2f} ms / {bw:6.1f} GB/s | "
            f"{t_fp8:6.1f} us / {t_fp8*13/1000:4.2f} ms / {cos_fp8:.5f} | "
            f"{t_fi:6.1f} us / {t_fi*13/1000:4.2f} ms   | "
            f"{t_xqa:6.1f} us / {t_xqa*13/1000:4.2f} ms   | "
            f"{t_fi/t_ours:4.2f}x / {t_xqa/t_ours:4.2f}x  | "
            f"{t_fi/t_fp8:4.2f}x / {t_xqa/t_fp8:4.2f}x"
        )
        print(f"        -> BF16 max_err={max_err:.6f} cos={cos:.6f} | FP8TC max_err={err_fp8:.6f} cos={cos_fp8:.6f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--bench-matrix", action="store_true")
    ap.add_argument("--seq-len", type=int, default=233103)
    ap.add_argument("--page-size", type=int, default=64)
    ap.add_argument("--json-out", type=str, default=None)
    args = ap.parse_args()
    if args.bench_matrix:
        run_benchmark_matrix(args.page_size, args.json_out)
    elif args.bench:
        run_benchmark(args.seq_len, args.page_size)
    else:
        raise SystemExit(pytest.main([__file__, "-v"]))
