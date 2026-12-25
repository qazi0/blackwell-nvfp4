"""Numerical parity verification on SM120a silicon for W4A4, W4A8 (f8f6f4 & mxf8f6f4),
W4A16 (generalized N/K postnorm residual), and GPU DFlash-2 tree extraction.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import blackwell_turbo

pytestmark = pytest.mark.skipif(
    not (blackwell_turbo.has_cuda_kernels() and blackwell_turbo.is_sm120_device()),
    reason="Requires SM120a Blackwell GPU with CUDA kernels built",
)

_E2M1_LUT = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


def _dequant_nvfp4_rowmajor(w_fp4: torch.Tensor, w_sf: torch.Tensor, wgs: torch.Tensor) -> torch.Tensor:
    lut = torch.tensor(_E2M1_LUT, dtype=torch.float32, device=w_fp4.device)
    lo = lut[(w_fp4 & 0x0F).long()]
    hi = lut[((w_fp4 >> 4) & 0x0F).long()]
    vals = torch.stack((lo, hi), dim=-1).reshape(w_fp4.shape[0], -1)
    scales = w_sf.view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=-1)
    return (vals * scales * wgs.float()).to(torch.float32)


def _swizzle_blockscale_128x4(scale: torch.Tensor) -> torch.Tensor:
    m, k = scale.shape
    m_pad = ((m + 127) // 128) * 128
    k_pad = ((k + 3) // 4) * 4
    padded = torch.zeros((m_pad, k_pad), dtype=scale.dtype, device=scale.device)
    padded[:m, :k] = scale
    return (
        padded.reshape(m_pad // 128, 4, 32, k_pad // 4, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .reshape(m_pad, k_pad)
    )


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(
        F.cosine_similarity(a.float().reshape(1, -1), b.float().reshape(1, -1)).item()
    )


@pytest.mark.parametrize("n,k,m", [(1024, 1024, 1), (4096, 2048, 16), (6656, 4096, 32)])
def test_w4a16_exact_bf16_and_generalized_postnorm_parity(n: int, k: int, m: int):
    dev = torch.device("cuda")
    blackwell_turbo.warmup(dev, include_w4a4=False, include_w4a8=False, include_w4a16=True)

    torch.manual_seed(42)
    x = torch.randn((m, k), dtype=torch.bfloat16, device=dev) * 0.25
    w_fp4 = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device=dev)
    sf_vals = torch.empty((n, k // 16), dtype=torch.float32, device=dev).uniform_(0.25, 2.0)
    w_sf = sf_vals.to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
    wgs = torch.tensor([0.125], dtype=torch.float32, device=dev)

    w_ref = _dequant_nvfp4_rowmajor(w_fp4, w_sf, wgs)
    y_ref = (x.float() @ w_ref.t()).to(torch.bfloat16)
    y_got = blackwell_turbo.w4a16_linear(x, w_fp4, w_sf, wgs)
    assert _cosine(y_got, y_ref) > 0.9999

    norm_w = torch.randn((n,), dtype=torch.bfloat16, device=dev) * 0.5 + 1.0
    residual = torch.randn((m, n), dtype=torch.bfloat16, device=dev) * 0.25
    eps = 1e-5
    rms = torch.rsqrt(y_ref.float().pow(2).mean(dim=-1, keepdim=True) + eps)
    pn_ref = residual + (y_ref.float() * rms * norm_w.float()).to(torch.bfloat16)
    pn_got = blackwell_turbo.w4a16_linear_postnorm_res(x, w_fp4, w_sf, wgs, norm_w, residual, eps)
    assert _cosine(pn_got, pn_ref) > 0.9999


@pytest.mark.parametrize("m", [48, 64, 128])
def test_w4a8_default_and_mxf8_parity(m: int):
    dev = torch.device("cuda")
    blackwell_turbo.warmup(dev, include_w4a4=False, include_w4a8=True, include_w4a16=False)

    torch.manual_seed(7)
    n, k = 1024, 1024
    x = torch.randn((m, k), dtype=torch.bfloat16, device=dev) * 0.25
    w_fp4 = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device=dev)
    sf_vals = torch.empty((n, k // 16), dtype=torch.float32, device=dev).uniform_(0.25, 2.0)
    w_sf = sf_vals.to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
    wgs = torch.tensor([0.125], dtype=torch.float32, device=dev)

    w_ref = _dequant_nvfp4_rowmajor(w_fp4, w_sf, wgs)
    y_ref = (x.float() @ w_ref.t()).to(torch.bfloat16)

    y_f8 = blackwell_turbo.w4a8_linear(x, w_fp4, w_sf, wgs, use_mxf8=False)
    y_mxf8 = blackwell_turbo.w4a8_linear(x, w_fp4, w_sf, wgs, use_mxf8=True)
    assert _cosine(y_f8, y_ref) > 0.998
    assert _cosine(y_mxf8, y_ref) > 0.998
    # Unit-scale mxf8f6f4 and plain f8f6f4 share identical E4M3 operands & RZ FP32 accum.
    assert _cosine(y_mxf8, y_f8) > 0.99999


@pytest.mark.parametrize("m", [16, 65, 96, 128])
def test_w4a4_linear_and_mlp_parity(m: int):
    dev = torch.device("cuda")
    blackwell_turbo.warmup(dev, include_w4a4=True, include_w4a8=False, include_w4a16=False)

    torch.manual_seed(11 + m)
    h, i_dim = 512, 1024
    x = torch.randn((m, h), dtype=torch.bfloat16, device=dev) * 0.2
    w_fp4 = torch.randint(0, 256, (h, h // 2), dtype=torch.uint8, device=dev)
    sf_vals = torch.empty((h, h // 16), dtype=torch.float32, device=dev).uniform_(0.25, 1.5)
    w_sf_raw = sf_vals.to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
    w_sf_swz = _swizzle_blockscale_128x4(w_sf_raw)
    alpha = torch.tensor([0.1], dtype=torch.float32, device=dev)
    in_scale_inv = torch.tensor([2.0], dtype=torch.float32, device=dev)

    w_ref = _dequant_nvfp4_rowmajor(w_fp4, w_sf_raw, alpha * in_scale_inv)
    y_ref = (x.float() @ w_ref.t()).to(torch.bfloat16)
    y_got = blackwell_turbo.w4a4_linear(x, w_fp4, w_sf_swz, alpha, in_scale_inv)
    assert _cosine(y_got, y_ref) > 0.985

    # Fused pre-norm W4A4 MLP (with and without residual)
    gu_w = torch.randint(0, 256, (2 * i_dim, h // 2), dtype=torch.uint8, device=dev)
    gu_sf_raw = (
        torch.empty((2 * i_dim, h // 16), dtype=torch.float32, device=dev)
        .uniform_(0.25, 1.5)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
        .contiguous()
    )
    gu_sf_swz = _swizzle_blockscale_128x4(gu_sf_raw)
    gu_alpha = torch.tensor([0.05], dtype=torch.float32, device=dev)
    gu_in_scale_inv = torch.tensor([2.0], dtype=torch.float32, device=dev)

    dn_w = torch.randint(0, 256, (h, i_dim // 2), dtype=torch.uint8, device=dev)
    dn_sf_raw = (
        torch.empty((h, i_dim // 16), dtype=torch.float32, device=dev)
        .uniform_(0.25, 1.5)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
        .contiguous()
    )
    dn_sf_swz = _swizzle_blockscale_128x4(dn_sf_raw)
    dn_alpha = torch.tensor([0.05], dtype=torch.float32, device=dev)
    dn_in_scale_inv = torch.tensor([2.0], dtype=torch.float32, device=dev)

    gu_w_ref = _dequant_nvfp4_rowmajor(gu_w, gu_sf_raw, gu_alpha * gu_in_scale_inv)
    dn_w_ref = _dequant_nvfp4_rowmajor(dn_w, dn_sf_raw, dn_alpha * dn_in_scale_inv)

    gu_ref = x.float() @ gu_w_ref.t()
    mid_ref = F.silu(gu_ref[:, :i_dim]) * gu_ref[:, i_dim:]
    mlp_ref = (mid_ref @ dn_w_ref.t()).to(torch.bfloat16)

    mlp_got = blackwell_turbo.w4a4_mlp_prenorm(
        x, gu_w, gu_sf_swz, gu_alpha, gu_in_scale_inv, dn_w, dn_sf_swz, dn_alpha, dn_in_scale_inv
    )
    assert _cosine(mlp_got, mlp_ref) > 0.97

    residual = torch.randn((m, h), dtype=torch.bfloat16, device=dev) * 0.25
    mlp_res_got = blackwell_turbo.w4a4_mlp_prenorm(
        x,
        gu_w,
        gu_sf_swz,
        gu_alpha,
        gu_in_scale_inv,
        dn_w,
        dn_sf_swz,
        dn_alpha,
        dn_in_scale_inv,
        residual=residual,
    )
    assert _cosine(mlp_res_got, mlp_ref + residual) > 0.97

    # Fused post-norm W4A4 FFN (pre-RMSNorm + GateUp SwiGLU + Down + post-RMSNorm + residual)
    pre_norm_w = torch.randn((h,), dtype=torch.bfloat16, device=dev) * 0.2 + 1.0
    post_norm_w = torch.randn((h,), dtype=torch.bfloat16, device=dev) * 0.2 + 1.0
    pre_eps, post_eps = 1e-5, 1e-5

    x_pre = x.float() * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + pre_eps) * pre_norm_w.float()
    gu_post_ref = x_pre @ gu_w_ref.t()
    mid_post_ref = F.silu(gu_post_ref[:, :i_dim]) * gu_post_ref[:, i_dim:]
    dn_post_ref = mid_post_ref @ dn_w_ref.t()
    dn_norm_ref = (
        dn_post_ref
        * torch.rsqrt(dn_post_ref.pow(2).mean(dim=-1, keepdim=True) + post_eps)
        * post_norm_w.float()
    )
    post_ref = (x.float() + dn_norm_ref).to(torch.bfloat16)

    post_got = blackwell_turbo.w4a4_mlp_postnorm(
        x,
        pre_norm_w,
        pre_eps,
        gu_w,
        gu_sf_swz,
        gu_alpha,
        gu_in_scale_inv,
        dn_w,
        dn_sf_swz,
        dn_alpha,
        dn_in_scale_inv,
        post_norm_w,
        post_eps,
    )
    assert _cosine(post_got, post_ref) > 0.97


def test_dflash_tree_extractor_invariants():
    dev = torch.device("cuda")
    bs, gamma, topk, V = 2, 15, 16, 32
    builder = blackwell_turbo.ops.DFlashTreeBuilder(max_bs=bs, verify_width=V, device=dev)

    torch.manual_seed(99)
    anchor_ids = torch.tensor([100, 200], dtype=torch.int64, device=dev)
    prefix_lens = torch.tensor([128, 256], dtype=torch.int64, device=dev)
    cand_ids = torch.arange(1, bs * gamma * topk + 1, dtype=torch.int64, device=dev).view(bs, gamma, topk)
    scores = torch.randn((bs, gamma, topk, topk), dtype=torch.bfloat16, device=dev)

    draft_toks, positions, ret_idx, next_tok, next_sib, custom_mask = builder.build(
        anchor_ids=anchor_ids,
        prefix_lens=prefix_lens,
        prefix_lens_cpu=[128, 256],
        candidate_ids=cand_ids,
        scores=scores,
        suffix_chains=[[1001, 1002, 1003], []],
        taus=[0.65, 0.65],
        spine_thresholds=[0.20, 0.20],
    )
    assert draft_toks.shape == (bs * V,)
    assert positions.shape == (bs * V,)
    assert ret_idx.shape == (bs, V)
    assert custom_mask.numel() == (128 + V) * V + (256 + V) * V
    # Root token must match anchor_ids and local mask must be strictly lower-triangular with self-attention.
    dt2 = draft_toks.view(bs, V).cpu()
    lm = builder.local_mask[:bs].cpu()
    for b in range(bs):
        assert int(dt2[b, 0]) == int(anchor_ids[b].item())
        for i in range(V):
            assert bool(lm[b, i, i]) is True
            assert bool(lm[b, i, 0]) is True
            assert not bool(lm[b, i, i + 1 :].any())
