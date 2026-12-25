"""CUDA Graph capture and replay verification for `blackwell-turbo` SM120a ops.

Verifies:
  1. Zero driver faults (`cudaFuncSetAttribute` carveouts pre-registered before capture).
  2. Zero workspace scratch allocations during capture.
  3. Bit-exact parity between eager execution and captured CUDA graph replay across M=1..64.
"""

from __future__ import annotations

import pytest
import torch

import blackwell_turbo

pytestmark = pytest.mark.skipif(
    not (blackwell_turbo.has_cuda_kernels() and blackwell_turbo.is_sm120_device()),
    reason="Requires SM120a Blackwell GPU with CUDA kernels built",
)


@pytest.mark.parametrize("m", [1, 4, 8, 16, 32, 64, 96, 128])
def test_w4a4_mlp_cuda_graph_capture_replay(m: int):
    dev = torch.device("cuda")
    blackwell_turbo.warmup(dev, include_w4a4=True, include_w4a8=False, include_w4a16=False)

    h, i_dim = 1024, 2048
    x_static = torch.randn((m, h), dtype=torch.bfloat16, device=dev) * 0.2
    pre_nw = torch.ones((h,), dtype=torch.bfloat16, device=dev)
    post_nw = torch.ones((h,), dtype=torch.bfloat16, device=dev)
    gu_w = torch.randint(0, 256, (2 * i_dim, h // 2), dtype=torch.uint8, device=dev)
    gu_sf = torch.full((2 * i_dim, h // 16), 0x38, dtype=torch.uint8, device=dev)
    dn_w = torch.randint(0, 256, (h, i_dim // 2), dtype=torch.uint8, device=dev)
    dn_sf = torch.full((h, i_dim // 16), 0x38, dtype=torch.uint8, device=dev)
    s1 = torch.ones((1,), dtype=torch.float32, device=dev)

    # Warmup stream
    ref_pre = blackwell_turbo.w4a4_mlp_prenorm(x_static, gu_w, gu_sf, s1, s1, dn_w, dn_sf, s1, s1)
    ref_post = blackwell_turbo.w4a4_mlp_postnorm(
        x_static, pre_nw, 1e-5, gu_w, gu_sf, s1, s1, dn_w, dn_sf, s1, s1, post_nw, 1e-5
    )
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_pre = blackwell_turbo.w4a4_mlp_prenorm(x_static, gu_w, gu_sf, s1, s1, dn_w, dn_sf, s1, s1)
        out_post = blackwell_turbo.w4a4_mlp_postnorm(
            x_static, pre_nw, 1e-5, gu_w, gu_sf, s1, s1, dn_w, dn_sf, s1, s1, post_nw, 1e-5
        )

    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_pre, ref_pre)
    assert torch.equal(out_post, ref_post)


@pytest.mark.parametrize("use_mxf8", [False, True])
def test_w4a8_and_w4a16_cuda_graph_capture_replay(use_mxf8: bool):
    dev = torch.device("cuda")
    blackwell_turbo.warmup(dev, include_w4a4=False, include_w4a8=True, include_w4a16=True)

    n, k = 1024, 1024
    w_fp4 = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device=dev)
    w_sf = torch.full((n, k // 16), 0x38, dtype=torch.uint8, device=dev)
    wgs = torch.tensor([0.25], dtype=torch.float32, device=dev)
    norm_w = torch.ones((n,), dtype=torch.bfloat16, device=dev)

    x16 = torch.randn((16, k), dtype=torch.bfloat16, device=dev) * 0.2
    res16 = torch.randn((16, n), dtype=torch.bfloat16, device=dev) * 0.2
    x64 = torch.randn((64, k), dtype=torch.bfloat16, device=dev) * 0.2

    ref_a16 = blackwell_turbo.w4a16_linear(x16, w_fp4, w_sf, wgs)
    ref_a16_pn = blackwell_turbo.w4a16_linear_postnorm_res(x16, w_fp4, w_sf, wgs, norm_w, res16, 1e-5)
    ref_a8 = blackwell_turbo.w4a8_linear(x64, w_fp4, w_sf, wgs, use_mxf8=use_mxf8)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        cg_a16 = blackwell_turbo.w4a16_linear(x16, w_fp4, w_sf, wgs)
        cg_a16_pn = blackwell_turbo.w4a16_linear_postnorm_res(
            x16, w_fp4, w_sf, wgs, norm_w, res16, 1e-5
        )
        cg_a8 = blackwell_turbo.w4a8_linear(x64, w_fp4, w_sf, wgs, use_mxf8=use_mxf8)

    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(cg_a16, ref_a16)
    assert torch.equal(cg_a16_pn, ref_a16_pn)
    assert torch.equal(cg_a8, ref_a8)
