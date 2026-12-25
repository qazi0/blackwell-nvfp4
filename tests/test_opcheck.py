"""PyTorch `torch.library.opcheck` and FakeTensor / `torch.compile` schema tests.

Runs CPU suffix matcher opcheck everywhere `_C` is built, and runs full CUDA
opcheck across all SM120a W4A4 / W4A8 / W4A16 / tree ops on SM120 silicon.
"""

from __future__ import annotations

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

import blackwell_turbo

_OPCHECK_UTILS = (
    "test_schema",
    "test_autograd_registration",
    "test_faketensor",
)

_NEED_NATIVE = pytest.mark.skipif(
    not blackwell_turbo.is_native_available(),
    reason="blackwell_turbo._C native extension is not built",
)

_NEED_SM120 = pytest.mark.skipif(
    not (blackwell_turbo.has_cuda_kernels() and blackwell_turbo.is_sm120_device()),
    reason="Requires SM120a Blackwell GPU with CUDA kernels built",
)


@_NEED_NATIVE
def test_suffix_ops_opcheck_cpu():
    ns = torch.ops.blackwell_turbo
    store_id = int(ns.suffix_store_create(16, 4096))
    try:
        tokens = torch.tensor([10, 20, 30, 40, 50, 10, 20, 30], dtype=torch.int64)
        torch.library.opcheck(ns.suffix_store_seed, (store_id, 1, tokens), test_utils=_OPCHECK_UTILS)
        torch.library.opcheck(
            ns.suffix_store_seed_shadow,
            (store_id, 1, torch.tensor([100, 101, 102, 103, -1, 200, 201, 202, 203], dtype=torch.int64)),
            test_utils=_OPCHECK_UTILS,
        )
        torch.library.opcheck(
            ns.suffix_store_configure_markers,
            (
                store_id,
                torch.tensor([1217, 392], dtype=torch.int64),
                torch.tensor([2], dtype=torch.int32),
                torch.tensor([144832], dtype=torch.int64),
                torch.tensor([1], dtype=torch.int32),
                torch.tensor([198], dtype=torch.int64),
                torch.tensor([72, 90], dtype=torch.int64),
            ),
            test_utils=_OPCHECK_UTILS,
        )
        torch.library.opcheck(
            ns.suffix_store_append,
            (store_id, 1, torch.tensor([40, 50], dtype=torch.int64)),
            test_utils=_OPCHECK_UTILS,
        )

        req_keys = torch.tensor([1], dtype=torch.int64)
        anchors = torch.tensor([50], dtype=torch.int64)
        out_cont = torch.zeros((1, 16), dtype=torch.int64)
        out_meta = torch.zeros((1, 5), dtype=torch.int32)
        torch.library.opcheck(
            ns.suffix_store_match_batch,
            (store_id, req_keys, anchors, 16, 3, out_cont, out_meta),
            test_utils=_OPCHECK_UTILS,
        )

        prev_toks = torch.zeros((1, 8), dtype=torch.int64)
        prev_lens = torch.zeros((1,), dtype=torch.int32)
        prev_modes = torch.zeros((1,), dtype=torch.int32)
        prev_ml = torch.zeros((1,), dtype=torch.int32)
        torch.library.opcheck(
            ns.suffix_store_sync_and_match_batch,
            (store_id, req_keys, prev_toks, prev_lens, prev_modes, prev_ml, anchors, 16, 3, out_cont, out_meta),
            test_utils=_OPCHECK_UTILS,
        )
    finally:
        ns.suffix_store_destroy(store_id)


def test_functional_composite_fake_tensor_tracing():
    """Verify FakeTensor / Meta shape inference works even on CPU-only hosts."""
    with FakeTensorMode():
        m, h, i_dim = 8, 512, 1024
        x = torch.empty((m, h), dtype=torch.bfloat16, device="meta")
        gu_w = torch.empty((2 * i_dim, h // 2), dtype=torch.uint8, device="meta")
        gu_sf = torch.empty((2 * i_dim, h // 16), dtype=torch.uint8, device="meta")
        dn_w = torch.empty((h, i_dim // 2), dtype=torch.uint8, device="meta")
        dn_sf = torch.empty((h, i_dim // 16), dtype=torch.uint8, device="meta")
        s1 = torch.empty((1,), dtype=torch.float32, device="meta")
        norm_w = torch.empty((h,), dtype=torch.bfloat16, device="meta")

        y_lin = blackwell_turbo.w4a4_linear(x, dn_w.new_empty((512, h // 2)), gu_sf, s1, s1)
        assert y_lin.shape == (m, 512) and y_lin.dtype == torch.bfloat16

        y_pre = blackwell_turbo.w4a4_mlp_prenorm(x, gu_w, gu_sf, s1, s1, dn_w, dn_sf, s1, s1)
        assert y_pre.shape == (m, h) and y_pre.dtype == torch.bfloat16

        y_post = blackwell_turbo.w4a4_mlp_postnorm(
            x, norm_w, 1e-5, gu_w, gu_sf, s1, s1, dn_w, dn_sf, s1, s1, norm_w, 1e-5
        )
        assert y_post.shape == (m, h) and y_post.dtype == torch.bfloat16

        y_w4a8 = blackwell_turbo.w4a8_linear(x, gu_w[:512], gu_sf[:512], s1, use_mxf8=True)
        assert y_w4a8.shape == (m, 512) and y_w4a8.dtype == torch.bfloat16

        y_w4a16 = blackwell_turbo.w4a16_linear(x, gu_w[:512], gu_sf[:512], s1)
        assert y_w4a16.shape == (m, 512) and y_w4a16.dtype == torch.bfloat16

        y_w4a16_pn = blackwell_turbo.w4a16_linear_postnorm_res(
            x, gu_w[:512], gu_sf[:512], s1, norm_w, x, 1e-5
        )
        assert y_w4a16_pn.shape == (m, 512) and y_w4a16_pn.dtype == torch.bfloat16


@_NEED_SM120
def test_cuda_ops_opcheck_sm120():
    dev = torch.device("cuda")
    blackwell_turbo.warmup(dev, include_w4a4=True, include_w4a8=True, include_w4a16=True)
    ns = torch.ops.blackwell_turbo

    m, h, i_dim = 8, 512, 1024
    x = torch.randn((m, h), dtype=torch.bfloat16, device=dev)
    norm_w = torch.ones((h,), dtype=torch.bfloat16, device=dev)
    s1 = torch.ones((1,), dtype=torch.float32, device=dev)

    act_fp4 = torch.empty((m, h // 2), dtype=torch.uint8, device=dev)
    act_sf = torch.zeros((128, h // 16), dtype=torch.uint8, device=dev)
    mid_fp4 = torch.empty((m, i_dim // 2), dtype=torch.uint8, device=dev)
    mid_sf = torch.zeros((128, i_dim // 16), dtype=torch.uint8, device=dev)
    gu_w = torch.zeros((2 * i_dim, h // 2), dtype=torch.uint8, device=dev)
    gu_sf = torch.full((2 * i_dim, h // 16), 0x38, dtype=torch.uint8, device=dev)
    dn_w = torch.zeros((h, i_dim // 2), dtype=torch.uint8, device=dev)
    dn_sf = torch.full((h, i_dim // 16), 0x38, dtype=torch.uint8, device=dev)
    partials = torch.empty((4 * m * h,), dtype=torch.float32, device=dev)
    out = torch.empty((m, h), dtype=torch.bfloat16, device=dev)

    torch.library.opcheck(
        ns.fused_rmsnorm_fp4_quant, (x, norm_w, s1, 1e-5, act_fp4, act_sf), test_utils=_OPCHECK_UTILS
    )
    torch.library.opcheck(
        ns.bf16_to_fp4_quant, (x, s1, act_fp4, act_sf), test_utils=_OPCHECK_UTILS
    )
    torch.library.opcheck(
        ns.fused_gate_up_swiglu_fp4,
        (act_fp4, act_sf, gu_w, gu_sf, s1, s1, mid_fp4, mid_sf),
        test_utils=_OPCHECK_UTILS,
    )
    torch.library.opcheck(
        ns.w4a4_gemm, (mid_fp4, mid_sf, dn_w, dn_sf, s1, partials, out), test_utils=_OPCHECK_UTILS
    )
    torch.library.opcheck(
        ns.w4a4_gemm_res, (mid_fp4, mid_sf, dn_w, dn_sf, s1, x, partials, out), test_utils=_OPCHECK_UTILS
    )
    torch.library.opcheck(
        ns.w4a4_gemm_postnorm_res,
        (mid_fp4, mid_sf, dn_w, dn_sf, s1, norm_w, x, 1e-5, partials, out),
        test_utils=_OPCHECK_UTILS,
    )

    # W4A8 (both default and mxf8=True)
    x64 = torch.randn((64, h), dtype=torch.bfloat16, device=dev)
    act_fp8 = torch.empty((64, h), dtype=torch.uint8, device=dev)
    act_sc = torch.empty((h // 128, 64), dtype=torch.float32, device=dev)
    w_raw = torch.zeros((h, h // 2), dtype=torch.uint8, device=dev)
    ws_raw = torch.full((h, h // 16), 0x38, dtype=torch.uint8, device=dev)
    p64 = torch.empty((7 * 64 * h,), dtype=torch.float32, device=dev)
    out64 = torch.empty((64, h), dtype=torch.bfloat16, device=dev)
    torch.library.opcheck(
        ns.quant_bf16_to_fp8_1x128, (x64, act_fp8, act_sc), test_utils=_OPCHECK_UTILS
    )
    torch.library.opcheck(
        ns.w4a8_gemm_1x128, (act_fp8, act_sc, w_raw, ws_raw, s1, p64, out64, False), test_utils=_OPCHECK_UTILS
    )
    torch.library.opcheck(
        ns.w4a8_gemm_1x128, (act_fp8, act_sc, w_raw, ws_raw, s1, p64, out64, True), test_utils=_OPCHECK_UTILS
    )

    # W4A16
    torch.library.opcheck(
        ns.w4a16_gemm, (x, w_raw, ws_raw, s1, partials, out), test_utils=_OPCHECK_UTILS
    )
    torch.library.opcheck(
        ns.w4a16_gemm_postnorm_res,
        (x, w_raw, ws_raw, s1, norm_w, x, 1e-5, partials, out),
        test_utils=_OPCHECK_UTILS,
    )

    # DFlash-2 tree extractor (both full tree+suffix and pure-suffix modes)
    bs, gamma, topk, v_width = 2, 4, 16, 16
    anchor_ids = torch.tensor([10, 20], dtype=torch.int64, device=dev)
    cand_ids = torch.arange(1, bs * gamma * topk + 1, dtype=torch.int64, device=dev).view(bs, gamma, topk)
    scores = torch.randn((bs, gamma, topk, topk), dtype=torch.bfloat16, device=dev)
    suffix_tokens = torch.zeros((bs, v_width - 1), dtype=torch.int64, device=dev)
    suffix_lens = torch.tensor([3, 0], dtype=torch.int32, device=dev)
    prefix_lens = torch.tensor([32, 64], dtype=torch.int64, device=dev)
    tau_sel = torch.full((bs,), 0.65, dtype=torch.float32, device=dev)
    spine_thresh = torch.full((bs,), 0.20, dtype=torch.float32, device=dev)
    out_dt = torch.empty((bs, v_width), dtype=torch.int64, device=dev)
    out_pos = torch.empty((bs, v_width), dtype=torch.int64, device=dev)
    out_ret = torch.empty((bs, v_width), dtype=torch.int64, device=dev)
    out_nt = torch.empty((bs, v_width), dtype=torch.int64, device=dev)
    out_ns = torch.empty((bs, v_width), dtype=torch.int64, device=dev)
    out_mask = torch.empty((bs, v_width, v_width), dtype=torch.bool, device=dev)

    torch.library.opcheck(
        ns.extract_dflash_tree,
        (
            anchor_ids,
            cand_ids,
            scores,
            suffix_tokens,
            suffix_lens,
            prefix_lens,
            tau_sel,
            spine_thresh,
            out_dt,
            out_pos,
            out_ret,
            out_nt,
            out_ns,
            out_mask,
        ),
        test_utils=_OPCHECK_UTILS,
    )
    torch.library.opcheck(
        ns.extract_dflash_tree,
        (
            anchor_ids,
            None,
            None,
            suffix_tokens,
            suffix_lens,
            prefix_lens,
            tau_sel,
            spine_thresh,
            out_dt,
            out_pos,
            out_ret,
            out_nt,
            out_ns,
            out_mask,
        ),
        test_utils=_OPCHECK_UTILS,
    )
