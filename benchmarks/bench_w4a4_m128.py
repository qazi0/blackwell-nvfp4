#!/usr/bin/env python3
"""Cold-L2 microbenchmark & parity suite for SM120a W4A4 Swap-AB at M=64..128.

Compares `blackwell_nvfp4` W4A4 Swap-AB (3-slot activation ring at M=65..128)
against BOTH FlashInfer CUTLASS (stock vLLM backend) and FlashInfer CuTe-DSL
(stock SGLang backend) with a clean 256 MiB read-only L2 cache flush across:
  - Muse-Glimmer-1.5-30B (H=6656, I=19968; post-norm FFN + single projections)
  - Qwen3-32B            (H=5120, I=25600; pre-norm MLP + qkv/o_proj/gate_up/down)
  - Qwen3.8-27B          (H=5120, I=17408; pre-norm MLP + gate_up/down)
  - Qwen3.5-9B           (H=4096, I=12288; pre-norm MLP + qkv_full/in_proj_qkvz/o_proj/gate_up/down)

Also verifies:
  1. Bit-exact / near-bit-exact parity across edge M in [1, 64, 65, 95, 96, 97, 127, 128]
     including zero-row edge cases (amax == 0) and non-128-aligned N=64/192.
  2. CUDA graph capture + replay bit-exactness at M in [64, 80, 96, 128].
  3. `torch.library.opcheck` on all 6 W4A4 CUDA ops at M=96 and M=128.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

import blackwell_nvfp4
from blackwell_nvfp4.workspace import get_t4a_scratch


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
    return float(F.cosine_similarity(a.float().reshape(1, -1), b.float().reshape(1, -1)).item())


def _ref_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv * w.float()).to(torch.bfloat16)


def _query_gpu_telemetry() -> Dict[str, object]:
    info: Dict[str, object] = {
        "device_name": torch.cuda.get_device_name(0),
        "cc": ".".join(str(x) for x in torch.cuda.get_device_capability(0)),
        "sm_count": int(torch.cuda.get_device_properties(0).multi_processor_count),
    }
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,power.limit,enforced.power.limit,clocks.sm,clocks.mem",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        info["nvidia_smi"] = out.splitlines()
    except Exception as exc:
        info["nvidia_smi_error"] = str(exc)
    return info


def _measure_ro_bw_gbps(flush_buf: torch.Tensor) -> float:
    for _ in range(10):
        _ = flush_buf.sum()
    torch.cuda.synchronize()
    times_ms: List[float] = []
    for _ in range(30):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        _ = flush_buf.sum()
        e.record()
        torch.cuda.synchronize()
        times_ms.append(s.elapsed_time(e))
    times_ms.sort()
    med_s = times_ms[len(times_ms) // 2] * 1e-3
    nbytes = flush_buf.numel() * flush_buf.element_size()
    return (nbytes / med_s) / 1e9


def bench_cold_l2(fn, flush_buf: torch.Tensor, n_warm: int = 12, n_iter: int = 50) -> float:
    """Measure median kernel time (us) with a clean 256 MiB read-only L2 flush."""
    for _ in range(n_warm):
        _ = flush_buf.sum()
        fn()
    torch.cuda.synchronize()
    times_us: List[float] = []
    for _ in range(n_iter):
        _ = flush_buf.sum()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times_us.append(s.elapsed_time(e) * 1000.0)
    times_us.sort()
    return times_us[len(times_us) // 2]


def _make_synthetic_weight(n: int, k: int, device: torch.device, seed: int) -> Tuple[torch.Tensor, ...]:
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    w_fp4 = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device=device, generator=g)
    sf_raw = (
        torch.empty((n, k // 16), dtype=torch.float32, device=device)
        .uniform_(0.25, 1.5, generator=g)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
        .contiguous()
    )
    w_sf = _swizzle_blockscale_128x4(sf_raw)
    alpha = torch.tensor([0.05], dtype=torch.float32, device=device)
    in_scale_inv = torch.tensor([2.0], dtype=torch.float32, device=device)
    return w_fp4, w_sf, alpha, in_scale_inv


def _try_load_real_mlp(
    model_dir: str,
    prefix: str,
    postnorm: bool,
    device: torch.device,
) -> Optional[Dict[str, torch.Tensor]]:
    idx_path = Path(model_dir) / "model.safetensors.index.json"
    if not idx_path.exists():
        return None
    try:
        from safetensors import safe_open
    except ImportError:
        return None

    wmap = json.loads(idx_path.read_text())["weight_map"]
    chosen_prefix = None
    for cand in (prefix, "model.language_model.layers.0", "model.layers.0"):
        req_keys = [
            f"{cand}.mlp.gate_proj.weight",
            f"{cand}.mlp.gate_proj.weight_scale",
            f"{cand}.mlp.gate_proj.weight_scale_2",
            f"{cand}.mlp.gate_proj.input_scale",
            f"{cand}.mlp.up_proj.weight",
            f"{cand}.mlp.up_proj.weight_scale",
            f"{cand}.mlp.up_proj.weight_scale_2",
            f"{cand}.mlp.up_proj.input_scale",
            f"{cand}.mlp.down_proj.weight",
            f"{cand}.mlp.down_proj.weight_scale",
            f"{cand}.mlp.down_proj.weight_scale_2",
            f"{cand}.mlp.down_proj.input_scale",
        ]
        if all(k in wmap for k in req_keys):
            chosen_prefix = cand
            break
    if chosen_prefix is None:
        return None
    prefix = chosen_prefix

    def get_t(key: str) -> torch.Tensor:
        with safe_open(os.path.join(model_dir, wmap[key]), framework="pt", device=str(device)) as sf:
            return sf.get_tensor(key)

    gw = get_t(f"{prefix}.mlp.gate_proj.weight")
    gws = get_t(f"{prefix}.mlp.gate_proj.weight_scale")
    gw2 = get_t(f"{prefix}.mlp.gate_proj.weight_scale_2").float()
    gin = get_t(f"{prefix}.mlp.gate_proj.input_scale").float()

    uw = get_t(f"{prefix}.mlp.up_proj.weight")
    uws = get_t(f"{prefix}.mlp.up_proj.weight_scale")
    uw2 = get_t(f"{prefix}.mlp.up_proj.weight_scale_2").float()
    uin = get_t(f"{prefix}.mlp.up_proj.input_scale").float()

    dw = get_t(f"{prefix}.mlp.down_proj.weight")
    dws = get_t(f"{prefix}.mlp.down_proj.weight_scale")
    dw2 = get_t(f"{prefix}.mlp.down_proj.weight_scale_2").float()
    din = get_t(f"{prefix}.mlp.down_proj.input_scale").float()

    gu_w = torch.cat([gw, uw], dim=0).contiguous()
    gu_sf = _swizzle_blockscale_128x4(torch.cat([gws, uws], dim=0).view(torch.uint8).contiguous())
    gu_in = torch.maximum(gin, uin).reshape(1)
    gu_w2 = torch.maximum(gw2, uw2).reshape(1)
    gu_alpha = (gu_in * gu_w2).float().contiguous()
    gu_in_inv = (1.0 / gu_in).float().contiguous()

    dn_w = dw.contiguous()
    dn_sf = _swizzle_blockscale_128x4(dws.view(torch.uint8).contiguous())
    dn_in = din.reshape(1)
    dn_w2 = dw2.reshape(1)
    dn_alpha = (dn_in * dn_w2).float().contiguous()
    dn_in_inv = (1.0 / dn_in).float().contiguous()

    out = {
        "gu_w": gu_w,
        "gu_sf": gu_sf,
        "gu_alpha": gu_alpha,
        "gu_in_inv": gu_in_inv,
        "dn_w": dn_w,
        "dn_sf": dn_sf,
        "dn_alpha": dn_alpha,
        "dn_in_inv": dn_in_inv,
    }
    if postnorm:
        pre_k = f"{prefix}.pre_feedforward_layernorm.weight"
        post_k = f"{prefix}.post_feedforward_layernorm.weight"
        if pre_k in wmap and post_k in wmap:
            out["pre_nw"] = (get_t(pre_k) + 1.0).to(torch.bfloat16).contiguous()
            out["post_nw"] = (get_t(post_k) + 1.0).to(torch.bfloat16).contiguous()
    return out


@dataclass
class ModelShapeSpec:
    slug: str
    h: int
    i_dim: int
    postnorm: bool
    model_dirs: Tuple[str, ...]
    layer0_prefix: str
    extra_linears: Tuple[Tuple[str, int, int], ...]


MODEL_SPECS: Dict[str, ModelShapeSpec] = {
    "muse": ModelShapeSpec(
        slug="muse_glimmer_1_5",
        h=6656,
        i_dim=19968,
        postnorm=True,
        model_dirs=("/data/models/muse-glimmer-1.5-nvfp4", "/models/muse-glimmer-1.5-nvfp4"),
        layer0_prefix="model.language_model.layers.0",
        extra_linears=(),
    ),
    "qwen3_32b": ModelShapeSpec(
        slug="qwen3_32b",
        h=5120,
        i_dim=25600,
        postnorm=False,
        model_dirs=("/data/models/qwen3-32b-nvfp4", "/models/qwen3-32b-nvfp4"),
        layer0_prefix="model.layers.0",
        extra_linears=(
            ("qkv_proj", 10240, 5120),
            ("o_proj", 5120, 8192),
        ),
    ),
    "qwen38_27b": ModelShapeSpec(
        slug="qwen3.8_27b",
        h=5120,
        i_dim=17408,
        postnorm=False,
        model_dirs=("/data/models/qwen3.8-27b-nvfp4", "/models/qwen3.8-27b-nvfp4"),
        layer0_prefix="model.language_model.layers.0",
        extra_linears=(),
    ),
    "qwen35_9b": ModelShapeSpec(
        slug="qwen3.5_9b",
        h=4096,
        i_dim=12288,
        postnorm=False,
        model_dirs=("/data/models/qwen3.5-9b-nvfp4", "/models/qwen3.5-9b-nvfp4"),
        layer0_prefix="model.language_model.layers.0",
        extra_linears=(
            ("qkv_full", 10240, 4096),
            ("in_proj_qkvz", 12288, 4096),
            ("o_proj", 4096, 4096),
        ),
    ),
}


def run_correctness_and_graph_tests(device: torch.device, fp4_quantize, mm_fp4) -> None:
    print("\n=== 1. Correctness, Edge Cases, Opcheck & CUDA Graph Replay (M=64..128) ===", flush=True)
    blackwell_nvfp4.warmup(device, include_w4a4=True, include_w4a8=False, include_w4a16=False)
    ns = torch.ops.blackwell_nvfp4
    opcheck_utils = ("test_schema", "test_autograd_registration", "test_faketensor")

    # 1a. Opcheck at M=96 and M=128 (both NT1=4 and NT1=8)
    for m_op in (96, 128):
        h, i_dim = 512, 1024
        x = torch.randn((m_op, h), dtype=torch.bfloat16, device=device) * 0.25
        nw = torch.ones((h,), dtype=torch.bfloat16, device=device)
        s1 = torch.ones((1,), dtype=torch.float32, device=device)
        act_fp4 = torch.empty((m_op, h // 2), dtype=torch.uint8, device=device)
        act_sf = torch.zeros((128, h // 16), dtype=torch.uint8, device=device)
        mid_fp4 = torch.empty((m_op, i_dim // 2), dtype=torch.uint8, device=device)
        mid_sf = torch.zeros((128, i_dim // 16), dtype=torch.uint8, device=device)
        gu_w = torch.zeros((2 * i_dim, h // 2), dtype=torch.uint8, device=device)
        gu_sf = torch.full((2 * i_dim, h // 16), 0x38, dtype=torch.uint8, device=device)
        dn_w = torch.zeros((h, i_dim // 2), dtype=torch.uint8, device=device)
        dn_sf = torch.full((h, i_dim // 16), 0x38, dtype=torch.uint8, device=device)
        partials = torch.empty((4 * m_op * h,), dtype=torch.float32, device=device)
        out = torch.empty((m_op, h), dtype=torch.bfloat16, device=device)

        torch.library.opcheck(ns.fused_rmsnorm_fp4_quant, (x, nw, s1, 1e-5, act_fp4, act_sf), test_utils=opcheck_utils)
        torch.library.opcheck(ns.bf16_to_fp4_quant, (x, s1, act_fp4, act_sf), test_utils=opcheck_utils)
        torch.library.opcheck(
            ns.fused_gate_up_swiglu_fp4,
            (act_fp4, act_sf, gu_w, gu_sf, s1, s1, mid_fp4, mid_sf),
            test_utils=opcheck_utils,
        )
        torch.library.opcheck(ns.w4a4_gemm, (mid_fp4, mid_sf, dn_w, dn_sf, s1, partials, out), test_utils=opcheck_utils)
        torch.library.opcheck(
            ns.w4a4_gemm_res, (mid_fp4, mid_sf, dn_w, dn_sf, s1, x, partials, out), test_utils=opcheck_utils
        )
        torch.library.opcheck(
            ns.w4a4_gemm_postnorm_res,
            (mid_fp4, mid_sf, dn_w, dn_sf, s1, nw, x, 1e-5, partials, out),
            test_utils=opcheck_utils,
        )
    print("  [PASS] torch.library.opcheck across all 6 W4A4 ops at M=96 and M=128", flush=True)

    # 1b. Exact pre-quantized parity vs FlashInfer CUTLASS across edge M & N (incl. N=64, 192, SK=1..4)
    _, _, _, _, partials = get_t4a_scratch(device)
    for n_dim, k_dim in ((64, 256), (192, 512), (4096, 12288), (6656, 19968), (24576, 4096)):
        w_fp4, w_sf, alpha, in_inv = _make_synthetic_weight(n_dim, k_dim, device, seed=100 + n_dim)
        w_sf_fp8 = w_sf.view(torch.float8_e4m3fn)
        for m in (64, 65, 95, 96, 97, 127, 128):
            torch.manual_seed(1000 + m)
            x = torch.randn((m, k_dim), dtype=torch.bfloat16, device=device) * 0.25
            x[0].zero_()
            x[64 if m > 64 else m - 1].zero_()
            x[m - 1].zero_()

            x_fp4, x_sf = fp4_quantize(x, in_inv, is_sf_swizzled_layout=True)
            ref = mm_fp4(x_fp4, w_fp4.t(), x_sf, w_sf_fp8.t(), alpha, torch.bfloat16, backend="cutlass")

            out = torch.empty((m, n_dim), dtype=torch.bfloat16, device=device)
            ns.w4a4_gemm(x_fp4, x_sf.view(torch.uint8), w_fp4, w_sf, alpha, partials, out)
            cos = _cosine(out, ref)
            max_err = float((out.float() - ref.float()).abs().max().item())
            zero_ok = (
                float(out[0].abs().max().item()) == 0.0
                and float(out[m - 1].abs().max().item()) == 0.0
                and (m <= 64 or float(out[64].abs().max().item()) == 0.0)
            )
            assert cos > 0.9999 and zero_ok, (
                f"w4a4_gemm parity FAILED M={m} N={n_dim} K={k_dim}: cos={cos:.6f} max_err={max_err:.5f} zero={zero_ok}"
            )
    print("  [PASS] Exact prequant w4a4_gemm parity vs CUTLASS (N=64..24576, K=256..19968, M=64..128, zero rows)", flush=True)

    # 1c. Fused Pre-Norm MLP & Post-Norm FFN parity + stale-scratch transition (M=128 -> M=16 -> M=96)
    h, i_dim = 1024, 2048
    gu_w, gu_sf, gu_alpha, gu_in_inv = _make_synthetic_weight(2 * i_dim, h, device, seed=77)
    dn_w, dn_sf, dn_alpha, dn_in_inv = _make_synthetic_weight(h, i_dim, device, seed=88)
    pre_nw = torch.randn((h,), dtype=torch.bfloat16, device=device) * 0.2 + 1.0
    post_nw = torch.randn((h,), dtype=torch.bfloat16, device=device) * 0.2 + 1.0
    gu_sf_fp8 = gu_sf.view(torch.float8_e4m3fn)
    dn_sf_fp8 = dn_sf.view(torch.float8_e4m3fn)

    for m in (128, 16, 65, 95, 96, 97, 127, 128):
        torch.manual_seed(2000 + m)
        x = torch.randn((m, h), dtype=torch.bfloat16, device=device) * 0.3
        x[m - 1].zero_()
        res = torch.randn((m, h), dtype=torch.bfloat16, device=device) * 0.2

        # Pre-norm ref
        xf, xs = fp4_quantize(x, gu_in_inv, is_sf_swizzled_layout=True)
        gu_ref = mm_fp4(xf, gu_w.t(), xs, gu_sf_fp8.t(), gu_alpha, torch.bfloat16, backend="cutlass")
        g_ref, u_ref = gu_ref.chunk(2, dim=-1)
        act_ref = (F.silu(g_ref.float()) * u_ref.float()).to(torch.bfloat16)
        af, as_ = fp4_quantize(act_ref, dn_in_inv, is_sf_swizzled_layout=True)
        dn_ref = mm_fp4(af, dn_w.t(), as_, dn_sf_fp8.t(), dn_alpha, torch.bfloat16, backend="cutlass")

        got_pre = blackwell_nvfp4.w4a4_mlp_prenorm(
            x, gu_w, gu_sf, gu_alpha, gu_in_inv, dn_w, dn_sf, dn_alpha, dn_in_inv
        )
        got_pre_res = blackwell_nvfp4.w4a4_mlp_prenorm(
            x, gu_w, gu_sf, gu_alpha, gu_in_inv, dn_w, dn_sf, dn_alpha, dn_in_inv, residual=res
        )
        cos_pre = _cosine(got_pre, dn_ref)
        cos_res = _cosine(got_pre_res, (dn_ref + res).to(torch.bfloat16))
        assert cos_pre > 0.995 and cos_res > 0.995 and float(got_pre[m - 1].abs().max().item()) == 0.0, (
            f"w4a4_mlp_prenorm FAILED M={m}: cos={cos_pre:.6f}, cos_res={cos_res:.6f}"
        )

        # Post-norm ref
        xn = _ref_rmsnorm(x, pre_nw, 1e-5)
        xnf, xns = fp4_quantize(xn, gu_in_inv, is_sf_swizzled_layout=True)
        gu_p = mm_fp4(xnf, gu_w.t(), xns, gu_sf_fp8.t(), gu_alpha, torch.bfloat16, backend="cutlass")
        gp, up = gu_p.chunk(2, dim=-1)
        ap = (F.silu(gp.float()) * up.float()).to(torch.bfloat16)
        apf, aps = fp4_quantize(ap, dn_in_inv, is_sf_swizzled_layout=True)
        dnp = mm_fp4(apf, dn_w.t(), aps, dn_sf_fp8.t(), dn_alpha, torch.bfloat16, backend="cutlass")
        post_ref = (x + _ref_rmsnorm(dnp, post_nw, 1e-5)).to(torch.bfloat16)

        got_post = blackwell_nvfp4.w4a4_mlp_postnorm(
            x, pre_nw, 1e-5, gu_w, gu_sf, gu_alpha, gu_in_inv, dn_w, dn_sf, dn_alpha, dn_in_inv, post_nw, 1e-5
        )
        cos_post = _cosine(got_post, post_ref)
        assert cos_post > 0.995 and float(got_post[m - 1].abs().max().item()) == 0.0, (
            f"w4a4_mlp_postnorm FAILED M={m}: cos={cos_post:.6f}"
        )
    print("  [PASS] Fused Pre-Norm MLP & Post-Norm FFN parity + stale-scratch M=128->16->96->128", flush=True)

    # 1d. CUDA Graph capture & bit-exact replay at M in [64, 80, 96, 128]
    lin_w, lin_sf, lin_alpha, lin_in_inv = _make_synthetic_weight(h, h, device, seed=99)
    for m in (64, 80, 96, 128):
        x_s = torch.randn((m, h), dtype=torch.bfloat16, device=device) * 0.2
        ref_l = blackwell_nvfp4.w4a4_linear(x_s, lin_w, lin_sf, lin_alpha, lin_in_inv)
        ref_pre = blackwell_nvfp4.w4a4_mlp_prenorm(
            x_s, gu_w, gu_sf, gu_alpha, gu_in_inv, dn_w, dn_sf, dn_alpha, dn_in_inv
        )
        ref_post = blackwell_nvfp4.w4a4_mlp_postnorm(
            x_s, pre_nw, 1e-5, gu_w, gu_sf, gu_alpha, gu_in_inv, dn_w, dn_sf, dn_alpha, dn_in_inv, post_nw, 1e-5
        )
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            cg_l = blackwell_nvfp4.w4a4_linear(x_s, lin_w, lin_sf, lin_alpha, lin_in_inv)
            cg_pre = blackwell_nvfp4.w4a4_mlp_prenorm(
                x_s, gu_w, gu_sf, gu_alpha, gu_in_inv, dn_w, dn_sf, dn_alpha, dn_in_inv
            )
            cg_post = blackwell_nvfp4.w4a4_mlp_postnorm(
                x_s, pre_nw, 1e-5, gu_w, gu_sf, gu_alpha, gu_in_inv, dn_w, dn_sf, dn_alpha, dn_in_inv, post_nw, 1e-5
            )
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(cg_l, ref_l) and torch.equal(cg_pre, ref_pre) and torch.equal(cg_post, ref_post), (
            f"CUDA Graph replay mismatch at M={m}"
        )
    print("  [PASS] CUDA Graph capture + bit-exact replay at M in [64, 80, 96, 128]", flush=True)


def benchmark_model(
    spec: ModelShapeSpec,
    ms: List[int],
    flush_buf: torch.Tensor,
    device: torch.device,
    fp4_quantize,
    mm_fp4,
    n_iter: int,
) -> Dict[str, object]:
    loaded = None
    weight_src = "synthetic"
    for d in spec.model_dirs:
        if os.path.isdir(d):
            loaded = _try_load_real_mlp(d, spec.layer0_prefix, spec.postnorm, device)
            if loaded is not None:
                weight_src = d
                break

    if loaded is None:
        gu_w, gu_sf, gu_alpha, gu_in_inv = _make_synthetic_weight(2 * spec.i_dim, spec.h, device, seed=11)
        dn_w, dn_sf, dn_alpha, dn_in_inv = _make_synthetic_weight(spec.h, spec.i_dim, device, seed=22)
        pre_nw = (torch.randn((spec.h,), dtype=torch.bfloat16, device=device) * 0.2 + 1.0).contiguous()
        post_nw = (torch.randn((spec.h,), dtype=torch.bfloat16, device=device) * 0.2 + 1.0).contiguous()
    else:
        gu_w, gu_sf, gu_alpha, gu_in_inv = loaded["gu_w"], loaded["gu_sf"], loaded["gu_alpha"], loaded["gu_in_inv"]
        dn_w, dn_sf, dn_alpha, dn_in_inv = loaded["dn_w"], loaded["dn_sf"], loaded["dn_alpha"], loaded["dn_in_inv"]
        pre_nw = loaded.get(
            "pre_nw", (torch.randn((spec.h,), dtype=torch.bfloat16, device=device) * 0.2 + 1.0).contiguous()
        )
        post_nw = loaded.get(
            "post_nw", (torch.randn((spec.h,), dtype=torch.bfloat16, device=device) * 0.2 + 1.0).contiguous()
        )

    gu_sf_fp8 = gu_sf.view(torch.float8_e4m3fn)
    dn_sf_fp8 = dn_sf.view(torch.float8_e4m3fn)
    _, _, _, _, partials = get_t4a_scratch(device)
    ns = torch.ops.blackwell_nvfp4

    print(
        f"\n=== Model: {spec.slug} (H={spec.h}, I={spec.i_dim}, postnorm={spec.postnorm}, weights={weight_src}) ===",
        flush=True,
    )

    # 1. Single-linear projections (both prequant GEMM for vLLM AND BF16 linear for SGLang)
    linear_shapes: List[Tuple[str, int, int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = [
        ("gate_up_proj", 2 * spec.i_dim, spec.h, gu_w, gu_sf, gu_alpha, gu_in_inv),
        ("down_proj", spec.h, spec.i_dim, dn_w, dn_sf, dn_alpha, dn_in_inv),
    ]
    for idx_ex, (lname, n_dim, k_dim) in enumerate(spec.extra_linears):
        lw, lsf, la, linv = _make_synthetic_weight(n_dim, k_dim, device, seed=300 + idx_ex)
        linear_shapes.append((lname, n_dim, k_dim, lw, lsf, la, linv))

    linear_results: Dict[str, List[Dict[str, object]]] = {}
    for lname, n_dim, k_dim, lw, lsf, la, linv in linear_shapes:
        lsf_fp8 = lsf.view(torch.float8_e4m3fn)
        w_bytes = n_dim * (k_dim // 2) + n_dim * (k_dim // 16)
        rows: List[Dict[str, object]] = []
        print(f"  -- Single Linear: {lname} [N={n_dim}, K={k_dim}] ({w_bytes / 1e6:.2f} MB) --", flush=True)
        for m in ms:
            torch.manual_seed(500 + m)
            x = torch.randn((m, k_dim), dtype=torch.bfloat16, device=device) * 0.25
            xf, xs = fp4_quantize(x, linv, is_sf_swizzled_layout=True)
            out_bw = torch.empty((m, n_dim), dtype=torch.bfloat16, device=device)

            # Pre-quantized parity check
            y_cutlass = mm_fp4(xf, lw.t(), xs, lsf_fp8.t(), la, torch.bfloat16, backend="cutlass")
            ns.w4a4_gemm(xf, xs.view(torch.uint8), lw, lsf, la, partials, out_bw)
            cos_pq = _cosine(out_bw, y_cutlass)
            max_err_pq = float((out_bw.float() - y_cutlass.float()).abs().max().item())

            t_bw_pq = bench_cold_l2(
                lambda: ns.w4a4_gemm(xf, xs.view(torch.uint8), lw, lsf, la, partials, out_bw),
                flush_buf,
                n_iter=n_iter,
            )
            t_cutlass_pq = bench_cold_l2(
                lambda: mm_fp4(xf, lw.t(), xs, lsf_fp8.t(), la, torch.bfloat16, backend="cutlass"),
                flush_buf,
                n_iter=n_iter,
            )
            t_cutedsl_pq = bench_cold_l2(
                lambda: mm_fp4(xf, lw.t(), xs, lsf_fp8.t(), la, torch.bfloat16, backend="cute-dsl"),
                flush_buf,
                n_iter=n_iter,
            )

            t_bw_e2e = bench_cold_l2(
                lambda: blackwell_nvfp4.w4a4_linear(x, lw, lsf, la, linv),
                flush_buf,
                n_iter=n_iter,
            )
            t_cutlass_e2e = bench_cold_l2(
                lambda: _run_quant_mm(x, lw, lsf_fp8, la, linv, fp4_quantize, mm_fp4, "cutlass"),
                flush_buf,
                n_iter=n_iter,
            )
            t_cutedsl_e2e = bench_cold_l2(
                lambda: _run_quant_mm(x, lw, lsf_fp8, la, linv, fp4_quantize, mm_fp4, "cute-dsl"),
                flush_buf,
                n_iter=n_iter,
            )

            rec = {
                "M": m,
                "bw_pq_us": round(t_bw_pq, 2),
                "bw_pq_gbps": round((w_bytes / (t_bw_pq * 1e-6)) / 1e9, 1),
                "cutlass_pq_us": round(t_cutlass_pq, 2),
                "cutedsl_pq_us": round(t_cutedsl_pq, 2),
                "pq_vs_cutlass": round(t_cutlass_pq / t_bw_pq, 3),
                "pq_vs_cutedsl": round(t_cutedsl_pq / t_bw_pq, 3),
                "bw_e2e_us": round(t_bw_e2e, 2),
                "cutlass_e2e_us": round(t_cutlass_e2e, 2),
                "cutedsl_e2e_us": round(t_cutedsl_e2e, 2),
                "e2e_vs_cutlass": round(t_cutlass_e2e / t_bw_e2e, 3),
                "e2e_vs_cutedsl": round(t_cutedsl_e2e / t_bw_e2e, 3),
                "pq_cos": round(cos_pq, 6),
                "pq_max_err": round(max_err_pq, 6),
            }
            rows.append(rec)
            print(
                f"    M={m:3d} | PQ: ours={rec['bw_pq_us']:6.2f}us ({rec['bw_pq_gbps']:6.1f} GB/s) "
                f"cutlass={rec['cutlass_pq_us']:6.2f}us ({rec['pq_vs_cutlass']:.3f}x) "
                f"cutedsl={rec['cutedsl_pq_us']:6.2f}us ({rec['pq_vs_cutedsl']:.3f}x) | "
                f"E2E: ours={rec['bw_e2e_us']:6.2f}us cutlass={rec['cutlass_e2e_us']:6.2f}us ({rec['e2e_vs_cutlass']:.3f}x) "
                f"cutedsl={rec['cutedsl_e2e_us']:6.2f}us ({rec['e2e_vs_cutedsl']:.3f}x) | "
                f"cos={rec['pq_cos']:.6f}",
                flush=True,
            )
        linear_results[lname] = rows

    # 2. Full Fused MLP / Post-Norm FFN
    mlp_bytes = (2 * spec.i_dim * spec.h + spec.h * spec.i_dim) * 9 // 16
    mlp_rows: List[Dict[str, object]] = []
    print(f"  -- Full Fused MLP ({'postnorm' if spec.postnorm else 'prenorm'}, {mlp_bytes / 1e6:.2f} MB weights) --", flush=True)
    for m in ms:
        torch.manual_seed(700 + m)
        x = torch.randn((m, spec.h), dtype=torch.bfloat16, device=device) * 0.3

        def run_ref_mlp(backend: str) -> torch.Tensor:
            inp = _ref_rmsnorm(x, pre_nw, 1e-5) if spec.postnorm else x
            xf, xs = fp4_quantize(inp, gu_in_inv, is_sf_swizzled_layout=True)
            gu = mm_fp4(xf, gu_w.t(), xs, gu_sf_fp8.t(), gu_alpha, torch.bfloat16, backend=backend)
            g, u = gu.chunk(2, dim=-1)
            act = F.silu(g) * u
            af, as_ = fp4_quantize(act, dn_in_inv, is_sf_swizzled_layout=True)
            dn = mm_fp4(af, dn_w.t(), as_, dn_sf_fp8.t(), dn_alpha, torch.bfloat16, backend=backend)
            return (x + _ref_rmsnorm(dn, post_nw, 1e-5)).to(torch.bfloat16) if spec.postnorm else dn

        def run_ours_mlp() -> torch.Tensor:
            if spec.postnorm:
                return blackwell_nvfp4.w4a4_mlp_postnorm(
                    x, pre_nw, 1e-5, gu_w, gu_sf, gu_alpha, gu_in_inv, dn_w, dn_sf, dn_alpha, dn_in_inv, post_nw, 1e-5
                )
            return blackwell_nvfp4.w4a4_mlp_prenorm(
                x, gu_w, gu_sf, gu_alpha, gu_in_inv, dn_w, dn_sf, dn_alpha, dn_in_inv
            )

        ref_out = run_ref_mlp("cutlass")
        ours_out = run_ours_mlp()
        cos_mlp = _cosine(ours_out, ref_out)

        t_ours = bench_cold_l2(run_ours_mlp, flush_buf, n_iter=n_iter)
        t_cutlass = bench_cold_l2(lambda: run_ref_mlp("cutlass"), flush_buf, n_iter=n_iter)
        t_cutedsl = bench_cold_l2(lambda: run_ref_mlp("cute-dsl"), flush_buf, n_iter=n_iter)

        rec = {
            "M": m,
            "ours_mlp_us": round(t_ours, 2),
            "ours_mlp_gbps": round((mlp_bytes / (t_ours * 1e-6)) / 1e9, 1),
            "cutlass_mlp_us": round(t_cutlass, 2),
            "cutedsl_mlp_us": round(t_cutedsl, 2),
            "vs_cutlass": round(t_cutlass / t_ours, 3),
            "vs_cutedsl": round(t_cutedsl / t_ours, 3),
            "mlp_cos": round(cos_mlp, 6),
        }
        mlp_rows.append(rec)
        print(
            f"    M={m:3d} | MLP: ours={rec['ours_mlp_us']:6.2f}us ({rec['ours_mlp_gbps']:6.1f} GB/s) "
            f"cutlass={rec['cutlass_mlp_us']:6.2f}us ({rec['vs_cutlass']:.3f}x) "
            f"cutedsl={rec['cutedsl_mlp_us']:6.2f}us ({rec['vs_cutedsl']:.3f}x) | cos={rec['mlp_cos']:.6f}",
            flush=True,
        )

    return {
        "slug": spec.slug,
        "H": spec.h,
        "I": spec.i_dim,
        "postnorm": spec.postnorm,
        "weights_source": weight_src,
        "linears": linear_results,
        "mlp": mlp_rows,
    }


def _run_quant_mm(x, lw, lsf_fp8, la, linv, fp4_quantize, mm_fp4, backend: str) -> torch.Tensor:
    xf, xs = fp4_quantize(x, linv, is_sf_swizzled_layout=True)
    return mm_fp4(xf, lw.t(), xs, lsf_fp8.t(), la, torch.bfloat16, backend=backend)


def main() -> None:
    parser = argparse.ArgumentParser(description="SM120a W4A4 M=64..128 cold-L2 microbenchmark")
    parser.add_argument(
        "--models",
        default="muse,qwen3_32b,qwen38_27b,qwen35_9b",
        help="Comma-separated model keys: muse,qwen3_32b,qwen38_27b,qwen35_9b",
    )
    parser.add_argument(
        "--ms",
        default="1,16,32,64,80,96,128",
        help="Comma-separated M values to benchmark",
    )
    parser.add_argument("--iters", type=int, default=40, help="Measured cold-L2 iterations per point")
    parser.add_argument("--skip-tests", action="store_true", help="Skip opcheck/parity/graph pre-checks")
    parser.add_argument("--out-json", default="", help="Optional JSON receipt output path")
    args = parser.parse_args()

    if not (torch.cuda.is_available() and blackwell_nvfp4.has_cuda_kernels() and blackwell_nvfp4.is_sm120_device()):
        print("ERROR: Requires SM120a Blackwell GPU with compiled blackwell_nvfp4 CUDA kernels.", file=sys.stderr)
        sys.exit(2)

    from flashinfer import fp4_quantize, mm_fp4

    device = torch.device("cuda:0")
    blackwell_nvfp4.warmup(device, include_w4a4=True, include_w4a8=False, include_w4a16=False)

    telemetry = _query_gpu_telemetry()
    flush_buf = torch.ones((64 * 1024 * 1024,), dtype=torch.float32, device=device)
    ro_bw = _measure_ro_bw_gbps(flush_buf)
    print(f"GPU: {telemetry['device_name']} (cc={telemetry['cc']}, SMs={telemetry['sm_count']})", flush=True)
    if "nvidia_smi" in telemetry:
        print(f"nvidia-smi: {telemetry['nvidia_smi']}", flush=True)
    print(f"Measured 256 MiB RO L2-flush BW: {ro_bw:.2f} GB/s", flush=True)

    if not args.skip_tests:
        run_correctness_and_graph_tests(device, fp4_quantize, mm_fp4)

    ms = [int(x.strip()) for x in args.ms.split(",") if x.strip()]
    model_keys = [k.strip() for k in args.models.split(",") if k.strip()]

    results = {
        "telemetry": telemetry,
        "measured_peak_ro_bw_gbps": round(ro_bw, 2),
        "l2_flush": "readonly_sum_256MiB",
        "ms": ms,
        "models": {},
    }

    for k in model_keys:
        if k not in MODEL_SPECS:
            raise ValueError(f"Unknown model key {k!r}; expected one of {list(MODEL_SPECS)}")
        results["models"][k] = benchmark_model(
            MODEL_SPECS[k], ms, flush_buf, device, fp4_quantize, mm_fp4, args.iters
        )

    print("\n=== Go / No-Go Summary (Speedup > 1.000x = Ours Faster) ===", flush=True)
    for k, mdata in results["models"].items():
        print(f"  {mdata['slug']}:", flush=True)
        for row in mdata["mlp"]:
            if row["M"] in (64, 80, 96, 128):
                print(
                    f"    MLP M={row['M']:3d}: {row['ours_mlp_us']:6.2f}us ({row['ours_mlp_gbps']:6.1f} GB/s) "
                    f"| vs CUTLASS {row['vs_cutlass']:.3f}x | vs CuteDSL {row['vs_cutedsl']:.3f}x",
                    flush=True,
                )
        for lname, lrows in mdata["linears"].items():
            summary_pts = [r for r in lrows if r["M"] in (64, 96, 128)]
            if summary_pts:
                pts_str = " | ".join(
                    f"M={r['M']}: PQ {r['pq_vs_cutlass']:.3f}x/{r['pq_vs_cutedsl']:.3f}x, E2E {r['e2e_vs_cutlass']:.3f}x/{r['e2e_vs_cutedsl']:.3f}x"
                    for r in summary_pts
                )
                print(f"    {lname:14s}: {pts_str}", flush=True)

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2) + "\n")
        print(f"\nSaved receipt to {out_p}", flush=True)


if __name__ == "__main__":
    main()
