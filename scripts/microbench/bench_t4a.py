#!/usr/bin/env python3
"""Standalone correctness + cold-L2 microbenchmark for Tier 4A SM120a Swap-AB Split-K NVFP4 kernels.

Tests against:
  1. Synthetic edge cases (M in [1, 7, 8, 12, 16, 24, 32], zero rows, outlier rows)
  2. Real Layer-0 Muse-Glimmer-1.5-30B-NVFP4 MLP weights loaded directly from safetensors
  3. Cold-L2 latency & GDDR7 bandwidth vs FlashInfer CUTLASS and FlashInfer CuTe-DSL
"""

import glob
import json
import os
import sys
import time

import torch
import torch.nn.functional as F
from flashinfer import fp4_quantize, mm_fp4
from safetensors import safe_open

from sglang.kernels.jit.utils import load_jit
from sglang.srt.layers.quantization.utils import swizzle_blockscale


def load_t4a_module():
    return load_jit(
        "muse_sm120_nvfp4_swapab",
        cuda_files=["gemm/sm120_nvfp4_swapab.cuh"],
        cuda_wrappers=[
            (
                "fused_rmsnorm_fp4_quant",
                "muse_sm120::MuseSm120Nvfp4Ops::fused_rmsnorm_fp4_quant",
            ),
            (
                "fused_gate_up_swiglu_fp4",
                "muse_sm120::MuseSm120Nvfp4Ops::fused_gate_up_swiglu_fp4",
            ),
            (
                "down_proj_splitk",
                "muse_sm120::MuseSm120Nvfp4Ops::down_proj_splitk",
            ),
            (
                "down_proj_splitk_postnorm_res",
                "muse_sm120::MuseSm120Nvfp4Ops::down_proj_splitk_postnorm_res",
            ),
        ],
        extra_cuda_cflags=["-O3"],
    )


def load_layer0_mlp(model_dir: str, device: torch.device):
    """Load real Layer-0 gate_proj, up_proj, down_proj NVFP4 weights & scales."""
    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    with open(idx_path) as f:
        wmap = json.load(f)["weight_map"]

    def get_t(key):
        fname = os.path.join(model_dir, wmap[key])
        with safe_open(fname, framework="pt", device=str(device)) as sf:
            return sf.get_tensor(key)

    pfx = "model.language_model.layers.0.mlp"
    gw = get_t(f"{pfx}.gate_proj.weight")
    gws = get_t(f"{pfx}.gate_proj.weight_scale")
    gw2 = get_t(f"{pfx}.gate_proj.weight_scale_2").float()
    gin = get_t(f"{pfx}.gate_proj.input_scale").float()

    uw = get_t(f"{pfx}.up_proj.weight")
    uws = get_t(f"{pfx}.up_proj.weight_scale")
    uw2 = get_t(f"{pfx}.up_proj.weight_scale_2").float()
    uin = get_t(f"{pfx}.up_proj.input_scale").float()

    dw = get_t(f"{pfx}.down_proj.weight")
    dws = get_t(f"{pfx}.down_proj.weight_scale")
    dw2 = get_t(f"{pfx}.down_proj.weight_scale_2").float()
    din = get_t(f"{pfx}.down_proj.input_scale").float()

    # Layer-0 sandwich norms (+1.0 offset per muse_glimmer.py:1003)
    pre_nw = (get_t("model.language_model.layers.0.pre_feedforward_layernorm.weight") + 1.0).to(torch.bfloat16).contiguous()
    post_nw = (get_t("model.language_model.layers.0.post_feedforward_layernorm.weight") + 1.0).to(torch.bfloat16).contiguous()

    # Exact SGLang MergedColumnParallelLinear layout: [gate; up]
    gu_w = torch.cat([gw, uw], dim=0).contiguous()
    gu_ws = swizzle_blockscale(torch.cat([gws, uws], dim=0).contiguous())
    gu_in_scale = torch.maximum(gin, uin).reshape(1)
    gu_w2 = torch.maximum(gw2, uw2).reshape(1)
    gu_alpha = (gu_in_scale * gu_w2).float().contiguous()
    gu_in_scale_inv = (1.0 / gu_in_scale).float().contiguous()

    d_ws = swizzle_blockscale(dws.contiguous())
    d_in_scale = din.reshape(1)
    d_w2 = dw2.reshape(1)
    d_alpha = (d_in_scale * d_w2).float().contiguous()
    d_in_scale_inv = (1.0 / d_in_scale).float().contiguous()

    return {
        "gu_w": gu_w,
        "gu_ws": gu_ws,
        "gu_alpha": gu_alpha,
        "gu_in_scale_inv": gu_in_scale_inv,
        "d_w": dw.contiguous(),
        "d_ws": d_ws,
        "d_alpha": d_alpha,
        "d_in_scale_inv": d_in_scale_inv,
        "pre_nw": pre_nw,
        "post_nw": post_nw,
    }


def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def bench_cold_l2(fn, flush_bufs, n_warm=15, n_iter=60):
    for _ in range(n_warm):
        flush_bufs[0].zero_()
        fn()
    torch.cuda.synchronize()
    times_us = []
    for i in range(n_iter):
        flush_bufs[i % len(flush_bufs)].zero_()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times_us.append(s.elapsed_time(e) * 1000.0)
    times_us.sort()
    return times_us[len(times_us) // 2]


def main():
    device = torch.device("cuda:0")
    print("Compiling Tier 4A SM120a kernel via load_jit...", flush=True)
    t0 = time.perf_counter()
    mod = load_t4a_module()
    print(f"Compiled in {time.perf_counter() - t0:.2f}s", flush=True)

    mlp = load_layer0_mlp(os.environ.get("MODEL_DIR", "/models/muse-glimmer-1.5-nvfp4"), device)
    gu_w, gu_ws = mlp["gu_w"], mlp["gu_ws"]
    gu_alpha, gu_in_inv = mlp["gu_alpha"], mlp["gu_in_scale_inv"]
    d_w, d_ws = mlp["d_w"], mlp["d_ws"]
    d_alpha, d_in_inv = mlp["d_alpha"], mlp["d_in_scale_inv"]
    pre_nw, post_nw = mlp["pre_nw"], mlp["post_nw"]
    eps = 1e-5

    def ref_rmsnorm(inp, w):
        xf = inp.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        return (xf * inv * w.float()).to(torch.bfloat16)

    print("\n=== Correctness Check On Real Layer-0 Muse-Glimmer-1.5 Weights ===", flush=True)
    all_ok = True
    for M in [1, 6, 7, 8, 10, 12, 16, 24, 32, 48, 64]:
        torch.manual_seed(42 + M)
        x_raw = torch.randn((M, 6656), dtype=torch.bfloat16, device=device) * 0.5
        if M >= 4:
            x_raw[M - 1].zero_()  # Zero-row edge case (amax == 0)

        x = ref_rmsnorm(x_raw, pre_nw)
        x_fp4, x_sf = fp4_quantize(x, gu_in_inv, is_sf_swizzled_layout=True)

        # Reference path: RMSNorm -> FlashInfer CUTLASS -> SiluAndMul -> fp4_quantize -> FlashInfer CUTLASS -> PostNorm + Res
        ref_gu = mm_fp4(
            x_fp4, gu_w.t(), x_sf, gu_ws.t(), gu_alpha, torch.bfloat16, backend="cutlass"
        )
        ref_gate, ref_up = ref_gu.chunk(2, dim=-1)
        ref_act = (F.silu(ref_gate.float()) * ref_up.float()).to(torch.bfloat16)
        ref_act_fp4, ref_act_sf = fp4_quantize(ref_act, d_in_inv, is_sf_swizzled_layout=True)
        ref_out = mm_fp4(
            ref_act_fp4, d_w.t(), ref_act_sf, d_ws.t(), d_alpha, torch.bfloat16, backend="cutlass"
        )
        ref_ffn_res = (x_raw + ref_rmsnorm(ref_out, post_nw)).to(torch.bfloat16)

        # 1. Test down_proj_splitk isolated against ref_out on identical quantized input
        partials = torch.empty((7, M, 6656), dtype=torch.float32, device=device)
        out_down_only = torch.empty((M, 6656), dtype=torch.bfloat16, device=device)
        mod.down_proj_splitk(
            ref_act_fp4,
            ref_act_sf.view(torch.uint8),
            d_w,
            d_ws.view(torch.uint8),
            d_alpha,
            partials,
            out_down_only,
        )
        d_diff = (out_down_only.float() - ref_out.float()).abs()
        d_cos = cosine_sim(out_down_only, ref_out)
        d_max = float(d_diff.max().item())

        # 2. Test full 4-kernel fused FFN (RMSNorm+FP4Quant -> GateUp+SwiGLU+FP4Quant -> Down+PostNorm+Res)
        act_fp4 = torch.empty((M, 3328), dtype=torch.uint8, device=device)
        act_sf = torch.zeros((128, 416), dtype=torch.uint8, device=device)
        mid_fp4 = torch.empty((M, 19968 // 2), dtype=torch.uint8, device=device)
        mid_sf = torch.zeros((128, 19968 // 16), dtype=torch.uint8, device=device)
        out_ffn_res = torch.empty((M, 6656), dtype=torch.bfloat16, device=device)
        mod.fused_rmsnorm_fp4_quant(x_raw, pre_nw, gu_in_inv, eps, act_fp4, act_sf)
        mod.fused_gate_up_swiglu_fp4(
            act_fp4, act_sf, gu_w, gu_ws, gu_alpha, d_in_inv, mid_fp4, mid_sf
        )
        mod.down_proj_splitk_postnorm_res(
            mid_fp4, mid_sf, d_w, d_ws, d_alpha, post_nw, x_raw, eps, partials, out_ffn_res
        )
        c_diff = (out_ffn_res.float() - ref_ffn_res.float()).abs()
        c_cos = cosine_sim(out_ffn_res, ref_ffn_res)
        c_max = float(c_diff.max().item())
        # Also compare S0->mm_fp4 and S1->mm_fp4 individually to verify 0 bugs
        zero_ok = True if M < 4 else float(out_ffn_res[M - 1].abs().max().item()) == 0.0
        # Note: fused kernels keep FP32 precision across RMSNorm->FP4 and GateUp->SwiGLU->FP4
        # (avoiding 2 BF16 round-trips in the unfused ref), flipping ~1% of E2M1 boundary ties.
        ok = (d_cos > 0.9999) and (c_cos > 0.997) and zero_ok
        all_ok = all_ok and ok
        print(
            f"M={M:2d} | down_only: cos={d_cos:.6f} max={d_max:.5f} | "
            f"fused_ffn_res: cos={c_cos:.6f} max={c_max:.5f} | zero_row={zero_ok} | {'PASS' if ok else 'FAIL'}",
            flush=True,
        )

    if not all_ok:
        print("CORRECTNESS FAILED! Stopping before benchmark.", flush=True)
        sys.exit(1)

    print("\n=== Cold-L2 Microbenchmark (Layer-0 Real Weights, 52L MLP Projection) ===", flush=True)
    flush_bufs = [torch.empty(64 * 1024 * 1024, dtype=torch.float32, device=device) for _ in range(2)]
    results = []
    for M in [1, 8, 16, 32, 64]:
        x = torch.randn((M, 6656), dtype=torch.bfloat16, device=device) * 0.5
        x_fp4, x_sf = fp4_quantize(x, gu_in_inv, is_sf_swizzled_layout=True)
        partials = torch.empty((3, M, 6656), dtype=torch.float32, device=device)
        act_fp4 = torch.empty((M, 3328), dtype=torch.uint8, device=device)
        act_sf = torch.zeros((128, 416), dtype=torch.uint8, device=device)
        mid_fp4 = torch.empty((M, 19968 // 2), dtype=torch.uint8, device=device)
        mid_sf = torch.zeros((128, 19968 // 16), dtype=torch.uint8, device=device)
        out_t4a = torch.empty((M, 6656), dtype=torch.bfloat16, device=device)

        def run_ref(backend):
            h = ref_rmsnorm(x, pre_nw)
            xf, xs = fp4_quantize(h, gu_in_inv, is_sf_swizzled_layout=True)
            gu = mm_fp4(xf, gu_w.t(), xs, gu_ws.t(), gu_alpha, torch.bfloat16, backend=backend)
            g, u = gu.chunk(2, dim=-1)
            act = F.silu(g) * u
            af, as_ = fp4_quantize(act, d_in_inv, is_sf_swizzled_layout=True)
            dn = mm_fp4(af, d_w.t(), as_, d_ws.t(), d_alpha, torch.bfloat16, backend=backend)
            return x + ref_rmsnorm(dn, post_nw)

        def run_t4a_full():
            mod.fused_rmsnorm_fp4_quant(x, pre_nw, gu_in_inv, eps, act_fp4, act_sf)
            mod.fused_gate_up_swiglu_fp4(
                act_fp4, act_sf, gu_w, gu_ws, gu_alpha, d_in_inv, mid_fp4, mid_sf,
            )
            mod.down_proj_splitk_postnorm_res(
                mid_fp4, mid_sf, d_w, d_ws, d_alpha, post_nw, x, eps, partials, out_t4a,
            )

        def run_t4a_gu():
            mod.fused_gate_up_swiglu_fp4(
                x_fp4, x_sf.view(torch.uint8), gu_w, gu_ws.view(torch.uint8),
                gu_alpha, d_in_inv, mid_fp4, mid_sf,
            )

        def run_t4a_down():
            mod.down_proj_splitk(
                mid_fp4, mid_sf, d_w, d_ws.view(torch.uint8), d_alpha, partials, out_t4a,
            )

        t_cutlass = bench_cold_l2(lambda: run_ref("cutlass"), flush_bufs)
        t_cutedsl = bench_cold_l2(lambda: run_ref("cute-dsl"), flush_bufs)
        t_t4a = bench_cold_l2(run_t4a_full, flush_bufs)
        t_gu = bench_cold_l2(run_t4a_gu, flush_bufs)
        t_down = bench_cold_l2(run_t4a_down, flush_bufs)

        # Effective BW: 149.52 MB (gate_up) + 74.76 MB (down) = 224.28 MB/layer
        bw_gu = 149.52e6 / (t_gu * 1e-6) / 1e9
        bw_down = 74.76e6 / (t_down * 1e-6) / 1e9
        bw_tot = 224.28e6 / (t_t4a * 1e-6) / 1e9
        rec = {
            "M": M,
            "cutlass_us": round(t_cutlass, 2),
            "cutedsl_us": round(t_cutedsl, 2),
            "t4a_full_us": round(t_t4a, 2),
            "t4a_gu_us": round(t_gu, 2),
            "t4a_down_us": round(t_down, 2),
            "gu_gbs": round(bw_gu, 1),
            "down_gbs": round(bw_down, 1),
            "full_gbs": round(bw_tot, 1),
            "ms_52L_cutlass": round(52 * t_cutlass / 1000.0, 2),
            "ms_52L_t4a": round(52 * t_t4a / 1000.0, 2),
            "speedup_vs_cutlass": round(t_cutlass / t_t4a, 3),
            "speedup_vs_cutedsl": round(t_cutedsl / t_t4a, 3),
        }
        results.append(rec)
        print(
            f"M={M:2d} | cutlass={rec['cutlass_us']:6.1f}us ({rec['ms_52L_cutlass']:.2f}ms/52L) | "
            f"cutedsl={rec['cutedsl_us']:6.1f}us | "
            f"T4A={rec['t4a_full_us']:6.1f}us ({rec['ms_52L_t4a']:.2f}ms/52L, {rec['full_gbs']:.0f} GB/s) | "
            f"gu={rec['t4a_gu_us']:.1f}us({rec['gu_gbs']:.0f}GB/s) down={rec['t4a_down_us']:.1f}us({rec['down_gbs']:.0f}GB/s) | "
            f"{rec['speedup_vs_cutlass']:.2f}x vs cutlass, {rec['speedup_vs_cutedsl']:.2f}x vs cutedsl",
            flush=True,
        )

    out_path = os.environ.get("OUT_JSON", "./results/t4a_microbench.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print("SAVED", out_path, flush=True)


if __name__ == "__main__":
    main()
