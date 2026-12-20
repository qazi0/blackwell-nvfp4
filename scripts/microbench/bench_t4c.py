#!/usr/bin/env python3
"""Standalone correctness + cold-L2 microbenchmark for Tier 4C SM120a Small-M (1..32)
Swap-AB + Split-K W4A16_NVFP4 GEMM & Fused o_proj+post_attn_norm+residual on real weights."""

import json
import os
import time

import torch
import torch.nn.functional as F
from safetensors import safe_open

from sglang.kernels.jit.utils import load_jit
from sglang.srt.layers.quantization.marlin_utils_fp4 import (
    apply_fp4_marlin_linear,
    prepare_nvfp4_layer_for_marlin,
)


def load_t4c_module():
    return load_jit(
        "muse_sm120_w4a16_swapab",
        cuda_files=["gemm/sm120_w4a16_swapab.cuh"],
        cuda_wrappers=[
            ("init_carveouts", "muse_sm120_w4a16::MuseSm120W4A16Ops::init_carveouts"),
            ("w4a16_gemm", "muse_sm120_w4a16::MuseSm120W4A16Ops::w4a16_gemm"),
            ("o_proj_postnorm_res", "muse_sm120_w4a16::MuseSm120W4A16Ops::o_proj_postnorm_res"),
        ],
        extra_cuda_cflags=["-O3"],
    )


def load_tensor(model_dir: str, key: str, device: torch.device):
    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(idx_path):
        with open(idx_path) as f:
            wmap = json.load(f)["weight_map"]
        fname = os.path.join(model_dir, wmap[key])
    else:
        fname = os.path.join(model_dir, "model.safetensors")
    with safe_open(fname, framework="pt", device=str(device)) as sf:
        return sf.get_tensor(key)


class MarlinRefLayer(torch.nn.Module):
    def __init__(self, w: torch.Tensor, ws: torch.Tensor, wgs: torch.Tensor):
        super().__init__()
        self.output_size_per_partition = int(w.shape[0])
        self.input_size_per_partition = int(w.shape[1]) * 2
        self.params_dtype = torch.bfloat16
        self.quant_config = None
        self.weight = torch.nn.Parameter(w.clone(), requires_grad=False)
        self.weight_scale = torch.nn.Parameter(ws.clone(), requires_grad=False)
        self.weight_global_scale = torch.nn.Parameter(
            wgs.reshape(()).to(torch.float32).clone(), requires_grad=False
        )
        prepare_nvfp4_layer_for_marlin(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return apply_fp4_marlin_linear(
            input=x,
            weight=self.weight,
            weight_scale=self.weight_scale,
            weight_global_scale=self.weight_global_scale,
            workspace=self.workspace,
            size_n=self.output_size_per_partition,
            size_k=self.input_size_per_partition,
            bias=None,
        )


def rmsnorm_bf16_ref(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv * w.float()).to(torch.bfloat16)


def bench_cold_l2(fn, flush_bufs, n_warm=10, n_iter=50):
    for _ in range(n_warm):
        _ = flush_bufs[0].sum()
        fn()
    torch.cuda.synchronize()
    times_us = []
    for i in range(n_iter):
        _ = flush_bufs[i % len(flush_bufs)].sum()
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
    print("Compiling Tier 4C SM120a W4A16 Swap-AB kernel via load_jit...", flush=True)
    t0 = time.perf_counter()
    mod = load_t4c_module()
    mod.init_carveouts()
    print(f"Compiled in {time.perf_counter() - t0:.2f}s", flush=True)

    target_dir = os.environ.get("MODEL_DIR", "/models/muse-glimmer-1.5-nvfp4")
    draft_dir = os.environ.get("DRAFT_MODEL_DIR", "/models/muse-glimmer-1.5-nvfp4-assistant")

    pfx = "model.language_model.layers.0"
    qkvg_w = torch.cat(
        [load_tensor(target_dir, f"{pfx}.self_attn.{p}.weight", device) for p in ("q_proj", "k_proj", "v_proj", "gate_proj")],
        dim=0,
    ).contiguous()
    qkvg_ws = torch.cat(
        [load_tensor(target_dir, f"{pfx}.self_attn.{p}.weight_scale", device) for p in ("q_proj", "k_proj", "v_proj", "gate_proj")],
        dim=0,
    ).contiguous()
    qkvg_wgs = load_tensor(target_dir, f"{pfx}.self_attn.q_proj.weight_scale_2", device).float().reshape(1).contiguous()

    o_w = load_tensor(target_dir, f"{pfx}.self_attn.o_proj.weight", device).contiguous()
    o_ws = load_tensor(target_dir, f"{pfx}.self_attn.o_proj.weight_scale", device).contiguous()
    o_wgs = load_tensor(target_dir, f"{pfx}.self_attn.o_proj.weight_scale_2", device).float().reshape(1).contiguous()
    post_attn_norm_w = (1.0 + load_tensor(target_dir, f"{pfx}.post_attention_layernorm.weight", device).float()).to(torch.bfloat16).contiguous()

    fc_w = load_tensor(draft_dir, "fc.weight", device).contiguous()
    fc_ws = load_tensor(draft_dir, "fc.weight_scale", device).contiguous()
    fc_wgs = load_tensor(draft_dir, "fc.weight_scale_2", device).float().reshape(1).contiguous()

    d_gu_w = torch.cat(
        [load_tensor(draft_dir, f"layers.0.mlp.{p}.weight", device) for p in ("gate_proj", "up_proj")],
        dim=0,
    ).contiguous()
    d_gu_ws = torch.cat(
        [load_tensor(draft_dir, f"layers.0.mlp.{p}.weight_scale", device) for p in ("gate_proj", "up_proj")],
        dim=0,
    ).contiguous()
    d_gu_wgs = load_tensor(draft_dir, "layers.0.mlp.gate_proj.weight_scale_2", device).float().reshape(1).contiguous()

    d_dn_w = load_tensor(draft_dir, "layers.0.mlp.down_proj.weight", device).contiguous()
    d_dn_ws = load_tensor(draft_dir, "layers.0.mlp.down_proj.weight_scale", device).contiguous()
    d_dn_wgs = load_tensor(draft_dir, "layers.0.mlp.down_proj.weight_scale_2", device).float().reshape(1).contiguous()

    lm_w = load_tensor(target_dir, "lm_head.weight", device).contiguous()
    lm_ws = load_tensor(target_dir, "lm_head.weight_scale", device).contiguous()
    lm_wgs = load_tensor(target_dir, "lm_head.weight_scale_2", device).float().reshape(1).contiguous()

    shapes = [
        ("attn_qkv_gate", qkvg_w, qkvg_ws, qkvg_wgs),
        ("attn_o_proj", o_w, o_ws, o_wgs),
        ("draft_fc", fc_w, fc_ws, fc_wgs),
        ("draft_gate_up", d_gu_w, d_gu_ws, d_gu_wgs),
        ("draft_down", d_dn_w, d_dn_ws, d_dn_wgs),
        ("lm_head_full", lm_w, lm_ws, lm_wgs),
    ]

    flush_bufs = [torch.ones(64 * 1024 * 1024, dtype=torch.float32, device=device) for _ in range(2)]
    partials = torch.empty((2 * 1024 * 1024,), dtype=torch.float32, device=device)
    all_results = []

    for name, w, ws, wgs in shapes:
        N, K_half = w.shape
        K = K_half * 2
        w_bytes = N * K_half + N * (K // 16)
        ref_mod = MarlinRefLayer(w, ws, wgs)
        print(f"\n=== {name} [{N}, {K}] ({w_bytes / 1e6:.2f} MB) ===", flush=True)
        for M in [1, 8, 16, 32]:
            torch.manual_seed(200 + M)
            x = (torch.randn((M, K), dtype=torch.bfloat16, device=device) * 0.5).contiguous()
            ref_out = ref_mod(x)
            out_t4c = torch.empty((M, N), dtype=torch.bfloat16, device=device)

            def run_t4c():
                mod.w4a16_gemm(x, w, ws, wgs, partials, out_t4c)

            run_t4c()
            torch.cuda.synchronize()

            rf, tf = ref_out.float(), out_t4c.float()
            cos = float(F.cosine_similarity(rf.reshape(1, -1), tf.reshape(1, -1)).item())
            max_abs = float((rf - tf).abs().max().item())

            t_marlin = bench_cold_l2(lambda: ref_mod(x), flush_bufs, n_warm=10, n_iter=50)
            t_t4c = bench_cold_l2(run_t4c, flush_bufs, n_warm=10, n_iter=50)
            bw_t4c = (w_bytes + M * (K + N) * 2) / (t_t4c * 1e-6) / 1e9
            rec = {
                "name": name,
                "M": M,
                "N": N,
                "K": K,
                "cos": round(cos, 7),
                "max_abs": round(max_abs, 5),
                "marlin_us": round(t_marlin, 2),
                "t4c_us": round(t_t4c, 2),
                "t4c_gbs": round(bw_t4c, 1),
                "speedup": round(t_marlin / t_t4c, 3),
            }
            all_results.append(rec)
            print(
                f"M={M:2d} | cos={cos:.7f} max={max_abs:.5f} | "
                f"marlin={t_marlin:6.1f}us -> T4C={t_t4c:6.1f}us ({bw_t4c:6.1f} GB/s) | "
                f"{rec['speedup']:.2f}x",
                flush=True,
            )

        # Also test fused o_proj + post_attn_norm + residual!
        if name == "attn_o_proj":
            print("\n=== attn_o_proj_postnorm_res_fused [6656, 4096] ===", flush=True)
            for M in [1, 8, 16, 32]:
                torch.manual_seed(300 + M)
                x = (torch.randn((M, 4096), dtype=torch.bfloat16, device=device) * 0.5).contiguous()
                res = (torch.randn((M, 6656), dtype=torch.bfloat16, device=device) * 0.5).contiguous()
                out_fused = torch.empty((M, 6656), dtype=torch.bfloat16, device=device)
                eps = 1e-5

                def run_ref_fused():
                    h = ref_mod(x)
                    return res + rmsnorm_bf16_ref(h, post_attn_norm_w, eps)

                def run_t4c_fused():
                    mod.o_proj_postnorm_res(x, w, ws, wgs, post_attn_norm_w, res, eps, partials, out_fused)

                ref_f = run_ref_fused()
                run_t4c_fused()
                torch.cuda.synchronize()

                rf, tf = ref_f.float(), out_fused.float()
                cos = float(F.cosine_similarity(rf.reshape(1, -1), tf.reshape(1, -1)).item())
                max_abs = float((rf - tf).abs().max().item())
                t_ref = bench_cold_l2(run_ref_fused, flush_bufs, n_warm=10, n_iter=50)
                t_fused = bench_cold_l2(run_t4c_fused, flush_bufs, n_warm=10, n_iter=50)
                rec = {
                    "name": "o_proj_postnorm_res_fused",
                    "M": M,
                    "N": 6656,
                    "K": 4096,
                    "cos": round(cos, 7),
                    "max_abs": round(max_abs, 5),
                    "marlin_us": round(t_ref, 2),
                    "t4c_us": round(t_fused, 2),
                    "t4c_gbs": round((w_bytes + M * (4096 + 3 * 6656) * 2) / (t_fused * 1e-6) / 1e9, 1),
                    "speedup": round(t_ref / t_fused, 3),
                }
                all_results.append(rec)
                print(
                    f"M={M:2d} | cos={cos:.7f} max={max_abs:.5f} | "
                    f"ref_3op={t_ref:6.1f}us -> T4C_fused={t_fused:6.1f}us ({rec['t4c_gbs']:6.1f} GB/s) | "
                    f"{rec['speedup']:.2f}x",
                    flush=True,
                )

        del ref_mod
        torch.cuda.empty_cache()

    out_path = os.environ.get("OUT_JSON", "./results/t4c_microbench.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print("SAVED", out_path, flush=True)


if __name__ == "__main__":
    main()
