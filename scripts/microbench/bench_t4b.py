#!/usr/bin/env python3
"""Standalone correctness (4-level numeric & KL parity) + cold-L2 microbenchmark
for Tier 4B SM120a W4A8 (1x128) prescaled FP8xFP4 kernel on real Muse-Glimmer-1.5 weights."""

import json
import os
import sys
import time

import torch
import torch.nn.functional as F
from safetensors import safe_open

from sglang.kernels.jit.utils import load_jit
from sglang.srt.layers.quantization.marlin_utils_fp4 import (
    apply_fp4_marlin_linear,
    prepare_nvfp4_layer_for_marlin,
)


def load_t4b_module():
    return load_jit(
        "muse_sm120_w4a8_gemm",
        cuda_files=["gemm/sm120_w4a8_gemm.cuh"],
        cuda_wrappers=[
            (
                "quant_bf16_to_fp8_1x128",
                "muse_sm120_w4a8::MuseSm120W4A8Ops::quant_bf16_to_fp8_1x128",
            ),
            (
                "w4a8_gemm_1x128",
                "muse_sm120_w4a8::MuseSm120W4A8Ops::w4a8_gemm_1x128",
            ),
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
    print("Compiling Tier 4B SM120a W4A8 kernel via load_jit...", flush=True)
    t0 = time.perf_counter()
    mod = load_t4b_module()
    print(f"Compiled in {time.perf_counter() - t0:.2f}s", flush=True)

    target_dir = os.environ.get("MODEL_DIR", "/models/muse-glimmer-1.5-nvfp4")
    draft_dir = os.environ.get("DRAFT_MODEL_DIR", "/models/muse-glimmer-1.5-nvfp4-assistant")

    # Load real Layer-0 fused qkv_gate [8704, 6656], o_proj [6656, 4096], lm_head [202048, 6656], draft_fc [6656, 33280]
    pfx = "model.language_model.layers.0.self_attn"
    qkvg_w = torch.cat(
        [load_tensor(target_dir, f"{pfx}.{p}.weight", device) for p in ("q_proj", "k_proj", "v_proj", "gate_proj")],
        dim=0,
    ).contiguous()
    qkvg_ws = torch.cat(
        [load_tensor(target_dir, f"{pfx}.{p}.weight_scale", device) for p in ("q_proj", "k_proj", "v_proj", "gate_proj")],
        dim=0,
    ).contiguous()
    qkvg_wgs = load_tensor(target_dir, f"{pfx}.q_proj.weight_scale_2", device).float().reshape(1).contiguous()

    o_w = load_tensor(target_dir, f"{pfx}.o_proj.weight", device).contiguous()
    o_ws = load_tensor(target_dir, f"{pfx}.o_proj.weight_scale", device).contiguous()
    o_wgs = load_tensor(target_dir, f"{pfx}.o_proj.weight_scale_2", device).float().reshape(1).contiguous()

    lm_w = load_tensor(target_dir, "lm_head.weight", device).contiguous()
    lm_ws = load_tensor(target_dir, "lm_head.weight_scale", device).contiguous()
    lm_wgs = load_tensor(target_dir, "lm_head.weight_scale_2", device).float().reshape(1).contiguous()

    fc_w = load_tensor(draft_dir, "fc.weight", device).contiguous()
    fc_ws = load_tensor(draft_dir, "fc.weight_scale", device).contiguous()
    fc_wgs = load_tensor(draft_dir, "fc.weight_scale_2", device).float().reshape(1).contiguous()

    shapes = [
        ("attn_qkv_gate", qkvg_w, qkvg_ws, qkvg_wgs, False),
        ("attn_o_proj", o_w, o_ws, o_wgs, False),
        ("draft_fc", fc_w, fc_ws, fc_wgs, False),
        ("lm_head_full", lm_w, lm_ws, lm_wgs, True),
    ]

    flush_bufs = [torch.empty(64 * 1024 * 1024, dtype=torch.float32, device=device) for _ in range(2)]
    all_results = []

    for name, w, ws, wgs, check_kl in shapes:
        N, K_half = w.shape
        K = K_half * 2
        ref_mod = MarlinRefLayer(w, ws, wgs)
        print(f"\n=== {name} [{N}, {K}] ===", flush=True)
        for M in [48, 64, 128, 256, 1024]:
            torch.manual_seed(100 + M)
            x = torch.randn((M, K), dtype=torch.bfloat16, device=device) * 0.5
            # Inject realistic multi-head / multi-layer scale variation across 128-ch blocks
            blk_scales = torch.exp(torch.randn((1, K // 128, 1), device=device) * 0.6)
            x = (x.view(M, K // 128, 128) * blk_scales).reshape(M, K).to(torch.bfloat16).contiguous()

            ref_out = ref_mod(x)
            m_pad = (M + 3) & ~3
            act_fp8 = torch.empty((M, K), dtype=torch.uint8, device=device)
            act_sc = torch.empty((K // 128, m_pad), dtype=torch.float32, device=device)
            partials = torch.empty((min(7 * M * N, 16 * 1024 * 1024),), dtype=torch.float32, device=device)
            out_w4a8 = torch.empty((M, N), dtype=torch.bfloat16, device=device)

            def run_w4a8():
                mod.quant_bf16_to_fp8_1x128(x, act_fp8, act_sc)
                mod.w4a8_gemm_1x128(act_fp8, act_sc, w, ws, wgs, partials, out_w4a8)

            run_w4a8()
            torch.cuda.synchronize()

            rf = ref_out.float()
            wf = out_w4a8.float()
            cos = float(F.cosine_similarity(rf.reshape(1, -1), wf.reshape(1, -1)).item())
            rel_l2 = float(((rf - wf).norm() / rf.norm().clamp(min=1e-8)).item())
            max_abs = float((rf - wf).abs().max().item())
            kl = None
            top1_match = None
            if check_kl:
                # Apply Muse-Glimmer output_multiplier=0.196116 & softcap=20.0 for true logit KL!
                r_log = 20.0 * torch.tanh(rf * (0.196116 / 20.0))
                w_log = 20.0 * torch.tanh(wf * (0.196116 / 20.0))
                p = F.softmax(r_log, dim=-1)
                log_p = F.log_softmax(r_log, dim=-1)
                log_q = F.log_softmax(w_log, dim=-1)
                kl = float((p * (log_p - log_q)).sum(dim=-1).mean().item())
                top1_match = float((r_log.argmax(dim=-1) == w_log.argmax(dim=-1)).float().mean().item())

            t_marlin = bench_cold_l2(lambda: ref_mod(x), flush_bufs, n_warm=10, n_iter=40)
            t_w4a8 = bench_cold_l2(run_w4a8, flush_bufs, n_warm=10, n_iter=40)
            flops = 2.0 * M * N * K
            tf_marlin = flops / (t_marlin * 1e-6) / 1e12
            tf_w4a8 = flops / (t_w4a8 * 1e-6) / 1e12
            rec = {
                "name": name,
                "M": M,
                "N": N,
                "K": K,
                "cos": round(cos, 6),
                "rel_l2": round(rel_l2, 5),
                "max_abs": round(max_abs, 5),
                "kl": round(kl, 6) if kl is not None else None,
                "top1_match": round(top1_match, 4) if top1_match is not None else None,
                "marlin_us": round(t_marlin, 2),
                "w4a8_us": round(t_w4a8, 2),
                "marlin_tflops": round(tf_marlin, 1),
                "w4a8_tflops": round(tf_w4a8, 1),
                "speedup": round(t_marlin / t_w4a8, 3),
            }
            all_results.append(rec)
            extra = f" | kl={rec['kl']} top1={rec['top1_match']}" if check_kl else ""
            print(
                f"M={M:3d} | cos={cos:.6f} relL2={rel_l2:.4f}{extra} | "
                f"marlin={t_marlin:6.1f}us ({tf_marlin:5.1f}TF) -> W4A8={t_w4a8:6.1f}us ({tf_w4a8:5.1f}TF) | "
                f"{rec['speedup']:.2f}x",
                flush=True,
            )

        del ref_mod
        torch.cuda.empty_cache()

    out_path = os.environ.get("OUT_JSON", "./results/t4b_microbench.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print("SAVED", out_path, flush=True)


if __name__ == "__main__":
    main()
