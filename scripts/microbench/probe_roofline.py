#!/usr/bin/env python3
"""Measure physical GPU 1 SM120a ceilings and Muse-Glimmer-1.5 GEMM kernel baselines.

Measures:
  1. Device-to-device copy and read-only DRAM bandwidth (GB/s)
  2. Large square GEMM compute peaks (BF16, FP8, NVFP4) -> sustained TFLOPS
  3. Exact Muse-Glimmer-1.5 layer shapes across M = 16, 64, 128, 256, 4096:
     - W4A4 NVFP4 backends: flashinfer cutlass, cute-dsl, b12x, marlin
     - W4A16 NVFP4 backends: marlin vs flashinfer mm_bf16_fp4 (cute-dsl-native, cute-dsl)
     - Fused QKV+Gate [8704, 6656] vs 4 separate projections [4096, 256, 256, 4096]
     - Full LM head [202048, 6656] vs pruned [32768, 6656]
  4. Clocks and power draw during steady-state load.
"""

import json
import os
import statistics
import subprocess
import sys
import time

import torch


def query_gpu(gpu_idx: int = 0) -> dict:
    # Inside container with --gpus '"device=1"', torch device 0 is host GPU 1,
    # and nvidia-smi inside container only sees the exposed GPU (index 0).
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,power.draw,power.limit,enforced.power.limit,clocks.sm,clocks.mem,temperature.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip().splitlines()[gpu_idx]
    parts = [p.strip() for p in out.split(",")]
    return {
        "name": parts[0],
        "power_draw_w": float(parts[1]),
        "power_limit_w": float(parts[2]),
        "enforced_power_limit_w": float(parts[3]),
        "sm_clock_mhz": float(parts[4]),
        "mem_clock_mhz": float(parts[5]),
        "temp_c": float(parts[6]),
    }


def bench_fn(fn, warmup: int = 10, iters: int = 40, flush_l2: bool = True) -> float:
    """Return median elapsed time in milliseconds using CUDA events with cold L2."""
    flush_buf = torch.empty((256 * 1024 * 1024 // 4,), dtype=torch.int32, device="cuda") if flush_l2 else None
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times_ms = []
    for _ in range(iters):
        if flush_buf is not None:
            flush_buf.zero_()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        times_ms.append(s.elapsed_time(e))
    return statistics.median(times_ms)


def measure_bandwidth() -> dict:
    n_bytes = 1024 * 1024 * 1024  # 1 GiB
    a = torch.empty((n_bytes // 4,), dtype=torch.float32, device="cuda")
    b = torch.empty_like(a)
    a.fill_(1.0)
    ms_copy = bench_fn(lambda: b.copy_(a), warmup=5, iters=20, flush_l2=False)
    copy_gbps = (2.0 * n_bytes / 1e9) / (ms_copy / 1e3)

    # Read-only reduction (float32 sum)
    ms_read = bench_fn(lambda: a.sum(), warmup=5, iters=20, flush_l2=False)
    read_gbps = (1.0 * n_bytes / 1e9) / (ms_read / 1e3)
    del a, b
    torch.cuda.empty_cache()
    return {
        "d2d_copy_1gib_ms": round(ms_copy, 4),
        "d2d_copy_gbps": round(copy_gbps, 2),
        "readonly_sum_1gib_ms": round(ms_read, 4),
        "readonly_sum_gbps": round(read_gbps, 2),
    }


def measure_compute_peaks() -> dict:
    results = {}
    for dim in (4096, 8192):
        a = torch.randn((dim, dim), dtype=torch.bfloat16, device="cuda")
        b = torch.randn((dim, dim), dtype=torch.bfloat16, device="cuda")
        # Sustained warmup (1.5s) to settle 300 W / 600 W boost clocks
        t_warm = time.perf_counter()
        while time.perf_counter() - t_warm < 1.5:
            torch.mm(a, b)
        torch.cuda.synchronize()
        ms = bench_fn(lambda: torch.mm(a, b), warmup=5, iters=30, flush_l2=False)
        tflops = (2.0 * dim * dim * dim / 1e12) / (ms / 1e3)
        results[f"bf16_{dim}"] = {
            "ms": round(ms, 4),
            "tflops": round(tflops, 2),
            "gpu": query_gpu(),
        }
        del a, b

    # FP8 E4M3 peak via torch._scaled_mm
    for dim in (4096, 8192):
        a = torch.randn((dim, dim), dtype=torch.bfloat16, device="cuda").to(torch.float8_e4m3fn)
        b = torch.randn((dim, dim), dtype=torch.bfloat16, device="cuda").to(torch.float8_e4m3fn).t()
        sa = torch.ones((1,), dtype=torch.float32, device="cuda")
        sb = torch.ones((1,), dtype=torch.float32, device="cuda")
        try:
            t_warm = time.perf_counter()
            while time.perf_counter() - t_warm < 1.5:
                torch._scaled_mm(a, b, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16)
            torch.cuda.synchronize()
            ms = bench_fn(
                lambda: torch._scaled_mm(a, b, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16),
                warmup=5,
                iters=30,
                flush_l2=False,
            )
            tflops = (2.0 * dim * dim * dim / 1e12) / (ms / 1e3)
            results[f"fp8_e4m3_{dim}"] = {
                "ms": round(ms, 4),
                "tflops": round(tflops, 2),
                "gpu": query_gpu(),
            }
        except Exception as exc:
            results[f"fp8_e4m3_{dim}"] = {"error": str(exc)}
        del a, b

    # NVFP4 peak via flashinfer mm_fp4 (cutlass, b12x, cute-dsl)
    import flashinfer

    for dim in (4096, 8192):
        a_bf16 = torch.randn((dim, dim), dtype=torch.bfloat16, device="cuda")
        b_bf16 = torch.randn((dim, dim), dtype=torch.bfloat16, device="cuda")
        gsa = torch.tensor([1.0], dtype=torch.float32, device="cuda")
        gsb = torch.tensor([1.0], dtype=torch.float32, device="cuda")
        a_q, a_sf = flashinfer.fp4_quantize(a_bf16, gsa, is_sf_swizzled_layout=True)
        b_q, b_sf = flashinfer.fp4_quantize(b_bf16, gsb, is_sf_swizzled_layout=True)
        alpha = torch.tensor([1.0], dtype=torch.float32, device="cuda")
        for be in ("cutlass", "b12x", "cute-dsl"):
            try:
                out = torch.empty((dim, dim), dtype=torch.bfloat16, device="cuda")
                t_warm = time.perf_counter()
                while time.perf_counter() - t_warm < 1.5:
                    flashinfer.mm_fp4(
                        a_q, b_q.T, a_sf, b_sf.T, alpha, torch.bfloat16, out=out, backend=be
                    )
                torch.cuda.synchronize()
                ms = bench_fn(
                    lambda: flashinfer.mm_fp4(
                        a_q, b_q.T, a_sf, b_sf.T, alpha, torch.bfloat16, out=out, backend=be
                    ),
                    warmup=5,
                    iters=30,
                    flush_l2=False,
                )
                tflops = (2.0 * dim * dim * dim / 1e12) / (ms / 1e3)
                results[f"nvfp4_{be}_{dim}"] = {
                    "ms": round(ms, 4),
                    "tflops": round(tflops, 2),
                    "gpu": query_gpu(),
                }
            except Exception as exc:
                results[f"nvfp4_{be}_{dim}"] = {"error": str(exc)}
        del a_bf16, b_bf16, a_q, a_sf, b_q, b_sf
    torch.cuda.empty_cache()
    return results


def measure_muse_shapes() -> dict:
    import flashinfer
    from sglang.srt.layers.quantization.marlin_utils_fp4 import (
        apply_fp4_marlin_linear,
        prepare_nvfp4_layer_for_marlin,
    )

    shapes = [
        ("mlp_gate_up", 39936, 6656, "w4a4"),
        ("mlp_down", 6656, 19968, "w4a4"),
        ("attn_qkv_gate_fused", 8704, 6656, "w4a16"),
        ("attn_q_proj", 4096, 6656, "w4a16"),
        ("attn_k_proj", 256, 6656, "w4a16"),
        ("attn_o_proj", 6656, 4096, "w4a16"),
        ("lm_head_full", 202048, 6656, "w4a16"),
        ("lm_head_pruned32k", 32768, 6656, "w4a16"),
        ("draft_fc", 6656, 33280, "w4a16"),
        ("draft_kv_stacked5", 10240, 6656, "w4a16"),
    ]
    ms_list = [16, 64, 128, 256]
    out_data = {}

    for name, N, K, role in shapes:
        w_bytes = N * K * 0.5625
        w_bf16 = torch.randn((N, K), dtype=torch.bfloat16, device="cuda") * 0.02
        gs = torch.tensor([1.0], dtype=torch.float32, device="cuda")
        # Linear unswizzled for Marlin
        w_q_lin, w_sf_lin = flashinfer.fp4_quantize(
            w_bf16, gs, is_sf_swizzled_layout=False
        )
        # Swizzled 128x4 for FlashInfer
        w_q_swz, w_sf_swz = flashinfer.fp4_quantize(
            w_bf16, gs, is_sf_swizzled_layout=True
        )
        # Prepare Marlin layer
        marlin_layer = torch.nn.Module()
        marlin_layer.weight = torch.nn.Parameter(w_q_lin.clone(), requires_grad=False)
        marlin_layer.weight_scale = torch.nn.Parameter(
            w_sf_lin.view(torch.float8_e4m3fn).clone(), requires_grad=False
        )
        marlin_layer.weight_global_scale = torch.nn.Parameter(
            torch.tensor([1.0], dtype=torch.float32, device="cuda"), requires_grad=False
        )
        marlin_layer.params_dtype = torch.bfloat16
        marlin_layer.output_size_per_partition = N
        marlin_layer.input_size_per_partition = K
        prepare_nvfp4_layer_for_marlin(marlin_layer)

        # Prepare FlashInfer cute-dsl-native W4A16
        alpha = torch.tensor([1.0], dtype=torch.float32, device="cuda")

        shape_res = {"N": N, "K": K, "role": role, "weight_mb": round(w_bytes / 1e6, 2), "by_m": {}}
        for M in ms_list:
            x = torch.randn((M, K), dtype=torch.bfloat16, device="cuda") * 0.1
            entry = {}

            # 1. Marlin W4A16
            try:
                t_ms = bench_fn(
                    lambda: apply_fp4_marlin_linear(
                        input=x,
                        weight=marlin_layer.weight,
                        weight_scale=marlin_layer.weight_scale,
                        weight_global_scale=marlin_layer.weight_global_scale,
                        workspace=marlin_layer.workspace,
                        size_n=N,
                        size_k=K,
                        bias=None,
                    ),
                    warmup=8,
                    iters=25,
                    flush_l2=True,
                )
                entry["marlin_w4a16"] = {
                    "us": round(t_ms * 1000, 1),
                    "gbps": round((w_bytes / 1e9) / (t_ms / 1e3), 1),
                    "tflops": round((2.0 * M * N * K / 1e12) / (t_ms / 1e3), 1),
                }
            except Exception as exc:
                entry["marlin_w4a16"] = {"error": str(exc)}

            # 2. FlashInfer W4A16 cute-dsl-native (skip 202048 if too slow to compile? test all!)
            if N <= 40000 or M == 16:
                try:
                    t_ms = bench_fn(
                        lambda: flashinfer.mm_bf16_fp4(
                            x,
                            w_q_swz,
                            w_sf_swz,
                            alpha,
                            backend="cute-dsl-native",
                            out_dtype=torch.bfloat16,
                        ),
                        warmup=5,
                        iters=20,
                        flush_l2=True,
                    )
                    entry["fi_w4a16_cutedsl_native"] = {
                        "us": round(t_ms * 1000, 1),
                        "gbps": round((w_bytes / 1e9) / (t_ms / 1e3), 1),
                        "tflops": round((2.0 * M * N * K / 1e12) / (t_ms / 1e3), 1),
                    }
                except Exception as exc:
                    entry["fi_w4a16_cutedsl_native"] = {"error": str(exc)[:180]}

            # 3. W4A4 FlashInfer backends (for MLP and reference comparison)
            if role == "w4a4" or name in ("attn_qkv_gate_fused", "lm_head_pruned32k"):
                # Quantize time separately
                t_q_ms = bench_fn(
                    lambda: flashinfer.fp4_quantize(x, gs), warmup=8, iters=25, flush_l2=False
                )
                entry["fp4_quantize_us"] = round(t_q_ms * 1000, 1)
                x_q, x_sf = flashinfer.fp4_quantize(x, gs)
                for be in ("cutlass", "cute-dsl", "b12x"):
                    try:
                        y = torch.empty((M, N), dtype=torch.bfloat16, device="cuda")
                        t_ms = bench_fn(
                            lambda: flashinfer.mm_fp4(
                                x_q,
                                w_q_swz.T,
                                x_sf,
                                w_sf_swz.T,
                                alpha,
                                torch.bfloat16,
                                out=y,
                                backend=be,
                            ),
                            warmup=8,
                            iters=25,
                            flush_l2=True,
                        )
                        entry[f"fi_w4a4_{be}"] = {
                            "us": round(t_ms * 1000, 1),
                            "gbps": round((w_bytes / 1e9) / (t_ms / 1e3), 1),
                            "tflops": round((2.0 * M * N * K / 1e12) / (t_ms / 1e3), 1),
                        }
                    except Exception as exc:
                        entry[f"fi_w4a4_{be}"] = {"error": str(exc)[:180]}

            shape_res["by_m"][str(M)] = entry
            print(f"  [{name} M={M}] " + " | ".join(
                f"{k}={v['us']}us({v['gbps']}GB/s)" if isinstance(v, dict) and "us" in v else f"{k}={v}"
                for k, v in entry.items()
            ), flush=True)

        out_data[name] = shape_res
        del w_bf16, w_q_lin, w_sf_lin, w_q_swz, w_sf_swz, marlin_layer
        torch.cuda.empty_cache()

    return out_data


def main():
    out_path = sys.argv[1]
    label = sys.argv[2]
    print(f"=== GPU 1 ROOFLINE PROBE: {label} ===", flush=True)
    gpu_start = query_gpu()
    print("GPU start:", gpu_start, flush=True)
    bw = measure_bandwidth()
    print("BW:", bw, flush=True)
    peaks = measure_compute_peaks()
    print("Compute peaks:", json.dumps(peaks, indent=2), flush=True)
    shapes = measure_muse_shapes()
    gpu_end = query_gpu()
    res = {
        "label": label,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu_start": gpu_start,
        "gpu_end": gpu_end,
        "bandwidth": bw,
        "compute_peaks": peaks,
        "muse_shapes": shapes,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print("SAVED", out_path, flush=True)


if __name__ == "__main__":
    main()
