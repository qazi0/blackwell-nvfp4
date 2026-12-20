#!/usr/bin/env python3
"""Recompute every published benchmark number in sm120-nvfp4 directly from
benchmarks/results/*.json (both Muse-Glimmer-1.5 6-engine shootout and
nvidia/Qwen3-32B-NVFP4 4-arm generality shootout + logit parity).
"""

from __future__ import annotations

import json
import os
import statistics

RES_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "benchmarks",
    "results",
)


def load(name: str) -> dict:
    with open(os.path.join(RES_DIR, name)) as f:
        return json.load(f)


def cell_map(*names: str) -> dict:
    out = {}
    for n in names:
        p = os.path.join(RES_DIR, n)
        if not os.path.exists(p):
            continue
        for r in load(n).get("results", []):
            c = int(r["c"])
            pt = int(r.get("target_prompt_toks", r.get("prompt_toks", 0)))
            pb = "4k" if pt <= 5000 else ("30k" if pt <= 40000 else "240k")
            out[(c, pb)] = r
    return out


def drop_slowest(vals: list[float]) -> float:
    if len(vals) <= 1:
        return vals[0]
    return round(statistics.median(sorted(vals)[1:]), 2)


def print_section(title: str, engines: dict[str, dict], cells: list[tuple[int, str]]) -> None:
    print(f"\n================ {title} ================")
    for key in cells:
        c, pb = key
        metric = "stream_med_tps" if c == 1 else "agg_decode_tps"
        parts = []
        for name, cmap in engines.items():
            r = cmap.get(key)
            if not r or "error" in r:
                parts.append(f"{name}=N/A")
                continue
            val = r.get(metric)
            ttft = r.get("ttft_med_s")
            wall = r["runs"][0]["wall_s"] if r.get("runs") and "wall_s" in r["runs"][0] else None
            extra = f",wall={wall:.2f}s" if (c > 1 and wall is not None) else f",ttft={ttft:.2f}s"
            if c == 1 and pb == "4k" and len(r.get("stream_all_tps") or []) >= 6:
                extra += f",ds={drop_slowest(r['stream_all_tps']):.1f}"
            parts.append(f"{name}={val:.1f}({extra[1:]})")
        print(f"  c={c:<2d} {pb:4s} | " + " | ".join(parts))


def main() -> None:
    # 1. Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2 (6 engines)
    mg_cells = [(1, "4k"), (1, "30k"), (1, "240k"), (4, "4k"), (8, "4k"), (16, "4k"), (8, "30k"), (16, "30k")]
    mg_300 = {
        "Ours(K16+Ring)": cell_map("full_stack_300w_c1ring_k16.json"),
        "Ours(K16)": cell_map("full_stack_300w_k16.json"),
        "Ours(K8)": cell_map("full_stack_300w_k8.json"),
        "SGLang(ctl_post)": cell_map("ctl_post_300w.json"),
        "SGLang(ctl0)": cell_map("ctl0_bench.json"),
        "Meta(muse-inf)": cell_map("shootout_muse_inf_300w.json"),
        "vLLM": cell_map("shootout_vllm_300w_k16.json"),
        "TRT-Edge": cell_map("shootout_trtedge_300w.json"),
        "llama.cpp": cell_map("shootout_llama_300w_c1.json", "shootout_llama_300w_batch4k.json", "shootout_llama_300w_batch30k.json"),
    }
    mg_600 = {
        "Ours(K16)": cell_map("full_stack_600w_k16.json"),
        "Ours(K8)": cell_map("full_stack_600w_k8.json"),
        "SGLang(ctl0)": cell_map("ctl0_600w.json"),
        "Meta(muse-inf)": cell_map("shootout_muse_inf_600w.json"),
        "vLLM": cell_map("shootout_vllm_600w_k16.json"),
        "TRT-Edge": cell_map("shootout_trtedge_600w.json"),
        "llama.cpp": cell_map("shootout_llama_600w_c1.json", "shootout_llama_600w_batch4k.json"),
    }
    print_section("MUSE-GLIMMER-1.5 + DFLASH-2 @ 300 W MAX-Q", mg_300, mg_cells)
    print_section("MUSE-GLIMMER-1.5 + DFLASH-2 @ 600 W STOCK", mg_600, mg_cells)

    # 2. nvidia/Qwen3-32B-NVFP4 (4 arms)
    q3_cells = [(1, "4k"), (1, "30k"), (4, "4k"), (8, "4k"), (16, "4k"), (32, "4k"), (64, "4k")]
    q3_300 = {
        "Ours(sm120-nvfp4)": cell_map("qwen3_sm120_nvfp4_300w.json"),
        "SGLang(cutedsl)": cell_map("qwen3_sglang_cutedsl_300w.json"),
        "SGLang(cutlass)": cell_map("qwen3_sglang_cutlass_300w.json"),
        "vLLM": cell_map("qwen3_vllm_300w.json"),
    }
    q3_600 = {
        "Ours(sm120-nvfp4)": cell_map("qwen3_sm120_nvfp4_600w.json"),
        "SGLang(cutedsl)": cell_map("qwen3_sglang_cutedsl_600w.json"),
        "SGLang(cutlass)": cell_map("qwen3_sglang_cutlass_600w.json"),
        "vLLM": cell_map("qwen3_vllm_600w.json"),
    }
    print_section("QWEN3-32B-NVFP4 @ 300 W MAX-Q", q3_300, q3_cells)
    print_section("QWEN3-32B-NVFP4 @ 600 W STOCK", q3_600, q3_cells)

    # 3. Logit Parity Receipts
    print("\n================ END-TO-END LOGIT PARITY ================")
    for label, fn in [("Muse-Glimmer-1.5 (52L)", "logit_parity_summary.json"), ("Qwen3-32B (64L)", "qwen3_logit_parity_summary.json")]:
        p = os.path.join(RES_DIR, fn)
        if not os.path.exists(p):
            continue
        d = load(fn)
        for bk in ("c1", "c8"):
            b = d[bk]
            print(
                f"  {label:24s} {bk}: first_tok={b['first_token_match']} "
                f"top1={b['prefix_top1_agreement']*100:.2f}% ({b['prefix_aligned_positions']} pos) "
                f"med_KL={b['median_kl_on_identical_prefix']:.6f} mean_KL={b['mean_kl_on_identical_prefix']:.6f}"
            )


if __name__ == "__main__":
    main()
