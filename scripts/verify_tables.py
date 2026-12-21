#!/usr/bin/env python3
"""Recompute every published benchmark number in blackwell-nvfp4 directly from
benchmarks/results/:
  1. Five-engine Muse-Glimmer-1.5 + DFlash-2 hero matrix (RTX PRO 6000, 600 W)
  2. Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2 multi-context & concurrent batch tables
  3. Muse-Glimmer-1.5 muse-turbo (Stage-0 Suffix + V=32 Tree) on RTX PRO 6000 & RTX 5090
  4. nvidia/Qwen3.8-27B-NVFP4 + MTP (4 arms, RTX PRO 6000)
  5. nvidia/Qwen3-32B-NVFP4 (4 arms, RTX PRO 6000)
  6. Layer-0 W4A4 / W4A16 / W4A8 microbenchmarks (RTX PRO 6000 & RTX 5090)
  7. End-to-end greedy logit parity, 300 W SHA256 parity, & RTX 5090 tool-calling gate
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


def load(name: str):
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


def print_section(title: str, engines: dict[str, dict], cells: list[tuple[int, str]], show_step: bool = False) -> None:
    print(f"\n================ {title} ================")
    for key in cells:
        c, pb = key
        parts = []
        for name, cmap in engines.items():
            r = cmap.get(key)
            if not r or "error" in r:
                parts.append(f"{name}=N/A")
                continue
            r0 = r["runs"][0] if r.get("runs") else {}
            if c == 1:
                val = r["stream_med_tps"]
                ttft = r["ttft_med_s"]
                extra = f"ttft={ttft:.2f}s"
                if show_step:
                    st_ms = statistics.median(
                        [s["gen_s"] * 1000.0 / max(s["chunks"], 1) for run in r["runs"] for s in run["streams"]]
                    )
                    extra = f"step={st_ms:.2f}ms,{extra}"
                if pb == "4k" and len(r.get("stream_all_tps") or []) >= 6:
                    extra += f",ds={drop_slowest(r['stream_all_tps']):.1f}"
                parts.append(f"{name}={val:.1f}({extra})")
            else:
                e2e = r["agg_e2e_tps"]
                wall = r0["wall_s"]
                dec = r["agg_decode_tps"]
                st = r0.get("streams") or []
                spread = (max(s["ttft_s"] for s in st) - min(s["ttft_s"] for s in st)) if st else 0.0
                mode = "STAG" if spread > 0.2 else "SYNC"
                parts.append(f"{name}=e2e:{e2e:.1f}/w:{wall:.2f}s/dec:{dec:.1f}[{mode}]")
        print(f"  c={c:<2d} {pb:4s} | " + " | ".join(parts))


def main() -> None:
    mg_cells = [(1, "4k"), (1, "30k"), (1, "240k"), (4, "4k"), (8, "4k"), (16, "4k"), (8, "30k"), (16, "30k")]
    mg_300 = {
        "Ours(K16+Ring)": cell_map("full_stack_300w_c1ring_k16.json"),
        "Ours(K16)": cell_map("full_stack_300w_k16.json"),
        "Ours(K8)": cell_map("full_stack_300w_k8.json"),
        "SGLang(ctl_post)": cell_map("ctl_post_300w.json"),
        "SGLang(ctl0)": cell_map("ctl0_bench.json"),
        "Meta": cell_map("shootout_muse_inf_300w.json"),
        "vLLM": cell_map("shootout_vllm_300w_k16.json"),
        "TRT-Edge": cell_map("shootout_trtedge_300w.json"),
        "llama.cpp": cell_map("shootout_llama_300w_c1.json", "shootout_llama_300w_batch4k.json", "shootout_llama_300w_batch30k.json"),
    }
    mg_600 = {
        "Ours(K8)": cell_map("full_stack_600w_k8.json"),
        "Ours(K16)": cell_map("full_stack_600w_k16.json"),
        "SGLang(ctl0)": cell_map("ctl0_600w.json", "stock_sglang_233k_600w.json"),
        "Meta": cell_map("shootout_muse_inf_600w.json"),
        "vLLM": cell_map("shootout_vllm_600w_k16.json"),
        "TRT-Edge": cell_map("shootout_trtedge_600w.json"),
        "llama.cpp": cell_map("shootout_llama_600w_c1.json", "shootout_llama_600w_batch4k.json"),
    }
    print_section("MUSE-GLIMMER-1.5 + DFLASH-2 @ 300 W MAX-Q", mg_300, mg_cells)
    print_section("MUSE-GLIMMER-1.5 + DFLASH-2 @ 600 W STOCK", mg_600, mg_cells)

    q38_cells = [(1, "4k"), (1, "30k"), (4, "4k"), (8, "4k"), (16, "4k")]
    q38_300 = {
        "Ours": cell_map("qwen38_mtp_blackwell_nvfp4_300w.json"),
        "SGLang(cutedsl)": cell_map("qwen38_mtp_sglang_cutedsl_300w.json"),
        "SGLang(cutlass)": cell_map("qwen38_mtp_sglang_cutlass_300w.json"),
        "vLLM": cell_map("qwen38_mtp_vllm_300w.json"),
    }
    q38_600 = {
        "Ours": cell_map("qwen38_mtp_blackwell_nvfp4_600w.json"),
        "SGLang(cutedsl)": cell_map("qwen38_mtp_sglang_cutedsl_600w.json"),
        "SGLang(cutlass)": cell_map("qwen38_mtp_sglang_cutlass_600w.json"),
        "vLLM": cell_map("qwen38_mtp_vllm_600w.json"),
    }
    print_section("QWEN3.8-27B-NVFP4 + MTP @ 300 W MAX-Q", q38_300, q38_cells, show_step=True)
    print_section("QWEN3.8-27B-NVFP4 + MTP @ 600 W STOCK", q38_600, q38_cells, show_step=True)

    q3_cells = [(1, "4k"), (1, "30k"), (4, "4k"), (8, "4k"), (16, "4k"), (32, "4k"), (64, "4k")]
    q3_300 = {
        "Ours": cell_map("qwen3_sm120_nvfp4_300w.json"),
        "SGLang(cutedsl)": cell_map("qwen3_sglang_cutedsl_300w.json"),
        "SGLang(cutlass)": cell_map("qwen3_sglang_cutlass_300w.json"),
        "vLLM": cell_map("qwen3_vllm_300w.json"),
    }
    q3_600 = {
        "Ours": cell_map("qwen3_sm120_nvfp4_600w.json"),
        "SGLang(cutedsl)": cell_map("qwen3_sglang_cutedsl_600w.json"),
        "SGLang(cutlass)": cell_map("qwen3_sglang_cutlass_600w.json"),
        "vLLM": cell_map("qwen3_vllm_600w.json"),
    }
    print_section("QWEN3-32B-NVFP4 @ 300 W MAX-Q", q3_300, q3_cells)
    print_section("QWEN3-32B-NVFP4 @ 600 W STOCK", q3_600, q3_cells)

    print("\n================ LAYER-0 W4A4 SWAP-AB FFN MICROBENCH (300 W, peak 1504.8 GB/s) ================")
    mb_path = os.path.join(RES_DIR, "t4a_v4_dual_model_microbench.json")
    if os.path.exists(mb_path):
        mb = load("t4a_v4_dual_model_microbench.json")
        for mname, mdata in mb["models"].items():
            print(f"  [{mname}] H={mdata['H']} I={mdata['I']} bytes={mdata['total_weight_scale_bytes']/1e6:.2f} MB")
            for row in mdata["rows"]:
                print(
                    f"    M={row['M']:2d} | ours={row['ours_ffn_us']:5.1f}us ({row['ours_ffn_gbps']:6.1f} GB/s, gu={row['ours_gu_gbps']:6.1f}) "
                    f"| cutlass={row['cutlass_ffn_us']:5.1f}us ({row['speedup_vs_cutlass']:.2f}x) "
                    f"| cutedsl={row['cutedsl_ffn_us']:5.1f}us ({row['speedup_vs_cutedsl']:.2f}x) "
                    f"| dn_cos={row['dn_cos']:.6f} max={row['dn_max_err']:.5f}"
                )
    q38_mb = os.path.join(RES_DIR, "qwen38_27b_layer0_microbench.json")
    if os.path.exists(q38_mb):
        q = load("qwen38_27b_layer0_microbench.json")
        print(f"  [qwen3.8_27b_layer0] H={q['H']} I={q['I']} bytes={q['total_weight_scale_bytes']/1e6:.2f} MB")
        for row in q["rows"]:
            print(
                f"    M={row['M']:2d} | ours={row['ours_mlp_us']:5.1f}us ({row['ours_mlp_gbps']:6.1f} GB/s, gu={row['ours_gu_gbps']:6.1f}) "
                f"| cutlass={row['cutlass_mlp_us']:5.1f}us ({row['speedup_vs_cutlass']:.2f}x) "
                f"| cutedsl={row['cutedsl_mlp_us']:5.1f}us ({row['speedup_vs_cutedsl']:.2f}x) "
                f"| dn_cos={row['dn_cos']:.6f} max={row['dn_max_err']:.5f}"
            )

    print("\n================ END-TO-END LOGIT PARITY ================")
    for label, fn in [
        ("Muse-Glimmer-1.5 (52L)", "logit_parity_summary.json"),
        ("Qwen3.8-27B (64L MTP)", "qwen38_mtp_logit_parity_summary.json"),
        ("Qwen3-32B (64L)", "qwen3_logit_parity_summary.json"),
    ]:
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

    def print_hybrid_suite(title: str, entries: list[tuple[str, str]]) -> None:
        print(f"\n================ {title} ================")
        for panel in ("A_fresh_4k", "B_edit_panel", "L_edit_panel_low", "F_fresh_low"):
            rows_printed = []
            for label, rel in entries:
                p = os.path.join(RES_DIR, rel)
                if not os.path.exists(p):
                    continue
                pd = load(rel).get("panels", {}).get(panel)
                if not pd:
                    continue
                runs = pd if isinstance(pd, list) else pd.get("runs", [])
                if not runs:
                    continue
                decs = [r["decode_tps"] for r in runs]
                p1 = next((r["decode_tps"] for r in runs if "p1" in r.get("name", "")), None)
                extra = f" p1={p1:.1f}" if p1 is not None else ""
                if any("ast_ok" in r for r in runs):
                    eos_n = sum(1 for r in runs if r.get("eos_reached"))
                    ast_n = sum(1 for r in runs if r.get("ast_ok"))
                    echo_n = sum(1 for r in runs if r.get("echo_detected"))
                    extra += f" eos={eos_n}/{len(runs)} ast={ast_n}/{len(runs)} echo={echo_n}/{len(runs)}"
                rows_printed.append(
                    f"  {label:<24s} | mean={statistics.mean(decs):7.1f} med={statistics.median(decs):7.1f} max={max(decs):7.1f}{extra}"
                )
            if rows_printed:
                print(f"  [{panel}]")
                for line in rows_printed:
                    print(line)

    print_hybrid_suite(
        "FIVE-ENGINE HERO MATRIX (PANELS L & F, 1x RTX PRO 6000 BLACKWELL, 600 W)",
        [
            ("blackwell-nvfp4", "hybrid_spec/turbo_v32_cpp_k64_k128_cg_600w.json"),
            ("Meta muse-inference", "hybrid_spec/muse_inference_lf_600w.json"),
            ("vLLM", "hybrid_spec/vllm_lf_600w.json"),
            ("Stock SGLang", "hybrid_spec/stock_sglang_lf_600w.json"),
            ("llama.cpp", "hybrid_spec/llama_cpp_lf_600w.json"),
        ],
    )
    print_hybrid_suite(
        "MUSE-TURBO (STAGE-0 SUFFIX + V=32 TREE) ON 1x RTX PRO 6000 BLACKWELL (96 GB)",
        [
            ("llama.cpp (600W)", "hybrid_spec/llama_cpp_600w.json"),
            ("Stock SGLang (600W)", "hybrid_spec/stock_sglang_600w.json"),
            ("Ours K=16 (600W)", "hybrid_spec/ctl_k16_full_600w.json"),
            ("Ours muse-turbo 600W", "hybrid_spec/turbo_v32_k512_600w.json"),
            ("Ours muse-turbo 300W", "hybrid_spec/turbo_v32_k512_300w.json"),
        ],
    )
    p600 = os.path.join(RES_DIR, "hybrid_spec", "turbo_v32_k512_600w.json")
    p300 = os.path.join(RES_DIR, "hybrid_spec", "turbo_v32_k512_300w.json")
    if os.path.exists(p600) and os.path.exists(p300):
        d6, d3 = load("hybrid_spec/turbo_v32_k512_600w.json"), load("hybrid_spec/turbo_v32_k512_300w.json")
        parity_parts = []
        for pn in ("B_edit_panel", "L_edit_panel_low"):
            r6, r3 = d6["panels"][pn]["runs"], d3["panels"][pn]["runs"]
            hits = sum(1 for a, b in zip(r6, r3) if a["text_sha256"] == b["text_sha256"])
            parity_parts.append(f"{pn}={hits}/{len(r6)}")
        print("\n  300 W vs 600 W SHA256 parity: " + ", ".join(parity_parts))

    t4c_path = os.path.join(RES_DIR, "t4c_v2_microbench.json")
    if os.path.exists(t4c_path):
        t4c = load("t4c_v2_microbench.json")
        lm1 = next((r for r in t4c if r["name"] == "lm_head_full" and r["M"] == 1), None)
        op_rows = [r for r in t4c if r["name"] == "o_proj_postnorm_res_fused"]
        if lm1 and op_rows:
            print(
                f"\n  W4A16 T4C: lm_head@M=1 {lm1['t4c_us']:.2f}us ({lm1['t4c_gbs']:.1f} GB/s, cos={lm1['cos']:.6f}) "
                f"| fused o_proj+norm+res {min(r['t4c_us'] for r in op_rows):.2f}-{max(r['t4c_us'] for r in op_rows):.2f}us "
                f"({min(r['speedup'] for r in op_rows):.2f}x-{max(r['speedup'] for r in op_rows):.2f}x Marlin)"
            )
    t4b_path = os.path.join(RES_DIR, "t4b_v21_microbench.json")
    if os.path.exists(t4b_path):
        t4b = load("t4b_v21_microbench.json")
        op_b = [r for r in t4b if r["name"] == "attn_o_proj" and r["M"] in (48, 64, 128)]
        lm_b = [r for r in t4b if r["name"] == "lm_head_full" and r["M"] >= 64]
        if op_b and lm_b:
            print(
                f"  W4A8 T4B: o_proj M=48..128 {min(r['speedup'] for r in op_b):.2f}x-{max(r['speedup'] for r in op_b):.2f}x Marlin "
                f"| lm_head M=64..1024 {min(r['speedup'] for r in lm_b):.2f}x-{max(r['speedup'] for r in lm_b):.2f}x Marlin"
            )
    print_hybrid_suite(
        "MUSE-TURBO (STAGE-0 SUFFIX + V=32 TREE) ON 1x RTX 5090 (32 GB, 170 SMs)",
        [
            ("Stock SGLang", "rtx5090/rtx5090_stock_sglang.json"),
            ("Ours K=16", "rtx5090/rtx5090_k16.json"),
            ("Ours muse-turbo T4B=0", "rtx5090/rtx5090_muse_turbo_clean.json"),
            ("Ours muse-turbo T4B=1", "rtx5090/rtx5090_muse_turbo.json"),
        ],
    )

    l0_5090 = os.path.join(RES_DIR, "rtx5090", "rtx5090_layer0_autotuned.json")
    if os.path.exists(l0_5090):
        d = load("rtx5090/rtx5090_layer0_autotuned.json")
        print(
            f"\n================ RTX 5090 LAYER-0 W4A4 MICROBENCH "
            f"(170 SMs, peak {d['measured_peak_ro_bw_gbps']} GB/s, autotuned) ================"
        )
        for row in d["rows"]:
            print(
                f"  M={row['M']:2d} | ours={row['t4a_us']:6.2f}us ({row['t4a_gbps']:6.1f} GB/s = {row['pct_peak_ro']:4.1f}%) "
                f"| cutlass={row['cutlass_us']:6.2f}us ({row['vs_cutlass']:.2f}x) "
                f"| cutedsl={row['cutedsl_us']:6.2f}us ({row['vs_cutedsl']:.2f}x) | cos={row['cosine_sim']:.6f}"
            )
    tg_5090 = os.path.join(RES_DIR, "rtx5090", "rtx5090_tool_gate.json")
    if os.path.exists(tg_5090):
        t = load("rtx5090/rtx5090_tool_gate.json")
        print(f"\n  RTX 5090 /v1/responses tool gate: ok={t['ok']} leaked_atem={t['leaked_atem']}")


if __name__ == "__main__":
    main()
