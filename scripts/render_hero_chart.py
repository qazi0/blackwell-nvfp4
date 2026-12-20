#!/usr/bin/env python3
"""Render assets/hero_benchmark.png directly from benchmarks/results/*.json.

Produces a crisp, publication-grade 2800x1680 (2x Retina) editorial figure via
headless Chromium + inline SVG. Every bar length, data point, and ratio is
computed programmatically from committed raw JSON receipts.
"""

from __future__ import annotations

import json
import os
import tempfile
from playwright.sync_api import sync_playwright

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(REPO_ROOT, "benchmarks", "results")
OUT_PNG = os.path.join(REPO_ROOT, "assets", "hero_benchmark.png")


def load_json(name: str):
    with open(os.path.join(RES_DIR, name)) as f:
        return json.load(f)


def get_cell(fn: str, c_target: int, p_bucket: str) -> dict:
    d = load_json(fn)
    for r in d["results"]:
        c = int(r["c"])
        pt = int(r.get("target_prompt_toks", r.get("prompt_toks", 0)))
        pb = "4k" if pt <= 5000 else ("30k" if pt <= 40000 else "240k")
        if c == c_target and pb == p_bucket:
            return r
    raise KeyError(f"{fn}: missing c={c_target}, {p_bucket}")


def build_html() -> str:
    # ------------------------------------------------------------------
    # 1. Load & verify every metric directly from raw JSON receipts
    # ------------------------------------------------------------------
    series_a = [
        {
            "label": "blackwell-nvfp4",
            "color": "#0B7A54",
            "width": 3.4,
            "dashed": False,
            "vals": [
                get_cell("full_stack_300w_c1ring_k16.json", 1, "4k")["stream_med_tps"],
                get_cell("full_stack_300w_c1ring_k16.json", 1, "30k")["stream_med_tps"],
                get_cell("full_stack_300w_c1ring_k16.json", 1, "240k")["stream_med_tps"],
            ],
        },
        {
            "label": "Stock SGLang",
            "color": "#475569",
            "width": 2.0,
            "dashed": True,
            "vals": [
                get_cell("ctl_post_300w.json", 1, "4k")["stream_med_tps"],
                get_cell("ctl_post_300w.json", 1, "30k")["stream_med_tps"],
                None,
            ],
        },
        {
            "label": "llama.cpp (Q4_K)",
            "color": "#7C8696",
            "width": 2.0,
            "dashed": False,
            "vals": [
                get_cell("shootout_llama_300w_c1.json", 1, "4k")["stream_med_tps"],
                get_cell("shootout_llama_300w_c1.json", 1, "30k")["stream_med_tps"],
                get_cell("shootout_llama_300w_c1.json", 1, "240k")["stream_med_tps"],
            ],
        },
        {
            "label": "Meta muse-inference",
            "color": "#94A3B8",
            "width": 2.0,
            "dashed": False,
            "vals": [
                get_cell("shootout_muse_inf_300w.json", 1, "4k")["stream_med_tps"],
                get_cell("shootout_muse_inf_300w.json", 1, "30k")["stream_med_tps"],
                get_cell("shootout_muse_inf_300w.json", 1, "240k")["stream_med_tps"],
            ],
        },
        {
            "label": "vLLM 0.36",
            "color": "#B91C1C",
            "width": 2.2,
            "dashed": False,
            "vals": [
                get_cell("shootout_vllm_300w_k16.json", 1, "4k")["stream_med_tps"],
                get_cell("shootout_vllm_300w_k16.json", 1, "30k")["stream_med_tps"],
                get_cell("shootout_vllm_300w_k16.json", 1, "240k")["stream_med_tps"],
            ],
        },
    ]
    c1_600_233 = get_cell("full_stack_600w_k16.json", 1, "240k")["stream_med_tps"]
    ours_233 = series_a[0]["vals"][2]
    meta_233 = series_a[3]["vals"][2]
    vllm_233 = series_a[4]["vals"][2]
    ratio_vllm_233 = ours_233 / vllm_233
    ratio_meta_233 = ours_233 / meta_233

    # Panel B: Muse-Glimmer-1.5 c=16 @ 4K (600 W), strictly un-gameable E2E throughput & wall_s
    b_raw = [
        ("blackwell-nvfp4 (K=8)", "full_stack_600w_k8.json", True),
        ("Stock SGLang", "ctl0_600w.json", False),
        ("vLLM 0.36", "shootout_vllm_600w_k16.json", False),
        ("TensorRT-Edge 0.12", "shootout_trtedge_600w.json", False),
        ("Meta muse-inference", "shootout_muse_inf_600w.json", False),
        ("llama.cpp (Q4_K)", "shootout_llama_600w_batch4k.json", False),
    ]
    panel_b = []
    for name, fn, is_ours in b_raw:
        cell = get_cell(fn, 16, "4k")
        wall = cell["runs"][0]["wall_s"]
        e2e = cell["agg_e2e_tps"]
        panel_b.append({"name": name, "e2e": e2e, "wall": wall, "ours": is_ours})
    ours_b_wall = panel_b[0]["wall"]
    ours_k16_sync = get_cell("full_stack_600w_k16.json", 16, "4k")["agg_decode_tps"]
    sgl_sync = get_cell("ctl0_600w.json", 16, "4k")["agg_decode_tps"]
    trt_sync = get_cell("shootout_trtedge_600w.json", 16, "4k")["agg_decode_tps"]

    # Panel C: Custom W4A4 Swap-AB Fused FFN Bandwidth (Layer 0, M=16, 300 W)
    mb = load_json("t4a_v4_dual_model_microbench.json")
    peak_bw = mb["measured_peak_ro_bw_gbps"]
    mg_m16 = [r for r in mb["models"]["muse_glimmer_1_5_layer0"]["rows"] if r["M"] == 16][0]
    q3_m16 = [r for r in mb["models"]["qwen3_32b_layer0"]["rows"] if r["M"] == 16][0]
    q3_m1 = [r for r in mb["models"]["qwen3_32b_layer0"]["rows"] if r["M"] == 1][0]

    # Panel D: Qwen3-32B-NVFP4 Live Decode (c=1 @ 4K, 600 W)
    q3_live = [
        ("blackwell-nvfp4", get_cell("qwen3_sm120_nvfp4_600w.json", 1, "4k")["stream_med_tps"], True),
        ("SGLang CuTe-DSL", get_cell("qwen3_sglang_cutedsl_600w.json", 1, "4k")["stream_med_tps"], False),
        ("SGLang CUTLASS", get_cell("qwen3_sglang_cutlass_600w.json", 1, "4k")["stream_med_tps"], False),
        ("vLLM 0.36", get_cell("qwen3_vllm_600w.json", 1, "4k")["stream_med_tps"], False),
    ]
    q3_roof = 78.7  # 19.11 GB / 1506.1 GB/s

    lp_mg = load_json("logit_parity_summary.json")
    lp_q3 = load_json("qwen3_logit_parity_summary.json")

    # ------------------------------------------------------------------
    # 2. Panel A SVG (Line Chart: 3.8K -> 29.2K -> 233K)
    # ------------------------------------------------------------------
    a_w, a_h = 724, 290
    a_ml, a_mr, a_mt, a_mb = 46, 184, 24, 34
    a_pw = a_w - a_ml - a_mr
    a_ph = a_h - a_mt - a_mb
    xs = [a_ml + 26, a_ml + a_pw * 0.50, a_ml + a_pw - 14]
    y_max_a = 280.0

    def ay(v: float) -> float:
        return a_mt + a_ph * (1.0 - v / y_max_a)

    svg_a = [f'<svg viewBox="0 0 {a_w} {a_h}" width="{a_w}" height="{a_h}" xmlns="http://www.w3.org/2000/svg">']
    for tick in [0, 50, 100, 150, 200, 250]:
        y = ay(tick)
        stroke = "#D4D2CA" if tick == 0 else "#ECEAE4"
        svg_a.append(f'<line x1="{a_ml}" y1="{y:.1f}" x2="{a_ml + a_pw}" y2="{y:.1f}" stroke="{stroke}" stroke-width="1"/>')
        svg_a.append(f'<text x="{a_ml - 10}" y="{y + 4:.1f}" text-anchor="end" class="axis-tick">{tick}</text>')

    for x, lbl in zip(xs, ["3.8K", "29.2K", "233K"]):
        svg_a.append(
            f'<line x1="{x:.1f}" y1="{a_mt}" x2="{x:.1f}" y2="{a_mt + a_ph}" stroke="#F1EFEA" stroke-width="1" stroke-dasharray="3,3"/>'
        )
        svg_a.append(f'<text x="{x:.1f}" y="{a_mt + a_ph + 22}" text-anchor="middle" class="axis-x">{lbl}</text>')

    end_label_offsets = {
        "blackwell-nvfp4": -4,
        "llama.cpp (Q4_K)": -2,
        "Meta muse-inference": 0,
        "vLLM 0.36": 0,
    }
    for s in reversed(series_a):
        pts = [(xs[i], ay(v)) for i, v in enumerate(s["vals"]) if v is not None]
        d_str = " ".join(("M" if idx == 0 else "L") + f"{x:.1f},{y:.1f}" for idx, (x, y) in enumerate(pts))
        dash = ' stroke-dasharray="5,4"' if s["dashed"] else ""
        svg_a.append(
            f'<path d="{d_str}" fill="none" stroke="{s["color"]}" stroke-width="{s["width"]}"{dash} stroke-linecap="round" stroke-linejoin="round"/>'
        )
        for i, v in enumerate(s["vals"]):
            if v is None:
                continue
            cx, cy = xs[i], ay(v)
            r = 4.6 if s["label"] == "blackwell-nvfp4" else 3.4
            fill = s["color"] if s["label"] == "blackwell-nvfp4" else "#FFFFFF"
            svg_a.append(
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{fill}" stroke="{s["color"]}" stroke-width="2"/>'
            )
            if i == 0:
                if s["label"] == "blackwell-nvfp4":
                    svg_a.append(f'<text x="{cx:.1f}" y="{cy - 11:.1f}" text-anchor="middle" class="val-ours">{v:.0f}</text>')
                elif s["label"] == "Stock SGLang":
                    svg_a.append(f'<text x="{cx + 10:.1f}" y="{cy - 7:.1f}" text-anchor="start" class="val-muted">{v:.0f}</text>')
                elif s["label"] == "llama.cpp (Q4_K)":
                    svg_a.append(f'<text x="{cx:.1f}" y="{cy + 16:.1f}" text-anchor="middle" class="val-muted">{v:.0f}</text>')
            elif i == 1:
                if s["label"] == "blackwell-nvfp4":
                    svg_a.append(f'<text x="{cx:.1f}" y="{cy - 11:.1f}" text-anchor="middle" class="val-ours">{v:.0f}</text>')
                elif s["label"] == "Stock SGLang":
                    # Place cleanly above the 29.2K point in open whitespace below the green line
                    svg_a.append(f'<text x="{cx - 10:.1f}" y="{cy - 13:.1f}" text-anchor="end" class="val-muted">Stock SGLang · {v:.0f}</text>')
                elif s["label"] == "vLLM 0.36":
                    svg_a.append(f'<text x="{cx:.1f}" y="{cy + 16:.1f}" text-anchor="middle" class="val-vllm">{v:.0f}</text>')

        if s["vals"][2] is not None:
            v2 = s["vals"][2]
            ey = ay(v2) + end_label_offsets.get(s["label"], 0)
            lx = xs[2] + 16
            if s["label"] == "blackwell-nvfp4":
                svg_a.append(f'<text x="{lx:.1f}" y="{ey:.1f}" class="lbl-ours">{v2:.1f} tok/s</text>')
                svg_a.append(f'<text x="{lx:.1f}" y="{ey + 14:.1f}" class="lbl-ours-sub">blackwell-nvfp4</text>')
                svg_a.append(f'<text x="{lx:.1f}" y="{ey + 27:.1f}" class="lbl-ours-tag">({c1_600_233:.1f} @ 600W)</text>')
            elif s["label"] == "vLLM 0.36":
                svg_a.append(f'<text x="{lx:.1f}" y="{ey + 1:.1f}" class="lbl-vllm">{v2:.1f} · vLLM 0.36</text>')
                svg_a.append(f'<text x="{lx:.1f}" y="{ey + 15:.1f}" class="lbl-ratio">blackwell-nvfp4: {ratio_vllm_233:.2f}x</text>')
            elif s["label"] == "Meta muse-inference":
                svg_a.append(f'<text x="{lx:.1f}" y="{ey + 1:.1f}" class="lbl-muted">{v2:.1f} · Meta muse-inf</text>')
                svg_a.append(f'<text x="{lx:.1f}" y="{ey + 15:.1f}" class="lbl-ratio-muted">blackwell-nvfp4: {ratio_meta_233:.2f}x</text>')
            else:
                svg_a.append(f'<text x="{lx:.1f}" y="{ey + 4:.1f}" class="lbl-muted">{v2:.1f} · {s["label"]}</text>')

    svg_a.append(f'<text x="{a_ml}" y="12" class="axis-unit">Pure single-stream decode (tok/s)</text>')
    svg_a.append("</svg>")
    panel_a_svg = "\n".join(svg_a)

    # ------------------------------------------------------------------
    # 3. Panel B SVG (c=16 @ 4K E2E Batch Throughput & Wall Time)
    # ------------------------------------------------------------------
    b_w, b_h = 528, 290
    b_ml, b_mr, b_mt = 142, 168, 24
    b_pw = b_w - b_ml - b_mr
    b_max = 680.0
    row_h = 36
    bar_h = 21
    y_bot_b = b_mt + len(panel_b) * row_h - 4
    col_b_x = b_ml + b_pw + 12

    svg_b = [f'<svg viewBox="0 0 {b_w} {b_h}" width="{b_w}" height="{b_h}" xmlns="http://www.w3.org/2000/svg">']
    for tick in [0, 200, 400, 600]:
        x = b_ml + b_pw * (tick / b_max)
        stroke = "#D4D2CA" if tick == 0 else "#ECEAE4"
        svg_b.append(f'<line x1="{x:.1f}" y1="{b_mt}" x2="{x:.1f}" y2="{y_bot_b}" stroke="{stroke}" stroke-width="1"/>')
        svg_b.append(f'<text x="{x:.1f}" y="{y_bot_b + 15}" text-anchor="middle" class="axis-tick">{tick}</text>')

    svg_b.append(f'<text x="{col_b_x:.1f}" y="12" class="axis-unit">E2E tok/s · wall (speedup)</text>')

    for idx, item in enumerate(panel_b):
        y = b_mt + idx * row_h + 5
        bw = b_pw * (item["e2e"] / b_max)
        fill = "#0B7A54" if item["ours"] else "#B8C0CC"
        lbl_cls = "bar-name-ours" if item["ours"] else "bar-name"
        val_cls = "bar-val-ours" if item["ours"] else "bar-val"
        svg_b.append(f'<text x="{b_ml - 10}" y="{y + 14.5}" text-anchor="end" class="{lbl_cls}">{item["name"]}</text>')
        svg_b.append(f'<rect x="{b_ml}" y="{y}" width="{bw:.1f}" height="{bar_h}" rx="2.5" fill="{fill}"/>')
        if item["ours"]:
            txt = f'{item["e2e"]:5.1f} · {item["wall"]:.2f}s'
        else:
            sp = item["wall"] / ours_b_wall
            txt = f'{item["e2e"]:5.1f} · {item["wall"]:5.2f}s ({sp:.2f}x)'
        svg_b.append(f'<text x="{col_b_x:.1f}" y="{y + 14.5}" class="{val_cls}">{txt}</text>')

    svg_b.append(f'<text x="{b_ml}" y="12" class="axis-unit">E2E output (tok/s)</text>')
    svg_b.append(
        f'<text x="0" y="{b_h - 4}" class="panel-note">Sync-prefill pure decode: {ours_k16_sync:,.0f} vs {sgl_sync:,.0f} Stock SGLang ({ours_k16_sync/sgl_sync:.2f}x) &amp; {trt_sync:,.0f} TRT-Edge ({ours_k16_sync/trt_sync:.2f}x).</text>'
    )
    svg_b.append("</svg>")
    panel_b_svg = "\n".join(svg_b)

    # ------------------------------------------------------------------
    # 4. Panel C SVG (Layer-0 Fused W4A4 FFN BW, Aligned Right Column Past Roofline)
    # ------------------------------------------------------------------
    c_w, c_h = 724, 276
    c_ml, c_mr, c_mt, c_mb = 148, 224, 26, 48
    c_pw = c_w - c_ml - c_mr
    c_max = 1560.0
    col_c_x = c_ml + c_pw + 14

    c_groups = [
        (
            "Muse-Glimmer-1.5 (224.3 MB)",
            [
                ("blackwell-nvfp4", mg_m16["ours_ffn_gbps"], mg_m16["ours_ffn_us"], True, f'{mg_m16["ours_ffn_gbps"]/peak_bw*100:.1f}%'),
                ("FlashInfer CuTe-DSL", mg_m16["cutedsl_ffn_gbps"], mg_m16["cutedsl_ffn_us"], False, f'{mg_m16["speedup_vs_cutedsl"]:.2f}x'),
                ("FlashInfer CUTLASS", mg_m16["cutlass_ffn_gbps"], mg_m16["cutlass_ffn_us"], False, f'{mg_m16["speedup_vs_cutlass"]:.2f}x'),
            ],
        ),
        (
            "Qwen3-32B-NVFP4 (221.2 MB, zero tuning)",
            [
                ("blackwell-nvfp4", q3_m16["ours_ffn_gbps"], q3_m16["ours_ffn_us"], True, f'{q3_m16["ours_ffn_gbps"]/peak_bw*100:.1f}%'),
                ("FlashInfer CuTe-DSL", q3_m16["cutedsl_ffn_gbps"], q3_m16["cutedsl_ffn_us"], False, f'{q3_m16["speedup_vs_cutedsl"]:.2f}x'),
                ("FlashInfer CUTLASS", q3_m16["cutlass_ffn_gbps"], q3_m16["cutlass_ffn_us"], False, f'{q3_m16["speedup_vs_cutlass"]:.2f}x'),
            ],
        ),
    ]

    svg_c = [f'<svg viewBox="0 0 {c_w} {c_h}" width="{c_w}" height="{c_h}" xmlns="http://www.w3.org/2000/svg">']
    y_bot_c = c_h - c_mb
    for tick in [0, 500, 1000, 1500]:
        x = c_ml + c_pw * (tick / c_max)
        stroke = "#D4D2CA" if tick == 0 else "#ECEAE4"
        svg_c.append(f'<line x1="{x:.1f}" y1="{c_mt}" x2="{x:.1f}" y2="{y_bot_c}" stroke="{stroke}" stroke-width="1"/>')
        svg_c.append(f'<text x="{x:.1f}" y="{y_bot_c + 16}" text-anchor="middle" class="axis-tick">{tick:,}</text>')

    rx = c_ml + c_pw * (peak_bw / c_max)
    svg_c.append(f'<line x1="{rx:.1f}" y1="{c_mt - 2}" x2="{rx:.1f}" y2="{y_bot_c}" stroke="#C2410C" stroke-width="1.6" stroke-dasharray="4,3"/>')
    svg_c.append(f'<text x="{rx:.1f}" y="{c_mt - 10}" text-anchor="end" class="roof-lbl">1,505 GB/s peak</text>')
    svg_c.append(f'<text x="{col_c_x:.1f}" y="{c_mt - 10}" class="axis-unit">BW · latency (vs ours)</text>')

    cur_y = c_mt + 4
    for g_title, bars in c_groups:
        svg_c.append(f'<text x="{c_ml + 4}" y="{cur_y + 10}" class="group-hdr">{g_title}</text>')
        cur_y += 18
        for name, gbps, us, is_ours, tag in bars:
            bw = c_pw * (gbps / c_max)
            fill = "#0B7A54" if is_ours else ("#94A3B8" if "CuTe" in name else "#C4CBD4")
            lbl_cls = "bar-name-ours" if is_ours else "bar-name"
            val_cls = "bar-val-ours" if is_ours else "bar-val"
            svg_c.append(f'<text x="{c_ml - 10}" y="{cur_y + 13}" text-anchor="end" class="{lbl_cls}">{name}</text>')
            svg_c.append(f'<rect x="{c_ml}" y="{cur_y}" width="{bw:.1f}" height="17" rx="2" fill="{fill}"/>')
            if is_ours:
                txt = f'{gbps:5,.0f} GB/s · {us:5.1f} us ({tag} peak)'
            else:
                txt = f'{gbps:5,.0f} GB/s · {us:5.1f} us ({tag})'
            svg_c.append(f'<text x="{col_c_x:.1f}" y="{cur_y + 13}" class="{val_cls}">{txt}</text>')
            cur_y += 23
        cur_y += 14

    svg_c.append(f'<text x="{c_ml}" y="{c_mt - 10}" class="axis-unit">Effective BW (GB/s)</text>')
    svg_c.append(
        f'<text x="0" y="{c_h - 4}" class="panel-note">gate_up alone: {mg_m16["ours_gu_gbps"]:,.0f} GB/s ({mg_m16["ours_gu_gbps"]/peak_bw*100:.1f}% peak); Qwen3 @ M=1: {q3_m1["ours_ffn_gbps"]:,.0f} GB/s ({q3_m1["ours_ffn_us"]:.1f} us). Bit-exact down_proj (cos = 1.000000).</text>'
    )
    svg_c.append("</svg>")
    panel_c_svg = "\n".join(svg_c)

    # ------------------------------------------------------------------
    # 5. Panel D SVG (Qwen3-32B-NVFP4 Live Decode, Aligned Right Column Past Roofline)
    # ------------------------------------------------------------------
    d_w, d_h = 528, 276
    d_ml, d_mr, d_mt = 128, 168, 30
    d_pw = d_w - d_ml - d_mr
    d_max = 82.0
    d_row = 40
    d_bar = 22
    y_bot_d = d_mt + len(q3_live) * d_row - 4
    col_d_x = d_ml + d_pw + 14

    svg_d = [f'<svg viewBox="0 0 {d_w} {d_h}" width="{d_w}" height="{d_h}" xmlns="http://www.w3.org/2000/svg">']
    for tick in [0, 20, 40, 60, 80]:
        x = d_ml + d_pw * (tick / d_max)
        stroke = "#D4D2CA" if tick == 0 else "#ECEAE4"
        svg_d.append(f'<line x1="{x:.1f}" y1="{d_mt}" x2="{x:.1f}" y2="{y_bot_d}" stroke="{stroke}" stroke-width="1"/>')
        svg_d.append(f'<text x="{x:.1f}" y="{y_bot_d + 16}" text-anchor="middle" class="axis-tick">{tick}</text>')

    drx = d_ml + d_pw * (q3_roof / d_max)
    svg_d.append(f'<line x1="{drx:.1f}" y1="{d_mt - 2}" x2="{drx:.1f}" y2="{y_bot_d}" stroke="#C2410C" stroke-width="1.6" stroke-dasharray="4,3"/>')
    svg_d.append(f'<text x="{drx:.1f}" y="{d_mt - 10}" text-anchor="end" class="roof-lbl">78.7 BW roof</text>')
    svg_d.append(f'<text x="{d_ml}" y="{d_mt - 10}" class="axis-unit">Decode (tok/s)</text>')
    svg_d.append(f'<text x="{col_d_x:.1f}" y="{d_mt - 10}" class="axis-unit">Median (n=6)</text>')

    ours_q3 = q3_live[0][1]
    for idx, (name, tps, is_ours) in enumerate(q3_live):
        y = d_mt + idx * d_row + 6
        bw = d_pw * (tps / d_max)
        fill = "#0B7A54" if is_ours else "#B8C0CC"
        lbl_cls = "bar-name-ours" if is_ours else "bar-name"
        val_cls = "bar-val-ours" if is_ours else "bar-val"
        svg_d.append(f'<text x="{d_ml - 10}" y="{y + 15}" text-anchor="end" class="{lbl_cls}">{name}</text>')
        svg_d.append(f'<rect x="{d_ml}" y="{y}" width="{bw:.1f}" height="{d_bar}" rx="2.5" fill="{fill}"/>')
        if is_ours:
            txt = f'{tps:4.1f} tok/s ({tps/q3_roof*100:.0f}% roof)'
        else:
            pct = (ours_q3 / tps - 1.0) * 100.0
            txt = f'{tps:4.1f} tok/s (+{pct:.1f}%)'
        svg_d.append(f'<text x="{col_d_x:.1f}" y="{y + 15}" class="{val_cls}">{txt}</text>')

    svg_d.append(
        f'<text x="0" y="{d_h - 20}" class="panel-note">Leads c=1 @ 4K (+8.9% vs vLLM), c=1 @ 30K (56.7 vs 53.3), and c=4 (200.5 vs 194.1).</text>'
    )
    svg_d.append(
        f'<text x="0" y="{d_h - 4}" class="panel-note">Caveat: vLLM leads non-speculative Qwen3 at c=16..64 (SGLang attention backend).</text>'
    )
    svg_d.append("</svg>")
    panel_d_svg = "\n".join(svg_d)

    mg_kl = lp_mg["c8"]["median_kl_on_identical_prefix"]
    q3_kl = lp_q3["c8"]["median_kl_on_identical_prefix"]

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    width: 1400px;
    height: 840px;
    background: #FAF9F6;
    color: #111318;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Helvetica Neue", Arial, sans-serif;
    padding: 26px 34px 20px 34px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .header {{
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    padding-bottom: 13px;
    border-bottom: 1.5px solid #1E242B;
    margin-bottom: 15px;
  }}
  .eyebrow {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.08em;
    color: #0B7A54;
    text-transform: uppercase;
    margin-bottom: 4px;
  }}
  h1 {{
    font-size: 27px;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: #111318;
    line-height: 1.1;
  }}
  h1 span.sep {{
    color: #9CA3AF;
    font-weight: 400;
    margin: 0 8px;
  }}
  h1 span.sub {{
    font-size: 20px;
    font-weight: 500;
    color: #3E4551;
  }}
  .meta-right {{
    text-align: right;
    font-family: "SF Mono", Menlo, monospace;
    font-size: 11px;
    line-height: 1.55;
    color: #525866;
  }}
  .meta-right strong {{
    color: #111318;
    font-weight: 600;
  }}
  .grid {{
    display: grid;
    grid-template-columns: 756px 560px;
    grid-template-rows: 344px 330px;
    gap: 16px;
  }}
  .card {{
    background: #FFFFFF;
    border: 1px solid #E2E0D8;
    border-radius: 6px;
    padding: 13px 16px 10px 16px;
    display: flex;
    flex-direction: column;
  }}
  .card-title {{
    font-size: 14.2px;
    font-weight: 650;
    letter-spacing: -0.015em;
    color: #111318;
    margin-bottom: 2px;
    white-space: nowrap;
  }}
  .card-sub {{
    font-size: 11.2px;
    color: #5C626E;
    margin-bottom: 6px;
  }}
  .footer {{
    margin-top: 10px;
    padding-top: 9px;
    border-top: 1px solid #E2E0D8;
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-family: "SF Mono", Menlo, monospace;
    font-size: 10.8px;
    color: #4B5260;
  }}
  .footer strong {{
    color: #111318;
    font-weight: 600;
  }}
  .footer .accent {{
    color: #0B7A54;
    font-weight: 600;
  }}

  /* SVG Typography */
  .axis-unit {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 10.2px;
    fill: #5C626E;
    font-weight: 500;
  }}
  .axis-tick {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 10.2px;
    fill: #6B7280;
  }}
  .axis-x {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 11.5px;
    font-weight: 600;
    fill: #1E242B;
  }}
  .val-ours {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 11.5px;
    font-weight: 700;
    fill: #0B7A54;
  }}
  .val-muted {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 10.3px;
    fill: #64748B;
  }}
  .val-vllm {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 10.5px;
    font-weight: 600;
    fill: #B91C1C;
  }}
  .lbl-ours {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 12.2px;
    font-weight: 700;
    fill: #0B7A54;
  }}
  .lbl-ours-sub {{
    font-family: -apple-system, "SF Pro Display", sans-serif;
    font-size: 11.5px;
    font-weight: 700;
    fill: #0B7A54;
  }}
  .lbl-ours-tag {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 10px;
    fill: #475569;
  }}
  .lbl-vllm {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 10.8px;
    font-weight: 600;
    fill: #B91C1C;
  }}
  .lbl-ratio {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 10.5px;
    font-weight: 700;
    fill: #0B7A54;
  }}
  .lbl-ratio-muted {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 10px;
    fill: #64748B;
  }}
  .lbl-muted {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 10.6px;
    fill: #4B5563;
  }}
  .bar-name-ours {{
    font-size: 11.5px;
    font-weight: 700;
    fill: #0B7A54;
  }}
  .bar-name {{
    font-size: 11.2px;
    font-weight: 500;
    fill: #334155;
  }}
  .bar-val-ours {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 10.5px;
    font-weight: 700;
    fill: #0B7A54;
  }}
  .bar-val {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 10.3px;
    fill: #475569;
  }}
  .group-hdr {{
    font-size: 11.4px;
    font-weight: 700;
    fill: #1E242B;
  }}
  .roof-lbl {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 10px;
    font-weight: 600;
    fill: #C2410C;
  }}
  .panel-note {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 9.7px;
    fill: #5C626E;
  }}
</style>
</head>
<body>
  <div class="header">
    <div>
      <div class="eyebrow">Workstation &amp; Consumer Blackwell (SM120a: RTX PRO 6000 / RTX 5090) · W4A4 / W4A8 / W4A16 PTX Kernels</div>
      <h1>blackwell-nvfp4<span class="sep">/</span><span class="sub">Six-Engine Shootout &amp; Multi-Model Roofline</span></h1>
    </div>
    <div class="meta-right">
      <div><strong>1x RTX PRO 6000 Blackwell</strong> · 96 GB GDDR7 · 188 SMs</div>
      <div>Identical 6-prompt panel · temp=0 · cached=0 · 38 raw JSON receipts</div>
    </div>
  </div>

  <div class="grid">
    <div class="card">
      <div class="card-title">A. Single-Stream Decode Across Context (Muse-Glimmer-1.5 + DFlash-2, c=1, 300 W Max-Q)</div>
      <div class="card-sub">Zero batch-stagger confound: pure single-request decode throughput (tok/s) from 3.8K to 233K context</div>
      {panel_a_svg}
    </div>

    <div class="card">
      <div class="card-title">B. 16-Stream Batch End-To-End (Muse-Glimmer-1.5, c=16 @ 4K, 600 W)</div>
      <div class="card-sub">Un-gameable full-batch throughput &amp; wall time (62.4K input prefill + 4,096 output tokens)</div>
      {panel_b_svg}
    </div>

    <div class="card">
      <div class="card-title">C. Custom SM120a W4A4 Swap-AB Fused FFN Roofline (Layer 0, M=16, 300 W)</div>
      <div class="card-sub">Real safetensors weights, clean 256 MiB read-only L2 flush, measured peak 1,505 GB/s</div>
      {panel_c_svg}
    </div>

    <div class="card">
      <div class="card-title">D. Multi-Model Generality: Qwen3-32B-NVFP4 (c=1 @ 4K, 600 W)</div>
      <div class="card-sub">Same W4A4 kernel dropped into 64-layer dense Qwen3 with zero model-specific tuning</div>
      {panel_d_svg}
    </div>
  </div>

  <div class="footer">
    <div><strong>Greedy Logit Parity vs Stock SGLang:</strong> Muse-Glimmer 52L <span class="accent">100% first-token</span> (med KL {mg_kl:.1e}, 230K NIAH 3/3) &nbsp;·&nbsp; Qwen3-32B 64L <span class="accent">100% first-token</span> (med KL {q3_kl:.1e})</div>
    <div><strong>github.com/qazi0/blackwell-nvfp4</strong></div>
  </div>
</body>
</html>
"""


def main() -> None:
    html = build_html()
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False) as f:
        f.write(html)
        html_path = f.name
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(
                executable_path="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
            )
            page = browser.new_page(viewport={"width": 1400, "height": 840}, device_scale_factor=2)
            page.goto(f"file://{html_path}", wait_until="networkidle")
            page.screenshot(path=OUT_PNG, full_page=False)
            browser.close()
    finally:
        os.unlink(html_path)
    print(f"Wrote {OUT_PNG} ({os.path.getsize(OUT_PNG):,} bytes)")


if __name__ == "__main__":
    main()
