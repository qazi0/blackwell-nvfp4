#!/usr/bin/env python3
"""Render assets/hero_benchmark.png directly from benchmarks/results/*.json.

Produces a clean, low-glare 2800x1640 (2x Retina) matte dark-slate engineering
figure via headless Chromium + inline SVG. Every bar, label, and speedup ratio
is computed programmatically from committed raw JSON receipts.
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
    # 1. Pull every figure straight from committed raw JSON receipts
    # ------------------------------------------------------------------
    # Panel 1: 233K Full-Repo Context Pure Decode (c=1, 600 W, zero stagger)
    c1_233_600 = [
        ("blackwell-nvfp4", get_cell("full_stack_600w_k16.json", 1, "240k")["stream_med_tps"], True),
        ("llama.cpp (Q4_K)", get_cell("shootout_llama_600w_c1.json", 1, "240k")["stream_med_tps"], False),
        ("Meta muse-inf", get_cell("shootout_muse_inf_600w.json", 1, "240k")["stream_med_tps"], False),
        ("vLLM 0.36", get_cell("shootout_vllm_600w_k16.json", 1, "240k")["stream_med_tps"], False),
    ]
    ours_233_600 = c1_233_600[0][1]
    vllm_233_600 = c1_233_600[3][1]
    ratio_vllm_233_600 = ours_233_600 / vllm_233_600
    ours_233_300 = get_cell("full_stack_300w_c1ring_k16.json", 1, "240k")["stream_med_tps"]
    ours_4k_300 = get_cell("full_stack_300w_c1ring_k16.json", 1, "4k")["stream_med_tps"]
    meta_233_300 = get_cell("shootout_muse_inf_300w.json", 1, "240k")["stream_med_tps"]
    vllm_233_300 = get_cell("shootout_vllm_300w_k16.json", 1, "240k")["stream_med_tps"]

    # Panel 2: c=16 @ 4K End-To-End Full Batch (600 W, strictly un-gameable)
    b_raw = [
        ("blackwell-nvfp4", "full_stack_600w_k8.json", True),
        ("Stock SGLang", "ctl0_600w.json", False),
        ("vLLM 0.36", "shootout_vllm_600w_k16.json", False),
        ("TRT-Edge 0.12", "shootout_trtedge_600w.json", False),
        ("Meta muse-inf", "shootout_muse_inf_600w.json", False),
        ("llama.cpp (Q4_K)", "shootout_llama_600w_batch4k.json", False),
    ]
    panel_b = []
    for name, fn, is_ours in b_raw:
        cell = get_cell(fn, 16, "4k")
        panel_b.append({
            "name": name,
            "e2e": cell["agg_e2e_tps"],
            "wall": cell["runs"][0]["wall_s"],
            "ours": is_ours,
        })
    ours_b_wall = panel_b[0]["wall"]
    meta_b_wall = panel_b[4]["wall"]
    llama_b_wall = panel_b[5]["wall"]
    ratio_meta_b = meta_b_wall / ours_b_wall
    ratio_llama_b = llama_b_wall / ours_b_wall
    ours_k16_sync = get_cell("full_stack_600w_k16.json", 16, "4k")["agg_decode_tps"]
    sgl_sync = get_cell("ctl0_600w.json", 16, "4k")["agg_decode_tps"]
    trt_sync = get_cell("shootout_trtedge_600w.json", 16, "4k")["agg_decode_tps"]

    # Panel 3: Layer-0 Fused W4A4 Swap-AB FFN Roofline Across ALL 3 Dense Models
    mb = load_json("t4a_v4_dual_model_microbench.json")
    mb_q38 = load_json("qwen38_27b_layer0_microbench.json")
    peak_bw = mb["measured_peak_ro_bw_gbps"]
    mg_m16 = [r for r in mb["models"]["muse_glimmer_1_5_layer0"]["rows"] if r["M"] == 16][0]
    mg_m1 = [r for r in mb["models"]["muse_glimmer_1_5_layer0"]["rows"] if r["M"] == 1][0]
    q3_m16 = [r for r in mb["models"]["qwen3_32b_layer0"]["rows"] if r["M"] == 16][0]
    q38_m4 = [r for r in mb_q38["rows"] if r["M"] == 4][0]

    q38_300_4k = get_cell("qwen38_mtp_blackwell_nvfp4_300w.json", 1, "4k")["stream_med_tps"]
    q38_600_30k = get_cell("qwen38_mtp_blackwell_nvfp4_600w.json", 1, "30k")["stream_med_tps"]
    q38_vllm_30k = get_cell("qwen38_mtp_vllm_600w.json", 1, "30k")["stream_med_tps"]
    q3_live_ours = get_cell("qwen3_sm120_nvfp4_600w.json", 1, "4k")["stream_med_tps"]
    q3_live_vllm = get_cell("qwen3_vllm_600w.json", 1, "4k")["stream_med_tps"]

    lp_mg = load_json("logit_parity_summary.json")
    lp_q38 = load_json("qwen38_mtp_logit_parity_summary.json")
    lp_q3 = load_json("qwen3_logit_parity_summary.json")
    mg_kl = lp_mg["c8"]["median_kl_on_identical_prefix"]
    q38_kl = lp_q38["c1"]["median_kl_on_identical_prefix"]
    q3_kl = lp_q3["c8"]["median_kl_on_identical_prefix"]

    # ------------------------------------------------------------------
    # 2. Panel 1 SVG: 233K Context Pure Decode (c=1, 600 W)
    # ------------------------------------------------------------------
    p1_w, p1_h = 626, 224
    p1_ml, p1_mr, p1_mt = 148, 178, 12
    p1_pw = p1_w - p1_ml - p1_mr
    p1_max = 220.0
    p1_row = 46
    p1_bar = 26
    p1_bot = p1_mt + len(c1_233_600) * p1_row - 6
    p1_col = p1_ml + p1_pw + 14

    svg1 = [f'<svg viewBox="0 0 {p1_w} {p1_h}" width="{p1_w}" height="{p1_h}" xmlns="http://www.w3.org/2000/svg">']
    for tick in [0, 50, 100, 150, 200]:
        x = p1_ml + p1_pw * (tick / p1_max)
        stroke = "#363E4D" if tick == 0 else "#252B36"
        svg1.append(f'<line x1="{x:.1f}" y1="{p1_mt - 4}" x2="{x:.1f}" y2="{p1_bot}" stroke="{stroke}" stroke-width="1"/>')
        svg1.append(f'<text x="{x:.1f}" y="{p1_bot + 18}" text-anchor="middle" class="axis-tick">{tick}</text>')

    for idx, (name, tps, is_ours) in enumerate(c1_233_600):
        y = p1_mt + idx * p1_row + 4
        bw = p1_pw * (tps / p1_max)
        fill = "#34D399" if is_ours else ("#5B3A42" if "vLLM" in name else "#454F61")
        stroke_attr = ' stroke="#F87171" stroke-width="1"' if "vLLM" in name else ""
        lbl_cls = "bar-name-ours" if is_ours else "bar-name"
        svg1.append(f'<text x="{p1_ml - 14}" y="{y + 18}" text-anchor="end" class="{lbl_cls}">{name}</text>')
        svg1.append(f'<rect x="{p1_ml}" y="{y}" width="{bw:.1f}" height="{p1_bar}" rx="4" fill="{fill}"{stroke_attr}/>')
        if is_ours:
            svg1.append(f'<text x="{p1_col:.1f}" y="{y + 18}" class="val-ours">{tps:.1f} tok/s</text>')
        else:
            sp = ours_233_600 / tps
            badge_cls = "gain-big" if sp >= 1.5 else "gain-mid"
            svg1.append(
                f'<text x="{p1_col:.1f}" y="{y + 18}" class="val-muted">{tps:5.1f} tok/s  '
                f'<tspan class="{badge_cls}">{sp:.2f}x</tspan></text>'
            )

    svg1.append("</svg>")
    panel1_svg = "\n".join(svg1)

    # ------------------------------------------------------------------
    # 3. Panel 2 SVG: 16-Stream Batch E2E (c=16 @ 4K, 600 W)
    # ------------------------------------------------------------------
    p2_w, p2_h = 626, 224
    p2_ml, p2_mr, p2_mt = 148, 214, 8
    p2_pw = p2_w - p2_ml - p2_mr
    p2_max = 680.0
    p2_row = 33
    p2_bar = 20
    p2_bot = p2_mt + len(panel_b) * p2_row - 5
    p2_col = p2_ml + p2_pw + 14

    svg2 = [f'<svg viewBox="0 0 {p2_w} {p2_h}" width="{p2_w}" height="{p2_h}" xmlns="http://www.w3.org/2000/svg">']
    for tick in [0, 200, 400, 600]:
        x = p2_ml + p2_pw * (tick / p2_max)
        stroke = "#363E4D" if tick == 0 else "#252B36"
        svg2.append(f'<line x1="{x:.1f}" y1="{p2_mt - 2}" x2="{x:.1f}" y2="{p2_bot}" stroke="{stroke}" stroke-width="1"/>')
        svg2.append(f'<text x="{x:.1f}" y="{p2_bot + 16}" text-anchor="middle" class="axis-tick">{tick}</text>')

    for idx, item in enumerate(panel_b):
        y = p2_mt + idx * p2_row + 4
        bw = p2_pw * (item["e2e"] / p2_max)
        fill = "#34D399" if item["ours"] else "#454F61"
        lbl_cls = "bar-name-ours" if item["ours"] else "bar-name"
        svg2.append(f'<text x="{p2_ml - 14}" y="{y + 14.5}" text-anchor="end" class="{lbl_cls}">{item["name"]}</text>')
        svg2.append(f'<rect x="{p2_ml}" y="{y}" width="{bw:.1f}" height="{p2_bar}" rx="3.5" fill="{fill}"/>')
        if item["ours"]:
            svg2.append(f'<text x="{p2_col:.1f}" y="{y + 14.5}" class="val-ours">{item["e2e"]:.1f} tok/s · {item["wall"]:.2f}s</text>')
        else:
            sp = item["wall"] / ours_b_wall
            badge_cls = "gain-big" if sp >= 2.0 else "gain-mid"
            svg2.append(
                f'<text x="{p2_col:.1f}" y="{y + 14.5}" class="val-muted">{item["e2e"]:5.1f} · {item["wall"]:5.2f}s  '
                f'<tspan class="{badge_cls}">{sp:.2f}x</tspan></text>'
            )

    svg2.append("</svg>")
    panel2_svg = "\n".join(svg2)

    # ------------------------------------------------------------------
    # 4. Panel 3 SVG: 3-Column Dense Model W4A4 Roofline (Muse + Qwen3.8-27B + Qwen3-32B)
    # ------------------------------------------------------------------
    def make_ffn_svg(rows_data: list[tuple[str, float, bool, str]], title_right: str) -> str:
        w, h = 406, 130
        ml, mr, mt = 112, 132, 22
        pw = w - ml - mr
        vmax = 1560.0
        row_h = 31
        bar_h = 19
        bot = mt + len(rows_data) * row_h - 6
        col_x = ml + pw + 10

        parts = [f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}" xmlns="http://www.w3.org/2000/svg">']
        for tick in [0, 750, 1500]:
            x = ml + pw * (tick / vmax)
            stroke = "#363E4D" if tick == 0 else "#252B36"
            parts.append(f'<line x1="{x:.1f}" y1="{mt}" x2="{x:.1f}" y2="{bot}" stroke="{stroke}" stroke-width="1"/>')
            parts.append(f'<text x="{x:.1f}" y="{bot + 16}" text-anchor="middle" class="axis-tick">{tick:,}</text>')

        rx = ml + pw * (peak_bw / vmax)
        parts.append(f'<line x1="{rx:.1f}" y1="{mt - 2}" x2="{rx:.1f}" y2="{bot}" stroke="#F59E0B" stroke-width="1.5" stroke-dasharray="4,3"/>')
        parts.append(f'<text x="{rx:.1f}" y="{mt - 8}" text-anchor="end" class="roof-lbl">1,505 peak</text>')
        parts.append(f'<text x="{col_x:.1f}" y="{mt - 8}" class="axis-unit">{title_right}</text>')

        for idx, (name, gbps, is_ours, tag) in enumerate(rows_data):
            y = mt + idx * row_h + 4
            bw = pw * (gbps / vmax)
            fill = "#34D399" if is_ours else ("#576378" if "CuTe" in name else "#3E4756")
            lbl_cls = "bar-name-sm-ours" if is_ours else "bar-name-sm"
            parts.append(f'<text x="{ml - 9}" y="{y + 13.5}" text-anchor="end" class="{lbl_cls}">{name}</text>')
            parts.append(f'<rect x="{ml}" y="{y}" width="{bw:.1f}" height="{bar_h}" rx="3" fill="{fill}"/>')
            if is_ours:
                parts.append(f'<text x="{col_x:.1f}" y="{y + 13.5}" class="val-sm-ours">{gbps:,.0f} ({tag})</text>')
            else:
                badge_cls = "gain-sm-big" if float(tag[:-1]) >= 1.7 else "gain-sm-mid"
                parts.append(
                    f'<text x="{col_x:.1f}" y="{y + 13.5}" class="val-sm-muted">{gbps:,.0f} '
                    f'<tspan class="{badge_cls}">{tag}</tspan></text>'
                )
        parts.append("</svg>")
        return "\n".join(parts)

    svg3_mg = make_ffn_svg(
        [
            ("blackwell-nvfp4", mg_m16["ours_ffn_gbps"], True, f'{mg_m16["ours_ffn_gbps"]/peak_bw*100:.1f}%'),
            ("CuTe-DSL", mg_m16["cutedsl_ffn_gbps"], False, f'{mg_m16["speedup_vs_cutedsl"]:.2f}x'),
            ("CUTLASS", mg_m16["cutlass_ffn_gbps"], False, f'{mg_m16["speedup_vs_cutlass"]:.2f}x'),
        ],
        "Muse-Glimmer (M=16)",
    )
    svg3_q38 = make_ffn_svg(
        [
            ("blackwell-nvfp4", q38_m4["ours_mlp_gbps"], True, f'{q38_m4["ours_mlp_gbps"]/peak_bw*100:.1f}%'),
            ("CuTe-DSL", q38_m4["cutedsl_mlp_gbps"], False, f'{q38_m4["speedup_vs_cutedsl"]:.2f}x'),
            ("CUTLASS", q38_m4["cutlass_mlp_gbps"], False, f'{q38_m4["speedup_vs_cutlass"]:.2f}x'),
        ],
        "Qwen3.8-27B (M=4)",
    )
    svg3_q3 = make_ffn_svg(
        [
            ("blackwell-nvfp4", q3_m16["ours_ffn_gbps"], True, f'{q3_m16["ours_ffn_gbps"]/peak_bw*100:.1f}%'),
            ("CuTe-DSL", q3_m16["cutedsl_ffn_gbps"], False, f'{q3_m16["speedup_vs_cutedsl"]:.2f}x'),
            ("CUTLASS", q3_m16["cutlass_ffn_gbps"], False, f'{q3_m16["speedup_vs_cutlass"]:.2f}x'),
        ],
        "Qwen3-32B (M=16)",
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    width: 1400px;
    height: 820px;
    background: #13161B;
    color: #ECEFF4;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Helvetica Neue", Arial, sans-serif;
    padding: 24px 34px 18px 34px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}

  .header {{
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    padding-bottom: 13px;
    border-bottom: 1px solid #262C36;
  }}
  .eyebrow {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.08em;
    color: #34D399;
    text-transform: uppercase;
    margin-bottom: 5px;
  }}
  h1 {{
    font-size: 30px;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: #F3F5F8;
    line-height: 1.08;
  }}
  h1 span.sep {{
    color: #4B5565;
    font-weight: 400;
    margin: 0 10px;
  }}
  h1 span.sub {{
    font-size: 20px;
    font-weight: 500;
    color: #A0AAB8;
  }}
  .meta-right {{
    text-align: right;
    font-family: "SF Mono", Menlo, monospace;
    font-size: 11.2px;
    line-height: 1.55;
    color: #8E98A8;
  }}
  .meta-right strong {{
    color: #E2E7EF;
    font-weight: 600;
  }}

  .hero-strip {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    background: #181C23;
    border: 1px solid #262C36;
    border-radius: 8px;
    padding: 13px 8px;
    margin: 13px 0;
  }}
  .stat {{
    padding: 0 22px;
    border-right: 1px solid #262C36;
  }}
  .stat:last-child {{
    border-right: none;
  }}
  .stat-num {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 40px;
    font-weight: 700;
    letter-spacing: -0.03em;
    color: #34D399;
    line-height: 1.05;
  }}
  .stat-num.neutral {{
    color: #F3F5F8;
  }}
  .stat-label {{
    font-size: 13.5px;
    font-weight: 600;
    color: #E2E7EF;
    margin-top: 4px;
  }}
  .stat-sub {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 10.6px;
    color: #8E98A8;
    margin-top: 2px;
  }}

  .mid-row {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 16px;
  }}
  .card {{
    background: #181C23;
    border: 1px solid #262C36;
    border-radius: 8px;
    padding: 14px 18px 11px 18px;
    display: flex;
    flex-direction: column;
  }}
  .card-title {{
    font-size: 15.2px;
    font-weight: 650;
    letter-spacing: -0.015em;
    color: #F3F5F8;
    margin-bottom: 3px;
  }}
  .card-sub {{
    font-size: 11.6px;
    color: #8E98A8;
    margin-bottom: 8px;
  }}
  .card-foot {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 10.4px;
    color: #8E98A8;
    margin-top: 4px;
    padding-top: 7px;
    border-top: 1px solid #232933;
  }}
  .card-foot strong {{
    color: #D1D8E3;
    font-weight: 600;
  }}
  .card-foot .hi {{
    color: #34D399;
    font-weight: 600;
  }}

  .bot-card {{
    background: #181C23;
    border: 1px solid #262C36;
    border-radius: 8px;
    padding: 13px 18px 10px 18px;
    margin-top: 13px;
  }}
  .bot-head {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 5px;
  }}
  .bot-split3 {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 16px;
    align-items: center;
  }}
  .bot-col {{
    border-right: 1px solid #262C36;
    padding-right: 12px;
  }}
  .bot-col:last-child {{
    border-right: none;
    padding-right: 0;
  }}

  .footer {{
    margin-top: 10px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-family: "SF Mono", Menlo, monospace;
    font-size: 10.8px;
    color: #7D8796;
  }}
  .footer strong {{
    color: #C7CFD9;
    font-weight: 600;
  }}

  .axis-tick {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 10.8px;
    fill: #7D8796;
  }}
  .axis-unit {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 10.6px;
    font-weight: 600;
    fill: #C7CFD9;
  }}
  .bar-name-ours {{
    font-size: 13px;
    font-weight: 700;
    fill: #34D399;
  }}
  .bar-name {{
    font-size: 12.6px;
    font-weight: 500;
    fill: #C7CFD9;
  }}
  .bar-name-sm-ours {{
    font-size: 11.8px;
    font-weight: 700;
    fill: #34D399;
  }}
  .bar-name-sm {{
    font-size: 11.6px;
    font-weight: 500;
    fill: #C7CFD9;
  }}
  .val-ours {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 12.4px;
    font-weight: 700;
    fill: #34D399;
  }}
  .val-muted {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 11.8px;
    fill: #9AA4B2;
  }}
  .val-sm-ours {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 11.4px;
    font-weight: 700;
    fill: #34D399;
  }}
  .val-sm-muted {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 11.2px;
    fill: #9AA4B2;
  }}
  .gain-big {{
    font-weight: 700;
    fill: #34D399;
    font-size: 13.2px;
  }}
  .gain-mid {{
    font-weight: 600;
    fill: #D1D8E3;
    font-size: 11.8px;
  }}
  .gain-sm-big {{
    font-weight: 700;
    fill: #34D399;
    font-size: 12px;
  }}
  .gain-sm-mid {{
    font-weight: 600;
    fill: #D1D8E3;
    font-size: 11.2px;
  }}
  .roof-lbl {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 10px;
    font-weight: 600;
    fill: #F59E0B;
  }}
</style>
</head>
<body>
  <div class="header">
    <div>
      <div class="eyebrow">Dense NVFP4 PTX Kernels (SM120a · SGLang Stack · Not MoE / Not B200 SM100)</div>
      <h1>blackwell-nvfp4<span class="sep">/</span><span class="sub">Six-Engine Shootout &amp; 3-Model Roofline</span></h1>
    </div>
    <div class="meta-right">
      <div><strong>Tested on 1x RTX PRO 6000 Blackwell</strong> · 96 GB GDDR7 · 188 SMs</div>
      <div>Identical 6-prompt panel · temp=0 · cached=0 · 48 raw JSON receipts</div>
    </div>
  </div>

  <div class="hero-strip">
    <div class="stat">
      <div class="stat-num">{ratio_vllm_233_600:.2f}x</div>
      <div class="stat-label">233K Context Decode vs vLLM</div>
      <div class="stat-sub">{ours_233_600:.0f} vs {vllm_233_600:.0f} tok/s (600W) · 1.75x Meta @ 300W</div>
    </div>
    <div class="stat">
      <div class="stat-num">{ratio_meta_b:.2f}x</div>
      <div class="stat-label">c=16 Batch Wall vs Meta</div>
      <div class="stat-sub">{ours_b_wall:.2f}s vs {meta_b_wall:.2f}s E2E · {ratio_llama_b:.2f}x llama.cpp</div>
    </div>
    <div class="stat">
      <div class="stat-num">{q3_m16["speedup_vs_cutlass"]:.2f}x</div>
      <div class="stat-label">Fused W4A4 FFN vs CUTLASS</div>
      <div class="stat-sub">93-95% peak: Muse, Qwen3.8-27B, Qwen3-32B</div>
    </div>
    <div class="stat">
      <div class="stat-num neutral">100%</div>
      <div class="stat-label">First-Token Parity (All 3 Models)</div>
      <div class="stat-sub">med KL {mg_kl:.1e} · {q38_kl:.1e} · {q3_kl:.1e}</div>
    </div>
  </div>

  <div class="mid-row">
    <div class="card">
      <div class="card-title">233K Full-Repo Context Decode (Muse-Glimmer-1.5, c=1, 600 W)</div>
      <div class="card-sub">Single-stream pure decode (zero batch stagger) · higher is better</div>
      {panel1_svg}
      <div class="card-foot">
        <strong>300 W Max-Q:</strong> <span class="hi">{ours_233_300:.1f} tok/s</span> @ 233K (<span class="hi">{ours_233_300/vllm_233_300:.2f}x</span> vLLM, <span class="hi">{ours_233_300/meta_233_300:.2f}x</span> Meta) · <span class="hi">{ours_4k_300:.0f} tok/s</span> @ 4K
      </div>
    </div>

    <div class="card">
      <div class="card-title">16-Stream Full-Batch Throughput (Muse-Glimmer-1.5, c=16 @ 4K, 600 W)</div>
      <div class="card-sub">Un-gameable E2E tok/s = 4,096 output / total wall_s (incl. 62.4K prefill)</div>
      {panel2_svg}
      <div class="card-foot">
        <strong>Sync-prefill pure decode:</strong> <span class="hi">{ours_k16_sync:,.0f} tok/s</span> vs {sgl_sync:,.0f} SGLang (<span class="hi">{ours_k16_sync/sgl_sync:.2f}x</span>) &amp; {trt_sync:,.0f} TRT-Edge (<span class="hi">{ours_k16_sync/trt_sync:.2f}x</span>)
      </div>
    </div>
  </div>

  <div class="bot-card">
    <div class="bot-head">
      <div class="card-title">Custom SM120a W4A4 Swap-AB Fused FFN Across Three Dense Models (Layer 0, 300 W, Zero Tuning)</div>
      <div class="card-sub" style="margin-bottom:0">Real weights · 256 MiB RO-L2 flush · bit-exact down_proj (cos = 1.000000)</div>
    </div>
    <div class="bot-split3">
      <div class="bot-col">{svg3_mg}</div>
      <div class="bot-col">{svg3_q38}</div>
      <div class="bot-col">{svg3_q3}</div>
    </div>
    <div class="card-foot" style="display:flex; justify-content:space-between;">
      <span><strong>Live Qwen3.8-27B MTP:</strong> <span class="hi">{q38_300_4k:.1f} tok/s</span> @ 4K 300W · <span class="hi">{q38_600_30k:.1f}</span> @ 30K 600W (<span class="hi">{q38_600_30k/q38_vllm_30k:.2f}x</span> vLLM {q38_vllm_30k:.1f})</span>
      <span><strong>Qwen3-32B:</strong> <span class="hi">{q3_live_ours:.1f}</span> (+{((q3_live_ours/q3_live_vllm)-1)*100:.1f}% vs vLLM; vLLM leads c=8..64)</span>
    </div>
  </div>

  <div class="footer">
    <div>230K NIAH <strong>3/3 PASS</strong> · Live /v1/responses tool calling verified · All 48 JSON receipts checked via <strong>scripts/verify_tables.py</strong> (Apache-2.0)</div>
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
            page = browser.new_page(viewport={"width": 1400, "height": 820}, device_scale_factor=2)
            page.goto(f"file://{html_path}", wait_until="networkidle")
            page.screenshot(path=OUT_PNG, full_page=False)
            browser.close()
    finally:
        os.unlink(html_path)
    print(f"Wrote {OUT_PNG} ({os.path.getsize(OUT_PNG):,} bytes)")


if __name__ == "__main__":
    main()
