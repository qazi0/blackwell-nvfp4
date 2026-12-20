#!/usr/bin/env python3
"""Render assets/hero_benchmark.png directly from committed raw JSON receipts.

Clean, spacious, easy-on-the-eyes editorial layout focusing strictly on
single-user real-world coding speeds people feel immediately (tok/s).
Every bar, number, and multiplier is computed programmatically from
benchmarks/results/.
"""

from __future__ import annotations

import json
import os
import statistics
import tempfile
from playwright.sync_api import sync_playwright

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(REPO_ROOT, "benchmarks", "results")
OUT_PNG = os.path.join(REPO_ROOT, "assets", "hero_benchmark.png")


def load_json(rel: str) -> dict:
    with open(os.path.join(RES_DIR, rel)) as f:
        return json.load(f)


def get_shootout_c1(fn: str, p_bucket: str) -> float:
    d = load_json(fn)
    for r in d["results"]:
        c = int(r["c"])
        pt = int(r.get("target_prompt_toks", r.get("prompt_toks", 0)))
        pb = "4k" if pt <= 5000 else ("30k" if pt <= 40000 else "240k")
        if c == 1 and pb == p_bucket:
            return float(r["stream_med_tps"])
    raise KeyError(f"{fn}: missing c=1 {p_bucket}")


def get_panel_mean(rel: str, panel: str) -> float:
    runs = load_json(rel)["panels"][panel]["runs"]
    return float(statistics.mean(r["decode_tps"] for r in runs))


def get_panel_prompt(rel: str, panel: str, substr: str) -> float:
    runs = load_json(rel)["panels"][panel]["runs"]
    for r in runs:
        if substr in r.get("name", ""):
            return float(r["decode_tps"])
    raise KeyError(f"{rel}: missing {panel}/{substr}")


def make_bar_group_svg(
    rows: list[tuple[str, float, bool]],
    vmax: float,
    width: int = 1272,
) -> str:
    label_w = 228
    val_w = 276
    bar_area = width - label_w - val_w
    row_h = 48
    bar_h = 28
    top_pad = 2
    height = top_pad + len(rows) * row_h + 2
    ours_val = rows[0][1]

    lines = [
        f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'xmlns="http://www.w3.org/2000/svg">'
    ]
    for i, (name, val, is_ours) in enumerate(rows):
        y = top_pad + i * row_h
        by = y + (row_h - bar_h) / 2
        bw = max(6.0, bar_area * (val / vmax))
        fill = "#34D399" if is_ours else "#333C4B"
        name_cls = "row-name ours" if is_ours else "row-name"
        lines.append(
            f'<text x="{label_w - 22}" y="{by + 20}" text-anchor="end" class="{name_cls}">{name}</text>'
        )
        # Subtle full-width track for calm visual alignment
        lines.append(
            f'<rect x="{label_w}" y="{by:.1f}" width="{bar_area}" height="{bar_h}" rx="6" fill="#181D26"/>'
        )
        lines.append(
            f'<rect x="{label_w}" y="{by:.1f}" width="{bw:.1f}" height="{bar_h}" rx="6" fill="{fill}"/>'
        )
        val_x = label_w + bar_area + 24
        if is_ours:
            lines.append(
                f'<text x="{val_x}" y="{by + 21}" class="row-val ours">{val:,.0f} tok/s</text>'
            )
        else:
            ratio = ours_val / val
            lines.append(
                f'<text x="{val_x}" y="{by + 21}" class="row-val">'
                f'{val:,.0f} tok/s'
                f'<tspan dx="14" class="mult">{ratio:.1f}x slower</tspan></text>'
            )
    lines.append("</svg>")
    return "\n".join(lines)


def build_html() -> str:
    # 1. 201-Line Python Bugfix (Panel L, p1_verbatim_bugfix, reasoning_effort=low)
    p1_ours = get_panel_prompt("hybrid_spec/turbo_v32_k512_600w.json", "L_edit_panel_low", "p1_verbatim")
    p1_sgl = get_panel_prompt("hybrid_spec/stock_sglang_600w.json", "L_edit_panel_low", "p1_verbatim")
    p1_llama = get_panel_prompt("hybrid_spec/llama_cpp_600w.json", "L_edit_panel_low", "p1_verbatim")

    # 2. Fresh Coding @ 4K Context (Panel A, 6-prompt mean, zero overlap)
    fr_ours = get_panel_mean("hybrid_spec/turbo_v32_k512_600w.json", "A_fresh_4k")
    fr_sgl = get_panel_mean("hybrid_spec/stock_sglang_600w.json", "A_fresh_4k")
    fr_llama = get_panel_mean("hybrid_spec/llama_cpp_600w.json", "A_fresh_4k")

    # 3. Full-Repo Context @ 233K Tokens (c=1 pure decode)
    lc_ours = get_shootout_c1("full_stack_600w_k16.json", "240k")
    lc_llama = get_shootout_c1("shootout_llama_600w_c1.json", "240k")
    lc_meta = get_shootout_c1("shootout_muse_inf_600w.json", "240k")
    lc_vllm = get_shootout_c1("shootout_vllm_600w_k16.json", "240k")

    # Secondary verified highlights
    peak_6000 = max(
        r["decode_tps"]
        for r in load_json("hybrid_spec/turbo_v32_k512_600w.json")["panels"]["S_sampling_temp07"]["runs"]
    )
    p1_5090 = get_panel_prompt("rtx5090/rtx5090_muse_turbo.json", "L_edit_panel_low", "p1_verbatim")
    l0_5090 = load_json("rtx5090/rtx5090_layer0_autotuned.json")["rows"][0]
    l0_5090_gbps = l0_5090["t4a_gbps"]
    l0_5090_pct = l0_5090["pct_peak_ro"]

    svg_bugfix = make_bar_group_svg(
        [
            ("blackwell-nvfp4", p1_ours, True),
            ("Stock SGLang", p1_sgl, False),
            ("llama.cpp", p1_llama, False),
        ],
        vmax=3000.0,
    )
    svg_fresh = make_bar_group_svg(
        [
            ("blackwell-nvfp4", fr_ours, True),
            ("Stock SGLang", fr_sgl, False),
            ("llama.cpp", fr_llama, False),
        ],
        vmax=300.0,
    )
    svg_233k = make_bar_group_svg(
        [
            ("blackwell-nvfp4", lc_ours, True),
            ("llama.cpp", lc_llama, False),
            ("Meta muse-inference", lc_meta, False),
            ("vLLM", lc_vllm, False),
        ],
        vmax=225.0,
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    width: 1400px;
    height: 920px;
    background: #0F1218;
    color: #F1F5F9;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Inter", "Helvetica Neue", sans-serif;
    padding: 40px 64px 32px 64px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}

  .header {{
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    padding-bottom: 20px;
    border-bottom: 1px solid #1F2633;
  }}
  .title-block h1 {{
    font-size: 40px;
    font-weight: 700;
    letter-spacing: -0.03em;
    color: #F8FAFC;
    line-height: 1.08;
  }}
  .title-block h1 span {{
    color: #34D399;
  }}
  .subtitle {{
    font-size: 18px;
    font-weight: 450;
    color: #94A3B8;
    margin-top: 8px;
  }}
  .headline-pill {{
    text-align: right;
  }}
  .headline-big {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 42px;
    font-weight: 700;
    letter-spacing: -0.03em;
    color: #34D399;
    line-height: 1.0;
  }}
  .headline-sub {{
    font-size: 14px;
    font-weight: 500;
    color: #94A3B8;
    margin-top: 6px;
  }}

  .sections {{
    display: flex;
    flex-direction: column;
    gap: 22px;
    margin: 18px 0;
  }}
  .sec-head {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 8px;
  }}
  .sec-title {{
    font-size: 20px;
    font-weight: 650;
    letter-spacing: -0.015em;
    color: #F1F5F9;
  }}
  .sec-gain {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 15px;
    font-weight: 600;
    color: #34D399;
  }}

  .row-name {{
    font-size: 17px;
    font-weight: 500;
    fill: #CBD5E1;
  }}
  .row-name.ours {{
    font-weight: 700;
    fill: #34D399;
  }}
  .row-val {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 17px;
    font-weight: 550;
    fill: #94A3B8;
  }}
  .row-val.ours {{
    font-size: 19px;
    font-weight: 700;
    fill: #34D399;
  }}
  .mult {{
    font-size: 14px;
    font-weight: 500;
    fill: #64748B;
  }}

  .footer {{
    padding-top: 18px;
    border-top: 1px solid #1F2633;
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 13.5px;
    color: #8492A6;
  }}
  .footer strong {{
    color: #CBD5E1;
    font-weight: 600;
  }}
  .footer .repo {{
    font-family: "SF Mono", Menlo, monospace;
    color: #34D399;
    font-weight: 600;
  }}
</style>
</head>
<body>
  <div class="header">
    <div class="title-block">
      <h1><span>blackwell-nvfp4</span> &middot; Muse-Glimmer-1.5 (30B)</h1>
      <div class="subtitle">Single-User Coding Speed on 1x Blackwell GPU (tok/s, Higher Is Better)</div>
    </div>
    <div class="headline-pill">
      <div class="headline-big">{p1_ours / p1_llama:.1f}x Faster</div>
      <div class="headline-sub">Up to {p1_ours:,.0f} tok/s Bugfix &middot; {peak_6000:,.0f} tok/s Peak</div>
    </div>
  </div>

  <div class="sections">
    <div class="section">
      <div class="sec-head">
        <div class="sec-title">201-Line Python Bugfix</div>
        <div class="sec-gain">{p1_ours / p1_llama:.1f}x vs llama.cpp &middot; {p1_ours / p1_sgl:.1f}x vs Stock SGLang</div>
      </div>
      {svg_bugfix}
    </div>

    <div class="section">
      <div class="sec-head">
        <div class="sec-title">Fresh Coding (4K Context, 6-Prompt Mean)</div>
        <div class="sec-gain">{fr_ours / fr_llama:.1f}x vs llama.cpp &middot; {fr_ours / fr_sgl:.1f}x vs Stock SGLang</div>
      </div>
      {svg_fresh}
    </div>

    <div class="section">
      <div class="sec-head">
        <div class="sec-title">Full-Repo Context (233K Tokens)</div>
        <div class="sec-gain">{lc_ours / lc_vllm:.1f}x vs vLLM &middot; {lc_ours / lc_meta:.1f}x vs Meta muse-inference</div>
      </div>
      {svg_233k}
    </div>
  </div>

  <div class="footer">
    <div>
      Measured on <strong>1x RTX PRO 6000 Blackwell</strong> &middot;
      Verified on <strong>1x RTX 5090</strong> ({p1_5090:,.0f} tok/s bugfix, {l0_5090_gbps:,.0f} GB/s = {l0_5090_pct:.0f}% peak) &middot;
      Production SGLang Server
    </div>
    <div class="repo">github.com/qazi0/blackwell-nvfp4</div>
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
            page = browser.new_page(viewport={"width": 1400, "height": 920}, device_scale_factor=2)
            page.goto(f"file://{html_path}", wait_until="networkidle")
            page.screenshot(path=OUT_PNG, full_page=False)
            browser.close()
    finally:
        os.unlink(html_path)
    print(f"Wrote {OUT_PNG} ({os.path.getsize(OUT_PNG):,} bytes)")


if __name__ == "__main__":
    main()
