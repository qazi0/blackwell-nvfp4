#!/usr/bin/env python3
"""Render assets/hero_benchmark.png directly from committed raw JSON receipts.

Plain-English 3-category, 5-engine editorial benchmark chart:
  1. Agentic Code Editing (200+ Line File Rewrite)
  2. New Code Generation (Single-File Prompt)
  3. Full-Codebase Context (233K Tokens)

Engines compared:
  blackwell-nvfp4, Stock SGLang, vLLM, Meta muse-inference, llama.cpp

Strict Data Integrity Rules:
  - Every bar and multiplier is computed programmatically from benchmarks/results/.
  - Missing engine receipts are never fabricated or hardcoded.
  - Refuses to overwrite assets/hero_benchmark.png while any of the 15 cells is
    missing unless --allow-partial is explicitly passed.
  - Rejects disqualified echo runs (echo_detected=True, content_chars=0, or
    S_sampling_temp07 / A_fresh_4k filler-echo panels).
"""

from __future__ import annotations

import argparse
import html as html_lib
import json
import math
import os
import statistics
import sys
import tempfile
from dataclasses import dataclass
from typing import Optional

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(REPO_ROOT, "benchmarks", "results")
DEFAULT_OUT_PNG = os.path.join(REPO_ROOT, "assets", "hero_benchmark.png")

ENGINES = (
    "blackwell-nvfp4",
    "Stock SGLang",
    "vLLM",
    "Meta muse-inference",
    "llama.cpp",
)

CATEGORIES = (
    "Agentic Code Editing (200+ Line File Rewrite)",
    "New Code Generation (Single-File Prompt)",
    "Full-Codebase Context (233K Tokens)",
)

# Candidate raw receipt paths per engine (checked in priority order, newest clean receipts first).
HYBRID_SPEC_FILES: dict[str, tuple[str, ...]] = {
    "blackwell-nvfp4": (
        "hybrid_spec/turbo_v32_cpp_k64_k128_cg_600w.json",
        "hybrid_spec/turbo_v32_k512_600w_clean.json",
        "hybrid_spec/turbo_v32_k512_600w.json",
    ),
    "Stock SGLang": (
        "hybrid_spec/stock_sglang_lf_600w.json",
        "hybrid_spec/stock_sglang_600w_clean.json",
        "hybrid_spec/stock_sglang_600w.json",
    ),
    "vLLM": (
        "hybrid_spec/vllm_lf_600w.json",
        "hybrid_spec/vllm_600w_clean.json",
        "hybrid_spec/vllm_600w.json",
    ),
    "Meta muse-inference": (
        "hybrid_spec/muse_inference_lf_600w.json",
        "hybrid_spec/muse_inference_600w_clean.json",
        "hybrid_spec/muse_inference_600w.json",
        "hybrid_spec/meta_muse_inference_600w.json",
    ),
    "llama.cpp": (
        "hybrid_spec/llama_cpp_lf_600w.json",
        "hybrid_spec/llama_cpp_600w_clean.json",
        "hybrid_spec/llama_cpp_600w.json",
    ),
}

LONG_CONTEXT_FILES: dict[str, tuple[str, ...]] = {
    "blackwell-nvfp4": ("full_stack_600w_k16.json",),
    # Intentionally exclude ctl0_bench.json (different power cap and out=512).
    "Stock SGLang": (
        "stock_sglang_233k_600w.json",
        "shootout_stock_sglang_600w_240k.json",
        "ctl0_600w_240k.json",
        "ctl0_600w.json",
    ),
    "vLLM": ("shootout_vllm_600w_k16.json",),
    "Meta muse-inference": ("shootout_muse_inf_600w.json",),
    "llama.cpp": ("shootout_llama_600w_c1.json",),
}

FORBIDDEN_RENDER_TOKENS = (
    chr(0x2014),
    "&" + "mdash;",
    "&#8212;",
    "&#x2014;",
    "c=16",
    "600 W",
    "300 W",
    "600W",
    "300W",
    "parity",
    "KL",
    "5,192",
    "<think>",
    "6-Prompt Mean",
    "Zero Overlap",
    "4K Context",
)


@dataclass(frozen=True)
class MetricCell:
    engine: str
    value: Optional[float]
    source: Optional[str]
    note: str = ""


def load_json_if_exists(rel: str) -> Optional[dict]:
    path = os.path.join(RES_DIR, rel)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def is_clean_code_run(run: dict) -> bool:
    """Reject empty-content runs and any run flagged for prompt echo."""
    if run.get("echo_detected") is True:
        return False
    content_chars = run.get("content_chars")
    if content_chars is not None and int(content_chars) <= 0:
        return False
    # Guard against unflagged <think> echo spikes on legacy receipts.
    if float(run.get("decode_tps", 0.0)) > 4500.0 and not content_chars:
        return False
    return True


def find_panel_prompt(
    candidates: tuple[str, ...], panel: str, name_substr: str
) -> tuple[Optional[float], Optional[str]]:
    for rel in candidates:
        data = load_json_if_exists(rel)
        if not data:
            continue
        panel_data = data.get("panels", {}).get(panel)
        if not panel_data:
            continue
        runs = panel_data if isinstance(panel_data, list) else panel_data.get("runs", [])
        for run in runs:
            if name_substr in run.get("name", "") and is_clean_code_run(run):
                return float(run["decode_tps"]), f"{rel}:{panel}/{run['name']}"
    return None, None


def find_panel_mean(
    candidates: tuple[str, ...], panel: str
) -> tuple[Optional[float], Optional[str]]:
    for rel in candidates:
        data = load_json_if_exists(rel)
        if not data:
            continue
        panel_data = data.get("panels", {}).get(panel)
        if not panel_data:
            continue
        runs = panel_data if isinstance(panel_data, list) else panel_data.get("runs", [])
        clean = [float(r["decode_tps"]) for r in runs if is_clean_code_run(r)]
        if clean:
            return float(statistics.mean(clean)), f"{rel}:{panel} (n={len(clean)})"
    return None, None


def find_shootout_233k(candidates: tuple[str, ...]) -> tuple[Optional[float], Optional[str]]:
    for rel in candidates:
        data = load_json_if_exists(rel)
        if not data:
            continue
        for row in data.get("results", []):
            if "error" in row:
                continue
            c = int(row.get("c", 0))
            pt = int(row.get("target_prompt_toks", row.get("prompt_toks", 0)))
            if c == 1 and pt > 40000:
                return float(row["stream_med_tps"]), f"{rel}:c=1/240k"
    return None, None


def collect_metrics(group2_mode: str = "auto") -> dict[str, list[MetricCell]]:
    """Collect all 15 cells directly from committed JSON files."""
    # Group 1: Agentic Code Editing (200+ Line File Rewrite)
    group1: list[MetricCell] = []
    for engine in ENGINES:
        val, src = find_panel_prompt(
            HYBRID_SPEC_FILES[engine], "L_edit_panel_low", "p1_verbatim"
        )
        group1.append(MetricCell(engine=engine, value=val, source=src))

    # Group 2: New Code Generation (Single-File Prompt)
    # Never read A_fresh_4k (which had content_chars=0 and <think> prompt echo).
    # Prefer F_fresh_low across all engines once any F_fresh_low receipt exists;
    # otherwise fall back cleanly to L_edit_panel_low/p4_fresh_systems (genuine
    # zero-echo single-file Python generation).
    has_any_f_panel = any(
        find_panel_mean(HYBRID_SPEC_FILES[eng], "F_fresh_low")[0] is not None
        for eng in ENGINES
    )
    use_f_panel = (group2_mode == "f_fresh_low") or (
        group2_mode == "auto" and has_any_f_panel
    )
    group2: list[MetricCell] = []
    for engine in ENGINES:
        if use_f_panel:
            val, src = find_panel_mean(HYBRID_SPEC_FILES[engine], "F_fresh_low")
            note = "F_fresh_low"
        else:
            val, src = find_panel_prompt(
                HYBRID_SPEC_FILES[engine], "L_edit_panel_low", "p4_fresh_systems"
            )
            note = "L_edit_panel_low/p4_fresh_systems"
        group2.append(MetricCell(engine=engine, value=val, source=src, note=note))

    # Group 3: Full-Codebase Context (233K Tokens)
    group3: list[MetricCell] = []
    for engine in ENGINES:
        val, src = find_shootout_233k(LONG_CONTEXT_FILES[engine])
        group3.append(MetricCell(engine=engine, value=val, source=src))

    return {
        CATEGORIES[0]: group1,
        CATEGORIES[1]: group2,
        CATEGORIES[2]: group3,
    }


def nice_axis_max(values: list[float]) -> float:
    if not values:
        return 100.0
    hi = max(values)
    step = 25.0 if hi <= 350.0 else (50.0 if hi <= 1200.0 else 200.0)
    return float(math.ceil((hi * 1.06) / step) * step)


def order_cells(cells: list[MetricCell], omit_pending: bool) -> list[MetricCell]:
    ours = [c for c in cells if c.engine == "blackwell-nvfp4"]
    present = sorted(
        [c for c in cells if c.engine != "blackwell-nvfp4" and c.value is not None],
        key=lambda c: float(c.value or 0.0),
        reverse=True,
    )
    pending = (
        []
        if omit_pending
        else [c for c in cells if c.engine != "blackwell-nvfp4" and c.value is None]
    )
    return ours + present + pending


def make_bar_group_svg(
    cells: list[MetricCell],
    omit_pending: bool = False,
    width: int = 1272,
) -> str:
    ordered = order_cells(cells, omit_pending=omit_pending)
    present_vals = [float(c.value) for c in ordered if c.value is not None]
    vmax = nice_axis_max(present_vals)
    ours_cell = next((c for c in ordered if c.engine == "blackwell-nvfp4"), None)
    ours_val = ours_cell.value if ours_cell is not None else None

    label_w = 228
    val_w = 296
    bar_area = width - label_w - val_w
    row_h = 40
    bar_h = 24
    top_pad = 2
    height = top_pad + len(ordered) * row_h + 2

    lines = [
        f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        f'xmlns="http://www.w3.org/2000/svg">'
    ]
    for i, cell in enumerate(ordered):
        y = top_pad + i * row_h
        by = y + (row_h - bar_h) / 2
        is_ours = cell.engine == "blackwell-nvfp4"
        name_cls = "row-name ours" if is_ours else ("row-name pending" if cell.value is None else "row-name")
        safe_name = html_lib.escape(cell.engine)
        lines.append(
            f'<text x="{label_w - 22}" y="{by + 18}" text-anchor="end" class="{name_cls}">{safe_name}</text>'
        )
        val_x = label_w + bar_area + 24
        if cell.value is None:
            lines.append(
                f'<rect x="{label_w}" y="{by:.1f}" width="{bar_area}" height="{bar_h}" '
                f'rx="6" fill="#141922" stroke="#263042" stroke-dasharray="5 5"/>'
            )
            lines.append(
                f'<text x="{val_x}" y="{by + 18}" class="row-val pending">Pending Run</text>'
            )
        else:
            bw = max(6.0, bar_area * (cell.value / vmax))
            fill = "#34D399" if is_ours else "#333C4B"
            lines.append(
                f'<rect x="{label_w}" y="{by:.1f}" width="{bar_area}" height="{bar_h}" rx="6" fill="#181D26"/>'
            )
            lines.append(
                f'<rect x="{label_w}" y="{by:.1f}" width="{bw:.1f}" height="{bar_h}" rx="6" fill="{fill}"/>'
            )
            if is_ours:
                lines.append(
                    f'<text x="{val_x}" y="{by + 18}" class="row-val ours">{cell.value:,.0f} tok/s</text>'
                )
            elif ours_val is not None and cell.value > 0:
                ratio = ours_val / cell.value
                if ratio >= 1.05:
                    suffix = f'<tspan dx="14" class="mult">{ratio:.1f}x Slower</tspan>'
                elif ratio <= 0.95:
                    suffix = f'<tspan dx="14" class="mult">{1.0 / ratio:.1f}x Faster</tspan>'
                else:
                    suffix = ""
                lines.append(
                    f'<text x="{val_x}" y="{by + 18}" class="row-val">'
                    f"{cell.value:,.0f} tok/s{suffix}</text>"
                )
            else:
                lines.append(
                    f'<text x="{val_x}" y="{by + 18}" class="row-val">{cell.value:,.0f} tok/s</text>'
                )
    lines.append("</svg>")
    return "\n".join(lines)


def format_section_gain(cells: list[MetricCell]) -> str:
    ours = next((c.value for c in cells if c.engine == "blackwell-nvfp4"), None)
    if ours is None or ours <= 0:
        return "Pending Baseline"
    comps = [
        (c.engine, ours / c.value)
        for c in cells
        if c.engine != "blackwell-nvfp4" and c.value is not None and c.value > 0
    ]
    if not comps:
        return f"{ours:,.0f} tok/s"
    comps.sort(key=lambda item: item[1], reverse=True)
    parts = [f"{ratio:.1f}x vs {eng}" for eng, ratio in comps[:2]]
    return " &middot; ".join(parts)


def build_footer_rtx5090_clause() -> str:
    val, _ = find_panel_prompt(
        (
            "rtx5090/rtx5090_muse_turbo_clean.json",
            "rtx5090/rtx5090_muse_turbo.json",
        ),
        "L_edit_panel_low",
        "p1_verbatim",
    )
    l0 = load_json_if_exists("rtx5090/rtx5090_layer0_autotuned.json")
    parts = []
    if val is not None:
        parts.append(f"{val:,.0f} tok/s File Rewrite")
    if l0 and l0.get("rows"):
        row0 = l0["rows"][0]
        parts.append(f"{row0['t4a_gbps']:,.0f} GB/s = {row0['pct_peak_ro']:.0f}% Peak")
    if not parts:
        return ""
    return f" &middot; Verified On <strong>1x RTX 5090</strong> ({', '.join(parts)})"


def build_html(
    metrics: dict[str, list[MetricCell]],
    omit_pending: bool = False,
) -> tuple[str, int]:
    edit_cells = metrics[CATEGORIES[0]]
    new_cells = metrics[CATEGORIES[1]]
    ctx_cells = metrics[CATEGORIES[2]]

    ours_edit = next((c.value for c in edit_cells if c.engine == "blackwell-nvfp4"), None)
    ours_new = next((c.value for c in new_cells if c.engine == "blackwell-nvfp4"), None)
    edit_comps = [c.value for c in edit_cells if c.engine != "blackwell-nvfp4" and c.value is not None]

    if ours_edit is not None and edit_comps:
        headline_big = f"Up To {ours_edit / min(edit_comps):.1f}x Faster"
    elif ours_edit is not None:
        headline_big = f"{ours_edit:,.0f} tok/s"
    else:
        headline_big = "Pending Receipts"

    sub_parts = []
    if ours_edit is not None:
        sub_parts.append(f"{ours_edit:,.0f} tok/s File Rewrite")
    if ours_new is not None:
        sub_parts.append(f"{ours_new:,.0f} tok/s New Code")
    headline_sub = " &middot; ".join(sub_parts) if sub_parts else "Measured From Raw JSON Receipts"

    svg_edit = make_bar_group_svg(edit_cells, omit_pending=omit_pending)
    svg_new = make_bar_group_svg(new_cells, omit_pending=omit_pending)
    svg_ctx = make_bar_group_svg(ctx_cells, omit_pending=omit_pending)

    max_rows = max(
        len(order_cells(edit_cells, omit_pending)),
        len(order_cells(new_cells, omit_pending)),
        len(order_cells(ctx_cells, omit_pending)),
    )
    canvas_h = 264 + 3 * (max_rows * 40 + 48)
    rtx5090_clause = build_footer_rtx5090_clause()

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    width: 1400px;
    height: {canvas_h}px;
    background: #0F1218;
    color: #F1F5F9;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Inter", "Helvetica Neue", sans-serif;
    padding: 38px 64px 30px 64px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}

  .header {{
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    padding-bottom: 18px;
    border-bottom: 1px solid #1F2633;
  }}
  .title-block h1 {{
    font-size: 38px;
    font-weight: 700;
    letter-spacing: -0.03em;
    color: #F8FAFC;
    line-height: 1.08;
  }}
  .title-block h1 span {{
    color: #34D399;
  }}
  .subtitle {{
    font-size: 17px;
    font-weight: 450;
    color: #94A3B8;
    margin-top: 8px;
  }}
  .headline-pill {{
    text-align: right;
  }}
  .headline-big {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 38px;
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
    gap: 20px;
    margin: 16px 0;
  }}
  .sec-head {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 6px;
  }}
  .sec-title {{
    font-size: 19px;
    font-weight: 650;
    letter-spacing: -0.015em;
    color: #F1F5F9;
  }}
  .sec-gain {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 14.5px;
    font-weight: 600;
    color: #34D399;
  }}

  .row-name {{
    font-size: 16px;
    font-weight: 500;
    fill: #CBD5E1;
  }}
  .row-name.ours {{
    font-weight: 700;
    fill: #34D399;
  }}
  .row-name.pending {{
    fill: #64748B;
  }}
  .row-val {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 16px;
    font-weight: 550;
    fill: #94A3B8;
  }}
  .row-val.ours {{
    font-size: 17.5px;
    font-weight: 700;
    fill: #34D399;
  }}
  .row-val.pending {{
    font-size: 14px;
    font-weight: 500;
    fill: #64748B;
  }}
  .mult {{
    font-size: 13.5px;
    font-weight: 500;
    fill: #64748B;
  }}

  .footer {{
    padding-top: 16px;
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
      <div class="subtitle">Single-User Coding Speed On One Blackwell GPU (Tokens Per Second, Higher Is Better)</div>
    </div>
    <div class="headline-pill">
      <div class="headline-big">{headline_big}</div>
      <div class="headline-sub">{headline_sub}</div>
    </div>
  </div>

  <div class="sections">
    <div class="section">
      <div class="sec-head">
        <div class="sec-title">{CATEGORIES[0]}</div>
        <div class="sec-gain">{format_section_gain(edit_cells)}</div>
      </div>
      {svg_edit}
    </div>

    <div class="section">
      <div class="sec-head">
        <div class="sec-title">{CATEGORIES[1]}</div>
        <div class="sec-gain">{format_section_gain(new_cells)}</div>
      </div>
      {svg_new}
    </div>

    <div class="section">
      <div class="sec-head">
        <div class="sec-title">{CATEGORIES[2]}</div>
        <div class="sec-gain">{format_section_gain(ctx_cells)}</div>
      </div>
      {svg_ctx}
    </div>
  </div>

  <div class="footer">
    <div>
      Measured On <strong>1x RTX PRO 6000 Blackwell</strong>{rtx5090_clause} &middot; Production SGLang Server
    </div>
    <div class="repo">github.com/qazi0/blackwell-nvfp4</div>
  </div>
</body>
</html>
"""
    return html, canvas_h


def validate_hero_html(html: str) -> None:
    """Enforce zero slop metrics, zero em dashes, and required Title Case labels."""
    for token in FORBIDDEN_RENDER_TOKENS:
        if token in html:
            raise AssertionError(f"Forbidden token found in rendered hero HTML: {token!r}")
    for heading in CATEGORIES:
        if heading not in html:
            raise AssertionError(f"Missing required category heading: {heading!r}")


def print_receipt_summary(metrics: dict[str, list[MetricCell]]) -> list[tuple[str, str]]:
    missing: list[tuple[str, str]] = []
    for category in CATEGORIES:
        print(f"\n[{category}]")
        for cell in metrics[category]:
            if cell.value is None:
                missing.append((category, cell.engine))
                print(f"  {cell.engine:<22s} | Pending Run")
            else:
                print(f"  {cell.engine:<22s} | {cell.value:8.2f} tok/s  ({cell.source})")
    return missing


def render_png(html: str, canvas_h: int, out_png: str) -> None:
    from playwright.sync_api import sync_playwright

    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as f:
        f.write(html)
        html_path = f.name
    try:
        with sync_playwright() as p:
            launch_kwargs = {}
            chrome_path = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
            if os.path.exists(chrome_path):
                launch_kwargs["executable_path"] = chrome_path
            browser = p.chromium.launch(**launch_kwargs)
            page = browser.new_page(
                viewport={"width": 1400, "height": canvas_h}, device_scale_factor=2
            )
            page.goto(f"file://{html_path}", wait_until="networkidle")
            os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
            page.screenshot(path=out_png, full_page=False)
            browser.close()
    finally:
        os.unlink(html_path)
    print(f"\nWrote {out_png} ({os.path.getsize(out_png):,} bytes)")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Render 5-engine plain-English hero chart directly from committed JSON receipts."
    )
    ap.add_argument("--out", default=DEFAULT_OUT_PNG, help="Output PNG path")
    ap.add_argument(
        "--allow-partial",
        action="store_true",
        help="Allow rendering with Pending Run placeholders when some engine receipts are not yet committed.",
    )
    ap.add_argument(
        "--omit-pending",
        action="store_true",
        help="When --allow-partial is set, plot only engines present in raw JSONs instead of showing Pending Run rows.",
    )
    ap.add_argument(
        "--group2-source",
        choices=("auto", "f_fresh_low", "p4_fresh_systems"),
        default="auto",
        help="Receipt source for New Code Generation (auto prefers F_fresh_low once present).",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute numbers, validate HTML copy rules, and print the receipt matrix without writing a PNG.",
    )
    args = ap.parse_args()

    metrics = collect_metrics(group2_mode=args.group2_source)
    missing = print_receipt_summary(metrics)
    html, canvas_h = build_html(metrics, omit_pending=args.omit_pending)
    validate_hero_html(html)

    if args.dry_run:
        print(
            f"\nDry run passed HTML integrity checks ({15 - len(missing)}/15 cells present, "
            f"{len(missing)} pending). No file written."
        )
        return 0

    if missing and not args.allow_partial:
        print(
            f"\nRefusing to overwrite {args.out}: {len(missing)}/15 cells are Pending Run. "
            "Land the missing raw JSON receipts or pass --allow-partial explicitly.",
            file=sys.stderr,
        )
        return 2

    render_png(html, canvas_h, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
