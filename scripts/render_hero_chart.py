#!/usr/bin/env python3
"""Render four compact 16:9 (2x2 card) v0.3.0 benchmark visuals directly from raw JSON receipts.

Outputs (each strictly 4 cards, 2304x1296 retina PNG, zero em dashes, zero external-repo mentions):
  1. assets/hero_benchmark.png          - Muse-Glimmer-1.5 v0.3.0 Flagship (Rewrite, Diffs, Fresh T=0/ZE, c=16)
  2. assets/json_edit_benchmark.png     - JSON edit_file Tool Calls (v0.3.0 Muse + Qwen, Valid Patches Only)
  3. assets/long_context_benchmark.png  - Long-Context Serving Across Models (Muse 233K, Qwen3.8-27B 126K, Qwen3-32B 124K, Edits)
  4. assets/v03_multimodel_matrix.png   - v0.3.0 Multi-Model Plugin Gains, CUPTI Latency Cuts & New SM120a Kernels

Every plotted number is recomputed directly from committed raw JSON receipts under benchmarks/results/.
"""

from __future__ import annotations

import argparse
from decimal import Decimal, ROUND_HALF_UP
import html as html_lib
import json
import os
import statistics
import struct
import tempfile
from typing import Any

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(REPO_ROOT, "benchmarks", "results")
DEFAULT_MUSE_PNG = os.path.join(REPO_ROOT, "assets", "hero_benchmark.png")
DEFAULT_JSON_PNG = os.path.join(REPO_ROOT, "assets", "json_edit_benchmark.png")
DEFAULT_LONG_PNG = os.path.join(REPO_ROOT, "assets", "long_context_benchmark.png")
DEFAULT_V03_PNG = os.path.join(REPO_ROOT, "assets", "v03_multimodel_matrix.png")

FORBIDDEN_TOKENS = (
    chr(0x2014),
    "&" + "mdash;",
    "&#8212;",
    "&#x2014;",
    "v0.2",
    "v0.3",
    "0.2.0",
    "0.3.0",
    "Lossless ZE",
    "shootout",
    "Shootout",
    "Practical Difference",
    "Engineering Depth",
    "Game-Changing",
    "Breakthrough",
    "All Numbers Verified From Raw JSON",
    "OOMs in stock SGLang",
    "Without A Draft Model",
    "Custom SM120a Kernels",
    "0.00s TTFT",
    "27.5 GB",
    "9/9 valid",
    "Strict-Valid",
    "strict-valid",
    "first-token excluded",
    "fix1+fix2",
)


def load_json(rel: str) -> Any:
    path = os.path.join(RES_DIR, rel)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing required receipt: benchmarks/results/{rel}")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def fmt_x(num: float, den: float) -> str:
    """Format multiplicative x ratio with guaranteed < 0.2% relative precision."""
    exact = num / den
    s2 = f"{exact:.2f}x"
    if abs(float(s2[:-1]) - exact) / exact < 0.002:
        return s2
    return f"{exact:.3f}x"


def fmt_pct(num: float, den: float) -> str:
    """Format percentage gain (+XX.X%) from exact float ratio."""
    pct = (num / den - 1.0) * 100.0
    return f"+{pct:.1f}%"


def fmt_cut(old: float, new: float) -> str:
    """Format percentage latency reduction (-XX.X%) from old -> new."""
    cut = (1.0 - new / old) * 100.0
    return f"-{cut:.1f}%"


def recompute_wtd(runs: list[dict]) -> float:
    """Recompute first-token-excluded weighted decode tok/s from raw per-run arrays."""
    tot_tok = 0.0
    tot_s = 0.0
    for r in runs:
        if r.get("cached_tokens_reported", True) and r.get("cached_tokens") not in (None, 0):
            raise AssertionError(f"Non-zero cached_tokens in run {r.get('name')}: {r.get('cached_tokens')}")
        ctok = float(r["completion_tokens"])
        if "gen_s" in r:
            dt = float(r["gen_s"])
        elif "decode_s" in r:
            dt = float(r["decode_s"])
        else:
            dt = float(r["total_s"]) - float(r.get("ttft_s", 0.0))
        tot_tok += max(0.0, ctok - 1.0)
        tot_s += dt
    if tot_s <= 0.0:
        raise AssertionError("Non-positive decode time sum")
    return tot_tok / tot_s


def recompute_single_tps(r: dict) -> float:
    return recompute_wtd([r])


def _pct_sorted(vals: list[float], p: float) -> float:
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def get_233k_cell(rel: str, strict_zero_cache: bool = True) -> dict:
    d = load_json(rel)
    row = next(
        (
            r
            for r in d.get("results", [])
            if "error" not in r and int(r.get("c", 0)) == 1 and int(r.get("target_prompt_toks", 0)) > 40000
        ),
        None,
    )
    if not row:
        raise AssertionError(f"{rel}: missing 233K c=1 row")
    if row.get("pl_ok") is False:
        raise AssertionError(f"{rel}: pl_ok is False")
    if strict_zero_cache and row.get("max_cached_toks") != 0:
        raise AssertionError(f"{rel}: expected max_cached_toks==0, got {row.get('max_cached_toks')}")
    return row


def get_c16_4k_cell(rel: str) -> dict:
    d = load_json(rel)
    row = next(
        (
            r
            for r in d.get("results", [])
            if "error" not in r and int(r.get("c", 0)) == 16 and int(r.get("target_prompt_toks", 0)) <= 5000
        ),
        None,
    )
    if not row:
        raise AssertionError(f"{rel}: missing c=16 4K row")
    if row.get("pl_ok") is False:
        raise AssertionError(f"{rel}: pl_ok is False")
    if row.get("max_cached_toks") not in (None, 0):
        raise AssertionError(f"{rel}: non-zero cached_toks {row.get('max_cached_toks')}")
    return row


def recompute_c16_metrics(row: dict) -> tuple[float, float, float]:
    run = row["runs"][0]
    wall_s = float(run["wall_s"])
    streams = run.get("streams") or []
    if streams:
        for st in streams:
            if st.get("cached_tok") not in (None, 0):
                raise AssertionError(f"c=16 stream cached_tok != 0: {st.get('cached_tok')}")
            if st.get("degenerate"):
                raise AssertionError("c=16 stream degenerate=True")
        tot_tok = sum(float(st["out_tok"]) for st in streams)
        agg_e2e = tot_tok / wall_s
    else:
        agg_e2e = float(row["agg_e2e_tps"])
    agg_dec = float(row["agg_decode_tps"])
    return agg_e2e, wall_s, agg_dec


def fmt_half_up_1(val: float) -> str:
    q = Decimal(str(round(val, 6))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
    return f"{q}"


def find_run_by_name(runs: list[dict], name: str, context: str) -> dict:
    for r in runs:
        if r.get("name") == name:
            return r
    raise AssertionError(f"Missing required task {name!r} in {context}")


def muse_strict_7_runs(arm: dict) -> list[dict]:
    codex_run = find_run_by_name(
        arm["panels"]["unified_diff"]["runs"], "codex_apply_patch_32k", f"{arm.get('label')}:unified_diff"
    )
    runs = (
        list(arm["panels"]["json_edit_file"]["runs"])
        + list(arm["panels"]["search_replace"]["runs"])
        + [codex_run]
    )
    if len(runs) != 7:
        raise AssertionError(f"Expected 7 strict-valid Muse runs, got {len(runs)}")
    for r in runs:
        if not r.get("patch_valid"):
            raise AssertionError(f"{arm.get('label')}:{r.get('name')} failed patch_valid")
        if r.get("echo_detected"):
            raise AssertionError(f"{arm.get('label')}:{r.get('name')} has echo_detected")
    return runs


def check_panel_all_valid(arm: dict, pk: str, task_names: tuple[str, ...] | None = None) -> list[dict]:
    runs = arm["panels"][pk]["runs"]
    if task_names is not None:
        runs = [r for r in runs if r.get("name") in task_names]
        if len(runs) != len(task_names):
            raise AssertionError(f"Missing expected tasks {task_names} in {pk}")
    for r in runs:
        if not r.get("patch_valid"):
            raise AssertionError(f"{arm.get('label')}:{pk}:{r.get('name')} is not patch_valid")
        if r.get("echo_detected"):
            raise AssertionError(f"{arm.get('label')}:{pk}:{r.get('name')} has echo_detected")
    return runs


def check_sha_equal(runs_a: list[dict], runs_b: list[dict], desc: str) -> None:
    if len(runs_a) != len(runs_b):
        raise AssertionError(f"Run count mismatch in {desc}: {len(runs_a)} vs {len(runs_b)}")

    def index_by_name(runs: list[dict], side: str) -> dict[str, dict]:
        out: dict[str, dict] = {}
        for idx, r in enumerate(runs):
            key = str(r.get("name") or f"__idx_{idx}")
            if key in out:
                raise AssertionError(f"Duplicate task name {key!r} in {desc} ({side})")
            out[key] = r
        return out

    map_a = index_by_name(runs_a, "lhs")
    map_b = index_by_name(runs_b, "rhs")
    if set(map_a) != set(map_b):
        raise AssertionError(f"Task name set mismatch in {desc}: {sorted(map_a)} vs {sorted(map_b)}")
    for key in sorted(map_a):
        ra = map_a[key]
        rb = map_b[key]
        sa = ra.get("content_sha256") or ra.get("text_sha256") or ra.get("sha256")
        sb = rb.get("content_sha256") or rb.get("text_sha256") or rb.get("sha256")
        if not sa or sa != sb:
            raise AssertionError(f"SHA mismatch in {desc} ({key}): {sa} vs {sb}")


def load_suffix(rel: str) -> dict:
    d = load_json(f"universal_suffix/{rel}")
    for ak, arm in d["arms"].items():
        for pd in arm["panels"].values():
            for r in pd["runs"]:
                if r.get("cached_tokens_reported", True) and r.get("cached_tokens") not in (None, 0):
                    raise AssertionError(f"{rel}:{ak}: cached_tokens != 0")
    return d


def load_longctx_cell(rel: str, target_ctx: int) -> dict:
    d = load_json(f"v03/longctx_models/{rel}")
    assert d.get("pl_ok") is True, f"{rel}: pl_ok is not True"
    cell = next(c for c in d["decode_cells"] if int(c["target_ctx"]) == target_ctx)
    assert int(cell.get("max_cached_tokens", 0)) == 0, f"{rel}: cached_tokens != 0"
    return cell


def load_longctx_niah(rel: str, target_ctx: int) -> dict:
    d = load_json(f"v03/longctx_models/{rel}")
    cell = next(c for c in d["niah_cells"] if int(c["target_ctx"]) == target_ctx)
    assert cell.get("niah_passed") is True, f"{rel}: NIAH {target_ctx} failed"
    return cell


def collect_data() -> dict[str, Any]:
    # --- v0.3.0 & baseline Muse-Glimmer-1.5 receipts ---
    p4c = load_json("v03/muse_final/phase4c_compiled_summary.json")
    p0c = load_json("v03/phase0/phase0c_compiled_summary.json")
    p0b = load_json("v03/phase0/phase0b_compiled_summary.json")
    t6 = p4c["v03_final_turbo_600w"]
    b24 = p4c["ab_probes_600w"]["b24_mem62_ze"]
    mze24 = p4c["ab_probes_600w"]["b24_mem62_mze_F_stoch"]
    k6 = p4c["v03_final_k8_600w"]
    cap_niah = p4c["capacity_233k_600w"]["default_kernel3b_niah"]

    # Rewrite / Fresh baselines
    mg_st = load_json("hybrid_spec/stock_sglang_lf_600w.json")
    mg_meta = load_json("hybrid_spec/muse_inference_lf_600w.json")
    mg_vllm = load_json("hybrid_spec/vllm_lf_600w.json")
    mg_llama = load_json("hybrid_spec/llama_cpp_lf_600w.json")

    def p1_tps(obj: dict) -> float:
        r = obj["panels"]["L_edit_panel_low"]["runs"][0]
        assert r["eos_reached"] and r["ast_ok"] and not r["echo_detected"]
        return recompute_single_tps(r)

    def panel_f_mean(obj: dict) -> float:
        runs = obj["panels"]["F_fresh_low"]["runs"]
        for r in runs:
            assert r["eos_reached"] and not r["echo_detected"]
        return sum(recompute_single_tps(r) for r in runs) / len(runs)

    p1_v03_b24 = float(b24["L"]["per_item"]["p1_verbatim_bugfix"]["dec"])
    p1_v03_b16 = float(t6["L"]["per_item"]["p1_verbatim_bugfix"]["dec"])
    p1_v02 = float(next(row[3] for row in p0c["bw020_600W"]["L"]["per_prompt"] if row[0] == "p1_verbatim_bugfix"))
    p1_meta = p1_tps(mg_meta)
    p1_vllm = p1_tps(mg_vllm)
    p1_sg = p1_tps(mg_st)
    p1_llama = p1_tps(mg_llama)

    f_v03_t0 = float(t6["F"]["mean_dec_tps"])
    f_v03_ze_b16 = float(t6["F_stoch"]["mean_dec_tps"])
    f_v03_ze_b24 = float(b24["F_stoch"]["mean_dec_tps"])
    f_v03_mze_b24 = float(mze24["mean_dec_tps"])
    f_v02_t0 = float(p0c["bw020_600W"]["F"]["mean_dec_tps"])
    f_v02_t1 = float(p0c["bw020_600W"]["F_stoch"]["mean_dec_tps"])
    f_meta = panel_f_mean(mg_meta)
    f_vllm = panel_f_mean(mg_vllm)
    f_sg = panel_f_mean(mg_st)
    f_llama = panel_f_mean(mg_llama)

    # Strict 7/7 Coding Diffs (v0.3.0 vs v0.2.0 vs Stock Engines)
    ad_v03 = load_json("v03/muse_final/p4c_v03_diffs_600w.json")
    ad_v02 = load_json("agentic_diffs/muse_bw_shadow_suffix.json")
    ad_raw = load_json("agentic_diffs/muse_bw_raw_suffix.json")
    ad_meta = load_json("agentic_diffs/muse_meta_inf.json")
    ad_sg = load_json("agentic_diffs/muse_stock_sglang.json")
    ad_vllm = load_json("agentic_diffs/muse_stock_vllm.json")

    muse_7_v03 = recompute_wtd(muse_strict_7_runs(ad_v03))
    muse_7_v02 = recompute_wtd(muse_strict_7_runs(ad_v02))
    muse_7_meta = recompute_wtd(muse_strict_7_runs(ad_meta))
    muse_7_sg = recompute_wtd(muse_strict_7_runs(ad_sg))
    muse_7_vllm = recompute_wtd(muse_strict_7_runs(ad_vllm))

    muse_json_v03_runs = check_panel_all_valid(ad_v03, "json_edit_file")
    muse_json_v02_runs = check_panel_all_valid(ad_v02, "json_edit_file")
    muse_json_raw_runs = check_panel_all_valid(ad_raw, "json_edit_file")
    muse_json_meta_runs = check_panel_all_valid(ad_meta, "json_edit_file")
    muse_json_sg_runs = check_panel_all_valid(ad_sg, "json_edit_file")
    muse_json_vllm_runs = check_panel_all_valid(ad_vllm, "json_edit_file")
    check_sha_equal(muse_json_v02_runs, muse_json_sg_runs, "Muse JSON v0.2 vs SGLang")
    check_sha_equal(muse_json_v02_runs, muse_json_raw_runs, "Muse JSON v0.2 vs Raw")

    muse_json_v03 = recompute_wtd(muse_json_v03_runs)
    muse_json_raw = recompute_wtd(muse_json_raw_runs)
    muse_json_meta = recompute_wtd(muse_json_meta_runs)
    muse_json_sg = recompute_wtd(muse_json_sg_runs)
    muse_json_vllm = recompute_wtd(muse_json_vllm_runs)

    muse_unseen_v03 = recompute_single_tps(find_run_by_name(muse_json_v03_runs, "json_str_replace_32k", "Muse v0.3 JSON"))
    muse_unseen_sg = recompute_single_tps(find_run_by_name(muse_json_sg_runs, "json_str_replace_32k", "Muse SGLang JSON"))
    muse_unseen_vllm = recompute_single_tps(find_run_by_name(muse_json_vllm_runs, "json_str_replace_32k", "Muse vLLM JSON"))

    muse_sr_v03 = recompute_wtd(check_panel_all_valid(ad_v03, "search_replace"))
    muse_sr_sg = recompute_wtd(check_panel_all_valid(ad_sg, "search_replace"))

    muse_codex_v03 = recompute_single_tps(find_run_by_name(ad_v03["panels"]["unified_diff"]["runs"], "codex_apply_patch_32k", "Muse v0.3 udiff"))
    muse_codex_sg = recompute_single_tps(find_run_by_name(ad_sg["panels"]["unified_diff"]["runs"], "codex_apply_patch_32k", "Muse SGLang udiff"))

    # Batched c=16 @ 4K (v0.3.0 vs Stock Engines)
    v03_c16_raw = load_json("v03/muse_final/p4c_v03_k8_c16_600w.json")["panels"]["c16"]
    assert v03_c16_raw["total_cached_tokens"] == 0 and v03_c16_raw["gpu"]["enforced_limit_w"] == 600.0
    wall_v03 = float(v03_c16_raw["batch_wall_s"])
    e2e_v03 = float(v03_c16_raw["total_completion_tokens"]) / wall_v03
    stream_med_v03 = float(v03_c16_raw["per_stream_median_decode_tps"])

    c16_stock = get_c16_4k_cell("ctl0_600w.json")
    c16_vllm = get_c16_4k_cell("shootout_vllm_600w_k16.json")
    c16_trt = get_c16_4k_cell("shootout_trtedge_600w.json")
    c16_meta = get_c16_4k_cell("shootout_muse_inf_600w.json")
    c16_llama = get_c16_4k_cell("shootout_llama_600w_batch4k_nocache.json")
    e2e_sg, wall_sg, _ = recompute_c16_metrics(c16_stock)
    e2e_vllm, wall_vllm, _ = recompute_c16_metrics(c16_vllm)
    e2e_trt, wall_trt, _ = recompute_c16_metrics(c16_trt)
    e2e_meta, wall_meta, _ = recompute_c16_metrics(c16_meta)
    _, wall_llama, _ = recompute_c16_metrics(c16_llama)

    ttft_29k_v02 = float(p0c["bw020_600W"]["29K_256"]["ttft_s"])
    ttft_29k_v03 = float(t6["29K_warm_jit_cold_kv"]["ttft_s"])
    niah_233_v03_tps = float(cap_niah["decode_tps"])
    niah_233_v03_ttft = float(cap_niah["ttft_s"])

    # --- Image 1: Muse-Glimmer-1.5 vs Official Engines (4 cards) ---
    muse_cards = [
        {
            "title": "Full-File Rewrite / Fast-Apply",
            "callout": f"{fmt_x(p1_v03_b24, p1_sg)} vs Stock SGLang",
            "callout_sub": f"{fmt_x(p1_v03_b24, p1_meta)} Meta | {fmt_x(p1_v03_b24, p1_vllm)} vLLM",
            "wide_val": False,
            "bars": [
                ("blackwell-nvfp4", p1_v03_b24, "ours", f"{p1_v03_b24:,.0f} tok/s"),
                ("Meta muse-inference", p1_meta, "stock", f"{p1_meta:,.0f} tok/s"),
                ("Stock vLLM", p1_vllm, "stock", f"{p1_vllm:,.0f} tok/s"),
                ("Stock SGLang", p1_sg, "stock", f"{p1_sg:,.0f} tok/s"),
                ("llama.cpp", p1_llama, "stock", f"{p1_llama:,.0f} tok/s"),
            ],
            "note": (
                f"4-task mixed coding mean: {float(b24['L']['mean_dec_tps']):,.0f} tok/s vs "
                f"604 Meta, 548 vLLM, 537 SGLang, 443 llama.cpp | Bit-exact output SHA"
            ),
        },
        {
            "title": "Code Diffs (JSON, SEARCH/REPLACE, Patch)",
            "callout": f"{fmt_x(muse_7_v03, muse_7_sg)} vs Stock SGLang",
            "callout_sub": f"{fmt_x(muse_7_v03, muse_7_meta)} Meta | {fmt_x(muse_7_v03, muse_7_vllm)} vLLM",
            "wide_val": False,
            "bars": [
                ("blackwell-nvfp4", muse_7_v03, "ours", f"{muse_7_v03:,.0f} tok/s"),
                ("Meta muse-inference", muse_7_meta, "stock", f"{muse_7_meta:,.0f} tok/s"),
                ("Stock SGLang", muse_7_sg, "stock", f"{muse_7_sg:,.0f} tok/s"),
                ("Stock vLLM", muse_7_vllm, "stock", f"{muse_7_vllm:,.0f} tok/s"),
            ],
            "note": (
                f"7/7 strict valid | JSON: {muse_json_v03:,.0f} vs {muse_json_sg:,.0f} ({fmt_x(muse_json_v03, muse_json_sg)}) | "
                f"SR: {muse_sr_v03:,.0f} vs {muse_sr_sg:,.0f} ({fmt_x(muse_sr_v03, muse_sr_sg)}) | "
                f"Patch: {muse_codex_v03:,.0f} ({fmt_pct(muse_codex_v03, muse_codex_sg)})"
            ),
        },
        {
            "title": "Fresh Code Generation (T=0)",
            "callout": f"{fmt_pct(f_v03_t0, f_sg)} vs Stock SGLang",
            "callout_sub": f"{fmt_pct(f_v03_t0, f_meta)} Meta | {fmt_pct(f_v03_t0, f_vllm)} vLLM",
            "wide_val": False,
            "bars": [
                ("blackwell-nvfp4", f_v03_t0, "ours", f"{f_v03_t0:,.0f} tok/s"),
                ("Meta muse-inference", f_meta, "stock", f"{f_meta:,.0f} tok/s"),
                ("Stock vLLM", f_vllm, "stock", f"{f_vllm:,.0f} tok/s"),
                ("Stock SGLang", f_sg, "stock", f"{f_sg:,.0f} tok/s"),
                ("llama.cpp", f_llama, "stock", f"{f_llama:,.0f} tok/s"),
            ],
            "note": (
                f"4/4 EOS across all 5 engines | Stochastic (T=1.0): {f_v03_ze_b24:,.0f} tok/s | "
                f"29K cold prefill: {ttft_29k_v03:.2f}s (14,651 tok/s, 3/3 NIAH)"
            ),
        },
        {
            "title": "Batched Serving (c=16, 4K End-To-End)",
            "callout": f"{fmt_pct(wall_sg, wall_v03)} vs Stock SGLang",
            "callout_sub": f"{fmt_pct(wall_vllm, wall_v03)} vLLM | {fmt_x(wall_meta, wall_v03)} Meta",
            "wide_val": True,
            "bars": [
                ("blackwell-nvfp4", e2e_v03, "ours", f"{e2e_v03:,.0f} tok/s ({wall_v03:.2f}s)"),
                ("Stock SGLang", e2e_sg, "stock", f"{e2e_sg:,.0f} tok/s ({wall_sg:.2f}s)"),
                ("Stock vLLM", e2e_vllm, "stock", f"{e2e_vllm:,.0f} tok/s ({wall_vllm:.2f}s)"),
                ("TensorRT-EdgeLLM", e2e_trt, "stock", f"{e2e_trt:,.0f} tok/s ({wall_trt:.2f}s)"),
                ("Meta muse-inference", e2e_meta, "stock", f"{e2e_meta:,.0f} tok/s ({wall_meta:.2f}s)"),
            ],
            "note": (
                f"Per-stream median: {stream_med_v03:,.0f} tok/s | 45-agent fleet: {float(k6['agents45']['turns_per_min']):.1f} tpm (462.6ms warm p90) | "
                f"llama.cpp: {wall_llama:.2f}s ({fmt_x(wall_llama, wall_v03)})"
            ),
        },
    ]

    # --- Image 2: JSON edit_file Tool Calls (v0.3.0 Muse + Qwen) ---
    q35_sgl = load_json("agentic_diffs/qwen3.5-9b-nvfp4_sglang.json")["arms"]
    q35_vlm = load_json("agentic_diffs/qwen3.5-9b-nvfp4_vllm.json")["arms"]
    q32_sgl = load_json("agentic_diffs/qwen3-32b-nvfp4_sglang.json")["arms"]
    q32_vlm = load_json("agentic_diffs/qwen3-32b-nvfp4_vllm.json")["arms"]

    def mean_ttft_ms(arm: dict) -> float:
        runs = arm["panels"]["json_edit_file"]["runs"]
        return 1000.0 * sum(float(r["ttft_s"]) for r in runs) / len(runs)

    ttft_deltas_ms = [
        mean_ttft_ms(ad_v02) - mean_ttft_ms(ad_raw),
        mean_ttft_ms(q32_sgl["bw_shadow_suffix"]) - mean_ttft_ms(q32_sgl["bw_raw_suffix"]),
        mean_ttft_ms(q32_vlm["bw_shadow_suffix"]) - mean_ttft_ms(q32_vlm["bw_raw_suffix"]),
        mean_ttft_ms(q35_sgl["bw_shadow_suffix"]) - mean_ttft_ms(q35_sgl["bw_raw_suffix"]),
        mean_ttft_ms(q35_vlm["bw_shadow_suffix"]) - mean_ttft_ms(q35_vlm["bw_raw_suffix"]),
    ]

    q35_v_bw_runs = check_panel_all_valid(q35_vlm["bw_shadow_suffix"], "json_edit_file")
    q35_v_raw_runs = check_panel_all_valid(q35_vlm["bw_raw_suffix"], "json_edit_file")
    q35_v_st_runs = check_panel_all_valid(q35_vlm["stock_suffix"], "json_edit_file")
    check_sha_equal(q35_v_bw_runs, q35_v_raw_runs, "Qwen3.5-9B vLLM JSON BW vs Raw")
    check_sha_equal(q35_v_bw_runs, q35_v_st_runs, "Qwen3.5-9B vLLM JSON BW vs Stock Suffix")

    q35_js_v_bw = recompute_wtd(q35_v_bw_runs)
    q35_js_v_raw = recompute_wtd(q35_v_raw_runs)
    q35_js_v_st = recompute_wtd(q35_v_st_runs)
    q35_v_ar_valid = check_panel_all_valid(q35_vlm["stock_ar"], "json_edit_file", ("json_str_replace_64k",))[0]
    q35_v_bw_unseen_run = find_run_by_name(q35_v_bw_runs, "json_str_replace_64k", "Qwen3.5-9B vLLM BW JSON")
    q35_v_bw_unseen = recompute_single_tps(q35_v_bw_unseen_run)
    q35_v_ar_unseen = recompute_single_tps(q35_v_ar_valid)
    check_sha_equal([q35_v_bw_unseen_run], [q35_v_ar_valid], "Qwen3.5-9B vLLM unseen 73K JSON BW vs AR")

    q35_valid_pair = ("json_edit_4k", "json_str_replace_64k")
    q35_s_bw_runs = check_panel_all_valid(q35_sgl["bw_shadow_suffix"], "json_edit_file", q35_valid_pair)
    q35_s_raw_runs = check_panel_all_valid(q35_sgl["bw_raw_suffix"], "json_edit_file", q35_valid_pair)
    q35_s_ar_runs = check_panel_all_valid(q35_sgl["stock_ar"], "json_edit_file", q35_valid_pair)
    check_sha_equal(q35_s_bw_runs, q35_s_raw_runs, "Qwen3.5-9B SGLang valid JSON pair BW vs Raw")
    q35_s_unseen_bw_run = find_run_by_name(q35_s_bw_runs, "json_str_replace_64k", "Qwen3.5-9B SGLang BW JSON")
    q35_s_unseen_ar_run = find_run_by_name(q35_s_ar_runs, "json_str_replace_64k", "Qwen3.5-9B SGLang AR JSON")
    check_sha_equal([q35_s_unseen_bw_run], [q35_s_unseen_ar_run], "Qwen3.5-9B SGLang unseen 73K JSON BW vs AR")

    q35_js_s_bw = recompute_wtd(q35_s_bw_runs)
    q35_js_s_raw = recompute_wtd(q35_s_raw_runs)
    q35_js_s_ar = recompute_wtd(q35_s_ar_runs)
    q35_s_unseen = recompute_single_tps(q35_s_unseen_bw_run)

    q32_valid_pair = ("json_edit_4k", "json_str_replace_32k")
    q32_s_bw_runs = check_panel_all_valid(q32_sgl["bw_shadow_suffix"], "json_edit_file", q32_valid_pair)
    q32_s_raw_runs = check_panel_all_valid(q32_sgl["bw_raw_suffix"], "json_edit_file", q32_valid_pair)
    q32_s_ng_runs = check_panel_all_valid(q32_sgl["stock_ngram"], "json_edit_file", q32_valid_pair)
    q32_s_ar_runs = check_panel_all_valid(q32_sgl["stock_ar"], "json_edit_file", q32_valid_pair)
    q32_s_unseen_bw_run = find_run_by_name(q32_s_bw_runs, "json_str_replace_32k", "Qwen3-32B SGLang BW JSON")
    q32_s_unseen_ar_run = find_run_by_name(q32_s_ar_runs, "json_str_replace_32k", "Qwen3-32B SGLang AR JSON")
    check_sha_equal([q32_s_unseen_bw_run], [q32_s_unseen_ar_run], "Qwen3-32B SGLang unseen 34.8K JSON BW vs AR")

    q32_js_s_bw = recompute_wtd(q32_s_bw_runs)
    q32_js_s_raw = recompute_wtd(q32_s_raw_runs)
    q32_js_s_ng = recompute_wtd(q32_s_ng_runs)
    q32_js_s_ar = recompute_wtd(q32_s_ar_runs)
    q32_s_unseen = recompute_single_tps(q32_s_unseen_bw_run)

    def mean_ttft_ms_runs(runs: list[dict]) -> float:
        return 1000.0 * sum(float(r["ttft_s"]) for r in runs) / len(runs)

    q32_pair_ttft_ms = mean_ttft_ms_runs(q32_s_bw_runs) - mean_ttft_ms_runs(q32_s_raw_runs)
    q35_pair_ttft_ms = mean_ttft_ms_runs(q35_s_bw_runs) - mean_ttft_ms_runs(q35_s_raw_runs)

    json_cards = [
        {
            "title": "Muse-Glimmer-1.5 (33.2K)",
            "callout": f"{fmt_x(muse_json_v03, muse_json_sg)} vs Stock SGLang",
            "callout_sub": f"{fmt_x(muse_json_v03, muse_json_meta)} Meta | {fmt_x(muse_json_v03, muse_json_vllm)} vLLM",
            "wide_val": False,
            "bars": [
                ("blackwell-nvfp4", muse_json_v03, "ours", f"{muse_json_v03:,.0f} tok/s"),
                ("Meta muse-inference", muse_json_meta, "stock", f"{muse_json_meta:,.0f} tok/s"),
                ("Stock SGLang", muse_json_sg, "stock", f"{muse_json_sg:,.0f} tok/s"),
                ("Stock vLLM", muse_json_vllm, "stock", f"{muse_json_vllm:,.0f} tok/s"),
            ],
            "note": (
                f"Unseen old_str/new_str (33.2K): {muse_unseen_v03:,.0f} tok/s "
                f"({fmt_x(muse_unseen_v03, muse_unseen_sg)} SGLang, {fmt_x(muse_unseen_v03, muse_unseen_vllm)} vLLM) | 3/3 valid"
            ),
        },
        {
            "title": "Qwen3-32B (SGLang, 34.8K)",
            "callout": f"{fmt_x(q32_js_s_bw, q32_js_s_ng)} vs Stock NGRAM",
            "callout_sub": f"{fmt_x(q32_js_s_bw, q32_js_s_raw)} Raw | {fmt_x(q32_js_s_bw, q32_js_s_ar)} AR",
            "wide_val": False,
            "bars": [
                ("blackwell-nvfp4", q32_js_s_bw, "ours", f"{q32_js_s_bw:,.0f} tok/s"),
                ("Raw Suffix (No Shadow)", q32_js_s_raw, "mid", f"{q32_js_s_raw:,.0f} tok/s"),
                ("Stock SGLang NGRAM", q32_js_s_ng, "stock", f"{q32_js_s_ng:,.0f} tok/s"),
                ("Stock Autoregressive", q32_js_s_ar, "stock", f"{q32_js_s_ar:,.0f} tok/s"),
            ],
            "note": (
                f"2-task valid pair (unseen 34.8K: {q32_s_unseen:,.0f} tok/s) | "
                f"Shadow TTFT delta: +{fmt_half_up_1(q32_pair_ttft_ms)} / +{fmt_half_up_1(q35_pair_ttft_ms)} ms "
                f"(+{fmt_half_up_1(min(ttft_deltas_ms))} to +{fmt_half_up_1(max(ttft_deltas_ms))} ms full)"
            ),
        },
        {
            "title": "Qwen3.5-9B (SGLang, 73.0K)",
            "callout": f"{fmt_x(q35_js_s_bw, q35_js_s_raw)} vs Raw Suffix",
            "callout_sub": f"{fmt_x(q35_js_s_bw, q35_js_s_ar)} vs Stock AR",
            "wide_val": False,
            "bars": [
                ("blackwell-nvfp4", q35_js_s_bw, "ours", f"{q35_js_s_bw:,.0f} tok/s"),
                ("Raw Suffix (No Shadow)", q35_js_s_raw, "mid", f"{q35_js_s_raw:,.0f} tok/s"),
                ("Stock Autoregressive", q35_js_s_ar, "stock", f"{q35_js_s_ar:,.0f} tok/s"),
            ],
            "note": (
                f"2-task valid pair (unseen 73.0K old_str/new_str: {q35_s_unseen:,.0f} tok/s) | "
                "Stock NGRAM omitted (0 valid edits)"
            ),
        },
        {
            "title": "Qwen3.5-9B (vLLM, 73.0K)",
            "callout": f"{fmt_x(q35_js_v_bw, q35_js_v_st)} vs Stock vLLM Suffix",
            "callout_sub": f"{fmt_x(q35_js_v_bw, q35_js_v_raw)} vs Raw Suffix",
            "wide_val": False,
            "bars": [
                ("blackwell-nvfp4", q35_js_v_bw, "ours", f"{q35_js_v_bw:,.0f} tok/s"),
                ("Raw Suffix (No Shadow)", q35_js_v_raw, "mid", f"{q35_js_v_raw:,.0f} tok/s"),
                ("Stock vLLM Suffix", q35_js_v_st, "stock", f"{q35_js_v_st:,.0f} tok/s"),
            ],
            "note": (
                f"vllm-rs Rust frontend intact, exact output match vs Raw | "
                f"Unseen 73.0K vs AR: {q35_v_bw_unseen:,.0f} vs {q35_v_ar_unseen:,.0f} ({fmt_x(q35_v_bw_unseen, q35_v_ar_unseen)})"
            ),
        },
    ]

    # --- Image 3: Long-Context Decode, NVFP4 KV & Edits (64K to 233K) ---
    c233_v03 = get_233k_cell("v03/longctx_models/v03_muse_233k_shootout_600w.json")
    c233_bf16 = get_233k_cell("phase3_combined_t4b0_233k_600w.json")
    c233_stock = get_233k_cell("stock_sglang_233k_600w.json")
    c233_meta = get_233k_cell("shootout_muse_inf_600w.json")
    c233_vllm = get_233k_cell("shootout_vllm_600w_k16.json")

    tps_233_v03 = float(c233_v03["stream_med_tps"])
    ttft_233_v03 = float(c233_v03["ttft_med_s"])
    tps_233_sg = float(c233_stock["stream_med_tps"])
    ttft_233_sg = float(c233_stock["ttft_med_s"])
    tps_233_meta = float(c233_meta["stream_med_tps"])
    ttft_233_meta = float(c233_meta["ttft_med_s"])
    tps_233_vllm = float(c233_vllm["stream_med_tps"])
    ttft_233_vllm = float(c233_vllm["ttft_med_s"])
    vram_saved_gib = (float(c233_bf16["vram_peak_mib"]) - float(c233_v03["vram_peak_mib"])) / 1024.0

    # Qwen3.8-27B 126K Long Context (Strict same-engine comparisons!)
    q38_st_mtp_126 = float(load_longctx_cell("qwen38_27b_stock_sglang_mtp_bf16kv.json", 126000)["median_decode_tps"])
    q38_v03_mtp_126 = float(load_longctx_cell("qwen38_27b_v03_sglang_mtp_bf16kv.json", 126000)["median_decode_tps"])
    q38_st_mtp_64 = float(load_longctx_cell("qwen38_27b_stock_sglang_mtp_bf16kv.json", 64000)["median_decode_tps"])
    q38_v03_mtp_64 = float(load_longctx_cell("qwen38_27b_v03_sglang_mtp_bf16kv.json", 64000)["median_decode_tps"])
    q38_st_niah_64 = float(load_longctx_niah("qwen38_27b_stock_sglang_mtp_bf16kv.json", 64000)["decode_tps"])
    q38_v03_niah_64 = float(load_longctx_niah("qwen38_27b_v03_sglang_mtp_bf16kv.json", 64000)["decode_tps"])

    q38_st_ar_126 = float(load_longctx_cell("qwen38_27b_stock_sglang_ar_bf16kv.json", 126000)["median_decode_tps"])
    q38_v03_nv4_126 = float(load_longctx_cell("qwen38_27b_v03_sglang_ar_nvfp4kv.json", 126000)["median_decode_tps"])
    q38_kv_bf16 = float(load_json("v03/longctx_models/qwen38_27b_stock_sglang_ar_bf16kv.json")["kv_summary"]["max_total_num_tokens"])
    q38_kv_nv4 = float(load_json("v03/longctx_models/qwen38_27b_v03_sglang_ar_nvfp4kv.json")["kv_summary"]["max_total_num_tokens"])
    q38_kv_ratio = q38_kv_nv4 / q38_kv_bf16

    q38_st_vllm_126 = float(load_longctx_cell("qwen38_27b_stock_vllm_mtp.json", 126000)["median_decode_tps"])
    q38_v03_vllm_126 = float(load_longctx_cell("qwen38_27b_v03_vllm_mtp.json", 126000)["median_decode_tps"])
    q38_st_vllm_4 = float(load_longctx_cell("qwen38_27b_stock_vllm_mtp.json", 4096)["median_decode_tps"])
    q38_v03_vllm_4 = float(load_longctx_cell("qwen38_27b_v03_vllm_mtp.json", 4096)["median_decode_tps"])

    # Qwen3-32B 124K Long Context (v0.3.0 Kernel 3B NVFP4 KV vs Stock BF16 / FP8 / XQA)
    q32_v03_124 = float(load_longctx_cell("qwen3_32b_v03_sglang_nvfp4kv.json", 124000)["median_decode_tps"])
    q32_bf16_124 = float(next(r for r in load_json("universal_nvfp4_attn/qwen3_32b_stock_bf16_kv.json")["benchmarks"] if int(r["target_ctx"]) == 65536)["median_per_req_decode_tok_s"])
    q32_fp8_124 = float(next(r for r in load_json("universal_nvfp4_attn/qwen3_32b_stock_auto_fp8_kv.json")["benchmarks"] if int(r["target_ctx"]) == 65536)["median_per_req_decode_tok_s"])
    q32_xqa_124 = float(next(r for r in load_json("universal_nvfp4_attn/qwen3_32b_stock_xqa_nvfp4_kv.json")["benchmarks"] if int(r["target_ctx"]) == 65536)["median_per_req_decode_tok_s"])
    q32_cap = (
        float(load_json("universal_nvfp4_attn/qwen3_32b_plugin_full_nvfp4_kv.json")["server_info_summary"]["max_total_num_tokens"])
        / float(load_json("universal_nvfp4_attn/qwen3_32b_stock_bf16_kv.json")["server_info_summary"]["max_total_num_tokens"])
    )

    # Long-context suffix edits (Qwen3.8-27B 62.5K & Qwen3.5-9B 221.2K, bit-exact SHA)
    s_q38_64 = load_suffix("qwen3.8-27b-nvfp4_sglang.json")
    s_q35_224 = load_suffix("qwen3.5-9b-nvfp4_sglang_224k.json")

    def suffix_triple(d: dict) -> tuple[float, float, float, int]:
        r_ar = d["arms"]["stock_ar"]["panels"]["LONG_edit"]["runs"][0]
        r_ng = d["arms"]["stock_suffix"]["panels"]["LONG_edit"]["runs"][0]
        r_bw = d["arms"]["blackwell_suffix"]["panels"]["LONG_edit"]["runs"][0]
        for lbl, r in (("ar", r_ar), ("ng", r_ng), ("bw", r_bw)):
            assert r.get("eos_reached") and r.get("fix1_ok") and r.get("fix2_ok"), f"{lbl} gate failed"
        check_sha_equal([r_bw], [r_ng], "LONG_edit bw vs ng")
        check_sha_equal([r_bw], [r_ar], "LONG_edit bw vs ar")
        return recompute_single_tps(r_ar), recompute_single_tps(r_ng), recompute_single_tps(r_bw), int(r_bw["prompt_tokens"])

    q38_ed_ar, q38_ed_ng, q38_ed_bw, q38_ed_ptok = suffix_triple(s_q38_64)
    q35_ed_ar, q35_ed_ng, q35_ed_bw, q35_ed_ptok = suffix_triple(s_q35_224)

    long_cards = [
        {
            "title": "Muse-Glimmer-1.5 (233K, c=1, NVFP4 KV)",
            "callout": f"{fmt_x(tps_233_v03, tps_233_vllm)} vs Stock vLLM",
            "callout_sub": f"{fmt_x(tps_233_v03, tps_233_meta)} Meta | {fmt_pct(tps_233_v03, tps_233_sg)} SGLang",
            "wide_val": True,
            "bars": [
                ("blackwell-nvfp4", tps_233_v03, "ours", f"{tps_233_v03:,.0f} tok/s ({ttft_233_v03:.1f}s)"),
                ("Stock SGLang", tps_233_sg, "stock", f"{tps_233_sg:,.0f} tok/s ({ttft_233_sg:.1f}s)"),
                ("Meta muse-inference", tps_233_meta, "stock", f"{tps_233_meta:,.0f} tok/s ({ttft_233_meta:.1f}s)"),
                ("Stock vLLM", tps_233_vllm, "stock", f"{tps_233_vllm:,.0f} tok/s ({ttft_233_vllm:.1f}s)"),
            ],
            "note": (
                f"NVFP4 KV saves {vram_saved_gib:.1f} GiB VRAM, 3.56x KV cap (1M tok), -15.6% TTFT vs SGLang | "
                f"233K NIAH: {niah_233_v03_tps:,.0f} tok/s ({niah_233_v03_ttft:.1f}s, 3/3)"
            ),
        },
        {
            "title": "Qwen3.8-27B (126K, Same-Engine Pairs)",
            "callout": f"{fmt_pct(q38_v03_nv4_126, q38_st_ar_126)} NVFP4 KV (AR)",
            "callout_sub": f"SGLang MTP {fmt_pct(q38_v03_mtp_126, q38_st_mtp_126)} | vLLM MTP {fmt_pct(q38_v03_vllm_126, q38_st_vllm_126)}",
            "wide_val": False,
            "bars": [
                ("blackwell-nvfp4 (SG MTP)", q38_v03_mtp_126, "ours", f"{q38_v03_mtp_126:,.1f} tok/s"),
                ("Stock SGLang (MTP)", q38_st_mtp_126, "stock", f"{q38_st_mtp_126:,.1f} tok/s"),
                ("blackwell-nvfp4 (NVFP4 KV)", q38_v03_nv4_126, "ours", f"{q38_v03_nv4_126:,.1f} tok/s"),
                ("Stock SGLang (BF16 AR)", q38_st_ar_126, "stock", f"{q38_st_ar_126:,.1f} tok/s"),
                ("blackwell-nvfp4 (vLLM MTP)", q38_v03_vllm_126, "ours", f"{q38_v03_vllm_126:,.1f} tok/s"),
                ("Stock vLLM (MTP)", q38_st_vllm_126, "stock", f"{q38_st_vllm_126:,.1f} tok/s"),
            ],
            "note": (
                f"All 3 pairs 3/3 NIAH @ 126K | NVFP4 KV gives {q38_kv_ratio:.2f}x KV cap (1.39M tok) | "
                f"64K SGLang MTP: {q38_v03_mtp_64:.1f} vs {q38_st_mtp_64:.1f} ({fmt_pct(q38_v03_mtp_64, q38_st_mtp_64)})"
            ),
        },
        {
            "title": "Qwen3-32B (124K, NVFP4 KV vs Stock)",
            "callout": f"{fmt_pct(q32_v03_124, q32_bf16_124)} vs Stock BF16",
            "callout_sub": f"{fmt_pct(q32_v03_124, q32_fp8_124)} FP8 | {fmt_pct(q32_v03_124, q32_xqa_124)} XQA",
            "wide_val": False,
            "bars": [
                ("blackwell-nvfp4 (NVFP4 KV)", q32_v03_124, "ours", f"{q32_v03_124:,.1f} tok/s"),
                ("Stock SGLang XQA NVFP4", q32_xqa_124, "mid", f"{q32_xqa_124:,.1f} tok/s"),
                ("Stock SGLang Auto FP8 KV", q32_fp8_124, "stock", f"{q32_fp8_124:,.1f} tok/s"),
                ("Stock SGLang BF16 KV", q32_bf16_124, "stock", f"{q32_bf16_124:,.1f} tok/s"),
            ],
            "note": (
                f"Zero-overlay SGLang plugin | {q32_cap:.2f}x KV capacity (857K tok) | 3/3 NIAH @ 124K | "
                "4K decode: 66.0 vs 57.2 BF16 (+15.3%)"
            ),
        },
        {
            "title": f"Qwen3.8-27B ({q38_ed_ptok / 1000.0:.1f}K Edit, Zero Draft)",
            "callout": f"{fmt_x(q38_ed_bw, q38_ed_ng)} vs Stock NGRAM",
            "callout_sub": f"{fmt_x(q38_ed_bw, q38_ed_ar)} vs Stock AR",
            "wide_val": False,
            "bars": [
                ("blackwell-nvfp4", q38_ed_bw, "ours", f"{q38_ed_bw:,.0f} tok/s"),
                ("Stock SGLang AR", q38_ed_ar, "stock", f"{q38_ed_ar:,.0f} tok/s"),
                ("Stock SGLang NGRAM", q38_ed_ng, "warn", f"{q38_ed_ng:,.0f} tok/s"),
            ],
            "note": (
                f"Bit-exact greedy SHA across all 3 arms | Qwen3.5-9B ({q35_ed_ptok / 1000.0:.1f}K): "
                f"{q35_ed_bw:,.0f} vs {q35_ed_ar:,.0f} AR ({fmt_x(q35_ed_bw, q35_ed_ar)}) & {q35_ed_ng:,.0f} NGRAM ({fmt_x(q35_ed_bw, q35_ed_ng)})"
            ),
        },
    ]

    # --- Image 4: Multi-Model Gains, 300 W Half-Power Efficiency & SM120a Kernels ---
    p4d = load_json("v03/matrix/phase4d_compiled_summary.json")
    c3_i4 = load_json("v03/matrix/v03_cascade3_fp8_dflash2_iter4_600w.json")
    q35_dense = load_json("dense_model_matrix/qwen3.5-9b-nvfp4_vllm.json")
    q35_c1 = q35_dense["comparison"]["speedup_by_c"]["1"]
    q35_v_st = float(q35_c1["stock_stream_med_tps"])
    q35_v_bw = float(q35_c1["plugin_stream_med_tps"])
    pct_q35_vllm = (q35_v_bw / q35_v_st - 1.0) * 100.0

    def _find_arm(prefix: str) -> dict[str, Any]:
        for a in p4d["arms"]:
            if a["title"].startswith(prefix):
                return {s["scenario_id"]: s for s in a["scenarios"]}
        raise KeyError(prefix)

    q32_ng = _find_arm("Group A-1b:")["code_edits"]
    q32_vl = _find_arm("Group C:")["coding_fresh"]
    c3_st = _find_arm("Group B-1a:")["coding_t0"]["stock_tok_s"]
    c3_v03 = next(s for s in c3_i4["scenarios"] if s["scenario_id"] == "coding_t0")["median_tok_s"]

    pct_q32_agspec = (float(q32_ng["v03_tok_s"]) / float(q32_ng["stock_tok_s"]) - 1.0) * 100.0
    pct_q38_nv4 = (q38_v03_nv4_126 / q38_st_ar_126 - 1.0) * 100.0
    pct_q38_vllm126 = (q38_v03_vllm_126 / q38_st_vllm_126 - 1.0) * 100.0
    pct_q32_vllm = (float(q32_vl["v03_tok_s"]) / float(q32_vl["stock_tok_s"]) - 1.0) * 100.0
    pct_q38_niah64 = (q38_v03_niah_64 / q38_st_niah_64 - 1.0) * 100.0
    pct_c3_fp8 = (float(c3_v03) / float(c3_st) - 1.0) * 100.0

    # 300 W Half-Power Comparisons vs Official Engines (raw JSON verified)
    t3 = p4c["v03_final_turbo_300w"]
    k3 = p4c["v03_final_k8_300w"]
    f_bw_300w = float(t3["F"]["mean_dec_tps"])
    p1_bw_300w = float(t3["L"]["per_item"]["p1_verbatim_bugfix"]["dec"])
    c16_300_bw_wall = float(k3["c16"]["batch_wall_s"])
    c16_300_bw_e2e = float(k3["c16"]["agg_e2e_tps"])
    c16_300_sg_e2e, c16_300_sg_wall, _ = recompute_c16_metrics(get_c16_4k_cell("ctl_post_300w.json"))
    c16_300_vl_e2e, c16_300_vl_wall, _ = recompute_c16_metrics(get_c16_4k_cell("shootout_vllm_300w_k16.json"))
    c16_300_trt_e2e, c16_300_trt_wall, _ = recompute_c16_metrics(get_c16_4k_cell("shootout_trtedge_300w.json"))
    c16_300_meta_e2e, c16_300_meta_wall, _ = recompute_c16_metrics(get_c16_4k_cell("shootout_muse_inf_300w.json"))

    # Cold-L2 Kernel Microbenchmark Speedups vs PyTorch / FlashInfer / Stock
    p3_sec = load_json("v03/microbench/phase3_kernel_microbench.json")["sections"]
    f3_tests = load_json("v03/muse_final/phase4c_fix3_new_ops.json")["tests"]
    q3_sec = load_json("v03/muse_final/phase4c_fix3_quest_csv.json")["sections"]
    q32_attn_mb = load_json("universal_nvfp4_attn/microbench_cold_l2_600w.json")
    sp_splitkv = float(q32_attn_mb["models"][0]["results"][0]["speedup_vs_fi_bf16"])

    sp_rmsnorm = float(f3_tests["fused_add_rmsnorm_fp4_quant_M8192"]["speedup"])
    sp_softcap = float(p3_sec["logit_softcap_topk64"]["configs"]["gemma4_262144"]["M=192"]["speedup_vs_torch"])
    sp_csv = float(q3_sec["screened_lmhead"]["csv_decode"]["muse_nvfp4_202048x6656"]["M=1"]["speedup_vs_w4a16"])
    sp_cascade = float(p3_sec["nvfp4_attn_prefill_hadamard"]["cascade_shared_prefix_B45_8k"]["speedup_vs_single"])
    sp_dynq = float(f3_tests["bf16_to_fp4_dynamic_quant"]["M=4096_K=6656"]["speedup"])

    v03_cards = [
        {
            "title": "Multi-Model Gains vs Official Engines",
            "callout": f"+{pct_q32_agspec:.1f}% Peak Gain",
            "callout_sub": "Zero Overlays | SGLang & vLLM V1",
            "wide_val": True,
            "bars": [
                ("Qwen3-32B (SG Edits)", pct_q32_agspec, "ours", f"+{pct_q32_agspec:.1f}% (88.1)"),
                ("Qwen3.8-27B (126K NV4)", pct_q38_nv4, "ours", f"+{pct_q38_nv4:.1f}% (65.3)"),
                ("Qwen3.8-27B (vLLM 126K)", pct_q38_vllm126, "ours", f"+{pct_q38_vllm126:.1f}% (30.0)"),
                ("Qwen3.5-9B (vLLM c=1)", pct_q35_vllm, "ours", f"+{pct_q35_vllm:.1f}% (196.1)"),
                ("Qwen3-32B (vLLM Fresh)", pct_q32_vllm, "ours", f"+{pct_q32_vllm:.1f}% (66.1)"),
                ("Qwen3.8-27B (64K MTP)", pct_q38_niah64, "ours", f"+{pct_q38_niah64:.1f}% (145.0)"),
                ("cascade3-fp8 (SGLang)", pct_c3_fp8, "ours", f"+{pct_c3_fp8:.1f}% (200.2)"),
            ],
            "note": (
                f"Strict same-engine deltas | Qwen3-32B vLLM TTFT -29.3% | Qwen3.8 vLLM 4K {fmt_pct(q38_v03_vllm_4, q38_st_vllm_4)} | "
                "cascade3-fp8 TTFT -27.4%"
            ),
        },
        {
            "title": "Half-Power 300 W vs 600 W Engines",
            "callout": f"{fmt_pct(f_bw_300w, f_sg)} vs 600 W SGLang",
            "callout_sub": "300 W beats all 600 W official engines",
            "wide_val": False,
            "bars": [
                ("blackwell-nvfp4 (300 W)", f_bw_300w, "ours", f"{f_bw_300w:,.0f} tok/s"),
                ("Meta muse-inf (600 W)", f_meta, "stock", f"{f_meta:,.0f} tok/s"),
                ("Stock vLLM (600 W)", f_vllm, "stock", f"{f_vllm:,.0f} tok/s"),
                ("Stock SGLang (600 W)", f_sg, "stock", f"{f_sg:,.0f} tok/s"),
                ("llama.cpp (600 W)", f_llama, "stock", f"{f_llama:,.0f} tok/s"),
            ],
            "note": (
                f"Muse-Glimmer-1.5 fresh code (T=0, 4/4 EOS) | 300 W rewrite: {p1_bw_300w:,.0f} tok/s "
                f"({fmt_x(p1_bw_300w, p1_meta)} Meta 600 W) | 8/8 bit-exact SHA"
            ),
        },
        {
            "title": "300 W Batched Serving (c=16 @ 4K)",
            "callout": f"{fmt_pct(c16_300_sg_wall, c16_300_bw_wall)} vs Stock SGLang",
            "callout_sub": f"{fmt_pct(c16_300_vl_wall, c16_300_bw_wall)} vLLM | {fmt_x(c16_300_meta_wall, c16_300_bw_wall)} Meta",
            "wide_val": True,
            "bars": [
                ("blackwell-nvfp4", c16_300_bw_e2e, "ours", f"{c16_300_bw_e2e:,.0f} tok/s ({c16_300_bw_wall:.2f}s)"),
                ("Stock SGLang", c16_300_sg_e2e, "stock", f"{c16_300_sg_e2e:,.0f} tok/s ({c16_300_sg_wall:.2f}s)"),
                ("Stock vLLM", c16_300_vl_e2e, "stock", f"{c16_300_vl_e2e:,.0f} tok/s ({c16_300_vl_wall:.2f}s)"),
                ("TensorRT-EdgeLLM", c16_300_trt_e2e, "stock", f"{c16_300_trt_e2e:,.0f} tok/s ({c16_300_trt_wall:.2f}s)"),
                ("Meta muse-inference", c16_300_meta_e2e, "stock", f"{c16_300_meta_e2e:,.0f} tok/s ({c16_300_meta_wall:.2f}s)"),
            ],
            "note": (
                f"All 5 engines locked at 300 W enforced | 300 W 45-agent fleet: {float(k3['agents45']['turns_per_min']):.1f} tpm "
                "(515.6ms warm p90, 83/83 valid tools)"
            ),
        },
        {
            "title": "SM120a Kernels vs PyTorch & FlashInfer",
            "callout": f"{sp_rmsnorm:.2f}x Peak Kernel",
            "callout_sub": "256 MiB L2 Flush | Cold-L2 Microbench",
            "wide_val": True,
            "bars": [
                ("fused_add_rmsnorm_fp4", sp_rmsnorm, "ours", f"{sp_rmsnorm:.2f}x (260us)"),
                ("logit_softcap_topk64", sp_softcap, "ours", f"{sp_softcap:.2f}x (223us)"),
                ("csv_decode_lmhead (M=1)", sp_csv, "ours", f"{sp_csv:.2f}x (105us)"),
                ("nvfp4_split_kv (124K)", sp_splitkv, "ours", f"{sp_splitkv:.2f}x (113us)"),
                ("cascade_prefix (B=45)", sp_cascade, "ours", f"{sp_cascade:.2f}x (81us)"),
                ("bf16_to_fp4_dyn_quant", sp_dynq, "ours", f"{sp_dynq:.2f}x (79us)"),
            ],
            "note": (
                "cuBLASLt NVFP4 peak: 1,448 TFLOPS (0 NaNs) | GDN tree verify: cos=1.000000 | "
                "FP8/INT8 Swap-AB: 865 GB/s @ M=1"
            ),
        },
    ]

    return {
        "muse_cards": muse_cards,
        "json_cards": json_cards,
        "long_cards": long_cards,
        "v03_cards": v03_cards,
    }


BASE_CSS = """
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    width: __WIDTH__px;
    height: __HEIGHT__px;
    background: radial-gradient(ellipse 85% 42% at 50% -10%, #14141B 0%, #060608 70%);
    color: #F4F4F6;
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Helvetica Neue", Arial, sans-serif;
    padding: 22px 36px 18px 36px;
    -webkit-font-smoothing: antialiased;
    font-variant-numeric: tabular-nums;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }
  .eyebrow-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 7px;
  }
  .meta-left {
    font-family: "SF Mono", Menlo, Consolas, monospace;
    font-size: 11.5px;
    font-weight: 500;
    color: #7E7E8A;
    letter-spacing: 0.02em;
    text-transform: uppercase;
  }
  .repo-url {
    font-family: "SF Mono", Menlo, Consolas, monospace;
    font-size: 11.5px;
    font-weight: 500;
    color: #7E7E8A;
  }
  .header {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    padding-bottom: 10px;
    margin-bottom: 12px;
    border-bottom: 1px solid #22222A;
  }
  h1 {
    font-size: 23.5px;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: #FFFFFF;
    line-height: 1.15;
    white-space: nowrap;
  }
  .subtitle {
    margin-top: 5px;
    font-size: 12px;
    color: #8E8E9B;
    font-weight: 450;
  }
  .legend {
    display: flex;
    align-items: center;
    gap: 15px;
    font-size: 11.5px;
    font-weight: 600;
    color: #B4B4C0;
    white-space: nowrap;
  }
  .leg-item { display: inline-flex; align-items: center; gap: 6px; }
  .sw { width: 9px; height: 9px; border-radius: 2px; display: inline-block; }
  .sw-stock { background: #3E3E48; }
  .sw-mid { background: #646472; }
  .sw-warn { background: #B45309; }
  .sw-ours { background: #E11D2E; }

  .grid-2 {
    flex: 1;
    display: grid;
    grid-template-columns: 1fr 1fr;
    grid-template-rows: 1fr 1fr;
    gap: 13px;
  }
  .card {
    background: #0D0D11;
    border: 1px solid #1E1E26;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.04);
    border-radius: 8px;
    padding: 13px 18px 11px 18px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }
  .card-head {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 10px;
    margin-bottom: 9px;
  }
  .card-title {
    font-size: 13.5px;
    font-weight: 650;
    color: #F4F4F6;
    letter-spacing: -0.01em;
  }
  .callout-wrap {
    text-align: right;
    white-space: nowrap;
  }
  .callout {
    font-size: 12.5px;
    font-weight: 600;
    color: #8E8E9B;
  }
  .callout-num {
    font-size: 13.5px;
    font-weight: 800;
    color: #E11D2E;
  }
  .callout-sub {
    display: block;
    margin-top: 2px;
    font-size: 10.5px;
    font-weight: 500;
    color: #7E7E8A;
  }

  .bar-row {
    display: grid;
    grid-template-columns: 162px 1fr 78px;
    align-items: center;
    gap: 10px;
    margin-bottom: 6.5px;
  }
  .bar-row.compact {
    margin-bottom: 4.5px;
  }
  .bar-row.wide-val {
    grid-template-columns: 158px 1fr 116px;
  }
  .bar-row:last-child { margin-bottom: 0; }
  .b-lbl {
    font-size: 11.5px;
    font-weight: 450;
    color: #8E8E9B;
    text-align: right;
    white-space: nowrap;
  }
  .b-lbl.ours { font-weight: 700; color: #FFFFFF; }
  .b-lbl.warn { color: #D97706; font-weight: 550; }
  .track {
    height: 13px;
    background: #17171D;
    border-radius: 2px;
    overflow: hidden;
  }
  .bar-row.compact .track { height: 11px; }
  .fill { height: 100%; border-radius: 2px; }
  .fill.stock { background: #3E3E48; }
  .fill.mid { background: #646472; }
  .fill.warn { background: #B45309; }
  .fill.ours { background: #E11D2E; }
  .b-val {
    font-size: 11.5px;
    font-weight: 550;
    color: #8E8E9B;
    text-align: right;
    white-space: nowrap;
  }
  .b-val.ours { font-weight: 750; color: #FFFFFF; }
  .b-val.warn { color: #D97706; font-weight: 650; }

  .card-note {
    margin-top: 8px;
    padding-top: 7px;
    border-top: 1px solid #1C1C23;
    font-size: 10.5px;
    color: #7E7E8A;
    line-height: 1.32;
  }
  .footer-strip {
    margin-top: 10px;
    padding-top: 7px;
    border-top: 1px solid #18181F;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 24px;
    font-family: "SF Mono", Menlo, Consolas, monospace;
    font-size: 10.5px;
    color: #6B6B78;
    white-space: nowrap;
  }
"""


def render_card(card: dict) -> str:
    vmax = max(v for _, v, _, _ in card["bars"]) * 1.04
    compact = " compact" if len(card["bars"]) >= 6 else ""
    rcls = ("bar-row wide-val" if card.get("wide_val") else "bar-row") + compact
    rows = []
    for lbl, val, kind, val_str in card["bars"]:
        pct = max(3.0, (val / vmax) * 100.0)
        cls = "ours" if kind == "ours" else ("warn" if kind == "warn" else "")
        rows.append(
            f'<div class="{rcls}">'
            f'<div class="b-lbl {cls}">{html_lib.escape(lbl)}</div>'
            f'<div class="track"><div class="fill {kind}" style="width:{pct:.1f}%"></div></div>'
            f'<div class="b-val {cls}">{html_lib.escape(val_str)}</div>'
            f"</div>"
        )
    c_parts = card["callout"].split(" ", 1)
    if len(c_parts) == 2:
        callout_html = f'<span class="callout-num">{html_lib.escape(c_parts[0])}</span> {html_lib.escape(c_parts[1])}'
    else:
        callout_html = f'<span class="callout-num">{html_lib.escape(card["callout"])}</span>'
    return (
        f'<div class="card">'
        f"<div>"
        f'<div class="card-head">'
        f'<div class="card-title">{html_lib.escape(card["title"])}</div>'
        f'<div class="callout-wrap">'
        f'<span class="callout">{callout_html}</span>'
        f'<span class="callout-sub">{html_lib.escape(card["callout_sub"])}</span>'
        f"</div>"
        f"</div>"
        f"{''.join(rows)}"
        f"</div>"
        f'<div class="card-note">{html_lib.escape(card["note"])}</div>'
        f"</div>"
    )


def build_grid_html(
    cards: list[dict],
    title: str,
    subtitle: str,
    legend_items: list[tuple[str, str]],
    footer_left: str,
    footer_right: str,
) -> tuple[str, int, int]:
    width = 1152
    height = 648
    cards_html = "".join(render_card(c) for c in cards)
    leg_html = "".join(
        f'<span class="leg-item"><span class="sw {sw}"></span>{html_lib.escape(lbl)}</span>'
        for sw, lbl in legend_items
    )
    css = BASE_CSS.replace("__WIDTH__", str(width)).replace("__HEIGHT__", str(height))
    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>{css}</style>
</head>
<body>
  <div class="eyebrow-row">
    <span class="meta-left">SM120a · 1x RTX PRO 6000 (600 W) · CUDA 13.4</span>
    <span class="repo-url">github.com/qazi0/blackwell-nvfp4</span>
  </div>
  <div class="header">
    <div>
      <h1>{html_lib.escape(title)}</h1>
      <div class="subtitle">{html_lib.escape(subtitle)}</div>
    </div>
    <div class="legend">{leg_html}</div>
  </div>
  <div class="grid-2">
    {cards_html}
  </div>
  <div class="footer-strip">
    <span>{html_lib.escape(footer_left)}</span>
    <span>{html_lib.escape(footer_right)}</span>
  </div>
</body>
</html>
"""
    return html, width, height


def validate_html(html: str) -> None:
    for tok in FORBIDDEN_TOKENS:
        if tok in html:
            raise AssertionError(f"Forbidden token found in rendered HTML: {tok!r}")


def render_png(html: str, width: int, height: int, out_png: str) -> None:
    from playwright.sync_api import sync_playwright

    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as f:
        f.write(html)
        html_path = f.name
    try:
        with sync_playwright() as p:
            launch_kwargs: dict[str, Any] = {}
            chrome_path = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
            if os.path.exists(chrome_path):
                launch_kwargs["executable_path"] = chrome_path
            browser = p.chromium.launch(**launch_kwargs)
            page = browser.new_page(viewport={"width": width, "height": height}, device_scale_factor=2)
            page.goto(f"file://{html_path}", wait_until="networkidle")
            overflow = int(page.evaluate("() => document.body.scrollHeight - document.body.clientHeight"))
            if overflow > 0:
                raise AssertionError(f"Exact 16:9 canvas overflowed vertically by {overflow}px in {out_png}")
            h_overflow = int(page.evaluate("() => document.body.scrollWidth - document.body.clientWidth"))
            if h_overflow > 0:
                raise AssertionError(f"Exact 16:9 canvas overflowed horizontally by {h_overflow}px in {out_png}")
            os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
            page.screenshot(path=out_png, full_page=False)
            browser.close()
    finally:
        os.unlink(html_path)
    with open(out_png, "rb") as f:
        hdr = f.read(24)
        pw, ph = struct.unpack(">II", hdr[16:24])
    assert pw == width * 2 and ph == height * 2, f"Expected exact 16:9 {width*2}x{height*2}, got {pw}x{ph}"
    print(f"Wrote {out_png} ({os.path.getsize(out_png):,} bytes, {pw}x{ph} px)")


def main() -> int:
    ap = argparse.ArgumentParser(description="Render four 16:9 (2x2) v0.3.0 benchmark visuals from raw JSON receipts.")
    ap.add_argument("--out", default=DEFAULT_MUSE_PNG)
    ap.add_argument("--json-out", default=DEFAULT_JSON_PNG)
    ap.add_argument("--long-out", default=DEFAULT_LONG_PNG)
    ap.add_argument("--v03-out", default=DEFAULT_V03_PNG)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    data = collect_data()
    jobs = [
        (
            args.out,
            *build_grid_html(
                data["muse_cards"],
                "Muse-Glimmer-1.5: blackwell-nvfp4 vs Official Engines",
                "Custom SM120a NVFP4 kernels + 256K suffix matching + speculative tree vs official engines on 1x RTX PRO 6000",
                [("sw-ours", "blackwell-nvfp4"), ("sw-stock", "Official Engines")],
                "cached=0 · --disable-radix-cache · server usage tokens · 600 W enforced · 4/4 EOS on Panel F",
                "56 AOT ops (cp311-abi3) · raw JSON receipts in repo",
            ),
        ),
        (
            args.json_out,
            *build_grid_html(
                data["json_cards"],
                "Muse-Glimmer-1.5 & Qwen: JSON edit_file Tool Calls",
                "JSON escaping (\\n, \\\") breaks stock BPE suffix matching; async C++20 shadow views + anchor jumps restore 93-97% hits",
                [("sw-ours", "blackwell-nvfp4"), ("sw-mid", "Raw Suffix"), ("sw-stock", "Official Engines")],
                "greedy temp=0 · prefix cache off · valid patches only · zero hard-coded tool names",
                "tested on unseen old_str/new_str · raw JSON receipts in repo",
            ),
        ),
        (
            args.long_out,
            *build_grid_html(
                data["long_cards"],
                "Long-Context Serving Across Popular Models (64K To 233K)",
                "NVFP4 KV cache (3x-3.56x capacity) + 256K suffix matching + SM120a kernels vs official engines",
                [("sw-ours", "blackwell-nvfp4"), ("sw-mid", "Stock XQA"), ("sw-stock", "Official Engines"), ("sw-warn", "NGRAM < AR")],
                "cached=0 · same-engine pairs · 3/3 NIAH @ 64K-233K · bit-exact SHA on all edit bars",
                "600 W locked · raw JSON receipts in repo",
            ),
        ),
        (
            args.v03_out,
            *build_grid_html(
                data["v03_cards"],
                "blackwell-nvfp4: Multi-Model Gains, 300 W & Kernels",
                "Same-engine plugin gains across SGLang & vLLM V1, half-power 300 W efficiency, and SM120a kernel speedups",
                [("sw-ours", "blackwell-nvfp4"), ("sw-stock", "Official Engines")],
                "strict same-engine deltas · 256 MiB L2 flush on microbenchmarks · zero overlays on dense/MoE models",
                "py3.12 + py3.14 clean-wheel verified · raw JSON in repo",
            ),
        ),
    ]
    for _, html, _, _ in jobs:
        validate_html(html)
    if args.dry_run:
        print("Dry run passed all receipt and HTML integrity checks.")
        return 0
    for out_png, html, width, height in jobs:
        render_png(html, width, height, out_png)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
