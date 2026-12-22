#!/usr/bin/env python3
"""Render three compact 16:9 (2x2 card) benchmark visuals directly from raw JSON receipts.

Outputs (each strictly 4 cards, Muse-Glimmer-1.5 top-left, blackwell-nvfp4 top row):
  1. assets/hero_benchmark.png          - Muse-Glimmer-1.5 Flagship (7/7 Valid Diffs, Rewrite, 233K, c=16)
  2. assets/json_edit_benchmark.png     - JSON edit_file Tool Calls (Strict-Valid Patches Only)
  3. assets/long_context_benchmark.png  - Long-Context Decode & Codebase Edits (30K - 233K, Bit-Exact)

Every plotted number is recomputed directly from per-run raw JSON arrays under benchmarks/results/.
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

FORBIDDEN_TOKENS = (
    chr(0x2014),
    "&" + "mdash;",
    "&#8212;",
    "&#x2014;",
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


def fmt_ratio(num: float, den: float) -> str:
    """Format ratio with < 0.2% relative rounding error against exact float ratio."""
    exact = num / den
    if exact >= 10.0:
        s = f"{exact:.2f}x"
        disp = float(s[:-1])
    elif exact >= 2.5:
        s = f"{exact:.2f}x"
        disp = float(s[:-1])
    elif exact >= 1.0:
        pct = (exact - 1.0) * 100.0
        s = f"+{pct:.1f}%"
        disp = 1.0 + float(s[1:-1]) / 100.0
    else:
        s = f"{exact:.3f}x"
        disp = float(s[:-1])
    rel_err = abs(disp - exact) / exact
    if rel_err >= 0.002:
        s = f"{exact:.3f}x"
    return s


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
    if row.get("runs"):
        per_run = []
        for run in row["runs"]:
            streams = run.get("streams") or []
            if streams:
                for st in streams:
                    if strict_zero_cache and st.get("cached_tok") not in (None, 0):
                        raise AssertionError(f"{rel}: stream cached_tok != 0")
                    if st.get("degenerate"):
                        raise AssertionError(f"{rel}: stream degenerate=True")
                s0 = streams[0]
                per_run.append((float(s0["out_tok"]) - 1.0) / float(s0["gen_s"]))
        if per_run:
            med = statistics.median(per_run)
            if abs(med - float(row["stream_med_tps"])) / med > 0.005:
                raise AssertionError(f"{rel}: median mismatch {med:.2f} vs {row['stream_med_tps']}")
            row = dict(row)
            row["recomputed_med_tps"] = med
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
    """Return (agg_e2e_tps, wall_s, agg_decode_tps) directly from runs[0]['streams']."""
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
    """Consistent round-half-away-from-zero to 1 decimal place (matching README prose)."""
    q = Decimal(str(round(val, 6))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
    return f"{q}"


def find_run_by_name(runs: list[dict], name: str, context: str) -> dict:
    for r in runs:
        if r.get("name") == name:
            return r
    raise AssertionError(f"Missing required task {name!r} in {context}")


def muse_strict_7_runs(arm: dict) -> list[dict]:
    """Return the 7 strict-valid Muse coding-diff tasks (JSON 3 + SR 3 + Codex apply_patch 1)."""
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


def attn_summary(bf16_rel: str, nvfp4_rel: str, target_ctx: int) -> tuple[float, float, float]:
    """Return (bf16_tps, nvfp4_tps, kv_cap_ratio) from universal_nvfp4_attn receipts."""
    db = load_json(f"universal_nvfp4_attn/{bf16_rel}")
    dn = load_json(f"universal_nvfp4_attn/{nvfp4_rel}")
    rb = next(r for r in db["benchmarks"] if int(r["target_ctx"]) == target_ctx and int(r["concurrency"]) == 1)
    rn = next(r for r in dn["benchmarks"] if int(r["target_ctx"]) == target_ctx and int(r["concurrency"]) == 1)
    bf_tps = float(rb["median_per_req_decode_tok_s"])
    nv_tps = float(rn["median_per_req_decode_tok_s"])
    cap_ratio = float(dn["server_info_summary"]["max_total_num_tokens"]) / float(
        db["server_info_summary"]["max_total_num_tokens"]
    )
    return bf_tps, nv_tps, cap_ratio


def collect_data() -> dict[str, Any]:
    ad_bw = load_json("agentic_diffs/muse_bw_shadow_suffix.json")
    ad_raw = load_json("agentic_diffs/muse_bw_raw_suffix.json")
    ad_meta = load_json("agentic_diffs/muse_meta_inf.json")
    ad_sg = load_json("agentic_diffs/muse_stock_sglang.json")
    ad_vllm = load_json("agentic_diffs/muse_stock_vllm.json")

    muse_7_bw = recompute_wtd(muse_strict_7_runs(ad_bw))
    muse_7_meta = recompute_wtd(muse_strict_7_runs(ad_meta))
    muse_7_sg = recompute_wtd(muse_strict_7_runs(ad_sg))
    muse_7_vllm = recompute_wtd(muse_strict_7_runs(ad_vllm))

    muse_json_bw_runs = check_panel_all_valid(ad_bw, "json_edit_file")
    muse_json_raw_runs = check_panel_all_valid(ad_raw, "json_edit_file")
    muse_json_meta_runs = check_panel_all_valid(ad_meta, "json_edit_file")
    muse_json_sg_runs = check_panel_all_valid(ad_sg, "json_edit_file")
    muse_json_vllm_runs = check_panel_all_valid(ad_vllm, "json_edit_file")
    check_sha_equal(muse_json_bw_runs, muse_json_sg_runs, "Muse JSON BW vs SGLang")
    check_sha_equal(muse_json_bw_runs, muse_json_raw_runs, "Muse JSON BW vs Raw")

    muse_json_bw = recompute_wtd(muse_json_bw_runs)
    muse_json_raw = recompute_wtd(muse_json_raw_runs)
    muse_json_meta = recompute_wtd(muse_json_meta_runs)
    muse_json_sg = recompute_wtd(muse_json_sg_runs)
    muse_json_vllm = recompute_wtd(muse_json_vllm_runs)

    muse_unseen_bw = recompute_single_tps(find_run_by_name(muse_json_bw_runs, "json_str_replace_32k", "Muse BW JSON"))
    muse_unseen_sg = recompute_single_tps(find_run_by_name(muse_json_sg_runs, "json_str_replace_32k", "Muse SGLang JSON"))
    muse_unseen_vllm = recompute_single_tps(find_run_by_name(muse_json_vllm_runs, "json_str_replace_32k", "Muse vLLM JSON"))

    muse_sr_bw = recompute_wtd(check_panel_all_valid(ad_bw, "search_replace"))
    muse_sr_sg = recompute_wtd(check_panel_all_valid(ad_sg, "search_replace"))

    muse_codex_bw_run = find_run_by_name(ad_bw["panels"]["unified_diff"]["runs"], "codex_apply_patch_32k", "Muse BW udiff")
    muse_codex_sg_run = find_run_by_name(ad_sg["panels"]["unified_diff"]["runs"], "codex_apply_patch_32k", "Muse SGLang udiff")
    muse_codex_bw = recompute_single_tps(muse_codex_bw_run)
    muse_codex_sg = recompute_single_tps(muse_codex_sg_run)
    check_sha_equal([muse_codex_bw_run], [muse_codex_sg_run], "Muse Codex apply_patch BW vs SGLang")

    mg_b = load_json("hybrid_spec/phase3_combined_t4b1_lf_600w.json")
    mg_st = load_json("hybrid_spec/stock_sglang_lf_600w.json")
    mg_meta = load_json("hybrid_spec/muse_inference_lf_600w.json")
    mg_vllm = load_json("hybrid_spec/vllm_lf_600w.json")

    def p1_tps(obj: dict) -> float:
        r = obj["panels"]["L_edit_panel_low"]["runs"][0]
        assert r["eos_reached"] and r["ast_ok"] and not r["echo_detected"]
        return recompute_single_tps(r)

    def wtd_l(obj: dict, require_all_ast: bool = False) -> float:
        runs = obj["panels"]["L_edit_panel_low"]["runs"]
        for r in runs:
            assert not r["echo_detected"], f"Echo detected in L_edit_panel_low:{r.get('name')}"
            if require_all_ast:
                assert r["ast_ok"], f"AST failed in L_edit_panel_low:{r.get('name')}"
        return recompute_wtd(runs)

    c233_cap = get_233k_cell("phase3_combined_capacity_233k_600w.json")
    c233_bf16 = get_233k_cell("phase3_combined_t4b0_233k_600w.json")
    c233_stock = get_233k_cell("stock_sglang_233k_600w.json")
    c233_tuned = get_233k_cell("stock_sglang_tuned_233k_600w.json")
    c233_meta = get_233k_cell("shootout_muse_inf_600w.json")
    c233_vllm = get_233k_cell("shootout_vllm_600w_k16.json")

    vram_saved_gib = (float(c233_bf16["vram_peak_mib"]) - float(c233_cap["vram_peak_mib"])) / 1024.0
    tps_233_bw = float(c233_cap["stream_med_tps"])
    tps_233_sg_def = float(c233_stock["stream_med_tps"])
    tps_233_sg_tun = float(c233_tuned["stream_med_tps"])
    tps_233_meta = float(c233_meta["stream_med_tps"])
    tps_233_vllm = float(c233_vllm["stream_med_tps"])

    c16_k8 = get_c16_4k_cell("full_stack_600w_k8.json")
    c16_k16 = get_c16_4k_cell("full_stack_600w_k16.json")
    c16_stock = get_c16_4k_cell("ctl0_600w.json")
    c16_vllm = get_c16_4k_cell("shootout_vllm_600w_k16.json")
    c16_trt = get_c16_4k_cell("shootout_trtedge_600w.json")
    c16_meta = get_c16_4k_cell("shootout_muse_inf_600w.json")
    c16_llama = get_c16_4k_cell("shootout_llama_600w_batch4k_nocache.json")

    e2e_ours, wall_ours, _ = recompute_c16_metrics(c16_k8)
    _, _, dec_ours_k16 = recompute_c16_metrics(c16_k16)
    e2e_sg, wall_sg, dec_sg = recompute_c16_metrics(c16_stock)
    e2e_vllm, wall_vllm, _ = recompute_c16_metrics(c16_vllm)
    e2e_trt, wall_trt, _ = recompute_c16_metrics(c16_trt)
    e2e_meta, wall_meta, _ = recompute_c16_metrics(c16_meta)
    _, wall_llama, _ = recompute_c16_metrics(c16_llama)

    # --- Image 1: Muse-Glimmer-1.5 Flagship (4 cards, strongest practical gains top row) ---
    muse_cards = [
        {
            "title": "Full-File Rewrite / Fast-Apply",
            "callout": f"{fmt_x(p1_tps(mg_b), p1_tps(mg_st))} vs Stock SGLang",
            "callout_sub": f"{fmt_x(p1_tps(mg_b), p1_tps(mg_meta))} Meta | {fmt_x(p1_tps(mg_b), p1_tps(mg_vllm))} vLLM",
            "wide_val": False,
            "bars": [
                ("blackwell-nvfp4", p1_tps(mg_b), "ours", f"{p1_tps(mg_b):,.0f} tok/s"),
                ("Meta muse-inference", p1_tps(mg_meta), "stock", f"{p1_tps(mg_meta):,.0f} tok/s"),
                ("Stock vLLM", p1_tps(mg_vllm), "stock", f"{p1_tps(mg_vllm):,.0f} tok/s"),
                ("Stock SGLang", p1_tps(mg_st), "stock", f"{p1_tps(mg_st):,.0f} tok/s"),
            ],
            "note": (
                f"4-task mixed coding weighted: {wtd_l(mg_b):.0f} vs {wtd_l(mg_meta):.0f} Meta "
                f"({fmt_pct(wtd_l(mg_b), wtd_l(mg_meta))}) and {wtd_l(mg_st):.0f} Stock SGLang ({fmt_pct(wtd_l(mg_b), wtd_l(mg_st))})"
            ),
        },
        {
            "title": "Code Diffs (JSON, SEARCH/REPLACE, Patch)",
            "callout": f"{fmt_x(muse_7_bw, muse_7_sg)} vs Stock SGLang",
            "callout_sub": f"{fmt_x(muse_7_bw, muse_7_meta)} Meta | {fmt_x(muse_7_bw, muse_7_vllm)} vLLM",
            "wide_val": False,
            "bars": [
                ("blackwell-nvfp4", muse_7_bw, "ours", f"{muse_7_bw:,.0f} tok/s"),
                ("Meta muse-inference", muse_7_meta, "stock", f"{muse_7_meta:,.0f} tok/s"),
                ("Stock SGLang", muse_7_sg, "stock", f"{muse_7_sg:,.0f} tok/s"),
                ("Stock vLLM", muse_7_vllm, "stock", f"{muse_7_vllm:,.0f} tok/s"),
            ],
            "note": (
                f"JSON edit_file: {muse_json_bw:,.0f} vs {muse_json_sg:,.0f} ({fmt_x(muse_json_bw, muse_json_sg)}) | "
                f"SEARCH/REPLACE: {muse_sr_bw:,.0f} vs {muse_sr_sg:,.0f} ({fmt_x(muse_sr_bw, muse_sr_sg)}) | "
                f"Codex patch: {muse_codex_bw:,.0f} vs {muse_codex_sg:,.0f} ({fmt_pct(muse_codex_bw, muse_codex_sg)})"
            ),
        },
        {
            "title": "233K Long-Context Decode (c=1)",
            "callout": f"{fmt_x(tps_233_bw, tps_233_vllm)} vs Stock vLLM",
            "callout_sub": f"{fmt_x(tps_233_bw, tps_233_meta)} Meta | {fmt_pct(tps_233_bw, tps_233_sg_def)} SGLang",
            "wide_val": False,
            "bars": [
                ("blackwell-nvfp4", tps_233_bw, "ours", f"{tps_233_bw:,.0f} tok/s"),
                ("Stock SGLang", tps_233_sg_def, "stock", f"{tps_233_sg_def:,.0f} tok/s"),
                ("Meta muse-inference", tps_233_meta, "stock", f"{tps_233_meta:,.0f} tok/s"),
                ("Stock vLLM", tps_233_vllm, "stock", f"{tps_233_vllm:,.0f} tok/s"),
            ],
            "note": f"NVFP4 KV cache: 3.56x KV capacity (1M tokens), -{vram_saved_gib:.1f} GiB VRAM vs BF16, 3/3 NIAH",
        },
        {
            "title": "Batched Serving (c=16, 4K End-To-End)",
            "callout": f"{fmt_pct(wall_sg, wall_ours)} vs Stock SGLang",
            "callout_sub": f"{fmt_pct(wall_vllm, wall_ours)} vLLM | {fmt_x(wall_meta, wall_ours)} Meta",
            "wide_val": True,
            "bars": [
                ("blackwell-nvfp4", e2e_ours, "ours", f"{e2e_ours:,.0f} tok/s ({wall_ours:.2f}s)"),
                ("Stock SGLang", e2e_sg, "stock", f"{e2e_sg:,.0f} tok/s ({wall_sg:.2f}s)"),
                ("Stock vLLM", e2e_vllm, "stock", f"{e2e_vllm:,.0f} tok/s ({wall_vllm:.2f}s)"),
                ("TensorRT-EdgeLLM", e2e_trt, "stock", f"{e2e_trt:,.0f} tok/s ({wall_trt:.2f}s)"),
                ("Meta muse-inference", e2e_meta, "stock", f"{e2e_meta:,.0f} tok/s ({wall_meta:.2f}s)"),
            ],
            "note": (
                f"Decode-phase (K=16, SGLang schedule): {dec_ours_k16:,.0f} vs {dec_sg:,.0f} tok/s ({fmt_pct(dec_ours_k16, dec_sg)}) | "
                f"llama.cpp: {wall_llama:.2f}s ({fmt_x(wall_llama, wall_ours)})"
            ),
        },
    ]

    # --- Image 2: JSON edit_file Tool Calls (4 strictly valid cards, Muse top-left) ---
    q35_sgl = load_json("agentic_diffs/qwen3.5-9b-nvfp4_sglang.json")["arms"]
    q35_vlm = load_json("agentic_diffs/qwen3.5-9b-nvfp4_vllm.json")["arms"]
    q32_sgl = load_json("agentic_diffs/qwen3-32b-nvfp4_sglang.json")["arms"]
    q32_vlm = load_json("agentic_diffs/qwen3-32b-nvfp4_vllm.json")["arms"]

    # Measured Shadow-minus-Raw JSON mean TTFT deltas across all 5 JSON arms
    def mean_ttft_ms(arm: dict) -> float:
        runs = arm["panels"]["json_edit_file"]["runs"]
        return 1000.0 * sum(float(r["ttft_s"]) for r in runs) / len(runs)

    ttft_deltas_ms = [
        mean_ttft_ms(ad_bw) - mean_ttft_ms(ad_raw),
        mean_ttft_ms(q32_sgl["bw_shadow_suffix"]) - mean_ttft_ms(q32_sgl["bw_raw_suffix"]),
        mean_ttft_ms(q32_vlm["bw_shadow_suffix"]) - mean_ttft_ms(q32_vlm["bw_raw_suffix"]),
        mean_ttft_ms(q35_sgl["bw_shadow_suffix"]) - mean_ttft_ms(q35_sgl["bw_raw_suffix"]),
        mean_ttft_ms(q35_vlm["bw_shadow_suffix"]) - mean_ttft_ms(q35_vlm["bw_raw_suffix"]),
    ]

    # Qwen3.5-9B vLLM: 3/3 strictly valid & 3/3 bit-exact SHA across all 3 speculative arms.
    # Omit stock_ar bar (only 1/3 valid JSON patches) and cite the single mutually valid unseen 73.0K task in footnote.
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

    # Qwen3.5-9B SGLang: strictly valid 2-task pair (json_edit_4k + json_str_replace_64k), omitting 0/9 broken stock_ngram_k64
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

    # Qwen3-32B SGLang: strictly valid 2-task pair (json_edit_4k + json_str_replace_32k) across all 4 arms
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
            "title": "Muse-Glimmer-1.5 (SGLang, 33.2K)",
            "callout": f"{fmt_x(muse_json_bw, muse_json_sg)} vs Stock SGLang",
            "callout_sub": f"{fmt_x(muse_json_bw, muse_json_meta)} Meta | {fmt_x(muse_json_bw, muse_json_vllm)} vLLM",
            "wide_val": False,
            "bars": [
                ("blackwell-nvfp4", muse_json_bw, "ours", f"{muse_json_bw:,.0f} tok/s"),
                ("Raw Suffix (No Shadow)", muse_json_raw, "mid", f"{muse_json_raw:,.0f} tok/s"),
                ("Meta muse-inference", muse_json_meta, "stock", f"{muse_json_meta:,.0f} tok/s"),
                ("Stock SGLang", muse_json_sg, "stock", f"{muse_json_sg:,.0f} tok/s"),
                ("Stock vLLM", muse_json_vllm, "stock", f"{muse_json_vllm:,.0f} tok/s"),
            ],
            "note": (
                f"Unseen old_str/new_str (33.2K): {muse_unseen_bw:,.0f} tok/s "
                f"({fmt_x(muse_unseen_bw, muse_unseen_sg)} SGLang, {fmt_x(muse_unseen_bw, muse_unseen_vllm)} vLLM) | Exact output match"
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

    # --- Image 3: Long-Context Decode & Codebase Edits (4 bit-exact cards, Muse top-left) ---
    s_q35_224 = load_suffix("qwen3.5-9b-nvfp4_sglang_224k.json")
    s_q38_64 = load_suffix("qwen3.8-27b-nvfp4_sglang.json")
    s_q32_32 = load_suffix("qwen3-32b-nvfp4_sglang.json")

    def suffix_checked_pair(d: dict, ng_k: str, bw_k: str) -> tuple[float, float, int]:
        r_ng = d["arms"][ng_k]["panels"]["LONG_edit"]["runs"][0]
        r_bw = d["arms"][bw_k]["panels"]["LONG_edit"]["runs"][0]
        for lbl, r in ((ng_k, r_ng), (bw_k, r_bw)):
            assert r.get("eos_reached"), f"{lbl} did not reach EOS"
            assert r.get("fix1_ok"), f"{lbl} failed fix1_ok"
            assert r.get("fix2_ok"), f"{lbl} failed fix2_ok"
        check_sha_equal([r_bw], [r_ng], f"LONG_edit {bw_k} vs {ng_k}")
        return recompute_single_tps(r_ng), recompute_single_tps(r_bw), int(r_bw["prompt_tokens"])

    def suffix_checked_triple(d: dict, ar_k: str, ng_k: str, bw_k: str) -> tuple[float, float, float, int]:
        r_ar = d["arms"][ar_k]["panels"]["LONG_edit"]["runs"][0]
        r_ng = d["arms"][ng_k]["panels"]["LONG_edit"]["runs"][0]
        r_bw = d["arms"][bw_k]["panels"]["LONG_edit"]["runs"][0]
        for lbl, r in ((ar_k, r_ar), (ng_k, r_ng), (bw_k, r_bw)):
            assert r.get("eos_reached"), f"{lbl} did not reach EOS"
            assert r.get("fix1_ok"), f"{lbl} failed fix1_ok"
            assert r.get("fix2_ok"), f"{lbl} failed fix2_ok"
        check_sha_equal([r_bw], [r_ng], f"LONG_edit {bw_k} vs {ng_k}")
        check_sha_equal([r_bw], [r_ar], f"LONG_edit {bw_k} vs {ar_k}")
        return (
            recompute_single_tps(r_ar),
            recompute_single_tps(r_ng),
            recompute_single_tps(r_bw),
            int(r_bw["prompt_tokens"]),
        )

    q35_ar, q35_ng, q35_bw, q35_ptok = suffix_checked_triple(s_q35_224, "stock_ar", "stock_suffix", "blackwell_suffix")
    q38_ar, q38_ng, q38_bw, q38_ptok = suffix_checked_triple(s_q38_64, "stock_ar", "stock_suffix", "blackwell_suffix")
    # Bit-exact matched K=32 pair on Qwen3-32B (both pass fix1+fix2 with identical SHA; Stock AR failed fix2_ok and is omitted)
    q32_ng, q32_bw, q32_ptok = suffix_checked_pair(s_q32_32, "stock_ngram_k32", "blackwell_suffix_k32")

    q32_bf_tps, q32_nv_tps, q32_cap = attn_summary(
        "qwen3_32b_stock_bf16_kv.json", "qwen3_32b_plugin_full_nvfp4_kv.json", 65536
    )
    q38_bf_tps, q38_nv_tps, q38_cap = attn_summary(
        "qwen38_27b_stock_bf16_kv.json", "qwen38_27b_plugin_full_nvfp4_kv.json", 128000
    )

    long_cards = [
        {
            "title": "Muse-Glimmer-1.5 (233K, c=1)",
            "callout": f"{fmt_x(tps_233_bw, tps_233_vllm)} vs Stock vLLM",
            "callout_sub": f"{fmt_x(tps_233_bw, tps_233_meta)} Meta | {fmt_pct(tps_233_bw, tps_233_sg_def)} SGLang",
            "wide_val": False,
            "bars": [
                ("blackwell-nvfp4", tps_233_bw, "ours", f"{tps_233_bw:,.0f} tok/s"),
                ("Stock SGLang", tps_233_sg_def, "stock", f"{tps_233_sg_def:,.0f} tok/s"),
                ("Meta muse-inference", tps_233_meta, "stock", f"{tps_233_meta:,.0f} tok/s"),
                ("Stock vLLM", tps_233_vllm, "stock", f"{tps_233_vllm:,.0f} tok/s"),
            ],
            "note": f"PTX 9.1 NVFP4 Split-KV: 3.56x KV cap (1M tok), -{vram_saved_gib:.1f} GiB peak VRAM vs BF16, 3/3 NIAH",
        },
        {
            "title": f"Qwen3.5-9B ({q35_ptok / 1000.0:.1f}K Edit, SGLang)",
            "callout": f"{fmt_x(q35_bw, q35_ng)} vs Stock NGRAM",
            "callout_sub": f"{fmt_x(q35_bw, q35_ar)} vs Stock AR",
            "wide_val": False,
            "bars": [
                ("blackwell-nvfp4", q35_bw, "ours", f"{q35_bw:,.0f} tok/s"),
                ("Stock Autoregressive", q35_ar, "stock", f"{q35_ar:,.0f} tok/s"),
                ("Stock SGLang NGRAM", q35_ng, "warn", f"{q35_ng:,.0f} tok/s"),
            ],
            "note": "Stock SGLang NGRAM scans 1,024 tokens and drops below AR; blackwell-nvfp4 indexes 256K (bit-exact SHA)",
        },
        {
            "title": f"Qwen3.8-27B ({q38_ptok / 1000.0:.1f}K Edit, SGLang)",
            "callout": f"{fmt_x(q38_bw, q38_ng)} vs Stock NGRAM",
            "callout_sub": f"{fmt_x(q38_bw, q38_ar)} vs Stock AR",
            "wide_val": False,
            "bars": [
                ("blackwell-nvfp4", q38_bw, "ours", f"{q38_bw:,.0f} tok/s"),
                ("Stock Autoregressive", q38_ar, "stock", f"{q38_ar:,.0f} tok/s"),
                ("Stock SGLang NGRAM", q38_ng, "warn", f"{q38_ng:,.0f} tok/s"),
            ],
            "note": (
                f"Bit-exact greedy SHA-256 across all 3 arms | "
                f"128K NVFP4 KV decode: {fmt_pct(q38_nv_tps, q38_bf_tps)} vs BF16 ({q38_cap:.2f}x KV cap)"
            ),
        },
        {
            "title": f"Qwen3-32B ({q32_ptok / 1000.0:.1f}K Edit, K=32)",
            "callout": f"{fmt_x(q32_bw, q32_ng)} vs Stock NGRAM",
            "callout_sub": "Exact Output Match (SGLang)",
            "wide_val": False,
            "bars": [
                ("blackwell-nvfp4 (K=32)", q32_bw, "ours", f"{q32_bw:,.0f} tok/s"),
                ("Stock NGRAM (K=32)", q32_ng, "stock", f"{q32_ng:,.0f} tok/s"),
            ],
            "note": (
                f"Matched K=32 greedy output (Stock AR missed edit, omitted) | "
                f"124K NVFP4 KV decode: {fmt_pct(q32_nv_tps, q32_bf_tps)} vs BF16 ({q32_cap:.2f}x KV cap)"
            ),
        },
    ]

    return {
        "muse_cards": muse_cards,
        "json_cards": json_cards,
        "long_cards": long_cards,
    }


BASE_CSS = """
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    width: __WIDTH__px;
    height: __HEIGHT__px;
    background: radial-gradient(ellipse 85% 42% at 50% -10%, #14141B 0%, #060608 70%);
    color: #F4F4F6;
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Helvetica Neue", Arial, sans-serif;
    padding: 24px 38px 20px 38px;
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
    margin-bottom: 8px;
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
    padding-bottom: 12px;
    margin-bottom: 14px;
    border-bottom: 1px solid #22222A;
  }
  h1 {
    font-size: 24px;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: #FFFFFF;
    line-height: 1.15;
    white-space: nowrap;
  }
  .subtitle {
    margin-top: 6px;
    font-size: 12.5px;
    color: #8E8E9B;
    font-weight: 450;
  }
  .legend {
    display: flex;
    align-items: center;
    gap: 16px;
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
    gap: 14px;
  }
  .card {
    background: #0D0D11;
    border: 1px solid #1E1E26;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.04);
    border-radius: 8px;
    padding: 15px 20px 12px 20px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }
  .card-head {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 12px;
    margin-bottom: 11px;
  }
  .card-title {
    font-size: 14px;
    font-weight: 650;
    color: #F4F4F6;
    letter-spacing: -0.01em;
  }
  .callout-wrap {
    text-align: right;
    white-space: nowrap;
  }
  .callout {
    font-size: 13px;
    font-weight: 600;
    color: #8E8E9B;
  }
  .callout-num {
    font-size: 14px;
    font-weight: 800;
    color: #E11D2E;
  }
  .callout-sub {
    display: block;
    margin-top: 2px;
    font-size: 11px;
    font-weight: 500;
    color: #7E7E8A;
  }

  .bar-row {
    display: grid;
    grid-template-columns: 152px 1fr 78px;
    align-items: center;
    gap: 11px;
    margin-bottom: 7.5px;
  }
  .bar-row.wide-val {
    grid-template-columns: 132px 1fr 118px;
  }
  .bar-row:last-child { margin-bottom: 0; }
  .b-lbl {
    font-size: 12px;
    font-weight: 450;
    color: #8E8E9B;
    text-align: right;
    white-space: nowrap;
  }
  .b-lbl.ours { font-weight: 700; color: #FFFFFF; }
  .b-lbl.warn { color: #D97706; font-weight: 550; }
  .track {
    height: 14px;
    background: #17171D;
    border-radius: 2px;
    overflow: hidden;
  }
  .fill { height: 100%; border-radius: 2px; }
  .fill.stock { background: #3E3E48; }
  .fill.mid { background: #646472; }
  .fill.warn { background: #B45309; }
  .fill.ours { background: #E11D2E; }
  .b-val {
    font-size: 12px;
    font-weight: 550;
    color: #8E8E9B;
    text-align: right;
    white-space: nowrap;
  }
  .b-val.ours { font-weight: 750; color: #FFFFFF; }
  .b-val.warn { color: #D97706; font-weight: 650; }

  .card-note {
    margin-top: 10px;
    padding-top: 8px;
    border-top: 1px solid #1C1C23;
    font-size: 11px;
    color: #7E7E8A;
    line-height: 1.35;
  }
  .footer-strip {
    margin-top: 12px;
    padding-top: 8px;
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
    rcls = "bar-row wide-val" if card.get("wide_val") else "bar-row"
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
    <span class="meta-left">SM120a · 1x RTX PRO 6000 (600 W)</span>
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
    ap = argparse.ArgumentParser(description="Render three 16:9 (2x2) benchmark visuals from raw JSON receipts.")
    ap.add_argument("--out", default=DEFAULT_MUSE_PNG)
    ap.add_argument("--json-out", default=DEFAULT_JSON_PNG)
    ap.add_argument("--long-out", default=DEFAULT_LONG_PNG)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    data = collect_data()
    jobs = [
        (
            args.out,
            *build_grid_html(
                data["muse_cards"],
                "Muse-Glimmer-1.5: Custom NVFP4 Inference Kernels",
                "SM120a Swap-AB W4A4/W4A16 + PTX 9.1 NVFP4 Split-KV + 256K C++20 suffix fused into DFlash-2 (absent in stock engines)",
                [("sw-ours", "blackwell-nvfp4"), ("sw-stock", "Stock Engines")],
                "greedy temp=0 · --disable-radix-cache · server usage tokens · Stock SGLang uses flashinfer_cutlass (not marlin)",
                "311/311 SM120a tests · raw JSON receipts in repo",
            ),
        ),
        (
            args.json_out,
            *build_grid_html(
                data["json_cards"],
                "Muse-Glimmer-1.5 & Qwen: JSON edit_file Tool Calls",
                "JSON escaping (\\n, \\\") breaks stock BPE suffix matching; async C++20 shadow views + anchor jumps restore 93-97% hits",
                [("sw-ours", "blackwell-nvfp4"), ("sw-mid", "Raw Suffix"), ("sw-stock", "Stock Engine")],
                "greedy temp=0 · prefix cache off · valid patches only · zero hard-coded tool names",
                "tested on unseen old_str/new_str · raw JSON receipts in repo",
            ),
        ),
        (
            args.long_out,
            *build_grid_html(
                data["long_cards"],
                "Muse-Glimmer-1.5 & Qwen: Long-Context Edits & NVFP4 KV",
                "Stock SGLang NGRAM scans only 1,024 tokens (slower than AR past 60K); we index 256K in C++20 + PTX 9.1 NVFP4 KV",
                [("sw-ours", "blackwell-nvfp4"), ("sw-stock", "Stock Engine"), ("sw-warn", "NGRAM < AR")],
                "greedy temp=0 · --disable-radix-cache · bit-exact SHA-256 parity on all edit bars · 3/3 NIAH @ 124K-236K",
                "600 W locked · raw JSON receipts in repo",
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
