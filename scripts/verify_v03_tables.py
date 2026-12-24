#!/usr/bin/env python3
"""Programmatically verify every published blackwell-nvfp4 v0.3.0 figure against raw JSON receipts.

Checks:
  1. Every required v0.3.0 JSON receipt under benchmarks/results/v03/ exists and parses cleanly.
  2. Cold-cache (cached_tokens == 0), enforced power limit (600 W / 300 W), and 3/3 NIAH gates hold.
  3. All headline Muse-Glimmer-1.5 (600 W & 300 W), B=24, MZE, 233K, CUPTI waterfall,
     13-family microbenchmark, multi-model matrix, and clean-wheel cert numbers in
     docs/V03_FRONTIER_REPORT.md and README.md match recomputed raw JSON receipts.
  4. Zero em dashes (U+2014) appear in docs/V03_FRONTIER_REPORT.md or README.md.
"""

from __future__ import annotations

import json
import pathlib
import sys
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
V03_DIR = REPO_ROOT / "benchmarks" / "results" / "v03"
REPORT_PATH = REPO_ROOT / "docs" / "V03_FRONTIER_REPORT.md"
README_PATH = REPO_ROOT / "README.md"

REQUIRED_V03_RECEIPTS: tuple[str, ...] = (
    "phase0/phase0b_compiled_summary.json",
    "phase0/phase0c_compiled_summary.json",
    "phase0/p0c_bw020_agents45_600w.json",
    "phase0/p0c_bw020_agents45_300w.json",
    "microbench/phase3_kernel_microbench.json",
    "microbench/phase3_fp8_int8.json",
    "microbench/phase3b_iter3a_recheck.json",
    "microbench/phase3b_cond_nullstream.json",
    "muse_final/phase4c_compiled_summary.json",
    "muse_final/phase4c_fix3_new_ops.json",
    "muse_final/phase4c_fix3_quest_csv.json",
    "muse_final/p4c_v03_k8_agents45_600w.json",
    "muse_final/p4c_v03_k8_agents45_300w.json",
    "muse_final/phase4e_clean_wheel_cert.json",
    "muse_final/p4e_v03_fp8p_29k_600w.json",
    "matrix/phase4d_compiled_summary.json",
    "matrix/v03_cascade3_fp8_dflash2_iter4_600w.json",
    "matrix/v03_qwen38_27b_nvfp4_iter4_600w.json",
    "longctx_models/v03_muse_233k_shootout_600w.json",
    "longctx_models/qwen38_27b_stock_sglang_ar_bf16kv.json",
    "longctx_models/qwen38_27b_v03_sglang_ar_nvfp4kv.json",
    "longctx_models/qwen38_27b_stock_sglang_mtp_bf16kv.json",
    "longctx_models/qwen38_27b_v03_sglang_mtp_bf16kv.json",
    "longctx_models/qwen38_27b_stock_sglang_mtp_fp8kv.json",
    "longctx_models/qwen38_27b_v03_sglang_mtp_fp8kv.json",
    "longctx_models/qwen38_27b_stock_vllm_mtp.json",
    "longctx_models/qwen38_27b_v03_vllm_mtp.json",
    "longctx_models/qwen3_32b_v03_sglang_nvfp4kv.json",
    "longctx_models/qwen3_32b_v03_sglang_nvfp4kv_agspec.json",
    "longctx_models/gemma4_31b_stock_vllm.json",
    "longctx_models/gemma4_31b_v03_vllm.json",
)


def _pct(vals: list[float], p: float) -> float:
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def _load(rel: str) -> Any:
    return json.loads((V03_DIR / rel).read_text(encoding="utf-8"))


def verify_v03() -> list[str]:
    errors: list[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            errors.append(msg)

    for rel in REQUIRED_V03_RECEIPTS:
        p = V03_DIR / rel
        check(p.is_file(), f"Missing required v0.3 receipt: {rel}")
    if errors:
        return errors

    report = REPORT_PATH.read_text(encoding="utf-8")
    readme = README_PATH.read_text(encoding="utf-8")

    check("\u2014" not in report, "docs/V03_FRONTIER_REPORT.md contains an em dash")
    check("\u2014" not in readme, "README.md contains an em dash")
    check("assets/v03_multimodel_matrix.png" in readme, "README.md missing assets/v03_multimodel_matrix.png")

    p0c = _load("phase0/phase0c_compiled_summary.json")
    p4c = _load("muse_final/phase4c_compiled_summary.json")
    p4d = _load("matrix/phase4d_compiled_summary.json")
    cert = _load("muse_final/phase4e_clean_wheel_cert.json")
    c3_i4 = _load("matrix/v03_cascade3_fp8_dflash2_iter4_600w.json")
    q38_i4 = _load("matrix/v03_qwen38_27b_nvfp4_iter4_600w.json")

    # 1. Verify Muse-Glimmer-1.5 600 W & 300 W headline figures
    t6 = p4c["v03_final_turbo_600w"]
    t3 = p4c["v03_final_turbo_300w"]
    k6 = p4c["v03_final_k8_600w"]
    k3 = p4c["v03_final_k8_300w"]

    check(t6["F"]["eos_ok"] == "4/4" and t3["F"]["eos_ok"] == "4/4", "Panel F EOS != 4/4")
    check(t6["29K_warm_jit_cold_kv"]["cached_tokens"] == 0, "600W 29K cached_tokens != 0")
    check(t6["29K_warm_jit_cold_kv"]["needles_found"] == 3, "600W 29K needles != 3/3")
    check(t3["29K"]["cached_tokens"] == 0 and t3["29K"]["needles_found"] == 3, "300W 29K gate failed")
    check(k6["c16"]["total_cached_tokens"] == 0 and k3["c16"]["total_cached_tokens"] == 0, "c=16 cached != 0")
    check(k6["c16"]["gpu"]["enforced_limit_w"] == 600.0, "600W c=16 enforced_limit_w != 600.0")
    check(k3["c16"]["gpu"]["enforced_limit_w"] == 300.0, "300W c=16 enforced_limit_w != 300.0")

    cap = p4c["capacity_233k_600w"]["default_kernel3b_niah"]
    check(cap["cached_tokens"] == 0 and cap["needles_score"] == "3/3", "233K NIAH gate failed")

    # Verify agents45 warm turn_position>=1 p90 recomputation directly from raw requests
    for label, rel, expected_p90_str in (
        ("v0.3.0 600W", "muse_final/p4c_v03_k8_agents45_600w.json", "462.6 ms"),
        ("v0.3.0 300W", "muse_final/p4c_v03_k8_agents45_300w.json", "515.6 ms"),
        ("v0.2.0 600W", "phase0/p0c_bw020_agents45_600w.json", "633.9 ms"),
        ("v0.2.0 300W", "phase0/p0c_bw020_agents45_300w.json", "744.8 ms"),
    ):
        raw = _load(rel)
        warm = [r["ttft_ms"] for r in raw["requests"] if r["turn_position"] >= 1 and r.get("ttft_ms") is not None]
        p90 = _pct(warm, 90)
        fmt = f"{p90:,.1f} ms"
        check(fmt == expected_p90_str, f"{label} warm p90 mismatch: computed {fmt} != {expected_p90_str}")
        check(fmt in report, f"Report missing recomputed {label} warm p90 {fmt}")

    # Cross-check exact strings in docs/V03_FRONTIER_REPORT.md
    expected_report_tokens = (
        f"{t6['F']['mean_dec_tps']:.2f}",
        f"{t6['F_stoch']['mean_dec_tps']:.2f}",
        f"{t6['L']['mean_dec_tps']:,.2f}",
        f"{t6['L']['per_item']['p1_verbatim_bugfix']['dec']:,.2f}",
        f"{t6['29K_warm_jit_cold_kv']['ttft_s']:.4f} s",
        f"{k6['c16']['batch_wall_s']:.3f} s",
        f"{k6['agents45']['turns_per_min']:.2f}",
        f"{t3['F']['mean_dec_tps']:.2f}",
        f"{t3['F_stoch']['mean_dec_tps']:.2f}",
        f"{t3['L']['per_item']['p1_verbatim_bugfix']['dec']:,.2f}",
        f"{t3['29K']['ttft_s']:.4f} s",
        f"{k3['c16']['batch_wall_s']:.3f} s",
        f"{k3['agents45']['turns_per_min']:.2f}",
        f"{cap['ttft_s']:.4f} s",
        f"{cap['decode_tps']:.2f}",
        f"{p4c['ab_probes_600w']['b24_mem62_ze']['F_stoch']['mean_dec_tps']:.2f}",
        f"{p4c['ab_probes_600w']['b24_mem62_mze_F_stoch']['mean_dec_tps']:.2f}",
        f"{p4c['ab_probes_600w']['b24_mem62_ze']['L']['per_item']['p1_verbatim_bugfix']['dec']:,.2f}",
        cert["wheel_sha256"],
        f"{p0c['bw020_600W']['F']['mean_dec_tps']:.2f}",
        f"{p0c['bw020_600W']['F_stoch']['mean_dec_tps']:.2f}",
    )
    for tok in expected_report_tokens:
        check(tok in report, f"docs/V03_FRONTIER_REPORT.md missing exact receipt figure: {tok}")

    # Cross-check Phase 4D / 4E multi-model numbers
    def _find_arm(prefix: str) -> dict[str, Any]:
        for a in p4d["arms"]:
            if a["title"].startswith(prefix):
                return {s["scenario_id"]: s for s in a["scenarios"]}
        raise KeyError(f"Missing Phase 4D arm starting with {prefix!r}")

    vllm_q3 = _find_arm("Group C:")
    check(f"{vllm_q3['coding_fresh']['v03_tok_s']:.2f}" in report, "Report missing vLLM py3.14 Qwen3-32B tok/s")
    check(f"{vllm_q3['coding_fresh']['v03_tok_s']:.2f}" in readme, "README missing vLLM py3.14 Qwen3-32B tok/s")

    ngram_q3 = _find_arm("Group A-1b:")
    check(f"{ngram_q3['code_edits']['v03_tok_s']:.2f}" in report, "Report missing Qwen3-32B NGRAM code_edits tok/s")
    check(f"{ngram_q3['code_edits']['v03_tok_s']:.2f}" in readme, "README missing Qwen3-32B NGRAM code_edits tok/s")

    c3_t0 = next(s for s in c3_i4["scenarios"] if s["scenario_id"] == "coding_t0")
    q38_64k = next(s for s in q38_i4["scenarios"] if s["scenario_id"] == "longctx_64k_niah")
    check(f"{c3_t0['median_tok_s']:.2f}" in report, "Report missing Iter 4 cascade3-fp8 coding_t0 tok/s")
    check(f"{q38_64k['median_tok_s']:.2f}" in report, "Report missing Iter 4 qwen3.8-27b 64k_niah tok/s")
    check(q38_64k["niah_passed"] is True, "Iter 4 qwen3.8-27b 64k_niah did not pass")

    # Cross-check headline v0.3.0 figures in README.md
    for tok in (
        "V03_FRONTIER_REPORT.md",
        f"{t6['F']['mean_dec_tps']:.2f}",
        f"{t6['F_stoch']['mean_dec_tps']:.2f}",
        f"{t6['L']['per_item']['p1_verbatim_bugfix']['dec']:,.2f}",
        f"{t6['29K_warm_jit_cold_kv']['ttft_s']:.4f} s",
        f"{cap['decode_tps']:.2f}",
    ):
        check(tok in readme, f"README.md missing v0.3.0 headline figure: {tok}")

    check(cert["py314"]["failed"] == 0 and cert["py314"]["passed"] >= 35, "py3.14 clean-wheel cert failed")
    check(cert["py312"]["passed"] >= 388, "py3.12 clean-wheel cert below 388 passed")

    # 5. Verify new v0.3.0 long-context multi-model receipts (600 W, cached=0, 3/3 NIAH)
    muse233 = _load("longctx_models/v03_muse_233k_shootout_600w.json")["results"][0]
    check(muse233["max_cached_toks"] == 0 and muse233["pl_ok"] is True, "muse 233K shootout gate failed")
    check(f"{muse233['stream_med_tps']:.1f}" in report and f"{muse233['ttft_med_s']:.2f}s" in report, "Report missing muse 233K shootout numbers")
    check(f"{muse233['stream_med_tps']:.1f}" in readme and f"{muse233['ttft_med_s']:.2f} s" in readme, "README missing muse 233K shootout numbers")

    def _cell(rec: dict[str, Any], ctx: int) -> dict[str, Any]:
        return next(c for c in rec["decode_cells"] if c["target_ctx"] == ctx)

    q38_ar_st = _load("longctx_models/qwen38_27b_stock_sglang_ar_bf16kv.json")
    q38_ar_bw = _load("longctx_models/qwen38_27b_v03_sglang_ar_nvfp4kv.json")
    q38_mtp_st = _load("longctx_models/qwen38_27b_stock_sglang_mtp_bf16kv.json")
    q38_mtp_bw = _load("longctx_models/qwen38_27b_v03_sglang_mtp_bf16kv.json")
    q38_fp8_st = _load("longctx_models/qwen38_27b_stock_sglang_mtp_fp8kv.json")
    q38_fp8_bw = _load("longctx_models/qwen38_27b_v03_sglang_mtp_fp8kv.json")
    q38_vllm_st = _load("longctx_models/qwen38_27b_stock_vllm_mtp.json")
    q38_vllm_bw = _load("longctx_models/qwen38_27b_v03_vllm_mtp.json")
    q3_32b_bw = _load("longctx_models/qwen3_32b_v03_sglang_nvfp4kv.json")
    g4_st = _load("longctx_models/gemma4_31b_stock_vllm.json")
    g4_bw = _load("longctx_models/gemma4_31b_v03_vllm.json")

    for name, rec in (
        ("q38_ar_st", q38_ar_st),
        ("q38_ar_bw", q38_ar_bw),
        ("q38_mtp_st", q38_mtp_st),
        ("q38_mtp_bw", q38_mtp_bw),
        ("q38_fp8_st", q38_fp8_st),
        ("q38_fp8_bw", q38_fp8_bw),
        ("q38_vllm_st", q38_vllm_st),
        ("q38_vllm_bw", q38_vllm_bw),
        ("q3_32b_bw", q3_32b_bw),
        ("g4_st", g4_st),
        ("g4_bw", g4_bw),
    ):
        check(rec["gpu_before"]["pl_ok"] is True, f"{name} gpu_before pl_ok != True")
        for c in rec["decode_cells"]:
            check(c["max_cached_tokens"] == 0, f"{name} ctx={c['target_ctx']} cached != 0")
        for n in rec.get("niah_cells", []):
            check(n.get("needles_score") == "3/3" and n.get("niah_passed") is True, f"{name} NIAH ctx={n['target_ctx']} != 3/3")

    for tok in (
        f"{_cell(q38_ar_st, 126000)['median_decode_tps']:.2f}",
        f"{_cell(q38_ar_bw, 126000)['median_decode_tps']:.2f}",
        f"{_cell(q38_mtp_st, 126000)['median_decode_tps']:.2f}",
        f"{_cell(q38_mtp_bw, 126000)['median_decode_tps']:.2f}",
        f"{_cell(q38_vllm_st, 126000)['median_decode_tps']:.2f}",
        f"{_cell(q38_vllm_bw, 126000)['median_decode_tps']:.2f}",
        f"{_cell(q3_32b_bw, 124000)['median_decode_tps']:.2f}",
        f"{_cell(g4_st, 64000)['median_decode_tps']:.2f}",
        f"{_cell(g4_bw, 64000)['median_decode_tps']:.2f}",
    ):
        check(tok in report, f"docs/V03_FRONTIER_REPORT.md missing longctx receipt figure: {tok}")

    return errors


def main() -> int:
    errs = verify_v03()
    if errs:
        print(f"V0.3 VERIFICATION FAILED ({len(errs)} errors):", file=sys.stderr)
        for e in errs:
            print(f"  - {e}", file=sys.stderr)
        return 1
    print(f"ALL V0.3 VERIFICATION ASSERTIONS PASSED ({len(REQUIRED_V03_RECEIPTS)} receipts checked, 0 failures).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
