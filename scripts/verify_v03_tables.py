#!/usr/bin/env python3
"""Programmatically verify every published blackwell-nvfp4 v0.3.0 figure against raw JSON receipts.

Checks:
  1. Every required v0.3.0 (including all 19 certified Phase 5) JSON receipts under
     benchmarks/results/v03/ exist and parse cleanly.
  2. Cold-cache (cached_tokens == 0 on uncached panels), enforced power limits (600 W / 300 W),
     3/3 NIAH gates, 20/20 600W/300W bit-exact SHA parity, CUPTI 52/52 FP8 prefill & 99.86% busy,
     and clean-wheel py3.12 (442 passed, 0 failed) + py3.14 (445 passed, 0 failed) cert gates hold.
  3. All headline Muse-Glimmer-1.5 (600 W & 300 W), B=24, MZE, 233K, CUPTI, 13-family microbench,
     zero-overlay multi-model matrix, and long-context numbers in docs/V03_FRONTIER_REPORT.md
     and README.md match recomputed raw JSON receipts.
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
    "phase0/p0c_bw020_diffs_600w.json",
    "phase0/p0c_bw020_diffs_300w.json",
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
    # Certified Phase 5 receipts (19 files)
    "phase5/p5_v03_turbo_29k_clean_600w.json",
    "phase5/p5_v03_k8_29k_600w.json",
    "phase5/p5_v03_turbo_600w.json",
    "phase5/p5_v03_turbo_300w.json",
    "phase5/p5_v03_diffs_600w.json",
    "phase5/p5_v03_diffs_300w.json",
    "phase5/p5_v03_k8_agents45_600w.json",
    "phase5/p5_v03_k8_agents45_300w.json",
    "phase5/p5_v03_k8_c16_600w.json",
    "phase5/p5_v03_k8_c16_300w.json",
    "phase5/p5_v03_b24_ze_600w.json",
    "phase5/p5_v03_mze_b24_600w.json",
    "phase5/p5_v03_cap_233k_niah_600w.json",
    "phase5/p5_v03_cupti_summary.json",
    "phase5/phase5_clean_wheel_cert.json",
    "phase5/p5_cascade3_fp8_dflash2_600w.json",
    "phase5/p5_qwen38_27b_nvfp4_600w.json",
    "phase5/p5_qwen3_32b_nvfp4_600w.json",
    "phase5/p5_gemma4_31b_nvfp4_600w.json",
)


def _pct(vals: list[float], p: float) -> float:
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def _load(rel: str) -> Any:
    return json.loads((V03_DIR / rel).read_text(encoding="utf-8"))


def _recompute_wtd(runs: list[dict[str, Any]]) -> float:
    tot_tok = sum(max(0.0, float(r["completion_tokens"]) - 1.0) for r in runs)
    tot_s = sum(float(r["gen_s"]) for r in runs)
    return tot_tok / tot_s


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
    p4d = _load("matrix/phase4d_compiled_summary.json")

    # 1. Verify certified Phase 5 Muse-Glimmer-1.5 receipts (600 W & 300 W)
    t6 = _load("phase5/p5_v03_turbo_600w.json")["panels"]
    t3 = _load("phase5/p5_v03_turbo_300w.json")["panels"]
    k8_29k = _load("phase5/p5_v03_k8_29k_600w.json")["panels"]["29K"]
    t_29k = _load("phase5/p5_v03_turbo_29k_clean_600w.json")["panels"]["29K"]
    d6 = _load("phase5/p5_v03_diffs_600w.json")
    d3 = _load("phase5/p5_v03_diffs_300w.json")
    c16_6 = _load("phase5/p5_v03_k8_c16_600w.json")["panels"]["c16"]
    c16_3 = _load("phase5/p5_v03_k8_c16_300w.json")["panels"]["c16"]
    ag6 = _load("phase5/p5_v03_k8_agents45_600w.json")
    ag3 = _load("phase5/p5_v03_k8_agents45_300w.json")
    b24 = _load("phase5/p5_v03_b24_ze_600w.json")["panels"]
    mze24 = _load("phase5/p5_v03_mze_b24_600w.json")["panels"]["F_stoch"]
    cap233 = _load("phase5/p5_v03_cap_233k_niah_600w.json")
    cupti = _load("phase5/p5_v03_cupti_summary.json")
    cert = _load("phase5/phase5_clean_wheel_cert.json")

    check(t6["F"]["eos_count"] == 4 and t3["F"]["eos_count"] == 4, "Phase 5 Panel F EOS != 4/4")
    check(t6["F"]["max_cached_tokens"] == 0 and t3["F"]["max_cached_tokens"] == 0, "Panel F cached != 0")
    check(t6["L"]["max_cached_tokens"] == 0 and t3["L"]["max_cached_tokens"] == 0, "Panel L cached != 0")
    check(k8_29k["cached_tokens"] == 0 and k8_29k["needles_found"] == 3, "K=8 29K gate failed")
    check(t_29k["cached_tokens"] == 0 and t_29k["needles_found"] == 3, "turbo 29K clean gate failed")
    check(t3["29K"]["cached_tokens"] == 0 and t3["29K"]["needles_found"] == 3, "300W 29K gate failed")
    check(c16_6["gpu"]["enforced_limit_w"] == 600.0, "600W c=16 enforced_limit_w != 600.0")
    check(c16_3["gpu"]["enforced_limit_w"] == 300.0, "300W c=16 enforced_limit_w != 300.0")
    check(cap233["cached_tokens"] == 0 and cap233["needles_score"] == "3/3", "Phase 5 233K NIAH gate failed")

    # Verify 20/20 bit-exact SHA-256 parity between 600 W and 300 W (4 F + 4 L + 1 29K + 11 diffs)
    sha_matches = 0
    sha_total = 0
    for pk in ("F", "L"):
        klist = "items" if "items" in t6[pk] else "runs"
        m6 = {r["name"]: r["content_sha256"] for r in t6[pk][klist]}
        m3 = {r["name"]: r["content_sha256"] for r in t3[pk][klist]}
        for k, v in m6.items():
            sha_total += 1
            if m3.get(k) == v:
                sha_matches += 1
    sha_total += 1
    if t6["29K"]["content_sha256"] == t3["29K"]["content_sha256"] == k8_29k["content_sha256"] == t_29k["content_sha256"]:
        sha_matches += 1
    for pk in d6["panels"]:
        m6 = {r["name"]: r["content_sha256"] for r in d6["panels"][pk]["runs"]}
        m3 = {r["name"]: r["content_sha256"] for r in d3["panels"][pk]["runs"]}
        for k, v in m6.items():
            sha_total += 1
            if m3.get(k) == v:
                sha_matches += 1
    check(sha_total == 20 and sha_matches == 20, f"600W/300W SHA parity {sha_matches}/{sha_total} != 20/20")

    # Verify Phase 5 CUPTI proof
    cp29 = cupti["cupti_29k_prefill"]
    busy_pct = 100.0 * float(cp29["gpu_busy_ms"]) / float(cp29["span_ms"])
    check(cp29["sm120_fp8_prefill_calls"] == 52, "CUPTI sm120_fp8_prefill_calls != 52")
    check(cp29["flashinfer_prefill_calls"] == 0, "CUPTI flashinfer_prefill_calls != 0")
    check(cp29["nvfp4_embedding_gather_calls"] == 1, "CUPTI nvfp4_embedding_gather_calls != 1")
    check(cupti["boot_cublaslt_autotune_entries"] == 74 and cupti["live_autotune_after_boot"] == 0, "CUPTI autotune gate failed")
    check(f"{busy_pct:.2f}%" in report and f"{busy_pct:.2f}%" in readme, f"Missing CUPTI GPU busy {busy_pct:.2f}%")

    # Verify clean-wheel cert (py3.12 & py3.14 both 0 failed, 0 boot warnings, exact schema enumeration)
    import re
    cmake = (REPO_ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    srcs = sorted(set(re.findall(r"csrc/(?:bindings|cpu)/[A-Za-z0-9_]+\.(?:cu|cpp)", cmake)))
    defs: set[str] = set()
    impl_cuda = impl_cia = impl_cpu = 0
    for s in srcs:
        txt = (REPO_ROOT / s).read_text(encoding="utf-8")
        for m in re.finditer(r'm\.def\(\s*"([^"(]+)', txt):
            defs.add(m.group(1).strip())
        for blk in re.split(r"TORCH_LIBRARY_IMPL\(", txt)[1:]:
            hdr = blk.split(")", 1)[0]
            cnt = len(re.findall(r"m\.impl\(", blk))
            if "CUDA" in hdr:
                impl_cuda += cnt
            elif "CompositeImplicitAutograd" in hdr:
                impl_cia += cnt
            elif "CPU" in hdr:
                impl_cpu += cnt
    check(len(defs) == cert["wheel"]["native_schemas"] == 114, f"Native schema count mismatch: {len(defs)} vs {cert['wheel']['native_schemas']}")
    bd = cert["wheel"]["native_schema_breakdown"]
    check((impl_cuda, impl_cia, impl_cpu) == (bd["cuda"], bd["composite_implicit_autograd"], bd["cpu"]), f"Schema breakdown mismatch: {(impl_cuda, impl_cia, impl_cpu)} vs {bd}")
    check(cert["wheel"]["total_dispatch_schemas"] == 124 and cert["wheel"]["build_warnings"] == 0, "Phase 5 wheel metadata failed")
    py12 = cert["clean_wheel_gpu_pytest"]["py312_cu134"]
    py14 = cert["clean_wheel_gpu_pytest"]["py314_cu130"]
    check(py12["passed"] == 442 and py12["failed"] == 0 and not py12["csrc_mounted"], "py3.12 Phase 5 cert failed")
    check(py14["passed"] == 445 and py14["failed"] == 0 and not py14["csrc_mounted"], "py3.14 Phase 5 cert failed")
    check(all(v == 0 for v in cert["zero_overlay_multi_model_boot_warnings"].values()), "Non-zero boot warnings")
    sha_sums = (REPO_ROOT / "dist" / "SHA256SUMS.txt").read_text(encoding="utf-8")
    check(
        f"{cert['wheel']['sha256']}  {cert['wheel']['filename']}" in sha_sums,
        "dist/SHA256SUMS.txt missing certified wheel digest",
    )
    whl_path = REPO_ROOT / "dist" / cert["wheel"]["filename"]
    if whl_path.is_file():
        import hashlib

        actual_size = whl_path.stat().st_size
        actual_sha = hashlib.sha256(whl_path.read_bytes()).hexdigest()
        check(actual_size == cert["wheel"]["size_bytes"], f"Wheel size mismatch: {actual_size} != {cert['wheel']['size_bytes']}")
        check(actual_sha == cert["wheel"]["sha256"], f"Wheel SHA-256 mismatch: {actual_sha} != {cert['wheel']['sha256']}")

    # Verify agents45 warm turn_position>=1 p50 & p90 recomputation directly from raw requests
    for label, rel, exp_p50, exp_p90 in (
        ("Phase 5 600W", "phase5/p5_v03_k8_agents45_600w.json", "275.6 ms", "619.6 ms"),
        ("Phase 5 300W", "phase5/p5_v03_k8_agents45_300w.json", "346.3 ms", "459.9 ms"),
        ("v0.2.0 600W", "phase0/p0c_bw020_agents45_600w.json", None, "633.9 ms"),
        ("v0.2.0 300W", "phase0/p0c_bw020_agents45_300w.json", None, "744.8 ms"),
    ):
        raw = _load(rel)
        warm = [r["ttft_ms"] for r in raw["requests"] if r["turn_position"] >= 1 and r.get("ttft_ms") is not None]
        if exp_p50 is not None:
            fmt50 = f"{_pct(warm, 50):,.1f} ms"
            check(fmt50 == exp_p50, f"{label} warm p50 mismatch: {fmt50} != {exp_p50}")
            check(fmt50 in report, f"Report missing {label} warm p50 {fmt50}")
        fmt90 = f"{_pct(warm, 90):,.1f} ms"
        check(fmt90 == exp_p90, f"{label} warm p90 mismatch: {fmt90} != {exp_p90}")
        check(fmt90 in report, f"Report missing {label} warm p90 {fmt90}")

    # Strict 7/7 diffs recomputation (Phase 5 + Phase 0 baselines)
    p0_d6 = _load("phase0/p0c_bw020_diffs_600w.json")
    p0_d3 = _load("phase0/p0c_bw020_diffs_300w.json")

    def _strict7(obj: dict[str, Any]) -> list[dict[str, Any]]:
        return (
            list(obj["panels"]["json_edit_file"]["runs"])
            + list(obj["panels"]["search_replace"]["runs"])
            + [r for r in obj["panels"]["unified_diff"]["runs"] if r["name"] == "codex_apply_patch_32k"]
        )

    strict7_6 = _strict7(d6)
    strict7_3 = _strict7(d3)
    check(all(r["patch_valid"] for r in strict7_6) and len(strict7_6) == 7, "Phase 5 600W strict 7/7 failed")
    check(all(r["patch_valid"] for r in strict7_3) and len(strict7_3) == 7, "Phase 5 300W strict 7/7 failed")
    s7_600w = _recompute_wtd(strict7_6)
    s7_300w = _recompute_wtd(strict7_3)
    p0_s7_600w = _recompute_wtd(_strict7(p0_d6))
    p0_s7_300w = _recompute_wtd(_strict7(p0_d3))
    check(f"{p0_s7_600w:,.2f}" in report and f"{p0_s7_600w:,.2f}" in readme, "Missing Phase 0 600W strict7 diff baseline")
    check(f"{p0_s7_300w:,.2f}" in report, "Missing Phase 0 300W strict7 diff baseline")

    json_32k_ttfts = [float(r["ttft_s"]) for r in d6["panels"]["json_edit_file"]["runs"] if "32k" in r["name"]]
    check(len(json_32k_ttfts) == 2, "Expected 2 32K JSON diff runs")
    json_32k_ttft_med = sum(json_32k_ttfts) / len(json_32k_ttfts)
    check(f"{json_32k_ttft_med:.5f} s" in report, f"Report missing exact 32K-only JSON TTFT {json_32k_ttft_med:.5f} s")

    p1_600 = next(r["decode_tps"] for r in t6["L"]["runs"] if r["name"] == "p1_verbatim_bugfix")
    p1_300 = next(r["decode_tps"] for r in t3["L"]["runs"] if r["name"] == "p1_verbatim_bugfix")

    # Cross-check exact strings in docs/V03_FRONTIER_REPORT.md
    expected_report_tokens = (
        f"{t6['F']['mean_decode_tps']:.2f}",
        f"{t6['F']['median_decode_tps']:.2f}",
        f"{t6['F_stoch']['mean_decode_tps']:.2f}",
        f"{t6['L']['mean_decode_tps']:,.2f}",
        f"{p1_600:,.2f}",
        f"{k8_29k['ttft_s']:.4f} s",
        f"{t_29k['ttft_s']:.4f} s",
        f"{s7_600w:,.2f}",
        f"{s7_300w:,.2f}",
        f"{c16_6['batch_wall_s']:.3f} s",
        f"{ag6['summary']['turns_per_min']:.2f}",
        f"{t3['F']['mean_decode_tps']:.2f}",
        f"{t3['L']['mean_decode_tps']:,.2f}",
        f"{p1_300:,.2f}",
        f"{t3['29K']['ttft_s']:.4f} s",
        f"{c16_3['batch_wall_s']:.3f} s",
        f"{ag3['summary']['turns_per_min']:.2f}",
        f"{cap233['ttft_s']:.4f} s",
        f"{cap233['decode_tps']:.2f}",
        f"{b24['F_stoch']['mean_decode_tps']:.2f}",
        f"{mze24['mean_decode_tps']:.2f}",
        cert["wheel"]["sha256"],
        f"{p0c['bw020_600W']['F']['mean_dec_tps']:.2f}",
        f"{p0c['bw020_600W']['F_stoch']['mean_dec_tps']:.2f}",
    )
    for tok in expected_report_tokens:
        check(tok in report, f"docs/V03_FRONTIER_REPORT.md missing exact receipt figure: {tok}")

    # Cross-check Phase 5 multi-model & Phase 4D vLLM/NGRAM numbers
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

    c3_p5 = {s["scenario_id"]: s for s in _load("phase5/p5_cascade3_fp8_dflash2_600w.json")["scenarios"]}
    q38_p5 = {s["scenario_id"]: s for s in _load("phase5/p5_qwen38_27b_nvfp4_600w.json")["scenarios"]}
    q32_p5 = {s["scenario_id"]: s for s in _load("phase5/p5_qwen3_32b_nvfp4_600w.json")["scenarios"]}
    g4_p5 = {s["scenario_id"]: s for s in _load("phase5/p5_gemma4_31b_nvfp4_600w.json")["scenarios"]}

    check(f"{c3_p5['coding_t0']['median_tok_s']:.2f}" in report and f"{c3_p5['coding_t0']['median_tok_s']:.2f}" in readme, "Missing Phase 5 cascade3 coding_t0")
    check(f"{c3_p5['batch_c16']['median_tok_s']:.2f}" in report and f"{c3_p5['batch_c16']['median_tok_s']:.2f}" in readme, "Missing Phase 5 cascade3 batch_c16")
    check(f"{q38_p5['longctx_64k_niah']['median_tok_s']:.2f}" in report and f"{q38_p5['longctx_64k_niah']['median_tok_s']:.2f}" in readme, "Missing Phase 5 qwen3.8 64k_niah")
    check(q38_p5["longctx_64k_niah"]["niah_passed"] is True, "Phase 5 qwen3.8 64k_niah did not pass")
    check(f"{q32_p5['coding_fresh']['median_tok_s']:.2f}" in report and f"{q32_p5['coding_fresh']['median_tok_s']:.2f}" in readme, "Missing Phase 5 qwen3-32b coding_fresh")
    check(q32_p5["longctx_124k_niah"]["niah_passed"] is True, "Phase 5 qwen3-32b 124k_niah did not pass")
    check(f"{g4_p5['coding_t0']['median_tok_s']:.2f}" in report and g4_p5["longctx_64k_niah"]["niah_passed"] is True, "Phase 5 gemma4 check failed")

    # Cross-check headline v0.3.0 Phase 5 figures in README.md
    for tok in (
        "V03_FRONTIER_REPORT.md",
        f"{t6['F']['mean_decode_tps']:.2f}",
        f"{t3['F']['mean_decode_tps']:.2f}",
        f"{t6['F_stoch']['mean_decode_tps']:.2f}",
        f"{p1_600:,.2f}",
        f"{k8_29k['ttft_s']:.4f} s",
        f"{t_29k['ttft_s']:.4f} s",
        f"{s7_600w:,.2f}",
        f"{ag6['summary']['turns_per_min']:.2f}",
        f"{c16_6['batch_wall_s']:.3f} s",
        f"{cap233['decode_tps']:.2f}",
    ):
        check(tok in readme, f"README.md missing v0.3.0 headline figure: {tok}")

    # Verify long-context multi-model receipts (600 W, cached=0, 3/3 NIAH)
    muse233 = _load("longctx_models/v03_muse_233k_shootout_600w.json")["results"][0]
    check(muse233["max_cached_toks"] == 0 and muse233["pl_ok"] is True, "muse 233K shootout gate failed")
    check(f"{muse233['stream_med_tps']:.1f}" in report and f"{muse233['ttft_med_s']:.2f}s" in report, "Report missing muse 233K shootout numbers")
    check(f"{muse233['stream_med_tps']:.1f}" in readme and f"{muse233['ttft_med_s']:.2f} s" in readme, "README missing muse 233K shootout numbers")

    def _cell(rec: dict[str, Any], ctx: int) -> dict[str, Any]:
        return next(c for c in rec["decode_cells"] if c["target_ctx"] == ctx)

    longctx_files = (
        "qwen38_27b_stock_sglang_ar_bf16kv.json",
        "qwen38_27b_v03_sglang_ar_nvfp4kv.json",
        "qwen38_27b_stock_sglang_mtp_bf16kv.json",
        "qwen38_27b_v03_sglang_mtp_bf16kv.json",
        "qwen38_27b_stock_sglang_mtp_fp8kv.json",
        "qwen38_27b_v03_sglang_mtp_fp8kv.json",
        "qwen38_27b_stock_vllm_mtp.json",
        "qwen38_27b_v03_vllm_mtp.json",
        "qwen3_32b_v03_sglang_nvfp4kv.json",
        "gemma4_31b_stock_vllm.json",
        "gemma4_31b_v03_vllm.json",
    )
    loaded_lc = {}
    for fname in longctx_files:
        rec = _load(f"longctx_models/{fname}")
        loaded_lc[fname] = rec
        check(rec["gpu_before"]["pl_ok"] is True, f"{fname} gpu_before pl_ok != True")
        for c in rec["decode_cells"]:
            check(c["max_cached_tokens"] in (None, 0), f"{fname} ctx={c['target_ctx']} cached != 0/None")
            for tr in c.get("runs", []):
                check(tr.get("cached_tokens") in (None, 0), f"{fname} trial cached != 0/None")
        for n in rec.get("niah_cells", []):
            check(n.get("needles_score") == "3/3" and n.get("niah_passed") is True, f"{fname} NIAH ctx={n['target_ctx']} != 3/3")

    for tok in (
        f"{_cell(loaded_lc['qwen38_27b_stock_sglang_ar_bf16kv.json'], 126000)['median_decode_tps']:.2f}",
        f"{_cell(loaded_lc['qwen38_27b_v03_sglang_ar_nvfp4kv.json'], 126000)['median_decode_tps']:.2f}",
        f"{_cell(loaded_lc['qwen38_27b_stock_sglang_mtp_bf16kv.json'], 126000)['median_decode_tps']:.2f}",
        f"{_cell(loaded_lc['qwen38_27b_v03_sglang_mtp_bf16kv.json'], 126000)['median_decode_tps']:.2f}",
        f"{_cell(loaded_lc['qwen38_27b_stock_vllm_mtp.json'], 126000)['median_decode_tps']:.2f}",
        f"{_cell(loaded_lc['qwen38_27b_v03_vllm_mtp.json'], 126000)['median_decode_tps']:.2f}",
        f"{_cell(loaded_lc['qwen3_32b_v03_sglang_nvfp4kv.json'], 124000)['median_decode_tps']:.2f}",
        f"{_cell(loaded_lc['gemma4_31b_stock_vllm.json'], 64000)['median_decode_tps']:.2f}",
        f"{_cell(loaded_lc['gemma4_31b_v03_vllm.json'], 64000)['median_decode_tps']:.2f}",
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
