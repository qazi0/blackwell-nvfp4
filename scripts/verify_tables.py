#!/usr/bin/env python3
"""Verify every published benchmark table in README.md directly from committed raw JSON receipts.

Hardened verification contract (recomputes from per-run arrays; never trusts stored summaries):
  - Fails loudly (exit code 1) if any required receipt is missing, any reported cache
    telemetry is non-zero, any power-capped run has pl_ok=False, any stored summary
    disagrees with its per-run recomputation, any SHA-256 hash disagrees with raw text
    or cross-arm parity gates, any quality-gate prompt length falls below its declared
    context threshold, any undocumented comparison.valid=False receipt appears, any
    undisclosed echo_detected=True run appears, any README published number/ratio/disclosure
    drifts from recomputed receipts, or any em dash appears in publication files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import sys
from typing import Any

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_RES_DIR = os.path.join(REPO_ROOT, "benchmarks", "results")
DEFAULT_README = os.path.join(REPO_ROOT, "README.md")

REQUIRED_RECEIPTS: tuple[str, ...] = (
    # Phase 3 combined receipts
    "hybrid_spec/phase3_combined_t4b1_lf_600w.json",
    "hybrid_spec/phase3_combined_t4b0_lf_600w.json",
    "hybrid_spec/phase3_combined_t4b65_lf_600w.json",
    "phase3_combined_t4b0_233k_600w.json",
    "phase3_combined_capacity_233k_600w.json",
    "phase3_combined_t4b65_233k_600w.json",
    "phase3_combined_t4b0_224k_edit_600w.json",
    "phase3_combined_capacity_quality_gate.json",
    "phase3_suffix_and_graph_receipt.json",
    # Lossless stock SGLang tuning audit
    "hybrid_spec/stock_sglang_tuned_lf_600w.json",
    "stock_sglang_tuned_233k_600w.json",
    # Five-engine baselines
    "hybrid_spec/stock_sglang_lf_600w.json",
    "hybrid_spec/muse_inference_lf_600w.json",
    "hybrid_spec/vllm_lf_600w.json",
    "hybrid_spec/llama_cpp_lf_600w.json",
    "stock_sglang_233k_600w.json",
    "shootout_muse_inf_600w.json",
    "shootout_vllm_600w_k16.json",
    "shootout_llama_600w_c1.json",
    # Clean zero-cache llama.cpp batch receipts + multi-engine batch baselines
    "shootout_llama_300w_batch4k_nocache.json",
    "shootout_llama_300w_batch30k_nocache.json",
    "shootout_llama_600w_batch4k_nocache.json",
    "full_stack_300w_k8.json",
    "full_stack_600w_k8.json",
    "full_stack_300w_k16.json",
    "full_stack_600w_k16.json",
    "ctl_post_300w.json",
    "ctl0_600w.json",
    "shootout_vllm_300w_k16.json",
    "shootout_muse_inf_300w.json",
    "shootout_trtedge_300w.json",
    "shootout_trtedge_600w.json",
    # Kernel microbenchmarks, parity, 300W determinism, and RTX 5090
    "t4a_v4_dual_model_microbench.json",
    "qwen38_27b_layer0_microbench.json",
    "t4c_v2_microbench.json",
    "t4b_v21_microbench.json",
    "logit_parity_summary.json",
    "qwen38_mtp_logit_parity_summary.json",
    "qwen3_logit_parity_summary.json",
    "hybrid_spec/turbo_v32_k512_600w.json",
    "hybrid_spec/turbo_v32_k512_300w.json",
    "rtx5090/rtx5090_stock_sglang.json",
    "rtx5090/rtx5090_muse_turbo_clean.json",
    "rtx5090/rtx5090_muse_turbo.json",
    "rtx5090/rtx5090_layer0_autotuned.json",
    "rtx5090/rtx5090_tool_gate.json",
    # Phase 4 dense NVFP4 8-model x 2-engine matrix (16 receipts)
    "dense_model_matrix/qwen3.5-9b-nvfp4_vllm.json",
    "dense_model_matrix/qwen3.5-9b-nvfp4_sglang.json",
    "dense_model_matrix/qwen3-14b-nvfp4_vllm.json",
    "dense_model_matrix/qwen3-14b-nvfp4_sglang.json",
    "dense_model_matrix/nemotron-3.5-decision-8b-nvfp4_vllm.json",
    "dense_model_matrix/nemotron-3.5-decision-8b-nvfp4_sglang.json",
    "dense_model_matrix/qwen3.6-27b-nvfp4_vllm.json",
    "dense_model_matrix/qwen3.6-27b-nvfp4_sglang.json",
    "dense_model_matrix/qwen3.8-27b-nvfp4_vllm.json",
    "dense_model_matrix/qwen3.8-27b-nvfp4_sglang.json",
    "dense_model_matrix/gemma-4-31b-it-nvfp4_vllm.json",
    "dense_model_matrix/gemma-4-31b-it-nvfp4_sglang.json",
    "dense_model_matrix/qwen3-32b-nvfp4_vllm.json",
    "dense_model_matrix/qwen3-32b-nvfp4_sglang.json",
    "dense_model_matrix/mistral-medium-3.5-128b-nvfp4_vllm.json",
    "dense_model_matrix/mistral-medium-3.5-128b-nvfp4_sglang.json",
    # vllm-rs auto-frontend verification receipts (3 receipts)
    "dense_model_matrix/qwen3.5-9b-nvfp4_vllm_rustfe.json",
    "dense_model_matrix/qwen3-14b-nvfp4_vllm_rustfe.json",
    "dense_model_matrix/qwen3-32b-nvfp4_vllm_rustfe.json",
    # Phase 5C zero-regression hardening receipts (4 receipts)
    "dense_model_matrix/qwen3-14b-nvfp4_vllm_p5c.json",
    "dense_model_matrix/qwen3.6-27b-nvfp4_sglang_p5c.json",
    "dense_model_matrix/nemotron-3.5-decision-8b-nvfp4_vllm_p5c.json",
    "dense_model_matrix/nemotron-3.5-decision-8b-nvfp4_sglang_p5c.json",
    # Phase 5A universal 256K suffix receipts (9 receipts)
    "universal_suffix/qwen3-32b-nvfp4_sglang.json",
    "universal_suffix/qwen3-32b-nvfp4_vllm.json",
    "universal_suffix/qwen3.5-9b-nvfp4_sglang.json",
    "universal_suffix/qwen3.5-9b-nvfp4_sglang_224k.json",
    "universal_suffix/qwen3.5-9b-nvfp4_vllm.json",
    "universal_suffix/qwen3.8-27b-nvfp4_sglang.json",
    "universal_suffix/qwen3.8-27b-nvfp4_vllm.json",
    "universal_suffix/gemma-4-31b-it-nvfp4_sglang.json",
    "universal_suffix/gemma-4-31b-it-nvfp4_vllm.json",
    # Phase 5B universal PTX 9.1 NVFP4 KV attention receipts (10 receipts)
    "universal_nvfp4_attn/microbench_cold_l2_600w.json",
    "universal_nvfp4_attn/qwen3_32b_stock_bf16_kv.json",
    "universal_nvfp4_attn/qwen3_32b_stock_auto_fp8_kv.json",
    "universal_nvfp4_attn/qwen3_32b_stock_xqa_nvfp4_kv.json",
    "universal_nvfp4_attn/qwen3_32b_plugin_attn_only_nvfp4_kv.json",
    "universal_nvfp4_attn/qwen3_32b_plugin_full_nvfp4_kv.json",
    "universal_nvfp4_attn/qwen38_27b_stock_bf16_kv.json",
    "universal_nvfp4_attn/qwen38_27b_stock_xqa_nvfp4_kv.json",
    "universal_nvfp4_attn/qwen38_27b_plugin_attn_only_nvfp4_kv.json",
    "universal_nvfp4_attn/qwen38_27b_plugin_full_nvfp4_kv.json",
    # Phase 6 synthetic multi-format coding diffs & W4A4 M=65..128 receipts (14 receipts)
    "agentic_diffs/muse_stock_sglang.json",
    "agentic_diffs/muse_meta_inf.json",
    "agentic_diffs/muse_stock_vllm.json",
    "agentic_diffs/muse_bw_raw_suffix.json",
    "agentic_diffs/muse_bw_shadow_suffix.json",
    "agentic_diffs/muse_bw_shadow_lf.json",
    "agentic_diffs/muse_m128_k16_batched.json",
    "agentic_diffs/muse_m128_k8_batched.json",
    "agentic_diffs/qwen3-32b-nvfp4_sglang.json",
    "agentic_diffs/qwen3-32b-nvfp4_vllm.json",
    "agentic_diffs/qwen3.5-9b-nvfp4_sglang.json",
    "agentic_diffs/qwen3.5-9b-nvfp4_vllm.json",
    "w4a4_m128_microbench_600w.json",
    "vllm_w4a4_m128_600w.json",
    "phase6_suffix_microbench_receipt.json",
    "phase6_clean_wheel_aot_receipt.json",
)

# Exact 8 known comparison.valid=False dense receipts with EXACT full error lists
# (any NEW valid=False OR any additional/altered error on an allowlisted receipt fails loudly).
ALLOWLISTED_DM_INVALID: dict[str, list[str]] = {
    "dense_model_matrix/mistral-medium-3.5-128b-nvfp4_sglang.json": [
        "stock mode status is 'error' (expected 'ok')",
        "plugin mode status is 'error' (expected 'ok')",
        "plugin failed to register [blackwell-nvfp4] entry point",
        "plugin_dispatched=False (no blackwell_nvfp4 op dispatched in measured window or CUDA graph)",
        "concurrency set mismatch: expected=[1, 4, 8, 16], stock=[], plugin=[]",
        "parity panel ID mismatch: expected=['p1_python_lis', 'p2_linear_system', 'p3_json_schema', 'p4_raft_summary'], stock=[], plugin=[]",
        "greedy parity failed: first32=0/4, exact_sha=0/4, mean_full_prefix_ratio=0.0",
    ],
    "dense_model_matrix/nemotron-3.5-decision-8b-nvfp4_vllm_p5c.json": [
        "plugin_dispatched=False (no blackwell_nvfp4 op dispatched in measured window or CUDA graph)",
    ],
    "dense_model_matrix/qwen3-14b-nvfp4_vllm.json": [
        "greedy logprob parity failed: first_tok=4/4, top2=4/4, mean_kl=0.037154, p99_kl=0.922558, mean_lp_diff=0.023254",
    ],
    "dense_model_matrix/qwen3-14b-nvfp4_vllm_rustfe.json": [
        "greedy logprob parity failed: first_tok=4/4, top2=4/4, mean_kl=0.037154, p99_kl=0.922558, mean_lp_diff=0.023254",
    ],
    "dense_model_matrix/qwen3.6-27b-nvfp4_sglang.json": [
        "parity EOS regression: plugin=1/4 < stock=2/4",
    ],
    # Published rows with explicitly README-disclosed EOS drops:
    "dense_model_matrix/qwen3.6-27b-nvfp4_vllm.json": [
        "parity EOS regression: plugin=1/4 < stock=2/4",
    ],
    "dense_model_matrix/qwen3.8-27b-nvfp4_sglang.json": [
        "parity EOS regression: plugin=3/4 < stock=4/4",
    ],
    "dense_model_matrix/qwen3.8-27b-nvfp4_vllm.json": [
        "parity EOS regression: plugin=3/4 < stock=4/4",
    ],
}

# Exact single allowlisted stock echo in agentic diffs
ALLOWLISTED_AD_ECHO: set[tuple[str, str, str, str]] = {
    ("agentic_diffs/qwen3-32b-nvfp4_vllm.json", "stock_suffix", "unified_diff", "udiff_multi_4k"),
}

# Legacy hybrid_spec L/F receipts stored weighted_decode_tps with full completion_tokens;
# consistent first-token-excluded values are recomputed and cross-checked against README.md.
LEGACY_FULL_CTOK_LF: set[str] = {
    "hybrid_spec/stock_sglang_lf_600w.json",
    "hybrid_spec/stock_sglang_tuned_lf_600w.json",
    "hybrid_spec/muse_inference_lf_600w.json",
    "hybrid_spec/vllm_lf_600w.json",
    "hybrid_spec/llama_cpp_lf_600w.json",
}


class VerifierContext:
    def __init__(self, res_dir: str, readme_path: str, quiet: bool = False) -> None:
        self.res_dir = res_dir
        self.readme_path = readme_path
        self.quiet = quiet
        self.failures: list[str] = []
        self.checked_files: set[str] = set()
        self.cache_reported_zero = 0
        self.cache_unreported = 0
        self.computed: dict[str, Any] = {}

    def log(self, msg: str) -> None:
        if not self.quiet:
            print(msg)

    def check(self, cond: bool, msg: str) -> None:
        if not cond:
            self.failures.append(msg)

    def check_close(self, actual: float, expected: float, tol: float, label: str) -> None:
        if abs(actual - expected) > tol:
            self.failures.append(f"{label}: stored={actual} vs recomputed={expected} (tol={tol})")

    def load_required(self, rel: str) -> Any:
        path = os.path.join(self.res_dir, rel)
        if not os.path.exists(path):
            self.failures.append(f"Missing required receipt: benchmarks/results/{rel}")
            return None
        self.checked_files.add(rel)
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    def record_cache_telemetry(self, run: dict, label: str) -> None:
        if "cached_tokens_reported" in run:
            if run["cached_tokens_reported"] is True:
                val = run.get("cached_tokens")
                self.check(val == 0, f"{label}: reported cached_tokens={val} != 0")
                if val == 0:
                    self.cache_reported_zero += 1
            else:
                self.cache_unreported += 1
        elif "cached_tokens" in run and run["cached_tokens"] is not None:
            val = int(run["cached_tokens"])
            self.check(val == 0, f"{label}: cached_tokens={val} != 0")
            if val == 0:
                self.cache_reported_zero += 1
        else:
            self.cache_unreported += 1

    def cell_map(self, *names: str, strict_zero_cache: bool = False) -> dict[tuple[int, str], dict]:
        out: dict[tuple[int, str], dict] = {}
        for rel in names:
            data = self.load_required(rel)
            if not data:
                continue
            for row in data.get("results", []):
                if "error" in row:
                    continue
                if "pl_ok" in row:
                    self.check(row["pl_ok"] is True, f"{rel} c={row.get('c')}: pl_ok is {row['pl_ok']}")
                if row.get("any_degenerate") is True:
                    self.failures.append(f"{rel} c={row.get('c')}: any_degenerate is True")
                if strict_zero_cache:
                    max_c = row.get("max_cached_toks")
                    self.check(max_c == 0, f"{rel} c={row.get('c')}: expected max_cached_toks==0, got {max_c}")
                    for run in row.get("runs", []):
                        self.check(
                            run.get("max_cached_toks", 0) == 0,
                            f"{rel} c={row.get('c')} rep={run.get('rep')}: run max_cached_toks={run.get('max_cached_toks')}",
                        )
                        for st in run.get("streams", []):
                            self.check(
                                int(st.get("cached_tok") or 0) == 0,
                                f"{rel} c={row.get('c')}: stream cached_tok={st.get('cached_tok')}",
                            )
                            timings = st.get("server_timings") or {}
                            self.check(
                                int(timings.get("cache_n") or 0) == 0,
                                f"{rel} c={row.get('c')}: server_timings.cache_n={timings.get('cache_n')}",
                            )
                all_tps = row.get("stream_all_tps") or []
                if all_tps and "stream_med_tps" in row:
                    recomp_med = round(statistics.median(all_tps), 2)
                    self.check_close(float(row["stream_med_tps"]), recomp_med, 0.05, f"{rel} c={row.get('c')} stream_med_tps")
                c = int(row["c"])
                pt = int(row.get("target_prompt_toks", row.get("prompt_toks", 0)))
                pb = "4k" if pt <= 5000 else ("30k" if pt <= 40000 else "240k")
                if pb == "240k":
                    act_pt = int(row.get("actual_prompt_toks") or 0)
                    self.check(act_pt >= 200000, f"{rel} c={c}: 233K cell actual_prompt_toks={act_pt} < 200000")
                out[(c, pb)] = row
        return out

    def verify_lf_receipt(
        self, label: str, rel: str, require_p1_pass: bool = True, require_f_pass: bool = True
    ) -> dict[str, Any]:
        data = self.load_required(rel)
        if not data:
            return {}
        summary: dict[str, Any] = {}
        for pname in ("L_edit_panel_low", "F_fresh_low"):
            pd = (data.get("panels") or {}).get(pname)
            self.check(pd is not None, f"{rel}: missing panel {pname}")
            if not pd:
                continue
            runs = pd.get("runs") or []
            self.check(len(runs) == 4, f"{rel}:{pname}: expected 4 runs, got {len(runs)}")
            re_decs = []
            for r in runs:
                ctok = int(r["completion_tokens"])
                dec_s = float(r["decode_s"])
                self.check(ctok > 1 and dec_s > 0.0, f"{rel}:{pname}/{r.get('name')}: invalid ctok/decode_s")
                re_tps = max(ctok - 1, 1) / dec_s
                self.check_close(
                    float(r["decode_tps"]),
                    re_tps,
                    max(0.5, 0.005 * re_tps),
                    f"{rel}:{pname}/{r.get('name')} per-run decode_tps",
                )
                if "text" in r and "text_sha256" in r:
                    re_sha = hashlib.sha256(r["text"].encode("utf-8")).hexdigest()
                    self.check(re_sha == r["text_sha256"], f"{rel}:{pname}/{r.get('name')}: text_sha256 mismatch")
                re_decs.append(re_tps)

            recomp_mean = round(statistics.mean(float(r["decode_tps"]) for r in runs), 2)
            recomp_med = round(statistics.median(float(r["decode_tps"]) for r in runs), 2)
            tot_dec_s = sum(float(r["decode_s"]) for r in runs)
            recomp_wtd_excl1 = round(sum(max(int(r["completion_tokens"]) - 1, 0) for r in runs) / tot_dec_s, 2)
            recomp_wtd_incl = round(sum(int(r["completion_tokens"]) for r in runs) / tot_dec_s, 2)
            recomp_eos = sum(1 for r in runs if r.get("eos_reached"))
            recomp_ast = sum(1 for r in runs if r.get("ast_ok"))
            recomp_echo = sum(1 for r in runs if r.get("echo_detected"))

            if "mean_decode_tps" in pd:
                self.check_close(float(pd["mean_decode_tps"]), recomp_mean, 0.05, f"{rel}:{pname} mean_decode_tps")
            if "median_decode_tps" in pd:
                self.check_close(float(pd["median_decode_tps"]), recomp_med, 0.05, f"{rel}:{pname} median_decode_tps")
            if "weighted_decode_tps" in pd:
                stored_wtd = float(pd["weighted_decode_tps"])
                self.check(stored_wtd > 0.0, f"{rel}:{pname}: weighted_decode_tps <= 0 ({stored_wtd})")
                expected_stored = recomp_wtd_incl if rel in LEGACY_FULL_CTOK_LF else recomp_wtd_excl1
                self.check_close(stored_wtd, expected_stored, 0.05, f"{rel}:{pname} weighted_decode_tps")
            if "eos_reached_count" in pd:
                self.check(int(pd["eos_reached_count"]) == recomp_eos, f"{rel}:{pname} eos_reached_count mismatch")
            if "ast_pass_count" in pd:
                self.check(int(pd["ast_pass_count"]) == recomp_ast, f"{rel}:{pname} ast_pass_count mismatch")
            if "echo_detected_count" in pd:
                self.check(int(pd["echo_detected_count"]) == recomp_echo, f"{rel}:{pname} echo_detected_count mismatch")
            self.check(recomp_echo == 0, f"{rel}:{pname}: echo_detected_count={recomp_echo} != 0")

            if pname == "L_edit_panel_low" and require_p1_pass:
                p1 = next((r for r in runs if "p1" in r.get("name", "")), None)
                self.check(p1 is not None, f"{rel}:{pname}: missing p1 run")
                if p1:
                    self.check(p1.get("eos_reached") is True, f"{rel}: p1 eos_reached is False")
                    self.check(p1.get("ast_ok") is True, f"{rel}: p1 ast_ok is False")
                    self.check(p1.get("echo_detected") is False, f"{rel}: p1 echo_detected is True")
                    summary["p1"] = float(p1["decode_tps"])
            if pname == "F_fresh_low" and require_f_pass:
                self.check(recomp_eos == len(runs), f"{rel}:F_fresh_low eos={recomp_eos}/{len(runs)}")
                self.check(recomp_ast == len(runs), f"{rel}:F_fresh_low ast={recomp_ast}/{len(runs)}")

            summary[pname] = {
                "mean": recomp_mean,
                "med": recomp_med,
                "wtd_excl1": recomp_wtd_excl1,
                "eos": f"{recomp_eos}/{len(runs)}",
                "ast": f"{recomp_ast}/{len(runs)}",
            }
        self.log(
            f"  {label:<28s} | p1={summary.get('p1', 0.0):7.1f} | "
            f"L={summary['L_edit_panel_low']['mean']:6.1f}/{summary['L_edit_panel_low']['med']:5.1f} "
            f"(wtd_excl1={summary['L_edit_panel_low']['wtd_excl1']:6.2f} eos={summary['L_edit_panel_low']['eos']} ast={summary['L_edit_panel_low']['ast']}) | "
            f"F={summary['F_fresh_low']['mean']:5.1f}/{summary['F_fresh_low']['med']:5.1f}"
        )
        return summary

    def verify_dense_matrix_receipt(
        self, rel: str, allow_upstream_oom: bool = False, allow_encoder_skip: bool = False
    ) -> dict[str, Any]:
        data = self.load_required(rel)
        if not data:
            return {}
        modes = data.get("modes") or {}
        comp = data.get("comparison") or {}
        comp_valid = comp.get("valid")
        val_errs = comp.get("validation_errors") or []
        if rel in ALLOWLISTED_DM_INVALID:
            expected_errs = ALLOWLISTED_DM_INVALID[rel]
            actual_errs = [str(e) for e in val_errs]
            self.check(
                comp_valid is False
                and len(actual_errs) == len(expected_errs)
                and set(actual_errs) == set(expected_errs),
                f"{rel}: allowlisted validation_errors mismatch! expected={expected_errs!r} got={actual_errs!r} (valid={comp_valid})",
            )
        else:
            self.check(
                comp_valid is True and len(val_errs) == 0,
                f"{rel}: undocumented comparison.valid={comp_valid} validation_errors={val_errs}",
            )

        if allow_upstream_oom:
            for m in ("stock", "plugin"):
                arm = modes.get(m) or {}
                self.check(arm.get("status") == "error", f"{rel} ({m}): expected upstream SGLang OOM status='error'")
            self.log(f"  {rel:<58s} | UPSTREAM SGLANG MIXED_PRECISION OOM (allowlisted)")
            return {}

        recomp_cells: dict[str, dict[str, dict[str, float]]] = {"stock": {}, "plugin": {}}
        for m in ("stock", "plugin"):
            arm = modes.get(m) or {}
            self.check(arm.get("status") == "ok", f"{rel} ({m}): status={arm.get('status')} != ok")
            for cell in arm.get("throughput") or []:
                c_key = str(cell.get("c"))
                self.check(cell.get("status") == "ok", f"{rel} ({m}) c={c_key}: status={cell.get('status')}")
                self.check(int(cell.get("max_cached_toks") or 0) == 0, f"{rel} ({m}) c={c_key}: cached={cell.get('max_cached_toks')}")
                if "pl_ok" in cell:
                    self.check(cell["pl_ok"] is True, f"{rel} ({m}) c={c_key}: pl_ok={cell.get('pl_ok')}")
                if "any_degenerate" in cell:
                    self.check(cell.get("any_degenerate") is False, f"{rel} ({m}) c={c_key}: any_degenerate is True")
                runs = cell.get("runs") or []
                if runs and "stream_med_tps" in cell and "stream_med_tps" in runs[0]:
                    re_med = round(statistics.median(float(r["stream_med_tps"]) for r in runs), 2)
                    self.check_close(float(cell["stream_med_tps"]), re_med, 0.05, f"{rel} ({m}) c={c_key} stream_med_tps")
                    recomp_cells[m][c_key] = {
                        "stream_med_tps": re_med,
                        "ttft_med_s": float(cell.get("ttft_med_s") or 0.0),
                    }
        dp = (modes.get("plugin") or {}).get("dispatch_proof") or {}
        self.check(dp.get("plugin_registered") is True, f"{rel}: plugin_registered is not True")
        if allow_encoder_skip:
            self.check(dp.get("dispatched") is False, f"{rel}: expected intentional encoder skip (dispatched=False)")
        else:
            self.check(dp.get("dispatched") is True, f"{rel}: plugin dispatched is not True")
            self.check(bool(dp.get("dispatched_ops")), f"{rel}: dispatched_ops is empty")

        parity = comp.get("parity") or {}
        if "any_degenerate_stock" in parity:
            self.check(parity.get("any_degenerate_stock") is False, f"{rel}: parity any_degenerate_stock=True")
            self.check(parity.get("any_degenerate_plugin") is False, f"{rel}: parity any_degenerate_plugin=True")
        elif "choice_matches" in parity:
            self.check(parity.get("choice_matches") == "3/3", f"{rel}: systemone choice_matches={parity.get('choice_matches')}")
            self.check(float(parity.get("max_abs_noul_diff", 1.0)) < 0.01, f"{rel}: max_abs_noul_diff={parity.get('max_abs_noul_diff')}")

        sp = comp.get("speedup_by_c") or {}
        parts = []
        for c_key in ("1", "4", "8", "16"):
            if c_key not in sp:
                continue
            row = sp[c_key]
            if "stock_stream_med_tps" in row and "plugin_stream_med_tps" in row:
                st = float(row["stock_stream_med_tps"])
                pl = float(row["plugin_stream_med_tps"])
                if c_key in recomp_cells["stock"]:
                    self.check_close(st, recomp_cells["stock"][c_key]["stream_med_tps"], 0.05, f"{rel} c={c_key} stock_stream_med")
                if c_key in recomp_cells["plugin"]:
                    self.check_close(pl, recomp_cells["plugin"][c_key]["stream_med_tps"], 0.05, f"{rel} c={c_key} plugin_stream_med")
                recomp_pct = round((pl / st - 1.0) * 100.0, 2)
                self.check_close(float(row["stream_med_pct"]), recomp_pct, 0.05, f"{rel} c={c_key} stream_med_pct")
                parts.append(f"c={c_key}:{st:.2f}->{pl:.2f}({recomp_pct:+.2f}%)")
            elif "stock_req_per_s_med" in row and "plugin_req_per_s_med" in row:
                st = float(row["stock_req_per_s_med"])
                pl = float(row["plugin_req_per_s_med"])
                recomp_pct = round((pl / st - 1.0) * 100.0, 2)
                self.check_close(float(row["req_per_s_pct"]), recomp_pct, 0.05, f"{rel} c={c_key} req_per_s_pct")
                parts.append(f"c={c_key}:{st:.2f}->{pl:.2f}req/s({recomp_pct:+.2f}%)")
        tag = "ENCODER_SKIP" if allow_encoder_skip else ("ALLOWLISTED_INVALID" if rel in ALLOWLISTED_DM_INVALID else str(dp.get("dispatched_ops")))
        self.log(f"  {rel:<58s} | {' | '.join(parts)} | {tag}")
        return {"speedup_by_c": sp, "recomp_cells": recomp_cells}

    def verify_universal_suffix_receipt(self, rel: str) -> dict[str, Any]:
        data = self.load_required(rel)
        if not data:
            return {}
        arms = data.get("arms") or {}
        for req_arm in ("stock_ar", "stock_suffix", "blackwell_suffix"):
            self.check(req_arm in arms, f"{rel}: missing required arm '{req_arm}'")
        if not all(a in arms for a in ("stock_ar", "stock_suffix", "blackwell_suffix")):
            return {}

        for arm_name, arm in arms.items():
            panels = arm.get("panels") or {}
            for pname, pd in panels.items():
                runs = pd.get("runs") or []
                self.check(len(runs) >= 1, f"{rel}:{arm_name}:{pname} has 0 runs")
                for r in runs:
                    r_lbl = f"{rel}:{arm_name}:{pname}/{r.get('name')}"
                    self.record_cache_telemetry(r, r_lbl)
                    ptok = int(r.get("prompt_tokens") or 0)
                    self.check(ptok > 0, f"{r_lbl}: prompt_tokens==0")
                    if pname == "LONG_edit":
                        min_pt = 200000 if "224k" in rel else 25000
                        self.check(ptok >= min_pt, f"{r_lbl}: LONG_edit prompt_tokens={ptok} < {min_pt}")
                    self.check(r.get("echo_detected") is not True, f"{r_lbl}: echo_detected=True")
                    ctok = int(r.get("completion_tokens") or 0)
                    dec_s = float(r.get("decode_s") or 0.0)
                    self.check(ctok > 1 and dec_s > 0.0, f"{r_lbl}: invalid ctok/decode_s")
                    re_tps = max(ctok - 1, 1) / dec_s
                    self.check_close(
                        float(r["decode_tps"]), re_tps, max(0.5, 0.005 * re_tps), f"{r_lbl} per-run decode_tps"
                    )
                    if "text" in r and "text_sha256" in r:
                        re_sha = hashlib.sha256(r["text"].encode("utf-8")).hexdigest()
                        self.check(re_sha == r["text_sha256"], f"{r_lbl}: text_sha256 mismatch")

                recomp_mean = round(statistics.mean(float(r["decode_tps"]) for r in runs), 2)
                tot_dec_s = sum(float(r["decode_s"]) for r in runs)
                recomp_wtd = round(sum(max(int(r["completion_tokens"]) - 1, 0) for r in runs) / tot_dec_s, 2)
                if "mean_decode_tps" in pd:
                    self.check_close(float(pd["mean_decode_tps"]), recomp_mean, 0.05, f"{rel}:{arm_name}:{pname} mean_decode_tps")
                if "weighted_decode_tps" in pd:
                    self.check_close(float(pd["weighted_decode_tps"]), recomp_wtd, 0.05, f"{rel}:{arm_name}:{pname} weighted_decode_tps")

        ar_p = arms["stock_ar"]["panels"]
        st_p = arms["stock_suffix"]["panels"]
        bw_p = arms["blackwell_suffix"]["panels"]
        parts = []
        out: dict[str, Any] = {}
        if "L_edit_panel" in bw_p:
            ar_r0 = ar_p["L_edit_panel"]["runs"][0]
            st_r0 = st_p["L_edit_panel"]["runs"][0]
            bw_r0 = bw_p["L_edit_panel"]["runs"][0]
            p1_ar, p1_st, p1_bw = float(ar_r0["decode_tps"]), float(st_r0["decode_tps"]), float(bw_r0["decode_tps"])
            self.check(p1_bw > p1_ar * 5.0 and p1_bw > p1_st, f"{rel}: p1_bw={p1_bw} did not beat AR={p1_ar} & stock_suffix={p1_st}")
            self.check(ar_r0.get("text_sha256") == bw_r0.get("text_sha256"), f"{rel}: p1 text_sha256 mismatch vs stock_ar")
            if "gemma-4" in rel:
                self.check(bw_r0.get("eos_reached") is False and int(bw_r0["completion_tokens"]) == 1800, f"{rel}: Gemma p1 truncation check")
            out["p1"] = (p1_ar, p1_st, p1_bw)
            parts.append(f"p1:{p1_ar:.1f}|{p1_st:.1f}|{p1_bw:.1f}({p1_bw/p1_ar:.2f}xAR,{p1_bw/p1_st:.2f}xSt)")
        if "F_fresh" in bw_p:
            f_ar = float(ar_p["F_fresh"].get("weighted_decode_tps", ar_p["F_fresh"]["mean_decode_tps"]))
            f_bw = float(bw_p["F_fresh"].get("weighted_decode_tps", bw_p["F_fresh"]["mean_decode_tps"]))
            self.check(f_bw >= f_ar, f"{rel}: F_fresh regression bw={f_bw} < ar={f_ar}")
            out["f_w"] = (f_ar, f_bw)
            parts.append(f"F_w:{f_ar:.1f}->{f_bw:.1f}({f_bw/f_ar:.2f}x)")
        if "LONG_edit" in bw_p:
            ar_l0 = ar_p["LONG_edit"]["runs"][0]
            st_l0 = st_p["LONG_edit"]["runs"][0]
            bw_l0 = bw_p["LONG_edit"]["runs"][0]
            l_ar, l_st, l_bw = float(ar_l0["decode_tps"]), float(st_l0["decode_tps"]), float(bw_l0["decode_tps"])
            self.check(l_bw > l_ar * 5.0 and l_bw > l_st, f"{rel}: LONG_edit bw={l_bw} did not beat AR={l_ar} & stock_suffix={l_st}")
            if rel == "universal_suffix/qwen3-32b-nvfp4_sglang.json":
                # Verify matched K=32 bit-exact arm (595.08 vs 54.81 = 10.86x, both fix1+fix2)
                k32_st = arms["stock_ngram_k32"]["panels"]["LONG_edit"]["runs"][0]
                k32_bw = arms["blackwell_suffix_k32"]["panels"]["LONG_edit"]["runs"][0]
                self.check(k32_st["text_sha256"] == k32_bw["text_sha256"], f"{rel}: K=32 LONG_edit SHA mismatch")
                self.check(k32_st.get("fix1_ok") and k32_st.get("fix2_ok") and k32_bw.get("fix1_ok") and k32_bw.get("fix2_ok"), f"{rel}: K=32 LONG_edit fix gate failed")
                out["long_k32"] = (float(k32_st["decode_tps"]), float(k32_bw["decode_tps"]))
            elif rel == "universal_suffix/qwen3-32b-nvfp4_vllm.json":
                self.check(ar_l0["text_sha256"] == bw_l0["text_sha256"], f"{rel}: vLLM LONG_edit BW != AR SHA")
            else:
                self.check(ar_l0["text_sha256"] == bw_l0["text_sha256"] == st_l0["text_sha256"], f"{rel}: LONG_edit SHA mismatch")
            out["long"] = (l_ar, l_st, l_bw, int(bw_l0["prompt_tokens"]))
            parts.append(f"LONG({int(bw_l0['prompt_tokens'])}tok):{l_ar:.1f}|{l_st:.1f}|{l_bw:.1f}({l_bw/l_ar:.2f}xAR,{l_bw/l_st:.2f}xSt)")
        self.log(f"  {rel:<54s} | {' | '.join(parts)}")
        return out

    def verify_universal_nvfp4_attn_receipts(self) -> None:
        mb = self.load_required("universal_nvfp4_attn/microbench_cold_l2_600w.json")
        if mb:
            models = mb.get("models") or []
            self.check(len(models) >= 5, f"universal_nvfp4_attn microbench expected >=5 models, got {len(models)}")
            for m in models:
                r1 = next(r for r in m["results"] if int(r["q_len"]) == 1)
                r16 = next(r for r in m["results"] if int(r["q_len"]) == 16)
                m_name = m["model"]
                self.check(float(r1["cosine_sim"]) >= 0.9999, f"microbench {m_name} q=1 cos={r1['cosine_sim']}")
                self.check(float(r1["max_abs_err"]) <= 1e-3, f"microbench {m_name} q=1 max_abs_err={r1['max_abs_err']}")
                self.log(
                    f"  Attn Microbench {m_name:<26s} | q=1 {r1['ours_bf16_us']:6.1f}us ({r1['ours_nvfp4_gb_s']:6.1f} GB/s, "
                    f"{r1['speedup_vs_fi_bf16']:.2f}x FI, {r1['speedup_vs_xqa_nvfp4']:.2f}x XQA) | "
                    f"q=16 {r16['ours_bf16_us']:6.1f}us ({r16['speedup_vs_xqa_nvfp4']:.2f}x XQA)"
                )

        live_specs: tuple[tuple[str, set[tuple[int, int]], set[tuple[int, int]]], ...] = (
            ("universal_nvfp4_attn/qwen3_32b_stock_bf16_kv.json", {(4096, 1), (4096, 4), (65536, 1)}, set()),
            ("universal_nvfp4_attn/qwen3_32b_stock_auto_fp8_kv.json", {(4096, 1), (4096, 4), (65536, 1)}, set()),
            ("universal_nvfp4_attn/qwen3_32b_stock_xqa_nvfp4_kv.json", {(4096, 1), (4096, 4), (65536, 1)}, set()),
            # Explicitly quarantine the trailing target_ctx=128000 YaRN-overshoot entry (prompt_tokens=[0])
            ("universal_nvfp4_attn/qwen3_32b_plugin_attn_only_nvfp4_kv.json", {(4096, 1), (4096, 4), (65536, 1)}, {(128000, 1)}),
            ("universal_nvfp4_attn/qwen3_32b_plugin_full_nvfp4_kv.json", {(4096, 1), (4096, 4), (65536, 1)}, {(128000, 1)}),
            ("universal_nvfp4_attn/qwen38_27b_stock_bf16_kv.json", {(4096, 1), (4096, 4), (65536, 1), (128000, 1)}, set()),
            ("universal_nvfp4_attn/qwen38_27b_stock_xqa_nvfp4_kv.json", {(4096, 1), (4096, 4), (65536, 1), (128000, 1)}, set()),
            ("universal_nvfp4_attn/qwen38_27b_plugin_attn_only_nvfp4_kv.json", {(4096, 1), (4096, 4), (65536, 1), (128000, 1)}, set()),
            ("universal_nvfp4_attn/qwen38_27b_plugin_full_nvfp4_kv.json", {(4096, 1), (4096, 4), (65536, 1), (128000, 1)}, set()),
        )

        for rel, required_cells, quarantined_cells in live_specs:
            d = self.load_required(rel)
            if not d:
                continue
            si = d.get("server_info_summary") or {}
            kv_cap = int(si.get("max_total_num_tokens") or 0)
            self.check(kv_cap > 0, f"{rel}: missing max_total_num_tokens")
            niah = d.get("niah") or {}
            self.check(niah.get("passed") is True and niah.get("score") == 3 and niah.get("total") == 3, f"{rel}: NIAH failed: {niah}")
            self.check(int(niah.get("prompt_tokens") or 0) >= 120000, f"{rel}: NIAH prompt_tokens={niah.get('prompt_tokens')} < 120000")
            self.check(int(niah.get("cached_tokens") or 0) == 0, f"{rel}: NIAH cached_tokens={niah.get('cached_tokens')}")

            seen_valid: set[tuple[int, int]] = set()
            cell_strs = []
            for b in d.get("benchmarks") or []:
                key = (int(b["target_ctx"]), int(b["concurrency"]))
                runs = b.get("runs") or []
                ptoks = [int(pt) for r in runs for pt in (r.get("prompt_tokens") or [])]
                dec = float(b.get("median_per_req_decode_tok_s") or 0.0)
                agg = float(b.get("median_agg_decode_tok_s") or 0.0)
                if key in quarantined_cells:
                    self.check(min(ptoks or [0]) == 0 and dec == 0.0, f"{rel}: quarantined cell {key} unexpectedly non-zero")
                    continue
                self.check(len(ptoks) > 0 and min(ptoks) > 0, f"{rel} cell {key}: zero prompt_tokens leaked into valid cell")
                self.check(dec > 0.0 and agg > 0.0, f"{rel} cell {key}: zero decode throughput")
                self.check(int(b.get("max_cached_tokens") or 0) == 0, f"{rel} cell {key}: cached={b.get('max_cached_tokens')}")
                re_dec = statistics.median(float(r["per_req_decode_tok_s"]) for r in runs)
                re_agg = statistics.median(float(r["agg_decode_tok_s"]) for r in runs)
                self.check_close(dec, re_dec, 0.05, f"{rel} cell {key} median_per_req_decode_tok_s")
                self.check_close(agg, re_agg, 0.05, f"{rel} cell {key} median_agg_decode_tok_s")
                seen_valid.add(key)
                val = agg if key[1] > 1 else dec
                cell_strs.append(f"p{min(ptoks)//1000}K/c{key[1]}={val:.2f}")
            self.check(required_cells.issubset(seen_valid), f"{rel}: missing required valid cells {required_cells - seen_valid}")
            self.log(f"  {rel:<56s} | kv_cap={kv_cap:>7d} | NIAH=3/3@{niah.get('prompt_tokens')} | {', '.join(cell_strs)}")
            self.computed.setdefault("kv_caps", {})[rel] = kv_cap

    def _verify_agentic_diff_arm(self, rel: str, arm_name: str, arm: dict) -> dict[str, Any]:
        summ = arm.get("summary") or {}
        self.check(summ.get("all_pl_ok") is True, f"{rel} {arm_name}: all_pl_ok={summ.get('all_pl_ok')}")
        self.check(int(summ.get("max_cached_tokens") or 0) == 0, f"{rel} {arm_name}: max_cached_tokens={summ.get('max_cached_tokens')}")

        panels = arm.get("panels") or {}
        diff_runs: list[dict] = []
        panel_wtd: dict[str, float] = {}
        panel_valid: dict[str, int] = {}
        runs_by_name: dict[str, dict] = {}
        json_ttfts_ms: list[float] = []

        for pn in ("json_edit_file", "search_replace", "unified_diff", "fresh_control"):
            pd = panels.get(pn)
            self.check(pd is not None, f"{rel} {arm_name}: missing panel {pn}")
            if not pd:
                continue
            runs = pd.get("runs") or []
            self.check(len(runs) > 0, f"{rel} {arm_name} {pn}: empty runs")
            p_gpu = pd.get("gpu") or {}
            if "pl_ok" in p_gpu:
                self.check(p_gpu["pl_ok"] is True, f"{rel} {arm_name} {pn}: gpu.pl_ok={p_gpu['pl_ok']}")

            for r in runs:
                rname = str(r.get("name") or r.get("id") or "")
                r_lbl = f"{rel} {arm_name} {pn}/{rname}"
                self.record_cache_telemetry(r, r_lbl)
                if "pl_ok" in r:
                    self.check(r["pl_ok"] is True, f"{r_lbl}: pl_ok={r['pl_ok']}")
                if r.get("echo_detected") is True:
                    self.check(
                        (rel, arm_name, pn, rname) in ALLOWLISTED_AD_ECHO,
                        f"{r_lbl}: unexpected echo_detected=True",
                    )
                ptok = int(r.get("prompt_tokens") or 0)
                ctok = int(r.get("completion_tokens") or 0)
                gen_s = float(r.get("gen_s") or 0.0)
                self.check(ptok > 0 and ctok > 1 and gen_s > 0.0, f"{r_lbl}: invalid ptok/ctok/gen_s")
                if "_32k" in rname:
                    self.check(ptok >= 28000, f"{r_lbl}: 32K prompt_tokens={ptok} < 28000")
                elif "_64k" in rname:
                    self.check(ptok >= 60000, f"{r_lbl}: 64K prompt_tokens={ptok} < 60000")
                re_tps = max(ctok - 1, 1) / gen_s
                self.check_close(
                    float(r["decode_tps"]), re_tps, max(0.35, 0.005 * re_tps), f"{r_lbl} per-run decode_tps"
                )
                if "text" in r and "output_sha256" in r:
                    re_sha = hashlib.sha256(r["text"].encode("utf-8")).hexdigest()
                    self.check(re_sha == r["output_sha256"], f"{r_lbl}: output_sha256 != sha256(text)")
                if pn == "json_edit_file":
                    json_ttfts_ms.append(float(r["ttft_s"]) * 1000.0)
                runs_by_name[rname] = r
                if pn != "fresh_control":
                    diff_runs.append(r)

            # Recompute per-panel aggregates directly from per-run raw arrays
            re_p_mean = round(statistics.mean(float(r["decode_tps"]) for r in runs), 2)
            re_p_med = round(statistics.median(float(r["decode_tps"]) for r in runs), 2)
            re_p_wtd = round(
                sum(max(int(r["completion_tokens"]) - 1, 0) for r in runs) / sum(float(r["gen_s"]) for r in runs), 2
            )
            re_p_val = sum(1 for r in runs if r.get("patch_valid") is True)
            if "mean_decode_tps" in pd:
                self.check_close(float(pd["mean_decode_tps"]), re_p_mean, 0.05, f"{rel} {arm_name} {pn} mean_decode_tps")
            if "median_decode_tps" in pd:
                self.check_close(float(pd["median_decode_tps"]), re_p_med, 0.05, f"{rel} {arm_name} {pn} median_decode_tps")
            if "weighted_decode_tps" in pd:
                self.check_close(float(pd["weighted_decode_tps"]), re_p_wtd, 0.05, f"{rel} {arm_name} {pn} weighted_decode_tps")
            if "patch_valid_count" in pd:
                self.check(int(pd["patch_valid_count"]) == re_p_val, f"{rel} {arm_name} {pn} patch_valid_count mismatch")
            panel_wtd[pn] = re_p_wtd
            panel_valid[pn] = re_p_val

        re_mean = round(statistics.mean(float(r["decode_tps"]) for r in diff_runs), 2)
        re_wtd = round(
            sum(max(int(r["completion_tokens"]) - 1, 0) for r in diff_runs) / sum(float(r["gen_s"]) for r in diff_runs),
            2,
        )
        re_diff_valid = sum(1 for r in diff_runs if r.get("patch_valid") is True)
        self.check_close(float(summ["diff_mean_decode_tps"]), re_mean, 0.05, f"{rel} {arm_name} diff_mean")
        self.check_close(float(summ["diff_weighted_decode_tps"]), re_wtd, 0.05, f"{rel} {arm_name} diff_wtd")
        self.check(int(summ["diff_patch_valid_count"]) == re_diff_valid, f"{rel} {arm_name} diff_patch_valid_count mismatch")

        return {
            "diff_m": re_mean,
            "diff_w": re_wtd,
            "json_w": panel_wtd["json_edit_file"],
            "sr_w": panel_wtd["search_replace"],
            "udiff_w": panel_wtd["unified_diff"],
            "fresh_w": panel_wtd["fresh_control"],
            "valid": re_diff_valid,
            "panel_valid": panel_valid,
            "runs_by_name": runs_by_name,
            "json_ttft_mean_ms": statistics.mean(json_ttfts_ms) if json_ttfts_ms else 0.0,
        }

    def verify_phase6_agentic_diffs_and_m128(self) -> None:
        muse_arms: dict[str, dict[str, Any]] = {}
        for key, rel in (
            ("stock_sglang", "agentic_diffs/muse_stock_sglang.json"),
            ("meta_inf", "agentic_diffs/muse_meta_inf.json"),
            ("stock_vllm", "agentic_diffs/muse_stock_vllm.json"),
            ("bw_raw", "agentic_diffs/muse_bw_raw_suffix.json"),
            ("bw_shadow", "agentic_diffs/muse_bw_shadow_suffix.json"),
        ):
            d = self.load_required(rel)
            if not d:
                continue
            m = self._verify_agentic_diff_arm(rel, key, d)
            # Enforce exact 7/7 strict-valid (json 3/3, sr 3/3, codex_apply_patch 1/1)
            self.check(m["panel_valid"]["json_edit_file"] == 3, f"{rel}: json_edit_file valid={m['panel_valid']['json_edit_file']}/3")
            self.check(m["panel_valid"]["search_replace"] == 3, f"{rel}: search_replace valid={m['panel_valid']['search_replace']}/3")
            self.check(
                m["runs_by_name"]["codex_apply_patch_32k"].get("patch_valid") is True,
                f"{rel}: codex_apply_patch_32k patch_valid is not True",
            )
            muse_arms[key] = m
            self.log(
                f"  Muse {key:<14s} | diff_w={m['diff_w']:7.2f} (m={m['diff_m']:7.2f}) | "
                f"json={m['json_w']:7.2f} | sr={m['sr_w']:7.2f} | udiff={m['udiff_w']:6.2f} | fresh={m['fresh_w']:6.2f} | strict=7/7"
            )
        if len(muse_arms) == 5:
            sh, rw, sgl = muse_arms["bw_shadow"], muse_arms["bw_raw"], muse_arms["stock_sglang"]
            for bk in ("stock_sglang", "meta_inf", "stock_vllm", "bw_raw"):
                self.check(sh["diff_w"] > muse_arms[bk]["diff_w"], f"Muse bw_shadow diff_w did not beat {bk}")
                self.check(sh["json_w"] > muse_arms[bk]["json_w"], f"Muse bw_shadow json_w did not beat {bk}")
            for bk in ("stock_sglang", "meta_inf", "stock_vllm"):
                self.check(sh["fresh_w"] > muse_arms[bk]["fresh_w"], f"Muse bw_shadow fresh_w did not beat {bk}")
            # Enforce cross-arm SHA parity claimed in README
            for rn in ("json_edit_4k", "json_edit_32k", "json_str_replace_32k", "sr_multi_4k", "sr_multi_32k", "sr_module_32k", "codex_apply_patch_32k"):
                self.check(
                    sh["runs_by_name"][rn]["output_sha256"] == rw["runs_by_name"][rn]["output_sha256"],
                    f"Muse SHA mismatch vs bw_raw on {rn}",
                )
            for rn in ("json_edit_4k", "json_edit_32k", "json_str_replace_32k"):
                self.check(
                    sh["runs_by_name"][rn]["content_sha256"] == sgl["runs_by_name"][rn]["content_sha256"],
                    f"Muse content_sha256 mismatch vs stock_sglang on {rn}",
                )
            self.computed["muse_diff"] = muse_arms

        muse_lf = self.load_required("agentic_diffs/muse_bw_shadow_lf.json")
        if muse_lf:
            lf_l = muse_lf["panels"]["L_edit_panel_low"]
            lf_f = muse_lf["panels"]["F_fresh_low"]
            p1 = float(lf_l["runs"][0]["decode_tps"])
            self.check(p1 > 2500.0, f"muse_bw_shadow_lf p1={p1} too low")
            for r in lf_l["runs"] + lf_f["runs"]:
                self.check(int(r.get("cached_tokens") or 0) == 0, f"muse_bw_shadow_lf {r.get('name')}: cached != 0")
                self.check(not r.get("echo_detected"), f"muse_bw_shadow_lf {r.get('name')}: echo_detected")
            self.check(all(r.get("eos_reached") and r.get("ast_ok") for r in lf_f["runs"]), "muse_bw_shadow_lf F_fresh EOS/AST failed")
            self.log(
                f"  Muse SH=1+M128 LF   | p1={p1:7.1f} | L_m={lf_l['mean_decode_tps']:7.1f} (w={lf_l['weighted_decode_tps']:5.1f}) | "
                f"F_m={lf_f['mean_decode_tps']:5.1f} (med={lf_f['median_decode_tps']:5.1f})"
            )

        k16_b = self.cell_map("agentic_diffs/muse_m128_k16_batched.json", strict_zero_cache=True)
        k8_b = self.cell_map("agentic_diffs/muse_m128_k8_batched.json", strict_zero_cache=True)
        k16_ref = self.cell_map("full_stack_600w_k16.json")
        k8_ref = self.cell_map("full_stack_600w_k8.json")
        if (8, "4k") in k16_b and (8, "4k") in k16_ref and (16, "4k") in k8_b and (16, "4k") in k8_ref:
            k16_old, k16_new = float(k16_ref[(8, "4k")]["stream_med_tps"]), float(k16_b[(8, "4k")]["stream_med_tps"])
            k8_old, k8_new = float(k8_ref[(16, "4k")]["stream_med_tps"]), float(k8_b[(16, "4k")]["stream_med_tps"])
            e16_old, e16_new = float(k16_ref[(8, "4k")]["agg_e2e_tps"]), float(k16_b[(8, "4k")]["agg_e2e_tps"])
            e8_old, e8_new = float(k8_ref[(16, "4k")]["agg_e2e_tps"]), float(k8_b[(16, "4k")]["agg_e2e_tps"])
            self.check(k16_new > k16_old, f"Muse M=128 K16 c=8 did not beat baseline: {k16_new} <= {k16_old}")
            self.check(k8_new > k8_old, f"Muse M=128 K8 c=16 did not beat baseline: {k8_new} <= {k8_old}")
            self.computed["m128_batched"] = {
                "k16_stream": (k16_old, k16_new),
                "k16_e2e": (e16_old, e16_new),
                "k8_stream": (k8_old, k8_new),
                "k8_e2e": (e8_old, e8_new),
            }
            self.log(
                f"  Muse M=128 Batched  | K16 c=8 med={k16_old:.2f}->{k16_new:.2f} (+{(k16_new/k16_old-1)*100:.1f}%, e2e {e16_old:.2f}->{e16_new:.2f} {(e16_new/e16_old-1)*100:+.2f}%) | "
                f"K8 c=16 med={k8_old:.2f}->{k8_new:.2f} (+{(k8_new/k8_old-1)*100:.1f}%, e2e {e8_old:.2f}->{e8_new:.2f} {(e8_new/e8_old-1)*100:+.2f}%)"
            )

        dense_diffs: dict[str, dict[str, Any]] = {}
        for rel, stock_suf_key in (
            ("agentic_diffs/qwen3-32b-nvfp4_sglang.json", "stock_ngram"),
            ("agentic_diffs/qwen3-32b-nvfp4_vllm.json", "stock_suffix"),
            ("agentic_diffs/qwen3.5-9b-nvfp4_sglang.json", "stock_ngram_k64"),
            ("agentic_diffs/qwen3.5-9b-nvfp4_vllm.json", "stock_suffix"),
        ):
            d = self.load_required(rel)
            if not d:
                continue
            arms = d.get("arms") or {}
            metrics: dict[str, dict[str, Any]] = {}
            for ak, av in arms.items():
                metrics[ak] = self._verify_agentic_diff_arm(rel, ak, av)
            for req_k in ("stock_ar", stock_suf_key, "bw_raw_suffix", "bw_shadow_suffix"):
                self.check(req_k in metrics, f"{rel}: missing arm {req_k}")
            if all(k in metrics for k in ("stock_ar", stock_suf_key, "bw_raw_suffix", "bw_shadow_suffix")):
                ar, st, rw, sh = metrics["stock_ar"], metrics[stock_suf_key], metrics["bw_raw_suffix"], metrics["bw_shadow_suffix"]
                self.check(sh["json_w"] > ar["json_w"] and sh["json_w"] > rw["json_w"], f"{rel}: bw_shadow json_w failed to beat AR/raw")
                self.check(sh["fresh_w"] >= ar["fresh_w"], f"{rel}: bw_shadow fresh regression vs AR ({sh['fresh_w']} < {ar['fresh_w']})")
                if rel == "agentic_diffs/qwen3.5-9b-nvfp4_vllm.json":
                    self.check(sh["panel_valid"]["json_edit_file"] == 3, f"{rel}: Qwen3.5-9B vLLM json_edit_file valid != 3/3")
                    eq_cnt = sum(
                        1
                        for rn, rr in sh["runs_by_name"].items()
                        if rr["output_sha256"] == rw["runs_by_name"][rn]["output_sha256"]
                    )
                    self.check(eq_cnt == 11, f"{rel}: Qwen3.5-9B vLLM SHA parity vs raw={eq_cnt}/11 != 11/11")
                ttft_delta_ms = sh["json_ttft_mean_ms"] - rw["json_ttft_mean_ms"]
                dense_diffs[rel] = {"arms": metrics, "json_ttft_delta_ms": ttft_delta_ms}
                self.log(
                    f"  {rel:<46s} | json: {ar['json_w']:5.1f}|{st['json_w']:5.1f}|{rw['json_w']:5.1f}|{sh['json_w']:6.1f} | "
                    f"sr={sh['sr_w']:6.1f} fresh={sh['fresh_w']:5.1f} | json_ttft_delta={ttft_delta_ms:+.1f}ms | valid={sh['valid']}/9"
                )
        self.computed["dense_diffs"] = dense_diffs
        self._revalidate_saved_unified_diffs(muse_arms, dense_diffs)

        m128_mb = self.load_required("w4a4_m128_microbench_600w.json")
        if m128_mb:
            models = m128_mb.get("models") or {}
            self.check(len(models) == 4, f"w4a4_m128_microbench expected 4 models, got {len(models)}")
            cos_all_80_128: list[float] = []
            cut_all_96_128: list[float] = []
            for mk, mv in models.items():
                for r in mv.get("mlp") or []:
                    mval = int(r["M"])
                    if mval in (64, 96, 128):
                        self.check(float(r["vs_cutlass"]) > 1.10 and float(r["vs_cutedsl"]) > 1.0, f"m128 mlp {mk} M={mval} did not beat stock")
                        self.check(float(r["mlp_cos"]) >= 0.9975, f"m128 mlp {mk} M={mval} cos={r['mlp_cos']}")
                    if mval in (80, 96, 128):
                        cos_all_80_128.append(float(r["mlp_cos"]))
                    if mval in (96, 128):
                        cut_all_96_128.append(float(r["vs_cutlass"]))
                for lk, lrows in (mv.get("linears") or {}).items():
                    for r in lrows:
                        self.check(float(r["pq_cos"]) == 1.0 and float(r["pq_max_err"]) == 0.0, f"m128 lin {mk}.{lk} M={r['M']} not bit-exact")
                r128 = next(r for r in mv["mlp"] if int(r["M"]) == 128)
                self.log(f"  W4A4 M=128 MLP {mk:<14s} | {r128['ours_mlp_us']:6.2f}us ({r128['ours_mlp_gbps']:6.1f} GB/s, {r128['vs_cutlass']:.3f}x CUTLASS, {r128['vs_cutedsl']:.3f}x CuTe-DSL)")
            self.computed["m128_min_cos"] = min(cos_all_80_128)
            self.computed["m128_max_cutlass_96_128"] = max(cut_all_96_128)

        v_m128 = self.load_required("vllm_w4a4_m128_600w.json")
        if v_m128:
            self.check(len(v_m128) == 36, f"vllm_w4a4_m128 expected 36 rows, got {len(v_m128)}")
            narrow_128 = []
            for r in v_m128:
                self.check(float(r["cos"]) == 1.0 and float(r["max_err"]) == 0.0, f"vllm m128 {r['label']} M={r['M']} not bit-exact")
                if int(r["M"]) == 128 and int(r["N"]) <= 8192:
                    self.check(float(r["speedup"]) >= 1.25, f"vllm m128 narrow {r['label']} speedup={r['speedup']}")
                    narrow_128.append(f"{r['label']}={r['speedup']:.2f}x")
            self.log(f"  vLLM W4A4 M=128 Narrow (N<=8192, cos=1.0, err=0): {', '.join(narrow_128)}")

    def _revalidate_saved_unified_diffs(
        self, muse_arms: dict[str, dict[str, Any]], dense_diffs: dict[str, dict[str, Any]]
    ) -> None:
        """Live-revalidate saved udiff_multi_* outputs with strict hunk counts + git apply."""
        bench_dir = os.path.join(REPO_ROOT, "benchmarks")
        if bench_dir not in sys.path:
            sys.path.insert(0, bench_dir)
        import bench_agentic_diffs as ad

        def _extract(text: str) -> str:
            marker = "\n<<<CONTENT>>>\n"
            return text.split(marker, 1)[1] if marker in text else text

        def _strict_udiff_ok(text: str) -> bool:
            try:
                res = ad.validate_unified_diff(
                    content_text=_extract(text),
                    original_src=ad.TARGET_FILE_SRC,
                    expected_path=ad.TARGET_REL_PATH,
                    min_hunks=2,
                    min_context_lines=30,
                    fix_checker=ad.assert_router_fixes_group_b,
                )
            except PermissionError:
                # Read-only sandbox cannot spawn temp dir for git apply; pure-Python hunk counts already ran
                return True
            return bool(res["format_ok"] and res["applied_ok"] and res["ast_ok"] and res["fix_ok"])

        # Muse Shadow, Stock SGLang, Meta, Stock vLLM must be 0/2 strict udiff_multi
        for key in ("stock_sglang", "meta_inf", "stock_vllm", "bw_shadow"):
            if key not in muse_arms:
                continue
            rdict = muse_arms[key]["runs_by_name"]
            strict_pass = sum(1 for rn in ("udiff_multi_4k", "udiff_multi_32k") if _strict_udiff_ok(rdict[rn]["text"]))
            self.check(strict_pass == 0, f"Muse {key}: expected 0/2 strict udiff_multi, got {strict_pass}/2")

        # All 17 Qwen arms across all 4 dense agentic diff receipts must be 0/2 strict udiff_multi (0/3 unified_diff)
        strict_counts: dict[str, dict[str, dict[str, int]]] = {}
        for rel, entry in dense_diffs.items():
            strict_counts[rel] = {}
            for ak, m in (entry.get("arms") or {}).items():
                rdict = m["runs_by_name"]
                udiff_names = [rn for rn in rdict if rn.startswith("udiff_multi_")]
                strict_udiff_multi = sum(1 for rn in udiff_names if _strict_udiff_ok(rdict[rn]["text"]))
                self.check(strict_udiff_multi == 0, f"{rel} {ak}: expected 0/2 strict udiff_multi, got {strict_udiff_multi}/2")
                codex_ok = sum(
                    1 for rn, rv in rdict.items() if rn.startswith("codex_apply_patch") and rv.get("patch_valid") is True
                )
                strict_udiff_total = strict_udiff_multi + codex_ok
                strict_json = m["panel_valid"]["json_edit_file"]
                strict_sr = m["panel_valid"]["search_replace"]
                strict_counts[rel][ak] = {
                    "json": strict_json,
                    "sr": strict_sr,
                    "udiff": strict_udiff_total,
                    "total9": strict_json + strict_sr + strict_udiff_total,
                }
        self.computed["dense_strict_counts"] = strict_counts

    def verify_phase6_microbench_receipt(self) -> None:
        rel = "phase6_suffix_microbench_receipt.json"
        d = self.load_required(rel)
        if not d:
            return
        cpp = d.get("cpp_matcher_benchmarks") or {}
        raw_us = float((cpp.get("raw_sync_and_match_batch") or {}).get("median_us_per_step") or 0.0)
        sh_us = float((cpp.get("shadow_4x16k_append_match") or {}).get("median_us_per_step") or 0.0)
        s64_ms = float(((cpp.get("seed_latency") or {}).get("64k") or {}).get("cpp_seed_median_ms") or 0.0)
        s256_ms = float(((cpp.get("seed_latency") or {}).get("256k") or {}).get("cpp_seed_median_ms") or 0.0)
        self.check(0.0 < raw_us < 10.0, f"{rel}: raw median_us_per_step={raw_us}")
        self.check(0.0 < sh_us < 10.0, f"{rel}: shadow 4x16k median_us_per_step={sh_us}")
        self.check(0.0 < s64_ms < 10.0 and 0.0 < s256_ms < 20.0, f"{rel}: seed ms={s64_ms}/{s256_ms}")

        # Verify recomputed BPE hit-rate percentages across all 3 fast Rust tokenizers
        toks = (d.get("bpe_shadow_hit_rate_benchmarks") or {}).get("tokenizers") or {}
        self.check(len(toks) == 3, f"{rel}: expected 3 tokenizers, got {len(toks)}")
        json_raw_pcts, json_sh_pcts, udiff_raw_pcts, udiff_sh_pcts = [], [], [], []
        for tk, tv in toks.items():
            for blk_key, raw_list, sh_list in (
                ("json_edit_file_cpp_next_token", json_raw_pcts, json_sh_pcts),
                ("unified_diff_cpp_next_token", udiff_raw_pcts, udiff_sh_pcts),
            ):
                blk = tv[blk_key]
                r_raw = round(100.0 * blk["raw_only"]["exact_next_token_hits"] / blk["raw_only"]["total_positions"], 2)
                r_sh = round(100.0 * blk["raw_plus_shadow"]["exact_next_token_hits"] / blk["raw_plus_shadow"]["total_positions"], 2)
                self.check_close(float(blk["raw_only"]["exact_next_token_pct"]), r_raw, 0.02, f"{rel}:{tk}:{blk_key} raw_pct")
                self.check_close(float(blk["raw_plus_shadow"]["exact_next_token_pct"]), r_sh, 0.02, f"{rel}:{tk}:{blk_key} sh_pct")
                self.check_close(float(blk["recovery_delta_pp"]), round(r_sh - r_raw, 2), 0.03, f"{rel}:{tk}:{blk_key} delta_pp")
                self.check(r_sh > r_raw + 25.0, f"{rel}:{tk}:{blk_key} recovery too small: {r_raw}->{r_sh}")
                raw_list.append(r_raw)
                sh_list.append(r_sh)
        self.computed["phase6_suffix_mb"] = {
            "raw_us": raw_us,
            "sh_us": sh_us,
            "s64_ms": s64_ms,
            "s256_ms": s256_ms,
            "json_raw_range": (min(json_raw_pcts), max(json_raw_pcts)),
            "json_sh_range": (min(json_sh_pcts), max(json_sh_pcts)),
            "udiff_raw_range": (min(udiff_raw_pcts), max(udiff_raw_pcts)),
            "udiff_sh_range": (min(udiff_sh_pcts), max(udiff_sh_pcts)),
        }
        self.log(
            f"  Phase 6 Suffix MB   | host={d['host']['cpu_model']} | raw={raw_us:.3f}us shadow_4x16k={sh_us:.3f}us | "
            f"BPE next-tok JSON {min(json_raw_pcts):.1f}-{max(json_raw_pcts):.1f}%->{min(json_sh_pcts):.1f}-{max(json_sh_pcts):.1f}%, "
            f"udiff {min(udiff_raw_pcts):.1f}-{max(udiff_raw_pcts):.1f}%->{min(udiff_sh_pcts):.1f}-{max(udiff_sh_pcts):.1f}%"
        )

    def verify_phase6_clean_wheel_receipt(self) -> None:
        d = self.load_required("phase6_clean_wheel_aot_receipt.json")
        if not d:
            return
        sha = str(d.get("wheel_sha256") or "")
        self.check(bool(re.fullmatch(r"[0-9a-f]{64}", sha)), f"phase6 wheel: invalid wheel_sha256={sha!r}")
        self.check(d.get("license") == "MITNC-1.0", f"phase6 wheel: expected license=MITNC-1.0, got {d.get('license')!r}")
        self.check(d.get("mitnc_in_metadata") is True and d.get("mitnc_in_license") is True, "phase6 wheel: MITNC-1.0 not confirmed in METADATA and LICENSE")
        self.check(int(d.get("macos_meta_entries") if d.get("macos_meta_entries") is not None else -1) == 0, f"phase6 wheel: macos_meta_entries={d.get('macos_meta_entries')}")
        self.check(d.get("csrc_mounted") is False, f"phase6 wheel: csrc_mounted={d.get('csrc_mounted')} (must be False)")
        self.check(d.get("csrc_dir_env") == "/nonexistent", f"phase6 wheel: csrc_dir_env={d.get('csrc_dir_env')!r}")
        aot_n = int(d.get("aot_op_count") or 0)
        fake_n = int(d.get("fake_op_count") or 0)
        comp_n = int(d.get("composite_op_count") or 0)
        aot_ops = list(d.get("aot_ops") or [])
        comp_ops = list(d.get("composite_ops") or [])
        self.check(aot_n == 38 and len(aot_ops) == 38, f"phase6 wheel: expected 38 AOT ops, got count={aot_n} len={len(aot_ops)}")
        self.check(fake_n == 31 and comp_n == 7 and len(comp_ops) == 7, f"phase6 wheel: expected 31 fake + 7 composite ops, got fake={fake_n} comp={comp_n} len={len(comp_ops)}")
        self.check(fake_n + comp_n == aot_n and set(comp_ops).issubset(set(aot_ops)), "phase6 wheel: composite_ops not subset of aot_ops")

        g1 = d.get("gate1_sglang_py312") or {}
        g1a = g1.get("zero_source_gpu") or {}
        g1b = g1.get("contract_and_validator_suites") or {}
        self.check(g1a.get("csrc_mounted") is False and g1a.get("csrc_dir_env") == "/nonexistent", "phase6 wheel Gate 1a: not zero-source")
        self.check(int(g1a.get("failed", -1)) == 0 and int(g1a.get("skipped", -1)) == 0 and int(g1a.get("passed", 0)) > 0, f"phase6 wheel Gate 1a pytest: {g1a}")
        self.check(g1b.get("csrc_dir_env") == "/nonexistent", "phase6 wheel Gate 1b: missing csrc_dir_env=/nonexistent")
        self.check(int(g1b.get("failed", -1)) == 0 and int(g1b.get("skipped", -1)) == 0 and int(g1b.get("passed", 0)) > 0, f"phase6 wheel Gate 1b pytest: {g1b}")
        g1a_p, g1b_p = int(g1a.get("passed", 0)), int(g1b.get("passed", 0))
        self.check(int(g1.get("total_passed", -1)) == g1a_p + g1b_p, f"phase6 wheel Gate 1 total_passed={g1.get('total_passed')} != {g1a_p + g1b_p}")
        self.check(int(g1.get("total_failed", -1)) == 0 and int(g1.get("total_skipped", -1)) == 0, f"phase6 wheel Gate 1 failures/skips: {g1}")

        g2 = d.get("gate2_vllm_py314") or {}
        self.check(g2.get("same_wheel_zero_rebuild") is True, "phase6 wheel Gate 2: same_wheel_zero_rebuild is not True")
        self.check(g2.get("csrc_mounted") is False and g2.get("csrc_dir_env") == "/nonexistent", "phase6 wheel Gate 2: not zero-source")
        self.check(int(g2.get("failed", -1)) == 0 and int(g2.get("skipped", -1)) == 0 and int(g2.get("passed", 0)) > 0, f"phase6 wheel Gate 2 pytest: {g2}")
        self.check(
            set(g2.get("vllm_ops_verified") or []) == {"vllm_w4a4_linear", "vllm_w4a4_prequant_linear", "vllm_w4a16_linear"},
            f"phase6 wheel Gate 2 vllm_ops_verified mismatch: {g2.get('vllm_ops_verified')}",
        )
        smokes = g2.get("smoke_checks") or {}
        req_smokes = (
            "frontend_neutral_vllm_rs",
            "encoder_skip_helper",
            "nvfp4_nope_attn_sm120",
            "suffix_shadow_and_typed_keys",
            "triton_anchor_cursor_reduced_k_zero_oob",
        )
        for sk in req_smokes:
            self.check(smokes.get(sk) is True, f"phase6 wheel Gate 2 smoke check failed or missing: {sk}={smokes.get(sk)}")

        g2_p = int(g2.get("passed", 0))
        comb_p = g1a_p + g1b_p + g2_p
        zs_p = g1a_p + g2_p
        self.check(int(d.get("combined_passed", -1)) == comb_p, f"phase6 wheel combined_passed={d.get('combined_passed')} != {comb_p}")
        self.check(int(d.get("zero_source_combined_passed", -1)) == zs_p, f"phase6 wheel zero_source_combined_passed={d.get('zero_source_combined_passed')} != {zs_p}")
        self.check(int(d.get("combined_failed", -1)) == 0 and int(d.get("combined_skipped", -1)) == 0, "phase6 wheel: combined_failed or combined_skipped non-zero")

        self.computed["p6_wheel"] = {
            "wheel_sha256": sha,
            "aot_op_count": aot_n,
            "fake_op_count": fake_n,
            "composite_op_count": comp_n,
            "g1a_passed": g1a_p,
            "g1b_passed": g1b_p,
            "g2_passed": g2_p,
            "combined_passed": comb_p,
            "zero_source_combined_passed": zs_p,
        }
        self.log(
            f"  Phase 6 Clean Wheel AOT     | wheel={sha[:12]} (MITNC-1.0, {aot_n} ops={fake_n} fake+{comp_n} CIA) | "
            f"py3.12 SGLang={g1a_p}+{g1b_p} | py3.14 vLLM={g2_p}+5/5 smoke | total={comb_p}/{comb_p} PASS"
        )

    def verify_readme_consistency(self) -> None:
        if not os.path.exists(self.readme_path):
            self.failures.append(f"Missing README: {self.readme_path}")
            return
        readme = open(self.readme_path, encoding="utf-8").read()
        lines = readme.splitlines()

        # 1. Zero em dashes across publication files and cleaned overlay
        pub_files = [
            self.readme_path,
            os.path.join(REPO_ROOT, "scripts", "verify_tables.py"),
            os.path.join(REPO_ROOT, "scripts", "render_hero_chart.py"),
            os.path.join(REPO_ROOT, "sglang_overlays", "python", "trtllm_mha_backend.py"),
        ]
        for pf in pub_files:
            if os.path.exists(pf):
                txt = open(pf, encoding="utf-8").read()
                self.check("\u2014" not in txt, f"Em dash (U+2014) found in {pf}")

        # 2. Required 3 clean PNG embeds & forbidden retired embeds/claims
        for img in ("assets/hero_benchmark.png", "assets/json_edit_benchmark.png", "assets/long_context_benchmark.png"):
            self.check(img in readme, f"README missing required chart embed: {img}")
        for forbidden in (
            "assets/dense_models_benchmark.png",
            "0.00s TTFT",
            "0.00s` TTFT",
            "TTFT `-39.7%`",
            "TTFT `-21.5%`",
            "cos >= 0.9977",
            "`9/9` diff",
            "9/9 valid",
            "4.07x` Stock NGRAM",
            "2.88x` NGRAM",
            "31.7 KiB",
            "93.2%",
            "93.2-96.6%",
            "1/3 valid (`udiff_multi_64k`",
            "Wheel `eb0379d1...` (`1.2 MB`), `phase3_suffix_and_graph_receipt.json`",
            "pending an idle RTX PRO 6000 GPU",
            "pending idle LaunchPad GPU",
        ):
            self.check(forbidden not in readme, f"README contains retired/invalid claim: {forbidden!r}")

        def _parse_num(s: str) -> float:
            return float(s.replace(",", ""))

        def _check_rel(pub: float, actual: float, rel_tol: float, label: str) -> None:
            if actual == 0.0:
                self.check(abs(pub) <= 1e-6, f"README {label}: published={pub} vs actual=0")
                return
            err = abs(pub - actual) / abs(actual)
            self.check(err <= rel_tol, f"README {label}: published={pub} vs recomputed={actual:.6f} (rel_err={err*100:.3f}% > {rel_tol*100:.2f}%)")

        def _find_table_row(prefix_sub: str, second_sub: str = "") -> list[str]:
            for ln in lines:
                if ln.startswith("|") and prefix_sub in ln and (not second_sub or second_sub in ln):
                    return [c.strip() for c in ln.strip().strip("|").split("|")]
            self.failures.append(f"README missing table row matching {prefix_sub!r} / {second_sub!r}")
            return []

        # 3. Structured cell-by-cell verification: Phase 3 & Phase 6 clean-wheel AOT gates (prose + tables)
        p3_ops = int(self.computed.get("p3_aot_ops") or 28)
        p3_passed = int(self.computed.get("p3_pytest_passed") or 105)
        p6w = self.computed.get("p6_wheel") or {}
        p6_ops = int(p6w.get("aot_op_count") or 38)
        p6_combined = int(p6w.get("combined_passed") or 311)
        p6_g1a = int(p6w.get("g1a_passed") or 250)
        p6_g1b = int(p6w.get("g1b_passed") or 57)
        p6_g2 = int(p6w.get("g2_passed") or 4)
        p6_sha12 = str(p6w.get("wheel_sha256") or "")[:12]

        # Check Phase 3 prose & table occurrences
        m_p3_prose = re.search(
            r"phase3_suffix_and_graph_receipt\.json`,\s*wheel SHA `([0-9a-f]{12})\.\.\.`[^\n]*?records `(\d+)/(\d+)`\s+SM120a GPU tests passing[^\n]*?`(\d+)`\s+AOT\s+operators",
            readme,
        )
        self.check(m_p3_prose is not None, "README missing Phase 3 clean-wheel prose citation")
        if m_p3_prose:
            self.check(
                m_p3_prose.group(1) == self.computed.get("p3_wheel_sha", "")[:12],
                f"README Phase 3 prose wheel SHA drift: {m_p3_prose.group(1)}",
            )
            self.check(
                int(m_p3_prose.group(2)) == p3_passed and int(m_p3_prose.group(3)) == p3_passed,
                f"README Phase 3 prose pytest count mismatch: {m_p3_prose.group(2)}/{m_p3_prose.group(3)} vs {p3_passed}",
            )
            self.check(
                int(m_p3_prose.group(4)) == p3_ops,
                f"README Phase 3 AOT op count drift: published={m_p3_prose.group(4)} vs receipt={p3_ops}",
            )
        p3_gate_row = _find_table_row("Local Phase 3 Wheel AOT Gate")
        if p3_gate_row:
            m_py = re.search(r"`(\d+)/(\d+)`\s+pytest PASS", p3_gate_row[2])
            self.check(m_py is not None and int(m_py.group(1)) == p3_passed and int(m_py.group(2)) == p3_passed, f"README Phase 3 pytest count mismatch: {p3_gate_row[2]}")
            m_p3_ops = re.search(r"`(\d+)`\s+AOT\s+ops", p3_gate_row[2])
            self.check(m_p3_ops is not None and int(m_p3_ops.group(1)) == p3_ops, f"README Phase 3 AOT op count drift: {p3_gate_row[2]}")
            self.check(self.computed.get("p3_wheel_sha", "")[:8] in p3_gate_row[2], f"README Phase 3 wheel SHA mismatch: {p3_gate_row[2]}")

        # Check Phase 6 clean-wheel prose & table occurrences
        m_p6_prose = re.search(
            r"phase6_clean_wheel_aot_receipt\.json`,\s*wheel SHA `([0-9a-f]{12})\.\.\.`[^\n]*?certifies `(\d+)`\s+AOT\s+operators[^\n]*?with `(\d+)/(\d+)`\s+tests passing",
            readme,
        )
        self.check(m_p6_prose is not None, "README missing Phase 6 clean-wheel prose citation")
        if m_p6_prose:
            self.check(m_p6_prose.group(1) == p6_sha12, f"README Phase 6 prose wheel SHA drift: {m_p6_prose.group(1)} vs {p6_sha12}")
            self.check(int(m_p6_prose.group(2)) == p6_ops, f"README Phase 6 AOT op count drift: published={m_p6_prose.group(2)} vs receipt={p6_ops}")
            self.check(
                int(m_p6_prose.group(3)) == p6_combined and int(m_p6_prose.group(4)) == p6_combined,
                f"README Phase 6 prose pytest count drift: {m_p6_prose.group(3)}/{m_p6_prose.group(4)} vs {p6_combined}",
            )
        p6_gate_row = _find_table_row("Post-Audit Phase 6 Wheel AOT Gate")
        if p6_gate_row:
            self.check("MITNC-1.0" in p6_gate_row[1], f"README Phase 6 gate missing MITNC-1.0: {p6_gate_row[1]}")
            m_p6_py = re.search(
                r"`(\d+)/(\d+)`\s+pytest PASS\s*\(`(\d+)/(\d+)`\s+SGLang `py3\.12`[^)]*\+\s*`(\d+)/(\d+)`\s+guards/validators\s*\+\s*`(\d+)/(\d+)`\s+vLLM `py3\.14`[^;]*;\s*`(\d+)`\s+AOT\s+ops,\s*wheel `([0-9a-f]{12})\.\.\.`\)",
                p6_gate_row[2],
            )
            self.check(m_p6_py is not None, f"README Phase 6 gate cell parse failed: {p6_gate_row[2]}")
            if m_p6_py:
                self.check(int(m_p6_py.group(1)) == p6_combined and int(m_p6_py.group(2)) == p6_combined, f"README Phase 6 combined pytest count drift: {m_p6_py.group(1)}/{m_p6_py.group(2)} vs {p6_combined}")
                self.check(int(m_p6_py.group(3)) == p6_g1a and int(m_p6_py.group(4)) == p6_g1a, f"README Phase 6 Gate 1a count drift: {m_p6_py.group(3)}/{m_p6_py.group(4)} vs {p6_g1a}")
                self.check(int(m_p6_py.group(5)) == p6_g1b and int(m_p6_py.group(6)) == p6_g1b, f"README Phase 6 Gate 1b count drift: {m_p6_py.group(5)}/{m_p6_py.group(6)} vs {p6_g1b}")
                self.check(int(m_p6_py.group(7)) == p6_g2 and int(m_p6_py.group(8)) == p6_g2, f"README Phase 6 Gate 2 count drift: {m_p6_py.group(7)}/{m_p6_py.group(8)} vs {p6_g2}")
                self.check(int(m_p6_py.group(9)) == p6_ops, f"README Phase 6 AOT op count drift: published={m_p6_py.group(9)} vs receipt={p6_ops}")
                self.check(m_p6_py.group(10) == p6_sha12, f"README Phase 6 table wheel SHA drift: {m_p6_py.group(10)} vs {p6_sha12}")
            self.check("phase6_clean_wheel_aot_receipt.json" in p6_gate_row[4], f"README Phase 6 gate missing receipt filename: {p6_gate_row[4]}")

        # 4. Structured cell-by-cell verification: Five-Engine Muse Table (p1, Panel L excl1 weighted, 233K T4B=0 attribution)
        lf = self.computed.get("lf") or {}
        if "bw_t4b1" in lf:
            row_specs = [
                ("default `T4B=1`", "bw_t4b1"),
                ("exact-BF16 `T4B=0`", "bw_t4b0"),
                ("Meta muse-inference", "meta"),
                ("`vLLM` (`0.36.0rc1`)", "vllm"),
                ("Default `cutlass`", "stock_sglang"),
                ("Tuned: `cutedsl`", "tuned_sglang"),
                ("`llama.cpp` (`Q4_K`", "llama"),
            ]
            for pat, lk in row_specs:
                cells = _find_table_row(pat)
                if len(cells) < 5:
                    continue
                m_p1 = re.search(r"`([\d,]+\.\d+)\s+tok/s`", cells[1])
                self.check(m_p1 is not None, f"README Muse row {lk}: missing p1")
                if m_p1:
                    self.check_close(_parse_num(m_p1.group(1)), round(lf[lk]["p1"], 1), 0.1, f"README Muse {lk} p1")
                m_wtd = re.match(r"^\*\*`([\d,]+\.\d+)`\*\*|^`([\d,]+\.\d+)`", cells[2])
                self.check(m_wtd is not None, f"README Muse row {lk}: missing Panel L weighted")
                if m_wtd:
                    pub_w = _parse_num(m_wtd.group(1) or m_wtd.group(2))
                    self.check_close(pub_w, round(lf[lk]["L_edit_panel_low"]["wtd_excl1"], 1), 0.1, f"README Muse {lk} Panel L wtd_excl1")
                if lk == "bw_t4b1":
                    self.check("230.0" not in cells[4], "README T4B=1 row must not misattribute 230.0 tok/s (t4b=0)")
                elif lk == "bw_t4b0":
                    self.check("230.0 tok/s" in cells[4] and "211.7 tok/s" in cells[4], "README T4B=0 row must carry both 230.0 and 211.7 tok/s")

        # 5. Structured cell-by-cell verification: Synthetic Multi-Format Coding Diffs (catches 1,367.4 / 2.20x / 7.48x / +90.9 ms drift!)
        muse_diff = self.computed.get("muse_diff") or {}
        if "bw_shadow" in muse_diff:
            sh, rw, sgl, mt, vl = (
                muse_diff["bw_shadow"],
                muse_diff["bw_raw"],
                muse_diff["stock_sglang"],
                muse_diff["meta_inf"],
                muse_diff["stock_vllm"],
            )
            s7 = {"json_edit_4k", "json_edit_32k", "json_str_replace_32k", "sr_multi_4k", "sr_multi_32k", "sr_module_32k", "codex_apply_patch_32k"}

            def _wtd_sub(arm_m: dict, names: set[str]) -> float:
                rs = [arm_m["runs_by_name"][n] for n in names]
                return sum(max(int(r["completion_tokens"]) - 1, 0) for r in rs) / sum(float(r["gen_s"]) for r in rs)

            w7_sh, w7_sgl = _wtd_sub(sh, s7), _wtd_sub(sgl, s7)
            row_m_sh = _find_table_row("`Muse-Glimmer-1.5`", "BW Shadow")
            if len(row_m_sh) >= 7:
                # Column 2: JSON Raw / Shadow
                m_j = re.search(r"`([\d,]+\.\d+)`\s*/\s*\*\*`([\d,]+\.\d+)`\*\*", row_m_sh[2])
                self.check(m_j is not None, f"README Muse Shadow JSON cell parse failed: {row_m_sh[2]}")
                if m_j:
                    self.check_close(_parse_num(m_j.group(1)), round(rw["json_w"], 1), 0.1, "README Muse Raw json_w")
                    self.check_close(_parse_num(m_j.group(2)), round(sh["json_w"], 1), 0.1, "README Muse Shadow json_w")
                # Column 4: 7/7 wtd 1,367.4 vs 621.8 Stock = 2.20x
                m_7 = re.search(r"`7/7`\s+wtd\s+`([\d,]+\.\d+)`\s+vs\s+`([\d,]+\.\d+)`\s+Stock\s+=\s+`([\d.]+)x`", row_m_sh[4])
                self.check(m_7 is not None, f"README Muse Shadow 7/7 wtd parse failed: {row_m_sh[4]}")
                if m_7:
                    self.check_close(_parse_num(m_7.group(1)), round(w7_sh, 1), 0.1, "README Muse 7/7 wtd Shadow")
                    self.check_close(_parse_num(m_7.group(2)), round(w7_sgl, 1), 0.1, "README Muse 7/7 wtd Stock")
                    _check_rel(float(m_7.group(3)), w7_sh / w7_sgl, 0.002, "README Muse 7/7 ratio vs Stock")
                # Column 6: JSON ratios (2.35x Stock / 2.98x vLLM / 1.796x Raw) & TTFT delta (+56.7 ms)
                m_jr = re.search(r"`([\d.]+)x`\s+Stock\s*/\s*`([\d.]+)x`\s+vLLM\s*/\s*`([\d.]+)x`\s+Raw", row_m_sh[6])
                self.check(m_jr is not None, f"README Muse JSON ratios parse failed: {row_m_sh[6]}")
                if m_jr:
                    _check_rel(float(m_jr.group(1)), sh["json_w"] / sgl["json_w"], 0.002, "README Muse JSON vs Stock")
                    _check_rel(float(m_jr.group(2)), sh["json_w"] / vl["json_w"], 0.002, "README Muse JSON vs vLLM")
                    _check_rel(float(m_jr.group(3)), sh["json_w"] / rw["json_w"], 0.002, "README Muse JSON vs Raw")
                m_ttft = re.search(r"JSON mean TTFT `([+-][\d.]+)\s+ms` vs Raw", row_m_sh[6])
                self.check(m_ttft is not None, f"README Muse TTFT parse failed: {row_m_sh[6]}")
                if m_ttft:
                    self.check_close(float(m_ttft.group(1)), sh["json_ttft_mean_ms"] - rw["json_ttft_mean_ms"], 0.15, "README Muse JSON TTFT delta")

        dense_diffs = self.computed.get("dense_diffs") or {}
        if "agentic_diffs/qwen3-32b-nvfp4_sglang.json" in dense_diffs:
            q32s = dense_diffs["agentic_diffs/qwen3-32b-nvfp4_sglang.json"]
            ar32, ng32, rw32, sh32 = q32s["arms"]["stock_ar"], q32s["arms"]["stock_ngram"], q32s["arms"]["bw_raw_suffix"], q32s["arms"]["bw_shadow_suffix"]
            s2 = {"json_edit_4k", "json_str_replace_32k"}
            w2_sh = sum(max(int(sh32["runs_by_name"][n]["completion_tokens"]) - 1, 0) for n in s2) / sum(float(sh32["runs_by_name"][n]["gen_s"]) for n in s2)
            w2_ng = sum(max(int(ng32["runs_by_name"][n]["completion_tokens"]) - 1, 0) for n in s2) / sum(float(ng32["runs_by_name"][n]["gen_s"]) for n in s2)
            row_q32s = _find_table_row("`nvidia/Qwen3-32B-NVFP4` (SGLang `34.8K`)")
            if len(row_q32s) >= 7:
                m_2t = re.search(r"valid 2-task pair `([\d,]+\.\d+)` vs `([\d,]+\.\d+)` NGRAM = `([\d.]+)x`", row_q32s[6])
                self.check(m_2t is not None, f"README Qwen3-32B SGLang 2-task pair parse failed: {row_q32s[6]}")
                if m_2t:
                    self.check_close(_parse_num(m_2t.group(1)), round(w2_sh, 1), 0.1, "README Qwen3-32B SGLang 2-task Shadow")
                    self.check_close(_parse_num(m_2t.group(2)), round(w2_ng, 1), 0.1, "README Qwen3-32B SGLang 2-task NGRAM")
                    _check_rel(float(m_2t.group(3)), w2_sh / w2_ng, 0.002, "README Qwen3-32B SGLang 2-task ratio vs NGRAM")
                m_t = re.search(r"JSON mean TTFT `([+-][\d.]+)\s+ms` vs Raw", row_q32s[6])
                self.check(m_t is not None, f"README Qwen3-32B SGLang TTFT parse failed: {row_q32s[6]}")
                if m_t:
                    self.check_close(float(m_t.group(1)), q32s["json_ttft_delta_ms"], 0.15, "README Qwen3-32B SGLang JSON TTFT delta")

        if "agentic_diffs/qwen3-32b-nvfp4_vllm.json" in dense_diffs:
            q32v = dense_diffs["agentic_diffs/qwen3-32b-nvfp4_vllm.json"]
            row_q32v = _find_table_row("`nvidia/Qwen3-32B-NVFP4` (vLLM `34.8K`)")
            if len(row_q32v) >= 7:
                m_t = re.search(r"JSON mean TTFT `([+-][\d.]+)\s+ms` vs Raw", row_q32v[6])
                self.check(m_t is not None, f"README Qwen3-32B vLLM TTFT parse failed: {row_q32v[6]}")
                if m_t:
                    self.check_close(float(m_t.group(1)), q32v["json_ttft_delta_ms"], 0.15, "README Qwen3-32B vLLM JSON TTFT delta")

        if "agentic_diffs/qwen3.5-9b-nvfp4_sglang.json" in dense_diffs:
            q35s = dense_diffs["agentic_diffs/qwen3.5-9b-nvfp4_sglang.json"]
            rw35, sh35 = q35s["arms"]["bw_raw_suffix"], q35s["arms"]["bw_shadow_suffix"]
            s2 = {"json_edit_4k", "json_str_replace_64k"}
            w2_sh = sum(max(int(sh35["runs_by_name"][n]["completion_tokens"]) - 1, 0) for n in s2) / sum(float(sh35["runs_by_name"][n]["gen_s"]) for n in s2)
            w2_rw = sum(max(int(rw35["runs_by_name"][n]["completion_tokens"]) - 1, 0) for n in s2) / sum(float(rw35["runs_by_name"][n]["gen_s"]) for n in s2)
            row_q35s = _find_table_row("`AxionML/Qwen3.5-9B-NVFP4` (SGLang `73.0K`)")
            if len(row_q35s) >= 7:
                self.check("`0/3` valid" in row_q35s[3], f"README Qwen3.5-9B SGLang SR cell must disclose 0/3 valid: {row_q35s[3]}")
                m_2t = re.search(r"valid 2-task pair `([\d,]+\.\d+)` vs `([\d,]+\.\d+)` Raw = `([\d.]+)x`", row_q35s[6])
                self.check(m_2t is not None, f"README Qwen3.5-9B SGLang 2-task parse failed: {row_q35s[6]}")
                if m_2t:
                    self.check_close(_parse_num(m_2t.group(1)), round(w2_sh, 1), 0.1, "README Qwen3.5-9B SGLang 2-task Shadow")
                    self.check_close(_parse_num(m_2t.group(2)), round(w2_rw, 1), 0.1, "README Qwen3.5-9B SGLang 2-task Raw")
                    _check_rel(float(m_2t.group(3)), w2_sh / w2_rw, 0.002, "README Qwen3.5-9B SGLang 2-task ratio vs Raw")
                m_t = re.search(r"JSON mean TTFT `([+-][\d.]+)\s+ms` vs Raw", row_q35s[6])
                self.check(m_t is not None, f"README Qwen3.5-9B SGLang TTFT parse failed: {row_q35s[6]}")
                if m_t:
                    self.check_close(float(m_t.group(1)), q35s["json_ttft_delta_ms"], 0.15, "README Qwen3.5-9B SGLang JSON TTFT delta")
            # Also verify disclosure prose range (+1.3 ms to +90.9 ms)
            m_prose_ttft = re.search(r"range from `([+-][\d.]+)\s+ms`.*to `([+-][\d.]+)\s+ms`", readme)
            self.check(m_prose_ttft is not None, "README missing Shadow-minus-Raw TTFT range in prose")
            if m_prose_ttft:
                self.check_close(float(m_prose_ttft.group(1)), dense_diffs["agentic_diffs/qwen3-32b-nvfp4_sglang.json"]["json_ttft_delta_ms"], 0.15, "README prose min TTFT delta")
                self.check_close(float(m_prose_ttft.group(2)), q35s["json_ttft_delta_ms"], 0.15, "README prose max TTFT delta")

        if "agentic_diffs/qwen3.5-9b-nvfp4_vllm.json" in dense_diffs:
            q35v = dense_diffs["agentic_diffs/qwen3.5-9b-nvfp4_vllm.json"]
            ar_v, st_v, rw_v, sh_v = q35v["arms"]["stock_ar"], q35v["arms"]["stock_suffix"], q35v["arms"]["bw_raw_suffix"], q35v["arms"]["bw_shadow_suffix"]
            row_q35v = _find_table_row("`AxionML/Qwen3.5-9B-NVFP4` (vLLM `73.0K`)")
            if len(row_q35v) >= 7:
                self.check("`0/3` valid across all 4 arms" in row_q35v[4], f"README Qwen3.5-9B vLLM udiff must state 0/3 valid: {row_q35v[4]}")
                m_vr = re.search(r"`([\d.]+)x`\s+MRV2\s*/\s*`([\d.]+)x`\s+Raw", row_q35v[6])
                self.check(m_vr is not None, f"README Qwen3.5-9B vLLM JSON ratios parse failed: {row_q35v[6]}")
                if m_vr:
                    _check_rel(float(m_vr.group(1)), sh_v["json_w"] / st_v["json_w"], 0.002, "README Qwen3.5-9B vLLM JSON vs MRV2")
                    _check_rel(float(m_vr.group(2)), sh_v["json_w"] / rw_v["json_w"], 0.002, "README Qwen3.5-9B vLLM JSON vs Raw")
                m_mv = re.search(r"`json_str_replace_64k`\s+`([\d,]+\.\d+)`\s+vs\s+`([\d,]+\.\d+)`\s+AR\s+=\s+\*\*`([\d.]+)x`\*\*", row_q35v[6])
                self.check(m_mv is not None, f"README Qwen3.5-9B vLLM mutually valid AR parse failed: {row_q35v[6]}")
                if m_mv:
                    r_ar_m = float(ar_v["runs_by_name"]["json_str_replace_64k"]["decode_tps"])
                    r_sh_m = float(sh_v["runs_by_name"]["json_str_replace_64k"]["decode_tps"])
                    _check_rel(float(m_mv.group(3)), r_sh_m / r_ar_m, 0.002, "README Qwen3.5-9B vLLM mutually valid AR ratio")
                m_t = re.search(r"JSON mean TTFT `([+-][\d.]+)\s+ms` vs Raw", row_q35v[6])
                self.check(m_t is not None, f"README Qwen3.5-9B vLLM TTFT parse failed: {row_q35v[6]}")
                if m_t:
                    self.check_close(float(m_t.group(1)), q35v["json_ttft_delta_ms"], 0.15, "README Qwen3.5-9B vLLM JSON TTFT delta")

        # 5b. Enforce ALL live-revalidated Qwen & Muse strict-valid totals in README (table cells + footnote)
        dsc = self.computed.get("dense_strict_counts") or {}
        if "agentic_diffs/qwen3.5-9b-nvfp4_vllm.json" in dsc:
            c35v = dsc["agentic_diffs/qwen3.5-9b-nvfp4_vllm.json"]
            exp_spec = c35v["bw_shadow_suffix"]["total9"]
            exp_ar = c35v["stock_ar"]["total9"]
            row_q35v = _find_table_row("`AxionML/Qwen3.5-9B-NVFP4` (vLLM `73.0K`)")
            if len(row_q35v) >= 7:
                m_st = re.search(r"strict total `(\d+)/9` on Suffix/Raw/Shadow \(`(\d+)/9` AR\)", row_q35v[6])
                self.check(m_st is not None, f"README Qwen3.5-9B vLLM strict total parse failed: {row_q35v[6]}")
                if m_st:
                    self.check(int(m_st.group(1)) == exp_spec, f"README Qwen3.5-9B vLLM strict total drift: {m_st.group(1)}/9 vs {exp_spec}/9")
                    self.check(int(m_st.group(2)) == exp_ar, f"README Qwen3.5-9B vLLM AR strict total drift: {m_st.group(2)}/9 vs {exp_ar}/9")
                m_ud = re.search(r"`(\d+)/3` valid across all 4 arms", row_q35v[4])
                self.check(m_ud is not None and int(m_ud.group(1)) == c35v["bw_shadow_suffix"]["udiff"], f"README Qwen3.5-9B vLLM udiff valid mismatch: {row_q35v[4]}")
            m_fn = re.search(r"reducing `Qwen3\.5-9B vLLM` strict totals to `(\d+)/9` on Suffix/Raw/Shadow and `(\d+)/9` on AR", readme)
            self.check(m_fn is not None, "README disclosure missing Qwen3.5-9B vLLM strict totals")
            if m_fn:
                self.check(int(m_fn.group(1)) == exp_spec, f"README footnote Qwen3.5-9B vLLM strict total drift: {m_fn.group(1)}/9 vs {exp_spec}/9")
                self.check(int(m_fn.group(2)) == exp_ar, f"README footnote Qwen3.5-9B vLLM AR strict total drift: {m_fn.group(2)}/9 vs {exp_ar}/9")
        if "agentic_diffs/qwen3-32b-nvfp4_vllm.json" in dsc:
            c32v = dsc["agentic_diffs/qwen3-32b-nvfp4_vllm.json"]
            row_q32v = _find_table_row("`nvidia/Qwen3-32B-NVFP4` (vLLM `34.8K`)")
            if len(row_q32v) >= 7:
                m_c32 = re.search(r"only `(\d+)/9` valid edits vs Stock Suffix `(\d+)/9`", row_q32v[6])
                self.check(m_c32 is not None, f"README Qwen3-32B vLLM valid counts parse failed: {row_q32v[6]}")
                if m_c32:
                    self.check(int(m_c32.group(1)) == c32v["bw_shadow_suffix"]["total9"], f"README Qwen3-32B vLLM shadow valid drift: {m_c32.group(1)}/9")
                    self.check(int(m_c32.group(2)) == c32v["stock_suffix"]["total9"], f"README Qwen3-32B vLLM stock valid drift: {m_c32.group(2)}/9")
        if "agentic_diffs/qwen3.5-9b-nvfp4_sglang.json" in dsc:
            c35s = dsc["agentic_diffs/qwen3.5-9b-nvfp4_sglang.json"]
            row_q35s = _find_table_row("`AxionML/Qwen3.5-9B-NVFP4` (SGLang `73.0K`)")
            if len(row_q35s) >= 7:
                m_sr = re.search(r"\(`(\d+)/3` valid\)", row_q35s[3])
                self.check(m_sr is not None and int(m_sr.group(1)) == c35s["bw_shadow_suffix"]["sr"], f"README Qwen3.5-9B SGLang SR valid mismatch: {row_q35s[3]}")

        # 5c. Enforce EVERY concurrent batch wall time & wall speedup cell in README (prose + all 5 rows)
        bwalls = self.computed.get("batch_walls") or {}
        if "600W c=16 3.8K" in bwalls:
            b600 = bwalls["600W c=16 3.8K"]
            m_bp = re.search(
                r"total batch wall time \(`([\d.]+)s` vs `([\d.]+)s` SGLang `([\d.]+)x`, `([\d.]+)s` vLLM `([\d.]+)x`, `([\d.]+)s` TRT-EdgeLLM `([\d.]+)x`, `([\d.]+)s` Meta `([\d.]+)x`\)",
                readme,
            )
            self.check(m_bp is not None, "README missing 600W c=16 batch wall time prose summary")
            if m_bp:
                self.check_close(float(m_bp.group(1)), b600["Ours(K8)"], 0.015, "README batch prose Ours wall_s")
                for grp_s, grp_x, eng in ((2, 3, "SGLang"), (4, 5, "vLLM"), (6, 7, "TRT-Edge"), (8, 9, "Meta")):
                    self.check_close(float(m_bp.group(grp_s)), b600[eng], 0.015, f"README batch prose {eng} wall_s")
                    _check_rel(float(m_bp.group(grp_x)), b600[eng] / b600["Ours(K8)"], 0.002, f"README batch prose {eng} speedup")
        batch_row_specs = [
            ("`300 W`, `c=4` @ `3.8K`", "300W c=4  3.8K", [("vLLM", "`vLLM`"), ("Meta", "Meta"), ("llama_nocache", "`llama.cpp`")]),
            ("`300 W`, `c=16` @ `3.8K`", "300W c=16 3.8K", [("SGLang", "SGLang"), ("vLLM", "`vLLM`"), ("llama_nocache", "`llama.cpp`")]),
            ("`300 W`, `c=16` @ `29.2K`", "300W c=16 29.2K", [("vLLM", "`vLLM`"), ("Meta", "Meta"), ("llama_nocache", "`llama.cpp`")]),
            ("`600 W`, `c=16` @ `3.8K`", "600W c=16 3.8K", [("SGLang", "SGLang"), ("vLLM", "`vLLM`"), ("llama_nocache", "`llama.cpp`")]),
            ("`600 W`, `c=16` @ `29.2K`", "600W c=16 29.2K", [("vLLM", "`vLLM`"), ("Meta", "Meta")]),
        ]
        for row_pat, bkey, eng_specs in batch_row_specs:
            if bkey not in bwalls:
                continue
            bm = bwalls[bkey]
            cells = _find_table_row(row_pat)
            if len(cells) < 8:
                continue
            m_ours = re.search(r"\*\*`([\d.]+)s`\*\*", cells[1])
            self.check(m_ours is not None, f"README batch row {bkey}: missing Ours wall_s")
            if m_ours:
                self.check_close(float(m_ours.group(1)), bm["Ours(K8)"], 0.015, f"README batch {bkey} Ours wall_s")
            for eng, label_re in eng_specs:
                m_x = re.search(r"`([\d.]+)x`\s+" + re.escape(label_re), cells[7])
                self.check(m_x is not None, f"README batch {bkey}: missing {eng} speedup in {cells[7]}")
                if m_x:
                    _check_rel(float(m_x.group(1)), bm[eng] / bm["Ours(K8)"], 0.002, f"README batch {bkey} {eng} speedup")

        # 5d. Enforce KV capacity token counts & ratios directly from raw attention receipts
        kvc = self.computed.get("kv_caps") or {}
        if "universal_nvfp4_attn/qwen3_32b_plugin_full_nvfp4_kv.json" in kvc:
            q32_bf = kvc["universal_nvfp4_attn/qwen3_32b_stock_bf16_kv.json"]
            q32_fp8 = kvc["universal_nvfp4_attn/qwen3_32b_stock_auto_fp8_kv.json"]
            q32_fp4 = kvc["universal_nvfp4_attn/qwen3_32b_plugin_full_nvfp4_kv.json"]
            row_a32 = _find_table_row("`nvidia/Qwen3-32B-NVFP4` (`D=128, GQA=8`")
            if len(row_a32) >= 2:
                m_kv = re.search(r"BF16 `([\d,]+)` -> FP8 `([\d,]+)` -> \*\*NVFP4 `([\d,]+)` \(`([\d.]+)x` BF16\)\*\*", row_a32[1])
                self.check(m_kv is not None, f"README Qwen3-32B KV cap parse failed: {row_a32[1]}")
                if m_kv:
                    self.check(int(m_kv.group(1).replace(",", "")) == q32_bf, f"README Qwen3-32B BF16 KV cap drift: {m_kv.group(1)}")
                    self.check(int(m_kv.group(2).replace(",", "")) == q32_fp8, f"README Qwen3-32B FP8 KV cap drift: {m_kv.group(2)}")
                    self.check(int(m_kv.group(3).replace(",", "")) == q32_fp4, f"README Qwen3-32B NVFP4 KV cap drift: {m_kv.group(3)}")
                    _check_rel(float(m_kv.group(4)), q32_fp4 / q32_bf, 0.002, "README Qwen3-32B KV cap ratio")
        if "universal_nvfp4_attn/qwen38_27b_plugin_full_nvfp4_kv.json" in kvc:
            q38_bf = kvc["universal_nvfp4_attn/qwen38_27b_stock_bf16_kv.json"]
            q38_fp4 = kvc["universal_nvfp4_attn/qwen38_27b_plugin_full_nvfp4_kv.json"]
            row_a38 = _find_table_row("`nvidia/Qwen3.8-27B-NVFP4` (`D=256, GQA=6`")
            if len(row_a38) >= 2:
                m_kv = re.search(r"BF16 `([\d,]+)` -> \*\*NVFP4 `([\d,]+)` \(`([\d.]+)x` BF16\)\*\*", row_a38[1])
                self.check(m_kv is not None, f"README Qwen3.8-27B KV cap parse failed: {row_a38[1]}")
                if m_kv:
                    self.check(int(m_kv.group(1).replace(",", "")) == q38_bf, f"README Qwen3.8-27B BF16 KV cap drift: {m_kv.group(1)}")
                    self.check(int(m_kv.group(2).replace(",", "")) == q38_fp4, f"README Qwen3.8-27B NVFP4 KV cap drift: {m_kv.group(2)}")
                    _check_rel(float(m_kv.group(3)), q38_fp4 / q38_bf, 0.002, "README Qwen3.8-27B KV cap ratio")

        # 5e. Cross-check D128 static SMEM bytes (31,744 B / 31.0 KiB) directly against CUDA kernel source
        attn_cuh_path = os.path.join(REPO_ROOT, "csrc", "kernels", "sm120_nvfp4_nope_attn.cuh")
        if os.path.exists(attn_cuh_path):
            cuh = open(attn_cuh_path, encoding="utf-8").read()
            m_bn = re.search(r"sm120_nvfp4_nope_decode_kernel.*?constexpr uint32_t BN = (\d+)u;.*?constexpr uint32_t STAGES = (\d+)u;", cuh, re.S)
            m_ms = re.search(r"struct MainSmem \{[^}]*sK\[STAGES\]\[BN\]\[(\d+)\];[^}]*sV\[STAGES\]\[BN\]\[(\d+)\];[^}]*sSFK\[STAGES\]\[BN\]\[(\d+)\];[^}]*sSFV\[STAGES\]\[BN\]\[(\d+)\];[^}]*sV_dq\[(\d+)\]\[(\d+)\]\[(\d+)\];", cuh, re.S)
            self.check(m_bn is not None and m_ms is not None, "Failed to parse D128 MainSmem layout from sm120_nvfp4_nope_attn.cuh")
            if m_bn and m_ms:
                bn_v, st_v = int(m_bn.group(1)), int(m_bn.group(2))
                smem_bytes = st_v * bn_v * (int(m_ms.group(1)) + int(m_ms.group(2)) + int(m_ms.group(3)) + int(m_ms.group(4))) + int(m_ms.group(5)) * int(m_ms.group(6)) * int(m_ms.group(7))
                smem_kib = smem_bytes / 1024.0
                smem_hits = re.findall(r"`([\d.]+)\s*KiB`\s*/\s*`([\d,]+)\s*B`", readme)
                self.check(len(smem_hits) >= 2, f"README expected >=2 D128 static SMEM KiB/B mentions, found {smem_hits}")
                for kib_s, b_s in smem_hits:
                    self.check(int(b_s.replace(",", "")) == smem_bytes, f"README static SMEM bytes drift: published={b_s} vs kernel={smem_bytes}")
                    self.check_close(float(kib_s), smem_kib, 0.05, "README static SMEM KiB drift")

        # 6. Cross-check vllm-rs TTFT underlying ms AND % deltas, canonical US ratios, VRAM GiB delta, M128 e2e, cache breakdown, op counts, Phase 6 MB
        rustfe = self.computed.get("rustfe_ttft") or {}
        if "qwen3.5-9b" in rustfe:
            st_ms, pl_ms, pct = rustfe["qwen3.5-9b"]
            row_r9 = _find_table_row("`AxionML/Qwen3.5-9B-NVFP4`", "w4a4_gemm_prequant")
            if len(row_r9) >= 6:
                m_r = re.search(r"Stock vLLM `([\d.]+)\s*->\s*([\d.]+)\s*ms`\s*\(\*\*`([+-][\d.]+)%`\*\*", row_r9[5])
                self.check(m_r is not None, f"README Qwen3.5-9B vllm-rs TTFT parse failed: {row_r9[5]}")
                if m_r:
                    self.check_close(float(m_r.group(1)), round(st_ms, 1), 0.1, "README Qwen3.5-9B vllm-rs Stock TTFT ms")
                    self.check_close(float(m_r.group(2)), round(pl_ms, 1), 0.1, "README Qwen3.5-9B vllm-rs Plugin TTFT ms")
                    self.check_close(float(m_r.group(3)), round(pct, 1), 0.1, "README Qwen3.5-9B vllm-rs TTFT %")
        if "qwen3-32b" in rustfe:
            st_ms, pl_ms, pct = rustfe["qwen3-32b"]
            row_r32 = _find_table_row("`nvidia/Qwen3-32B-NVFP4`", "N=51200")
            if len(row_r32) >= 6:
                m_r = re.search(r"Stock vLLM `([\d.]+)\s*->\s*([\d.]+)\s*ms`\s*\(\*\*`([+-][\d.]+)%`\*\*", row_r32[5])
                self.check(m_r is not None, f"README Qwen3-32B vllm-rs TTFT parse failed: {row_r32[5]}")
                if m_r:
                    self.check_close(float(m_r.group(1)), round(st_ms, 1), 0.1, "README Qwen3-32B vllm-rs Stock TTFT ms")
                    self.check_close(float(m_r.group(2)), round(pl_ms, 1), 0.1, "README Qwen3-32B vllm-rs Plugin TTFT ms")
                    self.check_close(float(m_r.group(3)), round(pct, 1), 0.1, "README Qwen3-32B vllm-rs TTFT %")

        us = self.computed.get("us") or {}
        if "universal_suffix/qwen3-32b-nvfp4_sglang.json" in us and "long_k32" in us["universal_suffix/qwen3-32b-nvfp4_sglang.json"]:
            st32, bw32 = us["universal_suffix/qwen3-32b-nvfp4_sglang.json"]["long_k32"]
            row_u32 = _find_table_row("`nvidia/Qwen3-32B-NVFP4` (SGLang)")
            if len(row_u32) >= 5:
                m_k32 = re.search(r"matched `K=32`: `([\d.]+)` NGRAM / \*\*`([\d.]+)`\*\* \(\*\*`([\d.]+)x`\*\*", row_u32[4])
                self.check(m_k32 is not None, f"README Qwen3-32B SGLang K=32 parse failed: {row_u32[4]}")
                if m_k32:
                    _check_rel(float(m_k32.group(3)), bw32 / st32, 0.002, "README Qwen3-32B SGLang K=32 ratio")

        if "vram_gib_delta" in self.computed:
            self.check(f"{self.computed['vram_gib_delta']:.1f} GiB" in readme, "README missing 27.5 GiB delta")
        for req_tok in (
            "31.0 KiB",
            "`31` core operators",
            "`7` core operators",
            "`278` explicitly reported",
            "`10` stored `0`",
            "`228` were explicitly marked `cached_tokens_reported=False`",
            "Qwen3.8-27B",
            "Qwen3.6-27B",
            "4/4 -> 3/4",
            "2/4 -> 1/4",
            "echo_detected",
            "1,800",
            "4,035` vs `3,838`",
            "93.1%-96.6%",
        ):
            self.check(req_tok in readme, f"README missing required audit disclosure token: {req_tok!r}")
        m128_b = self.computed.get("m128_batched") or {}
        if "k16_e2e" in m128_b:
            e16_old, e16_new = m128_b["k16_e2e"]
            e8_old, e8_new = m128_b["k8_e2e"]
            self.check(f"{e16_old:.2f}" in readme and f"{e16_new:.2f}" in readme, "README missing M=128 K16 c=8 aggregate e2e")
            self.check(f"{e8_old:.2f}" in readme and f"{e8_new:.2f}" in readme, "README missing M=128 K8 c=16 aggregate e2e")
        p6_mb = self.computed.get("phase6_suffix_mb") or {}
        if "raw_us" in p6_mb:
            self.check(f"{p6_mb['raw_us']:.3f} us" in readme and f"{p6_mb['sh_us']:.3f} us" in readme, "README missing Phase 6 suffix microbench step latencies")
            self.check("phase6_suffix_microbench_receipt.json" in readme, "README missing phase6_suffix_microbench_receipt.json citation")


def verify_all(
    res_dir: str = DEFAULT_RES_DIR,
    readme_path: str = DEFAULT_README,
    *,
    check_readme: bool = True,
    quiet: bool = False,
) -> tuple[list[str], int]:
    ctx = VerifierContext(res_dir=res_dir, readme_path=readme_path, quiet=quiet)

    for rel in REQUIRED_RECEIPTS:
        ctx.check(os.path.exists(os.path.join(res_dir, rel)), f"Missing required receipt: benchmarks/results/{rel}")

    ctx.log("\n================ 1. FIVE-ENGINE MATRIX & PHASE 3 COMBINED (600 W) ================")
    lf_map = {
        "bw_t4b1": ctx.verify_lf_receipt("blackwell-nvfp4 (T4B=1 def)", "hybrid_spec/phase3_combined_t4b1_lf_600w.json"),
        "bw_t4b0": ctx.verify_lf_receipt("blackwell-nvfp4 (T4B=0 BF16)", "hybrid_spec/phase3_combined_t4b0_lf_600w.json"),
        "bw_t4b65": ctx.verify_lf_receipt("blackwell-nvfp4 (T4B_M65)", "hybrid_spec/phase3_combined_t4b65_lf_600w.json"),
        "tuned_sglang": ctx.verify_lf_receipt("Stock SGLang (Tuned)", "hybrid_spec/stock_sglang_tuned_lf_600w.json"),
        "stock_sglang": ctx.verify_lf_receipt("Stock SGLang (cutlass)", "hybrid_spec/stock_sglang_lf_600w.json"),
        "meta": ctx.verify_lf_receipt("Meta muse-inference", "hybrid_spec/muse_inference_lf_600w.json"),
        "vllm": ctx.verify_lf_receipt("vLLM 0.36.0rc1", "hybrid_spec/vllm_lf_600w.json"),
        "llama": ctx.verify_lf_receipt("llama.cpp (Q4_K)", "hybrid_spec/llama_cpp_lf_600w.json"),
    }
    ctx.computed["lf"] = lf_map

    ctx.log("\n================ 2. LONG-CONTEXT 233K, 224K QUARANTINE, QUALITY GATE & PHASE 3 WHEEL ================")
    c233_rows: dict[str, dict] = {}
    for label, rel, zc in (
        ("blackwell-nvfp4 (NVFP4 KV)", "phase3_combined_capacity_233k_600w.json", True),
        ("blackwell-nvfp4 (BF16 KV)", "phase3_combined_t4b0_233k_600w.json", True),
        ("blackwell-nvfp4 (T4B M>=65)", "phase3_combined_t4b65_233k_600w.json", True),
        ("Stock SGLang (Tuned)", "stock_sglang_tuned_233k_600w.json", True),
        ("Stock SGLang (cutlass)", "stock_sglang_233k_600w.json", True),
        ("Meta muse-inference", "shootout_muse_inf_600w.json", True),
        ("vLLM 0.36.0rc1", "shootout_vllm_600w_k16.json", True),
        ("llama.cpp (Q4_K)", "shootout_llama_600w_c1.json", False),
    ):
        cm = ctx.cell_map(rel, strict_zero_cache=zc)
        r = cm.get((1, "240k"))
        ctx.check(r is not None, f"{rel}: missing 233K c=1 row")
        if r:
            c233_rows[rel] = r
            ctx.log(
                f"  {label:<28s} | med={r['stream_med_tps']:6.2f} tok/s | ttft={r['ttft_med_s']:5.2f}s | "
                f"vram={r['vram_peak_mib']:7.1f} MiB | cached={r['max_cached_toks']}"
            )
    if "phase3_combined_t4b0_233k_600w.json" in c233_rows and "phase3_combined_capacity_233k_600w.json" in c233_rows:
        delta_mib = float(c233_rows["phase3_combined_t4b0_233k_600w.json"]["vram_peak_mib"]) - float(
            c233_rows["phase3_combined_capacity_233k_600w.json"]["vram_peak_mib"]
        )
        ctx.computed["vram_gib_delta"] = delta_mib / 1024.0

    # 224K edit: explicitly verified as quarantined (echo_detected=True)
    edit_224k = ctx.load_required("phase3_combined_t4b0_224k_edit_600w.json")
    if edit_224k:
        ctx.check(edit_224k.get("echo_detected") is True, "224k edit: expected quarantined echo_detected=True")
        ctx.check(int(edit_224k.get("prompt_tokens") or 0) >= 220000, "224k edit: prompt_tokens < 220000")
        ctx.log(
            f"  224K Codebase Edit           | QUARANTINED (echo_detected=True, ptok={edit_224k['prompt_tokens']}, ctok={edit_224k['completion_tokens']})"
        )

    qg = ctx.load_required("phase3_combined_capacity_quality_gate.json")
    if qg:
        ctx.check(qg.get("all_passed") is True, f"quality_gate: all_passed={qg.get('all_passed')}")
        gates = {g["name"]: g for g in (qg.get("gates") or [])}
        for gn in ("tool_calling_v1_responses", "python_execution", "niah_200k"):
            ctx.check(gn in gates and gates[gn].get("passed") is True, f"quality_gate: gate {gn} failed")
        if "tool_calling_v1_responses" in gates:
            ctx.check(gates["tool_calling_v1_responses"].get("leaked_atem") is False, "quality_gate: leaked_atem=True")
        if "niah_200k" in gates:
            niah = gates["niah_200k"]
            pt = int(niah.get("prompt_tokens") or 0)
            ctx.check(pt >= 200000, f"quality_gate niah_200k: prompt_tokens={pt} < 200000")
            found = niah.get("found") or {}
            ctx.check(len(found) == 3 and all(found.values()), f"quality_gate niah_200k: found={found}")
            ctx.log(f"  muse-capacity Quality Gate   | all_passed=True | tool=PASS | python_exec=PASS | NIAH=3/3@{pt}")

    srec = ctx.load_required("phase3_suffix_and_graph_receipt.json")
    if srec:
        ctx.check(srec.get("csrc_mounted") is False, "suffix receipt: csrc_mounted is not False")
        ctx.check(int(srec.get("aot_op_count") or 0) == 28, f"suffix receipt: expected aot_op_count=28, got {srec.get('aot_op_count')}")
        py_res = srec.get("clean_wheel_pytest") or {}
        ctx.check(py_res.get("passed") == 105 and py_res.get("failed") == 0, f"suffix receipt pytest: {py_res}")
        ctx.computed["p3_wheel_sha"] = str(srec.get("wheel_sha256") or "")
        ctx.computed["p3_aot_ops"] = int(srec.get("aot_op_count") or 0)
        ctx.computed["p3_pytest_passed"] = int(py_res.get("passed") or 0)
        for tag in ("64k", "256k"):
            sb = srec["suffix_benchmarks"][tag]
            ctx.log(
                f"  Phase 3 Suffix {tag:<4s}          | wheel={ctx.computed['p3_wheel_sha'][:8]} (105 tests, 28 ops) | "
                f"torch seed={sb['torch']['seed_med_ms']:.3f}ms ({sb['speedups']['torch_vs_py_seed_med_x']:.2f}x py) | "
                f"step={sb['torch']['sync_and_match_us_per_step']:.3f}us"
            )

    ctx.log("\n================ 3. CONCURRENT BATCH WALL TIME (ZERO-CACHE LLAMA.CPP VERIFIED) ================")
    mg_300 = {
        "Ours(K8)": ctx.cell_map("full_stack_300w_k8.json"),
        "Ours(K16)": ctx.cell_map("full_stack_300w_k16.json"),
        "SGLang": ctx.cell_map("ctl_post_300w.json"),
        "vLLM": ctx.cell_map("shootout_vllm_300w_k16.json"),
        "TRT-Edge": ctx.cell_map("shootout_trtedge_300w.json"),
        "Meta": ctx.cell_map("shootout_muse_inf_300w.json"),
        "llama_nocache": ctx.cell_map(
            "shootout_llama_300w_batch4k_nocache.json",
            "shootout_llama_300w_batch30k_nocache.json",
            strict_zero_cache=True,
        ),
    }
    mg_600 = {
        "Ours(K8)": ctx.cell_map("full_stack_600w_k8.json"),
        "Ours(K16)": ctx.cell_map("full_stack_600w_k16.json"),
        "SGLang": ctx.cell_map("ctl0_600w.json"),
        "vLLM": ctx.cell_map("shootout_vllm_600w_k16.json"),
        "TRT-Edge": ctx.cell_map("shootout_trtedge_600w.json"),
        "Meta": ctx.cell_map("shootout_muse_inf_600w.json"),
        "llama_nocache": ctx.cell_map("shootout_llama_600w_batch4k_nocache.json", strict_zero_cache=True),
    }
    batch_walls: dict[str, dict[str, float]] = {}
    for label, cmap, key in (
        ("300W c=4  3.8K", mg_300, (4, "4k")),
        ("300W c=16 3.8K", mg_300, (16, "4k")),
        ("300W c=16 29.2K", mg_300, (16, "30k")),
        ("600W c=16 3.8K", mg_600, (16, "4k")),
        ("600W c=16 29.2K", mg_600, (16, "30k")),
    ):
        ours = cmap["Ours(K8)"][key]["runs"][0]["wall_s"]
        ours_e2e = cmap["Ours(K8)"][key]["agg_e2e_tps"]
        bw_row: dict[str, float] = {"Ours(K8)": float(ours)}
        parts = [f"Ours={ours:.2f}s({ours_e2e:.1f}e2e)"]
        for eng in ("SGLang", "vLLM", "TRT-Edge", "Meta", "llama_nocache"):
            r = cmap[eng].get(key)
            if r:
                bw_row[eng] = float(r["runs"][0]["wall_s"])
            parts.append(f"{eng}=N/A" if not r else f"{eng}={r['runs'][0]['wall_s']:.2f}s({r['runs'][0]['wall_s']/ours:.2f}x)")
        batch_walls[label] = bw_row
        ctx.log(f"  {label:<16s} | " + " | ".join(parts))
    ctx.computed["batch_walls"] = batch_walls

    ctx.log("\n================ 4. PHASE 4 & 5C ZERO-OVERLAY DENSE NVFP4 MATRIX (23 RECEIPTS) ================")
    rustfe_ttft: dict[str, tuple[float, float, float]] = {}
    for rel in REQUIRED_RECEIPTS:
        if not rel.startswith("dense_model_matrix/"):
            continue
        res = ctx.verify_dense_matrix_receipt(
            rel,
            allow_upstream_oom=rel.endswith("mistral-medium-3.5-128b-nvfp4_sglang.json"),
            allow_encoder_skip=rel.endswith("nemotron-3.5-decision-8b-nvfp4_vllm_p5c.json"),
        )
        if rel.endswith("_vllm_rustfe.json") and res:
            c1 = (res.get("speedup_by_c") or {}).get("1") or {}
            st_ms = float(c1.get("stock_ttft_med_s", 0.0)) * 1000.0
            pl_ms = float(c1.get("plugin_ttft_med_s", 0.0)) * 1000.0
            if st_ms > 0:
                pct = (pl_ms / st_ms - 1.0) * 100.0
                if "qwen3.5-9b" in rel:
                    rustfe_ttft["qwen3.5-9b"] = (st_ms, pl_ms, pct)
                elif "qwen3-32b" in rel:
                    rustfe_ttft["qwen3-32b"] = (st_ms, pl_ms, pct)
    ctx.computed["rustfe_ttft"] = rustfe_ttft

    ctx.log("\n================ 5. PHASE 5A UNIVERSAL 256K SUFFIX MATRIX (9 RECEIPTS) ================")
    us_out: dict[str, Any] = {}
    for rel in REQUIRED_RECEIPTS:
        if rel.startswith("universal_suffix/"):
            us_out[rel] = ctx.verify_universal_suffix_receipt(rel)
    ctx.computed["us"] = us_out

    ctx.log("\n================ 6. PHASE 5B UNIVERSAL PTX 9.1 NVFP4 KV ATTENTION (10 RECEIPTS) ================")
    ctx.verify_universal_nvfp4_attn_receipts()

    ctx.log("\n================ 7. PHASE 6 SYNTHETIC CODING DIFFS, W4A4 M=65..128 & CLEAN WHEEL (16 RECEIPTS) ================")
    ctx.verify_phase6_agentic_diffs_and_m128()
    ctx.verify_phase6_microbench_receipt()
    ctx.verify_phase6_clean_wheel_receipt()

    ctx.log("\n================ 8. MICROBENCHMARKS, LOGIT PARITY, 300W SHA-256 & RTX 5090 ================")
    mb = ctx.load_required("t4a_v4_dual_model_microbench.json")
    if mb:
        for mname, mdata in mb["models"].items():
            r1 = next(r for r in mdata["rows"] if r["M"] == 1)
            r16 = next(r for r in mdata["rows"] if r["M"] == 16)
            ctx.log(
                f"  W4A4 {mname:<22s} | M=1 {r1['ours_ffn_us']:.1f}us ({r1['ours_ffn_gbps']:.1f} GB/s, "
                f"{r1['speedup_vs_cutlass']:.2f}x CUTLASS, {r1['speedup_vs_cutedsl']:.2f}x CuTe-DSL) | M=16 {r16['ours_ffn_us']:.1f}us"
            )
    q38_mb = ctx.load_required("qwen38_27b_layer0_microbench.json")
    if q38_mb:
        r1 = next(r for r in q38_mb["rows"] if r["M"] == 1)
        ctx.log(
            f"  W4A4 qwen3.8_27b_layer0     | M=1 {r1['ours_mlp_us']:.1f}us ({r1['ours_mlp_gbps']:.1f} GB/s, "
            f"{r1['speedup_vs_cutlass']:.2f}x CUTLASS, {r1['speedup_vs_cutedsl']:.2f}x CuTe-DSL)"
        )
    t4c = ctx.load_required("t4c_v2_microbench.json")
    if t4c:
        lm1 = next(r for r in t4c if r["name"] == "lm_head_full" and r["M"] == 1)
        ops = [r for r in t4c if r["name"] == "o_proj_postnorm_res_fused"]
        ctx.log(
            f"  W4A16 T4C                   | lm_head@M=1 {lm1['t4c_us']:.1f}us ({lm1['t4c_gbs']:.1f} GB/s) | "
            f"fused o_proj {min(r['t4c_us'] for r in ops):.1f}-{max(r['t4c_us'] for r in ops):.1f}us "
            f"({min(r['speedup'] for r in ops):.2f}x-{max(r['speedup'] for r in ops):.2f}x Marlin)"
        )
    t4b = ctx.load_required("t4b_v21_microbench.json")
    if t4b:
        lm1024 = next(r for r in t4b if r["name"] == "lm_head_full" and r["M"] == 1024)
        ctx.log(f"  W4A8 T4B (300 W)            | lm_head@M=1024 {lm1024['w4a8_us']:.1f}us ({lm1024['w4a8_tflops']:.1f} TFLOPS, {lm1024['speedup']:.2f}x Marlin)")

    d6 = ctx.load_required("hybrid_spec/turbo_v32_k512_600w.json")
    d3 = ctx.load_required("hybrid_spec/turbo_v32_k512_300w.json")
    if d6 and d3:
        for pn in ("B_edit_panel", "L_edit_panel_low"):
            hits = sum(1 for a, b in zip(d6["panels"][pn]["runs"], d3["panels"][pn]["runs"]) if a["text_sha256"] == b["text_sha256"])
            ctx.check(hits == 4, f"300W vs 600W SHA-256 mismatch on {pn}: {hits}/4")
        ctx.log("  300 W vs 600 W SHA-256      | B_edit_panel=4/4, L_edit_panel_low=4/4")

    l0_5090 = ctx.load_required("rtx5090/rtx5090_layer0_autotuned.json")
    tg_5090 = ctx.load_required("rtx5090/rtx5090_tool_gate.json")
    t5090_clean = ctx.load_required("rtx5090/rtx5090_muse_turbo_clean.json")
    t5090_t4b1 = ctx.load_required("rtx5090/rtx5090_muse_turbo.json")
    t5090_stock = ctx.load_required("rtx5090/rtx5090_stock_sglang.json")
    if l0_5090 and tg_5090 and t5090_clean and t5090_t4b1 and t5090_stock:
        ctx.check(tg_5090.get("ok") is True and tg_5090.get("leaked_atem") is False, "RTX 5090 tool gate failed")
        r0 = l0_5090["rows"][0]
        p1_c = t5090_clean["panels"]["L_edit_panel_low"]["runs"][0]["decode_tps"]
        p1_b = t5090_t4b1["panels"]["L_edit_panel_low"]["runs"][0]["decode_tps"]
        p1_s = t5090_stock["panels"]["L_edit_panel_low"]["runs"][0]["decode_tps"]
        ctx.log(
            f"  RTX 5090 (32 GB, 170 SMs)   | W4A4 M=1 {r0['t4a_us']:.1f}us ({r0['t4a_gbps']:.1f} GB/s = {r0['pct_peak_ro']:.1f}%) | "
            f"p1={p1_c:.1f}/{p1_b:.1f} vs Stock {p1_s:.1f} | tool_gate=PASS"
        )

    for label, fn in (
        ("Muse-Glimmer-1.5 (52L)", "logit_parity_summary.json"),
        ("Qwen3.8-27B (64L MTP)", "qwen38_mtp_logit_parity_summary.json"),
        ("Qwen3-32B (64L)", "qwen3_logit_parity_summary.json"),
    ):
        d = ctx.load_required(fn)
        if d:
            for bk in ("c1", "c8"):
                b = d[bk]
                ctx.log(
                    f"  Logit Parity {label:<22s} {bk}: first_tok={b['first_token_match']} "
                    f"top1={b['prefix_top1_agreement']*100:.2f}% mean_KL={b['mean_kl_on_identical_prefix']:.6f}"
                )

    ctx.log(
        f"\n  Cache Telemetry Summary     | AD+US reported_zero={ctx.cache_reported_zero} | unreported={ctx.cache_unreported}"
    )

    if check_readme:
        ctx.log("\n================ 9. README.md CROSS-CHECK & HYGIENE ================")
        ctx.verify_readme_consistency()

    return ctx.failures, len(ctx.checked_files)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify all published benchmarks directly from raw JSON receipts.")
    ap.add_argument("--results-dir", default=DEFAULT_RES_DIR)
    ap.add_argument("--readme", default=DEFAULT_README)
    ap.add_argument("--no-readme", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    failures, n_checked = verify_all(
        res_dir=args.results_dir,
        readme_path=args.readme,
        check_readme=not args.no_readme,
        quiet=args.quiet,
    )
    if failures:
        print(f"\nVERIFICATION FAILED ({len(failures)} errors):", file=sys.stderr)
        for err in failures:
            print(f"  - {err}", file=sys.stderr)
        return 1
    print(f"\nALL VERIFICATION ASSERTIONS PASSED ({n_checked} receipts checked, 0 failures).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
