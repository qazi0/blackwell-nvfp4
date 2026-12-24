"""Negative mutation tests proving scripts/verify_tables.py catches all Codex audit failure modes.

Copies or symlinks committed receipts into an isolated tmp_path and mutates one target
receipt per test, verifying verify_tables.py fails loudly (non-zero exit and explicit diagnostic)
on all four Codex P0 #9 mutations plus undocumented comparison.valid=False regressions.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
from typing import Callable

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
ORIG_RES_DIR = REPO_ROOT / "benchmarks" / "results"
ORIG_README = REPO_ROOT / "README.md"
VERIFIER_PATH = REPO_ROOT / "scripts" / "verify_tables.py"
if not (VERIFIER_PATH.is_file() and ORIG_README.is_file() and ORIG_RES_DIR.is_dir()):
    pytest.skip(
        "repo scripts/README/results unavailable in clean-wheel test",
        allow_module_level=True,
    )


def _load_verifier():
    spec = importlib.util.spec_from_file_location("verify_tables_mod", VERIFIER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _stage_mutated_results(
    tmp_path: Path, rel_target: str, mutator: Callable[[dict], None]
) -> Path:
    """Create a lightweight results mirror in tmp_path with one mutated JSON receipt."""
    staged = tmp_path / "results"
    staged.mkdir(parents=True, exist_ok=True)
    for root, dirs, files in os.walk(ORIG_RES_DIR):
        rel_root = Path(root).relative_to(ORIG_RES_DIR)
        dst_root = staged / rel_root
        dst_root.mkdir(parents=True, exist_ok=True)
        for fn in files:
            src_f = Path(root) / fn
            rel_f = str((rel_root / fn).as_posix())
            dst_f = dst_root / fn
            if rel_f == rel_target:
                data = json.loads(src_f.read_text(encoding="utf-8"))
                mutator(data)
                dst_f.write_text(json.dumps(data), encoding="utf-8")
            else:
                os.symlink(src_f, dst_f)
    return staged


def test_baseline_passes_unmutated():
    vt = _load_verifier()
    failures, n_checked = vt.verify_all(
        res_dir=str(ORIG_RES_DIR), readme_path=str(ORIG_README), check_readme=True, quiet=True
    )
    assert failures == [], f"Unexpected baseline failures: {failures}"
    assert n_checked >= 104


def test_mutation_a_muse_shadow_json_throughput_99000(tmp_path: Path):
    """Codex Mutation (a): Mutating Muse Shadow JSON throughput to 99,000 tok/s must fail."""
    vt = _load_verifier()

    def mutate_summary_only(d: dict) -> None:
        d["panels"]["json_edit_file"]["weighted_decode_tps"] = 99000.0

    staged = _stage_mutated_results(tmp_path / "m1", "agentic_diffs/muse_bw_shadow_suffix.json", mutate_summary_only)
    failures, _ = vt.verify_all(res_dir=str(staged), readme_path=str(ORIG_README), check_readme=True, quiet=True)
    assert failures, "Verifier silently passed Mutation (a) summary-only 99,000 tok/s!"
    assert any("json_edit_file" in e and "weighted_decode_tps" in e for e in failures), failures

    # Even if per-run decode_tps is mutated alongside summary, raw ctok/gen_s recomputation catches it!
    def mutate_per_run_and_summary(d: dict) -> None:
        for r in d["panels"]["json_edit_file"]["runs"]:
            r["decode_tps"] = 99000.0
        d["panels"]["json_edit_file"]["weighted_decode_tps"] = 99000.0
        d["panels"]["json_edit_file"]["mean_decode_tps"] = 99000.0

    staged2 = _stage_mutated_results(tmp_path / "m2", "agentic_diffs/muse_bw_shadow_suffix.json", mutate_per_run_and_summary)
    failures2, _ = vt.verify_all(res_dir=str(staged2), readme_path=str(ORIG_README), check_readme=True, quiet=True)
    assert failures2, "Verifier silently passed Mutation (a) per-run 99,000 tok/s!"
    assert any("per-run decode_tps" in e for e in failures2), failures2


def test_mutation_b_passing_patch_invalid_and_sha_changed(tmp_path: Path):
    """Codex Mutation (b): Marking a passing patch invalid and changing its SHA must fail."""
    vt = _load_verifier()

    def mutate_patch_and_sha(d: dict) -> None:
        r0 = d["panels"]["json_edit_file"]["runs"][0]
        r0["patch_valid"] = False
        r0["output_sha256"] = "0" * 64
        d["panels"]["json_edit_file"]["patch_valid_count"] = 2
        d["summary"]["diff_patch_valid_count"] = 8

    staged = _stage_mutated_results(tmp_path, "agentic_diffs/muse_bw_shadow_suffix.json", mutate_patch_and_sha)
    failures, _ = vt.verify_all(res_dir=str(staged), readme_path=str(ORIG_README), check_readme=True, quiet=True)
    assert failures, "Verifier silently passed Mutation (b) invalid patch + altered SHA!"
    assert any("output_sha256" in e or "SHA mismatch" in e for e in failures), failures
    assert any("json_edit_file valid=2/3" in e for e in failures), failures


def test_mutation_c_default_panel_l_weighted_set_to_zero(tmp_path: Path):
    """Codex Mutation (c): Setting default Panel L weighted_decode_tps to 0 must fail."""
    vt = _load_verifier()

    def mutate_panel_l_zero(d: dict) -> None:
        d["panels"]["L_edit_panel_low"]["weighted_decode_tps"] = 0.0

    staged = _stage_mutated_results(
        tmp_path, "hybrid_spec/phase3_combined_t4b1_lf_600w.json", mutate_panel_l_zero
    )
    failures, _ = vt.verify_all(res_dir=str(staged), readme_path=str(ORIG_README), check_readme=True, quiet=True)
    assert failures, "Verifier silently passed Mutation (c) Panel L weighted_decode_tps=0!"
    assert any("weighted_decode_tps" in e for e in failures), failures


def test_mutation_d_quality_gate_prompt_length_reduced_to_10(tmp_path: Path):
    """Codex Mutation (d): Reducing quality-gate NIAH prompt_tokens to 10 must fail."""
    vt = _load_verifier()

    def mutate_niah_prompt_len(d: dict) -> None:
        for g in d["gates"]:
            if g["name"] == "niah_200k":
                g["prompt_tokens"] = 10

    staged = _stage_mutated_results(
        tmp_path, "phase3_combined_capacity_quality_gate.json", mutate_niah_prompt_len
    )
    failures, _ = vt.verify_all(res_dir=str(staged), readme_path=str(ORIG_README), check_readme=True, quiet=True)
    assert failures, "Verifier silently passed Mutation (d) quality-gate prompt_tokens=10!"
    assert any("prompt_tokens=10 < 200000" in e for e in failures), failures


def test_mutation_e_new_undocumented_dense_valid_false_fails(tmp_path: Path):
    """Any NEW undocumented comparison.valid=False on dense matrix must fail loudly."""
    vt = _load_verifier()

    def mutate_dm_invalid(d: dict) -> None:
        d["comparison"]["valid"] = False
        d["comparison"]["validation_errors"] = ["injected regression"]

    staged = _stage_mutated_results(
        tmp_path, "dense_model_matrix/qwen3-32b-nvfp4_vllm.json", mutate_dm_invalid
    )
    failures, _ = vt.verify_all(res_dir=str(staged), readme_path=str(ORIG_README), check_readme=True, quiet=True)
    assert failures, "Verifier silently passed undocumented comparison.valid=False!"
    assert any("undocumented comparison.valid=False" in e for e in failures), failures


def test_mutation_f_readme_drift_and_em_dash_fails(tmp_path: Path):
    """Mutating a published README number or adding an em dash must fail loudly."""
    vt = _load_verifier()
    orig_text = ORIG_README.read_text(encoding="utf-8")

    # 1. Drift published Muse Shadow JSON number in README
    drifted = tmp_path / "README_drift.md"
    drifted.write_text(orig_text.replace("1,483.7", "99,000.0"), encoding="utf-8")
    failures, _ = vt.verify_all(res_dir=str(ORIG_RES_DIR), readme_path=str(drifted), check_readme=True, quiet=True)
    assert failures and any("Muse Shadow json_w" in e for e in failures), failures

    # 2. Inject em dash into README
    em_readme = tmp_path / "README_em.md"
    em_readme.write_text(orig_text + "\nTrailing em dash \u2014 check.\n", encoding="utf-8")
    failures_em, _ = vt.verify_all(res_dir=str(ORIG_RES_DIR), readme_path=str(em_readme), check_readme=True, quiet=True)
    assert failures_em and any("Em dash" in e for e in failures_em), failures_em


def test_mutation_cli_exits_nonzero(tmp_path: Path):
    """Subprocess CLI invocation must return non-zero exit code on mutated receipts."""
    import subprocess
    import sys

    def mutate_niah(d: dict) -> None:
        for g in d["gates"]:
            if g["name"] == "niah_200k":
                g["prompt_tokens"] = 10

    staged = _stage_mutated_results(tmp_path, "phase3_combined_capacity_quality_gate.json", mutate_niah)
    proc = subprocess.run(
        [sys.executable, str(VERIFIER_PATH), "--results-dir", str(staged), "--readme", str(ORIG_README), "--quiet"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1, (proc.returncode, proc.stdout, proc.stderr)
    assert "prompt_tokens=10 < 200000" in proc.stderr


def test_mutation_g_readme_muse_7of7_throughput_drift(tmp_path: Path):
    """Codex P0 #6 (1): Mutating README 1,367.4 -> 99,000.0 must fail."""
    vt = _load_verifier()
    mut = tmp_path / "README.md"
    mut.write_text(ORIG_README.read_text(encoding="utf-8").replace("1,367.4", "99,000.0"), encoding="utf-8")
    failures, _ = vt.verify_all(res_dir=str(ORIG_RES_DIR), readme_path=str(mut), check_readme=True, quiet=True)
    assert failures and any("7/7 wtd Shadow" in e for e in failures), failures


def test_mutation_h_readme_qwen32b_748x_ratio_drift(tmp_path: Path):
    """Codex P0 #6 (2): Mutating README 7.48x -> 90.45x must fail."""
    vt = _load_verifier()
    mut = tmp_path / "README.md"
    mut.write_text(ORIG_README.read_text(encoding="utf-8").replace("7.48x", "90.45x"), encoding="utf-8")
    failures, _ = vt.verify_all(res_dir=str(ORIG_RES_DIR), readme_path=str(mut), check_readme=True, quiet=True)
    assert failures and any("2-task ratio vs NGRAM" in e for e in failures), failures


def test_mutation_i_readme_muse_220x_ratio_drift(tmp_path: Path):
    """Codex P0 #6 (3): Mutating README 2.20x -> 8.00x must fail."""
    vt = _load_verifier()
    mut = tmp_path / "README.md"
    mut.write_text(ORIG_README.read_text(encoding="utf-8").replace("2.20x", "8.00x"), encoding="utf-8")
    failures, _ = vt.verify_all(res_dir=str(ORIG_RES_DIR), readme_path=str(mut), check_readme=True, quiet=True)
    assert failures and any("7/7 ratio vs Stock" in e for e in failures), failures


def test_mutation_j_readme_ttft_90_9_ms_drift(tmp_path: Path):
    """Codex P0 #6 (4): Mutating README +90.9 ms -> +999 ms must fail (both table and prose)."""
    vt = _load_verifier()
    orig = ORIG_README.read_text(encoding="utf-8")
    # Mutate all occurrences
    mut_all = tmp_path / "README_all.md"
    mut_all.write_text(orig.replace("+90.9 ms", "+999 ms"), encoding="utf-8")
    f_all, _ = vt.verify_all(res_dir=str(ORIG_RES_DIR), readme_path=str(mut_all), check_readme=True, quiet=True)
    assert f_all and any("TTFT" in e for e in f_all), f_all
    # Mutate ONLY the first occurrence (table cell) while leaving prose intact
    mut_one = tmp_path / "README_one.md"
    mut_one.write_text(orig.replace("+90.9 ms", "+999 ms", 1), encoding="utf-8")
    f_one, _ = vt.verify_all(res_dir=str(ORIG_RES_DIR), readme_path=str(mut_one), check_readme=True, quiet=True)
    assert f_one and any("Qwen3.5-9B SGLang JSON TTFT delta" in e for e in f_one), f_one


def test_mutation_k_readme_28_aot_ops_drift(tmp_path: Path):
    """Codex P0 #6 (5): Mutating README 28 AOT ops -> 999 must fail (either prose or table)."""
    vt = _load_verifier()
    orig = ORIG_README.read_text(encoding="utf-8")
    for idx, (old, new) in enumerate([("`28` AOT operators", "`999` AOT operators"), ("`28` AOT ops", "`999` AOT ops")]):
        mut = tmp_path / f"README_{idx}.md"
        mut.write_text(orig.replace(old, new, 1), encoding="utf-8")
        failures, _ = vt.verify_all(res_dir=str(ORIG_RES_DIR), readme_path=str(mut), check_readme=True, quiet=True)
        assert failures and any("AOT op count drift" in e for e in failures), failures


def test_mutation_l_allowlisted_dense_extra_error_fails(tmp_path: Path):
    """Codex P0 #6 (6): Appending an extra validation_error to an allowlisted dense receipt must fail."""
    vt = _load_verifier()

    def add_extra_error(d: dict) -> None:
        d["comparison"]["validation_errors"].append("injected second regression: throughput dropped 50%")

    staged = _stage_mutated_results(
        tmp_path, "dense_model_matrix/qwen3.8-27b-nvfp4_sglang.json", add_extra_error
    )
    failures, _ = vt.verify_all(res_dir=str(staged), readme_path=str(ORIG_README), check_readme=True, quiet=True)
    assert failures and any("allowlisted validation_errors mismatch" in e for e in failures), failures


def test_mutation_m_readme_qwen_strict_valid_4of9_to_9of9(tmp_path: Path):
    """Codex Phase 9 (1): Mutating Qwen3.5-9B vLLM strict total 4/9 -> 9/9 (table or footnote) must fail."""
    vt = _load_verifier()
    orig = ORIG_README.read_text(encoding="utf-8")
    for idx, (old, new) in enumerate([
        ("strict total `4/9` on Suffix/Raw/Shadow", "strict total `9/9` on Suffix/Raw/Shadow"),
        ("strict totals to `4/9` on Suffix/Raw/Shadow", "strict totals to `9/9` on Suffix/Raw/Shadow"),
    ]):
        mut = tmp_path / f"README_{idx}.md"
        mut.write_text(orig.replace(old, new, 1), encoding="utf-8")
        failures, _ = vt.verify_all(res_dir=str(ORIG_RES_DIR), readme_path=str(mut), check_readme=True, quiet=True)
        assert failures and any("strict total drift" in e for e in failures), failures


def test_mutation_n_readme_vllm_rs_ttft_ms_drift(tmp_path: Path):
    """Codex Phase 9 (2): Mutating vllm-rs Stock/Plugin TTFT ms (42.2 -> 39.0 to 77.0 -> 99.0) must fail."""
    vt = _load_verifier()
    orig = ORIG_README.read_text(encoding="utf-8")
    for idx, (old, new) in enumerate([
        ("`42.2 -> 39.0 ms`", "`77.0 -> 99.0 ms`"),
        ("`39.5 -> 43.5 ms`", "`77.0 -> 99.0 ms`"),
    ]):
        mut = tmp_path / f"README_{idx}.md"
        mut.write_text(orig.replace(old, new, 1), encoding="utf-8")
        failures, _ = vt.verify_all(res_dir=str(ORIG_RES_DIR), readme_path=str(mut), check_readme=True, quiet=True)
        assert failures and any("TTFT ms" in e for e in failures), failures


def test_mutation_o_readme_kv_capacity_346x_to_88x(tmp_path: Path):
    """Codex Phase 9 (3): Mutating KV capacity ratio 3.46x -> 88.0x or token count must fail."""
    vt = _load_verifier()
    orig = ORIG_README.read_text(encoding="utf-8")
    for idx, (old, new) in enumerate([
        ("`3.46x` BF16", "`88.0x` BF16"),
        ("NVFP4 `856,832`", "NVFP4 `999,999`"),
        ("`3.20x` BF16", "`88.0x` BF16"),
    ]):
        mut = tmp_path / f"README_{idx}.md"
        mut.write_text(orig.replace(old, new, 1), encoding="utf-8")
        failures, _ = vt.verify_all(res_dir=str(ORIG_RES_DIR), readme_path=str(mut), check_readme=True, quiet=True)
        assert failures and any("KV cap" in e for e in failures), failures


def test_mutation_p_readme_batch_speedup_1154x_to_8999x(tmp_path: Path):
    """Codex Phase 9 (4): Mutating batch speedup 1.154x -> 8.999x (table or prose) must fail."""
    vt = _load_verifier()
    orig = ORIG_README.read_text(encoding="utf-8")
    for idx, (old, new) in enumerate([
        ("`1.154x` SGLang", "`8.999x` SGLang"),
        ("SGLang `1.144x`", "SGLang `8.999x`"),
    ]):
        mut = tmp_path / f"README_{idx}.md"
        mut.write_text(orig.replace(old, new, 1), encoding="utf-8")
        failures, _ = vt.verify_all(res_dir=str(ORIG_RES_DIR), readme_path=str(mut), check_readme=True, quiet=True)
        assert failures and any("batch" in e and "speedup" in e for e in failures), failures


def test_mutation_q_readme_static_smem_bytes_and_kib_drift(tmp_path: Path):
    """Codex Phase 9 (5): Mutating static SMEM 31,744 B -> 99,000 B or 31.0 KiB -> 99.0 KiB must fail."""
    vt = _load_verifier()
    orig = ORIG_README.read_text(encoding="utf-8")
    for idx, (old, new) in enumerate([
        ("`31,744 B`", "`99,000 B`"),
        ("`31.0 KiB`", "`99.0 KiB`"),
    ]):
        mut = tmp_path / f"README_{idx}.md"
        mut.write_text(orig.replace(old, new, 1), encoding="utf-8")
        failures, _ = vt.verify_all(res_dir=str(ORIG_RES_DIR), readme_path=str(mut), check_readme=True, quiet=True)
        assert failures and any("static SMEM" in e for e in failures), failures


def test_mutation_r_phase6_clean_wheel_receipt_tampering_fails(tmp_path: Path):
    """Phase 10: Tampering with phase6_clean_wheel_aot_receipt.json must fail loudly."""
    vt = _load_verifier()
    cases = [
        ("csrc_mounted", lambda d: d.__setitem__("csrc_mounted", True), "csrc_mounted"),
        ("g1a_failed", lambda d: d["gate1_sglang_py312"]["zero_source_gpu"].__setitem__("failed", 1), "Gate 1a"),
        ("license", lambda d: d.__setitem__("license", "MIT"), "MITNC-1.0"),
        ("smoke", lambda d: d["gate2_vllm_py314"]["smoke_checks"].__setitem__("triton_anchor_cursor_reduced_k_zero_oob", False), "triton_anchor_cursor_reduced_k_zero_oob"),
    ]
    for tag, mutator, expected_sub in cases:
        staged = _stage_mutated_results(tmp_path / tag, "phase6_clean_wheel_aot_receipt.json", mutator)
        failures, _ = vt.verify_all(res_dir=str(staged), readme_path=str(ORIG_README), check_readme=True, quiet=True)
        assert failures and any(expected_sub in e for e in failures), (tag, failures)


def test_mutation_s_readme_phase6_wheel_sha_ops_and_tests_drift(tmp_path: Path):
    """Phase 10: Mutating README Phase 6 wheel SHA, 38 AOT ops, or 311/311 pass count must fail."""
    vt = _load_verifier()
    orig = ORIG_README.read_text(encoding="utf-8")
    cases = [
        ("sha_prose", "6bca470d4b7a", "deadbeefcafe", "wheel SHA drift"),
        ("ops_prose", "`38` AOT operators", "`999` AOT operators", "AOT op count drift"),
        ("ops_table", "`38` AOT ops", "`999` AOT ops", "AOT op count drift"),
        ("tests_table", "`311/311` pytest PASS", "`999/999` pytest PASS", "pytest count drift"),
    ]
    for tag, old, new, expected_sub in cases:
        mut = tmp_path / f"README_{tag}.md"
        mut.write_text(orig.replace(old, new, 1), encoding="utf-8")
        failures, _ = vt.verify_all(res_dir=str(ORIG_RES_DIR), readme_path=str(mut), check_readme=True, quiet=True)
        assert failures and any(expected_sub in e for e in failures), (tag, failures)




