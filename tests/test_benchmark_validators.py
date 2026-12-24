"""Unit and saved-receipt regression tests for benchmark validators and quality gates.

Covers all Phase 7 Codex audit fixes (strictly local CPU-only, zero GPU access,
read-only access to saved benchmark receipts):
  1. Strict unified-diff validation (exact hunk line counts + `git apply --check`)
     plus verification against real saved outputs in `muse_bw_shadow_suffix.json`
     and `qwen3-32b-nvfp4_sglang.json`.
  2. Honest cache telemetry (`cached_tokens=None` when omitted, never substituted
     with `0`; explicit `cache_flush_ok` / HTTP status tracking; contamination errors).
  3. Isolated subprocess execution (`python -I -B`, timeout) for model-generated
     Python tests and fail-closed enforcement of `run_self_tests()`.
  4. Content-only NIAH quality gate (`benchmarks/quality_gate.py`) rejecting needles
     that appear only in `reasoning` / `reasoning_content` / inline thinking tags.
  5. Consistent first-token-excluded weighted decode throughput denominator
     (`sum(max(ctok - 1, 0)) / sum(gen_s)`) in `benchmarks/bench_hybrid_spec.py`.
"""

from __future__ import annotations

import difflib
import io
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = REPO_ROOT / "benchmarks"
if not BENCH_DIR.is_dir():
    pytest.skip(
        "benchmarks directory unavailable in clean-wheel test",
        allow_module_level=True,
    )
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import bench_agentic_diffs as ad  # noqa: E402
import bench_hybrid_spec as hs  # noqa: E402
import bench_universal_suffix as us  # noqa: E402
import quality_gate as qg  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _extract_saved_content(full_text: str) -> str:
    marker = "\n<<<CONTENT>>>\n"
    if marker in full_text:
        return full_text.split(marker, 1)[1]
    return full_text


def _make_golden_patched_router() -> str:
    """Return `TARGET_FILE_SRC` with all 5 targeted bug fixes cleanly applied."""
    src = ad.TARGET_FILE_SRC
    old_pop = (
        "    def pop_batch(self, limit: int) -> List[TelemetryEvent]:\n"
        "        count = min(limit, len(self._items))\n"
    )
    new_pop = (
        "    def pop_batch(self, limit: int) -> List[TelemetryEvent]:\n"
        "        if limit <= 0:\n"
        "            return []\n"
        "        count = min(limit, len(self._items))\n"
    )
    assert old_pop in src
    src = src.replace(old_pop, new_pop, 1)

    old_util = (
        "    def utilization(self) -> float:\n"
        "        return len(self._items) / self.capacity\n"
    )
    new_util = (
        "    def utilization(self) -> float:\n"
        "        if self.capacity <= 0:\n"
        "            return 0.0\n"
        "        return len(self._items) / self.capacity\n"
    )
    assert old_util in src
    src = src.replace(old_util, new_util, 1)

    old_delay = (
        "    def delay_s(self, attempt: int) -> float:\n"
        "        raw_ms = self.base_backoff_ms * (2 ** attempt)\n"
    )
    new_delay = (
        "    def delay_s(self, attempt: int) -> float:\n"
        "        attempt = max(0, attempt)\n"
        "        raw_ms = self.base_backoff_ms * (2 ** attempt)\n"
    )
    assert old_delay in src
    src = src.replace(old_delay, new_delay, 1)

    old_submit = (
        "    async def submit(self, events: Iterable[TelemetryEvent]) -> int:\n"
        "        accepted = 0\n"
        "        await self._lock.acquire()\n"
        "        for ev in events:\n"
        "            buf = self.select_partition(ev)\n"
        "            if buf.push(ev):\n"
        "                accepted += 1\n"
        "        self._lock.release()\n"
        "        return accepted\n"
    )
    new_submit = (
        "    async def submit(self, events: Iterable[TelemetryEvent]) -> int:\n"
        "        accepted = 0\n"
        "        async with self._lock:\n"
        "            for ev in events:\n"
        "                buf = self.select_partition(ev)\n"
        "                if buf.push(ev):\n"
        "                    accepted += 1\n"
        "        return accepted\n"
    )
    assert old_submit in src
    src = src.replace(old_submit, new_submit, 1)

    old_stats = (
        "        avg_util = sum(p.utilization() for p in self.partitions) / len(self.partitions)\n"
    )
    new_stats = (
        "        avg_util = (\n"
        "            0.0\n"
        "            if len(self.partitions) == 0\n"
        "            else sum(p.utilization() for p in self.partitions) / len(self.partitions)\n"
        "        )\n"
    )
    assert old_stats in src
    src = src.replace(old_stats, new_stats, 1)
    return src


def _make_golden_unified_diff(context_lines: int = 12) -> str:
    patched = _make_golden_patched_router()
    diff_lines = difflib.unified_diff(
        ad.TARGET_FILE_SRC.splitlines(keepends=True),
        patched.splitlines(keepends=True),
        fromfile=f"a/{ad.TARGET_REL_PATH}",
        tofile=f"b/{ad.TARGET_REL_PATH}",
        n=context_lines,
    )
    return "".join(diff_lines)


class _FakeSSEResponse:
    def __init__(self, events: List[Dict[str, Any]], status: int = 200) -> None:
        self.status = status
        raw_lines = [f"data: {json.dumps(ev)}\n".encode("utf-8") for ev in events]
        raw_lines.append(b"data: [DONE]\n")
        self._lines = raw_lines

    def __enter__(self) -> "_FakeSSEResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False

    def __iter__(self):
        return iter(self._lines)

    def read(self) -> bytes:
        return b"".join(self._lines)


class _FakeStatusResponse:
    def __init__(self, status: int = 200, body: bytes = b"ok") -> None:
        self.status = status
        self._body = body

    def __enter__(self) -> "_FakeStatusResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False

    def read(self) -> bytes:
        return self._body


# ---------------------------------------------------------------------------
# 1. Strict Unified-Diff Validator & Saved Receipt Verification
# ---------------------------------------------------------------------------

def test_unified_diff_accepts_golden_difflib_patch() -> None:
    diff_text = _make_golden_unified_diff(context_lines=12)
    res = ad.validate_unified_diff(
        content_text=diff_text,
        original_src=ad.TARGET_FILE_SRC,
        expected_path=ad.TARGET_REL_PATH,
        min_hunks=1,
        min_context_lines=40,
        fix_checker=ad.assert_router_fixes_all,
    )
    assert res["format_ok"] is True, res
    assert res["applied_ok"] is True, res
    assert res["ast_ok"] is True, res
    assert res["fix_ok"] is True, res
    assert res["error"] is None


def test_unified_diff_rejects_hunk_count_mismatch() -> None:
    diff_text = _make_golden_unified_diff(context_lines=12)
    lines = diff_text.splitlines(keepends=True)
    mutated = False
    for idx, ln in enumerate(lines):
        if ln.startswith("@@ "):
            # Increment declared new_count by 1 to simulate LLM off-by-1 hunk header.
            parts = ln.split(" ")
            plus_part = parts[2]
            start_s, count_s = plus_part[1:].split(",")
            parts[2] = f"+{start_s},{int(count_s) + 1}"
            lines[idx] = " ".join(parts)
            mutated = True
            break
    assert mutated

    res = ad.validate_unified_diff(
        content_text="".join(lines),
        original_src=ad.TARGET_FILE_SRC,
        expected_path=ad.TARGET_REL_PATH,
        min_hunks=1,
        min_context_lines=40,
        fix_checker=ad.assert_router_fixes_all,
    )
    assert res["format_ok"] is False
    assert res["applied_ok"] is False
    assert res["fix_ok"] is False
    assert res["error"] is not None
    assert "count_mismatch" in res["error"]


def test_unified_diff_rejects_unprefixed_blank_line_in_hunk() -> None:
    diff_text = _make_golden_unified_diff(context_lines=12)
    # Replace a single blank context line (" \n") inside a hunk with unprefixed "\n".
    assert "\n \n" in diff_text
    corrupt = diff_text.replace("\n \n", "\n\n", 1)

    res = ad.validate_unified_diff(
        content_text=corrupt,
        original_src=ad.TARGET_FILE_SRC,
        expected_path=ad.TARGET_REL_PATH,
        min_hunks=1,
        min_context_lines=40,
        fix_checker=ad.assert_router_fixes_all,
    )
    assert res["format_ok"] is False
    assert res["applied_ok"] is False
    assert res["error"] is not None
    assert "invalid_hunk_line_prefix" in res["error"]


def test_unified_diff_rejects_bad_context_via_git_apply() -> None:
    diff_text = _make_golden_unified_diff(context_lines=12)
    # Corrupt an unchanged context line while preserving exact declared line counts.
    target_ctx = "         return self._dropped_count"
    assert target_ctx in diff_text
    corrupt = diff_text.replace(target_ctx, "         return self._WRONG_VALUE", 1)

    res = ad.validate_unified_diff(
        content_text=corrupt,
        original_src=ad.TARGET_FILE_SRC,
        expected_path=ad.TARGET_REL_PATH,
        min_hunks=1,
        min_context_lines=40,
        fix_checker=ad.assert_router_fixes_all,
    )
    assert res["format_ok"] is False
    assert res["applied_ok"] is False
    assert res["error"] is not None
    assert "git_apply_check_failed" in res["error"]


def test_unified_diff_rejects_unexpected_extra_file_header() -> None:
    diff_text = _make_golden_unified_diff(context_lines=12)
    smuggled = diff_text + "\n--- a/other_file.py\n+++ b/other_file.py\n@@ -1,1 +1,1 @@\n-a\n+b\n"
    res = ad.validate_unified_diff(
        content_text=smuggled,
        original_src=ad.TARGET_FILE_SRC,
        expected_path=ad.TARGET_REL_PATH,
        min_hunks=1,
        min_context_lines=40,
        fix_checker=ad.assert_router_fixes_all,
    )
    assert res["format_ok"] is False
    assert res["applied_ok"] is False
    assert res["error"] == "missing_or_unexpected_unified_diff_file_headers"


def test_muse_bw_shadow_suffix_saved_receipt_strict_validation() -> None:
    receipt_path = REPO_ROOT / "benchmarks/results/agentic_diffs/muse_bw_shadow_suffix.json"
    assert receipt_path.is_file(), f"Missing receipt: {receipt_path}"
    data = json.loads(receipt_path.read_text(encoding="utf-8"))
    suite = ad.build_prompt_suite(int(data.get("repo_ctx_k", 32)))
    validators = {
        (panel_key, item["name"]): item["validator"]
        for panel_key, items in suite.items()
        for item in items
    }

    outcomes: Dict[str, Dict[str, Any]] = {}
    for panel_key, panel in data["panels"].items():
        for run in panel["runs"]:
            content = _extract_saved_content(run["text"])
            val = validators[(panel_key, run["name"])](content)
            outcomes[f"{panel_key}/{run['name']}"] = val

    # Valid json_edit_file (3/3), search_replace (3/3), codex_apply_patch (1/1), fresh_control (2/2).
    for expected_pass in (
        "json_edit_file/json_edit_4k",
        "json_edit_file/json_edit_32k",
        "json_edit_file/json_str_replace_32k",
        "search_replace/sr_multi_4k",
        "search_replace/sr_multi_32k",
        "search_replace/sr_module_32k",
        "unified_diff/codex_apply_patch_32k",
        "fresh_control/f1_spsc_deque",
        "fresh_control/f2_token_bucket_limiter",
    ):
        v = outcomes[expected_pass]
        assert v["format_ok"] and v["applied_ok"] and v["ast_ok"] and v["fix_ok"], (
            f"Expected {expected_pass} to PASS under strict validator, got: {v}"
        )

    # Corrupt standard unified diffs MUST FAIL under strict hunk-count + git apply validation.
    for expected_fail in (
        "unified_diff/udiff_multi_4k",
        "unified_diff/udiff_multi_32k",
    ):
        v = outcomes[expected_fail]
        assert v["format_ok"] is False, f"Expected {expected_fail} to FAIL, got: {v}"
        assert v["applied_ok"] is False, f"Expected {expected_fail} to FAIL, got: {v}"
        assert v["error"] is not None
        assert "count_mismatch" in v["error"] or "git_apply" in v["error"]


def test_qwen3_32b_sglang_saved_receipt_strict_validation() -> None:
    receipt_path = REPO_ROOT / "benchmarks/results/agentic_diffs/qwen3-32b-nvfp4_sglang.json"
    assert receipt_path.is_file(), f"Missing receipt: {receipt_path}"
    data = json.loads(receipt_path.read_text(encoding="utf-8"))
    suite = ad.build_prompt_suite(int(data.get("repo_ctx_k", 32)))
    validators = {
        (panel_key, item["name"]): item["validator"]
        for panel_key, items in suite.items()
        for item in items
    }

    # Every single unified_diff run across all 5 Qwen3-32B SGLang arms MUST FAIL strictly.
    for arm_name, arm in data["arms"].items():
        for run in arm["panels"]["unified_diff"]["runs"]:
            content = _extract_saved_content(run["text"])
            val = validators[("unified_diff", run["name"])](content)
            strict_pass = bool(val["format_ok"] and val["applied_ok"] and val["ast_ok"] and val["fix_ok"])
            assert strict_pass is False, (
                f"Expected corrupt Qwen3-32B unified_diff {arm_name}/{run['name']} to FAIL, got: {val}"
            )

    # Verify bw_shadow_suffix valid json_edit_file and search_replace runs still pass,
    # while broken json_edit_32k still fails verbatim match.
    bw_panels = data["arms"]["bw_shadow_suffix"]["panels"]
    by_name = {
        (pk, r["name"]): validators[(pk, r["name"])](_extract_saved_content(r["text"]))
        for pk in ("json_edit_file", "search_replace")
        for r in bw_panels[pk]["runs"]
    }
    for key in (
        ("json_edit_file", "json_edit_4k"),
        ("json_edit_file", "json_str_replace_32k"),
        ("search_replace", "sr_multi_4k"),
        ("search_replace", "sr_module_32k"),
    ):
        v = by_name[key]
        assert v["format_ok"] and v["applied_ok"] and v["ast_ok"] and v["fix_ok"], (key, v)

    v_broken = by_name[("json_edit_file", "json_edit_32k")]
    assert v_broken["applied_ok"] is False
    assert v_broken["error"] == "old_string_not_found_verbatim"


# ---------------------------------------------------------------------------
# 2. Honest Cache Telemetry (Omitted cached_tokens -> None, Cache Flush Status)
# ---------------------------------------------------------------------------

def _sse_events_for_code(usage_dict: Dict[str, Any]) -> List[Dict[str, Any]]:
    code_msg = "```python\ndef add(a, b):\n    return a + b\n\ndef run_self_tests():\n    assert add(1, 2) == 3\n```"
    return [
        {"choices": [{"delta": {"content": code_msg[:40]}, "finish_reason": None}]},
        {"choices": [{"delta": {"content": code_msg[40:]}, "finish_reason": "stop"}]},
        {"choices": [], "usage": usage_dict},
    ]


@pytest.mark.parametrize(
    "usage_dict",
    [
        {"prompt_tokens": 120, "completion_tokens": 35},
        {"prompt_tokens": 120, "completion_tokens": 35, "prompt_tokens_details": {}},
        {"prompt_tokens": 120, "completion_tokens": 35, "prompt_tokens_details": None},
    ],
)
def test_omitted_cached_tokens_stays_none_across_harnesses(
    monkeypatch: pytest.MonkeyPatch,
    usage_dict: Dict[str, Any],
) -> None:
    events = _sse_events_for_code(usage_dict)
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: _FakeSSEResponse(events))

    row_ad = ad.run_chat_stream(
        port=30001,
        engine="sglang",
        model_id="test-model",
        prompt="Write add(a, b) with run_self_tests().",
        max_tokens=128,
        reasoning_effort=None,
        chat_template_kwargs=None,
        validator=ad.validate_fresh_python,
    )
    assert row_ad["cached_tokens"] is None
    assert row_ad["cached_tokens_reported"] is False
    assert row_ad["patch_valid"] is True

    row_us = us.run_chat_stream(
        port=30001,
        model_id="test-model",
        prompt="Write add(a, b) with run_self_tests().",
        max_tokens=128,
    )
    assert row_us["cached_tokens"] is None
    assert row_us["cached_tokens_reported"] is False

    row_hs = hs.run_chat_stream(
        port=30001,
        model_id="test-model",
        prompt="Write add(a, b) with run_self_tests().",
        max_tokens=128,
        temperature=0.0,
    )
    assert row_hs["cached_tokens"] is None
    assert row_hs["cached_tokens_reported"] is False


def test_explicit_zero_cached_tokens_reported_as_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    usage = {
        "prompt_tokens": 120,
        "completion_tokens": 35,
        "prompt_tokens_details": {"cached_tokens": 0},
    }
    events = _sse_events_for_code(usage)
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: _FakeSSEResponse(events))

    row_ad = ad.run_chat_stream(
        port=30001,
        engine="vllm",
        model_id="test-model",
        prompt="Write add(a, b) with run_self_tests().",
        max_tokens=128,
        reasoning_effort=None,
        chat_template_kwargs=None,
        validator=ad.validate_fresh_python,
    )
    assert row_ad["cached_tokens"] == 0
    assert row_ad["cached_tokens_reported"] is True

    row_us = us.run_chat_stream(
        port=30001,
        model_id="test-model",
        prompt="Write add(a, b) with run_self_tests().",
        max_tokens=128,
    )
    assert row_us["cached_tokens"] == 0
    assert row_us["cached_tokens_reported"] is True

    row_hs = hs.run_chat_stream(
        port=30001,
        model_id="test-model",
        prompt="Write add(a, b) with run_self_tests().",
        max_tokens=128,
        temperature=0.0,
    )
    assert row_hs["cached_tokens"] == 0
    assert row_hs["cached_tokens_reported"] is True


def test_positive_cached_tokens_raises_contamination_error(monkeypatch: pytest.MonkeyPatch) -> None:
    usage = {
        "prompt_tokens": 120,
        "completion_tokens": 35,
        "prompt_tokens_details": {"cached_tokens": 64},
    }
    events = _sse_events_for_code(usage)
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: _FakeSSEResponse(events))

    with pytest.raises(RuntimeError, match="cached_tokens=64"):
        ad.run_chat_stream(
            port=30001,
            engine="sglang",
            model_id="test-model",
            prompt="Write add(a, b) with run_self_tests().",
            max_tokens=128,
            reasoning_effort=None,
            chat_template_kwargs=None,
            validator=ad.validate_fresh_python,
        )

    with pytest.raises(RuntimeError, match="cached_tokens=64"):
        us.run_chat_stream(
            port=30001,
            model_id="test-model",
            prompt="Write add(a, b) with run_self_tests().",
            max_tokens=128,
        )


def test_flush_cache_records_http_status_ok_and_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    # HTTP 200 success
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: _FakeStatusResponse(200))
    assert ad.flush_cache(30001, "sglang") == {"ok": True, "status": 200, "endpoint": "/flush_cache"}
    assert us.flush_cache(30001) == {"ok": True, "status": 200, "endpoint": "/flush_cache"}
    assert hs.flush_cache(30001) == {"ok": True, "status": 200, "endpoint": "/flush_cache"}
    assert ad.flush_cache(30001, "muse_inf") == {
        "ok": True,
        "status": None,
        "endpoint": "disabled_at_launch",
    }

    # HTTP 500 failure must report ok=False and preserve status code 500.
    def _raise_500(req, timeout=None):
        raise urllib.error.HTTPError(
            url=req.full_url,
            code=500,
            msg="Internal Server Error",
            hdrs=None,
            fp=io.BytesIO(b"fail"),
        )

    monkeypatch.setattr(urllib.request, "urlopen", _raise_500)
    res_ad = ad.flush_cache(30001, "sglang")
    assert res_ad["ok"] is False and res_ad["status"] == 500
    res_us = us.flush_cache(30001)
    assert res_us["ok"] is False and res_us["status"] == 500
    res_hs = hs.flush_cache(30001)
    assert res_hs["ok"] is False and res_hs["status"] == 500

    # Fallback: first endpoint returns 404, second returns 200.
    def _vllm_fallback(req, timeout=None):
        if req.full_url.endswith("/reset_prefix_cache"):
            raise urllib.error.HTTPError(req.full_url, 404, "Not Found", None, io.BytesIO(b""))
        return _FakeStatusResponse(200)

    monkeypatch.setattr(urllib.request, "urlopen", _vllm_fallback)
    res_fb = ad.flush_cache(30001, "vllm")
    assert res_fb == {"ok": True, "status": 200, "endpoint": "/flush_cache"}


def test_compare_arms_handles_none_and_flags_positive_cached_tokens() -> None:
    def _make_arm(label: str, summary_cached: Any, run_cached: Any) -> Dict[str, Any]:
        return {
            "label": label,
            "summary": {"all_pl_ok": True, "max_cached_tokens": summary_cached},
            "panels": {
                "fresh_control": {
                    "mean_decode_tps": 100.0,
                    "weighted_decode_tps": 100.0,
                    "runs": [
                        {
                            "name": "f1_spsc_deque",
                            "prompt_tokens": 200,
                            "completion_tokens": 100,
                            "cached_tokens": run_cached,
                            "decode_tps": 100.0,
                            "ttft_s": 0.1,
                            "content_chars": 500,
                            "content_sha256": "a" * 64,
                            "output_sha256": "b" * 64,
                            "echo_detected": False,
                            "patch_valid": True,
                        }
                    ],
                }
            },
        }

    clean = ad.compare_arms(_make_arm("base", None, None), _make_arm("cand", None, None))
    assert clean["contamination_errors"] == []
    assert clean["all_content_sha_match"] is True

    contaminated = ad.compare_arms(_make_arm("base", 0, 0), _make_arm("cand", 16, 16))
    assert "cand_cached_tokens_gt_0" in contaminated["contamination_errors"]
    assert any(err.startswith("cand_run_cached_tokens_gt_0:") for err in contaminated["contamination_errors"])


# ---------------------------------------------------------------------------
# 3. Isolated Subprocess Execution + Required `run_self_tests()`
# ---------------------------------------------------------------------------

def test_fresh_python_fails_closed_when_run_self_tests_missing() -> None:
    code_without_tests = "```python\ndef add(a: int, b: int) -> int:\n    return a + b\n```"
    res = ad.validate_fresh_python(code_without_tests)
    assert res["ast_ok"] is True
    assert res["fix_ok"] is False
    assert res["error"] is not None
    assert "missing_required_run_self_tests" in res["error"]

    # Warmup path explicitly opting out of self tests still succeeds.
    res_warmup = ad.validate_fresh_python(code_without_tests, require_self_tests=False)
    assert res_warmup["ast_ok"] is True
    assert res_warmup["fix_ok"] is True
    assert res_warmup["error"] is None


def test_fresh_python_fails_when_run_self_tests_not_callable() -> None:
    code_non_callable = "```python\nrun_self_tests = 42\n```"
    res = ad.validate_fresh_python(code_non_callable)
    assert res["ast_ok"] is True
    assert res["fix_ok"] is False
    assert res["error"] is not None
    assert "missing_required_run_self_tests" in res["error"]


def test_fresh_python_runs_in_isolated_subprocess_and_enforces_timeout() -> None:
    # 1) Verify execution runs in a child PID and cannot mutate parent os.environ.
    sentinel_key = "AGENTIC_SUBPROC_ISOLATION_TEST_SENTINEL"
    os.environ.pop(sentinel_key, None)
    parent_pid = os.getpid()
    code_env_mut = (
        "```python\n"
        "import os\n"
        "def run_self_tests():\n"
        f"    assert os.getpid() != {parent_pid}\n"
        f"    os.environ[{sentinel_key!r}] = 'mutated_in_child'\n"
        "```"
    )
    res_ok = ad.validate_fresh_python(code_env_mut)
    assert res_ok["ast_ok"] is True
    assert res_ok["fix_ok"] is True, res_ok
    assert sentinel_key not in os.environ

    # 2) Verify runaway infinite loop times out cleanly instead of hanging pytest.
    code_hang = "```python\ndef run_self_tests():\n    while True:\n        pass\n```"
    res_to = ad.validate_fresh_python(code_hang, timeout_s=0.4)
    assert res_to["ast_ok"] is True
    assert res_to["fix_ok"] is False
    assert res_to["error"] is not None
    assert "subprocess_timeout" in res_to["error"]


def test_router_assertions_pass_golden_and_fail_unpatched_in_subprocess() -> None:
    ok_unpatched, err_unpatched = ad.assert_router_fixes_all(ad.TARGET_FILE_SRC)
    assert ok_unpatched is False
    assert err_unpatched is not None

    golden = _make_golden_patched_router()
    ok_golden, err_golden = ad.assert_router_fixes_all(golden)
    assert ok_golden is True, err_golden
    assert err_golden is None


# ---------------------------------------------------------------------------
# 4. NIAH Content-Only Quality Gate (`benchmarks/quality_gate.py`)
# ---------------------------------------------------------------------------

_NIAH_NEEDLES = [
    (20, "NEEDLE_ALPHA_74921", "Alpha"),
    (55, "NEEDLE_BETA_38164", "Beta"),
    (92, "NEEDLE_GAMMA_90547", "Gamma"),
]


def _make_niah_resp(
    *,
    content: str = "",
    reasoning_content: str = "",
    reasoning: str = "",
) -> Dict[str, Any]:
    msg: Dict[str, Any] = {"content": content}
    if reasoning_content:
        msg["reasoning_content"] = reasoning_content
    if reasoning:
        msg["reasoning"] = reasoning
    return {
        "choices": [{"message": msg}],
        "usage": {"prompt_tokens": 128000, "completion_tokens": 64},
    }


def test_niah_fails_when_needles_only_in_reasoning_content() -> None:
    resp = _make_niah_resp(
        content="",
        reasoning_content=(
            "Found NEEDLE_ALPHA_74921, NEEDLE_BETA_38164, and NEEDLE_GAMMA_90547 in context."
        ),
    )
    out = qg.evaluate_niah_response(resp, _NIAH_NEEDLES, 128000, 1.25)
    assert out["passed"] is False
    assert all(v is False for v in out["found"].values())
    assert all(v is True for v in out["found_in_reasoning"].values())


def test_niah_fails_when_needles_only_in_reasoning_field() -> None:
    resp = _make_niah_resp(
        content="   ",
        reasoning="NEEDLE_ALPHA_74921 NEEDLE_BETA_38164 NEEDLE_GAMMA_90547",
    )
    out = qg.evaluate_niah_response(resp, _NIAH_NEEDLES, 128000, 1.0)
    assert out["passed"] is False
    assert all(v is False for v in out["found"].values())
    assert all(v is True for v in out["found_in_reasoning"].values())


@pytest.mark.parametrize(
    "inline_content",
    [
        "<think>NEEDLE_ALPHA_74921 NEEDLE_BETA_38164 NEEDLE_GAMMA_90547</think>",
        "to=self NEEDLE_ALPHA_74921 NEEDLE_BETA_38164 NEEDLE_GAMMA_90547 assistant to=user   ",
    ],
)
def test_niah_fails_when_needles_only_in_inline_thinking_tags(inline_content: str) -> None:
    resp = _make_niah_resp(content=inline_content)
    out = qg.evaluate_niah_response(resp, _NIAH_NEEDLES, 128000, 1.0)
    assert out["passed"] is False
    assert all(v is False for v in out["found"].values())


def test_niah_passes_only_when_all_three_needles_in_final_content() -> None:
    resp_ok = _make_niah_resp(
        content=(
            "Vault Alpha: NEEDLE_ALPHA_74921\n"
            "Vault Beta: NEEDLE_BETA_38164\n"
            "Vault Gamma: NEEDLE_GAMMA_90547"
        ),
        reasoning_content="Checking vaults...",
    )
    out_ok = qg.evaluate_niah_response(resp_ok, _NIAH_NEEDLES, 128000, 2.0)
    assert out_ok["passed"] is True
    assert all(v is True for v in out_ok["found"].values())

    # Missing even one needle in content (even if present in reasoning) MUST fail.
    resp_partial = _make_niah_resp(
        content="Vault Alpha: NEEDLE_ALPHA_74921\nVault Beta: NEEDLE_BETA_38164",
        reasoning_content="Gamma is NEEDLE_GAMMA_90547",
    )
    out_partial = qg.evaluate_niah_response(resp_partial, _NIAH_NEEDLES, 128000, 2.0)
    assert out_partial["passed"] is False
    assert out_partial["found"]["NEEDLE_GAMMA_90547"] is False
    assert out_partial["found_in_reasoning"]["NEEDLE_GAMMA_90547"] is True


# ---------------------------------------------------------------------------
# 5. Consistent Weighted Throughput Denominator (`benchmarks/bench_hybrid_spec.py`)
# ---------------------------------------------------------------------------

def test_decode_token_count_excludes_first_token() -> None:
    assert hs._decode_token_count(0) == 0
    assert hs._decode_token_count(1) == 0
    assert hs._decode_token_count(2) == 1
    assert hs._decode_token_count(512) == 511


def test_weighted_decode_tps_consistent_formula() -> None:
    rows_with_gen = [
        {"completion_tokens": 101, "gen_s": 0.5, "decode_s": 0.5},
        {"completion_tokens": 201, "gen_s": 1.0, "decode_s": 1.0},
        {"completion_tokens": 1, "gen_s": 0.5, "decode_s": 0.5},
    ]
    # Numerator: (100 + 200 + 0) = 300; Denominator: (0.5 + 1.0 + 0.5) = 2.0 -> 150.0
    assert hs._weighted_decode_tps(rows_with_gen) == 150.0

    # Legacy rows containing only `decode_s` (no `gen_s` key) fall back cleanly.
    rows_legacy = [
        {"completion_tokens": 101, "decode_s": 0.5},
        {"completion_tokens": 201, "decode_s": 1.0},
    ]
    assert hs._weighted_decode_tps(rows_legacy) == 200.0


def test_weighted_decode_tps_matches_committed_panel_l_baselines() -> None:
    expected = {
        "muse_inference_lf_600w.json": 502.55,
        "vllm_lf_600w.json": 463.64,
        "stock_sglang_lf_600w.json": 444.07,
        "stock_sglang_tuned_lf_600w.json": 427.66,
        "llama_cpp_lf_600w.json": 381.68,
    }
    hybrid_dir = REPO_ROOT / "benchmarks/results/hybrid_spec"
    for fname, exp_tps in expected.items():
        fpath = hybrid_dir / fname
        assert fpath.is_file(), f"Missing baseline receipt: {fpath}"
        data = json.loads(fpath.read_text(encoding="utf-8"))
        runs = data["panels"]["L_edit_panel_low"]["runs"]
        assert hs._weighted_decode_tps(runs) == exp_tps
