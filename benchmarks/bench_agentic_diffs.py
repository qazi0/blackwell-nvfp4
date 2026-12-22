#!/usr/bin/env python3
"""Agentic Diff Speculative Decoding Benchmark Suite (Phase 6).

Evaluates real coding-agent diff formats at both single-file (~4K prompt) and
realistic multi-file repository (~32K / ~64K prompt, with target FILE 0 placed
at the very start of the context, far outside any 1,024-token prompt window):

  1. `json_edit_file` : Claude Code / Cursor JSON tool call
                        {"tool": "edit_file", "path": ..., "old_string": ..., "new_string": ...}
  2. `search_replace` : Aider / Cursor multi-hunk AND module-scale
                        <<<<<<< SEARCH ... ======= ... >>>>>>> REPLACE blocks
  3. `unified_diff`   : Codex apply_patch / git unified diff
                        (--- a/..., +++ b/..., @@ ... @@ with ' '/'-'/'+' lines)
  4. `fresh_control`  : 2 zero-overlap fresh Python generation prompts
                        (strict zero-regression + greedy parity control)

Hard validators (all deterministic, zero external dependencies):
  - `json_edit_file` : json.loads(), exact keys, verbatim old_string in original,
                       min line span, replace(..., 1), ast.parse(), isolated subprocess assertions
  - `search_replace` : parses all SEARCH/REPLACE hunks, verbatim match of every SEARCH
                       block, min hunk count & span, sequential apply, ast.parse(), isolated subprocess assertions
  - `unified_diff`   : parses ---/+++/@@ headers, strict ' '/'-'/'+' prefixes, exact declared vs actual
                       hunk line counts, `git apply --check` + `git apply`, ast.parse(), isolated subprocess assertions
  - `fresh_control`  : ast.parse(), EOS, zero prompt echo, and isolated subprocess `run_self_tests()` (fail closed)

Supports `--engine {sglang,vllm,muse_inf}`, `--reasoning-effort`,
`--chat-template-kwargs`, strict `cached_tokens == 0`, `600 W` power-limit telemetry,
server-reported usage tokens only, and `--compare BASE CAND` exact greedy SHA-256 parity.
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

_BENCH_DIR = Path(__file__).resolve().parent
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))

import bench_hybrid_spec as _hspec  # noqa: E402

TARGET_REL_PATH = "src/telemetry_router.py"
TARGET_FILE_SRC: str = _hspec.MODULE_ROUTER
_EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()

ALL_PANELS: Tuple[str, ...] = (
    "json_edit_file",
    "search_replace",
    "unified_diff",
    "fresh_control",
)


# ---------------------------------------------------------------------------
# Multi-File Repository Snapshot Builder (FILE 0 Always At The Very Start)
# ---------------------------------------------------------------------------

def _make_companion_module(idx: int) -> str:
    """Deterministic varied Python repository modules (~260-310 tokens each)."""
    kind = idx % 6
    if kind == 0:
        return (
            f"### FILE {idx}: src/services/worker_{idx:04d}.py\n"
            f"```python\n"
            f"class StreamWorker{idx:04d}:\n"
            f"    def __init__(self, shard_id: int = {idx}, budget_ms: float = {(idx % 17 + 1) * 2.5:.1f}) -> None:\n"
            f"        self.shard_id = shard_id\n"
            f"        self.budget_ms = budget_ms\n"
            f"        self.processed = 0\n"
            f"        self.rejected = 0\n\n"
            f"    def score_batch(self, values: list[float], bias: float = {(idx % 9) * 0.125:.3f}) -> float:\n"
            f"        acc = bias\n"
            f"        for pos, val in enumerate(values):\n"
            f"            weight = ((pos + {idx}) % 13 + 1) * 0.0625\n"
            f"            acc += val * weight\n"
            f"        self.processed += len(values)\n"
            f"        return round(acc, 6)\n\n"
            f"    def health(self) -> dict[str, float]:\n"
            f"        total = float(self.processed + self.rejected + 1)\n"
            f"        return {{'shard': float(self.shard_id), 'budget_ms': self.budget_ms, 'ok': self.processed / total}}\n"
            f"```\n\n"
        )
    if kind == 1:
        return (
            f"### FILE {idx}: src/storage/wal_segment_{idx:04d}.py\n"
            f"```python\n"
            f"import zlib\n\n"
            f"class WalSegment{idx:04d}:\n"
            f"    MAGIC = b'WL{idx % 90 + 10}'\n\n"
            f"    def __init__(self, max_bytes: int = {(idx % 8 + 1) * 65536}) -> None:\n"
            f"        self.max_bytes = max_bytes\n"
            f"        self.records: list[tuple[int, bytes]] = []\n"
            f"        self.used_bytes = 0\n\n"
            f"    def append(self, seq: int, payload: bytes) -> bool:\n"
            f"        if self.used_bytes + len(payload) > self.max_bytes:\n"
            f"            return False\n"
            f"        self.records.append((seq, payload))\n"
            f"        self.used_bytes += len(payload)\n"
            f"        return True\n\n"
            f"    def checksum(self) -> int:\n"
            f"        crc = 0\n"
            f"        for _, body in self.records:\n"
            f"            crc = zlib.crc32(body, crc)\n"
            f"        return crc & 0xFFFFFFFF\n"
            f"```\n\n"
        )
    if kind == 2:
        return (
            f"### FILE {idx}: src/limits/quota_guard_{idx:04d}.py\n"
            f"```python\n"
            f"class QuotaGuard{idx:04d}:\n"
            f"    def __init__(self, burst: float = {(idx % 12 + 4) * 10.0:.1f}, rate: float = {(idx % 7 + 1) * 5.0:.1f}) -> None:\n"
            f"        self.burst = burst\n"
            f"        self.rate = rate\n"
            f"        self.tokens = burst\n"
            f"        self.last_ts = 0.0\n\n"
            f"    def allow(self, now_s: float, cost: float = 1.0) -> bool:\n"
            f"        elapsed = max(0.0, now_s - self.last_ts)\n"
            f"        self.tokens = min(self.burst, self.tokens + elapsed * self.rate)\n"
            f"        self.last_ts = now_s\n"
            f"        if self.tokens < cost:\n"
            f"            return False\n"
            f"        self.tokens -= cost\n"
            f"        return True\n"
            f"```\n\n"
        )
    if kind == 3:
        return (
            f"### FILE {idx}: src/routing/circuit_{idx:04d}.py\n"
            f"```python\n"
            f"class CircuitBreaker{idx:04d}:\n"
            f"    def __init__(self, fail_limit: int = {idx % 5 + 3}, cooldown_s: float = {(idx % 6 + 2) * 1.5:.1f}) -> None:\n"
            f"        self.fail_limit = fail_limit\n"
            f"        self.cooldown_s = cooldown_s\n"
            f"        self.failures = 0\n"
            f"        self.opened_at = -1.0\n\n"
            f"    def record_failure(self, now_s: float) -> bool:\n"
            f"        self.failures += 1\n"
            f"        if self.failures >= self.fail_limit:\n"
            f"            self.opened_at = now_s\n"
            f"            return True\n"
            f"        return False\n\n"
            f"    def is_open(self, now_s: float) -> bool:\n"
            f"        return self.opened_at >= 0.0 and (now_s - self.opened_at) < self.cooldown_s\n"
            f"```\n\n"
        )
    if kind == 4:
        return (
            f"### FILE {idx}: src/metrics/histogram_{idx:04d}.py\n"
            f"```python\n"
            f"class LatencySketch{idx:04d}:\n"
            f"    BOUNDS = (1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0)\n\n"
            f"    def __init__(self, metric_tag: str = 'svc_{idx:04d}') -> None:\n"
            f"        self.metric_tag = metric_tag\n"
            f"        self.counts = [0] * (len(self.BOUNDS) + 1)\n"
            f"        self.total = 0\n\n"
            f"    def observe(self, ms: float) -> None:\n"
            f"        self.total += 1\n"
            f"        for i, b in enumerate(self.BOUNDS):\n"
            f"            if ms <= b:\n"
            f"                self.counts[i] += 1\n"
            f"                return\n"
            f"        self.counts[-1] += 1\n"
            f"```\n\n"
        )
    return (
        f"### FILE {idx}: src/schemas/validator_{idx:04d}.py\n"
        f"```python\n"
        f"class SchemaValidator{idx:04d}:\n"
        f"    REQUIRED = ('tenant', 'device', 'metric', 'ts', 'val')\n\n"
        f"    def __init__(self, max_tags: int = {idx % 10 + 6}) -> None:\n"
        f"        self.max_tags = max_tags\n"
        f"        self.validated = 0\n\n"
        f"    def check(self, record: dict[str, object]) -> list[str]:\n"
        f"        errors = [k for k in self.REQUIRED if k not in record]\n"
        f"        tags = record.get('tags')\n"
        f"        if isinstance(tags, dict) and len(tags) > self.max_tags:\n"
        f"            errors.append('too_many_tags')\n"
        f"        if not errors:\n"
        f"            self.validated += 1\n"
        f"        return errors\n"
        f"```\n\n"
    )


def build_repo_snapshot(target_k: int) -> str:
    """Build a deterministic repository snapshot of ~`target_k`K tokens with FILE 0 at the start."""
    target_toks = max(4, int(target_k)) * 1024
    # Reserve ~2.0K tokens for FILE 0 + prompt instructions + chat template overhead.
    # Each companion module averages ~180 BPE tokens (~690 chars).
    filler_toks = max(1800, target_toks - 2000)
    num_companions = max(11, filler_toks // 180)
    parts = [
        f"### FILE 0: {TARGET_REL_PATH}\n"
        "```python\n"
        + TARGET_FILE_SRC
        + "```\n\n"
    ]
    for i in range(1, num_companions + 1):
        parts.append(_make_companion_module(i))
    return "".join(parts)


# ---------------------------------------------------------------------------
# Functional Runtime Fix Assertions (Executed In Isolated Subprocess)
# ---------------------------------------------------------------------------

_SUBPROC_TIMEOUT_S = 10.0

_ISOLATED_HARNESS_PREFIX = """
import asyncio
import dataclasses
import sys
import types

if sys.version_info < (3, 10):
    _orig_dc = dataclasses.dataclass
    def _compat_dc(*args, **kwargs):
        kwargs.pop("slots", None)
        return _orig_dc(*args, **kwargs)
    dataclasses.dataclass = _compat_dc
"""

_GROUP_A_CHECK_SRC = r"""
with open("telemetry_router.py", "r", encoding="utf-8") as _f:
    _src = _f.read()

if "async with self._lock:" not in _src:
    raise AssertionError("missing `async with self._lock:` in submit()")
if "self._lock.release()" in _src:
    raise AssertionError("manual self._lock.release() still present")

ns = {}
exec(compile(_src, "src/telemetry_router.py", "exec"), ns)
TelemetryRouter = ns["TelemetryRouter"]
SinkConfig = ns["SinkConfig"]
TelemetryEvent = ns["TelemetryEvent"]
cfg = SinkConfig(sink_id="s1", endpoint="http://localhost")

def failing_iter():
    yield TelemetryEvent("t1", "d1", "m1", 1000, 1.0)
    raise RuntimeError("boom")

async def _check() -> None:
    empty_router = TelemetryRouter(num_partitions=0, sink_config=cfg, transport=lambda *a: True)
    st = empty_router.stats()
    if float(st["avg_utilization"]) != 0.0:
        raise AssertionError(f"empty_router avg_utilization={st['avg_utilization']} != 0.0")

    router = TelemetryRouter(num_partitions=2, sink_config=cfg, transport=lambda *a: True)
    try:
        await router.submit(failing_iter())
    except RuntimeError:
        pass
    if router._lock.locked():
        raise AssertionError("router._lock remained locked after exception")
    cnt = await router.submit([TelemetryEvent("t1", "d1", "m1", 1001, 2.0)])
    if cnt != 1:
        raise AssertionError(f"expected accepted=1, got {cnt}")

asyncio.run(_check())
print("__AGENTIC_CHECK_OK__")
"""

_GROUP_B_CHECK_SRC = r"""
with open("telemetry_router.py", "r", encoding="utf-8") as _f:
    _src = _f.read()

ns = {}
exec(compile(_src, "src/telemetry_router.py", "exec"), ns)
PartitionBuffer = ns["PartitionBuffer"]
RetryPolicy = ns["RetryPolicy"]
TelemetryEvent = ns["TelemetryEvent"]

buf0 = PartitionBuffer(partition_id=0, capacity=0)
if float(buf0.utilization()) != 0.0:
    raise AssertionError(f"capacity=0 utilization={buf0.utilization()} != 0.0")
buf_neg = PartitionBuffer(partition_id=0, capacity=-5)
if float(buf_neg.utilization()) != 0.0:
    raise AssertionError(f"capacity=-5 utilization={buf_neg.utilization()} != 0.0")

buf = PartitionBuffer(partition_id=0, capacity=4)
buf.push(TelemetryEvent("t1", "d1", "m1", 1000, 1.0))
if buf.pop_batch(0) != [] or buf.pop_batch(-3) != [] or buf.depth != 1:
    raise AssertionError("pop_batch(limit<=0) failed to return [] cleanly")

rp = RetryPolicy(max_retries=4, base_backoff_ms=50, cap_ms=10000)
if abs(rp.delay_s(-2) - 0.05) > 1e-9:
    raise AssertionError(f"delay_s(-2)={rp.delay_s(-2)} != 0.05")
if abs(rp.delay_s(2) - 0.2) > 1e-9:
    raise AssertionError(f"delay_s(2)={rp.delay_s(2)} != 0.2")
print("__AGENTIC_CHECK_OK__")
"""


def _run_isolated_python(
    *,
    files: Dict[str, str],
    driver_src: str,
    timeout_s: float = _SUBPROC_TIMEOUT_S,
) -> Tuple[bool, Optional[str]]:
    """Run untrusted model-generated Python in an isolated (-I) subprocess with timeout."""
    with tempfile.TemporaryDirectory(prefix="agentic_eval_") as td:
        for rel_name, content in files.items():
            full_path = os.path.join(td, rel_name)
            os.makedirs(os.path.dirname(full_path) or td, exist_ok=True)
            with open(full_path, "w", encoding="utf-8") as fh:
                fh.write(content)
        driver_path = os.path.join(td, "_run_eval_driver.py")
        with open(driver_path, "w", encoding="utf-8") as fh:
            fh.write(_ISOLATED_HARNESS_PREFIX + "\n" + driver_src)
        env = {
            "PATH": os.environ.get("PATH", ""),
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-B", driver_path],
                cwd=td,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return False, f"subprocess_timeout ({timeout_s:.1f}s)"
        except Exception as exc:
            return False, f"subprocess_error: {exc.__class__.__name__}: {exc}"

        if proc.returncode == 0 and "__AGENTIC_CHECK_OK__" in proc.stdout:
            return True, None
        stderr_lines = [ln.strip() for ln in proc.stderr.splitlines() if ln.strip()]
        detail = stderr_lines[-1] if stderr_lines else f"exit_code={proc.returncode}"
        return False, detail


def assert_router_fixes_group_a(patched_src: str) -> Tuple[bool, Optional[str]]:
    """Verify TelemetryRouter fixes in an isolated subprocess."""
    return _run_isolated_python(
        files={"telemetry_router.py": patched_src},
        driver_src=_GROUP_A_CHECK_SRC,
    )


def assert_router_fixes_group_b(patched_src: str) -> Tuple[bool, Optional[str]]:
    """Verify PartitionBuffer + RetryPolicy fixes in an isolated subprocess."""
    return _run_isolated_python(
        files={"telemetry_router.py": patched_src},
        driver_src=_GROUP_B_CHECK_SRC,
    )


def assert_router_fixes_all(patched_src: str) -> Tuple[bool, Optional[str]]:
    """Verify ALL 5 targeted bug fixes across PartitionBuffer, RetryPolicy, and TelemetryRouter."""
    ok_b, err_b = assert_router_fixes_group_b(patched_src)
    if not ok_b:
        return False, err_b
    ok_a, err_a = assert_router_fixes_group_a(patched_src)
    if not ok_a:
        return False, err_a
    return True, None


# ---------------------------------------------------------------------------
# Content Normalization & Hard Patch Validators
# ---------------------------------------------------------------------------

def strip_inline_reasoning(content_text: str) -> str:
    """Remove inline reasoning prefixes (e.g. vLLM `to=self...assistant to=user` or `<think>`)."""
    rest = content_text
    rest = re.sub(r"<think>.*?</think>", "", rest, flags=re.DOTALL | re.IGNORECASE)
    m = re.search(r"to=self.*?assistant\s+to=user\s*", rest, flags=re.DOTALL | re.IGNORECASE)
    if m:
        rest = rest[m.end() :]
    return rest.strip()


def _unwrap_fence(text: str) -> str:
    stripped = text.strip()
    m = re.search(r"```(?:json|diff|patch|python|py|text)?\s*\n(.*?)```", stripped, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1)
    if stripped.startswith("```"):
        nl = stripped.find("\n")
        if nl != -1:
            return stripped[nl + 1 :].rstrip("`").strip()
    return stripped


def validate_json_edit_file(
    *,
    content_text: str,
    original_src: str,
    expected_path: str,
    min_old_lines: int,
    fix_checker: Callable[[str], Tuple[bool, Optional[str]]],
    tool_key: str = "tool",
    tool_value: str = "edit_file",
    path_key: str = "path",
    old_key: str = "old_string",
    new_key: str = "new_string",
) -> Dict[str, Any]:
    cleaned = strip_inline_reasoning(content_text)
    raw = _unwrap_fence(cleaned).strip()
    # If surrounding prose remains around JSON object, slice outermost { ... }.
    if not raw.startswith("{"):
        lbrace = raw.find("{")
        rbrace = raw.rfind("}")
        if lbrace != -1 and rbrace > lbrace:
            raw = raw[lbrace : rbrace + 1]

    out: Dict[str, Any] = {
        "format_ok": False,
        "applied_ok": False,
        "ast_ok": False,
        "fix_ok": False,
        "hunks_found": 0,
        "matched_lines": 0,
        "error": None,
    }
    if not raw:
        out["error"] = "empty_content"
        return out

    try:
        obj = json.loads(raw)
    except Exception as exc:
        out["error"] = f"json_parse_error: {exc}"
        return out

    if not isinstance(obj, dict):
        out["error"] = "json_root_not_object"
        return out
    if obj.get(tool_key) != tool_value:
        out["error"] = f"wrong_{tool_key}: {obj.get(tool_key)!r}"
        return out
    if obj.get(path_key) != expected_path:
        out["error"] = f"wrong_{path_key}: {obj.get(path_key)!r} != {expected_path!r}"
        return out
    old_str = obj.get(old_key)
    new_str = obj.get(new_key)
    if not isinstance(old_str, str) or not isinstance(new_str, str):
        out["error"] = f"missing_{old_key}_or_{new_key}"
        return out
    old_lines = old_str.splitlines()
    out["hunks_found"] = 1
    out["matched_lines"] = len(old_lines)
    if len(old_lines) < min_old_lines:
        out["error"] = f"old_string_too_short: {len(old_lines)} < {min_old_lines}"
        return out
    if new_str == old_str:
        out["error"] = "noop_edit_identical"
        return out
    out["format_ok"] = True

    if old_str not in original_src:
        # Allow a single trailing newline mismatch between original block and JSON string.
        if old_str.rstrip("\n") in original_src:
            old_str = old_str.rstrip("\n")
            new_str = new_str.rstrip("\n")
        else:
            out["error"] = "old_string_not_found_verbatim"
            return out

    patched = original_src.replace(old_str, new_str, 1)
    if patched == original_src:
        out["error"] = "patch_made_no_change"
        return out
    out["applied_ok"] = True

    try:
        ast.parse(patched)
        out["ast_ok"] = True
    except SyntaxError as exc:
        out["error"] = f"ast_error: {exc.msg} (line {exc.lineno})"
        return out

    fix_ok, fix_err = fix_checker(patched)
    out["fix_ok"] = fix_ok
    if not fix_ok:
        out["error"] = f"fix_assertion_failed: {fix_err}"
    return out


_SR_BLOCK_RE = re.compile(
    r"<{7}\s*SEARCH\r?\n(.*?)\r?\n={7}\r?\n(.*?)\r?\n>{7}\s*REPLACE",
    re.DOTALL,
)


def validate_search_replace(
    *,
    content_text: str,
    original_src: str,
    min_hunks: int,
    min_total_search_lines: int,
    fix_checker: Callable[[str], Tuple[bool, Optional[str]]],
) -> Dict[str, Any]:
    cleaned = strip_inline_reasoning(content_text)
    out: Dict[str, Any] = {
        "format_ok": False,
        "applied_ok": False,
        "ast_ok": False,
        "fix_ok": False,
        "hunks_found": 0,
        "matched_lines": 0,
        "error": None,
    }
    if not cleaned:
        out["error"] = "empty_content"
        return out

    matches = list(_SR_BLOCK_RE.finditer(cleaned))
    out["hunks_found"] = len(matches)
    if len(matches) < min_hunks:
        out["error"] = f"too_few_sr_hunks: {len(matches)} < {min_hunks}"
        return out

    total_lines = 0
    current = original_src
    for idx, m in enumerate(matches):
        search_txt = m.group(1)
        replace_txt = m.group(2)
        total_lines += len(search_txt.splitlines())
        if search_txt == replace_txt:
            out["error"] = f"hunk_{idx}_noop"
            return out
        if search_txt not in current:
            out["error"] = f"hunk_{idx}_search_not_found_verbatim"
            return out
        current = current.replace(search_txt, replace_txt, 1)

    out["matched_lines"] = total_lines
    if total_lines < min_total_search_lines:
        out["error"] = f"search_span_too_short: {total_lines} < {min_total_search_lines}"
        return out
    out["format_ok"] = True
    if current == original_src:
        out["error"] = "patch_made_no_change"
        return out
    out["applied_ok"] = True

    try:
        ast.parse(current)
        out["ast_ok"] = True
    except SyntaxError as exc:
        out["error"] = f"ast_error: {exc.msg} (line {exc.lineno})"
        return out

    fix_ok, fix_err = fix_checker(current)
    out["fix_ok"] = fix_ok
    if not fix_ok:
        out["error"] = f"fix_assertion_failed: {fix_err}"
    return out


_UDIFF_HUNK_HDR_RE = re.compile(
    r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(?:\s.*)?$"
)


def validate_unified_diff(
    *,
    content_text: str,
    original_src: str,
    expected_path: str,
    min_hunks: int,
    min_context_lines: int,
    fix_checker: Callable[[str], Tuple[bool, Optional[str]]],
) -> Dict[str, Any]:
    """Strictly validate standard git unified diff: exact hunk counts + `git apply --check`."""
    cleaned = strip_inline_reasoning(content_text)
    raw = _unwrap_fence(cleaned)
    out: Dict[str, Any] = {
        "format_ok": False,
        "applied_ok": False,
        "ast_ok": False,
        "fix_ok": False,
        "hunks_found": 0,
        "matched_lines": 0,
        "error": None,
    }
    if not raw.strip():
        out["error"] = "empty_content"
        return out

    lines = raw.splitlines()
    old_a = f"--- a/{expected_path}"
    old_plain = f"--- {expected_path}"
    new_b = f"+++ b/{expected_path}"
    new_plain = f"+++ {expected_path}"

    def _matches_header(ln: str, prefix: str) -> bool:
        return ln == prefix or ln.startswith(prefix + "\t") or ln.startswith(prefix + " ")

    old_hdrs = [ln for ln in lines if ln.startswith("--- ")]
    new_hdrs = [ln for ln in lines if ln.startswith("+++ ")]
    if not old_hdrs or not new_hdrs:
        out["error"] = "missing_unified_diff_file_headers"
        return out

    all_old_a = all(_matches_header(ln, old_a) for ln in old_hdrs)
    all_old_plain = all(_matches_header(ln, old_plain) for ln in old_hdrs)
    all_new_b = all(_matches_header(ln, new_b) for ln in new_hdrs)
    all_new_plain = all(_matches_header(ln, new_plain) for ln in new_hdrs)

    if not ((all_old_a and all_new_b) or (all_old_plain and all_new_plain)):
        out["error"] = "missing_or_unexpected_unified_diff_file_headers"
        return out
    p_strip = 1 if (all_old_a and all_new_b) else 0

    hunks: List[Tuple[Tuple[int, int, int, int], List[str]]] = []
    cur_hdr: Optional[Tuple[int, int, int, int]] = None
    cur_lines: Optional[List[str]] = None
    for ln in lines:
        if ln.startswith("@@"):
            m = _UDIFF_HUNK_HDR_RE.match(ln)
            if not m:
                out["error"] = f"malformed_hunk_header: {ln[:60]!r}"
                return out
            if cur_hdr is not None and cur_lines is not None:
                hunks.append((cur_hdr, cur_lines))
            old_start = int(m.group(1))
            old_count = int(m.group(2)) if m.group(2) is not None else 1
            new_start = int(m.group(3))
            new_count = int(m.group(4)) if m.group(4) is not None else 1
            cur_hdr = (old_start, old_count, new_start, new_count)
            cur_lines = []
        elif cur_hdr is not None and cur_lines is not None:
            if ln.startswith((" ", "-", "+")):
                cur_lines.append(ln)
            elif ln.startswith("\\ No newline"):
                continue
            elif ln.startswith(("diff --git ", "--- ", "+++ ")):
                hunks.append((cur_hdr, cur_lines))
                cur_hdr = None
                cur_lines = None
            else:
                out["error"] = f"invalid_hunk_line_prefix: {ln[:40]!r}"
                return out
    if cur_hdr is not None and cur_lines is not None:
        hunks.append((cur_hdr, cur_lines))

    out["hunks_found"] = len(hunks)
    if len(hunks) < min_hunks:
        out["error"] = f"too_few_diff_hunks: {len(hunks)} < {min_hunks}"
        return out

    total_ctx = 0
    total_old = 0
    for idx, ((old_start, old_count, new_start, new_count), hlines) in enumerate(hunks):
        act_old = 0
        act_new = 0
        has_change = False
        for hl in hlines:
            tag = hl[0]
            if tag == " ":
                total_ctx += 1
                act_old += 1
                act_new += 1
            elif tag == "-":
                act_old += 1
                has_change = True
            elif tag == "+":
                act_new += 1
                has_change = True
        if not has_change or (act_old == 0 and act_new == 0):
            out["error"] = f"hunk_{idx}_empty_or_noop"
            return out
        if act_old != old_count or act_new != new_count:
            out["error"] = (
                f"hunk_{idx}_count_mismatch: declared -{old_start},{old_count} +{new_start},{new_count}, "
                f"got -{act_old}/+{act_new}"
            )
            return out
        total_old += act_old

    out["matched_lines"] = total_old
    if total_ctx < min_context_lines:
        out["error"] = f"too_few_context_lines: {total_ctx} < {min_context_lines}"
        return out

    patch_text = raw if raw.endswith("\n") else (raw + "\n")
    with tempfile.TemporaryDirectory(prefix="udiff_git_apply_") as td:
        target_file = os.path.join(td, expected_path)
        os.makedirs(os.path.dirname(target_file) or td, exist_ok=True)
        with open(target_file, "w", encoding="utf-8") as fh:
            fh.write(original_src)
        patch_file = os.path.join(td, "_candidate.patch")
        with open(patch_file, "w", encoding="utf-8") as fh:
            fh.write(patch_text)

        chk = subprocess.run(
            ["git", "apply", "--check", f"-p{p_strip}", patch_file],
            cwd=td,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if chk.returncode != 0:
            err_msg = (chk.stderr or chk.stdout or "").strip().splitlines()
            out["error"] = f"git_apply_check_failed: {err_msg[0] if err_msg else chk.returncode}"
            return out
        out["format_ok"] = True

        app = subprocess.run(
            ["git", "apply", f"-p{p_strip}", patch_file],
            cwd=td,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if app.returncode != 0:
            err_msg = (app.stderr or app.stdout or "").strip().splitlines()
            out["error"] = f"git_apply_failed: {err_msg[0] if err_msg else app.returncode}"
            return out
        with open(target_file, "r", encoding="utf-8") as fh:
            patched = fh.read()

    if patched == original_src:
        out["error"] = "patch_made_no_change"
        return out
    out["applied_ok"] = True

    try:
        ast.parse(patched)
        out["ast_ok"] = True
    except SyntaxError as exc:
        out["error"] = f"ast_error: {exc.msg} (line {exc.lineno})"
        return out

    fix_ok, fix_err = fix_checker(patched)
    out["fix_ok"] = fix_ok
    if not fix_ok:
        out["error"] = f"fix_assertion_failed: {fix_err}"
    return out


def validate_codex_apply_patch(
    *,
    content_text: str,
    original_src: str,
    expected_path: str,
    min_hunks: int,
    min_context_lines: int,
    fix_checker: Callable[[str], Tuple[bool, Optional[str]]],
) -> Dict[str, Any]:
    """Validate Codex apply_patch grammar: *** Begin Patch / *** Update File: <path> / @@ / *** End Patch."""
    cleaned = strip_inline_reasoning(content_text)
    raw = _unwrap_fence(cleaned)
    out: Dict[str, Any] = {
        "format_ok": False,
        "applied_ok": False,
        "ast_ok": False,
        "fix_ok": False,
        "hunks_found": 0,
        "matched_lines": 0,
        "error": None,
    }
    if not raw.strip():
        out["error"] = "empty_content"
        return out

    lines = raw.splitlines()
    try:
        begin_idx = next(i for i, ln in enumerate(lines) if ln.strip() == "*** Begin Patch")
    except StopIteration:
        out["error"] = "missing_begin_patch_header"
        return out
    try:
        end_idx = next(i for i in range(begin_idx + 1, len(lines)) if ln_eq(lines[i], "*** End Patch"))
    except StopIteration:
        out["error"] = "missing_end_patch_footer"
        return out

    body_lines = lines[begin_idx + 1 : end_idx]
    expected_upd = f"*** Update File: {expected_path}"
    if not any(ln.strip() == expected_upd for ln in body_lines):
        out["error"] = f"missing_update_file_header: {expected_upd}"
        return out

    hunks: List[List[str]] = []
    cur_hunk: Optional[List[str]] = None
    in_file = False
    for ln in body_lines:
        if ln.strip() == expected_upd:
            in_file = True
            continue
        if not in_file:
            continue
        if ln.startswith("*** "):
            break
        if ln.startswith("@@"):
            if cur_hunk is not None:
                hunks.append(cur_hunk)
            cur_hunk = []
        elif cur_hunk is not None:
            if ln.startswith((" ", "-", "+")):
                cur_hunk.append(ln)
            elif ln == "":
                cur_hunk.append(" ")
            else:
                out["error"] = f"invalid_codex_hunk_line: {ln[:40]!r}"
                return out
    if cur_hunk is not None:
        hunks.append(cur_hunk)

    out["hunks_found"] = len(hunks)
    if len(hunks) < min_hunks:
        out["error"] = f"too_few_codex_hunks: {len(hunks)} < {min_hunks}"
        return out

    total_ctx = 0
    total_old = 0
    current = original_src
    for idx, hlines in enumerate(hunks):
        old_part: List[str] = []
        new_part: List[str] = []
        for hl in hlines:
            tag = hl[0]
            body = hl[1:]
            if tag == " ":
                total_ctx += 1
                old_part.append(body)
                new_part.append(body)
            elif tag == "-":
                old_part.append(body)
            elif tag == "+":
                new_part.append(body)
        old_block = "\n".join(old_part)
        new_block = "\n".join(new_part)
        total_old += len(old_part)
        if not old_part or old_block == new_block:
            out["error"] = f"hunk_{idx}_empty_or_noop"
            return out
        if old_block not in current:
            out["error"] = f"hunk_{idx}_old_lines_not_found_verbatim"
            return out
        current = current.replace(old_block, new_block, 1)

    out["matched_lines"] = total_old
    if total_ctx < min_context_lines:
        out["error"] = f"too_few_context_lines: {total_ctx} < {min_context_lines}"
        return out
    out["format_ok"] = True
    if current == original_src:
        out["error"] = "patch_made_no_change"
        return out
    out["applied_ok"] = True

    try:
        ast.parse(current)
        out["ast_ok"] = True
    except SyntaxError as exc:
        out["error"] = f"ast_error: {exc.msg} (line {exc.lineno})"
        return out

    fix_ok, fix_err = fix_checker(current)
    out["fix_ok"] = fix_ok
    if not fix_ok:
        out["error"] = f"fix_assertion_failed: {fix_err}"
    return out


def ln_eq(line: str, expected: str) -> bool:
    return line.strip() == expected


def validate_fresh_python(
    content_text: str,
    *,
    require_self_tests: bool = True,
    timeout_s: float = _SUBPROC_TIMEOUT_S,
) -> Dict[str, Any]:
    """Validate fresh Python code in an isolated subprocess; fail closed if run_self_tests is missing."""
    cleaned = strip_inline_reasoning(content_text)
    code = _hspec.extract_python_code(cleaned)
    out: Dict[str, Any] = {
        "format_ok": bool(code),
        "applied_ok": bool(code),
        "ast_ok": False,
        "fix_ok": False,
        "hunks_found": 1 if code else 0,
        "matched_lines": len(code.splitlines()) if code else 0,
        "error": None,
    }
    if not code:
        out["error"] = "empty_content"
        return out
    try:
        ast.parse(code)
        out["ast_ok"] = True
    except SyntaxError as exc:
        out["error"] = f"ast_error: {exc.msg} (line {exc.lineno})"
        return out

    driver = (
        'with open("candidate.py", "r", encoding="utf-8") as _f:\n'
        "    _src = _f.read()\n"
        'ns = {"__name__": "__fresh_eval__"}\n'
        'exec(compile(_src, "<fresh_control>", "exec"), ns)\n'
        'fn = ns.get("run_self_tests")\n'
        f"require_st = {bool(require_self_tests)!r}\n"
        "if require_st:\n"
        "    if not callable(fn):\n"
        '        raise RuntimeError("missing_required_run_self_tests")\n'
        "    fn()\n"
        "elif callable(fn):\n"
        "    fn()\n"
        'print("__AGENTIC_CHECK_OK__")\n'
    )
    ok, err = _run_isolated_python(
        files={"candidate.py": code},
        driver_src=driver,
        timeout_s=timeout_s,
    )
    out["fix_ok"] = ok
    if not ok:
        out["error"] = f"self_test_failed: {err}"
    return out


# ---------------------------------------------------------------------------
# Prompt Suite Builders (4 Panels, 9 Deterministic Prompts)
# ---------------------------------------------------------------------------

def build_prompt_suite(repo_ctx_k: int) -> Dict[str, List[Dict[str, Any]]]:
    """Construct all 4 benchmark panels for single-file (~4K) and multi-file repo (~`repo_ctx_k`K)."""
    snap_4k = build_repo_snapshot(4)
    snap_repo = build_repo_snapshot(repo_ctx_k)

    # Panel 1: json_edit_file (Claude Code / Cursor JSON tool call)
    json_edit_4k_prompt = (
        f"You are a coding agent editing `{TARGET_REL_PATH}` (FILE 0 at the top of this repository).\n"
        "Respond with ONLY a single valid JSON object (no surrounding prose, no extra keys) matching this exact schema:\n"
        '{"tool": "edit_file", "path": "src/telemetry_router.py", "old_string": "...", "new_string": "..."}\n\n'
        "Requirements:\n"
        "1. `old_string` MUST copy the ENTIRE `class TelemetryRouter:` block verbatim from `src/telemetry_router.py`, "
        "starting at `class TelemetryRouter:` and ending at the closing `        }` line of `def stats(self)`.\n"
        "2. `new_string` MUST keep every docstring, signature, comment, blank line, and surrounding method verbatim "
        "EXCEPT for these two bug fixes:\n"
        "   a) In `TelemetryRouter.submit()`, replace manual `await self._lock.acquire()` / `self._lock.release()` "
        "with `async with self._lock:`.\n"
        "   b) In `TelemetryRouter.stats()`, guard `len(self.partitions) == 0` so `avg_utilization` is `0.0` "
        "instead of dividing by zero.\n\n"
        + snap_4k
        + f"Output ONLY the single valid JSON `edit_file` tool-call object for `{TARGET_REL_PATH}`."
    )

    json_edit_repo_prompt = (
        f"You are a coding agent editing `{TARGET_REL_PATH}` (FILE 0 at the very top of this {repo_ctx_k}K repository).\n"
        "Respond with ONLY a single valid JSON object (no surrounding prose, no extra keys) matching this exact schema:\n"
        '{"tool": "edit_file", "path": "src/telemetry_router.py", "old_string": "...", "new_string": "..."}\n\n'
        "Requirements:\n"
        "1. `old_string` MUST copy the ENTIRE contiguous region from `class PartitionBuffer:` through the final line "
        "`return attempt < self.max_retries` of `class RetryPolicy:` verbatim from `src/telemetry_router.py`.\n"
        "2. `new_string` MUST keep every docstring, signature, blank line, and surrounding line verbatim EXCEPT for "
        "these three bug fixes:\n"
        "   a) In `PartitionBuffer.pop_batch()`, if `limit <= 0`, return `[]` immediately.\n"
        "   b) In `PartitionBuffer.utilization()`, if `self.capacity <= 0`, return `0.0`.\n"
        "   c) In `RetryPolicy.delay_s()`, clamp negative attempts via `attempt = max(0, attempt)` before computing `raw_ms`.\n\n"
        + snap_repo
        + f"Output ONLY the single valid JSON `edit_file` tool-call object for `{TARGET_REL_PATH}`."
    )

    # Panel 2: search_replace (Aider / Cursor SEARCH/REPLACE blocks)
    sr_multi_instructions = (
        f"You are a coding agent editing `{TARGET_REL_PATH}` (FILE 0 at the top of this repository).\n"
        "Output ONLY three `SEARCH/REPLACE` blocks using exact markers:\n"
        "<<<<<<< SEARCH\n<exact verbatim lines>\n=======\n<replacement lines>\n>>>>>>> REPLACE\n\n"
        "Requirements (zero prose outside the three blocks):\n"
        "1. Hunk 1: Match the ENTIRE `class PartitionBuffer:` block verbatim. Apply two fixes while keeping all other lines exact:\n"
        "   - In `pop_batch()`, return `[]` immediately if `limit <= 0`.\n"
        "   - In `utilization()`, return `0.0` if `self.capacity <= 0`.\n"
        "2. Hunk 2: Match the ENTIRE `class RetryPolicy:` block verbatim. Apply one fix while keeping all other lines exact:\n"
        "   - In `delay_s()`, clamp negative attempts via `attempt = max(0, attempt)` before computing `raw_ms`.\n"
        "3. Hunk 3: Match `TelemetryRouter.select_partition` through the end of `TelemetryRouter.stats` verbatim. "
        "Apply two fixes while keeping all other lines exact:\n"
        "   - In `submit()`, use `async with self._lock:` instead of manual acquire/release.\n"
        "   - In `stats()`, guard empty `self.partitions` so `avg_utilization` is `0.0`.\n\n"
    )

    sr_module_repo_prompt = (
        f"You are a coding agent refactoring `{TARGET_REL_PATH}` (FILE 0 at the very top of this {repo_ctx_k}K repository).\n"
        "Output ONLY ONE large `SEARCH/REPLACE` block using exact markers:\n"
        "<<<<<<< SEARCH\n<exact verbatim lines>\n=======\n<replacement lines>\n>>>>>>> REPLACE\n\n"
        "Requirements (zero prose outside the block):\n"
        "1. The `SEARCH` section MUST span verbatim from `class PartitionBuffer:` through the final `        }` line of "
        "`TelemetryRouter.stats()` at the end of `src/telemetry_router.py` (~150 lines).\n"
        "2. The `REPLACE` section MUST keep every class, docstring, method, and line verbatim EXCEPT for these five fixes:\n"
        "   - `PartitionBuffer.pop_batch()`: return `[]` if `limit <= 0`.\n"
        "   - `PartitionBuffer.utilization()`: return `0.0` if `self.capacity <= 0`.\n"
        "   - `RetryPolicy.delay_s()`: clamp negative `attempt` via `attempt = max(0, attempt)`.\n"
        "   - `TelemetryRouter.submit()`: use `async with self._lock:` instead of manual acquire/release.\n"
        "   - `TelemetryRouter.stats()`: guard empty `self.partitions` so `avg_utilization` is `0.0`.\n\n"
        + snap_repo
        + f"Output ONLY the single large `SEARCH/REPLACE` block for `{TARGET_REL_PATH}`."
    )

    # Panel 3: unified_diff (Codex apply_patch / git unified diff)
    udiff_instructions = (
        f"You are a coding agent generating a standard git unified diff for `{TARGET_REL_PATH}` (FILE 0 at the top of this repository).\n"
        "Output ONLY a valid unified diff starting with:\n"
        f"--- a/{TARGET_REL_PATH}\n"
        f"+++ b/{TARGET_REL_PATH}\n\n"
        "Requirements (zero prose outside the unified diff; prefix every unchanged line with a single space `' '`, "
        "removed lines with `'-'`, added lines with `'+'`):\n"
        "1. Hunk 1 (`@@ ... @@`): Include the ENTIRE `class PartitionBuffer:` methods `push`, `pop_batch`, `ms_since_flush`, "
        "and `utilization` as full `' '` context, fixing `pop_batch()` (`limit <= 0` -> return `[]`) and `utilization()` (`self.capacity <= 0` -> return `0.0`).\n"
        "2. Hunk 2 (`@@ ... @@`): Include the ENTIRE `class RetryPolicy:` as `' '` context, clamping negative `attempt = max(0, attempt)` in `delay_s()`.\n"
        "3. Hunk 3 (`@@ ... @@`): Include `select_partition`, `submit`, `encode_payload`, `flush_partition`, and `stats` of `TelemetryRouter` "
        "as `' '` context, replacing manual lock acquire/release in `submit()` with `async with self._lock:` and guarding empty `self.partitions` in `stats()`.\n\n"
    )

    json_str_replace_repo_prompt = (
        f"You are a coding agent editing `{TARGET_REL_PATH}` (FILE 0 at the very top of this {repo_ctx_k}K repository).\n"
        "Respond with ONLY a single valid JSON object (no surrounding prose, no extra keys) matching this exact schema:\n"
        '{"command": "str_replace", "file_path": "src/telemetry_router.py", "old_str": "...", "new_str": "..."}\n\n'
        "Requirements:\n"
        "1. `old_str` MUST copy the ENTIRE `class TelemetryRouter:` block verbatim from `src/telemetry_router.py`, "
        "starting at `class TelemetryRouter:` and ending at the closing `        }` line of `def stats(self)`.\n"
        "2. `new_str` MUST keep every docstring, signature, comment, blank line, and surrounding method verbatim "
        "EXCEPT for these two bug fixes:\n"
        "   a) In `TelemetryRouter.submit()`, replace manual `await self._lock.acquire()` / `self._lock.release()` "
        "with `async with self._lock:`.\n"
        "   b) In `TelemetryRouter.stats()`, guard `len(self.partitions) == 0` so `avg_utilization` is `0.0` "
        "instead of dividing by zero.\n\n"
        + snap_repo
        + f"Output ONLY the single valid JSON `str_replace` object for `{TARGET_REL_PATH}`."
    )

    codex_patch_repo_prompt = (
        f"You are a coding agent patching `{TARGET_REL_PATH}` (FILE 0 at the very top of this {repo_ctx_k}K repository).\n"
        "Output ONLY a valid Codex `apply_patch` block using this exact grammar (zero prose outside):\n"
        "*** Begin Patch\n"
        f"*** Update File: {TARGET_REL_PATH}\n"
        "@@\n"
        " <unchanged context lines prefixed with single space>\n"
        "-<removed line>\n"
        "+<added line>\n"
        "*** End Patch\n\n"
        "Requirements:\n"
        "1. Hunk 1 (`@@`): Include `push`, `pop_batch`, `ms_since_flush`, and `utilization` of `PartitionBuffer` "
        "as full `' '` context, fixing `pop_batch()` (`limit <= 0` -> return `[]`) and `utilization()` (`self.capacity <= 0` -> return `0.0`).\n"
        "2. Hunk 2 (`@@`): Include the ENTIRE `class RetryPolicy:` as `' '` context, clamping negative `attempt = max(0, attempt)` in `delay_s()`.\n"
        "3. Hunk 3 (`@@`): Include `select_partition`, `submit`, `encode_payload`, `flush_partition`, and `stats` of `TelemetryRouter` "
        "as `' '` context, replacing manual lock acquire/release in `submit()` with `async with self._lock:` and guarding empty `self.partitions` in `stats()`.\n\n"
        + snap_repo
        + f"Output ONLY the `*** Begin Patch` ... `*** End Patch` block for `{TARGET_REL_PATH}`."
    )

    # Panel 4: fresh_control (zero-overlap fresh Python generation)
    fresh_prompts = [
        (name, prompt)
        for name, prompt in _hspec.PANEL_F_PROMPTS
        if name in ("f1_spsc_deque", "f2_token_bucket_limiter")
    ]

    return {
        "json_edit_file": [
            {
                "name": "json_edit_4k",
                "context_tag": "4k",
                "prompt": json_edit_4k_prompt,
                "max_tokens": 3072,
                "validator": lambda txt: validate_json_edit_file(
                    content_text=txt,
                    original_src=TARGET_FILE_SRC,
                    expected_path=TARGET_REL_PATH,
                    min_old_lines=60,
                    fix_checker=assert_router_fixes_group_a,
                ),
            },
            {
                "name": f"json_edit_{repo_ctx_k}k",
                "context_tag": f"{repo_ctx_k}k",
                "prompt": json_edit_repo_prompt,
                "max_tokens": 2560,
                "validator": lambda txt: validate_json_edit_file(
                    content_text=txt,
                    original_src=TARGET_FILE_SRC,
                    expected_path=TARGET_REL_PATH,
                    min_old_lines=45,
                    fix_checker=assert_router_fixes_group_b,
                ),
            },
            {
                "name": f"json_str_replace_{repo_ctx_k}k",
                "context_tag": f"{repo_ctx_k}k",
                "prompt": json_str_replace_repo_prompt,
                "max_tokens": 3072,
                "validator": lambda txt: validate_json_edit_file(
                    content_text=txt,
                    original_src=TARGET_FILE_SRC,
                    expected_path=TARGET_REL_PATH,
                    min_old_lines=60,
                    fix_checker=assert_router_fixes_group_a,
                    tool_key="command",
                    tool_value="str_replace",
                    path_key="file_path",
                    old_key="old_str",
                    new_key="new_str",
                ),
            },
        ],
        "search_replace": [
            {
                "name": "sr_multi_4k",
                "context_tag": "4k",
                "prompt": sr_multi_instructions + snap_4k + f"Output ONLY the three `SEARCH/REPLACE` blocks for `{TARGET_REL_PATH}`.",
                "max_tokens": 3584,
                "validator": lambda txt: validate_search_replace(
                    content_text=txt,
                    original_src=TARGET_FILE_SRC,
                    min_hunks=3,
                    min_total_search_lines=80,
                    fix_checker=assert_router_fixes_all,
                ),
            },
            {
                "name": f"sr_multi_{repo_ctx_k}k",
                "context_tag": f"{repo_ctx_k}k",
                "prompt": sr_multi_instructions + snap_repo + f"Output ONLY the three `SEARCH/REPLACE` blocks for `{TARGET_REL_PATH}`.",
                "max_tokens": 3584,
                "validator": lambda txt: validate_search_replace(
                    content_text=txt,
                    original_src=TARGET_FILE_SRC,
                    min_hunks=3,
                    min_total_search_lines=80,
                    fix_checker=assert_router_fixes_all,
                ),
            },
            {
                "name": f"sr_module_{repo_ctx_k}k",
                "context_tag": f"{repo_ctx_k}k",
                "prompt": sr_module_repo_prompt,
                "max_tokens": 4608,
                "validator": lambda txt: validate_search_replace(
                    content_text=txt,
                    original_src=TARGET_FILE_SRC,
                    min_hunks=1,
                    min_total_search_lines=120,
                    fix_checker=assert_router_fixes_all,
                ),
            },
        ],
        "unified_diff": [
            {
                "name": "udiff_multi_4k",
                "context_tag": "4k",
                "prompt": udiff_instructions + snap_4k + f"Output ONLY the git unified diff for `{TARGET_REL_PATH}`.",
                "max_tokens": 3072,
                "validator": lambda txt: validate_unified_diff(
                    content_text=txt,
                    original_src=TARGET_FILE_SRC,
                    expected_path=TARGET_REL_PATH,
                    min_hunks=1,
                    min_context_lines=40,
                    fix_checker=assert_router_fixes_all,
                ),
            },
            {
                "name": f"udiff_multi_{repo_ctx_k}k",
                "context_tag": f"{repo_ctx_k}k",
                "prompt": udiff_instructions + snap_repo + f"Output ONLY the git unified diff for `{TARGET_REL_PATH}`.",
                "max_tokens": 3072,
                "validator": lambda txt: validate_unified_diff(
                    content_text=txt,
                    original_src=TARGET_FILE_SRC,
                    expected_path=TARGET_REL_PATH,
                    min_hunks=1,
                    min_context_lines=40,
                    fix_checker=assert_router_fixes_all,
                ),
            },
            {
                "name": f"codex_apply_patch_{repo_ctx_k}k",
                "context_tag": f"{repo_ctx_k}k",
                "prompt": codex_patch_repo_prompt,
                "max_tokens": 3072,
                "validator": lambda txt: validate_codex_apply_patch(
                    content_text=txt,
                    original_src=TARGET_FILE_SRC,
                    expected_path=TARGET_REL_PATH,
                    min_hunks=1,
                    min_context_lines=40,
                    fix_checker=assert_router_fixes_all,
                ),
            },
        ],
        "fresh_control": [
            {
                "name": name,
                "context_tag": "fresh",
                "prompt": prompt,
                "max_tokens": 2048,
                "validator": validate_fresh_python,
            }
            for name, prompt in fresh_prompts
        ],
    }


# ---------------------------------------------------------------------------
# Engine Client, Cache Flush, GPU Telemetry & Strict Comparison
# ---------------------------------------------------------------------------

def detect_model(port: int, override: str) -> str:
    if override and override != "auto":
        return override
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=15) as resp:
        obj = json.loads(resp.read().decode("utf-8", "replace"))
        return str(obj["data"][0]["id"])


def flush_cache(port: int, engine: str) -> Dict[str, Any]:
    """Flush server prefix cache where supported and return explicit HTTP status metadata."""
    if engine == "muse_inf":
        return {"ok": True, "status": None, "endpoint": "disabled_at_launch"}
    paths = ("/flush_cache",) if engine == "sglang" else ("/reset_prefix_cache", "/flush_cache")
    last_status: Optional[int] = None
    last_endpoint: Optional[str] = None
    for path in paths:
        last_endpoint = path
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method="POST")
            with urllib.request.urlopen(req, timeout=10) as resp:
                resp.read()
                status = int(getattr(resp, "status", 200))
                last_status = status
                if 200 <= status < 300:
                    return {"ok": True, "status": status, "endpoint": path}
        except urllib.error.HTTPError as exc:
            last_status = int(exc.code)
        except Exception:
            last_status = None
    return {"ok": False, "status": last_status, "endpoint": last_endpoint}


def read_spec_metrics(port: int, engine: str) -> Dict[str, float]:
    if engine == "muse_inf":
        return {}
    out: Dict[str, float] = {}
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=10) as resp:
            text = resp.read().decode("utf-8", "replace")
        for key in (
            "sglang:spec_accept_length",
            "sglang:spec_accept_rate",
            "sglang:num_spec_verify_ct",
            "sglang:num_spec_accept_tokens",
            "vllm:spec_decode_num_drafts",
            "vllm:spec_decode_num_draft_tokens",
            "vllm:spec_decode_num_accepted_tokens",
            "vllm:spec_decode_draft_acceptance_rate",
            "vllm:spec_decode_mean_acceptance_length",
        ):
            m = re.search(rf"^{re.escape(key)}(?:\{{[^}}]*\}})?\s+([0-9eE.+-]+)", text, re.M)
            if m:
                out[key] = float(m.group(1))
    except Exception:
        pass
    return out


def sample_gpu(gpu_idx: int, stop_evt: threading.Event, samples: List[Tuple[float, ...]]) -> None:
    while not stop_evt.is_set():
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "-i",
                    str(gpu_idx),
                    "--query-gpu=power.draw,enforced.power.limit,memory.used,utilization.gpu,clocks.sm,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=5,
            ).strip()
            samples.append(tuple(float(x.strip()) for x in out.split(",")))
        except Exception:
            pass
        stop_evt.wait(0.25)


def summarize_gpu(samples: Sequence[Tuple[float, ...]], expected_pl_w: float = 600.0) -> Dict[str, Any]:
    if not samples:
        return {"pl_ok": False, "samples": 0}
    pl = round(samples[-1][1], 1)
    return {
        "samples": len(samples),
        "power_mean_w": round(statistics.mean(s[0] for s in samples), 2),
        "power_limit_w": pl,
        "pl_ok": abs(pl - expected_pl_w) <= 10.0,
        "vram_max_mib": round(max(s[2] for s in samples), 1),
        "sm_clock_median_mhz": round(statistics.median(s[4] for s in samples), 1),
    }


def _build_chat_payload(
    *,
    engine: str,
    model_id: str,
    prompt: str,
    max_tokens: int,
    reasoning_effort: Optional[str],
    chat_template_kwargs: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": int(max_tokens),
        "temperature": 0.0,
        "top_k": 1,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    ct_kwargs: Dict[str, Any] = dict(chat_template_kwargs or {})
    if reasoning_effort and reasoning_effort != "none":
        ct_kwargs["reasoning_effort"] = reasoning_effort
        if engine == "muse_inf":
            payload["reasoning_effort"] = reasoning_effort
    if ct_kwargs:
        payload["chat_template_kwargs"] = ct_kwargs
    return payload


def run_chat_stream(
    *,
    port: int,
    engine: str,
    model_id: str,
    prompt: str,
    max_tokens: int,
    reasoning_effort: Optional[str],
    chat_template_kwargs: Optional[Dict[str, Any]],
    validator: Callable[[str], Dict[str, Any]],
) -> Dict[str, Any]:
    payload = _build_chat_payload(
        engine=engine,
        model_id=model_id,
        prompt=prompt,
        max_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
        chat_template_kwargs=chat_template_kwargs,
    )
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    first_tok_t: Optional[float] = None
    chunks = 0
    prompt_tokens = 0
    completion_tokens: Optional[int] = None
    cached_tokens: Optional[int] = None
    finish_reason: Optional[str] = None
    content_parts: List[str] = []
    reasoning_parts: List[str] = []

    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                obj = json.loads(data_str)
            except Exception:
                continue
            usage = obj.get("usage")
            if isinstance(usage, dict):
                if usage.get("prompt_tokens") is not None:
                    prompt_tokens = int(usage["prompt_tokens"])
                if usage.get("completion_tokens") is not None:
                    completion_tokens = int(usage["completion_tokens"])
                det = usage.get("prompt_tokens_details")
                if isinstance(det, dict) and det.get("cached_tokens") is not None:
                    cached_tokens = int(det["cached_tokens"])
            choices = obj.get("choices") or []
            if choices:
                fr = choices[0].get("finish_reason")
                if fr is not None:
                    finish_reason = str(fr)
                delta = choices[0].get("delta") or {}
                c = delta.get("content")
                r = delta.get("reasoning_content") or delta.get("reasoning")
                if c or r:
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    chunks += 1
                    if c:
                        content_parts.append(c)
                    if r:
                        reasoning_parts.append(r)

    t1 = time.perf_counter()
    if completion_tokens is None or completion_tokens <= 0:
        raise RuntimeError(
            f"Server ({engine} on port {port}) omitted or returned non-positive usage.completion_tokens "
            f"(chunks={chunks}); refusing to substitute SSE chunk count."
        )
    if cached_tokens is not None and cached_tokens > 0:
        raise RuntimeError(
            f"Prefix cache contamination detected ({engine} on port {port}): cached_tokens={cached_tokens}"
        )

    ttft_s = (first_tok_t - t0) if first_tok_t is not None else (t1 - t0)
    gen_s = max(1e-6, t1 - (first_tok_t if first_tok_t is not None else t0))
    wall_s = max(1e-6, t1 - t0)
    reasoning_text = "".join(reasoning_parts)
    content_text = "".join(content_parts)
    cleaned_content = strip_inline_reasoning(content_text)
    full_text = reasoning_text + "\n<<<CONTENT>>>\n" + content_text

    decode_toks = _hspec._decode_token_count(completion_tokens)
    decode_tps = (decode_toks / gen_s) if completion_tokens > 1 else (completion_tokens / wall_s)
    e2e_tps = completion_tokens / wall_s

    eos_reached = (finish_reason == "stop") if finish_reason is not None else (completion_tokens < max_tokens)
    echo_detected = _hspec.detect_prompt_echo(prompt, reasoning_text, content_text)
    val = validator(content_text)
    patch_valid = bool(
        val["format_ok"]
        and val["applied_ok"]
        and val["ast_ok"]
        and val["fix_ok"]
        and not echo_detected
    )

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached_tokens,
        "cached_tokens_reported": cached_tokens is not None,
        "chunks": chunks,
        "finish_reason": finish_reason,
        "ttft_s": round(ttft_s, 4),
        "gen_s": round(gen_s, 4),
        "decode_s": round(gen_s, 4),
        "wall_s": round(wall_s, 4),
        "decode_tps": round(decode_tps, 2),
        "e2e_tps": round(e2e_tps, 2),
        "eos_reached": eos_reached,
        "echo_detected": echo_detected,
        "format_ok": val["format_ok"],
        "applied_ok": val["applied_ok"],
        "ast_ok": val["ast_ok"],
        "fix_ok": val["fix_ok"],
        "patch_valid": patch_valid,
        "hunks_found": val["hunks_found"],
        "matched_lines": val["matched_lines"],
        "validation_error": val["error"],
        "content_chars": len(cleaned_content),
        "reasoning_chars": len(reasoning_text),
        "output_sha256": hashlib.sha256(full_text.encode("utf-8")).hexdigest(),
        "content_sha256": hashlib.sha256(cleaned_content.encode("utf-8")).hexdigest(),
        "text": full_text,
    }


def _weighted_decode_tps(rows: Sequence[Dict[str, Any]]) -> float:
    total_dec_toks = sum(_hspec._decode_token_count(r["completion_tokens"]) for r in rows)
    total_gen_s = sum(r["gen_s"] for r in rows)
    return round(total_dec_toks / max(1e-6, total_gen_s), 2)


def run_benchmark(
    *,
    port: int,
    gpu: int,
    engine: str,
    model_id: str,
    label: str,
    panels: Sequence[str],
    repo_ctx_k: int,
    reasoning_effort: Optional[str],
    chat_template_kwargs: Optional[Dict[str, Any]],
    expected_power_w: float,
    save_text: bool,
    strict_power: bool,
) -> Dict[str, Any]:
    suite = build_prompt_suite(repo_ctx_k)
    warmup_flush = flush_cache(port, engine)
    # Short warmup outside measured panels.
    _ = run_chat_stream(
        port=port,
        engine=engine,
        model_id=model_id,
        prompt="Write a 3-line Python `add(a, b)` function inside a ```python``` block.",
        max_tokens=96,
        reasoning_effort=reasoning_effort,
        chat_template_kwargs=chat_template_kwargs,
        validator=lambda txt: validate_fresh_python(txt, require_self_tests=False),
    )

    report: Dict[str, Any] = {
        "schema_version": "agentic_diffs_v1",
        "label": label,
        "engine": engine,
        "model": model_id,
        "port": port,
        "gpu_index": gpu,
        "repo_ctx_k": repo_ctx_k,
        "reasoning_effort": reasoning_effort,
        "chat_template_kwargs": chat_template_kwargs,
        "warmup_cache_flush_ok": warmup_flush["ok"],
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "panels": {},
    }

    for panel_key in panels:
        if panel_key not in suite:
            raise ValueError(f"Unknown panel {panel_key!r}; choose from {ALL_PANELS}")
        items = suite[panel_key]
        samples: List[Tuple[float, ...]] = []
        stop_evt = threading.Event()
        t = threading.Thread(target=sample_gpu, args=(gpu, stop_evt, samples), daemon=True)
        t.start()
        m0 = read_spec_metrics(port, engine)
        rows: List[Dict[str, Any]] = []
        try:
            for item in items:
                flush_info = flush_cache(port, engine)
                row = run_chat_stream(
                    port=port,
                    engine=engine,
                    model_id=model_id,
                    prompt=item["prompt"],
                    max_tokens=item["max_tokens"],
                    reasoning_effort=reasoning_effort,
                    chat_template_kwargs=chat_template_kwargs,
                    validator=item["validator"],
                )
                row["name"] = item["name"]
                row["context_tag"] = item["context_tag"]
                row["cache_flush_ok"] = flush_info["ok"]
                row["cache_flush_status"] = flush_info["status"]
                if not save_text:
                    row.pop("text", None)
                rows.append(row)
                cached_disp = row["cached_tokens"] if row["cached_tokens_reported"] else "unreported"
                print(
                    f"[{label}][{panel_key}:{row['name']}] ptok={row['prompt_tokens']} "
                    f"ctok={row['completion_tokens']} cached={cached_disp} flush_ok={row['cache_flush_ok']} "
                    f"ttft={row['ttft_s']}s gen={row['gen_s']}s dec={row['decode_tps']} tok/s "
                    f"eos={row['eos_reached']} patch_valid={row['patch_valid']} "
                    f"(ast={row['ast_ok']} app={row['applied_ok']} fix={row['fix_ok']} echo={row['echo_detected']}) "
                    f"sha={row['content_sha256'][:10]} err={row['validation_error']}",
                    flush=True,
                )
        finally:
            stop_evt.set()
            t.join(timeout=2)

        m1 = read_spec_metrics(port, engine)
        gpu_summary = summarize_gpu(samples, expected_pl_w=expected_power_w)
        if strict_power and not gpu_summary.get("pl_ok"):
            raise RuntimeError(
                f"GPU {gpu} power-limit check failed on {label}/{panel_key}: {gpu_summary} "
                f"(expected {expected_power_w} W)"
            )
        tps = [r["decode_tps"] for r in rows]
        reported_cached = [r["cached_tokens"] for r in rows if r["cached_tokens"] is not None]
        report["panels"][panel_key] = {
            "mean_decode_tps": round(statistics.mean(tps), 2),
            "median_decode_tps": round(statistics.median(tps), 2),
            "weighted_decode_tps": _weighted_decode_tps(rows),
            "median_ttft_s": round(statistics.median(r["ttft_s"] for r in rows), 4),
            "total_gen_s": round(sum(r["gen_s"] for r in rows), 4),
            "total_wall_s": round(sum(r["wall_s"] for r in rows), 4),
            "eos_pass_count": sum(1 for r in rows if r["eos_reached"]),
            "ast_pass_count": sum(1 for r in rows if r["ast_ok"]),
            "applied_pass_count": sum(1 for r in rows if r["applied_ok"]),
            "fix_pass_count": sum(1 for r in rows if r["fix_ok"]),
            "patch_valid_count": sum(1 for r in rows if r["patch_valid"]),
            "echo_detected_count": sum(1 for r in rows if r["echo_detected"]),
            "max_cached_tokens": max(reported_cached) if reported_cached else None,
            "cached_tokens_reported_count": len(reported_cached),
            "cache_flush_pass_count": sum(1 for r in rows if r.get("cache_flush_ok")),
            "total_runs": len(rows),
            "metrics_before": m0,
            "metrics_after": m1,
            "gpu": gpu_summary,
            "runs": rows,
        }

    # Overall summary across diff panels vs fresh_control
    all_rows = [r for p in report["panels"].values() for r in p["runs"]]
    all_reported_cached = [r["cached_tokens"] for r in all_rows if r["cached_tokens"] is not None]
    diff_rows = [
        r
        for pk in ("json_edit_file", "search_replace", "unified_diff")
        if pk in report["panels"]
        for r in report["panels"][pk]["runs"]
    ]
    report["summary"] = {
        "diff_mean_decode_tps": round(statistics.mean(r["decode_tps"] for r in diff_rows), 2) if diff_rows else None,
        "diff_weighted_decode_tps": _weighted_decode_tps(diff_rows) if diff_rows else None,
        "diff_patch_valid_count": sum(1 for r in diff_rows if r["patch_valid"]),
        "diff_total_runs": len(diff_rows),
        "all_pl_ok": all(p["gpu"].get("pl_ok", False) for p in report["panels"].values()),
        "max_cached_tokens": max(all_reported_cached) if all_reported_cached else None,
        "cached_tokens_reported_runs": len(all_reported_cached),
        "total_runs": len(all_rows),
        "all_cache_flush_ok": all(r.get("cache_flush_ok", False) for r in all_rows),
    }
    return report


def compare_arms(base_arm: Dict[str, Any], cand_arm: Dict[str, Any]) -> Dict[str, Any]:
    """Compare two benchmark arms with strict non-empty greedy SHA-256 parity and contamination gates."""
    out: Dict[str, Any] = {
        "base_label": base_arm.get("label"),
        "cand_label": cand_arm.get("label"),
        "panels": {},
        "all_content_sha_match": True,
        "all_output_sha_match": True,
        "all_patch_valid": True,
        "fresh_regression": False,
        "contamination_errors": [],
    }
    if not base_arm.get("summary", {}).get("all_pl_ok", True):
        out["contamination_errors"].append("base_pl_ok_false")
    if not cand_arm.get("summary", {}).get("all_pl_ok", True):
        out["contamination_errors"].append("cand_pl_ok_false")
    base_max_c = base_arm.get("summary", {}).get("max_cached_tokens")
    cand_max_c = cand_arm.get("summary", {}).get("max_cached_tokens")
    if base_max_c is not None and base_max_c > 0:
        out["contamination_errors"].append("base_cached_tokens_gt_0")
    if cand_max_c is not None and cand_max_c > 0:
        out["contamination_errors"].append("cand_cached_tokens_gt_0")

    for pkey, base_p in base_arm.get("panels", {}).items():
        cand_p = cand_arm.get("panels", {}).get(pkey)
        if not cand_p:
            continue
        base_by_name = {r["name"]: r for r in base_p["runs"]}
        per_prompt: Dict[str, Any] = {}
        c_sha_matches = 0
        o_sha_matches = 0

        for cr in cand_p["runs"]:
            br = base_by_name.get(cr["name"])
            if not br:
                out["contamination_errors"].append(f"unmatched_prompt:{pkey}/{cr['name']}")
                continue
            if br["prompt_tokens"] != cr["prompt_tokens"]:
                out["contamination_errors"].append(
                    f"prompt_tokens_mismatch:{pkey}/{cr['name']}:{br['prompt_tokens']}!={cr['prompt_tokens']}"
                )
            if br.get("cached_tokens") is not None and br["cached_tokens"] > 0:
                out["contamination_errors"].append(
                    f"base_run_cached_tokens_gt_0:{pkey}/{br['name']}:{br['cached_tokens']}"
                )
            if cr.get("cached_tokens") is not None and cr["cached_tokens"] > 0:
                out["contamination_errors"].append(
                    f"cand_run_cached_tokens_gt_0:{pkey}/{cr['name']}:{cr['cached_tokens']}"
                )
            non_empty = (
                br["content_chars"] > 0
                and cr["content_chars"] > 0
                and br["content_sha256"] != _EMPTY_SHA256
                and cr["content_sha256"] != _EMPTY_SHA256
                and not br["echo_detected"]
                and not cr["echo_detected"]
            )
            c_match = bool(non_empty and br["content_sha256"] == cr["content_sha256"])
            o_match = bool(non_empty and br["output_sha256"] == cr["output_sha256"])
            if c_match:
                c_sha_matches += 1
            else:
                out["all_content_sha_match"] = False
            if o_match:
                o_sha_matches += 1
            else:
                out["all_output_sha_match"] = False
            if not (br["patch_valid"] and cr["patch_valid"]):
                out["all_patch_valid"] = False

            per_prompt[cr["name"]] = {
                "base_tps": br["decode_tps"],
                "cand_tps": cr["decode_tps"],
                "speedup_x": round(cr["decode_tps"] / max(1e-6, br["decode_tps"]), 3),
                "base_ttft_s": br["ttft_s"],
                "cand_ttft_s": cr["ttft_s"],
                "content_sha_match": c_match,
                "output_sha_match": o_match,
                "base_patch_valid": br["patch_valid"],
                "cand_patch_valid": cr["patch_valid"],
            }

        w_ratio = round(cand_p["weighted_decode_tps"] / max(1e-6, base_p["weighted_decode_tps"]), 3)
        m_ratio = round(cand_p["mean_decode_tps"] / max(1e-6, base_p["mean_decode_tps"]), 3)
        if pkey == "fresh_control" and w_ratio < 0.99:
            out["fresh_regression"] = True

        out["panels"][pkey] = {
            "base_mean_tps": base_p["mean_decode_tps"],
            "cand_mean_tps": cand_p["mean_decode_tps"],
            "mean_speedup_x": m_ratio,
            "base_weighted_tps": base_p["weighted_decode_tps"],
            "cand_weighted_tps": cand_p["weighted_decode_tps"],
            "weighted_speedup_x": w_ratio,
            "content_sha_matches": c_sha_matches,
            "output_sha_matches": o_sha_matches,
            "total_prompts": len(per_prompt),
            "per_prompt": per_prompt,
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Agentic Diff Speculative Decoding Benchmark Suite")
    ap.add_argument("--compare", nargs=2, metavar=("BASE_JSON", "CAND_JSON"), help="Compare two saved arm receipts")
    ap.add_argument("--engine", choices=["sglang", "vllm", "muse_inf"], default="sglang")
    ap.add_argument("--port", type=int, default=30001)
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--model", default="auto")
    ap.add_argument("--label", default="agentic_diffs")
    ap.add_argument(
        "--panels",
        default=",".join(ALL_PANELS),
        help="Comma-separated subset of json_edit_file,search_replace,unified_diff,fresh_control",
    )
    ap.add_argument("--repo-ctx-k", type=int, default=32, help="Multi-file repo prompt size in K tokens (e.g. 32 or 64)")
    ap.add_argument(
        "--reasoning-effort",
        choices=["none", "low", "medium", "high"],
        default="none",
        help="Reasoning effort (e.g. low for Muse-Glimmer-1.5; none to omit)",
    )
    ap.add_argument(
        "--chat-template-kwargs",
        default="",
        help='Optional JSON dict for chat_template_kwargs, e.g. \'{"enable_thinking": false}\'',
    )
    ap.add_argument("--expected-power-w", type=float, default=600.0)
    ap.add_argument("--no-strict-power", action="store_true", help="Do not fail if GPU power limit differs")
    ap.add_argument("--no-save-text", action="store_true")
    ap.add_argument("--out", default="", help="Output JSON receipt path")
    args = ap.parse_args()

    if args.compare:
        base_d = json.load(open(args.compare[0], "r", encoding="utf-8"))
        cand_d = json.load(open(args.compare[1], "r", encoding="utf-8"))
        cmp_res = compare_arms(base_d, cand_d)
        print(json.dumps(cmp_res, indent=2))
        if args.out:
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(cmp_res, f, indent=2)
        return

    if not args.out:
        ap.error("--out is required unless --compare is used")

    ct_kwargs = json.loads(args.chat_template_kwargs) if args.chat_template_kwargs else None
    model_id = detect_model(args.port, args.model)
    panels = [p.strip() for p in args.panels.split(",") if p.strip()]
    report = run_benchmark(
        port=args.port,
        gpu=args.gpu,
        engine=args.engine,
        model_id=model_id,
        label=args.label,
        panels=panels,
        repo_ctx_k=args.repo_ctx_k,
        reasoning_effort=None if args.reasoning_effort == "none" else args.reasoning_effort,
        chat_template_kwargs=ct_kwargs,
        expected_power_w=args.expected_power_w,
        save_text=not args.no_save_text,
        strict_power=not args.no_strict_power,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
