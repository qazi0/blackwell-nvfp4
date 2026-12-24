#!/usr/bin/env python3
"""Multi-Model Realistic Scenario Benchmark Suite for blackwell-nvfp4 v0.3 Frontier Matrix.

Covers ALL LaunchPad cached models and realistic serving scenarios with strict
zero-confounder guardrails and raw JSON receipts:
  - Muse-Glimmer-1.5 (T=0, T=1.0, 29K, 233K NIAH, agentic diffs, c=16, 45-agent)
  - Qwen3-32B-NVFP4 (fresh coding, multi-turn code edits, 124K NIAH)
  - Qwen3.8-27B-NVFP4 (MTP+GDN: T=0, T=1.0, agentic diffs, 64K NIAH)
  - Gemma-4-31B-NVFP4 (T=0 coding, 64K NIAH, structured reasoning)
  - cascade3-fp8-shardio + cascade3-dflash2 (T=0, T=1.0, agentic diffs, c=16)
  - cascade3-nvfp4-shardio + cascade3-dflash2 (T=0, T=1.0, agentic diffs, c=16)
  - Qwen4-35B-A3B-FP8 (MoE: T=0 coding, agentic diffs, c=16, 64K NIAH)
  - nemochonk-nano-95b-a7b-preview (MoE: T=0 coding, agentic diffs, c=16)

Every JSON receipt records:
  pl_ok, enforced_power_limit, max_cached_toks, output_sha256, eos_reached,
  ast_ok, echo_detected, median_tok_s, drop_slowest_tok_s, implied_step_ms,
  ttft_ms, niah_passed, and niah_found.
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple


# ============================================================================
# Model & Scenario Registry (All LaunchPad Cached Models)
# ============================================================================
@dataclass(frozen=True)
class ScenarioSpec:
    scenario_id: str
    kind: str  # coding | agentic_diffs | longctx_niah | batch_concurrent | reasoning
    temperature: float = 0.0
    max_tokens: int = 1024
    target_ctx_toks: int = 0
    concurrency: int = 1
    trials: int = 3
    allow_prefix_cache: bool = False
    require_ast: bool = False


@dataclass(frozen=True)
class ModelMatrixEntry:
    model_key: str
    display_name: str
    quant_format: str
    architecture: str
    draft_model: Optional[str]
    scenarios: Tuple[ScenarioSpec, ...]


MODEL_REGISTRY: Dict[str, ModelMatrixEntry] = {
    "muse-glimmer-1.5": ModelMatrixEntry(
        model_key="muse-glimmer-1.5",
        display_name="Muse-Glimmer-1.5",
        quant_format="NVFP4",
        architecture="dense_hybrid_swa_nope",
        draft_model="dflash2-muse",
        scenarios=(
            ScenarioSpec("coding_t0", "coding", temperature=0.0, max_tokens=1024, trials=3, require_ast=True),
            ScenarioSpec("coding_t1", "coding", temperature=1.0, max_tokens=1024, trials=3, require_ast=True),
            ScenarioSpec("longctx_29k", "longctx_niah", temperature=0.0, max_tokens=512, target_ctx_toks=29000, trials=2),
            ScenarioSpec("longctx_233k_niah", "longctx_niah", temperature=0.0, max_tokens=512, target_ctx_toks=233000, trials=1),
            ScenarioSpec("agentic_diffs", "agentic_diffs", temperature=0.0, max_tokens=1024, trials=3, allow_prefix_cache=True, require_ast=True),
            ScenarioSpec("batch_c16", "batch_concurrent", temperature=0.0, max_tokens=512, concurrency=16, trials=1),
            ScenarioSpec("agent_fleet_45", "batch_concurrent", temperature=0.0, max_tokens=512, concurrency=45, trials=1),
        ),
    ),
    "qwen3-32b-nvfp4": ModelMatrixEntry(
        model_key="qwen3-32b-nvfp4",
        display_name="Qwen3-32B-NVFP4",
        quant_format="NVFP4",
        architecture="dense_qwen3",
        draft_model=None,
        scenarios=(
            ScenarioSpec("coding_fresh", "coding", temperature=0.0, max_tokens=1024, trials=3, require_ast=True),
            ScenarioSpec("code_edits", "agentic_diffs", temperature=0.0, max_tokens=1024, trials=3, allow_prefix_cache=True, require_ast=True),
            ScenarioSpec("longctx_124k_niah", "longctx_niah", temperature=0.0, max_tokens=512, target_ctx_toks=124000, trials=1),
        ),
    ),
    "qwen3.8-27b-nvfp4": ModelMatrixEntry(
        model_key="qwen3.8-27b-nvfp4",
        display_name="Qwen3.8-27B-NVFP4",
        quant_format="NVFP4",
        architecture="hybrid_gdn_mtp",
        draft_model="native_mtp",
        scenarios=(
            ScenarioSpec("coding_t0", "coding", temperature=0.0, max_tokens=1024, trials=3, require_ast=True),
            ScenarioSpec("coding_t1", "coding", temperature=1.0, max_tokens=1024, trials=3, require_ast=True),
            ScenarioSpec("agentic_diffs", "agentic_diffs", temperature=0.0, max_tokens=1024, trials=3, allow_prefix_cache=True, require_ast=True),
            ScenarioSpec("longctx_64k_niah", "longctx_niah", temperature=0.0, max_tokens=512, target_ctx_toks=64000, trials=1),
        ),
    ),
    "gemma-4-31b-nvfp4": ModelMatrixEntry(
        model_key="gemma-4-31b-nvfp4",
        display_name="Gemma-4-31B-NVFP4",
        quant_format="NVFP4",
        architecture="dense_gemma4_softcap30",
        draft_model=None,
        scenarios=(
            ScenarioSpec("coding_t0", "coding", temperature=0.0, max_tokens=1024, trials=3, require_ast=True),
            ScenarioSpec("longctx_64k_niah", "longctx_niah", temperature=0.0, max_tokens=512, target_ctx_toks=64000, trials=1),
            ScenarioSpec("reasoning_math", "reasoning", temperature=0.0, max_tokens=1024, trials=3),
        ),
    ),
    "cascade3-fp8-shardio": ModelMatrixEntry(
        model_key="cascade3-fp8-shardio",
        display_name="cascade3-fp8-shardio",
        quant_format="FP8",
        architecture="dense_cascade3",
        draft_model="cascade3-dflash2",
        scenarios=(
            ScenarioSpec("coding_t0", "coding", temperature=0.0, max_tokens=1024, trials=3, require_ast=True),
            ScenarioSpec("coding_t1", "coding", temperature=1.0, max_tokens=1024, trials=3, require_ast=True),
            ScenarioSpec("agentic_diffs", "agentic_diffs", temperature=0.0, max_tokens=1024, trials=3, allow_prefix_cache=True, require_ast=True),
            ScenarioSpec("batch_c16", "batch_concurrent", temperature=0.0, max_tokens=512, concurrency=16, trials=1),
        ),
    ),
    "cascade3-nvfp4-shardio": ModelMatrixEntry(
        model_key="cascade3-nvfp4-shardio",
        display_name="cascade3-nvfp4-shardio",
        quant_format="NVFP4",
        architecture="dense_cascade3",
        draft_model="cascade3-dflash2",
        scenarios=(
            ScenarioSpec("coding_t0", "coding", temperature=0.0, max_tokens=1024, trials=3, require_ast=True),
            ScenarioSpec("coding_t1", "coding", temperature=1.0, max_tokens=1024, trials=3, require_ast=True),
            ScenarioSpec("agentic_diffs", "agentic_diffs", temperature=0.0, max_tokens=1024, trials=3, allow_prefix_cache=True, require_ast=True),
            ScenarioSpec("batch_c16", "batch_concurrent", temperature=0.0, max_tokens=512, concurrency=16, trials=1),
        ),
    ),
    "qwen4-35b-a3b-fp8": ModelMatrixEntry(
        model_key="qwen4-35b-a3b-fp8",
        display_name="Qwen4-35B-A3B-FP8",
        quant_format="FP8_1X128",
        architecture="moe_qwen4",
        draft_model=None,
        scenarios=(
            ScenarioSpec("coding_t0", "coding", temperature=0.0, max_tokens=1024, trials=3, require_ast=True),
            ScenarioSpec("agentic_diffs", "agentic_diffs", temperature=0.0, max_tokens=1024, trials=3, allow_prefix_cache=True, require_ast=True),
            ScenarioSpec("batch_c16", "batch_concurrent", temperature=0.0, max_tokens=512, concurrency=16, trials=1),
            ScenarioSpec("longctx_64k_niah", "longctx_niah", temperature=0.0, max_tokens=512, target_ctx_toks=64000, trials=1),
        ),
    ),
    "nemochonk-nano-95b-a7b-preview": ModelMatrixEntry(
        model_key="nemochonk-nano-95b-a7b-preview",
        display_name="nemochonk-nano-95b-a7b-preview",
        quant_format="NVFP4",
        architecture="moe_nemotron_hybrid",
        draft_model=None,
        scenarios=(
            ScenarioSpec("coding_t0", "coding", temperature=0.0, max_tokens=1024, trials=3, require_ast=True),
            ScenarioSpec("agentic_diffs", "agentic_diffs", temperature=0.0, max_tokens=1024, trials=3, allow_prefix_cache=True, require_ast=True),
            ScenarioSpec("batch_c16", "batch_concurrent", temperature=0.0, max_tokens=512, concurrency=16, trials=1),
        ),
    ),
}


# ============================================================================
# Quality, Anti-Echo, Power-Limit, and Receipt Verification Helpers
# ============================================================================
def query_gpu_power_limit(gpu_id: int = 0, expected_watts: float = 600.0, tol_watts: float = 15.0) -> Tuple[Optional[bool], Optional[float]]:
    """Query enforced GPU power limit via nvidia-smi without touching GPU compute."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                f"--id={gpu_id}",
                "--query-gpu=enforced.power.limit",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            watts = float(proc.stdout.strip().splitlines()[0].strip())
            return (abs(watts - expected_watts) <= tol_watts), watts
    except Exception:
        pass
    return None, None


def extract_final_content(raw_text: str) -> str:
    """Strip reasoning blocks so quality/NIAH checks inspect final visible content only."""
    if not raw_text:
        return ""
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL | re.IGNORECASE)
    m = re.search(r"to=self.*?assistant\s+to=user\s*", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if m:
        cleaned = cleaned[m.end() :]
    return cleaned.strip()


def extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL)
    if blocks:
        return max(blocks, key=len)
    return text


def check_python_ast(text: str) -> bool:
    """Return True iff the extracted Python snippet parses cleanly with ast.parse."""
    final = extract_final_content(text)
    code = extract_python_code(final).strip()
    if not code:
        return False
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False


def detect_echo_or_loop(output_text: str, prompt_text: str = "") -> bool:
    """Detect degenerate repetition loops or verbatim prompt echoing."""
    text = extract_final_content(output_text)
    if not text:
        return False
    words = text.split()
    if len(words) >= 48:
        ngram_len = 8
        seen: Dict[Tuple[str, ...], int] = {}
        max_freq = 0
        for i in range(len(words) - ngram_len + 1):
            g = tuple(words[i : i + ngram_len])
            c = seen.get(g, 0) + 1
            seen[g] = c
            if c > max_freq:
                max_freq = c
        if max_freq >= 5:
            return True
    # Check verbatim long prompt echo (> 200 chars of prompt echoed into short response).
    clean_p = prompt_text.strip()
    if len(clean_p) >= 200 and clean_p[:200] in text:
        return True
    return False


def compute_throughput_stats(
    tok_s_trials: Sequence[float],
    mean_accepted_tokens: float = 1.0,
) -> Tuple[float, float, float]:
    """Return (median_tok_s, drop_slowest_tok_s, implied_step_ms)."""
    vals = [float(v) for v in tok_s_trials if v > 0.0]
    if not vals:
        return 0.0, 0.0, 0.0
    med = float(statistics.median(vals))
    if len(vals) >= 2:
        sorted_vals = sorted(vals)
        drop_slowest = float(statistics.mean(sorted_vals[1:]))
    else:
        drop_slowest = vals[0]
    eff_accept = max(1.0, float(mean_accepted_tokens))
    implied_step_ms = (1000.0 * eff_accept / med) if med > 0.0 else 0.0
    return round(med, 3), round(drop_slowest, 3), round(implied_step_ms, 3)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ============================================================================
# Prompt Builders (Salted Zero-Confounder & Multi-Turn Realistic Workloads)
# ============================================================================
_BASE_REPO_SNIPPET = """\
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional

@dataclass
class PageEntry:
    page_id: int
    ref_count: int = 0
    dirty: bool = False

class SwaPagePool:
    def __init__(self, capacity: int, window_pages: int) -> None:
        self.capacity = capacity
        self.window_pages = window_pages
        self._pages: Dict[int, PageEntry] = {}
        self._lru: List[int] = []

    def acquire(self, page_id: int) -> PageEntry:
        if page_id in self._pages:
            entry = self._pages[page_id]
            entry.ref_count += 1
            return entry
        if len(self._pages) >= self.capacity:
            evict_id = self._lru.pop(0)
            del self._pages[evict_id]
        entry = PageEntry(page_id=page_id, ref_count=1)
        self._pages[page_id] = entry
        self._lru.append(page_id)
        return entry
"""


def build_scenario_prompt(
    spec: ScenarioSpec,
    salt: str,
) -> Tuple[List[Dict[str, str]], Optional[List[Tuple[int, str, str]]]]:
    """Return (messages, optional_niah_needles) for a scenario with unique anti-cache salt."""
    if spec.kind == "coding":
        prefix = f"[run_salt={salt}] " if not spec.allow_prefix_cache else ""
        prompt = (
            f"{prefix}Write a single clean Python code block implementing a deterministic "
            "LRU + sliding-window KV page allocator class `WindowedPageAllocator(capacity, window_size)` "
            "with O(1) `allocate(token_pos) -> int`, `evict_expired(current_pos) -> list[int]`, "
            "and `active_pages() -> int`. Include docstrings and type hints."
        )
        return [{"role": "user", "content": prompt}], None

    if spec.kind == "agentic_diffs":
        prompt = (
            "Given the Python module below, refactor `SwaPagePool` so that:\n"
            "1) `acquire` never evicts a page with `ref_count > 0` (raise `RuntimeError` if full),\n"
            "2) add `release(page_id: int)` decrementing `ref_count` and moving zero-ref pages to LRU tail,\n"
            "3) add `evict_before(min_page_id: int) -> int` returning evicted count.\n"
            "Return the complete updated module in a single Python code block.\n\n"
            f"```python\n{_BASE_REPO_SNIPPET}```\n"
        )
        return [{"role": "user", "content": prompt}], None

    if spec.kind == "longctx_niah":
        filler = (
            "Telemetry frame: scheduler heartbeat healthy; ring buffer depth nominal across "
            "compute slices alpha, beta, gamma, and delta during steady batch aggregation.\n"
        )
        n_lines = max(120, spec.target_ctx_toks // 34)
        c_alpha = f"VAULT_ALPHA_{salt[:6].upper()}"
        c_beta = f"VAULT_BETA_{salt[6:12].upper()}"
        c_gamma = f"VAULT_GAMMA_{salt[12:18].upper()}"
        needles = [
            (int(n_lines * 0.20), c_alpha, f"Secret authorization code for Vault Alpha is {c_alpha}."),
            (int(n_lines * 0.55), c_beta, f"Secret authorization code for Vault Beta is {c_beta}."),
            (int(n_lines * 0.92), c_gamma, f"Secret authorization code for Vault Gamma is {c_gamma}."),
        ]
        nmap = {pos: txt for pos, _, txt in needles}
        lines = [f"# NIAH_RUN_SALT_{salt}\n"]
        for i in range(n_lines):
            if i in nmap:
                lines.append(nmap[i] + "\n")
            else:
                lines.append(f"[{i:06d}] " + filler)
        prompt = (
            "".join(lines)
            + "\nQuestion: Output the exact authorization codes for Vault Alpha, Vault Beta, and Vault Gamma."
        )
        return [{"role": "user", "content": prompt}], needles

    if spec.kind == "reasoning":
        prompt = (
            f"[run_salt={salt}] Solve carefully and give the exact integer answer: "
            "A server has 188 streaming multiprocessors and splits K=128 tiles across Split-K=3. "
            "For N=8192 with tile width 64, compute total CTAs, waves at 3 CTAs/SM, and idle SM slots "
            "in the final partial wave."
        )
        return [{"role": "user", "content": prompt}], None

    # batch_concurrent
    prompt = (
        f"[run_salt={salt}] Summarize the roofline trade-off between GDDR7 weight bandwidth "
        "and tensor core compute when decoding NVFP4 weights at batch size 16 versus 64 in 6 concise bullet points."
    )
    return [{"role": "user", "content": prompt}], None


# ============================================================================
# Streaming OpenAI-Compatible Client & Receipt Dataclass
# ============================================================================
@dataclass
class TrialReceipt:
    trial_idx: int
    prompt_tokens: int
    cached_tokens: Optional[int]
    completion_tokens: int
    ttft_ms: float
    wall_s: float
    tok_s: float
    finish_reason: str
    eos_reached: bool
    output_sha256: str
    ast_ok: Optional[bool]
    echo_detected: bool
    niah_passed: Optional[bool] = None
    niah_found: Optional[Dict[str, bool]] = None


@dataclass
class ScenarioReceipt:
    model_key: str
    scenario_id: str
    kind: str
    temperature: float
    concurrency: int
    pl_ok: Optional[bool]
    enforced_power_limit: Optional[float]
    max_cached_toks: Optional[int]
    cache_confounder_detected: bool
    output_sha256: str
    eos_reached: bool
    ast_ok: Optional[bool]
    echo_detected: bool
    median_tok_s: float
    drop_slowest_tok_s: float
    implied_step_ms: float
    ttft_ms: float
    niah_passed: Optional[bool]
    niah_found: Optional[Dict[str, bool]]
    trials: List[Dict[str, Any]] = field(default_factory=list)


def stream_chat_completion(
    base_url: str,
    model_id: str,
    messages: List[Dict[str, str]],
    *,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    timeout: int = 600,
) -> Dict[str, Any]:
    """Send streaming /v1/chat/completions request and capture exact TTFT, usage, and text."""
    url = base_url.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model_id,
        "messages": messages,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first_tok_t: Optional[float] = None
    chunks: List[str] = []
    finish_reason = ""
    usage: Dict[str, Any] = {}

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            obj = json.loads(data_str)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                c0 = choices[0]
                if c0.get("finish_reason"):
                    finish_reason = str(c0["finish_reason"])
                delta = c0.get("delta") or {}
                piece = (
                    delta.get("content")
                    or delta.get("reasoning_content")
                    or delta.get("reasoning")
                    or ""
                )
                if piece:
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    if delta.get("content"):
                        chunks.append(str(delta["content"]))

    t_end = time.perf_counter()
    wall_s = max(1e-6, t_end - t0)
    ttft_ms = ((first_tok_t - t0) * 1000.0) if first_tok_t is not None else (wall_s * 1000.0)
    text = "".join(chunks)
    prompt_toks = int(usage.get("prompt_tokens") or 0)
    comp_toks = int(usage.get("completion_tokens") or max(1, len(text.split())))
    details = usage.get("prompt_tokens_details")
    cached_toks: Optional[int] = (
        int(details["cached_tokens"])
        if isinstance(details, dict) and details.get("cached_tokens") is not None
        else None
    )
    if first_tok_t is not None:
        decode_s = max(1e-6, t_end - first_tok_t)
        tok_s = max(comp_toks - 1, 0) / decode_s
    else:
        tok_s = comp_toks / wall_s
    return {
        "text": text,
        "finish_reason": finish_reason,
        "prompt_tokens": prompt_toks,
        "cached_tokens": cached_toks,
        "completion_tokens": comp_toks,
        "ttft_ms": ttft_ms,
        "wall_s": wall_s,
        "tok_s": tok_s,
    }


def _make_dry_run_response(spec: ScenarioSpec, needles: Optional[List[Tuple[int, str, str]]]) -> Dict[str, Any]:
    """Deterministic synthetic response for offline CI / receipt schema verification."""
    if spec.kind == "longctx_niah" and needles:
        codes = ", ".join(code for _, code, _ in needles)
        text = f"The authorization codes are: {codes}."
    elif spec.require_ast:
        text = (
            "```python\n"
            "class WindowedPageAllocator:\n"
            "    def __init__(self, capacity: int, window_size: int) -> None:\n"
            "        self.capacity = capacity\n"
            "        self.window_size = window_size\n"
            "        self.pages: dict[int, int] = {}\n"
            "    def allocate(self, token_pos: int) -> int:\n"
            "        pid = token_pos // max(1, self.window_size)\n"
            "        self.pages[pid] = token_pos\n"
            "        return pid\n"
            "    def evict_expired(self, current_pos: int) -> list[int]:\n"
            "        evicted = [p for p, pos in self.pages.items() if current_pos - pos > self.window_size]\n"
            "        for p in evicted:\n"
            "            del self.pages[p]\n"
            "        return evicted\n"
            "    def active_pages(self) -> int:\n"
            "        return len(self.pages)\n"
            "```\n"
        )
    else:
        text = "Total CTAs = 384, waves = 1, idle SM slots = 0."
    return {
        "text": text,
        "finish_reason": "stop",
        "prompt_tokens": max(128, spec.target_ctx_toks),
        "cached_tokens": 0,
        "completion_tokens": 256,
        "ttft_ms": 18.5,
        "wall_s": 0.62,
        "tok_s": 420.0 * max(1, min(spec.concurrency, 8)),
    }


def run_scenario(
    entry: ModelMatrixEntry,
    spec: ScenarioSpec,
    *,
    base_url: str,
    model_id: str,
    gpu_id: int = 0,
    expected_power_watts: float = 600.0,
    mean_accepted_tokens: float = 1.0,
    dry_run: bool = False,
) -> ScenarioReceipt:
    """Execute all trials for one scenario and assemble a verified JSON receipt."""
    if dry_run:
        pl_ok, enforced_pl = True, expected_power_watts
    else:
        pl_ok, enforced_pl = query_gpu_power_limit(gpu_id, expected_power_watts)

    trial_receipts: List[TrialReceipt] = []
    for t_idx in range(spec.trials):
        salt = hashlib.sha256(f"{entry.model_key}:{spec.scenario_id}:{t_idx}:{time.time_ns()}".encode()).hexdigest()[:18]
        messages, needles = build_scenario_prompt(spec, salt=salt)
        prompt_str = messages[0]["content"]

        if dry_run:
            resp = _make_dry_run_response(spec, needles)
        elif spec.concurrency > 1:
            t0 = time.perf_counter()
            results: List[Dict[str, Any]] = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=spec.concurrency) as pool:
                futs = []
                for req_i in range(spec.concurrency):
                    sub_salt = hashlib.sha256(f"{salt}:{req_i}".encode()).hexdigest()[:18]
                    sub_msgs, _ = build_scenario_prompt(spec, salt=sub_salt)
                    futs.append(
                        pool.submit(
                            stream_chat_completion,
                            base_url,
                            model_id,
                            sub_msgs,
                            temperature=spec.temperature,
                            max_tokens=spec.max_tokens,
                        )
                    )
                for f in futs:
                    results.append(f.result())
            total_wall = max(1e-6, time.perf_counter() - t0)
            total_comp = sum(r["completion_tokens"] for r in results)
            cached_vals = [r["cached_tokens"] for r in results if r["cached_tokens"] is not None]
            resp = {
                "text": results[0]["text"],
                "finish_reason": results[0]["finish_reason"],
                "prompt_tokens": sum(r["prompt_tokens"] for r in results),
                "cached_tokens": max(cached_vals) if cached_vals else None,
                "completion_tokens": total_comp,
                "ttft_ms": float(statistics.median(r["ttft_ms"] for r in results)),
                "wall_s": total_wall,
                "tok_s": total_comp / total_wall,
            }
        else:
            resp = stream_chat_completion(
                base_url,
                model_id,
                messages,
                temperature=spec.temperature,
                max_tokens=spec.max_tokens,
            )

        final_text = extract_final_content(resp["text"])
        ast_ok = check_python_ast(final_text) if spec.require_ast else None
        echo = detect_echo_or_loop(final_text, prompt_str)
        niah_found: Optional[Dict[str, bool]] = None
        niah_passed: Optional[bool] = None
        if needles is not None:
            niah_found = {code: (code in final_text) for _, code, _ in needles}
            niah_passed = bool(final_text) and all(niah_found.values())

        trial_receipts.append(
            TrialReceipt(
                trial_idx=t_idx,
                prompt_tokens=resp["prompt_tokens"],
                cached_tokens=resp["cached_tokens"],
                completion_tokens=resp["completion_tokens"],
                ttft_ms=round(resp["ttft_ms"], 3),
                wall_s=round(resp["wall_s"], 4),
                tok_s=round(resp["tok_s"], 3),
                finish_reason=resp["finish_reason"],
                eos_reached=(resp["finish_reason"] == "stop"),
                output_sha256=sha256_text(final_text),
                ast_ok=ast_ok,
                echo_detected=echo,
                niah_passed=niah_passed,
                niah_found=niah_found,
            )
        )

    med_tok_s, drop_tok_s, step_ms = compute_throughput_stats(
        [tr.tok_s for tr in trial_receipts],
        mean_accepted_tokens=mean_accepted_tokens,
    )
    cached_vals_all = [tr.cached_tokens for tr in trial_receipts if tr.cached_tokens is not None]
    max_cached: Optional[int] = max(cached_vals_all) if cached_vals_all else None
    cache_confounder = (not spec.allow_prefix_cache) and (max_cached is not None) and (max_cached > 64)
    med_ttft = round(float(statistics.median(tr.ttft_ms for tr in trial_receipts)), 3)
    all_eos = all(tr.eos_reached for tr in trial_receipts)
    any_echo = any(tr.echo_detected for tr in trial_receipts)
    ast_agg = all(bool(tr.ast_ok) for tr in trial_receipts) if spec.require_ast else None
    niah_agg = (
        all(bool(tr.niah_passed) for tr in trial_receipts)
        if spec.kind == "longctx_niah"
        else None
    )

    return ScenarioReceipt(
        model_key=entry.model_key,
        scenario_id=spec.scenario_id,
        kind=spec.kind,
        temperature=spec.temperature,
        concurrency=spec.concurrency,
        pl_ok=pl_ok,
        enforced_power_limit=enforced_pl,
        max_cached_toks=max_cached,
        cache_confounder_detected=cache_confounder,
        output_sha256=trial_receipts[0].output_sha256,
        eos_reached=all_eos,
        ast_ok=ast_agg,
        echo_detected=any_echo,
        median_tok_s=med_tok_s,
        drop_slowest_tok_s=drop_tok_s,
        implied_step_ms=step_ms,
        ttft_ms=med_ttft,
        niah_passed=niah_agg,
        niah_found=trial_receipts[0].niah_found,
        trials=[asdict(tr) for tr in trial_receipts],
    )


def compare_receipts(baseline_path: str, candidate_path: str) -> Dict[str, Any]:
    """Compare two frontier matrix receipts and flag speedups and any quality/confounder regressions."""
    with open(baseline_path, "r", encoding="utf-8") as f:
        base = json.load(f)
    with open(candidate_path, "r", encoding="utf-8") as f:
        cand = json.load(f)

    base_map = {(r["model_key"], r["scenario_id"]): r for r in base.get("scenarios", [])}
    rows = []
    regressions = []
    for cr in cand.get("scenarios", []):
        key = (cr["model_key"], cr["scenario_id"])
        br = base_map.get(key)
        base_tps = br["median_tok_s"] if br else 0.0
        cand_tps = cr["median_tok_s"]
        speedup = (cand_tps / base_tps) if base_tps > 0.0 else 0.0
        sha_match = (br is not None and cr["output_sha256"] == br["output_sha256"]) if cr["temperature"] == 0.0 else None
        if cr.get("echo_detected") or cr.get("cache_confounder_detected") or cr.get("pl_ok") is False:
            regressions.append({"key": key, "reason": "confounder_or_echo"})
        if cr.get("ast_ok") is False or cr.get("niah_passed") is False:
            regressions.append({"key": key, "reason": "quality_gate_failed"})
        rows.append(
            {
                "model_key": cr["model_key"],
                "scenario_id": cr["scenario_id"],
                "baseline_tok_s": base_tps,
                "candidate_tok_s": cand_tps,
                "speedup_x": round(speedup, 3),
                "t0_sha_exact_match": sha_match,
            }
        )
    return {"rows": rows, "regressions": regressions, "passed": len(regressions) == 0}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="blackwell-nvfp4 v0.3 Frontier Benchmark Matrix Driver")
    ap.add_argument("--model", choices=sorted(MODEL_REGISTRY.keys()), help="Model key from MODEL_REGISTRY")
    ap.add_argument("--all-models", action="store_true", help="Run all registered models (mainly for --dry-run)")
    ap.add_argument("--scenarios", nargs="*", default=None, help="Subset of scenario_ids to execute")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000", help="OpenAI-compatible server base URL")
    ap.add_argument("--served-model-id", default=None, help="Override model ID sent in JSON payload")
    ap.add_argument("--gpu-id", type=int, default=0)
    ap.add_argument("--expected-power-watts", type=float, default=600.0)
    ap.add_argument("--mean-accepted-tokens", type=float, default=1.0)
    ap.add_argument("--dry-run", action="store_true", help="Generate deterministic schema-verified receipt without live server")
    ap.add_argument("--out", default=None, help="Output path for raw JSON receipt")
    ap.add_argument("--compare", nargs=2, metavar=("BASELINE_JSON", "CANDIDATE_JSON"), help="Compare two receipts")
    args = ap.parse_args(argv)

    if args.compare:
        report = compare_receipts(args.compare[0], args.compare[1])
        print(json.dumps(report, indent=2))
        return 0 if report["passed"] else 1

    if args.all_models:
        entries = [MODEL_REGISTRY[k] for k in sorted(MODEL_REGISTRY.keys())]
    elif args.model:
        entries = [MODEL_REGISTRY[args.model]]
    else:
        ap.error("Specify --model <key>, --all-models, or --compare <base> <cand>")

    receipts: List[Dict[str, Any]] = []
    for entry in entries:
        model_id = args.served_model_id or entry.display_name
        for spec in entry.scenarios:
            if args.scenarios and spec.scenario_id not in args.scenarios:
                continue
            rec = run_scenario(
                entry,
                spec,
                base_url=args.base_url,
                model_id=model_id,
                gpu_id=args.gpu_id,
                expected_power_watts=args.expected_power_watts,
                mean_accepted_tokens=args.mean_accepted_tokens,
                dry_run=args.dry_run,
            )
            receipts.append(asdict(rec))

    bundle = {
        "schema_version": "v0.3-frontier-matrix-1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dry_run": bool(args.dry_run),
        "scenarios": receipts,
    }
    if args.out:
        out_dir = os.path.dirname(os.path.abspath(args.out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(bundle, f, indent=2)
    else:
        print(json.dumps(bundle, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
