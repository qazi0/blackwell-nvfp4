#!/usr/bin/env python3
"""Universal Suffix Speculative Decoding Benchmark Suite (Zero Draft Model).

Apples-to-apples three-arm evaluation on dense NVFP4 models (Qwen3-32B,
Qwen3.8-27B, Qwen3.5-9B, Gemma-4-31B) across stock SGLang and stock vLLM:

  1. `stock_ar`         : Stock autoregressive decode (no speculation, no plugin)
  2. `stock_suffix`     : Stock built-in NGRAM (SGLang) / Suffix (vLLM), no plugin
  3. `blackwell_suffix` : `blackwell-turbo` 256K C++20 suffix plugin + SM120a
                          `M <= 64` W4A4 verify kernels (zero overlays)

Workloads:
  - Panel L (`L_edit_panel`)  : 4 agentic code-editing prompts (`p1..p4`)
  - Panel F (`F_fresh`)       : 4 fresh single-file code-generation prompts (`f1..f4`)
                                (strict zero-regression + lossless greedy parity gate)
  - Panel LONG (`LONG_edit`)  : Full-codebase edit with `telemetry_router.py` at the
                                START of a 32K / 64K / 224K-token prompt (tests full
                                context suffix indexing + EOS + AST + fix1 + fix2)

All arms enforce `--disable-radix-cache` / `--no-enable-prefix-caching`, explicit
cache flush between prompts, `cached_tokens == 0`, `600 W` power-limit telemetry,
and first-token-excluded decode tok/s parity.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Reuse exact Panel B/L and Panel F prompts + verification helpers from bench_hybrid_spec.py.
_BENCH_DIR = Path(__file__).resolve().parent
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))

import bench_hybrid_spec as _hspec  # noqa: E402


@dataclass(frozen=True)
class UniversalModelSpec:
    slug: str
    hf_repo: str
    local_dir: str
    max_pos: int
    default_long_ctx_k: int
    chat_template_kwargs: Dict[str, Any]
    sglang_extra_args: Tuple[str, ...] = ()
    vllm_extra_args: Tuple[str, ...] = ()


MODEL_SPECS: Dict[str, UniversalModelSpec] = {
    "qwen3-32b-nvfp4": UniversalModelSpec(
        slug="qwen3-32b-nvfp4",
        hf_repo="nvidia/Qwen3-32B-NVFP4",
        local_dir="/data/models/qwen3-32b-nvfp4",
        max_pos=40960,
        default_long_ctx_k=32,
        chat_template_kwargs={"enable_thinking": False},
        sglang_extra_args=(
            "--context-length",
            "40960",
            "--mem-fraction-static",
            "0.82",
            "--cuda-graph-max-bs-decode",
            "16",
            "--disable-radix-cache",
        ),
        vllm_extra_args=(
            "--max-model-len",
            "40960",
            "--max-num-seqs",
            "16",
            "--gpu-memory-utilization",
            "0.88",
            "--no-enable-prefix-caching",
            "--enable-prompt-tokens-details",
        ),
    ),
    "qwen3.8-27b-nvfp4": UniversalModelSpec(
        slug="qwen3.8-27b-nvfp4",
        hf_repo="nvidia/Qwen3.8-27B-NVFP4",
        local_dir="/data/models/qwen3.8-27b-nvfp4",
        max_pos=262144,
        default_long_ctx_k=64,
        chat_template_kwargs={"enable_thinking": False},
        sglang_extra_args=(
            "--context-length",
            "73728",
            "--mem-fraction-static",
            "0.82",
            "--cuda-graph-max-bs-decode",
            "16",
            "--disable-radix-cache",
        ),
        vllm_extra_args=(
            "--max-model-len",
            "73728",
            "--max-num-seqs",
            "16",
            "--gpu-memory-utilization",
            "0.88",
            "--no-enable-prefix-caching",
            "--enable-prompt-tokens-details",
        ),
    ),
    "qwen3.5-9b-nvfp4": UniversalModelSpec(
        slug="qwen3.5-9b-nvfp4",
        hf_repo="AxionML/Qwen3.5-9B-NVFP4",
        local_dir="/data/models/qwen3.5-9b-nvfp4",
        max_pos=262144,
        default_long_ctx_k=64,
        chat_template_kwargs={"enable_thinking": False},
        sglang_extra_args=(
            "--context-length",
            "73728",
            "--mem-fraction-static",
            "0.80",
            "--cuda-graph-max-bs-decode",
            "16",
            "--disable-radix-cache",
        ),
        vllm_extra_args=(
            "--max-model-len",
            "73728",
            "--max-num-seqs",
            "16",
            "--gpu-memory-utilization",
            "0.85",
            "--no-enable-prefix-caching",
            "--enable-prompt-tokens-details",
        ),
    ),
    "gemma-4-31b-it-nvfp4": UniversalModelSpec(
        slug="gemma-4-31b-it-nvfp4",
        hf_repo="nvidia/Gemma-4-31B-IT-NVFP4",
        local_dir="/data/models/gemma-4-31b-it-nvfp4",
        max_pos=262144,
        default_long_ctx_k=64,
        chat_template_kwargs={"enable_thinking": False},
        sglang_extra_args=(
            "--language-model-only",
            "--context-length",
            "73728",
            "--mem-fraction-static",
            "0.82",
            "--cuda-graph-max-bs-decode",
            "16",
            "--disable-radix-cache",
        ),
        vllm_extra_args=(
            "--max-model-len",
            "73728",
            "--max-num-seqs",
            "16",
            "--gpu-memory-utilization",
            "0.88",
            "--no-enable-prefix-caching",
            "--enable-prompt-tokens-details",
        ),
    ),
}


def make_long_codebase_edit_prompt(target_k: int) -> Tuple[str, str]:
    """Build a deterministic multi-file codebase edit prompt of ~`target_k`K tokens.

    Places `telemetry_router.py` (`MODULE_ROUTER`, ~1.7K tokens) at the VERY
    START of the context followed by deterministic filler modules so any suffix
    matcher with a truncated prompt window (e.g. SGLang's 1,024-token
    `NGRAM_EXTEND_PROMPT_WINDOW`) misses the target file completely.
    """
    # Each synthetic service module is ~265 tokens (~1,080 chars).
    target_toks = max(4, int(target_k)) * 1024
    # Reserve ~2.2K tokens for instructions + MODULE_ROUTER + chat template.
    filler_toks = max(2048, target_toks - 2400)
    num_modules = max(4, filler_toks // 260)

    parts = [
        "You are editing `telemetry_router.py`, which is FILE 0 at the very top of this repository snapshot.\n"
        "Output ONLY the complete updated `telemetry_router.py` in a single Python code block, keeping every "
        "class, method, docstring, comment, and line verbatim EXCEPT for two targeted fixes:\n"
        "1. In `PartitionBuffer.utilization()`, guard against `self.capacity <= 0` by returning `0.0`.\n"
        "2. In `TelemetryRouter.submit()`, use `async with self._lock:` instead of manual acquire/release "
        "so exceptions cannot deadlock.\n"
        "Do not omit any lines from `telemetry_router.py` and do not output any other file.\n\n"
        "### FILE 0: telemetry_router.py\n"
        "```python\n"
        + _hspec.MODULE_ROUTER
        + "```\n\n"
    ]
    for m in range(1, num_modules + 1):
        mod_src = (
            f"### FILE {m}: services/worker_{m:04d}.py\n"
            f"```python\n"
            f"class ServiceWorker{m:04d}:\n"
            f"    def __init__(self, shard_id: int = {m}, budget_ms: float = {(m % 17 + 1) * 2.5:.1f}) -> None:\n"
            f"        self.shard_id = shard_id\n"
            f"        self.budget_ms = budget_ms\n"
            f"        self.processed = 0\n"
            f"        self.rejected = 0\n\n"
            f"    def score_batch(self, values: list[float], bias: float = {(m % 9) * 0.125:.3f}) -> float:\n"
            f"        acc = bias\n"
            f"        for idx, val in enumerate(values):\n"
            f"            weight = ((idx + {m}) % 13 + 1) * 0.0625\n"
            f"            acc += val * weight\n"
            f"        self.processed += len(values)\n"
            f"        return round(acc, 6)\n\n"
            f"    def health_dict(self) -> dict[str, float]:\n"
            f"        ratio = self.processed / float(self.processed + self.rejected + 1)\n"
            f"        return {{'shard': float(self.shard_id), 'budget_ms': self.budget_ms, 'ok_ratio': ratio}}\n"
            f"```\n\n"
        )
        parts.append(mod_src)
    parts.append(
        "Remember: output ONLY the complete updated `telemetry_router.py` (FILE 0) in one Python code block "
        "with the two fixes applied and zero surrounding prose."
    )
    return f"long_{target_k}k_edit", "".join(parts)


def check_router_fixes(content_text: str) -> Tuple[bool, bool]:
    """Verify both targeted fixes on `telemetry_router.py`."""
    code = _hspec.extract_python_code(content_text)
    if not code:
        return False, False
    fix1 = bool(re.search(r"self\.capacity\s*<=\s*0", code)) and "0.0" in code
    fix2 = "async with self._lock:" in code and "self._lock.release()" not in code
    return fix1, fix2


def detect_model(port: int, override: str) -> str:
    if override and override != "auto":
        return override
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=15) as resp:
        obj = json.loads(resp.read().decode("utf-8", "replace"))
        return str(obj["data"][0]["id"])


def flush_cache(port: int) -> Dict[str, Any]:
    last_status: Optional[int] = None
    last_endpoint: Optional[str] = None
    for path in ("/flush_cache", "/reset_prefix_cache"):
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


def read_spec_metrics(port: int) -> Dict[str, float]:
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


def sample_gpu(gpu_idx: int, stop_evt: threading.Event, samples: list) -> None:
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


def summarize_gpu(samples: list[tuple[float, ...]], expected_pl_w: float = 600.0) -> Dict[str, Any]:
    if not samples:
        return {"pl_ok": False}
    pl = round(samples[-1][1], 1)
    return {
        "power_mean_w": round(statistics.mean(s[0] for s in samples), 2),
        "power_limit_w": pl,
        "pl_ok": abs(pl - expected_pl_w) <= 10.0,
        "vram_max_mib": round(max(s[2] for s in samples), 1),
        "sm_clock_median_mhz": round(statistics.median(s[4] for s in samples), 1),
    }


def run_chat_stream(
    *,
    port: int,
    model_id: str,
    prompt: str,
    max_tokens: int,
    chat_template_kwargs: Optional[Dict[str, Any]] = None,
    check_fixes: bool = False,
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
    if chat_template_kwargs:
        payload["chat_template_kwargs"] = dict(chat_template_kwargs)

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
    completion_tokens = 0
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
    ttft = (first_tok_t - t0) if first_tok_t is not None else (t1 - t0)
    decode_s = max(1e-6, t1 - (first_tok_t if first_tok_t is not None else t0))
    total_s = max(1e-6, t1 - t0)
    reasoning_text = "".join(reasoning_parts)
    content_text = "".join(content_parts)
    full_text = reasoning_text + "\n<<<CONTENT>>>\n" + content_text
    if completion_tokens <= 0:
        raise RuntimeError("Missing or non-positive usage.completion_tokens from server.")
    if cached_tokens is not None and cached_tokens > 0:
        raise RuntimeError(
            f"Prefix cache contamination detected on port {port}: cached_tokens={cached_tokens}"
        )

    decode_toks = _hspec._decode_token_count(completion_tokens)
    decode_tps = (decode_toks / decode_s) if completion_tokens > 1 else (completion_tokens / total_s)
    e2e_tps = completion_tokens / total_s

    ver = _hspec.verify_code_completion(
        prompt=prompt,
        content_text=content_text,
        reasoning_text=reasoning_text,
        finish_reason=finish_reason,
        completion_tokens=completion_tokens,
        max_tokens=max_tokens,
    )
    row: Dict[str, Any] = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached_tokens,
        "cached_tokens_reported": cached_tokens is not None,
        "chunks": chunks,
        "finish_reason": finish_reason,
        "ttft_s": round(ttft, 4),
        "decode_s": round(decode_s, 4),
        "total_s": round(total_s, 4),
        "decode_tps": round(decode_tps, 2),
        "e2e_tps": round(e2e_tps, 2),
        "text_sha256": hashlib.sha256(full_text.encode("utf-8")).hexdigest(),
        "content_sha256": hashlib.sha256(content_text.encode("utf-8")).hexdigest(),
        "content_chars": len(content_text),
        "reasoning_chars": len(reasoning_text),
        "eos_reached": ver["eos_reached"],
        "ast_ok": ver["ast_ok"],
        "echo_detected": ver["echo_detected"],
        "ast_lines": ver["ast_lines"],
        "ast_error": ver["ast_error"],
        "text": full_text,
    }
    if check_fixes:
        fix1, fix2 = check_router_fixes(content_text)
        row["fix1_ok"] = fix1
        row["fix2_ok"] = fix2
    return row


def prefix_match_ratio(a: str, b: str) -> float:
    if not a and not b:
        return 1.0
    denom = max(len(a), len(b), 1)
    n = min(len(a), len(b))
    k = 0
    while k < n and a[k] == b[k]:
        k += 1
    return round(k / denom, 4)


def run_single_arm(
    *,
    port: int,
    gpu: int,
    model_id: str,
    label: str,
    panels: List[str],
    long_ctx_k: int,
    chat_template_kwargs: Optional[Dict[str, Any]],
    max_tokens_l: int,
    max_tokens_f: int,
    max_tokens_long: int,
    save_text: bool = True,
) -> Dict[str, Any]:
    warmup_flush = flush_cache(port)
    # Short warmup (outside measured panels).
    _ = run_chat_stream(
        port=port,
        model_id=model_id,
        prompt="Write a 3-line Python add(a, b) function.",
        max_tokens=64,
        chat_template_kwargs=chat_template_kwargs,
    )

    arm_report: Dict[str, Any] = {
        "label": label,
        "model": model_id,
        "port": port,
        "warmup_cache_flush_ok": warmup_flush["ok"],
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "panels": {},
    }

    def _run_panel(panel_key: str, items: List[Tuple[str, str, int, bool]]) -> Dict[str, Any]:
        samples: list[tuple[float, ...]] = []
        stop_evt = threading.Event()
        t = threading.Thread(target=sample_gpu, args=(gpu, stop_evt, samples), daemon=True)
        t.start()
        m0 = read_spec_metrics(port)
        rows: List[Dict[str, Any]] = []
        try:
            for name, prompt, max_toks, chk_fix in items:
                flush_info = flush_cache(port)
                r = run_chat_stream(
                    port=port,
                    model_id=model_id,
                    prompt=prompt,
                    max_tokens=max_toks,
                    chat_template_kwargs=chat_template_kwargs,
                    check_fixes=chk_fix,
                )
                r["name"] = name
                r["cache_flush_ok"] = flush_info["ok"]
                r["cache_flush_status"] = flush_info["status"]
                if r["cached_tokens"] is not None and r["cached_tokens"] > 0:
                    raise RuntimeError(
                        f"Cache contamination detected on {label}/{name}: cached_tokens={r['cached_tokens']}"
                    )
                if not save_text:
                    r.pop("text", None)
                rows.append(r)
                fix_s = (
                    f" fix1={r['fix1_ok']} fix2={r['fix2_ok']}"
                    if chk_fix
                    else ""
                )
                cached_disp = r["cached_tokens"] if r["cached_tokens_reported"] else "unreported"
                print(
                    f"[{label}][{panel_key}:{name}] ptok={r['prompt_tokens']} "
                    f"ctok={r['completion_tokens']} cached={cached_disp} flush_ok={r['cache_flush_ok']} "
                    f"ttft={r['ttft_s']}s dec={r['decode_tps']} tok/s e2e={r['e2e_tps']} "
                    f"sha={r['content_sha256'][:10]} eos={r['eos_reached']} "
                    f"ast={r['ast_ok']} echo={r['echo_detected']}{fix_s}",
                    flush=True,
                )
        finally:
            stop_evt.set()
            t.join(timeout=2)
        m1 = read_spec_metrics(port)
        tps = [r["decode_tps"] for r in rows]
        reported_cached = [r["cached_tokens"] for r in rows if r["cached_tokens"] is not None]
        return {
            "mean_decode_tps": round(statistics.mean(tps), 2),
            "median_decode_tps": round(statistics.median(tps), 2),
            "min_decode_tps": round(min(tps), 2),
            "max_decode_tps": round(max(tps), 2),
            "weighted_decode_tps": _hspec._weighted_decode_tps(rows),
            "median_ttft_s": round(statistics.median(r["ttft_s"] for r in rows), 4),
            "ast_pass_count": sum(1 for r in rows if r["ast_ok"]),
            "eos_reached_count": sum(1 for r in rows if r["eos_reached"]),
            "echo_detected_count": sum(1 for r in rows if r["echo_detected"]),
            "max_cached_tokens": max(reported_cached) if reported_cached else None,
            "cached_tokens_reported_count": len(reported_cached),
            "cache_flush_pass_count": sum(1 for r in rows if r.get("cache_flush_ok")),
            "total_runs": len(rows),
            "metrics_before": m0,
            "metrics_after": m1,
            "gpu": summarize_gpu(samples),
            "runs": rows,
        }

    if "L" in panels:
        items_l = [
            (name, prompt, max_tokens_l, name == "p1_verbatim_bugfix")
            for name, prompt in _hspec.PANEL_B_PROMPTS
        ]
        arm_report["panels"]["L_edit_panel"] = _run_panel("L", items_l)

    if "F" in panels:
        items_f = [
            (name, prompt, max_tokens_f, False) for name, prompt in _hspec.PANEL_F_PROMPTS
        ]
        arm_report["panels"]["F_fresh"] = _run_panel("F", items_f)

    if "LONG" in panels:
        lname, lprompt = make_long_codebase_edit_prompt(long_ctx_k)
        arm_report["panels"]["LONG_edit"] = _run_panel(
            "LONG", [(lname, lprompt, max_tokens_long, True)]
        )

    return arm_report


def compare_arms(base_arm: Dict[str, Any], cand_arm: Dict[str, Any]) -> Dict[str, Any]:
    """Compare candidate arm against `stock_ar` baseline (speedup + greedy parity)."""
    out: Dict[str, Any] = {"panels": {}, "all_sha_match": True, "fresh_regression": False}
    for pkey, base_p in base_arm.get("panels", {}).items():
        cand_p = cand_arm.get("panels", {}).get(pkey)
        if not cand_p:
            continue
        base_by_name = {r["name"]: r for r in base_p["runs"]}
        per_prompt = {}
        exact_cnt = 0
        for cr in cand_p["runs"]:
            br = base_by_name.get(cr["name"])
            if not br:
                continue
            exact = cr["content_sha256"] == br["content_sha256"]
            if exact:
                exact_cnt += 1
            else:
                out["all_sha_match"] = False
            bt = br.get("text", "")
            ct = cr.get("text", "")
            pmr = prefix_match_ratio(bt, ct) if (bt and ct) else (1.0 if exact else 0.0)
            per_prompt[cr["name"]] = {
                "base_tps": br["decode_tps"],
                "cand_tps": cr["decode_tps"],
                "speedup_x": round(cr["decode_tps"] / max(1e-6, br["decode_tps"]), 3),
                "exact_sha_match": exact,
                "prefix_match_ratio": pmr,
                "base_ast": br["ast_ok"],
                "cand_ast": cr["ast_ok"],
                "base_eos": br["eos_reached"],
                "cand_eos": cr["eos_reached"],
            }
        w_ratio = round(
            cand_p["weighted_decode_tps"] / max(1e-6, base_p["weighted_decode_tps"]), 3
        )
        m_ratio = round(
            cand_p["mean_decode_tps"] / max(1e-6, base_p["mean_decode_tps"]), 3
        )
        if pkey == "F_fresh" and w_ratio < 0.99:
            out["fresh_regression"] = True
        out["panels"][pkey] = {
            "base_mean_tps": base_p["mean_decode_tps"],
            "cand_mean_tps": cand_p["mean_decode_tps"],
            "mean_speedup_x": m_ratio,
            "base_weighted_tps": base_p["weighted_decode_tps"],
            "cand_weighted_tps": cand_p["weighted_decode_tps"],
            "weighted_speedup_x": w_ratio,
            "exact_sha_matches": exact_cnt,
            "total_prompts": len(per_prompt),
            "per_prompt": per_prompt,
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=30000)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--model", default="auto")
    ap.add_argument("--model-slug", default="qwen3-32b-nvfp4")
    ap.add_argument("--label", required=True)
    ap.add_argument("--panels", default="L,F,LONG")
    ap.add_argument("--long-ctx-k", type=int, default=0)
    ap.add_argument("--max-tokens-l", type=int, default=1800)
    ap.add_argument("--max-tokens-f", type=int, default=2048)
    ap.add_argument("--max-tokens-long", type=int, default=1800)
    ap.add_argument("--enable-thinking", choices=["false", "true", "omit"], default="false")
    ap.add_argument("--no-save-text", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    spec = MODEL_SPECS.get(args.model_slug)
    long_k = args.long_ctx_k if args.long_ctx_k > 0 else (spec.default_long_ctx_k if spec else 32)
    if args.enable_thinking == "omit":
        ct_kwargs = None
    else:
        ct_kwargs = {"enable_thinking": args.enable_thinking == "true"}

    model_id = detect_model(args.port, args.model)
    panels = [p.strip().upper() for p in args.panels.split(",") if p.strip()]
    report = run_single_arm(
        port=args.port,
        gpu=args.gpu,
        model_id=model_id,
        label=args.label,
        panels=panels,
        long_ctx_k=long_k,
        chat_template_kwargs=ct_kwargs,
        max_tokens_l=args.max_tokens_l,
        max_tokens_f=args.max_tokens_f,
        max_tokens_long=args.max_tokens_long,
        save_text=not args.no_save_text,
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
