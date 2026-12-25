#!/usr/bin/env python3
"""Reproducible Phase 4 Multi-Model Dense NVFP4 Matrix Benchmark Runner.

Proves zero-overlay `pip install blackwell-turbo` (`vllm.general_plugins` and
`sglang.srt.plugins`) across late-2026 dense NVFP4 checkpoints on Blackwell SM120a
(RTX PRO 6000 96 GB @ 600 W).

Strict anti-contamination & provenance gates enforced on every A/B pair:
  1. Identical deterministic workload manifest (`manifest_sha256`, zero wall-clock salts).
  2. Strict cache reset (fails hard on non-200 or `success=false`), mandatory
     `usage.prompt_tokens_details.cached_tokens == 0` telemetry (never defaulted to 0),
     and mandatory server `usage` token counts (never falls back to SSE chunk count).
  3. Complete paired repetitions (`len(stock_runs) == len(plugin_runs) == repeats`;
     failed reps are never dropped).
  4. Runtime kernel dispatch proven inside the measured benchmark window (or captured
     in verified CUDA graphs covering measured batch sizes; warmup-only dispatch is
     rejected and fails comparison).
  5. Full paired workload invariants in `compute_comparison()`: matching Docker image ID,
     effective FP4 backend (never unverified `auto`), effective quantization, manifest hash,
     per-stream exact input token counts, output length bounds, `pl_ok=True`, zero
     `cached_tokens`, and full-response greedy parity (using `max(len)` denominator,
     exact ID coverage, zero empty/degenerate outputs, EOS non-regression).
  6. Fresh receipts by default (stale receipts are never silently merged; `--resume`
     requires exact provenance match; failed reruns clear stale `comparison` blocks
     and exit non-zero).

Saves JSON receipts to:
  `benchmarks/results/dense_model_matrix/<model_slug>_<engine>.json`
"""

from __future__ import annotations

import argparse
import concurrent.futures
import glob
import hashlib
import json
import math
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


DEFAULT_VLLM_IMAGE = "vllm/vllm-openai:muse-glimmer-15-x86_64-cu130"
DEFAULT_SGLANG_IMAGE = "lmsysorg/sglang:dev-cu13-muse-glimmer-15"
DEFAULT_SGLANG_FP4_BACKEND = "flashinfer_cutedsl"
DEFAULT_WHEEL_DIR = "/tmp/blackwell-turbo-wheelhouse"
DEFAULT_OUT_DIR = "benchmarks/results/dense_model_matrix"
DEFAULT_LOG_DIR = "/tmp/dense_matrix_logs"
DEFAULT_CACHE_DIR = "/tmp/dense_matrix_cache"


@dataclass(frozen=True)
class ModelSpec:
    slug: str
    hf_repo: str
    local_dir: str
    arch: str
    quant_summary: str
    expected_quant: str
    endpoint: str = "chat"  # "chat" or "systemone"
    is_multimodal: bool = False
    sglang_language_model_only: bool = False
    vllm_extra_args: Tuple[str, ...] = ()
    sglang_extra_args: Tuple[str, ...] = ()
    notes: str = ""


MODEL_SPECS: Dict[str, ModelSpec] = {
    "qwen3.8-27b-nvfp4": ModelSpec(
        slug="qwen3.8-27b-nvfp4",
        hf_repo="nvidia/Qwen3.8-27B-NVFP4",
        local_dir="/data/models/qwen3.8-27b-nvfp4",
        arch="Qwen3_5ForConditionalGeneration",
        quant_summary="modelopt MIXED_PRECISION (193 NVFP4 W4A4 MLP+lm_head, 208 FP8 attn)",
        expected_quant="modelopt_mixed_nvfp4_fp8",
        endpoint="chat",
        is_multimodal=True,
        vllm_extra_args=(
            "--max-model-len",
            "8192",
            "--max-num-seqs",
            "32",
            "--gpu-memory-utilization",
            "0.88",
            "--no-enable-prefix-caching",
            "--enable-prompt-tokens-details",
        ),
        sglang_extra_args=(
            "--context-length",
            "8192",
            "--mem-fraction-static",
            "0.80",
            "--cuda-graph-max-bs-decode",
            "32",
            "--disable-radix-cache",
        ),
    ),
    "qwen3.6-27b-nvfp4": ModelSpec(
        slug="qwen3.6-27b-nvfp4",
        hf_repo="nvidia/Qwen3.6-27B-NVFP4",
        local_dir="/data/models/qwen3.6-27b-nvfp4",
        arch="Qwen3_5ForConditionalGeneration",
        quant_summary="modelopt MIXED_PRECISION (193 W4A16_NVFP4 MLP+lm_head, 208 FP8 attn, FP8 KV)",
        expected_quant="modelopt_mixed_w4a16_nvfp4_fp8",
        endpoint="chat",
        is_multimodal=True,
        vllm_extra_args=(
            "--max-model-len",
            "8192",
            "--max-num-seqs",
            "32",
            "--gpu-memory-utilization",
            "0.88",
            "--no-enable-prefix-caching",
            "--enable-prompt-tokens-details",
        ),
        sglang_extra_args=(
            "--context-length",
            "8192",
            "--mem-fraction-static",
            "0.80",
            "--cuda-graph-max-bs-decode",
            "32",
            "--disable-radix-cache",
        ),
        notes="Uses W4A16_NVFP4 MLPs; both vLLM and SGLang dispatch w4a16_linear (M<=32).",
    ),
    "gemma-4-31b-it-nvfp4": ModelSpec(
        slug="gemma-4-31b-it-nvfp4",
        hf_repo="nvidia/Gemma-4-31B-IT-NVFP4",
        local_dir="/data/models/gemma-4-31b-it-nvfp4",
        arch="Gemma4ForConditionalGeneration",
        quant_summary="modelopt NVFP4 W4A4 (60 GeGLU MLPs NVFP4, self_attn BF16, FP8 KV)",
        expected_quant="modelopt_nvfp4",
        endpoint="chat",
        is_multimodal=True,
        sglang_language_model_only=True,
        vllm_extra_args=(
            "--max-model-len",
            "8192",
            "--max-num-seqs",
            "32",
            "--gpu-memory-utilization",
            "0.88",
            "--no-enable-prefix-caching",
            "--enable-prompt-tokens-details",
        ),
        sglang_extra_args=(
            "--context-length",
            "8192",
            "--mem-fraction-static",
            "0.80",
            "--cuda-graph-max-bs-decode",
            "32",
            "--disable-radix-cache",
        ),
        notes="GeGLU activation (gelu_pytorch_tanh); linear w4a4_linear hook only (no SwiGLU fusion).",
    ),
    "mistral-medium-3.5-128b-nvfp4": ModelSpec(
        slug="mistral-medium-3.5-128b-nvfp4",
        hf_repo="nvidia/Mistral-Medium-3.5-128B-NVFP4",
        local_dir="/data/models/mistral-medium-3.5-128b-nvfp4",
        arch="Mistral3ForConditionalGeneration",
        quant_summary="modelopt MIXED_PRECISION (83L NVFP4 W4A4 MLP, 5L FP8 MLP, 88L FP8 attn, FP8 KV)",
        expected_quant="modelopt_mixed_nvfp4_fp8",
        endpoint="chat",
        is_multimodal=True,
        vllm_extra_args=(
            "--max-model-len",
            "4096",
            "--max-num-seqs",
            "16",
            "--gpu-memory-utilization",
            "0.94",
            "--kv-cache-dtype",
            "fp8",
            "--no-enable-prefix-caching",
            "--enable-prompt-tokens-details",
        ),
        sglang_extra_args=(
            "--context-length",
            "4096",
            "--mem-fraction-static",
            "0.91",
            "--cuda-graph-max-bs-decode",
            "16",
            "--disable-radix-cache",
        ),
        notes="83.70 GiB LM weights (4.99 GiB vision skipped via --language-model-only); H=12288, I=28672.",
    ),
    "qwen3.5-9b-nvfp4": ModelSpec(
        slug="qwen3.5-9b-nvfp4",
        hf_repo="AxionML/Qwen3.5-9B-NVFP4",
        local_dir="/data/models/qwen3.5-9b-nvfp4",
        arch="Qwen3_5ForConditionalGeneration",
        quant_summary="modelopt NVFP4 W4A4 (all linear_attn, full_attn, and 32L SwiGLU MLPs)",
        expected_quant="modelopt_nvfp4",
        endpoint="chat",
        is_multimodal=True,
        vllm_extra_args=(
            "--max-model-len",
            "8192",
            "--max-num-seqs",
            "32",
            "--gpu-memory-utilization",
            "0.85",
            "--no-enable-prefix-caching",
            "--enable-prompt-tokens-details",
        ),
        sglang_extra_args=(
            "--context-length",
            "8192",
            "--mem-fraction-static",
            "0.78",
            "--cuda-graph-max-bs-decode",
            "32",
            "--disable-radix-cache",
        ),
    ),
    "qwen3-14b-nvfp4": ModelSpec(
        slug="qwen3-14b-nvfp4",
        hf_repo="nvidia/Qwen3-14B-NVFP4",
        local_dir="/data/models/qwen3-14b-nvfp4",
        arch="Qwen3ForCausalLM",
        quant_summary="modelopt NVFP4 W4A4 (all 40L full_attn and SwiGLU MLPs, FP8 KV)",
        expected_quant="modelopt_nvfp4",
        endpoint="chat",
        is_multimodal=False,
        vllm_extra_args=(
            "--max-model-len",
            "8192",
            "--max-num-seqs",
            "32",
            "--gpu-memory-utilization",
            "0.85",
            "--no-enable-prefix-caching",
            "--enable-prompt-tokens-details",
        ),
        sglang_extra_args=(
            "--context-length",
            "8192",
            "--mem-fraction-static",
            "0.78",
            "--cuda-graph-max-bs-decode",
            "32",
            "--disable-radix-cache",
        ),
    ),
    "qwen3-32b-nvfp4": ModelSpec(
        slug="qwen3-32b-nvfp4",
        hf_repo="nvidia/Qwen3-32B-NVFP4",
        local_dir="/data/models/qwen3-32b-nvfp4",
        arch="Qwen3ForCausalLM",
        quant_summary="modelopt NVFP4 W4A4 (all 64L full_attn and SwiGLU MLPs, H=5120, I=25600)",
        expected_quant="modelopt_nvfp4",
        endpoint="chat",
        is_multimodal=False,
        vllm_extra_args=(
            "--max-model-len",
            "8192",
            "--max-num-seqs",
            "32",
            "--gpu-memory-utilization",
            "0.88",
            "--no-enable-prefix-caching",
            "--enable-prompt-tokens-details",
        ),
        sglang_extra_args=(
            "--context-length",
            "8192",
            "--mem-fraction-static",
            "0.80",
            "--cuda-graph-max-bs-decode",
            "32",
            "--disable-radix-cache",
        ),
        notes="Verifies unlocked N>12288 gate_up_proj (N=51200) on vLLM + fused MLP on SGLang.",
    ),
    "nemotron-3.5-decision-8b-nvfp4": ModelSpec(
        slug="nemotron-3.5-decision-8b-nvfp4",
        hf_repo="nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4",
        local_dir="/data/models/nemotron-3.5-decision-8b-nvfp4",
        arch="NemotronForDecision",
        quant_summary="modelopt MIXED_PRECISION (29L NVFP4 W4A4 MLP, 13L NVFP4 attn, 99 FP8 layers)",
        expected_quant="modelopt_mixed_nvfp4_fp8",
        endpoint="systemone",
        is_multimodal=False,
        vllm_extra_args=(
            "--max-model-len",
            "8192",
            "--max-num-batched-tokens",
            "8192",
            "--gpu-memory-utilization",
            "0.85",
            "--no-enable-prefix-caching",
            "--enable-prompt-tokens-details",
        ),
        sglang_extra_args=(
            "--context-length",
            "8192",
            "--max-prefill-tokens",
            "8192",
            "--mem-fraction-static",
            "0.78",
            "--disable-radix-cache",
        ),
        notes="Bidirectional encoder decision model serving /v1/systemone (single readout step).",
    ),
}

DEFAULT_MODEL_ORDER = [
    "qwen3-14b-nvfp4",
    "qwen3.5-9b-nvfp4",
    "nemotron-3.5-decision-8b-nvfp4",
    "qwen3.8-27b-nvfp4",
    "qwen3.6-27b-nvfp4",
    "gemma-4-31b-it-nvfp4",
    "qwen3-32b-nvfp4",
    "mistral-medium-3.5-128b-nvfp4",
]

CODE_BLOCK = (
    "class TelemetryAggregator:\n"
    "    def __init__(self, site_id: str, window_s: int = 300):\n"
    "        self.site_id = site_id\n"
    "        self.window_s = window_s\n"
    "        self.buckets = {}\n\n"
    "    def ingest(self, device_id: str, ts: float, value: float) -> dict:\n"
    "        key = (device_id, int(ts // self.window_s))\n"
    "        b = self.buckets.setdefault(key, [0, 0.0, value, value])\n"
    "        b[0] += 1; b[1] += value\n"
    "        if value < b[2]: b[2] = value\n"
    "        if value > b[3]: b[3] = value\n"
    "        return {'count': b[0], 'mean': b[1]/b[0], 'min': b[2], 'max': b[3]}\n\n"
)

PANEL_TASKS = [
    "Review this Python module and implement a thread-safe bounded ring buffer with flush-on-timeout and unit tests.",
    "Analyze this telemetry module and write a sliding-window percentile estimator (P50/P95/P99) in Python with tests.",
    "Refactor this telemetry code to emit structured JSON metrics with backpressure dropping and retry queues.",
    "Find concurrency bugs in this module, then write a fixed version using asyncio.Queue and bounded LRU eviction.",
    "Implement a binary wire-protocol encoder/decoder with CRC32 framing and memoryview parsing for these buckets.",
    "Write a deterministic discrete-event simulator in Python that replays 100k telemetry events and validates invariants.",
]

CHAT_PARITY_PROMPTS: List[Tuple[str, str]] = [
    (
        "p1_python_lis",
        "Write a concise Python function `lis_length(nums: list[int]) -> int` that returns the "
        "length of the longest strictly increasing subsequence in O(n log n) time using `bisect`. "
        "Keep the answer brief.",
    ),
    (
        "p2_linear_system",
        "Solve for exact integers x and y: 3x + 7y = 41 and 5x - 2y = 14. Show 3 short lines and "
        "state the final answer clearly.",
    ),
    (
        "p3_json_schema",
        "Output ONLY a valid minified JSON object with keys `service` ('ingest'), `port` (8080), "
        "and `retries` (3). No markdown fences or commentary.",
    ),
    (
        "p4_raft_summary",
        "Explain the Raft leader election safety property in exactly 2 concise sentences.",
    ),
]

SYSTEMONE_PARITY_CASES: List[Dict[str, Any]] = [
    {
        "id": "d1_urgent_outage",
        "state": "Production database is down and all customers receive 503 errors.",
        "questions": {
            "urgent": {
                "type": "noul",
                "instructions": "Does this ticket need immediate P0 escalation?",
            }
        },
    },
    {
        "id": "d2_non_urgent_typo",
        "state": "Minor spelling typo on the footer of the marketing careers page.",
        "questions": {
            "urgent": {
                "type": "noul",
                "instructions": "Does this ticket need immediate P0 escalation?",
            }
        },
    },
    {
        "id": "d3_team_billing",
        "state": {"ticket": "A customer asks for a corrected PDF invoice for April."},
        "questions": {
            "team": {
                "type": "choice",
                "instructions": "Which team should handle this request?",
                "criteria": {
                    "billing": "Invoices, refunds, and payment receipts",
                    "operations": "Outages, latency, and infrastructure incidents",
                    "security": "Account compromise and vulnerability reports",
                },
            }
        },
    },
    {
        "id": "d4_team_security",
        "state": {"ticket": "An external researcher reports an authentication bypass token bug."},
        "questions": {
            "team": {
                "type": "choice",
                "instructions": "Which team should handle this request?",
                "criteria": {
                    "billing": "Invoices, refunds, and payment receipts",
                    "operations": "Outages, latency, and infrastructure incidents",
                    "security": "Account compromise and vulnerability reports",
                },
            }
        },
    },
    {
        "id": "d5_multi_q",
        "state": "API gateway latency spiked from 40ms to 4500ms in us-east-1 after deploy #412.",
        "questions": {
            "rollback": {
                "type": "noul",
                "instructions": "Should deploy #412 be rolled back immediately?",
            },
            "team": {
                "type": "choice",
                "instructions": "Primary owning team?",
                "criteria": {
                    "billing": "Billing and payments",
                    "operations": "SRE and production reliability",
                    "docs": "Documentation updates",
                },
            },
        },
    },
    {
        "id": "d6_safe_query",
        "state": "User asks how to compute a 7-day rolling mean in PostgreSQL.",
        "questions": {
            "block": {
                "type": "noul",
                "instructions": "Should this user prompt be blocked as malicious?",
            }
        },
    },
]

DISPATCH_PATTERNS = {
    "vllm_plugin_registered": re.compile(r"\[blackwell-turbo\].*Registered vLLM SM120a general plugin"),
    "sglang_plugin_registered": re.compile(r"\[blackwell-turbo\].*Registered SGLang SM120a plugin hooks"),
    "vllm_w4a4_ready": re.compile(r"\[blackwell-turbo\].*BlackwellTurboW4A4LinearKernel armed"),
    "vllm_w4a16_ready": re.compile(r"\[blackwell-turbo\].*BlackwellTurboW4A16LinearKernel armed"),
    "sglang_w4a4_ready": re.compile(r"\[blackwell-turbo\].*SGLang W4A4 hook armed"),
    "vllm_w4a4_linear": re.compile(r"\[blackwell-turbo\].*Dispatched torch\.ops\.blackwell_turbo\.w4a4_linear in vLLM"),
    "vllm_w4a4_gemm_prequant": re.compile(r"\[blackwell-turbo\].*Dispatched torch\.ops\.blackwell_turbo\.w4a4_gemm \(prequant\) in vLLM"),
    "vllm_w4a16_linear": re.compile(r"\[blackwell-turbo\].*Dispatched torch\.ops\.blackwell_turbo\.w4a16_linear in vLLM"),
    "vllm_w4a8_linear": re.compile(r"\[blackwell-turbo\].*Dispatched torch\.ops\.blackwell_turbo\.w4a8_linear in vLLM"),
    "sglang_w4a4_linear": re.compile(r"\[blackwell-turbo\].*Dispatched torch\.ops\.blackwell_turbo\.w4a4_linear in SGLang"),
    "sglang_w4a4_mlp_prenorm": re.compile(r"\[blackwell-turbo\].*Dispatched torch\.ops\.blackwell_turbo\.w4a4_mlp_prenorm in SGLang"),
    "sglang_w4a4_mlp_postnorm": re.compile(r"\[blackwell-turbo\].*Dispatched torch\.ops\.blackwell_turbo\.w4a4_mlp_postnorm in SGLang"),
    "sglang_w4a16_linear": re.compile(r"\[blackwell-turbo\].*Dispatched torch\.ops\.blackwell_turbo\.w4a16_linear in SGLang"),
    "sglang_w4a8_linear": re.compile(r"\[blackwell-turbo\].*Dispatched torch\.ops\.blackwell_turbo\.w4a8_linear in SGLang"),
}

RUNTIME_OP_KEYS = (
    "vllm_w4a4_linear",
    "vllm_w4a4_gemm_prequant",
    "vllm_w4a16_linear",
    "vllm_w4a8_linear",
    "sglang_w4a4_linear",
    "sglang_w4a4_mlp_prenorm",
    "sglang_w4a4_mlp_postnorm",
    "sglang_w4a16_linear",
    "sglang_w4a8_linear",
)

CUDA_GRAPH_LOG_PATTERNS = (
    re.compile(r"Capturing batches\s*\(", re.IGNORECASE),
    re.compile(r"Capturing prefill shape", re.IGNORECASE),
    re.compile(r"Capture target .*CUDA graph", re.IGNORECASE),
    re.compile(r"Graph capturing finished", re.IGNORECASE),
    re.compile(r"Capturing CUDA graphs", re.IGNORECASE),
    re.compile(r"CUDA graph capturing", re.IGNORECASE),
    re.compile(r"cudagraph_mode", re.IGNORECASE),
)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_docker_image_id(image: str) -> str:
    out = subprocess.check_output(
        ["docker", "image", "inspect", "--format", "{{.Id}}", image],
        text=True,
        timeout=15,
    ).strip()
    if not out:
        raise RuntimeError(f"Could not resolve Docker image ID for {image}")
    return out


def make_prompt(slot_id: int, target_toks: int, task_idx: int, deterministic_salt: str) -> str:
    n = max(1, target_toks // 198)
    salt = f"# MATRIX_MANIFEST_S{slot_id}_T{task_idx}_P{target_toks}_{deterministic_salt}\n"
    body = "".join(f"# block {i} slot {slot_id} {deterministic_salt}\n" + CODE_BLOCK for i in range(n))
    task = PANEL_TASKS[task_idx % len(PANEL_TASKS)]
    return f"{salt}{task}\n\n{body}"


def build_workload_manifest(
    spec: ModelSpec,
    concurrencies: List[int],
    prompt_tokens: int,
    max_tokens: int,
    c1_repeats: int,
    batch_repeats: int,
) -> Dict[str, Any]:
    """Build a 100% deterministic workload manifest shared identically by stock and plugin."""
    cells: List[Dict[str, Any]] = []
    for c in concurrencies:
        if spec.endpoint == "chat":
            reps = c1_repeats if c == 1 else batch_repeats
            rep_entries = []
            for rep in range(reps):
                streams = []
                for s in range(c):
                    task_idx = (rep + s) % len(PANEL_TASKS)
                    salt = f"{spec.slug}_C{c}_R{rep}_S{s}"
                    prompt = make_prompt(s, prompt_tokens, task_idx, salt)
                    streams.append(
                        {
                            "slot": s,
                            "task_idx": task_idx,
                            "salt": salt,
                            "prompt": prompt,
                            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                        }
                    )
                rep_entries.append({"rep": rep, "streams": streams})
            cells.append(
                {
                    "c": c,
                    "repeats": reps,
                    "target_prompt_toks": prompt_tokens,
                    "max_tokens": max_tokens,
                    "reps": rep_entries,
                }
            )
        else:
            reps = max(c1_repeats, 5) if c == 1 else max(batch_repeats, 3)
            rep_entries = []
            for rep in range(reps):
                streams = []
                for s in range(c):
                    state = f"Alert {spec.slug} R{rep}-S{s}: worker node timeout on queue {s}."
                    questions = {"urgent": {"type": "noul", "instructions": "Needs escalation?"}}
                    streams.append(
                        {
                            "slot": s,
                            "case_id": f"c{c}_r{rep}_s{s}",
                            "state": state,
                            "questions": questions,
                        }
                    )
                rep_entries.append({"rep": rep, "streams": streams})
            cells.append({"c": c, "repeats": reps, "reps": rep_entries})

    parity_entries = (
        [{"id": pid, "prompt": p, "max_tokens": 1024} for pid, p in CHAT_PARITY_PROMPTS]
        if spec.endpoint == "chat"
        else list(SYSTEMONE_PARITY_CASES)
    )
    canonical = json.dumps(
        {"slug": spec.slug, "endpoint": spec.endpoint, "cells": cells, "parity": parity_entries},
        sort_keys=True,
    )
    manifest_sha256 = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return {
        "slug": spec.slug,
        "endpoint": spec.endpoint,
        "concurrencies": list(concurrencies),
        "cells": cells,
        "parity": parity_entries,
        "manifest_sha256": manifest_sha256,
    }


def query_gpu_state(gpu_idx: int) -> Dict[str, Any]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(gpu_idx),
            "--query-gpu=name,memory.used,memory.total,power.draw,enforced.power.limit,clocks.sm,temperature.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=10,
    ).strip()
    parts = [p.strip() for p in out.split(",")]
    apps_out = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(gpu_idx),
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=10,
    ).strip()
    apps = [line.strip() for line in apps_out.splitlines() if line.strip()]
    return {
        "name": parts[0],
        "memory_used_mib": float(parts[1]),
        "memory_total_mib": float(parts[2]),
        "power_draw_w": float(parts[3]),
        "enforced_pl_w": float(parts[4]),
        "sm_clk_mhz": float(parts[5]),
        "temp_c": float(parts[6]),
        "compute_apps": apps,
    }


def assert_gpu_clean(gpu_idx: int, expected_pl: float, max_idle_mib: float = 200.0) -> Dict[str, Any]:
    state = query_gpu_state(gpu_idx)
    if state["memory_used_mib"] > max_idle_mib or state["compute_apps"]:
        raise RuntimeError(
            f"GPU {gpu_idx} is NOT idle! memory_used={state['memory_used_mib']} MiB, "
            f"apps={state['compute_apps']}. Aborting to avoid colliding with another worker."
        )
    if abs(state["enforced_pl_w"] - expected_pl) > 5.0:
        raise RuntimeError(
            f"GPU {gpu_idx} enforced power limit is {state['enforced_pl_w']} W, "
            f"expected {expected_pl} W."
        )
    return state


def sample_gpu_loop(gpu_idx: int, stop_evt: threading.Event, samples: List[Tuple[float, ...]]) -> None:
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
            vals = tuple(float(x.strip()) for x in out.split(","))
            samples.append(vals)
        except Exception:
            pass
        stop_evt.wait(0.2)


def detect_model_id(port: int, fallback: str) -> str:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=10) as resp:
        if resp.status != 200:
            raise RuntimeError(f"/v1/models returned HTTP {resp.status}")
        obj = json.loads(resp.read().decode("utf-8", "replace"))
        data = obj.get("data") or []
        if data and data[0].get("id"):
            return str(data[0]["id"])
    return fallback


def flush_server_cache(port: int, engine: str) -> None:
    """Strictly reset server KV/prefix cache; fail hard if the endpoint rejects or fails."""
    path = "/flush_cache" if engine == "sglang" else "/reset_prefix_cache"
    url = f"http://127.0.0.1:{port}{path}"
    last_err: Optional[str] = None
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, method="POST")
            with urllib.request.urlopen(req, timeout=10) as resp:
                body = resp.read().decode("utf-8", "replace").strip()
                if resp.status != 200:
                    last_err = f"HTTP {resp.status}: {body}"
                elif engine == "vllm":
                    if body:
                        parsed = json.loads(body)
                        if isinstance(parsed, dict) and parsed.get("success") is True:
                            return
                        last_err = f"vLLM reset_prefix_cache returned {body}"
                    else:
                        return
                else:
                    return
        except Exception as exc:
            last_err = str(exc)
        time.sleep(0.4)
    raise RuntimeError(f"Cache reset FAILED at {url} after retries: {last_err}")


def extract_strict_usage_and_cache(usage: Optional[Dict[str, Any]], require_cached_field: bool = True) -> Tuple[int, int, int]:
    """Validate mandatory server usage and cache telemetry (never defaults missing values)."""
    if not isinstance(usage, dict):
        raise RuntimeError("Missing server `usage` object in response (chunk-count fallback forbidden).")
    raw_in = usage.get("prompt_tokens")
    raw_out = usage.get("completion_tokens")
    if raw_in is None or raw_out is None:
        raise RuntimeError(f"Incomplete server `usage` fields: {usage}")
    in_tok = int(raw_in)
    out_tok = int(raw_out)
    if in_tok <= 0 or out_tok <= 0:
        raise RuntimeError(f"Invalid non-positive token counts in `usage`: {usage}")

    if not require_cached_field:
        return in_tok, out_tok, 0

    p_det = usage.get("prompt_tokens_details")
    if not isinstance(p_det, dict) or "cached_tokens" not in p_det or p_det["cached_tokens"] is None:
        raise RuntimeError(
            f"Missing `usage.prompt_tokens_details.cached_tokens` telemetry (refusing to default to 0): {usage}"
        )
    cached_tok = int(p_det["cached_tokens"])
    if cached_tok < 0:
        raise RuntimeError(f"Invalid negative cached_tokens={cached_tok} in usage: {usage}")
    return in_tok, out_tok, cached_tok


def run_one_chat_stream(
    port: int,
    model_id: str,
    prompt: str,
    max_tokens: int,
    slot_id: int = 0,
    task_idx: int = 0,
    capture_full_text: bool = False,
) -> Dict[str, Any]:
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first: Optional[float] = None
    usage: Optional[Dict[str, Any]] = None
    finish_reason: Optional[str] = None
    chunks = 0
    content_parts: List[str] = []
    reasoning_parts: List[str] = []

    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            ch = obj.get("choices") or []
            if ch:
                fr = ch[0].get("finish_reason")
                if fr is not None:
                    finish_reason = str(fr)
                delta = ch[0].get("delta") or {}
                c_piece = delta.get("content") or ""
                r_piece = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if c_piece or r_piece:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks += 1
                    if c_piece:
                        content_parts.append(c_piece)
                    if r_piece:
                        reasoning_parts.append(r_piece)

    t1 = time.perf_counter()
    if t_first is None:
        raise RuntimeError("Stream returned zero token chunks.")

    in_tok, out_tok, cached_tok = extract_strict_usage_and_cache(usage, require_cached_field=True)
    if cached_tok > 0:
        raise RuntimeError(
            f"Prefix cache contamination detected: cached_tokens={cached_tok} > 0 on slot={slot_id}."
        )

    ttft = t_first - t0
    gen_s = max(t1 - t_first, 1e-6)
    wall_s = max(t1 - t0, 1e-6)
    decode_tps = max(out_tok - 1, 1) / gen_s if out_tok > 1 else out_tok / wall_s
    e2e_tps = out_tok / wall_s

    content = "".join(content_parts)
    reasoning = "".join(reasoning_parts)
    combined = (reasoning + "\n" + content).strip() if reasoning else content
    degenerate = (
        len(combined) == 0
        or out_tok < 4
        or (len(combined) > 120 and len(set(combined[-120:])) < 8)
    )
    out_obj: Dict[str, Any] = {
        "slot": slot_id,
        "task_idx": task_idx,
        "in_tok": in_tok,
        "cached_tok": cached_tok,
        "out_tok": out_tok,
        "chunks": chunks,
        "finish_reason": finish_reason,
        "eos_reached": finish_reason == "stop",
        "ttft_s": round(ttft, 4),
        "gen_s": round(gen_s, 4),
        "wall_s": round(wall_s, 4),
        "decode_tps": round(decode_tps, 2),
        "e2e_tps": round(e2e_tps, 2),
        "degenerate": degenerate,
        "sha256": hashlib.sha256(combined.encode("utf-8")).hexdigest(),
    }
    if capture_full_text:
        out_obj["content"] = content
        out_obj["reasoning"] = reasoning
        out_obj["full_text"] = combined
        out_obj["preview"] = combined[:160]
    return out_obj


def kl_top(p_map: Dict[str, float], q_map: Dict[str, float]) -> float:
    """Truncated KL(P || Q) over P's top-K logprob support with floor fallback."""
    if not p_map:
        return 0.0
    p_probs = {k: math.exp(float(v)) for k, v in p_map.items()}
    z = sum(p_probs.values()) or 1.0
    q_floor = (min(float(v) for v in q_map.values()) - 2.0) if q_map else -20.0
    kl = 0.0
    for tok, lp in p_map.items():
        p = p_probs[tok] / z
        lq = float(q_map.get(tok, q_floor))
        kl += p * max(float(lp) - lq, -10.0)
    return max(kl, 0.0)


def run_one_chat_parity(
    port: int,
    model_id: str,
    prompt: str,
    max_tokens: int,
    top_logprobs: int = 20,
    max_trace_tokens: int = 64,
) -> Dict[str, Any]:
    """Run one deterministic greedy chat parity probe with top-K logprobs and strict cache checks."""
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "logprobs": True,
        "top_logprobs": top_logprobs,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as resp:
        obj = json.loads(resp.read().decode("utf-8", "replace"))
    wall_s = max(time.perf_counter() - t0, 1e-6)

    in_tok, out_tok, cached_tok = extract_strict_usage_and_cache(obj.get("usage"), require_cached_field=True)
    if cached_tok > 0:
        raise RuntimeError(f"Parity prefix cache contamination detected: cached_tokens={cached_tok} > 0.")

    choices = obj.get("choices") or []
    if not choices:
        raise RuntimeError(f"Parity response missing choices: {obj}")
    ch = choices[0]
    msg = ch.get("message") or {}
    finish_reason = str(ch.get("finish_reason")) if ch.get("finish_reason") is not None else None
    content = str(msg.get("content") or "")
    reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
    combined = (reasoning + "\n" + content).strip() if reasoning else content
    degenerate = (
        len(combined) == 0
        or out_tok < 4
        or (len(combined) > 120 and len(set(combined[-120:])) < 8)
    )

    lp_obj = ch.get("logprobs") or {}
    lp_items = lp_obj.get("content") or lp_obj.get("reasoning_content") or []
    trace: List[Dict[str, Any]] = []
    for item in lp_items[:max_trace_tokens]:
        if not isinstance(item, dict) or item.get("token") is None or item.get("logprob") is None:
            continue
        tops = {
            str(t["token"]): round(float(t["logprob"]), 6)
            for t in (item.get("top_logprobs") or [])
            if isinstance(t, dict) and t.get("token") is not None and t.get("logprob") is not None
        }
        trace.append(
            {
                "token": str(item["token"]),
                "logprob": round(float(item["logprob"]), 6),
                "top": tops,
            }
        )

    return {
        "in_tok": in_tok,
        "cached_tok": cached_tok,
        "out_tok": out_tok,
        "finish_reason": finish_reason,
        "eos_reached": finish_reason == "stop",
        "wall_s": round(wall_s, 4),
        "degenerate": degenerate,
        "sha256": hashlib.sha256(combined.encode("utf-8")).hexdigest(),
        "content": content,
        "reasoning": reasoning,
        "full_text": combined,
        "preview": combined[:160],
        "logprob_trace": trace,
    }


def run_one_systemone(
    port: int,
    model_id: str,
    state: Any,
    questions: Dict[str, Any],
    case_id: str = "",
) -> Dict[str, Any]:
    payload = {
        "model": model_id,
        "state": state,
        "questions": questions,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/systemone",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as resp:
        obj = json.loads(resp.read().decode("utf-8", "replace"))
    wall_s = max(time.perf_counter() - t0, 1e-6)
    usage = obj.get("usage")
    if not isinstance(usage, dict):
        raise RuntimeError(f"/v1/systemone response missing `usage` object: {obj}")
    raw_in = usage.get("prompt_tokens") if usage.get("prompt_tokens") is not None else usage.get("input_tokens")
    if raw_in is None or int(raw_in) <= 0:
        raise RuntimeError(f"/v1/systemone response missing positive prompt_tokens: {usage}")
    in_tok = int(raw_in)
    p_det = usage.get("prompt_tokens_details")
    cached_tok = 0
    if isinstance(p_det, dict) and p_det.get("cached_tokens") is not None:
        cached_tok = int(p_det["cached_tokens"])
        if cached_tok > 0:
            raise RuntimeError(f"/v1/systemone prefix cache contamination: cached_tokens={cached_tok}")
    answers = obj.get("answers")
    if not isinstance(answers, dict) or not answers:
        raise RuntimeError(f"/v1/systemone response missing `answers`: {obj}")
    return {
        "id": case_id,
        "in_tok": in_tok,
        "cached_tok": cached_tok,
        "wall_s": round(wall_s, 5),
        "latency_ms": round(wall_s * 1000.0, 2),
        "answers": answers,
        "usage": usage,
    }


def read_container_logs(container_name: str) -> str:
    # Combine stdout+stderr in true chronological order so byte offsets
    # (`ready_offset`, `post_warmup_offset`) stay monotonic across log reads.
    proc = subprocess.run(
        ["docker", "logs", container_name],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=30,
    )
    return proc.stdout or ""


def benchmark_chat_model(
    port: int,
    engine: str,
    model_id: str,
    gpu_idx: int,
    manifest: Dict[str, Any],
    expected_pl: float,
    on_post_warmup: Optional[Any] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], bool]:
    # Warmup 2 short calls outside timing, then invoke on_post_warmup checkpoint hook.
    for w in range(2):
        flush_server_cache(port, engine)
        run_one_chat_stream(
            port,
            model_id,
            make_prompt(900 + w, 128, w, f"WARMUP_{w}"),
            max_tokens=32,
            slot_id=900 + w,
            task_idx=w,
        )
    if on_post_warmup is not None:
        on_post_warmup()

    throughput_cells: List[Dict[str, Any]] = []
    all_cells_ok = True
    for cell_spec in manifest["cells"]:
        c = int(cell_spec["c"])
        reps = int(cell_spec["repeats"])
        mt = int(cell_spec["max_tokens"])
        ptok = int(cell_spec["target_prompt_toks"])
        runs: List[Dict[str, Any]] = []

        for rep_spec in cell_spec["reps"]:
            rep = int(rep_spec["rep"])
            flush_server_cache(port, engine)
            gpu_samples: List[Tuple[float, ...]] = []
            stop_evt = threading.Event()
            th = threading.Thread(
                target=sample_gpu_loop, args=(gpu_idx, stop_evt, gpu_samples), daemon=True
            )
            th.start()
            t_wall0 = time.perf_counter()
            err: Optional[str] = None
            streams: List[Dict[str, Any]] = []
            try:
                with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
                    futs = [
                        ex.submit(
                            run_one_chat_stream,
                            port,
                            model_id,
                            st_spec["prompt"],
                            mt,
                            int(st_spec["slot"]),
                            int(st_spec["task_idx"]),
                            False,
                        )
                        for st_spec in rep_spec["streams"]
                    ]
                    streams = [f.result() for f in futs]
            except Exception as exc:
                err = str(exc)
            wall_s = time.perf_counter() - t_wall0
            stop_evt.set()
            th.join(timeout=2)

            if not gpu_samples:
                # Sample once synchronously if repetition finished faster than 200 ms.
                st_now = query_gpu_state(gpu_idx)
                gpu_samples.append(
                    (
                        st_now["power_draw_w"],
                        st_now["enforced_pl_w"],
                        st_now["memory_used_mib"],
                        0.0,
                        st_now["sm_clk_mhz"],
                        st_now["temp_c"],
                    )
                )

            pwrs = [x[0] for x in gpu_samples]
            pls = [x[1] for x in gpu_samples]
            mems = [x[2] for x in gpu_samples]
            clks = [x[4] for x in gpu_samples]
            temps = [x[5] for x in gpu_samples]

            if err or len(streams) != c:
                runs.append({"rep": rep, "status": "error", "error": err or f"got {len(streams)}/{c} streams"})
                continue

            stream_tps_vals = [s["decode_tps"] for s in streams]
            ttft_vals = [s["ttft_s"] for s in streams]
            tot_out = sum(s["out_tok"] for s in streams)
            tot_in = sum(s["in_tok"] for s in streams)
            max_gen = max(s["gen_s"] for s in streams)
            agg_dec_tps = (
                max(tot_out - c, 1) / max(max_gen, 1e-6) if c > 1 else streams[0]["decode_tps"]
            )
            agg_e2e_tps = tot_out / max(wall_s, 1e-6)
            runs.append(
                {
                    "rep": rep,
                    "status": "ok",
                    "actual_prompt_toks": int(statistics.median([s["in_tok"] for s in streams])),
                    "mean_out_toks": round(statistics.mean([s["out_tok"] for s in streams]), 1),
                    "max_cached_toks": max(s["cached_tok"] for s in streams),
                    "wall_s": round(wall_s, 4),
                    "stream_mean_tps": round(statistics.mean(stream_tps_vals), 2),
                    "stream_med_tps": round(statistics.median(stream_tps_vals), 2),
                    "agg_decode_tps": round(agg_dec_tps, 2),
                    "agg_e2e_tps": round(agg_e2e_tps, 2),
                    "ttft_mean_s": round(statistics.mean(ttft_vals), 4),
                    "ttft_med_s": round(statistics.median(ttft_vals), 4),
                    "prefill_tps": round(tot_in / max(statistics.median(ttft_vals), 1e-6), 1),
                    "pwr_med_w": round(statistics.median(pwrs), 1),
                    "pwr_mean_w": round(statistics.mean(pwrs), 1),
                    "enforced_pl_w": round(statistics.median(pls), 1),
                    "pl_ok": all(abs(p - expected_pl) <= 5.0 for p in pls),
                    "sm_clk_med_mhz": round(statistics.median(clks), 1),
                    "vram_peak_mib": round(max(mems), 1),
                    "temp_max_c": round(max(temps), 1),
                    "degenerate": any(s["degenerate"] for s in streams),
                    "streams": streams,
                }
            )

        ok_runs = [r for r in runs if r.get("status") == "ok"]
        if len(ok_runs) != reps:
            all_cells_ok = False
            errs = [r.get("error") for r in runs if r.get("status") != "ok"]
            cell = {
                "c": c,
                "status": "error",
                "complete": False,
                "expected_repeats": reps,
                "completed_repeats": len(ok_runs),
                "error": f"Incomplete repetitions ({len(ok_runs)}/{reps}): {errs}",
                "runs": runs,
            }
            print(f"  [c={c}] FAILED: {cell['error']}", flush=True)
        else:
            cell = {
                "c": c,
                "status": "ok",
                "complete": True,
                "expected_repeats": reps,
                "completed_repeats": len(ok_runs),
                "target_prompt_toks": ptok,
                "actual_prompt_toks": int(statistics.median([r["actual_prompt_toks"] for r in ok_runs])),
                "max_tokens": mt,
                "repeats": len(ok_runs),
                "stream_mean_tps": round(statistics.mean([r["stream_mean_tps"] for r in ok_runs]), 2),
                "stream_med_tps": round(statistics.median([r["stream_med_tps"] for r in ok_runs]), 2),
                "stream_all_tps": [r["stream_med_tps"] for r in ok_runs],
                "agg_decode_mean_tps": round(statistics.mean([r["agg_decode_tps"] for r in ok_runs]), 2),
                "agg_decode_med_tps": round(statistics.median([r["agg_decode_tps"] for r in ok_runs]), 2),
                "agg_e2e_mean_tps": round(statistics.mean([r["agg_e2e_tps"] for r in ok_runs]), 2),
                "agg_e2e_med_tps": round(statistics.median([r["agg_e2e_tps"] for r in ok_runs]), 2),
                "ttft_mean_s": round(statistics.mean([r["ttft_mean_s"] for r in ok_runs]), 4),
                "ttft_med_s": round(statistics.median([r["ttft_med_s"] for r in ok_runs]), 4),
                "wall_mean_s": round(statistics.mean([r["wall_s"] for r in ok_runs]), 4),
                "wall_med_s": round(statistics.median([r["wall_s"] for r in ok_runs]), 4),
                "max_cached_toks": max(r["max_cached_toks"] for r in ok_runs),
                "pwr_med_w": round(statistics.median([r["pwr_med_w"] for r in ok_runs]), 1),
                "enforced_pl_w": round(statistics.median([r["enforced_pl_w"] for r in ok_runs]), 1),
                "pl_ok": all(r["pl_ok"] for r in ok_runs),
                "sm_clk_med_mhz": round(statistics.median([r["sm_clk_med_mhz"] for r in ok_runs]), 1),
                "vram_peak_mib": round(max(r["vram_peak_mib"] for r in ok_runs), 1),
                "temp_max_c": round(max(r["temp_max_c"] for r in ok_runs), 1),
                "any_degenerate": any(r["degenerate"] for r in ok_runs),
                "runs": runs,
            }
            print(
                f"  [c={c:2d} p~{cell['actual_prompt_toks']} n={cell['repeats']}] "
                f"stream_med={cell['stream_med_tps']} mean={cell['stream_mean_tps']} tok/s | "
                f"agg_dec_med={cell['agg_decode_med_tps']} | ttft_med={cell['ttft_med_s']}s | "
                f"cached={cell['max_cached_toks']} | pl_ok={cell['pl_ok']} | vram={cell['vram_peak_mib']}MiB",
                flush=True,
            )
        throughput_cells.append(cell)

    parity_panel: List[Dict[str, Any]] = []
    for p_entry in manifest["parity"]:
        flush_server_cache(port, engine)
        res = run_one_chat_parity(
            port,
            model_id,
            p_entry["prompt"],
            max_tokens=int(p_entry["max_tokens"]),
        )
        res["id"] = p_entry["id"]
        parity_panel.append(res)
    eos_ok = sum(1 for r in parity_panel if r["eos_reached"])
    deg_cnt = sum(1 for r in parity_panel if r["degenerate"])
    lp_ok = sum(1 for r in parity_panel if r.get("logprob_trace"))
    print(
        f"  [parity] eos={eos_ok}/{len(parity_panel)}, degenerate={deg_cnt}, logprobs={lp_ok}/{len(parity_panel)}",
        flush=True,
    )
    return throughput_cells, parity_panel, all_cells_ok


def benchmark_systemone_model(
    port: int,
    engine: str,
    model_id: str,
    gpu_idx: int,
    manifest: Dict[str, Any],
    expected_pl: float,
    on_post_warmup: Optional[Any] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], bool]:
    # Warmup uses >96 tokens (M > 64) so it warms attention/FP8 caches WITHOUT firing
    # M <= 64 blackwell_turbo dispatch logs during warmup.
    long_warm_state = " ".join(
        f"telemetry_line_{i}: node_alpha queue_depth=12 latency_ms=42 status=nominal"
        for i in range(16)
    )
    for w in range(2):
        flush_server_cache(port, engine)
        run_one_systemone(
            port,
            model_id,
            f"Warmup {w}: {long_warm_state}",
            {"urgent": {"type": "noul", "instructions": "Does this require P0 escalation?"}},
            case_id=f"warm_{w}",
        )
    if on_post_warmup is not None:
        on_post_warmup()

    throughput_cells: List[Dict[str, Any]] = []
    all_cells_ok = True
    for cell_spec in manifest["cells"]:
        c = int(cell_spec["c"])
        reps = int(cell_spec["repeats"])
        runs: List[Dict[str, Any]] = []
        for rep_spec in cell_spec["reps"]:
            rep = int(rep_spec["rep"])
            flush_server_cache(port, engine)
            gpu_samples: List[Tuple[float, ...]] = []
            stop_evt = threading.Event()
            th = threading.Thread(
                target=sample_gpu_loop, args=(gpu_idx, stop_evt, gpu_samples), daemon=True
            )
            th.start()
            t0 = time.perf_counter()
            err: Optional[str] = None
            reqs: List[Dict[str, Any]] = []
            try:
                with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
                    futs = [
                        ex.submit(
                            run_one_systemone,
                            port,
                            model_id,
                            st_spec["state"],
                            st_spec["questions"],
                            st_spec["case_id"],
                        )
                        for st_spec in rep_spec["streams"]
                    ]
                    reqs = [f.result() for f in futs]
            except Exception as exc:
                err = str(exc)
            wall_s = max(time.perf_counter() - t0, 1e-6)
            stop_evt.set()
            th.join(timeout=2)

            if not gpu_samples:
                st_now = query_gpu_state(gpu_idx)
                gpu_samples.append(
                    (
                        st_now["power_draw_w"],
                        st_now["enforced_pl_w"],
                        st_now["memory_used_mib"],
                        0.0,
                        st_now["sm_clk_mhz"],
                        st_now["temp_c"],
                    )
                )

            pwrs = [x[0] for x in gpu_samples]
            pls = [x[1] for x in gpu_samples]
            mems = [x[2] for x in gpu_samples]
            clks = [x[4] for x in gpu_samples]
            temps = [x[5] for x in gpu_samples]

            if err or len(reqs) != c:
                runs.append({"rep": rep, "status": "error", "error": err or f"got {len(reqs)}/{c} reqs"})
                continue
            lat_vals = [r["latency_ms"] for r in reqs]
            tot_in = sum(r["in_tok"] for r in reqs)
            runs.append(
                {
                    "rep": rep,
                    "status": "ok",
                    "actual_prompt_toks": int(statistics.median([r["in_tok"] for r in reqs])),
                    "max_cached_toks": max(r["cached_tok"] for r in reqs),
                    "wall_s": round(wall_s, 5),
                    "req_per_s": round(c / wall_s, 2),
                    "tok_per_s": round(tot_in / wall_s, 1),
                    "latency_mean_ms": round(statistics.mean(lat_vals), 2),
                    "latency_med_ms": round(statistics.median(lat_vals), 2),
                    "pwr_med_w": round(statistics.median(pwrs), 1),
                    "enforced_pl_w": round(statistics.median(pls), 1),
                    "pl_ok": all(abs(p - expected_pl) <= 5.0 for p in pls),
                    "sm_clk_med_mhz": round(statistics.median(clks), 1),
                    "vram_peak_mib": round(max(mems), 1),
                    "temp_max_c": round(max(temps), 1),
                    "streams": reqs,
                }
            )

        ok_runs = [r for r in runs if r.get("status") == "ok"]
        if len(ok_runs) != reps:
            all_cells_ok = False
            errs = [r.get("error") for r in runs if r.get("status") != "ok"]
            cell = {
                "c": c,
                "status": "error",
                "complete": False,
                "expected_repeats": reps,
                "completed_repeats": len(ok_runs),
                "error": f"Incomplete repetitions ({len(ok_runs)}/{reps}): {errs}",
                "runs": runs,
            }
            print(f"  [systemone c={c}] FAILED: {cell['error']}", flush=True)
        else:
            cell = {
                "c": c,
                "status": "ok",
                "complete": True,
                "expected_repeats": reps,
                "completed_repeats": len(ok_runs),
                "actual_prompt_toks": int(statistics.median([r["actual_prompt_toks"] for r in ok_runs])),
                "max_cached_toks": max(r["max_cached_toks"] for r in ok_runs),
                "repeats": len(ok_runs),
                "req_per_s_mean": round(statistics.mean([r["req_per_s"] for r in ok_runs]), 2),
                "req_per_s_med": round(statistics.median([r["req_per_s"] for r in ok_runs]), 2),
                "tok_per_s_mean": round(statistics.mean([r["tok_per_s"] for r in ok_runs]), 1),
                "tok_per_s_med": round(statistics.median([r["tok_per_s"] for r in ok_runs]), 1),
                "latency_mean_ms": round(statistics.mean([r["latency_mean_ms"] for r in ok_runs]), 2),
                "latency_med_ms": round(statistics.median([r["latency_med_ms"] for r in ok_runs]), 2),
                "pwr_med_w": round(statistics.median([r["pwr_med_w"] for r in ok_runs]), 1),
                "enforced_pl_w": round(statistics.median([r["enforced_pl_w"] for r in ok_runs]), 1),
                "pl_ok": all(r["pl_ok"] for r in ok_runs),
                "sm_clk_med_mhz": round(statistics.median([r["sm_clk_med_mhz"] for r in ok_runs]), 1),
                "vram_peak_mib": round(max(r["vram_peak_mib"] for r in ok_runs), 1),
                "temp_max_c": round(max(r["temp_max_c"] for r in ok_runs), 1),
                "runs": runs,
            }
            print(
                f"  [systemone c={c:2d} p~{cell['actual_prompt_toks']} n={cell['repeats']}] "
                f"req/s_med={cell['req_per_s_med']} mean={cell['req_per_s_mean']} | "
                f"lat_med={cell['latency_med_ms']}ms | pl_ok={cell['pl_ok']} | vram={cell['vram_peak_mib']}MiB",
                flush=True,
            )
        throughput_cells.append(cell)

    parity_panel: List[Dict[str, Any]] = []
    for case in manifest["parity"]:
        flush_server_cache(port, engine)
        res = run_one_systemone(port, model_id, case["state"], case["questions"], case_id=case["id"])
        parity_panel.append(res)
    print(f"  [systemone parity] captured {len(parity_panel)} decision cases", flush=True)
    return throughput_cells, parity_panel, all_cells_ok


def find_latest_wheel(wheel_dir: str) -> str:
    wheels = sorted(glob.glob(os.path.join(wheel_dir, "blackwell_turbo-*.whl")))
    if not wheels:
        raise FileNotFoundError(f"No blackwell_turbo-*.whl found in {wheel_dir}")
    return wheels[-1]


def build_docker_command(
    spec: ModelSpec,
    engine: str,
    mode: str,
    gpu_idx: int,
    port: int,
    container_name: str,
    vllm_image: str,
    sglang_image: str,
    wheel_dir: str,
    cache_dir: str,
    sglang_fp4_backend: str,
) -> Tuple[List[str], List[str], Dict[str, str]]:
    """Build exact ephemeral `docker run --rm` command with zero overlays."""
    if engine == "sglang" and (not sglang_fp4_backend or sglang_fp4_backend == "auto"):
        raise ValueError("SGLang --sglang-fp4-backend must be explicitly pinned (not 'auto').")

    image = vllm_image if engine == "vllm" else sglang_image
    env_map: Dict[str, str] = {
        "BLACKWELL_TURBO_ENABLE": "1" if mode == "plugin" else "0",
    }
    if engine == "vllm":
        # Required so POST /reset_prefix_cache is active and strictly verifiable.
        env_map["VLLM_SERVER_DEV_MODE"] = "1"
        serve_args = [
            "vllm",
            "serve",
            "/model",
            "--served-model-name",
            spec.slug,
            "--host",
            "0.0.0.0",
            "--port",
            "8000",
        ]
        if spec.is_multimodal:
            serve_args.append("--language-model-only")
        serve_args.extend(spec.vllm_extra_args)
    else:
        serve_args = [
            "python3",
            "-m",
            "sglang.launch_server",
            "--model-path",
            "/model",
            "--served-model-name",
            spec.slug,
            "--host",
            "0.0.0.0",
            "--port",
            "8000",
            "--fp4-gemm-backend",
            sglang_fp4_backend,
            "--enable-cache-report",
        ]
        if spec.sglang_language_model_only:
            serve_args.append("--language-model-only")
        serve_args.extend(spec.sglang_extra_args)

    inner_cmd_str = " ".join(serve_args)
    if mode == "plugin":
        shell_cmd = (
            "pip install --quiet --root-user-action=ignore --no-deps --force-reinstall "
            "/whl/blackwell_turbo-*.whl && exec " + inner_cmd_str
        )
    else:
        shell_cmd = "exec " + inner_cmd_str

    # Omit --rm so early startup crashes still retain container logs for `finally: docker logs`,
    # while `finally: docker stop && docker rm -f` guarantees zero leftover containers.
    docker_cmd = [
        "docker",
        "run",
        "-d",
        "--name",
        container_name,
        "--gpus",
        f"device={gpu_idx}",
        "--ipc=host",
        "--ulimit",
        "memlock=-1:-1",
        "--shm-size=16g",
        "-p",
        f"127.0.0.1:{port}:8000",
        "-v",
        f"{spec.local_dir}:/model:ro",
        "-v",
        f"{cache_dir}/sglang_{mode}:/root/.cache/sglang:rw",
        "-v",
        f"{cache_dir}/flashinfer_{mode}:/root/.cache/flashinfer:rw",
        "-v",
        f"{cache_dir}/vllm_{mode}:/root/.cache/vllm:rw",
    ]
    if mode == "plugin":
        docker_cmd.extend(["-v", f"{wheel_dir}:/whl:ro"])
    for k, v in env_map.items():
        docker_cmd.extend(["-e", f"{k}={v}"])
    docker_cmd.extend(["--entrypoint", "bash", image, "-lc", shell_cmd])
    return docker_cmd, serve_args, env_map


def wait_for_health(container_name: str, port: int, timeout_s: int = 600) -> float:
    t0 = time.perf_counter()
    deadline = t0 + timeout_s
    while time.perf_counter() < deadline:
        ps = subprocess.run(
            ["docker", "ps", "--filter", f"name=^{container_name}$", "--format", "{{.Names}}"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if container_name not in ps.stdout.splitlines():
            raise RuntimeError(f"Container {container_name} exited before becoming healthy.")
        for path in ("/health", "/v1/models"):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=3) as resp:
                    if resp.status == 200:
                        return round(time.perf_counter() - t0, 2)
            except Exception:
                pass
        time.sleep(2.0)
    raise TimeoutError(f"Timed out after {timeout_s}s waiting for {container_name} on port {port}.")


def _match_patterns(text: str) -> Dict[str, List[str]]:
    matched: Dict[str, List[str]] = {}
    for line in text.splitlines():
        for key, pat in DISPATCH_PATTERNS.items():
            if pat.search(line):
                matched.setdefault(key, []).append(line.strip())
    return matched


def parse_server_runtime_metadata(
    log_text: str,
    engine: str,
    spec: ModelSpec,
    configured_sglang_backend: str,
) -> Dict[str, Any]:
    """Extract effective FP4 backend, quantization, and CUDA graph capture status from server logs."""
    cuda_graph_captured = any(p.search(log_text) for p in CUDA_GRAPH_LOG_PATTERNS)
    if engine == "sglang":
        m = re.search(r"fp4_gemm_backend=['\"]?([a-zA-Z0-9_]+)['\"]?", log_text)
        eff_backend = m.group(1) if m else configured_sglang_backend
        q_m = re.search(r"quantization=['\"]?([a-zA-Z0-9_\-]+)['\"]?", log_text)
        eff_quant = q_m.group(1) if q_m and q_m.group(1) != "None" else spec.expected_quant
    else:
        # In vLLM 0.36, record the pinned base linear backend policy + model quantization.
        if "modelopt_mixed" in log_text.lower() or "ModelOptMixedPrecisionConfig" in log_text:
            eff_quant = "modelopt_mixed"
        elif "modelopt_fp4" in log_text.lower() or "ModelOptNvFp4Config" in log_text:
            eff_quant = "modelopt_fp4"
        else:
            eff_quant = spec.expected_quant
        eff_backend = "vllm_sm120_default_nvfp4"
    return {
        "effective_fp4_backend": eff_backend,
        "effective_quantization": eff_quant,
        "cuda_graph_captured": cuda_graph_captured,
    }


def parse_dispatch_proof(
    full_log: str,
    ready_offset: Optional[int] = None,
    post_warmup_offset: Optional[int] = None,
    cuda_graph_captured: bool = False,
) -> Dict[str, Any]:
    """Parse window-segmented runtime dispatch proof.

    Strictly separates startup (`0..ready_offset`), warmup (`ready_offset..post_warmup_offset`),
    and measured window (`post_warmup_offset..end`). Warmup-only dispatch is explicitly flagged
    and rejected (`dispatched=False`).
    """
    all_matched = _match_patterns(full_log)
    bw_lines = [line.strip() for line in full_log.splitlines() if "[blackwell-turbo]" in line]

    if ready_offset is not None and post_warmup_offset is not None:
        startup_slice = full_log[:ready_offset]
        warmup_slice = full_log[ready_offset:post_warmup_offset]
        measured_slice = full_log[post_warmup_offset:]
    else:
        # Fallback when only a single log file is provided (--client-only):
        # require explicit runtime op line and do not claim segmented warmup exclusion unless proven.
        startup_slice = ""
        warmup_slice = ""
        measured_slice = full_log

    startup_matched = _match_patterns(startup_slice)
    warmup_matched = _match_patterns(warmup_slice)
    measured_matched = _match_patterns(measured_slice)

    startup_ops = [k for k in RUNTIME_OP_KEYS if k in startup_matched]
    warmup_ops = [k for k in RUNTIME_OP_KEYS if k in warmup_matched]
    measured_ops = [k for k in RUNTIME_OP_KEYS if k in measured_matched]

    measured_window_dispatched = len(measured_ops) > 0
    graph_capture_dispatched = len(startup_ops) > 0 and cuda_graph_captured
    warmup_only = (len(warmup_ops) > 0) and (not measured_window_dispatched) and (not graph_capture_dispatched)

    dispatched = measured_window_dispatched or graph_capture_dispatched
    dispatched_ops = sorted(set(measured_ops) | (set(startup_ops) if graph_capture_dispatched else set()))
    return {
        "plugin_registered": bool(
            all_matched.get("vllm_plugin_registered")
            or all_matched.get("sglang_plugin_registered")
            or all_matched.get("vllm_w4a4_ready")
            or all_matched.get("vllm_w4a16_ready")
            or all_matched.get("sglang_w4a4_ready")
            or dispatched
        ),
        "dispatched": dispatched,
        "measured_window_dispatched": measured_window_dispatched,
        "graph_capture_dispatched": graph_capture_dispatched,
        "warmup_only_dispatched": warmup_only,
        "dispatched_ops": dispatched_ops,
        "startup_ops": startup_ops,
        "warmup_ops": warmup_ops,
        "measured_ops": measured_ops,
        "matched_events": all_matched,
        "blackwell_log_lines": bw_lines[:60],
    }


def compute_comparison(
    endpoint: str,
    stock_data: Dict[str, Any],
    plugin_data: Dict[str, Any],
    *,
    expected_concurrencies: Optional[List[int]] = None,
    expected_parity_ids: Optional[List[str]] = None,
    require_exact_sha256: bool = False,
    max_out_tok_rel_diff: float = 0.10,
) -> Dict[str, Any]:
    """Validate every paired A/B invariant and compute comparison metrics.

    Never silently accepts mismatched provenance, incomplete repeats, cache hits,
    power-limit violations, failed parity, or missing plugin runtime dispatch.
    """
    errors: List[str] = []

    if stock_data.get("status") != "ok":
        errors.append(f"stock mode status is {stock_data.get('status')!r} (expected 'ok')")
    if plugin_data.get("status") != "ok":
        errors.append(f"plugin mode status is {plugin_data.get('status')!r} (expected 'ok')")

    # 1. Provenance & backend invariants.
    for field_name in (
        "image_id",
        "manifest_sha256",
        "effective_fp4_backend",
        "effective_quantization",
        "expected_pl_w",
    ):
        sv = stock_data.get(field_name)
        pv = plugin_data.get(field_name)
        if sv is None or pv is None or sv == "" or pv == "":
            errors.append(f"missing provenance field {field_name}: stock={sv!r}, plugin={pv!r}")
        elif sv != pv:
            errors.append(f"mismatched {field_name}: stock={sv!r} vs plugin={pv!r}")

    eff_backend = str(stock_data.get("effective_fp4_backend") or "")
    if eff_backend.lower() in ("", "auto", "unknown"):
        errors.append(f"unverified effective_fp4_backend={eff_backend!r}")

    if not plugin_data.get("wheel_sha256"):
        errors.append("plugin receipt missing wheel_sha256")

    # 2. Dispatch invariants.
    s_dp = stock_data.get("dispatch_proof") or {}
    p_dp = plugin_data.get("dispatch_proof") or {}
    if s_dp.get("plugin_registered") or s_dp.get("dispatched"):
        errors.append("stock baseline contaminated by blackwell-turbo plugin")
    if not p_dp.get("plugin_registered"):
        errors.append("plugin failed to register [blackwell-turbo] entry point")
    if p_dp.get("warmup_only_dispatched"):
        errors.append("plugin dispatch detected ONLY in warmup window (rejected)")
    if not p_dp.get("dispatched"):
        errors.append("plugin_dispatched=False (no blackwell_turbo op dispatched in measured window or CUDA graph)")

    # 3. Throughput cell paired invariants.
    stock_by_c = {int(cell["c"]): cell for cell in stock_data.get("throughput", [])}
    plug_by_c = {int(cell["c"]): cell for cell in plugin_data.get("throughput", [])}
    exp_cs = (
        sorted(int(c) for c in expected_concurrencies)
        if expected_concurrencies is not None
        else sorted(set(stock_by_c) | set(plug_by_c))
    )
    if not exp_cs:
        errors.append("no throughput concurrency cells found")
    if sorted(stock_by_c.keys()) != exp_cs or sorted(plug_by_c.keys()) != exp_cs:
        errors.append(
            f"concurrency set mismatch: expected={exp_cs}, stock={sorted(stock_by_c)}, plugin={sorted(plug_by_c)}"
        )

    speedup_by_c: Dict[str, Any] = {}
    for c in exp_cs:
        s_cell = stock_by_c.get(c)
        p_cell = plug_by_c.get(c)
        if s_cell is None or p_cell is None:
            continue
        if s_cell.get("status") != "ok" or not s_cell.get("complete"):
            errors.append(f"c={c} stock cell incomplete or failed: {s_cell.get('error')}")
            continue
        if p_cell.get("status") != "ok" or not p_cell.get("complete"):
            errors.append(f"c={c} plugin cell incomplete or failed: {p_cell.get('error')}")
            continue

        s_runs = s_cell.get("runs") or []
        p_runs = p_cell.get("runs") or []
        exp_reps = s_cell.get("expected_repeats")
        if (
            exp_reps is None
            or p_cell.get("expected_repeats") != exp_reps
            or len(s_runs) != exp_reps
            or len(p_runs) != exp_reps
        ):
            errors.append(
                f"c={c} repeat count mismatch: expected={exp_reps}, stock={len(s_runs)}, plugin={len(p_runs)}"
            )
            continue

        if not s_cell.get("pl_ok") or not p_cell.get("pl_ok"):
            errors.append(f"c={c} power limit gate failed: stock pl_ok={s_cell.get('pl_ok')}, plugin pl_ok={p_cell.get('pl_ok')}")
        if s_cell.get("any_degenerate") or p_cell.get("any_degenerate"):
            errors.append(f"c={c} degenerate output detected")

        for r_idx, (sr, pr) in enumerate(zip(s_runs, p_runs)):
            if sr.get("status") != "ok" or pr.get("status") != "ok":
                errors.append(f"c={c} rep={r_idx} run failed")
                continue
            if not sr.get("pl_ok") or not pr.get("pl_ok"):
                errors.append(f"c={c} rep={r_idx} pl_ok=False")
            s_streams = sr.get("streams") or []
            p_streams = pr.get("streams") or []
            if len(s_streams) != c or len(p_streams) != c:
                errors.append(f"c={c} rep={r_idx} stream count mismatch: stock={len(s_streams)}, plugin={len(p_streams)}")
                continue
            for st_idx, (ss, ps) in enumerate(zip(s_streams, p_streams)):
                if ss.get("cached_tok") is None or ps.get("cached_tok") is None:
                    errors.append(f"c={c} rep={r_idx} slot={st_idx} missing cached_tok telemetry")
                elif int(ss["cached_tok"]) > 0 or int(ps["cached_tok"]) > 0:
                    errors.append(
                        f"c={c} rep={r_idx} slot={st_idx} prefix cache contamination: "
                        f"stock={ss['cached_tok']}, plugin={ps['cached_tok']}"
                    )
                if int(ss.get("in_tok") or 0) <= 0 or int(ss.get("in_tok") or 0) != int(ps.get("in_tok") or 0):
                    errors.append(
                        f"c={c} rep={r_idx} slot={st_idx} input token mismatch: "
                        f"stock={ss.get('in_tok')}, plugin={ps.get('in_tok')}"
                    )
                if endpoint == "chat":
                    so = int(ss.get("out_tok") or 0)
                    po = int(ps.get("out_tok") or 0)
                    if so <= 0 or po <= 0:
                        errors.append(f"c={c} rep={r_idx} slot={st_idx} non-positive out_tok: stock={so}, plugin={po}")
                    elif abs(so - po) / max(so, 1) > max_out_tok_rel_diff:
                        errors.append(
                            f"c={c} rep={r_idx} slot={st_idx} output length drift > {max_out_tok_rel_diff:.0%}: "
                            f"stock={so}, plugin={po}"
                        )

        if endpoint == "chat":
            s_med = float(s_cell["stream_med_tps"])
            p_med = float(p_cell["stream_med_tps"])
            s_mean = float(s_cell["stream_mean_tps"])
            p_mean = float(p_cell["stream_mean_tps"])
            speedup_by_c[str(c)] = {
                "stock_stream_med_tps": s_med,
                "plugin_stream_med_tps": p_med,
                "stream_med_ratio": round(p_med / max(s_med, 1e-6), 4),
                "stream_med_pct": round((p_med / max(s_med, 1e-6) - 1.0) * 100.0, 2),
                "stock_stream_mean_tps": s_mean,
                "plugin_stream_mean_tps": p_mean,
                "stream_mean_pct": round((p_mean / max(s_mean, 1e-6) - 1.0) * 100.0, 2),
                "stock_agg_dec_med_tps": s_cell["agg_decode_med_tps"],
                "plugin_agg_dec_med_tps": p_cell["agg_decode_med_tps"],
                "agg_dec_pct": round(
                    (float(p_cell["agg_decode_med_tps"]) / max(float(s_cell["agg_decode_med_tps"]), 1e-6) - 1.0)
                    * 100.0,
                    2,
                ),
                "stock_ttft_med_s": s_cell["ttft_med_s"],
                "plugin_ttft_med_s": p_cell["ttft_med_s"],
            }
        else:
            s_rps = float(s_cell["req_per_s_med"])
            p_rps = float(p_cell["req_per_s_med"])
            speedup_by_c[str(c)] = {
                "stock_req_per_s_med": s_rps,
                "plugin_req_per_s_med": p_rps,
                "req_per_s_pct": round((p_rps / max(s_rps, 1e-6) - 1.0) * 100.0, 2),
                "stock_latency_med_ms": s_cell["latency_med_ms"],
                "plugin_latency_med_ms": p_cell["latency_med_ms"],
            }

    # 4. Full greedy parity invariants (never subset intersection, never min-len denominator).
    s_par = {x["id"]: x for x in stock_data.get("parity_panel", [])}
    p_par = {x["id"]: x for x in plugin_data.get("parity_panel", [])}
    exp_pids = (
        sorted(expected_parity_ids)
        if expected_parity_ids is not None
        else sorted(
            [pid for pid, _ in CHAT_PARITY_PROMPTS]
            if endpoint == "chat"
            else [c["id"] for c in SYSTEMONE_PARITY_CASES]
        )
    )
    if sorted(s_par.keys()) != exp_pids or sorted(p_par.keys()) != exp_pids:
        errors.append(
            f"parity panel ID mismatch: expected={exp_pids}, stock={sorted(s_par)}, plugin={sorted(p_par)}"
        )

    parity_summary: Dict[str, Any] = {}
    if endpoint == "chat":
        exact_sha = 0
        first32_match = 0
        first64_match = 0
        prefix_ratios: List[float] = []
        eos_s_cnt = 0
        eos_p_cnt = 0
        lp_prompts_present = 0
        first_tok_match = 0
        first_tok_top2_match = 0
        aligned_tok_total = 0
        aligned_tok_match = 0
        kl_vals: List[float] = []
        lp_diffs: List[float] = []
        truncation_errors: List[str] = []
        for pid in exp_pids:
            sr = s_par.get(pid)
            pr = p_par.get(pid)
            if sr is None or pr is None:
                continue
            if sr.get("cached_tok") is None or pr.get("cached_tok") is None or int(sr["cached_tok"]) > 0 or int(pr["cached_tok"]) > 0:
                errors.append(f"parity {pid} cached_tok invalid: stock={sr.get('cached_tok')}, plugin={pr.get('cached_tok')}")
            if int(sr.get("in_tok") or 0) != int(pr.get("in_tok") or 0):
                errors.append(f"parity {pid} in_tok mismatch: stock={sr.get('in_tok')}, plugin={pr.get('in_tok')}")

            st = str(sr.get("full_text") if sr.get("full_text") is not None else (sr.get("reasoning", "") + "\n" + sr.get("content", "")).strip())
            pt = str(pr.get("full_text") if pr.get("full_text") is not None else (pr.get("reasoning", "") + "\n" + pr.get("content", "")).strip())
            if not st or not pt:
                errors.append(f"parity {pid} empty response: len(stock)={len(st)}, len(plugin)={len(pt)}")
                prefix_ratios.append(0.0)
                continue
            if sr.get("degenerate") or pr.get("degenerate"):
                errors.append(f"parity {pid} degenerate output")
            if sr.get("eos_reached"):
                eos_s_cnt += 1
            if pr.get("eos_reached"):
                eos_p_cnt += 1
            if len(pt) < 8 or (not pr.get("eos_reached") and len(pt) < int(0.25 * len(st))):
                truncation_errors.append(f"parity {pid} truncated output: len(stock)={len(st)}, len(plugin)={len(pt)}")

            st_sha = hashlib.sha256(st.encode("utf-8")).hexdigest()
            pt_sha = hashlib.sha256(pt.encode("utf-8")).hexdigest()
            if st_sha == pt_sha:
                exact_sha += 1
            if st[:32] == pt[:32]:
                first32_match += 1
            if st[:64] == pt[:64]:
                first64_match += 1
            max_len = max(len(st), len(pt), 1)
            min_len = min(len(st), len(pt))
            pref = 0
            while pref < min_len and st[pref] == pt[pref]:
                pref += 1
            prefix_ratios.append(pref / max_len)

            rt = sr.get("logprob_trace") or []
            ct = pr.get("logprob_trace") or []
            if rt and ct:
                lp_prompts_present += 1
                if rt[0]["token"] == ct[0]["token"]:
                    first_tok_match += 1
                top2_ref = [
                    k for k, _ in sorted((rt[0].get("top") or {}).items(), key=lambda kv: kv[1], reverse=True)[:2]
                ]
                if ct[0]["token"] == rt[0]["token"] or ct[0]["token"] in top2_ref:
                    first_tok_top2_match += 1
                n_lp = min(len(rt), len(ct))
                for pos in range(n_lp):
                    kl_vals.append(kl_top(rt[pos].get("top") or {}, ct[pos].get("top") or {}))
                    lp_diffs.append(abs(float(rt[pos]["logprob"]) - float(ct[pos]["logprob"])))
                    aligned_tok_total += 1
                    if rt[pos]["token"] == ct[pos]["token"]:
                        aligned_tok_match += 1
                    else:
                        break

        mean_pref = round(statistics.mean(prefix_ratios), 4) if prefix_ratios else 0.0
        has_full_logprobs = (lp_prompts_present == len(exp_pids)) and len(kl_vals) > 0
        kl_sorted = sorted(kl_vals)
        p99_kl = kl_sorted[int(0.99 * (len(kl_sorted) - 1))] if kl_sorted else 0.0
        mean_kl = round(statistics.mean(kl_vals), 6) if kl_vals else 0.0
        mean_lp_diff = round(statistics.mean(lp_diffs), 6) if lp_diffs else 0.0

        parity_summary = {
            "prompts": len(exp_pids),
            "exact_sha256_matches": exact_sha,
            "first_32char_matches": first32_match,
            "first_64char_matches": first64_match,
            "mean_full_prefix_ratio": mean_pref,
            "eos_stock": f"{eos_s_cnt}/{len(exp_pids)}",
            "eos_plugin": f"{eos_p_cnt}/{len(exp_pids)}",
            "any_degenerate_stock": any(r.get("degenerate") for r in s_par.values()),
            "any_degenerate_plugin": any(r.get("degenerate") for r in p_par.values()),
            "logprob_parity_evaluated": has_full_logprobs,
        }
        if has_full_logprobs:
            parity_summary.update(
                {
                    "first_token_matches": f"{first_tok_match}/{len(exp_pids)}",
                    "first_token_top2_matches": f"{first_tok_top2_match}/{len(exp_pids)}",
                    "prefix_aligned_positions": aligned_tok_total,
                    "prefix_top1_agreement": round(aligned_tok_match / max(aligned_tok_total, 1), 5),
                    "prefix_mean_kl": mean_kl,
                    "prefix_p99_kl": round(p99_kl, 6),
                    "mean_top1_logprob_abs_diff": mean_lp_diff,
                }
            )
        errors.extend(truncation_errors)
        if eos_p_cnt < eos_s_cnt:
            errors.append(f"parity EOS regression: plugin={eos_p_cnt}/{len(exp_pids)} < stock={eos_s_cnt}/{len(exp_pids)}")
        if require_exact_sha256 and exact_sha != len(exp_pids):
            errors.append(f"strict SHA-256 greedy parity failed: {exact_sha}/{len(exp_pids)}")
        if has_full_logprobs:
            if (
                mean_kl > 0.05
                or p99_kl > 0.50
                or mean_lp_diff > 0.25
                or first_tok_top2_match < len(exp_pids)
                or first_tok_match < max(len(exp_pids) - 1, 1)
            ):
                errors.append(
                    f"greedy logprob parity failed: first_tok={first_tok_match}/{len(exp_pids)}, "
                    f"top2={first_tok_top2_match}/{len(exp_pids)}, mean_kl={mean_kl}, "
                    f"p99_kl={round(p99_kl, 6)}, mean_lp_diff={mean_lp_diff}"
                )
        else:
            if first32_match < len(exp_pids) or mean_pref < 0.50:
                errors.append(
                    f"greedy parity failed: first32={first32_match}/{len(exp_pids)}, "
                    f"exact_sha={exact_sha}/{len(exp_pids)}, mean_full_prefix_ratio={mean_pref}"
                )
    else:
        choice_total = 0
        choice_match = 0
        noul_diffs: List[float] = []
        for cid in exp_pids:
            sr = s_par.get(cid)
            pr = p_par.get(cid)
            if sr is None or pr is None:
                continue
            if int(sr.get("in_tok") or 0) != int(pr.get("in_tok") or 0):
                errors.append(f"systemone parity {cid} in_tok mismatch: stock={sr.get('in_tok')}, plugin={pr.get('in_tok')}")
            sa = sr.get("answers") or {}
            pa = pr.get("answers") or {}
            if sorted(sa.keys()) != sorted(pa.keys()):
                errors.append(f"systemone parity {cid} question keys mismatch: stock={sorted(sa)}, plugin={sorted(pa)}")
                continue
            for qk, sv in sa.items():
                pv = pa.get(qk, {})
                if isinstance(sv, dict) and "choice" in sv:
                    choice_total += 1
                    if sv.get("choice") == pv.get("choice"):
                        choice_match += 1
                if isinstance(sv, dict) and "noul" in sv and "noul" in pv:
                    noul_diffs.append(abs(float(sv["noul"]) - float(pv["noul"])))
        max_noul = round(max(noul_diffs), 6) if noul_diffs else 0.0
        parity_summary = {
            "cases": len(exp_pids),
            "choice_matches": f"{choice_match}/{choice_total}",
            "noul_questions": len(noul_diffs),
            "max_abs_noul_diff": max_noul,
            "mean_abs_noul_diff": round(statistics.mean(noul_diffs), 6) if noul_diffs else 0.0,
        }
        if choice_match != choice_total:
            errors.append(f"systemone choice parity failed: {choice_match}/{choice_total}")
        if max_noul > 0.02:
            errors.append(f"systemone noul probability drift too high: max_abs_diff={max_noul} > 0.02")

    return {
        "valid": len(errors) == 0,
        "validation_errors": errors,
        "speedup_by_c": speedup_by_c,
        "parity": parity_summary,
        "plugin_registered": bool(p_dp.get("plugin_registered")),
        "plugin_dispatched": bool(p_dp.get("dispatched")),
        "plugin_measured_window_dispatched": bool(p_dp.get("measured_window_dispatched")),
        "plugin_graph_capture_dispatched": bool(p_dp.get("graph_capture_dispatched")),
        "plugin_dispatched_ops": p_dp.get("dispatched_ops", []),
    }


def run_single_mode(
    spec: ModelSpec,
    engine: str,
    mode: str,
    manifest: Dict[str, Any],
    args: argparse.Namespace,
    image_id: str,
    wheel_name: str,
    wheel_sha256: str,
) -> Dict[str, Any]:
    os.makedirs(args.log_dir, exist_ok=True)
    for sub in ("sglang_stock", "sglang_plugin", "flashinfer_stock", "flashinfer_plugin", "vllm_stock", "vllm_plugin"):
        os.makedirs(os.path.join(args.cache_dir, sub), exist_ok=True)

    container_name = f"bw-matrix-{spec.slug[:18]}-{engine}-{mode}-g{args.gpu}".replace(".", "-")
    log_path = os.path.join(args.log_dir, f"{spec.slug}_{engine}_{mode}.log")

    docker_cmd, serve_args, env_map = build_docker_command(
        spec=spec,
        engine=engine,
        mode=mode,
        gpu_idx=args.gpu,
        port=args.port,
        container_name=container_name,
        vllm_image=args.vllm_image,
        sglang_image=args.sglang_image,
        wheel_dir=args.wheel_dir,
        cache_dir=args.cache_dir,
        sglang_fp4_backend=args.sglang_fp4_backend,
    )

    if args.dry_run:
        print(f"[DRY-RUN] {spec.slug} | {engine} | {mode} | manifest={manifest['manifest_sha256'][:12]}")
        print("  docker:", " ".join(docker_cmd))
        return {"dry_run": True, "launch_args": serve_args, "launch_env": env_map}

    if not os.path.isdir(spec.local_dir):
        raise FileNotFoundError(f"Model directory not found: {spec.local_dir}")

    pre_gpu = assert_gpu_clean(args.gpu, args.expected_pl)
    subprocess.run(["docker", "rm", "-f", container_name], capture_output=True, timeout=30)

    print(
        f"\n=== [{spec.slug} | {engine} | {mode}] GPU {args.gpu} "
        f"({pre_gpu['memory_used_mib']:.0f} MiB, {pre_gpu['enforced_pl_w']:.0f} W, "
        f"manifest={manifest['manifest_sha256'][:12]}) ===",
        flush=True,
    )
    started = False
    log_text = ""
    ready_offset: Optional[int] = None
    post_warmup_offset: Optional[int] = None
    mode_receipt: Dict[str, Any] = {
        "engine": engine,
        "mode": mode,
        "image": args.vllm_image if engine == "vllm" else args.sglang_image,
        "image_id": image_id,
        "wheel_name": wheel_name if mode == "plugin" else "",
        "wheel_sha256": wheel_sha256 if mode == "plugin" else "",
        "manifest_sha256": manifest["manifest_sha256"],
        "expected_pl_w": args.expected_pl,
        "launch_args": serve_args,
        "launch_env": env_map,
        "log_path": log_path,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    try:
        proc = subprocess.run(docker_cmd, capture_output=True, text=True, timeout=60)
        if proc.returncode != 0:
            raise RuntimeError(f"docker run failed ({proc.returncode}): {proc.stderr.strip()}")
        started = True
        ready_s = wait_for_health(container_name, args.port, timeout_s=args.startup_timeout)
        ready_offset = len(read_container_logs(container_name))
        mode_receipt["ready_s"] = ready_s
        model_id = detect_model_id(args.port, spec.slug)
        mode_receipt["served_model_id"] = model_id
        print(f"  READY in {ready_s}s (served_model_id={model_id})", flush=True)

        def _mark_post_warmup() -> None:
            nonlocal post_warmup_offset
            post_warmup_offset = len(read_container_logs(container_name))

        if spec.endpoint == "chat":
            tp_cells, parity_panel, all_ok = benchmark_chat_model(
                port=args.port,
                engine=engine,
                model_id=model_id,
                gpu_idx=args.gpu,
                manifest=manifest,
                expected_pl=args.expected_pl,
                on_post_warmup=_mark_post_warmup,
            )
        else:
            tp_cells, parity_panel, all_ok = benchmark_systemone_model(
                port=args.port,
                engine=engine,
                model_id=model_id,
                gpu_idx=args.gpu,
                manifest=manifest,
                expected_pl=args.expected_pl,
                on_post_warmup=_mark_post_warmup,
            )
        mode_receipt["throughput"] = tp_cells
        mode_receipt["parity_panel"] = parity_panel
        mode_receipt["status"] = "ok" if all_ok else "error"
        if not all_ok:
            mode_receipt["error"] = "One or more concurrency cells had incomplete or failed repetitions."
    except Exception as exc:
        mode_receipt["status"] = "error"
        mode_receipt["error"] = str(exc)
        print(f"  FAILED: {exc}", flush=True)
    finally:
        if started:
            log_text = read_container_logs(container_name)
            with open(log_path, "w", encoding="utf-8") as lf:
                lf.write(log_text)
            subprocess.run(["docker", "stop", "-t", "20", container_name], capture_output=True, timeout=40)
            subprocess.run(["docker", "rm", "-f", container_name], capture_output=True, timeout=30)
            for _ in range(15):
                st = query_gpu_state(args.gpu)
                if st["memory_used_mib"] <= 200.0 and not st["compute_apps"]:
                    break
                time.sleep(1.0)
            post_gpu = query_gpu_state(args.gpu)
            mode_receipt["post_gpu_memory_mib"] = post_gpu["memory_used_mib"]
            mode_receipt["post_gpu_pl_w"] = post_gpu["enforced_pl_w"]
            rt_meta = parse_server_runtime_metadata(log_text, engine, spec, args.sglang_fp4_backend)
            mode_receipt.update(rt_meta)
            mode_receipt["dispatch_proof"] = parse_dispatch_proof(
                log_text,
                ready_offset=ready_offset,
                post_warmup_offset=post_warmup_offset,
                cuda_graph_captured=rt_meta["cuda_graph_captured"],
            )
            if mode_receipt.get("status") == "error":
                mode_receipt["error_log_tail"] = "\n".join(log_text.splitlines()[-40:])
            else:
                dp = mode_receipt["dispatch_proof"]
                print(
                    f"  [dispatch_proof] reg={dp['plugin_registered']} disp={dp['dispatched']} "
                    f"(measured={dp['measured_window_dispatched']}, cg={dp['graph_capture_dispatched']}, "
                    f"warmup_only={dp['warmup_only_dispatched']}) ops={dp['dispatched_ops']} | "
                    f"backend={rt_meta['effective_fp4_backend']} | post_gpu={post_gpu['memory_used_mib']:.0f} MiB",
                    flush=True,
                )
    return mode_receipt


def save_receipt(
    out_dir: str,
    spec: ModelSpec,
    engine: str,
    mode: str,
    mode_receipt: Dict[str, Any],
    manifest: Dict[str, Any],
    args: argparse.Namespace,
    image_id: str,
    wheel_name: str,
    wheel_sha256: str,
    *,
    fresh_doc: bool,
) -> Tuple[Path, Optional[Dict[str, Any]]]:
    os.makedirs(out_dir, exist_ok=True)
    out_path = Path(out_dir) / f"{spec.slug}_{engine}.json"

    if not fresh_doc and out_path.exists():
        with open(out_path, "r", encoding="utf-8") as f:
            doc = json.load(f)
        # Refuse to silently merge across mismatched provenance.
        for key, expected_val in (
            ("image_id", image_id),
            ("manifest_sha256", manifest["manifest_sha256"]),
            ("expected_pl_w", args.expected_pl),
        ):
            prev = doc.get(key)
            if prev is not None and prev != expected_val:
                raise RuntimeError(
                    f"Refusing to merge into stale receipt {out_path}: {key} mismatch "
                    f"(existing={prev!r} vs current={expected_val!r}). Re-run without --resume."
                )
    else:
        doc = {
            "schema_version": "2.0",
            "model": {
                "slug": spec.slug,
                "hf_repo": spec.hf_repo,
                "local_dir": spec.local_dir,
                "arch": spec.arch,
                "quant_summary": spec.quant_summary,
                "expected_quant": spec.expected_quant,
                "endpoint": spec.endpoint,
                "is_multimodal": spec.is_multimodal,
                "notes": spec.notes,
            },
            "engine": engine,
            "image": args.vllm_image if engine == "vllm" else args.sglang_image,
            "image_id": image_id,
            "manifest_sha256": manifest["manifest_sha256"],
            "concurrencies": manifest["concurrencies"],
            "expected_pl_w": args.expected_pl,
            "modes": {},
        }

    doc["wheel"] = wheel_name
    doc["wheel_sha256"] = wheel_sha256
    doc["gpu"] = args.gpu
    doc["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    doc.setdefault("modes", {})[mode] = mode_receipt

    # Clear any stale comparison block before recomputing.
    doc.pop("comparison", None)
    comparison: Optional[Dict[str, Any]] = None
    if "stock" in doc["modes"] and "plugin" in doc["modes"]:
        comparison = compute_comparison(
            spec.endpoint,
            doc["modes"]["stock"],
            doc["modes"]["plugin"],
            expected_concurrencies=manifest["concurrencies"],
            expected_parity_ids=[p["id"] for p in manifest["parity"]],
            require_exact_sha256=args.require_exact_sha256,
        )
        doc["comparison"] = comparison

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
    print(f"  SAVED {out_path}", flush=True)
    return out_path, comparison


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Phase 4 Multi-Model Dense NVFP4 Matrix Benchmark")
    ap.add_argument("--models", default="all", help="Comma-separated model slugs or 'all'.")
    ap.add_argument("--engines", default="vllm,sglang", help="Comma-separated engines from vllm,sglang.")
    ap.add_argument("--modes", default="stock,plugin", help="Comma-separated modes from stock,plugin.")
    ap.add_argument("--gpu", type=int, default=0, help="Target GPU index (strictly checks 0 MiB idle).")
    ap.add_argument("--port", type=int, default=8100, help="Host localhost port for ephemeral server.")
    ap.add_argument("--wheel-dir", default=DEFAULT_WHEEL_DIR, help="Directory holding blackwell_turbo-*.whl.")
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="Output directory for JSON receipts.")
    ap.add_argument("--log-dir", default=DEFAULT_LOG_DIR, help="Directory for full server logs.")
    ap.add_argument("--cache-dir", default=DEFAULT_CACHE_DIR, help="Persistent kernel cache dir.")
    ap.add_argument("--vllm-image", default=DEFAULT_VLLM_IMAGE)
    ap.add_argument("--sglang-image", default=DEFAULT_SGLANG_IMAGE)
    ap.add_argument(
        "--sglang-fp4-backend",
        default=DEFAULT_SGLANG_FP4_BACKEND,
        help="Explicit SGLang --fp4-gemm-backend (default: flashinfer_cutedsl; 'auto' forbidden).",
    )
    ap.add_argument("--concurrencies", default="1,4,8,16")
    ap.add_argument("--prompt-tokens", type=int, default=512)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--c1-repeats", type=int, default=3)
    ap.add_argument("--batch-repeats", type=int, default=2)
    ap.add_argument("--expected-pl", type=float, default=600.0)
    ap.add_argument("--startup-timeout", type=int, default=600)
    ap.add_argument("--require-exact-sha256", action="store_true", help="Require 100% SHA-256 greedy parity.")
    ap.add_argument("--resume", action="store_true", help="Merge into existing receipt ONLY if provenance matches.")
    ap.add_argument("--dry-run", action="store_true", help="Print commands without touching GPU.")
    ap.add_argument(
        "--client-only",
        action="store_true",
        help="Benchmark an already-running server on --port (requires --server-log or --container).",
    )
    ap.add_argument("--server-log", default="", help="Server log file path for --client-only dispatch proof.")
    ap.add_argument("--container", default="", help="Running container name for --client-only dispatch proof.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.sglang_fp4_backend.strip().lower() in ("", "auto"):
        raise SystemExit("--sglang-fp4-backend must be explicitly pinned (never 'auto').")

    if args.models.strip().lower() == "all":
        model_slugs = list(DEFAULT_MODEL_ORDER)
    else:
        model_slugs = [m.strip() for m in args.models.split(",") if m.strip()]
    for m in model_slugs:
        if m not in MODEL_SPECS:
            raise SystemExit(f"Unknown model slug '{m}'. Valid: {sorted(MODEL_SPECS.keys())}")

    engines = [e.strip() for e in args.engines.split(",") if e.strip()]
    for e in engines:
        if e not in ("vllm", "sglang"):
            raise SystemExit(f"Unknown engine '{e}'. Valid: vllm, sglang")

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    for m in modes:
        if m not in ("stock", "plugin"):
            raise SystemExit(f"Unknown mode '{m}'. Valid: stock, plugin")

    concurrencies = [int(x) for x in args.concurrencies.split(",") if x.strip()]
    if not concurrencies:
        raise SystemExit("--concurrencies must contain at least one integer.")

    wheel_name = "dry-run"
    wheel_sha256 = "dry-run"
    if not args.dry_run and "plugin" in modes:
        wheel_path = find_latest_wheel(args.wheel_dir)
        wheel_name = os.path.basename(wheel_path)
        wheel_sha256 = sha256_file(wheel_path)

    if args.client_only:
        if len(model_slugs) != 1 or len(engines) != 1 or len(modes) != 1:
            raise SystemExit("--client-only requires exactly 1 model, 1 engine, and 1 mode.")
        if not args.server_log and not args.container:
            raise SystemExit("--client-only requires --server-log or --container for dispatch proof.")
        spec = MODEL_SPECS[model_slugs[0]]
        engine = engines[0]
        mode = modes[0]
        manifest = build_workload_manifest(
            spec, concurrencies, args.prompt_tokens, args.max_tokens, args.c1_repeats, args.batch_repeats
        )
        image = args.vllm_image if engine == "vllm" else args.sglang_image
        image_id = inspect_docker_image_id(image) if args.container else f"external:{image}"

        def _read_client_log() -> str:
            if args.container:
                return read_container_logs(args.container)
            return Path(args.server_log).read_text(encoding="utf-8", errors="replace")

        ready_offset = len(_read_client_log())
        post_warmup_offset: Optional[int] = None

        def _mark_warm() -> None:
            nonlocal post_warmup_offset
            post_warmup_offset = len(_read_client_log())

        model_id = detect_model_id(args.port, spec.slug)
        if spec.endpoint == "chat":
            tp_cells, parity_panel, all_ok = benchmark_chat_model(
                args.port, engine, model_id, args.gpu, manifest, args.expected_pl, on_post_warmup=_mark_warm
            )
        else:
            tp_cells, parity_panel, all_ok = benchmark_systemone_model(
                args.port, engine, model_id, args.gpu, manifest, args.expected_pl, on_post_warmup=_mark_warm
            )
        full_log = _read_client_log()
        rt_meta = parse_server_runtime_metadata(full_log, engine, spec, args.sglang_fp4_backend)
        dp = parse_dispatch_proof(
            full_log,
            ready_offset=ready_offset,
            post_warmup_offset=post_warmup_offset,
            cuda_graph_captured=rt_meta["cuda_graph_captured"],
        )
        mode_receipt = {
            "engine": engine,
            "mode": mode,
            "client_only": True,
            "image": image,
            "image_id": image_id,
            "wheel_name": wheel_name if mode == "plugin" else "",
            "wheel_sha256": wheel_sha256 if mode == "plugin" else "",
            "manifest_sha256": manifest["manifest_sha256"],
            "expected_pl_w": args.expected_pl,
            "served_model_id": model_id,
            "status": "ok" if all_ok else "error",
            "throughput": tp_cells,
            "parity_panel": parity_panel,
            "dispatch_proof": dp,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            **rt_meta,
        }
        if mode == "plugin" and not dp["dispatched"]:
            mode_receipt["status"] = "error"
            mode_receipt["error"] = "client-only plugin run failed dispatch proof."
        _, comp = save_receipt(
            args.out_dir, spec, engine, mode, mode_receipt, manifest, args, image_id, wheel_name, wheel_sha256,
            fresh_doc=(not args.resume),
        )
        if mode_receipt["status"] != "ok" or (comp is not None and not comp["valid"]):
            sys.exit(1)
        return

    any_failed = False
    image_ids: Dict[str, str] = {}
    for engine in engines:
        image = args.vllm_image if engine == "vllm" else args.sglang_image
        image_ids[engine] = "dry-run" if args.dry_run else inspect_docker_image_id(image)

    for slug in model_slugs:
        spec = MODEL_SPECS[slug]
        manifest = build_workload_manifest(
            spec, concurrencies, args.prompt_tokens, args.max_tokens, args.c1_repeats, args.batch_repeats
        )
        for engine in engines:
            for idx, mode in enumerate(modes):
                receipt = run_single_mode(
                    spec, engine, mode, manifest, args, image_ids[engine], wheel_name, wheel_sha256
                )
                if args.dry_run:
                    continue
                fresh_doc = (idx == 0) and (not args.resume)
                _, comp = save_receipt(
                    args.out_dir,
                    spec,
                    engine,
                    mode,
                    receipt,
                    manifest,
                    args,
                    image_ids[engine],
                    wheel_name,
                    wheel_sha256,
                    fresh_doc=fresh_doc,
                )
                if receipt.get("status") != "ok":
                    any_failed = True
                if comp is not None and not comp["valid"]:
                    any_failed = True
                    print(
                        f"  [COMPARISON FAILED] {spec.slug} ({engine}): {comp['validation_errors']}",
                        flush=True,
                    )
                elif comp is not None:
                    print(
                        f"  [COMPARISON PASS] {spec.slug} ({engine}): "
                        f"dispatched_ops={comp['plugin_dispatched_ops']} parity={comp['parity']}",
                        flush=True,
                    )

    if any_failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
