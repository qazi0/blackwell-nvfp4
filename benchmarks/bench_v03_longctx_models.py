#!/usr/bin/env python3
"""Long-Context Multi-Model Benchmark Runner For blackwell-nvfp4 v0.3.0.

Measures best-optimized serving setups across Stock SGLang, Stock vLLM V1, and
blackwell-nvfp4 v0.3.0 (zero overlays) on popular models at 4K, 64K, 124K/128K,
and 200K context with strict zero-cache, enforced power limit, and 3/3 NIAH
verification gates.

Usage:
    python3 benchmarks/bench_v03_longctx_models.py \
        --port 8000 --model qwen3.8-27b-nvfp4 --arm v03_sglang_mtp_nvfp4_kv \
        --contexts 4096,64000,126000 --niah-contexts 64000,126000 \
        --disable-thinking --out results.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Tuple

CODE_MODULE_BLOCK = (
    "class TelemetryAggregator:\n"
    "    def __init__(self, site_id: str, window_s: int = 300):\n"
    "        self.site_id = site_id\n"
    "        self.window_s = window_s\n"
    "        self.buckets = {}\n\n"
    "    def ingest(self, device_id: str, ts: float, value: float) -> dict:\n"
    "        key = (device_id, int(ts // self.window_s))\n"
    "        b = self.buckets.setdefault(key, [0, 0.0, value, value])\n"
    "        b[0] += 1\n"
    "        b[1] += value\n"
    "        if value < b[2]:\n"
    "            b[2] = value\n"
    "        if value > b[3]:\n"
    "            b[3] = value\n"
    "        return {'count': b[0], 'mean': b[1] / b[0], 'min': b[2], 'max': b[3]}\n\n"
)

DECODE_TASKS = [
    "Review this repository snapshot and write a complete, thread-safe Python module implementing a bounded ring buffer with flush-on-timeout, per-device locking, and unit tests. Do not stop early.",
    "Analyze this codebase and implement a complete lock-free sliding-window percentile estimator (P50/P95/P99) with snapshot isolation and comprehensive Python tests. Provide full code.",
    "Refactor this telemetry stack into a complete async batching exporter with structured OpenTelemetry JSON metrics, bounded backpressure queues, exponential backoff retries, and tests.",
]

EDIT_TARGET_CLASS = """\
class TelemetryRouter:
    \"\"\"Routes telemetry events across hash-sharded partitions.\"\"\"

    def __init__(self, num_partitions: int, max_batch: int = 256) -> None:
        self.num_partitions = num_partitions
        self.max_batch = max_batch
        self.queues: list[list[dict]] = [[] for _ in range(num_partitions)]
        self.dropped = 0
        self.sent = 0

    def route(self, key: str, payload: dict) -> int:
        idx = abs(hash(key)) % self.num_partitions
        q = self.queues[idx]
        if len(q) >= self.max_batch:
            q.pop(0)
            self.dropped += 1
        q.append(payload)
        return idx

    def pop_batch(self, partition_id: int, limit: int) -> list[dict]:
        q = self.queues[partition_id]
        batch = q[:limit]
        del q[:limit]
        self.sent += len(batch)
        return batch

    def utilization(self) -> float:
        total = sum(len(q) for q in self.queues)
        return total / (self.num_partitions * self.max_batch)
"""


def query_gpu_status(gpu_id: int, expected_w: float = 600.0) -> Dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                str(gpu_id),
                "--query-gpu=name,power.draw,power.limit,enforced.power.limit,memory.used,memory.total,clocks.sm,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        parts = [p.strip() for p in out.split(",")]
        enforced = float(parts[3])
        return {
            "gpu_name": parts[0],
            "power_draw_w": float(parts[1]),
            "power_limit_w": float(parts[2]),
            "enforced_power_limit_w": enforced,
            "pl_ok": abs(enforced - expected_w) <= 15.0,
            "mem_used_mib": float(parts[4]),
            "mem_total_mib": float(parts[5]),
            "sm_clock_mhz": float(parts[6]),
            "temp_c": float(parts[7]),
        }
    except Exception as exc:
        return {"error": str(exc), "pl_ok": None}


def fetch_server_info(port: int) -> Dict[str, Any]:
    info: Dict[str, Any] = {}
    for ep in ("/get_server_info", "/v1/models"):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}{ep}", timeout=10) as resp:
                obj = json.loads(resp.read().decode("utf-8", "replace"))
            info[ep.strip("/")] = obj
        except Exception:
            pass
    # Extract KV capacity summary if available from SGLang or vLLM Prometheus metrics.
    sinfo = info.get("get_server_info")
    if isinstance(sinfo, dict):
        info["kv_summary"] = {
            "kv_cache_dtype": sinfo.get("kv_cache_dtype"),
            "max_total_num_tokens": sinfo.get("max_total_num_tokens"),
            "context_length": sinfo.get("context_length"),
            "speculative_algorithm": sinfo.get("speculative_algorithm"),
            "attention_backend": sinfo.get("attention_backend"),
            "decode_attention_backend": sinfo.get("decode_attention_backend"),
        }
    else:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=10) as resp:
                mtext = resp.read().decode("utf-8", "replace")
            kv_blocks = None
            block_size = None
            for line in mtext.splitlines():
                if line.startswith("vllm:cache_config_info"):
                    m_b = re.search(r'num_gpu_blocks="(\d+)"', line)
                    m_s = re.search(r'block_size="(\d+)"', line)
                    if m_b:
                        kv_blocks = int(m_b.group(1))
                    if m_s:
                        block_size = int(m_s.group(1))
            if kv_blocks is not None and block_size is not None:
                info["kv_summary"] = {
                    "num_gpu_blocks": kv_blocks,
                    "block_size": block_size,
                    "max_total_num_tokens": kv_blocks * block_size,
                }
        except Exception:
            pass
    return info


def flush_prefix_cache(port: int) -> Dict[str, Any]:
    for ep in ("/flush_cache", "/reset_prefix_cache"):
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{port}{ep}", method="POST")
            with urllib.request.urlopen(req, timeout=10) as resp:
                body = resp.read().decode("utf-8", "replace")
                return {"ok": True, "endpoint": ep, "status": resp.status, "body": body[:120]}
        except Exception:
            continue
    return {"ok": False, "endpoint": None}


def build_decode_prompt(target_toks: int, task_idx: int, salt: str, toks_per_block: float = 232.0) -> str:
    n_blocks = max(1, int(max(1, target_toks - 256) / max(32.0, toks_per_block)))
    header = f"# LONGCTX_DECODE_SALT_{salt}_TARGET_{target_toks}\n"
    body = "".join(f"# module_shard_{i:05d}\n" + CODE_MODULE_BLOCK for i in range(n_blocks))
    task = DECODE_TASKS[task_idx % len(DECODE_TASKS)]
    return f"{header}{body}\nTask: {task}"


def build_niah_prompt(target_toks: int, salt: str, toks_per_line: float = 35.0) -> Tuple[str, List[str]]:
    filler_unit = (
        "Telemetry log record: partition router heartbeat nominal, queue depth balanced, "
        "checkpoint checksum validated across worker group alpha beta gamma delta.\n"
    )
    n_lines = max(80, int(max(200, target_toks - 320) / max(8.0, toks_per_line)))
    needles = [
        f"KESTREL-{salt[:4].upper()}",
        f"COBALT-{salt[4:8].upper()}",
        f"HELIOS-{salt[8:12].upper()}",
    ]
    positions = {
        int(n_lines * 0.17): f"VAULT_CODE_1 = {needles[0]} (verified production key)\n",
        int(n_lines * 0.52): f"VAULT_CODE_2 = {needles[1]} (verified production key)\n",
        int(n_lines * 0.89): f"VAULT_CODE_3 = {needles[2]} (verified production key)\n",
    }
    lines = [f"# NIAH_AUDIT_SALT_{salt}\n"]
    for i in range(n_lines):
        if i in positions:
            lines.append(positions[i])
        else:
            lines.append(f"[{i:06d}] " + filler_unit)
    prompt = (
        "".join(lines)
        + "\nInstruction: Extract and print the exact values of VAULT_CODE_1, VAULT_CODE_2, "
        "and VAULT_CODE_3 on one line, then write a concise 5-sentence summary of the log structure."
    )
    return prompt, needles


def build_edit_prompt(target_toks: int, salt: str, toks_per_block: float = 232.0) -> str:
    n_blocks = max(1, int(max(1000, target_toks - 900) / max(32.0, toks_per_block)))
    header = f"# LONGCTX_EDIT_SALT_{salt}_TARGET_{target_toks}\n"
    body = "".join(f"# distractor_mod_{i:05d}\n" + CODE_MODULE_BLOCK for i in range(n_blocks))
    return (
        f"{header}{body}\n"
        "# TARGET FILE: src/telemetry_router.py\n"
        f"{EDIT_TARGET_CLASS}\n"
        "Instruction: Output ONLY the complete updated `TelemetryRouter` class verbatim with two bug fixes:\n"
        "1) In `pop_batch`, if `limit <= 0`, return `[]` immediately without mutating `self.queues` or `self.sent`.\n"
        "2) In `utilization`, if `self.num_partitions <= 0 or self.max_batch <= 0`, return `0.0`.\n"
        "Keep every other line of `TelemetryRouter` completely unchanged."
    )


def calibrate_tokenizer(port: int, model_id: str, disable_thinking: bool) -> Tuple[float, float]:
    """Measure exact tokens/block and tokens/line for the active server tokenizer."""
    flush_prefix_cache(port)
    p_b1 = build_decode_prompt(2000, 0, "calb1", toks_per_block=200.0)  # 9 blocks
    r_b1 = stream_chat_completion(
        port=port, model_id=model_id, prompt=p_b1, max_tokens=2, temperature=0.0, disable_thinking=disable_thinking
    )
    p_b2 = build_decode_prompt(4000, 0, "calb2", toks_per_block=200.0)  # 19 blocks
    r_b2 = stream_chat_completion(
        port=port, model_id=model_id, prompt=p_b2, max_tokens=2, temperature=0.0, disable_thinking=disable_thinking
    )
    n1 = max(1, int((2000 - 180) / 200.0))
    n2 = max(1, int((4000 - 180) / 200.0))
    toks_per_block = max(120.0, (r_b2["prompt_tokens"] - r_b1["prompt_tokens"]) / max(1, n2 - n1))

    p_l1, _ = build_niah_prompt(3200, "call11111111", toks_per_line=30.0)
    r_l1 = stream_chat_completion(
        port=port, model_id=model_id, prompt=p_l1, max_tokens=2, temperature=0.0, disable_thinking=disable_thinking
    )
    p_l2, _ = build_niah_prompt(6200, "call22222222", toks_per_line=30.0)
    r_l2 = stream_chat_completion(
        port=port, model_id=model_id, prompt=p_l2, max_tokens=2, temperature=0.0, disable_thinking=disable_thinking
    )
    l1 = max(80, int((3200 - 220) / 30.0))
    l2 = max(80, int((6200 - 220) / 30.0))
    toks_per_line = max(15.0, (r_l2["prompt_tokens"] - r_l1["prompt_tokens"]) / max(1, l2 - l1))
    print(
        f"[calibrate] toks_per_block={toks_per_block:.2f} toks_per_line={toks_per_line:.2f}",
        flush=True,
    )
    return toks_per_block, toks_per_line


def stream_chat_completion(
    *,
    port: int,
    model_id: str,
    prompt: str,
    max_tokens: int,
    temperature: float = 0.0,
    disable_thinking: bool = False,
    timeout_s: float = 600.0,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}

    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    t0 = time.perf_counter()
    first_tok_t: Optional[float] = None
    content_parts: List[str] = []
    reasoning_parts: List[str] = []
    usage: Dict[str, Any] = {}
    finish_reason = "unknown"
    chunks = 0

    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", "replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                obj = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                c0 = choices[0]
                if c0.get("finish_reason"):
                    finish_reason = str(c0["finish_reason"])
                delta = c0.get("delta") or {}
                txt = delta.get("content") or ""
                rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if txt or rc:
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    chunks += 1
                    if txt:
                        content_parts.append(txt)
                    if rc:
                        reasoning_parts.append(rc)

    t1 = time.perf_counter()
    wall_s = t1 - t0
    ttft_s = (first_tok_t - t0) if first_tok_t is not None else wall_s
    decode_s = max(1e-6, t1 - (first_tok_t if first_tok_t is not None else t0))

    ptok = int(usage.get("prompt_tokens") or 0)
    ctok = int(usage.get("completion_tokens") or 0)
    pt_details = usage.get("prompt_tokens_details") or {}
    cached_reported = "cached_tokens" in pt_details and pt_details["cached_tokens"] is not None
    cached_tokens = int(pt_details["cached_tokens"]) if cached_reported else None

    # Consistent first-token-excluded decode throughput across every engine.
    decode_tps = (max(0, ctok - 1) / decode_s) if ctok > 1 else 0.0
    e2e_tps = (ctok / wall_s) if wall_s > 0 else 0.0
    prefill_tps = (ptok / ttft_s) if ttft_s > 0 else 0.0

    content = "".join(content_parts)
    reasoning = "".join(reasoning_parts)
    full_text = (reasoning + "\n<<<CONTENT>>>\n" + content) if reasoning else content

    return {
        "prompt_tokens": ptok,
        "cached_tokens": cached_tokens,
        "cached_tokens_reported": cached_reported,
        "completion_tokens": ctok,
        "chunks": chunks,
        "finish_reason": finish_reason,
        "eos_reached": finish_reason == "stop",
        "ttft_s": round(ttft_s, 4),
        "decode_s": round(decode_s, 4),
        "wall_s": round(wall_s, 4),
        "prefill_tps": round(prefill_tps, 1),
        "decode_tps": round(decode_tps, 2),
        "e2e_tps": round(e2e_tps, 2),
        "content_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
        "full_sha256": hashlib.sha256(full_text.encode("utf-8")).hexdigest(),
        "content_preview": content[:320],
        "_content_full": content,
        "_reasoning_full": reasoning,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Long-context multi-model benchmark runner for v0.3.0.")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--engine", default="sglang")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--expected-watts", type=float, default=600.0)
    ap.add_argument("--contexts", default="4096,64000,126000")
    ap.add_argument("--niah-contexts", default="64000,126000")
    ap.add_argument("--edit-contexts", default="")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--niah-max-tokens", type=int, default=256)
    ap.add_argument("--disable-thinking", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    def parse_int_list(s: str) -> List[int]:
        return [int(x.strip()) for x in s.split(",") if x.strip()]

    decode_ctxs = parse_int_list(args.contexts)
    niah_ctxs = parse_int_list(args.niah_contexts)
    edit_ctxs = parse_int_list(args.edit_contexts)

    gpu_before = query_gpu_status(args.gpu, args.expected_watts)
    if gpu_before.get("pl_ok") is False:
        raise RuntimeError(f"GPU {args.gpu} enforced power limit mismatch: {gpu_before}")

    server_info = fetch_server_info(args.port)

    # Short warmup (uncached) + exact tokenizer calibration so target_ctx never overflows max_model_len.
    flush_prefix_cache(args.port)
    _ = stream_chat_completion(
        port=args.port,
        model_id=args.model,
        prompt="Warmup ping: reply with OK.",
        max_tokens=16,
        temperature=0.0,
        disable_thinking=args.disable_thinking,
    )
    toks_per_block, toks_per_line = calibrate_tokenizer(args.port, args.model, args.disable_thinking)

    receipt: Dict[str, Any] = {
        "schema_version": "v0.3-longctx-models-1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": args.model,
        "arm": args.arm,
        "engine": args.engine,
        "disable_thinking": bool(args.disable_thinking),
        "gpu_before": gpu_before,
        "kv_summary": server_info.get("kv_summary", {}),
        "toks_per_block": round(toks_per_block, 2),
        "toks_per_line": round(toks_per_line, 2),
        "decode_cells": [],
        "niah_cells": [],
        "edit_cells": [],
    }

    # 1. Decode sweep (cold cache, full max_tokens output)
    for ctx in decode_ctxs:
        runs: List[Dict[str, Any]] = []
        n_rep = max(1, args.repeats if ctx <= 65536 else min(args.repeats, 2))
        for r_idx in range(n_rep):
            flush_info = flush_prefix_cache(args.port)
            salt = f"{args.arm[:8]}_{ctx}_r{r_idx}_{int(time.time() * 1000) % 1000000}"
            prompt = build_decode_prompt(ctx, r_idx, salt, toks_per_block=toks_per_block)
            res = stream_chat_completion(
                port=args.port,
                model_id=args.model,
                prompt=prompt,
                max_tokens=args.max_tokens,
                temperature=0.0,
                disable_thinking=args.disable_thinking,
            )
            res.pop("_content_full", None)
            res.pop("_reasoning_full", None)
            res["repeat"] = r_idx
            res["flush"] = flush_info
            if res["cached_tokens"] not in (None, 0):
                raise RuntimeError(f"Non-zero cached_tokens={res['cached_tokens']} on decode ctx={ctx}")
            runs.append(res)
            print(
                f"[{args.arm}] decode ctx={ctx} r={r_idx}: ptok={res['prompt_tokens']} "
                f"ctok={res['completion_tokens']} ttft={res['ttft_s']:.3f}s dec={res['decode_tps']:.2f} tok/s",
                flush=True,
            )
        tot_tok = sum(max(0, r["completion_tokens"] - 1) for r in runs)
        tot_s = sum(float(r["decode_s"]) for r in runs)
        cell = {
            "target_ctx": ctx,
            "repeats": len(runs),
            "median_prompt_tokens": int(statistics.median(r["prompt_tokens"] for r in runs)),
            "median_ttft_s": round(float(statistics.median(r["ttft_s"] for r in runs)), 4),
            "median_prefill_tps": round(float(statistics.median(r["prefill_tps"] for r in runs)), 1),
            "median_decode_tps": round(float(statistics.median(r["decode_tps"] for r in runs)), 2),
            "weighted_decode_tps": round(float(tot_tok / max(1e-6, tot_s)), 2),
            "max_cached_tokens": max((r["cached_tokens"] or 0) for r in runs),
            "runs": runs,
        }
        receipt["decode_cells"].append(cell)

    # 2. 3-Needle NIAH quality & speed gate
    for ctx in niah_ctxs:
        flush_info = flush_prefix_cache(args.port)
        salt = hashlib.sha256(f"{args.model}:{args.arm}:{ctx}:{time.time()}".encode()).hexdigest()[:12]
        prompt, needles = build_niah_prompt(ctx, salt, toks_per_line=toks_per_line)
        res = stream_chat_completion(
            port=args.port,
            model_id=args.model,
            prompt=prompt,
            max_tokens=args.niah_max_tokens,
            temperature=0.0,
            disable_thinking=args.disable_thinking,
        )
        combined = res.pop("_content_full", "") + "\n" + res.pop("_reasoning_full", "")
        found = {n: (n in combined) for n in needles}
        n_ok = sum(1 for v in found.values() if v)
        res["target_ctx"] = ctx
        res["flush"] = flush_info
        res["needles_expected"] = needles
        res["needles_found"] = found
        res["needles_score"] = f"{n_ok}/{len(needles)}"
        res["niah_passed"] = n_ok == len(needles)
        if res["cached_tokens"] not in (None, 0):
            raise RuntimeError(f"Non-zero cached_tokens={res['cached_tokens']} on NIAH ctx={ctx}")
        receipt["niah_cells"].append(res)
        print(
            f"[{args.arm}] NIAH ctx={ctx}: ptok={res['prompt_tokens']} ttft={res['ttft_s']:.3f}s "
            f"dec={res['decode_tps']:.2f} tok/s score={res['needles_score']}",
            flush=True,
        )

    # 3. Optional long-context verbatim codebase edit (tests AgSpec 256K suffix + NVFP4 KV)
    for ctx in edit_ctxs:
        flush_info = flush_prefix_cache(args.port)
        salt = f"edit_{ctx}_{int(time.time()) % 100000}"
        prompt = build_edit_prompt(ctx, salt, toks_per_block=toks_per_block)
        res = stream_chat_completion(
            port=args.port,
            model_id=args.model,
            prompt=prompt,
            max_tokens=1024,
            temperature=0.0,
            disable_thinking=args.disable_thinking,
        )
        content = res.pop("_content_full", "")
        res.pop("_reasoning_full", None)
        fix1_ok = "limit <= 0" in content and "return []" in content
        fix2_ok = ("num_partitions <= 0" in content or "max_batch <= 0" in content) and "0.0" in content
        res["target_ctx"] = ctx
        res["flush"] = flush_info
        res["fix1_ok"] = fix1_ok
        res["fix2_ok"] = fix2_ok
        res["edit_passed"] = bool(fix1_ok and fix2_ok and res["eos_reached"])
        receipt["edit_cells"].append(res)
        print(
            f"[{args.arm}] EDIT ctx={ctx}: ptok={res['prompt_tokens']} ttft={res['ttft_s']:.3f}s "
            f"dec={res['decode_tps']:.2f} tok/s pass={res['edit_passed']}",
            flush=True,
        )

    receipt["gpu_after"] = query_gpu_status(args.gpu, args.expected_watts)
    receipt["pl_ok"] = bool(
        receipt["gpu_before"].get("pl_ok") and receipt["gpu_after"].get("pl_ok")
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2)
    print(f"Saved receipt to {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
