#!/usr/bin/env python3
"""Zero-Quality-Regression Gate for Muse-Glimmer-1.5 SGLang server on GPU 1.

Checks:
  1. /v1/responses tool-calling verification (read_file JSON args, zero leaked <atem:function_calls>)
  2. Live Python execution correctness (fast-doubling Fibonacci + thread-safe bounded ring buffer)
  3. Long-context needle-in-a-haystack retrieval (3 random codes at 20%, 55%, 92% depth in 128K context)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request


def post_json(url: str, payload: dict, timeout: int = 300) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def resolve_model_name(port: int, model: str | None) -> str:
    if model:
        return model
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = data.get("data") or []
        if models and models[0].get("id"):
            return str(models[0]["id"])
    except Exception:
        pass
    return "eval-model"


def gate_tool_calling(port: int, model: str = "eval-model") -> dict:
    """Verify /v1/responses structured tool calling with zero leaked <atem:function_calls>."""
    payload = {
        "model": model,
        "input": "Please inspect `/etc/hostname` using the read_file tool.",
        "tools": [
            {
                "type": "function",
                "name": "read_file",
                "description": "Read a UTF-8 file from disk.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Absolute path to read"}
                    },
                    "required": ["path"],
                },
            }
        ],
        "tool_choice": "auto",
        "temperature": 0.0,
        "max_output_tokens": 512,
    }
    resp = post_json(f"http://127.0.0.1:{port}/v1/responses", payload)
    outputs = resp.get("output") or []
    func_calls = [o for o in outputs if o.get("type") == "function_call"]
    texts = []
    for o in outputs:
        if o.get("type") == "message":
            for c in o.get("content") or []:
                if c.get("text"):
                    texts.append(c["text"])
        elif o.get("type") == "reasoning":
            for c in o.get("summary") or []:
                if c.get("text"):
                    texts.append(c["text"])
    joined_text = "\n".join(texts)
    leaked = "<atem:function_calls>" in joined_text or "</atem:function_calls>" in joined_text

    ok_call = False
    parsed_args = None
    for fc in func_calls:
        if fc.get("name") == "read_file":
            try:
                parsed_args = json.loads(fc.get("arguments", "{}"))
                if parsed_args.get("path") == "/etc/hostname":
                    ok_call = True
            except Exception:
                pass
    return {
        "name": "tool_calling_v1_responses",
        "passed": bool(ok_call and not leaked),
        "func_calls": len(func_calls),
        "parsed_args": parsed_args,
        "leaked_atem": leaked,
    }


def extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL)
    if blocks:
        return max(blocks, key=len)
    return text


def gate_python_exec(port: int, model: str = "eval-model") -> dict:
    """Verify live Python execution correctness on fast-doubling Fibonacci + ring buffer."""
    checks = []

    # Task 1: Fast-doubling Fibonacci mod 10^9+7
    p1 = (
        "Write a single Python code block defining `fib_mod(n: int, mod: int = 10**9 + 7) -> int` "
        "using iterative fast doubling in O(log n) time. Handle n=0 -> 0, n=1 -> 1, and n up to 10**18."
    )
    r1 = post_json(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        {
            "model": model,
            "messages": [{"role": "user", "content": p1}],
            "max_tokens": 4096,
            "temperature": 0.0,
        },
    )
    content1 = r1["choices"][0]["message"].get("content") or ""
    finish1 = r1["choices"][0].get("finish_reason")
    code1 = extract_python_code(content1)
    test1 = (
        code1
        + "\n"
        + "assert fib_mod(0) == 0\n"
        + "assert fib_mod(1) == 1\n"
        + "assert fib_mod(10) == 55\n"
        + "assert fib_mod(50) == 12586269025 % (10**9 + 7)\n"
        + "assert fib_mod(1000000) == 918091266\n"
        + "assert fib_mod(10**18) == 209783453\n"
        + "print('FIB_OK')\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(test1)
        tf_path = tf.name
    try:
        proc = subprocess.run([sys.executable, "-I", "-B", tf_path], capture_output=True, text=True, timeout=15)
        ok1 = proc.returncode == 0 and "FIB_OK" in proc.stdout
        err1 = proc.stderr[-300:] if not ok1 else ""
    finally:
        os.unlink(tf_path)
    checks.append({"task": "fib_fast_doubling", "passed": ok1, "finish": finish1, "err": err1})

    # Task 2: Thread-safe bounded ring buffer
    p2 = (
        "Write a single Python code block defining class `BoundedRingBuffer(capacity: int)` with "
        "`push(item)` (overwrites oldest item when full), `pop() -> item` (raises IndexError if empty), "
        "`snapshot() -> list` (oldest to newest), and `len(buf)`. Make all methods thread-safe with `threading.Lock`."
    )
    r2 = post_json(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        {
            "model": model,
            "messages": [{"role": "user", "content": p2}],
            "max_tokens": 4096,
            "temperature": 0.0,
        },
    )
    content2 = r2["choices"][0]["message"].get("content") or ""
    finish2 = r2["choices"][0].get("finish_reason")
    code2 = extract_python_code(content2)
    test2 = (
        code2
        + "\nimport threading\n"
        + "b = BoundedRingBuffer(3)\n"
        + "assert len(b) == 0\n"
        + "for x in [1, 2, 3, 4, 5]: b.push(x)\n"
        + "assert len(b) == 3 and b.snapshot() == [3, 4, 5]\n"
        + "assert b.pop() == 3 and b.snapshot() == [4, 5]\n"
        + "b.pop(); b.pop()\n"
        + "try:\n    b.pop(); assert False\nexcept IndexError:\n    pass\n"
        + "print('RING_OK')\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(test2)
        tf_path = tf.name
    try:
        proc = subprocess.run([sys.executable, "-I", "-B", tf_path], capture_output=True, text=True, timeout=15)
        ok2 = proc.returncode == 0 and "RING_OK" in proc.stdout
        err2 = proc.stderr[-300:] if not ok2 else ""
    finally:
        os.unlink(tf_path)
    checks.append({"task": "bounded_ring_buffer", "passed": ok2, "finish": finish2, "err": err2})

    return {
        "name": "python_execution",
        "passed": all(c["passed"] for c in checks),
        "checks": checks,
    }


def _extract_final_answer_content(msg: dict) -> str:
    """Return final user-visible `content` ONLY (never `reasoning` / `reasoning_content`)."""
    raw_content = msg.get("content") or ""
    if not isinstance(raw_content, str):
        return ""
    cleaned = re.sub(r"<think>.*?</think>", "", raw_content, flags=re.DOTALL | re.IGNORECASE)
    m = re.search(r"to=self.*?assistant\s+to=user\s*", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if m:
        cleaned = cleaned[m.end() :]
    return cleaned


def evaluate_niah_response(
    resp: dict,
    needles: list,
    target_toks: int,
    elapsed: float,
) -> dict:
    """Verify NIAH needles appear in final `content` only (never counted from reasoning)."""
    msg = (resp.get("choices") or [{}])[0].get("message") or {}
    final_content = _extract_final_answer_content(msg)
    reasoning_text = (msg.get("reasoning_content") or "") + (msg.get("reasoning") or "")
    usage = resp.get("usage") or {}
    found = {code: (code in final_content) for _, code, _ in needles}
    found_in_reasoning = {code: (code in reasoning_text) for _, code, _ in needles}
    return {
        "name": f"niah_{target_toks // 1000}k",
        "passed": bool(final_content.strip()) and all(found.values()),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "content_chars": len(final_content),
        "reasoning_chars": len(reasoning_text),
        "wall_s": round(elapsed, 2),
        "found": found,
        "found_in_reasoning": found_in_reasoning,
    }


def gate_niah(port: int, target_toks: int = 128000, model: str = "eval-model") -> dict:
    """Long-context 3-needle retrieval check (128K-240K)."""
    filler = (
        "Log entry: subsystem telemetry nominal; packet queue depth stayed below threshold "
        "across worker nodes alpha, beta, gamma, and delta during scheduled batch aggregation.\n"
    )
    # ~34 tokens per numbered filler line on Muse-Glimmer BPE
    n_lines = max(200, target_toks // 34)
    needles = [
        (int(n_lines * 0.20), "NEEDLE_ALPHA_74921", "The secret authorization code for Vault Alpha is NEEDLE_ALPHA_74921."),
        (int(n_lines * 0.55), "NEEDLE_BETA_38164", "The secret authorization code for Vault Beta is NEEDLE_BETA_38164."),
        (int(n_lines * 0.92), "NEEDLE_GAMMA_90547", "The secret authorization code for Vault Gamma is NEEDLE_GAMMA_90547."),
    ]
    needle_map = {pos: text for pos, _, text in needles}
    lines = [f"# NIAH_SALT_{time.time_ns()}\n"]
    for i in range(n_lines):
        if i in needle_map:
            lines.append(needle_map[i] + "\n")
        else:
            lines.append(f"[{i:06d}] " + filler)
    doc = "".join(lines)
    prompt = (
        doc
        + "\nQuestion: List the exact secret authorization codes for Vault Alpha, Vault Beta, and Vault Gamma."
    )
    t0 = time.perf_counter()
    resp = post_json(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 512,
            "temperature": 0.0,
        },
        timeout=600,
    )
    elapsed = time.perf_counter() - t0
    return evaluate_niah_response(resp, needles, target_toks, elapsed)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model", default=None, help="Served model ID (auto-detected from /v1/models when omitted)")
    ap.add_argument("--niah-toks", type=int, default=128000)
    ap.add_argument("--skip-niah", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    model_name = resolve_model_name(args.port, args.model)
    gates = []
    gates.append(gate_tool_calling(args.port, model=model_name))
    print("GATE 1 (tool calling):", gates[-1], flush=True)
    gates.append(gate_python_exec(args.port, model=model_name))
    print("GATE 2 (python exec):", gates[-1], flush=True)
    if not args.skip_niah:
        gates.append(gate_niah(args.port, args.niah_toks, model=model_name))
        print("GATE 3 (NIAH):", gates[-1], flush=True)

    summary = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "all_passed": all(g["passed"] for g in gates),
        "gates": gates,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print("QUALITY GATE ALL_PASSED:", summary["all_passed"], flush=True)
    sys.exit(0 if summary["all_passed"] else 1)


if __name__ == "__main__":
    main()
