#!/usr/bin/env python3
"""Universal head-to-head OpenAI-compatible benchmark harness for Muse-Glimmer-1.5
across SGLang, Meta muse-inference, vLLM, TensorRT-Edge-LLM, and llama.cpp on GPU 1.

Uses the exact same 6-prompt panel and workload cells as bench/harness.py so every
inference engine is compared on identical prompts, identical GPU 1 power limits,
server-reported usage token counts, and verified zero prefix caching.
"""

import argparse
import concurrent.futures
import json
import os
import re
import statistics
import subprocess
import threading
import time
import urllib.request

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
    "Analyze this telemetry module and write a lock-free sliding-window percentile estimator (P50/P95/P99) in Python with tests.",
    "Refactor this telemetry code to emit structured OpenTelemetry JSON metrics with backpressure dropping and retry queues.",
    "Find potential concurrency bugs and memory leaks in this module, then write a fixed version using asyncio.Queue and bounded LRU eviction.",
    "Implement a binary wire-protocol encoder/decoder with CRC32 framing and zero-copy memoryview parsing for these telemetry buckets.",
    "Write a deterministic discrete-event simulator in Python that replays 100k telemetry events through this aggregator and validates invariants.",
]


def detect_model(port: int, override: str) -> str:
    if override and override != "auto":
        return override
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=10) as resp:
            obj = json.loads(resp.read().decode("utf-8", "replace"))
            data = obj.get("data") or []
            if data and data[0].get("id"):
                return str(data[0]["id"])
    except Exception:
        pass
    return "eval-model"


def make_prompt(slot_id: int, target_toks: int, task_idx: int, unique_salt: str = "") -> str:
    n = max(1, target_toks // 198)
    salt = f"# FIXED_BENCH_S{slot_id}_T{task_idx}_P{target_toks}{unique_salt}\n"
    body = "".join(f"# block {i} slot {slot_id}\n" + CODE_BLOCK for i in range(n))
    task = PANEL_TASKS[task_idx % len(PANEL_TASKS)]
    return f"{salt}{task}\n\n{body}"


def flush_cache(port: int) -> None:
    for path in ("/flush_cache", "/reset_prefix_cache"):
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method="POST")
            with urllib.request.urlopen(req, timeout=5) as resp:
                resp.read()
            return
        except Exception:
            pass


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
            vals = [float(x.strip()) for x in out.split(",")]
            samples.append(tuple(vals))
        except Exception:
            pass
        stop_evt.wait(0.2)


def one_req(
    port: int,
    model_id: str,
    slot_id: int,
    target_toks: int,
    max_tokens: int,
    task_idx: int,
    temperature: float,
    unique_salt: str = "",
) -> dict:
    prompt = make_prompt(slot_id, target_toks, task_idx, unique_salt)
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first = None
    usage = None
    timings = None
    chunks = 0
    text_parts = []
    with urllib.request.urlopen(req, timeout=900) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except Exception:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            if obj.get("timings"):
                timings = obj["timings"]
            ch = obj.get("choices") or []
            if ch:
                delta = ch[0].get("delta") or {}
                piece = (
                    delta.get("content")
                    or delta.get("reasoning_content")
                    or delta.get("reasoning")
                    or ""
                )
                if piece:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks += 1
                    if len(text_parts) < 60:
                        text_parts.append(piece)
    t1 = time.perf_counter()
    if t_first is None:
        t_first = t1

    in_tok = int((usage or {}).get("prompt_tokens") or 0)
    out_tok = int((usage or {}).get("completion_tokens") or 0)
    if out_tok == 0 and timings:
        out_tok = int(timings.get("predicted_n") or 0)
    if in_tok == 0 and timings:
        in_tok = int(timings.get("prompt_n") or 0)
    if out_tok == 0:
        out_tok = chunks

    p_det = (usage or {}).get("prompt_tokens_details") or {}
    cached_tok = int(p_det.get("cached_tokens") or 0)
    if cached_tok == 0 and timings:
        cached_tok = int(timings.get("cache_n") or 0)

    ttft = t_first - t0
    gen_s = max(t1 - t_first, 1e-6)
    wall_s = max(t1 - t0, 1e-6)
    decode_tps = max(out_tok - 1, 1) / gen_s if out_tok > 1 else out_tok / wall_s
    e2e_tps = out_tok / wall_s
    sample_txt = "".join(text_parts)
    degenerate = out_tok < 32 or (len(sample_txt) > 80 and len(set(sample_txt[-80:])) < 8)
    return {
        "slot": slot_id,
        "task_idx": task_idx,
        "in_tok": in_tok,
        "cached_tok": cached_tok,
        "out_tok": out_tok,
        "chunks": chunks,
        "ttft_s": round(ttft, 4),
        "gen_s": round(gen_s, 4),
        "wall_s": round(wall_s, 4),
        "decode_tps": round(decode_tps, 2),
        "e2e_tps": round(e2e_tps, 2),
        "degenerate": degenerate,
        "server_timings": timings,
    }


def run_cell(
    port: int,
    model_id: str,
    gpu_idx: int,
    label: str,
    c: int,
    ptok: int,
    mt: int,
    repeats: int,
    temperature: float,
    expected_pl: float,
    salt_repeats: bool,
) -> dict:
    all_runs = []
    for rep in range(repeats):
        flush_cache(port)
        gpu_samples = []
        stop_evt = threading.Event()
        th = threading.Thread(target=sample_gpu, args=(gpu_idx, stop_evt, gpu_samples), daemon=True)
        th.start()
        t_wall0 = time.perf_counter()
        salt = f"_R{rep}_{time.time_ns() % 100000}" if salt_repeats else ""
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
                futs = [
                    ex.submit(one_req, port, model_id, s, ptok, mt, (rep + s) % len(PANEL_TASKS), temperature, salt)
                    for s in range(c)
                ]
                streams = [f.result() for f in futs]
            err = None
        except Exception as exc:
            streams = []
            err = str(exc)
        wall_s = time.perf_counter() - t_wall0
        stop_evt.set()
        th.join(timeout=2)

        pwrs = [x[0] for x in gpu_samples] or [0.0]
        pls = [x[1] for x in gpu_samples] or [0.0]
        mems = [x[2] for x in gpu_samples] or [0.0]
        clks = [x[4] for x in gpu_samples] or [0.0]

        if err or not streams:
            all_runs.append({"rep": rep, "error": err or "empty_streams"})
            continue

        med_tps = statistics.median([s["decode_tps"] for s in streams])
        med_ttft = statistics.median([s["ttft_s"] for s in streams])
        tot_out = sum(s["out_tok"] for s in streams)
        tot_in = sum(s["in_tok"] for s in streams)
        max_gen = max(s["gen_s"] for s in streams)
        agg_dec_tps = max(tot_out - c, 1) / max(max_gen, 1e-6) if c > 1 else streams[0]["decode_tps"]
        agg_e2e_tps = tot_out / max(wall_s, 1e-6)
        all_runs.append(
            {
                "rep": rep,
                "actual_prompt_toks": int(statistics.median([s["in_tok"] for s in streams])),
                "max_cached_toks": max(s["cached_tok"] for s in streams),
                "wall_s": round(wall_s, 4),
                "stream_med_tps": round(med_tps, 2),
                "agg_decode_tps": round(agg_dec_tps, 2),
                "agg_e2e_tps": round(agg_e2e_tps, 2),
                "ttft_med_s": round(med_ttft, 4),
                "prefill_tps": round(tot_in / max(med_ttft, 1e-6), 1),
                "pwr_med_w": round(statistics.median(pwrs), 1),
                "enforced_pl_w": round(statistics.median(pls), 1),
                "pl_ok": abs(statistics.median(pls) - expected_pl) <= 5.0,
                "sm_clk_med_mhz": round(statistics.median(clks), 1),
                "vram_peak_mib": round(max(mems), 1),
                "degenerate": any(s["degenerate"] for s in streams),
                "streams": streams,
            }
        )

    ok_runs = [r for r in all_runs if "error" not in r]
    if not ok_runs:
        cell = {"label": label, "c": c, "target_prompt_toks": ptok, "error": all_runs[0].get("error"), "runs": all_runs}
        print(f"[{label} c={c} p~{ptok}] ERROR: {cell['error']}", flush=True)
        return cell

    cell = {
        "label": label,
        "engine_model_id": model_id,
        "c": c,
        "target_prompt_toks": ptok,
        "actual_prompt_toks": int(statistics.median([r["actual_prompt_toks"] for r in ok_runs])),
        "max_tokens": mt,
        "repeats": len(ok_runs),
        "stream_med_tps": round(statistics.median([r["stream_med_tps"] for r in ok_runs]), 2),
        "stream_all_tps": [r["stream_med_tps"] for r in ok_runs],
        "agg_decode_tps": round(statistics.median([r["agg_decode_tps"] for r in ok_runs]), 2),
        "agg_e2e_tps": round(statistics.median([r["agg_e2e_tps"] for r in ok_runs]), 2),
        "ttft_med_s": round(statistics.median([r["ttft_med_s"] for r in ok_runs]), 4),
        "prefill_tps": round(statistics.median([r["prefill_tps"] for r in ok_runs]), 1),
        "max_cached_toks": max(r["max_cached_toks"] for r in ok_runs),
        "pwr_med_w": round(statistics.median([r["pwr_med_w"] for r in ok_runs]), 1),
        "enforced_pl_w": round(statistics.median([r["enforced_pl_w"] for r in ok_runs]), 1),
        "pl_ok": all(r["pl_ok"] for r in ok_runs),
        "sm_clk_med_mhz": round(statistics.median([r["sm_clk_med_mhz"] for r in ok_runs]), 1),
        "vram_peak_mib": round(max(r["vram_peak_mib"] for r in ok_runs), 1),
        "any_degenerate": any(r["degenerate"] for r in ok_runs),
        "runs": all_runs,
    }
    print(
        f"[{label} c={c} p~{cell['actual_prompt_toks']} out={mt} n={len(ok_runs)}] "
        f"stream_med={cell['stream_med_tps']} tok/s | agg_dec={cell['agg_decode_tps']} | "
        f"ttft={cell['ttft_med_s']}s | cached={cell['max_cached_toks']} | "
        f"pwr={cell['pwr_med_w']}W(pl={cell['enforced_pl_w']}) | clk={cell['sm_clk_med_mhz']}MHz | "
        f"vram={cell['vram_peak_mib']}MiB",
        flush=True,
    )
    return cell


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model", default="auto")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", required=True)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--expected-pl", type=float, default=300.0)
    ap.add_argument("--salt-repeats", action="store_true")
    ap.add_argument("--config-meta", default="{}")
    args = ap.parse_args()

    model_id = detect_model(args.port, args.model)
    print(f"[{args.label}] Detected model_id={model_id} on port {args.port}", flush=True)

    # Warmup 2 calls outside timing
    for w in range(2):
        one_req(args.port, model_id, 900 + w, 256, 64, w, args.temperature, f"_W{w}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    cases = json.loads(args.cases)
    results = []
    for entry in cases:
        c, ptok, mt = int(entry[0]), int(entry[1]), int(entry[2])
        reps = int(entry[3]) if len(entry) > 3 else (6 if c == 1 and ptok <= 4000 else 1)
        results.append(
            run_cell(
                args.port,
                model_id,
                args.gpu,
                args.label,
                c,
                ptok,
                mt,
                reps,
                args.temperature,
                args.expected_pl,
                args.salt_repeats,
            )
        )
        payload = {
            "label": args.label,
            "model_id": model_id,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "gpu": args.gpu,
            "port": args.port,
            "temperature": args.temperature,
            "expected_pl_w": args.expected_pl,
            "config_meta": json.loads(args.config_meta),
            "results": results,
        }
        with open(args.out, "w") as f:
            json.dump(payload, f, indent=2)
    print("SAVED", args.out, flush=True)


if __name__ == "__main__":
    main()
