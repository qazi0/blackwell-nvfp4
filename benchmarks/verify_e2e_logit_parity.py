#!/usr/bin/env python3
"""End-to-end 52-layer full-model logit KL divergence & greedy token parity check.

Mode 'capture': queries a running server (stock ctl0 OR custom full_stack) on 12
diverse prompts (code, math, reasoning, JSON, multi-turn) via /v1/chat/completions
with logprobs=True, top_logprobs=20, max_tokens=64, temperature=0.0, both at c=1
(exercises Tier 4A + Tier 4C) and c=8 concurrent batch (exercises Tier 4B W4A8
including lm_head). Saves full token/top-20 logprob traces to JSON.

Mode 'compare': compares stock reference JSON vs candidate JSON and computes exact
position-aligned top-1 token agreement, greedy sequence prefix match, mean & P99
top-20 KL divergence, and mean top-1 logprob absolute difference.
"""

import argparse
import concurrent.futures
import json
import math
import statistics
import urllib.request

PROMPTS = [
    "Write a Python function to compute the longest increasing subsequence in O(n log n) time.",
    "Solve step by step: If 3x + 7y = 41 and 5x - 2y = 14, find exact rational values for x and y.",
    "Explain the difference between SM100 tcgen05 TMEM and SM120 warp-level mma.sync on Blackwell GPUs in 4 concise bullets.",
    "Return a strict JSON object with keys 'name', 'version', 'endpoints' (list of 3 REST paths), and 'auth' ('oauth2'). No markdown.",
    "Find the subtle bug in: def dedup(xs): seen = set(); return [x for x in xs if not (x in seen or seen.add(x))]. Wait, is there a bug? Explain.",
    "Write a C++20 constexpr function to count trailing zeros in a uint64_t without compiler intrinsics.",
    "Derive the closed-form sum of k * 2^k for k=1..n and check n=5.",
    "Summarize the Raft consensus leader election safety property in 3 precise sentences.",
    "Write a SQL query using a window function to compute a 7-day rolling average of daily revenue per customer.",
    "Convert the IPv4 address 192.168.10.42 to binary and hexadecimal.",
    "Write a bash one-liner using awk to sum column 3 of a CSV file grouped by column 1.",
    "What is the exact output of Python: a = [1, 2, 3]; b = a; a += [4]; print(a, b) vs a = a + [5]?",
]


def query_one(port: int, model: str, idx: int, prompt: str, max_tokens: int) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "logprobs": True,
        "top_logprobs": 20,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        obj = json.loads(resp.read().decode("utf-8", "replace"))
    ch = obj["choices"][0]
    msg = ch["message"]
    lp_content = (ch.get("logprobs") or {}).get("content") or []
    trace = []
    for item in lp_content:
        tops = {t["token"]: float(t["logprob"]) for t in (item.get("top_logprobs") or [])}
        trace.append({"token": item["token"], "logprob": float(item["logprob"]), "top": tops})
    return {
        "idx": idx,
        "prompt": prompt,
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or "",
        "finish_reason": ch.get("finish_reason"),
        "trace": trace,
    }


def capture(port: int, model: str, max_tokens: int, out_path: str) -> None:
    c1_results = [query_one(port, model, i, p, max_tokens) for i, p in enumerate(PROMPTS)]
    # Also run 8 prompts concurrently (exercises M=128 Tier 4B W4A8 path in live server!)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(query_one, port, model, i, PROMPTS[i], max_tokens) for i in range(8)]
        c8_results = [f.result() for f in futs]
    with open(out_path, "w") as f:
        json.dump({"c1": c1_results, "c8": c8_results}, f, indent=2)
    print(f"CAPTURED {len(c1_results)} c=1 and {len(c8_results)} c=8 traces -> {out_path}", flush=True)


def kl_top(p_map: dict, q_map: dict) -> float:
    # Truncated KL(P || Q) over P's top-20 support with floor fallback for missing tail
    p_probs = {k: math.exp(v) for k, v in p_map.items()}
    z = sum(p_probs.values()) or 1.0
    q_floor = min(q_map.values()) - 2.0 if q_map else -20.0
    kl = 0.0
    for tok, lp in p_map.items():
        p = p_probs[tok] / z
        lq = q_map.get(tok, q_floor)
        # Re-normalize logp slightly against support sum
        kl += p * max(lp - lq, -10.0)
    return max(kl, 0.0)


def compare_bucket(name: str, ref_list: list, cand_list: list) -> dict:
    exact_full_match = 0
    first_tok_match = 0
    aligned_tok_total = 0
    aligned_tok_match = 0
    kl_vals = []
    lp_diffs = []
    first_diverge_pos = []

    for r, c in zip(ref_list, cand_list):
        rt, ct = r["trace"], c["trace"]
        if not rt or not ct:
            continue
        if [x["token"] for x in rt] == [x["token"] for x in ct]:
            exact_full_match += 1
        if rt[0]["token"] == ct[0]["token"]:
            first_tok_match += 1
        # Compare along identical prefix + first divergent position (exact teacher-forced states!)
        n = min(len(rt), len(ct))
        div = n
        for pos in range(n):
            kl_vals.append(kl_top(rt[pos]["top"], ct[pos]["top"]))
            lp_diffs.append(abs(rt[pos]["logprob"] - ct[pos]["logprob"]))
            aligned_tok_total += 1
            if rt[pos]["token"] == ct[pos]["token"]:
                aligned_tok_match += 1
            else:
                div = pos
                break
        first_diverge_pos.append(div)

    kl_sorted = sorted(kl_vals)
    p99_kl = kl_sorted[int(0.99 * (len(kl_sorted) - 1))] if kl_sorted else 0.0
    res = {
        "bucket": name,
        "prompts": len(ref_list),
        "exact_full_64tok_match": exact_full_match,
        "first_token_match": f"{first_tok_match}/{len(ref_list)}",
        "prefix_aligned_positions": aligned_tok_total,
        "prefix_top1_agreement": round(aligned_tok_match / max(aligned_tok_total, 1), 5),
        "mean_first_diverge_pos": round(statistics.mean(first_diverge_pos), 2) if first_diverge_pos else 0.0,
        "mean_kl_on_identical_prefix": round(statistics.mean(kl_vals), 6) if kl_vals else 0.0,
        "median_kl_on_identical_prefix": round(statistics.median(kl_vals), 6) if kl_vals else 0.0,
        "p99_kl_on_identical_prefix": round(p99_kl, 6),
        "mean_top1_logprob_abs_diff": round(statistics.mean(lp_diffs), 6) if lp_diffs else 0.0,
    }
    print(json.dumps(res, indent=2), flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("capture")
    p1.add_argument("--port", type=int, default=8000)
    p1.add_argument("--model", default="eval-model")
    p1.add_argument("--max-tokens", type=int, default=64)
    p1.add_argument("--out", required=True)

    p2 = sub.add_parser("compare")
    p2.add_argument("--ref", required=True)
    p2.add_argument("--cand", required=True)
    p2.add_argument("--out", required=True)

    args = ap.parse_args()
    if args.cmd == "capture":
        capture(args.port, args.model, args.max_tokens, args.out)
    else:
        ref = json.load(open(args.ref))
        cand = json.load(open(args.cand))
        summary = {
            "c1": compare_bucket("c1_t4a_t4c", ref["c1"], cand["c1"]),
            "c8": compare_bucket("c8_t4b_w4a8_lmhead", ref["c8"], cand["c8"]),
        }
        with open(args.out, "w") as f:
            json.dump(summary, f, indent=2)
        print("SAVED", args.out, flush=True)


if __name__ == "__main__":
    main()
