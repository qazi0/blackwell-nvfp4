#!/usr/bin/env python3
"""Frontier DFlash-2.5 Cascade, Wide-Block, Multi-Future & SM120a Persisting L2 Experiment Runner.

Subcommands:
  --exp l2
      Runs controlled RTX PRO 6000 Blackwell (SM120a) 80 MB Persisting L2 physics
      microbenchmarks (cudaLimitPersistingL2CacheSize + cudaStreamAttributeAccessPolicyWindow):
        1. Raw persisted L2 vs GDDR7 streaming bandwidth under 256 MB thrash
        2. T4A scratch (14.5 MB, 52x/round), SWA-2048 KV (78 MB), DFlash-2 DynamicGroupedConv
           hot subset (66.6 MB, 1x/2x/3x/round), CandidateSelector codebooks (64 MB)
        3. Honest streaming-L2 shrink tax on target W4A4/BF16 GEMM throughput at
           persisting_l2_mb in [0, 16, 32, 48, 64, 80]

  --exp live
      Benchmarks a live SGLang server on exact F_fresh_low (4 zero-overlap single-file Python
      prompts, reasoning_effort=low, max_tokens=2048, temp=0) and/or 233K context (c=1 240k,
      explicit reasoning_effort=low), checks non-empty SHA-256 greedy parity against a baseline
      receipt + AST + EOS + prompt echo, and parses isolated per-run cascade/ceiling/confidence/
      hidden-cosine telemetry from JSONL.

  --exp offline-ablation
      Analyzes a saved telemetry JSONL from baseline or cascade runs to compute exact
      ROC/AUC, precision/recall, and theoretical vs empirical net tok/s curves across
      confidence thresholds theta.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import re
import statistics
import sys
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# Exact F_fresh_low prompts matching benchmarks/bench_hybrid_spec.py
PANEL_F_PROMPTS: List[Tuple[str, str]] = [
    (
        "f1_spsc_deque",
        "Write a complete, self-contained Python module (~120 lines) in a single Python code block with:\n"
        "1. `SPSCRingBuffer`: fixed power-of-two capacity, index masking, `push`, `pop`, `push_batch`, `pop_batch`, and `len`.\n"
        "2. `WorkStealingDeque`: local `push_bottom` and `pop_bottom`, plus `steal_top` for remote workers.\n"
        "3. A concise `run_self_tests()` function asserting wrap-around, empty/full boundaries, and LIFO/FIFO steal order.\n"
        "Output ONLY the Python code block with zero surrounding prose.",
    ),
    (
        "f2_token_bucket_limiter",
        "Write a complete, self-contained Python module (~120 lines) in a single Python code block implementing:\n"
        "1. `TokenBucket`: configurable capacity, refill rate per second, injectable monotonic clock function, and `allow(cost=1.0) -> bool`.\n"
        "2. `TenantRateLimiter`: thread-safe per-tenant bucket registry with default limits, per-tenant overrides, and `snapshot_stats() -> dict`.\n"
        "3. A concise `run_self_tests()` function exercising burst exhaustion, fractional refill over synthetic time, and tenant isolation.\n"
        "Output ONLY the Python code block with zero surrounding prose.",
    ),
    (
        "f3_binary_frame_codec",
        "Write a complete, self-contained Python module (~120 lines) in a single Python code block implementing:\n"
        "1. `Frame` dataclass (`msg_type: int`, `payload: bytes`) with 2-byte magic `b'BV'`, 1-byte version, 1-byte type, 4-byte big-endian length, payload, and 4-byte `zlib.crc32`.\n"
        "2. `encode_frame(frame) -> bytes` and incremental `FrameDecoder` using `bytearray` and `memoryview` slicing with `feed(chunk) -> list[Frame]`.\n"
        "3. A concise `run_self_tests()` function verifying fragmented reads, back-to-back frames, and CRC corruption rejection.\n"
        "Output ONLY the Python code block with zero surrounding prose.",
    ),
    (
        "f4_lru_ttl_cache",
        "Write a complete, self-contained Python module (~120 lines) in a single Python code block implementing:\n"
        "1. `LRUTTLCache`: O(1) doubly-linked-list LRU cache with `max_entries`, per-key `ttl_s`, injectable clock, `get`, `put`, `delete`, and `purge_expired`.\n"
        "2. Internal counters for `hits`, `misses`, `evictions`, and `expirations` returned by `stats() -> dict`.\n"
        "3. A concise `run_self_tests()` function validating LRU promotion, capacity eviction, and TTL expiry under a fake clock.\n"
        "Output ONLY the Python code block with zero surrounding prose.",
    ),
]

_CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()


def extract_python_code(content_text: str) -> str:
    stripped = content_text.strip()
    if not stripped:
        return ""
    blocks = [m.group(1).strip() for m in _CODE_FENCE_RE.finditer(stripped) if m.group(1).strip()]
    if blocks:
        return max(blocks, key=len)
    if stripped.startswith("```"):
        first_nl = stripped.find("\n")
        if first_nl != -1:
            return stripped[first_nl + 1 :].strip()
    return stripped


def verify_code(prompt: str, content: str, reasoning: str, finish_reason: Optional[str], ctok: int, max_tokens: int) -> Dict[str, Any]:
    eos = (finish_reason == "stop") if finish_reason is not None else (ctok < max_tokens)
    echo = False
    clean_p = " ".join(prompt.split())
    if len(clean_p) >= 160:
        prefix = clean_p[:160]
        if reasoning and prefix in " ".join(reasoning.split()):
            echo = True
        if content and prefix in " ".join(content.split()):
            echo = True
    code = extract_python_code(content)
    ast_ok = False
    ast_err = None
    if code:
        try:
            ast.parse(code)
            ast_ok = True
        except SyntaxError as exc:
            ast_err = f"{exc.__class__.__name__}: {exc.msg} (line {exc.lineno})"
    else:
        ast_err = "empty_content"
    return {
        "eos_reached": eos,
        "ast_ok": ast_ok,
        "echo_detected": echo,
        "ast_lines": len(code.splitlines()) if code else 0,
        "ast_error": ast_err,
    }


def make_233k_prompt(target_tokens: int = 233000) -> str:
    """Deterministic ~233K-token synthetic codebase context matching shootout_harness.py."""
    block = (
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
    n = max(1, target_tokens // 198)
    salt = "# FRONTIER_233K_BENCH_SALT_0\n"
    task = (
        "Analyze this telemetry module and write a concise thread-safe bounded ring buffer "
        "class with push, pop, and unit assertions in Python."
    )
    body = "".join(f"# module block {i} slot 0\n" + block for i in range(n))
    return f"{salt}{task}\n\n{body}"


# ---------------------------------------------------------------------------
# Experiment 3: SM120a Hardware Persisting L2 Microbenchmark
# ---------------------------------------------------------------------------

def run_l2_physics_experiment(out_path: str) -> Dict[str, Any]:
    import torch

    # Import PersistingL2PinManager from sglang_overlays/python/muse_dflash_cascade.py
    repo_root = Path(__file__).resolve().parent.parent
    overlay_dir = str(repo_root / "sglang_overlays" / "python")
    if overlay_dir not in sys.path:
        sys.path.insert(0, overlay_dir)
    from muse_dflash_cascade import PersistingL2PinManager

    assert torch.cuda.is_available(), "CUDA GPU required for --exp l2"
    dev = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(dev)
    mgr = PersistingL2PinManager(dev)
    l2_info = mgr.info()

    print(
        f"[L2 Physics] GPU={props.name} sm={props.major}.{props.minor} SMs={props.multi_processor_count} "
        f"L2={l2_info['l2_size_bytes']/(1024**2):.1f}MB maxPersist={l2_info['max_persisting_bytes']/(1024**2):.1f}MB"
    )

    # Compile a tiny read-only streaming kernel (4x uint4 vectorized loads) to measure true L2 vs GDDR7 BW
    from torch.utils.cpp_extension import load_inline

    bw_src = r"""
    #include <cuda_runtime.h>
    #include <c10/cuda/CUDAStream.h>
    #include <torch/extension.h>
    #include <stdint.h>

    __global__ void ro_stream_sum_kernel(
        const uint4* __restrict__ src,
        int64_t n_vec4,
        uint64_t* __restrict__ sink
    ) {
        int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
        uint64_t acc = 0;
        for (int64_t i = idx; i < n_vec4; i += stride) {
            uint4 v = __ldg(src + i);
            acc += v.x + v.y + v.z + v.w;
        }
        if (threadIdx.x == 0 && blockIdx.x == 0 && acc == 0xdeadbeefcafebabeULL) {
            sink[0] = acc;
        }
    }

    void ro_stream_read(torch::Tensor buf, torch::Tensor sink) {
        int64_t n_bytes = buf.numel() * buf.element_size();
        int64_t n_vec4 = n_bytes / 16;
        auto stream = c10::cuda::getCurrentCUDAStream().stream();
        int blocks = 752;  // 4 blocks/SM on 188-SM RTX PRO 6000
        ro_stream_sum_kernel<<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(buf.data_ptr()),
            n_vec4,
            reinterpret_cast<uint64_t*>(sink.data_ptr())
        );
    }

    PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
        m.def("ro_stream_read", &ro_stream_read, "Vectorized read-only streaming read");
    }
    """
    bw_cache = "/root/.cache/sglang/muse_l2_bw_ext_v1"
    os.makedirs(bw_cache, exist_ok=True)
    bw_ext = load_inline(
        name="muse_l2_bw_ext_v1",
        cpp_sources="",
        cuda_sources=bw_src,
        extra_cuda_cflags=["-O3"],
        build_directory=bw_cache,
        verbose=False,
    )

    sink = torch.zeros((1,), dtype=torch.int64, device=dev)
    # 256 MiB read-only streaming thruster (simulates 1+ layer of target W4A4 MLP evicting non-persisting L2)
    thrasher = torch.empty((256 * 1024 * 1024 // 4,), dtype=torch.int32, device=dev)
    thrasher.fill_(1)

    def bench_pinned_read(
        buf: torch.Tensor,
        *,
        persist_mb: int,
        pin_this_buf: bool,
        reads_per_round: int = 1,
        thrash_between_rounds: bool = True,
        iters: int = 30,
    ) -> Dict[str, float]:
        mgr.clear_stream()
        mgr.reset_lines()
        mgr.set_limit_bytes(persist_mb * 1024 * 1024)
        torch.cuda.synchronize()

        n_bytes = buf.numel() * buf.element_size()
        # Warmup
        for _ in range(5):
            if thrash_between_rounds:
                mgr.clear_stream()
                bw_ext.ro_stream_read(thrasher, sink)
            if pin_this_buf and persist_mb > 0:
                mgr.pin_tensor(buf, num_bytes=min(n_bytes, persist_mb * 1024 * 1024), hit_ratio=1.0)
            for _ in range(reads_per_round):
                bw_ext.ro_stream_read(buf, sink)
        torch.cuda.synchronize()

        times_us: List[float] = []
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        for _ in range(iters):
            if thrash_between_rounds:
                mgr.clear_stream()
                bw_ext.ro_stream_read(thrasher, sink)
            if pin_this_buf and persist_mb > 0:
                mgr.pin_tensor(buf, num_bytes=min(n_bytes, persist_mb * 1024 * 1024), hit_ratio=1.0)
            ev0.record()
            for _ in range(reads_per_round):
                bw_ext.ro_stream_read(buf, sink)
            ev1.record()
            ev1.synchronize()
            times_us.append(ev0.elapsed_time(ev1) * 1000.0)

        mgr.clear_stream()
        med_us = statistics.median(times_us)
        total_gb = (n_bytes * reads_per_round) / 1e9
        gbps = total_gb / (med_us * 1e-6)
        return {
            "buf_mb": round(n_bytes / (1024 * 1024), 2),
            "persist_mb": persist_mb,
            "pinned": pin_this_buf,
            "reads_per_round": reads_per_round,
            "median_us": round(med_us, 2),
            "mean_us": round(statistics.mean(times_us), 2),
            "effective_gbps": round(gbps, 1),
        }

    results: Dict[str, Any] = {
        "gpu": props.name,
        "sm": f"{props.major}.{props.minor}",
        "sms": props.multi_processor_count,
        "l2_info": l2_info,
        "methodology_note": (
            "Isolated microbenchmark without hardware L2 miss counters; multi-layer "
            "streaming GEMM tax is extrapolated from single 218 MB BF16 matmul sweeps."
        ),
        "workloads": {},
        "streaming_gemm_side_effect": [],
    }

    # Test 1: Pure L2 Pinning Bandwidth (16, 48, 66.6, 78 MB) under 256 MB Thrash
    workload_specs = [
        ("t4a_scratch_14p5mb_x52", int(14.5 * 1024 * 1024), 16, 52),
        ("draft_conv_hot_66p6mb_x1", int(66.6 * 1024 * 1024), 72, 1),
        ("draft_conv_hot_66p6mb_x2_cascade", int(66.6 * 1024 * 1024), 72, 2),
        ("draft_conv_hot_66p6mb_x3_cascade", int(66.6 * 1024 * 1024), 72, 3),
        ("swa_2048_kv_78mb_x1", int(78.0 * 1024 * 1024), 80, 1),
        ("selector_hot_64mb_x1", int(64.0 * 1024 * 1024), 68, 1),
    ]
    for name, nbytes, pin_mb, rpr in workload_specs:
        # Round to 16-byte multiple
        n_i32 = (nbytes // 16) * 4
        buf = torch.empty((n_i32,), dtype=torch.int32, device=dev)
        buf.fill_(7)
        unpinned = bench_pinned_read(buf, persist_mb=0, pin_this_buf=False, reads_per_round=rpr)
        pinned = bench_pinned_read(buf, persist_mb=pin_mb, pin_this_buf=True, reads_per_round=rpr)
        delta_us = round(unpinned["median_us"] - pinned["median_us"], 2)
        speedup = round(unpinned["median_us"] / max(pinned["median_us"], 1e-6), 3)
        results["workloads"][name] = {
            "unpinned": unpinned,
            "pinned": pinned,
            "saved_us_per_round": delta_us,
            "speedup": speedup,
        }
        print(
            f"  [{name}] unpinned={unpinned['median_us']:.1f}us ({unpinned['effective_gbps']:.0f} GB/s) -> "
            f"pinned({pin_mb}MB)={pinned['median_us']:.1f}us ({pinned['effective_gbps']:.0f} GB/s) "
            f"delta={delta_us:+.1f}us ({speedup:.2f}x)"
        )
        del buf
        torch.cuda.empty_cache()

    # Test 2: Real DFlash-2 DynamicGroupedConv BF16 GEMM (kernel_projection [1664, 6656] = 22.15 MB x 3 layers = 66.45 MB)
    # Measure 1x (stock), 2x (Cascade 2-block), and 3x (Cascade 3-block) with 256 MB thrash before each round!
    conv_w = torch.randn((3 * 1664, 6656), dtype=torch.bfloat16, device=dev)  # 66.45 MB contiguous!
    conv_x = torch.randn((16, 6656), dtype=torch.bfloat16, device=dev)
    conv_results = {}
    for passes in (1, 2, 3):
        rec_pair = {}
        for label, pmb, do_pin in (("unpinned", 0, False), ("pinned_72mb", 72, True)):
            mgr.clear_stream()
            mgr.reset_lines()
            mgr.set_limit_bytes(pmb * 1024 * 1024)
            torch.cuda.synchronize()
            for _ in range(5):
                mgr.clear_stream()
                bw_ext.ro_stream_read(thrasher, sink)
                if do_pin:
                    mgr.pin_tensor(conv_w, num_bytes=conv_w.numel() * 2, hit_ratio=1.0)
                for _ in range(passes):
                    _ = torch.matmul(conv_x, conv_w.T)
            torch.cuda.synchronize()
            ts = []
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            for _ in range(30):
                mgr.clear_stream()
                bw_ext.ro_stream_read(thrasher, sink)
                if do_pin:
                    mgr.pin_tensor(conv_w, num_bytes=conv_w.numel() * 2, hit_ratio=1.0)
                ev0.record()
                for _ in range(passes):
                    _ = torch.matmul(conv_x, conv_w.T)
                ev1.record()
                ev1.synchronize()
                ts.append(ev0.elapsed_time(ev1) * 1000.0)
            mgr.clear_stream()
            med = statistics.median(ts)
            rec_pair[label] = {
                "median_us": round(med, 2),
                "effective_gbps": round((conv_w.numel() * 2 * passes / 1e9) / (med * 1e-6), 1),
            }
        saved = round(rec_pair["unpinned"]["median_us"] - rec_pair["pinned_72mb"]["median_us"], 2)
        rec_pair["saved_us"] = saved
        rec_pair["speedup"] = round(rec_pair["unpinned"]["median_us"] / max(rec_pair["pinned_72mb"]["median_us"], 1e-6), 3)
        conv_results[f"passes_{passes}"] = rec_pair
        print(
            f"  [real_bf16_conv_gemm_3L_66.5MB passes={passes}] unpinned={rec_pair['unpinned']['median_us']:.1f}us "
            f"-> pinned={rec_pair['pinned_72mb']['median_us']:.1f}us saved={saved:+.1f}us ({rec_pair['speedup']:.2f}x)"
        )
    results["real_conv_gemm_66p5mb"] = conv_results
    del conv_w, conv_x

    # Test 3: Honest Side-Effect Check: Does carving out 16/48/80 MB persisting L2 slow down streaming target GEMMs?
    # Simulate Muse-Glimmer-1.5 streaming weight matrix [16384, 6656] BF16 (218 MB, matching 224 MB/layer W4A4 FFN size)
    big_w = torch.randn((16384, 6656), dtype=torch.bfloat16, device=dev)
    pin_dummy = torch.empty((80 * 1024 * 1024 // 4,), dtype=torch.int32, device=dev)
    pin_dummy.fill_(3)
    for m_val in (16, 32, 64):
        x_m = torch.randn((m_val, 6656), dtype=torch.bfloat16, device=dev)
        row = {"M": m_val, "sweep": {}}
        for pmb in (0, 16, 48, 80):
            mgr.clear_stream()
            mgr.reset_lines()
            mgr.set_limit_bytes(pmb * 1024 * 1024)
            if pmb > 0:
                mgr.pin_tensor(pin_dummy, num_bytes=pmb * 1024 * 1024, hit_ratio=1.0)
                bw_ext.ro_stream_read(pin_dummy[: (pmb * 1024 * 1024) // 4], sink)
                mgr.clear_stream()  # Subsequent streaming weights run with Normal/Streaming policy while pmb stays pinned
            torch.cuda.synchronize()
            for _ in range(5):
                bw_ext.ro_stream_read(thrasher, sink)
                _ = torch.matmul(x_m, big_w.T)
            torch.cuda.synchronize()
            ts = []
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            for _ in range(25):
                bw_ext.ro_stream_read(thrasher, sink)
                ev0.record()
                _ = torch.matmul(x_m, big_w.T)
                ev1.record()
                ev1.synchronize()
                ts.append(ev0.elapsed_time(ev1) * 1000.0)
            row["sweep"][f"persist_{pmb}mb"] = round(statistics.median(ts), 2)
        results["streaming_gemm_side_effect"].append(row)
        print(f"  [streaming_218MB_gemm_tax M={m_val}] {row['sweep']}")

    # Always restore persisting L2 limit to 0 cleanly!
    mgr.clear_stream()
    mgr.reset_lines()
    mgr.set_limit_bytes(0)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[L2 Physics] Saved receipt to {out_path}")
    return results


# ---------------------------------------------------------------------------
# Telemetry Analysis (Calibration ROC/AUC, Acceptance Curves, Hidden Cosines)
# ---------------------------------------------------------------------------

def analyze_telemetry(
    jsonl_path: str,
    expected_run_id: Optional[str] = None,
) -> Dict[str, Any]:
    if not jsonl_path or not os.path.isfile(jsonl_path):
        return {}
    raw_recs: List[Dict[str, Any]] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                raw_recs.append(json.loads(line))
    if not raw_recs:
        return {}

    if expected_run_id:
        foreign = [
            r.get("run_id")
            for r in raw_recs
            if r.get("run_id") is not None and r.get("run_id") != expected_run_id
        ]
        if foreign:
            raise RuntimeError(
                f"Telemetry isolation breach in {jsonl_path}: expected run_id={expected_run_id!r}, "
                f"found {len(foreign)} foreign records (sample={foreign[0]!r})"
            )
        tagged = [r for r in raw_recs if r.get("run_id") == expected_run_id]
        recs = tagged if tagged else raw_recs
    else:
        recs = raw_recs

    acc_lens = [int(r["accept_len"]) for r in recs]
    n = len(recs)
    b_size = int(recs[0].get("block_size", 16))
    hist: Dict[int, int] = {}
    for a in acc_lens:
        hist[a] = hist.get(a, 0) + 1

    hit_b1_ceil = sum(1 for a in acc_lens if a >= b_size)
    b2_steps = [r for r in recs if int(r.get("blocks_run", 1)) >= 2]
    b3_steps = [r for r in recs if int(r.get("blocks_run", 1)) >= 3]
    fork_steps = [r for r in recs if bool(r.get("fork_triggered", False))]

    # Conditional Block-2 acceptance given Block-1 accepted all b_size tokens
    b2_reached_b1 = [r for r in b2_steps if int(r["accept_len"]) >= b_size]
    b2_extra_given_b1 = [int(r["accept_len"]) - b_size for r in b2_reached_b1]
    b2_cond_curve: Dict[str, float] = {}
    if b2_reached_b1:
        for j in range(1, 16):
            frac = sum(1 for r in b2_reached_b1 if int(r["accept_len"]) >= b_size + j) / len(b2_reached_b1)
            b2_cond_curve[f"ge_{b_size + j}"] = round(frac, 4)

    # Single-shot wide-block survival curve P(accept >= pos)
    survival_curve: Dict[str, float] = {}
    max_a = max(acc_lens)
    for pos in (1, 4, 8, 12, 15, 16, 17, 20, 24, 28, 31, 32, 40, 46, 48, 60):
        if pos <= max(b_size, max_a) + 1:
            survival_curve[f"ge_{pos}"] = round(sum(1 for a in acc_lens if a >= pos) / n, 4)

    # Calibration of b1_cum_prob & b1_min_prob vs hit_b1_ceiling (exact ROC AUC)
    def compute_auc(scores_list: List[float], labels: List[int]) -> Optional[float]:
        pos = [s for s, y in zip(scores_list, labels) if y == 1]
        neg = [s for s, y in zip(scores_list, labels) if y == 0]
        if not pos or not neg:
            return None
        wins = 0.0
        for p in pos:
            for q in neg:
                if p > q:
                    wins += 1.0
                elif p == q:
                    wins += 0.5
        return round(wins / (len(pos) * len(neg)), 4)

    y_ceil = [1 if a >= b_size else 0 for a in acc_lens]
    cum_probs = [float(r.get("b1_cum_prob", 0.0)) for r in recs]
    min_probs = [float(r.get("b1_min_prob", 0.0)) for r in recs]
    geo_means = [float(r.get("b1_geo_mean", 0.0)) for r in recs]

    # Threshold operating points for b1_cum_prob
    gate_table = []
    for th in (0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.65, 0.80):
        trig = [i for i, p in enumerate(cum_probs) if p >= th]
        tp = sum(1 for i in trig if y_ceil[i] == 1)
        prec = tp / len(trig) if trig else 0.0
        rec_rate = tp / max(1, sum(y_ceil))
        gate_table.append({
            "theta": th,
            "trigger_frac": round(len(trig) / n, 4),
            "precision_hit_b1": round(prec, 4),
            "recall_hit_b1": round(rec_rate, 4),
        })

    # Stage timing means/medians
    def stat_key(key: str) -> Dict[str, float]:
        vals = [float(r[key]) for r in recs if r.get(key) is not None]
        if not vals:
            return {}
        return {
            "mean": round(statistics.mean(vals), 3),
            "median": round(statistics.median(vals), 3),
        }

    # Hidden cosine diagnostics
    hdiags = [r["hidden_diag"] for r in recs if "hidden_diag" in r]
    hdiag_summary: Dict[str, float] = {}
    if hdiags:
        for k in hdiags[0]:
            hdiag_summary[k] = round(statistics.mean(float(h[k]) for h in hdiags), 5)

    return {
        "num_steps": n,
        "block_size": b_size,
        "mean_accept_len": round(statistics.mean(acc_lens), 3),
        "median_accept_len": round(statistics.median(acc_lens), 3),
        "max_accept_len": max_a,
        "hit_b1_ceiling_count": hit_b1_ceil,
        "hit_b1_ceiling_frac": round(hit_b1_ceil / n, 4),
        "b2_triggered_count": len(b2_steps),
        "b2_triggered_frac": round(len(b2_steps) / n, 4),
        "b3_triggered_count": len(b3_steps),
        "fork_triggered_count": len(fork_steps),
        "fork_mean_accept_len": round(statistics.mean(int(r["accept_len"]) for r in fork_steps), 3) if fork_steps else None,
        "b2_reached_b1_count": len(b2_reached_b1),
        "b2_precision_reach_b1": round(len(b2_reached_b1) / max(1, len(b2_steps)), 4) if b2_steps else None,
        "b2_mean_extra_given_b1": round(statistics.mean(b2_extra_given_b1), 3) if b2_extra_given_b1 else None,
        "b2_median_extra_given_b1": round(statistics.median(b2_extra_given_b1), 3) if b2_extra_given_b1 else None,
        "b2_cond_curve": b2_cond_curve,
        "survival_curve": survival_curve,
        "accept_hist": {str(k): hist[k] for k in sorted(hist)},
        "calibration_auc": {
            "b1_cum_prob": compute_auc(cum_probs, y_ceil),
            "b1_min_prob": compute_auc(min_probs, y_ceil),
            "b1_geo_mean": compute_auc(geo_means, y_ceil),
        },
        "gate_operating_points": gate_table,
        "timings_ms": {
            "b1_ms": stat_key("b1_ms"),
            "b2_ms": stat_key("b2_ms"),
            "tree_ms": stat_key("tree_ms"),
            "ver_ms": stat_key("ver_ms"),
            "tail_ms": stat_key("tail_ms"),
            "gpu_tot_ms": stat_key("gpu_tot_ms"),
            "wall_ms": stat_key("wall_ms"),
        },
        "cg_hit_rates": {
            "b1": round(sum(1 for r in recs if r.get("cg_b1")) / n, 4),
            "b2": round(sum(1 for r in b2_steps if r.get("cg_b2")) / max(1, len(b2_steps)), 4) if b2_steps else None,
            "ver": round(sum(1 for r in recs if r.get("cg_ver")) / n, 4),
        },
        "hidden_diagnostics": hdiag_summary,
    }


# ---------------------------------------------------------------------------
# Live HTTP Benchmark Runner (F_fresh_low + 233K Context)
# ---------------------------------------------------------------------------

def stream_chat_completion(
    *,
    port: int,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float = 0.0,
    reasoning_effort: Optional[str] = "low",
) -> Dict[str, Any]:
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    payload: Dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if reasoning_effort is not None:
        payload["chat_template_kwargs"] = {"reasoning_effort": reasoning_effort}

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    t0 = time.perf_counter()
    t_first: Optional[float] = None
    content_parts: List[str] = []
    reasoning_parts: List[str] = []
    finish_reason: Optional[str] = None
    usage: Dict[str, Any] = {}
    chunks = 0

    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            obj = json.loads(body)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if not choices:
                continue
            c0 = choices[0]
            if c0.get("finish_reason") is not None:
                finish_reason = c0["finish_reason"]
            delta = c0.get("delta") or {}
            rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
            ct = delta.get("content") or ""
            if rc or ct:
                if t_first is None:
                    t_first = time.perf_counter()
                chunks += 1
                if rc:
                    reasoning_parts.append(rc)
                if ct:
                    content_parts.append(ct)

    t_end = time.perf_counter()
    total_s = t_end - t0
    ttft_s = (t_first - t0) if t_first is not None else total_s
    decode_s = max(t_end - (t_first if t_first is not None else t0), 1e-6)
    usage_present = ("completion_tokens" in usage) and (usage["completion_tokens"] is not None)
    if not usage_present:
        raise RuntimeError(
            f"Server on port {port} omitted usage.completion_tokens (chunks={chunks}); "
            "refusing to fabricate token count from SSE chunk count."
        )
    ctok = int(usage["completion_tokens"])
    ptok = int(usage.get("prompt_tokens") or 0)
    content = "".join(content_parts)
    reasoning = "".join(reasoning_parts)
    dec_tps = max(0, ctok - 1) / decode_s if ctok > 1 else ctok / decode_s
    e2e_tps = ctok / max(total_s, 1e-6)
    sha = hashlib.sha256((reasoning + "\n---\n" + content).encode("utf-8")).hexdigest()
    ver = verify_code(prompt, content, reasoning, finish_reason, ctok, max_tokens)
    return {
        "prompt_tokens": ptok,
        "completion_tokens": ctok,
        "usage_present": usage_present,
        "reasoning_effort": reasoning_effort,
        "ttft_s": round(ttft_s, 4),
        "decode_s": round(decode_s, 4),
        "total_s": round(total_s, 4),
        "decode_tps": round(dec_tps, 2),
        "e2e_tps": round(e2e_tps, 2),
        "finish_reason": finish_reason,
        "text_sha256": sha,
        "content_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
        "content_chars": len(content),
        "reasoning_chars": len(reasoning),
        **ver,
    }


def scrape_spec_metrics(port: int) -> Dict[str, float]:
    out: Dict[str, float] = {}
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=10) as r:
            text = r.read().decode("utf-8", errors="replace")
        for line in text.splitlines():
            if line.startswith("#") or not line.strip():
                continue
            for key in ("sglang:spec_accept_length", "sglang:spec_accept_rate", "sglang:num_generation_tokens_total"):
                if line.startswith(key):
                    parts = line.split()
                    if len(parts) >= 2:
                        out[key] = float(parts[-1])
    except Exception:
        pass
    return out


def _evaluate_greedy_parity(
    res: Dict[str, Any],
    baseline: Dict[str, Any],
) -> Tuple[bool, Optional[str]]:
    """Compare content SHA-256 against a baseline receipt; empty content or prompt echo NEVER passes."""
    cand_sha = res.get("content_sha256") or ""
    base_sha = baseline.get("content_sha256") or ""
    cand_chars = int(res.get("content_chars") or 0)
    base_chars = int(baseline.get("content_chars") or 0)

    if cand_chars <= 0 or not cand_sha or cand_sha == _EMPTY_SHA256:
        return False, "candidate_empty_content"
    if base_chars <= 0 or not base_sha or base_sha == _EMPTY_SHA256:
        return False, "baseline_empty_content"
    if res.get("echo_detected"):
        return False, "candidate_echo_detected"
    if baseline.get("echo_detected"):
        return False, "baseline_echo_detected"
    if cand_sha != base_sha:
        return False, "content_sha256_mismatch"
    return True, None


def _clear_telemetry_strict(path: str, phase: str) -> None:
    """Truncate a shared telemetry JSONL file or fail hard (never silently ignore stale records)."""
    if not path or not os.path.exists(path):
        return
    try:
        st_size = os.path.getsize(path)
    except OSError as exc:
        raise RuntimeError(
            f"Telemetry isolation error ({phase}): cannot stat {path}: {exc}"
        ) from exc
    if st_size == 0:
        return
    try:
        os.truncate(path, 0)
    except OSError as exc:
        raise RuntimeError(
            f"Telemetry isolation error ({phase}): failed to truncate non-empty telemetry file "
            f"{path} ({st_size} bytes): {exc}. Pass --cfg-file for unique per-run telemetry paths "
            "or clear/chmod the file before running."
        ) from exc


def _configure_panel_telemetry(
    *,
    base_telemetry_path: str,
    cfg_file: str,
    run_id: str,
    panel_tag: str,
) -> Tuple[str, str]:
    """Bind a unique telemetry path + run_id via cfg_file when available, else strictly clear shared path."""
    panel_run_id = f"{run_id}_{panel_tag}"
    if not base_telemetry_path:
        return "", panel_run_id
    if cfg_file:
        stem, ext = os.path.splitext(base_telemetry_path)
        ext = ext or ".jsonl"
        panel_path = f"{stem}.{panel_run_id}{ext}"
        if os.path.exists(panel_path):
            raise RuntimeError(f"Unique telemetry path already exists: {panel_path}")
        cfg_data: Dict[str, Any] = {}
        if os.path.isfile(cfg_file):
            with open(cfg_file, "r", encoding="utf-8") as f:
                cfg_data = json.load(f)
        cfg_data["telemetry_path"] = panel_path
        cfg_data["telemetry_run_id"] = panel_run_id
        tmp_cfg = f"{cfg_file}.{os.getpid()}.tmp"
        with open(tmp_cfg, "w", encoding="utf-8") as f:
            json.dump(cfg_data, f, indent=2)
        os.replace(tmp_cfg, cfg_file)
        return panel_path, panel_run_id

    _clear_telemetry_strict(base_telemetry_path, f"before_{panel_tag}")
    return base_telemetry_path, panel_run_id


def run_live_experiment(args: argparse.Namespace) -> Dict[str, Any]:
    run_id = f"{re.sub(r'[^A-Za-z0-9_.-]+', '_', args.label)}_{int(time.time() * 1000)}_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    baseline_entries: Dict[str, Dict[str, Any]] = {}
    if args.baseline_json and os.path.isfile(args.baseline_json):
        with open(args.baseline_json, "r", encoding="utf-8") as f:
            bd = json.load(f)
        for r in bd.get("f_fresh_low", {}).get("runs", []):
            baseline_entries[r["name"]] = r
        if "context_233k" in bd and bd["context_233k"]:
            baseline_entries["context_233k"] = bd["context_233k"]

    # Isolate telemetry before warmup (never silently ignore truncation failures)
    if args.telemetry_path:
        if args.cfg_file:
            _configure_panel_telemetry(
                base_telemetry_path=args.telemetry_path,
                cfg_file=args.cfg_file,
                run_id=run_id,
                panel_tag="warmup",
            )
        else:
            _clear_telemetry_strict(args.telemetry_path, "pre_warmup")

    # Short warmup (not counted in panel telemetry)
    if not args.no_warmup:
        _ = stream_chat_completion(
            port=args.port,
            model=args.model,
            prompt="Write a 5-line Python function `add(a, b)`.",
            max_tokens=64,
            temperature=0.0,
            reasoning_effort="low",
        )
        if args.telemetry_path and not args.cfg_file:
            time.sleep(0.2)
            _clear_telemetry_strict(args.telemetry_path, "post_warmup")

    out: Dict[str, Any] = {
        "label": args.label,
        "run_id": run_id,
        "port": args.port,
        "model": args.model,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    if "F" in args.panels:
        f_tel_path, f_run_id = _configure_panel_telemetry(
            base_telemetry_path=args.telemetry_path,
            cfg_file=args.cfg_file,
            run_id=run_id,
            panel_tag="F_fresh_low",
        )
        m_before = scrape_spec_metrics(args.port)
        runs: List[Dict[str, Any]] = []
        for name, prompt in PANEL_F_PROMPTS:
            res = stream_chat_completion(
                port=args.port,
                model=args.model,
                prompt=prompt,
                max_tokens=2048,
                temperature=0.0,
                reasoning_effort="low",
            )
            res["name"] = name
            if name in baseline_entries:
                parity_ok, parity_reason = _evaluate_greedy_parity(res, baseline_entries[name])
                res["greedy_parity_vs_baseline"] = parity_ok
                if parity_reason is not None:
                    res["greedy_parity_invalid_reason"] = parity_reason
            runs.append(res)
            print(
                f"  [{args.label}] {name}: dec={res['decode_tps']:.1f} tok/s "
                f"(ctok={res['completion_tokens']}, eos={res['eos_reached']}, "
                f"ast={res['ast_ok']}, echo={res['echo_detected']}, "
                f"parity={res.get('greedy_parity_vs_baseline', 'ref')})"
            )
        m_after = scrape_spec_metrics(args.port)
        dec_list = [r["decode_tps"] for r in runs]
        tot_ctok = sum(r["completion_tokens"] for r in runs)
        tot_dec_s = sum(r["decode_s"] for r in runs)
        out["f_fresh_low"] = {
            "mean_decode_tps": round(statistics.mean(dec_list), 2),
            "median_decode_tps": round(statistics.median(dec_list), 2),
            "weighted_decode_tps": round(tot_ctok / max(tot_dec_s, 1e-6), 2),
            "eos_pass": sum(1 for r in runs if r["eos_reached"]),
            "ast_pass": sum(1 for r in runs if r["ast_ok"]),
            "echo_count": sum(1 for r in runs if r["echo_detected"]),
            "greedy_parity_pass": sum(1 for r in runs if r.get("greedy_parity_vs_baseline") is True),
            "total_runs": len(runs),
            "metrics_before": m_before,
            "metrics_after": m_after,
            "runs": runs,
        }
        print(
            f"==> [{args.label}] F_fresh_low: mean={out['f_fresh_low']['mean_decode_tps']:.2f} tok/s, "
            f"med={out['f_fresh_low']['median_decode_tps']:.2f} tok/s, "
            f"weighted={out['f_fresh_low']['weighted_decode_tps']:.2f} tok/s, "
            f"eos={out['f_fresh_low']['eos_pass']}/4, ast={out['f_fresh_low']['ast_pass']}/4"
        )
        if f_tel_path:
            time.sleep(0.2)
            out["f_fresh_low_telemetry_path"] = f_tel_path
            out["f_fresh_low_telemetry"] = analyze_telemetry(
                f_tel_path, expected_run_id=f_run_id if args.cfg_file else None
            )
            if not args.cfg_file:
                _clear_telemetry_strict(f_tel_path, "post_F_fresh_low")

    if "233K" in args.panels:
        c_tel_path, c_run_id = _configure_panel_telemetry(
            base_telemetry_path=args.telemetry_path,
            cfg_file=args.cfg_file,
            run_id=run_id,
            panel_tag="context_233k",
        )
        prompt_233k = make_233k_prompt(233000)
        res_233k = stream_chat_completion(
            port=args.port,
            model=args.model,
            prompt=prompt_233k,
            max_tokens=args.max_tokens_233k,
            temperature=0.0,
            reasoning_effort=args.reasoning_effort_233k,
        )
        res_233k["clean_generation"] = bool(
            res_233k["content_chars"] > 0 and not res_233k["echo_detected"]
        )
        if "context_233k" in baseline_entries:
            parity_ok, parity_reason = _evaluate_greedy_parity(
                res_233k, baseline_entries["context_233k"]
            )
            res_233k["greedy_parity_vs_baseline"] = parity_ok
            if parity_reason is not None:
                res_233k["greedy_parity_invalid_reason"] = parity_reason
        out["context_233k"] = res_233k
        print(
            f"==> [{args.label}] 233K (in={res_233k['prompt_tokens']}, out={res_233k['completion_tokens']}, "
            f"effort={res_233k['reasoning_effort']}): dec={res_233k['decode_tps']:.2f} tok/s, "
            f"ttft={res_233k['ttft_s']:.2f}s, content_chars={res_233k['content_chars']}, "
            f"eos={res_233k['eos_reached']}, ast={res_233k['ast_ok']}, "
            f"echo={res_233k['echo_detected']}, clean={res_233k['clean_generation']}, "
            f"parity={res_233k.get('greedy_parity_vs_baseline', 'ref')}"
        )
        if c_tel_path:
            time.sleep(0.2)
            out["context_233k_telemetry_path"] = c_tel_path
            out["context_233k_telemetry"] = analyze_telemetry(
                c_tel_path, expected_run_id=c_run_id if args.cfg_file else None
            )

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"[Live Exp] Saved receipt to {args.out}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="DFlash-2.5 Frontier Experiment Runner")
    parser.add_argument(
        "--exp",
        choices=["l2", "live", "offline-ablation"],
        required=True,
        help="Experiment to run",
    )
    parser.add_argument("--label", default="frontier_exp", help="Experiment label")
    parser.add_argument("--port", type=int, default=30002, help="SGLang HTTP port")
    parser.add_argument("--model", default="muse-glimmer-1.5", help="Served model name")
    parser.add_argument("--panels", default="F", help="Comma-separated panels: F,233K")
    parser.add_argument("--telemetry-path", default="", help="Base path for cascade JSONL telemetry")
    parser.add_argument(
        "--cfg-file",
        default="",
        help="Optional MUSE_CASCADE_CFG_FILE JSON for unique per-run/per-panel telemetry paths",
    )
    parser.add_argument(
        "--reasoning-effort-233k",
        default="low",
        choices=["low", "medium", "high"],
        help="Explicit reasoning_effort passed on 233K requests (default: low; never None)",
    )
    parser.add_argument(
        "--max-tokens-233k",
        type=int,
        default=256,
        help="max_tokens for 233K panel (default: 256)",
    )
    parser.add_argument("--baseline-json", default="", help="Baseline JSON for greedy parity check")
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument("--out", default="", help="Output JSON receipt path")
    args = parser.parse_args()
    args.panels = [p.strip() for p in args.panels.split(",") if p.strip()]

    if args.exp == "l2":
        out_path = args.out or "benchmarks/results/exp_dflash_frontier_l2.json"
        run_l2_physics_experiment(out_path)
    elif args.exp == "live":
        run_live_experiment(args)
    elif args.exp == "offline-ablation":
        summary = analyze_telemetry(args.telemetry_path)
        print(json.dumps(summary, indent=2))
        if args.out:
            os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
