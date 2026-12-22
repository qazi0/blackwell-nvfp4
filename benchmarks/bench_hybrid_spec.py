#!/usr/bin/env python3
"""Head-to-head benchmark for Stage-0 Suffix Lookup + Stage-1 DFlash-2 Tree Verification.

Measures:
  - Panel A: Exact 6 fresh-coding prompts at ~4K prompt tokens (deterministic fixed prompt IDs)
  - Panel B: Realistic 4-prompt coding-agent edit/refactor/fresh panel
  - Panel L: Panel B with reasoning_effort=low (full-file edits reaching EOS + AST check)
  - Panel F: Clean zero-filler single-file New Code Generation with reasoning_effort=low (max_tokens=2048, EOS + AST check)
  - Optional Panel S: Non-greedy sampling sanity (temp=0.7)

Records full completion text by default for Panel L and Panel F (opt out with --no-save-text)
alongside automatic AST, EOS, and prompt-echo verification metadata so greedy parity and output
quality are directly auditable across engines.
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
import threading
import time
import urllib.error
import urllib.request
from typing import Any


# --- Exact Panel A (Fresh Coding @ 4K, identical to shootout_harness.py) ---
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

PANEL_A_TASKS = [
    "Review this Python module and implement a thread-safe bounded ring buffer with flush-on-timeout and unit tests.",
    "Analyze this telemetry module and write a lock-free sliding-window percentile estimator (P50/P95/P99) in Python with tests.",
    "Refactor this telemetry code to emit structured OpenTelemetry JSON metrics with backpressure dropping and retry queues.",
    "Find potential concurrency bugs and memory leaks in this module, then write a fixed version using asyncio.Queue and bounded LRU eviction.",
    "Implement a binary wire-protocol encoder/decoder with CRC32 framing and zero-copy memoryview parsing for these telemetry buckets.",
    "Write a deterministic discrete-event simulator in Python that replays 100k telemetry events through this aggregator and validates invariants.",
]


def make_panel_a_prompt(task_idx: int, target_toks: int = 4000, salt_suffix: str = "") -> str:
    n = max(1, target_toks // 198)
    salt = f"# FIXED_BENCH_S0_T{task_idx}_P{target_toks}{salt_suffix}\n"
    body = "".join(f"# block {i} slot 0\n" + CODE_BLOCK for i in range(n))
    task = PANEL_A_TASKS[task_idx % len(PANEL_A_TASKS)]
    return f"{salt}{task}\n\n{body}"


# --- Panel B: Realistic 4-Prompt Coding-Agent Edit / Refactor / Fresh Panel ---
MODULE_ROUTER = '''"""Asynchronous telemetry router with bounded queues, batching, and retry backoff."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Deque, Dict, Iterable, List, Optional, Tuple

logger = logging.getLogger("telemetry.router")


@dataclass(slots=True)
class TelemetryEvent:
    tenant_id: str
    device_id: str
    metric_name: str
    timestamp_ms: int
    value: float
    tags: Dict[str, str] = field(default_factory=dict)

    def routing_key(self) -> str:
        raw = f"{self.tenant_id}:{self.device_id}:{self.metric_name}"
        return hashlib.blake2b(raw.encode("utf-8"), digest_size=8).hexdigest()

    def to_wire_dict(self) -> Dict[str, object]:
        return {
            "tenant": self.tenant_id,
            "device": self.device_id,
            "metric": self.metric_name,
            "ts": self.timestamp_ms,
            "val": self.value,
            "tags": dict(self.tags),
        }


@dataclass(slots=True)
class SinkConfig:
    sink_id: str
    endpoint: str
    max_batch_size: int = 128
    flush_interval_ms: int = 250
    max_retries: int = 4
    base_backoff_ms: int = 50
    timeout_s: float = 5.0


class PartitionBuffer:
    """Maintains an ordered ring of events awaiting upstream delivery."""

    def __init__(self, partition_id: int, capacity: int = 4096) -> None:
        self.partition_id = partition_id
        self.capacity = capacity
        self._items: Deque[TelemetryEvent] = deque()
        self._dropped_count: int = 0
        self._enqueued_count: int = 0
        self._last_flush_ms: int = int(time.monotonic() * 1000)

    @property
    def depth(self) -> int:
        return len(self._items)

    @property
    def dropped_count(self) -> int:
        return self._dropped_count

    def push(self, event: TelemetryEvent) -> bool:
        if len(self._items) >= self.capacity:
            self._items.popleft()
            self._dropped_count += 1
        self._items.append(event)
        self._enqueued_count += 1
        return True

    def pop_batch(self, limit: int) -> List[TelemetryEvent]:
        count = min(limit, len(self._items))
        batch = [self._items.popleft() for _ in range(count)]
        if batch:
            self._last_flush_ms = int(time.monotonic() * 1000)
        return batch

    def ms_since_flush(self, now_ms: Optional[int] = None) -> int:
        current = int(time.monotonic() * 1000) if now_ms is None else now_ms
        return max(0, current - self._last_flush_ms)

    def utilization(self) -> float:
        return len(self._items) / self.capacity


class RetryPolicy:
    """Computes bounded exponential backoff delays for failed sink flushes."""

    def __init__(self, max_retries: int, base_backoff_ms: int, cap_ms: int = 10000) -> None:
        self.max_retries = max_retries
        self.base_backoff_ms = base_backoff_ms
        self.cap_ms = cap_ms

    def delay_s(self, attempt: int) -> float:
        raw_ms = self.base_backoff_ms * (2 ** attempt)
        clamped_ms = min(raw_ms, self.cap_ms)
        return clamped_ms / 1000.0

    def should_retry(self, attempt: int) -> bool:
        return attempt < self.max_retries


class TelemetryRouter:
    """Routes events across N hash-sharded partitions and dispatches batches to sinks."""

    def __init__(
        self,
        num_partitions: int,
        sink_config: SinkConfig,
        transport: Callable[[str, bytes, float], bool],
        partition_capacity: int = 4096,
    ) -> None:
        self.num_partitions = num_partitions
        self.sink_config = sink_config
        self.transport = transport
        self.partitions = [
            PartitionBuffer(partition_id=i, capacity=partition_capacity)
            for i in range(num_partitions)
        ]
        self.retry_policy = RetryPolicy(
            max_retries=sink_config.max_retries,
            base_backoff_ms=sink_config.base_backoff_ms,
        )
        self._lock = asyncio.Lock()
        self._sent_batches = 0
        self._failed_batches = 0
        self._sent_events = 0

    def select_partition(self, event: TelemetryEvent) -> PartitionBuffer:
        digest = int(event.routing_key(), 16)
        return self.partitions[digest % self.num_partitions]

    async def submit(self, events: Iterable[TelemetryEvent]) -> int:
        accepted = 0
        await self._lock.acquire()
        for ev in events:
            buf = self.select_partition(ev)
            if buf.push(ev):
                accepted += 1
        self._lock.release()
        return accepted

    def encode_payload(self, batch: List[TelemetryEvent]) -> bytes:
        envelope = {
            "sink": self.sink_config.sink_id,
            "count": len(batch),
            "events": [ev.to_wire_dict() for ev in batch],
        }
        return json.dumps(envelope, separators=(",", ":")).encode("utf-8")

    async def flush_partition(self, partition_id: int) -> Tuple[bool, int]:
        buf = self.partitions[partition_id]
        batch = buf.pop_batch(self.sink_config.max_batch_size)
        if not batch:
            return True, 0
        payload = self.encode_payload(batch)
        attempt = 0
        while True:
            ok = self.transport(
                self.sink_config.endpoint,
                payload,
                self.sink_config.timeout_s,
            )
            if ok:
                self._sent_batches += 1
                self._sent_events += len(batch)
                return True, len(batch)
            if not self.retry_policy.should_retry(attempt):
                self._failed_batches += 1
                logger.error(
                    "Dropping batch of %d events on partition %d after %d retries",
                    len(batch),
                    partition_id,
                    attempt,
                )
                return False, len(batch)
            await asyncio.sleep(self.retry_policy.delay_s(attempt))
            attempt += 1

    def stats(self) -> Dict[str, float]:
        total_depth = sum(p.depth for p in self.partitions)
        total_dropped = sum(p.dropped_count for p in self.partitions)
        avg_util = sum(p.utilization() for p in self.partitions) / len(self.partitions)
        return {
            "partitions": float(len(self.partitions)),
            "queued_events": float(total_depth),
            "dropped_events": float(total_dropped),
            "sent_batches": float(self._sent_batches),
            "failed_batches": float(self._failed_batches),
            "sent_events": float(self._sent_events),
            "avg_utilization": avg_util,
        }
'''

MODULE_UNTYPED = '''"""In-memory KV page table manager with prefix pinning and generation counters."""

import time


class PageEntry:
    def __init__(self, page_id, token_hash, ref_count=0, generation=0):
        self.page_id = page_id
        self.token_hash = token_hash
        self.ref_count = ref_count
        self.generation = generation
        self.last_access = time.monotonic()

    def touch(self):
        self.last_access = time.monotonic()

    def is_evictable(self):
        return self.ref_count == 0


class PrefixPageTable:
    def __init__(self, total_pages, page_size=16):
        self.total_pages = total_pages
        self.page_size = page_size
        self.free_list = list(range(total_pages - 1, -1, -1))
        self.pages = {}
        self.hash_to_page = {}
        self.generation = 0
        self.hits = 0
        self.misses = 0

    def num_free(self):
        return len(self.free_list)

    def lookup(self, token_hash):
        page_id = self.hash_to_page.get(token_hash)
        if page_id is None:
            self.misses += 1
            return None
        entry = self.pages[page_id]
        entry.touch()
        self.hits += 1
        return entry

    def pin(self, page_id):
        entry = self.pages[page_id]
        entry.ref_count += 1
        entry.touch()
        return entry.ref_count

    def unpin(self, page_id):
        entry = self.pages[page_id]
        if entry.ref_count <= 0:
            raise ValueError(f"Page {page_id} already has ref_count=0")
        entry.ref_count -= 1
        return entry.ref_count

    def evict_one(self):
        victim = None
        for entry in self.pages.values():
            if not entry.is_evictable():
                continue
            if victim is None or entry.last_access < victim.last_access:
                victim = entry
        if victim is None:
            return None
        del self.pages[victim.page_id]
        if victim.token_hash is not None:
            self.hash_to_page.pop(victim.token_hash, None)
        self.free_list.append(victim.page_id)
        return victim.page_id

    def allocate(self, token_hash=None):
        if token_hash is not None:
            existing = self.lookup(token_hash)
            if existing is not None:
                existing.ref_count += 1
                return existing.page_id
        if not self.free_list:
            evicted = self.evict_one()
            if evicted is None:
                raise MemoryError("No free or evictable KV pages remaining")
        page_id = self.free_list.pop()
        self.generation += 1
        entry = PageEntry(
            page_id=page_id,
            token_hash=token_hash,
            ref_count=1,
            generation=self.generation,
        )
        self.pages[page_id] = entry
        if token_hash is not None:
            self.hash_to_page[token_hash] = page_id
        return page_id

    def allocate_sequence(self, block_hashes):
        allocated = []
        try:
            for h in block_hashes:
                allocated.append(self.allocate(h))
        except Exception:
            for pid in allocated:
                self.unpin(pid)
            raise
        return allocated

    def release_sequence(self, page_ids):
        for pid in page_ids:
            self.unpin(pid)

    def hit_rate(self):
        total = self.hits + self.misses
        return 0.0 if total == 0 else self.hits / total

    def snapshot(self):
        return {
            "total_pages": self.total_pages,
            "free_pages": len(self.free_list),
            "pinned_pages": sum(1 for e in self.pages.values() if e.ref_count > 0),
            "evictable_pages": sum(1 for e in self.pages.values() if e.ref_count == 0),
            "hit_rate": self.hit_rate(),
        }
'''

MODULE_STATEMACHINE = '''"""Deterministic finite-state workflow executor for edge device provisioning."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple


class ProvisionState(str, Enum):
    NEW = "new"
    DISCOVERED = "discovered"
    ATTESTED = "attested"
    CERT_ISSUED = "cert_issued"
    BROKER_READY = "broker_ready"
    ACTIVE = "active"
    FAILED = "failed"
    REVOKED = "revoked"


ALLOWED_TRANSITIONS: Dict[ProvisionState, Tuple[ProvisionState, ...]] = {
    ProvisionState.NEW: (ProvisionState.DISCOVERED, ProvisionState.FAILED),
    ProvisionState.DISCOVERED: (ProvisionState.ATTESTED, ProvisionState.FAILED),
    ProvisionState.ATTESTED: (ProvisionState.CERT_ISSUED, ProvisionState.FAILED),
    ProvisionState.CERT_ISSUED: (ProvisionState.BROKER_READY, ProvisionState.FAILED),
    ProvisionState.BROKER_READY: (ProvisionState.ACTIVE, ProvisionState.FAILED),
    ProvisionState.ACTIVE: (ProvisionState.REVOKED, ProvisionState.FAILED),
    ProvisionState.FAILED: (ProvisionState.NEW, ProvisionState.REVOKED),
    ProvisionState.REVOKED: (),
}


@dataclass
class TransitionEvent:
    from_state: ProvisionState
    to_state: ProvisionState
    reason: str
    timestamp_s: float


@dataclass
class DeviceRecord:
    serial_number: str
    site_id: str
    state: ProvisionState = ProvisionState.NEW
    history: List[TransitionEvent] = field(default_factory=list)
    metadata: Dict[str, str] = field(default_factory=dict)
    updated_at: float = field(default_factory=time.time)

    def record_transition(self, target: ProvisionState, reason: str) -> None:
        now = time.time()
        self.history.append(
            TransitionEvent(
                from_state=self.state,
                to_state=target,
                reason=reason,
                timestamp_s=now,
            )
        )
        self.state = target
        self.updated_at = now


class ProvisioningRegistry:
    """Tracks device lifecycle state transitions and audit histories."""

    def __init__(self) -> None:
        self._devices: Dict[str, DeviceRecord] = {}

    def register(self, serial_number: str, site_id: str, metadata: Optional[Dict[str, str]] = None) -> DeviceRecord:
        if serial_number in self._devices:
            raise KeyError(f"Device {serial_number} is already registered")
        rec = DeviceRecord(
            serial_number=serial_number,
            site_id=site_id,
            metadata=dict(metadata or {}),
        )
        self._devices[serial_number] = rec
        return rec

    def get(self, serial_number: str) -> Optional[DeviceRecord]:
        return self._devices.get(serial_number)

    def transition(self, serial_number: str, target: ProvisionState, reason: str = "") -> DeviceRecord:
        rec = self._devices.get(serial_number)
        if rec is None:
            raise KeyError(f"Unknown device {serial_number}")
        allowed = ALLOWED_TRANSITIONS.get(rec.state, ())
        if target not in allowed:
            raise ValueError(
                f"Illegal transition for {serial_number}: {rec.state.value} -> {target.value}"
            )
        rec.record_transition(target, reason)
        return rec

    def list_by_state(self, state: ProvisionState) -> List[DeviceRecord]:
        return [rec for rec in self._devices.values() if rec.state == state]

    def list_by_site(self, site_id: str) -> List[DeviceRecord]:
        return [rec for rec in self._devices.values() if rec.site_id == site_id]

    def summary(self) -> Dict[str, int]:
        counts: Dict[str, int] = {st.value: 0 for st in ProvisionState}
        for rec in self._devices.values():
            counts[rec.state.value] += 1
        return counts
'''

PANEL_B_PROMPTS = [
    (
        "p1_verbatim_bugfix",
        "You are editing `telemetry_router.py`. Output ONLY the complete updated Python file in one code block, "
        "keeping every class, method, docstring, comment, and line verbatim EXCEPT for two targeted fixes:\n"
        "1. In `PartitionBuffer.utilization()`, guard against `self.capacity <= 0` by returning `0.0`.\n"
        "2. In `TelemetryRouter.submit()`, use `async with self._lock:` instead of manual acquire/release so exceptions cannot deadlock.\n"
        "Do not omit any lines or use placeholders.\n\n```python\n" + MODULE_ROUTER + "```",
    ),
    (
        "p2_add_type_hints",
        "Output ONLY the complete updated Python file below with strict Python 3.12 type annotations added to every "
        "method signature, attribute, and return type (`from __future__ import annotations`, `Dict`, `List`, `Optional`, etc.), "
        "keeping all class names, method names, and runtime logic completely unchanged. Do not omit any code.\n\n```python\n"
        + MODULE_UNTYPED
        + "```",
    ),
    (
        "p3_feature_edit",
        "Output ONLY the complete updated `provisioning_registry.py` file below, keeping all existing classes, transitions, "
        "and methods intact while adding:\n"
        "1. A `max_devices: int = 10000` parameter and `evict_stale_failed(self, max_age_s: float) -> int` method on `ProvisioningRegistry` "
        "that removes FAILED devices older than `max_age_s`.\n"
        "2. A `transition_counts: Dict[str, int]` counter updated inside `transition()` and returned under `'transitions'` in `summary()`.\n"
        "Do not omit any existing code.\n\n```python\n" + MODULE_STATEMACHINE + "```",
    ),
    (
        "p4_fresh_systems",
        "Implement a complete, self-contained Python module with:\n"
        "1. A fixed-capacity lock-free-style SPSC ring buffer (`SPSCRingBuffer`) with power-of-two masking, batch push/pop, and wrap-around safety.\n"
        "2. A Chase-Lev style work-stealing deque (`WorkStealingDeque`) supporting local `push_bottom`/`pop_bottom` and remote `steal_top`.\n"
        "3. Deterministic unit tests verifying wrap-around, empty/full boundary conditions, and work-stealing invariants.\n"
        "Output clean, production-quality Python code only.",
    ),
]


# --- Panel F: Clean Zero-Filler New Code Generation (Single-File Prompt, reasoning_effort=low) ---
PANEL_F_PROMPTS = [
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


def extract_python_code(content_text: str) -> str:
    """Extract Python source from fenced code blocks or raw Python content."""
    stripped = content_text.strip()
    if not stripped:
        return ""
    blocks = [m.group(1).strip() for m in _CODE_FENCE_RE.finditer(stripped) if m.group(1).strip()]
    if blocks:
        return max(blocks, key=len)
    # Handle an unclosed trailing fence if completion truncated right before ```.
    if stripped.startswith("```"):
        first_nl = stripped.find("\n")
        if first_nl != -1:
            return stripped[first_nl + 1 :].strip()
    return stripped


def _text_echoes_prompt(prompt: str, text: str) -> bool:
    """Return True if `text` verbatim echoes significant spans of `prompt`."""
    if not text or not prompt:
        return False
    if "# FIXED_BENCH" in text:
        return True
    # Check 4-line contiguous verbatim prompt spans (totaling >= 100 chars).
    p_lines = [ln.strip() for ln in prompt.splitlines() if ln.strip()]
    if len(p_lines) >= 4:
        norm_text = "\n".join(ln.strip() for ln in text.splitlines() if ln.strip())
        for i in range(len(p_lines) - 3):
            span = "\n".join(p_lines[i : i + 4])
            if len(span) >= 100 and span in norm_text:
                return True
    # Check raw 160-char sliding windows from long prompts.
    clean_prompt = " ".join(prompt.split())
    clean_text = " ".join(text.split())
    if len(clean_prompt) >= 160 and len(clean_text) >= 160:
        for pos in range(0, len(clean_prompt) - 159, 80):
            if clean_prompt[pos : pos + 160] in clean_text:
                return True
    return False


def _extract_inline_reasoning_and_prose(content_text: str) -> tuple[str, str]:
    """Extract inline reasoning blocks (`to=self ... assistant to=user`, `<think>...</think>`)
    and non-code prose from `content_text` so vLLM inline reasoning receives equal echo coverage.
    """
    if not content_text:
        return "", ""
    inline_parts: list[str] = []
    rest = content_text

    # 1) Muse / Harmony inline channel markers (note: channel tokens may immediately
    # precede the first word with no whitespace, e.g. "to=selfOutput...assistant to=user```").
    while True:
        m_to_self = re.search(r"(?:^|\s)to=self", rest)
        if not m_to_self:
            break
        start = m_to_self.end()
        m_end = re.search(r"assistant\s+to=user", rest[start:])
        if m_end:
            inline_parts.append(rest[start : start + m_end.start()])
            rest = rest[: m_to_self.start()] + rest[start + m_end.end() :]
        else:
            m_fence = re.search(r"```", rest[start:])
            if m_fence:
                inline_parts.append(rest[start : start + m_fence.start()])
                rest = rest[: m_to_self.start()] + rest[start + m_fence.start() :]
            else:
                inline_parts.append(rest[start:])
                rest = rest[: m_to_self.start()]
            break

    # 2) <think>...</think> inline reasoning blocks.
    for m in re.finditer(r"<think>(.*?)(?:</think>|$)", rest, re.DOTALL | re.IGNORECASE):
        inline_parts.append(m.group(1))
    rest = re.sub(r"<think>.*?(?:</think>|$)", "", rest, flags=re.DOTALL | re.IGNORECASE)

    # 3) Prose outside fenced code blocks (also strip an unclosed trailing code fence).
    if "```" in rest:
        non_code = re.sub(r"```.*?```", "", rest, flags=re.DOTALL)
        non_code = re.sub(r"```.*$", "", non_code, flags=re.DOTALL)
    else:
        non_code = ""
    return "\n".join(inline_parts).strip(), non_code.strip()


def detect_prompt_echo(prompt: str, reasoning_text: str, content_text: str = "") -> bool:
    """Detect verbatim prompt echoing across both `reasoning_content` and `content`.

    Covers separate reasoning channels (`reasoning_content`/`reasoning`), inline
    reasoning inside `content` (`to=self ... assistant to=user` from vLLM, `<think>`),
    non-code prose in `content`, `# FIXED_BENCH` leakage anywhere in `content`, and
    prompt-instruction echoing without false-positiving on intentional verbatim code
    edits inside fenced code blocks on Panel B / Panel L.
    """
    if _text_echoes_prompt(prompt, reasoning_text):
        return True
    if not content_text:
        return False
    if "# FIXED_BENCH" in content_text:
        return True

    inline_reasoning, non_code_prose = _extract_inline_reasoning_and_prose(content_text)
    if inline_reasoning and _text_echoes_prompt(prompt, inline_reasoning):
        return True
    if non_code_prose and _text_echoes_prompt(prompt, non_code_prose):
        return True

    # On prompts without an embedded source file (e.g. Panel F fresh coding or p4),
    # scan full content_text as well; on edit prompts, scan against instructions only.
    if "```" not in prompt and "# block 0 slot 0" not in prompt:
        if _text_echoes_prompt(prompt, content_text):
            return True
    elif "```" in prompt:
        prompt_instructions = re.sub(r"```.*?```", "", prompt, flags=re.DOTALL).strip()
        if prompt_instructions and _text_echoes_prompt(prompt_instructions, content_text):
            return True
    return False


def _decode_token_count(completion_tokens: int) -> int:
    """Decode-phase token count strictly excluding the first (TTFT) token."""
    return max(int(completion_tokens) - 1, 0)


def _weighted_decode_tps(rows: list[dict[str, Any]]) -> float:
    """Aggregate weighted decode tok/s: sum(max(ctok - 1, 0)) / sum(gen_s)."""
    total_dec_toks = sum(_decode_token_count(r["completion_tokens"]) for r in rows)
    total_dec_s = sum(float(r.get("gen_s", r["decode_s"])) for r in rows)
    return round(total_dec_toks / max(1e-6, total_dec_s), 2)


def verify_code_completion(
    prompt: str,
    content_text: str,
    reasoning_text: str,
    finish_reason: str | None,
    completion_tokens: int,
    max_tokens: int,
) -> dict[str, Any]:
    """Verify EOS completion, Python AST syntax validity, and absence of prompt echo."""
    eos_reached = (
        (finish_reason == "stop")
        if finish_reason is not None
        else (completion_tokens < max_tokens)
    )
    echo_detected = detect_prompt_echo(prompt, reasoning_text, content_text)
    code = extract_python_code(content_text)
    ast_ok = False
    ast_lines = 0
    ast_error: str | None = None
    if code:
        ast_lines = len(code.splitlines())
        try:
            ast.parse(code)
            ast_ok = True
        except SyntaxError as exc:
            ast_error = f"{exc.__class__.__name__}: {exc.msg} (line {exc.lineno})"
    else:
        ast_error = "empty_content"
    return {
        "eos_reached": eos_reached,
        "ast_ok": ast_ok,
        "echo_detected": echo_detected,
        "ast_lines": ast_lines,
        "ast_error": ast_error,
    }


def detect_model(port: int, override: str) -> str:
    if override and override != "auto":
        return override
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=10) as resp:
        obj = json.loads(resp.read().decode("utf-8", "replace"))
        return str(obj["data"][0]["id"])


def flush_cache(port: int) -> dict[str, Any]:
    last_status: int | None = None
    last_endpoint: str | None = None
    for path in ("/flush_cache", "/reset_prefix_cache"):
        last_endpoint = path
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method="POST")
            with urllib.request.urlopen(req, timeout=5) as resp:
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


def read_metrics(port: int) -> dict[str, float]:
    out: dict[str, float] = {}
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5) as resp:
            text = resp.read().decode("utf-8", "replace")
        for key in (
            "sglang:spec_accept_length",
            "sglang:spec_accept_rate",
            "sglang:num_spec_verify_ct",
            "sglang:num_spec_accept_tokens",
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
        stop_evt.wait(0.2)


def run_chat_stream(
    port: int,
    model_id: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    extra_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if temperature == 0.0:
        payload["top_k"] = 1
    else:
        payload["top_p"] = 0.95
    if extra_body:
        payload.update(extra_body)

    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    first_tok_t: float | None = None
    chunks = 0
    prompt_tokens = 0
    completion_tokens = 0
    cached_tokens: int | None = None
    finish_reason: str | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []

    with urllib.request.urlopen(req, timeout=300) as resp:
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
    if completion_tokens == 0:
        completion_tokens = chunks
    decode_tps = (_decode_token_count(completion_tokens) / decode_s) if completion_tokens > 1 else (completion_tokens / total_s)
    e2e_tps = completion_tokens / total_s
    ver = verify_code_completion(
        prompt=prompt,
        content_text=content_text,
        reasoning_text=reasoning_text,
        finish_reason=finish_reason,
        completion_tokens=completion_tokens,
        max_tokens=max_tokens,
    )
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached_tokens,
        "cached_tokens_reported": cached_tokens is not None,
        "chunks": chunks,
        "finish_reason": finish_reason,
        "ttft_s": round(ttft, 4),
        "decode_s": round(decode_s, 4),
        "gen_s": round(decode_s, 4),
        "total_s": round(total_s, 4),
        "decode_tps": round(decode_tps, 2),
        "e2e_tps": round(e2e_tps, 2),
        "text_sha256": hashlib.sha256(full_text.encode("utf-8")).hexdigest(),
        "content_chars": len(content_text),
        "reasoning_chars": len(reasoning_text),
        "eos_reached": ver["eos_reached"],
        "ast_ok": ver["ast_ok"],
        "echo_detected": ver["echo_detected"],
        "ast_lines": ver["ast_lines"],
        "ast_error": ver["ast_error"],
        "text": full_text,
    }


def summarize_gpu(samples: list[tuple[float, ...]]) -> dict[str, float]:
    if not samples:
        return {}
    return {
        "power_mean_w": round(statistics.mean(s[0] for s in samples), 2),
        "power_limit_w": round(samples[-1][1], 1),
        "vram_max_mib": round(max(s[2] for s in samples), 1),
        "sm_clock_median_mhz": round(statistics.median(s[4] for s in samples), 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8201)
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--model", default="auto")
    ap.add_argument("--label", required=True)
    ap.add_argument(
        "--panels",
        default="A,B,L",
        help="Comma-separated subset of A,B,L,F,S (L=B with reasoning_effort=low, F=clean single-file fresh coding with reasoning_effort=low, S=temp=0.7)",
    )
    ap.add_argument("--max-tokens-a", type=int, default=512)
    ap.add_argument("--max-tokens-b", type=int, default=1400)
    ap.add_argument("--max-tokens-f", type=int, default=2048)
    ap.add_argument("--repeats-b", type=int, default=1)
    ap.add_argument("--repeats-f", type=int, default=1)
    ap.add_argument("--no-flush", action="store_true")
    ap.add_argument(
        "--save-text",
        action="store_true",
        help="Save full completion text for all panels (Panel L and Panel F already save text by default).",
    )
    ap.add_argument(
        "--no-save-text",
        action="store_true",
        help="Disable saving completion text on all panels, including Panel L and Panel F.",
    )
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    save_text_all = bool(args.save_text) and not bool(args.no_save_text)
    save_text_lf = not bool(args.no_save_text)

    model_id = detect_model(args.port, args.model)
    panels = [p.strip().upper() for p in args.panels.split(",") if p.strip()]

    # Warmup 1 short request
    if not args.no_flush:
        flush_cache(args.port)
    _ = run_chat_stream(args.port, model_id, "Write a 3-line Python add(a, b) function.", 64, 0.0)

    report: dict[str, Any] = {
        "label": args.label,
        "model": model_id,
        "port": args.port,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "panels": {},
    }

    if "A" in panels:
        samples: list[tuple[float, ...]] = []
        stop_evt = threading.Event()
        t = threading.Thread(target=sample_gpu, args=(args.gpu, stop_evt, samples), daemon=True)
        t.start()
        m0 = read_metrics(args.port)
        rows = []
        for idx in range(len(PANEL_A_TASKS)):
            flush_info = (
                {"ok": None, "status": None, "endpoint": "skipped"}
                if args.no_flush
                else flush_cache(args.port)
            )
            # Deterministic fixed prompt IDs (no label salt) so cross-engine and
            # cross-power SHA256 parity is directly testable.
            prompt = make_panel_a_prompt(idx, 4000)
            r = run_chat_stream(args.port, model_id, prompt, args.max_tokens_a, 0.0)
            r["name"] = f"fresh_{idx}"
            r["cache_flush_ok"] = flush_info["ok"]
            r["cache_flush_status"] = flush_info["status"]
            if not save_text_all:
                r.pop("text", None)
            rows.append(r)
            print(
                f"[{args.label}][A:{r['name']}] tok={r['completion_tokens']} "
                f"ttft={r['ttft_s']}s dec={r['decode_tps']} tok/s sha={r['text_sha256'][:10]} "
                f"eos={r['eos_reached']} ast={r['ast_ok']} echo={r['echo_detected']}",
                flush=True,
            )
        m1 = read_metrics(args.port)
        stop_evt.set()
        t.join(timeout=2)
        tps = [r["decode_tps"] for r in rows]
        reported_cached = [r["cached_tokens"] for r in rows if r["cached_tokens"] is not None]
        report["panels"]["A_fresh_4k"] = {
            "median_decode_tps": round(statistics.median(tps), 2),
            "mean_decode_tps": round(statistics.mean(tps), 2),
            "min_decode_tps": round(min(tps), 2),
            "max_decode_tps": round(max(tps), 2),
            "weighted_decode_tps": _weighted_decode_tps(rows),
            "median_ttft_s": round(statistics.median(r["ttft_s"] for r in rows), 4),
            "max_cached_tokens": max(reported_cached) if reported_cached else None,
            "cached_tokens_reported_count": len(reported_cached),
            "cache_flush_pass_count": sum(1 for r in rows if r.get("cache_flush_ok")),
            "metrics_before": m0,
            "metrics_after": m1,
            "gpu": summarize_gpu(samples),
            "runs": rows,
        }

    if "B" in panels:
        samples = []
        stop_evt = threading.Event()
        t = threading.Thread(target=sample_gpu, args=(args.gpu, stop_evt, samples), daemon=True)
        t.start()
        m0 = read_metrics(args.port)
        rows = []
        for rep in range(args.repeats_b):
            for name, prompt in PANEL_B_PROMPTS:
                flush_info = (
                    {"ok": None, "status": None, "endpoint": "skipped"}
                    if args.no_flush
                    else flush_cache(args.port)
                )
                # Use exact identical prompt text across engines so greedy parity is 100% comparable!
                r = run_chat_stream(args.port, model_id, prompt, args.max_tokens_b, 0.0)
                r["name"] = name if args.repeats_b == 1 else f"{name}_r{rep}"
                r["cache_flush_ok"] = flush_info["ok"]
                r["cache_flush_status"] = flush_info["status"]
                if not save_text_all:
                    r.pop("text", None)
                rows.append(r)
                print(
                    f"[{args.label}][B:{r['name']}] ptok={r['prompt_tokens']} ctok={r['completion_tokens']} "
                    f"ttft={r['ttft_s']}s dec={r['decode_tps']} tok/s e2e={r['e2e_tps']} sha={r['text_sha256'][:10]}",
                    flush=True,
                )
        m1 = read_metrics(args.port)
        stop_evt.set()
        t.join(timeout=2)
        tps = [r["decode_tps"] for r in rows]
        reported_cached = [r["cached_tokens"] for r in rows if r["cached_tokens"] is not None]
        report["panels"]["B_edit_panel"] = {
            "mean_decode_tps": round(statistics.mean(tps), 2),
            "median_decode_tps": round(statistics.median(tps), 2),
            "peak_decode_tps": round(max(tps), 2),
            "weighted_decode_tps": _weighted_decode_tps(rows),
            "max_cached_tokens": max(reported_cached) if reported_cached else None,
            "cached_tokens_reported_count": len(reported_cached),
            "cache_flush_pass_count": sum(1 for r in rows if r.get("cache_flush_ok")),
            "metrics_before": m0,
            "metrics_after": m1,
            "gpu": summarize_gpu(samples),
            "runs": rows,
        }

    if "L" in panels:
        samples = []
        stop_evt = threading.Event()
        t = threading.Thread(target=sample_gpu, args=(args.gpu, stop_evt, samples), daemon=True)
        t.start()
        m0 = read_metrics(args.port)
        rows = []
        for rep in range(args.repeats_b):
            for name, prompt in PANEL_B_PROMPTS:
                flush_info = (
                    {"ok": None, "status": None, "endpoint": "skipped"}
                    if args.no_flush
                    else flush_cache(args.port)
                )
                r = run_chat_stream(
                    args.port,
                    model_id,
                    prompt,
                    max(args.max_tokens_b, 1800),
                    0.0,
                    extra_body={"chat_template_kwargs": {"reasoning_effort": "low"}},
                )
                r["name"] = name if args.repeats_b == 1 else f"{name}_r{rep}"
                r["cache_flush_ok"] = flush_info["ok"]
                r["cache_flush_status"] = flush_info["status"]
                if not save_text_lf:
                    r.pop("text", None)
                rows.append(r)
                print(
                    f"[{args.label}][L:{r['name']}] ptok={r['prompt_tokens']} ctok={r['completion_tokens']} "
                    f"ttft={r['ttft_s']}s dec={r['decode_tps']} tok/s e2e={r['e2e_tps']} "
                    f"sha={r['text_sha256'][:10]} eos={r['eos_reached']} ast={r['ast_ok']} echo={r['echo_detected']}",
                    flush=True,
                )
        m1 = read_metrics(args.port)
        stop_evt.set()
        t.join(timeout=2)
        tps = [r["decode_tps"] for r in rows]
        reported_cached = [r["cached_tokens"] for r in rows if r["cached_tokens"] is not None]
        report["panels"]["L_edit_panel_low"] = {
            "mean_decode_tps": round(statistics.mean(tps), 2),
            "median_decode_tps": round(statistics.median(tps), 2),
            "peak_decode_tps": round(max(tps), 2),
            "weighted_decode_tps": _weighted_decode_tps(rows),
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

    if "F" in panels:
        samples = []
        stop_evt = threading.Event()
        t = threading.Thread(target=sample_gpu, args=(args.gpu, stop_evt, samples), daemon=True)
        t.start()
        m0 = read_metrics(args.port)
        rows = []
        for rep in range(args.repeats_f):
            for name, prompt in PANEL_F_PROMPTS:
                flush_info = (
                    {"ok": None, "status": None, "endpoint": "skipped"}
                    if args.no_flush
                    else flush_cache(args.port)
                )
                r = run_chat_stream(
                    args.port,
                    model_id,
                    prompt,
                    args.max_tokens_f,
                    0.0,
                    extra_body={"chat_template_kwargs": {"reasoning_effort": "low"}},
                )
                r["name"] = name if args.repeats_f == 1 else f"{name}_r{rep}"
                r["cache_flush_ok"] = flush_info["ok"]
                r["cache_flush_status"] = flush_info["status"]
                if not save_text_lf:
                    r.pop("text", None)
                rows.append(r)
                print(
                    f"[{args.label}][F:{r['name']}] ptok={r['prompt_tokens']} ctok={r['completion_tokens']} "
                    f"ttft={r['ttft_s']}s dec={r['decode_tps']} tok/s e2e={r['e2e_tps']} "
                    f"sha={r['text_sha256'][:10]} eos={r['eos_reached']} ast={r['ast_ok']} echo={r['echo_detected']}",
                    flush=True,
                )
        m1 = read_metrics(args.port)
        stop_evt.set()
        t.join(timeout=2)
        tps = [r["decode_tps"] for r in rows]
        reported_cached = [r["cached_tokens"] for r in rows if r["cached_tokens"] is not None]
        report["panels"]["F_fresh_low"] = {
            "mean_decode_tps": round(statistics.mean(tps), 2),
            "median_decode_tps": round(statistics.median(tps), 2),
            "min_decode_tps": round(min(tps), 2),
            "max_decode_tps": round(max(tps), 2),
            "weighted_decode_tps": _weighted_decode_tps(rows),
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

    if "S" in panels:
        rows = []
        for name, prompt in PANEL_B_PROMPTS[:2]:
            flush_info = (
                {"ok": None, "status": None, "endpoint": "skipped"}
                if args.no_flush
                else flush_cache(args.port)
            )
            r = run_chat_stream(args.port, model_id, prompt, 512, 0.7)
            r["name"] = f"sample_{name}"
            r["cache_flush_ok"] = flush_info["ok"]
            r["cache_flush_status"] = flush_info["status"]
            if not save_text_all:
                r.pop("text", None)
            rows.append(r)
            print(
                f"[{args.label}][S:{r['name']}] ctok={r['completion_tokens']} dec={r['decode_tps']} tok/s "
                f"eos={r['eos_reached']} ast={r['ast_ok']} echo={r['echo_detected']}",
                flush=True,
            )
        tps = [r["decode_tps"] for r in rows]
        reported_cached = [r["cached_tokens"] for r in rows if r["cached_tokens"] is not None]
        report["panels"]["S_sampling_temp07"] = {
            "mean_decode_tps": round(statistics.mean(tps), 2),
            "median_decode_tps": round(statistics.median(tps), 2),
            "weighted_decode_tps": _weighted_decode_tps(rows),
            "max_cached_tokens": max(reported_cached) if reported_cached else None,
            "cached_tokens_reported_count": len(reported_cached),
            "cache_flush_pass_count": sum(1 for r in rows if r.get("cache_flush_ok")),
            "runs": rows,
        }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
