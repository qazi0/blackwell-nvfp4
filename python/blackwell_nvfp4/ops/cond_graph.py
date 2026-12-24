"""CUDA 13.4+ Conditional Graph (`While` + `Switch`) Multi-Round Speculative Runner.

Wraps `csrc/bindings/cond_graph_runner.cu` (`torch.ops.blackwell_nvfp4.cond_while_*`)
for zero-Python device-side multi-round speculative execution (N=4..8 rounds per
graph launch) with:
  - Nested `cudaGraphCondTypeSwitch` adaptive width buckets (`0=K16, 1=V32, 2=V64, 3=Suffix`)
    selected on-device via BASTION spine confidence + seq_len roofline.
  - Zero-copy `cudaHostAllocMapped` pinned token streaming ring buffer with
    epoch-guarded (`launch_gen`) polling for real-time SSE token delivery mid-loop.
  - Device-side early exit on EOS, `max_new_tokens`/`max_total_tokens`, KV
    page-table boundary, or `rounds_remaining == 0`.
  - Clean integration helpers for SGLang `DFlashWorkerV2._megakernel_dflash_runtime`
    and vLLM V1 `CUDAGraphWrapper`, plus deterministic eager fallback when CUDA
    driver/runtime < 12.4 or running on CPU.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

try:
    import torch
except ImportError:  # pragma: no cover - CPU-only developer host without torch
    torch = None  # type: ignore[assignment]


STOP_NONE = 0
STOP_EOS = 1 << 0
STOP_MAX_TOKENS = 1 << 1
STOP_PAGE_BOUNDARY = 1 << 2
STOP_MAX_ROUNDS = 1 << 3

BUCKET_K16 = 0
BUCKET_V32 = 1
BUCKET_V64 = 2
BUCKET_SUFFIX = 3

BUCKET_NAMES = {
    BUCKET_K16: "K16",
    BUCKET_V32: "V32",
    BUCKET_V64: "V64",
    BUCKET_SUFFIX: "Suffix",
}


@dataclass(frozen=True)
class BastionSwitchPolicy:
    """Thresholds for device-side BASTION adaptive speculative width switching."""

    suffix_min_match: int = 8
    long_ctx_threshold: int = 32768
    high_conf_thresh: float = 0.72
    med_conf_thresh: float = 0.45


@dataclass
class RingPollBatch:
    """Committed speculative rounds read from the zero-copy pinned ring buffer."""

    tokens: object  # int32 [num_new, bs, max_k] (torch.Tensor or nested list in CPU fallback)
    accept_lens: object  # int32 [num_new, bs]
    round_indices: object  # int32 [num_new]
    stop_masks: object  # int32 [num_new]
    latest_seq: int
    active_bucket: int
    header_stop_reason: int = STOP_NONE

    @property
    def num_rounds(self) -> int:
        return len(self.round_indices)  # type: ignore[arg-type]

    @property
    def stopped(self) -> bool:
        if int(self.header_stop_reason) != STOP_NONE:
            return True
        if self.num_rounds == 0:
            return False
        last = int(self.stop_masks[-1])  # type: ignore[index]
        return last != STOP_NONE


def select_bastion_switch_bucket_ref(
    spine_conf: float,
    max_seq_len: int,
    suffix_match_len: int,
    bs: int,
    num_branches: int = 4,
    policy: Optional[BastionSwitchPolicy] = None,
) -> int:
    """Bit-exact Python reference matching `cond_graph::select_bastion_switch_bucket`."""
    pol = policy or BastionSwitchPolicy()
    if num_branches <= 1:
        return BUCKET_K16
    if num_branches >= 4 and int(suffix_match_len) >= pol.suffix_min_match:
        return BUCKET_SUFFIX
    if int(bs) > 4:
        return BUCKET_K16
    if (
        num_branches >= 3
        and int(max_seq_len) >= pol.long_ctx_threshold
        and float(spine_conf) >= pol.high_conf_thresh
    ):
        return BUCKET_V64
    if num_branches >= 2 and (
        float(spine_conf) >= pol.med_conf_thresh
        or int(max_seq_len) >= (pol.long_ctx_threshold >> 1)
    ):
        return BUCKET_V32
    return BUCKET_K16


def cond_graph_capabilities() -> Tuple[bool, bool, int]:
    """Return `(has_while, has_switch, effective_cuda_version)`.

    Gracefully returns `(False, False, 0)` when CUDA or native `_C` ops are absent
    or driver < 12.4.
    """
    if torch is None or not torch.cuda.is_available():
        return (False, False, 0)
    ns = getattr(torch.ops, "blackwell_nvfp4", None)
    fn = getattr(ns, "cond_graph_capabilities", None)
    if fn is None:
        return (False, False, 0)
    try:
        has_while, has_switch, ver = fn()
        return (bool(has_while), bool(has_switch), int(ver))
    except Exception:
        return (False, False, 0)


def _register_cond_graph_fakes() -> None:
    if torch is None:
        return
    ns = getattr(torch.ops, "blackwell_nvfp4", None)
    if ns is None:
        return

    if hasattr(ns, "cond_while_record_step_control"):

        @torch.library.register_fake("blackwell_nvfp4::cond_while_record_step_control")
        def _fake_cond_while_record_step_control(
            exec_id: int,
            accepted_tokens: "torch.Tensor",
            accept_lens: "torch.Tensor",
            seq_lens: "torch.Tensor",
            positions: "torch.Tensor",
            kv_write_ptr: "torch.Tensor",
            anchor_tokens: "torch.Tensor",
            generated_counts: "torch.Tensor",
            max_new_tokens: "torch.Tensor",
            kv_page_capacity: "torch.Tensor",
            spine_conf: "torch.Tensor",
            suffix_match_len: "torch.Tensor",
            eos_token_id: int,
            max_total_tokens: int,
            max_draft_len: int,
            suffix_min_match: int = 8,
            long_ctx_threshold: int = 32768,
            high_conf_thresh: float = 0.72,
            med_conf_thresh: float = 0.45,
        ) -> None:
            return None

    if hasattr(ns, "cond_while_instantiate"):

        @torch.library.register_fake("blackwell_nvfp4::cond_while_instantiate")
        def _fake_cond_while_instantiate(
            exec_id: int,
            seq_lens: "torch.Tensor",
            spine_conf: "torch.Tensor",
            suffix_match_len: "torch.Tensor",
            max_rounds: int,
            bs: int,
            suffix_min_match: int = 8,
            long_ctx_threshold: int = 32768,
            high_conf_thresh: float = 0.72,
            med_conf_thresh: float = 0.45,
        ) -> None:
            return None


_register_cond_graph_fakes()


@dataclass
class CondWhileDeviceBuffers:
    """Fixed-address device state tensors shared across all N rounds in a While graph.

    Contract: `positions` is a `[bs]` per-request scalar anchor position tensor
    updated to `new_seq` at the end of each speculative round.
    """

    accepted_tokens: object  # int32 [bs, max_k]
    accept_lens: object  # int32 [bs]
    seq_lens: object  # int32 [bs]
    positions: object  # int32 [bs] (per-request anchor position)
    kv_write_ptr: object  # int32 [bs]
    anchor_tokens: object  # int32 [bs]
    generated_counts: object  # int32 [bs]
    max_new_tokens: object  # int32 [bs]
    kv_page_capacity: object  # int32 [bs]
    spine_conf: object  # float32 [1]
    suffix_match_len: object  # int32 [1]


class CondWhileRunner:
    """High-level CUDA 13.4+ `While` (+ optional `Switch`) multi-round speculative runner.

    Integrates cleanly with SGLang `DFlashWorkerV2._megakernel_dflash_runtime` and
    vLLM V1 `CUDAGraphWrapper`. Automatically falls back to an exact eager Python
    multi-round loop with identical ring-buffer semantics when CUDA < 12.4 or on CPU.
    """

    def __init__(
        self,
        *,
        max_rounds: int = 6,
        max_bs: int = 1,
        max_k: int = 16,
        num_switch_branches: int = 0,
        ring_capacity: int = 64,
        eos_token_id: int = -1,
        max_total_tokens: int = 0,
        max_draft_len: int = 16,
        policy: Optional[BastionSwitchPolicy] = None,
        device: Optional[Union[int, str, "torch.device"]] = None,
        force_eager_fallback: bool = False,
    ) -> None:
        if max_rounds < 1 or max_rounds > 64:
            raise ValueError(f"max_rounds must be in [1, 64], got {max_rounds}")
        if max_bs < 1 or max_bs > 16:
            raise ValueError(f"max_bs must be in [1, 16], got {max_bs}")
        if max_k < 1 or max_k > 32:
            raise ValueError(f"max_k must be in [1, 32], got {max_k}")
        if num_switch_branches not in (0, 2, 3, 4):
            raise ValueError(
                f"num_switch_branches must be 0 or in [2, 4], got {num_switch_branches}"
            )

        self.max_rounds = int(max_rounds)
        self.max_bs = int(max_bs)
        self.max_k = int(max_k)
        self.num_switch_branches = int(num_switch_branches)
        req_cap = max(16, self.max_rounds, int(ring_capacity))
        cap = 16
        while cap < req_cap and cap < 1024:
            cap <<= 1
        self.ring_capacity = cap
        self.eos_token_id = int(eos_token_id)
        self.max_total_tokens = int(max_total_tokens)
        self.max_draft_len = int(max_draft_len)
        self.policy = policy or BastionSwitchPolicy()
        self._captured_bs: int = self.max_bs

        has_while, has_switch, _ = cond_graph_capabilities()
        can_native = (
            not force_eager_fallback
            and has_while
            and (self.num_switch_branches == 0 or has_switch)
        )
        self._use_native = can_native
        self._dev_idx: int = self._resolve_dev_index(device)
        self._capture_stream: Optional[object] = None
        self._exec_id: Optional[int] = None
        self._last_seq: int = 0
        self._captured: bool = False

        # Eager fallback state (exact same semantics as CUDA cond_step_control_kernel).
        self._eager_body_fn: Optional[Callable[[], None]] = None
        self._eager_branch_fns: Dict[int, Callable[[], None]] = {}
        self._eager_bufs: Optional[CondWhileDeviceBuffers] = None
        self._eager_ring: List[Tuple[List[List[int]], List[int], int, int, int]] = []
        self._eager_active_bucket: int = BUCKET_K16
        self._eager_stop_reason: int = STOP_NONE

        if self._use_native:
            self._exec_id = int(
                torch.ops.blackwell_nvfp4.cond_while_create(
                    self._dev_idx,
                    self.max_rounds,
                    self.max_bs,
                    self.max_k,
                    self.num_switch_branches,
                    self.ring_capacity,
                )
            )

    @staticmethod
    def _resolve_dev_index(device: Optional[Union[int, str, "torch.device"]]) -> int:
        if torch is None:
            return int(device) if isinstance(device, int) else 0
        if device is None:
            return int(torch.cuda.current_device()) if torch.cuda.is_available() else 0
        if isinstance(device, int):
            return device
        dev = torch.device(device)
        if dev.index is not None:
            return int(dev.index)
        return int(torch.cuda.current_device()) if torch.cuda.is_available() else 0

    @property
    def is_native_cond_graph(self) -> bool:
        return self._use_native and self._exec_id is not None

    @property
    def is_captured(self) -> bool:
        return self._captured

    @property
    def capture_stream(self) -> Optional[object]:
        """Dedicated non-default capture stream allocated when capturing from the NULL stream."""
        return self._capture_stream

    def close(self) -> None:
        if self._exec_id is not None and torch is not None:
            ns = getattr(torch.ops, "blackwell_nvfp4", None)
            destroy = getattr(ns, "cond_while_destroy", None)
            if destroy is not None:
                destroy(self._exec_id)
            self._exec_id = None
        self._capture_stream = None
        self._captured = False

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _resolve_capture_stream(
        self, stream: Optional[object] = None
    ) -> Tuple[object, object, bool]:
        """Resolve a non-default CUDA stream for graph capture, mirroring `torch.cuda.graph`.

        CUDA forbids `cudaStreamBeginCapture` on the legacy NULL default stream
        (`CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED`, error 900). When the caller is on the
        default stream (or explicitly passes the default stream), lazily allocate and
        reuse a dedicated `torch.cuda.Stream(device=dev)`. When already on a non-default
        stream, reuse that stream directly without allocating an extra stream.
        """
        assert torch is not None
        dev = torch.device("cuda", self._dev_idx)
        caller_stream = torch.cuda.current_stream(dev)
        default_stream = torch.cuda.default_stream(dev)
        target_stream = stream if stream is not None else caller_stream

        target_ptr = int(getattr(target_stream, "cuda_stream", 0))
        default_ptr = int(getattr(default_stream, "cuda_stream", 0))
        is_default = (target_ptr == 0) or (target_ptr == default_ptr)

        if is_default:
            if self._capture_stream is None:
                self._capture_stream = torch.cuda.Stream(device=dev)
                # Pre-warm native per-stream scratch / cuBLASLt workspace on the private
                # capture stream outside capture so body_fn / branch_fn ops never hit
                # TORCH_CHECK(!capturing) on first capture.
                op_ns = getattr(getattr(torch, "ops", None), "blackwell_nvfp4", None)
                if op_ns is not None:
                    w4a4_warm = getattr(op_ns, "w4a4_warmup_cpp_scratch", None)
                    clt_warm = getattr(op_ns, "cublaslt_nvfp4_warmup", None)
                    if w4a4_warm is not None or clt_warm is not None:
                        with torch.cuda.stream(self._capture_stream):
                            if w4a4_warm is not None:
                                w4a4_warm(self._dev_idx)
                            if clt_warm is not None:
                                clt_warm(self._dev_idx)
            return self._capture_stream, caller_stream, True

        caller_ptr = int(getattr(caller_stream, "cuda_stream", -1))
        switched = target_ptr != caller_ptr
        return target_stream, caller_stream, switched

    def _run_on_capture_stream(
        self,
        cap_stream: object,
        caller_stream: object,
        switched: bool,
        fn: Callable[[], None],
    ) -> None:
        assert torch is not None
        if not switched:
            fn()
            return
        cap_stream.wait_stream(caller_stream)  # type: ignore[attr-defined]
        try:
            with torch.cuda.stream(cap_stream):
                fn()
        finally:
            caller_stream.wait_stream(cap_stream)  # type: ignore[attr-defined]

    def capture_single_body(
        self,
        body_fn: Callable[[], None],
        bufs: CondWhileDeviceBuffers,
        *,
        bs: Optional[int] = None,
        stream: Optional[object] = None,
    ) -> None:
        """Capture a single-branch `(draft -> verify -> accept -> KV commit)` While loop.

        When called on the legacy NULL default stream, automatically switches to a
        dedicated non-default capture stream (`self.capture_stream`) with `wait_stream`
        synchronization before and after capture, mirroring `torch.cuda.graph`.
        """
        if self._captured:
            raise RuntimeError(
                "CondWhileRunner has already been captured; create a new runner before capturing again."
            )
        if self.num_switch_branches != 0:
            raise RuntimeError(
                "Use capture_switch_branches() when num_switch_branches > 0."
            )
        eff_bs = int(bs) if bs is not None else self.max_bs
        self._captured_bs = eff_bs
        if not self._use_native:
            self._eager_body_fn = body_fn
            self._eager_bufs = bufs
            self._captured = True
            return

        assert self._exec_id is not None and torch is not None
        ns = torch.ops.blackwell_nvfp4
        cap_stream, caller_stream, switched = self._resolve_capture_stream(stream)

        def _do_capture() -> None:
            ns.cond_while_begin_body_capture(self._exec_id)
            try:
                body_fn()
                self._emit_step_control_native(bufs)
            finally:
                ns.cond_while_end_body_capture(self._exec_id)

        self._run_on_capture_stream(cap_stream, caller_stream, switched, _do_capture)

        ns.cond_while_instantiate(
            self._exec_id,
            bufs.seq_lens,
            bufs.spine_conf,
            bufs.suffix_match_len,
            self.max_rounds,
            eff_bs,
            self.policy.suffix_min_match,
            self.policy.long_ctx_threshold,
            float(self.policy.high_conf_thresh),
            float(self.policy.med_conf_thresh),
        )
        self._captured = True

    def capture_switch_branches(
        self,
        branch_fns: Sequence[Callable[[], None]],
        bufs: CondWhileDeviceBuffers,
        *,
        bs: Optional[int] = None,
        stream: Optional[object] = None,
    ) -> None:
        """Capture a While loop with nested Switch branches (`0=K16, 1=V32, 2=V64, 3=Suffix`).

        When called on the legacy NULL default stream, automatically switches to a
        dedicated non-default capture stream (`self.capture_stream`) with `wait_stream`
        synchronization before and after capture, mirroring `torch.cuda.graph`.
        """
        if self._captured:
            raise RuntimeError(
                "CondWhileRunner has already been captured; create a new runner before capturing again."
            )
        if self.num_switch_branches <= 0:
            raise RuntimeError("num_switch_branches must be > 0 for capture_switch_branches().")
        if len(branch_fns) != self.num_switch_branches:
            raise ValueError(
                f"Expected {self.num_switch_branches} branch callables, got {len(branch_fns)}"
            )
        eff_bs = int(bs) if bs is not None else self.max_bs
        self._captured_bs = eff_bs
        if not self._use_native:
            self._eager_branch_fns = {i: fn for i, fn in enumerate(branch_fns)}
            self._eager_bufs = bufs
            self._captured = True
            return

        assert self._exec_id is not None and torch is not None
        ns = torch.ops.blackwell_nvfp4
        cap_stream, caller_stream, switched = self._resolve_capture_stream(stream)

        def _do_capture() -> None:
            for idx, fn in enumerate(branch_fns):
                ns.cond_while_begin_branch_capture(self._exec_id, idx)
                try:
                    fn()
                finally:
                    ns.cond_while_end_branch_capture(self._exec_id, idx)

            ns.cond_while_begin_post_switch_capture(self._exec_id)
            try:
                self._emit_step_control_native(bufs)
            finally:
                ns.cond_while_end_post_switch_capture(self._exec_id)

        self._run_on_capture_stream(cap_stream, caller_stream, switched, _do_capture)

        ns.cond_while_instantiate(
            self._exec_id,
            bufs.seq_lens,
            bufs.spine_conf,
            bufs.suffix_match_len,
            self.max_rounds,
            eff_bs,
            self.policy.suffix_min_match,
            self.policy.long_ctx_threshold,
            float(self.policy.high_conf_thresh),
            float(self.policy.med_conf_thresh),
        )
        self._captured = True

    def _emit_step_control_native(self, bufs: CondWhileDeviceBuffers) -> None:
        assert self._exec_id is not None and torch is not None
        torch.ops.blackwell_nvfp4.cond_while_record_step_control(
            self._exec_id,
            bufs.accepted_tokens,
            bufs.accept_lens,
            bufs.seq_lens,
            bufs.positions,
            bufs.kv_write_ptr,
            bufs.anchor_tokens,
            bufs.generated_counts,
            bufs.max_new_tokens,
            bufs.kv_page_capacity,
            bufs.spine_conf,
            bufs.suffix_match_len,
            self.eos_token_id,
            self.max_total_tokens,
            self.max_draft_len,
            self.policy.suffix_min_match,
            self.policy.long_ctx_threshold,
            float(self.policy.high_conf_thresh),
            float(self.policy.med_conf_thresh),
        )

    def launch(self, *, max_rounds: Optional[int] = None, bs: Optional[int] = None) -> None:
        """Launch up to `max_rounds` speculative rounds in a single non-blocking call.

        Single-stream contract: callers must launch on one CUDA stream with at most
        8 launches in flight before synchronizing (or single-in-flight with `decode_round`),
        as `d_config` and the 8-slot `h_config_ring` are per-executor resources.
        """
        if not self._captured:
            raise RuntimeError("CondWhileRunner must be captured before launch().")
        eff_rounds = int(max_rounds) if max_rounds is not None else self.max_rounds
        eff_bs = int(bs) if bs is not None else self._captured_bs
        if eff_bs < 1 or eff_bs > self._captured_bs:
            raise ValueError(
                f"launch bs={eff_bs} must be in [1, captured_bs={self._captured_bs}]"
            )
        self._last_seq = 0

        if self._use_native:
            assert self._exec_id is not None and torch is not None
            torch.ops.blackwell_nvfp4.cond_while_launch(self._exec_id, eff_rounds, eff_bs)
            return

        # Exact eager fallback executing the identical state machine (including round-0 pre-check).
        assert self._eager_bufs is not None
        bufs = self._eager_bufs
        self._eager_ring = []
        self._eager_stop_reason = STOP_NONE
        pre_stop = STOP_MAX_ROUNDS if eff_rounds <= 0 else STOP_NONE
        for b in range(eff_bs):
            cur_seq = int(bufs.seq_lens[b])  # type: ignore[index]
            cur_kv = int(bufs.kv_write_ptr[b])  # type: ignore[index]
            cur_gen = int(bufs.generated_counts[b])  # type: ignore[index]
            max_new = int(bufs.max_new_tokens[b])  # type: ignore[index]
            cap_b = int(bufs.kv_page_capacity[b])  # type: ignore[index]
            if max_new > 0 and cur_gen >= max_new:
                pre_stop |= STOP_MAX_TOKENS
            if self.max_total_tokens > 0 and cur_seq >= self.max_total_tokens:
                pre_stop |= STOP_MAX_TOKENS
            if cap_b > 0 and (cur_kv + self.max_draft_len) > cap_b:
                pre_stop |= STOP_PAGE_BOUNDARY

        bucket = select_bastion_switch_bucket_ref(
            float(bufs.spine_conf[0]),  # type: ignore[index]
            max(int(bufs.seq_lens[b]) for b in range(eff_bs)),  # type: ignore[index]
            int(bufs.suffix_match_len[0]),  # type: ignore[index]
            eff_bs,
            self.num_switch_branches,
            self.policy,
        )
        self._eager_active_bucket = bucket
        if pre_stop != STOP_NONE:
            self._eager_stop_reason = pre_stop
            return

        for round_idx in range(eff_rounds):
            if self.num_switch_branches > 0:
                self._eager_branch_fns[bucket]()
            else:
                assert self._eager_body_fn is not None
                self._eager_body_fn()

            stop_mask = STOP_NONE
            max_seq = 0
            slot_tokens: List[List[int]] = []
            slot_lens: List[int] = []

            for b in range(eff_bs):
                alen = max(0, min(int(bufs.accept_lens[b]), self.max_k))  # type: ignore[index]
                row_toks = [0] * self.max_k
                last_tok = int(bufs.anchor_tokens[b])  # type: ignore[index]
                for k in range(alen):
                    tok = int(bufs.accepted_tokens[b][k])  # type: ignore[index]
                    row_toks[k] = tok
                    last_tok = tok
                    if self.eos_token_id >= 0 and tok == self.eos_token_id:
                        stop_mask |= STOP_EOS
                slot_tokens.append(row_toks)
                slot_lens.append(alen)

                new_seq = int(bufs.seq_lens[b]) + alen  # type: ignore[index]
                new_kv = int(bufs.kv_write_ptr[b]) + alen  # type: ignore[index]
                new_gen = int(bufs.generated_counts[b]) + alen  # type: ignore[index]

                bufs.seq_lens[b] = new_seq  # type: ignore[index]
                bufs.positions[b] = new_seq  # type: ignore[index]
                bufs.kv_write_ptr[b] = new_kv  # type: ignore[index]
                bufs.anchor_tokens[b] = last_tok  # type: ignore[index]
                bufs.generated_counts[b] = new_gen  # type: ignore[index]

                if new_seq > max_seq:
                    max_seq = new_seq
                max_new = int(bufs.max_new_tokens[b])  # type: ignore[index]
                if max_new > 0 and new_gen >= max_new:
                    stop_mask |= STOP_MAX_TOKENS
                if self.max_total_tokens > 0 and new_seq >= self.max_total_tokens:
                    stop_mask |= STOP_MAX_TOKENS
                cap_b = int(bufs.kv_page_capacity[b])  # type: ignore[index]
                if cap_b > 0 and (new_kv + self.max_draft_len) > cap_b:
                    stop_mask |= STOP_PAGE_BOUNDARY

            if round_idx + 1 >= eff_rounds:
                stop_mask |= STOP_MAX_ROUNDS

            bucket = select_bastion_switch_bucket_ref(
                float(bufs.spine_conf[0]),  # type: ignore[index]
                max_seq,
                int(bufs.suffix_match_len[0]),  # type: ignore[index]
                eff_bs,
                self.num_switch_branches,
                self.policy,
            )
            self._eager_active_bucket = bucket
            self._eager_stop_reason = stop_mask
            self._eager_ring.append((slot_tokens, slot_lens, round_idx, stop_mask, bucket))
            if stop_mask != STOP_NONE:
                break

    def poll_ring(self, last_seq: Optional[int] = None) -> RingPollBatch:
        """Non-blocking poll of committed rounds from the zero-copy pinned ring buffer."""
        seq = self._last_seq if last_seq is None else int(last_seq)
        if self._use_native:
            assert self._exec_id is not None and torch is not None
            toks, lens, rnds, stops, cur_seq, bucket, hdr_stop = (
                torch.ops.blackwell_nvfp4.cond_while_poll_ring(self._exec_id, seq)
            )
            self._last_seq = int(cur_seq)
            return RingPollBatch(
                tokens=toks,
                accept_lens=lens,
                round_indices=rnds,
                stop_masks=stops,
                latest_seq=int(cur_seq),
                active_bucket=int(bucket),
                header_stop_reason=int(hdr_stop),
            )

        cur_seq = len(self._eager_ring)
        new_items = self._eager_ring[seq:cur_seq]
        self._last_seq = cur_seq
        return RingPollBatch(
            tokens=[item[0] for item in new_items],
            accept_lens=[item[1] for item in new_items],
            round_indices=[item[2] for item in new_items],
            stop_masks=[item[3] for item in new_items],
            latest_seq=cur_seq,
            active_bucket=self._eager_active_bucket,
            header_stop_reason=self._eager_stop_reason,
        )

    def decode_round(
        self,
        *,
        max_rounds: Optional[int] = None,
        bs: Optional[int] = None,
        on_round_committed: Optional[Callable[[RingPollBatch], None]] = None,
    ) -> RingPollBatch:
        """SGLang `DFlashWorkerV2._megakernel_dflash_runtime` & vLLM V1 adapter entrypoint."""
        self.launch(max_rounds=max_rounds, bs=bs)
        if self._use_native and torch is not None:
            if on_round_committed is not None:
                # Stream rounds mid-flight until stop_mask != STOP_NONE or round-0 pre-stop.
                while True:
                    batch = self.poll_ring()
                    if batch.num_rounds > 0:
                        on_round_committed(batch)
                    if batch.stopped:
                        return batch
            torch.cuda.current_stream(torch.device("cuda", self._dev_idx)).synchronize()
            return self.poll_ring()

        batch = self.poll_ring()
        if on_round_committed is not None and batch.num_rounds > 0:
            on_round_committed(batch)
        return batch


class SGLangCondWhileAdapter:
    """Steady-state SGLang DFlashWorkerV2 adapter over `CondWhileRunner` + `PinnedTokenRing`.

    Owns per-`bs` captured `CondWhileRunner` instances and fixed-address device
    state buffers (`CondWhileDeviceBuffers`). Enforces KV page-table boundaries
    via `kv_page_capacity` so a multi-round `While` launch stops cleanly on GPU
    before exhausting pre-reserved KV slots, and stops immediately on EOS or
    `max_new_tokens` / `max_total_tokens`.
    """

    def __init__(
        self,
        *,
        max_rounds: int = 4,
        max_bs: int = 16,
        max_k: int = 16,
        eos_token_id: int = -1,
        max_total_tokens: int = 0,
        num_switch_branches: int = 0,
        policy: Optional[BastionSwitchPolicy] = None,
        device: Optional[Union[int, str, "torch.device"]] = None,
        force_eager_fallback: bool = False,
    ) -> None:
        self.max_rounds = max(1, min(64, int(max_rounds)))
        self.max_bs = max(1, min(16, int(max_bs)))
        self.max_k = max(1, min(32, int(max_k)))
        self.eos_token_id = int(eos_token_id)
        self.max_total_tokens = int(max_total_tokens)
        self.num_switch_branches = int(num_switch_branches)
        self.policy = policy or BastionSwitchPolicy()
        self.device = device
        self.force_eager_fallback = bool(force_eager_fallback)
        self._runners: Dict[int, CondWhileRunner] = {}
        self._buffers: Dict[int, CondWhileDeviceBuffers] = {}
        self._step_calls: int = 0
        self._total_rounds: int = 0

    @property
    def captured_batch_sizes(self) -> Tuple[int, ...]:
        return tuple(sorted(self._runners.keys()))

    @property
    def stats(self) -> Dict[str, int]:
        return {
            "step_calls": self._step_calls,
            "total_rounds": self._total_rounds,
            "captured_bs_count": len(self._runners),
        }

    def allocate_buffers(self, bs: int) -> CondWhileDeviceBuffers:
        """Allocate fixed-address device tensors for batch size `bs`."""
        if torch is None:
            raise RuntimeError("PyTorch is required for SGLangCondWhileAdapter")
        eff_bs = int(bs)
        dev = (
            torch.device("cpu")
            if self.force_eager_fallback or not torch.cuda.is_available()
            else (
                torch.device(self.device)
                if self.device is not None
                else torch.device("cuda", torch.cuda.current_device())
            )
        )
        return CondWhileDeviceBuffers(
            accepted_tokens=torch.zeros((eff_bs, self.max_k), dtype=torch.int32, device=dev),
            accept_lens=torch.zeros((eff_bs,), dtype=torch.int32, device=dev),
            seq_lens=torch.zeros((eff_bs,), dtype=torch.int32, device=dev),
            positions=torch.zeros((eff_bs,), dtype=torch.int32, device=dev),
            kv_write_ptr=torch.zeros((eff_bs,), dtype=torch.int32, device=dev),
            anchor_tokens=torch.zeros((eff_bs,), dtype=torch.int32, device=dev),
            generated_counts=torch.zeros((eff_bs,), dtype=torch.int32, device=dev),
            max_new_tokens=torch.zeros((eff_bs,), dtype=torch.int32, device=dev),
            kv_page_capacity=torch.zeros((eff_bs,), dtype=torch.int32, device=dev),
            spine_conf=torch.zeros((1,), dtype=torch.float32, device=dev),
            suffix_match_len=torch.zeros((1,), dtype=torch.int32, device=dev),
        )

    def capture_for_bs(
        self,
        bs: int,
        body_fn: Callable[[CondWhileDeviceBuffers], None],
        *,
        bufs: Optional[CondWhileDeviceBuffers] = None,
        branch_fns: Optional[Sequence[Callable[[CondWhileDeviceBuffers], None]]] = None,
        stream: Optional[object] = None,
    ) -> CondWhileRunner:
        """Capture a steady-state `CondWhileRunner` for fixed batch size `bs`."""
        eff_bs = int(bs)
        if eff_bs < 1 or eff_bs > self.max_bs:
            raise ValueError(f"bs={eff_bs} must be in [1, max_bs={self.max_bs}]")
        state = bufs if bufs is not None else self.allocate_buffers(eff_bs)
        n_branches = len(branch_fns) if branch_fns is not None else self.num_switch_branches
        runner = CondWhileRunner(
            max_rounds=self.max_rounds,
            max_bs=eff_bs,
            max_k=self.max_k,
            num_switch_branches=n_branches,
            eos_token_id=self.eos_token_id,
            max_total_tokens=self.max_total_tokens,
            max_draft_len=self.max_k,
            policy=self.policy,
            device=self.device,
            force_eager_fallback=self.force_eager_fallback,
        )
        if n_branches > 0:
            if branch_fns is None or len(branch_fns) != n_branches:
                raise ValueError(
                    f"Expected {n_branches} branch_fns for Switch capture, got {branch_fns}"
                )
            runner.capture_switch_branches(
                [lambda fn=fn: fn(state) for fn in branch_fns],
                state,
                bs=eff_bs,
                stream=stream,
            )
        else:
            runner.capture_single_body(
                lambda: body_fn(state),
                state,
                bs=eff_bs,
                stream=stream,
            )
        old = self._runners.get(eff_bs)
        if old is not None:
            old.close()
        self._runners[eff_bs] = runner
        self._buffers[eff_bs] = state
        return runner

    def get_buffers(self, bs: int) -> Optional[CondWhileDeviceBuffers]:
        return self._buffers.get(int(bs))

    def has_bs(self, bs: int) -> bool:
        runner = self._runners.get(int(bs))
        return runner is not None and runner.is_captured

    def execute_rounds(
        self,
        bs: int,
        *,
        max_rounds: Optional[int] = None,
        on_round_committed: Optional[Callable[[RingPollBatch], None]] = None,
    ) -> RingPollBatch:
        """Execute up to `max_rounds` captured speculative rounds and return ring batch."""
        runner = self._runners.get(int(bs))
        if runner is None or not runner.is_captured:
            raise RuntimeError(f"No captured CondWhileRunner for bs={bs}")
        eff_rounds = self.max_rounds if max_rounds is None else min(self.max_rounds, int(max_rounds))
        res = runner.decode_round(
            max_rounds=eff_rounds,
            bs=int(bs),
            on_round_committed=on_round_committed,
        )
        self._step_calls += 1
        self._total_rounds += int(res.num_rounds)
        return res

    def close(self) -> None:
        for runner in self._runners.values():
            runner.close()
        self._runners.clear()
        self._buffers.clear()
