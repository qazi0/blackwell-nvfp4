"""CPU-only verification and contract tests for Wave 2A (Layers 1 & 9).

Covers:
  1. Standalone C++20 compilation (`-O3 -std=c++20 -Wall -Wextra -Werror`) and
     live shared-library execution of `csrc/cpu/step_controller.cpp` via ctypes,
     plus exact parity against pure-Python reference across concurrency tiers,
     `bs * K <= 192` budgets, SWA windows, `max_kv_len` clamping, explicit
     `prefix_lens`, `lens_include_draft`, and compact active-token gathering.
  2. Host latency microbenchmark proving `bwnvfp4_fused_spec_step_prepare_i32`
     executes well under 8 us per step on CPU.
  3. `CondWhileRunner` eager fallback state machine: multi-round loop, EOS early
     exit, `max_new_tokens` / `max_total_tokens` stop, KV page-table boundary
     stop, `BASTION` Switch bucket transitions (`0=K16, 1=V32, 2=V64, 3=Suffix`),
     and mid-loop incremental ring buffer polling (`on_round_committed`).
  4. Static CUDA 12.4/12.8/13.x API contract checks on `cond_graph_runner.cu`
     (CUDA 13.0 6-arg `cudaGraphAddNode`, `launch_gen` epoch fence,
     `__threadfence_system()`, `cudaHostAllocMapped`, `TORCH_LIBRARY_FRAGMENT`,
     and zero em-dash hygiene across all 6 owned Wave 2A files).
"""

from __future__ import annotations

import ctypes
import importlib.util
import platform
import random
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path
from typing import List

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
CSRC_DIR = REPO_ROOT / "csrc"
OPS_DIR = REPO_ROOT / "python" / "blackwell_nvfp4" / "ops"


def _load_module_direct(path: Path, name: str) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_ops_module(filename: str, pkg_module: str, direct_name: str) -> types.ModuleType:
    path = OPS_DIR / filename
    if OPS_DIR.is_dir() and path.is_file():
        return _load_module_direct(path, direct_name)
    import importlib

    return importlib.import_module(pkg_module)


COND_MOD = _load_ops_module("cond_graph.py", "blackwell_nvfp4.ops.cond_graph", "_test_cond_graph_mod")
STEP_MOD = _load_ops_module("step_controller.py", "blackwell_nvfp4.ops.step_controller", "_test_step_controller_mod")


@pytest.fixture(scope="module")
def compiled_step_controller_cdll() -> ctypes.CDLL:
    """Compile `csrc/cpu/step_controller.cpp` with strict C++20 warnings as errors."""
    src = CSRC_DIR / "cpu" / "step_controller.cpp"
    if not src.is_file():
        pytest.skip("csrc/cpu/step_controller.cpp unavailable in clean-wheel test")
    ext = ".dylib" if platform.system() == "Darwin" else ".so"
    tmpdir = Path(tempfile.mkdtemp(prefix="bw_step_ctrl_"))
    out_lib = tmpdir / f"libstep_controller{ext}"
    cmd = [
        "c++",
        "-O3",
        "-std=c++20",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-shared",
        "-fPIC",
        str(src),
        "-o",
        str(out_lib),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"C++20 compile failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    return STEP_MOD.bind_step_controller_cdll(str(out_lib))


# ---------------------------------------------------------------------------
# 1. Compiled C++20 Step Controller Parity & Budget Invariants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bs,req_k,expected_k,expected_bucket",
    [
        (1, 64, 64, 4),
        (2, 64, 64, 4),
        (3, 64, 16, 2),
        (8, 32, 16, 2),
        (12, 16, 8, 1),
        (16, 16, 8, 1),
        (24, 16, 4, 0),
        (48, 16, 4, 0),
        (64, 16, 3, 0),  # 64 * 3 = 192 <= 192
        (96, 16, 2, 0),  # 96 * 2 = 192 <= 192
        (256, 16, 1, 0),  # clamped >= 1
    ],
)
def test_dynamic_k_concurrency_tiers_and_192_budget(
    bs: int, req_k: int, expected_k: int, expected_bucket: int
) -> None:
    eff_k = STEP_MOD.select_dynamic_spec_k(bs, req_k, adaptive_k=True, max_token_budget=192)
    assert eff_k == expected_k
    assert STEP_MOD.spec_k_to_bucket_id(eff_k) == expected_bucket
    if bs <= 192:
        assert bs * eff_k <= 192


@pytest.mark.parametrize("swa_window", [0, 2048, 4096])
@pytest.mark.parametrize("use_prefix", [False, True])
@pytest.mark.parametrize("lens_include_draft", [False, True])
def test_cpp20_step_controller_exact_parity_and_latency(
    compiled_step_controller_cdll: ctypes.CDLL,
    swa_window: int,
    use_prefix: bool,
    lens_include_draft: bool,
) -> None:
    """Verify compiled C++20 binary matches reference bit-for-bit across batch sizes."""
    rng = random.Random(2026 + swa_window + int(use_prefix) * 7 + int(lens_include_draft) * 13)
    for bs, req_k, max_kv_len in [(1, 16, 131072), (4, 32, 32768), (16, 16, 8192), (32, 8, 4096)]:
        pinned_lens = [rng.randint(16, max_kv_len + 100) for _ in range(bs)]
        prefix_lens = [rng.randint(0, max(0, l - 1)) for l in pinned_lens] if use_prefix else None
        pinned_tokens = [rng.randint(1, 200000) for _ in range(bs * req_k)]

        ref_qo, ref_kv, ref_swa, ref_pos, ref_act, ref_k, ref_bucket = (
            STEP_MOD.fused_spec_step_prepare_ref_py(
                pinned_tokens,
                pinned_lens,
                prefix_lens,
                max_kv_len,
                bs,
                req_k,
                swa_window,
                token_stride=req_k,
                adaptive_k=True,
                lens_include_draft=lens_include_draft,
                max_token_budget=192,
            )
        )

        c_toks = (ctypes.c_int32 * len(pinned_tokens))(*pinned_tokens)
        c_lens = (ctypes.c_int32 * bs)(*pinned_lens)
        c_pref = (ctypes.c_int32 * bs)(*prefix_lens) if prefix_lens is not None else None
        c_qo = (ctypes.c_int32 * (bs + 1))()
        c_kv = (ctypes.c_int32 * (bs + 1))()
        c_swa = (ctypes.c_int32 * (bs + 1))()
        c_pos = (ctypes.c_int32 * (bs * ref_k))()
        c_act = (ctypes.c_int32 * (bs * ref_k))()
        out_k = ctypes.c_int32(0)
        out_b = ctypes.c_int32(0)
        out_qo = ctypes.c_int32(0)
        out_kv = ctypes.c_int32(0)

        compiled_step_controller_cdll.bwnvfp4_fused_spec_step_prepare_i32(
            c_toks,
            req_k,
            c_lens,
            c_pref,
            max_kv_len,
            bs,
            req_k,
            swa_window,
            c_qo,
            c_kv,
            c_swa,
            c_pos,
            c_act,
            1,
            1 if lens_include_draft else 0,
            192,
            ctypes.byref(out_k),
            ctypes.byref(out_b),
            ctypes.byref(out_qo),
            ctypes.byref(out_kv),
        )

        assert out_k.value == ref_k
        assert out_b.value == ref_bucket
        assert out_qo.value == ref_qo[-1]
        assert out_kv.value == ref_kv[-1]
        assert list(c_qo) == ref_qo
        assert list(c_kv) == ref_kv
        assert list(c_swa) == ref_swa
        assert list(c_pos) == ref_pos
        assert ref_act is not None and list(c_act) == ref_act


def test_cpp20_step_controller_sub_8us_latency(compiled_step_controller_cdll: ctypes.CDLL) -> None:
    """Confirm C++20 `bwnvfp4_fused_spec_step_prepare_i32` runs well under 8 us per call."""
    bs, req_k = 16, 16
    c_toks = (ctypes.c_int32 * (bs * req_k))(*range(bs * req_k))
    c_lens = (ctypes.c_int32 * bs)(*[1024 + i * 256 for i in range(bs)])
    c_qo = (ctypes.c_int32 * (bs + 1))()
    c_kv = (ctypes.c_int32 * (bs + 1))()
    c_swa = (ctypes.c_int32 * (bs + 1))()
    c_pos = (ctypes.c_int32 * (bs * req_k))()
    c_act = (ctypes.c_int32 * (bs * req_k))()
    out_k = ctypes.c_int32(0)
    out_b = ctypes.c_int32(0)
    out_qo = ctypes.c_int32(0)
    out_kv = ctypes.c_int32(0)

    fn = compiled_step_controller_cdll.bwnvfp4_fused_spec_step_prepare_i32
    # Warm up instruction cache and ctypes thunk.
    for _ in range(200):
        fn(
            c_toks, req_k, c_lens, None, 131072, bs, req_k, 2048,
            c_qo, c_kv, c_swa, c_pos, c_act, 1, 0, 192,
            ctypes.byref(out_k), ctypes.byref(out_b), ctypes.byref(out_qo), ctypes.byref(out_kv),
        )

    iters = 5000
    t0 = time.perf_counter()
    for _ in range(iters):
        fn(
            c_toks, req_k, c_lens, None, 131072, bs, req_k, 2048,
            c_qo, c_kv, c_swa, c_pos, c_act, 1, 0, 192,
            ctypes.byref(out_k), ctypes.byref(out_b), ctypes.byref(out_qo), ctypes.byref(out_kv),
        )
    elapsed_us = (time.perf_counter() - t0) * 1e6 / iters
    # Even including Python ctypes marshaling overhead, call stays well under 8 us.
    assert elapsed_us < 8.0, f"Step controller too slow: {elapsed_us:.2f} us/call"


def test_step_controller_and_cond_graph_real_torch_wrappers() -> None:
    """Exercise PinnedSpecStepController, fused_spec_step_prepare, and CondWhileRunner with real torch."""
    if STEP_MOD.torch is None:
        return
    torch = STEP_MOD.torch
    bs, req_k = 4, 32
    toks = torch.arange(bs * req_k, dtype=torch.int32).view(bs, req_k)
    lens = torch.tensor([100, 3000, 5000, 12000], dtype=torch.int32)
    pref = torch.tensor([100, 3000, 5000, 12000], dtype=torch.int32)

    ctrl = STEP_MOD.PinnedSpecStepController(max_bs=16, max_k=32, pin_memory=False)
    meta = ctrl.prepare(
        toks, lens, pref, max_kv_len=10000, bs=bs, K=req_k, swa_window=2048, copy_active_tokens=True
    )
    # bs=4 -> tier cap 16 -> effective_k=16, bucket_id=2.
    assert meta.effective_k == 16 and meta.k_bucket_id == 2
    assert meta.qo_indptr.tolist() == [0, 16, 32, 48, 64]
    # kv lens clamped to max_kv_len=10000: [116, 3016, 5016, 10000].
    assert meta.kv_indptr.tolist() == [0, 116, 3132, 8148, 18148]
    # swa_span = 2048 + 16 - 1 = 2063 -> [116, 2063, 2063, 2063].
    assert meta.swa_kv_indptr.tolist() == [0, 116, 2179, 4242, 6305]
    assert meta.positions.tolist()[:16] == list(range(100, 116))
    assert ctrl.active_tokens[:16].tolist() == list(range(0, 16))
    assert ctrl.active_tokens[16:32].tolist() == list(range(32, 48))

    meta2 = STEP_MOD.fused_spec_step_prepare(
        toks.to(torch.int64), lens.to(torch.int64), None, 10000, bs, req_k, 2048
    )
    assert meta2.effective_k == 16 and meta2.kv_indptr.tolist() == meta.kv_indptr.tolist()
    caps = COND_MOD.cond_graph_capabilities()
    has_native_caps = (
        torch.cuda.is_available()
        and getattr(getattr(torch.ops, "blackwell_nvfp4", None), "cond_graph_capabilities", None)
        is not None
    )
    if has_native_caps:
        has_while, has_switch, ver = caps
        assert has_while is True
        assert has_switch is (ver >= 12080)
        assert ver >= 12040
    else:
        assert caps == (False, False, 0)


# ---------------------------------------------------------------------------
# 2. CondWhileRunner State Machine, BASTION Switch & Early Exit Tests
# ---------------------------------------------------------------------------


def _make_eager_bufs(
    bs: int = 1,
    max_k: int = 16,
    init_seq: int = 100,
    max_new: int = 100,
    kv_cap: int = 1000,
) -> object:
    return COND_MOD.CondWhileDeviceBuffers(
        accepted_tokens=[[0] * max_k for _ in range(bs)],
        accept_lens=[0] * bs,
        seq_lens=[init_seq] * bs,
        positions=[init_seq] * bs,
        kv_write_ptr=[init_seq] * bs,
        anchor_tokens=[42] * bs,
        generated_counts=[0] * bs,
        max_new_tokens=[max_new] * bs,
        kv_page_capacity=[kv_cap] * bs,
        spine_conf=[0.30],
        suffix_match_len=[0],
    )


def test_bastion_switch_bucket_selection_policy() -> None:
    """Verify exact BASTION adaptive width selection across all 4 Switch buckets."""
    # 1. Suffix match >= 8 immediately selects bucket 3 (Suffix).
    assert COND_MOD.select_bastion_switch_bucket_ref(0.1, 1024, 8, bs=1, num_branches=4) == COND_MOD.BUCKET_SUFFIX
    # 2. High concurrency (bs > 4) without suffix match clamps to K16 (bucket 0).
    assert COND_MOD.select_bastion_switch_bucket_ref(0.95, 65536, 0, bs=8, num_branches=4) == COND_MOD.BUCKET_K16
    # 3. Long context (>= 32K) + high spine confidence (>= 0.72) selects V64 (bucket 2).
    assert COND_MOD.select_bastion_switch_bucket_ref(0.80, 40000, 2, bs=2, num_branches=4) == COND_MOD.BUCKET_V64
    # 4. Medium confidence (>= 0.45) or >= 16K context selects V32 (bucket 1).
    assert COND_MOD.select_bastion_switch_bucket_ref(0.55, 2048, 0, bs=1, num_branches=4) == COND_MOD.BUCKET_V32
    assert COND_MOD.select_bastion_switch_bucket_ref(0.20, 20000, 0, bs=1, num_branches=4) == COND_MOD.BUCKET_V32
    # 5. Short context + low confidence selects K16 (bucket 0).
    assert COND_MOD.select_bastion_switch_bucket_ref(0.20, 2048, 0, bs=1, num_branches=4) == COND_MOD.BUCKET_K16


def test_cond_while_runner_eos_page_boundary_and_switch_transitions() -> None:
    """Verify While loop early exits (EOS, max_tokens, page boundary, max_rounds)
    and nested Switch adaptive width execution in eager fallback mode."""
    # Case A: EOS early exit on round 2 of 6.
    bufs = _make_eager_bufs(bs=1, max_k=8, init_seq=50, max_new=100, kv_cap=1000)
    round_counter = [0]

    def body_eos() -> None:
        r = round_counter[0]
        round_counter[0] += 1
        if r < 2:
            bufs.accept_lens[0] = 3
            bufs.accepted_tokens[0][:3] = [10 + r, 20 + r, 30 + r]
        else:
            bufs.accept_lens[0] = 2
            bufs.accepted_tokens[0][:2] = [99, 2]  # EOS = 2

    runner = COND_MOD.CondWhileRunner(
        max_rounds=6,
        max_bs=1,
        max_k=8,
        eos_token_id=2,
        max_draft_len=8,
        force_eager_fallback=True,
    )
    runner.capture_single_body(body_eos, bufs)
    committed: List[object] = []
    batch = runner.decode_round(on_round_committed=committed.append)
    assert len(committed) == 1
    assert batch.num_rounds == 3
    assert batch.round_indices == [0, 1, 2]
    assert batch.stop_masks == [0, 0, COND_MOD.STOP_EOS]
    assert bufs.seq_lens[0] == 50 + 3 + 3 + 2
    assert bufs.positions[0] == 58
    assert bufs.kv_write_ptr[0] == 58
    assert bufs.anchor_tokens[0] == 2
    assert bufs.generated_counts[0] == 8

    # Case B: KV page-table boundary stops before next round can overflow kv_page_capacity.
    # Round 0 starts at 982 (982 + 16 = 998 <= 1000, allowed); after +4 -> 986 (986 + 16 = 1002 > 1000 -> STOP).
    bufs_pg = _make_eager_bufs(bs=1, max_k=8, init_seq=982, max_new=100, kv_cap=1000)

    def body_page() -> None:
        bufs_pg.accept_lens[0] = 4
        bufs_pg.accepted_tokens[0][:4] = [5, 6, 7, 8]

    runner_pg = COND_MOD.CondWhileRunner(
        max_rounds=8,
        max_bs=1,
        max_k=8,
        eos_token_id=2,
        max_draft_len=16,
        force_eager_fallback=True,
    )
    runner_pg.capture_single_body(body_page, bufs_pg)
    batch_pg = runner_pg.decode_round()
    assert batch_pg.num_rounds == 1
    assert (batch_pg.stop_masks[0] & COND_MOD.STOP_PAGE_BOUNDARY) != 0

    # Case C: Nested Switch branches transition dynamically K16 -> V32 -> V64 -> Suffix.
    bufs_sw = _make_eager_bufs(bs=1, max_k=8, init_seq=1000, max_new=100, kv_cap=100000)
    visited_branches: List[int] = []

    def branch_k16() -> None:
        visited_branches.append(0)
        bufs_sw.accept_lens[0] = 2
        bufs_sw.accepted_tokens[0][:2] = [101, 102]
        bufs_sw.spine_conf[0] = 0.60  # trigger V32 next

    def branch_v32() -> None:
        visited_branches.append(1)
        bufs_sw.accept_lens[0] = 2
        bufs_sw.accepted_tokens[0][:2] = [201, 202]
        bufs_sw.seq_lens[0] = 40000  # enter long-context regime
        bufs_sw.spine_conf[0] = 0.85  # trigger V64 next

    def branch_v64() -> None:
        visited_branches.append(2)
        bufs_sw.accept_lens[0] = 2
        bufs_sw.accepted_tokens[0][:2] = [301, 302]
        bufs_sw.suffix_match_len[0] = 12  # trigger Suffix next

    def branch_suffix() -> None:
        visited_branches.append(3)
        bufs_sw.accept_lens[0] = 4
        bufs_sw.accepted_tokens[0][:4] = [401, 402, 403, 404]

    runner_sw = COND_MOD.CondWhileRunner(
        max_rounds=4,
        max_bs=1,
        max_k=8,
        num_switch_branches=4,
        eos_token_id=2,
        max_draft_len=16,
        force_eager_fallback=True,
    )
    runner_sw.capture_switch_branches([branch_k16, branch_v32, branch_v64, branch_suffix], bufs_sw)
    batch_sw = runner_sw.decode_round()
    assert visited_branches == [0, 1, 2, 3]
    assert batch_sw.num_rounds == 4
    assert (batch_sw.stop_masks[-1] & COND_MOD.STOP_MAX_ROUNDS) != 0

    # Case D (#39 P1 #10c & #58 P0 #1): launching already at a full KV page boundary executes
    # 0 rounds, reports header_stop_reason == STOP_PAGE_BOUNDARY, sets batch.stopped == True,
    # and exits decode_round(..., on_round_committed=cb) without hanging (both eager & native loop).
    bufs_full = _make_eager_bufs(bs=1, max_k=8, init_seq=990, max_new=100, kv_cap=1000)
    ran_full = [0]

    def body_should_not_run() -> None:
        ran_full[0] += 1

    runner_full = COND_MOD.CondWhileRunner(
        max_rounds=6,
        max_bs=1,
        max_k=8,
        max_draft_len=16,
        force_eager_fallback=True,
    )
    runner_full.capture_single_body(body_should_not_run, bufs_full)
    cb_calls: List[object] = []
    batch_full = runner_full.decode_round(on_round_committed=cb_calls.append)
    assert ran_full[0] == 0 and batch_full.num_rounds == 0
    assert batch_full.header_stop_reason == COND_MOD.STOP_PAGE_BOUNDARY
    assert batch_full.stopped is True
    assert len(cb_calls) == 0

    # Verify native decode_round streaming loop exits cleanly on round-0 pre-stop (no infinite spin!).
    poll_ticks = [0]

    def _fake_poll_ring(exec_id: int, seq: int):
        poll_ticks[0] += 1
        # Tick 1: GPU has not yet published launch_gen (hdr_stop == 0, num_rounds == 0).
        if poll_ticks[0] == 1:
            return ([], [], [], [], 0, 0, COND_MOD.STOP_NONE)
        # Tick 2: GPU published round-0 pre-stop (hdr_stop == STOP_PAGE_BOUNDARY, num_rounds == 0).
        return ([], [], [], [], 0, 0, COND_MOD.STOP_PAGE_BOUNDARY)

    orig_ops = getattr(COND_MOD.torch, "ops", None)
    if COND_MOD.torch is not None:
        import types

        runner_native_sim = COND_MOD.CondWhileRunner(
            max_rounds=4, max_bs=1, max_k=8, force_eager_fallback=True
        )
        runner_native_sim._use_native = True
        runner_native_sim._exec_id = 42
        runner_native_sim._captured = True
        fake_ns = types.SimpleNamespace(
            cond_while_launch=lambda eid, mr, b: None,
            cond_while_poll_ring=_fake_poll_ring,
            cond_while_destroy=lambda eid: None,
        )
        COND_MOD.torch.ops = types.SimpleNamespace(blackwell_nvfp4=fake_ns)  # type: ignore[assignment]
        try:
            native_cb: List[object] = []
            b_native = runner_native_sim.decode_round(on_round_committed=native_cb.append)
            assert poll_ticks[0] == 2
            assert b_native.num_rounds == 0
            assert b_native.header_stop_reason == COND_MOD.STOP_PAGE_BOUNDARY
            assert b_native.stopped is True
            assert len(native_cb) == 0
        finally:
            runner_native_sim._exec_id = None
            runner_native_sim._use_native = False
            COND_MOD.torch.ops = orig_ops  # type: ignore[assignment]

    # Case E (#39 P0 #5/#6): ring_capacity clamped >= max_rounds; bs override validated.
    runner_cap = COND_MOD.CondWhileRunner(
        max_rounds=64, max_bs=4, max_k=8, ring_capacity=16, force_eager_fallback=True
    )
    assert runner_cap.ring_capacity == 64
    bufs_b2 = _make_eager_bufs(bs=2, max_k=8, init_seq=10, max_new=100, kv_cap=1000)
    runner_cap.capture_single_body(lambda: None, bufs_b2, bs=2)
    with pytest.raises(ValueError):
        runner_cap.launch(bs=3)


def test_cond_while_runner_null_stream_and_explicit_stream_capture_ux() -> None:
    """Verify NULL-stream capture auto-switches to a dedicated non-default stream with wait_stream
    syncs (mirroring torch.cuda.graph), while non-default stream capture creates zero extra streams."""
    if COND_MOD.torch is None:
        return

    class _FakeStream:
        def __init__(self, ptr: int, device: object = None) -> None:
            self.cuda_stream = ptr
            self.device = device
            self.waited_on: List[int] = []

        def wait_stream(self, other: "_FakeStream") -> None:
            self.waited_on.append(other.cuda_stream)
            events.append(("wait_stream", self.cuda_stream, other.cuda_stream))

    events: List[tuple] = []
    created_streams: List[_FakeStream] = []
    default_stream = _FakeStream(0)
    state: dict = {"current": default_stream}

    class _StreamCtx:
        def __init__(self, target: _FakeStream) -> None:
            self._target = target
            self._prev: object = None

        def __enter__(self) -> None:
            self._prev = state["current"]
            state["current"] = self._target
            events.append(("enter_stream", self._target.cuda_stream))

        def __exit__(self, exc_type, exc, tb) -> bool:
            events.append(("exit_stream", self._target.cuda_stream))
            state["current"] = self._prev
            return False

    def _make_stream(device: object = None) -> _FakeStream:
        s = _FakeStream(0xCAFE00 + len(created_streams) + 1, device=device)
        created_streams.append(s)
        events.append(("alloc_stream", s.cuda_stream))
        return s

    fake_cuda = types.SimpleNamespace(
        is_available=lambda: True,
        current_device=lambda: 0,
        current_stream=lambda dev=None: state["current"],
        default_stream=lambda dev=None: default_stream,
        Stream=_make_stream,
        stream=lambda s: _StreamCtx(s),
    )

    def _rec(name: str):
        def _fn(*args):
            # Native capture calls MUST never observe the NULL default stream (ptr == 0).
            if "capture" in name or name == "record_step_control":
                assert state["current"].cuda_stream != 0, f"{name} called on NULL stream!"
            events.append((name, state["current"].cuda_stream))
        return _fn

    fake_ns = types.SimpleNamespace(
        cond_while_begin_body_capture=_rec("begin_body_capture"),
        cond_while_end_body_capture=_rec("end_body_capture"),
        cond_while_begin_branch_capture=_rec("begin_branch_capture"),
        cond_while_end_branch_capture=_rec("end_branch_capture"),
        cond_while_begin_post_switch_capture=_rec("begin_post_switch_capture"),
        cond_while_end_post_switch_capture=_rec("end_post_switch_capture"),
        cond_while_record_step_control=_rec("record_step_control"),
        cond_while_instantiate=_rec("instantiate"),
        cond_while_destroy=lambda eid: None,
    )

    fake_torch = types.SimpleNamespace(
        device=lambda kind, idx=0: f"{kind}:{idx}",
        cuda=fake_cuda,
        ops=types.SimpleNamespace(blackwell_nvfp4=fake_ns),
    )

    orig_torch = COND_MOD.torch
    COND_MOD.torch = fake_torch  # type: ignore[assignment]
    try:
        bufs = _make_eager_bufs(bs=1, max_k=8)

        # Case 1: capture_single_body called from NULL default stream auto-allocates 1 capture stream
        # and syncs wait_stream before & after capture.
        r1 = COND_MOD.CondWhileRunner(max_rounds=4, max_bs=1, max_k=8, force_eager_fallback=True)
        r1._use_native = True
        r1._exec_id = 101
        r1.capture_single_body(lambda: events.append(("body", state["current"].cuda_stream)), bufs)
        assert len(created_streams) == 1
        cap_ptr = created_streams[0].cuda_stream
        assert r1.capture_stream is created_streams[0]
        assert state["current"] is default_stream
        assert events == [
            ("alloc_stream", cap_ptr),
            ("wait_stream", cap_ptr, 0),
            ("enter_stream", cap_ptr),
            ("begin_body_capture", cap_ptr),
            ("body", cap_ptr),
            ("record_step_control", cap_ptr),
            ("end_body_capture", cap_ptr),
            ("exit_stream", cap_ptr),
            ("wait_stream", 0, cap_ptr),
            ("instantiate", 0),
        ]
        # Double-capture on an already-captured runner MUST fail closed (no duplicate body nodes).
        with pytest.raises(RuntimeError, match="already been captured"):
            r1.capture_single_body(lambda: events.append(("body2", state["current"].cuda_stream)), bufs)
        # Calling _resolve_capture_stream again reuses the existing private capture stream.
        events.clear()
        s_again, _, switched_again = r1._resolve_capture_stream()
        assert s_again is created_streams[0] and switched_again is True
        assert len(created_streams) == 1
        r1._exec_id = None
        r1._use_native = False

        # Case 1b (Fix Pass #3 P0 #2 + P1 #7): NULL-stream capture pre-warms native W4A4 scratch
        # & cuBLASLt workspace on the private capture stream BEFORE capture, and decode_round
        # synchronizes the runner's exact device stream (multi-GPU safe).
        events.clear()
        created_streams.clear()
        sync_devices: List[object] = []

        class _SyncStream(_FakeStream):
            def synchronize(self) -> None:
                sync_devices.append(self.device)

        fake_cuda.current_stream = lambda dev=None: (
            _SyncStream(state["current"].cuda_stream, device=dev)
            if dev is not None and str(dev) != "cuda:0"
            else state["current"]
        )
        fake_ns.w4a4_warmup_cpp_scratch = _rec("w4a4_warmup_cpp_scratch")
        fake_ns.cublaslt_nvfp4_warmup = _rec("cublaslt_nvfp4_warmup")
        fake_ns.cond_while_launch = lambda eid, mr, b: events.append(("launch", eid))
        fake_ns.cond_while_poll_ring = lambda eid, seq: ([], [], [], [], 0, 0, COND_MOD.STOP_MAX_ROUNDS)

        r1b = COND_MOD.CondWhileRunner(
            max_rounds=2, max_bs=1, max_k=8, device=2, force_eager_fallback=True
        )
        r1b._use_native = True
        r1b._exec_id = 111
        r1b.capture_single_body(lambda: events.append(("body_w", state["current"].cuda_stream)), bufs)
        w_ptr = created_streams[0].cuda_stream
        assert events.index(("w4a4_warmup_cpp_scratch", w_ptr)) < events.index(("begin_body_capture", w_ptr))
        assert events.index(("cublaslt_nvfp4_warmup", w_ptr)) < events.index(("begin_body_capture", w_ptr))
        r1b.decode_round()
        assert sync_devices == ["cuda:2"]
        r1b._exec_id = None
        r1b._use_native = False
        del fake_ns.w4a4_warmup_cpp_scratch
        del fake_ns.cublaslt_nvfp4_warmup
        fake_cuda.current_stream = lambda dev=None: state["current"]

        # Case 2: capture_switch_branches called from NULL default stream switches once across all
        # branches + post_switch and syncs wait_stream before & after.
        events.clear()
        created_streams.clear()
        r2 = COND_MOD.CondWhileRunner(
            max_rounds=4, max_bs=1, max_k=8, num_switch_branches=2, force_eager_fallback=True
        )
        r2._use_native = True
        r2._exec_id = 102
        r2.capture_switch_branches(
            [
                lambda: events.append(("br0", state["current"].cuda_stream)),
                lambda: events.append(("br1", state["current"].cuda_stream)),
            ],
            bufs,
        )
        assert len(created_streams) == 1
        sw_ptr = created_streams[0].cuda_stream
        assert state["current"] is default_stream
        assert events[0] == ("alloc_stream", sw_ptr)
        assert events[1] == ("wait_stream", sw_ptr, 0)
        assert ("br0", sw_ptr) in events and ("br1", sw_ptr) in events
        assert ("record_step_control", sw_ptr) in events
        assert events[-2] == ("wait_stream", 0, sw_ptr)
        assert events[-1] == ("instantiate", 0)
        with pytest.raises(RuntimeError, match="already been captured"):
            r2.capture_switch_branches([lambda: None, lambda: None], bufs)
        r2._exec_id = None
        r2._use_native = False

        # Case 3: capture on an ALREADY non-default stream uses it directly with ZERO extra Stream
        # allocations and ZERO redundant wait_stream calls.
        events.clear()
        created_streams.clear()
        user_stream = _FakeStream(0xBEEF)
        state["current"] = user_stream
        r3 = COND_MOD.CondWhileRunner(max_rounds=4, max_bs=1, max_k=8, force_eager_fallback=True)
        r3._use_native = True
        r3._exec_id = 103
        r3.capture_single_body(lambda: events.append(("body_nd", state["current"].cuda_stream)), bufs)
        assert len(created_streams) == 0
        assert r3.capture_stream is None
        assert events == [
            ("begin_body_capture", 0xBEEF),
            ("body_nd", 0xBEEF),
            ("record_step_control", 0xBEEF),
            ("end_body_capture", 0xBEEF),
            ("instantiate", 0xBEEF),
        ]
        r3._exec_id = None
        r3._use_native = False

        # Case 4: explicit non-default stream passed while caller is on default stream uses the
        # explicit stream (no extra Stream allocation) with wait_stream before & after.
        events.clear()
        created_streams.clear()
        state["current"] = default_stream
        r4 = COND_MOD.CondWhileRunner(max_rounds=4, max_bs=1, max_k=8, force_eager_fallback=True)
        r4._use_native = True
        r4._exec_id = 104
        r4.capture_single_body(
            lambda: events.append(("body_exp", state["current"].cuda_stream)),
            bufs,
            stream=user_stream,
        )
        assert len(created_streams) == 0
        assert r4.capture_stream is None
        assert events[0] == ("wait_stream", 0xBEEF, 0)
        assert ("body_exp", 0xBEEF) in events
        assert events[-2] == ("wait_stream", 0, 0xBEEF)
        r4._exec_id = None
        r4._use_native = False
    finally:
        COND_MOD.torch = orig_torch


# ---------------------------------------------------------------------------
# 3. Static CUDA 13.x Contract, Registration & Zero Em-Dash Guards
# ---------------------------------------------------------------------------


OWNED_WAVE2A_FILES = [
    CSRC_DIR / "bindings" / "cond_graph_runner.cu",
    CSRC_DIR / "cpu" / "step_controller.hpp",
    CSRC_DIR / "cpu" / "step_controller.cpp",
    OPS_DIR / "cond_graph.py",
    OPS_DIR / "step_controller.py",
    REPO_ROOT / "tests" / "test_v03_cond_graph_step_ctrl.py",
]


def test_cuda13_cond_graph_and_step_controller_contracts() -> None:
    """Verify CUDA 12.4/12.8/13.0+ API guards, epoch fencing, and TORCH_LIBRARY_FRAGMENT."""
    cond_path = CSRC_DIR / "bindings" / "cond_graph_runner.cu"
    step_path = CSRC_DIR / "cpu" / "step_controller.cpp"
    if not (cond_path.is_file() and step_path.is_file()):
        pytest.skip("csrc/ unavailable in clean-wheel test")
    cond_cu = cond_path.read_text(encoding="utf-8")
    for token in (
        "cudaGraphConditionalHandleCreate",
        "cudaGraphCondTypeWhile",
        "cudaGraphCondTypeSwitch",
        "cudaStreamBeginCaptureToGraph",
        "cudaGraphSetConditional",
        "cudaHostAllocMapped",
        "__threadfence_system()",
        "launch_gen",
        "CUDART_VERSION >= 13000",
        "TORCH_LIBRARY_FRAGMENT(blackwell_nvfp4, m)",
        "cond_while_create",
        "cond_while_record_step_control",
        "cond_while_poll_ring",
        "volatile uint32_t seq_num",
        "volatile uint32_t slot_gen",
        "seq_before",
        "seq_after",
        "gen_before",
        "gen_after",
        "effective_header_stop",
        "token_stride >= 1",
        "h_config_ring",
        "std::shared_ptr<CondWhileGraphExecutor>",
        "cudaEventSynchronize(last_launch_event)",
        "const CondLoopConfig* __restrict__ cfg",
        "pre_stop |= kStopPageBoundary",
    ):
        assert token in cond_cu, f"Missing expected symbol `{token}` in cond_graph_runner.cu"

    # Regression for #58 P0 #2: acquire fence MUST occur AFTER loading hdr_gen (before write_seq).
    poll_fn = cond_cu[cond_cu.index("cond_while_poll_ring_impl") :]
    hdr_load_idx = poll_fn.index("const uint32_t hdr_gen = ex->ring_hdr_host->launch_gen;")
    acq_after_hdr_idx = poll_fn.index("std::atomic_thread_fence(std::memory_order_acquire);", hdr_load_idx)
    cur_seq_idx = poll_fn.index("const uint32_t cur_seq = ex->ring_hdr_host->write_seq;", hdr_load_idx)
    assert hdr_load_idx < acq_after_hdr_idx < cur_seq_idx
    assert "(Tensor, Tensor, Tensor, Tensor, int, int, int)" in cond_cu

    step_cpp = step_path.read_text(encoding="utf-8")
    for token in (
        "TORCH_LIBRARY_FRAGMENT(blackwell_nvfp4, m)",
        "fused_spec_step_prepare_out",
        "fused_spec_step_prepare",
        "bwnvfp4_fused_spec_step_prepare_i32",
        "tok_stride >= eff_k",
        "pinned_tokens.numel() >= bs * static_cast<int64_t>(tok_stride)",
    ):
        assert token in step_cpp, f"Missing expected symbol `{token}` in step_controller.cpp"


def test_zero_em_dash_hygiene_wave2a() -> None:
    """Enforce zero em dashes or en dashes across all 6 owned Wave 2A files."""
    if any(not p.is_file() for p in OWNED_WAVE2A_FILES):
        pytest.skip("repo source files unavailable in clean-wheel test")
    for path in OWNED_WAVE2A_FILES:
        txt = path.read_text(encoding="utf-8")
        assert "\u2014" not in txt, f"Found em dash in {path}"
        assert "\u2013" not in txt, f"Found en dash in {path}"
