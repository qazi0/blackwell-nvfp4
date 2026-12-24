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
        "fused_verify_plan_prepare_out",
        "bwnvfp4_fused_spec_step_prepare_i32",
        "bwnvfp4_fused_verify_plan_prepare_i32",
        "bwnvfp4_fused_verify_plan_prepare_i64",
        "tok_stride >= eff_k",
        "pinned_tokens.numel() >= bs * static_cast<int64_t>(tok_stride)",
    ):
        assert token in step_cpp, f"Missing expected symbol `{token}` in step_controller.cpp"


def test_cpp20_verify_plan_prepare_exact_parity_and_latency(
    compiled_step_controller_cdll: ctypes.CDLL,
) -> None:
    """Verify compiled C++20 verify-plan helper matches reference bit-for-bit and runs < 8 us."""
    rng = random.Random(9001)
    for bs in (0, 1, 2, 8, 16, 32):
        for verify_width in (0, 8, 16, 64, 128, -16):
            for eff_window in (-1, 2047, 4096):
                prefix_lens = [rng.randint(16, 65536) for _ in range(bs)]
                ref_kvl, ref_kvi, ref_pki, ref_max, ref_tot, ref_packed = (
                    STEP_MOD.fused_verify_plan_prepare_ref_py(
                        prefix_lens,
                        bs,
                        verify_width,
                        eff_window,
                        need_kv_indptr=True,
                        need_packed_indptr=True,
                    )
                )

                # Test int32 C-ABI path
                c_p32 = (ctypes.c_int32 * max(1, bs))(*prefix_lens) if bs > 0 else None
                c_kvl = (ctypes.c_int32 * max(1, bs))()
                c_kvi = (ctypes.c_int32 * (bs + 1))()
                c_pki = (ctypes.c_int32 * (bs + 1))()
                o_max = ctypes.c_int32(0)
                o_tot = ctypes.c_int64(0)
                o_pk = ctypes.c_int64(0)
                compiled_step_controller_cdll.bwnvfp4_fused_verify_plan_prepare_i32(
                    c_p32,
                    bs,
                    verify_width,
                    eff_window,
                    c_kvl if bs > 0 else None,
                    c_kvi,
                    c_pki,
                    ctypes.byref(o_max),
                    ctypes.byref(o_tot),
                    ctypes.byref(o_pk),
                )
                assert o_max.value == ref_max
                assert o_tot.value == ref_tot
                assert o_pk.value == ref_packed
                if bs > 0:
                    assert list(c_kvl)[:bs] == ref_kvl
                assert list(c_kvi) == ref_kvi
                assert list(c_pki) == ref_pki

                # Test int64 C-ABI path (matches PyTorch seq_lens_cpu int64 tensors)
                c_p64 = (ctypes.c_int64 * max(1, bs))(*prefix_lens) if bs > 0 else None
                c_kvl64 = (ctypes.c_int32 * max(1, bs))()
                c_kvi64 = (ctypes.c_int32 * (bs + 1))()
                c_pki64 = (ctypes.c_int32 * (bs + 1))()
                o_max64 = ctypes.c_int32(0)
                o_tot64 = ctypes.c_int64(0)
                o_pk64 = ctypes.c_int64(0)
                compiled_step_controller_cdll.bwnvfp4_fused_verify_plan_prepare_i64(
                    c_p64,
                    bs,
                    verify_width,
                    eff_window,
                    c_kvl64 if bs > 0 else None,
                    c_kvi64,
                    c_pki64,
                    ctypes.byref(o_max64),
                    ctypes.byref(o_tot64),
                    ctypes.byref(o_pk64),
                )
                assert o_max64.value == ref_max
                assert o_tot64.value == ref_tot
                assert o_pk64.value == ref_packed
                if bs > 0:
                    assert list(c_kvl64)[:bs] == ref_kvl
                assert list(c_kvi64) == ref_kvi
                assert list(c_pki64) == ref_pki

    # Latency benchmark at bs=16, V=64, SWA=2047
    bs = 16
    c_p64 = (ctypes.c_int64 * bs)(*([6400 + i * 17 for i in range(bs)]))
    c_kvl = (ctypes.c_int32 * bs)()
    c_kvi = (ctypes.c_int32 * (bs + 1))()
    c_pki = (ctypes.c_int32 * (bs + 1))()
    o_max = ctypes.c_int32(0)
    o_tot = ctypes.c_int64(0)
    o_pk = ctypes.c_int64(0)
    iters = 5000
    t0 = time.perf_counter()
    for _ in range(iters):
        compiled_step_controller_cdll.bwnvfp4_fused_verify_plan_prepare_i64(
            c_p64,
            bs,
            64,
            2047,
            c_kvl,
            c_kvi,
            c_pki,
            ctypes.byref(o_max),
            ctypes.byref(o_tot),
            ctypes.byref(o_pk),
        )
    avg_us = ((time.perf_counter() - t0) * 1e6) / iters
    assert avg_us < 8.0, f"C++20 verify-plan prepare too slow: {avg_us:.3f} us/call"


def test_pinned_step_controller_verify_plan_wrapper() -> None:
    """Verify `PinnedSpecStepController.prepare_verify_plan` on int32/int64 tensors."""
    torch = pytest.importorskip("torch")
    ctrl = STEP_MOD.PinnedSpecStepController(max_bs=16, max_k=64, pin_memory=False)
    p_i64 = torch.tensor([1024, 3840, 29000, 128], dtype=torch.int64)
    max_kv, total_kv, packed_total = ctrl.prepare_verify_plan(
        p_i64,
        4,
        64,
        eff_window=2047,
        need_kv_indptr=True,
        need_packed_indptr=True,
    )
    ref_kvl, ref_kvi, ref_pki, ref_max, ref_tot, ref_pk = (
        STEP_MOD.fused_verify_plan_prepare_ref_py(
            p_i64.tolist(),
            4,
            64,
            2047,
            need_kv_indptr=True,
            need_packed_indptr=True,
        )
    )
    assert (max_kv, total_kv, packed_total) == (ref_max, ref_tot, ref_pk)
    assert ctrl.kv_lens[:4].tolist() == ref_kvl
    assert ctrl.kv_indptr[:5].tolist() == ref_kvi
    assert ctrl.packed_indptr[:5].tolist() == ref_pki


def test_sglang_cond_while_adapter_multi_round_and_boundaries() -> None:
    """Verify `SGLangCondWhileAdapter` multi-round loop, EOS stop, and KV page boundary."""
    torch = pytest.importorskip("torch")
    adapter = COND_MOD.SGLangCondWhileAdapter(
        max_rounds=6,
        max_bs=4,
        max_k=8,
        eos_token_id=2,
        max_total_tokens=100,
        force_eager_fallback=True,
    )
    step_counter = {"n": 0}

    def _body(bufs) -> None:
        step_counter["n"] += 1
        r = step_counter["n"]
        bufs.accept_lens[0] = 3
        bufs.accepted_tokens[0, 0] = 100 + r * 10
        bufs.accepted_tokens[0, 1] = 101 + r * 10
        # Emit EOS on round 3 to trigger immediate device stop.
        bufs.accepted_tokens[0, 2] = 2 if r == 3 else (102 + r * 10)

    adapter.capture_for_bs(1, _body)
    assert adapter.has_bs(1)
    assert adapter.captured_batch_sizes == (1,)

    bufs = adapter.get_buffers(1)
    assert bufs is not None
    bufs.seq_lens[0] = 20
    bufs.positions[0] = 20
    bufs.kv_write_ptr[0] = 20
    bufs.anchor_tokens[0] = 42
    bufs.generated_counts[0] = 0
    bufs.max_new_tokens[0] = 50
    bufs.kv_page_capacity[0] = 64

    streamed: List[int] = []
    res = adapter.execute_rounds(
        1,
        max_rounds=6,
        on_round_committed=lambda rb: streamed.append(rb.num_rounds),
    )
    assert res.num_rounds == 3
    assert int(res.stop_masks[-1]) & COND_MOD.STOP_EOS
    assert int(bufs.seq_lens[0]) == 29
    assert int(bufs.anchor_tokens[0]) == 2
    assert streamed == [3]

    # Page boundary guard: if cur_kv + max_k > kv_page_capacity, round-0 pre-stops cleanly.
    step_counter["n"] = 0
    bufs.seq_lens[0] = 60
    bufs.kv_write_ptr[0] = 60
    bufs.kv_page_capacity[0] = 64  # 60 + 8 > 64 -> STOP_PAGE_BOUNDARY
    res2 = adapter.execute_rounds(1, max_rounds=4)
    assert res2.num_rounds == 0
    assert res2.stopped
    assert res2.header_stop_reason & COND_MOD.STOP_PAGE_BOUNDARY
    assert step_counter["n"] == 0
    adapter.close()


def _extract_dflash_worker_helper(func_name: str):
    """Extract a standalone helper function from `dflash_worker_v2.py` without sglang imports."""
    import ast

    path = REPO_ROOT / "sglang_overlays" / "python" / "dflash_worker_v2.py"
    if not path.is_file():
        pytest.skip("sglang_overlays/python/dflash_worker_v2.py unavailable in clean-wheel test")
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    ns: dict = {
        "os": __import__("os"),
        "torch": pytest.importorskip("torch"),
        "List": List,
        "Optional": __import__("typing").Optional,
        "Sequence": __import__("typing").Sequence,
        "Tuple": __import__("typing").Tuple,
    }
    wanted = {func_name}
    if func_name == "_fast_draft_candidates_topk64":
        wanted.add("_fast_draft_lm_head_logits")
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            seg = ast.get_source_segment(src, node)
            assert seg is not None
            exec(compile(seg, str(path), "exec"), ns)
    return ns[func_name]


def test_draft_prefill_swa_tail_cap_and_chunked_early_skip() -> None:
    """Verify lossless SWA draft prefill tail-cap slices and chunked-prefill early-chunk skip."""
    plan_fn = _extract_dflash_worker_helper("_compute_draft_prefill_tail_plan")
    keep_span = 2048  # Muse-Glimmer-1.5 window_left=2047 -> keep_span=2048

    # 1. Single-pass 29K cold prefill keeps only the final 2048 tokens.
    changed, spans, keep_lens = plan_fn([28908], [0], keep_span)
    assert changed is True
    assert spans == [(26860, 28908)]
    assert keep_lens == [2048]

    # 2. 4-chunk 29K prefill (8192+8192+8192+4332): chunks 0..2 skip 100% of draft work!
    req = types.SimpleNamespace(origin_input_ids=list(range(28908)))
    for chunk_prefix in (0, 8192, 16384):
        c_chg, c_spans, c_lens = plan_fn(
            [8192], [chunk_prefix], keep_span, reqs=[req], chunked_req=req
        )
        assert c_chg is True
        assert c_spans == []
        assert c_lens == [0]

    # 3. Partial overlap chunk ending inside the final 2048 window retains exact tail slice.
    c_chg, c_spans, c_lens = plan_fn(
        [7500], [20000], keep_span, reqs=[req], chunked_req=req
    )
    assert c_chg is True
    assert c_spans == [(6860, 7500)]
    assert c_lens == [640]

    # 4. Final chunk (chunked_req=None) trims to exact keep_span.
    c_chg, c_spans, c_lens = plan_fn(
        [4332], [24576], keep_span, reqs=[req], chunked_req=None
    )
    assert c_chg is True
    assert c_spans == [(2284, 4332)]
    assert c_lens == [2048]

    # 5. Multi-request batch mixes short (kept whole) + long (tail-capped).
    changed, spans, keep_lens = plan_fn([500, 5000], [0, 0], keep_span)
    assert changed is True
    assert spans == [(0, 500), (3452, 5500)]
    assert keep_lens == [500, 2048]

    # 6. Short prompt under keep_span stays untouched.
    changed, spans, keep_lens = plan_fn([1024], [0], keep_span)
    assert changed is False
    assert keep_lens == [1024]


def test_fast_draft_lmhead_routing_and_softcap_topk64_contract(monkeypatch) -> None:
    """Verify fast draft lm_head dispatches T4C vs cuBLASLt by M and fuses softcap top-k."""
    import math

    torch = pytest.importorskip("torch")
    fn = _extract_dflash_worker_helper("_fast_draft_candidates_topk64")

    calls: List[str] = []
    vocab_n = 128
    k_dim = 128

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

    def _as_fake_cuda(t: torch.Tensor) -> torch.Tensor:
        return t.as_subclass(_FakeCudaTensor)

    def _fake_cublaslt_runner(x, w_fp4, ws_swiz, w_gs, *, min_m=1):
        calls.append(f"cublaslt:M={x.shape[0]}:min_m={min_m}")
        out = torch.arange(vocab_n, dtype=torch.bfloat16).unsqueeze(0).expand(x.shape[0], -1).clone()
        return _as_fake_cuda(out)

    fake_t4c_mod = types.ModuleType("sglang.srt.models.muse_sm120_t4c")

    def _fake_t4c(x, w_fp4, w_sf, w_gs):
        calls.append(f"t4c:M={x.shape[0]}")
        out = torch.arange(vocab_n, dtype=torch.bfloat16).unsqueeze(0).expand(x.shape[0], -1).clone()
        return _as_fake_cuda(out)

    fake_t4c_mod.run_t4c_w4a16 = _fake_t4c
    monkeypatch.setitem(sys.modules, "sglang.srt.models.muse_sm120_t4c", fake_t4c_mod)

    recorded_topk: List[Tuple[float, float]] = []

    def _fake_topk64_out(logits, softcap, logit_scale, tv, ti32, am):
        recorded_topk.append((float(softcap), float(logit_scale)))
        m_rows = logits.shape[0]
        for r in range(m_rows):
            for c in range(64):
                vid = vocab_n - 1 - c
                ti32[r, c] = vid
                scaled = float(vid) * float(logit_scale)
                tv[r, c] = float(softcap) * math.tanh(scaled / float(softcap)) if softcap > 0 else scaled
            am[r] = vocab_n - 1

    fake_ns = types.SimpleNamespace(
        w4a16_gemm=lambda *a, **kw: None,
        logit_softcap_topk64_out=_fake_topk64_out,
    )
    monkeypatch.setattr(torch.ops, "blackwell_nvfp4", fake_ns, raising=False)
    monkeypatch.setenv("BLACKWELL_NVFP4_FAST_DRAFT_LMHEAD", "1")
    monkeypatch.setenv("BLACKWELL_NVFP4_DRAFT_LMHEAD_BACKEND", "auto")
    monkeypatch.setenv("BLACKWELL_NVFP4_DRAFT_LMHEAD_CUBLASLT_MIN_M", "33")

    lm_head = types.SimpleNamespace(
        bias=None,
        tp_size=1,
        org_vocab_size=vocab_n,
        shard_indices=None,
        _t4b_w=torch.zeros((vocab_n, k_dim // 2), dtype=torch.uint8),
        _t4b_ws=torch.zeros((vocab_n, k_dim // 16), dtype=torch.uint8),
        _t4b_wgs=torch.ones((1,), dtype=torch.float32),
        _a16_cublaslt_ws=torch.zeros((128, k_dim // 16), dtype=torch.uint8),
        _a16_cublaslt_runner=_fake_cublaslt_runner,
    )
    draft_model = types.SimpleNamespace(
        lm_head=lm_head,
        hot_token_ids=None,
        hot_nvfp4_head=None,
        hot_head_weight=None,
        draft_config=types.SimpleNamespace(
            output_multiplier=1.0 / math.sqrt(26.0),
            final_logit_softcapping=20.0,
        ),
    )

    # Case 1: c=1 (M=15 < 33) dispatches T4C W4A16 + fused logit_softcap_topk64_out with static bufs.
    top64_bufs = (
        torch.empty((64, 64), dtype=torch.float32),
        torch.empty((64, 64), dtype=torch.int32),
        torch.empty((64,), dtype=torch.int32),
        torch.empty((64, 16), dtype=torch.int64),
        torch.empty((64, 16), dtype=torch.float32),
    )
    h15 = _as_fake_cuda(torch.zeros((15, k_dim), dtype=torch.bfloat16))
    res15 = fn(draft_model, h15, top_k=16, top64_bufs=top64_bufs)
    assert res15 is not None
    ids15, vals15 = res15
    assert ids15.shape == (15, 16) and ids15.dtype == torch.int64
    assert vals15.shape == (15, 16) and vals15.dtype == torch.float32
    assert vals15.is_contiguous()
    assert ids15.data_ptr() == top64_bufs[3].data_ptr()
    assert vals15.data_ptr() == top64_bufs[4].data_ptr()
    assert calls == ["t4c:M=15"]
    assert len(recorded_topk) == 1
    assert recorded_topk[0][0] == pytest.approx(20.0)
    assert recorded_topk[0][1] == pytest.approx(1.0 / math.sqrt(26.0))
    assert int(ids15[0, 0]) == vocab_n - 1

    # Case 2: c=16 K=8 (M=112 >= 33) dispatches cuBLASLt NVFP4 + fused logit_softcap_topk64_out.
    calls.clear()
    h112 = _as_fake_cuda(torch.zeros((112, k_dim), dtype=torch.bfloat16))
    res112 = fn(draft_model, h112, top_k=16)
    assert res112 is not None
    assert calls == ["cublaslt:M=112:min_m=1"]

    # Case 3: disable env var cleanly returns None for compute_candidates fallback.
    monkeypatch.setenv("BLACKWELL_NVFP4_FAST_DRAFT_LMHEAD", "0")
    assert fn(draft_model, h15, top_k=16) is None


def test_overlay_wiring_and_zero_em_dash_hygiene_all_owned() -> None:
    """Verify step_controller, CondWhileRunner, fast draft lm_head, and hygiene across all owned files."""
    overlays_dir = REPO_ROOT / "sglang_overlays" / "python"
    owned_overlays = [
        overlays_dir / "dflash_worker_v2.py",
        overlays_dir / "muse_hybrid_spec.py",
        overlays_dir / "muse_tree_graph_runner.py",
    ]
    if any(not p.is_file() for p in owned_overlays):
        pytest.skip("sglang_overlays/ unavailable in clean-wheel test")

    dflash_txt = owned_overlays[0].read_text(encoding="utf-8")
    for token in (
        "PinnedSpecStepController",
        "fused_verify_plan_prepare_out",
        "SGLangCondWhileAdapter",
        "_DFlashCondWhileRuntime",
        "_DraftBlockPrepGraphRunner",
        "_fast_draft_lm_head_logits",
        "_fast_draft_candidates_topk64",
        "_enable_draft_t4c_small_m",
        "BLACKWELL_NVFP4_DRAFT_DOWN_T4C",
        "_prewarm_fast_draft_kernels",
        "_init_fused_kv_fast_nvfp4",
        "_project_target_hidden_fast",
        "_compute_draft_prefill_tail_plan",
        "_draft_all_swa_window_left",
        "install_primary_k16_sync_free_plan",
        "_last_all_greedy",
    ):
        assert token in dflash_txt, f"Missing `{token}` in dflash_worker_v2.py"

    hybrid_txt = owned_overlays[1].read_text(encoding="utf-8")
    for token in (
        "PinnedSpecStepController",
        "fused_verify_plan_prepare_out",
        "_build_v3_tree_cached",
        "_accept_tree_ze_mze_cached",
        "_fused_tree_accept_extract_kernel",
        "_extract_tree_accept_fast",
        "_extract_tree_accept_and_positions_py",
        "_last_draft_ring_locs",
        "_gathered_hidden_buf",
        "skip_draft_runner_ids_plan",
        "ze_direct_tokens_2d",
        "ze_direct_bonus",
    ):
        assert token in hybrid_txt, f"Missing `{token}` in muse_hybrid_spec.py"

    runner_txt = owned_overlays[2].read_text(encoding="utf-8")
    for token in (
        "fused_verify_plan_prepare_out",
        "_fast_prefill_plan_zero_copy",
        "skip_last_page_copy",
        "get_direct_target_bufs",
        "def replay_prepare(",
    ):
        assert token in runner_txt, f"Missing `{token}` in muse_tree_graph_runner.py"

    for path in owned_overlays:
        txt = path.read_text(encoding="utf-8")
        assert "\u2014" not in txt, f"Found em dash in {path}"
        assert "\u2013" not in txt, f"Found en dash in {path}"
        assert "self.device.type" not in txt, (
            f"Found unsafe `self.device.type` (fails when self.device is str 'cuda') in {path}"
        )


def test_iter3_draft_down_t4c_gated_and_fc_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    """Draft 5L down_proj stays off T4C by default (Marlin is faster at M=16), while fc stays on."""
    import ast
    import os
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")

    dflash_path = REPO_ROOT / "sglang_overlays" / "python" / "dflash_worker_v2.py"
    if not dflash_path.is_file():
        pytest.skip("sglang_overlays/ unavailable in clean-wheel test")
    src = dflash_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    cls_node = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "DFlashWorkerV2"
    )
    fn_node = next(
        n
        for n in cls_node.body
        if isinstance(n, ast.FunctionDef) and n.name == "_enable_draft_t4c_small_m"
    )
    ns: dict[str, object] = {
        "os": os,
        "is_cuda": lambda: True,
        "get_parallel": lambda: SimpleNamespace(tp_rank=1),
        "logger": SimpleNamespace(info=lambda *a, **k: None),
    }
    exec(compile(ast.Module(body=[fn_node], type_ignores=[]), str(dflash_path), "exec"), ns)
    enable_fn = ns["_enable_draft_t4c_small_m"]

    def _make_linear(n: int, k: int):
        return SimpleNamespace(
            _t4b_w=torch.empty((n, k // 2), dtype=torch.uint8),
            _t4b_ws=torch.empty((n, k // 16), dtype=torch.uint8),
            _t4b_wgs=torch.ones((1,), dtype=torch.float32),
            tp_size=1,
            bias=None,
        )

    monkeypatch.setenv("MUSE_TURBO_SM120_W4A16_T4C", "1")
    monkeypatch.setenv("BLACKWELL_NVFP4_DRAFT_T4C_SMALL_M", "1")
    monkeypatch.delenv("BLACKWELL_NVFP4_DRAFT_DOWN_T4C", raising=False)

    downs = [_make_linear(6656, 16384) for _ in range(5)]
    fc = _make_linear(6656, 33280)
    worker = SimpleNamespace(
        draft_model=SimpleNamespace(
            layers=[SimpleNamespace(mlp=SimpleNamespace(down_proj=dp)) for dp in downs],
            fc=fc,
        )
    )
    enable_fn(worker)
    assert getattr(fc, "_t4c_range", None) == (1, 64)
    for dp in downs:
        assert not hasattr(dp, "_t4c_range")

    monkeypatch.setenv("BLACKWELL_NVFP4_DRAFT_DOWN_T4C", "1")
    enable_fn(worker)
    for dp in downs:
        assert getattr(dp, "_t4c_range", None) == (1, 64)


def test_iter3_extract_tree_accept_and_positions_parity() -> None:
    """Reference tree accept/position extractor matches eager logic across bs=1,2 and edge cases."""
    import ast
    from typing import Tuple

    torch = pytest.importorskip("torch")

    hybrid_path = REPO_ROOT / "sglang_overlays" / "python" / "muse_hybrid_spec.py"
    if not hybrid_path.is_file():
        pytest.skip("sglang_overlays/ unavailable in clean-wheel test")
    src = hybrid_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn_node = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name == "_extract_tree_accept_and_positions_py"
    )
    ns: dict[str, object] = {"torch": torch, "Tuple": Tuple}
    exec(compile(ast.Module(body=[fn_node], type_ignores=[]), str(hybrid_path), "exec"), ns)
    extract_fn = ns["_extract_tree_accept_and_positions_py"]

    for bs, depth, V, pref_dtype in [
        (1, 16, 64, torch.int32),
        (2, 16, 64, torch.int64),
        (2, 25, 64, torch.int32),
    ]:
        predict = torch.arange(100, 100 + bs * V, dtype=torch.int32)
        accept_index = torch.full((bs, depth), -1, dtype=torch.int32)
        accept_lens = torch.tensor(
            [min(depth, 1 + 4 * b + 2) for b in range(bs)], dtype=torch.int32
        )
        for b in range(bs):
            al = int(accept_lens[b].item())
            for k in range(al):
                accept_index[b, k] = b * V + k * 2
        prefix_lens = torch.tensor([512 + 37 * b for b in range(bs)], dtype=pref_dtype)
        bs_arange = torch.arange(max(bs, 4), dtype=torch.int64)

        out_tok, bon, new_sl, safe_idx, pos_2d = extract_fn(
            predict=predict,
            accept_index=accept_index,
            accept_lens=accept_lens,
            prefix_lens=prefix_lens,
            bs_arange=bs_arange,
        )
        ref_safe = accept_index.clamp(min=0).to(torch.int64)
        ref_tok = predict[ref_safe].to(torch.int64)
        ref_last = (accept_lens - 1).clamp(min=0).to(torch.int64)
        ref_bon = ref_tok[bs_arange[:bs], ref_last]
        ref_sl = prefix_lens + accept_lens.to(prefix_lens.dtype)
        ref_pos = prefix_lens[:, None].to(torch.int64) + torch.arange(depth, dtype=torch.int64)[None, :]

        assert torch.equal(out_tok, ref_tok)
        assert torch.equal(bon, ref_bon)
        assert torch.equal(new_sl, ref_sl)
        assert new_sl.dtype == prefix_lens.dtype
        assert torch.equal(safe_idx, ref_safe)
        assert torch.equal(pos_2d, ref_pos)
        for b in range(bs):
            al = int(accept_lens[b].item())
            assert int(bon[b].item()) == int(out_tok[b, al - 1].item())


def test_iter3_zero_copy_prefill_plan_skips_last_page_copy_and_bs1_direct_mask() -> None:
    """Verify _fast_prefill_plan_zero_copy skip_last_page_copy and bs=1 direct-mask zero-cumsum."""
    import ast
    from types import SimpleNamespace
    from typing import Optional, Tuple

    torch = pytest.importorskip("torch")

    runner_path = REPO_ROOT / "sglang_overlays" / "python" / "muse_tree_graph_runner.py"
    if not runner_path.is_file():
        pytest.skip("sglang_overlays/ unavailable in clean-wheel test")
    src = runner_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn_node = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_fast_prefill_plan_zero_copy"
    )
    ns: dict[str, object] = {"torch": torch, "Optional": Optional, "Tuple": Tuple}
    exec(compile(ast.Module(body=[fn_node], type_ignores=[]), str(runner_path), "exec"), ns)
    fast_plan_fn = ns["_fast_prefill_plan_zero_copy"]

    qo_buf = torch.tensor([0, 64], dtype=torch.int32)
    kv_ind_buf = torch.tensor([0, 100], dtype=torch.int32)
    kv_idx_buf = torch.arange(128, dtype=torch.int32)
    last_page_buf = torch.ones((1,), dtype=torch.int32)
    other_last_page = torch.tensor([99], dtype=torch.int32)
    plan_calls = []

    wrapper = SimpleNamespace(
        _qo_indptr_buf=qo_buf,
        _paged_kv_indptr_buf=kv_ind_buf,
        _paged_kv_last_page_len_buf=last_page_buf,
        _paged_kv_indices_buf=kv_idx_buf,
        _float_workspace_buffer=torch.empty((1,), dtype=torch.uint8),
        _int_workspace_buffer=torch.empty((1,), dtype=torch.uint8),
        _pin_memory_int_workspace_buffer=torch.empty((1,), dtype=torch.uint8),
        _max_total_num_rows=64,
        is_cuda_graph_enabled=True,
        device=torch.device("cpu"),
        _cached_module=SimpleNamespace(plan=lambda *a: plan_calls.append(a) or "plan_ok"),
    )
    fast_plan_fn(
        wrapper,
        qo_buf,
        kv_ind_buf,
        kv_idx_buf[:100],
        other_last_page,
        32,
        4,
        128,
        1,
        qo_indptr_host=qo_buf,
        kv_indptr_host=kv_ind_buf,
        kv_lens_host=torch.tensor([100], dtype=torch.int32),
        max_q_len=64,
        max_kv_len=100,
        total_num_rows=64,
        skip_last_page_copy=True,
    )
    assert len(plan_calls) == 1
    # Because skip_last_page_copy=True, last_page_buf was NOT overwritten by other_last_page.
    assert int(last_page_buf[0].item()) == 1

    # Verify MuseDirectMaskVerifyInput.generate_attn_arg_prefill bs=1 fast path
    # writes cum_kv_seq_len[1:] directly without calling torch.cumsum.
    cls_node = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "MuseDirectMaskVerifyInput"
    )
    gen_node = next(
        n
        for n in cls_node.body
        if isinstance(n, ast.FunctionDef) and n.name == "generate_attn_arg_prefill"
    )
    cumsum_called = []

    class _NoCumsumTorch:
        int32 = torch.int32
        int64 = torch.int64
        Tensor = torch.Tensor

        @staticmethod
        def add(*a, **kw):
            return torch.add(*a, **kw)

        @staticmethod
        def cumsum(*a, **kw):
            cumsum_called.append(True)
            return torch.cumsum(*a, **kw)

    ns2: dict[str, object] = {
        "torch": _NoCumsumTorch,
        "IdSpaceKind": SimpleNamespace(FULL="full"),
    }
    exec(compile(ast.Module(body=[gen_node], type_ignores=[]), str(runner_path), "exec"), ns2)
    gen_fn = ns2["generate_attn_arg_prefill"]

    qo_direct = torch.tensor([0, 64], dtype=torch.int32)
    cum_kv = torch.zeros((2,), dtype=torch.int32)
    widened = torch.zeros((1,), dtype=torch.int32)
    kv_idx = torch.zeros((256,), dtype=torch.int32)
    packed_calls = []

    fake_runner = SimpleNamespace(
        is_direct_replay_active=True,
        get_direct_target_bufs=lambda bs, tot, is_swa, lens_dtype: (
            qo_direct,
            cum_kv,
            widened,
            kv_idx[:tot],
        ),
    )
    fake_ids = SimpleNamespace(
        pack_read_stream=lambda plan, **kw: packed_calls.append(kw)
    )
    fake_self = SimpleNamespace(
        _muse_runner=fake_runner,
        draft_token_num=64,
        custom_mask=torch.ones((1,), dtype=torch.bool),
    )
    res_idx, res_cum, res_qo, _ = gen_fn(
        fake_self,
        req_pool_indices=torch.tensor([3], dtype=torch.int32),
        paged_kernel_lens=torch.tensor([100], dtype=torch.int32),
        paged_kernel_lens_sum=100,
        runner_ids=fake_ids,
        plan="p",
        kind="full",
        window=None,
    )
    assert cumsum_called == [], "bs=1 int32 direct mask should skip torch.cumsum!"
    assert res_cum.tolist() == [0, 164]
    assert res_qo.data_ptr() == qo_direct.data_ptr()
    assert len(packed_calls) == 1
    assert packed_calls[0]["seq_lens"].tolist() == [164]
    assert packed_calls[0]["seq_lens"].data_ptr() == cum_kv[1:].data_ptr()
    assert res_idx.numel() == 164


def test_iter3_draft_prep_graph_rejects_packed_uint8_and_captures_quantized_embed() -> None:
    """Verify _DraftBlockPrepGraphRunner never index_selects packed uint8 NVFP4 weights
    and captures quantized embed_module ([V, H//2] uint8 -> [T, H] bf16) cleanly."""
    import ast
    import os
    from types import SimpleNamespace
    from typing import Dict, Optional, Tuple

    torch = pytest.importorskip("torch")
    dflash_path = REPO_ROOT / "sglang_overlays" / "python" / "dflash_worker_v2.py"
    if not dflash_path.is_file():
        pytest.skip("sglang_overlays/ unavailable in clean-wheel test")
    src = dflash_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    entry_cls = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "_DraftBlockPrepGraphEntry"
    )
    runner_cls = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "_DraftBlockPrepGraphRunner"
    )

    class _FakeCUDAStream:
        def synchronize(self):
            pass

    class _FakeCUDAGraph:
        def __init__(self):
            self.replays = 0

        def replay(self):
            self.replays += 1

    class _FakeGraphCtx:
        def __init__(self, g):
            self.g = g

        def __enter__(self):
            return self.g

        def __exit__(self, *a):
            return False

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:
            return True

    def _as_cuda(t: torch.Tensor) -> torch.Tensor:
        return t.as_subclass(_FakeCudaTensor)

    class _FakeCudaNS:
        @staticmethod
        def is_current_stream_capturing() -> bool:
            return False

        @staticmethod
        def current_stream(dev=None):
            return _FakeCUDAStream()

        CUDAGraph = _FakeCUDAGraph

        @staticmethod
        def graph(g):
            return _FakeGraphCtx(g)

    class _FakeTorch:
        Tensor = torch.Tensor
        dtype = torch.dtype
        int32 = torch.int32
        int64 = torch.int64
        bfloat16 = torch.bfloat16
        uint8 = torch.uint8
        cuda = _FakeCudaNS
        inference_mode = staticmethod(torch.inference_mode)

        @staticmethod
        def empty(*a, **kw):
            return _as_cuda(torch.empty(*a, **kw))

        @staticmethod
        def empty_like(t):
            return _as_cuda(torch.empty_like(torch.Tensor._make_subclass(torch.Tensor, t)))

        @staticmethod
        def index_select(*a, **kw):
            return torch.index_select(*a, **kw)

    class _FakeWorkerBase:
        def _condition_draft_embeds(self, x):
            return x

        def _fill_draft_block(self, b, ids):
            pass

    def _fake_prep(
        *,
        bonus_tokens,
        prefix_lens,
        req_pool_indices,
        req_to_token,
        block_ids_out,
        positions_out,
        cache_loc_out,
        mask_token_id,
    ):
        block_ids_out.fill_(mask_token_id)
        block_ids_out[:, 0].copy_(bonus_tokens)
        bs = int(bonus_tokens.shape[0])
        bsize = int(block_ids_out.shape[1])
        for i in range(bs):
            for j in range(bsize):
                positions_out[i, j] = int(prefix_lens[i].item()) + j
        cache_loc_out.fill_(1)

    ns: dict[str, object] = {
        "os": os,
        "torch": _FakeTorch,
        "Dict": Dict,
        "Optional": Optional,
        "Tuple": Tuple,
        "is_cuda": lambda: True,
        "DFlashWorkerV2": _FakeWorkerBase,
        "_prepare_dflash_draft_block_unchecked": _fake_prep,
        "try_small_copy": lambda dsts, srcs: False,
        "logger": SimpleNamespace(warning=lambda *a, **k: None),
    }
    exec(
        compile(
            ast.Module(body=[entry_cls, runner_cls], type_ignores=[]),
            str(dflash_path),
            "exec",
        ),
        ns,
    )
    Runner = ns["_DraftBlockPrepGraphRunner"]

    # Quantized VocabParallelEmbedding mimicking ModelOptNvFp4EmbeddingMethod:
    # packed uint8 weight [64, 16] (H//2) -> dequantized BF16 [bs, block_size, 32] (H).
    class ModelOptNvFp4EmbeddingMethod:
        pass

    class VocabParallelEmbedding:
        def __init__(self):
            self.tp_size = 1
            self.quant_method = ModelOptNvFp4EmbeddingMethod()
            self.weight = _as_cuda(torch.randint(0, 255, (64, 16), dtype=torch.uint8))
            self.weight_scale = _as_cuda(torch.ones((64, 2), dtype=torch.float32))
            self.weight_scale_2 = _as_cuda(torch.ones((1,), dtype=torch.float32))
            self.e2m1_lut = _as_cuda(torch.zeros((8,), dtype=torch.float32))
            self.calls = 0

        def __call__(self, ids: torch.Tensor) -> torch.Tensor:
            self.calls += 1
            return _as_cuda(torch.ones((*ids.shape, 32), dtype=torch.bfloat16))

    embed_mod = VocabParallelEmbedding()
    worker = _FakeWorkerBase()
    worker._full_embed_gpu = None
    worker._use_triton_prepare_block = True
    worker.use_compact_draft_cache = False
    worker.draft_kv_ring = None
    worker._mask_token_id = 7
    worker._noise_embed_scale = 1.0
    worker._batched_small_copy = False
    worker.block_size = 16

    # Must NOT return packed uint8 weight for direct index_select!
    assert Runner.resolve_direct_embed_weight(worker, embed_mod) is None
    assert Runner.can_capture_embed_module(embed_mod) is True

    # Must capture module-call path and return dequantized [16, 32] bfloat16 embeds!
    runner = Runner(worker)
    req_to_token_static = _as_cuda(torch.zeros((4, 64), dtype=torch.int32))
    res1 = runner.run(
        bs=1,
        bonus_tokens=_as_cuda(torch.tensor([3], dtype=torch.int64)),
        prefix_lens=_as_cuda(torch.tensor([10], dtype=torch.int32)),
        req_pool_indices=_as_cuda(torch.tensor([0], dtype=torch.int32)),
        req_to_token=req_to_token_static,
        embed_module=embed_mod,
        include_ring=False,
    )
    assert res1 is not None
    block_ids, positions, cache_loc, input_embeds, ring_locs = res1
    assert input_embeds.shape == (16, 32)
    assert input_embeds.dtype == torch.bfloat16
    assert ring_locs is None
    assert embed_mod.calls == 2  # 1 warm eager + 1 graph capture

    # Second call replays captured CUDA graph with ZERO eager embed_module calls!
    res2 = runner.run(
        bs=1,
        bonus_tokens=_as_cuda(torch.tensor([5], dtype=torch.int64)),
        prefix_lens=_as_cuda(torch.tensor([12], dtype=torch.int32)),
        req_pool_indices=_as_cuda(torch.tensor([0], dtype=torch.int32)),
        req_to_token=req_to_token_static,
        embed_module=embed_mod,
        include_ring=False,
    )
    assert res2 is not None
    assert embed_mod.calls == 2  # replayed graph, no new eager embed_module call!
    assert next(iter(runner._entries.values())).graph.replays == 1

    # Pointer change on weight_scale invalidates and recaptures cleanly.
    embed_mod.weight_scale = _as_cuda(torch.ones((64, 2), dtype=torch.float32))
    res3 = runner.run(
        bs=1,
        bonus_tokens=_as_cuda(torch.tensor([5], dtype=torch.int64)),
        prefix_lens=_as_cuda(torch.tensor([12], dtype=torch.int32)),
        req_pool_indices=_as_cuda(torch.tensor([0], dtype=torch.int32)),
        req_to_token=req_to_token_static,
        embed_module=embed_mod,
        include_ring=False,
    )
    assert res3 is not None
    assert embed_mod.calls == 4  # recaptured cleanly!


def test_iter4_direct_mask_not_gated_by_schedule_batch_flag_and_qo_mode_switch() -> None:
    """Verify use_direct_mask is NOT killed by ScheduleBatch.can_run_decode_cuda_graph=None/False,
    and _LAST_QO_INDPTR_STATE refreshes shared qo_indptr_buf across K=16 <-> V=64 switches."""
    import ast
    from types import SimpleNamespace
    from typing import Callable, Optional, Tuple

    torch = pytest.importorskip("torch")
    hybrid_path = REPO_ROOT / "sglang_overlays" / "python" / "muse_hybrid_spec.py"
    runner_path = REPO_ROOT / "sglang_overlays" / "python" / "muse_tree_graph_runner.py"
    if not hybrid_path.is_file() or not runner_path.is_file():
        pytest.skip("sglang_overlays/ unavailable in clean-wheel test")

    hybrid_src = hybrid_path.read_text(encoding="utf-8")
    assert 'bool(getattr(batch, "can_run_decode_cuda_graph", True))' not in hybrid_src, (
        "bool(getattr(batch, 'can_run_decode_cuda_graph', True)) evaluates to False when "
        "ScheduleBatch.can_run_decode_cuda_graph is None, silently disabling direct_tree_mask!"
    )

    runner_src = runner_path.read_text(encoding="utf-8")
    assert "_LAST_QO_INDPTR_STATE" in runner_src
    tree = ast.parse(runner_src)
    plan_node = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_fast_prefill_plan_zero_copy"
    )
    wrap_node = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_wrap_wrapper_sync_free_plan"
    )
    pack_calls = []
    ns: dict[str, object] = {
        "torch": torch,
        "Callable": Callable,
        "Optional": Optional,
        "Tuple": Tuple,
        "_LAST_QO_INDPTR_STATE": {},
        "_bw_fused_verify_plan_prepare_out": None,
        "pack_local_tree_mask_into": lambda **kw: pack_calls.append(kw),
        "fast_prefill_plan": lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("Unexpected fallback to fast_prefill_plan!")
        ),
    }
    exec(
        compile(
            ast.Module(body=[plan_node, wrap_node], type_ignores=[]),
            str(runner_path),
            "exec",
        ),
        ns,
    )
    wrap_fn = ns["_wrap_wrapper_sync_free_plan"]
    qo_state = ns["_LAST_QO_INDPTR_STATE"]

    shared_qo_buf = torch.zeros((2,), dtype=torch.int32)
    w_v64 = SimpleNamespace(
        is_cuda_graph_enabled=True,
        _backend="fa2",
        _cached_module=SimpleNamespace(plan=lambda *a: "ok"),
        _custom_mask_buf=torch.zeros((4096,), dtype=torch.uint8),
        _mask_indptr_buf=torch.zeros((2,), dtype=torch.int32),
        _qo_indptr_buf=shared_qo_buf,
        _paged_kv_indptr_buf=torch.zeros((2,), dtype=torch.int32),
        _paged_kv_indices_buf=torch.zeros((256,), dtype=torch.int32),
        _paged_kv_last_page_len_buf=torch.ones((1,), dtype=torch.int32),
        _float_workspace_buffer=torch.empty((1,), dtype=torch.uint8),
        _int_workspace_buffer=torch.empty((1,), dtype=torch.uint8),
        _pin_memory_int_workspace_buffer=torch.empty((1,), dtype=torch.uint8),
        _max_total_num_rows=64,
        device=torch.device("cpu"),
        begin_forward=lambda *a, **kw: None,
    )
    p_cpu = torch.tensor([100], dtype=torch.int64)
    direct_ctx = (
        torch.ones((1, 64, 64), dtype=torch.bool),
        torch.arange(64, dtype=torch.int64).view(1, 64),
        torch.tensor([100], dtype=torch.int32),
    )
    assert wrap_fn(
        w_v64,
        bs=1,
        verify_width=64,
        is_swa=False,
        sliding_window_size=None,
        expect_custom_mask=True,
        get_prefix_lens_cpu=lambda: p_cpu,
        get_direct_mask_ctx=lambda: direct_ctx,
    )
    assert shared_qo_buf.tolist() == [0, 64]

    # Simulate a K=16 step overwriting the shared qo_indptr_buf.
    shared_qo_buf.copy_(torch.tensor([0, 16], dtype=torch.int32))
    qo_state[int(shared_qo_buf.data_ptr())] = (16, 1)

    # Next V=64 replay must detect the K=16 -> V=64 switch and restore [0, 64]!
    w_v64.begin_forward(
        shared_qo_buf,
        w_v64._paged_kv_indptr_buf,
        w_v64._paged_kv_indices_buf[:164],
        w_v64._paged_kv_last_page_len_buf,
        32,
        4,
        128,
        1,
        custom_mask=torch.ones((1,), dtype=torch.bool),
    )
    assert shared_qo_buf.tolist() == [0, 64]
    assert qo_state[int(shared_qo_buf.data_ptr())] == (64, 1)
    assert len(pack_calls) == 1


def test_dflash_verify_populates_live_seq_lens_cpu_before_prepare() -> None:
    """Verify DFLASH_VERIFY callers populate live_seq_lens_cpu before prepare_for_verify."""
    worker_path = REPO_ROOT / "sglang_overlays" / "python" / "dflash_worker_v2.py"
    hybrid_path = REPO_ROOT / "sglang_overlays" / "python" / "muse_hybrid_spec.py"
    if not worker_path.is_file() or not hybrid_path.is_file():
        pytest.skip("overlay sources unavailable in clean-wheel test")

    worker_src = worker_path.read_text(encoding="utf-8")
    hybrid_src = hybrid_path.read_text(encoding="utf-8")

    # dflash_worker_v2.py must set verify_input.live_seq_lens_cpu = primary_prefix_cpu[:bs]
    # strictly before verify_input.prepare_for_verify(...) in the same block.
    w_set = worker_src.find("verify_input.live_seq_lens_cpu = primary_prefix_cpu[:bs]")
    w_prep = worker_src.find("= verify_input.prepare_for_verify(")
    assert w_set != -1, "dflash_worker_v2.py must populate verify_input.live_seq_lens_cpu"
    assert w_prep != -1 and 0 < (w_prep - w_set) < 1000, (
        "verify_input.live_seq_lens_cpu must be populated immediately before prepare_for_verify"
    )

    # muse_hybrid_spec.py (_run_linear_stage0) must set verify_input.live_seq_lens_cpu = prefix_lens_cpu[:bs]
    # strictly before verify_input.prepare_for_verify(...) in the same block.
    h_set = hybrid_src.find("verify_input.live_seq_lens_cpu = prefix_lens_cpu[:bs]")
    h_prep = hybrid_src.find("= verify_input.prepare_for_verify(")
    assert h_set != -1, "muse_hybrid_spec.py must populate verify_input.live_seq_lens_cpu"
    assert h_prep != -1 and 0 < (h_prep - h_set) < 2000, (
        "muse_hybrid_spec.py must populate live_seq_lens_cpu before prepare_for_verify"
    )


def test_zero_em_dash_hygiene_wave2a() -> None:
    """Enforce zero em dashes or en dashes across all 6 owned Wave 2A files."""
    if any(not p.is_file() for p in OWNED_WAVE2A_FILES):
        pytest.skip("repo source files unavailable in clean-wheel test")
    for path in OWNED_WAVE2A_FILES:
        txt = path.read_text(encoding="utf-8")
        assert "\u2014" not in txt, f"Found em dash in {path}"
        assert "\u2013" not in txt, f"Found en dash in {path}"


def test_verify_plan_overflow_and_cascade_width_guards() -> None:
    """Verify int32 overflow guards in verify_plan_prepare and width guards in cascade attn."""
    from blackwell_nvfp4.ops import step_controller as sc

    i32_max = 0x7FFFFFFF
    with pytest.raises(ValueError, match="overflows int32"):
        sc.fused_verify_plan_prepare_ref_py([i32_max + 1], 1, 8, -1)
    with pytest.raises(ValueError, match="overflows int32"):
        sc.fused_verify_plan_prepare_ref_py([16], 1, i32_max + 1, -1)
    with pytest.raises(ValueError, match="overflows int32"):
        sc.fused_verify_plan_prepare_ref_py([i32_max], 1, 8, -1)
    with pytest.raises(ValueError, match="kv_indptr overflows int32"):
        sc.fused_verify_plan_prepare_ref_py([i32_max - 10, 100], 2, 1, -1, need_kv_indptr=True)
    with pytest.raises(ValueError, match="packed_indptr overflows int32"):
        sc.fused_verify_plan_prepare_ref_py([1 << 29], 1, 64, -1, need_packed_indptr=True)

    torch_mod = pytest.importorskip("torch")
    from blackwell_nvfp4.ops import nvfp4_attn as attn_ops

    if sc.has_native_verify_plan_controller():
        kv_lens = torch_mod.zeros((2,), dtype=torch_mod.int32)
        kv_ind = torch_mod.zeros((3,), dtype=torch_mod.int32)
        with pytest.raises(RuntimeError, match="overflows int32"):
            sc.fused_verify_plan_prepare_out(
                torch_mod.tensor([i32_max - 10, 100], dtype=torch_mod.int64),
                2,
                1,
                -1,
                kv_lens_out=kv_lens,
                kv_indptr_out=kv_ind,
            )

    q_dummy = torch_mod.zeros((2049, 2, 128), dtype=torch_mod.bfloat16)
    kv_dummy = torch_mod.zeros((1, 2, 128), dtype=torch_mod.bfloat16)
    bt_dummy = torch_mod.zeros((1, 1), dtype=torch_mod.int32)
    sl_dummy = torch_mod.ones((1,), dtype=torch_mod.int32)
    with pytest.raises(ValueError, match="positive"):
        attn_ops.bf16_cascade_shared_prefix_attn(
            q_dummy, kv_dummy, bt_dummy, 1, bt_dummy, sl_dummy, q_len_per_req=0
        )
    with pytest.raises(ValueError, match="max_wave_q"):
        attn_ops.bf16_cascade_shared_prefix_attn(
            q_dummy, kv_dummy, bt_dummy, 1, bt_dummy, sl_dummy, q_len_per_req=2049
        )
