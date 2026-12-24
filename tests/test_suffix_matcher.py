"""Parity, regression, and latency tests for the bare-metal C++20 Stage-0 suffix matcher.

Runs standalone with Python stdlib (`python3 tests/test_suffix_matcher.py`) or pytest.
If `BLACKWELL_NVFP4_SUFFIX_LIB` is not set, automatically compiles
`csrc/cpu/suffix_matcher.cpp` into a temporary directory with `c++ -O3 -std=c++20`
and cleans it up on exit. If `torch` and `torch.ops.blackwell_nvfp4` are installed,
also validates the PyTorch custom op backend.
"""

from __future__ import annotations

import ast
import ctypes
import importlib.util
import os
import random
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
OVERLAY_DIR = REPO_ROOT / "sglang_overlays" / "python"
CPP_SRC = REPO_ROOT / "csrc" / "cpu" / "suffix_matcher.cpp"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_OVERLAY_SUFFIX_PATH = OVERLAY_DIR / "muse_suffix_lookup.py"
_HAS_ENV_SUFFIX_LIB = bool(
    os.environ.get("BLACKWELL_NVFP4_SUFFIX_LIB")
    and Path(os.environ["BLACKWELL_NVFP4_SUFFIX_LIB"]).is_file()
)
if not _OVERLAY_SUFFIX_PATH.is_file() or (not CPP_SRC.is_file() and not _HAS_ENV_SUFFIX_LIB):
    try:
        import pytest as _pytest

        _pytest.skip(
            "sglang_overlays/python/muse_suffix_lookup.py or csrc/cpu/suffix_matcher.cpp "
            "unavailable in clean-wheel test",
            allow_module_level=True,
        )
    except ImportError:
        raise unittest.SkipTest(
            "sglang_overlays/python/muse_suffix_lookup.py or csrc/cpu/suffix_matcher.cpp unavailable"
        )


muse_suffix_lookup = _load_module(
    "muse_suffix_lookup", _OVERLAY_SUFFIX_PATH
)
MuseSuffixLookup = muse_suffix_lookup.MuseSuffixLookup
MODE_NONE = muse_suffix_lookup.MODE_NONE
MODE_STAGE0_LINEAR = muse_suffix_lookup.MODE_STAGE0_LINEAR
MODE_TIER_B_GRAFT = muse_suffix_lookup.MODE_TIER_B_GRAFT
MODE_STAGE1_TREE = muse_suffix_lookup.MODE_STAGE1_TREE

_TEMP_BUILD_DIR: Optional[tempfile.TemporaryDirectory] = None
_COMPILED_LIB_PATH: Optional[str] = None


def get_compiled_lib_path() -> str:
    global _TEMP_BUILD_DIR, _COMPILED_LIB_PATH
    if _COMPILED_LIB_PATH is not None:
        return _COMPILED_LIB_PATH
    env_lib = os.environ.get("BLACKWELL_NVFP4_SUFFIX_LIB")
    if env_lib and Path(env_lib).is_file():
        _COMPILED_LIB_PATH = env_lib
        return _COMPILED_LIB_PATH

    _TEMP_BUILD_DIR = tempfile.TemporaryDirectory(prefix="suffix_matcher_test_")
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    out_path = str(Path(_TEMP_BUILD_DIR.name) / f"libsuffix_matcher{ext}")
    cmd = [
        os.environ.get("CXX", "c++"),
        "-O3",
        "-std=c++20",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-shared",
        "-fPIC",
        str(CPP_SRC),
        "-o",
        out_path,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Failed to compile {CPP_SRC}:\nCMD: {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    _COMPILED_LIB_PATH = out_path
    return _COMPILED_LIB_PATH


def _make_code_prompt(rng: random.Random, num_lines: int, vocab_lo: int, vocab_hi: int) -> List[int]:
    """Synthesize a 200+ line code token stream with line breaks and repeated idioms."""
    nl = vocab_lo
    indent = vocab_lo + 1
    def_tok = vocab_lo + 2
    ret_tok = vocab_lo + 3
    boiler = [vocab_lo + 4, vocab_lo + 5, vocab_lo + 6, vocab_lo + 7]
    tokens: List[int] = []
    for line in range(num_lines):
        tokens.append(nl)
        if line % 12 == 0:
            tokens.extend([def_tok, rng.randint(vocab_lo + 20, vocab_hi), vocab_lo + 8, vocab_lo + 9])
        else:
            tokens.append(indent)
            if line % 7 == 0:
                tokens.extend(boiler)
            line_len = rng.randint(6, 14)
            for _ in range(line_len):
                tokens.append(rng.randint(vocab_lo + 10, vocab_hi))
            if line % 11 == 0:
                tokens.append(ret_tok)
    return tokens


def _extract_method_fn(py_path: Path, class_name: str, method_name: str):
    """Extract a standalone method from an SGLang overlay without importing sglang."""
    src = py_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(py_path))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == method_name:
                    mod_ast = ast.Module(body=[item], type_ignores=[])
                    ast.fix_missing_locations(mod_ast)
                    ns: Dict[str, object] = {}
                    # Provide minimal typing annotations referenced in signatures.
                    ns["Optional"] = Optional
                    ns["ForwardMode"] = object
                    ns["SpecInput"] = object
                    exec(compile(mod_ast, str(py_path), "exec"), ns)
                    fn = ns[method_name]
                    if isinstance(fn, staticmethod):
                        fn = fn.__func__
                    return fn
    raise AssertionError(f"Could not find {class_name}.{method_name} in {py_path}")


class TestSuffixMatcherParityAndCorrectness(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.lib_path = get_compiled_lib_path()
        cls.raw_lib = ctypes.CDLL(cls.lib_path)
        muse_suffix_lookup._configure_ctypes_signatures(cls.raw_lib)

    def _make_pair(
        self, max_requests: int = 256, max_prompt_tokens: int = 65536
    ) -> Tuple[MuseSuffixLookup, MuseSuffixLookup]:
        py = MuseSuffixLookup(
            max_requests=max_requests,
            max_prompt_index_tokens=max_prompt_tokens,
            backend="python",
        )
        cpp = MuseSuffixLookup(
            max_requests=max_requests,
            max_prompt_index_tokens=max_prompt_tokens,
            backend="ctypes",
            lib_path=self.lib_path,
        )
        self.assertEqual(py.backend_name, "python")
        self.assertEqual(cpp.backend_name, "ctypes")
        return py, cpp

    def test_code_edit_workloads_p1_p2_p3_p4_exact_parity(self) -> None:
        rng = random.Random(20261221)
        py, cpp = self._make_pair(max_requests=32, max_prompt_tokens=65536)
        try:
            # p1: 240-line verbatim refactor with surgical edit and long verbatim spans
            p1_prompt = _make_code_prompt(rng, num_lines=240, vocab_lo=100, vocab_hi=50000)
            p1_target = (
                p1_prompt[:400]
                + [99901, 99902, 99903, 99904, 99905]
                + p1_prompt[405:1100]
                + [99910, 99911]
                + p1_prompt[1102:1800]
            )

            # p2: 220-line dense inline type annotations (short verbatim runs, frequent mismatches)
            p2_prompt = _make_code_prompt(rng, num_lines=220, vocab_lo=200, vocab_hi=60000)
            p2_target: List[int] = []
            pos = 0
            while pos < min(len(p2_prompt), 1400):
                chunk = rng.randint(5, 11)
                p2_target.extend(p2_prompt[pos : pos + chunk])
                p2_target.extend([120001, 120002])  # inline `: int` type hint
                pos += chunk

            # p3: 210-line feature edit with alternating fresh code and copied blocks
            p3_prompt = _make_code_prompt(rng, num_lines=210, vocab_lo=300, vocab_hi=70000)
            p3_target = (
                [rng.randint(150000, 180000) for _ in range(90)]
                + p3_prompt[200:520]
                + [rng.randint(150000, 180000) for _ in range(70)]
                + p3_prompt[700:1050]
            )

            # p4: 205-line systems code with > 25 repetitions of identical 3-grams (Ring16 wrap)
            p4_prompt = _make_code_prompt(rng, num_lines=205, vocab_lo=400, vocab_hi=80000)
            rep = [410, 411, 412]
            for idx in range(28):
                p4_prompt.extend(rep + [5000 + idx, 6000 + idx, 7000 + idx])
            p4_target = rep + [5027, 6027, 7027] + p4_prompt[-250:]

            workloads = [
                ("p1_verbatim", p1_prompt, p1_target),
                ("p2_type_hints", p2_prompt, p2_target),
                ("p3_feature_edit", p3_prompt, p3_target),
                ("p4_ring16_boilerplate", p4_prompt, p4_target),
            ]

            for rid, prompt, target in workloads:
                py.seed_prompt(rid, prompt)
                cpp.seed_prompt(rid, prompt)
                committed: List[int] = []
                prev_mode: Optional[str] = "prefill"
                prev_inflight: Optional[List[int]] = [target[0]]
                prev_accept = 1
                prev_ml = 0
                cursor = 1
                step = 0

                while cursor < len(target) and step < 180:
                    anchor = target[cursor - 1]
                    # Alternate overlap (inflight) and non-overlap (committed) steps
                    use_overlap = (step % 3) != 2
                    if use_overlap:
                        infl = prev_inflight
                    else:
                        if prev_inflight:
                            committed.extend(prev_inflight)
                        infl = None

                    py_res = py.sync_and_match_batch(
                        [rid],
                        [prompt],
                        [committed],
                        inflight_tokens=[infl],
                        prev_modes=[prev_mode],
                        prev_accept_lens=[prev_accept],
                        prev_match_lens=[prev_ml],
                        anchor_token_ids=[anchor],
                        max_draft=511,
                        min_match=3,
                    )
                    cpp_res = cpp.sync_and_match_batch(
                        [rid],
                        [prompt],
                        [committed],
                        inflight_tokens=[infl],
                        prev_modes=[prev_mode],
                        prev_accept_lens=[prev_accept],
                        prev_match_lens=[prev_ml],
                        anchor_token_ids=[anchor],
                        max_draft=511,
                        min_match=3,
                    )
                    self.assertEqual(
                        cpp_res,
                        py_res,
                        f"Mismatch on {rid} step={step} use_overlap={use_overlap}",
                    )
                    aligned, mls, conts, cds, streaks = cpp_res
                    self.assertTrue(aligned[0], f"{rid} step={step} unexpectedly misaligned")

                    if use_overlap and prev_inflight:
                        committed.extend(prev_inflight)

                    ml0 = mls[0]
                    cont0 = conts[0]
                    cd0 = cds[0]
                    st0 = streaks[0]
                    tier_a_ok = cd0 == 0 and (
                        (st0 >= 1 and ml0 >= 4 and len(cont0) >= 28)
                        or (ml0 >= 10 and len(cont0) >= 48)
                    )
                    if tier_a_ok:
                        mode = "tier_c" if (st0 >= 1 and ml0 >= 5 and len(cont0) >= 80) else "tier_a"
                        max_k = 128 if mode == "tier_c" else 64
                        acc = 0
                        while (
                            acc < min(len(cont0), max_k - 1)
                            and cursor + acc < len(target)
                            and cont0[acc] == target[cursor + acc]
                        ):
                            acc += 1
                        step_len = min(acc + 1, len(target) - cursor)
                    elif ml0 >= 3 and len(cont0) >= 1:
                        mode = "tier_b"
                        acc = 0
                        while (
                            acc < min(len(cont0), 24)
                            and cursor + acc < len(target)
                            and cont0[acc] == target[cursor + acc]
                        ):
                            acc += 1
                        step_len = min(max(acc + 1, rng.randint(4, 10)), len(target) - cursor)
                    else:
                        mode = "stage1"
                        step_len = min(rng.randint(3, 12), len(target) - cursor)

                    prev_inflight = target[cursor : cursor + step_len]
                    prev_accept = step_len
                    prev_mode = mode
                    prev_ml = ml0
                    cursor += step_len
                    step += 1

            # Also verify bs=2 batched sync_and_match_batch parity
            py_b2 = py.sync_and_match_batch(
                ["p1_verbatim", "p2_type_hints"],
                [p1_prompt, p2_prompt],
                [p1_target, p2_target],
                prev_modes=["tier_a", "tier_b"],
                prev_accept_lens=[52, 18],
                prev_match_lens=[12, 5],
                anchor_token_ids=[None, None],
                max_draft=127,
                min_match=3,
            )
            cpp_b2 = cpp.sync_and_match_batch(
                ["p1_verbatim", "p2_type_hints"],
                [p1_prompt, p2_prompt],
                [p1_target, p2_target],
                prev_modes=["tier_a", "tier_b"],
                prev_accept_lens=[52, 18],
                prev_match_lens=[12, 5],
                anchor_token_ids=[None, None],
                max_draft=127,
                min_match=3,
            )
            self.assertEqual(cpp_b2, py_b2)
        finally:
            py.close()
            cpp.close()

    def test_vocab_ids_above_262144_21bit_packing(self) -> None:
        py, cpp = self._make_pair()
        try:
            # 248,000 + 262,144 = 510,144 would collide under old 18-bit packing!
            base_a = [248_000, 248_001, 248_002, 248_003, 248_004, 248_005]
            alias_18bit = [t + (1 << 18) for t in base_a[:3]]  # [510144, 510145, 510146]
            high_ids = [1_499_990, 1_499_991, 1_499_992, 1_499_993, 2_097_150, 2_097_151]
            prompt = base_a + [900_001, 900_002, 900_003] + high_ids + [1_200_000, 1_200_001]

            for store in (py, cpp):
                store.seed_prompt("vocab_test", prompt)

            # 1) Append 18-bit aliased tokens -> MUST NOT falsely match base_a!
            for store in (py, cpp):
                _, aligned = store.sync_request(
                    "vocab_test", prompt, alias_18bit, anchor_token_id=alias_18bit[-1]
                )
                self.assertTrue(aligned)
            py_m = py.match("vocab_test", max_draft=16, min_match=3)
            cpp_m = cpp.match("vocab_test", max_draft=16, min_match=3)
            self.assertEqual(py_m, (0, [], 0, 0))
            self.assertEqual(cpp_m, (0, [], 0, 0))

            # 2) Append high vocab IDs up to max 21-bit (2,097,151) -> MUST match exactly!
            out2 = alias_18bit + high_ids
            for store in (py, cpp):
                _, aligned = store.sync_request(
                    "vocab_test", prompt, out2, anchor_token_id=2_097_151
                )
                self.assertTrue(aligned)
            py_m2 = py.match("vocab_test", max_draft=16, min_match=3)
            cpp_m2 = cpp.match("vocab_test", max_draft=16, min_match=3)
            self.assertEqual(cpp_m2, py_m2)
            self.assertEqual(cpp_m2[0], 6)
            self.assertEqual(cpp_m2[1][:2], [1_200_000, 1_200_001])
        finally:
            py.close()
            cpp.close()

    def test_anchor_alignment_guard(self) -> None:
        py, cpp = self._make_pair()
        try:
            prompt = [10, 20, 30, 40, 50, 60, 10, 20, 30]
            for store in (py, cpp):
                store.seed_prompt("req_a", prompt)

            # Correct anchor -> aligned=True, match_len=3, cont=[40, 50, 60, 10, 20, 30]
            r_py = py.sync_and_match_batch(
                ["req_a"], [prompt], [[]], anchor_token_ids=[30], max_draft=8, min_match=3
            )
            r_cpp = cpp.sync_and_match_batch(
                ["req_a"], [prompt], [[]], anchor_token_ids=[30], max_draft=8, min_match=3
            )
            self.assertEqual(r_cpp, r_py)
            self.assertEqual(r_cpp[0], [True])
            self.assertEqual(r_cpp[1], [3])
            self.assertEqual(r_cpp[2], [[40, 50, 60, 10, 20, 30]])

            # Wrong anchor -> aligned=False, match_len=0, cont=[]
            r_py_bad = py.sync_and_match_batch(
                ["req_a"], [prompt], [[]], anchor_token_ids=[999], max_draft=8, min_match=3
            )
            r_cpp_bad = cpp.sync_and_match_batch(
                ["req_a"], [prompt], [[]], anchor_token_ids=[999], max_draft=8, min_match=3
            )
            self.assertEqual(r_cpp_bad, r_py_bad)
            self.assertEqual(r_cpp_bad[0], [False])
            self.assertEqual(r_cpp_bad[1], [0])
            self.assertEqual(r_cpp_bad[2], [[]])

            # Disabled anchor (None / -1) -> aligned=True
            r_py_none = py.sync_and_match_batch(
                ["req_a"], [prompt], [[]], anchor_token_ids=[None], max_draft=8, min_match=3
            )
            r_cpp_none = cpp.sync_and_match_batch(
                ["req_a"], [prompt], [[]], anchor_token_ids=[None], max_draft=8, min_match=3
            )
            self.assertEqual(r_cpp_none, r_py_none)
            self.assertEqual(r_cpp_none[0], [True])
            self.assertEqual(r_cpp_none[1], [3])
        finally:
            py.close()
            cpp.close()

    def test_lru_eviction_and_prompt_truncation(self) -> None:
        # Test C++ engine LRU directly via C-ABI (independent of Python OrderedDict)
        sid = self.raw_lib.bwnvfp4_suffix_store_create(4, 16)
        try:
            toks_24 = (ctypes.c_int64 * 24)(*range(100, 124))
            # Seed key 10 with 24 tokens -> truncated to trailing 16 tokens [108..123]
            self.raw_lib.bwnvfp4_suffix_store_seed_i64(sid, 10, toks_24, 24)
            self.assertEqual(self.raw_lib.bwnvfp4_suffix_store_request_len(sid, 10), 16)
            # Idempotent second seed is a no-op
            self.raw_lib.bwnvfp4_suffix_store_seed_i64(sid, 10, toks_24, 24)
            self.assertEqual(self.raw_lib.bwnvfp4_suffix_store_request_len(sid, 10), 16)

            for k in (20, 30, 40):
                arr = (ctypes.c_int64 * 6)(k, k + 1, k + 2, k + 3, k + 4, k + 5)
                self.raw_lib.bwnvfp4_suffix_store_seed_i64(sid, k, arr, 6)
            self.assertEqual(self.raw_lib.bwnvfp4_suffix_store_active_requests(sid), 4)

            # Touch key 10 via match_batch so key 20 becomes LRU tail
            keys = (ctypes.c_int64 * 1)(10)
            ancs = (ctypes.c_int64 * 1)(123)
            out_cont = (ctypes.c_int64 * 8)()
            out_meta = (ctypes.c_int32 * 5)()
            self.raw_lib.bwnvfp4_suffix_store_match_batch(
                sid, 1, keys, ancs, 8, 3, out_cont, out_meta
            )
            self.assertEqual(out_meta[0], 1)  # aligned to trailing token 123

            # Insert key 50 -> evicts key 20, key 10 survives
            arr50 = (ctypes.c_int64 * 5)(50, 51, 52, 53, 54)
            self.raw_lib.bwnvfp4_suffix_store_seed_i64(sid, 50, arr50, 5)
            self.assertEqual(self.raw_lib.bwnvfp4_suffix_store_active_requests(sid), 4)
            self.assertEqual(self.raw_lib.bwnvfp4_suffix_store_request_len(sid, 20), -1)
            self.assertEqual(self.raw_lib.bwnvfp4_suffix_store_request_len(sid, 10), 16)
            self.assertEqual(self.raw_lib.bwnvfp4_suffix_store_request_len(sid, 50), 5)

            # Stress backward-shift deletion across 600 keys in a 4-slot pool
            for k in range(100, 700):
                arr = (ctypes.c_int64 * 4)(k, k + 1, k + 2, k + 3)
                self.raw_lib.bwnvfp4_suffix_store_seed_i64(sid, k, arr, 4)
            self.assertEqual(self.raw_lib.bwnvfp4_suffix_store_active_requests(sid), 4)
            for k in range(696, 700):
                self.assertEqual(self.raw_lib.bwnvfp4_suffix_store_request_len(sid, k), 4)
            self.assertEqual(self.raw_lib.bwnvfp4_suffix_store_request_len(sid, 695), -1)

            # Erase and clear
            self.raw_lib.bwnvfp4_suffix_store_erase(sid, 699)
            self.assertEqual(self.raw_lib.bwnvfp4_suffix_store_active_requests(sid), 3)
            self.raw_lib.bwnvfp4_suffix_store_clear(sid)
            self.assertEqual(self.raw_lib.bwnvfp4_suffix_store_active_requests(sid), 0)
        finally:
            self.raw_lib.bwnvfp4_suffix_store_destroy(sid)

    def test_streak_and_cooldown_transitions_exhaustive(self) -> None:
        py, cpp = self._make_pair()
        try:
            prompt = [1, 2, 3, 4, 5, 6, 1, 2, 3]
            for store in (py, cpp):
                store.seed_prompt("r", prompt)

            # (mode, accept_len, expected_cooldown, expected_streak)
            sequence = [
                ("tier_a", 4, 4, 0),    # <=8 -> cd=4, streak=0
                ("stage1", 5, 3, 0),    # decrement cd -> 3
                ("tier_b", 12, 2, 0),   # tier_b <16 -> decrement cd -> 2, streak=0
                ("tier_b", 16, 0, 1),   # tier_b >=16 -> cd=0, streak=1
                ("tier_a", 15, 2, 0),   # 9..15 -> cd=2, streak=0
                ("stage1", 8, 1, 0),    # decrement cd -> 1
                ("stage1", 8, 0, 0),    # decrement cd -> 0
                ("tier_a", 16, 1, 0),   # 16..23 -> cd=1, streak=0
                ("tier_a", 23, 1, 0),   # 16..23 -> cd=1, streak=0
                ("tier_a", 24, 0, 0),   # 24..31 -> cd=0, streak=0
                ("tier_a", 31, 0, 0),   # 24..31 -> cd=0, streak=0
                ("tier_a", 32, 0, 1),   # 32..47 -> cd=0, streak=max(streak,1)=1
                ("tier_a", 47, 0, 1),   # stays 1
                ("tier_a", 48, 0, 2),   # >=48 -> streak += 1 (2)
                ("tier_c", 64, 0, 3),   # >=48 -> streak += 1 (3)
                ("tier_d", 36, 0, 3),   # 32..47 keeps max(3, 1) = 3
                ("tier_e", 8, 4, 0),    # <=8 resets streak=0, cd=4
                ("prefill", 1, 4, 0),   # none/prefill is no-op
            ]

            for idx, (mode, acc, exp_cd, exp_st) in enumerate(sequence):
                py.record_outcome("r", mode=mode, accept_len=acc, match_len=6)
                cpp.record_outcome("r", mode=mode, accept_len=acc, match_len=6)
                py_m = py.match("r", max_draft=8, min_match=3)
                cpp_m = cpp.match("r", max_draft=8, min_match=3)
                self.assertEqual(cpp_m, py_m, f"Step {idx} ({mode}, {acc}) parity mismatch")
                self.assertEqual(
                    (cpp_m[2], cpp_m[3]),
                    (exp_cd, exp_st),
                    f"Step {idx} ({mode}, {acc}) expected (cd={exp_cd}, st={exp_st}), got {(cpp_m[2], cpp_m[3])}",
                )
        finally:
            py.close()
            cpp.close()

    def test_step3_no_fallthrough_guard_and_flashinfer_meta_key(self) -> None:
        # 1) Verify MuseHybridSpecController._is_tier_a_eligible matches Step 2 & Step 3
        is_tier_a_eligible = _extract_method_fn(
            OVERLAY_DIR / "muse_hybrid_spec.py",
            "MuseHybridSpecController",
            "_is_tier_a_eligible",
        )

        class DummyController:
            tier_a_min_match = 4
            tier_a_min_cont = 28

        ctrl = DummyController()
        # Cold-start ml=4..9 MUST NOT fall through to Tier A even with long continuation
        for ml in range(4, 10):
            for cl in (28, 32, 48, 128):
                self.assertFalse(
                    is_tier_a_eligible(ctrl, ml, cl, 0, 0),
                    f"Cold-start ml={ml}, cl={cl} must not qualify for Tier A",
                )
        # Cold-start ml >= 10 and cl >= 48 qualifies
        self.assertFalse(is_tier_a_eligible(ctrl, 10, 47, 0, 0))
        self.assertTrue(is_tier_a_eligible(ctrl, 10, 48, 0, 0))
        # Warm streak >= 1 unlocks ml >= 4, cl >= 28
        self.assertTrue(is_tier_a_eligible(ctrl, 4, 28, 0, 1))
        self.assertFalse(is_tier_a_eligible(ctrl, 4, 27, 0, 1))
        # Any active cooldown blocks Tier A
        self.assertFalse(is_tier_a_eligible(ctrl, 16, 128, 1, 2))

        # Verify source uses _is_tier_a_eligible in BOTH Step 2 and Step 3 (all_tier_a)
        hybrid_src = (OVERLAY_DIR / "muse_hybrid_spec.py").read_text(encoding="utf-8")
        self.assertGreaterEqual(
            hybrid_src.count("self._is_tier_a_eligible("),
            2,
            "Both Step 2 and Step 3 must call self._is_tier_a_eligible",
        )
        self.assertIn("MuseLinearStage0CudaGraphRunner", hybrid_src)
        self.assertIn("self.linear_graph_runners", hybrid_src)
        self.assertIn("self.suffix_lookup.sync_and_match_tensors(", hybrid_src)
        self.assertIn("self.suffix_lookup.seed_prompt_tensor(", hybrid_src)
        self.assertIn("self._suffix_out_cont", hybrid_src)
        self.assertIn("if isinstance(cont, torch.Tensor):", hybrid_src)

        # 2) Verify FlashInferAttnBackend._verify_prefill_meta_key isolates K=16, 64, 128
        meta_key_fn = _extract_method_fn(
            OVERLAY_DIR / "flashinfer_backend.py",
            "FlashInferAttnBackend",
            "_verify_prefill_meta_key",
        )

        class DummyMode:
            def __init__(self, target_verify: bool):
                self._tv = target_verify

            def is_target_verify(self) -> bool:
                return self._tv

        class DummySpec:
            def __init__(self, draft_token_num=None, custom_mask=None):
                self.draft_token_num = draft_token_num
                self.custom_mask = custom_mask

        tv = DummyMode(True)
        dllm = DummyMode(False)

        k16 = meta_key_fn(1, tv, DummySpec(draft_token_num=16, custom_mask=None))
        k64 = meta_key_fn(1, tv, DummySpec(draft_token_num=64, custom_mask=None))
        k128 = meta_key_fn(1, tv, DummySpec(draft_token_num=128, custom_mask=None))
        cm32 = meta_key_fn(1, tv, DummySpec(draft_token_num=32, custom_mask=True))
        cm64 = meta_key_fn(1, tv, DummySpec(draft_token_num=64, custom_mask=True))
        k1_causal = meta_key_fn(1, tv, DummySpec(draft_token_num=1, custom_mask=None))
        k1_cm = meta_key_fn(1, tv, DummySpec(draft_token_num=1, custom_mask=True))
        no_k = meta_key_fn(1, tv, DummySpec(draft_token_num=None, custom_mask=None))
        dllm_k = meta_key_fn(1, dllm, None)

        self.assertEqual(k16, (1, 16))
        self.assertEqual(k64, (1, 64))
        self.assertEqual(k128, (1, 128))
        self.assertEqual(no_k, 1)
        self.assertEqual(dllm_k, 1)
        # All distinct (including no Python True==1 collision!)
        distinct_keys = {k16, k64, k128, cm32, cm64, k1_causal, k1_cm, no_k}
        self.assertEqual(len(distinct_keys), 8)

        # 3) Verify MuseLinearStage0CudaGraphRunner structure and fallback safety
        runner_src = (OVERLAY_DIR / "muse_tree_graph_runner.py").read_text(encoding="utf-8")
        self.assertIn("class MuseLinearStage0CudaGraphRunner(DecodeCudaGraphRunner):", runner_src)
        self.assertIn("verify_k in (64, 128)", runner_src)
        self.assertIn("DFlashVerifyInput(", runner_src)
        self.assertIn("custom_mask=None", runner_src)

        # 4) Verify automatic fallback to pure Python when unbuilt (zero crash)
        old_env = os.environ.get("BLACKWELL_NVFP4_SUFFIX_LIB")
        try:
            os.environ["BLACKWELL_NVFP4_SUFFIX_LIB"] = "/nonexistent/libsuffix_matcher.so"
            fallback_store = MuseSuffixLookup(backend="auto", lib_path="/nonexistent/none.so")
            try:
                self.assertIn(fallback_store.backend_name, ("torch", "python"))
                fallback_store.seed_prompt("fb", [1, 2, 3, 4, 5, 1, 2, 3])
                ml, cont, cd, st = fallback_store.match("fb", max_draft=4, min_match=3)
                self.assertEqual((ml, cont, cd, st), (3, [4, 5, 1, 2], 0, 0))
            finally:
                fallback_store.close()
        finally:
            if old_env is None:
                os.environ.pop("BLACKWELL_NVFP4_SUFFIX_LIB", None)
            else:
                os.environ["BLACKWELL_NVFP4_SUFFIX_LIB"] = old_env

    def test_optional_torch_ops_backend_if_available(self) -> None:
        torch_mod = muse_suffix_lookup._try_get_torch_ops()
        if torch_mod is None:
            self.skipTest("torch.ops.blackwell_nvfp4 is not installed in this Python env")
        py = MuseSuffixLookup(backend="python")
        to = MuseSuffixLookup(backend="torch")
        try:
            prompt = [1000, 1001, 1002, 1003, 1004, 1005, 1000, 1001, 1002]
            prompt_t = torch_mod.tensor(prompt, dtype=torch_mod.int64)
            py.seed_prompt("t0", prompt)
            to.seed_prompt_tensor("t0", prompt_t)
            self.assertEqual(
                to.match("t0", max_draft=8, min_match=3),
                py.match("t0", max_draft=8, min_match=3),
            )
            # Zero-copy tensor fast path parity via torch.ops.blackwell_nvfp4
            prev_toks = torch_mod.tensor([[1003, 1004, 0, 0]], dtype=torch_mod.int64)
            prev_lens = torch_mod.tensor([2], dtype=torch_mod.int32)
            prev_modes = torch_mod.tensor([MODE_STAGE0_LINEAR], dtype=torch_mod.int32)
            prev_mls = torch_mod.tensor([3], dtype=torch_mod.int32)
            anchors = torch_mod.tensor([1004], dtype=torch_mod.int64)
            out_cont_to = torch_mod.zeros((1, 8), dtype=torch_mod.int64)
            out_meta_to = torch_mod.zeros((1, 5), dtype=torch_mod.int32)
            out_cont_py = torch_mod.zeros((1, 8), dtype=torch_mod.int64)
            out_meta_py = torch_mod.zeros((1, 5), dtype=torch_mod.int32)
            req_keys = torch_mod.zeros((1,), dtype=torch_mod.int64)
            to.sync_and_match_tensors(
                ["t0"],
                prev_toks,
                prev_lens,
                prev_modes,
                prev_mls,
                anchors,
                max_draft=8,
                min_match=3,
                out_cont_tokens=out_cont_to,
                out_meta=out_meta_to,
                req_keys_cpu=req_keys,
            )
            py.sync_and_match_tensors(
                ["t0"],
                prev_toks,
                prev_lens,
                prev_modes,
                prev_mls,
                anchors,
                max_draft=8,
                min_match=3,
                out_cont_tokens=out_cont_py,
                out_meta=out_meta_py,
            )
            self.assertEqual(out_meta_to.tolist(), out_meta_py.tolist())
            cl = int(out_meta_to[0, 2].item())
            self.assertEqual(out_cont_to[0, :cl].tolist(), out_cont_py[0, :cl].tolist())
        finally:
            py.close()
            to.close()

    def test_zero_copy_tensor_fast_path_parity_and_latency(self) -> None:
        """Verify zero-copy `seed_prompt_tensor` + `sync_and_match_tensors` parity and speed
        on a 16K repetitive code prompt (2,000 steps, 16-entry ring) plus 64K seed."""
        rng = random.Random(1337)
        # Build a 16K repetitive code prompt with many repeated 3-grams (fills Ring16).
        block = [rng.randint(100, 4000) for _ in range(512)]
        prompt_16k: List[int] = []
        for rep in range(32):
            prompt_16k.extend(block)
            prompt_16k[len(prompt_16k) - 1] = 50000 + rep
        c_prompt_16k = (ctypes.c_int64 * len(prompt_16k))(*prompt_16k)

        py, cpp = self._make_pair(max_requests=16, max_prompt_tokens=65536)
        try:
            py.seed_prompt_tensor("rep0", c_prompt_16k)
            cpp.seed_prompt_tensor("rep0", c_prompt_16k)

            # Verify bit-for-bit parity over 400 steps using zero-copy preallocated buffers
            prev_buf = (ctypes.c_int64 * 8)()
            lens_buf = (ctypes.c_int32 * 1)(4)
            modes_buf = (ctypes.c_int32 * 1)(MODE_STAGE0_LINEAR)
            mls_buf = (ctypes.c_int32 * 1)(8)
            anc_buf = (ctypes.c_int64 * 1)()
            keys_buf = (ctypes.c_int64 * 1)()
            out_cont_cpp = (ctypes.c_int64 * 128)()
            out_meta_cpp = (ctypes.c_int32 * 5)()
            out_cont_py = (ctypes.c_int64 * 128)()
            out_meta_py = (ctypes.c_int32 * 5)()

            for s in range(400):
                off = (s * 4) % (len(prompt_16k) - 8)
                for j in range(4):
                    prev_buf[j] = prompt_16k[off + j]
                anc_buf[0] = prompt_16k[off + 3]
                modes_buf[0] = (s % 3) + 1
                cpp.sync_and_match_tensors(
                    ["rep0"],
                    prev_buf,
                    lens_buf,
                    modes_buf,
                    mls_buf,
                    anc_buf,
                    max_draft=127,
                    min_match=3,
                    out_cont_tokens=out_cont_cpp,
                    out_meta=out_meta_cpp,
                    req_keys_cpu=keys_buf,
                    prev_tokens_stride=8,
                )
                py.sync_and_match_tensors(
                    ["rep0"],
                    prev_buf,
                    lens_buf,
                    modes_buf,
                    mls_buf,
                    anc_buf,
                    max_draft=127,
                    min_match=3,
                    out_cont_tokens=out_cont_py,
                    out_meta=out_meta_py,
                    prev_tokens_stride=8,
                )
                self.assertEqual(list(out_meta_cpp), list(out_meta_py), f"Meta mismatch at step {s}")
                cl = out_meta_cpp[2]
                self.assertEqual(
                    out_cont_cpp[:cl], out_cont_py[:cl], f"Cont mismatch at step {s}"
                )

            # Benchmark on 16K repetitive code prompt (2,000 steps):
            # Compare Python fallback vs C++ list API vs C++ zero-copy tensor/buffer API.
            py.clear()
            cpp.clear()
            py.seed_prompt("bench", prompt_16k)
            cpp.seed_prompt_tensor("bench", c_prompt_16k)

            slices_list = [
                (prompt_16k[(s * 4) % 16000 : (s * 4) % 16000 + 4], prompt_16k[(s * 4) % 16000 + 3])
                for s in range(256)
            ]
            slices_c = [
                ((ctypes.c_int64 * 8)(*toks, 0, 0, 0, 0), anc)
                for toks, anc in slices_list
            ]

            # 1) Pure Python sync_and_match_batch (2,000 steps)
            py_committed: List[int] = []
            t0 = time.perf_counter()
            for s in range(2000):
                toks, anc = slices_list[s & 255]
                py.sync_and_match_batch(
                    ["bench"],
                    [prompt_16k],
                    [py_committed],
                    inflight_tokens=[toks],
                    prev_modes=["tier_a"],
                    prev_accept_lens=[4],
                    prev_match_lens=[8],
                    anchor_token_ids=[anc],
                    max_draft=127,
                    min_match=3,
                )
                py_committed.extend(toks)
            py_us = ((time.perf_counter() - t0) * 1e6) / 2000.0

            # 2) C++ ctypes list API (2,000 steps, after slice + buffer reuse optimization)
            cpp_list_committed: List[int] = []
            cpp.clear()
            cpp.seed_prompt_tensor("bench", c_prompt_16k)
            t0 = time.perf_counter()
            for s in range(2000):
                toks, anc = slices_list[s & 255]
                cpp.sync_and_match_batch(
                    ["bench"],
                    [prompt_16k],
                    [cpp_list_committed],
                    inflight_tokens=[toks],
                    prev_modes=["tier_a"],
                    prev_accept_lens=[4],
                    prev_match_lens=[8],
                    anchor_token_ids=[anc],
                    max_draft=127,
                    min_match=3,
                )
                cpp_list_committed.extend(toks)
            cpp_list_us = ((time.perf_counter() - t0) * 1e6) / 2000.0

            # 3) C++ zero-copy sync_and_match_tensors (2,000 steps, 0 list marshaling)
            cpp.clear()
            cpp.seed_prompt_tensor("bench", c_prompt_16k)
            rids_1 = ["bench"]
            modes_buf[0] = MODE_STAGE0_LINEAR
            t0 = time.perf_counter()
            for s in range(2000):
                buf, anc = slices_c[s & 255]
                anc_buf[0] = anc
                cpp.sync_and_match_tensors(
                    rids_1,
                    buf,
                    lens_buf,
                    modes_buf,
                    mls_buf,
                    anc_buf,
                    max_draft=127,
                    min_match=3,
                    out_cont_tokens=out_cont_cpp,
                    out_meta=out_meta_cpp,
                    req_keys_cpu=keys_buf,
                    prev_tokens_stride=8,
                )
            cpp_zc_us = ((time.perf_counter() - t0) * 1e6) / 2000.0

            # 4) 64K seed: Python vs C++ zero-copy seed_prompt_tensor
            prompt_64k = [rng.randint(10, 200000) for _ in range(65536)]
            c_prompt_64k = (ctypes.c_int64 * 65536)(*prompt_64k)
            t0 = time.perf_counter()
            py.seed_prompt("seed64k", prompt_64k)
            py_seed_ms = (time.perf_counter() - t0) * 1e3
            t0 = time.perf_counter()
            cpp.seed_prompt_tensor("seed64k", c_prompt_64k)
            cpp_seed_ms = (time.perf_counter() - t0) * 1e3

            print(
                f"\n[BENCH 16K REPETITIVE 2k STEPS] python={py_us:.2f} us/step | "
                f"ctypes_list={cpp_list_us:.2f} us/step | "
                f"zero_copy_tensors={cpp_zc_us:.2f} us/step ({py_us / max(cpp_zc_us, 1e-6):.1f}x faster) | "
                f"64K seed: python={py_seed_ms:.2f} ms vs zero_copy={cpp_seed_ms:.2f} ms "
                f"({py_seed_ms / max(cpp_seed_ms, 1e-6):.1f}x faster)"
            )
            self.assertLess(
                cpp_zc_us,
                py_us,
                f"Zero-copy tensor path ({cpp_zc_us:.2f} us) must beat Python ({py_us:.2f} us)",
            )
            self.assertLess(
                cpp_seed_ms,
                5.0,
                f"64K zero-copy seed expected < 5.0 ms, got {cpp_seed_ms:.2f} ms",
            )
        finally:
            py.close()
            cpp.close()

    def test_real_native_latency_targets(self) -> None:
        rng = random.Random(42)
        # 1) 64K-token prompt seed latency (average over 5 seeds)
        prompt_64k = [rng.randint(10, 200000) for _ in range(65536)]
        c_prompt_64k = (ctypes.c_int64 * 65536)(*prompt_64k)

        sid_seed = self.raw_lib.bwnvfp4_suffix_store_create(16, 65536)
        seed_ms_samples: List[float] = []
        try:
            # Warmup
            self.raw_lib.bwnvfp4_suffix_store_seed_i64(sid_seed, 1, c_prompt_64k, 65536)
            for k in range(2, 7):
                t0 = time.perf_counter()
                self.raw_lib.bwnvfp4_suffix_store_seed_i64(sid_seed, k, c_prompt_64k, 65536)
                t1 = time.perf_counter()
                seed_ms_samples.append((t1 - t0) * 1e3)
        finally:
            self.raw_lib.bwnvfp4_suffix_store_destroy(sid_seed)

        # 2) Steady-state per-step C++ sync_and_match_batch latency (50,000 steps)
        # Measure in 1,000-step batches to keep timer noise negligible while measuring
        # real C-ABI + SuffixMatcherEngine work (append + record_outcome + match).
        prompt_16k = [rng.randint(10, 100000) for _ in range(16384)]
        c_prompt_16k = (ctypes.c_int64 * 16384)(*prompt_16k)
        sid = self.raw_lib.bwnvfp4_suffix_store_create(256, 65536)
        try:
            self.raw_lib.bwnvfp4_suffix_store_seed_i64(sid, 1, c_prompt_16k, 16384)
            req_keys = (ctypes.c_int64 * 1)(1)
            prev_tokens = (ctypes.c_int64 * 8)()
            prev_lens = (ctypes.c_int32 * 1)(4)
            prev_modes = (ctypes.c_int32 * 1)(MODE_STAGE0_LINEAR)
            prev_mls = (ctypes.c_int32 * 1)(12)
            anchor_ids = (ctypes.c_int64 * 1)()
            out_cont = (ctypes.c_int64 * 128)()
            out_meta = (ctypes.c_int32 * 5)()

            fn = self.raw_lib.bwnvfp4_suffix_store_sync_and_match_batch
            # Warmup 2,000 steps
            for s in range(2000):
                off = (s * 4) % 16000
                for j in range(4):
                    prev_tokens[j] = prompt_16k[off + j]
                anchor_ids[0] = prompt_16k[off + 3]
                fn(
                    sid, 1, req_keys, prev_tokens, 8, prev_lens, prev_modes,
                    prev_mls, anchor_ids, 127, 3, out_cont, out_meta
                )

            # Reset to clean 16K request before timed run
            self.raw_lib.bwnvfp4_suffix_store_clear(sid)
            self.raw_lib.bwnvfp4_suffix_store_seed_i64(sid, 1, c_prompt_16k, 16384)

            batch_steps = 1000
            num_batches = 50
            step_us_batches: List[float] = []
            # Pre-populate a small ring of 4-token slices so Python loop overhead
            # is minimized (we still measure the full ctypes C-ABI call per step).
            slices = []
            for b in range(256):
                off = (b * 4) % 16000
                buf = (ctypes.c_int64 * 8)(
                    prompt_16k[off],
                    prompt_16k[off + 1],
                    prompt_16k[off + 2],
                    prompt_16k[off + 3],
                    0,
                    0,
                    0,
                    0,
                )
                slices.append((buf, prompt_16k[off + 3]))

            for b in range(num_batches):
                t0 = time.perf_counter()
                for s in range(batch_steps):
                    buf, anc = slices[s & 255]
                    anchor_ids[0] = anc
                    fn(
                        sid, 1, req_keys, buf, 8, prev_lens, prev_modes,
                        prev_mls, anchor_ids, 127, 3, out_cont, out_meta
                    )
                t1 = time.perf_counter()
                step_us_batches.append(((t1 - t0) * 1e6) / batch_steps)
                # Keep request length realistic (~16K..24K) across 50K steps
                if (b + 1) % 2 == 0:
                    self.raw_lib.bwnvfp4_suffix_store_clear(sid)
                    self.raw_lib.bwnvfp4_suffix_store_seed_i64(sid, 1, c_prompt_16k, 16384)
            self.assertEqual(out_meta[0], 1)
            self.assertGreaterEqual(out_meta[1], 3)
        finally:
            self.raw_lib.bwnvfp4_suffix_store_destroy(sid)

        median_us = statistics.median(step_us_batches)
        p95_us = sorted(step_us_batches)[int(0.95 * (len(step_us_batches) - 1))]
        seed_median_ms = statistics.median(seed_ms_samples)

        print(
            f"\n[BENCH] C++ sync_and_match_batch (50k steps, ctypes C-ABI, 16K prompt): "
            f"median={median_us:.3f} us/step, p95={p95_us:.3f} us/step | "
            f"64K seed median={seed_median_ms:.2f} ms"
        )
        # Note: ctypes call itself adds ~0.4-0.6 us in CPython; total must still be < 2.0 us/step.
        self.assertLess(
            median_us,
            2.0,
            f"Expected median C++ sync_and_match_batch < 2.0 us/step, got {median_us:.3f} us/step",
        )

    def test_phase6_shadow_views_no_bleed_raw_priority_and_erase_cleanup(self) -> None:
        """Verify Format-Aware Shadow Views: JSON/diff match, zero cross-arena bleed,
        raw tie-priority, memory cleanup on erase, and safe no-op seed after erase."""
        cpp = MuseSuffixLookup(
            max_requests=16,
            max_prompt_index_tokens=65536,
            backend="ctypes",
            lib_path=self.lib_path,
        )
        try:
            # Raw prompt tokens: lines of code [100..159]
            raw_prompt = list(range(100, 160))
            # Shadow view 0 (JSON-escaped): different line-break tokens [5000..5039]
            json_view = list(range(5000, 5040))
            # Shadow view 1 (unified diff ' '): [6000..6039]
            diff_space = list(range(6000, 6040))
            # Shadow view 2 (unified diff '-'): [7000..7039]
            diff_minus = list(range(7000, 7040))
            # Shadow view 3 (unified diff '+'): [8000..8039]
            diff_plus = list(range(8000, 8040))
            # Add a shared 5-gram [200, 201, 202, 203, 204] to BOTH raw (followed by 999)
            # and shadow (followed by 888) to verify strict raw-priority tie breaking.
            raw_prompt.extend([200, 201, 202, 203, 204, 999, 998, 997])
            json_view.extend([200, 201, 202, 203, 204, 888, 887, 886])

            cpp.seed_prompt("r_shadow", raw_prompt)
            packed = (
                json_view + [-1] + diff_space + [-1] + diff_minus + [-1] + diff_plus
            )
            cpp.seed_shadow("r_shadow", packed)
            self.assertEqual(cpp.shadow_arena_count("r_shadow"), 4)

            # 1. JSON-escaped shadow hit
            cpp.append_tokens("r_shadow", [5010, 5011, 5012, 5013])
            ml, cont, _, _ = cpp.match("r_shadow", max_draft=64, min_match=3)
            self.assertEqual(ml, 4)
            # Must stop cleanly at the end of json_view (never bleed into diff_space 6000.. or emit -1)
            self.assertEqual(cont[:5], [5014, 5015, 5016, 5017, 5018])
            self.assertNotIn(-1, cont)
            self.assertTrue(all(t < 6000 for t in cont))

            # 2. Unified-diff space / minus / plus shadow hits (no bleed across views)
            for base_tok in (6005, 7005, 8005):
                cpp.append_tokens("r_shadow", [99999, base_tok, base_tok + 1, base_tok + 2])
                ml, cont, _, _ = cpp.match("r_shadow", max_draft=64, min_match=3)
                self.assertEqual(ml, 3)
                self.assertEqual(cont[:4], [base_tok + 3, base_tok + 4, base_tok + 5, base_tok + 6])
                self.assertNotIn(-1, cont)
                self.assertEqual(len(cont), 32)  # 40 - 8 tokens remaining in arena

            # 3. Raw priority tie-break: equal 5-gram length -> raw (999) beats shadow (888)
            cpp.append_tokens("r_shadow", [99998, 200, 201, 202, 203, 204])
            ml, cont, _, _ = cpp.match("r_shadow", max_draft=8, min_match=3)
            self.assertEqual(ml, 5)
            self.assertEqual(cont[:3], [999, 998, 997])

            # 4. Erase frees all shadow arenas and prevents resurrection on late seed_shadow
            cpp.erase("r_shadow")
            self.assertEqual(cpp.shadow_arena_count("r_shadow"), 0)
            cpp.seed_shadow("r_shadow", [5000, 5001, 5002, 5003, 5004])
            self.assertEqual(cpp.shadow_arena_count("r_shadow"), 0)
        finally:
            cpp.close()

    def test_phase6_general_anchor_jump_and_cursor_next_line_reacquire(self) -> None:
        """Verify zero-field-name general sibling-string/divider anchor jump AND
        cursor-tracked next-line re-acquisition (including deletions and max-2 miss backoff)."""
        cpp = MuseSuffixLookup(
            max_requests=16,
            max_prompt_index_tokens=65536,
            backend="ctypes",
            lib_path=self.lib_path,
        )
        try:
            NL = 198
            J_OPEN_A, J_OPEN_B = 1217, 392  # e.g. '":' + ' "' (general RFC 8259)
            DIV_TOK = 144832  # e.g. '=======\n' (general block divider)
            cpp.configure_markers(
                json_open_flat=[J_OPEN_A, J_OPEN_B],
                json_open_lens=[2],
                divider_flat=[DIV_TOK],
                divider_lens=[1],
                newline_ids=[NL],
                newline_pairs_flat=[72, 90],  # ('\\', 'n') split JSON newline
            )

            # Multi-line file in prompt: 6 lines of 10 tokens each separated by NL
            lines = [
                [1000 + l * 20 + i for i in range(10)] + [NL] for l in range(6)
            ]
            raw_prompt = [t for ln in lines for t in ln]

            # --- Part A: Unseen JSON schema (e.g. "before"/"after", ZERO hard-coded names) ---
            rid_json = "r_json_unseen"
            cpp.seed_prompt(rid_json, raw_prompt)
            # Shadow JSON view uses shifted tokens [20000..] with split ('\\', 'n') newlines
            j_lines = [
                [20000 + l * 20 + i for i in range(10)] + [72, 90] for l in range(6)
            ]
            j_view = [t for ln in j_lines for t in ln]
            cpp.seed_shadow(rid_json, j_view)

            # Model opens arbitrary unseen key `"before": "` and copies 3 lines (36 tokens)
            cpp.append_tokens(rid_json, [9001, J_OPEN_A, J_OPEN_B])
            # First 3 tokens of line 0 match shadow view -> sets cur_span_output_start
            cpp.append_tokens(rid_json, j_lines[0][:3])
            ml, cont, _, _ = cpp.match(rid_json, max_draft=64, min_match=3)
            self.assertEqual(ml, 3)
            self.assertEqual(cont[:7], j_lines[0][3:10])
            # Burst accepts remainder of lines 0..2 + closing quote token 9002
            burst = j_lines[0][3:] + j_lines[1] + j_lines[2] + [9002]
            cpp.append_tokens(rid_json, burst)
            # Model emits unseen sibling key `, "after": "` (zero hard-coded field names!)
            cpp.append_tokens(rid_json, [9003, 9004, J_OPEN_A, J_OPEN_B])
            # Step-0 jump fires BEFORE a single token of "after" is generated!
            ml, cont, _, _ = cpp.match(rid_json, max_draft=64, min_match=3)
            self.assertEqual(ml, 16)
            self.assertEqual(cont[: len(j_lines[0])], j_lines[0])
            # One-shot: next mismatch does NOT loop anchor jump
            cpp.append_tokens(rid_json, [88881])

            # --- Part B: Block-divider jump (`=======\n`) + leading-NL skip + Cursor Re-Acquire ---
            # Prepend a leading NL before line 0 in raw_prompt so `<<<<<<< SEARCH\n` + line 0
            # matches INCLUDING the leading NL (the exact real-world off-by-1 trap!).
            rid_sr = "r_sr_cursor"
            cpp.seed_prompt(rid_sr, [9999, NL] + raw_prompt)
            # Model emits `<<<<<<< SEARCH\n` then line 0..3 + `=======\n` (DIV_TOK)
            cpp.append_tokens(rid_sr, [77701, NL])
            cpp.append_tokens(rid_sr, lines[0][:4])
            ml, _, _, _ = cpp.match(rid_sr, max_draft=64, min_match=3)
            self.assertEqual(ml, 5)  # includes leading NL!
            # Burst accepts lines 0..3 + DIV_TOK (`=======\n`) in ONE step!
            # Note: DIV_TOK must be recognized as newline-ending (like `=======\n` in real BPE).
            cpp.configure_markers(
                json_open_flat=[J_OPEN_A, J_OPEN_B],
                json_open_lens=[2],
                divider_flat=[DIV_TOK],
                divider_lens=[1],
                newline_ids=[NL, DIV_TOK],
                newline_pairs_flat=[72, 90],
            )
            cpp.append_tokens(rid_sr, lines[0][4:] + lines[1] + lines[2] + lines[3] + [DIV_TOK])
            # Step-0 divider jump MUST skip the leading NL and land on exact Token 0 of line 0!
            ml, cont, _, _ = cpp.match(rid_sr, max_draft=64, min_match=3)
            self.assertEqual(ml, 16)
            self.assertEqual(cont[: len(lines[0])], lines[0])

            # Now simulate localized edit on line 1: line 0 accepted cleanly, then
            # 5 fresh edited tokens on line 1 ending in NL -> Case 3B jumps straight to line 2!
            cpp.append_tokens(rid_sr, lines[0])
            ml, _, _, _ = cpp.match(rid_sr, max_draft=64, min_match=3)
            self.assertGreaterEqual(ml, 10)  # cursor already armed by anchor jump
            cpp.append_tokens(rid_sr, [66001, 66002, 66003, 66004, NL])
            ml, cont, _, _ = cpp.match(rid_sr, max_draft=64, min_match=3)
            self.assertEqual(ml, 3)  # routes to Tier-B hybrid graft on Muse (not blind Tier-A!)
            self.assertEqual(cont[:10], lines[2][:10])

            # Simulate line 2 DELETED: model rejects line 2 and emits first token of line 3
            cpp.append_tokens(rid_sr, [lines[3][0]])
            ml, cont, _, _ = cpp.match(rid_sr, max_draft=64, min_match=3)
            self.assertEqual(ml, 3)  # Case 3A also returns min_match=3 for Tier-B safety
            self.assertEqual(cont[:9], lines[3][1:10])

            # --- Part C: Fresh-gen protection (6-tok boilerplate does NOT arm cursor;
            #             and once armed on >=16-tok span, max-2 miss backoff disables it) ---
            rid_fresh = "r_fresh_backoff"
            cpp.seed_prompt(rid_fresh, raw_prompt)
            # Short 6-token boilerplate match MUST NOT arm cursor jumps!
            cpp.append_tokens(rid_fresh, lines[0][:6])
            ml_short, _, _, _ = cpp.match(rid_fresh, max_draft=64, min_match=3)
            self.assertEqual(ml_short, 6)
            cpp.append_tokens(rid_fresh, [55001, NL])
            ml_no_jump, _, _, _ = cpp.match(rid_fresh, max_draft=64, min_match=3)
            self.assertEqual(ml_no_jump, 0)

            # Long >=16-tok match arms cursor, then 2 misses on Case 3A disable it cleanly
            cpp.append_tokens(rid_fresh, lines[0] + lines[1])
            ml_long, _, _, _ = cpp.match(rid_fresh, max_draft=64, min_match=3)
            self.assertGreaterEqual(ml_long, 12)
            # 1st miss on Case 3A [NL, first_tok_of_line2] (1-tok decode steps) -> miss_count = 1
            for tok in (55002, NL, lines[2][0]):
                cpp.append_tokens(rid_fresh, [tok])
            ml1, _, _, _ = cpp.match(rid_fresh, max_draft=64, min_match=3)
            self.assertEqual(ml1, 3)
            cpp.append_tokens(rid_fresh, [55003])  # 1-tok reject -> miss_count = 1
            # 2nd miss on Case 3A [NL, first_tok_of_line3] -> miss_count = 2 -> disabled!
            for tok in (NL, lines[3][0]):
                cpp.append_tokens(rid_fresh, [tok])
            ml2, _, _, _ = cpp.match(rid_fresh, max_draft=64, min_match=3)
            self.assertEqual(ml2, 3)
            cpp.append_tokens(rid_fresh, [55004])  # 1-tok reject -> miss_count = 2
            # 3rd trigger: cursor jump MUST be disabled (ml == 0)!
            for tok in (NL, lines[4][0]):
                cpp.append_tokens(rid_fresh, [tok])
            ml3, cont3, _, _ = cpp.match(rid_fresh, max_draft=64, min_match=3)
            self.assertEqual(ml3, 0)
            self.assertEqual(cont3, [])
        finally:
            cpp.close()

    def test_phase6_shadow_match_latency_under_10us(self) -> None:
        """Verify match latency stays well under 10 us/step even with 4x 16K shadow arenas."""
        rng = random.Random(20261222)
        cpp = MuseSuffixLookup(
            max_requests=8,
            max_prompt_index_tokens=65536,
            backend="ctypes",
            lib_path=self.lib_path,
        )
        try:
            raw_16k = [rng.randint(10, 80000) for _ in range(16384)]
            sh0 = [rng.randint(80001, 140000) for _ in range(16384)]
            sh1 = [rng.randint(140001, 200000) for _ in range(16384)]
            sh2 = [rng.randint(200001, 260000) for _ in range(16384)]
            sh3 = [rng.randint(260001, 320000) for _ in range(16384)]
            cpp.configure_markers([1217, 392], [2], [144832], [1], [198], [72, 90])
            cpp.seed_prompt("r_lat", raw_16k)
            cpp.seed_shadow("r_lat", sh0 + [-1] + sh1 + [-1] + sh2 + [-1] + sh3)
            self.assertEqual(cpp.shadow_arena_count("r_lat"), 4)

            # Warm up and time 2,000 steps hitting shadow arena 0
            cpp.append_tokens("r_lat", sh0[500:506])
            t0 = time.perf_counter()
            for s in range(2000):
                off = 500 + (s % 4000)
                cpp.append_tokens("r_lat", sh0[off : off + 3])
                ml, cont, _, _ = cpp.match("r_lat", max_draft=63, min_match=3)
                self.assertGreaterEqual(ml, 3)
                self.assertGreater(len(cont), 0)
            us_per_step = ((time.perf_counter() - t0) * 1e6) / 2000.0
            print(f"\n[BENCH] Phase 6 4x16K shadow + markers append+match: {us_per_step:.2f} us/step")
            self.assertLess(us_per_step, 10.0)
        finally:
            cpp.close()

    def test_p0_7a_async_shadow_request_isolation_forced_interleaving(self) -> None:
        """Reproduce Codex P0 #7a exact 5-step interleaving and verify zero leakage
        across SuffixMatcher (Python), MuseSuffixLookup (Python), and MuseSuffixLookup
        (real compiled C++20 ctypes backend), including both rid-based and req_key callbacks."""
        pkg_py = REPO_ROOT / "python"
        if str(pkg_py) not in sys.path:
            sys.path.insert(0, str(pkg_py))
        from blackwell_nvfp4.ops.suffix import SuffixMatcher
        from blackwell_nvfp4.ops.suffix_shadow import AsyncShadowSeeder

        def _pack(views: List[List[int]]) -> List[int]:
            out: List[int] = []
            for idx, v in enumerate(views):
                if idx > 0:
                    out.append(-1)
                out.extend(v)
            return out

        class _BlockingShadowProfile:
            def __init__(self) -> None:
                self.first_started = threading.Event()
                self.release_first = threading.Event()
                self.second_done = threading.Event()
                self._call_count = 0
                self._lock = threading.Lock()

            def build_shadow_views(
                self, prompt_ids: Sequence[int], *, max_prompt_tokens: int = 262144
            ) -> List[List[int]]:
                with self._lock:
                    self._call_count += 1
                    call_num = self._call_count
                if call_num == 1:
                    self.first_started.set()
                    self.release_first.wait(timeout=5.0)
                    return [[1, 2, 3, 4, 5]]
                self.second_done.set()
                return [[700, 701, 702, 703]]

        def _run_case(mode: str, use_key_binding: bool) -> None:
            prof = _BlockingShadowProfile()
            seeder = AsyncShadowSeeder(prof, min_prompt_tokens=1, max_workers=2)
            if mode == "ops_python":
                store = SuffixMatcher(max_requests=16, max_prompt_tokens=4096, use_native=False)
            elif mode == "muse_python":
                store = MuseSuffixLookup(max_requests=16, max_prompt_index_tokens=4096, backend="python")
            else:
                store = MuseSuffixLookup(
                    max_requests=16,
                    max_prompt_index_tokens=4096,
                    backend="ctypes",
                    lib_path=self.lib_path,
                )

            def _seed(rid: str, toks: List[int]) -> Optional[int]:
                if isinstance(store, SuffixMatcher):
                    store.seed(rid, toks)
                else:
                    store.seed_prompt(rid, toks)
                return store.get_req_key(rid)

            def _append(rid: str, toks: List[int]) -> None:
                if isinstance(store, SuffixMatcher):
                    store.append(rid, toks)
                else:
                    store.append_tokens(rid, toks)

            def _match(rid: str) -> Tuple[int, List[int]]:
                if isinstance(store, SuffixMatcher):
                    _, ml, cont, _, _ = store.match(rid, max_draft=8, min_match=3)
                    return ml, cont
                ml, cont, _, _ = store.match(rid, max_draft=8, min_match=3)
                return ml, cont

            try:
                # 1. Start shadow construction for request "r" containing [1, 2, 3, 4].
                old_key = _seed("r", [100, 101, 102, 103])
                self.assertIsNotNone(old_key)

                def _cb_old(_rid: str, views: List[List[int]], _k: Optional[int] = old_key) -> None:
                    packed = _pack(views)
                    if use_key_binding and _k is not None:
                        store.seed_shadow_for_key(_k, packed)
                    else:
                        store.seed_shadow(_rid, packed)

                seeder.submit("r", [1, 2, 3, 4], _cb_old)
                # 2. Block the background worker mid-tokenization.
                self.assertTrue(prof.first_started.wait(timeout=3.0))

                # 3. Cancel and erase "r".
                seeder.cancel("r")
                store.erase("r")

                # 4. Create a brand new request "r" with a different prompt,
                #    AND re-activate "r" in AsyncShadowSeeder (ABA condition!).
                new_key = _seed("r", [900, 901, 902, 903, 904])
                self.assertIsNotNone(new_key)
                self.assertNotEqual(old_key, new_key)

                def _cb_new(_rid: str, views: List[List[int]], _k: Optional[int] = new_key) -> None:
                    packed = _pack(views)
                    if use_key_binding and _k is not None:
                        store.seed_shadow_for_key(_k, packed)
                    else:
                        store.seed_shadow(_rid, packed)

                seeder.submit("r", [700, 701, 702, 703], _cb_new)
                self.assertTrue(prof.second_done.wait(timeout=3.0))
                seeder.wait("r", timeout=3.0)

                # 5. Resume the original blocked worker and wait for full drain.
                prof.release_first.set()
                seeder._pool.shutdown(wait=True)

                # Verify new request "r" matches its own shadow [700, 701, 702] -> [703]
                # AND does NOT leak the old request's continuation [4, 5] for [1, 2, 3]!
                _append("r", [1, 2, 3])
                ml_leak, cont_leak = _match("r")
                self.assertEqual(
                    (ml_leak, cont_leak),
                    (0, []),
                    f"Stale shadow leaked in mode={mode} key_bound={use_key_binding}: ml={ml_leak} cont={cont_leak}",
                )
                _append("r", [700, 701, 702])
                ml_own, cont_own = _match("r")
                self.assertEqual(ml_own, 3)
                self.assertEqual(cont_own, [703])
            finally:
                seeder.shutdown()
                store.close()

        for mode in ("ops_python", "muse_python", "muse_ctypes"):
            for use_key_binding in (False, True):
                _run_case(mode, use_key_binding)

        # Also test mid-commit cancel race: cancel("r") called WHILE worker 1 is
        # inside on_ready must wait for on_ready to finish before erase("r") runs.
        in_cb = threading.Event()
        release_cb = threading.Event()
        cb_finished = threading.Event()
        cancel_returned = threading.Event()

        class _FastProfile:
            def build_shadow_views(self, prompt_ids: Sequence[int], *, max_prompt_tokens: int = 262144):
                return [[1, 2, 3, 4]]

        store2 = SuffixMatcher(max_requests=8, max_prompt_tokens=1024, use_native=False)
        seeder2 = AsyncShadowSeeder(_FastProfile(), min_prompt_tokens=1, max_workers=2)
        try:
            store2.seed("r", [10, 11, 12, 13])

            def _slow_commit(_rid: str, views: List[List[int]]) -> None:
                in_cb.set()
                release_cb.wait(timeout=5.0)
                store2.seed_shadow(_rid, _pack(views))
                cb_finished.set()

            seeder2.submit("r", [1, 2, 3, 4], _slow_commit)
            self.assertTrue(in_cb.wait(timeout=3.0))

            def _do_cancel_erase_recreate() -> None:
                seeder2.cancel("r")
                cancel_returned.set()
                store2.erase("r")
                store2.seed("r", [50, 51, 52, 53])

            t = threading.Thread(target=_do_cancel_erase_recreate)
            t.start()
            # cancel("r") must still be waiting while _slow_commit holds the per-rid lock.
            time.sleep(0.05)
            self.assertFalse(cancel_returned.is_set())
            release_cb.set()
            t.join(timeout=3.0)
            self.assertTrue(cb_finished.is_set())
            self.assertTrue(cancel_returned.is_set())
            # Old commit ran BEFORE erase("r"), so new "r" has zero leaked shadow!
            store2.append("r", [1, 2, 3])
            _, ml, cont, _, _ = store2.match("r", max_draft=8, min_match=3)
            self.assertEqual((ml, cont), (0, []))
        finally:
            seeder2.shutdown()
            store2.close()

    def test_p0_7b_request_id_namespace_isolation_and_zero_id(self) -> None:
        """Verify SuffixMatcher separates int, str, and bool request ID namespaces
        and handles integer req_id=0 without mapping it to -1."""
        pkg_py = REPO_ROOT / "python"
        if str(pkg_py) not in sys.path:
            sys.path.insert(0, str(pkg_py))
        from blackwell_nvfp4.ops.suffix import SuffixMatcher

        matcher = SuffixMatcher(max_requests=32, max_prompt_tokens=4096, use_native=False)
        try:
            # Simultaneous req_id = 0, 1, "1", "req_1", True with distinct continuations
            cases = [
                (0, [10, 11, 12, 1001, 1002, 10, 11, 12], [1001, 1002]),
                (1, [10, 11, 12, 2001, 2002, 10, 11, 12], [2001, 2002]),
                ("1", [10, 11, 12, 3001, 3002, 10, 11, 12], [3001, 3002]),
                ("req_1", [10, 11, 12, 4001, 4002, 10, 11, 12], [4001, 4002]),
                (True, [10, 11, 12, 5001, 5002, 10, 11, 12], [5001, 5002]),
            ]
            allocated_keys = []
            for rid, prompt, _ in cases:
                matcher.seed(rid, prompt)
                key = matcher.get_req_key(rid)
                self.assertIsNotNone(key)
                self.assertGreaterEqual(key, 1)
                allocated_keys.append(key)
            # Every rid must receive a strictly distinct positive monotonic handle.
            self.assertEqual(len(set(allocated_keys)), len(cases))

            # Every rid (especially int 0!) must match ONLY its own continuation.
            for rid, _, expected_prefix in cases:
                aligned, ml, cont, cd, streak = matcher.match(
                    rid, anchor_id=12, max_draft=5, min_match=3
                )
                self.assertTrue(aligned, f"rid={rid!r} should be aligned")
                self.assertEqual(ml, 3, f"rid={rid!r} expected match_len=3")
                self.assertEqual(
                    cont[:2],
                    expected_prefix,
                    f"rid={rid!r} cross-talked: got {cont[:2]} expected {expected_prefix}",
                )
                self.assertEqual((cd, streak), (0, 0))

            # Erasing int 1 must NOT affect str "1", str "req_1", int 0, or bool True.
            matcher.erase(1)
            self.assertIsNone(matcher.get_req_key(1))
            aligned_erased, ml_erased, cont_erased, _, _ = matcher.match(1, max_draft=5, min_match=3)
            self.assertEqual((aligned_erased, ml_erased, cont_erased), (False, 0, []))
            for rid, _, expected_prefix in cases:
                if rid == 1 and type(rid) is int:
                    continue
                aligned, ml, cont, _, _ = matcher.match(rid, anchor_id=12, max_draft=5, min_match=3)
                self.assertTrue(aligned, f"rid={rid!r} unexpectedly lost after erase(1)")
                self.assertEqual(cont[:2], expected_prefix)

            # Verify match_batch and sync_and_match_batch never coerce int 0 -> -1.
            import blackwell_nvfp4.ops.suffix as suffix_mod

            suffix_src = Path(suffix_mod.__file__).read_text(encoding="utf-8")
            self.assertNotIn("or -1", suffix_src)

            # Exercise match_batch and sync_and_match_batch directly on Python fallback
            # even when PyTorch is absent, via a minimal 2D int-tensor shim.

            class _MiniTensor:
                def __init__(self, data):
                    self._data = data

                def tolist(self):
                    return self._data

                def item(self):
                    return self._data

                def __getitem__(self, idx):
                    if isinstance(idx, tuple):
                        r, c = idx
                        if isinstance(c, slice):
                            return _MiniTensor(self._data[r][c])
                        return _MiniTensor(self._data[r][c])
                    return _MiniTensor(self._data[idx])

                def __setitem__(self, idx, val):
                    v = val._data if isinstance(val, _MiniTensor) else val
                    if isinstance(idx, tuple):
                        r, c = idx
                        if isinstance(c, slice):
                            self._data[r][c] = v
                        else:
                            self._data[r][c] = v
                    else:
                        self._data[idx] = v

            class _MiniTorch:
                Tensor = _MiniTensor
                int64 = int
                int32 = int

                @staticmethod
                def tensor(data, dtype=None, device=None):
                    return _MiniTensor(list(data))

                @staticmethod
                def zeros(shape, dtype=None, device=None):
                    if len(shape) == 2:
                        return _MiniTensor([[0] * shape[1] for _ in range(shape[0])])
                    return _MiniTensor([0] * shape[0])

            orig_torch = suffix_mod.torch
            orig_has_torch = suffix_mod._HAS_TORCH
            try:
                if not orig_has_torch:
                    suffix_mod.torch = _MiniTorch
                    suffix_mod._HAS_TORCH = True
                m_shim = SuffixMatcher(max_requests=16, max_prompt_tokens=4096, use_native=False)
                try:
                    for rid, prompt, _ in cases[:4]:
                        m_shim.seed(rid, prompt)
                    out_c, out_m = m_shim.match_batch(
                        [0, 1, "1", "req_1"], [12, 12, 12, 12], max_draft=5, min_match=3
                    )
                    for idx, (_, _, expected_prefix) in enumerate(cases[:4]):
                        self.assertEqual(int(out_m[idx, 0].item()), 1)
                        self.assertEqual(int(out_m[idx, 1].item()), 3)
                        self.assertEqual(out_c[idx, :2].tolist(), expected_prefix)

                    # Also verify sync_and_match_batch with rid=0 and colliding int/str rids
                    prev_toks = suffix_mod.torch.zeros((4, 2), dtype=suffix_mod.torch.int64)
                    prev_lens = suffix_mod.torch.zeros((4,), dtype=suffix_mod.torch.int32)
                    prev_modes = suffix_mod.torch.zeros((4,), dtype=suffix_mod.torch.int32)
                    prev_mls = suffix_mod.torch.zeros((4,), dtype=suffix_mod.torch.int32)
                    anchors = suffix_mod.torch.tensor([12, 12, 12, 12], dtype=suffix_mod.torch.int64)
                    out_c2, out_m2 = m_shim.sync_and_match_batch(
                        [0, 1, "1", "req_1"],
                        prev_toks,
                        prev_lens,
                        prev_modes,
                        prev_mls,
                        anchors,
                        max_draft=5,
                        min_match=3,
                    )
                    for idx, (_, _, expected_prefix) in enumerate(cases[:4]):
                        self.assertEqual(int(out_m2[idx, 0].item()), 1)
                        self.assertEqual(int(out_m2[idx, 1].item()), 3)
                        self.assertEqual(out_c2[idx, :2].tolist(), expected_prefix)
                finally:
                    m_shim.close()
            finally:
                suffix_mod.torch = orig_torch
                suffix_mod._HAS_TORCH = orig_has_torch

            torch_mod = muse_suffix_lookup._try_get_torch_ops()
            if torch_mod is not None:
                m_bat = SuffixMatcher(max_requests=16, max_prompt_tokens=4096, use_native=True)
                try:
                    for rid, prompt, _ in cases[:4]:
                        m_bat.seed(rid, prompt)
                    out_c, out_m = m_bat.match_batch(
                        [0, 1, "1", "req_1"], [12, 12, 12, 12], max_draft=5, min_match=3
                    )
                    for idx, (_, _, expected_prefix) in enumerate(cases[:4]):
                        self.assertEqual(int(out_m[idx, 0].item()), 1)
                        self.assertEqual(int(out_m[idx, 1].item()), 3)
                        self.assertEqual(out_c[idx, :2].tolist(), expected_prefix)
                finally:
                    m_bat.close()
        finally:
            matcher.close()

    def test_p1_sglang_prefill_abort_no_leak(self) -> None:
        """Verify SGLang suffix lifecycle tracker cleans prefill-only / aborted requests
        without leaking Python tracking dicts or AsyncShadowSeeder active entries."""
        pkg_py = REPO_ROOT / "python"
        if str(pkg_py) not in sys.path:
            sys.path.insert(0, str(pkg_py))
        from blackwell_nvfp4.integrations.sglang.suffix_hooks import (
            _SglangSuffixLifecycleTracker,
        )
        from blackwell_nvfp4.ops.suffix import SuffixMatcher
        from blackwell_nvfp4.ops.suffix_shadow import AsyncShadowSeeder

        class _QuickProfile:
            def build_shadow_views(self, prompt_ids: Sequence[int], *, max_prompt_tokens: int = 262144):
                return [[t + 10000 for t in prompt_ids[:8]]]

        class _FakeReq:
            def __init__(self, rid: str, prompt: List[int], is_finished: bool = False):
                self.rid = rid
                self.origin_input_ids_unpadded = prompt
                self.output_ids: List[int] = []
                self._finished = is_finished

            def finished(self) -> bool:
                return self._finished

        max_reqs = 32
        suffix = SuffixMatcher(max_requests=max_reqs, max_prompt_tokens=1024, use_native=False)
        seeder = AsyncShadowSeeder(_QuickProfile(), min_prompt_tokens=4, max_workers=2)
        tracker = _SglangSuffixLifecycleTracker(
            suffix,
            max_reqs=max_reqs,
            shadow_seeder=seeder,
            prefill_orphan_ttl=16,
        )
        try:
            # Keep two real decode requests alive and one active chunked prefill alive.
            live_reqs = [
                _FakeReq("live_decode_0", [10, 11, 12, 13, 14, 15]),
                _FakeReq("live_decode_1", [20, 21, 22, 23, 24, 25]),
            ]
            chunked_req = _FakeReq("live_chunked", [30, 31, 32, 33, 34, 35])
            tracker.on_extend_begin(live_reqs)
            tracker.on_extend_end(live_reqs)
            tracker.on_decode_step_done([r.rid for r in live_reqs])

            # 1. Simulate 500 prefill-aborted requests that NEVER enter decode,
            #    interleaved with decode steps and chunked prefill refreshes.
            for i in range(500):
                aborted = _FakeReq(f"abort_prefill_{i}", [100 + i, 101 + i, 102 + i, 103 + i])
                tracker.on_extend_begin([aborted, chunked_req], chunked_req=chunked_req)
                tracker.on_extend_end([aborted, chunked_req], chunked_req=chunked_req)
                if i % 5 == 0:
                    tracker.on_decode_step_done([r.rid for r in live_reqs])
                # Capacity invariant MUST hold at every single step.
                self.assertLessEqual(len(tracker.seeded_rids), max_reqs)
                self.assertEqual(len(tracker.total_appended), len(tracker.seeded_rids))
                self.assertEqual(len(tracker.cooldown), len(tracker.seeded_rids))
                self.assertEqual(len(tracker.streak), len(tracker.seeded_rids))
                self.assertEqual(len(tracker.last_was_verify), len(tracker.seeded_rids))
                self.assertLessEqual(len(seeder._active_rids), max_reqs)

            # Live decode requests and actively-chunked prefill must survive.
            self.assertIn("live_decode_0", tracker.seeded_rids)
            self.assertIn("live_decode_1", tracker.seeded_rids)
            self.assertIn("live_chunked", tracker.seeded_rids)

            # 2. Simulate 100 max_tokens=1 requests finishing immediately on prefill.
            for i in range(100):
                one_tok = _FakeReq(f"fin_prefill_{i}", [500 + i, 501 + i, 502 + i, 503 + i], is_finished=True)
                tracker.on_extend_begin([one_tok])
                tracker.on_extend_end([one_tok])
                self.assertNotIn(one_tok.rid, tracker.seeded_rids)
                self.assertNotIn(one_tok.rid, tracker.prefill_pending)
                self.assertNotIn(one_tok.rid, seeder._active_rids)

            # 3. After decode finishes and idle ticks advance past prefill_orphan_ttl,
            #    ALL orphaned prefill entries and seeder entries drain cleanly to 0.
            for _ in range(25):
                tracker.on_idle()
            self.assertEqual(len(tracker.seeded_rids), 0)
            self.assertEqual(len(tracker.prefill_pending), 0)
            self.assertEqual(len(tracker.total_appended), 0)
            self.assertEqual(len(tracker.cooldown), 0)
            self.assertEqual(len(tracker.streak), 0)
            self.assertEqual(len(tracker.last_was_verify), 0)
            self.assertEqual(len(seeder._active_rids), 0)
        finally:
            seeder.shutdown()
            suffix.close()

    def test_p1_vllm_stale_shadow_queue_and_reduced_k_cap(self) -> None:
        """Verify vLLM shadow queue discards stale views on slot reuse and reset_state()
        during tokenization, and verify runtime reduced num_speculative_tokens cap."""
        pkg_py = REPO_ROOT / "python"
        if str(pkg_py) not in sys.path:
            sys.path.insert(0, str(pkg_py))
        from blackwell_nvfp4.integrations.vllm.suffix_proposer import (
            _VllmShadowQueue,
            _resolve_effective_draft_cap,
        )
        from blackwell_nvfp4.ops.suffix_shadow import AsyncShadowSeeder

        # --- Part A: Slot reuse during blocked tokenization ---
        entered_a = threading.Event()
        release_a = threading.Event()
        done_b = threading.Event()

        class _ReuseProfile:
            def build_shadow_views(self, prompt_ids: Sequence[int], *, max_prompt_tokens: int = 262144):
                if prompt_ids[0] == 10:
                    entered_a.set()
                    release_a.wait(timeout=5.0)
                    return [[10, 11, 12, 13]]
                done_b.set()
                return [[20, 21, 22, 23]]

        seeder = AsyncShadowSeeder(_ReuseProfile(), min_prompt_tokens=1, max_workers=2)
        queue = _VllmShadowQueue()
        try:
            queue.submit_slot(seeder, 0, [10, 11, 12, 13])
            self.assertTrue(entered_a.wait(timeout=3.0))
            # Reuse slot 0 for a brand new request while worker A is still blocked!
            queue.submit_slot(seeder, 0, [20, 21, 22, 23])
            self.assertTrue(done_b.wait(timeout=3.0))
            seeder.wait(0, timeout=3.0)
            # Now release stale worker A and drain the executor.
            release_a.set()
            seeder._pool.shutdown(wait=True)
            drained = queue.drain_valid()
            self.assertEqual(drained, [[20, 21, 22, 23]])
        finally:
            seeder.shutdown()

        # --- Part B: reset_state() during blocked tokenization + pre-queued purge ---
        entered_r = threading.Event()
        release_r = threading.Event()

        class _ResetProfile:
            def build_shadow_views(self, prompt_ids: Sequence[int], *, max_prompt_tokens: int = 262144):
                if prompt_ids[0] == 30:
                    entered_r.set()
                    release_r.wait(timeout=5.0)
                    return [[30, 31, 32, 33]]
                return [[40, 41, 42, 43]]

        seeder2 = AsyncShadowSeeder(_ResetProfile(), min_prompt_tokens=1, max_workers=2)
        queue2 = _VllmShadowQueue()
        try:
            # First complete slot 1 so it sits already-queued in _ready.
            queue2.submit_slot(seeder2, 1, [40, 41, 42, 43])
            seeder2.wait(1, timeout=3.0)
            self.assertEqual(queue2.pending_count(), 1)
            # Invalidate slot 1 on reuse -> pre-queued view is immediately purged.
            queue2.invalidate_slot(1, seeder2)
            self.assertEqual(queue2.pending_count(), 0)
            self.assertEqual(queue2.drain_valid(), [])

            # Start blocked worker on slot 2, then call reset_state() (queue.reset).
            queue2.submit_slot(seeder2, 2, [30, 31, 32, 33])
            self.assertTrue(entered_r.wait(timeout=3.0))
            queue2.reset(seeder2)
            release_r.set()
            seeder2._pool.shutdown(wait=True)
            self.assertEqual(queue2.drain_valid(), [])
        finally:
            seeder2.shutdown()

        # --- Part C: Runtime reduced num_speculative_tokens cap contract ---
        self.assertEqual(_resolve_effective_draft_cap(31, None), 31)
        self.assertEqual(_resolve_effective_draft_cap(31, 8), 8)
        self.assertEqual(_resolve_effective_draft_cap(31, 0), 0)
        self.assertEqual(_resolve_effective_draft_cap(31, 64), 31)
        self.assertEqual(_resolve_effective_draft_cap(31, 16, drafts_width=12), 12)
        self.assertEqual(_resolve_effective_draft_cap(31, -4), 0)

        import blackwell_nvfp4.integrations.vllm.suffix_proposer as suffix_proposer_mod

        prop_src = Path(suffix_proposer_mod.__file__).read_text(encoding="utf-8")
        self.assertIn("eff_cap = tl.minimum(tl.maximum(zero64 + max_draft_len, zero64), k64)", prop_src)
        self.assertIn("write_mask = k_mask & (k_iota < eff_cap)", prop_src)
        self.assertIn("avail = tl.minimum(anc_end - eff_start, eff_cap)", prop_src)
        self.assertIn("avail = tl.minimum(cbuf_lim - (jump_pos + 1), eff_cap)", prop_src)
        self.assertIn("eff_k = _resolve_effective_draft_cap(", prop_src)
        self.assertIn("mask=write_mask", prop_src)

    def test_p0_5_typed_keys_across_muse_and_sglang_plus_same_id_reuse(self) -> None:
        """Verify Phase 8 P0 #5:
        1) Simultaneous 0, 1, '1', 'req_1', True get 5 distinct keys with zero
           cross-talk across SuffixMatcher, MuseSuffixLookup (Python + ctypes),
           and _SglangSuffixLifecycleTracker.
        2) Same-ID reuse before decode cleanup (and after prefill abort) evicts
           the old request, cancels stale shadows, allocates a fresh key, and
           re-seeds the new prompt without dropping it or leaking old tokens."""
        pkg_py = REPO_ROOT / "python"
        if str(pkg_py) not in sys.path:
            sys.path.insert(0, str(pkg_py))
        from blackwell_nvfp4.integrations.sglang.suffix_hooks import (
            _SglangSuffixLifecycleTracker,
        )
        from blackwell_nvfp4.ops.suffix import SuffixMatcher
        from blackwell_nvfp4.ops.suffix_shadow import AsyncShadowSeeder

        class _FakeReq:
            def __init__(self, rid, prompt: List[int], is_finished: bool = False):
                self.rid = rid
                self.origin_input_ids_unpadded = prompt
                self.output_ids: List[int] = []
                self._finished = is_finished

            def finished(self) -> bool:
                return self._finished

        cases = [
            (0, [10, 11, 12, 1001, 1002, 10, 11, 12], [1001, 1002]),
            (1, [10, 11, 12, 2001, 2002, 10, 11, 12], [2001, 2002]),
            ("1", [10, 11, 12, 3001, 3002, 10, 11, 12], [3001, 3002]),
            ("req_1", [10, 11, 12, 4001, 4002, 10, 11, 12], [4001, 4002]),
            (True, [10, 11, 12, 5001, 5002, 10, 11, 12], [5001, 5002]),
        ]

        # 1A. MuseSuffixLookup (both Python and compiled C++20 ctypes backends)
        for backend in ("python", "ctypes"):
            kw = {"lib_path": self.lib_path} if backend == "ctypes" else {}
            muse = MuseSuffixLookup(max_requests=32, max_prompt_index_tokens=4096, backend=backend, **kw)
            try:
                keys = []
                for rid, prompt, _ in cases:
                    muse.seed_prompt(rid, prompt)
                    k = muse.get_req_key(rid)
                    self.assertIsNotNone(k, f"Muse({backend}) missing key for {rid!r}")
                    self.assertGreaterEqual(k, 1)
                    keys.append(k)
                self.assertEqual(len(set(keys)), 5, f"Muse({backend}) keys collided: {keys}")

                for rid, _, exp in cases:
                    ml, cont, _, _ = muse.match(rid, max_draft=5, min_match=3)
                    self.assertEqual(ml, 3, f"Muse({backend}) match len for {rid!r}")
                    self.assertEqual(cont[:2], exp, f"Muse({backend}) cross-talk for {rid!r}")

                # Erasing int 1 must NOT disturb bool True or str "1"
                muse.erase(1)
                self.assertIsNone(muse.get_req_key(1))
                for rid, _, exp in cases:
                    if rid == 1 and type(rid) is int:
                        continue
                    self.assertIsNotNone(muse.get_req_key(rid))
                    ml, cont, _, _ = muse.match(rid, max_draft=5, min_match=3)
                    self.assertEqual((ml, cont[:2]), (3, exp))
            finally:
                muse.close()

        # 1B. _SglangSuffixLifecycleTracker + SuffixMatcher
        suffix = SuffixMatcher(max_requests=32, max_prompt_tokens=4096, use_native=False)
        tracker = _SglangSuffixLifecycleTracker(suffix, max_reqs=32)
        try:
            reqs = [_FakeReq(rid, prompt) for rid, prompt, _ in cases]
            newly_seeded = tracker.on_extend_begin(reqs)
            self.assertEqual(newly_seeded, 5)
            tracker.on_extend_end(reqs)
            self.assertEqual(len(tracker.seeded_rids), 5)
            tracker_keys = [tracker.get_req_key(rid) for rid, _, _ in cases]
            self.assertTrue(all(k is not None and k >= 1 for k in tracker_keys))
            self.assertEqual(len(set(tracker_keys)), 5, f"Tracker keys collided: {tracker_keys}")

            # Decode step with all 5 distinct typed IDs, then drop ONLY int 1
            tracker.on_decode_step_done([rid for rid, _, _ in cases])
            self.assertEqual(len(tracker.prev_decode_rids), 5)
            tracker.on_decode_step_done([0, "1", "req_1", True])
            self.assertIsNone(tracker.get_req_key(1))
            self.assertEqual(len(tracker.seeded_rids), 4)
            for rid, _, exp in cases:
                if rid == 1 and type(rid) is int:
                    continue
                self.assertIsNotNone(tracker.get_req_key(rid))
                aligned, ml, cont, _, _ = suffix.match(rid, anchor_id=12, max_draft=5, min_match=3)
                self.assertTrue(aligned)
                self.assertEqual((ml, cont[:2]), (3, exp))
        finally:
            suffix.close()

        # 2A. Exact Codex same-ID reuse before decode cleanup:
        #     decode "same" [1, 2, 3, 4] -> extend "same" [7, 8, 9] -> seeded=1,
        #     old prompt gone, stale shadow canceled, new prompt [7, 8, 9] matched!
        entered_old = threading.Event()
        release_old = threading.Event()

        class _ReuseShadowProfile:
            def build_shadow_views(self, prompt_ids: Sequence[int], *, max_prompt_tokens: int = 262144):
                if prompt_ids and prompt_ids[0] == 1:
                    entered_old.set()
                    release_old.wait(timeout=5.0)
                    return [[1, 2, 3, 4, 99]]
                return [[7, 8, 9, 77]]

        suffix2 = SuffixMatcher(max_requests=16, max_prompt_tokens=4096, use_native=False)
        seeder2 = AsyncShadowSeeder(_ReuseShadowProfile(), min_prompt_tokens=1, max_workers=2)
        tracker2 = _SglangSuffixLifecycleTracker(suffix2, max_reqs=16, shadow_seeder=seeder2)
        try:
            old_req = _FakeReq("same", [1, 2, 3, 4, 1, 2, 3])
            self.assertEqual(tracker2.on_extend_begin([old_req]), 1)
            self.assertTrue(entered_old.wait(timeout=3.0))
            self.assertEqual(tracker2.on_extend_end([old_req]), 0)
            old_key = tracker2.get_req_key("same")
            self.assertIsNotNone(old_key)
            # Request enters decode (so "same" is still in prev_decode_rids!).
            tracker2.on_decode_step_done(["same"])

            # Before any decode cleanup removes "same", a new extend arrives reusing "same"!
            new_req = _FakeReq("same", [7, 8, 9, 10, 7, 8, 9])
            reseeded = tracker2.on_extend_begin([new_req])
            self.assertEqual(reseeded, 1, "Same-ID reuse on extend MUST evict and re-seed")
            self.assertEqual(tracker2.on_extend_end([new_req]), 0)
            new_key = tracker2.get_req_key("same")
            self.assertIsNotNone(new_key)
            self.assertNotEqual(old_key, new_key)

            # Release stale shadow worker for the old "same" and drain pool.
            seeder2.wait("same", timeout=3.0)
            release_old.set()
            seeder2._pool.shutdown(wait=True)

            # New "same" matches its own prompt [7, 8, 9] -> [10, ...] (not old [1, 2, 3, 4]!)
            aligned_new, ml_new, cont_new, _, _ = suffix2.match(
                "same", anchor_id=9, max_draft=4, min_match=3
            )
            self.assertTrue(aligned_new)
            self.assertEqual(ml_new, 3)
            self.assertEqual(cont_new[:1], [10])

            # Appending old prompt suffix [1, 2, 3] MUST NOT match old prompt [4] or old shadow [99]!
            suffix2.append("same", [1, 2, 3])
            _, ml_old, cont_old, _, _ = suffix2.match(
                "same", anchor_id=3, max_draft=4, min_match=3
            )
            self.assertEqual((ml_old, cont_old), (0, []))
        finally:
            seeder2.shutdown()
            suffix2.close()

        # 2B. Literal Codex repro ("same" [1, 2, 3, 4] decoded -> extend "same" [7, 8, 9])
        #     plus chunked-prefill continuation vs prefill-abort same-ID reuse.
        suffix3 = SuffixMatcher(max_requests=16, max_prompt_tokens=4096, use_native=False)
        tracker3 = _SglangSuffixLifecycleTracker(suffix3, max_reqs=16)
        try:
            r_old = _FakeReq("same", [1, 2, 3, 4])
            self.assertEqual(tracker3.on_extend_begin([r_old]), 1)
            self.assertEqual(tracker3.on_extend_end([r_old]), 0)
            k_old = tracker3.get_req_key("same")
            tracker3.on_decode_step_done(["same"])

            r_new = _FakeReq("same", [7, 8, 9])
            self.assertEqual(tracker3.on_extend_begin([r_new]), 1)
            self.assertEqual(tracker3.on_extend_end([r_new]), 0)
            k_new = tracker3.get_req_key("same")
            self.assertIsNotNone(k_new)
            self.assertNotEqual(k_old, k_new)
            self.assertEqual(suffix3._py_states[k_new].tokens, [7, 8, 9])
            self.assertNotIn(k_old, suffix3._py_states)

            # Chunked-prefill continuation MUST NOT re-seed AND MUST index new tokens,
            # while unrelated reuse MUST evict and re-seed!
            chunk_req = _FakeReq("chunk_rid", [50, 51, 52, 53])
            self.assertEqual(tracker3.on_extend_begin([chunk_req], chunked_req=chunk_req), 1)
            self.assertEqual(tracker3.on_extend_end([chunk_req], chunked_req=chunk_req), 0)
            chunk_key = tracker3.get_req_key("chunk_rid")
            chunk_req_2 = _FakeReq("chunk_rid", [50, 51, 52, 53, 54, 55])
            self.assertEqual(tracker3.on_extend_begin([chunk_req_2], chunked_req=None), 0)
            self.assertEqual(tracker3.get_req_key("chunk_rid"), chunk_key)
            # Prove [54, 55] were actually indexed into the matcher (not dropped)!
            suffix3.append("chunk_rid", [51, 52, 53])
            al_c, ml_c, cont_c, _, _ = suffix3.match(
                "chunk_rid", anchor_id=53, max_draft=4, min_match=3
            )
            self.assertTrue(al_c)
            self.assertEqual(ml_c, 3)
            self.assertEqual(cont_c[:2], [54, 55])

            reused_chunk = _FakeReq("chunk_rid", [80, 81, 82, 83])
            self.assertEqual(tracker3.on_extend_begin([reused_chunk]), 1)
            self.assertNotEqual(tracker3.get_req_key("chunk_rid"), chunk_key)

            # 2C. Exact Codex middle-diff collision test on active chunked prefill:
            #     identical first 32 and last 32 tokens, only middle token 101 vs 202 differs!
            old_mid = [2] * 32 + [55, 56, 57, 101] + [3] * 32
            new_mid = [2] * 32 + [55, 56, 57, 202] + [3] * 32
            r_mid_old = _FakeReq("mid_rid", old_mid)
            self.assertEqual(
                tracker3.on_extend_begin([r_mid_old], chunked_req=r_mid_old), 1
            )
            self.assertEqual(
                tracker3.on_extend_end([r_mid_old], chunked_req=r_mid_old), 0
            )
            k_mid_old = tracker3.get_req_key("mid_rid")

            r_mid_new = _FakeReq("mid_rid", new_mid)
            self.assertEqual(tracker3.on_extend_begin([r_mid_new], chunked_req=None), 1)
            self.assertEqual(tracker3.on_extend_end([r_mid_new], chunked_req=None), 0)
            k_mid_new = tracker3.get_req_key("mid_rid")
            self.assertIsNotNone(k_mid_new)
            self.assertNotEqual(k_mid_old, k_mid_new)

            # Querying [55, 56, 57] MUST predict [202] and NEVER [101]!
            suffix3.append("mid_rid", [55, 56, 57])
            al_m, ml_m, cont_m, _, _ = suffix3.match(
                "mid_rid", anchor_id=57, max_draft=4, min_match=3
            )
            self.assertTrue(al_m)
            self.assertGreaterEqual(ml_m, 3)
            self.assertEqual(cont_m[:1], [202])
            self.assertNotIn(101, cont_m)
        finally:
            suffix3.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
