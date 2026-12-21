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


muse_suffix_lookup = _load_module(
    "muse_suffix_lookup", OVERLAY_DIR / "muse_suffix_lookup.py"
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
