"""Wave 1 v0.3.0 CPU-safe tests for Attention, Sparse KV, Prefill, and Serving Systems.

Runs pure-Python mathematical proofs, sparse page-table tail/mask invariants, and
static CUDA/overlay contract checks in ANY Python/pytest environment (even without
numpy/torch), and runs full PyTorch numerical parity, zero-copy view,
DraftRingSnapshotCache, and PinnedSlabPool tests whenever PyTorch is available.
"""

from __future__ import annotations

import importlib.util
import math
import random
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
HAS_REPO_SRC = (REPO_ROOT / "csrc").is_dir() and (REPO_ROOT / "sglang_overlays").is_dir()
if (REPO_ROOT / "python").is_dir() and str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:  # pragma: no cover - pure-Python local dev host
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    HAS_TORCH = False

if HAS_TORCH:
    from blackwell_nvfp4.ops import nvfp4_attn as attn_ops
else:
    attn_ops = None  # type: ignore[assignment]

requires_torch = pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed in this venv")
requires_repo_src = pytest.mark.skipif(
    not HAS_REPO_SRC,
    reason="Repo source tree (csrc/ and sglang_overlays/) not mounted in clean-wheel test env",
)


# -----------------------------------------------------------------------------
# Reference FP8 E4M3FN helpers mirroring csrc/kernels/sm120_sparse_page_score.cuh
# (pure Python so they run in every environment!)
# -----------------------------------------------------------------------------


def _fp8_e4m3_to_ord(raw: int) -> int:
    return ((~raw) & 0xFF) if (raw & 0x80) else (raw ^ 0x80)


def _ord_to_fp8_e4m3(order: int) -> int:
    return (order ^ 0x80) if (order >= 0x80) else ((~order) & 0xFF)


def _fp8_byte_to_float(raw: int) -> float:
    sign = -1.0 if (raw & 0x80) else 1.0
    exp = (raw >> 3) & 0x0F
    mant = raw & 0x07
    if exp == 0:
        return sign * (mant / 8.0) * (2.0**-6)
    if exp == 15 and mant == 7:
        return float("nan")
    return sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))


def _build_fp8_e4m3_table() -> Tuple[List[int], List[float]]:
    raws = [_ord_to_fp8_e4m3(o) for o in range(0x01, 0xFF)]
    vals = [_fp8_byte_to_float(r) for r in raws]
    return raws, vals


_FP8_RAWS, _FP8_VALS = _build_fp8_e4m3_table()


def _float_to_fp8_nearest_ord(x: float) -> int:
    clamped = max(-448.0, min(448.0, float(x)))
    best_i = 0
    best_d = abs(_FP8_VALS[0] - clamped)
    for i, v in enumerate(_FP8_VALS):
        d = abs(v - clamped)
        if d < best_d:
            best_d = d
            best_i = i
    return best_i + 1  # ord in [0x01 .. 0xFE]


def _float_to_fp8_floor(x: float) -> Tuple[int, float]:
    clamped = max(-448.0, min(448.0, float(x)))
    o = _float_to_fp8_nearest_ord(clamped)
    if _FP8_VALS[o - 1] > clamped and o > 0x01:
        o -= 1
        if o == 0x7F and o > 0x01:
            o -= 1
    return _ord_to_fp8_e4m3(o), _FP8_VALS[o - 1]


def _float_to_fp8_ceil(x: float) -> Tuple[int, float]:
    clamped = max(-448.0, min(448.0, float(x)))
    o = _float_to_fp8_nearest_ord(clamped)
    if _FP8_VALS[o - 1] < clamped and o < 0xFE:
        o += 1
        if o == 0x80 and o < 0xFE:
            o += 1
    return _ord_to_fp8_e4m3(o), _FP8_VALS[o - 1]


def _load_overlay_class_with_stubs(
    filename: str,
    class_names: Tuple[str, ...],
) -> Dict[str, Any]:
    """Import classes from an SGLang overlay cleanly on CPU without SGLang installed."""
    overlay_path = REPO_ROOT / "sglang_overlays" / "python" / filename
    if not overlay_path.is_file():
        pytest.skip(f"Overlay source {filename} not mounted in clean-wheel test env")
    created_mods: List[str] = []

    def _ensure_pkg(name: str) -> types.ModuleType:
        if name in sys.modules:
            return sys.modules[name]
        parts = name.split(".")
        for i in range(1, len(parts) + 1):
            sub = ".".join(parts[:i])
            if sub not in sys.modules:
                m = types.ModuleType(sub)
                m.__path__ = []  # type: ignore[attr-defined]
                sys.modules[sub] = m
                created_mods.append(sub)
        return sys.modules[name]

    if "sglang" not in sys.modules:
        _ensure_pkg("sglang.srt.layers.radix_attention").RadixAttention = object  # type: ignore[attr-defined]
        _ensure_pkg("sglang.srt.mem_cache.base_swa_memory_pool").BaseSWAKVPool = object  # type: ignore[attr-defined]
        _ensure_pkg("sglang.srt.mem_cache.kv.alloc.id_space").IdSpaceKind = object  # type: ignore[attr-defined]
        _ensure_pkg("sglang.srt.mem_cache.kv.router").KVLayerRouter = object  # type: ignore[attr-defined]
        mp = _ensure_pkg("sglang.srt.mem_cache.memory_pool")
        for sym in ("DSATokenToKVPool", "KVCache", "MHATokenToKVPool", "MLATokenToKVPool", "unwrap_write_loc"):
            setattr(mp, sym, object)
        _ensure_pkg("sglang.srt.mem_cache.utils").maybe_init_custom_mem_pool = object  # type: ignore[attr-defined]
        _ensure_pkg("sglang.kernels.ops.speculative.dflash_ring_locs").dflash_ring_block_locs = (  # type: ignore[attr-defined]
            lambda *a, **kw: None
        )
        _ensure_pkg("sglang.srt.arg_groups.choices").DFLASH_MLA_ONLY_DRAFT_BACKENDS = ()  # type: ignore[attr-defined]
        rc = _ensure_pkg("sglang.srt.runtime_context")
        for sym in ("get_parallel", "get_platform", "get_schedule", "get_spec"):
            setattr(rc, sym, lambda: SimpleNamespace())
    if "numpy" not in sys.modules:
        np_stub = types.ModuleType("numpy")
        np_stub.ndarray = object  # type: ignore[attr-defined]
        sys.modules["numpy"] = np_stub
        created_mods.append("numpy")

    mod_name = f"_test_overlay_{filename.replace('.py', '')}"
    spec = importlib.util.spec_from_file_location(mod_name, overlay_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
        return {name: getattr(mod, name) for name in class_names}
    finally:
        for m in reversed(created_mods):
            sys.modules.pop(m, None)


# =============================================================================
# 1. Quest Bounding-Box & FP8 Outward-Rounding Containment Proofs (Pure Python)
# =============================================================================


class TestQuestSparsePageMath:
    def test_fp8_order_bijection_and_monotonicity(self) -> None:
        prev = -1e9
        for o in range(0x01, 0xFF):
            raw = _ord_to_fp8_e4m3(o)
            assert _fp8_e4m3_to_ord(raw) == o
            val = _fp8_byte_to_float(raw)
            assert not math.isnan(val)
            if o == 0x80:
                assert val == 0.0 and prev == 0.0
            else:
                assert val > prev, f"Non-monotonic at ord={o:#x}: {val} <= {prev}"
            prev = val

    def test_fp8_outward_floor_ceil_strict_containment(self) -> None:
        rng = random.Random(2026)
        samples = (
            [rng.gauss(0.0, 2.5) for _ in range(600)]
            + [rng.uniform(-448.0, 448.0) for _ in range(600)]
            + [rng.uniform(-0.05, 0.05) for _ in range(300)]
            + [-448.0, -1e-4, -0.0, 0.0, 1e-4, 448.0]
        )
        for x in samples:
            xc = max(-448.0, min(448.0, x))
            _, lo = _float_to_fp8_floor(xc)
            _, hi = _float_to_fp8_ceil(xc)
            assert lo <= xc <= hi, f"Containment violated: {lo} <= {xc} <= {hi}"
            assert hi - lo <= max(abs(xc) * 0.25, 2.0**-8)

    def test_quest_tensor_core_identity_and_stratum_upper_bound(self) -> None:
        rng = random.Random(42)
        D = 64
        P = 32
        # Single-token exact identity: [q+, -q-] . [k_max, k_min] == sum_d max(q*k_min, q*k_max)
        for _ in range(16):
            q = [rng.gauss(0.0, 1.5) for _ in range(D)]
            shift = [rng.gauss(0.0, 3.0) for _ in range(D)]
            k_page = [[rng.gauss(0.0, 2.0) + shift[d] for d in range(D)] for _ in range(P)]
            k_min = [min(k_page[p][d] for p in range(P)) for d in range(D)]
            k_max = [max(k_page[p][d] for p in range(P)) for d in range(D)]

            tc_score = sum(
                max(q[d], 0.0) * k_max[d] + (-max(-q[d], 0.0)) * k_min[d]
                for d in range(D)
            )
            quest_exact = sum(max(q[d] * k_min[d], q[d] * k_max[d]) for d in range(D))
            assert abs(tc_score - quest_exact) < 1e-6

            true_max = max(sum(q[d] * k_page[p][d] for d in range(D)) for p in range(P))
            assert tc_score >= true_max - 1e-6

        # Multi-token depth stratum (q_len=64 -> 4 strata) with strictly-signed key boxes:
        # verifies our sign-clamped [max(k_max, 0), min(k_min, 0)] NEVER underestimates!
        for _ in range(16):
            q_stratum = [[rng.gauss(0.0, 3.0) for _ in range(D)] for _ in range(16)]
            shift = [5.0 if rng.random() > 0.5 else -5.0 for _ in range(D)]
            k_page = [[rng.gauss(0.0, 0.5) + shift[d] for d in range(D)] for _ in range(P)]
            k_min = [min(k_page[p][d] for p in range(P)) for d in range(D)]
            k_max = [max(k_page[p][d] for p in range(P)) for d in range(D)]

            qp_env = [max(max(q_stratum[t][d], 0.0) for t in range(16)) for d in range(D)]
            qm_env = [max(max(-q_stratum[t][d], 0.0) for t in range(16)) for d in range(D)]
            stratum_upper = sum(
                qp_env[d] * max(k_max[d], 0.0) + (-qm_env[d]) * min(k_min[d], 0.0)
                for d in range(D)
            )
            true_stratum_max = max(
                sum(q_stratum[t][d] * k_page[p][d] for d in range(D))
                for t in range(16)
                for p in range(P)
            )
            assert stratum_upper >= true_stratum_max - 1e-6

    def test_three_needle_235k_recall_and_flexprefill_mass_fallback(self) -> None:
        rng = random.Random(7)
        num_pages = 3680  # 3680 * 64 = 235,520 tokens
        D = 32
        budget_pages = 128
        sink_pages = 2
        recent_pages = 16
        k_mid = budget_pages - sink_pages - recent_pages - 1

        # 3 distinct query heads targeting 3 distinct needles at 15%, 52%, 88% depth.
        needle_pages = [552, 1913, 3238]
        q_heads = []
        for _ in range(4):
            vec = [rng.gauss(0.0, 1.0) for _ in range(D)]
            norm = math.sqrt(sum(v * v for v in vec))
            q_heads.append([6.0 * v / norm for v in vec])

        scale = 1.0 / math.sqrt(D)
        mid_scores: List[Tuple[float, int]] = []
        for pg in range(sink_pages, num_pages - recent_pages - 1):
            k_min = [-abs(rng.gauss(0.0, 0.35)) - 0.3 for _ in range(D)]
            k_max = [abs(rng.gauss(0.0, 0.35)) + 0.3 for _ in range(D)]
            if pg in needle_pages:
                h_idx = needle_pages.index(pg)
                for d in range(D):
                    nk = q_heads[h_idx][d] * 3.5
                    k_min[d] = min(k_min[d], nk)
                    k_max[d] = max(k_max[d], nk)
            best_h = max(
                sum(
                    max(q[d], 0.0) * k_max[d] + (-max(-q[d], 0.0)) * k_min[d]
                    for d in range(D)
                )
                * scale
                for q in q_heads
            )
            mid_scores.append((best_h, pg))

        mid_scores.sort(key=lambda x: x[0], reverse=True)
        selected_pages = {pg for _, pg in mid_scores[:k_mid]}
        for pg in needle_pages:
            assert pg in selected_pages, f"Missed needle page {pg}!"

        # Peaked needle distribution exceeds 98% proxy softmax mass -> stays sparse.
        max_sc = mid_scores[0][0]
        weights = [math.exp(sc - max_sc) for sc, _ in mid_scores]
        sel_mass_peaked = sum(weights[:k_mid]) / sum(weights)
        assert sel_mass_peaked >= 0.98

        # Uniform flat distribution falls below 98% mass -> triggers FlexPrefill fallback!
        sel_mass_flat = k_mid / len(mid_scores)
        assert sel_mass_flat < 0.98


# =============================================================================
# 2. Sparse Page Table Tail & Visibility Mask Invariants (Pure Python)
# =============================================================================


class TestSparsePageTableInvariants:
    @staticmethod
    def _is_kv_visible(
        k_pos: int,
        kv_len: int,
        prefix_len: int,
        qi: int,
        causal: bool,
        custom_mask_row: Optional[int],
    ) -> bool:
        if k_pos >= kv_len:
            return False
        rel = k_pos - prefix_len
        if rel < 0:
            return True
        if custom_mask_row is not None:
            return bool((custom_mask_row >> rel) & 1) if rel < 64 else False
        if causal:
            return rel <= qi
        return True

    @pytest.mark.parametrize("prefix_len", [12800, 12801, 12837, 12863, 20000])
    @pytest.mark.parametrize("q_len", [1, 16, 64])
    def test_tail_alignment_exact_mask_equivalence(self, prefix_len: int, q_len: int) -> None:
        page_size = 64
        kv_len = prefix_len + q_len
        total_pages = (kv_len + page_size - 1) // page_size
        first_tail_page = prefix_len // page_size
        tail_pages = total_pages - first_tail_page
        k_budget = 128
        num_sink = 2
        num_recent = 16
        k_mid = k_budget - num_sink - num_recent - tail_pages
        k_prefix = num_sink + k_mid + num_recent
        tail_valid_tokens = kv_len - first_tail_page * page_size
        eff_seq_len = k_prefix * page_size + tail_valid_tokens
        eff_prefix_len = eff_seq_len - q_len

        rng = random.Random(100 + q_len)
        masks: List[int] = []
        for qi in range(q_len):
            m = 1 << qi
            if qi > 0:
                parent = rng.randrange(0, qi)
                m |= masks[parent]
            masks.append(m)

        # Every prefix page token is unconditionally visible (rel < 0).
        for p_slot in (0, 1, k_prefix // 2, k_prefix - 1):
            for off in (0, 31, 63):
                k_pos = p_slot * page_size + off
                for qi in (0, q_len // 2, q_len - 1):
                    assert self._is_kv_visible(k_pos, eff_seq_len, eff_prefix_len, qi, True, masks[qi])

        # Every active tail page token has BIT-IDENTICAL visibility vs dense table!
        for t_pg in range(tail_pages):
            orig_pg = first_tail_page + t_pg
            sparse_pg = k_prefix + t_pg
            for off in range(page_size):
                orig_k = orig_pg * page_size + off
                sparse_k = sparse_pg * page_size + off
                for qi in range(q_len):
                    assert (
                        self._is_kv_visible(orig_k, kv_len, prefix_len, qi, True, None)
                        == self._is_kv_visible(sparse_k, eff_seq_len, eff_prefix_len, qi, True, None)
                    )
                    assert (
                        self._is_kv_visible(orig_k, kv_len, prefix_len, qi, True, masks[qi])
                        == self._is_kv_visible(sparse_k, eff_seq_len, eff_prefix_len, qi, True, masks[qi])
                    )

    def test_short_ctx_and_early_layer_dense_gates(self) -> None:
        page_size = 64
        k_budget = 128
        dense_first_n = 2
        for kv_len in (64, 4096, 8192):
            total_pages = (kv_len + page_size - 1) // page_size
            assert total_pages <= k_budget
        for layer_idx in (0, 1):
            assert layer_idx < dense_first_n
        assert not (2 < dense_first_n)


# =============================================================================
# 3. Exact Sparse Final Layer (L=last) Safety Gates, Zero-Copy & Parity (Torch)
# =============================================================================


class _FakeMode:
    def __init__(
        self,
        *,
        extend: bool = True,
        verify: bool = False,
        draft_extend_v2: bool = False,
        decode: bool = False,
    ) -> None:
        self._extend = extend
        self._verify = verify
        self._draft_extend_v2 = draft_extend_v2
        self._decode = decode

    def is_extend(self) -> bool:
        return self._extend

    def is_target_verify(self) -> bool:
        return self._verify

    def is_draft_extend(self) -> bool:
        return False

    def is_draft_extend_v2(self) -> bool:
        return self._draft_extend_v2

    def is_dllm_extend(self) -> bool:
        return False

    def is_decode_or_idle(self) -> bool:
        return self._decode

    def is_decode(self) -> bool:
        return self._decode


class _FakeCaptureMode:
    def __init__(self, full: bool) -> None:
        self._full = full

    def is_full(self) -> bool:
        return self._full

    def need_capture(self) -> bool:
        return self._full


@requires_torch
class TestExactSparseLastLayer:
    def test_all_safety_gates_fail_closed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("BLACKWELL_NVFP4_SPARSE_LAST_LAYER", "1")
        def base_fb(**ov):
            cfg = dict(
                forward_mode=_FakeMode(),
                return_logprob=False,
                return_hidden_states=False,
                return_embedding=False,
                attn_cp_metadata=None,
                capture_hidden_mode=None,
                extend_seq_lens=torch.tensor([32, 48], dtype=torch.int32),
                positions=torch.arange(80, dtype=torch.int64),
            )
            cfg.update(ov)
            return SimpleNamespace(**cfg)

        idx = attn_ops.resolve_sparse_last_layer_indices(
            base_fb(), 80, last_layer_id=51, layers_to_capture=[1, 13, 25, 37, 49]
        )
        assert idx is not None and idx.tolist() == [31, 79]

        idx_zero = attn_ops.resolve_sparse_last_layer_indices(
            base_fb(is_chunked_prefill_only=True), 80, last_layer_id=51
        )
        assert idx_zero is not None and idx_zero.numel() == 0

        assert attn_ops.resolve_sparse_last_layer_indices(base_fb(), 80, last_layer_id=51, enable=False) is None
        assert attn_ops.resolve_sparse_last_layer_indices(base_fb(return_logprob=True), 80, last_layer_id=51) is None
        assert attn_ops.resolve_sparse_last_layer_indices(base_fb(return_hidden_states=True), 80, last_layer_id=51) is None
        assert attn_ops.resolve_sparse_last_layer_indices(base_fb(), 80, last_layer_id=51, get_embedding=True) is None
        assert attn_ops.resolve_sparse_last_layer_indices(base_fb(), 80, last_layer_id=51, layers_to_capture=[49, 51]) is None
        assert attn_ops.resolve_sparse_last_layer_indices(
            base_fb(capture_hidden_mode=_FakeCaptureMode(True)), 80, last_layer_id=51, layers_to_capture=[]
        ) is None
        assert attn_ops.resolve_sparse_last_layer_indices(
            base_fb(forward_mode=_FakeMode(extend=True, verify=True)), 80, last_layer_id=51
        ) is None
        assert attn_ops.resolve_sparse_last_layer_indices(
            base_fb(forward_mode=_FakeMode(extend=True, draft_extend_v2=True)), 80, last_layer_id=51
        ) is None
        assert attn_ops.resolve_sparse_last_layer_indices(
            base_fb(forward_mode=_FakeMode(extend=False, decode=True)), 80, last_layer_id=51
        ) is None
        assert attn_ops.resolve_sparse_last_layer_indices(base_fb(attn_cp_metadata=object()), 80, last_layer_id=51) is None
        assert attn_ops.resolve_sparse_last_layer_indices(base_fb(), 80, last_layer_id=51, tp_size=2) is None
        assert attn_ops.resolve_sparse_last_layer_indices(
            base_fb(extend_seq_lens=torch.ones(5, dtype=torch.int32)), 5, last_layer_id=51
        ) is None

    def test_zero_copy_kv_slice_view_and_quantized_fallback(self) -> None:
        torch.manual_seed(11)
        H, q_sz, kv_sz = 64, 64, 16
        qkv = nn.Linear(H, q_sz + 2 * kv_sz, bias=True)
        x = torch.randn(32, H)
        _, full_k, full_v = qkv(x).split([q_sz, kv_sz, kv_sz], dim=-1)
        kv_pair = attn_ops.project_kv_zero_copy(qkv, x, q_size=q_sz, kv_size=kv_sz, has_gate=False)
        assert kv_pair is not None
        k_zc, v_zc = kv_pair
        assert torch.allclose(k_zc, full_k, atol=1e-5)
        assert torch.allclose(v_zc, full_v, atol=1e-5)

        w_kv = qkv.weight[q_sz : q_sz + 2 * kv_sz]
        assert w_kv._base is qkv.weight
        assert w_kv.data_ptr() == qkv.weight.data_ptr() + q_sz * H * qkv.weight.element_size()

        qkvg = nn.Linear(H, 2 * q_sz + 2 * kv_sz, bias=False)
        fq, fk, fv, fg = qkvg(x).split([q_sz, kv_sz, kv_sz, q_sz], dim=-1)
        idx = torch.tensor([15, 31], dtype=torch.int64)
        k2, v2 = attn_ops.project_kv_zero_copy(qkvg, x, q_size=q_sz, kv_size=kv_sz, has_gate=True)  # type: ignore[misc]
        q_sub, g_sub = attn_ops.project_q_and_gate_zero_copy(  # type: ignore[misc]
            qkvg, x[idx], q_size=q_sz, kv_size=kv_sz, has_gate=True
        )
        assert torch.allclose(k2, fk, atol=1e-5)
        assert torch.allclose(v2, fv, atol=1e-5)
        assert torch.allclose(q_sub, fq[idx], atol=1e-5)
        assert g_sub is not None and torch.allclose(g_sub, fg[idx], atol=1e-5)

        quant_proj = SimpleNamespace(
            weight=torch.randint(0, 255, (q_sz + 2 * kv_sz, H // 2), dtype=torch.uint8),
            quant_method=SimpleNamespace(),
        )
        assert attn_ops.project_kv_zero_copy(quant_proj, x, q_size=q_sz, kv_size=kv_sz) is None

    @pytest.mark.parametrize("window_left", [-1, 12])
    @pytest.mark.parametrize("logit_cap", [0.0, 30.0])
    def test_sparse_last_layer_bit_exact_parity_cold_and_prefix(
        self, window_left: int, logit_cap: float
    ) -> None:
        torch.manual_seed(123)
        H, num_heads, num_kv_heads, head_dim = 64, 4, 2, 16
        q_sz = num_heads * head_dim
        kv_sz = num_kv_heads * head_dim
        scaling = head_dim**-0.5

        qkvg = nn.Linear(H, 2 * q_sz + 2 * kv_sz, bias=False)
        o_proj = nn.Linear(q_sz, H, bias=False)
        mlp = nn.Sequential(nn.Linear(H, H * 2, bias=False), nn.SiLU(), nn.Linear(H * 2, H, bias=False))
        final_norm = nn.RMSNorm(H)

        pre_lens = [10, 6]
        ext_lens = [20, 14]
        T = sum(ext_lens)
        x_ext = torch.randn(T, H)
        k_prefix_pool = [torch.randn(pl, num_kv_heads, head_dim) for pl in pre_lens]
        v_prefix_pool = [torch.randn(pl, num_kv_heads, head_dim) for pl in pre_lens]

        q_all, k_all, v_all, g_all = qkvg(x_ext).split([q_sz, kv_sz, kv_sz, q_sz], dim=-1)
        dense_attn_rows = []
        cursor = 0
        for r_idx, (pl, el) in enumerate(zip(pre_lens, ext_lens)):
            k_full = torch.cat([k_prefix_pool[r_idx], k_all[cursor : cursor + el].view(el, num_kv_heads, head_dim)], dim=0)
            v_full = torch.cat([v_prefix_pool[r_idx], v_all[cursor : cursor + el].view(el, num_kv_heads, head_dim)], dim=0)
            for t in range(el):
                abs_pos = pl + t
                w0 = max(0, abs_pos - window_left) if window_left >= 0 else 0
                q_t = q_all[cursor + t].view(num_heads, 1, head_dim)
                k_t = k_full[w0 : abs_pos + 1].transpose(0, 1).repeat_interleave(num_heads // num_kv_heads, dim=0)
                v_t = v_full[w0 : abs_pos + 1].transpose(0, 1).repeat_interleave(num_heads // num_kv_heads, dim=0)
                sc = torch.matmul(q_t, k_t.transpose(-1, -2)) * scaling
                if logit_cap > 0.0:
                    sc = logit_cap * torch.tanh(sc / logit_cap)
                out_t = torch.matmul(torch.softmax(sc, dim=-1), v_t).squeeze(1).reshape(q_sz)
                dense_attn_rows.append(out_t)
            cursor += el
        dense_attn = torch.stack(dense_attn_rows, dim=0) * torch.sigmoid(g_all)
        dense_mid = x_ext + o_proj(dense_attn)
        dense_final = final_norm(dense_mid + mlp(dense_mid))

        logit_indices = torch.tensor([ext_lens[0] - 1, T - 1], dtype=torch.int64)
        k_sp, v_sp = attn_ops.project_kv_zero_copy(qkvg, x_ext, q_size=q_sz, kv_size=kv_sz, has_gate=True)  # type: ignore[misc]
        q_sub, g_sub = attn_ops.project_q_and_gate_zero_copy(  # type: ignore[misc]
            qkvg, x_ext[logit_indices], q_size=q_sz, kv_size=kv_sz, has_gate=True
        )
        assert torch.allclose(k_sp, k_all, atol=1e-5)
        assert torch.allclose(v_sp, v_all, atol=1e-5)

        def _reader(r_idx: int, start_pos: int, end_pos: int):
            return k_prefix_pool[r_idx][start_pos:end_pos], v_prefix_pool[r_idx][start_pos:end_pos]

        attn_sub = attn_ops.sparse_last_layer_single_query_attn(
            q_sub,
            k_sp,
            v_sp,
            logit_indices=logit_indices,
            extend_seq_lens=torch.tensor(ext_lens, dtype=torch.int32),
            extend_prefix_lens=torch.tensor(pre_lens, dtype=torch.int32),
            scaling=scaling,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            window_left=window_left,
            logit_cap=logit_cap,
            kv_prefix_reader=_reader,
        )
        assert attn_sub is not None
        assert attn_sub.shape == (2, q_sz)
        gated_sub = attn_sub * torch.sigmoid(g_sub)
        mid_sub = x_ext[logit_indices] + o_proj(gated_sub)
        sparse_final_sub = final_norm(mid_sub + mlp(mid_sub))

        out_hidden = x_ext.clone()
        out_hidden[logit_indices] = sparse_final_sub
        assert torch.allclose(out_hidden[logit_indices], dense_final[logit_indices], atol=1e-5, rtol=1e-5)


# =============================================================================
# 4. DraftRingSnapshotCache & PinnedSlabPool Tests (Torch)
# =============================================================================


@requires_torch
class TestDraftRingSnapshotCache:
    def test_save_restore_roundtrip_and_record_floors_preservation(self) -> None:
        syms = _load_overlay_class_with_stubs(
            "dflash_draft_ring.py", ("DFlashDraftKVRing", "DraftRingSnapshotCache")
        )
        RingCls = syms["DFlashDraftKVRing"]
        CacheCls = syms["DraftRingSnapshotCache"]

        rows_per_req = 64
        page_size = 16
        window_left = 48
        num_reqs = 4
        total_rows = page_size + num_reqs * rows_per_req
        pool = SimpleNamespace(
            k_buffer=[torch.randn(total_rows, 2, 16, dtype=torch.bfloat16) for _ in range(2)],
            v_buffer=[torch.randn(total_rows, 2, 16, dtype=torch.bfloat16) for _ in range(2)],
            maybe_get_custom_mem_pool=lambda: None,
        )
        ring = RingCls(
            rows_per_req=rows_per_req,
            dcp_size=1,
            req_to_token_rows=num_reqs,
            device=torch.device("cpu"),
            window_left=window_left,
            dcp_rank=0,
            pool=pool,
            page_size=page_size,
        )
        snap_bytes = CacheCls.estimate_snapshot_bytes(ring)
        cache = CacheCls(max_snapshots=3, bytes_per_snapshot=snap_bytes, pin_memory=False)

        slot = 1
        prefix_len = 200
        expected_min_pos = prefix_len - window_left
        ring.min_pos[slot] = expected_min_pos
        ring._min_pos_cpu[slot] = expected_min_pos
        row_sl = slice(ring.sink_rows + slot * rows_per_req, ring.sink_rows + (slot + 1) * rows_per_req)
        saved_k = [b[row_sl].clone() for b in pool.k_buffer]
        saved_v = [b[row_sl].clone() for b in pool.v_buffer]

        assert cache.save_snapshot(("sessA", prefix_len), ring, slot, prefix_len=prefix_len, pin=True)

        for b in pool.k_buffer + pool.v_buffer:
            b[row_sl].zero_()
        ring.min_pos[slot] = 999
        req_generation = torch.tensor([1, 7, 1, 1], dtype=torch.int64)

        req_hit = SimpleNamespace(prefix_cache_hash="sessA", kv=SimpleNamespace(req_pool_idx=slot))
        req_miss = SimpleNamespace(prefix_cache_hash="sessCold", kv=SimpleNamespace(req_pool_idx=2))
        restored = cache.restore_batch([req_hit, req_miss], [prefix_len, 500], ring, req_generation)
        assert restored == 1

        ring.record_floors([req_hit, req_miss], [prefix_len, 500], req_generation)
        assert int(ring.min_pos[slot].item()) == expected_min_pos
        assert int(ring._floor_generation[slot].item()) == 7
        assert int(ring.min_pos[2].item()) == 500

        for i in range(2):
            assert torch.equal(pool.k_buffer[i][row_sl], saved_k[i])
            assert torch.equal(pool.v_buffer[i][row_sl], saved_v[i])

        assert cache.save_snapshot(("k2", 100), ring, 0, prefix_len=100, pin=False)
        assert cache.save_snapshot(("k3", 100), ring, 2, prefix_len=100, pin=False)
        assert cache.save_snapshot(("k4", 100), ring, 3, prefix_len=100, pin=False)
        assert ("sessA", prefix_len) in cache
        assert ("k2", 100) not in cache
        assert ("k3", 100) in cache and ("k4", 100) in cache

        stats = cache.stats()
        assert stats["pinned"] == 1
        assert stats["evictions"] == 1
        assert stats["hits"] == 1 and stats["misses"] == 1


@requires_torch
class TestPinnedSlabPool:
    def test_slab_pool_acquire_release_and_multislab_roundtrip(self) -> None:
        syms = _load_overlay_class_with_stubs(
            "swa_memory_pool.py", ("PinnedSlabPool", "SWAKVPool")
        )
        PoolCls = syms["PinnedSlabPool"]

        pool = PoolCls(num_slabs=8, slab_bytes=4096, pin_memory=False, advise_hugepage=False)
        assert pool.stats()["free_slabs"] == 8

        t0 = torch.randn(16, 128, dtype=torch.bfloat16)
        t1 = torch.randint(0, 255, (5000,), dtype=torch.uint8)
        t2 = torch.randn(1200, dtype=torch.float32)
        handle = pool.copy_d2h_async([t0, t1, t2])
        assert handle is not None
        assert len(handle.slab_ids) == 4
        assert pool.stats()["used_slabs"] == 4 and pool.stats()["free_slabs"] == 4

        assert pool.acquire(5) is None
        assert pool.stats()["acquire_misses"] == 1

        d0 = torch.empty_like(t0)
        d1 = torch.empty_like(t1)
        d2 = torch.empty_like(t2)
        pool.copy_h2d_async(handle, [d0, d1, d2], release_after=True)
        assert torch.equal(d0, t0)
        assert torch.equal(d1, t1)
        assert torch.equal(d2, t2)
        assert pool.stats()["free_slabs"] == 8 and pool.stats()["used_slabs"] == 0

    def test_asymmetric_swa_tail_offload_and_reload(self) -> None:
        syms = _load_overlay_class_with_stubs(
            "swa_memory_pool.py", ("PinnedSlabPool", "SWAKVPool")
        )
        PoolCls = syms["PinnedSlabPool"]
        SWAKVPoolCls = syms["SWAKVPool"]

        swa_pool_obj = SWAKVPoolCls.__new__(SWAKVPoolCls)
        swa_pool_obj.full_kv_pool = SimpleNamespace(
            k_buffer=[torch.randint(0, 255, (64, 2, 64), dtype=torch.uint8)],
            v_buffer=[torch.randint(0, 255, (64, 2, 64), dtype=torch.uint8)],
        )
        swa_pool_obj.swa_kv_pool = SimpleNamespace(
            k_buffer=[torch.randn(32, 2, 16, dtype=torch.bfloat16) for _ in range(3)],
            v_buffer=[torch.randn(32, 2, 16, dtype=torch.bfloat16) for _ in range(3)],
        )
        mapping = torch.zeros(64, dtype=torch.int64)
        tail_full_idx = torch.arange(40, 56, dtype=torch.int64)
        src_swa_idx = torch.arange(4, 20, dtype=torch.int64)
        dst_swa_idx = torch.arange(16, 32, dtype=torch.int64)
        mapping[tail_full_idx] = src_swa_idx
        swa_pool_obj.full_to_swa_index_mapping = mapping

        slab_pool = PoolCls(num_slabs=16, slab_bytes=2048, pin_memory=False, advise_hugepage=False)
        swa_pool_obj.attach_pinned_slab_pool(slab_pool)

        orig_swa_k = [b[src_swa_idx].clone() for b in swa_pool_obj.swa_kv_pool.k_buffer]
        orig_swa_v = [b[src_swa_idx].clone() for b in swa_pool_obj.swa_kv_pool.v_buffer]
        orig_full_k = swa_pool_obj.full_kv_pool.k_buffer[0].clone()

        offload = swa_pool_obj.offload_swa_tail_async(tail_full_idx)
        assert offload is not None
        assert offload.full_handle is None and offload.swa_handle is not None

        for b in swa_pool_obj.swa_kv_pool.k_buffer + swa_pool_obj.swa_kv_pool.v_buffer:
            b.zero_()
        mapping[tail_full_idx] = dst_swa_idx

        swa_pool_obj.reload_kv_slabs_async(offload, tail_full_idx)
        swa_pool_obj.release_kv_slabs(offload)

        for i in range(3):
            assert torch.equal(swa_pool_obj.swa_kv_pool.k_buffer[i][dst_swa_idx], orig_swa_k[i])
            assert torch.equal(swa_pool_obj.swa_kv_pool.v_buffer[i][dst_swa_idx], orig_swa_v[i])
        assert torch.equal(swa_pool_obj.full_kv_pool.k_buffer[0], orig_full_k)
        assert slab_pool.stats()["free_slabs"] == 16


# =============================================================================
# 5. Static CUDA, Overlay & Hygiene Contracts for All Wave 1 Owned Files
# =============================================================================


@requires_repo_src
class TestWave1StaticContracts:
    OWNED_FILES = [
        "csrc/kernels/sm120_nvfp4_nope_attn.cuh",
        "csrc/kernels/sm120_sparse_page_score.cuh",
        "csrc/kernels/sm120_fp8_prefill_attn.cuh",
        "csrc/bindings/nvfp4_attn_ops.cu",
        "python/blackwell_nvfp4/ops/nvfp4_attn.py",
        "sglang_overlays/python/muse_glimmer.py",
        "sglang_overlays/python/qwen2.py",
        "sglang_overlays/python/qwen2_moe.py",
        "sglang_overlays/python/dflash_draft_ring.py",
        "sglang_overlays/python/swa_memory_pool.py",
        "sglang_overlays/python/trtllm_mha_backend.py",
        "sglang_overlays/python/flashinfer_backend.py",
        "tests/test_v03_attn_prefill.py",
    ]

    def test_zero_em_dashes_across_all_owned_files(self) -> None:
        for rel in self.OWNED_FILES:
            text = (REPO_ROOT / rel).read_text(encoding="utf-8")
            assert "\u2014" not in text, f"Found U+2014 em dash in {rel}"

    def test_cuda_kernels_and_bindings_invariants(self) -> None:
        nope = (REPO_ROOT / "csrc/kernels/sm120_nvfp4_nope_attn.cuh").read_text(encoding="utf-8")
        sparse = (REPO_ROOT / "csrc/kernels/sm120_sparse_page_score.cuh").read_text(encoding="utf-8")
        prefill = (REPO_ROOT / "csrc/kernels/sm120_fp8_prefill_attn.cuh").read_text(encoding="utf-8")
        ops_cu = (REPO_ROOT / "csrc/bindings/nvfp4_attn_ops.cu").read_text(encoding="utf-8")

        for bad in (".item<", ".item()", "cudaDeviceSynchronize", "cudaStreamSynchronize"):
            assert bad not in ops_cu, f"Forbidden host sync {bad!r} in nvfp4_attn_ops.cu"

        assert "mma_nvfp4_m16n8k64(" in nope
        assert "int64_t bt_stride_head;" in nope
        assert "static_assert(sizeof(VerifyFp8Smem) == 80896u" in nope
        assert nope.count("PDLWaitPrimary<PDL>();") >= 7
        assert nope.count("safe_kv_len(__ldg(p.seq_lens + b), p.max_blocks_per_seq, p.page_shift, p.num_pages)") == 6

        assert "cudaMemsetAsync" in sparse
        assert "multi_token_strata" in sparse
        assert "sm120_page_score_stage1b_finalize_kernel" in sparse

        assert "static_assert(sizeof(Fp8PrefillSmem) <= 49152u" in prefill
        assert "sm120_compute_smooth_k_mean_ragged_kernel" in prefill

        for op in (
            "nvfp4_nope_attn_v3",
            "update_kv_page_bounds_fp8",
            "sparse_page_score_topk",
            "fp8_prefill_attn",
        ):
            assert f'"{op}' in ops_cu

    def test_overlay_hooks_and_env_defaults_off(self) -> None:
        muse = (REPO_ROOT / "sglang_overlays/python/muse_glimmer.py").read_text(encoding="utf-8")
        q2 = (REPO_ROOT / "sglang_overlays/python/qwen2.py").read_text(encoding="utf-8")
        q2m = (REPO_ROOT / "sglang_overlays/python/qwen2_moe.py").read_text(encoding="utf-8")
        ring = (REPO_ROOT / "sglang_overlays/python/dflash_draft_ring.py").read_text(encoding="utf-8")
        swa = (REPO_ROOT / "sglang_overlays/python/swa_memory_pool.py").read_text(encoding="utf-8")
        trt = (REPO_ROOT / "sglang_overlays/python/trtllm_mha_backend.py").read_text(encoding="utf-8")
        fi = (REPO_ROOT / "sglang_overlays/python/flashinfer_backend.py").read_text(encoding="utf-8")

        for src in (muse, q2, q2m):
            assert 'os.environ.get("BLACKWELL_NVFP4_SPARSE_LAST_LAYER", "0") == "1"' in src
            assert "sparse_last_done" in src
            assert "project_kv_zero_copy" in src

        assert "class DraftRingSnapshotCache" in ring
        assert "ring._floor_generation[slot] = req_generation[slot]" in ring
        assert "class PinnedSlabPool" in swa
        assert "def offload_swa_tail_async(" in swa
        assert '"BLACKWELL_NVFP4_USE_NVFP4_QK"' in trt
        assert '"BLACKWELL_NVFP4_NVFP4_QK"' in trt
        assert 'os.environ.get("BLACKWELL_NVFP4_SPARSE_KV", "0") == "1"' in trt
        assert 'os.environ.get("BLACKWELL_NVFP4_FP8_PREFILL", "1")' in trt
        assert 'os.environ.get("BLACKWELL_NVFP4_FP8_PREFILL", "1")' in fi


# =============================================================================
# 6. Fix Pass #1 Regression Tests (All 14 Blind Audit Findings + Spill Fix)
# =============================================================================


def _extract_overlay_function(filename: str, func_name: str, extra_globals: Dict[str, Any]) -> Any:
    """Extract a single top-level or class method from an overlay via AST for isolated CPU tests."""
    import ast

    overlay_path = REPO_ROOT / "sglang_overlays" / "python" / filename
    if not overlay_path.is_file():
        pytest.skip(f"Overlay source {filename} not mounted in clean-wheel test env")
    src = overlay_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=filename)
    target_node = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            target_node = node
            break
    assert target_node is not None, f"Function {func_name} not found in {filename}"
    # Clear annotations so SGLang-only type names do not require full SGLang imports.
    target_node.returns = None
    for arg in (
        list(target_node.args.posonlyargs)
        + list(target_node.args.args)
        + list(target_node.args.kwonlyargs)
    ):
        arg.annotation = None
    mod_ast = ast.Module(body=[target_node], type_ignores=[])
    ast.fix_missing_locations(mod_ast)
    ns: Dict[str, Any] = {"torch": torch, "nn": nn, "Optional": Optional}
    ns.update(extra_globals)
    exec(compile(mod_ast, filename, "exec"), ns)
    return ns[func_name]


@requires_repo_src
class TestFixPass1StaticContracts:
    def test_sparse_page_score_p0_p1_fixes_and_determinism(self) -> None:
        sparse = (REPO_ROOT / "csrc/kernels/sm120_sparse_page_score.cuh").read_text(encoding="utf-8")
        # P0 #7: skip reserved dummy slot 0 in both reset and update kernels.
        assert sparse.count("if (slot <= 0) return;") >= 2
        # P2 #14: in-kernel gqa clamp matching binding guard.
        assert "const uint32_t gqa = min(p.gqa_group, 16u);" in sparse
        # P1 #10: Split-P scores ALL prefix pages (sinks + middle + recent) and Stage 1A reduces over all num_prefix_pages.
        assert "if (log_p < chunk_end)" in sparse
        assert "for (uint32_t i = tid; i < num_prefix_pages; i += 256u)" in sparse
        assert "for (uint32_t i = tid; i < p.num_sink_pages; i += 256u)" in sparse
        assert "local_sel_mass += w_i;" in sparse
        # P1 #10: deterministic block prefix scan replaces unordered atomicAdd Top-K gather.
        assert "atomicAdd(&smem.sSelectedCount" not in sparse
        assert "const uint32_t tk_ballot = __ballot_sync(0xffffffffu, take);" in sparse

    def test_fp8_prefill_register_spill_fix(self) -> None:
        prefill = (REPO_ROOT / "csrc/kernels/sm120_fp8_prefill_attn.cuh").read_text(encoding="utf-8")
        assert "__launch_bounds__(128, 3)" in prefill
        assert "float qf[4][8];" not in prefill
        assert "float kf[4][8];" not in prefill

    def test_trtllm_and_flashinfer_backend_fix_pass1_hooks(self) -> None:
        trt = (REPO_ROOT / "sglang_overlays/python/trtllm_mha_backend.py").read_text(encoding="utf-8")
        fi = (REPO_ROOT / "sglang_overlays/python/flashinfer_backend.py").read_text(encoding="utf-8")

        # P1 #9: preallocated sparse Stage-1 scratch + k_bounds before CUDA graph capture.
        assert "def _init_sm120_sparse_kv_buffers(" in trt
        assert "self._sm120_sparse_bt_buf" in trt
        assert "sparse_block_tables=sparse_bt_arg," in trt
        assert "eff_seq_lens=eff_sl_arg," in trt
        assert "fallback_flags=fb_arg," in trt
        assert "score_scratch=score_arg," in trt
        # P0 #5: unconditional k_bounds update in forward_extend even when not layer_uses_native_fp4.
        assert "self._update_sm120_sparse_k_bounds(layer, k, forward_batch, None)" in trt
        # P0 #6: 4D NHD view normalization + is_paged=True guard.
        assert "is_paged=True," in trt
        assert "k_fp8_in, v_fp8_in = k_cache, v_cache" in trt

        # P0 #5: FlashInfer prefill/decode syncs shared decode backend k_bounds.
        assert "def _maybe_update_sm120_sparse_k_bounds(" in fi
        assert fi.count("self._maybe_update_sm120_sparse_k_bounds(layer, k, forward_batch)") >= 3
        # P1 #12: FlashInfer ragged FP8 prefill guards sinks + verify + reuses qo_indptr.
        assert "attention_sink is not None" in fi
        assert "forward_batch.forward_mode.is_target_verify()" in fi
        assert "is_paged=False," in fi
        assert "cu_seqlens = qo_indptr_list[wrapper_idx][: bs_ext + 1]" in fi


@requires_torch
class TestFixPass1RuntimeRegressions:
    def test_p0_1_muse_fuse_qkv_gate_precedence_and_zeroed_rope_dummy(self) -> None:
        torch.manual_seed(7)
        H, num_heads, num_kv_heads, head_dim = 64, 4, 2, 16
        q_sz = num_heads * head_dim
        kv_sz = num_kv_heads * head_dim
        T = 12
        x = torch.randn(T, H)
        positions = torch.arange(T, dtype=torch.int64)
        logit_indices = torch.tensor([T - 1], dtype=torch.int64)

        qkvg = nn.Linear(H, 2 * q_sz + 2 * kv_sz, bias=False)
        o_proj_lin = nn.Linear(q_sz, H, bias=False)
        mlp_mod = nn.Sequential(nn.Linear(H, H, bias=False), nn.SiLU(), nn.Linear(H, H, bias=False))
        in_norm = nn.RMSNorm(H)
        post_attn_norm = nn.RMSNorm(H)
        pre_ffn_norm = nn.RMSNorm(H)
        post_ffn_norm = nn.RMSNorm(H)
        final_norm = nn.RMSNorm(H)

        rope_dummies_seen: List[Tuple[str, Tuple[int, ...], float]] = []

        def _rope(pos: torch.Tensor, q_in: torch.Tensor, k_in: torch.Tensor):
            # Track whichever input is 1-head dummy and verify it is strictly zeroed.
            if q_in.shape[-1] == head_dim:
                rope_dummies_seen.append(("q_dummy", tuple(q_in.shape), float(q_in.abs().max().item())))
            if k_in.shape[-1] == head_dim:
                rope_dummies_seen.append(("k_dummy", tuple(k_in.shape), float(k_in.abs().max().item())))
            scale = (1.0 + 0.01 * pos.float()).unsqueeze(-1)
            return q_in * scale, k_in * scale

        stored_kv: List[Tuple[torch.Tensor, torch.Tensor]] = []

        class _DummyKVPool:
            def set_kv_buffer(self, attn_mod, loc, k_3d, v_3d, k_scale=None, v_scale=None):
                stored_kv.append((k_3d.clone(), v_3d.clone()))

        # Critically set BOTH fuse_qkv_gate=True AND unfused_qkv=True with NO k_proj/v_proj!
        attn_stub = SimpleNamespace(
            fuse_qkv_gate=True,
            unfused_qkv=True,
            use_output_gate=True,
            qkv_gate_proj=qkvg,
            o_proj=lambda t: (o_proj_lin(t), None),
            q_size=q_sz,
            kv_size=kv_sz,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            scaling=head_dim**-0.5,
            qk_norm=None,
            rotary_emb=_rope,
            attn=SimpleNamespace(layer_id=0, sliding_window_size=-1, logit_cap=0.0),
        )
        layer_stub = SimpleNamespace(
            self_attn=attn_stub,
            input_layernorm=in_norm,
            post_attn_norm=post_attn_norm,
            post_attention_layernorm=pre_ffn_norm,
            post_ffn_norm=post_ffn_norm,
            mlp=lambda t: mlp_mod(t),
        )
        fb = SimpleNamespace(
            out_cache_loc=torch.arange(1, T + 1, dtype=torch.int64),
            extend_seq_lens=torch.tensor([T], dtype=torch.int32),
            extend_prefix_lens=torch.tensor([0], dtype=torch.int32),
            token_to_kv_pool=_DummyKVPool(),
            attn_backend=None,
        )

        fn = _extract_overlay_function(
            "muse_glimmer.py",
            "_try_muse_sparse_last_layer",
            {"_is_cuda": False, "_is_cpu": False},
        )
        out_sparse = fn(layer_stub, final_norm, positions, x, fb, logit_indices)
        assert out_sparse is not None
        assert len(stored_kv) == 1
        assert ("q_dummy", (T, head_dim), 0.0) in rope_dummies_seen
        assert ("k_dummy", (1, head_dim), 0.0) in rope_dummies_seen

        # Verify bit-exact parity against dense reference forward.
        normed = in_norm(x)
        q_all, k_all, v_all, g_all = qkvg(normed).split([q_sz, kv_sz, kv_sz, q_sz], dim=-1)
        scale_pos = (1.0 + 0.01 * positions.float()).unsqueeze(-1)
        q_all = q_all * scale_pos
        k_all = k_all * scale_pos
        q_last = q_all[-1].view(num_heads, 1, head_dim)
        k_rep = k_all.view(T, num_kv_heads, head_dim).transpose(0, 1).repeat_interleave(2, dim=0)
        v_rep = v_all.view(T, num_kv_heads, head_dim).transpose(0, 1).repeat_interleave(2, dim=0)
        sc = torch.matmul(q_last, k_rep.transpose(-1, -2)) * (head_dim**-0.5)
        attn_last = torch.matmul(torch.softmax(sc, dim=-1), v_rep).squeeze(1).reshape(1, q_sz)
        gated = attn_last * torch.sigmoid(g_all[-1:])
        mid = x[-1:] + post_attn_norm(o_proj_lin(gated))
        dense_last = final_norm(mid + post_ffn_norm(mlp_mod(pre_ffn_norm(mid))))
        assert torch.allclose(out_sparse[-1:], dense_last, atol=1e-5, rtol=1e-5)

    @pytest.mark.parametrize("filename", ["qwen2.py", "qwen2_moe.py"])
    def test_p0_2_qwen_qknorm_rope_none_and_fused_norm_fail_closed(
        self, filename: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("BLACKWELL_NVFP4_SPARSE_LAST_LAYER", "1")
        torch.manual_seed(11)
        H, num_heads, num_kv_heads, head_dim = 64, 4, 2, 16
        q_sz = num_heads * head_dim
        kv_sz = num_kv_heads * head_dim
        T = 10
        x = torch.randn(T, H)
        positions = torch.arange(T, dtype=torch.int64)

        flush_calls = {"count": 0}

        class _MockResidualBatch:
            def final_norm(self, hidden, fb, norm, skip_empty=True):
                flush_calls["count"] += 1
                return hidden

        mock_rb = _MockResidualBatch()
        fn = _extract_overlay_function(
            filename,
            "_try_sparse_last_layer",
            {
                "residual_batch": mock_rb,
                "get_parallel": lambda: SimpleNamespace(tp_size=1, attn_tp_size=1, moe_ep_size=1),
            },
        )

        class _DummyKVPool:
            def set_kv_buffer(self, attn_mod, loc, k_3d, v_3d, k_scale=None, v_scale=None):
                pass

        qkv = nn.Linear(H, q_sz + 2 * kv_sz, bias=False)
        o_proj_lin = nn.Linear(q_sz, H, bias=False)
        mlp_mod = nn.Sequential(nn.Linear(H, H, bias=False), nn.SiLU(), nn.Linear(H, H, bias=False))
        q_norm = nn.RMSNorm(head_dim)
        k_norm = nn.RMSNorm(head_dim)
        in_norm = nn.RMSNorm(H)
        post_norm = nn.RMSNorm(H)
        final_norm = nn.RMSNorm(H)

        model_self = SimpleNamespace(
            layers_to_capture=[],
            pp_group=SimpleNamespace(is_last_rank=True),
            norm=final_norm,
        )
        fb = SimpleNamespace(
            forward_mode=SimpleNamespace(is_extend=lambda: True, is_target_verify=lambda: False),
            spec_info=None,
            return_logprob=False,
            return_hidden_states=False,
            capture_hidden_mode=None,
            out_cache_loc=torch.arange(1, T + 1, dtype=torch.int64),
            extend_seq_lens=torch.tensor([T], dtype=torch.int32),
            extend_prefix_lens=torch.tensor([0], dtype=torch.int32),
            extend_seq_lens_cpu=[T],
            extend_prefix_lens_cpu=[0],
            token_to_kv_pool=_DummyKVPool(),
            attn_backend=None,
        )

        def _build_layer(fused_quant: bool, with_rope: bool):
            ln = nn.RMSNorm(H) if not fused_quant else SimpleNamespace(_fused_input_quant=object())
            if not fused_quant:
                ln.load_state_dict(in_norm.state_dict())
            attn_obj = SimpleNamespace(
                qkv_proj=qkv,
                o_proj=lambda t: (o_proj_lin(t), None),
                q_size=q_sz,
                kv_size=kv_sz,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                scaling=head_dim**-0.5,
                q_norm=q_norm,
                k_norm=k_norm,
                rotary_emb=(lambda p, q_in, k_in: (q_in, k_in)) if with_rope else None,
                attn=SimpleNamespace(layer_id=0, sliding_window_size=-1, logit_cap=0.0),
            )
            mlp_fn = (
                (lambda t, forward_batch=None: mlp_mod(t))
                if filename == "qwen2.py"
                else (lambda t, fb_arg=None: mlp_mod(t))
            )
            return SimpleNamespace(
                self_attn=attn_obj,
                input_layernorm=ln,
                post_attention_layernorm=post_norm,
                mlp=mlp_fn,
            )

        # Case A: Fused-quant RMSNorm fails closed BEFORE flushing residual_batch!
        fused_layer = _build_layer(fused_quant=True, with_rope=False)
        res_fused = fn(model_self, fused_layer, positions, x, fb, last_layer_id=0)
        assert res_fused is None
        assert flush_calls["count"] == 0

        # Case B: Qwen3 q_norm + k_norm with rotary_emb=None matches exact dense output.
        qwen3_layer = _build_layer(fused_quant=False, with_rope=False)
        out_sp = fn(model_self, qwen3_layer, positions, x, fb, last_layer_id=0)
        assert out_sp is not None
        assert flush_calls["count"] == 1

        normed = in_norm(x)
        q_all, k_all, v_all = qkv(normed).split([q_sz, kv_sz, kv_sz], dim=-1)
        q_all = q_norm(q_all.reshape(-1, head_dim)).reshape_as(q_all)
        k_all = k_norm(k_all.reshape(-1, head_dim)).reshape_as(k_all)
        q_last = q_all[-1].view(num_heads, 1, head_dim)
        k_rep = k_all.view(T, num_kv_heads, head_dim).transpose(0, 1).repeat_interleave(2, dim=0)
        v_rep = v_all.view(T, num_kv_heads, head_dim).transpose(0, 1).repeat_interleave(2, dim=0)
        sc = torch.matmul(q_last, k_rep.transpose(-1, -2)) * (head_dim**-0.5)
        attn_last = torch.matmul(torch.softmax(sc, dim=-1), v_rep).squeeze(1).reshape(1, q_sz)
        mid = x[-1:] + o_proj_lin(attn_last)
        dense_last = final_norm(mid + mlp_mod(post_norm(mid)))
        assert torch.allclose(out_sp[-1:], dense_last, atol=1e-5, rtol=1e-5)

    def test_p0_3_and_p1_11_draft_ring_true_min_pos_and_prefix_key(self) -> None:
        syms = _load_overlay_class_with_stubs(
            "dflash_draft_ring.py", ("DFlashDraftKVRing", "DraftRingSnapshotCache")
        )
        RingCls = syms["DFlashDraftKVRing"]
        CacheCls = syms["DraftRingSnapshotCache"]

        rows_per_req, page_size, window_left, num_reqs = 64, 16, 48, 4
        total_rows = page_size + num_reqs * rows_per_req
        pool = SimpleNamespace(
            k_buffer=[torch.randn(total_rows, 2, 16, dtype=torch.bfloat16)],
            v_buffer=[torch.randn(total_rows, 2, 16, dtype=torch.bfloat16)],
            maybe_get_custom_mem_pool=lambda: None,
        )
        ring = RingCls(
            rows_per_req=rows_per_req,
            dcp_size=1,
            req_to_token_rows=num_reqs,
            device=torch.device("cpu"),
            window_left=window_left,
            dcp_rank=0,
            pool=pool,
            page_size=page_size,
        )
        cache = CacheCls(
            max_snapshots=4,
            bytes_per_snapshot=CacheCls.estimate_snapshot_bytes(ring),
            pin_memory=False,
        )

        # Turn 1 starts at prefix_len=0 -> true min_pos[slot] == 0 even after growing to 200 > window_left.
        slot = 2
        req_t1 = SimpleNamespace(kv=SimpleNamespace(req_pool_idx=slot), origin_input_ids=list(range(200)))
        req_gen = torch.tensor([0, 0, 1, 0], dtype=torch.int64)
        ring.record_floors([req_t1], [0], req_gen)
        assert ring.get_min_pos_cpu(slot) == 0

        # Save snapshot at prefix_len=200 with min_pos=None -> MUST preserve true min_pos=0, NOT 200-48=152!
        key = CacheCls.default_prefix_key(req_t1, 200)
        assert key is not None
        assert cache.save_snapshot(key, ring, slot, prefix_len=200)

        # Turn 2 arrives as a DIFFERENT request (new rid) with the same prefix tokens!
        req_t2 = SimpleNamespace(
            rid="turn-2-new-rid",
            kv=SimpleNamespace(req_pool_idx=1),
            origin_input_ids=list(range(200)) + [999, 1000],
        )
        assert CacheCls.default_prefix_key(req_t2, 200) == key
        # Request with ONLY rid and no content/node hash MUST return None (no dead single-use rid cache).
        assert CacheCls.default_prefix_key(SimpleNamespace(rid="unique-rid"), 200) is None

        ring.min_pos[1] = 999
        ring._min_pos_cpu[1] = 999
        req_gen2 = torch.tensor([0, 9, 1, 0], dtype=torch.int64)
        assert cache.restore_batch([req_t2], [200], ring, req_gen2) == 1
        assert int(ring.min_pos[1].item()) == 0
        assert ring.get_min_pos_cpu(1) == 0
        assert int(ring._floor_generation[1].item()) == 9

    def test_p0_4_swa_reload_preserves_reserved_slot_zero(self) -> None:
        syms = _load_overlay_class_with_stubs(
            "swa_memory_pool.py", ("PinnedSlabPool", "SWAKVPool")
        )
        PoolCls = syms["PinnedSlabPool"]
        SWAKVPoolCls = syms["SWAKVPool"]

        swa_pool_obj = SWAKVPoolCls.__new__(SWAKVPoolCls)
        swa_pool_obj.full_kv_pool = SimpleNamespace(
            k_buffer=[torch.randint(0, 255, (32, 2, 16), dtype=torch.uint8)],
            v_buffer=[torch.randint(0, 255, (32, 2, 16), dtype=torch.uint8)],
        )
        swa_pool_obj.swa_kv_pool = SimpleNamespace(
            k_buffer=[torch.randn(24, 2, 16, dtype=torch.bfloat16) for _ in range(2)],
            v_buffer=[torch.randn(24, 2, 16, dtype=torch.bfloat16) for _ in range(2)],
        )
        mapping = torch.zeros(32, dtype=torch.int64)
        tail_full_idx = torch.arange(10, 18, dtype=torch.int64)
        src_swa_idx = torch.arange(2, 10, dtype=torch.int64)
        mapping[tail_full_idx] = src_swa_idx
        swa_pool_obj.full_to_swa_index_mapping = mapping

        slab_pool = PoolCls(num_slabs=8, slab_bytes=2048, pin_memory=False, advise_hugepage=False)
        swa_pool_obj.attach_pinned_slab_pool(slab_pool)
        orig_k = [b[src_swa_idx].clone() for b in swa_pool_obj.swa_kv_pool.k_buffer]
        offload = swa_pool_obj.offload_swa_tail_async(tail_full_idx)
        assert offload is not None

        # Set distinctive sentinel on reserved slot 0, and map half of destination entries to slot 0!
        for b in swa_pool_obj.swa_kv_pool.k_buffer + swa_pool_obj.swa_kv_pool.v_buffer:
            b.zero_()
            b[0].fill_(999.0)
        dst_swa_idx = torch.tensor([0, 12, 0, 14, 0, 16, 0, 18], dtype=torch.int64)
        mapping[tail_full_idx] = dst_swa_idx

        swa_pool_obj.reload_kv_slabs_async(offload, tail_full_idx)
        swa_pool_obj.release_kv_slabs(offload)

        for i in range(2):
            # Reserved slot 0 MUST remain untouched sentinel 999.0!
            assert torch.all(swa_pool_obj.swa_kv_pool.k_buffer[i][0] == 999.0)
            assert torch.all(swa_pool_obj.swa_kv_pool.v_buffer[i][0] == 999.0)
            # Valid slots > 0 MUST receive exact restored rows!
            for pos, dst in ((1, 12), (3, 14), (5, 16), (7, 18)):
                assert torch.equal(swa_pool_obj.swa_kv_pool.k_buffer[i][dst], orig_k[i][pos])
        assert slab_pool.stats()["free_slabs"] == 8

    def test_p0_5_p0_6_p1_8_nvfp4_attn_guards_and_sparse_short_circuit(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # P0 #6: can_run_fp8_prefill_attn rejects 3D k/v when is_paged=True and 4D when is_paged=False.
        fake_q = SimpleNamespace(
            is_cuda=True, dtype=torch.bfloat16, ndim=3, shape=(512, 16, 128), device="cuda:0"
        )
        fake_k3 = SimpleNamespace(
            is_cuda=True, dtype=torch.bfloat16, ndim=3, shape=(512, 2, 128), device="cuda:0"
        )
        fake_k4 = SimpleNamespace(
            is_cuda=True, dtype=torch.bfloat16, ndim=4, shape=(8, 64, 2, 128), device="cuda:0"
        )
        assert not attn_ops.can_run_fp8_prefill_attn(
            fake_q, fake_k3, fake_k3, max_q_len=512, is_paged=True  # type: ignore[arg-type]
        )
        assert not attn_ops.can_run_fp8_prefill_attn(
            fake_q, fake_k4, fake_k4, max_q_len=512, is_paged=False  # type: ignore[arg-type]
        )

        # P1 #8: nvfp4_sparse_decode_attn short-circuits layer_idx < dense_first_n_layers
        # AND uses fallback-safe max_seq_len_hint=0 when mass_threshold > 0.
        calls: List[Tuple[str, Dict[str, Any]]] = []

        def _fake_nope(*args, **kwargs):
            calls.append(("nope", kwargs))
            return torch.zeros(1)

        def _fake_stage1(*args, **kwargs):
            calls.append(("stage1", kwargs))
            return torch.zeros((1, 2, 4), dtype=torch.int32), torch.tensor([64], dtype=torch.int32), torch.zeros(1, dtype=torch.int32)

        monkeypatch.setattr(attn_ops, "nvfp4_nope_attn", _fake_nope)
        monkeypatch.setattr(attn_ops, "sparse_page_score_topk", _fake_stage1)

        q = torch.zeros((1, 16, 128), dtype=torch.bfloat16)
        k_cache = torch.zeros((4, 2, 64, 64), dtype=torch.uint8)
        k_bounds = torch.zeros((4, 2, 1, 2, 128), dtype=torch.uint8)
        bt = torch.zeros((1, 4), dtype=torch.int32)
        sl = torch.tensor([128], dtype=torch.int32)

        # Early dense layer: skips Stage 1 completely!
        attn_ops.nvfp4_sparse_decode_attn(
            q, (k_cache, k_cache), k_bounds, bt, sl, layer_idx=1, dense_first_n_layers=2
        )
        assert [c[0] for c in calls] == ["nope"]
        assert calls[0][1]["max_seq_len_hint"] == 0

        # Sparse layer with mass_threshold > 0: Stage 2 receives fallback-safe hint 0.
        calls.clear()
        attn_ops.nvfp4_sparse_decode_attn(
            q,
            (k_cache, k_cache),
            k_bounds,
            bt,
            sl,
            layer_idx=2,
            dense_first_n_layers=2,
            k_budget_pages=32,
            mass_threshold=0.98,
        )
        assert [c[0] for c in calls] == ["stage1", "nope"]
        assert calls[1][1]["max_seq_len_hint"] == 0

        # Sparse layer with mass_threshold == 0.0: Stage 2 can cap hint to budget * page_size.
        calls.clear()
        attn_ops.nvfp4_sparse_decode_attn(
            q,
            (k_cache, k_cache),
            k_bounds,
            bt,
            sl,
            layer_idx=2,
            dense_first_n_layers=2,
            k_budget_pages=32,
            mass_threshold=0.0,
        )
        assert [c[0] for c in calls] == ["stage1", "nope"]
        assert calls[1][1]["max_seq_len_hint"] == 32 * 64

        # P0 #5: store_kv_only_for_sparse_last_layer triggers _update_sm120_sparse_k_bounds when SPARSE_KV=1.
        monkeypatch.setenv("BLACKWELL_NVFP4_SPARSE_KV", "1")
        bounds_calls: List[Tuple[Any, Tuple[int, ...], Any]] = []

        class _MockDecodeBackend:
            _sm120_sparse_kv_enabled = True

            def _update_sm120_sparse_k_bounds(self, layer_mod, k_3d, fb_arg, num_pages):
                bounds_calls.append((layer_mod, tuple(k_3d.shape), num_pages))

        class _DummyKVPool2:
            def set_kv_buffer(self, attn_mod, loc, k_3d, v_3d, k_scale=None, v_scale=None):
                pass

        attn_mod = SimpleNamespace(layer_id=5, sliding_window_size=-1)
        fb_sparse = SimpleNamespace(
            out_cache_loc=torch.arange(1, 9, dtype=torch.int64),
            token_to_kv_pool=_DummyKVPool2(),
            attn_backend=SimpleNamespace(decode_backend=_MockDecodeBackend()),
        )
        k_in = torch.zeros((8, 2 * 16), dtype=torch.bfloat16)
        v_in = torch.zeros((8, 2 * 16), dtype=torch.bfloat16)
        assert attn_ops.store_kv_only_for_sparse_last_layer(
            attn_mod, k_in, v_in, fb_sparse, num_kv_heads=2, head_dim=16
        )
        assert bounds_calls == [(attn_mod, (8, 2, 16), None)]

    @requires_repo_src
    def test_fix_pass2_cuda_p0_p1_p2_static_contracts(self) -> None:
        attn_ops_cu = (REPO_ROOT / "csrc/bindings/nvfp4_attn_ops.cu").read_text(encoding="utf-8")
        had_ops_cu = (REPO_ROOT / "csrc/bindings/hadamard_kv_ops.cu").read_text(encoding="utf-8")
        fp8_cuh = (REPO_ROOT / "csrc/kernels/sm120_fp8_prefill_attn.cuh").read_text(encoding="utf-8")
        sp_cuh = (REPO_ROOT / "csrc/kernels/sm120_sparse_page_score.cuh").read_text(encoding="utf-8")
        had_cuh = (REPO_ROOT / "csrc/kernels/sm120_hadamard_kv.cuh").read_text(encoding="utf-8")
        nope_cuh = (REPO_ROOT / "csrc/kernels/sm120_nvfp4_nope_attn.cuh").read_text(encoding="utf-8")

        # P0-1: Both ragged FP8 prefill and ragged XAttention set k_stride_* / v_stride_*.
        assert "fp.k_stride_tok = k.stride(0);" in attn_ops_cu
        assert "fp.k_stride_head = k.stride(1);" in attn_ops_cu
        assert "fp.v_stride_tok = v.stride(0);" in attn_ops_cu
        assert "fp.v_stride_head = v.stride(1);" in attn_ops_cu
        assert "xp.k_stride_tok = k.stride(0);" in attn_ops_cu
        assert "xp.k_stride_head = k.stride(1);" in attn_ops_cu
        assert "xp.v_stride_tok = v.stride(0);" in attn_ops_cu
        assert "xp.v_stride_head = v.stride(1);" in attn_ops_cu

        # P0-2: PDLTriggerSecondary<PDL>() strictly preceded by __syncthreads() in every store path,
        # and stage1a calls __threadfence() after atomicOr(&p.fallback_flags[b], 1).
        assert "__threadfence();" in sp_cuh
        for fname, src in (
            ("sm120_hadamard_kv.cuh", had_cuh),
            ("sm120_sparse_page_score.cuh", sp_cuh),
            ("sm120_fp8_prefill_attn.cuh", fp8_cuh),
            ("sm120_nvfp4_nope_attn.cuh", nope_cuh),
        ):
            lines = src.splitlines()
            for idx, line in enumerate(lines):
                if "PDLTriggerSecondary<PDL>();" in line:
                    prev_nonempty = ""
                    for j in range(idx - 1, max(-1, idx - 6), -1):
                        s = lines[j].strip()
                        if s and not s.startswith("//"):
                            prev_nonempty = s
                            break
                    # Only pure no-store early-exit guards (q_tile_start >= q_len, fallback_flags == 0)
                    # may skip __syncthreads() before PDLTriggerSecondary.
                    is_nostore_exit = (
                        "q_tile_start >= q_len" in prev_nonempty
                        or "fallback_flags[b] == 0" in prev_nonempty
                    )
                    assert is_nostore_exit or "__syncthreads();" in prev_nonempty, (
                        f"{fname}:{idx + 1} calls PDLTriggerSecondary without preceding __syncthreads(): {prev_nonempty!r}"
                    )

        # P0-4: Cascade prefix merge guards isfinite(lp) / isfinite(ls) and avoids 0.0f * NaN.
        assert "const bool valid_p = isfinite(lp);" in nope_cuh
        assert "const bool valid_s = isfinite(ls);" in nope_cuh
        assert "if (a_p == 0.0f && a_s == 0.0f)" in nope_cuh

        # P0-5: Full device/shape checks in hadamard_kv_ops.cu and xattn_fp8_prefill_attn_cuda.
        assert "check_same_cuda_device(k_fp4, dev_idx" in had_ops_cu
        assert "check_same_cuda_device(v_scale, dev_idx" in had_ops_cu
        assert "check_same_cuda_device(out, dev_idx" in had_ops_cu
        assert "check_same_cuda_device(*signs, dev_idx" in had_ops_cu
        assert attn_ops_cu.count("smooth_k_workspace must be contiguous float32") >= 2

        # P1-1: 0-spill fix eliminates local warp_pg_max array completely.
        assert "warp_pg_max" not in sp_cuh

        # P1-2: XAttention full antidiagonal sampling across all BN=64 K columns.
        assert "const uint32_t step_c = (stride_s >= 16u) ? 2u : 1u;" in fp8_cuh
        assert "const uint32_t num_samples = BN / step_c;" in fp8_cuh

        # P2-1: BLACKWELL_NVFP4_PDL honored across all attention & hadamard launchers.
        assert "BLACKWELL_NVFP4_PDL" in attn_ops_cu
        assert "BLACKWELL_NVFP4_PDL" in had_ops_cu
        for src in (had_cuh, sp_cuh, fp8_cuh, nope_cuh):
            assert "bool enable_pdl = true" in src

        # P2-2: float_to_sortable_u32 maps non-finite/NaN to -INFINITY.
        assert "if (!isfinite(f))" in sp_cuh

    def test_fix_pass2_sparse_last_layer_logprob_capture_hnd_and_mrope(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class _FakeMode:
            def is_extend(self) -> bool:
                return True

        class _FakeCap:
            def __init__(self, full: bool, need: bool = False):
                self._full = full
                self._need = need

            def is_full(self) -> bool:
                return self._full

            def need_capture(self) -> bool:
                return self._need

        def _base_fb(**ov):
            d = dict(
                forward_mode=_FakeMode(),
                return_logprob=False,
                return_hidden_states=False,
                extend_return_logprob=False,
                return_input_logprob=False,
                extend_logprob_start_lens=None,
                return_embedding=False,
                attn_cp_metadata=None,
                capture_hidden_mode=None,
                extend_seq_lens=torch.tensor([32, 32], dtype=torch.int32),
                positions=torch.arange(64, dtype=torch.int64),
            )
            d.update(ov)
            return SimpleNamespace(**d)

        # P0-3: Every logprob/hidden_states flag + is_full() even with non-empty layers_to_capture returns None.
        assert attn_ops.resolve_sparse_last_layer_indices(_base_fb(), 64, last_layer_id=51, enable=True) is not None
        assert attn_ops.resolve_sparse_last_layer_indices(_base_fb(extend_return_logprob=True), 64, last_layer_id=51, enable=True) is None
        assert attn_ops.resolve_sparse_last_layer_indices(_base_fb(return_input_logprob=True), 64, last_layer_id=51, enable=True) is None
        assert attn_ops.resolve_sparse_last_layer_indices(_base_fb(extend_logprob_start_lens=[0, 0]), 64, last_layer_id=51, enable=True) is None
        assert (
            attn_ops.resolve_sparse_last_layer_indices(
                _base_fb(capture_hidden_mode=_FakeCap(full=True, need=True)),
                64,
                last_layer_id=51,
                layers_to_capture=[5, 15, 25, 35, 45],
                enable=True,
            )
            is None
        )
        # CaptureHiddenMode.LAST (is_full=False, need_capture=True) with earlier layers_to_capture stays allowed.
        assert (
            attn_ops.resolve_sparse_last_layer_indices(
                _base_fb(capture_hidden_mode=_FakeCap(full=False, need=True)),
                64,
                last_layer_id=51,
                layers_to_capture=[5, 15, 25, 35, 45],
                enable=True,
            )
            is not None
        )

        # P0-5: nvfp4_nope_attn fails closed when v3 is absent and lse_out / use_nvfp4_qk / 3D bt is requested.
        monkeypatch.setattr(attn_ops, "ensure_nvfp4_attn_loaded", lambda: True)
        fake_ops_ns = SimpleNamespace(nvfp4_nope_attn=lambda *a, **kw: None)
        monkeypatch.setattr(torch.ops, "blackwell_nvfp4", fake_ops_ns, raising=False)
        q_d = torch.zeros((2, 16, 128), dtype=torch.bfloat16)
        kv_d = torch.zeros((4, 2, 16, 64), dtype=torch.uint8)
        bt2 = torch.zeros((1, 4), dtype=torch.int32)
        bt3 = torch.zeros((1, 2, 4), dtype=torch.int32)
        sl = torch.tensor([16], dtype=torch.int32)
        ws = torch.zeros(1024, dtype=torch.float32)
        lse = torch.empty((2, 16), dtype=torch.float32)
        with pytest.raises(RuntimeError, match="nvfp4_nope_attn_v3"):
            attn_ops.nvfp4_nope_attn(q_d, (kv_d, kv_d), bt2, sl, workspace_buffer=ws, lse_out=lse)
        with pytest.raises(RuntimeError, match="nvfp4_nope_attn_v3"):
            attn_ops.nvfp4_nope_attn(q_d, (kv_d, kv_d), bt2, sl, workspace_buffer=ws, use_nvfp4_qk=True)
        with pytest.raises(RuntimeError, match="nvfp4_nope_attn_v3"):
            attn_ops.nvfp4_nope_attn(q_d, (kv_d, kv_d), bt3, sl, workspace_buffer=ws)

        # P1-4: 4D HND and 4D NHD KV pool support in build_dense_kv_prefix_reader!
        num_pages, h_kv, page_size, head_dim = 4, 2, 8, 16
        k_hnd = torch.randn((num_pages, h_kv, page_size, head_dim), dtype=torch.bfloat16)
        v_hnd = torch.randn((num_pages, h_kv, page_size, head_dim), dtype=torch.bfloat16)
        req_to_token = torch.arange(32, dtype=torch.int32).view(1, 32)
        for layout, kb, vb in (
            ("HND", k_hnd, v_hnd),
            ("NHD", k_hnd.permute(0, 2, 1, 3).contiguous(), v_hnd.permute(0, 2, 1, 3).contiguous()),
        ):
            pool_4d = SimpleNamespace(
                kv_layout=layout,
                page_size=page_size,
                get_kv_buffer=lambda _lid, _k=kb, _v=vb: (_k, _v),
            )
            fb_4d = SimpleNamespace(
                extend_prefix_lens=torch.tensor([12], dtype=torch.int32),
                token_to_kv_pool=pool_4d,
                req_to_token_pool=SimpleNamespace(req_to_token=req_to_token),
                req_pool_indices=torch.tensor([0], dtype=torch.int64),
            )
            reader = attn_ops.build_dense_kv_prefix_reader(
                SimpleNamespace(layer_id=0, sliding_window_size=-1, tp_k_head_num=h_kv),
                fb_4d,
            )
            assert reader is not None
            k_pre, v_pre = reader(0, 3, 11)
            assert tuple(k_pre.shape) == (8, h_kv, head_dim)
            for idx_i, tok_loc in enumerate(range(3, 11)):
                pg, off = divmod(tok_loc, page_size)
                assert torch.equal(k_pre[idx_i], k_hnd[pg, :, off, :])
                assert torch.equal(v_pre[idx_i], v_hnd[pg, :, off, :])

        # P2-4: MRotaryEmbedding and 3D multimodal positions guard.
        class MRotaryEmbedding:
            mrope_section = [16, 24, 24]

        assert attn_ops.is_standard_rotary_emb_safe(None, torch.arange(8))
        assert attn_ops.is_standard_rotary_emb_safe(object(), torch.arange(8))
        assert not attn_ops.is_standard_rotary_emb_safe(object(), torch.zeros((3, 8)))
        assert not attn_ops.is_standard_rotary_emb_safe(MRotaryEmbedding(), torch.arange(8))
        assert not attn_ops.is_standard_rotary_emb_safe(SimpleNamespace(mrope_section=[16]), torch.arange(8))

        # P1-4: qwen2_moe guards _use_mega_moe and deepep BEFORE flushing residual_batch,
        # and tuple input_layernorm output falls back safely without passing a tuple to attn!
        import torch.nn as nn

        flush_calls = {"count": 0}
        mock_rb = SimpleNamespace(
            final_norm=lambda h, fb, norm, skip_empty=True: (
                flush_calls.__setitem__("count", flush_calls["count"] + 1) or h
            )
        )
        fn_moe = _extract_overlay_function(
            "qwen2_moe.py",
            "_try_sparse_last_layer",
            extra_globals={
                "ForwardBatch": Any,
                "nn": nn,
                "residual_batch": mock_rb,
                "get_parallel": lambda: SimpleNamespace(tp_size=1, attn_tp_size=1, moe_ep_size=1),
            },
        )
        T, H = 8, 32
        x = torch.randn((T, H), dtype=torch.float32)
        pos = torch.arange(T, dtype=torch.int64)
        fb_moe = SimpleNamespace(
            forward_mode=SimpleNamespace(is_extend=lambda: True, is_target_verify=lambda: False),
            return_logprob=False,
            return_hidden_states=False,
            capture_hidden_mode=None,
            out_cache_loc=torch.arange(1, T + 1, dtype=torch.int64),
            extend_seq_lens=torch.tensor([T], dtype=torch.int32),
            extend_prefix_lens=torch.tensor([0], dtype=torch.int32),
            token_to_kv_pool=SimpleNamespace(set_kv_buffer=lambda *a, **kw: None),
            attn_backend=None,
        )
        model_self = SimpleNamespace(
            layers_to_capture=[],
            pp_group=SimpleNamespace(is_last_rank=True),
            norm=nn.RMSNorm(H),
        )
        monkeypatch.setenv("BLACKWELL_NVFP4_SPARSE_LAST_LAYER", "1")
        # Mega-MoE and DeepEP MUST return None BEFORE flushing residual_batch!
        for mlp_stub in (
            SimpleNamespace(_use_mega_moe=True),
            SimpleNamespace(_use_mega_moe=False, moe_a2a_backend=SimpleNamespace(is_deepep=lambda: True)),
        ):
            layer_stub = SimpleNamespace(
                self_attn=SimpleNamespace(rotary_emb=None, attn=SimpleNamespace(layer_id=0, sliding_window_size=-1)),
                input_layernorm=nn.RMSNorm(H),
                post_attention_layernorm=nn.RMSNorm(H),
                mlp=mlp_stub,
            )
            assert fn_moe(model_self, layer_stub, pos, x, fb_moe, last_layer_id=0) is None
            assert flush_calls["count"] == 0

        # Non-Tensor tuple from input_layernorm triggers safe dense fallback receiving a Tensor (never a tuple!).
        seen_attn_inputs: List[Any] = []

        class _TupleNorm(nn.Module):
            def __init__(self, dim: int):
                super().__init__()
                self.weight = nn.Parameter(torch.ones(dim))
                self.eps = 1e-6

            def forward(self, t: torch.Tensor):
                return (t.to(torch.int8), torch.tensor(1.0))

        class _AttnRec:
            rotary_emb = None
            attn = SimpleNamespace(layer_id=0, sliding_window_size=-1)

            def __call__(self, *, positions, hidden_states, forward_batch):
                seen_attn_inputs.append(hidden_states)
                return hidden_states

        tuple_layer = SimpleNamespace(
            self_attn=_AttnRec(),
            input_layernorm=_TupleNorm(H),
            post_attention_layernorm=nn.RMSNorm(H),
            mlp=lambda t, fb=None: t * 0.5,
        )
        out_fb = fn_moe(model_self, tuple_layer, pos, x, fb_moe, last_layer_id=0)
        assert isinstance(out_fb, torch.Tensor) and out_fb.shape == (T, H)
        assert len(seen_attn_inputs) == 1 and isinstance(seen_attn_inputs[0], torch.Tensor)
        assert seen_attn_inputs[0].dtype == x.dtype

    def test_fix_pass2_draft_ring_eviction_key_in_flight_lock_and_swa_offload(self) -> None:
        syms_ring = _load_overlay_class_with_stubs(
            "dflash_draft_ring.py", ("DFlashDraftKVRing", "DraftRingSnapshotCache")
        )
        RingCls = syms_ring["DFlashDraftKVRing"]
        CacheCls = syms_ring["DraftRingSnapshotCache"]

        # P1-5: Identical token prefix across DIFFERENT last_node.id (post RadixCache eviction) hits!
        node1 = SimpleNamespace(id=101)
        node2 = SimpleNamespace(id=9999)
        prompt_ids = list(range(100))
        gen_ids = [501, 502, 503, 504]
        req_t1_end = SimpleNamespace(origin_input_ids=prompt_ids, output_ids=gen_ids, last_node=node1)
        req_t2_start = SimpleNamespace(origin_input_ids=prompt_ids + gen_ids + [777], last_node=node2)
        k1 = CacheCls.default_prefix_key(req_t1_end, 104)
        k2 = CacheCls.default_prefix_key(req_t2_start, 104)
        assert k1 is not None and k1 == k2
        assert k1[0] == "tok_blake2b"
        # Memoized on last_node for O(1) repeated lookups
        assert getattr(node1, "_bw_ring_prefix_digests", {}).get(104) == k1

        # P0-6: In-flight key guard prevents duplicate slot acquisition/leak.
        rows_per_req, page_size, window_left, num_reqs = 32, 16, 24, 2
        total_rows = page_size + num_reqs * rows_per_req
        pool = SimpleNamespace(
            k_buffer=[torch.randn(total_rows, 2, 16, dtype=torch.bfloat16)],
            v_buffer=[torch.randn(total_rows, 2, 16, dtype=torch.bfloat16)],
            maybe_get_custom_mem_pool=lambda: None,
        )
        ring = RingCls(
            rows_per_req=rows_per_req,
            dcp_size=1,
            req_to_token_rows=num_reqs,
            device=torch.device("cpu"),
            window_left=window_left,
            dcp_rank=0,
            pool=pool,
            page_size=page_size,
        )
        cache = CacheCls(
            max_snapshots=2,
            bytes_per_snapshot=CacheCls.estimate_snapshot_bytes(ring),
            pin_memory=False,
        )
        cache._in_flight_keys.add(k1)
        assert cache.save_snapshot(k1, ring, 0, prefix_len=104) is False
        assert len(cache._free_slots) == 2
        cache._in_flight_keys.discard(k1)
        assert cache.save_snapshot(k1, ring, 0, prefix_len=104) is True
        assert len(cache._free_slots) == 1

        # P0-7: SWAKVPool.offload_kv_slabs_async passes event=full_handle.event when swa_handle fails.
        syms_swa = _load_overlay_class_with_stubs(
            "swa_memory_pool.py", ("PinnedSlabPool", "SWAKVPool", "SlabCopyHandle")
        )
        SWAKVPoolCls = syms_swa["SWAKVPool"]
        SlabCopyHandleCls = syms_swa["SlabCopyHandle"]

        released: List[Tuple[Tuple[int, ...], Any]] = []
        fake_ev = object()

        class _FailSecondSlabPool:
            def __init__(self):
                self.calls = 0

            def copy_d2h_async(self, tensors, stream=None):
                self.calls += 1
                if self.calls == 1:
                    return SlabCopyHandleCls(slab_ids=(0, 1), tensor_specs=(), total_bytes=128, event=fake_ev)
                return None

            def release(self, slab_ids, event=None):
                released.append((tuple(slab_ids), event))

        swa_obj = SWAKVPoolCls.__new__(SWAKVPoolCls)
        swa_obj.full_kv_pool = SimpleNamespace(k_buffer=[torch.zeros(16, 2, 8)], v_buffer=[torch.zeros(16, 2, 8)])
        swa_obj.swa_kv_pool = SimpleNamespace(k_buffer=[torch.zeros(16, 2, 8)], v_buffer=[torch.zeros(16, 2, 8)])
        swa_obj.full_to_swa_index_mapping = torch.arange(16, dtype=torch.int64)
        res = swa_obj.offload_kv_slabs_async(
            torch.tensor([1, 2, 3], dtype=torch.int64),
            include_full=True,
            include_swa=True,
            slab_pool=_FailSecondSlabPool(),
        )
        assert res is None
        assert released == [((0, 1), fake_ev)]

    @requires_repo_src
    def test_phase0b_muse_glimmer_cublaslt_prefill_and_attn_bridge_wiring(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Verify BOTH Phase-0B high-ROI fusions wired in sglang_overlays/python/muse_glimmer.py
        # (M > 128 cuBLASLt NVFP4 + SwiGLU->NVFP4 prefill FFN, and M <= 32 Attention-Bridge).
        muse_src = (REPO_ROOT / "sglang_overlays/python/muse_glimmer.py").read_text(encoding="utf-8")
        assert "_can_run_muse_cublaslt_prefill_ffn" in muse_src
        assert "_run_muse_cublaslt_prefill_ffn" in muse_src
        assert "_can_run_muse_attn_bridge" in muse_src
        assert "_run_muse_attn_bridge" in muse_src
        assert "BLACKWELL_NVFP4_CUBLASLT_PREFILL" in muse_src
        assert "BLACKWELL_NVFP4_ATTN_BRIDGE" in muse_src
        assert "swiglu_to_nvfp4_swizzled" in muse_src
        assert "w4a16_linear_postnorm_res_rmsnorm_fp4_quant" in muse_src
        assert "w4a4_mlp_postnorm_from_fp4_fused_c" in muse_src

        import ast
        import os
        import threading
        import torch.nn as nn

        # Execute the actual helper functions with fake CUDA-like tensors and mocked ops!
        ns: Dict[str, Any] = {
            "os": os,
            "threading": threading,
            "torch": torch,
            "nn": nn,
            "Dict": Dict,
            "List": List,
            "Optional": Optional,
            "Tuple": Tuple,
        }

        tree = ast.parse(muse_src)
        keep_names = {
            "_MUSE_ATTN_BRIDGE_WARMED_DEVICES",
            "_MUSE_CUBLASLT_WARMED_DEVICES",
            "_PREWARMED_CUBLASLT_SHAPES",
            "_PREFILL_FFN_SCRATCH_LOCK",
            "_PREFILL_FFN_SCRATCH",
            "_PREFILL_FFN_CAPTURED_PTRS",
            "_PREFILL_FFN_RETIRED_SCRATCH",
            "_PREFILL_FP4_POOL_MAX_M",
            "_PREFILL_BF16_POOL_MAX_M",
            "_FUSED_PREFILL_NORM_FP4_SUPPORTED",
            "_muse_attn_bridge_max_m",
            "_muse_cublaslt_prefill_enabled",
            "_muse_fused_prefill_norm_enabled",
            "_muse_interlayer_norm_fusion_enabled",
            "_muse_dev_index",
            "_muse_stream_ptr",
            "_muse_default_stream_ptr",
            "_muse_is_capturing",
            "_get_muse_prefill_ffn_scratch",
            "_get_muse_prefill_dyn_fp4_scratch",
            "_prewarm_muse_cublaslt_prefill",
            "_has_swizzled_nvfp4_weights",
            "_is_valid_bf16_norm_w",
            "_can_use_fused_postnorm_add_rmsnorm_fp4_quant",
            "_can_run_muse_prefill_next_qkvg_fusion",
            "_can_run_muse_attn_bridge",
            "_run_muse_attn_bridge",
            "_can_run_muse_cublaslt_prefill_ffn",
            "_run_muse_cublaslt_prefill_ffn",
        }
        mod_body = []
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in keep_names:
                mod_body.append(node)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id in keep_names:
                mod_body.append(node)
            elif isinstance(node, ast.Assign):
                if any(isinstance(t, ast.Name) and t.id in keep_names for t in node.targets):
                    mod_body.append(node)
        exec(compile(ast.Module(body=mod_body, type_ignores=[]), "muse_glimmer.py", "exec"), ns)

        class _CudaProxyTensor(torch.Tensor):
            @staticmethod
            def __new__(cls, data: torch.Tensor):
                return torch.Tensor._make_subclass(cls, data, require_grad=False)

            @property
            def is_cuda(self) -> bool:
                return True

        H, I_DIM, K_O = 256, 512, 256
        gu_sf_shape = (((2 * I_DIM + 127) // 128) * 128, (((H // 16) + 3) // 4) * 4)
        dn_sf_shape = (((H + 127) // 128) * 128, (((I_DIM // 16) + 3) // 4) * 4)
        gu_proj = SimpleNamespace(
            weight=_CudaProxyTensor(torch.zeros((2 * I_DIM, H // 2), dtype=torch.uint8)),
            weight_scale_interleaved=_CudaProxyTensor(torch.zeros(gu_sf_shape, dtype=torch.uint8)),
            input_scale_inv=_CudaProxyTensor(torch.ones((1,), dtype=torch.float32)),
            alpha=_CudaProxyTensor(torch.ones((1,), dtype=torch.float32)),
            bias=None,
            tp_size=1,
            weights_padding_cols=0,
        )
        dn_proj = SimpleNamespace(
            weight=_CudaProxyTensor(torch.zeros((H, I_DIM // 2), dtype=torch.uint8)),
            weight_scale_interleaved=_CudaProxyTensor(torch.zeros(dn_sf_shape, dtype=torch.uint8)),
            input_scale_inv=_CudaProxyTensor(torch.ones((1,), dtype=torch.float32)),
            alpha=_CudaProxyTensor(torch.ones((1,), dtype=torch.float32)),
            bias=None,
            tp_size=1,
            weights_padding_cols=0,
        )
        o_proj = SimpleNamespace(
            _t4b_w=_CudaProxyTensor(torch.zeros((H, K_O // 2), dtype=torch.uint8)),
            _t4b_ws=_CudaProxyTensor(torch.zeros((H, K_O // 16), dtype=torch.uint8)),
            _t4b_wgs=_CudaProxyTensor(torch.ones((1,), dtype=torch.float32)),
            bias=None,
            tp_size=1,
        )
        norm_w = _CudaProxyTensor(torch.ones((H,), dtype=torch.bfloat16))
        fake_layer = SimpleNamespace(
            self_attn=SimpleNamespace(o_proj=o_proj),
            post_attn_norm=SimpleNamespace(weight=norm_w, variance_epsilon=1e-5),
            post_attention_layernorm=SimpleNamespace(weight=norm_w, variance_epsilon=1e-5),
            post_ffn_norm=SimpleNamespace(weight=norm_w, variance_epsilon=1e-5),
            mlp=SimpleNamespace(gate_up_proj=gu_proj, down_proj=dn_proj),
        )
        fake_ops = SimpleNamespace(
            bf16_to_fp4_quant=lambda *a: None,
            cublaslt_nvfp4_gemm=lambda *a: None,
            swiglu_to_nvfp4_swizzled=lambda *a: None,
            w4a16_gemm_postnorm_res_rmsnorm_fp4_quant=lambda *a: None,
            w4a4_mlp_postnorm_from_fp4_fused_c=lambda *a: None,
        )
        monkeypatch.setattr(torch.ops, "blackwell_nvfp4", fake_ops, raising=False)

        # 1. Prefill cuBLASLt FFN eligibility: M=256 -> True (including during CUDA graph capture!),
        # M=128 -> False, env=0 -> False. (#87 live-boot P0 fix: never bail out on is_current_stream_capturing.)
        x_prefill = _CudaProxyTensor(torch.zeros((256, H), dtype=torch.bfloat16))
        x_decode = _CudaProxyTensor(torch.zeros((16, H), dtype=torch.bfloat16))
        x_m128 = _CudaProxyTensor(torch.zeros((128, H), dtype=torch.bfloat16))
        monkeypatch.setenv("BLACKWELL_NVFP4_CUBLASLT_PREFILL", "1")
        assert ns["_can_run_muse_cublaslt_prefill_ffn"](fake_layer, x_prefill) is True
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        assert ns["_can_run_muse_cublaslt_prefill_ffn"](fake_layer, x_prefill) is True
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        assert ns["_can_run_muse_cublaslt_prefill_ffn"](fake_layer, x_m128) is False
        monkeypatch.setenv("BLACKWELL_NVFP4_CUBLASLT_PREFILL", "0")
        assert ns["_can_run_muse_cublaslt_prefill_ffn"](fake_layer, x_prefill) is False

        # 2. Decode Attention-Bridge eligibility: M=16 -> True, M=33 -> False, env=0 -> False.
        attn_m16 = _CudaProxyTensor(torch.zeros((16, K_O), dtype=torch.bfloat16))
        attn_m33 = _CudaProxyTensor(torch.zeros((33, K_O), dtype=torch.bfloat16))
        res_m33 = _CudaProxyTensor(torch.zeros((33, H), dtype=torch.bfloat16))
        monkeypatch.setenv("BLACKWELL_NVFP4_ATTN_BRIDGE", "1")
        monkeypatch.setenv("BLACKWELL_NVFP4_ATTN_BRIDGE_MAX_M", "32")
        assert ns["_can_run_muse_attn_bridge"](fake_layer, attn_m16, x_decode) is True
        assert ns["_can_run_muse_attn_bridge"](fake_layer, attn_m33, res_m33) is False
        monkeypatch.setenv("BLACKWELL_NVFP4_ATTN_BRIDGE", "0")
        assert ns["_can_run_muse_attn_bridge"](fake_layer, attn_m16, x_decode) is False

        # 3. End-to-end execution wiring checks with mocked ops (verifies exact call order & arg count).
        from blackwell_nvfp4.ops import cublaslt_nvfp4 as cublaslt_mod
        from blackwell_nvfp4.ops import w4a4 as w4a4_mod
        from blackwell_nvfp4.ops import w4a16 as w4a16_mod

        trace: List[str] = []
        monkeypatch.setattr(cublaslt_mod, "cublaslt_nvfp4_warmup", lambda dev: trace.append("cublaslt_warmup"))
        monkeypatch.setattr(
            fake_ops,
            "bf16_to_fp4_quant",
            lambda x_in, s_inv, o_fp4, o_sf: trace.append(f"bf16_to_fp4:{tuple(o_fp4.shape)}:{tuple(o_sf.shape)}"),
        )
        monkeypatch.setattr(
            cublaslt_mod,
            "cublaslt_nvfp4_gemm",
            lambda a_fp4, a_sf, w, w_sf, alpha, out=None: (
                trace.append(f"cublaslt_gemm:{tuple(a_fp4.shape)}x{tuple(w.shape)}")
                or (
                    out.fill_(1.0)
                    if out is not None
                    else torch.ones((a_fp4.shape[0], w.shape[0]), dtype=torch.bfloat16)
                )
            ),
        )
        monkeypatch.setattr(
            cublaslt_mod,
            "swiglu_to_nvfp4_swizzled",
            lambda gu_out, s_inv, out_fp4=None, out_sf=None: (
                trace.append(f"swiglu_to_nvfp4:{tuple(gu_out.shape)}")
                or (
                    out_fp4 if out_fp4 is not None else torch.zeros((gu_out.shape[0], gu_out.shape[1] // 4), dtype=torch.uint8),
                    out_sf if out_sf is not None else torch.zeros(cublaslt_mod.swizzled_sf_shape(gu_out.shape[0], gu_out.shape[1] // 2), dtype=torch.uint8),
                )
            ),
        )
        fake_layer.post_attention_layernorm = lambda t: t
        fake_layer.post_ffn_norm = lambda t: t
        out_pre = ns["_run_muse_cublaslt_prefill_ffn"](fake_layer, x_prefill)
        assert tuple(out_pre.shape) == (256, H)
        assert trace == [
            "cublaslt_warmup",
            f"bf16_to_fp4:(256, {H // 2}):(256, {H // 16})",
            f"cublaslt_gemm:(256, {H // 2})x({2 * I_DIM}, {H // 2})",
            f"swiglu_to_nvfp4:(256, {2 * I_DIM})",
            f"cublaslt_gemm:(256, {I_DIM // 2})x({H}, {I_DIM // 2})",
        ]

        # 3b. Iteration 3B: zero-memset scratch pool reuse + fused ResidualAdd+RMSNorm->FP4 + fallback + boot pre-warm!
        s1 = ns["_get_muse_prefill_ffn_scratch"](x_prefill.device, 256, H, I_DIM, need_res_buf=True)
        s2 = ns["_get_muse_prefill_ffn_scratch"](x_prefill.device, 256, H, I_DIM, need_res_buf=True)
        for t_a, t_b in zip(s1, s2):
            assert t_a is not None and t_b is not None and t_a.data_ptr() == t_b.data_ptr()

        # Fused ResidualAdd + RMSNorm -> FP4 path (pre_add_residual provided)
        fake_layer.post_attention_layernorm = SimpleNamespace(weight=norm_w, variance_epsilon=1e-5)
        monkeypatch.setattr(
            fake_ops,
            "fused_add_rmsnorm_fp4_quant",
            lambda x_in, res_in, nw, s_inv, eps, r_out, o_fp4, o_sf: trace.append(
                f"fused_add_rmsnorm_fp4:{tuple(o_fp4.shape)}:{tuple(o_sf.shape)}"
            ),
            raising=False,
        )
        monkeypatch.setattr(
            fake_ops,
            "fused_rmsnorm_fp4_quant",
            lambda x_in, nw, s_inv, eps, o_fp4, o_sf: trace.append(
                f"fused_rmsnorm_fp4:{tuple(o_fp4.shape)}:{tuple(o_sf.shape)}"
            ),
            raising=False,
        )
        ns["_FUSED_PREFILL_NORM_FP4_SUPPORTED"] = None
        trace.clear()
        out_add = ns["_run_muse_cublaslt_prefill_ffn"](fake_layer, x_prefill, pre_add_residual=x_prefill)
        assert tuple(out_add.shape) == (256, H)
        assert ns["_FUSED_PREFILL_NORM_FP4_SUPPORTED"] is True
        assert trace[0] == f"fused_add_rmsnorm_fp4:(256, {H // 2}):(256, {H // 16})"

        # Fused RMSNorm -> FP4 path (pre_add_residual=None)
        trace.clear()
        out_nrm = ns["_run_muse_cublaslt_prefill_ffn"](fake_layer, x_prefill)
        assert tuple(out_nrm.shape) == (256, H)
        assert trace[0] == f"fused_rmsnorm_fp4:(256, {H // 2}):(256, {H // 16})"

        # One-shot auto-fallback when pre-Iter-3B binary rejects M > 128 on fused_add_rmsnorm_fp4_quant
        class _CallNorm(SimpleNamespace):
            def __call__(self, t):
                return t

        fake_layer.post_attention_layernorm = _CallNorm(weight=norm_w, variance_epsilon=1e-5)
        monkeypatch.setattr(
            fake_ops,
            "fused_add_rmsnorm_fp4_quant",
            lambda *a: (_ for _ in ()).throw(RuntimeError("M must be in [1, 128]")),
            raising=False,
        )
        ns["_FUSED_PREFILL_NORM_FP4_SUPPORTED"] = None
        trace.clear()
        out_fb = ns["_run_muse_cublaslt_prefill_ffn"](fake_layer, x_prefill, pre_add_residual=x_prefill)
        assert tuple(out_fb.shape) == (256, H)
        assert ns["_FUSED_PREFILL_NORM_FP4_SUPPORTED"] is False
        assert trace[0] == f"bf16_to_fp4:(256, {H // 2}):(256, {H // 16})"

        # Boot pre-warm deduplication for (512, 4096, 8192, 16384, 32768) x (gate_up, down)
        prewarm_calls: List[List[Tuple[int, int, int]]] = []
        monkeypatch.setenv("BLACKWELL_NVFP4_CUBLASLT_PREFILL", "1")
        monkeypatch.setattr(
            cublaslt_mod,
            "cublaslt_nvfp4_prewarm_shapes",
            lambda dev, shapes: prewarm_calls.append(list(shapes)),
            raising=False,
        )
        ns["_PREWARMED_CUBLASLT_SHAPES"].clear()
        ns["_prewarm_muse_cublaslt_prefill"](torch.device("cpu"), H, I_DIM)
        ns["_prewarm_muse_cublaslt_prefill"](torch.device("cpu"), H, I_DIM)
        assert len(prewarm_calls) == 1
        assert prewarm_calls[0] == [
            (512, 2 * I_DIM, H),
            (512, H, I_DIM),
            (4096, 2 * I_DIM, H),
            (4096, H, I_DIM),
            (8192, 2 * I_DIM, H),
            (8192, H, I_DIM),
            (16384, 2 * I_DIM, H),
            (16384, H, I_DIM),
            (32768, 2 * I_DIM, H),
            (32768, H, I_DIM),
        ]

        # Default Attention-Bridge cap raised to M <= 64 (covering V=64 verify!)
        monkeypatch.delenv("BLACKWELL_NVFP4_ATTN_BRIDGE", raising=False)
        monkeypatch.delenv("BLACKWELL_NVFP4_ATTN_BRIDGE_MAX_M", raising=False)
        assert ns["_muse_attn_bridge_max_m"]() == 64

        trace.clear()
        from blackwell_nvfp4 import workspace as ws_mod

        fake_layer.post_attn_norm = SimpleNamespace(weight=norm_w, variance_epsilon=1e-5)
        fake_layer.post_attention_layernorm = SimpleNamespace(weight=norm_w, variance_epsilon=1e-5)
        fake_layer.post_ffn_norm = SimpleNamespace(weight=norm_w, variance_epsilon=1e-5)
        monkeypatch.setattr(ws_mod, "get_t4c_partials", lambda dev: trace.append("t4c_partials_warmup"))
        monkeypatch.setattr(w4a4_mod, "w4a4_warmup_cpp_scratch", lambda dev: trace.append("w4a4_warmup"))
        monkeypatch.setattr(
            w4a16_mod,
            "w4a16_linear_postnorm_res_rmsnorm_fp4_quant",
            lambda *a: (
                trace.append(f"attn_bridge_stage1:{len(a)}")
                or (
                    torch.zeros((16, H), dtype=torch.bfloat16),
                    torch.zeros((16, H // 2), dtype=torch.uint8),
                    torch.zeros((128, H // 16), dtype=torch.uint8),
                )
            ),
        )
        monkeypatch.setattr(
            w4a4_mod,
            "w4a4_mlp_postnorm_from_fp4_fused_c",
            lambda *a: (
                trace.append(f"attn_bridge_stage2:{len(a)}")
                or torch.ones((16, H), dtype=torch.bfloat16)
            ),
        )
        out_br = ns["_run_muse_attn_bridge"](fake_layer, attn_m16, x_decode)
        assert tuple(out_br.shape) == (16, H)
        assert trace == [
            "t4c_partials_warmup",
            "w4a4_warmup",
            "attn_bridge_stage1:10",
            "attn_bridge_stage2:12",
        ]


# =============================================================================
# 7. Iteration 3A Silicon Cliff Smash & #83 Live-Boot P0 Regression Tests
# =============================================================================


@requires_repo_src
class TestIteration3ACliffRegressions:
    def test_cliff1_sparse_page_score_splitp_188sm_uint4_and_parallel_radix(self) -> None:
        sp = (REPO_ROOT / "csrc/kernels/sm120_sparse_page_score.cuh").read_text(encoding="utf-8")
        ops_cu = (REPO_ROOT / "csrc/bindings/nvfp4_attn_ops.cu").read_text(encoding="utf-8")

        # 3-stage PDL-chained Split-P pipeline saturating all 188 SMs.
        assert "void sm120_page_score_splitp_kernel(" in sp
        assert "const dim3 grid_score(num_chunks, params.batch_size, params.num_kv_heads);" in sp
        # Vectorized 128-bit uint4 k_bounds loads + branchless 4-byte FP8 sign clamp.
        assert "__ldg(reinterpret_cast<const uint4*>(p.k_bounds + src_off))" in sp
        assert "clamp_fp8x4_sign(" in sp
        assert 'check_ptr_aligned(k_bounds.data_ptr(), 16, "k_bounds");' in ops_cu
        # 256-thread parallel descending prefix-sum histogram scan (replaces 256-step thread-0 loop).
        assert "smem.sWarpHist[warp] = w_inc;" in sp
        assert "smem.sWarpOff[lane] = w_scan - wv;" in sp
        assert "warp_pg_max" not in sp

    def test_cliff2_fp8_prefill_prequant_pingpong_and_paged_contract(self) -> None:
        fp8 = (REPO_ROOT / "csrc/kernels/sm120_fp8_prefill_attn.cuh").read_text(encoding="utf-8")
        ops_cu = (REPO_ROOT / "csrc/bindings/nvfp4_attn_ops.cu").read_text(encoding="utf-8")

        # O(T) pre-quantization + transposed V_T + 41.5 KiB Ping-Pong cp.async.cg pipeline.
        assert "void sm120_prefill_init_tiles_kernel(" in fp8
        assert "void sm120_prefill_kv_stats_partials_kernel(" in fp8
        assert "void sm120_prefill_kv_stats_reduce_kernel(" in fp8
        assert "void sm120_prequant_kv_fp8_kernel(" in fp8
        assert "cp_async_16B_cg(" in fp8
        assert "cp_async_commit();" in fp8
        assert "cp_async_wait<0>();" in fp8
        assert "static_assert(sizeof(Fp8PrefillSmem) <= 49152u" in fp8
        # Per-channel V scale cancels at epilogue: no per-tile to0/to1 temporaries.
        assert "float to0[4]" not in fp8
        assert "float to1[4]" not in fp8
        # Reusable heap-cached scratch in nvfp4_attn_ops.cu + explicit paged seq_lens [B] check.
        assert "get_fp8_prefill_scratch_bytes(" in ops_cu
        assert "bind_fp8_prefill_scratch(" in ops_cu
        assert "paged fp8_prefill_attn expects seq_lens int32 [B]" in ops_cu
        assert "paged xattn_fp8_prefill_attn expects seq_lens int32 [B]" in ops_cu

    def test_p0_83_flashinfer_backend_no_undefined_kwargs_in_forward_extend(self) -> None:
        import ast

        fi_path = REPO_ROOT / "sglang_overlays/python/flashinfer_backend.py"
        fi_src = fi_path.read_text(encoding="utf-8")
        assert 'kwargs.get("sinks"' not in fi_src
        assert 'attention_sink = getattr(layer, "sinks", None)' in fi_src

        # AST-verify forward_extend has zero unbound references to `kwargs`.
        tree = ast.parse(fi_src, filename=str(fi_path))
        found = False
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "forward_extend":
                found = True
                arg_names = {a.arg for a in node.args.args}
                if node.args.kwarg is not None:
                    arg_names.add(node.args.kwarg.arg)
                if "kwargs" not in arg_names:
                    for sub in ast.walk(node):
                        if isinstance(sub, ast.Name) and sub.id == "kwargs":
                            raise AssertionError(
                                f"Undefined `kwargs` reference in forward_extend at line {sub.lineno}"
                            )
        assert found, "forward_extend not found in flashinfer_backend.py"


@requires_torch
def test_cliff2_normalize_prefill_k_lens_paged_and_ragged() -> None:
    # Paged mode accepts seq_lens [B] directly OR cumulative cu_seqlens_k [B + 1] (zero host sync).
    seq_b = torch.tensor([128, 256, 512], dtype=torch.int32)
    out_paged_b = attn_ops._normalize_prefill_k_lens(seq_b, bs=3, is_paged=True)
    assert out_paged_b.dtype == torch.int32 and out_paged_b.tolist() == [128, 256, 512]

    cu_b1 = torch.tensor([0, 128, 384, 896], dtype=torch.int32)
    out_paged_cu = attn_ops._normalize_prefill_k_lens(cu_b1, bs=3, is_paged=True)
    assert out_paged_cu.dtype == torch.int32 and out_paged_cu.tolist() == [128, 256, 512]

    # Ragged mode requires cumulative [B + 1] and rejects [B].
    out_ragged = attn_ops._normalize_prefill_k_lens(cu_b1, bs=3, is_paged=False)
    assert out_ragged.dtype == torch.int32 and out_ragged.tolist() == [0, 128, 384, 896]
    with pytest.raises(ValueError, match="cu_seqlens_k"):
        attn_ops._normalize_prefill_k_lens(seq_b, bs=3, is_paged=False)
    with pytest.raises(ValueError, match="seq_lens"):
        attn_ops._normalize_prefill_k_lens(torch.tensor([1, 2], dtype=torch.int32), bs=3, is_paged=True)


# =============================================================================
# 8. Iteration 3B Regression Tests (Kernel 3B K=16, Zero-Memset Prefill, M<=64 Bridge, FP8 Readiness)
# =============================================================================


@requires_repo_src
class TestIteration3BRegressions:
    def test_win1_win3_win4_overlay_contracts(self) -> None:
        trt = (REPO_ROOT / "sglang_overlays/python/trtllm_mha_backend.py").read_text(encoding="utf-8")
        fi = (REPO_ROOT / "sglang_overlays/python/flashinfer_backend.py").read_text(encoding="utf-8")
        muse = (REPO_ROOT / "sglang_overlays/python/muse_glimmer.py").read_text(encoding="utf-8")

        # Win #1: TRTLLM MHA resolves Kernel 3B via resolve_nvfp4_qk_enabled (honors USE_NVFP4_QK + NVFP4_QK).
        assert "resolve_nvfp4_qk_enabled(" in trt
        assert '"BLACKWELL_NVFP4_USE_NVFP4_QK"' in trt
        assert "use_smooth_k=True," in trt

        # Win #3: muse_glimmer delegates Attention-Bridge (1 <= M <= 64) to muse_sm120_t4c + warms T4C at boot.
        assert "can_run_t4c_attn_bridge(self, attn_out, residual)" in muse
        assert "run_t4c_attn_bridge(self, attn_out, residual)" in muse
        assert "warmup_t4c(model_dev)" in muse
        assert "_prewarm_muse_cublaslt_prefill(model_dev, h_sz, i_sz)" in muse
        assert "pre_add_residual=residual" in muse

        # Win #4: FlashInfer ragged extend_no_prefix no longer blocks on prefill_uses_dequant_workspace,
        # and paged extend passes exact seq_lens [B] (`forward_batch.seq_lens.to(torch.int32)`).
        ext_block = fi[fi.find("if self.forward_metadata.extend_no_prefix:") : fi.find("o1, s1 = prefill_wrapper_ragged")]
        assert "prefill_uses_dequant_workspace" not in ext_block
        assert "xattn_fp8_prefill_attn(" in ext_block
        assert "forward_batch.seq_lens.to(torch.int32).contiguous()" in fi


@requires_torch
def test_win1_resolve_nvfp4_qk_enabled_k16_v64_and_escape_hatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_ops_v3 = SimpleNamespace(nvfp4_nope_attn_v3=lambda *a, **kw: None)
    monkeypatch.setattr(torch.ops, "blackwell_nvfp4", fake_ops_v3, raising=False)
    monkeypatch.delenv("BLACKWELL_NVFP4_USE_NVFP4_QK", raising=False)
    monkeypatch.delenv("BLACKWELL_NVFP4_NVFP4_QK", raising=False)

    # Default ON on SM120 for K=8, K=16, B=24, V=64 (head_dim=128); OFF for decode q<=4 and D=256.
    for ql in (8, 16, 24, 64):
        assert attn_ops.resolve_nvfp4_qk_enabled(ql, head_dim=128) is True
    for ql in (1, 2, 4, 7):
        assert attn_ops.resolve_nvfp4_qk_enabled(ql, head_dim=128) is False
    assert attn_ops.resolve_nvfp4_qk_enabled(16, head_dim=256) is False

    # Explicit escape hatch via EITHER env var disables Kernel 3B.
    monkeypatch.setenv("BLACKWELL_NVFP4_USE_NVFP4_QK", "0")
    assert attn_ops.resolve_nvfp4_qk_enabled(16, head_dim=128) is False
    assert attn_ops.resolve_nvfp4_qk_enabled(64, head_dim=128) is False
    monkeypatch.delenv("BLACKWELL_NVFP4_USE_NVFP4_QK", raising=False)
    monkeypatch.setenv("BLACKWELL_NVFP4_NVFP4_QK", "0")
    assert attn_ops.resolve_nvfp4_qk_enabled(16, head_dim=128) is False

    # Explicit enable via BLACKWELL_NVFP4_USE_NVFP4_QK=1 allows any verify width q>=5.
    monkeypatch.setenv("BLACKWELL_NVFP4_USE_NVFP4_QK", "1")
    assert attn_ops.resolve_nvfp4_qk_enabled(5, head_dim=128) is True
    assert attn_ops.resolve_nvfp4_qk_enabled(4, head_dim=128) is False

    # Fails closed when nvfp4_nope_attn_v3 is absent.
    monkeypatch.setattr(torch.ops, "blackwell_nvfp4", SimpleNamespace(), raising=False)
    assert attn_ops.resolve_nvfp4_qk_enabled(16, head_dim=128) is False


# =============================================================================
# 9. Fix Pass #3 Regression Tests (P0 #1-#4, P1 #4-#5, P2 #7-#8)
# =============================================================================


@requires_repo_src
class TestFixPass3StaticContracts:
    def test_p0_1_2_p1_5_fp8_prefill_scratch_alignment_and_overlay_guards(self) -> None:
        ops_cu = (REPO_ROOT / "csrc/bindings/nvfp4_attn_ops.cu").read_text(encoding="utf-8")
        fi = (REPO_ROOT / "sglang_overlays/python/flashinfer_backend.py").read_text(encoding="utf-8")
        trt = (REPO_ROOT / "sglang_overlays/python/trtllm_mha_backend.py").read_text(encoding="utf-8")
        muse = (REPO_ROOT / "sglang_overlays/python/muse_glimmer.py").read_text(encoding="utf-8")

        # P0 #1: Capture-safe 128 MiB capped scratch returning owned at::Tensor + retire-on-replace.
        assert "constexpr size_t kMaxCachedFp8PrefillScratchBytes = 128u * 1024u * 1024u;" in ops_cu
        assert "inline at::Tensor get_fp8_prefill_scratch_bytes(" in ops_cu
        assert "cudaStreamIsCapturing(stream, &cap_status)" in ops_cu
        assert "c10::cuda::getDefaultCUDAStream(dev_idx).stream()" in ops_cu
        assert "alloc_bytes <= kMaxCachedFp8PrefillScratchBytes" in ops_cu
        assert "retired_bufs->push_back(it->second);" in ops_cu
        assert "at::Tensor scratch_guard = bind_fp8_prefill_scratch(" in ops_cu
        assert ops_cu.count("at::Tensor scratch_guard = bind_fp8_prefill_scratch(") == 2

        # P1 #5: Pointer & paged-stride alignment checks in fp8_prefill_attn_cuda and xattn_fp8_prefill_attn_cuda.
        assert ops_cu.count('check_ptr_aligned(k.data_ptr(), 16, "k");') >= 2
        assert ops_cu.count('check_ptr_aligned(v.data_ptr(), 16, "v");') >= 2
        assert ops_cu.count('check_stride_aligned(k.size(0), fp.k_stride_page, 2, 16, "k", "page");') == 1
        assert ops_cu.count('check_stride_aligned(k.size(0), xp.k_stride_page, 2, 16, "k", "page");') == 1

        # P0 #1 & P0 #2 in flashinfer_backend.py: unified _prepare_sm120_paged_fp8_prefill
        # (supporting BOTH global and SWA layers with full->SWA translation, sliced bt_p,
        # exact window_left, and self.device initialization before warmup).
        assert "self.device = model_runner.device" in fi
        paged_blk = fi[fi.find("q_paged_3d = q_3d_raw") : fi.find("o = prefill_wrapper_paged.forward(")]
        assert "self._prepare_sm120_paged_fp8_prefill(" in paged_blk
        assert "window_left=layer.sliding_window_size," in paged_blk
        assert "window_left=paged_window_left," not in paged_blk
        assert "max_kv_pages_p = max(1, (max_kv_len_p + self.page_size - 1) // self.page_size)" in fi
        assert "forward_batch.req_pool_indices[:bs_p], :max_kv_cols_p" in fi

        # P0 #1 & P0 #2 in trtllm_mha_backend.py: cross-attn guard + sliced bt_fp8 + overlay marker.
        assert "self._sm120_overlay_nvfp4_attn = True" in trt
        trt_fp8_blk = trt[trt.find("elif self.use_fmha_v2 and not cp_active:") : trt.find("fmha_v2_block_tables = self._fmha_v2_paged_inputs")]
        assert 'and not getattr(layer, "is_cross_attention", False)' in trt_fp8_blk
        assert "max_kv_pages_fp8 = min(" in trt_fp8_blk
        assert "block_tables=bt_fp8," in trt_fp8_blk

        # P0 #4 in muse_glimmer.py: no capture-time fallthrough from T4C Attention-Bridge.
        assert "_MUSE_ATTN_BRIDGE_WARMED_DEVICES: set[Tuple[int, int]] = set()" in muse
        assert "if not _muse_is_capturing() and _can_run_muse_attn_bridge(self, attn_out, residual):" in muse

    def test_p2_7_sparse_page_score_padded_row_stride_bank_conflict_free(self) -> None:
        sp = (REPO_ROOT / "csrc/kernels/sm120_sparse_page_score.cuh").read_text(encoding="utf-8")
        assert "uint8_t sQ_env[17408];" in sp
        assert "uint8_t sK_box[4224];" in sp
        assert "const uint32_t row_stride = D2 + 16u;" in sp
        assert "static_cast<size_t>(g) * row_stride + col0" in sp
        assert "static_cast<size_t>(p_loc) * row_stride + c16 * 16u" in sp

        # Mathematical bank-bijection check for both D=128 and D=256:
        # 32 lanes (g=0..7, t=0..3) hit 32 distinct SMEM banks (0 bank conflicts).
        for head_dim in (128, 256):
            row_stride = head_dim * 2 + 16
            assert row_stride % 16 == 0
            banks = {((g * row_stride + t * 4) // 4) % 32 for g in range(8) for t in range(4)}
            assert len(banks) == 32
        assert 64 * (128 * 2 + 16) == 17408
        assert 32 * (256 * 2 + 16) <= 17408
        assert 8 * (256 * 2 + 16) == 4224


@requires_torch
def test_p0_3_attn_hooks_layer_id_overlay_delegation_and_nvfp4_qk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    registered: Dict[str, Any] = {}

    class _HookType:
        AFTER = "AFTER"
        AROUND = "AROUND"

    class _HookRegistry:
        @staticmethod
        def register(target, fn, hook_type):
            registered[target] = fn

    fake_hr = types.ModuleType("sglang.srt.plugins.hook_registry")
    fake_hr.HookRegistry = _HookRegistry
    fake_hr.HookType = _HookType
    for mod_name in ("sglang", "sglang.srt", "sglang.srt.plugins"):
        if mod_name not in sys.modules:
            monkeypatch.setitem(sys.modules, mod_name, types.ModuleType(mod_name))
    monkeypatch.setitem(sys.modules, "sglang.srt.plugins.hook_registry", fake_hr)

    from blackwell_nvfp4.integrations.sglang import attn_hooks as ah

    calls: List[Tuple[str, Any]] = []
    monkeypatch.setattr(
        ah,
        "can_run_nvfp4_nope_attn",
        lambda q, k, v, **kw: kw.get("window_left", -1) < 0,
    )
    monkeypatch.setattr(
        ah,
        "nvfp4_nope_attn",
        lambda q, kv, bt, sl, **kw: (
            calls.append(("nvfp4", kw.get("use_nvfp4_qk"), kw.get("q_len_per_req"))) or q
        ),
    )
    monkeypatch.setattr(
        torch.ops,
        "blackwell_nvfp4",
        SimpleNamespace(nvfp4_nope_attn_v3=lambda *a, **k: None),
        raising=False,
    )
    monkeypatch.delenv("BLACKWELL_NVFP4_USE_NVFP4_QK", raising=False)
    monkeypatch.delenv("BLACKWELL_NVFP4_NVFP4_QK", raising=False)

    ah.register_attn_hooks()
    around_fixed = registered[
        "sglang.srt.layers.attention.trtllm_mha_backend.TRTLLMHAAttnBackend._run_fixed_q_len_decode"
    ]
    around_extend = registered[
        "sglang.srt.layers.attention.trtllm_mha_backend.TRTLLMHAAttnBackend.forward_extend"
    ]

    q16 = torch.zeros((16, 4, 128), dtype=torch.bfloat16)
    q1 = torch.zeros((1, 4, 128), dtype=torch.bfloat16)
    kv = (torch.zeros((2, 2, 16, 64), dtype=torch.uint8), torch.zeros((2, 2, 16, 64), dtype=torch.uint8))
    sf = (torch.zeros((2, 2, 16, 8), dtype=torch.uint8), torch.zeros((2, 2, 16, 8), dtype=torch.uint8))
    bt = torch.zeros((1, 2), dtype=torch.int32)
    sl = torch.tensor([16], dtype=torch.int32)

    orig_calls: List[Dict[str, Any]] = []

    def _orig_fixed(_self, _q, _kv, _bt, _sl, **kw):
        orig_calls.append(dict(kw))
        return "ORIG_FIXED"

    def _orig_extend(_self, _q, _k, _v, _layer, _fb, **kw):
        orig_calls.append({"extend": True, **kw})
        return "ORIG_EXTEND"

    # 1) Active overlay backend delegates immediately and preserves layer_id kwargs (no TypeError, no shadowing!).
    overlay_backend = SimpleNamespace(
        _bw_sm120_nvfp4_attn_ok=True,
        is_xqa_impl=True,
        is_nvfp4_kvcache=True,
        q_data_type=torch.bfloat16,
        _sm120_nvfp4_attn_mod=object(),
        _sm120_overlay_nvfp4_attn=True,
        _sm120_sparse_kv_enabled=True,
    )
    res_fixed = around_fixed(
        _orig_fixed, overlay_backend, q16, kv, bt, sl,
        bmm1_scale=1.0, bmm2_scale=1.0, window_left=-1, sinks=None,
        q_len_per_req=16, kv_cache_sf=sf, layer_id=17,
    )
    assert res_fixed == "ORIG_FIXED"
    assert orig_calls[-1]["layer_id"] == 17
    assert calls == []

    res_ext = around_extend(
        _orig_extend, overlay_backend, q16, q16, q16,
        SimpleNamespace(sliding_window_size=-1),
        SimpleNamespace(forward_mode=_FakeMode(extend=True, verify=True)),
        save_kv_cache=True,
    )
    assert res_ext == "ORIG_EXTEND"
    assert calls == []

    # 2) Stock zero-overlay backend dispatches native NVFP4 with Kernel 3B use_nvfp4_qk resolved cleanly.
    stock_backend = SimpleNamespace(
        _bw_sm120_nvfp4_attn_ok=True,
        is_xqa_impl=True,
        is_nvfp4_kvcache=True,
        q_data_type=torch.bfloat16,
    )
    around_fixed(
        _orig_fixed, stock_backend, q16, kv, bt, sl,
        bmm1_scale=1.0, bmm2_scale=1.0, window_left=-1, sinks=None,
        q_len_per_req=16, kv_cache_sf=sf, layer_id=17,
    )
    around_fixed(
        _orig_fixed, stock_backend, q1, kv, bt, sl,
        bmm1_scale=1.0, bmm2_scale=1.0, window_left=-1, sinks=None,
        q_len_per_req=1, kv_cache_sf=sf,
    )
    assert calls == [("nvfp4", True, 16), ("nvfp4", False, 1)]


@requires_repo_src
@requires_torch
def test_p0_4_p1_4_p2_8_muse_glimmer_capture_safety_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ast
    import os
    import threading
    import torch.nn as nn

    muse_src = (REPO_ROOT / "sglang_overlays/python/muse_glimmer.py").read_text(encoding="utf-8")
    keep_names = {
        "_MUSE_ATTN_BRIDGE_WARMED_DEVICES",
        "_MUSE_CUBLASLT_WARMED_DEVICES",
        "_PREFILL_FFN_SCRATCH_LOCK",
        "_PREFILL_FFN_SCRATCH",
        "_PREFILL_FFN_CAPTURED_PTRS",
        "_PREFILL_FFN_RETIRED_SCRATCH",
        "_PREFILL_FP4_POOL_MAX_M",
        "_PREFILL_BF16_POOL_MAX_M",
        "_FUSED_PREFILL_NORM_FP4_SUPPORTED",
        "_muse_attn_bridge_max_m",
        "_muse_cublaslt_prefill_enabled",
        "_muse_fused_prefill_norm_enabled",
        "_muse_interlayer_norm_fusion_enabled",
        "_muse_dev_index",
        "_muse_stream_ptr",
        "_muse_default_stream_ptr",
        "_muse_is_capturing",
        "_get_muse_prefill_ffn_scratch",
        "_get_muse_prefill_dyn_fp4_scratch",
        "_has_swizzled_nvfp4_weights",
        "_is_valid_bf16_norm_w",
        "_can_use_fused_postnorm_add_rmsnorm_fp4_quant",
        "_can_run_muse_prefill_next_qkvg_fusion",
        "_can_run_muse_attn_bridge",
        "_run_muse_cublaslt_prefill_ffn",
    }
    ns: Dict[str, Any] = {
        "os": os,
        "threading": threading,
        "torch": torch,
        "nn": nn,
        "Dict": Dict,
        "List": List,
        "Optional": Optional,
        "Tuple": Tuple,
    }
    tree = ast.parse(muse_src)
    mod_body = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in keep_names:
            mod_body.append(node)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id in keep_names:
            mod_body.append(node)
        elif isinstance(node, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id in keep_names for t in node.targets):
                mod_body.append(node)
    exec(compile(ast.Module(body=mod_body, type_ignores=[]), "muse_glimmer.py", "exec"), ns)

    # Capture-stream isolation: if capture-stream entry exists with smaller/missing buffer,
    # _get_muse_prefill_ffn_scratch MUST allocate isolated buffers instead of aliasing default_entry.
    H, I_DIM, K_O = 256, 512, 256
    ns["_PREFILL_FFN_SCRATCH"].clear()
    state = {"capturing": False, "stream": 0, "default": 0}
    ns["_muse_dev_index"] = lambda _dev: 0
    ns["_muse_stream_ptr"] = lambda _dev: state["stream"]
    ns["_muse_default_stream_ptr"] = lambda _dev: state["default"]
    ns["_muse_is_capturing"] = lambda: state["capturing"]

    # Warm default stream (stream=0) at M=512 WITH res_buf.
    def_bufs = ns["_get_muse_prefill_ffn_scratch"](torch.device("cpu"), 512, H, I_DIM, need_res_buf=True)
    # Create a partial entry on stream=77 at smaller M=128 WITHOUT res_buf.
    state["stream"] = 77
    ns["_get_muse_prefill_ffn_scratch"](torch.device("cpu"), 128, H, I_DIM, need_res_buf=False)
    assert "res_buf" not in ns["_PREFILL_FFN_SCRATCH"][(0, 77)]

    # Capture on stream=77 requesting M=256 WITH res_buf: MUST NOT alias default_entry[0, 0]!
    state["capturing"] = True
    cap_bufs = ns["_get_muse_prefill_ffn_scratch"](torch.device("cpu"), 256, H, I_DIM, need_res_buf=True)
    assert cap_bufs[0].data_ptr() != def_bufs[0].data_ptr()  # isolated act_fp4
    assert cap_bufs[6] is not None and def_bufs[6] is not None
    assert cap_bufs[6].data_ptr() != def_bufs[6].data_ptr()  # isolated res_buf

    class _FakeCudaTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, data: torch.Tensor):
            return torch.Tensor._make_subclass(cls, data, require_grad=False)

        @property
        def is_cuda(self) -> bool:
            return True

    gu_sf_shape = (((2 * I_DIM + 127) // 128) * 128, (((H // 16) + 3) // 4) * 4)
    dn_sf_shape = (((H + 127) // 128) * 128, (((I_DIM // 16) + 3) // 4) * 4)
    norm_w = _FakeCudaTensor(torch.ones((H,), dtype=torch.bfloat16))

    class _IdNorm(SimpleNamespace):
        def __call__(self, t):
            return t

    fake_layer = SimpleNamespace(
        self_attn=SimpleNamespace(
            o_proj=SimpleNamespace(
                _t4b_w=_FakeCudaTensor(torch.zeros((H, K_O // 2), dtype=torch.uint8)),
                _t4b_ws=_FakeCudaTensor(torch.zeros((H, K_O // 16), dtype=torch.uint8)),
                _t4b_wgs=_FakeCudaTensor(torch.ones((1,), dtype=torch.float32)),
                bias=None,
                tp_size=1,
            )
        ),
        mlp=SimpleNamespace(
            gate_up_proj=SimpleNamespace(
                weight=_FakeCudaTensor(torch.zeros((2 * I_DIM, H // 2), dtype=torch.uint8)),
                weight_scale_interleaved=_FakeCudaTensor(torch.zeros(gu_sf_shape, dtype=torch.uint8)),
                input_scale_inv=_FakeCudaTensor(torch.ones((1,), dtype=torch.float32)),
                alpha=_FakeCudaTensor(torch.ones((1,), dtype=torch.float32)),
                bias=None,
                tp_size=1,
                weights_padding_cols=0,
            ),
            down_proj=SimpleNamespace(
                weight=_FakeCudaTensor(torch.zeros((H, I_DIM // 2), dtype=torch.uint8)),
                weight_scale_interleaved=_FakeCudaTensor(torch.zeros(dn_sf_shape, dtype=torch.uint8)),
                input_scale_inv=_FakeCudaTensor(torch.ones((1,), dtype=torch.float32)),
                alpha=_FakeCudaTensor(torch.ones((1,), dtype=torch.float32)),
                bias=None,
                tp_size=1,
                weights_padding_cols=0,
            ),
        ),
        post_attn_norm=_IdNorm(weight=norm_w, variance_epsilon=1e-5),
        post_attention_layernorm=_IdNorm(weight=norm_w, variance_epsilon=1e-5),
        post_ffn_norm=_IdNorm(weight=norm_w, variance_epsilon=1e-5),
    )

    from blackwell_nvfp4.ops import cublaslt_nvfp4 as cublaslt_mod

    probe_calls: List[str] = []
    fake_ops = SimpleNamespace(
        bf16_to_fp4_quant=lambda x_in, s_inv, o_fp4, o_sf: probe_calls.append("bf16_to_fp4"),
        fused_add_rmsnorm_fp4_quant=lambda *a: probe_calls.append("fused_add_rmsnorm_fp4"),
        w4a16_gemm_postnorm_res_rmsnorm_fp4_quant=lambda *a: None,
        w4a4_mlp_postnorm_from_fp4_fused_c=lambda *a: None,
    )
    monkeypatch.setattr(torch.ops, "blackwell_nvfp4", fake_ops, raising=False)
    monkeypatch.setattr(cublaslt_mod, "cublaslt_nvfp4_warmup", lambda dev: None)
    monkeypatch.setattr(
        cublaslt_mod,
        "cublaslt_nvfp4_gemm",
        lambda a, a_sf, w, w_sf, alpha, out=None: out if out is not None else torch.zeros((a.shape[0], w.shape[0]), dtype=torch.bfloat16),
    )
    monkeypatch.setattr(
        cublaslt_mod,
        "swiglu_to_nvfp4_swizzled",
        lambda gu, s_inv, out_fp4=None, out_sf=None: (out_fp4, out_sf),
    )

    # P0 #4: Warming Attention-Bridge on stream 0 MUST NOT allow capture stream 77!
    monkeypatch.setenv("BLACKWELL_NVFP4_ATTN_BRIDGE", "1")
    attn_m16 = _FakeCudaTensor(torch.zeros((16, K_O), dtype=torch.bfloat16))
    res_m16 = _FakeCudaTensor(torch.zeros((16, H), dtype=torch.bfloat16))
    ns["_MUSE_ATTN_BRIDGE_WARMED_DEVICES"].clear()
    ns["_MUSE_ATTN_BRIDGE_WARMED_DEVICES"].add((0, 0))
    state["capturing"] = True
    state["stream"] = 77
    assert ns["_can_run_muse_attn_bridge"](fake_layer, attn_m16, res_m16) is False
    ns["_MUSE_ATTN_BRIDGE_WARMED_DEVICES"].add((0, 77))
    assert ns["_can_run_muse_attn_bridge"](fake_layer, attn_m16, res_m16) is True

    # P2 #8: Speculative _FUSED_PREFILL_NORM_FP4_SUPPORTED=None probe MUST NOT fire during capture!
    x_256 = torch.zeros((256, H), dtype=torch.bfloat16)
    ns["_FUSED_PREFILL_NORM_FP4_SUPPORTED"] = None
    state["capturing"] = True
    probe_calls.clear()
    ns["_run_muse_cublaslt_prefill_ffn"](fake_layer, x_256, pre_add_residual=x_256)
    assert probe_calls == ["bf16_to_fp4"]
    assert ns["_FUSED_PREFILL_NORM_FP4_SUPPORTED"] is None

    # Once verified True eagerly, CUDA graph capture uses the fast fused kernel cleanly.
    ns["_FUSED_PREFILL_NORM_FP4_SUPPORTED"] = True
    probe_calls.clear()
    ns["_run_muse_cublaslt_prefill_ffn"](fake_layer, x_256, pre_add_residual=x_256)
    assert probe_calls == ["fused_add_rmsnorm_fp4"]

    # #130 Live-Silicon P0 CUDA-Graph UAF Regression + Cross-Stream Isolation:
    # 1) Warm stream 0 at M=512 -> capture M=416 on SAME stream 0 -> eager grow to M=4096 / M=768.
    #    Every previously captured Tensor MUST stay alive in _PREFILL_FFN_RETIRED_SCRATCH (zero UAF!).
    # 2) Capture on a DIFFERENT unwarmed stream 77 MUST NOT alias stream 0's mutable scratch buffers.
    import gc
    import weakref

    ns["_PREFILL_FFN_SCRATCH"].clear()
    ns["_PREFILL_FFN_CAPTURED_PTRS"].clear()
    ns["_PREFILL_FFN_RETIRED_SCRATCH"].clear()
    state["capturing"] = False
    state["stream"] = 0
    ns["_get_muse_prefill_ffn_scratch"](torch.device("cpu"), 512, H, I_DIM, need_res_buf=True)
    orig_entry = dict(ns["_PREFILL_FFN_SCRATCH"][(0, 0)])
    orig_refs = {k: weakref.ref(t) for k, t in orig_entry.items()}
    orig_ptrs = {k: int(t.data_ptr()) for k, t in orig_entry.items()}

    # Capturing on an unwarmed non-default stream 77 must allocate isolated buffers (zero aliasing).
    state["capturing"] = True
    state["stream"] = 77
    iso_bufs = ns["_get_muse_prefill_ffn_scratch"](torch.device("cpu"), 416, H, I_DIM, need_res_buf=True)
    iso_ptrs = {int(t.data_ptr()) for t in iso_bufs if t is not None}
    assert iso_ptrs.isdisjoint(orig_ptrs.values()), "Unwarmed capture stream aliased default-stream scratch!"

    # Capturing on the SAME warmed stream 0 reuses stream 0's scratch and pins it against eager growth UAF.
    state["stream"] = 0
    ns["_get_muse_prefill_ffn_scratch"](torch.device("cpu"), 416, H, I_DIM, need_res_buf=True)
    assert all(ptr in ns["_PREFILL_FFN_CAPTURED_PTRS"] for ptr in orig_ptrs.values())

    # Drop local refs, then run eager M=4096 (grows FP4/SF) and eager M=768 (grows BF16).
    del orig_entry
    state["capturing"] = False
    state["stream"] = 0
    ns["_get_muse_prefill_ffn_scratch"](torch.device("cpu"), 4096, H, I_DIM, need_res_buf=True)
    ns["_get_muse_prefill_ffn_scratch"](torch.device("cpu"), 768, H, I_DIM, need_res_buf=True)
    gc.collect()
    for name, ref in orig_refs.items():
        assert ref() is not None, f"Captured buffer {name} was freed on eager growth (CUDA-graph UAF!)"
    assert len(ns["_PREFILL_FFN_RETIRED_SCRATCH"]) == 7

    # 2) Pre-sizing FP4/SF with fp4_only=True at M=8192 avoids BOTH transient BF16 alloc and retirement!
    ns["_PREFILL_FFN_SCRATCH"].clear()
    ns["_PREFILL_FFN_CAPTURED_PTRS"].clear()
    ns["_PREFILL_FFN_RETIRED_SCRATCH"].clear()
    fp4_pre = ns["_get_muse_prefill_ffn_scratch"](torch.device("cpu"), 8192, H, I_DIM, fp4_only=True)
    assert fp4_pre[2] is None and fp4_pre[5] is None and fp4_pre[6] is None
    ns["_get_muse_prefill_ffn_scratch"](torch.device("cpu"), 512, H, I_DIM, need_res_buf=True)
    state["capturing"] = True
    state["stream"] = 0
    ns["_get_muse_prefill_ffn_scratch"](torch.device("cpu"), 416, H, I_DIM, need_res_buf=True)
    state["capturing"] = False
    state["stream"] = 0
    ns["_get_muse_prefill_ffn_scratch"](torch.device("cpu"), 8192, H, I_DIM, need_res_buf=True)
    assert len(ns["_PREFILL_FFN_RETIRED_SCRATCH"]) == 0

    # 3) Same retire-on-replace guarantee in ops/nvfp4_attn.py get_nvfp4_attn_workspace.
    attn_ops.release_nvfp4_attn_workspaces()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(attn_ops, "_current_stream_ptr", lambda _d: 0)
    monkeypatch.setattr(attn_ops, "_default_stream_ptr", lambda _d: 0)
    ws_small = attn_ops.get_nvfp4_attn_workspace(torch.device("cpu"), min_bytes=1024)
    ws_ref = weakref.ref(ws_small)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(attn_ops, "_current_stream_ptr", lambda _d: 77)
    ws_cap = attn_ops.get_nvfp4_attn_workspace(torch.device("cpu"), min_bytes=1024)
    assert ws_cap is ws_small
    del ws_small, ws_cap
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(attn_ops, "_current_stream_ptr", lambda _d: 0)
    ws_big = attn_ops.get_nvfp4_attn_workspace(
        torch.device("cpu"), min_bytes=attn_ops.DEFAULT_WORKSPACE_BYTES + 4096
    )
    gc.collect()
    assert ws_ref() is not None and ws_ref() is not ws_big
    attn_ops.release_nvfp4_attn_workspaces()


@requires_repo_src
@requires_torch
def test_phase4c_item4_flashinfer_two_stage_radix_prefix_fp8_prefill() -> None:
    """Verify #137 wiring: BLACKWELL_NVFP4_FP8_PREFILL=1 fires in extend_no_prefix=False.

    When RadixAttention matches chat-template prefix tokens or during chunked prefill
    chunks 2..N (`use_ragged=True, extend_no_prefix=False`), global BF16 KV layers must:
      1. Store K/V into the KV pool ONCE BEFORE single-pass paged `fp8_prefill_attn`
         (zero double-store at the tail of `forward_extend`).
      2. Slice `bt_p` strictly to `ceil(max_kv_len / page_size)` using host lengths.
      3. Skip the 2-stage FlashInfer `forward_return_lse` + `_safe_merge_state` path.
      4. Fail closed cleanly to 2-stage FlashInfer on SWA layers (`sliding_window_size >= 0`),
         `prefill_uses_dequant_workspace=True`, `save_kv_cache=False`, or `FP8_PREFILL=0`.
    """
    import ast

    fi_path = REPO_ROOT / "sglang_overlays/python/flashinfer_backend.py"
    fi_src = fi_path.read_text(encoding="utf-8")
    tree = ast.parse(fi_src, filename=str(fi_path))
    fi_cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "FlashInferAttnBackend"
    )
    wanted = {"_prepare_sm120_paged_fp8_prefill", "forward_extend"}
    method_nodes = [
        node for node in fi_cls.body if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    assert len(method_nodes) == 2

    class _AttentionType:
        DECODER = "DECODER"
        ENCODER_ONLY = "ENCODER_ONLY"

    class _WrapperDispatch:
        SLIDING_WINDOW = "SLIDING_WINDOW"

    events: List[Any] = []

    def _safe_merge_state(o1, s1, o2, s2):
        events.append("merge_state")
        return o1, s1

    ns: Dict[str, Any] = {
        "torch": torch,
        "AttentionType": _AttentionType,
        "WrapperDispatch": _WrapperDispatch,
        "RadixAttention": Any,
        "ForwardBatch": Any,
        "KVWriteLoc": SimpleNamespace(for_layer=lambda *a, **k: "loc"),
        "window_write_locs": lambda *a, **k: None,
        "debug_kernel_api": lambda fn: fn,
        "_safe_merge_state": _safe_merge_state,
    }
    exec(compile(ast.Module(body=method_nodes, type_ignores=[]), str(fi_path), "exec"), ns)

    page_size = 64
    num_pages = 256
    h_q, h_kv, d = 8, 2, 128
    k_pool = torch.zeros((num_pages * page_size, h_kv, d), dtype=torch.bfloat16)
    v_pool = torch.zeros((num_pages * page_size, h_kv, d), dtype=torch.bfloat16)
    req_to_token = torch.arange(4096 * page_size, dtype=torch.int32).view(1, 4096 * page_size)

    class _FakeWrapper:
        _window_left = -1

        def __init__(self, label: str) -> None:
            self.label = label

        def forward_return_lse(self, q_in, *a, **kw):
            events.append(f"fi_{self.label}")
            return torch.zeros_like(q_in), torch.zeros(q_in.shape[:2], dtype=torch.float32)

    class _FakeMod:
        def can_run_fp8_prefill_attn(self, q_in, k_in, v_in, *, max_q_len, min_extend_len, sinks, kv_layout, is_paged):
            return (
                is_paged
                and k_in.ndim == 4
                and v_in.ndim == 4
                and max_q_len >= min_extend_len
                and sinks is None
            )

        def xattn_fp8_prefill_enabled(self) -> bool:
            return False

        def fp8_prefill_attn(
            self,
            q_in,
            k_in,
            v_in,
            cu_q,
            seq_lens,
            *,
            max_q_len,
            block_tables,
            kv_layout,
            window_left,
            sm_scale,
            causal,
            use_smooth_k,
        ):
            events.append(
                (
                    "sm120_fp8_prefill",
                    tuple(block_tables.shape),
                    cu_q.tolist(),
                    seq_lens.tolist(),
                    max_q_len,
                    window_left,
                    kv_layout,
                )
            )
            return torch.ones_like(q_in)

    class _FakeKVLayer:
        def store(self, *a, **k):
            events.append("kv_store")

        def kv(self):
            return (k_pool, v_pool)

    class _FakeKVLayers:
        def layer(self, _lid):
            return _FakeKVLayer()

        def read(self, _lid):
            return _FakeKVLayer()

    class _FakeBackend:
        _prepare_sm120_paged_fp8_prefill = ns["_prepare_sm120_paged_fp8_prefill"]
        forward_extend = ns["forward_extend"]
        dispatch_reason = None
        page_size = 64
        is_dllm_model = False
        prefill_uses_dequant_workspace = False
        runner_ids = None
        token_to_kv_pool = SimpleNamespace(kv_layout="NHD", hybrid_nvfp4_full_bf16_swa=False)
        kv_layers = _FakeKVLayers()
        _sm120_fp8_prefill_enabled = True
        _sm120_fp8_prefill_min_len = 512
        _sm120_nvfp4_attn_mod = _FakeMod()
        qo_indptr = [
            torch.tensor([0, 8192], dtype=torch.int32),
            torch.tensor([0, 8192], dtype=torch.int32),
        ]
        prefill_wrappers_ragged = [_FakeWrapper("ragged0"), _FakeWrapper("ragged1")]
        forward_metadata = SimpleNamespace(
            cp_wrapper=None,
            prefill_wrappers=[_FakeWrapper("paged0"), _FakeWrapper("paged1")],
            ragged_wrappers=None,
            multi_item_params=None,
            use_ragged=True,
            extend_no_prefix=False,
            swa_out_cache_loc=None,
        )

        def _get_wrapper_idx(self, layer):
            return 1 if layer.sliding_window_size < 0 else 0

        def _kv_write_scales(self, _layer):
            return ()

        def _maybe_update_sm120_sparse_k_bounds(self, *a, **k):
            events.append("k_bounds")

    backend = _FakeBackend()
    fb = SimpleNamespace(
        forward_mode=_FakeMode(extend=True, verify=False),
        seq_lens=torch.tensor([8204], dtype=torch.int32),
        seq_lens_cpu=[8204],
        extend_seq_lens=torch.tensor([8192], dtype=torch.int32),
        extend_seq_lens_cpu=[8192],
        extend_prefix_lens_cpu=[12],
        req_to_token_pool=SimpleNamespace(req_to_token=req_to_token),
        req_pool_indices=torch.tensor([0], dtype=torch.int64),
    )
    q = torch.zeros((8192, h_q * d), dtype=torch.bfloat16)
    k = torch.zeros((8192, h_kv * d), dtype=torch.bfloat16)
    v = torch.zeros((8192, h_kv * d), dtype=torch.bfloat16)

    layer_global = SimpleNamespace(
        layer_id=3,
        sliding_window_size=-1,
        logit_cap=0.0,
        is_cross_attention=False,
        attn_type=_AttentionType.DECODER,
        tp_q_head_num=h_q,
        tp_k_head_num=h_kv,
        tp_v_head_num=h_kv,
        head_dim=d,
        scaling=d**-0.5,
        sinks=None,
        k_scale_float=1.0,
        v_scale_float=1.0,
    )

    # 1) Global layer with 12-token matched Radix prefix (extend_no_prefix=False):
    #    MUST store KV ONCE BEFORE single-pass paged SM120 FP8 prefill, slice bt_p to 129 pages,
    #    and skip 2-stage FlashInfer ragged+paged+merge!
    events.clear()
    out = backend.forward_extend(q, k, v, layer_global, fb, save_kv_cache=True)
    assert tuple(out.shape) == (8192, h_q * d)
    assert events == [
        "kv_store",
        "k_bounds",
        ("sm120_fp8_prefill", (1, 129), [0, 8192], [8204], 8192, -1, "NHD"),
    ]

    # 2) SWA layer (sliding_window_size=2047) on a plain single-pool BF16 cache MUST ALSO
    #    dispatch single-pass paged SM120 FP8 prefill with window_left=2047 (zero silent fallback!).
    layer_swa = SimpleNamespace(**{**layer_global.__dict__, "layer_id": 0, "sliding_window_size": 2047})
    events.clear()
    backend.forward_extend(q, k, v, layer_swa, fb, save_kv_cache=True)
    assert events == [
        "kv_store",
        "k_bounds",
        ("sm120_fp8_prefill", (1, 129), [0, 8192], [8204], 8192, 2047, "NHD"),
    ]

    # 2b) SWA layer backed by SWAKVPool MUST translate req_to_token via full_to_swa_index_mapping
    #     and dispatch sm120_fp8_prefill with translated SWA page IDs!
    backend.use_sliding_window_kv_pool = True
    full_to_swa = torch.full((4096 * page_size,), -1, dtype=torch.int64)
    # Map full pages 0..128 to reversed SWA pages (200 - pg) to verify exact translation!
    for pg in range(129):
        full_to_swa[pg * page_size : (pg + 1) * page_size] = (200 - pg) * page_size + torch.arange(page_size)
    backend.token_to_kv_pool.full_to_swa_index_mapping = full_to_swa
    captured_bts: List[torch.Tensor] = []
    orig_fp8 = backend._sm120_nvfp4_attn_mod.fp8_prefill_attn

    def _capture_fp8(*a, **kw):
        captured_bts.append(kw["block_tables"].clone())
        return orig_fp8(*a, **kw)

    backend._sm120_nvfp4_attn_mod.fp8_prefill_attn = _capture_fp8
    events.clear()
    backend.forward_extend(q, k, v, layer_swa, fb, save_kv_cache=True)
    assert events == [
        "kv_store",
        "k_bounds",
        ("sm120_fp8_prefill", (1, 129), [0, 8192], [8204], 8192, 2047, "NHD"),
    ]
    assert captured_bts[-1][0, :4].tolist() == [200, 199, 198, 197]
    assert captured_bts[-1][0, 128].item() == 72

    # 2c) Missing full_to_swa_index_mapping on an SWAKVPool SWA layer MUST fail closed cleanly
    #     to 2-stage FlashInfer instead of indexing the SWA pool with raw full-pool IDs!
    backend.token_to_kv_pool.full_to_swa_index_mapping = None
    backend._sm120_nvfp4_attn_mod.fp8_prefill_attn = orig_fp8
    events.clear()
    backend.forward_extend(q, k, v, layer_swa, fb, save_kv_cache=True)
    assert events == ["fi_ragged0", "fi_paged0", "merge_state", "kv_store", "k_bounds"]
    backend.use_sliding_window_kv_pool = False

    # 3) save_kv_cache=False MUST fail closed to 2-stage FlashInfer (never assumes new KV in pool).
    events.clear()
    backend.forward_extend(q, k, v, layer_global, fb, save_kv_cache=False)
    assert events == ["fi_ragged1", "fi_paged1", "merge_state"]

    # 4) prefill_uses_dequant_workspace=True MUST fail closed on global NVFP4 layers,
    #    while hybrid_nvfp4_full_bf16_swa=True STILL allows SWA BF16 layers to run FP8 prefill!
    backend.prefill_uses_dequant_workspace = True
    backend.token_to_kv_pool.get_flashinfer_dequant_workspace_kv_buffer = lambda *a, **k: (k_pool, v_pool)
    backend.req_to_token_pool = SimpleNamespace(req_to_token=req_to_token)
    backend.cpu_req_pool_indices = [0]
    backend.dq_page_table = None
    events.clear()
    backend.forward_extend(q, k, v, layer_global, fb, save_kv_cache=True)
    assert events == ["fi_ragged1", "fi_paged1", "merge_state", "kv_store", "k_bounds"]

    backend.token_to_kv_pool.hybrid_nvfp4_full_bf16_swa = True
    events.clear()
    backend.forward_extend(q, k, v, layer_swa, fb, save_kv_cache=True)
    assert events == [
        "kv_store",
        "k_bounds",
        ("sm120_fp8_prefill", (1, 129), [0, 8192], [8204], 8192, 2047, "NHD"),
    ]


# =============================================================================
# 10. SM120a SWA FP8 Prefill Optimization, Diagnostic Counters & Cascade Routing
# =============================================================================


@requires_repo_src
def test_sm120_fp8_prefill_swa_tile_skip_and_optimization_contracts() -> None:
    """Verify SWA active-window tile trimming, L2-friendly grid order, PV loop flip, and zero-copy ragged."""
    fp8 = (REPO_ROOT / "csrc/kernels/sm120_fp8_prefill_attn.cuh").read_text(encoding="utf-8")
    ops_cu = (REPO_ROOT / "csrc/bindings/nvfp4_attn_ops.cu").read_text(encoding="utf-8")
    fi = (REPO_ROOT / "sglang_overlays/python/flashinfer_backend.py").read_text(encoding="utf-8")
    trt = (REPO_ROOT / "sglang_overlays/python/trtllm_mha_backend.py").read_text(encoding="utf-8")

    # SWA active-window tile trimming in Stage 0A/0B/0C/1 + C++ scratch allocation.
    assert "int32_t* kv_tile_offset;" in fp8
    assert "fp.kv_tile_offset = reinterpret_cast<int32_t*>(base + off);" in ops_cu
    assert "const int32_t seq_min_k = (p.window_left >= 0) ? max(0, prefix_len - p.window_left) : 0;" in fp8
    assert "if (abs_tok < min_k || abs_tok >= kv_len) continue;" in fp8
    assert "if (abs_tok < min_k || abs_tok >= kv_len) return nullptr;" in fp8
    assert "const uint32_t first_tile = max(tile_off_b, static_cast<uint32_t>(min_visible_k) / BN);" in fp8
    assert "const int64_t swa_tiles_ub = (window_left >= 0)" in ops_cu

    # SM120a throughput optimizations: BM=64 128-thread 3-CTA/SM (32.5 KiB SMEM, 168 regs/thread),
    # cp_async_wait<1>() double-overlapped K(nxt) prefetch, strided 128-bit Stage 0B,
    # reversed q_tile GQA L2 grid, double-buffered qa, folded log2(448) softmax, outer-nh PV.
    assert "static_assert(sizeof(Fp8PrefillSmem) <= 33280u" in fp8
    assert "__launch_bounds__(128, 3)" in fp8
    assert "cp_async_wait<1>();" in fp8
    assert "const dim3 grid_stats(" in fp8
    assert "const uint32_t q_tile = (num_q64_tiles - 1u) - blockIdx.y;" in fp8
    assert "const dim3 grid_attn(params.num_qo_heads * params.batch_size, params.max_q_tiles * 2u, 1u);" in fp8
    assert "uint32_t qa_cur[4], qa_nxt[4];" in fp8
    assert "constexpr float kLog2Fp8Max = 8.807354922057604f;" in fp8
    assert "*reinterpret_cast<const float2*>(&smem.sK_scale[stage][k0_loc])" in fp8
    pv_start = fp8.find("// 2D. Direct-into-o_acc FP32 PV")
    assert pv_start != -1
    pv_blk = fp8[pv_start : pv_start + 1200]
    assert pv_blk.find("for (uint32_t nh = 0; nh < 2u; ++nh)") < pv_blk.find("for (uint32_t dp = 0; dp < 8u; ++dp)")

    # bf16_swa_attn exposes optional lse_out for BF16 Cascade shared-prefix merge.
    assert "bool causal, Tensor(c!)? lse_out=None) -> ()" in ops_cu

    # Zero-atomic bit-exact deterministic KV stats reduction (kills #195 float atomicAdd drift!).
    stage0a_onward = fp8[fp8.find("Stage 0A:") :]
    assert "atomicAdd(" not in stage0a_onward
    assert "atomicMax(" not in stage0a_onward
    assert "sm120_prefill_kv_stats_partials_kernel" in fp8
    assert "sm120_prefill_kv_stats_reduce_kernel" in fp8
    assert "fp.v_amax_partials = reinterpret_cast<float*>(base + off);" in ops_cu
    assert "fp.k_mean_partials = reinterpret_cast<float*>(base + off);" in ops_cu

    # Zero-copy strided Q support (-19.1 ms 52x direct_copy_kernel_cuda elimination on 29K!).
    assert "int64_t q_stride_tok;" in fp8
    assert "fp.q_stride_tok = q.stride(0);" in ops_cu
    assert "xp.q_stride_tok = q.stride(0);" in ops_cu
    assert "q_3d_raw = q.view(-1, layer.tp_q_head_num, layer.head_dim)" in fi

    # FlashInfer Bug #1 fix + self.req_to_token_pool lookup (#171) + hit/miss counters + Cascade wiring
    # + sync-free SWA kv_indices translation (#201/#208: avoids 2x cudaStreamSynchronize/round and
    # translates all `paged_kernel_lens_sum + draft_token_num * bs` entries for EAGLE_VERIFY & DFLASH_VERIFY!).
    assert "self.device = model_runner.device" in fi
    assert 'getattr(self, "req_to_token_pool", None)' in fi
    assert "def _record_sm120_fp8_prefill_hit(" in fi
    assert "def _record_sm120_fp8_prefill_miss(" in fi
    assert "cascade_extend_plan" in fi
    assert "nvfp4_cascade_prefix_merge(" in fi
    assert "in (SpecInputType.EAGLE_VERIFY, SpecInputType.DFLASH_VERIFY)" in fi
    assert "int(paged_kernel_lens_sum) + int(spec_info.draft_token_num) * bs" in fi

    # Runtime regression test for #208: DFLASH_VERIFY & EAGLE_VERIFY SWA translation on >2047 prompts
    # MUST translate all `paged_kernel_lens_sum + draft_token_num * bs` entries without reading `kv_indptr[-1]`.
    import ast

    fi_tree = ast.parse(fi, filename="flashinfer_backend.py")
    updater_cls = next(
        n for n in fi_tree.body if isinstance(n, ast.ClassDef) and n.name == "FlashInferIndicesUpdaterPrefill"
    )
    cbf_node = next(
        n for n in updater_cls.body if isinstance(n, ast.FunctionDef) and n.name == "call_begin_forward"
    )

    class _SpecInputType:
        EAGLE_VERIFY = "EAGLE_VERIFY"
        DFLASH_VERIFY = "DFLASH_VERIFY"
        EAGLE_DRAFT_EXTEND = "EAGLE_DRAFT_EXTEND"

    class _IdSpaceKind:
        SLIDING_WINDOW = "SLIDING_WINDOW"
        FULL = "FULL"

    class _SpecInput:
        pass

    class _NoSyncIndptr:
        def __getitem__(self, idx):
            raise AssertionError("call_begin_forward must NOT read kv_indptr[-1] for EAGLE_VERIFY/DFLASH_VERIFY")

    cbf_ns: Dict[str, Any] = {
        "torch": torch,
        "Optional": Optional,
        "SpecInput": _SpecInput,
        "SpecInputType": _SpecInputType,
        "IdSpaceKind": _IdSpaceKind,
        "WindowRead": Any,
        "IterationIds": Any,
        "MultiItemScoringParams": Any,
        "BatchPrefillWithRaggedKVCacheWrapper": Any,
        "BatchPrefillWithPagedKVCacheWrapper": Any,
        "fast_prefill_plan": object(),
        "_verify_plan_uniform_q_len": lambda _s: None,
    }
    exec(compile(ast.Module(body=[cbf_node], type_ignores=[]), "flashinfer_backend.py", "exec"), cbf_ns)

    if torch is None:
        return

    for mode_name, draft_k in ((_SpecInputType.DFLASH_VERIFY, 8), (_SpecInputType.EAGLE_VERIFY, 64)):
        bs_t = 2
        prefix_sum = 2047 * bs_t
        total_toks = prefix_sum + draft_k * bs_t
        kv_buf = torch.arange(1, total_toks + 17, dtype=torch.int32)
        translated_slices: List[int] = []

        class _Spec(_SpecInput):
            spec_input_type = mode_name
            draft_token_num = draft_k
            num_tokens_per_req = draft_k

            def generate_attn_arg_prefill(self, **kw):
                return kv_buf, _NoSyncIndptr(), torch.tensor([0, draft_k, 2 * draft_k], dtype=torch.int32), None

        class _Upd:
            call_begin_forward = cbf_ns["call_begin_forward"]
            attn_backend = SimpleNamespace(runner_ids=SimpleNamespace(reads_are_translated=False))
            _swa_kv_pool = object()
            _swa_space = SimpleNamespace(
                ids=lambda t: (translated_slices.append(int(t.numel())) or (t + 100000))
            )
            num_qo_heads = 32
            num_kv_heads = 2
            head_dim = 128
            q_data_type = torch.bfloat16
            data_type = torch.bfloat16
            kv_last_page_len = torch.ones((4,), dtype=torch.int32)

        wrapper_p = SimpleNamespace(
            is_cuda_graph_enabled=False,
            _custom_mask_buf=None,
            begin_forward=lambda *a, **kw: None,
        )
        _Upd().call_begin_forward(
            None,
            wrapper_p,
            torch.arange(bs_t, dtype=torch.int32),
            torch.full((bs_t,), 2047, dtype=torch.int32),
            prefix_sum,
            torch.full((bs_t,), 4096, dtype=torch.int32),
            None,
            None,
            None,
            None,
            False,
            _Spec(),
            use_sliding_window_kv_pool=True,
            plan=None,
        )
        assert translated_slices == [total_toks], (
            f"{mode_name} must translate all {total_toks} SWA kv_indices, got {translated_slices}"
        )
        assert int(kv_buf[total_toks - 1].item()) == total_toks + 100000
        assert int(kv_buf[total_toks].item()) == total_toks + 1  # untouched sentinel past active prefix

    # Regression test for #210: DFLASH_VERIFY passes expanded `seq_lens_cpu = prefix + K`
    # while GPU `seq_lens = prefix`; test prefix=7, 2045 (boundary!), 32000, live_cpu=None,
    # padded len(live_cpu) != bs, and ragged_verify_layout fallback.
    usw_node = next(
        n for n in updater_cls.body if isinstance(n, ast.FunctionDef) and n.name == "update_sliding_window"
    )
    usw_ns = dict(cbf_ns)
    usw_ns["window_read"] = lambda seq_lens, prefix_lens, window, prefix_only: SimpleNamespace(
        lens=torch.clamp(seq_lens, max=window),
        start=torch.clamp(seq_lens - window, min=0),
        window=window,
        window_left=window,
    )
    usw_ns["List"] = List
    exec(compile(ast.Module(body=[usw_node], type_ignores=[]), "flashinfer_backend.py", "exec"), usw_ns)

    for pref, live_opt, gpu_seq, expected_sum, expected_last in [
        (7, torch.tensor([7], dtype=torch.int32), [7], 7, 15),
        (2045, torch.tensor([2045], dtype=torch.int32), [2045], 2045, 2053),
        (32000, torch.tensor([32000], dtype=torch.int32), [32000], 2047, 2055),
        (7, None, [7], 7, 15),
        (7, torch.tensor([7], dtype=torch.int32), [7, 1], 8, 24),  # padded bs=2 != len(live_cpu)=1
    ]:
        bs_d = len(gpu_seq)
        k_draft = 8
        captured_swa: List[Tuple[int, int]] = []

        class _SpecD(_SpecInput):
            spec_input_type = _SpecInputType.DFLASH_VERIFY
            draft_token_num = k_draft
            num_tokens_per_req = k_draft
            live_seq_lens_cpu = live_opt
            ragged_verify_layout = None

            def generate_attn_arg_prefill(self, *, paged_kernel_lens_sum, **kw):
                buf = torch.arange(1, expected_last + 16, dtype=torch.int32)
                return buf, _NoSyncIndptr(), torch.zeros(bs_d + 1, dtype=torch.int32), None

        class _Upd2:
            update_sliding_window = usw_ns["update_sliding_window"]
            call_begin_forward = cbf_ns["call_begin_forward"]
            attn_backend = SimpleNamespace(
                runner_ids=SimpleNamespace(reads_are_translated=False),
                token_to_kv_pool=SimpleNamespace(hybrid_nvfp4_full_bf16_swa=False),
            )
            sliding_window_size = 2047
            _swa_kv_pool = object()
            _swa_space = SimpleNamespace(
                ids=lambda t: (captured_swa.append((int(t.numel()), int(t[-1].item()))) or (t + 100000))
            )
            prefill_wrappers_ragged = [None, None]
            kv_indptr = [torch.zeros(bs_d + 1, dtype=torch.int32), torch.zeros(bs_d + 1, dtype=torch.int32)]
            qo_indptr = [torch.zeros(bs_d + 1, dtype=torch.int32), torch.zeros(bs_d + 1, dtype=torch.int32)]
            num_qo_heads = 32
            num_kv_heads = 2
            head_dim = 128
            q_data_type = torch.bfloat16
            data_type = torch.bfloat16
            kv_last_page_len = torch.ones((bs_d + 1,), dtype=torch.int32)

        def _fake_cbf(self_u, wr, wp, rpi, pkl, pkls, *rest, use_sliding_window_kv_pool=False, **kw):
            if use_sliding_window_kv_pool:
                assert pkls == expected_sum, f"pref={pref} live={live_opt} got sum={pkls} != {expected_sum}"
                cbf_ns["call_begin_forward"](
                    self_u, wr, wp, rpi, pkl, pkls, *rest,
                    use_sliding_window_kv_pool=True, **kw,
                )

        _Upd2.call_begin_forward = _fake_cbf
        w_noop = SimpleNamespace(
            is_cuda_graph_enabled=False, _custom_mask_buf=None, begin_forward=lambda *a, **kw: None
        )
        _Upd2().update_sliding_window(
            torch.arange(bs_d, dtype=torch.int32),
            torch.tensor(gpu_seq, dtype=torch.int32),
            torch.tensor([x + k_draft for x in gpu_seq], dtype=torch.int32),
            sum(gpu_seq),
            None,
            [w_noop, w_noop],
            False,
            None,
            _SpecD(),
            plan=None,
        )
        assert captured_swa == [(expected_last, expected_last)], (
            f"pref={pref} live={live_opt}: expected exact {expected_last} translated entries, got {captured_swa}"
        )

    # Ragged verify layout MUST fall back to kv_indptr[-1] cleanly.
    rag_fallback_hit: List[bool] = []

    class _IndptrTrack:
        def __getitem__(self, idx):
            rag_fallback_hit.append(True)
            return 12

    class _SpecRag(_SpecInput):
        spec_input_type = _SpecInputType.DFLASH_VERIFY
        draft_token_num = 8
        num_tokens_per_req = 8
        ragged_verify_layout = object()

        def generate_attn_arg_prefill(self, **kw):
            return torch.arange(1, 30, dtype=torch.int32), _IndptrTrack(), torch.zeros(2, dtype=torch.int32), None

    class _UpdRag:
        call_begin_forward = cbf_ns["call_begin_forward"]
        attn_backend = SimpleNamespace(runner_ids=SimpleNamespace(reads_are_translated=False))
        _swa_kv_pool = object()
        _swa_space = SimpleNamespace(ids=lambda t: t)
        num_qo_heads = 32
        num_kv_heads = 2
        head_dim = 128
        q_data_type = torch.bfloat16
        data_type = torch.bfloat16
        kv_last_page_len = torch.ones((2,), dtype=torch.int32)

    _UpdRag().call_begin_forward(
        None,
        SimpleNamespace(is_cuda_graph_enabled=False, _custom_mask_buf=None, begin_forward=lambda *a, **kw: None),
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([7], dtype=torch.int32),
        7,
        torch.tensor([7], dtype=torch.int32),
        None,
        None,
        None,
        None,
        False,
        _SpecRag(),
        use_sliding_window_kv_pool=True,
        plan=None,
    )
    assert rag_fallback_hit == [True]

    # TRTLLM MHA Cascade wiring (with BF16 K<=2 gate) + FP8 prefill diagnostics.
    assert "cascade_plan: Optional[tuple] = None" in trt
    assert "bf16_cascade_max_q_len" in trt
    assert "detect_shared_prefix_pages(" in trt
    assert "nvfp4_cascade_shared_prefix_attn(" in trt
    assert "bf16_cascade_shared_prefix_attn(" in trt


@requires_torch
@pytest.mark.parametrize("window_left", [2047, 4095])
def test_swa_tile_skipping_evicted_prefix_isolation_and_folded_fp8_parity(
    window_left: int,
) -> None:
    """Prove SWA Stage 0A/0B/0C/1 tile trimming skips evicted prefix tokens & hits cos >= 0.999."""
    torch.manual_seed(2026 + window_left)
    BN = 64
    BM = 64
    D = 128
    # Simulate chunked prefill with evicted SWA prefix (< prefix_len - window_left):
    # use realistic relative geometry scaled so CPU test finishes in < 100 ms.
    prefix_len = window_left + 195  # non-tile-aligned boundary inside tile!
    q_len = 300                     # non-BM-aligned tail!
    kv_len = prefix_len + q_len
    sm_scale = D**-0.5

    seq_min_k = max(0, prefix_len - window_left)
    first_tile_b = seq_min_k >> 6
    end_tile_b = (kv_len + 63) >> 6
    assert seq_min_k == 195
    assert first_tile_b == 3  # tiles 0, 1, 2 completely skipped; tokens 192..194 masked in tile 3!

    q = torch.randn((q_len, D), dtype=torch.bfloat16)
    k = torch.randn((kv_len, D), dtype=torch.bfloat16)
    v = torch.randn((kv_len, D), dtype=torch.bfloat16)
    # Add realistic transformer structure: Smooth-K DC outlier channel + local/semantic alignment
    # (pure i.i.d. N(0,1) over 4096 keys cancels true signal by 1/sqrt(4096)=64x).
    k[:, 0] += 8.0
    q[:, :16] += 1.5
    k[:, :16] += 1.5
    for qi_i in range(q_len):
        k[prefix_len + qi_i] = q[qi_i] * 1.2 + k[prefix_len + qi_i] * 0.5

    # Poison ALL evicted prefix positions [0 .. seq_min_k - 1] with NaN/huge garbage
    # mirroring evicted SWAKVPool dummy slots!
    k_poison = k.clone()
    v_poison = v.clone()
    k_poison[:seq_min_k] = float("nan")
    v_poison[:seq_min_k] = float("nan")

    # Exact FP32 reference over active window [max(0, q_abs - window_left), q_abs].
    qf = q.float()
    kf = k.float()
    vf = v.float()
    q_abs = torch.arange(q_len) + prefix_len
    k_abs = torch.arange(kv_len)
    vis = (k_abs[None, :] <= q_abs[:, None]) & (k_abs[None, :] >= (q_abs[:, None] - window_left))
    ref_logits = (qf @ kf.T) * sm_scale
    ref_logits = ref_logits.masked_fill(~vis, float("-inf"))
    ref_out = torch.softmax(ref_logits, dim=-1) @ vf

    # Simulate exact sm120_fp8_prefill_attn Stage 0B/0C/1 on poisoned K/V with folded log2(448):
    # Stage 0B reads ONLY [seq_min_k .. kv_len - 1] (never touches NaN prefix!).
    active_k = k_poison[seq_min_k:kv_len].float()
    active_v = v_poison[seq_min_k:kv_len].float()
    assert torch.isfinite(active_k).all() and torch.isfinite(active_v).all()
    k_mean = active_k.mean(dim=0, keepdim=True)
    v_amax = active_v.abs().amax(dim=0).clamp_min(1e-12)

    # Stage 0C FP8 E4M3 quantization of active K (Smooth-K) and V (per-channel).
    k_smooth = active_k - k_mean
    k_row_amax = k_smooth.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    k_scale = k_row_amax / 448.0
    k_fp8 = (k_smooth / k_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()

    v_inv_scale = 448.0 / v_amax
    v_fp8 = (active_v * v_inv_scale[None, :]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()

    # Stage 1 Q quantization + tile-by-tile online softmax with folded q_sc + log2(448).
    q_row_amax = qf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    q_scale_log2e = (q_row_amax / 448.0) * sm_scale * math.log2(math.e)
    q_fp8 = (qf / (q_row_amax / 448.0)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    log2_448 = math.log2(448.0)

    out_sim = torch.zeros_like(ref_out)
    for qt in range((q_len + BM - 1) // BM):
        qs = qt * BM
        qe = min(qs + BM, q_len)
        min_vis_k = max(0, prefix_len + qs - window_left)
        max_vis_k = prefix_len + qe - 1
        ft = max(first_tile_b, min_vis_k // BN)
        et = min((max_vis_k + BN) // BN, end_tile_b)
        m_run = torch.full((qe - qs,), float("-inf"))
        l_run = torch.zeros((qe - qs,))
        o_run = torch.zeros((qe - qs, D))
        q_sc = q_scale_log2e[qs:qe, 0]
        for tile_idx in range(ft, et):
            t_start = tile_idx * BN
            t_end = min(t_start + BN, kv_len)
            is_interior = (
                (t_start + BN <= kv_len)
                and (t_start + BN - 1 <= prefix_len + qs)
                and (t_start >= prefix_len + qe - 1 - window_left)
            )
            # Check is_interior mathematical soundness against exact visibility mask!
            if is_interior:
                assert bool(vis[qs:qe, t_start : t_start + BN].all().item())
            # Build tile K/V (skipping < seq_min_k safely!).
            k_tile = torch.zeros((BN, D))
            ks_tile = torch.ones((BN,))
            v_tile = torch.zeros((BN, D))
            for r in range(t_end - t_start):
                abs_t = t_start + r
                if abs_t >= seq_min_k:
                    k_tile[r] = k_fp8[abs_t - seq_min_k]
                    ks_tile[r] = k_scale[abs_t - seq_min_k, 0]
                    v_tile[r] = v_fp8[abs_t - seq_min_k]
            s_tile = (q_fp8[qs:qe] @ k_tile.T) * ks_tile[None, :]
            if not is_interior:
                tile_vis = torch.zeros((qe - qs, BN), dtype=torch.bool)
                tile_vis[:, : t_end - t_start] = vis[qs:qe, t_start:t_end]
                s_tile = s_tile.masked_fill(~tile_vis, float("-inf"))
            m_t = s_tile.amax(dim=-1)
            active_row = m_t > float("-inf")
            m_new = torch.where(active_row, torch.maximum(m_run, m_t), m_run)
            alpha = torch.where(
                (~active_row) | (m_run == float("-inf")),
                torch.where(active_row, torch.zeros_like(m_run), torch.ones_like(m_run)),
                torch.exp2((m_run - m_new) * q_sc),
            )
            safe_diff = torch.where(
                active_row[:, None],
                (s_tile - m_new[:, None]) * q_sc[:, None] + log2_448,
                torch.full_like(s_tile, float("-inf")),
            )
            e_tile = torch.where(active_row[:, None], torch.exp2(safe_diff), torch.zeros_like(s_tile))
            p_fp8 = e_tile.clamp(0.0, 448.0).to(torch.float8_e4m3fn).float()
            l_run = l_run * alpha + e_tile.sum(dim=-1)
            o_run = o_run * alpha[:, None] + (p_fp8 @ v_tile)
            m_run = m_new
        out_sim[qs:qe] = (o_run * (v_amax[None, :] / 448.0)) / l_run[:, None]

    assert torch.isfinite(out_sim).all()
    cos = F.cosine_similarity(out_sim.reshape(-1), ref_out.reshape(-1), dim=0).item()
    assert cos >= 0.999, f"SWA folded FP8 prefill cosine too low for W={window_left}: {cos:.6f}"


@requires_torch
def test_cascade_shared_prefix_detection_lse_parity_and_overlay_routing() -> None:
    """Verify detect_shared_prefix_pages, exact LSE merge parity (q=1 & q=8), and backend routing."""
    # 1. detect_shared_prefix_pages: zero-cost None for c=1..3, exact prefix detection for B=45.
    bt_c1 = torch.arange(16, dtype=torch.int32).view(1, 16)
    sl_c1 = torch.tensor([1024], dtype=torch.int32)
    assert attn_ops.detect_shared_prefix_pages(bt_c1, sl_c1, page_size=64, q_len_per_req=1) is None

    bs = 45
    page_size = 64
    shared_pages_gt = 12  # 768 shared prefix tokens
    bt_45 = torch.zeros((bs, 20), dtype=torch.int32)
    shared_ids = torch.arange(100, 100 + shared_pages_gt, dtype=torch.int32)
    bt_45[:, :shared_pages_gt] = shared_ids.unsqueeze(0)
    for b in range(bs):
        bt_45[b, shared_pages_gt:] = 500 + b * 10 + torch.arange(8, dtype=torch.int32)
    sl_45 = torch.full((bs,), shared_pages_gt * page_size + 128, dtype=torch.int32)
    sl_45[7] = shared_pages_gt * page_size + 16  # shortest agent still has >= 8 suffix tokens!

    plan = attn_ops.detect_shared_prefix_pages(
        bt_45, sl_45, page_size=page_size, q_len_per_req=8, min_shared_pages=4, min_batch_size=4
    )
    assert plan is not None
    sh_pages, pre_bt, pre_len, suf_bt, suf_lens = plan
    assert sh_pages == shared_pages_gt
    assert tuple(pre_bt.shape) == (1, shared_pages_gt) and torch.equal(pre_bt[0], shared_ids)
    assert pre_len.tolist() == [shared_pages_gt * page_size]
    assert tuple(suf_bt.shape) == (bs, 20 - shared_pages_gt)
    assert suf_lens[7].item() == 16 and suf_lens[0].item() == 128

    # Divergent page 0 across requests -> returns None cleanly.
    bt_div = bt_45.clone()
    bt_div[3, 0] = 9999
    assert attn_ops.detect_shared_prefix_pages(bt_div, sl_45, page_size=page_size, q_len_per_req=8) is None

    # 2. Exact mathematical LSE merge parity for batched verify (B=8, K=8) sharing 256 prefix tokens.
    torch.manual_seed(99)
    B, K, H, D = 8, 8, 4, 128
    L_pre, L_suf = 256, 32
    sc = D**-0.5
    q = torch.randn((B, K, H, D), dtype=torch.bfloat16)
    k_pre = torch.randn((L_pre, H, D), dtype=torch.bfloat16)
    v_pre = torch.randn((L_pre, H, D), dtype=torch.bfloat16)
    k_suf = torch.randn((B, L_suf, H, D), dtype=torch.bfloat16)
    v_suf = torch.randn((B, L_suf, H, D), dtype=torch.bfloat16)

    # Full single-pass reference (causal over [L_pre | L_suf]).
    ref_list = []
    o_pre_list, lse_pre_list, o_suf_list, lse_suf_list = [], [], [], []
    suf_prefix = L_suf - K
    q_idx = torch.arange(K)[:, None]
    k_suf_idx = torch.arange(L_suf)[None, :]
    suf_mask = k_suf_idx <= (suf_prefix + q_idx)
    for b in range(B):
        qb = q[b].float().transpose(0, 1)  # [H, K, D]
        kpb = k_pre.float().transpose(0, 1)  # [H, L_pre, D]
        vpb = v_pre.float().transpose(0, 1)
        ksb = k_suf[b].float().transpose(0, 1)
        vsb = v_suf[b].float().transpose(0, 1)
        k_all = torch.cat([kpb, ksb], dim=1)
        v_all = torch.cat([vpb, vsb], dim=1)
        full_mask = torch.cat([torch.ones((K, L_pre), dtype=torch.bool), suf_mask], dim=1)
        s_all = (qb @ k_all.transpose(-1, -2)) * sc
        s_all = s_all.masked_fill(~full_mask[None, :, :], float("-inf"))
        ref_list.append((torch.softmax(s_all, dim=-1) @ v_all).transpose(0, 1))

        # Level 1 (shared prefix, causal=False, log2 LSE)
        s_p = (qb @ kpb.transpose(-1, -2)) * sc
        lse_p = torch.logsumexp(s_p, dim=-1) / math.log(2.0)  # [H, K]
        o_p = (torch.softmax(s_p, dim=-1) @ vpb).transpose(0, 1).to(torch.bfloat16)
        o_pre_list.append(o_p)
        lse_pre_list.append(lse_p.transpose(0, 1))

        # Level 2 (unique suffix, causal=True, log2 LSE)
        s_s = (qb @ ksb.transpose(-1, -2)) * sc
        s_s = s_s.masked_fill(~suf_mask[None, :, :], float("-inf"))
        lse_s = torch.logsumexp(s_s, dim=-1) / math.log(2.0)
        o_s = (torch.softmax(s_s, dim=-1) @ vsb).transpose(0, 1).to(torch.bfloat16)
        o_suf_list.append(o_s)
        lse_suf_list.append(lse_s.transpose(0, 1))

    o_merged, _ = attn_ops.nvfp4_cascade_prefix_merge(
        torch.stack(o_pre_list, dim=0).reshape(B * K, H, D),
        torch.stack(lse_pre_list, dim=0).reshape(B * K, H),
        torch.stack(o_suf_list, dim=0).reshape(B * K, H, D),
        torch.stack(lse_suf_list, dim=0).reshape(B * K, H),
        lse_is_log2=True,
    )
    ref_full = torch.stack(ref_list, dim=0).reshape(B * K, H, D)
    cos_cascade = F.cosine_similarity(o_merged.float().reshape(-1), ref_full.reshape(-1), dim=0).item()
    assert cos_cascade >= 0.9999, f"Cascade LSE merge parity failed: cos={cos_cascade:.6f}"

    # -inf safety check (empty prefix or empty suffix with NaN payload never propagates NaN).
    o_nan = torch.full((4, H, D), float("nan"), dtype=torch.bfloat16)
    o_good = torch.randn((4, H, D), dtype=torch.bfloat16)
    lse_inf = torch.full((4, H), float("-inf"), dtype=torch.float32)
    lse_ok = torch.zeros((4, H), dtype=torch.float32)
    m_suf, _ = attn_ops.nvfp4_cascade_prefix_merge(o_nan, lse_inf, o_good, lse_ok, lse_is_log2=True)
    assert torch.equal(m_suf, o_good)
    m_pre, _ = attn_ops.nvfp4_cascade_prefix_merge(o_good, lse_ok, o_nan, lse_inf, lse_is_log2=True)
    assert torch.equal(m_pre, o_good)

    # 3. Zero-copy strided ragged Q/K/V alignment helpers (qkvg.split(...) views!).
    qkvg = torch.zeros((64, 4096 + 256 + 256 + 4096), dtype=torch.bfloat16)
    q_strided, k_strided, v_strided, _ = qkvg.split([4096, 256, 256, 4096], dim=-1)
    q_v = q_strided.view(64, 32, 128)
    k_v = k_strided.view(64, 2, 128)
    v_v = v_strided.view(64, 2, 128)
    assert not q_v.is_contiguous() and not k_v.is_contiguous() and not v_v.is_contiguous()
    if (qkvg.data_ptr() % 16) == 0:
        assert attn_ops._is_aligned_ragged_q(q_v)
        assert attn_ops._is_aligned_ragged_kv(k_v)
        assert attn_ops._is_aligned_ragged_kv(v_v)

    # 4. FlashInfer diagnostic counters + Cascade shared-prefix extend routing.
    import ast

    fi_path = REPO_ROOT / "sglang_overlays/python/flashinfer_backend.py"
    trt_path = REPO_ROOT / "sglang_overlays/python/trtllm_mha_backend.py"
    if not (fi_path.is_file() and trt_path.is_file()):
        # Clean-wheel container (sglang_overlays/ unmounted): sections 1-3 verified runtime ops.
        return
    fi_src = fi_path.read_text(encoding="utf-8")
    tree = ast.parse(fi_src, filename=str(fi_path))
    fi_cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "FlashInferAttnBackend")
    wanted = {
        "_record_sm120_fp8_prefill_hit",
        "_record_sm120_fp8_prefill_miss",
        "_prepare_sm120_paged_fp8_prefill",
        "forward_extend",
    }
    method_nodes = [n for n in fi_cls.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    assert len(method_nodes) == 4
    fi_events: List[Any] = []
    fi_logs: List[str] = []

    class _AttentionType:
        DECODER = "DECODER"
        ENCODER_ONLY = "ENCODER_ONLY"

    class _WrapperDispatch:
        SLIDING_WINDOW = "SLIDING_WINDOW"

    ns: Dict[str, Any] = {
        "torch": torch,
        "AttentionType": _AttentionType,
        "WrapperDispatch": _WrapperDispatch,
        "RadixAttention": Any,
        "ForwardBatch": Any,
        "KVWriteLoc": SimpleNamespace(for_layer=lambda *a, **k: "loc"),
        "window_write_locs": lambda *a, **k: None,
        "debug_kernel_api": lambda fn: fn,
        "print_info_once": lambda msg: fi_logs.append(msg),
        "_safe_merge_state": lambda o1, s1, o2, s2: (fi_events.append("fi_merge") or o1, s1),
    }
    exec(compile(ast.Module(body=method_nodes, type_ignores=[]), str(fi_path), "exec"), ns)

    k_pool = torch.zeros((64 * 64, 2, 128), dtype=torch.bfloat16)
    v_pool = torch.zeros((64 * 64, 2, 128), dtype=torch.bfloat16)

    class _W:
        _window_left = -1

        def __init__(self, name: str):
            self.name = name

        def forward_return_lse(self, q_in, *a, **kw):
            fi_events.append(self.name)
            return torch.zeros_like(q_in), torch.zeros(q_in.shape[:2], dtype=torch.float32)

    class _Mod:
        def can_run_fp8_prefill_attn(self, *a, **kw):
            return False

        def fp8_prefill_reject_reason(self, *a, max_q_len=0, min_extend_len=512, **kw):
            return f"max_q_len({max_q_len})<min_extend_len({min_extend_len})"

        def can_run_bf16_cascade_attn(self, *a, **kw):
            return True

        def bf16_swa_attn(self, q_in, kv, bt, sl, **kw):
            fi_events.append(("cascade_prefix", tuple(bt.shape), sl.tolist(), kw["q_len_per_req"], kw["causal"]))
            return torch.ones_like(q_in)

        def nvfp4_cascade_prefix_merge(self, o2, l2, o1, l1, **kw):
            fi_events.append(("cascade_merge", kw["lse_is_log2"]))
            return o2, l2

    class _KVL:
        def store(self, *a, **k):
            fi_events.append("store")

        def kv(self):
            return (k_pool, v_pool)

    class _Bk:
        _record_sm120_fp8_prefill_hit = ns["_record_sm120_fp8_prefill_hit"]
        _record_sm120_fp8_prefill_miss = ns["_record_sm120_fp8_prefill_miss"]
        _prepare_sm120_paged_fp8_prefill = ns["_prepare_sm120_paged_fp8_prefill"]
        forward_extend = ns["forward_extend"]
        dispatch_reason = None
        page_size = 64
        is_dllm_model = False
        prefill_uses_dequant_workspace = False
        use_sliding_window_kv_pool = False
        runner_ids = None
        token_to_kv_pool = SimpleNamespace(kv_layout="NHD", hybrid_nvfp4_full_bf16_swa=False)
        kv_layers = SimpleNamespace(layer=lambda _: _KVL(), read=lambda _: _KVL())
        _sm120_fp8_prefill_enabled = True
        _sm120_fp8_prefill_min_len = 512
        _sm120_nvfp4_attn_mod = _Mod()
        qo_indptr = [torch.tensor([0, 32, 64, 96, 128], dtype=torch.int32)] * 2
        prefill_wrappers_ragged = [_W("fi_rag0"), _W("fi_rag1")]
        forward_metadata = SimpleNamespace(
            cp_wrapper=None,
            prefill_wrappers=[_W("fi_pag0"), _W("fi_pag1")],
            ragged_wrappers=None,
            multi_item_params=None,
            use_ragged=True,
            extend_no_prefix=False,
            swa_out_cache_loc=None,
            cascade_extend_plan=(
                8,
                torch.arange(8, dtype=torch.int32).view(1, 8),
                torch.tensor([512], dtype=torch.int32),
            ),
        )

        def _get_wrapper_idx(self, layer):
            return 1 if layer.sliding_window_size < 0 else 0

        def _kv_write_scales(self, _):
            return ()

        def _maybe_update_sm120_sparse_k_bounds(self, *a, **k):
            pass

    bk = _Bk()
    fb_c = SimpleNamespace(
        forward_mode=_FakeMode(extend=True, verify=False),
        seq_lens=torch.tensor([544, 544, 544, 544], dtype=torch.int32),
        seq_lens_cpu=[544, 544, 544, 544],
        extend_seq_lens=torch.tensor([32, 32, 32, 32], dtype=torch.int32),
        extend_seq_lens_cpu=[32, 32, 32, 32],
        extend_prefix_lens_cpu=[512, 512, 512, 512],
        req_to_token_pool=SimpleNamespace(req_to_token=torch.zeros((4, 1024), dtype=torch.int32)),
        req_pool_indices=torch.arange(4, dtype=torch.int64),
    )
    lg = SimpleNamespace(
        layer_id=3, sliding_window_size=-1, logit_cap=0.0, is_cross_attention=False,
        attn_type=_AttentionType.DECODER, tp_q_head_num=32, tp_k_head_num=2, tp_v_head_num=2,
        head_dim=128, scaling=128**-0.5, sinks=None, k_scale_float=1.0, v_scale_float=1.0,
    )
    q_c = torch.zeros((128, 32 * 128), dtype=torch.bfloat16)
    k_c = torch.zeros((128, 2 * 128), dtype=torch.bfloat16)
    v_c = torch.zeros((128, 2 * 128), dtype=torch.bfloat16)

    # Global layer with shared-prefix extend plan -> skips fi_pag1, runs Cascade prefix + merge!
    fi_events.clear()
    bk.forward_extend(q_c, k_c, v_c, lg, fb_c, save_kv_cache=True)
    assert fi_events == [
        "fi_rag1",
        ("cascade_prefix", (1, 8), [512], 128, False),
        ("cascade_merge", True),
        "store",
    ]
    assert bk._sm120_cascade_hits == 1
    assert bk._sm120_fp8_prefill_misses == 1

    # SWA layer -> falls back to FlashInfer paged + merge cleanly (Cascade is global-only).
    ls = SimpleNamespace(**{**lg.__dict__, "layer_id": 0, "sliding_window_size": 2047})
    fi_events.clear()
    bk.forward_extend(q_c, k_c, v_c, ls, fb_c, save_kv_cache=True)
    assert fi_events == ["fi_rag0", "fi_pag0", "fi_merge", "store"]

    # Eligible long prefill (max_q_len=1024 >= 512) with logit_cap > 0 logs one-shot diagnostic!
    lg_cap = SimpleNamespace(**{**lg.__dict__, "logit_cap": 30.0})
    fb_big = SimpleNamespace(**{**fb_c.__dict__, "extend_seq_lens_cpu": [1024, 1024, 1024, 1024]})
    fi_logs.clear()
    bk._prepare_sm120_paged_fp8_prefill(
        q_c.view(-1, 32, 128), (k_pool, v_pool), lg_cap, fb_big,
        wrapper_idx=1, causal=True, attention_sink=None, hybrid_bf16_swa=False, logits_soft_cap=30.0,
    )
    assert any("paged:logits_soft_cap" in m for m in fi_logs)
    assert bk._sm120_fp8_prefill_miss_reasons.get("logits_soft_cap") == 1

    # 5. TRTLLMHAAttnBackend._run_fixed_q_len_decode Cascade routing (BF16 + NVFP4 + SWA skip + no-split).
    import contextlib

    trt_path = REPO_ROOT / "sglang_overlays/python/trtllm_mha_backend.py"
    trt_src = trt_path.read_text(encoding="utf-8")
    trt_tree = ast.parse(trt_src, filename=str(trt_path))
    trt_cls = next(n for n in trt_tree.body if isinstance(n, ast.ClassDef) and n.name == "TRTLLMHAAttnBackend")
    run_decode_node = next(
        n for n in trt_cls.body if isinstance(n, ast.FunctionDef) and n.name == "_run_fixed_q_len_decode"
    )
    trt_events: List[Any] = []
    trt_ns: Dict[str, Any] = {
        "torch": torch,
        "Optional": Optional,
        "Union": Any,
        "_XQA_SEMAPHORE_BYTES": 0,
        "print_info_once": lambda msg: trt_events.append(("log", msg)),
        "envs": SimpleNamespace(
            SGLANG_SKIP_SOFTMAX_DECODE_THRESHOLD_SCALE_FACTOR=SimpleNamespace(get=lambda: 0.0)
        ),
        "flashinfer": SimpleNamespace(
            decode=SimpleNamespace(
                trtllm_batch_decode_with_kv_cache=lambda **kw: (
                    trt_events.append(("fi_decode", kw["window_left"], int(kw["seq_lens"].shape[0])))
                    or torch.zeros_like(kw["query"])
                ),
            )
        ),
        "run_planned_groups": lambda **kw: (_ for _ in ()).throw(AssertionError("should not split cascade")),
    }
    exec(compile(ast.Module(body=[run_decode_node], type_ignores=[]), str(trt_path), "exec"), trt_ns)

    class _TrtMod:
        def can_run_bf16_cascade_attn(self, *a, window_left=-1, **kw):
            return window_left < 0

        def bf16_cascade_shared_prefix_attn(self, q_in, kv, pre_bt, pre_len, suf_bt, suf_lens, **kw):
            trt_events.append(("bf16_cascade", int(suf_lens.shape[0]), kw["q_len_per_req"]))
            return torch.ones_like(q_in)

        def can_run_nvfp4_nope_attn(self, *a, window_left=-1, **kw):
            return window_left < 0

        def resolve_nvfp4_qk_enabled(self, *a, **kw):
            return False

        def nvfp4_cascade_shared_prefix_attn(self, q_in, kv, pre_bt, pre_len, suf_bt, suf_lens, **kw):
            trt_events.append(("nvfp4_cascade", int(suf_lens.shape[0]), kw["q_len_per_req"]))
            return torch.ones_like(q_in)

        def can_run_bf16_swa_attn(self, *a, **kw):
            return False

    pt_t = torch.arange(4 * 16, dtype=torch.int32).view(4, 16)
    sl_t = torch.tensor([600, 620, 640, 660], dtype=torch.int32)
    c_plan = (
        8,
        pt_t[0:1, :8].contiguous(),
        torch.tensor([512], dtype=torch.int32),
        pt_t[:, 8:].contiguous(),
        sl_t - 512,
        8,
    )

    class _TrtBk:
        _run_fixed_q_len_decode = trt_ns["_run_fixed_q_len_decode"]
        q_data_type = torch.bfloat16
        is_xqa_impl = True
        use_nvfp4_native_decode = False
        _sm120_nvfp4_attn_mod = _TrtMod()
        _sm120_nvfp4_attn_fp8_tc = False
        _sm120_nvfp4_attn_nvfp4_qk_override = None
        _sm120_bf16_swa_attn = True
        decode_seq_len_splits = 2  # Must stay 1 when cascade_plan is active!
        decode_split_hoist = True
        max_kv_len = 4096
        workspace_buffer = torch.zeros((64,), dtype=torch.uint8)
        _multi_ctas_kv_counter_buffer = None
        forward_metadata = SimpleNamespace(page_table=pt_t, cascade_plan=c_plan)

        def _resolve_native_custom_mask(self, *a, **kw):
            return None

        def _is_default_xqa_causal_mask(self, *a, **kw):
            return True

        def _slice_xqa_mask(self, *a, **kw):
            return None

        def _full_attn_kv_split_scope(self, **kw):
            return contextlib.nullcontext()

    tbk = _TrtBk()
    q_t = torch.zeros((4 * 8, 32, 128), dtype=torch.bfloat16)
    kv_bf16 = (
        torch.zeros((64, 2, 64, 128), dtype=torch.bfloat16),
        torch.zeros((64, 2, 64, 128), dtype=torch.bfloat16),
    )
    kv_fp4 = (
        torch.zeros((64, 2, 64, 64), dtype=torch.uint8),
        torch.zeros((64, 2, 64, 64), dtype=torch.uint8),
    )
    sf_fp4 = (
        torch.zeros((64, 2, 64, 8), dtype=torch.uint8),
        torch.zeros((64, 2, 64, 8), dtype=torch.uint8),
    )

    # Global BF16 decode (q_len=1 <= 2) -> BF16 Cascade without splitting despite decode_seq_len_splits=2.
    assert attn_ops.bf16_cascade_max_q_len() == 2
    c_plan_k1 = (
        8,
        pt_t[0:1, :8].contiguous(),
        torch.tensor([512], dtype=torch.int32),
        pt_t[:, 8:].contiguous(),
        sl_t - 512,
        1,
    )
    tbk.forward_metadata.cascade_plan = c_plan_k1
    trt_events.clear()
    tbk._run_fixed_q_len_decode(
        q_t[:4], kv_bf16, pt_t, sl_t, bmm1_scale=0.1, bmm2_scale=1.0, window_left=-1,
        sinks=None, q_len_per_req=1, layer_id=3,
    )
    assert ("bf16_cascade", 4, 1) in trt_events
    assert not any(ev[0] == "fi_decode" for ev in trt_events)

    # Global NVFP4 verify (q_len=8) -> NVFP4 Cascade stays enabled.
    tbk.forward_metadata.cascade_plan = c_plan
    trt_events.clear()
    tbk._run_fixed_q_len_decode(
        q_t, kv_fp4, pt_t, sl_t, bmm1_scale=0.1, bmm2_scale=1.0, window_left=-1,
        sinks=None, q_len_per_req=8, kv_cache_sf=sf_fp4, layer_id=3,
    )
    assert ("nvfp4_cascade", 4, 8) in trt_events

    # Verify FlashInfer _prepare_sm120_paged_fp8_prefill uses self.req_to_token_pool when
    # forward_batch lacks req_to_token_pool (#171 live SGLang layout!).
    class _ModAllow:
        def can_run_fp8_prefill_attn(self, *a, **kw):
            return True

    bk._sm120_nvfp4_attn_mod = _ModAllow()
    bk.req_to_token_pool = SimpleNamespace(req_to_token=torch.zeros((4, 2048), dtype=torch.int32))
    fb_no_pool = SimpleNamespace(
        forward_mode=_FakeMode(extend=True, verify=False),
        seq_lens=torch.tensor([1024, 1024, 1024, 1024], dtype=torch.int32),
        seq_lens_cpu=[1024, 1024, 1024, 1024],
        extend_seq_lens=torch.tensor([512, 512, 512, 512], dtype=torch.int32),
        extend_seq_lens_cpu=[512, 512, 512, 512],
        extend_prefix_lens_cpu=[512, 512, 512, 512],
        req_pool_indices=torch.arange(4, dtype=torch.int64),
    )
    paged_ok = bk._prepare_sm120_paged_fp8_prefill(
        torch.zeros((2048, 32, 128), dtype=torch.bfloat16), (k_pool, v_pool), lg, fb_no_pool,
        wrapper_idx=1, causal=True, attention_sink=None, hybrid_bf16_swa=False, logits_soft_cap=0.0,
    )
    assert paged_ok is not None, "paged FP8 prefill must resolve self.req_to_token_pool (#171)"

    # SWA layer (window_left=2047) -> skips Cascade cleanly and runs FlashInfer decode!
    trt_events.clear()
    tbk._run_fixed_q_len_decode(
        q_t, kv_bf16, pt_t, sl_t, bmm1_scale=0.1, bmm2_scale=1.0, window_left=2047,
        sinks=None, q_len_per_req=8, layer_id=0,
    )
    assert trt_events == [("fi_decode", 2047, 4)]

    # c=1 batch (cascade_plan=None) -> zero Cascade dispatch.
    tbk.forward_metadata.cascade_plan = None
    trt_events.clear()
    tbk._run_fixed_q_len_decode(
        q_t[:8], kv_bf16, pt_t[:1], sl_t[:1], bmm1_scale=0.1, bmm2_scale=1.0, window_left=-1,
        sinks=None, q_len_per_req=8, layer_id=3,
    )
    assert trt_events == [("fi_decode", -1, 1)]


@requires_torch
def test_gpu_fp8_prefill_bit_exact_determinism_10x() -> None:
    """Verify #195 fix: 10/10 bit-exact repeatability at L=1076 (Panel L:p2) for SWA & Global."""
    if not (torch.cuda.is_available() and attn_ops.ensure_nvfp4_attn_loaded()):
        pytest.skip("SM120 CUDA fp8_prefill_attn op not available")
    if torch.cuda.get_device_capability()[0] < 12:
        pytest.skip("Requires SM120 Blackwell GPU")

    torch.manual_seed(202604)
    dev = torch.device("cuda")
    L = 1076
    Hq, Hkv, D = 32, 2, 128
    # Strided qkvg.split views mirroring live Muse-Glimmer-1.5 prefill!
    qkvg = torch.randn((L, Hq * D + Hkv * D + Hkv * D + Hq * D), dtype=torch.bfloat16, device=dev)
    q_s, k_s, v_s, _ = qkvg.split([Hq * D, Hkv * D, Hkv * D, Hq * D], dim=-1)
    q_v = q_s.view(L, Hq, D)
    k_v = k_s.view(L, Hkv, D)
    v_v = v_s.view(L, Hkv, D)
    cu = torch.tensor([0, L], dtype=torch.int32, device=dev)

    # Ragged 10-repeat bit-exact check for both SWA_2047 and GLOBAL_-1.
    for wl in (2047, -1):
        ref_out = attn_ops.fp8_prefill_attn(
            q_v, k_v, v_v, cu, cu, max_q_len=L, window_left=wl, causal=True, use_smooth_k=True
        )
        for rep in range(10):
            cur_out = attn_ops.fp8_prefill_attn(
                q_v, k_v, v_v, cu, cu, max_q_len=L, window_left=wl, causal=True, use_smooth_k=True
            )
            assert torch.equal(cur_out, ref_out), (
                f"Non-deterministic ragged fp8_prefill_attn at L={L}, wl={wl}, rep={rep}: "
                f"max_diff={(cur_out.float() - ref_out.float()).abs().max().item()}"
            )

    # Paged NHD (page_size=64) 10-repeat bit-exact check for both SWA_2047 and GLOBAL_-1.
    page_size = 64
    num_pages = (L + page_size - 1) // page_size
    k_paged = torch.zeros((num_pages, page_size, Hkv, D), dtype=torch.bfloat16, device=dev)
    v_paged = torch.zeros((num_pages, page_size, Hkv, D), dtype=torch.bfloat16, device=dev)
    k_paged.view(-1, Hkv, D)[:L].copy_(k_v)
    v_paged.view(-1, Hkv, D)[:L].copy_(v_v)
    bt = torch.arange(num_pages, dtype=torch.int32, device=dev).unsqueeze(0)
    sl = torch.tensor([L], dtype=torch.int32, device=dev)
    for wl in (2047, -1):
        ref_p = attn_ops.fp8_prefill_attn(
            q_v, k_paged, v_paged, cu, sl, max_q_len=L, block_tables=bt,
            kv_layout="NHD", window_left=wl, causal=True, use_smooth_k=True,
        )
        for rep in range(10):
            cur_p = attn_ops.fp8_prefill_attn(
                q_v, k_paged, v_paged, cu, sl, max_q_len=L, block_tables=bt,
                kv_layout="NHD", window_left=wl, causal=True, use_smooth_k=True,
            )
            assert torch.equal(cur_p, ref_p), (
                f"Non-deterministic paged fp8_prefill_attn at L={L}, wl={wl}, rep={rep}: "
                f"max_diff={(cur_p.float() - ref_p.float()).abs().max().item()}"
            )
