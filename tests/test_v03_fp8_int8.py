"""Unit & contract tests for zero-overlay SGLang/vLLM FP8/INT8 plugins, Swap-AB tuning,
zero-overlay FP8 prefill attention, screened lm_head hygiene, and pre-fork VRAM safety.

Runs cleanly on CPU-only developer hosts and clean-wheel GPU containers (csrc/ unmounted).
"""

from __future__ import annotations

import importlib
import os
import re
import sys
import types
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import patch

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]


class _FakeCudaTensor(torch.Tensor):
    @property
    def is_cuda(self) -> bool:
        return True

    @property
    def device(self):
        return torch.device("cpu")

    def to(self, *args, **kwargs):
        return super().to(*args, **kwargs).as_subclass(_FakeCudaTensor)

    def contiguous(self, *args, **kwargs):
        return super().contiguous(*args, **kwargs).as_subclass(_FakeCudaTensor)

    def clone(self, *args, **kwargs):
        return super().clone(*args, **kwargs).as_subclass(_FakeCudaTensor)

    def t(self):
        return super().t().as_subclass(_FakeCudaTensor)

    def view(self, *args, **kwargs):
        return super().view(*args, **kwargs).as_subclass(_FakeCudaTensor)

    def reshape(self, *args, **kwargs):
        return super().reshape(*args, **kwargs).as_subclass(_FakeCudaTensor)

    def expand(self, *args, **kwargs):
        return super().expand(*args, **kwargs).as_subclass(_FakeCudaTensor)

    def clamp(self, *args, **kwargs):
        return super().clamp(*args, **kwargs).as_subclass(_FakeCudaTensor)

    def clamp_min(self, *args, **kwargs):
        return super().clamp_min(*args, **kwargs).as_subclass(_FakeCudaTensor)

    def float(self):
        return super().float().as_subclass(_FakeCudaTensor)


def _cu(t: torch.Tensor) -> torch.Tensor:
    return t.as_subclass(_FakeCudaTensor)


def _select_split_k_mirror(
    grid_x: int,
    num_k128: int,
    partials_numel: int,
    m: int,
    n: int,
    sm_count: int,
) -> int:
    """Exact Python mirror of `blackwell_turbo::fp8::select_split_k` in `sm120_fp8_swapab.cuh`."""
    sm = sm_count if sm_count > 0 else 1
    target_slots = 3 * sm
    best_sk = 1
    best_score = ((grid_x + sm - 1) // sm) * num_k128 * 100
    for sk in (2, 3, 4):
        if grid_x * sk > target_slots or num_k128 < 2 * sk or partials_numel < sk * m * n:
            continue
        waves = (grid_x * sk + sm - 1) // sm
        k_per_cta = (num_k128 + sk - 1) // sk
        reduce_pen = 100 + 15 * sk + (20 * sk if m > 8 else 0)
        score = waves * k_per_cta * 100 + reduce_pen
        if score < best_score:
            best_score = score
            best_sk = sk
    return best_sk


# ============================================================================
# 1. Pre-Fork Zero-CUDA-Init Guard (Fixes Cascade-3 -2.94 GB VRAM / c16 Cliff)
# ============================================================================
def test_sglang_plugin_register_zero_cuda_init_prefork(monkeypatch: pytest.MonkeyPatch) -> None:
    """Calling SGLang register_* hooks must NEVER touch CUDA in parent/tokenizer/detokenizer processes.

    Regression for the -2.94 GB VRAM leak under CUDA_MODULE_LOADING=EAGER where
    vocab_topk_warmup() / w4a4_warmup_cpp_scratch() inside register_* created full CUDA
    contexts in non-GPU sibling processes and pushed cascade3-fp8 max_running_requests 16 -> 15.
    """
    from blackwell_turbo.integrations.sglang import attn_hooks as ah
    from blackwell_turbo.integrations.sglang import linear_hooks as lh
    from blackwell_turbo.integrations.sglang import mlp_hooks as mh

    registered: Dict[str, Any] = {}

    class _HT:
        AFTER = "AFTER"
        AROUND = "AROUND"

    class _HR:
        @staticmethod
        def register(target, fn, hook_type, required=False):
            registered[target] = fn

    fake_hr = types.ModuleType("sglang.srt.plugins.hook_registry")
    fake_hr.HookRegistry = _HR
    fake_hr.HookType = _HT
    for mname in ("sglang", "sglang.srt", "sglang.srt.plugins"):
        monkeypatch.setitem(sys.modules, mname, types.ModuleType(mname))
    monkeypatch.setitem(sys.modules, "sglang.srt.plugins.hook_registry", fake_hr)

    def _forbid_cuda(*_a, **_kw):
        raise AssertionError("CUDA must NEVER be initialized during plugin register()!")

    monkeypatch.setattr(torch.cuda, "is_available", _forbid_cuda)
    monkeypatch.setattr(torch.cuda, "get_device_capability", _forbid_cuda)
    monkeypatch.setattr(lh, "is_sm120_device", _forbid_cuda)
    monkeypatch.setattr(mh, "is_sm120_device", _forbid_cuda)
    monkeypatch.setattr(ah, "is_sm120_device", _forbid_cuda)

    monkeypatch.setenv("BLACKWELL_TURBO_VOCAB_TOPK", "1")
    monkeypatch.setenv("BLACKWELL_TURBO_CPP_FUSED_MLP", "1")
    monkeypatch.setenv("BLACKWELL_TURBO_FP8_PREFILL", "1")

    lh.register_linear_hooks()
    mh.register_mlp_hooks()
    ah.register_attn_hooks()
    assert "sglang.srt.layers.quantization.modelopt_quant.ModelOptFp8LinearMethod.apply" in registered
    assert "sglang.srt.layers.attention.flashinfer_backend.FlashInferAttnBackend.forward_extend" in registered


# ============================================================================
# 2. ModelOptFp8 Fast-Path Skip, Compact Scratch, & Wave-Exact Swap-AB Kernel
# ============================================================================
def test_modelopt_fp8_zero_overhead_high_m_skip_and_compact_scratch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ModelOptFp8 fast-exit on M > max_m performs zero import/CUDA/op lookups
    and arms with compact M<=16 scratch (not 36 MB default)."""
    from blackwell_turbo.integrations.sglang import linear_hooks as lh

    registered: Dict[str, Any] = {}

    class _HT:
        AFTER = "AFTER"
        AROUND = "AROUND"

    class _HR:
        @staticmethod
        def register(target, fn, hook_type, required=False):
            registered[target] = fn

    fake_hr = types.ModuleType("sglang.srt.plugins.hook_registry")
    fake_hr.HookRegistry = _HR
    fake_hr.HookType = _HT
    for mname in ("sglang", "sglang.srt", "sglang.srt.plugins"):
        monkeypatch.setitem(sys.modules, mname, types.ModuleType(mname))
    monkeypatch.setitem(sys.modules, "sglang.srt.plugins.hook_registry", fake_hr)

    monkeypatch.delenv("BLACKWELL_TURBO_MODELOPT_FP8_MAX_M", raising=False)
    monkeypatch.delenv("BLACKWELL_TURBO_MODELOPT_FP8_MIN_DIM", raising=False)
    lh.register_linear_hooks()

    fp8_proc = registered[
        "sglang.srt.layers.quantization.modelopt_quant.ModelOptFp8LinearMethod.process_weights_after_loading"
    ]
    fp8_apply = registered[
        "sglang.srt.layers.quantization.modelopt_quant.ModelOptFp8LinearMethod.apply"
    ]

    warmup_args: List[Dict[str, Any]] = []
    gemm_calls: List[tuple] = []
    fake_fp8_mod = types.SimpleNamespace(
        SCALE_MODE_PER_TENSOR_OR_CHANNEL=0,
        warmup_fp8_scratch=lambda dev, **kw: warmup_args.append(kw),
        get_fp8_scratch=lambda dev, m, n, k: {"partials": torch.empty(4 * m * n, dtype=torch.float32)},
        fp8_swapab_gemm=lambda q, asc, w, wsc, scale_mode=0, partials=None: (
            gemm_calls.append((tuple(q.shape), tuple(w.shape), scale_mode))
            or torch.zeros((int(q.shape[0]), int(w.shape[0])), dtype=torch.bfloat16)
        ),
    )

    # Cascade-3 shared-expert dimensions: N=3712, K=2688.
    w_raw = torch.zeros((3712, 2688), dtype=torch.uint8)
    layer = types.SimpleNamespace(
        weight=_cu(w_raw.clone()),
        weight_scale=_cu(torch.tensor([0.25], dtype=torch.float32)),
        input_scale=_cu(torch.tensor(0.5, dtype=torch.float32)),
        output_size_per_partition=3712,
        input_size_per_partition=2688,
    )
    method = types.SimpleNamespace(use_marlin=False)

    def _orig_proc(self_m, lyr):
        lyr.weight = lyr.weight.t()

    with patch.object(lh, "is_sm120_device", return_value=True):
        with patch.object(lh, "_try_import_v03_op", side_effect=lambda m: fake_fp8_mod if m == "fp8" else None):
            with patch.object(lh, "_warmup_worker_v03_ops", return_value=None):
                fp8_proc(_orig_proc, method, layer)

    assert layer._bw_fp8_pt_ok is True
    assert layer._bw_fp8_pt_max_m == 16
    assert warmup_args == [{"max_m": 16, "max_k": 4096, "max_n": 4096}]

    # High-M batch_c16 verify (M=256) MUST exit immediately without touching deterministic/CUDA/op lookups!
    x_256 = _cu(torch.randn((256, 2688), dtype=torch.bfloat16))
    with patch.object(lh, "_is_sglang_deterministic_enabled", side_effect=AssertionError("must skip before det check")):
        with patch.object(lh, "is_sm120_device", side_effect=AssertionError("must skip before sm120 check")):
            with patch.object(lh, "_has_native_op", side_effect=AssertionError("must skip before op check")):
                assert fp8_apply(lambda *a: "stock_fp8", method, layer, x_256) == "stock_fp8"

    # c=1 K_draft=16 verify (M=16) dispatches Swap-AB cleanly!
    x_16 = _cu(torch.randn((16, 2688), dtype=torch.bfloat16))
    with patch.object(lh, "_is_sglang_deterministic_enabled", return_value=False):
        with patch.object(lh, "_has_native_op", return_value=True):
            out16 = fp8_apply(lambda *a: "stock_fp8", method, layer, x_16)
    assert tuple(out16.shape) == (16, 3712)
    assert gemm_calls == [((16, 2688), (3712, 2688), 0)]


def test_sm120_fp8_swapab_wave_exact_splitk_cost_model() -> None:
    """Verify wave-exact Split-K math on RTX PRO 6000 (188 SMs) and RTX 5090 (170 SMs)."""
    big_partials = 4 * 64 * 32768
    # Cascade-3 [3712, 2688]: grid_x=58, num_k128=21 -> SK=3 (174 CTAs, 1 wave, 7 K-tiles/SM) beats SK=4 (232 CTAs, 2 waves)!
    assert _select_split_k_mirror(3712 // 64, 2688 // 128, big_partials, 16, 3712, 188) == 3
    assert _select_split_k_mirror(3712 // 64, 2688 // 128, big_partials, 8, 3712, 188) == 3
    # Cascade-3 [2688, 3712]: grid_x=42, num_k128=29 -> SK=4 (168 <= 188 CTAs, 1 wave, 8 K-tiles/SM).
    assert _select_split_k_mirror(2688 // 64, 3712 // 128, big_partials, 16, 2688, 188) == 4
    # Qwen3.8 [5120, 5120]: grid_x=80, num_k128=40 -> SK=2 (160 <= 188 CTAs) beats SK=4 (320 CTAs, 2x reduce traffic).
    assert _select_split_k_mirror(5120 // 64, 5120 // 128, big_partials, 4, 5120, 188) == 2
    # RTX 5090 (170 SMs) [3712, 2688]: grid_x=58 -> SK=2 (116 <= 170) avoids 174 > 170 2-wave spill.
    assert _select_split_k_mirror(3712 // 64, 2688 // 128, big_partials, 16, 3712, 170) == 2
    # Insufficient partials falls back cleanly to SK=1.
    assert _select_split_k_mirror(58, 21, 16 * 3712, 16, 3712, 188) == 1


def test_sm120_fp8_swapab_cuh_static_contracts() -> None:
    """Verify sm120_fp8_swapab.cuh uses coalesced SMEM epilogue, wave-exact Split-K, and safe constexpr."""
    cuh_path = REPO_ROOT / "csrc" / "kernels" / "sm120_fp8_swapab.cuh"
    if not cuh_path.is_file():
        pytest.skip("csrc/ unavailable in clean-wheel test")
    src = cuh_path.read_text(encoding="utf-8")
    assert "\u2014" not in src
    assert "union SmemLayout" in src
    assert "alignas(16) float epi[M_TILE][64];" in src
    assert "if constexpr (SCALE_MODE == 2)" in src
    assert "*reinterpret_cast<float4*>(partials + sk_base" in src
    assert "const uint32_t waves = (grid_x * sk + sm_count - 1u) / sm_count;" in src
    no_comments = re.sub(r"//.*", "", src)
    no_strings = re.sub(r'"(?:\\.|[^"\\])*"', '""', no_comments)
    assert no_strings.count("{") == no_strings.count("}")


# ============================================================================
# 3. Zero-Overlay FP8 Prefill Attention (Global & SWA, Ragged & Paged)
# ============================================================================
def test_zero_overlay_fp8_prefill_attn_hooks_global_and_swa(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify attn_hooks zero-overlay fp8_prefill_attn wiring across FlashInferAttnBackend."""
    from blackwell_turbo.integrations.sglang import attn_hooks as ah

    registered: Dict[str, Any] = {}

    class _HT:
        AFTER = "AFTER"
        AROUND = "AROUND"

    class _HR:
        @staticmethod
        def register(target, fn, hook_type, required=False):
            registered[target] = fn

    class _AttnType:
        DECODER = "DECODER"
        ENCODER_ONLY = "ENCODER_ONLY"

    fake_hr = types.ModuleType("sglang.srt.plugins.hook_registry")
    fake_hr.HookRegistry = _HR
    fake_hr.HookType = _HT
    fake_ra = types.ModuleType("sglang.srt.layers.radix_attention")
    fake_ra.AttentionType = _AttnType
    fake_fi = types.ModuleType("sglang.srt.layers.attention.flashinfer_backend")
    fake_fi.KVWriteLoc = types.SimpleNamespace(for_layer=lambda *a, **kw: ("loc", a, kw))
    fake_fi.window_write_locs = lambda *a, **kw: "win_loc"

    for mname in (
        "sglang",
        "sglang.srt",
        "sglang.srt.plugins",
        "sglang.srt.layers",
        "sglang.srt.layers.attention",
    ):
        monkeypatch.setitem(sys.modules, mname, types.ModuleType(mname))
    monkeypatch.setitem(sys.modules, "sglang.srt.plugins.hook_registry", fake_hr)
    monkeypatch.setitem(sys.modules, "sglang.srt.layers.radix_attention", fake_ra)
    monkeypatch.setitem(sys.modules, "sglang.srt.layers.attention.flashinfer_backend", fake_fi)

    # 1) Default BLACKWELL_TURBO_FP8_PREFILL=0 does NOT hook FlashInferAttnBackend (zero overhead!).
    monkeypatch.setenv("BLACKWELL_TURBO_FP8_PREFILL", "0")
    ah.register_attn_hooks()
    assert "sglang.srt.layers.attention.flashinfer_backend.FlashInferAttnBackend.forward_extend" not in registered

    # 2) BLACKWELL_TURBO_FP8_PREFILL=1 arms FlashInferAttnBackend even when self.device is absent (#154 Bug #1).
    registered.clear()
    monkeypatch.setenv("BLACKWELL_TURBO_FP8_PREFILL", "1")
    ah.register_attn_hooks()
    fi_init = registered["sglang.srt.layers.attention.flashinfer_backend.FlashInferAttnBackend.__init__"]
    fi_extend = registered["sglang.srt.layers.attention.flashinfer_backend.FlashInferAttnBackend.forward_extend"]

    # Backend intentionally has NO `self.device` attribute; device comes from model_runner arg.
    # Also place `req_to_token_pool` on `backend` (matching live SGLang FlashInferAttnBackend,
    # where `forward_batch` does NOT carry `req_to_token_pool`) and test evicted `-1` SWA slots.
    swa_map = torch.arange(4096, dtype=torch.int32)
    swa_map[:64] = -1  # First page evicted in SWA pool -> must stay -1 (NOT clamped to 0!)
    backend = types.SimpleNamespace(
        page_size=64,
        runner_ids=None,
        use_sliding_window_kv_pool=True,
        prefill_uses_dequant_workspace=False,
        token_to_kv_pool=types.SimpleNamespace(kv_layout="NHD"),
        req_to_token_pool=types.SimpleNamespace(
            req_to_token=torch.arange(2048, dtype=torch.int32).unsqueeze(0)
        ),
        qo_indptr=[torch.tensor([0, 1024], dtype=torch.int32)],
        _swa_kv_pool=types.SimpleNamespace(full_to_swa_index_mapping=swa_map),
        _kv_write_scales=lambda layer: (),
        _get_wrapper_idx=lambda layer: 0,
    )
    events: List[tuple] = []
    captured_bt: List[torch.Tensor] = []

    class _KVLayer:
        def store(self, layer, loc, k, v, *scales):
            events.append(("store", layer.layer_id))

    class _KVRead:
        def __init__(self, kv):
            self._kv = kv

        def kv(self):
            return self._kv

    k_pool = _cu(torch.zeros((1024 * 2, 2, 128), dtype=torch.bfloat16))
    v_pool = _cu(torch.zeros((1024 * 2, 2, 128), dtype=torch.bfloat16))

    class _KVLayers:
        def layer(self, lid):
            return _KVLayer()

        def read(self, lid):
            return _KVRead((k_pool, v_pool))

    backend.kv_layers = _KVLayers()

    runner = types.SimpleNamespace(device=torch.device("cuda:0"))
    with patch.object(ah, "is_sm120_device", return_value=True):
        with patch.object(ah, "_has_native_op", return_value=True):
            with patch.object(ah, "warmup_nvfp4_attn", return_value=True):
                fi_init(None, backend, runner)
    assert backend._bw_sm120_fp8_prefill_ok is True

    def _fake_fp8_prefill(q_3d, k_in, v_in, cu_q, cu_k, **kw):
        bt = kw.get("block_tables")
        if bt is not None:
            captured_bt.append(bt.clone())
        events.append(("fp8_prefill", kw.get("window_left"), bt is not None, kw.get("use_smooth_k")))
        return torch.zeros_like(q_3d)

    q_t = _cu(torch.randn((1024, 4 * 128), dtype=torch.bfloat16))
    k_t = _cu(torch.randn((1024, 2 * 128), dtype=torch.bfloat16))
    v_t = _cu(torch.randn((1024, 2 * 128), dtype=torch.bfloat16))
    fmode_ext = types.SimpleNamespace(is_target_verify=lambda: False, is_draft_extend_v2=lambda: False)

    # 2a) Ragged SWA (window_left=2047) extend_no_prefix=True -> fp8_prefill THEN store KV once!
    backend.forward_metadata = types.SimpleNamespace(
        use_ragged=True, extend_no_prefix=True, cp_wrapper=None, multi_item_params=None, swa_out_cache_loc=None
    )
    fb_rag = types.SimpleNamespace(
        forward_mode=fmode_ext,
        extend_seq_lens=torch.tensor([1024], dtype=torch.int32),
        extend_seq_lens_cpu=[1024],
    )
    layer_swa = types.SimpleNamespace(
        layer_id=0, head_dim=128, tp_q_head_num=4, tp_k_head_num=2, tp_v_head_num=2,
        sliding_window_size=2047, scaling=0.088, sinks=None, logit_cap=0.0,
        is_cross_attention=False, attn_type=_AttnType.DECODER,
    )
    with patch.object(ah, "can_run_fp8_prefill_attn", return_value=True):
        with patch.object(ah, "fp8_prefill_attn", side_effect=_fake_fp8_prefill):
            out_rag = fi_extend(lambda *a, **kw: "fallback", backend, q_t, k_t, v_t, layer_swa, fb_rag)
    assert tuple(out_rag.shape) == (1024, 512)
    assert events == [("fp8_prefill", 2047, False, True), ("store", 0)]

    # 2b) Paged two-stage radix-prefix SWA (extend_no_prefix=False) with `req_to_token_pool` ONLY on `backend`:
    # must store KV ONCE BEFORE paged fp8_prefill, enable smooth_k=True, and preserve `-1` evicted SWA page!
    events.clear()
    captured_bt.clear()
    backend.forward_metadata = types.SimpleNamespace(
        use_ragged=True, extend_no_prefix=False, cp_wrapper=None, multi_item_params=None, swa_out_cache_loc=None
    )
    fb_paged = types.SimpleNamespace(
        forward_mode=fmode_ext,
        extend_seq_lens=torch.tensor([1024], dtype=torch.int32),
        extend_seq_lens_cpu=[1024],
        seq_lens=torch.tensor([1036], dtype=torch.int32),
        seq_lens_cpu=[1036],
        req_pool_indices=torch.tensor([0], dtype=torch.int64),
    )
    with patch.object(ah, "can_run_fp8_prefill_attn", return_value=True):
        with patch.object(ah, "fp8_prefill_attn", side_effect=_fake_fp8_prefill):
            out_paged = fi_extend(lambda *a, **kw: "fallback", backend, q_t, k_t, v_t, layer_swa, fb_paged)
    assert tuple(out_paged.shape) == (1024, 512)
    assert events == [("store", 0), ("fp8_prefill", 2047, True, True)]
    assert len(captured_bt) == 1
    assert int(captured_bt[0][0, 0].item()) == -1
    assert int(captured_bt[0][0, 1].item()) == 1

    # 2c) Global layer paged (window_left=-1) enables smooth_k=True; softcap > 0 fails closed with zero store!
    events.clear()
    captured_bt.clear()
    layer_glob = types.SimpleNamespace(**{**layer_swa.__dict__, "layer_id": 3, "sliding_window_size": -1})
    with patch.object(ah, "can_run_fp8_prefill_attn", return_value=True):
        with patch.object(ah, "fp8_prefill_attn", side_effect=_fake_fp8_prefill):
            out_glob = fi_extend(lambda *a, **kw: "fallback", backend, q_t, k_t, v_t, layer_glob, fb_paged)
    assert tuple(out_glob.shape) == (1024, 512)
    assert events == [("store", 3), ("fp8_prefill", -1, True, True)]
    assert int(captured_bt[0][0, 0].item()) == 0
    assert int(captured_bt[0][0, 1].item()) == 1

    events.clear()
    layer_cap = types.SimpleNamespace(**{**layer_glob.__dict__, "logit_cap": 30.0})
    assert fi_extend(lambda *a, **kw: "fallback_cap", backend, q_t, k_t, v_t, layer_cap, fb_paged) == "fallback_cap"
    assert events == []

    # 2d) Active CUDA graph capture fails closed with zero store.
    events.clear()
    with patch.object(torch.cuda, "is_available", return_value=True):
        with patch.object(torch.cuda, "is_current_stream_capturing", return_value=True):
            assert fi_extend(lambda *a, **kw: "fallback_cg", backend, q_t, k_t, v_t, layer_glob, fb_paged) == "fallback_cg"
    assert events == []

    # 2e) Unified runner_ids.read_table path works without req_to_token_pool.
    events.clear()
    captured_bt.clear()
    fake_id_space = types.ModuleType("sglang.srt.mem_cache.kv.alloc.id_space")
    fake_id_space.IdSpaceKind = types.SimpleNamespace(FULL="FULL", SLIDING_WINDOW="SWA")
    monkeypatch.setitem(sys.modules, "sglang.srt.mem_cache.kv.alloc.id_space", fake_id_space)
    saved_req_pool = backend.req_to_token_pool
    backend.req_to_token_pool = None
    backend.runner_ids = types.SimpleNamespace(
        reads_are_translated=True,
        read_table=lambda iter_ids, kind, rows: types.SimpleNamespace(
            is_translated=True,
            ids=torch.full((rows, 32), 7 if kind == "SWA" else 3, dtype=torch.int32),
        ),
    )
    fb_unified = types.SimpleNamespace(**{**fb_paged.__dict__, "iteration_ids": "iter0"})
    with patch.object(ah, "can_run_fp8_prefill_attn", return_value=True):
        with patch.object(ah, "fp8_prefill_attn", side_effect=_fake_fp8_prefill):
            out_uni = fi_extend(lambda *a, **kw: "fallback", backend, q_t, k_t, v_t, layer_swa, fb_unified)
    assert tuple(out_uni.shape) == (1024, 512)
    assert events == [("store", 0), ("fp8_prefill", 2047, True, True)]
    assert int(captured_bt[0][0, 0].item()) == 7
    backend.req_to_token_pool = saved_req_pool
    backend.runner_ids = None

    # 2f) Overlay backend delegates immediately without shadowing.
    backend._sm120_fp8_prefill_enabled = True
    assert fi_extend(lambda *a, **kw: "overlay_ok", backend, q_t, k_t, v_t, layer_glob, fb_paged) == "overlay_ok"


# ============================================================================
# 4. Zero Boot Warnings AST Guard (Qwen3_5Model / Comments / Inheritance)
# ============================================================================
def test_ast_target_guard_zero_boot_warnings_qwen35_layout(tmp_path: Path) -> None:
    """AST guard must reject comments, strings, absent classes (Qwen3_5Model/TextModel),
    and classes lacking forward, while supporting cross-module inheritance with zero imports."""
    from blackwell_turbo.integrations.sglang import linear_hooks as lh
    from blackwell_turbo.integrations.sglang import mlp_hooks as mh

    pkg_root = tmp_path / "sgl_ast_site"
    models_dir = pkg_root / "sglang" / "srt" / "models"
    layers_dir = pkg_root / "sglang" / "srt" / "layers"
    models_dir.mkdir(parents=True)
    layers_dir.mkdir(parents=True)
    for p in (pkg_root / "sglang", pkg_root / "sglang" / "srt", models_dir, layers_dir):
        (p / "__init__.py").write_text("", encoding="utf-8")

    # Mirror live lmsysorg/sglang qwen3_5.py where Qwen3_5Model / Qwen3_5TextModel are NOT defined,
    # even if mentioned in comments/strings or TYPE_CHECKING, and Qwen3_5MLP inherits from Qwen3MLP.
    (models_dir / "qwen3.py").write_text(
        "raise RuntimeError('must not import')\n"
        "class Qwen3MLP:\n"
        "    def forward(self, x): pass\n",
        encoding="utf-8",
    )
    (models_dir / "qwen3_5.py").write_text(
        "raise RuntimeError('must not import')\n"
        "from typing import TYPE_CHECKING\n"
        "from .qwen3 import Qwen3MLP\n"
        "# Note: Qwen3_5Model and Qwen3_5TextModel are historical aliases\n"
        "DOC = 'Qwen3_5Model Qwen3_5TextModel'\n"
        "if TYPE_CHECKING:\n"
        "    class Qwen3_5TextModel:\n"
        "        def forward(self, x): pass\n"
        "class Qwen3_5EmptyConfig:\n"
        "    pass\n"
        "class Qwen3_5MLP(Qwen3MLP):\n"
        "    pass\n"
        "class Qwen3_5ForCausalLM:\n"
        "    def forward(self, x): pass\n",
        encoding="utf-8",
    )

    saved = {k: sys.modules.pop(k) for k in list(sys.modules) if k == "sglang" or k.startswith("sglang.")}
    sys.path.insert(0, str(pkg_root))
    importlib.invalidate_caches()
    try:
        # Comments, strings, and TYPE_CHECKING-only classes MUST return False (0 boot warnings!).
        assert mh._should_register_sglang_target("sglang.srt.models.qwen3_5.Qwen3_5Model.forward") is False
        assert mh._should_register_sglang_target("sglang.srt.models.qwen3_5.Qwen3_5TextModel.forward") is False
        assert mh._should_register_sglang_target("sglang.srt.models.qwen3_5.Qwen3_5EmptyConfig.forward") is False
        # Inherited forward across relative import resolves cleanly via AST -> True!
        assert mh._should_register_sglang_target("sglang.srt.models.qwen3_5.Qwen3_5MLP.forward") is True
        assert mh._should_register_sglang_target("sglang.srt.models.qwen3_5.Qwen3_5ForCausalLM.forward") is True
        assert lh._should_register_sglang_target("sglang.srt.models.qwen3_5.Qwen3_5Model.forward") is False
        assert lh._should_register_sglang_target("sglang.srt.models.qwen3_5.Qwen3_5ForCausalLM.forward") is True
        # Strictly zero pre-fork imports occurred!
        assert "sglang.srt.models.qwen3_5" not in sys.modules
        assert "sglang.srt.models.qwen3" not in sys.modules
    finally:
        sys.path.remove(str(pkg_root))
        for k in list(sys.modules):
            if k == "sglang" or k.startswith("sglang."):
                sys.modules.pop(k, None)
        sys.modules.update(saved)
        importlib.invalidate_caches()


# ============================================================================
# 5. CSV-Decode & EC-Screen Audit (SGLang & vLLM) + Qwen3.8 Zero-Overhead Exits
# ============================================================================
def test_csv_decode_and_ec_screen_audit_sglang_and_vllm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify CSV-Decode & EC-Screen enforce bias/vocab/M guards, reuse scratch, and add zero skip overhead."""
    from blackwell_turbo.integrations.sglang import linear_hooks as lh
    from blackwell_turbo.integrations.vllm import linear_kernel as vlk

    seen_scratches: List[Any] = []
    fake_scr = types.SimpleNamespace(
        is_csv_decode_eligible=lambda m, v, h, c: 1 <= m <= 64 and h % 32 == 0,
        csv_decode_lmhead=lambda x, w, cen, rad, off, oid, **kw: (
            seen_scratches.append(kw.get("scratch"))
            or {"out_token": torch.full((int(x.shape[0]),), 7, dtype=torch.int32)}
        ),
        is_ec_screen_eligible=lambda m, v, h: 1 <= m <= 4,
        ec_screen_lmhead=lambda *a: {"out_token": torch.full((int(a[0].shape[0]),), 9, dtype=torch.int32)},
    )

    lm_head = types.SimpleNamespace(
        bias=None,
        weight=torch.zeros((256, 128), dtype=torch.bfloat16),
        _bw_csv_w_reordered=torch.zeros((256, 128), dtype=torch.bfloat16),
        _bw_csv_centroids=torch.zeros((8, 128), dtype=torch.bfloat16),
        _bw_csv_radii=torch.ones((8,), dtype=torch.float32),
        _bw_csv_offsets=torch.arange(9, dtype=torch.int32) * 32,
        _bw_csv_orig_ids=torch.arange(256, dtype=torch.int32),
        _bw_csv_is_nvfp4=False,
    )
    h4 = torch.randn((4, 128), dtype=torch.bfloat16)
    h16 = torch.randn((16, 128), dtype=torch.bfloat16)

    # Default OFF: zero op import attempted!
    monkeypatch.delenv("BLACKWELL_TURBO_SCREENED_LMHEAD", raising=False)
    with patch.object(lh, "_try_import_v03_op", side_effect=AssertionError("must not import when off")):
        assert lh.apply_vocab_topk_or_screened_lmhead(h4, lm_head_module=lm_head) is None
    with patch.object(vlk, "_try_import_v03_op", side_effect=AssertionError("must not import when off")):
        assert vlk.apply_vllm_vocab_topk_or_screened(h4, lm_head_module=lm_head) is None

    # CSV-Decode enabled (M <= 8): dispatches and reuses identical scratch dict on repeat calls!
    monkeypatch.setenv("BLACKWELL_TURBO_SCREENED_LMHEAD", "csv_decode")
    with patch.object(lh, "_has_native_op", return_value=True):
        with patch.object(lh, "_try_import_v03_op", side_effect=lambda m: fake_scr if m == "screened_lmhead" else None):
            r1 = lh.apply_vocab_topk_or_screened_lmhead(h4, lm_head_module=lm_head, max_vocab_size=256)
            r2 = lh.apply_vocab_topk_or_screened_lmhead(h4, lm_head_module=lm_head, max_vocab_size=256)
            assert r1 is not None and r2 is not None
            assert len(seen_scratches) == 2 and seen_scratches[0] is seen_scratches[1]
            # Fails closed on M > 8, padded vocab > max_vocab_size, and non-None bias!
            assert lh.apply_vocab_topk_or_screened_lmhead(h16, lm_head_module=lm_head) is None
            assert lh.apply_vocab_topk_or_screened_lmhead(h4, lm_head_module=lm_head, max_vocab_size=200) is None
            lm_head.bias = torch.zeros(256)
            assert lh.apply_vocab_topk_or_screened_lmhead(h4, lm_head_module=lm_head) is None
            lm_head.bias = None

    # Same contract in vLLM helper (including "csv" alias and "1" -> ec_screen).
    seen_scratches.clear()
    monkeypatch.setenv("BLACKWELL_TURBO_SCREENED_LMHEAD", "csv")
    assert vlk._screened_lmhead_mode() == "csv_decode"
    with patch.object(vlk, "_has_native_op", return_value=True):
        with patch.object(vlk, "_try_import_v03_op", side_effect=lambda m: fake_scr if m == "screened_lmhead" else None):
            vr1 = vlk.apply_vllm_vocab_topk_or_screened(h4, lm_head_module=lm_head)
            vr2 = vlk.apply_vllm_vocab_topk_or_screened(h4, lm_head_module=lm_head)
            assert vr1 is not None and vr2 is not None
            assert len(seen_scratches) == 2 and seen_scratches[0] is seen_scratches[1]
            assert vlk.apply_vllm_vocab_topk_or_screened(h16, lm_head_module=lm_head) is None
    monkeypatch.setenv("BLACKWELL_TURBO_SCREENED_LMHEAD", "1")
    assert vlk._screened_lmhead_mode() == "ec_screen"


def test_qwen38_decode_zero_overhead_fast_exits(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Qwen3.8-27B decode steps skip Sparse L=last, non-softcap LogitsProcessor, and global SWA check immediately."""
    from blackwell_turbo.integrations.sglang import attn_hooks as ah
    from blackwell_turbo.integrations.sglang import linear_hooks as lh
    from blackwell_turbo.integrations.sglang import mlp_hooks as mh

    # 1) Sparse L=last exits decode steps before _flag or _is_sparse_last_layer_struct_safe!
    fb_dec = types.SimpleNamespace(forward_mode=types.SimpleNamespace(is_extend=lambda: False))
    with patch.object(mh, "_flag", side_effect=AssertionError("decode must exit before _flag")):
        with patch.object(
            mh, "_is_sparse_last_layer_struct_safe", side_effect=AssertionError("decode must exit before struct check")
        ):
            out = mh._around_model_forward_sparse_last(
                lambda *a, **kw: "decode_ok", object(), torch.zeros(4, dtype=torch.int64), torch.zeros(4), fb_dec
            )
    assert out == "decode_ok"

    # 2) Global FP8 KV decode (window_left=-1, kv_cache_sf=None) exits before can_run_bf16_swa_attn!
    registered: Dict[str, Any] = {}

    class _HT:
        AFTER = "AFTER"
        AROUND = "AROUND"

    class _HR:
        @staticmethod
        def register(target, fn, hook_type, required=False):
            registered[target] = fn

    fake_hr = types.ModuleType("sglang.srt.plugins.hook_registry")
    fake_hr.HookRegistry = _HR
    fake_hr.HookType = _HT
    for mname in ("sglang", "sglang.srt", "sglang.srt.plugins"):
        monkeypatch.setitem(sys.modules, mname, types.ModuleType(mname))
    monkeypatch.setitem(sys.modules, "sglang.srt.plugins.hook_registry", fake_hr)

    monkeypatch.setenv("BLACKWELL_TURBO_FP8_PREFILL", "0")
    ah.register_attn_hooks()
    around_fixed = registered[
        "sglang.srt.layers.attention.trtllm_mha_backend.TRTLLMHAAttnBackend._run_fixed_q_len_decode"
    ]
    bk = types.SimpleNamespace(_bw_sm120_nvfp4_attn_ok=True, is_xqa_impl=True, q_data_type=torch.bfloat16)
    kv_fp8 = (torch.zeros((2, 4, 16, 256), dtype=torch.uint8), torch.zeros((2, 4, 16, 256), dtype=torch.uint8))
    with patch.object(ah, "can_run_bf16_swa_attn", side_effect=AssertionError("global layer must skip SWA check")):
        res = around_fixed(
            lambda *a, **kw: "orig_fp8_kv",
            bk,
            torch.zeros((4, 24, 256), dtype=torch.bfloat16),
            kv_fp8,
            torch.zeros((1, 2), dtype=torch.int32),
            torch.tensor([16], dtype=torch.int32),
            bmm1_scale=1.0,
            bmm2_scale=1.0,
            window_left=-1,
            sinks=None,
            q_len_per_req=4,
            kv_cache_sf=None,
        )
    assert res == "orig_fp8_kv"

    # 3) Non-softcap LogitsProcessor (Qwen3.8-27B) exits before is_sm120_device!
    lh.register_linear_hooks()
    lp_around = registered["sglang.srt.layers.logits_processor.LogitsProcessor.forward"]
    monkeypatch.delenv("BLACKWELL_TURBO_SCREENED_LMHEAD", raising=False)
    lp_self = types.SimpleNamespace(soft_cap=0.0, config=types.SimpleNamespace(final_logit_softcapping=0.0))
    with patch.object(lh, "is_sm120_device", side_effect=AssertionError("non-softcap must skip sm120 check")):
        out_lp = lp_around(
            lambda *a, **kw: "orig_lp",
            lp_self,
            torch.zeros(4, dtype=torch.int64),
            _cu(torch.randn((4, 5120), dtype=torch.bfloat16)),
            types.SimpleNamespace(),
            types.SimpleNamespace(),
        )
    assert out_lp == "orig_lp"
