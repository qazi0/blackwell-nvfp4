"""Tests for v0.3 prefill GEMM/norm/quant fusion, decode inter-layer norm fusion,
batched CSV-Decode screened lm_head, and scripts/serve.sh single-pass prefill defaults.

Clean-wheel safe: source-tree checks skip gracefully when csrc/, sglang_overlays/,
or scripts/ are not present in an isolated wheel test environment.
"""

from __future__ import annotations

import importlib.util
import math
import os
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
CUBLASLT_CU = REPO_ROOT / "csrc" / "bindings" / "cublaslt_nvfp4.cu"
SCREENED_CUH = REPO_ROOT / "csrc" / "kernels" / "sm120_screened_lmhead.cuh"
CUBLASLT_PY = REPO_ROOT / "python" / "blackwell_turbo" / "ops" / "cublaslt_nvfp4.py"
SCREENED_PY = REPO_ROOT / "python" / "blackwell_turbo" / "ops" / "screened_lmhead.py"
MUSE_GLIMMER_PY = REPO_ROOT / "sglang_overlays" / "python" / "muse_glimmer.py"
MODELOPT_QUANT_PY = REPO_ROOT / "sglang_overlays" / "python" / "modelopt_quant.py"
SERVE_SH = REPO_ROOT / "scripts" / "serve.sh"

_HAS_CUDA = torch.cuda.is_available()
_IS_SM120 = False
if _HAS_CUDA:
    try:
        major, _minor = torch.cuda.get_device_capability()
        _IS_SM120 = major >= 12
    except Exception:
        _IS_SM120 = False


def _has_native_op(name: str) -> bool:
    op_ns = getattr(getattr(torch, "ops", None), "blackwell_turbo", None)
    return op_ns is not None and hasattr(op_ns, name)


def _rmsnorm_ref(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    return (xf * rms * w.float()).to(torch.bfloat16)


def _unswizzle_sf_128x4(sf_swiz: torch.Tensor, rows: int, k_sf: int) -> torch.Tensor:
    """Invert SM120a 128x4 scale factor swizzle back to [rows, k_sf] uint8."""
    flat = sf_swiz.reshape(-1).cpu()
    k_sf_pad = ((k_sf + 3) // 4) * 4
    k_tiles = k_sf_pad // 4
    out = torch.empty((rows, k_sf), dtype=torch.uint8)
    for r in range(rows):
        r_tile = r // 128
        r_in = r % 128
        sub_row = r_in % 32
        sub_grp = r_in // 32
        for c in range(k_sf):
            c_tile = c // 4
            c_in = c % 4
            tile_idx = r_tile * k_tiles + c_tile
            off = tile_idx * 512 + sub_row * 16 + sub_grp * 4 + c_in
            out[r, c] = flat[off]
    return out


def _quantize_bf16_to_nvfp4_rowmajor(x: torch.Tensor):
    """Reference NVFP4 quantization returning row-major w_fp4 [V, H//2], w_sf [V, H//16], w_global_scale [1]."""
    from blackwell_turbo.ops.screened_lmhead import build_ec_screen_tables_torch

    tbl = build_ec_screen_tables_torch(x.to(torch.bfloat16))
    return tbl["w_fp4"], tbl["w_sf"], tbl["w_global_scale"]


def _load_muse_glimmer_module_with_stubs(monkeypatch):
    """Import sglang_overlays/python/muse_glimmer.py cleanly on CPU without sglang installed."""
    if not MUSE_GLIMMER_PY.is_file():
        pytest.skip("sglang_overlays/python/muse_glimmer.py not present")

    fake_modules = {}

    def _ensure_pkg(name: str):
        parts = name.split(".")
        cur = ""
        for p in parts:
            cur = f"{cur}.{p}" if cur else p
            if cur not in sys.modules and cur not in fake_modules:
                mod = types.ModuleType(cur)
                mod.__path__ = []
                fake_modules[cur] = mod
        return fake_modules.get(name, sys.modules.get(name))

    class _DummyMod(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()

        def forward(self, *args, **kwargs):
            return args[0] if args else None

    class _DummyLogitsOutput:
        def __init__(self, next_token_logits=None, hidden_states=None):
            self.next_token_logits = next_token_logits
            self.hidden_states = hidden_states

    # Stub minimal transformers + sglang modules only if missing.
    if "transformers" not in sys.modules:
        tf_act = _ensure_pkg("transformers.activations")
        tf_act.ACT2FN = {"silu": F.silu, "gelu": F.gelu}
        tf_vis = _ensure_pkg("transformers.vision_utils")
        tf_vis.get_vision_cu_seqlens = lambda *a, **k: None
        tf_vis.get_vision_position_ids = lambda *a, **k: None
        tf_vis.get_vision_window_index = lambda *a, **k: (None, None)

    for mod_name, attrs in (
        ("sglang.srt.layers.activation", {"SiluAndMul": _DummyMod}),
        (
            "sglang.srt.layers.attention.vision",
            {
                "VisionAttention": _DummyMod,
                "VisionAttentionMetadata": object,
                "prepare_vision_attention_metadata": lambda *a, **k: None,
            },
        ),
        ("sglang.srt.layers.layernorm", {"RMSNorm": _DummyMod}),
        (
            "sglang.srt.layers.linear",
            {
                "ColumnParallelLinear": _DummyMod,
                "MergedColumnParallelLinear": _DummyMod,
                "QKVParallelLinear": _DummyMod,
                "ReplicatedLinear": _DummyMod,
                "RowParallelLinear": _DummyMod,
            },
        ),
        (
            "sglang.srt.layers.logits_processor",
            {"LogitsProcessor": _DummyMod, "LogitsProcessorOutput": _DummyLogitsOutput},
        ),
        ("sglang.srt.layers.qk_norm", {"apply_qk_norm": lambda q, k, **kw: (q, k)}),
        ("sglang.srt.layers.quantization.base_config", {"QuantizationConfig": object}),
        ("sglang.srt.layers.radix_attention", {"RadixAttention": _DummyMod}),
        ("sglang.srt.layers.rotary_embedding", {"get_rope": lambda *a, **k: None}),
        ("sglang.srt.layers.utils.common", {"add_prefix": lambda name, pfx: f"{pfx}.{name}" if pfx else name}),
        (
            "sglang.srt.layers.vocab_parallel_embedding",
            {"ParallelLMHead": _DummyMod, "VocabParallelEmbedding": _DummyMod},
        ),
        (
            "sglang.srt.managers.mm_utils",
            {"general_mm_embed_routine": lambda **k: None, "pad_mm_tokens": lambda x, _: x},
        ),
        (
            "sglang.srt.managers.req_types",
            {"MultimodalDataItem": object, "MultimodalInputs": object},
        ),
        ("sglang.srt.model_executor.forward_batch_info", {"ForwardBatch": object}),
        (
            "sglang.srt.model_loader.auto_loader",
            {"WeightsMapper": type("WeightsMapper", (), {"__init__": lambda self, **k: None, "apply_list": lambda self, xs: xs})},
        ),
        (
            "sglang.srt.model_loader.weight_utils",
            {"default_weight_loader": lambda p, w: None, "maybe_remap_kv_scale_name": lambda n, d: n},
        ),
        ("sglang.srt.models.utils", {"permute_inv": lambda x: x}),
        (
            "sglang.srt.runtime_context",
            {"get_parallel": lambda: SimpleNamespace(tp_size=1)},
        ),
        ("sglang.srt.utils", {"is_cpu": lambda: False, "is_cuda": lambda: False}),
    ):
        if mod_name not in sys.modules:
            m = _ensure_pkg(mod_name)
            for k, v in attrs.items():
                setattr(m, k, v)

    for name, mod in fake_modules.items():
        monkeypatch.setitem(sys.modules, name, mod)

    spec = importlib.util.spec_from_file_location("_test_muse_glimmer_mod", MUSE_GLIMMER_PY)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ============================================================================
# 1. Source & Contract Guard Tests (Clean-Wheel Safe)
# ============================================================================
def test_cublaslt_nvfp4_cu_prefill_fusion_and_autotune_contracts():
    if not CUBLASLT_CU.is_file():
        pytest.skip("csrc/bindings/cublaslt_nvfp4.cu not present in isolated wheel run")
    src = CUBLASLT_CU.read_text(encoding="utf-8")
    for token in (
        "BLACKWELL_TURBO_CUBLASLT_AUTOTUNE",
        "bucket_algo_cache",
        "cublasLtMatmulAlgoCheck",
        "fast_silu_mul",
        "ld_global_256b_evict_first",
        "store_sf_128x4_coalesced4",
        "sm120_swiglu_to_nvfp4_swizzled_kernel<false, true>",
        "fused_postnorm_add_rmsnorm_fp4_quant",
        "fused_postnorm_add",
        "fused_postnorm_add_rmsnorm_dyn_fp4_quant",
        "fused_sigmoid_mul_dyn_fp4_quant",
        "get_prefill_dyn_amax_scratch",
        "sm120_nvfp4_embedding_gather_kernel",
        "nvfp4_embedding_gather",
    ):
        assert token in src, f"Missing expected symbol/token {token!r} in cublaslt_nvfp4.cu"
    assert "\u2014" not in src and "\u2013" not in src


def test_screened_lmhead_cuh_batched_union_cluster_contract():
    if not SCREENED_CUH.is_file():
        pytest.skip("csrc/kernels/sm120_screened_lmhead.cuh not present in isolated wheel run")
    src = SCREENED_CUH.read_text(encoding="utf-8")
    assert "sm120_csv_exact_survivors_batched_kernel" in src
    assert "sm120_csv_exact_survivors_kernel" in src
    assert "s_act_tokmask" in src
    assert "const uint32_t target_ctas = (376u + M - 1u) / M;" in src
    assert "if (M == 1u)" in src
    assert "\u2014" not in src and "\u2013" not in src


def test_cublaslt_nvfp4_py_exports_and_zero_zeros():
    from blackwell_turbo.ops import cublaslt_nvfp4 as clt

    for name in (
        "can_run_fused_postnorm_add_rmsnorm_fp4_quant",
        "fused_postnorm_add_rmsnorm_fp4_quant",
        "can_run_fused_postnorm_add",
        "fused_postnorm_add",
        "can_run_fused_postnorm_add_rmsnorm_dyn_fp4_quant",
        "fused_postnorm_add_rmsnorm_dyn_fp4_quant",
        "can_run_fused_sigmoid_mul_dyn_fp4_quant",
        "fused_sigmoid_mul_dyn_fp4_quant",
        "can_run_nvfp4_embedding_gather",
        "nvfp4_embedding_gather",
    ):
        assert callable(getattr(clt, name, None)), f"Missing {name} in cublaslt_nvfp4.py"
    if CUBLASLT_PY.is_file():
        src = CUBLASLT_PY.read_text(encoding="utf-8")
        assert "torch.zeros(" not in src, "cublaslt_nvfp4.py must contain zero torch.zeros calls"
        assert "\u2014" not in src and "\u2013" not in src


def test_serve_sh_single_pass_prefill_and_syntax():
    if not SERVE_SH.is_file():
        pytest.skip("scripts/serve.sh not present in isolated wheel run")
    src = SERVE_SH.read_text(encoding="utf-8")
    assert "\u2014" not in src and "\u2013" not in src

    res = subprocess.run(["bash", "-n", str(SERVE_SH)], capture_output=True, text=True)
    assert res.returncode == 0, f"bash -n scripts/serve.sh failed: {res.stderr}"

    # 96 GB GPU defaults to 32768 single-pass chunked prefill; 32 GB GPU stays 8192.
    assert 'CHUNKED_PREFILL_SIZE="${CHUNKED_PREFILL_SIZE:-32768}"' in src
    assert 'CHUNKED_PREFILL_SIZE="${CHUNKED_PREFILL_SIZE:-8192}"' in src
    assert 'MAX_PREFILL_TOKENS="${MAX_PREFILL_TOKENS:-32768}"' in src
    assert "--chunked-prefill-size" in src
    assert "--max-prefill-tokens" in src
    assert "--enable-cache-report" in src
    assert '-e "BLACKWELL_TURBO_FP8_PREFILL=${BLACKWELL_TURBO_FP8_PREFILL:-1}"' in src
    assert '-e "BLACKWELL_TURBO_CUBLASLT_AUTOTUNE=${BLACKWELL_TURBO_CUBLASLT_AUTOTUNE:-1}"' in src
    assert '-e "BLACKWELL_TURBO_FUSED_PREFILL_NORM=${BLACKWELL_TURBO_FUSED_PREFILL_NORM:-1}"' in src
    assert (
        '-e "BLACKWELL_TURBO_INTERLAYER_NORM_FUSION=${BLACKWELL_TURBO_INTERLAYER_NORM_FUSION:-1}"'
        in src
    )
    # Default PyTorch caching allocator on 96 GB GPUs; expandable_segments only for 32 GB GPUs.
    assert '-e "PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"' not in src
    assert 'elif [ "${IS_32GB_GPU}" = "1" ]; then\n  DOCKER_ARGS+=(-e "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True")' in src
    # 96 GB OOM-safe MEM_FRACTION defaults for single-pass 32K prefill (#213).
    assert 'if [ "${PRESET}" = "muse-turbo" ]; then\n      DEFAULT_MEM_FRACTION="0.65"\n    else\n      DEFAULT_MEM_FRACTION="0.68"\n    fi' in src
    assert 'DEFAULT_MEM_FRACTION="0.62"' in src
    assert 'DEFAULT_MEM_FRACTION="0.78"' in src
    # RadixAttention must remain enabled by default (disable flag only opt-in).
    assert 'DISABLE_RADIX_CACHE="${SM120_DISABLE_RADIX_CACHE:-0}"' in src


def test_modelopt_quant_prewarm_and_screened_lmhead_hooks():
    if not MODELOPT_QUANT_PY.is_file():
        pytest.skip("sglang_overlays/python/modelopt_quant.py not present")
    src = MODELOPT_QUANT_PY.read_text(encoding="utf-8")
    assert "m_buckets=(512, 4096, 8192, 16384, 32768)" in src
    assert "BLACKWELL_TURBO_SCREENED_LMHEAD" in src
    assert "build_csv_clusters_torch" in src
    assert "nvfp4_embedding_gather" in src
    assert "\u2014" not in src


# ============================================================================
# 2. CPU PyTorch Screened lm_head Builder & Bit-Exact Reference Parity Tests
# ============================================================================
def test_build_csv_clusters_torch_bf16_bit_exact_argmax():
    from blackwell_turbo.ops.screened_lmhead import (
        CsvClusterTables,
        build_csv_clusters_torch,
        csv_decode_exact_argmax_ref,
    )

    torch.manual_seed(1234)
    V, H, C, M = 192, 128, 12, 10
    w_exact = torch.randn((V, H), dtype=torch.bfloat16) * 0.5
    # Inject near-identical rows and outlier rows to stress cluster radius certification.
    w_exact[5] = w_exact[4]
    w_exact[17] = w_exact[17] * 3.0

    tbl = build_csv_clusters_torch(w_exact, num_clusters=C, iters=6, is_nvfp4=False)
    assert tbl["w_reordered"].shape == (V, H)
    assert tbl["centroids"].shape == (C, H)
    assert tbl["cluster_radii"].shape == (C,)
    assert tbl["cluster_offsets"].shape == (C + 1,)
    assert int(tbl["cluster_offsets"][-1].item()) == V
    assert tbl["orig_to_reordered"].shape == (V,)

    # Verify inverse permutation integrity: cluster_orig_ids[orig_to_reordered[i]] == i.
    orig_ids = tbl["cluster_orig_ids"]
    inv = tbl["orig_to_reordered"]
    assert torch.equal(orig_ids[inv.long()], torch.arange(V, dtype=torch.int32))

    # Convert to pure-Python CsvClusterTables and verify 100% bit-exact argmax parity.
    py_tbl = CsvClusterTables(
        w_reordered=tbl["w_reordered"].float().tolist(),
        centroids=tbl["centroids"].float().tolist(),
        cluster_radii=tbl["cluster_radii"].float().tolist(),
        cluster_offsets=tbl["cluster_offsets"].int().tolist(),
        cluster_orig_ids=tbl["cluster_orig_ids"].int().tolist(),
        orig_to_reordered=tbl["orig_to_reordered"].int().tolist(),
    )

    x = torch.randn((M, H), dtype=torch.bfloat16)
    dense_logits = x.float() @ w_exact.float().T
    dense_argmax = torch.argmax(dense_logits, dim=-1).tolist()

    for i in range(M):
        seed_orig = [dense_argmax[i]] if (i % 2 == 0) else [0]
        tok, logit, n_act = csv_decode_exact_argmax_ref(
            x[i].float().tolist(), py_tbl, seed_orig_ids=seed_orig
        )
        assert tok == dense_argmax[i], f"row {i}: CSV tok {tok} != dense {dense_argmax[i]}"
        assert math.isclose(logit, float(dense_logits[i, tok].item()), rel_tol=1e-5, abs_tol=1e-4)
        assert 0 <= n_act <= C


def test_build_csv_clusters_torch_nvfp4_bit_exact_argmax():
    from blackwell_turbo.ops.screened_lmhead import (
        CsvClusterTables,
        build_csv_clusters_torch,
        csv_decode_exact_argmax_ref,
        dequant_nvfp4_rows_torch,
    )

    torch.manual_seed(2026)
    V, H, C, M = 160, 128, 10, 8
    w_src = torch.randn((V, H), dtype=torch.bfloat16) * 0.4
    w_fp4, w_sf, w_gs = _quantize_bf16_to_nvfp4_rowmajor(w_src)

    w_deq = dequant_nvfp4_rows_torch(w_fp4, w_sf, w_gs)
    assert w_deq.shape == (V, H) and w_deq.dtype == torch.float32

    tbl = build_csv_clusters_torch(
        w_fp4, num_clusters=C, iters=5, is_nvfp4=True, w_sf=w_sf, w_global_scale=w_gs
    )
    assert tbl["is_nvfp4"] is True
    assert tbl["w_reordered"].shape == (V, H // 2)
    assert tbl["w_sf_reordered"].shape == (V, H // 16)

    # Dequantize the reordered NVFP4 weights and verify exact argmax parity vs dense NVFP4 dequant.
    w_reord_deq = dequant_nvfp4_rows_torch(
        tbl["w_reordered"], tbl["w_sf_reordered"], tbl["w_global_scale"]
    )
    py_tbl = CsvClusterTables(
        w_reordered=w_reord_deq.tolist(),
        centroids=tbl["centroids"].float().tolist(),
        cluster_radii=tbl["cluster_radii"].float().tolist(),
        cluster_offsets=tbl["cluster_offsets"].int().tolist(),
        cluster_orig_ids=tbl["cluster_orig_ids"].int().tolist(),
        orig_to_reordered=tbl["orig_to_reordered"].int().tolist(),
    )

    x = torch.randn((M, H), dtype=torch.bfloat16)
    dense_logits = x.float() @ w_deq.T
    dense_argmax = torch.argmax(dense_logits, dim=-1).tolist()

    for i in range(M):
        tok, _logit, _n_act = csv_decode_exact_argmax_ref(
            x[i].float().tolist(), py_tbl, seed_orig_ids=[0]
        )
        assert tok == dense_argmax[i], f"NVFP4 row {i}: CSV tok {tok} != dense {dense_argmax[i]}"


def test_build_ec_screen_tables_torch_bit_exact_and_sound_bounds():
    from blackwell_turbo.ops.screened_lmhead import (
        build_ec_screen_tables_torch,
        dequant_nvfp4_rows_torch,
        ec_screen_exact_argmax_ref,
        EcScreenTables,
    )

    torch.manual_seed(99)
    V, H = 96, 128
    w_bf16 = torch.randn((V, H), dtype=torch.bfloat16) * 0.5
    tbl = build_ec_screen_tables_torch(w_bf16)

    w_shadow = dequant_nvfp4_rows_torch(tbl["w_fp4"], tbl["w_sf"], tbl["w_global_scale"])
    diff = (w_bf16.float() - w_shadow).view(V, 8, H // 8)
    true_e_norms = torch.linalg.vector_norm(diff, dim=-1)
    # Certified residual norms must be >= true block L2 residual norms everywhere.
    assert torch.all(tbl["e_norms"] >= true_e_norms - 1e-6)

    py_tbl = EcScreenTables(
        w_exact=w_bf16.float().tolist(),
        w_fp4=tbl["w_fp4"].to(torch.int64).tolist(),
        w_sf=tbl["w_sf"].to(torch.int64).tolist(),
        w_global_scale=float(tbl["w_global_scale"].item()),
        e_norms=tbl["e_norms"].tolist(),
        w_norms=tbl["w_norms"].tolist(),
    )
    x = torch.randn((4, H), dtype=torch.bfloat16)
    dense_argmax = torch.argmax(x.float() @ w_bf16.float().T, dim=-1).tolist()
    for i in range(4):
        tok, _logit, _cert, _ = ec_screen_exact_argmax_ref(x[i].float().tolist(), py_tbl, cand_k=16)
        assert tok == dense_argmax[i]


def test_screened_lmhead_scratch_leading_slice_helper():
    from blackwell_turbo.ops.screened_lmhead import (
        allocate_csv_decode_scratch,
        allocate_ec_screen_scratch,
        _get_scratch_buf,
    )

    csv_sc = allocate_csv_decode_scratch(torch.device("cpu"), 64, 32)
    assert _get_scratch_buf(csv_sc, "out_token", (8,), torch.int32, torch.device("cpu")).shape == (8,)
    assert _get_scratch_buf(csv_sc, "active_mask", (8, 32), torch.uint8, torch.device("cpu")).shape == (8, 32)
    assert _get_scratch_buf(csv_sc, "out_token", (1,), torch.int32, torch.device("cpu")).data_ptr() == csv_sc["out_token"].data_ptr()
    assert _get_scratch_buf(csv_sc, "out_token", (64,), torch.int32, torch.device("cpu")) is csv_sc["out_token"]

    ec_sc = allocate_ec_screen_scratch(torch.device("cpu"), 4, 1024)
    assert _get_scratch_buf(ec_sc, "out_token", (1,), torch.int32, torch.device("cpu")).shape == (1,)
    assert _get_scratch_buf(ec_sc, "upper_all", (2, 1024), torch.float32, torch.device("cpu")).shape == (2, 1024)
    assert _get_scratch_buf(ec_sc, "out_token", (4,), torch.int32, torch.device("cpu")) is ec_sc["out_token"]


# ============================================================================
# 3. Mock Dispatch Tests for muse_glimmer.py (CPU, Zero GPU Required)
# ============================================================================
def test_muse_glimmer_screened_lmhead_fail_closed_and_dispatch(monkeypatch):
    mg = _load_muse_glimmer_module_with_stubs(monkeypatch)

    # Check sampling_info fail-closed rules.
    greedy_info = SimpleNamespace(
        facts=SimpleNamespace(all_greedy=True, watermark=False, edits_logits=False),
        has_custom_logit_processor=False,
        custom_logit_processor=None,
        grammars=None,
        penalizer_orchestrator=SimpleNamespace(is_required=False),
    )
    sampled_info = SimpleNamespace(
        facts=SimpleNamespace(all_greedy=False, watermark=False, edits_logits=False),
        has_custom_logit_processor=False,
        custom_logit_processor=None,
        grammars=None,
        penalizer_orchestrator=SimpleNamespace(is_required=False),
    )
    penalized_info = SimpleNamespace(
        facts=SimpleNamespace(all_greedy=True, watermark=False, edits_logits=False),
        penalizer_orchestrator=SimpleNamespace(is_required=True),
    )
    watermark_info = SimpleNamespace(
        facts=SimpleNamespace(all_greedy=True, watermark=True, edits_logits=False),
    )
    assert mg._muse_sampling_info_allows_screened_greedy(greedy_info) is True
    assert mg._muse_sampling_info_allows_screened_greedy(None) is False
    assert mg._muse_sampling_info_allows_screened_greedy(sampled_info) is False
    assert mg._muse_sampling_info_allows_screened_greedy(penalized_info) is False
    assert mg._muse_sampling_info_allows_screened_greedy(watermark_info) is False

    # Default BLACKWELL_TURBO_SCREENED_LMHEAD=0 must immediately return None.
    monkeypatch.delenv("BLACKWELL_TURBO_SCREENED_LMHEAD", raising=False)
    assert mg._muse_screened_lmhead_mode() == "off"

    # Build a mock CUDA-like tensor shim on CPU to exercise _try_muse_screened_lm_head guards.
    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    def _as_fake_cuda(t: torch.Tensor) -> torch.Tensor:
        return t.as_subclass(_FakeCudaTensor)

    V, H, C = 128, 128, 8
    lm_head = nn.Module()
    lm_head.tp_size = 1
    lm_head.bias = None
    lm_head._bw_screened_ready = True
    lm_head._bw_csv_w_reordered = _as_fake_cuda(torch.zeros((V, H // 2), dtype=torch.uint8))
    lm_head._bw_csv_w_sf_reordered = _as_fake_cuda(torch.zeros((V, H // 16), dtype=torch.uint8))
    lm_head._bw_csv_w_global_scale = _as_fake_cuda(torch.ones((1,), dtype=torch.float32))
    lm_head._bw_csv_centroids = _as_fake_cuda(torch.zeros((C, H), dtype=torch.bfloat16))
    lm_head._bw_csv_radii = _as_fake_cuda(torch.ones((C,), dtype=torch.float32))
    lm_head._bw_csv_offsets = _as_fake_cuda(torch.linspace(0, V, C + 1, dtype=torch.int32))
    lm_head._bw_csv_orig_ids = _as_fake_cuda(torch.arange(V, dtype=torch.int32))
    lm_head._bw_csv_orig_to_reordered = _as_fake_cuda(torch.arange(V - 1, -1, -1, dtype=torch.int32))
    lm_head._bw_csv_is_nvfp4 = True
    lm_head._bw_csv_max_m = 8
    lm_head._bw_csv_scratch = None

    model_obj = SimpleNamespace(
        config=SimpleNamespace(vocab_size=V, output_multiplier=1.0, output_soft_cap_temp=None),
        lm_head=lm_head,
    )
    decode_mode = SimpleNamespace(is_decode=lambda: True, is_target_verify=lambda: False)
    verify_mode = SimpleNamespace(is_decode=lambda: False, is_target_verify=lambda: True)

    captured = {}

    def _fake_csv_decode(x, w_reord, cent, rad, off, orig, **kwargs):
        captured["m"] = int(x.shape[0])
        captured["seed"] = kwargs.get("seed_reordered_ids")
        captured["is_nvfp4"] = kwargs.get("is_nvfp4")
        return {
            "out_token": torch.full((int(x.shape[0]),), 42, dtype=torch.int32),
            "out_logit": torch.ones((int(x.shape[0]),), dtype=torch.float32),
            "num_active_clusters": torch.ones((int(x.shape[0]),), dtype=torch.int32),
        }

    import blackwell_turbo.ops.screened_lmhead as scr_mod

    monkeypatch.setattr(scr_mod, "csv_decode_lmhead", _fake_csv_decode)
    monkeypatch.setattr(
        torch.ops,
        "blackwell_turbo",
        SimpleNamespace(csv_decode_lmhead=lambda *a, **k: None),
        raising=False,
    )

    monkeypatch.setenv("BLACKWELL_TURBO_SCREENED_LMHEAD", "csv_decode")
    monkeypatch.setenv("BLACKWELL_TURBO_SCREENED_TRUST_CONSUMER", "1")

    x_ok = _as_fake_cuda(torch.randn((4, H), dtype=torch.bfloat16))
    in_ids = _as_fake_cuda(torch.tensor([3, 10, 0, 127], dtype=torch.int64))
    fb_ok = SimpleNamespace(
        forward_mode=decode_mode,
        sampling_info=greedy_info,
        return_logprob=False,
        return_hidden_states=False,
        spec_info=None,
    )
    out = mg._try_muse_screened_lm_head(model_obj, in_ids, x_ok, fb_ok, None)
    assert out is not None
    assert out.next_token_logits is None
    assert torch.equal(out._bw_screened_token_ids, torch.full((4,), 42, dtype=torch.int64))
    assert captured["m"] == 4 and captured["is_nvfp4"] is True
    # Seed IDs must be mapped through orig_to_reordered (reversed arange -> V - 1 - id).
    assert torch.equal(
        captured["seed"].reshape(-1),
        torch.tensor([V - 1 - 3, V - 1 - 10, V - 1 - 0, V - 1 - 127], dtype=torch.int32),
    )

    # Fail-closed cases: T=1.0 (not greedy), return_logprob, M > max_m, verify without flag, unhooked sampler.
    fb_sampled = SimpleNamespace(**{**fb_ok.__dict__, "sampling_info": sampled_info})
    assert mg._try_muse_screened_lm_head(model_obj, in_ids, x_ok, fb_sampled, None) is None

    fb_logprob = SimpleNamespace(**{**fb_ok.__dict__, "return_logprob": True})
    assert mg._try_muse_screened_lm_head(model_obj, in_ids, x_ok, fb_logprob, None) is None

    x_big = _as_fake_cuda(torch.randn((16, H), dtype=torch.bfloat16))
    assert mg._try_muse_screened_lm_head(model_obj, None, x_big, fb_ok, None) is None

    fb_verify = SimpleNamespace(**{**fb_ok.__dict__, "forward_mode": verify_mode})
    monkeypatch.delenv("BLACKWELL_TURBO_SCREENED_VERIFY", raising=False)
    assert mg._try_muse_screened_lm_head(model_obj, in_ids, x_ok, fb_verify, None) is None

    monkeypatch.setenv("BLACKWELL_TURBO_SCREENED_VERIFY", "1")
    out_v = mg._try_muse_screened_lm_head(
        model_obj, in_ids, x_ok, fb_verify, [torch.zeros((4, 8)), torch.ones((4, 8))]
    )
    assert out_v is not None and out_v.hidden_states.shape == (4, 16)

    monkeypatch.delenv("BLACKWELL_TURBO_SCREENED_TRUST_CONSUMER", raising=False)
    assert mg._try_muse_screened_lm_head(model_obj, in_ids, x_ok, fb_ok, None) is None


def test_muse_glimmer_decode_interlayer_norm_fusion_wiring(monkeypatch):
    mg = _load_muse_glimmer_module_with_stubs(monkeypatch)

    calls = []

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    def _as_cuda(t: torch.Tensor) -> torch.Tensor:
        return t.as_subclass(_FakeCudaTensor)

    M, H = 8, 256
    norm_buf = _as_cuda(torch.empty((M, H), dtype=torch.bfloat16))

    t4c_stub = types.ModuleType("sglang.srt.models.muse_sm120_t4c")
    t4c_stub.can_run_t4c_qkv_gate_fused = lambda layer, x: True
    t4c_stub.can_run_t4c_o_proj_fused = lambda layer, x: True
    t4c_stub.can_run_t4c_attn_bridge = lambda layer, a, r: True
    t4c_stub.get_t4c_input_norm_eps = lambda layer: 1e-5
    t4c_stub.get_t4c_norm_buf = lambda dev, m, h: norm_buf
    t4c_stub.run_t4c_o_proj_postnorm_res = lambda layer, a, r: r

    def _fake_rmsnorm_qkvg(layer, x):
        calls.append(("rmsnorm_qkvg", layer.layer_id))
        return _as_cuda(torch.zeros((M, 64), dtype=torch.bfloat16))

    def _fake_w4a16(x, w, ws, wgs):
        calls.append(("w4a16_precomputed", x.data_ptr() == norm_buf.data_ptr()))
        return _as_cuda(torch.zeros((M, 64), dtype=torch.bfloat16))

    def _fake_attn_bridge(layer, a, r, *, next_norm_w=None, next_eps=0.0, next_norm_out=None):
        calls.append(
            ("attn_bridge", layer.layer_id, next_norm_w is not None, next_norm_out is norm_buf)
        )
        out = _as_cuda(r + 1.0)
        if next_norm_out is not None:
            next_norm_out.fill_(2.0)
        return out

    t4c_stub.run_t4c_rmsnorm_qkv_gate = _fake_rmsnorm_qkvg
    t4c_stub.run_t4c_w4a16 = _fake_w4a16
    t4c_stub.run_t4c_attn_bridge = _fake_attn_bridge
    monkeypatch.setitem(sys.modules, "sglang.srt.models.muse_sm120_t4c", t4c_stub)
    monkeypatch.setattr(
        torch.ops,
        "blackwell_turbo",
        SimpleNamespace(w4a4_gemm_postnorm_res_next_prenorm=lambda *a, **k: None),
        raising=False,
    )
    monkeypatch.setenv("BLACKWELL_TURBO_INTERLAYER_NORM_FUSION", "1")

    def _make_layer(lid: int):
        layer = object.__new__(mg.MuseGlimmerDecoderLayer)
        nn.Module.__init__(layer)
        layer.layer_id = lid
        layer._use_t4c_o_proj = True
        layer._use_t4a_ffn = True
        layer.input_layernorm = SimpleNamespace(
            weight=_as_cuda(torch.ones((H,), dtype=torch.bfloat16)), variance_epsilon=1e-5
        )
        qkvg = SimpleNamespace(
            _t4b_w=_as_cuda(torch.zeros((64, H // 2), dtype=torch.uint8)),
            _t4b_ws=_as_cuda(torch.zeros((64, H // 16), dtype=torch.uint8)),
            _t4b_wgs=_as_cuda(torch.ones((1,), dtype=torch.float32)),
        )
        layer.self_attn = SimpleNamespace(
            fuse_qkv_gate=True,
            qkv_gate_proj=qkvg,
            __call__=lambda pos, h, fb, **kw: _as_cuda(torch.zeros((M, H), dtype=torch.bfloat16)),
        )
        # Bind callable wrapper for self_attn
        class _AttnCall:
            fuse_qkv_gate = True
            qkv_gate_proj = qkvg

            def __call__(self, pos, h, fb, **kw):
                return _as_cuda(torch.zeros((M, H), dtype=torch.bfloat16))

        layer.self_attn = _AttnCall()
        return layer

    l0 = _make_layer(0)
    l1 = _make_layer(1)

    model = object.__new__(mg.MuseGlimmerModel)
    nn.Module.__init__(model)
    model.embed_tokens = lambda ids: _as_cuda(torch.zeros((M, H), dtype=torch.bfloat16))
    model.embed_norm = None
    model.layers = nn.ModuleList([l0, l1])
    model.norm = lambda x: x
    model.layers_to_capture = [1]

    out, aux = model.forward(torch.zeros((M,), dtype=torch.int64), torch.arange(M), SimpleNamespace())
    assert calls == [
        ("rmsnorm_qkvg", 0),
        ("attn_bridge", 0, True, True),
        ("w4a16_precomputed", True),
        ("attn_bridge", 1, False, False),
    ]
    # aux_hidden_states captured at layer 1 must be exact un-normed residual (zeros + 1.0 = 1.0),
    # NOT the fused next_norm_out (2.0)!
    assert len(aux) == 1
    assert torch.all(aux[0] == 1.0)
    assert torch.all(out == 2.0)


def test_muse_glimmer_prefill_fusion_wiring(monkeypatch):
    mg = _load_muse_glimmer_module_with_stubs(monkeypatch)

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    def _as_cuda(t: torch.Tensor) -> torch.Tensor:
        return t.as_subclass(_FakeCudaTensor)

    M, H, I_DIM, K_O = 256, 256, 256, 256
    events = []

    def _op_postnorm_add_rmsnorm_fp4(x, pw, pe, res, nw, ne, si, res_out, fp4, sf):
        events.append("fused_postnorm_add_rmsnorm_fp4_quant")
        res_out.copy_(res + x)
        fp4.zero_()
        sf.zero_()

    def _op_postnorm_add_rmsnorm_dyn_fp4(x, pw, pe, res, nw, ne, wgs, res_out, fp4, sf, alpha):
        events.append("fused_postnorm_add_rmsnorm_dyn_fp4_quant")
        res_out.copy_(res + 1.0)
        fp4.fill_(7)
        sf.fill_(3)
        alpha.fill_(1.0)

    def _op_postnorm_add(x, pw, pe, res, res_out):
        events.append("fused_postnorm_add")
        res_out.copy_(res + 1.0)

    def _op_sigmoid_mul_dyn(attn_out, gate, wgs, fp4, sf, alpha):
        events.append(("fused_sigmoid_mul_dyn_fp4_quant", gate.is_contiguous()))
        fp4.zero_()
        sf.zero_()
        alpha.fill_(1.0)

    fake_ops = SimpleNamespace(
        bf16_to_fp4_quant=lambda *a, **k: events.append("bf16_to_fp4_quant"),
        cublaslt_nvfp4_gemm=lambda *a, **k: None,
        swiglu_to_nvfp4_swizzled=lambda *a, **k: None,
        fused_postnorm_add_rmsnorm_fp4_quant=_op_postnorm_add_rmsnorm_fp4,
        fused_postnorm_add_rmsnorm_dyn_fp4_quant=_op_postnorm_add_rmsnorm_dyn_fp4,
        fused_postnorm_add=_op_postnorm_add,
        fused_sigmoid_mul_dyn_fp4_quant=_op_sigmoid_mul_dyn,
    )
    monkeypatch.setattr(torch.ops, "blackwell_turbo", fake_ops, raising=False)

    import blackwell_turbo.ops.cublaslt_nvfp4 as clt_mod

    def _fake_clt_gemm(act_fp4, act_sf, w_fp4, w_sf, alpha, out=None):
        n = int(w_fp4.shape[0])
        m = int(act_fp4.shape[0])
        events.append(("cublaslt_gemm", m, n))
        res = out if out is not None else _as_cuda(torch.zeros((m, n), dtype=torch.bfloat16))
        res.zero_()
        return res

    def _fake_swiglu(gu, si, out_fp4=None, out_sf=None):
        events.append("swiglu_to_nvfp4_swizzled")
        return out_fp4, out_sf

    monkeypatch.setattr(clt_mod, "cublaslt_nvfp4_gemm", _fake_clt_gemm)
    monkeypatch.setattr(clt_mod, "cublaslt_nvfp4_warmup", lambda dev=None: None)
    monkeypatch.setattr(clt_mod, "swiglu_to_nvfp4_swizzled", _fake_swiglu)
    monkeypatch.setenv("BLACKWELL_TURBO_FUSED_PREFILL_NORM", "1")
    monkeypatch.setenv("BLACKWELL_TURBO_CUBLASLT_PREFILL", "1")
    monkeypatch.setenv("BLACKWELL_TURBO_SPARSE_LAST_LAYER", "0")

    def _make_prefill_layer(lid: int):
        layer = object.__new__(mg.MuseGlimmerDecoderLayer)
        nn.Module.__init__(layer)
        layer._use_t4c_o_proj = False
        layer._use_t4a_ffn = False

        class _Norm:
            def __init__(self, tag: str):
                self.tag = tag
                self.weight = _as_cuda(torch.ones((H,), dtype=torch.bfloat16))
                self.variance_epsilon = 1e-5

            def __call__(self, x):
                events.append((f"unfused_norm_{self.tag}", lid))
                return x

        layer.input_layernorm = _Norm("in")
        layer.post_attn_norm = _Norm("post_attn")
        layer.post_attention_layernorm = _Norm("pre_ffn")
        layer.post_ffn_norm = _Norm("post_ffn")

        qkvg_n = K_O + 64 + 64 + K_O
        qkvg = SimpleNamespace(
            tp_size=1,
            bias=None,
            _t4b_w=_as_cuda(torch.zeros((qkvg_n, H // 2), dtype=torch.uint8)),
            _a16_cublaslt_ws=_as_cuda(torch.zeros((((qkvg_n + 127) // 128) * 128, H // 16), dtype=torch.uint8)),
            _t4b_wgs=_as_cuda(torch.ones((1,), dtype=torch.float32)),
            _a16_cublaslt_min_m=129,
        )
        o_proj = SimpleNamespace(
            tp_size=1,
            bias=None,
            _t4b_w=_as_cuda(torch.zeros((H, K_O // 2), dtype=torch.uint8)),
            _a16_cublaslt_ws=_as_cuda(torch.zeros((((H + 127) // 128) * 128, K_O // 16), dtype=torch.uint8)),
            _t4b_wgs=_as_cuda(torch.ones((1,), dtype=torch.float32)),
            _a16_cublaslt_min_m=129,
        )

        attn = object.__new__(mg.MuseGlimmerAttention)
        nn.Module.__init__(attn)
        attn.q_size = K_O
        attn.kv_size = 64
        attn.use_output_gate = True
        attn.fuse_qkv_gate = True
        attn.unfused_qkv = True
        attn.qk_norm = None
        attn.rotary_emb = None
        attn.qkv_gate_proj = qkvg
        # Make qkv_gate_proj callable for layer 0 (unfused pre-quant entry)
        qkvg_mod = SimpleNamespace(
            **qkvg.__dict__,
        )

        class _QkvgCallable:
            def __init__(self, d):
                self.__dict__.update(d)

            def __call__(self, x):
                events.append(("layer_qkvg_proj", lid))
                return _as_cuda(torch.zeros((M, qkvg_n), dtype=torch.bfloat16)), None

        attn.qkv_gate_proj = _QkvgCallable(qkvg.__dict__)
        attn.o_proj = o_proj
        attn.attn = lambda q, k, v, fb: _as_cuda(torch.zeros((M, K_O), dtype=torch.bfloat16))
        layer.self_attn = attn

        gu_n = 2 * I_DIM
        gu = SimpleNamespace(
            tp_size=1,
            bias=None,
            weights_padding_cols=0,
            weight=_as_cuda(torch.zeros((gu_n, H // 2), dtype=torch.uint8)),
            weight_scale_interleaved=_as_cuda(
                torch.zeros((((gu_n + 127) // 128) * 128, H // 16), dtype=torch.uint8)
            ),
            input_scale_inv=_as_cuda(torch.ones((1,), dtype=torch.float32)),
            alpha=_as_cuda(torch.ones((1,), dtype=torch.float32)),
        )
        dn = SimpleNamespace(
            tp_size=1,
            bias=None,
            weights_padding_cols=0,
            weight=_as_cuda(torch.zeros((H, I_DIM // 2), dtype=torch.uint8)),
            weight_scale_interleaved=_as_cuda(
                torch.zeros((((H + 127) // 128) * 128, I_DIM // 16), dtype=torch.uint8)
            ),
            input_scale_inv=_as_cuda(torch.ones((1,), dtype=torch.float32)),
            alpha=_as_cuda(torch.ones((1,), dtype=torch.float32)),
        )
        layer.mlp = SimpleNamespace(gate_up_proj=gu, down_proj=dn)
        return layer

    l0 = _make_prefill_layer(0)
    l1 = _make_prefill_layer(1)
    model = object.__new__(mg.MuseGlimmerModel)
    nn.Module.__init__(model)
    model.embed_tokens = lambda ids: _as_cuda(torch.zeros((M, H), dtype=torch.bfloat16))
    model.embed_norm = None
    model.layers = nn.ModuleList([l0, l1])
    model.norm = lambda x: x
    model.layers_to_capture = [1]

    out, aux = model.forward(torch.zeros((M,), dtype=torch.int64), torch.arange(M), SimpleNamespace())

    # Layer 0 runs input_layernorm, layer 1 skips input_layernorm because prequant_qkvg was carried!
    assert ("unfused_norm_in", 0) in events
    assert ("unfused_norm_in", 1) not in events
    # Neither layer runs standalone post_attn_norm or post_ffn_norm!
    assert ("unfused_norm_post_attn", 0) not in events
    assert ("unfused_norm_post_attn", 1) not in events
    assert ("unfused_norm_post_ffn", 0) not in events
    assert ("unfused_norm_post_ffn", 1) not in events
    # Strided gate from split() passed directly to fused_sigmoid_mul_dyn_fp4_quant (is_contiguous == False).
    assert ("fused_sigmoid_mul_dyn_fp4_quant", False) in events
    # Default BLACKWELL_TURBO_PREFILL_STATIC_QKV_SCALE=1 uses single-pass fused_postnorm_add_rmsnorm_fp4_quant
    # for both pre-FFN (2 layers) and layer 0 -> layer 1 next_qkvg (1 layer) = 3 total!
    assert events.count("fused_postnorm_add_rmsnorm_fp4_quant") == 3
    assert events.count("fused_postnorm_add_rmsnorm_dyn_fp4_quant") == 0
    assert events.count("fused_postnorm_add") == 1
    # Layer 1 received prequant_qkvg so qkvg ran directly via cublaslt_gemm without layer_qkvg_proj!
    assert ("layer_qkvg_proj", 0) in events
    assert ("layer_qkvg_proj", 1) not in events
    # aux_hidden_states at layer 1 must be distinct from final out (no aliasing)!
    assert len(aux) == 1
    assert aux[0].data_ptr() != out.data_ptr()

    # Also verify BLACKWELL_TURBO_PREFILL_STATIC_QKV_SCALE=0 cleanly falls back to dynamic AMAX op.
    events.clear()
    monkeypatch.setenv("BLACKWELL_TURBO_PREFILL_STATIC_QKV_SCALE", "0")
    out_dyn, aux_dyn = model.forward(
        torch.zeros((M,), dtype=torch.int64), torch.arange(M), SimpleNamespace()
    )
    assert events.count("fused_postnorm_add_rmsnorm_fp4_quant") == 2
    assert events.count("fused_postnorm_add_rmsnorm_dyn_fp4_quant") == 1
    assert events.count("fused_postnorm_add") == 1
    assert aux_dyn[0].data_ptr() != out_dyn.data_ptr()
    assert torch.all(aux_dyn[0] == 1.0)
    assert torch.all(out_dyn == 2.0)

    # Verify sub-chunked FFN (M=2177 > sub_m=1024): caps gate_up M <= 1024 while keeping
    # full-length out_res [2177, H] and single-pass tile-aligned next_fp4/next_sf for layer 1!
    M_BIG = 2177
    events.clear()
    gemm_ms = []

    def _track_clt_gemm(act_fp4, act_sf, w_fp4, w_sf, alpha, out=None):
        n = int(w_fp4.shape[0])
        m_cur = int(act_fp4.shape[0])
        gemm_ms.append((m_cur, n))
        res = out if out is not None else _as_cuda(torch.zeros((m_cur, n), dtype=torch.bfloat16))
        res.zero_()
        return res

    monkeypatch.setattr(clt_mod, "cublaslt_nvfp4_gemm", _track_clt_gemm)
    monkeypatch.setenv("BLACKWELL_TURBO_PREFILL_STATIC_QKV_SCALE", "1")
    monkeypatch.setenv("BLACKWELL_TURBO_PREFILL_FFN_SUBCHUNK_M", "1024")
    # Update mock layer 0 qkvg & attn for M_BIG
    l0.self_attn.qkv_gate_proj = type(
        "_QkvgBig",
        (),
        {
            **l0.self_attn.qkv_gate_proj.__dict__,
            "__call__": lambda self, x: (_as_cuda(torch.zeros((M_BIG, K_O + 64 + 64 + K_O), dtype=torch.bfloat16)), None),
        },
    )()
    l0.self_attn.attn = lambda q, k, v, fb: _as_cuda(torch.zeros((M_BIG, K_O), dtype=torch.bfloat16))
    l1.self_attn.attn = lambda q, k, v, fb: _as_cuda(torch.zeros((M_BIG, K_O), dtype=torch.bfloat16))
    model.embed_tokens = lambda ids: _as_cuda(torch.zeros((M_BIG, H), dtype=torch.bfloat16))

    out_big, aux_big = model.forward(
        torch.zeros((M_BIG,), dtype=torch.int64), torch.arange(M_BIG), SimpleNamespace()
    )
    assert out_big.shape == (M_BIG, H)
    assert aux_big[0].shape == (M_BIG, H)
    # FFN gate_up (N=2*I_DIM=512) must run in sub-chunks (1024, 1024, 129), NEVER M=2177!
    gu_ms = [m_val for (m_val, n_val) in gemm_ms if n_val == 2 * I_DIM]
    assert gu_ms == [1024, 1024, 129, 1024, 1024, 129], f"unexpected FFN subchunk Ms: {gu_ms}"
    # Layer 1 qkv_gate_proj (N=640) ran single-pass at full M=2177 using tile-aligned sub-chunked next_fp4/sf!
    qkvg_ms = [m_val for (m_val, n_val) in gemm_ms if n_val == (K_O + 64 + 64 + K_O)]
    assert qkvg_ms == [M_BIG], f"expected single-pass layer 1 qkvg at M={M_BIG}, got {qkvg_ms}"

    # Regression for #195 Bug B: pre-allocated eager scratch under (dev_idx, -1) MUST be reused
    # even when the active forward stream (e.g. stream=999) already holds a non-empty M<=512 dict!
    mg._PREFILL_FFN_SCRATCH.clear()
    monkeypatch.setattr(mg, "_muse_dev_index", lambda _dev: 0)
    monkeypatch.setattr(mg, "_muse_stream_ptr", lambda _dev: 999)
    monkeypatch.setattr(mg, "_muse_default_stream_ptr", lambda _dev: 0)
    # Seed non-default stream 999 with an M<=512 graph entry (truthy dict WITHOUT eager_* keys).
    mg._PREFILL_FFN_SCRATCH[(0, 999)] = {"act_fp4": torch.empty((128,), dtype=torch.uint8)}
    # Pre-allocate eager buffers under (0, -1) as _prewarm_muse_cublaslt_prefill does.
    eager_gu_backing = torch.empty((1024 * (2 * I_DIM),), dtype=torch.bfloat16)
    mg._PREFILL_FFN_SCRATCH[(0, -1)] = {
        "eager_act_fp4": torch.empty((1024 * (H // 2),), dtype=torch.uint8),
        "eager_act_sf": torch.empty((1024 * (H // 16),), dtype=torch.uint8),
        "eager_mid_fp4": torch.empty((1024 * (I_DIM // 2),), dtype=torch.uint8),
        "eager_mid_sf": torch.empty((1024 * (I_DIM // 16),), dtype=torch.uint8),
        "eager_gate_up": eager_gu_backing,
        "eager_down_out": torch.empty((1024 * H,), dtype=torch.bfloat16),
        "eager_res_buf": torch.empty((1024 * H,), dtype=torch.bfloat16),
    }
    gu_out_ptrs = []

    def _ptr_clt_gemm(act_fp4, act_sf, w_fp4, w_sf, alpha, out=None):
        n = int(w_fp4.shape[0])
        m_cur = int(act_fp4.shape[0])
        if n == 2 * I_DIM and out is not None:
            gu_out_ptrs.append(int(out.data_ptr()))
        res = out if out is not None else _as_cuda(torch.zeros((m_cur, n), dtype=torch.bfloat16))
        res.zero_()
        return res

    monkeypatch.setattr(clt_mod, "cublaslt_nvfp4_gemm", _ptr_clt_gemm)
    model.forward(torch.zeros((M_BIG,), dtype=torch.int64), torch.arange(M_BIG), SimpleNamespace())
    assert len(gu_out_ptrs) == 6
    assert all(p == int(eager_gu_backing.data_ptr()) for p in gu_out_ptrs), (
        "Eager pre-allocated FFN gate_up scratch on (dev_idx, -1) was bypassed on non-default stream!"
    )


# ============================================================================
# 4. GPU SM120 Numerical Parity Tests (Run by @gpu-bench-verifier on LaunchPad)
# ============================================================================
@pytest.mark.skipif(not _IS_SM120, reason="Requires SM120 Blackwell GPU")
@pytest.mark.parametrize("m", [129, 256, 4216])
def test_gpu_fused_prefill_norm_quant_kernels_parity(m: int):
    if not _has_native_op("fused_postnorm_add_rmsnorm_fp4_quant"):
        pytest.skip("blackwell_turbo CUDA extension not built with prefill fusion ops")

    from blackwell_turbo.ops import cublaslt_nvfp4 as clt
    from blackwell_turbo.ops.screened_lmhead import dequant_nvfp4_rows_torch

    torch.manual_seed(42 + m)
    dev = torch.device("cuda")
    clt.cublaslt_nvfp4_warmup(dev)
    h = 6656
    k_o = 4096

    # 1) fused_postnorm_add_rmsnorm_fp4_quant
    x = torch.randn((m, h), dtype=torch.bfloat16, device=dev) * 0.5
    res = torch.randn((m, h), dtype=torch.bfloat16, device=dev) * 0.5
    post_w = (torch.randn((h,), dtype=torch.bfloat16, device=dev) * 0.1 + 1.0).contiguous()
    pre_w = (torch.randn((h,), dtype=torch.bfloat16, device=dev) * 0.1 + 1.0).contiguous()
    scale_inv = torch.tensor([10.0], dtype=torch.float32, device=dev)

    res_out, fp4, sf = clt.fused_postnorm_add_rmsnorm_fp4_quant(
        x, post_w, 1e-5, res, pre_w, 1e-5, scale_inv
    )
    res_ref = res + _rmsnorm_ref(x, post_w, 1e-5)
    # 1 BF16 ULP in [4.0, 8.0) tail is 0.03125; assert exact relative BF16 accuracy + cos >= 0.99999.
    torch.testing.assert_close(res_out.float(), res_ref.float(), atol=2e-2, rtol=1e-2)
    assert F.cosine_similarity(res_out.float().reshape(-1), res_ref.float().reshape(-1), dim=0).item() > 0.99999

    pre_ref = _rmsnorm_ref(res_ref, pre_w, 1e-5)
    sf_rm = _unswizzle_sf_128x4(sf, m, h // 16).to(dev)
    deq = dequant_nvfp4_rows_torch(fp4, sf_rm, 1.0 / scale_inv)
    cos = F.cosine_similarity(deq.reshape(-1), pre_ref.float().reshape(-1), dim=0).item()
    assert cos > 0.992, f"fused_postnorm_add_rmsnorm_fp4_quant cos={cos}"

    # 2) fused_postnorm_add
    out_add = clt.fused_postnorm_add(x, post_w, 1e-5, res)
    torch.testing.assert_close(out_add.float(), res_ref.float(), atol=2e-2, rtol=1e-2)
    assert F.cosine_similarity(out_add.float().reshape(-1), res_ref.float().reshape(-1), dim=0).item() > 0.99999

    # 3) fused_postnorm_add_rmsnorm_dyn_fp4_quant
    x_in = x.clone()
    wgs = torch.tensor([0.25], dtype=torch.float32, device=dev)
    res_dyn, next_fp4, next_sf, next_alpha = clt.fused_postnorm_add_rmsnorm_dyn_fp4_quant(
        x_in, post_w, 1e-5, res, pre_w, 1e-5, wgs
    )
    torch.testing.assert_close(res_dyn.float(), res_ref.float(), atol=2e-2, rtol=1e-2)
    assert F.cosine_similarity(res_dyn.float().reshape(-1), res_ref.float().reshape(-1), dim=0).item() > 0.99999
    next_sf_rm = _unswizzle_sf_128x4(next_sf, m, h // 16).to(dev)
    eff_act_gs = next_alpha / wgs
    deq_dyn = dequant_nvfp4_rows_torch(next_fp4, next_sf_rm, eff_act_gs)
    cos_dyn = F.cosine_similarity(deq_dyn.reshape(-1), pre_ref.float().reshape(-1), dim=0).item()
    assert cos_dyn > 0.992, f"fused_postnorm_add_rmsnorm_dyn_fp4_quant cos={cos_dyn}"

    # 4) fused_sigmoid_mul_dyn_fp4_quant with STRIDED gate from split()
    qkvg = torch.randn((m, k_o + 512 + 512 + k_o), dtype=torch.bfloat16, device=dev)
    _, _, _, gate_strided = qkvg.split([k_o, 512, 512, k_o], dim=-1)
    assert not gate_strided.is_contiguous() and gate_strided.stride(1) == 1
    attn_out = torch.randn((m, k_o), dtype=torch.bfloat16, device=dev)
    sig_ref = (attn_out.float() * torch.sigmoid(gate_strided.float())).to(torch.bfloat16)

    o_fp4, o_sf, o_alpha = clt.fused_sigmoid_mul_dyn_fp4_quant(
        attn_out.clone(), gate_strided, wgs
    )
    o_sf_rm = _unswizzle_sf_128x4(o_sf, m, k_o // 16).to(dev)
    deq_sig = dequant_nvfp4_rows_torch(o_fp4, o_sf_rm, o_alpha / wgs)
    cos_sig = F.cosine_similarity(deq_sig.reshape(-1), sig_ref.float().reshape(-1), dim=0).item()
    assert cos_sig > 0.992, f"fused_sigmoid_mul_dyn_fp4_quant cos={cos_sig}"


@pytest.mark.skipif(not _IS_SM120, reason="Requires SM120 Blackwell GPU")
def test_gpu_subchunk_128x4_swizzle_bit_exact():
    """Verify 128-row-aligned sub-chunking produces bit-exact identical FP4 + 128x4 SF vs single pass."""
    if not _has_native_op("fused_postnorm_add_rmsnorm_fp4_quant"):
        pytest.skip("blackwell_turbo CUDA extension not built with prefill fusion ops")

    from blackwell_turbo.ops import cublaslt_nvfp4 as clt

    torch.manual_seed(909)
    dev = torch.device("cuda")
    m, sub_m, h = 2177, 1024, 6656
    m_pad = ((m + 127) // 128) * 128
    h_sf = (((h // 16) + 3) // 4) * 4

    x = torch.randn((m, h), dtype=torch.bfloat16, device=dev) * 0.5
    res = torch.randn((m, h), dtype=torch.bfloat16, device=dev) * 0.5
    pw = (torch.randn((h,), dtype=torch.bfloat16, device=dev) * 0.1 + 1.0).contiguous()
    nw = (torch.randn((h,), dtype=torch.bfloat16, device=dev) * 0.1 + 1.0).contiguous()
    si = torch.tensor([6.5], dtype=torch.float32, device=dev)

    ref_res, ref_fp4, ref_sf = clt.fused_postnorm_add_rmsnorm_fp4_quant(
        x, pw, 1e-5, res, nw, 1e-5, si
    )

    sub_res = torch.empty((m, h), dtype=torch.bfloat16, device=dev)
    sub_fp4 = torch.empty((m, h // 2), dtype=torch.uint8, device=dev)
    sub_sf = torch.empty((m_pad, h_sf), dtype=torch.uint8, device=dev)
    for s in range(0, m, sub_m):
        e = min(m, s + sub_m)
        spad = (((e - s) + 127) // 128) * 128
        torch.ops.blackwell_turbo.fused_postnorm_add_rmsnorm_fp4_quant(
            x[s:e], pw, 1e-5, res[s:e], nw, 1e-5, si,
            sub_res[s:e], sub_fp4[s:e], sub_sf[s : s + spad],
        )

    assert torch.equal(sub_res, ref_res)
    assert torch.equal(sub_fp4, ref_fp4)
    assert torch.equal(sub_sf, ref_sf)


@pytest.mark.skipif(not _IS_SM120, reason="Requires SM120 Blackwell GPU")
@pytest.mark.parametrize("idx_dtype", [torch.int64, torch.int32])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("t_len", [1, 16, 4096])
def test_gpu_nvfp4_embedding_gather_bit_exact(idx_dtype, out_dtype, t_len: int):
    """Verify fused zero-alloc nvfp4_embedding_gather matches PyTorch reference bit-for-bit."""
    if not _has_native_op("nvfp4_embedding_gather"):
        pytest.skip("nvfp4_embedding_gather CUDA op not available")

    from blackwell_turbo.ops.cublaslt_nvfp4 import nvfp4_embedding_gather

    torch.manual_seed(2026 + t_len)
    dev = torch.device("cuda")
    V, H = 2048, 6656
    weight = torch.randint(0, 256, (V, H // 2), dtype=torch.uint8, device=dev)
    # Valid finite E4M3FN scales (avoid 0x7F/0xFF NaN)
    sf_raw = torch.randint(0, 127, (V, H // 16), dtype=torch.uint8, device=dev)
    weight_scale = sf_raw.view(torch.float8_e4m3fn)
    weight_scale_2 = torch.tensor([0.03125], dtype=torch.float32, device=dev)
    indices = torch.randint(0, V, (t_len,), dtype=idx_dtype, device=dev)
    if t_len >= 4:
        indices[1] = -1  # negative index parity check

    # Exact PyTorch ModelOptNvFp4EmbeddingMethod reference
    e2m1_lut = torch.tensor((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0), dtype=torch.float32, device=dev)
    idx_long = indices.to(torch.int64)
    packed = weight[idx_long]
    scale = weight_scale[idx_long]
    codes = packed.new_empty((t_len, H))
    codes[:, 0::2] = packed & 0x0F
    codes[:, 1::2] = packed >> 4
    mag = e2m1_lut[(codes & 0x7).long()]
    vals = torch.where((codes & 0x8) != 0, -mag, mag)
    eff = scale.float() * weight_scale_2.float()
    ref = (vals.view(t_len, H // 16, 16) * eff.unsqueeze(-1)).view(t_len, H).to(out_dtype)

    out = nvfp4_embedding_gather(indices, weight, weight_scale, weight_scale_2, out_dtype=out_dtype)
    assert out.shape == (t_len, H) and out.dtype == out_dtype
    assert torch.equal(out, ref), (
        f"nvfp4_embedding_gather bit mismatch (idx={idx_dtype}, out={out_dtype}, T={t_len}): "
        f"max_diff={(out.float() - ref.float()).abs().max().item()}"
    )


@pytest.mark.skipif(not _IS_SM120, reason="Requires SM120 Blackwell GPU")
@pytest.mark.parametrize("m", [256, 4216])
def test_gpu_optimized_swiglu_to_nvfp4_swizzled_parity(m: int):
    if not _has_native_op("swiglu_to_nvfp4_swizzled"):
        pytest.skip("blackwell_turbo CUDA extension not built")

    from blackwell_turbo.ops import cublaslt_nvfp4 as clt
    from blackwell_turbo.ops.screened_lmhead import dequant_nvfp4_rows_torch

    torch.manual_seed(77 + m)
    dev = torch.device("cuda")
    i_dim = 4096
    gu = torch.randn((m, 2 * i_dim), dtype=torch.bfloat16, device=dev)
    scale_inv = torch.tensor([12.0], dtype=torch.float32, device=dev)

    fp4, sf = clt.swiglu_to_nvfp4_swizzled(gu, scale_inv)
    g, u = gu[:, :i_dim].float(), gu[:, i_dim:].float()
    ref = F.silu(g) * u
    sf_rm = _unswizzle_sf_128x4(sf, m, i_dim // 16).to(dev)
    deq = dequant_nvfp4_rows_torch(fp4, sf_rm, 1.0 / scale_inv)
    cos = F.cosine_similarity(deq.reshape(-1), ref.reshape(-1), dim=0).item()
    assert cos > 0.992, f"swiglu_to_nvfp4_swizzled cos={cos}"


@pytest.mark.skipif(not _IS_SM120, reason="Requires SM120 Blackwell GPU")
@pytest.mark.parametrize("is_nvfp4", [False, True])
@pytest.mark.parametrize("m", [1, 2, 4, 8, 16, 32, 64])
def test_gpu_batched_csv_decode_lmhead_bit_exact(is_nvfp4: bool, m: int):
    if not _has_native_op("csv_decode_lmhead"):
        pytest.skip("csv_decode_lmhead CUDA op not available")

    from blackwell_turbo.ops.screened_lmhead import (
        allocate_csv_decode_scratch,
        build_csv_clusters_torch,
        csv_decode_lmhead,
        dequant_nvfp4_rows_torch,
    )

    torch.manual_seed(300 + m)
    dev = torch.device("cuda")
    V, H, C = 4096, 512, 64
    w_bf16 = torch.randn((V, H), dtype=torch.bfloat16, device=dev) * 0.5
    if is_nvfp4:
        w_fp4, w_sf, w_gs = _quantize_bf16_to_nvfp4_rowmajor(w_bf16)
        w_ref = dequant_nvfp4_rows_torch(w_fp4, w_sf, w_gs)
        tbl = build_csv_clusters_torch(
            w_fp4, num_clusters=C, iters=6, is_nvfp4=True, w_sf=w_sf, w_global_scale=w_gs
        )
    else:
        w_ref = w_bf16.float()
        tbl = build_csv_clusters_torch(w_bf16, num_clusters=C, iters=6, is_nvfp4=False)

    # Pre-allocate max_m=64 scratch to test shared-scratch slicing for smaller M too.
    scratch = allocate_csv_decode_scratch(dev, 64, C)
    x = torch.randn((m, H), dtype=torch.bfloat16, device=dev)
    dense_logits = x.float() @ w_ref.T
    dense_argmax = torch.argmax(dense_logits, dim=-1).to(torch.int32)

    # Mix exact seeds and wrong seeds to test both tight pruning and fallback survivor clusters.
    seed_orig = dense_argmax.clone()
    seed_orig[::2] = 0
    seed_reord = tbl["orig_to_reordered"].index_select(0, seed_orig.long()).unsqueeze(1).contiguous()

    res = csv_decode_lmhead(
        x,
        tbl["w_reordered"],
        tbl["centroids"],
        tbl["cluster_radii"],
        tbl["cluster_offsets"],
        tbl["cluster_orig_ids"],
        is_nvfp4=is_nvfp4,
        w_sf_reordered=tbl.get("w_sf_reordered"),
        w_global_scale=tbl.get("w_global_scale"),
        seed_reordered_ids=seed_reord,
        scratch=scratch,
    )
    assert res["out_token"].shape == (m,)
    assert torch.equal(res["out_token"], dense_argmax), (
        f"CSV-Decode mismatch (nvfp4={is_nvfp4}, M={m}): "
        f"got {res['out_token'].tolist()[:8]} vs {dense_argmax.tolist()[:8]}"
    )


@pytest.mark.skipif(not _IS_SM120, reason="Requires SM120 Blackwell GPU")
def test_gpu_phase5_audit_alignment_inplace_and_capture_isolation():
    """Verify audit P1 fixes on live SM120 GPU:
    1. Misaligned storage-offset contiguous views in `nvfp4_embedding_gather` match bit-exact.
    2. Misaligned contiguous `gate` and non-contiguous in-place `attn_out_inout` in
       `fused_sigmoid_mul_dyn_fp4_quant` succeed and mutate the original tensor.
    3. Capturing dynamic-AMAX prefill quant on an unwarmed non-default stream refuses to
       alias default-stream scratch, and succeeds once warmed on that stream.
    """
    if not (
        _has_native_op("nvfp4_embedding_gather")
        and _has_native_op("fused_sigmoid_mul_dyn_fp4_quant")
    ):
        pytest.skip("Required Phase 5 prefill ops not built")

    from blackwell_turbo.ops import cublaslt_nvfp4 as clt

    dev = torch.device("cuda")
    torch.manual_seed(777)

    # 1. Misaligned contiguous storage-offset views for nvfp4_embedding_gather
    V, H, T = 32, 64, 17
    w_pad = torch.randint(0, 256, (V * (H // 2) + 3,), dtype=torch.uint8, device=dev)
    w_mis = w_pad[1 : 1 + V * (H // 2)].view(V, H // 2)
    assert w_mis.is_contiguous() and (w_mis.data_ptr() & 7) != 0
    w_aln = w_mis.clone()
    ws = torch.ones((V, H // 16), dtype=torch.float8_e4m3fn, device=dev)
    ws2 = torch.tensor([0.5], dtype=torch.float32, device=dev)
    idx = torch.randint(0, V, (T,), dtype=torch.int64, device=dev)

    out_aln = torch.empty((T, H), dtype=torch.bfloat16, device=dev)
    out_pad = torch.empty((T * H + 3,), dtype=torch.bfloat16, device=dev)
    out_mis = out_pad[1 : 1 + T * H].view(T, H)
    assert out_mis.is_contiguous() and (out_mis.data_ptr() & 15) != 0

    clt.nvfp4_embedding_gather(idx, w_aln, ws, ws2, out=out_aln)
    clt.nvfp4_embedding_gather(idx, w_mis, ws, ws2, out=out_mis)
    assert torch.equal(out_mis, out_aln), "Misaligned nvfp4_embedding_gather diverged from aligned"

    # 2. Misaligned contiguous gate + non-contiguous in-place attn_out_inout copy-back
    M, K = 32, 128
    g_pad = torch.randn((M * K + 3,), dtype=torch.bfloat16, device=dev)
    g_mis = g_pad[1 : 1 + M * K].view(M, K)
    assert g_mis.is_contiguous() and (g_mis.data_ptr() & 15) != 0
    a_base = torch.randn((M, K * 2), dtype=torch.bfloat16, device=dev)
    a_noncontig = a_base[:, :K]
    assert not a_noncontig.is_contiguous()
    expected = (a_noncontig.float() * torch.sigmoid(g_mis.float())).to(torch.bfloat16)
    wgs = torch.tensor([0.25], dtype=torch.float32, device=dev)

    clt.fused_sigmoid_mul_dyn_fp4_quant(a_noncontig, g_mis, wgs)
    torch.testing.assert_close(a_noncontig.float(), expected.float(), atol=2e-2, rtol=1e-2)

    # 3. Unwarmed capture stream must NOT alias default-stream AMAX scratch
    clt.cublaslt_nvfp4_warmup(dev)
    s_unwarmed = torch.cuda.Stream(device=dev)
    a_cg = torch.randn((M, K), dtype=torch.bfloat16, device=dev)
    g_cg = torch.randn((M, K), dtype=torch.bfloat16, device=dev)
    fp4_o = torch.empty((M, K // 2), dtype=torch.uint8, device=dev)
    m_pad, k_sf = clt.swizzled_sf_shape(M, K)
    sf_o = torch.empty((m_pad, k_sf), dtype=torch.uint8, device=dev)
    al_o = torch.empty((1,), dtype=torch.float32, device=dev)
    graph = torch.cuda.CUDAGraph()
    with pytest.raises(RuntimeError, match="pre-allocated for this CUDA stream"):
        with torch.cuda.graph(graph, stream=s_unwarmed):
            torch.ops.blackwell_turbo.fused_sigmoid_mul_dyn_fp4_quant(
                a_cg, g_cg, wgs, fp4_o, sf_o, al_o
            )
    # After warming s_unwarmed outside capture, graph capture succeeds cleanly.
    with torch.cuda.stream(s_unwarmed):
        clt.cublaslt_nvfp4_warmup(dev)
    s_unwarmed.synchronize()
    graph2 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph2, stream=s_unwarmed):
        torch.ops.blackwell_turbo.fused_sigmoid_mul_dyn_fp4_quant(
            a_cg, g_cg, wgs, fp4_o, sf_o, al_o
        )
    graph2.replay()
    s_unwarmed.synchronize()

    # 4. Misaligned out_fp4 (8B) and post_norm_w (16B) must be rejected cleanly by TORCH_CHECK
    fp4_pad = torch.empty((M * (K // 2) + 3,), dtype=torch.uint8, device=dev)
    fp4_mis = fp4_pad[1 : 1 + M * (K // 2)].view(M, K // 2)
    assert fp4_mis.is_contiguous() and (fp4_mis.data_ptr() & 7) != 0
    with pytest.raises(RuntimeError, match="8-byte aligned"):
        torch.ops.blackwell_turbo.fused_sigmoid_mul_dyn_fp4_quant(
            a_cg, g_cg, wgs, fp4_mis, sf_o, al_o
        )
    nw_pad = torch.ones((K + 3,), dtype=torch.bfloat16, device=dev)
    nw_mis = nw_pad[1 : 1 + K]
    assert nw_mis.is_contiguous() and (nw_mis.data_ptr() & 15) != 0
    with pytest.raises(RuntimeError, match="16-byte aligned"):
        torch.ops.blackwell_turbo.fused_postnorm_add(a_cg, nw_mis, 1e-5, g_cg, a_cg.clone())
    # SwiGLU quant: misaligned contiguous gate_up clones cleanly, misaligned out_fp4 rejects cleanly.
    gu_pad = torch.randn((M * (2 * K) + 3,), dtype=torch.bfloat16, device=dev)
    gu_mis = gu_pad[1 : 1 + M * (2 * K)].view(M, 2 * K)
    assert gu_mis.is_contiguous() and (gu_mis.data_ptr() & 15) != 0
    si_sw = torch.tensor([10.0], dtype=torch.float32, device=dev)
    sw_fp4_a, sw_sf_a = clt.swiglu_to_nvfp4_swizzled(gu_mis.clone(), si_sw)
    sw_fp4_m, sw_sf_m = clt.swiglu_to_nvfp4_swizzled(gu_mis, si_sw)
    assert torch.equal(sw_fp4_m, sw_fp4_a) and torch.equal(sw_sf_m, sw_sf_a)
    with pytest.raises(RuntimeError, match="8-byte aligned"):
        torch.ops.blackwell_turbo.swiglu_to_nvfp4_swizzled(gu_mis, si_sw, fp4_mis, sf_o)

    # 5. _get_a16_cublaslt_act_scratch must NOT alias default-stream buffers during capture
    from blackwell_turbo.integrations.sglang import linear_hooks as lh

    d_fp4, d_sf, d_al = lh._get_a16_cublaslt_act_scratch(dev, M, K)
    def_ptrs = {int(d_fp4.data_ptr()), int(d_sf.data_ptr()), int(d_al.data_ptr())}
    s_iso = torch.cuda.Stream(device=dev)
    g_iso = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_iso, stream=s_iso):
        c_fp4, c_sf, c_al = lh._get_a16_cublaslt_act_scratch(dev, M, K)
    cap_ptrs = {int(c_fp4.data_ptr()), int(c_sf.data_ptr()), int(c_al.data_ptr())}
    assert cap_ptrs.isdisjoint(def_ptrs), "_get_a16_cublaslt_act_scratch aliased default stream!"
