"""Unit tests for Wave 2C: Opt-In TEAL Sparsity, SGLang/vLLM v0.3 Wiring, and Frontier Benchmark Suite.

Runs natively on CPU-only Python without requiring PyTorch or CUDA hardware.
"""

from __future__ import annotations

import importlib.util
import json
import os
import random
import re
import sys
import types
from pathlib import Path
from unittest.mock import patch

import pytest

from blackwell_turbo.ops import teal

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ============================================================================
# 1. Opt-In TEAL Block-16/64 Activation Sparsity & Lossless Self-Drafting Mask
# ============================================================================
class TestTealSparsity:
    def test_default_off_and_env_toggle(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            assert teal.get_teal_sparsity_target() == 0.0
            assert teal.is_teal_enabled() is False
        with patch.dict(os.environ, {"BLACKWELL_TURBO_TEAL_SPARSITY": "0.40"}, clear=True):
            assert teal.get_teal_sparsity_target() == pytest.approx(0.40)
            assert teal.is_teal_enabled() is True
        with patch.dict(os.environ, {"BLACKWELL_TURBO_TEAL_SPARSITY": "0.99"}, clear=True):
            # Safety clamp to 0.95 max sparsity.
            assert teal.get_teal_sparsity_target() == pytest.approx(0.95)

    def test_tau_zero_is_bit_exact_dense(self) -> None:
        rng = random.Random(701)
        M, K, N = 4, 256, 64
        x = [[rng.uniform(-2.0, 2.0) for _ in range(K)] for _ in range(M)]
        w = [[rng.uniform(-1.0, 1.0) for _ in range(K)] for _ in range(N)]
        res = [[rng.uniform(-0.5, 0.5) for _ in range(N)] for _ in range(M)]

        for bsz in (16, 64):
            mask = teal.teal_block_mask_ref(x, tau=0.0, block_size=bsz)
            assert mask.num_active_k64 == K // 64
            assert mask.active_k64_ids == list(range(K // 64))
            assert mask.pruned_fraction == 0.0
            got, dram_frac = teal.teal_sparse_gemm_ref(
                x, w, mask.block_mask_bits, mask.active_k64_ids, block_size=bsz, residual=res
            )
            assert dram_frac == 1.0
            for m in range(M):
                for n in range(N):
                    dense = sum(x[m][k] * w[n][k] for k in range(K)) + res[m][n]
                    assert abs(got[m][n] - dense) < 1e-9

    def test_block64_and_block16_k_tile_skipping_exactness(self) -> None:
        """Verify inactive K64 tiles are completely skipped and active output matches masked dense."""
        rng = random.Random(702)
        M, K, N = 3, 512, 64
        # Make half of K64 tiles tiny (<= 0.05) and half large (~2.0).
        x = []
        for m in range(M):
            row = []
            for k64 in range(K // 64):
                amp = 0.03 if (k64 % 2 == 0) else 2.0
                row.extend(rng.uniform(-amp, amp) for _ in range(64))
            x.append(row)
        w = [[rng.uniform(-0.5, 0.5) for _ in range(K)] for _ in range(N)]

        mask64 = teal.teal_block_mask_ref(x, tau=0.25, block_size=64)
        assert mask64.active_k64_ids == [1, 3, 5, 7]
        assert mask64.num_active_k64 == 4
        assert mask64.pruned_fraction == pytest.approx(0.5)
        got64, dram64 = teal.teal_sparse_gemm_ref(
            x, w, mask64.block_mask_bits, mask64.active_k64_ids, block_size=64
        )
        assert dram64 == pytest.approx(0.5)
        for m in range(M):
            for n in range(N):
                expected = sum(
                    x[m][k64 * 64 + j] * w[n][k64 * 64 + j]
                    for k64 in (1, 3, 5, 7)
                    for j in range(64)
                )
                assert abs(got64[m][n] - expected) < 1e-9

        # Block-16 mask with 1 active 16-block inside tile 0 and 0 active inside tile 2.
        x[0][16:32] = [3.0] * 16
        mask16 = teal.teal_block_mask_ref(x, tau=0.25, block_size=16)
        assert 0 in mask16.active_k64_ids
        assert 2 not in mask16.active_k64_ids
        got16, dram16 = teal.teal_sparse_gemm_ref(
            x, w, mask16.block_mask_bits, mask16.active_k64_ids, block_size=16
        )
        assert dram16 == pytest.approx(5 / 8)
        for m in range(M):
            for n in range(N):
                exp16 = 0.0
                for b in range(K // 16):
                    if (mask16.block_mask_bits[b >> 5] >> (b & 31)) & 1:
                        exp16 += sum(x[m][b * 16 + j] * w[n][b * 16 + j] for j in range(16))
                assert abs(got16[m][n] - exp16) < 1e-9

    def test_teal_self_draft_50pct_quantile_mask(self) -> None:
        """Verify Layer 8 TEAL-50% self-draft quantile mask hits ~50% K-tile skip cleanly."""
        M, K = 2, 1024
        # Strictly increasing block amplitudes across all 16 K64 blocks.
        x = [[(k // 64 + 1) * 0.1 for k in range(K)] for _ in range(M)]
        res = teal.teal_self_draft_mask_ref(x, target_sparsity=0.50, block_size=64)
        assert res.num_active_k64 == 8
        assert res.active_k64_ids == list(range(8, 16))
        assert res.pruned_fraction == pytest.approx(0.50)

    def test_eligibility_boundaries(self) -> None:
        assert teal.is_teal_eligible(1, 64, 64, 64)
        assert teal.is_teal_eligible(16, 4096, 16384, 16)
        assert not teal.is_teal_eligible(0, 64, 64, 64)
        assert not teal.is_teal_eligible(17, 64, 64, 64)
        assert not teal.is_teal_eligible(4, 96, 64, 64)
        assert not teal.is_teal_eligible(4, 64, 96, 64)
        assert not teal.is_teal_eligible(4, 64, 64, 32)


# ============================================================================
# 2. SGLang & vLLM v0.3 Plugin Wiring (Stubbed Zero-GPU Tests)
# ============================================================================
class TestSglangAndVllmWiring:
    def test_sglang_linear_and_mlp_hooks_register_all_v03_targets(self) -> None:
        """Verify SGLang HookRegistry registers W4A4, W4A16/W4A8, FP8, INT8, and MoE hooks."""
        registered: dict[str, object] = {}

        class _HookType:
            AFTER = "AFTER"
            AROUND = "AROUND"

        class _HookRegistry:
            @staticmethod
            def register(target, fn, hook_type, required=False):
                registered[target] = (fn, hook_type, required)

        stub_torch = types.ModuleType("torch")
        stub_torch.nn = types.SimpleNamespace(Module=object)
        stub_torch.bfloat16 = "bf16"
        stub_torch.uint8 = "u8"
        stub_torch.int8 = "i8"
        stub_torch.float32 = "f32"
        stub_torch.Tensor = object
        stub_torch.device = lambda s: types.SimpleNamespace(type="cpu", index=None)
        stub_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
        stub_torch.ops = types.SimpleNamespace(blackwell_turbo=types.SimpleNamespace())

        sgl_srt = types.ModuleType("sglang.srt")
        sgl_plugins = types.ModuleType("sglang.srt.plugins")
        sgl_hreg = types.ModuleType("sglang.srt.plugins.hook_registry")
        sgl_hreg.HookRegistry = _HookRegistry
        sgl_hreg.HookType = _HookType

        if not (REPO_ROOT / "python/blackwell_turbo/integrations/sglang/linear_hooks.py").exists():
            pytest.skip("python/ source tree unavailable in clean-wheel test")
        bw_pkg = types.ModuleType("blackwell_turbo")
        bw_pkg.__path__ = [str(REPO_ROOT / "python" / "blackwell_turbo")]
        bw_ops = types.ModuleType("blackwell_turbo.ops")
        bw_ops.__path__ = [str(REPO_ROOT / "python" / "blackwell_turbo" / "ops")]
        bw_w4a4 = types.ModuleType("blackwell_turbo.ops.w4a4")
        bw_w4a4.w4a4_linear = lambda *a, **kw: None
        bw_w4a4.w4a4_mlp_prenorm = lambda *a, **kw: None
        bw_w4a4.w4a4_mlp_postnorm = lambda *a, **kw: None
        bw_w4a4.can_run_w4a4_mlp_prenorm = lambda *a, **kw: False
        bw_w4a4.can_run_w4a4_mlp_postnorm = lambda *a, **kw: False
        bw_w4a8 = types.ModuleType("blackwell_turbo.ops.w4a8")
        bw_w4a8.w4a8_linear = lambda *a, **kw: None
        bw_w4a16 = types.ModuleType("blackwell_turbo.ops.w4a16")
        bw_w4a16.w4a16_linear = lambda *a, **kw: None
        bw_w4a16.can_run_w4a16_postnorm_res = lambda *a, **kw: False
        bw_w4a16.w4a16_linear_postnorm_res = lambda *a, **kw: None
        bw_ws = types.ModuleType("blackwell_turbo.workspace")
        bw_ws.T4A_MAX_K = 32768
        bw_ws.T4A_MAX_M = 128
        bw_ws.is_sm120_device = lambda dev=None: True
        bw_ws.warmup = lambda *a, **kw: None
        bw_int = types.ModuleType("blackwell_turbo.integrations")
        bw_int.__path__ = [str(REPO_ROOT / "python" / "blackwell_turbo" / "integrations")]
        bw_sgl = types.ModuleType("blackwell_turbo.integrations.sglang")
        bw_sgl.__path__ = [str(REPO_ROOT / "python" / "blackwell_turbo" / "integrations" / "sglang")]

        mods = {
            "torch": stub_torch,
            "sglang": types.ModuleType("sglang"),
            "sglang.srt": sgl_srt,
            "sglang.srt.plugins": sgl_plugins,
            "sglang.srt.plugins.hook_registry": sgl_hreg,
            "blackwell_turbo": bw_pkg,
            "blackwell_turbo.ops": bw_ops,
            "blackwell_turbo.ops.w4a4": bw_w4a4,
            "blackwell_turbo.ops.w4a8": bw_w4a8,
            "blackwell_turbo.ops.w4a16": bw_w4a16,
            "blackwell_turbo.workspace": bw_ws,
            "blackwell_turbo.integrations": bw_int,
            "blackwell_turbo.integrations.sglang": bw_sgl,
        }
        saved = {k: sys.modules.get(k) for k in mods}
        sys.modules.update(mods)
        try:
            lh = _load_module(
                "blackwell_turbo.integrations.sglang.linear_hooks",
                REPO_ROOT / "python/blackwell_turbo/integrations/sglang/linear_hooks.py",
            )
            mh = _load_module(
                "blackwell_turbo.integrations.sglang.mlp_hooks",
                REPO_ROOT / "python/blackwell_turbo/integrations/sglang/mlp_hooks.py",
            )
            with patch.dict(os.environ, {}, clear=True):
                lh.register_linear_hooks()
                mh.register_mlp_hooks()

            # Check all expected v0.2 + v0.3 + Phase 4D SGLang targets registered as required=False.
            expected_targets = [
                "sglang.srt.layers.quantization.modelopt_quant.ModelOptFp4LinearMethod.apply",
                "sglang.srt.layers.quantization.modelopt_quant.ModelOptNvFp4A16LinearMethod.apply",
                "sglang.srt.layers.quantization.modelopt_quant.ModelOptFp8LinearMethod.process_weights_after_loading",
                "sglang.srt.layers.quantization.modelopt_quant.ModelOptFp8LinearMethod.apply",
                "sglang.srt.layers.quantization.fp8.Fp8LinearMethod.apply",
                "sglang.srt.layers.quantization.w8a8_int8.W8A8Int8LinearMethod.apply",
                "sglang.srt.layers.logits_processor.LogitsProcessor.forward",
                "sglang.srt.layers.sampler.Sampler.forward",
                "sglang.srt.models.qwen3.Qwen3MLP.forward",
                "sglang.srt.models.qwen3_5.Qwen3_5MLP.forward",
                "sglang.srt.models.qwen3_next.Qwen3NextMLP.forward",
                "sglang.srt.models.muse_glimmer.MuseGlimmerDecoderLayer.forward",
                "sglang.srt.models.qwen2.Qwen2Model.forward",
                "sglang.srt.models.qwen3.Qwen3Model.forward",
                "sglang.srt.models.qwen3_5.Qwen3_5TextModel.forward",
                "sglang.srt.models.gemma4.Gemma4TextModel.forward",
                "sglang.srt.models.qwen3_moe.Qwen3MoeSparseMoeBlock.__init__",
                "sglang.srt.models.qwen4_moe.Qwen4MoeSparseMoeBlock.forward",
                "sglang.srt.models.nemotron_h.NemotronHMoE.forward",
                "sglang.srt.models.deepseek_v2.DeepseekV2MoE.__init__",
                "sglang.srt.layers.moe.fused_moe_triton.layer.FusedMoE.forward",
            ]
            for tgt in expected_targets:
                assert tgt in registered, f"Missing HookRegistry target {tgt}"
                assert registered[tgt][2] is False, f"Target {tgt} must have required=False"
            # Gemma4MLP (GeGLU) and NemotronH (relu2) must NEVER be hooked into SwiGLU MLP fusion.
            assert "sglang.srt.models.gemma4.Gemma4MLP.forward" not in registered
            assert "sglang.srt.models.nemotron_h.NemotronHMLP.forward" not in registered

            # Verify default cuBLASLt min_m > 128 (preserves v0.2.0 M <= 128 narrow/wide contract).
            assert lh._select_cublaslt_min_m() == 129
            assert lh._screened_lmhead_mode() == "off"

            # Regression for #44 P0 #2: W4A16=0, W4A8=0, A16_CUBLASLT_PREFILL=0 MUST STILL register FP8 & INT8!
            registered.clear()
            with patch.dict(
                os.environ,
                {
                    "BLACKWELL_TURBO_W4A16": "0",
                    "BLACKWELL_TURBO_W4A8": "0",
                    "BLACKWELL_TURBO_A16_CUBLASLT_PREFILL": "0",
                },
                clear=True,
            ):
                lh.register_linear_hooks()
            assert "sglang.srt.layers.quantization.fp8.Fp8LinearMethod.process_weights_after_loading" in registered
            assert "sglang.srt.layers.quantization.fp8.Fp8LinearMethod.apply" in registered
            assert "sglang.srt.layers.quantization.w8a8_int8.W8A8Int8LinearMethod.process_weights_after_loading" in registered
            assert "sglang.srt.layers.quantization.w8a8_int8.W8A8Int8LinearMethod.apply" in registered
            assert "sglang.srt.layers.quantization.modelopt_quant.ModelOptNvFp4A16LinearMethod.apply" not in registered
        finally:
            sys.modules.pop("blackwell_turbo.integrations.sglang.linear_hooks", None)
            sys.modules.pop("blackwell_turbo.integrations.sglang.mlp_hooks", None)
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v

    def test_sglang_p0_regressions_cublaslt_fp8_square_int8_bf16_and_lmhead(self) -> None:
        """Regression suite for #44 P0 #1, #3, #9, #10 and P1 #15 on real PyTorch tensors."""
        torch = pytest.importorskip("torch")
        from blackwell_turbo.integrations.sglang import linear_hooks as lh
        from blackwell_turbo.integrations.sglang import mlp_hooks as mh
        from blackwell_turbo.integrations.vllm import linear_kernel as vlk

        class _CudaBox(torch.Tensor):
            @property
            def is_cuda(self) -> bool:
                return True

            @property
            def device(self):
                return types.SimpleNamespace(type="cuda", index=0)

            def to(self, *args, **kwargs):
                return super().to(*args, **kwargs).as_subclass(_CudaBox)

            def contiguous(self, *args, **kwargs):
                return super().contiguous(*args, **kwargs).as_subclass(_CudaBox)

            def clone(self, *args, **kwargs):
                return super().clone(*args, **kwargs).as_subclass(_CudaBox)

            def view(self, *args, **kwargs):
                return super().view(*args, **kwargs).as_subclass(_CudaBox)

            def reshape(self, *args, **kwargs):
                return super().reshape(*args, **kwargs).as_subclass(_CudaBox)

            def squeeze(self, *args, **kwargs):
                return super().squeeze(*args, **kwargs).as_subclass(_CudaBox)

            def float(self):
                return super().float().as_subclass(_CudaBox)

        def _cuda_t(t: torch.Tensor) -> torch.Tensor:
            return t.as_subclass(_CudaBox)

        # 1) Regression for #44 P0 #9: lm_head_module != None MUST NEVER call vocab_topk on hidden states!
        vtopk_called = {"count": 0}
        fake_vtopk = types.SimpleNamespace(
            can_run_logit_softcap_topk64=lambda *a, **kw: True,
            logit_softcap_topk64=lambda *a, **kw: vtopk_called.__setitem__("count", vtopk_called["count"] + 1) or ("bad",),
        )
        hidden = torch.randn(4, 256, dtype=torch.bfloat16)
        dummy_lm_head = types.SimpleNamespace(weight=torch.randn(1024, 256, dtype=torch.bfloat16))
        with patch.dict(os.environ, {"BLACKWELL_TURBO_SCREENED_LMHEAD": "off", "BLACKWELL_TURBO_VOCAB_TOPK": "1"}):
            with patch.object(lh, "_try_import_v03_op", side_effect=lambda m: fake_vtopk if m == "vocab_topk" else None):
                assert lh.apply_vocab_topk_or_screened_lmhead(hidden, lm_head_module=dummy_lm_head) is None
                assert vtopk_called["count"] == 0
            with patch.object(vlk, "_try_import_v03_op", side_effect=lambda m: fake_vtopk if m == "vocab_topk" else None):
                assert vlk.apply_vllm_vocab_topk_or_screened(hidden, lm_head_module=dummy_lm_head) is None
                assert vtopk_called["count"] == 0

        # 2) Regression for #44 P0 #3: Square [256, 256] transposed [K, N] FP8 weight MUST be rejected!
        w_orig = torch.arange(256 * 256, dtype=torch.int64).remainder(251).to(torch.uint8).reshape(256, 256)
        w_transposed = w_orig.t().contiguous()
        probes = lh._capture_rowmajor_probes(w_orig)
        assert lh._matches_rowmajor_probes(w_orig, probes) is True
        assert lh._matches_rowmajor_probes(w_transposed, probes) is False

        # 3) Regression for #44 P0 #1: M=256 cuBLASLt quant cleanly falls back if bf16_to_fp4_quant rejects M>128,
        #    and succeeds with M_pad=256 swizzled scales when bf16_to_fp4_quant accepts arbitrary M.
        clt_stub = types.SimpleNamespace(swizzled_sf_shape=lambda m, k: (((m + 127) // 128) * 128, (((k // 16) + 3) // 4) * 4))
        x_256 = torch.randn(256, 256, dtype=torch.bfloat16)
        s_inv = torch.ones(1, dtype=torch.float32)

        def _reject_m128(*args):
            raise RuntimeError("M must be in [1, 128], got 256")

        lh._BF16_TO_FP4_LARGE_M_OK = None
        orig_ops = torch.ops
        torch.ops = types.SimpleNamespace(blackwell_turbo=types.SimpleNamespace(bf16_to_fp4_quant=_reject_m128))  # type: ignore[assignment]
        try:
            q_fp4, q_sf = lh._quantize_bf16_to_nvfp4_for_cublaslt(x_256, s_inv, 256, 256, clt_stub)
            assert q_fp4 is None and q_sf is None
            assert lh._BF16_TO_FP4_LARGE_M_OK is False

            # Now test arbitrary-M bf16_to_fp4_quant succeeding with M_pad=256.
            seen_shapes = []
            def _accept_any_m(x_in, si, out_fp4, out_sf):
                seen_shapes.append((tuple(out_fp4.shape), tuple(out_sf.shape)))

            lh._BF16_TO_FP4_LARGE_M_OK = None
            torch.ops = types.SimpleNamespace(blackwell_turbo=types.SimpleNamespace(bf16_to_fp4_quant=_accept_any_m))  # type: ignore[assignment]
            q_fp4_ok, q_sf_ok = lh._quantize_bf16_to_nvfp4_for_cublaslt(x_256, s_inv, 256, 256, clt_stub)
            assert q_fp4_ok is not None and q_sf_ok is not None
            assert seen_shapes == [((256, 128), (256, 16))]
            assert lh._BF16_TO_FP4_LARGE_M_OK is True
        finally:
            torch.ops = orig_ops  # type: ignore[assignment]
            lh._BF16_TO_FP4_LARGE_M_OK = None

        # 4) Regression for #44 P0 #10: _try_run_teal_sparse_down_proj must NOT call .item() (CUDA-graph safe!).
        teal_calls = {"fused": 0, "gemm": 0}
        class _NoItemTensor:
            def item(self):
                raise AssertionError("Host sync .item() forbidden inside TEAL sparse down_proj!")

        fake_teal_mod = types.SimpleNamespace(
            get_teal_sparsity_target=lambda: 0.50,
            is_teal_eligible=lambda m, n, k, block_size=64: True,
            teal_self_draft_mask_and_quant=lambda x, si, target_sparsity, block_size: (
                teal_calls.__setitem__("fused", teal_calls["fused"] + 1)
                or (torch.empty((2, 128), dtype=torch.uint8), torch.empty((128, 16), dtype=torch.uint8), None, torch.empty((4,), dtype=torch.int32), torch.empty((1,), dtype=torch.int32), _NoItemTensor())
            ),
            teal_sparse_w4a4_gemm=lambda *a, **kw: teal_calls.__setitem__("gemm", teal_calls["gemm"] + 1) or torch.zeros((2, 128), dtype=torch.bfloat16),
        )
        dn_stub = types.SimpleNamespace(
            weight=torch.empty((128, 128), dtype=torch.uint8),
            weight_scale_interleaved=torch.empty((128, 16), dtype=torch.uint8),
            alpha=torch.ones(1, dtype=torch.float32),
            input_scale_inv=torch.ones(1, dtype=torch.float32),
        )
        with patch.object(mh, "_try_import_v03_op", return_value=fake_teal_mod):
            with patch.object(mh, "_has_native_op", return_value=True):
                res_teal = mh._try_run_teal_sparse_down_proj(torch.randn(2, 256, dtype=torch.bfloat16), dn_stub)
                assert res_teal is not None
                assert teal_calls == {"fused": 1, "gemm": 1}

        # 5) Regression for #44 P1 #15: SGLang INT8 hook dispatches on BF16 x (not dead-coded on int8 x!).
        registered_hooks: dict[str, object] = {}
        class _HT:
            AFTER = "AFTER"
            AROUND = "AROUND"
        class _HR:
            @staticmethod
            def register(target, fn, hook_type, required=False):
                registered_hooks[target] = fn

        sgl_mod = types.ModuleType("sglang.srt.plugins.hook_registry")
        sgl_mod.HookRegistry = _HR
        sgl_mod.HookType = _HT
        int8_dispatched = {"count": 0}
        fake_int8_mod = types.SimpleNamespace(
            is_int8_swapab_eligible=lambda m, n, k: True,
            get_int8_scratch=lambda dev, m, n, k: {
                "act_i8": torch.empty((m, k), dtype=torch.int8),
                "act_sc": torch.empty((m,), dtype=torch.float32),
                "partials": torch.empty((4 * m * n,), dtype=torch.float32),
            },
            int8_swapab_gemm=lambda act_i8, act_sc, w, ws, partials=None: (
                int8_dispatched.__setitem__("count", int8_dispatched["count"] + 1)
                or torch.zeros((act_i8.shape[0], w.shape[0]), dtype=torch.bfloat16)
            ),
        )
        with patch.dict(sys.modules, {
            "sglang": types.ModuleType("sglang"),
            "sglang.srt": types.ModuleType("sglang.srt"),
            "sglang.srt.plugins": types.ModuleType("sglang.srt.plugins"),
            "sglang.srt.plugins.hook_registry": sgl_mod,
        }):
            with patch.dict(os.environ, {"BLACKWELL_TURBO_INT8": "1", "BLACKWELL_TURBO_W4A16": "0"}):
                lh.register_linear_hooks()
        int8_apply = registered_hooks["sglang.srt.layers.quantization.w8a8_int8.W8A8Int8LinearMethod.apply"]
        int8_layer = types.SimpleNamespace(
            _bw_int8_nk_ok=True,
            weight=_cuda_t(torch.randint(-5, 5, (128, 256), dtype=torch.int8)),
            _bw_int8_w_scale=_cuda_t(torch.ones(128, dtype=torch.float32)),
        )
        bf16_x = _cuda_t(torch.randn(2, 256, dtype=torch.bfloat16))
        with patch.object(lh, "is_sm120_device", return_value=True):
            with patch.object(lh, "_has_native_op", side_effect=lambda name: name == "int8_swapab_gemm"):
                with patch.object(lh, "_try_import_v03_op", side_effect=lambda m: fake_int8_mod if m == "int8" else None):
                    out_i8 = int8_apply(lambda *a: (_ for _ in ()).throw(AssertionError("Should not fall back!")), object(), int8_layer, bf16_x, None)
                    assert tuple(out_i8.shape) == (2, 128)
                    assert int8_dispatched["count"] == 1

    def test_vllm_fx_mlp_and_add_norm_fusion_passes(self) -> None:
        """Regression for #44 P0 #8: vLLM FX passes match prequant + auto_functionalized + FP8 safely with runtime guards."""
        import operator as _op
        torch = pytest.importorskip("torch")
        from torch import fx
        from blackwell_turbo.integrations.vllm import mlp_fusion_pass as mfp

        mfp._ensure_guarded_fusion_ops()

        def _fake_silu_and_mul(x):
            return x

        def _fake_scaled_fp4_quant(x, scale_inv, is_sf_swizzled_layout=True, padded_n=0):
            return (x, scale_inv)

        def _fake_auto_functionalized(op, **kwargs):
            return (None, kwargs["input"], kwargs["residual"])

        def _fake_fused_add_rms_norm():
            pass

        ns_real = torch.ops.blackwell_turbo
        fake_ns = types.SimpleNamespace(
            w4a4_linear=types.SimpleNamespace(default=lambda *a: a[0]),
            w4a4_mlp_prenorm=types.SimpleNamespace(default=lambda *a: a[0]),
            w4a4_mlp_prenorm_fused_c=types.SimpleNamespace(default=lambda *a: a[0]),
            vllm_w4a4_prequant_linear=types.SimpleNamespace(default=lambda *a: a[0]),
            fused_add_rmsnorm_fp4_quant=types.SimpleNamespace(default=lambda *a: None),
            fp8_swapab_gemm=types.SimpleNamespace(default=lambda *a: None),
            fp8_linear=ns_real.fp8_linear,
            fp8_fused_gate_up_swiglu_quant=types.SimpleNamespace(default=lambda *a: a[0]),
            vllm_guarded_w4a4_mlp_prenorm=ns_real.vllm_guarded_w4a4_mlp_prenorm,
            vllm_guarded_w4a4_prequant_mlp_prenorm=ns_real.vllm_guarded_w4a4_prequant_mlp_prenorm,
            vllm_guarded_fused_add_rmsnorm_fp4_quant=ns_real.vllm_guarded_fused_add_rmsnorm_fp4_quant,
            vllm_guarded_fp8_mlp_prenorm=ns_real.vllm_guarded_fp8_mlp_prenorm,
        )

        orig_ops = torch.ops
        torch.ops = types.SimpleNamespace(blackwell_turbo=fake_ns)  # type: ignore[assignment]
        try:
            # 1) Match ACTUAL vLLM prequant FX pattern including view/reshape wrappers (#64 P1 #7)
            #    and verify separate gu_max_m=64 vs dn_max_m=128 are preserved!
            g_preq = fx.Graph()
            x_fp4 = g_preq.placeholder("x_fp4")
            x_sf = g_preq.placeholder("x_sf")
            gu_w, gu_sf, gu_a = g_preq.placeholder("gu_w"), g_preq.placeholder("gu_sf"), g_preq.placeholder("gu_a")
            dn_w, dn_sf, dn_a, dn_s = g_preq.placeholder("dn_w"), g_preq.placeholder("dn_sf"), g_preq.placeholder("dn_a"), g_preq.placeholder("dn_s")
            gu = g_preq.call_function(fake_ns.vllm_w4a4_prequant_linear.default, args=(x_fp4, x_sf, gu_w, gu_sf, gu_a, 1024, 64, None, False, False))
            gu_v = g_preq.call_method("view", args=(gu, -1, 1024))
            act = g_preq.call_function(_fake_silu_and_mul, args=(gu_v,))
            q = g_preq.call_function(_fake_scaled_fp4_quant, args=(act, dn_s), kwargs={"is_sf_swizzled_layout": True, "padded_n": 512})
            q_fp4_raw = g_preq.call_function(_op.getitem, args=(q, 0))
            q_fp4 = g_preq.call_method("reshape", args=(q_fp4_raw, -1, 256))
            q_sf = g_preq.call_function(_op.getitem, args=(q, 1))
            dn = g_preq.call_function(fake_ns.vllm_w4a4_prequant_linear.default, args=(q_fp4, q_sf, dn_w, dn_sf, dn_a, 256, 128, None, False, True))
            g_preq.output(dn)
            assert mfp.apply_w4a4_mlp_fusion_pass(g_preq) == 1
            call_nodes = [n for n in g_preq.nodes if n.op == "call_function"]
            assert [n.target for n in call_nodes] == [ns_real.vllm_guarded_w4a4_prequant_mlp_prenorm.default]
            # gu_max_m=64, dn_max_m=128, use_flashinfer_fallback=True preserved separately!
            assert call_nodes[0].args[11] == 64
            assert call_nodes[0].args[12] == 128
            assert call_nodes[0].args[13] is True

            # 2) Match BF16 w4a4_linear -> silu_and_mul -> w4a4_linear (with dn_out_size=0, #64 P0 #2).
            g_bf = fx.Graph()
            x = g_bf.placeholder("x")
            gw, gsf, ga, gs = g_bf.placeholder("gw"), g_bf.placeholder("gsf"), g_bf.placeholder("ga"), g_bf.placeholder("gs")
            dw, dsf, da, ds = g_bf.placeholder("dw"), g_bf.placeholder("dsf"), g_bf.placeholder("da"), g_bf.placeholder("ds")
            n_gu = g_bf.call_function(fake_ns.w4a4_linear.default, args=(x, gw, gsf, ga, gs))
            n_act = g_bf.call_function(_fake_silu_and_mul, args=(n_gu,))
            n_dn = g_bf.call_function(fake_ns.w4a4_linear.default, args=(n_act, dw, dsf, da, ds))
            g_bf.output(n_dn)
            assert mfp.apply_w4a4_mlp_fusion_pass(g_bf) == 1
            assert [n.target for n in g_bf.nodes if n.op == "call_function"] == [
                ns_real.vllm_guarded_w4a4_mlp_prenorm.default
            ]

            # 3) Match Inductor auto_functionalized(fused_add_rms_norm) -> scaled_fp4_quant,
            #    and reject mismatched is_sf_swizzled_layout=False / padded_n (#64 P0 #3).
            g_af = fx.Graph()
            raw_x = g_af.placeholder("raw_x")
            res = g_af.placeholder("res")
            nw = g_af.placeholder("nw")
            si = g_af.placeholder("si")
            af = g_af.call_function(_fake_auto_functionalized, args=(_fake_fused_add_rms_norm,), kwargs={"input": raw_x, "residual": res, "weight": nw, "epsilon": 1e-6})
            normed = g_af.call_function(_op.getitem, args=(af, 1))
            new_res = g_af.call_function(_op.getitem, args=(af, 2))
            qf = g_af.call_function(_fake_scaled_fp4_quant, args=(normed, si), kwargs={"is_sf_swizzled_layout": True, "padded_n": 0})
            fp4_out = g_af.call_function(_op.getitem, args=(qf, 0))
            sf_out = g_af.call_function(_op.getitem, args=(qf, 1))
            g_af.output((new_res, fp4_out, sf_out))
            assert mfp.apply_fused_add_rmsnorm_fp4_pass(g_af) == 1
            targets_af = [n.target for n in g_af.nodes if n.op == "call_function"]
            assert ns_real.vllm_guarded_fused_add_rmsnorm_fp4_quant.default in targets_af
            assert _fake_auto_functionalized not in targets_af

            # Non-swizzled scaled_fp4_quant must NOT be fused!
            g_af_bad = fx.Graph()
            rx_b, res_b, nw_b, si_b = g_af_bad.placeholder("x"), g_af_bad.placeholder("r"), g_af_bad.placeholder("w"), g_af_bad.placeholder("s")
            af_b = g_af_bad.call_function(_fake_auto_functionalized, args=(_fake_fused_add_rms_norm,), kwargs={"input": rx_b, "residual": res_b, "weight": nw_b, "epsilon": 1e-6})
            n_b = g_af_bad.call_function(_op.getitem, args=(af_b, 1))
            q_b = g_af_bad.call_function(_fake_scaled_fp4_quant, args=(n_b, si_b), kwargs={"is_sf_swizzled_layout": False})
            g_af_bad.output((g_af_bad.call_function(_op.getitem, args=(q_b, 0)),))
            assert mfp.apply_fused_add_rmsnorm_fp4_pass(g_af_bad) == 0

            # 4) FP8 MLP fusion pass (#64 P0 #1):
            #    4a) Raw void in-place fp8_swapab_gemm MUST NOT match!
            g_fp8_void = fx.Graph()
            af8, asc = g_fp8_void.placeholder("af8"), g_fp8_void.placeholder("asc")
            gwf, gsf8, dwf, dsf8 = g_fp8_void.placeholder("gwf"), g_fp8_void.placeholder("gsf8"), g_fp8_void.placeholder("dwf"), g_fp8_void.placeholder("dsf8")
            fg_v = g_fp8_void.call_function(fake_ns.fp8_swapab_gemm.default, args=(af8, asc, gwf, gsf8, 1))
            fa_v = g_fp8_void.call_function(_fake_silu_and_mul, args=(fg_v,))
            fd_v = g_fp8_void.call_function(fake_ns.fp8_swapab_gemm.default, args=(fa_v, asc, dwf, dsf8, 1))
            g_fp8_void.output(fd_v)
            assert mfp.apply_fp8_mlp_fusion_pass(g_fp8_void) == 0

            #    4b) Pure-functional fp8_linear with scale_mode=1 MATCHES!
            g_fp8_fn = fx.Graph()
            af8, asc = g_fp8_fn.placeholder("af8"), g_fp8_fn.placeholder("asc")
            gwf, gsf8, dwf, dsf8 = g_fp8_fn.placeholder("gwf"), g_fp8_fn.placeholder("gsf8"), g_fp8_fn.placeholder("dwf"), g_fp8_fn.placeholder("dsf8")
            fg = g_fp8_fn.call_function(fake_ns.fp8_linear.default, args=(af8, asc, gwf, gsf8, 1))
            fa = g_fp8_fn.call_function(_fake_silu_and_mul, args=(fg,))
            fd = g_fp8_fn.call_function(fake_ns.fp8_linear.default, args=(fa, asc, dwf, dsf8, 1))
            g_fp8_fn.output(fd)
            assert mfp.apply_fp8_mlp_fusion_pass(g_fp8_fn) == 1
            assert [n.target for n in g_fp8_fn.nodes if n.op == "call_function"] == [
                ns_real.vllm_guarded_fp8_mlp_prenorm.default
            ]

            #    4c) Inductor auto_functionalized(fp8_swapab_gemm) -> silu_and_mul -> auto_functionalized(quant_bf16_to_fp8_1x128) -> auto_functionalized(fp8_swapab_gemm) MATCHES!
            def _fake_quant_bf16_to_fp8_1x128():
                pass
            def _fake_fp8_swapab_gemm():
                pass
            g_fp8_af = fx.Graph()
            af8, asc = g_fp8_af.placeholder("af8"), g_fp8_af.placeholder("asc")
            gwf, gsf8, dwf, dsf8 = g_fp8_af.placeholder("gwf"), g_fp8_af.placeholder("gsf8"), g_fp8_af.placeholder("dwf"), g_fp8_af.placeholder("dsf8")
            p0, o0, q0, qs0, p1, o1 = [g_fp8_af.placeholder(nm) for nm in ("p0", "o0", "q0", "qs0", "p1", "o1")]
            af_gu = g_fp8_af.call_function(_fake_auto_functionalized, args=(_fake_fp8_swapab_gemm,), kwargs={"act_fp8": af8, "act_scale": asc, "w_fp8": gwf, "w_scale": gsf8, "scale_mode": 1, "residual": None, "partials": p0, "out": o0})
            gu_out_n = g_fp8_af.call_function(_op.getitem, args=(af_gu, 2))
            act_n = g_fp8_af.call_function(_fake_silu_and_mul, args=(gu_out_n,))
            af_q = g_fp8_af.call_function(_fake_auto_functionalized, args=(_fake_quant_bf16_to_fp8_1x128,), kwargs={"x": act_n, "out_fp8": q0, "out_scale": qs0})
            mq = g_fp8_af.call_function(_op.getitem, args=(af_q, 1))
            ms = g_fp8_af.call_function(_op.getitem, args=(af_q, 2))
            af_dn = g_fp8_af.call_function(_fake_auto_functionalized, args=(_fake_fp8_swapab_gemm,), kwargs={"act_fp8": mq, "act_scale": ms, "w_fp8": dwf, "w_scale": dsf8, "scale_mode": 1, "residual": None, "partials": p1, "out": o1})
            dn_out_n = g_fp8_af.call_function(_op.getitem, args=(af_dn, 2))
            g_fp8_af.output(dn_out_n)
            assert mfp.apply_fp8_mlp_fusion_pass(g_fp8_af) == 1
            assert [n.target for n in g_fp8_af.nodes if n.op == "call_function"] == [
                ns_real.vllm_guarded_fp8_mlp_prenorm.default
            ]

            #    4d) scale_mode == 0 without static down_in_scale_inv MUST NOT fuse!
            g_fp8_m0 = fx.Graph()
            af8, asc = g_fp8_m0.placeholder("af8"), g_fp8_m0.placeholder("asc")
            gwf, gsf8, dwf, dsf8 = g_fp8_m0.placeholder("gwf"), g_fp8_m0.placeholder("gsf8"), g_fp8_m0.placeholder("dwf"), g_fp8_m0.placeholder("dsf8")
            fg0 = g_fp8_m0.call_function(fake_ns.fp8_linear.default, args=(af8, asc, gwf, gsf8, 0))
            fa0 = g_fp8_m0.call_function(_fake_silu_and_mul, args=(fg0,))
            fd0 = g_fp8_m0.call_function(fake_ns.fp8_linear.default, args=(fa0, asc, dwf, dsf8, 0))
            g_fp8_m0.output(fd0)
            assert mfp.apply_fp8_mlp_fusion_pass(g_fp8_m0) == 0
        finally:
            torch.ops = orig_ops  # type: ignore[assignment]

        # 5) Runtime tests for #64 P0 #1, P0 #2, P0 #3:
        # 5a) Guarded fused_add_rmsnorm_fp4_quant emits torch.float8_e4m3fn out_sf, never mutates residual,
        #     and raises RuntimeError (never returns uninitialized garbage) when no quantizer exists!
        rx = torch.randn(200, 256, dtype=torch.bfloat16)
        rr = torch.randn(200, 256, dtype=torch.bfloat16)
        rr_before = rr.clone()
        nw_t = torch.ones(256, dtype=torch.bfloat16)
        si_t = torch.ones(1, dtype=torch.float32)

        with pytest.raises(RuntimeError, match="scaled_fp4_quant"):
            ns_real.vllm_guarded_fused_add_rmsnorm_fp4_quant(rx, rr, nw_t, si_t, 1e-6)

        vllm_custom_stub = types.ModuleType("vllm._custom_ops")
        def _stub_scaled_fp4_quant(inp, s_inv, is_sf_swizzled_layout=True, padded_n=0):
            mm, hh = int(inp.shape[0]), int(inp.shape[1])
            mp = ((mm + 127) // 128) * 128
            kp = (((hh // 16) + 3) // 4) * 4
            return (
                torch.zeros((mm, hh // 2), dtype=torch.uint8),
                torch.zeros((mp, kp), dtype=torch.uint8).view(torch.float8_e4m3fn),
            )
        vllm_custom_stub.scaled_fp4_quant = _stub_scaled_fp4_quant  # type: ignore[attr-defined]
        with patch.dict(sys.modules, {"vllm": types.ModuleType("vllm"), "vllm._custom_ops": vllm_custom_stub}):
            new_r, out_fp4, out_sf = ns_real.vllm_guarded_fused_add_rmsnorm_fp4_quant(rx, rr, nw_t, si_t, 1e-6)
            assert torch.equal(rr, rr_before), "Functional op must NEVER mutate input residual!"
            assert tuple(new_r.shape) == (200, 256)
            assert tuple(out_fp4.shape) == (200, 128)
            assert tuple(out_sf.shape) == (256, 16)
            assert out_sf.dtype == torch.float8_e4m3fn

        # 5b) FakeTensor check for P0 #2 (output_size=0 -> resolves dn_w.shape[0]) and P0 #3 (float8_e4m3fn out_sf).
        from torch._subclasses.fake_tensor import FakeTensorMode
        with FakeTensorMode():
            fx_in = torch.empty((4, 256), dtype=torch.bfloat16)
            f_gu_w = torch.empty((512, 128), dtype=torch.uint8)
            f_gu_sf = torch.empty((512, 16), dtype=torch.uint8)
            f_dn_w = torch.empty((256, 128), dtype=torch.uint8)
            f_dn_sf = torch.empty((256, 16), dtype=torch.uint8)
            f_sc = torch.empty((1,), dtype=torch.float32)
            f_out = ns_real.vllm_guarded_w4a4_mlp_prenorm(
                fx_in, f_gu_w, f_gu_sf, f_sc, f_sc, f_dn_w, f_dn_sf, f_sc, f_sc, 0, 128
            )
            assert tuple(f_out.shape) == (4, 256), f"output_size=0 must resolve to dn_w.shape[0], got {f_out.shape}"
            _, _, f_sf = ns_real.vllm_guarded_fused_add_rmsnorm_fp4_quant(
                fx_in, fx_in, torch.empty((256,), dtype=torch.bfloat16), f_sc, 1e-6
            )
            assert f_sf.dtype == torch.float8_e4m3fn

        # 5c) Guarded FP8 MLP prefill fallback (#64 P0 #1): M=80 > 64 MUST NOT raise RuntimeError!
        m_pre, h_pre, i_pre = 80, 128, 128
        m_pad = (m_pre + 3) & ~3
        act_f8 = torch.ones((m_pre, h_pre), dtype=torch.float32).to(torch.float8_e4m3fn).view(torch.uint8)
        act_sc = torch.full((h_pre // 128, m_pad), 0.25, dtype=torch.float32)
        gu_w_f8 = torch.ones((2 * i_pre, h_pre), dtype=torch.float32).to(torch.float8_e4m3fn).view(torch.uint8)
        gu_sc_f8 = torch.full(((2 * i_pre) // 128, h_pre // 128), 0.125, dtype=torch.float32)
        dn_w_f8 = torch.ones((h_pre, i_pre), dtype=torch.float32).to(torch.float8_e4m3fn).view(torch.uint8)
        dn_sc_f8 = torch.full((h_pre // 128, i_pre // 128), 0.125, dtype=torch.float32)
        fp8_pre_out = ns_real.vllm_guarded_fp8_mlp_prenorm(
            act_f8, act_sc, gu_w_f8, gu_sc_f8, dn_w_f8, dn_sc_f8, True, None
        )
        assert tuple(fp8_pre_out.shape) == (m_pre, h_pre)
        assert fp8_pre_out.dtype == torch.bfloat16
        assert torch.isfinite(fp8_pre_out).all()

    def test_fp8_int8_scratch_idempotency_and_capture_fallback(self) -> None:
        """Regression for #64 P0 #4 & P2 #9: idempotent warmup, capture default-stream reuse, int8 _nk_ok guard."""
        torch = pytest.importorskip("torch")
        from blackwell_turbo.ops import fp8 as fp8_mod
        from blackwell_turbo.ops import int8 as int8_mod
        from blackwell_turbo.integrations.sglang import linear_hooks as lh

        fp8_mod._FP8_SCRATCH_CACHE.clear()
        int8_mod._INT8_SCRATCH_CACHE.clear()
        dev = torch.device("cpu")

        # Idempotent warmup: second call must keep exact same underlying buffer pointers!
        fp8_mod.warmup_fp8_scratch(dev, max_m=8, max_k=256, max_n=256)
        p1 = {k: v.data_ptr() for k, v in fp8_mod._FP8_SCRATCH_CACHE[(0, 0)].items()}
        fp8_mod.warmup_fp8_scratch(dev, max_m=8, max_k=256, max_n=256)
        p2 = {k: v.data_ptr() for k, v in fp8_mod._FP8_SCRATCH_CACHE[(0, 0)].items()}
        assert p1 == p2

        int8_mod.warmup_int8_scratch(dev, max_m=8, max_k=256, max_n=256)
        ip1 = {k: v.data_ptr() for k, v in int8_mod._INT8_SCRATCH_CACHE[(0, 0)].items()}
        int8_mod.warmup_int8_scratch(dev, max_m=8, max_k=256, max_n=256)
        ip2 = {k: v.data_ptr() for k, v in int8_mod._INT8_SCRATCH_CACHE[(0, 0)].items()}
        assert ip1 == ip2

        # Capture on transient stream (stream_id=999) falls back to pre-warmed default stream (0, 0)!
        with patch.object(fp8_mod, "_is_capturing", return_value=True):
            with patch.object(fp8_mod, "_fp8_stream_key", return_value=(0, 999)):
                with patch.object(fp8_mod, "_fp8_default_stream_key", return_value=(0, 0)):
                    mlp_s = fp8_mod.get_fp8_mlp_scratch(dev, m=4, h=256, i_dim=256)
                    assert mlp_s["act_fp8"].data_ptr() == p1["act_fp8"]
                    assert mlp_s["mid_fp8"].data_ptr() == p1["mid_fp8"]
                    assert mlp_s["partials"].data_ptr() == p1["partials"]

        with patch.object(int8_mod, "_is_capturing", return_value=True):
            with patch.object(int8_mod, "_int8_stream_key", return_value=(0, 999)):
                with patch.object(int8_mod, "_int8_default_stream_key", return_value=(0, 0)):
                    i8_s = int8_mod.get_int8_scratch(dev, m=4, n=256, k=256)
                    assert i8_s["act_i8"].data_ptr() == ip1["act_i8"]
                    assert i8_s["partials"].data_ptr() == ip1["partials"]

        # Regression for #64 P2 #9: int8 prequant branch must respect _bw_int8_nk_ok!
        registered_hooks: dict[str, object] = {}
        class _HT:
            AFTER = "AFTER"
            AROUND = "AROUND"
        class _HR:
            @staticmethod
            def register(target, fn, hook_type, required=False):
                registered_hooks[target] = fn
        sgl_mod = types.ModuleType("sglang.srt.plugins.hook_registry")
        sgl_mod.HookRegistry = _HR
        sgl_mod.HookType = _HT
        with patch.dict(sys.modules, {
            "sglang": types.ModuleType("sglang"),
            "sglang.srt": types.ModuleType("sglang.srt"),
            "sglang.srt.plugins": types.ModuleType("sglang.srt.plugins"),
            "sglang.srt.plugins.hook_registry": sgl_mod,
        }):
            with patch.dict(os.environ, {"BLACKWELL_TURBO_INT8": "1", "BLACKWELL_TURBO_W4A16": "0", "BLACKWELL_TURBO_A16_CUBLASLT_PREFILL": "0"}):
                lh.register_linear_hooks()
        int8_apply = registered_hooks["sglang.srt.layers.quantization.w8a8_int8.W8A8Int8LinearMethod.apply"]

        class _FakeCudaT(torch.Tensor):
            @property
            def is_cuda(self) -> bool:
                return True

        bad_layer = types.SimpleNamespace(
            _bw_int8_nk_ok=False,
            weight=torch.randint(-5, 5, (128, 128), dtype=torch.int8).as_subclass(_FakeCudaT),
            _bw_int8_w_scale=torch.ones(128, dtype=torch.float32).as_subclass(_FakeCudaT),
            _bw_act_scale=torch.ones(2, dtype=torch.float32).as_subclass(_FakeCudaT),
        )
        x_i8 = torch.randint(-5, 5, (2, 128), dtype=torch.int8).as_subclass(_FakeCudaT)
        fallback_called = {"ok": False}
        with patch.object(lh, "is_sm120_device", return_value=True):
            with patch.object(lh, "_has_native_op", return_value=True):
                int8_apply(lambda *a: fallback_called.__setitem__("ok", True), object(), bad_layer, x_i8, None)
        assert fallback_called["ok"] is True

    def test_a16_dynamic_cublaslt_swizzle_scale_parity_and_t4b_prefill_scratch(self) -> None:
        """Verify Phase-0B W4A16 Dynamic-AMAX cuBLASLt swizzle + w_global_scale direction + T4B M=8192 scratch."""
        torch = pytest.importorskip("torch")
        from blackwell_turbo.integrations.sglang import linear_hooks as lh
        from blackwell_turbo.ops import cublaslt_nvfp4 as clt_ops
        from blackwell_turbo.ops import fp8 as fp8_ops

        # 1) Bit-exact match between swizzle_nvfp4_scale_128x4 and cublaslt_nvfp4.sf_offset_128x4.
        for n_rows, k_elems in ((256, 256), (208, 256), (144, 192)):
            k_sf = k_elems // 16
            rm = torch.randint(1, 120, (n_rows, k_sf), dtype=torch.uint8)
            swiz = lh.swizzle_nvfp4_scale_128x4(rm)
            n_pad, k_sf_pad = clt_ops.swizzled_sf_shape(n_rows, k_elems)
            assert tuple(swiz.shape) == (n_pad, k_sf_pad)
            flat = swiz.reshape(-1)
            for r in range(n_rows):
                for g in range(k_sf):
                    off = clt_ops.sf_offset_128x4(r, g, k_sf_pad)
                    assert int(flat[off].item()) == int(rm[r, g].item())
            # Padded rows must be strictly 0.
            for r in range(n_rows, n_pad):
                for g in range(k_sf_pad):
                    off = clt_ops.sf_offset_128x4(r, g, k_sf_pad)
                    assert int(flat[off].item()) == 0

        # 2) Strict algebraic & numerical proof of w_global_scale direction vs sm120_w4a16_swapab.cuh:
        #    W_real = (W_e2m1 * W_sf) * w_global_scale -> alpha = (safe_amax / (448*6)) * w_global_scale!
        e2m1_lut = torch.tensor(
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
            dtype=torch.float32,
        )
        gen = torch.Generator().manual_seed(2026)
        M, K, N = 16, 128, 32
        x_2d = (torch.randn((M, K), generator=gen, dtype=torch.float32) * 3.5).to(torch.bfloat16)
        w_nibs = torch.randint(0, 16, (N, K), generator=gen, dtype=torch.long)
        w_sf_bytes = torch.randint(0x20, 0x58, (N, K // 16), generator=gen, dtype=torch.uint8)
        w_sf_f32 = torch.tensor(
            [[fp8_ops.decode_e4m3fn_scalar(int(b)) for b in row] for row in w_sf_bytes],
            dtype=torch.float32,
        )
        w_unscaled = e2m1_lut[w_nibs] * w_sf_f32.repeat_interleave(16, dim=1)

        for wgs_val in (0.0025, 0.25, 1.0, 7.5):
            wgs = torch.tensor([wgs_val], dtype=torch.float32)
            # True W4A16 reference matching sm120_w4a16_swapab.cuh: out = (x @ w_unscaled^T) * wgs
            w_real = w_unscaled * wgs_val
            ref_out = x_2d.float() @ w_real.T

            # Dynamic-AMAX NVFP4 quantization (matching sm120_bf16_to_fp4_quant_kernel) + cuBLASLt alpha:
            scale_inv, alpha = lh.compute_dynamic_nvfp4_scales(x_2d, wgs)
            assert scale_inv.shape == (1,) and alpha.shape == (1,)
            si_f = float(scale_inv.item())
            al_f = float(alpha.item())

            xf = x_2d.float().view(M, K // 16, 16)
            blk_amax = xf.abs().amax(dim=-1, keepdim=True)
            raw_sf = (blk_amax * (1.0 / 6.0) * si_f).clamp(0.0, 448.0)
            sf_q = raw_sf.to(torch.float8_e4m3fn).to(torch.float32)
            q_mul = torch.where(sf_q > 0.0, si_f / sf_q.clamp_min(1e-30), torch.zeros_like(sf_q))
            scaled_x = (xf * q_mul).clamp(-6.0, 6.0)
            # Quantize to nearest E2M1 value.
            diffs = (scaled_x.abs().unsqueeze(-1) - e2m1_lut[:8].view(1, 1, 1, 8)).abs()
            mag_q = e2m1_lut[:8][diffs.argmin(dim=-1)]
            x_e2m1 = torch.where(scaled_x < 0, -mag_q, mag_q)
            x_deq = (x_e2m1 * sf_q).view(M, K)
            # cuBLASLt computes alpha * (x_deq @ w_unscaled^T)
            clt_out = al_f * (x_deq @ w_unscaled.T)

            cos = torch.nn.functional.cosine_similarity(ref_out.reshape(-1), clt_out.reshape(-1), dim=0).item()
            rel_l2 = (ref_out - clt_out).norm().item() / ref_out.norm().item()
            assert cos >= 0.992, f"wgs={wgs_val}: cosine={cos}"
            assert rel_l2 < 0.13, f"wgs={wgs_val}: rel_l2={rel_l2} (wrong w_global_scale direction?)"

        # Zero-input safety: no NaN/Inf on all-zero x_2d!
        z_si, z_al = lh.compute_dynamic_nvfp4_scales(torch.zeros((8, 128), dtype=torch.bfloat16), torch.tensor([0.5]))
        assert torch.isfinite(z_si).all() and torch.isfinite(z_al).all()

        # 3) muse_sm120_t4b.py prefill scratch + BLACKWELL_TURBO_W4A8_MXF8=1 routing!
        t4b_path = REPO_ROOT / "sglang_overlays/python/muse_sm120_t4b.py"
        if t4b_path.exists():
            t4b_mod = _load_module("muse_sm120_t4b_test", t4b_path)
            t4b_mod._SCRATCH_BY_STREAM.clear()
            calls = {"mxf8": []}
            fake_bw = types.SimpleNamespace(
                quant_bf16_to_fp8_1x128=lambda x, a, s: None,
                w4a8_gemm_1x128=lambda a, s, w, ws, wgs, p, o, mxf8: calls["mxf8"].append(bool(mxf8)),
            )
            orig_ops = torch.ops
            torch.ops = types.SimpleNamespace(blackwell_turbo=fake_bw)  # type: ignore[assignment]
            try:
                with patch.dict(os.environ, {"BLACKWELL_TURBO_W4A8_MXF8": "1"}):
                    x_big = torch.zeros((1024, 256), dtype=torch.bfloat16)
                    w_big = torch.zeros((128, 128), dtype=torch.uint8)
                    ws_big = torch.zeros((128, 16), dtype=torch.uint8)
                    wgs_big = torch.ones((1,), dtype=torch.float32)
                    out1 = t4b_mod.run_t4b_w4a8(x_big, w_big, ws_big, wgs_big)
                    assert tuple(out1.shape) == (1024, 128)
                    ptr_after_1 = t4b_mod._SCRATCH_BY_STREAM[(0, 0)][0].data_ptr()
                    # Second call at larger prefill M=4096 still reuses the pre-sized 64 MiB buffer with zero realloc!
                    out2 = t4b_mod.run_t4b_w4a8(torch.zeros((4096, 256), dtype=torch.bfloat16), w_big, ws_big, wgs_big)
                    assert tuple(out2.shape) == (4096, 128)
                    assert t4b_mod._SCRATCH_BY_STREAM[(0, 0)][0].data_ptr() == ptr_after_1
                    assert calls["mxf8"] == [True, True]
            finally:
                torch.ops = orig_ops  # type: ignore[assignment]
                t4b_mod._SCRATCH_BY_STREAM.clear()

        # 4) Regression for #83 P1: _around_muse_decoder_layer_forward delegates immediately when
        #    sglang_overlays/python/muse_glimmer.py already manages T4A/T4C/cuBLASLt prefill!
        from blackwell_turbo.integrations.sglang import mlp_hooks as mh
        for attr_name in ("_use_t4a_ffn", "_use_t4c_o_proj", "_use_cublaslt_prefill_ffn"):
            layer_overlay = types.SimpleNamespace(**{attr_name: True})
            delegated = {"ok": False}
            out_ov = mh._around_muse_decoder_layer_forward(
                lambda *a: delegated.__setitem__("ok", True) or "overlay_out",
                layer_overlay,
                torch.zeros(4, dtype=torch.int32),
                torch.zeros((4, 256), dtype=torch.bfloat16),
                None,
            )
            assert delegated["ok"] is True and out_ov == "overlay_out"

    def test_iter3b_zero_memset_scratch_dynamic_quant_and_dedup_prewarm(self) -> None:
        """Verify Iter 3B (#95): zero-Memset scratch pool, bf16_to_fp4_dynamic_quant dispatch, 52L dedup prewarm."""
        torch = pytest.importorskip("torch")
        from blackwell_turbo.integrations.sglang import linear_hooks as lh
        from blackwell_turbo.ops import cublaslt_nvfp4 as clt_ops

        class _FakeCudaT(torch.Tensor):
            @property
            def is_cuda(self) -> bool:
                return True

        def _fake_cuda(t: torch.Tensor) -> torch.Tensor:
            return t.as_subclass(_FakeCudaT)

        orig_scratch = dict(lh._A16_CUBLASLT_SCRATCH)
        orig_warmed = set(lh._PREWARMED_CUBLASLT_SHAPES)
        lh._A16_CUBLASLT_SCRATCH.clear()
        lh._PREWARMED_CUBLASLT_SHAPES.clear()
        try:
            dev = torch.device("cpu")
            # 1) Growable scratch pool reuses exact fp4/sf/alpha pointers and NEVER zeroes M % 128 == 0 or M > 128.
            fp4_128, sf_128, al_128 = lh._get_a16_cublaslt_act_scratch(dev, 128, 256, need_zero_pad=True)
            assert tuple(fp4_128.shape) == (128, 128)
            assert tuple(sf_128.shape) == (128, 16)
            assert tuple(al_128.shape) == (1,) and al_128.dtype == torch.float32
            base_fp4_ptr = lh._A16_CUBLASLT_SCRATCH[(0, 0)][0].data_ptr()
            base_sf_ptr = lh._A16_CUBLASLT_SCRATCH[(0, 0)][1].data_ptr()
            base_al_ptr = lh._A16_CUBLASLT_SCRATCH[(0, 0)][2].data_ptr()

            # Fill sf scratch with 0x5A sentinel; M % 128 == 0 and M > 128 must leave sentinel untouched (zero Memset).
            lh._A16_CUBLASLT_SCRATCH[(0, 0)][1][: 512 * 16].fill_(0x5A)
            for m_test in (128, 300, 512):
                fp4_t, sf_t, al_t = lh._get_a16_cublaslt_act_scratch(dev, m_test, 256, need_zero_pad=True)
                assert fp4_t.data_ptr() == base_fp4_ptr
                assert sf_t.data_ptr() == base_sf_ptr
                assert al_t.data_ptr() == base_al_ptr
                assert bool((sf_t == 0x5A).all()), f"Unexpected Memset on M={m_test}"

            # Even for M < 128 (e.g. lm_head M=64), need_zero_pad=False (dynamic quant) emits ZERO Memset.
            _, sf_64_nozero, _ = lh._get_a16_cublaslt_act_scratch(dev, 64, 256, need_zero_pad=False)
            assert bool((sf_64_nozero == 0x5A).all())

            # Legacy fallback with need_zero_pad=True and M < 128 zeroes the single 128-row tile safely.
            _, sf_64_zero, _ = lh._get_a16_cublaslt_act_scratch(dev, 64, 256, need_zero_pad=True)
            assert bool((sf_64_zero == 0).all())

            # Capture stream (0, 999) falls back to pre-warmed default-stream scratch (0, 0).
            with patch.object(torch.cuda, "is_available", return_value=True):
                with patch.object(torch.cuda, "is_current_stream_capturing", return_value=True):
                    with patch.object(lh, "_a16_stream_key", return_value=(0, 999)):
                        fp4_cap, sf_cap, al_cap = lh._get_a16_cublaslt_act_scratch(dev, 128, 256)
                        assert fp4_cap.data_ptr() != base_fp4_ptr
                        assert sf_cap.data_ptr() != base_sf_ptr
                        assert al_cap.data_ptr() != base_al_ptr
                    with patch.object(lh, "_a16_stream_key", return_value=(0, 0)):
                        fp4_same, sf_same, al_same = lh._get_a16_cublaslt_act_scratch(dev, 128, 256)
                        assert fp4_same.data_ptr() == base_fp4_ptr
                        assert sf_same.data_ptr() == base_sf_ptr
                        assert al_same.data_ptr() == base_al_ptr

            # 2) _quantize_bf16_to_nvfp4_for_cublaslt reuses scratch with zero torch.zeros on M=128 and M=300.
            lh._A16_CUBLASLT_SCRATCH[(0, 0)][1][: 512 * 16].fill_(0x5A)
            quant_seen: list[tuple[int, int, bool]] = []
            fake_bw_legacy = types.SimpleNamespace(
                bf16_to_fp4_quant=lambda x, si, fp4, sf: quant_seen.append(
                    (int(x.shape[0]), fp4.data_ptr(), bool((sf == 0x5A).all()))
                ),
            )
            orig_ops = torch.ops
            torch.ops = types.SimpleNamespace(blackwell_turbo=fake_bw_legacy)  # type: ignore[assignment]
            try:
                for m_q in (128, 300):
                    a_fp4, a_sf = lh._quantize_bf16_to_nvfp4_for_cublaslt(
                        torch.zeros((m_q, 256), dtype=torch.bfloat16),
                        torch.ones((1,), dtype=torch.float32),
                        m_q,
                        256,
                        clt_ops,
                    )
                    assert a_fp4 is not None and a_sf is not None
                    assert a_fp4.data_ptr() == base_fp4_ptr
                    assert a_sf.data_ptr() == base_sf_ptr
                assert quant_seen == [(128, base_fp4_ptr, True), (300, base_fp4_ptr, True)]
            finally:
                torch.ops = orig_ops  # type: ignore[assignment]

            # 3) run_a16_dynamic_cublaslt_nvfp4 dispatches straight to bf16_to_fp4_dynamic_quant (zero AbsFunctor, zero Memset).
            dyn_calls: list[tuple[int, int, int]] = []
            gemm_calls: list[tuple[int, int, int]] = []
            fake_bw_dyn = types.SimpleNamespace(
                bf16_to_fp4_dynamic_quant=lambda x, wgs, fp4, sf, al: (
                    dyn_calls.append((int(x.shape[0]), fp4.data_ptr(), al.data_ptr())),
                    al.fill_(0.25),
                ),
                cublaslt_nvfp4_gemm=lambda *a: None,
            )
            fake_clt = types.SimpleNamespace(
                can_run_cublaslt_nvfp4_gemm=lambda *a, **kw: True,
                cublaslt_nvfp4_gemm=lambda fp4, sf, w, wsf, al: (
                    gemm_calls.append((int(fp4.shape[0]), fp4.data_ptr(), al.data_ptr()))
                    or torch.empty((int(fp4.shape[0]), int(w.shape[0])), dtype=torch.bfloat16)
                ),
            )
            lh._A16_CUBLASLT_SCRATCH[(0, 0)][1][: 512 * 16].fill_(0x5A)
            torch.ops = types.SimpleNamespace(blackwell_turbo=fake_bw_dyn)  # type: ignore[assignment]
            try:
                with patch.object(lh, "_try_import_v03_op", return_value=fake_clt):
                    with patch.object(
                        lh,
                        "compute_dynamic_nvfp4_scales",
                        side_effect=AssertionError("AbsFunctor fallback must NOT run when dynamic quant exists"),
                    ):
                        x_64 = _fake_cuda(torch.randn((64, 256), dtype=torch.bfloat16))
                        w_fp4 = _fake_cuda(torch.zeros((128, 128), dtype=torch.uint8))
                        w_sf = _fake_cuda(torch.zeros((128, 16), dtype=torch.uint8))
                        wgs = _fake_cuda(torch.tensor([0.5], dtype=torch.float32))
                        out_dyn = lh.run_a16_dynamic_cublaslt_nvfp4(x_64, w_fp4, w_sf, wgs, min_m=1)
                        assert out_dyn is not None and tuple(out_dyn.shape) == (64, 128)
                        assert dyn_calls == [(64, base_fp4_ptr, base_al_ptr)]
                        assert gemm_calls == [(64, base_fp4_ptr, base_al_ptr)]
                        # Even at M=64 (< 128), dynamic quant path must NOT have zeroed scratch sf!
                        assert bool((lh._A16_CUBLASLT_SCRATCH[(0, 0)][1][: 128 * 16] == 0x5A).all())
            finally:
                torch.ops = orig_ops  # type: ignore[assignment]

            # 4) Legacy fallback when bf16_to_fp4_dynamic_quant is absent still reuses scratch with zero Memset on M=512.
            legacy_q_calls: list[int] = []
            fake_bw_nodyn = types.SimpleNamespace(
                bf16_to_fp4_quant=lambda x, si, fp4, sf: legacy_q_calls.append(int(x.shape[0])),
                cublaslt_nvfp4_gemm=lambda *a: None,
            )
            lh._A16_CUBLASLT_SCRATCH[(0, 0)][1][: 512 * 16].fill_(0x5A)
            torch.ops = types.SimpleNamespace(blackwell_turbo=fake_bw_nodyn)  # type: ignore[assignment]
            try:
                with patch.object(lh, "_try_import_v03_op", return_value=fake_clt):
                    x_512 = _fake_cuda(torch.randn((512, 256), dtype=torch.bfloat16))
                    w_fp4 = _fake_cuda(torch.zeros((128, 128), dtype=torch.uint8))
                    w_sf = _fake_cuda(torch.zeros((128, 16), dtype=torch.uint8))
                    wgs = _fake_cuda(torch.tensor([0.5], dtype=torch.float32))
                    out_leg = lh.run_a16_dynamic_cublaslt_nvfp4(x_512, w_fp4, w_sf, wgs, min_m=1)
                    assert out_leg is not None and tuple(out_leg.shape) == (512, 128)
                    assert legacy_q_calls == [512]
                    assert bool((lh._A16_CUBLASLT_SCRATCH[(0, 0)][1][: 512 * 16] == 0x5A).all())
            finally:
                torch.ops = orig_ops  # type: ignore[assignment]

            # 5) Deduplicated boot pre-warm across 52 identical layers runs ONCE per unique (N, K).
            lh._PREWARMED_CUBLASLT_SHAPES.clear()
            prewarm_log: list[list[tuple[int, int, int]]] = []
            mock_clt_fast = types.SimpleNamespace(
                cublaslt_nvfp4_prewarm_shapes=lambda device, shapes: (
                    prewarm_log.append(list(shapes)) or len(shapes)
                )
            )
            cuda_dev0 = torch.device("cuda", 0)
            for _layer_idx in range(52):
                lh.prewarm_cublaslt_layer_shapes(cuda_dev0, 8704, 6656, clt_mod=mock_clt_fast, preallocate_scratch=False)
                lh.prewarm_cublaslt_layer_shapes(cuda_dev0, 6656, 4096, clt_mod=mock_clt_fast, preallocate_scratch=False)
                lh.prewarm_cublaslt_layer_shapes(cuda_dev0, 39936, 6656, clt_mod=mock_clt_fast, preallocate_scratch=False)
                lh.prewarm_cublaslt_layer_shapes(cuda_dev0, 6656, 19968, clt_mod=mock_clt_fast, preallocate_scratch=False)
            lh.prewarm_cublaslt_layer_shapes(cuda_dev0, 262144, 6656, clt_mod=mock_clt_fast, preallocate_scratch=False)
            assert len(prewarm_log) == 5, f"Expected 5 unique layer shape warms across 52L+lm_head, got {len(prewarm_log)}"
            assert prewarm_log[0] == [(512, 8704, 6656), (4096, 8704, 6656), (8192, 8704, 6656)]
            assert prewarm_log[1] == [(512, 6656, 4096), (4096, 6656, 4096), (8192, 6656, 4096)]
            assert prewarm_log[4] == [(64, 262144, 6656), (112, 262144, 6656), (128, 262144, 6656)]

            # Failed prewarm rolls back _PREWARMED_CUBLASLT_SHAPES cleanly.
            mock_clt_fail = types.SimpleNamespace(
                cublaslt_nvfp4_prewarm_shapes=lambda device, shapes: (_ for _ in ()).throw(RuntimeError("boom"))
            )
            cnt_fail = lh.prewarm_cublaslt_layer_shapes(
                cuda_dev0, 1024, 1024, clt_mod=mock_clt_fail, preallocate_scratch=False
            )
            assert cnt_fail == 0
            assert (0, 512, 1024, 1024) not in lh._PREWARMED_CUBLASLT_SHAPES

            # Fallback warm GEMM path when cublaslt_nvfp4_prewarm_shapes is absent.
            fb_gemms: list[tuple[int, int, int]] = []
            mock_clt_fb = types.SimpleNamespace(
                can_run_cublaslt_nvfp4_gemm=lambda *a, **kw: True,
                cublaslt_nvfp4_gemm=lambda fp4, sf, w, wsf, al: (
                    fb_gemms.append((int(fp4.shape[0]), int(w.shape[0]), int(fp4.shape[1]) * 2))
                    or torch.empty((int(fp4.shape[0]), int(w.shape[0])), dtype=torch.bfloat16)
                ),
            )
            w_fb = _fake_cuda(torch.zeros((256, 128), dtype=torch.uint8))
            wsf_fb = _fake_cuda(torch.zeros((256, 16), dtype=torch.uint8))
            wgs_fb = _fake_cuda(torch.tensor([1.0], dtype=torch.float32))
            for _ in range(10):
                lh.prewarm_cublaslt_layer_shapes(
                    dev,
                    256,
                    256,
                    w_fp4=w_fb,
                    w_sf_swiz=wsf_fb,
                    alpha_or_wgs=wgs_fb,
                    clt_mod=mock_clt_fb,
                    m_buckets=(128, 512),
                    preallocate_scratch=False,
                )
            assert fb_gemms == [(128, 256, 256), (512, 256, 256)]
        finally:
            lh._A16_CUBLASLT_SCRATCH.clear()
            lh._A16_CUBLASLT_SCRATCH.update(orig_scratch)
            lh._PREWARMED_CUBLASLT_SHAPES.clear()
            lh._PREWARMED_CUBLASLT_SHAPES.update(orig_warmed)

        # 6) Static audit: muse_sm120_t4b.py has ZERO torch.zeros / .zero_(), and modelopt_quant.py wires prewarm + cached runner.
        t4b_path = REPO_ROOT / "sglang_overlays/python/muse_sm120_t4b.py"
        if t4b_path.exists():
            t4b_src = t4b_path.read_text(encoding="utf-8")
            assert "torch.zeros" not in t4b_src
            assert ".zero_()" not in t4b_src
        mq_path = REPO_ROOT / "sglang_overlays/python/modelopt_quant.py"
        if mq_path.exists():
            mq_src = mq_path.read_text(encoding="utf-8")
            assert "prewarm_cublaslt_layer_shapes" in mq_src
            assert "_a16_cublaslt_runner" in mq_src
            assert "bf16_to_fp4_dynamic_quant" in mq_src

    def test_fixpass3_dyn_amax_capture_guard_cache_hit_prewarm_and_zero_alloc_teal(self) -> None:
        """Regressions for Fix Pass #3 (#116): capture-safe DynAmax, ret==0 prewarm, overlay delegation, zero-alloc teal."""
        torch = pytest.importorskip("torch")
        from blackwell_turbo.integrations.sglang import linear_hooks as lh
        from blackwell_turbo.integrations.sglang import mlp_hooks as mh
        from blackwell_turbo.ops import teal as teal_ops

        class _FakeCudaT(torch.Tensor):
            @property
            def is_cuda(self) -> bool:
                return True

        def _fake_cuda(t: torch.Tensor) -> torch.Tensor:
            return t.as_subclass(_FakeCudaT)

        orig_scratch = dict(lh._A16_CUBLASLT_SCRATCH)
        orig_warmed = set(lh._PREWARMED_CUBLASLT_SHAPES)
        orig_dyn_warmed = set(lh._DYN_AMAX_WARMED_STREAMS)
        lh._A16_CUBLASLT_SCRATCH.clear()
        lh._PREWARMED_CUBLASLT_SHAPES.clear()
        lh._DYN_AMAX_WARMED_STREAMS.clear()
        try:
            dev = torch.device("cpu")
            lh._get_a16_cublaslt_act_scratch(dev, 128, 256)
            lh._PREWARMED_CUBLASLT_SHAPES.add((0, 128, 128, 256))

            # 1) Unwarmed capture stream must fall back to bf16_to_fp4_quant (NOT bf16_to_fp4_dynamic_quant)!
            events: list[str] = []
            fake_bw = types.SimpleNamespace(
                bf16_to_fp4_dynamic_quant=lambda *a: events.append("dyn"),
                bf16_to_fp4_quant=lambda *a: events.append("legacy"),
                cublaslt_nvfp4_gemm=lambda *a: None,
            )
            fake_clt = types.SimpleNamespace(
                can_run_cublaslt_nvfp4_gemm=lambda *a, **kw: True,
                cublaslt_nvfp4_gemm=lambda fp4, sf, w, wsf, al: torch.empty(
                    (int(fp4.shape[0]), int(w.shape[0])), dtype=torch.bfloat16
                ),
            )
            orig_ops = torch.ops
            torch.ops = types.SimpleNamespace(blackwell_turbo=fake_bw)  # type: ignore[assignment]
            try:
                x_128 = _fake_cuda(torch.randn((128, 256), dtype=torch.bfloat16))
                w_fp4 = _fake_cuda(torch.zeros((128, 128), dtype=torch.uint8))
                w_sf = _fake_cuda(torch.zeros((128, 16), dtype=torch.uint8))
                wgs = _fake_cuda(torch.tensor([0.5], dtype=torch.float32))
                with patch.object(lh, "_try_import_v03_op", return_value=fake_clt):
                    with patch.object(torch.cuda, "is_available", return_value=True):
                        with patch.object(torch.cuda, "is_current_stream_capturing", return_value=True):
                            with patch.object(lh, "_a16_stream_key", return_value=(0, 777)):
                                with patch.object(lh, "_a16_default_stream_key", return_value=(0, 0)):
                                    out = lh.run_a16_dynamic_cublaslt_nvfp4(x_128, w_fp4, w_sf, wgs, min_m=1)
                                    assert out is not None
                                    assert events == ["legacy"]
                                    # Warming default stream (0, 0) must NOT qualify capture stream (0, 777)!
                                    lh._DYN_AMAX_WARMED_STREAMS.add((0, 0))
                                    out2 = lh.run_a16_dynamic_cublaslt_nvfp4(x_128, w_fp4, w_sf, wgs, min_m=1)
                                    assert out2 is not None
                                    assert events == ["legacy", "legacy"]
                                    # Once capture stream (0, 777) itself is warmed, capture uses dynamic quant!
                                    lh._DYN_AMAX_WARMED_STREAMS.add((0, 777))
                                    out3 = lh.run_a16_dynamic_cublaslt_nvfp4(x_128, w_fp4, w_sf, wgs, min_m=1)
                                    assert out3 is not None
                                    assert events == ["legacy", "legacy", "dyn"]
            finally:
                torch.ops = orig_ops  # type: ignore[assignment]

            # 2) prewarm_cublaslt_layer_shapes treats ret == 0 (already cached) as success (zero fallback GEMM).
            lh._PREWARMED_CUBLASLT_SHAPES.clear()
            fallback_gemms = {"count": 0}
            mock_clt_zero = types.SimpleNamespace(
                cublaslt_nvfp4_prewarm_shapes=lambda device, shapes: 0,
                can_run_cublaslt_nvfp4_gemm=lambda *a, **kw: True,
                cublaslt_nvfp4_gemm=lambda *a: fallback_gemms.__setitem__("count", fallback_gemms["count"] + 1),
            )
            w_fb = _fake_cuda(torch.zeros((256, 128), dtype=torch.uint8))
            wsf_fb = _fake_cuda(torch.zeros((256, 16), dtype=torch.uint8))
            wgs_fb = _fake_cuda(torch.tensor([1.0], dtype=torch.float32))
            warmed = lh.prewarm_cublaslt_layer_shapes(
                torch.device("cuda", 0),
                256,
                256,
                w_fp4=w_fb,
                w_sf_swiz=wsf_fb,
                alpha_or_wgs=wgs_fb,
                clt_mod=mock_clt_zero,
                m_buckets=(512, 4096),
                preallocate_scratch=False,
            )
            assert warmed == 2 and fallback_gemms["count"] == 0
        finally:
            lh._A16_CUBLASLT_SCRATCH.clear()
            lh._A16_CUBLASLT_SCRATCH.update(orig_scratch)
            lh._PREWARMED_CUBLASLT_SHAPES.clear()
            lh._PREWARMED_CUBLASLT_SHAPES.update(orig_warmed)
            lh._DYN_AMAX_WARMED_STREAMS.clear()
            lh._DYN_AMAX_WARMED_STREAMS.update(orig_dyn_warmed)

        # 3) _around_muse_decoder_layer_forward delegates when _use_t4a_ffn=False (overlay present) OR M > _W4A4_MAX_M.
        for layer_obj, m_rows in (
            (types.SimpleNamespace(_use_t4a_ffn=False), 16),
            (types.SimpleNamespace(), mh._W4A4_MAX_M + 1),
        ):
            delegated = {"ok": False}
            res = mh._around_muse_decoder_layer_forward(
                lambda *a: delegated.__setitem__("ok", True) or "delegated",
                layer_obj,
                torch.zeros(m_rows, dtype=torch.int32),
                torch.zeros((m_rows, 256), dtype=torch.bfloat16),
                None,
            )
            assert delegated["ok"] is True and res == "delegated"

        # 4) teal.py wrappers allocate ZERO tensors when out_buffers are preallocated.
        M, K = 4, 256
        pre_bufs = {
            "out_fp4": torch.empty((M, K // 2), dtype=torch.uint8),
            "out_sf": torch.empty((128, K // 16), dtype=torch.uint8),
            "block_mask_bits": torch.empty((1,), dtype=torch.int32),
            "active_k64_ids": torch.empty((K // 64,), dtype=torch.int32),
            "num_active_k64": torch.empty((1,), dtype=torch.int32),
            "tau_out": torch.empty((1,), dtype=torch.float32),
        }
        x_t = torch.zeros((M, K), dtype=torch.bfloat16)
        si_t = torch.ones((1,), dtype=torch.float32)
        fake_teal_ns = types.SimpleNamespace(
            teal_block_mask_and_quant=lambda *a: None,
            teal_self_draft_mask=lambda *a: None,
            teal_self_draft_mask_and_quant=lambda *a: None,
        )
        orig_ops = torch.ops
        torch.ops = types.SimpleNamespace(blackwell_turbo=fake_teal_ns)  # type: ignore[assignment]
        try:
            with patch.object(torch, "empty", side_effect=AssertionError("eager torch.empty!")):
                with patch.object(torch, "zeros", side_effect=AssertionError("eager torch.zeros!")):
                    teal_ops.teal_block_mask_and_quant(x_t, si_t, 0.1, 64, out_buffers=pre_bufs)
                    teal_ops.teal_self_draft_mask(x_t, 0.5, 64, out_buffers=pre_bufs)
                    teal_ops.teal_self_draft_mask_and_quant(x_t, si_t, 0.5, 64, out_buffers=pre_bufs)
        finally:
            torch.ops = orig_ops  # type: ignore[assignment]

    def test_phase4d_sglang_multi_model_hook_closures(self) -> None:
        """Verify all 5 Phase 4D SGLang plugin hook closures (#126) on real PyTorch tensors."""
        torch = pytest.importorskip("torch")
        from blackwell_turbo.integrations.sglang import linear_hooks as lh
        from blackwell_turbo.integrations.sglang import mlp_hooks as mh

        class _CudaT(torch.Tensor):
            @property
            def is_cuda(self) -> bool:
                return True

            @property
            def device(self):
                return torch.device("cpu")

            def to(self, *args, **kwargs):
                return super().to(*args, **kwargs).as_subclass(_CudaT)

            def contiguous(self, *args, **kwargs):
                return super().contiguous(*args, **kwargs).as_subclass(_CudaT)

            def clone(self, *args, **kwargs):
                return super().clone(*args, **kwargs).as_subclass(_CudaT)

            def t(self):
                return super().t().as_subclass(_CudaT)

            def view(self, *args, **kwargs):
                return super().view(*args, **kwargs).as_subclass(_CudaT)

            def reshape(self, *args, **kwargs):
                return super().reshape(*args, **kwargs).as_subclass(_CudaT)

            def expand(self, *args, **kwargs):
                return super().expand(*args, **kwargs).as_subclass(_CudaT)

            def float(self):
                return super().float().as_subclass(_CudaT)

            def clamp_min(self, *args, **kwargs):
                return super().clamp_min(*args, **kwargs).as_subclass(_CudaT)

        def _cu(t: torch.Tensor) -> torch.Tensor:
            return t.as_subclass(_CudaT)

        registered: dict[str, object] = {}

        class _HT:
            AFTER = "AFTER"
            AROUND = "AROUND"

        class _HR:
            @staticmethod
            def register(target, fn, hook_type, required=False):
                registered[target] = fn

        class _LPOut:
            def __init__(self, next_token_logits=None, hidden_states=None):
                self.next_token_logits = next_token_logits
                self.hidden_states = hidden_states

        sgl_hreg = types.ModuleType("sglang.srt.plugins.hook_registry")
        sgl_hreg.HookRegistry = _HR
        sgl_hreg.HookType = _HT
        sgl_lp = types.ModuleType("sglang.srt.layers.logits_processor")
        sgl_lp.LogitsProcessorOutput = _LPOut

        stub_mods = {
            "sglang": types.ModuleType("sglang"),
            "sglang.srt": types.ModuleType("sglang.srt"),
            "sglang.srt.plugins": types.ModuleType("sglang.srt.plugins"),
            "sglang.srt.plugins.hook_registry": sgl_hreg,
            "sglang.srt.layers": types.ModuleType("sglang.srt.layers"),
            "sglang.srt.layers.logits_processor": sgl_lp,
        }
        saved_mods = {k: sys.modules.get(k) for k in stub_mods}
        sys.modules.update(stub_mods)
        try:
            with patch.dict(os.environ, {}, clear=True):
                lh.register_linear_hooks()
                mh.register_mlp_hooks()

            # 1) P0 #1: Strict SwiGLU guard accepts Qwen3_5MLP(SiluAndMul) and rejects Gemma4/NemotronH.
            class SiluAndMul:
                pass

            class GeluAndMul:
                pass

            class Qwen3_5MLP(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.act_fn = SiluAndMul()
                    self.hidden_act = "silu"

            class Gemma4MLP(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.act_fn = GeluAndMul()
                    self.hidden_activation = "gelu_pytorch_tanh"

            class NemotronHMLP(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.hidden_act = "relu2"

            class GenericGeGlu(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.act_fn = GeluAndMul()

            assert mh._is_swiglu_mlp_module(Qwen3_5MLP()) is True
            assert mh._is_swiglu_mlp_module(Gemma4MLP()) is False
            assert mh._is_swiglu_mlp_module(NemotronHMLP()) is False
            assert mh._is_swiglu_mlp_module(GenericGeGlu()) is False

            # 2) P0 #2: Decoupled cuBLASLt eligibility for Cascade-3 K=2688, N=3712 (K % 256 != 0, K % 64 == 0).
            after_w4a4 = registered[
                "sglang.srt.layers.quantization.modelopt_quant.ModelOptFp4LinearMethod.process_weights_after_loading"
            ]
            around_w4a4 = registered[
                "sglang.srt.layers.quantization.modelopt_quant.ModelOptFp4LinearMethod.apply"
            ]
            # Use compact dimensions with same divisibility properties: N=192 (%64==0, %16==0), K=384 (%64==0, %256==128 != 0).
            n_c3, k_c3 = 192, 384
            k_sf_c3 = k_c3 // 16
            n_pad_c3 = ((n_c3 + 127) // 128) * 128
            layer_c3 = types.SimpleNamespace(
                weight=_cu(torch.zeros((n_c3, k_c3 // 2), dtype=torch.uint8)),
                weight_scale_interleaved=_cu(torch.zeros((n_pad_c3, k_sf_c3), dtype=torch.uint8)),
                input_scale_inv=_cu(torch.ones((1,), dtype=torch.float32)),
                alpha=_cu(torch.ones((1,), dtype=torch.float32)),
                output_size_per_partition=n_c3,
                weights_padding_cols=0,
            )
            method_w4a4 = types.SimpleNamespace(quant_mode="w4a4", quant_config=types.SimpleNamespace(is_awq=False))
            clt_calls: list[tuple[int, int, int]] = []
            fake_clt = types.SimpleNamespace(
                cublaslt_nvfp4_warmup=lambda dev: None,
                cublaslt_nvfp4_prewarm_shapes=lambda dev, shapes: len(shapes),
                swizzled_sf_shape=lambda m, k: (((m + 127) // 128) * 128, (((k // 16) + 3) // 4) * 4),
                can_run_cublaslt_nvfp4_gemm=lambda fp4, sf, w, wsf, min_m=1: int(fp4.shape[0]) >= min_m,
                cublaslt_nvfp4_gemm=lambda fp4, sf, w, wsf, al: (
                    clt_calls.append((int(fp4.shape[0]), int(w.shape[0]), int(fp4.shape[1]) * 2))
                    or torch.zeros((int(fp4.shape[0]), int(w.shape[0])), dtype=torch.bfloat16)
                ),
            )
            with patch.object(lh, "is_sm120_device", return_value=True):
                with patch.object(lh, "warmup", return_value=None):
                    with patch.object(lh, "_try_import_v03_op", side_effect=lambda m: fake_clt if m == "cublaslt_nvfp4" else None):
                        after_w4a4(None, method_w4a4, layer_c3)
                        assert layer_c3._bw_sm120_w4a4_fast is False
                        assert layer_c3._bw_sm120_cublaslt_ok is True

                        # M=16 must delegate to original_fn (K % 256 != 0 blocks T4A).
                        delegated = {"m16": False}
                        x16 = _cu(torch.randn((16, k_c3), dtype=torch.bfloat16))
                        around_w4a4(
                            lambda *a: delegated.__setitem__("m16", True) or "fallback16",
                            method_w4a4,
                            layer_c3,
                            x16,
                        )
                        assert delegated["m16"] is True and clt_calls == []

                        # M=256 dispatches cuBLASLt NVFP4 even though _bw_sm120_w4a4_fast is False!
                        x256 = _cu(torch.randn((256, k_c3), dtype=torch.bfloat16))
                        with patch.object(lh, "_has_native_op", return_value=True):
                            with patch.object(
                                lh,
                                "_quantize_bf16_to_nvfp4_for_cublaslt",
                                return_value=(
                                    _cu(torch.zeros((256, k_c3 // 2), dtype=torch.uint8)),
                                    _cu(torch.zeros((256, k_sf_c3), dtype=torch.uint8)),
                                ),
                            ):
                                out256 = around_w4a4(
                                    lambda *a: (_ for _ in ()).throw(AssertionError("should dispatch cuBLASLt")),
                                    method_w4a4,
                                    layer_c3,
                                    x256,
                                )
                                assert tuple(out256.shape) == (256, n_c3)
                                assert clt_calls == [(256, n_c3, k_c3)]

            # 3) P0 #3 + Iter 4 Catch #1 (#143): ModelOptFp8LinearMethod (scale_mode=0) defaults to
            #    M <= 16 and N >= 2048, K >= 2048 (covers Cascade-3 3712x2688 & Qwen3.8 H=5120 at c=1,
            #    while skipping narrow N=1024 and batch_c16 M>=32).
            assert lh._select_modelopt_fp8_max_m() == 16
            assert lh._select_modelopt_fp8_min_dim() == 2048
            assert lh._select_fp8_max_m() == 64

            fp8_proc = registered[
                "sglang.srt.layers.quantization.modelopt_quant.ModelOptFp8LinearMethod.process_weights_after_loading"
            ]
            fp8_apply = registered[
                "sglang.srt.layers.quantization.modelopt_quant.ModelOptFp8LinearMethod.apply"
            ]

            def _sglang_colmajor_t(self_m, lyr):
                lyr.weight = lyr.weight.t()  # strides (1, K)

            # 3a) Narrow projection (e.g. Qwen3.8 k_proj/v_proj N=1024, K=2048) is rejected by default min_dim=2048.
            layer_narrow_fp8 = types.SimpleNamespace(
                weight=_cu(torch.zeros((1024, 2048), dtype=torch.uint8)),
                weight_scale=_cu(torch.tensor([0.25], dtype=torch.float32)),
                input_scale=_cu(torch.tensor(0.5, dtype=torch.float32)),
                output_size_per_partition=1024,
                input_size_per_partition=2048,
            )
            method_fp8 = types.SimpleNamespace(use_marlin=False)
            with patch.object(lh, "is_sm120_device", return_value=True):
                fp8_proc(_sglang_colmajor_t, method_fp8, layer_narrow_fp8)
                assert layer_narrow_fp8._bw_fp8_pt_ok is False

            # 3b) Standard SGLang col-major view `w = quantized_weight.t()` on wide [2048, 2048] (zero-copy recovery).
            w_raw_sq = torch.arange(2048 * 2048, dtype=torch.int64).remainder(251).to(torch.uint8).reshape(2048, 2048)
            layer_fp8 = types.SimpleNamespace(
                weight=_cu(w_raw_sq.clone()),
                weight_scale=_cu(torch.tensor([0.25], dtype=torch.float32)),
                input_scale=_cu(torch.tensor(0.5, dtype=torch.float32)),
                output_size_per_partition=2048,
                input_size_per_partition=2048,
            )

            fp8_gemm_calls: list[tuple] = []
            fake_fp8_mod = types.SimpleNamespace(
                SCALE_MODE_PER_TENSOR_OR_CHANNEL=0,
                warmup_fp8_scratch=lambda dev: None,
                is_fp8_swapab_eligible=lambda m, n, k: 1 <= m <= 64 and n % 64 == 0 and k % 128 == 0,
                get_fp8_scratch=lambda dev, m, n, k: {"partials": torch.empty(4 * m * n, dtype=torch.float32)},
                fp8_swapab_gemm=lambda q, asc, w, wsc, scale_mode=0, partials=None: (
                    fp8_gemm_calls.append((tuple(q.shape), tuple(asc.shape), tuple(w.shape), tuple(wsc.shape), scale_mode))
                    or torch.zeros((int(q.shape[0]), int(w.shape[0])), dtype=torch.bfloat16)
                ),
            )
            with patch.object(lh, "is_sm120_device", return_value=True):
                with patch.object(lh, "_try_import_v03_op", side_effect=lambda m: fake_fp8_mod if m == "fp8" else None):
                    with patch.object(lh, "_has_native_op", return_value=True):
                        with patch.object(lh, "_is_sglang_deterministic_enabled", return_value=False):
                            fp8_proc(_sglang_colmajor_t, method_fp8, layer_fp8)
                            assert layer_fp8._bw_fp8_pt_ok is True
                            assert torch.equal(layer_fp8._bw_fp8_pt_w.as_subclass(torch.Tensor), w_raw_sq)
                            assert tuple(layer_fp8._bw_fp8_pt_act_scale_64.shape) == (64,)

                            # M=8 and M=16 dispatch ModelOpt FP8 Swap-AB.
                            x_m8 = _cu(torch.randn((8, 2048), dtype=torch.bfloat16))
                            out_m8 = fp8_apply(lambda *a: "orig", method_fp8, layer_fp8, x_m8)
                            assert tuple(out_m8.shape) == (8, 2048)
                            x_m16 = _cu(torch.randn((16, 2048), dtype=torch.bfloat16))
                            out_m16 = fp8_apply(lambda *a: "orig", method_fp8, layer_fp8, x_m16)
                            assert tuple(out_m16.shape) == (16, 2048)
                            assert fp8_gemm_calls == [
                                ((8, 2048), (8,), (2048, 2048), (1,), 0),
                                ((16, 2048), (16,), (2048, 2048), (1,), 0),
                            ]

                            # M=17 and M=32 (batch_c16) delegate straight to cuBLAS FP8!
                            x_m17 = _cu(torch.randn((17, 2048), dtype=torch.bfloat16))
                            assert fp8_apply(lambda *a: "orig_17", method_fp8, layer_fp8, x_m17) == "orig_17"
                            x_m32 = _cu(torch.randn((32, 2048), dtype=torch.bfloat16))
                            assert fp8_apply(lambda *a: "orig_32", method_fp8, layer_fp8, x_m32) == "orig_32"

                            # Marlin layers are never intercepted.
                            layer_marlin = types.SimpleNamespace(
                                weight=_cu(w_raw_sq.clone()),
                                weight_scale=_cu(torch.tensor([0.25], dtype=torch.float32)),
                                input_scale=_cu(torch.tensor(0.5, dtype=torch.float32)),
                                output_size_per_partition=2048,
                                input_size_per_partition=2048,
                            )
                            fp8_proc(_sglang_colmajor_t, types.SimpleNamespace(use_marlin=True), layer_marlin)
                            assert layer_marlin._bw_fp8_pt_ok is False

            # 3c) Ambiguous square contiguous requantized weight fails closed (prevents W^T corruption).
            w_ambig = torch.ones((128, 128), dtype=torch.uint8) * 7
            probes_old = lh._capture_rowmajor_probes(w_raw_sq[:128, :128].contiguous())
            assert lh._resolve_modelopt_fp8_nk_weight(w_ambig, 128, 128, probes_old) is None

            # 4) P0 #4: LogitsProcessor + Sampler hooks (Gemma-4 softcap=30.0 greedy, top_k<=64, opt-in screened lm_head).
            lp_around = registered["sglang.srt.layers.logits_processor.LogitsProcessor.forward"]
            samp_around = registered["sglang.srt.layers.sampler.Sampler.forward"]

            greedy_sinfo = types.SimpleNamespace(
                facts=types.SimpleNamespace(all_greedy=True, watermark=False, need_top_k=False, need_min_p=False),
                has_custom_logit_processor=False,
                grammars=None,
                penalizer_orchestrator=None,
            )
            decode_meta = types.SimpleNamespace(
                forward_mode=types.SimpleNamespace(is_decode=lambda: True),
                return_logprob=False,
                return_hidden_states=False,
                spec_info=None,
                sampling_info=greedy_sinfo,
            )

            class UnquantizedLinearMethod:
                pass

            lm_head_g4 = types.SimpleNamespace(
                weight=_cu(torch.randn((256, 64), dtype=torch.bfloat16)),
                bias=None,
                tp_size=1,
                quant_method=UnquantizedLinearMethod(),
            )
            lp_mod_g4 = types.SimpleNamespace(
                soft_cap=30.0,
                logit_scale=1.0,
                tp_size=1,
                config=types.SimpleNamespace(vocab_size=256, final_logit_softcapping=30.0),
            )
            h_g4 = _cu(torch.randn((2, 64), dtype=torch.bfloat16))
            expected_raw = torch.nn.functional.linear(h_g4.as_subclass(torch.Tensor), lm_head_g4.weight.as_subclass(torch.Tensor))
            expected_argmax = expected_raw.float().argmax(dim=-1)

            vtopk_calls: list[float] = []
            fake_vtopk = types.SimpleNamespace(
                can_run_logit_softcap_topk64=lambda logits, softcap=0.0, logit_scale=1.0: True,
                logit_softcap_topk64=lambda logits, softcap=0.0, logit_scale=1.0: (
                    vtopk_calls.append(float(softcap))
                    or (
                        torch.topk(logits.float(), k=64, dim=-1).values,
                        torch.topk(logits.float(), k=64, dim=-1).indices.to(torch.int32),
                        logits.float().argmax(dim=-1).to(torch.int32),
                    )
                ),
            )
            with patch.object(lh, "is_sm120_device", return_value=True):
                with patch.object(lh, "_has_native_op", return_value=True):
                    with patch.object(lh, "_try_import_v03_op", side_effect=lambda m: fake_vtopk if m == "vocab_topk" else None):
                        lp_out = lp_around(
                            lambda *a: (_ for _ in ()).throw(AssertionError("should use zero-tanhf path")),
                            lp_mod_g4,
                            torch.zeros(2, dtype=torch.int64),
                            h_g4,
                            lm_head_g4,
                            decode_meta,
                        )
                        # Full [B, V] logits shape preserved AND exact argmax returned by Sampler!
                        assert tuple(lp_out.next_token_logits.shape) == (2, 256)
                        assert lp_out._bw_deferred_softcap == 30.0
                        assert vtopk_calls == [30.0]
                        toks = samp_around(
                            lambda *a: (_ for _ in ()).throw(AssertionError("should return precomputed ids")),
                            object(),
                            lp_out,
                            greedy_sinfo,
                        )
                        assert torch.equal(toks, expected_argmax)

                        # Fail-closed check: if Sampler falls back (e.g. return_logprob=True), deferred softcap is materialized!
                        lp_out_fb = _LPOut(next_token_logits=expected_raw.clone())
                        lp_out_fb._bw_deferred_softcap = 30.0
                        lp_out_fb._bw_deferred_logit_scale = 1.0
                        seen_softcapped = {}

                        def _orig_sampler(self_s, lout, sinfo, return_logprob=False, *a):
                            seen_softcapped["logits"] = lout.next_token_logits.clone()
                            return "fallback_sampled"

                        assert samp_around(_orig_sampler, object(), lp_out_fb, greedy_sinfo, True) == "fallback_sampled"
                        ref_sc = (torch.tanh(expected_raw.float() / 30.0) * 30.0).to(torch.bfloat16)
                        assert torch.allclose(seen_softcapped["logits"].float(), ref_sc.float(), atol=1e-2)
                        assert lp_out_fb._bw_deferred_softcap == 0.0

                        # Sampler top_k <= 64 sampling path uses logit_softcap_topk64.
                        topk_sinfo = types.SimpleNamespace(
                            facts=types.SimpleNamespace(
                                all_greedy=False, watermark=False, need_top_k=True, need_top_p=True, need_min_p=False
                            ),
                            has_custom_logit_processor=False,
                            grammars=None,
                            penalizer_orchestrator=None,
                            sampling_seeds=None,
                            max_top_k=16,
                            temperatures=torch.tensor([0.8, 0.0], dtype=torch.float32),
                            top_ks=torch.tensor([16, 16], dtype=torch.int32),
                            top_ps=torch.tensor([0.9, 1.0], dtype=torch.float32),
                        )
                        lp_out_tk = _LPOut(next_token_logits=_cu(expected_raw.clone()))
                        sampled_tk = samp_around(
                            lambda *a: (_ for _ in ()).throw(AssertionError("should use top64 sampler")),
                            object(),
                            lp_out_tk,
                            topk_sinfo,
                        )
                        assert tuple(sampled_tk.shape) == (2,)
                        assert int(sampled_tk[1].item()) == int(expected_argmax[1].item())

            # 4b) Opt-in BLACKWELL_TURBO_SCREENED_LMHEAD=1 at M==1 greedy decode routes through apply_vocab_topk_or_screened_lmhead.
            assert lh._screened_lmhead_mode() == "off"
            with patch.dict(os.environ, {"BLACKWELL_TURBO_SCREENED_LMHEAD": "1"}):
                assert lh._screened_lmhead_mode() == "ec_screen"
                scr_calls = {"n": 0}
                fake_scr_mod = types.SimpleNamespace(
                    is_ec_screen_eligible=lambda m, v, h: m == 1,
                    ec_screen_lmhead=lambda *a: (
                        scr_calls.__setitem__("n", scr_calls["n"] + 1)
                        or {"out_token": torch.tensor([42], dtype=torch.int32)}
                    ),
                )
                lm_head_ec = types.SimpleNamespace(
                    weight=_cu(torch.randn((256, 64), dtype=torch.bfloat16)),
                    _bw_ec_w_fp4=torch.empty(1),
                    _bw_ec_w_sf=torch.empty(1),
                    _bw_ec_w_global_scale=torch.ones(1),
                    _bw_ec_e_norms=torch.zeros(1),
                    _bw_ec_w_norms=torch.zeros(1),
                    tp_size=1,
                )
                with patch.object(lh, "is_sm120_device", return_value=True):
                    with patch.object(lh, "_has_native_op", return_value=True):
                        with patch.object(lh, "_try_import_v03_op", side_effect=lambda m: fake_scr_mod if m == "screened_lmhead" else None):
                            lp_ec = lp_around(
                                lambda *a: (_ for _ in ()).throw(AssertionError("should run EC-Screen")),
                                lp_mod_g4,
                                torch.zeros(1, dtype=torch.int64),
                                _cu(torch.randn((1, 64), dtype=torch.bfloat16)),
                                lm_head_ec,
                                decode_meta,
                            )
                            assert scr_calls["n"] == 1
                            tok_ec = samp_around(lambda *a: "bad", object(), lp_ec, greedy_sinfo)
                            assert int(tok_ec[0].item()) == 42

            # 5) P1 #6A: Zero-overlay Sparse L=last matches exact dense forward and fails closed on Gemma-4/multimodal/logprob.
            torch.manual_seed(42)
            H_s, I_s, H_q, H_kv, D_s = 32, 64, 4, 2, 8

            class _RMS(torch.nn.Module):
                def __init__(self, d):
                    super().__init__()
                    self.weight = torch.nn.Parameter(torch.ones(d))
                    self.variance_epsilon = 1e-6

                def forward(self, x):
                    xf = x.float()
                    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)).to(x.dtype) * self.weight

            class _TinyAttn(torch.nn.Module):
                def __init__(self, lid):
                    super().__init__()
                    self.num_heads = H_q
                    self.num_kv_heads = H_kv
                    self.head_dim = D_s
                    self.q_size = H_q * D_s
                    self.kv_size = H_kv * D_s
                    self.scaling = D_s ** -0.5
                    self.qkv_proj = torch.nn.Linear(H_s, self.q_size + 2 * self.kv_size, bias=False)
                    self.o_proj = torch.nn.Linear(self.q_size, H_s, bias=False)
                    self.q_norm = _RMS(D_s)
                    self.k_norm = _RMS(D_s)
                    self.rotary_emb = None
                    self.attn = types.SimpleNamespace(layer_id=lid, sliding_window_size=-1, logit_cap=0.0)

                def forward(self, positions, hidden_states, forward_batch):
                    qkv = self.qkv_proj(hidden_states)
                    q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
                    q = self.q_norm(q.reshape(-1, D_s)).reshape(-1, H_q, D_s)
                    k = self.k_norm(k.reshape(-1, D_s)).reshape(-1, H_kv, D_s)
                    v = v.reshape(-1, H_kv, D_s)
                    forward_batch.token_to_kv_pool.set_kv_buffer(
                        self.attn, forward_batch.out_cache_loc, k, v
                    )
                    # Causal exact SDPA for single sequence.
                    k_rep = k.repeat_interleave(H_q // H_kv, dim=1)
                    v_rep = v.repeat_interleave(H_q // H_kv, dim=1)
                    scores = torch.einsum("thd,shd->hts", q.float(), k_rep.float()) * self.scaling
                    t_len = hidden_states.shape[0]
                    mask = torch.triu(torch.ones((t_len, t_len), dtype=torch.bool), diagonal=1)
                    scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))
                    probs = torch.softmax(scores, dim=-1)
                    out = torch.einsum("hts,shd->thd", probs, v_rep.float()).to(hidden_states.dtype).reshape(t_len, H_q * D_s)
                    return self.o_proj(out)

            class _TinyLayer(torch.nn.Module):
                def __init__(self, lid):
                    super().__init__()
                    self.input_layernorm = _RMS(H_s)
                    self.self_attn = _TinyAttn(lid)
                    self.post_attention_layernorm = _RMS(H_s)
                    self.mlp = torch.nn.Sequential(torch.nn.Linear(H_s, I_s, bias=False), torch.nn.SiLU(), torch.nn.Linear(I_s, H_s, bias=False))

                def forward(self, positions, hidden_states, forward_batch, residual=None):
                    pre = hidden_states if residual is None else (hidden_states + residual)
                    mid = pre + self.self_attn(positions, self.input_layernorm(pre), forward_batch)
                    out = self.mlp(self.post_attention_layernorm(mid))
                    return out, mid

            class _TinyModel(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.embed_tokens = torch.nn.Embedding(64, H_s)
                    self.layers = torch.nn.ModuleList([_TinyLayer(0), _TinyLayer(1)])
                    self.norm = _RMS(H_s)

                def forward(self, input_ids, positions, forward_batch, input_embeds=None):
                    h = self.embed_tokens(input_ids) if input_embeds is None else input_embeds
                    res = None
                    for lyr in self.layers:
                        h, res = lyr(positions, h, forward_batch, res)
                    return self.norm(h + res)

            class _FakeKVPool:
                def __init__(self):
                    self.store: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

                def set_kv_buffer(self, attn_obj, loc, k, v, **kw):
                    self.store[attn_obj.layer_id] = (k.clone(), v.clone())

            t_prompt = 8
            model_sp = _TinyModel()
            in_ids = torch.arange(t_prompt, dtype=torch.int64)
            pos_sp = torch.arange(t_prompt, dtype=torch.int64)

            def _make_fb(ret_lp=False, cap_full=False):
                return types.SimpleNamespace(
                    forward_mode=types.SimpleNamespace(is_extend=lambda: True),
                    return_logprob=ret_lp,
                    return_hidden_states=False,
                    capture_hidden_mode=types.SimpleNamespace(is_full=lambda: cap_full, need_capture=lambda: False),
                    extend_seq_lens=torch.tensor([t_prompt], dtype=torch.int64),
                    extend_prefix_lens=torch.tensor([0], dtype=torch.int64),
                    out_cache_loc=torch.arange(t_prompt, dtype=torch.int64),
                    token_to_kv_pool=_FakeKVPool(),
                    positions=pos_sp,
                )

            fb_dense = _make_fb()
            dense_out = model_sp(in_ids, pos_sp, fb_dense)

            fb_sparse = _make_fb()
            sparse_out = mh._around_model_forward_sparse_last(
                _TinyModel.forward, model_sp, in_ids, pos_sp, fb_sparse
            )
            # Last-token hidden state and full layer-1 KV cache are 100% bit-exact vs dense!
            assert torch.allclose(sparse_out[-1], dense_out[-1], atol=1e-5, rtol=1e-5)
            assert torch.allclose(fb_sparse.token_to_kv_pool.store[1][0], fb_dense.token_to_kv_pool.store[1][0], atol=1e-5)
            assert torch.allclose(fb_sparse.token_to_kv_pool.store[1][1], fb_dense.token_to_kv_pool.store[1][1], atol=1e-5)

            # Fail-closed checks: return_logprob, multimodal input_embeds, capture_hidden_mode.is_full(), Gemma-4 4-norm / k_eq_v, gated Q.
            fallback_hits = {"n": 0}
            def _orig_sentinel(*a, **kw):
                fallback_hits["n"] += 1
                return "dense_fallback"

            assert mh._around_model_forward_sparse_last(_orig_sentinel, model_sp, in_ids, pos_sp, _make_fb(ret_lp=True)) == "dense_fallback"
            assert mh._around_model_forward_sparse_last(_orig_sentinel, model_sp, in_ids, pos_sp, _make_fb(cap_full=True)) == "dense_fallback"
            assert mh._around_model_forward_sparse_last(
                _orig_sentinel, model_sp, in_ids, pos_sp, _make_fb(), input_embeds=torch.zeros((t_prompt, H_s))
            ) == "dense_fallback"
            assert fallback_hits["n"] == 3

            gemma4_like_layer = types.SimpleNamespace(
                self_attn=model_sp.layers[1].self_attn,
                mlp=model_sp.layers[1].mlp,
                input_layernorm=model_sp.layers[1].input_layernorm,
                post_attention_layernorm=model_sp.layers[1].post_attention_layernorm,
                pre_feedforward_layernorm=_RMS(H_s),
            )
            assert mh._is_sparse_last_layer_struct_safe(gemma4_like_layer) is False
            gated_q_attn = types.SimpleNamespace(**model_sp.layers[1].self_attn.__dict__)
            gated_q_attn.q_size = 2 * H_q * D_s
            gated_q_layer = types.SimpleNamespace(
                self_attn=gated_q_attn,
                mlp=model_sp.layers[1].mlp,
                input_layernorm=model_sp.layers[1].input_layernorm,
                post_attention_layernorm=model_sp.layers[1].post_attention_layernorm,
            )
            assert mh._is_sparse_last_layer_struct_safe(gated_q_layer) is False

            # 6) P1 #6B: Opt-in MoE Cross-Layer TMA Prefetch (default OFF; fires cleanly when BLACKWELL_TURBO_MOE_GLUE=1).
            moe_init_hook = registered["sglang.srt.models.qwen4_moe.Qwen4MoeSparseMoeBlock.__init__"]
            moe_fwd_hook = registered["sglang.srt.models.qwen4_moe.Qwen4MoeSparseMoeBlock.forward"]

            class _FakeQwen4MoE(torch.nn.Module):
                def __init__(self, lid):
                    super().__init__()
                    self.layer_id = lid
                    self.top_k = 8
                    self.experts = types.SimpleNamespace(
                        w13_weight=_cu(torch.zeros((16, 64, 128), dtype=torch.uint8))
                    )
                    self.gate = types.SimpleNamespace(
                        weight=_cu(torch.randn((16, 128), dtype=torch.bfloat16)),
                        bias=None,
                    )

            mh._MOE_LAST_BLOCK_BY_TYPE.clear()
            mh._MOE_PREFETCH_SCRATCH.clear()
            m0 = _FakeQwen4MoE(0)
            m1 = _FakeQwen4MoE(1)
            moe_init_hook(None, m0)
            moe_init_hook(None, m1)
            assert m0._bw_next_moe_block() is m1

            prefetch_calls: list[dict] = []
            fake_moe_mod = types.SimpleNamespace(
                moe_prefetch_experts_l2=lambda w_base, **kw: prefetch_calls.append({"shape": tuple(w_base.shape), **kw})
            )
            h_moe = _cu(torch.randn((4, 128), dtype=torch.bfloat16))
            with patch.object(mh, "_is_sm120_cached", return_value=True):
                with patch.object(mh, "_has_native_op", return_value=True):
                    with patch.object(mh, "_try_import_v03_op", side_effect=lambda m: fake_moe_mod if m == "moe_glue" else None):
                        # Default OFF (BLACKWELL_TURBO_MOE_GLUE unset): zero prefetch calls.
                        with patch.dict(os.environ, {}, clear=True):
                            out_off = moe_fwd_hook(lambda self_b, x: x, m0, h_moe)
                            assert out_off is h_moe
                            assert prefetch_calls == []

                        # Opt-in ON (BLACKWELL_TURBO_MOE_GLUE=1): links m0 -> m1 with exact expert stride bytes (64*128=8192).
                        with patch.dict(os.environ, {"BLACKWELL_TURBO_MOE_GLUE": "1"}, clear=True):
                            out_on = moe_fwd_hook(lambda self_b, x: x, m0, h_moe)
                            assert out_on is h_moe
                            assert len(prefetch_calls) == 1
                            assert prefetch_calls[0]["num_experts"] == 16
                            assert prefetch_calls[0]["expert_stride_bytes"] == 64 * 128
                            assert prefetch_calls[0]["prefetch_k"] == 8
                            assert prefetch_calls[0]["expert_ids_buf"] is not None

            # 7) P0 Live-Silicon UAF Regression (#130): growing _A16_CUBLASLT_SCRATCH or muse_sm120_t4b
            #    must pin replaced tensors in retired-ref lists so CUDA-graph-captured pointers never dangle.
            import gc
            import weakref

            orig_a16 = dict(lh._A16_CUBLASLT_SCRATCH)
            orig_retired = list(lh._A16_CUBLASLT_RETIRED_REFS)
            lh._A16_CUBLASLT_SCRATCH.clear()
            lh._A16_CUBLASLT_RETIRED_REFS.clear()
            try:
                cpu_dev = torch.device("cpu")
                # Seed small buffers simulating a prefill CUDA graph capture on M=512.
                small_fp4 = torch.empty((512 * 1024,), dtype=torch.uint8)
                small_sf = torch.empty((512 * 128,), dtype=torch.uint8)
                small_alpha = torch.empty((1,), dtype=torch.float32)
                wref_fp4 = weakref.ref(small_fp4)
                wref_sf = weakref.ref(small_sf)
                lh._A16_CUBLASLT_SCRATCH[(0, 0)] = (small_fp4, small_sf, small_alpha)
                del small_fp4, small_sf, small_alpha
                # Grow beyond initial size (e.g. M=8192, K=25600 Qwen3-32B / K=19968 Muse).
                lh._get_a16_cublaslt_act_scratch(cpu_dev, 8192, 25600, need_zero_pad=False)
                gc.collect()
                assert wref_fp4() is not None, "Captured fp4 buffer was freed on scratch grow (UAF)!"
                assert wref_sf() is not None, "Captured sf buffer was freed on scratch grow (UAF)!"
                assert len(lh._A16_CUBLASLT_RETIRED_REFS) == 2
            finally:
                lh._A16_CUBLASLT_SCRATCH.clear()
                lh._A16_CUBLASLT_SCRATCH.update(orig_a16)
                lh._A16_CUBLASLT_RETIRED_REFS.clear()
                lh._A16_CUBLASLT_RETIRED_REFS.extend(orig_retired)

            t4b_path = REPO_ROOT / "sglang_overlays/python/muse_sm120_t4b.py"
            if t4b_path.exists():
                t4b_mod = _load_module("muse_sm120_t4b_uaf_test", t4b_path)
                orig_t4b = dict(t4b_mod._SCRATCH_BY_STREAM)
                orig_t4b_ret = list(t4b_mod._RETIRED_SCRATCH_REFS)
                t4b_mod._SCRATCH_BY_STREAM.clear()
                t4b_mod._RETIRED_SCRATCH_REFS.clear()
                try:
                    s0 = torch.empty((1024,), dtype=torch.uint8)
                    s1 = torch.empty((64,), dtype=torch.float32)
                    s2 = torch.empty((64,), dtype=torch.float32)
                    wr0, wr1 = weakref.ref(s0), weakref.ref(s1)
                    t4b_mod._SCRATCH_BY_STREAM[(0, 0)] = (s0, s1, s2)
                    del s0, s1, s2
                    t4b_mod._get_scratch(torch.device("cpu"), req_fp8=4096, req_sc=256)
                    gc.collect()
                    assert wr0() is not None and wr1() is not None
                    assert len(t4b_mod._RETIRED_SCRATCH_REFS) == 2
                finally:
                    t4b_mod._SCRATCH_BY_STREAM.clear()
                    t4b_mod._SCRATCH_BY_STREAM.update(orig_t4b)
                    t4b_mod._RETIRED_SCRATCH_REFS.clear()
                    t4b_mod._RETIRED_SCRATCH_REFS.extend(orig_t4b_ret)
                    sys.modules.pop("muse_sm120_t4b_uaf_test", None)
        finally:
            for k, v in saved_mods.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v

    def test_iter4_catch3_optional_sglang_target_guard_zero_boot_tracebacks(self, tmp_path: Path) -> None:
        """Regression for #143 Catch #3: skip absent optional SGLang classes/modules pre-fork without importing them."""
        pytest.importorskip("torch")
        import importlib
        from blackwell_turbo.integrations.sglang import mlp_hooks as mh

        # Create a minimal real package layout on disk mirroring lmsysorg/sglang where
        # qwen3_5 defines Qwen3_5MLP, qwen3_next lacks Qwen3NextMLP, nemotron_h defines NemotronHMoE
        # (not NemotronHMOE), and qwen4_moe does not exist at all.
        pkg_root = tmp_path / "fake_site"
        models_dir = pkg_root / "sglang" / "srt" / "models"
        models_dir.mkdir(parents=True)
        (pkg_root / "sglang" / "__init__.py").write_text("", encoding="utf-8")
        (pkg_root / "sglang" / "srt" / "__init__.py").write_text("", encoding="utf-8")
        (models_dir / "__init__.py").write_text("", encoding="utf-8")
        # Include a sentinel RuntimeError if any model file were accidentally imported pre-fork!
        (models_dir / "qwen3_5.py").write_text(
            "raise RuntimeError('must not import pre-fork')\nclass Qwen3_5MLP:\n    def forward(self, x): pass\n",
            encoding="utf-8",
        )
        (models_dir / "qwen3_next.py").write_text(
            "raise RuntimeError('must not import pre-fork')\nclass Qwen3NextDecoderLayer: pass\n",
            encoding="utf-8",
        )
        (models_dir / "nemotron_h.py").write_text(
            "raise RuntimeError('must not import pre-fork')\nclass NemotronHMoE:\n    def forward(self, x): pass\n",
            encoding="utf-8",
        )

        saved_sgl = {k: sys.modules.pop(k) for k in list(sys.modules) if k == "sglang" or k.startswith("sglang.")}
        sys.path.insert(0, str(pkg_root))
        importlib.invalidate_caches()
        try:
            assert mh._should_register_sglang_target("sglang.srt.models.qwen3_5.Qwen3_5MLP.forward") is True
            assert mh._should_register_sglang_target("sglang.srt.models.nemotron_h.NemotronHMoE.forward") is True
            # Absent class in present module -> False (no AttributeError boot traceback!).
            assert mh._should_register_sglang_target("sglang.srt.models.qwen3_next.Qwen3NextMLP.forward") is False
            assert mh._should_register_sglang_target("sglang.srt.models.nemotron_h.NemotronHMOE.forward") is False
            # Absent module -> False (no ModuleNotFoundError / AttributeError boot traceback!).
            assert mh._should_register_sglang_target("sglang.srt.models.qwen4_moe.Qwen4MoeSparseMoeBlock.forward") is False
            # Prove NONE of the model files were imported pre-fork!
            assert "sglang.srt.models.qwen3_5" not in sys.modules
            assert "sglang.srt.models.qwen3_next" not in sys.modules
            assert "sglang.srt.models.nemotron_h" not in sys.modules
        finally:
            sys.path.remove(str(pkg_root))
            for k in list(sys.modules):
                if k == "sglang" or k.startswith("sglang."):
                    sys.modules.pop(k, None)
            sys.modules.update(saved_sgl)
            importlib.invalidate_caches()


# ============================================================================
# 3. Frontier Matrix Benchmark Suite (Schema, Anti-Echo, AST, Dry-Run, Compare)
# ============================================================================
class TestFrontierBenchmarkSuite:
    def test_all_launchpad_cached_models_registered(self) -> None:
        if not (REPO_ROOT / "benchmarks/bench_v03_frontier_matrix.py").exists():
            pytest.skip("benchmarks/ unavailable in clean-wheel test")
        bench = _load_module(
            "bench_v03_frontier_matrix",
            REPO_ROOT / "benchmarks/bench_v03_frontier_matrix.py",
        )
        expected_models = {
            "muse-glimmer-1.5",
            "qwen3-32b-nvfp4",
            "qwen3.8-27b-nvfp4",
            "gemma-4-31b-nvfp4",
            "cascade3-fp8-shardio",
            "cascade3-nvfp4-shardio",
            "qwen4-35b-a3b-fp8",
            "nemochonk-nano-95b-a7b-preview",
        }
        assert set(bench.MODEL_REGISTRY.keys()) == expected_models
        muse_sids = {s.scenario_id for s in bench.MODEL_REGISTRY["muse-glimmer-1.5"].scenarios}
        assert {
            "coding_t0",
            "coding_t1",
            "longctx_29k",
            "longctx_233k_niah",
            "agentic_diffs",
            "batch_c16",
            "agent_fleet_45",
        }.issubset(muse_sids)

    def test_ast_echo_niah_and_stats_helpers(self) -> None:
        if not (REPO_ROOT / "benchmarks/bench_v03_frontier_matrix.py").exists():
            pytest.skip("benchmarks/ unavailable in clean-wheel test")
        bench = _load_module(
            "bench_v03_frontier_matrix",
            REPO_ROOT / "benchmarks/bench_v03_frontier_matrix.py",
        )
        assert bench.check_python_ast("```python\ndef f(x):\n    return x + 1\n```")
        assert not bench.check_python_ast("```python\ndef broken(:\n```")
        # Echo / loop detector catches degenerate repetition but passes clean prose.
        loop_text = ("the quick brown fox jumps over the lazy dog " * 12).strip()
        assert bench.detect_echo_or_loop(loop_text)
        assert not bench.detect_echo_or_loop("This is a concise, unique technical answer with zero loops.")
        # Reasoning stripped so NIAH only checks final content.
        assert bench.extract_final_content("<think>VAULT_ALPHA_123</think>Final answer.") == "Final answer."
        med, drop_slow, step_ms = bench.compute_throughput_stats([100.0, 200.0, 220.0], mean_accepted_tokens=4.0)
        assert med == pytest.approx(200.0)
        assert drop_slow == pytest.approx(210.0)
        assert step_ms == pytest.approx(20.0)

    def test_dry_run_receipt_and_compare_roundtrip(self, tmp_path: Path) -> None:
        if not (REPO_ROOT / "benchmarks/bench_v03_frontier_matrix.py").exists():
            pytest.skip("benchmarks/ unavailable in clean-wheel test")
        bench = _load_module(
            "bench_v03_frontier_matrix",
            REPO_ROOT / "benchmarks/bench_v03_frontier_matrix.py",
        )
        base_json = tmp_path / "base.json"
        cand_json = tmp_path / "cand.json"
        assert bench.main(["--all-models", "--dry-run", "--out", str(base_json)]) == 0
        assert bench.main(["--all-models", "--dry-run", "--out", str(cand_json)]) == 0

        data = json.loads(base_json.read_text(encoding="utf-8"))
        assert data["dry_run"] is True
        assert len(data["scenarios"]) >= 25
        required_fields = {
            "pl_ok",
            "enforced_power_limit",
            "max_cached_toks",
            "output_sha256",
            "eos_reached",
            "ast_ok",
            "echo_detected",
            "median_tok_s",
            "drop_slowest_tok_s",
            "implied_step_ms",
            "ttft_ms",
            "niah_passed",
            "niah_found",
        }
        for rec in data["scenarios"]:
            assert required_fields.issubset(rec.keys()), f"Missing fields in {rec['scenario_id']}"
            assert rec["pl_ok"] is True
            assert rec["echo_detected"] is False
            if rec["kind"] == "longctx_niah":
                assert rec["niah_passed"] is True
            if rec["ast_ok"] is not None:
                assert rec["ast_ok"] is True

        cmp_report = bench.compare_receipts(str(base_json), str(cand_json))
        assert cmp_report["passed"] is True
        assert len(cmp_report["rows"]) == len(data["scenarios"])


# ============================================================================
# 4. Static CUDA/C++ & Hygiene Guards for Wave 2C Owned Files
# ============================================================================
class TestWave2CStaticGuards:
    OWNED_CPP = [
        "csrc/kernels/sm120_teal_sparse.cuh",
        "csrc/bindings/teal_ops.cu",
    ]
    OWNED_PY = [
        "python/blackwell_turbo/ops/teal.py",
        "python/blackwell_turbo/integrations/sglang/linear_hooks.py",
        "python/blackwell_turbo/integrations/sglang/mlp_hooks.py",
        "python/blackwell_turbo/integrations/vllm/linear_kernel.py",
        "python/blackwell_turbo/integrations/vllm/mlp_fusion_pass.py",
        "sglang_overlays/python/muse_sm120_t4b.py",
        "benchmarks/bench_v03_frontier_matrix.py",
        "tests/test_v03_integrations_teal.py",
    ]

    def test_zero_em_dashes_and_no_recursive_delete(self) -> None:
        if not (REPO_ROOT / "csrc/kernels/sm120_teal_sparse.cuh").exists():
            pytest.skip("repo source tree unavailable in clean-wheel test")
        forbidden_rm = "rm " + "-rf"
        for rel in self.OWNED_CPP + self.OWNED_PY:
            text = (REPO_ROOT / rel).read_text(encoding="utf-8")
            assert "\u2014" not in text, f"Em dash found in {rel}"
            assert forbidden_rm not in text, f"Forbidden delete found in {rel}"

    def test_teal_cuda_braces_and_torch_library_parity(self) -> None:
        if not (REPO_ROOT / "csrc/kernels/sm120_teal_sparse.cuh").exists():
            pytest.skip("repo source tree unavailable in clean-wheel test")
        for rel in self.OWNED_CPP:
            text = (REPO_ROOT / rel).read_text(encoding="utf-8")
            no_comments = re.sub(r"//.*", "", text)
            no_strings = re.sub(r'"(?:\\.|[^"\\])*"', '""', no_comments)
            assert no_strings.count("{") == no_strings.count("}"), f"Unbalanced braces in {rel}"

        teal_cu = (REPO_ROOT / "csrc/bindings/teal_ops.cu").read_text(encoding="utf-8")
        assert "TORCH_LIBRARY_FRAGMENT(blackwell_turbo, m)" in teal_cu
        assert "TORCH_LIBRARY_IMPL(blackwell_turbo, CUDA, m)" in teal_cu
        defs = set(re.findall(r'm\.def\(\s*"([a-z0-9_]+)\(', teal_cu))
        impls = set(re.findall(r'm\.impl\(\s*"([a-z0-9_]+)"', teal_cu))
        expected = {
            "init_teal_carveouts",
            "teal_block_mask_and_quant",
            "teal_self_draft_mask",
            "teal_self_draft_mask_and_quant",
            "teal_sparse_w4a4_gemm",
        }
        assert defs == expected
        assert impls == expected

        teal_cuh = (REPO_ROOT / "csrc/kernels/sm120_teal_sparse.cuh").read_text(encoding="utf-8")
        assert "kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64" in teal_cuh
        assert "L2::evict_first" in teal_cuh
        # Regression for #44 P1 #11: parallel 512-thread bisection, atomic s_k64_mask, multi-CTA parallel quant.
        assert "sm120_teal_parallel_nvfp4_quant_kernel" in teal_cuh
        assert "atomicOr(&s_k64_mask[" in teal_cuh
        assert "s_pruned_total" in teal_cuh
        assert "s_k64_active[" not in teal_cuh
        # Regression for #77 Cliff #3: 3-stage G=4 (BK_EFF=256) ring, SMEM s_k64 preload, 128B L2::256B bursts, SK=3, LDG.256 reduce.
        assert "constexpr uint32_t G = 4u;" in teal_cuh
        assert "constexpr uint32_t STAGES = 3u;" in teal_cuh
        assert "s_k64[kMaxK64Tiles]" in teal_cuh
        assert "cp_async_16B_evict_first_256B" in teal_cuh
        assert "if (sk == 3u) return go.template operator()<NT, 3>();" in teal_cuh
        assert "ld_global_256b" in teal_cuh and "st_global_256b" in teal_cuh
        assert "init_carveouts_nt<1>();" in teal_cuh
        # Regression for Fix Pass #3 (#116): __syncthreads before PDLTriggerSecondary & k64 bounds clamp.
        assert "if (raw_id >= static_cast<int32_t>(max_k64))" in teal_cuh
        assert "__syncthreads();\n\n  PDLTriggerSecondary<PDL>();" in teal_cuh
        # Regression for #44 P0 #10: zero .item() host sync in sglang/mlp_hooks.py TEAL helper.
        mlp_hooks_src = (REPO_ROOT / "python/blackwell_turbo/integrations/sglang/mlp_hooks.py").read_text(encoding="utf-8")
        assert "tau_t.item()" not in mlp_hooks_src
        assert "teal_self_draft_mask_and_quant" in mlp_hooks_src
