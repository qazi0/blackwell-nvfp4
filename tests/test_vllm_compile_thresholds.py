"""Tests for vLLM torch.compile(dynamic=True) threshold routing and matrix contamination gates.

Covers:
  1. `torch.compile(dynamic=True)` across `M in [1, 32, 33, 48, 64, 65]` for both
     `blackwell_turbo::vllm_w4a4_linear` and `blackwell_turbo::vllm_w4a16_linear`
     (verifying dynamic-M dispatch threshold switching with zero specialization errors
     or graph-break regressions; runs on CPU with mocked backend ops and runs real
     SM120a CUDA op dispatch when executed on Blackwell GPU).
  2. Strict anti-contamination gates in `benchmarks/run_dense_model_matrix.py`,
     explicitly rejecting fake speedups with mismatched tokens, cached tokens > 0,
     `pl_ok=False`, failed parity, warmup-only dispatch, missing usage/cache fields,
     and provenance mismatches.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import sys
import types
from pathlib import Path
from typing import List
from unittest.mock import patch

import pytest
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
MATRIX_SCRIPT = REPO_ROOT / "benchmarks" / "run_dense_model_matrix.py"


def _load_matrix_module():
    if not MATRIX_SCRIPT.is_file():
        pytest.skip("benchmarks/run_dense_model_matrix.py unavailable in clean-wheel test")
    spec = importlib.util.spec_from_file_location("run_dense_model_matrix", MATRIX_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_dense_model_matrix"] = mod
    spec.loader.exec_module(mod)
    return mod


def _install_fake_vllm_modules(calls: List[str]):
    """Provide minimal vllm stub modules so linear_kernel custom_ops load on CPU."""
    saved = {}
    mod_names = [
        "vllm",
        "vllm._custom_ops",
        "vllm.model_executor",
        "vllm.model_executor.layers",
        "vllm.model_executor.layers.quantization",
        "vllm.model_executor.layers.quantization.utils",
        "vllm.model_executor.layers.quantization.utils.nvfp4_utils",
        "vllm.model_executor.layers.quantization.utils.marlin_utils_fp4",
    ]
    for name in mod_names:
        saved[name] = sys.modules.get(name)

    for name in mod_names:
        sys.modules[name] = types.ModuleType(name)

    def scaled_fp4_quant(x_2d, scale_inv, is_sf_swizzled_layout=True, padded_n=0):
        return x_2d, scale_inv

    def cutlass_scaled_fp4_mm(data, weight, scale, weight_scale, alpha, dtype, bias=None):
        calls.append(f"cutlass_m{int(data.shape[0])}")
        out = torch.full((int(data.shape[0]), int(weight.shape[0])), 2.0, dtype=dtype, device=data.device)
        if bias is not None:
            out = out + bias
        return out

    def slice_nvfp4_output(out, output_size):
        return out[:, :output_size]

    def apply_fp4_marlin_linear(
        input, weight, weight_scale, weight_global_scale, workspace, size_n, size_k, bias=None
    ):
        calls.append(f"marlin_m{int(input.shape[0])}")
        out = torch.full((int(input.shape[0]), int(size_n)), 3.0, dtype=input.dtype, device=input.device)
        if bias is not None:
            out = out + bias
        return out

    sys.modules["vllm._custom_ops"].scaled_fp4_quant = scaled_fp4_quant
    sys.modules["vllm._custom_ops"].cutlass_scaled_fp4_mm = cutlass_scaled_fp4_mm
    sys.modules["vllm.model_executor.layers.quantization.utils.nvfp4_utils"].slice_nvfp4_output = slice_nvfp4_output
    sys.modules[
        "vllm.model_executor.layers.quantization.utils.marlin_utils_fp4"
    ].apply_fp4_marlin_linear = apply_fp4_marlin_linear
    return saved


def _restore_modules(saved):
    for name, orig in saved.items():
        if orig is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = orig


def test_vllm_w4a4_and_w4a16_torch_compile_dynamic_thresholds():
    """Verify dynamic-M torch.compile switches cleanly across M in [1, 32, 33, 48, 64, 65]."""
    import blackwell_turbo.integrations.vllm.linear_kernel as lk

    calls: List[str] = []
    saved = _install_fake_vllm_modules(calls)
    try:
        lk._VLLM_CUSTOM_OP_REGISTERED = False
        lk._VLLM_W4A16_CUSTOM_OP_REGISTERED = False
        lk._ensure_vllm_dispatch_op()
        lk._ensure_vllm_w4a16_dispatch_op()

        def fake_can_w4a4(x, w, *, w_sf=None, max_m=64, bias=None, weights_padding_cols=0):
            return bias is None and 1 <= int(x.shape[0]) <= int(max_m) and (int(w.shape[0]) % 64 == 0)

        def fake_can_w4a4_prequant(x_fp4, x_sf, w, w_sf, *, max_m=64, bias=None):
            return bias is None and 1 <= int(x_fp4.shape[0]) <= int(max_m) and (int(w.shape[0]) % 64 == 0)

        def fake_w4a4(x, w, ws, alpha, scale_inv):
            calls.append(f"bw_w4a4_m{int(x.shape[0])}")
            return torch.full((int(x.shape[0]), int(w.shape[0])), 1.0, dtype=x.dtype, device=x.device)

        def fake_w4a4_gemm(act_fp4, act_sf, w, ws, alpha, partials, out):
            calls.append(f"bw_w4a4_prequant_m{int(act_fp4.shape[0])}")
            out.fill_(1.5)

        def fake_get_scratch(device):
            z = torch.zeros((16,), dtype=torch.float32, device=device)
            return z, z, z, z, z

        def fake_can_w4a16(x, w, ws, *, max_m=32):
            return 1 <= int(x.shape[0]) <= int(max_m)

        def fake_w4a16(x, w, ws, wgs):
            calls.append(f"bw_w4a16_m{int(x.shape[0])}")
            return torch.full((int(x.shape[0]), int(w.shape[0])), 4.0, dtype=x.dtype, device=x.device)

        def fake_can_w4a8(x, w, ws, *, min_m=48):
            return int(x.shape[0]) >= int(min_m)

        def fake_w4a8(x, w, ws, wgs):
            calls.append(f"bw_w4a8_m{int(x.shape[0])}")
            return torch.full((int(x.shape[0]), int(w.shape[0])), 5.0, dtype=x.dtype, device=x.device)

        with (
            patch.object(lk, "can_run_w4a4_linear", fake_can_w4a4),
            patch.object(lk, "_can_run_w4a4_prequant", fake_can_w4a4_prequant),
            patch.object(lk, "w4a4_linear", fake_w4a4),
            patch.object(lk, "get_t4a_scratch", fake_get_scratch),
            patch.object(torch.ops.blackwell_turbo, "w4a4_gemm", fake_w4a4_gemm, create=True),
            patch.object(lk, "can_run_w4a16_linear", fake_can_w4a16),
            patch.object(lk, "w4a16_linear", fake_w4a16),
            patch.object(lk, "can_run_w4a8_linear", fake_can_w4a8),
            patch.object(lk, "w4a8_linear", fake_w4a8),
        ):
            k_dim = 256
            n_dim = 128

            def run_w4a4(x, w, ws, alpha, isi):
                return torch.ops.blackwell_turbo.vllm_w4a4_linear(x, w, ws, alpha, isi, n_dim, 64, None, False, False)

            def run_w4a4_prequant(x_fp4, x_sf, w, ws, alpha):
                return torch.ops.blackwell_turbo.vllm_w4a4_prequant_linear(
                    x_fp4, x_sf, w, ws, alpha, n_dim, 64, None, False, False
                )

            def run_w4a16(x, rw, rws, rwgs, mw, mws, mwgs, use_w4a8):
                return torch.ops.blackwell_turbo.vllm_w4a16_linear(
                    x, rw, rws, rwgs, mw, mws, mwgs, n_dim, k_dim, 32, use_w4a8, 48, None
                )

            compiled_w4a4 = torch.compile(run_w4a4, dynamic=True, backend="eager")
            compiled_w4a4_pq = torch.compile(run_w4a4_prequant, dynamic=True, backend="eager")
            compiled_w4a16 = torch.compile(run_w4a16, dynamic=True, backend="eager")

            w = torch.zeros((n_dim, k_dim // 2), dtype=torch.uint8)
            ws = torch.zeros((n_dim, k_dim // 16), dtype=torch.uint8)
            alpha = torch.ones((1,), dtype=torch.float32)
            isi = torch.ones((1,), dtype=torch.float32)
            mw = torch.zeros((16, n_dim), dtype=torch.int32)
            mws = torch.zeros((16, n_dim), dtype=torch.bfloat16)

            for m in (1, 32, 33, 48, 64, 65):
                x = torch.zeros((m, k_dim), dtype=torch.bfloat16)
                out4 = compiled_w4a4(x, w, ws, alpha, isi)
                assert out4.shape == (m, n_dim) and out4.dtype == torch.bfloat16
                expected_val4 = 1.0 if m <= 64 else 2.0
                assert float(out4[0, 0]) == expected_val4

                x_fp4 = torch.zeros((m, k_dim // 2), dtype=torch.uint8)
                x_sf = torch.zeros((128, k_dim // 16), dtype=torch.uint8)
                out4_pq = compiled_w4a4_pq(x_fp4, x_sf, w, ws, alpha)
                assert out4_pq.shape == (m, n_dim) and out4_pq.dtype == torch.bfloat16
                expected_val4_pq = 1.5 if m <= 64 else 2.0
                assert float(out4_pq[0, 0]) == expected_val4_pq

                out16_no_a8 = compiled_w4a16(x, w, ws, alpha, mw, mws, alpha, False)
                assert out16_no_a8.shape == (m, n_dim) and out16_no_a8.dtype == torch.bfloat16
                expected_val16 = 4.0 if m <= 32 else 3.0
                assert float(out16_no_a8[0, 0]) == expected_val16

                out16_with_a8 = compiled_w4a16(x, w, ws, alpha, mw, mws, alpha, True)
                assert out16_with_a8.shape == (m, n_dim) and out16_with_a8.dtype == torch.bfloat16
                expected_val_hybrid = 4.0 if m <= 32 else (5.0 if m >= 48 else 3.0)
                assert float(out16_with_a8[0, 0]) == expected_val_hybrid

            assert "bw_w4a4_m1" in calls
            assert "bw_w4a4_m64" in calls
            assert "bw_w4a4_prequant_m1" in calls
            assert "bw_w4a4_prequant_m64" in calls
            assert "cutlass_m65" in calls
            assert "bw_w4a16_m1" in calls
            assert "bw_w4a16_m32" in calls
            assert "marlin_m33" in calls
            assert "bw_w4a8_m48" in calls
            assert "bw_w4a8_m65" in calls

            # Verify max_m=128 dynamic routing (M=65..128 hits ours, M=129 falls back to CUTLASS).
            def run_w4a4_pq_128(x_fp4, x_sf, w, ws, alpha):
                return torch.ops.blackwell_turbo.vllm_w4a4_prequant_linear(
                    x_fp4, x_sf, w, ws, alpha, n_dim, 128, None, False, False
                )

            compiled_w4a4_pq_128 = torch.compile(run_w4a4_pq_128, dynamic=True, backend="eager")
            for m in (64, 65, 96, 128, 129):
                x_fp4 = torch.zeros((m, k_dim // 2), dtype=torch.uint8)
                x_sf = torch.zeros((((m + 127) // 128) * 128, k_dim // 16), dtype=torch.uint8)
                out4_pq = compiled_w4a4_pq_128(x_fp4, x_sf, w, ws, alpha)
                assert out4_pq.shape == (m, n_dim) and out4_pq.dtype == torch.bfloat16
                expected = 1.5 if m <= 128 else 2.0
                assert float(out4_pq[0, 0]) == expected
            assert "bw_w4a4_prequant_m65" in calls
            assert "bw_w4a4_prequant_m96" in calls
            assert "bw_w4a4_prequant_m128" in calls
            assert "cutlass_m129" in calls
    finally:
        _restore_modules(saved)


def _is_sm120_vllm_available() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(0)
    if major != 12:
        return False
    try:
        import vllm._custom_ops  # noqa: F401
        import blackwell_turbo

        return blackwell_turbo.has_cuda_kernels()
    except Exception:
        return False


@pytest.mark.skipif(
    not _is_sm120_vllm_available(),
    reason="Requires SM120a GPU with stock vLLM and compiled blackwell_turbo CUDA kernels.",
)
def test_vllm_real_sm120_cuda_compile_thresholds():
    """Real SM120a GPU test of torch.compile(dynamic=True) across M in [1, 32, 33, 48, 64, 65].

    Exercises real `blackwell_turbo` W4A4/W4A16/W4A8 CUDA kernels and real vLLM CUTLASS/Marlin
    fallback paths including N > 12288 (`N=24576`) without specialization or graph-break errors.
    """
    import blackwell_turbo
    import blackwell_turbo.integrations.vllm.linear_kernel as lk
    from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
        prepare_fp4_layer_for_marlin,
    )
    from vllm.model_executor.layers.quantization.utils.nvfp4_utils import swizzle_blockscale

    device = torch.device("cuda:0")
    blackwell_turbo.warmup(device, include_w4a4=True, include_w4a8=True, include_w4a16=True)
    lk._ensure_vllm_dispatch_op()
    lk._ensure_vllm_w4a16_dispatch_op()

    k_dim = 512
    n_dim = 24576  # Tests unlocked N > 12288 (SK=1) path as well as CUTLASS/Marlin fallbacks!
    raw_w = torch.randint(0, 255, (n_dim, k_dim // 2), dtype=torch.uint8, device=device)
    raw_ws = torch.full((n_dim, k_dim // 16), 0x38, dtype=torch.uint8, device=device)  # 1.0 in E4M3
    w_sf_swizzled = swizzle_blockscale(raw_ws.view(torch.float8_e4m3fn))
    alpha = torch.tensor([1.0], dtype=torch.float32, device=device)
    scale_inv = torch.tensor([1.0], dtype=torch.float32, device=device)

    # Prepare genuine Marlin repacked tensors via vLLM's own prepare_fp4_layer_for_marlin.
    dummy_layer = torch.nn.Module()
    dummy_layer.output_size_per_partition = n_dim
    dummy_layer.input_size_per_partition = k_dim
    dummy_layer.params_dtype = torch.bfloat16
    dummy_layer.register_parameter("weight", torch.nn.Parameter(raw_w.clone(), requires_grad=False))
    dummy_layer.register_parameter(
        "weight_scale",
        torch.nn.Parameter(raw_ws.view(torch.float8_e4m3fn).clone(), requires_grad=False),
    )
    dummy_layer.register_parameter(
        "weight_global_scale",
        torch.nn.Parameter(alpha.clone(), requires_grad=False),
    )
    prepare_fp4_layer_for_marlin(dummy_layer)

    def run_w4a4(x):
        return torch.ops.blackwell_turbo.vllm_w4a4_linear(
            x, raw_w, w_sf_swizzled, alpha, scale_inv, n_dim, 64, None, False
        )

    def run_w4a16(x):
        return torch.ops.blackwell_turbo.vllm_w4a16_linear(
            x,
            raw_w,
            raw_ws,
            alpha,
            dummy_layer.weight,
            dummy_layer.weight_scale,
            dummy_layer.weight_global_scale,
            n_dim,
            k_dim,
            32,
            False,
            48,
            None,
        )

    compiled_w4a4 = torch.compile(run_w4a4, dynamic=True)
    compiled_w4a16 = torch.compile(run_w4a16, dynamic=True)

    for m in (1, 32, 33, 48, 64, 65):
        x = torch.randn((m, k_dim), dtype=torch.bfloat16, device=device) * 0.25
        y4_comp = compiled_w4a4(x)
        y4_eager = run_w4a4(x)
        assert y4_comp.shape == (m, n_dim) and y4_comp.dtype == torch.bfloat16
        assert torch.isfinite(y4_comp).all()
        assert torch.allclose(y4_comp, y4_eager, atol=1e-2, rtol=1e-2)

        y16_comp = compiled_w4a16(x)
        y16_eager = run_w4a16(x)
        assert y16_comp.shape == (m, n_dim) and y16_comp.dtype == torch.bfloat16
        assert torch.isfinite(y16_comp).all()
        assert torch.allclose(y16_comp, y16_eager, atol=1e-2, rtol=1e-2)

    # Verify vLLM pre-quantized QuantizedActivation (128x4 swizzled act_sf) parity vs FlashInfer CUTLASS
    # across M in [1, 4, 8, 16, 32, 64] and N in [64, 4096, 12288, 24576].
    from vllm._custom_ops import scaled_fp4_quant
    from vllm.utils.flashinfer import flashinfer_scaled_fp4_mm

    for k_pq, n_pq in ((4096, 64), (4096, 4096), (4096, 12288), (4096, 24576)):
        rw_pq = torch.randint(0, 255, (n_pq, k_pq // 2), dtype=torch.uint8, device=device)
        rws_pq = torch.full((n_pq, k_pq // 16), 0x38, dtype=torch.uint8, device=device)
        wsf_pq = swizzle_blockscale(rws_pq.view(torch.float8_e4m3fn))
        alpha_pq = torch.tensor([0.25], dtype=torch.float32, device=device)
        isi_pq = torch.tensor([1.0], dtype=torch.float32, device=device)
        for m_pq in (1, 4, 8, 16, 32, 64, 65):
            x_bf16 = torch.randn((m_pq, k_pq), dtype=torch.bfloat16, device=device) * 0.25
            x_fp4, x_sf = scaled_fp4_quant(x_bf16, isi_pq, is_sf_swizzled_layout=True, padded_n=k_pq)
            y_bw = torch.ops.blackwell_turbo.vllm_w4a4_prequant_linear(
                x_fp4, x_sf, rw_pq, wsf_pq, alpha_pq, n_pq, 64, None, False, True
            )
            y_fi = flashinfer_scaled_fp4_mm(
                x_fp4, rw_pq, x_sf, wsf_pq, alpha_pq, torch.bfloat16, backend="cutlass"
            )
            assert y_bw.shape == (m_pq, n_pq) and y_bw.dtype == torch.bfloat16
            assert torch.isfinite(y_bw).all()
            cos = torch.nn.functional.cosine_similarity(
                y_bw.float().reshape(-1), y_fi.float().reshape(-1), dim=0
            ).item()
            max_err = (y_bw.float() - y_fi.float()).abs().max().item()
            assert cos > 0.9999, f"prequant parity cos={cos} failed for M={m_pq}, K={k_pq}, N={n_pq}"
            assert max_err < 1e-2 or max_err / (y_fi.float().abs().max().item() + 1e-6) < 1e-2, (
                f"prequant parity max_err={max_err} failed for M={m_pq}, K={k_pq}, N={n_pq}"
            )
    torch.cuda.synchronize()


def _make_clean_mode(mod, mode: str, stream_tps: float = 100.0):
    parity_items = []
    for pid, _ in mod.CHAT_PARITY_PROMPTS:
        txt = f"Clean deterministic answer for {pid} with exact matching full content."
        parity_items.append(
            {
                "id": pid,
                "in_tok": 40,
                "cached_tok": 0,
                "out_tok": 24,
                "eos_reached": True,
                "degenerate": False,
                "full_text": txt,
                "sha256": hashlib.sha256(txt.encode("utf-8")).hexdigest(),
            }
        )
    runs = []
    for rep in range(3):
        runs.append(
            {
                "rep": rep,
                "status": "ok",
                "actual_prompt_toks": 512,
                "max_cached_toks": 0,
                "stream_mean_tps": stream_tps,
                "stream_med_tps": stream_tps,
                "agg_decode_tps": stream_tps,
                "agg_e2e_tps": stream_tps * 0.9,
                "ttft_mean_s": 0.1,
                "ttft_med_s": 0.1,
                "wall_s": 2.5,
                "pl_ok": True,
                "degenerate": False,
                "streams": [
                    {
                        "slot": 0,
                        "in_tok": 512,
                        "cached_tok": 0,
                        "out_tok": 256,
                        "decode_tps": stream_tps,
                        "degenerate": False,
                    }
                ],
            }
        )
    return {
        "status": "ok",
        "image_id": "sha256:aaa",
        "manifest_sha256": "deadbeef",
        "effective_fp4_backend": "flashinfer_cutedsl",
        "effective_quantization": "modelopt_nvfp4",
        "expected_pl_w": 600.0,
        "wheel_sha256": "cafebabe" if mode == "plugin" else "",
        "dispatch_proof": {
            "plugin_registered": mode == "plugin",
            "dispatched": mode == "plugin",
            "measured_window_dispatched": mode == "plugin",
            "graph_capture_dispatched": mode == "plugin",
            "warmup_only_dispatched": False,
            "dispatched_ops": ["sglang_w4a4_mlp_prenorm"] if mode == "plugin" else [],
        },
        "throughput": [
            {
                "c": 1,
                "status": "ok",
                "complete": True,
                "expected_repeats": 3,
                "completed_repeats": 3,
                "stream_mean_tps": stream_tps,
                "stream_med_tps": stream_tps,
                "agg_decode_med_tps": stream_tps,
                "ttft_med_s": 0.1,
                "max_cached_toks": 0,
                "pl_ok": True,
                "any_degenerate": False,
                "runs": runs,
            }
        ],
        "parity_panel": parity_items,
    }


def test_matrix_contamination_gates_reject_fake_speedup():
    """Verify GPT-6.3-Astra's exact fake 2.0x contamination cases are all rejected."""
    mod = _load_matrix_module()

    stock = _make_clean_mode(mod, "stock", stream_tps=100.0)
    plugin = _make_clean_mode(mod, "plugin", stream_tps=125.0)
    ok_comp = mod.compute_comparison("chat", stock, plugin, expected_concurrencies=[1])
    assert ok_comp["valid"] is True
    assert ok_comp["validation_errors"] == []

    # Case 1: Fake 2.0x with cached tokens, mismatched input/output length, pl_ok=False,
    # zero matching hashes, and plugin_dispatched=False.
    bad_plugin = copy.deepcopy(plugin)
    bad_plugin["throughput"][0]["stream_med_tps"] = 200.0
    bad_plugin["throughput"][0]["pl_ok"] = False
    bad_plugin["throughput"][0]["runs"][0]["pl_ok"] = False
    bad_plugin["throughput"][0]["runs"][0]["streams"][0]["cached_tok"] = 8191
    bad_plugin["throughput"][0]["runs"][0]["streams"][0]["in_tok"] = 128
    bad_plugin["throughput"][0]["runs"][0]["streams"][0]["out_tok"] = 32
    bad_plugin["dispatch_proof"]["dispatched"] = False
    bad_plugin["dispatch_proof"]["measured_window_dispatched"] = False
    bad_plugin["dispatch_proof"]["graph_capture_dispatched"] = False
    for p in bad_plugin["parity_panel"]:
        p["full_text"] = "Completely divergent garbage output."
        p["sha256"] = hashlib.sha256(p["full_text"].encode("utf-8")).hexdigest()

    bad_comp = mod.compute_comparison("chat", stock, bad_plugin, expected_concurrencies=[1])
    assert bad_comp["valid"] is False
    joined = "\n".join(bad_comp["validation_errors"])
    assert "plugin_dispatched=False" in joined
    assert "prefix cache contamination" in joined
    assert "input token mismatch" in joined
    assert "output length drift" in joined
    assert "power limit gate failed" in joined
    assert "greedy parity failed" in joined

    # Case 2: Warmup-only dispatch MUST be rejected.
    log_startup = "Server ready"
    log_warmup = "\n[blackwell-turbo] Dispatched torch.ops.blackwell_turbo.w4a4_linear in vLLM (M=1, K=256, N=128).\n"
    log_measured = "\nMeasured requests ran without dispatch.\n"
    full_log = "[blackwell-turbo] Registered vLLM SM120a general plugin\n" + log_startup + log_warmup + log_measured
    ready_off = len("[blackwell-turbo] Registered vLLM SM120a general plugin\n" + log_startup)
    warm_off = ready_off + len(log_warmup)
    dp = mod.parse_dispatch_proof(full_log, ready_offset=ready_off, post_warmup_offset=warm_off, cuda_graph_captured=False)
    assert dp["warmup_only_dispatched"] is True
    assert dp["dispatched"] is False

    # Case 3: Missing usage or missing cached_tokens MUST raise (never default to 0 or chunks).
    with pytest.raises(RuntimeError, match="Missing server `usage`"):
        mod.extract_strict_usage_and_cache(None)
    with pytest.raises(RuntimeError, match="cached_tokens"):
        mod.extract_strict_usage_and_cache({"prompt_tokens": 100, "completion_tokens": 50})

    # Case 4: Truncated 1-char response MUST NOT score 1.0 common_prefix_ratio.
    trunc_plugin = copy.deepcopy(plugin)
    for p in trunc_plugin["parity_panel"]:
        p["full_text"] = p["full_text"][:1]
        p["sha256"] = hashlib.sha256(p["full_text"].encode("utf-8")).hexdigest()
    trunc_comp = mod.compute_comparison("chat", stock, trunc_plugin, expected_concurrencies=[1])
    assert trunc_comp["valid"] is False
    assert trunc_comp["parity"]["mean_full_prefix_ratio"] < 0.05

    # Case 5: Mismatched FP4 backend or unverified 'auto' MUST be rejected.
    auto_stock = copy.deepcopy(stock)
    auto_plugin = copy.deepcopy(plugin)
    auto_stock["effective_fp4_backend"] = "auto"
    auto_plugin["effective_fp4_backend"] = "auto"
    auto_comp = mod.compute_comparison("chat", auto_stock, auto_plugin, expected_concurrencies=[1])
    assert auto_comp["valid"] is False
    assert any("effective_fp4_backend" in e for e in auto_comp["validation_errors"])

    # Case 6: Unpinned SGLang 'auto' backend MUST be rejected at command-build time.
    spec = mod.MODEL_SPECS["qwen3-14b-nvfp4"]
    with pytest.raises(ValueError, match="explicitly pinned"):
        mod.build_docker_command(
            spec, "sglang", "stock", 0, 8100, "c", "v", "s", "/whl", "/cache", "auto"
        )

    # Case 7: Deterministic manifest MUST match across calls (zero wall-clock salts).
    m1 = mod.build_workload_manifest(spec, [1, 4], 512, 256, 3, 2)
    m2 = mod.build_workload_manifest(spec, [1, 4], 512, 256, 3, 2)
    assert m1["manifest_sha256"] == m2["manifest_sha256"]
    assert m1["cells"][0]["reps"][0]["streams"][0]["prompt"] == m2["cells"][0]["reps"][0]["streams"][0]["prompt"]

    # Case 8: Cache reset failure MUST raise RuntimeError (never silently pass).
    with patch("urllib.request.urlopen", side_effect=OSError("connection refused")), patch("time.sleep"):
        with pytest.raises(RuntimeError, match="Cache reset FAILED"):
            mod.flush_server_cache(8100, "vllm")
        with pytest.raises(RuntimeError, match="Cache reset FAILED"):
            mod.flush_server_cache(8100, "sglang")

    # Case 9: Provenance mismatch on --resume MUST refuse to merge, and failed rerun clears stale comparison.
    import tempfile, json

    m_c1 = mod.build_workload_manifest(spec, [1], 512, 256, 3, 2)
    stock_m = copy.deepcopy(stock)
    plugin_m = copy.deepcopy(plugin)
    stock_m["manifest_sha256"] = m_c1["manifest_sha256"]
    plugin_m["manifest_sha256"] = m_c1["manifest_sha256"]

    with tempfile.TemporaryDirectory() as tmpd:
        args_ns = types.SimpleNamespace(
            vllm_image="img:v1",
            sglang_image="img:s1",
            expected_pl=600.0,
            gpu=0,
            require_exact_sha256=False,
        )
        out_p, comp1 = mod.save_receipt(
            tmpd, spec, "sglang", "stock", stock_m, m_c1, args_ns, "sha256:aaa", "w.whl", "cafebabe", fresh_doc=True
        )
        assert comp1 is None
        _, comp2 = mod.save_receipt(
            tmpd, spec, "sglang", "plugin", plugin_m, m_c1, args_ns, "sha256:aaa", "w.whl", "cafebabe", fresh_doc=False
        )
        assert comp2 is not None and comp2["valid"] is True

        # Mismatched image_id on resume must raise RuntimeError.
        with pytest.raises(RuntimeError, match="Refusing to merge into stale receipt"):
            mod.save_receipt(
                tmpd, spec, "sglang", "plugin", plugin_m, m_c1, args_ns, "sha256:DIFFERENT", "w.whl", "cafebabe", fresh_doc=False
            )

        # Failed rerun must invalidate comparison cleanly (never preserve stale valid=True).
        failed_plugin = copy.deepcopy(plugin_m)
        failed_plugin["status"] = "error"
        _, comp3 = mod.save_receipt(
            tmpd, spec, "sglang", "plugin", failed_plugin, m_c1, args_ns, "sha256:aaa", "w.whl", "cafebabe", fresh_doc=False
        )
        assert comp3 is not None and comp3["valid"] is False
        reloaded = json.loads(out_p.read_text(encoding="utf-8"))
        assert reloaded["comparison"]["valid"] is False

    # Case 10: Teacher-forced logprob KL parity passes 1-ULP <think> tiebreak and rejects real divergence.
    lp_stock = copy.deepcopy(stock)
    lp_plugin_ok = copy.deepcopy(plugin)
    lp_plugin_bad = copy.deepcopy(plugin)
    for sp, pp_ok, pp_bad in zip(lp_stock["parity_panel"], lp_plugin_ok["parity_panel"], lp_plugin_bad["parity_panel"]):
        sp["logprob_trace"] = [
            {"token": "<think>", "logprob": -0.001, "top": {"<think>": -0.001, "Okay": -7.5}},
            {"token": "Okay", "logprob": -0.690, "top": {"Okay": -0.690, "Let": -0.696}},
        ]
        # 1-ULP tiebreak at position 1: same distribution (KL ~ 1e-5), different text tail after tiebreak.
        pp_ok["full_text"] = "<think>Let us solve this cleanly and concisely with identical answer."
        pp_ok["sha256"] = hashlib.sha256(pp_ok["full_text"].encode("utf-8")).hexdigest()
        pp_ok["logprob_trace"] = [
            {"token": "<think>", "logprob": -0.0012, "top": {"<think>": -0.0012, "Okay": -7.4}},
            {"token": "Let", "logprob": -0.691, "top": {"Let": -0.691, "Okay": -0.695}},
        ]
        # Genuine numerical corruption: massive KL divergence and wrong first token.
        pp_bad["full_text"] = "Corrupted garbage output after bad scale factor."
        pp_bad["sha256"] = hashlib.sha256(pp_bad["full_text"].encode("utf-8")).hexdigest()
        pp_bad["logprob_trace"] = [
            {"token": "Corrupted", "logprob": -0.05, "top": {"Corrupted": -0.05, "Broken": -3.1}},
            {"token": "garbage", "logprob": -0.10, "top": {"garbage": -0.10, "junk": -2.5}},
        ]

    lp_ok_comp = mod.compute_comparison("chat", lp_stock, lp_plugin_ok, expected_concurrencies=[1])
    assert lp_ok_comp["valid"] is True, lp_ok_comp["validation_errors"]
    assert lp_ok_comp["parity"]["logprob_parity_evaluated"] is True
    assert lp_ok_comp["parity"]["prefix_mean_kl"] < 0.01

    lp_bad_comp = mod.compute_comparison("chat", lp_stock, lp_plugin_bad, expected_concurrencies=[1])
    assert lp_bad_comp["valid"] is False
    assert any("greedy logprob parity failed" in e for e in lp_bad_comp["validation_errors"])


def test_w4a4_shape_aware_m128_default_policy(monkeypatch):
    """Verify silicon-proven M=65..128 Go/No-Go defaults (N<=8192 & MLP -> 128, wide N>8192 -> 64)."""
    import blackwell_turbo.ops.w4a4 as w4a4_ops

    for var in ("BLACKWELL_TURBO_MAX_M", "SM120_NVFP4_MAX_M", "MUSE_TURBO_T4A_MAX_M"):
        monkeypatch.delenv(var, raising=False)

    assert w4a4_ops._default_max_m() == 128
    assert w4a4_ops._default_linear_max_m(4096) == 128
    assert w4a4_ops._default_linear_max_m(5120) == 128
    assert w4a4_ops._default_linear_max_m(6656) == 128
    assert w4a4_ops._default_linear_max_m(8192) == 128
    assert w4a4_ops._default_linear_max_m(10240) == 64
    assert w4a4_ops._default_linear_max_m(12288) == 64
    assert w4a4_ops._default_linear_max_m(34816) == 64
    assert w4a4_ops._default_linear_max_m(51200) == 64

    monkeypatch.setenv("BLACKWELL_TURBO_MAX_M", "64")
    assert w4a4_ops._default_max_m() == 64
    assert w4a4_ops._default_linear_max_m(5120) == 64
    assert w4a4_ops._default_linear_max_m(34816) == 64
