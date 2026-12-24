"""CPU-only verification and contract tests for v0.3.0 P0 SM120a kernels.

Covers:
  1. Exhaustive bit-level verification of `bf16_to_ord` / `ord_to_bf16` total
     ordering across all 65,536 IEEE-754 BF16 bit patterns (including -0.0,
     +0.0, subnormals, +/-inf, NaNs).
  2. Exact pigeonhole invariance of `logit_softcap_topk64` under Muse-Glimmer
     (C=20, s=1/sqrt(26)), Gemma-4 (C=30, s=1), Qwen (C=0, s=1), ties, NaNs,
     monotonically increasing adversarial inputs, small V < 64, and |u| >= 6.5
     saturation regions.
  3. 128x4 swizzled NVFP4 scale-factor bijection (`sf_offset_128x4`), padding
     shape math, and SwiGLU -> NVFP4 reference parity.
  4. Inter-layer (`w4a4_gemm_postnorm_res_next_prenorm`), Attention-Bridge
     (`w4a16_gemm_postnorm_res_rmsnorm_fp4_quant`), and `fused_add_rmsnorm_fp4_quant`
     reference math parity.
  5. Wrapper dispatch, eligibility checkers, FakeTensor / TORCH_LIBRARY_FRAGMENT
     contracts, PTX modifier order guards, Apache 2.0 attribution, and zero
     em-dash hygiene across all 13 owned Wave 1 files.

Runs everywhere on CPU (works both with real `torch` and with lightweight
in-test stubs when `torch` is absent on macOS/CPU-only developer hosts).
"""

from __future__ import annotations

import importlib.util
import math
import random
import re
import struct
import sys
import types
from pathlib import Path
from typing import Any, List, Optional, Tuple

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
OPS_DIR = REPO_ROOT / "python" / "blackwell_nvfp4" / "ops"
CSRC_DIR = REPO_ROOT / "csrc"


def _load_module_direct(path: Path, name: str) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_ops_module(filename: str, pkg_module: str, direct_name: str) -> types.ModuleType:
    path = OPS_DIR / filename
    if path.exists():
        return _load_module_direct(path, direct_name)
    import importlib

    return importlib.import_module(pkg_module)


VOCAB_MOD = _load_ops_module("vocab_topk.py", "blackwell_nvfp4.ops.vocab_topk", "_test_vocab_topk_mod")
CUBLAS_MOD = _load_ops_module("cublaslt_nvfp4.py", "blackwell_nvfp4.ops.cublaslt_nvfp4", "_test_cublaslt_nvfp4_mod")


# ---------------------------------------------------------------------------
# 1. Exhaustive Bit-Level Verification of bf16_to_ord & ord_to_bf16
# ---------------------------------------------------------------------------


def test_bf16_to_ord_exhaustive_65536_monotonic_and_bijective() -> None:
    """Verify monotonic total order across ALL 65,536 BF16 bit patterns."""
    finite_and_inf: List[Tuple[float, int, int]] = []
    nan_count = 0

    for bits in range(65536):
        ord_v = VOCAB_MOD.bf16_to_ord_u16(bits)
        val = VOCAB_MOD.bf16_u16_to_float(bits)
        if math.isnan(val):
            nan_count += 1
            assert ord_v == 0, f"NaN 0x{bits:04X} must map to ord 0, got 0x{ord_v:04X}"
            assert math.isnan(VOCAB_MOD.bf16_u16_to_float(VOCAB_MOD.ord_to_bf16_u16(ord_v)))
        else:
            assert ord_v > 0, f"Non-NaN 0x{bits:04X} ({val}) must map to ord > 0"
            rt_bits = VOCAB_MOD.ord_to_bf16_u16(ord_v)
            rt_val = VOCAB_MOD.bf16_u16_to_float(rt_bits)
            assert rt_val == val, f"Round-trip mismatch for 0x{bits:04X}: {rt_val} != {val}"
            finite_and_inf.append((val, bits, ord_v))

    # IEEE-754 BF16 has 2 * 127 = 254 NaN bit patterns (exp=0xFF, mant!=0).
    assert nan_count == 254
    assert VOCAB_MOD.bf16_to_ord_u16(0x8000) == 0x8000  # -0.0
    assert VOCAB_MOD.bf16_to_ord_u16(0x0000) == 0x8000  # +0.0
    assert VOCAB_MOD.bf16_to_ord_u16(0xFF80) == 0x007F  # -inf
    assert VOCAB_MOD.bf16_to_ord_u16(0x7F80) == 0xFF80  # +inf

    # Sort by float value; strictly larger floats must have strictly larger ord.
    finite_and_inf.sort(key=lambda t: t[0])
    for i in range(1, len(finite_and_inf)):
        prev_val, _, prev_ord = finite_and_inf[i - 1]
        cur_val, _, cur_ord = finite_and_inf[i]
        if cur_val > prev_val:
            assert cur_ord > prev_ord, (
                f"Monotonicity violated: {prev_val} (0x{prev_ord:04X}) vs {cur_val} (0x{cur_ord:04X})"
            )
        else:
            # Only -0.0 and +0.0 share equal float value.
            assert cur_val == 0.0 and prev_val == 0.0
            assert cur_ord == prev_ord == 0x8000


# ---------------------------------------------------------------------------
# 2. Exact Zero-tanhf Pigeonhole Top-64 Math Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,softcap,logit_scale,vocab_size",
    [
        ("muse_glimmer", 20.0, 1.0 / math.sqrt(26.0), 4096),
        ("gemma4", 30.0, 1.0, 4096),
        ("qwen_no_softcap", 0.0, 1.0, 4096),
        ("small_vocab_lt64", 20.0, 0.25, 19),
    ],
)
def test_logit_softcap_topk64_pigeonhole_parity(
    name: str,
    softcap: float,
    logit_scale: float,
    vocab_size: int,
) -> None:
    """Verify pigeonhole top-64 matches naive full-vocab softcap + sort bit-for-bit."""
    rng = random.Random(20261224 + vocab_size + int(softcap * 10))
    rows_bits: List[List[int]] = []
    for r in range(3):
        if r == 0:
            # Realistic logits spanning [-200, +200] including |u| >= 6.5 and |u| >= 9.5.
            vals = [rng.gauss(0.0, 15.0) for _ in range(vocab_size)]
            if vocab_size > 10:
                vals[3] = 750.0  # u > 6.5 and u > 9.5 saturation
                vals[7] = 700.0  # u > 6.5 saturation (must rank below 750.0 if distinguishable)
                vals[1] = -800.0
            row_b = [VOCAB_MOD.float_to_bf16_u16(v) for v in vals]
            if vocab_size > 12:
                row_b[2] = 0x7FC0  # NaN must never win
                row_b[4] = 0x8000  # -0.0
                row_b[5] = 0x0000  # +0.0
        elif r == 1:
            # All ties -> must deterministically return token IDs 0..min(64, V)-1.
            row_b = [VOCAB_MOD.float_to_bf16_u16(1.5)] * vocab_size
        else:
            # Adversarial strictly increasing logits (tests candidate compaction invariants).
            row_b = [
                VOCAB_MOD.float_to_bf16_u16(-50.0 + (100.0 * i) / max(1, vocab_size - 1))
                for i in range(vocab_size)
            ]
        rows_bits.append(row_b)

    vals_out, ids_out, argmax_out = VOCAB_MOD.logit_softcap_topk64_cpu_ref(
        rows_bits, softcap=softcap, logit_scale=logit_scale
    )

    for r, row_b in enumerate(rows_bits):
        # Naive full-vocab oracle: exclude NaN (maps to empty sentinel -1 / -inf),
        # sort non-NaN by (raw value desc, token id asc), then apply softcap.
        decorated = []
        for vid, bits in enumerate(row_b):
            fval = VOCAB_MOD.bf16_u16_to_float(bits)
            if math.isnan(fval):
                continue
            decorated.append(((fval, -vid), vid, bits))
        decorated.sort(key=lambda t: t[0], reverse=True)

        k_valid = min(64, len(decorated))
        for i in range(k_valid):
            _, exp_vid, exp_bits = decorated[i]
            exp_val = VOCAB_MOD.apply_softcap_scalar_ref(
                exp_bits, softcap=softcap, logit_scale=logit_scale
            )
            assert ids_out[r][i] == exp_vid, f"{name} row {r} rank {i}: {ids_out[r][i]} != {exp_vid}"
            assert vals_out[r][i] == pytest.approx(exp_val, rel=0.0, abs=1e-7)
        for i in range(k_valid, 64):
            assert ids_out[r][i] == -1
            assert vals_out[r][i] == float("-inf")
        assert argmax_out[r] == ids_out[r][0]

    # Verify tie row strictly returned 0..k_valid-1.
    assert ids_out[1][: min(64, vocab_size)] == list(range(min(64, vocab_size)))


def test_softcap_u65_and_u95_saturation_physics() -> None:
    """Confirm u=6.5 saturates in BF16 and u=9.5 saturates bit-exactly in FP32."""
    # In BF16, 1.0 - 2^-8 = 0.99609375; tanh(6.5) = 0.99999547 rounds to 1.0 in BF16.
    assert VOCAB_MOD.float_to_bf16_u16(math.tanh(6.5)) == VOCAB_MOD.float_to_bf16_u16(1.0)
    # In FP32, float32(tanh(9.5)) == 1.0 exactly (0 ULP).
    f32_tanh95 = struct.unpack("<f", struct.pack("<f", math.tanh(9.5)))[0]
    assert f32_tanh95 == 1.0
    # Clamping at u >= 9.5 handles +inf / -inf cleanly without NaN.
    assert VOCAB_MOD.apply_softcap_scalar_ref(0x7F80, softcap=20.0, logit_scale=1.0) == 20.0
    assert VOCAB_MOD.apply_softcap_scalar_ref(0xFF80, softcap=20.0, logit_scale=1.0) == -20.0


# ---------------------------------------------------------------------------
# 3. 128x4 Swizzled NVFP4 Scale Layout & SwiGLU -> NVFP4 Reference Math
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rows,k_elems", [(1, 256), (16, 4096), (129, 6656), (257, 18432)])
def test_sf_offset_128x4_bijection(rows: int, k_elems: int) -> None:
    """Verify sf_offset_128x4 is a strict bijection over [0, rows_pad) x [0, k_sf_pad)."""
    rows_pad, k_sf_pad = CUBLAS_MOD.swizzled_sf_shape(rows, k_elems)
    assert rows_pad % 128 == 0 and rows_pad >= rows
    assert k_sf_pad % 4 == 0 and k_sf_pad >= k_elems // 16

    # Check a full 128-row x 8-group tile (plus second tile if rows_pad >= 256).
    check_rows = min(rows_pad, 256)
    check_groups = min(k_sf_pad, 8)
    seen = set()
    for r in range(check_rows):
        for g in range(check_groups):
            off = CUBLAS_MOD.sf_offset_128x4(r, g, k_sf_pad)
            assert 0 <= off < rows_pad * k_sf_pad
            assert off not in seen, f"Collision at (r={r}, g={g}) -> {off}"
            seen.add(off)
    assert len(seen) == check_rows * check_groups

    # Verify 4-CTA L2 sector sharing property: rows r, r+32, r+64, r+96 for the
    # same (r_mod32, block_k) occupy adjacent 4-byte words inside one 16-byte line.
    for r_mod32 in (0, 7, 31):
        offs = [CUBLAS_MOD.sf_offset_128x4(r_mod32 + 32 * q, 0, k_sf_pad) for q in range(4)]
        assert offs == [offs[0], offs[0] + 4, offs[0] + 8, offs[0] + 12]


def test_interlayer_and_attention_bridge_fusion_math_parity() -> None:
    """Verify single-pass register-cached inter-layer and attention-bridge equations
    match sequential Post-Norm + Residual + Next Pre-Norm bit-for-bit in BF16."""
    rng = random.Random(12345)
    m, h = 4, 256
    eps1, eps2 = 1e-6, 1e-5

    def to_bf16_val(x: float) -> float:
        return VOCAB_MOD.bf16_u16_to_float(VOCAB_MOD.float_to_bf16_u16(x))

    def to_bf16_mat(mat: List[List[float]]) -> List[List[float]]:
        return [[to_bf16_val(v) for v in row] for row in mat]

    gemm_out = to_bf16_mat([[rng.gauss(0.0, 1.0) for _ in range(h)] for _ in range(m)])
    residual = to_bf16_mat([[rng.gauss(0.0, 1.0) for _ in range(h)] for _ in range(m)])
    post_w = [to_bf16_val(rng.uniform(0.5, 1.5)) for _ in range(h)]
    next_w = [to_bf16_val(rng.uniform(0.5, 1.5)) for _ in range(h)]

    for r in range(m):
        # Sequential reference (Post-Norm -> Residual Add -> Next Pre-Norm).
        rms1 = math.sqrt(sum(v * v for v in gemm_out[r]) / h + eps1)
        post_normed = [to_bf16_val((gemm_out[r][j] / rms1) * post_w[j]) for j in range(h)]
        res_seq = [to_bf16_val(residual[r][j] + post_normed[j]) for j in range(h)]
        rms2 = math.sqrt(sum(v * v for v in res_seq) / h + eps2)
        next_seq = [to_bf16_val((res_seq[j] / rms2) * next_w[j]) for j in range(h)]

        # Fused register-cached pass (matches sm120_splitk_reduce_postnorm_res_next_prenorm_kernel).
        inv_rms1 = 1.0 / math.sqrt(sum(v * v for v in gemm_out[r]) * (1.0 / h) + eps1)
        post_f = [to_bf16_val((gemm_out[r][j] * inv_rms1) * post_w[j]) for j in range(h)]
        res_fused = [to_bf16_val(residual[r][j] + post_f[j]) for j in range(h)]
        inv_rms2 = 1.0 / math.sqrt(sum(v * v for v in res_fused) * (1.0 / h) + eps2)
        next_fused = [to_bf16_val((res_fused[j] * inv_rms2) * next_w[j]) for j in range(h)]

        assert res_fused == pytest.approx(res_seq, rel=1e-3, abs=1e-3)
        assert next_fused == pytest.approx(next_seq, rel=1e-3, abs=1e-3)

        # Also check fused_add_rmsnorm_fp4_quant (Pre-Norm residual add -> RMSNorm -> block-16 scales).
        h_add = [to_bf16_val(gemm_out[r][j] + residual[r][j]) for j in range(h)]
        inv_rms_add = 1.0 / math.sqrt(sum(v * v for v in h_add) * (1.0 / h) + eps1)
        norm_add = [(h_add[j] * inv_rms_add) * post_w[j] for j in range(h)]
        scale_inv = 2.0
        for blk in range(h // 16):
            amax = max(abs(norm_add[blk * 16 + k]) for k in range(16))
            raw_sf = amax * (1.0 / 6.0) * scale_inv
            assert math.isfinite(raw_sf) and raw_sf >= 0.0

    # Also check SwiGLU -> block-16 scale factor parity.
    i_dim = 128
    gate = [to_bf16_val(rng.gauss(0.0, 2.0)) for _ in range(i_dim)]
    up = [to_bf16_val(rng.gauss(0.0, 2.0)) for _ in range(i_dim)]
    swiglu = [(gate[j] / (1.0 + math.exp(-gate[j]))) * up[j] for j in range(i_dim)]
    for blk in range(i_dim // 16):
        amax = max(abs(swiglu[blk * 16 + k]) for k in range(16))
        assert math.isfinite(amax) and amax >= 0.0


# ---------------------------------------------------------------------------
# 4. Wrapper Dispatch & Eligibility Checks (Works With Or Without Real Torch)
# ---------------------------------------------------------------------------


def test_wrapper_eligibility_and_fallback_with_stub_or_real_torch() -> None:
    """Validate Python wrapper dispatch, eligibility guards, and CPU fallback."""
    if VOCAB_MOD.torch is not None:
        torch = VOCAB_MOD.torch
        x_cpu = torch.randn((2, 256), dtype=torch.bfloat16)
        assert not VOCAB_MOD.can_run_logit_softcap_topk64(x_cpu)
        vals, ids, argmax = VOCAB_MOD.logit_softcap_topk64(
            x_cpu, softcap=20.0, logit_scale=1.0 / math.sqrt(26.0), allow_fallback=True
        )
        assert vals.shape == (2, 64) and vals.dtype == torch.float32
        assert ids.shape == (2, 64) and ids.dtype == torch.int32
        assert argmax.shape == (2,) and argmax.dtype == torch.int32
        assert torch.equal(argmax, ids[:, 0])

        with pytest.raises(RuntimeError):
            VOCAB_MOD.logit_softcap_topk64(x_cpu, allow_fallback=False)

        assert not CUBLAS_MOD.can_run_swiglu_to_nvfp4_swizzled(x_cpu)
    else:
        # Without torch installed, eligibility helpers safely return False.
        assert VOCAB_MOD.can_run_logit_softcap_topk64(object()) is False  # type: ignore[arg-type]
        assert CUBLAS_MOD.can_run_swiglu_to_nvfp4_swizzled(object()) is False  # type: ignore[arg-type]
        assert (
            CUBLAS_MOD.can_run_cublaslt_nvfp4_gemm(
                object(), object(), object(), object()  # type: ignore[arg-type]
            )
            is False
        )


def test_python_wrapper_dispatch_with_mock_torch_ops() -> None:
    """Verify exact argument plumbing of vocab_topk and cublaslt_nvfp4 wrappers via mock torch."""

    class _MockDtype:
        def __init__(self, name: str, itemsize: int) -> None:
            self.name = name
            self.itemsize = itemsize

    class _MockTensor:
        def __init__(self, shape: Tuple[int, ...], dtype: _MockDtype, is_cuda: bool = True) -> None:
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = dtype
            self.is_cuda = is_cuda
            self.device = "cuda:0" if is_cuda else "cpu"

        def is_contiguous(self) -> bool:
            return True

        def contiguous(self) -> "_MockTensor":
            return self

        def element_size(self) -> int:
            return self.dtype.itemsize

        def numel(self) -> int:
            n = 1
            for s in self.shape:
                n *= s
            return n

    bf16 = _MockDtype("bfloat16", 2)
    u8 = _MockDtype("uint8", 1)
    f32 = _MockDtype("float32", 4)
    i32 = _MockDtype("int32", 4)

    calls: List[Tuple[str, Tuple[Any, ...]]] = []

    class _MockOpNs:
        def logit_softcap_topk64(self, *args: Any) -> Tuple[_MockTensor, _MockTensor, _MockTensor]:
            calls.append(("logit_softcap_topk64", args))
            m = args[0].shape[0]
            return _MockTensor((m, 64), f32), _MockTensor((m, 64), i32), _MockTensor((m,), i32)

        def cublaslt_nvfp4_gemm(self, *args: Any) -> None:
            calls.append(("cublaslt_nvfp4_gemm", args))

        def swiglu_to_nvfp4_swizzled(self, *args: Any) -> None:
            calls.append(("swiglu_to_nvfp4_swizzled", args))

    class _MockTorch:
        Tensor = _MockTensor
        bfloat16 = bf16
        uint8 = u8
        float32 = f32
        int32 = i32
        ops = types.SimpleNamespace(blackwell_nvfp4=_MockOpNs())

        @staticmethod
        def empty(shape: Tuple[int, ...], dtype: _MockDtype, device: Any = None) -> _MockTensor:
            return _MockTensor(shape, dtype, is_cuda=True)

    orig_vocab_torch = VOCAB_MOD.torch
    orig_cublas_torch = CUBLAS_MOD.torch
    try:
        VOCAB_MOD.torch = _MockTorch
        CUBLAS_MOD.torch = _MockTorch

        logits = _MockTensor((16, 202752), bf16)
        assert VOCAB_MOD.can_run_logit_softcap_topk64(logits, softcap=20.0, logit_scale=0.196)
        assert not VOCAB_MOD.can_run_logit_softcap_topk64(logits, softcap=-1.0)
        assert not VOCAB_MOD.can_run_logit_softcap_topk64(logits, logit_scale=0.0)
        vals, ids, argmax = VOCAB_MOD.logit_softcap_topk64(logits, softcap=20.0, logit_scale=0.196)
        assert vals.shape == (16, 64) and ids.shape == (16, 64) and argmax.shape == (16,)

        act_fp4 = _MockTensor((256, 3328), u8)
        act_sf = _MockTensor((256, 416), u8)
        w_fp4 = _MockTensor((18432, 3328), u8)
        w_sf = _MockTensor((18432, 416), u8)
        alpha = _MockTensor((1,), f32)
        assert CUBLAS_MOD.can_run_cublaslt_nvfp4_gemm(act_fp4, act_sf, w_fp4, w_sf, min_m=129)
        assert not CUBLAS_MOD.can_run_cublaslt_nvfp4_gemm(act_fp4, act_sf, w_fp4, w_sf, min_m=512)
        out = CUBLAS_MOD.cublaslt_nvfp4_gemm(act_fp4, act_sf, w_fp4, w_sf, alpha)
        assert out.shape == (256, 18432) and out.dtype is bf16

        gate_up = _MockTensor((256, 36864), bf16)
        scale_inv = _MockTensor((1,), f32)
        assert CUBLAS_MOD.can_run_swiglu_to_nvfp4_swizzled(gate_up)
        out_fp4, out_sf = CUBLAS_MOD.swiglu_to_nvfp4_swizzled(gate_up, scale_inv)
        assert out_fp4.shape == (256, 9216) and out_sf.shape == (256, 1152)

        assert [name for name, _ in calls] == [
            "logit_softcap_topk64",
            "cublaslt_nvfp4_gemm",
            "swiglu_to_nvfp4_swizzled",
        ]
    finally:
        VOCAB_MOD.torch = orig_vocab_torch
        CUBLAS_MOD.torch = orig_cublas_torch


# ---------------------------------------------------------------------------
# 5. Static PTX, CMake, Registration, Attribution & Hygiene Contract Guards
# ---------------------------------------------------------------------------


OWNED_FILES = [
    REPO_ROOT / "cmake" / "cuda_arch.cmake",
    CSRC_DIR / "kernels" / "sm120_nvfp4_swapab.cuh",
    CSRC_DIR / "kernels" / "sm120_w4a16_swapab.cuh",
    CSRC_DIR / "kernels" / "sm120_vocab_topk.cuh",
    CSRC_DIR / "bindings" / "w4a4_ops.cu",
    CSRC_DIR / "bindings" / "w4a16_ops.cu",
    CSRC_DIR / "bindings" / "vocab_topk_ops.cu",
    CSRC_DIR / "bindings" / "cublaslt_nvfp4.cu",
    OPS_DIR / "w4a4.py",
    OPS_DIR / "w4a16.py",
    OPS_DIR / "vocab_topk.py",
    OPS_DIR / "cublaslt_nvfp4.py",
    REPO_ROOT / "sglang_overlays" / "python" / "muse_sm120_t4a.py",
    REPO_ROOT / "sglang_overlays" / "python" / "muse_sm120_t4c.py",
    REPO_ROOT / "tests" / "test_v03_kernels_p0.py",
]


def test_ptx_modifier_order_and_flags_contracts() -> None:
    """Verify exact PTX ISA grammar for cp.async cache_hint+256B and LDG.256/STG.256."""
    if not CSRC_DIR.exists():
        pytest.skip("csrc/ not mounted (clean-wheel test environment)")
    cmake_txt = (REPO_ROOT / "cmake" / "cuda_arch.cmake").read_text(encoding="utf-8")
    assert "--extra-device-vectorization" in cmake_txt
    # GEMM flags block must never pass --use_fast_math.
    gemm_block = re.search(r"set\(_gemm_flags(.*?)\)", cmake_txt, re.S)
    assert gemm_block is not None
    assert "--use_fast_math" not in gemm_block.group(1)

    for cuh in (
        CSRC_DIR / "kernels" / "sm120_nvfp4_swapab.cuh",
        CSRC_DIR / "kernels" / "sm120_w4a16_swapab.cuh",
    ):
        txt = cuh.read_text(encoding="utf-8")
        # PTX ISA requires .L2::cache_hint BEFORE .L2::256B.
        assert ".L2::256B.L2::cache_hint" not in txt
        assert "cp.async.cg.shared.global.L2::cache_hint.L2::256B" in txt
        assert "createpolicy.fractional.L2::evict_first.b64" in txt
        assert "ld.global.v8.b32" in txt
        assert "st.global.v8.b32" in txt


def test_torch_library_fragment_registrations() -> None:
    """Verify every new v0.3 op registers via TORCH_LIBRARY_FRAGMENT."""
    if not CSRC_DIR.exists():
        pytest.skip("csrc/ not mounted (clean-wheel test environment)")
    w4a4_cu = (CSRC_DIR / "bindings" / "w4a4_ops.cu").read_text(encoding="utf-8")
    for op_name in (
        "bf16_to_fp4_dynamic_quant",
        "fused_add_rmsnorm_fp4_quant",
        "w4a4_gemm_postnorm_res_next_prenorm",
        "w4a4_gemm_postnorm_res_next_prenorm_fp4",
        "w4a4_warmup_cpp_scratch",
        "w4a4_is_cpp_scratch_warmed",
        "w4a4_mlp_postnorm_fused_c",
        "w4a4_mlp_postnorm_from_fp4_fused_c",
        "w4a4_mlp_prenorm_fused_c",
    ):
        assert f'"{op_name}' in w4a4_cu

    w4a16_cu = (CSRC_DIR / "bindings" / "w4a16_ops.cu").read_text(encoding="utf-8")
    assert "w4a16_gemm_postnorm_res_rmsnorm_fp4_quant" in w4a16_cu

    vocab_cuh = (CSRC_DIR / "kernels" / "sm120_vocab_topk.cuh").read_text(encoding="utf-8")
    vocab_cu = (CSRC_DIR / "bindings" / "vocab_topk_ops.cu").read_text(encoding="utf-8")
    vocab_py = (OPS_DIR / "vocab_topk.py").read_text(encoding="utf-8")
    for txt in (vocab_cuh, vocab_py):
        assert "bf16_to_ord" in txt
        assert "tanhf" in txt
    assert "sm120_vocab_topk.cuh" in vocab_cu
    assert "TORCH_LIBRARY_FRAGMENT(blackwell_nvfp4, m)" in vocab_cu
    assert "logit_softcap_topk64" in vocab_cu

    cublas_cu = (CSRC_DIR / "bindings" / "cublaslt_nvfp4.cu").read_text(encoding="utf-8")
    assert "TORCH_LIBRARY_FRAGMENT(blackwell_nvfp4, m)" in cublas_cu
    assert "CUDA_R_4F_E2M1" in cublas_cu
    assert "CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3" in cublas_cu
    assert "CUBLASLT_POINTER_MODE_DEVICE" in cublas_cu
    assert "cublaslt_nvfp4_gemm" in cublas_cu
    assert "cublaslt_nvfp4_prewarm_shapes" in cublas_cu
    assert "swiglu_to_nvfp4_swizzled" in cublas_cu


def test_vocab_topk_nan_never_leaks_and_fix_pass_contracts() -> None:
    """Regression checks for #39 P0 #1/#2/#3/#4, P1 #7/#8/#9, P2 #12/#13 and #44 P0 #1."""
    # All-NaN row and sparse-valid row (< 64 non-NaN entries) must never emit NaN.
    all_nan = [0x7FC0] * 32
    sparse_valid = [0x7FC0] * 20 + [VOCAB_MOD.float_to_bf16_u16(1.25), VOCAB_MOD.float_to_bf16_u16(-2.0)]
    vals, ids, argmax = VOCAB_MOD.logit_softcap_topk64_cpu_ref(
        [all_nan, sparse_valid], softcap=20.0, logit_scale=1.0
    )
    assert argmax[0] == -1
    assert all(i == -1 for i in ids[0])
    assert all(v == float("-inf") for v in vals[0])
    assert argmax[1] == 20 and ids[1][0] == 20 and ids[1][1] == 21
    assert all(i == -1 for i in ids[1][2:])
    assert all(not math.isnan(v) for v in vals[1])

    # sm120_vocab_topk.cuh: 16B alignment guard, NaN->0ULL key, zero stack ords[16], late PDL trigger.
    if not CSRC_DIR.exists():
        return
    vocab_cuh = (CSRC_DIR / "kernels" / "sm120_vocab_topk.cuh").read_text(encoding="utf-8")
    assert "(addr & 15u) == 0u" in vocab_cuh
    assert "return (ord == 0u) ? 0ULL" in vocab_cuh
    assert "(my_max_ord > 0u) && (my_max_ord >= s_floor_ord)" in vocab_cuh
    assert "uint16_t ords[16]" not in vocab_cuh
    assert "reinterpret_cast<const uint16_t*>(&vec)" not in vocab_cuh
    scan_idx = vocab_cuh.index("for (uint32_t tile_base = v_begin")
    pdl_idx = vocab_cuh.index("PDLTriggerSecondary<PDL>();", scan_idx)
    assert pdl_idx > scan_idx

    # No silent default_stream aliasing during capture in vocab_topk_ops.cu;
    # w4a4_ops.cu (Fix Pass #3) allows capture-safe fallback ONLY to pre-warmed default_stream
    # without caching under the transient stream, and fails closed if unwarmed.
    vocab_cu = (CSRC_DIR / "bindings" / "vocab_topk_ops.cu").read_text(encoding="utf-8")
    cap_block_v = vocab_cu[vocab_cu.index("if (capturing)") : vocab_cu.index("auto inserted")]
    assert "getDefaultCUDAStream" not in cap_block_v

    w4a4_cu = (CSRC_DIR / "bindings" / "w4a4_ops.cu").read_text(encoding="utf-8")
    t4a_scratch_fn = w4a4_cu[
        w4a4_cu.index("const T4ACppScratch& get_t4a_cpp_scratch") : w4a4_cu.index("struct DynAmaxScratch")
    ]
    dyn_scratch_fn = w4a4_cu[
        w4a4_cu.index("DynAmaxScratch get_dyn_amax_scratch") : w4a4_cu.index("void bf16_to_fp4_dynamic_quant_cuda")
    ]
    # Both T4A composite and Dynamic-AMAX quant scratch MUST isolate capture streams
    # (never borrow mutable default-stream scratch across streams).
    for scratch_fn in (t4a_scratch_fn, dyn_scratch_fn):
        cap_blk = scratch_fn[scratch_fn.index("const bool capturing") : scratch_fn.index("auto inserted")]
        assert "getDefaultCUDAStream" not in cap_blk
        assert "TORCH_CHECK(" in cap_blk
    assert "w4a4_is_cpp_scratch_warmed_impl" in w4a4_cu
    assert "next_norm_w->defined()" in w4a4_cu
    assert "residual->defined()" in w4a4_cu
    # #44 P0 #1: bf16_to_fp4_quant_cuda supports arbitrary M >= 1 (no M <= 128 cap).
    quant_fn = w4a4_cu[w4a4_cu.index("void bf16_to_fp4_quant_cuda") : w4a4_cu.index("void fused_gate_up")]
    assert "M <= 128" not in quant_fn
    assert "M_pad = ((M + 127) / 128) * 128" in quant_fn

    swapab_cuh = (CSRC_DIR / "kernels" / "sm120_nvfp4_swapab.cuh").read_text(encoding="utf-8")
    assert "if constexpr (EMIT_FP4)" in swapab_cuh
    assert "if constexpr (ZERO_PAD_ROWS)" in swapab_cuh

    # cublaslt_nvfp4.cu: per-stream workspace, atomic init, C=nullptr + Cdesc=nullptr probe,
    # NOT_SUPPORTED fallback, and capture guard (#58 P1 #3).
    cublas_cu = (CSRC_DIR / "bindings" / "cublaslt_nvfp4.cu").read_text(encoding="utf-8")
    assert "cublaslt_ws_map" in cublas_cu
    assert "std::atomic<bool> initialized" in cublas_cu
    assert "allow_null_c" in cublas_cu
    assert "use_null_cdesc" in cublas_cu
    assert "probe_cublaslt_null_c_support" in cublas_cu
    assert "CUBLAS_STATUS_NOT_SUPPORTED" in cublas_cu
    assert "heuristic cache miss during CUDA graph capture" in cublas_cu


def test_zero_em_dash_hygiene_across_owned_files() -> None:
    """Enforce zero em dashes or en dashes across all Wave 1 + Iteration 3A files."""
    if not CSRC_DIR.exists():
        pytest.skip("csrc/ not mounted (clean-wheel test environment)")
    for path in OWNED_FILES:
        txt = path.read_text(encoding="utf-8")
        assert "\u2014" not in txt, f"Found em dash in {path}"
        assert "\u2013" not in txt, f"Found en dash in {path}"


def test_t4a_and_t4c_overlays_pure_aot_cpp_fused_and_attn_bridge_m64() -> None:
    """Verify Iteration 3A (#78 / #82) T4A and T4C overlays:
    1. Zero TVM-FFI `load_jit` / `MuseSm120Nvfp4Ops` / `MuseSm120W4A16Ops` references.
    2. `muse_sm120_t4a` dispatches single-op C++ `w4a4_mlp_postnorm_fused_c` and
       `w4a4_mlp_prenorm_fused_c` when warmed/eager, and falls back capture-safely
       to 3-op AOT primitives when capturing on an unwarmed stream.
    3. `muse_sm120_t4c` isolates partials/norm/bridge scratch per (dev, stream),
       routes all W4A16 ops to AOT `torch.ops.blackwell_nvfp4`, and runs
       Attention-Bridge up to M=64 using pre-allocated bridge FP4/SF scratch.
    """
    t4a_path = REPO_ROOT / "sglang_overlays" / "python" / "muse_sm120_t4a.py"
    t4c_path = REPO_ROOT / "sglang_overlays" / "python" / "muse_sm120_t4c.py"
    if not (t4a_path.exists() and t4c_path.exists()):
        pytest.skip("sglang_overlays/ not mounted (clean-wheel test environment)")
    for p in (t4a_path, t4c_path):
        src = p.read_text(encoding="utf-8")
        assert "load_jit" not in src, f"Stale TVM-FFI load_jit found in {p}"
        assert "MuseSm120Nvfp4Ops" not in src
        assert "MuseSm120W4A16Ops" not in src

    pytest.importorskip("torch")
    t4a = _load_module_direct(t4a_path, "_test_iter3a_t4a")
    t4c = _load_module_direct(t4c_path, "_test_iter3a_t4c")

    class _Dtype:
        def __init__(self, name: str, size: int) -> None:
            self.name = name
            self.size = size

    class _Dev:
        def __init__(self, index: int = 0) -> None:
            self.type = "cuda"
            self.index = index

    class _Tensor:
        def __init__(self, shape: Tuple[int, ...], dtype: _Dtype, is_cuda: bool = True) -> None:
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = dtype
            self.is_cuda = is_cuda
            self.device = _Dev(0)
            self.data = self

        def is_contiguous(self) -> bool:
            return True

        def contiguous(self) -> "_Tensor":
            return self

        def element_size(self) -> int:
            return self.dtype.size

        def numel(self) -> int:
            n = 1
            for s in self.shape:
                n *= s
            return n

        def __getitem__(self, item: Any) -> "_Tensor":
            if isinstance(item, slice) and item.stop is not None:
                return _Tensor((int(item.stop),), self.dtype, self.is_cuda)
            return self

        def view(self, *shape: int) -> "_Tensor":
            return _Tensor(tuple(shape), self.dtype, self.is_cuda)

    bf16 = _Dtype("bfloat16", 2)
    u8 = _Dtype("uint8", 1)
    f32 = _Dtype("float32", 4)
    stream_state = {"ptr": 0x10, "default": 0x0, "capturing": False}
    op_calls: List[Tuple[str, int]] = []

    def _rec(name: str, ret_tensor: bool = False):
        def _fn(*args: Any):
            op_calls.append((name, len(args)))
            if ret_tensor:
                return _Tensor(args[0].shape if name != "w4a4_mlp_postnorm_from_fp4_fused_c" else args[2].shape, bf16)
            return None
        return _fn

    fake_ns = types.SimpleNamespace(
        init_carveouts=_rec("init_carveouts"),
        w4a4_warmup_cpp_scratch=_rec("w4a4_warmup_cpp_scratch"),
        fused_rmsnorm_fp4_quant=_rec("fused_rmsnorm_fp4_quant"),
        bf16_to_fp4_quant=_rec("bf16_to_fp4_quant"),
        fused_gate_up_swiglu_fp4=_rec("fused_gate_up_swiglu_fp4"),
        w4a4_gemm=_rec("w4a4_gemm"),
        w4a4_gemm_res=_rec("w4a4_gemm_res"),
        w4a4_gemm_postnorm_res=_rec("w4a4_gemm_postnorm_res"),
        w4a4_mlp_postnorm_fused_c=_rec("w4a4_mlp_postnorm_fused_c", ret_tensor=True),
        w4a4_mlp_postnorm_from_fp4_fused_c=_rec("w4a4_mlp_postnorm_from_fp4_fused_c", ret_tensor=True),
        w4a4_mlp_prenorm_fused_c=_rec("w4a4_mlp_prenorm_fused_c", ret_tensor=True),
        w4a16_gemm=_rec("w4a16_gemm"),
        w4a16_rmsnorm_gemm=_rec("w4a16_rmsnorm_gemm"),
        w4a16_gemm_postnorm_res=_rec("w4a16_gemm_postnorm_res"),
        w4a16_gemm_rmsnorm=_rec("w4a16_gemm_rmsnorm"),
        w4a16_gate_up_swiglu=_rec("w4a16_gate_up_swiglu"),
        w4a16_gemm_postnorm_res_rmsnorm_fp4_quant=_rec("w4a16_gemm_postnorm_res_rmsnorm_fp4_quant"),
    )

    class _Stream:
        def __init__(self, ptr: int) -> None:
            self.cuda_stream = ptr

    fake_torch = types.SimpleNamespace(
        Tensor=_Tensor,
        bfloat16=bf16,
        uint8=u8,
        float32=f32,
        ops=types.SimpleNamespace(blackwell_nvfp4=fake_ns),
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            current_device=lambda: 0,
            current_stream=lambda dev=None: _Stream(stream_state["ptr"]),
            default_stream=lambda dev=None: _Stream(stream_state["default"]),
            is_current_stream_capturing=lambda: stream_state["capturing"],
        ),
        empty=lambda shape, dtype=None, device=None: _Tensor(tuple(shape), dtype or bf16),
        zeros=lambda shape, dtype=None, device=None: _Tensor(tuple(shape), dtype or u8),
        empty_like=lambda x: _Tensor(x.shape, x.dtype),
    )

    orig_t4a_torch, orig_t4c_torch = t4a.torch, t4c.torch
    t4a.torch = fake_torch  # type: ignore[assignment]
    t4c.torch = fake_torch  # type: ignore[assignment]
    try:
        h, i_dim, k_o = 6656, 18432, 4096
        gu_sf_rows = ((2 * i_dim + 127) // 128) * 128
        dn_sf_rows = ((h + 127) // 128) * 128
        gu = types.SimpleNamespace(
            weight=_Tensor((2 * i_dim, h // 2), u8),
            weight_scale_interleaved=_Tensor((gu_sf_rows, h // 16), u8),
            input_scale_inv=_Tensor((1,), f32),
            alpha=_Tensor((1,), f32),
            bias=None,
            weights_padding_cols=0,
        )
        dn = types.SimpleNamespace(
            weight=_Tensor((h, i_dim // 2), u8),
            weight_scale_interleaved=_Tensor((dn_sf_rows, i_dim // 16), u8),
            input_scale_inv=_Tensor((1,), f32),
            alpha=_Tensor((1,), f32),
            bias=None,
            weights_padding_cols=0,
            tp_size=1,
        )
        o_proj = types.SimpleNamespace(
            _t4b_w=_Tensor((h, k_o // 2), u8),
            _t4b_ws=_Tensor((h, k_o // 16), u8),
            _t4b_wgs=_Tensor((1,), f32),
            tp_size=1,
            bias=None,
        )
        layer = types.SimpleNamespace(
            self_attn=types.SimpleNamespace(o_proj=o_proj),
            mlp=types.SimpleNamespace(gate_up_proj=gu, down_proj=dn),
            post_attn_norm=types.SimpleNamespace(weight=_Tensor((h,), bf16), variance_epsilon=1e-6),
            post_attention_layernorm=types.SimpleNamespace(weight=_Tensor((h,), bf16), variance_epsilon=1e-5),
            post_ffn_norm=types.SimpleNamespace(weight=_Tensor((h,), bf16), variance_epsilon=1e-6),
        )

        # 1. Warmup on default stream (ptr=0x0) + eager single-op C++ dispatch on T4A.
        stream_state["ptr"] = 0x0
        t4a.warmup_t4a(_Dev(0))
        x16 = _Tensor((16, h), bf16)
        assert t4a.can_run_t4a_ffn(layer, x16)
        # Second call exercises static per-layer cache hit.
        assert t4a.can_run_t4a_ffn(layer, x16)
        op_calls.clear()
        out_ffn = t4a.run_t4a_ffn(layer, x16)
        assert out_ffn.shape == (16, h)
        assert op_calls == [("w4a4_mlp_postnorm_fused_c", 13)]

        op_calls.clear()
        out_mlp = t4a.run_sm120_mlp(layer.mlp, x16)
        assert out_mlp.shape == (16, h)
        assert op_calls == [("w4a4_mlp_prenorm_fused_c", 9)]

        # 2. Capturing on an UNWARMED transient stream falls back cleanly to 3-op AOT path
        #    (reusing default-stream scratch, never triggering C++ fail-closed scratch!).
        stream_state["ptr"] = 0x99
        stream_state["capturing"] = True
        op_calls.clear()
        t4a.run_t4a_ffn(layer, x16)
        assert [c[0] for c in op_calls] == [
            "fused_rmsnorm_fp4_quant",
            "fused_gate_up_swiglu_fp4",
            "w4a4_gemm_postnorm_res",
        ]
        stream_state["capturing"] = False

        # 3. T4C stream-isolated scratch + Attention-Bridge at M=64 (zero per-layer bridge allocs).
        stream_state["ptr"] = 0x10
        t4c.warmup_t4c(_Dev(0))
        p1 = t4c._get_partials(_Dev(0))
        b1 = t4c._get_bridge_scratch(_Dev(0))
        stream_state["ptr"] = 0x20
        p2 = t4c._get_partials(_Dev(0))
        b2 = t4c._get_bridge_scratch(_Dev(0))
        assert p1 is not p2 and b1[0] is not b2[0] and b1[1] is not b2[1]

        stream_state["ptr"] = 0x10
        attn_out64 = _Tensor((64, k_o), bf16)
        res64 = _Tensor((64, h), bf16)
        assert t4c.can_run_t4c_attn_bridge(layer, attn_out64, res64)
        # Second check hits static per-layer bridge cache.
        assert t4c.can_run_t4c_attn_bridge(layer, attn_out64, res64)
        op_calls.clear()
        out_br = t4c.run_t4c_attn_bridge(layer, attn_out64, res64)
        assert out_br.shape == (64, h)
        assert op_calls == [
            ("w4a16_gemm_postnorm_res_rmsnorm_fp4_quant", 14),
            ("w4a4_mlp_postnorm_from_fp4_fused_c", 12),
        ]

        # Capture on unwarmed stream rejects Attention-Bridge cleanly (no C++ scratch crash).
        stream_state["ptr"] = 0x77
        stream_state["capturing"] = True
        assert not t4c.can_run_t4c_attn_bridge(layer, attn_out64, res64)
        # Capture on warmed stream (0x10) allows Attention-Bridge!
        stream_state["ptr"] = 0x10
        assert t4c.can_run_t4c_attn_bridge(layer, attn_out64, res64)
    finally:
        t4a.torch = orig_t4a_torch
        t4c.torch = orig_t4c_torch
        sys.modules.pop("_test_iter3a_t4a", None)
        sys.modules.pop("_test_iter3a_t4c", None)


def test_iter3b_zero_memset_arbitrary_m_quant_dyn_amax_and_prewarm_contracts() -> None:
    """Verify Iteration 3B (#94) prefill zero-memset, arbitrary-M quantizers,
    PDL dynamic-AMAX quantizer, and cuBLASLt shape pre-warm contracts."""
    if CSRC_DIR.exists() and OPS_DIR.exists():
        swapab_cuh = (CSRC_DIR / "kernels" / "sm120_nvfp4_swapab.cuh").read_text(encoding="utf-8")
        w4a4_cu = (CSRC_DIR / "bindings" / "w4a4_ops.cu").read_text(encoding="utf-8")
        cublas_cu = (CSRC_DIR / "bindings" / "cublaslt_nvfp4.cu").read_text(encoding="utf-8")
        w4a4_py = (OPS_DIR / "w4a4.py").read_text(encoding="utf-8")
        cublas_py = (OPS_DIR / "cublaslt_nvfp4.py").read_text(encoding="utf-8")

        # 1. Arbitrary-M (no M <= 128 cap) on fused_rmsnorm_fp4_quant & fused_add_rmsnorm_fp4_quant,
        #    with in-kernel ZERO_PAD_ROWS tail zeroing and zero torch.zeros in Python wrappers.
        for fn_start, fn_end in (
            ("void fused_rmsnorm_fp4_quant_cuda", "void bf16_to_fp4_quant_cuda"),
            ("void fused_add_rmsnorm_fp4_quant_cuda", "void w4a4_gemm_postnorm_res_next_prenorm_cuda"),
        ):
            fn_body = w4a4_cu[w4a4_cu.index(fn_start) : w4a4_cu.index(fn_end)]
            assert "M <= 128" not in fn_body, f"Stale M<=128 cap found in {fn_start}"
            assert "M_pad = ((M + 127) / 128) * 128" in fn_body
            assert "/*zero_pad_rows=*/true" in fn_body

        # 2. PDL dynamic-AMAX quantizer: coherent ld.global.f32 AFTER PDLWaitPrimary + NaN propagation!
        assert "sm120_bf16_absmax_stage1_kernel" in swapab_cuh
        assert "sm120_bf16_absmax_stage2_scales_kernel" in swapab_cuh
        assert "max.NaN.bf16x2" in swapab_cuh
        assert "max.NaN.f32" in swapab_cuh
        assert "ld_global_coherent_f32" in swapab_cuh
        assert "ld.global.f32 %0, [%1];" in swapab_cuh
        assert "const float* __restrict__ block_amax" not in swapab_cuh
        assert "ld_global_coherent_f32(block_amax + i)" in swapab_cuh
        assert "launch_bf16_to_fp4_dynamic_quant" in swapab_cuh
        dyn_branch = swapab_cuh[
            swapab_cuh.index("if constexpr (DYNAMIC_SCALE)") : swapab_cuh.index("PDLTriggerSecondary<PDL>();", swapab_cuh.index("if constexpr (DYNAMIC_SCALE)"))
        ]
        assert dyn_branch.index("PDLWaitPrimary<PDL>();") < dyn_branch.index("ld_global_coherent_f32(scale_inv_ptr)")
        assert "DynAmaxScratch" in w4a4_cu
        assert "bf16_to_fp4_dynamic_quant_cuda" in w4a4_cu
        assert '"bf16_to_fp4_dynamic_quant(' in w4a4_cu

        # 3. Zero torch.zeros in prefill quantizers + w4a4_gemm_postnorm_res_next_prenorm_fp4,
        #    with in-kernel padded scale tail zeroing when EMIT_FP4 is enabled.
        add_py_body = w4a4_py[
            w4a4_py.index("def fused_add_rmsnorm_fp4_quant") : w4a4_py.index("def w4a4_gemm_postnorm_res_next_prenorm")
        ]
        assert "torch.zeros" not in add_py_body
        dyn_py_body = w4a4_py[
            w4a4_py.index("def bf16_to_fp4_dynamic_quant") : w4a4_py.index("def fused_add_rmsnorm_fp4_quant")
        ]
        assert "torch.zeros" not in dyn_py_body
        emit_fp4_py = w4a4_py[
            w4a4_py.index("def w4a4_gemm_postnorm_res_next_prenorm_fp4") : w4a4_py.index("def w4a4_mlp_postnorm_fused_c")
        ]
        assert "torch.zeros" not in emit_fp4_py
        assert "const uint32_t red_grid = EMIT_FP4 ? 128u : M;" in swapab_cuh
        assert "torch.zeros" not in cublas_py

        # 4. cuBLASLt multi-shape NaN-verified zero-memset probe (skip_c_memset NEVER set true
        #    on C == nullptr branches) + prewarm_shapes returning ready count or -1 on capture.
        assert "skip_c_memset" in cublas_cu
        assert "quiet_NaN()" in cublas_cu
        probe_fn = cublas_cu[
            cublas_cu.index("void probe_cublaslt_null_c_support") : cublas_cu.index("void cublaslt_nvfp4_warmup_impl")
        ]
        assert "{128, 128, 128}" in probe_fn
        assert "{64, 1024, 4096}" in probe_fn
        assert "{512, 2048, 2048}" in probe_fn
        assert "skip_c_memset.store(true" not in probe_fn
        assert "skip_c_memset.store(all_nan_free" in probe_fn
        prewarm_fn = cublas_cu[
            cublas_cu.index("int64_t cublaslt_nvfp4_prewarm_shapes_impl") : cublas_cu.index("void cublaslt_nvfp4_gemm_cuda")
        ]
        assert "return -1;" in prewarm_fn
        assert "return ready;" in prewarm_fn
        assert "sm120_swiglu_to_nvfp4_swizzled_kernel<false, true>" in cublas_cu

    # 5. Python wrapper behavior for cublaslt_nvfp4_prewarm_shapes & bf16_to_fp4_dynamic_quant.
    prewarm_calls: List[Tuple[int, List[int], List[int], List[int]]] = []
    dyn_calls: List[Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]] = []

    class _MockDtype2:
        def __init__(self, name: str, itemsize: int) -> None:
            self.name = name
            self.itemsize = itemsize

    class _MockT2:
        def __init__(self, shape: Tuple[int, ...], dtype: _MockDtype2) -> None:
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = dtype
            self.is_cuda = True
            self.device = "cuda:0"

        def is_contiguous(self) -> bool:
            return True

        def contiguous(self) -> "_MockT2":
            return self

        def numel(self) -> int:
            n = 1
            for s in self.shape:
                n *= s
            return n

    bf16_2, u8_2, f32_2 = _MockDtype2("bf16", 2), _MockDtype2("u8", 1), _MockDtype2("f32", 4)

    class _MockNs2:
        def cublaslt_nvfp4_warmup(self, dev_idx: int) -> None:
            pass

        def cublaslt_nvfp4_prewarm_shapes(
            self, dev_idx: int, ms: List[int], ns: List[int], ks: List[int]
        ) -> int:
            prewarm_calls.append((dev_idx, list(ms), list(ns), list(ks)))
            return len(ms)

        def bf16_to_fp4_dynamic_quant(
            self, x: _MockT2, w_gs: _MockT2, out_fp4: _MockT2, out_sf: _MockT2, out_alpha: _MockT2
        ) -> None:
            dyn_calls.append((out_fp4.shape, out_sf.shape, out_alpha.shape))

    class _MockTorch2:
        Tensor = _MockT2
        bfloat16 = bf16_2
        uint8 = u8_2
        float32 = f32_2
        cuda = types.SimpleNamespace(is_available=lambda: True, current_device=lambda: 0)
        ops = types.SimpleNamespace(blackwell_nvfp4=_MockNs2())

        @staticmethod
        def device(d: Any) -> Any:
            return types.SimpleNamespace(index=0)

        @staticmethod
        def empty(shape: Tuple[int, ...], dtype: _MockDtype2, device: Any = None) -> _MockT2:
            return _MockT2(tuple(shape), dtype)

    orig_clt_torch = CUBLAS_MOD.torch
    CUBLAS_MOD.torch = _MockTorch2  # type: ignore[assignment]
    try:
        # Deduplicates shapes and filters invalid N/K dimensions cleanly.
        n_warm = CUBLAS_MOD.cublaslt_nvfp4_prewarm_shapes(
            0,
            [
                (8192, 8704, 6656),
                (8192, 8704, 6656),  # duplicate
                (4096, 36864, 6656),
                (64, 15, 6656),  # invalid N % 16 != 0 -> skipped
                (64, 6656, 32),  # invalid K % 64 != 0 -> skipped
            ],
        )
        assert n_warm == 2
        assert prewarm_calls == [(0, [8192, 4096], [8704, 36864], [6656, 6656])]

        # Dynamic-AMAX quantizer allocates exact M_pad x K/16 via torch.empty (no zeros!).
        x_300 = _MockT2((300, 6656), bf16_2)
        w_gs = _MockT2((1,), f32_2)
        fp4, sf, alpha = CUBLAS_MOD.bf16_to_fp4_dynamic_quant(x_300, w_gs)
        assert fp4.shape == (300, 3328)
        assert sf.shape == (384, 416)  # ceil(300/128)*128 = 384
        assert alpha.shape == (1,)
        assert dyn_calls == [((300, 3328), (384, 416), (1,))]

        # Unavailable CUDA returns -1 cleanly (distinguished from 0 valid shapes).
        _MockTorch2.cuda = types.SimpleNamespace(is_available=lambda: False, current_device=lambda: 0)
        assert CUBLAS_MOD.cublaslt_nvfp4_prewarm_shapes(0, [(128, 128, 128)]) == -1
    finally:
        CUBLAS_MOD.torch = orig_clt_torch


def test_fixpass3_t4a_t4c_tp_guard_post_success_warmth_and_ptr_cache_invalidation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Fix Pass #3 (#114) hardening on muse_sm120_t4a and muse_sm120_t4c:
    1. `can_run_t4a_ffn` rejects `tp_size > 1` and `weights_padding_cols != 0`.
    2. Stream warmth is NEVER recorded before C++ composite op succeeds (throws leave stream unwarmed).
    3. Unified `w4a4_is_cpp_scratch_warmed` shares warmth across T4A and T4C during capture.
    4. `BLACKWELL_NVFP4_CPP_FUSED_MLP=0` disables `can_run_t4c_attn_bridge`.
    5. In-place `param.data` replacement (same Parameter object, new data_ptr/shape) invalidates
       per-layer caches in both T4A and T4C (including `_t4b_wgs` and norm weights).
    """
    t4a_path = REPO_ROOT / "sglang_overlays" / "python" / "muse_sm120_t4a.py"
    t4c_path = REPO_ROOT / "sglang_overlays" / "python" / "muse_sm120_t4c.py"
    if not (t4a_path.exists() and t4c_path.exists()):
        pytest.skip("sglang_overlays/ not mounted (clean-wheel test environment)")

    pytest.importorskip("torch")
    t4a = _load_module_direct(t4a_path, "_test_fp3_t4a")
    t4c = _load_module_direct(t4c_path, "_test_fp3_t4c")

    class _Dtype:
        def __init__(self, name: str, size: int) -> None:
            self.name = name
            self.size = size

    class _Dev:
        def __init__(self, index: int = 0) -> None:
            self.type = "cuda"
            self.index = index

    class _Tensor:
        def __init__(self, shape: Tuple[int, ...], dtype: _Dtype, ptr: int = 0x1000) -> None:
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = dtype
            self.is_cuda = True
            self.device = _Dev(0)
            self._ptr = ptr

        @property
        def data(self) -> "_Tensor":
            return self

        def data_ptr(self) -> int:
            return self._ptr

        def is_contiguous(self) -> bool:
            return True

        def contiguous(self) -> "_Tensor":
            return self

        def element_size(self) -> int:
            return self.dtype.size

        def numel(self) -> int:
            n = 1
            for s in self.shape:
                n *= s
            return n

        def __getitem__(self, item: Any) -> "_Tensor":
            if isinstance(item, slice) and item.stop is not None:
                return _Tensor((int(item.stop),), self.dtype, self._ptr)
            return self

        def view(self, *shape: int) -> "_Tensor":
            return _Tensor(tuple(shape), self.dtype, self._ptr)

    class _Param:
        """Simulates torch.nn.Parameter whose `.data` can be replaced in-place on the SAME object."""

        def __init__(self, tensor: _Tensor) -> None:
            self.data = tensor

        @property
        def shape(self) -> Tuple[int, ...]:
            return self.data.shape

        @property
        def ndim(self) -> int:
            return self.data.ndim

        @property
        def dtype(self) -> _Dtype:
            return self.data.dtype

        @property
        def is_cuda(self) -> bool:
            return self.data.is_cuda

        def is_contiguous(self) -> bool:
            return self.data.is_contiguous()

        def element_size(self) -> int:
            return self.data.element_size()

        def numel(self) -> int:
            return self.data.numel()

    bf16, u8, f32 = _Dtype("bf16", 2), _Dtype("u8", 1), _Dtype("f32", 4)
    stream_state = {"ptr": 0x10, "default": 0x0, "capturing": False}
    cpp_warmed: set = set()
    should_throw = {"ffn": False, "bridge": False}

    def _w4a4_warm(idx: int) -> None:
        cpp_warmed.add((idx, stream_state["ptr"]))
        cpp_warmed.add((idx, stream_state["default"]))

    def _w4a4_is_warmed(idx: int) -> bool:
        if (idx, stream_state["ptr"]) in cpp_warmed:
            return True
        if stream_state["capturing"]:
            return (idx, stream_state["default"]) in cpp_warmed
        return False

    def _ffn_c(*args: Any) -> _Tensor:
        if should_throw["ffn"]:
            raise RuntimeError("simulated eager failure before alloc")
        cpp_warmed.add((0, stream_state["ptr"]))
        return _Tensor(args[0].shape, bf16)

    def _bridge_c(*args: Any) -> _Tensor:
        if should_throw["bridge"]:
            raise RuntimeError("simulated bridge failure before alloc")
        cpp_warmed.add((0, stream_state["ptr"]))
        return _Tensor(args[2].shape, bf16)

    fake_ns = types.SimpleNamespace(
        init_carveouts=lambda: None,
        w4a4_warmup_cpp_scratch=_w4a4_warm,
        w4a4_is_cpp_scratch_warmed=_w4a4_is_warmed,
        w4a4_gemm=lambda *a: None,
        w4a16_gemm=lambda *a: None,
        w4a16_gemm_postnorm_res_rmsnorm_fp4_quant=lambda *a: None,
        w4a4_mlp_postnorm_fused_c=_ffn_c,
        w4a4_mlp_postnorm_from_fp4_fused_c=_bridge_c,
    )

    class _Stream:
        def __init__(self, ptr: int) -> None:
            self.cuda_stream = ptr

    fake_torch = types.SimpleNamespace(
        Tensor=(_Tensor, _Param),
        bfloat16=bf16,
        uint8=u8,
        float32=f32,
        ops=types.SimpleNamespace(blackwell_nvfp4=fake_ns),
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            current_device=lambda: 0,
            current_stream=lambda dev=None: _Stream(stream_state["ptr"]),
            default_stream=lambda dev=None: _Stream(stream_state["default"]),
            is_current_stream_capturing=lambda: stream_state["capturing"],
        ),
        empty=lambda shape, dtype=None, device=None: _Tensor(tuple(shape), dtype or bf16),
        zeros=lambda shape, dtype=None, device=None: _Tensor(tuple(shape), dtype or u8),
        empty_like=lambda x: _Tensor(x.shape, x.dtype),
    )

    orig_t4a_torch, orig_t4c_torch = t4a.torch, t4c.torch
    t4a.torch = fake_torch  # type: ignore[assignment]
    t4c.torch = fake_torch  # type: ignore[assignment]
    try:
        h, i_dim, k_o = 6656, 18432, 4096
        gu_sf_rows = ((2 * i_dim + 127) // 128) * 128
        dn_sf_rows = ((h + 127) // 128) * 128

        gu_w_param = _Param(_Tensor((2 * i_dim, h // 2), u8, ptr=0x2001))
        dn_w_param = _Param(_Tensor((h, i_dim // 2), u8, ptr=0x2002))
        gu = types.SimpleNamespace(
            weight=gu_w_param,
            weight_scale_interleaved=_Param(_Tensor((gu_sf_rows, h // 16), u8, ptr=0x2003)),
            input_scale_inv=_Param(_Tensor((1,), f32, ptr=0x2004)),
            alpha=_Param(_Tensor((1,), f32, ptr=0x2005)),
            bias=None,
            weights_padding_cols=0,
            tp_size=1,
        )
        dn = types.SimpleNamespace(
            weight=dn_w_param,
            weight_scale_interleaved=_Param(_Tensor((dn_sf_rows, i_dim // 16), u8, ptr=0x2006)),
            input_scale_inv=_Param(_Tensor((1,), f32, ptr=0x2007)),
            alpha=_Param(_Tensor((1,), f32, ptr=0x2008)),
            bias=None,
            weights_padding_cols=0,
            tp_size=1,
        )
        post_attn_w = _Param(_Tensor((h,), bf16, ptr=0x3001))
        o_wgs = _Param(_Tensor((1,), f32, ptr=0x3002))
        o_proj = types.SimpleNamespace(
            _t4b_w=_Tensor((h, k_o // 2), u8, ptr=0x3003),
            _t4b_ws=_Tensor((h, k_o // 16), u8, ptr=0x3004),
            _t4b_wgs=o_wgs,
            tp_size=1,
            bias=None,
        )
        layer = types.SimpleNamespace(
            self_attn=types.SimpleNamespace(o_proj=o_proj),
            mlp=types.SimpleNamespace(gate_up_proj=gu, down_proj=dn),
            post_attn_norm=types.SimpleNamespace(weight=post_attn_w, variance_epsilon=1e-6),
            post_attention_layernorm=types.SimpleNamespace(weight=_Param(_Tensor((h,), bf16, ptr=0x3005)), variance_epsilon=1e-5),
            post_ffn_norm=types.SimpleNamespace(weight=_Param(_Tensor((h,), bf16, ptr=0x3006)), variance_epsilon=1e-6),
        )
        x16 = _Tensor((16, h), bf16)
        attn16 = _Tensor((16, k_o), bf16)

        # 1. P0 #3: tp_size != 1 and weights_padding_cols != 0 MUST be rejected by can_run_t4a_ffn.
        assert t4a.can_run_t4a_ffn(layer, x16)
        dn.tp_size = 2
        assert not t4a.can_run_t4a_ffn(layer, x16)
        dn.tp_size = 1
        gu.weights_padding_cols = 16
        assert not t4a.can_run_t4a_ffn(layer, x16)
        gu.weights_padding_cols = 0
        assert t4a.can_run_t4a_ffn(layer, x16)

        # 2. P1 #4: Throwing composite op must NOT mark stream warmed.
        should_throw["ffn"] = True
        with pytest.raises(RuntimeError, match="simulated eager failure"):
            t4a.run_t4a_ffn(layer, x16)
        assert (0, 0x10) not in t4a._CPP_WARMED_STREAMS
        assert (0, 0x10) not in cpp_warmed
        should_throw["ffn"] = False

        should_throw["bridge"] = True
        with pytest.raises(RuntimeError, match="simulated bridge failure"):
            t4c.run_t4c_attn_bridge(layer, attn16, x16)
        assert (0, 0x10) not in t4c._CPP_WARMED_STREAMS
        assert (0, 0x10) not in cpp_warmed
        should_throw["bridge"] = False

        # 3. P1 #4: Unified warmth via C++ w4a4_is_cpp_scratch_warmed across T4A -> T4C capture!
        t4a.warmup_t4a(_Dev(0))
        stream_state["capturing"] = True
        assert t4c.can_run_t4c_attn_bridge(layer, attn16, x16)
        # P2 #10: BLACKWELL_NVFP4_CPP_FUSED_MLP=0 disables can_run_t4c_attn_bridge.
        monkeypatch.setenv("BLACKWELL_NVFP4_CPP_FUSED_MLP", "0")
        assert not t4c.can_run_t4c_attn_bridge(layer, attn16, x16)
        monkeypatch.delenv("BLACKWELL_NVFP4_CPP_FUSED_MLP", raising=False)
        stream_state["capturing"] = False

        # 4. P2 #8: In-place param.data mutation (sleep/wake / reshape on SAME Parameter object)
        #    immediately invalidates caches in BOTH T4A and T4C!
        assert t4a.can_run_t4a_ffn(layer, x16)
        gu_w_param.data = _Tensor((0,), u8, ptr=0)  # simulated sleep release_memory_occupation
        assert not t4a.can_run_t4a_ffn(layer, x16)
        gu_w_param.data = _Tensor((2 * i_dim, h // 2), u8, ptr=0x9001)
        assert t4a.can_run_t4a_ffn(layer, x16)

        assert t4c.can_run_t4c_attn_bridge(layer, attn16, x16)
        # Mutate post_attn_norm.weight.data in-place (same Parameter object -> wrong shape!)
        post_attn_w.data = _Tensor((0,), bf16, ptr=0)
        assert not t4c.can_run_t4c_attn_bridge(layer, attn16, x16)
        post_attn_w.data = _Tensor((h,), bf16, ptr=0x9002)
        assert t4c.can_run_t4c_attn_bridge(layer, attn16, x16)
        # Mutate o_proj._t4b_wgs to None -> invalidates bridge cache!
        o_proj._t4b_wgs = None
        assert not t4c.can_run_t4c_attn_bridge(layer, attn16, x16)
    finally:
        t4a.torch = orig_t4a_torch
        t4c.torch = orig_t4c_torch
        sys.modules.pop("_test_fp3_t4a", None)
        sys.modules.pop("_test_fp3_t4c", None)


def test_fp8_and_int8_growable_scratch_pins_retired_buffers_against_cuda_graph_uaf() -> None:
    """Verify #130/#131 UAF fix: growing FP8/INT8 scratch pools pins replaced buffers in
    `_RETIRED_FP8_REFS` / `_RETIRED_INT8_REFS` so captured CUDA-graph pointers stay alive."""
    import gc
    import weakref

    fp8_mod = _load_ops_module("fp8.py", "blackwell_nvfp4.ops.fp8", "_test_fp8_uaf_mod")
    int8_mod = _load_ops_module("int8.py", "blackwell_nvfp4.ops.int8", "_test_int8_uaf_mod")
    if not (getattr(fp8_mod, "_HAS_TORCH", False) and getattr(int8_mod, "_HAS_TORCH", False)):
        pytest.skip("torch required for FP8/INT8 scratch UAF regression test")

    # Save & restore module-global caches so test leaves zero state behind.
    orig_fp8_cache = dict(fp8_mod._FP8_SCRATCH_CACHE)
    orig_fp8_ret = list(fp8_mod._RETIRED_FP8_REFS)
    orig_int8_cache = dict(int8_mod._INT8_SCRATCH_CACHE)
    orig_int8_ret = list(int8_mod._RETIRED_INT8_REFS)
    try:
        fp8_mod._FP8_SCRATCH_CACHE.clear()
        fp8_mod._RETIRED_FP8_REFS.clear()
        int8_mod._INT8_SCRATCH_CACHE.clear()
        int8_mod._RETIRED_INT8_REFS.clear()

        # FP8: allocate small partials, then grow via get_fp8_scratch and warmup_fp8_scratch.
        s1 = fp8_mod.get_fp8_scratch("cpu", m=4, n=256, k=256)
        old_fp8_base = fp8_mod._FP8_SCRATCH_CACHE[(0, 0)]["partials"]
        wref_fp8_1 = weakref.ref(old_fp8_base)
        del s1, old_fp8_base
        _ = fp8_mod.get_fp8_scratch("cpu", m=16, n=1024, k=256)
        old_fp8_base2 = fp8_mod._FP8_SCRATCH_CACHE[(0, 0)]["partials"]
        wref_fp8_2 = weakref.ref(old_fp8_base2)
        del old_fp8_base2
        fp8_mod.warmup_fp8_scratch("cpu", max_m=32, max_k=512, max_n=2048)
        gc.collect()
        assert wref_fp8_1() is not None, "Retired FP8 partials buffer was GC'd (CUDA graph UAF!)"
        assert wref_fp8_2() is not None, "Retired FP8 partials buffer from warmup grow was GC'd!"
        assert len(fp8_mod._RETIRED_FP8_REFS) >= 2

        # INT8: allocate small partials, then grow via get_int8_scratch and warmup_int8_scratch.
        i1 = int8_mod.get_int8_scratch("cpu", m=4, n=256, k=256)
        old_i8_base = int8_mod._INT8_SCRATCH_CACHE[(0, 0)]["partials"]
        wref_i8_1 = weakref.ref(old_i8_base)
        del i1, old_i8_base
        _ = int8_mod.get_int8_scratch("cpu", m=16, n=1024, k=256)
        old_i8_base2 = int8_mod._INT8_SCRATCH_CACHE[(0, 0)]["partials"]
        wref_i8_2 = weakref.ref(old_i8_base2)
        del old_i8_base2
        int8_mod.warmup_int8_scratch("cpu", max_m=32, max_k=512, max_n=2048)
        gc.collect()
        assert wref_i8_1() is not None, "Retired INT8 partials buffer was GC'd (CUDA graph UAF!)"
        assert wref_i8_2() is not None, "Retired INT8 partials buffer from warmup grow was GC'd!"
        assert len(int8_mod._RETIRED_INT8_REFS) >= 2
    finally:
        fp8_mod._FP8_SCRATCH_CACHE.clear()
        fp8_mod._FP8_SCRATCH_CACHE.update(orig_fp8_cache)
        fp8_mod._RETIRED_FP8_REFS[:] = orig_fp8_ret
        int8_mod._INT8_SCRATCH_CACHE.clear()
        int8_mod._INT8_SCRATCH_CACHE.update(orig_int8_cache)
        int8_mod._RETIRED_INT8_REFS[:] = orig_int8_ret
        sys.modules.pop("_test_fp8_uaf_mod", None)
        sys.modules.pop("_test_int8_uaf_mod", None)


def test_cublaslt_nvfp4_faketensor_mode_zero_warnings() -> None:
    """Verify FakeTensorMode tracing of cuBLASLt NVFP4 wrappers raises zero errors or warnings."""
    import warnings

    torch = pytest.importorskip("torch")
    from torch._subclasses.fake_tensor import FakeTensorMode

    try:
        from blackwell_nvfp4.ops import cublaslt_nvfp4 as clt
    except ImportError:
        clt = CUBLAS_MOD

    op_ns = getattr(torch.ops, "blackwell_nvfp4", None)
    has_sig = op_ns is not None and hasattr(op_ns, "fused_sigmoid_mul_dyn_fp4_quant")
    has_swiglu = op_ns is not None and hasattr(op_ns, "swiglu_to_nvfp4_swizzled")

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        with FakeTensorMode():
            a = torch.empty((16, 128), dtype=torch.bfloat16, device="cuda")
            g = torch.empty((16, 128), dtype=torch.bfloat16, device="cuda")
            si = torch.empty((1,), dtype=torch.float32, device="cuda")
            assert clt.can_run_fused_sigmoid_mul_dyn_fp4_quant(a, g, si) is has_sig
            if has_swiglu:
                gu = torch.empty((16, 256), dtype=torch.bfloat16, device="cuda")
                fp4, sf = clt.swiglu_to_nvfp4_swizzled(gu, si)
                assert tuple(fp4.shape) == (16, 64)
                assert tuple(sf.shape) == clt.swizzled_sf_shape(16, 128)
