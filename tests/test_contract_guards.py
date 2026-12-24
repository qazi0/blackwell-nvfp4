"""CPU-only contract and safety guard tests for blackwell-nvfp4 Phase 7 fixes.

Covers:
  1. P0 #8: 128-row padded NVFP4 swizzled scale buffer capacity checks in
     `sglang_overlays/python/muse_sm120_t4a.py` and `csrc/sm120_nvfp4_swapab.cuh`.
  2. P1: Zero-host-sync, CUDA-graph-safe attention bounds guards in
     `csrc/bindings/nvfp4_attn_ops.cu` and `csrc/kernels/sm120_nvfp4_nope_attn.cuh`.
  3. P1: Per-(device, stream) GPU workspace isolation and CUDA-graph capture fallback
     in `python/blackwell_nvfp4/workspace.py`, `python/blackwell_nvfp4/ops/nvfp4_attn.py`,
     and `sglang_overlays/python/muse_sm120_t4a.py`.
  4. P1: M=128 defaults and wheel/package installation in `scripts/serve.sh` and `Dockerfile`.
  5. P2: Zero em-dash hygiene across all guarded files.

Runs everywhere on CPU (works both with real `torch` installed and with lightweight
in-test stubs when `torch` is absent on macOS/CPU-only developer hosts).
"""

from __future__ import annotations

import importlib.util
import math
import os
import re
import subprocess
import sys
import types
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
from unittest.mock import patch

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_SRC = REPO_ROOT / "python"
OVERLAY_DIR = REPO_ROOT / "sglang_overlays" / "python"


def _require_repo_file(path: Path) -> Path:
    """Skip repo-source-only static checks cleanly when running against an installed wheel."""
    if not path.is_file():
        pytest.skip(f"repo source file unavailable in clean-wheel test: {path.name}")
    return path


def _read_repo_text(path: Path) -> str:
    return _require_repo_file(path).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Lightweight torch stub fallback (used only when real torch is not installed)
# ---------------------------------------------------------------------------

try:
    import torch as _REAL_TORCH
except ImportError:
    _REAL_TORCH = None


class _FakeDtype:
    def __init__(self, name: str, itemsize: int):
        self.name = name
        self.itemsize = itemsize

    def __repr__(self) -> str:
        return f"torch.{self.name}"


class _FakeDevice:
    def __init__(self, spec: Any, index: Optional[int] = None):
        if isinstance(spec, _FakeDevice):
            self.type = spec.type
            self.index = spec.index if index is None else index
            return
        if isinstance(spec, int):
            self.type = "cuda"
            self.index = spec
            return
        text = str(spec)
        if ":" in text:
            t, idx_s = text.split(":", 1)
            self.type = t
            self.index = int(idx_s)
        else:
            self.type = text
            self.index = index

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, _FakeDevice)
            and self.type == other.type
            and self.index == other.index
        )

    def __repr__(self) -> str:
        return f"device(type='{self.type}', index={self.index})"


class _FakeTensor:
    def __init__(
        self,
        shape: Tuple[int, ...],
        dtype: _FakeDtype,
        device: _FakeDevice,
        contiguous: bool = True,
    ):
        self.shape = tuple(int(s) for s in shape)
        self.dtype = dtype
        self.device = device
        self._contiguous = contiguous

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def is_cuda(self) -> bool:
        return self.device.type == "cuda"

    @property
    def data(self) -> "_FakeTensor":
        return self

    def is_contiguous(self) -> bool:
        return self._contiguous

    def element_size(self) -> int:
        return self.dtype.itemsize

    def numel(self) -> int:
        return math.prod(self.shape) if self.shape else 1

    def contiguous(self) -> "_FakeTensor":
        return self

    def view(self, *shape: Any) -> "_FakeTensor":
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        return _FakeTensor(tuple(int(s) if int(s) >= 0 else 1 for s in shape), self.dtype, self.device, True)

    def __getitem__(self, item: Any) -> "_FakeTensor":
        if isinstance(item, slice):
            start, stop, step = item.indices(self.shape[0])
            new_dim0 = len(range(start, stop, step))
            return _FakeTensor((new_dim0,) + self.shape[1:], self.dtype, self.device, self._contiguous)
        return self


def _make_stub_torch() -> types.ModuleType:
    mod = types.ModuleType("torch")
    mod.bfloat16 = _FakeDtype("bfloat16", 2)
    mod.float16 = _FakeDtype("float16", 2)
    mod.uint16 = _FakeDtype("uint16", 2)
    mod.int16 = _FakeDtype("int16", 2)
    mod.uint8 = _FakeDtype("uint8", 1)
    mod.float8_e4m3fn = _FakeDtype("float8_e4m3fn", 1)
    mod.float32 = _FakeDtype("float32", 4)
    mod.int32 = _FakeDtype("int32", 4)
    mod.bool = _FakeDtype("bool", 1)
    mod.Tensor = _FakeTensor
    mod.device = _FakeDevice

    def _empty(shape, dtype=None, device=None):
        return _FakeTensor(tuple(shape), dtype or mod.float32, _FakeDevice(device or "cpu"))

    def _zeros(shape, dtype=None, device=None):
        return _FakeTensor(tuple(shape), dtype or mod.float32, _FakeDevice(device or "cpu"))

    mod.empty = _empty
    mod.zeros = _zeros

    class _FakeStream:
        def __init__(self, handle: int):
            self.cuda_stream = handle

    cuda_mod = types.SimpleNamespace(
        is_available=lambda: False,
        current_device=lambda: 0,
        current_stream=lambda dev=None: _FakeStream(0),
        default_stream=lambda dev=None: _FakeStream(0),
        is_current_stream_capturing=lambda: False,
        get_device_capability=lambda dev=None: (12, 0),
        device=lambda dev=None: _null_cm(),
    )
    mod.cuda = cuda_mod
    mod.ops = types.SimpleNamespace()
    mod.library = types.SimpleNamespace(register_fake=lambda _name: (lambda fn: fn))
    return mod


@contextmanager
def _null_cm():
    yield


@contextmanager
def _patched_torch_and_sglang(use_stub_torch: bool = False):
    """Ensure `torch` and minimal `sglang.kernels.jit.utils` exist during module loads."""
    saved: Dict[str, Any] = {}
    injected: List[str] = []

    def _set_mod(name: str, module: Any) -> None:
        if name in sys.modules:
            saved[name] = sys.modules[name]
        else:
            injected.append(name)
        sys.modules[name] = module

    if use_stub_torch or _REAL_TORCH is None:
        torch_mod = _make_stub_torch()
        _set_mod("torch", torch_mod)
    else:
        torch_mod = _REAL_TORCH

    sgl_pkg = types.ModuleType("sglang")
    sgl_kernels = types.ModuleType("sglang.kernels")
    sgl_jit = types.ModuleType("sglang.kernels.jit")
    sgl_utils = types.ModuleType("sglang.kernels.jit.utils")
    sgl_utils.cache_once = lambda fn: fn
    sgl_utils.load_jit = lambda *args, **kwargs: None
    _set_mod("sglang", sgl_pkg)
    _set_mod("sglang.kernels", sgl_kernels)
    _set_mod("sglang.kernels.jit", sgl_jit)
    _set_mod("sglang.kernels.jit.utils", sgl_utils)

    try:
        yield torch_mod
    finally:
        for name in injected:
            sys.modules.pop(name, None)
        for name, old in saved.items():
            sys.modules[name] = old


def _load_module_from_path(name: str, path: Path) -> types.ModuleType:
    _require_repo_file(path)
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_cuda_tensor_like(
    torch_mod: Any,
    shape: Tuple[int, ...],
    dtype: Any,
    contiguous: bool = True,
) -> Any:
    """Create a CUDA-attributed tensor object without requiring physical GPU memory."""
    if _REAL_TORCH is not None and torch_mod is _REAL_TORCH:
        # Use meta device or FakeTensor? Meta tensor has is_cuda == False; subclass Tensor
        # or wrap a CPU tensor via a tiny Tensor subclass whose is_cuda reports True.
        base = _REAL_TORCH.empty(shape, dtype=dtype, device="cpu")
        if not contiguous:
            # Make genuinely non-contiguous while keeping exact shape and numel.
            assert len(shape) >= 2 and shape[0] > 1 and shape[1] > 1
            base = _REAL_TORCH.empty((shape[1], shape[0], *shape[2:]), dtype=dtype, device="cpu").transpose(0, 1)
            assert tuple(base.shape) == shape and not base.is_contiguous()

        class _CudaProxyTensor(_REAL_TORCH.Tensor):
            @staticmethod
            def __new__(cls, inner):
                return _REAL_TORCH.Tensor._make_subclass(cls, inner, require_grad=False)

            @property
            def is_cuda(self) -> bool:
                return True

        return _CudaProxyTensor(base)
    return _FakeTensor(shape, dtype, _FakeDevice("cuda", 0), contiguous=contiguous)


# ---------------------------------------------------------------------------
# 1. P0 #8: 128-row padded NVFP4 swizzled scale buffer capacity checks
# ---------------------------------------------------------------------------


def test_p0_t4a_linear_rejects_unpadded_w_sf_and_accepts_padded():
    """N=64, K=256 requires >= ((64+127)//128)*128*(256//16) = 2048 scale bytes."""
    with _patched_torch_and_sglang() as torch_mod:
        t4a = _load_module_from_path("_test_muse_sm120_t4a_p0", OVERLAY_DIR / "muse_sm120_t4a.py")
        try:
            with patch.dict(os.environ, {"SM120_NVFP4_GEMM": "1"}, clear=False):
                # Default max M must be 128 when explicit env vars are unset.
                with patch.dict(
                    os.environ,
                    {
                        "SM120_NVFP4_GEMM": "1",
                    },
                    clear=False,
                ):
                    os.environ.pop("BLACKWELL_NVFP4_MAX_M", None)
                    os.environ.pop("SM120_NVFP4_MAX_M", None)
                    os.environ.pop("MUSE_TURBO_T4A_MAX_M", None)
                    assert t4a._t4a_max_m() == 128

                x = _make_cuda_tensor_like(torch_mod, (16, 256), torch_mod.bfloat16)

                def _make_layer(n: int, k: int, sf_shape: Tuple[int, ...], sf_dtype=None, sf_contig=True):
                    return types.SimpleNamespace(
                        output_size_per_partition=n,
                        weights_padding_cols=0,
                        weight=_make_cuda_tensor_like(torch_mod, (n, k // 2), torch_mod.uint8),
                        weight_scale_interleaved=_make_cuda_tensor_like(
                            torch_mod,
                            sf_shape,
                            sf_dtype or torch_mod.uint8,
                            contiguous=sf_contig,
                        ),
                        input_scale_inv=_make_cuda_tensor_like(torch_mod, (1,), torch_mod.float32),
                        alpha=_make_cuda_tensor_like(torch_mod, (1,), torch_mod.float32),
                    )

                # Unpadded N=64, K=256 (1,024 B < 2,048 B) MUST be rejected.
                unpadded_64 = _make_layer(64, 256, (64, 16))
                assert not t4a.can_run_sm120_w4a4_linear(unpadded_64, x, bias=None)

                # Off-by-one below 2,048 B MUST be rejected.
                short_2047 = _make_layer(64, 256, (2047,))
                assert not t4a.can_run_sm120_w4a4_linear(short_2047, x, bias=None)

                # Properly padded 128-row scale buffer (2,048 B) MUST be accepted.
                padded_64 = _make_layer(64, 256, (128, 16))
                assert t4a.can_run_sm120_w4a4_linear(padded_64, x, bias=None)

                # Unpadded N=192, K=256 (192*16 = 3,072 B < 256*16 = 4,096 B) MUST be rejected.
                unpadded_192 = _make_layer(192, 256, (192, 16))
                assert not t4a.can_run_sm120_w4a4_linear(unpadded_192, x, bias=None)

                # Properly padded N=192, K=256 (256*16 = 4,096 B) MUST be accepted.
                padded_192 = _make_layer(192, 256, (256, 16))
                assert t4a.can_run_sm120_w4a4_linear(padded_192, x, bias=None)

                # Non-contiguous w_sf MUST be rejected.
                noncontig = _make_layer(64, 256, (128, 16), sf_contig=False)
                assert not t4a.can_run_sm120_w4a4_linear(noncontig, x, bias=None)

                # Non-byte dtype w_sf MUST be rejected.
                wrong_dtype = _make_layer(64, 256, (128, 16), sf_dtype=torch_mod.bfloat16)
                assert not t4a.can_run_sm120_w4a4_linear(wrong_dtype, x, bias=None)

                # Missing scale / alpha attributes MUST be rejected.
                missing_sf = _make_layer(64, 256, (128, 16))
                delattr(missing_sf, "weight_scale_interleaved")
                assert not t4a.can_run_sm120_w4a4_linear(missing_sf, x, bias=None)

                missing_alpha = _make_layer(64, 256, (128, 16))
                delattr(missing_alpha, "alpha")
                assert not t4a.can_run_sm120_w4a4_linear(missing_alpha, x, bias=None)

                # M=128 with N=64 must be accepted by default (M<=128 support).
                x128 = _make_cuda_tensor_like(torch_mod, (128, 256), torch_mod.bfloat16)
                assert t4a.can_run_sm120_w4a4_linear(padded_64, x128, bias=None)
        finally:
            sys.modules.pop("_test_muse_sm120_t4a_p0", None)


def test_p0_t4a_ffn_and_mlp_reject_undersized_w_sf():
    """Both can_run_t4a_ffn and can_run_sm120_mlp enforce padded 128-row w_sf on gu and dn."""
    with _patched_torch_and_sglang() as torch_mod:
        t4a = _load_module_from_path("_test_muse_sm120_t4a_mlp", OVERLAY_DIR / "muse_sm120_t4a.py")
        try:
            h, i_dim = 256, 256
            x = _make_cuda_tensor_like(torch_mod, (16, h), torch_mod.bfloat16)

            def _make_mlp(gu_sf_elems: int, dn_sf_elems: int):
                gu = types.SimpleNamespace(
                    weight=_make_cuda_tensor_like(torch_mod, (2 * i_dim, h // 2), torch_mod.uint8),
                    weight_scale_interleaved=_make_cuda_tensor_like(torch_mod, (gu_sf_elems,), torch_mod.uint8),
                    input_scale_inv=_make_cuda_tensor_like(torch_mod, (1,), torch_mod.float32),
                    alpha=_make_cuda_tensor_like(torch_mod, (1,), torch_mod.float32),
                    bias=None,
                    weights_padding_cols=0,
                )
                dn = types.SimpleNamespace(
                    weight=_make_cuda_tensor_like(torch_mod, (h, i_dim // 2), torch_mod.uint8),
                    weight_scale_interleaved=_make_cuda_tensor_like(torch_mod, (dn_sf_elems,), torch_mod.uint8),
                    input_scale_inv=_make_cuda_tensor_like(torch_mod, (1,), torch_mod.float32),
                    alpha=_make_cuda_tensor_like(torch_mod, (1,), torch_mod.float32),
                    bias=None,
                    weights_padding_cols=0,
                    tp_size=1,
                )
                return types.SimpleNamespace(gate_up_proj=gu, down_proj=dn)

            gu_min = ((2 * i_dim + 127) // 128) * 128 * (h // 16)
            dn_min = ((h + 127) // 128) * 128 * (i_dim // 16)

            good_mlp = _make_mlp(gu_min, dn_min)
            bad_gu_mlp = _make_mlp(gu_min - 1, dn_min)
            bad_dn_mlp = _make_mlp(gu_min, dn_min - 1)

            with patch.dict(os.environ, {"SM120_NVFP4_MLP": "1"}, clear=False):
                assert t4a.can_run_sm120_mlp(good_mlp, x)
                assert not t4a.can_run_sm120_mlp(bad_gu_mlp, x)
                assert not t4a.can_run_sm120_mlp(bad_dn_mlp, x)

                assert t4a.can_run_t4a_ffn(types.SimpleNamespace(mlp=good_mlp), x)
                assert not t4a.can_run_t4a_ffn(types.SimpleNamespace(mlp=bad_gu_mlp), x)
                assert not t4a.can_run_t4a_ffn(types.SimpleNamespace(mlp=bad_dn_mlp), x)
        finally:
            sys.modules.pop("_test_muse_sm120_t4a_mlp", None)


def test_p0_cuda_header_enforces_padded_w_sf_on_all_gemm_entrypoints():
    """All 4 JIT GEMM wrappers in csrc/sm120_nvfp4_swapab.cuh must validate 128-row w_sf capacity."""
    header_text = _read_repo_text(REPO_ROOT / "csrc" / "sm120_nvfp4_swapab.cuh")

    # Expect padded 128-row w_sf check in:
    #   1. fused_gate_up_swiglu_fp4 (2u * N_OUT)
    #   2. down_proj_splitk (N)
    #   3. down_proj_splitk_res (N)
    #   4. down_proj_splitk_postnorm_res (H)
    matches = re.findall(
        r"CHECK_HOST\(w_sf\.numel\(\)\s*>=\s*static_cast<int64_t>\(\([^)]+\+\s*127u\)\s*/\s*128u\)\s*\*\s*128\s*\*\s*\(K\s*/\s*16\)\)",
        header_text,
    )
    assert len(matches) == 4, f"Expected 4 padded w_sf CHECK_HOST guards, found {len(matches)}"

    act_sf_matches = re.findall(
        r"CHECK_HOST\(act_sf\.numel\(\)\s*>=\s*static_cast<int64_t>\(128\)\s*\*\s*\(K\s*/\s*16\)\)",
        header_text,
    )
    assert len(act_sf_matches) == 4, f"Expected 4 act_sf CHECK_HOST guards, found {len(act_sf_matches)}"


# ---------------------------------------------------------------------------
# 2. P1: Zero-host-sync, CUDA-graph-safe attention bounds guards
# ---------------------------------------------------------------------------


def _ref_safe_kv_len(raw_seq_len: int, max_blocks_per_seq: int, page_shift: int, num_pages: int) -> int:
    if raw_seq_len <= 0 or max_blocks_per_seq == 0 or num_pages == 0:
        return 0
    max_toks = max_blocks_per_seq << page_shift
    clamped = min(raw_seq_len, max_toks)
    return min(clamped, 0x7FFFFFFF)


def _ref_safe_load_page_id(
    bt_row: List[int], blk_idx: int, max_blocks_per_seq: int, num_pages: int
) -> Tuple[bool, int]:
    if blk_idx >= max_blocks_per_seq or num_pages == 0:
        return False, 0
    raw_pg = bt_row[blk_idx]
    if raw_pg < 0 or raw_pg >= num_pages:
        return False, 0
    return True, raw_pg


@pytest.mark.parametrize(
    "raw_seq_len,max_blocks,page_shift,num_pages,expected",
    [
        (-1, 16, 6, 32, 0),
        (-(2**31), 16, 6, 32, 0),
        (0, 16, 6, 32, 0),
        (100, 0, 6, 32, 0),
        (100, 16, 6, 0, 0),
        (500, 16, 6, 32, 500),
        (1024, 16, 6, 32, 1024),
        (999999, 16, 6, 32, 1024),
        (2**31 - 1, 2**28, 6, 1024, 2**31 - 1),
    ],
)
def test_p1_safe_kv_len_edge_cases(
    raw_seq_len: int, max_blocks: int, page_shift: int, num_pages: int, expected: int
):
    got = _ref_safe_kv_len(raw_seq_len, max_blocks, page_shift, num_pages)
    assert got == expected
    if got > 0:
        assert ((got - 1) >> page_shift) < max_blocks


def test_p1_safe_load_page_id_edge_cases():
    bt_row = [3, -1, 10, 0, 9]
    num_pages = 10
    max_blocks = len(bt_row)
    assert _ref_safe_load_page_id(bt_row, 0, max_blocks, num_pages) == (True, 3)
    assert _ref_safe_load_page_id(bt_row, 1, max_blocks, num_pages) == (False, 0)
    assert _ref_safe_load_page_id(bt_row, 2, max_blocks, num_pages) == (False, 0)
    assert _ref_safe_load_page_id(bt_row, 3, max_blocks, num_pages) == (True, 0)
    assert _ref_safe_load_page_id(bt_row, 4, max_blocks, num_pages) == (True, 9)
    assert _ref_safe_load_page_id(bt_row, 5, max_blocks, num_pages) == (False, 0)
    assert _ref_safe_load_page_id(bt_row, 0, max_blocks, 0) == (False, 0)


def test_p1_attention_binding_and_kernel_bounds_contract():
    """Verify zero host syncs (.item()) and complete device-side bounds guards across all 6 kernels."""
    ops_cu = _read_repo_text(REPO_ROOT / "csrc" / "bindings" / "nvfp4_attn_ops.cu")
    kern_cuh = _read_repo_text(REPO_ROOT / "csrc" / "kernels" / "sm120_nvfp4_nope_attn.cuh")

    # Zero host syncs in CUDA binding (CUDA-graph capture safe).
    assert ".item<" not in ops_cu and ".item()" not in ops_cu
    assert "cudaDeviceSynchronize" not in ops_cu
    assert "cudaStreamSynchronize" not in ops_cu

    # Both nvfp4_nope_attn_cuda and bf16_swa_attn_cuda must forward max_blocks_per_seq and num_pages.
    assert ops_cu.count("params.max_blocks_per_seq = static_cast<uint32_t>(block_tables.size(1));") == 2
    assert ops_cu.count("params.num_pages = static_cast<uint32_t>(k_cache.size(0));") == 2
    assert "max_seq_len_hint >= 0" in ops_cu

    # Both Nvfp4KvParams and Bf16SwaParams carry max_blocks_per_seq and num_pages.
    assert kern_cuh.count("uint32_t max_blocks_per_seq;") == 2
    assert kern_cuh.count("uint32_t num_pages;") == 2

    # Zero raw unchecked seq_lens casts; all 6 attention kernels use safe_kv_len.
    assert "static_cast<uint32_t>(__ldg(p.seq_lens + b))" not in kern_cuh
    assert kern_cuh.count("safe_kv_len(__ldg(p.seq_lens + b), p.max_blocks_per_seq, p.page_shift, p.num_pages)") == 6

    # Only safe_load_page_id itself may read __ldg(bt_row + ...).
    bt_reads = re.findall(r"__ldg\(bt_row\s*\+", kern_cuh)
    assert len(bt_reads) == 1, f"Expected all bt_row reads inside safe_load_page_id, found {len(bt_reads)}"
    assert kern_cuh.count("safe_load_page_id(") >= 18


# ---------------------------------------------------------------------------
# 3. P1: Per-(device, stream) workspace concurrency & CUDA-graph capture safety
# ---------------------------------------------------------------------------


def test_p1_workspace_stream_isolation_and_capture_contract():
    """Distinct CUDA streams get isolated scratch buffers; capture fallback honors default stream."""
    with _patched_torch_and_sglang(use_stub_torch=True) as stub_torch:
        ws = _load_module_from_path("_test_bw_workspace", PYTHON_SRC / "blackwell_nvfp4" / "workspace.py")
        try:
            state = {"stream": 0x1001, "default": 0x0, "capturing": False}

            class _StreamObj:
                def __init__(self, ptr: int):
                    self.cuda_stream = ptr

            stub_torch.cuda.is_available = lambda: True
            stub_torch.cuda.current_stream = lambda dev=None: _StreamObj(state["stream"])
            stub_torch.cuda.default_stream = lambda dev=None: _StreamObj(state["default"])
            stub_torch.cuda.is_current_stream_capturing = lambda: state["capturing"]

            ws.release_workspaces()

            # Eager stream A vs stream B on GPU 0 must NOT alias mutable scratch!
            state["stream"] = 0x1001
            a_t4a = ws.get_t4a_scratch("cuda:0")
            a_t4b = ws.get_t4b_scratch("cuda:0")
            a_t4c = ws.get_t4c_partials("cuda:0")

            # Same stream returns identical cached objects.
            assert ws.get_t4a_scratch("cuda:0") is a_t4a
            assert ws.get_t4b_scratch("cuda:0") is a_t4b
            assert ws.get_t4c_partials("cuda:0") is a_t4c

            state["stream"] = 0x2002
            b_t4a = ws.get_t4a_scratch("cuda:0")
            b_t4b = ws.get_t4b_scratch("cuda:0")
            b_t4c = ws.get_t4c_partials("cuda:0")

            assert b_t4a is not a_t4a and b_t4a[0] is not a_t4a[0]
            assert b_t4b is not a_t4b and b_t4b[0] is not a_t4b[0]
            assert b_t4c is not a_t4c

            # Unwarmed transient capture stream (when default stream was NOT warmed) MUST fail.
            state["stream"] = 0x9999
            state["capturing"] = True
            with pytest.raises(RuntimeError, match="CUDA graph capture"):
                ws.get_t4a_scratch("cuda:0")
            with pytest.raises(RuntimeError, match="CUDA graph capture"):
                ws.get_t4b_scratch("cuda:0")
            with pytest.raises(RuntimeError, match="CUDA graph capture"):
                ws.get_t4c_partials("cuda:0")

            # Capture directly on pre-warmed stream 0x1001 returns 0x1001's exact buffers!
            state["stream"] = 0x1001
            assert ws.get_t4a_scratch("cuda:0") is a_t4a
            assert ws.get_t4c_partials("cuda:0") is a_t4c

            # Warm default stream (0x0), then capture on transient PyTorch capture stream 0x9999.
            state["capturing"] = False
            state["stream"] = 0x0
            ws.warmup("cuda:0", include_w4a4=True, include_w4a8=True, include_w4a16=True)
            def_t4a = ws.get_t4a_scratch("cuda:0")
            def_t4c = ws.get_t4c_partials("cuda:0")

            state["capturing"] = True
            state["stream"] = 0x9999
            assert ws.get_t4a_scratch("cuda:0") is def_t4a
            assert ws.get_t4c_partials("cuda:0") is def_t4c

            # Allocate on device 1 as well, then release device 0 only -> device 1 stays intact.
            state["capturing"] = False
            state["stream"] = 0x3003
            dev1_t4c = ws.get_t4c_partials("cuda:1")
            ws.release_workspaces("cuda:0")
            assert not any(k[0] == 0 for k in ws._T4A_SCRATCH_BY_DEVICE)
            assert not any(k[0] == 0 for k in ws._T4B_SCRATCH_BY_DEVICE)
            assert not any(k[0] == 0 for k in ws._T4C_PARTIALS_BY_DEVICE)
            assert ws.get_t4c_partials("cuda:1") is dev1_t4c
            ws.release_workspaces()
        finally:
            sys.modules.pop("_test_bw_workspace", None)


def test_p1_nvfp4_attn_workspace_stream_isolation():
    """Attention Split-KV workspaces are keyed by (device, stream) with safe capture fallback."""
    with _patched_torch_and_sglang(use_stub_torch=True) as stub_torch:
        attn = _load_module_from_path(
            "_test_bw_nvfp4_attn", PYTHON_SRC / "blackwell_nvfp4" / "ops" / "nvfp4_attn.py"
        )
        try:
            state = {"stream": 0x101, "default": 0x0, "capturing": False}

            class _StreamObj:
                def __init__(self, ptr: int):
                    self.cuda_stream = ptr

            stub_torch.cuda.is_available = lambda: True
            stub_torch.cuda.current_stream = lambda dev=None: _StreamObj(state["stream"])
            stub_torch.cuda.default_stream = lambda dev=None: _StreamObj(state["default"])
            stub_torch.cuda.is_current_stream_capturing = lambda: state["capturing"]

            attn.release_nvfp4_attn_workspaces()

            state["stream"] = 0x101
            ws_a = attn.get_nvfp4_attn_workspace("cuda:0")
            assert attn.get_nvfp4_attn_workspace("cuda:0") is ws_a

            state["stream"] = 0x202
            ws_b = attn.get_nvfp4_attn_workspace("cuda:0")
            assert ws_b is not ws_a

            # Unwarmed capture fails cleanly when default stream was not warmed.
            state["capturing"] = True
            state["stream"] = 0x999
            with pytest.raises(RuntimeError, match="CUDA graph capture"):
                attn.get_nvfp4_attn_workspace("cuda:0")

            # Warming default stream allows transient capture stream to reuse default workspace.
            state["capturing"] = False
            state["stream"] = 0x0
            ws_def = attn.get_nvfp4_attn_workspace("cuda:0")
            state["capturing"] = True
            state["stream"] = 0x999
            assert attn.get_nvfp4_attn_workspace("cuda:0") is ws_def

            state["capturing"] = False
            attn.release_nvfp4_attn_workspaces("cuda:0")
            assert len(attn._WORKSPACE_BY_DEVICE) == 0
        finally:
            sys.modules.pop("_test_bw_nvfp4_attn", None)


def test_p1_overlay_t4a_scratch_stream_isolation():
    """SGLang T4A overlay scratch pool is also keyed by (device, stream)."""
    with _patched_torch_and_sglang(use_stub_torch=True) as stub_torch:
        t4a = _load_module_from_path("_test_muse_sm120_t4a_stream", OVERLAY_DIR / "muse_sm120_t4a.py")
        try:
            state = {"stream": 0x11, "default": 0x0, "capturing": False}

            class _StreamObj:
                def __init__(self, ptr: int):
                    self.cuda_stream = ptr

            stub_torch.cuda.is_available = lambda: True
            stub_torch.cuda.current_stream = lambda dev=None: _StreamObj(state["stream"])
            stub_torch.cuda.default_stream = lambda dev=None: _StreamObj(state["default"])
            stub_torch.cuda.is_current_stream_capturing = lambda: state["capturing"]

            dev = stub_torch.device("cuda", 0)
            s1 = t4a._get_scratch(dev)
            state["stream"] = 0x22
            s2 = t4a._get_scratch(dev)
            assert s1 is not s2 and s1[0] is not s2[0]
        finally:
            sys.modules.pop("_test_muse_sm120_t4a_stream", None)


# ---------------------------------------------------------------------------
# 4. P1: Launcher (scripts/serve.sh) & Dockerfile M=128 defaults + packaging
# ---------------------------------------------------------------------------


def test_p1_serve_sh_m128_defaults_and_wheel_handling():
    serve_sh = _require_repo_file(REPO_ROOT / "scripts" / "serve.sh")
    text = serve_sh.read_text(encoding="utf-8")

    # Valid bash syntax.
    proc = subprocess.run(["bash", "-n", str(serve_sh)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr

    # M=128 defaults for narrow/MLP and M=64 default for wide N > 8192.
    assert "SM120_NVFP4_MAX_M=${SM120_NVFP4_MAX_M:-128}" in text
    assert "SM120_NVFP4_WIDE_MAX_M=${SM120_NVFP4_WIDE_MAX_M:-64}" in text
    assert "MUSE_TURBO_T4A_MAX_M=${MUSE_TURBO_T4A_MAX_M:-128}" in text
    assert "MUSE_TURBO_T4C_MAX_M=${MUSE_TURBO_T4C_MAX_M:-64}" in text
    assert "SM120_NVFP4_MAX_M=64" not in text
    assert "MUSE_TURBO_T4A_MAX_M=64" not in text

    # Wheel installation and missing-package warning.
    assert "--wheel" in text
    assert "BLACKWELL_NVFP4_WHEEL" in text
    assert "pip install --no-deps --force-reinstall" in text
    assert "WARNING: blackwell_nvfp4 package is NOT installed" in text

    # --help exits 0 and documents --wheel.
    help_proc = subprocess.run(["bash", str(serve_sh), "--help"], capture_output=True, text=True)
    assert help_proc.returncode == 0
    assert "--wheel" in help_proc.stdout

    # Nonexistent --wheel fails fast before invoking docker.
    bad_proc = subprocess.run(
        ["bash", str(serve_sh), "--wheel", "/nonexistent/blackwell_nvfp4-0.2.0.whl"],
        capture_output=True,
        text=True,
    )
    assert bad_proc.returncode != 0
    assert "wheel not found" in bad_proc.stderr


def test_p1_dockerfile_m128_defaults_and_package_install():
    dockerfile = _read_repo_text(REPO_ROOT / "Dockerfile")
    assert "COPY pyproject.toml CMakeLists.txt LICENSE README.md /opt/blackwell-nvfp4/" in dockerfile
    assert "COPY cmake/ /opt/blackwell-nvfp4/cmake/" in dockerfile
    assert "COPY python/ /opt/blackwell-nvfp4/python/" in dockerfile
    assert "pip install --no-cache-dir --no-build-isolation --no-deps" in dockerfile
    assert "blackwell_nvfp4.is_native_available()" in dockerfile
    assert "SM120_NVFP4_MAX_M=128" in dockerfile
    assert "SM120_NVFP4_WIDE_MAX_M=64" in dockerfile
    assert "MUSE_TURBO_T4A_MAX_M=128" in dockerfile
    assert "MUSE_TURBO_T4C_MAX_M=64" in dockerfile
    assert "SM120_NVFP4_MAX_M=64" not in dockerfile
    assert "MUSE_TURBO_T4A_MAX_M=64" not in dockerfile
    assert "MUSE_TURBO_T4C_MAX_M=32" not in dockerfile


def _parse_dockerfile_env() -> Dict[str, str]:
    dockerfile = _read_repo_text(REPO_ROOT / "Dockerfile")
    env: Dict[str, str] = {}
    in_env = False
    for raw_line in dockerfile.splitlines():
        line = raw_line.strip()
        if line.startswith("ENV "):
            in_env = True
            line = line[4:].strip()
        if not in_env:
            continue
        continues = line.endswith("\\")
        if continues:
            line = line[:-1].strip()
        if "=" in line:
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip()
        if not continues:
            in_env = False
    return env


def _parse_serve_sh_default_env() -> Dict[str, str]:
    text = _read_repo_text(REPO_ROOT / "scripts" / "serve.sh")
    env: Dict[str, str] = {}
    for m in re.finditer(r'-e\s+"?([A-Z0-9_]+)=(?:\$\{[A-Z0-9_]+:-([^}]+)\}|([^\s"]+))"?', text):
        key = m.group(1)
        val = m.group(2) if m.group(2) is not None else m.group(3)
        if val is not None and not val.startswith("$"):
            env[key] = val
    return env


def test_p1_shape_aware_wide_n_cap_preserved_under_launcher_and_dockerfile_env():
    """Under default serve.sh and Dockerfile env vars:
    - Fused MLP and narrow linear (N <= 8192) allow M=128.
    - Wide linear (N > 8192, e.g. Qwen3.5-9B QKV N=10240) caps at M=64 and rejects M=65..128.
    - Even if SM120_NVFP4_WIDE_MAX_M is unset while SM120_NVFP4_MAX_M=128 is set, wide N stays 64.
    - Lowering SM120_NVFP4_MAX_M=32 also caps wide N at 32; explicit SM120_NVFP4_WIDE_MAX_M=128 opts in.
    """
    docker_env = _parse_dockerfile_env()
    serve_env = _parse_serve_sh_default_env()
    assert docker_env.get("SM120_NVFP4_MAX_M") == "128"
    assert docker_env.get("SM120_NVFP4_WIDE_MAX_M") == "64"
    assert serve_env.get("SM120_NVFP4_MAX_M") == "128"
    assert serve_env.get("SM120_NVFP4_WIDE_MAX_M") == "64"
    assert serve_env.get("MUSE_TURBO_T4A_MAX_M") == "128"

    with _patched_torch_and_sglang(use_stub_torch=True) as stub_torch:
        # Provide minimal torch.nn.Module + blackwell_nvfp4 package stubs for linear_hooks import.
        stub_torch.nn = types.SimpleNamespace(Module=object)
        stub_torch.cuda.is_available = lambda: True

        registered_hooks: Dict[str, Any] = {}
        sgl_srt = types.ModuleType("sglang.srt")
        sgl_plugins = types.ModuleType("sglang.srt.plugins")
        sgl_hook_reg = types.ModuleType("sglang.srt.plugins.hook_registry")

        class _HookType:
            AFTER = "AFTER"
            AROUND = "AROUND"

        class _HookRegistry:
            @staticmethod
            def register(target, fn, hook_type, required=False):
                registered_hooks[target] = fn

        sgl_hook_reg.HookType = _HookType
        sgl_hook_reg.HookRegistry = _HookRegistry

        bw_pkg = types.ModuleType("blackwell_nvfp4")
        bw_pkg.__path__ = [str(PYTHON_SRC / "blackwell_nvfp4")]
        bw_ops = types.ModuleType("blackwell_nvfp4.ops")
        bw_ops.__path__ = [str(PYTHON_SRC / "blackwell_nvfp4" / "ops")]
        bw_ops_w4a4 = types.ModuleType("blackwell_nvfp4.ops.w4a4")
        bw_ops_w4a8 = types.ModuleType("blackwell_nvfp4.ops.w4a8")
        bw_ops_w4a16 = types.ModuleType("blackwell_nvfp4.ops.w4a16")
        bw_ws = types.ModuleType("blackwell_nvfp4.workspace")
        bw_int = types.ModuleType("blackwell_nvfp4.integrations")
        bw_int.__path__ = [str(PYTHON_SRC / "blackwell_nvfp4" / "integrations")]
        bw_sgl = types.ModuleType("blackwell_nvfp4.integrations.sglang")
        bw_sgl.__path__ = [str(PYTHON_SRC / "blackwell_nvfp4" / "integrations" / "sglang")]

        dispatch_calls: List[Tuple[int, int, int]] = []

        def _fake_w4a4_linear(x_2d, w, w_sf, alpha, in_scale):
            m, k = int(x_2d.shape[0]), int(x_2d.shape[1])
            n = int(w.shape[0])
            dispatch_calls.append((m, n, k))
            return _FakeTensor((m, n), stub_torch.bfloat16, _FakeDevice("cuda", 0))

        bw_ops_w4a4.w4a4_linear = _fake_w4a4_linear
        bw_ops_w4a8.w4a8_linear = lambda *a, **kw: None
        bw_ops_w4a16.w4a16_linear = lambda *a, **kw: None
        bw_ws.T4A_MAX_K = 32768
        bw_ws.T4A_MAX_M = 128
        bw_ws.is_sm120_device = lambda dev=None: True
        bw_ws.warmup = lambda *a, **kw: None

        extra_mods = {
            "sglang.srt": sgl_srt,
            "sglang.srt.plugins": sgl_plugins,
            "sglang.srt.plugins.hook_registry": sgl_hook_reg,
            "blackwell_nvfp4": bw_pkg,
            "blackwell_nvfp4.ops": bw_ops,
            "blackwell_nvfp4.ops.w4a4": bw_ops_w4a4,
            "blackwell_nvfp4.ops.w4a8": bw_ops_w4a8,
            "blackwell_nvfp4.ops.w4a16": bw_ops_w4a16,
            "blackwell_nvfp4.workspace": bw_ws,
            "blackwell_nvfp4.integrations": bw_int,
            "blackwell_nvfp4.integrations.sglang": bw_sgl,
        }
        saved_extra = {k: sys.modules[k] for k in extra_mods if k in sys.modules}
        sys.modules.update(extra_mods)
        try:
            t4a = _load_module_from_path("_test_muse_t4a_wide", OVERLAY_DIR / "muse_sm120_t4a.py")
            lhooks = _load_module_from_path(
                "blackwell_nvfp4.integrations.sglang.linear_hooks",
                PYTHON_SRC / "blackwell_nvfp4" / "integrations" / "sglang" / "linear_hooks.py",
            )

            def _make_linear_layer(n: int, k: int):
                sf_rows = ((n + 127) // 128) * 128
                return types.SimpleNamespace(
                    output_size_per_partition=n,
                    weights_padding_cols=0,
                    weight=_FakeTensor((n, k // 2), stub_torch.uint8, _FakeDevice("cuda", 0)),
                    weight_scale_interleaved=_FakeTensor((sf_rows, k // 16), stub_torch.uint8, _FakeDevice("cuda", 0)),
                    input_scale_inv=_FakeTensor((1,), stub_torch.float32, _FakeDevice("cuda", 0)),
                    alpha=_FakeTensor((1,), stub_torch.float32, _FakeDevice("cuda", 0)),
                )

            def _make_mlp(h: int, i_dim: int):
                gu_sf_rows = ((2 * i_dim + 127) // 128) * 128
                dn_sf_rows = ((h + 127) // 128) * 128
                gu = types.SimpleNamespace(
                    weight=_FakeTensor((2 * i_dim, h // 2), stub_torch.uint8, _FakeDevice("cuda", 0)),
                    weight_scale_interleaved=_FakeTensor((gu_sf_rows, h // 16), stub_torch.uint8, _FakeDevice("cuda", 0)),
                    input_scale_inv=_FakeTensor((1,), stub_torch.float32, _FakeDevice("cuda", 0)),
                    alpha=_FakeTensor((1,), stub_torch.float32, _FakeDevice("cuda", 0)),
                    bias=None,
                    weights_padding_cols=0,
                )
                dn = types.SimpleNamespace(
                    weight=_FakeTensor((h, i_dim // 2), stub_torch.uint8, _FakeDevice("cuda", 0)),
                    weight_scale_interleaved=_FakeTensor((dn_sf_rows, i_dim // 16), stub_torch.uint8, _FakeDevice("cuda", 0)),
                    input_scale_inv=_FakeTensor((1,), stub_torch.float32, _FakeDevice("cuda", 0)),
                    alpha=_FakeTensor((1,), stub_torch.float32, _FakeDevice("cuda", 0)),
                    bias=None,
                    weights_padding_cols=0,
                    tp_size=1,
                )
                return types.SimpleNamespace(gate_up_proj=gu, down_proj=dn)

            # Test all three default profiles: Dockerfile ENV, serve.sh default env, and
            # legacy SM120_NVFP4_MAX_M=128 without explicit SM120_NVFP4_WIDE_MAX_M.
            profiles = [
                ("dockerfile", dict(docker_env)),
                ("serve_sh", {**serve_env, "SM120_NVFP4_GEMM": "1"}),
                ("global_128_no_wide_env", {"SM120_NVFP4_MLP": "1", "SM120_NVFP4_GEMM": "1", "SM120_NVFP4_MAX_M": "128", "MUSE_TURBO_T4A_MAX_M": "128"}),
            ]
            for label, env_cfg in profiles:
                with patch.dict(os.environ, env_cfg, clear=True):
                    # Overlay helpers
                    assert t4a._t4a_max_m() == 128, label
                    assert t4a._t4a_linear_max_m(4096) == 128, label
                    assert t4a._t4a_linear_max_m(8192) == 128, label
                    assert t4a._t4a_linear_max_m(10240) == 64, label
                    assert t4a._t4a_linear_max_m(12288) == 64, label

                    # Overlay can_run_* checks
                    mlp = _make_mlp(4096, 8192)
                    x128_mlp = _FakeTensor((128, 4096), stub_torch.bfloat16, _FakeDevice("cuda", 0))
                    assert t4a.can_run_sm120_mlp(mlp, x128_mlp), label
                    assert t4a.can_run_t4a_ffn(types.SimpleNamespace(mlp=mlp), x128_mlp), label

                    narrow_layer = _make_linear_layer(8192, 4096)
                    wide_layer = _make_linear_layer(10240, 4096)
                    x64 = _FakeTensor((64, 4096), stub_torch.bfloat16, _FakeDevice("cuda", 0))
                    x65 = _FakeTensor((65, 4096), stub_torch.bfloat16, _FakeDevice("cuda", 0))
                    x128 = _FakeTensor((128, 4096), stub_torch.bfloat16, _FakeDevice("cuda", 0))

                    assert t4a.can_run_sm120_w4a4_linear(narrow_layer, x128, bias=None), label
                    assert t4a.can_run_sm120_w4a4_linear(wide_layer, x64, bias=None), label
                    assert not t4a.can_run_sm120_w4a4_linear(wide_layer, x65, bias=None), label
                    assert not t4a.can_run_sm120_w4a4_linear(wide_layer, x128, bias=None), label

                    # SGLang HookRegistry linear_hooks checks
                    assert lhooks._select_w4a4_linear_max_m(8192) == 128, label
                    assert lhooks._select_w4a4_linear_max_m(10240) == 64, label

                    registered_hooks.clear()
                    dispatch_calls.clear()
                    lhooks.register_linear_hooks()
                    after_fn = registered_hooks[
                        "sglang.srt.layers.quantization.modelopt_quant.ModelOptFp4LinearMethod.process_weights_after_loading"
                    ]
                    around_fn = registered_hooks[
                        "sglang.srt.layers.quantization.modelopt_quant.ModelOptFp4LinearMethod.apply"
                    ]
                    fake_method = types.SimpleNamespace(quant_mode="w4a4", quant_config=types.SimpleNamespace(is_awq=False))
                    after_fn(None, fake_method, narrow_layer)
                    after_fn(None, fake_method, wide_layer)
                    assert narrow_layer._bw_sm120_w4a4_max_m == 128, label
                    assert wide_layer._bw_sm120_w4a4_max_m == 64, label

                    fallback_calls: List[int] = []

                    def _fallback(_self, _layer, inp, _bias):
                        fallback_calls.append(int(inp.shape[0]))
                        return "FALLBACK"

                    # Narrow N=8192 dispatches at M=128; Wide N=10240 dispatches at M=64 and falls back at M=65, 128!
                    around_fn(_fallback, fake_method, narrow_layer, x128, None)
                    around_fn(_fallback, fake_method, wide_layer, x64, None)
                    assert around_fn(_fallback, fake_method, wide_layer, x65, None) == "FALLBACK", label
                    assert around_fn(_fallback, fake_method, wide_layer, x128, None) == "FALLBACK", label
                    assert dispatch_calls == [(128, 8192, 4096), (64, 10240, 4096)], label
                    assert fallback_calls == [65, 128], label

            # Lowering global SM120_NVFP4_MAX_M=32 caps both narrow and wide at 32.
            with patch.dict(os.environ, {"SM120_NVFP4_MAX_M": "32"}, clear=True):
                assert t4a._t4a_linear_max_m(8192) == 32
                assert t4a._t4a_linear_max_m(10240) == 32
                assert lhooks._select_w4a4_linear_max_m(8192) == 32
                assert lhooks._select_w4a4_linear_max_m(10240) == 32

            # Explicit SM120_NVFP4_WIDE_MAX_M=128 opts wide N into M=128.
            with patch.dict(os.environ, {"SM120_NVFP4_MAX_M": "128", "SM120_NVFP4_WIDE_MAX_M": "128"}, clear=True):
                assert t4a._t4a_linear_max_m(10240) == 128
                assert lhooks._select_w4a4_linear_max_m(10240) == 128
        finally:
            sys.modules.pop("_test_muse_t4a_wide", None)
            sys.modules.pop("blackwell_nvfp4.integrations.sglang.linear_hooks", None)
            for k in extra_mods:
                if k in saved_extra:
                    sys.modules[k] = saved_extra[k]
                else:
                    sys.modules.pop(k, None)


def test_attn_hooks_and_trtllm_dispatch_mask_contracts():
    """Exercise registered attn_hooks and TRTLLMHAAttnBackend mask dispatch contracts end to end.

    Covers Astra review findings:
      - P0 #1: Genuine 3D local tree masks survive end-to-end on both NVFP4 Global and BF16 SWA;
               flattened 1D Eagle masks and q_len > 64 tree masks fail closed (never turned causal).
      - P1 #2: Centralized integer-only mask validation rejects float16/bfloat16 and mismatched
               non-default masks with ValueError before fallback/reentry.
      - P1 #3: XQA mask slicing rejects bs > mask.shape[0] (preventing OOB GPU reads); eager
               causal mask lookup grows to fit oversized batches.
      - P1 #4: All supported Stage-0/DFlash causal widths (16/32/48/64/128/256/512) preallocate;
               unexpected cache misses during active CUDA graph capture raise RuntimeError.
      - P1 #5: spec_info.py and muse_hybrid_spec.py share the same 512 default max verify width.
      - P2 #7: serve.sh muse-capacity uses GPU-specific 32 GB vs 96 GB defaults.
    """
    # Fail/skip cleanly before mutating sys.modules when repo sources are unmounted.
    nvfp4_attn_path = _require_repo_file(PYTHON_SRC / "blackwell_nvfp4" / "ops" / "nvfp4_attn.py")
    attn_hooks_path = _require_repo_file(
        PYTHON_SRC / "blackwell_nvfp4" / "integrations" / "sglang" / "attn_hooks.py"
    )
    trtllm_path = _require_repo_file(OVERLAY_DIR / "trtllm_mha_backend.py")
    spec_path = _require_repo_file(OVERLAY_DIR / "spec_info.py")
    hybrid_path = _require_repo_file(OVERLAY_DIR / "muse_hybrid_spec.py")
    ops_cu_path = _require_repo_file(REPO_ROOT / "csrc" / "bindings" / "nvfp4_attn_ops.cu")
    serve_sh_path = _require_repo_file(REPO_ROOT / "scripts" / "serve.sh")

    with _patched_torch_and_sglang(use_stub_torch=True) as stub_torch:
        saved_nvfp4_mod = sys.modules.get("blackwell_nvfp4.ops.nvfp4_attn")
        saved_extra: Dict[str, Any] = {}
        extra_mods: Dict[str, Any] = {}
        try:
            nvfp4_attn_mod = _load_module_from_path(
                "blackwell_nvfp4.ops.nvfp4_attn",
                nvfp4_attn_path,
            )
            registered: Dict[str, Any] = {}

            class _HookType:
                AFTER = "AFTER"
                AROUND = "AROUND"

            class _HookRegistry:
                @staticmethod
                def register(target, fn, hook_type):
                    registered[target] = fn

            class _AttentionType:
                DECODER = "DECODER"

            extra_mods = {
                "blackwell_nvfp4": types.ModuleType("blackwell_nvfp4"),
                "blackwell_nvfp4.ops": types.ModuleType("blackwell_nvfp4.ops"),
                "blackwell_nvfp4.ops.nvfp4_attn": nvfp4_attn_mod,
                "blackwell_nvfp4.workspace": types.ModuleType("blackwell_nvfp4.workspace"),
                "blackwell_nvfp4.integrations": types.ModuleType("blackwell_nvfp4.integrations"),
                "blackwell_nvfp4.integrations.sglang": types.ModuleType("blackwell_nvfp4.integrations.sglang"),
                "sglang.srt": types.ModuleType("sglang.srt"),
                "sglang.srt.plugins": types.ModuleType("sglang.srt.plugins"),
                "sglang.srt.plugins.hook_registry": types.ModuleType("sglang.srt.plugins.hook_registry"),
                "sglang.srt.layers": types.ModuleType("sglang.srt.layers"),
                "sglang.srt.layers.radix_attention": types.ModuleType("sglang.srt.layers.radix_attention"),
                "sglang.srt.layers.attention": types.ModuleType("sglang.srt.layers.attention"),
                "sglang.srt.layers.attention.trtllm_mha_backend": types.ModuleType(
                    "sglang.srt.layers.attention.trtllm_mha_backend"
                ),
            }
            extra_mods["blackwell_nvfp4.workspace"].is_sm120_device = lambda *a, **k: True
            extra_mods["sglang.srt.plugins.hook_registry"].HookRegistry = _HookRegistry
            extra_mods["sglang.srt.plugins.hook_registry"].HookType = _HookType
            extra_mods["sglang.srt.layers.radix_attention"].AttentionType = _AttentionType
            extra_mods["sglang.srt.layers.attention.trtllm_mha_backend"].KVWriteLoc = types.SimpleNamespace(
                for_batch=lambda *a, **k: None
            )
            extra_mods["sglang.srt.layers.attention.trtllm_mha_backend"].is_cp_active = lambda *a, **k: False
            extra_mods["sglang.srt.layers.attention.trtllm_mha_backend"].window_write_locs = lambda *a, **k: None

            saved_extra = {k: sys.modules[k] for k in extra_mods if k in sys.modules}
            sys.modules.update(extra_mods)
            # Verify typing.get_type_hints works on resolve_spec_custom_mask (Any imported).
            import typing as _typing

            hints = _typing.get_type_hints(nvfp4_attn_mod.resolve_spec_custom_mask)
            assert "default_causal_masks" in hints

            dispatched: List[Tuple[str, int, Any]] = []
            kv_stores: List[int] = []

            def _fake_nvfp4(q, kv, bt, sl, *, q_len_per_req, custom_mask=None, **kw):
                dispatched.append(("NV", q_len_per_req, custom_mask))
                return stub_torch.zeros(q.shape, dtype=stub_torch.bfloat16, device="cuda:0")

            def _fake_swa(q, kv, bt, sl, *, q_len_per_req, custom_mask=None, **kw):
                dispatched.append(("SWA", q_len_per_req, custom_mask))
                return stub_torch.zeros(q.shape, dtype=stub_torch.bfloat16, device="cuda:0")

            nvfp4_attn_mod.nvfp4_nope_attn = _fake_nvfp4
            nvfp4_attn_mod.bf16_swa_attn = _fake_swa
            nvfp4_attn_mod.warmup_nvfp4_attn = lambda *a, **k: True
            nvfp4_attn_mod.can_run_nvfp4_nope_attn = lambda q, k, v, *, q_len_per_req, window_left, sinks, kv_layout: (
                window_left < 0 and 1 <= q_len_per_req <= 64
            )
            nvfp4_attn_mod.can_run_bf16_swa_attn = lambda q, k, v, *, q_len_per_req, window_left, sinks, kv_layout: (
                window_left >= 0 and 5 <= q_len_per_req <= 64
            )

            ah = _load_module_from_path(
                "blackwell_nvfp4.integrations.sglang.attn_hooks",
                attn_hooks_path,
            )
            ah.register_attn_hooks()
            around_fixed = registered[
                "sglang.srt.layers.attention.trtllm_mha_backend.TRTLLMHAAttnBackend._run_fixed_q_len_decode"
            ]
            around_extend = registered[
                "sglang.srt.layers.attention.trtllm_mha_backend.TRTLLMHAAttnBackend.forward_extend"
            ]

            default_16 = stub_torch.zeros((49, 16, 2), dtype=stub_torch.uint16, device="cuda:0")
            default_64 = stub_torch.zeros((49, 64, 4), dtype=stub_torch.uint16, device="cuda:0")
            default_128 = stub_torch.zeros((49, 128, 8), dtype=stub_torch.uint16, device="cuda:0")

            kv_nv = (
                stub_torch.zeros((4, 2, 16, 64), dtype=stub_torch.uint8, device="cuda:0"),
                stub_torch.zeros((4, 2, 16, 64), dtype=stub_torch.uint8, device="cuda:0"),
            )
            sf_nv = (
                stub_torch.zeros((4, 2, 16, 8), dtype=stub_torch.uint8, device="cuda:0"),
                stub_torch.zeros((4, 2, 16, 8), dtype=stub_torch.uint8, device="cuda:0"),
            )
            kv_swa = (
                stub_torch.zeros((4, 2, 16, 128), dtype=stub_torch.bfloat16, device="cuda:0"),
                stub_torch.zeros((4, 2, 16, 128), dtype=stub_torch.bfloat16, device="cuda:0"),
            )

            class _FakeBackend:
                _bw_sm120_nvfp4_attn_ok = True
                is_xqa_impl = True
                is_nvfp4_kvcache = True
                q_data_type = stub_torch.bfloat16
                runner_ids = None
                _xqa_spec_dec_mask = default_16
                _xqa_spec_dec_masks = {16: default_16, 64: default_64, 128: default_128}
                _sm120_nvfp4_attn_mod = nvfp4_attn_mod

                def _should_use_fused_fp8_path(self, *a, **k):
                    return False

                def _get_nvfp4_decode_kv_cache(self, layer):
                    return kv_nv, sf_nv

                def _get_nvfp4_bmm_scales(self, layer):
                    return 1.0, 1.0

                def _kv_write_scales(self, layer):
                    return ()

                def _get_layer_page_table(self, layer, fb):
                    return stub_torch.zeros((2, 4), dtype=stub_torch.int32, device="cuda:0")

                class _KVLayer:
                    def store(self, *a, **k):
                        kv_stores.append(1)

                class _KVLayers:
                    def layer(self, _lid):
                        return _FakeBackend._KVLayer()

                kv_layers = _KVLayers()

            backend = _FakeBackend()
            fallback_calls: List[Tuple[int, Any]] = []

            def _orig_fixed(_self, q, kv, bt, sl, **kw):
                fallback_calls.append((kw.get("q_len_per_req", 1), kw.get("mask")))
                return "ORIG_FIXED"

            def _orig_extend(_self, q, k, v, layer, fb, **kw):
                fallback_calls.append((int(backend.forward_metadata.max_seq_len_q), "EXTEND"))
                return "ORIG_EXTEND"

            bt = stub_torch.zeros((2, 4), dtype=stub_torch.int32, device="cuda:0")
            sl2 = stub_torch.zeros((2,), dtype=stub_torch.int32, device="cuda:0")

            # 1) Default 16-row and 64-row causal masks drop cleanly to None at q_len=64 on NV and SWA.
            q64 = stub_torch.zeros((128, 32, 128), dtype=stub_torch.bfloat16, device="cuda:0")
            around_fixed(
                _orig_fixed, backend, q64, kv_nv, bt, sl2,
                bmm1_scale=1.0, bmm2_scale=1.0, window_left=-1, sinks=None,
                q_len_per_req=64, kv_cache_sf=sf_nv, mask=default_16,
            )
            around_fixed(
                _orig_fixed, backend, q64, kv_swa, bt, sl2,
                bmm1_scale=1.0, bmm2_scale=1.0, window_left=2047, sinks=None,
                q_len_per_req=64, kv_cache_sf=None, mask=default_64,
            )
            assert dispatched == [("NV", 64, None), ("SWA", 64, None)]
            assert fallback_calls == []

            # 2) Genuine 3D local tree masks (bool and uint16) survive on BOTH NVFP4 Global and BF16 SWA.
            dispatched.clear()
            tree_bool = stub_torch.zeros((4, 64, 64), dtype=stub_torch.bool, device="cuda:0")
            tree_u16 = stub_torch.zeros((4, 64, 4), dtype=stub_torch.uint16, device="cuda:0")
            around_fixed(
                _orig_fixed, backend, q64, kv_nv, bt, sl2,
                bmm1_scale=1.0, bmm2_scale=1.0, window_left=-1, sinks=None,
                q_len_per_req=64, kv_cache_sf=sf_nv, mask=tree_bool,
            )
            around_fixed(
                _orig_fixed, backend, q64, kv_swa, bt, sl2,
                bmm1_scale=1.0, bmm2_scale=1.0, window_left=2047, sinks=None,
                q_len_per_req=64, kv_cache_sf=None, mask=tree_u16,
            )
            assert dispatched[0][0] == "NV" and dispatched[0][2].shape == (2, 64, 64)
            assert dispatched[1][0] == "SWA" and dispatched[1][2].shape == (2, 64, 4)

            # 3) Malformed masks (float16, bfloat16, mismatched [2, 16, 2] at q=64) FAIL CLOSED with ValueError
            #    and NEVER invoke original_fn or reenter native kernels!
            for bad_mask in (
                stub_torch.zeros((2, 64, 4), dtype=stub_torch.float16, device="cuda:0"),
                stub_torch.zeros((2, 64, 4), dtype=stub_torch.bfloat16, device="cuda:0"),
                stub_torch.zeros((2, 16, 2), dtype=stub_torch.int16, device="cuda:0"),
                stub_torch.zeros((1, 64, 4), dtype=stub_torch.uint16, device="cuda:0"),
            ):
                with pytest.raises(ValueError):
                    around_fixed(
                        _orig_fixed, backend, q64, kv_nv, bt, sl2,
                        bmm1_scale=1.0, bmm2_scale=1.0, window_left=-1, sinks=None,
                        q_len_per_req=64, kv_cache_sf=sf_nv, mask=bad_mask,
                    )
            assert fallback_calls == []

            # 4) _around_forward_extend: valid 3D tree mask survives on Global NVFP4;
            #    flattened 1D Eagle mask fails closed BEFORE mutating KV cache; q_len=128 tree fails closed!
            dispatched.clear()
            kv_stores.clear()
            q_flat = stub_torch.zeros((128, 32 * 128), dtype=stub_torch.bfloat16, device="cuda:0")
            q_flat.contiguous = lambda: q_flat
            q_flat.view = lambda *s: q64
            layer_global = types.SimpleNamespace(
                layer_id=0, sliding_window_size=-1, attn_type=_AttentionType.DECODER,
                tp_q_head_num=32, head_dim=128, scaling=1.0,
            )
            fmode = types.SimpleNamespace(is_target_verify=lambda: True, is_draft_extend_v2=lambda: False)
            backend.forward_metadata = types.SimpleNamespace(
                max_seq_len_q=64, is_ragged_verify=False,
                cache_seqlens_int32=sl2, swa_out_cache_loc=None,
            )

            # 4a) 1D flattened Eagle mask MUST fail closed with ValueError and zero KV store!
            eagle_1d = stub_torch.zeros((2 * 65 * 64,), dtype=stub_torch.bool, device="cuda:0")
            fb_1d = types.SimpleNamespace(
                forward_mode=fmode,
                spec_info=types.SimpleNamespace(custom_mask=eagle_1d),
            )
            with pytest.raises(ValueError):
                around_extend(_orig_extend, backend, q_flat, q_flat, q_flat, layer_global, fb_1d)
            assert kv_stores == []
            assert fallback_calls == []

            # 4b) Valid 3D local tree mask dispatches NV with custom_mask intact!
            fb_3d = types.SimpleNamespace(
                forward_mode=fmode,
                spec_info=types.SimpleNamespace(custom_mask=tree_bool),
            )
            q64.view = lambda *s: q_flat
            around_extend(_orig_extend, backend, q_flat, q_flat, q_flat, layer_global, fb_3d)
            assert len(kv_stores) == 1
            assert dispatched[-1][0] == "NV" and dispatched[-1][2].shape == (2, 64, 64)

            # 4c) Custom tree mask at q_len=128 (> 64) fails closed with RuntimeError!
            backend.forward_metadata.max_seq_len_q = 128
            with pytest.raises(RuntimeError, match="> 64"):
                around_extend(_orig_extend, backend, q_flat, q_flat, q_flat, layer_global, fb_3d)
            assert fallback_calls == []

            # 4d) Exercise TRTLLMHAAttnBackend._get_xqa_causal_mask / _slice_xqa_mask / _resolve_native_custom_mask
            #     directly via AST-extracted method bodies (verifies P1 #2, #3, #4 runtime guards!).
            import ast

            trt_ast = ast.parse((OVERLAY_DIR / "trtllm_mha_backend.py").read_text(encoding="utf-8"))
            trt_cls = next(
                n for n in trt_ast.body if isinstance(n, ast.ClassDef) and n.name == "TRTLLMHAAttnBackend"
            )
            wanted = {
                "_get_xqa_causal_mask",
                "_default_xqa_causal_masks",
                "_is_default_xqa_causal_mask",
                "_resolve_native_custom_mask",
                "_slice_xqa_mask",
            }
            ns: Dict[str, Any] = {"torch": stub_torch, "Optional": Optional}
            for node in trt_cls.body:
                if isinstance(node, ast.FunctionDef) and node.name in wanted:
                    mod_ast = ast.Module(body=[node], type_ignores=[])
                    exec(compile(mod_ast, "trtllm_mha_backend.py", "exec"), ns)

            class _MaskHost:
                is_xqa_impl = True
                device = "cuda:0"
                speculative_num_draft_tokens = 16
                _xqa_spec_dec_mask = default_16
                _xqa_spec_dec_masks = {16: default_16, 64: default_64, 128: default_128}
                _xqa_spec_dec_max_bs = 49
                _sm120_nvfp4_attn_mod = nvfp4_attn_mod
                _get_xqa_causal_mask = ns["_get_xqa_causal_mask"]
                _default_xqa_causal_masks = ns["_default_xqa_causal_masks"]
                _is_default_xqa_causal_mask = ns["_is_default_xqa_causal_mask"]
                _resolve_native_custom_mask = ns["_resolve_native_custom_mask"]
                _slice_xqa_mask = ns["_slice_xqa_mask"]

            host = _MaskHost()
            # P1 #3: Passing a 49-row mask with bs=50 MUST fail closed (no silent truncation!).
            with pytest.raises(RuntimeError, match="batch capacity"):
                host._slice_xqa_mask(default_128, bs=50, q_len=128, window_left=-1)
            # P1 #3: Passing a 49-row mask with bs=49 succeeds and returns exact shape.
            ok_slice = host._slice_xqa_mask(default_128, bs=49, q_len=128, window_left=-1)
            assert ok_slice.shape == (49, 128, 8)
            # P1 (XQA exact stride & contiguity): padded words_per_row and non-contiguous views MUST fail closed!
            padded_u16 = stub_torch.zeros((2, 16, 4), dtype=stub_torch.uint16, device="cuda:0")
            with pytest.raises(ValueError, match="exact required"):
                host._slice_xqa_mask(padded_u16, bs=2, q_len=16, window_left=-1)
            noncontig_u16 = _FakeTensor((2, 16, 2), stub_torch.uint16, _FakeDevice("cuda:0"), contiguous=False)
            with pytest.raises(ValueError, match="contiguous"):
                host._slice_xqa_mask(noncontig_u16, bs=2, q_len=16, window_left=-1)
            # P0/P1: Non-default custom tree mask to XQA on SWA (window_left >= 0) MUST fail closed!
            with pytest.raises(RuntimeError, match="sliding-window"):
                host._slice_xqa_mask(tree_u16, bs=2, q_len=64, window_left=2047)
            # P1 #2: Direct native fallback validator rejects float16 and mismatched masks!
            with pytest.raises(ValueError, match="uint16/int16"):
                host._resolve_native_custom_mask(
                    stub_torch.zeros((2, 64, 4), dtype=stub_torch.float16, device="cuda:0"),
                    bs=2,
                    q_len=64,
                )
            # P1 #4: Cache miss during active CUDA graph capture MUST raise RuntimeError!
            stub_torch.cuda.is_available = lambda: True
            stub_torch.cuda.is_current_stream_capturing = lambda: True
            with pytest.raises(RuntimeError, match="CUDA graph capture"):
                host._get_xqa_causal_mask(256, min_bs=1)
            with pytest.raises(RuntimeError, match="CUDA graph capture"):
                host._get_xqa_causal_mask(128, min_bs=50)
            # Cache hit during capture succeeds cleanly!
            assert host._get_xqa_causal_mask(128, min_bs=49) is default_128

            # P1 (CUDA-graph lifetime): eager mask growth retires old tensor so its address stays alive!
            import gc as _gc
            import weakref as _weakref

            old_128_ref = _weakref.ref(default_128)
            stub_torch.cuda.is_current_stream_capturing = lambda: False

            class _ArangeStub:
                def __init__(self, n: int):
                    self._n = n
                def __getitem__(self, idx):
                    return self
                def __add__(self, other):
                    return self
                def __sub__(self, other):
                    return self
                def __rmul__(self, other):
                    return self
                def __rlshift__(self, other):
                    return self
                def clamp(self, lo, hi):
                    return self
                def to(self, dt_or_dev):
                    return self
                def unsqueeze(self, dim):
                    return self
                def expand(self, bs, *rest):
                    return _FakeTensor((bs, 128, 8), stub_torch.uint16, _FakeDevice("cuda:0"), True)

            stub_torch.arange = lambda n, dtype=None: _ArangeStub(n)
            _FakeTensor.to = lambda self, dev: self
            host._xqa_retired_spec_dec_masks = []
            grown = host._get_xqa_causal_mask(128, min_bs=50)
            assert grown.shape == (50, 128, 8)
            assert default_128 in host._xqa_retired_spec_dec_masks
            assert host._is_default_xqa_causal_mask(default_128) is True
            del default_128
            _gc.collect()
            assert old_128_ref() is not None, "Old captured mask was freed after eager growth!"
        finally:
            sys.modules.pop("blackwell_nvfp4.integrations.sglang.attn_hooks", None)
            if saved_nvfp4_mod is not None:
                sys.modules["blackwell_nvfp4.ops.nvfp4_attn"] = saved_nvfp4_mod
            else:
                sys.modules.pop("blackwell_nvfp4.ops.nvfp4_attn", None)
            for k in extra_mods:
                if k == "blackwell_nvfp4.ops.nvfp4_attn":
                    continue
                if k in saved_extra:
                    sys.modules[k] = saved_extra[k]
                else:
                    sys.modules.pop(k, None)
            if hasattr(_FakeTensor, "to"):
                delattr(_FakeTensor, "to")

    # 5) Static & structural contract checks on trtllm_mha_backend.py, spec_info.py, muse_hybrid_spec.py,
    #    nvfp4_attn_ops.cu, and scripts/serve.sh for Astra P0/P1/P2 invariants.
    trtllm_src = trtllm_path.read_text(encoding="utf-8")
    spec_src = spec_path.read_text(encoding="utf-8")
    hybrid_src = hybrid_path.read_text(encoding="utf-8")
    ops_cu = ops_cu_path.read_text(encoding="utf-8")
    serve_sh = serve_sh_path.read_text(encoding="utf-8")

    # P0 #1 & Split-batch: trtllm_mha_backend.py validates spec_info.custom_mask BEFORE KV store,
    # disables split-batch for non-default masks, and hybrid disables stage1/Eagle Tier-A in decode mode.
    fe_src = trtllm_src[trtllm_src.index("def forward_extend(") :]
    assert "spec_custom_mask = (" in fe_src
    assert fe_src.index("spec_custom_mask = (") < fe_src.index("self.kv_layers.layer(layer.layer_id).store(")
    assert "has_custom_non_default_mask =" in trtllm_src
    assert "TRTLLMHAAttnBackend decode-mode target_verify does not" in trtllm_src
    assert 'self._decode_spec_attn_mode = spec_attn_mode == "decode"' in hybrid_src
    assert "if self._decode_spec_attn_mode:" in hybrid_src
    assert "if self.stage1_tree:" in hybrid_src

    # P1 #2: C++ rejects float16/bfloat16 masks (requires kUInt16 or kShort).
    assert ops_cu.count("cm.scalar_type() == at::kUInt16 || cm.scalar_type() == at::kShort") == 2

    # P1 #3 & #4: trtllm_mha_backend preallocates (32, 48, 64, 128, 256, 512), retires grown masks,
    # enforces exact XQA stride + contiguity, checks capture miss, and bounds-checks bs.
    assert "for _stage0_q in (32, 48, 64, 128, 256, 512):" in trtllm_src
    assert "_xqa_retired_spec_dec_masks" in trtllm_src
    assert "!= exact required" in trtllm_src
    assert "XQA causal mask cache miss during CUDA graph capture" in trtllm_src
    assert "XQA mask batch capacity" in trtllm_src
    assert "FlashInfer XQA does not support custom tree masks on sliding-window layers" in trtllm_src

    # P1 #5: Unified 512 max verify default across spec_info.py and muse_hybrid_spec.py.
    assert 'os.environ.get("MUSE_TURBO_MAX_VERIFY_TOKENS", "512")' in spec_src
    assert 'os.environ.get("MUSE_TURBO_MAX_VERIFY_TOKENS", "512")' in hybrid_src

    # 6) Direct runtime check of _run_fixed_q_len_decode split-batch guard (P0) and
    #    MuseHybridSpecController.try_hybrid_decode decode-mode Tier-A routing (P1).
    import ast as _ast

    with _patched_torch_and_sglang(use_stub_torch=True) as stub_torch:
        trt_ast = _ast.parse(trtllm_src)
        trt_cls = next(
            n for n in trt_ast.body if isinstance(n, _ast.ClassDef) and n.name == "TRTLLMHAAttnBackend"
        )
        run_ns: Dict[str, Any] = {
            "torch": stub_torch,
            "Optional": Optional,
            "_XQA_SEMAPHORE_BYTES": 0,
            "flashinfer": types.SimpleNamespace(decode=types.SimpleNamespace()),
            "envs": types.SimpleNamespace(
                SGLANG_SKIP_SOFTMAX_DECODE_THRESHOLD_SCALE_FACTOR=types.SimpleNamespace(get=lambda: 0.0)
            ),
        }
        for node in trt_cls.body:
            if isinstance(node, _ast.FunctionDef) and node.name in {
                "_default_xqa_causal_masks",
                "_is_default_xqa_causal_mask",
                "_resolve_native_custom_mask",
                "_slice_xqa_mask",
                "_run_fixed_q_len_decode",
            }:
                exec(compile(_ast.Module(body=[node], type_ignores=[]), "trtllm_mha_backend.py", "exec"), run_ns)

        seen_nv: List[Tuple[Tuple[int, ...], Tuple[int, ...]]] = []

        class _SplitHost:
            is_xqa_impl = True
            q_data_type = stub_torch.bfloat16
            decode_seq_len_splits = 2
            decode_split_hoist = False
            max_kv_len = 256
            workspace_buffer = stub_torch.zeros((64,), dtype=stub_torch.uint8, device="cuda:0")
            _multi_ctas_kv_counter_buffer = None
            _xqa_spec_dec_mask = None
            _xqa_spec_dec_masks: Dict[int, Any] = {}
            _xqa_retired_spec_dec_masks: List[Any] = []
            _sm120_nvfp4_attn_fp8_tc = False
            _sm120_bf16_swa_attn = True
            _sm120_nvfp4_attn_mod = types.SimpleNamespace(
                can_run_nvfp4_nope_attn=lambda *a, **k: True,
                nvfp4_nope_attn=lambda q, kv, bt, sl, *, custom_mask=None, **kw: (
                    seen_nv.append((sl.shape, custom_mask.shape)),
                    stub_torch.zeros(q.shape, dtype=stub_torch.bfloat16, device="cuda:0"),
                )[1],
            )
            _default_xqa_causal_masks = run_ns["_default_xqa_causal_masks"]
            _is_default_xqa_causal_mask = run_ns["_is_default_xqa_causal_mask"]
            _resolve_native_custom_mask = run_ns["_resolve_native_custom_mask"]
            _slice_xqa_mask = run_ns["_slice_xqa_mask"]
            _run_fixed_q_len_decode = run_ns["_run_fixed_q_len_decode"]

            def _full_attn_kv_split_scope(self, **kw):
                return _null_cm()

        # If split-batch were NOT disabled, torch.argsort (not on stub_torch) would be called
        # and each group would have sl.shape == (1,). With the fix, num_splits == 1 -> single call (2,).
        q_split = stub_torch.zeros((32, 32, 128), dtype=stub_torch.bfloat16, device="cuda:0")
        kv_split = (
            stub_torch.zeros((4, 2, 16, 64), dtype=stub_torch.uint8, device="cuda:0"),
            stub_torch.zeros((4, 2, 16, 64), dtype=stub_torch.uint8, device="cuda:0"),
        )
        sf_split = (
            stub_torch.zeros((4, 2, 16, 8), dtype=stub_torch.uint8, device="cuda:0"),
            stub_torch.zeros((4, 2, 16, 8), dtype=stub_torch.uint8, device="cuda:0"),
        )
        bt_split = stub_torch.zeros((2, 4), dtype=stub_torch.int32, device="cuda:0")
        sl_split = stub_torch.zeros((2,), dtype=stub_torch.int32, device="cuda:0")
        m_split = stub_torch.zeros((2, 16, 2), dtype=stub_torch.uint16, device="cuda:0")
        _SplitHost()._run_fixed_q_len_decode(
            q_split, kv_split, bt_split, sl_split,
            bmm1_scale=1.0, bmm2_scale=1.0, window_left=-1, sinks=None,
            q_len_per_req=16, kv_cache_sf=sf_split, mask=m_split,
        )
        assert seen_nv == [((2,), (2, 16, 2))], f"Expected unsplit custom-mask dispatch, got {seen_nv}"

        # Verify MuseHybridSpecController.try_hybrid_decode in decode mode:
        #   - bs=1 Tier A without K=64 graph routes to _run_linear_stage0 (NEVER Eagle 1D mask)
        #   - bs=2 all_tier_a=True falls back cleanly to None (stock K=16, NEVER Eagle 1D mask)
        hyb_ast = _ast.parse(hybrid_src)
        hyb_cls = next(
            n for n in hyb_ast.body if isinstance(n, _ast.ClassDef) and n.name == "MuseHybridSpecController"
        )
        hyb_ns: Dict[str, Any] = {"torch": stub_torch, "Optional": Optional, "Any": Any, "Tuple": Tuple}
        for node in hyb_cls.body:
            if isinstance(node, _ast.FunctionDef) and node.name == "try_hybrid_decode":
                exec(compile(_ast.Module(body=[node], type_ignores=[]), "muse_hybrid_spec.py", "exec"), hyb_ns)

        class _Scalar:
            def __init__(self, v: int):
                self._v = v
            def item(self) -> int:
                return self._v

        class _SeqLens:
            def __init__(self, vals: List[int]):
                self._vals = vals
            def __len__(self) -> int:
                return len(self._vals)
            def to(self, *a, **k):
                return self
            def __getitem__(self, i: int):
                return _Scalar(self._vals[i])
            def tolist(self):
                return list(self._vals)

        class _HybridHost:
            worker = types.SimpleNamespace(_verify_planner=None, _need_mamba_verify_commit=False)
            stage0_suffix = True
            stage1_tree = False
            _decode_spec_attn_mode = True
            tier_c_k128 = False
            mega_k = 512
            tree_v = 64
            max_bs = 2
            device = "cuda:0"
            linear_graph_runners: Dict[int, Any] = {}
            tree_builder = object()
            tree_graph_runner = None
            _profile_steps = 0
            try_hybrid_decode = hyb_ns["try_hybrid_decode"]

            def __init__(self):
                self._step_counters = {"fallback": 0, "tier_a": 0}
                self.linear_calls: List[Tuple[str, int]] = []

            def _resolve_prefix_lens_cpu(self, batch, draft_input, prefix_lens):
                return _SeqLens([128] * len(batch.seq_lens)), 128 * len(batch.seq_lens)

            def _sync_and_query_suffix(self, batch):
                bs = len(batch.seq_lens)
                return ([True] * bs, [12] * bs, [[1] * 60 for _ in range(bs)], [0] * bs, [2] * bs)

            def _is_tier_a_eligible(self, ml, cl, cd, st):
                return True

            def _run_linear_stage0(self, *, mode_name, verify_k, **kw):
                self.linear_calls.append((mode_name, verify_k))
                return ("LINEAR_STAGE0", verify_k)

        def _make_batch(bs: int):
            return types.SimpleNamespace(
                seq_lens=_SeqLens([128] * bs),
                sampling_info=types.SimpleNamespace(facts=types.SimpleNamespace(watermark=False)),
                return_logprob=False,
                hisparse_coordinator=None,
                reqs=[],
            )

        hh1 = _HybridHost()
        di1 = types.SimpleNamespace(verified_id=_SeqLens([1]), bonus_tokens=_SeqLens([1]))
        res1 = hh1.try_hybrid_decode(_make_batch(1), di1, lambda *a: None)
        assert res1 == ("LINEAR_STAGE0", 64) and hh1.linear_calls == [("tier_a", 64)]

        hh2 = _HybridHost()
        di2 = types.SimpleNamespace(verified_id=_SeqLens([1, 2]), bonus_tokens=_SeqLens([1, 2]))
        res2 = hh2.try_hybrid_decode(_make_batch(2), di2, lambda *a: None)
        assert res2 is None and hh2._step_counters["fallback"] == 1

    # P2 #7: serve.sh muse-capacity GPU-specific 32 GB vs 96 GB defaults.
    assert 'CAPACITY_MAX_TOTAL_TOKENS="${MUSE_CAPACITY_MAX_TOTAL_TOKENS:-131072}"' in serve_sh
    assert 'elif [ "${PRESET}" = "muse-capacity" ]; then' in serve_sh
    assert '--swa-full-tokens-ratio "${MUSE_SWA_FULL_TOKENS_RATIO:-0.25}"' in serve_sh
    assert "--enable-vision" in serve_sh


# ---------------------------------------------------------------------------
# 5. P2: Zero em-dash hygiene across all Phase 7 owned files
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "rel_path",
    [
        "sglang_overlays/python/muse_sm120_t4a.py",
        "python/blackwell_nvfp4/integrations/sglang/linear_hooks.py",
        "python/blackwell_nvfp4/integrations/sglang/attn_hooks.py",
        "csrc/sm120_nvfp4_swapab.cuh",
        "csrc/bindings/nvfp4_attn_ops.cu",
        "csrc/kernels/sm120_nvfp4_nope_attn.cuh",
        "python/blackwell_nvfp4/workspace.py",
        "python/blackwell_nvfp4/ops/nvfp4_attn.py",
        "scripts/serve.sh",
        "Dockerfile",
        "sglang_overlays/python/trtllm_mha_backend.py",
        "sglang_overlays/python/muse_hybrid_spec.py",
        "sglang_overlays/python/spec_info.py",
        "tests/test_contract_guards.py",
    ],
)
def test_p2_zero_em_dashes(rel_path: str):
    content = _read_repo_text(REPO_ROOT / rel_path)
    assert "\u2014" not in content, f"Found U+2014 em dash in {rel_path}"
