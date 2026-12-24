"""CUDA 13.4+ Native cuBLASLt NVFP4 (M > 128 and Prefill) and SwiGLU -> NVFP4 Swizzled Ops."""

from __future__ import annotations

from typing import Iterable, List, Optional, Tuple, Union

try:
    import torch
except ImportError:  # pragma: no cover - CPU-only developer host without torch
    torch = None  # type: ignore[assignment]


def _is_fake_tensor(t: object) -> bool:
    if torch is None:
        return False
    try:
        from torch._subclasses.fake_tensor import FakeTensor

        return isinstance(t, FakeTensor)
    except Exception:
        return False


def sf_offset_128x4(row: int, group: int, k_sf_pad: int) -> int:
    """Compute byte offset in NVIDIA 128x4 swizzled NVFP4 scale-factor layout."""
    block_n = row >> 7
    block_k = group >> 2
    r_mod32 = row & 31
    r_div32 = (row >> 5) & 3
    g_mod4 = group & 3
    return (
        block_n * (128 * k_sf_pad)
        + (block_k << 9)
        + (r_mod32 << 4)
        + (r_div32 << 2)
        + g_mod4
    )


def swizzled_sf_shape(rows: int, k_elems: int) -> Tuple[int, int]:
    """Return `(rows_pad_128, k_sf_pad_4)` shape for 128x4 swizzled NVFP4 scale tensors."""
    rows_pad = ((int(rows) + 127) // 128) * 128
    k_sf_pad = (((int(k_elems) // 16) + 3) // 4) * 4
    return rows_pad, k_sf_pad


def _register_cublaslt_nvfp4_fakes() -> None:
    if torch is None:
        return
    ns = getattr(torch.ops, "blackwell_nvfp4", None)
    if ns is None:
        return

    if hasattr(ns, "cublaslt_nvfp4_gemm"):

        @torch.library.register_fake("blackwell_nvfp4::cublaslt_nvfp4_gemm")
        def _fake_cublaslt_nvfp4_gemm(
            act_fp4: "torch.Tensor",
            act_sf: "torch.Tensor",
            w_fp4: "torch.Tensor",
            w_sf: "torch.Tensor",
            alpha: "torch.Tensor",
            out: "torch.Tensor",
        ) -> None:
            return None

    if hasattr(ns, "swiglu_to_nvfp4_swizzled"):

        @torch.library.register_fake("blackwell_nvfp4::swiglu_to_nvfp4_swizzled")
        def _fake_swiglu_to_nvfp4_swizzled(
            gate_up: "torch.Tensor",
            scale_inv: "torch.Tensor",
            out_fp4: "torch.Tensor",
            out_sf: "torch.Tensor",
        ) -> None:
            return None

    if hasattr(ns, "fused_postnorm_add_rmsnorm_fp4_quant"):

        @torch.library.register_fake("blackwell_nvfp4::fused_postnorm_add_rmsnorm_fp4_quant")
        def _fake_fused_postnorm_add_rmsnorm_fp4_quant(
            x: "torch.Tensor",
            post_norm_w: "torch.Tensor",
            post_eps: float,
            residual: "torch.Tensor",
            pre_norm_w: "torch.Tensor",
            pre_eps: float,
            scale_inv: "torch.Tensor",
            residual_out: "torch.Tensor",
            out_fp4: "torch.Tensor",
            out_sf: "torch.Tensor",
        ) -> None:
            return None

    if hasattr(ns, "fused_postnorm_add"):

        @torch.library.register_fake("blackwell_nvfp4::fused_postnorm_add")
        def _fake_fused_postnorm_add(
            x: "torch.Tensor",
            post_norm_w: "torch.Tensor",
            post_eps: float,
            residual: "torch.Tensor",
            out: "torch.Tensor",
        ) -> None:
            return None

    if hasattr(ns, "fused_postnorm_add_rmsnorm_dyn_fp4_quant"):

        @torch.library.register_fake("blackwell_nvfp4::fused_postnorm_add_rmsnorm_dyn_fp4_quant")
        def _fake_fused_postnorm_add_rmsnorm_dyn_fp4_quant(
            x_inout: "torch.Tensor",
            post_norm_w: "torch.Tensor",
            post_eps: float,
            residual: "torch.Tensor",
            next_norm_w: "torch.Tensor",
            next_eps: float,
            next_w_global_scale: "torch.Tensor",
            residual_out: "torch.Tensor",
            next_fp4: "torch.Tensor",
            next_sf: "torch.Tensor",
            next_alpha: "torch.Tensor",
        ) -> None:
            return None

    if hasattr(ns, "fused_sigmoid_mul_dyn_fp4_quant"):

        @torch.library.register_fake("blackwell_nvfp4::fused_sigmoid_mul_dyn_fp4_quant")
        def _fake_fused_sigmoid_mul_dyn_fp4_quant(
            attn_out_inout: "torch.Tensor",
            gate: "torch.Tensor",
            w_global_scale: "torch.Tensor",
            out_fp4: "torch.Tensor",
            out_sf: "torch.Tensor",
            out_alpha: "torch.Tensor",
        ) -> None:
            return None

        @torch.library.register_fake("blackwell_nvfp4::nvfp4_embedding_gather")
        def _fake_nvfp4_embedding_gather(
            indices: "torch.Tensor",
            weight: "torch.Tensor",
            weight_scale: "torch.Tensor",
            weight_scale_2: "torch.Tensor",
            out: "torch.Tensor",
        ) -> None:
            return None


_register_cublaslt_nvfp4_fakes()


def _resolve_device_index(device: Optional[Union[str, int, "torch.device"]] = None) -> int:
    assert torch is not None
    if device is None:
        return int(torch.cuda.current_device())
    if isinstance(device, int):
        return device
    dev = torch.device(device)
    return int(dev.index) if dev.index is not None else int(torch.cuda.current_device())


def cublaslt_nvfp4_warmup(
    device: Optional[Union[str, int, "torch.device"]] = None,
    *,
    warmup_shapes: Optional[Iterable[Tuple[int, int, int]]] = None,
) -> None:
    """Pre-initialize cuBLASLt handle, 32 MB workspace, and device beta=0 outside graph capture.

    Optionally pre-warms `(M, N, K)` heuristic plans via `cublaslt_nvfp4_prewarm_shapes`
    without allocating activation/weight tensors.
    """
    if torch is None or not torch.cuda.is_available():
        return
    op_ns = getattr(torch.ops, "blackwell_nvfp4", None)
    fn = getattr(op_ns, "cublaslt_nvfp4_warmup", None)
    if fn is not None:
        fn(_resolve_device_index(device))
    if warmup_shapes is not None:
        cublaslt_nvfp4_prewarm_shapes(device, warmup_shapes)


def cublaslt_nvfp4_prewarm_shapes(
    device: Optional[Union[str, int, "torch.device"]] = None,
    shapes: Iterable[Tuple[int, int, int]] = (),
) -> int:
    """Pre-warm cuBLASLt NVFP4 heuristic cache for `(M, N, K)` shapes without tensor allocation.

    Calls `cublasLtMatmulAlgoGetHeuristic` directly in C++ and caches results in the
    per-device thread-safe `algo_cache`, eliminating the cold first-chunk JIT tax.
    Returns the total count of ready cached shapes (cache hits + newly cached),
    0 if no valid shapes were provided, or -1 if unavailable or currently capturing.
    """
    if torch is None or not torch.cuda.is_available():
        return -1
    op_ns = getattr(torch.ops, "blackwell_nvfp4", None)
    fn = getattr(op_ns, "cublaslt_nvfp4_prewarm_shapes", None)
    if fn is None:
        return -1
    ms: List[int] = []
    ns: List[int] = []
    ks: List[int] = []
    seen = set()
    for shape in shapes:
        m, n, k = int(shape[0]), int(shape[1]), int(shape[2])
        if m < 1 or n < 16 or (n % 16) != 0 or k < 64 or (k % 64) != 0:
            continue
        key = (m, n, k)
        if key in seen:
            continue
        seen.add(key)
        ms.append(m)
        ns.append(n)
        ks.append(k)
    if not ms:
        return 0
    return int(fn(_resolve_device_index(device), ms, ns, ks))


def bf16_to_fp4_dynamic_quant(
    x: "torch.Tensor",
    w_global_scale: "torch.Tensor",
    *,
    out_fp4: Optional["torch.Tensor"] = None,
    out_sf: Optional["torch.Tensor"] = None,
    out_alpha: Optional["torch.Tensor"] = None,
) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
    """Run PDL-chained dynamic-AMAX BF16 -> 128x4 swizzled NVFP4 quantization (zero memset)."""
    if torch is None:
        raise RuntimeError("PyTorch is required for bf16_to_fp4_dynamic_quant")
    x_c = x if x.is_contiguous() else x.contiguous()
    w_gs = w_global_scale if w_global_scale.is_contiguous() else w_global_scale.contiguous()
    m, k = int(x_c.shape[0]), int(x_c.shape[1])
    if out_fp4 is None:
        out_fp4 = torch.empty((m, k // 2), dtype=torch.uint8, device=x_c.device)
    if out_sf is None:
        m_pad, k_sf_pad = swizzled_sf_shape(m, k)
        out_sf = torch.empty((m_pad, k_sf_pad), dtype=torch.uint8, device=x_c.device)
    if out_alpha is None:
        out_alpha = torch.empty((1,), dtype=torch.float32, device=x_c.device)
    torch.ops.blackwell_nvfp4.bf16_to_fp4_dynamic_quant(x_c, w_gs, out_fp4, out_sf, out_alpha)
    return out_fp4, out_sf, out_alpha


def can_run_cublaslt_nvfp4_gemm(
    act_fp4: "torch.Tensor",
    act_sf: "torch.Tensor",
    w_fp4: "torch.Tensor",
    w_sf: "torch.Tensor",
    *,
    min_m: int = 1,
) -> bool:
    """Validate eligibility for native CUDA 13.4+ cuBLASLt NVFP4 GEMM (prefill & M > 128)."""
    if torch is None:
        return False
    for t in (act_fp4, act_sf, w_fp4, w_sf):
        if not isinstance(t, torch.Tensor) or not t.is_cuda or not t.is_contiguous():
            return False
        if t.element_size() != 1:
            return False
    if act_fp4.ndim != 2 or w_fp4.ndim != 2:
        return False
    m = int(act_fp4.shape[0])
    k = int(act_fp4.shape[1]) * 2
    n = int(w_fp4.shape[0])
    if m < int(min_m) or n < 16 or (n % 16) != 0 or k < 64 or (k % 64) != 0:
        return False
    if int(w_fp4.shape[1]) != k // 2:
        return False
    m_pad, k_sf_pad = swizzled_sf_shape(m, k)
    n_pad, _ = swizzled_sf_shape(n, k)
    if act_sf.numel() < m_pad * k_sf_pad or w_sf.numel() < n_pad * k_sf_pad:
        return False
    op_ns = getattr(torch.ops, "blackwell_nvfp4", None)
    return op_ns is not None and hasattr(op_ns, "cublaslt_nvfp4_gemm")


def can_run_swiglu_to_nvfp4_swizzled(gate_up: "torch.Tensor") -> bool:
    """Validate eligibility for fused SwiGLU -> 128x4 swizzled NVFP4 quantization."""
    if torch is None or not isinstance(gate_up, torch.Tensor):
        return False
    if gate_up.ndim != 2 or gate_up.dtype != torch.bfloat16 or not gate_up.is_cuda:
        return False
    m, two_i = int(gate_up.shape[0]), int(gate_up.shape[1])
    if m < 1 or two_i < 128 or (two_i % 128) != 0:
        return False
    op_ns = getattr(torch.ops, "blackwell_nvfp4", None)
    return op_ns is not None and hasattr(op_ns, "swiglu_to_nvfp4_swizzled")


def cublaslt_nvfp4_gemm(
    act_fp4: "torch.Tensor",
    act_sf: "torch.Tensor",
    w_fp4: "torch.Tensor",
    w_sf: "torch.Tensor",
    alpha: "torch.Tensor",
    *,
    out: Optional["torch.Tensor"] = None,
) -> "torch.Tensor":
    """Run native CUDA 13.4+ cuBLASLt block-scaled NVFP4 GEMM (`M >= 1`, optimal for `M > 128`)."""
    if torch is None:
        raise RuntimeError("PyTorch is required for cublaslt_nvfp4_gemm")
    m = int(act_fp4.shape[0])
    n = int(w_fp4.shape[0])
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=act_fp4.device)
    torch.ops.blackwell_nvfp4.cublaslt_nvfp4_gemm(act_fp4, act_sf, w_fp4, w_sf, alpha, out)
    return out


def swiglu_to_nvfp4_swizzled(
    gate_up: "torch.Tensor",
    scale_inv: "torch.Tensor",
    *,
    out_fp4: Optional["torch.Tensor"] = None,
    out_sf: Optional["torch.Tensor"] = None,
) -> Tuple["torch.Tensor", "torch.Tensor"]:
    """Compute fused `SiLU(gate) * up` -> NVFP4 packed + 128x4 swizzled UE4M3 scales for any M >= 1."""
    if torch is None:
        raise RuntimeError("PyTorch is required for swiglu_to_nvfp4_swizzled")
    # Native C++ binding clones misaligned contiguous views; keep Python wrapper FakeTensor-safe.
    gu_c = gate_up if gate_up.is_contiguous() else gate_up.contiguous()
    m = int(gu_c.shape[0])
    i_dim = int(gu_c.shape[1]) // 2
    if out_fp4 is None:
        out_fp4 = torch.empty((m, i_dim // 2), dtype=torch.uint8, device=gu_c.device)
    if out_sf is None:
        m_pad, k_sf_pad = swizzled_sf_shape(m, i_dim)
        out_sf = torch.empty((m_pad, k_sf_pad), dtype=torch.uint8, device=gu_c.device)
    torch.ops.blackwell_nvfp4.swiglu_to_nvfp4_swizzled(gu_c, scale_inv, out_fp4, out_sf)
    return out_fp4, out_sf


def can_run_fused_postnorm_add_rmsnorm_fp4_quant(
    x: "torch.Tensor",
    post_norm_w: "torch.Tensor",
    residual: "torch.Tensor",
    pre_norm_w: "torch.Tensor",
) -> bool:
    """Validate eligibility for arbitrary-M fused PostNorm + ResAdd + PreNorm + NVFP4 Quant."""
    if torch is None:
        return False
    for t in (x, post_norm_w, residual, pre_norm_w):
        if not isinstance(t, torch.Tensor) or not t.is_cuda or t.dtype != torch.bfloat16:
            return False
    if x.ndim != 2 or residual.shape != x.shape:
        return False
    m, h = int(x.shape[0]), int(x.shape[1])
    if m < 1 or h < 64 or h > 8192 or (h % 64) != 0:
        return False
    if post_norm_w.shape != (h,) or pre_norm_w.shape != (h,):
        return False
    op_ns = getattr(torch.ops, "blackwell_nvfp4", None)
    return op_ns is not None and hasattr(op_ns, "fused_postnorm_add_rmsnorm_fp4_quant")


def fused_postnorm_add_rmsnorm_fp4_quant(
    x: "torch.Tensor",
    post_norm_w: "torch.Tensor",
    post_eps: float,
    residual: "torch.Tensor",
    pre_norm_w: "torch.Tensor",
    pre_eps: float,
    scale_inv: "torch.Tensor",
    *,
    residual_out: Optional["torch.Tensor"] = None,
    out_fp4: Optional["torch.Tensor"] = None,
    out_sf: Optional["torch.Tensor"] = None,
) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
    """Fused PostNorm(x) + residual -> residual_out -> RMSNorm -> 128x4 NVFP4 (zero memset)."""
    if torch is None:
        raise RuntimeError("PyTorch is required for fused_postnorm_add_rmsnorm_fp4_quant")
    x_c = x if x.is_contiguous() else x.contiguous()
    res_c = residual if residual.is_contiguous() else residual.contiguous()
    m, h = int(x_c.shape[0]), int(x_c.shape[1])
    if residual_out is None:
        residual_out = torch.empty_like(x_c)
    if out_fp4 is None:
        out_fp4 = torch.empty((m, h // 2), dtype=torch.uint8, device=x_c.device)
    if out_sf is None:
        m_pad, k_sf_pad = swizzled_sf_shape(m, h)
        out_sf = torch.empty((m_pad, k_sf_pad), dtype=torch.uint8, device=x_c.device)
    torch.ops.blackwell_nvfp4.fused_postnorm_add_rmsnorm_fp4_quant(
        x_c, post_norm_w, float(post_eps), res_c, pre_norm_w, float(pre_eps),
        scale_inv, residual_out, out_fp4, out_sf,
    )
    return residual_out, out_fp4, out_sf


def can_run_fused_postnorm_add(
    x: "torch.Tensor",
    post_norm_w: "torch.Tensor",
    residual: "torch.Tensor",
) -> bool:
    """Validate eligibility for arbitrary-M fused PostNorm + ResAdd."""
    if torch is None:
        return False
    for t in (x, post_norm_w, residual):
        if not isinstance(t, torch.Tensor) or not t.is_cuda or t.dtype != torch.bfloat16:
            return False
    if x.ndim != 2 or residual.shape != x.shape:
        return False
    m, h = int(x.shape[0]), int(x.shape[1])
    if m < 1 or h < 64 or h > 8192 or (h % 64) != 0 or post_norm_w.shape != (h,):
        return False
    op_ns = getattr(torch.ops, "blackwell_nvfp4", None)
    return op_ns is not None and hasattr(op_ns, "fused_postnorm_add")


def fused_postnorm_add(
    x: "torch.Tensor",
    post_norm_w: "torch.Tensor",
    post_eps: float,
    residual: "torch.Tensor",
    *,
    out: Optional["torch.Tensor"] = None,
) -> "torch.Tensor":
    """Fused `bf16(residual + bf16(RMSNorm(x, post_norm_w, post_eps)))` for arbitrary M >= 1."""
    if torch is None:
        raise RuntimeError("PyTorch is required for fused_postnorm_add")
    x_c = x if x.is_contiguous() else x.contiguous()
    res_c = residual if residual.is_contiguous() else residual.contiguous()
    if out is None:
        out = torch.empty_like(x_c)
    torch.ops.blackwell_nvfp4.fused_postnorm_add(x_c, post_norm_w, float(post_eps), res_c, out)
    return out


def can_run_fused_postnorm_add_rmsnorm_dyn_fp4_quant(
    x: "torch.Tensor",
    post_norm_w: "torch.Tensor",
    residual: "torch.Tensor",
    next_norm_w: "torch.Tensor",
    next_w_global_scale: "torch.Tensor",
) -> bool:
    """Validate eligibility for arbitrary-M inter-layer PostFFNNorm + ResAdd + NextInNorm + DynFP4."""
    if torch is None:
        return False
    for t in (x, post_norm_w, residual, next_norm_w):
        if not isinstance(t, torch.Tensor) or not t.is_cuda or t.dtype != torch.bfloat16:
            return False
    if (
        not isinstance(next_w_global_scale, torch.Tensor)
        or not next_w_global_scale.is_cuda
        or next_w_global_scale.numel() != 1
    ):
        return False
    if x.ndim != 2 or residual.shape != x.shape:
        return False
    m, h = int(x.shape[0]), int(x.shape[1])
    if m < 1 or h < 64 or h > 8192 or (h % 64) != 0:
        return False
    if post_norm_w.shape != (h,) or next_norm_w.shape != (h,):
        return False
    op_ns = getattr(torch.ops, "blackwell_nvfp4", None)
    return op_ns is not None and hasattr(op_ns, "fused_postnorm_add_rmsnorm_dyn_fp4_quant")


def fused_postnorm_add_rmsnorm_dyn_fp4_quant(
    x_inout: "torch.Tensor",
    post_norm_w: "torch.Tensor",
    post_eps: float,
    residual: "torch.Tensor",
    next_norm_w: "torch.Tensor",
    next_eps: float,
    next_w_global_scale: "torch.Tensor",
    *,
    residual_out: Optional["torch.Tensor"] = None,
    next_fp4: Optional["torch.Tensor"] = None,
    next_sf: Optional["torch.Tensor"] = None,
    next_alpha: Optional["torch.Tensor"] = None,
) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor", "torch.Tensor"]:
    """Inter-layer prefill fusion: PostFFNNorm + ResAdd + NextInNorm + Dynamic NVFP4 Quant.

    Overwrites `x_inout` transiently with `next_norm` (zero extra [M, H] BF16 allocation)
    and PDL-chains straight into dynamic NVFP4 quantization for the next layer's qkv_gate_proj.
    """
    if torch is None:
        raise RuntimeError("PyTorch is required for fused_postnorm_add_rmsnorm_dyn_fp4_quant")
    x_c = x_inout if x_inout.is_contiguous() else x_inout.contiguous()
    res_c = residual if residual.is_contiguous() else residual.contiguous()
    wgs_c = (
        next_w_global_scale
        if (
            next_w_global_scale.dtype == torch.float32
            and next_w_global_scale.numel() == 1
            and next_w_global_scale.is_contiguous()
        )
        else next_w_global_scale.reshape(1).to(torch.float32).contiguous()
    )
    m, h = int(x_c.shape[0]), int(x_c.shape[1])
    if residual_out is None:
        residual_out = torch.empty_like(x_c)
    if next_fp4 is None:
        next_fp4 = torch.empty((m, h // 2), dtype=torch.uint8, device=x_c.device)
    if next_sf is None:
        m_pad, k_sf_pad = swizzled_sf_shape(m, h)
        next_sf = torch.empty((m_pad, k_sf_pad), dtype=torch.uint8, device=x_c.device)
    if next_alpha is None:
        next_alpha = torch.empty((1,), dtype=torch.float32, device=x_c.device)
    torch.ops.blackwell_nvfp4.fused_postnorm_add_rmsnorm_dyn_fp4_quant(
        x_c, post_norm_w, float(post_eps), res_c, next_norm_w, float(next_eps),
        wgs_c, residual_out, next_fp4, next_sf, next_alpha,
    )
    if x_c is not x_inout:
        x_inout.copy_(x_c)
    return residual_out, next_fp4, next_sf, next_alpha


def can_run_fused_sigmoid_mul_dyn_fp4_quant(
    attn_out: "torch.Tensor",
    gate: "torch.Tensor",
    w_global_scale: "torch.Tensor",
) -> bool:
    """Validate eligibility for fused strided SigmoidMul + Dynamic-AMAX NVFP4 Quant."""
    if torch is None:
        return False
    if not (
        isinstance(attn_out, torch.Tensor)
        and isinstance(gate, torch.Tensor)
        and isinstance(w_global_scale, torch.Tensor)
    ):
        return False
    if attn_out.ndim != 2 or gate.ndim != 2 or attn_out.shape != gate.shape:
        return False
    if attn_out.dtype != torch.bfloat16 or gate.dtype != torch.bfloat16:
        return False
    if not (attn_out.is_cuda and gate.is_cuda and w_global_scale.is_cuda):
        return False
    if gate.stride(1) != 1 or gate.stride(0) < int(gate.shape[1]):
        return False
    m, k = int(attn_out.shape[0]), int(attn_out.shape[1])
    if m < 1 or k < 64 or (k % 64) != 0:
        return False
    if not _is_fake_tensor(attn_out):
        _adp = getattr(attn_out, "data_ptr", None)
        if _adp is not None:
            try:
                if (int(_adp()) & 15) != 0:
                    return False
            except RuntimeError:
                pass
    if w_global_scale.numel() != 1:
        return False
    op_ns = getattr(torch.ops, "blackwell_nvfp4", None)
    return op_ns is not None and hasattr(op_ns, "fused_sigmoid_mul_dyn_fp4_quant")


def fused_sigmoid_mul_dyn_fp4_quant(
    attn_out_inout: "torch.Tensor",
    gate: "torch.Tensor",
    w_global_scale: "torch.Tensor",
    *,
    out_fp4: Optional["torch.Tensor"] = None,
    out_sf: Optional["torch.Tensor"] = None,
    out_alpha: Optional["torch.Tensor"] = None,
) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
    """Compute in-place `attn_out *= sigmoid(gate)` (strided gate) + dynamic NVFP4 quant."""
    if torch is None:
        raise RuntimeError("PyTorch is required for fused_sigmoid_mul_dyn_fp4_quant")
    a_c = attn_out_inout if attn_out_inout.is_contiguous() else attn_out_inout.contiguous()
    wgs_c = (
        w_global_scale
        if (
            w_global_scale.dtype == torch.float32
            and w_global_scale.numel() == 1
            and w_global_scale.is_contiguous()
        )
        else w_global_scale.reshape(1).to(torch.float32).contiguous()
    )
    m, k = int(a_c.shape[0]), int(a_c.shape[1])
    if out_fp4 is None:
        out_fp4 = torch.empty((m, k // 2), dtype=torch.uint8, device=a_c.device)
    if out_sf is None:
        m_pad, k_sf_pad = swizzled_sf_shape(m, k)
        out_sf = torch.empty((m_pad, k_sf_pad), dtype=torch.uint8, device=a_c.device)
    if out_alpha is None:
        out_alpha = torch.empty((1,), dtype=torch.float32, device=a_c.device)
    torch.ops.blackwell_nvfp4.fused_sigmoid_mul_dyn_fp4_quant(
        a_c, gate, wgs_c, out_fp4, out_sf, out_alpha,
    )
    if a_c is not attn_out_inout:
        attn_out_inout.copy_(a_c)
    return out_fp4, out_sf, out_alpha


def can_run_nvfp4_embedding_gather(
    indices: "torch.Tensor",
    weight: "torch.Tensor",
    weight_scale: "torch.Tensor",
    weight_scale_2: "torch.Tensor",
    *,
    out_dtype=None,
) -> bool:
    """Validate eligibility for zero-alloc fused SM120 NVFP4 embedding gather."""
    if torch is None:
        return False
    if not (
        isinstance(indices, torch.Tensor)
        and isinstance(weight, torch.Tensor)
        and isinstance(weight_scale, torch.Tensor)
        and isinstance(weight_scale_2, torch.Tensor)
    ):
        return False
    if not (indices.is_cuda and weight.is_cuda and weight_scale.is_cuda and weight_scale_2.is_cuda):
        return False
    if indices.dtype not in (torch.int64, torch.int32):
        return False
    if weight.ndim != 2 or weight_scale.ndim != 2 or weight.element_size() != 1 or weight_scale.element_size() != 1:
        return False
    if not (weight.is_contiguous() and weight_scale.is_contiguous()):
        return False
    v, half = int(weight.shape[0]), int(weight.shape[1])
    h = half * 2
    if h < 16 or (h % 16) != 0 or tuple(weight_scale.shape) != (v, h // 16):
        return False
    if weight_scale_2.numel() != 1:
        return False
    if out_dtype is not None and out_dtype not in (torch.bfloat16, torch.float16):
        return False
    op_ns = getattr(torch.ops, "blackwell_nvfp4", None)
    return op_ns is not None and hasattr(op_ns, "nvfp4_embedding_gather")


def nvfp4_embedding_gather(
    indices: "torch.Tensor",
    weight: "torch.Tensor",
    weight_scale: "torch.Tensor",
    weight_scale_2: "torch.Tensor",
    *,
    out_dtype=None,
    out: Optional["torch.Tensor"] = None,
) -> "torch.Tensor":
    """Zero-alloc fused NVFP4 token embedding gather + E2M1x2/E4M3FN dequant -> BF16/FP16."""
    if torch is None:
        raise RuntimeError("PyTorch is required for nvfp4_embedding_gather")
    index_shape = indices.shape
    flat = indices.reshape(-1)
    flat_c = flat if flat.is_contiguous() else flat.contiguous()
    rows = int(flat_c.numel())
    hidden = int(weight.shape[1]) * 2
    dtype = out.dtype if out is not None else (out_dtype if out_dtype is not None else torch.bfloat16)
    out_2d = (
        out.view(rows, hidden)
        if out is not None
        else torch.empty((rows, hidden), dtype=dtype, device=weight.device)
    )
    if rows > 0:
        ws2 = (
            weight_scale_2
            if (weight_scale_2.dtype == torch.float32 and weight_scale_2.is_contiguous())
            else weight_scale_2.reshape(1).to(torch.float32).contiguous()
        )
        torch.ops.blackwell_nvfp4.nvfp4_embedding_gather(
            flat_c, weight, weight_scale, ws2, out_2d
        )
    return out_2d.view(*index_shape, hidden)
