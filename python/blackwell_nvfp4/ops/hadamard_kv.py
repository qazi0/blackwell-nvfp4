"""SM120a Hadamard-Rotated Asymmetric KV Compression: NVFP4-K (4.5b) + 2-bit Lloyd-Max V (2.125b).

Combined KV footprint: 3.3125 bits/elem (4.83x vs BF16, 1.36x vs NVFP4), strictly opt-in
via `BLACKWELL_NVFP4_HADAMARD_KV2V=1` (default OFF). Protects sharp NIAH softmax spikes
by keeping full 4.5-bit block-16 NVFP4 on K while rotating V into near-Gaussian
coordinates via a zero-SMEM 7-shuffle D=128 Walsh-Hadamard transform and quantizing V
with the exact 4-centroid symmetric N(0, 1) Lloyd-Max codebook + per-token FP16 RMS.
"""

from __future__ import annotations

import logging
import math
import os
import threading
from pathlib import Path
from typing import Optional, Tuple

import torch

from blackwell_nvfp4.ops.nvfp4_attn import get_nvfp4_attn_workspace

logger = logging.getLogger(__name__)

# Exact symmetric 4-centroid Lloyd-Max codebook for N(0, 1)
LLOYD_MAX_2BIT_CENTROIDS: Tuple[float, float, float, float] = (
    -1.5104176,
    -0.4527800,
    +0.4527800,
    +1.5104176,
)
LLOYD_MAX_2BIT_THRESHOLD: float = 0.9815988
BITS_PER_ELEM_K: float = 4.5
BITS_PER_ELEM_V: float = 2.125  # 2-bit codes + 16-bit FP16 sigma per 128 elems
BITS_PER_ELEM_COMBINED: float = 0.5 * (BITS_PER_ELEM_K + BITS_PER_ELEM_V)  # 3.3125

_LOCK = threading.Lock()
_LOADED = False
_LOAD_FAILED = False
_FAKE_REGISTERED = False


def hadamard_kv2v_enabled() -> bool:
    """Return True when opt-in Hadamard NVFP4-K / 2-bit Lloyd-Max V KV is enabled."""
    return os.environ.get("BLACKWELL_NVFP4_HADAMARD_KV2V", "0") == "1"


def _has_registered_op() -> bool:
    ns = getattr(torch.ops, "blackwell_nvfp4", None)
    return ns is not None and hasattr(ns, "hadamard_transform_d128")


def _register_fake_if_needed() -> None:
    global _FAKE_REGISTERED
    if _FAKE_REGISTERED or not _has_registered_op():
        return
    try:

        @torch.library.register_fake("blackwell_nvfp4::hadamard_transform_d128")
        def _fake_wht(
            x: torch.Tensor,
            signs: Optional[torch.Tensor],
            out: torch.Tensor,
            inverse: bool = False,
        ) -> None:
            torch._check(x.shape[-1] == 128, lambda: "head_dim must be 128")
            torch._check(out.shape == x.shape, lambda: "out matches x")

        @torch.library.register_fake("blackwell_nvfp4::hadamard_quantize_kv2v")
        def _fake_quant(
            k_in: torch.Tensor,
            v_in: torch.Tensor,
            signs: Optional[torch.Tensor],
            k_fp4_out: torch.Tensor,
            k_sf_out: torch.Tensor,
            v_q2_out: torch.Tensor,
            v_scale_out: torch.Tensor,
        ) -> None:
            torch._check(k_in.shape == v_in.shape and k_in.shape[-1] == 128, lambda: "D=128")

        @torch.library.register_fake("blackwell_nvfp4::hadamard_dequantize_v2")
        def _fake_dequant(
            v_q2: torch.Tensor,
            v_scale: torch.Tensor,
            signs: Optional[torch.Tensor],
            v_out: torch.Tensor,
            inverse_wht: bool = True,
        ) -> None:
            torch._check(v_q2.shape[-1] == 32 and v_out.shape[-1] == 128, lambda: "packed D=128")

        @torch.library.register_fake("blackwell_nvfp4::hadamard_kv2v_decode_attn")
        def _fake_decode(
            q: torch.Tensor,
            k_fp4: torch.Tensor,
            k_sf: torch.Tensor,
            v_q2: torch.Tensor,
            v_scale: torch.Tensor,
            signs: Optional[torch.Tensor],
            block_tables: torch.Tensor,
            seq_lens: torch.Tensor,
            workspace: torch.Tensor,
            out: torch.Tensor,
            q_len: int,
            page_size: int,
            is_hnd: bool,
            bmm1_scale: float,
            bmm2_scale: float,
            causal: bool,
            max_seq_len_hint: int = 0,
        ) -> None:
            torch._check(q.ndim == 3 and out.shape == q.shape, lambda: "out matches q")

        _FAKE_REGISTERED = True
    except RuntimeError:
        _FAKE_REGISTERED = True


def _find_csrc_root() -> Optional[Path]:
    candidates = [
        Path(__file__).resolve().parents[3] / "csrc",
        Path("/opt/blackwell-nvfp4/csrc"),
    ]
    env_root = os.environ.get("BLACKWELL_NVFP4_CSRC_DIR")
    if env_root:
        candidates.insert(0, Path(env_root))
    for p in candidates:
        if (p / "bindings" / "hadamard_kv_ops.cu").is_file() and (
            p / "kernels" / "sm120_hadamard_kv.cuh"
        ).is_file():
            return p
    return None


def ensure_hadamard_kv_loaded() -> bool:
    """Ensure `torch.ops.blackwell_nvfp4.hadamard_*` CUDA ops are loaded."""
    global _LOADED, _LOAD_FAILED
    if _LOADED and _has_registered_op():
        return True
    if _LOAD_FAILED:
        return False
    with _LOCK:
        if _has_registered_op():
            _register_fake_if_needed()
            _LOADED = True
            return True
        if _LOAD_FAILED:
            return False
        csrc = _find_csrc_root()
        if csrc is None:
            _LOAD_FAILED = True
            return False
        try:
            from torch.utils.cpp_extension import load

            build_dir = os.environ.get(
                "BLACKWELL_NVFP4_HADAMARD_BUILD_DIR",
                os.path.join(
                    os.path.expanduser("~"), ".cache", "blackwell_nvfp4", "hadamard_kv_ext"
                ),
            )
            os.makedirs(build_dir, exist_ok=True)
            load(
                name="blackwell_nvfp4_hadamard_kv_ext",
                sources=[str(csrc / "bindings" / "hadamard_kv_ops.cu")],
                extra_include_paths=[str(csrc), str(csrc / "common"), str(csrc / "kernels")],
                extra_cflags=["-O3", "-std=c++20"],
                extra_cuda_cflags=[
                    "-O3",
                    "-DNDEBUG",
                    "-std=c++20",
                    "-gencode=arch=compute_120a,code=sm_120a",
                    "--expt-relaxed-constexpr",
                    "--expt-extended-lambda",
                ],
                build_directory=build_dir,
                is_python_module=False,
                verbose=False,
            )
            _register_fake_if_needed()
            _LOADED = _has_registered_op()
            return _LOADED
        except Exception as exc:
            logger.warning("Failed to JIT-compile hadamard_kv_ops: %s", exc)
            _LOAD_FAILED = True
            return False


# -----------------------------------------------------------------------------
# Exact PyTorch Reference Implementations (CPU + CUDA, matches SM120a kernels)
# -----------------------------------------------------------------------------


def make_rademacher_signs(
    dim: int = 128,
    *,
    seed: int = 2026,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Deterministic +/-1.0 float32 Rademacher sign vector for Randomized Hadamard Transform."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    bits = torch.randint(0, 2, (dim,), generator=gen, dtype=torch.int64)
    signs = (bits * 2 - 1).to(torch.float32)
    return signs.to(device) if device is not None else signs


def hadamard_transform_d128_ref(
    x: torch.Tensor,
    *,
    signs: Optional[torch.Tensor] = None,
    inverse: bool = False,
) -> torch.Tensor:
    """Exact 7-stage normalized Walsh-Hadamard transform (D=128) matching `warp_wht_d128`."""
    if x.shape[-1] != 128:
        raise ValueError(f"Expected last dim 128, got {x.shape[-1]}")
    orig_dtype = x.dtype
    y = x.to(torch.float32)
    if signs is not None and not inverse:
        y = y * signs.to(device=y.device, dtype=torch.float32)

    # 7 exact butterfly stages (strides 1, 2, 4, 8, 16, 32, 64)
    for stage in range(7):
        stride = 1 << stage
        y_view = y.reshape(*y.shape[:-1], 128 // (2 * stride), 2, stride)
        a = y_view[..., 0, :]
        b = y_view[..., 1, :]
        y = torch.stack([a + b, a - b], dim=-2).reshape(*x.shape)

    y = y * (1.0 / math.sqrt(128.0))
    if signs is not None and inverse:
        y = y * signs.to(device=y.device, dtype=torch.float32)
    return y.to(orig_dtype)


def lloyd_max_2bit_quantize_ref(
    v_rot: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize rotated V `[..., 128]` into packed 2-bit Lloyd-Max `[..., 32]` uint8 + FP16 RMS."""
    if v_rot.shape[-1] != 128:
        raise ValueError(f"Expected last dim 128, got {v_rot.shape[-1]}")
    vf = v_rot.to(torch.float32)
    sigma_h = torch.sqrt(torch.mean(vf * vf, dim=-1)).to(torch.float16)
    sigma_f = sigma_h.to(torch.float32).unsqueeze(-1)
    norm = torch.where(sigma_f > 1e-7, vf / sigma_f.clamp_min(1e-7), torch.zeros_like(vf))

    codes = torch.empty(vf.shape, dtype=torch.uint8, device=vf.device)
    codes = torch.where(norm < -LLOYD_MAX_2BIT_THRESHOLD, torch.tensor(0, dtype=torch.uint8, device=vf.device), codes)
    codes = torch.where((norm >= -LLOYD_MAX_2BIT_THRESHOLD) & (norm < 0.0), torch.tensor(1, dtype=torch.uint8, device=vf.device), codes)
    codes = torch.where((norm >= 0.0) & (norm < LLOYD_MAX_2BIT_THRESHOLD), torch.tensor(2, dtype=torch.uint8, device=vf.device), codes)
    codes = torch.where(norm >= LLOYD_MAX_2BIT_THRESHOLD, torch.tensor(3, dtype=torch.uint8, device=vf.device), codes)

    c4 = codes.reshape(*vf.shape[:-1], 32, 4)
    packed = (
        c4[..., 0]
        | (c4[..., 1] << 2)
        | (c4[..., 2] << 4)
        | (c4[..., 3] << 6)
    ).to(torch.uint8)
    return packed.contiguous(), sigma_h.contiguous()


def lloyd_max_2bit_dequantize_ref(
    v_q2: torch.Tensor,
    v_scale: torch.Tensor,
    *,
    signs: Optional[torch.Tensor] = None,
    inverse_wht: bool = True,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Unpack 2-bit Lloyd-Max V `[..., 32]` uint8 + FP16 RMS and optionally apply inverse WHT."""
    if v_q2.shape[-1] != 32:
        raise ValueError(f"Expected last dim 32, got {v_q2.shape[-1]}")
    lut = torch.tensor(LLOYD_MAX_2BIT_CENTROIDS, dtype=torch.float32, device=v_q2.device)
    c0 = (v_q2 & 3).to(torch.int64)
    c1 = ((v_q2 >> 2) & 3).to(torch.int64)
    c2 = ((v_q2 >> 4) & 3).to(torch.int64)
    c3 = ((v_q2 >> 6) & 3).to(torch.int64)
    unpacked = torch.stack([lut[c0], lut[c1], lut[c2], lut[c3]], dim=-1).reshape(*v_q2.shape[:-1], 128)
    v_rot = unpacked * v_scale.to(torch.float32).unsqueeze(-1)
    if inverse_wht:
        return hadamard_transform_d128_ref(v_rot, signs=signs, inverse=True).to(out_dtype)
    return v_rot.to(out_dtype)


def _quantize_nvfp4_block16_ref(k_rot: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Reference block-16 E2M1 + FP8-scale quantization matching `sm120_hadamard_quantize_kv2v_kernel`."""
    kf = k_rot.to(torch.float32)
    blks = kf.reshape(*kf.shape[:-1], 8, 16)
    amax = blks.abs().amax(dim=-1)
    # Approximate FP8 E4M3 scale quantization via float32 clamping for CPU reference parity
    scales = (amax / 6.0).clamp(max=448.0)
    if hasattr(torch, "float8_e4m3fn"):
        sf_fp8 = scales.to(torch.float8_e4m3fn)
        scales_q = sf_fp8.to(torch.float32)
        sf_u8 = sf_fp8.view(torch.uint8)
    else:
        scales_q = scales
        sf_u8 = torch.zeros(scales.shape, dtype=torch.uint8, device=kf.device)

    inv_s = torch.where(scales_q > 0.0, 1.0 / scales_q.clamp_min(1e-12), torch.zeros_like(scales_q))
    norm = blks * inv_s.unsqueeze(-1)
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32, device=kf.device)
    signs = (norm < 0.0).to(torch.uint8)
    mag_idx = torch.argmin((norm.abs().unsqueeze(-1) - levels).abs(), dim=-1).to(torch.uint8)
    nibbles = (signs << 3) | mag_idx  # [..., 8, 16]
    nib_flat = nibbles.reshape(*kf.shape[:-1], 64, 2)
    packed = (nib_flat[..., 0] | (nib_flat[..., 1] << 4)).to(torch.uint8)
    return packed.contiguous(), sf_u8.contiguous()


def _dequantize_nvfp4_block16_ref(k_fp4: torch.Tensor, k_sf: torch.Tensor) -> torch.Tensor:
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32, device=k_fp4.device)
    lo = k_fp4 & 0x0F
    hi = (k_fp4 >> 4) & 0x0F
    nibs = torch.stack([lo, hi], dim=-1).reshape(*k_fp4.shape[:-1], 8, 16)
    sign = torch.where((nibs & 0x08) != 0, -1.0, 1.0)
    vals = sign * levels[(nibs & 0x07).to(torch.int64)]
    if hasattr(torch, "float8_e4m3fn"):
        sc = k_sf.view(torch.float8_e4m3fn).to(torch.float32).unsqueeze(-1)
    else:
        sc = torch.ones((*k_sf.shape, 1), dtype=torch.float32, device=k_fp4.device)
    return (vals * sc).reshape(*k_fp4.shape[:-1], 128)


def hadamard_kv2v_quantize_ref(
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    signs: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference fused Hadamard-rotate + NVFP4-K (4.5b) + 2-bit Lloyd-Max V (2.125b)."""
    k_rot = hadamard_transform_d128_ref(k, signs=signs, inverse=False)
    v_rot = hadamard_transform_d128_ref(v, signs=signs, inverse=False)
    k_fp4, k_sf = _quantize_nvfp4_block16_ref(k_rot)
    v_q2, v_scale = lloyd_max_2bit_quantize_ref(v_rot)
    return k_fp4, k_sf, v_q2, v_scale


def hadamard_kv2v_attn_ref(
    q: torch.Tensor,
    k_fp4: torch.Tensor,
    k_sf: torch.Tensor,
    v_q2: torch.Tensor,
    v_scale: torch.Tensor,
    *,
    signs: Optional[torch.Tensor] = None,
    sm_scale: Optional[float] = None,
) -> torch.Tensor:
    """Reference rotated-space attention: WHT(Q) @ NVFP4(K_rot)^T -> softmax @ Q2(V_rot) -> WHT^{-1}(O_rot).

    Shapes:
      q: [H_q, 128], k_fp4: [S, H_kv, 64], k_sf: [S, H_kv, 8],
      v_q2: [S, H_kv, 32], v_scale: [S, H_kv]
    """
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(128.0)
    q_rot = hadamard_transform_d128_ref(q.to(torch.float32), signs=signs, inverse=False)
    k_rot = _dequantize_nvfp4_block16_ref(k_fp4, k_sf)  # [S, H_kv, 128]
    v_rot = lloyd_max_2bit_dequantize_ref(v_q2, v_scale, inverse_wht=False, out_dtype=torch.float32)

    h_q = int(q_rot.shape[0])
    h_kv = int(k_rot.shape[1])
    gqa = h_q // h_kv
    k_h = k_rot.transpose(0, 1).repeat_interleave(gqa, dim=0)  # [H_q, S, 128]
    v_h = v_rot.transpose(0, 1).repeat_interleave(gqa, dim=0)  # [H_q, S, 128]
    scores = torch.matmul(q_rot.unsqueeze(1), k_h.transpose(-1, -2)) * float(sm_scale)
    probs = torch.softmax(scores, dim=-1)
    o_rot = torch.matmul(probs, v_h).squeeze(1)  # [H_q, 128]
    return hadamard_transform_d128_ref(o_rot, signs=signs, inverse=True).to(q.dtype)


# -----------------------------------------------------------------------------
# Public CUDA-Dispatched Operators (with automatic CPU reference fallback)
# -----------------------------------------------------------------------------


def hadamard_transform_d128(
    x: torch.Tensor,
    *,
    signs: Optional[torch.Tensor] = None,
    inverse: bool = False,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if x.is_cuda and x.dtype == torch.bfloat16 and ensure_hadamard_kv_loaded():
        x_c = x if x.is_contiguous() else x.contiguous()
        out_buf = torch.empty_like(x_c) if out is None else (out if out.is_contiguous() else torch.empty_like(x_c))
        s_in = signs.to(device=x_c.device, dtype=torch.float32).contiguous() if signs is not None else None
        torch.ops.blackwell_nvfp4.hadamard_transform_d128(x_c, s_in, out_buf, bool(inverse))
        if out is not None and out_buf.data_ptr() != out.data_ptr():
            out.copy_(out_buf)
            return out
        return out_buf
    res = hadamard_transform_d128_ref(x, signs=signs, inverse=inverse)
    if out is not None:
        out.copy_(res)
        return out
    return res


def hadamard_quantize_kv2v(
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    signs: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if k.is_cuda and k.dtype == torch.bfloat16 and v.dtype == torch.bfloat16 and ensure_hadamard_kv_loaded():
        k_c = k if k.is_contiguous() else k.contiguous()
        v_c = v if v.is_contiguous() else v.contiguous()
        prefix = k_c.shape[:-1]
        k_fp4 = torch.empty((*prefix, 64), dtype=torch.uint8, device=k_c.device)
        k_sf = torch.empty((*prefix, 8), dtype=torch.uint8, device=k_c.device)
        v_q2 = torch.empty((*prefix, 32), dtype=torch.uint8, device=k_c.device)
        v_scale = torch.empty(prefix, dtype=torch.float16, device=k_c.device)
        s_in = signs.to(device=k_c.device, dtype=torch.float32).contiguous() if signs is not None else None
        torch.ops.blackwell_nvfp4.hadamard_quantize_kv2v(k_c, v_c, s_in, k_fp4, k_sf, v_q2, v_scale)
        return k_fp4, k_sf, v_q2, v_scale
    return hadamard_kv2v_quantize_ref(k, v, signs=signs)


def hadamard_dequantize_v2(
    v_q2: torch.Tensor,
    v_scale: torch.Tensor,
    *,
    signs: Optional[torch.Tensor] = None,
    inverse_wht: bool = True,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if v_q2.is_cuda and ensure_hadamard_kv_loaded():
        vq_c = v_q2 if v_q2.is_contiguous() else v_q2.contiguous()
        vs_c = v_scale.to(torch.float16).contiguous()
        out_buf = (
            torch.empty((*vq_c.shape[:-1], 128), dtype=torch.bfloat16, device=vq_c.device)
            if out is None
            else (out if out.is_contiguous() else torch.empty((*vq_c.shape[:-1], 128), dtype=torch.bfloat16, device=vq_c.device))
        )
        s_in = signs.to(device=vq_c.device, dtype=torch.float32).contiguous() if signs is not None else None
        torch.ops.blackwell_nvfp4.hadamard_dequantize_v2(vq_c, vs_c, s_in, out_buf, bool(inverse_wht))
        if out is not None and out_buf.data_ptr() != out.data_ptr():
            out.copy_(out_buf)
            return out
        return out_buf
    res = lloyd_max_2bit_dequantize_ref(v_q2, v_scale, signs=signs, inverse_wht=inverse_wht)
    if out is not None:
        out.copy_(res)
        return out
    return res


def hadamard_kv2v_decode_attn(
    q: torch.Tensor,
    k_fp4: torch.Tensor,
    k_sf: torch.Tensor,
    v_q2: torch.Tensor,
    v_scale: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    signs: Optional[torch.Tensor] = None,
    q_len_per_req: int = 1,
    kv_layout: str = "HND",
    bmm1_scale: Optional[float] = None,
    bmm2_scale: float = 1.0,
    causal: bool = True,
    max_seq_len_hint: int = 0,
    workspace_buffer: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if not ensure_hadamard_kv_loaded():
        raise RuntimeError("blackwell_nvfp4 hadamard_kv2v_decode_attn CUDA extension is not available.")
    if v_scale.dtype != torch.float16:
        raise TypeError(
            f"v_scale must have dtype torch.float16 (got {v_scale.dtype}); "
            "cast explicitly before calling hadamard_kv2v_decode_attn to avoid silent allocation."
        )
    q_c = q if q.is_contiguous() else q.contiguous()
    is_hnd = kv_layout.upper() == "HND"
    page_size = int(k_fp4.shape[2] if is_hnd else k_fp4.shape[1])
    if bmm1_scale is None:
        bmm1_scale = 1.0 / math.sqrt(128.0)
    ws = workspace_buffer if workspace_buffer is not None else get_nvfp4_attn_workspace(q_c.device)
    out_buf = torch.empty_like(q_c) if out is None else (out if out.is_contiguous() else torch.empty_like(q_c))
    s_in = signs.to(device=q_c.device, dtype=torch.float32).contiguous() if signs is not None else None
    torch.ops.blackwell_nvfp4.hadamard_kv2v_decode_attn(
        q_c,
        k_fp4.view(torch.uint8),
        k_sf.view(torch.uint8),
        v_q2.view(torch.uint8),
        v_scale,
        s_in,
        block_tables,
        seq_lens.contiguous(),
        ws,
        out_buf,
        int(q_len_per_req),
        page_size,
        is_hnd,
        float(bmm1_scale),
        float(bmm2_scale),
        bool(causal),
        int(max_seq_len_hint),
    )
    if out is not None and out_buf.data_ptr() != out.data_ptr():
        out.copy_(out_buf)
        return out
    return out_buf
