"""High-level Dynamic 1x128 W4A8 (FP8 E4M3 x NVFP4) operators."""

from __future__ import annotations

import os
from typing import Optional, Tuple

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

from ..workspace import T4B_STATIC_MAX_K, T4B_STATIC_MAX_M, get_t4b_scratch

# Exact 64-byte PRMT lookup table matching sm120_w4a8_gemm.cuh::kNvfp4MantLut:
# entry [m][mag] = e4m3fn( (1 + m/8) * 32.0 * E2M1_MAG[mag] ).
NVFP4_MANT_LUT: Tuple[Tuple[int, ...], ...] = (
    (0x00, 0x58, 0x60, 0x64, 0x68, 0x6C, 0x70, 0x74),
    (0x00, 0x59, 0x61, 0x66, 0x69, 0x6E, 0x71, 0x76),
    (0x00, 0x5A, 0x62, 0x67, 0x6A, 0x6F, 0x72, 0x77),
    (0x00, 0x5B, 0x63, 0x68, 0x6B, 0x70, 0x73, 0x78),
    (0x00, 0x5C, 0x64, 0x69, 0x6C, 0x71, 0x74, 0x79),
    (0x00, 0x5D, 0x65, 0x6A, 0x6D, 0x72, 0x75, 0x7A),
    (0x00, 0x5E, 0x66, 0x6A, 0x6E, 0x72, 0x76, 0x7A),
    (0x00, 0x5F, 0x67, 0x6B, 0x6F, 0x73, 0x77, 0x7B),
)


def _normalize_ue4m3_scale_ref(sf_byte: int) -> Tuple[int, int, bool]:
    """CPU reference for sm120_w4a8_gemm.cuh::normalize_ue4m3_scale."""
    s = int(sf_byte) & 0x7F
    if s == 0:
        return (-16, 0, True)
    if s == 0x7F:
        s = 0x7E
    e = s >> 3
    m = s & 7
    if e != 0:
        return (e, m, False)
    if m >= 4:
        return (0, (m - 4) << 1, False)
    if m >= 2:
        return (-1, (m - 2) << 2, False)
    return (-2, 0, False)


def _shift_e4m3_byte_ref(b: int, delta_e: int) -> int:
    if b == 0:
        return 0
    if delta_e == 0:
        return b
    exp = (b >> 3) & 0xF
    man = b & 7
    if exp > delta_e:
        return ((exp - delta_e) << 3) | man
    sh = (delta_e - exp) + 1
    if sh >= 5:
        return 0
    sub_m = ((8 + man) + (1 << (sh - 1))) >> sh
    return sub_m & 7


def dequant_nvfp4_pair_to_mxf8_ref(
    nibbles_lo: Tuple[int, int, int, int],
    nibbles_hi: Tuple[int, int, int, int],
    sf0_byte: int,
    sf1_byte: int,
) -> Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int], int]:
    """Bit-exact CPU reference for `dequant_nvfp4x8_to_e4m3x8_mxf8`.

    Returns `(e4m3_lo4, e4m3_hi4, sfb_ue8m0)` matching the SM120a PRMT/LOP3 path.
    """
    e0, m0, z0 = _normalize_ue4m3_scale_ref(sf0_byte)
    e1, m1, z1 = _normalize_ue4m3_scale_ref(sf1_byte)
    if z0 and z1:
        return (0, 0, 0, 0), (0, 0, 0, 0), 0x7F
    e_max = e1 if z0 else (e0 if z1 else max(e0, e1))
    sfb_ue8m0 = 115 + e_max

    def _convert(nibs: Tuple[int, int, int, int], is_z: bool, m_eff: int, delta_e: int) -> Tuple[int, int, int, int]:
        out = []
        for nib in nibs:
            sign = 0x80 if (nib & 0x8) else 0x00
            mag = nib & 0x7
            if is_z or delta_e >= 14 or mag == 0:
                out.append(sign)
            else:
                base_b = NVFP4_MANT_LUT[m_eff][mag]
                adj_b = _shift_e4m3_byte_ref(base_b, delta_e)
                out.append(sign | adj_b)
        return (out[0], out[1], out[2], out[3])

    out_lo = _convert(nibbles_lo, z0, m0, 0 if z0 else (e_max - e0))
    out_hi = _convert(nibbles_hi, z1, m1, 0 if z1 else (e_max - e1))
    return out_lo, out_hi, sfb_ue8m0


def _default_use_mxf8() -> bool:
    return os.environ.get("BLACKWELL_NVFP4_W4A8_MXF8", "0") == "1"


if torch is not None:
    @torch.library.custom_op("blackwell_nvfp4::w4a8_linear", mutates_args=())
    def _w4a8_linear_op(
        x: torch.Tensor,
        w_fp4: torch.Tensor,
        w_sf: torch.Tensor,
        w_global_scale: torch.Tensor,
        use_mxf8: bool = False,
    ) -> torch.Tensor:
        m, k = int(x.shape[0]), int(x.shape[1])
        n = int(w_fp4.shape[0])
        x_c = x if x.is_contiguous() else x.contiguous()
        act_fp8_pool, act_sc_pool, partials = get_t4b_scratch(x_c.device)

        m_pad = (m + 3) & ~3
        num_k128 = k // 128
        if (
            m * k <= T4B_STATIC_MAX_M * T4B_STATIC_MAX_K
            and m_pad * num_k128 <= T4B_STATIC_MAX_M * (T4B_STATIC_MAX_K // 128)
        ):
            act_fp8 = act_fp8_pool[: m * k].view(m, k)
            act_sc = act_sc_pool[: num_k128 * m_pad].view(num_k128, m_pad)
        else:
            act_fp8 = torch.empty((m, k), dtype=torch.uint8, device=x_c.device)
            act_sc = torch.empty((num_k128, m_pad), dtype=torch.float32, device=x_c.device)

        out = torch.empty((m, n), dtype=torch.bfloat16, device=x_c.device)
        torch.ops.blackwell_nvfp4.quant_bf16_to_fp8_1x128(x_c, act_fp8, act_sc)
        torch.ops.blackwell_nvfp4.w4a8_gemm_1x128(
            act_fp8, act_sc, w_fp4, w_sf, w_global_scale, partials, out, bool(use_mxf8)
        )
        return out


def w4a8_linear(
    x: "torch.Tensor",
    w_fp4: "torch.Tensor",
    w_sf: "torch.Tensor",
    w_global_scale: "torch.Tensor",
    *,
    use_mxf8: Optional[bool] = None,
) -> "torch.Tensor":
    """Run SM120a Dynamic 1x128 W4A8 linear projection.

    Set `use_mxf8=True` (or `BLACKWELL_NVFP4_W4A8_MXF8=1`) to select the
    PRMT/LOP3 exponent-routed `kind::mxf8f6f4.block_scale` 2x FP8 MMA path.
    """
    mxf8 = _default_use_mxf8() if use_mxf8 is None else bool(use_mxf8)
    return torch.ops.blackwell_nvfp4.w4a8_linear(x, w_fp4, w_sf, w_global_scale, mxf8)


def can_run_w4a8_linear(
    x: "torch.Tensor",
    w_fp4: "torch.Tensor",
    w_sf: "torch.Tensor",
    *,
    min_m: int = 48,
) -> bool:
    """Validate eligibility for SM120a W4A8 linear projection."""
    if torch is None or not isinstance(x, torch.Tensor) or x.ndim != 2 or x.dtype != torch.bfloat16 or not x.is_cuda:
        return False
    m, k = int(x.shape[0]), int(x.shape[1])
    if m < int(min_m) or (k % 128) != 0:
        return False
    if w_fp4.ndim != 2 or w_sf.ndim != 2 or not (w_fp4.is_contiguous() and w_sf.is_contiguous()):
        return False
    n = int(w_fp4.shape[0])
    if (n % 64) != 0 or int(w_fp4.shape[1]) != k // 2 or w_sf.shape != (n, k // 16):
        return False
    return True
