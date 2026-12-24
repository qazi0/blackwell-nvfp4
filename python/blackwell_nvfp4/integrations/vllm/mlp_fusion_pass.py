"""FX Graph Pattern Fusion Passes For Dense NVFP4, FP8, INT8 MLPs & MoE PDL Glue Under vLLM.

All FX rewrites target runtime-shape-guarded opaque functional custom ops (`mutates_args=()`)
so vLLM V1 `torch.compile` (`SymInt M`) never crashes on prefill (`M > 128` / `H > 12288`)
and never introduces illegal in-place mutation inside Inductor functional IR:
  1. `vllm_w4a4_prequant_linear -> [view/reshape] -> silu_and_mul -> scaled_fp4_quant -> [view/reshape] -> vllm_w4a4_prequant_linear`
     and `w4a4_linear / vllm_w4a4_linear -> silu_and_mul -> w4a4_linear / vllm_w4a4_linear`
     -> runtime-guarded `vllm_guarded_w4a4_prequant_mlp_prenorm` / `vllm_guarded_w4a4_mlp_prenorm`.
  2. `auto_functionalized(fused_add_rms_norm) -> scaled_fp4_quant` (functional Inductor IR)
     -> runtime-guarded `vllm_guarded_fused_add_rmsnorm_fp4_quant` returning `(new_res, fp4, sf)`
     with `torch.float8_e4m3fn` scale factors matching vLLM `scaled_fp4_quant`.
  3. Pure-functional `fp8_linear` or `auto_functionalized(fp8_swapab_gemm)` -> `silu_and_mul` ->
     optional `quant_bf16_to_fp8_1x128` -> `fp8_linear` / `auto_functionalized(fp8_swapab_gemm)`
     -> runtime-guarded `vllm_guarded_fp8_mlp_prenorm` with exact prefill fallback (`M > 64`).
  4. `BlackwellMoEPdlBridge` runtime adapter bridging vLLM `FusedMoE` router + finalize +
     100% lossless cross-layer TMA expert L2 prefetch around FlashInfer `b12x`.
"""

from __future__ import annotations

import logging
import operator
import os
from typing import Any, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import fx

logger = logging.getLogger(__name__)
_GUARDED_OPS_REGISTERED = False


def _flag(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


def _try_import_v03_op(mod_name: str):
    try:
        import importlib

        return importlib.import_module(f"blackwell_nvfp4.ops.{mod_name}")
    except Exception:
        return None


def _has_native_op(op_name: str) -> bool:
    ns = getattr(getattr(torch, "ops", None), "blackwell_nvfp4", None)
    return ns is not None and hasattr(ns, op_name)


def _fallback_nvfp4_linear_bf16(
    x_2d: torch.Tensor,
    w: torch.Tensor,
    w_sf: torch.Tensor,
    alpha: torch.Tensor,
    in_scale_inv: torch.Tensor,
    use_flashinfer_fallback: bool,
) -> torch.Tensor:
    """Prefill-safe NVFP4 linear fallback for M > 128 when `vllm_w4a4_linear` is absent."""
    m, k = int(x_2d.shape[0]), int(x_2d.shape[1])
    n = int(w.shape[0])
    x_c = x_2d if x_2d.is_contiguous() else x_2d.contiguous()

    # Quantize activation to 128x4 swizzled NVFP4.
    act_fp4 = None
    act_sf = None
    try:
        from vllm._custom_ops import scaled_fp4_quant

        act_fp4, act_sf = scaled_fp4_quant(
            x_c, in_scale_inv, is_sf_swizzled_layout=True, padded_n=k
        )
    except Exception:
        if _has_native_op("bf16_to_fp4_quant") and x_c.is_cuda and (k % 64) == 0:
            m_pad = ((m + 127) // 128) * 128
            k_sf_pad = (((k // 16) + 3) // 4) * 4
            act_fp4 = torch.empty((m, k // 2), dtype=torch.uint8, device=x_c.device)
            act_sf_u8 = (
                torch.empty((m_pad, k_sf_pad), dtype=torch.uint8, device=x_c.device)
                if m > 128
                else torch.zeros((m_pad, k_sf_pad), dtype=torch.uint8, device=x_c.device)
            )
            torch.ops.blackwell_nvfp4.bf16_to_fp4_quant(x_c, in_scale_inv, act_fp4, act_sf_u8)
            act_sf = act_sf_u8.view(torch.float8_e4m3fn)
        else:
            raise

    # Try native CUDA 13.4+ cuBLASLt NVFP4 first when eligible.
    clt_mod = _try_import_v03_op("cublaslt_nvfp4")
    if (
        clt_mod is not None
        and _has_native_op("cublaslt_nvfp4_gemm")
        and clt_mod.can_run_cublaslt_nvfp4_gemm(act_fp4, act_sf, w, w_sf, min_m=1)
    ):
        return clt_mod.cublaslt_nvfp4_gemm(act_fp4, act_sf, w, w_sf, alpha)

    if use_flashinfer_fallback:
        from vllm.utils.flashinfer import flashinfer_scaled_fp4_mm

        return flashinfer_scaled_fp4_mm(act_fp4, w, act_sf, w_sf, alpha, torch.bfloat16)

    from vllm._custom_ops import cutlass_scaled_fp4_mm

    return cutlass_scaled_fp4_mm(act_fp4, w, act_sf, w_sf, alpha, torch.bfloat16)


def _dequant_fp8_act(act_fp8: torch.Tensor, act_scale: torch.Tensor, block128_scale: bool) -> torch.Tensor:
    m, k = int(act_fp8.shape[0]), int(act_fp8.shape[1])
    qf = act_fp8.view(torch.float8_e4m3fn).to(torch.float32)
    if block128_scale:
        sc = act_scale[:, :m].transpose(0, 1).contiguous().to(torch.float32)
        return (qf.view(m, k // 128, 128) * sc.unsqueeze(-1)).view(m, k)
    sc = act_scale.to(torch.float32)
    if sc.numel() == 1:
        return qf * sc.reshape(1, 1)
    return qf * sc.reshape(m, 1)


def _dequant_fp8_weight(w_fp8: torch.Tensor, w_scale: torch.Tensor, block128_scale: bool) -> torch.Tensor:
    n, k = int(w_fp8.shape[0]), int(w_fp8.shape[1])
    wf = w_fp8.view(torch.float8_e4m3fn).to(torch.float32)
    if block128_scale:
        sc = w_scale.to(torch.float32)
        sc_exp = sc.repeat_interleave(128, dim=0)[:n].repeat_interleave(128, dim=1)[:, :k]
        return wf * sc_exp
    sc = w_scale.to(torch.float32)
    if sc.numel() == 1:
        return wf * sc.reshape(1, 1)
    return wf * sc.reshape(n, 1)


def _fp8_mlp_prefill_fallback(
    act_fp8: torch.Tensor,
    act_scale: torch.Tensor,
    gu_w: torch.Tensor,
    gu_scale: torch.Tensor,
    dn_w: torch.Tensor,
    dn_scale: torch.Tensor,
    block128_scale: bool,
) -> torch.Tensor:
    """SymInt prefill-safe FP8 MLP fallback for M > 64 or unaligned shapes (never raises on M > 64)."""
    m, h = int(act_fp8.shape[0]), int(act_fp8.shape[1])
    i_dim = int(dn_w.shape[1])

    if block128_scale and act_fp8.is_cuda:
        try:
            from vllm.model_executor.layers.quantization.utils.fp8_utils import (
                per_token_group_quant_fp8,
                w8a8_block_fp8_matmul,
            )

            # act_scale is [K/128, M_pad]; vLLM w8a8_block_fp8_matmul expects [M, K/128].
            a_sc_mk = act_scale[:, :m].transpose(0, 1).contiguous()
            gu_out = w8a8_block_fp8_matmul(
                act_fp8.view(torch.float8_e4m3fn),
                gu_w.view(torch.float8_e4m3fn),
                a_sc_mk,
                gu_scale,
                block_size=[128, 128],
                output_dtype=torch.bfloat16,
            )
            gate, up = gu_out.chunk(2, dim=-1)
            mid = F.silu(gate) * up
            mid_q, mid_sc = per_token_group_quant_fp8(mid, group_size=128)
            return w8a8_block_fp8_matmul(
                mid_q,
                dn_w.view(torch.float8_e4m3fn),
                mid_sc,
                dn_scale,
                block_size=[128, 128],
                output_dtype=torch.bfloat16,
            )
        except Exception:
            pass

    # Exact dequantized BF16 fallback (works on both CUDA and CPU for any M, H, I, N).
    x_bf16 = _dequant_fp8_act(act_fp8, act_scale, block128_scale).to(torch.bfloat16)
    gu_w_bf16 = _dequant_fp8_weight(gu_w, gu_scale, block128_scale).to(torch.bfloat16)
    gu_out = F.linear(x_bf16, gu_w_bf16)
    gate, up = gu_out.chunk(2, dim=-1)
    mid_bf16 = (F.silu(gate.float()) * up.float()).to(torch.bfloat16)
    dn_w_bf16 = _dequant_fp8_weight(dn_w, dn_scale, block128_scale).to(torch.bfloat16)
    return F.linear(mid_bf16, dn_w_bf16)


def _ensure_guarded_fusion_ops() -> None:
    """Register SymInt-safe, runtime-shape-guarded, pure-functional custom ops for vLLM FX passes."""
    global _GUARDED_OPS_REGISTERED
    if _GUARDED_OPS_REGISTERED:
        return

    @torch.library.custom_op("blackwell_nvfp4::fp8_linear", mutates_args=())
    def _fp8_linear_op(
        act_fp8: torch.Tensor,
        act_scale: torch.Tensor,
        w_fp8: torch.Tensor,
        w_scale: torch.Tensor,
        scale_mode: int = 1,
        residual: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        fp8_mod = _try_import_v03_op("fp8")
        m, k = int(act_fp8.shape[0]), int(act_fp8.shape[1])
        n = int(w_fp8.shape[0])
        if (
            fp8_mod is not None
            and act_fp8.is_cuda
            and fp8_mod.is_fp8_swapab_eligible(m, n, k)
            and _has_native_op("fp8_swapab_gemm")
        ):
            return fp8_mod.fp8_swapab_gemm(
                act_fp8, act_scale, w_fp8, w_scale, scale_mode=int(scale_mode), residual=residual
            )
        block128 = int(scale_mode) == 1
        x_bf16 = _dequant_fp8_act(act_fp8, act_scale, block128).to(torch.bfloat16)
        w_bf16 = _dequant_fp8_weight(w_fp8, w_scale, block128).to(torch.bfloat16)
        out = F.linear(x_bf16, w_bf16)
        if residual is not None:
            out = out + residual
        return out

    @_fp8_linear_op.register_fake
    def _fake_fp8_linear_op(
        act_fp8: torch.Tensor,
        act_scale: torch.Tensor,
        w_fp8: torch.Tensor,
        w_scale: torch.Tensor,
        scale_mode: int = 1,
        residual: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return act_fp8.new_empty((act_fp8.shape[0], w_fp8.shape[0]), dtype=torch.bfloat16)

    @torch.library.custom_op("blackwell_nvfp4::vllm_guarded_w4a4_mlp_prenorm", mutates_args=())
    def _guarded_w4a4_mlp_prenorm(
        x: torch.Tensor,
        gu_w: torch.Tensor,
        gu_sf: torch.Tensor,
        gu_alpha: torch.Tensor,
        gu_in_scale_inv: torch.Tensor,
        dn_w: torch.Tensor,
        dn_sf: torch.Tensor,
        dn_alpha: torch.Tensor,
        dn_in_scale_inv: torch.Tensor,
        output_size: int,
        max_m: int,
        use_flashinfer_fallback: bool = False,
    ) -> torch.Tensor:
        x_2d = x if x.ndim == 2 else x.reshape(-1, x.shape[-1])
        m, h = int(x_2d.shape[0]), int(x_2d.shape[1])
        i_dim = int(dn_w.shape[1]) * 2
        n_out = int(dn_w.shape[0])
        eff_out_size = n_out if int(output_size) <= 0 else int(output_size)
        eff_max_m = min(128, int(max_m))
        min_gu_sf = ((2 * i_dim + 127) // 128) * 128 * (h // 16)
        min_dn_sf = ((n_out + 127) // 128) * 128 * (i_dim // 16)
        eligible = (
            1 <= m <= eff_max_m
            and x_2d.is_cuda
            and x_2d.dtype == torch.bfloat16
            and h <= 12288
            and (h % 256) == 0
            and (i_dim % 256) == 0
            and i_dim <= 32768
            and (n_out % 64) == 0
            and n_out == eff_out_size
            and int(gu_w.shape[0]) == 2 * i_dim
            and int(gu_w.shape[1]) == h // 2
            and gu_w.is_cuda
            and gu_w.is_contiguous()
            and gu_sf.is_cuda
            and gu_sf.is_contiguous()
            and gu_sf.numel() >= min_gu_sf
            and dn_w.is_cuda
            and dn_w.is_contiguous()
            and dn_sf.is_cuda
            and dn_sf.is_contiguous()
            and dn_sf.numel() >= min_dn_sf
        )
        if eligible:
            x_c = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
            use_cpp = _flag("BLACKWELL_NVFP4_CPP_FUSED_MLP", "1") and _has_native_op(
                "w4a4_mlp_prenorm_fused_c"
            )
            if use_cpp:
                out = torch.ops.blackwell_nvfp4.w4a4_mlp_prenorm_fused_c(
                    x_c, gu_w, gu_sf, gu_alpha, gu_in_scale_inv,
                    dn_w, dn_sf, dn_alpha, dn_in_scale_inv, None,
                )
                return out if x.ndim == 2 else out.reshape(*x.shape[:-1], eff_out_size)
            if _has_native_op("w4a4_mlp_prenorm"):
                out = torch.ops.blackwell_nvfp4.w4a4_mlp_prenorm(
                    x_c, gu_w, gu_sf, gu_alpha, gu_in_scale_inv,
                    dn_w, dn_sf, dn_alpha, dn_in_scale_inv, None,
                )
                return out if x.ndim == 2 else out.reshape(*x.shape[:-1], eff_out_size)

        # Runtime fallback for prefill (SymInt M > 128) or unaligned shapes.
        ns = getattr(torch.ops, "blackwell_nvfp4", None)
        if ns is not None and hasattr(ns, "vllm_w4a4_linear"):
            gu_out = ns.vllm_w4a4_linear(
                x_2d, gu_w, gu_sf, gu_alpha, gu_in_scale_inv,
                2 * i_dim, eff_max_m, None, False, bool(use_flashinfer_fallback),
            )
            gate, up = gu_out.chunk(2, dim=-1)
            mid = F.silu(gate) * up
            out = ns.vllm_w4a4_linear(
                mid, dn_w, dn_sf, dn_alpha, dn_in_scale_inv,
                eff_out_size, eff_max_m, None, False, bool(use_flashinfer_fallback),
            )
            return out if x.ndim == 2 else out.reshape(*x.shape[:-1], eff_out_size)

        if (
            1 <= m <= 128
            and (h % 256) == 0
            and (i_dim % 256) == 0
            and (n_out % 64) == 0
            and _has_native_op("w4a4_linear")
        ):
            gu_out = torch.ops.blackwell_nvfp4.w4a4_linear(x_2d, gu_w, gu_sf, gu_alpha, gu_in_scale_inv)
            gate, up = gu_out.chunk(2, dim=-1)
            mid = F.silu(gate) * up
            out = torch.ops.blackwell_nvfp4.w4a4_linear(mid, dn_w, dn_sf, dn_alpha, dn_in_scale_inv)
            return out if x.ndim == 2 else out.reshape(*x.shape[:-1], eff_out_size)

        gu_out = _fallback_nvfp4_linear_bf16(
            x_2d, gu_w, gu_sf, gu_alpha, gu_in_scale_inv, bool(use_flashinfer_fallback)
        )
        gate, up = gu_out.chunk(2, dim=-1)
        mid = F.silu(gate) * up
        out = _fallback_nvfp4_linear_bf16(
            mid, dn_w, dn_sf, dn_alpha, dn_in_scale_inv, bool(use_flashinfer_fallback)
        )
        return out if x.ndim == 2 else out.reshape(*x.shape[:-1], eff_out_size)

    @_guarded_w4a4_mlp_prenorm.register_fake
    def _fake_guarded_w4a4_mlp_prenorm(
        x: torch.Tensor,
        gu_w: torch.Tensor,
        gu_sf: torch.Tensor,
        gu_alpha: torch.Tensor,
        gu_in_scale_inv: torch.Tensor,
        dn_w: torch.Tensor,
        dn_sf: torch.Tensor,
        dn_alpha: torch.Tensor,
        dn_in_scale_inv: torch.Tensor,
        output_size: int,
        max_m: int,
        use_flashinfer_fallback: bool = False,
    ) -> torch.Tensor:
        eff_out_size = dn_w.shape[0] if output_size <= 0 else output_size
        return x.new_empty((*x.shape[:-1], eff_out_size), dtype=x.dtype)

    @torch.library.custom_op("blackwell_nvfp4::vllm_guarded_w4a4_prequant_mlp_prenorm", mutates_args=())
    def _guarded_w4a4_prequant_mlp_prenorm(
        x_fp4: torch.Tensor,
        x_sf: torch.Tensor,
        gu_w: torch.Tensor,
        gu_sf: torch.Tensor,
        gu_alpha: torch.Tensor,
        dn_w: torch.Tensor,
        dn_sf: torch.Tensor,
        dn_alpha: torch.Tensor,
        dn_in_scale_inv: torch.Tensor,
        gu_output_size: int,
        dn_output_size: int,
        gu_max_m: int,
        dn_max_m: int,
        use_flashinfer_fallback: bool,
    ) -> torch.Tensor:
        m = int(x_fp4.shape[0])
        h = int(x_fp4.shape[1]) * 2
        i_dim = int(dn_w.shape[1]) * 2
        n_out = int(dn_w.shape[0])
        eff_fused_max_m = min(128, int(gu_max_m), int(dn_max_m))
        min_x_sf = ((m + 127) // 128) * 128 * (h // 16)
        min_gu_sf = ((2 * i_dim + 127) // 128) * 128 * (h // 16)
        min_dn_sf = ((n_out + 127) // 128) * 128 * (i_dim // 16)
        eligible = (
            1 <= m <= eff_fused_max_m
            and x_fp4.is_cuda
            and x_fp4.element_size() == 1
            and (h % 256) == 0
            and h <= 32768
            and (i_dim % 256) == 0
            and i_dim <= 32768
            and (n_out % 64) == 0
            and int(gu_w.shape[0]) == int(gu_output_size) == 2 * i_dim
            and int(gu_w.shape[1]) == h // 2
            and n_out == int(dn_output_size)
            and x_sf.is_cuda
            and x_sf.numel() >= min_x_sf
            and gu_w.is_cuda
            and gu_w.is_contiguous()
            and gu_sf.is_cuda
            and gu_sf.is_contiguous()
            and gu_sf.numel() >= min_gu_sf
            and dn_w.is_cuda
            and dn_w.is_contiguous()
            and dn_sf.is_cuda
            and dn_sf.is_contiguous()
            and dn_sf.numel() >= min_dn_sf
            and gu_alpha.is_cuda
            and dn_alpha.is_cuda
            and dn_in_scale_inv.is_cuda
            and _has_native_op("fused_gate_up_swiglu_fp4")
            and _has_native_op("w4a4_gemm")
        )
        if eligible:
            from ...workspace import get_t4a_scratch

            x_fp4_c = x_fp4 if x_fp4.is_contiguous() else x_fp4.contiguous()
            x_sf_c = x_sf if x_sf.is_contiguous() else x_sf.contiguous()
            _, _, mid_fp4_buf, mid_sf_buf, partials = get_t4a_scratch(x_fp4_c.device)
            mid_fp4 = mid_fp4_buf[: m * (i_dim // 2)].view(m, i_dim // 2)
            mid_sf = mid_sf_buf[: 128 * (i_dim // 16)].view(128, i_dim // 16)
            torch.ops.blackwell_nvfp4.fused_gate_up_swiglu_fp4(
                x_fp4_c, x_sf_c, gu_w, gu_sf, gu_alpha, dn_in_scale_inv, mid_fp4, mid_sf
            )
            out = torch.empty((m, n_out), dtype=torch.bfloat16, device=x_fp4_c.device)
            torch.ops.blackwell_nvfp4.w4a4_gemm(mid_fp4, mid_sf, dn_w, dn_sf, dn_alpha, partials, out)
            return out

        # Runtime fallback for prefill (SymInt M > 128), wide gate_up (M=65..128), or unaligned shapes.
        # Pass gu_max_m and dn_max_m separately so narrow down_proj keeps M=65..128 T4A speedup.
        gu_out = torch.ops.blackwell_nvfp4.vllm_w4a4_prequant_linear(
            x_fp4, x_sf, gu_w, gu_sf, gu_alpha,
            gu_output_size, int(gu_max_m), None, False, use_flashinfer_fallback,
        )
        gate, up = gu_out.chunk(2, dim=-1)
        mid = F.silu(gate) * up
        from vllm._custom_ops import scaled_fp4_quant

        mid_fp4, mid_sf = scaled_fp4_quant(
            mid, dn_in_scale_inv, is_sf_swizzled_layout=True, padded_n=i_dim
        )
        return torch.ops.blackwell_nvfp4.vllm_w4a4_prequant_linear(
            mid_fp4, mid_sf, dn_w, dn_sf, dn_alpha,
            dn_output_size, int(dn_max_m), None, False, use_flashinfer_fallback,
        )

    @_guarded_w4a4_prequant_mlp_prenorm.register_fake
    def _fake_guarded_w4a4_prequant_mlp_prenorm(
        x_fp4: torch.Tensor,
        x_sf: torch.Tensor,
        gu_w: torch.Tensor,
        gu_sf: torch.Tensor,
        gu_alpha: torch.Tensor,
        dn_w: torch.Tensor,
        dn_sf: torch.Tensor,
        dn_alpha: torch.Tensor,
        dn_in_scale_inv: torch.Tensor,
        gu_output_size: int,
        dn_output_size: int,
        gu_max_m: int,
        dn_max_m: int,
        use_flashinfer_fallback: bool,
    ) -> torch.Tensor:
        return x_fp4.new_empty((x_fp4.shape[0], dn_output_size), dtype=torch.bfloat16)

    @torch.library.custom_op("blackwell_nvfp4::vllm_guarded_fused_add_rmsnorm_fp4_quant", mutates_args=())
    def _guarded_fused_add_rmsnorm_fp4_quant(
        raw_x: torch.Tensor,
        residual: torch.Tensor,
        norm_w: torch.Tensor,
        scale_inv: torch.Tensor,
        eps: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_2d = raw_x if raw_x.ndim == 2 else raw_x.reshape(-1, raw_x.shape[-1])
        r_2d = residual if residual.ndim == 2 else residual.reshape(-1, residual.shape[-1])
        m, h = int(x_2d.shape[0]), int(x_2d.shape[1])
        m_pad = ((m + 127) // 128) * 128
        k_sf_pad = (((h // 16) + 3) // 4) * 4

        if (
            1 <= m <= 128
            and h <= 8192
            and (h % 256) == 0
            and x_2d.is_cuda
            and r_2d.is_cuda
            and norm_w.is_cuda
            and scale_inv.is_cuda
            and x_2d.dtype == torch.bfloat16
            and r_2d.dtype == torch.bfloat16
            and norm_w.dtype == torch.bfloat16
            and scale_inv.dtype == torch.float32
            and scale_inv.numel() == 1
            and _has_native_op("fused_add_rmsnorm_fp4_quant")
        ):
            # Pure functional output buffer: never mutates input `residual` in Inductor functional IR.
            # Emit `out_sf` as `torch.float8_e4m3fn` matching vLLM `scaled_fp4_quant` / CUTLASS / FlashInfer.
            new_res = torch.empty_like(r_2d)
            out_fp4 = torch.empty((m, h // 2), dtype=torch.uint8, device=x_2d.device)
            out_sf_u8 = torch.zeros((m_pad, k_sf_pad), dtype=torch.uint8, device=x_2d.device)
            out_sf = out_sf_u8.view(torch.float8_e4m3fn)
            torch.ops.blackwell_nvfp4.fused_add_rmsnorm_fp4_quant(
                x_2d.contiguous(), r_2d.contiguous(), norm_w.contiguous(),
                scale_inv.contiguous(), float(eps), new_res, out_fp4, out_sf,
            )
            return (
                new_res if residual.ndim == 2 else new_res.reshape_as(residual),
                out_fp4,
                out_sf,
            )

        # Prefill / large-M fallback (100% pure functional, zero input aliasing).
        sum_f32 = x_2d.float() + r_2d.float()
        new_res = sum_f32.to(residual.dtype)
        inv_rms = torch.rsqrt(sum_f32.pow(2).mean(dim=-1, keepdim=True) + float(eps))
        normed = (sum_f32 * inv_rms * norm_w.float()).to(raw_x.dtype)
        try:
            from vllm._custom_ops import scaled_fp4_quant

            out_fp4, out_sf = scaled_fp4_quant(
                normed, scale_inv, is_sf_swizzled_layout=True, padded_n=h
            )
        except Exception as exc:
            if (
                _has_native_op("bf16_to_fp4_quant")
                and x_2d.is_cuda
                and normed.dtype == torch.bfloat16
                and (h % 64) == 0
                and scale_inv.is_cuda
                and scale_inv.numel() == 1
            ):
                out_fp4 = torch.empty((m, h // 2), dtype=torch.uint8, device=x_2d.device)
                out_sf_u8 = (
                    torch.empty((m_pad, k_sf_pad), dtype=torch.uint8, device=x_2d.device)
                    if m > 128
                    else torch.zeros((m_pad, k_sf_pad), dtype=torch.uint8, device=x_2d.device)
                )
                torch.ops.blackwell_nvfp4.bf16_to_fp4_quant(
                    normed.contiguous(), scale_inv.to(torch.float32).contiguous(), out_fp4, out_sf_u8
                )
                out_sf = out_sf_u8.view(torch.float8_e4m3fn)
            else:
                raise RuntimeError(
                    "vllm_guarded_fused_add_rmsnorm_fp4_quant fallback requires "
                    "vllm._custom_ops.scaled_fp4_quant or CUDA bf16_to_fp4_quant"
                ) from exc
        return (
            new_res if residual.ndim == 2 else new_res.reshape_as(residual),
            out_fp4,
            out_sf,
        )

    @_guarded_fused_add_rmsnorm_fp4_quant.register_fake
    def _fake_guarded_fused_add_rmsnorm_fp4_quant(
        raw_x: torch.Tensor,
        residual: torch.Tensor,
        norm_w: torch.Tensor,
        scale_inv: torch.Tensor,
        eps: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m = raw_x.shape[0] if raw_x.ndim == 2 else raw_x.numel() // raw_x.shape[-1]
        h = raw_x.shape[-1]
        m_pad = ((m + 127) // 128) * 128
        k_sf_pad = (((h // 16) + 3) // 4) * 4
        return (
            torch.empty_like(residual),
            raw_x.new_empty((m, h // 2), dtype=torch.uint8),
            raw_x.new_empty((m_pad, k_sf_pad), dtype=torch.float8_e4m3fn),
        )

    @torch.library.custom_op("blackwell_nvfp4::vllm_guarded_fp8_mlp_prenorm", mutates_args=())
    def _guarded_fp8_mlp_prenorm(
        act_fp8: torch.Tensor,
        act_scale: torch.Tensor,
        gu_w: torch.Tensor,
        gu_scale: torch.Tensor,
        dn_w: torch.Tensor,
        dn_scale: torch.Tensor,
        block128_scale: bool,
        down_in_scale_inv: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        fp8_mod = _try_import_v03_op("fp8")
        m, h = int(act_fp8.shape[0]), int(act_fp8.shape[1])
        i_dim = int(dn_w.shape[1])
        n_out = int(dn_w.shape[0])
        if (
            fp8_mod is not None
            and act_fp8.is_cuda
            and act_scale.is_cuda
            and gu_w.is_cuda
            and gu_w.is_contiguous()
            and gu_scale.is_cuda
            and gu_scale.is_contiguous()
            and dn_w.is_cuda
            and dn_w.is_contiguous()
            and dn_scale.is_cuda
            and dn_scale.is_contiguous()
            and int(gu_w.shape[0]) == 2 * i_dim
            and int(gu_w.shape[1]) == h
            and (bool(block128_scale) or down_in_scale_inv is not None)
            and fp8_mod.is_fp8_swapab_eligible(m, n_out, i_dim)
            and (h % 128) == 0
            and (i_dim % 128) == 0
            and _has_native_op("fp8_fused_gate_up_swiglu_quant")
            and _has_native_op("fp8_swapab_gemm")
        ):
            scratch = fp8_mod.get_fp8_mlp_scratch(act_fp8.device, m, h, i_dim)
            mid_fp8, mid_sc = fp8_mod.fp8_fused_gate_up_swiglu_quant(
                act_fp8.contiguous(),
                act_scale.contiguous(),
                gu_w,
                gu_scale,
                down_in_scale_inv=down_in_scale_inv,
                block128_scale=bool(block128_scale),
                out_fp8=scratch["mid_fp8"],
                out_scale=scratch["mid_sc"] if block128_scale else None,
            )
            mode = fp8_mod.SCALE_MODE_BLOCK_1X128 if block128_scale else fp8_mod.SCALE_MODE_PER_TENSOR_OR_CHANNEL
            if block128_scale:
                eff_mid_sc = mid_sc
            else:
                assert down_in_scale_inv is not None
                eff_mid_sc = (1.0 / down_in_scale_inv.clamp_min(1.0e-30)).expand(m).contiguous()
            return fp8_mod.fp8_swapab_gemm(
                mid_fp8, eff_mid_sc, dn_w, dn_scale, scale_mode=mode, partials=scratch["partials"]
            )

        # SymInt prefill fallback (M > 64 or unaligned shapes): never raise RuntimeError on prefill.
        return _fp8_mlp_prefill_fallback(
            act_fp8, act_scale, gu_w, gu_scale, dn_w, dn_scale, bool(block128_scale)
        )

    @_guarded_fp8_mlp_prenorm.register_fake
    def _fake_guarded_fp8_mlp_prenorm(
        act_fp8: torch.Tensor,
        act_scale: torch.Tensor,
        gu_w: torch.Tensor,
        gu_scale: torch.Tensor,
        dn_w: torch.Tensor,
        dn_scale: torch.Tensor,
        block128_scale: bool,
        down_in_scale_inv: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return act_fp8.new_empty((act_fp8.shape[0], dn_w.shape[0]), dtype=torch.bfloat16)

    _GUARDED_OPS_REGISTERED = True


def _target_name(target: Any) -> str:
    return str(target)


def _is_w4a4_linear_node(node: fx.Node) -> bool:
    if node.op != "call_function":
        return False
    ns = getattr(torch.ops, "blackwell_nvfp4", None)
    if ns is None:
        return False
    for name in ("w4a4_linear", "vllm_w4a4_linear"):
        if hasattr(ns, name):
            op = getattr(ns, name)
            if node.target in (op, getattr(op, "default", op)):
                return True
    return False


def _is_vllm_prequant_linear_node(node: fx.Node) -> bool:
    if node.op != "call_function":
        return False
    ns = getattr(torch.ops, "blackwell_nvfp4", None)
    if ns is None or not hasattr(ns, "vllm_w4a4_prequant_linear"):
        return False
    op = ns.vllm_w4a4_prequant_linear
    return node.target in (op, getattr(op, "default", op))


def _is_silu_and_mul_node(node: fx.Node) -> bool:
    return node.op == "call_function" and "silu_and_mul" in _target_name(node.target)


def _is_scaled_fp4_quant_node(node: fx.Node) -> bool:
    return node.op == "call_function" and "scaled_fp4_quant" in _target_name(node.target)


def _is_getitem(node: fx.Node, idx: int) -> bool:
    return (
        node.op == "call_function"
        and node.target is operator.getitem
        and len(node.args) == 2
        and node.args[1] == idx
    )


def _is_view_or_reshape_node(node: fx.Node) -> bool:
    if node.op == "call_method" and node.target in ("view", "reshape"):
        return True
    if node.op == "call_function":
        tname = _target_name(node.target)
        return (
            node.target is torch.reshape
            or "aten.view" in tname
            or "aten.reshape" in tname
            or "aten._unsafe_view" in tname
        )
    return False


def _peel_single_user_views(node: Any) -> Tuple[Any, List[fx.Node]]:
    """Peel single-user view/reshape wrappers emitted by vLLM V1 SymInt FX graphs."""
    peeled: List[fx.Node] = []
    cur = node
    while isinstance(cur, fx.Node) and _is_view_or_reshape_node(cur) and len(cur.users) == 1 and cur.args:
        peeled.append(cur)
        cur = cur.args[0]
    return cur, peeled


def _is_valid_scaled_fp4_quant_kwargs(q_node: fx.Node, expected_n: Optional[int] = None) -> bool:
    is_swizzled = q_node.kwargs.get(
        "is_sf_swizzled_layout",
        q_node.args[2] if len(q_node.args) > 2 else True,
    )
    if is_swizzled is not True:
        return False
    padded_n = q_node.kwargs.get(
        "padded_n",
        q_node.args[3] if len(q_node.args) > 3 else None,
    )
    if padded_n is not None:
        if padded_n == 0:
            return True
        if expected_n is not None and isinstance(padded_n, int) and padded_n == expected_n:
            return True
        return False
    return True


def _is_functional_fp8_linear_node(node: fx.Node) -> bool:
    """Match pure-functional Tensor-returning FP8 linear nodes (never void in-place ops)."""
    if node.op != "call_function":
        return False
    ns = getattr(torch.ops, "blackwell_nvfp4", None)
    if ns is None:
        return False
    for name in ("fp8_linear", "vllm_fp8_linear"):
        if hasattr(ns, name):
            op = getattr(ns, name)
            if node.target in (op, getattr(op, "default", op)):
                return True
    return False


def _extract_fp8_linear_call(
    out_node: fx.Node,
) -> Optional[Tuple[Any, Any, Any, Any, Any, Any, List[fx.Node]]]:
    """Extract `(act_fp8, act_scale, w_fp8, w_scale, scale_mode, residual, dead_nodes)`.

    Supports both:
      - Pure functional `blackwell_nvfp4::fp8_linear` / `vllm_fp8_linear`
      - Inductor functionalized `getitem(auto_functionalized(fp8_swapab_gemm, ...), 2)`
    Rejects raw void `fp8_swapab_gemm` nodes so in-place outputs are never dropped.
    """
    if _is_functional_fp8_linear_node(out_node) and len(out_node.args) >= 4:
        act_fp8, act_scale, w_fp8, w_scale = out_node.args[:4]
        scale_mode = out_node.args[4] if len(out_node.args) > 4 else out_node.kwargs.get("scale_mode", 1)
        residual = out_node.args[5] if len(out_node.args) > 5 else out_node.kwargs.get("residual", None)
        return (act_fp8, act_scale, w_fp8, w_scale, scale_mode, residual, [out_node])

    # Inductor functional IR: getitem(auto_functionalized(fp8_swapab_gemm, ...), 2)
    # (schema has mutated Tensor(a!) partials at index 1 and Tensor(b!) out at index 2).
    if _is_getitem(out_node, 2) and isinstance(out_node.args[0], fx.Node):
        af_node = out_node.args[0]
        if (
            af_node.op == "call_function"
            and "auto_functionalized" in _target_name(af_node.target)
            and af_node.args
            and "fp8_swapab_gemm" in _target_name(af_node.args[0])
            and len(af_node.users) == 1
        ):
            kw = af_node.kwargs
            act_fp8 = kw.get("act_fp8")
            act_scale = kw.get("act_scale")
            w_fp8 = kw.get("w_fp8")
            w_scale = kw.get("w_scale")
            scale_mode = kw.get("scale_mode", 1)
            residual = kw.get("residual", None)
            if None not in (act_fp8, act_scale, w_fp8, w_scale):
                return (act_fp8, act_scale, w_fp8, w_scale, scale_mode, residual, [out_node, af_node])
    return None


def _erase_dead_nodes_safe(graph: fx.Graph, nodes: List[fx.Node]) -> None:
    seen: set[fx.Node] = set()
    for n in nodes:
        if n not in seen and n.graph is graph and len(n.users) == 0:
            seen.add(n)
            graph.erase_node(n)


def apply_w4a4_mlp_fusion_pass(graph: fx.Graph) -> int:
    """Rewrite matched W4A4 MLP subgraphs into runtime-shape-guarded opaque custom ops.

    Matches BOTH:
      - `vllm_w4a4_prequant_linear -> [view/reshape] -> silu_and_mul -> scaled_fp4_quant -> [view/reshape] -> vllm_w4a4_prequant_linear`
        (the actual FX graph emitted by `BlackwellNvFp4W4A4LinearKernel.apply_weights`)
      - `w4a4_linear / vllm_w4a4_linear -> silu_and_mul -> w4a4_linear / vllm_w4a4_linear`

    Both rewrite targets perform runtime `M <= 128`, `H <= 12288`, `I % 256 == 0` checks and
    fall back cleanly on prefill (`SymInt M > 128`) without crashing.
    """
    _ensure_guarded_fusion_ops()
    ns = getattr(torch.ops, "blackwell_nvfp4", None)
    if ns is None:
        return 0
    guarded_prequant_op = getattr(ns, "vllm_guarded_w4a4_prequant_mlp_prenorm", None)
    guarded_bf16_op = getattr(ns, "vllm_guarded_w4a4_mlp_prenorm", None)

    fused_count = 0

    # Pattern 1A: Actual vLLM V1 prequant FX graph (including optional single-user view/reshape wrappers):
    #   gu = vllm_w4a4_prequant_linear(x_fp4, x_sf, gu_w, gu_sf, gu_alpha, gu_out, gu_max_m, None, ...)
    #   [gu_view = view/reshape(gu)]
    #   act = silu_and_mul(gu_view)
    #   q = scaled_fp4_quant(act, dn_scale_inv, ...)
    #   mid_fp4_raw = getitem(q, 0); mid_sf = getitem(q, 1)
    #   [mid_fp4 = view/reshape(mid_fp4_raw)]
    #   dn = vllm_w4a4_prequant_linear(mid_fp4, mid_sf, dn_w, dn_sf, dn_alpha, dn_out, dn_max_m, None, ...)
    if guarded_prequant_op is not None:
        for dn_node in list(graph.nodes):
            if not _is_vllm_prequant_linear_node(dn_node) or len(dn_node.args) < 7:
                continue
            dn_bias = dn_node.args[7] if len(dn_node.args) > 7 else dn_node.kwargs.get("bias", None)
            if dn_bias is not None:
                continue
            mid_fp4_node, mid_fp4_views = _peel_single_user_views(dn_node.args[0])
            mid_sf_node, mid_sf_views = _peel_single_user_views(dn_node.args[1])
            if not (isinstance(mid_fp4_node, fx.Node) and isinstance(mid_sf_node, fx.Node)):
                continue
            if not (_is_getitem(mid_fp4_node, 0) and _is_getitem(mid_sf_node, 1)):
                continue
            q_node = mid_fp4_node.args[0]
            if q_node is not mid_sf_node.args[0] or not isinstance(q_node, fx.Node):
                continue
            if not _is_scaled_fp4_quant_node(q_node) or len(q_node.args) < 2:
                continue
            if len(mid_fp4_node.users) != 1 or len(mid_sf_node.users) != 1 or len(q_node.users) != 2:
                continue
            act_node, act_views = _peel_single_user_views(q_node.args[0])
            dn_in_scale_inv = q_node.args[1]
            if not isinstance(act_node, fx.Node) or not _is_silu_and_mul_node(act_node):
                continue
            if len(act_node.users) != 1 or not act_node.args:
                continue
            gu_node, gu_views = _peel_single_user_views(act_node.args[0])
            if not isinstance(gu_node, fx.Node) or not _is_vllm_prequant_linear_node(gu_node):
                continue
            if len(gu_node.users) != 1 or len(gu_node.args) < 7:
                continue
            gu_bias = gu_node.args[7] if len(gu_node.args) > 7 else gu_node.kwargs.get("bias", None)
            if gu_bias is not None:
                continue

            x_fp4, x_sf, gu_w, gu_sf, gu_alpha, gu_out_size, gu_max_m = gu_node.args[:7]
            _, _, dn_w, dn_sf, dn_alpha, dn_out_size, dn_max_m = dn_node.args[:7]
            exp_i = (int(gu_out_size) // 2) if isinstance(gu_out_size, int) and gu_out_size > 0 else None
            if not _is_valid_scaled_fp4_quant_kwargs(q_node, expected_n=exp_i):
                continue
            use_fi = bool(dn_node.args[9]) if len(dn_node.args) > 9 else False
            gu_mm = int(gu_max_m) if isinstance(gu_max_m, int) else 128
            dn_mm = int(dn_max_m) if isinstance(dn_max_m, int) else 128

            with graph.inserting_before(dn_node):
                fused = graph.call_function(
                    guarded_prequant_op.default if hasattr(guarded_prequant_op, "default") else guarded_prequant_op,
                    args=(
                        x_fp4,
                        x_sf,
                        gu_w,
                        gu_sf,
                        gu_alpha,
                        dn_w,
                        dn_sf,
                        dn_alpha,
                        dn_in_scale_inv,
                        gu_out_size,
                        dn_out_size,
                        gu_mm,
                        dn_mm,
                        use_fi,
                    ),
                )
                fused.meta.update(dn_node.meta)

            dn_node.replace_all_uses_with(fused)
            dead_list: List[fx.Node] = [dn_node]
            dead_list.extend(mid_fp4_views)
            dead_list.extend(mid_sf_views)
            dead_list.extend([mid_fp4_node, mid_sf_node, q_node])
            dead_list.extend(act_views)
            dead_list.append(act_node)
            dead_list.extend(gu_views)
            dead_list.append(gu_node)
            _erase_dead_nodes_safe(graph, dead_list)
            fused_count += 1

    # Pattern 1B: Direct BF16 w4a4_linear / vllm_w4a4_linear -> silu_and_mul -> w4a4_linear / vllm_w4a4_linear.
    if guarded_bf16_op is not None and (
        hasattr(ns, "w4a4_mlp_prenorm") or hasattr(ns, "w4a4_mlp_prenorm_fused_c")
    ):
        for dn_node in list(graph.nodes):
            if not _is_w4a4_linear_node(dn_node) or len(dn_node.args) < 5:
                continue
            dn_bias = dn_node.args[7] if len(dn_node.args) > 7 else dn_node.kwargs.get("bias", None)
            if dn_bias is not None:
                continue
            act_node, act_views = _peel_single_user_views(dn_node.args[0])
            if not isinstance(act_node, fx.Node) or not _is_silu_and_mul_node(act_node):
                continue
            if len(act_node.users) != 1 or not act_node.args:
                continue
            gu_node, gu_views = _peel_single_user_views(act_node.args[0])
            if not isinstance(gu_node, fx.Node) or not _is_w4a4_linear_node(gu_node):
                continue
            if len(gu_node.users) != 1 or len(gu_node.args) < 5:
                continue
            gu_bias = gu_node.args[7] if len(gu_node.args) > 7 else gu_node.kwargs.get("bias", None)
            if gu_bias is not None:
                continue

            x_arg, gu_w, gu_sf, gu_alpha, gu_in_scale_inv = gu_node.args[:5]
            _act, dn_w, dn_sf, dn_alpha, dn_in_scale_inv = dn_node.args[:5]
            dn_out_size = dn_node.args[5] if len(dn_node.args) > 5 else 0
            dn_max_m = dn_node.args[6] if len(dn_node.args) > 6 else 128
            use_fi = bool(dn_node.args[9]) if len(dn_node.args) > 9 else False
            if dn_out_size == 0 and "val" in dn_node.meta:
                dn_out_size = int(dn_node.meta["val"].shape[-1])

            with graph.inserting_before(dn_node):
                fused = graph.call_function(
                    guarded_bf16_op.default if hasattr(guarded_bf16_op, "default") else guarded_bf16_op,
                    args=(
                        x_arg,
                        gu_w,
                        gu_sf,
                        gu_alpha,
                        gu_in_scale_inv,
                        dn_w,
                        dn_sf,
                        dn_alpha,
                        dn_in_scale_inv,
                        dn_out_size,
                        dn_max_m,
                        use_fi,
                    ),
                )
                fused.meta.update(dn_node.meta)

            dn_node.replace_all_uses_with(fused)
            dead_list = [dn_node] + act_views + [act_node] + gu_views + [gu_node]
            _erase_dead_nodes_safe(graph, dead_list)
            fused_count += 1

    if fused_count > 0:
        graph.lint()
        logger.debug("[blackwell-nvfp4] Fused %d W4A4 MLP subgraphs in FX graph.", fused_count)
    return fused_count


def apply_fused_add_rmsnorm_fp4_pass(graph: fx.Graph) -> int:
    """Rewrite functional `auto_functionalized(fused_add_rms_norm) -> scaled_fp4_quant` sites.

    Uses runtime-shape-guarded pure-functional `vllm_guarded_fused_add_rmsnorm_fp4_quant`
    returning `(new_residual, out_fp4, out_sf)` with `float8_e4m3fn` scales so prefill
    (`SymInt M > 128` / `H > 8192`) never crashes and downstream consumers of `residual`
    are never corrupted by in-place aliasing.
    """
    if not _flag("BLACKWELL_NVFP4_FUSED_ADD_NORM_FP4", "1"):
        return 0
    _ensure_guarded_fusion_ops()
    ns = getattr(torch.ops, "blackwell_nvfp4", None)
    if ns is None or not hasattr(ns, "vllm_guarded_fused_add_rmsnorm_fp4_quant"):
        return 0
    if not hasattr(ns, "fused_add_rmsnorm_fp4_quant"):
        return 0
    guarded_op = ns.vllm_guarded_fused_add_rmsnorm_fp4_quant
    target_op = guarded_op.default if hasattr(guarded_op, "default") else guarded_op

    fused_count = 0
    for q_node in list(graph.nodes):
        if not _is_scaled_fp4_quant_node(q_node) or len(q_node.args) < 2:
            continue
        normed_node, scale_inv = q_node.args[0], q_node.args[1]
        if not isinstance(normed_node, fx.Node) or len(normed_node.users) != 1:
            continue

        # Match Inductor auto_functionalized(fused_add_rms_norm, input=..., residual=..., weight=..., epsilon=...)
        # where getitem(af, 1) is the normalized output and getitem(af, 2) is the updated residual.
        if not _is_getitem(normed_node, 1):
            continue
        af_node = normed_node.args[0]
        if not isinstance(af_node, fx.Node) or af_node.op != "call_function":
            continue
        if "auto_functionalized" not in _target_name(af_node.target) or not af_node.args:
            continue
        if "fused_add_rms_norm" not in _target_name(af_node.args[0]):
            continue

        # Verify all users of af_node are getitem(_, 1) or getitem(_, 2).
        res_getitem_nodes = []
        valid_users = True
        for user in af_node.users:
            if user is normed_node:
                continue
            if _is_getitem(user, 2):
                res_getitem_nodes.append(user)
            else:
                valid_users = False
                break
        if not valid_users:
            continue

        raw_x = af_node.kwargs.get("input")
        residual = af_node.kwargs.get("residual")
        norm_w = af_node.kwargs.get("weight")
        eps = af_node.kwargs.get("epsilon", 1e-6)
        if raw_x is None or residual is None or norm_w is None:
            continue

        # Enforce swizzled layout and unpadded padded_n matching our kernel contract.
        exp_h = None
        if isinstance(raw_x, fx.Node) and "val" in raw_x.meta and hasattr(raw_x.meta["val"], "shape"):
            exp_h = int(raw_x.meta["val"].shape[-1])
        if not _is_valid_scaled_fp4_quant_kwargs(q_node, expected_n=exp_h):
            continue

        # Verify all users of q_node are getitem(_, 0) (fp4) or getitem(_, 1) (sf).
        q_fp4_users = []
        q_sf_users = []
        q_valid = True
        for user in q_node.users:
            if _is_getitem(user, 0):
                q_fp4_users.append(user)
            elif _is_getitem(user, 1):
                q_sf_users.append(user)
            else:
                q_valid = False
                break
        if not q_valid:
            continue

        with graph.inserting_before(q_node):
            fused = graph.call_function(target_op, args=(raw_x, residual, norm_w, scale_inv, eps))
            fused.meta.update(q_node.meta)
            new_res_node = graph.call_function(operator.getitem, args=(fused, 0)) if res_getitem_nodes else None
            new_fp4_node = graph.call_function(operator.getitem, args=(fused, 1)) if q_fp4_users else None
            new_sf_node = graph.call_function(operator.getitem, args=(fused, 2)) if q_sf_users else None

        for u in res_getitem_nodes:
            u.replace_all_uses_with(new_res_node)
            graph.erase_node(u)
        for u in q_fp4_users:
            u.replace_all_uses_with(new_fp4_node)
            graph.erase_node(u)
        for u in q_sf_users:
            u.replace_all_uses_with(new_sf_node)
            graph.erase_node(u)
        graph.erase_node(q_node)
        graph.erase_node(normed_node)
        graph.erase_node(af_node)
        fused_count += 1

    if fused_count > 0:
        graph.lint()
    return fused_count


def _extract_fp8_mid_quant(
    mid_fp8_arg: Any,
    mid_sc_arg: Any,
) -> Optional[Tuple[fx.Node, Optional[Any], List[fx.Node]]]:
    """Match optional BF16 -> FP8 1x128 quantizer between `silu_and_mul` and `down_proj`.

    Returns `(act_node, down_in_scale_inv, dead_quant_nodes)` when matched.
    """
    if isinstance(mid_fp8_arg, fx.Node) and _is_silu_and_mul_node(mid_fp8_arg):
        if len(mid_fp8_arg.users) == 1:
            return (mid_fp8_arg, None, [])
        return None

    # Match tuple-returning quantizer: q = per_token_group_quant_fp8(act, ...) / quant_fp8(act, ...)
    if (
        isinstance(mid_fp8_arg, fx.Node)
        and isinstance(mid_sc_arg, fx.Node)
        and _is_getitem(mid_fp8_arg, 0)
        and _is_getitem(mid_sc_arg, 1)
        and mid_fp8_arg.args[0] is mid_sc_arg.args[0]
        and isinstance(mid_fp8_arg.args[0], fx.Node)
        and len(mid_fp8_arg.users) == 1
        and len(mid_sc_arg.users) == 1
        and len(mid_fp8_arg.args[0].users) == 2
    ):
        q_node = mid_fp8_arg.args[0]
        q_name = _target_name(q_node.target)
        if "fp8" in q_name and "quant" in q_name and q_node.args and isinstance(q_node.args[0], fx.Node):
            act_node = q_node.args[0]
            if _is_silu_and_mul_node(act_node) and len(act_node.users) == 1:
                return (act_node, None, [mid_fp8_arg, mid_sc_arg, q_node])

    # Match Inductor auto_functionalized(quant_bf16_to_fp8_1x128, x=act, out_fp8=..., out_scale=...)
    # where getitem(af, 1) is out_fp8 and getitem(af, 2) is out_scale.
    if (
        isinstance(mid_fp8_arg, fx.Node)
        and isinstance(mid_sc_arg, fx.Node)
        and _is_getitem(mid_fp8_arg, 1)
        and _is_getitem(mid_sc_arg, 2)
        and mid_fp8_arg.args[0] is mid_sc_arg.args[0]
        and isinstance(mid_fp8_arg.args[0], fx.Node)
        and len(mid_fp8_arg.users) == 1
        and len(mid_sc_arg.users) == 1
        and len(mid_fp8_arg.args[0].users) == 2
    ):
        af_q = mid_fp8_arg.args[0]
        if (
            af_q.op == "call_function"
            and "auto_functionalized" in _target_name(af_q.target)
            and af_q.args
            and "quant_bf16_to_fp8_1x128" in _target_name(af_q.args[0])
        ):
            act_node = af_q.kwargs.get("x")
            if isinstance(act_node, fx.Node) and _is_silu_and_mul_node(act_node) and len(act_node.users) == 1:
                return (act_node, None, [mid_fp8_arg, mid_sc_arg, af_q])
    return None


def apply_fp8_mlp_fusion_pass(graph: fx.Graph) -> int:
    """Rewrite matched pure-functional / auto_functionalized FP8 MLP subgraphs.

    Restricted to `scale_mode == 1` (`block128_scale=True`) unless a static `down_in_scale_inv`
    is explicitly proven, and never matches raw void in-place `fp8_swapab_gemm` nodes.
    """
    if not _flag("BLACKWELL_NVFP4_FP8", "1"):
        return 0
    _ensure_guarded_fusion_ops()
    ns = getattr(torch.ops, "blackwell_nvfp4", None)
    if ns is None or not hasattr(ns, "vllm_guarded_fp8_mlp_prenorm"):
        return 0
    if not (hasattr(ns, "fp8_fused_gate_up_swiglu_quant") and hasattr(ns, "fp8_swapab_gemm")):
        return 0
    guarded_op = ns.vllm_guarded_fp8_mlp_prenorm
    target_op = guarded_op.default if hasattr(guarded_op, "default") else guarded_op

    fused_count = 0
    for dn_node in list(graph.nodes):
        dn_info = _extract_fp8_linear_call(dn_node)
        if dn_info is None:
            continue
        mid_fp8_node, mid_sc_node, dn_w, dn_scale, dn_scale_mode, dn_res, dn_dead = dn_info
        if dn_res is not None or dn_scale_mode not in (0, 1):
            continue

        mid_match = _extract_fp8_mid_quant(mid_fp8_node, mid_sc_node)
        if mid_match is None:
            continue
        act_node, down_in_scale_inv, quant_dead = mid_match
        if not act_node.args or not isinstance(act_node.args[0], fx.Node):
            continue

        gu_out_node, gu_views = _peel_single_user_views(act_node.args[0])
        if not isinstance(gu_out_node, fx.Node) or len(gu_out_node.users) != 1:
            continue
        gu_info = _extract_fp8_linear_call(gu_out_node)
        if gu_info is None:
            continue
        act_fp8, act_scale, gu_w, gu_scale, gu_scale_mode, gu_res, gu_dead = gu_info
        if gu_res is not None or gu_scale_mode != dn_scale_mode:
            continue

        block128 = bool(gu_scale_mode == 1)
        # Never drop mid_sc_node or synthesize unit scale 1.0 for scale_mode == 0.
        if not block128 and down_in_scale_inv is None:
            continue

        with graph.inserting_before(dn_node):
            fused = graph.call_function(
                target_op,
                args=(act_fp8, act_scale, gu_w, gu_scale, dn_w, dn_scale, block128, down_in_scale_inv),
            )
            fused.meta.update(dn_node.meta)
        dn_node.replace_all_uses_with(fused)
        dead_list: List[fx.Node] = list(dn_dead) + list(quant_dead) + [act_node] + gu_views + list(gu_dead)
        _erase_dead_nodes_safe(graph, dead_list)
        fused_count += 1

    if fused_count > 0:
        graph.lint()
    return fused_count


class BlackwellMoEPdlBridge:
    """Runtime MoE PDL glue wrapper for vLLM FusedMoE around FlashInfer b12x."""

    @staticmethod
    def router_and_permute(
        hidden_states: torch.Tensor,
        router_w: torch.Tensor,
        top_k: int,
        **kwargs: Any,
    ):
        if not _flag("BLACKWELL_NVFP4_MOE_GLUE", "1"):
            return None
        ns = getattr(torch.ops, "blackwell_nvfp4", None)
        if ns is None or not hasattr(ns, "moe_router_topk_shared_permute_quant"):
            return None
        moe_mod = _try_import_v03_op("moe_glue")
        if moe_mod is None:
            return None
        return moe_mod.moe_router_topk_shared_permute_quant(
            hidden_states, router_w, top_k=top_k, **kwargs
        )

    @staticmethod
    def finalize(routed_out: torch.Tensor, m: int, k_eff: int, **kwargs: Any):
        if not _flag("BLACKWELL_NVFP4_MOE_GLUE", "1"):
            return None
        ns = getattr(torch.ops, "blackwell_nvfp4", None)
        if ns is None or not hasattr(ns, "moe_finalize_shared_res_norm"):
            return None
        moe_mod = _try_import_v03_op("moe_glue")
        if moe_mod is None:
            return None
        return moe_mod.moe_finalize_shared_res_norm(routed_out, M=m, k_eff=k_eff, **kwargs)

    @staticmethod
    def prefetch_next_layer_experts(
        expert_weights_base: torch.Tensor,
        num_experts: int,
        expert_stride_bytes: int,
        prefetch_bytes_per_expert: int,
        **kwargs: Any,
    ):
        if not _flag("BLACKWELL_NVFP4_MOE_PREFETCH", "1"):
            return None
        ns = getattr(torch.ops, "blackwell_nvfp4", None)
        if ns is None or not hasattr(ns, "moe_prefetch_experts_l2"):
            return None
        moe_mod = _try_import_v03_op("moe_glue")
        if moe_mod is None:
            return None
        return moe_mod.moe_prefetch_experts_l2(
            expert_weights_base,
            num_experts=num_experts,
            expert_stride_bytes=expert_stride_bytes,
            prefetch_bytes_per_expert=prefetch_bytes_per_expert,
            **kwargs,
        )


class BlackwellNvFp4MlpFusionPass:
    """Callable FX pass compatible with vLLM `VllmInductorPass` custom post-grad hooks."""

    def __call__(self, graph: fx.Graph, *args: Any, **kwargs: Any) -> None:
        apply_w4a4_mlp_fusion_pass(graph)
        apply_fused_add_rmsnorm_fp4_pass(graph)
        apply_fp8_mlp_fusion_pass(graph)
