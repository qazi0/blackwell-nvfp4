"""SM120a custom PTX Swap-AB + Split-K NVFP4 (W4A4) FFN and linear runner (1 <= M <= 128).

Supports:
  1. Post-norm fused 4-op FFN (Muse-Glimmer-1.5, Gemma-3):
       post_attention_layernorm + fp4_quant -> gate_up + SwiGLU + fp4_quant -> down_proj + post_ffn_norm + residual
  2. Pre-norm fused 3-op MLP (Qwen3, Qwen2.5, Qwen2, Llama-3, Mistral):
       fp4_quant -> gate_up + SwiGLU + fp4_quant -> down_proj
  3. Standalone Swap-AB + Split-K W4A4 NVFP4 linear (qkv_proj, o_proj, any N % 64 == 0, K % 256 == 0)

All kernels are PDL-chained, consume SGLang's exact in-memory layer.weight and
layer.weight_scale_interleaved (128x4 swizzled), and reuse a per-(device, stream)
28.5 MB static L2-resident scratch pool allocated outside CUDA graph capture.
"""

from __future__ import annotations

import os
from typing import Dict, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

_SCRATCH_BY_DEVICE: Dict[Tuple[int, int], Tuple[torch.Tensor, ...]] = {}
_MAX_M = 128
_MAX_K = 32768
_MAX_PARTIALS_FLOATS = 4 * _MAX_M * 12288  # 24 MB: covers SK <= 4, M <= 128, N <= 12288


@cache_once
def get_t4a_module():
    return load_jit(
        "sm120_nvfp4_swapab_v4",
        cuda_files=["gemm/sm120_nvfp4_swapab.cuh"],
        cuda_wrappers=[
            (
                "init_carveouts",
                "muse_sm120::MuseSm120Nvfp4Ops::init_carveouts",
            ),
            (
                "fused_rmsnorm_fp4_quant",
                "muse_sm120::MuseSm120Nvfp4Ops::fused_rmsnorm_fp4_quant",
            ),
            (
                "bf16_to_fp4_quant",
                "muse_sm120::MuseSm120Nvfp4Ops::bf16_to_fp4_quant",
            ),
            (
                "fused_gate_up_swiglu_fp4",
                "muse_sm120::MuseSm120Nvfp4Ops::fused_gate_up_swiglu_fp4",
            ),
            (
                "down_proj_splitk",
                "muse_sm120::MuseSm120Nvfp4Ops::down_proj_splitk",
            ),
            (
                "down_proj_splitk_res",
                "muse_sm120::MuseSm120Nvfp4Ops::down_proj_splitk_res",
            ),
            (
                "down_proj_splitk_postnorm_res",
                "muse_sm120::MuseSm120Nvfp4Ops::down_proj_splitk_postnorm_res",
            ),
        ],
        extra_cuda_cflags=["-O3"],
    )


def _current_stream_ptr(device: torch.device) -> int:
    if device.type != "cuda" or not torch.cuda.is_available():
        return 0
    return int(torch.cuda.current_stream(device).cuda_stream)


def _default_stream_ptr(device: torch.device) -> int:
    if device.type != "cuda" or not torch.cuda.is_available():
        return 0
    return int(torch.cuda.default_stream(device).cuda_stream)


def _get_scratch(device: torch.device) -> Tuple[torch.Tensor, ...]:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    stream_ptr = _current_stream_ptr(device)
    key = (idx, stream_ptr)
    bufs = _SCRATCH_BY_DEVICE.get(key)
    if bufs is not None:
        return bufs
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        default_bufs = _SCRATCH_BY_DEVICE.get((idx, _default_stream_ptr(device)))
        if default_bufs is not None:
            return default_bufs
        raise RuntimeError(
            "muse_sm120_t4a scratch pool was not pre-allocated before CUDA graph capture. "
            "Call warmup_t4a(device) on the capture or default stream prior to capture."
        )
    # Allocate once per (device, stream) outside CUDA graph capture; covers any H <= 8192, I <= 32768, N <= 12288.
    act_fp4 = torch.empty((_MAX_M * (_MAX_K // 2),), dtype=torch.uint8, device=device)
    act_sf = torch.zeros((128 * (_MAX_K // 16),), dtype=torch.uint8, device=device)
    mid_fp4 = torch.empty((_MAX_M * (_MAX_K // 2),), dtype=torch.uint8, device=device)
    mid_sf = torch.zeros((128 * (_MAX_K // 16),), dtype=torch.uint8, device=device)
    partials = torch.empty((_MAX_PARTIALS_FLOATS,), dtype=torch.float32, device=device)
    bufs = (act_fp4, act_sf, mid_fp4, mid_sf, partials)
    _SCRATCH_BY_DEVICE[key] = bufs
    return bufs


def _has_padded_w_sf(layer, n: int, k: int) -> bool:
    """Verify 128-row padded 128x4 swizzled NVFP4 weight scale capacity.

    SM120a sf_offset_128x4 indexes padded 128-row blocks even when N % 128 == 64
    (e.g. N=64, K=256 accesses up to byte 2,039 and requires >= 2,048 bytes).
    """
    w_sf = getattr(layer, "weight_scale_interleaved", None)
    if not isinstance(w_sf, torch.Tensor) or not w_sf.is_cuda or not w_sf.is_contiguous():
        return False
    if w_sf.element_size() != 1:
        return False
    min_elems = ((n + 127) // 128) * 128 * (k // 16)
    return w_sf.numel() >= min_elems


def warmup_t4a(device: torch.device) -> None:
    """Compile JIT module, set SMEM carveouts, and pre-allocate scratch outside CUDA graph capture."""
    mod = get_t4a_module()
    mod.init_carveouts()
    _get_scratch(device)


_WIDE_N_THRESHOLD = 8192
_DEFAULT_WIDE_MAX_M = 64


def _t4a_explicit_max_m() -> int | None:
    val = os.environ.get(
        "BLACKWELL_NVFP4_MAX_M",
        os.environ.get("SM120_NVFP4_MAX_M", os.environ.get("MUSE_TURBO_T4A_MAX_M")),
    )
    return max(0, min(_MAX_M, int(val))) if val is not None else None


def _t4a_max_m() -> int:
    explicit = _t4a_explicit_max_m()
    return explicit if explicit is not None else _MAX_M


def _t4a_wide_max_m() -> int:
    val = os.environ.get(
        "BLACKWELL_NVFP4_W4A4_WIDE_MAX_M",
        os.environ.get("SM120_NVFP4_WIDE_MAX_M"),
    )
    if val is not None:
        return max(0, min(_MAX_M, int(val)))
    return _DEFAULT_WIDE_MAX_M


def _t4a_linear_max_m(n: int) -> int:
    overall = _t4a_max_m()
    if n <= _WIDE_N_THRESHOLD:
        return overall
    return min(overall, _t4a_wide_max_m())


def _t4a_mlp_enabled() -> bool:
    return (
        os.environ.get("SM120_NVFP4_MLP", "0") == "1"
        or os.environ.get("MUSE_TURBO_SM120_MLP_T4A", "0") == "1"
    )


def _t4a_gemm_enabled() -> bool:
    return os.environ.get("SM120_NVFP4_GEMM", "0") == "1"


def can_run_t4a_ffn(layer, x: torch.Tensor) -> bool:
    """Check eligibility for Post-Norm 4-op fused FFN (Muse-Glimmer, Gemma-3)."""
    if x.ndim != 2 or x.dtype != torch.bfloat16 or not x.is_cuda:
        return False
    m, h = x.shape
    if m < 1 or m > _t4a_max_m() or h > 8192 or (h % 256) != 0:
        return False
    gu = layer.mlp.gate_up_proj
    dn = layer.mlp.down_proj
    if not (
        hasattr(gu, "weight_scale_interleaved")
        and hasattr(dn, "weight_scale_interleaved")
        and hasattr(gu, "input_scale_inv")
        and hasattr(dn, "input_scale_inv")
        and getattr(gu, "bias", None) is None
        and getattr(dn, "bias", None) is None
        and gu.weight.is_contiguous()
        and dn.weight.is_contiguous()
    ):
        return False
    i_dim = int(dn.weight.shape[1]) * 2
    if i_dim > _MAX_K or (i_dim % 256) != 0:
        return False
    if gu.weight.shape != (2 * i_dim, h // 2) or dn.weight.shape != (h, i_dim // 2):
        return False
    if not (
        hasattr(gu, "alpha")
        and hasattr(dn, "alpha")
        and _has_padded_w_sf(gu, 2 * i_dim, h)
        and _has_padded_w_sf(dn, h, i_dim)
    ):
        return False
    return True


def run_t4a_ffn(layer, hidden_states: torch.Tensor) -> torch.Tensor:
    """Run Post-Norm 4-op fused FFN: RMSNorm+FP4 -> GateUp+SwiGLU+FP4 -> DownProj+PostNorm+Residual."""
    m, h = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    x = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
    gu = layer.mlp.gate_up_proj
    dn = layer.mlp.down_proj
    i_dim = int(dn.weight.shape[1]) * 2

    mod = get_t4a_module()
    act_fp4_pool, act_sf_pool, mid_fp4_pool, mid_sf_pool, partials = _get_scratch(x.device)
    act_fp4 = act_fp4_pool[: m * (h // 2)].view(m, h // 2)
    act_sf = act_sf_pool[: 128 * (h // 16)].view(128, h // 16)
    mid_fp4 = mid_fp4_pool[: m * (i_dim // 2)].view(m, i_dim // 2)
    mid_sf = mid_sf_pool[: 128 * (i_dim // 16)].view(128, i_dim // 16)

    pre_norm = layer.post_attention_layernorm
    post_norm = layer.post_ffn_norm
    pre_eps = float(getattr(pre_norm, "variance_epsilon", getattr(pre_norm, "eps", 1e-5)))
    post_eps = float(getattr(post_norm, "variance_epsilon", getattr(post_norm, "eps", 1e-5)))

    out = torch.empty_like(x)
    mod.fused_rmsnorm_fp4_quant(
        x,
        pre_norm.weight.data,
        gu.input_scale_inv.data,
        pre_eps,
        act_fp4,
        act_sf,
    )
    mod.fused_gate_up_swiglu_fp4(
        act_fp4,
        act_sf,
        gu.weight.data,
        gu.weight_scale_interleaved.data,
        gu.alpha.data,
        dn.input_scale_inv.data,
        mid_fp4,
        mid_sf,
    )
    mod.down_proj_splitk_postnorm_res(
        mid_fp4,
        mid_sf,
        dn.weight.data,
        dn.weight_scale_interleaved.data,
        dn.alpha.data,
        post_norm.weight.data,
        x,
        post_eps,
        partials,
        out,
    )
    return out


def can_run_sm120_mlp(mlp, x: torch.Tensor) -> bool:
    """Check eligibility for generic Pre-Norm fused MLP (Qwen3, Qwen2.5, Qwen2, Llama-3, Mistral)."""
    if not _t4a_mlp_enabled():
        return False
    if not isinstance(x, torch.Tensor) or x.ndim != 2 or x.dtype != torch.bfloat16 or not x.is_cuda:
        return False
    m, h = int(x.shape[0]), int(x.shape[1])
    if m < 1 or m > _t4a_max_m() or h > 12288 or (h % 256) != 0:
        return False
    gu = mlp.gate_up_proj
    dn = mlp.down_proj
    if getattr(dn, "tp_size", 1) != 1:
        return False
    if not (
        hasattr(gu, "weight_scale_interleaved")
        and hasattr(dn, "weight_scale_interleaved")
        and hasattr(gu, "input_scale_inv")
        and hasattr(dn, "input_scale_inv")
        and getattr(gu, "bias", None) is None
        and getattr(dn, "bias", None) is None
        and getattr(gu, "weights_padding_cols", 0) == 0
        and getattr(dn, "weights_padding_cols", 0) == 0
        and gu.weight.is_contiguous()
        and dn.weight.is_contiguous()
    ):
        return False
    i_dim = int(dn.weight.shape[1]) * 2
    if i_dim > _MAX_K or (i_dim % 256) != 0:
        return False
    if gu.weight.shape != (2 * i_dim, h // 2) or dn.weight.shape != (h, i_dim // 2):
        return False
    if not (
        hasattr(gu, "alpha")
        and hasattr(dn, "alpha")
        and _has_padded_w_sf(gu, 2 * i_dim, h)
        and _has_padded_w_sf(dn, h, i_dim)
    ):
        return False
    return True


def run_sm120_mlp(mlp, hidden_states: torch.Tensor) -> torch.Tensor:
    """Run generic Pre-Norm fused MLP: FP4Quant -> GateUp+SwiGLU+FP4 -> DownProj Split-K."""
    m, h = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    x = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
    gu = mlp.gate_up_proj
    dn = mlp.down_proj
    i_dim = int(dn.weight.shape[1]) * 2

    mod = get_t4a_module()
    act_fp4_pool, act_sf_pool, mid_fp4_pool, mid_sf_pool, partials = _get_scratch(x.device)
    act_fp4 = act_fp4_pool[: m * (h // 2)].view(m, h // 2)
    act_sf = act_sf_pool[: 128 * (h // 16)].view(128, h // 16)
    mid_fp4 = mid_fp4_pool[: m * (i_dim // 2)].view(m, i_dim // 2)
    mid_sf = mid_sf_pool[: 128 * (i_dim // 16)].view(128, i_dim // 16)

    out = torch.empty_like(x)
    mod.bf16_to_fp4_quant(x, gu.input_scale_inv.data, act_fp4, act_sf)
    mod.fused_gate_up_swiglu_fp4(
        act_fp4,
        act_sf,
        gu.weight.data,
        gu.weight_scale_interleaved.data,
        gu.alpha.data,
        dn.input_scale_inv.data,
        mid_fp4,
        mid_sf,
    )
    mod.down_proj_splitk(
        mid_fp4,
        mid_sf,
        dn.weight.data,
        dn.weight_scale_interleaved.data,
        dn.alpha.data,
        partials,
        out,
    )
    return out


def can_run_sm120_w4a4_linear(layer, x: torch.Tensor, bias) -> bool:
    """Check eligibility for standalone Swap-AB + Split-K W4A4 NVFP4 GEMM (e.g. qkv_proj, o_proj)."""
    if not _t4a_gemm_enabled() or bias is not None:
        return False
    if not isinstance(x, torch.Tensor) or x.ndim != 2 or x.dtype != torch.bfloat16 or not x.is_cuda:
        return False
    m, k = int(x.shape[0]), int(x.shape[1])
    if getattr(layer, "weights_padding_cols", 0) != 0:
        return False
    n = int(layer.output_size_per_partition)
    if m < 1 or m > _t4a_linear_max_m(n) or k > _MAX_K or (k % 256) != 0:
        return False
    if n > 12288 or (n % 64) != 0:
        return False
    if layer.weight.shape != (n, k // 2) or not layer.weight.is_contiguous():
        return False
    if not (
        hasattr(layer, "input_scale_inv")
        and hasattr(layer, "alpha")
        and _has_padded_w_sf(layer, n, k)
    ):
        return False
    return True


def run_sm120_w4a4_linear(layer, x: torch.Tensor) -> torch.Tensor:
    """Run standalone Swap-AB + Split-K W4A4 NVFP4 GEMM."""
    m, k = int(x.shape[0]), int(x.shape[1])
    n = int(layer.output_size_per_partition)
    x_c = x if x.is_contiguous() else x.contiguous()

    mod = get_t4a_module()
    act_fp4_pool, act_sf_pool, _, _, partials = _get_scratch(x_c.device)
    act_fp4 = act_fp4_pool[: m * (k // 2)].view(m, k // 2)
    act_sf = act_sf_pool[: 128 * (k // 16)].view(128, k // 16)

    out = torch.empty((m, n), dtype=torch.bfloat16, device=x_c.device)
    mod.bf16_to_fp4_quant(x_c, layer.input_scale_inv.data, act_fp4, act_sf)
    mod.down_proj_splitk(
        act_fp4,
        act_sf,
        layer.weight.data,
        layer.weight_scale_interleaved.data,
        layer.alpha.data,
        partials,
        out,
    )
    return out
