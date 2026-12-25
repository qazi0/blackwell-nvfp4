"""Python wrappers, eligibility guards, and CPU references for SM120a MoE PDL Glue
and 100% Lossless Cross-Layer TMA Expert L2 Prefetch kernels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

try:
    import torch

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False

from .fp8 import FP8_E4M3_MAX, encode_e4m3fn_scalar

SCORING_SOFTMAX = 0
SCORING_SIGMOID = 1

QUANT_NONE = 0
QUANT_FP8_1X128 = 1
QUANT_NVFP4_128X4 = 2
QUANT_FP8_PER_TOKEN = 3

MAX_EXPERTS = 512
MAX_TOP_K = 16
MAX_HIDDEN = 8192


@dataclass
class MoeRouterPermuteResult:
    topk_ids: List[List[int]]
    topk_weights: List[List[float]]
    shared_gate_out: List[float]
    expert_counts: List[int]
    expert_offsets: List[int]
    sorted_token_ids: List[int]
    sorted_weights: List[float]
    inv_perm: List[List[int]]
    quant_bytes: Optional[List[List[int]]] = None
    quant_scales: Optional[object] = None


def _sf_offset_128x4(row: int, group: int, k_sf_pad: int) -> int:
    block_n = row >> 7
    block_k = group >> 2
    r_mod32 = row & 31
    r_div32 = (row >> 5) & 3
    g_mod4 = group & 3
    return block_n * (128 * k_sf_pad) + (block_k << 9) + (r_mod32 << 4) + (r_div32 << 2) + g_mod4


def _quant_e2m1_scalar(v: float) -> int:
    sign = 8 if (v < 0.0 or math.copysign(1.0, v) < 0.0) else 0
    a = abs(v)
    if a < 0.25:
        code = 0
    elif a < 0.75:
        code = 1
    elif a < 1.25:
        code = 2
    elif a < 1.75:
        code = 3
    elif a < 2.5:
        code = 4
    elif a < 3.5:
        code = 5
    elif a < 5.0:
        code = 6
    else:
        code = 7
    return sign | code


def moe_router_topk_shared_permute_quant_ref(
    hidden_states: Sequence[Sequence[float]],
    router_w: Sequence[Sequence[float]],
    top_k: int,
    router_bias: Optional[Sequence[float]] = None,
    correction_bias: Optional[Sequence[float]] = None,
    shared_gate_w: Optional[Sequence[float]] = None,
    shared_gate_scale: float = 1.0,
    routed_scaling_factor: float = 1.0,
    scoring_mode: int = SCORING_SOFTMAX,
    renormalize: bool = True,
    num_shared_append: int = 0,
    quant_mode: int = QUANT_NONE,
    nvfp4_scale_inv: Optional[float] = None,
    nvfp4_global_scale: float = 1.0,
) -> MoeRouterPermuteResult:
    """Pure-Python bit-deterministic reference matching sm120_moe_router_topk_shared_permute_quant.

    Note on NVFP4 scale convention (QUANT_NVFP4_128X4): `nvfp4_scale_inv` follows ModelOpt
    `input_scale_inv = 1.0 / input_global_scale` (`raw_sf = (amax / 6.0) * scale_inv`).
    `nvfp4_global_scale` is retained as a backward-compatible alias for `nvfp4_scale_inv`.
    """
    eff_scale_inv = float(nvfp4_global_scale if nvfp4_scale_inv is None else nvfp4_scale_inv)
    M = len(hidden_states)
    H = len(hidden_states[0])
    E = len(router_w)
    E_total = E + num_shared_append
    K_eff = top_k + num_shared_append
    M_pad = (M + 3) & ~3

    topk_ids: List[List[int]] = []
    topk_weights: List[List[float]] = []
    shared_gate_out: List[float] = []
    expert_counts = [0] * E_total
    local_slots: List[List[int]] = []

    quant_bytes: Optional[List[List[int]]] = None
    quant_scales: Optional[object] = None
    if quant_mode == QUANT_FP8_1X128:
        quant_bytes = [[0] * H for _ in range(M)]
        quant_scales = [[0.0] * M_pad for _ in range(H // 128)]
    elif quant_mode == QUANT_FP8_PER_TOKEN:
        quant_bytes = [[0] * H for _ in range(M)]
        quant_scales = [0.0] * M
    elif quant_mode == QUANT_NVFP4_128X4:
        k_sf_pad = ((H // 16) + 3) & ~3
        m_sf_pad = ((M + 127) // 128) * 128
        quant_bytes = [[0] * (H // 2) for _ in range(M)]
        quant_scales = [0] * (m_sf_pad * k_sf_pad)

    for m in range(M):
        h = hidden_states[m]
        if shared_gate_w is not None:
            sg_dot = sum(h[i] * shared_gate_w[i] for i in range(H))
            sg_val = (1.0 / (1.0 + math.exp(-sg_dot))) * shared_gate_scale
        else:
            sg_val = shared_gate_scale
        shared_gate_out.append(sg_val)

        logits = [
            sum(h[i] * router_w[e][i] for i in range(H))
            + (router_bias[e] if router_bias is not None else 0.0)
            for e in range(E)
        ]

        if scoring_mode == SCORING_SOFTMAX:
            finite_logits = [v for v in logits if not math.isnan(v)]
            lmax = max(finite_logits) if finite_logits else 0.0
            exps = [0.0 if (math.isnan(v) or math.isinf(lmax)) else math.exp(v - lmax) for v in logits]
            sum_exps = sum(exps)
            inv_sum = (1.0 / sum_exps) if sum_exps > 0.0 else 0.0
            probs = [v * inv_sum for v in exps]
        else:
            probs = [
                0.0 if math.isnan(v) else (0.0 if v < -80.0 else (1.0 if v > 80.0 else 1.0 / (1.0 + math.exp(-v))))
                for v in logits
            ]

        sel = [probs[e] + (correction_bias[e] if correction_bias is not None else 0.0) for e in range(E)]

        # Deterministic lowest-ID tie-breaking TopK (NaN / -inf treated as -inf; never OOB or duplicate).
        order = sorted(
            range(E),
            key=lambda e: (1 if math.isnan(sel[e]) else 0, 0.0 if math.isnan(sel[e]) else -sel[e], e),
        )
        chosen = order[:top_k]
        raw_w = [0.0 if math.isnan(probs[e]) else probs[e] for e in chosen]
        w_sum = sum(raw_w)
        mul = (routed_scaling_factor / w_sum) if (renormalize and w_sum > 1e-20) else routed_scaling_factor
        final_w = [w * mul for w in raw_w]

        ids_m = list(chosen)
        w_m = list(final_w)
        for s in range(num_shared_append):
            ids_m.append(E + s)
            w_m.append(sg_val)

        slots_m: List[int] = []
        for e in ids_m:
            slots_m.append(expert_counts[e])
            expert_counts[e] += 1

        topk_ids.append(ids_m)
        topk_weights.append(w_m)
        local_slots.append(slots_m)

        if quant_mode == QUANT_FP8_1X128 and quant_bytes is not None and isinstance(quant_scales, list):
            for b in range(H // 128):
                blk = h[b * 128 : (b + 1) * 128]
                amax = max(abs(v) for v in blk)
                sc = (amax / FP8_E4M3_MAX) if amax >= 1e-30 else 0.0
                inv_s = (FP8_E4M3_MAX / amax) if amax >= 1e-30 else 0.0
                quant_scales[b][m] = sc
                for j, v in enumerate(blk):
                    quant_bytes[m][b * 128 + j] = encode_e4m3fn_scalar(v * inv_s)
        elif quant_mode == QUANT_FP8_PER_TOKEN and quant_bytes is not None and isinstance(quant_scales, list):
            amax = max(abs(v) for v in h)
            sc = (amax / FP8_E4M3_MAX) if amax >= 1e-30 else 0.0
            inv_s = (FP8_E4M3_MAX / amax) if amax >= 1e-30 else 0.0
            quant_scales[m] = sc
            for j, v in enumerate(h):
                quant_bytes[m][j] = encode_e4m3fn_scalar(v * inv_s)
        elif quant_mode == QUANT_NVFP4_128X4 and quant_bytes is not None and isinstance(quant_scales, list):
            k_sf_pad = ((H // 16) + 3) & ~3
            for g16 in range(H // 16):
                blk = h[g16 * 16 : (g16 + 1) * 16]
                amax = max(abs(v) for v in blk)
                sf_byte = encode_e4m3fn_scalar((amax / 6.0) * eff_scale_inv) & 0x7F
                quant_scales[_sf_offset_128x4(m, g16, k_sf_pad)] = sf_byte
                exp = (sf_byte >> 3) & 0x0F
                man = sf_byte & 0x07
                sf_dec = (man * (2.0 ** -9)) if exp == 0 else ((1.0 + man * 0.125) * (2.0 ** (exp - 7)))
                inv_eff = (eff_scale_inv / sf_dec) if (sf_dec > 0.0 and eff_scale_inv > 0.0) else 0.0
                for j in range(8):
                    q0 = _quant_e2m1_scalar(blk[2 * j] * inv_eff)
                    q1 = _quant_e2m1_scalar(blk[2 * j + 1] * inv_eff)
                    quant_bytes[m][g16 * 8 + j] = q0 | (q1 << 4)

    expert_offsets = [0] * (E_total + 1)
    running = 0
    for e in range(E_total):
        expert_offsets[e] = running
        running += expert_counts[e]
    expert_offsets[E_total] = running

    total_slots = M * K_eff
    sorted_token_ids = [0] * total_slots
    sorted_weights = [0.0] * total_slots
    inv_perm = [[0] * K_eff for _ in range(M)]
    for m in range(M):
        for k in range(K_eff):
            e = topk_ids[m][k]
            gslot = expert_offsets[e] + local_slots[m][k]
            inv_perm[m][k] = gslot
            sorted_token_ids[gslot] = m
            sorted_weights[gslot] = topk_weights[m][k]

    return MoeRouterPermuteResult(
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        shared_gate_out=shared_gate_out,
        expert_counts=expert_counts,
        expert_offsets=expert_offsets,
        sorted_token_ids=sorted_token_ids,
        sorted_weights=sorted_weights,
        inv_perm=inv_perm,
        quant_bytes=quant_bytes,
        quant_scales=quant_scales,
    )


def moe_finalize_shared_res_norm_ref(
    routed_out: Sequence[Sequence[float]],
    M: int,
    k_eff: int,
    inv_perm: Optional[Sequence[Sequence[int]]] = None,
    topk_weights: Optional[Sequence[Sequence[float]]] = None,
    shared_out: Optional[Sequence[Sequence[float]]] = None,
    shared_gate: Optional[Sequence[float]] = None,
    residual: Optional[Sequence[Sequence[float]]] = None,
    norm_w: Optional[Sequence[float]] = None,
    eps: float = 1e-6,
) -> Tuple[List[List[float]], List[List[float]]]:
    """Pure-Python reference for sm120_moe_finalize_shared_res_norm_kernel.

    Returns (out, pre_norm_residual_out).
    """
    H = len(routed_out[0])
    out: List[List[float]] = [[0.0] * H for _ in range(M)]
    res_out: List[List[float]] = [[0.0] * H for _ in range(M)]

    for m in range(M):
        acc = [0.0] * H
        for k in range(k_eff):
            slot = inv_perm[m][k] if inv_perm is not None else (m * k_eff + k)
            w = topk_weights[m][k] if topk_weights is not None else 1.0
            row = routed_out[slot]
            for i in range(H):
                acc[i] += row[i] * w
        if shared_out is not None:
            sg = shared_gate[m] if shared_gate is not None else 1.0
            for i in range(H):
                acc[i] += shared_out[m][i] * sg
        if residual is not None:
            for i in range(H):
                acc[i] += residual[m][i]
        res_out[m] = list(acc)
        if norm_w is not None:
            inv_rms = 1.0 / math.sqrt(sum(v * v for v in acc) / H + eps)
            out[m] = [acc[i] * inv_rms * norm_w[i] for i in range(H)]
        else:
            out[m] = list(acc)
    return out, res_out


def moe_predict_prefetch_ids_ref(
    hidden_states: Sequence[Sequence[float]],
    next_router_w: Sequence[Sequence[float]],
    prefetch_k: int,
    max_unique_experts: int,
    next_router_bias: Optional[Sequence[float]] = None,
) -> List[int]:
    """Pure-Python reference for sm120_moe_predict_prefetch_ids_kernel."""
    E = len(next_router_w)
    H = len(hidden_states[0])
    active_set = set()
    for h in hidden_states:
        logits = [
            sum(h[i] * next_router_w[e][i] for i in range(H))
            + (next_router_bias[e] if next_router_bias is not None else 0.0)
            for e in range(E)
        ]
        order = sorted(
            range(E),
            key=lambda e: (1 if math.isnan(logits[e]) else 0, 0.0 if math.isnan(logits[e]) else -logits[e], e),
        )
        for e in order[:prefetch_k]:
            active_set.add(e)
    return sorted(active_set)[:max_unique_experts]


def is_moe_glue_eligible(M: int, H: int, E: int, top_k: int, num_shared_append: int = 0) -> bool:
    """Return True when MoE dimensions satisfy SM120a PDL glue constraints."""
    return (
        M >= 1
        and H >= 16
        and (H % 16 == 0)
        and H <= MAX_HIDDEN
        and 1 <= E <= MAX_EXPERTS
        and 1 <= top_k <= min(MAX_TOP_K, E)
        and num_shared_append >= 0
        and (E + num_shared_append) <= 544
    )


if _HAS_TORCH:
    def _register_moe_fakes() -> None:
        try:
            @torch.library.register_fake("blackwell_turbo::moe_router_topk_shared_permute_quant")
            def _fake_moe_router(*args):
                return None

            @torch.library.register_fake("blackwell_turbo::moe_finalize_shared_res_norm")
            def _fake_moe_finalize(*args):
                return None

            @torch.library.register_fake("blackwell_turbo::moe_prefetch_experts_l2")
            def _fake_moe_prefetch(*args):
                return None
        except RuntimeError:
            pass

    _register_moe_fakes()


def moe_router_topk_shared_permute_quant(
    hidden_states,
    router_w,
    top_k: int,
    router_bias=None,
    correction_bias=None,
    shared_gate_w=None,
    shared_gate_scale: float = 1.0,
    routed_scaling_factor: float = 1.0,
    nvfp4_scale_inv=None,
    nvfp4_global_scale=None,
    scoring_mode: int = SCORING_SOFTMAX,
    renormalize: bool = True,
    quant_mode: int = QUANT_NONE,
    num_shared_append: int = 0,
    out_buffers: Optional[dict] = None,
):
    """Fused PDL MoE router + shared gate + TopK + permutation table + optional activation quant.

    `nvfp4_scale_inv` follows ModelOpt `input_scale_inv = 1 / input_global_scale`
    (`nvfp4_global_scale` is accepted as a backward-compatible alias).
    """
    if not _HAS_TORCH:
        raise RuntimeError("PyTorch is required to call CUDA op moe_router_topk_shared_permute_quant")
    scale_inv_arg = nvfp4_scale_inv if nvfp4_scale_inv is not None else nvfp4_global_scale
    M, H = hidden_states.shape
    E = router_w.shape[0]
    E_total = E + num_shared_append
    K_eff = top_k + num_shared_append
    M_pad = (M + 3) & ~3
    dev = hidden_states.device
    buf = out_buffers if out_buffers is not None else {}

    topk_ids = buf.get("topk_ids", torch.empty((M, K_eff), dtype=torch.int32, device=dev))
    topk_weights = buf.get("topk_weights", torch.empty((M, K_eff), dtype=torch.float32, device=dev))
    shared_gate_out = buf.get(
        "shared_gate_out",
        torch.empty((M,), dtype=torch.float32, device=dev) if shared_gate_w is not None else None,
    )
    expert_counts = buf.get("expert_counts", torch.empty((E_total,), dtype=torch.int32, device=dev))
    expert_offsets = buf.get("expert_offsets", torch.empty((E_total + 1,), dtype=torch.int32, device=dev))
    sorted_token_ids = buf.get("sorted_token_ids", torch.empty((M * K_eff,), dtype=torch.int32, device=dev))
    sorted_weights = buf.get("sorted_weights", torch.empty((M * K_eff,), dtype=torch.float32, device=dev))
    inv_perm = buf.get("inv_perm", torch.empty((M, K_eff), dtype=torch.int32, device=dev))

    out_quant_bytes = buf.get("out_quant_bytes")
    out_quant_scales = buf.get("out_quant_scales")
    if quant_mode == QUANT_FP8_1X128:
        if out_quant_bytes is None:
            out_quant_bytes = torch.empty((M, H), dtype=torch.uint8, device=dev)
        if out_quant_scales is None:
            out_quant_scales = torch.empty((H // 128, M_pad), dtype=torch.float32, device=dev)
    elif quant_mode == QUANT_NVFP4_128X4:
        k_sf_pad = ((H // 16) + 3) & ~3
        m_sf_pad = ((M + 127) // 128) * 128
        if out_quant_bytes is None:
            out_quant_bytes = torch.empty((M, H // 2), dtype=torch.uint8, device=dev)
        if out_quant_scales is None:
            out_quant_scales = torch.zeros((m_sf_pad * k_sf_pad,), dtype=torch.uint8, device=dev)
    elif quant_mode == QUANT_FP8_PER_TOKEN:
        if out_quant_bytes is None:
            out_quant_bytes = torch.empty((M, H), dtype=torch.uint8, device=dev)
        if out_quant_scales is None:
            out_quant_scales = torch.empty((M,), dtype=torch.float32, device=dev)

    torch.ops.blackwell_turbo.moe_router_topk_shared_permute_quant(
        hidden_states, router_w, router_bias, correction_bias, shared_gate_w,
        float(shared_gate_scale), float(routed_scaling_factor), scale_inv_arg,
        int(scoring_mode), bool(renormalize), int(quant_mode), int(top_k), int(num_shared_append),
        topk_ids, topk_weights, shared_gate_out, expert_counts, expert_offsets,
        sorted_token_ids, sorted_weights, inv_perm, out_quant_bytes, out_quant_scales,
    )
    return {
        "topk_ids": topk_ids,
        "topk_weights": topk_weights,
        "shared_gate_out": shared_gate_out,
        "expert_counts": expert_counts,
        "expert_offsets": expert_offsets,
        "sorted_token_ids": sorted_token_ids,
        "sorted_weights": sorted_weights,
        "inv_perm": inv_perm,
        "out_quant_bytes": out_quant_bytes,
        "out_quant_scales": out_quant_scales,
    }


def moe_finalize_shared_res_norm(
    routed_out,
    M: int,
    k_eff: int,
    inv_perm=None,
    topk_weights=None,
    shared_out=None,
    shared_gate=None,
    residual=None,
    norm_w=None,
    eps: float = 1e-6,
    residual_out=None,
    out=None,
):
    """Arbitrary (H, top_k) PDL MoE finalize + shared gate + residual + optional next RMSNorm."""
    if not _HAS_TORCH:
        raise RuntimeError("PyTorch is required to call CUDA op moe_finalize_shared_res_norm")
    H = routed_out.shape[-1]
    if out is None:
        out = torch.empty((M, H), dtype=torch.bfloat16, device=routed_out.device)
    torch.ops.blackwell_turbo.moe_finalize_shared_res_norm(
        routed_out.reshape(-1, H), inv_perm, topk_weights, shared_out, shared_gate,
        residual, norm_w, float(eps), int(k_eff), residual_out, out,
    )
    return out, residual_out


def moe_prefetch_experts_l2(
    expert_weights_base,
    num_experts: int,
    expert_stride_bytes: int,
    prefetch_bytes_per_expert: int,
    max_total_bytes: int = 32 * 1024 * 1024,
    hidden_states=None,
    next_router_w=None,
    next_router_bias=None,
    prefetch_k: int = 8,
    max_unique_experts: int = 16,
    expert_ids_buf=None,
    num_unique_scratch=None,
):
    """100% lossless cross-layer TMA L2 prefetch for MoE expert weights."""
    if not _HAS_TORCH:
        raise RuntimeError("PyTorch is required to call CUDA op moe_prefetch_experts_l2")
    dev = expert_weights_base.device
    if expert_ids_buf is None:
        expert_ids_buf = torch.empty((max_unique_experts,), dtype=torch.int32, device=dev)
    if hidden_states is not None and num_unique_scratch is None:
        num_unique_scratch = torch.empty((1,), dtype=torch.int32, device=dev)
    torch.ops.blackwell_turbo.moe_prefetch_experts_l2(
        hidden_states, next_router_w, next_router_bias, expert_weights_base,
        expert_ids_buf, num_unique_scratch,
        int(num_experts), int(prefetch_k), int(max_unique_experts),
        int(expert_stride_bytes), int(prefetch_bytes_per_expert), int(max_total_bytes),
    )
    return expert_ids_buf, num_unique_scratch
