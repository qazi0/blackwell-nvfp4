"""Python wrappers, offline table builders, and exact CPU references for SM120a
Certified Exact Two-Stage Screened lm_head Kernels:
  1. EC-Screen (BF16 W_exact + NVFP4 shadow + 8-block Cauchy-Schwarz bounds + Higham slack)
     - 100% exact T=0 argmax (lowest-ID tie-break) + rare sparse fallback
     - 100% exact T>0 rejection sampling + exact top-p nucleus certification ([Z_lo, Z_hi])
  2. CSV-Decode (Draft-Seeded Spherical Clusters for already-NVFP4 or BF16 lm_head)
     - 100% exact T=0 argmax with draft-seeded lower bound e_best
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

from .fp8 import decode_e4m3fn_scalar, encode_e4m3fn_scalar

DEFAULT_GAMMA_H = 2.0e-4
EC_NUM_BLOCKS = 8
EC_ROWS_PER_TILE = 128
EC_TILE_TOPK = 8

_E2M1_TABLE = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]


def _quant_e2m1(v: float) -> int:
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


def _better(val_a: float, id_a: int, val_b: float, id_b: int) -> bool:
    if id_a < 0:
        return False
    if id_b < 0:
        return True
    a_nan = math.isnan(val_a)
    b_nan = math.isnan(val_b)
    if a_nan and b_nan:
        return id_a < id_b
    if a_nan:
        return False
    if b_nan:
        return True
    return (val_a > val_b) or (val_a == val_b and id_a < id_b)


# ============================================================================
# Engine 1: EC-Screen Offline Builder & Exact References (T=0 & T>0 / top-p)
# ============================================================================
@dataclass
class EcScreenTables:
    w_exact: List[List[float]]
    w_fp4: List[List[int]]      # [V, H // 2] packed E2M1x2
    w_sf: List[List[int]]       # [V, H // 16] E4M3FN scales
    w_global_scale: float
    e_norms: List[List[float]]  # [V, 8] certified residual norms
    w_norms: List[List[float]]  # [V, 8] exact block norms for Higham slack


def build_ec_screen_tables_ref(w_exact: Sequence[Sequence[float]]) -> EcScreenTables:
    """Build certified NVFP4 shadow + 8-block Cauchy-Schwarz bounds from exact BF16/FP32 W."""
    V = len(w_exact)
    H = len(w_exact[0])
    assert H % 128 == 0, f"H must be a multiple of 128, got {H}"

    max_abs = 0.0
    for row in w_exact:
        for v in row:
            av = abs(v)
            if av > max_abs:
                max_abs = av
    # Global scale maps tensor max to (448 * 6) -> w_deq = q * sf * w_global_scale.
    w_global_scale = (max_abs / (448.0 * 6.0)) if max_abs > 1e-30 else 1.0
    inv_global = 1.0 / w_global_scale

    w_fp4: List[List[int]] = [[0] * (H // 2) for _ in range(V)]
    w_sf: List[List[int]] = [[0] * (H // 16) for _ in range(V)]
    e_norms: List[List[float]] = [[0.0] * EC_NUM_BLOCKS for _ in range(V)]
    w_norms: List[List[float]] = [[0.0] * EC_NUM_BLOCKS for _ in range(V)]
    block_len = H // EC_NUM_BLOCKS

    for v in range(V):
        row = w_exact[v]
        w_shadow = [0.0] * H
        for g16 in range(H // 16):
            blk = row[g16 * 16 : (g16 + 1) * 16]
            amax = max(abs(x) for x in blk)
            sf_raw = (amax / 6.0) * inv_global
            sf_b = encode_e4m3fn_scalar(sf_raw) & 0x7F
            w_sf[v][g16] = sf_b
            eff_scale = decode_e4m3fn_scalar(sf_b) * w_global_scale
            inv_eff = (1.0 / eff_scale) if eff_scale > 0.0 else 0.0
            for j in range(8):
                q0 = _quant_e2m1(blk[2 * j] * inv_eff)
                q1 = _quant_e2m1(blk[2 * j + 1] * inv_eff)
                w_fp4[v][g16 * 8 + j] = q0 | (q1 << 4)
                w_shadow[g16 * 16 + 2 * j] = _E2M1_TABLE[q0] * eff_scale
                w_shadow[g16 * 16 + 2 * j + 1] = _E2M1_TABLE[q1] * eff_scale

        for b in range(EC_NUM_BLOCKS):
            start = b * block_len
            end = start + block_len
            err_sq = 0.0
            w_sq = 0.0
            for k in range(start, end):
                d = row[k] - w_shadow[k]
                err_sq += d * d
                w_sq += row[k] * row[k]
            e_norms[v][b] = math.sqrt(err_sq) * 1.0001 + 1e-7
            w_norms[v][b] = math.sqrt(w_sq)

    return EcScreenTables(
        w_exact=[list(r) for r in w_exact],
        w_fp4=w_fp4,
        w_sf=w_sf,
        w_global_scale=w_global_scale,
        e_norms=e_norms,
        w_norms=w_norms,
    )


def _decode_nvfp4_row_dot(
    fp4_row: Sequence[int],
    sf_row: Sequence[int],
    w_global_scale: float,
    x_row: Sequence[float],
) -> float:
    acc = 0.0
    for g16, sf_b in enumerate(sf_row):
        eff = decode_e4m3fn_scalar(sf_b) * w_global_scale
        sub = 0.0
        base_b = g16 * 8
        base_x = g16 * 16
        for j in range(8):
            byte_val = fp4_row[base_b + j]
            sub += _E2M1_TABLE[byte_val & 0x0F] * x_row[base_x + 2 * j]
            sub += _E2M1_TABLE[(byte_val >> 4) & 0x0F] * x_row[base_x + 2 * j + 1]
        acc += sub * eff
    return acc


def ec_screen_exact_argmax_ref(
    x_row: Sequence[float],
    tables: EcScreenTables,
    cand_k: int = 32,
    gamma_h: float = DEFAULT_GAMMA_H,
) -> Tuple[int, float, bool, int]:
    """Exact two-stage EC-Screen argmax with certified sparse fallback.

    Returns (best_token_id, best_exact_logit, certified_fast_path, exact_rows_evaluated).
    """
    V = len(tables.w_exact)
    H = len(x_row)
    block_len = H // EC_NUM_BLOCKS
    x_norms = [
        math.sqrt(sum(v * v for v in x_row[b * block_len : (b + 1) * block_len])) * 1.0001 + 1e-7
        for b in range(EC_NUM_BLOCKS)
    ]

    uppers = [0.0] * V
    for v in range(V):
        s_v = _decode_nvfp4_row_dot(tables.w_fp4[v], tables.w_sf[v], tables.w_global_scale, x_row)
        bound = sum(
            (tables.e_norms[v][b] + gamma_h * tables.w_norms[v][b]) * x_norms[b]
            for b in range(EC_NUM_BLOCKS)
        )
        u_v = s_v + bound
        uppers[v] = 3.4028234663852886e+38 if math.isnan(u_v) else u_v

    order = sorted(range(V), key=lambda v: (-uppers[v], v))
    k_eff = min(cand_k, V)
    cands = order[:k_eff]
    u_outside = uppers[order[k_eff]] if k_eff < V else float("-inf")

    best_id = -1
    best_val = float("-inf")
    evaluated = 0
    for v in cands:
        dot = sum(tables.w_exact[v][i] * x_row[i] for i in range(H))
        evaluated += 1
        if _better(dot, v, best_val, best_id):
            best_val = dot
            best_id = v

    certified = (
        best_id >= 0
        and not math.isnan(best_val)
        and not math.isnan(u_outside)
        and best_val > u_outside
    )
    if not certified:
        cand_set = set(cands)
        thresh = best_val
        for v in range(V):
            if v not in cand_set and (math.isnan(uppers[v]) or math.isnan(thresh) or uppers[v] >= thresh):
                dot = sum(tables.w_exact[v][i] * x_row[i] for i in range(H))
                evaluated += 1
                if _better(dot, v, best_val, best_id):
                    best_val = dot
                    best_id = v

    if best_id < 0 or best_id >= V:
        best_id = 0
    return best_id, best_val, certified, evaluated


def ec_screen_exact_reject_ref(
    x_row: Sequence[float],
    tables: EcScreenTables,
    draft_token: int,
    q_draft_prob: float,
    u_rand: float,
    temperature: float = 1.0,
    top_p: float = 1.0,
    cand_k: int = 64,
    gamma_h: float = DEFAULT_GAMMA_H,
) -> Tuple[bool, bool, float, float]:
    """Exact T > 0 speculative rejection + exact top-p nucleus certification.

    Bounds the full partition function Z in [Z_lo, Z_hi] using exact logits on the
    screened candidate set S (which always includes draft_token) and certified
    upper bounds U_outside on V \\ S:
      - Z_lo = sum_{v in S} exp((z_v - m) / T)
      - Z_hi = Z_lo + (V - |S|) * exp((u_outside - m) / T)
    For top_p < 1.0, also certifies exact nucleus membership by checking that the
    minimal nucleus cutoff index k_lo under Z_lo equals k_hi under Z_hi and every
    row outside S is strictly below the cutoff logit!

    Returns (accepted, certified_without_full_fallback, p_lo, p_hi).
    """
    V = len(tables.w_exact)
    H = len(x_row)
    inv_t = 1.0 / max(temperature, 1e-6)
    block_len = H // EC_NUM_BLOCKS
    x_norms = [
        math.sqrt(sum(v * v for v in x_row[b * block_len : (b + 1) * block_len])) * 1.0001 + 1e-7
        for b in range(EC_NUM_BLOCKS)
    ]

    uppers = [0.0] * V
    for v in range(V):
        s_v = _decode_nvfp4_row_dot(tables.w_fp4[v], tables.w_sf[v], tables.w_global_scale, x_row)
        bound = sum(
            (tables.e_norms[v][b] + gamma_h * tables.w_norms[v][b]) * x_norms[b]
            for b in range(EC_NUM_BLOCKS)
        )
        uppers[v] = s_v + bound

    order = sorted(range(V), key=lambda v: (-uppers[v], v))
    k_eff = min(cand_k, V)
    cand_set = set(order[:k_eff])
    cand_set.add(draft_token)
    u_outside = float("-inf")
    for v in order:
        if v not in cand_set:
            u_outside = uppers[v]
            break

    exact_map = {
        v: sum(tables.w_exact[v][i] * x_row[i] for i in range(H))
        for v in cand_set
    }
    m_max = max(max(exact_map.values()), u_outside)
    sorted_s = sorted(exact_map.items(), key=lambda kv: (-kv[1], kv[0]))

    w_s = [(vid, math.exp((z - m_max) * inv_t)) for vid, z in sorted_s]
    z_lo = sum(w for _, w in w_s)
    rem_count = V - len(cand_set)
    tail_hi = (rem_count * math.exp((u_outside - m_max) * inv_t)) if rem_count > 0 else 0.0
    z_hi = z_lo + tail_hi

    if top_p >= 1.0:
        w_draft = math.exp((exact_map[draft_token] - m_max) * inv_t)
        p_lo = w_draft / z_hi
        p_hi = w_draft / z_lo
        thresh = u_rand * q_draft_prob
        if p_lo >= thresh:
            return True, True, p_lo, p_hi
        if p_hi < thresh:
            return False, True, p_lo, p_hi
    else:
        # Exact top-p nucleus certification: check k_lo == k_hi AND all outside rows < cutoff.
        def _find_cutoff(z_denom: float) -> Tuple[int, float]:
            cum = 0.0
            for idx, (_, w) in enumerate(w_s):
                cum += w / z_denom
                if cum >= top_p:
                    return idx, cum
            return len(w_s) - 1, cum

        k_lo, _ = _find_cutoff(z_lo)
        k_hi, _ = _find_cutoff(z_hi)
        if k_lo == k_hi and (sorted_s[k_lo][1] > u_outside):
            nuc_ids = {sorted_s[i][0] for i in range(k_lo + 1)}
            if draft_token not in nuc_ids:
                return False, True, 0.0, 0.0
            z_nuc = sum(w_s[i][1] for i in range(k_lo + 1))
            w_draft = math.exp((exact_map[draft_token] - m_max) * inv_t)
            p_exact = w_draft / z_nuc
            return (p_exact >= u_rand * q_draft_prob), True, p_exact, p_exact

    # Exact full fallback when u_rand straddles [p_lo, p_hi] or top_p boundary is uncertified.
    all_logits = [sum(tables.w_exact[v][i] * x_row[i] for i in range(H)) for v in range(V)]
    m_all = max(all_logits)
    exps = [math.exp((z - m_all) * inv_t) for z in all_logits]
    z_all = sum(exps)
    if top_p < 1.0:
        idx_order = sorted(range(V), key=lambda v: (-all_logits[v], v))
        cum = 0.0
        nuc = []
        for vid in idx_order:
            nuc.append(vid)
            cum += exps[vid] / z_all
            if cum >= top_p:
                break
        if draft_token not in nuc:
            return False, False, 0.0, 0.0
        p_exact = exps[draft_token] / sum(exps[vid] for vid in nuc)
    else:
        p_exact = exps[draft_token] / z_all
    return (p_exact >= u_rand * q_draft_prob), False, p_exact, p_exact


# ============================================================================
# Engine 2: CSV-Decode Offline Builder & Exact Reference (NVFP4 Or BF16)
# ============================================================================
@dataclass
class CsvClusterTables:
    w_reordered: List[List[float]]
    centroids: List[List[float]]
    cluster_radii: List[float]
    cluster_offsets: List[int]
    cluster_orig_ids: List[int]
    orig_to_reordered: List[int]


def build_csv_clusters_ref(
    w_exact: Sequence[Sequence[float]],
    num_clusters: int,
    iters: int = 8,
    gamma_h: float = DEFAULT_GAMMA_H,
) -> CsvClusterTables:
    """Partition W [V, H] into C spherical clusters with airtight Cauchy-Schwarz + Higham radii."""
    V = len(w_exact)
    H = len(w_exact[0])
    C = max(1, min(num_clusters, V))

    # Deterministic stride initialization across V.
    step = max(1, V // C)
    centroids = [list(w_exact[(c * step) % V]) for c in range(C)]
    assign = [0] * V

    for _ in range(iters):
        changed = False
        for v in range(V):
            row = w_exact[v]
            best_c = 0
            best_d2 = float("inf")
            for c in range(C):
                cen = centroids[c]
                d2 = sum((row[k] - cen[k]) ** 2 for k in range(H))
                if d2 < best_d2:
                    best_d2 = d2
                    best_c = c
            if assign[v] != best_c:
                assign[v] = best_c
                changed = True

        sums = [[0.0] * H for _ in range(C)]
        counts = [0] * C
        for v in range(V):
            c = assign[v]
            counts[c] += 1
            row = w_exact[v]
            for k in range(H):
                sums[c][k] += row[k]
        for c in range(C):
            if counts[c] > 0:
                inv = 1.0 / counts[c]
                centroids[c] = [sums[c][k] * inv for k in range(H)]
        if not changed:
            break

    buckets: List[List[int]] = [[] for _ in range(C)]
    for v, c in enumerate(assign):
        buckets[c].append(v)

    w_reordered: List[List[float]] = []
    cluster_orig_ids: List[int] = []
    orig_to_reordered = [0] * V
    cluster_offsets = [0]
    cluster_radii = [0.0] * C

    for c in range(C):
        cen = centroids[c]
        cen_norm = math.sqrt(sum(v * v for v in cen))
        max_r = 0.0
        for orig_v in buckets[c]:
            row = w_exact[orig_v]
            orig_to_reordered[orig_v] = len(w_reordered)
            w_reordered.append(list(row))
            cluster_orig_ids.append(orig_v)
            diff_norm = math.sqrt(sum((row[k] - cen[k]) ** 2 for k in range(H)))
            row_norm = math.sqrt(sum(row[k] * row[k] for k in range(H)))
            safe_r = (diff_norm + gamma_h * (row_norm + cen_norm)) * 1.0001 + 1e-7
            if safe_r > max_r:
                max_r = safe_r
        cluster_radii[c] = max_r
        cluster_offsets.append(len(w_reordered))

    return CsvClusterTables(
        w_reordered=w_reordered,
        centroids=centroids,
        cluster_radii=cluster_radii,
        cluster_offsets=cluster_offsets,
        cluster_orig_ids=cluster_orig_ids,
        orig_to_reordered=orig_to_reordered,
    )


def csv_decode_exact_argmax_ref(
    x_row: Sequence[float],
    tables: CsvClusterTables,
    seed_orig_ids: Optional[Sequence[int]] = None,
) -> Tuple[int, float, int]:
    """Draft-seeded exact CSV-Decode argmax over clustered vocabulary.

    Returns (best_orig_token_id, best_exact_logit, num_active_clusters).
    """
    H = len(x_row)
    V = len(tables.w_reordered)
    C = len(tables.centroids)
    x_norm = math.sqrt(sum(v * v for v in x_row)) * 1.0001 + 1e-7

    if seed_orig_ids:
        seed_rows = [tables.orig_to_reordered[oid] for oid in seed_orig_ids if 0 <= oid < V]
    else:
        seed_rows = list(range(min(16, V)))

    best_val = float("-inf")
    best_id = -1
    for r in seed_rows:
        dot = sum(tables.w_reordered[r][k] * x_row[k] for k in range(H))
        oid = tables.cluster_orig_ids[r]
        if _better(dot, oid, best_val, best_id):
            best_val = dot
            best_id = oid

    active_clusters = 0
    for c in range(C):
        dot_c = sum(tables.centroids[c][k] * x_row[k] for k in range(H))
        upper_c = dot_c + tables.cluster_radii[c] * x_norm
        if math.isnan(upper_c) or math.isnan(best_val) or upper_c >= best_val:
            active_clusters += 1
            for r in range(tables.cluster_offsets[c], tables.cluster_offsets[c + 1]):
                dot = sum(tables.w_reordered[r][k] * x_row[k] for k in range(H))
                oid = tables.cluster_orig_ids[r]
                if _better(dot, oid, best_val, best_id):
                    best_val = dot
                    best_id = oid

    if best_id < 0 or best_id >= V:
        best_id = 0
    return best_id, best_val, active_clusters


# Phase 3 SM120a silicon profiling proved EC-Screen beats dense BF16 lm_head by 1.57x-1.59x
# at M=1..4, while dense GEMM wins at M >= 8. Default fast-path routing gates to M <= 4.
EC_SCREEN_FAST_MAX_M = 4
# CSV-Decode fast-path default cap (5.48x @ M=1, 2.0x+ @ M=8; raise via BLACKWELL_NVFP4_CSV_MAX_M
# once batched union-cluster break-even M is validated on target model weights).
CSV_DECODE_FAST_MAX_M = 8


def _e2m1_lut_torch(device):
    return torch.tensor(_E2M1_TABLE, dtype=torch.float32, device=device)


def dequant_nvfp4_rows_torch(
    w_fp4: "torch.Tensor",
    w_sf: "torch.Tensor",
    w_global_scale: "torch.Tensor",
) -> "torch.Tensor":
    """Dequantize row-major NVFP4 `[R, H // 2]` + E4M3FN scales `[R, H // 16]` -> FP32 `[R, H]`."""
    if not _HAS_TORCH:
        raise RuntimeError("PyTorch is required for dequant_nvfp4_rows_torch")
    dev = w_fp4.device
    lut = _e2m1_lut_torch(dev)
    w_u8 = w_fp4.view(torch.uint8)
    lo = lut[(w_u8 & 0x0F).to(torch.long)]
    hi = lut[((w_u8 >> 4) & 0x0F).to(torch.long)]
    # Interleave [lo, hi] along last dim -> [R, H]
    vals = torch.stack((lo, hi), dim=-1).reshape(int(w_u8.shape[0]), -1)
    sf_u8 = w_sf.view(torch.uint8)
    # Match kernel saturated scale clamp: map E4M3FN NaN byte 0x7F -> 0x7E (448.0f).
    sf_clean = torch.where((sf_u8 & 0x7F) == 0x7F, sf_u8 ^ 1, sf_u8)
    sf_f32 = sf_clean.view(torch.float8_e4m3fn).to(torch.float32)
    gscale = float(w_global_scale.reshape(-1)[0].item())
    eff = (sf_f32 * gscale).unsqueeze(-1)
    return (vals.reshape(int(w_u8.shape[0]), -1, 16) * eff).reshape(int(w_u8.shape[0]), -1)


def build_csv_clusters_torch(
    w_weight: "torch.Tensor",
    *,
    num_clusters: int = 256,
    iters: int = 10,
    gamma_h: float = DEFAULT_GAMMA_H,
    is_nvfp4: bool = False,
    w_sf: Optional["torch.Tensor"] = None,
    w_global_scale: Optional["torch.Tensor"] = None,
    chunk_rows: int = 32768,
) -> dict:
    """Fast vectorized PyTorch (CPU or CUDA) builder for certified CSV-Decode spherical clusters.

    Computes exact radii against the actual BF16-rounded centroids stored on device plus
    Higham rounding margin (`gamma_h * (||w||_2 + ||c||_2)`) and `* 1.0001 + 1e-7`,
    guaranteeing 100% mathematically lossless exact argmax for both NVFP4 and BF16 lm_head.
    """
    if not _HAS_TORCH:
        raise RuntimeError("PyTorch is required for build_csv_clusters_torch")
    dev = w_weight.device
    V = int(w_weight.shape[0])
    H = int(w_weight.shape[1]) * 2 if is_nvfp4 else int(w_weight.shape[1])
    C = max(1, min(int(num_clusters), V))
    if is_nvfp4:
        if w_sf is None or w_global_scale is None:
            raise ValueError("is_nvfp4=True requires w_sf and w_global_scale")
        w_sf_c = w_sf.contiguous()
        w_gs_c = w_global_scale.reshape(1).to(dtype=torch.float32, device=dev).contiguous()
    else:
        w_sf_c = None
        w_gs_c = None
    w_c = w_weight.contiguous()

    def _get_f32_chunk(start: int, end: int) -> "torch.Tensor":
        if is_nvfp4:
            return dequant_nvfp4_rows_torch(w_c[start:end], w_sf_c[start:end], w_gs_c)
        return w_c[start:end].to(torch.float32)

    # Deterministic stride initialization across V.
    step = max(1, V // C)
    init_idx = torch.tensor([(c * step) % V for c in range(C)], dtype=torch.long, device=dev)
    if is_nvfp4:
        centroids = dequant_nvfp4_rows_torch(w_c[init_idx], w_sf_c[init_idx], w_gs_c)
    else:
        centroids = w_c[init_idx].to(torch.float32).clone()

    assign = torch.zeros((V,), dtype=torch.long, device=dev)
    for _ in range(max(1, int(iters))):
        c_norm2 = (centroids * centroids).sum(dim=-1)  # [C]
        sums = torch.zeros((C, H), dtype=torch.float32, device=dev)
        counts = torch.zeros((C,), dtype=torch.long, device=dev)
        changed = False
        for s in range(0, V, chunk_rows):
            e = min(V, s + chunk_rows)
            blk = _get_f32_chunk(s, e)  # [B, H]
            # argmin ||x - c||^2 = argmin (||c||^2 - 2 x.c)
            dots = torch.matmul(blk, centroids.T)  # [B, C]
            dist_score = c_norm2.unsqueeze(0) - 2.0 * dots
            blk_assign = dist_score.argmin(dim=-1)
            if not changed and not torch.equal(blk_assign, assign[s:e]):
                changed = True
            assign[s:e] = blk_assign
            sums.index_add_(0, blk_assign, blk)
            counts.index_add_(0, blk_assign, torch.ones_like(blk_assign))
        non_empty = counts > 0
        if non_empty.any():
            centroids[non_empty] = sums[non_empty] / counts[non_empty].to(torch.float32).unsqueeze(-1)
        if not changed:
            break

    # Store centroids in BF16 and measure certified radii strictly against BF16-rounded centroids!
    centroids_bf16 = centroids.to(torch.bfloat16).contiguous()
    centroids_eval = centroids_bf16.to(torch.float32)
    cen_norms = torch.linalg.vector_norm(centroids_eval, dim=-1)  # [C]

    # Stable cluster ordering: group rows by assigned cluster ID.
    perm = torch.argsort(assign, stable=True)
    counts = torch.bincount(assign, minlength=C)
    cluster_offsets = torch.zeros((C + 1,), dtype=torch.int32, device=dev)
    cluster_offsets[1:] = torch.cumsum(counts, dim=0).to(torch.int32)
    cluster_orig_ids = perm.to(torch.int32).contiguous()
    orig_to_reordered = torch.empty((V,), dtype=torch.int32, device=dev)
    orig_to_reordered[perm] = torch.arange(V, dtype=torch.int32, device=dev)

    w_reordered = w_c[perm].contiguous()
    w_sf_reordered = w_sf_c[perm].contiguous() if is_nvfp4 and w_sf_c is not None else None

    # Compute airtight per-cluster Cauchy-Schwarz + Higham radii in chunks.
    cluster_radii = torch.zeros((C,), dtype=torch.float32, device=dev)
    assign_reord = assign[perm]
    for s in range(0, V, chunk_rows):
        e = min(V, s + chunk_rows)
        if is_nvfp4:
            blk = dequant_nvfp4_rows_torch(w_reordered[s:e], w_sf_reordered[s:e], w_gs_c)
        else:
            blk = w_reordered[s:e].to(torch.float32)
        c_ids = assign_reord[s:e]
        diff = blk - centroids_eval[c_ids]
        diff_norm = torch.linalg.vector_norm(diff, dim=-1)
        row_norm = torch.linalg.vector_norm(blk, dim=-1)
        safe_r = (diff_norm + float(gamma_h) * (row_norm + cen_norms[c_ids])) * 1.0001 + 1.0e-7
        cluster_radii.scatter_reduce_(0, c_ids, safe_r, reduce="amax", include_self=True)

    return {
        "w_reordered": w_reordered,
        "w_sf_reordered": w_sf_reordered,
        "w_global_scale": w_gs_c,
        "centroids": centroids_bf16,
        "cluster_radii": cluster_radii.contiguous(),
        "cluster_offsets": cluster_offsets.contiguous(),
        "cluster_orig_ids": cluster_orig_ids,
        "orig_to_reordered": orig_to_reordered.contiguous(),
        "is_nvfp4": bool(is_nvfp4),
    }


def build_ec_screen_tables_torch(
    w_exact_bf16: "torch.Tensor",
    *,
    chunk_rows: int = 16384,
) -> dict:
    """Fast vectorized PyTorch (CPU or CUDA) builder for certified EC-Screen NVFP4 shadow tables."""
    if not _HAS_TORCH:
        raise RuntimeError("PyTorch is required for build_ec_screen_tables_torch")
    dev = w_exact_bf16.device
    w_c = w_exact_bf16.contiguous()
    V, H = int(w_c.shape[0]), int(w_c.shape[1])
    if (H % 128) != 0:
        raise ValueError(f"EC-Screen requires H % 128 == 0, got {H}")

    max_abs = float(w_c.abs().amax().to(torch.float32).item())
    w_global_scale_val = (max_abs / (448.0 * 6.0)) if max_abs > 1e-30 else 1.0
    inv_global = 1.0 / w_global_scale_val
    w_global_scale = torch.tensor([w_global_scale_val], dtype=torch.float32, device=dev)

    w_fp4 = torch.empty((V, H // 2), dtype=torch.uint8, device=dev)
    w_sf = torch.empty((V, H // 16), dtype=torch.uint8, device=dev)
    e_norms = torch.empty((V, EC_NUM_BLOCKS), dtype=torch.float32, device=dev)
    w_norms = torch.empty((V, EC_NUM_BLOCKS), dtype=torch.float32, device=dev)

    e2m1_pos_mids = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=torch.float32, device=dev)
    lut = _e2m1_lut_torch(dev)
    block_len = H // EC_NUM_BLOCKS

    for s in range(0, V, chunk_rows):
        e = min(V, s + chunk_rows)
        rows_f = w_c[s:e].to(torch.float32)
        B = e - s
        g16 = rows_f.view(B, H // 16, 16)
        amax = g16.abs().amax(dim=-1)
        sf_raw = (amax / 6.0) * inv_global
        sf_fp8 = sf_raw.clamp(max=448.0).to(torch.float8_e4m3fn)
        sf_u8 = sf_fp8.view(torch.uint8) & 0x7F
        w_sf[s:e] = sf_u8
        eff_scale = sf_u8.view(torch.float8_e4m3fn).to(torch.float32) * w_global_scale_val
        inv_eff = torch.where(eff_scale > 0.0, 1.0 / eff_scale.clamp(min=1e-30), torch.zeros_like(eff_scale))
        scaled = g16 * inv_eff.unsqueeze(-1)
        sign_bit = ((scaled < 0.0).to(torch.uint8)) << 3
        mag_code = torch.bucketize(scaled.abs(), e2m1_pos_mids).to(torch.uint8)
        codes = (sign_bit | mag_code).view(B, H // 2, 2)
        packed = codes[..., 0] | (codes[..., 1] << 4)
        w_fp4[s:e] = packed

        shadow = (lut[codes.to(torch.long)].view(B, H // 16, 16) * eff_scale.unsqueeze(-1)).view(B, H)
        diff = (rows_f - shadow).view(B, EC_NUM_BLOCKS, block_len)
        e_norms[s:e] = torch.linalg.vector_norm(diff, dim=-1) * 1.0001 + 1.0e-7
        w_norms[s:e] = torch.linalg.vector_norm(rows_f.view(B, EC_NUM_BLOCKS, block_len), dim=-1)

    return {
        "w_exact": w_c,
        "w_fp4": w_fp4,
        "w_sf": w_sf,
        "w_global_scale": w_global_scale,
        "e_norms": e_norms,
        "w_norms": w_norms,
    }


def allocate_csv_decode_scratch(device, max_m: int, num_clusters: int) -> dict:
    """Pre-allocate CUDA-graph-safe scratch buffers for csv_decode_lmhead up to `max_m`."""
    if not _HAS_TORCH:
        raise RuntimeError("PyTorch is required for allocate_csv_decode_scratch")
    M = max(1, int(max_m))
    C = max(1, int(num_clusters))
    return {
        "x_norm": torch.empty((M,), dtype=torch.float32, device=device),
        "seed_best_id": torch.empty((M,), dtype=torch.int32, device=device),
        "seed_best_logit": torch.empty((M,), dtype=torch.float32, device=device),
        "active_mask": torch.empty((M, C), dtype=torch.uint8, device=device),
        "cluster_best_id": torch.empty((M, C), dtype=torch.int32, device=device),
        "cluster_best_logit": torch.empty((M, C), dtype=torch.float32, device=device),
        "out_token": torch.empty((M,), dtype=torch.int32, device=device),
        "out_logit": torch.empty((M,), dtype=torch.float32, device=device),
        "num_active_clusters": torch.empty((M,), dtype=torch.int32, device=device),
    }


def allocate_ec_screen_scratch(device, max_m: int, vocab_size: int, cand_k: int = 32) -> dict:
    """Pre-allocate CUDA-graph-safe scratch buffers for ec_screen_lmhead up to `max_m`."""
    if not _HAS_TORCH:
        raise RuntimeError("PyTorch is required for allocate_ec_screen_scratch")
    M = max(1, int(max_m))
    V = max(1, int(vocab_size))
    num_tiles = (V + EC_ROWS_PER_TILE - 1) // EC_ROWS_PER_TILE
    CK = max(1, int(cand_k))
    return {
        "x_norms": torch.empty((M, EC_NUM_BLOCKS), dtype=torch.float32, device=device),
        "upper_all": torch.empty((M, V), dtype=torch.float32, device=device),
        "tile_top_ids": torch.empty((M, num_tiles, EC_TILE_TOPK), dtype=torch.int32, device=device),
        "tile_top_upper": torch.empty((M, num_tiles, EC_TILE_TOPK), dtype=torch.float32, device=device),
        "tile_u_outside": torch.empty((M, num_tiles), dtype=torch.float32, device=device),
        "cand_ids": torch.empty((M, CK), dtype=torch.int32, device=device),
        "cand_upper": torch.empty((M, CK), dtype=torch.float32, device=device),
        "cand_exact_logits": torch.empty((M, CK), dtype=torch.float32, device=device),
        "u_outside": torch.empty((M,), dtype=torch.float32, device=device),
        "out_token": torch.empty((M,), dtype=torch.int32, device=device),
        "out_logit": torch.empty((M,), dtype=torch.float32, device=device),
        "certified": torch.empty((M,), dtype=torch.int32, device=device),
    }


def is_ec_screen_eligible(
    M: int,
    V: int,
    H: int,
    cand_k: int = 32,
    *,
    max_m: int = EC_SCREEN_FAST_MAX_M,
) -> bool:
    """Return True if (M, V, H, cand_k) is eligible for fast-path EC-Screen routing (default M <= 4)."""
    eff_max_m = min(64, max(1, int(max_m)))
    return 1 <= M <= eff_max_m and V >= 1 and H >= 128 and (H % 128 == 0) and 1 <= cand_k <= 64


def is_ec_screen_raw_op_eligible(M: int, V: int, H: int, cand_k: int = 32) -> bool:
    """Return True if (M, V, H, cand_k) satisfies the raw CUDA op contract (1 <= M <= 64)."""
    return is_ec_screen_eligible(M, V, H, cand_k=cand_k, max_m=64)


def is_csv_decode_eligible(M: int, V: int, H: int, C: int, *, max_m: int = 64) -> bool:
    eff_max_m = min(64, max(1, int(max_m)))
    return 1 <= M <= eff_max_m and V >= 1 and C >= 1 and H >= 32 and (H % 32 == 0)


if _HAS_TORCH:
    def _register_screened_fakes() -> None:
        try:
            @torch.library.register_fake("blackwell_nvfp4::ec_screen_lmhead")
            def _fake_ec_screen(*args):
                return None

            @torch.library.register_fake("blackwell_nvfp4::csv_decode_lmhead")
            def _fake_csv_decode(*args):
                return None
        except RuntimeError:
            pass

    _register_screened_fakes()


def _slice_scratch_leading(buf_t, expected_shape):
    if (
        buf_t.ndim == len(expected_shape)
        and tuple(buf_t.shape[1:]) == tuple(expected_shape[1:])
        and int(buf_t.shape[0]) > int(expected_shape[0])
    ):
        return buf_t[: int(expected_shape[0])]
    return buf_t


def _get_scratch_buf(buf: dict, key: str, expected_shape: Tuple[int, ...], dtype, dev):
    if key in buf and buf[key] is not None:
        return _slice_scratch_leading(buf[key], expected_shape)
    return torch.empty(expected_shape, dtype=dtype, device=dev)


def ec_screen_lmhead(
    x,
    w_exact,
    w_fp4,
    w_sf,
    w_global_scale,
    e_norms,
    w_norms,
    cand_k: int = 32,
    gamma_h: float = DEFAULT_GAMMA_H,
    return_cand_logits: bool = False,
    scratch: Optional[dict] = None,
    fallback_linear=None,
    force_screen: bool = False,
):
    """CUDA-graph safe exact two-stage EC-Screen lm_head argmax (+ optional top-K logits).

    When `M > EC_SCREEN_FAST_MAX_M` (4), `not force_screen`, and `fallback_linear` is
    provided, dispatches cleanly to dense `fallback_linear(x)` so M >= 8 batches avoid
    the scalar-screen slowdown while explicit raw-op calls (without `fallback_linear` or
    with `force_screen=True`) continue to execute the CUDA kernel for any 1 <= M <= 64.
    """
    if not _HAS_TORCH:
        raise RuntimeError("PyTorch is required to call CUDA op ec_screen_lmhead")
    M, H = x.shape
    V = w_exact.shape[0]
    dev = x.device
    if M > EC_SCREEN_FAST_MAX_M and (not force_screen) and (not return_cand_logits) and fallback_linear is not None:
        logits = fallback_linear(x)
        logits_f32 = logits.float()
        is_nan = torch.isnan(logits_f32)
        safe_logits = torch.where(is_nan, torch.full_like(logits_f32, float("-inf")), logits_f32)
        out_logit, out_tok_i64 = safe_logits.max(dim=-1)
        all_nan = is_nan.all(dim=-1)
        out_tok_i64 = torch.where(all_nan, torch.zeros_like(out_tok_i64), out_tok_i64)
        out_logit = torch.where(all_nan, logits_f32[:, 0], out_logit)
        out_token = out_tok_i64.to(torch.int32)
        certified = torch.ones((M,), dtype=torch.int32, device=dev)
        return {
            "out_token": out_token,
            "out_logit": out_logit,
            "certified": certified,
            "cand_ids": None,
            "cand_upper": None,
            "cand_exact_logits": None,
            "u_outside": None,
            "used_dense_fallback": True,
        }

    num_tiles = (V + EC_ROWS_PER_TILE - 1) // EC_ROWS_PER_TILE
    buf = scratch if scratch is not None else {}

    x_norms = _get_scratch_buf(buf, "x_norms", (M, EC_NUM_BLOCKS), torch.float32, dev)
    upper_all = _get_scratch_buf(buf, "upper_all", (M, V), torch.float32, dev)
    tile_top_ids = _get_scratch_buf(buf, "tile_top_ids", (M, num_tiles, EC_TILE_TOPK), torch.int32, dev)
    tile_top_upper = _get_scratch_buf(buf, "tile_top_upper", (M, num_tiles, EC_TILE_TOPK), torch.float32, dev)
    tile_u_outside = _get_scratch_buf(buf, "tile_u_outside", (M, num_tiles), torch.float32, dev)
    cand_ids = _get_scratch_buf(buf, "cand_ids", (M, cand_k), torch.int32, dev)
    cand_upper = _get_scratch_buf(buf, "cand_upper", (M, cand_k), torch.float32, dev)
    cand_exact = (
        _get_scratch_buf(buf, "cand_exact_logits", (M, cand_k), torch.float32, dev)
        if return_cand_logits
        else None
    )
    u_outside = _get_scratch_buf(buf, "u_outside", (M,), torch.float32, dev)
    out_token = _get_scratch_buf(buf, "out_token", (M,), torch.int32, dev)
    out_logit = _get_scratch_buf(buf, "out_logit", (M,), torch.float32, dev)
    certified = _get_scratch_buf(buf, "certified", (M,), torch.int32, dev)

    torch.ops.blackwell_nvfp4.ec_screen_lmhead(
        x, w_exact, w_fp4, w_sf, w_global_scale, e_norms, w_norms,
        float(gamma_h), int(cand_k),
        x_norms, upper_all, tile_top_ids, tile_top_upper, tile_u_outside,
        cand_ids, cand_upper, cand_exact, u_outside, out_token, out_logit, certified,
    )
    return {
        "out_token": out_token,
        "out_logit": out_logit,
        "certified": certified,
        "cand_ids": cand_ids,
        "cand_upper": cand_upper,
        "cand_exact_logits": cand_exact,
        "u_outside": u_outside,
    }


def csv_decode_lmhead(
    x,
    w_reordered,
    centroids,
    cluster_radii,
    cluster_offsets,
    cluster_orig_ids,
    is_nvfp4: bool = False,
    w_sf_reordered=None,
    w_global_scale=None,
    seed_reordered_ids=None,
    scratch: Optional[dict] = None,
):
    """CUDA-graph safe draft-seeded exact CSV-Decode lm_head argmax (NVFP4 or BF16)."""
    if not _HAS_TORCH:
        raise RuntimeError("PyTorch is required to call CUDA op csv_decode_lmhead")
    M = x.shape[0]
    C = centroids.shape[0]
    dev = x.device
    buf = scratch if scratch is not None else {}

    x_norm = _get_scratch_buf(buf, "x_norm", (M,), torch.float32, dev)
    seed_best_id = _get_scratch_buf(buf, "seed_best_id", (M,), torch.int32, dev)
    seed_best_logit = _get_scratch_buf(buf, "seed_best_logit", (M,), torch.float32, dev)
    active_mask = _get_scratch_buf(buf, "active_mask", (M, C), torch.uint8, dev)
    cluster_best_id = _get_scratch_buf(buf, "cluster_best_id", (M, C), torch.int32, dev)
    cluster_best_logit = _get_scratch_buf(buf, "cluster_best_logit", (M, C), torch.float32, dev)
    out_token = _get_scratch_buf(buf, "out_token", (M,), torch.int32, dev)
    out_logit = _get_scratch_buf(buf, "out_logit", (M,), torch.float32, dev)
    num_active = _get_scratch_buf(buf, "num_active_clusters", (M,), torch.int32, dev)

    torch.ops.blackwell_nvfp4.csv_decode_lmhead(
        x, w_reordered, w_sf_reordered, w_global_scale,
        centroids, cluster_radii, cluster_offsets, cluster_orig_ids, seed_reordered_ids,
        bool(is_nvfp4),
        x_norm, seed_best_id, seed_best_logit, active_mask,
        cluster_best_id, cluster_best_logit, out_token, out_logit, num_active,
    )
    return {
        "out_token": out_token,
        "out_logit": out_logit,
        "num_active_clusters": num_active,
    }
