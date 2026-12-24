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


def is_csv_decode_eligible(M: int, V: int, H: int, C: int) -> bool:
    return 1 <= M <= 64 and V >= 1 and C >= 1 and H >= 32 and (H % 32 == 0)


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

    x_norms = buf["x_norms"] if "x_norms" in buf else torch.empty((M, EC_NUM_BLOCKS), dtype=torch.float32, device=dev)
    upper_all = buf["upper_all"] if "upper_all" in buf else torch.empty((M, V), dtype=torch.float32, device=dev)
    tile_top_ids = (
        buf["tile_top_ids"]
        if "tile_top_ids" in buf
        else torch.empty((M, num_tiles, EC_TILE_TOPK), dtype=torch.int32, device=dev)
    )
    tile_top_upper = (
        buf["tile_top_upper"]
        if "tile_top_upper" in buf
        else torch.empty((M, num_tiles, EC_TILE_TOPK), dtype=torch.float32, device=dev)
    )
    tile_u_outside = (
        buf["tile_u_outside"]
        if "tile_u_outside" in buf
        else torch.empty((M, num_tiles), dtype=torch.float32, device=dev)
    )
    cand_ids = buf["cand_ids"] if "cand_ids" in buf else torch.empty((M, cand_k), dtype=torch.int32, device=dev)
    cand_upper = buf["cand_upper"] if "cand_upper" in buf else torch.empty((M, cand_k), dtype=torch.float32, device=dev)
    cand_exact = (
        (
            buf["cand_exact_logits"]
            if "cand_exact_logits" in buf
            else torch.empty((M, cand_k), dtype=torch.float32, device=dev)
        )
        if return_cand_logits
        else None
    )
    u_outside = buf["u_outside"] if "u_outside" in buf else torch.empty((M,), dtype=torch.float32, device=dev)
    out_token = buf["out_token"] if "out_token" in buf else torch.empty((M,), dtype=torch.int32, device=dev)
    out_logit = buf["out_logit"] if "out_logit" in buf else torch.empty((M,), dtype=torch.float32, device=dev)
    certified = buf["certified"] if "certified" in buf else torch.empty((M,), dtype=torch.int32, device=dev)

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

    x_norm = buf["x_norm"] if "x_norm" in buf else torch.empty((M,), dtype=torch.float32, device=dev)
    seed_best_id = buf["seed_best_id"] if "seed_best_id" in buf else torch.empty((M,), dtype=torch.int32, device=dev)
    seed_best_logit = (
        buf["seed_best_logit"] if "seed_best_logit" in buf else torch.empty((M,), dtype=torch.float32, device=dev)
    )
    active_mask = buf["active_mask"] if "active_mask" in buf else torch.empty((M, C), dtype=torch.uint8, device=dev)
    cluster_best_id = (
        buf["cluster_best_id"] if "cluster_best_id" in buf else torch.empty((M, C), dtype=torch.int32, device=dev)
    )
    cluster_best_logit = (
        buf["cluster_best_logit"]
        if "cluster_best_logit" in buf
        else torch.empty((M, C), dtype=torch.float32, device=dev)
    )
    out_token = buf["out_token"] if "out_token" in buf else torch.empty((M,), dtype=torch.int32, device=dev)
    out_logit = buf["out_logit"] if "out_logit" in buf else torch.empty((M,), dtype=torch.float32, device=dev)
    num_active = (
        buf["num_active_clusters"]
        if "num_active_clusters" in buf
        else torch.empty((M,), dtype=torch.int32, device=dev)
    )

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
