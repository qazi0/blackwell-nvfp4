"""AOT GPU DFlash-2 Best-First Tree Extractor (v0.2 + v0.3), Zero Entropy (ZE / MZE / DICE)
Tree Verification, Adaptive K Budget Selector, and < 2 MB GPU Token Recycling.

Calls `torch.ops.blackwell_turbo.{extract_dflash_tree,extract_dflash_tree_v3,
ze_mze_tree_accept,ze_mze_tree_accept_topk,token_recycling_update,
token_recycling_draft_tree}` (compiled AOT in `_C`) with bit-exact CPU reference
fallbacks for testing and CPU-only hosts.
"""

from __future__ import annotations

import math
import os
from typing import Any, List, Optional, Sequence, Tuple

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False

MAX_GAMMA = 23  # Supports single-shot wide blocks up to B = 24
TOP_K = 16
MAX_V = 64
MAX_ACCEPT_TOPK = 256
TOKEN_RECYCLE_DEG = 8
TOKEN_RECYCLE_DEFAULT_ROWS = 49152  # 49152 * (8 + 1) * 4B = 1.69 MB < 2 MB
GREEDY_TEMP_EPS = 1e-5
NEG_INF = -1e30

TREE_SCORE_STANDARD = 0
TREE_SCORE_ZE = 1
TREE_SCORE_DICE = 2

ACCEPT_MODE_ZE = 0
ACCEPT_MODE_MZE = 1

_MASK64 = (1 << 64) - 1
_TOKEN_RECYCLE_RANK_LOGW = (
    -0.43078,  # log(0.65)
    -1.38629,  # log(0.25)
    -1.96611,  # log(0.14)
    -2.40795,  # log(0.09)
    -2.81341,  # log(0.06)
    -3.21888,  # log(0.04)
    -3.50656,  # log(0.03)
    -3.91202,  # log(0.02)
)


# ---------------------------------------------------------------------------
# Environment Resolvers And Concurrency-Aware Dynamic K Budget Selector
# ---------------------------------------------------------------------------


def resolve_spec_mode(explicit: Optional[str] = None) -> str:
    raw = (
        explicit
        if explicit is not None
        else os.environ.get("BLACKWELL_TURBO_SPEC_MODE", "ze")
    )
    mode = str(raw).strip().lower()
    if mode in ("ze", "mze", "dice", "standard"):
        return mode
    return "ze"


def resolve_ze_beta(explicit: Optional[float] = None) -> float:
    if explicit is not None:
        return max(1e-4, float(explicit))
    try:
        return max(1e-4, float(os.environ.get("BLACKWELL_TURBO_ZE_BETA", "0.25")))
    except Exception:
        return 0.25


def resolve_adaptive_k_enabled(explicit: Optional[bool] = None) -> bool:
    if explicit is not None:
        return bool(explicit)
    return os.environ.get("BLACKWELL_TURBO_ADAPTIVE_K", "1").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def select_adaptive_k_for_batch(
    bs: int,
    *,
    base_block_size: int = 16,
    tree_v: int = 64,
    max_token_budget: int = 192,
    enable_tree: bool = True,
    enabled: Optional[bool] = None,
) -> Tuple[int, bool]:
    """Concurrency-aware dynamic K / tree-width budget selector (bs * K <= 192).

    Policy:
      - bs <= 2  -> V=64 tree (or K=base_block_size linear when tree disabled)
      - bs <= 8  -> K <= 16 linear
      - bs <= 16 -> K <= 8 linear
      - bs >= 17 -> K <= 4 linear (clamped by max_token_budget // bs)
    """
    b = max(1, int(bs))
    base_k = max(1, int(base_block_size))
    budget = max(1, int(max_token_budget))
    if not resolve_adaptive_k_enabled(enabled):
        if b <= 2 and enable_tree:
            return min(int(tree_v), MAX_V), True
        return base_k, False

    per_req_cap = max(1, budget // b)
    if b <= 2:
        if enable_tree:
            return min(int(tree_v), MAX_V, per_req_cap), True
        return min(base_k, per_req_cap), False
    if b <= 8:
        return min(base_k, 16, per_req_cap), False
    if b <= 16:
        return min(base_k, 8, per_req_cap), False
    return min(base_k, 4, per_req_cap), False


# ---------------------------------------------------------------------------
# Bit-Identical SplitMix64 PRNG Tape (Matches csrc/kernels/sm120_dflash_tree.cuh)
# ---------------------------------------------------------------------------


def splitmix64_step(x: int) -> int:
    x = (int(x) + 0x9E3779B97F4A7C15) & _MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (x ^ (x >> 31)) & _MASK64


def rng_u01(seed: int, pos: int, vocab_id: int) -> float:
    """Strictly open-interval uniform u in (0, 1), bit-identical to CUDA rng_u01."""
    h = splitmix64_step((int(seed) & _MASK64) ^ 0x517CC1B727220A95)
    h = splitmix64_step(h ^ (int(pos) & _MASK64))
    h = splitmix64_step(h ^ ((int(vocab_id) + 1) & _MASK64))
    u24 = (h >> 40) & 0xFFFFFF
    return (float(u24) + 0.5) * (1.0 / 16777216.0)


def gumbel_from_u01(u: float) -> float:
    return -math.log(max(-math.log(u), 1e-30))


def hash_tok_slot(tok: int, num_rows: int) -> int:
    h = splitmix64_step((int(tok) + 0x243F6A8885A308D3) & _MASK64)
    return int(h % int(num_rows))


def _u64_limbs(val: int) -> Tuple[int, int, int, int]:
    v = int(val) & _MASK64
    return (v & 0xFFFF, (v >> 16) & 0xFFFF, (v >> 32) & 0xFFFF, (v >> 48) & 0xFFFF)


def _u64_add_limbs(
    a: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    c: Tuple[int, int, int, int],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    s0 = a[0] + c[0]
    s1 = a[1] + c[1] + (s0 >> 16)
    s2 = a[2] + c[2] + (s1 >> 16)
    s3 = a[3] + c[3] + (s2 >> 16)
    return (s0 & 0xFFFF, s1 & 0xFFFF, s2 & 0xFFFF, s3 & 0xFFFF)


def _u64_shr_limbs(
    a: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], shift: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # shift in {27, 30, 31} -> shift = 16 + r with r in {11, 14, 15}
    r = shift - 16
    inv = 16 - r
    o0 = ((a[1] >> r) | (a[2] << inv)) & 0xFFFF
    o1 = ((a[2] >> r) | (a[3] << inv)) & 0xFFFF
    o2 = (a[3] >> r) & 0xFFFF
    o3 = torch.zeros_like(a[0])
    return (o0, o1, o2, o3)


def _u64_xor_limbs(
    a: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    b: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (a[0] ^ b[0], a[1] ^ b[1], a[2] ^ b[2], a[3] ^ b[3])


def _u64_mul_const_limbs(
    a: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    c: Tuple[int, int, int, int],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    p0 = a[0] * c[0]
    p1 = a[0] * c[1] + a[1] * c[0] + (p0 >> 16)
    p2 = a[0] * c[2] + a[1] * c[1] + a[2] * c[0] + (p1 >> 16)
    p3 = a[0] * c[3] + a[1] * c[2] + a[2] * c[1] + a[3] * c[0] + (p2 >> 16)
    return (p0 & 0xFFFF, p1 & 0xFFFF, p2 & 0xFFFF, p3 & 0xFFFF)


def splitmix64_hash_slots_tensor(tok: torch.Tensor, num_rows: int) -> torch.Tensor:
    """Bit-exact unsigned 64-bit SplitMix64 `hash_tok_slot` in pure PyTorch int64.

    Uses overflow-free 4x16-bit limbs so fallback GPU/CPU lookups match CUDA
    `spec_tree::hash_tok_slot` bit-for-bit without signed int64 overflow.
    """
    t = tok.to(torch.int64)
    a = (
        t & 0xFFFF,
        (t >> 16) & 0xFFFF,
        (t >> 32) & 0xFFFF,
        (t >> 48) & 0xFFFF,
    )
    # x = (uint64(tok) + 0x243f6a8885a308d3) + 0x9e3779b97f4a7c15
    a = _u64_add_limbs(a, _u64_limbs(0x243F6A8885A308D3))
    a = _u64_add_limbs(a, _u64_limbs(0x9E3779B97F4A7C15))
    a = _u64_xor_limbs(a, _u64_shr_limbs(a, 30))
    a = _u64_mul_const_limbs(a, _u64_limbs(0xBF58476D1CE4E5B9))
    a = _u64_xor_limbs(a, _u64_shr_limbs(a, 27))
    a = _u64_mul_const_limbs(a, _u64_limbs(0x94D049BB133111EB))
    a = _u64_xor_limbs(a, _u64_shr_limbs(a, 31))
    # Exact unsigned modulo via Horner's rule over 16-bit limbs (num_rows < 2^31).
    m = int(num_rows)
    rem = a[3] % m
    rem = ((rem << 16) + a[2]) % m
    rem = ((rem << 16) + a[1]) % m
    rem = ((rem << 16) + a[0]) % m
    return rem


# ---------------------------------------------------------------------------
# Exact CPU Reference Implementations (Tree Extraction, ZE/MZE Accept, Recycling)
# ---------------------------------------------------------------------------


def extract_dflash_tree_v3_ref(
    *,
    anchor_ids: torch.Tensor,
    candidate_ids: Optional[torch.Tensor],
    scores: Optional[torch.Tensor],
    suffix_tokens: torch.Tensor,
    suffix_lens: torch.Tensor,
    prefix_lens: torch.Tensor,
    tau_sel: torch.Tensor,
    spine_thresh: torch.Tensor,
    V: int,
    unary_lse: Optional[torch.Tensor] = None,
    ff_tokens: Optional[torch.Tensor] = None,
    ff_lens: Optional[torch.Tensor] = None,
    seeds: Optional[torch.Tensor] = None,
    temperatures: Optional[torch.Tensor] = None,
    ze_beta: Optional[torch.Tensor] = None,
    score_mode: int = TREE_SCORE_STANDARD,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Exact CPU/Python reference matching `extract_dflash_tree_v3_kernel`."""
    bs = int(anchor_ids.shape[0])
    dev = anchor_ids.device
    gamma = int(candidate_ids.shape[1]) if candidate_ids is not None else 0
    if gamma > MAX_GAMMA:
        raise ValueError(f"gamma={gamma} exceeds MAX_GAMMA={MAX_GAMMA}")
    if not (2 <= V <= MAX_V):
        raise ValueError(f"V={V} must be in [2, {MAX_V}]")

    out_draft = torch.zeros((bs, V), dtype=torch.int64, device=dev)
    out_pos = torch.zeros((bs, V), dtype=torch.int64, device=dev)
    out_ret = torch.zeros((bs, V), dtype=torch.int64, device=dev)
    out_nt = torch.full((bs, V), -1, dtype=torch.int64, device=dev)
    out_ns = torch.full((bs, V), -1, dtype=torch.int64, device=dev)
    out_mask = torch.zeros((bs, V, V), dtype=torch.bool, device=dev)

    anc_cpu = anchor_ids.detach().to("cpu").tolist()
    plen_cpu = prefix_lens.detach().to("cpu").tolist()
    slen_cpu = suffix_lens.detach().to("cpu").tolist()
    stok_cpu = suffix_tokens.detach().to("cpu").tolist()
    tau_cpu = tau_sel.detach().to("cpu").tolist()
    sth_cpu = spine_thresh.detach().to("cpu").tolist()
    cand_cpu = candidate_ids.detach().to("cpu").tolist() if candidate_ids is not None else None
    sc_cpu = scores.detach().float().to("cpu").tolist() if scores is not None else None
    ulse_cpu = unary_lse.detach().float().to("cpu").tolist() if unary_lse is not None else None
    fftok_cpu = ff_tokens.detach().to("cpu").tolist() if ff_tokens is not None else None
    fflen_cpu = ff_lens.detach().to("cpu").tolist() if ff_lens is not None else None
    seed_cpu = seeds.detach().to("cpu").tolist() if seeds is not None else None
    temp_cpu = temperatures.detach().float().to("cpu").tolist() if temperatures is not None else None
    beta_cpu = ze_beta.detach().float().to("cpu").tolist() if ze_beta is not None else None

    for b in range(bs):
        p_len = int(plen_cpu[b])
        flen = min(max(int(fflen_cpu[b]), 0), V - 1) if (fftok_cpu is not None and fflen_cpu is not None) else 0
        slen = min(max(int(slen_cpu[b]), 0), V - 1)
        pure_suffix = (
            (flen >= V - 1)
            or (flen == 0 and slen >= V - 1)
            or cand_cpu is None
            or sc_cpu is None
            or gamma <= 0
        )

        row_temp = float(temp_cpu[b]) if temp_cpu is not None else 0.0
        row_stoch = row_temp > GREEDY_TEMP_EPS
        eff_mode = int(score_mode) if (row_stoch and seed_cpu is not None) else TREE_SCORE_STANDARD
        row_seed = int(seed_cpu[b]) if seed_cpu is not None else 0
        row_beta = (
            max(float(beta_cpu[b]), 1e-4)
            if beta_cpu is not None
            else (1.0 if eff_mode == TREE_SCORE_DICE else 0.25)
        )
        inv_tau = 1.0 / max(float(tau_cpu[b]), 1e-4)
        inv_temp = (1.0 / row_temp) if row_stoch else inv_tau

        s_logp: List[List[List[float]]] = []
        if not pure_suffix:
            assert cand_cpu is not None and sc_cpu is not None
            scale_in = inv_temp if eff_mode == TREE_SCORE_ZE else inv_tau
            for e in range(gamma):
                mat_p: List[List[float]] = []
                for p in range(TOP_K):
                    raw_row = sc_cpu[b][e][p]
                    vals = [
                        NEG_INF
                        if (math.isnan(float(x)) or float(x) <= -1e20)
                        else float(x) * scale_in
                        for x in raw_row
                    ]
                    mx = max(vals)
                    if mx <= -1e20:
                        mat_p.append([NEG_INF] * TOP_K)
                        continue
                    sum_exp = sum(0.0 if v <= -1e20 else math.exp(v - mx) for v in vals)
                    lse_16 = mx + math.log(max(sum_exp, 1e-30))
                    # Compute raw unscaled lse_raw_16 matching unary_lse scale across all modes.
                    log_mass = 0.0
                    if ulse_cpu is not None:
                        raw_valid = [
                            float(x)
                            for x in raw_row
                            if (not math.isnan(float(x)) and float(x) > -1e20)
                        ]
                        if raw_valid:
                            rmx = max(raw_valid)
                            rsum = sum(math.exp(x - rmx) for x in raw_valid)
                            lse_raw_16 = rmx + math.log(max(rsum, 1e-30))
                            u_lse = float(ulse_cpu[b][e])
                            if (not math.isnan(u_lse)) and u_lse > lse_raw_16:
                                log_mass = lse_raw_16 - u_lse

                    if eff_mode == TREE_SCORE_STANDARD:
                        denom = lse_16 - log_mass
                        mat_p.append([NEG_INF if v <= -1e20 else (v - denom) for v in vals])
                    elif eff_mode == TREE_SCORE_ZE:
                        pos_key = p_len + e + 1
                        denom_q = lse_16 - log_mass
                        ze_sc: List[float] = []
                        for c in range(TOP_K):
                            if vals[c] <= -1e20:
                                ze_sc.append(NEG_INF)
                            else:
                                log_q = vals[c] - denom_q
                                q_c = max(math.exp(max(log_q, -16.0)), 1e-7)
                                u = rng_u01(row_seed, pos_key, int(cand_cpu[b][e][c]))
                                ze_sc.append(row_beta * math.log(u) / q_c)
                        zmx = max(ze_sc)
                        if zmx <= -1e20:
                            mat_p.append([NEG_INF] * TOP_K)
                        else:
                            zsum = sum(0.0 if z <= -1e20 else math.exp(z - zmx) for z in ze_sc)
                            zlse = zmx + math.log(max(zsum, 1e-30)) - log_mass
                            mat_p.append([NEG_INF if z <= -1e20 else (z - zlse) for z in ze_sc])
                    else:
                        # DICE Eq. 3
                        pos_key = p_len + e + 1
                        d_sc: List[float] = []
                        for c in range(TOP_K):
                            raw = float(raw_row[c])
                            if math.isnan(raw) or raw <= -1e20:
                                d_sc.append(NEG_INF)
                            else:
                                u = rng_u01(row_seed, pos_key, int(cand_cpu[b][e][c]))
                                g = gumbel_from_u01(u)
                                d_sc.append((row_beta * raw + row_temp * g) * inv_tau)
                        dmx = max(d_sc)
                        if dmx <= -1e20:
                            mat_p.append([NEG_INF] * TOP_K)
                        else:
                            dsum = sum(0.0 if z <= -1e20 else math.exp(z - dmx) for z in d_sc)
                            dlse = dmx + math.log(max(dsum, 1e-30))
                            dice_mass_pen = log_mass * (row_beta * inv_tau)
                            mat_p.append(
                                [
                                    NEG_INF if z <= -1e20 else (z - dlse + dice_mass_pen)
                                    for z in d_sc
                                ]
                            )
                s_logp.append(mat_p)

        node_tok = [int(anc_cpu[b])]
        node_parent = [-1]
        node_depth = [0]
        node_cand = [0]
        node_logp = [0.0]

        # 1A) Priority-0 Forced Grammar Spine
        if flen > 0:
            assert fftok_cpu is not None
            for d in range(flen):
                if len(node_tok) >= V:
                    break
                tok = int(fftok_cpu[b][d])
                matched_c = -1
                if not pure_suffix and d < gamma:
                    assert cand_cpu is not None
                    for c in range(TOP_K):
                        if int(cand_cpu[b][d][c]) == tok:
                            matched_c = c
                            break
                    if matched_c < 0 and d == flen - 1:
                        matched_c = 0
                node_tok.append(tok)
                node_parent.append(len(node_tok) - 2)
                node_depth.append(d + 1)
                node_cand.append(matched_c)
                node_logp.append(0.0)

        # 1B) Stage-0 Suffix Spine
        if slen > 0 and len(node_tok) < V:
            compat = True
            for d in range(flen):
                if d >= slen or int(stok_cpu[b][d]) != node_tok[d + 1]:
                    compat = False
                    break
            if compat:
                for d in range(flen, slen):
                    if len(node_tok) >= V:
                        break
                    tok = int(stok_cpu[b][d])
                    prev_idx = len(node_tok) - 1
                    matched_c = -1
                    lp = NEG_INF
                    if not pure_suffix and d < gamma:
                        assert cand_cpu is not None
                        prev_c = node_cand[prev_idx]
                        for c in range(TOP_K):
                            if int(cand_cpu[b][d][c]) == tok:
                                matched_c = c
                                break
                        if matched_c >= 0 and prev_c >= 0 and s_logp[d][prev_c][matched_c] > -1e20:
                            lp = node_logp[prev_idx] + s_logp[d][prev_c][matched_c]
                        else:
                            matched_c = -1
                    node_tok.append(tok)
                    node_parent.append(prev_idx)
                    node_depth.append(d + 1)
                    node_cand.append(matched_c)
                    node_logp.append(lp)

        if pure_suffix:
            while len(node_tok) < V:
                idx = len(node_tok)
                node_tok.append(0)
                node_parent.append(idx - 1)
                node_depth.append(idx)
                node_cand.append(-1)
                node_logp.append(NEG_INF)
        else:
            assert cand_cpu is not None
            # 2) Greedy Spine-0 reservation starting at depth flen
            sth = float(sth_cpu[b])
            if sth > 0.0 and len(node_tok) < V:
                log_sth = math.log(sth)
                cur = flen
                for e in range(flen, gamma):
                    if len(node_tok) >= V:
                        break
                    prev_c = node_cand[cur]
                    if prev_c < 0:
                        break
                    best_c = -1
                    best_lp = NEG_INF
                    for c in range(TOP_K):
                        v = s_logp[e][prev_c][c]
                        if v > best_lp:
                            best_lp = v
                            best_c = c
                    if best_c < 0 or best_lp < log_sth:
                        break
                    tok = int(cand_cpu[b][e][best_c])
                    existing = -1
                    for u in range(cur + 1, len(node_tok)):
                        if node_parent[u] == cur and node_tok[u] == tok:
                            existing = u
                            break
                    if existing >= 0:
                        if node_cand[existing] < 0:
                            node_cand[existing] = best_c
                            node_logp[existing] = node_logp[cur] + best_lp
                        cur = existing
                    else:
                        idx = len(node_tok)
                        node_tok.append(tok)
                        node_parent.append(cur)
                        node_depth.append(e + 1)
                        node_cand.append(best_c)
                        node_logp.append(node_logp[cur] + best_lp)
                        cur = idx

            # 3) Incremental Best-First Frontier Expansion (zero branching at d < flen)
            s_edge: List[List[float]] = []
            init_n = len(node_tok)
            for u in range(init_n):
                row_e = [NEG_INF] * TOP_K
                d = node_depth[u]
                pc = node_cand[u]
                if d >= flen and d < gamma and pc >= 0:
                    existing_toks = {
                        node_tok[w] for w in range(u + 1, init_n) if node_parent[w] == u
                    }
                    for c in range(TOP_K):
                        elp = s_logp[d][pc][c]
                        if elp > -1e20 and int(cand_cpu[b][d][c]) not in existing_toks:
                            row_e[c] = node_logp[u] + elp
                s_edge.append(row_e)

            while len(node_tok) < V:
                best_sc = NEG_INF
                best_key = -1
                for u, row_e in enumerate(s_edge):
                    for c, sc in enumerate(row_e):
                        edge_key = u * TOP_K + c
                        if sc > NEG_INF and (
                            sc > best_sc or (sc == best_sc and (best_key < 0 or edge_key < best_key))
                        ):
                            best_sc = sc
                            best_key = edge_key
                if best_key < 0:
                    # Pad linearly from the previous node so sibling tokens remain unique.
                    pad_p = len(node_tok) - 1
                    node_tok.append(0)
                    node_parent.append(pad_p)
                    node_depth.append(node_depth[pad_p] + 1)
                    node_cand.append(-1)
                    node_logp.append(NEG_INF)
                    s_edge.append([NEG_INF] * TOP_K)
                else:
                    u = best_key // TOP_K
                    c = best_key % TOP_K
                    d = node_depth[u]
                    tok = int(cand_cpu[b][d][c])
                    nd = d + 1
                    node_tok.append(tok)
                    node_parent.append(u)
                    node_depth.append(nd)
                    node_cand.append(c)
                    node_logp.append(best_sc)
                    for c2 in range(TOP_K):
                        if int(cand_cpu[b][d][c2]) == tok:
                            s_edge[u][c2] = NEG_INF
                    if nd < gamma:
                        s_edge.append([
                            (best_sc + s_logp[nd][c][c2]) if s_logp[nd][c][c2] > -1e20 else NEG_INF
                            for c2 in range(TOP_K)
                        ])
                    else:
                        s_edge.append([NEG_INF] * TOP_K)

        # 4) Emit tensors
        for i in range(V):
            out_draft[b, i] = node_tok[i]
            out_pos[b, i] = p_len + node_depth[i]
            out_ret[b, i] = b * V + i
            for k in range(i + 1, V):
                if node_parent[k] == i:
                    out_nt[b, i] = k
                    break
            pi = node_parent[i]
            if pi >= 0:
                for k in range(i + 1, V):
                    if node_parent[k] == pi:
                        out_ns[b, i] = k
                        break
            cur = i
            while cur >= 0:
                out_mask[b, i, cur] = True
                cur = node_parent[cur]

    return out_draft, out_pos, out_ret, out_nt, out_ns, out_mask


def ze_mze_tree_accept_ref(
    *,
    draft_tokens: torch.Tensor,  # [bs, V]
    positions: torch.Tensor,     # [bs, V]
    next_token: torch.Tensor,    # [bs, V]
    next_sibling: torch.Tensor,  # [bs, V]
    seeds: torch.Tensor,         # [bs]
    temperatures: torch.Tensor,  # [bs]
    top_ks: Optional[torch.Tensor] = None,
    top_ps: Optional[torch.Tensor] = None,
    logits: Optional[torch.Tensor] = None,     # [bs, V, vocab]
    topk_vals: Optional[torch.Tensor] = None,  # [bs, V, K_top] sorted desc
    topk_ids: Optional[torch.Tensor] = None,   # [bs, V, K_top]
    max_depth: Optional[int] = None,
    eos_token_id: int = -1,
    accept_mode: int = ACCEPT_MODE_ZE,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact CPU reference for `ze_mze_tree_accept` / `ze_mze_tree_accept_topk`.

    Returns `(accept_tokens [bs, max_depth], accept_index [bs, max_depth],
              accept_lens [bs], bonus_tokens [bs])`.
    """
    if (logits is None) == (topk_vals is None):
        raise ValueError("Provide exactly one of `logits` or `(topk_vals, topk_ids)`.")
    bs, V = int(draft_tokens.shape[0]), int(draft_tokens.shape[1])
    depth_cap = V if max_depth is None else int(max_depth)
    dev = draft_tokens.device

    out_tokens = torch.zeros((bs, depth_cap), dtype=torch.int64, device=dev)
    out_index = torch.full((bs, depth_cap), -1, dtype=torch.int64, device=dev)
    out_lens = torch.zeros((bs,), dtype=torch.int32, device=dev)
    out_bonus = torch.zeros((bs,), dtype=torch.int64, device=dev)

    dt_c = draft_tokens.detach().to("cpu").tolist()
    pos_c = positions.detach().to("cpu").tolist()
    nt_c = next_token.detach().to("cpu").tolist()
    ns_c = next_sibling.detach().to("cpu").tolist()
    seed_c = seeds.detach().to("cpu").tolist()
    temp_c = temperatures.detach().float().to("cpu").tolist()
    tk_c = top_ks.detach().to("cpu").tolist() if top_ks is not None else [0] * bs
    tp_c = top_ps.detach().float().to("cpu").tolist() if top_ps is not None else [1.0] * bs

    if topk_vals is not None:
        assert topk_ids is not None
        vals_c = topk_vals.detach().float().to("cpu").tolist()
        ids_c = topk_ids.detach().to("cpu").tolist()
        logits_c = None
    else:
        assert logits is not None
        logits_c = logits.detach().float().to("cpu")
        vals_c = None
        ids_c = None

    for b in range(bs):
        temp = float(temp_c[b])
        is_greedy = temp <= GREEDY_TEMP_EPS
        do_mze = (not is_greedy) and (int(accept_mode) == ACCEPT_MODE_MZE)
        row_seed = int(seed_c[b])
        req_tk = int(tk_c[b])
        req_tp = float(tp_c[b])

        parent = [-1] * V
        for u in range(V):
            ch = int(nt_c[b][u])
            while 0 <= ch < V:
                parent[ch] = u
                ch = int(ns_c[b][ch])

        z_tok = [0] * V
        edge_ok = [False] * V

        for v in range(V):
            pos_key = int(pos_c[b][v]) + 1
            if vals_c is not None and ids_c is not None:
                k_top = len(vals_c[b][v])
                k_eff = min(k_top, req_tk) if (req_tk > 0 and req_tk < k_top) else k_top
                cand_vals = vals_c[b][v][:k_eff]
                cand_ids = [int(x) for x in ids_c[b][v][:k_eff]]
            else:
                assert logits_c is not None
                row_t = logits_c[b, v]
                vocab = int(row_t.numel())
                if req_tk > 0 and req_tk < vocab:
                    tv, ti = torch.topk(row_t, req_tk, largest=True, sorted=True)
                    cand_vals = tv.tolist()
                    cand_ids = [int(x) for x in ti.tolist()]
                elif req_tp < 1.0:
                    tv, ti = torch.sort(row_t, descending=True)
                    cand_vals = tv.tolist()
                    cand_ids = [int(x) for x in ti.tolist()]
                else:
                    cand_vals = row_t.tolist()
                    cand_ids = list(range(vocab))

            if is_greedy:
                best_idx = -1
                best_v = -math.inf
                for idx_i, val_i in enumerate(cand_vals):
                    fv = float(val_i)
                    if math.isnan(fv):
                        continue
                    if best_idx < 0 or fv > best_v or (
                        fv == best_v and cand_ids[idx_i] < cand_ids[best_idx]
                    ):
                        best_v = fv
                        best_idx = idx_i
                z_tok[v] = cand_ids[best_idx if best_idx >= 0 else 0]
                continue

            inv_t = 1.0 / temp
            scaled = [-math.inf if math.isnan(float(x)) else float(x) * inv_t for x in cand_vals]
            mx = max(scaled)
            exps = [
                math.exp(max(x - mx, -80.0)) if (math.isfinite(mx) and math.isfinite(x)) else 0.0
                for x in scaled
            ]
            s_exp = sum(exps)
            probs = [x / max(s_exp, 1e-30) for x in exps]

            if 0.0 < req_tp < 1.0:
                cum = 0.0
                kept_sum = 0.0
                for idx_i in range(len(probs)):
                    if idx_i == 0 or cum < req_tp:
                        cum += probs[idx_i]
                        kept_sum += probs[idx_i]
                    else:
                        probs[idx_i] = 0.0
                inv_k = 1.0 / max(kept_sum, 1e-30)
                probs = [p * inv_k for p in probs]

            best_race = -math.inf
            best_id = -1
            best_p = 0.0
            for idx_i, pk in enumerate(probs):
                if pk > 0.0 and math.isfinite(pk):
                    vid = cand_ids[idx_i]
                    u = rng_u01(row_seed, pos_key, vid)
                    race = math.log(u) / pk
                    if best_id < 0 or race > best_race or (race == best_race and vid < best_id):
                        best_race = race
                        best_id = vid
                        best_p = pk
            if best_id < 0:
                best_id = cand_ids[0]
                best_p = 1.0
            z_tok[v] = best_id

            if do_mze:
                prob_by_id = {cand_ids[idx_i]: probs[idx_i] for idx_i in range(len(probs))}
                ch = int(nt_c[b][v])
                while 0 <= ch < V:
                    ch_tok = int(dt_c[b][ch])
                    if ch_tok == best_id or prob_by_id.get(ch_tok, -1.0) >= best_p:
                        edge_ok[ch] = True
                    ch = int(ns_c[b][ch])

        if not do_mze:
            v = 0
            length = 0
            while length < depth_cap:
                z = z_tok[v]
                out_index[b, length] = b * V + v
                out_tokens[b, length] = z
                length += 1
                if (eos_token_id >= 0 and z == eos_token_id) or length >= depth_cap:
                    out_bonus[b] = z
                    break
                matched_ch = -1
                ch = int(nt_c[b][v])
                while 0 <= ch < V:
                    if int(dt_c[b][ch]) == z:
                        matched_ch = ch
                        break
                    ch = int(ns_c[b][ch])
                if matched_ch < 0:
                    out_bonus[b] = z
                    break
                v = matched_ch
            out_lens[b] = length
        else:
            reachable = [False] * V
            depth = [-1] * V
            reachable[0] = True
            depth[0] = 0
            best_v = 0
            best_d = 0
            for i in range(1, V):
                p = parent[i]
                if p >= 0 and reachable[p] and edge_ok[i]:
                    p_is_eos = (p > 0) and (eos_token_id >= 0) and (int(dt_c[b][p]) == eos_token_id)
                    nd = depth[p] + 1
                    if not p_is_eos and nd < depth_cap:
                        reachable[i] = True
                        depth[i] = nd
                        if nd > best_d:
                            best_d = nd
                            best_v = i
            path = [0] * (best_d + 1)
            cur = best_v
            for d in range(best_d, -1, -1):
                path[d] = cur
                cur = parent[cur]

            length = 0
            for d in range(best_d):
                if length >= depth_cap:
                    break
                out_index[b, length] = b * V + path[d]
                out_tokens[b, length] = int(dt_c[b][path[d + 1]])
                length += 1
            end_tok = int(dt_c[b][best_v])
            end_is_eos = (best_d > 0) and (eos_token_id >= 0) and (end_tok == eos_token_id)
            if end_is_eos or length >= depth_cap:
                out_bonus[b] = int(out_tokens[b, length - 1].item()) if length > 0 else z_tok[0]
            else:
                bonus = z_tok[best_v]
                out_index[b, length] = b * V + best_v
                out_tokens[b, length] = bonus
                length += 1
                out_bonus[b] = bonus
            out_lens[b] = length

    return out_tokens, out_index, out_lens, out_bonus


# ---------------------------------------------------------------------------
# Layer 8: < 2 MB GPU Token Recycling Table (CUDA AOT + Exact CPU Reference)
# ---------------------------------------------------------------------------


class TokenRecyclingTable:
    """< 2 MB GPU adjacency table (`adj[num_rows, 8]` + optional `keys[num_rows]`)
    for training-free self-speculation on zero-head dense models (Qwen3-32B, Gemma-4-31B).
    """

    def __init__(
        self,
        *,
        num_rows: int = TOKEN_RECYCLE_DEFAULT_ROWS,
        tagged: bool = True,
        device: torch.device | str = "cpu",
    ) -> None:
        self.num_rows = max(1, int(num_rows))
        self.tagged = bool(tagged)
        self.device = torch.device(device)
        self.adj_matrix = torch.full(
            (self.num_rows, TOKEN_RECYCLE_DEG), -1, dtype=torch.int32, device=self.device
        )
        self.adj_keys: Optional[torch.Tensor] = (
            torch.full((self.num_rows,), -1, dtype=torch.int32, device=self.device)
            if self.tagged
            else None
        )

    @property
    def memory_bytes(self) -> int:
        total = self.adj_matrix.numel() * self.adj_matrix.element_size()
        if self.adj_keys is not None:
            total += self.adj_keys.numel() * self.adj_keys.element_size()
        return int(total)

    def reset(self) -> None:
        self.adj_matrix.fill_(-1)
        if self.adj_keys is not None:
            self.adj_keys.fill_(-1)

    def _has_cuda_ops(self) -> bool:
        if self.device.type != "cuda":
            return False
        ns = getattr(torch.ops, "blackwell_turbo", None)
        return (
            ns is not None
            and hasattr(ns, "token_recycling_update")
            and hasattr(ns, "token_recycling_draft_tree")
        )

    def update(self, prev_tokens: torch.Tensor, topk_next_ids: torch.Tensor) -> None:
        """Record top-8 next-token candidates for each `prev_tokens[n]`."""
        prev_1d = prev_tokens.reshape(-1).to(dtype=torch.int64, device=self.device).contiguous()
        topk_2d = topk_next_ids.to(dtype=torch.int64, device=self.device).contiguous()
        if topk_2d.ndim == 1:
            topk_2d = topk_2d.unsqueeze(1)
        if prev_1d.numel() == 0:
            return
        if self._has_cuda_ops():
            torch.ops.blackwell_turbo.token_recycling_update(
                prev_1d, topk_2d, self.adj_matrix, self.adj_keys
            )
            return

        # CPU reference fallback
        prev_list = prev_1d.detach().to("cpu").tolist()
        topk_list = topk_2d.detach().to("cpu").tolist()
        for tok, cands in zip(prev_list, topk_list):
            if tok < 0:
                continue
            if self.adj_keys is not None:
                row = hash_tok_slot(tok, self.num_rows)
                self.adj_keys[row] = int(tok)
            else:
                if tok >= self.num_rows:
                    continue
                row = int(tok)
            for c in range(TOKEN_RECYCLE_DEG):
                self.adj_matrix[row, c] = int(cands[c]) if c < len(cands) else -1

    def draft_linear_chain(
        self,
        anchor_ids: torch.Tensor,
        *,
        max_len: int = 8,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract a greedy linear successor chain `[bs, max_len]` from the table.

        Returns `(chain_tokens [bs, max_len], chain_lens [bs])` where `chain_lens[b]`
        counts valid non-cyclic successor tokens found starting from `anchor_ids[b]`.
        """
        anc = anchor_ids.reshape(-1).to(dtype=torch.int64, device=self.device).contiguous()
        bs = int(anc.shape[0])
        L = max(1, int(max_len))
        out_chain = torch.zeros((bs, L), dtype=torch.int64, device=self.device)
        out_lens = torch.zeros((bs,), dtype=torch.int32, device=self.device)
        if bs == 0:
            return out_chain, out_lens

        ns = getattr(torch.ops, "blackwell_turbo", None)
        if (
            self.device.type == "cuda"
            and L <= 32
            and ns is not None
            and hasattr(ns, "token_recycling_draft_linear_chain")
        ):
            ns.token_recycling_draft_linear_chain(
                anc, self.adj_matrix, self.adj_keys, out_chain, out_lens
            )
            return out_chain, out_lens

        cur = anc.clone()
        active = cur >= 0
        seen = torch.full((bs, L + 1), -1, dtype=torch.int64, device=self.device)
        seen[:, 0] = cur
        num_rows = self.num_rows

        for step in range(L):
            if self.adj_keys is not None:
                if self.device.type == "cpu":
                    nxt = torch.full((bs,), -1, dtype=torch.int64)
                    cur_l = cur.tolist()
                    for b in range(bs):
                        if bool(active[b].item()):
                            t = int(cur_l[b])
                            slot = hash_tok_slot(t, num_rows)
                            if int(self.adj_keys[slot].item()) == t:
                                nxt[b] = int(self.adj_matrix[slot, 0].item())
                else:
                    # Bit-exact SplitMix64 slot lookup matching CUDA spec_tree::hash_tok_slot.
                    slots = splitmix64_hash_slots_tensor(cur.clamp(min=0), num_rows)
                    key_hit = self.adj_keys.index_select(0, slots).to(torch.int64) == cur
                    cand0 = self.adj_matrix.index_select(0, slots)[:, 0].to(torch.int64)
                    nxt = torch.where(active & key_hit, cand0, torch.full_like(cur, -1))
            else:
                in_rng = active & (cur >= 0) & (cur < num_rows)
                safe_idx = torch.where(in_rng, cur, torch.zeros_like(cur))
                cand0 = self.adj_matrix.index_select(0, safe_idx)[:, 0].to(torch.int64)
                nxt = torch.where(in_rng, cand0, torch.full_like(cur, -1))

            is_dup = (seen[:, : step + 1] == nxt.unsqueeze(1)).any(dim=1)
            ok = active & (nxt >= 0) & (~is_dup)
            out_chain[:, step] = torch.where(ok, nxt, anc)
            out_lens = out_lens + ok.to(torch.int32)
            seen[:, step + 1] = torch.where(ok, nxt, torch.full_like(nxt, -1))
            cur = nxt
            active = ok

        return out_chain, out_lens

    def draft_tree(
        self,
        anchor_ids: torch.Tensor,
        prefix_lens: torch.Tensor,
        *,
        V: int = 16,
        ff_tokens: Optional[torch.Tensor] = None,
        ff_lens: Optional[torch.Tensor] = None,
        suffix_tokens: Optional[torch.Tensor] = None,
        suffix_lens: Optional[torch.Tensor] = None,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Build a V-node BFS draft tree from the adjacency table.

        Returns `(draft_tokens, positions, ret_index, next_token, next_sibling,
                  local_mask, valid_nodes)`.
        """
        bs = int(anchor_ids.shape[0])
        dev = self.device
        out_draft = torch.zeros((bs, V), dtype=torch.int64, device=dev)
        out_pos = torch.zeros((bs, V), dtype=torch.int64, device=dev)
        out_ret = torch.zeros((bs, V), dtype=torch.int64, device=dev)
        out_nt = torch.full((bs, V), -1, dtype=torch.int64, device=dev)
        out_ns = torch.full((bs, V), -1, dtype=torch.int64, device=dev)
        out_mask = torch.zeros((bs, V, V), dtype=torch.bool, device=dev)
        out_valid = torch.ones((bs,), dtype=torch.int32, device=dev)

        anc = anchor_ids.reshape(-1).to(dtype=torch.int64, device=dev).contiguous()
        plen = prefix_lens.reshape(-1).to(dtype=torch.int64, device=dev).contiguous()

        def _pad_to_v_minus_1(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
            if t is None:
                return None
            t2 = t.to(dtype=torch.int64, device=dev)
            if t2.ndim == 1:
                t2 = t2.unsqueeze(0)
            cols = int(t2.shape[1])
            if cols == V - 1:
                return t2.contiguous()
            padded = torch.zeros((bs, V - 1), dtype=torch.int64, device=dev)
            copy_w = min(cols, V - 1)
            if copy_w > 0:
                padded[:, :copy_w].copy_(t2[:bs, :copy_w])
            return padded

        ff_padded = _pad_to_v_minus_1(ff_tokens)
        suf_padded = _pad_to_v_minus_1(suffix_tokens)

        if self._has_cuda_ops():
            torch.ops.blackwell_turbo.token_recycling_draft_tree(
                anc,
                plen,
                self.adj_matrix,
                self.adj_keys,
                ff_padded,
                None if ff_lens is None else ff_lens.to(dtype=torch.int32, device=dev).contiguous(),
                suf_padded,
                None if suffix_lens is None else suffix_lens.to(dtype=torch.int32, device=dev).contiguous(),
                out_draft,
                out_pos,
                out_ret,
                out_nt,
                out_ns,
                out_mask,
                out_valid,
            )
            return out_draft, out_pos, out_ret, out_nt, out_ns, out_mask, out_valid

        # Exact CPU reference matching token_recycling_draft_tree_kernel
        adj_cpu = self.adj_matrix.detach().to("cpu").tolist()
        keys_cpu = self.adj_keys.detach().to("cpu").tolist() if self.adj_keys is not None else None
        anc_cpu = anc.detach().to("cpu").tolist()
        plen_cpu = plen.detach().to("cpu").tolist()
        fftok_c = ff_padded.detach().to("cpu").tolist() if ff_padded is not None else None
        fflen_c = ff_lens.detach().to("cpu").tolist() if ff_lens is not None else None
        suftok_c = suf_padded.detach().to("cpu").tolist() if suf_padded is not None else None
        suflen_c = suffix_lens.detach().to("cpu").tolist() if suffix_lens is not None else None

        def _load_cands(tok: int) -> List[int]:
            if tok < 0:
                return [-1] * TOKEN_RECYCLE_DEG
            if keys_cpu is not None:
                slot = hash_tok_slot(tok, self.num_rows)
                if int(keys_cpu[slot]) == tok:
                    return [int(x) for x in adj_cpu[slot]]
                return [-1] * TOKEN_RECYCLE_DEG
            if tok < self.num_rows:
                return [int(x) for x in adj_cpu[tok]]
            return [-1] * TOKEN_RECYCLE_DEG

        for b in range(bs):
            flen = min(max(int(fflen_c[b]), 0), V - 1) if (fftok_c is not None and fflen_c is not None) else 0
            slen = min(max(int(suflen_c[b]), 0), V - 1) if (suftok_c is not None and suflen_c is not None) else 0
            node_tok = [int(anc_cpu[b])]
            node_parent = [-1]
            node_depth = [0]
            node_score = [0.0]

            if flen > 0:
                assert fftok_c is not None
                for d in range(flen):
                    if len(node_tok) >= V:
                        break
                    node_tok.append(int(fftok_c[b][d]))
                    node_parent.append(len(node_tok) - 2)
                    node_depth.append(d + 1)
                    node_score.append(0.0)
            if slen > 0 and len(node_tok) < V:
                assert suftok_c is not None
                compat = all(d < slen and int(suftok_c[b][d]) == node_tok[d + 1] for d in range(flen))
                if compat:
                    for d in range(flen, slen):
                        if len(node_tok) >= V:
                            break
                        node_tok.append(int(suftok_c[b][d]))
                        node_parent.append(len(node_tok) - 2)
                        node_depth.append(d + 1)
                        node_score.append(-0.15 * float(d - flen + 1))

            valid_cnt = len(node_tok)
            s_edge: List[List[float]] = []
            s_edge_tok: List[List[int]] = []
            init_n = len(node_tok)
            for u in range(init_n):
                e_sc = [NEG_INF] * TOKEN_RECYCLE_DEG
                e_tk = [-1] * TOKEN_RECYCLE_DEG
                if node_depth[u] >= flen:
                    cands = _load_cands(node_tok[u])
                    seen = {node_tok[w] for w in range(u + 1, init_n) if node_parent[w] == u}
                    for r, cand in enumerate(cands):
                        if cand >= 0 and cand not in seen:
                            seen.add(cand)
                            e_sc[r] = node_score[u] + _TOKEN_RECYCLE_RANK_LOGW[r]
                            e_tk[r] = cand
                s_edge.append(e_sc)
                s_edge_tok.append(e_tk)

            while len(node_tok) < V:
                best_sc = NEG_INF
                best_key = -1
                for u, row_sc in enumerate(s_edge):
                    for r, sc in enumerate(row_sc):
                        ek = u * TOKEN_RECYCLE_DEG + r
                        if sc > NEG_INF and (
                            sc > best_sc or (sc == best_sc and (best_key < 0 or ek < best_key))
                        ):
                            best_sc = sc
                            best_key = ek
                if best_key < 0:
                    idx = len(node_tok)
                    node_tok.append(int(anc_cpu[b]))
                    node_parent.append(idx - 1)
                    node_depth.append(node_depth[idx - 1] + 1)
                    node_score.append(NEG_INF)
                    s_edge.append([NEG_INF] * TOKEN_RECYCLE_DEG)
                    s_edge_tok.append([-1] * TOKEN_RECYCLE_DEG)
                else:
                    u = best_key // TOKEN_RECYCLE_DEG
                    r = best_key % TOKEN_RECYCLE_DEG
                    tok = s_edge_tok[u][r]
                    node_tok.append(tok)
                    node_parent.append(u)
                    node_depth.append(node_depth[u] + 1)
                    node_score.append(best_sc)
                    valid_cnt += 1
                    for r2 in range(TOKEN_RECYCLE_DEG):
                        if s_edge_tok[u][r2] == tok:
                            s_edge[u][r2] = NEG_INF
                    cands = _load_cands(tok)
                    seen_c = set()
                    e_sc = [NEG_INF] * TOKEN_RECYCLE_DEG
                    e_tk = [-1] * TOKEN_RECYCLE_DEG
                    for r2, cand in enumerate(cands):
                        if cand >= 0 and cand not in seen_c:
                            seen_c.add(cand)
                            e_sc[r2] = best_sc + _TOKEN_RECYCLE_RANK_LOGW[r2]
                            e_tk[r2] = cand
                    s_edge.append(e_sc)
                    s_edge_tok.append(e_tk)

            out_valid[b] = valid_cnt
            p_len = int(plen_cpu[b])
            for i in range(V):
                out_draft[b, i] = node_tok[i]
                out_pos[b, i] = p_len + node_depth[i]
                out_ret[b, i] = b * V + i
                for k in range(i + 1, V):
                    if node_parent[k] == i:
                        out_nt[b, i] = k
                        break
                pi = node_parent[i]
                if pi >= 0:
                    for k in range(i + 1, V):
                        if node_parent[k] == pi:
                            out_ns[b, i] = k
                            break
                cur = i
                while cur >= 0:
                    out_mask[b, i, cur] = True
                    cur = node_parent[cur]

        return out_draft, out_pos, out_ret, out_nt, out_ns, out_mask, out_valid


# ---------------------------------------------------------------------------
# Triton Tree Mask Expander And Pre-Allocated GPU Workspace
# ---------------------------------------------------------------------------

if _HAS_TRITON:

    @triton.jit
    def _expand_tree_mask_kernel(
        local_mask_ptr,
        prefix_lens_ptr,
        row_bases_ptr,
        out_mask_ptr,
        V: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        b = tl.program_id(0)
        r = tl.program_id(1)
        tile_c = tl.program_id(2)

        p_len = tl.load(prefix_lens_ptr + b).to(tl.int64)
        row_width = p_len + V
        c_offs = tile_c.to(tl.int64) * BLOCK_C + tl.arange(0, BLOCK_C)
        in_row = c_offs < row_width
        if tl.sum(in_row.to(tl.int32)) == 0:
            return

        base = tl.load(row_bases_ptr + b) + r.to(tl.int64) * row_width
        is_prefix = c_offs < p_len
        local_col = tl.where(is_prefix, 0, c_offs - p_len)
        local_val = tl.load(
            local_mask_ptr + ((b * V + r) * V) + local_col,
            mask=(~is_prefix) & in_row,
            other=0,
        ).to(tl.int1)
        val = tl.where(is_prefix, True, local_val)
        tl.store(out_mask_ptr + base + c_offs, val, mask=in_row)


def expand_tree_mask_fallback(
    local_mask: torch.Tensor,
    prefix_lens_cpu: Sequence[int],
    verify_width: int,
) -> torch.Tensor:
    """Pure-PyTorch fallback for expanding [bs, V, V] masks when Triton is unavailable."""
    parts = []
    bs = int(local_mask.shape[0])
    dev = local_mask.device
    for b in range(bs):
        p = int(prefix_lens_cpu[b])
        if p > 0:
            prefix_part = torch.ones((verify_width, p), dtype=torch.bool, device=dev)
            row = torch.cat((prefix_part, local_mask[b]), dim=1)
        else:
            row = local_mask[b]
        parts.append(row.reshape(-1))
    return torch.cat(parts, dim=0)


class DFlashTreeBuilder:
    """Pre-allocated GPU workspace for zero-alloc V-node tree + ZE/MZE verification."""

    def __init__(
        self,
        *,
        max_bs: int = 2,
        verify_width: int = 32,
        device: torch.device | str = "cuda",
    ) -> None:
        self.max_bs = int(max_bs)
        self.V = int(verify_width)
        self.device = torch.device(device)

        self.draft_tokens = torch.empty((self.max_bs, self.V), dtype=torch.int64, device=self.device)
        self.positions = torch.empty((self.max_bs, self.V), dtype=torch.int64, device=self.device)
        self.retrieve_index = torch.empty((self.max_bs, self.V), dtype=torch.int64, device=self.device)
        self.retrieve_next_token = torch.empty((self.max_bs, self.V), dtype=torch.int64, device=self.device)
        self.retrieve_next_sibling = torch.empty((self.max_bs, self.V), dtype=torch.int64, device=self.device)
        self.local_mask = torch.empty((self.max_bs, self.V, self.V), dtype=torch.bool, device=self.device)

        pin = self.device.type == "cuda"
        self._suffix_host = torch.zeros((self.max_bs, self.V - 1), dtype=torch.int64, pin_memory=pin)
        self._suffix_len_host = torch.zeros((self.max_bs,), dtype=torch.int32, pin_memory=pin)
        self._ff_host = torch.zeros((self.max_bs, self.V - 1), dtype=torch.int64, pin_memory=pin)
        self._ff_len_host = torch.zeros((self.max_bs,), dtype=torch.int32, pin_memory=pin)
        self._tau_host = torch.full((self.max_bs,), 0.65, dtype=torch.float32, pin_memory=pin)
        self._spine_host = torch.full((self.max_bs,), 0.20, dtype=torch.float32, pin_memory=pin)
        self._seed_host = torch.zeros((self.max_bs,), dtype=torch.int64, pin_memory=pin)
        self._temp_host = torch.zeros((self.max_bs,), dtype=torch.float32, pin_memory=pin)
        self._beta_host = torch.full((self.max_bs,), 0.25, dtype=torch.float32, pin_memory=pin)
        self._topk_host = torch.zeros((self.max_bs,), dtype=torch.int32, pin_memory=pin)
        self._topp_host = torch.ones((self.max_bs,), dtype=torch.float32, pin_memory=pin)

        self._suffix_gpu = torch.zeros((self.max_bs, self.V - 1), dtype=torch.int64, device=self.device)
        self._suffix_len_gpu = torch.zeros((self.max_bs,), dtype=torch.int32, device=self.device)
        self._ff_gpu = torch.zeros((self.max_bs, self.V - 1), dtype=torch.int64, device=self.device)
        self._ff_len_gpu = torch.zeros((self.max_bs,), dtype=torch.int32, device=self.device)
        self._tau_gpu = torch.full((self.max_bs,), 0.65, dtype=torch.float32, device=self.device)
        self._spine_gpu = torch.full((self.max_bs,), 0.20, dtype=torch.float32, device=self.device)
        self._seed_gpu = torch.zeros((self.max_bs,), dtype=torch.int64, device=self.device)
        self._temp_gpu = torch.zeros((self.max_bs,), dtype=torch.float32, device=self.device)
        self._beta_gpu = torch.full((self.max_bs,), 0.25, dtype=torch.float32, device=self.device)
        self._topk_gpu = torch.zeros((self.max_bs,), dtype=torch.int32, device=self.device)
        self._topp_gpu = torch.ones((self.max_bs,), dtype=torch.float32, device=self.device)

        self._accept_tokens_buf = torch.zeros((self.max_bs, self.V), dtype=torch.int64, device=self.device)
        self._accept_index_buf = torch.full((self.max_bs, self.V), -1, dtype=torch.int64, device=self.device)
        self._accept_lens_buf = torch.zeros((self.max_bs,), dtype=torch.int32, device=self.device)
        self._bonus_tokens_buf = torch.zeros((self.max_bs,), dtype=torch.int64, device=self.device)

        self._custom_mask_buf: Optional[torch.Tensor] = None
        self._dummy_mask = torch.empty((1,), dtype=torch.bool, device=self.device)
        self._row_bases_buf = torch.zeros((self.max_bs,), dtype=torch.int64, device=self.device)

    def _ensure_custom_mask_buf(self, numel: int) -> torch.Tensor:
        if self._custom_mask_buf is None or self._custom_mask_buf.numel() < numel:
            cap = max(numel, 512 * 1024)
            self._custom_mask_buf = torch.empty((cap,), dtype=torch.bool, device=self.device)
        return self._custom_mask_buf[:numel]

    def expand_custom_mask(
        self,
        *,
        bs: int,
        prefix_lens: torch.Tensor,
        prefix_lens_cpu: Sequence[int],
    ) -> torch.Tensor:
        """Materialize full flattened custom_mask (used by MuseDirectMaskVerifyInput eager fallback)."""
        return self._expand_mask(int(bs), prefix_lens, prefix_lens_cpu)

    def _expand_mask(
        self,
        bs: int,
        prefix_lens: torch.Tensor,
        prefix_lens_cpu: Sequence[int],
    ) -> torch.Tensor:
        acc = 0
        max_row_w = 0
        for b in range(bs):
            rw = int(prefix_lens_cpu[b]) + self.V
            if rw > max_row_w:
                max_row_w = rw
            acc += rw * self.V

        if _HAS_TRITON and self.device.type == "cuda":
            p_gpu = prefix_lens[:bs].to(torch.int64)
            row_elems_per_req = (p_gpu + self.V) * self.V
            self._row_bases_buf[0] = 0
            if bs > 1:
                self._row_bases_buf[1:bs] = torch.cumsum(row_elems_per_req[:-1], dim=0)
            custom_mask = self._ensure_custom_mask_buf(acc)
            block_c = 256
            grid = (bs, self.V, triton.cdiv(max_row_w, block_c))
            _expand_tree_mask_kernel[grid](
                self.local_mask[:bs],
                p_gpu,
                self._row_bases_buf[:bs],
                custom_mask,
                self.V,
                block_c,
                num_warps=4,
            )
            return custom_mask
        return expand_tree_mask_fallback(self.local_mask[:bs], prefix_lens_cpu, self.V)

    def build(
        self,
        *,
        anchor_ids: torch.Tensor,
        prefix_lens: torch.Tensor,
        prefix_lens_cpu: Sequence[int],
        candidate_ids: Optional[torch.Tensor],
        scores: Optional[torch.Tensor],
        suffix_chains: Sequence[Sequence[int]],
        taus: Sequence[float],
        spine_thresholds: Sequence[float],
        expand_mask: bool = True,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Backward-compatible v0.2.0 tree builder."""
        bs = int(anchor_ids.shape[0])
        if bs > self.max_bs:
            raise ValueError(f"DFlashTreeBuilder max_bs={self.max_bs}, got {bs}")

        for b in range(bs):
            chain = suffix_chains[b]
            clen = min(len(chain), self.V - 1)
            self._suffix_len_host[b] = clen
            if clen > 0:
                self._suffix_host[b, :clen] = torch.as_tensor(chain[:clen], dtype=torch.int64)
            self._tau_host[b] = float(taus[b])
            self._spine_host[b] = float(spine_thresholds[b])

        self._suffix_gpu[:bs].copy_(self._suffix_host[:bs], non_blocking=True)
        self._suffix_len_gpu[:bs].copy_(self._suffix_len_host[:bs], non_blocking=True)
        self._tau_gpu[:bs].copy_(self._tau_host[:bs], non_blocking=True)
        self._spine_gpu[:bs].copy_(self._spine_host[:bs], non_blocking=True)

        ns = getattr(torch.ops, "blackwell_turbo", None)
        if self.device.type == "cuda" and ns is not None and hasattr(ns, "extract_dflash_tree"):
            ns.extract_dflash_tree(
                anchor_ids.reshape(-1).to(torch.int64).contiguous(),
                None if candidate_ids is None else candidate_ids[:bs].to(torch.int64).contiguous(),
                None if scores is None else scores[:bs].contiguous(),
                self._suffix_gpu[:bs],
                self._suffix_len_gpu[:bs],
                prefix_lens[:bs].to(torch.int64).contiguous(),
                self._tau_gpu[:bs],
                self._spine_gpu[:bs],
                self.draft_tokens[:bs],
                self.positions[:bs],
                self.retrieve_index[:bs],
                self.retrieve_next_token[:bs],
                self.retrieve_next_sibling[:bs],
                self.local_mask[:bs],
            )
        else:
            dt, pos, ret, nt, ns_t, lm = extract_dflash_tree_v3_ref(
                anchor_ids=anchor_ids.reshape(-1).to(torch.int64),
                candidate_ids=None if candidate_ids is None else candidate_ids[:bs].to(torch.int64),
                scores=None if scores is None else scores[:bs],
                suffix_tokens=self._suffix_gpu[:bs],
                suffix_lens=self._suffix_len_gpu[:bs],
                prefix_lens=prefix_lens[:bs].to(torch.int64),
                tau_sel=self._tau_gpu[:bs],
                spine_thresh=self._spine_gpu[:bs],
                V=self.V,
            )
            self.draft_tokens[:bs].copy_(dt)
            self.positions[:bs].copy_(pos)
            self.retrieve_index[:bs].copy_(ret)
            self.retrieve_next_token[:bs].copy_(nt)
            self.retrieve_next_sibling[:bs].copy_(ns_t)
            self.local_mask[:bs].copy_(lm)

        custom_mask = (
            self._expand_mask(bs, prefix_lens, prefix_lens_cpu)
            if expand_mask
            else self._dummy_mask
        )
        return (
            self.draft_tokens[:bs].reshape(-1),
            self.positions[:bs].reshape(-1),
            self.retrieve_index[:bs],
            self.retrieve_next_token[:bs],
            self.retrieve_next_sibling[:bs],
            custom_mask,
        )

    def build_v3(
        self,
        *,
        anchor_ids: torch.Tensor,
        prefix_lens: torch.Tensor,
        prefix_lens_cpu: Sequence[int],
        candidate_ids: Optional[torch.Tensor],
        scores: Optional[torch.Tensor],
        suffix_chains: Sequence[Sequence[int]],
        taus: Sequence[float],
        spine_thresholds: Sequence[float],
        unary_lse: Optional[torch.Tensor] = None,
        ff_chains: Optional[Sequence[Sequence[int]]] = None,
        seeds: Optional[Sequence[int]] = None,
        temperatures: Optional[Sequence[float]] = None,
        ze_betas: Optional[Sequence[float]] = None,
        score_mode: int = TREE_SCORE_STANDARD,
        expand_mask: bool = True,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """v0.3 tree builder supporting ZE/DICE scoring, tail-mass rho_e, and Priority-0 ff_tokens."""
        bs = int(anchor_ids.shape[0])
        if bs > self.max_bs:
            raise ValueError(f"DFlashTreeBuilder max_bs={self.max_bs}, got {bs}")

        has_ff = ff_chains is not None and any(len(c) > 0 for c in ff_chains)
        for b in range(bs):
            chain = suffix_chains[b]
            clen = min(len(chain), self.V - 1)
            self._suffix_len_host[b] = clen
            if clen > 0:
                self._suffix_host[b, :clen] = torch.as_tensor(chain[:clen], dtype=torch.int64)
            if has_ff and ff_chains is not None:
                fc = ff_chains[b]
                flen = min(len(fc), self.V - 1)
                self._ff_len_host[b] = flen
                if flen > 0:
                    self._ff_host[b, :flen] = torch.as_tensor(fc[:flen], dtype=torch.int64)
            else:
                self._ff_len_host[b] = 0
            self._tau_host[b] = float(taus[b])
            self._spine_host[b] = float(spine_thresholds[b])
            if seeds is not None:
                self._seed_host[b] = int(seeds[b])
            if temperatures is not None:
                self._temp_host[b] = float(temperatures[b])
            if ze_betas is not None:
                self._beta_host[b] = float(ze_betas[b])

        self._suffix_gpu[:bs].copy_(self._suffix_host[:bs], non_blocking=True)
        self._suffix_len_gpu[:bs].copy_(self._suffix_len_host[:bs], non_blocking=True)
        self._tau_gpu[:bs].copy_(self._tau_host[:bs], non_blocking=True)
        self._spine_gpu[:bs].copy_(self._spine_host[:bs], non_blocking=True)
        ff_tok_arg = None
        ff_len_arg = None
        if has_ff:
            self._ff_gpu[:bs].copy_(self._ff_host[:bs], non_blocking=True)
            self._ff_len_gpu[:bs].copy_(self._ff_len_host[:bs], non_blocking=True)
            ff_tok_arg = self._ff_gpu[:bs]
            ff_len_arg = self._ff_len_gpu[:bs]
        seeds_arg = None
        if seeds is not None:
            self._seed_gpu[:bs].copy_(self._seed_host[:bs], non_blocking=True)
            seeds_arg = self._seed_gpu[:bs]
        temps_arg = None
        if temperatures is not None:
            self._temp_gpu[:bs].copy_(self._temp_host[:bs], non_blocking=True)
            temps_arg = self._temp_gpu[:bs]
        betas_arg = None
        if ze_betas is not None:
            self._beta_gpu[:bs].copy_(self._beta_host[:bs], non_blocking=True)
            betas_arg = self._beta_gpu[:bs]

        ns = getattr(torch.ops, "blackwell_turbo", None)
        if self.device.type == "cuda" and ns is not None and hasattr(ns, "extract_dflash_tree_v3"):
            ns.extract_dflash_tree_v3(
                anchor_ids.reshape(-1).to(torch.int64).contiguous(),
                None if candidate_ids is None else candidate_ids[:bs].to(torch.int64).contiguous(),
                None if scores is None else scores[:bs].contiguous(),
                None if unary_lse is None else unary_lse[:bs].to(torch.float32).contiguous(),
                ff_tok_arg,
                ff_len_arg,
                self._suffix_gpu[:bs],
                self._suffix_len_gpu[:bs],
                prefix_lens[:bs].to(torch.int64).contiguous(),
                self._tau_gpu[:bs],
                self._spine_gpu[:bs],
                seeds_arg,
                temps_arg,
                betas_arg,
                int(score_mode),
                self.draft_tokens[:bs],
                self.positions[:bs],
                self.retrieve_index[:bs],
                self.retrieve_next_token[:bs],
                self.retrieve_next_sibling[:bs],
                self.local_mask[:bs],
            )
        else:
            dt, pos, ret, nt, ns_t, lm = extract_dflash_tree_v3_ref(
                anchor_ids=anchor_ids.reshape(-1).to(torch.int64),
                candidate_ids=None if candidate_ids is None else candidate_ids[:bs].to(torch.int64),
                scores=None if scores is None else scores[:bs],
                unary_lse=None if unary_lse is None else unary_lse[:bs],
                ff_tokens=ff_tok_arg,
                ff_lens=ff_len_arg,
                suffix_tokens=self._suffix_gpu[:bs],
                suffix_lens=self._suffix_len_gpu[:bs],
                prefix_lens=prefix_lens[:bs].to(torch.int64),
                tau_sel=self._tau_gpu[:bs],
                spine_thresh=self._spine_gpu[:bs],
                seeds=seeds_arg,
                temperatures=temps_arg,
                ze_beta=betas_arg,
                score_mode=int(score_mode),
                V=self.V,
            )
            self.draft_tokens[:bs].copy_(dt)
            self.positions[:bs].copy_(pos)
            self.retrieve_index[:bs].copy_(ret)
            self.retrieve_next_token[:bs].copy_(nt)
            self.retrieve_next_sibling[:bs].copy_(ns_t)
            self.local_mask[:bs].copy_(lm)

        custom_mask = (
            self._expand_mask(bs, prefix_lens, prefix_lens_cpu)
            if expand_mask
            else self._dummy_mask
        )
        return (
            self.draft_tokens[:bs].reshape(-1),
            self.positions[:bs].reshape(-1),
            self.retrieve_index[:bs],
            self.retrieve_next_token[:bs],
            self.retrieve_next_sibling[:bs],
            custom_mask,
        )

    def accept_tree_ze_mze(
        self,
        *,
        bs: int,
        seeds: Sequence[int],
        temperatures: Sequence[float],
        top_ks: Optional[Sequence[int]] = None,
        top_ps: Optional[Sequence[float]] = None,
        logits: Optional[torch.Tensor] = None,
        topk_vals: Optional[torch.Tensor] = None,
        topk_ids: Optional[torch.Tensor] = None,
        max_depth: Optional[int] = None,
        eos_token_id: int = -1,
        accept_mode: int = ACCEPT_MODE_ZE,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run fused ZE / MZE tree verification (zero dense vocab scatter)."""
        depth_cap = min(self.V, self.V if max_depth is None else int(max_depth))
        for b in range(bs):
            self._seed_host[b] = int(seeds[b])
            self._temp_host[b] = float(temperatures[b])
            self._topk_host[b] = 0 if top_ks is None else int(top_ks[b])
            self._topp_host[b] = 1.0 if top_ps is None else float(top_ps[b])
        self._seed_gpu[:bs].copy_(self._seed_host[:bs], non_blocking=True)
        self._temp_gpu[:bs].copy_(self._temp_host[:bs], non_blocking=True)
        self._topk_gpu[:bs].copy_(self._topk_host[:bs], non_blocking=True)
        self._topp_gpu[:bs].copy_(self._topp_host[:bs], non_blocking=True)

        # Use a contiguous flat slice so bs > 1 and depth_cap < V never triggers
        # a temporary copy in .contiguous() that discards kernel writes.
        out_tok = self._accept_tokens_buf.view(-1)[: bs * depth_cap].view(bs, depth_cap)
        out_idx = self._accept_index_buf.view(-1)[: bs * depth_cap].view(bs, depth_cap)
        out_len = self._accept_lens_buf[:bs]
        out_bon = self._bonus_tokens_buf[:bs]

        ns = getattr(torch.ops, "blackwell_turbo", None)
        if self.device.type == "cuda" and ns is not None:
            if topk_vals is not None and topk_ids is not None and hasattr(ns, "ze_mze_tree_accept_topk"):
                ns.ze_mze_tree_accept_topk(
                    topk_vals.contiguous(),
                    topk_ids.to(torch.int64).contiguous(),
                    self.draft_tokens[:bs],
                    self.positions[:bs],
                    self.retrieve_next_token[:bs],
                    self.retrieve_next_sibling[:bs],
                    self._seed_gpu[:bs],
                    self._temp_gpu[:bs],
                    self._topk_gpu[:bs],
                    self._topp_gpu[:bs],
                    int(eos_token_id),
                    int(accept_mode),
                    out_tok,
                    out_idx,
                    out_len,
                    out_bon,
                )
                return out_tok, out_idx, out_len, out_bon
            if logits is not None and hasattr(ns, "ze_mze_tree_accept"):
                vocab = int(logits.shape[-1])
                tks = [int(self._topk_host[b].item()) for b in range(bs)]
                tps = [float(self._topp_host[b].item()) for b in range(bs)]
                all_bounded_tk = all(
                    1 <= k <= MAX_ACCEPT_TOPK and k < vocab for k in tks
                )
                any_filter = any(1 <= k < vocab for k in tks) or any(
                    0.0 < p < 1.0 for p in tps
                )
                if all_bounded_tk:
                    max_tk = max(tks)
                elif not any_filter:
                    max_tk = -1
                else:
                    max_tk = 0
                ns.ze_mze_tree_accept(
                    logits.view(bs, self.V, -1).contiguous(),
                    self.draft_tokens[:bs],
                    self.positions[:bs],
                    self.retrieve_next_token[:bs],
                    self.retrieve_next_sibling[:bs],
                    self._seed_gpu[:bs],
                    self._temp_gpu[:bs],
                    self._topk_gpu[:bs],
                    self._topp_gpu[:bs],
                    int(max_tk),
                    int(eos_token_id),
                    int(accept_mode),
                    out_tok,
                    out_idx,
                    out_len,
                    out_bon,
                )
                return out_tok, out_idx, out_len, out_bon

        return ze_mze_tree_accept_ref(
            draft_tokens=self.draft_tokens[:bs],
            positions=self.positions[:bs],
            next_token=self.retrieve_next_token[:bs],
            next_sibling=self.retrieve_next_sibling[:bs],
            seeds=self._seed_gpu[:bs],
            temperatures=self._temp_gpu[:bs],
            top_ks=self._topk_gpu[:bs],
            top_ps=self._topp_gpu[:bs],
            logits=None if logits is None else logits.view(bs, self.V, -1),
            topk_vals=topk_vals,
            topk_ids=topk_ids,
            max_depth=depth_cap,
            eos_token_id=int(eos_token_id),
            accept_mode=int(accept_mode),
        )
