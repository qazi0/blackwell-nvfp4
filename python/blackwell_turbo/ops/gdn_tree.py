"""Snapshot-Free Ancestor-Masked GDN Tree Verification, Opt-In AdaptiveSpec,
Opt-In MoE-Spec, and Layer 8 Training-Free Self-Drafting Helpers (v0.3).

Covers:
  1. Closed-form WY / ancestor-masked Gated DeltaNet (GDN) tree verification and
     accepted-path recurrent state commit (`DForkTree` Sec. 4.4 / Oda et al. 2026),
     eliminating SGLang's 1.5-12.3 GiB per-node recurrent state snapshots on
     Qwen3.8-27B / Qwen3.6-27B / Qwen3.5 while preserving exact mathematical
     equivalence with sequential replay along every root-to-node path.
  2. Opt-in `AdaptiveSpec` T=0 relative-margin tree acceptance
     (`BLACKWELL_TURBO_ADAPTIVE_SPEC_MARGIN=0.0`, default OFF for exact greedy).
  3. Opt-in `MoE-Spec` (`arXiv:2602.16052`) verification-time per-layer expert
     budget capping (`BLACKWELL_TURBO_MOE_SPEC_BUDGET=0`, default OFF) plus
     exact lossless Layer 8 MoE Top-1/Top-2 Self-Drafting (`MoESelfDraftController`).
  4. Layer 8 `MagicDec` / `TriForce-Self` Sparse-KV Self-Drafting controller for
     64K-256K zero-head dense models (`Qwen3-32B`, `Gemma-4-31B`, FP8/INT8).
"""

from __future__ import annotations

import math
import os
from typing import List, Optional, Sequence, Tuple

import torch

GDN_MAX_TREE_V = 64
GDN_MAX_DK = 256
GDN_L2_NORM_EPS = 1e-6
_GDN_CARVEOUT_DEVICES: set[int] = set()


def warmup_gdn_tree(device: Optional[torch.device | str | int] = None) -> bool:
    """Pre-configure SM120a dynamic SMEM carveouts for GDN tree verify/commit before CUDA graph capture."""
    if not torch.cuda.is_available():
        return False
    ns = getattr(torch.ops, "blackwell_turbo", None)
    if ns is None or not hasattr(ns, "init_gdn_tree_carveouts"):
        return False
    dev_idx: int
    if device is None:
        dev_idx = int(torch.cuda.current_device())
    elif isinstance(device, int):
        dev_idx = int(device)
    else:
        dev = torch.device(device)
        if dev.type != "cuda":
            return False
        dev_idx = int(dev.index) if dev.index is not None else int(torch.cuda.current_device())
    if dev_idx in _GDN_CARVEOUT_DEVICES:
        return True
    if torch.cuda.is_current_stream_capturing():
        return False
    with torch.cuda.device(dev_idx):
        ns.init_gdn_tree_carveouts()
    _GDN_CARVEOUT_DEVICES.add(dev_idx)
    return True


# ---------------------------------------------------------------------------
# Environment Resolvers
# ---------------------------------------------------------------------------


def resolve_adaptive_spec_margin() -> float:
    """Resolve `BLACKWELL_TURBO_ADAPTIVE_SPEC_MARGIN` (default `0.0` = OFF / exact greedy)."""
    try:
        val = float(os.environ.get("BLACKWELL_TURBO_ADAPTIVE_SPEC_MARGIN", "0.0").strip())
    except Exception:
        return 0.0
    if val <= 0.0:
        return 0.0
    return min(1.0, val)


def resolve_moe_spec_budget() -> int:
    """Resolve `BLACKWELL_TURBO_MOE_SPEC_BUDGET` (default `0` = OFF / exact routing)."""
    try:
        val = int(os.environ.get("BLACKWELL_TURBO_MOE_SPEC_BUDGET", "0").strip())
    except Exception:
        return 0
    return max(0, val)


def resolve_magicdec_enabled() -> bool:
    """Resolve `BLACKWELL_TURBO_MAGICDEC_SELF_DRAFT` (default `0` = opt-in)."""
    return os.environ.get("BLACKWELL_TURBO_MAGICDEC_SELF_DRAFT", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


# ---------------------------------------------------------------------------
# Tree Link Utilities
# ---------------------------------------------------------------------------


def parent_from_tree_links(
    next_token: torch.Tensor, next_sibling: torch.Tensor
) -> torch.Tensor:
    """Derive topological `parent_idx [bs, V]` (int32) from `(next_token, next_sibling)`.

    Root node `0` has `parent_idx[b, 0] == -1`; every reachable child `ch` satisfies
    `0 <= parent_idx[b, ch] < ch`.
    """
    nt_c = next_token.detach().to("cpu").tolist()
    ns_c = next_sibling.detach().to("cpu").tolist()
    bs = len(nt_c)
    V = len(nt_c[0]) if bs > 0 else 0
    out = [[-1] * V for _ in range(bs)]
    for b in range(bs):
        for u in range(V):
            ch = int(nt_c[b][u])
            while 0 <= ch < V:
                out[b][ch] = u
                ch = int(ns_c[b][ch])
    return torch.tensor(out, dtype=torch.int32, device=next_token.device)


def ancestor_mask_from_parent(parent_idx: torch.Tensor) -> torch.Tensor:
    """Build bool ancestor closure matrix `[bs, V, V]` from `parent_idx [bs, V]`."""
    p_c = parent_idx.detach().to("cpu").tolist()
    bs = len(p_c)
    V = len(p_c[0]) if bs > 0 else 0
    mask = torch.zeros((bs, V, V), dtype=torch.bool)
    for b in range(bs):
        for i in range(V):
            mask[b, i, i] = True
            p = int(p_c[b][i])
            if 0 <= p < i:
                mask[b, i] |= mask[b, p]
    return mask.to(device=parent_idx.device)


def extract_local_accept_path(
    accept_index: torch.Tensor, verify_width: int
) -> torch.Tensor:
    """Convert global `accept_index [bs, max_depth]` (`b*V + local_v`) into local `int32` `[bs, max_depth]`.

    Preserves `-1` sentinel entries for invalid/unaccepted slots so `gdn_tree_commit`
    truncates instead of replaying root node `0`.
    """
    V = max(1, int(verify_width))
    clamped = accept_index.to(torch.int64).clamp(min=0)
    local = torch.remainder(clamped, V)
    return torch.where(accept_index >= 0, local, torch.full_like(local, -1)).to(torch.int32)


# ---------------------------------------------------------------------------
# 1. Snapshot-Free Ancestor-Masked GDN Tree Verification & Commit
# ---------------------------------------------------------------------------


def _l2_normalize_last(x: torch.Tensor, eps: float = GDN_L2_NORM_EPS) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def gdn_tree_verify_naive_snapshot_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    parent_idx: torch.Tensor,
    *,
    scale: Optional[float] = None,
    l2_norm_qk: bool = True,
    state_indices: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Reference naive per-node state-snapshot replay along every root-to-node path.

    Allocates `[bs, V, H_v, D_k, D_v]` snapshots (the exact memory bottleneck
    eliminated by `gdn_tree_verify`) and is used as the mathematical oracle to
    verify closed-form snapshot-free parity.
    """
    bs, V, H_k, D_k = q.shape
    H_v = int(v.shape[2])
    D_v = int(v.shape[3])
    assert H_v % H_k == 0, f"H_v ({H_v}) must be a multiple of H_k ({H_k})"
    gqa = H_v // H_k
    fscale = (1.0 / math.sqrt(float(D_k))) if (scale is None or scale <= 0.0) else float(scale)

    qf = q.float()
    kf = k.float()
    vf = v.float()
    if l2_norm_qk:
        qf = _l2_normalize_last(qf)
        kf = _l2_normalize_last(kf)
    if gqa > 1:
        qf = qf.repeat_interleave(gqa, dim=2)
        kf = kf.repeat_interleave(gqa, dim=2)
    gf = g.float()
    bf = beta.float()
    sf = state.float()
    p_cpu = parent_idx.detach().to("cpu").tolist()
    si_cpu = (
        state_indices.detach().to("cpu").tolist()
        if state_indices is not None
        else list(range(bs))
    )

    out = torch.zeros((bs, V, H_v, D_v), dtype=torch.float32, device=q.device)
    snapshots = torch.zeros((bs, V, H_v, D_k, D_v), dtype=torch.float32, device=q.device)

    for b in range(bs):
        s_init = sf[int(si_cpu[b])]  # [H_v, D_k, D_v]
        for i in range(V):
            p = -1 if i == 0 else int(p_cpu[b][i])
            s_prev = s_init if (p < 0 or p >= i) else snapshots[b, p]
            alpha = torch.exp(gf[b, i]).view(H_v, 1, 1)  # [H_v, 1, 1]
            bi = bf[b, i].view(H_v, 1)  # [H_v, 1]
            ki = kf[b, i]  # [H_v, D_k]
            vi = vf[b, i]  # [H_v, D_v]
            qi = qf[b, i]  # [H_v, D_k]

            s_decayed = s_prev * alpha
            sk = torch.einsum("hkv,hk->hv", s_decayed, ki)
            u_i = bi * (vi - sk)
            s_cur = s_decayed + torch.einsum("hk,hv->hkv", ki, u_i)
            snapshots[b, i] = s_cur
            out[b, i] = fscale * torch.einsum("hkv,hk->hv", s_cur, qi)

    return out.to(dtype=q.dtype), snapshots


def gdn_tree_verify_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    parent_idx: torch.Tensor,
    *,
    scale: Optional[float] = None,
    l2_norm_qk: bool = True,
    state_indices: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Closed-form snapshot-free ancestor-masked GDN tree verification (CPU/GPU reference).

    Matches `sm120_gdn_tree_verify_kernel` Equations 1-3 exactly with zero
    per-node `[D_k, D_v]` state snapshots. Returns `(out [bs, V, H_v, D_v], u_cache [bs, V, H_v, D_v])`.
    """
    bs, V, H_k, D_k = q.shape
    H_v = int(v.shape[2])
    D_v = int(v.shape[3])
    assert 1 <= V <= GDN_MAX_TREE_V, f"V must be in [1, {GDN_MAX_TREE_V}], got {V}"
    assert H_v % H_k == 0, f"H_v ({H_v}) must be a multiple of H_k ({H_k})"
    gqa = H_v // H_k
    fscale = (1.0 / math.sqrt(float(D_k))) if (scale is None or scale <= 0.0) else float(scale)

    qf = q.float()
    kf = k.float()
    vf = v.float()
    if l2_norm_qk:
        qf = _l2_normalize_last(qf)
        kf = _l2_normalize_last(kf)
    if gqa > 1:
        qf = qf.repeat_interleave(gqa, dim=2)
        kf = kf.repeat_interleave(gqa, dim=2)
    gf = g.float()
    bf = beta.float()
    sf = state.float()

    p_cpu = parent_idx.detach().to("cpu").tolist()
    anc_mask = ancestor_mask_from_parent(parent_idx).to(device=q.device)  # [bs, V, V]
    strict_mask = anc_mask.clone()
    diag_idx = torch.arange(V, device=q.device)
    strict_mask[:, diag_idx, diag_idx] = False

    si_cpu = (
        state_indices.detach().to("cpu").tolist()
        if state_indices is not None
        else list(range(bs))
    )

    out = torch.zeros((bs, V, H_v, D_v), dtype=torch.float32, device=q.device)
    u_cache = torch.zeros((bs, V, H_v, D_v), dtype=torch.float32, device=q.device)

    for b in range(bs):
        # Cumulative path log-decay Gamma_i [V, H_v]
        gamma = torch.zeros((V, H_v), dtype=torch.float32, device=q.device)
        for i in range(V):
            p = -1 if i == 0 else int(p_cpu[b][i])
            if 0 <= p < i:
                gamma[i] = gamma[p] + gf[b, i]
            else:
                gamma[i] = gf[b, i]

        # Ancestor decay factor exp(Gamma_i - Gamma_j) masked to anc_mask[b]
        # Shape: [H_v, V, V]
        g_diff = gamma.transpose(0, 1).unsqueeze(2) - gamma.transpose(0, 1).unsqueeze(1)
        anc_b = anc_mask[b].unsqueeze(0)  # [1, V, V]
        strict_b = strict_mask[b].unsqueeze(0)  # [1, V, V]
        decay_anc = torch.where(anc_b, torch.exp(torch.where(anc_b, g_diff, torch.zeros_like(g_diff))), torch.zeros_like(g_diff))
        decay_strict = torch.where(strict_b, decay_anc, torch.zeros_like(decay_anc))

        # K: [H_v, V, D_k], Q: [H_v, V, D_k], V_t: [H_v, V, D_v]
        kb = kf[b].permute(1, 0, 2)
        qb = qf[b].permute(1, 0, 2)
        vb = vf[b].permute(1, 0, 2)
        bb = bf[b].transpose(0, 1)  # [H_v, V]
        eg = torch.exp(gamma.transpose(0, 1))  # [H_v, V]

        # M[h, i, j] = beta[h, i] * decay_strict[h, i, j] * (k_i . k_j)
        kk = torch.bmm(kb, kb.transpose(1, 2))  # [H_v, V, V]
        M = bb.unsqueeze(2) * decay_strict * kk
        qk = torch.bmm(qb, kb.transpose(1, 2)) * decay_anc  # [H_v, V, V]

        s_init = sf[int(si_cpu[b])]  # [H_v, D_k, D_v]
        # Single pass over S_init for both K and Q
        sk = torch.bmm(kb, s_init)  # [H_v, V, D_v]
        sq = torch.bmm(qb, s_init)  # [H_v, V, D_v]

        rhs = bb.unsqueeze(2) * (vb - eg.unsqueeze(2) * sk)  # [H_v, V, D_v]

        # Exact unit lower-triangular solve (I + M) U = R via forward substitution
        U = torch.zeros_like(rhs)
        for i in range(V):
            if i == 0:
                U[:, 0, :] = rhs[:, 0, :]
            else:
                # M[:, i, :i] @ U[:, :i, :]
                corr = torch.einsum("hj,hjd->hd", M[:, i, :i], U[:, :i, :])
                U[:, i, :] = rhs[:, i, :] - corr

        u_cache[b] = U.permute(1, 0, 2)
        o_b = fscale * (eg.unsqueeze(2) * sq + torch.bmm(qk, U))
        out[b] = o_b.permute(1, 0, 2)

    return out.to(dtype=q.dtype), u_cache


def gdn_tree_commit_ref(
    state: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    accept_path: torch.Tensor,
    accept_lens: torch.Tensor,
    *,
    u_cache: Optional[torch.Tensor] = None,
    l2_norm_qk: bool = True,
    state_indices: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """In-place accepted-path GDN recurrent state commit (Eq. 4 `u_cache` or stateless).

    Mutates and returns `state [num_slots, H_v, D_k, D_v]` (float32).
    """
    bs, V, H_k, D_k = k.shape
    H_v = int(v.shape[2])
    gqa = H_v // H_k
    kf = k.float()
    vf = v.float()
    if l2_norm_qk:
        kf = _l2_normalize_last(kf)
    if gqa > 1:
        kf = kf.repeat_interleave(gqa, dim=2)
    gf = g.float()
    bf = beta.float()
    ap_cpu = accept_path.detach().to("cpu").tolist()
    al_cpu = accept_lens.detach().to("cpu").tolist()
    si_cpu = (
        state_indices.detach().to("cpu").tolist()
        if state_indices is not None
        else list(range(bs))
    )

    for b in range(bs):
        L = min(max(int(al_cpu[b]), 0), len(ap_cpu[b]))
        if L <= 0:
            continue
        s_slot = int(si_cpu[b])
        if s_slot < 0 or s_slot >= int(state.shape[0]):
            continue
        nodes: List[int] = []
        for t in range(L):
            n_idx = int(ap_cpu[b][t])
            if n_idx < 0 or n_idx >= V:
                break
            nodes.append(n_idx)
        if not nodes:
            continue

        if u_cache is not None:
            # Closed-form Eq. 4 rank-L commit
            uc = u_cache[b].float()  # [V, H_v, D_v]
            path_g = torch.stack([gf[b, n] for n in nodes], dim=0)  # [L, H_v]
            cum_g = torch.cumsum(path_g, dim=0)  # [L, H_v]
            total_g = cum_g[-1]  # [H_v]
            decay_init = torch.exp(total_g).view(H_v, 1, 1)
            weights = torch.exp(total_g.unsqueeze(0) - cum_g)  # [L, H_v]
            k_path = torch.stack([kf[b, n] for n in nodes], dim=0)  # [L, H_v, D_k]
            u_path = torch.stack([uc[n] for n in nodes], dim=0) * weights.unsqueeze(2)  # [L, H_v, D_v]
            delta_s = torch.einsum("lhk,lhv->hkv", k_path, u_path)
            state[s_slot].mul_(decay_init).add_(delta_s)
        else:
            # Exact stateless in-place L-step sequential recurrence
            s_cur = state[s_slot]
            for n in nodes:
                alpha = torch.exp(gf[b, n]).view(H_v, 1, 1)
                bi = bf[b, n].view(H_v, 1)
                ki = kf[b, n]
                vi = vf[b, n]
                s_cur = s_cur * alpha
                sk = torch.einsum("hkv,hk->hv", s_cur, ki)
                ui = bi * (vi - sk)
                s_cur = s_cur + torch.einsum("hk,hv->hkv", ki, ui)
            state[s_slot].copy_(s_cur)

    return state


def gdn_tree_verify(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    parent_idx: torch.Tensor,
    *,
    scale: Optional[float] = None,
    l2_norm_qk: bool = True,
    state_indices: Optional[torch.Tensor] = None,
    return_u_cache: bool = True,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Run snapshot-free GDN tree verification (SM120a CUDA op with exact CPU fallback)."""
    D_k = int(q.shape[-1])
    fscale = (1.0 / math.sqrt(float(D_k))) if (scale is None or scale <= 0.0) else float(scale)
    ns = getattr(torch.ops, "blackwell_turbo", None)
    if q.is_cuda and ns is not None and hasattr(ns, "gdn_tree_verify"):
        warmup_gdn_tree(q.device)
        out = torch.empty_like(v)
        u_out = (
            torch.empty(v.shape, dtype=torch.float32, device=v.device)
            if return_u_cache
            else None
        )
        ns.gdn_tree_verify(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            g.to(torch.float32).contiguous(),
            beta.to(torch.float32).contiguous(),
            state.to(torch.float32).contiguous(),
            None if state_indices is None else state_indices.to(torch.int64).contiguous(),
            parent_idx.to(torch.int32).contiguous(),
            fscale,
            bool(l2_norm_qk),
            out,
            u_out,
        )
        return out, u_out

    out, u_cache = gdn_tree_verify_ref(
        q,
        k,
        v,
        g,
        beta,
        state,
        parent_idx,
        scale=fscale,
        l2_norm_qk=l2_norm_qk,
        state_indices=state_indices,
    )
    return out, (u_cache if return_u_cache else None)


def gdn_tree_commit(
    state: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    accept_path: torch.Tensor,
    accept_lens: torch.Tensor,
    *,
    u_cache: Optional[torch.Tensor] = None,
    l2_norm_qk: bool = True,
    state_indices: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Commit accepted tree path into GDN recurrent state in-place (SM120a CUDA or CPU)."""
    ns = getattr(torch.ops, "blackwell_turbo", None)
    if state.is_cuda and ns is not None and hasattr(ns, "gdn_tree_commit"):
        warmup_gdn_tree(state.device)
        ns.gdn_tree_commit(
            state,
            None if state_indices is None else state_indices.to(torch.int64).contiguous(),
            k.contiguous(),
            v.contiguous(),
            g.to(torch.float32).contiguous(),
            beta.to(torch.float32).contiguous(),
            None if u_cache is None else u_cache.to(torch.float32).contiguous(),
            accept_path.to(torch.int32).contiguous(),
            accept_lens.to(torch.int32).contiguous(),
            bool(l2_norm_qk),
        )
        return state

    return gdn_tree_commit_ref(
        state,
        k,
        v,
        g,
        beta,
        accept_path,
        accept_lens,
        u_cache=u_cache,
        l2_norm_qk=l2_norm_qk,
        state_indices=state_indices,
    )


# ---------------------------------------------------------------------------
# 2. Opt-In AdaptiveSpec T=0 Margin Acceptance
# ---------------------------------------------------------------------------


def adaptive_spec_t0_tree_accept(
    *,
    logits: torch.Tensor,
    draft_tokens: torch.Tensor,
    next_token: torch.Tensor,
    next_sibling: torch.Tensor,
    gamma_margin: float = 0.0,
    eos_token_id: int = -1,
    max_depth: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Tree acceptance for `T = 0` with opt-in `AdaptiveSpec` probability-ratio margin.

    - `gamma_margin <= 0.0` (default): exact lossless greedy argmax walk.
    - `0.0 < gamma_margin <= 1.0`: a drafted child token `a` at node `v` is
      admissible iff `p_v(a) / p_v(top1) >= gamma_margin` (equivalently
      `logit_v[a] >= logit_v[top1] + log(gamma_margin)`). Selects the longest
      admissible root-to-node path (earliest-insertion tie break), stopping
      immediately on `eos_token_id`.

    Returns `(out_tokens [bs, depth_cap], out_index [bs, depth_cap], out_lens [bs], out_bonus [bs])`.
    """
    bs, V = draft_tokens.shape
    depth_cap = V if max_depth is None else min(V, max(1, int(max_depth)))
    dev = draft_tokens.device
    margin = float(gamma_margin)
    use_margin = 0.0 < margin < 1.0
    log_margin = math.log(margin) if use_margin else 0.0

    lg = logits.view(bs, V, -1).detach().to("cpu", dtype=torch.float32)
    dt_c = draft_tokens.detach().to("cpu").tolist()
    nt_c = next_token.detach().to("cpu").tolist()
    ns_c = next_sibling.detach().to("cpu").tolist()

    out_tokens = torch.zeros((bs, depth_cap), dtype=torch.int64)
    out_index = torch.full((bs, depth_cap), -1, dtype=torch.int64)
    out_lens = torch.ones((bs,), dtype=torch.int32)
    out_bonus = torch.zeros((bs,), dtype=torch.int64)

    for b in range(bs):
        parent = [-1] * V
        for u in range(V):
            ch = int(nt_c[b][u])
            while 0 <= ch < V:
                parent[ch] = u
                ch = int(ns_c[b][ch])

        top1_vals, top1_ids = torch.max(lg[b], dim=-1)
        top1_id_l = top1_ids.tolist()
        top1_val_l = top1_vals.tolist()

        if not use_margin:
            # Exact lossless greedy tree walk
            v = 0
            length = 0
            while length < depth_cap:
                z = int(top1_id_l[v])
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
            continue

        # Margin-admissible longest path search
        vocab_n = int(lg.shape[-1])
        edge_ok = [False] * V
        for u in range(V):
            thresh = float(top1_val_l[u]) + log_margin - 1e-6
            t1_u = int(top1_id_l[u])
            ch = int(nt_c[b][u])
            while 0 <= ch < V:
                ctok = int(dt_c[b][ch])
                if ctok == t1_u or (
                    0 <= ctok < vocab_n and float(lg[b, u, ctok].item()) >= thresh
                ):
                    edge_ok[ch] = True
                ch = int(ns_c[b][ch])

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
            out_bonus[b] = int(out_tokens[b, length - 1].item()) if length > 0 else int(top1_id_l[0])
        else:
            bonus = int(top1_id_l[best_v])
            out_index[b, length] = b * V + best_v
            out_tokens[b, length] = bonus
            length += 1
            out_bonus[b] = bonus
        out_lens[b] = length

    return (
        out_tokens.to(device=dev),
        out_index.to(device=dev),
        out_lens.to(device=dev),
        out_bonus.to(device=dev),
    )


# ---------------------------------------------------------------------------
# 3. Opt-In MoE-Spec (arXiv:2602.16052) & Lossless MoE Top-1/2 Self-Drafting
# ---------------------------------------------------------------------------


def moe_spec_cap_verify_routing(
    router_logits: torch.Tensor,
    top_k: int,
    *,
    expert_budget: Optional[int] = None,
    renorm: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Verification-time per-layer expert budget cap (`MoE-Spec`, arXiv:2602.16052).

    Given `router_logits [num_tokens, num_experts]` for a verify batch/tree:
      - When `budget <= 0` or `budget >= num_experts`: exact standard top-`top_k`
        routing (all experts eligible).
      - When `0 < budget < num_experts`: aggregates router softmax probabilities
        across all `num_tokens` verify nodes, retains the top `B = max(top_k, budget)`
        most important experts for this layer, masks inactive experts to `-inf`,
        selects each token's top-`top_k` experts exclusively from the `B` active
        experts, and renormalizes weights to sum strictly to `1.0`.

    Returns `(topk_weights [N, top_k], topk_ids [N, top_k], active_expert_mask [E])`.
    """
    if router_logits.ndim != 2:
        raise ValueError(
            f"router_logits must be 2D [num_tokens, num_experts], got {tuple(router_logits.shape)}"
        )
    num_tokens, num_experts = router_logits.shape
    k = max(1, min(int(top_k), int(num_experts)))
    budget = resolve_moe_spec_budget() if expert_budget is None else int(expert_budget)

    probs = torch.softmax(router_logits.float(), dim=-1)
    if budget <= 0 or budget >= num_experts:
        active_mask = torch.ones((num_experts,), dtype=torch.bool, device=router_logits.device)
        vals, ids = torch.topk(probs, k=k, dim=-1, largest=True, sorted=True)
        if renorm:
            vals = vals / vals.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return vals.to(dtype=router_logits.dtype), ids.to(torch.int32), active_mask

    B = max(k, min(budget, num_experts))
    # Aggregate verify-tree router mass per expert
    agg_mass = probs.sum(dim=0)  # [num_experts]
    _, kept_experts = torch.topk(agg_mass, k=B, dim=0, largest=True, sorted=False)
    active_mask = torch.zeros((num_experts,), dtype=torch.bool, device=router_logits.device)
    active_mask.scatter_(0, kept_experts, True)

    masked_logits = torch.where(
        active_mask.unsqueeze(0),
        router_logits.float(),
        torch.full_like(router_logits, float("-inf"), dtype=torch.float32),
    )
    masked_probs = torch.softmax(masked_logits, dim=-1)
    vals, ids = torch.topk(masked_probs, k=k, dim=-1, largest=True, sorted=True)
    if renorm:
        vals = vals / vals.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return vals.to(dtype=router_logits.dtype), ids.to(torch.int32), active_mask


class MoESelfDraftController:
    """Lossless Layer 8 MoE Top-1/Top-2 Self-Drafting Controller.

    Drafts tokens using `draft_topk` (`1` or `2`) experts per layer while target
    verification runs the full exact `target_topk` (`6..8`) experts, achieving
    exact lossless output with zero extra VRAM. Automatically adapts draft depth
    `gamma` and bypasses (`gamma=0`) when empirical acceptance drops below floor.
    """

    def __init__(
        self,
        *,
        target_topk: int = 8,
        draft_topk: int = 1,
        max_gamma: int = 6,
        min_accept_floor: float = 1.25,
        ema_decay: float = 0.80,
    ) -> None:
        self.target_topk = max(2, int(target_topk))
        self.draft_topk = max(1, min(int(draft_topk), self.target_topk - 1))
        self.max_gamma = max(1, int(max_gamma))
        self.min_accept_floor = float(min_accept_floor)
        self.ema_decay = float(ema_decay)
        self.alpha_ema: float = 0.72
        self.mean_accept_ema: float = 2.5
        self.total_steps: int = 0

    def route_draft(self, router_logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute exact top-`draft_topk` normalized routing weights for self-drafting."""
        probs = torch.softmax(router_logits.float(), dim=-1)
        vals, ids = torch.topk(probs, k=self.draft_topk, dim=-1, largest=True, sorted=True)
        vals = vals / vals.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return vals.to(dtype=router_logits.dtype), ids.to(torch.int32)

    @property
    def draft_cost_ratio(self) -> float:
        """Approximate draft-to-verify active expert HBM bandwidth ratio."""
        return float(self.draft_topk) / float(self.target_topk)

    def recommend_gamma(self) -> int:
        """Choose draft length `gamma` maximizing expected tokens per target step."""
        if self.total_steps >= 8 and self.mean_accept_ema < self.min_accept_floor:
            return 0
        c = self.draft_cost_ratio
        a = max(0.05, min(0.98, self.alpha_ema))
        best_g = 0
        best_rate = 1.0  # baseline 1-token dense decode
        for g in range(1, self.max_gamma + 1):
            tau = (1.0 - (a ** (g + 1))) / max(1.0 - a, 1e-6)
            rate = tau / (g * c + 1.0)
            if rate > best_rate:
                best_rate = rate
                best_g = g
        return best_g

    def observe_acceptance(self, accepted_tokens: int, drafted_tokens: int) -> None:
        """Update online acceptance EMA after a self-draft verify round."""
        self.total_steps += 1
        acc = max(1, int(accepted_tokens))
        d = max(1, int(drafted_tokens))
        draft_hits = max(0, min(acc - 1, d))
        # Empirical per-token continuation probability estimate
        step_alpha = float(draft_hits) / float(min(d, draft_hits + 1))
        self.alpha_ema = self.ema_decay * self.alpha_ema + (1.0 - self.ema_decay) * step_alpha
        self.mean_accept_ema = (
            self.ema_decay * self.mean_accept_ema + (1.0 - self.ema_decay) * float(acc)
        )


# ---------------------------------------------------------------------------
# 4. Layer 8 MagicDec / TriForce-Self Sparse-KV Self-Drafting Controller
# ---------------------------------------------------------------------------


class MagicDecSelfDraftController:
    """Layer 8 `MagicDec` / `TriForce-Self` Sparse-KV Self-Drafting Controller.

    Targets 64K-256K zero-head dense models (`Qwen3-32B`, `Gemma-4-31B`, FP8/INT8)
    where full-KV attention decode is HBM-bandwidth-bound. During the draft phase,
    the target model attends ONLY to a compact sparse KV subset (attention sinks +
    optional heavy-hitter pages + recent sliding window), then verifies all `gamma`
    drafted tokens in ONE parallel full-KV verify pass for 100% lossless exactness.
    """

    def __init__(
        self,
        *,
        page_size: int = 16,
        min_ctx_len: int = 32768,
        num_sink_tokens: int = 128,
        num_recent_tokens: int = 2048,
        sparse_kv_budget: int = 4096,
        max_gamma: int = 8,
        max_cost_ratio: float = 0.35,
        ema_decay: float = 0.85,
    ) -> None:
        self.page_size = max(1, int(page_size))
        self.min_ctx_len = max(1024, int(min_ctx_len))
        self.num_sink_tokens = max(self.page_size, int(num_sink_tokens))
        self.num_recent_tokens = max(self.page_size, int(num_recent_tokens))
        self.sparse_kv_budget = max(
            self.num_sink_tokens + self.num_recent_tokens, int(sparse_kv_budget)
        )
        self.max_gamma = max(1, int(max_gamma))
        self.max_cost_ratio = float(max_cost_ratio)
        self.ema_decay = float(ema_decay)
        self.alpha_ema: float = 0.78
        self.total_steps: int = 0

    def is_eligible(self, seq_len: int) -> bool:
        s = int(seq_len)
        if s < self.min_ctx_len:
            return False
        cost_ratio = float(min(s, self.sparse_kv_budget)) / float(max(1, s))
        return cost_ratio < self.max_cost_ratio

    def select_draft_pages(
        self,
        seq_len: int,
        page_scores: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Select sorted unique KV page indices `[num_selected_pages]` (int32) for self-drafting.

        Combines:
          - StreamingLLM sink pages `[0 .. num_sink_pages - 1]`,
          - Recent window pages `[total_pages - num_recent_pages .. total_pages - 1]`,
          - Optional top-k heavy-hitter middle pages ranked by `page_scores` (TriForce).
        """
        total_pages = max(1, (int(seq_len) + self.page_size - 1) // self.page_size)
        budget_pages = max(1, self.sparse_kv_budget // self.page_size)
        dev = page_scores.device if page_scores is not None else torch.device("cpu")
        if total_pages <= budget_pages:
            return torch.arange(total_pages, dtype=torch.int32, device=dev)

        sink_pages = min(total_pages, (self.num_sink_tokens + self.page_size - 1) // self.page_size)
        recent_pages = min(
            total_pages - sink_pages,
            (self.num_recent_tokens + self.page_size - 1) // self.page_size,
        )
        middle_lo = sink_pages
        middle_hi = total_pages - recent_pages
        middle_budget = max(0, budget_pages - sink_pages - recent_pages)

        parts: List[torch.Tensor] = [
            torch.arange(0, sink_pages, dtype=torch.int32, device=dev)
        ]
        if middle_budget > 0 and middle_hi > middle_lo:
            avail_mid = middle_hi - middle_lo
            take_mid = min(middle_budget, avail_mid)
            if page_scores is not None and int(page_scores.numel()) >= middle_hi:
                mid_scores = page_scores.reshape(-1)[middle_lo:middle_hi].float()
                _, rel_idx = torch.topk(mid_scores, k=take_mid, largest=True, sorted=False)
                mid_pages = (rel_idx.to(torch.int32) + middle_lo).sort().values
                parts.append(mid_pages)
            else:
                # Uniformly strided middle anchors when page scores are absent (MagicDec fallback)
                stride = torch.linspace(
                    middle_lo, middle_hi - 1, steps=take_mid, device=dev
                ).round().to(torch.int32)
                parts.append(torch.unique(stride))

        if recent_pages > 0:
            parts.append(
                torch.arange(middle_hi, total_pages, dtype=torch.int32, device=dev)
            )
        selected = torch.unique(torch.cat(parts, dim=0), sorted=True)
        return selected.to(torch.int32)

    def plan_draft_step(self, seq_len: int) -> Tuple[int, float]:
        """Compute optimal draft depth `gamma` and predicted speedup over 1-token dense decode.

        Returns `(0, 1.0)` when context is below `min_ctx_len` or sparse draft cannot beat dense.
        """
        s = int(seq_len)
        if not self.is_eligible(s):
            return 0, 1.0
        # Account for fixed weight-read floor (~15% of 64K-256K step) + KV-bandwidth ratio
        kv_ratio = float(min(s, self.sparse_kv_budget)) / float(s)
        c = min(0.95, 0.12 + 0.88 * kv_ratio)
        a = max(0.05, min(0.98, self.alpha_ema))
        best_g = 0
        best_speedup = 1.0
        for g in range(1, self.max_gamma + 1):
            tau = (1.0 - (a ** (g + 1))) / max(1.0 - a, 1e-6)
            speedup = tau / (g * c + 1.0)
            if speedup > best_speedup:
                best_speedup = speedup
                best_g = g
        return best_g, best_speedup

    def observe_acceptance(self, accepted_tokens: int, drafted_tokens: int) -> None:
        self.total_steps += 1
        acc = max(1, int(accepted_tokens))
        d = max(1, int(drafted_tokens))
        hits = max(0, min(acc - 1, d))
        step_alpha = float(hits) / float(min(d, hits + 1))
        self.alpha_ema = self.ema_decay * self.alpha_ema + (1.0 - self.ema_decay) * step_alpha


# Optional FakeTensor registrations for torch.compile when native ops are loaded
def _register_fake_gdn_ops() -> None:
    ns = getattr(torch.ops, "blackwell_turbo", None)
    if ns is None:
        return
    if hasattr(ns, "gdn_tree_verify"):
        try:
            @torch.library.register_fake("blackwell_turbo::gdn_tree_verify")
            def _fake_gdn_tree_verify(
                q, k, v, g, beta, state, state_indices, parent_idx, scale, l2_norm_qk, out, u_out
            ):
                return None
        except Exception:
            pass
    if hasattr(ns, "gdn_tree_commit"):
        try:
            @torch.library.register_fake("blackwell_turbo::gdn_tree_commit")
            def _fake_gdn_tree_commit(
                state, state_indices, k, v, g, beta, u_cache, accept_path, accept_lens, l2_norm_qk
            ):
                return None
        except Exception:
            pass


_register_fake_gdn_ops()
