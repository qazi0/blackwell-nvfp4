"""Wave 1 v0.3 CPU verification suite for ZE/MZE, B=24+V=64, AgSpec 3-tier arenas,
Priority-0 grammar forced tokens, proportional graft cap, adaptive K, and Layer 8
< 2 MB Token Recycling.
"""

from __future__ import annotations

import ctypes
import math
import pathlib
import subprocess
import sys
from typing import Dict, List, Optional, Sequence

import pytest
import torch

from blackwell_nvfp4.ops.suffix import (
    SuffixMatcher,
    compute_proportional_graft_cap,
)
from blackwell_nvfp4.ops.suffix_shadow import (
    ForcedTokenExtractor,
    TokenizerShadowProfile,
)
from blackwell_nvfp4.ops.tree import (
    ACCEPT_MODE_MZE,
    ACCEPT_MODE_ZE,
    TREE_SCORE_DICE,
    TREE_SCORE_STANDARD,
    TREE_SCORE_ZE,
    DFlashTreeBuilder,
    TokenRecyclingTable,
    extract_dflash_tree_v3_ref,
    gumbel_from_u01,
    hash_tok_slot,
    resolve_adaptive_k_enabled,
    resolve_spec_mode,
    resolve_ze_beta,
    rng_u01,
    select_adaptive_k_for_batch,
    splitmix64_hash_slots_tensor,
    splitmix64_step,
    ze_mze_tree_accept_ref,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _require_repo_file(path: pathlib.Path) -> pathlib.Path:
    if not path.is_file():
        pytest.skip(f"repo source file unavailable in clean-wheel test: {path.name}")
    return path


def _read_repo_text(path: pathlib.Path) -> str:
    return _require_repo_file(path).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _compile_suffix_cdylib(tmp_path: pathlib.Path) -> ctypes.CDLL:
    src = _require_repo_file(REPO_ROOT / "csrc" / "cpu" / "suffix_matcher.cpp")
    inc = REPO_ROOT / "csrc" / "cpu"
    out = tmp_path / "libsuffix_v03_test.so"
    cmd = [
        "c++",
        "-O3",
        "-std=c++20",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-shared",
        "-fPIC",
        f"-I{inc}",
        str(src),
        "-o",
        str(out),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, f"C++ compile failed:\n{res.stderr}"
    lib = ctypes.CDLL(str(out))
    lib.bwnvfp4_suffix_store_create.argtypes = [ctypes.c_int64, ctypes.c_int64]
    lib.bwnvfp4_suffix_store_create.restype = ctypes.c_int64
    lib.bwnvfp4_suffix_store_destroy.argtypes = [ctypes.c_int64]
    lib.bwnvfp4_suffix_store_destroy.restype = None
    lib.bwnvfp4_suffix_store_seed_i64.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int64,
    ]
    lib.bwnvfp4_suffix_store_seed_i64.restype = None
    lib.bwnvfp4_suffix_store_append_i64.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int64,
    ]
    lib.bwnvfp4_suffix_store_append_i64.restype = None
    lib.bwnvfp4_suffix_store_bind_session.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
    ]
    lib.bwnvfp4_suffix_store_bind_session.restype = None
    lib.bwnvfp4_suffix_store_session_append_i64.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int64,
    ]
    lib.bwnvfp4_suffix_store_session_append_i64.restype = None
    lib.bwnvfp4_suffix_store_bind_workspace.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
    ]
    lib.bwnvfp4_suffix_store_bind_workspace.restype = None
    lib.bwnvfp4_suffix_store_workspace_seed_i64.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int64,
    ]
    lib.bwnvfp4_suffix_store_workspace_seed_i64.restype = None
    lib.bwnvfp4_suffix_store_graft_cap.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.bwnvfp4_suffix_store_graft_cap.restype = ctypes.c_int32
    lib.bwnvfp4_suffix_store_get_graft_alpha.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
    ]
    lib.bwnvfp4_suffix_store_get_graft_alpha.restype = ctypes.c_float
    lib.bwnvfp4_suffix_store_active_sessions.argtypes = [ctypes.c_int64]
    lib.bwnvfp4_suffix_store_active_sessions.restype = ctypes.c_int64
    lib.bwnvfp4_suffix_store_active_workspaces.argtypes = [ctypes.c_int64]
    lib.bwnvfp4_suffix_store_active_workspaces.restype = ctypes.c_int64
    lib.bwnvfp4_suffix_store_sync_and_match_batch.argtypes = [
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.bwnvfp4_suffix_store_sync_and_match_batch.restype = None
    return lib


def _i64_ptr(seq: Sequence[int]):
    arr = (ctypes.c_int64 * max(1, len(seq)))(*[int(x) for x in seq])
    return arr, ctypes.cast(arr, ctypes.POINTER(ctypes.c_int64))


def _check_tree_invariants(
    draft_tokens: torch.Tensor,
    positions: torch.Tensor,
    next_token: torch.Tensor,
    next_sibling: torch.Tensor,
    local_mask: torch.Tensor,
    prefix_lens: torch.Tensor,
) -> List[List[int]]:
    """Validate strict topological order, distinct siblings, positions, and mask closure."""
    bs, V = draft_tokens.shape
    parents_all: List[List[int]] = []
    for b in range(bs):
        nt = next_token[b].tolist()
        ns = next_sibling[b].tolist()
        dt = draft_tokens[b].tolist()
        pos = positions[b].tolist()
        lm = local_mask[b].tolist()
        plen = int(prefix_lens[b].item())

        parent = [-1] * V
        depth = [0] * V
        for u in range(V):
            seen_sib_toks = set()
            ch = nt[u]
            while ch >= 0:
                assert u < ch < V, f"Non-topological edge {u} -> {ch}"
                assert parent[ch] == -1, f"Node {ch} has multiple parents"
                parent[ch] = u
                depth[ch] = depth[u] + 1
                tok = dt[ch]
                assert tok not in seen_sib_toks, f"Duplicate sibling token {tok} under {u}"
                seen_sib_toks.add(tok)
                ch = ns[ch]

        assert pos[0] == plen
        for i in range(1, V):
            if parent[i] >= 0:
                assert pos[i] == plen + depth[i]
                # Check ancestor closure in local_mask[i]
                anc = set()
                cur = i
                while cur >= 0:
                    anc.add(cur)
                    cur = parent[cur]
                for j in range(V):
                    expected = j in anc
                    assert lm[i][j] is expected, (
                        f"Mask mismatch at b={b}, node={i}, col={j}: got {lm[i][j]} expected {expected}"
                    )
        parents_all.append(parent)
    return parents_all


def _target_probs_from_logits(
    logits_1d: torch.Tensor, temp: float, top_k: int = 0, top_p: float = 1.0
) -> List[float]:
    vals = [float(x) / temp for x in logits_1d.tolist()]
    order = sorted(range(len(vals)), key=lambda i: (-vals[i], i))
    if top_k > 0:
        order = order[:top_k]
    mx = vals[order[0]]
    exps = [math.exp(max(vals[i] - mx, -80.0)) for i in order]
    s = sum(exps)
    probs_ord = [e / s for e in exps]
    if 0.0 < top_p < 1.0:
        cum = 0.0
        kept = 0.0
        for idx in range(len(probs_ord)):
            if idx == 0 or cum < top_p:
                cum += probs_ord[idx]
                kept += probs_ord[idx]
            else:
                probs_ord[idx] = 0.0
        probs_ord = [p / kept for p in probs_ord]
    out = [0.0] * len(vals)
    for idx, tok in enumerate(order):
        out[tok] = probs_ord[idx]
    return out


# ---------------------------------------------------------------------------
# 1. SplitMix64 PRNG Invariants
# ---------------------------------------------------------------------------


def test_splitmix64_prng_open_interval_and_separation():
    u_vals = [rng_u01(12345, pos, vid) for pos in range(5) for vid in range(64)]
    assert all(0.0 < u < 1.0 for u in u_vals)
    assert len(set(u_vals)) > 300
    assert rng_u01(12345, 7, 42) == rng_u01(12345, 7, 42)
    assert rng_u01(12345, 7, 42) != rng_u01(12345, 8, 42)
    assert rng_u01(12345, 7, 42) != rng_u01(99999, 7, 42)
    g_vals = [gumbel_from_u01(u) for u in u_vals]
    assert all(math.isfinite(g) for g in g_vals)
    assert splitmix64_step(0) != splitmix64_step(1)
    assert 0 <= hash_tok_slot(123456, 49152) < 49152


# ---------------------------------------------------------------------------
# 2. ZE Distributional Exactness, Coupling Gain, MZE Certificate, T=0 Collapse
# ---------------------------------------------------------------------------


def test_ze_exact_distribution_matches_target_over_20k_seeds():
    """Empirical proof of arXiv:2612.25280 Algorithm 1 exactness at T=0.8 + top_k/top_p."""
    vocab = 12
    V = 6
    temp = 0.8
    top_k = 8
    top_p = 0.92
    # Non-trivial target distribution p at root node 0
    root_logits = torch.tensor(
        [2.1, 1.7, 1.35, 1.1, 0.85, 0.4, 0.1, -0.3, -0.9, -1.5, -2.0, -2.4],
        dtype=torch.float32,
    )
    expected_p = _target_probs_from_logits(root_logits, temp, top_k=top_k, top_p=top_p)

    # Deliberately mismatched linear/branching draft tree
    draft_tokens = torch.tensor([[0, 5, 2, 1, 9, 3]], dtype=torch.int64)
    positions = torch.tensor([[10, 11, 11, 12, 12, 11]], dtype=torch.int64)
    next_token = torch.tensor([[1, 3, 4, -1, -1, -1]], dtype=torch.int64)
    next_sibling = torch.tensor([[-1, 2, 5, -1, -1, -1]], dtype=torch.int64)
    logits = root_logits.view(1, 1, vocab).expand(1, V, vocab).clone()

    # 1) Token-for-token equivalence against standalone exponential race for 200 seeds
    for seed in range(1, 201):
        out_tok, out_idx, out_len, _ = ze_mze_tree_accept_ref(
            draft_tokens=draft_tokens,
            positions=positions,
            next_token=next_token,
            next_sibling=next_sibling,
            seeds=torch.tensor([seed], dtype=torch.int64),
            temperatures=torch.tensor([temp], dtype=torch.float32),
            top_ks=torch.tensor([top_k], dtype=torch.int32),
            top_ps=torch.tensor([top_p], dtype=torch.float32),
            logits=logits,
            accept_mode=ACCEPT_MODE_ZE,
        )
        # Standalone exponential race at pos_key = positions[0, 0] + 1 = 11
        best_r = -1e30
        best_tok = 0
        for tok, pk in enumerate(expected_p):
            if pk > 0.0:
                r = math.log(rng_u01(seed, 11, tok)) / pk
                if r > best_r:
                    best_r = r
                    best_tok = tok
        assert int(out_tok[0, 0].item()) == best_tok
        assert int(out_idx[0, 0].item()) == 0
        assert int(out_len[0].item()) >= 1

    # 2) Empirical distribution over 20,000 independent seeds matches expected_p tightly
    counts = [0] * vocab
    n_trials = 20000
    for seed in range(1, n_trials + 1):
        best_r = -1e30
        best_tok = 0
        for tok, pk in enumerate(expected_p):
            if pk > 0.0:
                r = math.log(rng_u01(seed, 11, tok)) / pk
                if r > best_r:
                    best_r = r
                    best_tok = tok
        counts[best_tok] += 1

    tv = 0.5 * sum(abs(counts[i] / n_trials - expected_p[i]) for i in range(vocab))
    assert tv < 0.015, f"ZE empirical TV distance {tv:.4f} exceeded 0.015"


def test_ze_coupled_tree_beats_uncoupled_standard_tree_at_t08():
    """Coupled ZE tree build + ZE accept achieves higher acceptance than uncoupled standard tree."""
    torch.manual_seed(7)
    gamma = 6
    V = 24
    vocab = 32
    temp = 0.85

    # Construct a realistic stochastic lattice where draft q matches target p closely
    # over 16 candidates per slot, with entropy high enough that top-1 p < 0.45.
    cand_ids = torch.arange(16, dtype=torch.int64).view(1, 1, 16).expand(1, gamma, 16).clone()
    base_logits = torch.tensor(
        [1.9, 1.75, 1.55, 1.4, 1.25, 1.0, 0.8, 0.5, 0.2, -0.1, -0.4, -0.7, -1.0, -1.3, -1.6, -1.9],
        dtype=torch.float32,
    )
    scores = torch.zeros((1, gamma, 16, 16), dtype=torch.float32)
    for e in range(gamma):
        # Mildly shifted distribution per parent so every parent has realistic entropy
        for p_idx in range(16):
            scores[0, e, p_idx] = torch.roll(base_logits, shifts=(e + p_idx) % 5)

    anchor = torch.tensor([0], dtype=torch.int64)
    plen = torch.tensor([100], dtype=torch.int64)
    suf_t = torch.zeros((1, 1), dtype=torch.int64)
    suf_l = torch.zeros((1,), dtype=torch.int32)
    tau = torch.tensor([temp], dtype=torch.float32)
    spine = torch.tensor([0.0], dtype=torch.float32)

    ze_lens: List[int] = []
    std_lens: List[int] = []
    dice_lens: List[int] = []
    for seed in range(1, 121):
        seed_t = torch.tensor([seed], dtype=torch.int64)
        temp_t = torch.tensor([temp], dtype=torch.float32)
        beta_t = torch.tensor([0.25], dtype=torch.float32)

        for mode, bucket in (
            (TREE_SCORE_ZE, ze_lens),
            (TREE_SCORE_STANDARD, std_lens),
            (TREE_SCORE_DICE, dice_lens),
        ):
            dt, pos, _, nt, ns, _ = extract_dflash_tree_v3_ref(
                anchor_ids=anchor,
                candidate_ids=cand_ids,
                scores=scores,
                suffix_tokens=suf_t,
                suffix_lens=suf_l,
                prefix_lens=plen,
                tau_sel=tau,
                spine_thresh=spine,
                seeds=seed_t,
                temperatures=temp_t,
                ze_beta=beta_t,
                score_mode=mode,
                V=V,
            )
            # Build target logits aligned to each node's depth & parent token
            logits = torch.full((1, V, vocab), -20.0, dtype=torch.float32)
            for v in range(V):
                depth_v = int(pos[0, v].item() - plen[0].item())
                e = min(depth_v, gamma - 1)
                tok_v = int(dt[0, v].item()) % 16
                logits[0, v, :16] = torch.roll(base_logits, shifts=(e + tok_v) % 5)
            _, _, alen, _ = ze_mze_tree_accept_ref(
                draft_tokens=dt,
                positions=pos,
                next_token=nt,
                next_sibling=ns,
                seeds=seed_t,
                temperatures=temp_t,
                logits=logits,
                accept_mode=ACCEPT_MODE_ZE,
            )
            bucket.append(int(alen[0].item()))

    mean_ze = sum(ze_lens) / len(ze_lens)
    mean_std = sum(std_lens) / len(std_lens)
    mean_dice = sum(dice_lens) / len(dice_lens)
    assert mean_ze > mean_std + 0.5, (
        f"Expected coupled ZE ({mean_ze:.2f}) to beat uncoupled standard ({mean_std:.2f})"
    )
    assert mean_dice > mean_std + 0.3, (
        f"Expected DICE ({mean_dice:.2f}) to beat uncoupled standard ({mean_std:.2f})"
    )


def test_mze_counterfactual_monotonicity_certificate_and_eos_stop():
    """Verify MZE strictly satisfies p_v(committed) >= p_v(z_v) and beats ZE length."""
    torch.manual_seed(42)
    V = 16
    vocab = 16
    temp = 0.9
    eos_id = 15

    # Fixed 16-node branching tree
    draft_tokens = torch.tensor(
        [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]], dtype=torch.int64
    )
    positions = torch.tensor(
        [[20, 21, 21, 21, 22, 22, 22, 23, 23, 24, 24, 25, 25, 26, 27, 22]],
        dtype=torch.int64,
    )
    # 0 -> {1, 2, 3}; 1 -> {4, 5}; 2 -> {6, 15(eos)}; 4 -> {7, 8}; 7 -> {9, 10}; 9 -> {11, 12}; 11 -> 13 -> 14
    next_token = torch.tensor(
        [[1, 4, 6, -1, 7, -1, -1, 9, -1, 11, -1, 13, -1, 14, -1, -1]],
        dtype=torch.int64,
    )
    next_sibling = torch.tensor(
        [[-1, 2, 3, -1, 5, -1, 15, 8, -1, 10, -1, 12, -1, -1, -1, -1]],
        dtype=torch.int64,
    )

    ze_total = 0
    mze_total = 0
    for trial in range(1, 201):
        logits = torch.randn((1, V, vocab), dtype=torch.float32) * 1.1
        # Make tree children plausible high-probability modes
        for v in range(V):
            ch = int(next_token[0, v].item())
            while ch >= 0:
                logits[0, v, int(draft_tokens[0, ch].item())] += 1.4
                ch = int(next_sibling[0, ch].item())
        seed_t = torch.tensor([trial * 17], dtype=torch.int64)
        temp_t = torch.tensor([temp], dtype=torch.float32)

        ze_tok, ze_idx, ze_len, _ = ze_mze_tree_accept_ref(
            draft_tokens=draft_tokens,
            positions=positions,
            next_token=next_token,
            next_sibling=next_sibling,
            seeds=seed_t,
            temperatures=temp_t,
            logits=logits,
            eos_token_id=eos_id,
            accept_mode=ACCEPT_MODE_ZE,
        )
        mze_tok, mze_idx, mze_len, mze_bonus = ze_mze_tree_accept_ref(
            draft_tokens=draft_tokens,
            positions=positions,
            next_token=next_token,
            next_sibling=next_sibling,
            seeds=seed_t,
            temperatures=temp_t,
            logits=logits,
            eos_token_id=eos_id,
            accept_mode=ACCEPT_MODE_MZE,
        )
        ze_l = int(ze_len[0].item())
        mze_l = int(mze_len[0].item())
        ze_total += ze_l
        mze_total += mze_l
        assert mze_l >= ze_l, "MZE admissible set strictly contains the ZE path!"

        # Check counterfactual certificate at every committed step along MZE path
        for k in range(mze_l):
            node = int(mze_idx[0, k].item())
            committed = int(mze_tok[0, k].item())
            probs = _target_probs_from_logits(logits[0, node], temp)
            pos_key = int(positions[0, node].item()) + 1
            best_r = -1e30
            z_v = 0
            for tok, pk in enumerate(probs):
                if pk > 0.0:
                    r = math.log(rng_u01(trial * 17, pos_key, tok)) / pk
                    if r > best_r:
                        best_r = r
                        z_v = tok
            assert probs[committed] + 1e-12 >= probs[z_v], (
                f"MZE monotonicity violated at node={node}: p({committed})={probs[committed]} < p({z_v})={probs[z_v]}"
            )
            if k < mze_l - 1:
                assert committed != eos_id, "MZE must terminate immediately on EOS"
        assert int(mze_bonus[0].item()) == int(mze_tok[0, mze_l - 1].item())

    assert mze_total > ze_total, f"Expected MZE ({mze_total}) > ZE ({ze_total})"


def test_t0_greedy_collapse_is_seed_independent():
    """Verify T=0 and T=1e-6 deterministically collapse ZE/MZE/DICE to exact greedy."""
    torch.manual_seed(99)
    gamma = 5
    V = 16
    vocab = 20
    cand_ids = torch.arange(16, dtype=torch.int64).view(1, 1, 16).expand(1, gamma, 16).clone()
    scores = torch.randn((1, gamma, 16, 16), dtype=torch.float32)
    anchor = torch.tensor([0], dtype=torch.int64)
    plen = torch.tensor([50], dtype=torch.int64)
    suf_t = torch.zeros((1, 1), dtype=torch.int64)
    suf_l = torch.zeros((1,), dtype=torch.int32)
    tau = torch.tensor([0.65], dtype=torch.float32)
    spine = torch.tensor([0.2], dtype=torch.float32)

    dt_std, pos_std, _, nt_std, ns_std, lm_std = extract_dflash_tree_v3_ref(
        anchor_ids=anchor,
        candidate_ids=cand_ids,
        scores=scores,
        suffix_tokens=suf_t,
        suffix_lens=suf_l,
        prefix_lens=plen,
        tau_sel=tau,
        spine_thresh=spine,
        score_mode=TREE_SCORE_STANDARD,
        V=V,
    )
    for temp_val in (0.0, 1e-6):
        for mode in (TREE_SCORE_ZE, TREE_SCORE_DICE):
            for seed in (1, 77777):
                dt, pos, _, nt, ns, lm = extract_dflash_tree_v3_ref(
                    anchor_ids=anchor,
                    candidate_ids=cand_ids,
                    scores=scores,
                    suffix_tokens=suf_t,
                    suffix_lens=suf_l,
                    prefix_lens=plen,
                    tau_sel=tau,
                    spine_thresh=spine,
                    seeds=torch.tensor([seed], dtype=torch.int64),
                    temperatures=torch.tensor([temp_val], dtype=torch.float32),
                    ze_beta=torch.tensor([0.25], dtype=torch.float32),
                    score_mode=mode,
                    V=V,
                )
                assert torch.equal(dt, dt_std)
                assert torch.equal(nt, nt_std)
                assert torch.equal(ns, ns_std)
                assert torch.equal(lm, lm_std)

    # Verify accept collapse at T=0 matches exact argmax regardless of seed or mode
    logits = torch.randn((1, V, vocab), dtype=torch.float32)
    t1, i1, l1, b1 = ze_mze_tree_accept_ref(
        draft_tokens=dt_std,
        positions=pos_std,
        next_token=nt_std,
        next_sibling=ns_std,
        seeds=torch.tensor([111], dtype=torch.int64),
        temperatures=torch.tensor([0.0], dtype=torch.float32),
        logits=logits,
        accept_mode=ACCEPT_MODE_ZE,
    )
    t2, i2, l2, b2 = ze_mze_tree_accept_ref(
        draft_tokens=dt_std,
        positions=pos_std,
        next_token=nt_std,
        next_sibling=ns_std,
        seeds=torch.tensor([999999], dtype=torch.int64),
        temperatures=torch.tensor([1e-6], dtype=torch.float32),
        logits=logits,
        accept_mode=ACCEPT_MODE_MZE,
    )
    assert torch.equal(t1, t2)
    assert torch.equal(i1, i2)
    assert torch.equal(l1, l2)
    assert torch.equal(b1, b2)
    assert int(t1[0, 0].item()) == int(torch.argmax(logits[0, 0]).item())


# ---------------------------------------------------------------------------
# 3. Tail-Mass rho_e Preservation (DForkTree Sec. 5.5)
# ---------------------------------------------------------------------------


def test_tail_mass_rho_e_preservation_attenuates_truncated_slots():
    gamma = 4
    V = 12
    cand_ids = torch.arange(16, dtype=torch.int64).view(1, 1, 16).expand(1, gamma, 16).clone()
    scores = torch.zeros((1, gamma, 16, 16), dtype=torch.float32)
    # Slot 0 has two nearly tied candidates (0 and 1); slot 1 has sharp top-1 (2)
    scores[0, 0, :, 0] = 3.0
    scores[0, 0, :, 1] = 2.95
    scores[0, 1, :, 2] = 3.2
    scores[0, 1, :, 3] = 3.1
    scores[0, 2, :, 4] = 3.0
    scores[0, 3, :, 5] = 3.0

    anchor = torch.tensor([0], dtype=torch.int64)
    plen = torch.tensor([10], dtype=torch.int64)
    suf_t = torch.zeros((1, 1), dtype=torch.int64)
    suf_l = torch.zeros((1,), dtype=torch.int32)
    tau = torch.tensor([1.0], dtype=torch.float32)
    spine = torch.tensor([0.0], dtype=torch.float32)

    # Without unary_lse, slot 1 expands deeply because top-16 appears confident
    dt_no_rho, pos_no_rho, _, _, _, _ = extract_dflash_tree_v3_ref(
        anchor_ids=anchor,
        candidate_ids=cand_ids,
        scores=scores,
        suffix_tokens=suf_t,
        suffix_lens=suf_l,
        prefix_lens=plen,
        tau_sel=tau,
        spine_thresh=spine,
        V=V,
    )
    # With massive tail mass at slot 1 (unary_lse[0, 1] = 15.0 >> lse_16 ~ 4.4),
    # slot 1's cumulative log-prob drops sharply, reallocating width to depth-1 siblings!
    unary_lse = torch.tensor([[3.8, 15.0, 15.0, 15.0]], dtype=torch.float32)
    dt_rho, pos_rho, _, _, _, _ = extract_dflash_tree_v3_ref(
        anchor_ids=anchor,
        candidate_ids=cand_ids,
        scores=scores,
        unary_lse=unary_lse,
        suffix_tokens=suf_t,
        suffix_lens=suf_l,
        prefix_lens=plen,
        tau_sel=tau,
        spine_thresh=spine,
        V=V,
    )
    depth1_no_rho = int((pos_no_rho[0] == 11).sum().item())
    depth1_rho = int((pos_rho[0] == 11).sum().item())
    assert depth1_rho > depth1_no_rho, (
        f"Expected tail-mass rho_e penalty on slot 1 to widen depth-1 ({depth1_rho} vs {depth1_no_rho})"
    )


# ---------------------------------------------------------------------------
# 4. Wide Block B=24 + V=64 & Priority-0 Grammar Forced-Token Spine
# ---------------------------------------------------------------------------


def test_b24_v64_wide_block_and_priority0_ff_grammar_spine():
    gamma = 23  # B = 24
    V = 64
    cand_ids = torch.zeros((2, gamma, 16), dtype=torch.int64)
    for e in range(gamma):
        for c in range(16):
            cand_ids[:, e, c] = 1000 + e * 32 + c
    scores = torch.full((2, gamma, 16, 16), -2.0, dtype=torch.float32)
    # Sharp spine along candidate 0 at every depth 0..22 so tree reaches depth 23!
    scores[:, :, :, 0] = 6.0
    scores[:, :, :, 1] = 2.0

    anchor = torch.tensor([7, 8], dtype=torch.int64)
    plen = torch.tensor([200, 300], dtype=torch.int64)
    # Row 0: no ff_tokens, pure wide B=24 tree; Row 1: 5 forced grammar tokens
    ff_toks = torch.tensor(
        [[0, 0, 0, 0, 0], [501, 502, 503, 504, 505]], dtype=torch.int64
    )
    ff_lens = torch.tensor([0, 5], dtype=torch.int32)
    suf_t = torch.zeros((2, 4), dtype=torch.int64)
    suf_l = torch.zeros((2,), dtype=torch.int32)
    tau = torch.tensor([0.65, 0.65], dtype=torch.float32)
    spine = torch.tensor([0.2, 0.2], dtype=torch.float32)

    dt, pos, _, nt, ns, lm = extract_dflash_tree_v3_ref(
        anchor_ids=anchor,
        candidate_ids=cand_ids,
        scores=scores,
        ff_tokens=ff_toks,
        ff_lens=ff_lens,
        suffix_tokens=suf_t,
        suffix_lens=suf_l,
        prefix_lens=plen,
        tau_sel=tau,
        spine_thresh=spine,
        V=V,
    )
    parents = _check_tree_invariants(dt, pos, nt, ns, lm, plen)

    # Row 0 breaks the old B=16 ceiling and reaches full depth 23!
    max_depth_row0 = int((pos[0] - plen[0]).max().item())
    assert max_depth_row0 == 23, f"Expected B=24 tree to reach depth 23, got {max_depth_row0}"

    # Row 1: Priority-0 forced grammar tokens occupy nodes 1..5 with ZERO sibling branching
    assert dt[1, 1:6].tolist() == [501, 502, 503, 504, 505]
    for node_i in range(1, 6):
        assert parents[1][node_i] == node_i - 1
        assert int(ns[1, node_i].item()) == -1, (
            f"Priority-0 forced token node {node_i} must have zero sibling branching"
        )
    # Every remaining node 6..63 must attach strictly at depth >= 5 (parent >= 5)!
    for node_i in range(6, V):
        assert parents[1][node_i] >= 5, (
            f"Node {node_i} attached to parent {parents[1][node_i]} < 5 inside forced spine"
        )


def test_forced_token_extractor_llguidance_xgrammar_and_canonical_bpe():
    # Mock tokenizer where [10, 11] merges non-canonically into [99], while [10, 12] is canonical.
    class _MockTokenizer:
        vocab_size = 128

        def decode(self, ids, skip_special_tokens=False):
            m = {10: '{"', 11: 'id":', 12: 'key":', 13: ' ', 99: '{"id":'}
            return "".join(m.get(i, f"<{i}>") for i in ids)

        def encode(self, text, add_special_tokens=False):
            if text == '{"id":':
                return [99]  # non-canonical merge!
            if text == '{"key":':
                return [10, 12]
            if text == '{"key": ':
                return [10, 12, 13]
            return []

    tok = _MockTokenizer()
    extractor = ForcedTokenExtractor(tokenizer=tok, max_ff_tokens=8, verify_bpe_canonical=True)

    # 1) llguidance compute_ff_tokens with canonical trimming
    class _MockLLGuidance:
        def __init__(self, ff):
            self._ff = ff

        def compute_ff_tokens(self):
            return list(self._ff)

    assert extractor.extract(_MockLLGuidance([10, 12, 13])) == [10, 12, 13]
    # [10, 11] re-encodes as [99] != [10, 11], so canonical verifier trims it!
    assert extractor.extract(_MockLLGuidance([10, 11])) == []

    # 2) xgrammar fill_next_token_bitmask + accept_token + guaranteed rollback
    class _MockXGrammar:
        def __init__(self, forced_seq):
            self._seq = forced_seq
            self.step = 0

        def fill_next_token_bitmask(self, bitmask, idx):
            bitmask.zero_()
            if self.step < len(self._seq):
                tid = self._seq[self.step]
                bitmask[idx, tid // 32] = 1 << (tid % 32)
            else:
                # 2 allowed tokens -> stop forcing
                bitmask[idx, 0] = 0b11

        def accept_token(self, tid):
            assert tid == self._seq[self.step]
            self.step += 1

        def rollback(self, steps):
            self.step -= steps

    xg = _MockXGrammar([10, 12, 13])
    got = extractor.extract(xg)
    assert got == [10, 12, 13]
    assert xg.step == 0, "ForcedTokenExtractor must roll back xgrammar cursor cleanly"


# ---------------------------------------------------------------------------
# 5. AgSpec 3-Tier Arenas (C++20 -Werror + Python Parity) & Proportional Graft Cap
# ---------------------------------------------------------------------------


def test_agspec_three_tier_arenas_cpp_and_python_parity(tmp_path: pathlib.Path):
    lib = _compile_suffix_cdylib(tmp_path)
    store_id = lib.bwnvfp4_suffix_store_create(64, 4096)
    try:
        py_matcher = SuffixMatcher(max_requests=64, max_prompt_tokens=4096, use_native=False)

        # Workspace file tokens (Tier 3)
        ws_seq = [100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 901, 902, 903, 904]
        # Session history tokens (Tier 2)
        sess_seq = [200, 201, 202, 203, 204, 205, 801, 802, 803]
        # Request 1 prompt has a 5-token match (< 6) to ws_seq's suffix [105..109],
        # so Tier 3 Workspace match (len=10) MUST trigger and win!
        req1_prompt = [50, 51, 105, 106, 107, 108, 109, 777, 778, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109]
        # Wait: ensure req1_prompt only has a 5-token overlap before tail so Tier 1 match_len == 5:
        req1_prompt = [50, 105, 106, 107, 108, 109, 777, 778, 999, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109]
        # Request 2 prompt has a 6-token Tier-1 match (== 6), so Tier 3 Workspace MUST NOT override!
        req2_prompt = [50, 104, 105, 106, 107, 108, 109, 601, 602, 999, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109]
        # Request 3 prompt ends with [200..205], matching Tier 2 Session Arena!
        req3_prompt = [300, 301, 200, 201, 202, 203, 204, 205]

        # Seed C++ store
        _, ws_p = _i64_ptr(ws_seq)
        lib.bwnvfp4_suffix_store_workspace_seed_i64(store_id, 77, ws_p, len(ws_seq))
        _, ss_p = _i64_ptr(sess_seq)
        lib.bwnvfp4_suffix_store_session_append_i64(store_id, 55, ss_p, len(sess_seq))

        for rk, pr in ((1, req1_prompt), (2, req2_prompt), (3, req3_prompt)):
            _, pp = _i64_ptr(pr)
            lib.bwnvfp4_suffix_store_seed_i64(store_id, rk, pp, len(pr))
            lib.bwnvfp4_suffix_store_bind_session(store_id, rk, 55)
            lib.bwnvfp4_suffix_store_bind_workspace(store_id, rk, 77)

        # Seed Python fallback identically
        py_matcher.seed_workspace(77, ws_seq)
        py_matcher.session_append(55, sess_seq)
        for rid, pr in (("r1", req1_prompt), ("r2", req2_prompt), ("r3", req3_prompt)):
            py_matcher.seed(rid, pr)
            py_matcher.bind_session(rid, 55)
            py_matcher.bind_workspace(rid, 77)

        def _cpp_query(rk: int, anchor: int):
            rks = (ctypes.c_int64 * 1)(rk)
            prev_t = (ctypes.c_int64 * 1)(0)
            prev_l = (ctypes.c_int32 * 1)(0)
            prev_m = (ctypes.c_int32 * 1)(0)
            prev_ml = (ctypes.c_int32 * 1)(0)
            anc = (ctypes.c_int64 * 1)(anchor)
            out_c = (ctypes.c_int64 * 16)()
            out_meta = (ctypes.c_int32 * 5)()
            lib.bwnvfp4_suffix_store_sync_and_match_batch(
                store_id, 1, rks, prev_t, 0, prev_l, prev_m, prev_ml, anc, 16, 3, out_c, out_meta
            )
            clen = int(out_meta[2])
            return int(out_meta[1]), [int(out_c[i]) for i in range(clen)]

        # Req 1: Tier 1 has ml=5 (< 6) -> Tier 3 Workspace (ml=10) wins with [901..904]!
        ml1_c, cont1_c = _cpp_query(1, 109)
        assert ml1_c == 10 and cont1_c == [901, 902, 903, 904]

        # Req 2: Tier 1 has ml=6 (>= 6) -> Tier 3 Workspace is NOT queried; Tier 1 wins with [601, 602]!
        ml2_c, cont2_c = _cpp_query(2, 109)
        assert ml2_c == 6 and cont2_c[:2] == [601, 602]

        # Req 3: Tier 1 misses -> Tier 2 Session Arena wins with [801, 802, 803]!
        ml3_c, cont3_c = _cpp_query(3, 205)
        assert ml3_c == 6 and cont3_c == [801, 802, 803]

        # Exact Python fallback parity across all 3 requests
        out_cont = torch.zeros((3, 16), dtype=torch.int64)
        out_meta = torch.zeros((3, 5), dtype=torch.int32)
        py_matcher.match_batch(["r1", "r2", "r3"], [109, 109, 205], max_draft=16, min_match=3, out_cont_tokens=out_cont, out_meta=out_meta)
        assert int(out_meta[0, 1].item()) == ml1_c
        assert out_cont[0, : int(out_meta[0, 2].item())].tolist() == cont1_c
        assert int(out_meta[1, 1].item()) == ml2_c
        assert out_cont[1, :2].tolist() == cont2_c[:2]
        assert int(out_meta[2, 1].item()) == ml3_c
        assert out_cont[2, : int(out_meta[2, 2].item())].tolist() == cont3_c

        # Proportional graft cap & online EMA update in C++ store
        assert abs(lib.bwnvfp4_suffix_store_get_graft_alpha(store_id, 1) - 2.0) < 1e-5
        assert lib.bwnvfp4_suffix_store_graft_cap(store_id, 1, 3, 24) == 6
        assert lib.bwnvfp4_suffix_store_graft_cap(store_id, 1, 12, 24) == 24
        assert compute_proportional_graft_cap(3, max_graft=24, alpha=2.0) == 6
        assert compute_proportional_graft_cap(12, max_graft=24, alpha=2.0) == 24

        # Simulate a tier_b (mode=2) step with accept_len=17, match_len=4 -> ratio=(17-1)/4=4.0
        # New EMA = 0.75 * 2.0 + 0.25 * 4.0 = 2.5
        rks = (ctypes.c_int64 * 1)(1)
        prev_t = (ctypes.c_int64 * 1)(0)
        prev_l = (ctypes.c_int32 * 1)(17)
        prev_m = (ctypes.c_int32 * 1)(2)  # tier_b
        prev_ml = (ctypes.c_int32 * 1)(4)
        anc = (ctypes.c_int64 * 1)(109)
        out_c = (ctypes.c_int64 * 16)()
        out_m = (ctypes.c_int32 * 5)()
        lib.bwnvfp4_suffix_store_sync_and_match_batch(
            store_id, 1, rks, prev_t, 0, prev_l, prev_m, prev_ml, anc, 16, 3, out_c, out_m
        )
        alpha_after = lib.bwnvfp4_suffix_store_get_graft_alpha(store_id, 1)
        assert abs(alpha_after - 2.5) < 1e-4, f"Expected EMA alpha 2.5, got {alpha_after}"
        assert lib.bwnvfp4_suffix_store_graft_cap(store_id, 1, 4, 24) == 10

        # Session LRU 64 & Workspace LRU 16 bounds
        for s in range(1, 80):
            _, p = _i64_ptr([s, s + 1, s + 2, s + 3])
            lib.bwnvfp4_suffix_store_session_append_i64(store_id, 1000 + s, p, 4)
        assert lib.bwnvfp4_suffix_store_active_sessions(store_id) <= 64
        for w in range(1, 25):
            _, p = _i64_ptr([w, w + 1, w + 2, w + 3])
            lib.bwnvfp4_suffix_store_workspace_seed_i64(store_id, 2000 + w, p, 4)
        assert lib.bwnvfp4_suffix_store_active_workspaces(store_id) <= 16
    finally:
        lib.bwnvfp4_suffix_store_destroy(store_id)


def test_workspace_packed_tokens_builder():
    class _ByteTok:
        def encode(self, text: str, add_special_tokens: bool = False):
            return [ord(c) for c in text]

    prof = TokenizerShadowProfile(tokenizer=_ByteTok())
    packed = prof.build_workspace_packed_tokens(
        ["def foo():\n    return 1\n", "class Bar:\n    pass\n"]
    )
    assert -1 in packed
    assert all(x == -1 or x >= 0 for x in packed)
    assert len(packed) > 40


# ---------------------------------------------------------------------------
# 6. Layer 8 < 2 MB GPU Token Recycling Table
# ---------------------------------------------------------------------------


def test_token_recycling_under_2mb_tree_and_linear_chain():
    table = TokenRecyclingTable(num_rows=49152, tagged=True, device="cpu")
    assert table.memory_bytes == 49152 * 9 * 4
    assert table.memory_bytes < 2 * 1024 * 1024, (
        f"Token Recycling table must stay < 2 MB, got {table.memory_bytes} bytes"
    )

    # Cold start: valid_nodes == 1
    dt0, pos0, _, nt0, ns0, lm0, valid0 = table.draft_tree(
        torch.tensor([42], dtype=torch.int64),
        torch.tensor([10], dtype=torch.int64),
        V=16,
    )
    assert int(valid0[0].item()) == 1
    _check_tree_invariants(dt0, pos0, nt0, ns0, lm0, torch.tensor([10], dtype=torch.int64))

    # Populate chained transitions 42 -> {43, 44, 45}, 43 -> {46, 47}, 46 -> {48, 49}, 44 -> {50}
    table.update(
        torch.tensor([42, 43, 46, 44], dtype=torch.int64),
        torch.tensor(
            [
                [43, 44, 45, -1, -1, -1, -1, -1],
                [46, 47, -1, -1, -1, -1, -1, -1],
                [48, 49, -1, -1, -1, -1, -1, -1],
                [50, -1, -1, -1, -1, -1, -1, -1],
            ],
            dtype=torch.int64,
        ),
    )

    dt, pos, _, nt, ns, lm, valid = table.draft_tree(
        torch.tensor([42], dtype=torch.int64),
        torch.tensor([100], dtype=torch.int64),
        V=16,
    )
    assert int(valid[0].item()) >= 8
    _check_tree_invariants(dt, pos, nt, ns, lm, torch.tensor([100], dtype=torch.int64))
    assert dt[0, 0].item() == 42
    assert 43 in dt[0, : int(valid[0].item())].tolist()
    assert 48 in dt[0, : int(valid[0].item())].tolist()

    # Tagged collision safety: find a different token hashing to same slot as 42
    slot42 = hash_tok_slot(42, table.num_rows)
    collider = next(t for t in range(1000, 200000) if hash_tok_slot(t, table.num_rows) == slot42)
    _, _, _, _, _, _, valid_col = table.draft_tree(
        torch.tensor([collider], dtype=torch.int64),
        torch.tensor([100], dtype=torch.int64),
        V=16,
    )
    assert int(valid_col[0].item()) == 1, "Tagged table must reject hash-colliding keys"

    # Linear chain extraction (cycle-safe)
    chain, lens = table.draft_linear_chain(torch.tensor([42, collider], dtype=torch.int64), max_len=6)
    assert int(lens[0].item()) == 3
    assert chain[0, :3].tolist() == [43, 46, 48]
    assert int(lens[1].item()) == 0

    # Priority-0 ff_tokens in Token Recycling draft_tree
    dt_ff, pos_ff, _, nt_ff, ns_ff, lm_ff, valid_ff = table.draft_tree(
        torch.tensor([999], dtype=torch.int64),
        torch.tensor([50], dtype=torch.int64),
        V=16,
        ff_tokens=torch.tensor([[11, 42]], dtype=torch.int64),
        ff_lens=torch.tensor([2], dtype=torch.int32),
    )
    assert int(valid_ff[0].item()) >= 5
    assert dt_ff[0, 1:3].tolist() == [11, 42]
    assert int(ns_ff[0, 1].item()) == -1
    assert int(ns_ff[0, 2].item()) == -1
    _check_tree_invariants(dt_ff, pos_ff, nt_ff, ns_ff, lm_ff, torch.tensor([50], dtype=torch.int64))


# ---------------------------------------------------------------------------
# 7. Concurrency-Aware Dynamic K Selector & Env Resolvers
# ---------------------------------------------------------------------------


def test_concurrency_aware_adaptive_k_budget():
    assert select_adaptive_k_for_batch(1) == (64, True)
    assert select_adaptive_k_for_batch(2) == (64, True)
    for bs in range(3, 9):
        assert select_adaptive_k_for_batch(bs) == (16, False)
    for bs in range(9, 17):
        assert select_adaptive_k_for_batch(bs) == (8, False)
    for bs in range(17, 49):
        assert select_adaptive_k_for_batch(bs) == (4, False)
    for bs in range(1, 193):
        k, use_tree = select_adaptive_k_for_batch(bs)
        assert use_tree is (bs <= 2)
        assert 1 <= k <= 64
        assert bs * k <= 192, f"Budget violated at bs={bs}: bs*K={bs*k} > 192"


def test_env_resolvers_defaults_and_overrides(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("BLACKWELL_NVFP4_SPEC_MODE", raising=False)
    monkeypatch.delenv("BLACKWELL_NVFP4_ZE_BETA", raising=False)
    monkeypatch.delenv("BLACKWELL_NVFP4_ADAPTIVE_K", raising=False)
    assert resolve_spec_mode() == "ze"
    assert abs(resolve_ze_beta() - 0.25) < 1e-6
    assert resolve_adaptive_k_enabled() is True

    monkeypatch.setenv("BLACKWELL_NVFP4_SPEC_MODE", "mze")
    monkeypatch.setenv("BLACKWELL_NVFP4_ZE_BETA", "0.4")
    monkeypatch.setenv("BLACKWELL_NVFP4_ADAPTIVE_K", "0")
    assert resolve_spec_mode() == "mze"
    assert abs(resolve_ze_beta() - 0.4) < 1e-6
    assert resolve_adaptive_k_enabled() is False


def test_dflash_tree_builder_v3_end_to_end_cpu():
    builder = DFlashTreeBuilder(max_bs=2, verify_width=16, device="cpu")
    cand_ids = torch.arange(16, dtype=torch.int64).view(1, 1, 16).expand(2, 6, 16).clone()
    scores = torch.randn((2, 6, 16, 16), dtype=torch.float32)
    anchor = torch.tensor([1, 2], dtype=torch.int64)
    plen = torch.tensor([12, 15], dtype=torch.int64)

    dt, pos, ret, nt, ns, cm = builder.build_v3(
        anchor_ids=anchor,
        prefix_lens=plen,
        prefix_lens_cpu=[12, 15],
        candidate_ids=cand_ids,
        scores=scores,
        suffix_chains=[[], [3, 4]],
        taus=[0.8, 0.8],
        spine_thresholds=[0.0, 0.0],
        ff_chains=[[9, 10], []],
        seeds=[101, 202],
        temperatures=[0.8, 0.8],
        ze_betas=[0.25, 0.25],
        score_mode=TREE_SCORE_ZE,
        expand_mask=True,
    )
    assert dt.shape == (32,)
    assert pos.shape == (32,)
    assert cm is not None and cm.numel() == (12 + 16) * 16 + (15 + 16) * 16
    assert builder.draft_tokens[0, 1:3].tolist() == [9, 10]

    logits = torch.randn((2, 16, 20), dtype=torch.float32)
    out_tok, out_idx, out_len, out_bon = builder.accept_tree_ze_mze(
        bs=2,
        seeds=[101, 202],
        temperatures=[0.8, 0.8],
        logits=logits,
        max_depth=8,
        accept_mode=ACCEPT_MODE_ZE,
    )
    assert out_tok.shape == (2, 8)
    assert out_idx.shape == (2, 8)
    assert out_len.shape == (2,)
    assert out_bon.shape == (2,)
    assert all(1 <= int(out_len[b].item()) <= 8 for b in range(2))


# ---------------------------------------------------------------------------
# 8. Static Contract, CUDA Header & Hygiene Checks
# ---------------------------------------------------------------------------


def test_serve_sh_and_cuda_v03_contracts():
    serve_sh = _read_repo_text(REPO_ROOT / "scripts" / "serve.sh")
    for flag in (
        "SGLANG_OPT_DFLASH_AUX_OVERLAP",
        "SGLANG_OPT_DFLASH_DRAFT_L2_PREFETCH",
        "SGLANG_OPT_DFLASH_BATCHED_SMALL_COPY",
        "BLACKWELL_NVFP4_SPEC_MODE",
        "BLACKWELL_NVFP4_ZE_BETA",
        "BLACKWELL_NVFP4_ADAPTIVE_K",
        "BLACKWELL_NVFP4_CUBLASLT_PREFILL",
        "BLACKWELL_NVFP4_A16_CUBLASLT_PREFILL",
        "BLACKWELL_NVFP4_ATTN_BRIDGE",
        "BLACKWELL_NVFP4_SPARSE_LAST_LAYER",
        "BLACKWELL_NVFP4_DRAFT_PREFILL_TAIL_CAP",
        "BLACKWELL_NVFP4_W4A8_MXF8",
        "BLACKWELL_NVFP4_FP8_PREFILL",
        "BLACKWELL_NVFP4_QUEST_SPARSE_KV",
        "BLACKWELL_NVFP4_SCREENED_LMHEAD",
        "MUSE_DFLASH_BLOCK_SIZE",
    ):
        assert flag in serve_sh, f"Missing {flag} in scripts/serve.sh"

    cuh = _read_repo_text(REPO_ROOT / "csrc" / "kernels" / "sm120_dflash_tree.cuh")
    for sym in (
        "PDLWaitPrimary",
        "PDLTriggerSecondary",
        "__shfl_xor_sync",
        "extract_dflash_tree_v3_kernel",
        "ze_mze_tree_accept_topk_kernel",
        "ze_mze_tree_accept_full_logits_kernel",
        "token_recycling_update_kernel",
        "token_recycling_draft_tree_kernel",
    ):
        assert sym in cuh, f"Missing {sym} in sm120_dflash_tree.cuh"

    cu_bind = _read_repo_text(REPO_ROOT / "csrc" / "bindings" / "spec_tree_ops.cu")
    assert "TORCH_LIBRARY_FRAGMENT(blackwell_nvfp4, m)" in cu_bind
    for op_name in (
        "extract_dflash_tree_v3",
        "ze_mze_tree_accept_topk",
        "ze_mze_tree_accept",
        "token_recycling_update",
        "token_recycling_draft_tree",
    ):
        assert op_name in cu_bind

    cpp_suf = _read_repo_text(REPO_ROOT / "csrc" / "cpu" / "suffix_matcher.cpp")
    assert "TORCH_LIBRARY_FRAGMENT(blackwell_nvfp4, m)" in cpp_suf


def test_no_em_dashes_in_wave1_owned_files():
    owned = [
        "scripts/serve.sh",
        "csrc/kernels/sm120_dflash_tree.cuh",
        "csrc/bindings/spec_tree_ops.cu",
        "csrc/cpu/suffix_matcher.hpp",
        "csrc/cpu/suffix_matcher.cpp",
        "python/blackwell_nvfp4/ops/tree.py",
        "python/blackwell_nvfp4/ops/suffix.py",
        "python/blackwell_nvfp4/ops/suffix_shadow.py",
        "sglang_overlays/python/muse_hybrid_spec.py",
        "sglang_overlays/python/dflash_worker_v2.py",
        "python/blackwell_nvfp4/integrations/sglang/suffix_hooks.py",
        "python/blackwell_nvfp4/integrations/vllm/suffix_proposer.py",
        "tests/test_v03_spec_ze.py",
    ]
    for rel in owned:
        text = _read_repo_text(REPO_ROOT / rel)
        assert "\u2014" not in text, f"Em dash found in {rel}"


# ---------------------------------------------------------------------------
# 9. Fix Pass #1 Regression Tests (Audit #41 P0/P1/P2 Coverage)
# ---------------------------------------------------------------------------


def test_splitmix64_tensor_parity_and_unified_token_recycling_hash():
    """Verify P0 #1/#2: bit-exact SplitMix64 parity and single-CTA race-free updates."""
    toks = [0, 1, 2, 42, 1337, 49151, 49152, 151643, 200000, 1_000_000, (1 << 31) - 1]
    toks.extend(range(100, 350))
    tok_t = torch.tensor(toks, dtype=torch.int64)
    got = splitmix64_hash_slots_tensor(tok_t, 49152).tolist()
    exp = [hash_tok_slot(t, 49152) for t in toks]
    assert got == exp, "splitmix64_hash_slots_tensor must match CUDA hash_tok_slot bit-for-bit"

    cuh = _read_repo_text(REPO_ROOT / "csrc" / "kernels" / "sm120_dflash_tree.cuh")
    assert "token_recycling_draft_linear_chain_kernel" in cuh
    assert "launch_token_recycling_draft_linear_chain" in cuh
    assert "s_rows[256]" in cuh, "token_recycling_update_kernel must deduplicate writes race-free"

    vllm_suf = _read_repo_text(
        REPO_ROOT / "python" / "blackwell_nvfp4" / "integrations" / "vllm" / "suffix_proposer.py"
    )
    assert "_bw_token_recycling_update_kernel" in vllm_suf
    assert "_bw_token_recycling_draft_kernel" in vllm_suf
    assert "0x243F6A8885A308D3" in vllm_suf
    assert "0xBF58476D1CE4E5B9" in vllm_suf
    assert "0x7F4A7C15" not in vllm_suf, "Stale 32-bit Knuth hash must not remain in vLLM Triton kernel"


def test_dflash_tree_builder_direct_mask_sentinel_and_expand():
    """Verify P0 #3: expand_mask=False returns 1-elem bool sentinel and expand_custom_mask works."""
    builder = DFlashTreeBuilder(max_bs=2, verify_width=16, device="cpu")
    cand_ids = torch.arange(16, dtype=torch.int64).view(1, 1, 16).expand(2, 4, 16).clone()
    scores = torch.randn((2, 4, 16, 16), dtype=torch.float32)
    anchor = torch.tensor([5, 6], dtype=torch.int64)
    plen = torch.tensor([10, 14], dtype=torch.int64)

    _, _, _, _, _, sentinel = builder.build_v3(
        anchor_ids=anchor,
        prefix_lens=plen,
        prefix_lens_cpu=[10, 14],
        candidate_ids=cand_ids,
        scores=scores,
        suffix_chains=[[], []],
        taus=[0.7, 0.7],
        spine_thresholds=[0.1, 0.1],
        expand_mask=False,
    )
    assert isinstance(sentinel, torch.Tensor)
    assert sentinel.dtype == torch.bool and sentinel.numel() == 1
    expanded = builder.expand_custom_mask(bs=2, prefix_lens=plen, prefix_lens_cpu=[10, 14])
    _, _, _, _, _, direct_full = builder.build_v3(
        anchor_ids=anchor,
        prefix_lens=plen,
        prefix_lens_cpu=[10, 14],
        candidate_ids=cand_ids,
        scores=scores,
        suffix_chains=[[], []],
        taus=[0.7, 0.7],
        spine_thresholds=[0.1, 0.1],
        expand_mask=True,
    )
    assert torch.equal(expanded, direct_full)


def test_ze_mze_nan_inf_small_prob_and_mixed_topk_topp():
    """Verify P0 #5/#8: NaN/Inf/tiny-prob race never collides with token 0; mixed top_ks work."""
    V = 4
    vocab = 10
    draft_tokens = torch.tensor([[1, 2, 3, 4], [1, 2, 3, 4]], dtype=torch.int64)
    positions = torch.tensor([[5, 6, 7, 8], [5, 6, 7, 8]], dtype=torch.int64)
    next_token = torch.tensor([[1, 2, 3, -1], [1, 2, 3, -1]], dtype=torch.int64)
    next_sibling = torch.tensor([[-1, -1, -1, -1], [-1, -1, -1, -1]], dtype=torch.int64)

    # Row 0: token 0 is NaN, token 7 is the sole finite mode; must NEVER pick token 0!
    # Row 1: mixed batch with unbounded top_k=-1 and top_p=0.9, high logit on token 8.
    logits = torch.full((2, V, vocab), -100.0, dtype=torch.float32)
    logits[0, :, 0] = float("nan")
    logits[0, :, 7] = 5.0
    logits[1, :, 8] = 6.0
    logits[1, :, 9] = 5.5

    tok, _, alen, _ = ze_mze_tree_accept_ref(
        draft_tokens=draft_tokens,
        positions=positions,
        next_token=next_token,
        next_sibling=next_sibling,
        seeds=torch.tensor([11, 22], dtype=torch.int64),
        temperatures=torch.tensor([0.7, 0.8], dtype=torch.float32),
        top_ks=torch.tensor([3, -1], dtype=torch.int32),
        top_ps=torch.tensor([0.9, 0.9], dtype=torch.float32),
        logits=logits,
        accept_mode=ACCEPT_MODE_ZE,
    )
    assert int(tok[0, 0].item()) == 7, "NaN token 0 must never be sampled"
    assert int(tok[1, 0].item()) in (8, 9)
    assert int(alen[0].item()) == 1

    # Greedy with NaN at token 0 also picks finite argmax 7
    tok_g, _, _, _ = ze_mze_tree_accept_ref(
        draft_tokens=draft_tokens[:1],
        positions=positions[:1],
        next_token=next_token[:1],
        next_sibling=next_sibling[:1],
        seeds=torch.tensor([11], dtype=torch.int64),
        temperatures=torch.tensor([0.0], dtype=torch.float32),
        logits=logits[:1],
        accept_mode=ACCEPT_MODE_ZE,
    )
    assert int(tok_g[0, 0].item()) == 7


def test_extract_tree_early_exhaustion_linear_padding_and_unary_lse_scale():
    """Verify P1 #11/#12: exhausted frontier pads linearly with unique siblings; DICE unary_lse scales."""
    gamma = 1
    V = 24
    cand_ids = torch.arange(10, 26, dtype=torch.int64).view(1, 1, 16)
    scores = torch.randn((1, 1, 16, 16), dtype=torch.float32)
    anchor = torch.tensor([1], dtype=torch.int64)
    plen = torch.tensor([12], dtype=torch.int64)
    suf_t = torch.zeros((1, V - 1), dtype=torch.int64)
    suf_l = torch.zeros((1,), dtype=torch.int32)
    tau = torch.tensor([0.65], dtype=torch.float32)
    spine = torch.tensor([0.2], dtype=torch.float32)

    dt, pos, _, nt, ns, lm = extract_dflash_tree_v3_ref(
        anchor_ids=anchor,
        candidate_ids=cand_ids,
        scores=scores,
        suffix_tokens=suf_t,
        suffix_lens=suf_l,
        prefix_lens=plen,
        tau_sel=tau,
        spine_thresh=spine,
        V=V,
    )
    # _check_tree_invariants enforces zero duplicate sibling tokens under every parent!
    _check_tree_invariants(dt, pos, nt, ns, lm, plen)

    # Verify DICE mode honors unary_lse cleanly at low tau without exploding penalty
    dt_dice, pos_dice, _, nt_dice, ns_dice, lm_dice = extract_dflash_tree_v3_ref(
        anchor_ids=anchor,
        candidate_ids=cand_ids,
        scores=scores,
        unary_lse=torch.tensor([[12.0]], dtype=torch.float32),
        suffix_tokens=suf_t,
        suffix_lens=suf_l,
        prefix_lens=plen,
        tau_sel=torch.tensor([0.5], dtype=torch.float32),
        spine_thresh=torch.tensor([0.0], dtype=torch.float32),
        seeds=torch.tensor([42], dtype=torch.int64),
        temperatures=torch.tensor([0.8], dtype=torch.float32),
        ze_beta=torch.tensor([1.0], dtype=torch.float32),
        score_mode=TREE_SCORE_DICE,
        V=V,
    )
    _check_tree_invariants(dt_dice, pos_dice, nt_dice, ns_dice, lm_dice, plen)


def test_agspec_lru_read_promotion_and_lockfree_session_compaction(tmp_path: pathlib.Path):
    """Verify P2 #18/#19: read hits promote Session/Workspace LRU and lock-free compaction preserves tail."""
    lib = _compile_suffix_cdylib(tmp_path)
    # Small max_prompt_tokens=128 -> cap = 128 + 32768 = 32896, 2*cap = 65792
    store_id = lib.bwnvfp4_suffix_store_create(32, 128)
    try:
        # 1) Session LRU read promotion: fill 64 sessions [1..64], read session 1, insert 65 -> session 1 survives!
        for s in range(1, 65):
            toks = [1000 + s, 2000 + s, 3000 + s, 4000 + s, 5000 + s]
            _, p = _i64_ptr(toks)
            lib.bwnvfp4_suffix_store_session_append_i64(store_id, s, p, len(toks))

        # Bind req 1 to session 1 and query it to promote session 1 to MRU
        pr1 = [9000, 1001, 2001, 3001]
        _, pp1 = _i64_ptr(pr1)
        lib.bwnvfp4_suffix_store_seed_i64(store_id, 1, pp1, len(pr1))
        lib.bwnvfp4_suffix_store_bind_session(store_id, 1, 1)

        def _query(rk: int, anc_id: int):
            rks = (ctypes.c_int64 * 1)(rk)
            pt = (ctypes.c_int64 * 1)(0)
            pl = (ctypes.c_int32 * 1)(0)
            pm = (ctypes.c_int32 * 1)(0)
            pml = (ctypes.c_int32 * 1)(0)
            anc = (ctypes.c_int64 * 1)(anc_id)
            out_c = (ctypes.c_int64 * 8)()
            out_m = (ctypes.c_int32 * 5)()
            lib.bwnvfp4_suffix_store_sync_and_match_batch(
                store_id, 1, rks, pt, 0, pl, pm, pml, anc, 8, 3, out_c, out_m
            )
            return int(out_m[1]), [int(out_c[i]) for i in range(int(out_m[2]))]

        ml_before, cont_before = _query(1, 3001)
        assert ml_before == 3 and cont_before == [4001, 5001]

        # Insert session 65: must evict session 2 (LRU), NOT session 1 (promoted on read!)
        _, p65 = _i64_ptr([1065, 2065, 3065, 4065])
        lib.bwnvfp4_suffix_store_session_append_i64(store_id, 65, p65, 4)
        ml_after, cont_after = _query(1, 3001)
        assert ml_after == 3 and cont_after == [4001, 5001], "Session 1 must survive eviction after read hit"

        # 2) Workspace LRU read promotion: fill 16 workspaces [1..16], read ws 1, insert 17 -> ws 1 survives!
        for w in range(1, 17):
            toks = [11000 + w, 12000 + w, 13000 + w, 14000 + w]
            _, p = _i64_ptr(toks)
            lib.bwnvfp4_suffix_store_workspace_seed_i64(store_id, w, p, len(toks))
        pr2 = [9999, 11001, 12001, 13001]
        _, pp2 = _i64_ptr(pr2)
        lib.bwnvfp4_suffix_store_seed_i64(store_id, 2, pp2, len(pr2))
        lib.bwnvfp4_suffix_store_bind_workspace(store_id, 2, 1)
        ml_w0, cont_w0 = _query(2, 13001)
        assert ml_w0 == 3 and cont_w0 == [14001]

        _, p17 = _i64_ptr([11017, 12017, 13017, 14017])
        lib.bwnvfp4_suffix_store_workspace_seed_i64(store_id, 17, p17, 4)
        ml_w1, cont_w1 = _query(2, 13001)
        assert ml_w1 == 3 and cont_w1 == [14001], "Workspace 1 must survive eviction after read hit"

        # 3) Lock-free session compaction (> 2*cap = 65792 tokens) preserves tail matches
        chunk = [700 + (i % 50) for i in range(25000)]
        _, pc = _i64_ptr(chunk)
        for _ in range(3):  # 75000 > 65792 -> triggers lock-free compaction
            lib.bwnvfp4_suffix_store_session_append_i64(store_id, 500, pc, len(chunk))
        tail_seg = [88001, 88002, 88003, 88004, 88005]
        _, pt_seg = _i64_ptr(tail_seg)
        lib.bwnvfp4_suffix_store_session_append_i64(store_id, 500, pt_seg, len(tail_seg))
        pr3 = [5, 88001, 88002, 88003]
        _, pp3 = _i64_ptr(pr3)
        lib.bwnvfp4_suffix_store_seed_i64(store_id, 3, pp3, len(pr3))
        lib.bwnvfp4_suffix_store_bind_session(store_id, 3, 500)
        ml_c, cont_c = _query(3, 88003)
        assert ml_c == 3 and cont_c == [88004, 88005]
    finally:
        lib.bwnvfp4_suffix_store_destroy(store_id)

    # Python fallback LRU promotion parity
    py_m = SuffixMatcher(max_requests=16, max_prompt_tokens=128, use_native=False)
    for w in range(1, 17):
        py_m.seed_workspace(w, [21000 + w, 22000 + w, 23000 + w, 24000 + w])
    py_m.seed("rw", [5, 21001, 22001, 23001])
    py_m.bind_workspace("rw", 1)
    _, ml_py0, cont_py0, _, _ = py_m.match("rw", anchor_id=23001, max_draft=4, min_match=3)
    assert ml_py0 == 3 and cont_py0 == [24001]
    py_m.seed_workspace(17, [21017, 22017, 23017, 24017])
    _, ml_py1, cont_py1, _, _ = py_m.match("rw", anchor_id=23001, max_draft=4, min_match=3)
    assert ml_py1 == 3 and cont_py1 == [24001]


def test_fixpass1_serve_sh_worker_and_binding_contracts():
    """Verify P0 #4/#5, P1 #13/#14/#15/#17, P2 #20/#22 static contracts."""
    serve_sh = _read_repo_text(REPO_ROOT / "scripts" / "serve.sh")
    assert "csrc/common:${SGL_PY}/kernels/jit/csrc/common:ro" in serve_sh
    assert "csrc/kernels/sm120_nvfp4_swapab.cuh" in serve_sh
    assert "csrc/kernels/sm120_w4a8_gemm.cuh" in serve_sh
    assert "csrc/kernels/sm120_w4a16_swapab.cuh" in serve_sh
    assert "BLACKWELL_NVFP4_ADAPTIVE_K:-0" in serve_sh

    worker_py = _read_repo_text(REPO_ROOT / "sglang_overlays" / "python" / "dflash_worker_v2.py")
    assert "self._ze_lin_out_tokens" in worker_py
    assert "self._ze_scalar_eos_id" in worker_py
    assert "self._adaptive_cutoff_buf[:bs]" not in worker_py

    hybrid_py = _read_repo_text(REPO_ROOT / "sglang_overlays" / "python" / "muse_hybrid_spec.py")
    assert "_sampling_supports_ze_mze" in hybrid_py
    assert "eos_token_id=self._scalar_eos_id" in hybrid_py

    hooks_py = _read_repo_text(
        REPO_ROOT / "python" / "blackwell_nvfp4" / "integrations" / "sglang" / "suffix_hooks.py"
    )
    assert "lens.max().item()" not in hooks_py
    assert "_bw_tr_cpu_has_warm_chain" in hooks_py

    cu_bind = _read_repo_text(REPO_ROOT / "csrc" / "bindings" / "spec_tree_ops.cu")
    assert "spec_tree_pdl_enabled" in cu_bind
    assert "validate_ze_mze_common_args" in cu_bind
    assert "filter_full_logits_topk_topp_cuda" not in cu_bind
    assert "launch_ze_mze_tree_accept_filtered_full" in cu_bind
    assert "token_recycling_draft_linear_chain" in cu_bind


def test_fixpass2_regressions_and_phase0b_contracts(tmp_path: pathlib.Path):
    """Verify every Fix Pass #2 (#59) fix + Phase-0B/Iter-3A draft tail cap, topk64, & sync removal."""
    # 1) P0 #1: Monotonic next_session_gen_ prevents ABA corruption on erase+re-create
    hpp = _read_repo_text(REPO_ROOT / "csrc" / "cpu" / "suffix_matcher.hpp")
    cpp = _read_repo_text(REPO_ROOT / "csrc" / "cpu" / "suffix_matcher.cpp")
    assert "next_session_gen_" in hpp
    assert "entry.generation = next_session_gen_++;" in cpp
    assert "suffix_store_clear(int store_id) -> ()" in cpp
    assert 'm.impl("suffix_store_clear"' in cpp

    # 2) P0 #2: SuffixMatcher.clear() resets requests, sessions, and workspaces cleanly
    m = SuffixMatcher(max_requests=16, max_prompt_tokens=256, use_native=False)
    m.seed("r1", [10, 11, 12, 13, 14, 15, 10, 11, 12])
    m.session_append(7, [20, 21, 22, 23, 24])
    m.seed_workspace(9, [30, 31, 32, 33, 34])
    m.bind_session("r1", 7)
    m.bind_workspace("r1", 9)
    assert m.get_req_key("r1") is not None
    m.clear()
    assert m.get_req_key("r1") is None
    assert len(m._py_states or {}) == 0
    assert len(m._py_sessions) == 0
    assert len(m._py_workspaces) == 0
    # Store remains usable after clear()
    m.seed("r2", [1, 2, 3, 4, 5, 1, 2, 3])
    _, ml, cont, _, _ = m.match("r2", anchor_id=3, max_draft=4, min_match=3)
    assert ml == 3 and cont[:2] == [4, 5]

    # 3) P0 #3 & P1 #6 & P1 #7: CUDA kernel contracts
    dflash_cuh = _read_repo_text(REPO_ROOT / "csrc" / "kernels" / "sm120_dflash_tree.cuh")
    assert "ze_mze_node_filtered_race_kernel" in dflash_cuh
    assert "ze_mze_tree_walk_from_nodes_kernel" in dflash_cuh
    assert "const float raw = raw_unscaled[c];" in dflash_cuh
    assert "if (!isnan(raw_v))" in dflash_cuh

    # 4) P1 #6: DICE NaN sanitization in Python ref does not poison s_logp
    bs, gamma, top_k, V = 1, 4, 16, 16
    anc = torch.tensor([5], dtype=torch.int64)
    cands = torch.arange(10, 10 + top_k, dtype=torch.int64).view(1, 1, top_k).expand(bs, gamma, top_k).clone()
    scores = torch.zeros((bs, gamma, top_k, top_k), dtype=torch.float32)
    scores[0, :, :, 0] = 5.0
    scores[0, 0, 0, 1] = float("nan")
    dt, pos, _, nt, ns, lm = extract_dflash_tree_v3_ref(
        anchor_ids=anc,
        candidate_ids=cands,
        scores=scores,
        suffix_tokens=torch.zeros((bs, V - 1), dtype=torch.int64),
        suffix_lens=torch.zeros((bs,), dtype=torch.int32),
        prefix_lens=torch.tensor([16], dtype=torch.int64),
        tau_sel=torch.tensor([1.0], dtype=torch.float32),
        spine_thresh=torch.tensor([0.0], dtype=torch.float32),
        seeds=torch.tensor([12345], dtype=torch.int64),
        temperatures=torch.tensor([0.8], dtype=torch.float32),
        ze_beta=torch.tensor([1.0], dtype=torch.float32),
        score_mode=TREE_SCORE_DICE,
        V=V,
    )
    assert dt.shape == (bs, V)
    assert int(dt[0, 1].item()) == 10, "NaN entry in DICE row must not poison valid candidates"

    # 5) P1 #5, P1 #8, Phase-0B draft prefill tail cap & Iter-3A logit_softcap_topk64 in dflash_worker_v2.py
    worker_py = _read_repo_text(REPO_ROOT / "sglang_overlays" / "python" / "dflash_worker_v2.py")
    assert "has_stop_token_ids" in worker_py
    assert "default_prefix_key(" in worker_py
    assert "BLACKWELL_NVFP4_DRAFT_PREFILL_TAIL_CAP" in worker_py
    assert "logit_softcap_topk64_out" in worker_py
    assert "int(seq_lens_cpu.sum().item())" not in worker_py
    # Guard #89/#90: _accept_block must take has_stop_token_ids and never reference unbound `batch`
    import ast as _ast

    w_tree = _ast.parse(worker_py)
    accept_fn = next(
        n
        for n in _ast.walk(w_tree)
        if isinstance(n, _ast.FunctionDef) and n.name == "_accept_block"
    )
    accept_args = {a.arg for a in accept_fn.args.args + accept_fn.args.kwonlyargs}
    assert "has_stop_token_ids" in accept_args
    assert "batch" not in accept_args
    accept_loads = {
        n.id
        for n in _ast.walk(accept_fn)
        if isinstance(n, _ast.Name) and isinstance(n.ctx, _ast.Load)
    }
    assert "batch" not in accept_loads, "_accept_block must not reference unbound `batch`"

    # 6) P1 #6 DICE beta=1.0, Phase-0B zero-sync prep & Iter-3A logit_softcap_topk64 in muse_hybrid_spec.py
    hybrid_py = _read_repo_text(REPO_ROOT / "sglang_overlays" / "python" / "muse_hybrid_spec.py")
    assert '[1.0] * bs if self.spec_mode == "dice"' in hybrid_py
    assert "int(seq_lens_cpu.sum().item())" not in hybrid_py
    assert "verify_host_seq_lens.sum().item()" not in hybrid_py
    assert "_prefix_lens_gpu_i64_buf" in hybrid_py
    assert "_num_tok_non_padded_cache" in hybrid_py
    assert "logit_softcap_topk64_out" in hybrid_py

    # 7) P1 #9 & P2 #12: Triton Token Recycling chronological order + full seen set + 8-slot dedup
    vllm_suf = _read_repo_text(
        REPO_ROOT / "python" / "blackwell_nvfp4" / "integrations" / "vllm" / "suffix_proposer.py"
    )
    assert "pos = seq_len - up_steps + off" in vllm_suf
    assert "seen6" in vllm_suf
    assert "tl.store(adj_ptr + slot * 8 + 7, s7)" in vllm_suf

    # 8) P2 #10: suffix_hooks clears _bw_tr_cpu_last_tok on idle
    hooks_py = _read_repo_text(
        REPO_ROOT / "python" / "blackwell_nvfp4" / "integrations" / "sglang" / "suffix_hooks.py"
    )
    assert "self._bw_tr_cpu_last_tok.clear()" in hooks_py

    # 9) C++20 native build check with monotonic next_session_gen_ + session erase/re-append
    lib = _compile_suffix_cdylib(tmp_path)
    sid = lib.bwnvfp4_suffix_store_create(16, 256)
    try:
        _, p1 = _i64_ptr([101, 102, 103, 104, 105])
        lib.bwnvfp4_suffix_store_session_append_i64(sid, 42, p1, 5)
        lib.bwnvfp4_suffix_store_session_erase(sid, 42)
        _, p2 = _i64_ptr([201, 202, 203, 204, 205])
        lib.bwnvfp4_suffix_store_session_append_i64(sid, 42, p2, 5)
        lib.bwnvfp4_suffix_store_clear(sid)
        assert lib.bwnvfp4_suffix_store_active_sessions(sid) == 0
    finally:
        lib.bwnvfp4_suffix_store_destroy(sid)


def test_iter3b_zero_sync_ze_prewarm_and_block_size_contracts():
    """Verify Iteration 3B Wins #1, #2, and #3 without GPU or SGLang runtime."""
    import ast as _ast
    import types as _types
    from typing import List as _List, Optional as _Optional, Tuple as _Tuple

    hybrid_src = _read_repo_text(
        REPO_ROOT / "sglang_overlays" / "python" / "muse_hybrid_spec.py"
    )
    worker_src = _read_repo_text(
        REPO_ROOT / "sglang_overlays" / "python" / "dflash_worker_v2.py"
    )

    # ------------------------------------------------------------------
    # WIN #1: Zero-sync ZE/MZE predict_flat scatter (kills +2 at::nonzero syncs)
    # ------------------------------------------------------------------
    assert "ze_index[valid_mask]" not in hybrid_src
    assert "ze_tokens_2d[valid_mask]" not in hybrid_src
    assert "_scatter_ze_predict_flat" in hybrid_src
    assert "_ze_predict_pad_bufs" in hybrid_src
    assert "predict_pad.scatter_" in hybrid_src
    assert "end_offset=self._get_end_offset_buf(prefix_lens, K)" in hybrid_src
    assert "self._get_num_tok_non_padded(bs, block_size)" in worker_src
    assert (
        "torch.full((), bs * block_size, dtype=torch.int32, device=device)"
        not in worker_src
    )

    # Extract and execute MuseHybridSpecController._scatter_ze_predict_flat directly.
    h_tree = _ast.parse(hybrid_src)
    scatter_node = next(
        n
        for n in _ast.walk(h_tree)
        if isinstance(n, _ast.FunctionDef) and n.name == "_scatter_ze_predict_flat"
    )
    scatter_mod = _ast.Module(body=[scatter_node], type_ignores=[])
    _ast.fix_missing_locations(scatter_mod)
    scatter_ns = {
        "torch": torch,
        "Tuple": _Tuple,
        "List": _List,
        "Optional": _Optional,
    }
    exec(compile(scatter_mod, "<muse_hybrid_spec:_scatter_ze_predict_flat>", "exec"), scatter_ns)
    scatter_fn = scatter_ns["_scatter_ze_predict_flat"]

    dummy_ctrl = _types.SimpleNamespace(
        device=torch.device("cpu"),
        max_bs=2,
        tree_v=64,
        _ze_predict_slot=0,
        _ze_predict_pad_bufs=[
            torch.zeros((2 * 64 + 1,), dtype=torch.int32) for _ in range(2)
        ],
        _ze_accept_index_i32_bufs=[
            torch.empty((2 * 64,), dtype=torch.int32) for _ in range(2)
        ],
        _ze_safe_idx_buf=torch.empty((2 * 64,), dtype=torch.int64),
        _ze_src_i32_buf=torch.empty((2 * 64,), dtype=torch.int32),
    )

    prev_flat = None
    prev_ref = None
    for bs, V, depth in [(1, 64, 16), (1, 64, 24), (2, 64, 16), (4, 64, 24), (2, 16, 16)]:
        ze_index = torch.full((bs, depth), -1, dtype=torch.int64)
        ze_tokens = torch.randint(1, 50000, (bs, depth), dtype=torch.int64)
        for b in range(bs):
            k_acc = (b * 5 + depth // 2) % depth + 1
            nodes = torch.randperm(V)[:k_acc] + b * V
            ze_index[b, :k_acc] = nodes
        # Legacy boolean-mask reference
        valid_mask = ze_index >= 0
        ref_flat = torch.zeros((bs * V,), dtype=torch.int32)
        ref_flat[ze_index[valid_mask]] = ze_tokens[valid_mask].to(torch.int32)

        got_flat, got_idx_i32 = scatter_fn(dummy_ctrl, ze_tokens, ze_index, bs, V)
        assert got_flat.dtype == torch.int32
        assert got_flat.shape == (bs * V,)
        assert torch.equal(got_flat, ref_flat)
        assert got_idx_i32.dtype == torch.int32
        assert torch.equal(got_idx_i32, ze_index.to(torch.int32))
        # Verify 2-slot double-buffering did not clobber the prior step's view
        if prev_flat is not None and prev_ref is not None and bs <= 2 and V == 64:
            assert torch.equal(prev_flat, prev_ref)
        prev_flat = got_flat if (bs <= 2 and V == 64) else None
        prev_ref = ref_flat.clone() if (bs <= 2 and V == 64) else None

    # Out-of-range sentinel guard: indices >= bs*V or < 0 land safely in sink slot
    bad_idx = torch.tensor([[-1, 0, 64, 999]], dtype=torch.int64)
    bad_tok = torch.tensor([[11, 22, 33, 44]], dtype=torch.int64)
    got_bad, _ = scatter_fn(dummy_ctrl, bad_tok, bad_idx, 1, 64)
    expected_bad = torch.zeros((64,), dtype=torch.int32)
    expected_bad[0] = 22
    assert torch.equal(got_bad, expected_bad)

    # ------------------------------------------------------------------
    # WIN #2 & WIN #3: Extract helpers directly from dflash_worker_v2.py
    # ------------------------------------------------------------------
    w_tree = _ast.parse(worker_src)
    helper_nodes = [
        n
        for n in w_tree.body
        if isinstance(n, _ast.FunctionDef)
        and n.name
        in ("_resolve_dflash_block_size", "_fit_prewarm_batch_size_for_free_vram")
    ]
    assert len(helper_nodes) == 2
    helper_mod = _ast.Module(body=helper_nodes, type_ignores=[])
    _ast.fix_missing_locations(helper_mod)
    helper_ns = {"Optional": _Optional, "Tuple": _Tuple}
    exec(compile(helper_mod, "<dflash_worker_v2:helpers>", "exec"), helper_ns)
    resolve_bs_fn = helper_ns["_resolve_dflash_block_size"]
    fit_vram_fn = helper_ns["_fit_prewarm_batch_size_for_free_vram"]

    # WIN #2: Phase 4A B=24 + V=64 OOM scenario (free=711 MiB, vocab=202048)
    free_711m = 711 * 1024 * 1024
    capped_bs = fit_vram_fn(48, 24, 202048, free_711m)
    assert 1 <= capped_bs <= 8, f"Expected VRAM-safe bs<=8, got {capped_bs}"
    assert capped_bs * 24 * 202048 * 4 < int(free_711m * 0.25)
    # Plenty of VRAM (20 GiB free) preserves full bs=32
    assert fit_vram_fn(32, 24, 202048, 20 * 1024**3) == 32
    # Extreme tight VRAM (16 MiB free) floors cleanly to bs=1
    assert fit_vram_fn(32, 24, 202048, 16 * 1024**2) == 1
    # Unknown free VRAM (None) preserves full_bs
    assert fit_vram_fn(16, 16, 202048, None) == 16

    assert "cuda_graph_max_bs_decode" in worker_src
    assert "MUSE_DFLASH_PREWARM_MAX_ROWS" in worker_src
    assert "torch.cuda.mem_get_info(device)" in worker_src
    assert "next_bs = max(1, bs // 2)" in worker_src
    assert "del target_logits, candidates, sampling_info" in worker_src

    # WIN #3: MUSE_DFLASH_BLOCK_SIZE vs --speculative-num-draft-tokens reconciliation
    # muse-throughput footgun: CLI=8, env=16 -> authoritative 8 + warning (no shape crash!)
    bsize, warn = resolve_bs_fn(8, 16, "16")
    assert bsize == 8 and warn is not None and "Ignoring MUSE_DFLASH_BLOCK_SIZE=16" in warn
    # muse-turbo default: CLI=16, env=16 -> 16, no warning
    assert resolve_bs_fn(16, 16, "16") == (16, None)
    # muse-turbo B=24: CLI=24, env=24 -> 24, no warning
    assert resolve_bs_fn(24, 16, "24") == (24, None)
    # CLI=16, env=24 mismatch -> authoritative 16 + warning
    bsize2, warn2 = resolve_bs_fn(16, 16, "24")
    assert bsize2 == 16 and warn2 is not None and "24" in warn2
    # No CLI flag (None): env=24 honored (clamped to [2, 24])
    assert resolve_bs_fn(None, 16, "24") == (24, None)
    assert resolve_bs_fn(None, 16, "99") == (24, None)
    assert resolve_bs_fn(None, 16, "1") == (2, None)
    assert resolve_bs_fn(None, 16, "") == (16, None)
    assert resolve_bs_fn(None, 16, "invalid") == (16, None)

    # Phase 4C #138: serve.sh auto-defaults MEM_FRACTION=0.62 for B>=24 on 96 GB GPUs
    serve_sh = _read_repo_text(REPO_ROOT / "scripts" / "serve.sh")
    assert 'DEFAULT_MEM_FRACTION="0.78"' in serve_sh
    assert 'DEFAULT_MEM_FRACTION="0.62"' in serve_sh
    assert '[ "${_B_SIZE}" -ge 24 ]' in serve_sh
    assert 'MEM_FRACTION="${MEM_FRACTION:-${DEFAULT_MEM_FRACTION}}"' in serve_sh
    assert 'CUDA_MODULE_LOADING=${CUDA_MODULE_LOADING:-EAGER}' in serve_sh
