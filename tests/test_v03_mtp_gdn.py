"""Wave 2B v0.3 CPU verification suite for Snapshot-Free GDN Tree Verification &
Commit, SGLang `MTP_HYBRID`, vLLM `blackwell_mtp_hybrid`, Opt-In `MoE-Spec`,
Opt-In `AdaptiveSpec`, and Layer 8 `MagicDec` / MoE Self-Drafting.
"""

from __future__ import annotations

import math
import pathlib
import sys
import types
from typing import Dict, List

import pytest
import torch

from blackwell_nvfp4.integrations.sglang import hybrid_spec as sgl_hybrid
from blackwell_nvfp4.integrations.vllm import mtp_hybrid_proposer as vllm_mtp
from blackwell_nvfp4.ops.gdn_tree import (
    MagicDecSelfDraftController,
    MoESelfDraftController,
    adaptive_spec_t0_tree_accept,
    ancestor_mask_from_parent,
    extract_local_accept_path,
    gdn_tree_commit_ref,
    gdn_tree_verify_naive_snapshot_ref,
    gdn_tree_verify_ref,
    moe_spec_cap_verify_routing,
    parent_from_tree_links,
    resolve_adaptive_spec_margin,
    resolve_moe_spec_budget,
    warmup_gdn_tree,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_random_parent_tree(bs: int, V: int, gen: torch.Generator) -> torch.Tensor:
    """Generate random topologically ordered trees (`parent[b, 0] = -1`, `0 <= parent[b, i] < i`)."""
    out = torch.full((bs, V), -1, dtype=torch.int32)
    for b in range(bs):
        for i in range(1, V):
            # Mix deep chains and branching nodes so trees exercise both depth and width
            if int(torch.randint(0, 3, (1,), generator=gen).item()) == 0:
                out[b, i] = i - 1
            else:
                out[b, i] = int(torch.randint(0, i, (1,), generator=gen).item())
    return out


def _root_to_node_path(parent_row: List[int], target_node: int) -> List[int]:
    path = []
    cur = target_node
    while cur >= 0:
        path.append(cur)
        cur = parent_row[cur]
    path.reverse()
    return path


# ---------------------------------------------------------------------------
# 1. Snapshot-Free GDN Tree Verification & Commit Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("V", [1, 8, 16, 32, 64])
@pytest.mark.parametrize("l2_norm_qk", [True, False])
def test_gdn_tree_verify_and_commit_exact_parity_random_trees(V: int, l2_norm_qk: bool):
    """Prove snapshot-free WY/ancestor-masked GDN verify + commit equals naive state snapshots."""
    gen = torch.Generator().manual_seed(1000 + V * 13 + int(l2_norm_qk))
    bs = 2
    H_k = 2
    H_v = 4  # Exercise GQA (2x value heads per key head, matching Qwen3.5/3.8)
    D_k = 16
    D_v = 20
    num_slots = 5

    q = torch.randn((bs, V, H_k, D_k), generator=gen, dtype=torch.float32) * 0.5
    k = torch.randn((bs, V, H_k, D_k), generator=gen, dtype=torch.float32) * 0.5
    v = torch.randn((bs, V, H_v, D_v), generator=gen, dtype=torch.float32) * 0.5
    g = -torch.rand((bs, V, H_v), generator=gen, dtype=torch.float32) * 1.2 - 0.02
    beta = torch.rand((bs, V, H_v), generator=gen, dtype=torch.float32) * 0.85 + 0.05
    state_init = torch.randn((num_slots, H_v, D_k, D_v), generator=gen, dtype=torch.float32) * 0.3
    state_indices = torch.tensor([3, 1], dtype=torch.int64)
    parent_idx = _make_random_parent_tree(bs, V, gen)

    # 1) Oracle naive sequential per-node snapshot replay
    out_oracle, snapshots = gdn_tree_verify_naive_snapshot_ref(
        q, k, v, g, beta, state_init, parent_idx,
        l2_norm_qk=l2_norm_qk, state_indices=state_indices,
    )

    # 2) Closed-form snapshot-free ancestor-masked GDN tree verification
    out_fast, u_cache = gdn_tree_verify_ref(
        q, k, v, g, beta, state_init, parent_idx,
        l2_norm_qk=l2_norm_qk, state_indices=state_indices,
    )

    max_out_err = float((out_fast - out_oracle).abs().max().item())
    assert max_out_err < 1e-4, (
        f"GDN tree verify output mismatch at V={V}, l2={l2_norm_qk}: max_err={max_out_err:.2e}"
    )

    # 3) Accepted-path state commit (both Eq. 4 u_cache fast path AND stateless path)
    p_list = parent_idx.tolist()
    paths = [_root_to_node_path(p_list[b], V - 1) for b in range(bs)]
    max_len = max(len(p) for p in paths)
    accept_path = torch.zeros((bs, max_len), dtype=torch.int32)
    accept_lens = torch.tensor([len(p) for p in paths], dtype=torch.int32)
    for b, p in enumerate(paths):
        accept_path[b, : len(p)] = torch.tensor(p, dtype=torch.int32)

    state_u = state_init.clone()
    gdn_tree_commit_ref(
        state_u, k, v, g, beta, accept_path, accept_lens,
        u_cache=u_cache, l2_norm_qk=l2_norm_qk, state_indices=state_indices,
    )
    state_stateless = state_init.clone()
    gdn_tree_commit_ref(
        state_stateless, k, v, g, beta, accept_path, accept_lens,
        u_cache=None, l2_norm_qk=l2_norm_qk, state_indices=state_indices,
    )

    for b in range(bs):
        slot = int(state_indices[b].item())
        end_node = paths[b][-1]
        expected_s = snapshots[b, end_node]
        err_u = float((state_u[slot] - expected_s).abs().max().item())
        err_sl = float((state_stateless[slot] - expected_s).abs().max().item())
        assert err_u < 1e-4, f"GDN Eq.4 u_cache commit mismatch: {err_u:.2e}"
        assert err_sl < 1e-4, f"GDN stateless commit mismatch: {err_sl:.2e}"

    # Verify untouched slots in paged state pool remained bit-identical
    for untouched in (0, 2, 4):
        assert torch.equal(state_u[untouched], state_init[untouched])
        assert torch.equal(state_stateless[untouched], state_init[untouched])


def test_gdn_parent_and_ancestor_mask_roundtrip():
    next_token = torch.tensor([[1, 3, 5, -1, -1, -1]], dtype=torch.int64)
    next_sibling = torch.tensor([[-1, 2, -1, 4, -1, -1]], dtype=torch.int64)
    parent = parent_from_tree_links(next_token, next_sibling)
    assert parent[0].tolist() == [-1, 0, 0, 1, 1, 2]
    mask = ancestor_mask_from_parent(parent)
    assert mask[0, 4].tolist() == [True, True, False, False, True, False]
    assert mask[0, 5].tolist() == [True, False, True, False, False, True]

    global_idx = torch.tensor([[0, 2, 5, -1], [6, 7, 9, -1]], dtype=torch.int64)
    local = extract_local_accept_path(global_idx, verify_width=6)
    assert local.tolist() == [[0, 2, 5, -1], [0, 1, 3, -1]]


def test_gdn_commit_truncates_on_negative_or_oob_accept_path():
    """Verify P1 #16: invalid/negative accept_path entries stop commit instead of replaying node 0."""
    torch.manual_seed(33)
    bs, V, H_k, H_v, D_k, D_v = 1, 8, 2, 4, 8, 8
    q = torch.randn((bs, V, H_k, D_k)) * 0.4
    k = torch.randn((bs, V, H_k, D_k)) * 0.4
    v = torch.randn((bs, V, H_v, D_v)) * 0.4
    g = -torch.rand((bs, V, H_v)) * 0.6 - 0.05
    beta = torch.rand((bs, V, H_v)) * 0.6 + 0.1
    state0 = torch.randn((2, H_v, D_k, D_v)) * 0.2
    parent = torch.tensor([[-1, 0, 1, 2, 0, 4, 5, 6]], dtype=torch.int32)
    _, u_cache = gdn_tree_verify_ref(q, k, v, g, beta, state0, parent)

    # Valid path [0, 1, 2] of length 3
    s_ref = state0.clone()
    gdn_tree_commit_ref(
        s_ref, k, v, g, beta,
        torch.tensor([[0, 1, 2, 0]], dtype=torch.int32),
        torch.tensor([3], dtype=torch.int32),
        u_cache=u_cache,
    )
    # Path with -1 sentinel at slot 3 while accept_lens=4 -> must truncate to [0, 1, 2]!
    s_neg = state0.clone()
    gdn_tree_commit_ref(
        s_neg, k, v, g, beta,
        torch.tensor([[0, 1, 2, -1]], dtype=torch.int32),
        torch.tensor([4], dtype=torch.int32),
        u_cache=u_cache,
    )
    assert torch.allclose(s_neg, s_ref, atol=1e-6)

    # Stateless mode with OOB slot 99 -> must also truncate cleanly at [0, 1, 2]
    s_oob = state0.clone()
    gdn_tree_commit_ref(
        s_oob, k, v, g, beta,
        torch.tensor([[0, 1, 2, 99]], dtype=torch.int32),
        torch.tensor([4], dtype=torch.int32),
        u_cache=None,
    )
    assert torch.allclose(s_oob, s_ref, atol=1e-4)


# ---------------------------------------------------------------------------
# 2. Opt-In MoE-Spec (arXiv:2602.16052) & Layer 8 MoE Self-Drafting
# ---------------------------------------------------------------------------


def test_moe_spec_budget_cap_and_renormalization():
    torch.manual_seed(17)
    num_tokens = 32
    num_experts = 64
    top_k = 6
    router_logits = torch.randn((num_tokens, num_experts), dtype=torch.float32) * 1.5

    # Default budget=0 (OFF): all experts eligible, exact top-k renormalization
    w0, ids0, mask0 = moe_spec_cap_verify_routing(router_logits, top_k, expert_budget=0)
    assert int(mask0.sum().item()) == num_experts
    assert w0.shape == (num_tokens, top_k)
    assert ids0.shape == (num_tokens, top_k)
    assert torch.allclose(w0.sum(dim=-1), torch.ones(num_tokens), atol=1e-5)

    # Active budget=12: strictly <= 12 unique experts across the entire verify tree!
    w12, ids12, mask12 = moe_spec_cap_verify_routing(router_logits, top_k, expert_budget=12)
    assert int(mask12.sum().item()) == 12
    unique_used = set(ids12.reshape(-1).tolist())
    active_set = set(torch.nonzero(mask12, as_tuple=False).reshape(-1).tolist())
    assert unique_used.issubset(active_set)
    assert len(unique_used) <= 12
    # Weights are strictly non-negative, descending per token, and sum to 1.0
    assert bool((w12 >= 0.0).all().item())
    assert bool((w12[:, :-1] >= w12[:, 1:] - 1e-6).all().item())
    assert torch.allclose(w12.sum(dim=-1), torch.ones(num_tokens), atol=1e-5)

    # Budget smaller than top_k clamps safely to B = top_k
    w_small, ids_small, mask_small = moe_spec_cap_verify_routing(
        router_logits, top_k, expert_budget=2
    )
    assert int(mask_small.sum().item()) == top_k
    assert torch.allclose(w_small.sum(dim=-1), torch.ones(num_tokens), atol=1e-5)


def test_moe_self_draft_controller_routing_and_adaptive_bypass():
    ctrl = MoESelfDraftController(target_topk=8, draft_topk=1, max_gamma=6)
    logits = torch.tensor([[0.1, 3.2, -0.5, 1.4, 2.0, -1.0, 0.2, 0.9]], dtype=torch.float32)
    w, ids = ctrl.route_draft(logits)
    assert ids.tolist() == [[1]]
    assert abs(float(w[0, 0].item()) - 1.0) < 1e-6
    assert ctrl.recommend_gamma() >= 2

    # High acceptance keeps self-drafting active
    for _ in range(10):
        ctrl.observe_acceptance(accepted_tokens=4, drafted_tokens=4)
    assert ctrl.recommend_gamma() >= 2

    # Persistent misses trigger zero-regression automatic bypass
    for _ in range(25):
        ctrl.observe_acceptance(accepted_tokens=1, drafted_tokens=4)
    assert ctrl.recommend_gamma() == 0


# ---------------------------------------------------------------------------
# 3. Opt-In AdaptiveSpec T=0 Margin Acceptance
# ---------------------------------------------------------------------------


def test_adaptive_spec_t0_margin_and_eos_stop():
    V = 5
    vocab = 8
    eos_id = 7
    # Tree: 0 -> 1 -> 2 -> 3, and 0 -> 4(eos)
    draft_tokens = torch.tensor([[0, 2, 3, 4, eos_id]], dtype=torch.int64)
    next_token = torch.tensor([[1, 2, 3, -1, -1]], dtype=torch.int64)
    next_sibling = torch.tensor([[-1, 4, -1, -1, -1]], dtype=torch.int64)

    logits = torch.full((1, V, vocab), -10.0, dtype=torch.float32)
    # At node 0: top1 is token 5 (logit 3.0), drafted child 1 (token 2) has logit 2.9 -> p(2)/p(5) = exp(-0.1) = 0.905
    logits[0, 0, 5] = 3.0
    logits[0, 0, 2] = 2.9
    # At node 1: top1 is token 3 (exact match to child 2!)
    logits[0, 1, 3] = 4.0
    # At node 2: top1 is token 6 (logit 3.0), drafted child 3 (token 4) has logit 2.5 -> p(4)/p(6) = exp(-0.5) = 0.606 (< 0.85)
    logits[0, 2, 6] = 3.0
    logits[0, 2, 4] = 2.5

    # Exact greedy (gamma_margin=0.0): rejects token 2 at root -> length 1, emits top1=5
    t0, i0, l0, b0 = adaptive_spec_t0_tree_accept(
        logits=logits,
        draft_tokens=draft_tokens,
        next_token=next_token,
        next_sibling=next_sibling,
        gamma_margin=0.0,
        eos_token_id=eos_id,
    )
    assert int(l0[0].item()) == 1
    assert int(t0[0, 0].item()) == 5
    assert int(b0[0].item()) == 5

    # Opt-in AdaptiveSpec (gamma_margin=0.85): accepts node 1 (0.905 >= 0.85) and node 2 (1.0 >= 0.85),
    # rejects node 3 (0.606 < 0.85) and emits bonus=6 at node 2 -> [2, 3, 6] (len=3)!
    tm, im, lm, bm = adaptive_spec_t0_tree_accept(
        logits=logits,
        draft_tokens=draft_tokens,
        next_token=next_token,
        next_sibling=next_sibling,
        gamma_margin=0.85,
        eos_token_id=eos_id,
    )
    assert int(lm[0].item()) == 3
    assert tm[0, :3].tolist() == [2, 3, 6]
    assert im[0, :3].tolist() == [0, 1, 2]
    assert int(bm[0].item()) == 6

    # EOS termination test: if child 4 (eos_id) is admissible and child 1 is rejected, stops at EOS
    logits_eos = torch.full((1, V, vocab), -10.0, dtype=torch.float32)
    logits_eos[0, 0, 5] = 3.0
    logits_eos[0, 0, eos_id] = 2.95  # ratio 0.95 >= 0.85
    te, ie, le, be = adaptive_spec_t0_tree_accept(
        logits=logits_eos,
        draft_tokens=draft_tokens,
        next_token=next_token,
        next_sibling=next_sibling,
        gamma_margin=0.85,
        eos_token_id=eos_id,
    )
    assert int(le[0].item()) == 1
    assert int(te[0, 0].item()) == eos_id
    assert int(be[0].item()) == eos_id


# ---------------------------------------------------------------------------
# 4. Layer 8 MagicDec / TriForce-Self Sparse-KV Self-Drafting
# ---------------------------------------------------------------------------


def test_magicdec_sparse_kv_page_selection_and_speedup_gating():
    ctrl = MagicDecSelfDraftController(
        page_size=16,
        min_ctx_len=32768,
        num_sink_tokens=128,
        num_recent_tokens=2048,
        sparse_kv_budget=4096,
        max_gamma=8,
    )
    # Short context bypass (zero regression!)
    assert not ctrl.is_eligible(8192)
    assert ctrl.plan_draft_step(8192) == (0, 1.0)

    # 128K context enables sparse-KV self-drafting
    seq_len = 131072
    assert ctrl.is_eligible(seq_len)
    gamma, speedup = ctrl.plan_draft_step(seq_len)
    assert 2 <= gamma <= 8
    assert speedup > 1.2

    total_pages = seq_len // 16  # 8192 pages
    page_scores = torch.zeros((total_pages,), dtype=torch.float32)
    # Inject 3 heavy-hitter middle pages
    heavy = [500, 2000, 5500]
    for h in heavy:
        page_scores[h] = 100.0
    selected = ctrl.select_draft_pages(seq_len, page_scores=page_scores)
    sel_list = selected.tolist()
    assert sel_list == sorted(set(sel_list)), "Selected pages must be strictly sorted & unique"
    assert len(sel_list) <= 4096 // 16
    # All 8 sink pages [0..7] preserved
    for p in range(8):
        assert p in sel_list
    # All 128 recent pages preserved
    for p in range(total_pages - 128, total_pages):
        assert p in sel_list
    # Heavy-hitter middle pages captured
    for h in heavy:
        assert h in sel_list


# ---------------------------------------------------------------------------
# 5. SGLang MTP_HYBRID Registration & End-to-End Controller
# ---------------------------------------------------------------------------


def test_sglang_mtp_hybrid_registration_and_controller(monkeypatch: pytest.MonkeyPatch):
    # Test registration against lightweight mock SGLang registry (no SGLang dependency required)
    registered: Dict[str, Dict] = {}

    class _MockCustomSpecAlgo:
        pass

    class _MockSpecAlgo:
        @classmethod
        def register(cls, name, *, supports_overlap=False, spec_class=None):
            def _dec(factory):
                registered[name] = {
                    "supports_overlap": supports_overlap,
                    "spec_class": spec_class,
                    "factory": factory,
                }
                return factory

            return _dec

    class _MockEagleWorkerV2:
        def __init__(self, *args, **kwargs):
            self.device = "cpu"

    mock_mods = {
        "sglang": types.ModuleType("sglang"),
        "sglang.srt": types.ModuleType("sglang.srt"),
        "sglang.srt.speculative": types.ModuleType("sglang.srt.speculative"),
        "sglang.srt.speculative.spec_info": types.ModuleType("sglang.srt.speculative.spec_info"),
        "sglang.srt.speculative.spec_registry": types.ModuleType("sglang.srt.speculative.spec_registry"),
        "sglang.srt.speculative.eagle_worker_v2": types.ModuleType("sglang.srt.speculative.eagle_worker_v2"),
    }
    mock_mods["sglang.srt.speculative.spec_info"].SpeculativeAlgorithm = _MockSpecAlgo
    mock_mods["sglang.srt.speculative.spec_registry"].CustomSpecAlgo = _MockCustomSpecAlgo
    mock_mods["sglang.srt.speculative.eagle_worker_v2"].EAGLEWorkerV2 = _MockEagleWorkerV2

    saved = {k: sys.modules.get(k) for k in mock_mods}
    monkeypatch.setattr(sgl_hybrid, "_SPEC_REGISTERED", False)
    monkeypatch.setattr(sgl_hybrid, "_MTP_REGISTERED", False)
    try:
        sys.modules.update(mock_mods)
        sgl_hybrid.register_hybrid_spec_algorithm()
        assert "MUSE_HYBRID" in registered
        assert "MTP_HYBRID" in registered
        mtp_entry = registered["MTP_HYBRID"]
        assert mtp_entry["supports_overlap"] is True
        spec_inst = mtp_entry["spec_class"]()
        assert spec_inst.is_mtp() is True
        assert spec_inst.supports_gdn_tree_verify() is True

        fake_args = types.SimpleNamespace(max_running_requests=4, speculative_num_draft_tokens=8)
        worker_cls = mtp_entry["factory"](fake_args)
        worker = worker_cls()
        assert hasattr(worker, "mtp_hybrid_controller")
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v

    # End-to-end MtpHybridSpecController test: suffix + Priority-0 grammar + ZE MTP tree + GDN verify/commit
    ctrl = sgl_hybrid.MtpHybridSpecController(
        max_bs=2, verify_width=16, device="cpu", use_native_suffix=False
    )
    ctrl.suffix_matcher.seed("r0", [10, 11, 12, 13, 14, 15, 16, 17, 10, 11, 12, 13])
    anchor = torch.tensor([13], dtype=torch.int64)
    plen = torch.tensor([12], dtype=torch.int64)
    mtp_ids = torch.tensor([[[14, 2, 3, 4], [15, 5, 6, 7], [16, 8, 9, 1]]], dtype=torch.int64)
    mtp_lp = torch.log_softmax(torch.tensor([[[3.0, 1.0, 0.5, 0.1], [3.0, 1.0, 0.5, 0.1], [3.0, 1.0, 0.5, 0.1]]]), dim=-1)

    tree = ctrl.build_joint_mtp_tree(
        rids=["r0"],
        anchor_ids=anchor,
        prefix_lens=plen,
        mtp_topk_ids=mtp_ids,
        mtp_topk_logprobs=mtp_lp,
        temperatures=[0.8],
        seeds=[42],
    )
    assert tree["draft_tokens"].shape == (1, 16)
    assert tree["draft_tokens"][0, 1:5].tolist() == [14, 15, 16, 17]

    # Run GDN layer verify + ZE accept + GDN layer commit
    V = 16
    H_k, H_v, D_k, D_v = 2, 4, 8, 8
    q = torch.randn((1, V, H_k, D_k))
    k = torch.randn((1, V, H_k, D_k))
    v = torch.randn((1, V, H_v, D_v))
    g = -torch.rand((1, V, H_v)) * 0.5
    beta = torch.rand((1, V, H_v)) * 0.5 + 0.1
    state = torch.randn((1, H_v, D_k, D_v))
    out_gdn, u_cache = ctrl.verify_gdn_layer(
        q=q, k=k, v=v, g=g, beta=beta, state=state, parent_idx=tree["parent_idx"]
    )
    assert out_gdn.shape == (1, V, H_v, D_v)
    assert u_cache is not None and u_cache.shape == (1, V, H_v, D_v)

    logits = torch.full((1, V, 32), -5.0)
    logits[0, 0, 14] = 6.0
    logits[0, 1, 15] = 6.0
    logits[0, 2, 16] = 6.0
    logits[0, 3, 17] = 6.0
    logits[0, 4, 25] = 6.0
    out_tok, out_idx, out_len, out_bon = ctrl.verify_and_accept(
        logits=logits, rids=["r0"], temperatures=[0.8], seeds=[42]
    )
    assert int(out_len[0].item()) >= 4
    oracle_out, oracle_snaps = gdn_tree_verify_naive_snapshot_ref(
        q, k, v, g, beta, state, tree["parent_idx"]
    )
    assert float((out_gdn - oracle_out).abs().max().item()) < 1e-4

    state_before = state.clone()
    ctrl.commit_gdn_layer(
        state=state,
        k=k,
        v=v,
        g=g,
        beta=beta,
        accept_index=out_idx,
        accept_lens=out_len,
        u_cache=u_cache,
    )
    last_local_node = int(extract_local_accept_path(out_idx, V)[0, int(out_len[0].item()) - 1].item())
    assert not torch.equal(state, state_before)
    assert float((state[0] - oracle_snaps[0, last_local_node]).abs().max().item()) < 1e-4


# ---------------------------------------------------------------------------
# 6. vLLM V1 blackwell_mtp_hybrid Registration & MtpHybridProposerCore
# ---------------------------------------------------------------------------


def test_vllm_mtp_hybrid_registration_and_proposer_core(monkeypatch: pytest.MonkeyPatch):
    reg_map: Dict[str, object] = {}

    class _MockEagleCfg:
        @classmethod
        def configure(cls, spec):
            pass

    class _MockEagleSpec:
        def __init__(self, vllm_config, device, req_states):
            self.vllm_config = vllm_config
            self.device = device
            self.num_speculative_tokens = 8

    mock_mods = {
        "vllm": types.ModuleType("vllm"),
        "vllm.v1": types.ModuleType("vllm.v1"),
        "vllm.v1.worker": types.ModuleType("vllm.v1.worker"),
        "vllm.v1.worker.gpu": types.ModuleType("vllm.v1.worker.gpu"),
        "vllm.v1.worker.gpu.spec_decode": types.ModuleType("vllm.v1.worker.gpu.spec_decode"),
        "vllm.v1.worker.gpu.spec_decode.speculator_config": types.ModuleType(
            "vllm.v1.worker.gpu.spec_decode.speculator_config"
        ),
        "vllm.v1.worker.gpu.spec_decode.eagle": types.ModuleType(
            "vllm.v1.worker.gpu.spec_decode.eagle"
        ),
        "vllm.v1.worker.gpu.spec_decode.eagle.config": types.ModuleType(
            "vllm.v1.worker.gpu.spec_decode.eagle.config"
        ),
        "vllm.v1.worker.gpu.spec_decode.eagle.speculator": types.ModuleType(
            "vllm.v1.worker.gpu.spec_decode.eagle.speculator"
        ),
    }
    mock_mods["vllm.v1.worker.gpu.spec_decode.speculator_config"].register_speculative_method = (
        lambda name, cls: reg_map.__setitem__(name, cls)
    )
    mock_mods["vllm.v1.worker.gpu.spec_decode.speculator_config"].registered_speculative_methods = (
        lambda: reg_map
    )
    mock_mods["vllm.v1.worker.gpu.spec_decode.eagle.config"].EagleSpeculatorConfig = _MockEagleCfg
    mock_mods["vllm.v1.worker.gpu.spec_decode.eagle.speculator"].EagleSpeculator = _MockEagleSpec

    saved = {k: sys.modules.get(k) for k in mock_mods}
    monkeypatch.setattr(vllm_mtp, "_REGISTERED", False)
    monkeypatch.setattr(vllm_mtp, "_LAZY_CLASSES", None)
    try:
        sys.modules.update(mock_mods)
        assert vllm_mtp.register_vllm_mtp_hybrid_proposer() is True
        assert "blackwell_mtp_hybrid" in reg_map
        cfg_cls = reg_map["blackwell_mtp_hybrid"]
        assert getattr(cfg_cls, "base_method") == "mtp"
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v

    # Test MtpHybridProposerCore: MTP tree + Token Recycling fallback + MoE-Spec
    core = vllm_mtp.MtpHybridProposerCore(
        max_num_reqs=4, verify_width=16, device="cpu", use_native_suffix=False
    )
    core.seed_request(0, [1, 2, 3, 4, 5, 6, 7, 1, 2, 3])
    core.observe_accepted(
        [0],
        [[4]],
        prev_tokens=torch.tensor([4, 5, 6], dtype=torch.int64),
        target_topk_ids=torch.tensor(
            [[5, 9, -1, -1, -1, -1, -1, -1], [6, 10, -1, -1, -1, -1, -1, -1], [7, 11, -1, -1, -1, -1, -1, -1]],
            dtype=torch.int64,
        ),
    )

    # Fallback path without MTP logits uses Suffix + < 2 MB Token Recycling
    tree_tr = core.propose_joint_tree(
        rids=[0],
        anchor_ids=torch.tensor([4], dtype=torch.int64),
        prefix_lens=torch.tensor([11], dtype=torch.int64),
    )
    assert int(tree_tr["valid_nodes"][0].item()) >= 4
    assert tree_tr["draft_tokens"][0, 1:4].tolist() == [5, 6, 7]

    # MoE-Spec opt-in budget helper on core
    rlog = torch.randn((16, 32))
    w, ids, m = core.apply_moe_spec_budget(rlog, top_k=4, budget_override=8)
    assert int(m.sum().item()) == 8
    assert torch.allclose(w.sum(dim=-1), torch.ones(16), atol=1e-5)


# ---------------------------------------------------------------------------
# 7. Env Resolvers, CUDA Header/Binding Contracts & Zero Em-Dash Hygiene
# ---------------------------------------------------------------------------


def test_env_resolvers_and_cuda_contracts(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("BLACKWELL_NVFP4_ADAPTIVE_SPEC_MARGIN", raising=False)
    monkeypatch.delenv("BLACKWELL_NVFP4_MOE_SPEC_BUDGET", raising=False)
    assert resolve_adaptive_spec_margin() == 0.0
    assert resolve_moe_spec_budget() == 0

    monkeypatch.setenv("BLACKWELL_NVFP4_ADAPTIVE_SPEC_MARGIN", "0.85")
    monkeypatch.setenv("BLACKWELL_NVFP4_MOE_SPEC_BUDGET", "12")
    assert abs(resolve_adaptive_spec_margin() - 0.85) < 1e-6
    assert resolve_moe_spec_budget() == 12

    if (REPO_ROOT / "csrc").is_dir():
        cuh = (REPO_ROOT / "csrc" / "kernels" / "sm120_gdn_tree_verify.cuh").read_text(encoding="utf-8")
        for sym in (
            "PDLWaitPrimary",
            "PDLTriggerSecondary",
            "sm120_gdn_tree_verify_kernel",
            "sm120_gdn_tree_commit_kernel",
            "launch_gdn_tree_verify",
            "launch_gdn_tree_commit",
            "gdn_tree_verify_smem_bytes",
        ):
            assert sym in cuh, f"Missing {sym} in sm120_gdn_tree_verify.cuh"

        cu = (REPO_ROOT / "csrc" / "bindings" / "mtp_gdn_ops.cu").read_text(encoding="utf-8")
        assert "TORCH_LIBRARY_FRAGMENT(blackwell_nvfp4, m)" in cu
        for op in ("init_gdn_tree_carveouts", "gdn_tree_verify", "gdn_tree_commit"):
            assert op in cu, f"Missing {op} in mtp_gdn_ops.cu"


def test_no_em_dashes_in_wave2b_owned_files():
    if not (REPO_ROOT / "csrc").is_dir():
        pytest.skip("repo csrc/ source tree unavailable in clean-wheel test")
    owned = [
        "csrc/kernels/sm120_gdn_tree_verify.cuh",
        "csrc/bindings/mtp_gdn_ops.cu",
        "python/blackwell_nvfp4/ops/gdn_tree.py",
        "python/blackwell_nvfp4/integrations/sglang/hybrid_spec.py",
        "python/blackwell_nvfp4/integrations/vllm/mtp_hybrid_proposer.py",
        "tests/test_v03_mtp_gdn.py",
    ]
    for rel in owned:
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "\u2014" not in text, f"Em dash found in {rel}"


def test_fixpass1_gdn_zero_spill_mtp_ze_score_and_bs2_padding():
    """Verify P0 #6/#7/#9 and P1 #10/#16 fixes in GDN + MTP hybrid stack."""
    # P0 #6 & P1 #10: zero local-memory spill arrays & D_k=256 carveout + num_slots guard
    if (REPO_ROOT / "csrc").is_dir():
        cuh = (REPO_ROOT / "csrc" / "kernels" / "sm120_gdn_tree_verify.cuh").read_text(encoding="utf-8")
        assert "float u_col[64]" not in cuh
        assert "float path_gamma[64]" not in cuh
        assert "float u_path[64]" not in cuh
        assert "s_u_tile" in cuh
        assert "num_slots" in cuh

        cu = (REPO_ROOT / "csrc" / "bindings" / "mtp_gdn_ops.cu").read_text(encoding="utf-8")
        assert "kGdnMaxDk" in cu
        assert "check_gdn_same_cuda_device" in cu

    # P0 #9: build_mtp_candidate_tree normalized ZE log-softmax scoring produces valid branching tree
    anchor = torch.tensor([1, 2], dtype=torch.int64)
    plen = torch.tensor([20, 30], dtype=torch.int64)
    mtp_ids = torch.arange(10, 18, dtype=torch.int64).view(1, 1, 8).expand(2, 4, 8).clone()
    mtp_lp = torch.log_softmax(
        torch.tensor([3.0, 2.5, 2.0, 1.5, 1.0, 0.5, 0.0, -0.5]).view(1, 1, 8).expand(2, 4, 8),
        dim=-1,
    )
    dt, pos, _, nt, ns, par, lm = sgl_hybrid.build_mtp_candidate_tree(
        anchor_ids=anchor,
        prefix_lens=plen,
        mtp_topk_ids=mtp_ids,
        mtp_topk_logprobs=mtp_lp,
        V=16,
        seeds=[101, 202],
        temperatures=[0.8, 0.8],
        ze_beta=0.25,
    )
    assert dt.shape == (2, 16)
    # Depth-1 must have multiple siblings explored (not collapsed to one runaway positive-score chain)
    depth1_row0 = int((pos[0] == 21).sum().item())
    assert depth1_row0 >= 2, f"Normalized ZE tree should explore multiple depth-1 siblings, got {depth1_row0}"

    # P0 #7: MtpHybridProposerCore.propose_joint_tree passes [bs, V - 1] padded suffix/ff buffers on bs=2
    core = vllm_mtp.MtpHybridProposerCore(
        max_num_reqs=4, verify_width=16, device="cpu", use_native_suffix=False
    )
    core.seed_request(0, [10, 11, 12, 13, 14, 15, 10, 11, 12])
    core.seed_request(1, [20, 21, 22, 23, 24, 25, 20, 21, 22])
    captured_shapes: List[tuple] = []
    orig_draft_tree = core.token_recycling.draft_tree

    def _spy_draft_tree(*args, **kwargs):
        if kwargs.get("suffix_tokens") is not None:
            captured_shapes.append(("suffix", tuple(kwargs["suffix_tokens"].shape)))
        return orig_draft_tree(*args, **kwargs)

    core.token_recycling.draft_tree = _spy_draft_tree  # type: ignore[method-assign]
    out = core.propose_joint_tree(
        rids=[0, 1],
        anchor_ids=torch.tensor([12, 22], dtype=torch.int64),
        prefix_lens=torch.tensor([9, 9], dtype=torch.int64),
    )
    assert captured_shapes == [("suffix", (2, 15))], (
        f"Expected suffix_tokens padded to (bs=2, V-1=15), got {captured_shapes}"
    )
    assert out["draft_tokens"][0, 1:4].tolist() == [13, 14, 15]
    assert out["draft_tokens"][1, 1:4].tolist() == [23, 24, 25]


def test_fixpass2_gdn_carveouts_reset_state_and_oob_ctok_guards():
    """Verify Fix Pass #2 (#59) P0 #2, P1 #4, and P2 #11."""
    # P0 #2: MtpHybridProposerCore.reset_state() succeeds without AttributeError
    core = vllm_mtp.MtpHybridProposerCore(
        max_num_reqs=4, verify_width=16, device="cpu", use_native_suffix=False
    )
    core.seed_request("req-a", [10, 11, 12, 13, 14, 15, 10, 11, 12])
    core.observe_accepted(["req-a"], [[10, 11, 12]])
    core.reset_state()
    assert core.suffix_matcher.get_req_key("req-a") is None

    # P1 #4: per-device GDN carveout tracking + checked cudaFuncSetAttribute + warmup_gdn_tree
    cuh_path = REPO_ROOT / "csrc" / "kernels" / "sm120_gdn_tree_verify.cuh"
    cu_path = REPO_ROOT / "csrc" / "bindings" / "mtp_gdn_ops.cu"
    if cuh_path.exists() and cu_path.exists():
        cuh = cuh_path.read_text(encoding="utf-8")
        assert "kGdnMaxDevices" in cuh
        assert "configured_bytes[dev]" in cuh
        assert "cudaError_t ensure_gdn_dynamic_smem" in cuh
        cu = cu_path.read_text(encoding="utf-8")
        assert "C10_CUDA_CHECK((ensure_gdn_dynamic_smem" in cu
    assert warmup_gdn_tree("cpu") is False

    # P2 #11: adaptive_spec_t0_tree_accept guards OOB drafted tokens cleanly (no IndexError)
    logits = torch.zeros((1, 4, 8), dtype=torch.float32)
    logits[0, :, 2] = 5.0
    dt = torch.tensor([[1, 999, -5, 2]], dtype=torch.int64)
    nt = torch.tensor([[1, -1, -1, -1]], dtype=torch.int64)
    ns = torch.tensor([[-1, 2, 3, -1]], dtype=torch.int64)
    out_tok, _, out_len, _ = adaptive_spec_t0_tree_accept(
        logits=logits,
        draft_tokens=dt,
        next_token=nt,
        next_sibling=ns,
        gamma_margin=0.5,
    )
    assert int(out_len[0].item()) == 2
    assert int(out_tok[0, 0].item()) == 2


def test_phase4d_vllm_auto_registration_and_sglang_suffix_hooks(monkeypatch: pytest.MonkeyPatch):
    """Verify Phase 4D vLLM auto-registration (MTP hybrid + MLP fusion + cuBLASLt prewarm)
    and SGLang multi-model AgSpec 3-tier suffix / boot-safety contracts."""
    import blackwell_nvfp4
    from blackwell_nvfp4.integrations import vllm as vllm_plugin
    from blackwell_nvfp4.integrations.sglang import suffix_hooks as sgl_suf
    from blackwell_nvfp4.integrations.vllm import linear_kernel as vllm_lk
    from blackwell_nvfp4.ops.suffix import SuffixMatcher

    # 1) vLLM register_vllm_mlp_fusion_pass attaches VllmInductorPass-compatible wrapper idempotently
    fake_pm_mod = types.ModuleType("vllm.compilation.pass_manager")

    class _FakePostGradPassManager:
        def __init__(self):
            self.passes = []

        def configure(self, config):
            self.configured_with = config
            return self

    fake_pm_mod.PostGradPassManager = _FakePostGradPassManager
    fake_comp_pkg = types.ModuleType("vllm.compilation")
    fake_comp_pkg.pass_manager = fake_pm_mod
    fake_vllm_pkg = types.ModuleType("vllm")
    fake_vllm_pkg.compilation = fake_comp_pkg

    monkeypatch.setitem(sys.modules, "vllm", fake_vllm_pkg)
    monkeypatch.setitem(sys.modules, "vllm.compilation", fake_comp_pkg)
    monkeypatch.setitem(sys.modules, "vllm.compilation.pass_manager", fake_pm_mod)
    monkeypatch.setattr(vllm_plugin, "_MLP_FUSION_REGISTERED", False)
    monkeypatch.setenv("BLACKWELL_NVFP4_VLLM_MLP_FUSION", "1")
    monkeypatch.setenv("BLACKWELL_NVFP4_MLP", "1")

    assert vllm_plugin.register_vllm_mlp_fusion_pass() is True
    pm = _FakePostGradPassManager()
    pm.configure({"model": "qwen3-32b"})
    assert len(pm.passes) == 1
    p0 = pm.passes[0]
    assert p0.uuid() == "blackwell_nvfp4.mlp_fusion_pass.v0_3"
    assert p0.is_applicable_for_range((1, 128)) is True
    # Re-configuring must not append a duplicate pass
    pm.configure({"model": "qwen3-32b"})
    assert len(pm.passes) == 1

    # 2) vLLM register() invokes both register_vllm_mlp_fusion_pass and register_vllm_mtp_hybrid_proposer
    calls: List[str] = []
    monkeypatch.setattr(vllm_plugin, "_REGISTERED", False)
    monkeypatch.setattr(blackwell_nvfp4, "has_cuda_kernels", lambda: True)
    monkeypatch.setattr(vllm_plugin, "_mark_frontend_neutral", lambda: calls.append("neutral"))
    monkeypatch.setattr(
        vllm_plugin,
        "register_vllm_mlp_fusion_pass",
        lambda: (calls.append("mlp_fusion") or True),
    )

    from blackwell_nvfp4.integrations.vllm import (
        quant_config as vllm_qc,
        suffix_proposer as vllm_sp,
    )

    monkeypatch.setattr(vllm_qc, "register_blackwell_quant_config", lambda: calls.append("quant"))
    monkeypatch.setattr(vllm_lk, "register_sm120_linear_kernels", lambda: calls.append("linear"))
    monkeypatch.setattr(vllm_sp, "register_vllm_suffix_proposer", lambda: calls.append("suffix"))
    monkeypatch.setattr(
        vllm_mtp,
        "register_vllm_mtp_hybrid_proposer",
        lambda: (calls.append("mtp_hybrid") or True),
    )
    vllm_plugin.register()
    assert calls == ["neutral", "quant", "linear", "mlp_fusion", "suffix", "mtp_hybrid"]

    # 3) _prewarm_vllm_cublaslt_shapes deduplicates across 52 identical layers
    monkeypatch.setattr(vllm_lk, "_PREWARMED_VLLM_CUBLASLT_SHAPES", set())
    seen_batches: List[list] = []

    class _FakeClt:
        @staticmethod
        def cublaslt_nvfp4_prewarm_shapes(dev, shapes):
            seen_batches.append(list(shapes))
            return len(shapes)

    dev0 = torch.device("cpu")
    assert vllm_lk._prewarm_vllm_cublaslt_shapes(dev0, 6656, 6656, _FakeClt) == 3
    for _ in range(51):
        assert vllm_lk._prewarm_vllm_cublaslt_shapes(dev0, 6656, 6656, _FakeClt) == 0
    assert len(seen_batches) == 1
    assert seen_batches[0] == [(512, 6656, 6656), (4096, 6656, 6656), (8192, 6656, 6656)]

    # 4) SGLang suffix_hooks: AgSpec 3-tier session/workspace binding & persistence on evict()
    sm = SuffixMatcher(max_requests=16, max_prompt_tokens=256, use_native=False)
    sm.seed_workspace(77, [500, 501, 502, 503, 504, 505])
    tracker = sgl_suf._SglangSuffixLifecycleTracker(sm, max_reqs=16)

    req_t1 = types.SimpleNamespace(
        rid="turn-1",
        origin_input_ids_unpadded=[1, 2, 3, 500, 501, 502],
        output_ids=[],
        session_id="sess-alpha",
        workspace_id=77,
    )
    assert tracker.seed_request(req_t1, is_extend=True) is True
    # Workspace arena hit immediately on Turn 1 (prefill tail ends with [500, 501, 502])
    _, ml_ws, cont_ws, _, _ = sm.match("turn-1", anchor_id=502, max_draft=4, min_match=3)
    assert ml_ws == 3 and cont_ws[:3] == [503, 504, 505]
    req_t1.output_ids.extend([900, 901, 902, 903, 904])
    tracker.record_output_ref("turn-1", req_t1.output_ids)
    # Evicting Turn 1 persists output_ids into session arena "sess-alpha"
    tracker.evict("turn-1")

    req_t2 = types.SimpleNamespace(
        rid="turn-2",
        origin_input_ids_unpadded=[10, 900, 901, 902],
        output_ids=[],
        session_id="sess-alpha",
        workspace_id=77,
    )
    assert tracker.seed_request(req_t2, is_extend=True) is True
    _, ml_sess, cont_sess, _, _ = sm.match("turn-2", anchor_id=902, max_draft=4, min_match=3)
    assert ml_sess == 3 and cont_sess[:2] == [903, 904]

    # 5) register_suffix_hooks fails open with zero crash when SGLang is absent
    monkeypatch.setenv("BLACKWELL_NVFP4_SGLANG_SUFFIX", "1")
    monkeypatch.setattr(sgl_suf, "_PATCHED", False)
    monkeypatch.setitem(sys.modules, "sglang.srt.speculative.ngram_worker", None)
    spec_pkg = sys.modules.get("sglang.srt.speculative")
    if spec_pkg is not None and hasattr(spec_pkg, "ngram_worker"):
        monkeypatch.delattr(spec_pkg, "ngram_worker")
    sgl_suf.register_suffix_hooks()
    assert sgl_suf._PATCHED is False

    # 6) Static safety checks on suffix_hooks.py (seq_lens_cpu None guard, clamp, topk64)
    suf_src = pathlib.Path(sgl_suf.__file__).read_text(encoding="utf-8")
    assert "if seq_lens_cpu is None:" in suf_src
    assert "None if prefix_lens_cpu is None else (prefix_lens_cpu + 1)" in suf_src
    assert "predict[accept_index.clamp(min=0)].flatten()" in suf_src
    assert "logit_softcap_topk64_out" in suf_src
