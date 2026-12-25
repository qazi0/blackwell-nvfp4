"""SGLang `SpeculativeAlgorithm.register` plugin for `MUSE_HYBRID` and `MTP_HYBRID`.

Registers:
  1. `--speculative-algorithm MUSE_HYBRID`: DFlash-2 + Stage-0 C++20 AgSpec Suffix +
     V=64 ZE/MZE GPU tree (`DFlashWorkerV2`).
  2. `--speculative-algorithm MTP_HYBRID`: General-model Multi-Token Prediction
     (`Qwen3.8-27B`, `Qwen3.6-27B`, `Qwen3.5`, `MoE`) combining:
       - Stage-0 C++20 `AgSpec` 3-Tier Shadow Suffix + online EMA proportional graft cap
       - Stage-1 `DICE`/`ZE` Gumbel MTP verification tree (`V <= 64`) + Priority-0
         canonical BPE forced grammar tokens (`ForcedTokenExtractor`)
       - Snapshot-free ancestor-masked GDN tree verification & commit (`gdn_tree_verify`
         + `gdn_tree_commit`, eliminating 1.5-12.3 GiB recurrent state snapshots!)
       - Exact lossless `ZE` (`T > 0`) / greedy (`T = 0`), plus opt-in `MZE`
         (`BLACKWELL_TURBO_SPEC_MODE=mze`), opt-in `AdaptiveSpec` T=0 margin
         (`BLACKWELL_TURBO_ADAPTIVE_SPEC_MARGIN`), opt-in `MoE-Spec` verify expert
         budget cap (`BLACKWELL_TURBO_MOE_SPEC_BUDGET`), and Layer 8 `MagicDec` /
         MoE Top-1/Top-2 self-drafting controllers.
"""

from __future__ import annotations

import logging
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from blackwell_turbo.ops.gdn_tree import (
    MagicDecSelfDraftController,
    MoESelfDraftController,
    adaptive_spec_t0_tree_accept,
    extract_local_accept_path,
    gdn_tree_commit,
    gdn_tree_verify,
    moe_spec_cap_verify_routing,
    parent_from_tree_links,
    resolve_adaptive_spec_margin,
    resolve_moe_spec_budget,
    warmup_gdn_tree,
)
from blackwell_turbo.ops.suffix import (
    SuffixMatcher,
    compute_proportional_graft_cap,
)
from blackwell_turbo.ops.suffix_shadow import ForcedTokenExtractor
from blackwell_turbo.ops.tree import (
    ACCEPT_MODE_MZE,
    ACCEPT_MODE_ZE,
    TREE_SCORE_DICE,
    TREE_SCORE_STANDARD,
    TREE_SCORE_ZE,
    DFlashTreeBuilder,
    TokenRecyclingTable,
    gumbel_from_u01,
    resolve_adaptive_k_enabled,
    resolve_spec_mode,
    resolve_ze_beta,
    rng_u01,
    select_adaptive_k_for_batch,
)

logger = logging.getLogger(__name__)

_SPEC_REGISTERED = False
_MTP_REGISTERED = False


def build_mtp_candidate_tree(
    *,
    anchor_ids: torch.Tensor,
    prefix_lens: torch.Tensor,
    mtp_topk_ids: torch.Tensor,
    mtp_topk_logprobs: torch.Tensor,
    V: int = 32,
    suffix_chains: Optional[Sequence[Sequence[int]]] = None,
    ff_chains: Optional[Sequence[Sequence[int]]] = None,
    seeds: Optional[Sequence[int]] = None,
    temperatures: Optional[Sequence[float]] = None,
    ze_beta: float = 0.25,
    score_mode: int = TREE_SCORE_ZE,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Build a joint V-node MTP verification tree fusing Priority-0 grammar tokens,
    Stage-0 AgSpec suffix grafts, and `DICE`/`ZE` Gumbel-coupled MTP candidate branches.

    Inputs:
      - `anchor_ids [bs]` (int64)
      - `prefix_lens [bs]` (int64)
      - `mtp_topk_ids [bs, gamma, K_cand]` (int64): top-K token IDs at each MTP depth `0..gamma-1`
      - `mtp_topk_logprobs [bs, gamma, K_cand]` (float32): normalized log-probs at each depth

    Returns `(draft_tokens, positions, retrieve_index, next_token, next_sibling,
              parent_idx, local_mask)`.
    """
    bs, gamma, k_cand = mtp_topk_ids.shape
    dev = anchor_ids.device
    V = max(2, min(int(V), 64))

    anc_c = anchor_ids.detach().to("cpu").tolist()
    plen_c = prefix_lens.detach().to("cpu").tolist()
    ids_c = mtp_topk_ids.detach().to("cpu").tolist()
    lp_c = mtp_topk_logprobs.detach().to("cpu", dtype=torch.float32).tolist()

    draft_out = torch.zeros((bs, V), dtype=torch.int64)
    pos_out = torch.zeros((bs, V), dtype=torch.int64)
    ret_out = torch.zeros((bs, V), dtype=torch.int64)
    nt_out = torch.full((bs, V), -1, dtype=torch.int64)
    ns_out = torch.full((bs, V), -1, dtype=torch.int64)
    parent_out = torch.full((bs, V), -1, dtype=torch.int32)
    mask_out = torch.zeros((bs, V, V), dtype=torch.bool)

    for b in range(bs):
        plen = int(plen_c[b])
        seed_b = int(seeds[b]) if (seeds is not None and b < len(seeds)) else (b + 1)
        temp_b = float(temperatures[b]) if (temperatures is not None and b < len(temperatures)) else 0.0
        eff_mode = TREE_SCORE_STANDARD if temp_b <= 1e-5 else int(score_mode)

        ff_b = list(ff_chains[b]) if (ff_chains is not None and b < len(ff_chains)) else []
        suf_b = list(suffix_chains[b]) if (suffix_chains is not None and b < len(suffix_chains)) else []

        node_tok = [int(anc_c[b])]
        node_par = [-1]
        node_dep = [0]
        node_score = [0.0]
        children: Dict[int, List[int]] = {0: []}

        def _add_node(parent_i: int, tok_id: int, score_val: float) -> int:
            for existing in children.get(parent_i, ()):
                if node_tok[existing] == tok_id:
                    return existing
            if len(node_tok) >= V:
                return -1
            nid = len(node_tok)
            node_tok.append(int(tok_id))
            node_par.append(parent_i)
            node_dep.append(node_dep[parent_i] + 1)
            node_score.append(float(score_val))
            children.setdefault(parent_i, []).append(nid)
            children[nid] = []
            return nid

        # Priority-0: Forced grammar spine (zero sibling branching on depths 0..flen-1)
        flen = min(len(ff_b), V - 1)
        cur = 0
        for d in range(flen):
            cur = _add_node(cur, int(ff_b[d]), 0.0)
            if cur < 0:
                break

        # Priority-1: Stage-0 AgSpec suffix graft (compatible with forced prefix)
        if suf_b and len(node_tok) < V:
            compat = all(d < len(suf_b) and int(suf_b[d]) == node_tok[d + 1] for d in range(flen))
            if compat:
                cur_s = flen
                for d in range(flen, min(len(suf_b), V - 1)):
                    nxt = _add_node(cur_s, int(suf_b[d]), -0.01 * (d + 1))
                    if nxt < 0:
                        break
                    cur_s = nxt

        # Priority-2: Best-first expansion of MTP candidate lattice using ZE / DICE / Standard scores
        # Maintain frontier of (cum_score, parent_node_idx, depth_slot, tok_id)
        frontier: List[Tuple[float, int, int, int]] = []
        expanded_parents: set[int] = set()

        def _push_children_of(pnode: int) -> None:
            if pnode in expanded_parents:
                return
            expanded_parents.add(pnode)
            dep = node_dep[pnode]
            # Never branch sideways on forced-token depths 0..flen-1
            if dep < flen or dep >= gamma:
                return
            pos_key = plen + dep + 1
            base_s = node_score[pnode]
            valid_cands: List[Tuple[int, float]] = []
            for c_idx in range(k_cand):
                tid = int(ids_c[b][dep][c_idx])
                if tid < 0:
                    continue
                valid_cands.append((tid, float(lp_c[b][dep][c_idx])))
            if not valid_cands:
                return

            if eff_mode == TREE_SCORE_ZE:
                # Normalized ZE exponential-race log-softmax matching extract_dflash_tree_v3_kernel:
                # z_c = ze_beta * log(u(seed, pos, tid)) / q_c, step_s = z_c - logsumexp(z) <= 0.
                raw_sc: List[float] = []
                for tid, log_q in valid_cands:
                    q_c = max(math.exp(max(log_q, -16.0)), 1e-7)
                    u = rng_u01(seed_b, pos_key, tid)
                    raw_sc.append(ze_beta * math.log(u) / q_c)
                zmx = max(raw_sc)
                zlse = zmx + math.log(max(sum(math.exp(z - zmx) for z in raw_sc), 1e-30))
                for (tid, _), z in zip(valid_cands, raw_sc):
                    frontier.append((base_s + (z - zlse), pnode, dep, tid))
            elif eff_mode == TREE_SCORE_DICE:
                # Normalized DICE Gumbel log-softmax matching extract_dflash_tree_v3_kernel:
                # d_c = log_q + T * gumbel(u), step_s = d_c - logsumexp(d) <= 0.
                raw_sc = []
                for tid, log_q in valid_cands:
                    u = rng_u01(seed_b, pos_key, tid)
                    raw_sc.append(log_q + temp_b * gumbel_from_u01(u))
                dmx = max(raw_sc)
                dlse = dmx + math.log(max(sum(math.exp(d - dmx) for d in raw_sc), 1e-30))
                for (tid, _), d in zip(valid_cands, raw_sc):
                    frontier.append((base_s + (d - dlse), pnode, dep, tid))
            else:
                for tid, log_q in valid_cands:
                    frontier.append((base_s + log_q, pnode, dep, tid))

        # Seed frontier from all nodes at depth >= flen
        for nid in range(len(node_tok)):
            if node_dep[nid] >= flen:
                _push_children_of(nid)

        while len(node_tok) < V and frontier:
            best_pos = max(range(len(frontier)), key=lambda idx: frontier[idx][0])
            sc, pnode, _, tid = frontier.pop(best_pos)
            # Check duplicate sibling
            if any(node_tok[ch] == tid for ch in children.get(pnode, ())):
                continue
            nid = _add_node(pnode, tid, sc)
            if nid >= 0:
                _push_children_of(nid)

        # Pad any unused nodes cleanly as root copies (masked to root only)
        while len(node_tok) < V:
            node_tok.append(int(anc_c[b]))
            node_par.append(-1)
            node_dep.append(0)
            node_score.append(-1e9)

        # Serialize CSR-like sibling links, positions, retrieve_index, and local_mask
        for u in range(V):
            draft_out[b, u] = node_tok[u]
            pos_out[b, u] = plen + node_dep[u]
            ret_out[b, u] = b * V + u
            parent_out[b, u] = node_par[u]
            chs = children.get(u, [])
            if chs:
                nt_out[b, u] = chs[0]
                for idx_c in range(len(chs) - 1):
                    ns_out[b, chs[idx_c]] = chs[idx_c + 1]
            mask_out[b, u, u] = True
            p = node_par[u]
            if 0 <= p < u:
                mask_out[b, u] |= mask_out[b, p]

    return (
        draft_out.to(device=dev),
        pos_out.to(device=dev),
        ret_out.to(device=dev),
        nt_out.to(device=dev),
        ns_out.to(device=dev),
        parent_out.to(device=dev),
        mask_out.to(device=dev),
    )


class MtpHybridSpecController:
    """Unified `MTP_HYBRID` controller for SGLang (`Qwen3.8-27B`, `Qwen3.5`, `MoE`).

    Combines:
      - Stage-0 C++20 `AgSpec` 3-tier suffix lookup + online EMA proportional graft cap
      - Stage-1 `DICE`/`ZE` Gumbel MTP verification tree (`V <= 64`) + Priority-0 grammar
      - Snapshot-free ancestor-masked GDN tree verification + commit
      - Exact `ZE` / opt-in `MZE` (`T > 0`) and exact greedy / opt-in `AdaptiveSpec` (`T = 0`)
      - Opt-in `MoE-Spec` verify expert budget + Layer 8 `MagicDec` / MoE self-drafting
    """

    def __init__(
        self,
        *,
        max_bs: int = 8,
        verify_width: int = 32,
        max_prompt_tokens: int = 262144,
        tokenizer: Any = None,
        device: torch.device | str = "cpu",
        use_native_suffix: bool = True,
    ) -> None:
        self.max_bs = max(1, int(max_bs))
        self.verify_width = max(2, min(64, int(verify_width)))
        self.device = torch.device(device)
        self.spec_mode = resolve_spec_mode()
        self.ze_beta = resolve_ze_beta()
        self.adaptive_k_enabled = resolve_adaptive_k_enabled()
        self.adaptive_spec_margin = resolve_adaptive_spec_margin()
        self.moe_spec_budget = resolve_moe_spec_budget()

        self.suffix_matcher = SuffixMatcher(
            max_requests=max(64, self.max_bs * 8),
            max_prompt_tokens=max_prompt_tokens,
            use_native=use_native_suffix,
        )
        self.ff_extractor = (
            ForcedTokenExtractor(
                tokenizer=tokenizer, max_ff_tokens=min(16, self.verify_width - 1)
            )
            if tokenizer is not None
            else None
        )
        self.tree_builder = DFlashTreeBuilder(
            max_bs=self.max_bs, verify_width=self.verify_width, device=self.device
        )
        self.token_recycling = TokenRecyclingTable(
            num_rows=49152, tagged=True, device=self.device
        )
        if self.device.type == "cuda":
            warmup_gdn_tree(self.device)
        self.magicdec = MagicDecSelfDraftController()
        self.moe_self_draft = MoESelfDraftController()
        self._req_seeds: Dict[Any, int] = {}

    def get_req_seed(self, rid: Any, explicit_seed: Optional[int] = None) -> int:
        if explicit_seed is not None:
            seed = int(explicit_seed) & 0x7FFFFFFFFFFFFFFF
            self._req_seeds[rid] = seed
            return seed
        cached = self._req_seeds.get(rid)
        if cached is not None:
            return cached
        h = 0x517CC1B727220A95
        for ch in str(rid):
            h = ((h ^ ord(ch)) * 0x100000001B3) & 0x7FFFFFFFFFFFFFFF
        seed = h if h != 0 else 1
        self._req_seeds[rid] = seed
        return seed

    def resolve_batch_width(self, bs: int) -> Tuple[int, bool]:
        if not self.adaptive_k_enabled:
            return self.verify_width, True
        return select_adaptive_k_for_batch(
            bs, base_block_size=16, tree_v=self.verify_width, max_token_budget=192
        )

    def build_joint_mtp_tree(
        self,
        *,
        rids: Sequence[Any],
        anchor_ids: torch.Tensor,
        prefix_lens: torch.Tensor,
        mtp_topk_ids: torch.Tensor,
        mtp_topk_logprobs: torch.Tensor,
        temperatures: Sequence[float],
        seeds: Optional[Sequence[int]] = None,
        grammars: Optional[Sequence[Any]] = None,
        max_graft: int = 24,
    ) -> Dict[str, torch.Tensor]:
        """Build a joint Stage-0 AgSpec + Priority-0 Grammar + Stage-1 ZE/DICE MTP tree."""
        bs = len(rids)
        anchors_cpu = anchor_ids.detach().to("cpu").tolist()
        out_cont = torch.zeros((bs, max(1, max_graft)), dtype=torch.int64)
        out_meta = torch.zeros((bs, 5), dtype=torch.int32)
        self.suffix_matcher.match_batch(
            rids,
            [int(a) for a in anchors_cpu],
            max_draft=max(1, max_graft),
            min_match=3,
            out_cont_tokens=out_cont,
            out_meta=out_meta,
        )

        suffix_chains: List[List[int]] = []
        for i, rid in enumerate(rids):
            aligned = int(out_meta[i, 0].item())
            mlen = int(out_meta[i, 1].item())
            clen = int(out_meta[i, 2].item())
            if aligned and mlen >= 3 and clen > 0:
                cap_i = self.suffix_matcher.compute_graft_cap(rid, mlen, max_graft)
                suffix_chains.append(out_cont[i, : min(clen, cap_i)].tolist())
            else:
                suffix_chains.append([])

        ff_chains: List[List[int]] = [[] for _ in range(bs)]
        if grammars is not None and self.ff_extractor is not None:
            for i, g in enumerate(grammars):
                if g is not None:
                    ff_chains[i] = self.ff_extractor.extract(g)

        req_seeds = [
            self.get_req_seed(
                rids[i], None if seeds is None else int(seeds[i])
            )
            for i in range(bs)
        ]
        if self.spec_mode == "mze":
            score_mode = TREE_SCORE_STANDARD
        elif self.spec_mode == "dice":
            score_mode = TREE_SCORE_DICE
        elif self.spec_mode == "standard":
            score_mode = TREE_SCORE_STANDARD
        else:
            score_mode = TREE_SCORE_ZE

        dt, pos, ret, nt, ns, parent_idx, local_mask = build_mtp_candidate_tree(
            anchor_ids=anchor_ids,
            prefix_lens=prefix_lens,
            mtp_topk_ids=mtp_topk_ids,
            mtp_topk_logprobs=mtp_topk_logprobs,
            V=self.verify_width,
            suffix_chains=suffix_chains,
            ff_chains=ff_chains,
            seeds=req_seeds,
            temperatures=temperatures,
            ze_beta=self.ze_beta,
            score_mode=score_mode,
        )
        # Sync builder state so accept_tree_ze_mze can operate directly on this tree
        self.tree_builder.draft_tokens[:bs].copy_(dt)
        self.tree_builder.positions[:bs].copy_(pos)
        self.tree_builder.retrieve_index[:bs].copy_(ret)
        self.tree_builder.retrieve_next_token[:bs].copy_(nt)
        self.tree_builder.retrieve_next_sibling[:bs].copy_(ns)
        self.tree_builder.local_mask[:bs].copy_(local_mask)

        return {
            "draft_tokens": dt,
            "positions": pos,
            "retrieve_index": ret,
            "next_token": nt,
            "next_sibling": ns,
            "parent_idx": parent_idx,
            "local_mask": local_mask,
        }

    def verify_gdn_layer(
        self,
        *,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        state: torch.Tensor,
        parent_idx: torch.Tensor,
        state_indices: Optional[torch.Tensor] = None,
        scale: Optional[float] = None,
        l2_norm_qk: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Run snapshot-free ancestor-masked GDN verify for one GDN layer."""
        return gdn_tree_verify(
            q,
            k,
            v,
            g,
            beta,
            state,
            parent_idx,
            scale=scale,
            l2_norm_qk=l2_norm_qk,
            state_indices=state_indices,
            return_u_cache=True,
        )

    def commit_gdn_layer(
        self,
        *,
        state: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        accept_index: torch.Tensor,
        accept_lens: torch.Tensor,
        u_cache: Optional[torch.Tensor] = None,
        state_indices: Optional[torch.Tensor] = None,
        l2_norm_qk: bool = True,
    ) -> torch.Tensor:
        """Commit accepted tree path into GDN recurrent state without snapshots."""
        local_path = extract_local_accept_path(accept_index, self.verify_width)
        return gdn_tree_commit(
            state,
            k,
            v,
            g,
            beta,
            local_path,
            accept_lens,
            u_cache=u_cache,
            l2_norm_qk=l2_norm_qk,
            state_indices=state_indices,
        )

    def verify_and_accept(
        self,
        *,
        logits: torch.Tensor,
        rids: Sequence[Any],
        temperatures: Sequence[float],
        seeds: Optional[Sequence[int]] = None,
        top_ks: Optional[Sequence[int]] = None,
        top_ps: Optional[Sequence[float]] = None,
        eos_token_id: int = -1,
        max_depth: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Accept along the built MTP tree using ZE/MZE (`T > 0`) or greedy/AdaptiveSpec (`T = 0`)."""
        bs = len(rids)
        all_greedy = all(float(t) <= 1e-5 for t in temperatures)
        if all_greedy:
            return adaptive_spec_t0_tree_accept(
                logits=logits,
                draft_tokens=self.tree_builder.draft_tokens[:bs],
                next_token=self.tree_builder.retrieve_next_token[:bs],
                next_sibling=self.tree_builder.retrieve_next_sibling[:bs],
                gamma_margin=self.adaptive_spec_margin,
                eos_token_id=eos_token_id,
                max_depth=max_depth,
            )

        req_seeds = [
            self.get_req_seed(
                rids[i], None if seeds is None else int(seeds[i])
            )
            for i in range(bs)
        ]
        accept_mode = ACCEPT_MODE_MZE if self.spec_mode == "mze" else ACCEPT_MODE_ZE
        return self.tree_builder.accept_tree_ze_mze(
            bs=bs,
            seeds=req_seeds,
            temperatures=temperatures,
            top_ks=top_ks,
            top_ps=top_ps,
            logits=logits,
            max_depth=max_depth,
            eos_token_id=eos_token_id,
            accept_mode=accept_mode,
        )

    def apply_moe_spec_budget(
        self, router_logits: torch.Tensor, top_k: int, *, budget_override: Optional[int] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply opt-in MoE-Spec per-layer verify expert budget cap."""
        budget = self.moe_spec_budget if budget_override is None else int(budget_override)
        return moe_spec_cap_verify_routing(
            router_logits, top_k, expert_budget=budget, renorm=True
        )


def register_mtp_hybrid_algorithm() -> bool:
    """Register `MTP_HYBRID` as a first-class SGLang speculative algorithm plugin."""
    global _MTP_REGISTERED
    if _MTP_REGISTERED:
        return True

    try:
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
        from sglang.srt.speculative.spec_registry import CustomSpecAlgo
    except ImportError:
        logger.debug(
            "[blackwell-turbo] SGLang spec_registry unavailable; skipping MTP_HYBRID registration."
        )
        return False

    class MtpHybridSpecAlgo(CustomSpecAlgo):
        """General MTP + AgSpec 3-Tier Shadow Suffix + ZE/DICE Tree + Snapshot-Free GDN."""

        def is_eagle(self) -> bool:
            return True

        def is_mtp(self) -> bool:
            return True

        def has_draft_model(self) -> bool:
            return True

        def has_draft_kv(self) -> bool:
            return False

        def supports_gdn_tree_verify(self) -> bool:
            return True

        def get_speculative_num_draft_tokens(self, server_args) -> int:
            base = int(getattr(server_args, "speculative_num_draft_tokens", 16) or 16)
            max_verify = int(os.environ.get("MTP_HYBRID_MAX_VERIFY_TOKENS", "64"))
            return max(base, max_verify)

    @SpeculativeAlgorithm.register(
        "MTP_HYBRID",
        supports_overlap=True,
        spec_class=MtpHybridSpecAlgo,
    )
    def _mtp_hybrid_worker_factory(server_args):
        os.environ.setdefault("BLACKWELL_TURBO_MTP_HYBRID", "1")
        try:
            from sglang.srt.speculative.eagle_worker_v2 import EAGLEWorkerV2 as BaseMtpWorker
        except ImportError:
            from sglang.srt.speculative.eagle_worker import EAGLEWorker as BaseMtpWorker

        class BlackwellMtpHybridWorker(BaseMtpWorker):
            """SGLang EAGLEWorkerV2 subclass exposing `MtpHybridSpecController` runtime hooks.

            Provides direct worker entrypoints (`build_joint_mtp_tree`, `verify_and_accept_mtp_tree`,
            `verify_gdn_layer`, `commit_gdn_layer`, `apply_moe_spec_budget`) so SGLang's
            MTP/EAGLE forward path and GDN/MoE layer callbacks invoke the unified controller
            without overlays.
            """

            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                verify_w = min(
                    64,
                    int(os.environ.get("MTP_HYBRID_TREE_V", "32")),
                )
                max_bs = max(
                    1,
                    int(getattr(server_args, "max_running_requests", 16) or 16),
                )
                self.mtp_hybrid_controller = MtpHybridSpecController(
                    max_bs=max_bs,
                    verify_width=verify_w,
                    device=getattr(self, "device", "cuda"),
                )

            def build_joint_mtp_tree(self, **kwargs):
                return self.mtp_hybrid_controller.build_joint_mtp_tree(**kwargs)

            def verify_and_accept_mtp_tree(self, **kwargs):
                return self.mtp_hybrid_controller.verify_and_accept(**kwargs)

            def verify_gdn_layer(self, **kwargs):
                return self.mtp_hybrid_controller.verify_gdn_layer(**kwargs)

            def commit_gdn_layer(self, **kwargs):
                return self.mtp_hybrid_controller.commit_gdn_layer(**kwargs)

            def apply_moe_spec_budget(self, router_logits, top_k, *, budget_override=None):
                return self.mtp_hybrid_controller.apply_moe_spec_budget(
                    router_logits, top_k, budget_override=budget_override
                )

        return BlackwellMtpHybridWorker

    _MTP_REGISTERED = True
    logger.info(
        "[blackwell-turbo] Registered SGLang speculative plugin algorithm: MTP_HYBRID."
    )
    return True


def register_hybrid_spec_algorithm() -> None:
    """Register `MUSE_HYBRID` and `MTP_HYBRID` as first-class SGLang speculative plugins."""
    global _SPEC_REGISTERED
    if _SPEC_REGISTERED:
        register_mtp_hybrid_algorithm()
        return

    try:
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
        from sglang.srt.speculative.spec_registry import CustomSpecAlgo
    except ImportError:
        logger.debug(
            "[blackwell-turbo] SGLang spec_registry unavailable; skipping MUSE_HYBRID/MTP_HYBRID registration."
        )
        return

    class MuseHybridSpecAlgo(CustomSpecAlgo):
        """DFlash-family speculative algorithm with Stage-0 C++ suffix + V=64 GPU tree."""

        def is_dflash(self) -> bool:
            return True

        def is_dflash_family(self) -> bool:
            return True

        def has_draft_model(self) -> bool:
            return True

        def has_draft_kv(self) -> bool:
            return True

        def get_speculative_num_draft_tokens(self, server_args) -> int:
            base = int(getattr(server_args, "speculative_num_draft_tokens", 16) or 16)
            max_verify = int(os.environ.get("MUSE_TURBO_MAX_VERIFY_TOKENS", "512"))
            return max(base, max_verify)

    @SpeculativeAlgorithm.register(
        "MUSE_HYBRID",
        supports_overlap=True,
        spec_class=MuseHybridSpecAlgo,
    )
    def _muse_hybrid_worker_factory(server_args):
        os.environ.setdefault("MUSE_TURBO_HYBRID_SPEC", "1")
        from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

        return DFlashWorkerV2

    _SPEC_REGISTERED = True
    logger.info("[blackwell-turbo] Registered SGLang speculative plugin algorithm: MUSE_HYBRID.")
    register_mtp_hybrid_algorithm()
