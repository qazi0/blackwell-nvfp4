"""vLLM V1 `"blackwell_mtp_hybrid"` speculative proposer (Layer 4 & Layer 8).

Registers custom vLLM V1 speculative method `"blackwell_mtp_hybrid"` via vLLM's
official `vllm.v1.worker.gpu.spec_decode.speculator_config.register_speculative_method`
API (zero overlays, frontend-neutral), fusing:
  1. Stage-0 `AgSpec` 3-Tier Shadow Suffix (Request + Session + Workspace arenas
     + online EMA proportional graft cap).
  2. Stage-1 `DICE`/`ZE` Gumbel-coupled MTP tree drafting (`V <= 64`) +
     Priority-0 canonical BPE forced grammar tokens (`ForcedTokenExtractor`).
  3. Stage-2 Layer 8 `< 2 MB` GPU `TokenRecyclingTable` fallback when both
     Stage-0 suffix and MTP confidence miss.
  4. Snapshot-free ancestor-masked GDN tree verification & commit hooks
     (`Qwen3.8-27B`, `Qwen3.6-27B`, `Qwen3.5`), opt-in `MoE-Spec` verify expert
     budget cap (`BLACKWELL_TURBO_MOE_SPEC_BUDGET`), opt-in `AdaptiveSpec` T=0
     margin (`BLACKWELL_TURBO_ADAPTIVE_SPEC_MARGIN`), and Layer 8 `MagicDec` /
     MoE Top-1/Top-2 self-drafting controllers.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from blackwell_turbo.integrations.sglang.hybrid_spec import build_mtp_candidate_tree
from blackwell_turbo.ops.gdn_tree import (
    MagicDecSelfDraftController,
    MoESelfDraftController,
    adaptive_spec_t0_tree_accept,
    extract_local_accept_path,
    gdn_tree_commit,
    gdn_tree_verify,
    moe_spec_cap_verify_routing,
    resolve_adaptive_spec_margin,
    resolve_moe_spec_budget,
    warmup_gdn_tree,
)
from blackwell_turbo.ops.suffix import SuffixMatcher
from blackwell_turbo.ops.suffix_shadow import ForcedTokenExtractor
from blackwell_turbo.ops.tree import (
    ACCEPT_MODE_MZE,
    ACCEPT_MODE_ZE,
    TREE_SCORE_DICE,
    TREE_SCORE_STANDARD,
    TREE_SCORE_ZE,
    DFlashTreeBuilder,
    TokenRecyclingTable,
    resolve_adaptive_k_enabled,
    resolve_spec_mode,
    resolve_ze_beta,
    select_adaptive_k_for_batch,
)

logger = logging.getLogger(__name__)

_REGISTERED = False
_LAZY_CLASSES = None


class MtpHybridProposerCore:
    """Framework-agnostic core for vLLM V1 `blackwell_mtp_hybrid` speculation.

    Usable both inside `BlackwellMtpHybridSpeculator` on CUDA GPUs and standalone
    in CPU unit tests without requiring vLLM installed locally.
    """

    def __init__(
        self,
        *,
        max_num_reqs: int = 32,
        verify_width: int = 32,
        max_prompt_tokens: int = 262144,
        tokenizer: Any = None,
        device: torch.device | str = "cpu",
        use_native_suffix: bool = True,
    ) -> None:
        self.max_num_reqs = max(1, int(max_num_reqs))
        self.verify_width = max(2, min(64, int(verify_width)))
        self.device = torch.device(device)
        self.spec_mode = resolve_spec_mode()
        self.ze_beta = resolve_ze_beta()
        self.adaptive_k_enabled = resolve_adaptive_k_enabled()
        self.adaptive_spec_margin = resolve_adaptive_spec_margin()
        self.moe_spec_budget = resolve_moe_spec_budget()

        self.suffix_matcher = SuffixMatcher(
            max_requests=max(64, self.max_num_reqs * 2),
            max_prompt_tokens=max_prompt_tokens,
            use_native=use_native_suffix,
        )
        self.token_recycling = TokenRecyclingTable(
            num_rows=49152, tagged=True, device=self.device
        )
        self.tree_builder = DFlashTreeBuilder(
            max_bs=self.max_num_reqs, verify_width=self.verify_width, device=self.device
        )
        self.ff_extractor = (
            ForcedTokenExtractor(
                tokenizer=tokenizer, max_ff_tokens=min(16, self.verify_width - 1)
            )
            if tokenizer is not None
            else None
        )
        self.magicdec = MagicDecSelfDraftController()
        self.moe_self_draft = MoESelfDraftController()
        if self.device.type == "cuda":
            warmup_gdn_tree(self.device)
        self._stats = {
            "suffix_hits": 0,
            "mtp_tree_steps": 0,
            "token_recycling_fallbacks": 0,
        }

    def reset_state(self) -> None:
        self.suffix_matcher.clear()
        self.token_recycling.reset()

    def seed_request(
        self,
        rid: Any,
        prompt_token_ids: Sequence[int],
        *,
        session_id: Optional[int] = None,
        workspace_id: Optional[int] = None,
    ) -> None:
        self.suffix_matcher.seed(rid, prompt_token_ids)
        if session_id is not None:
            self.suffix_matcher.bind_session(rid, int(session_id))
        if workspace_id is not None:
            self.suffix_matcher.bind_workspace(rid, int(workspace_id))

    def observe_accepted(
        self,
        rids: Sequence[Any],
        accepted_tokens: Sequence[Sequence[int]],
        *,
        prev_tokens: Optional[torch.Tensor] = None,
        target_topk_ids: Optional[torch.Tensor] = None,
    ) -> None:
        for rid, toks in zip(rids, accepted_tokens):
            if toks:
                self.suffix_matcher.append(rid, toks)
        if prev_tokens is not None and target_topk_ids is not None:
            self.token_recycling.update(prev_tokens, target_topk_ids)

    def propose_joint_tree(
        self,
        *,
        rids: Sequence[Any],
        anchor_ids: torch.Tensor,
        prefix_lens: torch.Tensor,
        mtp_topk_ids: Optional[torch.Tensor] = None,
        mtp_topk_logprobs: Optional[torch.Tensor] = None,
        temperatures: Optional[Sequence[float]] = None,
        seeds: Optional[Sequence[int]] = None,
        grammars: Optional[Sequence[Any]] = None,
        max_graft: int = 24,
    ) -> Dict[str, torch.Tensor]:
        """Fuse Stage-0 AgSpec suffix + Priority-0 grammar + Stage-1 DICE/ZE MTP
        + Stage-2 < 2 MB Token Recycling fallback into one V-node tree."""
        bs = len(rids)
        temps = [0.0] * bs if temperatures is None else [float(t) for t in temperatures]
        req_seeds = [i + 1 for i in range(bs)] if seeds is None else [int(s) for s in seeds]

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
        any_suffix = False
        for i, rid in enumerate(rids):
            aligned = int(out_meta[i, 0].item())
            mlen = int(out_meta[i, 1].item())
            clen = int(out_meta[i, 2].item())
            if aligned and mlen >= 3 and clen > 0:
                cap_i = self.suffix_matcher.compute_graft_cap(rid, mlen, max_graft)
                suffix_chains.append(out_cont[i, : min(clen, cap_i)].tolist())
                any_suffix = True
            else:
                suffix_chains.append([])
        if any_suffix:
            self._stats["suffix_hits"] += 1

        ff_chains: List[List[int]] = [[] for _ in range(bs)]
        if grammars is not None and self.ff_extractor is not None:
            for i, g in enumerate(grammars):
                if g is not None:
                    ff_chains[i] = self.ff_extractor.extract(g)

        # Stage-2 fallback when MTP top-k predictions are absent (zero-head or bypass)
        if mtp_topk_ids is None or mtp_topk_logprobs is None:
            self._stats["token_recycling_fallbacks"] += 1
            v_minus_1 = self.verify_width - 1
            ff_t = None
            ff_l = None
            if any(ff_chains):
                ff_t = torch.zeros((bs, v_minus_1), dtype=torch.int64, device=self.device)
                ff_l = torch.tensor(
                    [min(len(c), v_minus_1) for c in ff_chains],
                    dtype=torch.int32,
                    device=self.device,
                )
                for i, c in enumerate(ff_chains):
                    clen = min(len(c), v_minus_1)
                    if clen > 0:
                        ff_t[i, :clen] = torch.tensor(
                            c[:clen], dtype=torch.int64, device=self.device
                        )
            suf_t = None
            suf_l = None
            if any(suffix_chains):
                suf_t = torch.zeros((bs, v_minus_1), dtype=torch.int64, device=self.device)
                suf_l = torch.tensor(
                    [min(len(c), v_minus_1) for c in suffix_chains],
                    dtype=torch.int32,
                    device=self.device,
                )
                for i, c in enumerate(suffix_chains):
                    clen = min(len(c), v_minus_1)
                    if clen > 0:
                        suf_t[i, :clen] = torch.tensor(
                            c[:clen], dtype=torch.int64, device=self.device
                        )
            dt, pos, ret, nt, ns, lm, valid = self.token_recycling.draft_tree(
                anchor_ids,
                prefix_lens,
                V=self.verify_width,
                ff_tokens=ff_t,
                ff_lens=ff_l,
                suffix_tokens=suf_t,
                suffix_lens=suf_l,
            )
            parent_idx = torch.full((bs, self.verify_width), -1, dtype=torch.int32, device=self.device)
            nt_c = nt.detach().to("cpu").tolist()
            ns_c = ns.detach().to("cpu").tolist()
            for b in range(bs):
                for u in range(self.verify_width):
                    ch = int(nt_c[b][u])
                    while 0 <= ch < self.verify_width:
                        parent_idx[b, ch] = u
                        ch = int(ns_c[b][ch])
            self.tree_builder.draft_tokens[:bs].copy_(dt)
            self.tree_builder.positions[:bs].copy_(pos)
            self.tree_builder.retrieve_index[:bs].copy_(ret)
            self.tree_builder.retrieve_next_token[:bs].copy_(nt)
            self.tree_builder.retrieve_next_sibling[:bs].copy_(ns)
            self.tree_builder.local_mask[:bs].copy_(lm)
            return {
                "draft_tokens": dt,
                "positions": pos,
                "retrieve_index": ret,
                "next_token": nt,
                "next_sibling": ns,
                "parent_idx": parent_idx,
                "local_mask": lm,
                "valid_nodes": valid,
            }

        self._stats["mtp_tree_steps"] += 1
        if self.spec_mode == "mze":
            score_mode = TREE_SCORE_STANDARD
        elif self.spec_mode == "dice":
            score_mode = TREE_SCORE_DICE
        elif self.spec_mode == "standard":
            score_mode = TREE_SCORE_STANDARD
        else:
            score_mode = TREE_SCORE_ZE

        dt, pos, ret, nt, ns, parent_idx, lm = build_mtp_candidate_tree(
            anchor_ids=anchor_ids,
            prefix_lens=prefix_lens,
            mtp_topk_ids=mtp_topk_ids,
            mtp_topk_logprobs=mtp_topk_logprobs,
            V=self.verify_width,
            suffix_chains=suffix_chains,
            ff_chains=ff_chains,
            seeds=req_seeds,
            temperatures=temps,
            ze_beta=self.ze_beta,
            score_mode=score_mode,
        )
        self.tree_builder.draft_tokens[:bs].copy_(dt)
        self.tree_builder.positions[:bs].copy_(pos)
        self.tree_builder.retrieve_index[:bs].copy_(ret)
        self.tree_builder.retrieve_next_token[:bs].copy_(nt)
        self.tree_builder.retrieve_next_sibling[:bs].copy_(ns)
        self.tree_builder.local_mask[:bs].copy_(lm)
        return {
            "draft_tokens": dt,
            "positions": pos,
            "retrieve_index": ret,
            "next_token": nt,
            "next_sibling": ns,
            "parent_idx": parent_idx,
            "local_mask": lm,
            "valid_nodes": torch.full((bs,), self.verify_width, dtype=torch.int32, device=self.device),
        }

    def accept_tree(
        self,
        *,
        logits: torch.Tensor,
        bs: int,
        temperatures: Sequence[float],
        seeds: Optional[Sequence[int]] = None,
        top_ks: Optional[Sequence[int]] = None,
        top_ps: Optional[Sequence[float]] = None,
        eos_token_id: int = -1,
        max_depth: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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
        req_seeds = [i + 1 for i in range(bs)] if seeds is None else [int(s) for s in seeds]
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
        return gdn_tree_verify(
            q, k, v, g, beta, state, parent_idx,
            scale=scale, l2_norm_qk=l2_norm_qk, state_indices=state_indices,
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
        local_path = extract_local_accept_path(accept_index, self.verify_width)
        return gdn_tree_commit(
            state, k, v, g, beta, local_path, accept_lens,
            u_cache=u_cache, l2_norm_qk=l2_norm_qk, state_indices=state_indices,
        )

    def apply_moe_spec_budget(
        self, router_logits: torch.Tensor, top_k: int, *, budget_override: Optional[int] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        budget = self.moe_spec_budget if budget_override is None else int(budget_override)
        return moe_spec_cap_verify_routing(
            router_logits, top_k, expert_budget=budget, renorm=True
        )


def _make_vllm_mtp_classes():
    from vllm.v1.worker.gpu.spec_decode.eagle.config import EagleSpeculatorConfig
    from vllm.v1.worker.gpu.spec_decode.eagle.speculator import EagleSpeculator

    class BlackwellMtpHybridSpeculator(EagleSpeculator):
        """vLLM V1 MTP/EAGLE speculator fusing AgSpec Shadow Suffix, ZE/DICE tree,
        Token Recycling, and snapshot-free GDN tree verification."""

        def __init__(self, vllm_config: Any, device: torch.device, req_states: Any):
            super().__init__(vllm_config, device, req_states)
            max_reqs = max(
                1,
                int(getattr(vllm_config.scheduler_config, "max_num_seqs", 32) or 32),
            )
            max_len = int(getattr(vllm_config.model_config, "max_model_len", 262144) or 262144)
            verify_w = min(64, max(2, int(os.environ.get("MTP_HYBRID_TREE_V", "32"))))
            self.mtp_hybrid = MtpHybridProposerCore(
                max_num_reqs=max_reqs,
                verify_width=verify_w,
                max_prompt_tokens=max_len,
                device=device,
            )
            logger.info(
                "[blackwell-turbo] Initialized BlackwellMtpHybridSpeculator "
                "(V=%d, spec_mode=%s, moe_budget=%d, adaptive_margin=%.2f).",
                verify_w,
                self.mtp_hybrid.spec_mode,
                self.mtp_hybrid.moe_spec_budget,
                self.mtp_hybrid.adaptive_spec_margin,
            )

        def reset_state(self) -> None:
            if hasattr(super(), "reset_state"):
                super().reset_state()
            self.mtp_hybrid.reset_state()

        def add_request(self, req_index: int, new_req_data: Any) -> None:
            if hasattr(super(), "add_request"):
                super().add_request(req_index, new_req_data)
            prompt_ids = getattr(new_req_data, "prompt_token_ids", None)
            if prompt_ids:
                self.mtp_hybrid.seed_request(int(req_index), prompt_ids)

        def resolve_adaptive_width(self, bs: int) -> int:
            if not self.mtp_hybrid.adaptive_k_enabled:
                return self.mtp_hybrid.verify_width
            k, _ = select_adaptive_k_for_batch(
                bs,
                base_block_size=max(1, int(getattr(self, "num_speculative_tokens", 16) or 16)),
                tree_v=self.mtp_hybrid.verify_width,
                max_token_budget=192,
            )
            return k

        def propose_joint_tree(self, **kwargs):
            return self.mtp_hybrid.propose_joint_tree(**kwargs)

        def accept_tree(self, **kwargs):
            return self.mtp_hybrid.accept_tree(**kwargs)

        def observe_accepted(self, *args, **kwargs) -> None:
            self.mtp_hybrid.observe_accepted(*args, **kwargs)

        def verify_gdn_layer(self, **kwargs):
            return self.mtp_hybrid.verify_gdn_layer(**kwargs)

        def commit_gdn_layer(self, **kwargs):
            return self.mtp_hybrid.commit_gdn_layer(**kwargs)

        def apply_moe_spec_budget(self, router_logits, top_k, *, budget_override=None):
            return self.mtp_hybrid.apply_moe_spec_budget(
                router_logits, top_k, budget_override=budget_override
            )

    class BlackwellMtpHybridSpeculatorConfig(EagleSpeculatorConfig):
        base_method = "mtp"
        speculator_class = (
            "blackwell_turbo.integrations.vllm.mtp_hybrid_proposer."
            "BlackwellMtpHybridSpeculator"
        )

        @classmethod
        def configure(cls, spec: Any) -> None:
            if getattr(spec, "num_speculative_tokens", None) is None:
                spec.num_speculative_tokens = int(
                    os.environ.get("MTP_HYBRID_NUM_SPEC_TOKENS", "8")
                )
            super().configure(spec)

    return BlackwellMtpHybridSpeculatorConfig, BlackwellMtpHybridSpeculator


def _ensure_classes():
    global _LAZY_CLASSES
    if _LAZY_CLASSES is None:
        _LAZY_CLASSES = _make_vllm_mtp_classes()
    return _LAZY_CLASSES


def __getattr__(name: str):
    if name == "BlackwellMtpHybridSpeculatorConfig":
        return _ensure_classes()[0]
    if name == "BlackwellMtpHybridSpeculator":
        return _ensure_classes()[1]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def register_vllm_mtp_hybrid_proposer() -> bool:
    """Register `"blackwell_mtp_hybrid"` custom speculative method in vLLM V1."""
    global _REGISTERED
    if _REGISTERED:
        return True

    if os.environ.get("BLACKWELL_TURBO_VLLM_MTP_HYBRID", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return False

    try:
        from vllm.v1.worker.gpu.spec_decode.speculator_config import (
            register_speculative_method,
            registered_speculative_methods,
        )
    except Exception as exc:
        logger.debug(
            "[blackwell-turbo] Skipping vLLM blackwell_mtp_hybrid registration: %s", exc
        )
        return False

    try:
        cfg_cls, _ = _ensure_classes()
        if "blackwell_mtp_hybrid" not in registered_speculative_methods():
            register_speculative_method("blackwell_mtp_hybrid", cfg_cls)
        _REGISTERED = True
        logger.info(
            "[blackwell-turbo] Registered vLLM custom speculative method: blackwell_mtp_hybrid."
        )
        return True
    except Exception as exc:
        logger.warning(
            "[blackwell-turbo] Failed to register blackwell_mtp_hybrid in vLLM: %s", exc
        )
        return False
