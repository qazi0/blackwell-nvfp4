"""FakeTensor / Meta registrations for all `torch.ops.blackwell_nvfp4.*` operators.

Ensures zero graph breaks under `torch.compile`, full SymInt shape propagation,
and compliance with `torch.library.opcheck`.
"""

from __future__ import annotations

from typing import Callable, Optional

import torch

_REGISTERED = False


def _has_op(op_name: str) -> bool:
    ns = getattr(torch.ops, "blackwell_nvfp4", None)
    if ns is None:
        return False
    return hasattr(ns, op_name)


def _try_register_fake(op_name: str, fn: Callable) -> None:
    if not _has_op(op_name):
        return
    try:
        torch.library.register_fake(f"blackwell_nvfp4::{op_name}")(fn)
    except RuntimeError:
        # Already registered (e.g. during reload or repeated init).
        pass


def register_all_fake_impls() -> None:
    """Register FakeTensor implementations for every loaded `blackwell_nvfp4` op."""
    global _REGISTERED
    if _REGISTERED:
        return
    _REGISTERED = True

    # ------------------------------------------------------------------
    # Group B: W4A4 Low-Level Mutating Ops
    # ------------------------------------------------------------------
    def _fake_fused_rmsnorm_fp4_quant(
        x: torch.Tensor,
        norm_w: torch.Tensor,
        scale_inv: torch.Tensor,
        eps: float,
        out_fp4: torch.Tensor,
        out_sf: torch.Tensor,
    ) -> None:
        torch._check(x.ndim == 2, lambda: "x must be 2D [M, H]")
        torch._check(x.dtype == torch.bfloat16, lambda: "x must be bfloat16")
        torch._check(norm_w.ndim == 1 and norm_w.shape[0] == x.shape[1], lambda: "norm_w shape [H]")
        torch._check(scale_inv.dtype == torch.float32, lambda: "scale_inv must be float32")
        torch._check(
            out_fp4.ndim == 2 and out_fp4.shape[0] == x.shape[0] and out_fp4.shape[1] * 2 == x.shape[1],
            lambda: "out_fp4 shape must be [M, H/2]",
        )
        torch._check(out_sf.element_size() == 1, lambda: "out_sf must be 8-bit")

    def _fake_bf16_to_fp4_quant(
        x: torch.Tensor,
        scale_inv: torch.Tensor,
        out_fp4: torch.Tensor,
        out_sf: torch.Tensor,
    ) -> None:
        torch._check(x.ndim == 2, lambda: "x must be 2D [M, K]")
        torch._check(x.dtype == torch.bfloat16, lambda: "x must be bfloat16")
        torch._check(scale_inv.dtype == torch.float32, lambda: "scale_inv must be float32")
        torch._check(
            out_fp4.ndim == 2 and out_fp4.shape[0] == x.shape[0] and out_fp4.shape[1] * 2 == x.shape[1],
            lambda: "out_fp4 shape must be [M, K/2]",
        )
        torch._check(out_sf.element_size() == 1, lambda: "out_sf must be 8-bit")

    def _fake_fused_gate_up_swiglu_fp4(
        act_fp4: torch.Tensor,
        act_sf: torch.Tensor,
        w_fp4: torch.Tensor,
        w_sf: torch.Tensor,
        alpha: torch.Tensor,
        down_in_scale_inv: torch.Tensor,
        out_fp4: torch.Tensor,
        out_sf: torch.Tensor,
    ) -> None:
        torch._check(act_fp4.ndim == 2 and w_fp4.ndim == 2, lambda: "act_fp4 and w_fp4 must be 2D")
        torch._check(act_fp4.shape[1] == w_fp4.shape[1], lambda: "K/2 mismatch")
        torch._check(
            out_fp4.ndim == 2
            and out_fp4.shape[0] == act_fp4.shape[0]
            and out_fp4.shape[1] * 4 == w_fp4.shape[0],
            lambda: "out_fp4 shape must be [M, N_OUT/2]",
        )

    def _fake_w4a4_gemm(
        act_fp4: torch.Tensor,
        act_sf: torch.Tensor,
        w_fp4: torch.Tensor,
        w_sf: torch.Tensor,
        alpha: torch.Tensor,
        partials: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        torch._check(act_fp4.ndim == 2 and w_fp4.ndim == 2 and out.ndim == 2, lambda: "2D required")
        torch._check(out.dtype == torch.bfloat16, lambda: "out must be bfloat16")
        torch._check(partials.dtype == torch.float32, lambda: "partials must be float32")
        torch._check(
            out.shape[0] == act_fp4.shape[0] and out.shape[1] == w_fp4.shape[0],
            lambda: "out shape must be [M, N]",
        )

    def _fake_w4a4_gemm_res(
        act_fp4: torch.Tensor,
        act_sf: torch.Tensor,
        w_fp4: torch.Tensor,
        w_sf: torch.Tensor,
        alpha: torch.Tensor,
        residual: torch.Tensor,
        partials: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        torch._check(residual.dtype == torch.bfloat16 and out.dtype == torch.bfloat16, lambda: "bf16 required")
        torch._check(residual.shape == out.shape, lambda: "residual shape must match out")
        torch._check(
            out.ndim == 2 and out.shape[0] == act_fp4.shape[0] and out.shape[1] == w_fp4.shape[0],
            lambda: "out shape must be [M, N]",
        )

    def _fake_w4a4_gemm_postnorm_res(
        act_fp4: torch.Tensor,
        act_sf: torch.Tensor,
        w_fp4: torch.Tensor,
        w_sf: torch.Tensor,
        alpha: torch.Tensor,
        norm_w: torch.Tensor,
        residual: torch.Tensor,
        eps: float,
        partials: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        torch._check(
            norm_w.dtype == torch.bfloat16 and residual.dtype == torch.bfloat16 and out.dtype == torch.bfloat16,
            lambda: "bf16 required",
        )
        torch._check(residual.shape == out.shape, lambda: "residual shape must match out")
        torch._check(norm_w.ndim == 1 and norm_w.shape[0] == out.shape[1], lambda: "norm_w shape [H]")

    # ------------------------------------------------------------------
    # Group C: W4A8 Low-Level Mutating Ops
    # ------------------------------------------------------------------
    def _fake_quant_bf16_to_fp8_1x128(
        x: torch.Tensor,
        out_fp8: torch.Tensor,
        out_scale: torch.Tensor,
    ) -> None:
        torch._check(x.ndim == 2 and x.dtype == torch.bfloat16, lambda: "x must be 2D bfloat16")
        torch._check(out_fp8.shape == x.shape and out_fp8.element_size() == 1, lambda: "out_fp8 [M, K] 8-bit")
        torch._check(out_scale.ndim == 2 and out_scale.dtype == torch.float32, lambda: "out_scale 2D fp32")

    def _fake_w4a8_gemm_1x128(
        act_fp8: torch.Tensor,
        act_scale: torch.Tensor,
        w_fp4: torch.Tensor,
        w_sf: torch.Tensor,
        w_global_scale: torch.Tensor,
        partials: torch.Tensor,
        out: torch.Tensor,
        use_mxf8: bool = False,
    ) -> None:
        torch._check(act_fp8.ndim == 2 and w_fp4.ndim == 2 and out.ndim == 2, lambda: "2D required")
        torch._check(out.dtype == torch.bfloat16, lambda: "out must be bfloat16")
        torch._check(
            out.shape[0] == act_fp8.shape[0] and out.shape[1] == w_fp4.shape[0],
            lambda: "out shape must be [M, N]",
        )

    # ------------------------------------------------------------------
    # Group D: W4A16 Low-Level Mutating Ops
    # ------------------------------------------------------------------
    def _fake_w4a16_gemm(
        x: torch.Tensor,
        w_fp4: torch.Tensor,
        w_sf: torch.Tensor,
        w_global_scale: torch.Tensor,
        partials: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        torch._check(x.ndim == 2 and x.dtype == torch.bfloat16, lambda: "x must be 2D bfloat16")
        torch._check(out.ndim == 2 and out.dtype == torch.bfloat16, lambda: "out must be 2D bfloat16")
        torch._check(
            out.shape[0] == x.shape[0] and out.shape[1] == w_fp4.shape[0],
            lambda: "out shape must be [M, N]",
        )

    def _fake_w4a16_gemm_postnorm_res(
        x: torch.Tensor,
        w_fp4: torch.Tensor,
        w_sf: torch.Tensor,
        w_global_scale: torch.Tensor,
        norm_w: torch.Tensor,
        residual: torch.Tensor,
        eps: float,
        partials: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        torch._check(x.ndim == 2 and x.dtype == torch.bfloat16, lambda: "x must be 2D bfloat16")
        torch._check(
            norm_w.ndim == 1 and norm_w.shape[0] == out.shape[1],
            lambda: "norm_w shape must be [N]",
        )
        torch._check(residual.shape == out.shape and out.dtype == torch.bfloat16, lambda: "bf16 [M, N]")

    # ------------------------------------------------------------------
    # Group E (GPU): DFlash-2 Tree Extractor
    # ------------------------------------------------------------------
    def _fake_extract_dflash_tree(
        anchor_ids: torch.Tensor,
        candidate_ids: Optional[torch.Tensor],
        scores: Optional[torch.Tensor],
        suffix_tokens: torch.Tensor,
        suffix_lens: torch.Tensor,
        prefix_lens: torch.Tensor,
        tau_sel: torch.Tensor,
        spine_thresh: torch.Tensor,
        out_draft_tokens: torch.Tensor,
        out_positions: torch.Tensor,
        out_ret_index: torch.Tensor,
        out_next_token: torch.Tensor,
        out_next_sibling: torch.Tensor,
        out_local_mask: torch.Tensor,
    ) -> None:
        torch._check(anchor_ids.dtype == torch.int64, lambda: "anchor_ids int64")
        torch._check(out_draft_tokens.ndim == 2 and out_draft_tokens.dtype == torch.int64, lambda: "draft [bs, V]")
        torch._check(out_local_mask.ndim == 3 and out_local_mask.dtype == torch.bool, lambda: "mask [bs, V, V]")

    # ------------------------------------------------------------------
    # Group E (CPU): Stage-0 Suffix Matcher Tensor Ops
    # ------------------------------------------------------------------
    def _fake_suffix_store_seed(store_id: int, req_key: int, tokens_cpu: torch.Tensor) -> None:
        torch._check(tokens_cpu.device.type == "cpu", lambda: "tokens_cpu must be on CPU")
        torch._check(not tokens_cpu.is_floating_point(), lambda: "tokens_cpu must be integer tensor")

    def _fake_suffix_store_seed_shadow(
        store_id: int, req_key: int, shadow_tokens_cpu: torch.Tensor
    ) -> None:
        torch._check(
            shadow_tokens_cpu.device.type == "cpu",
            lambda: "shadow_tokens_cpu must be on CPU",
        )
        torch._check(
            not shadow_tokens_cpu.is_floating_point(),
            lambda: "shadow_tokens_cpu must be integer tensor",
        )

    def _fake_suffix_store_configure_markers(
        store_id: int,
        json_open_flat_cpu: torch.Tensor,
        json_open_lens_cpu: torch.Tensor,
        divider_flat_cpu: torch.Tensor,
        divider_lens_cpu: torch.Tensor,
        newline_ids_cpu: torch.Tensor,
        newline_pairs_cpu: torch.Tensor,
    ) -> None:
        for t in (
            json_open_flat_cpu,
            json_open_lens_cpu,
            divider_flat_cpu,
            divider_lens_cpu,
            newline_ids_cpu,
            newline_pairs_cpu,
        ):
            torch._check(t.device.type == "cpu", lambda: "marker tensors must be on CPU")
            torch._check(not t.is_floating_point(), lambda: "marker tensors must be integer")

    def _fake_suffix_store_append(store_id: int, req_key: int, tokens_cpu: torch.Tensor) -> None:
        torch._check(tokens_cpu.device.type == "cpu", lambda: "tokens_cpu must be on CPU")
        torch._check(not tokens_cpu.is_floating_point(), lambda: "tokens_cpu must be integer tensor")

    def _fake_suffix_store_match_batch(
        store_id: int,
        req_keys_cpu: torch.Tensor,
        anchor_ids_cpu: torch.Tensor,
        max_draft: int,
        min_match: int,
        out_cont_tokens: torch.Tensor,
        out_meta: torch.Tensor,
    ) -> None:
        torch._check(req_keys_cpu.device.type == "cpu", lambda: "req_keys_cpu must be on CPU")
        torch._check(anchor_ids_cpu.numel() == req_keys_cpu.numel(), lambda: "anchor_ids length mismatch")
        torch._check(
            out_cont_tokens.ndim == 2
            and out_cont_tokens.shape[0] >= req_keys_cpu.numel()
            and out_cont_tokens.shape[1] >= max_draft
            and out_cont_tokens.dtype == torch.int64,
            lambda: "out_cont_tokens [>=bs, >=max_draft] int64",
        )
        torch._check(
            out_meta.ndim == 2
            and out_meta.shape[0] >= req_keys_cpu.numel()
            and out_meta.shape[1] == 5
            and out_meta.dtype == torch.int32,
            lambda: "out_meta [>=bs, 5] int32",
        )

    def _fake_suffix_store_sync_and_match_batch(
        store_id: int,
        req_keys_cpu: torch.Tensor,
        prev_tokens_cpu: torch.Tensor,
        prev_lens_cpu: torch.Tensor,
        prev_mode_ids_cpu: torch.Tensor,
        prev_match_lens_cpu: torch.Tensor,
        anchor_ids_cpu: torch.Tensor,
        max_draft: int,
        min_match: int,
        out_cont_tokens: torch.Tensor,
        out_meta: torch.Tensor,
    ) -> None:
        bs = req_keys_cpu.numel()
        torch._check(req_keys_cpu.device.type == "cpu", lambda: "req_keys_cpu must be on CPU")
        torch._check(prev_tokens_cpu.ndim == 2 and prev_tokens_cpu.shape[0] >= bs, lambda: "prev_tokens [>=bs, stride]")
        torch._check(
            out_cont_tokens.ndim == 2
            and out_cont_tokens.shape[0] >= bs
            and out_cont_tokens.shape[1] >= max_draft
            and out_cont_tokens.dtype == torch.int64,
            lambda: "out_cont_tokens [>=bs, >=max_draft] int64",
        )
        torch._check(
            out_meta.ndim == 2
            and out_meta.shape[0] >= bs
            and out_meta.shape[1] == 5
            and out_meta.dtype == torch.int32,
            lambda: "out_meta [>=bs, 5] int32",
        )

    # ------------------------------------------------------------------
    # High-Level Functional Composite Ops (SymInt-Safe Shape Inference)
    # ------------------------------------------------------------------
    def _fake_w4a4_linear(
        x: torch.Tensor,
        w_fp4: torch.Tensor,
        w_sf: torch.Tensor,
        alpha: torch.Tensor,
        input_scale_inv: torch.Tensor,
    ) -> torch.Tensor:
        torch._check(x.ndim == 2 and x.dtype == torch.bfloat16, lambda: "x must be 2D bfloat16")
        torch._check(w_fp4.ndim == 2, lambda: "w_fp4 must be 2D [N, K/2]")
        torch._check(w_fp4.shape[1] * 2 == x.shape[1], lambda: "K dimension mismatch")
        return x.new_empty((x.shape[0], w_fp4.shape[0]), dtype=torch.bfloat16)

    def _fake_w4a4_mlp_prenorm(
        x: torch.Tensor,
        gu_w: torch.Tensor,
        gu_sf: torch.Tensor,
        gu_alpha: torch.Tensor,
        gu_in_scale_inv: torch.Tensor,
        dn_w: torch.Tensor,
        dn_sf: torch.Tensor,
        dn_alpha: torch.Tensor,
        dn_in_scale_inv: torch.Tensor,
        residual: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        torch._check(x.ndim == 2 and x.dtype == torch.bfloat16, lambda: "x must be 2D bfloat16")
        torch._check(dn_w.ndim == 2 and dn_w.shape[0] == x.shape[1], lambda: "dn_w [H, I/2]")
        if residual is not None:
            torch._check(residual.shape == x.shape and residual.dtype == torch.bfloat16, lambda: "residual [M, H]")
        return x.new_empty(x.shape, dtype=torch.bfloat16)

    def _fake_w4a4_mlp_postnorm(
        x: torch.Tensor,
        pre_norm_w: torch.Tensor,
        pre_eps: float,
        gu_w: torch.Tensor,
        gu_sf: torch.Tensor,
        gu_alpha: torch.Tensor,
        gu_in_scale_inv: torch.Tensor,
        dn_w: torch.Tensor,
        dn_sf: torch.Tensor,
        dn_alpha: torch.Tensor,
        dn_in_scale_inv: torch.Tensor,
        post_norm_w: torch.Tensor,
        post_eps: float,
    ) -> torch.Tensor:
        torch._check(x.ndim == 2 and x.dtype == torch.bfloat16, lambda: "x must be 2D bfloat16")
        torch._check(pre_norm_w.shape == (x.shape[1],), lambda: "pre_norm_w [H]")
        torch._check(post_norm_w.shape == (x.shape[1],), lambda: "post_norm_w [H]")
        return x.new_empty(x.shape, dtype=torch.bfloat16)

    def _fake_w4a8_linear(
        x: torch.Tensor,
        w_fp4: torch.Tensor,
        w_sf: torch.Tensor,
        w_global_scale: torch.Tensor,
        use_mxf8: bool = False,
    ) -> torch.Tensor:
        torch._check(x.ndim == 2 and x.dtype == torch.bfloat16, lambda: "x must be 2D bfloat16")
        torch._check(w_fp4.ndim == 2 and w_fp4.shape[1] * 2 == x.shape[1], lambda: "w_fp4 [N, K/2]")
        return x.new_empty((x.shape[0], w_fp4.shape[0]), dtype=torch.bfloat16)

    def _fake_w4a16_linear(
        x: torch.Tensor,
        w_fp4: torch.Tensor,
        w_sf: torch.Tensor,
        w_global_scale: torch.Tensor,
    ) -> torch.Tensor:
        torch._check(x.ndim == 2 and x.dtype == torch.bfloat16, lambda: "x must be 2D bfloat16")
        torch._check(w_fp4.ndim == 2 and w_fp4.shape[1] * 2 == x.shape[1], lambda: "w_fp4 [N, K/2]")
        return x.new_empty((x.shape[0], w_fp4.shape[0]), dtype=torch.bfloat16)

    def _fake_w4a16_linear_postnorm_res(
        x: torch.Tensor,
        w_fp4: torch.Tensor,
        w_sf: torch.Tensor,
        w_global_scale: torch.Tensor,
        norm_w: torch.Tensor,
        residual: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        torch._check(x.ndim == 2 and x.dtype == torch.bfloat16, lambda: "x must be 2D bfloat16")
        torch._check(w_fp4.ndim == 2 and w_fp4.shape[1] * 2 == x.shape[1], lambda: "w_fp4 [N, K/2]")
        torch._check(
            residual.shape == (x.shape[0], w_fp4.shape[0]) and residual.dtype == torch.bfloat16,
            lambda: "residual [M, N] bfloat16",
        )
        torch._check(norm_w.shape == (w_fp4.shape[0],), lambda: "norm_w [N]")
        return x.new_empty((x.shape[0], w_fp4.shape[0]), dtype=torch.bfloat16)

    for name, fn in (
        ("fused_rmsnorm_fp4_quant", _fake_fused_rmsnorm_fp4_quant),
        ("bf16_to_fp4_quant", _fake_bf16_to_fp4_quant),
        ("fused_gate_up_swiglu_fp4", _fake_fused_gate_up_swiglu_fp4),
        ("w4a4_gemm", _fake_w4a4_gemm),
        ("w4a4_gemm_res", _fake_w4a4_gemm_res),
        ("w4a4_gemm_postnorm_res", _fake_w4a4_gemm_postnorm_res),
        ("quant_bf16_to_fp8_1x128", _fake_quant_bf16_to_fp8_1x128),
        ("w4a8_gemm_1x128", _fake_w4a8_gemm_1x128),
        ("w4a16_gemm", _fake_w4a16_gemm),
        ("w4a16_gemm_postnorm_res", _fake_w4a16_gemm_postnorm_res),
        ("extract_dflash_tree", _fake_extract_dflash_tree),
        ("suffix_store_seed", _fake_suffix_store_seed),
        ("suffix_store_seed_shadow", _fake_suffix_store_seed_shadow),
        ("suffix_store_configure_markers", _fake_suffix_store_configure_markers),
        ("suffix_store_append", _fake_suffix_store_append),
        ("suffix_store_match_batch", _fake_suffix_store_match_batch),
        ("suffix_store_sync_and_match_batch", _fake_suffix_store_sync_and_match_batch),
        ("w4a4_linear", _fake_w4a4_linear),
        ("w4a4_mlp_prenorm", _fake_w4a4_mlp_prenorm),
        ("w4a4_mlp_postnorm", _fake_w4a4_mlp_postnorm),
        ("w4a8_linear", _fake_w4a8_linear),
        ("w4a16_linear", _fake_w4a16_linear),
        ("w4a16_linear_postnorm_res", _fake_w4a16_linear_postnorm_res),
    ):
        _try_register_fake(name, fn)
