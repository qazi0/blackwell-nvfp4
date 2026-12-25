"""High-level Python operator wrappers over `torch.ops.blackwell_turbo.*`."""

from .suffix import SuffixMatcher

try:
    import torch as _torch  # noqa: F401

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    _HAS_TORCH = False

if _HAS_TORCH:
    from .w4a4 import (
        bf16_to_fp4_dynamic_quant,
        can_run_w4a4_linear,
        can_run_w4a4_mlp_postnorm,
        can_run_w4a4_mlp_prenorm,
        fused_add_rmsnorm_fp4_quant,
        fused_rmsnorm_fp4_quant,
        w4a4_linear,
        w4a4_mlp_postnorm,
        w4a4_mlp_prenorm,
    )
    from .w4a8 import can_run_w4a8_linear, w4a8_linear
    from .w4a16 import (
        can_run_w4a16_linear,
        can_run_w4a16_postnorm_res,
        w4a16_linear,
        w4a16_linear_postnorm_res,
    )
    from .tree import DFlashTreeBuilder, TokenRecyclingTable
    from .vocab_topk import logit_softcap_topk64
    from .cublaslt_nvfp4 import (
        cublaslt_nvfp4_gemm,
        cublaslt_nvfp4_prewarm_shapes,
        swiglu_to_nvfp4_swizzled,
    )
    from .cond_graph import CondWhileRunner
    from .step_controller import PinnedSpecStepController
    from .gdn_tree import gdn_tree_commit, gdn_tree_verify
    from .fp8 import fp8_swapab_gemm
    from .int8 import int8_swapab_gemm
    from .moe_glue import (
        moe_finalize_shared_res_norm,
        moe_prefetch_experts_l2,
        moe_router_topk_shared_permute_quant,
    )
    from .screened_lmhead import csv_decode_lmhead, ec_screen_lmhead
    from .teal import teal_block_mask_and_quant, teal_self_draft_mask, teal_sparse_w4a4_gemm
    from .hadamard_kv import hadamard_kv2v_decode_attn, hadamard_quantize_kv2v

    __all__ = [
        "CondWhileRunner",
        "DFlashTreeBuilder",
        "PinnedSpecStepController",
        "SuffixMatcher",
        "TokenRecyclingTable",
        "bf16_to_fp4_dynamic_quant",
        "can_run_w4a4_linear",
        "can_run_w4a4_mlp_postnorm",
        "can_run_w4a4_mlp_prenorm",
        "can_run_w4a8_linear",
        "can_run_w4a16_linear",
        "can_run_w4a16_postnorm_res",
        "csv_decode_lmhead",
        "cublaslt_nvfp4_gemm",
        "cublaslt_nvfp4_prewarm_shapes",
        "ec_screen_lmhead",
        "fp8_swapab_gemm",
        "fused_add_rmsnorm_fp4_quant",
        "fused_rmsnorm_fp4_quant",
        "gdn_tree_commit",
        "gdn_tree_verify",
        "hadamard_kv2v_decode_attn",
        "hadamard_quantize_kv2v",
        "int8_swapab_gemm",
        "logit_softcap_topk64",
        "moe_finalize_shared_res_norm",
        "moe_prefetch_experts_l2",
        "moe_router_topk_shared_permute_quant",
        "swiglu_to_nvfp4_swizzled",
        "teal_block_mask_and_quant",
        "teal_self_draft_mask",
        "teal_sparse_w4a4_gemm",
        "w4a4_linear",
        "w4a4_mlp_postnorm",
        "w4a4_mlp_prenorm",
        "w4a8_linear",
        "w4a16_linear",
        "w4a16_linear_postnorm_res",
    ]
else:
    __all__ = ["SuffixMatcher"]
