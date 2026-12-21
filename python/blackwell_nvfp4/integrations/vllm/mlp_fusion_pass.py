"""FX Graph Pattern Fusion Pass For Dense NVFP4 W4A4 MLP Under vLLM `torch.compile`.

Matches the 3-op pattern:
    gu = torch.ops.blackwell_nvfp4.w4a4_linear(x, gu_w, gu_sf, gu_alpha, gu_in_scale_inv)
    act = silu_and_mul(gu)
    out = torch.ops.blackwell_nvfp4.w4a4_linear(act, dn_w, dn_sf, dn_alpha, dn_in_scale_inv)
and replaces it with a single `torch.ops.blackwell_nvfp4.w4a4_mlp_prenorm(...)` node,
eliminating intermediate BF16 materialization and re-quantization inside piecewise CUDA graphs.
"""

from __future__ import annotations

import logging
from typing import Any

import torch
from torch import fx

logger = logging.getLogger(__name__)


def _is_w4a4_linear_node(node: fx.Node) -> bool:
    if node.op != "call_function":
        return False
    target = node.target
    ns = getattr(torch.ops, "blackwell_nvfp4", None)
    if ns is None or not hasattr(ns, "w4a4_linear"):
        return False
    return target in (ns.w4a4_linear, ns.w4a4_linear.default)


def _is_silu_and_mul_node(node: fx.Node) -> bool:
    if node.op != "call_function":
        return False
    name = str(node.target)
    return "silu_and_mul" in name


def apply_w4a4_mlp_fusion_pass(graph: fx.Graph) -> int:
    """Rewrite matched `w4a4_linear -> silu_and_mul -> w4a4_linear` subgraphs in-place.

    Returns the number of fused MLP sites rewritten.
    """
    ns = getattr(torch.ops, "blackwell_nvfp4", None)
    if ns is None or not hasattr(ns, "w4a4_mlp_prenorm"):
        return 0

    fused_count = 0
    for dn_node in list(graph.nodes):
        if not _is_w4a4_linear_node(dn_node) or len(dn_node.args) < 5:
            continue
        act_node = dn_node.args[0]
        if not isinstance(act_node, fx.Node) or not _is_silu_and_mul_node(act_node):
            continue
        if len(act_node.users) != 1:
            continue
        if not act_node.args:
            continue
        gu_node = act_node.args[0]
        if not isinstance(gu_node, fx.Node) or not _is_w4a4_linear_node(gu_node):
            continue
        if len(gu_node.users) != 1 or len(gu_node.args) < 5:
            continue

        x_arg, gu_w, gu_sf, gu_alpha, gu_in_scale_inv = gu_node.args[:5]
        _act, dn_w, dn_sf, dn_alpha, dn_in_scale_inv = dn_node.args[:5]

        with graph.inserting_before(dn_node):
            fused = graph.call_function(
                ns.w4a4_mlp_prenorm.default,
                args=(
                    x_arg,
                    gu_w,
                    gu_sf,
                    gu_alpha,
                    gu_in_scale_inv,
                    dn_w,
                    dn_sf,
                    dn_alpha,
                    dn_in_scale_inv,
                    None,
                ),
            )
            fused.meta.update(dn_node.meta)

        dn_node.replace_all_uses_with(fused)
        graph.erase_node(dn_node)
        graph.erase_node(act_node)
        graph.erase_node(gu_node)
        fused_count += 1

    if fused_count > 0:
        graph.lint()
        logger.debug("[blackwell-nvfp4] Fused %d W4A4 MLP subgraphs in FX graph.", fused_count)
    return fused_count


class BlackwellNvFp4MlpFusionPass:
    """Callable FX pass compatible with vLLM `VllmInductorPass` custom post-grad hooks."""

    def __call__(self, graph: fx.Graph, *args: Any, **kwargs: Any) -> None:
        apply_w4a4_mlp_fusion_pass(graph)
