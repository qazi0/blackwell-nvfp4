"""Zero-overlay SGLang `HookRegistry` plugin for SM120a PTX 9.1 NVFP4 Split-KV attention.

Intercepts `TRTLLMHAAttnBackend._run_fixed_q_len_decode` when SGLang runs with
`--kv-cache-dtype nvfp4` on SM120 (Blackwell RTX PRO 6000 / RTX 5090), routing
eligible full-attention decode and speculative verify steps across RoPE and NoPE
models (`head_dim in {128, 256}`, `GQA in 1..16`: Qwen3-32B, Qwen3-14B,
Qwen3.8-27B, Qwen3.6-27B, Qwen3.5-9B, Mistral-128B, Muse-Glimmer-1.5) to our
native PTX 9.1 `cvt.rn.bf16x2.e2m1x2` Split-KV FlashAttention kernel instead of
upstream FlashInfer XQA.

Controlled by environment variables:
  - `BLACKWELL_NVFP4_NVFP4_ATTN=1` (default `1`; set `0` to fall back to stock XQA)
  - `BLACKWELL_NVFP4_BF16_SWA_ATTN=1` (default `1`; exact BF16 SWA verify fast path)
  - `BLACKWELL_NVFP4_NVFP4_ATTN_FP8_TC=0` (default `0`; exact BF16 default)
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import torch

from ...ops.nvfp4_attn import (
    bf16_swa_attn,
    can_run_bf16_swa_attn,
    can_run_nvfp4_nope_attn,
    nvfp4_nope_attn,
    resolve_nvfp4_qk_enabled,
    resolve_spec_custom_mask,
    warmup_nvfp4_attn,
)
from ...workspace import is_sm120_device

logger = logging.getLogger(__name__)
_LOGGED_EVENTS: set[str] = set()


def _log_once(tag: str, msg: str, *args) -> None:
    if tag not in _LOGGED_EVENTS:
        _LOGGED_EVENTS.add(tag)
        logger.info("[blackwell-nvfp4] " + msg, *args)


def _flag(name: str, legacy: str = "", default: str = "1") -> bool:
    val = os.environ.get(name)
    if val is None and legacy:
        val = os.environ.get(legacy)
    if val is None:
        val = default
    return val.strip().lower() in ("1", "true", "yes", "on")


def _scalar_float(val, default: float = 1.0) -> Optional[float]:
    if val is None:
        return default
    if isinstance(val, (int, float)):
        return float(val)
    return None


def _default_causal_masks(backend) -> tuple:
    masks = []
    default_mask = getattr(backend, "_xqa_spec_dec_mask", None)
    if default_mask is not None:
        masks.append(default_mask)
    default_masks = getattr(backend, "_xqa_spec_dec_masks", None)
    if isinstance(default_masks, dict):
        for cached in default_masks.values():
            if cached is not None:
                masks.append(cached)
    return tuple(masks)


def _resolve_custom_mask(
    backend,
    mask: Optional[torch.Tensor],
    bs: int,
    q_len: int,
) -> Optional[torch.Tensor]:
    """Validate and resolve a TRTLLM spec-decode mask for SM120a kernels.

    Delegates to `resolve_spec_custom_mask` (single source of truth): default
    SGLang causal masks drop to `None` (exact built-in causal), valid 3D local
    tree masks pass through sliced to `bs`, and malformed masks raise
    `ValueError` immediately (fail closed) instead of falling back.
    """
    return resolve_spec_custom_mask(
        mask,
        bs=bs,
        q_len=q_len,
        default_causal_masks=_default_causal_masks(backend),
    )


def _overlay_handles_sm120_attn(backend) -> bool:
    """Return True when the SM120 TRTLLMHAAttnBackend overlay itself handles native dispatch.

    Delegating immediately when the overlay is armed guarantees HookRegistry hooks never
    shadow overlay-only paths (such as BLACKWELL_NVFP4_SPARSE_KV=1 with layer_id kwargs,
    Kernel 3B overrides, or FP8 prefill), while keeping zero-overlay stock SGLang hooked.
    """
    return getattr(backend, "_sm120_nvfp4_attn_mod", None) is not None and (
        getattr(backend, "_sm120_overlay_nvfp4_attn", False)
        or hasattr(backend, "_sm120_sparse_kv_enabled")
        or hasattr(backend, "_sm120_nvfp4_attn_nvfp4_qk")
    )


def register_attn_hooks() -> None:
    """Attach `HookRegistry` hooks onto `TRTLLMHAAttnBackend` for SM120 NVFP4 KV."""
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    use_nvfp4_attn = _flag(
        "BLACKWELL_NVFP4_NVFP4_ATTN", "MUSE_TURBO_SM120_NVFP4_ATTN", "1"
    )
    use_bf16_swa_attn = _flag(
        "BLACKWELL_NVFP4_BF16_SWA_ATTN", "MUSE_TURBO_SM120_BF16_SWA_ATTN", "1"
    )
    use_fp8_tc = _flag(
        "BLACKWELL_NVFP4_NVFP4_ATTN_FP8_TC", "MUSE_TURBO_SM120_NVFP4_ATTN_FP8_TC", "0"
    )
    if not (use_nvfp4_attn or use_bf16_swa_attn):
        return

    def _after_trtllm_init(result, self, *args, **kwargs):
        dev = getattr(self, "device", None)
        if dev is None or not getattr(self, "is_xqa_impl", False):
            return result
        try:
            tdev = torch.device(dev)
            if tdev.type == "cuda" and is_sm120_device(tdev):
                if getattr(self, "is_nvfp4_kvcache", False) or use_bf16_swa_attn:
                    armed = warmup_nvfp4_attn(tdev)
                    self._bw_sm120_nvfp4_attn_ok = bool(armed)
                    if armed:
                        _log_once(
                            "sglang_nvfp4_attn_armed",
                            "SGLang TRTLLMHAAttnBackend SM120a PTX 9.1 NVFP4 KV hook armed on %s "
                            "(is_nvfp4_kvcache=%s, fp8_tc=%s).",
                            tdev,
                            bool(getattr(self, "is_nvfp4_kvcache", False)),
                            use_fp8_tc,
                        )
        except Exception as exc:
            self._bw_sm120_nvfp4_attn_ok = False
            logger.debug("[blackwell-nvfp4] Warmup skipped for TRTLLMHAAttnBackend: %s", exc)
        return result

    def _around_run_fixed_q_len_decode(
        original_fn,
        self,
        query: torch.Tensor,
        kv_cache,
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
        *,
        bmm1_scale,
        bmm2_scale,
        window_left: int,
        sinks: Optional[torch.Tensor],
        q_len_per_req: int = 1,
        kv_cache_sf=None,
        out: Optional[torch.Tensor] = None,
        out_dtype: Optional[torch.dtype] = None,
        mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        if _overlay_handles_sm120_attn(self):
            return original_fn(
                self,
                query,
                kv_cache,
                block_tables,
                seq_lens,
                bmm1_scale=bmm1_scale,
                bmm2_scale=bmm2_scale,
                window_left=window_left,
                sinks=sinks,
                q_len_per_req=q_len_per_req,
                kv_cache_sf=kv_cache_sf,
                out=out,
                out_dtype=out_dtype,
                mask=mask,
                **kwargs,
            )
        if (
            getattr(self, "_bw_sm120_nvfp4_attn_ok", False)
            and getattr(self, "is_xqa_impl", False)
            and isinstance(kv_cache, tuple)
            and len(kv_cache) == 2
        ):
            resolved_out_dtype = (
                out_dtype
                if out_dtype is not None
                else (out.dtype if out is not None else getattr(self, "q_data_type", query.dtype))
            )
            b1 = _scalar_float(bmm1_scale)
            b2 = _scalar_float(bmm2_scale)
            if resolved_out_dtype == torch.bfloat16 and b1 is not None and b2 is not None:
                k_c, v_c = kv_cache
                if (
                    use_nvfp4_attn
                    and kv_cache_sf is not None
                    and can_run_nvfp4_nope_attn(
                        query,
                        k_c,
                        v_c,
                        q_len_per_req=q_len_per_req,
                        window_left=window_left,
                        sinks=sinks,
                        kv_layout="HND",
                    )
                ):
                    bs = int(seq_lens.shape[0])
                    mask_slice = _resolve_custom_mask(self, mask, bs, q_len_per_req)
                    head_dim = int(query.shape[2])
                    num_q = int(query.shape[1])
                    num_kv = int(k_c.shape[1])
                    use_nvfp4_qk = resolve_nvfp4_qk_enabled(
                        q_len_per_req, head_dim=head_dim, device=query.device
                    )
                    _log_once(
                        f"sglang_nvfp4_attn_dispatch_{head_dim}_{num_q}_{num_kv}_{q_len_per_req}",
                        "Dispatched torch.ops.blackwell_nvfp4.nvfp4_nope_attn in SGLang "
                        "(D=%d, H_q=%d, H_kv=%d, GQA=%d, q_len=%d, bs=%d, fp8_tc=%s, nvfp4_qk=%s).",
                        head_dim,
                        num_q,
                        num_kv,
                        num_q // num_kv,
                        q_len_per_req,
                        bs,
                        use_fp8_tc,
                        use_nvfp4_qk,
                    )
                    return nvfp4_nope_attn(
                        query,
                        (k_c, v_c),
                        block_tables,
                        seq_lens,
                        kv_cache_sf=kv_cache_sf,
                        q_len_per_req=q_len_per_req,
                        kv_layout="HND",
                        bmm1_scale=b1,
                        bmm2_scale=b2,
                        causal=True,
                        custom_mask=mask_slice,
                        out=out,
                        max_seq_len_hint=0,
                        use_fp8_tc=use_fp8_tc,
                        use_nvfp4_qk=use_nvfp4_qk,
                    )

                if (
                    use_bf16_swa_attn
                    and kv_cache_sf is None
                    and can_run_bf16_swa_attn(
                        query,
                        k_c,
                        v_c,
                        q_len_per_req=q_len_per_req,
                        window_left=window_left,
                        sinks=sinks,
                        kv_layout="HND",
                    )
                ):
                    bs = int(seq_lens.shape[0])
                    mask_slice = _resolve_custom_mask(self, mask, bs, q_len_per_req)
                    _log_once(
                        f"sglang_bf16_swa_dispatch_{q_len_per_req}_{window_left}",
                        "Dispatched torch.ops.blackwell_nvfp4.bf16_swa_attn in SGLang "
                        "(q_len=%d, window_left=%d, bs=%d).",
                        q_len_per_req,
                        window_left,
                        bs,
                    )
                    return bf16_swa_attn(
                        query,
                        (k_c, v_c),
                        block_tables,
                        seq_lens,
                        q_len_per_req=q_len_per_req,
                        window_left=window_left,
                        kv_layout="HND",
                        bmm1_scale=b1,
                        bmm2_scale=b2,
                        causal=True,
                        custom_mask=mask_slice,
                        out=out,
                    )

        return original_fn(
            self,
            query,
            kv_cache,
            block_tables,
            seq_lens,
            bmm1_scale=bmm1_scale,
            bmm2_scale=bmm2_scale,
            window_left=window_left,
            sinks=sinks,
            q_len_per_req=q_len_per_req,
            kv_cache_sf=kv_cache_sf,
            out=out,
            out_dtype=out_dtype,
            mask=mask,
            **kwargs,
        )

    def _around_forward_extend(
        original_fn,
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer,
        forward_batch,
        save_kv_cache: bool = True,
        **kwargs,
    ):
        if _overlay_handles_sm120_attn(self):
            return original_fn(
                self,
                q,
                k,
                v,
                layer,
                forward_batch,
                save_kv_cache=save_kv_cache,
                **kwargs,
            )
        # Stock SGLang's TRTLLMHAAttnBackend._forward_extend_uses_native_fp4 disables
        # native FP4 KV during TARGET_VERIFY / DRAFT_EXTEND_V2 on SM120 (is_xqa_impl=True).
        # Intercept eligible SM120 NVFP4 verify steps BEFORE storing KV so we never
        # double-store on fallback, and route straight to our PTX 9.1 verify kernel.
        if (
            use_nvfp4_attn
            and getattr(self, "_bw_sm120_nvfp4_attn_ok", False)
            and getattr(self, "is_xqa_impl", False)
            and getattr(self, "is_nvfp4_kvcache", False)
            and (
                forward_batch.forward_mode.is_target_verify()
                or forward_batch.forward_mode.is_draft_extend_v2()
            )
            and getattr(self, "q_data_type", None) == torch.bfloat16
            and q.dtype == torch.bfloat16
            and getattr(layer, "sliding_window_size", -1) < 0
            and kwargs.get("sinks", None) is None
        ):
            metadata = getattr(self, "forward_metadata", None)
            q_len = int(getattr(metadata, "max_seq_len_q", 0)) if metadata is not None else 0
            spec_custom_mask = getattr(getattr(forward_batch, "spec_info", None), "custom_mask", None)
            if (
                metadata is not None
                and not getattr(metadata, "is_ragged_verify", False)
                and q_len > 64
                and spec_custom_mask is not None
            ):
                raise RuntimeError(
                    f"SM120 NVFP4 verify does not support custom tree masks at q_len={q_len} (> 64); "
                    "disable Stage-1 tree verification (MUSE_TURBO_STAGE1_TREE=0) or use prefill speculative attention mode."
                )
            if (
                metadata is not None
                and not getattr(metadata, "is_ragged_verify", False)
                and 1 <= q_len <= 64
            ):
                from sglang.srt.layers.attention.trtllm_mha_backend import (
                    KVWriteLoc,
                    is_cp_active,
                    window_write_locs,
                )
                from sglang.srt.layers.radix_attention import AttentionType

                if (
                    getattr(layer, "attn_type", None) == AttentionType.DECODER
                    and not is_cp_active(forward_batch)
                    and not self._should_use_fused_fp8_path(save_kv_cache, k, forward_batch)
                ):
                    kv_cache, kv_cache_sf = self._get_nvfp4_decode_kv_cache(layer)
                    q_3d = q.contiguous().view(-1, layer.tp_q_head_num, layer.head_dim)
                    k_scale, v_scale = self._get_nvfp4_bmm_scales(layer)
                    b1 = _scalar_float(float(k_scale) * float(layer.scaling))
                    b2 = _scalar_float(v_scale)
                    if (
                        isinstance(kv_cache, tuple)
                        and len(kv_cache) == 2
                        and kv_cache_sf is not None
                        and b1 is not None
                        and b2 is not None
                        and can_run_nvfp4_nope_attn(
                            q_3d,
                            kv_cache[0],
                            kv_cache[1],
                            q_len_per_req=q_len,
                            window_left=-1,
                            sinks=None,
                            kv_layout="HND",
                        )
                    ):
                        seq_lens = metadata.cache_seqlens_int32
                        bs = int(seq_lens.shape[0])
                        # Validate custom tree mask BEFORE mutating KV cache so invalid/1D
                        # Eagle masks fail closed cleanly instead of corrupting attention.
                        mask_slice = (
                            _resolve_custom_mask(self, spec_custom_mask, bs, q_len)
                            if spec_custom_mask is not None
                            else None
                        )
                        if save_kv_cache and k is not None:
                            self.kv_layers.layer(layer.layer_id).store(
                                layer,
                                KVWriteLoc.for_batch(
                                    forward_batch,
                                    window_locs=window_write_locs(
                                        self.runner_ids, metadata.swa_out_cache_loc
                                    ),
                                ),
                                k,
                                v,
                                *self._kv_write_scales(layer),
                            )
                        page_table = self._get_layer_page_table(layer, forward_batch)
                        head_dim = int(q_3d.shape[2])
                        num_q = int(q_3d.shape[1])
                        num_kv = int(kv_cache[0].shape[1])
                        use_nvfp4_qk = resolve_nvfp4_qk_enabled(
                            q_len, head_dim=head_dim, device=q_3d.device
                        )
                        _log_once(
                            f"sglang_nvfp4_verify_dispatch_{head_dim}_{num_q}_{num_kv}_{q_len}",
                            "Dispatched torch.ops.blackwell_nvfp4.nvfp4_nope_attn in SGLang verify "
                            "(D=%d, H_q=%d, H_kv=%d, GQA=%d, q_len=%d, bs=%d, fp8_tc=%s, nvfp4_qk=%s).",
                            head_dim,
                            num_q,
                            num_kv,
                            num_q // num_kv,
                            q_len,
                            bs,
                            use_fp8_tc,
                            use_nvfp4_qk,
                        )
                        o = nvfp4_nope_attn(
                            q_3d,
                            kv_cache,
                            page_table,
                            seq_lens,
                            kv_cache_sf=kv_cache_sf,
                            q_len_per_req=q_len,
                            kv_layout="HND",
                            bmm1_scale=b1,
                            bmm2_scale=b2,
                            causal=True,
                            custom_mask=mask_slice,
                            max_seq_len_hint=0,
                            use_fp8_tc=use_fp8_tc,
                            use_nvfp4_qk=use_nvfp4_qk,
                        )
                        return o.view(-1, layer.tp_q_head_num * layer.head_dim)

        return original_fn(
            self,
            q,
            k,
            v,
            layer,
            forward_batch,
            save_kv_cache=save_kv_cache,
            **kwargs,
        )

    HookRegistry.register(
        "sglang.srt.layers.attention.trtllm_mha_backend.TRTLLMHAAttnBackend.__init__",
        _after_trtllm_init,
        HookType.AFTER,
    )
    HookRegistry.register(
        "sglang.srt.layers.attention.trtllm_mha_backend.TRTLLMHAAttnBackend._run_fixed_q_len_decode",
        _around_run_fixed_q_len_decode,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.layers.attention.trtllm_mha_backend.TRTLLMHAAttnBackend.forward_extend",
        _around_forward_extend,
        HookType.AROUND,
    )
