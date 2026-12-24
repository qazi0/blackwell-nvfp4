"""Zero-overlay SGLang `HookRegistry` plugin for SM120a PTX 9.1 NVFP4 Split-KV & FP8 Prefill attention.

Intercepts:
  1. `TRTLLMHAAttnBackend._run_fixed_q_len_decode` and `.forward_extend` when SGLang runs
     with `--kv-cache-dtype nvfp4` on SM120 (Blackwell RTX PRO 6000 / RTX 5090), routing
     eligible full-attention decode and speculative verify steps across RoPE and NoPE
     models (`head_dim in {128, 256}`, `GQA in 1..16`) to our native PTX 9.1
     `cvt.rn.bf16x2.e2m1x2` Split-KV FlashAttention kernel instead of upstream FlashInfer XQA.
  2. `FlashInferAttnBackend.forward_extend` and `TRTLLMHAAttnBackend.forward_extend` for
     `head_dim == 128` BF16 KV causal prefill (both global and SWA layers, ragged and
     paged / radix-prefix) when `BLACKWELL_NVFP4_FP8_PREFILL=1`.

Controlled by environment variables:
  - `BLACKWELL_NVFP4_NVFP4_ATTN=1` (default `1`; set `0` to fall back to stock XQA)
  - `BLACKWELL_NVFP4_BF16_SWA_ATTN=1` (default `1`; exact BF16 SWA verify fast path)
  - `BLACKWELL_NVFP4_NVFP4_ATTN_FP8_TC=0` (default `0`; exact BF16 default)
  - `BLACKWELL_NVFP4_FP8_PREFILL=0` (default `0`; opt-in `1` for zero-overlay FP8 prefill)
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import torch

from ...ops.nvfp4_attn import (
    bf16_swa_attn,
    can_run_bf16_swa_attn,
    can_run_fp8_prefill_attn,
    can_run_nvfp4_nope_attn,
    fp8_prefill_attn,
    fp8_prefill_reject_reason,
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


def _has_native_op(op_name: str) -> bool:
    ns = getattr(getattr(torch, "ops", None), "blackwell_nvfp4", None)
    return ns is not None and hasattr(ns, op_name)


def _fp8_prefill_min_len() -> int:
    raw = os.environ.get("BLACKWELL_NVFP4_FP8_PREFILL_MIN_LEN", "512")
    try:
        return max(128, int(raw))
    except ValueError:
        return 512


def _resolve_backend_device(backend, args: tuple, kwargs: dict):
    """Resolve backend CUDA device safely even when backend does not set `self.device`."""
    dev = getattr(backend, "device", None)
    if dev is None and args:
        dev = getattr(args[0], "device", None)
    if dev is None and "model_runner" in kwargs:
        dev = getattr(kwargs["model_runner"], "device", None)
    if dev is None:
        kv_pool = getattr(backend, "token_to_kv_pool", None)
        dev = getattr(kv_pool, "device", None)
    if dev is None:
        qo = getattr(backend, "qo_indptr", None)
        if isinstance(qo, (list, tuple)) and len(qo) > 0:
            dev = getattr(qo[0], "device", None)
    return dev


def _overlay_handles_sm120_fp8_prefill(backend) -> bool:
    """Return True when the SM120 FlashInfer/TRTLLM overlay itself handles FP8 prefill."""
    return bool(
        getattr(backend, "_sm120_fp8_prefill_enabled", False)
        or hasattr(backend, "_prepare_sm120_paged_fp8_prefill")
    )


def _extract_host_prefill_lens(forward_batch, q_len_fallback: int) -> tuple[int, int]:
    """Derive `(max_q_len, max_kv_len)` strictly from host metadata (zero GPU syncs)."""
    ext_lens_cpu = getattr(forward_batch, "extend_seq_lens_cpu", None)
    if ext_lens_cpu is not None and len(ext_lens_cpu) > 0:
        max_q_len = max((int(x) for x in ext_lens_cpu), default=0)
    else:
        max_q_len = int(q_len_fallback)

    seq_lens_cpu = getattr(forward_batch, "seq_lens_cpu", None)
    if isinstance(seq_lens_cpu, torch.Tensor):
        seq_vals = seq_lens_cpu.tolist() if seq_lens_cpu.device.type == "cpu" else ()
    else:
        seq_vals = seq_lens_cpu if seq_lens_cpu is not None else ()
    max_kv_len = max((int(x) for x in seq_vals), default=0)
    if max_kv_len <= 0 and ext_lens_cpu is not None and len(ext_lens_cpu) > 0:
        ext_pre_cpu = getattr(forward_batch, "extend_prefix_lens_cpu", None)
        if ext_pre_cpu is not None and len(ext_pre_cpu) == len(ext_lens_cpu):
            max_kv_len = max(
                (int(pre) + int(ext) for pre, ext in zip(ext_pre_cpu, ext_lens_cpu)),
                default=0,
            )
        else:
            max_kv_len = max((int(ext) for ext in ext_lens_cpu), default=0)
    return max_q_len, max_kv_len


def _resolve_cu_seqlens_q(
    backend,
    forward_batch,
    q_device: torch.device,
    bs: int,
    wrapper_idx: int,
) -> Optional[torch.Tensor]:
    qo_indptr = getattr(backend, "qo_indptr", None)
    if (
        qo_indptr is not None
        and wrapper_idx < len(qo_indptr)
        and qo_indptr[wrapper_idx].shape[0] >= bs + 1
        and qo_indptr[wrapper_idx].device == q_device
    ):
        return qo_indptr[wrapper_idx][: bs + 1]
    ext_lens = getattr(forward_batch, "extend_seq_lens", None)
    if isinstance(ext_lens, torch.Tensor) and int(ext_lens.shape[0]) == bs:
        ext_i32 = ext_lens.to(torch.int32)
        cu_q = torch.zeros((bs + 1,), dtype=torch.int32, device=q_device)
        cu_q[1:] = torch.cumsum(ext_i32, dim=0)
        return cu_q
    return None


def _can_store_flashinfer_kv(backend, layer, forward_batch) -> bool:
    if hasattr(backend, "kv_layers") and hasattr(backend, "_kv_write_scales"):
        return True
    if (
        int(getattr(layer, "sliding_window_size", -1)) < 0
        and getattr(forward_batch, "out_cache_loc", None) is not None
        and hasattr(getattr(forward_batch, "token_to_kv_pool", None), "set_kv_buffer")
    ):
        return True
    return False


def _store_flashinfer_kv(backend, layer, forward_batch, metadata, k, v) -> bool:
    if hasattr(backend, "kv_layers") and hasattr(backend, "_kv_write_scales"):
        try:
            from sglang.srt.layers.attention.flashinfer_backend import (
                KVWriteLoc,
                window_write_locs,
            )

            write_loc = KVWriteLoc.for_layer(
                forward_batch,
                layer,
                window_locs=window_write_locs(
                    getattr(backend, "runner_ids", None),
                    getattr(metadata, "swa_out_cache_loc", None),
                ),
            )
            backend.kv_layers.layer(layer.layer_id).store(
                layer,
                write_loc,
                k,
                v,
                *backend._kv_write_scales(layer),
            )
            return True
        except Exception as exc:
            logger.debug("[blackwell-nvfp4] FlashInfer kv_layers.store unavailable: %s", exc)
            return False
    if (
        int(getattr(layer, "sliding_window_size", -1)) < 0
        and getattr(forward_batch, "out_cache_loc", None) is not None
        and hasattr(getattr(forward_batch, "token_to_kv_pool", None), "set_kv_buffer")
    ):
        forward_batch.token_to_kv_pool.set_kv_buffer(
            layer,
            forward_batch.out_cache_loc,
            k,
            v,
            getattr(layer, "k_scale", None),
            getattr(layer, "v_scale", None),
        )
        return True
    return False


def _detect_kv_is_hnd(
    pool,
    k_p: torch.Tensor,
    layer,
    page_size: int,
    *,
    default_hnd: bool = False,
) -> bool:
    """Detect whether paged KV cache tensor `k_p` uses HND or NHD layout."""
    if isinstance(k_p, torch.Tensor) and k_p.ndim == 3:
        return False
    kv_layout_attr = str(getattr(pool, "kv_layout", "") or "").upper()
    if kv_layout_attr == "HND" or getattr(pool, "use_hnd", False):
        return True
    if kv_layout_attr == "NHD":
        return False
    if isinstance(k_p, torch.Tensor) and k_p.ndim == 4:
        h_kv = int(getattr(layer, "tp_k_head_num", 0) or 0)
        if int(k_p.shape[1]) == h_kv and int(k_p.shape[2]) == page_size and h_kv != page_size:
            return True
        if int(k_p.shape[1]) == page_size and int(k_p.shape[2]) == h_kv:
            return False
        return default_hnd
    return False


def _build_flashinfer_paged_bt(
    backend,
    layer,
    forward_batch,
    max_kv_len: int,
    bs: int,
) -> tuple[Optional[torch.Tensor], bool, Optional[str]]:
    """Build sliced `[B, max_kv_pages]` int32 page table for global or SWA BF16 KV pools.

    Returns `(block_table, used_swa_mapping, reject_reason)`.
    Supports both unified `runner_ids.read_table(...)` and `req_to_token_pool`
    (checking `forward_batch.req_to_token_pool` first, then `backend.req_to_token_pool`
    where SGLang's `FlashInferAttnBackend` stores it). Preserves `-1` evicted SWA
    sentinels rather than clamping them to slot 0 so `sm120_fp8_prefill_attn` skips
    out-of-window prefix tiles cleanly.
    """
    page_size = max(1, int(getattr(backend, "page_size", 1) or 1))
    max_kv_pages = max(1, (max_kv_len + page_size - 1) // page_size)
    pool = getattr(backend, "token_to_kv_pool", None)
    window_left = int(getattr(layer, "sliding_window_size", -1))
    use_swa_pool = window_left >= 0 and bool(
        getattr(backend, "use_sliding_window_kv_pool", False)
        or getattr(pool, "full_to_swa_index_mapping", None) is not None
    )

    runner_ids = getattr(backend, "runner_ids", None)
    if (
        runner_ids is not None
        and hasattr(runner_ids, "read_table")
        and getattr(forward_batch, "iteration_ids", None) is not None
        and (
            getattr(runner_ids, "reads_are_translated", False)
            or getattr(runner_ids, "is_translating", False)
        )
    ):
        try:
            try:
                from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
            except Exception:
                from sglang.srt.layers.attention.flashinfer_backend import IdSpaceKind

            read_kind = IdSpaceKind.SLIDING_WINDOW if use_swa_pool else IdSpaceKind.FULL
            kv_view = runner_ids.read_table(
                forward_batch.iteration_ids, kind=read_kind, rows=bs
            )
            table = getattr(kv_view, "ids", None)
            if (
                getattr(kv_view, "is_translated", True)
                and isinstance(table, torch.Tensor)
                and table.ndim == 2
                and int(table.shape[0]) >= bs
                and int(table.shape[1]) >= max_kv_pages
            ):
                return table[:bs, :max_kv_pages].to(torch.int32).contiguous(), use_swa_pool, None
        except Exception as exc:
            logger.debug("[blackwell-nvfp4] runner_ids.read_table fallback: %s", exc)

    req_pool = getattr(backend, "req_to_token_pool", None)
    if req_pool is None:
        req_pool = getattr(forward_batch, "req_to_token_pool", None)
    req_idx = getattr(forward_batch, "req_pool_indices", None)
    if req_pool is None or not isinstance(req_idx, torch.Tensor) or int(req_idx.shape[0]) < bs:
        return None, False, "missing_req_to_token_pool_or_indices"
    req_to_tok_all = getattr(req_pool, "req_to_token", None)
    if not isinstance(req_to_tok_all, torch.Tensor) or req_to_tok_all.ndim != 2:
        return None, False, "invalid_req_to_token_tensor"

    max_kv_cols = min(int(req_to_tok_all.shape[1]), max_kv_pages * page_size)
    req_tok = req_to_tok_all[req_idx[:bs], :max_kv_cols]
    full_slots = req_tok if page_size == 1 else req_tok[:, ::page_size]

    if use_swa_pool:
        mapping = getattr(pool, "full_to_swa_index_mapping", None)
        if mapping is None:
            swa_pool = getattr(backend, "_swa_kv_pool", None)
            mapping = getattr(swa_pool, "full_to_swa_index_mapping", None)
        if not (isinstance(mapping, torch.Tensor) and mapping.ndim == 1):
            return None, False, "missing_full_to_swa_mapping"
        map_len = int(mapping.shape[0])
        if map_len <= 0:
            return None, False, "empty_full_to_swa_mapping"
        full_i64 = full_slots.to(torch.int64)
        valid_full = (full_i64 >= 0) & (full_i64 < map_len)
        safe_idx = full_i64.clamp(0, map_len - 1)
        neg_one = torch.full_like(full_i64, -1)
        swa_slots = torch.where(valid_full, mapping[safe_idx].to(torch.int64), neg_one)
        if page_size == 1:
            return swa_slots.to(torch.int32).contiguous(), True, None
        bt = torch.where(
            swa_slots >= 0,
            torch.div(swa_slots, page_size, rounding_mode="floor"),
            neg_one,
        ).to(torch.int32).contiguous()
        return bt, True, None

    if page_size == 1:
        return full_slots.to(torch.int32).contiguous(), False, None
    neg_one_full = torch.full_like(full_slots, -1)
    bt_full = torch.where(
        full_slots >= 0,
        torch.div(full_slots, page_size, rounding_mode="floor"),
        neg_one_full,
    ).to(torch.int32).contiguous()
    return bt_full, False, None


def _register_optional_hook(hook_registry, target: str, fn, hook_type) -> None:
    try:
        hook_registry.register(target, fn, hook_type, required=False)
    except TypeError:
        hook_registry.register(target, fn, hook_type)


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
    """Attach `HookRegistry` hooks onto SGLang attention backends for SM120 NVFP4 KV & FP8 prefill."""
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
    use_fp8_prefill = _flag("BLACKWELL_NVFP4_FP8_PREFILL", "", "0")
    fp8_prefill_min_len = _fp8_prefill_min_len()
    if not (use_nvfp4_attn or use_bf16_swa_attn or use_fp8_prefill):
        return

    def _after_trtllm_init(result, self, *args, **kwargs):
        dev = _resolve_backend_device(self, args, kwargs)
        if dev is None:
            return result
        try:
            tdev = torch.device(dev)
            if tdev.type == "cuda" and is_sm120_device(tdev):
                if getattr(self, "is_xqa_impl", False) and (
                    getattr(self, "is_nvfp4_kvcache", False) or use_bf16_swa_attn
                ):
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
                if use_fp8_prefill and _has_native_op("fp8_prefill_attn"):
                    armed_fp8 = warmup_nvfp4_attn(tdev)
                    self._bw_sm120_fp8_prefill_ok = bool(armed_fp8)
                    if armed_fp8:
                        _log_once(
                            "sglang_trtllm_fp8_prefill_armed",
                            "SGLang TRTLLMHAAttnBackend zero-overlay SM120a FP8 prefill hook armed on %s "
                            "(min_len=%d).",
                            tdev,
                            fp8_prefill_min_len,
                        )
        except Exception as exc:
            self._bw_sm120_nvfp4_attn_ok = False
            self._bw_sm120_fp8_prefill_ok = False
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
                    and window_left >= 0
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

        # Zero-overlay SM120a FP8 prefill on TRTLLMHAAttnBackend (BF16 KV, head_dim == 128,
        # global and SWA layers) when BLACKWELL_NVFP4_FP8_PREFILL=1.
        if (
            use_fp8_prefill
            and not _overlay_handles_sm120_fp8_prefill(self)
            and getattr(self, "_bw_sm120_fp8_prefill_ok", False)
            and not getattr(self, "is_nvfp4_kvcache", False)
            and not (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
            and not forward_batch.forward_mode.is_target_verify()
            and not forward_batch.forward_mode.is_draft_extend_v2()
            and not (
                hasattr(forward_batch.forward_mode, "is_dllm_extend")
                and forward_batch.forward_mode.is_dllm_extend()
            )
            and q.dtype == torch.bfloat16
            and int(getattr(layer, "head_dim", 0)) == 128
            and getattr(layer, "sinks", None) is None
            and kwargs.get("sinks", None) is None
            and float(getattr(layer, "logit_cap", 0.0) or 0.0) == 0.0
            and not getattr(layer, "is_cross_attention", False)
        ):
            metadata = getattr(self, "forward_metadata", None)
            if metadata is not None:
                try:
                    from sglang.srt.layers.attention.trtllm_mha_backend import (
                        KVWriteLoc,
                        is_cp_active,
                        window_write_locs,
                    )
                    from sglang.srt.layers.radix_attention import AttentionType
                except Exception:
                    is_cp_active = None  # type: ignore[assignment]
                    AttentionType = None  # type: ignore[assignment]
                if (
                    is_cp_active is not None
                    and AttentionType is not None
                    and getattr(layer, "attn_type", None) != AttentionType.ENCODER_ONLY
                    and not is_cp_active(forward_batch)
                    and hasattr(self, "kv_layers")
                    and hasattr(self, "_get_layer_page_table")
                ):
                    kv_cache = self.kv_layers.read(layer.layer_id).kv()
                    if isinstance(kv_cache, tuple) and len(kv_cache) == 2:
                        k_p, v_p = kv_cache
                        pool = getattr(self, "token_to_kv_pool", None)
                        page_size = max(1, int(getattr(self, "page_size", 1) or 1))
                        kv_is_hnd = _detect_kv_is_hnd(
                            pool, k_p, layer, page_size, default_hnd=True
                        )
                        if (
                            not kv_is_hnd
                            and isinstance(k_p, torch.Tensor)
                            and isinstance(v_p, torch.Tensor)
                            and k_p.ndim == 3
                            and v_p.ndim == 3
                            and (k_p.shape[0] % page_size) == 0
                        ):
                            k_p = k_p.view(-1, page_size, layer.tp_k_head_num, layer.head_dim)
                            v_p = v_p.view(-1, page_size, layer.tp_v_head_num, layer.head_dim)
                        q_3d = q.contiguous().view(-1, layer.tp_q_head_num, layer.head_dim)
                        max_q_len, max_kv_len = _extract_host_prefill_lens(
                            forward_batch, int(getattr(metadata, "max_seq_len_q", q_3d.shape[0]))
                        )
                        cu_q = getattr(metadata, "cu_seqlens_q", None)
                        cache_sl = getattr(metadata, "cache_seqlens_int32", None)
                        if (
                            max_kv_len > 0
                            and isinstance(cu_q, torch.Tensor)
                            and isinstance(cache_sl, torch.Tensor)
                            and can_run_fp8_prefill_attn(
                                q_3d,
                                k_p,
                                v_p,
                                max_q_len=max_q_len,
                                min_extend_len=fp8_prefill_min_len,
                                sinks=None,
                                kv_layout="HND" if kv_is_hnd else "NHD",
                                is_paged=True,
                            )
                        ):
                            if save_kv_cache and k is not None and v is not None:
                                self.kv_layers.layer(layer.layer_id).store(
                                    layer,
                                    KVWriteLoc.for_layer(
                                        forward_batch,
                                        layer,
                                        window_locs=window_write_locs(
                                            getattr(self, "runner_ids", None),
                                            getattr(metadata, "swa_out_cache_loc", None),
                                        ),
                                    ),
                                    k,
                                    v,
                                    *self._kv_write_scales(layer),
                                )
                            page_table = self._get_layer_page_table(layer, forward_batch)
                            max_kv_pages = min(
                                int(page_table.shape[1]),
                                max(1, (max_kv_len + page_size - 1) // page_size),
                            )
                            bt_p = (
                                page_table[:, :max_kv_pages].contiguous()
                                if max_kv_pages < int(page_table.shape[1])
                                else page_table
                            )
                            window_left = int(getattr(layer, "sliding_window_size", -1))
                            _log_once(
                                f"sglang_trtllm_fp8_prefill_{'swa' if window_left >= 0 else 'global'}",
                                "Dispatched zero-overlay SM120a fp8_prefill_attn on TRTLLMHAAttnBackend "
                                "(window_left=%d, max_q_len=%d, max_kv_len=%d, layout=%s).",
                                window_left,
                                max_q_len,
                                max_kv_len,
                                "HND" if kv_is_hnd else "NHD",
                            )
                            o = fp8_prefill_attn(
                                q_3d,
                                k_p,
                                v_p,
                                cu_q,
                                cache_sl,
                                max_q_len=max_q_len,
                                block_tables=bt_p,
                                kv_layout="HND" if kv_is_hnd else "NHD",
                                window_left=window_left,
                                sm_scale=float(layer.scaling),
                                causal=True,
                                use_smooth_k=True,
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

    # Zero-overlay FlashInferAttnBackend FP8 prefill hooks (registered ONLY when
    # BLACKWELL_NVFP4_FP8_PREFILL=1 so default-OFF models incur literally zero overhead).
    if use_fp8_prefill:
        def _after_flashinfer_init(result, self, *args, **kwargs):
            if _overlay_handles_sm120_fp8_prefill(self):
                return result
            dev = _resolve_backend_device(self, args, kwargs)
            if dev is None:
                return result
            try:
                tdev = torch.device(dev)
                if tdev.type == "cuda" and is_sm120_device(tdev) and _has_native_op("fp8_prefill_attn"):
                    armed = warmup_nvfp4_attn(tdev)
                    self._bw_sm120_fp8_prefill_ok = bool(armed)
                    if armed:
                        _log_once(
                            "sglang_flashinfer_fp8_prefill_armed",
                            "SGLang FlashInferAttnBackend zero-overlay SM120a FP8 prefill hook armed on %s "
                            "(min_len=%d, global+SWA).",
                            tdev,
                            fp8_prefill_min_len,
                        )
            except Exception as exc:
                self._bw_sm120_fp8_prefill_ok = False
                logger.debug("[blackwell-nvfp4] Warmup skipped for FlashInferAttnBackend: %s", exc)
            return result

        def _around_flashinfer_forward_extend(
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
            if (
                _overlay_handles_sm120_fp8_prefill(self)
                or not getattr(self, "_bw_sm120_fp8_prefill_ok", False)
                or (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
                or q.dtype != torch.bfloat16
                or int(getattr(layer, "head_dim", 0)) != 128
                or getattr(layer, "sinks", None) is not None
                or float(getattr(layer, "logit_cap", 0.0) or 0.0) != 0.0
                or getattr(layer, "is_cross_attention", False)
            ):
                return original_fn(
                    self, q, k, v, layer, forward_batch, save_kv_cache=save_kv_cache, **kwargs
                )

            fmode = getattr(forward_batch, "forward_mode", None)
            if (
                fmode is None
                or fmode.is_target_verify()
                or (hasattr(fmode, "is_draft_extend_v2") and fmode.is_draft_extend_v2())
                or (hasattr(fmode, "is_dllm_extend") and fmode.is_dllm_extend())
            ):
                return original_fn(
                    self, q, k, v, layer, forward_batch, save_kv_cache=save_kv_cache, **kwargs
                )

            metadata = getattr(self, "forward_metadata", None)
            if metadata is None or getattr(metadata, "cp_wrapper", None) is not None:
                return original_fn(
                    self, q, k, v, layer, forward_batch, save_kv_cache=save_kv_cache, **kwargs
                )
            multi_item = getattr(metadata, "multi_item_params", None)
            if multi_item is not None and multi_item.is_enabled():
                return original_fn(
                    self, q, k, v, layer, forward_batch, save_kv_cache=save_kv_cache, **kwargs
                )
            try:
                from sglang.srt.layers.radix_attention import AttentionType

                if getattr(layer, "attn_type", None) == AttentionType.ENCODER_ONLY:
                    return original_fn(
                        self, q, k, v, layer, forward_batch, save_kv_cache=save_kv_cache, **kwargs
                    )
            except Exception:
                pass

            window_left = int(getattr(layer, "sliding_window_size", -1))
            use_ragged = bool(getattr(metadata, "use_ragged", False))
            extend_no_prefix = bool(getattr(metadata, "extend_no_prefix", False))
            wrapper_idx = self._get_wrapper_idx(layer) if hasattr(self, "_get_wrapper_idx") else 0
            q_3d = q.contiguous().view(-1, layer.tp_q_head_num, layer.head_dim)
            max_q_len, max_kv_len = _extract_host_prefill_lens(forward_batch, int(q_3d.shape[0]))

            # Path 1: Ragged extend_no_prefix=True (chunk 0 / uncached prefill, global AND SWA).
            # Consumes BF16 q_3d/k_3d/v_3d directly (zero page table translation needed).
            if (
                use_ragged
                and extend_no_prefix
                and k is not None
                and v is not None
                and ((not save_kv_cache) or _can_store_flashinfer_kv(self, layer, forward_batch))
            ):
                k_3d = k.view(-1, layer.tp_k_head_num, layer.head_dim)
                v_3d = v.view(-1, layer.tp_v_head_num, layer.head_dim)
                ext_lens = getattr(forward_batch, "extend_seq_lens", None)
                if not isinstance(ext_lens, torch.Tensor):
                    ext_lens = getattr(forward_batch, "seq_lens", None)
                bs_ext = int(ext_lens.shape[0]) if isinstance(ext_lens, torch.Tensor) else 0
                cu_q = (
                    _resolve_cu_seqlens_q(self, forward_batch, q_3d.device, bs_ext, wrapper_idx)
                    if bs_ext > 0
                    else None
                )
                if cu_q is not None and can_run_fp8_prefill_attn(
                    q_3d,
                    k_3d,
                    v_3d,
                    max_q_len=max_q_len,
                    min_extend_len=fp8_prefill_min_len,
                    sinks=None,
                    is_paged=False,
                ):
                    _log_once(
                        f"sglang_fi_fp8_prefill_ragged_{'swa' if window_left >= 0 else 'global'}",
                        "Dispatched zero-overlay SM120a ragged fp8_prefill_attn on FlashInferAttnBackend "
                        "(window_left=%d, max_q_len=%d, bs=%d).",
                        window_left,
                        max_q_len,
                        bs_ext,
                    )
                    o = fp8_prefill_attn(
                        q_3d,
                        k_3d,
                        v_3d,
                        cu_q,
                        cu_q,
                        max_q_len=max_q_len,
                        window_left=window_left,
                        sm_scale=float(layer.scaling),
                        causal=True,
                        use_smooth_k=True,
                    )
                    if save_kv_cache and not _store_flashinfer_kv(
                        self, layer, forward_batch, metadata, k, v
                    ):
                        return original_fn(
                            self, q, k, v, layer, forward_batch, save_kv_cache=save_kv_cache, **kwargs
                        )
                    return o.view(-1, layer.tp_q_head_num * layer.head_dim)
                if max_q_len >= fp8_prefill_min_len:
                    reason = (
                        "missing_cu_seqlens_q"
                        if cu_q is None
                        else (
                            fp8_prefill_reject_reason(
                                q_3d,
                                k_3d,
                                v_3d,
                                max_q_len=max_q_len,
                                min_extend_len=fp8_prefill_min_len,
                                sinks=None,
                                is_paged=False,
                            )
                            or "can_run_false"
                        )
                    )
                    _log_once(
                        f"sglang_fi_fp8_prefill_skip_ragged_{reason}",
                        "Zero-overlay FlashInfer ragged fp8_prefill_attn skipped (%s; window_left=%d, max_q_len=%d).",
                        reason,
                        window_left,
                        max_q_len,
                    )

            # Path 2: Single-pass causal paged FP8 prefill (not use_ragged OR radix-prefix /
            # chunked-prefill extend_no_prefix=False) on BF16 KV pools (global AND SWA).
            pool = getattr(self, "token_to_kv_pool", None)
            hybrid_bf16_swa = bool(
                getattr(pool, "hybrid_nvfp4_full_bf16_swa", False) and window_left >= 0
            )
            dequant_ws = bool(getattr(self, "prefill_uses_dequant_workspace", False)) and not hybrid_bf16_swa
            if (
                not dequant_ws
                and max_kv_len > 0
                and getattr(forward_batch, "seq_lens", None) is not None
                and (
                    (not save_kv_cache)
                    or k is None
                    or (v is not None and _can_store_flashinfer_kv(self, layer, forward_batch))
                )
            ):
                kv_cache = None
                if hasattr(self, "kv_layers"):
                    kv_cache = self.kv_layers.read(layer.layer_id).kv()
                elif pool is not None and hasattr(pool, "get_kv_buffer"):
                    kv_cache = pool.get_kv_buffer(layer.layer_id)
                if isinstance(kv_cache, tuple) and len(kv_cache) == 2:
                    k_p, v_p = kv_cache
                    page_size = max(1, int(getattr(self, "page_size", 1) or 1))
                    kv_is_hnd = _detect_kv_is_hnd(
                        pool, k_p, layer, page_size, default_hnd=False
                    )
                    if (
                        not kv_is_hnd
                        and isinstance(k_p, torch.Tensor)
                        and isinstance(v_p, torch.Tensor)
                        and k_p.ndim == 3
                        and v_p.ndim == 3
                        and (k_p.shape[0] % page_size) == 0
                    ):
                        k_p = k_p.view(-1, page_size, layer.tp_k_head_num, layer.head_dim)
                        v_p = v_p.view(-1, page_size, layer.tp_v_head_num, layer.head_dim)

                    bs_p = int(forward_batch.seq_lens.shape[0])
                    cu_q_p = _resolve_cu_seqlens_q(
                        self, forward_batch, q_3d.device, bs_p, wrapper_idx
                    )
                    if cu_q_p is not None and can_run_fp8_prefill_attn(
                        q_3d,
                        k_p,
                        v_p,
                        max_q_len=max_q_len,
                        min_extend_len=fp8_prefill_min_len,
                        sinks=None,
                        kv_layout="HND" if kv_is_hnd else "NHD",
                        is_paged=True,
                    ):
                        bt_p, used_swa_map, bt_reason = _build_flashinfer_paged_bt(
                            self, layer, forward_batch, max_kv_len, bs_p
                        )
                        if bt_p is not None:
                            if save_kv_cache and k is not None and v is not None:
                                if not _store_flashinfer_kv(self, layer, forward_batch, metadata, k, v):
                                    return original_fn(
                                        self, q, k, v, layer, forward_batch, save_kv_cache=save_kv_cache, **kwargs
                                    )
                            _log_once(
                                f"sglang_fi_fp8_prefill_paged_{'swa' if window_left >= 0 else 'global'}",
                                "Dispatched zero-overlay SM120a paged fp8_prefill_attn on FlashInferAttnBackend "
                                "(window_left=%d, max_q_len=%d, max_kv_len=%d, layout=%s, swa_map=%s).",
                                window_left,
                                max_q_len,
                                max_kv_len,
                                "HND" if kv_is_hnd else "NHD",
                                used_swa_map,
                            )
                            o = fp8_prefill_attn(
                                q_3d,
                                k_p,
                                v_p,
                                cu_q_p,
                                forward_batch.seq_lens.to(torch.int32).contiguous(),
                                max_q_len=max_q_len,
                                block_tables=bt_p,
                                kv_layout="HND" if kv_is_hnd else "NHD",
                                window_left=window_left,
                                sm_scale=float(layer.scaling),
                                causal=True,
                                use_smooth_k=True,
                            )
                            return o.view(-1, layer.tp_q_head_num * layer.head_dim)
                        if max_q_len >= fp8_prefill_min_len:
                            _log_once(
                                f"sglang_fi_fp8_prefill_skip_paged_{bt_reason}",
                                "Zero-overlay FlashInfer paged fp8_prefill_attn skipped (%s; window_left=%d, max_q_len=%d, max_kv_len=%d).",
                                bt_reason,
                                window_left,
                                max_q_len,
                                max_kv_len,
                            )
                    elif max_q_len >= fp8_prefill_min_len:
                        reason = (
                            "missing_cu_seqlens_q"
                            if cu_q_p is None
                            else (
                                fp8_prefill_reject_reason(
                                    q_3d,
                                    k_p,
                                    v_p,
                                    max_q_len=max_q_len,
                                    min_extend_len=fp8_prefill_min_len,
                                    sinks=None,
                                    kv_layout="HND" if kv_is_hnd else "NHD",
                                    is_paged=True,
                                )
                                or "can_run_false"
                            )
                        )
                        _log_once(
                            f"sglang_fi_fp8_prefill_skip_paged_{reason}",
                            "Zero-overlay FlashInfer paged fp8_prefill_attn skipped (%s; window_left=%d, max_q_len=%d, max_kv_len=%d).",
                            reason,
                            window_left,
                            max_q_len,
                            max_kv_len,
                        )

            return original_fn(
                self, q, k, v, layer, forward_batch, save_kv_cache=save_kv_cache, **kwargs
            )

        _register_optional_hook(
            HookRegistry,
            "sglang.srt.layers.attention.flashinfer_backend.FlashInferAttnBackend.__init__",
            _after_flashinfer_init,
            HookType.AFTER,
        )
        _register_optional_hook(
            HookRegistry,
            "sglang.srt.layers.attention.flashinfer_backend.FlashInferAttnBackend.forward_extend",
            _around_flashinfer_forward_extend,
            HookType.AROUND,
        )
