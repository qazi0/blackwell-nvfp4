"""SM120a Bit-Exact Vectorized Zero-tanhf Monotonic Top-64 Logit Operators.

Supports:
    - Muse-Glimmer (V=202K, softcap=20.0, logit_scale=1/sqrt(26))
    - Gemma-4 (V=262K, softcap=30.0, logit_scale=1.0)
    - Qwen / Llama / Mistral (V=152K/128K, softcap=0.0, logit_scale=1.0)
"""

from __future__ import annotations

import math
import struct
from typing import Optional, Tuple, Union

try:
    import torch
except ImportError:  # pragma: no cover - CPU-only developer host without torch
    torch = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Pure-Python Bit-Exact BF16 Order-Preserving Reference Primitives
# ---------------------------------------------------------------------------


def bf16_to_ord_u16(bits: int) -> int:
    """Map an IEEE-754 BF16 uint16 bit pattern to a monotonic unsigned uint16 rank:
      - NaN -> 0x0000 (lowest possible rank, never wins top-64)
      - -inf -> 0x007F
      - -0.0 and +0.0 -> 0x8000 (canonical zero for deterministic tie-breaking)
      - +inf -> 0xFF80
    """
    b = int(bits) & 0xFFFF
    if (b & 0x7FFF) > 0x7F80:
        return 0
    if b == 0x8000:
        return 0x8000
    if b & 0x8000:
        return (~b) & 0xFFFF
    return (b ^ 0x8000) & 0xFFFF


def ord_to_bf16_u16(ord_val: int) -> int:
    """Invert `bf16_to_ord_u16` back to canonical IEEE-754 BF16 uint16 bits."""
    o = int(ord_val) & 0xFFFF
    if o == 0:
        return 0x7FC0
    if o >= 0x8000:
        return (o ^ 0x8000) & 0xFFFF
    return (~o) & 0xFFFF


def bf16_u16_to_float(bits: int) -> float:
    """Decode an IEEE-754 BF16 uint16 bit pattern to Python float (exact FP32)."""
    u32 = (int(bits) & 0xFFFF) << 16
    return struct.unpack("<f", struct.pack("<I", u32))[0]


def float_to_bf16_u16(val: float) -> int:
    """Round-to-nearest-even FP32 -> BF16 uint16 bit pattern."""
    u32 = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    if (u32 & 0x7FFFFFFF) > 0x7F800000:
        return 0x7FC0
    rounding_bias = 0x7FFF + ((u32 >> 16) & 1)
    return ((u32 + rounding_bias) >> 16) & 0xFFFF


def apply_softcap_scalar_ref(
    raw_bf16_bits: int,
    softcap: float = 0.0,
    logit_scale: float = 1.0,
) -> float:
    """Reference scalar logit scaling + optional tanh softcap matching SM120a kernel.

    Note: when two distinct raw logits both saturate past `u >= 9.5f` (rare raw
    logits > 190 on Muse / > 285 on Gemma-4), raw `bf16_to_ord` ranks the larger
    raw logit first rather than breaking post-saturation ties by token ID.
    """
    scaled = bf16_u16_to_float(raw_bf16_bits) * float(logit_scale)
    if softcap <= 0.0:
        return float(scaled)
    u = scaled / float(softcap)
    if u >= 9.5:
        return float(softcap)
    if u <= -9.5:
        return -float(softcap)
    return float(softcap) * math.tanh(u)


def logit_softcap_topk64_cpu_ref(
    logits_bf16_u16: list[list[int]],
    *,
    softcap: float = 0.0,
    logit_scale: float = 1.0,
) -> Tuple[list[list[float]], list[list[int]], list[int]]:
    """Pure-Python bit-exact reference implementing the pigeonhole top-64 contract.

    Matches `sm120_vocab_topk.cuh`: NaN logits (`ord == 0`) map strictly to empty
    sentinel `0` and never leak into `top64_vals` or `argmax_out`.
    """
    if logit_scale <= 0.0:
        raise ValueError(f"logit_scale must be > 0, got {logit_scale}")
    if softcap < 0.0:
        raise ValueError(f"softcap must be >= 0, got {softcap}")

    all_vals: list[list[float]] = []
    all_ids: list[list[int]] = []
    all_argmax: list[int] = []

    for row in logits_bf16_u16:
        keys = []
        for vid, bits in enumerate(row):
            ord_v = bf16_to_ord_u16(bits)
            keys.append(0 if ord_v == 0 else ((ord_v << 32) | ((~vid) & 0xFFFFFFFF)))
        keys.sort(reverse=True)
        row_vals: list[float] = []
        row_ids: list[int] = []
        for idx in range(64):
            if idx >= len(keys) or keys[idx] == 0:
                row_vals.append(float("-inf"))
                row_ids.append(-1)
            else:
                key = keys[idx]
                ord_v = (key >> 32) & 0xFFFF
                vid = (~(key & 0xFFFFFFFF)) & 0xFFFFFFFF
                row_vals.append(
                    apply_softcap_scalar_ref(
                        ord_to_bf16_u16(ord_v),
                        softcap=softcap,
                        logit_scale=logit_scale,
                    )
                )
                row_ids.append(vid)
        all_vals.append(row_vals)
        all_ids.append(row_ids)
        all_argmax.append(row_ids[0])
    return all_vals, all_ids, all_argmax


# ---------------------------------------------------------------------------
# PyTorch FakeTensor Registration & High-Level CUDA Wrappers
# ---------------------------------------------------------------------------


def _register_vocab_topk_fakes() -> None:
    if torch is None:
        return
    ns = getattr(torch.ops, "blackwell_nvfp4", None)
    if ns is None:
        return

    if hasattr(ns, "logit_softcap_topk64_out"):

        @torch.library.register_fake("blackwell_nvfp4::logit_softcap_topk64_out")
        def _fake_logit_softcap_topk64_out(
            logits: "torch.Tensor",
            softcap: float,
            logit_scale: float,
            top64_vals: "torch.Tensor",
            top64_ids: "torch.Tensor",
            argmax_out: "torch.Tensor",
        ) -> None:
            return None

    if hasattr(ns, "logit_softcap_topk64"):

        @torch.library.register_fake("blackwell_nvfp4::logit_softcap_topk64")
        def _fake_logit_softcap_topk64(
            logits: "torch.Tensor",
            softcap: float = 0.0,
            logit_scale: float = 1.0,
        ) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
            m = logits.shape[0]
            return (
                logits.new_empty((m, 64), dtype=torch.float32),
                logits.new_empty((m, 64), dtype=torch.int32),
                logits.new_empty((m,), dtype=torch.int32),
            )


_register_vocab_topk_fakes()


def vocab_topk_warmup(device: Optional[Union[str, int, "torch.device"]] = None) -> None:
    """Pre-allocate per-(device, stream) shard scratch outside CUDA graph capture."""
    if torch is None or not torch.cuda.is_available():
        return
    op_ns = getattr(torch.ops, "blackwell_nvfp4", None)
    fn = getattr(op_ns, "vocab_topk_warmup", None)
    if fn is None:
        return
    if device is None:
        idx = int(torch.cuda.current_device())
    elif isinstance(device, int):
        idx = device
    else:
        dev = torch.device(device)
        idx = int(dev.index) if dev.index is not None else int(torch.cuda.current_device())
    fn(idx)


def can_run_logit_softcap_topk64(
    logits: "torch.Tensor",
    *,
    softcap: float = 0.0,
    logit_scale: float = 1.0,
) -> bool:
    """Return True iff `logits` can execute on the SM120a zero-tanhf pigeonhole kernel."""
    if torch is None or not isinstance(logits, torch.Tensor):
        return False
    if logits.ndim != 2 or logits.dtype != torch.bfloat16 or not logits.is_cuda:
        return False
    if int(logits.shape[0]) < 1 or int(logits.shape[1]) < 1:
        return False
    if float(logit_scale) <= 0.0 or float(softcap) < 0.0:
        return False
    op_ns = getattr(torch.ops, "blackwell_nvfp4", None)
    return op_ns is not None and hasattr(op_ns, "logit_softcap_topk64")


def logit_softcap_topk64(
    logits: "torch.Tensor",
    *,
    softcap: float = 0.0,
    logit_scale: float = 1.0,
    out: Optional[Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]] = None,
    allow_fallback: bool = True,
) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
    """Extract bit-exact top-64 values (FP32), top-64 token IDs (INT32), and argmax (INT32).

    Uses the SM120a vectorized zero-tanhf pigeonhole kernel on CUDA BF16 tensors,
    with an exact PyTorch fallback when `allow_fallback=True` on CPU or non-BF16 inputs.
    """
    if torch is None:
        raise RuntimeError("PyTorch is required for logit_softcap_topk64")
    if float(logit_scale) <= 0.0:
        raise ValueError(f"logit_scale must be strictly positive, got {logit_scale}")
    if float(softcap) < 0.0:
        raise ValueError(f"softcap must be >= 0, got {softcap}")

    if can_run_logit_softcap_topk64(logits, softcap=softcap, logit_scale=logit_scale):
        logits_c = logits if logits.is_contiguous() else logits.contiguous()
        if out is not None:
            top64_vals, top64_ids, argmax_out = out
            torch.ops.blackwell_nvfp4.logit_softcap_topk64_out(
                logits_c, float(softcap), float(logit_scale), top64_vals, top64_ids, argmax_out
            )
            return top64_vals, top64_ids, argmax_out
        return torch.ops.blackwell_nvfp4.logit_softcap_topk64(
            logits_c, float(softcap), float(logit_scale)
        )

    if not allow_fallback:
        raise RuntimeError(
            "SM120a logit_softcap_topk64 kernel unavailable or inputs ineligible "
            f"(shape={tuple(logits.shape)}, dtype={logits.dtype}, device={logits.device})."
        )

    # Exact PyTorch fallback for CPU / FP16 / FP32 inputs.
    m, v = int(logits.shape[0]), int(logits.shape[1])
    k = min(64, v)
    x = logits.float()
    x = torch.where(torch.isnan(x), torch.full_like(x, float("-inf")), x)
    vals_raw, ids_raw = torch.topk(x, k=k, dim=-1, largest=True, sorted=True)
    scaled = vals_raw * float(logit_scale)
    if float(softcap) > 0.0:
        u = scaled / float(softcap)
        vals = torch.where(
            u >= 9.5,
            torch.full_like(u, float(softcap)),
            torch.where(
                u <= -9.5,
                torch.full_like(u, -float(softcap)),
                float(softcap) * torch.tanh(u),
            ),
        )
    else:
        vals = scaled
    ids = ids_raw.to(torch.int32)
    if k < 64:
        pad_v = torch.full((m, 64 - k), float("-inf"), dtype=torch.float32, device=logits.device)
        pad_i = torch.full((m, 64 - k), -1, dtype=torch.int32, device=logits.device)
        vals = torch.cat([vals, pad_v], dim=-1)
        ids = torch.cat([ids, pad_i], dim=-1)
    argmax = ids[:, 0].contiguous()
    if out is not None:
        out[0].copy_(vals)
        out[1].copy_(ids)
        out[2].copy_(argmax)
        return out
    return vals.contiguous(), ids.contiguous(), argmax
