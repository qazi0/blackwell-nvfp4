"""CPU-runnable tests for Wave 2D v0.3.0 deliverables:

1. DFlashDraftKVRing snapshot persistence hooks in `dflash_worker_v2.py` (preserving Wave 1 ZE/MZE/adaptive-K).
2. Layer 5B opt-in Hadamard-Rotated NVFP4-K (4.5b) / 2-bit Lloyd-Max V (2.125b) (`3.3125 b/elem`, zero-SMEM WHT).
3. Layer 5C-Tier2 opt-in XAttention stride-8/16 + FlexPrefill dense-head fallback block-sparse FP8 prefill.
4. Layer 6 2-Level Shared-Prefix Cascade Attention LSE merge (`log2` + `ln`, `B=1..45` concurrent agents).
5. Static CUDA hygiene, zero host sync, brace balance, self-registration, and zero em-dash guards.
"""

from __future__ import annotations

import ast
import math
import os
import re
from pathlib import Path
from typing import Tuple

import pytest

try:
    import torch

    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False

requires_torch = pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed in test env")

REPO_ROOT = Path(__file__).resolve().parents[1]
HAS_REPO_SRC = (REPO_ROOT / "csrc").is_dir() and (REPO_ROOT / "sglang_overlays").is_dir()
requires_repo_src = pytest.mark.skipif(
    not HAS_REPO_SRC,
    reason="Repo source tree (csrc/ and sglang_overlays/) not mounted in clean-wheel test env",
)

WAVE2D_FILES = [
    REPO_ROOT / "sglang_overlays" / "python" / "dflash_worker_v2.py",
    REPO_ROOT / "csrc" / "kernels" / "sm120_hadamard_kv.cuh",
    REPO_ROOT / "csrc" / "bindings" / "hadamard_kv_ops.cu",
    REPO_ROOT / "python" / "blackwell_nvfp4" / "ops" / "hadamard_kv.py",
    REPO_ROOT / "csrc" / "kernels" / "sm120_fp8_prefill_attn.cuh",
    REPO_ROOT / "csrc" / "kernels" / "sm120_nvfp4_nope_attn.cuh",
    REPO_ROOT / "csrc" / "bindings" / "nvfp4_attn_ops.cu",
    REPO_ROOT / "python" / "blackwell_nvfp4" / "ops" / "nvfp4_attn.py",
    Path(__file__).resolve(),
]

WAVE2D_CUDA_FILES = [
    REPO_ROOT / "csrc" / "kernels" / "sm120_hadamard_kv.cuh",
    REPO_ROOT / "csrc" / "bindings" / "hadamard_kv_ops.cu",
    REPO_ROOT / "csrc" / "kernels" / "sm120_fp8_prefill_attn.cuh",
    REPO_ROOT / "csrc" / "kernels" / "sm120_nvfp4_nope_attn.cuh",
    REPO_ROOT / "csrc" / "bindings" / "nvfp4_attn_ops.cu",
]


def _strip_cpp_comments_and_strings(src: str) -> str:
    """Strip C/C++ comments and string/char literals for exact brace balance checking."""
    out = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
        elif ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                i += 1
            i += 2
        elif ch in ('"', "'"):
            quote = ch
            i += 1
            while i < n and src[i] != quote:
                if src[i] == "\\":
                    i += 2
                else:
                    i += 1
            i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


# =============================================================================
# 1. Pure-Python Static Wiring, Hygiene & CUDA Self-Registration Guards
# =============================================================================


@requires_repo_src
def test_dflash_worker_v2_snapshot_hooks_and_wave1_preserved() -> None:
    path = REPO_ROOT / "sglang_overlays" / "python" / "dflash_worker_v2.py"
    src = path.read_text(encoding="utf-8")

    # Must parse cleanly as valid Python AST.
    ast.parse(src, filename=str(path))

    # DraftRingSnapshotCache import and initialization.
    assert "DraftRingSnapshotCache," in src
    assert "self._draft_ring_snapshots: Optional[DraftRingSnapshotCache] = None" in src
    assert "self._draft_ring_snapshots = DraftRingSnapshotCache.from_env(self.draft_kv_ring)" in src

    # restore_batch must happen strictly BEFORE draft_kv_ring.record_floors so restored
    # slots are already live before floors are snapshotted.
    restore_pos = src.find("self._draft_ring_snapshots.restore_batch(")
    floors_pos = src.find("self.draft_kv_ring.record_floors(")
    assert restore_pos != -1, "Missing DraftRingSnapshotCache.restore_batch hook"
    assert floors_pos != -1, "Missing draft_kv_ring.record_floors call"
    assert restore_pos < floors_pos, "restore_batch must precede draft_kv_ring.record_floors"

    # save_snapshot must be wired inside _after_target_verify.
    after_pos = src.find("def _after_target_verify(")
    save_pos = src.find("self._draft_ring_snapshots.save_snapshot(")
    assert after_pos != -1 and save_pos > after_pos, "save_snapshot must live in _after_target_verify"

    # Wave 1 ZE / MZE / adaptive-K hooks must remain intact.
    assert "resolve_adaptive_k_enabled" in src
    assert "select_adaptive_k_for_batch" in src
    assert "def resolve_adaptive_verify_width(" in src
    assert 'self._spec_mode == "mze"' in src
    assert "ze_mze_tree_accept" in src


@requires_repo_src
def test_wave2d_cuda_hygiene_brace_balance_and_self_registration() -> None:
    # Zero em dashes across all 9 Wave 2D files.
    for path in WAVE2D_FILES:
        text = path.read_text(encoding="utf-8")
        assert "\u2014" not in text, f"Forbidden U+2014 em dash found in {path}"

    # Balanced braces and zero host syncs across all Wave 2D CUDA files.
    for path in WAVE2D_CUDA_FILES:
        raw = path.read_text(encoding="utf-8")
        clean = _strip_cpp_comments_and_strings(raw)
        depth = 0
        for ch in clean:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                assert depth >= 0, f"Unmatched closing brace in {path}"
        assert depth == 0, f"Unbalanced braces (depth={depth}) in {path}"
        assert "cudaDeviceSynchronize" not in clean, f"Forbidden cudaDeviceSynchronize in {path}"
        assert "cudaStreamSynchronize" not in clean, f"Forbidden cudaStreamSynchronize in {path}"
        if path.suffix == ".cu":
            assert ".item<" not in clean, f"Forbidden .item< host sync in {path}"
            assert ".item()" not in clean, f"Forbidden .item() host sync in {path}"

    # Self-registration check for new standalone CUDA binding file.
    had_ops = (REPO_ROOT / "csrc" / "bindings" / "hadamard_kv_ops.cu").read_text(encoding="utf-8")
    assert "TORCH_LIBRARY_FRAGMENT(blackwell_nvfp4, m)" in had_ops
    assert "TORCH_LIBRARY_IMPL(blackwell_nvfp4, CUDA, m)" in had_ops
    for op_name in (
        "hadamard_transform_d128",
        "hadamard_quantize_kv2v",
        "hadamard_dequantize_v2",
        "hadamard_kv2v_decode_attn",
    ):
        assert op_name in had_ops, f"Missing op registration {op_name} in hadamard_kv_ops.cu"

    # Zero-SMEM 5-shuffle WHT + exact Lloyd-Max 4-centroid constants in sm120_hadamard_kv.cuh.
    had_cuh = (REPO_ROOT / "csrc" / "kernels" / "sm120_hadamard_kv.cuh").read_text(encoding="utf-8")
    assert "for (uint32_t mask = 1u; mask <= 16u; mask <<= 1)" in had_cuh
    assert "__shfl_xor_sync(0xffffffffu, v[i], mask)" in had_cuh
    assert "0.08838834764831845f" in had_cuh
    assert "-1.5104176f" in had_cuh and "-0.4527800f" in had_cuh
    assert "+0.4527800f" in had_cuh and "+1.5104176f" in had_cuh

    # XAttention + FlexPrefill sparse FP8 prefill symbols.
    fp8_cuh = (REPO_ROOT / "csrc" / "kernels" / "sm120_fp8_prefill_attn.cuh").read_text(encoding="utf-8")
    assert "sm120_xattn_score_and_mask_kernel" in fp8_cuh
    assert "bool HAS_BLOCK_MASK = false" in fp8_cuh
    assert "launch_xattn_fp8_prefill_attn" in fp8_cuh

    # Cascade LSE merge & optional lse_out symbols in sm120_nvfp4_nope_attn.cuh + nvfp4_attn_ops.cu.
    nope_cuh = (REPO_ROOT / "csrc" / "kernels" / "sm120_nvfp4_nope_attn.cuh").read_text(encoding="utf-8")
    assert "sm120_nvfp4_cascade_prefix_merge_kernel" in nope_cuh
    assert "launch_nvfp4_cascade_prefix_merge" in nope_cuh
    assert nope_cuh.count("p.lse_out != nullptr") >= 10

    attn_ops = (REPO_ROOT / "csrc" / "bindings" / "nvfp4_attn_ops.cu").read_text(encoding="utf-8")
    assert "xattn_fp8_prefill_attn" in attn_ops
    assert "nvfp4_cascade_prefix_merge" in attn_ops
    assert "Tensor(c!)? lse_out=None" in attn_ops


def test_opt_in_env_flags_default_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BLACKWELL_NVFP4_HADAMARD_KV2V", raising=False)
    monkeypatch.delenv("BLACKWELL_NVFP4_XATTN_PREFILL", raising=False)

    assert os.environ.get("BLACKWELL_NVFP4_HADAMARD_KV2V", "0") == "0"
    assert os.environ.get("BLACKWELL_NVFP4_XATTN_PREFILL", "0") == "0"

    if HAS_TORCH:
        from blackwell_nvfp4.ops.hadamard_kv import hadamard_kv2v_enabled
        from blackwell_nvfp4.ops.nvfp4_attn import xattn_fp8_prefill_enabled

        assert hadamard_kv2v_enabled() is False
        assert xattn_fp8_prefill_enabled() is False
        monkeypatch.setenv("BLACKWELL_NVFP4_HADAMARD_KV2V", "1")
        monkeypatch.setenv("BLACKWELL_NVFP4_XATTN_PREFILL", "1")
        assert hadamard_kv2v_enabled() is True
        assert xattn_fp8_prefill_enabled() is True


# =============================================================================
# 2. Layer 5B: D=128 Zero-SMEM Walsh-Hadamard & 2-Bit Lloyd-Max V Accuracy
# =============================================================================


def _build_sylvester_hadamard(n: int) -> "torch.Tensor":
    h = torch.tensor([[1.0]], dtype=torch.float32)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(float(n))


@requires_torch
def test_wht_d128_orthogonality_and_sylvester_exact_match() -> None:
    from blackwell_nvfp4.ops.hadamard_kv import (
        hadamard_transform_d128,
        hadamard_transform_d128_ref,
        make_rademacher_signs,
    )

    h128 = _build_sylvester_hadamard(128)
    eye = torch.eye(128, dtype=torch.float32)
    wht_eye = hadamard_transform_d128_ref(eye)
    assert torch.max(torch.abs(wht_eye - h128)).item() < 1e-6

    # Verify orthogonality H^T H = I.
    gram = wht_eye.T @ wht_eye
    assert torch.max(torch.abs(gram - eye)).item() < 1e-5

    # Verify involution, L2 norm preservation, and inner-product invariance.
    gen = torch.Generator().manual_seed(42)
    x = torch.randn((32, 4, 128), generator=gen, dtype=torch.float32)
    y = torch.randn((32, 4, 128), generator=gen, dtype=torch.float32)
    hx = hadamard_transform_d128(x)
    hy = hadamard_transform_d128(y)
    assert torch.max(torch.abs(hadamard_transform_d128(hx) - x)).item() < 1e-5
    assert torch.max(torch.abs(hx.norm(dim=-1) - x.norm(dim=-1))).item() < 1e-5
    dot_raw = (x * y).sum(dim=-1)
    dot_rot = (hx * hy).sum(dim=-1)
    assert torch.max(torch.abs(dot_rot - dot_raw)).item() < 1e-4

    # Verify Randomized Hadamard Transform (RHT) with Rademacher signs.
    signs = make_rademacher_signs(128, seed=2026)
    signs_alt = make_rademacher_signs(128, seed=2027)
    assert not torch.equal(signs, signs_alt)
    assert set(signs.tolist()) == {-1.0, 1.0}

    rx = hadamard_transform_d128(x, signs=signs, inverse=False)
    ry = hadamard_transform_d128(y, signs=signs, inverse=False)
    x_rec = hadamard_transform_d128(rx, signs=signs, inverse=True)
    assert torch.max(torch.abs(x_rec - x)).item() < 1e-5
    assert torch.max(torch.abs((rx * ry).sum(dim=-1) - dot_raw)).item() < 1e-4


@requires_torch
def test_lloyd_max_2bit_footprint_pack_unpack_and_gaussian_snr() -> None:
    from blackwell_nvfp4.ops.hadamard_kv import (
        BITS_PER_ELEM_COMBINED,
        hadamard_dequantize_v2,
        hadamard_kv2v_quantize_ref,
        hadamard_quantize_kv2v,
        lloyd_max_2bit_dequantize_ref,
        lloyd_max_2bit_quantize_ref,
        make_rademacher_signs,
    )

    assert math.isclose(BITS_PER_ELEM_COMBINED, 3.3125, rel_tol=0.0, abs_tol=1e-9)

    gen = torch.Generator().manual_seed(123)
    k = torch.randn((256, 4, 128), generator=gen, dtype=torch.bfloat16)
    v = torch.randn((256, 4, 128), generator=gen, dtype=torch.bfloat16)
    signs = make_rademacher_signs(128, seed=2026)

    k_fp4, k_sf, v_q2, v_scale = hadamard_quantize_kv2v(k, v, signs=signs)
    assert tuple(k_fp4.shape) == (256, 4, 64) and k_fp4.dtype == torch.uint8
    assert tuple(k_sf.shape) == (256, 4, 8) and k_sf.dtype == torch.uint8
    assert tuple(v_q2.shape) == (256, 4, 32) and v_q2.dtype == torch.uint8
    assert tuple(v_scale.shape) == (256, 4) and v_scale.dtype == torch.float16

    # Exact storage math: (64 + 8) B for K + (32 + 2) B for V = 106 B / 256 elems = 3.3125 bits/elem.
    total_bytes = k_fp4.numel() + k_sf.numel() + v_q2.numel() + v_scale.numel() * 2
    total_elems = k.numel() + v.numel()
    bits_per_elem = (total_bytes * 8.0) / float(total_elems)
    assert math.isclose(bits_per_elem, 3.3125, abs_tol=1e-6)
    assert 16.0 / bits_per_elem > 4.80  # 4.83x vs BF16
    assert 4.5 / bits_per_elem > 1.35   # 1.36x vs NVFP4

    # Verify Gaussian N(0, 1) V reconstruction cosine > 0.935 and SNR > 9.0 dB.
    v_rec = hadamard_dequantize_v2(v_q2, v_scale, signs=signs, inverse_wht=True).to(torch.float32)
    v_ref = v.to(torch.float32)
    cos = torch.nn.functional.cosine_similarity(v_rec.reshape(-1, 128), v_ref.reshape(-1, 128), dim=-1)
    snr_db = 10.0 * math.log10((v_ref.pow(2).sum() / (v_ref - v_rec).pow(2).sum()).item())
    assert cos.mean().item() > 0.935, f"Gaussian cosine too low: {cos.mean().item()}"
    assert snr_db > 9.0, f"Gaussian SNR too low: {snr_db:.2f} dB"

    # Verify outlier-spiked V (mimicking transformer heavy-hitter channels):
    # Hadamard rotation must dramatically outperform unrotated 2-bit Lloyd-Max!
    v_spiky = torch.randn((128, 4, 128), generator=gen, dtype=torch.float32) * 0.5
    v_spiky[..., 7] += 25.0
    v_spiky[..., 91] -= 22.0

    # Unrotated 2-bit Lloyd-Max clips the 25.0 outlier heavily.
    q2_raw, sc_raw = lloyd_max_2bit_quantize_ref(v_spiky)
    v_raw_rec = lloyd_max_2bit_dequantize_ref(q2_raw, sc_raw, inverse_wht=False, out_dtype=torch.float32)
    cos_raw = torch.nn.functional.cosine_similarity(v_raw_rec.reshape(-1, 128), v_spiky.reshape(-1, 128), dim=-1).mean().item()

    # Hadamard-rotated 2-bit Lloyd-Max spreads outliers uniformly into Gaussian coordinates.
    _, _, q2_rot, sc_rot = hadamard_kv2v_quantize_ref(v_spiky, v_spiky, signs=signs)
    v_rot_rec = lloyd_max_2bit_dequantize_ref(q2_rot, sc_rot, signs=signs, inverse_wht=True, out_dtype=torch.float32)
    cos_rot = torch.nn.functional.cosine_similarity(v_rot_rec.reshape(-1, 128), v_spiky.reshape(-1, 128), dim=-1).mean().item()
    assert cos_rot > 0.92, f"Rotated outlier cosine too low: {cos_rot}"
    assert cos_rot > cos_raw + 0.05, f"Expected WHT to beat raw 2-bit on spiky V ({cos_rot:.4f} vs {cos_raw:.4f})"

    # Zero-vector edge case must produce exact finite zeros (no NaN/Inf).
    v_zero = torch.zeros((4, 2, 128), dtype=torch.bfloat16)
    zq2, zsc = lloyd_max_2bit_quantize_ref(v_zero)
    zrec = lloyd_max_2bit_dequantize_ref(zq2, zsc, signs=signs, inverse_wht=True, out_dtype=torch.float32)
    assert torch.isfinite(zrec).all() and zrec.abs().max().item() == 0.0


@requires_torch
def test_hadamard_kv2v_decode_attention_niah_and_accuracy() -> None:
    from blackwell_nvfp4.ops.hadamard_kv import (
        hadamard_kv2v_attn_ref,
        hadamard_kv2v_quantize_ref,
        make_rademacher_signs,
    )

    gen = torch.Generator().manual_seed(999)
    s_len, h_q, h_kv, d = 512, 16, 4, 128
    gqa = h_q // h_kv
    q = torch.randn((h_q, d), generator=gen, dtype=torch.bfloat16)
    k = torch.randn((s_len, h_kv, d), generator=gen, dtype=torch.bfloat16) * 0.4
    v = torch.randn((s_len, h_kv, d), generator=gen, dtype=torch.bfloat16)

    # Plant a sharp NIAH needle at position 317 across all KV heads with distinct V payload.
    needle_pos = 317
    for hk in range(h_kv):
        k[needle_pos, hk] = q[hk * gqa] * 3.0
        v[needle_pos, hk] = torch.randn((d,), generator=gen, dtype=torch.bfloat16) * 2.5

    signs = make_rademacher_signs(d, seed=2026)
    k_fp4, k_sf, v_q2, v_scale = hadamard_kv2v_quantize_ref(k, v, signs=signs)
    out_q = hadamard_kv2v_attn_ref(q, k_fp4, k_sf, v_q2, v_scale, signs=signs).to(torch.float32)

    # Exact FP32 reference attention.
    qf = q.to(torch.float32)
    kf = k.to(torch.float32).transpose(0, 1).repeat_interleave(gqa, dim=0)
    vf = v.to(torch.float32).transpose(0, 1).repeat_interleave(gqa, dim=0)
    scores = torch.matmul(qf.unsqueeze(1), kf.transpose(-1, -2)) / math.sqrt(float(d))
    probs = torch.softmax(scores, dim=-1)
    out_ref = torch.matmul(probs, vf).squeeze(1)

    cos = torch.nn.functional.cosine_similarity(out_q, out_ref, dim=-1)
    needle_heads = [hk * gqa for hk in range(h_kv)]
    # Exact 2-bit N(0,1) Lloyd-Max rate-distortion theoretical cosine is sqrt(1 - 0.1175) = 0.9394.
    assert cos.min().item() > 0.915, f"Min head cosine too low: {cos.min().item():.4f}"
    assert cos.mean().item() > 0.930, f"Mean head cosine too low: {cos.mean().item():.4f}"
    assert cos[needle_heads].mean().item() > 0.935, (
        f"Needle-head mean cosine too low: {cos[needle_heads].mean().item():.4f}"
    )

    # Verify rotated NVFP4-K preserves 100% top-1 needle recall on all needle-aligned heads.
    from blackwell_nvfp4.ops.hadamard_kv import _dequantize_nvfp4_block16_ref, hadamard_transform_d128_ref

    q_rot = hadamard_transform_d128_ref(qf, signs=signs, inverse=False)
    k_rot = _dequantize_nvfp4_block16_ref(k_fp4, k_sf).transpose(0, 1).repeat_interleave(gqa, dim=0)
    q_scores = torch.matmul(q_rot.unsqueeze(1), k_rot.transpose(-1, -2)).squeeze(1)
    for hk in range(h_kv):
        assert int(torch.argmax(q_scores[hk * gqa]).item()) == needle_pos


# =============================================================================
# 3. Layer 6: 2-Level Shared-Prefix Cascade Attention Exact LSE Merge
# =============================================================================


def _exact_attn_with_lse(
    q: "torch.Tensor",
    k: "torch.Tensor",
    v: "torch.Tensor",
    *,
    lse_is_log2: bool,
) -> Tuple["torch.Tensor", "torch.Tensor"]:
    """Exact single-request FP32 attention returning `(O [H, D], LSE [H])`."""
    d = q.shape[-1]
    scale = 1.0 / math.sqrt(float(d))
    logits = torch.einsum("hd,sd->hs", q.to(torch.float32), k.to(torch.float32)) * scale
    if logits.shape[1] == 0:
        return (
            torch.zeros_like(q, dtype=torch.float32),
            torch.full((q.shape[0],), float("-inf"), dtype=torch.float32),
        )
    lse_ln = torch.logsumexp(logits, dim=-1)
    probs = torch.softmax(logits, dim=-1)
    out = torch.einsum("hs,sd->hd", probs, v.to(torch.float32))
    lse = lse_ln * (1.0 / math.log(2.0)) if lse_is_log2 else lse_ln
    return out, lse


@requires_torch
@pytest.mark.parametrize("lse_is_log2", [True, False])
@pytest.mark.parametrize("batch_size", [1, 16, 45])
def test_cascade_prefix_merge_exact_vs_monolithic(lse_is_log2: bool, batch_size: int) -> None:
    from blackwell_nvfp4.ops.nvfp4_attn import nvfp4_cascade_prefix_merge

    gen = torch.Generator().manual_seed(100 + batch_size + (1 if lse_is_log2 else 0))
    h_q, d, prefix_len = 8, 128, 192
    q_all = torch.randn((batch_size, h_q, d), generator=gen, dtype=torch.float32)
    k_pref = torch.randn((prefix_len, d), generator=gen, dtype=torch.float32)
    v_pref = torch.randn((prefix_len, d), generator=gen, dtype=torch.float32)

    o_pref_list, lse_pref_list = [], []
    o_suf_list, lse_suf_list = [], []
    o_mono_list, lse_mono_list = [], []

    for b in range(batch_size):
        suf_len = 16 + (b * 13) % 81
        k_suf = torch.randn((suf_len, d), generator=gen, dtype=torch.float32)
        v_suf = torch.randn((suf_len, d), generator=gen, dtype=torch.float32)
        # Deliberately vary score scale between prefix and suffix to stress max-shift stability.
        if b % 3 == 0:
            k_suf = k_suf * 2.2
        elif b % 3 == 1:
            k_suf = k_suf * 0.4

        op, lp = _exact_attn_with_lse(q_all[b], k_pref, v_pref, lse_is_log2=lse_is_log2)
        os_, ls = _exact_attn_with_lse(q_all[b], k_suf, v_suf, lse_is_log2=lse_is_log2)
        om, lm = _exact_attn_with_lse(
            q_all[b],
            torch.cat([k_pref, k_suf], dim=0),
            torch.cat([v_pref, v_suf], dim=0),
            lse_is_log2=lse_is_log2,
        )
        o_pref_list.append(op)
        lse_pref_list.append(lp)
        o_suf_list.append(os_)
        lse_suf_list.append(ls)
        o_mono_list.append(om)
        lse_mono_list.append(lm)

    o_pref = torch.stack(o_pref_list, dim=0)
    lse_pref = torch.stack(lse_pref_list, dim=0)
    o_suf = torch.stack(o_suf_list, dim=0)
    lse_suf = torch.stack(lse_suf_list, dim=0)
    o_mono = torch.stack(o_mono_list, dim=0)
    lse_mono = torch.stack(lse_mono_list, dim=0)

    # Exact FP32 check (< 1e-5).
    o_merged_f32, lse_merged = nvfp4_cascade_prefix_merge(
        o_pref, lse_pref, o_suf, lse_suf, lse_is_log2=lse_is_log2
    )
    assert torch.max(torch.abs(o_merged_f32 - o_mono)).item() < 1e-5
    assert torch.max(torch.abs(lse_merged - lse_mono)).item() < 1e-4

    # BF16 parity check (< 2e-2).
    o_merged_bf16, lse_merged_bf16 = nvfp4_cascade_prefix_merge(
        o_pref.to(torch.bfloat16),
        lse_pref,
        o_suf.to(torch.bfloat16),
        lse_suf,
        lse_is_log2=lse_is_log2,
    )
    assert o_merged_bf16.dtype == torch.bfloat16
    assert torch.max(torch.abs(o_merged_bf16.to(torch.float32) - o_mono)).item() < 2e-2
    assert torch.max(torch.abs(lse_merged_bf16 - lse_mono)).item() < 1e-4


@requires_torch
def test_cascade_prefix_merge_edge_cases_and_3level_associativity() -> None:
    from blackwell_nvfp4.ops.nvfp4_attn import nvfp4_cascade_prefix_merge

    gen = torch.Generator().manual_seed(77)
    o1 = torch.randn((4, 8, 128), generator=gen, dtype=torch.float32)
    o2 = torch.randn((4, 8, 128), generator=gen, dtype=torch.float32)
    o3 = torch.randn((4, 8, 128), generator=gen, dtype=torch.float32)
    l1 = torch.randn((4, 8), generator=gen, dtype=torch.float32) * 3.0 + 4.0
    l2 = torch.randn((4, 8), generator=gen, dtype=torch.float32) * 3.0 + 2.0
    l3 = torch.randn((4, 8), generator=gen, dtype=torch.float32) * 3.0 - 1.0
    neg_inf = torch.full_like(l1, float("-inf"))

    # Empty prefix -> exact suffix.
    om, lm = nvfp4_cascade_prefix_merge(torch.zeros_like(o1), neg_inf, o2, l2, lse_is_log2=True)
    assert torch.max(torch.abs(om - o2)).item() < 1e-6
    assert torch.max(torch.abs(lm - l2)).item() < 1e-6

    # Empty suffix -> exact prefix.
    om, lm = nvfp4_cascade_prefix_merge(o1, l1, torch.zeros_like(o2), neg_inf, lse_is_log2=True)
    assert torch.max(torch.abs(om - o1)).item() < 1e-6
    assert torch.max(torch.abs(lm - l1)).item() < 1e-6

    # Both empty -> finite zeros + -inf LSE (never NaN).
    om, lm = nvfp4_cascade_prefix_merge(torch.zeros_like(o1), neg_inf, torch.zeros_like(o2), neg_inf, lse_is_log2=True)
    assert torch.isfinite(om).all() and om.abs().max().item() == 0.0
    assert torch.isneginf(lm).all()

    # 3-level associativity: merge(merge(sys, repo), suffix) == merge(sys, merge(repo, suffix)).
    o12, l12 = nvfp4_cascade_prefix_merge(o1, l1, o2, l2, lse_is_log2=True)
    o_left, l_left = nvfp4_cascade_prefix_merge(o12, l12, o3, l3, lse_is_log2=True)

    o23, l23 = nvfp4_cascade_prefix_merge(o2, l2, o3, l3, lse_is_log2=True)
    o_right, l_right = nvfp4_cascade_prefix_merge(o1, l1, o23, l23, lse_is_log2=True)

    assert torch.max(torch.abs(o_left - o_right)).item() < 1e-5
    assert torch.max(torch.abs(l_left - l_right)).item() < 1e-5


# =============================================================================
# 4. Layer 5C-Tier2: XAttention Stride-8/16 + FlexPrefill Dense-Head Fallback
# =============================================================================


@requires_torch
@pytest.mark.parametrize("stride_s", [8, 16])
def test_xattn_stride_mask_sinks_local_needle_and_dense_fallback(stride_s: int) -> None:
    from blackwell_nvfp4.ops.nvfp4_attn import xattn_score_and_mask_ref

    gen = torch.Generator().manual_seed(31415 + stride_s)
    # 68 KV blocks of BN=64 (4,352 tokens), Q_len=256 (2 Q-tiles of BM=128).
    q_len, prefix_len, d = 256, 4096, 128
    k_len = prefix_len + q_len
    h_q, h_kv = 4, 2
    num_sink_blocks = 2
    num_local_blocks = 6
    min_dense_blocks = 32
    needle_block = 25  # middle block [1600..1663]

    q = torch.randn((q_len, h_q, d), generator=gen, dtype=torch.bfloat16) * 0.2
    k = torch.randn((k_len, h_kv, d), generator=gen, dtype=torch.bfloat16) * 0.2
    v = torch.randn((k_len, h_kv, d), generator=gen, dtype=torch.bfloat16)

    # Head 0 (uses kv_head 0): sharp peaked needle head aligned strongly with needle_block.
    # A standard N(0,1) vector in R^128 has L2 norm sqrt(128) ~= 11.31 -> dot / sqrt(128) ~= 11.3.
    needle_dir = torch.randn((d,), generator=gen, dtype=torch.bfloat16)
    needle_dir = needle_dir / needle_dir.norm()
    q[:, 0, :] = needle_dir.unsqueeze(0) * math.sqrt(float(d))
    k[needle_block * 64 : (needle_block + 1) * 64, 0, :] = needle_dir.unsqueeze(0) * math.sqrt(float(d))

    # Head 2 & 3 (use kv_head 1): flat uniform retrieval head -> triggers dense fallback.
    flat_dir = torch.ones((d,), dtype=torch.bfloat16) / math.sqrt(float(d))
    q[:, 2, :] = flat_dir.unsqueeze(0) * 1.0
    k[:, 1, :] = flat_dir.unsqueeze(0) * 1.0

    mask = xattn_score_and_mask_ref(
        q,
        k,
        stride_s=stride_s,
        num_sink_blocks=num_sink_blocks,
        num_local_blocks=num_local_blocks,
        min_dense_blocks=min_dense_blocks,
        mass_threshold=0.95,
        dense_fallback_ratio=0.50,
    )
    assert tuple(mask.shape) == (h_q, 2, 68)

    # Head 0, Q-tile 1 (full 68 causal KV blocks visible):
    m_h0 = mask[0, 1]
    # Sink blocks 0..1 and local blocks 62..67 MUST always be dense.
    assert m_h0[:num_sink_blocks].all()
    assert m_h0[-num_local_blocks:].all()
    # Needle block #25 MUST be selected (100% recall).
    assert bool(m_h0[needle_block].item()) is True
    # Middle blocks MUST be heavily pruned (> 65% sparsity in middle region).
    mid_kept = int(m_h0[num_sink_blocks : 68 - num_local_blocks].sum().item())
    mid_total = 68 - num_sink_blocks - num_local_blocks
    assert mid_kept < int(0.35 * mid_total), f"Expected >65% mid pruning, got {mid_kept}/{mid_total}"

    # Head 2 (flat multi-needle retrieval head): FlexPrefill dense fallback MUST promote 100% dense.
    assert mask[2, 1, :68].all(), "Flat retrieval head failed to trigger dense fallback!"
    assert mask[2, 0, :66].all(), "Flat retrieval head Q-tile 0 failed dense fallback!"

    # Verify sparse attention output on Head 0 matches exact dense attention to cosine > 0.999.
    qf = q[128:, 0, :].to(torch.float32)  # Q-tile 1: [128, 128]
    kf = k[:, 0, :].to(torch.float32)     # [4352, 128]
    vf = v[:, 0, :].to(torch.float32)
    scale = 1.0 / math.sqrt(float(d))
    logits_dense = (qf @ kf.T) * scale
    # Causal mask for Q-tile 1 (absolute positions 4096+128 .. 4096+255).
    q_pos = torch.arange(prefix_len + 128, prefix_len + 256).unsqueeze(1)
    k_pos = torch.arange(k_len).unsqueeze(0)
    causal_ok = k_pos <= q_pos
    logits_dense = logits_dense.masked_fill(~causal_ok, float("-inf"))
    out_dense = torch.softmax(logits_dense, dim=-1) @ vf

    tok_mask = m_h0.repeat_interleave(64)[:k_len].unsqueeze(0) & causal_ok
    logits_sparse = ((qf @ kf.T) * scale).masked_fill(~tok_mask, float("-inf"))
    out_sparse = torch.softmax(logits_sparse, dim=-1) @ vf
    cos_h0 = torch.nn.functional.cosine_similarity(out_sparse, out_dense, dim=-1).mean().item()
    assert cos_h0 > 0.999, f"Sparse XAttention head 0 cosine drifted: {cos_h0:.6f}"

    # Short sequence (end_tile <= min_dense_blocks) must ALWAYS remain 100% dense.
    q_short = q[:128]
    k_short = k[: 16 * 64]
    mask_short = xattn_score_and_mask_ref(
        q_short,
        k_short,
        stride_s=stride_s,
        min_dense_blocks=32,
    )
    assert mask_short.all()


@requires_torch
def test_fix_pass2_cascade_nan_safe_v_scale_dtype_and_single_token_xattn_needle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from blackwell_nvfp4.ops import hadamard_kv as hadamard_kv_ops
    from blackwell_nvfp4.ops.nvfp4_attn import (
        nvfp4_cascade_prefix_merge,
        xattn_score_and_mask_ref,
    )

    # P0-4: Cascade merge must never propagate 0.0 * NaN / 0.0 * Inf from an empty branch.
    d = 128
    o_nan = torch.full((2, 4, d), float("nan"), dtype=torch.bfloat16)
    o_inf = torch.full((2, 4, d), float("inf"), dtype=torch.bfloat16)
    o_good = torch.randn((2, 4, d), dtype=torch.bfloat16)
    lse_neg_inf = torch.full((2, 4), float("-inf"), dtype=torch.float32)
    lse_good = torch.full((2, 4), 2.5, dtype=torch.float32)
    lse_nan = torch.full((2, 4), float("nan"), dtype=torch.float32)

    out1, l1 = nvfp4_cascade_prefix_merge(o_nan, lse_neg_inf, o_good, lse_good, lse_is_log2=True)
    assert torch.isfinite(out1).all() and torch.equal(out1, o_good)
    assert torch.allclose(l1, lse_good)

    out2, l2 = nvfp4_cascade_prefix_merge(o_good, lse_good, o_inf, lse_neg_inf, lse_is_log2=True)
    assert torch.isfinite(out2).all() and torch.equal(out2, o_good)
    assert torch.allclose(l2, lse_good)

    out3, l3 = nvfp4_cascade_prefix_merge(o_nan, lse_nan, o_inf, lse_neg_inf, lse_is_log2=False)
    assert torch.isfinite(out3).all() and torch.all(out3 == 0)
    assert torch.isneginf(l3).all()

    # P2-3: hadamard_kv2v_decode_attn rejects non-FP16 v_scale explicitly instead of silently copying.
    monkeypatch.setattr(hadamard_kv_ops, "ensure_hadamard_kv_loaded", lambda: True)
    q = torch.zeros((1, 4, 128), dtype=torch.bfloat16)
    k_fp4 = torch.zeros((2, 2, 16, 64), dtype=torch.uint8)
    k_sf = torch.zeros((2, 2, 16, 8), dtype=torch.uint8)
    v_q2 = torch.zeros((2, 2, 16, 32), dtype=torch.uint8)
    v_scale_f32 = torch.ones((2, 2, 16), dtype=torch.float32)
    bt = torch.zeros((1, 2), dtype=torch.int32)
    sl = torch.tensor([16], dtype=torch.int32)
    with pytest.raises(TypeError, match="torch.float16"):
        hadamard_kv_ops.hadamard_kv2v_decode_attn(
            q, k_fp4, k_sf, v_q2, v_scale_f32, bt, sl, workspace_buffer=torch.zeros(64)
        )

    # P1-2: Single-token NIAH needle placed at an odd non-multiple-of-8 column (col 37 in block 25)
    # MUST be detected at stride_s=8 (previously missed 87.5% of the time with only 8 samples/block!).
    torch.manual_seed(77)
    q_len, k_len = 128, 68 * 64
    q_n = torch.randn((q_len, 2, d), dtype=torch.bfloat16) * 0.05
    k_n = torch.randn((k_len, 1, d), dtype=torch.bfloat16) * 0.05
    needle_dir = torch.randn((d,), dtype=torch.bfloat16)
    needle_dir = needle_dir / needle_dir.norm()
    needle_blk = 25
    needle_col = 37  # odd column missed by old 8-sample stride loop!
    q_n[:, 0, :] = needle_dir.unsqueeze(0) * math.sqrt(float(d)) * 2.0
    k_n[needle_blk * 64 + needle_col, 0, :] = needle_dir * math.sqrt(float(d)) * 2.0
    mask_n = xattn_score_and_mask_ref(
        q_n, k_n, stride_s=8, num_sink_blocks=2, num_local_blocks=8, min_dense_blocks=32
    )
    assert bool(mask_n[0, 0, needle_blk].item()) is True


@requires_repo_src
def test_iteration3a_hadamard_gqa_shared_splitkv_and_e2m1_ptx_contracts() -> None:
    had_cuh = (REPO_ROOT / "csrc" / "kernels" / "sm120_hadamard_kv.cuh").read_text(encoding="utf-8")
    had_ops = (REPO_ROOT / "csrc" / "bindings" / "hadamard_kv_ops.cu").read_text(encoding="utf-8")

    # GQA-shared Split-KV (GQA_CAP in {4, 8, 16}) with up to 128 splits across all 188 SMs.
    assert "constexpr uint32_t kHadamardMaxSplits = 128u;" in had_cuh
    assert "template <uint32_t GQA_CAP, bool HAS_SIGNS, bool WRITE_DIRECT, bool PDL>" in had_cuh
    assert "__shared__ alignas(16) float sQ_rot[GQA_CAP][128];" in had_cuh
    assert "dispatch_cap.template operator()<4u, PDL>()" in had_cuh
    assert "dispatch_cap.template operator()<8u, PDL>()" in had_cuh
    assert "dispatch_cap.template operator()<16u, PDL>()" in had_cuh

    # Hardware SM120a PTX 8.7+ E2M1 dequant + coalesced 16-bit K load.
    assert "dequant_e2m1x4_u16(" in had_cuh
    assert "cvt.rn.f16x2.e2m1x2" in had_cuh
    assert "const uint16_t k16 = __ldg(reinterpret_cast<const uint16_t*>(" in had_cuh

    # Fail-closed alignment checks in hadamard_kv_ops.cu for vectorized loads/stores.
    assert "k_fp4 base pointer and page/head/token strides must be 2-byte aligned" in had_ops
    assert "workspace must be 16-byte aligned" in had_ops
    # Fix Pass #3 (P1 #5): 16B signs alignment across all 4 ops + 8B BF16 pointer checks.
    assert had_ops.count('check_ptr_aligned(signs->data_ptr(), 16, "signs");') == 4
    assert 'check_ptr_aligned(x.data_ptr(), 8, "x");' in had_ops
    assert 'check_ptr_aligned(out.data_ptr(), 8, "out");' in had_ops
    assert 'check_ptr_aligned(k_in.data_ptr(), 8, "k_in");' in had_ops
    assert 'check_ptr_aligned(v_in.data_ptr(), 8, "v_in");' in had_ops
    assert 'check_ptr_aligned(v_out.data_ptr(), 8, "v_out");' in had_ops
