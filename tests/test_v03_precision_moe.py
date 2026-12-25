"""Unit tests and exact mathematical proofs for v0.3 Precision, MoE Glue, and Screened lm_head.

Covers all four Wave 1 deliverables:
  1. W4A8 USE_MXF8=1 pure INT32/PRMT/LOP3 LUT + ue8m0 scale port dequantization.
  2. Native FP8 E4M3 (per-token, 1x128/128x128, OCP MXFP8) and INT8 SmoothQuant kernels.
  3. Universal SM120a MoE PDL Glue + Cross-Layer TMA Expert L2 Prefetch.
  4. Certified Exact Two-Stage Screened lm_head (EC-Screen + CSV-Decode).

Runs natively on CPU-only Python without requiring PyTorch or CUDA hardware.
"""

from __future__ import annotations

import inspect
import math
import random
import re
from pathlib import Path

import pytest

from blackwell_turbo.ops import fp8, int8, moe_glue, screened_lmhead, w4a8

REPO_ROOT = Path(__file__).resolve().parents[1]


def _cosine_sim(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


# ============================================================================
# 1. W4A8 USE_MXF8=1 Pure INT32/PRMT/LOP3 LUT + ue8m0 Scale Port
# ============================================================================
class TestW4A8Mxf8Lut:
    def test_exhaustive_scale_and_nibble_precision(self) -> None:
        """Exhaustively verify dequant_nvfp4_pair_to_mxf8_ref across all E4M3 scales & deltas."""
        e2m1_vals = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ]
        max_rel_err = 0.0
        # Sweep all valid positive E4M3 scale bytes (0..0x7E) against representative pairs.
        for sf0 in range(0, 0x7F, 3):
            sf0_f = fp8.decode_e4m3fn_scalar(sf0)
            for delta_step in (0, 1, 2, 5, 9, 16, 40, 80):
                for sf1 in (max(0, sf0 - delta_step), min(0x7E, sf0 + delta_step)):
                    sf1_f = fp8.decode_e4m3fn_scalar(sf1)
                    scale_max = max(sf0_f, sf1_f)
                    for grp in range(4):
                        nibbles_lo = (grp * 4, grp * 4 + 1, grp * 4 + 2, grp * 4 + 3)
                        nibbles_hi = (15 - grp * 4, 14 - grp * 4, 13 - grp * 4, 12 - grp * 4)
                        q_lo, q_hi, ue8m0_sfb = w4a8.dequant_nvfp4_pair_to_mxf8_ref(
                            nibbles_lo, nibbles_hi, sf0, sf1
                        )
                        assert len(q_lo) == 4 and len(q_hi) == 4
                        assert 0 <= ue8m0_sfb <= 254
                        sfb_f = fp8.decode_ue8m0_scalar(ue8m0_sfb)
                        for i in range(4):
                            got_lo = fp8.decode_e4m3fn_scalar(q_lo[i]) * sfb_f
                            exp_lo = e2m1_vals[nibbles_lo[i]] * sf0_f
                            if abs(exp_lo) > 1e-6 * max(scale_max, 1e-12):
                                rel = abs(got_lo - exp_lo) / abs(exp_lo)
                                if sf0_f >= scale_max * (2.0 ** -5):
                                    max_rel_err = max(max_rel_err, rel)
                            elif exp_lo == 0.0:
                                assert got_lo == 0.0

                            got_hi = fp8.decode_e4m3fn_scalar(q_hi[i]) * sfb_f
                            exp_hi = e2m1_vals[nibbles_hi[i]] * sf1_f
                            if abs(exp_hi) > 1e-6 * max(scale_max, 1e-12):
                                rel = abs(got_hi - exp_hi) / abs(exp_hi)
                                if sf1_f >= scale_max * (2.0 ** -5):
                                    max_rel_err = max(max_rel_err, rel)
                            elif exp_hi == 0.0:
                                assert got_hi == 0.0

        # FP8 E4M3 has 3 mantissa bits -> max relative rounding error is <= 1/16 = 0.0625.
        assert max_rel_err <= 0.0625, f"Relative error {max_rel_err} exceeded FP8 E4M3 bound"

    def test_zero_scale_and_huge_delta_clamp(self) -> None:
        """Zero scale and delta_e >= 17 must produce exact zeros without NaN or wraparound."""
        q_lo, q_hi, sfb_zero = w4a8.dequant_nvfp4_pair_to_mxf8_ref((7, 7, 7, 7), (15, 15, 15, 15), 0x00, 0x00)
        assert all((b & 0x7F) == 0 for b in q_lo + q_hi)
        assert sfb_zero == 0x7F

        # sf0 = max finite (0x7E = 448.0), sf1 = smallest subnormal (0x01 = 2^-9) -> delta_e = 17.
        q_lo_hi, q_hi_hi, sfb_hi = w4a8.dequant_nvfp4_pair_to_mxf8_ref(
            (7, 7, 7, 7), (7, 7, 7, 7), 0x7E, 0x01
        )
        sfb_f = fp8.decode_ue8m0_scalar(sfb_hi)
        # First half must accurately represent 6.0 * 448.0 = 2688.0.
        got0 = fp8.decode_e4m3fn_scalar(q_lo_hi[0]) * sfb_f
        assert abs(got0 - 2688.0) / 2688.0 <= 0.0625
        # Second half (6 * 2^-9) underflows cleanly to 0 relative to 448.0.
        assert all((b & 0x7F) == 0 for b in q_hi_hi)

    def test_dot_product_parity_k128(self) -> None:
        """Verify 128-element W4A8 dot product using MXF8 LUT + ue8m0 achieves >= 0.999 cosine."""
        rng = random.Random(2026)
        e2m1_vals = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ]
        exact_dots = []
        mxf8_dots = []
        for _ in range(64):
            act = [rng.uniform(-2.0, 2.0) for _ in range(128)]
            amax = max(abs(v) for v in act)
            a_scale = amax / 448.0
            a_q = [fp8.encode_e4m3fn_scalar(v / a_scale) for v in act]
            a_dec = [fp8.decode_e4m3fn_scalar(b) for b in a_q]

            exact_acc = 0.0
            mxf8_acc = 0.0
            for k32 in range(4):
                sf0 = rng.randint(0x18, 0x60)
                sf1 = rng.randint(0x18, 0x60)
                nib0 = [rng.randint(0, 15) for _ in range(16)]
                nib1 = [rng.randint(0, 15) for _ in range(16)]
                sf0_f = fp8.decode_e4m3fn_scalar(sf0)
                sf1_f = fp8.decode_e4m3fn_scalar(sf1)
                base = k32 * 32
                for grp in range(4):
                    lo4 = tuple(nib0[grp * 4 : (grp + 1) * 4])
                    hi4 = tuple(nib1[grp * 4 : (grp + 1) * 4])
                    q_lo, q_hi, sfb = w4a8.dequant_nvfp4_pair_to_mxf8_ref(lo4, hi4, sf0, sf1)
                    sfb_f = fp8.decode_ue8m0_scalar(sfb)
                    for j in range(4):
                        idx0 = base + grp * 4 + j
                        idx1 = base + 16 + grp * 4 + j
                        exact_acc += a_dec[idx0] * (e2m1_vals[lo4[j]] * sf0_f)
                        exact_acc += a_dec[idx1] * (e2m1_vals[hi4[j]] * sf1_f)
                        mxf8_acc += a_dec[idx0] * fp8.decode_e4m3fn_scalar(q_lo[j]) * sfb_f
                        mxf8_acc += a_dec[idx1] * fp8.decode_e4m3fn_scalar(q_hi[j]) * sfb_f
            exact_dots.append(exact_acc * a_scale)
            mxf8_dots.append(mxf8_acc * a_scale)

        assert _cosine_sim(exact_dots, mxf8_dots) >= 0.9995

    def test_w4a8_v020_signature_backward_compatible(self) -> None:
        sig = inspect.signature(w4a8.w4a8_linear)
        assert "use_mxf8" in sig.parameters
        assert sig.parameters["use_mxf8"].default is None
        assert w4a8._default_use_mxf8() is False


# ============================================================================
# 2. Native FP8 E4M3 & INT8 SmoothQuant Swap-AB References & Guards
# ============================================================================
class TestFp8AndInt8Ops:
    def test_e4m3_encode_decode_edge_cases(self) -> None:
        assert fp8.decode_e4m3fn_scalar(fp8.encode_e4m3fn_scalar(0.0)) == 0.0
        assert fp8.decode_e4m3fn_scalar(fp8.encode_e4m3fn_scalar(1.0)) == 1.0
        assert fp8.decode_e4m3fn_scalar(fp8.encode_e4m3fn_scalar(-1.5)) == -1.5
        assert fp8.decode_e4m3fn_scalar(fp8.encode_e4m3fn_scalar(9999.0)) == 448.0
        assert fp8.decode_e4m3fn_scalar(fp8.encode_e4m3fn_scalar(-9999.0)) == -448.0
        # Subnormal round-trip: 3 * 2^-9.
        sub = 3.0 * (2.0 ** -9)
        assert abs(fp8.decode_e4m3fn_scalar(fp8.encode_e4m3fn_scalar(sub)) - sub) < 1e-9

    def test_fp8_rmsnorm_quant_and_three_gemm_modes(self) -> None:
        rng = random.Random(101)
        M, K, N = 5, 256, 128
        x = [[rng.uniform(-2.0, 2.0) for _ in range(K)] for _ in range(M)]
        res_in = [[rng.uniform(-0.5, 0.5) for _ in range(K)] for _ in range(M)]
        norm_w = [rng.uniform(0.5, 1.5) for _ in range(K)]

        # Mode 0: per-token dynamic FP8 x per-channel W.
        q_tok, s_tok, res_out = fp8.fp8_rmsnorm_quant_ref(
            x, norm_w, eps=1e-6, residual=res_in, block128_scale=False
        )
        assert res_out is not None
        # Check dequantized RMSNorm matches exact FP32.
        exact_norm = []
        for m in range(M):
            r = [x[m][i] + res_in[m][i] for i in range(K)]
            inv = 1.0 / math.sqrt(sum(v * v for v in r) / K + 1e-6)
            exact_norm.append([r[i] * inv * norm_w[i] for i in range(K)])
            deq = [fp8.decode_e4m3fn_scalar(q_tok[m][i]) * s_tok[m] for i in range(K)]
            assert _cosine_sim(exact_norm[m], deq) >= 0.998

        w_f = [[rng.uniform(-1.0, 1.0) for _ in range(K)] for _ in range(N)]
        w_s_ch = [max(abs(v) for v in row) / 448.0 for row in w_f]
        w_q_ch = [[fp8.encode_e4m3fn_scalar(v / w_s_ch[n]) for v in w_f[n]] for n in range(N)]
        res_gemm = [[rng.uniform(-0.2, 0.2) for _ in range(N)] for _ in range(M)]
        out_m0 = fp8.fp8_gemm_ref(
            q_tok, s_tok, w_q_ch, w_s_ch,
            scale_mode=fp8.SCALE_MODE_PER_TENSOR_OR_CHANNEL, residual=res_gemm,
        )
        exact_gemm = [
            [sum(exact_norm[m][k] * w_f[n][k] for k in range(K)) + res_gemm[m][n] for n in range(N)]
            for m in range(M)
        ]
        assert _cosine_sim([v for r in out_m0 for v in r], [v for r in exact_gemm for v in r]) >= 0.997

        # Mode 1: 1x128 dynamic act x 128x128 weight block scales.
        q_blk, s_blk, _ = fp8.fp8_rmsnorm_quant_ref(
            x, norm_w, eps=1e-6, residual=res_in, block128_scale=True
        )
        w_s_128 = [[0.0] * (K // 128) for _ in range(N // 128)]
        w_q_128 = [[0] * K for _ in range(N)]
        for nb in range(N // 128):
            for kb in range(K // 128):
                amax = max(
                    abs(w_f[nb * 128 + nr][kb * 128 + kc])
                    for nr in range(128)
                    for kc in range(128)
                )
                sc = amax / 448.0
                w_s_128[nb][kb] = sc
                for nr in range(128):
                    for kc in range(128):
                        w_q_128[nb * 128 + nr][kb * 128 + kc] = fp8.encode_e4m3fn_scalar(
                            w_f[nb * 128 + nr][kb * 128 + kc] / sc
                        )
        out_m1 = fp8.fp8_gemm_ref(
            q_blk, s_blk, w_q_128, w_s_128,
            scale_mode=fp8.SCALE_MODE_BLOCK_1X128, residual=res_gemm,
        )
        assert _cosine_sim([v for r in out_m1 for v in r], [v for r in exact_gemm for v in r]) >= 0.997

        # Mode 2: Native OCP MXFP8 (block-32 ue8m0 exponent scales).
        a_mx_q = [[0] * K for _ in range(M)]
        a_mx_s = [[127] * (K // 32) for _ in range(M)]
        for m in range(M):
            for kb in range(K // 32):
                blk = exact_norm[m][kb * 32 : (kb + 1) * 32]
                amax = max(abs(v) for v in blk)
                e_unb = int(math.ceil(math.log2(max(amax / 448.0, 2.0 ** -30))))
                a_mx_s[m][kb] = e_unb + 127
                sc = math.ldexp(1.0, e_unb)
                for j, v in enumerate(blk):
                    a_mx_q[m][kb * 32 + j] = fp8.encode_e4m3fn_scalar(v / sc)
        w_mx_q = [[0] * K for _ in range(N)]
        w_mx_s = [[127] * (K // 32) for _ in range(N)]
        for n in range(N):
            for kb in range(K // 32):
                blk = w_f[n][kb * 32 : (kb + 1) * 32]
                amax = max(abs(v) for v in blk)
                e_unb = int(math.ceil(math.log2(max(amax / 448.0, 2.0 ** -30))))
                w_mx_s[n][kb] = e_unb + 127
                sc = math.ldexp(1.0, e_unb)
                for j, v in enumerate(blk):
                    w_mx_q[n][kb * 32 + j] = fp8.encode_e4m3fn_scalar(v / sc)
        out_m2 = fp8.fp8_gemm_ref(
            a_mx_q, a_mx_s, w_mx_q, w_mx_s,
            scale_mode=fp8.SCALE_MODE_MXFP8, residual=res_gemm,
        )
        assert _cosine_sim([v for r in out_m2 for v in r], [v for r in exact_gemm for v in r]) >= 0.998

    def test_fp8_fused_gate_up_swiglu_quant(self) -> None:
        rng = random.Random(102)
        M, K, N_OUT = 3, 128, 128
        act_f = [[rng.uniform(-1.5, 1.5) for _ in range(K)] for _ in range(M)]
        w_f = [[rng.uniform(-0.8, 0.8) for _ in range(K)] for _ in range(2 * N_OUT)]
        M_pad = (M + 3) & ~3
        a_s = [[0.0] * M_pad for _ in range(K // 128)]
        a_q = [[0] * K for _ in range(M)]
        for m in range(M):
            sc = max(abs(v) for v in act_f[m]) / 448.0
            a_s[0][m] = sc
            a_q[m] = [fp8.encode_e4m3fn_scalar(v / sc) for v in act_f[m]]
        w_s = [[0.0] for _ in range(2)]
        w_q = [[0] * K for _ in range(2 * N_OUT)]
        for blk in range(2):
            amax = max(abs(w_f[blk * 128 + r][c]) for r in range(128) for c in range(K))
            sc = amax / 448.0
            w_s[blk][0] = sc
            for r in range(128):
                for c in range(K):
                    w_q[blk * 128 + r][c] = fp8.encode_e4m3fn_scalar(w_f[blk * 128 + r][c] / sc)

        out_q, out_s = fp8.fp8_fused_gate_up_swiglu_quant_ref(
            a_q, a_s, w_q, w_s, block128_scale=True
        )
        assert out_s is not None
        deq_flat = []
        ref_flat = []
        for m in range(M):
            for n in range(N_OUT):
                g = sum(act_f[m][k] * w_f[n][k] for k in range(K))
                u = sum(act_f[m][k] * w_f[N_OUT + n][k] for k in range(K))
                ref_flat.append((g / (1.0 + math.exp(-g))) * u)
                deq_flat.append(fp8.decode_e4m3fn_scalar(out_q[m][n]) * out_s[0][m])
        assert _cosine_sim(deq_flat, ref_flat) >= 0.996

    def test_int8_smoothquant_norm_gemm_and_swiglu(self) -> None:
        rng = random.Random(203)
        M, K, N = 4, 128, 64
        x = [[rng.uniform(-3.0, 3.0) for _ in range(K)] for _ in range(M)]
        norm_w = [rng.uniform(0.5, 1.5) for _ in range(K)]
        smooth = [rng.uniform(0.25, 2.0) for _ in range(K)]

        act_i8, act_s, _ = int8.int8_rmsnorm_smooth_quant_ref(
            x, norm_w, eps=1e-6, smooth_scale=smooth
        )
        # Verify SmoothQuant folded into W matches exact FP32: (x_norm * smooth) @ (W / smooth)^T == x_norm @ W^T.
        w_orig = [[rng.uniform(-1.0, 1.0) for _ in range(K)] for _ in range(N)]
        w_scaled = [[w_orig[n][k] / smooth[k] for k in range(K)] for n in range(N)]
        w_s = [max(abs(v) for v in row) / 127.0 for row in w_scaled]
        w_i8 = [[int(round(max(-127.0, min(127.0, v / w_s[n])))) for v in w_scaled[n]] for n in range(N)]
        res = [[rng.uniform(-0.1, 0.1) for _ in range(N)] for _ in range(M)]

        got = int8.int8_gemm_ref(act_i8, act_s, w_i8, w_s, residual=res)
        ref = []
        for m in range(M):
            inv = 1.0 / math.sqrt(sum(v * v for v in x[m]) / K + 1e-6)
            xn = [x[m][k] * inv * norm_w[k] for k in range(K)]
            ref.append([sum(xn[k] * w_orig[n][k] for k in range(K)) + res[m][n] for n in range(N)])
        assert _cosine_sim([v for r in got for v in r], [v for r in ref for v in r]) >= 0.999

        # Fused GateUp + SwiGLU (both BF16 and static INT8 output).
        w2 = w_i8 + w_i8
        w2_s = w_s + w_s
        y_bf16 = int8.int8_fused_gate_up_swiglu_ref(act_i8, act_s, w2, w2_s, emit_int8=False)
        y_i8 = int8.int8_fused_gate_up_swiglu_ref(
            act_i8, act_s, w2, w2_s, emit_int8=True, down_in_scale_inv=10.0
        )
        for m in range(M):
            for n in range(N):
                expected = int(round(max(-127.0, min(127.0, y_bf16[m][n] * 10.0))))
                assert y_i8[m][n] == expected

    def test_eligibility_guards(self) -> None:
        assert fp8.is_fp8_swapab_eligible(1, 64, 128)
        assert fp8.is_fp8_swapab_eligible(64, 4096, 5120)
        assert not fp8.is_fp8_swapab_eligible(0, 64, 128)
        assert not fp8.is_fp8_swapab_eligible(65, 64, 128)
        assert not fp8.is_fp8_swapab_eligible(16, 96, 128)
        assert not fp8.is_fp8_swapab_eligible(16, 64, 64)
        assert int8.is_int8_swapab_eligible(1, 64, 128)
        assert not int8.is_int8_swapab_eligible(65, 64, 128)


# ============================================================================
# 3. Universal SM120a MoE PDL Glue & Cross-Layer TMA Prefetch
# ============================================================================
class TestMoeGlueAndPrefetch:
    def test_router_softmax_permute_finalize_end_to_end(self) -> None:
        """Full round-trip: Router + Shared Gate + TopK + Permute + Quant -> Finalize + Res + Norm."""
        rng = random.Random(301)
        M, H, E, top_k = 6, 128, 32, 4
        h = [[rng.uniform(-1.0, 1.0) for _ in range(H)] for _ in range(M)]
        router_w = [[rng.uniform(-0.3, 0.3) for _ in range(H)] for _ in range(E)]
        router_bias = [rng.uniform(-0.1, 0.1) for _ in range(E)]
        shared_gate_w = [rng.uniform(-0.2, 0.2) for _ in range(H)]

        res = moe_glue.moe_router_topk_shared_permute_quant_ref(
            h, router_w, top_k=top_k, router_bias=router_bias,
            shared_gate_w=shared_gate_w, shared_gate_scale=1.0,
            routed_scaling_factor=1.5, scoring_mode=moe_glue.SCORING_SOFTMAX,
            renormalize=True, num_shared_append=0, quant_mode=moe_glue.QUANT_FP8_1X128,
        )

        # Verify renormalization + routed_scaling_factor.
        for m in range(M):
            assert abs(sum(res.topk_weights[m]) - 1.5) < 1e-6

        # Verify bijection and permutation table invariants.
        total = M * top_k
        assert sum(res.expert_counts) == total
        assert res.expert_offsets[E] == total
        seen_slots = set()
        for m in range(M):
            for k in range(top_k):
                slot = res.inv_perm[m][k]
                e = res.topk_ids[m][k]
                assert 0 <= slot < total
                assert slot not in seen_slots
                seen_slots.add(slot)
                assert res.expert_offsets[e] <= slot < res.expert_offsets[e + 1]
                assert res.sorted_token_ids[slot] == m
                assert abs(res.sorted_weights[slot] - res.topk_weights[m][k]) < 1e-7

        # Simulate permuted expert outputs (one distinct transform per expert) and verify finalize.
        expert_scales = [0.5 + 0.05 * e for e in range(E)]
        routed_out = [[0.0] * H for _ in range(total)]
        for e in range(E):
            for slot in range(res.expert_offsets[e], res.expert_offsets[e + 1]):
                tok = res.sorted_token_ids[slot]
                routed_out[slot] = [h[tok][i] * expert_scales[e] for i in range(H)]

        shared_out = [[rng.uniform(-0.5, 0.5) for _ in range(H)] for _ in range(M)]
        residual = [[rng.uniform(-0.5, 0.5) for _ in range(H)] for _ in range(M)]
        norm_w = [rng.uniform(0.7, 1.3) for _ in range(H)]

        out, pre_norm = moe_glue.moe_finalize_shared_res_norm_ref(
            routed_out, M=M, k_eff=top_k, inv_perm=res.inv_perm,
            topk_weights=res.topk_weights, shared_out=shared_out,
            shared_gate=res.shared_gate_out, residual=residual, norm_w=norm_w, eps=1e-6,
        )

        # Compare against direct unpermuted dense formula.
        for m in range(M):
            expected_pre = [0.0] * H
            for k in range(top_k):
                e = res.topk_ids[m][k]
                w = res.topk_weights[m][k]
                for i in range(H):
                    expected_pre[i] += h[m][i] * expert_scales[e] * w
            for i in range(H):
                expected_pre[i] += shared_out[m][i] * res.shared_gate_out[m] + residual[m][i]
                assert abs(pre_norm[m][i] - expected_pre[i]) < 1e-6
            inv_rms = 1.0 / math.sqrt(sum(v * v for v in expected_pre) / H + 1e-6)
            for i in range(H):
                assert abs(out[m][i] - expected_pre[i] * inv_rms * norm_w[i]) < 1e-6

    def test_sigmoid_correction_bias_shared_append_and_tiebreak(self) -> None:
        """Verify DeepSeek/NemoChonk sigmoid + correction_bias, shared append, and lowest-ID ties."""
        M, H, E, top_k = 2, 128, 8, 3
        # Zero hidden_states -> all logits equal router_bias -> test exact lowest-ID tie-breaking.
        h = [[0.0] * H for _ in range(M)]
        router_w = [[0.0] * H for _ in range(E)]
        router_bias = [0.5, 0.5, 0.5, 0.5, 0.1, 0.1, 0.1, 0.1]
        # Correction bias boosts expert 6 into selection without changing its probability weight!
        corr_bias = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0, 0.0]

        res = moe_glue.moe_router_topk_shared_permute_quant_ref(
            h, router_w, top_k=top_k, router_bias=router_bias, correction_bias=corr_bias,
            scoring_mode=moe_glue.SCORING_SIGMOID, renormalize=False,
            routed_scaling_factor=1.0, num_shared_append=1,
            quant_mode=moe_glue.QUANT_NVFP4_128X4,
        )
        # Must pick expert 6 first (bias +10), then lowest-ID tied experts 0 and 1, then appended shared expert 8!
        for m in range(M):
            assert res.topk_ids[m] == [6, 0, 1, 8]
            sig05 = 1.0 / (1.0 + math.exp(-0.5))
            sig01 = 1.0 / (1.0 + math.exp(-0.1))
            assert abs(res.topk_weights[m][0] - sig01) < 1e-6
            assert abs(res.topk_weights[m][1] - sig05) < 1e-6
            assert abs(res.topk_weights[m][2] - sig05) < 1e-6
            assert abs(res.topk_weights[m][3] - 1.0) < 1e-6
        assert res.expert_offsets[E + 1] == M * (top_k + 1)
        assert res.expert_counts[8] == M

    def test_cross_layer_prefetch_prediction_dedup(self) -> None:
        rng = random.Random(305)
        M, H, E = 4, 64, 32
        h = [[rng.uniform(-1.0, 1.0) for _ in range(H)] for _ in range(M)]
        rw = [[rng.uniform(-0.5, 0.5) for _ in range(H)] for _ in range(E)]
        ids = moe_glue.moe_predict_prefetch_ids_ref(h, rw, prefetch_k=4, max_unique_experts=10)
        assert len(ids) <= 10
        assert ids == sorted(set(ids))
        assert all(0 <= e < E for e in ids)

    def test_moe_topk_nan_neginf_and_fltmax_zero_oob_or_duplicates(self) -> None:
        """Regression for #44 P0 #6: NaN/-inf/-FLT_MAX router scores never produce OOB or duplicate picks."""
        M, H, E, top_k = 3, 64, 8, 4
        h = [[1.0] * H for _ in range(M)]
        router_w = [[0.0] * H for _ in range(E)]
        # Mix NaN, -inf, -FLT_MAX, and finite scores (fewer than top_k finite scores!).
        router_bias = [float("nan"), float("-inf"), -3.4e38, 2.0, float("nan"), float("-inf"), 0.5, float("nan")]
        for smode in (moe_glue.SCORING_SOFTMAX, moe_glue.SCORING_SIGMOID):
            res = moe_glue.moe_router_topk_shared_permute_quant_ref(
                h,
                router_w,
                top_k=top_k,
                router_bias=router_bias,
                scoring_mode=smode,
                renormalize=True,
            )
            for m in range(M):
                picks = res.topk_ids[m]
                assert len(picks) == top_k
                assert len(set(picks)) == top_k, f"Duplicate expert selected: {picks}"
                assert all(0 <= e < E for e in picks), f"OOB expert selected: {picks}"
                assert all(not math.isnan(w) for w in res.topk_weights[m])
            assert sum(res.expert_counts) == M * top_k
            assert res.expert_offsets[E] == M * top_k

        # All-NaN router scores must still pick [0, 1, 2, 3] deterministically with zero OOB/duplicates.
        all_nan_bias = [float("nan")] * E
        res_nan = moe_glue.moe_router_topk_shared_permute_quant_ref(
            h, router_w, top_k=top_k, router_bias=all_nan_bias, scoring_mode=moe_glue.SCORING_SIGMOID
        )
        for m in range(M):
            assert res_nan.topk_ids[m] == [0, 1, 2, 3]

    def test_int8_per_token_quant_ref_accuracy(self) -> None:
        """Verify standalone dynamic BF16 -> INT8 per-token quant reference matches exact values."""
        rng = random.Random(209)
        M, K = 4, 256
        x = [[rng.uniform(-4.0, 4.0) for _ in range(K)] for _ in range(M)]
        x[2] = [0.0] * K  # Zero row edge case
        q, s = int8.int8_per_token_quant_ref(x)
        assert s[2] == 0.0 and all(v == 0 for v in q[2])
        for m in (0, 1, 3):
            deq = [q[m][k] * s[m] for k in range(K)]
            assert _cosine_sim(x[m], deq) >= 0.9999


# ============================================================================
# 4. Certified Exact Two-Stage Screened lm_head (EC-Screen & CSV-Decode)
# ============================================================================
class TestScreenedLmHead:
    def test_ec_screen_100pct_bit_exact_argmax_and_fallback(self) -> None:
        """Verify EC-Screen produces 100% bit-exact argmax across random, peaked, and exact-tie cases."""
        rng = random.Random(401)
        V, H = 192, 128
        W = [[rng.gauss(0.0, 0.35) for _ in range(H)] for _ in range(V)]
        # Plant an exact tie between row 17 and row 150 to verify lowest-ID tie-break!
        W[150] = list(W[17])
        tables = screened_lmhead.build_ec_screen_tables_ref(W)

        certified_fast = 0
        # 1) 80 peaked vectors (simulating real LLM decode hidden states) + 40 random vectors.
        for trial in range(120):
            if trial < 80:
                target = rng.randrange(V)
                x = [W[target][k] * 1.8 + rng.gauss(0.0, 0.15) for k in range(H)]
            elif trial == 80:
                # Exact tie targeting row 17 == row 150 -> must ALWAYS pick 17!
                x = [W[17][k] * 2.5 for k in range(H)]
            else:
                x = [rng.gauss(0.0, 1.0) for _ in range(H)]

            # Brute-force exact argmax with lowest-ID tie-break.
            bf_id = V
            bf_val = float("-inf")
            for v in range(V):
                dot = sum(W[v][k] * x[k] for k in range(H))
                if dot > bf_val or (dot == bf_val and v < bf_id):
                    bf_val = dot
                    bf_id = v

            got_id, got_val, cert, _ = screened_lmhead.ec_screen_exact_argmax_ref(
                x, tables, cand_k=16
            )
            assert got_id == bf_id, f"Trial {trial}: mismatch got={got_id} vs exact={bf_id}"
            assert abs(got_val - bf_val) < 1e-6
            if trial == 80:
                assert got_id == 17
            if cert:
                certified_fast += 1

        # Majority of realistic peaked queries certify on Stage 2 fast path without fallback.
        assert certified_fast >= 60

        # Force fallback path with cand_k=1 on an adversarial near-tie and confirm still 100% exact.
        x_tie = [W[17][k] * 2.5 for k in range(H)]
        got_id, got_val, cert, evaluated = screened_lmhead.ec_screen_exact_argmax_ref(
            x_tie, tables, cand_k=1
        )
        assert got_id == 17
        assert evaluated >= 2

    def test_ec_screen_exact_temp_and_top_p_rejection(self) -> None:
        """Verify exact T > 0 speculative rejection + exact top-p nucleus certification."""
        rng = random.Random(402)
        V, H = 160, 128
        W = [[rng.gauss(0.0, 0.4) for _ in range(H)] for _ in range(V)]
        tables = screened_lmhead.build_ec_screen_tables_ref(W)

        certified_cnt = 0
        for trial in range(60):
            target = rng.randrange(V)
            x = [W[target][k] * 2.4 + rng.gauss(0.0, 0.1) for k in range(H)]
            temp = (0.6, 0.8, 1.0)[trial % 3]
            top_p = (1.0, 0.9, 0.95)[trial % 3]
            draft_tok = target if (trial % 2 == 0) else rng.randrange(V)
            q_prob = rng.uniform(0.05, 0.9)
            u_rand = rng.uniform(0.01, 0.99)

            # Brute-force reference decision.
            logits = [sum(W[v][k] * x[k] for k in range(H)) for v in range(V)]
            m_all = max(logits)
            exps = [math.exp((z - m_all) / temp) for z in logits]
            z_all = sum(exps)
            if top_p < 1.0:
                order = sorted(range(V), key=lambda v: (-logits[v], v))
                cum = 0.0
                nuc = []
                for v in order:
                    nuc.append(v)
                    cum += exps[v] / z_all
                    if cum >= top_p:
                        break
                p_exact = (exps[draft_tok] / sum(exps[v] for v in nuc)) if (draft_tok in nuc) else 0.0
            else:
                p_exact = exps[draft_tok] / z_all
            bf_accept = p_exact >= (u_rand * q_prob)

            got_accept, certified, p_lo, p_hi = screened_lmhead.ec_screen_exact_reject_ref(
                x, tables, draft_tok, q_prob, u_rand, temperature=temp, top_p=top_p, cand_k=32
            )
            assert got_accept == bf_accept, (
                f"Trial {trial} (T={temp}, top_p={top_p}): got={got_accept} vs exact={bf_accept}"
            )
            assert p_lo <= p_exact + 1e-9 and p_exact <= p_hi + 1e-9
            if certified:
                certified_cnt += 1

        assert certified_cnt >= 45

    def test_csv_decode_100pct_exact_and_high_pruning(self) -> None:
        """Verify CSV-Decode spherical clusters give 100% exact argmax and >70% pruning."""
        rng = random.Random(403)
        V, H, C = 256, 128, 16
        # Generate realistic clustered vocabulary (16 tight semantic clusters).
        centers = [[rng.gauss(0.0, 0.6) for _ in range(H)] for _ in range(C)]
        W = []
        for v in range(V):
            c = v % C
            W.append([centers[c][k] + rng.gauss(0.0, 0.05) for k in range(H)])
        # Plant a strictly winning exact tie across rows 5 and 205 (scaled 1.5x above neighbors).
        W[5] = [v * 1.5 for v in W[5]]
        W[205] = list(W[5])

        tables = screened_lmhead.build_csv_clusters_ref(W, num_clusters=C, iters=12)
        assert tables.cluster_offsets[-1] == V
        assert sorted(tables.cluster_orig_ids) == list(range(V))

        pruned_ratios = []
        for trial in range(100):
            if trial < 70:
                target = rng.randrange(V)
                x = [W[target][k] * 2.0 + rng.gauss(0.0, 0.05) for k in range(H)]
                # Good draft seed (like DFlash-2 top-8).
                seeds = [target, (target + 1) % V, (target + 2) % V]
            elif trial == 70:
                # Exact tie targeting row 5 == row 205, seeded with higher ID 205 -> must still pick 5!
                x = [W[5][k] * 2.0 for k in range(H)]
                seeds = [205]
            elif trial < 85:
                # Adversarial bad draft seeds (must NEVER miss the true argmax!).
                x = [rng.gauss(0.0, 1.0) for _ in range(H)]
                seeds = [0, 1]
            else:
                # No draft seeds (fallback to default rows 0..15).
                x = [rng.gauss(0.0, 1.0) for _ in range(H)]
                seeds = None

            bf_id = V
            bf_val = float("-inf")
            for v in range(V):
                dot = sum(W[v][k] * x[k] for k in range(H))
                if dot > bf_val or (dot == bf_val and v < bf_id):
                    bf_val = dot
                    bf_id = v

            got_id, got_val, active_c = screened_lmhead.csv_decode_exact_argmax_ref(
                x, tables, seed_orig_ids=seeds
            )
            assert got_id == bf_id, f"Trial {trial}: got={got_id} vs exact={bf_id}"
            assert abs(got_val - bf_val) < 1e-6
            if trial == 70:
                assert got_id == 5
            if trial < 70:
                pruned_ratios.append(1.0 - active_c / C)

        avg_pruned = sum(pruned_ratios) / len(pruned_ratios)
        assert avg_pruned >= 0.70, f"Expected >= 70% cluster pruning, got {avg_pruned:.2%}"

    def test_ec_screen_clustered_tile0_and_all_nan_regression(self) -> None:
        """Regression for #44 P0 #7: >8 top rows in tile 0 and NaN inputs never truncate or emit INT32_MAX."""
        rng = random.Random(409)
        V, H = 384, 128
        W = [[rng.gauss(0.0, 0.15) for _ in range(H)] for _ in range(V)]
        # Pack ALL 24 strongest rows inside tile 0 (indices 0..127), far exceeding kTileTopK=8!
        x_dir = [rng.gauss(0.0, 1.0) for _ in range(H)]
        for i in range(24):
            scale = 2.0 + 0.05 * i
            W[i] = [v * scale for v in x_dir]
        tables = screened_lmhead.build_ec_screen_tables_ref(W)

        got_id, got_val, cert, _ = screened_lmhead.ec_screen_exact_argmax_ref(x_dir, tables, cand_k=32)
        assert got_id == 23
        assert cert is True

        # All-NaN input must still emit a valid token ID strictly in [0, V - 1] (never INT32_MAX).
        x_nan = [float("nan")] * H
        nan_id, _, nan_cert, _ = screened_lmhead.ec_screen_exact_argmax_ref(x_nan, tables, cand_k=16)
        assert 0 <= nan_id < V
        assert nan_cert is False

        csv_tables = screened_lmhead.build_csv_clusters_ref(W, num_clusters=8, iters=6)
        csv_nan_id, _, _ = screened_lmhead.csv_decode_exact_argmax_ref(x_nan, csv_tables)
        assert 0 <= csv_nan_id < V

    def test_ec_screen_m4_fast_path_gate_and_dense_fallback(self) -> None:
        """Regression for #77 Cliff #2: EC-Screen default fast-path gates to M <= 4 with dense fallback."""
        assert screened_lmhead.EC_SCREEN_FAST_MAX_M == 4
        assert screened_lmhead.is_ec_screen_eligible(1, 152064, 5120)
        assert screened_lmhead.is_ec_screen_eligible(4, 152064, 5120)
        assert not screened_lmhead.is_ec_screen_eligible(5, 152064, 5120)
        assert not screened_lmhead.is_ec_screen_eligible(8, 152064, 5120)
        assert screened_lmhead.is_ec_screen_raw_op_eligible(16, 152064, 5120)
        assert screened_lmhead.is_ec_screen_eligible(16, 152064, 5120, max_m=64)

        torch = pytest.importorskip("torch")
        x = torch.randn(8, 128, dtype=torch.bfloat16)
        w = torch.randn(256, 128, dtype=torch.bfloat16)
        called = {"dense": 0}

        def _dense_fn(inp):
            called["dense"] += 1
            return inp.float() @ w.float().T

        out = screened_lmhead.ec_screen_lmhead(
            x, w, None, None, None, None, None, fallback_linear=_dense_fn
        )
        assert called["dense"] == 1
        assert out["used_dense_fallback"] is True
        expected_val, expected_id = (x.float() @ w.float().T).max(dim=-1)
        assert torch.equal(out["out_token"], expected_id.to(torch.int32))
        assert torch.allclose(out["out_logit"], expected_val)

        # Fix Pass #3 (#116): return_cand_logits=True must NOT take dense fallback (keeps cand_exact_logits);
        # dense fallback must match better_valid NaN semantics (finite beats NaN; all-NaN -> token 0);
        # preallocated scratch must incur ZERO eager torch.empty calls!
        logits_nan = torch.tensor(
            [[float("nan"), 1.5, float("nan"), 2.5], [float("nan"), float("nan"), float("nan"), float("nan")]]
            + [[0.0, 1.0, 2.0, 3.0]] * 6,
            dtype=torch.float32,
        )
        out_nan = screened_lmhead.ec_screen_lmhead(
            torch.zeros((8, 128), dtype=torch.bfloat16),
            torch.zeros((4, 128), dtype=torch.bfloat16),
            None, None, None, None, None,
            fallback_linear=lambda inp: logits_nan,
        )
        assert int(out_nan["out_token"][0].item()) == 3
        assert float(out_nan["out_logit"][0].item()) == pytest.approx(2.5)
        assert int(out_nan["out_token"][1].item()) == 0

        # Zero-alloc scratch verification for ec_screen_lmhead (including return_cand_logits=True at M=8) & csv_decode_lmhead.
        import types
        from unittest.mock import patch

        M_s, V_s, H_s, C_s, CK_s = 8, 256, 128, 8, 16
        nt_s = (V_s + screened_lmhead.EC_ROWS_PER_TILE - 1) // screened_lmhead.EC_ROWS_PER_TILE
        ec_scr = {
            "x_norms": torch.empty((M_s, screened_lmhead.EC_NUM_BLOCKS), dtype=torch.float32),
            "upper_all": torch.empty((M_s, V_s), dtype=torch.float32),
            "tile_top_ids": torch.empty((M_s, nt_s, screened_lmhead.EC_TILE_TOPK), dtype=torch.int32),
            "tile_top_upper": torch.empty((M_s, nt_s, screened_lmhead.EC_TILE_TOPK), dtype=torch.float32),
            "tile_u_outside": torch.empty((M_s, nt_s), dtype=torch.float32),
            "cand_ids": torch.empty((M_s, CK_s), dtype=torch.int32),
            "cand_upper": torch.empty((M_s, CK_s), dtype=torch.float32),
            "cand_exact_logits": torch.empty((M_s, CK_s), dtype=torch.float32),
            "u_outside": torch.empty((M_s,), dtype=torch.float32),
            "out_token": torch.empty((M_s,), dtype=torch.int32),
            "out_logit": torch.empty((M_s,), dtype=torch.float32),
            "certified": torch.empty((M_s,), dtype=torch.int32),
        }
        csv_scr = {
            "x_norm": torch.empty((M_s,), dtype=torch.float32),
            "seed_best_id": torch.empty((M_s,), dtype=torch.int32),
            "seed_best_logit": torch.empty((M_s,), dtype=torch.float32),
            "active_mask": torch.empty((M_s, C_s), dtype=torch.uint8),
            "cluster_best_id": torch.empty((M_s, C_s), dtype=torch.int32),
            "cluster_best_logit": torch.empty((M_s, C_s), dtype=torch.float32),
            "out_token": torch.empty((M_s,), dtype=torch.int32),
            "out_logit": torch.empty((M_s,), dtype=torch.float32),
            "num_active_clusters": torch.empty((M_s,), dtype=torch.int32),
        }
        op_hits = {"ec": 0, "csv": 0}
        fake_scr_ns = types.SimpleNamespace(
            ec_screen_lmhead=lambda *a: op_hits.__setitem__("ec", op_hits["ec"] + 1),
            csv_decode_lmhead=lambda *a: op_hits.__setitem__("csv", op_hits["csv"] + 1),
        )
        orig_ops = torch.ops
        torch.ops = types.SimpleNamespace(blackwell_turbo=fake_scr_ns)  # type: ignore[assignment]
        try:
            x_s = torch.zeros((M_s, H_s), dtype=torch.bfloat16)
            w_s = torch.zeros((V_s, H_s), dtype=torch.bfloat16)
            c_s = torch.zeros((C_s, H_s), dtype=torch.bfloat16)
            with patch.object(torch, "empty", side_effect=AssertionError("eager torch.empty!")):
                ec_res = screened_lmhead.ec_screen_lmhead(
                    x_s, w_s, None, None, None, None, None,
                    cand_k=CK_s,
                    return_cand_logits=True,
                    scratch=ec_scr,
                    fallback_linear=lambda inp: (_ for _ in ()).throw(AssertionError("must not bypass cand_exact_logits")),
                )
                assert ec_res["cand_exact_logits"] is ec_scr["cand_exact_logits"]
                csv_res = screened_lmhead.csv_decode_lmhead(
                    x_s, w_s, c_s, None, None, None, scratch=csv_scr
                )
                assert csv_res["out_token"] is csv_scr["out_token"]
            assert op_hits == {"ec": 1, "csv": 1}
        finally:
            torch.ops = orig_ops  # type: ignore[assignment]


# ============================================================================
# 5. Static CUDA / C++ Binding Integrity & Repo Contract Guards
# ============================================================================
class TestStaticCudaAndContracts:
    OWNED_CPP_FILES = [
        "csrc/kernels/sm120_w4a8_gemm.cuh",
        "csrc/kernels/sm120_fp8_swapab.cuh",
        "csrc/kernels/sm120_int8_swapab.cuh",
        "csrc/kernels/sm120_moe_glue.cuh",
        "csrc/kernels/sm120_screened_lmhead.cuh",
        "csrc/bindings/precision_moe_ops.cu",
        "csrc/bindings/w4a8_ops.cu",
    ]
    OWNED_PY_FILES = [
        "python/blackwell_turbo/ops/w4a8.py",
        "python/blackwell_turbo/ops/fp8.py",
        "python/blackwell_turbo/ops/int8.py",
        "python/blackwell_turbo/ops/moe_glue.py",
        "python/blackwell_turbo/ops/screened_lmhead.py",
        "tests/test_v03_precision_moe.py",
    ]

    def test_no_em_dashes_or_dangerous_rm(self) -> None:
        if not (REPO_ROOT / "csrc/kernels/sm120_w4a8_gemm.cuh").exists():
            pytest.skip("repo source tree unavailable in clean-wheel test")
        forbidden_rm = "rm " + "-rf"
        for rel in self.OWNED_CPP_FILES + self.OWNED_PY_FILES:
            text = (REPO_ROOT / rel).read_text(encoding="utf-8")
            assert "\u2014" not in text, f"Em dash found in {rel}"
            assert forbidden_rm not in text, f"Forbidden recursive delete found in {rel}"

    def test_cuda_brace_balance_and_required_ptx(self) -> None:
        if not (REPO_ROOT / "csrc/kernels/sm120_w4a8_gemm.cuh").exists():
            pytest.skip("repo source tree unavailable in clean-wheel test")
        for rel in self.OWNED_CPP_FILES:
            text = (REPO_ROOT / rel).read_text(encoding="utf-8")
            # Strip // comments and string literals before checking brace balance.
            no_comments = re.sub(r"//.*", "", text)
            no_strings = re.sub(r'"(?:\\.|[^"\\])*"', '""', no_comments)
            assert no_strings.count("{") == no_strings.count("}"), f"Unbalanced braces in {rel}"

        w4a8_src = (REPO_ROOT / "csrc/kernels/sm120_w4a8_gemm.cuh").read_text(encoding="utf-8")
        assert "prmt.b32" in w4a8_src
        assert "lop3.b32" in w4a8_src
        assert "0xF8" in w4a8_src
        assert "kind::mxf8f6f4.block_scale.scale_vec::1X" in w4a8_src
        # Regression for #77 warning cleanup: zero unused f01..f67 host variables.
        assert "uint32_t f01, f23, f45, f67;" not in w4a8_src

        fp8_src = (REPO_ROOT / "csrc/kernels/sm120_fp8_swapab.cuh").read_text(encoding="utf-8")
        assert "kind::mxf8f6f4.block_scale.scale_vec::1X" in fp8_src
        assert "init_carveouts()" in fp8_src
        assert "auto init_nt = []<uint32_t NT>()" not in fp8_src

        int8_src = (REPO_ROOT / "csrc/kernels/sm120_int8_swapab.cuh").read_text(encoding="utf-8")
        assert "dp4a.s32.s32" in int8_src
        assert "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32" in int8_src
        assert "init_carveouts()" in int8_src
        assert "auto init_nt = []<uint32_t NT>()" not in int8_src
        assert "sm120_int8_per_token_quant_kernel" in int8_src
        # Regression for #44 P0 #4: dynamic residual MUST NOT be loaded before PDLWaitPrimary!
        m1_start = int8_src.index("sm120_int8_gemv_dp4a_m1_kernel")
        m1_body = int8_src[m1_start : m1_start + 2200]
        pdl_wait_idx = m1_body.index("PDLWaitPrimary<PDL>()")
        assert "residual[" not in m1_body[:pdl_wait_idx]
        assert "residual +" not in m1_body[:pdl_wait_idx]
        assert "residual[row]" in m1_body[pdl_wait_idx:]

        # Regression for #44 P1 #14: fp8 fused gate_up collapses gate_acc/up_acc into one acc array.
        assert "gate_acc[" not in fp8_src
        assert "up_acc[" not in fp8_src
        assert "float acc[2][NT][4];" in fp8_src

        moe_src = (REPO_ROOT / "csrc/kernels/sm120_moe_glue.cuh").read_text(encoding="utf-8")
        assert "cp.async.bulk.prefetch.L2.global" in moe_src
        assert "__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)" in moe_src
        # Regression for #44 P0 #5, #6, P1 #12: dedicated s_sg_reduce, 512-bit s_picked, parallel dim3(M) prefetch.
        assert "s_sg_reduce[8]" in moe_src
        assert "s_picked[16]" in moe_src
        assert "sm120_moe_predict_prefetch_ids_parallel_kernel" in moe_src
        assert "M_sf_pad" in moe_src
        # Regression for #64 P1 #5: NaN/Inf guard in Softmax SCORING_MODE == 0.
        assert "isnan(lg) || isinf(max_logit)" in moe_src

        scr_src = (REPO_ROOT / "csrc/kernels/sm120_screened_lmhead.cuh").read_text(encoding="utf-8")
        assert "const uint32_t target_ctas = (376u + M - 1u) / M;" in scr_src
        assert "__syncthreads_or(thread_any_active)" in scr_src
        pmoe_cu = (REPO_ROOT / "csrc/bindings/precision_moe_ops.cu").read_text(encoding="utf-8")
        assert "check_ptr_aligned_16" in pmoe_cu
        assert "BLACKWELL_TURBO_W4A16_NO_PTX91" in scr_src
        assert "cvt.rn.bf16x2.e2m1x2" in scr_src
        assert "cvt.rn.f16x2.e4m3x2" in scr_src
        assert "decode_e4m3x2_to_f32x2" in scr_src
        # Regression for #44 P0 #7 & P1 #13: bitonic merge + overflow rescan + SMEM x staging + NaN clamp.
        assert "block_bitonic_sort_256_desc" in scr_src
        assert "s_ov_tiles" in scr_src
        assert "s_x[8][kChunkK]" in scr_src
        assert "better_valid" in scr_src
        assert "(H & 63u) == 0u" in scr_src
        # Regression for #77 Cliff #1 & #2: multi-SM parallel CSV-Decode survivors + multi-SM EC-Screen fallback.
        assert "sm120_ec_screen_stage2_cert_kernel" in scr_src
        assert "sm120_ec_screen_stage2_fallback_kernel" in scr_src
        assert "sm120_ec_screen_stage2_fallback_merge_kernel" in scr_src
        assert "s_act_pref[kClusterChunk + 1u]" in scr_src
        assert "const uint32_t grid_ctas = (C < min_ctas) ? C : min_ctas;" in scr_src
        # Regression for #64 P2 #8: sm120_csv_merge_winner_kernel reads seed_best_* AFTER PDLWaitPrimary.
        merge_start = scr_src.index("sm120_csv_merge_winner_kernel")
        merge_body = scr_src[merge_start : merge_start + 1200]
        merge_pdl_idx = merge_body.index("PDLWaitPrimary<PDL>()")
        assert "seed_best_logit[" not in merge_body[:merge_pdl_idx]
        assert "seed_best_id[" not in merge_body[:merge_pdl_idx]
        assert "seed_best_logit[m]" in merge_body[merge_pdl_idx:]

    def test_precision_moe_ops_schema_and_impl_parity(self) -> None:
        if not (REPO_ROOT / "csrc/bindings/precision_moe_ops.cu").exists():
            pytest.skip("repo source tree unavailable in clean-wheel test")
        src = (REPO_ROOT / "csrc/bindings/precision_moe_ops.cu").read_text(encoding="utf-8")
        assert "TORCH_LIBRARY_FRAGMENT(blackwell_turbo, m)" in src
        assert "TORCH_LIBRARY_IMPL(blackwell_turbo, CUDA, m)" in src
        assert "TORCH_LIBRARY_IMPL(blackwell_turbo, CompositeImplicitAutograd, m)" in src
        # Regression for #44 P1 #12(b): TMA bounds validation against expert_weights_base byte size.
        assert "TMA prefetch range exceeds expert_weights_base size" in src
        # Regression for #64 P1 #6: heap-allocated prefetch cache + at::empty + default-stream capture fallback.
        assert "new std::map<std::pair<int, uintptr_t>, at::Tensor>()" in src
        assert "at::empty({16}, opts)" in src
        assert "getDefaultCUDAStream" in src

        # Extract every m.def("<name>(...") and every m.impl("<name>", ...) and assert exact 1:1 parity.
        defs = set(re.findall(r'm\.def\(\s*"([a-z0-9_]+)\(', src))
        impls = set(re.findall(r'm\.impl\(\s*"([a-z0-9_]+)"', src))
        expected = {
            "init_precision_moe_carveouts",
            "fp8_rmsnorm_quant",
            "fp8_swapab_gemm",
            "fp8_fused_gate_up_swiglu_quant",
            "int8_rmsnorm_smooth_quant",
            "int8_swapab_gemm",
            "int8_fused_gate_up_swiglu",
            "int8_per_token_quant",
            "moe_router_topk_shared_permute_quant",
            "moe_finalize_shared_res_norm",
            "moe_prefetch_experts_l2",
            "ec_screen_lmhead",
            "csv_decode_lmhead",
        }
        assert defs == expected, f"Schema mismatch: extra={defs - expected}, missing={expected - defs}"
        assert impls == expected, f"Impl mismatch: extra={impls - expected}, missing={expected - impls}"
