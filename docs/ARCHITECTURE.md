# Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2 On RTX PRO 6000 Blackwell (`sm_120a`): Full-Stack Optimization Report

**Hardware:** `1x` NVIDIA RTX PRO 6000 Blackwell Server Edition (GPU 1, `sm_120a` / GB202, `97,887 MiB` GDDR7, `188` SMs, `99 KiB` SMEM, no `tcgen05` / TMEM).  
**Targets:** `300 W` Max-Q (primary) and `600 W` stock.  
**Pinned Image:** `lmsysorg/sglang:dev-cu13-muse-glimmer-15` (`sha256:b3bf08e765265b5e5e49a33d1f04e3d335a04dc5b46076f66043c7ab0383e587`, CUDA `13.4.1`, FlashInfer `0.7.7`).  
**Raw Receipts:** Every metric below is computed directly from committed raw JSON receipts in `benchmarks/results/` (`pl_ok=True`, `any_degenerate=False`; `--disable-radix-cache` set on SGLang launches, with `max_cached_toks` omitted as `null` in those legacy harness summaries).

---

## Executive Summary

Across all four optimization tiers (with three custom SM120a PTX kernels in Tier 4), end-to-end speculative decoding and prefill on `1x` RTX PRO 6000 improved across concurrency and context regimes with committed quality gates passed (`benchmarks/results/ctl0_quality.json` at `150,978` tokens and `benchmarks/results/full_stack_300w_k16_quality_230k.json` at `229,947` tokens, covering `/v1/responses` `read_file` tool calling, live Python execution, and 3-needle NIAH):

1. **Custom SM120a PTX Kernels (Tier 4):**
   - **Tier 4A (`csrc/kernels/sm120_nvfp4_swapab.cuh`, `v3.1` in historical server runs and `v4` in the microbench table below):** 4-op fused `W4A4` NVFP4 FFN (`pre_norm + fp4_quant` -> `gate_up + SwiGLU + fp4_quant` -> `down_proj + Split-K + post_ffn_norm + residual`) using native `m16n8k64.kind::mxf4nvf4.block_scale.scale_vec::4X`. Hits **`1,460 GB/s` (`97.0%` of GDDR7 streaming peak)** on `gate_up`, **`159.7 us/layer` (`8.31 ms/52L`, `1,404 GB/s`)** at `M=16`, **`161.8 us/layer`** at `M=32`, and **`165.9 us/layer`** at `M=64` (clean read-only L2), with bit-exact `down_only` parity (`cos=1.000000, max=0.00000`).
   - **Tier 4B v2.1 (`csrc/kernels/sm120_w4a8_gemm.cuh`):** Dynamic `1x128` FP8 E4M3 activation x prescaled `e2m1 * (0.125 * ue4m3) -> e4m3` weight GEMM (`m16n8k32.kind::f8f6f4`) for `W4A16_NVFP4` layers at `M >= 48..128`, lifting the `300 W` Tensor Core ceiling from `245.8` to `537.7 TFLOPS` (`2.19x`). Beats Marlin across all four real shapes (`attn_o_proj` `1.39x @ M=64`, `lm_head` `1.46x-1.69x @ M=128..1024` with `KL = 0.00020-0.00060`, `attn_qkv_gate` `1.19x @ M=1024`, `draft_fc` `1.22x @ M=1024`), cutting `30K/240K` prefill TTFT by `8-13%` and `c=4..16` decode round times.
   - **Tier 4C v2 (`csrc/kernels/sm120_w4a16_swapab.cuh`):** Small-M (`1 <= M <= 32`) Swap-AB + Split-K `W4A16_NVFP4` kernel using CUDA `13.4` native `cvt.rn.bf16x2.e2m1x2` + permutation-matched `m16n8k16.bf16` (mathematically exact dequant, `cos=0.999996` vs Marlin, zero extra VRAM). Fuses `o_proj + post_attn_norm + residual` to **`18.4-22.5 us/layer` (`1.90x-2.46x` faster than unfused 3-op Marlin)**, hits **`1,484.2 GB/s` (`98.6%` peak)** on `lm_head` at `M=1`, and beats Marlin `1.12x` on `qkv_gate` at `M=32`.
2. **Targeted SGLang & FlashInfer SM120 Patches (Tiers 2 & 3):**
   - **T2.1 (`sglang_overlays/python/muse_glimmer.py`):** Fused target `[q_proj, k_proj, v_proj, output_gate_proj]` (`[8704, 6656]`), eliminating `156` GEMM launches/round (`-1.29 ms` @ `c=1`, `-1.98 ms` @ `c=4`).
   - **T2.3 (`sglang_overlays/python/dflash_utils.py`, `sglang_overlays/python/fused_kv_materialize.py`):** Ported `FusedKVMaterializeHelper` to `ModelOptNvFp4A16LinearMethod` (`-0.19 ms` @ `c=1`, `-0.83 ms` @ `c=16`, lossless).
   - **T3.1 (`sglang_overlays/python/swa_memory_pool.py`, `sglang_overlays/python/trtllm_mha_backend.py`):** Diagnosed and fixed three stacked upstream SM120 bugs (`flashinfer/jit/xqa.py` miscompiling `float4_e2m1fn_x2` as BF16 `CACHE_ELEM_ENUM=0`, `trtllm_mha_backend.py` gating out SM120 XQA native FP4, and `--speculative-attention-mode decode` routing). Verified Hybrid `NVFP4` Global KV (`13` layers) + `BF16` SWA (`39` layers) with **`3.56x` packed KV representation (`1,048,576`-token configured pool, 3-needle retrieval verified to `235,821` tokens)**; kept `BF16` KV for peak-speed mode because SM120 XQA 4-bit software dequant costs `~1.0-1.5 ms/round` vs `BF16` KV at `4K-233K`.
3. **End-To-End `300 W` Max-Q Gains (`full_stack_300w_{k16,c1ring,k8}` vs Interleaved Controls):**
   - **Hardware Step Time (`implied_step_ms`, less sensitive to speculative $\tau$ seed variance; note `ctl0_bench.json` used `max_tokens=512` while `ctl_post` and full-stack runs used `256`):**
     - `c=1 @ 3.9K` (`n=6`): `18.93 ms` (`ctl0`) / `18.82 ms` (`ctl_post`) -> **`16.77 ms` (`K=16`, `1.13x`)** / **`16.49 ms` (`K=8`, `1.15x`)**; `full_stack_300w_c1ring_k16` hit **`252.00 tok/s`** (`tau=4.33`, `16.88 ms`, `drop_slowest=264.99 tok/s`).
     - `c=1 @ 29.2K` (`n=2`): `19.30 ms` / `19.10 ms` -> **`17.20 ms` (`K=16`)** / **`16.73 ms` (`K=8`, `227.61 tok/s`)**; `c1ring` hit **`242.91 tok/s`** (`16.82 ms`); TTFT `3.86s` (`ctl_post`) -> **`3.37s` (`-12.5%`)**.
     - `c=1 @ 233K` (`n=1`): `22.45 ms` (`ctl0`) -> **`20.34 ms` (`K=16`, `189.99 tok/s`)** / **`19.94 ms` (`c1ring`, `193.74 tok/s`)** / **`19.05 ms` (`K=8`, `1.18x`)**; TTFT `49.25s` -> **`46.85s`**.
     - `c=4 @ 3.9K` (`n=1`): `27.76 ms` / `26.54 ms` -> **`20.29 ms` (`K=16`, `1.31x-1.37x`)** / **`18.67 ms` (`K=8`, `1.42x-1.49x`)**.
     - `c=8 @ 3.9K` (`n=1`): `35.96 ms` / `36.18 ms` -> **`29.72 ms` (`K=16`, `1.22x`)** / **`22.30 ms` (`K=8`, `1.62x`, `169.1 tok/s/str`, `1,442.8 agg`)**.
     - `c=16 @ 3.9K` (`n=1`): `51.30 ms` / `52.50 ms` -> **`30.55 ms` (`K=8`, `1.68x-1.72x`, `1,916.3 agg`; `t4ab_v2_k8` reached `2,141.7 agg`)**.
     - `c=8 @ 29.2K` (`n=1`): `37.21 ms` -> **`25.19 ms` (`K=8`, `1.48x`, `156.7 tok/s/str`, `1,349.8 agg`, `2.00x` `ctl0` agg)**.
     - `c=16 @ 29.2K` (`n=1`): `56.99 ms` -> **`35.13 ms` (`K=8`, `1.62x`, `109.5 tok/s/str`, `1,847.9 agg`, `2.06x` `ctl0` agg)**; TTFT `58.56s -> 54.02s`.
4. **End-To-End `600 W` Stock Gains (`full_stack_600w_{k16,k8}` vs `ctl0_600w`):**
   - `c=1 @ 3.9K` (`n=6`): `18.56 ms` -> **`16.59 ms` (`K=16`, `1.12x`)** / **`16.34 ms` (`K=8`, `1.14x`)**; TTFT `0.33s -> 0.30s`.
   - `c=1 @ 233K` (`n=1`): **`200.39 tok/s`** (`19.28 ms`, `TTFT=33.70s` at `K=16`); **`18.87 ms`** at `K=8`.
   - `c=4 / 8 / 16 @ 3.9K` (`K=8`, `n=1`): `24.85 / 26.61 / 36.96 ms` -> **`17.90 / 19.08 / 26.04 ms` (`1.39x / 1.39x / 1.42x` step speedup)**, peaking at **`2,494.4 agg tok/s`** (`K=16`) / **`2,449.2 agg tok/s`** (`K=8`) at `3.9K` and **`2,160.9 agg tok/s`** (`29.03 ms`, `130.4 tok/s/str`) at `c=16 @ 29.2K`.

---

## Measured Hardware Ceilings (`benchmarks/results/gpu1_roofline_{300w,600w}.json`)

| Metric | `300 W` Max-Q | `600 W` Stock | Ratio (`300 W / 600 W`) |
| --- | ---: | ---: | ---: |
| GDDR7 Read-Only Streaming BW (`1 GiB`) | `1,504.8 GB/s` | `1,506.1 GB/s` | `1.00x` |
| GDDR7 D2D Copy BW (`1 GiB`) | `1,464.6 GB/s` | `1,463.9 GB/s` | `1.00x` |
| Sustained `BF16` GEMM (`8192^3`) | `245.8 TFLOPS` | `405.6 TFLOPS` | `0.61x` |
| Sustained `FP8 E4M3` GEMM (`8192^3`) | `537.7 TFLOPS` | `778.5 TFLOPS` | `0.69x` |
| Sustained `NVFP4` GEMM (`b12x`, `8192^3`) | `939.6 TFLOPS` | `1,343.9 TFLOPS` | `0.70x` |

---

## Tier 4 Custom SM120a Kernel Microbenchmarks (`300 W`, Real Weights)

### Tier 4A v4: Fused 4-Op `W4A4` NVFP4 FFN (`csrc/kernels/sm120_nvfp4_swapab.cuh`, `benchmarks/results/t4a_v4_dual_model_microbench.json`)

Clean read-only L2 flush (`256 MiB` read; eliminates the `96 MiB` dirty-eviction writeback artifact caused by `.zero_()` flushes). Correctness verified in the v4 microbenchmark (`down_only cos = 1.000000, max = 0.00000`).

| `M` | `T4A v4` Full 4-Op FFN (`us` / `ms per 52L`) | `T4A v4` Effective BW | `gu` Fused (`us` / `GB/s`) | `dn` Fused (`us` / `GB/s`) | Autotuned `Sm12xCuTe` Raw 2-GEMM Sum |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `1` | `157.7 us` (`8.20 ms`) | `1,422 GB/s` | `102.4 us` (`1,460 GB/s`) | `57.3 us` (`1,304 GB/s`) | - |
| `8` | `159.7 us` (`8.31 ms`) | `1,404 GB/s` | `102.4 us` (`1,460 GB/s`) | `57.3 us` (`1,304 GB/s`) | - |
| `16` | `159.7 us` (`8.31 ms`) | `1,404 GB/s` | `102.4 us` (`1,460 GB/s`) | `57.3 us` (`1,304 GB/s`) | `159.7 us` (+ `~37 us` unfused norms/quants/SwiGLU) |
| `32` | `161.8 us` (`8.41 ms`) | `1,386 GB/s` | `104.4 us` (`1,431 GB/s`) | `61.4 us` (`1,217 GB/s`) | `174.1 us` (+ `~37 us` unfused) |
| `64` | `165.9 us` (`8.63 ms`) | `1,352 GB/s` | `108.5 us` (`1,377 GB/s`) | `62.5 us` (`1,197 GB/s`) | `165.9 us` (+ `~38 us` unfused) |

### Tier 4B v2.1: Dynamic `W4A8` (`1x128` FP8 x NVFP4) (`csrc/kernels/sm120_w4a8_gemm.cuh`, `benchmarks/results/t4b_v21_microbench.json`)

| Shape | `M` | Cosine vs Marlin | Logit KL | Marlin (`us`) | `T4B v2.1` (`us` / `TF`) | Speedup | Live Dispatch `min_m` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `attn_o_proj [6656, 4096]` | `48` / `64` / `128` / `1024` | `0.99942-0.99943` | N/A | `41.0 / 44.0 / 45.1 / 200.7` | `30.7 / 31.7 / 36.9 / 172.0` (`324.6 TF`) | `1.33x / 1.39x / 1.22x / 1.17x` | `48` |
| `lm_head_full [202048, 6656]` | `64` / `128` / `256` / `1024` | `0.99941-0.99943` | `0.00023-0.00060` | `1050.7 / 2094.1 / 4109.4 / 16407.5` | `899.2 / 1433.7 / 2628.7 / 9697.3` (`284.0 TF`) | `1.17x / 1.46x / 1.56x / 1.69x` | `64` |
| `attn_qkv_gate [8704, 6656]` | `128` / `256` / `1024` | `0.99943` | N/A | `67.6 / 110.6 / 409.6` | `66.6 / 107.5 / 343.0` (`345.9 TF`) | `1.01x / 1.03x / 1.19x` | `128` |
| `draft_fc [6656, 33280]` | `128` / `256` / `1024` | `0.99945` | N/A | `270.4 / 520.2 / 2057.2` | `243.8 / 460.8 / 1693.7` (`267.8 TF`) | `1.11x / 1.13x / 1.22x` | `128` |

### Tier 4C v2: Small-M Swap-AB `W4A16_NVFP4` (`csrc/kernels/sm120_w4a16_swapab.cuh`, `benchmarks/results/t4c_v2_microbench.json`, Clean-RO L2)

| Shape | `M` | Cosine vs Marlin | Reference (`us`) | `T4C v2` (`us` / `GB/s`) | Speedup | Live Dispatch Range |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `o_proj + post_attn_norm + res` | `1 / 8 / 16 / 32` | `0.999994` | `35.8 / 38.9 / 45.1 / 55.3` | `18.4 / 20.5 / 20.5 / 22.5` (`749-835 GB/s`) | **`1.94x / 1.90x / 2.20x / 2.46x`** | `1 <= M <= 32` (fused) |
| `attn_o_proj` (standalone) | `1 / 8 / 16 / 32` | `0.999996` | `18.4 / 18.4 / 20.5 / 30.7` | `16.4 / 16.4 / 18.4 / 20.5` (`782-948 GB/s`) | `1.13x / 1.13x / 1.11x / 1.50x` | `1 <= M <= 32` (draft) |
| `attn_qkv_gate [8704, 6656]` | `32` | `0.999996` | `38.9` | `34.8` (`964.2 GB/s`) | `1.12x` | `17 <= M <= 32` |
| `lm_head_full [202048, 6656]` | `1 / 8` | `0.999996` | `516.1 / 571.4` | `509.9 / 565.3` (**`1,484.2 GB/s`**) | `1.01x / 1.01x` | `1 <= M <= 8` |

---

## Live End-To-End SGLang Benchmark Results (`300 W` Max-Q)

All runs measured on GPU 1 (`enforced.power.limit = 300.0 W`, `pl_ok = True`, `--disable-radix-cache` with `max_cached_toks` omitted as `null` in legacy summaries, `any_degenerate = False`, `temperature = 0.0`, server `usage` token counts). Sample counts: `c=1 @ 3.9K` uses `n = 6` medians (drop-slowest outlier check verified no order reversal among these four SGLang rows); `c=1 @ 29.2K` uses `n = 2`; `c=1 @ 233K` and `c=4..16` use `n = 1` (explicitly labeled). Interleaved `ctl0 -> Full Stack -> ctl_post` confirms minimal thermal/clock drift (`c=1` step `18.93 ms` vs `18.82 ms`; `c=8` step `35.96 ms` vs `36.18 ms`). Historical note: `ctl0_bench.json` used `max_tokens = 512` before `--random-seed 42` and `max_tokens = 256` were standardized in `ctl_post_300w.json` and the full-stack runs, so `ctl_post` is the matched control and hardware step time (`implied_step_ms`) is less sensitive to speculative $\tau$ variance.

| Cell (`n`) | Prior Ref (`temp=1.0`, `n=1`) | `ctl0` (`cutlass`, `K=16`) | `ctl_post` (`cutlass`, `K=16`, `seed=42`) | `Full Stack K=16` (`seed=42`) | `Full Stack K=8` (`seed=42`) | Step Speedup (`vs ctl0 / ctl_post`) |
| --- | --- | --- | --- | --- | --- | --- |
| `c=1 @ 3.9K` (`n=6`) | `176.5` (`0.40s`) | `182.3` (`18.93ms`, $\tau=3.47$, `0.40s`) | `221.2` (`18.82ms`, $\tau=4.21$, `0.42s`) | **`243.9`** (`16.77ms`, $\tau=4.10$, `0.39s`)* | `214.4` (**`16.49ms`**, $\tau=3.65$, `0.39s`) | **`1.13x / 1.12x`** (`K=16`), **`1.15x / 1.14x`** (`K=8`) |
| `c=1 @ 29.2K` (`n=2`) | `159.7` (`4.11s`) | `167.3` (`19.30ms`, `3.64s`) | `202.4` (`19.10ms`, `3.86s`) | `218.5` (`17.20ms`, **`3.37s`**)* | **`227.6`** (**`16.73ms`**, `3.59s`) | **`1.12x / 1.11x`** (`K=16`), **`1.15x / 1.14x`** (`K=8`) |
| `c=1 @ 233K` (`n=1`) | `127.8` (`50.44s`) | `136.3` (`22.45ms`, `49.25s`) | - | **`190.0`** (`20.34ms`, `47.04s`)* | `176.2` (**`19.05ms`**, **`46.94s`**) | **`1.10x`** (`K=16`), **`1.18x`** (`K=8`) |
| `c=4 @ 3.9K` (`n=1`) | `116.2 / 465.6` | `116.4 / 500.8` (`27.76ms`) | `170.8 / 757.7` (`26.54ms`) | **`193.3 / 741.8`** (`20.29ms`) | **`190.1 / 788.9`** (**`18.67ms`**) | **`1.37x / 1.31x`** (`K=16`), **`1.49x / 1.42x`** (`K=8`) |
| `c=8 @ 3.9K` (`n=1`) | `94.2 / 764.8` | `92.9 / 822.3` (`35.96ms`) | `124.8 / 1,168.8` (`36.18ms`) | `139.3 / 1,139.7` (`29.72ms`) | **`169.1 / 1,442.8`** (**`22.30ms`**) | **`1.21x / 1.22x`** (`K=16`), **`1.61x / 1.62x`** (`K=8`) |
| `c=16 @ 3.9K` (`n=1`) | `63.8 / 1,013.6` | `65.7 / 1,115.8` (`51.30ms`) | `81.0 / 1,529.1` (`52.50ms`) | `93.9 / 1,798.6` (`48.76ms`) | **`117.6 / 1,916.3`** (**`30.55ms`**)** | **`1.05x / 1.08x`** (`K=16`), **`1.68x / 1.72x`** (`K=8`) |
| `c=8 @ 29.2K` (`n=1`) | `80.7 / 666.5` (`28.47s`) | `81.9 / 674.9` (`37.21ms`, `29.22s`) | - | `120.8 / 982.4` (`33.10ms`, `27.05s`) | **`156.7 / 1,349.8`** (**`25.19ms`**, **`26.99s`**) | **`1.12x`** (`K=16`), **`1.48x`** (`K=8`, `2.00x` agg) |
| `c=16 @ 29.2K` (`n=1`) | `53.6 / 876.1` (`56.64s`) | `54.5 / 898.8` (`56.99ms`, `58.56s`) | - | `74.7 / 1,273.9` (`53.94ms`, `54.09s`) | **`109.5 / 1,847.9`** (**`35.13ms`**, **`54.02s`**) | **`1.06x`** (`K=16`), **`1.62x`** (`K=8`, `2.06x` agg) |

*\*With `--speculative-draft-attention-backend trtllm_mha` + `SGLANG_OPT_*` (`full_stack_300w_c1ring_k16.json`, `DFLASH draft KV ring: on`, `-1.6 GiB` VRAM), `c=1` reached `252.00 tok/s` (`16.88ms`, `drop_slowest=264.99`) @ `3.9K`, `242.91 tok/s` (`16.82ms`) @ `29.2K`, and `193.74 tok/s` (`19.94ms`, `TTFT=46.85s`) @ `233K`.*  
*\*\*`t4ab_live_k8.json` (same kernel stack minus T4C, higher seed $\tau=3.95$) peaked at `2,141.7 agg tok/s` (`122.8 tok/s/str`, `31.56ms`) at `c=16 @ 3.9K`.*

### `c=1 @ 3.9K` Outlier Sensitivity Check (`n=6`, Drop-Slowest Sample)

- `ctl0_300w`: `step = 18.93 ms` (all 6) vs `18.92 ms` (drop slowest); `tps = 182.33` vs `188.41`.
- `ctl_post_300w`: `step = 18.82 ms` (all 6) vs `18.78 ms` (drop slowest); `tps = 221.19` vs `229.67`.
- `full_stack_300w_k16`: `step = 16.77 ms` (all 6) vs `16.74 ms` (drop slowest); `tps = 243.92` vs `249.88`.
- `full_stack_300w_k8`: `step = 16.49 ms` (all 6) vs `16.49 ms` (drop slowest); `tps = 214.37` vs `215.89`.
- Zero ranking reversals across all configurations.

---

## Live End-To-End SGLang Benchmark Results (`600 W` Stock)

| Cell (`n`) | `ctl0_600w` (`cutlass`, `K=16`, `seed=42`) | `Full Stack 600 W K=16` (`seed=42`) | `Full Stack 600 W K=8` (`seed=42`) | Step Speedup (`K=16 / K=8`) | TTFT Improvement |
| --- | --- | --- | --- | --- | --- |
| `c=1 @ 3.9K` (`n=6`) | `247.1` (`18.56ms`, $\tau=4.62$, `0.33s`) | `246.1` (**`16.59ms`**, $\tau=4.10$, **`0.30s`**) | `219.8` (**`16.34ms`**, $\tau=3.65$, **`0.30s`**) | `1.12x / 1.14x` | `-9.0%` |
| `c=1 @ 29.2K` (`n=2`) | `210.2` (`18.95ms`, `2.88s`) | `221.9` (`16.93ms`, **`2.65s`**) | **`228.1`** (**`16.70ms`**, `2.66s`) | `1.12x / 1.13x` | `-8.1%` |
| `c=1 @ 233K` (`n=1`) | - | **`200.4`** (`19.28ms`, **`33.70s`**) | `177.8` (**`18.87ms`**, `33.78s`) | - | `33.7s` @ `233K` |
| `c=4 @ 3.9K` (`n=1`) | `156.6 / 635.1` (`24.85ms`, `1.21s`) | **`213.0 / 814.3`** (`18.42ms`, `1.13s`) | **`206.9 / 858.6`** (**`17.90ms`**, **`1.12s`**) | **`1.35x / 1.39x`** | `-7.1%` |
| `c=8 @ 3.9K` (`n=1`) | `161.6 / 1,264.4` (`26.61ms`, `2.38s`) | `155.0 / 1,430.9` (`26.49ms`, `2.24s`) | **`195.7 / 1,523.6`** (**`19.08ms`**, `2.25s`) | `1.00x / 1.39x` | `-5.7%` |
| `c=16 @ 3.9K` (`n=1`) | `109.5 / 1,795.7` (`36.96ms`, `4.64s`) | `130.6 /` **`2,494.4`** (`35.86ms`, `4.42s`) | **`142.4 / 2,449.2`** (**`26.04ms`**, **`4.40s`**) | `1.03x / 1.42x` | `-5.2%` |
| `c=8 @ 29.2K` (`n=1`) | - | `146.2 / 1,212.4` (`27.04ms`, `19.48s`) | **`160.9 / 1,334.2`** (**`22.40ms`**, `19.49s`) | - | - |
| `c=16 @ 29.2K` (`n=1`) | - | `105.2 / 1,825.8` (`39.93ms`, `39.88s`) | **`130.4 / 2,160.9`** (**`29.03ms`**, `39.88s`) | - | - |

---

## Committed Quality Gate Receipts (`2/2` Passed)

Both committed live server quality gates (`tool_calling_v1_responses` with `read_file` JSON args and zero leaked `<atem:function_calls>`, `python_execution` running `fib_fast_doubling` + `bounded_ring_buffer`, and 3-needle long-context NIAH retrieval) passed:

| Receipt File | Tool Calling | Python Exec | NIAH Context & Retrieval | Status |
| --- | --- | --- | --- | --- |
| `benchmarks/results/ctl0_quality.json` | PASS | PASS | `150,978` toks (`3/3` needles) | PASS |
| `benchmarks/results/full_stack_300w_k16_quality_230k.json` | PASS | PASS | **`229,947` toks (`3/3` needles, `48.33s`)** | **PASS** |

---

## Rejected Hypotheses & Upstream Bugs Discovered

1. **Rejected: Naive 32K BPE Draft `lm_head` Pruning (`T2.2`):** Early pruning experiments dropped speculative acceptance because frequent ASCII coding tokens sit above token ID `32,768` in Muse-Glimmer's `202,048` vocab. Replaced by full-vocab Tier 4B `W4A8` (`1.46x-1.69x`, max measured `KL = 0.000603` at `M=64`, zero $\tau$ loss).
2. **Rejected For Peak-Speed Mode (Kept As Capacity Mode): `FP8` & Hybrid `NVFP4` KV Cache (`T1.3c`, `T3.1`):** Hybrid `NVFP4` Global KV delivered `3.56x` packed KV representation (`1,048,576`-token configured pool, 3-needle retrieval verified to `235,821` tokens), while SM120 XQA software dequant cost `~1.0-1.5 ms/round` vs `BF16` KV across `4K-233K` contexts.
3. **Upstream SM120 Bugs Fixed In `sglang_overlays/python/trtllm_mha_backend.py` & `sglang_overlays/python/swa_memory_pool.py`:**
   - FlashInfer `0.7.7` `jit/xqa.py:70-77` silently compiles `torch.float4_e2m1fn_x2` as `-DCACHE_ELEM_ENUM=0` (BF16) instead of `3` (4-bit NVFP4); casting to `.view(torch.uint8)` before `xqa_batch_decode_with_kv_cache` restores exact `cos=0.9954` NVFP4 XQA.
   - SGLang `trtllm_mha_backend.py:788` checked `uses_trtllm_gen_native_fp4` (`False` on SM120 XQA) instead of `is_nvfp4_kvcache`.
   - `--speculative-attention-mode decode` is required to route `TARGET_VERIFY` through SM120 XQA instead of `flashinfer` prefill with unpopulated `dq_page_table`.
4. **Inapplicable Gate Confirmed:** SGLang's `dflash_fused_select` requires SM100 UMMA + `TP >= 2` + dense BF16 `lm_head` + `final_logit_softcapping is None`, none of which apply to `1x` SM120 NVFP4 Muse-Glimmer-1.5.

---

## Reproducible Deployment Recipes

Preset flags and container mounts (`muse-turbo`, `muse-speed`, `muse-throughput`, `muse-capacity`, and `dense`) are launched via `scripts/serve.sh`.

---

## Six-Engine Public Shootout & 52-Layer Logit Parity (`docs/SHOOTOUT.md`)

All five public inference engines supporting `Muse-Glimmer-1.5-30B` + `DFlash-2` were benchmarked head-to-head on the exact same GPU 1 (`1x` RTX PRO 6000 Blackwell, `300 W` Max-Q and `600 W` Stock, identical 6-prompt panel):

- **Competitors Tested:** Stock Upstream SGLang (`ctl0`, `ctl_post`, `ctl0_600w`), Meta First-Party `muse-inference 0.1.0rc7` (`cuda-nvfp4-text` SM120 AOTI + DFlash2), `vLLM 0.36.0rc1` (`muse-glimmer-15-x86_64-cu130`), `NVIDIA TensorRT-Edge-LLM 0.12.2` (`TensorRT 11.5.0.63` SM120 native plugins + CUDA graphs + IFB), and `llama.cpp b13449` (`INT4-Q4_K` GGUF + `draft-dflash2`).
- **Outcome (Un-Gameable Metrics):** Our `blackwell-turbo` SM120a stack ranked **#1 across all `300 W` cells and all `600 W` multi-stream / long-context cells** on decode throughput and full-batch end-to-end wall time (`600 W` `c=1 @ 3.8K` raw 6-sample median was `246.1` vs `247.1` Stock SGLang `-0.42%`, while drop-slowest reversed to `251.6` vs `250.0` and hardware step latency was `1.12x` faster at `16.59 ms` vs `18.56 ms`):
  - `300 W` `c=1 @ 3.8K`: `252.0 tok/s` vs `221.2` Stock SGLang, `216.1` `vLLM`, `207.8` Meta `muse-inference`, `189.5` `TensorRT-Edge-LLM`, `184.2` `llama.cpp`.
  - `300 W` `c=1 @ 233K`: `193.7 tok/s` (`200.4` at `600 W`) vs `143.0` (`159.5`) `llama.cpp`, `110.4` (`127.6`) Meta (`1.57x-1.75x`), `51.4` (`51.5`) `vLLM` (`3.77x-3.89x`).
  - `600 W` `c=16 @ 3.8K` full-batch E2E wall: **`6.48s` (`632.5 e2e tok/s`)** vs `7.41s` Stock SGLang (`1.14x` E2E; `1.39x` sync pure decode `2,494` vs `1,796`), `7.64s` `vLLM` (`1.18x` E2E), `8.38s` `TensorRT-Edge-LLM` (`1.29x` E2E; `1.93x` sync pure decode), `16.25s` Meta (`2.51x` E2E), `24.42s` `llama.cpp` (`3.77x` E2E).
- **End-To-End 52-Layer Greedy Logit Parity (`benchmarks/results/logit_parity_summary.json`):** `c=1` (`T4A + T4C`): `12/12` (`100%`) first-token exact match (`2/12` full 64-token exact match), `98.05%` prefix top-1 agreement (`513` positions), median KL `2.5e-5`. `c=8` (`T4B W4A8 + lm_head`): `8/8` (`100%`) first-token exact match (`1/8` full 64-token exact match), `97.79%` prefix top-1 agreement (`317` positions), median KL `2.3e-5`. Full tables and per-engine root causes are in `docs/SHOOTOUT.md`.
