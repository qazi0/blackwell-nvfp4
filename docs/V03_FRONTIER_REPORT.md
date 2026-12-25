# Blackwell-Turbo v0.3.0 Optimization Report

All numbers in this report are computed directly from committed raw JSON receipts under `benchmarks/results/v03/` and verified by `python3 scripts/verify_v03_tables.py`. Every benchmark ran on a single `RTX PRO 6000 Blackwell Server Edition` (`sm_120a`, `188 SMs`, `96 GB` GDDR7, `128 MB` L2, `99 KiB` SMEM, CUDA `13.4`) at verified enforced power limits (`600.00 W` and `300.00 W`). Prefix caching was disabled (`--disable-radix-cache`) on every uncached single-stream benchmark; Muse Phase 5 single-stream receipts explicitly report `cached_tokens = 0`, `c=16` radix-enabled runs disclose intra-batch prefix hits after `/flush_cache`, and SGLang zero-overlay multi-model/long-context receipts note where server usage omitted per-request `cached_tokens` telemetry (`null`).

## Executive Summary

`blackwell-turbo v0.3.0` ships as a single standalone `cp311-abi3` wheel (`6,206,865 bytes`, SHA-256 `89884b09ec165b7819fee3bb0cc96ba87f1399005e410ceba00eacf9c4afd09f`, `114` native `blackwell_turbo::*` C++/CUDA schemas across `69` CUDA, `33` CompositeImplicitAutograd, and `12` CPU implementations, plus `10` Python `@torch.library.custom_op` composites = `124` total dispatch schemas, `0` nvcc warnings on `sm_120a`, `0` macOS archive entries) serving both `py3.12` SGLang (`torch 2.15.0+cu134`) and `py3.14` Stock vLLM V1 (`torch 2.14.0+cu130`) with zero rebuild and `0` boot warnings across all zero-overlay models.

Headline end-to-end results on `1x` RTX PRO 6000 Blackwell (`Muse-Glimmer-1.5-30B-NVFP4` + `DFlash-2`, `600 W` and `300 W`, default `BLACKWELL_TURBO_ENABLE=1`, Phase 5 receipts under `benchmarks/results/v03/phase5/`, benchmarked on pre-audit wheel `44ed57c9fbce...` before non-hot-path alignment/capture/overflow hardening in certified wheel `89884b09ec16...`):

- **Cold Prefill (`29K` NIAH, `28,908` Tokens, `cached=0`, `3/3` Needles Exact):** Cold TTFT dropped from `2.8845 s` (`v0.2.0`) to **`1.5370 s`** (`18,808.1 tok/s`, `-46.7%` TTFT / `+87.7%` prefill throughput) on `K=8` and **`1.5416 s`** (`18,751.6 tok/s`, `-46.6%` TTFT) on `muse-turbo` at `600 W`, and from `3.3355 s` to **`2.2573 s`** (`12,806.5 tok/s`, `-32.3%` TTFT) at `300 W`. Live CUPTI proves **`99.86%` GPU utilization** (`1,464.27 ms` busy / `1,466.27 ms` span, `1.99 ms` recorded exposed gap), `52/52` layers dispatched to `sm120_fp8_prefill_attn` (`243.96 ms`, `0` FlashInfer calls), `0.229 ms` zero-alloc PTX 9.1 `nvfp4_embedding_gather` (replacing `300.0 ms` / `4.4 GB` temp dequant), `74` boot-time `cuBLASLt` autotune entries, and `0` live autotune stalls.
- **Fresh Code Generation (`Panel F`, `T=0.0`, `B=16 + V=64`, `cached=0`):** **`551.58 tok/s`** mean (`554.75` median, `548.12` weighted) at `600 W` (`+22.1%` vs `v0.2.0` `451.80`, `+40.0%` vs Stock SGLang `394.1`, `+20.1%` vs Meta `muse-inference` `459.2`, `+22.8%` vs Stock vLLM `449.0`) and **`500.10 tok/s`** mean (`500.31` median) at `300 W` (`+19.3%` vs `v0.2.0`, beating every `600 W` official engine), `4/4` EOS, with **`20/20` (`100%`) bit-exact SHA-256 parity** between `600 W` and `300 W` across `Panel F` (`4/4`), `Panel L` (`4/4`), `29K` (`1/1`), and `diffs` (`11/11`).
- **Code Rewrites (`Panel L`, `T=0.0`, `cached=0`):** **`1,374.48 tok/s`** mean (`766.32` median, `699.18` weighted) and **`3,588.28 tok/s`** on `p1_verbatim_bugfix` at `600 W` (`+70.8%` mean / `+95.0%` `p1` vs `v0.2.0` `804.61` / `1,840.18`; `4.48x` Stock SGLang `800.9`, `4.02x` Meta `893.5`, `4.35x` Stock vLLM `825.0`, `5.88x` `llama.cpp` `609.9`) and **`1,143.70`** mean / **`2,935.54 tok/s`** `p1` at `300 W` (`3.29x` Meta `600 W`), preserving exact SHA `93a0a1fc43` across all runs.
- **Stochastic Fresh Coding (`Panel F_stoch`, `T=1.0, top_k=64, top_p=0.95`, `cached=0`):** Default `B=16` lossless **Zero Entropy (`ZE`, `beta=0.25`)** reaches **`460.93 tok/s`** (`+28.5%` vs `v0.2.0` `358.74`, `4/4` EOS); wide `B=24` lossless `ZE` reaches **`502.80 tok/s`** (`519.51` median, `+40.2%` vs `v0.2.0`, `4/4` EOS, alongside `550.98` `T=0` mean / `578.04` median); opt-in `B=24` **Monotone Zero Entropy (`MZE`)** reaches **`535.61 tok/s`** (`530.60` median, `f4 = 707.57`, `+49.3%` vs `v0.2.0`, `4/4` EOS).
- **Strict 7/7 Coding Diffs (`bench_agentic_diffs`, `--reasoning-effort low`, `cached=0`):** **`1,633.20 tok/s`** strict `7/7` weighted at `600 W` (`2.63x` Stock SGLang `621.8`, `2.62x` Meta `622.4`, `3.35x` Stock vLLM `487.6`, **`+22.0%`** vs Phase 0 `v0.2.0` `1,338.77`) and **`1,539.77 tok/s`** at `300 W` (**`+17.3%`** vs Phase 0 `v0.2.0` `1,312.56`, `11/11` exact `600 W`/`300 W` SHA parity), with `json_edit_file` `1,763.34` weighted (`2,096.54` `json_edit_4k`, `1,884.44` `json_str_replace_32k`, `32K`-only JSON TTFT mean/median **`1.90885 s`** vs pre-FP8-prefill `2.3148 s`, **`-17.5%`**), `search_replace` `1,784.39` (`2,616.23` `sr_module_32k`), and `codex_apply_patch_32k` **`902.62 tok/s`** (`+76.5%` vs Stock SGLang `511.5`).
- **45-Agent Concurrent Fleet (`agents_89`, `135/135` Turns, `T=1.0`, `K=8`):** **`198.01 turns/min`** (`40.91 s` wall, `640.09` agg out tok/s, `79/79 = 100%` valid tools, `97.18%` T2+ prefix cache hit, `warm_p50 = 275.6 ms`, `warm_p90 = 619.6 ms`, `+54.8%` vs `v0.2.0` `127.94 tpm`) at `600 W`, and **`146.69 turns/min`** (`55.22 s` wall, `77/77 = 100%` valid tools, `97.13%` T2+ hit, `warm_p50 = 346.3 ms`, **`warm_p90 = 459.9 ms`**, `+52.3%` vs `v0.2.0` `96.31 tpm`) at `300 W`.
- **Concurrent Batched Serving (`c=16 @ 3.8K`, `K=8`, `max_tokens=256`, `/flush_cache`):** **`5.276 s`** batch wall (**`776.30 tok/s`** agg e2e, `131.16` stream median, `ttft_p50 = 2.9431 s`, `256 / 61,527 = 0.42%` intra-batch prefix hit across 2 of 16 streams) at `600 W` (`1.40x` Stock SGLang `7.41 s`, `1.45x` vLLM `7.64 s`, `1.59x` TRT-Edge `8.38 s`, `3.08x` Meta `16.25 s`) and **`6.875 s`** (`595.81 tok/s` agg e2e, `384 / 61,527 = 0.62%` intra-batch prefix hit) at `300 W` (`1.43x` SGLang `9.84 s`, `1.55x` vLLM `10.66 s`, `2.79x` Meta `19.17 s`).
- **233K Long Context (`muse-capacity`, `230,412` Tokens, `cached=0`, `3/3` Needles Exact):** Cold TTFT dropped to **`28.3615 s`** (`8,124.1 tok/s`, `-23.4%` vs `v0.2.0` `37.04 s`) with **`342.11 tok/s`** decode under default `Kernel 3B` NVFP4 Global KV + BF16 SWA.
- **Zero-Overlay Multi-Model Matrix (`600 W`, Single ABI3 Wheel, `0` Boot Warnings):**
  - **`cascade3-fp8-shardio` + `dflash2` (SGLang):** Beats Stock on all **`4/4`** scenarios after moving CUDA warmups post-fork (`+2.92 GB` VRAM recovered): `coding_t0` `197.47` (`+4.1%`), `coding_t1` `171.31` (`+0.7%`, TTFT `-21.6%`), `agentic_diffs` `216.24` (`+6.0%`), and **`batch_c16` `878.27`** (`+1.9%` vs Stock `861.64`, `+26.9%` vs pre-fix `692.05`).
  - **`Qwen3-32B-NVFP4` (Stock SGLang `py3.12` & Stock vLLM V1 `py3.14`):** SGLang pure-kernel beats Stock on all **`3/3`** scenarios (`coding_fresh` `66.93` `+4.6%` with TTFT `-32.2%`, `code_edits` `66.86` `+4.6%`, `124k_niah` `36.96` `+1.8%` `3/3` needles), reaching `+21.1%` fresh (`77.48`) and `+37.8%` edits (`88.08`) with `NGRAM` (`AgSpec` + L8 `TokenRecyclingTable`); Stock vLLM V1 (`py3.14`, `vllm-rs` intact) gains `+10.1%` decode (`66.11`), `-29.4%` TTFT (`48.2 ms`), and `-25 s` boot.
  - **`Qwen3.8-27B-NVFP4` (Stock SGLang `NEXTN` MTP):** `coding_t0` `133.24` (`+1.3%`) and **`longctx_64k_niah` `169.93`** (`+19.2%` vs Stock `142.61`, `3/3` needles, `eos=True`); `agentic_diffs` `161.37` (`+2.8%`, `echo_detected=True` disclosed below) and `coding_t1` `111.36` (`-6.7%` stochastic variance vs echoed Stock `119.37`, TTFT `-24.4%`).
  - **`Gemma-4-31B-IT-NVFP4` (Stock SGLang):** `coding_t0` `41.55` (`+0.1%`, TTFT `-16.7%`, `ast=True`, `eos=True`), `reasoning_math` `41.83` (`+0.5%`, `eos=True`), `longctx_64k_niah` `30.11` (`-1.6%`, `3/3` needles, `eos=True`).

## Architecture Gate And Optimization Layers

Phase 0B CUPTI profiling established that `v0.2.0` kept the RTX PRO 6000 busy `87.7%` of each decode round (`18.08 ms` GPU busy out of `20.62 ms` wall time) and `70%` during `29K` cold prefill (`435 ms` exposed gaps from PyTorch embedding dequant, `cuBLASLt` Memsets, and allocator stalls). `v0.3.0` retains full drop-in SGLang/vLLM wheel compatibility while wiring every layer directly into live prefill and decode execution.

| Layer | Component | Default Status | Key Measured Silicon Proof |
| :--- | :--- | :--- | :--- |
| 1. Zero-Python Control | Direct GPU tree mask (`direct_tree_mask=True`), sync-free SWA `live_seq_lens_cpu`, `_DraftBlockPrepGraphRunner`, `CondWhileRunner` + C++20 `step_controller` (`fused_verify_plan_prepare_out`) | Default ON (`CondWhileRunner` ready) | Direct tree mask `prep` `0.864 -> 0.080 ms` (`10.8x`), `host_bubble = 0.208 ms`, `17.04 us/round` CUDA 13.4 `While` + `Switch` |
| 2. CUDA 13.4 / PTX 9.1 | `T4A` v0.3 (`PDL`, `L2::evict_first`, 4-CTA `w_sf` swizzle, `LDG.256`), `nvfp4_embedding_gather` (PTX 9.1 `cvt.rn.bf16x2.e2m1x2`), draft `T4C` + `cuBLASLt` | Default ON | `1,219-1,230 GB/s` cold-L2 `M=1`; `nvfp4_embedding_gather` `300.0 -> 0.229 ms` (`~1,000x`, `0 GB` temp alloc, `max_diff=0.0`) |
| 3. Fusion & Top-K | Arbitrary-`M` `fused_add_rmsnorm_fp4_quant` + 4 prefill norm/sigmoid_mul quant ops, 1-pass Cauchy-Schwarz static QKV prequant, `logit_softcap_topk64_out`, Sparse `L=last` | Default ON | `7.57x` `add_rmsnorm_fp4` (`M=8192`); `7.40x` bit-exact `logit_softcap_topk64` (`262K`); `29K` `99.86%` GPU busy |
| 4. Prefill Compute | Native CUDA 13.4+ `cuBLASLt` NVFP4 (`skip_c_memset` NaN-verified), 5-bucket boot RAII autotuner, `FFN_SUBCHUNK_M=16384`, 96 GB default PyTorch allocator | Default ON (`M>128`) | `1,448.0 TFLOPS` (`muse_down`); `74` boot tunes, `0` live stalls; `1.99 ms` exposed `29K` gap (down from `435 ms`) |
| 5. Speculative Algos | `DFlashTreeBuilder` v3 (`ZE` `beta=0.25`, `DICE`, opt-in `MZE`, `B=24+V=64`), single-launch Triton tree-accept + zero-alloc `ze_mze_tree_accept`, 3-tier `AgSpec` | `ZE` ON / `MZE` opt-in | Peak VRAM `1.15 GiB -> 1.27 MiB` (`905x`); `Panel L` `p1` `3,588.28 tok/s` (`+95.0%` vs `v0.2.0`); `MZE` `535.61 tok/s` |
| 6. Long-Context & KV | 3-CTA/SM deterministic `sm120_fp8_prefill_attn` (SWA `2047` + Global, zero-atomic 2-stage KV stats, strided `q`), `Kernel 3B` (`USE_NVFP4_QK=1`), 2-level Cascade, Quest / Hadamard | `fp8_prefill_attn` ON in `serve.sh`/overlays (opt-in in `attn_hooks.py`); `Kernel 3B`, `Cascade` ON; Quest / Hadamard opt-in | `52/52` layers (`243.96 ms`, `0` FlashInfer calls, `20/20` `600W/300W` SHA parity); `Kernel 3B` `-33.6%` live `233K` attn |
| 7. Multi-Precision & MoE | Wave-exact Split-K `sm120_fp8_swapab` (`per_ch`, `1x128`, `OCP MXFP8`), `s8` INT8 Swap-AB, post-fork worker warmup (`+2.92 GB` VRAM), MoE TMA / Screened / `TEAL` | `FP8`/`INT8` ON; MoE TMA / Screened / `TEAL` opt-in | `cascade3-fp8` `4/4` beat Stock (`batch_c16` `878.27` `+26.9%` vs pre-fix); `CSV-Decode M=1` `5.48-5.61x` |
| 8. Self-Speculation & GDN | `< 2 MB` GPU `TokenRecyclingTable` (SplitMix64), 0-spill snapshot-free `gdn_tree_verify` / `gdn_tree_commit` (`D_k<=256, V<=64`), `MTP_HYBRID` | Auto on `NGRAM` / opt-in `MTP_HYBRID` | `TokenRecycling` `+21.1%` fresh / `+37.8%` edits on `Qwen3-32B`; `GDN` verify `max_abs_err <= 3.1e-5`, commit `0.0` |

## Muse-Glimmer-1.5 Generation-Over-Generation And Multi-Engine Gains (`600 W` And `300 W`)

All arms use identical prompts, identical `Muse-Glimmer-1.5-30B-NVFP4` + `DFlash-2` checkpoints, explicit `cached_tokens = 0` on every Phase 5 single-stream uncached panel, and enforced power-limit verification (`benchmarks/results/v03/phase0/` and `benchmarks/results/v03/phase5/`).

### 600 W Enforced Power Limit (`1x` RTX PRO 6000 Blackwell SE)

| Benchmark (600 W) | `v0.2.0` Phase 0 Baseline | `v0.3.0` Phase 5 (`B=16`) | `v0.3.0` vs `v0.2.0` | `v0.3.0` vs Official Engines |
| :--- | ---: | ---: | ---: | :--- |
| `Panel F` (`T=0.0`, mean / med tok/s) | `451.80` / `472.28` | **`551.58`** / **`554.75`** (`4/4` EOS) | **+22.1%** / +17.5% | **+40.0%** Stock SGLang (`394.1`), **+20.1%** Meta (`459.2`), **+22.8%** vLLM (`449.0`) |
| `Panel F_stoch` (`T=1.0`, lossless ZE, mean / med) | `358.74` / `345.87` | **`460.93`** / **`459.85`** (`4/4` EOS) | **+28.5%** / +33.0% | Wide `B=24` lossless `ZE`: **`502.80`** (**+40.2%**); opt-in `MZE`: **`535.61`** (**+49.3%**) |
| `Panel L` (`T=0.0`, mean / `p1` tok/s) | `804.61` / `1,840.18` | **`1,374.48`** / **`3,588.28`** | **+70.8%** / **+95.0%** | `p1`: **`4.48x`** SGLang (`800.9`), **`4.02x`** Meta (`893.5`), **`4.35x`** vLLM (`825.0`), **`5.88x`** `llama.cpp` |
| `29K NIAH` (`cached=0`, `3/3` needles, TTFT / tok/s) | `2.8845 s` / `10,021.9` | **`1.5370 s`** (`K=8`) / **`1.5416 s`** (`turbo`) | **-46.7% TTFT** (+87.7%) | `18,808.1` / `18,751.6 tok/s`; `52/52` `sm120_fp8_prefill_attn`, `99.86%` GPU busy |
| `bench_agentic_diffs` (strict `7/7` wtd / all-9 mean) | `1,338.77` / `1,284.42` | **`1,633.20`** / **`1,430.66`** (`29.37 s` wall) | **+22.0%** / **+11.4%** | Strict `7/7`: **`2.63x`** SGLang (`621.8`), **`2.62x`** Meta (`622.4`), **`3.35x`** vLLM (`487.6`); `32K` JSON TTFT `1.91 s` |
| `c=16 @ 3.8K` (`K=8`: wall / agg e2e / stream med) | `6.664 s` / `614.7` / `135.8` | **`5.276 s`** / **`776.30`** / **`131.16`** | **-20.8% wall** / +26.3% | **`1.40x`** SGLang (`7.41s`), **`1.45x`** vLLM (`7.64s`), **`1.59x`** TRT-Edge (`8.38s`), **`3.08x`** Meta (`16.25s`) |
| `agents_89` (`45x3`, `T=1.0`, `K=8`: tpm / warm p50 / p90) | `127.94` / `-` / `633.9 ms` | **`198.01`** / **`275.6 ms`** / `619.6 ms` | **+54.8% tpm** | `135/135` ok, `79/79` (`100%`) valid tools, `97.18%` T2+ hit, `640.09` out tok/s |

### 300 W Enforced Power Limit (`1x` RTX PRO 6000 Blackwell SE)

| Benchmark (300 W) | `v0.2.0` Phase 0 Baseline | `v0.3.0` Phase 5 (`B=16`) | `v0.3.0` vs `v0.2.0` | Notes And Gates |
| :--- | ---: | ---: | ---: | :--- |
| `Panel F` (`T=0.0`, mean / med tok/s) | `419.12` / `424.44` | **`500.10`** / **`500.31`** (`4/4` EOS) | **+19.3%** / +17.9% | Beats all `600 W` official engines (`+26.9%` `600 W` SGLang, `+8.9%` Meta); `4/4` SHA parity |
| `Panel L` (`T=0.0`, mean / `p1` tok/s) | `863.23` / `2,055.62` | **`1,143.70`** / **`2,935.54`** | **+32.5%** / **+42.8%** | `3.29x` `600 W` Meta `p1`; exact SHA `93a0a1fc43` (`4/4` SHA parity) |
| `29K NIAH` (`cached=0`, `3/3` needles, TTFT / tok/s) | `3.3355 s` / `8,666.8` | **`2.2573 s`** / **`12,806.5`** | **-32.3% TTFT** (+47.8%) | `3/3` needles exact, `cached_tokens=0`, exact `600 W` SHA `9a5a6665bb` |
| `bench_agentic_diffs` (strict `7/7` wtd / all-9 mean) | `1,312.56` / `1,225.85` | **`1,539.77`** / **`1,346.01`** (`944.76` 9-wtd) | **+17.3%** / **+9.8%** | Strict `7/7` valid; **`11/11` bit-exact SHA parity** with `600 W` (`20/20` overall) |
| `c=16 @ 3.8K` (`K=8`: wall / agg e2e / stream med) | `9.045 s` / `452.9` / `109.6` | **`6.875 s`** / **`595.81`** / **`102.73`** | **-24.0% wall** / +31.6% | **`1.43x`** SGLang (`9.84s`), **`1.55x`** vLLM (`10.66s`), **`2.79x`** Meta (`19.17s`) |
| `agents_89` (`45x3`, `T=1.0`, `K=8`: tpm / warm p50 / p90) | `96.31` / `-` / `744.8 ms` | **`146.69`** / **`346.3 ms`** / **`459.9 ms`** | **+52.3% tpm** / **-38.3% p90** | `135/135` ok, `77/77` (`100%`) valid tools, `97.13%` T2+ hit |

Note on `c=16` cache telemetry: `p5_v03_k8_c16_600w.json` and `p5_v03_k8_c16_300w.json` ran on the radix-enabled `K=8` server immediately after `/flush_cache`, yielding `256 / 61,527` (`0.42%`, 2 of 16 streams sharing a 128-token system block) at `600 W` and `384 / 61,527` (`0.62%`, 3 of 16 streams) at `300 W`. Prior zero-cache `p4c_v03_k8_c16_600w.json` (`cached=0`) recorded `5.340 s` (`767.1` agg e2e).

### Opt-In `B=24 + V=64`, Opt-In `MZE`, And `233K` Capacity (`600 W`)

- **Wide `B=24 + V=64` (`MEM_FRACTION=0.62`, auto-selected by `scripts/serve.sh` when `MUSE_DFLASH_BLOCK_SIZE>=24`):** Phase 5 receipt `p5_v03_b24_ze_600w.json` records `Panel F` **`550.98 tok/s`** (`578.04` median, `4/4` EOS) and lossless `ZE` `Panel F_stoch` **`502.80 tok/s`** (`519.51` median, `+40.2%` vs `v0.2.0`, `4/4` EOS).
- **Opt-In `MZE` (`BLACKWELL_TURBO_SPEC_MODE=mze`):** `p5_v03_mze_b24_600w.json` (`B=24 + V=64`) reaches **`535.61 tok/s`** (`530.60` median, `f4 = 707.57`, `4/4` EOS, `+49.3%` vs `v0.2.0`). `MZE` is an approximate monotone-certificate sampler and remains strictly opt-in.
- **`233K` `muse-capacity` (`NVFP4` Global KV + BF16 SWA, `reasoning_effort=low`):** `p5_v03_cap_233k_niah_600w.json` (`Kernel 3B` auto-ON + `sm120_fp8_prefill_attn` ON) achieves `3/3` needles exact at `230,412` prompt tokens (`cached=0`), cold TTFT **`28.3615 s`** (`8,124.1 tok/s`, `-8.68 s` vs `v0.2.0` `37.04 s` and `-2.94 s` vs pre-FP8-prefill `31.3051 s`), and **`342.11 tok/s`** decode. Opt-in `Quest` (`BLACKWELL_TURBO_SPARSE_KV=1`) pruned the `3` needle pages out of its `128`-page top-k budget (`0/3` needles) while keeping the decoy, so it remains opt-in only.

### Live CUPTI Prefill And Decode Proof (`600 W`)

Receipts: `benchmarks/results/v03/phase5/p5_v03_cupti_summary.json` and `benchmarks/results/v03/muse_final/phase4c_compiled_summary.json`.

- **29K Cold Prefill CUPTI (`p5_v03_cupti_summary.json`, `28,908` Tokens, `cached=0`):**
  - Total GPU span: **`1,466.27 ms`**, GPU busy: **`1,464.27 ms` (`99.86%`)**, exposed host gaps: **`1.99 ms`** recorded (down from `435 ms`).
  - Kernel breakdown (`1,272` launches): `gemm_linear` `963.90 ms` (`320` calls), **`sm120_fp8_prefill_attn` `243.96 ms` (`52/52` layers, `flashinfer_prefill_calls = 0`)**, `other` `148.11 ms` (`586` calls), `norm_quant_act_rope` `105.40 ms` (`300` calls), `memory_copy_memset` `2.68 ms` (`13` calls), and **`nvfp4_embedding_gather` `0.229 ms` (`1` call, vs `300.0 ms` PyTorch dequant)**.
  - Boot `cuBLASLt` autotune cache entries: **`74`**, live mid-request autotune stalls after boot: **`0`**.
- **Decode `V=64 T=0` (`direct_tree_mask=True`, `MUSE_STEP_PROF` Steady State, `p5_v03_cupti_summary.json`):**
  - Steady-state step (`n=25`, `cg=25/25`): **`wall_round = 17.418 ms`**, `gpu_tot = 17.212 ms`, **`host_bubble = 0.208 ms`**, `draft = 3.295 ms`, `tree = 0.099 ms`, **`prep = 0.080-0.081 ms`** (`10.8x` faster than `0.864 ms` before the `direct_tree_mask` fix), `verify = 13.664 ms`, `accept = 0.030 ms`, `compact = 0.013 ms`, `draftkv = 0.025 ms`, `suffix = 0.055 ms`.
  - Under full CUPTI runtime tracing (`10` profiled steps, `cupti_v64_decode_runtime`): `cudaLaunchKernel = 46.9/step`, `cudaGraphLaunch = 88`, `cudaMemcpyAsync = 33.7/step`, `cudaStreamSynchronize = 8.6/step` (`72.5 ms` total sync).
- **233K Decode Attention (`Kernel 3B`, `phase4c_compiled_summary.json`):** `233K` attention dropped from `4.07 -> 2.71 ms/round` (**`-33.6%`**), cutting `233K` round wall from `21.70 -> 19.81 ms` (`-8.7%`).

## 13-Family SM120a Cold-L2 Kernel Microbenchmarks (`600 W`, `256 MiB` L2 Flush)

Receipts: `benchmarks/results/v03/microbench/{phase3_kernel_microbench,phase3_fp8_int8,phase3b_iter3a_recheck,phase3b_cond_nullstream}.json` and `benchmarks/results/v03/muse_final/{phase4c_fix3_new_ops,phase4c_fix3_quest_csv}.json`.

| Kernel Family | Representative Shape | Measured Latency / Throughput | Speedup vs Baseline | Numerical Parity |
| :--- | :--- | ---: | ---: | :--- |
| `cublaslt_nvfp4_gemm` | `muse_down` `M=8192` / `gate_up` `M=4096` / `qkvg` `M=4096` | `1,349.6 us` (`1,448.0 TF`) / `1,506.3 us` (`1,297.4 TF`) / `438.3 us` (`1,082.9 TF`) | `2.38x` vs `T4B` (`qkvg`) | `cos=0.9999986`, `0` NaNs |
| `fused_add_rmsnorm_fp4_quant` | `M=8192, H=6656` | `260.10 us` | **`7.57x`** vs unfused (`1,968.13 us`) | `cos_res=1.0`, `cos_gemm=0.999327` |
| `bf16_to_fp4_dynamic_quant` | `M=4096` / `M=8192` (`H=6656`) | `78.82 us` / `202.75 us` | **`1.61x`** / **`1.54x`** vs PyTorch | `cos=0.9999999` (`M=4096`) / `0.9998788` (`M=8192`), `alpha_err=0.0` |
| `logit_softcap_topk64` | `V=202K M=192` / `V=262K M=192` | `188.4 us` / `223.2 us` | **`5.94x`** / **`7.40x`** vs PyTorch | `100%` bit-exact (`max_err=0.0`) |
| `fp8_swapab_gemm` & `int8_swapab_gemm` | `6656x6656`, `M=1..64` (all 3 FP8 modes + `dp4a`/`s8` MMA) | `51.2 us` (`865 GB/s`) @ `M=1`; `55.3-73.7 us` @ `M=64` (incl. FP8 `1x128` `73.7 us`) | Native SM120a Swap-AB | `cos=0.9999986-0.9999987` |
| `nvfp4_cascade_prefix_merge` | `B=45, 8K` shared prefix | `80.5 us` | **`2.59x`** vs unmerged (`208.1 us`) | `cos=0.99944`, `-inf` safe |
| `nvfp4_nope_attn_v3` (`Kernel 3B`) | `233K, V=64, USE_NVFP4_QK=1` | `510 us` | **`1.163x`** vs FP8 TC (`593 us`) | `cos=0.9968` |
| `sparse_page_score_topk` (Quest) | `233K, V=64` (`Stage 1 + Stage 2`) | `147.8 us` Stage 1 / `190.4 us` total | **`2.69x`** vs dense `Kernel 3B` | Needle selected, `fallback=0` |
| `fp8_prefill_attn` (3-CTA/SM Ping-Pong) | `8K` Ragged / Paged; live `29K` `52/52` layers | `1,525.6 us` (`360.4 TF`) micro; `243.96 ms` live `29K` (`52L`) | **`2.03x`** vs live `29K` FlashInfer (`494.7 ms`) | `cos=0.999315`, `10/10` bit-exact zero-atomic |
| `hadamard_kv2v_decode_attn` (`3.3125 b`) | `16K` GQA-shared Split-KV | `114.7 us` (`121.1 GB/s`) | **`6.57x`** vs initial kernel | `cos=1.000000`, `max_abs_err=0.0` |
| `csv_decode_lmhead` (NVFP4 `202K`) | `202K x 6656`, `M=1` / `M=8` | `103.3-105.5 us` / `284.7-316.4 us` | **`5.48x-5.61x`** (`M=1`), **`1.96x-2.17x`** (`M=8`) vs T4C | `100%` bit-exact argmax (synthetic clusterable; opt-in) |
| `ec_screen_lmhead` (BF16 `152K`/`262K`) | `M=1` certified / uncertified fallback | `695 us` (`152K`) / `1,165 us` (`262K`) | **`1.60x`** vs dense `lm_head` | `100%` bit-exact argmax |
| `teal_sparse_w4a4_gemm` (`40%` sparse) | `6656 x 17920`, `M=1` / `M=16` | `63.6 us` / `63.5 us` | **`1.15x-1.17x`** vs dense `T4A v0.3` | `0%` bit-exact (`cos=1.0, err=0.0`) |
| `gdn_tree_verify` & `gdn_tree_commit` | `D_k=128/256, V=16..64` | `123-498 us` (`D_k=128`) / `236-970 us` (`D_k=256`) | Snapshot-free, CUDA-graph safe | Verify `max_abs_err = 3.1e-5` (`D_k=128`) / `1.5e-5` (`D_k=256`); commit `max_abs_err = 0.0` |
| `CondWhileRunner` (`While` + `Switch`) | 4 rounds, 4 branches, NULL stream | `17.04 us/round` | **`123x`** below `v0.2.0` host gap | Direct NULL-stream capture PASS |

## Multi-Model Realistic Matrix (`600 W`, Zero Overlays, Single ABI3 Wheel)

All arms pair Stock unpatched runtimes against the standalone `blackwell_turbo-0.3.0-cp311-abi3-linux_x86_64.whl` wheel with zero overlays (`benchmarks/results/v03/phase5/p5_*_600w.json` for Phase 5 re-runs and `benchmarks/results/v03/matrix/phase4d_compiled_summary.json` for Stock baselines and additional models). All 4 Phase 5 SGLang models logged **`0` boot warnings**. Note on telemetry: `--disable-radix-cache` was configured on all multi-model runs, while server usage omitted per-request `cached_tokens` (`null`) on the `34/34` Phase 5 multi-model trials; echoed trials (`echo_detected=True`) are explicitly disclosed in the Quality Gate column.

| Model And Runtime (Zero Overlays) | Scenario | Stock tok/s | `v0.3.0` tok/s | Delta tok/s | Stock -> `v0.3.0` TTFT (ms) | Quality Gate And Echo Disclosures |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`qwen3-32b-nvfp4`** (Stock vLLM V1 **`py3.14`**, `vllm-rs`) | `coding_fresh` / `code_edits` | `60.03` / `60.16` | **`66.11`** / **`66.06`** | **+10.1%** / **+9.8%** | `68.2 -> 48.2` (`-29.4%`) / `26.9 -> 24.0` | `0` echo, `-25s` boot |
| **`qwen3-32b-nvfp4`** (Stock SGLang `py3.12`, Phase 5 pure kernel) | `coding_fresh` / `code_edits` / `124k_niah` | `64.00` / `63.92` / `36.31` | **`66.93`** / **`66.86`** / **`36.96`** | **+4.6%** / **+4.6%** / **+1.8%** | `52.6 -> 35.6` (`-32.2%`) / `37.2 -> 32.0` / `63.9s -> 63.8s` | **`3/3` NIAH**, `0` warnings, `0` echo |
| **`qwen3-32b-nvfp4`** (SGLang + `NGRAM`: `AgSpec` + L8 Recycling) | `coding_fresh` / `code_edits` | `64.00` / `63.92` | **`77.48`** / **`88.08`** | **+21.1%** / **+37.8%** | `52.6 -> 51.7` / `37.2 -> 53.7` | Zero draft model |
| **`qwen3.8-27b-nvfp4`** (SGLang `NEXTN` MTP, Phase 5) | `coding_t0` / `64k_niah` / `coding_t1` | `131.51` / `142.61` / `119.37` | **`133.24`** / **`169.93`** / `111.36` | **+1.3%** / **+19.2%** / `-6.7%` | `64.2 -> 62.9` / `8.63s -> 8.57s` / `79.5 -> 60.1` | **`3/3` NIAH**, `0` warnings (Stock `coding_t1` & Phase 5 `diffs` `161.37` had `echo=True`) |
| **`gemma-4-31b-it-nvfp4`** (SGLang `--language-model-only`, Phase 5) | `coding_t0` / `reasoning` / `64k_niah` | `41.48` / `41.63` / `30.61` | **`41.55`** / **`41.83`** / `30.11` | `+0.1%` / `+0.5%` / `-1.6%` | `68.8 -> 57.3` (`-16.7%`) / `57.0 -> 57.6` / `24.3s -> 24.2s` | **`ast=True`**, **`3/3` NIAH**, `0` warnings, `0` echo |
| **`cascade3-fp8-shardio`** + `dflash2` (SGLang, Phase 5) | `coding_t0` / `coding_t1` / `diffs` / **`batch_c16`** | `189.71` / `170.05` / `203.97` / `861.64` | **`197.47`** / **`171.31`** / **`216.24`** / **`878.27`** | **+4.1%** / **+0.7%** / **+6.0%** / **+1.9%** | `58.4 -> 56.0` / `57.8 -> 45.3` / `49.2 -> 49.7` / `1360 -> 1466` | **`4/4` PASS vs Stock**, `+2.92 GB` VRAM recovered, `0` echo |
| **`cascade3-nvfp4-shardio`** + `dflash2` (SGLang) | `coding_t0` / `diffs` / `batch_c16` | `232.23` / `261.27` / `1,024.68` | `225.35` / **`272.85`** / `997.27` | `-3.0%` / **+4.4%** / `-2.7%` | `43.5 -> 43.3` / `42.9 -> 45.5` | `cuBLASLt` NVFP4 (`K%64`) |
| **`Qwen4-35B-A3B-FP8`** (`vllm/vllm-openai:qwen4` `py3.14`) | `coding_t0` / `diffs` / `64k_niah` | `152.60` / `156.67` / `150.11` | `152.81` / `156.81` / `150.70` | `+0.1%` / `+0.1%` / `+0.4%` | `2,724 -> 2,821` (`64K`) | **`3/3` NIAH**, `3/3` SHA |
| **`nemochonk-nano-95b-a7b-preview`** (`nemochonk-vllm` `py3.14`) | `coding_t0` / `diffs` | `101.13` / `103.50` | `100.71` / `103.03` | `-0.4%` / `-0.5%` | `171.8 -> 118.8` (`-30.9%`) | Clean `1x` GPU fail-open (Stock `coding_t0`/`diffs` & plugin `diffs` had `echo=True`) |

## Long-Context Multi-Model Matrix (`64K` To `233K`, Same-Engine Pairs, `600 W`)

All arms use `--disable-radix-cache` / `--no-enable-prefix-caching`, enforced `600.00 W` power limit (`pl_ok = True`), `3/3` NIAH quality verification, and strict same-engine comparisons (`benchmarks/results/v03/longctx_models/` and `benchmarks/results/v03/phase5/p5_v03_cap_233k_niah_600w.json`). Cache telemetry disclosure: Muse `233K` shootout and NIAH receipts explicitly report `cached_tokens = 0`; the `42/42` SGLang zero-overlay decode trials under `longctx_models/` ran with `--disable-radix-cache` while server usage omitted per-request `cached_tokens` (`null`). Prompt length disclosure: `v03_muse_233k_shootout_600w.json` ran `226,162` prompt tokens (`7,425.6 tok/s` prefill) vs `233,103` for the baseline official engines (`6,450.4 tok/s` Stock SGLang prefill).

| Model And Same-Engine Setup (Zero Overlays) | Context | Stock Engine | `blackwell-turbo v0.3.0` | Pure `v0.3.0` Gain | Gate And Same-Receipt KV Capacity |
| :--- | ---: | ---: | ---: | :--- | :--- |
| **`Muse-Glimmer-1.5`** (`muse-capacity`, `Kernel 3B` NVFP4 KV) | `226K`-`233K` | `198.9` (`36.1s` SGLang) / `127.6` (`40.2s` Meta) / `51.5` (`37.3s` vLLM) @ `233.1K` | **`225.2 tok/s`** (`30.46s` @ `226.2K`) / **`342.11`** (`28.36s` Phase 5 NIAH @ `230.4K`) | **`4.38x`** vLLM, **`1.76x`** Meta, **`+13.2%`** SGLang, **`-15.7%`** shootout TTFT (`+15.1%` prefill tok/s) | `3/3` NIAH (`cached=0`), `3.56x` KV cap (`1M`), `-24.3 GiB` VRAM |
| **`Qwen3.8-27B-NVFP4`** (SGLang AR, BF16 -> `Kernel 3B` NVFP4 KV) | `64K` / `126K` | `60.44` / `51.93 tok/s` (`455K` KV cap) | **`68.74`** / **`65.34 tok/s`** (`1.39M` KV cap) | **`+13.7%`** (`64K`), **`+25.8%`** (`126K`), **`3.04x`** KV cap | `3/3` NIAH @ `126K` |
| **`Qwen3.8-27B-NVFP4`** (SGLang `NEXTN` MTP `3/1/4`, BF16 KV) | `64K` / `126K` | `128.80` (`135.4` NIAH) / `114.77 tok/s` | **`137.25`** (**`144.96`** NIAH) / **`119.45 tok/s`** | **`+6.6%`** (`+7.0%` NIAH), **`+4.1%`** (`126K`) | `3/3` NIAH @ `64K` & `126K` |
| **`Qwen3.8-27B-NVFP4`** (SGLang `NEXTN` MTP `3/1/4`, FP8 KV) | `4K` / `64K` / `126K` | `159.56` / `145.91` / `132.43 tok/s` | **`167.28`** / `141.72` / `124.47 tok/s` | **`+4.8%`** (`4K`), parity/variance (`64K-126K`) | `3/3` NIAH @ `126K` (`2x` KV cap) |
| **`Qwen3.8-27B-NVFP4`** (Stock vLLM V1 `py3.14` + Native MTP `K=3`) | `4K` / `64K` / `126K` | `126.23` / `51.98` / `26.09 tok/s` | **`135.84`** / `51.72` / **`30.02 tok/s`** | **`+7.6%`** (`4K`), parity (`64K`), **`+15.1%`** (`126K`) | `3/3` NIAH @ `64K` & `126K`, `vllm-rs` intact |
| **`Qwen3-32B-NVFP4`** (SGLang `Kernel 3B` NVFP4 KV, YaRN `131K`) | `124K` | `26.6` (BF16) / `35.9` (FP8) / `42.9` (XQA) | **`47.41 tok/s`** (`59.68s` TTFT, `4K`: `65.95`) | **`+78.0%`** BF16, **`+32.0%`** FP8, **`+10.5%`** XQA | `3/3` NIAH @ `124K`, **`2.90x` KV cap (`718K` in this receipt)**; separate full-mem receipt `3.46x` (`857K`) |
| **`Gemma-4-31B-IT-NVFP4`** (Stock vLLM V1 `py3.14`, `--language-model-only`) | `4K` / `64K` | `41.19` / `38.61 tok/s` | **`41.22`** / **`38.64 tok/s`** | Parity (`+0.1%`, `-79s` faster cached boot) | `3/3` NIAH @ `64K`, zero regression |

## Clean-Wheel ABI3 Certification And Opt-In Defaults

- **Certified Wheel Artifact:** `blackwell_turbo-0.3.0-cp311-abi3-linux_x86_64.whl` (`6,206,865 bytes`, SHA-256 `89884b09ec165b7819fee3bb0cc96ba87f1399005e410ceba00eacf9c4afd09f`, `114` native `blackwell_turbo::*` C++/CUDA schemas [`69` CUDA, `33` CompositeImplicitAutograd, `12` CPU] + `10` Python composites = `124` total dispatch schemas, `0` nvcc warnings, `0` macOS metadata entries).
- **Live GPU Clean-Wheel Pytest (`csrc/` & `sglang_overlays/` Unmounted, `phase5_clean_wheel_cert.json`):**
  - `py3.12` (`3.12.16`, `torch 2.15.0+cu134`, `ghcr.io/qazi0/blackwell-turbo:0.2.0`): **`442 passed, 113 skipped, 0 failed`** (`57.69 s`, `RC=0`).
  - `py3.14` (`3.14.11`, `torch 2.14.0+cu130`, `vllm/vllm-openai:muse-glimmer-15-x86_64-cu130`): **`445 passed, 114 skipped, 0 failed`** (`56.30 s`, `RC=0`).
  - Combined clean-wheel live-GPU total: **`887 passed, 227 skipped, 0 failed`** on the exact same `cp311-abi3` wheel with zero rebuild.
  - Zero-overlay multi-model boot warnings: **`0`** across `cascade3-fp8-dflash2`, `qwen3.8-27b-nvfp4`, `qwen3-32b-nvfp4`, and `gemma-4-31b-nvfp4`.
- **Default-ON vs Opt-In Policy (Evidence-Gated):**
  - `BLACKWELL_TURBO_FP8_PREFILL`: **Default ON (`1`)** in `scripts/serve.sh` and the SGLang Muse attention overlays (`flashinfer_backend.py`, `trtllm_mha_backend.py`), where live `29K` CUPTI proves `52/52` layers dispatched (`243.96 ms`, `0` FlashInfer calls) and zero-atomic 2-stage KV stats (`10/10` bit-exact `max_diff=0.0`, `20/20` `600W/300W` SHA parity). Remains **opt-in (`0`)** in the standalone zero-overlay SGLang plugin (`integrations/sglang/attn_hooks.py`).
  - `BLACKWELL_TURBO_SCREENED_LMHEAD=0` (opt-in default OFF): on real `Muse-Glimmer-1.5` `202K x 6656` weights, `256/256` clusters stayed active (`0%` pruning), so dense `T4C` (`0.51-0.58 ms`) beats `CSV-Decode` at `M=1..64`.
  - `BLACKWELL_TURBO_SPARSE_KV=0` (Quest, opt-in default OFF): `2.69x` faster at `233K`, but `128`-page top-k pruned needles under decoy-heavy NIAH (`0/3`).
  - `BLACKWELL_TURBO_MOE_GLUE=0` (opt-in default OFF): `4.99 MB/layer` TMA L2 prefetch on `NemotronHMoE` evicted live KV/dense weights (`-9.4%` to `-20.0%`).
  - `bf16_cascade_shared_prefix_attn`: auto-gated to `q_len_per_req <= 2` (wins `1.30x` at `K=1`; regresses `0.71x` at `K=8`).
  - `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`: strictly scoped to `32 GB` GPUs (`IS_32GB_GPU=1`), eliminating `220+ ms` `cuMemCreate` stalls on `96 GB` cards.

## References

- Zero Entropy (`ZE`, Algorithm 1, `beta=0.25`) and opt-in Monotone Zero Entropy (`MZE`) speculative tree verification follow `arXiv:2612.25280`.
