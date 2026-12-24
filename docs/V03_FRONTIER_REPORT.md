# Blackwell-NVFP4 v0.3.0 Optimization Report

All numbers in this report are computed directly from committed raw JSON receipts under `benchmarks/results/v03/` and verified by `python3 scripts/verify_v03_tables.py`. Every benchmark ran on a single `RTX PRO 6000 Blackwell Server Edition` (`sm_120a`, `188 SMs`, `96 GB` GDDR7, `128 MB` L2, `99 KiB` SMEM, CUDA `13.4`) at verified enforced power limits (`600.00 W` and `300.00 W`) with prefix caching disabled (`cached_tokens = 0`) on every uncached panel.

## Executive Summary

`blackwell-nvfp4 v0.3.0` expands the standalone `cp311-abi3` wheel from `38` operators in `v0.2.0` to `56` exported Python/FakeTensor operators (`115` registered `blackwell_nvfp4::*` native schemas across `12` CUDA and `3` C++ translation units, `0` nvcc warnings on `sm_120a`, `5.8 MB` single wheel serving both `py3.12` SGLang and `py3.14` Stock vLLM V1 with zero rebuild).

Headline end-to-end improvements on `1x` RTX PRO 6000 Blackwell (`Muse-Glimmer-1.5-30B-NVFP4` + `DFlash-2`, `600 W` / `300 W`, default `BLACKWELL_NVFP4_ENABLE=1`):

- **Fresh Code Generation (`Panel F`, `T=0.0`, `B=16 + V=64`):** `541.11 tok/s` mean (`530.94` median) at `600 W` (`+19.8%` vs `v0.2.0`, `+37.3%` vs Stock SGLang `394.1`, `+17.8%` vs Meta `muse-inference` `459.2`, `+20.5%` vs Stock vLLM `449.0`) and `475.30 tok/s` at `300 W` (`+13.4%` vs `v0.2.0`), `4/4` EOS, `8/8` bit-exact SHA-256 parity between `600 W` and `300 W`.
- **Stochastic Fresh Coding (`Panel F_stoch`, `T=1.0, top_k=64, top_p=0.95`):**
  - Default lossless **Zero Entropy (`ZE`, `beta=0.25`)**: `487.25 tok/s` (`600 W`, `+35.8%` vs `v0.2.0`) and `478.29 tok/s` (`300 W`, `+28.5%` vs `v0.2.0`).
  - Wide `B=24 + V=64` lossless `ZE` (`MEM_FRACTION=0.62`): `555.06 tok/s` (`+54.7%` vs `v0.2.0`).
  - Opt-in **Monotone Zero Entropy (`MZE`)**: `586.99 tok/s` (`B=16`) and `607.74 tok/s` (`B=24`, median `621.33`, `4/4` EOS, `+69.4%` vs `v0.2.0`).
- **Code Rewrites (`Panel L`, `T=0.0`):** `1,174.70 tok/s` mean and `2,997.74 tok/s` on `p1_verbatim_bugfix` (`+46.0%` mean / `+62.9%` `p1` vs `v0.2.0`, `3.74x` vs Stock SGLang `800.9`, `3.36x` vs Meta `muse-inference` `893.5`, `3.63x` vs Stock vLLM `825.0`); wide `B=24 + V=64` reaches `1,437.05` mean and `3,831.26 tok/s` on `p1` (`4.78x` vs Stock SGLang, `4.29x` vs Meta, `4.64x` vs vLLM), with exact SHA `93a0a1fc43` preserved across `v0.2.0`, `v0.3.0 B=16`, `300 W`, and `B=24`.
- **Strict 7/7 Coding Diffs (`bench_agentic_diffs`, `600 W`):** `1,659.0 tok/s` strict 7/7 weighted (`2.67x` vs Stock SGLang `621.8` and Meta `622.4`, `3.40x` vs Stock vLLM `487.6`, `+21.3%` vs `v0.2.0` `1,367.4`), with `json_edit_file` reaching `1,857.0` weighted (`2,990.7` on `json_edit_4k`), `search_replace` `1,806.2` weighted (`2,693.2` on `sr_module_32k`), and `codex_apply_patch_32k` `864.6`.
- **Cold Prefill (`29K` NIAH, `cached=0`, `3/3` Needles Exact):** Cold TTFT dropped from `2.8845 s` (`v0.2.0`) to `1.9731 s` (`14,650.9 tok/s`, `-31.6%` TTFT / `+46.2%` prefill speed) via CUDA 13.4+ `cuBLASLt` NVFP4 (`1,422.9-1,448.0 TFLOPS`), `0.00 ms` `cuBLASLt` Memsets (down from `99.75 ms`), `7.57x` fused `add_rmsnorm_fp4_quant`, `1.54-1.61x` PDL `bf16_to_fp4_dynamic_quant`, and lossless draft KV tail capping.
- **233K Long Context (`muse-capacity`, `NVFP4` Global KV + BF16 SWA, `3/3` Needles Exact):** Cold TTFT dropped `37.04 s -> 31.3051 s` (`-15.5%`), auto-enabled `Kernel 3B` (`USE_NVFP4_QK=1`) cut 233K attention from `4.07 -> 2.71 ms/round` (`-33.6%`), and unprofiled NIAH decode reached `326.78 tok/s`.
- **Multi-Model Zero-Overlay Plugin Matrix (`600 W`, Single ABI3 Wheel):**
  - **Stock vLLM V1 (`py3.14`, `vllm-rs` Rust frontend preserved):** `Qwen3-32B-NVFP4` gained `+10.1%` decode (`60.03 -> 66.11 tok/s`), `-29.3%` TTFT (`68.2 -> 48.2 ms`), and `-25 s` faster startup (`133 s -> 108 s`).
  - **Stock SGLang (`py3.12`, zero overlays):** `Qwen3-32B-NVFP4` gained `+4.5%` pure-kernel (`64.00 -> 66.88 tok/s`, `3/3` NIAH at `131K`), jumping to `+21.1%` fresh coding (`77.48 tok/s`) and `+37.8%` code edits (`88.08 tok/s`) with `NGRAM` (`AgSpec` 3-tier suffix + Layer 8 GPU `TokenRecyclingTable`, zero draft model). `Qwen3.8-27B-NVFP4` (`NEXTN` MTP) reached `+2.2%` `coding_t0` (`134.45 tok/s`) and `+5.8%` `64K` NIAH (`150.88 tok/s`, `3/3` needles). `cascade3-fp8-shardio` + `dflash2` reached `+5.5%` `coding_t0` (`200.19 tok/s`, `-27.4%` TTFT). `Gemma-4-31B-IT-NVFP4` cut TTFT `-18.2%` (`3/3` AST, `3/3` NIAH). `Qwen4-35B-A3B-FP8` and `nemochonk-nano-95b-a7b-preview` booted and passed on `1x 96 GB` GPU with clean fail-open behavior.

## Architecture Gate And Optimization Layers

Phase 0B CUPTI profiling established that `v0.2.0` kept the RTX PRO 6000 busy `87.7%` of each decode round (`18.08 ms` GPU busy out of `20.62 ms` uninstrumented wall time), with `2.23 ms` (`10.8%`) of exposed host/launch gap. Based on that evidence, `v0.3.0` retained the drop-in SGLang/vLLM wheel architecture and eliminated host overhead directly via CUDA 13.4+ `cudaGraphConditionalNode` (`CondWhileRunner`, `17.04 us/round`), C++20 `step_controller`, zero-sync GPU scatter paths, and single-op C++ composite kernels.

| Layer | Component | Default Status | Key Measured Silicon Proof |
| :--- | :--- | :--- | :--- |
| 1. Zero-Python Control | `CondWhileRunner` (`While` + `Switch` + `PinnedTokenRing`) & C++20 `step_controller` | Ready (`ops.cond_graph`) | `17.04 us/round` live CUDA 13.4 `While` + 4-branch `Switch`, NULL-stream capture PASS |
| 2. CUDA 13.4 / PTX 9.1 | `T4A` v0.3 (`PDL`, `L2::evict_first`, 4-CTA `w_sf` swizzle, `LDG.256`, `w4a4_mlp_*_fused_c`) | Default ON | `1,219-1,230 GB/s` cold-L2 `M=1`; live FFN `9.86 -> 8.62 ms/round` (`-12.6%`) |
| 3. Fusion & Top-K | Attention-Bridge (`M<=64`), `fused_add_rmsnorm_fp4_quant` (`M<=16384`), `bf16_to_fp4_dynamic_quant`, `logit_softcap_topk64`, Sparse `L=last` | Default ON | `7.57x` `add_rmsnorm_fp4` (`M=8192`); `7.40x` bit-exact `logit_softcap_topk64` (`262K`) |
| 4. Prefill Compute | Native CUDA 13.4+ `cuBLASLt` NVFP4 (`skip_c_memset` NaN-verified) + `swiglu_to_nvfp4_swizzled` + `prewarm_shapes` | Default ON (`M>128`) | `1,448.0 TFLOPS` (`muse_down`); `cuBLASLt` Memsets `99.75 -> 0.00 ms` |
| 5. Speculative Algos | `DFlashTreeBuilder` v3 (`ZE` `beta=0.25`, `DICE`, opt-in `MZE`, `B=24+V=64`, `ff_tokens`, `rho_e`), zero-alloc two-step `ze_mze_tree_accept`, 3-tier `AgSpec` | `ZE` ON / `MZE` opt-in | Peak VRAM `1.15 GiB -> 1.27 MiB` (`905x`); lossless `ZE` `+35.8%`; `MZE` `+69.4%` |
| 6. Long-Context & KV | `Kernel 3B` (`USE_NVFP4_QK=1`), 2-level Cascade merge, Split-P Quest sparse KV, Ping-Pong `fp8_prefill_attn`, Hadamard 3.31b `KV2V` | `Kernel 3B` & `Cascade` ON; Quest / FP8 prefill / Hadamard opt-in | `Kernel 3B` `-33.6%` live `233K` attn; `Cascade B=45` `2.59x`; `Quest` `2.69x`; `fp8_prefill` `1.25-1.28x` vs SDPA |
| 7. Multi-Precision & MoE | 2x `mxf8f6f4` FP8 Swap-AB (`per_ch`, `1x128`, `OCP MXFP8`), `s8` INT8 Swap-AB, universal MoE PDL glue + TMA prefetch, `EC-Screen` / `CSV-Decode` `lm_head`, `TEAL` sparse | `FP8`/`INT8` ON; MoE TMA / Screened / `TEAL` opt-in | `FP8`/`INT8` `cos=0.999999`, `865 GB/s`; `CSV-Decode M=1` `5.48-5.61x`; `EC-Screen M=1` `1.60x`; `TEAL 40%` `1.17x` vs `T4A` |
| 8. Self-Speculation & GDN | `< 2 MB` GPU `TokenRecyclingTable` (SplitMix64), 0-spill snapshot-free `gdn_tree_verify` / `gdn_tree_commit` (`D_k<=256, V<=64`), `MTP_HYBRID` | Auto on `NGRAM` / opt-in `MTP_HYBRID` | `TokenRecycling` `+21.1%` fresh / `+37.8%` edits on `Qwen3-32B`; `GDN` `cos=1.000000`, `max_abs_err=0.0` |

## Muse-Glimmer-1.5 Generation-Over-Generation And Multi-Engine Gains (`600 W` And `300 W`)

All arms use identical prompts, identical `Muse-Glimmer-1.5-30B-NVFP4` + `DFlash-2` checkpoints, `cached_tokens = 0` on every uncached panel, and enforced power-limit verification (`benchmarks/results/v03/phase0/phase0c_compiled_summary.json` and `benchmarks/results/v03/muse_final/phase4c_compiled_summary.json`).

### 600 W Enforced Power Limit (`1x` RTX PRO 6000 Blackwell SE)

| Benchmark (600 W) | `v0.2.0` Baseline | `v0.3.0` Final (`B=16`) | `v0.3.0` vs `v0.2.0` | `v0.3.0` vs Stock Engines |
| :--- | ---: | ---: | ---: | :--- |
| `Panel F` (`T=0.0`, mean / med tok/s) | `451.80` / `472.28` | **`541.11`** / **`530.94`** (`4/4` EOS) | **+19.8%** / +12.4% | **+37.3%** Stock SGLang (`394.1`), **+17.8%** Meta (`459.2`), **+20.5%** vLLM (`449.0`) |
| `Panel F_stoch` (`T=1.0`, lossless ZE, mean / med) | `358.74` / `345.87` | **`487.25`** / **`483.34`** (`4/4` EOS) | **+35.8%** / +39.7% | Wide `B=24` lossless `ZE`: **`555.06`** (**+54.7%**); opt-in `MZE`: **`607.74`** |
| `Panel L` (`T=0.0`, mean / `p1` tok/s) | `804.61` / `1,840.18` | **`1,174.70`** / **`2,997.74`** | **+46.0%** / **+62.9%** | `p1`: **`3.74x`** SGLang (`800.9`), **`3.36x`** Meta (`893.5`), **`3.63x`** vLLM (`825.0`) |
| `29K NIAH` (`cached=0`, `3/3` needles, TTFT / tok/s) | `2.8845 s` / `10,021.9` | **`1.9731 s`** / **`14,650.9`** | **-31.6% TTFT** (+46.2%) | `cuBLASLt` NVFP4 + `0.00 ms` Memsets + `7.57x` fused prefill norm-quant |
| `bench_agentic_diffs` (strict `7/7` wtd / all-9 mean) | `1,367.4` / `1,284.4` | **`1,659.0`** / **`1,541.5`** | **+21.3%** / **+20.0%** | Strict `7/7`: **`2.67x`** SGLang (`621.8`) & Meta (`622.4`), **`3.40x`** vLLM (`487.6`) |
| `c=16 @ 3.8K` (`K=8`: wall / agg e2e / stream med) | `6.664 s` / `614.7` / `135.8` | **`5.340 s`** / **`767.1`** / **`144.9`** | **-19.9% wall** / +24.8% | **`1.39x`** SGLang (`7.41s`), **`1.43x`** vLLM (`7.64s`), **`1.57x`** TRT-Edge (`8.38s`), **`3.04x`** Meta (`16.25s`) |
| `agents_89` (`45x3`, `T=1.0`, `K=8`: tpm / warm p90) | `127.94` / `633.9 ms` | **`159.61`** / **`462.6 ms`** (`79/79` tools) | **+24.8% tpm** / **-27.0% p90** | `79/79` valid tool calls across 135 concurrent multi-turn agent turns |

### 300 W Enforced Power Limit (`1x` RTX PRO 6000 Blackwell SE)

| Benchmark (300 W) | `v0.2.0` Baseline | `v0.3.0` Final (`B=16`) | `v0.3.0` vs `v0.2.0` | Notes And Gates |
| :--- | ---: | ---: | ---: | :--- |
| `Panel F` (`T=0.0`, mean / med tok/s) | `419.12` / `424.44` | **`475.30`** / **`465.94`** (`4/4` EOS) | **+13.4%** / +9.8% | `8/8` bit-exact SHA-256 parity with `600 W` |
| `Panel F_stoch` (`T=1.0`, lossless ZE, mean / med) | `372.21` / `352.41` | **`478.29`** / **`491.87`** (`4/4` EOS) | **+28.5%** / +39.6% | `98.2%` of `600 W` throughput at half power |
| `Panel L` (`T=0.0`, mean / `p1` tok/s) | `863.23` / `2,055.62` | **`1,022.72`** / **`2,581.05`** | **+18.5%** / +25.6% | Exact `p1` SHA `93a0a1fc43` |
| `29K NIAH` (`cached=0`, `3/3` needles, TTFT / tok/s) | `3.3355 s` / `8,666.8` | **`2.7328 s`** / **`10,578.3`** | **-18.1% TTFT** (+22.1%) | `3/3` needles exact, `cached_tokens=0` |
| `bench_agentic_diffs` (mean / weighted tok/s) | `1,225.9` / `930.5` (`7/9`) | **`1,352.7`** / **`961.5`** (`7/9`) | **+10.3%** / +3.3% | Strict `7/7` JSON/SR/Codex valid |
| `c=16 @ 3.8K` (`K=8`: wall / agg e2e / stream med) | `9.045 s` / `452.9` / `109.6` | **`7.529 s`** / **`544.0`** / **`114.1`** | **-16.8% wall** / +20.1% | **`1.31x`** SGLang (`9.84s`), **`1.42x`** vLLM (`10.66s`), **`2.55x`** Meta (`19.17s`) |
| `agents_89` (`45x3`, `T=1.0`, `K=8`: tpm / warm p90) | `96.31` / `744.8 ms` | **`125.97`** / **`515.6 ms`** (`83/83` tools) | **+30.8% tpm** / **-30.8% p90** | `83/83` valid tool calls |

### Opt-In `B=24 + V=64`, Opt-In `MZE`, And `233K` Capacity (`600 W`)

- **Wide `B=24 + V=64` (`MEM_FRACTION=0.62`, auto-selected by `scripts/serve.sh` when `MUSE_DFLASH_BLOCK_SIZE>=24`):** `Panel F` `510.59 tok/s`, lossless `ZE` `Panel F_stoch` **`555.06 tok/s`** (`+54.7%` vs `v0.2.0`), `Panel L` **`1,437.05`** mean / **`3,831.26 tok/s`** `p1` (`4.78x` vs Stock SGLang, `4.29x` vs Meta, `4.64x` vs vLLM, exact SHA `93a0a1fc43`).
- **Opt-In `MZE` (`BLACKWELL_NVFP4_SPEC_MODE=mze`):** `B=16 + V=64` reaches **`586.99 tok/s`** (`603.37` median, `4/4` EOS, `mean_ctok=1,599.5` vs `ZE` `1,677`); `B=24 + V=64` reaches **`607.74 tok/s`** (`621.33` median, `4/4` EOS, `mean_ctok=1,605.2`, `+69.4%` vs `v0.2.0`). Note: `MZE` is an approximate monotone-certificate sampler and remains strictly opt-in.
- **`233K` `muse-capacity` (`NVFP4` Global KV + BF16 SWA, `reasoning_effort=low`):** Default (`Kernel 3B` auto-ON) achieves `3/3` needles exact at `230,412` prompt tokens (`cached=0`), cold TTFT **`31.3051 s`** (`7,360.2 tok/s`, `-5.73 s` vs `v0.2.0`'s `37.04 s`), and **`326.78 tok/s`** decode. Opt-in `Quest` (`BLACKWELL_NVFP4_SPARSE_KV=1`) pruned the `3` needle pages out of its `128`-page top-k budget (`0/3` needles) while keeping the decoy, confirming it must stay opt-in only.

### Live CUPTI Waterfall Proof (`600 W`, `ms/round`)

| Profiled Scenario | Wall (`v0.2.0 -> v0.3.0`) | GPU Busy | Host Gap | FFN (`T4A`) | Attention | Active Syncs / Rnd |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `c=1 @ 3.8K V=64 T=0.0` | `24.43 -> 21.16 ms` (`-13.4%`) | `18.08 -> 16.50 ms` | `6.04 -> 4.22 ms` | `9.86 -> 8.62 ms` | `1.98 -> 1.79 ms` | `3` (`nonzero=0`) |
| `c=1 @ 3.8K V=64 T=1.0` (ZE) | `24.92 -> 21.45 ms` (`-13.9%`) | `18.53 -> 16.68 ms` | `6.07 -> 4.33 ms` | `9.86 -> 8.63 ms` | `2.28 -> 1.80 ms` | `5 -> 3.0` (`nonzero=0`) |
| `c=1 @ 233K K=16` (`Kernel 3B`) | `21.70 -> 19.81 ms` (`-8.7%`) | `17.83 -> 16.14 ms` | `3.32 -> 2.86 ms` | `8.70 -> 8.27 ms` | `4.07 -> 2.71 ms` (**`-33.6%`**) | `Kernel 3B` `<true,true>` |

On `29K` cold prefill, `cuBLASLt` `Memset` overhead dropped from `99.75 ms` (`1,180` total Memsets / `106.04 ms`) to **`0.00 ms`** (`524` Memsets / `5.22 ms`, `-95.1%`).

## 13-Family SM120a Cold-L2 Kernel Microbenchmarks (`600 W`, `256 MiB` L2 Flush)

Receipts: `benchmarks/results/v03/microbench/{phase3_kernel_microbench,phase3_fp8_int8,phase3b_iter3a_recheck,phase3b_cond_nullstream}.json` and `benchmarks/results/v03/muse_final/{phase4c_fix3_new_ops,phase4c_fix3_quest_csv}.json`.

| Kernel Family | Representative Shape | Measured Latency / Throughput | Speedup vs Baseline | Numerical Parity |
| :--- | :--- | ---: | ---: | :--- |
| `cublaslt_nvfp4_gemm` | `muse_down` `M=8192` / `gate_up` `M=4096` / `qkvg` `M=4096` | `1,349.6 us` (`1,448.0 TF`) / `1,506.3 us` (`1,297.4 TF`) / `438.3 us` (`1,082.9 TF`) | `2.38x` vs `T4B` (`qkvg`) | `cos=0.9999986`, `0` NaNs |
| `fused_add_rmsnorm_fp4_quant` | `M=8192, H=6656` | `260.10 us` | **`7.57x`** vs unfused (`1,968.13 us`) | `cos_res=1.0`, `cos_gemm=0.999327` |
| `bf16_to_fp4_dynamic_quant` | `M=4096` / `M=8192` (`H=6656`) | `78.82 us` / `202.75 us` | **`1.61x`** / **`1.54x`** vs PyTorch | `cos=0.9999999`, `alpha_err=0.0`, NaN-safe |
| `logit_softcap_topk64` | `V=202K M=192` / `V=262K M=192` | `188.4 us` / `223.2 us` | **`5.94x`** / **`7.40x`** vs PyTorch | `100%` bit-exact (`max_err=0.0`) |
| `fp8_swapab_gemm` & `int8_swapab_gemm` | `6656x6656`, `M=1..64` (all 3 FP8 modes + `dp4a`/`s8` MMA) | `51.2 us` (`865 GB/s`) @ `M=1`; `55.3-61.4 us` (`92-103 TF`) @ `M=64` | Native SM120a Swap-AB | `cos=0.9999986-0.9999987` |
| `nvfp4_cascade_prefix_merge` | `B=45, 8K` shared prefix | `80.5 us` | **`2.59x`** vs unmerged (`208.1 us`) | `cos=0.99944`, `-inf` safe |
| `nvfp4_nope_attn_v3` (`Kernel 3B`) | `233K, V=64, USE_NVFP4_QK=1` | `510 us` | **`1.163x`** vs BF16 QK (`593 us`) | `cos=0.9968` |
| `sparse_page_score_topk` (Quest) | `233K, V=64` (`Stage 1 + Stage 2`) | `147.8 us` Stage 1 / `190.4 us` total | **`2.69x`** vs dense `Kernel 3B` | Needle selected, `fallback=0` |
| `fp8_prefill_attn` (Ping-Pong `cp.async`) | `8K` Ragged / Paged | `1,525.6 us` (`360.4 TF`) / `1,498.1 us` | **`1.25x-1.28x`** vs BF16 SDPA | `cos=0.999315` |
| `hadamard_kv2v_decode_attn` (`3.3125 b`) | `16K` GQA-shared Split-KV | `114.7 us` (`121.1 GB/s`) | **`6.57x`** vs initial kernel | `cos=1.000000`, `max_abs_err=0.0` |
| `csv_decode_lmhead` (NVFP4 `202K`) | `202K x 6656`, `M=1` / `M=8` | `103.3-105.5 us` / `284.7-316.4 us` | **`5.48x-5.61x`** (`M=1`), **`1.96x-2.17x`** (`M=8`) vs T4C | `100%` bit-exact argmax |
| `ec_screen_lmhead` (BF16 `152K`/`262K`) | `M=1` certified / uncertified fallback | `695 us` (`152K`) / `1,165 us` (`262K`) | **`1.60x`** vs dense `lm_head` | `100%` bit-exact argmax |
| `teal_sparse_w4a4_gemm` (`40%` sparse) | `6656 x 17920`, `M=1` / `M=16` | `63.6 us` / `63.5 us` | **`1.15x-1.17x`** vs dense `T4A v0.3` | `0%` bit-exact (`cos=1.0, err=0.0`) |
| `gdn_tree_verify` & `gdn_tree_commit` | `D_k=128/256, V=16..64` | `123-498 us` (`D_k=128`) / `236-970 us` (`D_k=256`) | Snapshot-free, CUDA-graph safe | `cos=1.000000`, `max_abs_err=0.0` |
| `CondWhileRunner` (`While` + `Switch`) | 4 rounds, 4 branches, NULL stream | `17.04 us/round` | **`123x`** below `v0.2.0` host gap | Direct NULL-stream capture PASS |

## Multi-Model Realistic Matrix (`600 W`, Zero Overlays, Single ABI3 Wheel)

All arms pair Stock unpatched runtimes against the exact same `blackwell_nvfp4-0.3.0-cp311-abi3-linux_x86_64.whl` wheel with zero overlays (`benchmarks/results/v03/matrix/phase4d_compiled_summary.json` and `*_iter4_600w.json`).

| Model And Runtime (Zero Overlays) | Scenario | Stock tok/s | `v0.3.0` tok/s | Delta tok/s | Stock -> `v0.3.0` TTFT (ms) | Quality Gate |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`qwen3-32b-nvfp4`** (Stock vLLM V1 **`py3.14`**, `vllm-rs`) | `coding_fresh` / `code_edits` | `60.03` / `60.16` | **`66.11`** / **`66.06`** | **+10.1%** / **+9.8%** | `68.2 -> 48.2` / `26.9 -> 24.0` | `0` echo, `-25s` boot |
| **`qwen3-32b-nvfp4`** (Stock SGLang `py3.12`, pure kernel) | `coding_fresh` / `code_edits` / `124k_niah` | `64.00` / `63.92` / `36.31` | **`66.88`** / **`66.79`** / **`36.96`** | **+4.5%** / **+4.5%** / **+1.8%** | `52.6 -> 113.0` / `37.2 -> 46.5` / `63.9s -> 64.2s` | **`3/3` NIAH** (`131K`) |
| **`qwen3-32b-nvfp4`** (SGLang + `NGRAM`: `AgSpec` + L8 Recycling) | `coding_fresh` / `code_edits` | `64.00` / `63.92` | **`77.48`** / **`88.08`** | **+21.1%** / **+37.8%** | `52.6 -> 51.7` / `37.2 -> 53.7` | Zero draft model |
| **`qwen3.8-27b-nvfp4`** (SGLang `NEXTN` MTP, Iter 4) | `coding_t0` / `64k_niah` / `diffs` | `131.51` / `142.61` / `156.97` | **`134.45`** / **`150.88`** / `153.14` | **+2.2%** / **+5.8%** / `-2.4%` | `75.2 -> 58.7` (`diffs`, `-21.9%`) | **`3/3` NIAH** |
| **`gemma-4-31b-it-nvfp4`** (SGLang `--language-model-only`) | `coding_t0` / `reasoning` / `64k_niah` | `41.48` / `41.63` / `30.61` | **`41.73`** / **`41.83`** / `30.08` | `+0.6%` / `+0.5%` / `-1.7%` | `68.8 -> 56.3` (`-18.2%`) / `24.3s -> 24.3s` | **`3/3` AST**, **`3/3` NIAH** |
| **`cascade3-fp8-shardio`** + `dflash2` (SGLang, Iter 4) | `coding_t0` / `diffs` / `batch_c16` | `189.71` / `203.97` / `861.64` | **`200.19`** / **`205.25`** / `692.05` | **+5.5%** / `+0.6%` / `-19.7%` | `58.4 -> 42.4` (`-27.4%`) | `ModelOptFp8` Swap-AB |
| **`cascade3-nvfp4-shardio`** + `dflash2` (SGLang) | `coding_t0` / `diffs` / `batch_c16` | `232.23` / `261.27` / `1,024.68` | `225.35` / **`272.85`** / `997.27` | `-3.0%` / **+4.4%** / `-2.7%` | `43.5 -> 43.3` / `42.9 -> 45.5` | `cuBLASLt` NVFP4 (`K%64`) |
| **`Qwen4-35B-A3B-FP8`** (`vllm/vllm-openai:qwen4` `py3.14`) | `coding_t0` / `diffs` / `64k_niah` | `152.60` / `156.67` / `150.11` | `152.81` / `156.81` / `150.70` | `+0.1%` / `+0.1%` / `+0.4%` | `2,724 -> 2,821` (`64K`) | **`3/3` NIAH**, `3/3` SHA |
| **`nemochonk-nano-95b-a7b-preview`** (`nemochonk-vllm` `py3.14`) | `coding_t0` / `diffs` | `101.13` / `103.50` | `100.71` / `103.03` | `-0.4%` / `-0.5%` | `171.8 -> 118.8` (`-30.8%`) | Clean `1x` GPU fail-open |

## Long-Context Multi-Model Matrix (`64K` To `233K`, Same-Engine Pairs, `600 W`)

All arms use self-calibrated zero-cache prompts (`cached_tokens = 0`), enforced `600.00 W` power limit (`pl_ok = True`), `3/3` NIAH quality verification, and strict same-engine comparisons (`benchmarks/results/v03/longctx_models/`).

| Model And Same-Engine Setup (Zero Overlays) | Context | Stock Engine | `blackwell-nvfp4 v0.3.0` | Pure `v0.3.0` Gain | Gate And KV Capacity |
| :--- | ---: | ---: | ---: | :--- | :--- |
| **`Muse-Glimmer-1.5`** (`muse-capacity`, `Kernel 3B` NVFP4 KV) | `233K` | `198.9` (`36.1s` SGLang) / `127.6` (`40.2s` Meta) / `51.5` (`37.3s` vLLM) | **`225.2 tok/s`** (`30.46s` TTFT) / **`326.78`** NIAH | **`4.38x`** vLLM, **`1.77x`** Meta, **`+13.2%`** SGLang, **`-15.6%`** TTFT | `3/3` NIAH, `3.56x` KV cap (`1M`), `-24.3 GiB` VRAM |
| **`Qwen3.8-27B-NVFP4`** (SGLang AR, BF16 -> `Kernel 3B` NVFP4 KV) | `64K` / `126K` | `60.44` / `51.93 tok/s` (`455K` KV cap) | **`68.74`** / **`65.34 tok/s`** (`1.39M` KV cap) | **`+13.7%`** (`64K`), **`+25.8%`** (`126K`), **`3.04x`** KV cap | `3/3` NIAH @ `126K` |
| **`Qwen3.8-27B-NVFP4`** (SGLang `NEXTN` MTP `3/1/4`, BF16 KV) | `64K` / `126K` | `128.80` (`135.4` NIAH) / `114.77 tok/s` | **`137.25`** (**`144.96`** NIAH) / **`119.45 tok/s`** | **`+6.6%`** (`+7.0%` NIAH), **`+4.1%`** (`126K`) | `3/3` NIAH @ `64K` & `126K` |
| **`Qwen3.8-27B-NVFP4`** (SGLang `NEXTN` MTP `3/1/4`, FP8 KV) | `4K` / `64K` / `126K` | `159.56` / `145.91` / `132.43 tok/s` | **`167.28`** / `141.72` / `124.47 tok/s` | **`+4.8%`** (`4K`), parity/variance (`64K-126K`) | `3/3` NIAH @ `126K` (`2x` KV cap) |
| **`Qwen3.8-27B-NVFP4`** (Stock vLLM V1 `py3.14` + Native MTP `K=3`) | `4K` / `64K` / `126K` | `126.23` / `51.98` / `26.09 tok/s` | **`135.84`** / `51.72` / **`30.02 tok/s`** | **`+7.6%`** (`4K`), parity (`64K`), **`+15.1%`** (`126K`) | `3/3` NIAH @ `64K` & `126K`, `vllm-rs` intact |
| **`Qwen3-32B-NVFP4`** (SGLang `Kernel 3B` NVFP4 KV, YaRN `131K`) | `124K` | `26.6` (BF16) / `35.9` (FP8) / `42.9` (XQA) | **`47.41 tok/s`** (`59.68s` TTFT, `4K`: `65.95`) | **`+78.0%`** BF16, **`+32.0%`** FP8, **`+10.5%`** XQA | `3/3` NIAH @ `124K`, `3.46x` KV cap (`857K`), `122K` edit PASS |
| **`Gemma-4-31B-IT-NVFP4`** (Stock vLLM V1 `py3.14`, `--language-model-only`) | `4K` / `64K` | `41.19` / `38.61 tok/s` | **`41.22`** / **`38.64 tok/s`** | Parity (`+0.1%`, `-79s` faster cached boot) | `3/3` NIAH @ `64K`, zero regression |

## Clean-Wheel ABI3 Certification And Caveats

- **Wheel Artifact:** `blackwell_nvfp4-0.3.0-cp311-abi3-linux_x86_64.whl` (`6,059,917 bytes`, SHA-256 `6ba8e03aa2b791b04c08d260e0601fe5ba5777ff91b193fba69e1e259305c189`, `56` exported Python/FakeTensor ops, `115` native `blackwell_nvfp4::*` schemas).
- **Live GPU Clean-Wheel Pytest (`csrc/` Unmounted, `phase4e_clean_wheel_cert.json`):** `py3.14` (`vllm/vllm-openai:muse-glimmer-15-x86_64-cu130`, `torch 2.14.0+cu130`): **`35 passed, 7 skipped, 0 failed` (`RC=0`)**; `py3.12` (`ghcr.io/qazi0/blackwell-nvfp4:0.2.0`, `torch 2.15.0+cu134`): **`388 passed, 94 skipped`**, `0` CUDA or runtime failures (the single recorded test failure at `tests/test_v03_mtp_gdn.py:880` asserted SGLang was absent while running inside an SGLang container and was patched immediately after the cert capture).
- **Known Scope Caveats And Opt-In Defaults:**
  - `BLACKWELL_NVFP4_FP8_PREFILL=0` (opt-in default OFF): although standalone `fp8_prefill_attn` beats BF16 SDPA by `1.25-1.28x` on `8K` ragged and paged inputs, `Muse-Glimmer-1.5` `HybridAttnBackend` did not dispatch it inside live `29K` CUPTI traces (`sm120_fp8_prefill_calls=0`), so it stays opt-in until hybrid-backend routing is verified end-to-end.
  - `BLACKWELL_NVFP4_SPARSE_KV=0` (Quest, opt-in default OFF): `2.69x` faster at `233K`, but `128`-page top-k pruned needles under decoy-heavy NIAH.
  - `BLACKWELL_NVFP4_MOE_GLUE=0` (opt-in default OFF): `4.99 MB/layer` TMA L2 prefetch on `NemotronHMoE` evicted live KV/dense weights (`-9.4%` to `-20.0%`).
  - `cascade3-fp8-shardio` `batch_c16`: `ModelOptFp8` Swap-AB wins `+5.5%` to `+13.7%` at `c=1` (`-27.4%` TTFT) but trails Stock on `batch_c16` (`692.05 vs 861.64 tok/s`); set `BLACKWELL_NVFP4_FP8_SWAPAB=0` for high-concurrency `cascade3-fp8` deployments.

## References

- Zero Entropy (`ZE`, Algorithm 1, `beta=0.25`) and opt-in Monotone Zero Entropy (`MZE`) speculative tree verification follow `arXiv:2612.25280`.
