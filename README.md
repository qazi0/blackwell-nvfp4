# blackwell-nvfp4

**Custom SM120a Dense NVFP4 PTX Kernels (`W4A4` / `W4A8` / `W4A16`) & Production SGLang Serving Stack**

> **Exact Hardware & Model Scope (Read Before Deploying):**
> - **Measured Hardware:** Tested exclusively on **`1x` NVIDIA RTX PRO 6000 Blackwell Server Edition (`96 GB GDDR7`, `188 SMs`, `sm_120a`)**. `SPLIT_K` queries `cudaDevAttrMultiProcessorCount` dynamically for other `sm_120a` GPUs (such as `RTX 5090`), **but RTX 5090 has not been benchmarked here**. Not for datacenter Blackwell (`B200` / `GB200` / `sm_100`).
> - **Model Scope:** **Dense NVFP4 models only** (`Muse-Glimmer-1.5-30B-NVFP4`, `nvidia/Qwen3.8-27B-NVFP4`, `nvidia/Qwen3-32B-NVFP4`; `1 <= M <= 64`, `H <= 8192`, `N % 64 == 0`, `K % 256 == 0`). Does **not** accelerate MoE routed experts (such as `Qwen4-35B-A3B` / `infernix`).
> - **Serving Integration:** Runs directly inside **SGLang** via `./scripts/serve.sh` or `Dockerfile` so you keep full OpenAI `/v1/chat/completions` + `/v1/responses`, SSE streaming, tool calling, reasoning parser, RadixAttention prefix caching, CUDA graphs, and Prometheus `/metrics`.

![blackwell-nvfp4 Hero Benchmarks](assets/hero_benchmark.png)

## Summary Of Verified Results (`1x` RTX PRO 6000 Blackwell `sm_120a`)

- **Full-Stack (`Muse-Glimmer-1.5-30B-NVFP4` + `DFlash-2`, 6 Public Engines Tested):**
  - **Single-Stream & `233K` Full-Repo Context (`c=1`, Zero Batch Stagger):** `252.0 tok/s` at `3.8K` (`300 W` Max-Q), holding **`193.7 tok/s` at `233K` (`200.4 tok/s` at `600 W`)**: **`3.77x-3.89x`** faster pure decode than `vLLM 0.36` (`51.4-51.5 tok/s`), **`1.57x-1.75x`** over Meta `muse-inference` (`110.4-127.6`), and **`1.26x-1.35x`** decode (**`2.13x-2.14x`** E2E wall) over `llama.cpp`.
  - **16-Stream Concurrent Batch (`c=16 @ 4K`, `600 W`, Un-Gameable Full-Batch Wall):** Finishes `62.4K` prefill + `4,096` output tokens in **`6.48s` (`632.5 E2E tok/s`)**, vs `7.41s` Stock SGLang (`1.14x` E2E; `1.39x` sync pure decode `2,494` vs `1,796`), `7.64s` `vLLM` (`1.18x` E2E), `8.38s` `TensorRT-Edge-LLM` (`1.29x` E2E; `1.93x` sync pure decode), `16.25s` Meta `muse-inference` (**`2.51x` E2E**), and `24.42s` `llama.cpp` (**`3.77x` E2E**).
- **Drop-In `W4A4` Kernel Generality Across Two Additional Dense Flagships (Zero Model-Specific Tuning):**
  - **`nvidia/Qwen3.8-27B-NVFP4` + Native MTP (`64L`, `H=5120, I=17408`):** Layer-0 fused MLP hits **`1,399 GB/s` (`93.0%` peak, `107.5 us`, `1.38x-1.77x` CUTLASS, `1.15x-1.34x` CuTe-DSL, bit-exact `down_proj` `cos = 1.000000`)**. Live server achieves the lowest `c=1` hardware step latency across all 4 arms (`19.05 ms` @ 4K 600W, `146.6 tok/s` @ 4K 300W, `124.0-129.4 tok/s` @ 30K = **`1.88x-2.09x`** vs `vLLM`'s `61.9-65.9 tok/s`) and leads `c=4` at `600 W` (`3.33s` wall).
  - **`nvidia/Qwen3-32B-NVFP4` (`64L`, `H=5120, I=25600`):** Layer-0 fused FFN hits **`1,421 GB/s` (`94.5%` peak, `155.6 us`, `1.55x-1.86x` CUTLASS, `1.17x-1.25x` CuTe-DSL, bit-exact `down_proj`)** and leads live `c=1 @ 4K` (**`65.9 tok/s`**, `+8.9%` vs `vLLM`, `+7.3%` vs SGLang CUTLASS), `c=1 @ 30K` (`56.7`), and `c=4` (`200.5`).
- **Zero Quality Regression Across All Three Models:** `100%` first-token greedy match against unmodified Stock SGLang (`flashinfer_cutlass` + Marlin) across 52-layer `Muse-Glimmer-1.5` (median KL **`2.3e-5`**, `8/8` live quality gates, `229,947`-tok 3-needle NIAH `3/3`), 64-layer `Qwen3.8-27B` MTP (median KL **`1.0e-5`**), and 64-layer `Qwen3-32B` (median KL **`6.0e-6`**). All 48 raw JSON receipts live in `benchmarks/results/` and are verified by `scripts/verify_tables.py`.

---

## The Three Custom SM120a PTX Kernels (`csrc/`)

| Kernel Header | Precision & PTX Core | Scope & Shape Constraints | Verified Layer-0 Performance (`300 W`, Real Weights, Clean 256 MiB RO-L2 Flush) |
| --- | --- | --- | --- |
| [`csrc/sm120_nvfp4_swapab.cuh`](csrc/sm120_nvfp4_swapab.cuh) | **Swap-AB + Split-K `W4A4` NVFP4** (`mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64`) + fused RMSNorm/FP4Quant/SwiGLU/Residual | **Dense NVFP4** (`1 <= M <= 64`, `H <= 8192`, `N % 64 == 0`, `K % 256 == 0`; SM-count-aware `SPLIT_K`) | **Muse-Glimmer-1.5 (`224.3 MB`):** `157.7-159.7 us` (`1,404-1,422 GB/s = 93.3-94.5%` peak; `gate_up` `1,460.6 GB/s = 97.1%`), **`1.58x-1.85x`** CUTLASS, **`1.26x-1.43x`** CuTe-DSL. **Qwen3.8-27B (`150.4 MB`):** `107.5-108.5 us` (`1,386-1,399 GB/s = 92.1-93.0%`), **`1.38x-1.77x`** CUTLASS, **`1.15x-1.34x`** CuTe-DSL. **Qwen3-32B (`221.2 MB`):** `155.6-159.7 us` (`1,385-1,421 GB/s`), **`1.55x-1.86x`** CUTLASS, **`1.17x-1.25x`** CuTe-DSL. Bit-exact `down_proj` (`cos = 1.000000, max = 0.0`) on all 3. |
| [`csrc/sm120_w4a8_gemm.cuh`](csrc/sm120_w4a8_gemm.cuh) | **Dynamic `1x128` `W4A8`** (`FP8 E4M3` act x prescaled `e2m1 * (0.125 * ue4m3) -> e4m3`, `mma.sync.kind::f8f6f4.m16n8k32`) | **Dense `W4A16_NVFP4`** (`M >= 48`, `N % 64 == 0`, `K % 128 == 0`) | Lifts `300 W` Tensor Core ceiling `245.8 -> 537.7 TFLOPS` (`2.19x`). Beats Marlin **`1.39x`** on `o_proj`, **`1.46x-1.69x`** on `lm_head` (`KL = 2.3e-4..6.0e-4`), **`1.19x`** on `qkv_gate`, **`1.22x`** on `draft_fc`. |
| [`csrc/sm120_w4a16_swapab.cuh`](csrc/sm120_w4a16_swapab.cuh) | **Small-M Swap-AB + Split-K `W4A16_NVFP4`** via CUDA 13.4 native `cvt.rn.bf16x2.e2m1x2` + `m16n8k16.bf16` | **Dense `W4A16_NVFP4`** (`1 <= M <= 32`, `N % 64 == 0`, `K % 128 == 0`); fused `o_proj_postnorm_res` for `(6656, 4096)` | Mathematically exact BF16 dequant (`cos = 0.999996`, zero extra VRAM). **`1.90x-2.46x`** on fused `o_proj + post_attn_norm + residual` (`18.4-22.5 us/L`); **`1,484 GB/s` (`98.6%` peak)** on `lm_head @ M=1`. |

`sglang_overlays/` also adds fused `qkv_gate_proj` (`-156` GEMM launches/step), `DFlash-2` fused KV materialization for `ModelOptNvFp4A16LinearMethod`, `Qwen2MLP` + `Qwen2MoeMLP` hooks for dense Qwen2/3/3.5/3.8 models, and three SM120 NVFP4 XQA fixes enabling optional `3.56x`-capacity Hybrid NVFP4 Global + BF16 SWA KV (`1.05M` tokens in `4.16 GB`).

---

## Benchmarks On `1x` NVIDIA RTX PRO 6000 Blackwell (`sm_120a`)

All runs used GPU 1 (`97,887 MiB` GDDR7, measured read-only streaming peak `1,504.8 GB/s` at `300 W` / `1,506.1 GB/s` at `600 W`, driver `620.70.06`, CUDA `13.4.1`), identical 6-prompt coding tasks, `temperature = 0.0`, `max_tokens = 256` (`ctl0_bench.json` used `512`), `enforced.power.limit` verified per run (`pl_ok = True`), server-reported `usage` token counts, and `cached = 0` (except `llama.cpp`, disclosed below).

> **Metric Discipline (Why Multi-Stream Uses Full-Batch Wall Time):**
> On `c=1`, there is zero cross-request overlap, so `decode tok/s` is exact pure decode speed. On `c=4..16`, `SGLang` and `TensorRT-Edge-LLM` prefill synchronously (`SYNC`), whereas `vLLM`, Meta `muse-inference`, and `llama.cpp` interleave FCFS chunked prefill (`STAG`), stretching `max(gen_s)` and deflating `agg_decode_tps`. Therefore, **all cross-engine `c > 1` speedups use strictly un-gameable full-batch `wall_s` and `E2E tok/s` (`c * 256 / wall_s`)**, while `SYNC` pure decode comparisons are scoped to `SGLang` and `TensorRT-Edge-LLM` only.

### 1. `Muse-Glimmer-1.5-30B-NVFP4` + `DFlash-2`: Single-Stream Across Context (`c=1`, Zero Stagger)

| Power & Context (`n`) | `blackwell-nvfp4` | Stock SGLang (`ctl_post` / `ctl0`) | Meta `muse-inference 0.1.0rc7` | `vLLM 0.36.0rc1` | `NVIDIA TRT-Edge 0.12.2` | `llama.cpp b13449` | Pure Decode Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `300 W`, `3.8K` (`n=6`) | **`252.0`** (`Ring`, `0.39s`) / `243.9` (`K16`) | `221.2` (`0.42s`) | `207.8` (`0.51s`) | `216.1` (`0.39s`) | `189.5` (`0.49s`) | `184.2` (`1.26s`*) | **`1.14x`** SGLang, **`1.17x`** `vLLM`, **`1.21x`** Meta, **`1.33x`** TRT-Edge |
| `300 W`, `29.2K` (`n=2`) | **`242.9`** (`Ring`, `3.58s`) / `218.5` (**`3.37s`**) | `202.4` (`3.86s`) | `194.4` (`4.09s`) | `141.3` (`3.45s`) | HTTP 413 (`>8K`)** | `153.9` (`9.35s`*) | **`1.20x`** SGLang, **`1.25x`** Meta, **`1.58x`** `llama.cpp`, **`1.72x`** `vLLM` |
| `300 W`, `233K` (`n=1`) | **`193.7`** (`Ring`, **`46.85s`**) / `190.0` | `136.3` (`49.25s`, `ctl0`) | `110.4` (`55.71s`) | `51.4` (`51.58s`) | HTTP 413 (`>8K`)** | `143.0` (`100.72s`*) | **`1.35x`** `llama.cpp` (`2.13x` wall), **`1.75x`** Meta, **`3.77x`** `vLLM` |
| `600 W`, `3.8K` (`n=6`) | **`246.1`** (`16.59ms`, **`0.30s`**) | `247.1` (`18.56ms`, `0.33s`)*** | `233.4` (`0.37s`) | `218.3` (`0.29s`) | `147.2` (`0.38s`) | `207.2` (`1.02s`*) | **`1.05x`** Meta, **`1.13x`** `vLLM`, **`1.67x`** TRT-Edge |
| `600 W`, `29.2K` (`n=2`) | **`228.1`** (`K8`, `16.70ms`) / `221.9` (`2.65s`) | `210.2` (`18.95ms`, `2.88s`) | `220.2` (`2.82s`) | `142.0` (`2.51s`) | HTTP 413 (`>8K`)** | `169.9` (`6.88s`*) | **`1.04x`** Meta, **`1.09x`** SGLang, **`1.34x`** `llama.cpp`, **`1.61x`** `vLLM` |
| `600 W`, `233K` (`n=1`) | **`200.4`** (`K16`, **`33.70s`**) | - | `127.6` (`40.24s`) | `51.5` (`37.32s`) | HTTP 413 (`>8K`)** | `159.5` (`73.36s`*) | **`1.26x`** `llama.cpp` (`2.14x` wall), **`1.57x`** Meta, **`3.89x`** `vLLM` |

### 2. `Muse-Glimmer-1.5` Concurrent Batch End-To-End (`wall_s` & `E2E tok/s`, `max_tokens = 256`, `n = 1`)

| Power & Batch Cell | `blackwell-nvfp4` (`K=8`) | Stock SGLang (`ctl_post` / `ctl0_600w`) | `vLLM 0.36.0rc1` | `NVIDIA TRT-Edge 0.12.2` | Meta `muse-inference` | `llama.cpp b13449` | True E2E Wall Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `300 W`, `c=4 @ 3.8K` | **`3.05s`** (`335.2 e2e`) | `3.33s` (`307.2`) | `3.20s` (`319.6`) | `4.73s` (`216.5`) | `4.80s` (`213.5`) | `9.39s` (`109.0`*) | **`1.05x`** `vLLM`, **`1.55x`** TRT-Edge, **`1.57x`** Meta, **`3.08x`** `llama.cpp` |
| `300 W`, `c=8 @ 3.8K` | **`4.83s`** (`423.6 e2e`) | `5.47s` (`374.4`) | `5.94s` (`345.0`) | `7.16s` (`286.1`) | `9.36s` (`218.7`) | `12.22s` (`167.5`*) | **`1.13x`** SGLang, **`1.23x`** `vLLM`, **`1.48x`** TRT-Edge, **`1.94x`** Meta |
| `300 W`, `c=16 @ 3.8K` | **`8.52s`** (`480.5 e2e`) | `9.84s` (`416.2`) | `10.66s` (`384.4`) | `10.66s` (`384.1`) | `19.17s` (`213.7`) | `23.22s` (`176.4`*) | **`1.15x`** SGLang, **`1.25x`** `vLLM`/TRT-Edge, **`2.25x`** Meta, **`2.73x`** `llama.cpp` |
| `300 W`, `c=16 @ 29.2K` | **`56.69s`** (`72.2 e2e`) | - | `62.34s` (`65.7`) | HTTP 413 (`>8K`)** | `74.96s` (`54.6`) | `90.84s` (`45.1`*) | **`1.10x`** `vLLM`, **`1.32x`** Meta, **`1.60x`** `llama.cpp` |
| `600 W`, `c=4 @ 3.8K` | **`2.59s`** (`396.1 e2e`) | `3.02s` (`338.7`) | `2.67s` (`383.8`) | `4.34s` (`235.7`) | `4.24s` (`241.4`) | `7.77s` (`131.8`*) | **`1.03x`** `vLLM`, **`1.17x`** SGLang, **`1.64x`** Meta, **`1.68x`** TRT-Edge |
| `600 W`, `c=8 @ 3.8K` | **`3.89s`** (`526.1 e2e`) | `4.18s` (`490.4`) | `4.46s` (`459.2`) | `4.91s` (`417.4`) | `7.90s` (`259.2`) | `10.84s` (`189.0`*) | **`1.07x`** SGLang, **`1.15x`** `vLLM`, **`1.26x`** TRT-Edge, **`2.03x`** Meta |
| `600 W`, `c=16 @ 3.8K` | **`6.48s`** (`632.5 e2e`) | `7.41s` (`553.1`) | `7.64s` (`536.2`) | `8.38s` (`488.8`) | `16.25s` (`252.1`) | `24.42s` (`167.7`*) | **`1.14x`** SGLang, **`1.18x`** `vLLM`, **`1.29x`** TRT-Edge, **`2.51x`** Meta, **`3.77x`** `llama.cpp` |
| `600 W`, `c=16 @ 29.2K` | **`42.23s`** (`97.0 e2e`) | - | `46.65s` (`87.8`) | HTTP 413 (`>8K`)** | `57.31s` (`71.5`) | - | **`1.10x`** `vLLM`, **`1.36x`** Meta |

**Sync-Prefill Pure Decode (`c=16 @ 3.8K`, `SYNC` Engines Only):** `blackwell-nvfp4` hits **`1,916.3 tok/s`** (`300 W`, `2,141.7` peak) / **`2,494.4 tok/s`** (`600 W`, `K16`) vs `1,529.1` / `1,795.7` Stock SGLang (**`1.25x` / `1.39x`**) and `1,232.1` / `1,293.9` `TensorRT-Edge-LLM` (**`1.56x` / `1.93x`**).

*\*`llama.cpp` retained `145` cached system tokens on all runs and `3,839`/`29,183` slot tokens on `c=8/16`, flattering its TTFT.*  
*\*\*`TensorRT-Edge-LLM 0.12.2` OOMs on `96 GB` at `(b=16, i=32768)` due to uniform 52-layer FP16 KV; ran at `max_input_len=8192`. Main `TensorRT-LLM` does not yet implement `muse_glimmer`.*  
*\*\*\*At `600 W` `c=1 @ 3.8K`, `ctl0_600w` had a higher $\tau=4.62$ draw vs `4.10`; our stack is `1.12x` faster in hardware step latency (`16.59 ms` vs `18.56 ms`), `-8.7%` faster TTFT (`0.304s` vs `0.333s`), and ahead on drop-slowest (`251.6` vs `250.0`).*

### 3. Dense Model Generality: `nvidia/Qwen3.8-27B-NVFP4` + Native MTP (`64` Layers, Zero Tuning)

Same `csrc/sm120_nvfp4_swapab.cuh` dropped into `Qwen2MoeMLP` (`7` lines in `qwen2_moe.py`), serving native 1-layer MTP (`num_steps=3`, `draft_tokens=4`). All 48 FP8 linear-attention layers, 16 FP8 full-attention layers, and the `2.54 GB` BF16 `lm_head` remain unmodified.

**Layer-0 Real-Weight Microbenchmark (`H=5120, I=17408`, `150.41 MB`, `300 W`, `qwen38_27b_layer0_microbench.json`):**
- Fused MLP (`M = 1 / 4 / 8 / 16 / 32 / 64`): **`107.5 / 107.5 / 107.5 / 108.5 / 109.5 / 115.7 us`** (**`1,399 GB/s = 93.0%` peak at `M=1..8`**, `1,386 GB/s` at `M=16`), **`1.38x-1.77x`** vs FlashInfer `CUTLASS`, **`1.15x-1.34x`** vs FlashInfer `CuTe-DSL`, bit-exact `down_proj` (`cos = 1.000000, max = 0.00000`).

**Live End-To-End Server Comparison (`nvidia/Qwen3.8-27B-NVFP4` + MTP, `max_tokens = 256`, `cached = 0`):**

| Power & Cell (`n`) | `blackwell-nvfp4` (Ours) | Stock SGLang (`cutedsl`) | Stock SGLang (`cutlass`) | `vLLM 0.36.0rc1` |
| --- | ---: | ---: | ---: | ---: |
| `300 W`, `c=1 @ 3.9K` (`n=6`) | **`146.6 tok/s`** (**`19.23ms`**) | `138.0` (`19.46ms`) | `127.4` (`20.13ms`) | `118.8` (`21.91ms`) |
| `300 W`, `c=1 @ 30.6K` (`n=2`) | `129.4 tok/s` (**`20.68ms`**) | **`133.7`** (`20.94ms`)* | `122.7` (`21.65ms`) | `61.9` (`39.29ms`) |
| `600 W`, `c=1 @ 3.9K` (`n=6`) | `136.6 tok/s` (**`19.05ms`**) | **`140.5`** (`19.31ms`)* | `137.7` (`19.81ms`) | `125.5` (`21.61ms`) |
| `600 W`, `c=1 @ 30.6K` (`n=2`) | **`124.0 tok/s`** (**`20.47ms`**) | `123.0` (`20.77ms`) | `114.0` (`21.27ms`) | `65.9` (`39.07ms`) |
| `600 W`, `c=4 @ 3.9K` (`n=1`) | **`3.33s` wall** (`307.1 e2e`, `456.2 dec`) | `3.69s` (`277.7 e2e`) | `4.46s` (`229.8 e2e`) | `3.65s` (`280.2 e2e`) |
| `600 W`, `c=8 / 16 @ 3.9K` (`n=1`) | `4.86s / 7.74s` (**`560.9 / 629.8 dec`**) | **`4.82s / 7.64s`** (`541.0 / 622.8`) | `5.15s / 7.99s` (`513.8 / 608.1`) | **`4.61s`** / `7.70s` (`542.3 / 609.0`) |

*\*On `c=1` MTP, `blackwell-nvfp4` achieved the **lowest hardware step latency across every cell** (`19.05 / 20.47 ms` @ 600 W, `19.23 / 20.68 ms` @ 300 W; `1.88x-2.09x` faster decode than `vLLM` at `30K`), with small raw `tok/s` fluctuations from speculative $\tau$ draws. Over Stock SGLang `cutedsl` (which already enables fused `silu_and_mul_fp4_quant`), MLP-only replacement saves `~0.26 ms/step` (`+1.3-1.5%`); at `c=8..16` full-batch wall time, `vLLM`'s faster prefill puts all three top arms in tight parity (`7.64-7.74s` at `c=16`).*

### 4. Dense Model Generality: `nvidia/Qwen3-32B-NVFP4` (`64` Layers, Vanilla Autoregressive, Zero Tuning)

Hardware GDDR7 bandwidth roofline at `c=1` is `78.7 tok/s` (`19.11 GB/step / 1,506 GB/s`).

**Layer-0 Real-Weight Microbenchmark (`H=5120, I=25600`, `221.2 MB`, `300 W`, `t4a_v4_dual_model_microbench.json`):**
- Fused FFN (`M = 1 / 4 / 8 / 16 / 32 / 64`): **`155.6 / 157.7 / 157.7 / 159.7 / 163.8 / 174.1 us`** (**`1,421 GB/s = 94.5%` peak at `M=1`**, `1,385 GB/s` at `M=16`), **`1.55x-1.86x`** vs FlashInfer `CUTLASS`, **`1.17x-1.25x`** vs FlashInfer `CuTe-DSL`, bit-exact `down_proj` (`cos = 1.000000, max = 0.00000`).

**Live End-To-End Server Comparison (`nvidia/Qwen3-32B-NVFP4`, `max_tokens = 256`, `cached = 0`):**

| Power & Cell (`n`) | `blackwell-nvfp4` (Ours) | Stock SGLang (`cutedsl`) | Stock SGLang (`cutlass`) | `vLLM 0.36.0rc1` |
| --- | ---: | ---: | ---: | ---: |
| `300 W`, `c=1 @ 3.8K` (`n=6`) | **`63.4 tok/s`** (`4.40s`) | `62.4` (`4.47s`) | `59.2` (`4.67s`) | `59.7` (`4.65s`) |
| `300 W`, `c=1 @ 29.2K` (`n=2`) | **`54.4 tok/s`** (`6.58s` TTFT) | `53.7` (`6.56s`) | `51.3` (`6.61s`) | `52.2` (`6.20s`) |
| `300 W`, `c=4 @ 3.8K` (`n=1`) | **`170.3 e2e`** (`wall 6.01s`) | `168.4` (`6.08s`) | `160.3` (`6.39s`) | `169.7` (`6.04s`) |
| `600 W`, `c=1 @ 3.8K` (`n=6`) | **`65.9 tok/s`** (`4.16s`) | `64.8` (`4.22s`) | `61.4` (`4.42s`) | `60.5` (`4.48s`) |
| `600 W`, `c=1 @ 29.2K` (`n=2`) | **`56.7 tok/s`** (`4.66s` TTFT) | `55.9` (`4.67s`) | `53.4` (`4.78s`) | `53.3` (`4.47s`) |
| `600 W`, `c=4 @ 3.8K` (`n=1`) | **`189.8 e2e`** (`wall 5.40s`) | `187.2` (`5.47s`) | `176.9` (`5.79s`) | `184.3` (`5.55s`) |
| `600 W`, `c=16 / 64 @ 3.8K` (`n=1`) | `406.5 / 571.3 e2e` (`10.08 / 28.68s`) | `401.9 / 572.9` | `394.0 / 559.5` | **`425.6 / 618.4 e2e`** (`9.62 / 26.49s`) |

*Honest Caveat:* On vanilla non-speculative `Qwen3-32B`, `blackwell-nvfp4` beats Stock SGLang `cutlass` at every batch size and leads all tested arms at `c=1..4`; `vLLM` leads at `c=8..64` (SGLang attention backend). Mainline `TensorRT-LLM` was not benchmarked on `Qwen3.8-27B` or `Qwen3-32B`.

---

## Quality & Full-Model Logit Parity Verification

Measured directly against unmodified Stock SGLang (`flashinfer_cutlass` + Marlin) via `benchmarks/verify_e2e_logit_parity.py` (`temperature = 0.0`, `--random-seed 42`, `top_logprobs = 20`, `max_tokens = 64`):

| Model & Regime | Prompts | First-Token Exact Match | Prefix Top-1 Agreement | Median KL Divergence | Live Functional Quality Gates |
| --- | ---: | ---: | ---: | ---: | --- |
| `Muse-Glimmer-1.5` (52L), `c=1` (`T4A + T4C`) | `12` | **`12/12` (`100%`)** | **`98.05%`** (`513` pos) | **`2.5e-5`** (`0.000025`) | `8/8` PASS (`229,947`-tok 3-needle NIAH `3/3`, `/v1/responses` `read_file` tool calling, live Python execution) |
| `Muse-Glimmer-1.5` (52L), `c=8` (`T4B W4A8 + lm_head`) | `8` | **`8/8` (`100%`)** | **`97.79%`** (`317` pos) | **`2.3e-5`** (`0.000023`) | Zero leaked `<atem:function_calls>` |
| `Qwen3.8-27B-NVFP4` (64L MTP), `c=1` (`T4A W4A4`) | `12` | **`12/12` (`100%`)** | **`97.26%`** (`401` pos) | **`1.0e-5`** (`0.000010`) | Bit-exact `down_proj` (`cos = 1.000000, max = 0.0`) |
| `Qwen3.8-27B-NVFP4` (64L MTP), `c=8` (`T4A W4A4`) | `8` | **`8/8` (`100%`)** | **`97.47%`** (`277` pos) | **`1.4e-5`** (`0.000014`) | Verified `qwen38_mtp_sglang_cutlass` vs `blackwell_nvfp4` |
| `Qwen3-32B-NVFP4` (64L), `c=1` (`T4A W4A4`) | `12` | **`12/12` (`100%`)** | **`97.13%`** (`418` pos) | **`2.6e-5`** (`0.000026`) | Bit-exact `down_proj` (`cos = 1.000000, max = 0.0`) |
| `Qwen3-32B-NVFP4` (64L), `c=8` (`T4A W4A4`) | `8` | **`8/8` (`100%`)** | **`96.76%`** (`216` pos) | **`6.0e-6`** (`0.000006`) | Verified `qwen3_sglang_cutlass` vs `blackwell_nvfp4` |

---

## Quickstart (Production Serving Inside SGLang)

### Requirements
- **GPU:** Tested on `1x` **NVIDIA RTX PRO 6000 Blackwell (`96 GB GDDR7`, `sm_120a`, `188 SMs`)**. Single-GPU (`TP=1`). Not for `sm_100` (`B200`/`GB200`). `SPLIT_K` adapts dynamically to SM count for other `sm_120a` GPUs, but `RTX 5090` has not yet been tested directly.
- **Software:** NVIDIA Driver supporting CUDA `13.x` + Docker with NVIDIA Container Toolkit.

### Option 1: One-Command Launch

```bash
git clone https://github.com/qazi0/blackwell-nvfp4.git
cd blackwell-nvfp4

# 1. Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2 (interactive c=1..2 peak speed, K=16)
./scripts/serve.sh start \
  --preset muse-speed \
  --model /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --draft-model /path/to/Muse-Glimmer-1.5-30B-NVFP4-Assistant \
  --gpu 0 --port 8000

# 2. Muse-Glimmer-1.5 multi-agent / team throughput mode (c=4..16, K=8)
./scripts/serve.sh start --preset muse-throughput --model ... --draft-model ... --gpu 0 --port 8000

# 3. Any dense ModelOpt NVFP4 model (e.g. nvidia/Qwen3.8-27B-NVFP4 or nvidia/Qwen3-32B-NVFP4)
./scripts/serve.sh start --preset dense --model nvidia/Qwen3.8-27B-NVFP4 --gpu 0 --port 8000

# Stop server
./scripts/serve.sh stop
```

First startup JIT-compiles the three `.cuh` kernels and caches them in `~/.cache/blackwell-nvfp4` (~35-60s on subsequent boots).

### Option 2: Self-Contained Docker Image

```bash
docker build -t blackwell-nvfp4:latest .
```

### Verify All Published Numbers & Regenerate Hero Chart

```bash
# Recompute every table in this README directly from the 48 committed raw JSONs
python3 scripts/verify_tables.py

# Regenerate assets/hero_benchmark.png from raw JSONs
python3 scripts/render_hero_chart.py
```

---

## Repository Layout

- `csrc/` : Hand-written SM120a PTX headers (`sm120_nvfp4_swapab.cuh`, `sm120_w4a8_gemm.cuh`, `sm120_w4a16_swapab.cuh`).
- `sglang_overlays/python/` : Drop-in SGLang model (`muse_glimmer.py`, `qwen2.py`, `qwen2_moe.py`), quantization, DFlash-2, and SM120 XQA modules.
- `sglang_overlays/patches/sglang_sm120_nvfp4.patch` : Unified diff against pinned upstream SGLang.
- `scripts/` : `serve.sh`, `install_overlays.sh`, `verify_tables.py`, `render_hero_chart.py`, and `microbench/`.
- `benchmarks/` : Universal shootout harness, functional quality gate, end-to-end logit parity harness, and all 48 raw JSON receipts in `benchmarks/results/`.
- `docs/` : Full optimization architecture (`docs/ARCHITECTURE.md`) and six-engine shootout report (`docs/SHOOTOUT.md`).

## License

Apache License 2.0. See [LICENSE](LICENSE).
