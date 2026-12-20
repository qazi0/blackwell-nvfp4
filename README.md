# blackwell-nvfp4

**Custom SM120a (`RTX PRO 6000` / `RTX 5090`) NVFP4 PTX Kernels (`W4A4` / `W4A8` / `W4A16`) & Production SGLang Serving Stack**

> **Architecture Scope:** Targets workstation and consumer Blackwell (**`sm_120a` / GB202**: RTX PRO 6000 Blackwell 96 GB, RTX 5090 32 GB, RTX PRO 5000/4500), which lack datacenter `sm_100` (`B200`/`GB200`) `tcgen05` / TMEM hardware and cap shared memory at `99 KiB/SM`.

![blackwell-nvfp4 Hero Benchmarks](assets/hero_benchmark.png)

`blackwell-nvfp4` packages three hand-tuned SM120a CUDA/PTX kernels and drop-in SGLang overlays for OpenAI-compatible serving (`/v1/chat/completions` and `/v1/responses`, tool calling, reasoning parser, CUDA graphs, continuous batching, `240K+` context) via a single `./scripts/serve.sh` or `Dockerfile` build.

- **Single-Stream & Long-Context (`Muse-Glimmer-1.5-30B-NVFP4` + `DFlash-2`, `1x` RTX PRO 6000):** `252.0 tok/s` at `c=1 @ 3.8K` (`300 W` Max-Q), holding **`193.7 tok/s` at `233K` context (`200.4 tok/s` at `600 W`)**: **`3.77x-3.89x`** faster pure decode than `vLLM 0.36` (`51.4-51.5 tok/s`), **`1.57x-1.75x`** faster than Meta `muse-inference` (`110.4-127.6 tok/s`), and **`1.26x-1.35x`** faster decode (`2.13x-2.14x` faster total wall time) than `llama.cpp`.
- **16-Stream Concurrent Serving (Un-Gameable Full-Batch Wall Time, `c=16 @ 4K`, `600 W`):** Finishes `62.4K` input prefill + `4,096` output tokens in **`6.48s` (`632.5 E2E tok/s`)**, vs `7.41s` Stock SGLang (`1.14x` E2E; `1.39x` sync pure decode `2,494` vs `1,796`), `7.64s` `vLLM` (`1.18x` E2E), `8.38s` `TensorRT-Edge-LLM` (`1.29x` E2E; `1.93x` sync pure decode), `16.25s` Meta `muse-inference` (**`2.51x` E2E**), and `24.42s` `llama.cpp` (**`3.77x` E2E**).
- **Multi-Model Generality (`nvidia/Qwen3-32B-NVFP4`, Zero Model-Specific Tuning):** The same runtime-shape-generic `W4A4` Swap-AB kernel drops directly into 64-layer `Qwen3-32B-NVFP4`, hitting **`1,421 GB/s` (`94.5%` peak) at `M=1` and `1,385 GB/s` at `M=16`** (`1.55x-1.86x` over FlashInfer `CUTLASS`, `1.17x-1.25x` over FlashInfer `CuTe-DSL`, bit-exact `down_proj` `cos = 1.000000`) and leading live `c=1 @ 4K` (**`65.9 tok/s`**, `+8.9%` vs `vLLM`, `+7.3%` vs SGLang `CUTLASS`), `c=1 @ 30K` (`56.7`), and `c=4` (`200.5`).
- **Zero Quality Regression Proven End-To-End:** `100%` first-token greedy match and `6.0e-6` to `2.6e-5` median KL divergence against Stock SGLang across both 52-layer `Muse-Glimmer-1.5` and 64-layer `Qwen3-32B`, plus `8/8` live functional gates (`229,947`-token 3-needle NIAH `3/3`, `/v1/responses` `read_file` tool calling, live Python execution). All 38 raw JSON receipts live in `benchmarks/results/` and are verified by `scripts/verify_tables.py` and `scripts/render_hero_chart.py`.

---

## Why Workstation And Consumer Blackwell (`sm_120a`) Needs Dedicated Kernels

Existing NVFP4 serving backends focus on datacenter `sm_100` (`B200`/`GB200` `tcgen05` + `228 KiB` SMEM) and leave bandwidth and compute on the table on `sm_120a` (`99 KiB` SMEM, warp-synchronous `mma.sync.aligned`):

1. **Small-M `W4A4` Tile Waste & Unfused Launches:** Standard `flashinfer_cutlass` uses `M_tile = 64/128`, wasting `75-87.5%` of M rows during `M = 1..16` decode and speculative verification while paying separate global-memory round trips for RMSNorm, FP4 quantization, SwiGLU, and residual add.
2. **The `300 W` Max-Q BF16 Tensor Core Ceiling (`W4A16_NVFP4` Layers):** On `W4A16_NVFP4` layers (`qkv/o_proj`, `lm_head`, `DFlash-2` draft), Marlin runs BF16 Tensor Cores (`245.8 TFLOPS` measured at `300 W`), hitting compute saturation at `M >= 48..128`.
3. **Small-M `W4A16` Launch Overhead:** At `M = 1..32`, Marlin executes three separate kernels (`o_proj`, `post_attn_norm`, `residual`) and leaves GDDR7 bandwidth unused on narrow `N` shapes.

### The Three Custom SM120a PTX Kernels (`csrc/`)

| Kernel Header | Precision & PTX Core | Shape Generality | Measured Performance (`300 W`, Real Weights, Clean 256 MiB RO-L2 Flush) |
| --- | --- | --- | --- |
| [`csrc/sm120_nvfp4_swapab.cuh`](csrc/sm120_nvfp4_swapab.cuh) | **Swap-AB + Split-K `W4A4` NVFP4** (`mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64`) + fused RMSNorm/FP4Quant/SwiGLU/Residual | **Generic** (`1 <= M <= 64`, `H <= 8192`, `N % 64 == 0`, `K % 256 == 0`; pre-norm & post-norm) | **Muse-Glimmer-1.5 Layer 0 (`224.3 MB`):** `157.7-159.7 us` full 4-op FFN (`1,404-1,422 GB/s = 93.3-94.5%` peak; `gate_up` alone `1,460.6 GB/s = 97.1%` peak), **`1.58x-1.85x`** vs CUTLASS, **`1.26x-1.43x`** vs CuTe-DSL. **Qwen3-32B Layer 0 (`221.2 MB`, zero tuning):** `155.6-159.7 us` (`1,385-1,421 GB/s`), **`1.55x-1.86x`** vs CUTLASS, **`1.17x-1.25x`** vs CuTe-DSL. Bit-exact `down_proj` (`cos = 1.000000, max = 0.0`). |
| [`csrc/sm120_w4a8_gemm.cuh`](csrc/sm120_w4a8_gemm.cuh) | **Dynamic `1x128` `W4A8`** (`FP8 E4M3` act x prescaled `e2m1 * (0.125 * ue4m3) -> e4m3`, `mma.sync.kind::f8f6f4.m16n8k32`) | **Generic** (`M >= 48`, `N % 64 == 0`, `K % 128 == 0`) | Lifts `300 W` Tensor Core ceiling `245.8 -> 537.7 TFLOPS` (`2.19x`). Beats Marlin **`1.39x`** on `o_proj`, **`1.46x-1.69x`** on `lm_head` (`KL = 2.3e-4..6.0e-4`), **`1.19x`** on `qkv_gate`, **`1.22x`** on `draft_fc`. |
| [`csrc/sm120_w4a16_swapab.cuh`](csrc/sm120_w4a16_swapab.cuh) | **Small-M Swap-AB + Split-K `W4A16_NVFP4`** via CUDA 13.4 native `cvt.rn.bf16x2.e2m1x2` + `m16n8k16.bf16` | **Generic** `w4a16_gemm` (`1 <= M <= 32`, `N % 64 == 0`, `K % 128 == 0`); fused `o_proj_postnorm_res` for `(6656, 4096)` | Mathematically exact BF16 dequant (`cos = 0.999996`, zero extra VRAM). **`1.90x-2.46x`** on fused `o_proj + post_attn_norm + residual` (`18.4-22.5 us/L`); **`1,484 GB/s` (`98.6%` peak)** on `lm_head @ M=1`. |

`sglang_overlays/` also adds fused `qkv_gate_proj` (cutting `156` GEMM launches/step), `DFlash-2` fused KV materialization for `ModelOptNvFp4A16LinearMethod`, and three SM120 NVFP4 XQA fixes enabling an optional `3.56x`-capacity Hybrid NVFP4 Global + BF16 SWA KV mode (`1.05M` tokens in `4.16 GB`).

---

## Benchmarks On `1x` NVIDIA RTX PRO 6000 Blackwell (`sm_120a`)

All runs used the exact same GPU (`97,887 MiB` GDDR7, measured read-only streaming peak `1,504.8 GB/s` at `300 W` / `1,506.1 GB/s` at `600 W`, driver `620.70.06`, CUDA `13.4.1`), identical 6-prompt coding tasks, `temperature = 0.0`, `max_tokens = 256` (`ctl0_bench.json` used `512`), `enforced.power.limit` verified per run (`pl_ok = True`), server-reported `usage` token counts, and `cached = 0` (except `llama.cpp`, disclosed below).

> **Important Metric Discipline (Why Multi-Stream Uses End-To-End Batch Wall Time):**
> On single-stream (`c=1`), there is zero cross-request overlap, so `decode tok/s` is exact pure decode speed.
> On concurrent batches (`c=4..16`), `SGLang` and `TensorRT-Edge-LLM` prefill all requests synchronously before decoding (`SYNC`), whereas `vLLM`, Meta `muse-inference`, and `llama.cpp` interleave chunked/FCFS prefill with early decoding (`STAG`). Dividing `total_output_tokens` by `max(stream_gen_s)` severely penalizes staggered engines because stream 0's `gen_s` includes other requests' prefill time. Therefore, **all cross-engine `c > 1` speedups below use strictly un-gameable full-batch `wall_s` and `E2E tok/s` (`total_output_tokens / batch_wall_s`)**, while `SYNC` pure decode comparisons are clearly scoped to `SGLang` and `TensorRT-Edge-LLM` only.

### 1. `Muse-Glimmer-1.5` Single-Stream Decode Across Context (`c=1`, Zero Stagger)

| Power & Context (`n`) | `blackwell-nvfp4` | Stock SGLang (`ctl_post` / `ctl0`) | Meta `muse-inference 0.1.0rc7` | `vLLM 0.36.0rc1` | `NVIDIA TRT-Edge 0.12.2` | `llama.cpp b13449` | Pure Decode Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `300 W`, `3.8K` (`n=6`) | **`252.0`** (`Ring`, `0.39s`) / `243.9` (`K16`) | `221.2` (`0.42s`) | `207.8` (`0.51s`) | `216.1` (`0.39s`) | `189.5` (`0.49s`) | `184.2` (`1.26s`*) | **`1.14x`** SGLang, **`1.17x`** `vLLM`, **`1.21x`** Meta, **`1.33x`** TRT-Edge |
| `300 W`, `29.2K` (`n=2`) | **`242.9`** (`Ring`, `3.58s`) / `218.5` (**`3.37s`**) | `202.4` (`3.86s`) | `194.4` (`4.09s`) | `141.3` (`3.45s`) | HTTP 413 (`>8K`)** | `153.9` (`9.35s`*) | **`1.20x`** SGLang, **`1.25x`** Meta, **`1.58x`** `llama.cpp`, **`1.72x`** `vLLM` |
| `300 W`, `233K` (`n=1`) | **`193.7`** (`Ring`, **`46.85s`**) / `190.0` | `136.3` (`49.25s`, `ctl0`) | `110.4` (`55.71s`) | `51.4` (`51.58s`) | HTTP 413 (`>8K`)** | `143.0` (`100.72s`*) | **`1.35x`** `llama.cpp` (`2.13x` wall), **`1.75x`** Meta, **`3.77x`** `vLLM` |
| `600 W`, `3.8K` (`n=6`) | **`246.1`** (`16.59ms`, **`0.30s`**) | `247.1` (`18.56ms`, `0.33s`)*** | `233.4` (`0.37s`) | `218.3` (`0.29s`) | `147.2` (`0.38s`) | `207.2` (`1.02s`*) | **`1.05x`** Meta, **`1.13x`** `vLLM`, **`1.67x`** TRT-Edge |
| `600 W`, `29.2K` (`n=2`) | **`228.1`** (`K8`, `16.70ms`) / `221.9` (`2.65s`) | `210.2` (`18.95ms`, `2.88s`) | `220.2` (`2.82s`) | `142.0` (`2.51s`) | HTTP 413 (`>8K`)** | `169.9` (`6.88s`*) | **`1.04x`** Meta, **`1.09x`** SGLang, **`1.34x`** `llama.cpp`, **`1.61x`** `vLLM` |
| `600 W`, `233K` (`n=1`) | **`200.4`** (`K16`, **`33.70s`**) | - | `127.6` (`40.24s`) | `51.5` (`37.32s`) | HTTP 413 (`>8K`)** | `159.5` (`73.36s`*) | **`1.26x`** `llama.cpp` (`2.14x` wall), **`1.57x`** Meta, **`3.89x`** `vLLM` |

### 2. `Muse-Glimmer-1.5` Concurrent Batch End-To-End (`wall_s` & `E2E tok/s`, `max_tokens = 256`, `n = 1`)

Lower `wall_s` (higher `E2E tok/s = c * 256 / wall_s`) is strictly better, including every token of input prefill and output decode.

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

**Apples-To-Apples Sync-Prefill Pure Decode (`c=16 @ 3.8K`, `SYNC` Engines Only):**
- `300 W`: `blackwell-nvfp4` **`1,916.3 tok/s`** (`K8`, `2,141.7` peak in `t4ab_live_k8.json`) vs `1,529.1` Stock SGLang (**`1.25x`**) and `1,232.1` `TensorRT-Edge-LLM` (**`1.56x`**).
- `600 W`: `blackwell-nvfp4` **`2,494.4 tok/s`** (`K16`) / `2,449.2` (`K8`) vs `1,795.7` Stock SGLang (**`1.39x`**) and `1,293.9` `TensorRT-Edge-LLM` (**`1.93x`**).

*\*`llama.cpp` retained `145` cached system tokens on all runs and `3,839`/`29,183` slot tokens on `c=8/16`, flattering its TTFT.*  
*\*\*`TensorRT-Edge-LLM 0.12.2` (`TensorRT 11.5.0.63`, `1,220` CUDA graph replays verified) OOMs on `96 GB` at `(b=16, i=32768)` due to uniform 52-layer FP16 KV (`swaKVCacheMode=full`, `37.4 GiB`) + DFlash workspace; ran at `max_input_len=8192` (`77.9 GiB`). Main `NVIDIA/TensorRT-LLM` does not yet implement `muse_glimmer`.*  
*\*\*\*At `600 W` `c=1 @ 3.8K`, `ctl0_600w` had a higher $\tau=4.62$ draw vs `4.10`; our stack is **`1.12x` faster in hardware step time (`16.59 ms` vs `18.56 ms`)**, `-8.7%` faster in TTFT (`0.304s` vs `0.333s`), and ahead on drop-slowest (`251.6` vs `250.0 tok/s`).*

### 3. Multi-Model Generality Proof: `nvidia/Qwen3-32B-NVFP4` (`64` Layers, Vanilla Autoregressive, Zero Tuning)

Same `csrc/sm120_nvfp4_swapab.cuh` kernel dropped directly into `Qwen2MLP` + `ModelOptFp4LinearMethod` (no speculative decoding, no model-specific tuning). Hardware GDDR7 bandwidth roofline at `c=1` is `78.7 tok/s` (`19.11 GB/step / 1,506 GB/s`).

**Layer-0 Real-Weight Microbenchmark (`H=5120, I=25600`, `221.2 MB`, `300 W`, `t4a_v4_dual_model_microbench.json`):**
- Fused FFN (`M = 1 / 4 / 8 / 16 / 32 / 64`): **`155.6 / 157.7 / 157.7 / 159.7 / 163.8 / 174.1 us`** (**`1,421 GB/s = 94.5%` peak at `M=1`**, **`1,385 GB/s` at `M=16`**), **`1.55x-1.86x`** vs FlashInfer `CUTLASS` (`265.2-297.0 us`), **`1.17x-1.25x`** vs FlashInfer `CuTe-DSL` (`183.3-206.9 us`), bit-exact `down_proj` (`cos = 1.000000, max = 0.00000`).

**Live End-To-End Server Comparison (`nvidia/Qwen3-32B-NVFP4`, `max_tokens = 256`, `cached = 0`):**

| Power & Cell (`n`) | `blackwell-nvfp4` (Ours) | Stock SGLang (`cutedsl`) | Stock SGLang (`cutlass`) | `vLLM 0.36.0rc1` |
| --- | ---: | ---: | ---: | ---: |
| `300 W`, `c=1 @ 3.8K` (`n=6`) | **`63.4 tok/s`** (`4.40s`) | `62.4 tok/s` (`4.47s`) | `59.2 tok/s` (`4.67s`) | `59.7 tok/s` (`4.65s`) |
| `300 W`, `c=1 @ 29.2K` (`n=2`) | **`54.4 tok/s`** (`6.58s` TTFT) | `53.7 tok/s` (`6.56s`) | `51.3 tok/s` (`6.61s`) | `52.2 tok/s` (`6.20s`) |
| `300 W`, `c=4 @ 3.8K` (`n=1`) | **`170.3 e2e`** (`wall 6.01s`, `182.0 dec`) | `168.4` (`wall 6.08s`) | `160.3` (`wall 6.39s`) | `169.7` (`wall 6.04s`) |
| `600 W`, `c=1 @ 3.8K` (`n=6`) | **`65.9 tok/s`** (`4.16s`) | `64.8 tok/s` (`4.22s`) | `61.4 tok/s` (`4.42s`) | `60.5 tok/s` (`4.48s`) |
| `600 W`, `c=1 @ 29.2K` (`n=2`) | **`56.7 tok/s`** (`4.66s` TTFT) | `55.9 tok/s` (`4.67s`) | `53.4 tok/s` (`4.78s`) | `53.3 tok/s` (`4.47s`) |
| `600 W`, `c=4 @ 3.8K` (`n=1`) | **`189.8 e2e`** (`wall 5.40s`, `200.5 dec`) | `187.2` (`wall 5.47s`) | `176.9` (`wall 5.79s`) | `184.3` (`wall 5.55s`) |
| `600 W`, `c=16 / 64 @ 3.8K` (`n=1`) | `406.5 / 571.3 e2e` (`10.08 / 28.68s`) | `401.9 / 572.9` | `394.0 / 559.5` | **`425.6 / 618.4 e2e`** (`9.62 / 26.49s`) |

*Honest Caveat:* On vanilla non-speculative `Qwen3-32B`, `blackwell-nvfp4` beats Stock SGLang `cutlass` across every concurrency (`c=1..64`) and leads all engines including `vLLM` at `c=1 @ 4K` (`+8.9%`), `c=1 @ 30K` (`+6.4%`), and `c=4` (`+3.0%` E2E wall). At `c=16..64`, `vLLM`'s attention/scheduler leads SGLang's default `flashinfer` FP8 attention backend (`9.62s / 26.49s` vs `10.08s / 28.68s`).

---

## Quality & Full-Model Logit Parity Verification

Measured directly against unmodified Stock SGLang (`flashinfer_cutlass` + Marlin) via `benchmarks/verify_e2e_logit_parity.py` (`temperature = 0.0`, `--random-seed 42`, `top_logprobs = 20`, `max_tokens = 64`):

| Model & Regime | Prompts | First-Token Exact Match | Prefix Top-1 Agreement | Median KL Divergence | Live Functional Quality Gates |
| --- | ---: | ---: | ---: | ---: | --- |
| `Muse-Glimmer-1.5` (52L), `c=1` (`T4A + T4C`) | `12` | **`12/12` (`100%`)** | **`98.05%`** (`513` pos) | **`2.5e-5`** (`0.000025`) | `8/8` PASS (`229,947`-tok 3-needle NIAH `3/3`, `/v1/responses` `read_file` tool calling, live Python execution) |
| `Muse-Glimmer-1.5` (52L), `c=8` (`T4B W4A8 + lm_head`) | `8` | **`8/8` (`100%`)** | **`97.79%`** (`317` pos) | **`2.3e-5`** (`0.000023`) | Zero leaked `<atem:function_calls>` |
| `Qwen3-32B-NVFP4` (64L), `c=1` (`T4A W4A4`) | `12` | **`12/12` (`100%`)** | **`97.13%`** (`418` pos) | **`2.6e-5`** (`0.000026`) | Bit-exact `down_proj` (`cos = 1.000000, max = 0.0`) |
| `Qwen3-32B-NVFP4` (64L), `c=8` (`T4A W4A4`) | `8` | **`8/8` (`100%`)** | **`96.76%`** (`216` pos) | **`6.0e-6`** (`0.000006`) | Verified across `qwen3_sglang_cutlass` vs `qwen3_sm120_nvfp4` |

---

## Quickstart (Production Serving)

### Requirements
- **GPU:** Blackwell `sm_120a` (`RTX PRO 6000 Blackwell 96 GB` recommended for full `240K` / `c=16`; `RTX 5090 32 GB` fits `~19-20 GB` weights at shorter context). Single-GPU (`TP=1`) verified. Not for `sm_100` (`B200`/`GB200`).
- **Software:** NVIDIA Driver supporting CUDA `13.x` + Docker with NVIDIA Container Toolkit.

### Option 1: One-Command Launch (No Image Build Required)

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

# 3. Any dense ModelOpt NVFP4 model (e.g. nvidia/Qwen3-32B-NVFP4)
./scripts/serve.sh start --preset dense --model nvidia/Qwen3-32B-NVFP4 --gpu 0 --port 8000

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
# Recompute every table in this README directly from committed raw JSONs
python3 scripts/verify_tables.py

# Regenerate assets/hero_benchmark.png from raw JSONs (requires Playwright + Chrome)
python3 scripts/render_hero_chart.py

# Run the live quality gate (/v1/responses tool calling, Python execution, NIAH)
python3 benchmarks/quality_gate.py --port 8000 --niah-tokens 195000
```

---

## Repository Layout

- `csrc/` : Hand-written SM120a PTX headers (`sm120_nvfp4_swapab.cuh`, `sm120_w4a8_gemm.cuh`, `sm120_w4a16_swapab.cuh`).
- `sglang_overlays/python/` : Drop-in SGLang model, quantization, DFlash-2, and SM120 XQA modules.
- `sglang_overlays/patches/sglang_sm120_nvfp4.patch` : Unified diff against pinned upstream SGLang (`9` modified files, `976` lines) for upstreaming or inspection.
- `scripts/` : `serve.sh`, `install_overlays.sh`, `verify_tables.py`, `render_hero_chart.py`, and `microbench/` scripts.
- `benchmarks/` : Universal shootout harness, functional quality gate, end-to-end logit parity harness, and all 38 raw JSON receipts in `benchmarks/results/`.
- `docs/` : Full optimization architecture (`docs/ARCHITECTURE.md`) and six-engine shootout report (`docs/SHOOTOUT.md`).

## License

Apache License 2.0. See [LICENSE](LICENSE).
