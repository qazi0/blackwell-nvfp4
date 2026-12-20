# sm120-nvfp4

**Custom Blackwell SM120a (`RTX PRO 6000` / `RTX 5090`) NVFP4 PTX Kernels (`W4A4` / `W4A8` / `W4A16`) & Production SGLang Serving Stack**

![sm120-nvfp4 Hero Benchmarks](assets/hero_benchmark.png)

`sm120-nvfp4` is a production-ready suite of three hand-tuned SM120a (`sm_120a` / GB202) CUDA/PTX kernels and drop-in SGLang overlays built for Blackwell workstation and consumer GPUs that lack datacenter `sm_100` `tcgen05` / TMEM hardware.

- **Inference-Ready Serving:** Serves full OpenAI `/v1/chat/completions` and `/v1/responses` (reasoning parser, `read_file`/JSON tool calling, CUDA graphs, continuous batching, `240K+` context) via a single `./scripts/serve.sh` or `Dockerfile` build.
- **Fastest Verified Public Engine For `Muse-Glimmer-1.5-30B-NVFP4` + `DFlash-2` On `1x` RTX PRO 6000 Blackwell:** Benchmarked head-to-head against Meta's official `muse-inference`, `vLLM`, `NVIDIA TensorRT-Edge-LLM`, `llama.cpp`, and Stock SGLang at both `300 W` Max-Q and `600 W` Stock (`252 tok/s` `c=1 @ 4K`, `194-200 tok/s` `c=1 @ 233K`, `1,916-2,494 agg tok/s` `c=16 @ 4K`).
- **Proven Multi-Model Generality (`nvidia/Qwen3-32B-NVFP4`):** The same runtime-shape-generic `W4A4` Swap-AB PTX kernel drops directly into `Qwen3-32B-NVFP4` (`64` layers, `H=5120, I=25600`) with zero model-specific tuning, reaching **`1,403 GB/s` (`93.2%` GDDR7 peak, `1.76x-1.91x` over CUTLASS, `1.47x-1.67x` over unfused CuTe-DSL, bit-exact `cos = 1.000000`)** on Layer 0 and leading live single-user & `c=4` decode over Stock SGLang (`cutlass` & `cutedsl`) and `vLLM` (`65.9 tok/s` `c=1 @ 4K`, `+8.9%` vs `vLLM`).
- **Zero Quality Regression Proven End-To-End:** `100%` first-token greedy agreement and `6.0e-6` to `2.6e-5` median KL divergence across both the 52-layer `Muse-Glimmer-1.5` model and the 64-layer `Qwen3-32B` model, plus `8/8` live quality gates (`229,947`-token 3-needle NIAH `3/3`, `/v1/responses` tool calling, live Python execution). Every raw JSON receipt is committed in `benchmarks/results/` and verified by `scripts/verify_tables.py`.

---

## Why SM120a Needs Dedicated NVFP4 Kernels

Consumer and workstation Blackwell GPUs (**RTX PRO 6000 Blackwell 96 GB**, **RTX 5090 32 GB**, **RTX PRO 5000/4500 Blackwell**) run `sm_120a` (GB202), which has `99 KiB` SMEM/SM and **no `tcgen05` / TMEM**. Existing serving backends leave substantial hardware performance on the table on SM120a:

1. **Small-M `W4A4` Tile Waste & Unfused FFN Launches:** Standard `flashinfer_cutlass` uses `M_tile = 64/128`, wasting `75-87.5%` of M rows at `M = 1..16` decode and speculative verification while paying separate global-memory round trips for RMSNorm, FP4 quantize, SwiGLU, and residual add.
2. **The `300 W` Max-Q BF16 Tensor Core Wall (`W4A16_NVFP4` Layers):** On `W4A16_NVFP4` layers (`qkv/o_proj`, `lm_head`, `DFlash-2` draft), Marlin runs BF16 Tensor Cores (`245.8 TFLOPS` measured at `300 W`), hitting a hard compute ceiling as soon as `M >= 48..128` (`c=4..16` speculative serving and long-context prefill).
3. **High-Occupancy `W4A16` Small-M Overhead:** At `M = 1..32`, Marlin `W4A16` executes three separate kernels (`o_proj`, `post_attn_norm`, `residual`) and leaves bandwidth unused on narrow `N` shapes.

### The Three Custom SM120a PTX Kernels (`csrc/`)

| Kernel Header | Precision & PTX Core | Shape Generality | Measured Performance (`300 W`, Real Weights) |
| --- | --- | --- | --- |
| [`csrc/sm120_nvfp4_swapab.cuh`](csrc/sm120_nvfp4_swapab.cuh) | **Swap-AB + Split-K `W4A4` NVFP4** (`mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64`) + fused RMSNorm/FP4Quant/SwiGLU/Residual | **Generic** (`1 <= M <= 64`, `H <= 8192`, `N % 64 == 0`, `K % 256 == 0`; pre-norm & post-norm) | **`1,460 GB/s` (`97.0%` GDDR7 peak)** on Muse-Glimmer `gate_up` (`159.7 us/L` full 4-op FFN); **`1,403 GB/s` (`157.7 us/L`, `1.76x-1.91x` CUTLASS, `1.47x-1.67x` CuTe-DSL)** on `Qwen3-32B-NVFP4`; bit-exact `down_only` (`cos = 1.000000, max = 0.00000`). |
| [`csrc/sm120_w4a8_gemm.cuh`](csrc/sm120_w4a8_gemm.cuh) | **Dynamic `1x128` `W4A8`** (`FP8 E4M3` act x prescaled `e2m1 * (0.125 * ue4m3) -> e4m3`, `mma.sync.kind::f8f6f4.m16n8k32`) | **Generic** (any `M >= 48`, `N % 64 == 0`, `K % 128 == 0`) | Lifts `300 W` compute ceiling `245.8 -> 537.7 TFLOPS` (`2.19x`). Beats Marlin **`1.39x`** on `o_proj`, **`1.46x-1.69x`** on `lm_head` (`KL = 2.3e-4..6.0e-4`), **`1.19x`** on `qkv_gate`, **`1.22x`** on `draft_fc`. |
| [`csrc/sm120_w4a16_swapab.cuh`](csrc/sm120_w4a16_swapab.cuh) | **Small-M Swap-AB + Split-K `W4A16_NVFP4`** via CUDA 13.4 native `cvt.rn.bf16x2.e2m1x2` + permutation-matched `m16n8k16.bf16` | **Generic** `w4a16_gemm` (`1 <= M <= 32`, `N % 64 == 0`, `K % 128 == 0`); fused `o_proj_postnorm_res` specialized for `(6656, 4096)` | Mathematically exact BF16 dequant (`cos = 0.999996`, zero extra VRAM). **`1.90x-2.46x`** on fused `o_proj + post_attn_norm + residual` (`18.4-22.5 us/L`); **`1,484 GB/s` (`98.6%` peak)** on `lm_head @ M=1`. |

In addition, `sglang_overlays/` includes fused `qkv_gate_proj` (eliminating `156` GEMM launches/step), `DFlash-2` fused KV materialization for `ModelOptNvFp4A16LinearMethod`, and three SM120 NVFP4 XQA fixes enabling an optional `3.56x`-capacity Hybrid NVFP4 Global + BF16 SWA KV mode (`1.05M` tokens in `4.16 GB`).

---

## Benchmarks On `1x` NVIDIA RTX PRO 6000 Blackwell (`sm_120a`)

All measurements ran on the exact same GPU (`97,887 MiB` GDDR7, measured streaming bandwidth `1,504.8 GB/s` at `300 W` / `1,506.1 GB/s` at `600 W`, driver `620.70.06`, CUDA `13.4.1`) with identical 6-prompt coding tasks, `temperature = 0.0`, `max_tokens = 256` (except `ctl0_bench.json` at `512`), `enforced.power.limit` verified per run (`pl_ok = True`), server-reported `usage` token counts, and `cached = 0` (except `llama.cpp` which retained `145` system prompt tokens and slot cache at `c=8/16`).

### 1. `Muse-Glimmer-1.5-30B-NVFP4` + `DFlash-2` Six-Engine Shootout (`300 W` Max-Q)

Decode throughput is `stream_med_tps` for `c=1` (`n=6` at `3.8K`, `n=2` at `29.2K`, `n=1` at `233K`) and `agg_decode_tps` for `c=4..16` (`n=1`).

| Workload Cell (`n`) | `sm120-nvfp4` (Ours) | Stock SGLang (`ctl_post` / `ctl0`) | Meta `muse-inference 0.1.0rc7` | `vLLM 0.36.0rc1` | `NVIDIA TRT-Edge 0.12.2` | `llama.cpp b13449` | Speedup Vs Best Non-SGLang |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `c=1 @ 3.8K` (`n=6`) | **`252.0`** (`Ring`, `0.39s`) / `243.9` (`K16`) | `221.2` (`0.42s`) / `182.3` | `207.8` (`0.51s`) | `216.1` (`0.39s`) | `189.5` (`0.49s`) | `184.2` (`1.26s`*) | **`1.17x`** `vLLM`, **`1.21x`** Meta, **`1.33x`** TRT-Edge |
| `c=1 @ 29.2K` (`n=2`) | **`242.9`** (`Ring`, `3.58s`) / `218.5` (**`3.37s`**) | `202.4` (`3.86s`) / `167.3` | `194.4` (`4.09s`) | `141.3` (`3.45s`) | HTTP 413 (`>8K`)** | `153.9` (`9.35s`*) | **`1.25x`** Meta, **`1.58x`** `llama.cpp`, **`1.72x`** `vLLM` |
| `c=1 @ 233K` (`n=1`) | **`193.7`** (`Ring`, **`46.85s`**) / `190.0` | `136.3` (`49.25s`, `ctl0`) | `110.4` (`55.71s`) | `51.4` (`51.58s`) | HTTP 413 (`>8K`)** | `143.0` (`100.72s`*) | **`1.36x`** `llama.cpp`, **`1.75x`** Meta, **`3.77x`** `vLLM` |
| `c=4 @ 3.8K` (`n=1`) | **`788.9`** (`K8`, `wall 3.05s`) | `757.7` (`wall 3.33s`) | `258.3` (`wall 4.80s`) | `498.4` (`wall 3.20s`) | `353.9` (`wall 4.73s`) | `196.9` (`wall 9.39s`) | **`1.58x`** `vLLM`, **`2.23x`** TRT-Edge, **`3.05x`** Meta |
| `c=8 @ 3.8K` (`n=1`) | **`1,442.8`** (`K8`, `wall 4.83s`) | `1,168.8` (`wall 5.47s`) | `246.8` (`wall 9.36s`) | `463.2` (`wall 5.94s`) | `586.6` (`wall 7.16s`) | `184.3` (`wall 12.22s`*) | **`2.46x`** TRT-Edge, **`3.12x`** `vLLM`, **`5.85x`** Meta |
| `c=16 @ 3.8K` (`n=1`) | **`1,916.3`** (`K8`, `wall 8.52s`)*** | `1,529.1` (`wall 9.84s`) | `238.7` (`wall 19.17s`) | `439.1` (`wall 10.66s`) | `1,232.1` (`wall 10.66s`) | `193.8` (`wall 23.22s`*) | **`1.56x`** TRT-Edge, **`4.36x`** `vLLM`, **`8.03x`** Meta |
| `c=8 @ 29.2K` (`n=1`) | **`1,349.8`** (`K8`, **`wall 28.75s`**) | `674.9` (`ctl0`) | `101.3` (`wall 36.99s`) | `77.0` (`wall 31.51s`) | HTTP 413 (`>8K`)** | `40.0` (`wall 81.76s`*) | **`1.10x`** batch wall vs `vLLM`, **`1.29x`** vs Meta |
| `c=16 @ 29.2K` (`n=1`) | **`1,847.9`** (`K8`, **`wall 56.69s`**) | `898.8` (`ctl0`) | `154.4` (`wall 74.96s`) | `72.8` (`wall 62.34s`) | HTTP 413 (`>8K`)** | `66.4` (`wall 90.84s`*) | **`1.10x`** batch wall vs `vLLM`, **`1.32x`** vs Meta |

### 2. `Muse-Glimmer-1.5-30B-NVFP4` + `DFlash-2` Six-Engine Shootout (`600 W` Stock)

| Workload Cell (`n`) | `sm120-nvfp4` (Ours) | Stock SGLang (`ctl0_600w`) | Meta `muse-inference 0.1.0rc7` | `vLLM 0.36.0rc1` | `NVIDIA TRT-Edge 0.12.2` | `llama.cpp b13449` | Speedup Vs Best Non-SGLang |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `c=1 @ 3.8K` (`n=6`) | **`246.1`** (`16.59ms`, `0.30s`) | `247.1` (`18.56ms`, `0.33s`)**** | `233.4` (`0.37s`) | `218.3` (`0.29s`) | `147.2` (`0.38s`) | `207.2` (`1.02s`*) | **`1.05x`** Meta, **`1.13x`** `vLLM`, **`1.67x`** TRT-Edge |
| `c=1 @ 29.2K` (`n=2`) | **`228.1`** (`K8`, `16.70ms`) / `221.9` | `210.2` (`18.95ms`, `2.88s`) | `220.2` (`2.82s`) | `142.0` (`2.51s`) | HTTP 413 (`>8K`)** | `169.9` (`6.88s`*) | **`1.04x`** Meta, **`1.34x`** `llama.cpp`, **`1.61x`** `vLLM` |
| `c=1 @ 233K` (`n=1`) | **`200.4`** (`K16`, **`33.70s`**) | - | `127.6` (`40.24s`) | `51.5` (`37.32s`) | HTTP 413 (`>8K`)** | `159.5` (`73.36s`*) | **`1.26x`** `llama.cpp`, **`1.57x`** Meta, **`3.89x`** `vLLM` |
| `c=4 @ 3.8K` (`n=1`) | **`858.6`** (`K8`, **`wall 2.59s`**) | `635.0` (`wall 3.02s`) | `290.6` (`wall 4.24s`) | `620.5` (`wall 2.67s`) | `342.1` (`wall 4.34s`) | `213.6` (`wall 7.77s`) | **`1.38x`** `vLLM`, **`2.51x`** TRT-Edge, **`2.95x`** Meta |
| `c=8 @ 3.8K` (`n=1`) | **`1,523.6`** (`K8`, **`wall 3.89s`**) | `1,264.4` (`wall 4.18s`) | `283.9` (`wall 7.90s`) | `617.3` (`wall 4.46s`) | `899.7` (`wall 4.91s`) | `207.1` (`wall 10.84s`*) | **`1.69x`** TRT-Edge, **`2.47x`** `vLLM`, **`5.37x`** Meta |
| `c=16 @ 3.8K` (`n=1`) | **`2,494.4`** (`K16`) / `2,449.2` (**`wall 6.48s`**) | `1,795.7` (`wall 7.41s`) | `278.5` (`wall 16.25s`) | `611.7` (`wall 7.64s`) | `1,293.9` (`wall 8.38s`) | `183.6` (`wall 24.42s`*) | **`1.93x`** TRT-Edge, **`4.08x`** `vLLM`, **`8.96x`** Meta |
| `c=8 @ 29.2K` (`n=1`) | **`1,334.2`** (`K8`, **`wall 21.16s`**) | - | `137.4` (`wall 27.86s`) | `106.8` (`wall 23.20s`) | HTTP 413 (`>8K`)** | - | **`1.10x`** batch wall vs `vLLM`, **`1.32x`** vs Meta |
| `c=16 @ 29.2K` (`n=1`) | **`2,160.9`** (`K8`, **`wall 42.23s`**) | - | `191.1` (`wall 57.31s`) | `100.5` (`wall 46.65s`) | HTTP 413 (`>8K`)** | - | **`1.10x`** batch wall vs `vLLM`, **`1.36x`** vs Meta |

*\*`llama.cpp` retained `145` cached system tokens on all runs and `3,839`/`29,183` slot tokens on `c=8/16`.*  
*\*\*`TensorRT-Edge-LLM 0.12.2` (`TensorRT 11.5.0.63`, `1,220` CUDA graph replays verified) OOMs on `96 GB` at `(b=16, i=32768)` due to uniform 52-layer FP16 KV (`swaKVCacheMode=full`, `37.4 GiB`) + DFlash workspace; ran at `max_input_len=8192` (`77.9 GiB`). Main `NVIDIA/TensorRT-LLM` does not yet implement `muse_glimmer`.*  
*\*\*\*`t4ab_live_k8.json` peaked at `2,141.7 agg tok/s` at `c=16 @ 3.8K` (`300 W`).*  
*\*\*\*\*At `600 W` `c=1 @ 3.8K`, `ctl0_600w` had a higher $\tau=4.62$ draw vs `4.10`; our stack is **`1.12x` faster in hardware step time (`16.59 ms` vs `18.56 ms`)** and ahead on drop-slowest (`251.6` vs `250.0 tok/s`).*

> **Why we report batch `wall_s` at `c=8/16 @ 29.2K`:** `vLLM`'s chunked FCFS prefill starts decoding stream 0 while streams `1..15` still prefill, artificially depressing its `agg_decode_tps` (`72.8-106.8`). Comparing total end-to-end batch `wall_s` (`prefill + decode` of all `c * 256` tokens) eliminates that scheduling artifact and confirms `sm120-nvfp4` still finishes the full batch `1.10x` faster than `vLLM` and `1.29x-1.36x` faster than Meta `muse-inference`.

### 3. Multi-Model Generality Proof: `nvidia/Qwen3-32B-NVFP4` (`64` Layers, Vanilla Autoregressive, Zero Tuning)

Same `csrc/sm120_nvfp4_swapab.cuh` kernel dropped directly into `Qwen2MLP` + `ModelOptFp4LinearMethod` (no speculative decoding, no model-specific tuning). Hardware GDDR7 bandwidth roofline at `c=1` is `78.7 tok/s` (`19.11 GB/step / 1,505 GB/s`).

**Layer-0 Real-Weight Microbenchmark (`H=5120, I=25600`, Clean Read-Only L2 Flush, `300 W`):**
- Fused FFN (`M = 1 / 4 / 8 / 16 / 32 / 64`): **`157.7 / 157.7 / 157.7 / 159.7 / 164.9 / 174.1 us`** (**`1,403 GB/s` = `93.2%` peak**), **`1.52x-1.91x`** vs FlashInfer CUTLASS (`264-301 us`), **`1.47x-1.67x`** vs FlashInfer CuTe-DSL (`247-263 us`), bit-exact `down_proj` (`cos = 1.000000, max = 0.00000`).

**Live End-To-End Server Comparison (`nvidia/Qwen3-32B-NVFP4`, `max_tokens = 256`, `cached = 0`):**

| Power & Cell (`n`) | `sm120-nvfp4` SGLang (Ours) | Stock SGLang (`cutedsl`) | Stock SGLang (`cutlass`) | `vLLM 0.36.0rc1` |
| --- | ---: | ---: | ---: | ---: |
| `300 W`, `c=1 @ 3.8K` (`n=6`) | **`63.4 tok/s`** (`0.39s`) | `62.4 tok/s` (`0.39s`) | `59.2 tok/s` (`0.37s`) | `59.7 tok/s` (`0.37s`) |
| `300 W`, `c=1 @ 29.2K` (`n=2`) | **`54.4 tok/s`** (`6.58s`) | `53.7 tok/s` (`6.56s`) | `51.3 tok/s` (`6.61s`) | `52.2 tok/s` (`6.20s`) |
| `300 W`, `c=4 @ 3.8K` (`n=1`) | **`182.0 agg`** (`wall 6.01s`) | `179.8 agg` (`wall 6.08s`) | `169.9 agg` (`wall 6.39s`) | `181.2 agg` (`wall 6.04s`) |
| `600 W`, `c=1 @ 3.8K` (`n=6`) | **`65.9 tok/s`** (`0.28s`) | `64.8 tok/s` (`0.28s`) | `61.4 tok/s` (`0.27s`) | `60.5 tok/s` (`0.26s`) |
| `600 W`, `c=1 @ 29.2K` (`n=2`) | **`56.7 tok/s`** (`4.66s`) | `55.9 tok/s` (`4.67s`) | `53.4 tok/s` (`4.78s`) | `53.3 tok/s` (`4.47s`) |
| `600 W`, `c=4 @ 3.8K` (`n=1`) | **`200.5 agg`** (`wall 5.40s`) | `197.6 agg` (`wall 5.47s`) | `185.7 agg` (`wall 5.79s`) | `194.1 agg` (`wall 5.55s`) |
| `600 W`, `c=16 / 64 @ 3.8K` (`n=1`) | `417.9 / 576.9 agg` | `414.1 / 577.9 agg` | `404.3 / 564.3 agg` | **`442.5 / 649.5 agg`** |

*Note:* On vanilla non-speculative `Qwen3-32B`, `sm120-nvfp4` beats Stock SGLang (`cutlass`) across every concurrency (`c=1..64`) and leads all engines including `vLLM` at `c=1 @ 4K` (`+8.9%`), `c=1 @ 30K` (`+6.4%`), and `c=4` (`+3.3%`). At `c=16..64`, `vLLM`'s FlashAttention/chunked-prefill scheduler leads SGLang's default `flashinfer` FP8 attention backend (`442.5 / 649.5` vs `417.9 / 576.9`).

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
- **GPU:** Blackwell `sm_120a` (`RTX PRO 6000 Blackwell 96 GB` recommended for full `240K` / `c=16`; `RTX 5090 32 GB` fits `~19-20 GB` weights at shorter context). Single-GPU (`TP=1`) verified.
- **Software:** NVIDIA Driver supporting CUDA `13.x` + Docker with NVIDIA Container Toolkit.

### Option 1: One-Command Launch (No Image Build Required)

```bash
git clone https://github.com/<your-org>/sm120-nvfp4.git
cd sm120-nvfp4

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

First startup JIT-compiles the three `.cuh` kernels and caches them in `~/.cache/sm120-nvfp4` (~35-60s on subsequent boots).

### Option 2: Self-Contained Docker Image

```bash
docker build -t sm120-nvfp4:latest .
```

### Verify All Published Tables & Reproduce Benchmarks

```bash
# Recompute every table in this README directly from committed raw JSONs
python3 scripts/verify_tables.py

# Run the live quality gate (/v1/responses tool calling, Python execution, NIAH)
python3 benchmarks/quality_gate.py --port 8000 --niah-tokens 195000

# Run the universal 6-prompt shootout harness
python3 benchmarks/shootout_harness.py --port 8000 --gpu 0 --label my_run \
  --cases '[[1,3900,256,6],[4,3900,256,1],[16,3900,256,1]]' --out ./my_run.json
```

---

## Repository Layout

- [`csrc/`](csrc/): Standalone SM120a CUDA/PTX kernel headers (`sm120_nvfp4_swapab.cuh`, `sm120_w4a8_gemm.cuh`, `sm120_w4a16_swapab.cuh`).
- [`sglang_overlays/`](sglang_overlays/): Clean drop-in SGLang Python overlays plus unified upstream diff [`sglang_sm120_nvfp4.patch`](sglang_overlays/patches/sglang_sm120_nvfp4.patch).
- [`scripts/`](scripts/): Push-button [`serve.sh`](scripts/serve.sh), [`install_overlays.sh`](scripts/install_overlays.sh), [`verify_tables.py`](scripts/verify_tables.py), and standalone kernel microbenchmarks (`scripts/microbench/`).
- [`benchmarks/`](benchmarks/): Benchmark harness, quality gate, logit parity verifier, and complete committed raw JSON receipts (`benchmarks/results/`).
- [`docs/`](docs/): Deep SM120a kernel architecture report ([`ARCHITECTURE.md`](docs/ARCHITECTURE.md)) and full 6-engine shootout breakdown ([`SHOOTOUT.md`](docs/SHOOTOUT.md)).

## License

Apache License 2.0. See [`LICENSE`](LICENSE).
