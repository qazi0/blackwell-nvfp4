# blackwell-nvfp4

**Custom SM120a Dense NVFP4 PTX Kernels (`W4A4` / `W4A8` / `W4A16`), Hybrid Speculative Tree + Suffix Acceleration, & Production SGLang Serving Stack**

> **Exact Hardware & Model Scope:**
> - **Verified Hardware:** Tested directly on **`1x` NVIDIA RTX PRO 6000 Blackwell (`96 GB GDDR7`, `188 SMs`, `sm_120a`)** and **`1x` NVIDIA GeForce RTX 5090 (`32 GB GDDR7`, `170 SMs`, `sm_120a`)**. Not for datacenter Blackwell (`B200` / `GB200` / `sm_100`).
> - **Model Scope:** **Dense NVFP4 models only** (`Muse-Glimmer-1.5-30B-NVFP4` + `DFlash-2`, `nvidia/Qwen3.8-27B-NVFP4`, `nvidia/Qwen3-32B-NVFP4`; `1 <= M <= 64`, `H <= 8192`, `N % 64 == 0`, `K % 256 == 0`). Does **not** accelerate MoE routed experts (such as `Qwen4-35B-A3B` / `infernix`).
> - **Production Serving:** Runs directly inside **SGLang** via `./scripts/serve.sh` or `Dockerfile` so you keep full OpenAI `/v1/chat/completions` + `/v1/responses`, SSE streaming, tool calling, reasoning parser, RadixAttention prefix caching, CUDA graphs, and Prometheus `/metrics`.

![blackwell-nvfp4 Hero Benchmarks](assets/hero_benchmark.png)

## Headline Results (`Muse-Glimmer-1.5-30B-NVFP4` + `DFlash-2`)

With `--preset muse-turbo` (hand-written SM120a PTX kernels + Stage-0 zero-cost suffix lookup up to `K=512` + Stage-1 `V=32` multi-branch DFlash-2 draft tree verification + CUDA-graph-captured tree verification):

- **201-Line Python Bugfix (`reasoning_effort=low`, `1,614` Output Tokens, Complete to EOS, `ast.parse` PASS, Both Fixes Verified):** **`2,818 tok/s`** deterministic (**`4.37x`** vs `llama.cpp` + DFlash-2 at `644 tok/s`, **`3.48x`** vs Stock SGLang at `809 tok/s`) on bare-metal RTX PRO 6000; **`1,816 tok/s`** (**`2.18x`** Stock SGLang) on RunPod RTX 5090.
- **4-Task Coding-Agent Edit & Refactor Panel (`reasoning_effort=low`):** **`1,080 tok/s` mean / `596 tok/s` median** (`1,337 tok/s` mean across the 3 edit tasks; **`2.42x`** mean vs `llama.cpp`, **`1.94x`** mean vs Stock SGLang) on bare-metal RTX PRO 6000, winning `3/4` tasks (`p1` `2,818`, `p3` `650`, `p4` `309`; trailing on `p2` `542` vs `644`).
- **Pure Fresh Coding (`4K` Context, 6 Tasks, Zero Input Overlap):** **`262 tok/s` mean / `234 tok/s` median** (up to `394 tok/s`, winning **`6/6`** tasks; **`1.73x`** mean / **`1.69x`** median vs `llama.cpp` `152` / `139`, **`1.50x`** mean / **`1.37x`** median vs Stock SGLang `174` / `171`; still wins with fastest task dropped: `236` vs `163` SGLang) on RTX PRO 6000; **`211 tok/s` mean** on RunPod RTX 5090.
- **Full-Repo Context (`233K` Tokens, Single-Stream Decode):** **`200 tok/s`** (`200.4`, or `193.7` at `300 W`), beating `vLLM 0.36` (`51.5 tok/s`) by **`3.89x`**, Meta `muse-inference` (`127.6 tok/s`) by **`1.57x`**, and `llama.cpp` (`159.5 tok/s`) by **`2.14x` E2E wall time**.
- **RTX 5090 (`32 GB`, `170 SMs`) Real-Weight Kernel Roofline:** Layer-0 fused `W4A4` MLP clocks **`150.5 us` (`1,490 GB/s = 93.7%` of measured `1,590.5 GB/s` peak)** at `M=1` and **`154.6 us` (`1,451 GB/s = 91.2%`)** at `M=16`.
- **Zero Quality Regression:** Verified across 62 raw JSON receipts in `benchmarks/results/` (`python3 scripts/verify_tables.py`), `100%` first-token greedy match across all 3 dense models, `ast.parse` PASS on all 3 complete Python files in `Panel L` (including both requested bug fixes in `p1`), `230K` 3-needle NIAH `3/3`, and live `/v1/responses` tool-calling gates on both RTX PRO 6000 and RTX 5090.

---

## Single-User Coding Shootout (`muse-turbo`: Stage-0 Suffix + `V=32` Tree)

All runs use `Muse-Glimmer-1.5-30B-NVFP4` + `DFlash-2` (`llama.cpp` uses `Q4_K` GGUF + DFlash-2 draft), identical prompts (`benchmarks/bench_hybrid_spec.py`), `temperature = 0.0` for Panels A/B/L (`temperature = 0.7` for Panel S), `/flush_cache` between prompts, and server-reported `usage` token counts.

### 1. Bare-Metal `1x` NVIDIA RTX PRO 6000 Blackwell (`96 GB`, `188 SMs`)

| Workload Panel | `blackwell-nvfp4` (`muse-turbo`) | `blackwell-nvfp4` (`K=16`) | Stock SGLang (`cutlass`) | `llama.cpp` (`Q4_K` + DFlash-2) | Speedup (`muse-turbo`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Fresh Coding @ `4K`** (6-task mean / med) | **`262.1`** / **`234.3`** | `208.5` / `209.0` | `174.3` / `170.6` | `151.7` / `138.8` | **`1.50x`** SGLang, **`1.73x`** `llama.cpp` (`6/6` wins) |
| **Code Edit (`reasoning_effort=low`)** (4-task mean / med) | **`1,079.9`** / **`596.0`** | `576.2` / `561.4` | `556.6` / `577.3` | `445.6` / `440.1` | **`1.94x`** SGLang, **`2.42x`** `llama.cpp` (`3/4` wins) |
| &nbsp;&nbsp;↳ `p1`: 201-Line Python Bugfix (`1,614` tok, EOS, `ast` PASS) | **`2,818.4`** (`2,168` e2e) | `885.5` | `809.0` | `644.4` | **`3.48x`** SGLang, **`4.37x`** `llama.cpp` |
| &nbsp;&nbsp;↳ `p2`: Add Type Hints (`1,249` tok, EOS, `ast` PASS) | `541.7` | **`649.3`** | `643.5` | `469.2` | `1.15x` `llama.cpp` (`0.84x` SGLang) |
| &nbsp;&nbsp;↳ `p3`: Feature Edit (`1,438` tok, EOS, `ast` PASS) | **`650.3`** | `473.5` | `511.0` | `410.9` | **`1.27x`** SGLang, **`1.58x`** `llama.cpp` |
| &nbsp;&nbsp;↳ `p4`: Fresh Systems Code (`1,800` tok, zero overlap) | **`309.2`** | `296.5` | `263.0` | `258.0` | **`1.18x`** SGLang, **`1.20x`** `llama.cpp` |
| **Reasoning Trace (`xhigh`, `1,400` tok cap)** (mean / med)* | **`659.4`** / `465.9` | `479.0` / `410.9` | `465.9` / **`480.9`** | `321.9` / `302.7` | **`1.42x`** mean vs SGLang (`p1` `1,493.0`) |

*\*Honest Methodology Notes: (1) `llama.cpp` ran with its official `--spec-type draft-dflash2` drafter (no prompt-lookup fork). (2) In default `xhigh` mode (`Panel B`), Muse-Glimmer thinks for >1,400 tokens before emitting code, so `Panel B` measures 1,400 tokens of reasoning trace; `Panel L` (`reasoning_effort=low`) is the complete end-to-end edited-code benchmark where all 3 edit files reach EOS and pass `ast.parse`. (3) `Panel S` (`temp=0.7`, `max_tokens=512`) is retained in the JSON receipts strictly as a non-greedy sampling crash/smoke check, not a headline speed metric, because `sample_p2` echoed the prompt inside its reasoning trace before `max_tokens=512`. (4) `300 W Max-Q` `muse-turbo` produced bit-identical SHA256 outputs (`233.8` fresh mean, `1,017.6` low-reasoning edit mean, `2,599.5` on `p1`).*

### 2. Consumer `1x` NVIDIA GeForce RTX 5090 (`32 GB`, `170 SMs`, RunPod Secure Cloud)

| Workload / Benchmark | `blackwell-nvfp4` (`muse-turbo`, `T4B=0`) | `blackwell-nvfp4` (`K=16`) | Stock SGLang (`cutlass`) | Honest Comparison vs Stock SGLang |
| --- | ---: | ---: | ---: | --- |
| **Layer-0 `W4A4` MLP (`M=1` / `M=16`)*** | **`150.5 us` (`1,490 GB/s`)** / **`154.6 us` (`1,451 GB/s`)** | same kernel | `323.6 us` / `332.8 us` | **`93.7%`** / **`91.2%`** of measured `1,590.5 GB/s` peak |
| **Fresh Coding @ `4K`** (6-task mean / med) | **`211.4`** / **`208.8`** | `196.8` / `201.9` | `194.5` / `187.8` | **`1.09x`** mean / **`1.11x`** med (`4/6` wins) |
| **Reasoning Trace (`xhigh`, `1,400` tok cap)** (mean / med) | **`685.8`** / **`704.0`** | `463.3` / `426.4` | `434.8` / `389.5` | **`1.58x`** mean / **`1.81x`** med (`4/4` wins; `p1` `1,111`, `p3` `736`) |
| **Code Edit (`reasoning_effort=low`)** (4-task mean / med) | `720.4` (`737.4`*) / `416.3` (`436.9`*) | `610.5` / **`617.5`** | `546.2` / `524.0` | **`2.18x`** on `p1` (`1,816` vs `833`), **`1.14x`** on `p3` (`525` vs `462`), trails on `p2` (`349` vs `586`) & `p4` (`260` vs `304`) |
| **Live `/v1/responses` Tool-Calling Gate** | **PASS** (`leaked_atem=False`) | - | - | Verified `read_file` JSON args on 32 GB RTX 5090 |

*\*`737.4` / `1,816.1` from `rtx5090_muse_turbo.json` (`T4B=1, W4A8_LM_HEAD=0`); `rtx5090_muse_turbo_clean.json` (`T4B=0`, default on 32 GB GPUs in `serve.sh`) leaves `>1 GB` free VRAM with `32K` KV cache. On this RunPod host, virtualized EPYC 7V13 CPUs (65% clock scaling) add host step-dispatch latency on dynamic tree steps, causing `muse-turbo` to trail linear `K=16` (`617.5` med) on low-overlap tasks (`p2`, `p4`) while still delivering `2.18x` on verbatim bugfixes (`p1`) and `4/4` wins on `Panel B`. \*\*\*The standalone RTX 5090 microbenchmark script ran unfused PyTorch FP32 SiLU on the FlashInfer reference (and FlashInfer's standalone autotuner selected a single untiled `M=1` CuTe-DSL tactic), so we highlight our physics-verified absolute throughput (`1,490 GB/s = 93.7%` peak) rather than standalone ratio multiples.*

---

## Architecture: Three SM120a PTX Kernels + Hybrid Speculative Decoding

| Component | Precision / Mechanism | Verified Performance |
| --- | --- | --- |
| [`csrc/sm120_nvfp4_swapab.cuh`](csrc/sm120_nvfp4_swapab.cuh) | **Swap-AB + Split-K `W4A4` NVFP4** (`mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64`) + fused RMSNorm/FP4Quant/SwiGLU/Residual | **RTX 5090 (`170 SMs`):** `150.5 us` (`1,490 GB/s = 93.7%` peak). **RTX PRO 6000 (`188 SMs`):** `93-95%` peak on Muse-Glimmer, Qwen3.8-27B, and Qwen3-32B, **`1.38x-1.86x`** CUTLASS, **`1.15x-1.43x`** CuTe-DSL, bit-exact `down_proj`. |
| [`csrc/sm120_w4a8_gemm.cuh`](csrc/sm120_w4a8_gemm.cuh) | **Dynamic `1x128` `W4A8`** (`FP8 E4M3` act x prescaled `e2m1 -> e4m3`, `mma.sync.kind::f8f6f4.m16n8k32`) | Lifts `300 W` Tensor Core ceiling `245.8 -> 537.7 TFLOPS` (`2.19x`). Beats Marlin `1.39x` on `o_proj`, `1.46x-1.69x` on `lm_head`. |
| [`csrc/sm120_w4a16_swapab.cuh`](csrc/sm120_w4a16_swapab.cuh) | **Small-M Swap-AB + Split-K `W4A16_NVFP4`** via CUDA 13.4 native `cvt.rn.bf16x2.e2m1x2` + `m16n8k16.bf16` | Exact BF16 dequant (`cos = 0.999996`, zero extra VRAM). `1.90x-2.46x` on fused `o_proj + post_attn_norm + residual`; `1,484 GB/s` (`98.6%` peak) on `lm_head @ M=1`. |
| `muse_suffix_lookup.py` + `muse_tree_extractor.py` + `muse_kv_compact.py` + `muse_tree_graph_runner.py` | **Stage-0 Suffix Matcher (`K=64..512` pure causal)** + **Stage-1 `V=32` Markov Draft Tree** + **Race-Free Triton KV Compactor** + **Captured `bs=1,2` Tree CUDA Graphs** | Exact 1-CTA GPU best-first tree extraction (`~20 us`) over `DFlash-2`'s `[15, 16, 16]` `CandidateSelector` lattice, distinct-sibling lossless sampling, plus a fix for upstream SGLang's shared SWA/Global `cuda_graph_custom_mask` bug. |

`sglang_overlays/` also adds fused `qkv_gate_proj` (`-156` GEMM launches/step), `DFlash-2` fused KV materialization for `ModelOptNvFp4A16LinearMethod`, `Qwen2MLP` + `Qwen2MoeMLP` hooks for dense Qwen models, and SM120 NVFP4 XQA fixes for optional `3.56x`-capacity Hybrid NVFP4 Global + BF16 SWA KV.

---

## Six-Engine Shootout & Dense Model Generality (`1x` RTX PRO 6000)

All runs below use identical 6-prompt coding tasks (`benchmarks/shootout_harness.py`), `temperature = 0.0`, `max_tokens = 256`, verified `enforced.power.limit`, and `cached = 0` (except `llama.cpp`, disclosed below). Multi-stream `c > 1` comparisons strictly use un-gameable full-batch `wall_s` and `E2E tok/s` (`c * 256 / wall_s`) because `vLLM`, Meta `muse-inference`, and `llama.cpp` stagger FCFS chunked prefill while `SGLang` and `TRT-Edge` prefill synchronously.

### 1. `Muse-Glimmer-1.5-30B-NVFP4` + `DFlash-2`: Single-Stream Across Context (`c=1`)

| Power & Context (`n`) | `blackwell-nvfp4` | Stock SGLang | Meta `muse-inference` | `vLLM 0.36` | `TRT-Edge 0.12` | `llama.cpp` | Pure Decode Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `300 W`, `3.8K` (`n=6`) | **`252.0`** (`Ring`) / `243.9` | `221.2` | `207.8` | `216.1` | `189.5` | `184.2`* | **`1.14x`** SGLang, **`1.17x`** `vLLM`, **`1.21x`** Meta |
| `300 W`, `29.2K` (`n=2`) | **`242.9`** (`Ring`) / `218.5` | `202.4` | `194.4` | `141.3` | HTTP 413** | `153.9`* | **`1.20x`** SGLang, **`1.25x`** Meta, **`1.72x`** `vLLM` |
| `300 W`, `233K` (`n=1`) | **`193.7`** (`Ring`) / `190.0` | `136.3` | `110.4` | `51.4` | HTTP 413** | `143.0`* | **`1.35x`** `llama.cpp` (`2.13x` wall), **`1.75x`** Meta, **`3.77x`** `vLLM` |
| `600 W`, `3.8K` (`n=6`) | **`246.1`** (`16.59ms`) | `247.1` (`18.56ms`)*** | `233.4` | `218.3` | `147.2` | `207.2`* | **`1.05x`** Meta, **`1.13x`** `vLLM`, **`1.67x`** TRT-Edge |
| `600 W`, `29.2K` (`n=2`) | **`228.1`** (`K8`) / `221.9` | `210.2` | `220.2` | `142.0` | HTTP 413** | `169.9`* | **`1.09x`** SGLang, **`1.34x`** `llama.cpp`, **`1.61x`** `vLLM` |
| `600 W`, `233K` (`n=1`) | **`200.4`** (`K16`, **`33.70s`**) | - | `127.6` (`40.24s`) | `51.5` (`37.32s`) | HTTP 413** | `159.5` (`73.36s`*) | **`1.26x`** `llama.cpp` (`2.14x` wall), **`1.57x`** Meta, **`3.89x`** `vLLM` |

### 2. `Muse-Glimmer-1.5` Concurrent Batch End-To-End (`wall_s` & `E2E tok/s`, `max_tokens = 256`)

| Power & Batch Cell | `blackwell-nvfp4` (`K=8`) | Stock SGLang | `vLLM 0.36` | `TRT-Edge 0.12` | Meta `muse-inference` | `llama.cpp` | True E2E Wall Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `300 W`, `c=4 @ 3.8K` | **`3.05s`** (`335.2 e2e`) | `3.33s` | `3.20s` | `4.73s` | `4.80s` | `9.39s`* | **`1.05x`** `vLLM`, **`1.57x`** Meta, **`3.08x`** `llama.cpp` |
| `300 W`, `c=8 @ 3.8K` | **`4.83s`** (`423.6 e2e`) | `5.47s` | `5.94s` | `7.16s` | `9.36s` | `12.22s`* | **`1.13x`** SGLang, **`1.23x`** `vLLM`, **`1.94x`** Meta |
| `300 W`, `c=16 @ 3.8K` | **`8.52s`** (`480.5 e2e`) | `9.84s` | `10.66s` | `10.66s` | `19.17s` | `23.22s`* | **`1.15x`** SGLang, **`1.25x`** `vLLM`, **`2.25x`** Meta |
| `300 W`, `c=16 @ 29.2K` | **`56.69s`** (`72.2 e2e`) | - | `62.34s` | HTTP 413** | `74.96s` | `90.84s`* | **`1.10x`** `vLLM`, **`1.32x`** Meta, **`1.60x`** `llama.cpp` |
| `600 W`, `c=4 @ 3.8K` | **`2.59s`** (`396.1 e2e`) | `3.02s` | `2.67s` | `4.34s` | `4.24s` | `7.77s`* | **`1.17x`** SGLang, **`1.64x`** Meta, **`3.00x`** `llama.cpp` |
| `600 W`, `c=8 @ 3.8K` | **`3.89s`** (`526.1 e2e`) | `4.18s` | `4.46s` | `4.91s` | `7.90s` | `10.84s`* | **`1.07x`** SGLang, **`1.15x`** `vLLM`, **`2.03x`** Meta |
| `600 W`, `c=16 @ 3.8K` | **`6.48s`** (`632.5 e2e`) | `7.41s` | `7.64s` | `8.38s` | `16.25s` | `24.42s`* | **`1.14x`** SGLang, **`1.18x`** `vLLM`, **`2.51x`** Meta, **`3.77x`** `llama.cpp` |
| `600 W`, `c=16 @ 29.2K` | **`42.23s`** (`97.0 e2e`) | - | `46.65s` | HTTP 413** | `57.31s` | - | **`1.10x`** `vLLM`, **`1.36x`** Meta |

*Sync-prefill pure decode (`c=16 @ 3.8K`, `SYNC` engines only): `2,494.4 tok/s` (`600 W`) / `1,916.3 tok/s` (`300 W`) vs `1,795.7` / `1,529.1` Stock SGLang (`1.39x` / `1.25x`) and `1,293.9` / `1,232.1` TRT-Edge (`1.93x` / `1.56x`).*  
*\*`llama.cpp` retained `145` cached system tokens on all runs and slot tokens on `c=8/16`, flattering TTFT. \*\*`TRT-Edge 0.12.2` OOMs on `96 GB` at `(b=16, i=32768)` and ran at `max_input_len=8192`. \*\*\*At `600 W` `c=1 @ 3.8K`, `ctl0_600w` drew a higher $\tau=4.62$ vs `4.10`; our stack is `1.12x` faster per hardware step (`16.59 ms` vs `18.56 ms`).*

### 3. Dense Model Generality: `nvidia/Qwen3.8-27B-NVFP4` + MTP & `nvidia/Qwen3-32B-NVFP4`

Same `csrc/sm120_nvfp4_swapab.cuh` dropped into `Qwen2MoeMLP` and `Qwen2MLP` with zero model-specific tuning:

- **`nvidia/Qwen3.8-27B-NVFP4` + MTP (`64L`, `H=5120, I=17408`):** Layer-0 fused MLP hits **`1,399 GB/s` (`93.0%` peak, `107.5 us`, `1.38x-1.77x` CUTLASS, bit-exact `down_proj`)**. Live server achieves the lowest `c=1` step latency across all 4 arms (`19.05 ms` @ 4K 600W, `146.6 tok/s` @ 4K 300W, `124.0-129.4 tok/s` @ 30K = **`1.88x-2.09x`** vs `vLLM`'s `61.9-65.9 tok/s`) and leads `c=4` at `600 W` (`3.33s` wall).
- **`nvidia/Qwen3-32B-NVFP4` (`64L`, `H=5120, I=25600`):** Layer-0 fused FFN hits **`1,421 GB/s` (`94.5%` peak, `155.6 us`, `1.55x-1.86x` CUTLASS, bit-exact `down_proj`)**. Live server leads `c=1 @ 4K` (**`65.9 tok/s`**, `+8.9%` vs `vLLM`, `+7.3%` vs SGLang CUTLASS), `c=1 @ 30K` (`56.7`), and `c=4` (`189.8 e2e`). *Caveat: `vLLM` leads non-speculative `Qwen3-32B` at `c=8..64` (SGLang attention backend).*

---

## Quality & Logit Verification

Verified against unmodified Stock SGLang (`flashinfer_cutlass` + Marlin) via `benchmarks/verify_e2e_logit_parity.py` (`temperature = 0.0`, `--random-seed 42`):

| Model & Regime | Prompts | First-Token Exact Match | Prefix Top-1 Agreement | Median KL Divergence | Functional Quality Gates |
| --- | ---: | ---: | ---: | ---: | --- |
| `Muse-Glimmer-1.5` (52L), `c=1` & `c=8` | `12` / `8` | **`100%`** (`12/12`, `8/8`) | **`98.05%`** / **`97.79%`** | **`2.5e-5`** / **`2.3e-5`** | `230K` 3-needle NIAH `3/3`, `/v1/responses` `read_file` tool calling PASS on both RTX PRO 6000 and RTX 5090, `ast.parse` + bugfix checks PASS |
| `Qwen3.8-27B-NVFP4` (64L MTP), `c=1` & `c=8` | `12` / `8` | **`100%`** (`12/12`, `8/8`) | **`97.26%`** / **`97.47%`** | **`1.0e-5`** / **`1.4e-5`** | Bit-exact `down_proj` (`cos = 1.000000, max = 0.0`) |
| `Qwen3-32B-NVFP4` (64L), `c=1` & `c=8` | `12` / `8` | **`100%`** (`12/12`, `8/8`) | **`97.13%`** / **`96.76%`** | **`2.6e-5`** / **`6.0e-6`** | Bit-exact `down_proj` (`cos = 1.000000, max = 0.0`) |

---

## Quickstart (Production Serving Inside SGLang)

### Requirements
- **GPU:** `1x` **NVIDIA RTX PRO 6000 Blackwell (`96 GB`, `188 SMs`)** or `1x` **NVIDIA GeForce RTX 5090 (`32 GB`, `170 SMs`)** (`sm_120a`, `TP=1`). `scripts/serve.sh` auto-detects 32 GB vs 96 GB VRAM and configures KV fraction, context length, and `T4B` flags automatically.
- **Software:** NVIDIA Driver supporting CUDA `13.x` + Docker with NVIDIA Container Toolkit.

### Option 1: One-Command Launch

```bash
git clone https://github.com/qazi0/blackwell-nvfp4.git
cd blackwell-nvfp4

# 1. Peak single-user interactive coding speed (Stage-0 Suffix + V=32 Tree + SM120a PTX)
./scripts/serve.sh start \
  --preset muse-turbo \
  --model meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
  --draft-model meta-models/Muse-Glimmer-1.5-30B-NVFP4-Assistant \
  --gpu 0 --port 8000

# 2. Multi-agent / concurrent batch throughput mode (c=4..16, K=8)
./scripts/serve.sh start --preset muse-throughput --gpu 0 --port 8000

# 3. Any dense ModelOpt NVFP4 model (e.g. nvidia/Qwen3.8-27B-NVFP4 or nvidia/Qwen3-32B-NVFP4)
./scripts/serve.sh start --preset dense --model nvidia/Qwen3.8-27B-NVFP4 --gpu 0 --port 8000

# Stop server
./scripts/serve.sh stop
```

### Option 2: Self-Contained Docker Image

```bash
docker build -t blackwell-nvfp4:latest .
```

### Verify All Published Numbers & Regenerate Hero Chart

```bash
# Recompute every table in this README directly from the 62 committed raw JSONs
python3 scripts/verify_tables.py

# Regenerate assets/hero_benchmark.png from committed raw JSONs
python3 scripts/render_hero_chart.py
```

---

## Repository Layout

- `csrc/` : Hand-written SM120a PTX headers (`sm120_nvfp4_swapab.cuh`, `sm120_w4a8_gemm.cuh`, `sm120_w4a16_swapab.cuh`).
- `sglang_overlays/python/` : Drop-in SGLang model, quantization, SM120 XQA, and hybrid speculative modules (`muse_suffix_lookup.py`, `muse_tree_extractor.py`, `muse_kv_compact.py`, `muse_tree_graph_runner.py`, `muse_hybrid_spec.py`).
- `scripts/` : `serve.sh`, `install_overlays.sh`, `verify_tables.py`, `render_hero_chart.py`, and `microbench/`.
- `benchmarks/` : Hybrid spec shootout (`bench_hybrid_spec.py`), RTX 5090 shootout (`run_rtx5090_shootout.sh`), six-engine harness (`shootout_harness.py`), quality gates, and all 62 raw JSON receipts in `benchmarks/results/`.
- `docs/` : Optimization architecture (`docs/ARCHITECTURE.md`) and six-engine shootout report (`docs/SHOOTOUT.md`).

## License

Apache License 2.0. See [LICENSE](LICENSE).
