# Muse-Glimmer-1.5-30B + DFlash-2 Six-Engine Shootout And Quality Verification On 1x RTX PRO 6000 Blackwell (`sm_120a`)

**Hardware:** `1x` NVIDIA RTX PRO 6000 Blackwell Server Edition (GPU 1, `sm_120a` / GB202, `97,887 MiB` GDDR7, `188` SMs, driver `620.70.06`, CUDA `13.4.1`).  
**Power Regimes:** `300 W` Max-Q (primary target) and `600 W` Stock (verified per-run via `nvidia-smi` `enforced.power.limit`, `pl_ok = True` across every cell).  
**Protocol:** Identical 6-prompt engineering panel (`benchmarks/shootout_harness.py`), `temperature = 0.0`, `max_tokens = 256` (all engines except historical `ctl0_bench.json` which used `512`, disclosed below), server-reported `usage` token counts, `any_degenerate = False` across every cell. Every number below is computed directly from committed raw JSON receipts in `benchmarks/results/`.

---

## Executive Verdict

1. **Fastest Verified Public Engine Across `300 W` And Multi-Stream / Long-Context `600 W` On 1x RTX PRO 6000 Blackwell (`sm_120a`):** Across all five public engines supporting `Muse-Glimmer-1.5-30B` + `DFlash-2` (Stock Upstream SGLang, Meta First-Party `muse-inference`, `vLLM`, `NVIDIA TensorRT-Edge-LLM`, and `llama.cpp`), our Custom SM120a SGLang Full Stack (`T2.1 + T2.3 + T4A + T4B + T4C`) ranks **#1 across all `300 W` cells and all `600 W` multi-stream and long-context cells**, on both decode throughput (`tok/s`) and total end-to-end batch wall time (`wall_s`). On `600 W` `c=1 @ 3.8K`, Stock SGLang `ctl0_600w` edged out the 6-sample raw median by `1.04 tok/s` (`247.12` vs `246.08`, `-0.42%`), while drop-slowest reverses to `251.63` vs `250.03` and our stack is **`1.12x` faster in hardware step latency (`16.59 ms` vs `18.56 ms`)**.
2. **Quality And Logit Parity Verified End-To-End:** Both committed live functional quality gates (`benchmarks/results/ctl0_quality.json` at `150,978` tokens and `benchmarks/results/full_stack_300w_k16_quality_230k.json` at `229,947` tokens, 3-needle NIAH `3/3`, `/v1/responses` `read_file` tool calling, and live Python execution) passed. Direct 52-layer full-model greedy logit parity against unmodified Stock SGLang (`ctl0`, `top_logprobs = 20`, `max_tokens = 64`, `temperature = 0.0`, `--random-seed 42`) measured **`12/12` (`100%`)** exact first-token agreement (`2/12` full 64-token exact matches, `98.05%` prefix top-1 agreement) and **`2.5e-5` median KL** at `c=1` (`T4A + T4C`), and **`8/8` (`100%`)** exact first-token agreement (`1/8` full 64-token exact matches, `97.79%` prefix top-1 agreement) and **`2.3e-5` median KL** at `c=8` (`T4B W4A8 + lm_head`).

---

## Engines Benchmarked

| Engine | Exact Version / Artifact | Quantization & Speculation | Notes & Disclosed Constraints |
| --- | --- | --- | --- |
| **Custom SM120a SGLang Stack (Ours)** | `lmsysorg/sglang:dev-cu13-muse-glimmer-15` + `T2.1 + T2.3 + T4A v3.1 + T4B v2.1 + T4C v2` | Official `NVFP4` + `W4A16_NVFP4` + `DFlash-2` (`K=16`, `K=16+Ring`, `K=8`) | `--disable-radix-cache` (legacy summaries omit `max_cached_toks`), `max_tokens = 256`, `--random-seed 42`. |
| **Stock Upstream SGLang** | `lmsysorg/sglang:dev-cu13-muse-glimmer-15` (`ctl0`, `ctl_post`, `ctl0_600w`, `flashinfer_cutlass`) | Official `NVFP4` + `W4A16_NVFP4` + `DFlash-2` (`K=16`) | `ctl0_bench.json` used `max_tokens = 512`; `ctl_post_300w.json` and `ctl0_600w.json` used `256` with `--random-seed 42`. |
| **Meta `muse-inference`** | `muse-inference 0.1.0rc7` (`cuda-nvfp4-text`, SM120 AOTI CUDA `model.pte` + `aoti_cuda_blob.ptd`) | Meta first-party SM120 NVFP4 AOTI + bundled `DFlash-2` (`n_draft=15`) | `cached = 0`. Low VRAM (`20.6-47.7 GiB`), does not scale decode batching past `c=1` (`~239-291 agg tok/s`). |
| **`vLLM`** | `vllm/vllm-openai:muse-glimmer-15-x86_64-cu130` (`vllm 0.36.0rc1`) | Official `NVFP4` + `Marlin` W4A16 + `DFlash-2` (`K=16`) | `cached = 0`. Rejects `num_speculative_tokens != 15` (`K=8`). Uses `FLASH_ATTN` v2 prefill verify (degrades at `30K/233K`). |
| **`NVIDIA TensorRT-Edge-LLM`** | `tensorrt-edgellm 0.12.2` + `tensorrt-cu13 11.5.0.63` (SM120 native plugin + CUDA Graphs + IFB) | Official `NVFP4` (`nvfp4_a16`) + `DFlash2DraftModel` (`K=16`) | Main `NVIDIA/TensorRT-LLM` (`main`) does not implement `muse_glimmer`; `TensorRT-Edge-LLM` is NVIDIA's official TensorRT runtime for it. `1,220` base + `1,220` draft CUDA graph replays verified. OOMs on `96 GB` at `(b=16, i=32768)` due to uniform 52-layer FP16 KV (`swaKVCacheMode=full`, `37.4 GiB`) + DFlash workspace; ran at `max_input_len = 8192` (`77.9 GiB`), rejecting `29.2K` with HTTP `413`. |
| **`llama.cpp`** | `ghcr.io/ggml-org/llama.cpp:server-cuda` (build `13449`) | `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` + `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (`--spec-type draft-dflash2`) | `llama-server` cached `145` system prompt tokens on all runs and `3,839 / 29,183` slot tokens on `c=8/16`, flattering its TTFT; full-batch wall time still trailed by `2.73x-3.77x` at `c=16 @ 3.8K`. |

---

## Head-To-Head Results At `300 W` Max-Q

Decode throughput is shown as **`stream_med_tps`** for `c=1` and **`agg_decode_tps`** for `c=4..16`, with median TTFT in parentheses (`cached = 0` for all engines except `llama.cpp`). Sample sizes: `c=1 @ 3.8K` uses `n = 6` medians; `c=1 @ 29.2K` uses `n = 2`; `c=1 @ 233K` and `c=4..16` use `n = 1`.

| Workload Cell (`n`) | Custom SM120a (Ours, Best) | Stock SGLang (`ctl_post` / `ctl0`) | Meta `muse-inference` | `vLLM 0.36.0rc1` | `TensorRT-Edge-LLM 0.12.2` | `llama.cpp b13449` | Our Speedup Vs Best Non-SGLang Competitor |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `c=1 @ 3.8K` (`n=6`) | **`252.0`** (`K16+Ring`, `0.39s`) / `243.9` (`K16`) | `221.2` (`0.42s`) / `182.3` (`0.40s`) | `207.8` (`0.51s`) | `216.1` (`0.39s`) | `189.5` (`0.49s`) | `184.2` (`1.26s`*) | **`1.17x`** vs `vLLM`, **`1.21x`** vs Meta, **`1.33x`** vs TRT-Edge, **`1.37x`** vs `llama.cpp` |
| `c=1 @ 29.2K` (`n=2`) | **`242.9`** (`K16+Ring`, `3.58s`) / `227.6` (`K8`) / `218.5` (`K16`, **`3.37s`**) | `202.4` (`3.86s`) / `167.3` (`3.64s`) | `194.4` (`4.09s`) | `141.3` (`3.45s`) | HTTP 413 (`>8K`) | `153.9` (`9.35s`*) | **`1.25x`** vs Meta, **`1.58x`** vs `llama.cpp`, **`1.72x`** vs `vLLM` |
| `c=1 @ 233K` (`n=1`) | **`193.7`** (`K16+Ring`, **`46.85s`**) / `190.0` (`K16`) | `136.3` (`49.25s`, `ctl0`) | `110.4` (`55.71s`) | `51.4` (`51.58s`) | HTTP 413 (`>8K`) | `143.0` (`100.72s`*) | **`1.36x`** vs `llama.cpp`, **`1.75x`** vs Meta, **`3.77x`** vs `vLLM` |
| `c=4 @ 3.8K` (`n=1`) | **`788.9`** (`K8`, `wall 3.05s`) / `741.8` (`K16`) | `757.7` (`wall 3.33s`) | `258.3` (`wall 4.80s`, STAG) | `498.4` (`wall 3.20s`, STAG) | `353.9` (`wall 4.73s`) | `196.9` (`wall 9.39s`*, STAG) | **`1.05x`** wall vs `vLLM`, **`1.55x`** TRT-Edge, **`1.57x`** Meta, **`3.08x`** `llama.cpp` |
| `c=8 @ 3.8K` (`n=1`) | **`1,442.8`** (`K8`, `wall 4.83s`) / `1,139.7` (`K16`) | `1,168.8` (`wall 5.47s`) | `246.8` (`wall 9.36s`, STAG) | `463.2` (`wall 5.94s`, STAG) | `586.6` (`wall 7.16s`) | `184.3` (`wall 12.22s`*, STAG) | **`1.23x`** wall vs `vLLM`, **`1.48x`** TRT-Edge, **`1.94x`** Meta, **`2.53x`** `llama.cpp` |
| `c=16 @ 3.8K` (`n=1`) | **`1,916.3`** (`K8`, `wall 8.52s`)** / `1,798.6` (`K16`) | `1,529.1` (`wall 9.84s`) | `238.7` (`wall 19.17s`, STAG) | `439.1` (`wall 10.66s`, STAG) | `1,232.1` (`wall 10.66s`) | `193.8` (`wall 23.22s`*, STAG) | **`1.25x`** wall vs `vLLM`/TRT-Edge (`1.56x` sync dec TRT-Edge), **`2.25x`** Meta, **`2.73x`** `llama.cpp` |
| `c=8 @ 29.2K` (`n=1`) | **`1,349.8`** (`K8`, `wall 28.75s`) | `674.9` (`ctl0`, `29.22s`) | `101.3` (`wall 36.99s`, STAG) | `77.0` (`wall 31.51s`, STAG) | HTTP 413 (`>8K`) | `40.0` (`wall 81.76s`*, STAG) | **`1.10x`** batch wall vs `vLLM`, **`1.29x`** vs Meta, **`2.84x`** vs `llama.cpp` |
| `c=16 @ 29.2K` (`n=1`) | **`1,847.9`** (`K8`, `wall 56.69s`) | `898.8` (`ctl0`, `58.56s`) | `154.4` (`wall 74.96s`, STAG) | `72.8` (`wall 62.34s`, STAG) | HTTP 413 (`>8K`) | `66.4` (`wall 90.84s`*, STAG) | **`1.10x`** batch wall vs `vLLM`, **`1.32x`** vs Meta, **`1.60x`** vs `llama.cpp` |

*\*`llama.cpp` retained `145` cached system tokens on all runs and `3,839` / `29,183` cached prompt tokens on `c=8/16` via slot reuse.*  
*\*\*`t4ab_live_k8.json` (same kernel stack minus T4C, higher seed $\tau = 3.95$) peaked at `2,141.7 agg tok/s` (`1.74x` TRT-Edge) at `c=16 @ 3.8K`.*

---

## Head-To-Head Results At `600 W` Stock

| Workload Cell (`n`) | Custom SM120a (Ours, Best) | Stock SGLang (`ctl0_600w`) | Meta `muse-inference` | `vLLM 0.36.0rc1` | `TensorRT-Edge-LLM 0.12.2` | `llama.cpp b13449` | Our Speedup Vs Best Non-SGLang Competitor |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `c=1 @ 3.8K` (`n=6`) | **`246.1`** (`K16`, **`16.59ms`**, **`0.30s`**) / `219.8` (`K8`, **`16.34ms`**) | `247.1` (`18.56ms`, `0.33s`)*** | `233.4` (`0.37s`) | `218.3` (`0.29s`) | `147.2` (`0.38s`) | `207.2` (`1.02s`*) | **`1.05x`** vs Meta, **`1.13x`** vs `vLLM`, **`1.19x`** vs `llama.cpp`, **`1.67x`** vs TRT-Edge |
| `c=1 @ 29.2K` (`n=2`) | **`228.1`** (`K8`, `16.70ms`) / `221.9` (`K16`, `2.65s`) | `210.2` (`18.95ms`, `2.88s`) | `220.2` (`2.82s`) | `142.0` (`2.51s`) | HTTP 413 (`>8K`) | `169.9` (`6.88s`*) | **`1.04x`** vs Meta, **`1.34x`** vs `llama.cpp`, **`1.61x`** vs `vLLM` |
| `c=1 @ 233K` (`n=1`) | **`200.4`** (`K16`, **`33.70s`**) / `177.8` (`K8`, `18.87ms`) | - | `127.6` (`40.24s`) | `51.5` (`37.32s`) | HTTP 413 (`>8K`) | `159.5` (`73.36s`*) | **`1.26x`** vs `llama.cpp`, **`1.57x`** vs Meta, **`3.89x`** vs `vLLM` |
| `c=4 @ 3.8K` (`n=1`) | **`858.6`** (`K8`, `wall 2.59s`) / `814.3` (`K16`) | `635.0` (`wall 3.02s`) | `290.6` (`wall 4.24s`, STAG) | `620.5` (`wall 2.67s`, STAG) | `342.1` (`wall 4.34s`) | `213.6` (`wall 7.77s`*, STAG) | **`1.03x`** wall vs `vLLM`, **`1.64x`** Meta, **`1.68x`** TRT-Edge, **`3.00x`** `llama.cpp` |
| `c=8 @ 3.8K` (`n=1`) | **`1,523.6`** (`K8`, `wall 3.89s`) / `1,430.9` (`K16`) | `1,264.4` (`wall 4.18s`) | `283.9` (`wall 7.90s`, STAG) | `617.3` (`wall 4.46s`, STAG) | `899.7` (`wall 4.91s`) | `207.1` (`wall 10.84s`*, STAG) | **`1.15x`** wall vs `vLLM`, **`1.26x`** TRT-Edge (`1.69x` sync dec), **`2.03x`** Meta, **`2.79x`** `llama.cpp` |
| `c=16 @ 3.8K` (`n=1`) | **`2,494.4`** (`K16`, `wall 6.66s`) / `2,449.2` (`K8`, **`wall 6.48s`**) | `1,795.7` (`wall 7.41s`) | `278.5` (`wall 16.25s`, STAG) | `611.7` (`wall 7.64s`, STAG) | `1,293.9` (`wall 8.38s`) | `183.6` (`wall 24.42s`*, STAG) | **`1.18x`** wall vs `vLLM`, **`1.29x`** TRT-Edge (`1.93x` sync dec), **`2.51x`** Meta, **`3.77x`** `llama.cpp` |
| `c=8 @ 29.2K` (`n=1`) | **`1,334.2`** (`K8`, `wall 21.16s`) | - | `137.4` (`wall 27.86s`, STAG) | `106.8` (`wall 23.20s`, STAG) | HTTP 413 (`>8K`) | - | **`1.10x`** batch wall vs `vLLM`, **`1.32x`** vs Meta |
| `c=16 @ 29.2K` (`n=1`) | **`2,160.9`** (`K8`, `wall 42.23s`) | - | `191.1` (`wall 57.31s`, STAG) | `100.5` (`wall 46.65s`, STAG) | HTTP 413 (`>8K`) | - | **`1.10x`** batch wall vs `vLLM`, **`1.36x`** vs Meta |

*\*\*\*At `600 W` `c=1 @ 3.8K`, `ctl0_600w` (`247.12 tok/s`) had a higher speculative acceptance draw ($\tau = 4.62$ vs `4.10` in `full_stack_600w_k16`) on the `n=6` panel, while our Custom SM120a Stack was **`1.12x` faster in hardware step latency (`16.59 ms` vs `18.56 ms`)**, **`-8.7%` faster in TTFT (`0.304s` vs `0.333s`)**, and ahead on drop-slowest (`251.63` vs `250.03 tok/s`).*

---

## Batch End-To-End Wall Time (`wall_s`, `max_tokens = 256`)

To eliminate chunked-prefill interleaving artifacts (where `vLLM` and `muse-inference` emit stream 0's first token early while streams `1..15` still prefill, stretching `gen_s` and depressing `agg_decode_tps`), the table below compares total wall-clock completion time for the entire concurrent batch (`prefill + decode` of all `c * 256` output tokens). Lower is better.

| Power & Batch Cell | Custom SM120a (`K=8`) | Stock SGLang (`ctl_post` / `ctl0_600w`) | `vLLM 0.36.0rc1` | `TensorRT-Edge-LLM 0.12.2` | Meta `muse-inference` | `llama.cpp b13449` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `300 W`, `c=4 @ 3.8K` | **`3.05s`** (`335.2 e2e`) | `3.33s` (`307.2`) | `3.20s` (`319.6`) | `4.73s` (`216.5`) | `4.80s` (`213.5`) | `9.39s` (`109.0`) |
| `300 W`, `c=8 @ 3.8K` | **`4.83s`** (`423.6 e2e`) | `5.47s` (`374.4`) | `5.94s` (`345.0`) | `7.16s` (`286.1`) | `9.36s` (`218.7`) | `12.22s` (`167.5`*) |
| `300 W`, `c=16 @ 3.8K` | **`8.52s`** (`480.5 e2e`) | `9.84s` (`416.2`) | `10.66s` (`384.4`) | `10.66s` (`384.1`) | `19.17s` (`213.7`) | `23.22s` (`176.4`*) |
| `300 W`, `c=8 @ 29.2K` | **`28.75s`** (`71.2 e2e`) | - | `31.51s` (`65.0`) | HTTP 413 | `36.99s` (`55.4`) | `81.76s` (`25.1`*) |
| `300 W`, `c=16 @ 29.2K` | **`56.69s`** (`72.3 e2e`) | - | `62.34s` (`65.7`) | HTTP 413 | `74.96s` (`54.6`) | `90.84s` (`45.1`*) |
| `600 W`, `c=4 @ 3.8K` | **`2.59s`** (`396.1 e2e`) | `3.02s` (`338.7`) | `2.67s` (`383.8`) | `4.34s` (`235.7`) | `4.24s` (`241.4`) | `7.77s` (`131.8`) |
| `600 W`, `c=8 @ 3.8K` | **`3.89s`** (`526.1 e2e`) | `4.18s` (`490.4`) | `4.46s` (`459.2`) | `4.91s` (`417.4`) | `7.90s` (`259.2`) | `10.84s` (`189.0`*) |
| `600 W`, `c=16 @ 3.8K` | **`6.48s`** (`632.5 e2e`) | `7.41s` (`553.1`) | `7.64s` (`536.2`) | `8.38s` (`488.8`) | `16.25s` (`252.1`) | `24.42s` (`167.7`*) |
| `600 W`, `c=8 @ 29.2K` | **`21.16s`** (`96.8 e2e`) | - | `23.20s` (`88.3`) | HTTP 413 | `27.86s` (`73.5`) | - |
| `600 W`, `c=16 @ 29.2K` | **`42.23s`** (`97.0 e2e`) | - | `46.65s` (`87.8`) | HTTP 413 | `57.31s` (`71.5`) | - |

---

## Outlier Sensitivity Check (`c=1 @ 3.8K`, `n = 6`, Drop-Slowest Sample)

| Engine | `300 W` All-6 Median (`tok/s`) | `300 W` Drop-Slowest (`tok/s`) | `600 W` All-6 Median (`tok/s`) | `600 W` Drop-Slowest (`tok/s`) |
| --- | ---: | ---: | ---: | ---: |
| **Custom SM120a (`K16+Ring`)** | **`252.00`** | **`264.99`** | - | - |
| **Custom SM120a (`K16`)** | **`243.92`** | **`249.88`** | **`246.08`** | **`251.63`** |
| Stock SGLang (`ctl_post` / `ctl0_600w`) | `221.19` | `229.67` | `247.12` | `250.03` |
| `vLLM 0.36.0rc1` | `216.06` | `219.32` | `218.27` | `221.70` |
| Meta `muse-inference 0.1.0rc7` | `207.83` | `223.03` | `233.39` | `250.82` |
| `TensorRT-Edge-LLM 0.12.2` | `189.46` | `197.45` | `147.21` | `197.24` |
| `llama.cpp b13449` | `184.22` | `191.45` | `207.20` | `215.68` |

Removing the single slowest sample keeps Custom SM120a #1 at `300 W` (`264.99` / `249.88` vs `229.67` Stock SGLang; note Meta `223.03` overtakes vLLM `219.32` for #3) and moves Custom SM120a (`251.63`) ahead of every engine at `600 W` as well.

---

## Root-Cause Analysis Of Competitor Gaps

1. **Meta `muse-inference 0.1.0rc7`:** Runs SM120-pinned AOTI CUDA `model.pte` with clean `20.6 GiB` footprint and strong `c=1` speed (`207.8` / `233.4 tok/s`), but suffers at `233K` (`110.4` / `127.6 tok/s`, `1.57x-1.75x` behind) and lacks continuous-batching decode throughput scaling (`wall 19.17s / 16.25s` at `c=16 @ 3.8K`, `2.25x-2.51x` slower end-to-end than our stack).
2. **`vLLM 0.36.0rc1`:** Uses unfused `FlashInferCutlassNvFp4` MLP (`M_tile=64/128` padding waste), unfused `Marlin` `W4A16`, and `FLASH_ATTN` v2 prefill-style verification on `K=16` blocks (causing `c=1 @ 233K` pure decode to collapse to `51.4-51.5 tok/s`, `3.77x-3.89x` behind). At `c=16 @ 3.8K`, `vLLM`'s FCFS chunked prefill staggers TTFTs (`0.57s..4.81s`), making its `agg_decode_tps` look artificially low (`611.7`); on true un-gameable full-batch wall time, `vLLM` finishes in `10.66s` (`300 W`) / `7.64s` (`600 W`) vs our `8.52s` / `6.48s` (`1.25x` / `1.18x` faster E2E).
3. **`NVIDIA TensorRT-Edge-LLM 0.12.2`:** Compiles native SM120 TensorRT `11.5` engines with genuine per-batch CUDA graphs (`16` base graphs, `256` draft graphs, `1,220` replays each) and synchronous in-flight batching (`prefillFirst`), making it the #2 fastest sync-prefill engine at `c=16 @ 3.8K` (`1,232` / `1,294` sync agg decode, `10.66s` / `8.38s` wall, `1.25x-1.29x` slower E2E and `1.56x-1.93x` slower sync pure decode). Its `c=1` per-step verify round takes `~37-41 ms` (vs our `16.49-16.77 ms`), and `swaKVCacheMode = full` allocates uniform FP16 KV across all 52 layers (`37.4 GiB` at `b=16, 33K`), preventing `30K` or `233K` serving inside `96 GB`.
4. **`llama.cpp b13449`:** Uses `INT4-Q4_K` GGUF rather than hardware SM120 `mxf4nvf4` Tensor Cores, giving a small `20.9 GiB` footprint and decent `c=1 @ 233K` decode (`143.0` / `159.5 tok/s`), but slow prefill (`100.7s` / `73.4s` at `233K`, `2.13x-2.14x` slower total wall) and non-scaling batched throughput (`wall 23.22s / 24.42s` at `c=16 @ 3.8K`, `2.73x-3.77x` slower E2E).

---

## Quality & End-To-End 52-Layer Logit Parity Verification

### 1. Direct 52-Layer Full-Model Greedy Logit Parity (`benchmarks/results/logit_parity_summary.json`)

Measured via `benchmarks/verify_e2e_logit_parity.py` comparing unmodified Stock SGLang (`ctl0`, `flashinfer_cutlass` + `Marlin` `W4A16`) against our Custom SM120a Full Stack (`T2.1 + T2.3 + T4A v3.1 + T4B v2.1 + T4C v2`) with identical `temperature = 0.0`, `--random-seed 42`, `max_tokens = 64`, `top_logprobs = 20`:

| Execution Regime & Active Custom Kernels | Prompts | First-Token Exact Match | Prefix-Aligned Positions | Prefix Top-1 Token Agreement | Mean First Diverge Position | Median KL Divergence | Mean KL Divergence | Mean Top-1 Logprob Abs Diff |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `c=1` (`T4A v3.1 W4A4` + `T4C v2 W4A16` + `T2.1` + `T2.3`) | `12` | **`12/12` (`100.0%`)** | `513` | **`98.05%`** | `41.92` | **`0.000025`** (`2.5e-5`) | `0.005882` | `0.0241` |
| `c=8` (`T4B v2.1 W4A8` + `lm_head` + `T4A v3.1`) | `8` | **`8/8` (`100.0%`)** | `317` | **`97.79%`** | `38.75` | **`0.000023`** (`2.3e-5`) | `0.010332` | `0.0228` |

### 2. Live End-To-End Functional Quality Gates (`benchmarks/results/full_stack_300w_k16_quality_230k.json` vs `benchmarks/results/ctl0_quality.json`)

| Quality Gate | Stock SGLang (`ctl0`) | Custom SM120a Full Stack | Details |
| --- | :---: | :---: | --- |
| `/v1/responses` Tool Calling (`read_file`) | PASS | **PASS** | `func_calls = 1`, `parsed_args = {"path": "/etc/hostname"}`, `leaked_atem = False`. |
| Live Python Execution (`fib_fast_doubling`) | PASS | **PASS** | Executes generated code cleanly (`finish = stop`, `err = ""`). |
| Live Python Execution (`bounded_ring_buffer`) | PASS | **PASS** | Executes generated thread-safe ring buffer + tests cleanly (`finish = stop`, `err = ""`). |
| Long-Context 3-Needle NIAH | PASS (`150,978` tok) | **PASS (`229,947` tok)** | All 3 needles (`NEEDLE_ALPHA_74921`, `NEEDLE_BETA_38164`, `NEEDLE_GAMMA_90547`) retrieved cleanly in `48.33s`. |
| Kernel-Level Numeric Parity (`T4A / T4B / T4C`) | Reference | **PASS** | `T4A down_only`: `cos = 1.000000, max = 0.00000`; `T4C v2`: `cos = 0.999994-0.999996`; `T4B v2.1`: `cos = 0.99941-0.99945`, `lm_head KL = 0.00023-0.00060`. |
