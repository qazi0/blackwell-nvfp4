<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo_dark.gif">
    <source media="(prefers-color-scheme: light)" srcset="assets/logo_light.gif">
    <img src="assets/logo_light.gif" alt="blackwell-turbo" width="440">
  </picture>
</p>

<p align="center">
  Single-GPU CUDA/PTX kernels and speculative decoding for NVIDIA Blackwell (<code>sm_120a</code>) on <code>1x</code> RTX PRO 6000 (<code>96 GB</code>) and <code>1x</code> RTX 5090 (<code>32 GB</code>).
</p>

Blackwell Turbo registers native `torch.ops.blackwell_turbo.*` operators and drop-in entry points (`sglang.srt.plugins`, `vllm.general_plugins`) for Stock SGLang and Stock vLLM V1. Install one `cp311-abi3` wheel and set `BLACKWELL_TURBO_ENABLE=1` to accelerate Muse-Glimmer-1.5, Qwen3.8-27B, Qwen3-32B, Qwen3.5-9B, Gemma-4-31B, and Cascade3-FP8 while keeping stock OpenAI endpoints, chat templates, tool parsers, multimodal encoders, and Rust frontends active (MoE layers pass through FlashInfer `b12x` / `sm12x_nvfp4`). For full Muse-Glimmer-1.5 serving, pull the prebuilt Docker image (`ghcr.io/qazi0/blackwell-turbo:latest`).

## Benchmarks

![Blackwell Turbo Benchmarks](assets/hero_benchmark.png)

## Install

Requires an NVIDIA Blackwell `sm_120a` GPU (`TP=1`), PyTorch `>= 2.10`, and CUDA `>= 12.8` (`>= 13.1` enables PTX 9.1 `cvt.rn.bf16x2.e2m1x2`; CUDA 12.8-13.0 uses exact FP16 conversion automatically).

### Docker (Muse-Glimmer-1.5)

`./scripts/serve.sh` detects `32 GB` RTX 5090 and `96 GB` RTX PRO 6000 GPUs and sets memory, chunked prefill, and CUDA graph parameters automatically:

```bash
docker pull ghcr.io/qazi0/blackwell-turbo:latest
./scripts/serve.sh start \
  --preset muse-turbo \
  --model meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
  --draft-model meta-models/Muse-Glimmer-1.5-30B-NVFP4-Assistant \
  --gpu 0 --port 8000
```

Presets: `muse-turbo` (peak coding and edit speed with `B=24` draft KV ring and `V=64` tree), `muse-throughput` (peak `c=4..16` serving), `muse-capacity` (4-bit NVFP4 global KV pool up to `1,048,576` tokens on `96 GB`; 3-needle retrieval verified at `235,821` tokens), and `dense` (general NVFP4 models).

### Wheel (Stock SGLang And vLLM V1)

Prebuilt `cp311-abi3` wheel for Python 3.11 through 3.14 with AOT-compiled `sm_120a` kernels:

```bash
pip install --no-deps https://github.com/qazi0/blackwell-turbo/releases/download/v0.3.0/blackwell_turbo-0.3.0-cp311-abi3-linux_x86_64.whl
# Or build from source on sm_120a:
# pip wheel --no-build-isolation --no-deps -w dist . && pip install --no-deps dist/blackwell_turbo-*.whl
blackwell-turbo check
```

```bash
# Stock SGLang (auto-discovered via sglang.srt.plugins)
# Add --speculative-algorithm NGRAM for 256K suffix edits, or --kv-cache-dtype nvfp4 for 3x KV capacity
BLACKWELL_TURBO_ENABLE=1 python3 -m sglang.launch_server \
  --model-path nvidia/Qwen3-32B-NVFP4 --fp4-gemm-backend flashinfer_cutedsl

# Stock vLLM V1 (auto-discovered via vllm.general_plugins)
BLACKWELL_TURBO_ENABLE=1 vllm serve nvidia/Qwen3.8-27B-NVFP4

# Stock vLLM V1 with standalone GPU escaped-view suffix speculation
BLACKWELL_TURBO_ENABLE=1 vllm serve nvidia/Qwen3.5-9B-NVFP4 \
  --speculative-config '{"method":"blackwell_suffix","num_speculative_tokens":63}'
```

OpenAI-compatible clients connect to `http://127.0.0.1:8000/v1`:

```bash
OPENAI_BASE_URL=http://127.0.0.1:8000/v1 OPENAI_API_KEY=local codex
```

## RTX 5090 (32 GB)

![Blackwell Turbo On RTX 5090](assets/rtx5090_benchmark.png)

Measured on `1x` GeForce RTX 5090 (`32 GB`, `575 W`, `1,792 GB/s` theoretical / `1,590.5 GB/s` measured streaming GDDR7) using `./scripts/serve.sh` 32 GB auto-defaults.

## Multi-Model And Long-Context

![Blackwell Turbo Multi-Model And Long-Context Benchmarks](assets/multimodel_benchmark.png)

Raw JSON receipts live in `benchmarks/results/` (server-reported `usage` tokens, greedy `T=0.0`; explicit `cached=0` on Turbo and Basalt single-stream prompts, PRO 6000 diffs, and RTX 5090 SGLang; PRO 6000 `Panel F`/`L` Meta/SGLang/vLLM baselines omit `cached_tokens`, RTX 5090 Meta retained `149-172` cached prompt tokens on `F`/`L`/`29K`, `c=16` radix-enabled runs disclose small intra-batch prefix hits after `/flush_cache`, and zero-overlay multi-model runs disable radix cache while server usage omits `cached_tokens`).

| Workload | Baseline Engines | Blackwell Turbo | Measured Gain |
| :--- | ---: | ---: | :--- |
| `Muse-Glimmer-1.5` Mixed `4K`/`32K` Coding Diffs (`9` Tasks) | `904` (`7/9`, `2.41s`) Basalt / `579` (`9/9`) Meta / `561` (`9/9`) SGLang / `464` (`9/9`) vLLM | **`1,698 tok/s`** all-9 (`7/9` valid; **`2,049`** common-7 mean, `1,727` wtd, `1.86s` TTFT) | **`1.88x`** all-9 (**`2.00x`** common-7) Basalt, **`3.03x`** SGLang, **`3.66x`** vLLM |
| `Muse-Glimmer-1.5` `29K` Cold Prefill (`28,908` in, `145` out, `B=16` clean) | `14,463` (Basalt INT8, `2.00s`, `4.28s` wall) / `13,103` (FP16, `2.21s`, `4.61s` wall) | **`18,752 tok/s`** (`1.54 s` TTFT, **`1.86 s`** wall, `3/3` NIAH; `18,808` `K=8`) | **`1.43x`** FP16 / **`1.30x`** INT8 prefill, **`2.47x`** FP16 / **`2.29x`** INT8 wall |
| `Muse-Glimmer-1.5` Fresh Code (`T=0`, `PRO 6000`) | `533` (`509` med) Basalt / `459` Meta / `449` vLLM / `394` SGLang | **`559 tok/s`** (`554` median, `4/4` EOS) | **`+41.8%`** SGLang, **`+21.7%`** Meta, **`+4.9%`** mean (`+8.9%` med) Basalt |
| `Muse-Glimmer-1.5` `16`-User Serving (`3.8K` Prompt) | `553` (`4.64s`) SGLang / `536` (`3.04s`) vLLM / `264` (`2.61s`) Basalt / `252` (`3.37s`) Meta | **`776 tok/s`** (`5.28 s` wall, `2.94 s` TTFT, `131` stream med) | **`2.94x`** Basalt (`+12.9%` TTFT), **`1.40x`** SGLang, **`3.08x`** Meta |
| `Muse-Glimmer-1.5` Full-File Rewrite (`P1`, Suffix Speculation, `PRO 6000`) | `1,029` (`693` 4-task) Basalt / `894` Meta / `825` vLLM / `801` SGLang | **`3,805 tok/s`** (`1,456` 4-task mean) | **`3.70x`** Basalt (`2.10x` 4-task), **`4.75x`** SGLang, **`4.26x`** Meta |
| `Muse-Glimmer-1.5` `45`-Agent Fleet (`135` Turns) | `127.9 tpm` (`v0.2.0` `600 W`, `0%` recorded T2+ cache) | **`198.0 tpm`** (`97.2%` T2+ hit, `276 ms` warm p50, `79/79` tools, `135/135` ok) | **`+54.8%`** vs `v0.2.0` (with prefix caching) |
| `Muse-Glimmer-1.5` `226K`-`233K` Context (`NVFP4` KV) | `199` (`36.1s` SGLang) / `128` (`40.2s` Meta) / `51` (`37.3s` vLLM) @ `233.1K` | **`225 tok/s`** (`30.5 s` @ `226.2K` shootout); **`342 tok/s`** (`28.4 s`, `3/3` `230K` NIAH) | Shootout: **`1.13x`** SGLang, **`1.76x`** Meta, **`4.38x`** vLLM (`~3%` prompt delta) |
| `Muse-Glimmer-1.5` On `1x` RTX 5090 (`32 GB`, `575 W`) | `966` (`7/9`) Diffs / `598` (`569` med) Fresh / `258` `c=16` / `1,253` `P1` (Basalt); `610` (`6/9`) / `414` / `411` / `836` (SGLang) | **`1,947`** (`7/9`, `2,246` com-6) Diffs / **`603`** (`618` med) Fresh / **`557`** `c=16` / **`4,547`** `P1` (`1,672` 4-task) | **`2.02x`** Diffs, **`+0.7%`** (`+8.6%` med) Fresh, **`2.15x`** `c=16`, **`3.63x`** `P1` Basalt; **`5.44x`** SGLang `P1` |
| `Qwen3.8-27B-NVFP4` (`64K` & `126K`, Zero-Patch) | `142.6` (`64K` MTP) / `51.9` (`126K` AR) / `26.1` (`vLLM 126K`) | **`169.9`** (`64K`) / **`65.3`** (`NV4`) / **`30.0`** (`vLLM`) | **`+19.2%`** `64K`, **`+25.8%`** (`3.04x` KV), **`+15.0%`** vLLM |
| `Qwen3-32B-NVFP4` (`124K`, SGLang & vLLM) | `26.6` (BF16) / `42.9` (XQA NV4) `124K`; `60.0` (vLLM) / `63.9` (SG Edits) | **`47.4`** (`124K`) / **`66.1`** (vLLM) / **`88.1`** (SG Edits) | **`+78.0%`** BF16 (**`+10.5%`** XQA, `2.90x` KV), **`+10.1%`** vLLM (`-29.4%` TTFT) |
| `Qwen3.5-9B-NVFP4` (Stock vLLM & SGLang) | `175.3` AR / `2,328` `P1` (vLLM); `334` `P1` (SGLang) | **`196.1`** AR (`64.7` vs `48.6 ms` TTFT) / **`3,103`** `P1` (`1,328` mean vLLM); **`2,538`** `P1` (`1,028` mean SG) | **`+11.9%`** AR, **`+33.3%`** vLLM `P1` (`+22.6%` mean), **`7.61x`** SG `P1` (`2.35x` mean) |
| `Cascade3-FP8` + `DFlash-2` & `Gemma-4-31B-NVFP4` | `204.0` Diffs / `861.6` `c=16` (Cascade3); Gemma TTFT `68.8 ms` | **`216.2`** Diffs / **`878.3`** `c=16`; Gemma **`57.3 ms`** TTFT | **`+6.0%`** Cascade3 Diffs, **`-16.7%`** Gemma TTFT (`3/3` `64K`) |

## Architecture

![Blackwell Turbo Inference Pipeline](assets/architecture_pipeline.png)

1. **Cold Prefill Fusion:** PTX 9.1 `nvfp4_embedding_gather` (`0.23 ms`) replaces full-vocab weight dequant; deterministic 3-CTA/SM `sm120_fp8_prefill_attn` covers all `52/52` SWA and Global layers; boot-autotuned `cuBLASLt` NVFP4 GEMMs hit `1,448 TFLOPS`; inter-layer norm + dynamic FP4 quantization fusions remove intermediate BF16 traffic.
2. **Swap-AB Decode:** Small-batch decode (`M = 1..128`) runs `W4A4`, `W4A8`, `W4A16`, and Split-K `FP8`/`INT8` Swap-AB kernels on `128 MiB` total L2 (up to `80 MiB` configurable persisting L2 on RTX PRO 6000) with PTX 9.1 PDL (`griddepcontrol`), reaching `94.5%` to `98.6%` of physical GDDR7 streaming bandwidth (`1,422-1,484 GB/s`). Bit-exact zero-`tanhf` `logit_softcap_topk64` (`5.94x` Muse `202K` / `7.40x` Gemma `262K`, `M=192`) extracts top-64 logits before softcap.
3. **NVFP4 Split-KV Attention:** Keeps sliding-window layers in BF16 and stores global context in 4-bit NVFP4 with register dequant (`head_dim in {128, 256}`, `GQA 1..16`, RoPE and NoPE), expanding packed KV representation `3.56x` (configured KV pool up to `1,048,576` tokens on `96 GB`; 3-needle retrieval verified at `235,821` tokens).
4. **GPU Speculative Verification:** Pre-captured GPU tree-mask verify graphs (`B=24` draft KV ring, `V=64`, `K=128`), CUDA 13.4+ `cudaGraphConditionalNode` loops (`17.0 us/round` 4-round `WHILE` microbenchmark; 4-branch `SWITCH` capture verified separately), a C++20 `step_controller`, Zero Entropy (`ZE`) / opt-in Monotone Zero Entropy (`MZE`) stochastic verify, and snapshot-free `gdn_tree_verify` keep host overhead at `0.21 ms`.
5. **Escaped-View Suffix Arenas:** Indexes raw, JSON-escaped, and unified-diff prompt views asynchronously in C++20 during prefill (`2.90 us/step` across `4x16K` shadow arenas and `0.85 us/step` raw `16K` on Apple M5 Pro; `5.40 us/step` `256K` x86 Torch), paired with GPU token recycling and `DFlash-2` trees or standalone on Qwen and Gemma models.

## Suffix Matching

![Escaped-View Suffix Matching](assets/shadow_suffix_mechanism.png)

Coding agents emit file edits inside JSON strings (`\n`, `\"`) or unified diffs (`+ `, `- `), shifting BPE token boundaries and cutting raw-prompt exact next-token match rates to `50.3%-53.5%` on JSON edits and `55.0%-58.7%` on unified diffs (200-line source file, 80-line target slice across Qwen3, Llama-3, and SmolLM2). Indexing four escaped shadow arenas (`json_escaped`, `diff_space`, `diff_minus`, `diff_plus`) asynchronously during prefill lifts exact match rates to `93.1%-96.6%` on JSON edits and `86.3%-87.2%` on unified diffs.

<details>
<summary>Cold-L2 Kernel Microbenchmarks And Operator Reference (114 Native SM120a Ops)</summary>

Microbenchmarks flush L2 with a `256 MiB` read-only reduction against measured physical GDDR7 streaming ceilings (`1,504.8 GB/s` on RTX PRO 6000, `1,590.5 GB/s` on RTX 5090).

| Kernel | Hardware And Shape | Measured | Comparison | Precision |
| --- | --- | --- | --- | --- |
| `W4A4` Fused MLP (`sm120_nvfp4_swapab.cuh`) | RTX PRO 6000 (`188 SMs`), `H=6656, I=19968` | `157.7 us` (`1,422.2 GB/s = 94.5%`) | `1.80x` CUTLASS, `1.26x` CuTe-DSL | Bit-exact `down_proj` |
| `W4A4` Fused MLP (`sm120_nvfp4_swapab.cuh`) | RTX 5090 (`170 SMs`), `H=6656, I=19968` | `150.5 us` (`1,489.9 GB/s = 93.7%`) | Runtime `get_sm_count()` Split-K | `cos = 0.99949` |
| `W4A16` Swap-AB (`sm120_w4a16_swapab.cuh`) | RTX PRO 6000, `lm_head [202048, 6656]` / `o_proj+norm+res` (`M=32`) | `509.95 us` (`1,484.2 GB/s = 98.6%`) / `22.53 us` | `1.01x` Marlin (`lm_head`), `2.46x` Marlin (`o_proj`) | `cos = 0.999996` |
| `NVFP4` Split-KV (`sm120_nvfp4_nope_attn.cuh`) | RTX PRO 6000 (`Qwen3 131K` / `Muse 233K`, `D=128/256`) | `112.6 us` (`1,341 GB/s`) / `61.4-116.7 us` | `3.22x` FlashInfer BF16 (`131K`), `1.10x` XQA (`233K`) | `cos >= 0.999997` |
| `fused_add_rmsnorm_fp4` / `logit_softcap_topk64` | RTX PRO 6000 (`M=8192, H=6656`; `M=192, V=202K/262K`) | `260.1 us` / `188.4 us` (`202K`), `223.2 us` (`262K`) | `7.57x` / `5.94x` (`202K`), `7.40x` (`262K`) PyTorch | Bit-exact top-64 |
| Native Suffix Matcher (`suffix_matcher.cpp`) | `16K`-`256K` prompts, 21-bit vocab | `0.58 ms` (`64K`), `2.90 us/step` (`4x16K` M5 Pro), `0.85 us` raw `16K`, `5.40 us` (`256K` x86) | `37.4x` M5 Pro / `190.2x` x86 seed vs Python | Bit-exact vs reference |

The wheel exports `114` native C++/CUDA operators under `torch.ops.blackwell_turbo.*` plus `10` Python composites (`124` total schemas), passing `442` GPU tests on Python 3.12 SGLang and `445` GPU tests on Python 3.14 Stock vLLM V1 (`0` failed in either runtime on the published wheel). Engineering details live in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/V03_FRONTIER_REPORT.md](docs/V03_FRONTIER_REPORT.md).

</details>

## Layout

```text
blackwell-turbo/
├── Dockerfile, pyproject.toml, CMakeLists.txt # cp311-abi3 wheel & container build (sm_120a)
├── csrc/
│   ├── common/, kernels/, bindings/           # 15 C++/CUDA TUs registering 114 native SM120a ops
│   └── cpu/{suffix_matcher,step_controller}.* # Native 256K escaped suffix matcher & C++20 step controller
├── python/blackwell_turbo/                    # Package API, FakeTensor impls, CLI, SGLang & vLLM plugins
├── sglang_overlays/python/                    # Muse-Glimmer hybrid speculative, FP8 prefill & NVFP4 KV stack
├── scripts/                                   # serve.sh (auto-tunes 32 GB & 96 GB), install_overlays.sh
├── benchmarks/                                # Benchmark harnesses & raw JSON receipts in results/
├── tests/                                     # opcheck, CUDA graph, FakeTensor, parity, attention & suffix tests
└── docs/                                      # Kernel architecture & full benchmark reports
```

## License

MIT + NO CLAUDE License (`MITNC-1.0`, `LicenseRef-MITNC-1.0`). See [LICENSE](LICENSE).
