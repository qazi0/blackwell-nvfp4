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

Presets: `muse-turbo` (peak coding and edit speed), `muse-throughput` (peak `c=4..16` serving), `muse-capacity` (4-bit NVFP4 global KV up to `1M` context on `96 GB`), and `dense` (general NVFP4 models).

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
BLACKWELL_TURBO_ENABLE=1 vllm serve nvidia/Qwen3-32B-NVFP4 \
  --speculative-config '{"method":"blackwell_suffix","num_speculative_tokens":63}'
```

OpenAI-compatible clients connect to `http://127.0.0.1:8000/v1`:

```bash
OPENAI_BASE_URL=http://127.0.0.1:8000/v1 OPENAI_API_KEY=local codex
```

## RTX 5090 (32 GB)

![Blackwell Turbo On RTX 5090](assets/rtx5090_benchmark.png)

Measured on `1x` GeForce RTX 5090 (`32 GB`, `575 W`, `1,792 GB/s` GDDR7 at `2.85-3.09 GHz` boost clocks) using `./scripts/serve.sh` 32 GB auto-defaults.

## Multi-Model And Long-Context

![Blackwell Turbo Multi-Model And Long-Context Benchmarks](assets/multimodel_benchmark.png)

Raw JSON receipts live in `benchmarks/results/` (server-reported `usage` tokens, cold prompts `cached=0`, bit-exact greedy hashes).

| Workload | Baseline Engines | Blackwell Turbo | Measured Gain |
| :--- | ---: | ---: | :--- |
| `Muse-Glimmer-1.5` Full-File Edit (`RTX PRO 6000`) | `1,029` (Basalt) / `894` (Meta) / `825` (vLLM) / `801` (SGLang) | **`3,588 tok/s`** (`1,374` 4-task mean) | **`3.49x`** Basalt, **`4.48x`** SGLang, **`4.02x`** Meta |
| `Muse-Glimmer-1.5` `32K` Coding Diffs (`7` Strict Valid) | `1,025` (Basalt) / `625` (Meta) / `620` (SGLang) / `499` (vLLM) | **`1,703 tok/s`** (`1,774` JSON, `1.91s` TTFT) | **`1.66x`** Basalt, **`2.75x`** SGLang, **`3.41x`** vLLM |
| `Muse-Glimmer-1.5` Fresh Code (`T=0`, `RTX PRO 6000`) | `533` (Basalt) / `459` (Meta) / `449` (vLLM) / `394` (SGLang) | **`552 tok/s`** (`555` median, `4/4` EOS) | **`+40.0%`** SGLang, **`+20.1%`** Meta, **`+3.5%`** Basalt |
| `Muse-Glimmer-1.5` `29K` Cold Prefill (`28,908` tok) | `14,463` (Basalt INT8, `2.00s`) / `13,103` (Basalt FP16, `2.21s`) | **`18,808 tok/s`** (**`1.54 s`** TTFT, `3/3` NIAH) | **`1.30x-1.44x`** prefill, **`2.2x`** faster total wall |
| `Muse-Glimmer-1.5` `16`-User Serving (`3.8K` Prompt) | `553` (SGLang) / `536` (vLLM) / `264` (Basalt) / `252` (Meta) | **`776 tok/s`** (`5.28 s` wall, `131` stream med) | **`2.94x`** Basalt, **`1.40x`** SGLang, **`3.08x`** Meta |
| `Muse-Glimmer-1.5` `45`-Agent Fleet (`135` Turns) | `127.9 tpm` (`600 W` Stock) | **`198.0 tpm`** (`276 ms` warm p50, `100%` valid) | **`+54.8%`** multi-turn agent throughput |
| `Muse-Glimmer-1.5` `233K` Context (`NVFP4` Global KV) | `199` (SGLang, `36.1s`) / `128` (Meta) / `52` (vLLM) | **`342 tok/s`** (`28.4 s` TTFT, `3/3` NIAH) | **`1.72x`** SGLang, **`2.68x`** Meta, **`6.64x`** vLLM |
| `Muse-Glimmer-1.5` On `1x` RTX 5090 (`32 GB`, `575 W`) | `1,253` Edit / `966` Diffs / `598` (`569` med) / `258` `c=16` (Basalt); `836` / `610` / `414` / `411` (SGLang) | **`3,322`** Edit / **`1,573`** Diffs / **`571`** (`575` med) / **`557`** `c=16` | **`2.65x`** Edit, **`1.63x`** Diffs, **`2.15x`** `c=16` Basalt; **`3.98x`** SGLang |
| `Qwen3.8-27B-NVFP4` (`64K` & `126K`, Zero-Patch) | `142.6` (`64K` MTP) / `51.9` (`126K` AR) / `26.1` (`vLLM 126K`) | **`169.9`** (`64K`) / **`65.3`** (`NV4`) / **`30.0`** (`vLLM`) | **`+19.2%`** `64K`, **`+25.8%`** (`3.04x` KV), **`+15.1%`** vLLM |
| `Qwen3-32B-NVFP4` (`124K`, SGLang & vLLM) | `26.6` (`124K` BF16) / `60.0` (vLLM) / `64.0` (SGLang) | **`47.4`** (`124K`) / **`66.1`** (vLLM) / **`88.1`** (SG Edits) | **`+78.0%`** `124K` (`2.9x` KV), **`+10.1%`** vLLM (`-29.4%` TTFT) |
| `Qwen3.5-9B-NVFP4` (Stock vLLM & SGLang) | `175.3` AR / `2,328` Suffix (vLLM); `334` NGRAM (SGLang) | **`196.1`** AR / **`3,103`** Edit (vLLM); **`2,538`** (SGLang) | **`+11.9%`** AR, **`+33.3%`** vLLM Edit, **`7.61x`** SGLang |
| `Cascade3-FP8` + `DFlash-2` & `Gemma-4-31B-NVFP4` | `204.0` Diffs / `861.6` `c=16` (Cascade3); Gemma TTFT `68.8 ms` | **`216.2`** Diffs / **`878.3`** `c=16`; Gemma **`57.3 ms`** TTFT | **`+6.0%`** Cascade3 Diffs, **`-16.7%`** Gemma TTFT (`3/3` `64K`) |

## Architecture

![Blackwell Turbo Inference Pipeline](assets/architecture_pipeline.png)

1. **Cold Prefill Fusion:** PTX 9.1 `nvfp4_embedding_gather` (`0.23 ms`) replaces full-vocab weight dequant; deterministic 3-CTA/SM `sm120_fp8_prefill_attn` covers all `52/52` SWA and Global layers; boot-autotuned `cuBLASLt` NVFP4 GEMMs hit `1,448 TFLOPS`; inter-layer norm + dynamic FP4 quantization fusions remove intermediate BF16 traffic.
2. **Swap-AB Decode:** Small-batch decode (`M = 1..128`) runs `W4A4`, `W4A8`, `W4A16`, and Split-K `FP8`/`INT8` Swap-AB kernels with `128 MB` L2 persistence and PTX 9.1 PDL (`griddepcontrol`), reaching `94.5%` to `98.6%` of physical GDDR7 streaming bandwidth (`1,422-1,484 GB/s`). Bit-exact zero-`tanhf` `logit_softcap_topk64` (`7.40x`) extracts top-64 logits before softcap.
3. **NVFP4 Split-KV Attention:** Keeps sliding-window layers in BF16 and stores global context in 4-bit NVFP4 with register dequant (`head_dim in {128, 256}`, `GQA 1..16`, RoPE and NoPE), expanding KV capacity `3.0x-3.56x` to fit up to `1M` context on `96 GB`.
4. **Speculative Verification:** Pre-captured GPU tree-mask verify graphs (`V=64`, `K=128`), CUDA 13.4+ `cudaGraphConditionalNode` loops (`17.0 us/round`), a C++20 `step_controller`, Zero Entropy (`ZE`) / opt-in Monotone Zero Entropy (`MZE`) stochastic verify, and snapshot-free `gdn_tree_verify` keep host overhead at `0.21 ms`.
5. **Escaped-View Suffix Arenas:** Indexes raw, JSON-escaped, and unified-diff prompt views asynchronously in C++20 during prefill (`0.85 us/step`), paired with GPU token recycling and `DFlash-2` trees or standalone on Qwen and Gemma models.

## Suffix Matching

![Escaped-View Suffix Matching](assets/shadow_suffix_mechanism.png)

Coding agents emit file edits inside JSON strings (`\n`, `\"`) or unified diffs (`+ `, `- `), shifting BPE token boundaries and cutting raw-prompt suffix match rates to `50.3%-53.5%`. Indexing four escaped shadow arenas (`json_escaped`, `diff_space`, `diff_minus`, `diff_plus`) asynchronously during prefill lifts exact next-token match rates to `93.1%-96.6%` across Qwen3, Llama-3, and SmolLM2 tokenizers.

<details>
<summary>Cold-L2 Kernel Microbenchmarks And Operator Reference (114 Native SM120a Ops)</summary>

Microbenchmarks flush L2 with a `256 MiB` read-only reduction against measured physical GDDR7 streaming ceilings (`1,504.8 GB/s` on RTX PRO 6000, `1,590.5 GB/s` on RTX 5090).

| Kernel | Hardware And Shape | Measured | Comparison | Precision |
| --- | --- | --- | --- | --- |
| `W4A4` Fused MLP (`sm120_nvfp4_swapab.cuh`) | RTX PRO 6000 (`188 SMs`), `H=6656, I=19968` | `157.7 us` (`1,422.2 GB/s = 94.5%`) | `1.80x` CUTLASS, `1.26x` CuTe-DSL | Bit-exact `down_proj` |
| `W4A4` Fused MLP (`sm120_nvfp4_swapab.cuh`) | RTX 5090 (`170 SMs`), `H=6656, I=19968` | `150.5 us` (`1,489.9 GB/s = 93.7%`) | Runtime `get_sm_count()` Split-K | `cos = 0.99949` |
| `W4A16` Swap-AB (`sm120_w4a16_swapab.cuh`) | RTX PRO 6000, `lm_head [202048, 6656]` | `509.9 us` (`1,484.2 GB/s = 98.6%`) | `2.46x` unfused Marlin | `cos = 0.999996` |
| `NVFP4` Split-KV (`sm120_nvfp4_nope_attn.cuh`) | RTX PRO 6000 (`124K`/`233K`, `D=128/256`) | `61.4-116.7 us` (`1,093-1,341 GB/s`) | `3.22x` FlashInfer BF16, `1.10x` XQA | `cos >= 0.999997` |
| `fused_add_rmsnorm_fp4` / `logit_softcap_topk64` | RTX PRO 6000 (`H=6656`, `V=202048`) | `260 us` / `223 us` | `7.57x` / `7.40x` PyTorch | Bit-exact top-64 |
| Native Suffix Matcher (`suffix_matcher.cpp`) | `64K`-`256K` prompts, 21-bit vocab | `0.58 ms` (`64K`) / `0.85 us/step` | `190x` seed vs Python | Bit-exact vs reference |

The wheel exports `114` native C++/CUDA operators under `torch.ops.blackwell_turbo.*` plus `10` Python composites (`124` total schemas), passing `442` GPU tests on Python 3.12 SGLang and `445` GPU tests on Python 3.14 Stock vLLM V1. Engineering details live in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/V03_FRONTIER_REPORT.md](docs/V03_FRONTIER_REPORT.md).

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
