# blackwell-nvfp4

![blackwell-nvfp4 Benchmarks](assets/hero_benchmark.png)

Custom CUDA/PTX kernels and speculative decoding for running NVFP4 LLMs faster on single-GPU NVIDIA Blackwell cards (`1x` RTX PRO 6000 `96 GB` and `1x` RTX 5090 `32 GB`). Ships as a standalone `cp311-abi3` Python wheel with zero-patch plugins for Stock SGLang and Stock vLLM, plus a ready-to-run Docker image (`ghcr.io/qazi0/blackwell-nvfp4:latest`) for `Muse-Glimmer-1.5`.

MoE layers delegate to FlashInfer `b12x` / `sm12x_nvfp4`, which already reach `78%` to `96%` of GDDR7 bandwidth on `sm_120a`.

## Quick Start

Requires an `sm_120a` Blackwell GPU (`TP=1`), PyTorch `>= 2.10`, and CUDA `>= 12.8` (`>= 13.1` enables native PTX 9.1 `cvt.rn.bf16x2.e2m1x2`; earlier CUDA builds fall back to FP16 automatically).

```bash
# Option A: Pull the prebuilt Docker image (wheel, SM120a kernels, and SGLang overlays pre-installed)
docker pull ghcr.io/qazi0/blackwell-nvfp4:latest
./scripts/serve.sh start \
  --preset muse-turbo \
  --model meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
  --draft-model meta-models/Muse-Glimmer-1.5-30B-NVFP4-Assistant \
  --gpu 0 --port 8000

# Option B: Install the standalone cp311-abi3 wheel into Stock SGLang or Stock vLLM (zero runtime JIT)
pip install --no-deps https://github.com/qazi0/blackwell-nvfp4/releases/download/v0.3.0/blackwell_nvfp4-0.3.0-cp311-abi3-linux_x86_64.whl
# Or build from source on sm_120a:
# pip wheel --no-build-isolation --no-deps -w dist . && pip install --no-deps dist/blackwell_nvfp4-*.whl
blackwell-nvfp4 check
```

Run directly with Stock SGLang or Stock vLLM (zero model-code patches):

```bash
# Stock SGLang plugin (auto-discovered via sglang.srt.plugins)
# Add --speculative-algorithm NGRAM for 256K suffix editing, or --kv-cache-dtype nvfp4 for 3.2x-3.5x KV capacity
BLACKWELL_NVFP4_ENABLE=1 python3 -m sglang.launch_server \
  --model-path nvidia/Qwen3-32B-NVFP4 --fp4-gemm-backend flashinfer_cutedsl

# Stock vLLM plugin (auto-discovered via vllm.general_plugins, keeps vllm-rs Rust frontend)
BLACKWELL_NVFP4_ENABLE=1 vllm serve AxionML/Qwen3.5-9B-NVFP4

# Stock vLLM + calibrated GPU suffix decoding (zero draft model)
BLACKWELL_NVFP4_ENABLE=1 vllm serve nvidia/Qwen3-32B-NVFP4 \
  --speculative-config '{"method":"blackwell_suffix","num_speculative_tokens":63}'
```

Point any OpenAI-compatible client straight at `http://127.0.0.1:8000/v1`:

```bash
OPENAI_BASE_URL=http://127.0.0.1:8000/v1 OPENAI_API_KEY=local codex
```

## Benchmarks (`1x` RTX PRO 6000 Blackwell)

![blackwell-nvfp4 Multi-Model Gains And Kernel Speedups](assets/v03_multimodel_matrix.png)

All numbers below are measured on `1x` RTX PRO 6000 Blackwell SE (`600 W` and `300 W`, plus `1x` RTX 5090 `32 GB`), `cached=0` cold prefill, server-reported `usage` tokens, using the standalone `6.2 MB` `cp311-abi3` wheel (`114` native C++/CUDA ops + `10` Python composites, `0` nvcc warnings, `442` passed on `py3.12` SGLang and `445` passed on `py3.14` Stock vLLM V1). Raw JSON logs and CUPTI waterfalls live in `benchmarks/results/` and [docs/V03_FRONTIER_REPORT.md](docs/V03_FRONTIER_REPORT.md).

| Benchmark (`1x` RTX PRO 6000 Blackwell, `600 W`) | Official Engines | `blackwell-nvfp4` | Speedup And Verification |
| :--- | ---: | ---: | :--- |
| `Muse-Glimmer-1.5` Full-File Rewrite (`p1`) | `800.9` (SGLang) / `893.5` (Meta) / `825.0` (vLLM) / `609.9` (`llama.cpp`) | **`3,588.28 tok/s`** (`1,374.48` Panel L mean; **`2,935.54`** @ `300 W`) | **`4.48x`** SGLang, **`4.02x`** Meta, **`4.35x`** vLLM, **`5.88x`** `llama.cpp` |
| `Muse-Glimmer-1.5` Coding Diffs (`7/7` `JSON`/`SR`/`Patch`) | `621.8` (SGLang) / `622.4` (Meta) / `487.6` (vLLM) | **`1,633.20 tok/s`** (`1,763` JSON, `903` Patch, `1.91s` `32K` TTFT) | **`2.63x`** SGLang, **`2.62x`** Meta, **`3.35x`** vLLM (`7/7` strict valid) |
| `Muse-Glimmer-1.5` Fresh Code (`Panel F`, `T=0.0`) | `394.1` (SGLang) / `459.2` (Meta) / `449.0` (vLLM) / `337.9` (`llama.cpp`) | **`551.58 tok/s`** (**`500.10`** @ `300 W`, beats all `600 W` engines) | **`+40.0%`** SGLang, **`+20.1%`** Meta, **`+22.8%`** vLLM (`4/4` EOS, `20/20` SHA) |
| `Muse-Glimmer-1.5` Stochastic (`T=1.0`, lossless `ZE`) | `358.74` (unoptimized `T=1.0`) | **`460.93 tok/s`** (`B=16`) / **`502.80`** (`B=24`) / **`535.61`** (`MZE`) | **`+28.5%`** to **`+40.2%`** lossless (`4/4` EOS) |
| `Muse-Glimmer-1.5` `29K` Cold Prefill (`cached=0`) | `2.8845 s` (previous baseline) | **`1.5370 s`** (`18,808 tok/s` `K=8`) / **`1.5416 s`** (`turbo`) | **`-46.7%`** TTFT (`99.86%` GPU busy, `52/52` FP8 prefill, `3/3` NIAH) |
| `Muse-Glimmer-1.5` Batched (`c=16 @ 3.8K`, `K=8`) | `7.41s` (SGLang) / `7.64s` (vLLM) / `8.38s` (TRT-Edge) / `16.25s` (Meta) | **`5.276 s`** (`776.3` agg e2e) / **`6.875 s`** (`300 W`) | **`1.40x`** SGLang, **`1.45x`** vLLM, **`3.08x`** Meta (`0.4%` prefix) |
| `Muse-Glimmer-1.5` `45`-Agent Fleet (`135` turns, `T=1.0`) | `127.94 tpm` (`600 W`) / `96.31 tpm` (`300 W`) | **`198.01 tpm`** (`275.6ms` warm p50) / **`146.69 tpm`** (`300 W`) | **`+54.8%`** (`600 W`) / **`+52.3%`** (`300 W`), `100%` valid tools |
| `Muse-Glimmer-1.5` `233K` Context (`NVFP4` Global KV) | `36.1s` TTFT / `198.9` (SGLang) / `127.6` (Meta) / `51.5` (vLLM) | **`28.36 s`** (`230.4K`), **`342.11 tok/s`** (`225.2` / `30.46s` @ `226.2K`) | **`4.38x`** vLLM, **`1.76x`** Meta, **`-33.6%`** attn (`Kernel 3B`), `3/3` NIAH |
| `Qwen3.8-27B-NVFP4` `64K` / `126K` (Zero Overlays) | SGLang `64K` MTP `142.6` / `126K` AR `51.9` / `126K` MTP `114.8` / vLLM `26.1` | **`169.93`** (`64K`) / **`65.3`** (`NV4`) / **`119.5`** (`MTP`) / **`30.0`** (vLLM) | **`+19.2%`** `64K`, **`+25.8%`** (`3.04x` KV), **`+15.1%`** vLLM (`3/3` NIAH) |
| `Qwen3-32B-NVFP4` `124K` & SGLang / vLLM (Zero Overlays) | `124K`: `26.6` BF16 / `35.9` FP8 / `42.9` XQA; vLLM `60.03` / SGLang `64.00` | **`47.41`** (`124K`, `2.90x` KV); vLLM **`66.11`** (`-29.4%` TTFT); SGLang **`66.93`** (`88.08` `NGRAM`) | **`+78.0%`** BF16, **`+10.5%`** XQA, **`+10.1%`** vLLM, **`+37.8%`** `NGRAM` edits |
| `Qwen3.5-9B-NVFP4` (Zero Overlays, Stock vLLM + SGLang) | vLLM `175.3` AR / `2,327.6` Suffix; SGLang `198.4` AR / `333.7` NGRAM | vLLM **`196.1`** (`+11.9%`) / **`3,103.4`** (`p1`); SGLang **`201.9`** / **`2,538.2`** (`p1`) | **`+33.3%`** vLLM MRV2, **`7.61x`** SGLang NGRAM, `vllm-rs` TTFT **`-7.6%`** |
| `cascade3-fp8-shardio` + `dflash2` (FP8 MoE, Zero Overlays) | `189.71` `t0` / `203.97` `diffs` / `861.64` `batch_c16` (Stock) | **`197.47`** / **`216.24`** / **`878.27`** (`4/4` beat Stock) | **`+4.1%`** `t0`, **`+6.0%`** `diffs`, **`+1.9%`** `batch_c16` (`0` warnings) |
| `Muse-Glimmer-1.5` On `1x` RTX 5090 (`32 GB`, `170 SMs`) | `833.4 tok/s` `p1` (Stock SGLang) | **`1,781.3 tok/s`** `p1` (`1,816.1` `T4B=1`), `720.4` Panel L mean | **`2.14x`-`2.18x`** Stock SGLang, `93.7%` GDDR7 bandwidth (`1,489.9 GB/s`) |

## How It Works And Fused Kernel Architecture

![blackwell-nvfp4 Fused Kernel And Speculative Architecture](assets/architecture_pipeline.png)

Five kernel and runtime layers target distinct bottlenecks on single-GPU Blackwell (`sm_120a`) serving:

1. **Cold Prefill Fusion:** PTX 9.1 `nvfp4_embedding_gather` replaces full-vocab weight dequant (`0.23 ms` vs `300 ms` / `4.4 GB`); 3-CTA/SM deterministic `sm120_fp8_prefill_attn` covers all `52/52` SWA + Global layers with zero-atomic 2-stage KV stats; boot-time `cuBLASLt` prewarming caches `74` NVFP4 GEMM entries (`1,448 TFLOPS`, `0` live stalls); and inter-layer `PostNorm + ResAdd + RMSNorm + DynFP4`, `SigmoidMul + DynFP4`, and `SwiGLU -> 128x4` fusions remove intermediate BF16 round-trips.
2. **Swap-AB Decode And Epilogue Fusion:** Small-batch decode (`M = 1..128`) uses SM120a PTX `W4A4` (`T4A`), `W4A8` (`T4B`), `W4A16` (`T4C`), and wave-exact Split-K `FP8`/`INT8` Swap-AB kernels that fuse `RMSNorm`, `SwiGLU`, and residual adds directly into matrix epilogues with `128 MB` L2 persistence and PTX 9.1 PDL (`griddepcontrol`), reaching `93%` to `98.6%` of GDDR7 bandwidth. Bit-exact zero-`tanhf` `logit_softcap_topk64` (`7.40x`) extracts top-64 logits before softcap.
3. **NVFP4 Split-KV Attention (`Kernel 3B`):** Keeps sliding-window layers in BF16 and stores global KV in 4-bit NVFP4 with on-the-fly BF16 register dequant (`head_dim in {128, 256}`, `GQA 1..16`, RoPE and NoPE) plus NVFP4 QK scoring (`-33.6%` live `233K` attention, `3.2x` to `3.56x` KV capacity fitting `1M` context on `96 GB`).
4. **Zero-Bubble Speculative Verification:** Direct GPU tree-mask verify cuts host prep `10.8x` (`0.864 -> 0.080 ms`, `host_bubble = 0.208 ms`); CUDA 13.4+ `cudaGraphConditionalNode` (`17.04 us/round`) and the C++20 `step_controller` remove Python loop stalls; lossless Zero Entropy (`ZE`, `beta=0.25`) and opt-in Monotone Zero Entropy (`MZE`, `arXiv:2612.25280`) accelerate stochastic (`T=1.0`) tree verify; snapshot-free `gdn_tree_verify` supports hybrid linear-attention models inside CUDA graphs.
5. **Escaped-View 256K Suffix Arenas And Token Recycling:** Pre-indexes raw, JSON-escaped, and unified-diff prompt views up to 256K tokens (`0.85 us/step`), paired with a `< 2 MB` GPU `TokenRecyclingTable` and `DFlash-2` tree proposals, or standalone with zero draft model on dense Qwen and Gemma models.

## Escaped-View Suffix Matching

![Escaped-View Suffix Matching For JSON And Diff Edits](assets/shadow_suffix_mechanism.png)

Standard n-gram and suffix speculators match generated tokens against the raw prompt. Inside coding agents, code is wrapped in JSON strings (`\n`, `\"`) or unified diffs (`+ `, `- `), which shifts BPE token boundaries and drops exact next-token match rate to `50.3%`-`53.5%`. During prefill, `blackwell-nvfp4` asynchronously indexes four escaped views (`json_escaped`, `diff_space`, `diff_minus`, `diff_plus`) into isolated native lookup arenas (`0.85 us/step`), lifting exact next-token match rate to `93.1%`-`96.6%` across Qwen3, Llama-3, and SmolLM2 tokenizers.

<details>
<summary>Cold-L2 Kernel Microbenchmarks &amp; Long-Context Charts</summary>

![Long-Context NVFP4 KV And Suffix Benchmarks](assets/long_context_benchmark.png)

All microbenchmarks flush L2 with a `256 MiB` read-only reduction against measured physical GDDR7 streaming peaks (`1,504.8 GB/s` on RTX PRO 6000, `1,590.5 GB/s` on RTX 5090).

| Kernel | Hardware And Shape | Measured | Baseline Comparison | Precision |
| --- | --- | --- | --- | --- |
| `W4A4` Fused MLP (`sm120_nvfp4_swapab.cuh`) | RTX PRO 6000 (`188 SMs`), `H=6656, I=19968` | `157.7 us` (`1,422.2 GB/s = 94.5%`) @ `M=1` | `1.80x` CUTLASS, `1.26x` CuTe-DSL | Bit-exact `down_proj` (`cos = 1.0`) |
| `W4A4` Fused MLP (`sm120_nvfp4_swapab.cuh`) | RTX 5090 (`170 SMs`), `H=6656, I=19968` | `150.5 us` (`1,489.9 GB/s = 93.7%`) @ `M=1` | Runtime `get_sm_count()` Split-K | `cos = 0.99949` |
| `W4A16` Swap-AB (`sm120_w4a16_swapab.cuh`) | RTX PRO 6000, `lm_head [202048, 6656]` & fused `o_proj` | `509.9 us` (`1,484.2 GB/s = 98.6%`); `18.4-22.5 us` `o_proj` | `1.90x-2.46x` unfused Marlin | `cos = 0.999996`, `0` extra VRAM |
| `W4A8` Dynamic `1x128` (`sm120_w4a8_gemm.cuh`) | RTX PRO 6000 (`300 W`), `lm_head` `M=64..1024` | `284.0 TFLOPS` @ `M=1024` (`345.9` max) | `1.17x-1.69x` Marlin | `cos = 0.99942`, `KL <= 6e-4` |
| `NVFP4` Split-KV Attention (`sm120_nvfp4_nope_attn.cuh`) | RTX PRO 6000 (`131K`/`233K`, `D=128/256`, `GQA=4..16`) | `61.4-116.7 us` @ `q=1` (`1,093-1,341 GB/s`) | `2.80x-3.22x` FlashInfer BF16, `1.04x-1.10x` XQA | `cos >= 0.999997`, `max_err <= 1.5e-5` |
| `fused_add_rmsnorm_fp4` / `logit_softcap_topk64` | RTX PRO 6000 (`H=6656`, `V=202048`) | `260 us` / `223 us` | `7.57x` / `7.40x` PyTorch | Bit-exact top-64 |
| Native Suffix Matcher (`suffix_matcher.cpp`) | `64K`-`256K` prompts, 21-bit vocab | `0.58 ms` (`64K`) / `2.09 ms` (`256K`) seed, `0.85 us/step` | `190x` seed vs Python | Bit-exact vs reference |

</details>

<details>
<summary>Operator Reference (114 Native C++/CUDA Ops + 10 Python Composites = 124 Schemas)</summary>

| Operator Group | Key Registered Ops | Source Files | Precision And Shape Constraints |
| --- | --- | --- | --- |
| Prefill & `cuBLASLt` NVFP4 | `cublaslt_nvfp4_gemm`, `cublaslt_nvfp4_prewarm_shapes`, `nvfp4_embedding_gather`, `swiglu_to_nvfp4_swizzled`, `fused_postnorm_add_rmsnorm_dyn_fp4_quant`, `fused_sigmoid_mul_dyn_fp4_quant`, `fused_add_rmsnorm_fp4_quant` | `csrc/bindings/cublaslt_nvfp4.cu`, `csrc/kernels/sm120_prefill_fusion.cuh` | Arbitrary `M >= 1`, `K % 64 == 0`, 128x4 swizzled UE4M3 scales, 16B/8B alignment enforced, FakeTensor-safe wrappers. |
| FP8 Prefill & NVFP4 Split-KV Attention | `fp8_prefill_attn`, `nvfp4_nope_attn`, `nvfp4_qk_attn`, `bf16_swa_attn`, `cascade_shared_prefix_attn`, `bf16_cascade_shared_prefix_attn` | `csrc/kernels/sm120_fp8_prefill_attn.cuh`, `csrc/kernels/sm120_nvfp4_nope_attn.cuh`, `csrc/bindings/nvfp4_attn_ops.cu` | 3-CTA/SM deterministic FP8 prefill (`52/52` SWA + Global); exact BF16 dequant Split-KV & `Kernel 3B` NVFP4 QK (`D in {128, 256}`, `GQA 1..16`, RoPE/NoPE). |
| `W4A4` / `W4A8` / `W4A16` / `FP8` / `INT8` Swap-AB | `w4a4_gemm*`, `fused_gate_up_swiglu_fp4`, `w4a8_gemm_1x128`, `w4a16_gemm*`, `fp8_swapab_gemm`, `int8_swapab_gemm`, `teal_sparse_w4a4_gemm` | `csrc/kernels/sm120_{nvfp4,w4a16,fp8,int8}_swapab.cuh`, `csrc/bindings/{w4a4,w4a8,w4a16,fp8,int8}_ops.cu` | `1 <= M <= 128` (`W4A4`), `1 <= M <= 64` (`W4A16`), wave-exact Split-K FP8/INT8, stream-isolated capture scratch pools. |
| Logits & Speculative Tree / Sampling | `logit_softcap_topk64`, `extract_dflash_tree`, `ze_tree_verify`, `mze_tree_verify`, `gdn_tree_verify`, `gdn_tree_commit`, `ec_screen_lmhead` | `csrc/kernels/sm120_{vocab_topk,dflash_tree,ze_verify,gdn_tree,screened_lmhead}.cuh` | Bit-exact zero-`tanhf` softcap top-64; lossless `ZE` (`beta=0.25`) & opt-in `MZE`; snapshot-free `GDN` tree verify; opt-in `CSV-Decode`. |
| Conditional Graphs, Suffix & Recycling | `CondWhileRunner`, `step_controller_*`, `suffix_store_*`, `token_recycling_*` | `csrc/bindings/cond_graph_ops.cu`, `csrc/cpu/{step_controller,suffix_matcher}.{hpp,cpp}`, `csrc/bindings/token_recycling_ops.cu` | CUDA 13.4+ `cudaGraphConditionalNode` (`17.04 us/round`); signed `int32`/`__int128`-checked C++20 controller; 256K 3-tier escaped arenas; `< 2 MB` GPU recycling table. |
| Runtime Plugins & Composites | `w4a4_{linear,mlp_*}`, `w4a8_linear`, `w4a16_*`, `vllm_w4a4_*`, `vllm_w4a16_linear` | `python/blackwell_nvfp4/ops/*.py`, `python/blackwell_nvfp4/integrations/{sglang,vllm}/` | Zero-overlay auto-discovery via `sglang.srt.plugins` and `vllm.general_plugins` (`vllm-rs` intact); `torch.compile(dynamic=True)` safe. |

</details>

## Repository Layout

```text
blackwell-nvfp4/
├── Dockerfile, pyproject.toml, CMakeLists.txt # cp311-abi3 wheel & container build (sm_120a)
├── csrc/
│   ├── common/, kernels/, bindings/           # 15 C++/CUDA TUs registering 114 native SM120a ops
│   └── cpu/{suffix_matcher,step_controller}.* # Native 256K escaped suffix matcher & C++20 step controller
├── python/blackwell_nvfp4/                    # Package API, FakeTensor impls, CLI, SGLang & vLLM plugins
├── sglang_overlays/python/                    # Muse-Glimmer hybrid speculative, FP8 prefill & NVFP4 KV stack
├── scripts/                                   # serve.sh, install_overlays.sh, microbench/
├── benchmarks/                                # Benchmark runners & raw JSON receipts in results/
├── tests/                                     # opcheck, CUDA graph, FakeTensor, parity, attention & suffix tests
└── docs/{ARCHITECTURE,V03_FRONTIER_REPORT}.md # Kernel design, hardware ceilings & detailed benchmark report
```

## License

MIT + NO CLAUDE License (`MITNC-1.0`, `LicenseRef-MITNC-1.0`). See [LICENSE](LICENSE).
