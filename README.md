# blackwell-nvfp4

![blackwell-nvfp4 Hero Benchmarks](assets/hero_benchmark.png)

SM120a dense NVFP4 (`W4A4` / `W4A8` / `W4A16`) PTX kernels and hybrid speculative decoding for `1x` NVIDIA RTX PRO 6000 Blackwell (`96 GB`, `188 SMs`) and `1x` NVIDIA GeForce RTX 5090 (`32 GB`, `170 SMs`), shipped as a standalone `cp311-abi3` wheel with zero-overlay SGLang and vLLM plugins. MoE layers delegate to FlashInfer `b12x` / `sm12x_nvfp4`, which already saturate `78%-96%` of GDDR7 bandwidth on `sm_120a`.

## Quick Install And Usage

Requires `sm_120a` Blackwell hardware (`TP=1`), PyTorch `>= 2.10`, and CUDA `>= 12.8` (`>= 13.1` enables native PTX 9.1 `cvt.rn.bf16x2.e2m1x2`; earlier CUDA 13.0/12.8 builds use an automatic FP16 fallback).

```bash
# 1. Build and install standalone cp311-abi3 wheel (zero SGLang/TVM-FFI build deps)
pip install --no-build-isolation --no-deps .
blackwell-nvfp4 check

# 2. Direct PyTorch custom ops (CUDA-graph and torch.compile safe)
python3 -c "import torch, blackwell_nvfp4; print(blackwell_nvfp4.warmup(), torch.ops.blackwell_nvfp4.has_cuda_kernels())"

# 3. Zero-overlay Stock SGLang plugin (auto-discovered via sglang.srt.plugins)
BLACKWELL_NVFP4_ENABLE=1 python3 -m sglang.launch_server --model-path nvidia/Qwen3-32B-NVFP4

# 4. Zero-overlay Stock vLLM plugin (auto-discovered via vllm.general_plugins)
BLACKWELL_NVFP4_ENABLE=1 vllm serve nvidia/Qwen3-32B-NVFP4 --quantization blackwell_nvfp4

# 5. Full hybrid speculative stack (C++ suffix lookup + DFlash-2 tree + SM120a PTX)
./scripts/serve.sh start \
  --preset muse-turbo \
  --model meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
  --draft-model meta-models/Muse-Glimmer-1.5-30B-NVFP4-Assistant \
  --gpu 0 --port 8000

# Recompute all published numbers and regenerate the hero chart from raw JSONs
python3 scripts/verify_tables.py
python3 scripts/render_hero_chart.py
```

The single `cp311-abi3` wheel built on Python `3.12` + PyTorch `2.15/cu134` loads and dispatches directly inside stock `vllm/vllm-openai` on Python `3.14` + PyTorch `2.14/cu130` without rebuilding, delivering a `+29.9%` zero-overlay `Qwen3-32B-NVFP4` decode speedup (`49.5` vs `38.1 tok/s`).

## Five-Engine Benchmarks (`1x` RTX PRO 6000 Blackwell)

All five public engines running `Muse-Glimmer-1.5-30B` + `DFlash-2` (`temperature = 0.0`, identical prompts, `reasoning_effort = low` on code tasks, server-reported `usage` tokens, full saved text receipts in `benchmarks/results/`).

| Engine | Agentic Code Editing (200+ Line Rewrite) | Four-Task Edit Panel (Mean / Median) | New Code Generation (Single-File Mean / Median) | Full-Codebase Context (233K Tokens) | Verification Gate (EOS / AST / Echo) |
| --- | ---: | ---: | ---: | ---: | --- |
| **`blackwell-nvfp4`** | **`2,861.8 tok/s`** | **`1,129.7`** / **`648.4`** | **`460.8`** / `454.1` | **`200.4 tok/s`** (`33.7s` TTFT) | `p1` EOS+AST PASS; `4/4` F EOS+AST, `0` echo |
| `Meta muse-inference` (`0.1.0rc7`) | `893.5 tok/s` (`3.2x` slower) | `603.5` / `605.6` | `459.2` / `458.6` | `127.6 tok/s` (`40.2s` TTFT) | `p1` EOS+AST PASS; `4/4` F EOS+AST, `0` echo |
| `vLLM` (`0.36.0rc1`) | `825.0 tok/s` (`3.5x` slower) | `548.4` / `534.1` | `449.0` / **`460.6`** | `51.5 tok/s` (`37.3s` TTFT) | `p1` EOS+AST PASS; `4/4` F EOS+AST, `0` echo |
| `Stock SGLang` (`cutlass`) | `800.9 tok/s` (`3.6x` slower) | `536.5` / `539.2` | `394.1` / `375.7` | `198.9 tok/s` (`36.1s` TTFT) | `p1` EOS+AST PASS; `4/4` F EOS+AST, `0` echo |
| `llama.cpp` (`Q4_K` + `draft-dflash2`) | `609.9 tok/s` (`4.7x` slower) | `443.1` / `459.9` | `337.9` / `328.5` | `159.5 tok/s` (`73.4s` TTFT) | `p1` EOS+AST PASS; `4/4` F EOS+AST, `0` echo |

`blackwell-nvfp4` leads full-file editing by `3.2x-4.7x`, sits within `0.4%-2.6%` of `Meta muse-inference` and `vLLM` on single-file fresh code (`1.17x-1.36x` ahead of Stock SGLang and `llama.cpp`), and matches Stock SGLang within `0.7%` at `233K` while leading `llama.cpp`, Meta, and `vLLM` by `1.26x-3.89x`. Disqualified prompt-echo runs (`A_fresh_4k` and `S_sampling_temp07`) are excluded from all headlines and charts.

### Concurrent Batch Wall Time (`Muse-Glimmer-1.5`, `max_tokens = 256`)

Multi-stream comparisons report total batch wall time (`wall_s`, lower is better) so staggered chunked-prefill engines and synchronous-prefill engines are compared apples-to-apples.

| Power And Batch Cell | `blackwell-nvfp4` (`K=8`) | Stock SGLang | `vLLM 0.36` | `TRT-Edge 0.12` | Meta `muse-inference` | `llama.cpp` | End-To-End Wall Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `300 W`, `c=4` @ `3.8K` | **`3.05s`** (`335.2 e2e`) | `3.33s` | `3.20s` | `4.73s` | `4.80s` | `9.39s` | `1.05x` `vLLM`, `1.57x` Meta, `3.08x` `llama.cpp` |
| `300 W`, `c=16` @ `3.8K` | **`8.52s`** (`480.5 e2e`) | `9.84s` | `10.66s` | `10.66s` | `19.17s` | `23.22s` | `1.15x` SGLang, `1.25x` `vLLM`, `2.25x` Meta |
| `300 W`, `c=16` @ `29.2K` | **`56.69s`** (`72.2 e2e`) | - | `62.34s` | HTTP 413 | `74.96s` | `90.84s` | `1.10x` `vLLM`, `1.32x` Meta, `1.60x` `llama.cpp` |
| `600 W`, `c=16` @ `3.8K` | **`6.48s`** (`632.5 e2e`) | `7.41s` | `7.64s` | `8.38s` | `16.25s` | `24.42s` | `1.14x` SGLang, `1.18x` `vLLM`, `2.51x` Meta |
| `600 W`, `c=16` @ `29.2K` | **`42.23s`** (`97.0 e2e`) | - | `46.65s` | HTTP 413 | `57.31s` | - | `1.10x` `vLLM`, `1.36x` Meta |

## Kernel Bandwidth And Latency

All GPU microbenchmarks flush L2 with a `256 MiB` read-only reduction against measured physical read-only streaming peaks (`1,504.8 GB/s` on RTX PRO 6000, `1,590.5 GB/s` on RTX 5090).

| Component | Hardware And Shape | Measured Performance | Reference Comparison | Precision And Parity |
| --- | --- | --- | --- | --- |
| `W4A4` Fused MLP (`sm120_nvfp4_swapab.cuh`) | RTX PRO 6000 (`188 SMs`), `Muse-Glimmer` (`H=6656, I=19968`) | `157.7 us` (`1,422.2 GB/s = 94.5%`) @ `M=1`; `159.7 us` (`1,404.0 GB/s`) @ `M=16` | `1.80x` CUTLASS, `1.26x` CuTe-DSL | Bit-exact `down_proj` (`cos = 1.000000`, `max = 0.0`) |
| `W4A4` Fused MLP (`sm120_nvfp4_swapab.cuh`) | RTX PRO 6000, `Qwen3-32B` (`H=5120, I=25600`) / `Qwen3.8-27B` (`I=17408`) | `155.6 us` (`1,421.3 GB/s = 94.5%`) / `107.5 us` (`1,399.2 GB/s = 93.0%`) @ `M=1` | `1.69x-1.70x` CUTLASS, `1.18x-1.34x` CuTe-DSL | Bit-exact `down_proj` (`cos = 1.000000`, `max = 0.0`) |
| `W4A4` Fused MLP (`sm120_nvfp4_swapab.cuh`) | RTX 5090 (`170 SMs`), `Muse-Glimmer` (`H=6656, I=19968`) | `150.5 us` (`1,489.9 GB/s = 93.7%`) @ `M=1`; `154.6 us` (`1,450.5 GB/s = 91.2%`) @ `M=16` | Runtime `get_sm_count()` Split-K (`170 SMs`) | `cos = 0.99949` vs FlashInfer |
| `W4A16` Swap-AB (`sm120_w4a16_swapab.cuh`) | RTX PRO 6000, `lm_head [202048, 6656]` & fused `o_proj+norm+res [6656, 4096]` | `510.0 us` (`1,484.2 GB/s = 98.6%`) @ `M=1`; `18.4-22.5 us` fused `o_proj` (`M=1..32`) | `1.90x-2.46x` vs unfused Marlin `o_proj` (`35.8-55.3 us`) | Exact BF16 dequant (`cos = 0.999996`, `0` extra VRAM) |
| `W4A8` Dynamic `1x128` (`sm120_w4a8_gemm.cuh`) | RTX PRO 6000, `o_proj` (`M=48..128`) & `lm_head` (`M=64..1024`) | `30.7-36.9 us` `o_proj`; `899.2-9,697.3 us` `lm_head` (`496 TFLOPS` peak @ `M=1024` `600 W`) | `1.22x-1.39x` Marlin `o_proj`, `1.17x-1.69x` `lm_head`; default `f8f6f4` beats opt-in `mxf8f6f4` by `1.00x-1.06x` (dequant bound) | `cos = 0.99942`, `lm_head KL = 2.3e-4..6.0e-4` |
| Suffix Matcher & `K=64/128` Graphs (`suffix_matcher.cpp`, `muse_tree_graph_runner.py`) | 16K-64K prompts, 21-bit vocab (`<= 2,097,151`) | `0.081 us` pure C++ (ARM64) / `1.83 us` C-ABI (x86_64) / `4.15 us` pinned `torch.ops` (x86_64); `1.04-4.04 ms` 64K seed | `3.2x-6.4x` vs Python matcher; `100%` `K=64` (`28/28`) & `K=128` (`7/7`) CUDA graph hits | Bit-exact vs Python reference; `0` host syncs in replay |

## Multi-Model, Consumer RTX 5090, And Power/Quality Parity

| Target Or Gate | Hardware And Setup | Measured Result | Baseline Comparison | Verification Receipt |
| --- | --- | --- | --- | --- |
| `Qwen3-32B-NVFP4` (Zero-Overlay vLLM) | `1x` RTX PRO 6000, stock `vllm 0.36` (Py `3.14`, PyTorch `2.14/cu130`) | `49.5 tok/s` (`48.7-49.5`, EOS PASS) | `+29.9%` vs stock vLLM CUTLASS (`38.1 tok/s`) | Single `cp311-abi3` wheel; `torch.compile(dynamic=True)` bit-exact |
| `Qwen3-32B-NVFP4` (SGLang) | `1x` RTX PRO 6000 (`600 W`, `4K` / `30K`) | `65.9 tok/s` (`c=1 4K`), `56.7` (`30K`), `189.8 e2e` (`c=4`) | `+8.9%` vs `vLLM` (`60.5`), `+7.3%` vs SGLang CUTLASS (`61.4`) at `c=1 4K` | `12/12` `c=1` & `8/8` `c=8` first-token match (`KL = 2.6e-5 / 6.0e-6`) |
| `Qwen3.8-27B-NVFP4` + MTP | `1x` RTX PRO 6000 (`300 W` / `600 W`, `4K` / `30K`) | `146.6 tok/s` (`4K 300 W`), `124.0-129.4` (`30K`), `3.33s` wall (`c=4 600 W`) | `1.88x-2.09x` vs `vLLM` at `30K` (`61.9-65.9 tok/s`) | `12/12` `c=1` & `8/8` `c=8` first-token match (`KL = 1.0e-5 / 1.4e-5`) |
| `Muse-Glimmer-1.5` On RTX 5090 | `1x` RTX 5090 (`32 GB`, `170 SMs`, `T4B=0` default) | `1,781.3 tok/s` `p1` (`1,816.1` `T4B=1`); `720.4` mean Panel L | `2.14x-2.18x` vs Stock SGLang `p1` (`833.4 tok/s`) | `rtx5090_muse_turbo_clean.json`, `/v1/responses` PASS (`leaked_atem=False`) |
| `300 W` Max-Q Deterministic Parity | `1x` RTX PRO 6000 (`300 W` vs `600 W`, `muse-turbo`) | `2,599.5 tok/s` `p1` (`1,017.6` mean Panel L), `193.7 tok/s` @ `233K` | `4/4` bit-identical SHA256 on `B_edit_panel` and `4/4` on `L_edit_panel_low` | `hybrid_spec/turbo_v32_k512_300w.json` |
| Long-Context Recall And Tool Calling | `1x` RTX PRO 6000, `Muse-Glimmer-1.5` (`230K` context) | `3/3` needles (`229,947` tok in `48.33s`); `/v1/responses` PASS | `12/12` `c=1` & `8/8` `c=8` first-token match (`KL = 2.5e-5 / 2.3e-5`) | `full_stack_300w_k16_quality_230k.json`, `logit_parity_summary.json` |

*Note: On non-speculative `Qwen3-32B`, `vLLM` remains faster at `c=8..64` due to SGLang's attention backend; `blackwell-nvfp4` leads `c=1..4`.*

## Operator Reference (`torch.ops.blackwell_nvfp4.*`) And Constraints

All 27 core operators (plus `vllm_w4a4_linear` when `blackwell_nvfp4.integrations.vllm` is loaded) carry `@torch.library.register_fake` implementations and pass `torch.library.opcheck` (`28/28` pytest on `sm_120a`).

| Operator Group (Count) | Registered Op Names | Source Files | Precision And Shape Constraints |
| --- | --- | --- | --- |
| Lifecycle (2) | `has_cuda_kernels`, `init_carveouts` | `csrc/bindings/register_ops.cpp`, `csrc/common/sm120_common.cuh` | Call `blackwell_nvfp4.warmup()` once before CUDA graph capture (`sm_120a`). |
| `W4A4` Low-Level (6) | `fused_rmsnorm_fp4_quant`, `bf16_to_fp4_quant`, `fused_gate_up_swiglu_fp4`, `w4a4_gemm`, `w4a4_gemm_res`, `w4a4_gemm_postnorm_res` | `csrc/kernels/sm120_nvfp4_swapab.cuh`, `csrc/bindings/w4a4_ops.cu` | `1 <= M <= 64`, `N % 64 == 0`, `K % 256 == 0`, `H <= 8192`; ModelOpt 128x4 swizzled scales. |
| `W4A8` Low-Level (2) | `quant_bf16_to_fp8_1x128`, `w4a8_gemm_1x128` | `csrc/kernels/sm120_w4a8_gemm.cuh`, `csrc/bindings/w4a8_ops.cu` | `K % 128 == 0`, `N % 64 == 0`; raw row-major NVFP4 weights; `use_mxf8=False` default. |
| `W4A16` Low-Level (2) | `w4a16_gemm`, `w4a16_gemm_postnorm_res` | `csrc/kernels/sm120_w4a16_swapab.cuh`, `csrc/bindings/w4a16_ops.cu` | `1 <= M <= 32`, `N % 64 == 0`, `K % 128 == 0`, `N <= 8192` for postnorm; raw row-major NVFP4 weights. |
| Speculative Tree (1) | `extract_dflash_tree` | `csrc/kernels/sm120_dflash_tree.cuh`, `csrc/bindings/spec_tree_ops.cu` | 1-CTA GPU best-first tree extraction (`float`, `bf16`, `fp16`), zero runtime `load_inline`. |
| Suffix Store (8) | `suffix_store_{create,destroy,erase,seed,append,record_outcome,match_batch,sync_and_match_batch}` | `csrc/cpu/suffix_matcher.{hpp,cpp}` | CPU pinned int64/int32 tensors; 21-bit packed 3-grams (`vocab <= 2,097,151`). |
| Functional Composites (6 + 1 vLLM) | `w4a4_linear`, `w4a4_mlp_prenorm`, `w4a4_mlp_postnorm`, `w4a8_linear`, `w4a16_linear`, `w4a16_linear_postnorm_res`, `vllm_w4a4_linear` | `python/blackwell_nvfp4/ops/*.py`, `integrations/vllm/linear_kernel.py` | Pre-allocated static workspace pools (`workspace.py`); `torch.compile(dynamic=True)` safe. |

## Repository Layout

```text
blackwell-nvfp4/
├── pyproject.toml, CMakeLists.txt, cmake/    # scikit-build-core + CMake/Ninja cp311-abi3 build (sm_120a, C++20/CUDA20)
├── csrc/
│   ├── common/, kernels/, bindings/          # Standalone SM120a CUDA/PTX kernels and PyTorch op bindings
│   └── cpu/suffix_matcher.{hpp,cpp}          # Native C++ suffix matcher
├── python/blackwell_nvfp4/                   # Package API, FakeTensor impls, CLI, SGLang and vLLM plugins
├── sglang_overlays/python/                   # Full SGLang hybrid speculative stack
├── scripts/                                  # serve.sh, verify_tables.py, render_hero_chart.py
├── benchmarks/                               # Benchmark runners and 68 raw JSON receipts in results/
├── tests/                                    # opcheck, CUDA graph, numerical parity, and suffix tests
└── docs/ARCHITECTURE.md                      # Kernel design, hardware ceilings, and memory layouts
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
