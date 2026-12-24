# blackwell-nvfp4

![blackwell-nvfp4 Benchmarks](assets/hero_benchmark.png)

Custom CUDA/PTX kernels and speculative decoding for running NVFP4 LLMs faster on single-GPU NVIDIA Blackwell cards (`1x` RTX PRO 6000 `96 GB` and `1x` RTX 5090 `32 GB`). Ships as a standalone `cp311-abi3` Python wheel with zero-patch plugins for Stock SGLang and Stock vLLM, plus a ready-to-run Docker image for `Muse-Glimmer-1.5`.

MoE layers delegate to FlashInfer `b12x` / `sm12x_nvfp4`, which already reach `78%` to `96%` of GDDR7 bandwidth on `sm_120a`.

## Quick Start

Requires an `sm_120a` Blackwell GPU (`TP=1`), PyTorch `>= 2.10`, and CUDA `>= 12.8` (`>= 13.1` enables native PTX 9.1 `cvt.rn.bf16x2.e2m1x2`; earlier CUDA builds fall back to FP16 automatically).

```bash
# Option A: Build and install the standalone cp311-abi3 wheel from source (sm_120a, zero runtime JIT)
pip wheel --no-build-isolation --no-deps -w dist .
pip install --no-deps dist/blackwell_nvfp4-*.whl
blackwell-nvfp4 check

# Option B: Launch the full Muse-Glimmer-1.5 stack using the base SGLang container + built wheel
docker pull ghcr.io/qazi0/blackwell-nvfp4:0.2.0
./scripts/serve.sh start \
  --preset muse-turbo \
  --wheel dist/blackwell_nvfp4-*.whl \
  --model meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
  --draft-model meta-models/Muse-Glimmer-1.5-30B-NVFP4-Assistant \
  --gpu 0 --port 8000
```

Run directly with Stock SGLang, Stock vLLM, or the full `Muse-Glimmer-1.5` stack:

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

# Full Muse-Glimmer-1.5 hybrid speculative stack (Stage-0 suffix + DFlash-2 tree + SM120a kernels)
./scripts/serve.sh start \
  --preset muse-turbo \
  --wheel dist/blackwell_nvfp4-*.whl \
  --model meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
  --draft-model meta-models/Muse-Glimmer-1.5-30B-NVFP4-Assistant \
  --gpu 0 --port 8000
```

Point any OpenAI-compatible coding agent or SDK straight at `http://127.0.0.1:8000/v1`:

```bash
OPENAI_BASE_URL=http://127.0.0.1:8000/v1 OPENAI_API_KEY=local codex
```

Recompute every published number and regenerate the benchmark figures directly from committed raw JSON receipts:

```bash
python3 scripts/verify_tables.py
python3 scripts/verify_v03_tables.py
python3 scripts/render_hero_chart.py
```

## What Is New In v0.3.0

![blackwell-nvfp4 v0.3.0 Multi-Model Gains And Kernel Speedups](assets/v03_multimodel_matrix.png)

`v0.3.0` ships as a standalone `cp311-abi3` wheel (`6.2 MB`, `114` native `blackwell_nvfp4::*` C++/CUDA schemas + `10` Python composites = `124` total dispatch schemas, `0` nvcc warnings, certified with `0` failures across `py3.12` SGLang `442 passed` and `py3.14` Stock vLLM V1 `445 passed` with zero rebuild) featuring 3-CTA/SM deterministic `sm120_fp8_prefill_attn` (`52/52` SWA + Global layers, `99.86%` GPU busy on `29K` cold prefill), zero-alloc PTX 9.1 `nvfp4_embedding_gather` (`0.229 ms`), native `cuBLASLt` NVFP4 prefill (`1,448.0 TFLOPS`, `74` boot-time autotune entries, `0` live stalls), `7.57x` arbitrary-`M` `fused_add_rmsnorm_fp4_quant`, `7.40x` bit-exact zero-`tanhf` `logit_softcap_topk64`, direct GPU tree-mask verify (`prep` `0.864 -> 0.080 ms`, `host_bubble = 0.208 ms`), CUDA 13.4+ `cudaGraphConditionalNode` (`17.04 us/round`) + C++20 `step_controller`, lossless Zero Entropy (`ZE`) and opt-in Monotone Zero Entropy (`MZE`, `arXiv:2612.25280`) tree verification, `Kernel 3B` NVFP4 QK attention (`-33.6%` live `233K` attention), wave-exact Split-K FP8/INT8 Swap-AB (`4/4` wins on `cascade3-fp8` including `batch_c16`), snapshot-free `GDN` tree verification, `< 2 MB` GPU `TokenRecyclingTable`, and 3-tier `AgSpec` suffix arenas. Full receipts, CUPTI waterfalls, and caveats live in [docs/V03_FRONTIER_REPORT.md](docs/V03_FRONTIER_REPORT.md) (`benchmarks/results/v03/`).

| Benchmark (`1x` RTX PRO 6000 Blackwell SE, `600 W`) | Baseline (`v0.2.0` Phase 0 / Official Engines) | `blackwell-nvfp4 v0.3.0` | Speedup And Gate |
| :--- | ---: | ---: | :--- |
| `Muse-Glimmer-1.5` `29K` Cold NIAH (`cached=0`) | `2.8845 s` (`v0.2.0`) | **`1.5370 s`** (`18,808 tok/s` `K=8`) / **`1.5416 s`** (`turbo`) | **`-46.7%`** TTFT (`99.86%` GPU busy, `52/52` FP8 prefill, `3/3` NIAH) |
| `Muse-Glimmer-1.5` `Panel F` (`T=0.0`, mean tok/s) | `451.80` (`v0.2.0`) / `394.1` (SGLang) / `459.2` (Meta) / `449.0` (vLLM) | **`551.58 tok/s`** (**`500.10`** @ `300 W`) | **`+22.1%`** vs `v0.2.0`, **`+40.0%`** vs Stock SGLang (`4/4` EOS, `20/20` SHA) |
| `Muse-Glimmer-1.5` `Panel L` `p1_verbatim_bugfix` | `1,840.18` (`v0.2.0`) / `800.9` (SGLang) / `893.5` (Meta) / `825.0` (vLLM) | **`3,588.28 tok/s`** (`1,374.48` mean; **`2,935.54`** @ `300 W`) | **`+95.0%`** vs `v0.2.0`, **`4.48x`** Stock SGLang, **`4.02x`** Meta |
| `Muse-Glimmer-1.5` `Panel F_stoch` (`T=1.0`, lossless `ZE`) | `358.74` (`v0.2.0`) | **`460.93 tok/s`** (`B=16`) / **`502.80`** (`B=24`) | **`+28.5%`** (`+40.2%` `B=24`) vs `v0.2.0`; opt-in `MZE` **`535.61 tok/s`** |
| `Muse-Glimmer-1.5` Strict `7/7` Diffs (`JSON`/`SR`/`Patch`) | `1,338.77` (`v0.2.0`) / `621.8` (SGLang) / `622.4` (Meta) / `487.6` (vLLM) | **`1,633.20 tok/s`** (`1,763` JSON, `903` Patch, `1.91s` `32K` TTFT) | **`+22.0%`** `v0.2.0`, **`2.63x`** SGLang, **`2.62x`** Meta, **`3.35x`** vLLM (`7/7` valid) |
| `Muse-Glimmer-1.5` `agents_89` (`45x3`, `T=1.0`, `K=8`) | `127.94 tpm` (`v0.2.0` `600 W`) / `96.31 tpm` (`300 W`) | **`198.01 tpm`** (`275.6ms` warm p50) / **`146.69 tpm`** (`300 W`) | **`+54.8%`** (`600 W`) / **`+52.3%`** (`300 W`), `100%` valid tools |
| `Muse-Glimmer-1.5` `c=16 @ 3.8K` (`K=8`, `/flush_cache`) | `6.664s` (`v0.2.0`) / `7.41s` (SGLang) / `7.64s` (vLLM) / `16.25s` (Meta) | **`5.276 s`** (`776.3` e2e) / **`6.875 s`** (`300 W`) | **`1.40x`** SGLang, **`1.45x`** vLLM, **`3.08x`** Meta (`0.4%` prefix) |
| `Muse-Glimmer-1.5` `233K` Capacity (`NVFP4` Global KV) | `36.1s` TTFT / `198.9` (SGLang) / `127.6` (Meta) / `51.5` (vLLM) @ `233.1K` | **`28.36 s`** NIAH (`230.4K`), **`342.11 tok/s`** (`225.2` / `30.46 s` @ `226.2K`) | **`4.38x`** vLLM, **`1.76x`** Meta, **`-33.6%`** attn (`Kernel 3B`), `3/3` NIAH |
| `Qwen3.8-27B-NVFP4` `64K` / `126K` (Zero Overlays) | SGLang `64K` MTP `142.6` / `126K` AR `51.9` / `126K` MTP `114.8` / vLLM `26.1` | **`169.93`** (`64K`) / **`65.3`** (`NV4`) / **`119.5`** (`MTP`) / **`30.0`** (vLLM) | **`+19.2%`** `64K` NIAH, **`+25.8%`** (`3.04x` KV), **`+15.1%`** vLLM (`3/3` NIAH) |
| `Qwen3-32B-NVFP4` `124K` NVFP4 KV & SGLang/vLLM (Zero Overlays) | `124K`: `26.6` (BF16) / `35.9` (FP8) / `42.9` (XQA); vLLM `60.03` / SGLang `64.00` | **`47.41`** (`124K`, `2.90x` KV); vLLM **`66.11`** (`-29.4%` TTFT); SGLang **`66.93`** (`88.08` `NGRAM`) | **`+78.0%`** BF16, **`+10.5%`** XQA, **`+10.1%`** vLLM, **`+37.8%`** `NGRAM` edits |
| `cascade3-fp8-shardio` + `dflash2` (FP8 MoE, zero overlays) | `189.71` `t0` / `203.97` `diffs` / `861.64` `batch_c16` (Stock) | **`197.47`** / **`216.24`** / **`878.27`** (`4/4` beat Stock) | **`+4.1%`** `t0`, **`+6.0%`** `diffs`, **`+1.9%`** `batch_c16` (`0` warnings) |

## How It Works And Fused Kernel Architecture

![blackwell-nvfp4 Fused Kernel And Speculative Architecture](assets/architecture_pipeline.png)

Five independent optimization layers eliminate memory-bandwidth, prefill-launch, KV-capacity, and host-scheduling bottlenecks on single-GPU Blackwell (`sm_120a`) serving:

1. **Cold Prefill Fusion (`99.86%` GPU Busy On `29K` Cold Prefill):**
   - **Zero-Alloc NVFP4 Embedding (`nvfp4_embedding_gather`):** PTX 9.1 on-the-fly E2M1 gather runs in `0.229 ms` instead of dequantizing the full `4.4 GB` vocabulary table (`300 ms`).
   - **Deterministic FP8 Prefill Attention (`sm120_fp8_prefill_attn`):** 3-CTA/SM FP8 tensor-core prefill attention dispatches across all `52/52` SWA and Global layers (`243.96 ms` at `29K`, `0` FlashInfer calls) with zero-atomic 2-stage KV quantization statistics.
   - **Native `cuBLASLt` NVFP4 Prefill + Inter-Layer Fusion:** `cublaslt_nvfp4_gemm` reaches `1,448.0 TFLOPS` with `74` boot-time autotuned entries (`0` live stalls). Arbitrary-`M` `fused_add_rmsnorm_fp4_quant` (`7.57x`), `fused_postnorm_add_rmsnorm_dyn_fp4_quant`, `fused_sigmoid_mul_dyn_fp4_quant`, and `swiglu_to_nvfp4_swizzled` eliminate intermediate BF16 activation round-trips between every transformer layer, cutting `29K` cold TTFT by `-46.7%` (`2.8845 s -> 1.5370 s`).
2. **GDDR7-Saturated Decode And Multi-Format Matrix Kernels (`W4A4 / W4A8 / W4A16 / FP8 / INT8`):**
   - Small-batch decode (`M = 1..128`) is memory-bandwidth bound. Hand-tuned SM120a Swap-AB PTX kernels fuse `RMSNorm -> FP4 quant`, `gate_up + SwiGLU + FP4 quant` (`T4A`), `down_proj + PostNorm + Residual`, and `o_proj + PostNorm + Residual` (`T4C`) with `128 MB` L2 persistence and PTX 9.1 PDL (`griddepcontrol`), reaching `93%` to `98.6%` of physical GDDR7 peak bandwidth (`1,422 - 1,484 GB/s`, `1.18x` to `1.80x` faster than CuTe-DSL and CUTLASS).
   - Wave-exact Split-K FP8 and INT8 Swap-AB kernels extend decode acceleration to FP8/INT8 models (`4/4` wins vs Stock SGLang on `cascade3-fp8` including `batch_c16`).
   - Bit-exact zero-`tanhf` `logit_softcap_topk64` (`7.40x`, `223 us` vs `1.65 ms`) extracts top-64 logits before applying softcap, and `cascade_shared_prefix_attn` (`2.59x` at `B=45`) fuses shared system-prompt KV reads.
3. **Long-Context NVFP4 Split-KV Attention (`Kernel 3B` + `PTX 9.1`):**
   - Compresses global KV cache layers to 4-bit NVFP4 with exact on-the-fly BF16 register dequantization (`head_dim in {128, 256}`, `GQA 1..16`, RoPE and NoPE) while keeping sliding-window layers in BF16.
   - `Kernel 3B` NVFP4 QK scoring cuts live `233K` attention time by `-33.6%`, fits `3.2x` to `3.56x` more context in VRAM (`1M` context on `96 GB`), and accelerates `124K` to `128K` decode by `+25.8%` to `+78.0%` over BF16 (`3/3` NIAH across Muse, Qwen3-32B, and Qwen3.8-27B).
4. **Zero-Bubble Tree Verification And Speculative Sampling (`ZE` / `MZE` / `GDN`):**
   - Direct GPU tree-mask verification (`direct_tree_mask=True`) cuts per-round host prep by `10.8x` (`0.864 -> 0.080 ms`, `host_bubble = 0.208 ms`).
   - CUDA 13.4+ `cudaGraphConditionalNode` (`While` / `Switch`, `17.04 us/round`) and the C++20 `step_controller` remove Python loop stalls.
   - Lossless Zero Entropy (`ZE`, `beta=0.25`) and opt-in Monotone Zero Entropy (`MZE`, `arXiv:2612.25280`) lift stochastic (`T=1.0`) decode by `+28.5%` to `+49.3%` (`4/4` EOS), while snapshot-free `gdn_tree_verify` supports hybrid linear-attention models inside CUDA graphs.
5. **3-Tier `AgSpec` Escaped-View 256K Suffix Arenas + GPU `TokenRecyclingTable`:**
   - Lifts Stock SGLang's 1,024-token matching window to 256K prompt tokens, pre-indexes raw + JSON-escaped + diff views (`0.85 us/step`), pairs with a `< 2 MB` GPU `TokenRecyclingTable` and `DFlash-2` tree proposals (`3,588 tok/s` rewrites, `1,633 tok/s` strict `7/7` diffs), or runs standalone with zero draft model on dense Qwen and Gemma models (`10x` to `25x` vs autoregressive).

## Escaped-View Suffix Matching

![Escaped-View Suffix Matching For JSON And Diff Edits](assets/shadow_suffix_mechanism.png)

Standard n-gram and suffix speculators match generated tokens directly against the raw prompt. Inside real coding agents, the model rarely copies raw source code verbatim: it wraps code inside JSON strings (`\n`, `\"`) or unified diffs (`+ `, `- `), which shifts BPE token IDs and drops exact next-token match rate to `50.3%` to `53.5%`.

During prefill, `blackwell-nvfp4` asynchronously pre-encodes four escaped views of the prompt (`json_escaped`, `diff_space`, `diff_minus`, `diff_plus`) into isolated native lookup tables (`0.85 us/step` lookup, `0.58 ms` to `2.90 ms` index time across `64K` to `256K` prompts) with zero hard-coded tool field names. Across Qwen3, Llama-3, and SmolLM2 tokenizers, this lifts exact next-token match rate from `50.3%`-`53.5%` to `93.1%`-`96.6%` on JSON edits (`2.35x` faster than Stock SGLang and `2.98x` faster than Stock vLLM on live `Muse-Glimmer-1.5` JSON tool edits).

<details>
<summary>Clean Wheel AOT Certification Details (Phase 6 &amp; Phase 3 Receipts)</summary>

The post-audit Phase 6 `MITNC-1.0` `cp311-abi3` clean-wheel receipt (`benchmarks/results/phase6_clean_wheel_aot_receipt.json`, wheel SHA `6bca470d4b7a...`, `1,288,912 B`, `0` macOS metadata entries, `csrc/` unmounted, `BLACKWELL_NVFP4_CSRC_DIR=/nonexistent`) certifies `38` AOT operators (`31` `@torch.library.register_fake` + `7` `CompositeImplicitAutograd`, plus `3` vLLM plugin ops) with `311/311` tests passing (`0` failed, `0` skipped) on SM120a (`py3.12` SGLang: `250/250` zero-source GPU pytest in `15.06s` + `57/57` contract-guard and validator tests in `3.67s`; `py3.14` vLLM on the exact same wheel with zero rebuild: `4/4` zero-source compile-threshold tests in `24.56s` + `5/5` live SM120a smoke checks including reduced-K Triton `_bw_anchor_cursor_kernel` zero-OOB verification). The earlier Phase 3 baseline receipt (`benchmarks/results/phase3_suffix_and_graph_receipt.json`, wheel SHA `0dfb581e0f79...`, `csrc/` unmounted) records `105/105` SM120a GPU tests passing in `15.81s` across `28` AOT operators.

</details>

## Five-Engine Benchmarks (`Muse-Glimmer-1.5`, `1x` RTX PRO 6000 Blackwell)

All five public engines running `Muse-Glimmer-1.5-30B` + `DFlash-2` (`600 W`, `temperature = 0.0`, identical prompts, `reasoning_effort = low` on code tasks, server-reported `usage` tokens, raw JSON receipts in `benchmarks/results/`). Panel L weighted decode uses the consistent first-token-excluded denominator `sum(completion_tokens - 1) / sum(decode_s)` recomputed from per-run records across every engine.

| Engine | Full-File Rewrite / Fast-Apply (`p1` Verbatim Edit) | Four-Task Mixed Coding Panel L (Weighted / Median / Mean) | New Code Generation Panel F (Mean / Median) | Full-Codebase Context (233K Tokens) | Verification Gate (Panel L EOS / AST; Panel F EOS / AST / Echo) |
| --- | ---: | ---: | ---: | ---: | --- |
| **`blackwell-nvfp4` (`muse-turbo`, default `T4B=1`)** | **`2,654.6 tok/s`** | **`580.6`** / `586.4` / **`1,041.3`** | `451.9` / **`466.1`** | See `T4B=0` row (`233K` receipts run `t4b=0`) | L: `3/4` EOS, `4/4` AST (`p1` PASS); F: `4/4` EOS+AST, `0` echo |
| **`blackwell-nvfp4` (`muse-turbo`, exact-BF16 `T4B=0`)** | `1,359.0 tok/s` | `485.2` / `495.8` / `664.0` | **`472.4`** / **`466.1`** | **`230.0 tok/s`** (`NVFP4 KV`, `-27.5 GiB`, `t4b=0`) / **`211.7 tok/s`** (`35.9s` TTFT, `BF16 KV`, `t4b=0`) | L: `3/4` EOS, `3/4` AST (`p1` PASS); F: `4/4` EOS+AST, `0` echo |
| `Meta muse-inference` (`0.1.0rc7`) | `893.5 tok/s` (`2.97x` slower) | `502.6` / **`605.6`** / `603.5` | `459.2` / `458.6` | `127.6 tok/s` (`40.2s` TTFT) | L: `3/4` EOS, `4/4` AST (`p1` PASS); F: `4/4` EOS+AST, `0` echo |
| `vLLM` (`0.36.0rc1`) | `825.0 tok/s` (`3.22x` slower) | `463.6` / `534.1` / `548.4` | `449.0` / `460.6` | `51.5 tok/s` (`37.3s` TTFT) | L: `3/4` EOS, `2/4` AST (`p1` PASS); F: `4/4` EOS+AST, `0` echo |
| `Stock SGLang` (Default `cutlass`) | `800.9 tok/s` (`3.31x` slower) | `444.1` / `539.2` / `536.5` | `394.1` / `375.7` | `198.9 tok/s` (`36.1s` TTFT) | L: `3/4` EOS, `3/4` AST (`p1` PASS); F: `4/4` EOS+AST, `0` echo |
| `Stock SGLang` (Tuned: `cutedsl` + `K31` + overlap plan) | `787.8 tok/s` (`3.37x` slower) | `427.7` / `516.1` / `519.3` | `393.5` / `368.9` | `184.1 tok/s` (`35.9s` TTFT) | L: `3/4` EOS, `4/4` AST (`p1` PASS); F: `4/4` EOS+AST, `0` echo |
| `llama.cpp` (`Q4_K` + `draft-dflash2`) | `609.9 tok/s` (`4.35x` slower) | `381.7` / `459.9` / `443.1` | `337.9` / `328.5` | `159.5 tok/s` (`73.4s` TTFT) | L: `3/4` EOS, `3/4` AST (`p1` PASS); F: `4/4` EOS+AST, `0` echo |

<details>
<summary>Methodology, Cache Telemetry, And Scope Disclosures</summary>

Default vs Tuned Stock SGLang, Cache Telemetry, And Scope Disclosures: Summary chart bars compare against Default Stock SGLang (`198.9 tok/s` at `233K`, `+15.63%` vs Default, `+24.96%` vs Tuned `184.1 tok/s`); the Tuned Stock SGLang row above tests documented lossless flags (`--fp4-gemm-backend flashinfer_cutedsl` + `SGLANG_ENABLE_NV_MEGA_RUNTIME_K31_GB_OPTIMIZATION=1` + `SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1`), trimming `-0.27 ms/rnd` (`+1.4%`, `19.07 -> 18.80 ms/rnd`). On Panel L, `p1`-`p3` reach EOS on all 5 engines while `p4_fresh_systems` hits the `1,800`-token length cap on all 5 engines (`3/4` EOS everywhere). Default `muse-turbo` (`T4B=1`, `20.10 ms/rnd` on Panel F) delivers peak editing speed (`2,654.6 tok/s` `p1`, `580.6` Panel L weighted, `4/4` AST); `T4B=0` (`20.25 ms/rnd`) keeps prefill in exact BF16 (`472.4 tok/s` Panel F mean) and is the mode used in both `233K` receipts (`t4b=0`). `233K` uses synthetic repeated-module prompts (`--disable-radix-cache` / `--no-enable-prefix-caching` configured; across the `516` stored zero cache fields in agentic/suffix/legacy receipts, `278` explicitly reported `cached_tokens == 0`, `10` stored `0` without reporting-status metadata, and `228` were explicitly marked `cached_tokens_reported=False`, while legacy hybrid L/F runs omit per-request cache fields and `llama.cpp` `233K` reports `145` cached system-prompt tokens). Disqualified prompt-echo runs (`A_fresh_4k`, `S_sampling_temp07`, `phase3_combined_t4b0_224k_edit_600w.json` with `echo_detected=true`, and stock `agentic_diffs/qwen3-32b-nvfp4_vllm.json` `udiff_multi_4k` with `echo_detected=true`) are excluded from passing quality claims.

</details>

### Concurrent Batch Wall Time (`Muse-Glimmer-1.5`, `max_tokens = 256`)

Multi-stream runs compare total batch wall time (`wall_s`, lower is better) and end-to-end throughput (`agg_e2e_tps`) with prefix caching off. On `600 W` `c=16 @ 3.8K`, `blackwell-nvfp4` (`K=16`) reaches `2,494.4 tok/s` decode-phase aggregate vs `1,795.7 tok/s` Default Stock SGLang (`1.39x`), and beats all baselines on total batch wall time (`6.48s` vs `7.41s` SGLang `1.144x`, `7.64s` vLLM `1.18x`, `8.38s` TRT-EdgeLLM `1.294x`, `16.25s` Meta `2.51x`).

| Power And Batch Cell | `blackwell-nvfp4` (`K=8`) | Stock SGLang | `vLLM 0.36` | `TRT-Edge 0.12` | Meta `muse-inference` | `llama.cpp` (Zero-Cache) | End-To-End Wall Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `300 W`, `c=4` @ `3.8K` | **`3.05s`** (`335.2 e2e`) | `3.33s` | `3.20s` | `4.73s` | `4.80s` | `11.60s` | `1.05x` `vLLM`, `1.57x` Meta, `3.80x` `llama.cpp` |
| `300 W`, `c=16` @ `3.8K` | **`8.52s`** (`480.5 e2e`) | `9.84s` | `10.66s` | `10.66s` | `19.17s` | `29.15s` | `1.154x` SGLang, `1.25x` `vLLM`, `3.42x` `llama.cpp` |
| `300 W`, `c=16` @ `29.2K` | **`56.69s`** (`72.2 e2e`) | - | `62.34s` | HTTP 413 | `74.96s` | `158.09s` | `1.10x` `vLLM`, `1.32x` Meta, `2.79x` `llama.cpp` |
| `600 W`, `c=16` @ `3.8K` | **`6.48s`** (`632.5 e2e`) | `7.41s` | `7.64s` | `8.38s` | `16.25s` | `25.31s` | `1.144x` SGLang, `1.18x` `vLLM`, `3.91x` `llama.cpp` |
| `600 W`, `c=16` @ `29.2K` | **`42.23s`** (`97.0 e2e`) | - | `46.65s` | HTTP 413 | `57.31s` | - | `1.105x` `vLLM`, `1.357x` Meta |

## Multi-Format Coding Diffs (`json_edit_file`, `SEARCH/REPLACE`, `unified_diff`)

![Synthetic Multi-Format JSON Edit Benchmarks](assets/json_edit_benchmark.png)

Multi-format coding diff benchmarks (`benchmarks/bench_agentic_diffs.py`, `~4K` to `~73.0K` prompt tokens, prefix cache disabled, raw JSONs in `benchmarks/results/agentic_diffs/`) compare raw suffix matching (`SH=0`) against format-aware shadow-view arenas (`SH=1`) across JSON edits (including unseen Anthropic `old_str`/`new_str`), `SEARCH/REPLACE`, and Codex `apply_patch` formats.

| Model And Engine (Observed Context) | Arm (`SH=0` Raw vs `SH=1` Shadow) | `json_edit_file` (`w`, `tok/s`) | `search_replace` (`w`, `tok/s`) | `codex_apply_patch` / `udiff` (`tok/s`) | `fresh_control` (`w`, `tok/s`) | Strict Validity, SHA Parity, And Single-Run TTFT Delta |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `Muse-Glimmer-1.5` (`4K` + `33.2K`) | `Stock SGLang` / `Meta` / `vLLM` | `632.1 / 661.7 / 498.2` | `637.2 / 620.6 / 512.8` | `codex`: `511.5 / 513.6 / 355.0` | `434.2 / 443.4 / 437.2` | Strict valid: `7/7` (`json 3/3`, `sr 3/3`, `codex 1/1`, `7/7` wtd `621.8 / 622.4 / 487.6`); `udiff_multi` `0/2` strict `git apply` (model hunk-count off-by-1..3) |
| `Muse-Glimmer-1.5` (`4K` + `33.2K`) | **`BW Raw (SH=0)` / `BW Shadow (SH=1)`** | `826.0` / **`1,483.7`** | `1,747.0` / `1,537.7` | `codex`: `499.2` / **`701.5`** (`7/7` wtd `1,367.4` vs `621.8` Stock = `2.20x`; 9-task `850.2` vs `520.3`) | `498.7` / `485.8` | Strict valid **`7/7`** (`json 3/3`, `sr 3/3`, `codex 1/1`); **`2.35x` Stock / `2.98x` vLLM / `1.796x` Raw** on JSON; unseen `old_str/new_str` `1,686.7`; `3/3` JSON `output_sha256` vs Raw & `content_sha256` vs Stock; JSON mean TTFT `+56.7 ms` vs Raw |
| `nvidia/Qwen3-32B-NVFP4` (SGLang `34.8K`) | `AR` / `NGRAM` / `Raw` / **`Shadow`** | `55.8 / 80.1 / 128.8` / **`534.0`** | `56.2 / 79.8 / 485.7` / `412.3` | `unified_diff`: `0/3` valid (excluded) | `63.9 / 96.7 / 73.6` / `73.5` | JSON `2/3` valid (`9.57x` AR / `6.67x` NGRAM / `4.15x` Raw; valid 2-task pair `620.4` vs `82.9` NGRAM = `7.48x`; unseen `old_str/new_str` `500.9` exact SHA); SR `2/3` valid; fresh `1.15x` vs Stock AR (below Stock NGRAM `96.7`); JSON mean TTFT `+1.3 ms` vs Raw |
| `nvidia/Qwen3-32B-NVFP4` (vLLM `34.8K`) | `AR` / `Suffix` / `Raw` / **`Shadow`** | `53.6 / 99.4 / 103.4` / `281.6` (`0/3` valid) | `53.6 / 345.9 / 418.2` / `419.0` (`1/3` valid) | `unified_diff`: `0/3` valid (excluded; stock echo) | `59.7 / 102.1 / 123.4` / **`123.5`** | Caveat: Shadow completes only `1/9` valid edits vs Stock Suffix `3/9` (`0.537` vs `0.868` valid edits/min, `-38.1%`); `vllm-rs` active; fresh `2.07x` vs Stock AR / `+21.0%` vs MRV2; JSON mean TTFT `+40.9 ms` vs Raw |
| `AxionML/Qwen3.5-9B-NVFP4` (SGLang `73.0K`) | `AR` / `Raw` / **`Shadow`** (`NGRAM` `0/9` excl.) | `166.4 / 403.8` / **`1,827.8`** | `154.2 / 1,140.3` / `1,032.8` (`0/3` valid) | `unified_diff`: `0/3` valid (excluded) | `199.4 / 241.4` / `237.4` | JSON `2/3` valid (`10.98x` AR / `4.53x` Raw; valid 2-task pair `1,908.4` vs `381.5` Raw = `5.00x`; unseen `old_str/new_str` `1,675.3` valid + exact SHA); SR `0/3` valid; Stock NGRAM (`324.6` wtd, `359.7` fresh) omitted from comparisons due to `0/9` valid edits (`2,084-3,958` zero-char loops); fresh `1.19x` vs Stock AR; JSON mean TTFT `+90.9 ms` vs Raw |
| `AxionML/Qwen3.5-9B-NVFP4` (vLLM `73.0K`) | `AR` / `Suffix` / `Raw` / **`Shadow`** | `144.7 / 361.4 / 368.5` / **`910.8`** | `149.0 / 1,027.5 / 1,082.2` / `1,078.2` (`1/3` valid) | `unified_diff`: `0/3` valid across all 4 arms (strict revalidation) | `185.4 / 225.2 / 223.2` / `224.8` | **JSON `3/3` strict valid** across speculative arms (**`2.52x` MRV2 / `2.47x` Raw**; mutually valid AR task `json_str_replace_64k` `956.1` vs `143.1` AR = **`6.68x`**, AR failed `2/3` JSON); strict total `4/9` on Suffix/Raw/Shadow (`2/9` AR); **`11/11` bit-exact `output_sha256` vs Raw**; `vllm-rs` verified `4/4`; fresh `1.21x` vs Stock AR; JSON mean TTFT `+76.5 ms` vs Raw |

<details>
<summary>Synthetic Diff Validity And TTFT Disclosures</summary>

Strict `git apply` validation rejects `udiff_multi_4k` and `udiff_multi_32k` on Muse Shadow/Stock/Meta/vLLM due to off-by-1..3 hunk line counts emitted by the model (`62` declared vs `63` emitted; `21/25` vs `24/28`), so shared Muse strict validity is `7/7` (`json_edit_file 3/3`, `search_replace 3/3`, `codex_apply_patch 1/1`), not `9/9`. On Qwen3-32B and Qwen3.5-9B (`enable_thinking=False`), strict hunk-count and `git apply` revalidation gives `0/3` valid `unified_diff` outputs across ALL Qwen arms (`SGLang` and `vLLM`, reducing `Qwen3.5-9B vLLM` strict totals to `4/9` on Suffix/Raw/Shadow and `2/9` on AR; `Qwen3.5-9B SGLang` `search_replace` is also `0/3` valid), with failure modes including invalid JSON escapes, missing original text, empty hunks, malformed patches, hunk-count mismatches, and truncation. Measured single-run Shadow-minus-Raw JSON mean TTFT deltas across all 3 JSON tasks range from `+1.3 ms` (`+0.03%` on `Qwen3-32B SGLang`) to `+90.9 ms` (`+4.99%`, `1.823s -> 1.914s` on `Qwen3.5-9B SGLang`; `+6.0 ms` and `+42.6 ms` on the 2-task filtered SGLang valid pairs); single runs do not establish zero causal overhead. Across three fast byte-level BPE tokenizers (`Qwen3 151K`, `Llama-3 128K`, `SmolLM2 49K`, `phase6_suffix_microbench_receipt.json`), shadow arenas lift compiled C++20 exact next-token match rate on `src/telemetry_router.py` from `50.3%-53.5%` to `93.1%-96.6%` (`json_edit_file`) and `55.0%-58.7%` to `86.3%-87.2%` (`unified_diff`).

</details>

## Universal 256K Suffix Editing Across Dense Models (Zero Draft Model)

Builds on ArcticInference, vLLM MRV2's GPU `SuffixSpeculator`, and SGLang's `cpp_ngram` worker by lifting SGLang's 1,024-token prompt window to 256K with a 1-token CUDA-graphed miss bypass (`suffix_hooks.py`) and calibrating Beta priors on vLLM's GPU speculator (`suffix_proposer.py`), paired with SM120a `W4A4` verify kernels (`benchmarks/results/universal_suffix/`).

| Model And Engine | `p1` File Edit (`AR / Stock Suffix / Ours`) | Panel L Mean (`AR / Stock / Ours`) | Fresh Code `F_w` vs Stock AR (`AR / Stock / Ours`) | Long-Context Edit (Observed Prompt Tokens: `AR / Stock / Ours`) | Speedup, Truncation, And Parity Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| `AxionML/Qwen3.5-9B-NVFP4` (vLLM) | `173.9 / 2,327.6` / **`3,103.4`** | `177.8 / 1,083.4` / **`1,328.0`** | `180.5 / 280.7` / **`292.4`** | `62.5K`: `144.8 / 959.7` / **`1,401.6`** | **`17.84x` AR / `+33.3%` MRV2** (`p1`); **`+46.0%` MRV2** (`62.5K`); bit-exact SHA, EOS + fixes PASS |
| `nvidia/Qwen3-32B-NVFP4` (vLLM) | `59.4 / 932.7` / **`1,255.2`** | `59.6 / 467.4` / **`544.7`** | `59.8 / 104.9` / **`111.2`** | `29.6K`: `52.0 / 448.7*` / **`643.2`** | **`21.12x` AR / `+34.6%` MRV2** (`p1` exact SHA); `29.6K` BW matches AR SHA + fixes (`stock_suffix` failed `fix2_ok`, unequal SHA) |
| `nvidia/Qwen3.8-27B-NVFP4` (vLLM) | `63.1 / 1,075.4` / **`1,120.7`** | `63.3 / 437.3` / **`463.1`** | `63.5 / 86.2` / **`96.6`** | `62.5K`: `54.1 / 697.5` / **`719.2`** | **`17.75x` AR / `+4.2%` MRV2** (`p1`); `+12.1%` MRV2 (`F_w`); bit-exact SHA, EOS + fixes PASS |
| `nvidia/Gemma-4-31B-IT-NVFP4` (vLLM) | `41.2 / 697.7` / **`1,054.8`** (1,800-cap) | `41.4 / 322.4` / **`430.7`** | `41.7 / 64.0` / **`65.7`** | `67.8K`: `38.5 / 461.8` / **`809.4`** (1,800-cap) | **`25.58x` AR / `+51.2%` MRV2** (`p1`), **`21.05x` AR** (`67.8K`); **capped throughput only** (all 6 vLLM outputs hit 1,800-tok cap mid-file at `total_dropped`, identical SHA = identical truncation) |
| `AxionML/Qwen3.5-9B-NVFP4` (SGLang) | `195.2 / 333.7` / **`2,538.2`** | `197.6 / 437.4` / **`1,027.8`** | `199.0 / 194.5` / **`212.5`** | `62.5K`: `155.0 / 132.2` / **`1,933.1`**; `221.2K`: `100.1 / 86.4` / **`1,256.5`** | **`13.00x` AR / `7.61x` NGRAM** (`p1`); **`12.55x` AR / `14.55x` NGRAM** (`221.2K`); bit-exact SHA, EOS + fixes PASS |
| `nvidia/Qwen3-32B-NVFP4` (SGLang) | `63.1 / 191.2` / **`1,181.3`** | `63.5 / 245.9` / **`485.3`** | `63.8 / 90.5` / `72.6` (`1.14x` AR) | `29.6K` matched `K=32`: `54.8` NGRAM / **`595.1`** (**`10.86x`**, exact SHA + `fix1+fix2`); `K=64`: `53.7* / 40.0*` / `670.6` (`16.74x` NGRAM) | **`18.73x` AR / `6.18x` NGRAM** (`p1` exact SHA); `K=64` `29.6K` stock arms failed `fix2_ok` (unequal SHA `0924674a` vs `aa2223f2`); `F_w` beats Stock AR (`1.14x`), trails Stock NGRAM (`90.5`) |
| `nvidia/Qwen3.8-27B-NVFP4` (SGLang) | `72.0 / 138.0` / **`990.7`** | `72.5 / 169.7` / **`400.8`** | `72.8 / 71.0` / **`78.2`** | `62.5K`: `60.4 / 51.5` / **`751.4`** | **`13.75x` AR / `7.18x` NGRAM** (`p1`); **`12.43x` AR / `14.60x` NGRAM** (`62.5K`); bit-exact SHA, EOS + fixes PASS |
| `nvidia/Gemma-4-31B-IT-NVFP4` (SGLang) | `40.3 / 89.9` / **`717.6`** (1,800-cap) | `40.6 / 117.2` / **`283.3`** | `41.1 / 51.8` / `45.5` (`1.106x` AR) | `67.8K`: `30.0 / 17.8` / **`267.4`** (1,800-cap) | **`17.79x` AR / `7.99x` NGRAM** (`p1`), **`8.91x` AR / `15.05x` NGRAM** (`67.8K`); **capped throughput only** (all 6 SGLang outputs hit 1,800-tok cap mid-file at `total_dropped`, identical SHA = identical truncation) |

## Universal PTX 9.1 NVFP4 Split-KV FlashAttention (Zero-Overlay SGLang Plugin)

![Long-Context NVFP4 KV And Suffix Benchmarks](assets/long_context_benchmark.png)

Exact-BF16-dequant NVFP4 Split-KV attention (`csrc/kernels/sm120_nvfp4_nope_attn.cuh`, `integrations/sglang/attn_hooks.py`) supports both RoPE and NoPE full-attention models across `head_dim in {128, 256}` and `GQA in 1..16` (`0 B` static SMEM on `> 48 KiB` dynamic-SMEM kernels; `31.0 KiB` / `31,744 B` static shared union on `D=128` decode; `0` compile-time `ptxas` spills on `nvcc 13.4` `sm_120a`), tested against Stock BF16, Auto FP8, and FlashInfer XQA (`benchmarks/results/universal_nvfp4_attn/`).

| Model And Setup | KV Cache Capacity (`max_total_num_tokens`) | Short Context (`c=1` / `c=4` Agg) | Long Context (`c=1`) | 3-Needle NIAH Gate | Cold-L2 Microbench (`q=1` / `q=16`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `nvidia/Qwen3-32B-NVFP4` (`D=128, GQA=8`, YaRN `131K`) | BF16 `247,744` -> FP8 `495,552` -> **NVFP4 `856,832` (`3.46x` BF16)** | `7.6K`: BF16 `57.2 / 156.7`, FP8 `57.9 / 169.7`, XQA `57.8 / 186.3` -> Attn-Only `59.2 / 183.8` -> **Full `63.5 / 196.6`** (`+11.0% / +25.5%`) | `124K`: BF16 `26.6`, FP8 `35.9`, XQA `42.9` -> Attn-Only `44.1` -> **Full `46.4 tok/s`** (**`+74.4%` BF16, `+29.3%` FP8, `+8.3%` XQA**) | `3/3` PASS @ `124,165` tok (all arms) | `112.6 us` (`1,340.5 GB/s`, `3.22x` FI BF16) / `270.3 us` (`1.41x` XQA) |
| `nvidia/Qwen3.8-27B-NVFP4` (`D=256, GQA=6`, native `262K`) | BF16 `517,824` -> **NVFP4 `1,655,872` (`3.20x` BF16)** | `4K`: BF16 `68.9 / 227.4`, XQA `68.4 / 233.9` -> Attn-Only `69.1 / 234.5` -> **Full `73.2 / 243.2`** (`+6.3% / +7.0%`) | `64K`: BF16 `58.3`, XQA `65.5` -> **Full `69.5`**; `128K`: BF16 `50.2`, XQA `62.4` -> Attn-Only `62.9` -> **Full `66.1 tok/s`** (**`+31.6%` BF16, `+5.8%` XQA**) | `3/3` PASS @ `128,085` tok (all arms) | `116.7 us` (`1,293.5 GB/s`, `3.14x` FI BF16) / `309.2 us` (`1.185x` FI) |

## Zero-Overlay Dense NVFP4 Matrix (`1x` RTX PRO 6000 Blackwell)

Standalone `cp311-abi3` wheel installed directly into stock `vllm/vllm-openai` (`0.36.0rc1`, `vllm-rs` Rust frontend preserved via `_mark_frontend_neutral()`) and stock `lmsysorg/sglang` (`--fp4-gemm-backend flashinfer_cutedsl`) with zero source overlays (`benchmarks/results/dense_model_matrix/`).

| Model | vLLM `c=1` (`Stock -> Plugin`) | vLLM `c=4` / `c=8` / `c=16` | SGLang `c=1` (`Stock -> Plugin`) | SGLang `c=4` / `c=8` / `c=16` | Dispatched Ops, `vllm-rs` TTFT, And Parity Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| `AxionML/Qwen3.5-9B-NVFP4` | `175.3 -> 196.1` (**+11.9%**) | **+13.5%** / **+9.3%** / **+8.0%** | `198.4 -> 201.9` (**+1.8%**) | **+1.9%** / **+2.0%** / **+2.3%** | `w4a4_gemm_prequant`, `w4a4_linear`, `w4a4_mlp_prenorm`; `vllm-rs` TTFT vs Stock vLLM `42.2 -> 39.0 ms` (**`-7.6%`**; old Python-frontend plugin was `64.7 ms`) |
| `nvidia/Qwen3-14B-NVFP4` | `121.4 -> 128.6` (**+6.0%**) | **+5.8%** / **+4.6%** / **+3.6%** | `129.4 -> 131.7` (**+1.8%**) | **+1.8%** / **+1.6%** / **+1.9%** | `prepare_input` fusion (`qwen3-14b-nvfp4_vllm_p5c.json`, `valid=True`): TTFT `-17.2%`, `3.43x` lower `p99_kl` (`0.269`), `mean_kl 0.021` |
| `nvidia/Qwen3.8-27B-NVFP4` | `61.7 -> 65.1` (**+5.6%**) | **+3.4%** / **+3.8%** / **+2.9%** | `72.6 -> 73.9` (**+1.8%**) | **+1.0%** / **+0.4%** / **+1.1%** | `w4a4_gemm_prequant`, `w4a4_linear`, `w4a4_mlp_prenorm`; `2/4` exact SHA vLLM, `KL 0.0008-0.017`; **caveat (`comparison.valid=False`)**: EOS `4/4 -> 3/4` on both vLLM and SGLang |
| `nvidia/Qwen3-32B-NVFP4` | `61.3 -> 63.7` (**+3.9%**) | **+3.3%** / **+5.0%** / **+3.5%** | `64.0 -> 65.2` (**+2.0%**) | **+1.8%** / **+2.4%** / **+0.8%** | `w4a4_linear`, `w4a4_mlp_prenorm` (`N=51200` gate-up); `vllm-rs` TTFT vs Stock vLLM `39.5 -> 43.5 ms` (**`+10.1%`**; old Python-frontend plugin was `55.4 ms`) |
| `nvidia/Qwen3.6-27B-NVFP4` (`W4A16+FP8`) | `61.6 -> 62.7` (**+1.7%**) | **+1.4%** / **+1.1%** / **+0.4%** | `70.6 -> 71.4` (**+1.1%**) | **+0.8%** / **+1.6%** / **+0.6%** | `w4a16_linear`; SGLang (`qwen3.6-27b-nvfp4_sglang_p5c.json`, `valid=True`) `top1 = 1.000` (`256/256`), `KL 0.0008`; **vLLM caveat (`comparison.valid=False`)**: EOS `2/4 -> 1/4` |
| `nvidia/Gemma-4-31B-IT-NVFP4` | `41.7 -> 42.3` (**+1.4%**) | **+1.5%** / **+1.0%** / **+0.6%** | `41.1 -> 41.3` (**+0.5%**) | **+0.4%** / **+0.3%** / **+2.2%** | `w4a4_linear`; `4/4` EOS, `1/4-2/4` exact SHA, `KL 0.0059-0.019` |
| `nvidia/Mistral-Medium-3.5-128B-NVFP4` | `15.9 -> 16.1` (**+1.1%**) | **+1.1%** / **+1.7%** / **+1.4%** | Upstream OOM | Upstream OOM | `89 GB` (`367` FP8 + `249` NVFP4) on `1x 96 GB`: vLLM PASS (`91.2 GiB`, `2/4` SHA); SGLang misclassifies `MIXED_PRECISION` as FP8 and OOMs in BF16 `unquant.py` |
| `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4` | `47.6 -> 55.2 req/s` (skipped) | `79.8 -> 88.9` (`c=4`) | `151.6 -> 166.6` (`c=16`) | `M > 64` fast-path | `/v1/systemone` non-causal encoder (`is_causal=False`, `M=155 > 64`, `choice 3/3`): intentionally skipped on vLLM for zero overhead (`*_p5c.json`) |

## Kernel Bandwidth, RTX 5090, And Verification Gates

<details>
<summary>Cold-L2 Kernel Microbenchmarks (RTX PRO 6000 &amp; RTX 5090)</summary>

All GPU microbenchmarks flush L2 with a `256 MiB` read-only reduction against measured physical read-only streaming peaks (`1,504.8 GB/s` on RTX PRO 6000, `1,590.5 GB/s` on RTX 5090).

| Component | Hardware And Shape | Measured Performance | Reference Comparison | Precision And Parity |
| --- | --- | --- | --- | --- |
| `W4A4` Fused MLP (`sm120_nvfp4_swapab.cuh`) | RTX PRO 6000 (`188 SMs`), `Muse-Glimmer` (`H=6656, I=19968`) | `157.7 us` (`1,422.2 GB/s = 94.5%`) @ `M=1`; `159.7 us` (`1,404.0 GB/s`) @ `M=16` | `1.80x` CUTLASS, `1.263x` CuTe-DSL | Bit-exact `down_proj` (`cos = 1.000000`, `max = 0.0`) |
| `W4A4` Fused MLP (`sm120_nvfp4_swapab.cuh`) | RTX PRO 6000, `Qwen3-32B` (`H=5120, I=25600`) / `Qwen3.8-27B` (`I=17408`) | `155.6 us` (`1,421.3 GB/s = 94.5%`) / `107.5 us` (`1,399.2 GB/s = 93.0%`) @ `M=1` | `1.686x-1.704x` CUTLASS, `1.18x-1.34x` CuTe-DSL | Bit-exact `down_proj` (`cos = 1.000000`, `max = 0.0`) |
| `W4A4` `M = 65..128` (`sm120_nvfp4_swapab.cuh`) | RTX PRO 6000 (`M=96, 128`), 4 models fused MLP & narrow `N <= 8192` linears | `M=128` MLP: `184.3 us` Muse, `185.3 us` Qwen3-32B, `137.2 us` Qwen3.8-27B, `102.4 us` Qwen3.5-9B (`0` compile-time `ptxas` spills) | Fused MLP `1.187x-1.607x` CuTe-DSL / `1.140x-1.530x` CUTLASS (`M=96, 128`); narrow vLLM `1.25x-1.73x` CUTLASS (wide `N > 8192` stays `max_m = 64`); live Muse `M=128` batched (`4,035` vs `3,838` baseline prompt tokens, `+5.1%`): `K=16 c=8` per-stream `154.95 -> 172.97` (`+11.6%`, agg e2e `508.65 -> 508.86`, `+0.04%`), `K=8 c=16` per-stream `142.43 -> 155.13` (`+8.9%`, agg e2e `632.50 -> 624.22`, `-1.31%`) | Bit-exact linears (`cos = 1.000000`, `max = 0.0`); MLP min cos `0.99760` (`M=80/96/128`) / `0.99761` (`M=96/128`) (`w4a4_m128_microbench_600w.json`) |
| `W4A4` Fused MLP (`sm120_nvfp4_swapab.cuh`) | RTX 5090 (`170 SMs`), `Muse-Glimmer` (`H=6656, I=19968`) | `150.5 us` (`1,489.9 GB/s = 93.7%`) @ `M=1`; `154.6 us` (`1,450.5 GB/s = 91.2%`) @ `M=16` | Runtime `get_sm_count()` Split-K (`170 SMs`) | `cos = 0.99949` vs FlashInfer |
| `W4A16` Swap-AB (`sm120_w4a16_swapab.cuh`) | RTX PRO 6000, `lm_head [202048, 6656]` & fused `o_proj+norm+res [6656, 4096]` | `509.9 us` (`1,484.2 GB/s = 98.6%`) @ `M=1`; `18.4-22.5 us` fused `o_proj` (`M=1..32`) | `1.90x-2.455x` vs unfused Marlin `o_proj` (`35.8-55.3 us`) | Exact BF16 dequant (`cos = 0.999996`, `0` extra VRAM) |
| `W4A8` Dynamic `1x128` (`sm120_w4a8_gemm.cuh`) | RTX PRO 6000 (`300 W`), `o_proj` (`M=48..128`) & `lm_head` (`M=64..1024`) | `30.7-36.9 us` `o_proj`; `899.2-9,697.3 us` `lm_head` (`284.0 TFLOPS` @ `M=1024`, `345.9` max) | `1.222x-1.387x` Marlin `o_proj`, `1.17x-1.69x` `lm_head`; default `f8f6f4` beats opt-in `mxf8f6f4` | `cos = 0.99942`, `lm_head KL = 2.3e-4..6.0e-4` |
| `NVFP4` Split-KV Attention (`sm120_nvfp4_nope_attn.cuh`) | RTX PRO 6000 (`131K`/`233K`, `D=128/256`, `GQA=4..16`) | `61.4-116.7 us` @ `q=1` (`1,093-1,341 GB/s`); `0 B` static SMEM on `> 48 KiB` dynamic-SMEM kernels (`31.0 KiB` / `31,744 B` on `D=128` decode) | `2.80x-3.22x` FI BF16 (`q=1`); `1.035x-1.10x` XQA (`q=1`), `0.846x-1.564x` (`q=16..64`) | `cos >= 0.999997`, `max_err <= 1.5e-5` (`microbench_cold_l2_600w.json`) |
| Native Suffix Matcher (`suffix_matcher.cpp`) | x86_64 GPU host (`phase3_suffix_and_graph_receipt.json`) & Apple M5 Pro (`phase6_suffix_microbench_receipt.json`), 64K-256K prompts, 21-bit vocab (`<= 2,097,151`) | x86_64 `torch.ops`: `0.592 ms` 64K / `2.902 ms` 256K seed, `5.40-5.48 us/step`; M5 Pro C-ABI: `0.584 ms` 64K / `2.085 ms` 256K seed, `0.847 us/step` raw, `2.896 us/step` (`4x16K` shadow+markers, `0.738 ms` index) | x86_64 `190.2x` (64K) / `122.7x` (256K) seed, `1.92x-2.10x` step vs Python; `100%` `K=64/128` CG hits; 3-tokenizer BPE next-token recovery `50.3-53.5% -> 93.1-96.6%` JSON & `55.0-58.7% -> 86.3-87.2%` udiff | Bit-exact vs Python reference; generation-isolated async shadow seeding (`40` sync-free verify wrappers) |

</details>

| Target Or Gate | Hardware And Setup | Measured Result | Baseline Comparison | Verification Receipt |
| --- | --- | --- | --- | --- |
| `Qwen3.8-27B-NVFP4` + MTP | `1x` RTX PRO 6000 (`300 W` / `600 W`, `4K` / `30K`) | `146.6 tok/s` (`4K 300 W`), `124.0-129.4` (`30K`), `3.33s` wall (`c=4 600 W`) | `1.88x-2.09x` vs `vLLM` at `30K` (`61.9-65.9 tok/s`) | `12/12` `c=1` & `8/8` `c=8` first-token match (`median KL = 1.0e-5 / 1.4e-5`) |
| `Muse-Glimmer-1.5` On RTX 5090 | `1x` RTX 5090 (`32 GB`, `170 SMs`, `T4B=0` default) | `1,781.3 tok/s` `p1` (`1,816.1` `T4B=1`); `720.4` mean Panel L | `2.14x-2.18x` vs Stock SGLang `p1` (`833.4 tok/s`) | `rtx5090_muse_turbo_clean.json`, `/v1/responses` PASS (`leaked_atem=False`) |
| `300 W` Max-Q Deterministic Parity | `1x` RTX PRO 6000 (`300 W` vs `600 W`, `muse-turbo`) | `2,599.5 tok/s` `p1` (`1,017.6` mean Panel L), `193.7 tok/s` @ `233K` | `4/4` bit-identical SHA-256 on `B_edit_panel` and `4/4` on `L_edit_panel_low` | `hybrid_spec/turbo_v32_k512_300w.json` |
| `235.8K` Quality Gate (`muse-capacity`) | `1x` RTX PRO 6000, `Muse-Glimmer-1.5` (`NVFP4 KV`) | `3/3` NIAH @ `235,821` tok (`39.2s`), `/v1/responses` tool calling + live Python exec PASS (`all_passed=True`) | Separate `224K` edit (`phase3_combined_t4b0_224k_edit_600w.json`) flagged `echo_detected=true` and is quarantined | `phase3_combined_capacity_quality_gate.json` |
| Post-Audit Phase 6 Wheel AOT Gate | `1x` RTX PRO 6000 (`600 W`, `csrc/` unmounted, `CSRC_DIR=/nonexistent`, `MITNC-1.0`) | `311/311` pytest PASS (`250/250` SGLang `py3.12` zero-source in `15.06s` + `57/57` guards/validators + `4/4` vLLM `py3.14` in `24.56s`; `38` AOT ops, wheel `6bca470d4b7a...`) | Exact same `cp311-abi3` wheel (`1,288,912 B`, `0` macOS meta) verified across `py3.12+cu134` and `py3.14+cu130` with zero rebuild; `5/5` vLLM smoke checks PASS (incl. reduced-K Triton zero-OOB) | `phase6_clean_wheel_aot_receipt.json` |
| Local Phase 3 Wheel AOT Gate | `1x` RTX PRO 6000 (`csrc/` unmounted, `CSRC_DIR=/nonexistent`) | `105/105` pytest PASS in `15.81s` (`28` AOT ops, wheel `0dfb581e0f79...`) | Earlier Phase 3 baseline wheel receipt (superseded by post-audit `38`-op `MITNC-1.0` Phase 6 wheel above) | `phase3_suffix_and_graph_receipt.json` |
| Upstream SGLang Bug Fix (`PR #60269`) | External upstream PR `sgl-project/sglang#60269` | Fixes SWA custom-mask buffer aliasing (`5.715 -> 0.000` max abs error) | Verified in external upstream PR CI / SWA test runs (not stored as a local JSON receipt) | External PR `sgl-project/sglang#60269` |

<details>
<summary>Operator Reference (114 Native C++/CUDA Ops + 10 Python Composites = 124 Schemas)</summary>

`v0.3.0` registers `114` native `blackwell_nvfp4::*` schemas across `15` C++/CUDA translation units (`69` CUDA, `33` CompositeImplicitAutograd, `12` CPU) plus `10` Python `@torch.library.custom_op` composites (`124` total dispatch schemas, `0` nvcc warnings on `sm_120a`, verified across `py3.12+cu134` `442 passed` and `py3.14+cu130` `445 passed` with `csrc/` unmounted). For the historical `v0.2.0` Phase 6 receipt (`phase6_clean_wheel_aot_receipt.json`), `31` core operators carried `@torch.library.register_fake` and `7` core operators used `CompositeImplicitAutograd` (`38` core operators total).

| Operator Group | Key Registered Ops | Source Files | Precision And Shape Constraints |
| --- | --- | --- | --- |
| Prefill & `cuBLASLt` NVFP4 | `cublaslt_nvfp4_gemm`, `cublaslt_nvfp4_prewarm_shapes`, `nvfp4_embedding_gather`, `swiglu_to_nvfp4_swizzled`, `fused_postnorm_add_rmsnorm_dyn_fp4_quant`, `fused_sigmoid_mul_dyn_fp4_quant`, `fused_add_rmsnorm_fp4_quant` | `csrc/bindings/cublaslt_nvfp4.cu`, `csrc/kernels/sm120_prefill_fusion.cuh` | Arbitrary `M >= 1`, `K % 64 == 0`, 128x4 swizzled UE4M3 scales, 16B/8B alignment enforced, FakeTensor-safe wrappers. |
| FP8 Prefill & NVFP4 Split-KV Attention | `fp8_prefill_attn`, `nvfp4_nope_attn`, `nvfp4_qk_attn`, `bf16_swa_attn`, `cascade_shared_prefix_attn`, `bf16_cascade_shared_prefix_attn` | `csrc/kernels/sm120_fp8_prefill_attn.cuh`, `csrc/kernels/sm120_nvfp4_nope_attn.cuh`, `csrc/bindings/nvfp4_attn_ops.cu` | 3-CTA/SM deterministic FP8 prefill (`52/52` SWA + Global); exact BF16 dequant Split-KV & `Kernel 3B` NVFP4 QK (`D in {128, 256}`, `GQA 1..16`, RoPE/NoPE). |
| `W4A4` / `W4A8` / `W4A16` / `FP8` / `INT8` Swap-AB | `w4a4_gemm*`, `fused_gate_up_swiglu_fp4`, `w4a8_gemm_1x128`, `w4a16_gemm*`, `fp8_swapab_gemm`, `int8_swapab_gemm`, `teal_sparse_w4a4_gemm` | `csrc/kernels/sm120_{nvfp4,w4a16,fp8,int8}_swapab.cuh`, `csrc/bindings/{w4a4,w4a8,w4a16,fp8,int8}_ops.cu` | `1 <= M <= 128` (`W4A4`), `1 <= M <= 64` (`W4A16`), wave-exact Split-K FP8/INT8, stream-isolated capture scratch pools. |
| Logits & Speculative Tree / Sampling | `logit_softcap_topk64`, `extract_dflash_tree`, `ze_tree_verify`, `mze_tree_verify`, `gdn_tree_verify`, `gdn_tree_commit`, `ec_screen_lmhead` | `csrc/kernels/sm120_{vocab_topk,dflash_tree,ze_verify,gdn_tree,screened_lmhead}.cuh` | Bit-exact zero-`tanhf` softcap top-64; lossless `ZE` (`beta=0.25`) & opt-in `MZE`; snapshot-free `GDN` tree verify; opt-in `CSV-Decode`. |
| Conditional Graphs, Suffix & Recycling | `CondWhileRunner`, `step_controller_*`, `suffix_store_*`, `token_recycling_*` | `csrc/bindings/cond_graph_ops.cu`, `csrc/cpu/{step_controller,suffix_matcher}.{hpp,cpp}`, `csrc/bindings/token_recycling_ops.cu` | CUDA 13.4+ `cudaGraphConditionalNode` (`17.04 us/round`); signed `int32`/`__int128`-checked C++20 controller; 256K 3-tier `AgSpec` escaped arenas; `< 2 MB` GPU recycling table. |
| Runtime Plugins & Composites | `w4a4_{linear,mlp_*}`, `w4a8_linear`, `w4a16_*`, `vllm_w4a4_*`, `vllm_w4a16_linear` | `python/blackwell_nvfp4/ops/*.py`, `python/blackwell_nvfp4/integrations/{sglang,vllm}/` | Zero-overlay auto-discovery via `sglang.srt.plugins` and `vllm.general_plugins` (`vllm-rs` intact); `torch.compile(dynamic=True)` safe. |

</details>

## Repository Layout

```text
blackwell-nvfp4/
├── pyproject.toml, CMakeLists.txt, cmake/    # scikit-build-core + CMake/Ninja cp311-abi3 build (sm_120a)
├── csrc/
│   ├── common/, kernels/, bindings/          # 15 C++/CUDA TUs registering 114 native SM120a ops
│   └── cpu/{suffix_matcher,step_controller}.*# Native 256K escaped suffix matcher & C++20 step controller
├── python/blackwell_nvfp4/                   # Package API, FakeTensor impls, CLI, SGLang & vLLM plugins
├── sglang_overlays/python/                   # Full Muse-Glimmer hybrid speculative, FP8 prefill & NVFP4 KV stack
├── scripts/                                  # serve.sh, verify_tables.py, verify_v03_tables.py, render_hero_chart.py
├── benchmarks/                               # Benchmark runners and raw JSON receipts in results/ & results/v03/
├── tests/                                    # opcheck, CUDA graph, FakeTensor, parity, attention, suffix & contract tests
└── docs/{ARCHITECTURE,V03_FRONTIER_REPORT}.md# Kernel design, hardware ceilings, CUPTI waterfalls & full v0.3 report
```

## License

MIT + NO CLAUDE License (`MITNC-1.0`, `LicenseRef-MITNC-1.0`). See [LICENSE](LICENSE).
