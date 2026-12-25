# Frontier DFlash-2 / DFlash-3 Algorithmic And SM120a Physics Experiments

**Hardware:** `1x` NVIDIA RTX PRO 6000 Blackwell Server Edition (`sm_120a` / GB202, `188` SMs, `128 MB` L2 / `80 MB` max persisting L2, `97,887 MiB` GDDR7, `600 W` stock).
**Models:** `Muse-Glimmer-1.5-30B-NVFP4` (`52` dense layers: `39` SWA-2048 + `13` Global NoPE) + `Muse-Glimmer-1.5-30B-NVFP4-Assistant` (`DFlash2DraftModel`, `5` non-causal SWA-2048 layers, `block_size=16`, `conv_kernel_size=2`, `conv_group_size=16`, `selector_rank=256`, `selector_top_k=16`).
**Prototype And Harness:** `sglang_overlays/python/muse_dflash_cascade.py`, `benchmarks/exp_dflash_frontier.py`.
**Raw Receipts:** `benchmarks/results/exp_dflash_frontier_l2.json` and `benchmarks/results/dflash_frontier/*.json` (`29` numbered live run files: `01`-`18` and `20`-`30`; `19` was skipped; the 30th JSON file in `dflash_frontier/` is an identical copy of `exp_dflash_frontier_l2.json`). These `29` numbered live files comprise `25` `F_fresh_low` runs (`--disable-radix-cache`, `temperature=0.0`, `reasoning_effort=low`, `MUSE_TURBO_STAGE0_SUFFIX=0`) and `7` **quarantined** `context_233k` prompt-echo runs (`16, 17, 18, 21, 23, 24, 30`; `3` files `21, 23, 24` contain both panels).

> [!WARNING]
> **Quarantine Notice On All 7 Frontier `context_233k` Runs (`16, 17, 18, 21, 23, 24, 30`):** Every frontier `context_233k` run had `finish_reason="length"`, `eos_reached=false`, `ast_ok=false`, `content_chars=0`, `echo_detected=true`, and empty `content_sha256` (`e3b0c44298fc...`) because the initial harness passed `reasoning_effort=None` with `max_tokens=256`. All 7 runs are strictly quarantined as prompt-echo failures and excluded from clean-generation claims below.

---

## Executive Summary Of Measured Outcomes (`F_fresh_low` Clean Runs + Isolated L2 Microbench)

| Frontier Experiment | Hypothesis Tested | Measured Silicon Result (`600 W`, `F_fresh_low` Clean Runs Only) | Verdict |
| --- | --- | --- | --- |
| **SGLang Built-In DFlash Opt Flags** | `AUX_OVERLAP=1` + `DRAFT_L2_PREFETCH=1` + `BATCHED_SMALL_COPY=1` (all default OFF in `serve.sh`) | Measured gain on `F_fresh_low` with within-mode bit-identical parity: `K=16` (`24` vs `02`/`01`) `415.04 -> 418.78 tok/s` (**`4/4` bit-identical SHA-256**), `V=64` (`25` vs `04`/`10`) `440.64 -> 444.88 tok/s` (**`4/4` bit-identical SHA-256 vs `04`/`10`**; `0/4` vs `K=16` `01`). (`233K` Run `24` quarantined.) | **SHIP IMMEDIATELY** |
| **Single-Shot Wide Block (`B=24` Linear)** | Does pretrained DFlash-2 generalize past `B=16` in ONE draft pass (`0` extra draft passes)? | **YES in linear mode (`B=24` vs `K=16` linear)**: `P(acc>=17 \| >=16) = 86.7%` (`144/166`), `P(>=20 \| >=16) = 44.0%` (`73/166`), conditional extra `548/166 = +3.301` tokens; linear `tau` `7.865 -> 8.401` (`+6.8%`) for `+0.157 ms` `b1_ms`; native `DFlashWorkerV2` no-telemetry speed **`415.04 -> 426.22 tok/s` mean (`med 411.67 -> 430.11 = +4.5%`)**, `4/4` EOS/AST, **`0/4` SHA-256 parity vs `01`** (`4/4` self-consistent `20 == 21`). `B=32` regresses (`tau=8.290`, `410.28`). `B=24 + V=64` tree was NOT tested here (`233K` runs `21, 23` quarantined). | **LINEAR-ONLY GAIN (do NOT claim bit-identical parity vs `K=16` or ship `B=24 + V=64` from these receipts)** |
| **Confidence-Gated Skip-Tree (`b1_cum_prob`)** | Route high-confidence steps (`AUC=0.912-0.928` on linear runs) to `K=16` linear (`14.06 ms`), uncertain steps to `V=64` tree (`17.36 ms`) | At `theta=0.65` (`26`): `mean 443.71 / med 444.67 / weighted 445.66 tok/s` (`4/4` EOS/AST, zero Stage-0 suffix). **Loses to pure `V=64` + Opt (`25`: `444.88` mean) on mean `tok/s`** (`-1.17`), wins on median (`+13.77`) and marginally on weighted (`+0.13`), matches **`0/4` SHA-256 hashes vs Run `25`** (and `0/4` vs `01`), and incurs per-step `.cpu()`/`.item()` host syncs in `muse_dflash_cascade.py`. (`233K` Run `30` quarantined.) | **DO NOT SHIP BY DEFAULT (evaluate only if tree verify overhead grows and syncs are removed)** |
| **Multi-Block DFlash-2.5 Cascade (2-4 draft passes, Variants A/B/C1/C2/D)** | Chain a 2nd DFlash-2 pass (`+4.57 to +6.77 ms` median `b2_ms`) to extend depth `16 -> 31 -> 46` | **NO (without retraining)**: `ctx_hidden = hidden_norm(fc(target_hidden))` is nearly orthogonal to `draft_hidden` (`cos=0.00687`) and `embed_tokens` (`cos=0.00163`). Missing target hidden states at `[P..P+14]` cut Block-2 survival to `45.5%` at pos 17 (`+0.623 to +1.185` extra tokens -> `310-336 tok/s` unconditional, `383-425 tok/s` gated at `theta=0.80`; Run `14` failed AST `3/4` on `f3_binary_frame_codec`). | **REJECT for pretrained DFlash-2 (needs DFlash-3 self-conditioned training)** |
| **Multi-Future Coherent 2-Branch Forking (`Variant E`)** | Condition 2 branches on `[anchor..d_{k-1}, tok_{a\|b}, MASK*]` at early forks | **NO (without retraining)**: Unmasking intermediate positions `1..k` is out-of-distribution for DFlash-2's 2-tap `DynamicGroupedConv` and bidirectional attention (`fork_mean_accept_len = 3.405`, overall `tau` `10.087 -> 9.239`, speed `441.68 -> 362.96 tok/s`). | **REJECT for pretrained DFlash-2 (use native `V=64` CandidateSelector tree)** |
| **80 MB Hardware Persisting L2 Pinning (`cudaLimitPersistingL2CacheSize`)** | Pin SWA KV (`78 MB`), DFlash conv (`66.6 MB`), or T4A scratch (`14.5 MB`) into `80 MB` persisting L2 | Raw persisted reads hit **`4,871 - 5,384 GB/s` (`3.57x-3.68x`)**, saving `36.9-41.8 us/round` gross. In isolated `218 MB` BF16 streaming GEMM sweeps (without hardware L2 counters), `80 MB` persist adds `+4.10 us` (`M=16`) to `+10.24 us` (`M=32`) per matmul, **extrapolating (`52x`) to `+213.2 to +532.5 us/round`**, and cuBLASLt BF16 conv GEMMs show `1.00x` (`0.0 us` delta). | **REJECT `48-80 MB` carveout (keep 128 MB unified L2 + TMA L2 prefetch)** |

---

## 1. Literature And Live SGLang PR Mining Findings (2026)

1. **Live `sgl-project/sglang` PR Audit:**
   - **PR `#57362`** (*Hoist independent loads and tune PDL triggers across decode kernels*): Moves producer-independent weight/index loads ahead of `griddepcontrol.wait` and fires `griddepcontrol.launch_dependents` earlier across target and DFlash decode kernels (directly transferable to `T4A`/`T4C` PDL boundaries).
   - **PR `#59469`** (*Optimize post-layer-61 prefill tail*): Replaces zero-fill + `all_reduce` in `_gather_fc_columns` with direct `all_gather` on `TP>1` (not applicable to `TP=1`).
   - **PR `#60030`** (*Drop unread per-step work and take verify top-k on vocab shards*): Eliminates ~118 non-model kernel launches around DFlash graph boundaries (`compact_window` launch fusion, single-kernel bonus token gather, skipping unread events, and sharded top-k). Confirms Track 3 priority on removing per-step Python/metadata launches between verify and draft.
   - **PR `#59806`** (*Compact ragged DFlash-2 verification and adaptive draft width on Ascend*): Explores adaptive per-step verification widths and compact aux overlap on Hybrid-SWA Muse-Glimmer-1.5.
   - **Built-in CUDA DFlash Flags Audited In Image (`environ.py`, `dflash_draft_l2_prefetch.py`, `l2_prefetch.cuh`)**: Discovered `SGLANG_OPT_DFLASH_AUX_OVERLAP`, `SGLANG_OPT_DFLASH_DRAFT_L2_PREFETCH` (uses native SM90+/SM120 TMA `cp.async.bulk.prefetch.L2.global` on a side stream), and `SGLANG_OPT_DFLASH_BATCHED_SMALL_COPY` are all `False` by default and omitted from `scripts/serve.sh`.
2. **2026 Block-Diffusion Speculative Decoding Literature:**
   - **DFlash / DFlash-2 (ICML 2026):** Parallel block-diffusion drafting conditioned on multi-layer target hidden states (`[L1, L13, L25, L37, L49]` projected via `fc` into draft KV) + 2-tap `DFlashGroupedConv` + rank-256 Markov `CandidateSelector`.
   - **DDTree (arXiv:2604.12989) & Bastion (Oct 2026):** Best-first optimal prefix trees directly over block-diffusion marginal/Markov lattices (matches our `V=64` `CascadeTreeBuilder` design).
   - **Multi-Future Drafting (arXiv:2611.13017):** Explains single-future collapse on product trees and requires a latent-mixture trained block drafter; our Variant E test confirms pretrained single-anchor DFlash-2 cannot emulate multi-future conditioning zero-shot without retraining.
   - **DFlow (arXiv:2609.06498):** Feeds target hidden states from rejected suffixes forward across rounds via self-conditioned training; our Variant A-D cosine measurements (`cos(ctx_hidden, draft_hidden) = 0.00687`) quantitatively explain why self-conditioned training is required for multi-block chaining.
   - **DSpark & DSpine:** Semi-autoregressive sequential heads + online confidence-scheduled verify (`OnlineAcceptanceEstimator` in SGLang's `dflash_worker_v2.py`) and inter-layer cross-position feature passing.

---

## 2. Experiment 1: Single-Shot Wide Block (`B=24/32`) vs Multi-Block Cascade (`Variants A/B/C1/C2/D`)

All `F_fresh_low` measurements below ran on `1x` RTX PRO 6000 (`600 W`, GPU 1, `--disable-radix-cache`, `MUSE_TURBO_STAGE0_SUFFIX=0` to isolate pure DFlash-2 behavior without Stage-0 suffix confounding) across the 4-prompt `F_fresh_low` benchmark (`f1_spsc_deque`, `f2_token_bucket_limiter`, `f3_binary_frame_codec`, `f4_lru_ttl_cache`, `max_tokens=2048`, `temperature=0.0`, `reasoning_effort=low`).

### 2.1 Complete `F_fresh_low` Experimental Matrix (`25` Runs, Zero Stage-0 Suffix)

Execution paths are labeled explicitly:
- `native`: ran through native SGLang `DFlashWorkerV2` (`MUSE_CASCADE_MODE=off`, no cascade controller telemetry).
- `cascade, no-tel`: ran through `muse_dflash_cascade.py` with `telemetry_path=""` (no CUDA event synchronize, but **NOT zero-sync**: `muse_dflash_cascade.py` still calls `.cpu()` / `.item()` on lines `1201-1202, 2072, 2255, 2283, 2302`, previously `1194-1195, 2059, 2242, 2270, 2289`).
- `cascade, diag`: ran through `muse_dflash_cascade.py` with per-step CUDA event timing telemetry (`_ev_end.synchronize()`).

All stage timing columns (`b1_ms`, `b2_ms`, `ver_ms`, `wall_ms`) report per-step **medians** from the raw telemetry JSON. Note on weighted throughput convention: `exp_dflash_frontier.py` computes `Weighted tok/s` as `sum(completion_tokens) / sum(decode_s)` (including the first token), whereas later benchmark harnesses use `sum(completion_tokens - 1) / sum(decode_s)` (`~0.25 tok/s` lower on these 4-task runs).

| Run ID | Mode / Configuration (Path) | Verify | Mean `tok/s` | Median `tok/s` | Weighted `tok/s` | Mean `tau` | Max `acc` | `>=B` Ceil Rate | `b1_ms` | `b2_ms`* | `ver_ms` | `wall_ms` | EOS / AST | Content SHA-256 Parity |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `01` | Baseline `K=16` (`cascade, diag`) | Linear `K=16` | `410.13` | `405.01` | `406.35` | `7.865` | `16` | `20.77%` | `3.785` | `0.425` | `14.058` | `18.503` | `4/4` / `4/4` | ref `01` |
| `02` | Baseline `K=16` (`native`) | Linear `K=16` | `415.04` | `411.67` | `411.32` | - | - | - | - | - | - | - | `4/4` / `4/4` | **`4/4` vs `01`** |
| `24` | `K=16` + `SGLANG_OPT_DFLASH_*` (`native`) | Linear `K=16` | `418.78` | `414.76` | `415.16` | - | - | - | - | - | - | - | `4/4` / `4/4` | **`4/4` vs `01`** |
| `20` | Single-Shot Wide `B=24` (`cascade, diag`) | Linear `K=24` | `420.40` | `422.59` | `415.43` | **`8.401`** | `24` | `1.17%` | `3.942` | `0.604` | `14.582` | `19.382` | `4/4` / `4/4` | `0/4` vs `01` (`4/4` vs `21`) |
| `21` | Single-Shot Wide `B=24` (`native`) | Linear `K=24` | **`426.22`** | **`430.11`** | **`421.38`** | - | - | - | - | - | - | - | `4/4` / `4/4` | `0/4` vs `01` (`4/4` vs `20`) |
| `22` | Single-Shot Wide `B=32` (`cascade, diag`) | Linear `K=32` | `401.59` | `397.85` | `397.85` | `8.290` | `32` | `0.13%` | `4.007` | `0.708` | `14.838` | `19.823` | `4/4` / `4/4` | `0/4` vs `01` (`4/4` vs `23`) |
| `23` | Single-Shot Wide `B=32` (`native`) | Linear `K=32` | `410.28` | `409.63` | `406.89` | - | - | - | - | - | - | - | `4/4` / `4/4` | `0/4` vs `01` (`4/4` vs `22`) |
| `03` | Single-Block Tree `V=32` (`native`) | Tree `V=32` | `438.45` | `418.16` | `435.33` | - | - | - | - | - | - | - | `4/4` / `4/4` | `0/4` vs `01` (`4/4` vs `11`) |
| `11` | Single-Block Tree `V=32` (`cascade, diag`) | Tree `V=32` | `440.80` | `420.60` | `437.63` | `9.220` | `16` | `28.45%` | `3.712` | `0.406` | `15.777` | `20.296` | `4/4` / `4/4` | `0/4` vs `01` (`4/4` vs `03`) |
| `04` | Single-Block Tree `V=64` (`native`) | Tree `V=64` | `440.64` | `427.54` | `441.38` | - | - | - | - | - | - | - | `4/4` / `4/4` | `0/4` vs `01` (`4/4` vs `10,25`) |
| `10` | Single-Block Tree `V=64` (`cascade, diag`) | Tree `V=64` | `441.68` | `427.55` | `442.28` | **`10.087`** | `16` | **`33.18%`** | `3.725` | `0.414` | `17.358` | `22.053` | `4/4` / `4/4` | `0/4` vs `01` (`4/4` vs `04,25`) |
| `25` | **`V=64` Tree + `SGLANG_OPT_DFLASH_*` (`native`)** | Tree `V=64` | **`444.88`** | `430.90` | `445.53` | - | - | - | - | - | - | - | `4/4` / `4/4` | `0/4` vs `01` (**`4/4` vs `04,10`**) |
| `26` | Skip-Tree `V=64` `th=0.65` + Opt (`cascade, no-tel`) | Adapt `16/64` | `443.71` | **`444.67`** | **`445.66`** | - | - | - | - | - | - | - | `4/4` / `4/4` | `0/4` vs `01`, **`0/4` vs `25`** |
| `27` | Skip-Tree `V=64` `th=0.80` + Opt (`cascade, no-tel`) | Adapt `16/64` | `439.62` | `433.08` | `438.31` | - | - | - | - | - | - | - | `4/4` / `4/4` | `0/4` vs `25` (`4/4` vs `29`) |
| `29` | Skip-Tree `V=64` `th=0.80` + Opt (`cascade, diag`) | Adapt `16/64` | `435.80` | `424.00` | `433.33` | `9.415` | `16` | `29.70%` | `3.763` | `0.388` | `17.308` | `21.847` | `4/4` / `4/4` | `0/4` vs `25` (`4/4` vs `27`) |
| `28` | Skip-Tree `V=64` `th=0.90` + Opt (`cascade, no-tel`) | Adapt `16/64` | `438.25` | `422.11` | `439.76` | - | - | - | - | - | - | - | `4/4` / `4/4` | `0/4` vs `25` |
| `05` | Cascade Var A (`kv_mask`, always, `diag`) | Linear `K=32` | `335.61` | `330.17` | `333.87` | `8.167` | `31` | `22.28%` | `3.786` | `4.566` | `14.836` | `23.449` | `4/4` / `4/4` | `0/4` vs `01` (`4/4` vs `06,08,09`) |
| `06` | Cascade Var B (`denoised_32`, always, `diag`) | Linear `K=32` | `310.03` | `305.73` | `308.27` | `8.181` | `32` | `22.59%` | `3.788` | `6.772` | `14.833` | `25.660` | `4/4` / `4/4` | `0/4` vs `01` (`4/4` vs `05,08,09`) |
| `07` | Cascade Var C1 (`embed_kv`, always, `diag`) | Linear `K=32` | `320.68` | `314.87` | `319.38` | `8.120` | `31` | `23.05%` | `3.783` | `5.728` | `14.819` | `24.588` | `4/4` / `4/4` | `0/4` vs `01` (`3/4` vs `05,06,08,09`) |
| `08` | Cascade Var C2 (`hidden_kv`, always, `diag`) | Linear `K=32` | `325.83` | `319.78` | `324.67` | `8.167` | `27` | `22.66%` | `3.779` | `5.456` | `14.814` | `24.308` | `4/4` / `4/4` | `0/4` vs `01` (`4/4` vs `05,06,09`) |
| `09` | Cascade Var D (`target_kv_only`, always, `diag`) | Linear `K=32` | `325.49` | `325.45` | `324.15` | `8.167` | `24` | `22.78%` | `3.789` | `4.576` | `14.869` | `23.461` | `4/4` / `4/4` | `0/4` vs `01` (`4/4` vs `05,06,08`) |
| `12` | Cascade Var A gated `th=0.80` (`cascade, no-tel`) | Linear `16/32` | `382.55` | `382.85` | `376.44` | - | - | - | - | - | - | - | `4/4` / `4/4` | `0/4` vs `01` |
| `13` | Cascade Var A gated `th=0.80` (`cascade, no-tel`) | Adapt `32/64` | `424.63` | `422.69` | `424.65` | - | - | - | - | - | - | - | `4/4` / `4/4` | `0/4` vs `01` |
| `14` | Cascade Var A gated `th=0.80` (`cascade, diag`) | Tree `V=64` | `401.66` | `385.53` | `400.94` | `9.814` | `27` | `29.16%` | `3.715` | `0.430` | `17.318` | `22.107` | `4/4` / **`3/4` FAIL** | `0/4` vs `01` |
| `15` | Multi-Future Fork Var E `V=64` (`cascade, diag`) | Tree `V=64` | `362.96` | `379.15` | `343.78` | `9.239` | `16` | `29.56%` | `3.709` | `0.421` | `17.328` | `22.029` | `4/4` / `4/4` | `0/4` vs `01` |

*\*Column notes and receipt checks:*
- **`b2_ms` measurement semantics:** `_ev_b1 -> _ev_b2` brackets BOTH `_spine_metrics_from_lattice(...)` (CPU `.cpu()`/`.item()` transfer + spine walk) AND any Block 2 pass. Consequently, single-block diagnostic runs still incur non-zero `b2_ms` (`0.425 ms` on `01`, `0.604 ms` on `20` `B=24`, `0.708 ms` on `22` `B=32`, `0.388 ms` on `29`) even when zero Block 2 draft passes run.
- **Echo & AST checks:** All `25/25` `F_fresh_low` runs had `0/4` prompt echo and `4/4` EOS; `24/25` passed `4/4` AST, while **Run `14` failed AST (`3/4`) on `f3_binary_frame_codec`** (`SyntaxError: cannot delete conditional expression (line 73)`).
- **Completion lengths & hash parity:**
  - `K=16` Runs `01`, `02`, `24` matched **`4/4` bit-identical SHA-256** (`[1787, 1403, 1462, 1856]`).
  - `V=64` Runs `04`, `10`, `25` matched **`4/4` bit-identical SHA-256** with each other (`[1742, 1614, 1380, 1855]`), but `0/4` vs `K=16` (`01`) due to verify-width / tree-mask floating-point reduction-order differences under greedy decoding.
  - `B=24` Runs `20`, `21` matched `4/4` with each other (`[1731, 1423, 1382, 1907]`) and **`0/4` vs Run `01`**.
  - `Skip-Tree` Run `26` (`th=0.65`) matched **`0/4` vs Run `25`** (and `0/4` vs `01`) and trailed Run `25` on mean `tok/s` (`443.71` vs `444.88`).
  - Cascade Runs `05, 06, 08, 09` produced identical completion lengths `[1731, 1423, 1382, 1907]` (`4/4` mutual SHA-256 parity), whereas **Run `07` (`embed_kv`) generated `[1731, 1423, 1382, 1904]`** (`f4_lru_ttl_cache` generated `1,904` vs `1,907`, matching `3/4` hashes with `05/06/08/09`).

### 2.2 Why Single-Shot `B=24` Outperforms 2-Block Cascade: Conditional Survival Curves Past Position 16

Conditioned on accepting at least `16` tokens (`acc >= 16`), computed directly from each diagnostic run's `accept_hist`:

| Mechanism | Extra `b1_ms` / `b2_ms` vs `01` | `P(acc>=17 \| >=16)` | `P(acc>=18 \| >=16)` | `P(acc>=19 \| >=16)` | `P(acc>=20 \| >=16)` | Mean Extra Tokens (`\| >=16`) | Net `tau` Delta vs `K=16` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Single-Shot Wide `B=24` (`20`)** | `+0.157` / `+0.179 ms` | **`86.7%`** (`144/166`) | **`78.3%`** (`130/166`) | **`62.0%`** (`103/166`) | **`44.0%`** (`73/166`) | **`+3.301`** (`548/166`) | **`+0.536` (`+6.8%`)** |
| Single-Shot Wide `B=32` (`22`) | `+0.222` / `+0.283 ms` | `88.5%` (`138/156`) | `78.8%` (`123/156`) | `65.4%` (`102/156`) | `48.1%` (`75/156`) | `+3.615` (`564/156`) | `+0.425` (`+5.4%`)* |
| Cascade Var B (`denoised_32`, `06`) | `+0.003` / `+6.347 ms` | `45.5%` (`81/178`) | `24.2%` (`43/178`) | `16.3%` (`29/178`) | `10.7%` (`19/178`) | `+1.185` (`211/178`) | `+0.316` |
| Cascade Var A (`kv_mask`, `05`) | `+0.001` / `+4.141 ms` | `45.5%` (`80/176`) | `20.5%` (`36/176`) | `14.8%` (`26/176`) | `8.0%` (`14/176`) | `+1.023` (`180/176`) | `+0.302` |
| Cascade Var C2 (`hidden_kv`, `08`) | `-0.006` / `+5.031 ms` | `41.9%` (`75/179`) | `19.0%` (`34/179`) | `11.7%` (`21/179`) | `5.6%` (`10/179`) | `+0.877` (`157/179`) | `+0.302` |
| Cascade Var D (`target_only`, `09`) | `+0.004` / `+4.151 ms` | `42.8%` (`77/180`) | `17.8%` (`32/180`) | `10.6%` (`19/180`) | `5.6%` (`10/180`) | `+0.817` (`147/180`) | `+0.302` |
| Cascade Var C1 (`embed_kv`, `07`) | `-0.002` / `+5.303 ms` | `32.2%` (`59/183`) | `12.6%` (`23/183`) | `6.6%` (`12/183`) | `2.7%` (`5/183`) | `+0.623` (`114/183`) | `+0.255` |

*\*At `B=32`, bidirectional attention over slots `25..32` slightly degrades early-position survival (`P(>=16)` drops from `166/768 = 21.61%` at `B=24` to `156/779 = 20.03%` at `B=32`), so `B=24` yields higher overall `tau` (`8.401` vs `8.290`) and higher native linear decode speed (`426.22` vs `410.28 tok/s`).*

**Root-Cause Hidden-State Geometry Measurement (`01_baseline_k16_diag`):**
- `cos(hidden_norm(fc(target_hidden)), hidden_norm(draft_hidden))` = **`0.00687`** (`norm_ctx = 25.45`, `norm_draft = 37.67`)
- `cos(hidden_norm(fc(target_hidden)), hidden_norm(embed_tokens))` = **`0.00163`** (`norm_embed = 5.10`)
- Because `fc(target_hidden)` projects 5 target transformer layers (`[1, 13, 25, 37, 49]`) into a conditioning subspace orthogonal to both `draft_hidden` (which targets `lm_head`) and `embed_tokens`, any 2nd draft pass at `P+15` lacks true target-conditioned KV for `[P..P+14]`, producing an immediate `86.7% -> 45.5%` accuracy drop at token 17.
- Conversely, Single-Shot Wide `B=24` places all 23 `MASK` tokens inside the trained `[anchor_0, MASK*(B-1)]` format attending directly to `P-1`'s exact target KV across all 5 layers and the 2-tap `DynamicGroupedConv`, sustaining `86.7%` survival at position 17 and `44.0%` at position 20 with no second draft pass.

### 2.3 QUARANTINED: Frontier `context_233k` Prompt-Echo Runs (`16, 17, 18, 21, 23, 24, 30`)

> [!CAUTION]
> **DO NOT CITE AS CLEAN GENERATION.** All 7 `context_233k` runs below failed quality gates (`finish_reason="length"`, `eos_reached=false`, `ast_ok=false`, `echo_detected=true`, `content_chars=0`, empty `content_sha256=e3b0c44298fc...`). Root cause: the original `benchmarks/exp_dflash_frontier.py` sent `reasoning_effort=None` with `max_tokens=256`, causing the model to spend all `256` tokens echoing the prompt header inside `reasoning_content` (`1,132-1,214` chars) without emitting any `content`. `exp_dflash_frontier.py` has now been fixed to default `--reasoning-effort-233k low` and hard-reject empty content and prompt echo in parity checks; clean `233K` measurements require re-running with the fixed harness.

| Run ID | Configuration | Raw Decode `tok/s` (Quarantined) | TTFT (`s`) | Finish | EOS | AST | Echo | Content Chars | Reasoning Chars | Status |
| --- | --- | ---: | ---: | --- | --- | --- | --- | ---: | ---: | --- |
| `16` | Baseline `K=16` Linear | `198.59` | `33.41` | `length` | `false` | `false` | `true` | `0` | `1,168` | **QUARANTINED (prompt echo)** |
| `24` | `K=16` Linear + `SGLANG_OPT_DFLASH_*` | `201.35` | `32.97` | `length` | `false` | `false` | `true` | `0` | `1,168` | **QUARANTINED (prompt echo)** |
| `17` | Tree `V=32` | `188.98` | `33.55` | `length` | `false` | `false` | `true` | `0` | `1,132` | **QUARANTINED (prompt echo)** |
| `21` | Single-Shot Wide `B=24` Linear | `166.24` | `33.03` | `length` | `false` | `false` | `true` | `0` | `1,210` | **QUARANTINED (prompt echo)** |
| `30` | Skip-Tree `V=32` (`th=0.75`) + Opt | `161.28` | `32.97` | `length` | `false` | `false` | `true` | `0` | `1,186` | **QUARANTINED (prompt echo)** |
| `23` | Single-Shot Wide `B=32` Linear | `149.60` | `33.16` | `length` | `false` | `false` | `true` | `0` | `1,177` | **QUARANTINED (prompt echo)** |
| `18` | Tree `V=64` | `131.80` | `34.70` | `length` | `false` | `false` | `true` | `0` | `1,214` | **QUARANTINED (prompt echo)** |

*Diagnostic-only kernel scaling note from quarantined runs `16, 17, 18`:* Median `ver_ms` scaled from `16.496 ms` (`K=16`, 1 FlashInfer 16-row Q-tile) to `22.804 ms` (`V=32`, 2 Q-tiles, `+6.31 ms`) and `31.623 ms` (`V=64`, 4 Q-tiles, `+15.13 ms`). This reflects fixed per-tile `BF16` Global KV bandwidth (`3.20 GB` per Q-tile across 13 Global NoPE layers), but actual `233K` decode throughput and acceptance must be re-measured on clean, non-echo completions once the fixed harness is run.

---

## 3. Experiment 2: Calibration, Ceiling Hits, And Intra-File Self-Suffix On `F_fresh_low`

1. **Acceptance Distribution And `16/16` Ceiling Hit Rate:**
   - Linear `K=16` (`01`, `828` steps): `41.1%` (`340/828`) of rounds reject within positions `1..4`, while **`20.77%` (`172/828`) hit the `16/16` ceiling**.
   - Tree `V=32` (`11`, `710` steps): early rejections (`1..4`) drop from `41.1% -> 30.4%` (`216/710`), and **`28.45%` (`202/710`) hit the `16/16` ceiling** (`tau = 9.220`).
   - Tree `V=64` (`10`, `654` steps): early rejections drop further to **`23.1%` (`151/654`)**, and **`33.18%` (`217/654`) hit the `16/16` ceiling** (`tau = 10.087`).
2. **Confidence Gate Calibration (`b1_cum_prob` Predicting `acc >= 16`):**
   - Exact ROC AUC across linear runs `01, 05, 06, 07, 08, 09`: **`0.9116 - 0.9278`** (`0.8622` on `V=64` tree Run `10` because tree branches rescue uncertain steps).
   - Operating points (`01_baseline_k16_diag`):
     * `theta = 0.50`: triggers `48.0%`, precision `40.1%`, recall `92.4%`.
     * `theta = 0.65`: triggers `38.7%`, precision `46.9%`, recall `87.2%` (`26`: `mean 443.71 / med 444.67 / weighted 445.66 tok/s`, still below `25`'s `444.88` mean and `0/4` parity vs `25`).
     * `theta = 0.80`: triggers `30.4%`, precision `55.6%`, recall `81.4%`.
3. **Intra-File Self-Suffix Reuse On Zero-Overlap `F_fresh_low` Completions:**
   - Exact 3-gram reuse analysis on saved `F_fresh_low` completions in `benchmarks/results/hybrid_spec/stock_sglang_lf_600w.json` (`f1..f4`, regex tokenizer `\w+|\s+|[^\w\s]` yielding `2,211..2,560` token-proxy spans) shows **`33.2% - 49.3%`** of positions match a prior intra-output 3-gram, with mean continuation **`2.89 - 4.54` spans** (`f4_lru_ttl_cache` hits `49.3%` match rate with `82` spans `>= 16`, consistent with `f4` reaching `485.3 - 529.7 tok/s` across our non-cascade frontier runs `01-04, 10-11, 20-29`).
   - **Actionable Tuning Hypothesis For `muse_hybrid_spec.py`:** Because intra-output 3-gram matches average `2.9 - 4.5` spans, capping Tier B graft length proportionally to `match_len` (e.g., `min(2 * match_len, hybrid_graft_max)` instead of a flat `16` tokens on a 3-gram hit) can preserve `V=32/64` CandidateSelector branching nodes for uncertain fresh-code tokens (requires paired A/B validation before shipping).

---

## 4. Experiment 3: SM120a Hardware Physics (`80 MB` Persisting L2 Pinning)

Measured on `1x` RTX PRO 6000 Blackwell (`sm_120a`, `188` SMs, `L2 = 128.0 MB`, `maxPersist = 80.0 MB`) via `benchmarks/exp_dflash_frontier.py --exp l2` (`benchmarks/results/exp_dflash_frontier_l2.json`), using a `256 MB` read-only streaming thrasher between every round.

> [!NOTE]
> **Microbenchmark Extrapolation Caveat:** Section 4.2 measures an isolated single-matrix (`218 MB` BF16) streaming GEMM with CUDA event timers and **no hardware L2 miss counters** (no Nsight Compute / CUPTI L2 telemetry). The 52-layer round penalty (`+106.1 to +532.5 us/round`) is a linear `52x` extrapolation from that isolated microbenchmark, not an end-to-end 52-layer NVFP4 server sweep.

### 4.1 Raw Persisted Read Bandwidth Under `256 MB` Streaming Thrash

| Workload Buffer | Size (`MB`) | Pin Limit | Reads / Round | Unpinned (`us` / `GB/s`) | Pinned (`us` / `GB/s`) | Gross Delta | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `T4A` Split-K Scratch | `14.5` | `16 MB` | `52x` | `194.0 us` (`4,075 GB/s`) | `189.4 us` (`4,174 GB/s`) | `+4.6 us` | `1.024x` |
| `DFlash-2` Conv Hot 3L | `66.6` | `72 MB` | `1x` | `51.2 us` (`1,364 GB/s`) | `14.3 us` (`4,871 GB/s`) | `+36.9 us` | `3.570x` |
| `DFlash-2` Conv Hot 3L | `66.6` | `72 MB` | `2x` | `61.4 us` (`2,273 GB/s`) | `26.6 us` (`5,246 GB/s`) | `+34.8 us` | `2.308x` |
| `DFlash-2` Conv Hot 3L | `66.6` | `72 MB` | `3x` | `73.7 us` (`2,842 GB/s`) | `38.9 us` (`5,384 GB/s`) | `+34.8 us` | `1.895x` |
| `39L SWA-2048` BF16 KV | `78.0` | `80 MB` | `1x` | `57.3 us` (`1,426 GB/s`) | `15.6 us` (`5,248 GB/s`) | `+41.8 us` | `3.680x` |
| `CandidateSelector` Hot | `64.0` | `68 MB` | `1x` | `48.8 us` (`1,376 GB/s`) | `14.3 us` (`4,681 GB/s`) | `+34.4 us` | `3.400x` |

### 4.2 Real BF16 GEMM Residency And Isolated Streaming-L2 Shrink Tax

| Test | `persist = 0 MB` | `persist = 16 MB` | `persist = 48 MB` | `persist = 80 MB` | Extrapolated `52x` Round Impact (No HW L2 Counters) |
| --- | ---: | ---: | ---: | ---: | --- |
| Real BF16 Conv GEMM (`3L`, `66.5 MB`, `1x / 2x / 3x`) | `51.20 / 72.74 / 94.24 us` | - | - | `51.23 / 72.74 / 94.24 us` (`72 MB` pin) | `-0.03 / 0.00 / 0.00 us` (`1.00x`: cuBLASLt does not gain from persisting L2; normal 128 MB L2 already caches pass 2 at `21.5 us`) |
| Isolated Streaming `218 MB` BF16 GEMM (`M=16`) | `149.50 us` | `149.50 us` (`+0.00`) | `151.55 us` (`+2.05`) | `153.60 us` (`+4.10 us`) | `+213.2 us/round` extrapolated (`52 x +4.10 us`) at `80 MB` pin |
| Isolated Streaming `218 MB` BF16 GEMM (`M=32`) | `161.79 us` | `163.84 us` (`+2.05`) | `167.94 us` (`+6.15`) | `172.03 us` (`+10.24 us`) | `+532.5 us/round` extrapolated (`52 x +10.24 us`) at `80 MB` pin |
| Isolated Streaming `218 MB` BF16 GEMM (`M=64`) | `159.78 us` | `159.74 us` (`-0.04`) | `161.82 us` (`+2.04`) | `161.82 us` (`+2.04 us`) | `+106.1 us/round` extrapolated (`52 x +2.04 us`) at `80 MB` pin |

**Physical Conclusion:** Although RTX PRO 6000 Blackwell's `80 MB` persisting L2 delivers `4.87 - 5.38 TB/s` on pinned raw reads, cuBLASLt BF16 conv GEMMs show `0.0 us` benefit from pinning, and isolated streaming `218 MB` GEMMs slow down by `+2.04 to +10.24 us` per matmul when `48-80 MB` is carved out of the `128 MB` unified L2 (extrapolating `52x` to `+106 to +532 us/round` against at most `41.8 us/round` of raw read savings). Keep the full `128 MB` L2 unpartitioned and enable `SGLANG_OPT_DFLASH_DRAFT_L2_PREFETCH=1` (`cp.async.bulk.prefetch.L2.global`) instead.

---

## 5. Recommended Integration Actions Grounded In Verified Receipts

1. **`scripts/serve.sh` (`muse-turbo`, `muse-speed`, `muse-capacity`)**:
   - Enable `SGLANG_OPT_DFLASH_AUX_OVERLAP=1`, `SGLANG_OPT_DFLASH_DRAFT_L2_PREFETCH=1`, `SGLANG_OPT_DFLASH_BATCHED_SMALL_COPY=1`. Verified on `F_fresh_low` with `4/4` bit-identical content SHA-256 parity within each mode (`K=16`: `415.04 -> 418.78 tok/s`; `V=64` tree: `440.64 -> 444.88 tok/s`).
2. **Wide Single-Shot Block (`B=24`) & Tree Scope Discipline**:
   - Keep `B=16` as the default for `V=64` tree serving (these frontier receipts only prove a linear-mode gain `415.04 -> 426.22 tok/s` with `0/4` SHA-256 parity vs `K=16`, NOT a `B=24 + V=64` tree gain).
   - Do NOT ship `Skip-Tree` (`26`) over pure `V=64` + Opt (`25`) by default (`443.71` vs `444.88` mean `tok/s`, `0/4` SHA-256 parity vs `25`, plus host-sync overhead in `muse_dflash_cascade.py`).
   - Re-measure `233K` context cleanly using the hardened `benchmarks/exp_dflash_frontier.py` (`--reasoning-effort-233k low`, strict non-empty parity gate, isolated per-run telemetry) before making any `233K` throughput claims.
3. **Future DFlash-3 Training Direction (Post-Phase-3):**
   - To unlock true `2-4` block cascading (`depth 31..61`), train DFlash-3 with self-conditioned multi-block KV injection (matching `DFlow` / `DFlash-3` self-conditioning) so Block 2 does not hit the `cos=0.00687` target-hidden orthogonality cliff.
