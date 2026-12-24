// Fused C++20 Speculative Step Controller (< 8 us zero-allocation host metadata).
//
// Computes `qo_indptr`, `kv_indptr`, `swa_kv_indptr`, `positions`, optional
// compact `active_tokens_out`, and concurrency-aware dynamic `K` bucket
// (`bs * K <= max_token_budget`, default 192) directly over raw pinned CPU
// pointers with zero `.tolist()`, `.item()`, or Python `torch.cumsum` overhead.
//
// Compiles cleanly standalone with `c++ -O3 -std=c++20 -Wall -Wextra -Werror`
// (zero PyTorch dependency unless BLACKWELL_NVFP4_WITH_TORCH is defined) plus
// C-ABI exports for ctypes fallback.

#pragma once

#include <cstddef>
#include <cstdint>

#if defined(_WIN32)
#define BWNVFP4_STEP_EXPORT __declspec(dllexport)
#else
#define BWNVFP4_STEP_EXPORT __attribute__((visibility("default")))
#endif

namespace blackwell_nvfp4 {

inline constexpr int32_t kSpecDefaultTokenBudget = 192;

// Dynamic K bucket IDs for graph-capture dispatch tables:
//   0: K <= 4
//   1: K <= 8
//   2: K <= 16
//   3: K <= 32
//   4: K > 32 (up to 64)
struct SpecStepResult {
  int32_t effective_k;
  int32_t k_bucket_id;
  int32_t total_qo_tokens;
  int32_t total_kv_tokens;
  int32_t total_swa_kv_tokens;
};

// Select concurrency-aware effective speculative width `K` enforcing both
// concurrency tier caps (`bs<=2 -> 64`, `bs<=8 -> 16`, `bs<=16 -> 8`,
// `bs>=17 -> 4`) and global token budget (`bs * K <= max_token_budget`).
inline int32_t select_dynamic_spec_k(
    int32_t bs,
    int32_t requested_k,
    bool adaptive_k = true,
    int32_t max_token_budget = kSpecDefaultTokenBudget) noexcept {
  if (requested_k <= 1) {
    return 1;
  }
  if (!adaptive_k || bs <= 0) {
    return requested_k;
  }
  const int32_t tier_cap =
      (bs <= 2) ? 64 : ((bs <= 8) ? 16 : ((bs <= 16) ? 8 : 4));
  const int32_t budget = (max_token_budget > 0) ? max_token_budget : kSpecDefaultTokenBudget;
  const int32_t budget_cap = (budget >= bs) ? (budget / bs) : 1;
  int32_t cap = (tier_cap < budget_cap) ? tier_cap : budget_cap;
  if (cap < 1) {
    cap = 1;
  }
  return (requested_k < cap) ? requested_k : cap;
}

inline int32_t spec_k_to_bucket_id(int32_t effective_k) noexcept {
  if (effective_k <= 4) return 0;
  if (effective_k <= 8) return 1;
  if (effective_k <= 16) return 2;
  if (effective_k <= 32) return 3;
  return 4;
}

// Single-pass, zero-allocation raw pointer step metadata builder (int32 inputs/outputs).
//
// Pointer contracts:
//   - `pinned_tokens`: optional (nullptr allowed); when non-null and
//     `active_tokens_out != nullptr`, copies `effective_k` tokens per request
//     from stride `token_stride` (`>= effective_k`) into contiguous `[bs * effective_k]`.
//   - `pinned_lens`: required, length `bs`, cached KV len per request before draft
//     (or including draft when `lens_include_draft == true`).
//   - `prefix_lens`: optional (nullptr allowed), length `bs`, explicit base position
//     for request `i`; when nullptr or negative, uses `seq_kv_i - effective_k`.
//   - `qo_indptr`, `kv_indptr`, `swa_kv_indptr`: required, length `bs + 1`.
//   - `positions`: required, length `bs * effective_k`.
SpecStepResult fused_spec_step_prepare_i32(
    const int32_t* __restrict pinned_tokens,
    int32_t token_stride,
    const int32_t* __restrict pinned_lens,
    const int32_t* __restrict prefix_lens,
    int32_t max_kv_len,
    int32_t bs,
    int32_t requested_k,
    int32_t swa_window,
    int32_t* __restrict qo_indptr,
    int32_t* __restrict kv_indptr,
    int32_t* __restrict swa_kv_indptr,
    int32_t* __restrict positions,
    int32_t* __restrict active_tokens_out,
    bool adaptive_k = true,
    bool lens_include_draft = false,
    int32_t max_token_budget = kSpecDefaultTokenBudget) noexcept;

// Mixed int64 input / int32 output overload for PyTorch int64 metadata tensors.
SpecStepResult fused_spec_step_prepare_i64_in(
    const int64_t* __restrict pinned_tokens,
    int32_t token_stride,
    const int64_t* __restrict pinned_lens,
    const int64_t* __restrict prefix_lens,
    int32_t max_kv_len,
    int32_t bs,
    int32_t requested_k,
    int32_t swa_window,
    int32_t* __restrict qo_indptr,
    int32_t* __restrict kv_indptr,
    int32_t* __restrict swa_kv_indptr,
    int32_t* __restrict positions,
    int32_t* __restrict active_tokens_out,
    bool adaptive_k = true,
    bool lens_include_draft = false,
    int32_t max_token_budget = kSpecDefaultTokenBudget) noexcept;

struct VerifyPlanResult {
  int32_t max_kv_len;
  int64_t total_kv_tokens;
  int64_t packed_total_bytes;
};

// Single-pass, zero-allocation FlashInfer verify-plan & draft host metadata
// builder (int32/int64 prefix_lens -> kv_lens, kv_indptr, packed_indptr).
//
// For each row i in [0, bs):
//   clamped = (eff_window > 0 && prefix_lens[i] > eff_window) ? eff_window : prefix_lens[i]
//   kv_len  = clamped + verify_width
//   packed  = (kv_len > 0 && verify_width > 0) ? ((int64_t(kv_len) * verify_width + 7) / 8) : 0
// Any of `kv_lens_out`, `kv_indptr_out`, `packed_indptr_out` may be nullptr.
VerifyPlanResult fused_verify_plan_prepare_i32(
    const int32_t* __restrict prefix_lens,
    int32_t bs,
    int32_t verify_width,
    int32_t eff_window,
    int32_t* __restrict kv_lens_out,
    int32_t* __restrict kv_indptr_out,
    int32_t* __restrict packed_indptr_out) noexcept;

VerifyPlanResult fused_verify_plan_prepare_i64_in(
    const int64_t* __restrict prefix_lens,
    int32_t bs,
    int32_t verify_width,
    int32_t eff_window,
    int32_t* __restrict kv_lens_out,
    int32_t* __restrict kv_indptr_out,
    int32_t* __restrict packed_indptr_out) noexcept;

}  // namespace blackwell_nvfp4

extern "C" {

BWNVFP4_STEP_EXPORT void bwnvfp4_fused_spec_step_prepare_i32(
    const int32_t* pinned_tokens,
    int32_t token_stride,
    const int32_t* pinned_lens,
    const int32_t* prefix_lens,
    int32_t max_kv_len,
    int32_t bs,
    int32_t requested_k,
    int32_t swa_window,
    int32_t* qo_indptr,
    int32_t* kv_indptr,
    int32_t* swa_kv_indptr,
    int32_t* positions,
    int32_t* active_tokens_out,
    int32_t adaptive_k,
    int32_t lens_include_draft,
    int32_t max_token_budget,
    int32_t* out_effective_k,
    int32_t* out_k_bucket_id,
    int32_t* out_total_qo_tokens,
    int32_t* out_total_kv_tokens) noexcept;

BWNVFP4_STEP_EXPORT void bwnvfp4_fused_verify_plan_prepare_i32(
    const int32_t* prefix_lens,
    int32_t bs,
    int32_t verify_width,
    int32_t eff_window,
    int32_t* kv_lens_out,
    int32_t* kv_indptr_out,
    int32_t* packed_indptr_out,
    int32_t* out_max_kv_len,
    int64_t* out_total_kv_tokens,
    int64_t* out_packed_total_bytes) noexcept;

BWNVFP4_STEP_EXPORT void bwnvfp4_fused_verify_plan_prepare_i64(
    const int64_t* prefix_lens,
    int32_t bs,
    int32_t verify_width,
    int32_t eff_window,
    int32_t* kv_lens_out,
    int32_t* kv_indptr_out,
    int32_t* packed_indptr_out,
    int32_t* out_max_kv_len,
    int64_t* out_total_kv_tokens,
    int64_t* out_packed_total_bytes) noexcept;

}  // extern "C"
