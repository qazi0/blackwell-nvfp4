// Fused C++20 Speculative Step Controller implementation, C-ABI exports, and
// PyTorch TORCH_LIBRARY_FRAGMENT(blackwell_turbo, m) bindings.

#include "step_controller.hpp"

#include <cstring>
#include <limits>

#if !defined(BLACKWELL_TURBO_WITH_TORCH) && defined(TORCH_API_INCLUDE_EXTENSION_H)
#define BLACKWELL_TURBO_WITH_TORCH 1
#endif

#ifdef BLACKWELL_TURBO_WITH_TORCH
#include <ATen/ATen.h>
#include <optional>
#include <torch/library.h>
#include <tuple>
#endif

namespace blackwell_turbo {

namespace {

template <typename LenT, typename TokT>
inline SpecStepResult fused_spec_step_prepare_impl(
    const TokT* __restrict pinned_tokens,
    int32_t token_stride,
    const LenT* __restrict pinned_lens,
    const LenT* __restrict prefix_lens,
    int32_t max_kv_len,
    int32_t bs,
    int32_t requested_k,
    int32_t swa_window,
    int32_t* __restrict qo_indptr,
    int32_t* __restrict kv_indptr,
    int32_t* __restrict swa_kv_indptr,
    int32_t* __restrict positions,
    int32_t* __restrict active_tokens_out,
    bool adaptive_k,
    bool lens_include_draft,
    int32_t max_token_budget) noexcept {
  if (bs <= 0) {
    if (qo_indptr != nullptr) qo_indptr[0] = 0;
    if (kv_indptr != nullptr) kv_indptr[0] = 0;
    if (swa_kv_indptr != nullptr) swa_kv_indptr[0] = 0;
    const int32_t eff_k = select_dynamic_spec_k(0, requested_k, adaptive_k, max_token_budget);
    return {eff_k, spec_k_to_bucket_id(eff_k), 0, 0, 0};
  }

  const int32_t eff_k = select_dynamic_spec_k(bs, requested_k, adaptive_k, max_token_budget);
  const int32_t bucket_id = spec_k_to_bucket_id(eff_k);
  const bool copy_tokens =
      (pinned_tokens != nullptr) && (active_tokens_out != nullptr) && (token_stride >= eff_k);
  const int32_t swa_span = (swa_window > 0) ? (swa_window + eff_k - 1) : 0;

  int32_t qo_acc = 0;
  int32_t kv_acc = 0;
  int32_t swa_acc = 0;
  qo_indptr[0] = 0;
  kv_indptr[0] = 0;
  swa_kv_indptr[0] = 0;

  for (int32_t i = 0; i < bs; ++i) {
    const int32_t raw_len = static_cast<int32_t>(pinned_lens[i]);
    int32_t seq_kv = lens_include_draft ? raw_len : (raw_len + eff_k);
    if (seq_kv < eff_k) {
      seq_kv = eff_k;
    }
    if (max_kv_len > 0 && seq_kv > max_kv_len) {
      seq_kv = max_kv_len;
    }

    const int32_t swa_kv =
        (swa_span > 0 && seq_kv > swa_span) ? swa_span : seq_kv;

    int32_t base_pos = seq_kv - eff_k;
    if (prefix_lens != nullptr) {
      const int32_t pref = static_cast<int32_t>(prefix_lens[i]);
      if (pref >= 0) {
        base_pos = pref;
      }
    }

    int32_t* pos_row = positions + static_cast<size_t>(i) * static_cast<size_t>(eff_k);
    for (int32_t j = 0; j < eff_k; ++j) {
      pos_row[j] = base_pos + j;
    }

    if (copy_tokens) {
      const TokT* src_row = pinned_tokens + static_cast<size_t>(i) * static_cast<size_t>(token_stride);
      int32_t* dst_row = active_tokens_out + static_cast<size_t>(i) * static_cast<size_t>(eff_k);
      for (int32_t j = 0; j < eff_k; ++j) {
        dst_row[j] = static_cast<int32_t>(src_row[j]);
      }
    }

    qo_acc += eff_k;
    kv_acc += seq_kv;
    swa_acc += swa_kv;
    qo_indptr[i + 1] = qo_acc;
    kv_indptr[i + 1] = kv_acc;
    swa_kv_indptr[i + 1] = swa_acc;
  }

  return {eff_k, bucket_id, qo_acc, kv_acc, swa_acc};
}

template <typename PrefixT>
inline VerifyPlanResult fused_verify_plan_prepare_impl(
    const PrefixT* __restrict prefix_lens,
    int32_t bs,
    int32_t verify_width,
    int32_t eff_window,
    int32_t* __restrict kv_lens_out,
    int32_t* __restrict kv_indptr_out,
    int32_t* __restrict packed_indptr_out) noexcept {
  if (kv_indptr_out != nullptr) kv_indptr_out[0] = 0;
  if (packed_indptr_out != nullptr) packed_indptr_out[0] = 0;
  if (bs <= 0 || prefix_lens == nullptr) {
    return {0, 0, 0};
  }

  const int64_t vw = static_cast<int64_t>(verify_width);
  const int64_t win = static_cast<int64_t>(eff_window);
  int32_t max_kv = 0;
  int64_t kv_acc = 0;
  int64_t packed_acc = 0;
  constexpr __int128 kI32Min = static_cast<__int128>(std::numeric_limits<int32_t>::min());
  constexpr __int128 kI32Max = static_cast<__int128>(std::numeric_limits<int32_t>::max());
  constexpr __int128 kI64Min = static_cast<__int128>(std::numeric_limits<int64_t>::min());
  constexpr __int128 kI64Max = static_cast<__int128>(std::numeric_limits<int64_t>::max());

  __int128 kv_acc_128 = 0;
  __int128 packed_acc_128 = 0;

  for (int32_t i = 0; i < bs; ++i) {
    __int128 p = static_cast<__int128>(prefix_lens[i]);
    if (win > 0 && p > static_cast<__int128>(win)) {
      p = static_cast<__int128>(win);
    }
    __int128 kv_len_128 = p + static_cast<__int128>(vw);
    if (kv_len_128 > kI32Max) kv_len_128 = kI32Max;
    if (kv_len_128 < kI32Min) kv_len_128 = kI32Min;
    const int32_t kv_len = static_cast<int32_t>(kv_len_128);
    if (i == 0 || kv_len > max_kv) {
      max_kv = kv_len;
    }
    if (kv_lens_out != nullptr) {
      kv_lens_out[i] = kv_len;
    }
    kv_acc_128 += kv_len_128;
    if (kv_indptr_out != nullptr) {
      const __int128 clamped_kv =
          (kv_acc_128 > kI32Max) ? kI32Max : ((kv_acc_128 < kI32Min) ? kI32Min : kv_acc_128);
      kv_indptr_out[i + 1] = static_cast<int32_t>(clamped_kv);
    }
    if (packed_indptr_out != nullptr) {
      const __int128 p_bytes = (kv_len_128 > 0 && vw > 0)
                                   ? ((kv_len_128 * static_cast<__int128>(vw) + 7) >> 3)
                                   : 0;
      packed_acc_128 += p_bytes;
      packed_indptr_out[i + 1] =
          static_cast<int32_t>(packed_acc_128 > kI32Max ? kI32Max : packed_acc_128);
    }
  }

  kv_acc = static_cast<int64_t>(
      (kv_acc_128 > kI64Max) ? kI64Max : ((kv_acc_128 < kI64Min) ? kI64Min : kv_acc_128));
  packed_acc = static_cast<int64_t>(
      (packed_acc_128 > kI64Max) ? kI64Max : ((packed_acc_128 < 0) ? 0 : packed_acc_128));

  return {max_kv, kv_acc, packed_acc};
}

}  // namespace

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
    bool adaptive_k,
    bool lens_include_draft,
    int32_t max_token_budget) noexcept {
  return fused_spec_step_prepare_impl<int32_t, int32_t>(
      pinned_tokens,
      token_stride,
      pinned_lens,
      prefix_lens,
      max_kv_len,
      bs,
      requested_k,
      swa_window,
      qo_indptr,
      kv_indptr,
      swa_kv_indptr,
      positions,
      active_tokens_out,
      adaptive_k,
      lens_include_draft,
      max_token_budget);
}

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
    bool adaptive_k,
    bool lens_include_draft,
    int32_t max_token_budget) noexcept {
  return fused_spec_step_prepare_impl<int64_t, int64_t>(
      pinned_tokens,
      token_stride,
      pinned_lens,
      prefix_lens,
      max_kv_len,
      bs,
      requested_k,
      swa_window,
      qo_indptr,
      kv_indptr,
      swa_kv_indptr,
      positions,
      active_tokens_out,
      adaptive_k,
      lens_include_draft,
      max_token_budget);
}

VerifyPlanResult fused_verify_plan_prepare_i32(
    const int32_t* __restrict prefix_lens,
    int32_t bs,
    int32_t verify_width,
    int32_t eff_window,
    int32_t* __restrict kv_lens_out,
    int32_t* __restrict kv_indptr_out,
    int32_t* __restrict packed_indptr_out) noexcept {
  return fused_verify_plan_prepare_impl<int32_t>(
      prefix_lens,
      bs,
      verify_width,
      eff_window,
      kv_lens_out,
      kv_indptr_out,
      packed_indptr_out);
}

VerifyPlanResult fused_verify_plan_prepare_i64_in(
    const int64_t* __restrict prefix_lens,
    int32_t bs,
    int32_t verify_width,
    int32_t eff_window,
    int32_t* __restrict kv_lens_out,
    int32_t* __restrict kv_indptr_out,
    int32_t* __restrict packed_indptr_out) noexcept {
  return fused_verify_plan_prepare_impl<int64_t>(
      prefix_lens,
      bs,
      verify_width,
      eff_window,
      kv_lens_out,
      kv_indptr_out,
      packed_indptr_out);
}

#ifdef BLACKWELL_TURBO_WITH_TORCH
namespace {

inline void check_cpu_i32_out(const at::Tensor& t, const char* name, int64_t min_elems) {
  TORCH_CHECK(t.device().is_cpu(), name, " must be a CPU (pinned) tensor");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(t.scalar_type() == at::kInt, name, " must have dtype int32");
  TORCH_CHECK(t.numel() >= min_elems, name, " too small: need >= ", min_elems, ", got ", t.numel());
}

std::tuple<int64_t, int64_t, int64_t, int64_t> fused_spec_step_prepare_out_impl(
    const at::Tensor& pinned_tokens,
    const at::Tensor& pinned_lens,
    const std::optional<at::Tensor>& prefix_lens,
    int64_t max_kv_len,
    int64_t bs,
    int64_t requested_k,
    int64_t swa_window,
    at::Tensor& qo_indptr,
    at::Tensor& kv_indptr,
    at::Tensor& swa_kv_indptr,
    at::Tensor& positions,
    const std::optional<at::Tensor>& active_tokens_out,
    bool adaptive_k,
    bool lens_include_draft,
    int64_t max_token_budget) {
  TORCH_CHECK(pinned_lens.device().is_cpu() && pinned_lens.is_contiguous(),
              "pinned_lens must be a contiguous CPU tensor");
  TORCH_CHECK(bs >= 0 && pinned_lens.numel() >= bs,
              "pinned_lens must have at least bs=", bs, " elements");
  TORCH_CHECK(requested_k >= 1, "K must be >= 1, got ", requested_k);

  const int32_t eff_k = select_dynamic_spec_k(
      static_cast<int32_t>(bs),
      static_cast<int32_t>(requested_k),
      adaptive_k,
      static_cast<int32_t>(max_token_budget));
  const int64_t total_q = bs * static_cast<int64_t>(eff_k);

  check_cpu_i32_out(qo_indptr, "qo_indptr", bs + 1);
  check_cpu_i32_out(kv_indptr, "kv_indptr", bs + 1);
  check_cpu_i32_out(swa_kv_indptr, "swa_kv_indptr", bs + 1);
  check_cpu_i32_out(positions, "positions", total_q);

  int32_t* active_tok_ptr = nullptr;
  int32_t tok_stride = 0;
  if (active_tokens_out.has_value() && active_tokens_out->defined()) {
    TORCH_CHECK(pinned_tokens.defined(),
                "pinned_tokens must be defined when active_tokens_out is requested");
    TORCH_CHECK(pinned_tokens.device().is_cpu() && pinned_tokens.is_contiguous(),
                "pinned_tokens must be a contiguous CPU tensor");
    check_cpu_i32_out(*active_tokens_out, "active_tokens_out", total_q);
    active_tok_ptr = active_tokens_out->data_ptr<int32_t>();
    tok_stride = (pinned_tokens.dim() >= 2)
                     ? static_cast<int32_t>(pinned_tokens.size(1))
                     : static_cast<int32_t>(requested_k);
    TORCH_CHECK(tok_stride >= eff_k,
                "pinned_tokens stride=", tok_stride, " must be >= effective_k=", eff_k);
    if (bs > 0) {
      if (pinned_tokens.dim() >= 2) {
        TORCH_CHECK(pinned_tokens.size(0) >= bs,
                    "pinned_tokens rows=", pinned_tokens.size(0), " must be >= bs=", bs);
      }
      TORCH_CHECK(pinned_tokens.numel() >= bs * static_cast<int64_t>(tok_stride),
                  "pinned_tokens numel=", pinned_tokens.numel(),
                  " must be >= bs * tok_stride=", bs * static_cast<int64_t>(tok_stride));
    }
  }

  const bool has_pref = prefix_lens.has_value() && prefix_lens->defined() && prefix_lens->numel() > 0;
  if (has_pref) {
    TORCH_CHECK(prefix_lens->device().is_cpu() && prefix_lens->is_contiguous(),
                "prefix_lens must be a contiguous CPU tensor");
    TORCH_CHECK(prefix_lens->numel() >= bs, "prefix_lens must have at least bs elements");
    TORCH_CHECK(prefix_lens->scalar_type() == pinned_lens.scalar_type(),
                "prefix_lens dtype must match pinned_lens dtype");
  }

  SpecStepResult res{};
  if (pinned_lens.scalar_type() == at::kInt) {
    const int32_t* tok_in = nullptr;
    if (active_tok_ptr != nullptr) {
      TORCH_CHECK(pinned_tokens.scalar_type() == at::kInt,
                  "pinned_tokens dtype must match pinned_lens (int32)");
      tok_in = pinned_tokens.data_ptr<int32_t>();
    }
    res = fused_spec_step_prepare_i32(
        tok_in,
        tok_stride,
        pinned_lens.data_ptr<int32_t>(),
        has_pref ? prefix_lens->data_ptr<int32_t>() : nullptr,
        static_cast<int32_t>(max_kv_len),
        static_cast<int32_t>(bs),
        static_cast<int32_t>(requested_k),
        static_cast<int32_t>(swa_window),
        qo_indptr.data_ptr<int32_t>(),
        kv_indptr.data_ptr<int32_t>(),
        swa_kv_indptr.data_ptr<int32_t>(),
        positions.data_ptr<int32_t>(),
        active_tok_ptr,
        adaptive_k,
        lens_include_draft,
        static_cast<int32_t>(max_token_budget));
  } else if (pinned_lens.scalar_type() == at::kLong) {
    const int64_t* tok_in = nullptr;
    if (active_tok_ptr != nullptr) {
      TORCH_CHECK(pinned_tokens.scalar_type() == at::kLong,
                  "pinned_tokens dtype must match pinned_lens (int64)");
      tok_in = pinned_tokens.data_ptr<int64_t>();
    }
    res = fused_spec_step_prepare_i64_in(
        tok_in,
        tok_stride,
        pinned_lens.data_ptr<int64_t>(),
        has_pref ? prefix_lens->data_ptr<int64_t>() : nullptr,
        static_cast<int32_t>(max_kv_len),
        static_cast<int32_t>(bs),
        static_cast<int32_t>(requested_k),
        static_cast<int32_t>(swa_window),
        qo_indptr.data_ptr<int32_t>(),
        kv_indptr.data_ptr<int32_t>(),
        swa_kv_indptr.data_ptr<int32_t>(),
        positions.data_ptr<int32_t>(),
        active_tok_ptr,
        adaptive_k,
        lens_include_draft,
        static_cast<int32_t>(max_token_budget));
  } else {
    TORCH_CHECK(false, "pinned_lens must have dtype int32 or int64");
  }

  return std::make_tuple(
      static_cast<int64_t>(res.effective_k),
      static_cast<int64_t>(res.k_bucket_id),
      static_cast<int64_t>(res.total_qo_tokens),
      static_cast<int64_t>(res.total_kv_tokens));
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, int64_t, int64_t>
fused_spec_step_prepare_impl_alloc(
    const at::Tensor& pinned_tokens,
    const at::Tensor& pinned_lens,
    const std::optional<at::Tensor>& prefix_lens,
    int64_t max_kv_len,
    int64_t bs,
    int64_t requested_k,
    int64_t swa_window,
    bool adaptive_k,
    bool lens_include_draft,
    int64_t max_token_budget) {
  const int32_t eff_k = select_dynamic_spec_k(
      static_cast<int32_t>(bs),
      static_cast<int32_t>(requested_k),
      adaptive_k,
      static_cast<int32_t>(max_token_budget));
  const auto i32_cpu = at::TensorOptions().dtype(at::kInt).device(at::kCPU);
  at::Tensor qo_indptr = at::empty({bs + 1}, i32_cpu);
  at::Tensor kv_indptr = at::empty({bs + 1}, i32_cpu);
  at::Tensor swa_kv_indptr = at::empty({bs + 1}, i32_cpu);
  at::Tensor positions = at::empty({bs * static_cast<int64_t>(eff_k)}, i32_cpu);

  auto ret = fused_spec_step_prepare_out_impl(
      pinned_tokens,
      pinned_lens,
      prefix_lens,
      max_kv_len,
      bs,
      requested_k,
      swa_window,
      qo_indptr,
      kv_indptr,
      swa_kv_indptr,
      positions,
      std::nullopt,
      adaptive_k,
      lens_include_draft,
      max_token_budget);
  return std::make_tuple(
      qo_indptr, kv_indptr, swa_kv_indptr, positions, std::get<0>(ret), std::get<1>(ret));
}

std::tuple<int64_t, int64_t, int64_t> fused_verify_plan_prepare_out_impl(
    const at::Tensor& prefix_lens,
    int64_t bs,
    int64_t verify_width,
    int64_t eff_window,
    const std::optional<at::Tensor>& kv_lens_out,
    const std::optional<at::Tensor>& kv_indptr_out,
    const std::optional<at::Tensor>& packed_indptr_out) {
  TORCH_CHECK(prefix_lens.device().is_cpu(), "prefix_lens must be a CPU tensor");
  constexpr int64_t kI32Min = static_cast<int64_t>(std::numeric_limits<int32_t>::min());
  constexpr int64_t kI32Max = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
  TORCH_CHECK(bs >= 0 && bs <= kI32Max && prefix_lens.numel() >= bs,
              "bs must be in [0, INT32_MAX] and prefix_lens.numel() >= bs, got bs=", bs);
  TORCH_CHECK(verify_width >= kI32Min && verify_width <= kI32Max,
              "verify_width must fit in int32, got ", verify_width);
  TORCH_CHECK(eff_window >= kI32Min && eff_window <= kI32Max,
              "eff_window must fit in int32, got ", eff_window);

  int32_t* kv_lens_ptr = nullptr;
  if (kv_lens_out.has_value() && kv_lens_out->defined()) {
    check_cpu_i32_out(*kv_lens_out, "kv_lens_out", bs);
    kv_lens_ptr = kv_lens_out->data_ptr<int32_t>();
  }
  int32_t* kv_indptr_ptr = nullptr;
  if (kv_indptr_out.has_value() && kv_indptr_out->defined()) {
    check_cpu_i32_out(*kv_indptr_out, "kv_indptr_out", bs + 1);
    kv_indptr_ptr = kv_indptr_out->data_ptr<int32_t>();
  }
  int32_t* packed_indptr_ptr = nullptr;
  if (packed_indptr_out.has_value() && packed_indptr_out->defined()) {
    check_cpu_i32_out(*packed_indptr_out, "packed_indptr_out", bs + 1);
    packed_indptr_ptr = packed_indptr_out->data_ptr<int32_t>();
  }

  const at::Tensor pref_c = prefix_lens.is_contiguous() ? prefix_lens : prefix_lens.contiguous();
  auto validate_no_overflow = [&](auto get_p) {
    int64_t kv_acc = 0;
    int64_t packed_acc = 0;
    for (int64_t i = 0; i < bs; ++i) {
      int64_t p = get_p(i);
      TORCH_CHECK(p >= kI32Min && p <= kI32Max,
                  "prefix_lens[", i, "] overflows int32: ", p);
      if (eff_window > 0 && p > eff_window) {
        p = eff_window;
      }
      const int64_t kv_len_64 = p + verify_width;
      TORCH_CHECK(kv_len_64 >= kI32Min && kv_len_64 <= kI32Max,
                  "kv_len overflows int32 at i=", i, " (p=", p, ", vw=", verify_width, ")");
      kv_acc += kv_len_64;
      if (kv_indptr_ptr != nullptr) {
        TORCH_CHECK(kv_acc >= kI32Min && kv_acc <= kI32Max,
                    "kv_indptr overflows int32 at i=", i);
      }
      if (packed_indptr_ptr != nullptr && kv_len_64 > 0 && verify_width > 0) {
        TORCH_CHECK(kv_len_64 <= (std::numeric_limits<int64_t>::max() - 7) / verify_width,
                    "packed_indptr bit count overflows int64 at i=", i);
        const int64_t p_bytes = (kv_len_64 * verify_width + 7) >> 3;
        TORCH_CHECK(packed_acc <= kI32Max - p_bytes,
                    "packed_indptr overflows int32 at i=", i);
        packed_acc += p_bytes;
      }
    }
  };
  VerifyPlanResult res{};
  if (pref_c.scalar_type() == at::kInt) {
    const int32_t* p_ptr = pref_c.data_ptr<int32_t>();
    validate_no_overflow([p_ptr](int64_t i) { return static_cast<int64_t>(p_ptr[i]); });
    res = fused_verify_plan_prepare_i32(
        p_ptr,
        static_cast<int32_t>(bs),
        static_cast<int32_t>(verify_width),
        static_cast<int32_t>(eff_window),
        kv_lens_ptr,
        kv_indptr_ptr,
        packed_indptr_ptr);
  } else if (pref_c.scalar_type() == at::kLong) {
    const int64_t* p_ptr = pref_c.data_ptr<int64_t>();
    validate_no_overflow([p_ptr](int64_t i) { return p_ptr[i]; });
    res = fused_verify_plan_prepare_i64_in(
        p_ptr,
        static_cast<int32_t>(bs),
        static_cast<int32_t>(verify_width),
        static_cast<int32_t>(eff_window),
        kv_lens_ptr,
        kv_indptr_ptr,
        packed_indptr_ptr);
  } else {
    TORCH_CHECK(false, "prefix_lens must have dtype int32 or int64");
  }

  return std::make_tuple(
      static_cast<int64_t>(res.max_kv_len),
      res.total_kv_tokens,
      res.packed_total_bytes);
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(blackwell_turbo, m) {
  m.def(
      "fused_spec_step_prepare_out("
      "Tensor pinned_tokens, Tensor pinned_lens, Tensor? prefix_lens, "
      "int max_kv_len, int bs, int K, int swa_window, "
      "Tensor(a!) qo_indptr, Tensor(b!) kv_indptr, Tensor(c!) swa_kv_indptr, "
      "Tensor(d!) positions, Tensor(e!)? active_tokens_out=None, "
      "bool adaptive_k=True, bool lens_include_draft=False, "
      "int max_token_budget=192) -> (int, int, int, int)");
  m.def(
      "fused_spec_step_prepare("
      "Tensor pinned_tokens, Tensor pinned_lens, Tensor? prefix_lens, "
      "int max_kv_len, int bs, int K, int swa_window, "
      "bool adaptive_k=True, bool lens_include_draft=False, "
      "int max_token_budget=192) -> (Tensor, Tensor, Tensor, Tensor, int, int)");
  m.def(
      "fused_verify_plan_prepare_out("
      "Tensor prefix_lens, int bs, int verify_width, int eff_window, "
      "Tensor(a!)? kv_lens_out=None, Tensor(b!)? kv_indptr_out=None, "
      "Tensor(c!)? packed_indptr_out=None) -> (int, int, int)");
}

TORCH_LIBRARY_IMPL(blackwell_turbo, CPU, m) {
  m.impl("fused_spec_step_prepare_out", &blackwell_turbo::fused_spec_step_prepare_out_impl);
  m.impl("fused_spec_step_prepare", &blackwell_turbo::fused_spec_step_prepare_impl_alloc);
  m.impl("fused_verify_plan_prepare_out", &blackwell_turbo::fused_verify_plan_prepare_out_impl);
}
#endif  // BLACKWELL_TURBO_WITH_TORCH

}  // namespace blackwell_turbo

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
    int32_t* out_total_kv_tokens) noexcept {
  const blackwell_turbo::SpecStepResult r = blackwell_turbo::fused_spec_step_prepare_i32(
      pinned_tokens,
      token_stride,
      pinned_lens,
      prefix_lens,
      max_kv_len,
      bs,
      requested_k,
      swa_window,
      qo_indptr,
      kv_indptr,
      swa_kv_indptr,
      positions,
      active_tokens_out,
      adaptive_k != 0,
      lens_include_draft != 0,
      max_token_budget);
  if (out_effective_k != nullptr) *out_effective_k = r.effective_k;
  if (out_k_bucket_id != nullptr) *out_k_bucket_id = r.k_bucket_id;
  if (out_total_qo_tokens != nullptr) *out_total_qo_tokens = r.total_qo_tokens;
  if (out_total_kv_tokens != nullptr) *out_total_kv_tokens = r.total_kv_tokens;
}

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
    int64_t* out_packed_total_bytes) noexcept {
  const blackwell_turbo::VerifyPlanResult r = blackwell_turbo::fused_verify_plan_prepare_i32(
      prefix_lens,
      bs,
      verify_width,
      eff_window,
      kv_lens_out,
      kv_indptr_out,
      packed_indptr_out);
  if (out_max_kv_len != nullptr) *out_max_kv_len = r.max_kv_len;
  if (out_total_kv_tokens != nullptr) *out_total_kv_tokens = r.total_kv_tokens;
  if (out_packed_total_bytes != nullptr) *out_packed_total_bytes = r.packed_total_bytes;
}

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
    int64_t* out_packed_total_bytes) noexcept {
  const blackwell_turbo::VerifyPlanResult r = blackwell_turbo::fused_verify_plan_prepare_i64_in(
      prefix_lens,
      bs,
      verify_width,
      eff_window,
      kv_lens_out,
      kv_indptr_out,
      packed_indptr_out);
  if (out_max_kv_len != nullptr) *out_max_kv_len = r.max_kv_len;
  if (out_total_kv_tokens != nullptr) *out_total_kv_tokens = r.total_kv_tokens;
  if (out_packed_total_bytes != nullptr) *out_packed_total_bytes = r.packed_total_bytes;
}

}  // extern "C"
