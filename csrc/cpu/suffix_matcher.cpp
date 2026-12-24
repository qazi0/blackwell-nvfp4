// Bare-metal C++20 Stage-0 suffix / prompt-lookup matcher implementation,
// C-ABI exports, and PyTorch torch.ops.blackwell_nvfp4 registration.

#include "suffix_matcher.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_map>

#if !defined(BLACKWELL_NVFP4_WITH_TORCH) && defined(TORCH_API_INCLUDE_EXTENSION_H)
#define BLACKWELL_NVFP4_WITH_TORCH 1
#endif

#ifdef BLACKWELL_NVFP4_WITH_TORCH
#include <ATen/ATen.h>
#include <torch/library.h>
#endif

namespace blackwell_nvfp4 {

// ---------------------------------------------------------------------------
// FlatGram3Map
// ---------------------------------------------------------------------------

size_t FlatGram3Map::next_pow2(size_t n) noexcept {
  if (n <= 64) {
    return 64;
  }
  size_t p = 64;
  while (p < n) {
    p <<= 1;
  }
  return p;
}

void FlatGram3Map::rehash(size_t new_capacity) {
  new_capacity = next_pow2(new_capacity);
  std::unique_ptr<Bucket[]> new_buckets(new Bucket[new_capacity]);
  // 0xFF fills key = kEmptyKey (~0ULL), first_pos = -1, overflow_idx = -1.
  std::memset(new_buckets.get(), 0xFF, new_capacity * sizeof(Bucket));

  const size_t new_mask = new_capacity - 1u;
  if (capacity_ > 0 && size_ > 0) {
    const Bucket* old_buckets = buckets_.get();
    for (size_t i = 0; i < capacity_; ++i) {
      const Bucket& src = old_buckets[i];
      if (src.key == kEmptyKey) {
        continue;
      }
      size_t idx = static_cast<size_t>(splitmix64_mix(src.key)) & new_mask;
      while (new_buckets[idx].key != kEmptyKey) {
        idx = (idx + 1u) & new_mask;
      }
      new_buckets[idx] = src;
    }
  }

  buckets_ = std::move(new_buckets);
  capacity_ = new_capacity;
  mask_ = new_mask;
  grow_threshold_ = (new_capacity * 7u) / 10u;
}

void FlatGram3Map::promote_or_push(Bucket& b, int32_t pos) {
  if (b.overflow_idx < 0) {
    const int32_t ridx = static_cast<int32_t>(rings_.size());
    Ring16 ring{};
    ring.init_pair(b.first_pos, pos);
    rings_.push_back(ring);
    b.overflow_idx = ridx;
  } else {
    rings_[static_cast<size_t>(b.overflow_idx)].push(pos);
  }
}

void FlatGram3Map::reserve_for_insert(size_t extra_items) {
  if (extra_items == 0) {
    return;
  }
  const size_t target_items = size_ + extra_items;
  if (capacity_ > 0 && target_items <= grow_threshold_) {
    return;
  }
  const size_t needed_cap = (target_items * 10u) / 7u + 1u;
  size_t new_cap = capacity_ > 0 ? capacity_ : size_t{64};
  while (new_cap < needed_cap) {
    new_cap <<= 1;
  }
  rehash(new_cap);
}

void FlatGram3Map::insert_reserved(uint64_t key, int32_t pos) {
  Bucket* buckets = buckets_.get();
  const size_t mask = mask_;
  size_t idx = static_cast<size_t>(splitmix64_mix(key)) & mask;
  while (true) {
    Bucket& b = buckets[idx];
    if (b.key == key) {
      promote_or_push(b, pos);
      return;
    }
    if (b.key == kEmptyKey) {
      b.key = key;
      b.first_pos = pos;
      b.overflow_idx = -1;
      ++size_;
      return;
    }
    idx = (idx + 1u) & mask;
  }
}

void FlatGram3Map::insert_bulk_reserved(const int32_t* base, size_t p0,
                                        size_t end) {
  Bucket* buckets = buckets_.get();
  const size_t mask = mask_;
  const size_t n = end - p0;
  if (n < 64u) {
    for (size_t p = p0; p < end; ++p) {
      const uint64_t key = pack3_tokens(base[p - 2], base[p - 1], base[p]);
      size_t idx = static_cast<size_t>(splitmix64_mix(key)) & mask;
      while (true) {
        Bucket& b = buckets[idx];
        if (b.key == key) {
          promote_or_push(b, static_cast<int32_t>(p));
          break;
        }
        if (b.key == kEmptyKey) {
          b.key = key;
          b.first_pos = static_cast<int32_t>(p);
          b.overflow_idx = -1;
          ++size_;
          break;
        }
        idx = (idx + 1u) & mask;
      }
    }
    return;
  }

  // Software-prefetched 16-ahead pipeline with single 16B bucket cacheline fetch.
  constexpr size_t kPrefetchDist = 16u;
  uint64_t pipe_key[kPrefetchDist];
  size_t pipe_idx[kPrefetchDist];
  int32_t pipe_pos[kPrefetchDist];

  for (size_t i = 0; i < kPrefetchDist; ++i) {
    const size_t p = p0 + i;
    const uint64_t key = pack3_tokens(base[p - 2], base[p - 1], base[p]);
    const size_t idx = static_cast<size_t>(splitmix64_mix(key)) & mask;
    pipe_key[i] = key;
    pipe_idx[i] = idx;
    pipe_pos[i] = static_cast<int32_t>(p);
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(&buckets[idx], 1, 1);
#endif
  }

  size_t slot = 0;
  for (size_t p = p0 + kPrefetchDist; p < end; ++p) {
    const uint64_t key = pipe_key[slot];
    size_t idx = pipe_idx[slot];
    const int32_t pos = pipe_pos[slot];
    while (true) {
      Bucket& b = buckets[idx];
      if (b.key == key) {
        promote_or_push(b, pos);
        break;
      }
      if (b.key == kEmptyKey) {
        b.key = key;
        b.first_pos = pos;
        b.overflow_idx = -1;
        ++size_;
        break;
      }
      idx = (idx + 1u) & mask;
    }

    const uint64_t nkey = pack3_tokens(base[p - 2], base[p - 1], base[p]);
    const size_t nidx = static_cast<size_t>(splitmix64_mix(nkey)) & mask;
    pipe_key[slot] = nkey;
    pipe_idx[slot] = nidx;
    pipe_pos[slot] = static_cast<int32_t>(p);
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(&buckets[nidx], 1, 1);
#endif
    slot = (slot + 1u) & (kPrefetchDist - 1u);
  }

  for (size_t i = 0; i < kPrefetchDist; ++i) {
    const uint64_t key = pipe_key[slot];
    size_t idx = pipe_idx[slot];
    const int32_t pos = pipe_pos[slot];
    while (true) {
      Bucket& b = buckets[idx];
      if (b.key == key) {
        promote_or_push(b, pos);
        break;
      }
      if (b.key == kEmptyKey) {
        b.key = key;
        b.first_pos = pos;
        b.overflow_idx = -1;
        ++size_;
        break;
      }
      idx = (idx + 1u) & mask;
    }
    slot = (slot + 1u) & (kPrefetchDist - 1u);
  }
}

void FlatGram3Map::insert(uint64_t key, int32_t pos) {
  if (size_ >= grow_threshold_) {
    rehash(capacity_ == 0 ? 64u : capacity_ * 2u);
  }
  insert_reserved(key, pos);
}

FlatGram3Map::LookupResult FlatGram3Map::find(uint64_t key) const noexcept {
  LookupResult out{};
  if (size_ == 0) {
    return out;
  }
  const Bucket* buckets = buckets_.get();
  const size_t mask = mask_;
  size_t idx = static_cast<size_t>(splitmix64_mix(key)) & mask;
  while (true) {
    const Bucket& b = buckets[idx];
    if (b.key == key) {
      out.found = true;
      if (b.overflow_idx >= 0) {
        out.ring = &rings_[static_cast<size_t>(b.overflow_idx)];
      } else {
        out.single_pos = b.first_pos;
      }
      return out;
    }
    if (b.key == kEmptyKey) {
      return out;
    }
    idx = (idx + 1u) & mask;
  }
}

void FlatGram3Map::clear_and_maybe_shrink(size_t max_retained_capacity) {
  size_ = 0;
  rings_.clear();
  if (rings_.capacity() > max_retained_capacity) {
    std::vector<Ring16>().swap(rings_);
  }
  if (capacity_ == 0) {
    return;
  }
  if (capacity_ > max_retained_capacity) {
    buckets_.reset();
    capacity_ = 0;
    mask_ = 0;
    grow_threshold_ = 0;
  } else {
    std::memset(buckets_.get(), 0xFF, capacity_ * sizeof(Bucket));
  }
}

// ---------------------------------------------------------------------------
// SuffixMatcherEngine::ReqKeyMap
// ---------------------------------------------------------------------------

SuffixMatcherEngine::ReqKeyMap::ReqKeyMap(size_t max_requests) {
  size_t cap = 16;
  const size_t min_cap = std::max<size_t>(16u, max_requests * 2u + 8u);
  while (cap < min_cap) {
    cap <<= 1;
  }
  buckets_.resize(cap);
  mask_ = cap - 1u;
}

uint32_t SuffixMatcherEngine::ReqKeyMap::find(int64_t key) const noexcept {
  size_t idx = static_cast<size_t>(splitmix64_mix(static_cast<uint64_t>(key))) & mask_;
  while (buckets_[idx].occupied) {
    if (buckets_[idx].key == key) {
      return buckets_[idx].slot;
    }
    idx = (idx + 1u) & mask_;
  }
  return kInvalidSlot;
}

void SuffixMatcherEngine::ReqKeyMap::insert(int64_t key, uint32_t slot) noexcept {
  size_t idx = static_cast<size_t>(splitmix64_mix(static_cast<uint64_t>(key))) & mask_;
  while (buckets_[idx].occupied) {
    if (buckets_[idx].key == key) {
      buckets_[idx].slot = slot;
      return;
    }
    idx = (idx + 1u) & mask_;
  }
  buckets_[idx].key = key;
  buckets_[idx].slot = slot;
  buckets_[idx].occupied = 1;
}

void SuffixMatcherEngine::ReqKeyMap::erase(int64_t key) noexcept {
  size_t idx = static_cast<size_t>(splitmix64_mix(static_cast<uint64_t>(key))) & mask_;
  while (buckets_[idx].occupied) {
    if (buckets_[idx].key == key) {
      // Backward-shift deletion keeps the table tombstone-free forever.
      size_t hole = idx;
      size_t cur = (hole + 1u) & mask_;
      while (buckets_[cur].occupied) {
        const size_t natural =
            static_cast<size_t>(
                splitmix64_mix(static_cast<uint64_t>(buckets_[cur].key))) &
            mask_;
        const size_t dist_cur = (cur - natural) & mask_;
        const size_t dist_hole = (cur - hole) & mask_;
        if (dist_cur >= dist_hole) {
          buckets_[hole] = buckets_[cur];
          hole = cur;
        }
        cur = (cur + 1u) & mask_;
      }
      buckets_[hole].occupied = 0;
      buckets_[hole].slot = kInvalidSlot;
      buckets_[hole].key = 0;
      return;
    }
    idx = (idx + 1u) & mask_;
  }
}

void SuffixMatcherEngine::ReqKeyMap::clear() noexcept {
  for (auto& b : buckets_) {
    b.occupied = 0;
    b.slot = kInvalidSlot;
    b.key = 0;
  }
}

// ---------------------------------------------------------------------------
// SuffixMatcherEngine
// ---------------------------------------------------------------------------

SuffixMatcherEngine::SuffixMatcherEngine(int64_t max_requests,
                                         int64_t max_prompt_tokens)
    : max_requests_(std::max<int64_t>(1, max_requests)),
      max_prompt_tokens_(std::max<int64_t>(0, max_prompt_tokens)),
      slots_(static_cast<size_t>(max_requests_)),
      req_map_(static_cast<size_t>(max_requests_)) {
  free_slots_.reserve(static_cast<size_t>(max_requests_));
  for (int64_t i = max_requests_ - 1; i >= 0; --i) {
    free_slots_.push_back(static_cast<uint32_t>(i));
  }
}

void SuffixMatcherEngine::unlink_lru_nolock(uint32_t slot_idx) noexcept {
  RequestSlot& s = slots_[slot_idx];
  if (s.lru_prev != kInvalidSlot) {
    slots_[s.lru_prev].lru_next = s.lru_next;
  } else {
    lru_head_ = s.lru_next;
  }
  if (s.lru_next != kInvalidSlot) {
    slots_[s.lru_next].lru_prev = s.lru_prev;
  } else {
    lru_tail_ = s.lru_prev;
  }
  s.lru_prev = kInvalidSlot;
  s.lru_next = kInvalidSlot;
}

void SuffixMatcherEngine::push_front_lru_nolock(uint32_t slot_idx) noexcept {
  RequestSlot& s = slots_[slot_idx];
  s.lru_prev = kInvalidSlot;
  s.lru_next = lru_head_;
  if (lru_head_ != kInvalidSlot) {
    slots_[lru_head_].lru_prev = slot_idx;
  } else {
    lru_tail_ = slot_idx;
  }
  lru_head_ = slot_idx;
}

void SuffixMatcherEngine::touch_lru_nolock(uint32_t slot_idx) noexcept {
  if (lru_head_ == slot_idx) {
    return;
  }
  unlink_lru_nolock(slot_idx);
  push_front_lru_nolock(slot_idx);
}

uint32_t SuffixMatcherEngine::find_slot_nolock(int64_t req_key) const noexcept {
  return req_map_.find(req_key);
}

uint32_t SuffixMatcherEngine::get_or_create_slot_nolock(int64_t req_key) {
  const uint32_t existing = req_map_.find(req_key);
  if (existing != kInvalidSlot) {
    touch_lru_nolock(existing);
    return existing;
  }

  uint32_t slot_idx = kInvalidSlot;
  if (!free_slots_.empty()) {
    slot_idx = free_slots_.back();
    free_slots_.pop_back();
    ++active_count_;
  } else {
    // Evict least-recently-used tail slot in O(1).
    slot_idx = lru_tail_;
    unlink_lru_nolock(slot_idx);
    req_map_.erase(slots_[slot_idx].req_key);
    slots_[slot_idx].reset();
  }

  RequestSlot& s = slots_[slot_idx];
  s.req_key = req_key;
  s.in_use = true;
  req_map_.insert(req_key, slot_idx);
  push_front_lru_nolock(slot_idx);
  return slot_idx;
}

void SuffixMatcherEngine::erase_nolock(int64_t req_key) {
  const uint32_t slot_idx = req_map_.find(req_key);
  if (slot_idx == kInvalidSlot) {
    return;
  }
  unlink_lru_nolock(slot_idx);
  req_map_.erase(req_key);
  slots_[slot_idx].reset();
  free_slots_.push_back(slot_idx);
  --active_count_;
}

void SuffixMatcherEngine::clear() {
  std::lock_guard<std::mutex> lk(mu_);
  for (auto& s : slots_) {
    if (s.in_use) {
      s.reset();
    }
  }
  req_map_.clear();
  free_slots_.clear();
  free_slots_.reserve(static_cast<size_t>(max_requests_));
  for (int64_t i = max_requests_ - 1; i >= 0; --i) {
    free_slots_.push_back(static_cast<uint32_t>(i));
  }
  lru_head_ = kInvalidSlot;
  lru_tail_ = kInvalidSlot;
  active_count_ = 0;
  session_map_.clear();
  session_lru_.clear();
  workspace_map_.clear();
  workspace_lru_.clear();
}

void SuffixMatcherEngine::erase(int64_t req_key) {
  std::lock_guard<std::mutex> lk(mu_);
  erase_nolock(req_key);
}

namespace {

inline bool ends_with_pattern(const int32_t* data, size_t end_exclusive,
                              const std::vector<int32_t>& pat) noexcept {
  const size_t plen = pat.size();
  if (plen == 0 || end_exclusive < plen) {
    return false;
  }
  const int32_t* tail = data + (end_exclusive - plen);
  if (tail[plen - 1] != pat[plen - 1]) {
    return false;
  }
  for (size_t i = 0; i + 1 < plen; ++i) {
    if (tail[i] != pat[i]) {
      return false;
    }
  }
  return true;
}

}  // namespace

void SuffixMatcherEngine::configure_markers(
    const int64_t* json_open_flat, int64_t json_open_flat_len,
    const int32_t* json_open_lens, int64_t num_json_open,
    const int64_t* divider_flat, int64_t divider_flat_len,
    const int32_t* divider_lens, int64_t num_dividers,
    const int64_t* newline_ids, int64_t num_newline_ids,
    const int64_t* newline_pairs, int64_t num_newline_pairs) {
  MarkerConfig cfg{};
  if (json_open_flat != nullptr && json_open_lens != nullptr && num_json_open > 0) {
    int64_t off = 0;
    for (int64_t p = 0; p < num_json_open; ++p) {
      const int32_t plen = json_open_lens[p];
      if (plen <= 0 || off + plen > json_open_flat_len) {
        if (plen > 0) {
          off += plen;
        }
        continue;
      }
      TokenPattern tp{};
      tp.tokens.resize(static_cast<size_t>(plen));
      for (int32_t j = 0; j < plen; ++j) {
        tp.tokens[static_cast<size_t>(j)] = static_cast<int32_t>(json_open_flat[off + j]);
      }
      off += plen;
      cfg.json_open_patterns.push_back(std::move(tp));
    }
  }
  if (divider_flat != nullptr && divider_lens != nullptr && num_dividers > 0) {
    int64_t off = 0;
    for (int64_t p = 0; p < num_dividers; ++p) {
      const int32_t plen = divider_lens[p];
      if (plen <= 0 || off + plen > divider_flat_len) {
        if (plen > 0) {
          off += plen;
        }
        continue;
      }
      TokenPattern tp{};
      tp.tokens.resize(static_cast<size_t>(plen));
      for (int32_t j = 0; j < plen; ++j) {
        tp.tokens[static_cast<size_t>(j)] = static_cast<int32_t>(divider_flat[off + j]);
      }
      off += plen;
      cfg.divider_patterns.push_back(std::move(tp));
    }
  }
  if (newline_ids != nullptr && num_newline_ids > 0) {
    int32_t max_id = -1;
    for (int64_t i = 0; i < num_newline_ids; ++i) {
      const int64_t id = newline_ids[i];
      if (id >= 0 && id <= static_cast<int64_t>(kSuffixTokenMask)) {
        max_id = std::max<int32_t>(max_id, static_cast<int32_t>(id));
      }
    }
    if (max_id >= 0) {
      cfg.max_newline_id = max_id;
      cfg.newline_bitmap.assign(static_cast<size_t>(max_id >> 6) + 1u, uint64_t{0});
      for (int64_t i = 0; i < num_newline_ids; ++i) {
        const int64_t id = newline_ids[i];
        if (id >= 0 && id <= static_cast<int64_t>(max_id)) {
          const size_t u = static_cast<size_t>(id);
          cfg.newline_bitmap[u >> 6] |= (uint64_t{1} << (u & 63u));
        }
      }
    }
  }
  if (newline_pairs != nullptr && num_newline_pairs > 0) {
    cfg.newline_pairs.reserve(static_cast<size_t>(num_newline_pairs));
    for (int64_t i = 0; i < num_newline_pairs; ++i) {
      const int32_t a = static_cast<int32_t>(newline_pairs[2 * i]);
      const int32_t b = static_cast<int32_t>(newline_pairs[2 * i + 1]);
      if (a >= 0 && b >= 0) {
        cfg.newline_pairs.emplace_back(a, b);
      }
    }
  }
  std::lock_guard<std::mutex> lk(mu_);
  marker_cfg_ = std::move(cfg);
}

template <typename IntT>
void SuffixMatcherEngine::append_slot_nolock(RequestSlot& slot, const IntT* tokens,
                                             int64_t num_tokens, bool is_output) {
  if (num_tokens <= 0 || tokens == nullptr) {
    return;
  }
  auto& toks = slot.tokens;
  const size_t start = toks.size();
  const size_t add = static_cast<size_t>(num_tokens);
  const size_t end = start + add;
  if (toks.capacity() < end) {
    const size_t next_cap = std::max(end, toks.capacity() * 2u);
    toks.reserve(next_cap);
  }
  toks.resize(end);
  int32_t* dst = toks.data() + start;
  for (size_t i = 0; i < add; ++i) {
    dst[i] = static_cast<int32_t>(tokens[i]);
  }

  if (end >= 3u) {
    const size_t p0 = start < 2u ? 2u : start;
    const size_t new_grams = end - p0;
    slot.gram3.reserve_for_insert(new_grams);
    slot.gram3.insert_bulk_reserved(toks.data(), p0, end);
  }

  if (!is_output) {
    return;
  }

  // Update cursor jump miss backoff and advance cursor across accepted bursts.
  if (slot.last_match_was_cursor_jump) {
    if (add <= 1u) {
      slot.cursor_miss_count += 1;
    } else {
      slot.cursor_miss_count = 0;
    }
    slot.last_match_was_cursor_jump = false;
  }
  if (slot.cursor_active && slot.last_step_matched && add > 1u) {
    slot.cursor_pos += static_cast<int32_t>(add - 1u);
  }

  // Promote active copied span on multi-token accepted bursts ONLY when the
  // preceding step actually had a live suffix match (excluding the trailing
  // bonus token, which is often the closing quote or block divider).
  if (slot.last_step_matched && slot.cur_span_output_start >= slot.prompt_len &&
      add >= 2u) {
    const int32_t matched_end = static_cast<int32_t>(start + add - 1u);
    if (matched_end > slot.cur_span_output_start) {
      slot.cur_span_len = matched_end - slot.cur_span_output_start;
      slot.cur_span_miss_tokens = 0;
      if (slot.cur_span_len >= kSuffixAnchorMinSpan) {
        if (slot.anchor_output_start != slot.cur_span_output_start) {
          slot.anchor_consumed = false;
          slot.anchor_triggered = false;
        }
        slot.anchor_output_start = slot.cur_span_output_start;
        slot.anchor_output_end = matched_end;
      }
    }
  }
  slot.last_step_matched = false;

  // Track recent RFC 8259 JSON key-value open boundary (zero hard-coded names)
  // so anchor_output_start snaps cleanly to token 0 of a copied JSON string,
  // and detect general sibling-string / block-divider triggers at the tip.
  const int32_t* base = toks.data();
  if (!marker_cfg_.json_open_patterns.empty()) {
    for (size_t pos = start; pos < end; ++pos) {
      for (const auto& pat : marker_cfg_.json_open_patterns) {
        if (ends_with_pattern(base, pos + 1u, pat.tokens)) {
          slot.last_json_open_end = static_cast<int32_t>(pos + 1u);
          break;
        }
      }
    }
  }

  if (!slot.anchor_consumed && slot.anchor_output_start >= 0 &&
      slot.anchor_output_end > slot.anchor_output_start) {
    const int32_t gap = static_cast<int32_t>(end) - slot.anchor_output_end;
    if (gap >= 1 && gap <= 48) {
      bool triggered = false;
      for (const auto& pat : marker_cfg_.divider_patterns) {
        if (ends_with_pattern(base, end, pat.tokens)) {
          triggered = true;
          break;
        }
      }
      if (!triggered && gap >= 2 && gap <= 32) {
        for (const auto& pat : marker_cfg_.json_open_patterns) {
          if (ends_with_pattern(base, end, pat.tokens)) {
            triggered = true;
            break;
          }
        }
      }
      if (triggered) {
        slot.anchor_triggered = true;
      }
    }
  }
}

template <typename IntT>
void SuffixMatcherEngine::seed_nolock(int64_t req_key, const IntT* tokens,
                                      int64_t num_tokens) {
  const uint32_t slot_idx = get_or_create_slot_nolock(req_key);
  RequestSlot& slot = slots_[slot_idx];
  if (slot.prompt_seeded) {
    return;
  }
  if (num_tokens > 0 && tokens != nullptr && max_prompt_tokens_ > 0) {
    const int64_t use_len = std::min(num_tokens, max_prompt_tokens_);
    const IntT* start_ptr = tokens + (num_tokens - use_len);
    append_slot_nolock(slot, start_ptr, use_len, /*is_output=*/false);
    slot.prompt_len = static_cast<int32_t>(slot.tokens.size());
  }
  slot.prompt_seeded = true;
}

template <typename IntT>
void SuffixMatcherEngine::seed_shadow_impl(int64_t req_key, const IntT* tokens,
                                           int64_t num_tokens) {
  if (num_tokens <= 0 || tokens == nullptr || max_prompt_tokens_ <= 0) {
    return;
  }
  // Snapshot slot identity under lock; abort if request does not exist or was erased.
  uint32_t slot_idx = kInvalidSlot;
  uint64_t gen = 0;
  size_t existing_arenas = 0;
  {
    std::lock_guard<std::mutex> lk(mu_);
    slot_idx = find_slot_nolock(req_key);
    if (slot_idx == kInvalidSlot) {
      return;
    }
    gen = slots_[slot_idx].slot_generation;
    existing_arenas = slots_[slot_idx].shadow_arenas.size();
  }
  if (existing_arenas >= static_cast<size_t>(kSuffixMaxShadowArenas)) {
    return;
  }

  // Split input on negative sentinels (-1) so one call can pass 1 or N views,
  // and build each ShadowArena completely outside mu_ (lock-free indexing).
  const int64_t per_arena_cap = max_prompt_tokens_ + 32768;
  std::vector<ShadowArena> built;
  int64_t seg_start = 0;
  while (seg_start < num_tokens &&
         existing_arenas + built.size() < static_cast<size_t>(kSuffixMaxShadowArenas)) {
    while (seg_start < num_tokens && static_cast<int64_t>(tokens[seg_start]) < 0) {
      ++seg_start;
    }
    if (seg_start >= num_tokens) {
      break;
    }
    int64_t seg_end = seg_start;
    while (seg_end < num_tokens && static_cast<int64_t>(tokens[seg_end]) >= 0) {
      ++seg_end;
    }
    const int64_t seg_len = seg_end - seg_start;
    if (seg_len >= 3) {
      const int64_t use_len = std::min(seg_len, per_arena_cap);
      const IntT* src = tokens + (seg_end - use_len);
      ShadowArena arena{};
      arena.tokens.resize(static_cast<size_t>(use_len) + 2u);
      arena.tokens[0] = -1;
      for (int64_t i = 0; i < use_len; ++i) {
        arena.tokens[static_cast<size_t>(i) + 1u] = static_cast<int32_t>(src[i]);
      }
      arena.tokens[static_cast<size_t>(use_len) + 1u] = -1;
      const size_t p0 = 3u;  // indices 1, 2, 3 -> first valid 3-gram ends at 3
      const size_t pend = static_cast<size_t>(use_len) + 1u;
      arena.gram3.reserve_for_insert(pend - p0);
      arena.gram3.insert_bulk_reserved(arena.tokens.data(), p0, pend);
      built.push_back(std::move(arena));
    }
    seg_start = seg_end;
  }

  if (built.empty()) {
    return;
  }

  // Atomic O(1) swap into slot only if the same request generation is still live.
  std::lock_guard<std::mutex> lk(mu_);
  const uint32_t cur_slot = find_slot_nolock(req_key);
  if (cur_slot != slot_idx || !slots_[cur_slot].in_use ||
      slots_[cur_slot].slot_generation != gen) {
    return;
  }
  auto& dst_arenas = slots_[cur_slot].shadow_arenas;
  for (auto& a : built) {
    if (dst_arenas.size() >= static_cast<size_t>(kSuffixMaxShadowArenas)) {
      break;
    }
    dst_arenas.push_back(std::move(a));
  }
}

void SuffixMatcherEngine::seed_i64(int64_t req_key, const int64_t* tokens,
                                   int64_t num_tokens) {
  std::lock_guard<std::mutex> lk(mu_);
  seed_nolock(req_key, tokens, num_tokens);
}

void SuffixMatcherEngine::seed_i32(int64_t req_key, const int32_t* tokens,
                                   int64_t num_tokens) {
  std::lock_guard<std::mutex> lk(mu_);
  seed_nolock(req_key, tokens, num_tokens);
}

void SuffixMatcherEngine::seed_shadow_i64(int64_t req_key, const int64_t* tokens,
                                          int64_t num_tokens) {
  seed_shadow_impl(req_key, tokens, num_tokens);
}

void SuffixMatcherEngine::seed_shadow_i32(int64_t req_key, const int32_t* tokens,
                                          int64_t num_tokens) {
  seed_shadow_impl(req_key, tokens, num_tokens);
}

void SuffixMatcherEngine::append_i64(int64_t req_key, const int64_t* tokens,
                                     int64_t num_tokens) {
  if (num_tokens <= 0 || tokens == nullptr) {
    return;
  }
  std::lock_guard<std::mutex> lk(mu_);
  const uint32_t slot_idx = get_or_create_slot_nolock(req_key);
  append_slot_nolock(slots_[slot_idx], tokens, num_tokens, /*is_output=*/true);
}

void SuffixMatcherEngine::append_i32(int64_t req_key, const int32_t* tokens,
                                     int64_t num_tokens) {
  if (num_tokens <= 0 || tokens == nullptr) {
    return;
  }
  std::lock_guard<std::mutex> lk(mu_);
  const uint32_t slot_idx = get_or_create_slot_nolock(req_key);
  append_slot_nolock(slots_[slot_idx], tokens, num_tokens, /*is_output=*/true);
}

void SuffixMatcherEngine::record_outcome_nolock(int64_t req_key, int32_t mode_id,
                                                int32_t match_len,
                                                int32_t accept_len) {
  if (mode_id == kSuffixModeNone) {
    return;
  }
  const uint32_t slot_idx = find_slot_nolock(req_key);
  if (slot_idx == kInvalidSlot) {
    return;
  }
  touch_lru_nolock(slot_idx);
  RequestSlot& st = slots_[slot_idx];
  if ((mode_id == kSuffixModeTierBGraft || mode_id == kSuffixModeStage0Linear) &&
      match_len > 0) {
    const float obs_cont = static_cast<float>(std::max<int32_t>(0, accept_len - 1));
    const float obs_ratio = obs_cont / static_cast<float>(match_len);
    const float next_alpha =
        kSuffixGraftEmaDecay * st.graft_alpha + (1.0f - kSuffixGraftEmaDecay) * obs_ratio;
    st.graft_alpha = std::clamp(next_alpha, kSuffixGraftAlphaMin, kSuffixGraftAlphaMax);
  }
  if (mode_id == kSuffixModeStage0Linear) {
    if (accept_len < 16) {
      st.stage0_cooldown = (accept_len <= 8) ? 4 : 2;
      st.stage0_streak = 0;
    } else if (accept_len >= 48) {
      st.stage0_streak += 1;
      st.stage0_cooldown = 0;
    } else if (accept_len >= 24) {
      st.stage0_cooldown = 0;
      st.stage0_streak =
          (accept_len >= 32) ? std::max<int32_t>(st.stage0_streak, 1) : 0;
    } else {
      st.stage0_streak = 0;
      st.stage0_cooldown = 1;
    }
  } else {
    if (st.stage0_cooldown > 0) {
      st.stage0_cooldown -= 1;
    }
    if (mode_id == kSuffixModeTierBGraft && accept_len >= 16) {
      st.stage0_cooldown = 0;
      st.stage0_streak = 1;
    } else {
      st.stage0_streak = 0;
    }
  }
}

void SuffixMatcherEngine::record_outcome(int64_t req_key, int32_t mode_id,
                                         int32_t match_len, int32_t accept_len) {
  std::lock_guard<std::mutex> lk(mu_);
  record_outcome_nolock(req_key, mode_id, match_len, accept_len);
}

MatchResult SuffixMatcherEngine::match_one_nolock(int64_t req_key, int64_t anchor_id,
                                                  int32_t max_draft,
                                                  int32_t min_match,
                                                  int64_t* out_cont_tokens) {
  MatchResult res{};
  const uint32_t slot_idx = find_slot_nolock(req_key);
  if (slot_idx == kInvalidSlot) {
    res.aligned = 0;
    return res;
  }
  touch_lru_nolock(slot_idx);
  RequestSlot& st = slots_[slot_idx];
  res.cooldown = st.stage0_cooldown;
  res.streak = st.stage0_streak;

  const auto& toks = st.tokens;
  const int32_t n = static_cast<int32_t>(toks.size());

  if (anchor_id != -1) {
    if (n == 0 || static_cast<int64_t>(toks[static_cast<size_t>(n - 1)]) != anchor_id) {
      res.aligned = 0;
      return res;
    }
  }
  res.aligned = 1;

  if (n < 4 || max_draft <= 0) {
    return res;
  }

  const int32_t* data = toks.data();
  const int32_t last_idx = n - 1;

  // Mechanism 2: General sibling-string / block-divider Step-0 jump into the
  // start of the most recent long copied block (zero hard-coded field names).
  if (st.anchor_triggered && !st.anchor_consumed && st.anchor_output_start >= 0 &&
      st.anchor_output_end > st.anchor_output_start &&
      st.anchor_output_end <= n) {
    st.anchor_triggered = false;
    st.anchor_consumed = true;
    int32_t start = st.anchor_output_start;
    const int32_t limit = st.anchor_output_end;
    // When triggered by a newline-terminated block divider (e.g. `=======\n`),
    // skip any leading newline captured from the opening header (`<<<<<<< SEARCH\n`)
    // so we never emit a spurious double newline on token 0 of the replacement.
    if (marker_cfg_.is_line_end_at(data, last_idx)) {
      while (start < limit && marker_cfg_.is_newline_tok(data[start])) {
        ++start;
      }
    }
    const int32_t cont_len = std::min<int32_t>(max_draft, limit - start);
    if (cont_len > 0) {
      if (out_cont_tokens != nullptr) {
        for (int32_t i = 0; i < cont_len; ++i) {
          out_cont_tokens[i] = static_cast<int64_t>(data[start + i]);
        }
      }
      st.cursor_active = true;
      st.cursor_arena = -1;
      st.cursor_pos = start;
      st.cursor_last_output_len = n;
      st.cursor_miss_count = 0;
      st.last_match_was_cursor_jump = false;
      st.last_step_matched = false;
      st.cur_span_len = 0;
      st.cur_span_output_start = -1;
      res.best_match_len = kSuffixAnchorJumpMatchLen;
      res.cont_len = cont_len;
      return res;
    }
  }

  const int32_t t0 = data[last_idx - 2];
  const int32_t t1 = data[last_idx - 1];
  const int32_t t2 = data[last_idx];
  const uint64_t key = pack3_tokens(t0, t1, t2);

  int32_t best_len = 0;
  int32_t best_pos = -1;
  int32_t best_arena = -1;   // -1 = raw, >=0 = arena index inside source
  int32_t best_source = 0;   // 0=Tier1 req, 1=Tier2 session raw, 2=Tier2 session shadow, 3=Tier3 workspace

  // 1. Search raw prompt + generated output first (wins ties over shadow views).
  const FlatGram3Map::LookupResult raw_lookup = st.gram3.find(key);
  if (raw_lookup.found) {
    if (raw_lookup.ring == nullptr) {
      const int32_t pos = raw_lookup.single_pos;
      if (pos < last_idx && pos >= 2 && data[pos] == t2 && data[pos - 1] == t1 &&
          data[pos - 2] == t0) {
        int32_t mlen = 3;
        const int32_t max_mlen = std::min<int32_t>(kSuffixMaxBackMatch, pos + 1);
        while (mlen < max_mlen && data[pos - mlen] == data[last_idx - mlen]) {
          ++mlen;
        }
        best_len = mlen;
        best_pos = pos;
        best_arena = -1;
      }
    } else {
      const Ring16* candidates = raw_lookup.ring;
      const uint8_t cnt = candidates->count;
      // Scan newest positions first so ties prefer the most recent occurrence.
      for (uint8_t k = 0; k < cnt; ++k) {
        const int32_t pos = candidates->newest(k);
        if (pos >= last_idx || pos < 2) {
          continue;
        }
        if (data[pos] != t2 || data[pos - 1] != t1 || data[pos - 2] != t0) {
          continue;
        }
        int32_t mlen = 3;
        const int32_t max_mlen = std::min<int32_t>(kSuffixMaxBackMatch, pos + 1);
        while (mlen < max_mlen && data[pos - mlen] == data[last_idx - mlen]) {
          ++mlen;
        }
        if (mlen > best_len) {
          best_len = mlen;
          best_pos = pos;
          best_arena = -1;
          if (best_len >= kSuffixMaxBackMatch) {
            break;
          }
        }
      }
    }
  }

  // 2. Mechanism 1: Search format-aware shadow arenas (strict > preserves raw priority).
  if (best_len < kSuffixMaxBackMatch && !st.shadow_arenas.empty()) {
    const int32_t num_arenas = static_cast<int32_t>(st.shadow_arenas.size());
    const int32_t first_arena =
        (st.cursor_arena >= 0 && st.cursor_arena < num_arenas) ? st.cursor_arena : 0;

    auto search_shadow_arena = [&](int32_t a_idx) {
      const ShadowArena& arena = st.shadow_arenas[static_cast<size_t>(a_idx)];
      const FlatGram3Map::LookupResult sh_lookup = arena.gram3.find(key);
      if (!sh_lookup.found) {
        return;
      }
      const int32_t* sdata = arena.tokens.data();
      const int32_t slen = static_cast<int32_t>(arena.tokens.size());
      auto eval_pos = [&](int32_t pos) {
        if (pos < 3 || pos >= slen - 1) {
          return;
        }
        if (sdata[pos] != t2 || sdata[pos - 1] != t1 || sdata[pos - 2] != t0) {
          return;
        }
        int32_t mlen = 3;
        const int32_t max_mlen =
            std::min<int32_t>(kSuffixMaxBackMatch, std::min<int32_t>(pos, last_idx + 1));
        while (mlen < max_mlen && sdata[pos - mlen] >= 0 &&
               sdata[pos - mlen] == data[last_idx - mlen]) {
          ++mlen;
        }
        if (mlen > best_len) {
          best_len = mlen;
          best_pos = pos;
          best_arena = a_idx;
        }
      };
      if (sh_lookup.ring == nullptr) {
        eval_pos(sh_lookup.single_pos);
      } else {
        const Ring16* candidates = sh_lookup.ring;
        const uint8_t cnt = candidates->count;
        for (uint8_t k = 0; k < cnt; ++k) {
          eval_pos(candidates->newest(k));
          if (best_len >= kSuffixMaxBackMatch) {
            break;
          }
        }
      }
    };

    search_shadow_arena(first_arena);
    for (int32_t a = 0; a < num_arenas && best_len < kSuffixMaxBackMatch; ++a) {
      if (a != first_arena) {
        search_shadow_arena(a);
      }
    }
  }

  // 2B. AgSpec Tier-2: Bound Session Arena (strict > preserves Tier-1 priority).
  const SessionEntry* bound_session =
      (st.session_key > 0 && best_len < kSuffixMaxBackMatch)
          ? find_session_nolock(st.session_key)
          : nullptr;
  if (bound_session != nullptr) {
    auto search_framed_buf = [&](const std::vector<int32_t>& buf,
                                 const FlatGram3Map& map,
                                 int32_t src_tag,
                                 int32_t arena_idx) {
      const FlatGram3Map::LookupResult lu = map.find(key);
      if (!lu.found) {
        return;
      }
      const int32_t* sdata = buf.data();
      const int32_t slen = static_cast<int32_t>(buf.size());
      auto eval_p = [&](int32_t pos) {
        if (pos < 3 || pos >= slen - 1) {
          return;
        }
        if (sdata[pos] != t2 || sdata[pos - 1] != t1 || sdata[pos - 2] != t0) {
          return;
        }
        int32_t mlen = 3;
        const int32_t max_mlen =
            std::min<int32_t>(kSuffixMaxBackMatch, std::min<int32_t>(pos, last_idx + 1));
        while (mlen < max_mlen && sdata[pos - mlen] >= 0 &&
               sdata[pos - mlen] == data[last_idx - mlen]) {
          ++mlen;
        }
        if (mlen > best_len) {
          best_len = mlen;
          best_pos = pos;
          best_arena = arena_idx;
          best_source = src_tag;
        }
      };
      if (lu.ring == nullptr) {
        eval_p(lu.single_pos);
      } else {
        const Ring16* cands = lu.ring;
        for (uint8_t k = 0; k < cands->count; ++k) {
          eval_p(cands->newest(k));
          if (best_len >= kSuffixMaxBackMatch) {
            break;
          }
        }
      }
    };

    if (!bound_session->tokens.empty()) {
      search_framed_buf(bound_session->tokens, bound_session->gram3, 1, -1);
    }
    for (int32_t a = 0;
         a < static_cast<int32_t>(bound_session->shadow_arenas.size()) &&
         best_len < kSuffixMaxBackMatch;
         ++a) {
      search_framed_buf(bound_session->shadow_arenas[static_cast<size_t>(a)].tokens,
                        bound_session->shadow_arenas[static_cast<size_t>(a)].gram3, 2, a);
    }
  }

  // 2C. AgSpec Tier-3: Bound Workspace/Repo Arena (queried ONLY when Tiers 1-2 return match_len < 6).
  const WorkspaceEntry* bound_ws =
      (st.workspace_key > 0 && best_len < kSuffixWorkspaceTriggerMaxMatch)
          ? find_workspace_nolock(st.workspace_key)
          : nullptr;
  if (bound_ws != nullptr) {
    for (int32_t a = 0;
         a < static_cast<int32_t>(bound_ws->arenas.size()) &&
         best_len < kSuffixMaxBackMatch;
         ++a) {
      const ShadowArena& arena = bound_ws->arenas[static_cast<size_t>(a)];
      const FlatGram3Map::LookupResult lu = arena.gram3.find(key);
      if (!lu.found) {
        continue;
      }
      const int32_t* sdata = arena.tokens.data();
      const int32_t slen = static_cast<int32_t>(arena.tokens.size());
      auto eval_ws = [&](int32_t pos) {
        if (pos < 3 || pos >= slen - 1) {
          return;
        }
        if (sdata[pos] != t2 || sdata[pos - 1] != t1 || sdata[pos - 2] != t0) {
          return;
        }
        int32_t mlen = 3;
        const int32_t max_mlen =
            std::min<int32_t>(kSuffixMaxBackMatch, std::min<int32_t>(pos, last_idx + 1));
        while (mlen < max_mlen && sdata[pos - mlen] >= 0 &&
               sdata[pos - mlen] == data[last_idx - mlen]) {
          ++mlen;
        }
        if (mlen > best_len) {
          best_len = mlen;
          best_pos = pos;
          best_arena = a;
          best_source = 3;
        }
      };
      if (lu.ring == nullptr) {
        eval_ws(lu.single_pos);
      } else {
        const Ring16* cands = lu.ring;
        for (uint8_t k = 0; k < cands->count; ++k) {
          eval_ws(cands->newest(k));
          if (best_len >= kSuffixMaxBackMatch) {
            break;
          }
        }
      }
    }
  }

  if (best_len >= min_match && best_pos >= 0) {
    // Update long-copied-span tracker for general sibling-string / divider jump.
    const int32_t out_start_candidate = n - best_len;
    if (st.cur_span_len == 0) {
      int32_t snapped_start = out_start_candidate;
      if (st.last_json_open_end >= st.prompt_len &&
          st.last_json_open_end <= out_start_candidate &&
          out_start_candidate - st.last_json_open_end <= 6) {
        snapped_start = st.last_json_open_end;
      }
      if (snapped_start >= st.prompt_len) {
        st.cur_span_output_start = snapped_start;
        st.cur_span_len = n - snapped_start;
      }
    } else if (st.cur_span_output_start >= st.prompt_len) {
      st.cur_span_len = n - st.cur_span_output_start;
    }
    st.cur_span_miss_tokens = 0;
    if (st.cur_span_len >= kSuffixAnchorMinSpan &&
        st.cur_span_output_start >= st.prompt_len) {
      if (st.anchor_output_start != st.cur_span_output_start) {
        st.anchor_consumed = false;
        st.anchor_triggered = false;
      }
      st.anchor_output_start = st.cur_span_output_start;
      st.anchor_output_end = n;
    }

    // Activate / refresh cursor tracker only on strong Tier-1 edit matches
    // so short boilerplate or cross-tier matches never mispoint Tier-1 cursor.
    if (best_source == 0 &&
        ((best_len >= kSuffixCursorMinActivateMatch &&
          st.cur_span_len >= kSuffixCursorMinActivateSpan) ||
         (st.cursor_active && best_len >= min_match))) {
      st.cursor_active = true;
      st.cursor_arena = best_arena;
      st.cursor_pos = best_pos;
      st.cursor_last_output_len = n;
      st.cursor_miss_count = 0;
      st.last_match_was_cursor_jump = false;
    }

    int32_t cont_len = 0;
    if (best_source == 0 && best_arena < 0) {
      const int32_t start = best_pos + 1;
      const int32_t end = std::min<int32_t>(start + max_draft, n);
      cont_len = end - start;
      if (out_cont_tokens != nullptr && cont_len > 0) {
        for (int32_t i = 0; i < cont_len; ++i) {
          out_cont_tokens[i] = static_cast<int64_t>(data[start + i]);
        }
      }
    } else {
      const std::vector<int32_t>* src_vec = nullptr;
      if (best_source == 0) {
        src_vec = &st.shadow_arenas[static_cast<size_t>(best_arena)].tokens;
      } else if (best_source == 1 && bound_session != nullptr) {
        src_vec = &bound_session->tokens;
      } else if (best_source == 2 && bound_session != nullptr) {
        src_vec = &bound_session->shadow_arenas[static_cast<size_t>(best_arena)].tokens;
      } else if (best_source == 3 && bound_ws != nullptr) {
        src_vec = &bound_ws->arenas[static_cast<size_t>(best_arena)].tokens;
      }
      if (src_vec != nullptr) {
        const int32_t* sdata = src_vec->data();
        const int32_t slen = static_cast<int32_t>(src_vec->size());
        const int32_t start = best_pos + 1;
        const int32_t max_end = std::min<int32_t>(start + max_draft, slen);
        while (start + cont_len < max_end && sdata[start + cont_len] >= 0) {
          if (out_cont_tokens != nullptr) {
            out_cont_tokens[cont_len] = static_cast<int64_t>(sdata[start + cont_len]);
          }
          ++cont_len;
        }
      }
    }
    res.best_match_len = best_len;
    res.cont_len = cont_len;
    st.last_step_matched = (cont_len > 0);
    return res;
  }

  // Exact 3-gram missed: track miss distance for span reset.
  st.last_step_matched = false;
  st.cur_span_miss_tokens += 1;
  if (st.cur_span_miss_tokens > 8) {
    st.cur_span_len = 0;
    st.cur_span_output_start = -1;
  }

  // 3. Mechanism 3: Cursor-tracked next-line re-acquisition after localized edits
  //    or line deletions, bounded by max_misses=2 so fresh prose/code pays 0 overhead.
  if (st.cursor_active && st.cursor_miss_count < kSuffixCursorMaxMisses &&
      st.cursor_pos >= 0 && (n - st.cursor_last_output_len) <= kSuffixCursorMaxDrift &&
      marker_cfg_.has_newline_markers()) {
    const int32_t* cbuf = nullptr;
    int32_t cbuf_limit = 0;
    if (st.cursor_arena < 0) {
      cbuf = data;
      // Stay strictly before the current output tail so we never chase ourselves.
      cbuf_limit = std::max<int32_t>(0, last_idx - 2);
    } else if (st.cursor_arena < static_cast<int32_t>(st.shadow_arenas.size())) {
      const auto& stoks = st.shadow_arenas[static_cast<size_t>(st.cursor_arena)].tokens;
      cbuf = stoks.data();
      cbuf_limit = static_cast<int32_t>(stoks.size());
    }

    if (cbuf != nullptr && st.cursor_pos < cbuf_limit) {
      int32_t jump_pos = -1;
      int32_t jump_mlen = min_match;

      // Case 3A: 2-token re-acquire [line_end, cur_tok] (catches 1..N line deletions
      // and first token of next unchanged line with high precision).
      if (last_idx >= 1 && marker_cfg_.is_line_end_at(data, last_idx - 1)) {
        const int32_t prev_nl = data[last_idx - 1];
        const int32_t cur_tok = data[last_idx];
        const int32_t scan_lo = std::max<int32_t>(1, st.cursor_pos);
        const int32_t scan_hi = std::min<int32_t>(cbuf_limit - 1, st.cursor_pos + 256);
        int32_t fallback_pos = -1;
        for (int32_t p = scan_lo; p < scan_hi; ++p) {
          if (cbuf[p] < 0) {
            break;
          }
          if (cbuf[p] == cur_tok && marker_cfg_.is_line_end_at(cbuf, p - 1)) {
            if (cbuf[p - 1] == prev_nl) {
              jump_pos = p;
              break;
            }
            if (fallback_pos < 0) {
              fallback_pos = p;
            }
          }
        }
        if (jump_pos < 0) {
          jump_pos = fallback_pos;
        }
        // Keep jump_mlen at min_match (3) so hybrid controllers (e.g. Muse) route
        // speculative cursor jumps to Tier-B hybrid graft instead of blind Tier-A.
        if (jump_pos >= 0) {
          jump_mlen = min_match;
        }
      }

      // Case 3B: 1-token line-boundary jump right after finishing an edited line
      // (single-shot inside an active replacement block so fresh lines never thrash).
      if (jump_pos < 0 && st.cursor_miss_count == 0 && st.anchor_consumed &&
          marker_cfg_.is_line_end_at(data, last_idx)) {
        const int32_t nl_tok = data[last_idx];
        const bool is_pair =
            !marker_cfg_.is_newline_tok(nl_tok) && last_idx >= 1 &&
            marker_cfg_.is_newline_pair(data[last_idx - 1], nl_tok);
        const int32_t nl_prev = is_pair ? data[last_idx - 1] : -1;
        const int32_t scan_lo = st.cursor_pos + 1;
        const int32_t scan_hi = std::min<int32_t>(cbuf_limit - 1, st.cursor_pos + 160);
        const int32_t any_hi = std::min<int32_t>(cbuf_limit - 1, st.cursor_pos + 96);
        int32_t fallback_any = -1;
        for (int32_t p = scan_lo; p < scan_hi; ++p) {
          if (cbuf[p] < 0) {
            break;
          }
          if (is_pair) {
            if (p >= 1 && cbuf[p - 1] == nl_prev && cbuf[p] == nl_tok) {
              jump_pos = p;
              break;
            }
          } else if (cbuf[p] == nl_tok) {
            jump_pos = p;
            break;
          }
          if (fallback_any < 0 && p < any_hi && marker_cfg_.is_line_end_at(cbuf, p)) {
            fallback_any = p;
          }
        }
        if (jump_pos < 0) {
          jump_pos = fallback_any;
        }
      }

      if (jump_pos >= 0) {
        const int32_t start = jump_pos + 1;
        const int32_t max_end = std::min<int32_t>(start + max_draft, cbuf_limit);
        int32_t cont_len = 0;
        while (start + cont_len < max_end && cbuf[start + cont_len] >= 0) {
          if (out_cont_tokens != nullptr) {
            out_cont_tokens[cont_len] = static_cast<int64_t>(cbuf[start + cont_len]);
          }
          ++cont_len;
        }
        if (cont_len > 0) {
          st.cursor_pos = jump_pos;
          st.last_match_was_cursor_jump = true;
          res.best_match_len = jump_mlen;
          res.cont_len = cont_len;
          return res;
        }
      }
    }
  }

  return res;
}

MatchResult SuffixMatcherEngine::match_one(int64_t req_key, int64_t anchor_id,
                                           int32_t max_draft, int32_t min_match,
                                           int64_t* out_cont_tokens) {
  std::lock_guard<std::mutex> lk(mu_);
  return match_one_nolock(req_key, anchor_id, max_draft, min_match, out_cont_tokens);
}

void SuffixMatcherEngine::match_batch(int64_t batch_size, const int64_t* req_keys,
                                      const int64_t* anchor_ids, int32_t max_draft,
                                      int32_t min_match, int64_t* out_cont_tokens,
                                      int32_t* out_meta) {
  if (batch_size <= 0) {
    return;
  }
  std::lock_guard<std::mutex> lk(mu_);
  const int64_t stride = std::max<int32_t>(0, max_draft);
  for (int64_t b = 0; b < batch_size; ++b) {
    const int64_t req_key = req_keys[b];
    const int64_t anchor_id = anchor_ids != nullptr ? anchor_ids[b] : -1;
    int64_t* cont_row =
        (out_cont_tokens != nullptr && stride > 0) ? (out_cont_tokens + b * stride) : nullptr;
    const MatchResult r =
        match_one_nolock(req_key, anchor_id, max_draft, min_match, cont_row);
    int32_t* meta = out_meta + b * 5;
    meta[0] = r.aligned;
    meta[1] = r.best_match_len;
    meta[2] = r.cont_len;
    meta[3] = r.cooldown;
    meta[4] = r.streak;
  }
}

void SuffixMatcherEngine::sync_and_match_batch(
    int64_t batch_size, const int64_t* req_keys, const int64_t* prev_tokens,
    int64_t prev_tokens_stride, const int32_t* prev_lens,
    const int32_t* prev_mode_ids, const int32_t* prev_match_lens,
    const int64_t* anchor_ids, int32_t max_draft, int32_t min_match,
    int64_t* out_cont_tokens, int32_t* out_meta) {
  if (batch_size <= 0) {
    return;
  }
  std::lock_guard<std::mutex> lk(mu_);
  const int64_t out_stride = std::max<int32_t>(0, max_draft);
  for (int64_t b = 0; b < batch_size; ++b) {
    const int64_t req_key = req_keys[b];
    const int32_t prev_len = prev_lens != nullptr ? prev_lens[b] : 0;
    const int32_t mode_id = prev_mode_ids != nullptr ? prev_mode_ids[b] : kSuffixModeNone;
    const int32_t prev_ml = prev_match_lens != nullptr ? prev_match_lens[b] : 0;

    if (mode_id != kSuffixModeNone) {
      record_outcome_nolock(req_key, mode_id, prev_ml, prev_len);
    }

    if (prev_tokens != nullptr && prev_tokens_stride > 0 && prev_len > 0) {
      const int64_t n_append =
          std::min<int64_t>(static_cast<int64_t>(prev_len), prev_tokens_stride);
      const uint32_t slot_idx = get_or_create_slot_nolock(req_key);
      append_slot_nolock(slots_[slot_idx], prev_tokens + b * prev_tokens_stride,
                         n_append, /*is_output=*/true);
    }

    const int64_t anchor_id = anchor_ids != nullptr ? anchor_ids[b] : -1;
    int64_t* cont_row = (out_cont_tokens != nullptr && out_stride > 0)
                            ? (out_cont_tokens + b * out_stride)
                            : nullptr;
    const MatchResult r =
        match_one_nolock(req_key, anchor_id, max_draft, min_match, cont_row);
    int32_t* meta = out_meta + b * 5;
    meta[0] = r.aligned;
    meta[1] = r.best_match_len;
    meta[2] = r.cont_len;
    meta[3] = r.cooldown;
    meta[4] = r.streak;
  }
}

int64_t SuffixMatcherEngine::active_requests() const {
  std::lock_guard<std::mutex> lk(mu_);
  return active_count_;
}

int64_t SuffixMatcherEngine::request_len(int64_t req_key) const {
  std::lock_guard<std::mutex> lk(mu_);
  const uint32_t slot_idx = find_slot_nolock(req_key);
  if (slot_idx == kInvalidSlot) {
    return -1;
  }
  return static_cast<int64_t>(slots_[slot_idx].tokens.size());
}

int64_t SuffixMatcherEngine::shadow_arena_count(int64_t req_key) const {
  std::lock_guard<std::mutex> lk(mu_);
  const uint32_t slot_idx = find_slot_nolock(req_key);
  if (slot_idx == kInvalidSlot) {
    return 0;
  }
  return static_cast<int64_t>(slots_[slot_idx].shadow_arenas.size());
}

// ---------------------------------------------------------------------------
// AgSpec Tier-2 Session Arena (LRU 64), Tier-3 Workspace Arena (LRU 16),
// And Online EMA Proportional Graft Cap
// ---------------------------------------------------------------------------

SuffixMatcherEngine::SessionEntry* SuffixMatcherEngine::get_or_create_session_nolock(
    int64_t session_key) {
  if (session_key <= 0) {
    return nullptr;
  }
  auto it = session_map_.find(session_key);
  if (it != session_map_.end()) {
    session_lru_.splice(session_lru_.begin(), session_lru_, it->second);
    return &(*it->second);
  }
  while (static_cast<int32_t>(session_lru_.size()) >= kSuffixMaxSessions) {
    const int64_t victim = session_lru_.back().session_key;
    session_map_.erase(victim);
    session_lru_.pop_back();
  }
  session_lru_.emplace_front();
  session_lru_.front().session_key = session_key;
  session_lru_.front().generation = next_session_gen_++;
  session_map_[session_key] = session_lru_.begin();
  return &session_lru_.front();
}

const SuffixMatcherEngine::SessionEntry* SuffixMatcherEngine::find_session_nolock(
    int64_t session_key) {
  if (session_key <= 0) {
    return nullptr;
  }
  auto it = session_map_.find(session_key);
  if (it == session_map_.end()) {
    return nullptr;
  }
  session_lru_.splice(session_lru_.begin(), session_lru_, it->second);
  return &(*it->second);
}

SuffixMatcherEngine::WorkspaceEntry* SuffixMatcherEngine::get_or_create_workspace_nolock(
    int64_t workspace_key) {
  if (workspace_key <= 0) {
    return nullptr;
  }
  auto it = workspace_map_.find(workspace_key);
  if (it != workspace_map_.end()) {
    workspace_lru_.splice(workspace_lru_.begin(), workspace_lru_, it->second);
    return &(*it->second);
  }
  while (static_cast<int32_t>(workspace_lru_.size()) >= kSuffixMaxWorkspaces) {
    const int64_t victim = workspace_lru_.back().workspace_key;
    workspace_map_.erase(victim);
    workspace_lru_.pop_back();
  }
  workspace_lru_.emplace_front();
  workspace_lru_.front().workspace_key = workspace_key;
  workspace_map_[workspace_key] = workspace_lru_.begin();
  return &workspace_lru_.front();
}

const SuffixMatcherEngine::WorkspaceEntry* SuffixMatcherEngine::find_workspace_nolock(
    int64_t workspace_key) {
  if (workspace_key <= 0) {
    return nullptr;
  }
  auto it = workspace_map_.find(workspace_key);
  if (it == workspace_map_.end()) {
    return nullptr;
  }
  workspace_lru_.splice(workspace_lru_.begin(), workspace_lru_, it->second);
  return &(*it->second);
}

void SuffixMatcherEngine::bind_session(int64_t req_key, int64_t session_key) {
  std::lock_guard<std::mutex> lk(mu_);
  const uint32_t slot_idx = get_or_create_slot_nolock(req_key);
  slots_[slot_idx].session_key = session_key > 0 ? session_key : 0;
}

template <typename IntT>
void SuffixMatcherEngine::session_append_impl(int64_t session_key,
                                              const IntT* tokens,
                                              int64_t num_tokens) {
  if (session_key <= 0 || tokens == nullptr || num_tokens <= 0 ||
      max_prompt_tokens_ <= 0) {
    return;
  }
  const int64_t cap = max_prompt_tokens_ + 32768;
  const int64_t use_len = std::min(num_tokens, cap);
  const IntT* src = tokens + (num_tokens - use_len);

  std::vector<int32_t> trimmed;
  size_t snap_size = 0;
  uint64_t snap_gen = 0;
  bool do_compact = false;

  {
    std::lock_guard<std::mutex> lk(mu_);
    SessionEntry* entry = get_or_create_session_nolock(session_key);
    if (entry == nullptr) {
      return;
    }
    auto& dst = entry->tokens;

    // Maintain sentinel -1 framing so turns never stitch false cross-turn 3-grams.
    if (dst.empty()) {
      dst.push_back(-1);
    }
    const size_t seg_start = dst.size();
    dst.reserve(dst.size() + static_cast<size_t>(use_len) + 1u);
    for (int64_t i = 0; i < use_len; ++i) {
      const int32_t v = static_cast<int32_t>(src[i]);
      dst.push_back(v >= 0 ? v : -1);
    }
    dst.push_back(-1);

    // If total buffer exceeds 2 * cap and no compaction is already in flight,
    // snapshot the newest cap tokens and rebuild FlatGram3Map outside mu_.
    if (static_cast<int64_t>(dst.size()) > cap * 2 && !entry->compacting) {
      const size_t keep_from = dst.size() - static_cast<size_t>(cap);
      trimmed.reserve(static_cast<size_t>(cap) + 2u);
      trimmed.push_back(-1);
      trimmed.insert(trimmed.end(),
                     dst.begin() + static_cast<std::ptrdiff_t>(keep_from),
                     dst.end());
      if (trimmed.back() != -1) {
        trimmed.push_back(-1);
      }
      snap_size = dst.size();
      snap_gen = entry->generation;
      entry->compacting = true;
      do_compact = true;
    } else {
      const size_t pend = dst.size() - 1u;  // exclude trailing sentinel -1
      if (pend > seg_start + 2u) {
        const size_t p0 = seg_start + 2u;
        entry->gram3.reserve_for_insert(pend - p0);
        for (size_t p = p0; p < pend; ++p) {
          if (dst[p - 2] >= 0 && dst[p - 1] >= 0 && dst[p] >= 0) {
            entry->gram3.insert_reserved(
                pack3_tokens(dst[p - 2], dst[p - 1], dst[p]),
                static_cast<int32_t>(p));
          }
        }
      }
      return;
    }
  }

  if (!do_compact) {
    return;
  }

  // Lock-free FlatGram3Map compaction outside mu_.
  FlatGram3Map rebuilt_gram3;
  rebuilt_gram3.reserve_for_insert(trimmed.size());
  for (size_t p = 3u; p + 1u < trimmed.size(); ++p) {
    if (trimmed[p - 2] >= 0 && trimmed[p - 1] >= 0 && trimmed[p] >= 0) {
      rebuilt_gram3.insert_reserved(
          pack3_tokens(trimmed[p - 2], trimmed[p - 1], trimmed[p]),
          static_cast<int32_t>(p));
    }
  }

  std::lock_guard<std::mutex> lk(mu_);
  auto it = session_map_.find(session_key);
  if (it == session_map_.end()) {
    return;  // Session was erased or LRU-evicted while rebuilding.
  }
  SessionEntry& entry = *it->second;
  if (entry.generation != snap_gen) {
    // Do NOT mutate entry.compacting here: a newer session generation may have
    // its own active compaction in flight.
    return;
  }
  // Merge any tokens appended concurrently while mu_ was unlocked.
  if (entry.tokens.size() > snap_size) {
    const size_t extra_start = trimmed.size();
    trimmed.insert(trimmed.end(),
                   entry.tokens.begin() + static_cast<std::ptrdiff_t>(snap_size),
                   entry.tokens.end());
    const size_t extra_p0 = (extra_start >= 2u) ? extra_start : 2u;
    if (trimmed.size() > extra_p0 + 1u) {
      rebuilt_gram3.reserve_for_insert(trimmed.size() - extra_p0);
      for (size_t p = extra_p0; p + 1u < trimmed.size(); ++p) {
        if (trimmed[p - 2] >= 0 && trimmed[p - 1] >= 0 && trimmed[p] >= 0) {
          rebuilt_gram3.insert_reserved(
              pack3_tokens(trimmed[p - 2], trimmed[p - 1], trimmed[p]),
              static_cast<int32_t>(p));
        }
      }
    }
  }
  entry.tokens.swap(trimmed);
  entry.gram3 = std::move(rebuilt_gram3);
  entry.generation = next_session_gen_++;
  entry.compacting = false;
}

void SuffixMatcherEngine::session_append_i64(int64_t session_key,
                                             const int64_t* tokens,
                                             int64_t num_tokens) {
  session_append_impl(session_key, tokens, num_tokens);
}

void SuffixMatcherEngine::session_append_i32(int64_t session_key,
                                             const int32_t* tokens,
                                             int64_t num_tokens) {
  session_append_impl(session_key, tokens, num_tokens);
}

void SuffixMatcherEngine::session_seed_shadow_i64(int64_t session_key,
                                                  const int64_t* tokens,
                                                  int64_t num_tokens) {
  if (session_key <= 0 || tokens == nullptr || num_tokens <= 0 ||
      max_prompt_tokens_ <= 0) {
    return;
  }
  // Lock-free arena construction outside mu_.
  const int64_t per_arena_cap = max_prompt_tokens_ + 32768;
  std::vector<ShadowArena> built;
  int64_t seg_start = 0;
  while (seg_start < num_tokens &&
         built.size() < static_cast<size_t>(kSuffixMaxShadowArenas)) {
    while (seg_start < num_tokens && tokens[seg_start] < 0) {
      ++seg_start;
    }
    if (seg_start >= num_tokens) break;
    int64_t seg_end = seg_start;
    while (seg_end < num_tokens && tokens[seg_end] >= 0) {
      ++seg_end;
    }
    const int64_t seg_len = seg_end - seg_start;
    if (seg_len >= 3) {
      const int64_t use_len = std::min(seg_len, per_arena_cap);
      const int64_t* src = tokens + (seg_end - use_len);
      ShadowArena arena{};
      arena.tokens.resize(static_cast<size_t>(use_len) + 2u);
      arena.tokens[0] = -1;
      for (int64_t i = 0; i < use_len; ++i) {
        arena.tokens[static_cast<size_t>(i) + 1u] = static_cast<int32_t>(src[i]);
      }
      arena.tokens[static_cast<size_t>(use_len) + 1u] = -1;
      const size_t p0 = 3u;
      const size_t pend = static_cast<size_t>(use_len) + 1u;
      arena.gram3.reserve_for_insert(pend - p0);
      arena.gram3.insert_bulk_reserved(arena.tokens.data(), p0, pend);
      built.push_back(std::move(arena));
    }
    seg_start = seg_end;
  }
  if (built.empty()) return;

  std::lock_guard<std::mutex> lk(mu_);
  SessionEntry* entry = get_or_create_session_nolock(session_key);
  if (entry == nullptr) return;
  for (auto& a : built) {
    if (entry->shadow_arenas.size() >= static_cast<size_t>(kSuffixMaxShadowArenas)) {
      entry->shadow_arenas.erase(entry->shadow_arenas.begin());
    }
    entry->shadow_arenas.push_back(std::move(a));
  }
}

void SuffixMatcherEngine::session_erase(int64_t session_key) {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = session_map_.find(session_key);
  if (it != session_map_.end()) {
    session_lru_.erase(it->second);
    session_map_.erase(it);
  }
}

void SuffixMatcherEngine::bind_workspace(int64_t req_key, int64_t workspace_key) {
  std::lock_guard<std::mutex> lk(mu_);
  const uint32_t slot_idx = get_or_create_slot_nolock(req_key);
  slots_[slot_idx].workspace_key = workspace_key > 0 ? workspace_key : 0;
}

template <typename IntT>
void SuffixMatcherEngine::workspace_seed_impl(int64_t workspace_key,
                                              const IntT* tokens,
                                              int64_t num_tokens) {
  if (workspace_key <= 0 || tokens == nullptr || num_tokens <= 0 ||
      max_prompt_tokens_ <= 0) {
    return;
  }
  // Build all sentinel-delimited repo/shadow arenas lock-free outside mu_.
  const int64_t per_arena_cap = max_prompt_tokens_ + 32768;
  std::vector<ShadowArena> built;
  int64_t seg_start = 0;
  while (seg_start < num_tokens &&
         built.size() < static_cast<size_t>(kSuffixMaxWorkspaceArenas)) {
    while (seg_start < num_tokens && static_cast<int64_t>(tokens[seg_start]) < 0) {
      ++seg_start;
    }
    if (seg_start >= num_tokens) break;
    int64_t seg_end = seg_start;
    while (seg_end < num_tokens && static_cast<int64_t>(tokens[seg_end]) >= 0) {
      ++seg_end;
    }
    const int64_t seg_len = seg_end - seg_start;
    if (seg_len >= 3) {
      const int64_t use_len = std::min(seg_len, per_arena_cap);
      const IntT* src = tokens + (seg_end - use_len);
      ShadowArena arena{};
      arena.tokens.resize(static_cast<size_t>(use_len) + 2u);
      arena.tokens[0] = -1;
      for (int64_t i = 0; i < use_len; ++i) {
        arena.tokens[static_cast<size_t>(i) + 1u] = static_cast<int32_t>(src[i]);
      }
      arena.tokens[static_cast<size_t>(use_len) + 1u] = -1;
      const size_t p0 = 3u;
      const size_t pend = static_cast<size_t>(use_len) + 1u;
      arena.gram3.reserve_for_insert(pend - p0);
      arena.gram3.insert_bulk_reserved(arena.tokens.data(), p0, pend);
      built.push_back(std::move(arena));
    }
    seg_start = seg_end;
  }
  if (built.empty()) return;

  std::lock_guard<std::mutex> lk(mu_);
  WorkspaceEntry* entry = get_or_create_workspace_nolock(workspace_key);
  if (entry == nullptr) return;
  for (auto& a : built) {
    if (entry->arenas.size() >= static_cast<size_t>(kSuffixMaxWorkspaceArenas)) {
      entry->arenas.erase(entry->arenas.begin());
    }
    entry->arenas.push_back(std::move(a));
  }
}

void SuffixMatcherEngine::workspace_seed_i64(int64_t workspace_key,
                                             const int64_t* tokens,
                                             int64_t num_tokens) {
  workspace_seed_impl(workspace_key, tokens, num_tokens);
}

void SuffixMatcherEngine::workspace_seed_i32(int64_t workspace_key,
                                             const int32_t* tokens,
                                             int64_t num_tokens) {
  workspace_seed_impl(workspace_key, tokens, num_tokens);
}

void SuffixMatcherEngine::workspace_erase(int64_t workspace_key) {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = workspace_map_.find(workspace_key);
  if (it != workspace_map_.end()) {
    workspace_lru_.erase(it->second);
    workspace_map_.erase(it);
  }
}

int32_t SuffixMatcherEngine::compute_graft_cap(int64_t req_key,
                                               int32_t match_len,
                                               int32_t max_graft) const {
  if (match_len <= 0 || max_graft <= 0) {
    return 0;
  }
  float alpha = kSuffixDefaultGraftAlpha;
  {
    std::lock_guard<std::mutex> lk(mu_);
    const uint32_t slot_idx = find_slot_nolock(req_key);
    if (slot_idx != kInvalidSlot) {
      alpha = slots_[slot_idx].graft_alpha;
    }
  }
  const int32_t rounded = static_cast<int32_t>(
      std::lround(alpha * static_cast<float>(match_len)));
  return std::clamp(rounded, 1, max_graft);
}

float SuffixMatcherEngine::get_graft_alpha(int64_t req_key) const {
  std::lock_guard<std::mutex> lk(mu_);
  const uint32_t slot_idx = find_slot_nolock(req_key);
  if (slot_idx == kInvalidSlot) {
    return kSuffixDefaultGraftAlpha;
  }
  return slots_[slot_idx].graft_alpha;
}

int64_t SuffixMatcherEngine::active_sessions() const {
  std::lock_guard<std::mutex> lk(mu_);
  return static_cast<int64_t>(session_lru_.size());
}

int64_t SuffixMatcherEngine::active_workspaces() const {
  std::lock_guard<std::mutex> lk(mu_);
  return static_cast<int64_t>(workspace_lru_.size());
}

// ---------------------------------------------------------------------------
// Global Store Registry
// ---------------------------------------------------------------------------

namespace {

struct StoreRegistry {
  std::mutex mu;
  int64_t next_id = 1;
  std::unordered_map<int64_t, std::shared_ptr<SuffixMatcherEngine>> stores;
};

StoreRegistry& global_registry() {
  static StoreRegistry reg;
  return reg;
}

}  // namespace

int64_t suffix_store_create_impl(int64_t max_requests, int64_t max_prompt_tokens) {
  auto engine = std::make_shared<SuffixMatcherEngine>(max_requests, max_prompt_tokens);
  auto& reg = global_registry();
  std::lock_guard<std::mutex> lk(reg.mu);
  const int64_t id = reg.next_id++;
  reg.stores.emplace(id, std::move(engine));
  return id;
}

void suffix_store_destroy_impl(int64_t store_id) {
  auto& reg = global_registry();
  std::lock_guard<std::mutex> lk(reg.mu);
  reg.stores.erase(store_id);
}

std::shared_ptr<SuffixMatcherEngine> suffix_store_get(int64_t store_id) {
  auto& reg = global_registry();
  std::lock_guard<std::mutex> lk(reg.mu);
  auto it = reg.stores.find(store_id);
  if (it == reg.stores.end()) {
    return nullptr;
  }
  return it->second;
}

}  // namespace blackwell_nvfp4

// ---------------------------------------------------------------------------
// C-ABI Exports
// ---------------------------------------------------------------------------

extern "C" {

BWNVFP4_EXPORT int64_t bwnvfp4_suffix_store_create(int64_t max_requests,
                                                   int64_t max_prompt_tokens) {
  return blackwell_nvfp4::suffix_store_create_impl(max_requests, max_prompt_tokens);
}

BWNVFP4_EXPORT void bwnvfp4_suffix_store_destroy(int64_t store_id) {
  blackwell_nvfp4::suffix_store_destroy_impl(store_id);
}

BWNVFP4_EXPORT void bwnvfp4_suffix_store_clear(int64_t store_id) {
  if (auto eng = blackwell_nvfp4::suffix_store_get(store_id)) {
    eng->clear();
  }
}

BWNVFP4_EXPORT void bwnvfp4_suffix_store_erase(int64_t store_id, int64_t req_key) {
  if (auto eng = blackwell_nvfp4::suffix_store_get(store_id)) {
    eng->erase(req_key);
  }
}

BWNVFP4_EXPORT void bwnvfp4_suffix_store_seed_i64(int64_t store_id, int64_t req_key,
                                                  const int64_t* tokens,
                                                  int64_t num_tokens) {
  if (auto eng = blackwell_nvfp4::suffix_store_get(store_id)) {
    eng->seed_i64(req_key, tokens, num_tokens);
  }
}

BWNVFP4_EXPORT void bwnvfp4_suffix_store_seed_i32(int64_t store_id, int64_t req_key,
                                                  const int32_t* tokens,
                                                  int64_t num_tokens) {
  if (auto eng = blackwell_nvfp4::suffix_store_get(store_id)) {
    eng->seed_i32(req_key, tokens, num_tokens);
  }
}

BWNVFP4_EXPORT void bwnvfp4_suffix_store_seed_shadow_i64(int64_t store_id,
                                                         int64_t req_key,
                                                         const int64_t* tokens,
                                                         int64_t num_tokens) {
  if (auto eng = blackwell_nvfp4::suffix_store_get(store_id)) {
    eng->seed_shadow_i64(req_key, tokens, num_tokens);
  }
}

BWNVFP4_EXPORT void bwnvfp4_suffix_store_seed_shadow_i32(int64_t store_id,
                                                         int64_t req_key,
                                                         const int32_t* tokens,
                                                         int64_t num_tokens) {
  if (auto eng = blackwell_nvfp4::suffix_store_get(store_id)) {
    eng->seed_shadow_i32(req_key, tokens, num_tokens);
  }
}

BWNVFP4_EXPORT void bwnvfp4_suffix_store_configure_markers(
    int64_t store_id, const int64_t* json_open_flat, int64_t json_open_flat_len,
    const int32_t* json_open_lens, int64_t num_json_open,
    const int64_t* divider_flat, int64_t divider_flat_len,
    const int32_t* divider_lens, int64_t num_dividers,
    const int64_t* newline_ids, int64_t num_newline_ids,
    const int64_t* newline_pairs, int64_t num_newline_pairs) {
  if (auto eng = blackwell_nvfp4::suffix_store_get(store_id)) {
    eng->configure_markers(json_open_flat, json_open_flat_len, json_open_lens,
                           num_json_open, divider_flat, divider_flat_len, divider_lens,
                           num_dividers, newline_ids, num_newline_ids, newline_pairs,
                           num_newline_pairs);
  }
}

BWNVFP4_EXPORT void bwnvfp4_suffix_store_append_i64(int64_t store_id, int64_t req_key,
                                                    const int64_t* tokens,
                                                    int64_t num_tokens) {
  if (auto eng = blackwell_nvfp4::suffix_store_get(store_id)) {
    eng->append_i64(req_key, tokens, num_tokens);
  }
}

BWNVFP4_EXPORT void bwnvfp4_suffix_store_append_i32(int64_t store_id, int64_t req_key,
                                                    const int32_t* tokens,
                                                    int64_t num_tokens) {
  if (auto eng = blackwell_nvfp4::suffix_store_get(store_id)) {
    eng->append_i32(req_key, tokens, num_tokens);
  }
}

BWNVFP4_EXPORT void bwnvfp4_suffix_store_record_outcome(int64_t store_id,
                                                        int64_t req_key,
                                                        int32_t mode_id,
                                                        int32_t match_len,
                                                        int32_t accept_len) {
  if (auto eng = blackwell_nvfp4::suffix_store_get(store_id)) {
    eng->record_outcome(req_key, mode_id, match_len, accept_len);
  }
}

BWNVFP4_EXPORT void bwnvfp4_suffix_store_match_batch(
    int64_t store_id, int64_t batch_size, const int64_t* req_keys,
    const int64_t* anchor_ids, int32_t max_draft, int32_t min_match,
    int64_t* out_cont_tokens, int32_t* out_meta) {
  auto eng = blackwell_nvfp4::suffix_store_get(store_id);
  if (!eng) {
    if (out_meta != nullptr && batch_size > 0) {
      std::memset(out_meta, 0, static_cast<size_t>(batch_size) * 5u * sizeof(int32_t));
    }
    return;
  }
  eng->match_batch(batch_size, req_keys, anchor_ids, max_draft, min_match,
                   out_cont_tokens, out_meta);
}

BWNVFP4_EXPORT void bwnvfp4_suffix_store_sync_and_match_batch(
    int64_t store_id, int64_t batch_size, const int64_t* req_keys,
    const int64_t* prev_tokens, int64_t prev_tokens_stride, const int32_t* prev_lens,
    const int32_t* prev_mode_ids, const int32_t* prev_match_lens,
    const int64_t* anchor_ids, int32_t max_draft, int32_t min_match,
    int64_t* out_cont_tokens, int32_t* out_meta) {
  auto eng = blackwell_nvfp4::suffix_store_get(store_id);
  if (!eng) {
    if (out_meta != nullptr && batch_size > 0) {
      std::memset(out_meta, 0, static_cast<size_t>(batch_size) * 5u * sizeof(int32_t));
    }
    return;
  }
  eng->sync_and_match_batch(batch_size, req_keys, prev_tokens, prev_tokens_stride,
                            prev_lens, prev_mode_ids, prev_match_lens, anchor_ids,
                            max_draft, min_match, out_cont_tokens, out_meta);
}

BWNVFP4_EXPORT int64_t bwnvfp4_suffix_store_active_requests(int64_t store_id) {
  auto eng = blackwell_nvfp4::suffix_store_get(store_id);
  return eng ? eng->active_requests() : 0;
}

BWNVFP4_EXPORT int64_t bwnvfp4_suffix_store_request_len(int64_t store_id,
                                                        int64_t req_key) {
  auto eng = blackwell_nvfp4::suffix_store_get(store_id);
  return eng ? eng->request_len(req_key) : -1;
}

BWNVFP4_EXPORT int64_t bwnvfp4_suffix_store_shadow_count(int64_t store_id,
                                                         int64_t req_key) {
  auto eng = blackwell_nvfp4::suffix_store_get(store_id);
  return eng ? eng->shadow_arena_count(req_key) : 0;
}

BWNVFP4_EXPORT void bwnvfp4_suffix_store_bind_session(int64_t store_id, int64_t req_key,
                                                      int64_t session_key) {
  if (auto eng = blackwell_nvfp4::suffix_store_get(store_id)) {
    eng->bind_session(req_key, session_key);
  }
}

BWNVFP4_EXPORT void bwnvfp4_suffix_store_session_append_i64(int64_t store_id,
                                                            int64_t session_key,
                                                            const int64_t* tokens,
                                                            int64_t num_tokens) {
  if (auto eng = blackwell_nvfp4::suffix_store_get(store_id)) {
    eng->session_append_i64(session_key, tokens, num_tokens);
  }
}

BWNVFP4_EXPORT void bwnvfp4_suffix_store_session_seed_shadow_i64(int64_t store_id,
                                                                 int64_t session_key,
                                                                 const int64_t* tokens,
                                                                 int64_t num_tokens) {
  if (auto eng = blackwell_nvfp4::suffix_store_get(store_id)) {
    eng->session_seed_shadow_i64(session_key, tokens, num_tokens);
  }
}

BWNVFP4_EXPORT void bwnvfp4_suffix_store_session_erase(int64_t store_id,
                                                       int64_t session_key) {
  if (auto eng = blackwell_nvfp4::suffix_store_get(store_id)) {
    eng->session_erase(session_key);
  }
}

BWNVFP4_EXPORT void bwnvfp4_suffix_store_bind_workspace(int64_t store_id, int64_t req_key,
                                                        int64_t workspace_key) {
  if (auto eng = blackwell_nvfp4::suffix_store_get(store_id)) {
    eng->bind_workspace(req_key, workspace_key);
  }
}

BWNVFP4_EXPORT void bwnvfp4_suffix_store_workspace_seed_i64(int64_t store_id,
                                                            int64_t workspace_key,
                                                            const int64_t* tokens,
                                                            int64_t num_tokens) {
  if (auto eng = blackwell_nvfp4::suffix_store_get(store_id)) {
    eng->workspace_seed_i64(workspace_key, tokens, num_tokens);
  }
}

BWNVFP4_EXPORT void bwnvfp4_suffix_store_workspace_erase(int64_t store_id,
                                                         int64_t workspace_key) {
  if (auto eng = blackwell_nvfp4::suffix_store_get(store_id)) {
    eng->workspace_erase(workspace_key);
  }
}

BWNVFP4_EXPORT int32_t bwnvfp4_suffix_store_graft_cap(int64_t store_id, int64_t req_key,
                                                      int32_t match_len,
                                                      int32_t max_graft) {
  auto eng = blackwell_nvfp4::suffix_store_get(store_id);
  return eng ? eng->compute_graft_cap(req_key, match_len, max_graft) : 0;
}

BWNVFP4_EXPORT float bwnvfp4_suffix_store_get_graft_alpha(int64_t store_id,
                                                          int64_t req_key) {
  auto eng = blackwell_nvfp4::suffix_store_get(store_id);
  return eng ? eng->get_graft_alpha(req_key) : blackwell_nvfp4::kSuffixDefaultGraftAlpha;
}

BWNVFP4_EXPORT int64_t bwnvfp4_suffix_store_active_sessions(int64_t store_id) {
  auto eng = blackwell_nvfp4::suffix_store_get(store_id);
  return eng ? eng->active_sessions() : 0;
}

BWNVFP4_EXPORT int64_t bwnvfp4_suffix_store_active_workspaces(int64_t store_id) {
  auto eng = blackwell_nvfp4::suffix_store_get(store_id);
  return eng ? eng->active_workspaces() : 0;
}

}  // extern "C"

// ---------------------------------------------------------------------------
// PyTorch Custom Op Registration (torch.ops.blackwell_nvfp4.suffix_store_*)
// ---------------------------------------------------------------------------

#ifdef BLACKWELL_NVFP4_WITH_TORCH

namespace blackwell_nvfp4 {
namespace {

int64_t torch_suffix_store_create(int64_t max_requests, int64_t max_prompt_tokens) {
  return suffix_store_create_impl(max_requests, max_prompt_tokens);
}

void torch_suffix_store_destroy(int64_t store_id) {
  suffix_store_destroy_impl(store_id);
}

void torch_suffix_store_erase(int64_t store_id, int64_t req_key) {
  if (auto eng = suffix_store_get(store_id)) {
    eng->erase(req_key);
  }
}

void torch_suffix_store_seed(int64_t store_id, int64_t req_key,
                             const at::Tensor& tokens_cpu) {
  TORCH_CHECK(tokens_cpu.device().is_cpu(), "tokens_cpu must be a CPU tensor");
  auto eng = suffix_store_get(store_id);
  TORCH_CHECK(eng != nullptr, "Invalid suffix store_id: ", store_id);
  at::Tensor t = tokens_cpu.contiguous();
  if (t.scalar_type() == at::kLong) {
    eng->seed_i64(req_key, t.data_ptr<int64_t>(), t.numel());
  } else if (t.scalar_type() == at::kInt) {
    eng->seed_i32(req_key, t.data_ptr<int32_t>(), t.numel());
  } else {
    at::Tensor t64 = t.to(at::kLong).contiguous();
    eng->seed_i64(req_key, t64.data_ptr<int64_t>(), t64.numel());
  }
}

void torch_suffix_store_seed_shadow(int64_t store_id, int64_t req_key,
                                    const at::Tensor& shadow_tokens_cpu) {
  TORCH_CHECK(shadow_tokens_cpu.device().is_cpu(),
              "shadow_tokens_cpu must be a CPU tensor");
  auto eng = suffix_store_get(store_id);
  TORCH_CHECK(eng != nullptr, "Invalid suffix store_id: ", store_id);
  at::Tensor t = shadow_tokens_cpu.contiguous();
  if (t.scalar_type() == at::kLong) {
    eng->seed_shadow_i64(req_key, t.data_ptr<int64_t>(), t.numel());
  } else if (t.scalar_type() == at::kInt) {
    eng->seed_shadow_i32(req_key, t.data_ptr<int32_t>(), t.numel());
  } else {
    at::Tensor t64 = t.to(at::kLong).contiguous();
    eng->seed_shadow_i64(req_key, t64.data_ptr<int64_t>(), t64.numel());
  }
}

void torch_suffix_store_configure_markers(
    int64_t store_id, const at::Tensor& json_open_flat_cpu,
    const at::Tensor& json_open_lens_cpu, const at::Tensor& divider_flat_cpu,
    const at::Tensor& divider_lens_cpu, const at::Tensor& newline_ids_cpu,
    const at::Tensor& newline_pairs_cpu) {
  TORCH_CHECK(json_open_flat_cpu.device().is_cpu(), "json_open_flat_cpu must be CPU");
  TORCH_CHECK(json_open_lens_cpu.device().is_cpu(), "json_open_lens_cpu must be CPU");
  TORCH_CHECK(divider_flat_cpu.device().is_cpu(), "divider_flat_cpu must be CPU");
  TORCH_CHECK(divider_lens_cpu.device().is_cpu(), "divider_lens_cpu must be CPU");
  TORCH_CHECK(newline_ids_cpu.device().is_cpu(), "newline_ids_cpu must be CPU");
  TORCH_CHECK(newline_pairs_cpu.device().is_cpu(), "newline_pairs_cpu must be CPU");
  auto eng = suffix_store_get(store_id);
  TORCH_CHECK(eng != nullptr, "Invalid suffix store_id: ", store_id);

  at::Tensor jflat = json_open_flat_cpu.to(at::kLong).contiguous().view({-1});
  at::Tensor jlens = json_open_lens_cpu.to(at::kInt).contiguous().view({-1});
  at::Tensor dflat = divider_flat_cpu.to(at::kLong).contiguous().view({-1});
  at::Tensor dlens = divider_lens_cpu.to(at::kInt).contiguous().view({-1});
  at::Tensor nlids = newline_ids_cpu.to(at::kLong).contiguous().view({-1});
  at::Tensor nlpairs = newline_pairs_cpu.to(at::kLong).contiguous().view({-1});
  const int64_t num_pairs = nlpairs.numel() / 2;

  eng->configure_markers(
      jflat.numel() > 0 ? jflat.data_ptr<int64_t>() : nullptr, jflat.numel(),
      jlens.numel() > 0 ? jlens.data_ptr<int32_t>() : nullptr, jlens.numel(),
      dflat.numel() > 0 ? dflat.data_ptr<int64_t>() : nullptr, dflat.numel(),
      dlens.numel() > 0 ? dlens.data_ptr<int32_t>() : nullptr, dlens.numel(),
      nlids.numel() > 0 ? nlids.data_ptr<int64_t>() : nullptr, nlids.numel(),
      num_pairs > 0 ? nlpairs.data_ptr<int64_t>() : nullptr, num_pairs);
}

void torch_suffix_store_append(int64_t store_id, int64_t req_key,
                               const at::Tensor& tokens_cpu) {
  TORCH_CHECK(tokens_cpu.device().is_cpu(), "tokens_cpu must be a CPU tensor");
  auto eng = suffix_store_get(store_id);
  TORCH_CHECK(eng != nullptr, "Invalid suffix store_id: ", store_id);
  at::Tensor t = tokens_cpu.contiguous();
  if (t.scalar_type() == at::kLong) {
    eng->append_i64(req_key, t.data_ptr<int64_t>(), t.numel());
  } else if (t.scalar_type() == at::kInt) {
    eng->append_i32(req_key, t.data_ptr<int32_t>(), t.numel());
  } else {
    at::Tensor t64 = t.to(at::kLong).contiguous();
    eng->append_i64(req_key, t64.data_ptr<int64_t>(), t64.numel());
  }
}

void torch_suffix_store_record_outcome(int64_t store_id, int64_t req_key,
                                       int64_t mode_id, int64_t match_len,
                                       int64_t accept_len) {
  auto eng = suffix_store_get(store_id);
  if (!eng) {
    return;
  }
  eng->record_outcome(req_key, static_cast<int32_t>(mode_id),
                      static_cast<int32_t>(match_len),
                      static_cast<int32_t>(accept_len));
}

void torch_suffix_store_match_batch(int64_t store_id, const at::Tensor& req_keys_cpu,
                                    const at::Tensor& anchor_ids_cpu,
                                    int64_t max_draft, int64_t min_match,
                                    at::Tensor& out_cont_tokens,
                                    at::Tensor& out_meta) {
  TORCH_CHECK(req_keys_cpu.device().is_cpu(), "req_keys_cpu must be on CPU");
  TORCH_CHECK(anchor_ids_cpu.device().is_cpu(), "anchor_ids_cpu must be on CPU");
  TORCH_CHECK(out_cont_tokens.device().is_cpu() && out_cont_tokens.is_contiguous() &&
                  out_cont_tokens.scalar_type() == at::kLong,
              "out_cont_tokens must be contiguous int64 CPU tensor");
  TORCH_CHECK(out_meta.device().is_cpu() && out_meta.is_contiguous() &&
                  out_meta.scalar_type() == at::kInt,
              "out_meta must be contiguous int32 CPU tensor");

  auto eng = suffix_store_get(store_id);
  TORCH_CHECK(eng != nullptr, "Invalid suffix store_id: ", store_id);

  const int64_t bs = req_keys_cpu.numel();
  TORCH_CHECK(anchor_ids_cpu.numel() == bs, "anchor_ids_cpu length mismatch");
  TORCH_CHECK(out_meta.dim() == 2 && out_meta.size(0) >= bs && out_meta.size(1) == 5,
              "out_meta must have shape [bs, 5]");
  TORCH_CHECK(out_cont_tokens.dim() == 2 && out_cont_tokens.size(0) >= bs &&
                  out_cont_tokens.size(1) >= max_draft,
              "out_cont_tokens must have shape [bs, >=max_draft]");

  at::Tensor keys = req_keys_cpu.scalar_type() == at::kLong
                        ? req_keys_cpu.contiguous()
                        : req_keys_cpu.to(at::kLong).contiguous();
  at::Tensor anchors = anchor_ids_cpu.scalar_type() == at::kLong
                           ? anchor_ids_cpu.contiguous()
                           : anchor_ids_cpu.to(at::kLong).contiguous();

  // Pass row stride matching out_cont_tokens.size(1) via per-row offset when needed.
  const int64_t cont_stride = out_cont_tokens.size(1);
  if (cont_stride == max_draft) {
    eng->match_batch(bs, keys.data_ptr<int64_t>(), anchors.data_ptr<int64_t>(),
                     static_cast<int32_t>(max_draft), static_cast<int32_t>(min_match),
                     out_cont_tokens.data_ptr<int64_t>(), out_meta.data_ptr<int32_t>());
  } else {
    const int64_t* k_ptr = keys.data_ptr<int64_t>();
    const int64_t* a_ptr = anchors.data_ptr<int64_t>();
    int64_t* c_ptr = out_cont_tokens.data_ptr<int64_t>();
    int32_t* m_ptr = out_meta.data_ptr<int32_t>();
    for (int64_t b = 0; b < bs; ++b) {
      const MatchResult r =
          eng->match_one(k_ptr[b], a_ptr[b], static_cast<int32_t>(max_draft),
                         static_cast<int32_t>(min_match), c_ptr + b * cont_stride);
      int32_t* row = m_ptr + b * 5;
      row[0] = r.aligned;
      row[1] = r.best_match_len;
      row[2] = r.cont_len;
      row[3] = r.cooldown;
      row[4] = r.streak;
    }
  }
}

void torch_suffix_store_sync_and_match_batch(
    int64_t store_id, const at::Tensor& req_keys_cpu,
    const at::Tensor& prev_tokens_cpu, const at::Tensor& prev_lens_cpu,
    const at::Tensor& prev_mode_ids_cpu, const at::Tensor& prev_match_lens_cpu,
    const at::Tensor& anchor_ids_cpu, int64_t max_draft, int64_t min_match,
    at::Tensor& out_cont_tokens, at::Tensor& out_meta) {
  TORCH_CHECK(req_keys_cpu.device().is_cpu(), "req_keys_cpu must be on CPU");
  TORCH_CHECK(prev_tokens_cpu.device().is_cpu(), "prev_tokens_cpu must be on CPU");
  TORCH_CHECK(prev_lens_cpu.device().is_cpu(), "prev_lens_cpu must be on CPU");
  TORCH_CHECK(prev_mode_ids_cpu.device().is_cpu(), "prev_mode_ids_cpu must be on CPU");
  TORCH_CHECK(prev_match_lens_cpu.device().is_cpu(),
              "prev_match_lens_cpu must be on CPU");
  TORCH_CHECK(anchor_ids_cpu.device().is_cpu(), "anchor_ids_cpu must be on CPU");
  TORCH_CHECK(out_cont_tokens.device().is_cpu() && out_cont_tokens.is_contiguous() &&
                  out_cont_tokens.scalar_type() == at::kLong,
              "out_cont_tokens must be contiguous int64 CPU tensor");
  TORCH_CHECK(out_meta.device().is_cpu() && out_meta.is_contiguous() &&
                  out_meta.scalar_type() == at::kInt,
              "out_meta must be contiguous int32 CPU tensor");

  auto eng = suffix_store_get(store_id);
  TORCH_CHECK(eng != nullptr, "Invalid suffix store_id: ", store_id);

  const int64_t bs = req_keys_cpu.numel();
  TORCH_CHECK(prev_lens_cpu.numel() == bs, "prev_lens_cpu length mismatch");
  TORCH_CHECK(prev_mode_ids_cpu.numel() == bs, "prev_mode_ids_cpu length mismatch");
  TORCH_CHECK(prev_match_lens_cpu.numel() == bs, "prev_match_lens_cpu length mismatch");
  TORCH_CHECK(anchor_ids_cpu.numel() == bs, "anchor_ids_cpu length mismatch");
  TORCH_CHECK(prev_tokens_cpu.dim() == 2 && prev_tokens_cpu.size(0) >= bs,
              "prev_tokens_cpu must have shape [>=bs, stride]");
  TORCH_CHECK(out_meta.dim() == 2 && out_meta.size(0) >= bs && out_meta.size(1) == 5,
              "out_meta must have shape [bs, 5]");
  TORCH_CHECK(out_cont_tokens.dim() == 2 && out_cont_tokens.size(0) >= bs &&
                  out_cont_tokens.size(1) >= max_draft,
              "out_cont_tokens must have shape [bs, >=max_draft]");

  at::Tensor keys = req_keys_cpu.scalar_type() == at::kLong
                        ? req_keys_cpu.contiguous()
                        : req_keys_cpu.to(at::kLong).contiguous();
  at::Tensor ptoks = prev_tokens_cpu.scalar_type() == at::kLong
                         ? prev_tokens_cpu.contiguous()
                         : prev_tokens_cpu.to(at::kLong).contiguous();
  at::Tensor plens = prev_lens_cpu.scalar_type() == at::kInt
                         ? prev_lens_cpu.contiguous()
                         : prev_lens_cpu.to(at::kInt).contiguous();
  at::Tensor pmodes = prev_mode_ids_cpu.scalar_type() == at::kInt
                          ? prev_mode_ids_cpu.contiguous()
                          : prev_mode_ids_cpu.to(at::kInt).contiguous();
  at::Tensor pml = prev_match_lens_cpu.scalar_type() == at::kInt
                       ? prev_match_lens_cpu.contiguous()
                       : prev_match_lens_cpu.to(at::kInt).contiguous();
  at::Tensor anchors = anchor_ids_cpu.scalar_type() == at::kLong
                           ? anchor_ids_cpu.contiguous()
                           : anchor_ids_cpu.to(at::kLong).contiguous();

  const int64_t prev_stride = ptoks.size(1);
  const int64_t* prev_ptr = prev_stride > 0 ? ptoks.data_ptr<int64_t>() : nullptr;
  const int64_t cont_stride = out_cont_tokens.size(1);

  if (cont_stride == max_draft) {
    eng->sync_and_match_batch(bs, keys.data_ptr<int64_t>(), prev_ptr, prev_stride,
                              plens.data_ptr<int32_t>(), pmodes.data_ptr<int32_t>(),
                              pml.data_ptr<int32_t>(), anchors.data_ptr<int64_t>(),
                              static_cast<int32_t>(max_draft),
                              static_cast<int32_t>(min_match),
                              out_cont_tokens.data_ptr<int64_t>(),
                              out_meta.data_ptr<int32_t>());
  } else {
    const int64_t* k_ptr = keys.data_ptr<int64_t>();
    const int32_t* l_ptr = plens.data_ptr<int32_t>();
    const int32_t* md_ptr = pmodes.data_ptr<int32_t>();
    const int32_t* ml_ptr = pml.data_ptr<int32_t>();
    const int64_t* a_ptr = anchors.data_ptr<int64_t>();
    int64_t* c_ptr = out_cont_tokens.data_ptr<int64_t>();
    int32_t* m_ptr = out_meta.data_ptr<int32_t>();
    for (int64_t b = 0; b < bs; ++b) {
      eng->sync_and_match_batch(1, k_ptr + b,
                                prev_ptr != nullptr ? (prev_ptr + b * prev_stride)
                                                    : nullptr,
                                prev_stride, l_ptr + b, md_ptr + b, ml_ptr + b,
                                a_ptr + b, static_cast<int32_t>(max_draft),
                                static_cast<int32_t>(min_match),
                                c_ptr + b * cont_stride, m_ptr + b * 5);
    }
  }
}

void torch_suffix_store_bind_session(int64_t store_id, int64_t req_key,
                                     int64_t session_key) {
  if (auto eng = suffix_store_get(store_id)) {
    eng->bind_session(req_key, session_key);
  }
}

void torch_suffix_store_session_append(int64_t store_id, int64_t session_key,
                                       const at::Tensor& tokens_cpu) {
  TORCH_CHECK(tokens_cpu.device().is_cpu(), "tokens_cpu must be CPU");
  auto eng = suffix_store_get(store_id);
  TORCH_CHECK(eng != nullptr, "Invalid suffix store_id: ", store_id);
  at::Tensor t = tokens_cpu.contiguous().view({-1});
  if (t.scalar_type() == at::kLong) {
    eng->session_append_i64(session_key, t.data_ptr<int64_t>(), t.numel());
  } else if (t.scalar_type() == at::kInt) {
    eng->session_append_i32(session_key, t.data_ptr<int32_t>(), t.numel());
  } else {
    at::Tensor t64 = t.to(at::kLong).contiguous();
    eng->session_append_i64(session_key, t64.data_ptr<int64_t>(), t64.numel());
  }
}

void torch_suffix_store_session_seed_shadow(int64_t store_id, int64_t session_key,
                                            const at::Tensor& shadow_tokens_cpu) {
  TORCH_CHECK(shadow_tokens_cpu.device().is_cpu(), "shadow_tokens_cpu must be CPU");
  auto eng = suffix_store_get(store_id);
  TORCH_CHECK(eng != nullptr, "Invalid suffix store_id: ", store_id);
  at::Tensor t64 = shadow_tokens_cpu.to(at::kLong).contiguous().view({-1});
  eng->session_seed_shadow_i64(session_key, t64.data_ptr<int64_t>(), t64.numel());
}

void torch_suffix_store_session_erase(int64_t store_id, int64_t session_key) {
  if (auto eng = suffix_store_get(store_id)) {
    eng->session_erase(session_key);
  }
}

void torch_suffix_store_bind_workspace(int64_t store_id, int64_t req_key,
                                       int64_t workspace_key) {
  if (auto eng = suffix_store_get(store_id)) {
    eng->bind_workspace(req_key, workspace_key);
  }
}

void torch_suffix_store_workspace_seed(int64_t store_id, int64_t workspace_key,
                                       const at::Tensor& tokens_cpu) {
  TORCH_CHECK(tokens_cpu.device().is_cpu(), "tokens_cpu must be CPU");
  auto eng = suffix_store_get(store_id);
  TORCH_CHECK(eng != nullptr, "Invalid suffix store_id: ", store_id);
  at::Tensor t = tokens_cpu.contiguous().view({-1});
  if (t.scalar_type() == at::kLong) {
    eng->workspace_seed_i64(workspace_key, t.data_ptr<int64_t>(), t.numel());
  } else if (t.scalar_type() == at::kInt) {
    eng->workspace_seed_i32(workspace_key, t.data_ptr<int32_t>(), t.numel());
  } else {
    at::Tensor t64 = t.to(at::kLong).contiguous();
    eng->workspace_seed_i64(workspace_key, t64.data_ptr<int64_t>(), t64.numel());
  }
}

void torch_suffix_store_clear(int64_t store_id) {
  if (auto eng = suffix_store_get(store_id)) {
    eng->clear();
  }
}

void torch_suffix_store_workspace_erase(int64_t store_id, int64_t workspace_key) {
  if (auto eng = suffix_store_get(store_id)) {
    eng->workspace_erase(workspace_key);
  }
}

int64_t torch_suffix_store_graft_cap(int64_t store_id, int64_t req_key,
                                     int64_t match_len, int64_t max_graft) {
  auto eng = suffix_store_get(store_id);
  if (!eng) return 0;
  return static_cast<int64_t>(eng->compute_graft_cap(
      req_key, static_cast<int32_t>(match_len), static_cast<int32_t>(max_graft)));
}

double torch_suffix_store_get_graft_alpha(int64_t store_id, int64_t req_key) {
  auto eng = suffix_store_get(store_id);
  return eng ? static_cast<double>(eng->get_graft_alpha(req_key))
             : static_cast<double>(kSuffixDefaultGraftAlpha);
}

}  // namespace
}  // namespace blackwell_nvfp4

TORCH_LIBRARY_FRAGMENT(blackwell_nvfp4, m) {
  m.def("suffix_store_create(int max_requests, int max_prompt_tokens) -> int");
  m.def("suffix_store_destroy(int store_id) -> ()");
  m.def("suffix_store_clear(int store_id) -> ()");
  m.def("suffix_store_erase(int store_id, int req_key) -> ()");
  m.def("suffix_store_seed(int store_id, int req_key, Tensor tokens_cpu) -> ()");
  m.def(
      "suffix_store_seed_shadow(int store_id, int req_key, "
      "Tensor shadow_tokens_cpu) -> ()");
  m.def(
      "suffix_store_configure_markers(int store_id, Tensor json_open_flat_cpu, "
      "Tensor json_open_lens_cpu, Tensor divider_flat_cpu, "
      "Tensor divider_lens_cpu, Tensor newline_ids_cpu, "
      "Tensor newline_pairs_cpu) -> ()");
  m.def("suffix_store_append(int store_id, int req_key, Tensor tokens_cpu) -> ()");
  m.def(
      "suffix_store_record_outcome(int store_id, int req_key, int mode_id, "
      "int match_len, int accept_len) -> ()");
  m.def(
      "suffix_store_match_batch(int store_id, Tensor req_keys_cpu, "
      "Tensor anchor_ids_cpu, int max_draft, int min_match, "
      "Tensor(a!) out_cont_tokens, Tensor(b!) out_meta) -> ()");
  m.def(
      "suffix_store_sync_and_match_batch(int store_id, Tensor req_keys_cpu, "
      "Tensor prev_tokens_cpu, Tensor prev_lens_cpu, Tensor prev_mode_ids_cpu, "
      "Tensor prev_match_lens_cpu, Tensor anchor_ids_cpu, int max_draft, "
      "int min_match, Tensor(a!) out_cont_tokens, Tensor(b!) out_meta) -> ()");
  m.def("suffix_store_bind_session(int store_id, int req_key, int session_key) -> ()");
  m.def(
      "suffix_store_session_append(int store_id, int session_key, "
      "Tensor tokens_cpu) -> ()");
  m.def(
      "suffix_store_session_seed_shadow(int store_id, int session_key, "
      "Tensor shadow_tokens_cpu) -> ()");
  m.def("suffix_store_session_erase(int store_id, int session_key) -> ()");
  m.def("suffix_store_bind_workspace(int store_id, int req_key, int workspace_key) -> ()");
  m.def(
      "suffix_store_workspace_seed(int store_id, int workspace_key, "
      "Tensor tokens_cpu) -> ()");
  m.def("suffix_store_workspace_erase(int store_id, int workspace_key) -> ()");
  m.def(
      "suffix_store_graft_cap(int store_id, int req_key, int match_len, "
      "int max_graft) -> int");
  m.def("suffix_store_get_graft_alpha(int store_id, int req_key) -> float");
}

TORCH_LIBRARY_IMPL(blackwell_nvfp4, CompositeImplicitAutograd, m) {
  m.impl("suffix_store_create", &blackwell_nvfp4::torch_suffix_store_create);
  m.impl("suffix_store_destroy", &blackwell_nvfp4::torch_suffix_store_destroy);
  m.impl("suffix_store_clear", &blackwell_nvfp4::torch_suffix_store_clear);
  m.impl("suffix_store_erase", &blackwell_nvfp4::torch_suffix_store_erase);
  m.impl("suffix_store_record_outcome",
         &blackwell_nvfp4::torch_suffix_store_record_outcome);
  m.impl("suffix_store_bind_session", &blackwell_nvfp4::torch_suffix_store_bind_session);
  m.impl("suffix_store_session_erase", &blackwell_nvfp4::torch_suffix_store_session_erase);
  m.impl("suffix_store_bind_workspace",
         &blackwell_nvfp4::torch_suffix_store_bind_workspace);
  m.impl("suffix_store_workspace_erase",
         &blackwell_nvfp4::torch_suffix_store_workspace_erase);
  m.impl("suffix_store_graft_cap", &blackwell_nvfp4::torch_suffix_store_graft_cap);
  m.impl("suffix_store_get_graft_alpha",
         &blackwell_nvfp4::torch_suffix_store_get_graft_alpha);
}

TORCH_LIBRARY_IMPL(blackwell_nvfp4, CPU, m) {
  m.impl("suffix_store_seed", &blackwell_nvfp4::torch_suffix_store_seed);
  m.impl("suffix_store_seed_shadow", &blackwell_nvfp4::torch_suffix_store_seed_shadow);
  m.impl("suffix_store_configure_markers",
         &blackwell_nvfp4::torch_suffix_store_configure_markers);
  m.impl("suffix_store_append", &blackwell_nvfp4::torch_suffix_store_append);
  m.impl("suffix_store_match_batch", &blackwell_nvfp4::torch_suffix_store_match_batch);
  m.impl("suffix_store_sync_and_match_batch",
         &blackwell_nvfp4::torch_suffix_store_sync_and_match_batch);
  m.impl("suffix_store_session_append",
         &blackwell_nvfp4::torch_suffix_store_session_append);
  m.impl("suffix_store_session_seed_shadow",
         &blackwell_nvfp4::torch_suffix_store_session_seed_shadow);
  m.impl("suffix_store_workspace_seed",
         &blackwell_nvfp4::torch_suffix_store_workspace_seed);
}

#endif  // BLACKWELL_NVFP4_WITH_TORCH
