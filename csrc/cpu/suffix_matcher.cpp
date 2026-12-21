// Bare-metal C++20 Stage-0 suffix / prompt-lookup matcher implementation,
// C-ABI exports, and PyTorch torch.ops.blackwell_nvfp4 registration.

#include "suffix_matcher.hpp"

#include <algorithm>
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
  std::unique_ptr<uint64_t[]> new_keys(new uint64_t[new_capacity]);
  std::unique_ptr<Ring16[]> new_rings(new Ring16[new_capacity]);
  std::memset(new_keys.get(), 0xFF, new_capacity * sizeof(uint64_t));

  const size_t new_mask = new_capacity - 1u;
  if (capacity_ > 0 && size_ > 0) {
    const uint64_t* old_keys = keys_.get();
    const Ring16* old_rings = rings_.get();
    for (size_t i = 0; i < capacity_; ++i) {
      const uint64_t k = old_keys[i];
      if (k == kEmptyKey) {
        continue;
      }
      size_t idx = static_cast<size_t>(splitmix64_mix(k)) & new_mask;
      while (new_keys[idx] != kEmptyKey) {
        idx = (idx + 1u) & new_mask;
      }
      new_keys[idx] = k;
      const Ring16& src = old_rings[i];
      Ring16& dst = new_rings[idx];
      dst.head = src.head;
      dst.count = src.count;
      const uint8_t ncopy = src.count;
      for (uint8_t j = 0; j < ncopy; ++j) {
        dst.pos[j] = src.pos[j];
      }
    }
  }

  keys_ = std::move(new_keys);
  rings_ = std::move(new_rings);
  capacity_ = new_capacity;
  mask_ = new_mask;
  grow_threshold_ = (new_capacity * 7u) / 10u;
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

void FlatGram3Map::insert(uint64_t key, int32_t pos) {
  if (size_ >= grow_threshold_) {
    rehash(capacity_ == 0 ? 64u : capacity_ * 2u);
  }
  uint64_t* keys = keys_.get();
  Ring16* rings = rings_.get();
  const size_t mask = mask_;
  size_t idx = static_cast<size_t>(splitmix64_mix(key)) & mask;
  while (true) {
    const uint64_t cur = keys[idx];
    if (cur == key) {
      rings[idx].push(pos);
      return;
    }
    if (cur == kEmptyKey) {
      keys[idx] = key;
      rings[idx].init(pos);
      ++size_;
      return;
    }
    idx = (idx + 1u) & mask;
  }
}

const Ring16* FlatGram3Map::find(uint64_t key) const noexcept {
  if (size_ == 0) {
    return nullptr;
  }
  const uint64_t* keys = keys_.get();
  const size_t mask = mask_;
  size_t idx = static_cast<size_t>(splitmix64_mix(key)) & mask;
  while (true) {
    const uint64_t cur = keys[idx];
    if (cur == key) {
      return &rings_[idx];
    }
    if (cur == kEmptyKey) {
      return nullptr;
    }
    idx = (idx + 1u) & mask;
  }
}

void FlatGram3Map::clear_and_maybe_shrink(size_t max_retained_capacity) {
  size_ = 0;
  if (capacity_ == 0) {
    return;
  }
  if (capacity_ > max_retained_capacity) {
    keys_.reset();
    rings_.reset();
    capacity_ = 0;
    mask_ = 0;
    grow_threshold_ = 0;
  } else {
    std::memset(keys_.get(), 0xFF, capacity_ * sizeof(uint64_t));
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
}

void SuffixMatcherEngine::erase(int64_t req_key) {
  std::lock_guard<std::mutex> lk(mu_);
  erase_nolock(req_key);
}

template <typename IntT>
void SuffixMatcherEngine::append_slot_nolock(RequestSlot& slot, const IntT* tokens,
                                             int64_t num_tokens) {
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

  if (end < 3u) {
    return;
  }
  const size_t p0 = start < 2u ? 2u : start;
  const size_t new_grams = end - p0;
  slot.gram3.reserve_for_insert(new_grams);
  const int32_t* base = toks.data();
  for (size_t p = p0; p < end; ++p) {
    const uint64_t key = pack3_tokens(base[p - 2], base[p - 1], base[p]);
    slot.gram3.insert(key, static_cast<int32_t>(p));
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
    append_slot_nolock(slot, start_ptr, use_len);
  }
  slot.prompt_seeded = true;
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

void SuffixMatcherEngine::append_i64(int64_t req_key, const int64_t* tokens,
                                     int64_t num_tokens) {
  if (num_tokens <= 0 || tokens == nullptr) {
    return;
  }
  std::lock_guard<std::mutex> lk(mu_);
  const uint32_t slot_idx = get_or_create_slot_nolock(req_key);
  append_slot_nolock(slots_[slot_idx], tokens, num_tokens);
}

void SuffixMatcherEngine::append_i32(int64_t req_key, const int32_t* tokens,
                                     int64_t num_tokens) {
  if (num_tokens <= 0 || tokens == nullptr) {
    return;
  }
  std::lock_guard<std::mutex> lk(mu_);
  const uint32_t slot_idx = get_or_create_slot_nolock(req_key);
  append_slot_nolock(slots_[slot_idx], tokens, num_tokens);
}

void SuffixMatcherEngine::record_outcome_nolock(int64_t req_key, int32_t mode_id,
                                                int32_t /*match_len*/,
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
  const RequestSlot& st = slots_[slot_idx];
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
  const int32_t t0 = data[last_idx - 2];
  const int32_t t1 = data[last_idx - 1];
  const int32_t t2 = data[last_idx];
  const uint64_t key = pack3_tokens(t0, t1, t2);
  const Ring16* candidates = st.gram3.find(key);
  if (candidates == nullptr || candidates->count == 0) {
    return res;
  }

  int32_t best_len = 0;
  int32_t best_pos = -1;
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
      if (best_len >= kSuffixMaxBackMatch) {
        break;
      }
    }
  }

  if (best_len < min_match || best_pos < 0) {
    return res;
  }

  const int32_t start = best_pos + 1;
  const int32_t end = std::min<int32_t>(start + max_draft, n);
  const int32_t cont_len = end - start;
  if (out_cont_tokens != nullptr && cont_len > 0) {
    for (int32_t i = 0; i < cont_len; ++i) {
      out_cont_tokens[i] = static_cast<int64_t>(data[start + i]);
    }
  }
  res.best_match_len = best_len;
  res.cont_len = cont_len;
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
                         n_append);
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

}  // namespace
}  // namespace blackwell_nvfp4

TORCH_LIBRARY_FRAGMENT(blackwell_nvfp4, m) {
  m.def("suffix_store_create(int max_requests, int max_prompt_tokens) -> int");
  m.def("suffix_store_destroy(int store_id) -> ()");
  m.def("suffix_store_erase(int store_id, int req_key) -> ()");
  m.def("suffix_store_seed(int store_id, int req_key, Tensor tokens_cpu) -> ()");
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
}

TORCH_LIBRARY_IMPL(blackwell_nvfp4, CompositeImplicitAutograd, m) {
  m.impl("suffix_store_create", &blackwell_nvfp4::torch_suffix_store_create);
  m.impl("suffix_store_destroy", &blackwell_nvfp4::torch_suffix_store_destroy);
  m.impl("suffix_store_erase", &blackwell_nvfp4::torch_suffix_store_erase);
  m.impl("suffix_store_record_outcome",
         &blackwell_nvfp4::torch_suffix_store_record_outcome);
}

TORCH_LIBRARY_IMPL(blackwell_nvfp4, CPU, m) {
  m.impl("suffix_store_seed", &blackwell_nvfp4::torch_suffix_store_seed);
  m.impl("suffix_store_append", &blackwell_nvfp4::torch_suffix_store_append);
  m.impl("suffix_store_match_batch", &blackwell_nvfp4::torch_suffix_store_match_batch);
  m.impl("suffix_store_sync_and_match_batch",
         &blackwell_nvfp4::torch_suffix_store_sync_and_match_batch);
}

#endif  // BLACKWELL_NVFP4_WITH_TORCH
