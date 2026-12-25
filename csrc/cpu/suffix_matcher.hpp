// Bare-metal C++20 Stage-0 suffix / prompt-lookup matcher for Muse-Glimmer-1.5.
//
// Features:
// - Fixed-capacity O(1) LRU request pool keyed by int64 req_key.
// - Per-request open-addressing power-of-2 flat hash table mapping 63-bit
//   3-gram keys (21 bits/token, vocab up to 2,097,151) to inline Ring16
//   position buffers (zero per-key heap allocations).
// - Backward match extension up to 64 tokens with newest-first tie breaking.
// - Hard anchor_token_id self-alignment check (-1 disables check).
// - Exact streak and cooldown state machine matching muse_suffix_lookup.py.
// - Clean standalone C++20 compilation (zero PyTorch dependency unless
//   BLACKWELL_TURBO_WITH_TORCH is defined) plus C-ABI exports for ctypes.

#pragma once

#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

#if defined(_WIN32)
#define BWNVFP4_EXPORT __declspec(dllexport)
#else
#define BWNVFP4_EXPORT __attribute__((visibility("default")))
#endif

namespace blackwell_turbo {

inline constexpr int32_t kSuffixTokenBits = 21;
inline constexpr uint64_t kSuffixTokenMask = (uint64_t{1} << kSuffixTokenBits) - 1u;
inline constexpr int32_t kSuffixMaxPosPer3Gram = 16;
inline constexpr int32_t kSuffixMaxBackMatch = 64;
inline constexpr int32_t kSuffixMaxShadowArenas = 8;
inline constexpr int32_t kSuffixMaxSessions = 64;
inline constexpr int32_t kSuffixMaxWorkspaces = 16;
inline constexpr int32_t kSuffixMaxWorkspaceArenas = 16;
inline constexpr int32_t kSuffixWorkspaceTriggerMaxMatch = 6;
inline constexpr float kSuffixDefaultGraftAlpha = 2.0f;
inline constexpr float kSuffixGraftAlphaMin = 0.5f;
inline constexpr float kSuffixGraftAlphaMax = 8.0f;
inline constexpr float kSuffixGraftEmaDecay = 0.75f;
inline constexpr int32_t kSuffixAnchorMinSpan = 20;
inline constexpr int32_t kSuffixAnchorJumpMatchLen = 16;
inline constexpr int32_t kSuffixCursorMinActivateMatch = 12;
inline constexpr int32_t kSuffixCursorMinActivateSpan = 16;
inline constexpr int32_t kSuffixCursorMaxMisses = 2;
inline constexpr int32_t kSuffixCursorMaxDrift = 128;

// Mode IDs matching the locked torch.ops.blackwell_turbo contract.
inline constexpr int32_t kSuffixModeNone = 0;
inline constexpr int32_t kSuffixModeStage0Linear = 1;
inline constexpr int32_t kSuffixModeTierBGraft = 2;
inline constexpr int32_t kSuffixModeStage1Tree = 3;

inline uint64_t pack3_tokens(int32_t a, int32_t b, int32_t c) noexcept {
  return ((static_cast<uint64_t>(static_cast<uint32_t>(a)) & kSuffixTokenMask) << 42) |
         ((static_cast<uint64_t>(static_cast<uint32_t>(b)) & kSuffixTokenMask) << 21) |
         (static_cast<uint64_t>(static_cast<uint32_t>(c)) & kSuffixTokenMask);
}

inline uint64_t splitmix64_mix(uint64_t x) noexcept {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  x ^= x >> 31;
  return x;
}

// Inline 16-entry circular buffer of 3-gram end positions (used for repeated 3-grams).
struct Ring16 {
  int32_t pos[kSuffixMaxPosPer3Gram];
  uint8_t head;
  uint8_t count;

  inline void init(int32_t p) noexcept {
    pos[0] = p;
    head = 0;
    count = 1;
  }

  inline void init_pair(int32_t p0, int32_t p1) noexcept {
    pos[0] = p0;
    pos[1] = p1;
    head = 0;
    count = 2;
  }

  inline void push(int32_t p) noexcept {
    if (count < kSuffixMaxPosPer3Gram) {
      pos[count++] = p;
    } else {
      pos[head] = p;
      head = static_cast<uint8_t>((head + 1u) & 15u);
    }
  }

  // Returns the k-th most recent position (k = 0 is newest, k = count - 1 is oldest).
  inline int32_t newest(uint8_t k) const noexcept {
    return pos[(static_cast<uint32_t>(head) + static_cast<uint32_t>(count) - 1u -
                static_cast<uint32_t>(k)) &
               15u];
  }
};

// Open-addressing power-of-2 flat hash table mapping 63-bit packed 3-grams to
// inline single-occurrence positions or compact Ring16 overflow entries.
// 16-byte buckets fit 4 per 64B cache line (5x smaller than inline Ring16[cap],
// cutting L3 footprint and Linux page faults at 64K-256K prompt lengths).
class FlatGram3Map {
 public:
  static constexpr uint64_t kEmptyKey = ~uint64_t{0};

  struct Bucket {
    uint64_t key;
    int32_t first_pos;
    int32_t overflow_idx;  // -1 if unique (count == 1), else index in rings_
  };
  static_assert(sizeof(Bucket) == 16, "FlatGram3Map::Bucket must stay 16 bytes");

  struct LookupResult {
    const Ring16* ring = nullptr;
    int32_t single_pos = -1;
    bool found = false;
  };

  FlatGram3Map() = default;
  FlatGram3Map(const FlatGram3Map&) = delete;
  FlatGram3Map& operator=(const FlatGram3Map&) = delete;
  FlatGram3Map(FlatGram3Map&&) noexcept = default;
  FlatGram3Map& operator=(FlatGram3Map&&) noexcept = default;

  void reserve_for_insert(size_t extra_items);
  void insert(uint64_t key, int32_t pos);
  void insert_reserved(uint64_t key, int32_t pos);
  void insert_bulk_reserved(const int32_t* base, size_t p0, size_t end);
  LookupResult find(uint64_t key) const noexcept;
  void clear_and_maybe_shrink(size_t max_retained_capacity = 4096);

  size_t size() const noexcept { return size_; }
  size_t capacity() const noexcept { return capacity_; }

 private:
  void rehash(size_t new_capacity);
  void promote_or_push(Bucket& b, int32_t pos);
  static size_t next_pow2(size_t n) noexcept;

  std::unique_ptr<Bucket[]> buckets_;
  std::vector<Ring16> rings_;
  size_t capacity_ = 0;
  size_t mask_ = 0;
  size_t size_ = 0;
  size_t grow_threshold_ = 0;
};

struct MatchResult {
  int32_t aligned = 0;
  int32_t best_match_len = 0;
  int32_t cont_len = 0;
  int32_t cooldown = 0;
  int32_t streak = 0;
};

// Bounded LRU store of per-request suffix matchers.
class SuffixMatcherEngine {
 public:
  explicit SuffixMatcherEngine(int64_t max_requests = 256,
                               int64_t max_prompt_tokens = 262144);

  void clear();
  void erase(int64_t req_key);

  void seed_i64(int64_t req_key, const int64_t* tokens, int64_t num_tokens);
  void seed_i32(int64_t req_key, const int32_t* tokens, int64_t num_tokens);

  // Append one or more sentinel-separated shadow token arenas for a live
  // request (lock-free hash table construction outside mu_).
  void seed_shadow_i64(int64_t req_key, const int64_t* tokens, int64_t num_tokens);
  void seed_shadow_i32(int64_t req_key, const int32_t* tokens, int64_t num_tokens);

  // Configure tokenizer-derived structural markers (zero hard-coded field names):
  // - json_open_*: RFC 8259 JSON key-value open sequences (e.g. `": "`, `":"`)
  // - divider_*: standard block-divider line sequences (e.g. `=======\n`)
  // - newline_ids: vocab token IDs ending in `\n` or `\\n`
  // - newline_pairs: flattened [a0, b0, a1, b1, ...] 2-token escaped newline pairs
  void configure_markers(const int64_t* json_open_flat, int64_t json_open_flat_len,
                         const int32_t* json_open_lens, int64_t num_json_open,
                         const int64_t* divider_flat, int64_t divider_flat_len,
                         const int32_t* divider_lens, int64_t num_dividers,
                         const int64_t* newline_ids, int64_t num_newline_ids,
                         const int64_t* newline_pairs, int64_t num_newline_pairs);

  void append_i64(int64_t req_key, const int64_t* tokens, int64_t num_tokens);
  void append_i32(int64_t req_key, const int32_t* tokens, int64_t num_tokens);

  void record_outcome(int64_t req_key, int32_t mode_id, int32_t match_len,
                      int32_t accept_len);

  // AgSpec Tier-2 Session Arena (LRU 64) and Tier-3 Workspace/Repo Arena (LRU 16),
  // plus online EMA proportional graft cap L_graft = clip(round(alpha * match_len), 1, L_max).
  void bind_session(int64_t req_key, int64_t session_key);
  void session_append_i64(int64_t session_key, const int64_t* tokens, int64_t num_tokens);
  void session_append_i32(int64_t session_key, const int32_t* tokens, int64_t num_tokens);
  void session_seed_shadow_i64(int64_t session_key, const int64_t* tokens, int64_t num_tokens);
  void session_erase(int64_t session_key);

  void bind_workspace(int64_t req_key, int64_t workspace_key);
  void workspace_seed_i64(int64_t workspace_key, const int64_t* tokens, int64_t num_tokens);
  void workspace_seed_i32(int64_t workspace_key, const int32_t* tokens, int64_t num_tokens);
  void workspace_erase(int64_t workspace_key);

  int32_t compute_graft_cap(int64_t req_key, int32_t match_len, int32_t max_graft) const;
  float get_graft_alpha(int64_t req_key) const;
  int64_t active_sessions() const;
  int64_t active_workspaces() const;

  MatchResult match_one(int64_t req_key, int64_t anchor_id, int32_t max_draft,
                        int32_t min_match, int64_t* out_cont_tokens);

  void match_batch(int64_t batch_size, const int64_t* req_keys,
                   const int64_t* anchor_ids, int32_t max_draft, int32_t min_match,
                   int64_t* out_cont_tokens, int32_t* out_meta);

  void sync_and_match_batch(int64_t batch_size, const int64_t* req_keys,
                            const int64_t* prev_tokens, int64_t prev_tokens_stride,
                            const int32_t* prev_lens, const int32_t* prev_mode_ids,
                            const int32_t* prev_match_lens,
                            const int64_t* anchor_ids, int32_t max_draft,
                            int32_t min_match, int64_t* out_cont_tokens,
                            int32_t* out_meta);

  int64_t active_requests() const;
  int64_t request_len(int64_t req_key) const;
  int64_t shadow_arena_count(int64_t req_key) const;

 private:
  static constexpr uint32_t kInvalidSlot = ~uint32_t{0};

  struct TokenPattern {
    std::vector<int32_t> tokens;
  };

  struct MarkerConfig {
    std::vector<TokenPattern> json_open_patterns;
    std::vector<TokenPattern> divider_patterns;
    std::vector<uint64_t> newline_bitmap;
    int32_t max_newline_id = -1;
    std::vector<std::pair<int32_t, int32_t>> newline_pairs;

    inline bool is_newline_tok(int32_t tok) const noexcept {
      if (tok < 0 || tok > max_newline_id) {
        return false;
      }
      const size_t u = static_cast<size_t>(tok);
      return ((newline_bitmap[u >> 6] >> (u & 63u)) & uint64_t{1}) != 0;
    }

    inline bool is_newline_pair(int32_t prev_tok, int32_t cur_tok) const noexcept {
      for (const auto& pr : newline_pairs) {
        if (pr.first == prev_tok && pr.second == cur_tok) {
          return true;
        }
      }
      return false;
    }

    inline bool is_line_end_at(const int32_t* data, int32_t idx) const noexcept {
      if (idx < 0) {
        return false;
      }
      if (is_newline_tok(data[idx])) {
        return true;
      }
      if (idx >= 1 && !newline_pairs.empty() && is_newline_pair(data[idx - 1], data[idx])) {
        return true;
      }
      return false;
    }

    inline bool has_newline_markers() const noexcept {
      return max_newline_id >= 0 || !newline_pairs.empty();
    }
  };

  struct ShadowArena {
    std::vector<int32_t> tokens;  // framed with sentinel -1 at [0] and [size-1]
    FlatGram3Map gram3;
  };

  struct SessionEntry {
    int64_t session_key = 0;
    uint64_t generation = 0;
    bool compacting = false;
    std::vector<int32_t> tokens;  // sentinel -1 framed segments
    FlatGram3Map gram3;
    std::vector<ShadowArena> shadow_arenas;
  };

  struct WorkspaceEntry {
    int64_t workspace_key = 0;
    std::vector<ShadowArena> arenas;
  };

  struct RequestSlot {
    int64_t req_key = 0;
    uint64_t slot_generation = 0;
    std::vector<int32_t> tokens;
    FlatGram3Map gram3;
    std::vector<ShadowArena> shadow_arenas;
    uint32_t lru_prev = kInvalidSlot;
    uint32_t lru_next = kInvalidSlot;
    int32_t stage0_cooldown = 0;
    int32_t stage0_streak = 0;
    int32_t prompt_len = 0;
    // General sibling-string / block-divider anchor state (zero field names).
    int32_t cur_span_output_start = -1;
    int32_t cur_span_len = 0;
    int32_t cur_span_miss_tokens = 0;
    int32_t last_json_open_end = -1;
    int32_t anchor_output_start = -1;
    int32_t anchor_output_end = -1;
    bool anchor_consumed = false;
    bool anchor_triggered = false;
    bool last_step_matched = false;
    // Cursor-tracked next-line re-acquisition state.
    bool cursor_active = false;
    int32_t cursor_arena = -1;  // -1 = raw tokens, >=0 = shadow_arenas[idx]
    int32_t cursor_pos = -1;
    int32_t cursor_last_output_len = 0;
    int32_t cursor_miss_count = 0;
    bool last_match_was_cursor_jump = false;
    bool prompt_seeded = false;
    bool in_use = false;
    int64_t session_key = 0;
    int64_t workspace_key = 0;
    float graft_alpha = kSuffixDefaultGraftAlpha;

    void reset() {
      ++slot_generation;
      req_key = 0;
      tokens.clear();
      if (tokens.capacity() > 8192) {
        std::vector<int32_t>().swap(tokens);
      }
      gram3.clear_and_maybe_shrink(4096);
      shadow_arenas.clear();
      std::vector<ShadowArena>().swap(shadow_arenas);
      lru_prev = kInvalidSlot;
      lru_next = kInvalidSlot;
      stage0_cooldown = 0;
      stage0_streak = 0;
      prompt_len = 0;
      cur_span_output_start = -1;
      cur_span_len = 0;
      cur_span_miss_tokens = 0;
      last_json_open_end = -1;
      anchor_output_start = -1;
      anchor_output_end = -1;
      anchor_consumed = false;
      anchor_triggered = false;
      last_step_matched = false;
      cursor_active = false;
      cursor_arena = -1;
      cursor_pos = -1;
      cursor_last_output_len = 0;
      cursor_miss_count = 0;
      last_match_was_cursor_jump = false;
      prompt_seeded = false;
      in_use = false;
      session_key = 0;
      workspace_key = 0;
      graft_alpha = kSuffixDefaultGraftAlpha;
    }
  };

  // Flat open-addressing map for req_key -> slot_idx with backward-shift deletion.
  class ReqKeyMap {
   public:
    explicit ReqKeyMap(size_t max_requests);

    uint32_t find(int64_t key) const noexcept;
    void insert(int64_t key, uint32_t slot) noexcept;
    void erase(int64_t key) noexcept;
    void clear() noexcept;

   private:
    struct Bucket {
      int64_t key = 0;
      uint32_t slot = kInvalidSlot;
      uint8_t occupied = 0;
    };

    std::vector<Bucket> buckets_;
    size_t mask_ = 0;
  };

  uint32_t find_slot_nolock(int64_t req_key) const noexcept;
  uint32_t get_or_create_slot_nolock(int64_t req_key);
  void touch_lru_nolock(uint32_t slot_idx) noexcept;
  void unlink_lru_nolock(uint32_t slot_idx) noexcept;
  void push_front_lru_nolock(uint32_t slot_idx) noexcept;
  void erase_nolock(int64_t req_key);

  template <typename IntT>
  void seed_nolock(int64_t req_key, const IntT* tokens, int64_t num_tokens);

  template <typename IntT>
  void seed_shadow_impl(int64_t req_key, const IntT* tokens, int64_t num_tokens);

  template <typename IntT>
  void session_append_impl(int64_t session_key, const IntT* tokens, int64_t num_tokens);

  template <typename IntT>
  void workspace_seed_impl(int64_t workspace_key, const IntT* tokens, int64_t num_tokens);

  SessionEntry* get_or_create_session_nolock(int64_t session_key);
  const SessionEntry* find_session_nolock(int64_t session_key);
  WorkspaceEntry* get_or_create_workspace_nolock(int64_t workspace_key);
  const WorkspaceEntry* find_workspace_nolock(int64_t workspace_key);

  template <typename IntT>
  void append_slot_nolock(RequestSlot& slot, const IntT* tokens, int64_t num_tokens,
                          bool is_output);

  void record_outcome_nolock(int64_t req_key, int32_t mode_id, int32_t match_len,
                             int32_t accept_len);

  MatchResult match_one_nolock(int64_t req_key, int64_t anchor_id, int32_t max_draft,
                               int32_t min_match, int64_t* out_cont_tokens);

  int64_t max_requests_;
  int64_t max_prompt_tokens_;
  mutable std::mutex mu_;
  MarkerConfig marker_cfg_;
  std::vector<RequestSlot> slots_;
  std::vector<uint32_t> free_slots_;
  ReqKeyMap req_map_;
  uint32_t lru_head_ = kInvalidSlot;
  uint32_t lru_tail_ = kInvalidSlot;
  int64_t active_count_ = 0;

  std::list<SessionEntry> session_lru_;
  std::unordered_map<int64_t, std::list<SessionEntry>::iterator> session_map_;
  uint64_t next_session_gen_ = 1;
  std::list<WorkspaceEntry> workspace_lru_;
  std::unordered_map<int64_t, std::list<WorkspaceEntry>::iterator> workspace_map_;
};

// Global thread-safe store registry (store_id >= 1).
int64_t suffix_store_create_impl(int64_t max_requests, int64_t max_prompt_tokens);
void suffix_store_destroy_impl(int64_t store_id);
std::shared_ptr<SuffixMatcherEngine> suffix_store_get(int64_t store_id);

}  // namespace blackwell_turbo

// Lightweight C-ABI for ctypes loading and standalone native testing.
extern "C" {

BWNVFP4_EXPORT int64_t bwnvfp4_suffix_store_create(int64_t max_requests,
                                                   int64_t max_prompt_tokens);
BWNVFP4_EXPORT void bwnvfp4_suffix_store_destroy(int64_t store_id);
BWNVFP4_EXPORT void bwnvfp4_suffix_store_clear(int64_t store_id);
BWNVFP4_EXPORT void bwnvfp4_suffix_store_erase(int64_t store_id, int64_t req_key);
BWNVFP4_EXPORT void bwnvfp4_suffix_store_seed_i64(int64_t store_id, int64_t req_key,
                                                  const int64_t* tokens,
                                                  int64_t num_tokens);
BWNVFP4_EXPORT void bwnvfp4_suffix_store_seed_i32(int64_t store_id, int64_t req_key,
                                                  const int32_t* tokens,
                                                  int64_t num_tokens);
BWNVFP4_EXPORT void bwnvfp4_suffix_store_seed_shadow_i64(int64_t store_id,
                                                         int64_t req_key,
                                                         const int64_t* tokens,
                                                         int64_t num_tokens);
BWNVFP4_EXPORT void bwnvfp4_suffix_store_seed_shadow_i32(int64_t store_id,
                                                         int64_t req_key,
                                                         const int32_t* tokens,
                                                         int64_t num_tokens);
BWNVFP4_EXPORT void bwnvfp4_suffix_store_configure_markers(
    int64_t store_id, const int64_t* json_open_flat, int64_t json_open_flat_len,
    const int32_t* json_open_lens, int64_t num_json_open,
    const int64_t* divider_flat, int64_t divider_flat_len,
    const int32_t* divider_lens, int64_t num_dividers,
    const int64_t* newline_ids, int64_t num_newline_ids,
    const int64_t* newline_pairs, int64_t num_newline_pairs);
BWNVFP4_EXPORT void bwnvfp4_suffix_store_append_i64(int64_t store_id, int64_t req_key,
                                                    const int64_t* tokens,
                                                    int64_t num_tokens);
BWNVFP4_EXPORT void bwnvfp4_suffix_store_append_i32(int64_t store_id, int64_t req_key,
                                                    const int32_t* tokens,
                                                    int64_t num_tokens);
BWNVFP4_EXPORT void bwnvfp4_suffix_store_record_outcome(int64_t store_id,
                                                        int64_t req_key,
                                                        int32_t mode_id,
                                                        int32_t match_len,
                                                        int32_t accept_len);
BWNVFP4_EXPORT void bwnvfp4_suffix_store_match_batch(
    int64_t store_id, int64_t batch_size, const int64_t* req_keys,
    const int64_t* anchor_ids, int32_t max_draft, int32_t min_match,
    int64_t* out_cont_tokens, int32_t* out_meta);
BWNVFP4_EXPORT void bwnvfp4_suffix_store_sync_and_match_batch(
    int64_t store_id, int64_t batch_size, const int64_t* req_keys,
    const int64_t* prev_tokens, int64_t prev_tokens_stride, const int32_t* prev_lens,
    const int32_t* prev_mode_ids, const int32_t* prev_match_lens,
    const int64_t* anchor_ids, int32_t max_draft, int32_t min_match,
    int64_t* out_cont_tokens, int32_t* out_meta);
BWNVFP4_EXPORT int64_t bwnvfp4_suffix_store_active_requests(int64_t store_id);
BWNVFP4_EXPORT int64_t bwnvfp4_suffix_store_request_len(int64_t store_id,
                                                        int64_t req_key);
BWNVFP4_EXPORT int64_t bwnvfp4_suffix_store_shadow_count(int64_t store_id,
                                                         int64_t req_key);
BWNVFP4_EXPORT void bwnvfp4_suffix_store_bind_session(int64_t store_id, int64_t req_key,
                                                      int64_t session_key);
BWNVFP4_EXPORT void bwnvfp4_suffix_store_session_append_i64(int64_t store_id,
                                                            int64_t session_key,
                                                            const int64_t* tokens,
                                                            int64_t num_tokens);
BWNVFP4_EXPORT void bwnvfp4_suffix_store_session_seed_shadow_i64(int64_t store_id,
                                                                 int64_t session_key,
                                                                 const int64_t* tokens,
                                                                 int64_t num_tokens);
BWNVFP4_EXPORT void bwnvfp4_suffix_store_session_erase(int64_t store_id,
                                                       int64_t session_key);
BWNVFP4_EXPORT void bwnvfp4_suffix_store_bind_workspace(int64_t store_id, int64_t req_key,
                                                        int64_t workspace_key);
BWNVFP4_EXPORT void bwnvfp4_suffix_store_workspace_seed_i64(int64_t store_id,
                                                            int64_t workspace_key,
                                                            const int64_t* tokens,
                                                            int64_t num_tokens);
BWNVFP4_EXPORT void bwnvfp4_suffix_store_workspace_erase(int64_t store_id,
                                                         int64_t workspace_key);
BWNVFP4_EXPORT int32_t bwnvfp4_suffix_store_graft_cap(int64_t store_id, int64_t req_key,
                                                      int32_t match_len,
                                                      int32_t max_graft);
BWNVFP4_EXPORT float bwnvfp4_suffix_store_get_graft_alpha(int64_t store_id,
                                                          int64_t req_key);
BWNVFP4_EXPORT int64_t bwnvfp4_suffix_store_active_sessions(int64_t store_id);
BWNVFP4_EXPORT int64_t bwnvfp4_suffix_store_active_workspaces(int64_t store_id);

}  // extern "C"
