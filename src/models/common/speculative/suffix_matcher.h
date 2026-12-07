#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <span>
#include <vector>

namespace ninfer::models::speculative {

struct SuffixDraftRow {
    std::uint32_t count     = 0;
    std::uint32_t match_len = 0;
    std::array<std::int32_t, 16> tokens{};
};

[[nodiscard]] inline bool suffix_draft_enabled() noexcept {
    static const bool enabled = []() {
        const char* env = std::getenv("NINFER_SUFFIX_DRAFT");
        return env && env[0] == '1';
    }();
    return enabled;
}

[[nodiscard]] inline std::uint32_t suffix_min_match_length() noexcept {
    static const std::uint32_t min_len = []() -> std::uint32_t {
        const char* env = std::getenv("NINFER_SUFFIX_MIN_MATCH");
        if (!env || !env[0]) return 4U;
        const long v = std::strtol(env, nullptr, 10);
        if (v < 2) return 2U;
        if (v > 16) return 16U;
        return static_cast<std::uint32_t>(v);
    }();
    return min_len;
}

[[nodiscard]] inline std::uint32_t suffix_max_probes() noexcept {
    const char* env = std::getenv("NINFER_SUFFIX_MAX_PROBES");
    if (!env || !env[0]) return 32U;
    char* end    = nullptr;
    const long v = std::strtol(env, &end, 10);
    if (!end || *end != '\0') return 32U;
    if (v < 1) return 1U;
    if (v > 256) return 256U;
    return static_cast<std::uint32_t>(v);
}

// Incremental O(1)-amortized n-gram suffix matcher over a sequence's token ledger.
// Allocates zero memory until first sync(); bounded to 65536 buckets (256 KiB) + 4 B/token.
class SuffixMatcher {
public:
    static constexpr std::uint32_t kNgram       = 4;
    static constexpr std::uint32_t kBuckets     = 65536; // power of 2
    static constexpr std::uint32_t kBucketMask  = kBuckets - 1;
    static constexpr std::uint32_t kMaxProbes   = 32; // default when max_probes == 0
    static constexpr std::uint32_t kMaxCompare  = 32;
    static constexpr std::uint32_t kInvalidPos  = std::numeric_limits<std::uint32_t>::max();

    void reset() {
        if (!head_.empty()) std::fill(head_.begin(), head_.end(), kInvalidPos);
        prev_.clear();
        indexed_end_ = 0;
    }

    template <class TokenSeq>
    void sync(const TokenSeq& tokens) {
        const std::size_t n = tokens.size();
        if (n < indexed_end_) reset();
        if (n < kNgram) return;
        if (head_.empty()) head_.assign(kBuckets, kInvalidPos);
        if (prev_.size() < n) prev_.resize(n, kInvalidPos);
        const std::size_t start = std::max<std::size_t>(indexed_end_, kNgram - 1);
        for (std::size_t pos = start; pos < n; ++pos) {
            const std::uint32_t h = hash4(tokens[pos - 3], tokens[pos - 2],
                                          tokens[pos - 1], tokens[pos]);
            prev_[pos] = head_[h];
            head_[h]   = static_cast<std::uint32_t>(pos);
        }
        indexed_end_ = n;
    }

    // Finds the best earlier occurrence of the current suffix in `tokens` and extracts
    // up to `max_draft` continuation tokens. Prefers candidates with full `max_draft`
    // continuation, then longest backward match, then most recent position.
    template <class TokenSeq>
    [[nodiscard]] SuffixDraftRow lookup(const TokenSeq& tokens, std::uint32_t max_draft,
                                        std::uint32_t min_match  = kNgram,
                                        std::uint32_t max_probes = 0) const {
        SuffixDraftRow best{};
        const std::size_t n = tokens.size();
        if (!max_draft || n < kNgram + 1 || head_.empty()) return best;
        max_draft = std::min<std::uint32_t>(max_draft, static_cast<std::uint32_t>(best.tokens.size()));
        min_match = std::max<std::uint32_t>(min_match, kNgram);

        const std::int32_t t0 = tokens[n - 4];
        const std::int32_t t1 = tokens[n - 3];
        const std::int32_t t2 = tokens[n - 2];
        const std::int32_t t3 = tokens[n - 1];
        const std::uint32_t h = hash4(t0, t1, t2, t3);

        std::uint32_t best_pos   = kInvalidPos;
        std::uint32_t best_len   = 0;
        std::uint32_t best_avail = 0;

        std::uint32_t cand = head_[h];
        const std::uint32_t probe_limit = max_probes ? max_probes : suffix_max_probes();
        for (std::uint32_t probe = 0; probe < probe_limit && cand != kInvalidPos; ++probe) {
            const std::uint32_t next = cand < prev_.size() ? prev_[cand] : kInvalidPos;
            if (cand + 1 < n && cand >= kNgram - 1) {
                if (tokens[cand] == t3 && tokens[cand - 1] == t2 &&
                    tokens[cand - 2] == t1 && tokens[cand - 3] == t0) {
                    std::uint32_t mlen = kNgram;
                    const std::uint32_t max_back =
                        std::min<std::uint32_t>(kMaxCompare, cand + 1);
                    while (mlen < max_back &&
                           tokens[cand - mlen] == tokens[n - 1 - mlen]) {
                        ++mlen;
                    }
                    if (mlen >= min_match) {
                        const std::uint32_t avail = std::min<std::uint32_t>(
                            max_draft, static_cast<std::uint32_t>(n - 1 - cand));
                        const bool cand_full = avail >= max_draft;
                        const bool best_full = best_avail >= max_draft;
                        const bool better =
                            best_pos == kInvalidPos ||
                            (cand_full && !best_full) ||
                            (cand_full == best_full && mlen > best_len) ||
                            (cand_full == best_full && mlen == best_len && cand > best_pos);
                        if (better) {
                            best_pos   = cand;
                            best_len   = mlen;
                            best_avail = avail;
                        }
                    }
                }
            }
            cand = next;
        }
        if (best_pos != kInvalidPos && best_avail > 0) {
            best.count     = best_avail;
            best.match_len = best_len;
            for (std::uint32_t i = 0; i < best_avail; ++i)
                best.tokens[i] = tokens[best_pos + 1 + i];
        }
        return best;
    }

    [[nodiscard]] std::size_t indexed_size() const noexcept { return indexed_end_; }

private:
    static std::uint32_t hash4(std::int32_t a, std::int32_t b, std::int32_t c,
                               std::int32_t d) noexcept {
        std::uint64_t x = static_cast<std::uint32_t>(a);
        x = (x * 0x9e3779b97f4a7c15ULL) ^ static_cast<std::uint32_t>(b);
        x = (x * 0x9e3779b97f4a7c15ULL) ^ static_cast<std::uint32_t>(c);
        x = (x * 0x9e3779b97f4a7c15ULL) ^ static_cast<std::uint32_t>(d);
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdULL;
        x ^= x >> 33;
        return static_cast<std::uint32_t>(x) & kBucketMask;
    }

    std::vector<std::uint32_t> head_;
    std::vector<std::uint32_t> prev_;
    std::size_t indexed_end_ = 0;
};

} // namespace ninfer::models::speculative
