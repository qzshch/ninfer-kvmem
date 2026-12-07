#pragma once

#include "runtime/contract/recovery.h"

#include <algorithm>
#include <list>
#include <unordered_map>
#include <vector>

namespace ninfer::runtime {

// Runtime indexes cache visibility. Native owns exact semantic prefix matching and lifetime.
template <class Model>
class PrefixIndex {
public:
    using Handle  = typename Model::CheckpointHandle;
    using Session = typename Model::Session;
    using Base    = typename Model::RequestBasePlan;

    PrefixIndex()                                  = default;
    PrefixIndex(const PrefixIndex&)                = delete;
    PrefixIndex& operator=(const PrefixIndex&)     = delete;
    PrefixIndex(PrefixIndex&&) noexcept            = default;
    PrefixIndex& operator=(PrefixIndex&&) noexcept = default;

    void insert(Session& session, Handle handle, CheckpointRole role) {
        if (entries_.contains(handle)) return;
        const auto prefix   = session.checkpoint_prefix(handle);
        const auto frontier = session.checkpoint_metadata(handle).frontier;
        auto& group         = prefixes_[prefix];
        group.push_back({handle, role, frontier});
        entries_.emplace(handle, Location{prefix, std::prev(group.end())});
        ++counters(role).retained;
        ++counters(role).published;
    }

    void erase(Handle handle, bool reclaimed = false) {
        const auto found = entries_.find(handle);
        if (found == entries_.end()) return;
        const auto role     = found->second.entry->role;
        const auto frontier = found->second.entry->frontier;
        const auto prefix   = found->second.prefix;
        auto& value         = counters(role);
        --value.retained;
        ++value.released;
        const auto group = prefixes_.find(prefix);
        group->second.erase(found->second.entry);
        if (reclaimed) {
            ++value.reclaimed;
            ++evicted_checkpoints_;
            std::uint32_t max_remaining = 0;
            for (const auto& other : group->second) {
                if (other.frontier > max_remaining) max_remaining = other.frontier;
            }
            if (frontier > max_remaining) {
                evicted_tokens_ += static_cast<std::uint64_t>(frontier - max_remaining);
            }
            if (evicted_frontiers_.size() >= 4096 && !evicted_frontiers_.contains(prefix)) {
                evicted_frontiers_.erase(evicted_frontiers_.begin());
            }
            auto& prev_ev = evicted_frontiers_[prefix];
            if (frontier > prev_ev) prev_ev = frontier;
        }
        if (group->second.empty()) prefixes_.erase(group);
        entries_.erase(found);
    }

    [[nodiscard]] std::uint64_t evicted_checkpoints() const noexcept {
        return evicted_checkpoints_;
    }
    [[nodiscard]] std::uint64_t evicted_tokens() const noexcept { return evicted_tokens_; }
    [[nodiscard]] std::uint64_t evicted_recomputed_tokens() const noexcept {
        return evicted_recomputed_tokens_;
    }

    void record_evicted_recompute(const Session& session, const Base& base,
                                  std::uint32_t prompt_tokens,
                                  std::uint32_t reused_tokens) noexcept {
        if (evicted_frontiers_.empty() || reused_tokens >= prompt_tokens) return;
        std::uint32_t best_evicted = 0;
        for (const auto prefix : session.matching_prefixes(base)) {
            if (const auto it = evicted_frontiers_.find(prefix); it != evicted_frontiers_.end()) {
                if (it->second > best_evicted) best_evicted = it->second;
            }
        }
        const std::uint32_t capped = std::min(prompt_tokens, best_evicted);
        if (capped > reused_tokens) {
            evicted_recomputed_tokens_ += static_cast<std::uint64_t>(capped - reused_tokens);
        }
    }

    [[nodiscard]] const PrefixCacheStatistics& statistics() const noexcept { return statistics_; }

    void record_adoption(CheckpointRole role, std::uint64_t tokens) noexcept {
        auto& value = counters(role);
        ++value.adopted;
        value.reused_tokens += tokens;
    }

    [[nodiscard]] std::vector<Handle> matches(const Session& session, const Base& base) const {
        std::vector<Handle> result;
        for (const auto prefix : session.matching_prefixes(base)) {
            const auto found = prefixes_.find(prefix);
            if (found == prefixes_.end()) continue;
            for (auto entry = found->second.rbegin(); entry != found->second.rend(); ++entry)
                result.push_back(entry->handle);
        }
        return result;
    }

    void clear() noexcept {
        for (auto* value : {&statistics_.input_replay, &statistics_.long_anchor,
                            &statistics_.shared_prefix, &statistics_.continuation}) {
            value->released += value->retained;
            value->retained = 0;
        }
        entries_.clear();
        prefixes_.clear();
    }
private:
    struct Entry {
        Handle handle;
        CheckpointRole role;
        std::uint32_t frontier = 0;
    };

    struct Location {
        PrefixId prefix;
        typename std::list<Entry>::iterator entry;
    };

    struct HandleHash {
        std::size_t operator()(Handle h) const noexcept { return h.index; }
    };

    struct PrefixHash {
        std::size_t operator()(PrefixId h) const noexcept {
            return h.index ^ (h.generation * 0x9e3779b97f4a7c15ULL);
        }
    };

    PrefixCacheCounters& counters(CheckpointRole role) noexcept {
        switch (role) {
        case CheckpointRole::InputReplay:
            return statistics_.input_replay;
        case CheckpointRole::LongAnchor:
            return statistics_.long_anchor;
        case CheckpointRole::SharedPrefix:
            return statistics_.shared_prefix;
        case CheckpointRole::Continuation:
            return statistics_.continuation;
        }
        std::terminate();
    }

    std::unordered_map<Handle, Location, HandleHash> entries_;
    std::unordered_map<PrefixId, std::list<Entry>, PrefixHash> prefixes_;
    std::unordered_map<PrefixId, std::uint32_t, PrefixHash> evicted_frontiers_;
    std::uint64_t evicted_checkpoints_       = 0;
    std::uint64_t evicted_tokens_            = 0;
    std::uint64_t evicted_recomputed_tokens_ = 0;
    PrefixCacheStatistics statistics_;
};
} // namespace ninfer::runtime
