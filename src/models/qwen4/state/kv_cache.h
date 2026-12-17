#pragma once

#include "models/common/context/storage.h"
#include "ninfer/ops/qsa.h"
#include "models/qwen4/config.h"

#include <optional>
#include <vector>

namespace ninfer::models::qwen4 {

inline constexpr std::uint32_t kMainKvPool      = 0;
inline constexpr std::uint32_t kMainIndexerPool = 1;
inline constexpr std::uint32_t kMtpPool         = 2;
inline constexpr std::uint32_t kMaxQsaPools     = 3;

struct QsaCacheLayout {
    // When split == true:
    //   - `pages` describes a single-layer K/V page (~51.4 KiB in k8v4).
    //   - `record_bytes` == layers * pages.page_bytes (~514 KiB contiguous 10-layer K/V record).
    //   - `layer_tables` holds `layers` independent per-layer GPU page tables [logical_pages, rows].
    //   - `indexer_pages` describes the separate 10-layer Indexer Key record (40 KiB).
    //   - `indexer_tables` holds the independent Indexer GPU page table [logical_pages, rows].
    // When split == false (e.g., 1-layer MTP or unit tests):
    //   - Legacy combined single-record layout in `pages` + `tables`.
    KVPageLayout pages;
    std::size_t record_bytes     = 0;
    std::size_t record_alignment = 256;
    std::vector<KVExecutionTableLayout> layer_tables;
    KVExecutionTableLayout tables;
    KVPageLayout indexer_pages;
    KVExecutionTableLayout indexer_tables;
    PagedKVStorageLayout storage;
    std::uint32_t layers = 0;
    std::int32_t head_dim = 0, kv_heads = 0;
    bool split = false;
};

[[nodiscard]] bool qsa_indexer_fp8_enabled() noexcept;
[[nodiscard]] std::uint32_t qsa_kvmem_page_tokens() noexcept;

[[nodiscard]] QsaCacheLayout plan_qsa_cache(LayoutBuilder&, const QsaConfig&, std::uint32_t layers,
                                            std::uint32_t max_context, std::int32_t table_rows,
                                            KvCacheStorage, bool split = false,
                                            std::uint32_t kv_page_tokens = kPagedKVPageSize);

class QsaCache {
public:
    QsaCache(MemorySpan context, MemorySpan fixed, const QsaCacheLayout&);
    QsaCache(MemorySpan kv_context, MemorySpan indexer_context, MemorySpan fixed,
             const QsaCacheLayout&);
    [[nodiscard]] ops::QsaCacheView layer(std::uint32_t) const;

    [[nodiscard]] bool is_split() const noexcept { return layout_.split; }

    [[nodiscard]] context::ExecutionTableStorage& tables() { return tables_; }

    [[nodiscard]] const context::ExecutionTableStorage& tables() const { return tables_; }

    [[nodiscard]] context::ExecutionTableStorage& kv_tables() { return tables_; }

    [[nodiscard]] const context::ExecutionTableStorage& kv_tables() const { return tables_; }

    [[nodiscard]] context::ExecutionTableStorage& indexer_tables();
    [[nodiscard]] const context::ExecutionTableStorage& indexer_tables() const;

private:
    QsaCacheLayout layout_;
    MemorySpan kv_context_;
    MemorySpan indexer_context_;
    context::ExecutionTableStorage tables_;
    std::optional<context::ExecutionTableStorage> indexer_tables_;
};
} // namespace ninfer::models::qwen4
