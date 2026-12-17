#include "models/qwen4/state/kv_cache.h"
#include "ninfer/observability/kvmem_telemetry.h"

#include <cstdlib>

#include <stdexcept>

namespace ninfer::models::qwen4 {
bool qsa_indexer_fp8_enabled() noexcept {
    const char* env = std::getenv("NINFER_QSA_INDEXER_FP8");
    return env && env[0] == '1';
}

std::uint32_t qsa_kvmem_page_tokens() noexcept {
    const char* env = std::getenv("NINFER_QSA_KVMEM_PAGE_TOKENS");
    if (env && *env) {
        const unsigned long v = std::strtoul(env, nullptr, 10);
        if (v == 16ul || v == 64ul) return static_cast<std::uint32_t>(v);
    }
    return 16u;
}

QsaCacheLayout plan_qsa_cache(LayoutBuilder& builder, const QsaConfig& config, std::uint32_t layers,
                              std::uint32_t max_context, std::int32_t table_rows,
                              KvCacheStorage storage, bool split, std::uint32_t kv_page_tokens) {
    const bool indexer_fp8  = qsa_indexer_fp8_enabled();
    const DType index_dtype = indexer_fp8 ? DType::FP8_E4M3FN : DType::BF16;
    const auto head_dim = dimension(config.head_dim), kv_heads = dimension(config.kv_heads);
    const auto schema        = paged_kv_storage_layout(storage, head_dim);
    const auto page_capacity = (max_context + 63) / 64;
    if (!split) {
        KVPageGeometry geometry;
        for (std::uint32_t i = 0; i < layers; ++i) {
            geometry.planes.push_back(
                {schema.key.data_dtype, schema.key.data_leading_extent, kv_heads, 256, 1});
            geometry.planes.push_back(
                {schema.value.data_dtype, schema.value.data_leading_extent, kv_heads, 256, 1});
            if (schema.key.has_scale())
                geometry.planes.push_back(
                    {schema.key.scale_dtype, schema.key.scale_leading_extent, kv_heads, 256, 1});
            if (schema.value.has_scale())
                geometry.planes.push_back(
                    {schema.value.scale_dtype, schema.value.scale_leading_extent, kv_heads, 256, 1});
            geometry.planes.push_back({index_dtype, dimension(config.index_dim),
                                       dimension(config.index_kv_heads), 256, config.compression});
        }
        const auto pages  = plan_kv_page_layout(geometry);
        const auto tables = plan_kv_execution_tables(builder, {page_capacity, table_rows});
        return {.pages            = pages,
                .record_bytes     = pages.page_bytes,
                .record_alignment = pages.alignment,
                .layer_tables     = {tables},
                .tables           = tables,
                .indexer_pages    = {},
                .indexer_tables   = {},
                .storage          = schema,
                .layers           = layers,
                .head_dim         = head_dim,
                .kv_heads         = kv_heads,
                .split            = false};
    }

    // Split physical layout:
    // 1) Per-layer K/V geometry (16-tok ~12.75 KiB/layer or 64-tok ~51 KiB/layer in k8v4),
    //    replicated across `layers` independent GPU execution tables (`layer_tables[0..layers-1]`).
    if (kv_page_tokens != 16u && kv_page_tokens != kPagedKVPageSize) {
        throw std::invalid_argument("QSA split KV page_tokens must be 16 or 64");
    }
    const std::uint32_t subpages_per_record = kPagedKVPageSize / kv_page_tokens;
    const auto kv_page_capacity = page_capacity * subpages_per_record;
    KVPageGeometry kv_layer_geometry;
    kv_layer_geometry.page_tokens = kv_page_tokens;
    kv_layer_geometry.planes.push_back(
        {schema.key.data_dtype, schema.key.data_leading_extent, kv_heads, 256, 1});
    kv_layer_geometry.planes.push_back(
        {schema.value.data_dtype, schema.value.data_leading_extent, kv_heads, 256, 1});
    if (schema.key.has_scale())
        kv_layer_geometry.planes.push_back(
            {schema.key.scale_dtype, schema.key.scale_leading_extent, kv_heads, 256, 1});
    if (schema.value.has_scale())
        kv_layer_geometry.planes.push_back(
            {schema.value.scale_dtype, schema.value.scale_leading_extent, kv_heads, 256, 1});
    const auto kv_layer_pages = plan_kv_page_layout(kv_layer_geometry);
    std::vector<KVExecutionTableLayout> layer_tables;
    layer_tables.reserve(layers);
    for (std::uint32_t i = 0; i < layers; ++i)
        layer_tables.push_back(plan_kv_execution_tables(builder, {kv_page_capacity, table_rows}));

    // 2) Dedicated 10-layer QSA Indexer Key geometry (40 KiB BF16 or 20 KiB FP8 per page).
    KVPageGeometry indexer_geometry;
    for (std::uint32_t i = 0; i < layers; ++i)
        indexer_geometry.planes.push_back({index_dtype, dimension(config.index_dim),
                                           dimension(config.index_kv_heads), 256,
                                           config.compression});
    const auto indexer_pages  = plan_kv_page_layout(indexer_geometry);
    auto& attr = ninfer::optimization_attribution_telemetry();
    attr.indexer_fp8_enabled.store(indexer_fp8 ? 1 : 0, std::memory_order_relaxed);
    attr.indexer_page_bytes.store(indexer_pages.page_bytes, std::memory_order_relaxed);
    const auto indexer_tables = plan_kv_execution_tables(builder, {page_capacity, table_rows});

    return {.pages            = kv_layer_pages,
            .record_bytes     = kv_layer_pages.page_bytes * layers * subpages_per_record,
            .record_alignment = kv_layer_pages.alignment,
            .layer_tables     = layer_tables,
            .tables           = layer_tables.front(),
            .indexer_pages    = indexer_pages,
            .indexer_tables   = indexer_tables,
            .storage          = schema,
            .layers           = layers,
            .head_dim         = head_dim,
            .kv_heads         = kv_heads,
            .split            = true};
}

QsaCache::QsaCache(MemorySpan context, MemorySpan fixed, const QsaCacheLayout& layout)
    : QsaCache(context, context, fixed, layout) {}

QsaCache::QsaCache(MemorySpan kv_context, MemorySpan indexer_context, MemorySpan fixed,
                   const QsaCacheLayout& layout)
    : layout_(layout), kv_context_(kv_context), indexer_context_(indexer_context),
      tables_(layout.split ? context::ExecutionTableStorage(fixed, layout.layer_tables, kv_context,
                                                            layout.record_bytes,
                                                            layout.pages.page_bytes)
                           : context::ExecutionTableStorage(fixed, layout.tables, kv_context,
                                                            layout.pages.page_bytes)) {
    if (layout_.split) {
        indexer_tables_.emplace(fixed, layout_.indexer_tables, indexer_context_,
                                layout_.indexer_pages.page_bytes);
    }
}

context::ExecutionTableStorage& QsaCache::indexer_tables() {
    if (!indexer_tables_) throw std::logic_error("QSA cache does not use a split Indexer table");
    return *indexer_tables_;
}

const context::ExecutionTableStorage& QsaCache::indexer_tables() const {
    if (!indexer_tables_) throw std::logic_error("QSA cache does not use a split Indexer table");
    return *indexer_tables_;
}

ops::QsaCacheView QsaCache::layer(std::uint32_t layer) const {
    if (layer >= layout_.layers) throw std::out_of_range("QSA cache layer");
    const auto& s = layout_.storage;
    if (!layout_.split) {
        const auto base = layer * (s.planes_per_layer() + 1);
        const PagedRecordView records{kv_context_, tables_.matrix(),
                                      layout_.pages.geometry.page_tokens};
        const auto plane = [&](std::uint32_t index) {
            return PagedPlaneView{records, layout_.pages.planes.at(index)};
        };
        return {{plane(base), plane(base + 1), s.key.has_scale() ? plane(base + 2) : PagedPlaneView{},
                 s.value.has_scale() ? plane(base + 2 + s.key.has_scale()) : PagedPlaneView{},
                 layout_.head_dim, layout_.kv_heads, s.storage},
                {plane(base + s.planes_per_layer())}};
    }
    const PagedRecordView kv_records{kv_context_, tables_.matrix(layer),
                                     layout_.pages.geometry.page_tokens};
    const auto kv_plane = [&](std::uint32_t index) {
        return PagedPlaneView{kv_records, layout_.pages.planes.at(index)};
    };
    const PagedRecordView idx_records{indexer_context_, indexer_tables_->matrix(),
                                      layout_.indexer_pages.geometry.page_tokens};
    const PagedPlaneView idx_plane{idx_records, layout_.indexer_pages.planes.at(layer)};
    return {{kv_plane(0), kv_plane(1), s.key.has_scale() ? kv_plane(2) : PagedPlaneView{},
             s.value.has_scale() ? kv_plane(2 + s.key.has_scale()) : PagedPlaneView{},
             layout_.head_dim, layout_.kv_heads, s.storage},
            {idx_plane}};
}
} // namespace ninfer::models::qwen4
