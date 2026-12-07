#pragma once

#include "core/device.h"
#include "core/paged_kv_cache.h"
#include "models/common/context/contract.h"
#include "models/common/context/nvme_tier.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::models::context {

[[nodiscard]] std::size_t host_context_capacity(std::optional<std::size_t> requested,
                                                std::size_t image_bytes);

// Borrows fixed execution-table storage. Row ownership and logical histories remain in
// the directory; table entries are byte offsets into the rank's Context arena.
class ExecutionTableStorage {
public:
    ExecutionTableStorage(MemorySpan backing, const KVExecutionTableLayout& layout,
                          MemorySpan context_arena, std::size_t record_bytes);
    ExecutionTableStorage(MemorySpan backing,
                          std::span<const KVExecutionTableLayout> layer_layouts,
                          MemorySpan context_arena, std::size_t record_bytes,
                          std::size_t layer_stride);

    [[nodiscard]] std::uint32_t logical_page_capacity() const noexcept {
        return spec_.logical_page_capacity;
    }

    [[nodiscard]] std::int32_t row_count() const noexcept { return spec_.table_rows; }

    [[nodiscard]] std::uint32_t layer_count() const noexcept {
        return static_cast<std::uint32_t>(layer_tables_.size());
    }

    [[nodiscard]] std::size_t layer_stride() const noexcept { return layer_stride_; }

    [[nodiscard]] Tensor row(std::int32_t index, std::uint32_t layer = 0) const;

    [[nodiscard]] const Tensor& matrix(std::uint32_t layer = 0) const {
        return layer_tables_.at(layer);
    }

    void validate(std::int32_t row, std::uint32_t logical_begin,
                  std::span<const std::int64_t> offsets) const;

    // Staging is pinned, caller-owned, and remains unchanged until upload completion.
    // A -1 entry is invalid; the caller must ensure that execution cannot access it.
    // Multi-layer tables require layer_count() * offsets.size() elements of staging.
    void publish(std::int32_t row, std::uint32_t logical_begin,
                 std::span<const std::int64_t> offsets, MemorySpan pinned_staging,
                 CudaExecutionView execution) const;

private:
    KVExecutionTableSpec spec_;
    std::vector<Tensor> layer_tables_;
    MemorySpan context_arena_;
    std::size_t record_bytes_ = 0;
    std::size_t layer_stride_ = 0;
    friend class ContextStorage;
};

struct ContextTableStorage {
    std::uint32_t pool_id         = 0;
    ExecutionTableStorage* tables = nullptr;
};

// Optional virtual host-backed KV memory hook (used by Qwen4 M2 QSA dynamic KVMem).
// Intercepts canonical mapping updates and host-backed copies for its pool_id while
// dynamically materializing hot single-layer pages into VRAM on demand.
class ContextKvMemHooks {
public:
    virtual ~ContextKvMemHooks() = default;
    [[nodiscard]] virtual std::uint32_t pool_id() const noexcept = 0;
    [[nodiscard]] virtual MemorySpan host_backing() const noexcept = 0;
    virtual void on_mapping_update(std::int32_t row, std::uint32_t logical_begin,
                                   std::span<const std::int64_t> offsets,
                                   CudaExecutionView execution) = 0;
    virtual void on_host_copy(std::int64_t dst_offset, std::int64_t src_offset,
                              std::size_t bytes, CudaExecutionView execution) = 0;
    virtual void flush_host_range(std::int64_t offset, std::size_t bytes,
                                  CudaExecutionView execution) = 0;
    virtual void invalidate_host_range(std::int64_t offset, std::size_t bytes,
                                       CudaExecutionView execution) = 0;
};

// Borrows rank-owned Device/Host arenas and fixed tables. Allocation, logical identity,
// address borrowing, maintenance exclusion and publication belong to the directory.
class ContextStorage {
public:
    ContextStorage(MemorySpan device_arena, MemorySpan host_arena,
                   std::span<const ContextTableStorage> tables, std::uint32_t logical_rank = 0,
                   ContextKvMemHooks* kvmem = nullptr, NvmeColdTier* nvme = nullptr);

    [[nodiscard]] Device device() const noexcept { return device_arena_.device; }

    [[nodiscard]] std::uint32_t logical_rank() const noexcept { return logical_rank_; }

    [[nodiscard]] MemorySpan range(ContextRange range) const;
    [[nodiscard]] bool is_kvmem_copy(const RecordCopy& copy) const noexcept;
    [[nodiscard]] ContextKvMemHooks* kvmem() const noexcept { return kvmem_; }
    [[nodiscard]] NvmeColdTier* nvme() const noexcept { return nvme_; }
    [[nodiscard]] bool host_nvme() const noexcept { return nvme_ != nullptr; }
    [[nodiscard]] const ExecutionTableStorage& tables(std::uint32_t pool_id) const;
    [[nodiscard]] bool host_pinned() const noexcept {
        return !nvme_ && (!host_arena_.bytes || host_arena_.host_pinned);
    }
    [[nodiscard]] std::size_t mapping_capacity_elements() const noexcept;
    [[nodiscard]] std::size_t copy_segment_capacity() const noexcept;
    [[nodiscard]] static std::size_t mapping_elements(const ContextActions& actions);
    [[nodiscard]] std::size_t staging_elements(const ContextActions& actions) const;
    [[nodiscard]] static bool uses_cuda(const ContextActions& actions) noexcept;
    [[nodiscard]] runtime::ContextTransferObservation describe(const ContextAction& action) const;

    void validate(const ContextActions& actions, ConstMemorySpan mapping_staging) const;
    void execute(const ContextActions& actions, MemorySpan mapping_staging,
                 CudaExecutionView execution) const;
    // Returns staging bytes consumed by this action. Call validate before submitting a batch.
    std::size_t execute(const ContextAction& action, MemorySpan mapping_staging,
                        CudaExecutionView execution) const;

private:
    std::uint32_t logical_rank_;
    MemorySpan device_arena_;
    MemorySpan host_arena_;
    std::vector<ContextTableStorage> tables_;
    std::size_t mapping_capacity_ = 0;
    ContextKvMemHooks* kvmem_     = nullptr;
    NvmeColdTier* nvme_           = nullptr;
};

} // namespace ninfer::models::context
