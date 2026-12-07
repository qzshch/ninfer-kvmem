#include "models/common/context/storage.h"

#include "core/platform.h"
#include "core/buffer.h"
#include "core/transfer.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace ninfer::models::context {
namespace {

void require_execution(Device device, CudaExecutionView execution) {
    if (device != execution.device()) {
        throw std::invalid_argument("Context storage requires its CUDA execution device");
    }
}

void validate_staging(ConstMemorySpan staging, std::size_t bytes) {
    if (bytes == 0) return;
    validate_memory(staging);
    if (staging.device != Device::cpu() || !staging.host_pinned || staging.bytes < bytes ||
        reinterpret_cast<std::uintptr_t>(staging.data) % alignof(std::int64_t)) {
        throw std::invalid_argument("Context mapping staging requires a sufficient pinned range");
    }
}

bool host_only(const ContextAction& action) noexcept {
    if (const auto* clear = std::get_if<RecordClear>(&action)) {
        return clear->destination.memory == ContextMemory::Host;
    }
    if (const auto* copy = std::get_if<RecordCopy>(&action)) {
        return copy->source.memory == ContextMemory::Host &&
               copy->destination.memory == ContextMemory::Host;
    }
    return false;
}

void validate_copy(ContextRange source, ContextRange destination) {
    if (source.bytes != destination.bytes) {
        throw std::invalid_argument("Context copy ranges must have equal byte lengths");
    }
    if (source.memory == destination.memory && source.offset != destination.offset) {
        const auto distance = source.offset < destination.offset
                                  ? destination.offset - source.offset
                                  : source.offset - destination.offset;
        if (static_cast<std::uint64_t>(distance) < source.bytes) {
            throw std::invalid_argument("Context copy records must not overlap");
        }
    }
}

} // namespace

std::size_t host_context_capacity(std::optional<std::size_t> requested, std::size_t image_bytes) {
    if constexpr (NINFER_SHARED_PHYSICAL_MEMORY != 0) {
        if (requested.value_or(0) != 0) {
            throw std::invalid_argument(
                "Host Context storage is not supported on this target; use 0B or default");
        }
        return 0;
    }
    if (requested) return *requested;
    constexpr std::size_t base = 8ULL << 30;
    if (image_bytes > (std::numeric_limits<std::size_t>::max() - base) / 8) {
        throw std::overflow_error("Host Context default capacity overflow");
    }
    return base + 8 * image_bytes;
}

ExecutionTableStorage::ExecutionTableStorage(MemorySpan backing,
                                             const KVExecutionTableLayout& layout,
                                             MemorySpan context_arena, std::size_t record_bytes)
    : ExecutionTableStorage(backing, std::span<const KVExecutionTableLayout>(&layout, 1),
                            context_arena, record_bytes, 0) {}

ExecutionTableStorage::ExecutionTableStorage(
    MemorySpan backing, std::span<const KVExecutionTableLayout> layer_layouts,
    MemorySpan context_arena, std::size_t record_bytes, std::size_t layer_stride)
    : context_arena_(context_arena), record_bytes_(record_bytes), layer_stride_(layer_stride) {
    validate_memory(context_arena_);
    if (layer_layouts.empty()) {
        throw std::invalid_argument("Execution table requires at least one layer");
    }
    spec_ = layer_layouts.front().spec;
    if (backing.device.type() != DeviceType::CUDA || backing.device != context_arena_.device) {
        throw std::invalid_argument("Execution tables require their Context arena's CUDA device");
    }
    if (record_bytes_ == 0 || record_bytes_ > context_arena_.bytes ||
        spec_.logical_page_capacity == 0 || spec_.logical_page_capacity > INT32_MAX ||
        spec_.table_rows <= 0) {
        throw std::invalid_argument("Execution table layout has inconsistent geometry");
    }
    if (layer_layouts.size() > 1 &&
        (layer_stride_ == 0 || layer_stride_ > record_bytes_ / layer_layouts.size())) {
        throw std::invalid_argument("Execution table layer stride exceeds record size");
    }
    layer_tables_.reserve(layer_layouts.size());
    for (const auto& layout : layer_layouts) {
        if (layout.spec.logical_page_capacity != spec_.logical_page_capacity ||
            layout.spec.table_rows != spec_.table_rows) {
            throw std::invalid_argument("Execution table layer specs differ");
        }
        const auto tensor = layout.page_offsets.bind(backing);
        if (tensor.dtype != DType::I64 ||
            tensor.ne[0] != static_cast<std::int32_t>(spec_.logical_page_capacity) ||
            tensor.ne[1] != spec_.table_rows || tensor.ne[2] != 1 || tensor.ne[3] != 1 ||
            !tensor.is_contiguous()) {
            throw std::invalid_argument("Execution table layout has inconsistent geometry");
        }
        layer_tables_.push_back(tensor);
    }
}

Tensor ExecutionTableStorage::row(std::int32_t index, std::uint32_t layer) const {
    if (index < 0 || index >= row_count()) {
        throw std::out_of_range("Execution table row is out of range");
    }
    return layer_tables_.at(layer)
        .slice(1, index, 1)
        .view({static_cast<std::int32_t>(logical_page_capacity())});
}

void ExecutionTableStorage::validate(std::int32_t row_index, std::uint32_t logical_begin,
                                     std::span<const std::int64_t> offsets) const {
    if (row_index < 0 || row_index >= row_count() || logical_begin > logical_page_capacity() ||
        offsets.size() > logical_page_capacity() - logical_begin) {
        throw std::out_of_range("Context mapping exceeds its execution table row");
    }
    for (const auto offset : offsets) {
        if (offset == -1) continue;
        if (offset < 0 ||
            static_cast<std::uint64_t>(offset) > context_arena_.bytes - record_bytes_) {
            throw std::out_of_range("Context mapping names an out-of-range record");
        }
    }
}

void ExecutionTableStorage::publish(std::int32_t row_index, std::uint32_t logical_begin,
                                    std::span<const std::int64_t> offsets,
                                    MemorySpan pinned_staging, CudaExecutionView execution) const {
    require_execution(layer_tables_.front().device, execution);
    validate(row_index, logical_begin, offsets);
    const auto layers     = layer_tables_.size();
    const auto slice_bytes = offsets.size_bytes();
    validate_staging(pinned_staging, layers * slice_bytes);
    if (offsets.empty()) return;
    if (layers == 1) {
        std::memmove(pinned_staging.data, offsets.data(), slice_bytes);
        const auto target = row(row_index, 0);
        MemorySpan destination{static_cast<std::int64_t*>(target.data) + logical_begin,
                               slice_bytes, target.device};
        copy_bytes_async(destination, pinned_staging.subspan(0, slice_bytes), execution);
        return;
    }
    auto* base_stage = static_cast<std::int64_t*>(pinned_staging.data);
    for (std::size_t layer = 0; layer < layers; ++layer) {
        auto* stage_row = base_stage + layer * offsets.size();
        const auto delta = static_cast<std::int64_t>(layer * layer_stride_);
        for (std::size_t i = 0; i < offsets.size(); ++i) {
            stage_row[i] = offsets[i] < 0 ? -1 : offsets[i] + delta;
        }
        const auto target = row(row_index, static_cast<std::uint32_t>(layer));
        MemorySpan destination{static_cast<std::int64_t*>(target.data) + logical_begin,
                               slice_bytes, target.device};
        copy_bytes_async(destination,
                         pinned_staging.subspan(layer * slice_bytes, slice_bytes), execution);
    }
}

ContextStorage::ContextStorage(MemorySpan device_arena, MemorySpan host_arena,
                               std::span<const ContextTableStorage> tables,
                               std::uint32_t logical_rank, ContextKvMemHooks* kvmem,
                               NvmeColdTier* nvme)
    : logical_rank_(logical_rank), device_arena_(device_arena), host_arena_(host_arena),
      tables_(tables.begin(), tables.end()), kvmem_(kvmem), nvme_(nvme) {
    validate_memory(device_arena_);
    validate_memory(host_arena_);
    if (device_arena_.device.type() != DeviceType::CUDA || device_arena_.bytes > INT64_MAX) {
        throw std::invalid_argument("Context Device arena requires I64-addressable CUDA storage");
    }
    if (host_arena_.bytes && (host_arena_.device != Device::cpu() || host_arena_.bytes > INT64_MAX)) {
        throw std::invalid_argument("Context Host arena requires I64-addressable CPU storage");
    }
    std::sort(tables_.begin(), tables_.end(),
              [](const auto& left, const auto& right) { return left.pool_id < right.pool_id; });
    for (std::size_t i = 0; i < tables_.size(); ++i) {
        const auto& table = tables_[i];
        const bool is_kvmem_table = kvmem_ && table.pool_id == kvmem_->pool_id();
        if (!table.tables || table.tables->matrix().device != device_arena_.device ||
            (!is_kvmem_table && (table.tables->context_arena_.data != device_arena_.data ||
                                 table.tables->context_arena_.bytes != device_arena_.bytes)) ||
            (is_kvmem_table && table.tables->context_arena_.device != device_arena_.device) ||
            (i != 0 && tables_[i - 1].pool_id == table.pool_id)) {
            throw std::invalid_argument("Context execution tables are inconsistent");
        }
        const auto elements = static_cast<std::size_t>(table.tables->logical_page_capacity()) *
                              static_cast<std::size_t>(table.tables->row_count()) *
                              static_cast<std::size_t>(table.tables->layer_count());
        if (elements > SIZE_MAX / sizeof(std::int64_t) - mapping_capacity_) {
            throw std::overflow_error("Context mapping capacity overflow");
        }
        mapping_capacity_ += elements;
    }
}

bool ContextStorage::is_kvmem_copy(const RecordCopy& copy) const noexcept {
    return kvmem_ != nullptr && copy.resource.pool.has_value() &&
           copy.resource.pool->index == kvmem_->pool_id();
}

MemorySpan ContextStorage::range(ContextRange record) const {
    if (record.offset < 0) throw std::out_of_range("Context record offset is negative");
    const MemorySpan* backing = nullptr;
    switch (record.memory) {
    case ContextMemory::Device:
        backing = &device_arena_;
        break;
    case ContextMemory::Host:
        backing = &host_arena_;
        break;
    default:
        throw std::invalid_argument("Unknown Context memory domain");
    }
    return backing->subspan(static_cast<std::size_t>(record.offset), record.bytes);
}

const ExecutionTableStorage& ContextStorage::tables(std::uint32_t pool_id) const {
    const auto found =
        std::lower_bound(tables_.begin(), tables_.end(), pool_id,
                         [](const auto& table, auto id) { return table.pool_id < id; });
    if (found == tables_.end() || found->pool_id != pool_id) {
        throw std::out_of_range("Context execution table is not present on this rank");
    }
    return *found->tables;
}

std::size_t ContextStorage::mapping_capacity_elements() const noexcept { return mapping_capacity_; }

std::size_t ContextStorage::copy_segment_capacity() const noexcept {
    std::size_t result = 4 * (tables_.size() + 1);
    for (const auto& table : tables_) result += 4 * table.tables->row_count();
    return result;
}

std::size_t ContextStorage::mapping_elements(const ContextActions& actions) {
    std::size_t result = 0;
    for (const auto& action : actions.operations) {
        if (const auto* update = std::get_if<MappingUpdate>(&action)) {
            if (update->offsets.size() > SIZE_MAX / sizeof(std::int64_t) - result) {
                throw std::overflow_error("Context mapping staging size overflow");
            }
            result += update->offsets.size();
        }
    }
    return result;
}

std::size_t ContextStorage::staging_elements(const ContextActions& actions) const {
    std::size_t result = 0;
    for (const auto& action : actions.operations) {
        if (const auto* update = std::get_if<MappingUpdate>(&action)) {
            const auto layers = static_cast<std::size_t>(tables(update->pool_id).layer_count());
            if (update->offsets.size() > (SIZE_MAX / sizeof(std::int64_t) - result) / layers) {
                throw std::overflow_error("Context mapping staging size overflow");
            }
            result += update->offsets.size() * layers;
        }
    }
    return result;
}

bool ContextStorage::uses_cuda(const ContextActions& actions) noexcept {
    return std::any_of(actions.operations.begin(), actions.operations.end(),
                       [](const auto& action) { return !host_only(action); });
}

runtime::ContextTransferObservation ContextStorage::describe(const ContextAction& action) const {
    if (const auto* peer = std::get_if<PeerCopy>(&action)) {
        std::size_t bytes = 0;
        for (const auto& value : peer->ranges) {
            if (value.bytes > SIZE_MAX - bytes)
                throw std::overflow_error("Context peer payload size overflow");
            bytes += value.bytes;
        }
        return {.resource    = peer->resource,
                .direction   = runtime::ContextTransferDirection::PeerDeviceToDevice,
                .image_count = peer->image_count,
                .page_groups = peer->page_groups,
                .work        = {bytes, bytes ? 1U : 0U},
                .rank        = logical_rank_,
                .peer        = runtime::ContextPeerTransfer{peer->send ? logical_rank_ : peer->peer,
                                                     peer->send ? peer->peer : logical_rank_}};
    }
    const auto* copy = std::get_if<RecordCopy>(&action);
    if (!copy || copy->source == copy->destination || copy->source.bytes == 0) return {};
    using Direction = runtime::ContextTransferDirection;
    const auto direction =
        copy->source.memory == ContextMemory::Device
            ? (copy->destination.memory == ContextMemory::Device ? Direction::DeviceToDevice
                                                                 : Direction::DeviceToHost)
            : (copy->destination.memory == ContextMemory::Device ? Direction::HostToDevice
                                                                 : Direction::HostToHost);
    return {.resource    = copy->resource,
            .direction   = direction,
            .image_count = copy->image_count,
            .page_groups = copy->page_groups,
            .work        = {copy->source.bytes, 1},
            .rank        = logical_rank_};
}

void ContextStorage::validate(const ContextActions& actions, ConstMemorySpan staging) const {
    validate_staging(staging, staging_elements(actions) * sizeof(std::int64_t));
    bool host_actions = false;
    bool cuda_actions = false;
    for (const auto& action : actions.operations) {
        host_actions |= host_only(action);
        cuda_actions |= !host_only(action);
        std::visit(
            [&](const auto& value) {
                using T = std::decay_t<decltype(value)>;
                const auto check_host_or_dev = [&](ContextRange r) {
                    if (nvme_ && r.memory == ContextMemory::Host) {
                        if (r.offset < 0 ||
                            static_cast<std::uint64_t>(r.offset) > nvme_->capacity_bytes() ||
                            r.bytes > nvme_->capacity_bytes() - static_cast<std::uint64_t>(r.offset))
                            throw std::out_of_range("NVMe Context record range exceeds capacity");
                    } else {
                        (void)range(r);
                    }
                };
                if constexpr (std::is_same_v<T, RecordClear>) {
                    check_host_or_dev(value.destination);
                } else if constexpr (std::is_same_v<T, RecordCopy>) {
                    if (is_kvmem_copy(value)) {
                        const auto check_kv = [&](ContextRange r) {
                            if (r.memory == ContextMemory::Device) {
                                if (r.offset < 0)
                                    throw std::out_of_range("KVMem offset is negative");
                                (void)kvmem_->host_backing().subspan(
                                    static_cast<std::size_t>(r.offset), r.bytes);
                            } else {
                                check_host_or_dev(r);
                            }
                        };
                        check_kv(value.source);
                        check_kv(value.destination);
                    } else {
                        check_host_or_dev(value.source);
                        check_host_or_dev(value.destination);
                    }
                    validate_copy(value.source, value.destination);
                } else if constexpr (std::is_same_v<T, MappingUpdate>) {
                    if (kvmem_ && value.pool_id == kvmem_->pool_id()) {
                        const auto& tbl = tables(value.pool_id);
                        if (value.row < 0 || value.row >= tbl.row_count() ||
                            value.logical_begin > tbl.logical_page_capacity() ||
                            value.offsets.size() > tbl.logical_page_capacity() - value.logical_begin)
                            throw std::out_of_range("KVMem mapping exceeds execution table row");
                    } else {
                        tables(value.pool_id).validate(value.row, value.logical_begin, value.offsets);
                    }
                } else if constexpr (std::is_same_v<T, PeerCopy>) {
                    if (value.peer == logical_rank_ || value.ranges.empty() ||
                        value.ranges.size() > kContextActionBatchOffsets)
                        throw std::invalid_argument(
                            "Context peer action has invalid endpoints or ranges");
                    for (const auto& local : value.ranges) {
                        if (local.memory != ContextMemory::Device || local.bytes == 0)
                            throw std::invalid_argument(
                                "Context peer ranges require nonempty Device storage");
                        (void)range(local);
                    }
                    (void)describe(action);
                }
            },
            action);
    }
    if (host_actions && cuda_actions) {
        throw std::invalid_argument("Host Context maintenance requires a separate retired batch");
    }
}

std::size_t ContextStorage::execute(const ContextAction& action, MemorySpan staging,
                                    CudaExecutionView execution) const {
    require_execution(device(), execution);
    return std::visit(
        [&](const auto& value) -> std::size_t {
            using T = std::decay_t<decltype(value)>;
            if constexpr (std::is_same_v<T, RecordClear>) {
                if (value.destination.bytes == 0) return 0;
                if (nvme_ && value.destination.memory == ContextMemory::Host) {
                    nvme_->clear_sync(static_cast<std::uint64_t>(value.destination.offset),
                                      value.destination.bytes);
                    return 0;
                }
                const auto destination = range(value.destination);
                if (value.destination.memory == ContextMemory::Host) {
                    std::memset(destination.data, 0, destination.bytes);
                } else {
                    CudaDeviceScope scope(execution.device());
                    CUDA_CHECK(cudaMemsetAsync(destination.data, 0, destination.bytes,
                                               execution.stream()));
                }
            } else if constexpr (std::is_same_v<T, RecordCopy>) {
                if (value.source == value.destination || value.source.bytes == 0) return 0;
                if (is_kvmem_copy(value)) {
                    if (value.source.memory == ContextMemory::Device &&
                        value.destination.memory == ContextMemory::Device) {
                        kvmem_->on_host_copy(value.destination.offset, value.source.offset,
                                             value.source.bytes, execution);
                    } else if (value.source.memory == ContextMemory::Device &&
                               value.destination.memory == ContextMemory::Host) {
                        kvmem_->flush_host_range(value.source.offset, value.source.bytes,
                                                 execution);
                        const auto src = kvmem_->host_backing().subspan(
                            static_cast<std::size_t>(value.source.offset), value.source.bytes);
                        if (nvme_) {
                            nvme_->write_sync(static_cast<std::uint64_t>(value.destination.offset),
                                              src.data, src.bytes);
                        } else {
                            copy_bytes(range(value.destination), src);
                        }
                    } else if (value.source.memory == ContextMemory::Host &&
                               value.destination.memory == ContextMemory::Device) {
                        kvmem_->invalidate_host_range(value.destination.offset,
                                                      value.destination.bytes, execution);
                        auto dst = kvmem_->host_backing().subspan(
                            static_cast<std::size_t>(value.destination.offset),
                            value.destination.bytes);
                        if (nvme_) {
                            nvme_->read_sync(dst.data,
                                             static_cast<std::uint64_t>(value.source.offset),
                                             dst.bytes);
                        } else {
                            copy_bytes(dst, range(value.source));
                        }
                    } else if (nvme_) {
                        nvme_->copy_sync(static_cast<std::uint64_t>(value.destination.offset),
                                         static_cast<std::uint64_t>(value.source.offset),
                                         value.source.bytes);
                    } else {
                        copy_bytes(range(value.destination), range(value.source));
                    }
                    return 0;
                }
                if (nvme_ && (value.source.memory == ContextMemory::Host ||
                              value.destination.memory == ContextMemory::Host)) {
                    if (value.source.memory == ContextMemory::Host &&
                        value.destination.memory == ContextMemory::Host) {
                        nvme_->copy_sync(static_cast<std::uint64_t>(value.destination.offset),
                                         static_cast<std::uint64_t>(value.source.offset),
                                         value.source.bytes);
                    } else if (value.source.memory == ContextMemory::Host) {
                        PinnedHostBuffer tmp(value.source.bytes);
                        nvme_->read_sync(tmp.data(),
                                         static_cast<std::uint64_t>(value.source.offset),
                                         value.source.bytes);
                        copy_bytes(range(value.destination), tmp.span(), execution);
                    } else {
                        PinnedHostBuffer tmp(value.source.bytes);
                        copy_bytes(tmp.span(), range(value.source), execution);
                        nvme_->write_sync(static_cast<std::uint64_t>(value.destination.offset),
                                          tmp.data(), value.source.bytes);
                    }
                    return 0;
                }
                const auto source      = range(value.source);
                const auto destination = range(value.destination);
                if (host_only(action)) {
                    copy_bytes(destination, source);
                } else if ((source.device == Device::cpu() && !source.host_pinned) ||
                           (destination.device == Device::cpu() && !destination.host_pinned)) {
                    copy_bytes(destination, source, execution);
                } else {
                    copy_bytes_async(destination, source, execution);
                }
            } else if constexpr (std::is_same_v<T, MappingUpdate>) {
                if (kvmem_ && value.pool_id == kvmem_->pool_id()) {
                    kvmem_->on_mapping_update(value.row, value.logical_begin, value.offsets,
                                              execution);
                    return 0;
                }
                const auto& table = tables(value.pool_id);
                table.publish(value.row, value.logical_begin, value.offsets, staging, execution);
                return value.offsets.size() * table.layer_count() * sizeof(std::int64_t);
            } else if constexpr (std::is_same_v<T, PeerCopy>) {
                throw std::logic_error("Context peer action requires a prepared migration slot");
            }
            return 0;
        },
        action);
}

void ContextStorage::execute(const ContextActions& actions, MemorySpan staging,
                             CudaExecutionView execution) const {
    validate(actions, staging);
    for (const auto& action : actions.operations) {
        const auto consumed = execute(action, staging, execution);
        if (consumed) staging = staging.subspan(consumed);
    }
}

} // namespace ninfer::models::context
