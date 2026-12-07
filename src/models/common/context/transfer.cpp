#include "models/common/context/transfer.h"

#include "distributed/communication.h"
#include "ninfer/observability/kvmem_telemetry.h"

#include <algorithm>
#include <cstdlib>
#include <string_view>
#include <array>
#include <cmath>
#include <cstring>
#include <chrono>
#include <exception>
#include <string>
#include <limits>
#include <optional>
#include <stdexcept>

namespace ninfer::models::context {
namespace {
std::size_t mapping_bytes(const ContextStorage& storage, std::size_t requested) {
    const auto elements = requested ? requested : storage.mapping_capacity_elements();
    if (elements > SIZE_MAX / sizeof(std::int64_t))
        throw std::overflow_error("context mapping staging size overflow");
    return elements * sizeof(std::int64_t);
}

bool context_async_worker_from_env() noexcept {
    const char* v = std::getenv("NINFER_CONTEXT_ASYNC_WORKER");
    if (!v || !*v) return true;
    const std::string_view sv(v);
    return sv != "0" && sv != "false" && sv != "off";
}
} // namespace

distributed::GroupRequirements peer_communication_requirements(const distributed::Group& group,
                                                               std::size_t chunk_bytes) {
#if NINFER_ENABLE_DISTRIBUTED
    if (!chunk_bytes)
        throw std::invalid_argument("Context peer preparation has no transfer window");
    distributed::GroupRequirements result{group.id(), {}, {}};
    for (std::uint32_t rank = 0; rank < group.size(); ++rank)
        if (rank != group.rank()) result.peers.push_back({rank, chunk_bytes, chunk_bytes});
    return result;
#else
    throw std::logic_error("distributed execution was not built");
#endif
}

ContextMigration::ContextMigration(DeviceContext& device, ContextStorage& storage,
                                   std::size_t mapping_capacity_elements,
                                   std::size_t copy_segment_capacity)
    : ContextMigration(device, storage, device.transfer_view(), mapping_capacity_elements,
                       copy_segment_capacity) {}

ContextMigration::ContextMigration(DeviceContext& device, ContextStorage& storage,
                                   CudaExecutionView execution,
                                   std::size_t mapping_capacity_elements,
                                   std::size_t copy_segment_capacity, ContextPeerBinding peer)
    : device_(&device), storage_(&storage), execution_(execution), peer_group_(peer.group),
      peer_members_(peer.members.begin(), peer.members.end()), peer_staging_(peer.staging),
      peer_chunk_bytes_(peer.chunk_bytes),
      mapping_(mapping_bytes(storage, mapping_capacity_elements)), copies_(device.device(), 64),
      source_ready_(device), completed_(device) {
    if (execution.device() != device.device())
        throw std::invalid_argument("context action stream belongs to another device");
    if (peer_group_) {
#if NINFER_ENABLE_DISTRIBUTED
        validate_memory(peer_staging_);
        if (peer_group_->device() != device.device() ||
            peer_members_.size() != peer_group_->size() ||
            peer_members_[peer_group_->rank()] != storage.logical_rank() ||
            peer_staging_.device != device.device() || peer_chunk_bytes_ == 0 ||
            peer_staging_.bytes < peer_chunk_bytes_)
            throw std::invalid_argument("Context peer binding has inconsistent startup resources");
        for (std::size_t i = 0; i < peer_members_.size(); ++i)
            if (std::find(peer_members_.begin(), peer_members_.begin() + i, peer_members_[i]) !=
                peer_members_.begin() + i)
                throw std::invalid_argument("Context peer group contains a duplicate rank");
#else
        throw std::invalid_argument("Context peer transfer requires a distributed build");
#endif
    } else if (!peer_members_.empty() || peer_staging_.bytes || peer_chunk_bytes_) {
        throw std::invalid_argument("Context peer resources require their communication group");
    }
    if (!storage.host_pinned()) {
        bounce_ = PinnedHostBuffer(kBounceSlots * kBounceSlotBytes);
        bounce_done_.reserve(kBounceSlots);
        for (std::size_t i = 0; i < kBounceSlots; ++i) bounce_done_.emplace_back(device);
    }
    const auto capacity =
        copy_segment_capacity ? copy_segment_capacity : storage.copy_segment_capacity();
    timers_.reserve(capacity);
    segments_.reserve(capacity);
    observations_.reserve(capacity);
    for (std::size_t i = 0; i < capacity; ++i) timers_.emplace_back(device, execution.stream());
    async_worker_enabled_ = context_async_worker_from_env() && (execution_.stream() != device_->stream());
    if (async_worker_enabled_) {
        ninfer::optimization_attribution_telemetry().context_async_worker_enabled.store(
            1, std::memory_order_relaxed);
        worker_thread_ = std::thread([this] { worker_loop(); });
    }
}

ContextMigration::~ContextMigration() {
    if (!ready()) std::terminate();
    if (worker_thread_.joinable()) {
        {
            std::lock_guard<std::mutex> lock(worker_mutex_);
            worker_stop_ = true;
        }
        worker_cv_.notify_one();
        worker_thread_.join();
    }
}

void ContextMigration::worker_loop() {
    for (;;) {
        {
            std::unique_lock<std::mutex> lock(worker_mutex_);
            worker_cv_.wait(lock, [this] { return worker_stop_ || worker_has_job_; });
            if (worker_stop_ && !worker_has_job_) return;
        }
        const auto started = std::chrono::steady_clock::now();
        try {
            CudaDeviceScope scope(device_->device());
            enqueue(worker_actions_, execution_, /*skip_kvmem_hooks=*/true,
                    /*source_already_fenced=*/true);
        } catch (...) {
            worker_error_ = std::current_exception();
            fenced_       = true;
        }
        const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                 std::chrono::steady_clock::now() - started)
                                 .count();
        if (elapsed > 0) {
            ninfer::optimization_attribution_telemetry().context_worker_ns.fetch_add(
                static_cast<std::uint64_t>(elapsed), std::memory_order_relaxed);
        }
        {
            std::lock_guard<std::mutex> lock(worker_mutex_);
            worker_has_job_ = false;
            worker_done_.store(true, std::memory_order_release);
        }
        worker_done_cv_.notify_all();
    }
}

void ContextMigration::wait_worker() {
    if (worker_done_.load(std::memory_order_acquire)) return;
    std::unique_lock<std::mutex> lock(worker_mutex_);
    worker_done_cv_.wait(lock, [this] { return worker_done_.load(std::memory_order_acquire); });
}

bool ContextMigration::should_offload_to_worker(const ContextActions& actions) const noexcept {
    if (!async_worker_enabled_ || !worker_thread_.joinable()) return false;
    if (execution_.stream() == device_->stream()) return false;
    NvmeColdTier* nvme = storage_->nvme();
    bool has_blocking  = false;
    for (const auto& action : actions.operations) {
        if (std::holds_alternative<PeerCopy>(action)) return false;
        if (const auto* copy = std::get_if<RecordCopy>(&action)) {
            if (copy->source == copy->destination || copy->source.bytes == 0) continue;
            if (storage_->is_kvmem_copy(*copy)) {
                // Keep rare host-to-host kvmem compaction synchronous to preserve strict ordering.
                if (copy->source.memory == ContextMemory::Device &&
                    copy->destination.memory == ContextMemory::Device) {
                    return false;
                }
                if (!nvme) has_blocking = true;
                continue;
            }
            if (nvme && (copy->source.memory == ContextMemory::Host ||
                         copy->destination.memory == ContextMemory::Host)) {
                has_blocking = true;
                continue;
            }
            const auto dst = storage_->range(copy->destination);
            const auto src = storage_->range(copy->source);
            if ((src.device == Device::cpu() && !src.host_pinned && dst.device != Device::cpu()) ||
                (dst.device == Device::cpu() && !dst.host_pinned && src.device != Device::cpu())) {
                has_blocking = true;
            }
        } else if (const auto* clr = std::get_if<RecordClear>(&action)) {
            if (clr->destination.bytes && nvme && clr->destination.memory == ContextMemory::Host) {
                has_blocking = true;
            }
        }
    }
    if (!has_blocking && !storage_->uses_cuda(actions) && !nvme && !actions.operations.empty()) {
        has_blocking = true;
    }
    return has_blocking;
}

void ContextMigration::run_kvmem_prepass(const ContextActions& actions,
                                         CudaExecutionView execution) {
    auto* kv = storage_->kvmem();
    if (!kv) return;
    for (const auto& action : actions.operations) {
        if (const auto* copy = std::get_if<RecordCopy>(&action)) {
            if (copy->source == copy->destination || copy->source.bytes == 0) continue;
            if (!storage_->is_kvmem_copy(*copy)) continue;
            if (copy->source.memory == ContextMemory::Device &&
                copy->destination.memory == ContextMemory::Host) {
                kv->flush_host_range(copy->source.offset, copy->source.bytes, execution);
            } else if (copy->source.memory == ContextMemory::Host &&
                       copy->destination.memory == ContextMemory::Device) {
                kv->invalidate_host_range(copy->destination.offset, copy->destination.bytes,
                                          execution);
            }
        } else if (const auto* upd = std::get_if<MappingUpdate>(&action)) {
            if (upd->pool_id == kv->pool_id()) {
                kv->on_mapping_update(upd->row, upd->logical_begin, upd->offsets, execution);
            }
        }
    }
}

void ContextMigration::validate(const ContextActions& actions) const {
    storage_->validate(actions, mapping_.span());
    std::size_t segments = 0;
    std::optional<runtime::ContextTransferObservation> previous;
    for (const auto& action : actions.operations) {
        if (const auto* peer = std::get_if<PeerCopy>(&action)) {
            if (!peer_group_ || std::find(peer_members_.begin(), peer_members_.end(), peer->peer) ==
                                    peer_members_.end())
                throw std::invalid_argument("Context peer is outside the prepared group");
            const auto staging = reinterpret_cast<std::uintptr_t>(peer_staging_.data);
            for (const auto& range : peer->ranges) {
                const auto local   = storage_->range(range);
                const auto address = reinterpret_cast<std::uintptr_t>(local.data);
                const bool overlap = address <= staging ? staging - address < local.bytes
                                                        : address - staging < peer_chunk_bytes_;
                if (overlap)
                    throw std::invalid_argument("Context peer staging overlaps its record ranges");
            }
        }
        const auto observed = storage_->describe(action);
        if (observed.peer && 1 + (observed.work.payload_bytes - 1) / peer_chunk_bytes_ > UINT32_MAX)
            throw std::overflow_error("Context peer chunk count exceeds its observation range");
        if (!observed.work.copy_operations) {
            previous.reset();
            continue;
        }
        if (!previous || previous->resource != observed.resource ||
            previous->direction != observed.direction || previous->peer != observed.peer)
            ++segments;
        previous = observed;
    }
    if (segments > timers_.size())
        throw std::out_of_range("context action segments exceed the prepared slot");
}

void ContextMigration::prepare(const ContextActions& actions) {
    if (occupied_) throw std::logic_error("context action slot is occupied");
    validate(actions);
    segments_.clear();
    observations_.clear();
    for (std::size_t i = 0; i < actions.operations.size(); ++i) {
        const auto observed = storage_->describe(actions.operations[i]);
        if (!observed.work.copy_operations) continue;
        if (segments_.empty() || segments_.back().end != i ||
            segments_.back().observed.resource != observed.resource ||
            segments_.back().observed.direction != observed.direction ||
            segments_.back().observed.peer != observed.peer) {
            if (segments_.size() == timers_.size())
                throw std::out_of_range("context action segments exceed the prepared slot");
            segments_.push_back({observed, i, i + 1});
        } else {
            auto& segment = segments_.back();
            segment.end   = i + 1;
            segment.observed.work.payload_bytes += observed.work.payload_bytes;
            segment.observed.work.copy_operations += observed.work.copy_operations;
            segment.observed.page_groups += observed.page_groups;
            segment.observed.image_count += observed.image_count;
        }
    }
}

void ContextMigration::enqueue(const ContextActions& actions, CudaExecutionView execution,
                               bool skip_kvmem_hooks, bool source_already_fenced) {
    occupied_ = true;
    nvme_batches_.clear();
    NvmeColdTier* nvme      = storage_->nvme();
    const bool allow_async  = nvme != nullptr && (execution.stream() != device_->stream());
    if (!storage_->uses_cuda(actions)) {
        submitted_stream_   = nullptr;
        fenced_             = false;
        std::size_t segment = 0;
        if (nvme) {
            std::vector<NvmeOp> ops;
            for (std::size_t i = 0; i < actions.operations.size(); ++i) {
                if (const auto* copy = std::get_if<RecordCopy>(&actions.operations[i])) {
                    if (copy->source != copy->destination && copy->source.bytes) {
                        ops.push_back({NvmeOp::Kind::CopyNvme,
                                       static_cast<std::uint64_t>(copy->destination.offset),
                                       static_cast<std::uint64_t>(copy->source.offset), nullptr,
                                       copy->source.bytes});
                    }
                } else if (const auto* clr = std::get_if<RecordClear>(&actions.operations[i])) {
                    if (clr->destination.bytes) {
                        ops.push_back({NvmeOp::Kind::ClearNvme,
                                       static_cast<std::uint64_t>(clr->destination.offset), 0,
                                       nullptr, clr->destination.bytes});
                    }
                }
                if (segment < segments_.size() && segments_[segment].end == i + 1) {
                    auto h                          = nvme->submit_batch(std::move(ops));
                    ops.clear();
                    segments_[segment].nvme_handle  = h;
                    nvme_batches_.push_back(h);
                    if (!allow_async) h->wait();
                    ++segment;
                }
            }
            if (!ops.empty()) {
                auto h = nvme->submit_batch(std::move(ops));
                nvme_batches_.push_back(h);
                if (!allow_async) h->wait();
            }
            fenced_ = true;
            return;
        }
        auto started = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < actions.operations.size(); ++i) {
            if (segment < segments_.size() && segments_[segment].begin == i) {
                started = std::chrono::steady_clock::now();
            }
            storage_->execute(actions.operations[i], {}, execution);
            if (segment < segments_.size() && segments_[segment].end == i + 1) {
                segments_[segment].observed.elapsed_ns =
                    std::max<std::int64_t>(1, std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                  std::chrono::steady_clock::now() - started)
                                                  .count());
                ++segment;
            }
        }
        fenced_ = true;
        return;
    }
    fenced_           = false;
    submitted_stream_ = execution.stream();
    if (!source_already_fenced && execution.stream() != device_->stream()) {
        source_ready_.record(device_->stream());
        source_ready_.wait(execution.stream());
    }
    auto staging        = mapping_.span();
    std::size_t segment = 0;
    copies_.clear();
    const auto flush_copies = [&] {
        if (!copies_.size()) return;
        copies_.submit(execution);
        if (segment < segments_.size())
            segments_[segment].observed.work.copy_operations +=
                static_cast<std::uint32_t>(copies_.size());
        copies_.clear();
    };

    struct BounceH2dItem {
        MemorySpan dst;
        std::size_t bounce_offset = 0;
    };
    struct BounceD2hItem {
        std::byte* host_dst       = nullptr;
        std::uint64_t nvme_offset = 0;
        std::size_t bounce_offset = 0;
        std::size_t bytes         = 0;
    };
    std::size_t bounce_slot = 0;
    std::size_t bounce_fill = 0;
    std::array<bool, kBounceSlots> bounce_busy{};
    std::vector<BounceH2dItem> h2d_cur;
    std::vector<NvmeOp> h2d_nvme_cur;
    std::vector<BounceD2hItem> d2h_cur;
    std::array<std::vector<BounceD2hItem>, kBounceSlots> d2h_inflight;
    std::vector<NvmeOp> kvmem_nvme_ops;
    enum class BounceMode { Idle, H2D, D2H };
    BounceMode bounce_mode = BounceMode::Idle;

    const auto flush_kvmem_nvme = [&](bool assign_segment) {
        if (kvmem_nvme_ops.empty()) return;
        auto h = nvme->submit_batch(std::move(kvmem_nvme_ops));
        kvmem_nvme_ops.clear();
        if (assign_segment && segment < segments_.size()) segments_[segment].nvme_handle = h;
        nvme_batches_.push_back(h);
        if (!allow_async) h->wait();
    };
    const auto wait_all_nvme = [&] {
        for (auto& h : nvme_batches_) h->wait();
    };
    const auto bounce_span = [&](std::size_t slot) {
        return bounce_.span().subspan(slot * kBounceSlotBytes, kBounceSlotBytes);
    };
    const auto drain_d2h_slot = [&](std::size_t slot) {
        if (d2h_inflight[slot].empty()) return;
        bounce_done_[slot].synchronize();
        bounce_busy[slot] = false;
        const auto* base  = static_cast<const std::byte*>(bounce_span(slot).data);
        if (nvme) {
            std::vector<NvmeOp> wops;
            wops.reserve(d2h_inflight[slot].size());
            for (const auto& item : d2h_inflight[slot]) {
                wops.push_back({NvmeOp::Kind::WriteFromHost, item.nvme_offset, 0,
                                const_cast<std::byte*>(base + item.bounce_offset), item.bytes});
            }
            nvme->submit_batch(std::move(wops))->wait();
        } else {
            for (const auto& item : d2h_inflight[slot]) {
                std::memcpy(item.host_dst, base + item.bounce_offset, item.bytes);
            }
        }
        d2h_inflight[slot].clear();
    };
    const auto ensure_slot_free = [&](std::size_t slot) {
        if (!d2h_inflight[slot].empty()) {
            drain_d2h_slot(slot);
        } else if (bounce_busy[slot]) {
            bounce_done_[slot].synchronize();
            bounce_busy[slot] = false;
        }
    };
    const auto flush_h2d_slot = [&] {
        if (h2d_cur.empty()) return;
        if (nvme && !h2d_nvme_cur.empty()) {
            nvme->submit_batch(std::move(h2d_nvme_cur))->wait();
            h2d_nvme_cur.clear();
        }
        const auto slot_mem = bounce_span(bounce_slot);
        for (const auto& item : h2d_cur) {
            const auto src = slot_mem.subspan(item.bounce_offset, item.dst.bytes);
            if (!copies_.try_append(item.dst, src)) {
                flush_copies();
                if (!copies_.try_append(item.dst, src))
                    throw std::logic_error("Bounced H2D copy cannot fit an empty batch");
            }
        }
        flush_copies();
        bounce_done_[bounce_slot].record(execution.stream());
        bounce_busy[bounce_slot] = true;
        h2d_cur.clear();
        bounce_fill = 0;
        bounce_slot = (bounce_slot + 1) % kBounceSlots;
    };
    const auto flush_d2h_slot = [&] {
        if (d2h_cur.empty()) return;
        flush_copies();
        bounce_done_[bounce_slot].record(execution.stream());
        bounce_busy[bounce_slot]  = true;
        d2h_inflight[bounce_slot] = std::move(d2h_cur);
        d2h_cur.clear();
        bounce_fill = 0;
        bounce_slot = (bounce_slot + 1) % kBounceSlots;
        // Pipeline: drain the alternate slot while GPU executes current D2H DMA.
        if (!d2h_inflight[bounce_slot].empty()) drain_d2h_slot(bounce_slot);
    };
    const auto drain_all_d2h = [&] {
        if (!d2h_cur.empty()) flush_d2h_slot();
        for (std::size_t s = 0; s < kBounceSlots; ++s) drain_d2h_slot(s);
        if (bounce_mode == BounceMode::D2H) bounce_mode = BounceMode::Idle;
    };
    const auto flush_all = [&] {
        if (bounce_mode == BounceMode::H2D) {
            flush_h2d_slot();
            bounce_mode = BounceMode::Idle;
        } else if (bounce_mode == BounceMode::D2H) {
            drain_all_d2h();
        }
        flush_copies();
    };
    const auto enqueue_bounced_h2d = [&](MemorySpan dst, ConstMemorySpan src) {
        if (bounce_mode == BounceMode::D2H) drain_all_d2h();
        if (bounce_mode != BounceMode::H2D) {
            flush_copies();
            bounce_mode = BounceMode::H2D;
        }
        const auto* src_bytes = static_cast<const std::byte*>(src.data);
        auto* dst_bytes       = static_cast<std::byte*>(dst.data);
        std::size_t remaining = src.bytes;
        while (remaining) {
            if (bounce_fill == 0) ensure_slot_free(bounce_slot);
            const auto chunk = std::min(remaining, kBounceSlotBytes - bounce_fill);
            auto* slot_ptr   = static_cast<std::byte*>(bounce_span(bounce_slot).data);
            std::memcpy(slot_ptr + bounce_fill, src_bytes, chunk);
            h2d_cur.push_back({MemorySpan{dst_bytes, chunk, dst.device}, bounce_fill});
            bounce_fill += chunk;
            src_bytes += chunk;
            dst_bytes += chunk;
            remaining -= chunk;
            if (bounce_fill == kBounceSlotBytes) flush_h2d_slot();
        }
    };
    const auto enqueue_bounced_d2h = [&](MemorySpan dst, ConstMemorySpan src) {
        if (bounce_mode == BounceMode::H2D) {
            flush_h2d_slot();
            bounce_mode = BounceMode::Idle;
        }
        if (bounce_mode != BounceMode::D2H) {
            flush_copies();
            bounce_mode = BounceMode::D2H;
        }
        auto* dst_bytes       = static_cast<std::byte*>(dst.data);
        const auto* src_bytes = static_cast<const std::byte*>(src.data);
        std::size_t remaining = src.bytes;
        while (remaining) {
            if (bounce_fill == 0) ensure_slot_free(bounce_slot);
            const auto chunk    = std::min(remaining, kBounceSlotBytes - bounce_fill);
            const auto slot_dst = bounce_span(bounce_slot).subspan(bounce_fill, chunk);
            const ConstMemorySpan dev_src{src_bytes, chunk, src.device};
            if (!copies_.try_append(slot_dst, dev_src)) {
                flush_copies();
                if (!copies_.try_append(slot_dst, dev_src))
                    throw std::logic_error("Bounced D2H copy cannot fit an empty batch");
            }
            d2h_cur.push_back({dst_bytes, 0, bounce_fill, chunk});
            bounce_fill += chunk;
            dst_bytes += chunk;
            src_bytes += chunk;
            remaining -= chunk;
            if (bounce_fill == kBounceSlotBytes) flush_d2h_slot();
        }
    };

    const auto enqueue_bounced_h2d_nvme = [&](MemorySpan dst, std::uint64_t src_off,
                                              std::size_t total) {
        if (bounce_mode == BounceMode::D2H) drain_all_d2h();
        if (bounce_mode != BounceMode::H2D) {
            flush_copies();
            bounce_mode = BounceMode::H2D;
        }
        auto* dst_bytes       = static_cast<std::byte*>(dst.data);
        std::size_t remaining = total;
        while (remaining) {
            bounce_fill = (bounce_fill + 4095u) & ~std::size_t(4095u);
            if (bounce_fill >= kBounceSlotBytes) flush_h2d_slot();
            if (bounce_fill == 0) ensure_slot_free(bounce_slot);
            const auto chunk = std::min(remaining, kBounceSlotBytes - bounce_fill);
            auto* slot_ptr   = static_cast<std::byte*>(bounce_span(bounce_slot).data);
            h2d_nvme_cur.push_back({NvmeOp::Kind::ReadToHost, src_off, 0, slot_ptr + bounce_fill,
                                    chunk});
            h2d_cur.push_back({MemorySpan{dst_bytes, chunk, dst.device}, bounce_fill});
            bounce_fill += chunk;
            src_off += chunk;
            dst_bytes += chunk;
            remaining -= chunk;
            if (bounce_fill >= kBounceSlotBytes) flush_h2d_slot();
        }
    };
    const auto enqueue_bounced_d2h_nvme = [&](std::uint64_t dst_off, ConstMemorySpan src,
                                              std::size_t total) {
        if (bounce_mode == BounceMode::H2D) {
            flush_h2d_slot();
            bounce_mode = BounceMode::Idle;
        }
        if (bounce_mode != BounceMode::D2H) {
            flush_copies();
            bounce_mode = BounceMode::D2H;
        }
        const auto* src_bytes = static_cast<const std::byte*>(src.data);
        std::size_t remaining = total;
        while (remaining) {
            bounce_fill = (bounce_fill + 4095u) & ~std::size_t(4095u);
            if (bounce_fill >= kBounceSlotBytes) flush_d2h_slot();
            if (bounce_fill == 0) ensure_slot_free(bounce_slot);
            const auto chunk    = std::min(remaining, kBounceSlotBytes - bounce_fill);
            const auto slot_dst = bounce_span(bounce_slot).subspan(bounce_fill, chunk);
            const ConstMemorySpan dev_src{src_bytes, chunk, src.device};
            if (!copies_.try_append(slot_dst, dev_src)) {
                flush_copies();
                if (!copies_.try_append(slot_dst, dev_src))
                    throw std::logic_error("Bounced NVMe D2H copy cannot fit an empty batch");
            }
            d2h_cur.push_back({nullptr, dst_off, bounce_fill, chunk});
            bounce_fill += chunk;
            dst_off += chunk;
            src_bytes += chunk;
            remaining -= chunk;
            if (bounce_fill >= kBounceSlotBytes) flush_d2h_slot();
        }
    };

    for (std::size_t i = 0; i < actions.operations.size(); ++i) {
        if (segment < segments_.size() && segments_[segment].begin == i) {
            segments_[segment].observed.work.copy_operations = 0;
            timers_[segment].start();
        }
        if (const auto* copy = std::get_if<RecordCopy>(&actions.operations[i])) {
            if (storage_->is_kvmem_copy(*copy)) {
                flush_all();
                if (nvme && (copy->source.memory == ContextMemory::Host ||
                             copy->destination.memory == ContextMemory::Host)) {
                    auto* kv = storage_->kvmem();
                    if (copy->source.memory == ContextMemory::Device &&
                        copy->destination.memory == ContextMemory::Host) {
                        if (!skip_kvmem_hooks)
                            kv->flush_host_range(copy->source.offset, copy->source.bytes, execution);
                        auto src_span = kv->host_backing().subspan(
                            static_cast<std::size_t>(copy->source.offset), copy->source.bytes);
                        kvmem_nvme_ops.push_back(
                            {NvmeOp::Kind::WriteFromHost,
                             static_cast<std::uint64_t>(copy->destination.offset), 0, src_span.data,
                             src_span.bytes});
                    } else if (copy->source.memory == ContextMemory::Host &&
                               copy->destination.memory == ContextMemory::Device) {
                        if (!skip_kvmem_hooks)
                            kv->invalidate_host_range(copy->destination.offset,
                                                      copy->destination.bytes, execution);
                        auto dst_span = kv->host_backing().subspan(
                            static_cast<std::size_t>(copy->destination.offset),
                            copy->destination.bytes);
                        kvmem_nvme_ops.push_back(
                            {NvmeOp::Kind::ReadToHost,
                             static_cast<std::uint64_t>(copy->source.offset), 0, dst_span.data,
                             dst_span.bytes});
                    } else {
                        kvmem_nvme_ops.push_back(
                            {NvmeOp::Kind::CopyNvme,
                             static_cast<std::uint64_t>(copy->destination.offset),
                             static_cast<std::uint64_t>(copy->source.offset), nullptr,
                             copy->source.bytes});
                    }
                    if (segment < segments_.size())
                        ++segments_[segment].observed.work.copy_operations;
                    if (segment < segments_.size() && segments_[segment].end == i + 1) {
                        flush_kvmem_nvme(true);
                        timers_[segment].record_stop();
                        ++segment;
                    }
                    continue;
                }
                flush_kvmem_nvme(false);
                if (!nvme_batches_.empty()) wait_all_nvme();
                if (skip_kvmem_hooks && !nvme &&
                    (copy->source.memory == ContextMemory::Host ||
                     copy->destination.memory == ContextMemory::Host)) {
                    auto* kv = storage_->kvmem();
                    if (copy->source.memory == ContextMemory::Device &&
                        copy->destination.memory == ContextMemory::Host) {
                        const auto src = kv->host_backing().subspan(
                            static_cast<std::size_t>(copy->source.offset), copy->source.bytes);
                        copy_bytes(storage_->range(copy->destination), src);
                    } else if (copy->source.memory == ContextMemory::Host &&
                               copy->destination.memory == ContextMemory::Device) {
                        auto dst = kv->host_backing().subspan(
                            static_cast<std::size_t>(copy->destination.offset),
                            copy->destination.bytes);
                        copy_bytes(dst, storage_->range(copy->source));
                    } else {
                        copy_bytes(storage_->range(copy->destination),
                                   storage_->range(copy->source));
                    }
                } else {
                    (void)storage_->execute(actions.operations[i], staging, execution);
                }
                if (segment < segments_.size())
                    ++segments_[segment].observed.work.copy_operations;
                if (segment < segments_.size() && segments_[segment].end == i + 1) {
                    timers_[segment].record_stop();
                    ++segment;
                }
                continue;
            }
            flush_kvmem_nvme(false);
            if (nvme && (copy->source.memory == ContextMemory::Host ||
                         copy->destination.memory == ContextMemory::Host)) {
                if (copy->source.memory == ContextMemory::Host &&
                    copy->destination.memory == ContextMemory::Device) {
                    enqueue_bounced_h2d_nvme(storage_->range(copy->destination),
                                             static_cast<std::uint64_t>(copy->source.offset),
                                             copy->source.bytes);
                } else if (copy->source.memory == ContextMemory::Device &&
                           copy->destination.memory == ContextMemory::Host) {
                    enqueue_bounced_d2h_nvme(static_cast<std::uint64_t>(copy->destination.offset),
                                             storage_->range(copy->source), copy->source.bytes);
                } else {
                    flush_all();
                    nvme->copy_sync(static_cast<std::uint64_t>(copy->destination.offset),
                                    static_cast<std::uint64_t>(copy->source.offset),
                                    copy->source.bytes);
                }
                if (segment < segments_.size() && segments_[segment].end == i + 1) {
                    flush_all();
                    timers_[segment].record_stop();
                    ++segment;
                }
                continue;
            }
            const auto dst = storage_->range(copy->destination);
            const auto src = storage_->range(copy->source);
            if (src.device == Device::cpu() && !src.host_pinned && dst.device != Device::cpu()) {
                enqueue_bounced_h2d(dst, src);
            } else if (dst.device == Device::cpu() && !dst.host_pinned &&
                       src.device != Device::cpu()) {
                enqueue_bounced_d2h(dst, src);
            } else {
                if (bounce_mode != BounceMode::Idle) flush_all();
                if (!copies_.try_append(dst, src)) {
                    flush_copies();
                    if (!copies_.try_append(dst, src)) {
                        throw std::logic_error("Context copy cannot fit an empty batch");
                    }
                }
            }
        } else if (const auto* peer = std::get_if<PeerCopy>(&actions.operations[i])) {
            flush_all();
            segments_[segment].observed.work.copy_operations += enqueue_peer(*peer, execution);
        } else {
            flush_all();
            bool already_ran_kvmem_map = false;
            if (skip_kvmem_hooks && storage_->kvmem()) {
                if (const auto* upd = std::get_if<MappingUpdate>(&actions.operations[i]);
                    upd && upd->pool_id == storage_->kvmem()->pool_id()) {
                    already_ran_kvmem_map = true;
                }
            }
            if (!already_ran_kvmem_map) {
                const auto consumed = storage_->execute(actions.operations[i], staging, execution);
                if (consumed) staging = staging.subspan(consumed);
            }
        }
        if (segment < segments_.size() && segments_[segment].end == i + 1) {
            flush_all();
            timers_[segment].record_stop();
            ++segment;
        }
    }
    flush_kvmem_nvme(false);
    flush_all();
    completed_.record(execution.stream());
    fenced_ = true;
}

std::uint32_t ContextMigration::enqueue_peer(const PeerCopy& action, CudaExecutionView execution) {
#if NINFER_ENABLE_DISTRIBUTED
    const auto member = std::find(peer_members_.begin(), peer_members_.end(), action.peer);
    const auto peer   = static_cast<std::uint32_t>(member - peer_members_.begin());
    std::size_t total = 0;
    for (const auto& range : action.ranges) total += range.bytes;
    std::size_t index = 0, offset = 0;
    std::uint32_t operations = 0;
    while (total) {
        const auto count           = std::min(total, peer_chunk_bytes_);
        const auto& first          = action.ranges[index];
        const bool direct          = first.bytes - offset >= count;
        auto payload               = direct ? storage_->range(first).subspan(offset, count)
                                            : peer_staging_.subspan(0, count);
        const auto transfer_ranges = [&](bool copy) {
            const auto flush = [&] {
                if (!copies_.size()) return;
                copies_.submit(execution);
                copies_.clear();
            };
            std::size_t used = 0;
            while (used < count) {
                const auto local = storage_->range(action.ranges[index]);
                const auto bytes = std::min(count - used, local.bytes - offset);
                if (copy) {
                    const auto piece       = local.subspan(offset, bytes);
                    const auto packed      = payload.subspan(used, bytes);
                    const auto destination = action.send ? packed : piece;
                    const auto source      = action.send ? piece : packed;
                    if (!copies_.try_append(destination, source)) {
                        flush();
                        if (!copies_.try_append(destination, source))
                            throw std::logic_error(
                                "Context peer packing cannot fit an empty copy batch");
                    }
                }
                offset += bytes;
                used += bytes;
                if (offset == local.bytes) {
                    ++index;
                    offset = 0;
                }
            }
            flush();
        };
        if (action.send) transfer_ranges(!direct);
        const distributed::PeerTransfer transfer{peer, action.send ? payload : ConstMemorySpan{},
                                                 action.send ? MemorySpan{} : payload};
        peer_group_->exchange({&transfer, 1}, execution);
        ++operations;
        if (!action.send) transfer_ranges(!direct);
        total -= count;
    }
    return operations;
#else
    (void)action;
    (void)execution;
    throw std::logic_error("Context peer transfer requires a distributed build");
#endif
}

void ContextMigration::submit(const ContextActions& actions) {
    const auto started = std::chrono::steady_clock::now();
    prepare(actions);
    auto& tel = ninfer::optimization_attribution_telemetry();
    if (should_offload_to_worker(actions)) {
        occupied_     = true;
        fenced_       = false;
        worker_error_ = nullptr;
        nvme_batches_.clear();
        if (storage_->uses_cuda(actions)) {
            submitted_stream_ = execution_.stream();
            source_ready_.record(device_->stream());
            source_ready_.wait(execution_.stream());
        } else {
            submitted_stream_ = nullptr;
        }
        run_kvmem_prepass(actions, execution_);
        worker_actions_ = actions;
        {
            std::lock_guard<std::mutex> lock(worker_mutex_);
            worker_done_.store(false, std::memory_order_release);
            worker_has_job_ = true;
        }
        worker_cv_.notify_one();
        tel.context_async_submits.fetch_add(1, std::memory_order_relaxed);
    } else {
        worker_error_ = nullptr;
        enqueue(actions, execution_, /*skip_kvmem_hooks=*/false, /*source_already_fenced=*/false);
        tel.context_sync_submits.fetch_add(1, std::memory_order_relaxed);
    }
    const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
                             std::chrono::steady_clock::now() - started)
                             .count();
    if (elapsed > 0) {
        tel.context_submit_ns.fetch_add(static_cast<std::uint64_t>(elapsed),
                                        std::memory_order_relaxed);
    }
}

bool ContextMigration::ready() const {
    if (!occupied_) return true;
    if (!worker_done_.load(std::memory_order_acquire)) return false;
    if (worker_error_) return true;
    if (!fenced_) return false;
    if (submitted_stream_ && !completed_.ready()) return false;
    for (const auto& h : nvme_batches_) {
        if (h && !h->ready()) return false;
    }
    return true;
}

std::span<const runtime::ContextTransferObservation> ContextMigration::observations() {
    if (!occupied_ || !ready())
        throw std::logic_error("context observations require completed execution");
    observations_.clear();
    if (worker_error_) return observations_;
    if (!fenced_) throw std::logic_error("context observations require completed execution");
    for (std::size_t i = 0; i < segments_.size(); ++i) {
        auto observed = segments_[i].observed;
        if (segments_[i].nvme_handle) {
            segments_[i].nvme_handle->wait();
            observed.elapsed_ns = std::max<std::uint64_t>(1, segments_[i].nvme_handle->elapsed_ns());
        } else if (submitted_stream_) {
            observed.elapsed_ns =
                std::max<std::uint64_t>(1, std::llround(timers_[i].elapsed_ms() * 1.0e6));
        }
        const auto existing =
            std::find_if(observations_.begin(), observations_.end(), [&](const auto& item) {
                return item.resource == observed.resource && item.direction == observed.direction &&
                       item.peer == observed.peer;
            });
        if (existing == observations_.end())
            observations_.push_back(observed);
        else {
            existing->work.payload_bytes += observed.work.payload_bytes;
            existing->work.copy_operations += observed.work.copy_operations;
            existing->page_groups += observed.page_groups;
            existing->image_count += observed.image_count;
            existing->elapsed_ns += observed.elapsed_ns;
        }
    }
    return observations_;
}

void ContextMigration::finish() {
    if (!occupied_ || !ready())
        throw std::logic_error("cannot reuse an unfinished context action slot");
    wait_worker();
    std::exception_ptr error = worker_error_;
    worker_error_            = nullptr;
    for (auto& h : nvme_batches_) {
        try {
            if (h) h->wait();
        } catch (...) {
            if (!error) error = std::current_exception();
        }
    }
    nvme_batches_.clear();
    occupied_ = false;
    fenced_   = false;
    segments_.clear();
    observations_.clear();
    if (error) std::rethrow_exception(error);
}

void ContextMigration::drain() {
    if (!occupied_) return;
    wait_worker();
    std::exception_ptr error = worker_error_;
    worker_error_            = nullptr;
    try {
        if (fenced_ && submitted_stream_)
            completed_.synchronize();
        else if (!fenced_ && submitted_stream_) {
            const auto status = cudaStreamSynchronize(submitted_stream_);
            if (status != cudaSuccess)
                throw std::runtime_error(std::string("context action drain failed: ") +
                                         cudaGetErrorString(status));
        }
    } catch (...) {
        if (!error) error = std::current_exception();
    }
    for (auto& h : nvme_batches_) {
        try {
            if (h) h->wait();
        } catch (...) {
            if (!error) error = std::current_exception();
        }
    }
    nvme_batches_.clear();
    occupied_ = false;
    fenced_   = false;
    segments_.clear();
    observations_.clear();
    if (error) std::rethrow_exception(error);
}

} // namespace ninfer::models::context
