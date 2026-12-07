#pragma once

#include "core/buffer.h"
#include "core/transfer.h"
#include "models/common/context/storage.h"

#include <atomic>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <span>
#include <thread>
#include <vector>

namespace ninfer::distributed {
class Group;
struct GroupRequirements;
} // namespace ninfer::distributed

namespace ninfer::models::context {

[[nodiscard]] distributed::GroupRequirements
peer_communication_requirements(const distributed::Group&, std::size_t chunk_bytes);

// Borrowed startup resources. Every group member uses the same chunk_bytes; staging covers
// one chunk and is private to this slot. Members map group coordinates to logical ranks.
struct ContextPeerBinding {
    const distributed::Group* group = nullptr;
    std::span<const std::uint32_t> members;
    MemorySpan staging;
    std::size_t chunk_bytes = 0;
};

// One rank-local action slot. Its event and pinned mapping storage are fixed at startup. Compute
// and independent context migration use separate slots; neither owns directory reservations.
class ContextMigration {
public:
    ContextMigration(DeviceContext& device, ContextStorage& storage,
                     std::size_t mapping_capacity_elements = 0,
                     std::size_t copy_segment_capacity     = 0);
    ContextMigration(DeviceContext& device, ContextStorage& storage, CudaExecutionView execution,
                     std::size_t mapping_capacity_elements = 0,
                     std::size_t copy_segment_capacity = 0, ContextPeerBinding peer = {});
    ~ContextMigration();
    ContextMigration(const ContextMigration&)            = delete;
    ContextMigration& operator=(const ContextMigration&) = delete;

    void validate(const ContextActions& actions) const;

    // Transfer-stream work inherits all compute already submitted at this boundary.
    void submit(const ContextActions& actions);
    [[nodiscard]] bool ready() const;

    [[nodiscard]] bool occupied() const noexcept { return occupied_; }

    static constexpr std::size_t kBounceSlots     = 2;
    static constexpr std::size_t kBounceSlotBytes = 16ULL << 20;

    [[nodiscard]] std::size_t pinned_bytes() const noexcept {
        return mapping_.size() + bounce_.size();
    }

    [[nodiscard]] std::span<const runtime::ContextTransferObservation> observations();
    void finish();
    void drain();

private:
    struct Segment {
        runtime::ContextTransferObservation observed;
        std::size_t begin = 0;
        std::size_t end   = 0;
        std::shared_ptr<NvmeBatchHandle> nvme_handle;
    };

    void prepare(const ContextActions& actions);
    [[nodiscard]] bool should_offload_to_worker(const ContextActions& actions) const noexcept;
    void run_kvmem_prepass(const ContextActions& actions, CudaExecutionView execution);
    void enqueue(const ContextActions& actions, CudaExecutionView execution,
                 bool skip_kvmem_hooks = false, bool source_already_fenced = false);
    void worker_loop();
    void wait_worker();
    [[nodiscard]] std::uint32_t enqueue_peer(const PeerCopy&, CudaExecutionView);

    DeviceContext* device_;
    ContextStorage* storage_;
    CudaExecutionView execution_;
    const distributed::Group* peer_group_ = nullptr;
    std::vector<std::uint32_t> peer_members_;
    MemorySpan peer_staging_;
    std::size_t peer_chunk_bytes_ = 0;
    PinnedHostBuffer mapping_;
    PinnedHostBuffer bounce_;
    std::vector<CudaCompletionEvent> bounce_done_;
    CudaCopyBatch copies_;
    CudaCompletionEvent source_ready_;
    CudaCompletionEvent completed_;
    std::vector<CudaEventTimer> timers_;
    std::vector<Segment> segments_;
    std::vector<runtime::ContextTransferObservation> observations_;
    std::vector<std::shared_ptr<NvmeBatchHandle>> nvme_batches_;
    cudaStream_t submitted_stream_ = nullptr;
    bool occupied_                 = false;
    bool fenced_                   = false;

    // Persistent background worker for non-blocking NVMe/bounced ContextMigration on transfer stream.
    bool async_worker_enabled_     = false;
    std::mutex worker_mutex_;
    std::condition_variable worker_cv_;
    std::condition_variable worker_done_cv_;
    std::thread worker_thread_;
    ContextActions worker_actions_;
    bool worker_has_job_           = false;
    bool worker_stop_              = false;
    std::atomic<bool> worker_done_{true};
    std::exception_ptr worker_error_;
};

} // namespace ninfer::models::context
