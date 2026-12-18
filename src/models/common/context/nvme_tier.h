#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace ninfer::models::context {

struct NvmeColdConfig {
    std::string path;
    std::uint32_t threads = 4;
    [[nodiscard]] bool enabled() const noexcept { return !path.empty(); }
};

[[nodiscard]] NvmeColdConfig nvme_cold_config_from_env();

struct NvmeOp {
    enum class Kind : std::uint8_t { ReadToHost, WriteFromHost, CopyNvme, ClearNvme };
    Kind kind                 = Kind::ReadToHost;
    std::uint64_t nvme_offset = 0;
    std::uint64_t src_offset  = 0; // CopyNvme only
    void* host_ptr            = nullptr;
    std::size_t bytes         = 0;
};

struct NvmeStats {
    std::uint64_t read_bytes  = 0;
    std::uint64_t write_bytes = 0;
    std::uint64_t read_ops    = 0;
    std::uint64_t write_ops   = 0;
    std::uint64_t clear_ops   = 0;
    std::uint64_t copy_ops    = 0;
};

class NvmeBatchHandle {
public:
    NvmeBatchHandle(std::vector<NvmeOp> ops, std::uint32_t total_ops);

    [[nodiscard]] bool ready() const noexcept {
        return remaining_.load(std::memory_order_acquire) == 0;
    }

    void wait();

    [[nodiscard]] std::uint64_t elapsed_ns() const noexcept {
        return elapsed_ns_.load(std::memory_order_acquire);
    }

private:
    friend class NvmeColdTier;
    std::vector<NvmeOp> ops_;
    std::atomic<std::size_t> next_index_{0};
    std::atomic<std::uint32_t> remaining_{0};
    std::chrono::steady_clock::time_point started_;
    std::atomic<std::uint64_t> elapsed_ns_{0};
    std::mutex mutex_;
    std::condition_variable cv_;
    std::exception_ptr error_;
};

// M3 WSL ext4 NVMe L3 Cold Context Tier.
// Backs ContextMemory::Host on a sparse O_DIRECT file with a multi-threaded I/O pool
// (~3.1 GB/s write, ~3.5 GB/s read on WSL2 ext4 /dev/sdd, 0 bytes WSL2 RAM consumed).
class NvmeColdTier {
public:
    NvmeColdTier(std::string path, std::size_t capacity_bytes, std::uint32_t num_threads = 4);
    ~NvmeColdTier();

    NvmeColdTier(const NvmeColdTier&)            = delete;
    NvmeColdTier& operator=(const NvmeColdTier&) = delete;

    [[nodiscard]] std::size_t capacity_bytes() const noexcept { return capacity_bytes_; }
    [[nodiscard]] bool direct_io() const noexcept { return direct_io_; }
    [[nodiscard]] const std::string& path() const noexcept { return path_; }
    [[nodiscard]] NvmeStats stats() const noexcept;

    // Async parallel batch execution (coalesces contiguous 4K-aligned runs).
    [[nodiscard]] std::shared_ptr<NvmeBatchHandle> submit_batch(std::vector<NvmeOp> ops);

    // Synchronous convenience wrappers.
    void read_sync(void* dst, std::uint64_t nvme_offset, std::size_t bytes);
    void write_sync(std::uint64_t nvme_offset, const void* src, std::size_t bytes);
    void copy_sync(std::uint64_t dst_offset, std::uint64_t src_offset, std::size_t bytes);
    void clear_sync(std::uint64_t dst_offset, std::size_t bytes);

private:
    static constexpr std::size_t kBlockAlign     = 4096;
    static constexpr std::size_t kScratchBytes   = 4ULL << 20; // 4 MiB per worker

    void worker_loop(std::size_t worker_id);
    void execute_op(const NvmeOp& op, std::byte* scratch);
    void pwrite_all(const void* buf, std::size_t bytes, std::uint64_t offset);
    void pread_all(void* buf, std::size_t bytes, std::uint64_t offset);
    void write_impl(std::uint64_t dst_off, const void* src, std::size_t bytes, std::byte* scratch);
    void read_impl(void* dst, std::uint64_t src_off, std::size_t bytes, std::byte* scratch);
    void copy_impl(std::uint64_t dst_off, std::uint64_t src_off, std::size_t bytes,
                   std::byte* scratch);
    void clear_impl(std::uint64_t dst_off, std::size_t bytes, std::byte* scratch);

    std::string path_;
    std::size_t capacity_bytes_ = 0;
    std::size_t file_bytes_     = 0;
#ifdef _WIN32
    void* handle_               = nullptr;
#else
    int fd_                     = -1;
#endif
    bool direct_io_             = false;

    std::mutex rmw_mutex_; // Only used if a non-4K-aligned offset ever occurs in O_DIRECT mode.
    std::mutex queue_mutex_;
    std::condition_variable queue_cv_;
    std::deque<std::shared_ptr<NvmeBatchHandle>> queue_;
    bool stop_ = false;
    std::vector<std::thread> workers_;
    std::vector<std::byte*> worker_scratch_;

    std::atomic<std::uint64_t> read_bytes_{0};
    std::atomic<std::uint64_t> write_bytes_{0};
    std::atomic<std::uint64_t> read_ops_{0};
    std::atomic<std::uint64_t> write_ops_{0};
    std::atomic<std::uint64_t> clear_ops_{0};
    std::atomic<std::uint64_t> copy_ops_{0};
};

} // namespace ninfer::models::context
