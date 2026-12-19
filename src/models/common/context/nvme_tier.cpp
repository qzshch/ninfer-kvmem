#include "models/common/context/nvme_tier.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>

#ifdef __linux__
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <malloc.h>
#include <windows.h>
#include <winioctl.h>
#endif

namespace ninfer::models::context {

namespace {
std::uint32_t env_u32(const char* name, std::uint32_t fallback) {
    const char* v = std::getenv(name);
    if (!v || !*v) return fallback;
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(v, &end, 10);
    return (end && *end == '\0' && parsed > 0) ? static_cast<std::uint32_t>(parsed) : fallback;
}

std::string sys_error(const char* what, const std::string& path, int err) {
    return std::string(what) + " (" + path + "): " + std::strerror(err);
}

#ifdef _WIN32
std::string win_error(const char* what, const std::string& path, DWORD err) {
    wchar_t* wmsg = nullptr;
    const DWORD wlen = FormatMessageW(
        FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM |
            FORMAT_MESSAGE_IGNORE_INSERTS,
        nullptr, err, MAKELANGID(LANG_ENGLISH, SUBLANG_ENGLISH_US),
        reinterpret_cast<LPWSTR>(&wmsg), 0, nullptr);
    std::string out = std::string(what) + " (" + path + "): winerr=" + std::to_string(err);
    if (wmsg && wlen > 0) {
        const int u8len =
            WideCharToMultiByte(CP_UTF8, 0, wmsg, static_cast<int>(wlen), nullptr, 0, nullptr, nullptr);
        if (u8len > 0) {
            std::string u8(static_cast<std::size_t>(u8len), '\0');
            WideCharToMultiByte(CP_UTF8, 0, wmsg, static_cast<int>(wlen), u8.data(), u8len, nullptr, nullptr);
            while (!u8.empty() && (u8.back() == '\r' || u8.back() == '\n' || u8.back() == ' ')) u8.pop_back();
            if (!u8.empty()) {
                out += " ";
                out += u8;
            }
        }
    }
    if (wmsg) LocalFree(wmsg);
    return out;
}

HANDLE thread_io_event() {
    struct EventHolder {
        HANDLE ev = nullptr;
        EventHolder() : ev(CreateEventW(nullptr, TRUE, FALSE, nullptr)) {}
        ~EventHolder() {
            if (ev) CloseHandle(ev);
        }
    };
    thread_local EventHolder holder;
    return holder.ev;
}
#endif

std::vector<NvmeOp> coalesce_ops(std::vector<NvmeOp> input) {
    constexpr std::size_t kMaxCoalesce = 4ULL << 20;
    std::vector<NvmeOp> out;
    out.reserve(input.size());
    for (const auto& op : input) {
        if (op.bytes == 0) continue;
        if (!out.empty() && out.back().kind == op.kind &&
            (op.kind == NvmeOp::Kind::ReadToHost || op.kind == NvmeOp::Kind::WriteFromHost)) {
            auto& prev               = out.back();
            const auto prev_end_nvme = prev.nvme_offset + prev.bytes;
            const auto prev_end_host = static_cast<std::byte*>(prev.host_ptr) + prev.bytes;
            if ((prev.bytes & 4095u) == 0u && prev_end_nvme == op.nvme_offset &&
                prev_end_host == static_cast<std::byte*>(op.host_ptr) &&
                prev.bytes + op.bytes <= kMaxCoalesce) {
                prev.bytes += op.bytes;
                continue;
            }
        }
        out.push_back(op);
    }
    return out;
}
} // namespace

NvmeColdConfig nvme_cold_config_from_env() {
    NvmeColdConfig cfg{};
    const char* p = std::getenv("NINFER_NVME_COLD_PATH");
    if (p && *p) cfg.path = p;
    cfg.threads = std::clamp(env_u32("NINFER_NVME_COLD_THREADS", 4u), 1u, 8u);
    return cfg;
}

NvmeBatchHandle::NvmeBatchHandle(std::vector<NvmeOp> ops, std::uint32_t total_ops)
    : ops_(std::move(ops)), remaining_(total_ops), started_(std::chrono::steady_clock::now()) {}

void NvmeBatchHandle::wait() {
    std::unique_lock<std::mutex> lock(mutex_);
    cv_.wait(lock, [&] { return remaining_.load(std::memory_order_acquire) == 0; });
    if (error_) std::rethrow_exception(error_);
}

NvmeColdTier::NvmeColdTier(std::string path, std::size_t capacity_bytes, std::uint32_t num_threads)
    : path_(std::move(path)), capacity_bytes_(capacity_bytes),
      file_bytes_(((capacity_bytes + kBlockAlign - 1) & ~(kBlockAlign - 1)) + kBlockAlign) {
    if (path_.empty() || capacity_bytes_ == 0)
        throw std::invalid_argument("NvmeColdTier requires a non-empty path and positive capacity");
    num_threads = std::clamp(num_threads, 1u, 8u);
#if !defined(__linux__) && !defined(_WIN32)
    throw std::runtime_error("NvmeColdTier is only supported on Linux and Windows");
#elif defined(_WIN32)
    const std::filesystem::path fs_path(path_);
    if (fs_path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(fs_path.parent_path(), ec);
    }
    const std::wstring wpath = fs_path.wstring();
    HANDLE h = CreateFileW(wpath.c_str(), GENERIC_READ | GENERIC_WRITE,
                           FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                           CREATE_ALWAYS,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING |
                               FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_OVERLAPPED,
                           nullptr);
    if (h != INVALID_HANDLE_VALUE) {
        direct_io_ = true;
    } else {
        h = CreateFileW(wpath.c_str(), GENERIC_READ | GENERIC_WRITE,
                        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                        CREATE_ALWAYS,
                        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_OVERLAPPED,
                        nullptr);
        direct_io_ = false;
    }
    if (h == INVALID_HANDLE_VALUE) {
        throw std::runtime_error(win_error("NvmeColdTier CreateFileW failed", path_, GetLastError()));
    }
    handle_ = h;
    DWORD ignored_bytes = 0;
    (void)DeviceIoControl(h, FSCTL_SET_SPARSE, nullptr, 0, nullptr, 0, &ignored_bytes, nullptr);
    LARGE_INTEGER li{};
    li.QuadPart = static_cast<LONGLONG>(file_bytes_);
    if (!SetFilePointerEx(h, li, nullptr, FILE_BEGIN) || !SetEndOfFile(h)) {
        const DWORD err = GetLastError();
        CloseHandle(h);
        handle_ = nullptr;
        DeleteFileW(wpath.c_str());
        throw std::runtime_error(win_error("NvmeColdTier SetEndOfFile failed", path_, err));
    }

    worker_scratch_.resize(num_threads, nullptr);
    for (std::uint32_t i = 0; i < num_threads; ++i) {
        void* ptr = _aligned_malloc(kScratchBytes + kBlockAlign, kBlockAlign);
        if (!ptr) throw std::bad_alloc();
        std::memset(ptr, 0, kScratchBytes + kBlockAlign);
        worker_scratch_[i] = static_cast<std::byte*>(ptr);
    }
    workers_.reserve(num_threads);
    for (std::uint32_t i = 0; i < num_threads; ++i) {
        workers_.emplace_back([this, i] { worker_loop(i); });
    }
#else
    const std::filesystem::path fs_path(path_);
    if (fs_path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(fs_path.parent_path(), ec);
    }
    fd_ = ::open(path_.c_str(), O_CREAT | O_RDWR | O_TRUNC | O_DIRECT, 0600);
    if (fd_ >= 0) {
        direct_io_ = true;
    } else if (errno == EINVAL || errno == EOPNOTSUPP) {
        fd_        = ::open(path_.c_str(), O_CREAT | O_RDWR | O_TRUNC, 0600);
        direct_io_ = false;
    }
    if (fd_ < 0) throw std::runtime_error(sys_error("NvmeColdTier open failed", path_, errno));
    if (::ftruncate(fd_, static_cast<off_t>(file_bytes_)) != 0) {
        const int err = errno;
        ::close(fd_);
        ::unlink(path_.c_str());
        fd_ = -1;
        throw std::runtime_error(sys_error("NvmeColdTier ftruncate failed", path_, err));
    }

    // Allocate kScratchBytes (4 MiB data) + kBlockAlign (4 KiB separate tail buffer) per worker.
    worker_scratch_.resize(num_threads, nullptr);
    for (std::uint32_t i = 0; i < num_threads; ++i) {
        void* ptr = nullptr;
        if (::posix_memalign(&ptr, kBlockAlign, kScratchBytes + kBlockAlign) != 0 || !ptr) {
            throw std::bad_alloc();
        }
        std::memset(ptr, 0, kScratchBytes + kBlockAlign);
        worker_scratch_[i] = static_cast<std::byte*>(ptr);
    }
    workers_.reserve(num_threads);
    for (std::uint32_t i = 0; i < num_threads; ++i) {
        workers_.emplace_back([this, i] { worker_loop(i); });
    }
#endif
}

NvmeColdTier::~NvmeColdTier() {
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        stop_ = true;
    }
    queue_cv_.notify_all();
    for (auto& t : workers_) {
        if (t.joinable()) t.join();
    }
    for (auto* ptr : worker_scratch_) {
#ifdef _WIN32
        if (ptr) _aligned_free(ptr);
#else
        if (ptr) std::free(ptr);
#endif
    }
#ifdef __linux__
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    if (!path_.empty()) (void)::unlink(path_.c_str());
#elif defined(_WIN32)
    if (handle_) {
        CloseHandle(static_cast<HANDLE>(handle_));
        handle_ = nullptr;
    }
    if (!path_.empty()) {
        std::error_code ec;
        std::filesystem::remove(std::filesystem::path(path_), ec);
    }
#endif
}

NvmeStats NvmeColdTier::stats() const noexcept {
    return {read_bytes_.load(std::memory_order_relaxed),
            write_bytes_.load(std::memory_order_relaxed),
            read_ops_.load(std::memory_order_relaxed),
            write_ops_.load(std::memory_order_relaxed),
            clear_ops_.load(std::memory_order_relaxed),
            copy_ops_.load(std::memory_order_relaxed)};
}

std::shared_ptr<NvmeBatchHandle> NvmeColdTier::submit_batch(std::vector<NvmeOp> ops) {
    auto merged  = coalesce_ops(std::move(ops));
    const auto n = static_cast<std::uint32_t>(merged.size());
    auto handle  = std::make_shared<NvmeBatchHandle>(std::move(merged), n);
    if (n == 0) {
        handle->elapsed_ns_.store(1, std::memory_order_release);
        return handle;
    }
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        queue_.push_back(handle);
    }
    queue_cv_.notify_all();
    return handle;
}

void NvmeColdTier::read_sync(void* dst, std::uint64_t nvme_offset, std::size_t bytes) {
    if (bytes == 0) return;
    std::vector<NvmeOp> ops{{NvmeOp::Kind::ReadToHost, nvme_offset, 0, dst, bytes}};
    submit_batch(std::move(ops))->wait();
}

void NvmeColdTier::write_sync(std::uint64_t nvme_offset, const void* src, std::size_t bytes) {
    if (bytes == 0) return;
    std::vector<NvmeOp> ops{
        {NvmeOp::Kind::WriteFromHost, nvme_offset, 0, const_cast<void*>(src), bytes}};
    submit_batch(std::move(ops))->wait();
}

void NvmeColdTier::copy_sync(std::uint64_t dst_offset, std::uint64_t src_offset,
                             std::size_t bytes) {
    if (bytes == 0 || dst_offset == src_offset) return;
    std::vector<NvmeOp> ops{{NvmeOp::Kind::CopyNvme, dst_offset, src_offset, nullptr, bytes}};
    submit_batch(std::move(ops))->wait();
}

void NvmeColdTier::clear_sync(std::uint64_t dst_offset, std::size_t bytes) {
    if (bytes == 0) return;
    std::vector<NvmeOp> ops{{NvmeOp::Kind::ClearNvme, dst_offset, 0, nullptr, bytes}};
    submit_batch(std::move(ops))->wait();
}

void NvmeColdTier::worker_loop(std::size_t worker_id) {
    std::byte* scratch = worker_scratch_[worker_id];
    for (;;) {
        std::shared_ptr<NvmeBatchHandle> batch;
        std::size_t op_idx = 0;
        {
            std::unique_lock<std::mutex> lock(queue_mutex_);
            queue_cv_.wait(lock, [&] { return stop_ || !queue_.empty(); });
            if (stop_ && queue_.empty()) return;
            batch  = queue_.front();
            op_idx = batch->next_index_.fetch_add(1, std::memory_order_relaxed);
            if (op_idx + 1 >= batch->ops_.size()) {
                queue_.pop_front();
            }
            if (op_idx >= batch->ops_.size()) continue;
        }

        std::exception_ptr err;
        try {
            execute_op(batch->ops_[op_idx], scratch);
        } catch (...) {
            err = std::current_exception();
        }
        if (err) {
            std::lock_guard<std::mutex> lock(batch->mutex_);
            if (!batch->error_) batch->error_ = err;
        }
        if (batch->remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now() - batch->started_)
                                .count();
            batch->elapsed_ns_.store(static_cast<std::uint64_t>(std::max<std::int64_t>(1, ns)),
                                     std::memory_order_release);
            std::lock_guard<std::mutex> lock(batch->mutex_);
            batch->cv_.notify_all();
        }
    }
}

void NvmeColdTier::pwrite_all(const void* buf, std::size_t bytes, std::uint64_t offset) {
#ifdef __linux__
    const auto* ptr = static_cast<const std::byte*>(buf);
    std::size_t rem = bytes;
    while (rem > 0) {
        const ssize_t n = ::pwrite(fd_, ptr, rem, static_cast<off_t>(offset));
        if (n < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(sys_error("NvmeColdTier pwrite failed", path_, errno));
        }
        if (n == 0) throw std::runtime_error("NvmeColdTier pwrite returned 0");
        ptr += n;
        offset += static_cast<std::uint64_t>(n);
        rem -= static_cast<std::size_t>(n);
    }
#elif defined(_WIN32)
    const auto* ptr = static_cast<const std::byte*>(buf);
    std::size_t rem = bytes;
    HANDLE h        = static_cast<HANDLE>(handle_);
    HANDLE ev       = thread_io_event();
    while (rem > 0) {
        const DWORD chunk = static_cast<DWORD>(std::min<std::size_t>(rem, 64ULL << 20));
        OVERLAPPED ov{};
        ov.Offset     = static_cast<DWORD>(offset & 0xFFFFFFFFULL);
        ov.OffsetHigh = static_cast<DWORD>(offset >> 32);
        ov.hEvent     = ev;
        ResetEvent(ev);
        DWORD written = 0;
        if (!WriteFile(h, ptr, chunk, &written, &ov)) {
            const DWORD err = GetLastError();
            if (err != ERROR_IO_PENDING) {
                throw std::runtime_error(win_error("NvmeColdTier WriteFile failed", path_, err));
            }
            if (!GetOverlappedResult(h, &ov, &written, TRUE)) {
                throw std::runtime_error(
                    win_error("NvmeColdTier WriteFile overlapped failed", path_, GetLastError()));
            }
        }
        if (written == 0) throw std::runtime_error("NvmeColdTier WriteFile returned 0");
        ptr += written;
        offset += static_cast<std::uint64_t>(written);
        rem -= static_cast<std::size_t>(written);
    }
#else
    (void)buf;
    (void)bytes;
    (void)offset;
#endif
}

void NvmeColdTier::pread_all(void* buf, std::size_t bytes, std::uint64_t offset) {
#ifdef __linux__
    auto* ptr       = static_cast<std::byte*>(buf);
    std::size_t rem = bytes;
    while (rem > 0) {
        const ssize_t n = ::pread(fd_, ptr, rem, static_cast<off_t>(offset));
        if (n < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error(sys_error("NvmeColdTier pread failed", path_, errno));
        }
        if (n == 0) {
            std::memset(ptr, 0, rem);
            return;
        }
        ptr += n;
        offset += static_cast<std::uint64_t>(n);
        rem -= static_cast<std::size_t>(n);
    }
#elif defined(_WIN32)
    auto* ptr       = static_cast<std::byte*>(buf);
    std::size_t rem = bytes;
    HANDLE h        = static_cast<HANDLE>(handle_);
    HANDLE ev       = thread_io_event();
    while (rem > 0) {
        const DWORD chunk = static_cast<DWORD>(std::min<std::size_t>(rem, 64ULL << 20));
        OVERLAPPED ov{};
        ov.Offset     = static_cast<DWORD>(offset & 0xFFFFFFFFULL);
        ov.OffsetHigh = static_cast<DWORD>(offset >> 32);
        ov.hEvent     = ev;
        ResetEvent(ev);
        DWORD got = 0;
        if (!ReadFile(h, ptr, chunk, &got, &ov)) {
            const DWORD err = GetLastError();
            if (err == ERROR_HANDLE_EOF) {
                std::memset(ptr, 0, rem);
                return;
            }
            if (err != ERROR_IO_PENDING) {
                throw std::runtime_error(win_error("NvmeColdTier ReadFile failed", path_, err));
            }
            if (!GetOverlappedResult(h, &ov, &got, TRUE)) {
                const DWORD oerr = GetLastError();
                if (oerr == ERROR_HANDLE_EOF) {
                    std::memset(ptr, 0, rem);
                    return;
                }
                throw std::runtime_error(
                    win_error("NvmeColdTier ReadFile overlapped failed", path_, oerr));
            }
        }
        if (got == 0) {
            std::memset(ptr, 0, rem);
            return;
        }
        ptr += got;
        offset += static_cast<std::uint64_t>(got);
        rem -= static_cast<std::size_t>(got);
    }
#else
    (void)buf;
    (void)bytes;
    (void)offset;
#endif
}

void NvmeColdTier::write_impl(std::uint64_t dst_off, const void* src, std::size_t bytes,
                              std::byte* scratch) {
    if (dst_off + bytes > capacity_bytes_)
        throw std::out_of_range("NvmeColdTier write exceeds capacity");
    if (!direct_io_) {
        pwrite_all(src, bytes, dst_off);
        write_bytes_.fetch_add(bytes, std::memory_order_relaxed);
        write_ops_.fetch_add(1, std::memory_order_relaxed);
        return;
    }

    std::byte* tail_buf = scratch + kScratchBytes; // Disjoint 4 KiB tail buffer
    const auto* src_b   = static_cast<const std::byte*>(src);
    if ((dst_off & (kBlockAlign - 1)) != 0) {
        // Rare unaligned offset fallback: mutex-guarded 4K read-modify-write.
        std::lock_guard<std::mutex> lock(rmw_mutex_);
        std::uint64_t cur_off = dst_off;
        std::size_t rem       = bytes;
        while (rem > 0) {
            const std::uint64_t blk_off = cur_off & ~std::uint64_t(kBlockAlign - 1);
            const std::size_t head      = static_cast<std::size_t>(cur_off - blk_off);
            const std::size_t take      = std::min(rem, kBlockAlign - head);
            if (head > 0 || take < kBlockAlign) {
                pread_all(tail_buf, kBlockAlign, blk_off);
            }
            std::memcpy(tail_buf + head, src_b, take);
            pwrite_all(tail_buf, kBlockAlign, blk_off);
            src_b += take;
            cur_off += take;
            rem -= take;
        }
    } else if ((reinterpret_cast<std::uintptr_t>(src_b) & (kBlockAlign - 1)) == 0) {
        // 4K-aligned offset AND 4K-aligned source buffer -> 99.6%-100% ZERO-COPY O_DIRECT!
        const std::size_t aligned_main = bytes & ~(kBlockAlign - 1);
        const std::size_t tail         = bytes - aligned_main;
        if (aligned_main > 0) pwrite_all(src_b, aligned_main, dst_off);
        if (tail > 0) {
            std::memcpy(tail_buf, src_b + aligned_main, tail);
            std::memset(tail_buf + tail, 0, kBlockAlign - tail);
            pwrite_all(tail_buf, kBlockAlign, dst_off + aligned_main);
        }
    } else {
        // 4K-aligned offset, unaligned source pointer -> stage through 4 MiB aligned scratch.
        std::uint64_t cur_off = dst_off;
        std::size_t rem       = bytes;
        while (rem > 0) {
            const std::size_t take   = std::min(rem, kScratchBytes);
            const std::size_t io_len = (take + kBlockAlign - 1) & ~(kBlockAlign - 1);
            std::memcpy(scratch, src_b, take);
            if (io_len > take) std::memset(scratch + take, 0, io_len - take);
            pwrite_all(scratch, io_len, cur_off);
            src_b += take;
            cur_off += take;
            rem -= take;
        }
    }
    write_bytes_.fetch_add(bytes, std::memory_order_relaxed);
    write_ops_.fetch_add(1, std::memory_order_relaxed);
}

void NvmeColdTier::read_impl(void* dst, std::uint64_t src_off, std::size_t bytes,
                             std::byte* scratch) {
    if (src_off + bytes > capacity_bytes_)
        throw std::out_of_range("NvmeColdTier read exceeds capacity");
    if (!direct_io_) {
        pread_all(dst, bytes, src_off);
        read_bytes_.fetch_add(bytes, std::memory_order_relaxed);
        read_ops_.fetch_add(1, std::memory_order_relaxed);
        return;
    }

    std::byte* tail_buf = scratch + kScratchBytes; // Disjoint 4 KiB tail buffer
    auto* dst_b         = static_cast<std::byte*>(dst);
    if ((src_off & (kBlockAlign - 1)) == 0 &&
        (reinterpret_cast<std::uintptr_t>(dst_b) & (kBlockAlign - 1)) == 0) {
        const std::size_t aligned_main = bytes & ~(kBlockAlign - 1);
        const std::size_t tail         = bytes - aligned_main;
        if (aligned_main > 0) pread_all(dst_b, aligned_main, src_off);
        if (tail > 0) {
            pread_all(tail_buf, kBlockAlign, src_off + aligned_main);
            std::memcpy(dst_b + aligned_main, tail_buf, tail);
        }
    } else {
        std::uint64_t cur_off = src_off;
        std::size_t rem       = bytes;
        while (rem > 0) {
            const std::uint64_t blk_off = cur_off & ~std::uint64_t(kBlockAlign - 1);
            const std::size_t head      = static_cast<std::size_t>(cur_off - blk_off);
            const std::size_t take      = std::min(rem, kScratchBytes - head);
            const std::size_t io_len    = (head + take + kBlockAlign - 1) & ~(kBlockAlign - 1);
            pread_all(scratch, io_len, blk_off);
            std::memcpy(dst_b, scratch + head, take);
            dst_b += take;
            cur_off += take;
            rem -= take;
        }
    }
    read_bytes_.fetch_add(bytes, std::memory_order_relaxed);
    read_ops_.fetch_add(1, std::memory_order_relaxed);
}

void NvmeColdTier::copy_impl(std::uint64_t dst_off, std::uint64_t src_off, std::size_t bytes,
                             std::byte* scratch) {
    if (dst_off + bytes > capacity_bytes_ || src_off + bytes > capacity_bytes_)
        throw std::out_of_range("NvmeColdTier copy exceeds capacity");
    std::size_t done = 0;
    while (done < bytes) {
        const std::size_t chunk = std::min(bytes - done, kScratchBytes);
        read_impl(scratch, src_off + done, chunk, scratch);
        write_impl(dst_off + done, scratch, chunk, scratch);
        done += chunk;
    }
    copy_ops_.fetch_add(1, std::memory_order_relaxed);
}

void NvmeColdTier::clear_impl(std::uint64_t dst_off, std::size_t bytes, std::byte* scratch) {
    if (dst_off + bytes > capacity_bytes_)
        throw std::out_of_range("NvmeColdTier clear exceeds capacity");
#ifdef __linux__
    if ((dst_off & (kBlockAlign - 1)) == 0 && (bytes & (kBlockAlign - 1)) == 0) {
        if (::fallocate(fd_, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE,
                        static_cast<off_t>(dst_off), static_cast<off_t>(bytes)) == 0) {
            clear_ops_.fetch_add(1, std::memory_order_relaxed);
            return;
        }
    }
#elif defined(_WIN32)
    if ((dst_off & (kBlockAlign - 1)) == 0 && (bytes & (kBlockAlign - 1)) == 0) {
        FILE_ZERO_DATA_INFORMATION zdi{};
        zdi.FileOffset.QuadPart      = static_cast<LONGLONG>(dst_off);
        zdi.BeyondFinalZero.QuadPart = static_cast<LONGLONG>(dst_off + bytes);
        DWORD ignored                = 0;
        if (DeviceIoControl(static_cast<HANDLE>(handle_), FSCTL_SET_ZERO_DATA, &zdi, sizeof(zdi),
                            nullptr, 0, &ignored, nullptr)) {
            clear_ops_.fetch_add(1, std::memory_order_relaxed);
            return;
        }
    }
#endif
    const std::size_t zero_chunk = std::min(bytes, kScratchBytes);
    std::memset(scratch, 0, zero_chunk);
    std::size_t done = 0;
    while (done < bytes) {
        const std::size_t chunk = std::min(bytes - done, kScratchBytes);
        write_impl(dst_off + done, scratch, chunk, scratch);
        done += chunk;
    }
    clear_ops_.fetch_add(1, std::memory_order_relaxed);
}

void NvmeColdTier::execute_op(const NvmeOp& op, std::byte* scratch) {
    switch (op.kind) {
    case NvmeOp::Kind::ReadToHost:
        read_impl(op.host_ptr, op.nvme_offset, op.bytes, scratch);
        break;
    case NvmeOp::Kind::WriteFromHost:
        write_impl(op.nvme_offset, op.host_ptr, op.bytes, scratch);
        break;
    case NvmeOp::Kind::CopyNvme:
        copy_impl(op.nvme_offset, op.src_offset, op.bytes, scratch);
        break;
    case NvmeOp::Kind::ClearNvme:
        clear_impl(op.nvme_offset, op.bytes, scratch);
        break;
    }
}

} // namespace ninfer::models::context
