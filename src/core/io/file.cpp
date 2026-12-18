#include "core/io/file.h"

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cstdlib>
#include <limits>
#include <memory>
#include <stdexcept>
#include <system_error>
#include <utility>

#ifdef _WIN32

#include <windows.h>

namespace {

int win_errno(DWORD error) {
    switch (error) {
    case ERROR_FILE_NOT_FOUND:
    case ERROR_PATH_NOT_FOUND:
        return ENOENT;
    case ERROR_ACCESS_DENIED:
        return EACCES;
    case ERROR_INVALID_PARAMETER:
    case ERROR_INVALID_FLAGS:
        return EINVAL;
    case 1140L: // ERROR_INSUFFICIENT_DISK_SPACE (absent from this SDK's winerror.h)
        return ENOSPC;
    default:
        return EIO;
    }
}

HANDLE descriptor(std::intptr_t descriptor) { return reinterpret_cast<HANDLE>(descriptor); }

} // namespace

#else

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {

} // namespace

#endif

namespace ninfer::io {
namespace {

[[noreturn]] void fail(const std::filesystem::path& path, const char* operation,
                       int error) {
    throw std::system_error(error, std::generic_category(), path.string() + ": " + operation);
}

// Offsets are 64-bit on every supported target. MSVC's off_t is a 32-bit long,
// while the Windows read paths below carry the full 64-bit offset in
// OVERLAPPED, so validating against off_t would reject every artifact offset
// past 2 GiB on Windows without changing what is actually read.
std::int64_t position(std::uint64_t value) {
    if (value > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))
        throw std::invalid_argument("file offset exceeds off_t");
    return static_cast<std::int64_t>(value);
}

} // namespace

ReadOnlyFile::ReadOnlyFile(const std::filesystem::path& path, ReadMode mode) : path_(path) {
    if (mode != ReadMode::Buffered && mode != ReadMode::Direct)
        throw std::invalid_argument("invalid file read mode");
#ifdef _WIN32
    const DWORD attributes = ::GetFileAttributesW(path.c_str());
    if (attributes == INVALID_FILE_ATTRIBUTES)
        fail(path, "open", win_errno(::GetLastError()));
    if (attributes & FILE_ATTRIBUTE_DIRECTORY)
        fail(path, "expected regular file", EISDIR);
    const DWORD flags = mode == ReadMode::Direct
                            ? FILE_FLAG_NO_BUFFERING
                            : (FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN);
    const HANDLE handle =
        ::CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                      flags, nullptr);
    if (handle == INVALID_HANDLE_VALUE)
        fail(path, "open", win_errno(::GetLastError()));
    view_.descriptor = reinterpret_cast<std::intptr_t>(handle);
    view_.mode = mode;
    try {
        LARGE_INTEGER size{};
        if (!::GetFileSizeEx(handle, &size))
            fail(path, "file size", win_errno(::GetLastError()));
        view_.bytes = static_cast<std::uint64_t>(size.QuadPart);
        if (mode == ReadMode::Direct) {
            // FILE_FLAG_NO_BUFFERING enforces sector-aligned offsets, addresses and
            // lengths. The engine's 4 KiB read unit is a multiple of every NTFS/ReFS
            // sector size and matches the production Windows port's contract.
            view_.memory_alignment = 4096;
            view_.offset_alignment = 4096;
        }
    } catch (...) {
        ::CloseHandle(handle);
        view_.descriptor = -1;
        throw;
    }
#else
    view_.descriptor =
        ::open(path.c_str(), O_RDONLY | O_CLOEXEC | (mode == ReadMode::Direct ? O_DIRECT : 0));
    if (view_.descriptor < 0) fail(path, "open", errno);
    view_.mode = mode;
    try {
        struct stat status {};

        if (::fstat(view_.descriptor, &status)) fail(path, "fstat", errno);
        if (status.st_size < 0 || !S_ISREG(status.st_mode))
            fail(path, "expected regular file", EINVAL);
        view_.bytes = static_cast<std::uint64_t>(status.st_size);
        if (mode == ReadMode::Direct) {
            struct statx alignment {};

            const bool reported = ::statx(view_.descriptor, "", AT_EMPTY_PATH | AT_STATX_DONT_SYNC,
                                          STATX_DIOALIGN, &alignment) == 0 &&
                                  (alignment.stx_mask & STATX_DIOALIGN);
            view_.memory_alignment = reported ? alignment.stx_dio_mem_align : 4096;
            view_.offset_alignment = reported ? alignment.stx_dio_offset_align : 4096;
            if (!std::has_single_bit(view_.memory_alignment) ||
                !std::has_single_bit(view_.offset_alignment))
                fail(path, "unsupported direct I/O alignment", EOPNOTSUPP);
            if (!reported && view_.bytes) {
                // Local filesystems without DIOALIGN use the engine's 4 KiB read unit.
                std::unique_ptr<void, decltype(&std::free)> probe(std::aligned_alloc(4096, 4096),
                                                                  &std::free);
                if (!probe) throw std::bad_alloc();
                (void)read_direct(0, {static_cast<std::byte*>(probe.get()), 4096});
            }
        }
    } catch (...) {
        ::close(view_.descriptor);
        view_.descriptor = -1;
        throw;
    }
#endif
}

ReadOnlyFile::~ReadOnlyFile() {
#ifdef _WIN32
    if (view_.descriptor >= 0) ::CloseHandle(descriptor(view_.descriptor));
#else
    if (view_.descriptor >= 0) ::close(view_.descriptor);
#endif
}

ReadOnlyFile::ReadOnlyFile(ReadOnlyFile&& other) noexcept
    : path_(std::move(other.path_)), view_(std::exchange(other.view_, {})) {}

ReadOnlyFile& ReadOnlyFile::operator=(ReadOnlyFile&& other) noexcept {
    if (this != &other) {
#ifdef _WIN32
        if (view_.descriptor >= 0) ::CloseHandle(descriptor(view_.descriptor));
#else
        if (view_.descriptor >= 0) ::close(view_.descriptor);
#endif
        path_ = std::move(other.path_);
        view_ = std::exchange(other.view_, {});
    }
    return *this;
}

void ReadOnlyFile::read_exact(std::uint64_t offset, std::span<std::byte> destination) const {
    if (view_.mode != ReadMode::Buffered || view_.descriptor < 0)
        throw std::invalid_argument("read_exact requires a buffered file");
    if (offset > view_.bytes || destination.size() > view_.bytes - offset)
        fail(path_, "read exceeds file length", ENODATA);
#ifdef _WIN32
    const HANDLE handle = descriptor(view_.descriptor);
    while (!destination.empty()) {
        const auto count = std::min<std::size_t>(destination.size(), 64ULL * 1024 * 1024);
        // Positioned read on a synchronous handle: the system uses the offset
        // members of the OVERLAPPED structure and ignores its event member.
        OVERLAPPED overlapped{};
        overlapped.Offset      = static_cast<DWORD>(offset & 0xFFFFFFFFu);
        overlapped.OffsetHigh  = static_cast<DWORD>(offset >> 32);
        DWORD read             = 0;
        if (!::ReadFile(handle, destination.data(), static_cast<DWORD>(count), &read,
                        &overlapped))
            fail(path_, "read", win_errno(::GetLastError()));
        if (!read) fail(path_, "unexpected EOF", ENODATA);
        offset += read;
        destination = destination.subspan(static_cast<std::size_t>(read));
    }
#else
    while (!destination.empty()) {
        const auto count = std::min<std::size_t>(destination.size(), 64ULL * 1024 * 1024);
        const auto n     = ::pread(view_.descriptor, destination.data(), count, position(offset));
        if (n < 0) {
            if (errno == EINTR) continue;
            fail(path_, "pread", errno);
        }
        if (!n) fail(path_, "unexpected EOF", ENODATA);
        offset += static_cast<std::uint64_t>(n);
        destination = destination.subspan(static_cast<std::size_t>(n));
    }
#endif
}

void validate_direct_read(FileView file, std::uint64_t offset, std::span<std::byte> destination) {
    if (file.descriptor < 0 || file.mode != ReadMode::Direct ||
        !std::has_single_bit(file.memory_alignment) ||
        !std::has_single_bit(file.offset_alignment) || offset % file.offset_alignment ||
        destination.size() % file.offset_alignment ||
        (!destination.empty() &&
         (!destination.data() ||
          reinterpret_cast<std::uintptr_t>(destination.data()) % file.memory_alignment)) ||
        destination.size() > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()))
        throw std::invalid_argument("invalid direct read range or alignment");
    (void)position(offset);
}

std::size_t ReadOnlyFile::read_direct(std::uint64_t offset,
                                      std::span<std::byte> destination) const {
    validate_direct_read(view_, offset, destination);
    if (destination.empty()) return 0;
#ifdef _WIN32
    const HANDLE handle = descriptor(view_.descriptor);
    OVERLAPPED overlapped{};
    overlapped.Offset      = static_cast<DWORD>(offset & 0xFFFFFFFFu);
    overlapped.OffsetHigh  = static_cast<DWORD>(offset >> 32);
    DWORD read             = 0;
    if (!::ReadFile(handle, destination.data(), static_cast<DWORD>(destination.size()), &read,
                    &overlapped))
        fail(path_, "direct read", win_errno(::GetLastError()));
    return read;
#else
    ssize_t n;
    do {
        n = ::pread(view_.descriptor, destination.data(), destination.size(), position(offset));
    } while (n < 0 && errno == EINTR);
    if (n < 0) fail(path_, "direct pread", errno);
    return static_cast<std::size_t>(n);
#endif
}

DirectReadWindow direct_read_window(FileView file, std::uint64_t offset, std::size_t bytes) {
    if (file.descriptor < 0 || file.mode != ReadMode::Direct || !bytes ||
        !std::has_single_bit(file.offset_alignment) || offset > file.bytes ||
        bytes > file.bytes - offset)
        throw std::invalid_argument("invalid direct read window");
    const auto alignment = file.offset_alignment;
    const auto prefix    = offset % alignment;
    if (bytes > std::numeric_limits<std::size_t>::max() - prefix - (alignment - 1))
        throw std::overflow_error("direct read window size overflow");
    const auto required = bytes + prefix;
    const auto count    = (required + alignment - 1) / alignment * alignment;
    (void)position(offset - prefix);
    return {offset - prefix, count, prefix, required};
}

} // namespace ninfer::io
