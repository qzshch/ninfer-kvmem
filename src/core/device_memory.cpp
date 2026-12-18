#include "core/device.h"
#include "core/platform.h"

#include <algorithm>
#include <fstream>
#include <optional>
#include <string>

#ifdef _WIN32
#    define WIN32_LEAN_AND_MEAN
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#endif

namespace ninfer {
namespace {
void read_system_memory(DeviceMemorySnapshot& snapshot) {
#ifdef _WIN32
    // Windows has no /proc/meminfo; GlobalMemoryStatusEx reports the quantities the
    // planner consumes. ullAvailPageFile is commit headroom -- the commit limit is
    // physical RAM plus the pagefile, and this is what is left of it after every
    // process's charge -- not the size of the pagefile on disk. It is a hard ceiling
    // on pinned Host arenas, and under WDDM it is charged by device allocations too,
    // so a host gate keyed on ullAvailPhys alone can wave a 46 GiB footprint through
    // while 32 GiB of physical memory still reads as free.
    MEMORYSTATUSEX status{};
    status.dwLength = static_cast<DWORD>(sizeof(status));
    if (!GlobalMemoryStatusEx(&status))
        throw std::runtime_error("cannot read system memory availability");
    snapshot.system_total_bytes             = status.ullTotalPhys;
    snapshot.system_available_bytes         = status.ullAvailPhys;
    snapshot.system_commit_available_bytes  = status.ullAvailPageFile;
#else
    std::ifstream input("/proc/meminfo");
    std::string key, rest;
    std::uint64_t kib;
    std::optional<std::uint64_t> commit_limit, committed;
    while (input >> key >> kib) {
        std::getline(input, rest);
        if (key == "MemAvailable:") snapshot.system_available_bytes = kib * 1024;
        if (key == "MemTotal:") snapshot.system_total_bytes = kib * 1024;
        // The commit pair is listed below MemTotal, so the scan cannot stop as soon as
        // the physical figures arrive; a kernel without commit accounting omits them,
        // which leaves the commit figure at zero (unknown) rather than at zero free.
        if (key == "CommitLimit:") commit_limit = kib * 1024;
        if (key == "Committed_AS:") committed = kib * 1024;
    }
    if (!snapshot.system_available_bytes || !snapshot.system_total_bytes)
        throw std::runtime_error("cannot read system memory availability");
    if (commit_limit && committed && *commit_limit >= *committed)
        snapshot.system_commit_available_bytes = *commit_limit - *committed;
#endif
}
} // namespace

DeviceMemorySnapshot device_memory_snapshot(Device device) {
    CudaDeviceScope scope(device);
    DeviceMemorySnapshot snapshot;
    CUDA_CHECK(cudaMemGetInfo(&snapshot.cuda_free_bytes, &snapshot.total_bytes));
    read_system_memory(snapshot);
    snapshot.shared_physical_memory = NINFER_SHARED_PHYSICAL_MEMORY != 0;
    return snapshot;
}

std::int64_t device_memory_growth(DeviceMemorySnapshot before, DeviceMemorySnapshot after) {
    return static_cast<std::int64_t>(before.available_bytes()) -
           static_cast<std::int64_t>(after.available_bytes());
}

} // namespace ninfer
