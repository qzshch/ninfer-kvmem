#include "core/cpu/system.h"

#ifdef _WIN32
// The Windows 10+ API level is required for the multi-group affinity APIs
// (GROUP_AFFINITY, GetLogicalProcessorInformationEx, SetThreadAffinityMask)
// and for this SDK's NTDDI_VERSION mapping of the file-API enums.
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#ifndef WINVER
#define WINVER 0x0A00
#endif
#include <windows.h>
#else
#include <hwloc.h>
#endif

#include <algorithm>
#include <cerrno>
#include <condition_variable>
#include <exception>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <system_error>
#include <tuple>
#include <utility>
#include <vector>

namespace ninfer {
namespace {

#ifdef _WIN32

int win_errno(DWORD error) {
    switch (error) {
    case ERROR_ACCESS_DENIED:
        return EACCES;
    case ERROR_INVALID_PARAMETER:
        return EINVAL;
    case ERROR_NOT_ENOUGH_MEMORY:
        return ENOMEM;
    default:
        return EIO;
    }
}

void check_win(bool ok, const char* operation) {
    if (!ok) throw std::system_error(win_errno(::GetLastError()), std::generic_category(),
                                     operation);
}

// Flat processor identity = group * 64 + bit, matching the affinity API.
// GROUP_AFFINITY carries one KAFFINITY word plus its group number.
std::vector<std::uint32_t> flat_cpus(const GROUP_AFFINITY& mask) {
    std::vector<std::uint32_t> result;
    const auto group = static_cast<std::uint32_t>(mask.Group);
    for (int bit = 0; bit < 64; ++bit)
        if (mask.Mask & (1ULL << bit))
            result.push_back(group * 64 + static_cast<std::uint32_t>(bit));
    return result;
}

bool covers(const GROUP_AFFINITY& mask, std::uint32_t cpu) {
    const DWORD group = cpu / 64;
    const int bit     = static_cast<int>(cpu % 64);
    return group == mask.Group && (mask.Mask & (1ULL << bit)) != 0;
}

#else

struct Bitmap {
    Bitmap() : value(hwloc_bitmap_alloc()) {
        if (!value) throw std::bad_alloc();
    }

    ~Bitmap() { hwloc_bitmap_free(value); }

    Bitmap(const Bitmap&)            = delete;
    Bitmap& operator=(const Bitmap&) = delete;
    hwloc_bitmap_t value;
};

void check(int result, const char* operation) {
    if (result < 0) throw std::system_error(errno, std::generic_category(), operation);
}

CpuAffinity cpu_list(hwloc_const_bitmap_t bitmap) {
    CpuAffinity result;
    int cpu;
    hwloc_bitmap_foreach_begin(cpu, bitmap) { result.push_back(cpu); }
    hwloc_bitmap_foreach_end();
    return result;
}

bool data_cache(hwloc_obj_type_t type) {
    return type == HWLOC_OBJ_L1CACHE || type == HWLOC_OBJ_L2CACHE || type == HWLOC_OBJ_L3CACHE ||
           type == HWLOC_OBJ_L4CACHE || type == HWLOC_OBJ_L5CACHE;
}

#endif
} // namespace

#ifdef _WIN32

// GetLogicalProcessorInformationEx(RelationAll) replaces hwloc's topology walk:
// RelationProcessorCore elements are cores, RelationCache elements are the cache
// hierarchy (instruction caches excluded, as by data_cache()).

struct CpuTopology::Impl {
    CpuTopologyInfo info;
};

CpuTopology::CpuTopology() : impl_(std::make_unique<Impl>()) {
    auto& info = impl_->info;

    // ReturnedLength is in/out: it must carry the buffer size on input, and a
    // short buffer reports the required size through it. Records are variable
    // length, so the walk below advances by each element's Size.
    std::vector<std::byte> storage;
    DWORD returned = 0;
    for (;;) {
        returned = static_cast<DWORD>(storage.size());
        if (::GetLogicalProcessorInformationEx(
                RelationAll,
                reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(storage.data()),
                &returned))
            break;
        if (::GetLastError() != ERROR_INSUFFICIENT_BUFFER)
            check_win(false, "discover CPU topology");
        storage.resize(returned);
    }
    auto* element       = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(storage.data());
    const std::byte* end = storage.data() + returned;

    // The process's allowed processor set limits the snapshot. This SDK's
    // GetProcessAffinityMask hands both masks out as pointer-sized words.
    DWORD_PTR allowed_mask = 0;
    DWORD_PTR system_mask  = 0;
    if (!::GetProcessAffinityMask(::GetCurrentProcess(), &allowed_mask, &system_mask))
        check_win(false, "read CPU affinity");
    GROUP_AFFINITY allowed{};
    allowed.Mask  = static_cast<KAFFINITY>(allowed_mask);
    allowed.Group = 0;

    // This SDK's RELATIONSHIP layout has no physical-core membership (the
    // PROCESSOR_RELATIONSHIP union is efficiency flags only), so every logical
    // processor is reported as its own core, matching what GetLogicalProcessorInformation
    // yields on the same OS generation.
    struct RawCache {
        std::uint32_t level;
        std::uint64_t bytes;
        std::uint32_t line_bytes;
        GROUP_AFFINITY mask;
    };
    std::vector<RawCache> raw_caches;
    for (auto* it = element; reinterpret_cast<const std::byte*>(it) < end;
         it      = reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(
             reinterpret_cast<std::byte*>(it) + it->Size)) {
        if (it->Relationship != RelationCache) continue;
        const auto& cache = it->Cache;
        if (cache.Type == CacheInstruction) continue; // instruction caches only
        raw_caches.push_back({cache.Level, cache.CacheSize, cache.LineSize,
                              {.Mask = cache.GroupMask.Mask, .Group = cache.GroupMask.Group}});
    }

    // Lowest level first, so the first cache covering a processor is the closest
    // one, as in hwloc's parent walk from the PU.
    std::stable_sort(raw_caches.begin(), raw_caches.end(),
                     [](const auto& a, const auto& b) { return a.level < b.level; });

    std::vector<std::uint32_t> logical = flat_cpus(allowed);
    if (logical.empty()) throw std::runtime_error("no available CPUs");

    std::map<std::size_t, std::uint32_t> raw_to_id;
    for (std::size_t i = 0; i < raw_caches.size(); ++i) {
        raw_to_id[i] = static_cast<std::uint32_t>(info.caches.size());
        info.caches.push_back({static_cast<std::uint32_t>(i), raw_caches[i].level,
                               raw_caches[i].bytes, raw_caches[i].line_bytes});
    }

    for (std::size_t i = 0; i < logical.size(); ++i) {
        const auto cpu = logical[i];
        CpuProcessor processor{.cpu = cpu, .core = static_cast<std::uint32_t>(i)};
        for (std::size_t c = 0; c < raw_caches.size(); ++c)
            if (covers(raw_caches[c].mask, cpu)) {
                processor.cache = raw_to_id[c];
                break;
            }
        info.processors.push_back(processor);
    }
}

#else

struct CpuTopology::Impl {
    hwloc_topology_t topology = nullptr;
    CpuTopologyInfo info;

    ~Impl() {
        if (topology) hwloc_topology_destroy(topology);
    }
};

CpuTopology::CpuTopology() : impl_(std::make_unique<Impl>()) {
    auto& state = *impl_;
    check(hwloc_topology_init(&state.topology), "initialize CPU topology");
    check(hwloc_topology_set_flags(state.topology, HWLOC_TOPOLOGY_FLAG_DONT_CHANGE_BINDING),
          "configure CPU topology");
    check(hwloc_topology_set_io_types_filter(state.topology, HWLOC_TYPE_FILTER_KEEP_NONE),
          "disable CPU topology I/O discovery");
    check(hwloc_topology_load(state.topology), "discover CPU topology");
    Bitmap allowed;
    check(hwloc_get_cpubind(state.topology, allowed.value, HWLOC_CPUBIND_THREAD),
          "read CPU affinity");
    hwloc_bitmap_and(allowed.value, allowed.value,
                     hwloc_topology_get_allowed_cpuset(state.topology));
    std::map<hwloc_obj_t, std::uint32_t> caches;
    hwloc_obj_t pu = nullptr;
    while ((pu = hwloc_get_next_obj_by_type(state.topology, HWLOC_OBJ_PU, pu))) {
        if (!hwloc_bitmap_isset(allowed.value, pu->os_index)) continue;
        CpuProcessor processor{.cpu = pu->os_index};
        hwloc_obj_t cache = nullptr;
        for (auto parent = pu->parent; parent; parent = parent->parent) {
            if (parent->type == HWLOC_OBJ_CORE) processor.core = parent->logical_index;
            if (data_cache(parent->type)) cache = parent;
        }
        if (cache) {
            const auto [it, inserted] = caches.emplace(cache, state.info.caches.size());
            processor.cache           = it->second;
            if (inserted) {
                state.info.caches.push_back({it->second, cache->attr->cache.depth,
                                             cache->attr->cache.size, cache->attr->cache.linesize});
            }
        }
        state.info.processors.push_back(processor);
    }
    if (state.info.processors.empty()) throw std::runtime_error("no available CPUs");
}

#endif

CpuTopology::~CpuTopology() = default;

const CpuTopologyInfo& CpuTopology::info() const noexcept { return impl_->info; }

#ifdef _WIN32

CpuAffinity current_thread_affinity(const CpuTopology&) {
    // Windows exposes no thread-affinity readback; the process-allowed set is
    // the widest set this thread may use, which is what callers need.
    DWORD_PTR mask        = 0;
    DWORD_PTR system_mask = 0;
    if (!::GetProcessAffinityMask(::GetCurrentProcess(), &mask, &system_mask))
        check_win(false, "read CPU affinity");
    GROUP_AFFINITY affinity{};
    affinity.Mask  = static_cast<KAFFINITY>(mask);
    affinity.Group = 0;
    return flat_cpus(affinity);
}

#else

CpuAffinity current_thread_affinity(const CpuTopology& topology) {
    Bitmap bitmap;
    check(hwloc_get_cpubind(topology.impl_->topology, bitmap.value, HWLOC_CPUBIND_THREAD),
          "read CPU affinity");
    return cpu_list(bitmap.value);
}

#endif

void validate_cpu_affinity(const CpuTopologyInfo& topology, std::span<const std::uint32_t> cpus) {
    if (cpus.empty()) throw std::invalid_argument("CPU affinity must not be empty");
    std::set<std::uint32_t> seen;
    for (const auto cpu : cpus) {
        const auto found = std::find_if(topology.processors.begin(), topology.processors.end(),
                                        [=](const auto& p) { return p.cpu == cpu; });
        if (found == topology.processors.end() || !seen.insert(cpu).second)
            throw std::invalid_argument("CPU affinity is unavailable or duplicated");
    }
}

#ifdef _WIN32

void bind_current_thread(const CpuTopology& topology, std::span<const std::uint32_t> cpus) {
    validate_cpu_affinity(topology.info(), cpus);
    DWORD mask = 0;
    for (const auto cpu : cpus) {
        if (cpu >= 32)
            throw std::invalid_argument("CPU affinity exceeds single-group DWORD support");
        mask |= static_cast<DWORD>(1ULL << (cpu % 64));
    }
    if (!::SetThreadAffinityMask(::GetCurrentThread(), mask))
        throw std::system_error(win_errno(::GetLastError()), std::generic_category(),
                                "bind CPU thread");
    // Windows exposes no thread-affinity readback; verify the request against
    // the process-allowed set instead.
    DWORD_PTR allowed_mask = 0;
    DWORD_PTR system_mask  = 0;
    if (!::GetProcessAffinityMask(::GetCurrentProcess(), &allowed_mask, &system_mask))
        throw std::system_error(win_errno(::GetLastError()), std::generic_category(),
                                "verify CPU affinity");
    if ((mask & static_cast<DWORD>(allowed_mask)) != mask)
        throw std::runtime_error("CPU affinity did not match the requested set");
}

#else

void bind_current_thread(const CpuTopology& topology, std::span<const std::uint32_t> cpus) {
    validate_cpu_affinity(topology.info(), cpus);
    Bitmap requested;
    for (const auto cpu : cpus) hwloc_bitmap_set(requested.value, cpu);
    check(hwloc_set_cpubind(topology.impl_->topology, requested.value,
                            HWLOC_CPUBIND_THREAD | HWLOC_CPUBIND_STRICT),
          "bind CPU thread");
    Bitmap actual;
    check(hwloc_get_cpubind(topology.impl_->topology, actual.value, HWLOC_CPUBIND_THREAD),
          "verify CPU affinity");
    if (!hwloc_bitmap_isequal(actual.value, requested.value))
        throw std::runtime_error("CPU affinity did not match the requested set");
}

#endif

CpuAffinity cpu_worker_order(const CpuTopologyInfo& topology, bool use_smt) {
    auto processors = topology.processors;
    std::sort(processors.begin(), processors.end(), [](const auto& a, const auto& b) {
        return std::tie(a.cache, a.core, a.cpu) < std::tie(b.cache, b.core, b.cpu);
    });
    CpuAffinity result, siblings;
    std::set<std::uint32_t> cores;
    for (const auto& p : processors) {
        if (!p.core || cores.insert(*p.core).second)
            result.push_back(p.cpu);
        else
            siblings.push_back(p.cpu);
    }
    if (use_smt) result.insert(result.end(), siblings.begin(), siblings.end());
    return result;
}

CpuTeamPlan plan_cpu_team(const CpuTopologyInfo& topology, std::uint32_t workers, bool use_smt) {
    auto cpus = cpu_worker_order(topology, use_smt);
    if (workers == 0 || workers > cpus.size())
        throw std::invalid_argument("CPU team size exceeds the selected processors");
    cpus.resize(workers);
    return {std::move(cpus)};
}

std::vector<std::thread> cpu_detail::start_workers(std::uint32_t count,
                                                   std::function<void(std::uint32_t)> initialize,
                                                   WorkerBody body, void* argument) {
    if (count == 0 || !initialize || !body)
        throw std::invalid_argument("invalid CPU worker startup");

    struct Startup {
        std::mutex mutex;
        std::condition_variable changed;
        std::uint32_t ready                                   = 0;
        enum class Decision { Pending, Run, Cancel } decision = Decision::Pending;
        std::exception_ptr error;
        std::function<void(std::uint32_t)> initialize;
    };

    auto startup        = std::make_shared<Startup>();
    startup->initialize = std::move(initialize);
    std::vector<std::thread> threads;
    threads.reserve(count);
    try {
        for (std::uint32_t rank = 0; rank < count; ++rank) {
            threads.emplace_back([startup, body, argument, rank]() mutable {
                std::exception_ptr error;
                try {
                    startup->initialize(rank);
                } catch (...) { error = std::current_exception(); }
                bool run;
                {
                    std::unique_lock lock(startup->mutex);
                    if (error && !startup->error) startup->error = error;
                    ++startup->ready;
                    startup->changed.notify_all();
                    startup->changed.wait(
                        lock, [&] { return startup->decision != Startup::Decision::Pending; });
                    run = startup->decision == Startup::Decision::Run;
                }
                startup.reset();
                if (run) body(argument, rank);
            });
        }
        {
            std::unique_lock lock(startup->mutex);
            startup->changed.wait(lock, [&] { return startup->ready == count; });
            if (startup->error) std::rethrow_exception(startup->error);
            startup->decision = Startup::Decision::Run;
        }
        startup->changed.notify_all();
    } catch (...) {
        {
            std::lock_guard lock(startup->mutex);
            startup->decision = Startup::Decision::Cancel;
        }
        startup->changed.notify_all();
        join_workers(threads);
        throw;
    }
    return threads;
}

void cpu_detail::join_workers(std::span<std::thread> workers) noexcept {
    for (auto& worker : workers)
        if (worker.joinable()) worker.join();
}

} // namespace ninfer
