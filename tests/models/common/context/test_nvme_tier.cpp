#include "core/buffer.h"
#include "core/device.h"
#include "core/transfer.h"
#include "models/common/context/nvme_tier.h"
#include "models/common/context/storage.h"
#include "models/common/context/transfer.h"
#include "models/qwen4/state/kv_cache.h"
#include "models/qwen4/state/qsa_kvmem.h"

#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
using namespace ninfer;
namespace ctx = models::context;
namespace q4  = models::qwen4;

void require(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(std::string("FAIL: ") + msg);
}

std::uint8_t byte_at(std::uint32_t rec, std::size_t off) {
    return static_cast<std::uint8_t>((rec * 53u + (off & 0xFFu) * 11u + (off >> 8) * 7u + 3u) &
                                     0xFFu);
}

void test_nvme_standalone() {
    const std::string path      = "/var/lib/ninfer-kv-cache/.unit-test-nvme.bin";
    constexpr std::size_t kCap  = 128ULL << 20;
    constexpr std::size_t kRec  = 526336; // Exact Qwen4 MainKv 514 KiB record (2 KiB non-4K tail!)
    constexpr std::size_t kStr  = 528384; // 4K-aligned slot stride (129 * 4096)
    constexpr std::uint32_t kN  = 64;     // 32 MiB

    {
        ctx::NvmeColdTier nvme(path, kCap, 4);
        require(nvme.direct_io(), "expected O_DIRECT on WSL ext4 /var/lib/ninfer-kv-cache");

        HostBuffer src(kN * kStr, 4096);
        HostBuffer dst(kN * kStr, 4096);
        std::memset(dst.data(), 0xCC, dst.size());
        auto* sb = static_cast<std::uint8_t*>(src.data());
        for (std::uint32_t r = 0; r < kN; ++r) {
            for (std::size_t i = 0; i < kRec; ++i) sb[r * kStr + i] = byte_at(r, i);
        }

        // 1. 4-thread parallel write of 64 x 514 KiB records
        std::vector<ctx::NvmeOp> wops;
        wops.reserve(kN);
        for (std::uint32_t r = 0; r < kN; ++r) {
            wops.push_back(
                {ctx::NvmeOp::Kind::WriteFromHost, r * kStr, 0, sb + r * kStr, kRec});
        }
        auto wh = nvme.submit_batch(std::move(wops));
        wh->wait();
        require(wh->ready(), "write handle must be ready after wait");

        // 2. 4-thread parallel read back
        auto* db = static_cast<std::uint8_t*>(dst.data());
        std::vector<ctx::NvmeOp> rops;
        rops.reserve(kN);
        for (std::uint32_t r = 0; r < kN; ++r) {
            rops.push_back({ctx::NvmeOp::Kind::ReadToHost, r * kStr, 0, db + r * kStr, kRec});
        }
        auto rh = nvme.submit_batch(std::move(rops));
        rh->wait();
        for (std::uint32_t r = 0; r < kN; ++r) {
            for (std::size_t i = 0; i < kRec; ++i) {
                if (db[r * kStr + i] != byte_at(r, i)) {
                    throw std::runtime_error("NVMe read mismatch at rec=" + std::to_string(r) +
                                             " i=" + std::to_string(i));
                }
            }
        }

        // 3. NVMe->NVMe copy with 2 KiB non-4K tail
        const std::uint64_t copy_dst = (kN + 4) * kStr;
        nvme.copy_sync(copy_dst, 7 * kStr, kRec);
        HostBuffer one(kStr, 4096);
        nvme.read_sync(one.data(), copy_dst, kRec);
        const auto* ob = static_cast<const std::uint8_t*>(one.data());
        for (std::size_t i = 0; i < kRec; ++i) {
            require(ob[i] == byte_at(7, i), "NVMe copy_sync mismatch");
        }

        // 4. Clear sync
        nvme.clear_sync(copy_dst, kRec);
        std::memset(one.data(), 0x55, kRec);
        nvme.read_sync(one.data(), copy_dst, kRec);
        for (std::size_t i = 0; i < kRec; ++i) {
            require(ob[i] == 0, "NVMe clear_sync must zero bytes");
        }

        // 5. Unaligned RMW fallback
        const std::uint64_t rmw_base = (kN + 10) * kStr;
        std::vector<std::uint8_t> guard(16384, 0xA5);
        nvme.write_sync(rmw_base, guard.data(), guard.size());
        std::vector<std::uint8_t> patch(5000);
        for (std::size_t i = 0; i < patch.size(); ++i) patch[i] = static_cast<std::uint8_t>(i * 3 + 1);
        nvme.write_sync(rmw_base + 512, patch.data(), patch.size());
        std::vector<std::uint8_t> check(16384, 0);
        nvme.read_sync(check.data(), rmw_base, check.size());
        for (std::size_t i = 0; i < 512; ++i) require(check[i] == 0xA5, "RMW prefix corrupted");
        for (std::size_t i = 0; i < patch.size(); ++i)
            require(check[512 + i] == patch[i], "RMW payload mismatch");
        for (std::size_t i = 512 + patch.size(); i < check.size(); ++i)
            require(check[i] == 0xA5, "RMW suffix corrupted");

        const double w_mbs = (double(kN) * kRec) / (double(wh->elapsed_ns()) * 1e-3);
        const double r_mbs = (double(kN) * kRec) / (double(rh->elapsed_ns()) * 1e-3);
        std::cout << "PASS test_nvme_standalone (direct_io=" << nvme.direct_io()
                  << ", write=" << w_mbs << " MB/s, read=" << r_mbs << " MB/s)\n";
    }
    require(!std::filesystem::exists(path), "NvmeColdTier destructor must unlink backing file");
}

void test_nvme_context_migration(DeviceContext& device) {
    const std::string path       = "/var/lib/ninfer-kv-cache/.unit-test-ctx.bin";
    constexpr std::uint32_t kLay = 4;
    constexpr std::uint32_t kPg  = 32;
    q4::QsaConfig qcfg{24, 2, 256, 4, 128, 4, 512, 1e7F, 1, 64, {11, 11, 10}, true};

    LayoutBuilder b;
    const auto layout = q4::plan_qsa_cache(b, qcfg, kLay, kPg * 64, 2,
                                           KvCacheStorage::Fp8KeyNvfp4Value, /*split=*/true);
    const std::size_t rec_bytes  = layout.record_bytes;
    const std::size_t rec_stride = (rec_bytes + 4095u) & ~std::size_t(4095u);
    const std::size_t idx_bytes  = layout.indexer_pages.page_bytes;
    const std::size_t idx_stride = (idx_bytes + 4095u) & ~std::size_t(4095u);
    const std::size_t state_sz   = 256 * 1024;

    DeviceBuffer tables_buf(device.device(), b.finish());
    DeviceBuffer dev_arena(device.device(), 4ULL << 20);
    q4::QsaKvMem kvmem(device, layout, 8 * layout.pages.page_bytes, kPg * rec_bytes);
    q4::QsaCache cache(kvmem.hot_vram(), dev_arena.span(), tables_buf.span(), layout);
    kvmem.bind_tables(cache.kv_tables());

    ctx::NvmeColdTier nvme(path, 64ULL << 20, 4);
    const std::array<ctx::ContextTableStorage, 2> pools{{
        {0u, &cache.kv_tables()},
        {1u, &cache.indexer_tables()},
    }};
    ctx::ContextStorage storage(dev_arena.span(), MemorySpan{}, pools, 0, &kvmem, &nvme);
    ctx::ContextMigration migration(device, storage); // Uses transfer_view() -> async NVMe!

    // Populate VRAM State (offset 0, 256 KiB), VRAM Indexer (offset 512 KiB, idx_bytes),
    // and 16 QsaKvMem records in host_backing_ (with record 3 dirty in VRAM!).
    std::vector<std::uint8_t> state_orig(state_sz), idx_orig(idx_bytes);
    for (std::size_t i = 0; i < state_sz; ++i) state_orig[i] = byte_at(100, i);
    for (std::size_t i = 0; i < idx_bytes; ++i) idx_orig[i] = byte_at(200, i);
    CUDA_CHECK(cudaMemcpy(dev_arena.data(), state_orig.data(), state_sz, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(static_cast<std::byte*>(dev_arena.data()) + 512 * 1024, idx_orig.data(),
                          idx_bytes, cudaMemcpyHostToDevice));

    constexpr std::uint32_t kCount = 16;
    auto* kv_base                  = static_cast<std::uint8_t*>(kvmem.host_backing().data);
    for (std::uint32_t p = 0; p < kCount; ++p) {
        for (std::size_t i = 0; i < rec_bytes; ++i) kv_base[p * rec_bytes + i] = byte_at(p, i);
    }

    // Evict State + Indexer + 16 MainKv records to NVMe L3 asynchronously!
    ctx::ContextActions evict;
    const std::int64_t nvme_state_off = 0;
    const std::int64_t nvme_idx_off   = state_sz;
    const std::int64_t nvme_kv_base   = 1024 * 1024;
    evict.operations.push_back(ctx::RecordCopy{
        .source      = {ctx::ContextMemory::Device, 0, state_sz},
        .destination = {ctx::ContextMemory::Host, nvme_state_off, state_sz},
        .resource    = {},
        .image_count = 1});
    evict.operations.push_back(ctx::RecordCopy{
        .source      = {ctx::ContextMemory::Device, 512 * 1024, idx_bytes},
        .destination = {ctx::ContextMemory::Host, nvme_idx_off, idx_bytes},
        .resource    = {runtime::KvPoolId{1}},
        .page_groups = 1});
    for (std::uint32_t p = 0; p < kCount; ++p) {
        evict.operations.push_back(ctx::RecordCopy{
            .source      = {ctx::ContextMemory::Device, static_cast<std::int64_t>(p * rec_bytes),
                            rec_bytes},
            .destination = {ctx::ContextMemory::Host,
                            nvme_kv_base + static_cast<std::int64_t>(p * rec_stride), rec_bytes},
            .resource    = {runtime::KvPoolId{0}},
            .page_groups = 1});
    }
    migration.submit(evict);
    while (!migration.ready()) std::this_thread::yield();
    const auto evict_obs = migration.observations();
    require(evict_obs.size() == 3, "expected 3 transfer observation segments on evict");
    migration.finish();

    // Clobber VRAM + KvMem host backing completely!
    CUDA_CHECK(cudaMemset(dev_arena.data(), 0xEE, 1024 * 1024));
    std::memset(kv_base, 0xDD, kCount * rec_bytes);

    // Restore State + Indexer + 16 MainKv records from NVMe L3 asynchronously!
    ctx::ContextActions restore;
    restore.operations.push_back(ctx::RecordCopy{
        .source      = {ctx::ContextMemory::Host, nvme_state_off, state_sz},
        .destination = {ctx::ContextMemory::Device, 0, state_sz},
        .resource    = {},
        .image_count = 1});
    restore.operations.push_back(ctx::RecordCopy{
        .source      = {ctx::ContextMemory::Host, nvme_idx_off, idx_bytes},
        .destination = {ctx::ContextMemory::Device, 512 * 1024, idx_bytes},
        .resource    = {runtime::KvPoolId{1}},
        .page_groups = 1});
    for (std::uint32_t p = 0; p < kCount; ++p) {
        restore.operations.push_back(ctx::RecordCopy{
            .source      = {ctx::ContextMemory::Host,
                            nvme_kv_base + static_cast<std::int64_t>(p * rec_stride), rec_bytes},
            .destination = {ctx::ContextMemory::Device, static_cast<std::int64_t>(p * rec_bytes),
                            rec_bytes},
            .resource    = {runtime::KvPoolId{0}},
            .page_groups = 1});
    }
    migration.submit(restore);
    while (!migration.ready()) std::this_thread::yield();
    const auto rest_obs = migration.observations();
    require(rest_obs.size() == 3, "expected 3 transfer observation segments on restore");
    migration.finish();

    // Verify 100% bit-exact restoration of VRAM State, VRAM Indexer, and all 16 MainKv records!
    std::vector<std::uint8_t> state_got(state_sz), idx_got(idx_bytes);
    CUDA_CHECK(cudaMemcpy(state_got.data(), dev_arena.data(), state_sz, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(idx_got.data(), static_cast<const std::byte*>(dev_arena.data()) + 512 * 1024,
                          idx_bytes, cudaMemcpyDeviceToHost));
    require(state_got == state_orig, "NVMe->VRAM State restoration mismatch");
    require(idx_got == idx_orig, "NVMe->VRAM Indexer restoration mismatch");
    for (std::uint32_t p = 0; p < kCount; ++p) {
        for (std::size_t i = 0; i < rec_bytes; ++i) {
            if (kv_base[p * rec_bytes + i] != byte_at(p, i)) {
                throw std::runtime_error("NVMe->KvMem mismatch at rec=" + std::to_string(p) +
                                         " i=" + std::to_string(i));
            }
        }
    }
    std::cout << "PASS test_nvme_context_migration (nvme_read=" << nvme.stats().read_bytes
              << "B, nvme_write=" << nvme.stats().write_bytes << "B)\n";
}
} // namespace

int main() {
    try {
        test_nvme_standalone();
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || !count) return 0;
        DeviceContext device;
        test_nvme_context_migration(device);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
