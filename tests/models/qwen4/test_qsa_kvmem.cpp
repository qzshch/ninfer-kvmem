#include "core/buffer.h"
#include "core/device.h"
#include "core/transfer.h"
#include "models/qwen4/state/kv_cache.h"
#include "models/qwen4/state/qsa_kvmem.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using namespace ninfer;
namespace q4 = models::qwen4;

void require(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(std::string("FAIL: ") + msg);
}

q4::QsaConfig test_qsa_config() {
    return {24, 2, 256, 4, 128, 4, 512, 1e7F, 1, 64, {11, 11, 10}, true};
}

std::uint8_t pattern_byte(std::uint32_t layer, std::uint32_t page, std::size_t off) {
    return static_cast<std::uint8_t>((layer * 37u + page * 13u + (off & 0xFFu) * 7u + 19u) & 0xFFu);
}

void verify_vram_page(DeviceContext& device, const q4::QsaCache& cache, q4::QsaKvMem& kvmem,
                      std::uint32_t layer, std::int32_t row, std::uint32_t logical_page,
                      std::uint32_t expected_tag_page, std::size_t layer_stride) {
    std::int64_t gpu_off = -1;
    const auto row_t     = cache.kv_tables().row(row, layer);
    CUDA_CHECK(cudaMemcpy(&gpu_off, static_cast<const std::int64_t*>(row_t.data) + logical_page,
                          sizeof(gpu_off), cudaMemcpyDeviceToHost));
    require(gpu_off >= 0 && static_cast<std::size_t>(gpu_off) + layer_stride <= kvmem.hot_vram_bytes(),
            "materialized page GPU offset must point into hot VRAM");
    std::vector<std::uint8_t> got(layer_stride);
    CUDA_CHECK(cudaMemcpy(got.data(),
                          static_cast<const std::byte*>(kvmem.hot_vram().data) + gpu_off,
                          layer_stride, cudaMemcpyDeviceToHost));
    for (std::size_t i = 0; i < layer_stride; ++i) {
        if (got[i] != pattern_byte(layer, expected_tag_page, i)) {
            throw std::runtime_error("VRAM mismatch layer=" + std::to_string(layer) +
                                     " row=" + std::to_string(row) +
                                     " page=" + std::to_string(logical_page) +
                                     " expTag=" + std::to_string(expected_tag_page) +
                                     " gpu_off=" + std::to_string(gpu_off) +
                                     " i=" + std::to_string(i) +
                                     " got=" + std::to_string(got[i]) +
                                     " exp=" + std::to_string(pattern_byte(layer, expected_tag_page, i)));
        }
    }
}

void run_test(DeviceContext& device) {
    constexpr std::uint32_t kLayers       = 4;
    constexpr std::uint32_t kLogicalPages = 16; // 1024 tokens
    constexpr std::int32_t kRows          = 3;
    LayoutBuilder b;
    const auto layout = q4::plan_qsa_cache(b, test_qsa_config(), kLayers, kLogicalPages * 64, kRows,
                                           KvCacheStorage::Fp8KeyNvfp4Value, /*split=*/true);
    const std::size_t layer_stride = layout.pages.page_bytes;
    const std::size_t rec_bytes    = layout.record_bytes;
    // Tiny 8-slot hot VRAM pool vs 4*16 = 64 layer-pages -> 8x oversubscription!
    const std::size_t hot_bytes  = 8 * layer_stride;
    const std::size_t host_bytes = 24 * rec_bytes;

    DeviceBuffer tables_buf(device.device(), b.finish());
    DeviceBuffer idx_buf(device.device(), 2 * layout.indexer_pages.page_bytes);
    q4::QsaKvMem kvmem(device, layout, hot_bytes, host_bytes);
    require(kvmem.slot_count() == 8, "expected exact 8 hot VRAM slots");

    q4::QsaCache cache(kvmem.hot_vram(), idx_buf.span(), tables_buf.span(), layout);
    kvmem.bind_tables(cache.kv_tables());

    // Populate canonical host_backing_ pages 0..15 with unique deterministic patterns per (layer, page).
    auto* host_base = static_cast<std::uint8_t*>(kvmem.host_backing().data);
    for (std::uint32_t p = 0; p < kLogicalPages; ++p) {
        for (std::uint32_t l = 0; l < kLayers; ++l) {
            auto* dst = host_base + p * rec_bytes + l * layer_stride;
            for (std::size_t i = 0; i < layer_stride; ++i) dst[i] = pattern_byte(l, p, i);
        }
    }

    // 1. Map row 0 -> pages 0..15, and row 1 -> shared prefix pages 0..7 (same host offsets!).
    std::vector<std::int64_t> row0_offs(kLogicalPages);
    for (std::uint32_t p = 0; p < kLogicalPages; ++p) row0_offs[p] = static_cast<std::int64_t>(p * rec_bytes);
    kvmem.on_mapping_update(0, 0, row0_offs, device.execution_view());
    kvmem.on_mapping_update(1, 0, std::span<const std::int64_t>(row0_offs.data(), 8),
                            device.execution_view());
    device.synchronize();

    // 2. Materialize 6 pages across row 0 and row 1 (pages 0, 1, 2 shared + 3, 4, 5 on row 0) at layer 2.
    DeviceBuffer blk_ids_dev(device.device(), 512 * 2 * sizeof(std::int32_t));
    DeviceBuffer blk_cnt_dev(device.device(), 2 * sizeof(std::int32_t));
    DeviceBuffer rows_dev(device.device(), 2 * sizeof(std::int32_t));
    DeviceBuffer valid_dev(device.device(), 2 * sizeof(std::int32_t));
    DeviceBuffer pos_dev(device.device(), 2 * sizeof(std::int32_t));

    std::vector<std::int32_t> blk_ids(512 * 2, -1);
    // Batch b=0 (row 0): pages 0, 1, 2, 3, 4, 5 -> block_ids 0, 16, 32, 48, 64, 80
    for (int i = 0; i < 6; ++i) blk_ids[i] = i * 16 + 3;
    // Batch b=1 (row 1): shared pages 0, 1, 2 -> must deduplicate to same 3 VRAM slots!
    for (int i = 0; i < 3; ++i) blk_ids[512 + i] = i * 16 + 7;
    const std::array<std::int32_t, 2> counts{6, 3}, rows{0, 1}, valid{1, 1}, pos{384, 192};
    blk_ids_dev.copy_from_host(blk_ids.data(), blk_ids.size() * 4);
    blk_cnt_dev.copy_from_host(counts.data(), sizeof(counts));
    rows_dev.copy_from_host(rows.data(), sizeof(rows));
    valid_dev.copy_from_host(valid.data(), sizeof(valid));
    pos_dev.copy_from_host(pos.data(), sizeof(pos));

    ops::QsaBlockSelection sel{Tensor(blk_ids_dev.span(), DType::I32, {512, 1, 2}),
                               Tensor(blk_cnt_dev.span(), DType::I32, {1, 2})};
    ops::QsaBatchView batch{Tensor(pos_dev.span(), DType::I32, {1, 2}),
                            Tensor(valid_dev.span(), DType::I32, {2}),
                            Tensor(rows_dev.span(), DType::I32, {2})};

    kvmem.materialize(2, sel, batch, device.execution_view());
    device.synchronize();
    require(kvmem.stats().page_misses == 6,
            "shared prefix between row 0 and row 1 must deduplicate to exactly 6 misses (not 9)");
    for (std::uint32_t p = 0; p < 6; ++p)
        verify_vram_page(device, cache, kvmem, 2, 0, p, p, layer_stride);
    for (std::uint32_t p = 0; p < 3; ++p)
        verify_vram_page(device, cache, kvmem, 2, 1, p, p, layer_stride);

    // 3. Re-running identical materialize MUST hit 0-miss fast path!
    kvmem.materialize(2, sel, batch, device.execution_view());
    device.synchronize();
    require(kvmem.stats().zero_miss_fastpaths == 1, "second materialize must hit 0-miss fastpath");

    // 4. Write-page + dirty eviction write-back + partial-page reload test:
    //    Write to page 10 at layer 0, fill custom pattern on GPU, then force eviction of ALL 8 slots
    //    by materializing 8 other pages at layer 1, then reload page 10 at layer 0 via partial write (pos=650)!
    const q4::QsaWriteWindow w_fresh{0, 10 * 64, 10 * 64 + 10};
    kvmem.prepare_write_pages(0, {&w_fresh, 1}, device.execution_view());
    device.synchronize();
    std::int64_t p10_off = -1;
    CUDA_CHECK(cudaMemcpy(&p10_off,
                          static_cast<const std::int64_t*>(cache.kv_tables().row(0, 0).data) + 10,
                          sizeof(p10_off), cudaMemcpyDeviceToHost));
    require(p10_off >= 0, "prepare_write_pages must map page 10 in VRAM");
    // Stamp unique dirty bytes into VRAM slot for page 10 layer 0 (using tag 99)
    std::vector<std::uint8_t> dirty_bytes(layer_stride);
    for (std::size_t i = 0; i < layer_stride; ++i) dirty_bytes[i] = pattern_byte(0, 99, i);
    CUDA_CHECK(cudaMemcpy(static_cast<std::byte*>(kvmem.hot_vram().data) + p10_off,
                          dirty_bytes.data(), layer_stride, cudaMemcpyHostToDevice));

    // Force eviction by materializing 8 pages (pages 8..15) at layer 1!
    std::fill(blk_ids.begin(), blk_ids.end(), -1);
    for (int i = 0; i < 8; ++i) blk_ids[i] = (8 + i) * 16 + 1;
    const std::array<std::int32_t, 2> counts2{8, 0};
    blk_ids_dev.copy_from_host(blk_ids.data(), blk_ids.size() * 4);
    blk_cnt_dev.copy_from_host(counts2.data(), sizeof(counts2));
    kvmem.materialize(1, sel, batch, device.execution_view());
    device.synchronize();
    require(kvmem.stats().dirty_writebacks >= 1, "dirty page 10 must have been written back on eviction");

    // Verify partial-page reload (pos = 10*64 + 10 -> pos%64 != 0) reloads our dirty tag-99 bytes!
    const q4::QsaWriteWindow w_partial{0, 10 * 64 + 10, 10 * 64 + 16};
    kvmem.prepare_write_pages(0, {&w_partial, 1}, device.execution_view());
    device.synchronize();
    require(kvmem.stats().write_page_loads >= 1, "partial write after eviction must trigger H2D reload");
    verify_vram_page(device, cache, kvmem, 0, 0, 10, 99, layer_stride);

    // 5. Verify COW on_host_copy flushes dirty VRAM page 10 -> copies exact tag-99 bytes to page 16!
    const std::int64_t dst_off = static_cast<std::int64_t>(16 * rec_bytes);
    kvmem.on_host_copy(dst_off, row0_offs[10], rec_bytes, device.execution_view());
    device.synchronize();
    const auto* copied = host_base + dst_off;
    for (std::size_t i = 0; i < layer_stride; ++i) {
        require(copied[i] == pattern_byte(0, 99, i), "COW on_host_copy must preserve dirty VRAM bytes");
    }

    // 6. M2.1 Zero-sync fastpath + prepare_write_pages_all_layers + async D2H write-through test:
    //    Map row 2 -> 1 page (page 17), write custom pattern (tag 77) across ALL 4 layers,
    //    materialize row 2 -> MUST hit zero_sync_fastpaths (0 GPU syncs!), then enqueue async D2H,
    //    force eviction, and verify host_backing_ received exact tag-77 bytes via async_writebacks!
    const std::int64_t p17_off = static_cast<std::int64_t>(17 * rec_bytes);
    kvmem.on_mapping_update(2, 0, {&p17_off, 1}, device.execution_view());
    const std::array<std::int32_t, 1> active_r2{2};
    kvmem.set_active_rows(active_r2);
    const q4::QsaWriteWindow w_all{2, 0, 64}; // complete 64-token page!
    kvmem.prepare_write_pages_all_layers({&w_all, 1}, device.execution_view());
    device.synchronize();
    for (std::uint32_t l = 0; l < kLayers; ++l) {
        std::int64_t v_off = -1;
        CUDA_CHECK(cudaMemcpy(&v_off,
                              static_cast<const std::int64_t*>(cache.kv_tables().row(2, l).data),
                              sizeof(v_off), cudaMemcpyDeviceToHost));
        require(v_off >= 0, "prepare_write_pages_all_layers must map page 0 on every layer");
        std::vector<std::uint8_t> tag77(layer_stride);
        for (std::size_t i = 0; i < layer_stride; ++i) tag77[i] = pattern_byte(l, 77, i);
        CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(kvmem.hot_vram().data) + v_off,
                                   tag77.data(), layer_stride, cudaMemcpyHostToDevice,
                                   device.stream()));
        device.synchronize();
        const auto prev_zs = kvmem.stats().zero_sync_fastpaths;
        kvmem.materialize(l, sel, batch, device.execution_view());
        require(kvmem.stats().zero_sync_fastpaths == prev_zs + 1,
                "fully resident active row must hit zero_sync_fastpaths");
    }
    kvmem.enqueue_completed_writebacks({&w_all, 1}, device.execution_view());
    // Trigger drain via flush_host_range (or eviction) and check host_backing_ bytes!
    kvmem.flush_host_range(p17_off, rec_bytes, device.execution_view());
    device.synchronize();
    require(kvmem.stats().async_writebacks >= kLayers,
            "completed full page must write back via async d2h_stream_");
    for (std::uint32_t l = 0; l < kLayers; ++l) {
        const auto* dst = host_base + p17_off + l * layer_stride;
        for (std::size_t i = 0; i < layer_stride; ++i) {
            if (dst[i] != pattern_byte(l, 77, i)) throw std::runtime_error("async D2H mismatch l=" + std::to_string(l) + " i=" + std::to_string(i) + " got=" + std::to_string(dst[i]) + " exp=" + std::to_string(pattern_byte(l, 77, i)));
        }
    }

    // 7. M2.2 Multi-block prefill (>32 cols) mapped zero-copy spin test!
    require(kvmem.stats().mapped_spin_waits >= 2, "M2.2 decode mapped_spin_waits must be exercised");
    kvmem.set_active_rows({});
    DeviceBuffer pref_ids(device.device(), 512 * 64 * sizeof(std::int32_t));
    DeviceBuffer pref_cnt(device.device(), 64 * sizeof(std::int32_t));
    DeviceBuffer pref_row(device.device(), 1 * sizeof(std::int32_t));
    DeviceBuffer pref_val(device.device(), 1 * sizeof(std::int32_t));
    DeviceBuffer pref_pos(device.device(), 64 * sizeof(std::int32_t));
    std::vector<std::int32_t> h_pids(512 * 64, -1), h_pcnt(64, 1), h_ppos(64, 0);
    // 64 columns, referencing pages 0..3 at layer 3 (triggers multi-block kernel!)
    for (int c = 0; c < 64; ++c) h_pids[c * 512] = (c % 4) * 16 + 2;
    const std::int32_t h_prow = 0, h_pval = 64;
    pref_ids.copy_from_host(h_pids.data(), h_pids.size() * 4);
    pref_cnt.copy_from_host(h_pcnt.data(), h_pcnt.size() * 4);
    pref_row.copy_from_host(&h_prow, 4);
    pref_val.copy_from_host(&h_pval, 4);
    pref_pos.copy_from_host(h_ppos.data(), h_ppos.size() * 4);
    ops::QsaBlockSelection psel{Tensor(pref_ids.span(), DType::I32, {512, 64, 1}),
                                Tensor(pref_cnt.span(), DType::I32, {64, 1})};
    ops::QsaBatchView pbatch{Tensor(pref_pos.span(), DType::I32, {64, 1}),
                             Tensor(pref_val.span(), DType::I32, {1}),
                             Tensor(pref_row.span(), DType::I32, {1})};
    const auto prev_spins = kvmem.stats().mapped_spin_waits;
    kvmem.materialize(3, psel, pbatch, device.execution_view());
    device.synchronize();
    require(kvmem.stats().mapped_spin_waits == prev_spins + 1,
            "multi-block prefill (>32 cols) must complete via mapped_spin_waits");
    for (std::uint32_t p = 0; p < 4; ++p)
        verify_vram_page(device, cache, kvmem, 3, 0, p, p, layer_stride);

    std::cout << "PASS test_qsa_kvmem (misses=" << kvmem.stats().page_misses
              << ", mapped_spin=" << kvmem.stats().mapped_spin_waits
              << ", fastpaths=" << kvmem.stats().zero_miss_fastpaths
              << ", zero_sync=" << kvmem.stats().zero_sync_fastpaths
              << ", evictions=" << kvmem.stats().evictions
              << ", dirty_wb=" << kvmem.stats().dirty_writebacks
              << ", async_wb=" << kvmem.stats().async_writebacks
              << ", partial_reloads=" << kvmem.stats().write_page_loads << ")\n";
}
} // namespace

int main() {
    try {
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || !count) return 77;
        DeviceContext device;
        run_test(device);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
