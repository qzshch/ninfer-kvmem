#include "models/qwen4/program/internal.h"

#include "core/nvtx.h"
#include "core/transfer.h"
#include "ninfer/ops/indexing.h"
#include "ninfer/ops/sequence.h"

#include <algorithm>
#include <numeric>
#include <ranges>

namespace ninfer::models::qwen4::detail {

Tensor RankProgramImpl::draft_features(const execution::BatchView& call) {
    if (!parameters.draft) return {};
    const auto& field = resources.buffers().dflash->features;
    return packed_tensor(field, {field.shape[0], call.tokens, call.batch});
}

execution::DFlashRun RankProgramImpl::dflash_run(int batch, ops::ContextBucket bucket, int steps) {
    const auto& io  = resources.buffers();
    const auto& d   = *io.dflash;
    const int width = dimension(shape.draft_tokens + 1);
    const int k     = dimension(parameters.profile->config.draft->dflash2->selector_top_k);
    const auto row  = [&](const TensorRegion& r) { return device_tensor(r).slice(0, 0, batch); };
    return {parameters,
            {resources.workspace, *resources.states},
            {row(io.anchors), row(io.decode.base_positions), row(d.valid_columns),
             row(io.decode.source_offsets), row(d.proposal_rows),
             static_cast<const ops::SamplingConfig*>(device_tensor(*io.sampling).data), bucket},
            {packed_tensor(d.ids, {width, batch}), packed_tensor(d.positions, {width, batch}),
             draft_proposals(batch, steps), packed_tensor(d.candidate_ids, {k, steps, batch}),
             packed_tensor(d.proposal_q, {k, steps, batch}),
             packed_tensor(*io.draft_confidences, {steps, batch})},
            cuda};
}

void RankProgramImpl::dflash_forward(int batch, ops::ContextBucket bucket, int steps,
                                     const execution::DraftSubmit& submit) {
    nvtx::ScopedRange range(nvtx::Name::DFlashProposal, nvtx::Category::DFlash);
    auto run = dflash_run(batch, bucket, steps);
    run.stem();
    for (std::uint32_t layer = 0; layer < parameters.draft->layers.size(); ++layer) {
        run.attention(layer, submit);
        run.mlp(layer);
    }
    run.finish();
}

void RankProgramImpl::prepare_verify_ids(const execution::BatchView& batch, int steps) {
    const auto& io = resources.buffers();
    auto ids       = batch.ids;
    ops::prepare_verify_ids(
        device_tensor(io.anchors).slice(0, 0, batch.batch), draft_proposals(batch.batch, steps),
        device_tensor(io.speculative->extents).slice(0, 0, batch.batch), ids, cuda);
}

void RankProgramImpl::upload_suffix_overrides(
    int batch, int steps, std::span<const speculative::SuffixDraftRow> suffix_drafts) {
    const auto& io   = resources.buffers();
    const auto& d    = *io.dflash;
    const int k      = dimension(parameters.profile->config.draft->dflash2->selector_top_k);
    auto drafts_t    = draft_proposals(batch, steps);
    auto cand_t      = packed_tensor(d.candidate_ids, {k, steps, batch});
    auto q_t         = packed_tensor(d.proposal_q, {k, steps, batch});
    auto conf_t      = packed_tensor(*io.draft_confidences, {steps, batch});

    const std::size_t row_prop_bytes = std::size_t(steps) * sizeof(std::int32_t);
    const std::size_t row_cand_bytes = std::size_t(k) * steps * sizeof(std::int32_t);
    const std::size_t row_q_bytes    = std::size_t(k) * steps * sizeof(float);
    const std::size_t row_conf_bytes = std::size_t(steps) * sizeof(float);
    const std::size_t row_stride     = row_prop_bytes + row_cand_bytes + row_q_bytes + row_conf_bytes;
    if (row_stride * std::size_t(batch) > suffix_staging.size()) return;

    auto* base = static_cast<std::byte*>(suffix_staging.data());
    for (int b = 0; b < batch && b < int(suffix_drafts.size()); ++b) {
        const auto& sr = suffix_drafts[b];
        if (!sr.count) continue;
        auto* slot    = base + std::size_t(b) * row_stride;
        auto* h_prop  = reinterpret_cast<std::int32_t*>(slot);
        auto* h_cand  = reinterpret_cast<std::int32_t*>(slot + row_prop_bytes);
        auto* h_q     = reinterpret_cast<float*>(slot + row_prop_bytes + row_cand_bytes);
        auto* h_conf  = reinterpret_cast<float*>(slot + row_prop_bytes + row_cand_bytes + row_q_bytes);
        std::fill_n(h_prop, steps, 0);
        std::fill_n(h_cand, k * steps, 0);
        std::fill_n(h_q, k * steps, 0.0F);
        std::fill_n(h_conf, steps, 0.0F);
        const int cnt = std::min<int>(steps, int(sr.count));
        for (int s = 0; s < cnt; ++s) {
            h_prop[s]         = sr.tokens[s];
            h_cand[s * k + 0] = sr.tokens[s];
            h_q[s * k + 0]    = 1.0F;
            h_conf[s]         = 1.0F;
        }
        auto* d_prop = static_cast<std::int32_t*>(drafts_t.data) + std::size_t(b) * steps;
        auto* d_cand = static_cast<std::int32_t*>(cand_t.data) + std::size_t(b) * k * steps;
        auto* d_q    = static_cast<float*>(q_t.data) + std::size_t(b) * k * steps;
        auto* d_conf = static_cast<float*>(conf_t.data) + std::size_t(b) * steps;
        CUDA_CHECK(cudaMemcpyAsync(d_prop, h_prop, row_prop_bytes, cudaMemcpyHostToDevice,
                                   cuda.stream()));
        CUDA_CHECK(cudaMemcpyAsync(d_cand, h_cand, row_cand_bytes, cudaMemcpyHostToDevice,
                                   cuda.stream()));
        CUDA_CHECK(cudaMemcpyAsync(d_q, h_q, row_q_bytes, cudaMemcpyHostToDevice, cuda.stream()));
        CUDA_CHECK(cudaMemcpyAsync(d_conf, h_conf, row_conf_bytes, cudaMemcpyHostToDevice,
                                   cuda.stream()));
    }
}

void RankProgramImpl::prepare_dflash() {
    auto& f          = *compute;
    const auto& work = std::get<SpeculativeWork>(f.request.work.operation);
    const auto width = work.speculative->verify_width;
    const auto steps = dimension(work.speculative->head_columns);
    const auto batch = dimension(f.physical.rows);
    if (!ple_driver.require(f.ple, f.request.ticket, f.rows, width, f.physical.rows, true)) return;
    f.verify = VerifyRound{width, work.draft_extents};
    f.tokens = width;
    prepare_main_inputs(f.rows, width);

    const bool has_suffix = !work.suffix_drafts.empty();
    bool any_active = false, all_suffix = has_suffix;
    for (std::size_t b = 0; b < f.rows.size(); ++b) {
        if (!work.draft_extents[b]) continue;
        any_active = true;
        if (b >= work.suffix_drafts.size() || work.suffix_drafts[b].count < work.draft_extents[b])
            all_suffix = false;
    }
    const bool full_suffix_skip = has_suffix && any_active && all_suffix;

    const auto& d          = *resources.buffers().dflash;
    auto* columns          = static_cast<std::int32_t*>(host_tensor(d.valid_columns).data);
    auto* live             = static_cast<std::int32_t*>(host_tensor(d.proposal_rows).data);
    const auto block_width = shape.draft_tokens + 1;
    std::uint32_t visible  = 1;
    for (int b = 0; b < batch; ++b) {
        live[b]    = b < int(f.rows.size()) && work.draft_extents[b] != 0;
        columns[b] = live[b] ? block_width : 0;
        if (live[b]) visible = std::max(visible, f.rows[b].main_frontier + block_width);
    }
    const auto bucket = ops::select_context_bucket(visible);
    f.draft_buckets   = {bucket};
    if (f.graph_route && !ple_driver.requires_handoff()) {
        prepare_main();
        return;
    }
    const auto drafts = draft_proposals(batch, steps);
    if (f.graph_route) {
        if (full_suffix_skip) {
            install_decode(batch);
            gpu_timer.begin_draft();
            upload_suffix_overrides(batch, steps, work.suffix_drafts);
            gpu_timer.end_draft();
            ple_driver.append_host_block(*f.ple, work.suffix_drafts);
        } else {
            graphs->launch_proposal(*f.graph_route,
                                    {.buckets = f.draft_buckets, .slot = f.ple->slot});
            if (has_suffix) upload_suffix_overrides(batch, steps, work.suffix_drafts);
            ple_driver.proposal_block_submitted(*f.ple, work.draft_extents, steps,
                                                work.suffix_drafts);
        }
    } else {
        install_decode(batch);
        gpu_timer.begin_draft();
        if (!full_suffix_skip) dflash_forward(batch, bucket, steps);
        if (has_suffix) upload_suffix_overrides(batch, steps, work.suffix_drafts);
        gpu_timer.end_draft();
        if (full_suffix_skip && ple_driver.requires_handoff())
            ple_driver.append_host_block(*f.ple, work.suffix_drafts);
        else
            ple_driver.append_block(f.ple, drafts, work.draft_extents);
        prepare_verify_ids(f.batch, steps);
        if (!ple_driver.requires_handoff() && std::ranges::any_of(f.rows, &WorkRow::constrained))
            read_drafts(f.batch);
        ple_driver.lookup(f.batch, nullptr);
    }
    ple_driver.seal(f.ple, work.draft_extents);
    prepare_main();
}

void RankProgramImpl::accept_forward(int batch, int width, int steps) {
    if (parameters.draft)
        accept_dflash(batch, width, steps);
    else
        accept_mtp(batch, width);
}

void RankProgramImpl::accept_dflash(int batch, int width, int steps) {
    const auto& io      = resources.buffers();
    const auto& d       = *io.dflash;
    const auto k        = dimension(parameters.profile->config.draft->dflash2->selector_top_k);
    const auto verified = std::min(steps, width - 1);
    const auto row = [&](const TensorRegion& r) { return device_tensor(r).slice(0, 0, batch); };
    const auto logits =
        packed_tensor(*io.logits, {dimension(parameters.profile->local.vocabulary), width, batch});
    auto licensed = packed_tensor(*io.sampled_ids, {width, batch});
    auto counts   = row(*io.output_counts);
    vocabulary().accept_sparse(
        logits, static_cast<const ops::SamplingConfig*>(device_tensor(*io.sampling).data),
        row(io.decode.valid_columns), row(io.decode.live_rows),
        draft_proposals(batch, steps).slice(0, 0, verified),
        packed_tensor(d.candidate_ids, {k, steps, batch}).slice(1, 0, verified),
        packed_tensor(d.proposal_q, {k, steps, batch}).slice(1, 0, verified),
        row(io.speculative->extents), row(io.decode.sampling_positions), licensed, counts);
}

void RankProgramImpl::append_dflash_context(const execution::BatchView& call, const Tensor& counts,
                                            ops::ContextKVMaterializeExecutionEnvelope envelope) {
    const auto capacity = parameters.profile->draft->context.capacity;
    auto features       = draft_features(call);
    auto positions      = call.positions;
    auto live           = counts;
    if (std::uint32_t(call.tokens) > capacity) {
        if (call.batch != 1 || envelope.min_count != std::uint32_t(call.tokens) ||
            envelope.max_count != std::uint32_t(call.tokens))
            throw std::logic_error("DFlash2 window replacement requires one fully committed row");
        const auto begin = call.tokens - dimension(capacity);
        features         = features.slice(1, begin, capacity);
        positions        = positions.slice(0, begin, capacity);
        live             = device_tensor(resources.buffers().dflash->window_count);
        envelope         = {capacity, capacity};
    }
    execution::draft_append_context(parameters, {resources.workspace, *resources.states}, features,
                                    positions, live, call.destination_offsets, envelope, cuda);
}

void RankProgramImpl::append_packed_dflash_context(const PackedPrefill& packed) {
    const auto& batch    = compute->batch;
    const auto capacity  = dimension(parameters.profile->draft->context.capacity);
    const auto& original = packed.ragged;
    auto ragged          = original;
    auto features        = compute->features.view({compute->features.ne[0], batch.tokens});
    auto positions       = batch.positions;
    auto scope           = resources.workspace.scope();
    if (std::ranges::any_of(std::views::iota(0, original.num_seqs()), [&](int row) {
            return original.host_cu_seqlens[row + 1] - original.host_cu_seqlens[row] > capacity;
        })) {
        const auto& layout = *resources.buffers().dflash->packed;
        const auto staging = [&](const TensorRegion& region) {
            return static_cast<std::int32_t*>(host_tensor(region).data);
        };
        auto* offsets = staging(layout.cu_seqlens);
        auto* lengths = staging(layout.seq_lengths);
        auto* indices = staging(layout.source_indices);
        int retained  = 0;
        for (int b = 0; b < original.num_seqs(); ++b) {
            const auto end = original.host_cu_seqlens[b + 1];
            lengths[b]     = std::min(end - original.host_cu_seqlens[b], capacity);
            std::iota(indices + retained, indices + retained + lengths[b], end - lengths[b]);
            retained += lengths[b];
        }
        ops::populate_ragged_host_metadata({lengths, std::size_t(original.num_seqs())},
                                           {offsets, std::size_t(original.num_seqs() + 1)},
                                           {lengths, std::size_t(original.num_seqs())},
                                           {staging(layout.token_to_seq), std::size_t(retained)});
        copy_bytes_async(layout.ingress.bind(resources.persistent()),
                         resources.ingress().subspan(layout.ingress.offset -
                                                         resources.buffers().host_region.offset,
                                                     layout.ingress.bytes),
                         cuda);
        const auto source = device_tensor(layout.source_indices).slice(0, 0, retained);
        ragged            = {device_tensor(layout.cu_seqlens).slice(0, 0, original.num_seqs() + 1),
                             device_tensor(layout.seq_lengths).slice(0, 0, original.num_seqs()),
                             device_tensor(layout.token_to_seq).slice(0, 0, retained),
                             {offsets, std::size_t(original.num_seqs() + 1)}};
        auto gathered     = resources.workspace.alloc(DType::BF16, {features.ne[0], retained});
        auto dst_features = gathered.view({features.ne[0], 1, retained});
        ops::gather_batch_rows(features.view({features.ne[0], 1, batch.tokens}), source,
                               dst_features, cuda);
        features           = gathered;
        auto ordinals      = resources.workspace.alloc(DType::I32, {retained});
        auto dst_positions = ordinals.view({1, 1, retained});
        ops::gather_batch_rows(positions.view({1, 1, batch.tokens}), source, dst_positions, cuda);
        positions = ordinals;
    }
    execution::draft_append_context(parameters, {resources.workspace, *resources.states}, features,
                                    positions, ragged, batch.destination_offsets, cuda);
}

} // namespace ninfer::models::qwen4::detail
