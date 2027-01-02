// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "backend.h"

#include <bit>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace asagiri_res {
using namespace asagiri_op;
using namespace asagiri_vk;

namespace {
Work& add_work(Batch& batch, CompactOp& compact) {
    compact.work_index = uint32_t(batch.work.size());
    return batch.work.emplace_back();
}

bool buffer_op(uint32_t code) {
    return code >= kNvnOpSignalEvent && code <= kNvnOpUpdateUniform;
}

bool fail(std::string& error, const char* reason) {
    error = reason;
    return false;
}

} // namespace

Backend::~Backend() {
    if (driver_cb_pool_.buffer) {
        vk_->unmapMemory(device_, driver_cb_pool_.memory);
        vk_->destroyBuffer(device_, driver_cb_pool_.buffer, nullptr);
        memory_.free_host_dedicated(driver_cb_pool_.memory);
    }
    if (auto buffer = constants_.load(std::memory_order_relaxed)) { vk_->destroyBuffer(device_, buffer, nullptr); }
    if (constants_memory_) { memory_.free_host_dedicated(constants_memory_); }
    pipelines_.reset();
    shaders_.shutdown();
    target_table_.clear();
    presents_.clear();
    textures_.shutdown();
}

void Backend::init(VkDevice device, const VulkanLoader& vk, const asagiri_create_info& info,
                   asagiri_objects::Cache& cache) {
    device_ = device;
    vk_ = &vk;
    user_ = info.user_data;
    callbacks_ = info.callbacks;
    max_anisotropy_ = info.max_anisotropy;
    render_scale_ = std::isfinite(info.render_scale) && info.render_scale > 0.0f ? info.render_scale : 1.0f;
    objects_ = &cache;
    memory_.init(device, &vk, info.host_memory_type_index, info.host_memory_coherent, info.device_memory_type_index);
    staging.init(device, &vk, &memory_, &resource_destroy_gen_);
    buffers.init(device, &vk, &memory_, &staging, &resource_destroy_gen_);
    textures_.init(device, &vk, &memory_, &resource_destroy_gen_, render_scale_);
    submit_tex_init_.set_render_scale(render_scale_);
    shaders_.init(device, &vk);
    pipelines_.init(vk, device, render_scale_);
}

void Backend::invalidate(Span span) {
    buffers.invalidate(span.address, span.size);
    std::lock_guard lock(invalid_mutex_);
    if (span.address == 0 && span.size == UINT64_MAX) { invalid_.clear(); }
    if (!invalid_.empty() && invalid_.back().address == span.address) {
        invalid_.back().size = std::max(span.size, invalid_.back().size);
    } else {
        invalid_.push_back(span);
    }
}

void Backend::drain_invalidations(Batch& batch) {
    {
        std::lock_guard lock(invalid_mutex_);
        pending_invalid_.insert(pending_invalid_.end(), invalid_.begin(), invalid_.end());
        invalid_.clear();
    }
    // Keep the worker copy pending across rejected submissions.
    std::sort(pending_invalid_.begin(), pending_invalid_.end(), [](Span a, Span b) { return a.address < b.address; });
    size_t count = 0;
    for (auto span : pending_invalid_) {
        if (!span.size) { continue; }
        span.size = std::min(span.size, UINT64_MAX - span.address);
        if (count) {
            auto& prev = pending_invalid_[count - 1];
            if (span.address <= prev.address + prev.size) {
                prev.size = std::max(prev.size, span.address - prev.address + span.size);
                continue;
            }
        }
        pending_invalid_[count++] = span;
    }
    pending_invalid_.resize(count);
    submit_tex_init_.invalidate_batch(pending_invalid_);
    batch.invalidations = pending_invalid_;
}

void Backend::apply_invalidations(const Batch& batch) {
    textures_.invalidate_batch(batch.invalidations);
}

const asagiri_objects::Payload* Backend::pin_payload(Batch& batch, asagiri_objects::Identity id, std::string& error) {
    if (batch.wide_pins) { return pin_wide(batch, id, error); }
    const size_t idx = (((id.address * 0x9e3779b185ebca87ull) ^
                         (id.generation * 0xbf58476d1ce4e5b9ull) ^
                         uint64_t(id.kind)) >> 56) & (Batch::kPinCacheSlots - 1);
    auto& slot = batch.pin_cache[idx];
    if (slot.epoch == batch.pin_cache_epoch && slot.payload && slot.id == id) {
        if (auto& d = batch.pin_diag) {
            ++d->kinds[id.kind].hit;
            d->history[idx].last = ++d->sequence;
        }
        return slot.payload;
    }
    const asagiri_objects::Payload* payload = nullptr;
    asagiri_objects::PinCounts* counts = nullptr;
    if (auto& d = batch.pin_diag) {
        ++d->sequence;
        counts = &d->kinds[id.kind];
        if (!slot.epoch) { ++counts->empty; }
        else if (slot.epoch != batch.pin_cache_epoch) { ++counts->stale; }
        else { ++counts->replacement; }
    }
    const auto snapshots = counts ? counts->snapshot : 0;
    if (const char* reason = objects_->pin(id, callbacks_, user_, batch.objects, &payload, counts)) {
        error = reason;
        return nullptr;
    }
    if (counts && payload) {
        auto& d = *batch.pin_diag;
        auto& h = d.history[idx];
        if (slot.epoch == batch.pin_cache_epoch) {
            if (counts->snapshot != snapshots) {
                ++counts->replaced_snapshot;
                if (h.victim_last && h.victim == id) {
                    const auto gap = d.sequence - h.victim_last;
                    ++(gap <= 8 ? counts->recent : gap <= 64 ? counts->medium_gap : counts->long_gap);
                }
            }
            h.victim = slot.id;
            h.victim_last = h.last;
        }
        h.last = d.sequence;
    }
    if (payload) { slot = {id, payload, batch.pin_cache_epoch}; }
    return payload;
}

const asagiri_objects::Payload* Backend::pin_wide(Batch& batch, asagiri_objects::Identity id, std::string& error) {
    auto& cache = *batch.wide_pins;
    const auto set = PinCache::index(id);
    auto& ways = cache.sets[set].ways;
    const auto epoch = batch.pin_cache_epoch;
    auto* diag = batch.pin_diag.get();
    auto* counts = diag ? &diag->kinds[id.kind] : nullptr;
    for (unsigned i = 0; i < 2; ++i) {
        if (!ways[i].matches(id, epoch)) { continue; }
        cache.victim[set] = i ^ 1;
        if (counts) {
            ++counts->hit;
            (*cache.history)[2 * set + i].last = ++diag->sequence;
        }
        return ways[i].payload;
    }

    // Stale ways always win over a live victim. Only a successful pin
    // installs a hint, so a failed callback cannot displace either way.
    const unsigned i = ways[0].epoch != epoch ? 0 : ways[1].epoch != epoch ? 1 : cache.victim[set];
    auto& slot = ways[i];
    if (counts) {
        ++diag->sequence;
        if (!slot.epoch) { ++counts->empty; }
        else if (slot.epoch != epoch) { ++counts->stale; }
        else { ++counts->replacement; }
    }
    const auto snapshots = counts ? counts->snapshot : 0;
    const asagiri_objects::Payload* payload = nullptr;
    if (const char* reason = objects_->pin(id, callbacks_, user_, batch.objects, &payload, counts)) {
        error = reason;
        return nullptr;
    }
    if (!payload) { return nullptr; }
    if (counts) {
        auto& history = (*cache.history)[2 * set + i];
        if (slot.epoch == epoch) {
            if (counts->snapshot != snapshots) {
                ++counts->replaced_snapshot;
                if (history.victim_last && history.victim == id) {
                    const auto gap = diag->sequence - history.victim_last;
                    ++(gap <= 8 ? counts->recent : gap <= 64 ? counts->medium_gap : counts->long_gap);
                }
            }
            history.victim = {slot.kind, slot.address, slot.generation};
            history.victim_last = history.last;
        } else {
            history.victim_last = 0;
        }
        history.last = diag->sequence;
    }
    slot = {id.address, id.generation, payload, id.kind, epoch};
    cache.victim[set] = i ^ 1;
    return payload;
}

bool Backend::capture_op(Batch& batch, const Op& op, std::string& error) {
    auto pin = [&](asagiri_object_kind kind, uint64_t address, uint64_t generation) {
        return pin_payload(batch, {kind, address, generation}, error);
    };
    auto texture = [&](const Target& t) {
        return !t.texture || pin(ASAGIRI_OBJECT_TEXTURE, t.texture, t.generation);
    };
    switch (op.code) {
        case kNvnOpSetTexturePool:
        case kNvnOpSetSamplerPool: {
            const auto& pool = std::get<Pool>(op.value);
            if (!pool.pool) { return true; }
            const auto* payload = pin(ASAGIRI_OBJECT_POOL, pool.pool, pool.generation);
            if (!payload) { return false; }
            const auto kind = op.code == kNvnOpSetTexturePool ? ASAGIRI_POOL_TEXTURE : ASAGIRI_POOL_SAMPLER;
            return std::get<asagiri_pool_desc>(*payload).pool_kind == kind ||
                   fail(error, "descriptor pool kind mismatch");
        }
        case kNvnOpSetRenderTargets: {
            const auto& targets = std::get<asagiri_op::RenderTargets>(op.value);
            for (uint32_t i = 0; i < targets.count; ++i) {
                if (!texture(targets.color[i])) { return false; }
            }
            return texture(targets.depth);
        }
        case kNvnOpBindTexture: {
            const auto& bind = std::get<BindTexture>(op.value);
            return !bind.has_native || !bind.resolved || pin(ASAGIRI_OBJECT_TEXTURE, bind.texture, bind.generation);
        }
        case kNvnOpBindProgram: {
            const auto& b = std::get<BindProgram>(op.value);
            return capture_program(batch, {b.program, b.set_ns, b.stage_mask, b.program_mask, b.generation}, error);
        }
        case kNvnOpClearTexture: return texture(std::get<ClearTexture>(op.value).target);
        case kNvnOpCopyBufferTexture: return texture(std::get<CopyBufferTexture>(op.value).target);
        case kNvnOpCopyTexture: {
            const auto& copy = std::get<CopyTexture>(op.value);
            return texture(copy.src) && texture(copy.dst);
        }
        case kNvnOpDownsample: {
            const auto& down = std::get<Downsample>(op.value);
            return texture(down.src) && texture(down.dst);
        }
        case kNvnOpSignalEvent: {
            const auto& signal = std::get<SignalEvent>(op.value);
            return pin(ASAGIRI_OBJECT_EVENT, signal.event, signal.generation);
        }
        case kNvnOpWaitEvent: {
            const auto& wait = std::get<WaitEvent>(op.value);
            return pin(ASAGIRI_OBJECT_EVENT, wait.event, wait.generation);
        }
        case kNvnOpFenceSync: {
            const auto& fence = std::get<FenceSync>(op.value);
            return pin(ASAGIRI_OBJECT_SYNC, fence.sync, fence.generation);
        }
        case kNvnOpWaitSync: {
            const auto& wait = std::get<WaitSync>(op.value);
            return pin(ASAGIRI_OBJECT_SYNC, wait.sync, wait.generation);
        }
        default: return true;
    }
}

bool Backend::capture_program(Batch& batch, const ProgramBinding& bind, std::string& error) {
    if (!bind.program && !bind.program_mask) { return true; }
    const auto* payload = pin_payload(batch, {ASAGIRI_OBJECT_PROGRAM, bind.program, bind.generation}, error);
    if (!payload) { return false; }
    const auto& desc = std::get<asagiri_program_desc>(*payload);
    if (desc.set_ns == bind.set_ns && desc.stage_mask == bind.program_mask) { return true; }
    if (batch.pin_diag) { ++batch.pin_diag->kinds[ASAGIRI_OBJECT_PROGRAM].program_reject; }
    return fail(error, "recorded program revision or stage mask mismatch");
}

static BindBuffer compact_binding(const CompactOp& op) {
    BindBuffer b{};
    static_assert(offsetof(BindBuffer, has_native) == sizeof(op.data));
    std::memcpy(static_cast<void*>(&b), op.data, sizeof(op.data));
    return b;
}

// Keep the hot state switch inside the list loop, even with the less
// frequent draw, counter and validation branches in the same dispatcher.
#if defined(__clang__)
[[clang::always_inline]]
#endif
bool Backend::prepare(Batch& batch, QueueState& candidate, CompactOp& compact,
                      const DecodedStream& stream, std::string& error) {
    auto bind = [&](const auto& b) {
        auto& state = candidate.state;
        if (b.kind <= 1) {
            state.dirty_mask |= kDirtyBuffers | kDirtyDescriptors;
            if (state.bindings.set_descriptor_buffer(b.kind, b.stage, b.slot, b.addr, b.size) &&
                b.kind == 1 && b.stage < 5) {
                ++batch.ssbo_bind_rev;
            }
        } else {
            apply_buffer(state, b);
        }
    };
    if (compact.code == kBindBufferRun) {
        const auto [first, count] = compact.bind_run;
        for (const auto& b : std::span(stream.binds).subspan(first, count)) { bind(b); }
        return true;
    }
    if (compact.code == kNvnOpBindBuffer) {
        const auto b = compact_binding(compact);
        if (b.kind == 3 && (b.stage || b.slot >= kMaxXfbStreams)) {
            return fail(error, "invalid transform feedback buffer slot or stage");
        }
        bind(b);
        return true;
    }
    if (compact.needs_expansion()) { return prepare_expanded(batch, candidate, compact, stream, error); }
    auto& state = candidate.state;
    static constexpr VkCommandFns unavailable{};
    const InlineUpdate update{state, vk_ ? &vk_->commands : &unavailable, error};
    switch (compact.code) {
        case kNvnOpSetViewport: return update.apply(compact.copy_inline<Viewport>());
        case kNvnOpSetScissor: return update.apply(compact.copy_inline<Scissor>());
        case kNvnOpSetStencil: return update.apply(compact.copy_inline<Stencil>());
        case kNvnOpSetBlendColor: return update.apply(compact.copy_inline<BlendColor>());
        case kNvnOpSetAlphaRef: return update.apply(compact.copy_inline<AlphaRef>());
        case kNvnOpSetDepthRange: return update.apply(compact.copy_inline<DepthRange>());
        case kNvnOpSetRaster: {
            const auto raster = compact.raster();
            if (!update.apply(raster)) { return false; }
            if (raster.which <= 3) { ++batch.pipe_rev; }
            return true;
        }
        case kNvnOpBindTexture: {
            return prepare_bind_texture(batch, candidate, compact.copy_inline<BindTexture>(), error);
        }
        case kNvnOpBindState: {
            const auto value = compact.bind_state(stream);
            bool changed;
            if (!apply_compact_bind_state(state, value, changed, error)) { return false; }
            if (changed && (value.kind <= 6 || value.kind == 9)) { ++batch.pipe_rev; }
            return true;
        }
        case kNvnOpBindVertexAttrib:
        case kNvnOpBindVertexStream: {
            bool changed;
            if (!apply_compact_vertex(state, compact, stream, changed, error)) { return false; }
            if (changed) { ++batch.pipe_rev; }
            return true;
        }
        case kNvnOpBindProgram: {
            uint32_t stride = 0;
            const auto binding = compact.program(stream, &stride);
            if (!capture_program(batch, binding, error)) { return false; }
            if (binding.stage_mask & 1) { candidate.feedback_stride = stride; }
            apply_program(state, binding);
            return true;
        }
        case kNvnOpDraw: {
            PrepTimer timer(batch, batch.prof_draw_ticks);
            const auto draw = compact.copy_inline<Draw>();
            return empty_draw(draw) || prepare_draw(batch, candidate, add_work(batch, compact), draw, error);
        }
        case kNvnOpClearColor: {
            PrepTimer timer(batch, batch.prof_draw_ticks);
            const auto clear = compact.copy_inline<ClearColor>();
            if (clear.index >= kMaxRenderTargets || clear.mask > 15) {
                return fail(error, "invalid color clear slot or mask");
            }
            if (!clear.mask || clear.index >= state.framebuffer.count || !state.framebuffer.color[clear.index].texture) {
                return true;
            }
            auto& work = add_work(batch, compact);
            return prepare_targets(batch, candidate, false, error) &&
                   validate_render(batch, work, state, clear, 0, error, true);
        }
        case kNvnOpClearDepthStencil: {
            PrepTimer timer(batch, batch.prof_draw_ticks);
            const auto clear = compact.copy_inline<ClearDepthStencil>();
            if (!state.framebuffer.depth.texture || (!clear.depth_enable && !(clear.stencil_mask & 0xffu))) {
                return true;
            }
            auto& work = add_work(batch, compact);
            return prepare_targets(batch, candidate, false, error) &&
                   validate_render(batch, work, state, clear, 0, error, true);
        }
        case kNvnOpTransformFeedback: {
            PrepTimer timer(batch, batch.prof_write_ticks);
            return prepare_feedback(batch, candidate, add_work(batch, compact),
                                    compact.copy_inline<TransformFeedback>(), error);
        }
        case kNvnOpReportCounter:
        case kNvnOpReportValue:
        case kNvnOpResetCounter: {
            PrepTimer timer(batch, batch.prof_write_ticks);
            return prepare_counter(compact, candidate.counters, add_work(batch, compact).buffer, batch.plan, error);
        }
        case kNvnOpBarrier: return validate_barrier(vk_->commands, error);
        default: break;
    }
    return prepare_expanded(batch, candidate, compact, stream, error);
}

bool Backend::prepare_bind_texture(Batch& batch, QueueState& candidate, const BindTexture& tex, std::string& error) {
    if (tex.has_native && tex.resolved &&
        !pin_payload(batch, {ASAGIRI_OBJECT_TEXTURE, tex.texture, tex.generation}, error)) { return false; }
    static constexpr VkCommandFns unavailable{};
    return InlineUpdate{candidate.state, vk_ ? &vk_->commands : &unavailable, error}.apply(tex);
}

const CompactOp* Backend::prepare_stream(Batch& batch, QueueState& candidate, DecodedStream& stream,
                                         DecodedListRange list, std::string& error) {
    auto ops = std::span(stream.ops).subspan(list.op_begin, list.op_count);
    if (batch.plan.profile && batch.plan.profile->w24_diag) {
        size_t i = 0;
        while (i < ops.size()) {
            if (ops[i].code == kBindTextureRun) {
                const auto length = ops[i].texture_run.count;
                if (length >= 2) {
                    ++batch.prof_tex_run_count;
                    batch.prof_tex_run_ops += length;
                    batch.prof_tex_run_max = std::max<uint64_t>(batch.prof_tex_run_max, length);
                }
                ++i;
                continue;
            }
            if (ops[i].code != kNvnOpBindTexture) { ++i; continue; }
            size_t end = i + 1;
            while (end < ops.size() && ops[end].code == kNvnOpBindTexture) { ++end; }
            const auto length = end - i;
            if (length >= 2) {
                ++batch.prof_tex_run_count;
                batch.prof_tex_run_ops += length;
                batch.prof_tex_run_max = std::max<uint64_t>(batch.prof_tex_run_max, length);
            }
            i = end;
        }
    }
    PrepTimer timer(batch, batch.prof_state_ticks);
    size_t logical_processed = 0;
    for (auto& op : ops) {
        const size_t logical_op_count = op.code == kBindBufferRun ? op.bind_run.count :
                                        op.code == kBindTextureRun ? op.texture_run.count : 1;
        if (batch.plan.profile) {
            switch (op.code) {
                case kBindBufferRun:
                    ++batch.prof_bind_runs;
                    batch.prof_run_binds += op.bind_run.count;
                    break;
                case kBindTextureRun: break;
                case kNvnOpBindState: ++batch.prof_bind_state; break;
                case kNvnOpBindProgram: ++batch.prof_bind_program; break;
                case kNvnOpBindTexture: ++batch.prof_bind_tex; break;
                case kNvnOpBindVertexStream:
                case kNvnOpBindVertexAttrib: ++batch.prof_bind_vertex; break;
            }
        }
        if (op.code == kBindTextureRun) {
            const auto [first, count] = op.texture_run;
            size_t bind_index = 0;
            for (const auto& entry : std::span(stream.texture_runs).subspan(first, count)) {
                if (batch.plan.profile) { ++batch.prof_bind_tex; }
                if (!prepare_bind_texture(batch, candidate, entry.bind, error)) {
                    op.offset = entry.offset;
                    op.code = kNvnOpBindTexture;
                    op.flags = 0;
                    std::memcpy(op.data, &entry.bind, sizeof(entry.bind));
                    if (batch.plan.profile) { batch.prof_prep_ops += logical_processed + bind_index + 1; }
                    return &op;
                }
                ++bind_index;
            }
            logical_processed += count;
            continue;
        }
        if (!prepare(batch, candidate, op, stream, error)) {
            if (batch.plan.profile) { batch.prof_prep_ops += logical_processed + 1; }
            return &op;
        }
        logical_processed += logical_op_count;
    }
    if (batch.plan.profile) { batch.prof_prep_ops += logical_processed; }
    return nullptr;
}

bool Backend::prepare_expanded(Batch& batch, QueueState& candidate, CompactOp& compact,
                               const DecodedStream& stream, std::string& error) {
    if (batch.plan.profile) { ++batch.prof_prep_expanded; }
    Op op;
    compact.expand(stream, op);
    if (op.code == kNvnOpBindTargetName) {
        const auto& bind = std::get<BindTargetName>(op.value);
        auto& work = add_work(batch, compact);
        ++batch.synthetic_count;
        if (bind.texture) {
            const asagiri_objects::Identity id{ASAGIRI_OBJECT_TEXTURE, bind.texture, bind.generation};
            const asagiri_objects::Payload* payload = nullptr;
            work.target_resolved = !objects_->pin(id, callbacks_, user_, batch.objects, &payload,
                                                   batch.bypass_pin(id.kind)) &&
                                   payload && std::holds_alternative<asagiri_texture_desc>(*payload);
            if (work.target_resolved) {
                batch.mark_layout_mutated(std::get<asagiri_texture_desc>(*payload).address);
            }
            if (bind.view() == ASAGIRI_TARGET_PRESENT) { batch.bound_present_id = id; }
        }
        return true;
    }
    if (op.code == kNvnOpEffectPoint) {
        add_work(batch, compact).is_effect_point = true;
        ++batch.synthetic_count;
        return true;
    }
    auto& state = candidate.state;
    if (!capture_op(batch, op, error)) { return false; }
    if (buffer_op(op.code)) {
        PrepTimer timer(batch, batch.prof_write_ticks);
        return prepare_buffer_op(op, candidate.counters, add_work(batch, compact).buffer, buffers, batch.plan,
                                 batch.objects, callbacks_, user_, error);
    }
    if (op.code == kNvnOpClearTexture || op.code == kNvnOpCopyTexture) {
        PrepTimer timer(batch, batch.prof_write_ticks);
        auto& work = add_work(batch, compact);
        const auto* copy = std::get_if<CopyTexture>(&op.value);
        const auto& dest = copy ? copy->dst : std::get<ClearTexture>(op.value).target;
        const auto* region = copy ? copy->dst_region : std::get<ClearTexture>(op.value).region;
        const asagiri_objects::Identity id{ASAGIRI_OBJECT_TEXTURE, dest.texture, dest.generation};
        if (!id.address || (copy && !copy->src.texture)) { return fail(error, "missing transfer texture"); }
        asagiri_objects::Identity source{};
        if (copy) {
            source = {ASAGIRI_OBJECT_TEXTURE, copy->src.texture, copy->src.generation};
            if (!prepare_upload(batch, source, work.upload, error, ScaleMode::Preserve)) { return false; }
            batch.mark_layout_mutated(std::get<asagiri_texture_desc>(*batch.objects.at(source)).address);
        }
        const auto& desc = std::get<asagiri_texture_desc>(*batch.objects.at(id));
        auto dst_mode = ScaleMode::PreserveOrTarget;
        if (copy) {
            const auto src_image = submit_tex_init_.resolve(
                std::get<asagiri_texture_desc>(*batch.objects.at(source)), error, copy->src.generation,
                ScaleMode::Preserve);
            if (!src_image) { return false; }
            dst_mode = src_image->is_scaled ? ScaleMode::PreserveOrTarget : ScaleMode::Preserve;
        }
        if ((region[0] || region[1] || region[2] || region[3] != desc.width || region[4] != desc.height ||
             region[5] != std::max(1u, desc.depth)) &&
            !prepare_upload(batch, id, work.dst_upload, error, dst_mode)) {
            return false;
        }
        if (!validate_transfer(batch, op, error)) { return false; }
        batch.mark_rendered(desc.address);
        return true;
    }
    if (op.code == kNvnOpDispatch) {
        PrepTimer timer(batch, batch.prof_draw_ticks);
        const auto& d = std::get<Dispatch>(op.value);
        if (!d.x || !d.y || !d.z) { return true; }
        if (d.x > 65535 || d.y > 65535 || d.z > 65535) { return fail(error, "oversized dispatch"); }
        auto& work = add_work(batch, compact);
        return prepare_stage(batch, work, state, 5, nullptr, error) &&
               (!work.has_unaligned_ssbo || validate_ssbo_aliases(batch, work, error));
    }
    const auto check = validate_submission_op(vk_->commands, op);
    if (check.code != VkRecordResultCode::Ok) { error = check.error; return false; }
    update_queue_state(state, op);
    if (op.code == kNvnOpSetRenderTargets) { ++batch.pipe_rev; }
    return true;
}

bool Backend::prepare_targets(Batch& batch, const QueueState& candidate, bool discard, std::string& error) {
    const auto& state = candidate.state;
    const auto& fb = state.framebuffer;
    bool any = false;
    auto target = [&](const Target& t) {
        if (!t.texture) { return true; }
        any = true;
        const asagiri_objects::Identity id{ASAGIRI_OBJECT_TEXTURE, t.texture, t.generation};
        const auto* payload = pin_payload(batch, id, error);
        if (!payload) { return false; }
        batch.mark_rendered(std::get<asagiri_texture_desc>(*payload).address);
        return true;
    };
    auto& cache = batch.prep_cache;
    // No op changes the framebuffer during stage preparation. validate_render still
    // checks for texture generation changes caused by materializing descriptors.
    cache.fb_valid = cache.fb_valid && cache.fb_discard == discard && cache.tex_gen == submit_tex_init_.generation() &&
                     same_framebuffer(cache.fb_key, fb);
    if (discard) { return true; }
    if (!cache.fb_valid) {
        for (uint32_t i = 0; i < fb.count; ++i) {
            if (!target(fb.color[i])) { return false; }
        }
        if (!target(fb.depth)) { return false; }
        cache.fb_has_any = any;
    }
    return cache.fb_has_any || candidate.capturing || fail(error, "missing render targets");
}

bool Backend::prepare_draw(Batch& batch, QueueState& candidate, Work& work, const Draw& draw, std::string& error) {
    if (draw.kind > kDrawKindIndexedInstanced || (draw.kind >= kDrawKindIndexed && draw.type > 2)) {
        return fail(error, "unsupported draw kind or index format");
    }
    auto& state = candidate.state;
    apply_draw(state, draw);
    const bool discard = state.pipeline.raster.discard;
    if (!prepare_targets(batch, candidate, discard, error)) { return false; }
    if (draw.mode == 7 || draw.mode == 8) { return fail(error, "quad expansion is unsupported"); }
    if (draw.kind >= kDrawKindIndexed) {
        if (!draw.type) {
            if (batch.plan.owned.overlaps_gpu_written(draw.address, draw.count)) {
                return fail(error, "GPU-written 8-bit indices require conversion");
            }
            std::vector<uint8_t> indices(draw.count);
            bool mapped;
            if (!asagiri_mem::copy_from_guest(callbacks_, user_, draw.address, indices.data(), draw.count, &mapped)) {
                return fail(error, "invalid 8-bit index stream");
            }
            if (!mapped) { buffers.warn_unmapped({draw.address, draw.count}, "index", callbacks_, user_); }
            if (!staging.allocate(batch.plan.serial, uint64_t(draw.count) * 2, 4, work.indices, error)) { return false; }
            const bool restart = state.pipeline.bind_state[9].restart_enable &&
                                 (draw.mode == 3 || draw.mode == 5 || draw.mode == 6 || draw.mode == 9);
            for (uint32_t i = 0; i < draw.count; ++i) {
                const uint16_t value = restart && indices[i] == state.pipeline.bind_state[9].restart_index ? 65535 : indices[i];
                std::memcpy(work.indices.mapped + i * 2, &value, 2);
            }
        } else {
            const Span indices{draw.address, uint64_t(draw.count) << draw.type};
            if (draw.address & ((1u << draw.type) - 1)) { return fail(error, "unaligned index stream"); }
            if (!buffers.stage(batch.plan, indices, "index", callbacks_, user_, error)) { return false; }
        }
    }
    for (uint32_t i = 0; i < 5; ++i) {
        if (i && (!state.bindings.active_program[i].program || (i == 1 && discard))) { continue; }
        if (i > 1) { return fail(error, "geometry and tessellation stages are unsupported"); }
        if (!prepare_stage(batch, work, state, i, &draw, error)) { return false; }
    }
    if (work.has_unaligned_ssbo && !validate_ssbo_aliases(batch, work, error)) { return false; }
    const auto mask = work.stages.view(batch.stages).front().shader->bindings.header.in_mask;
    if (!validate_render(batch, work, state, draw, mask, error, true)) { return false; }
    for (unsigned bits = work.used_streams; bits; bits &= bits - 1) {
        const uint32_t slot = std::countr_zero(bits);
        const auto& b = state.bindings.vb[slot];
        if (!buffers.stage_binding(batch.plan, batch.staged_vb[slot], {b.addr, b.size}, "vertex",
                                   callbacks_, user_, error)) { return false; }
    }
    if (candidate.capturing) {
        PrepTimer timer(batch, batch.prof_write_ticks);
        if (!prepare_capture(batch, work, state, error)) { return false; }
    }
    if (batch.plan.profile) {
        ++batch.prof_draws;
        batch.prof_xfb_draws += work.feedback_mask != 0;
    }
    ++candidate.counters.draws;
    return true;
}

bool Backend::map_constants(VkDeviceSize size, VkBufferUsageFlags usage, VkBuffer& buffer,
                            VkDeviceMemory& memory, uint8_t*& bytes, std::string& error) {
    VkBufferCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.size = size;
    info.usage = usage;
    VkBuffer handle{};
    if (vk_->createBuffer(device_, &info, nullptr, &handle) != VK_SUCCESS) {
        return fail(error, "constant buffer creation failed");
    }
    VkMemoryRequirements req{};
    vk_->getBufferMemoryRequirements(device_, handle, &req);
    VkDeviceMemory allocation{};
    void* ptr = nullptr;
    if (!memory_.allocate_host_dedicated(req, allocation, error) ||
        vk_->bindBufferMemory(device_, handle, allocation, 0) != VK_SUCCESS ||
        vk_->mapMemory(device_, allocation, 0, VK_WHOLE_SIZE, 0, &ptr) != VK_SUCCESS) {
        vk_->destroyBuffer(device_, handle, nullptr);
        if (allocation) { memory_.free_host_dedicated(allocation); }
        return fail(error, "constant buffer initialization failed");
    }
    buffer = handle;
    memory = allocation;
    bytes = static_cast<uint8_t*>(ptr);
    std::memset(bytes, 0, size);
    return true;
}

bool Backend::flush_constants(VkDeviceMemory memory) const {
    if (memory_.host_coherent()) { return true; }
    // The whole dedicated mapping is valid regardless of nonCoherentAtomSize.
    VkMappedMemoryRange range{};
    range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    range.memory = memory;
    range.size = VK_WHOLE_SIZE;
    return vk_->flushMappedMemoryRanges(device_, 1, &range) == VK_SUCCESS;
}

bool Backend::init_constants(std::string& error) {
    if (constants_buffer()) { return true; }
    std::lock_guard lock(constants_mutex_);
    if (constants_.load(std::memory_order_relaxed)) { return true; }
    VkBuffer buffer{};
    VkDeviceMemory memory{};
    uint8_t* bytes;
    constexpr auto usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    if (!map_constants(kConstTotalBytes, usage, buffer, memory, bytes, error)) { return false; }
    constexpr uint32_t vertex[] = {0, 0, 0, 0x3f800000, 0, 0, 0, 1};
    // RS layout matches engine frame_consts: xy = 1 / scale, z = scale, w = 0.
    const float rs[] = {1.0f / render_scale_, 1.0f / render_scale_, render_scale_, 0.0f};
    std::memcpy(bytes + kConstVertexOffset, vertex, sizeof(vertex));
    std::memcpy(bytes + kConstRsOffset, rs, sizeof(rs));
    std::memset(bytes + kConstSmapOffset, 0xff, 64);
    bytes[kConstScaleSignedOffset] = 1;
    const bool ok = flush_constants(memory);
    vk_->unmapMemory(device_, memory);
    if (!ok) {
        vk_->destroyBuffer(device_, buffer, nullptr);
        memory_.free_host_dedicated(memory);
        return fail(error, "constant buffer initialization failed");
    }
    constants_memory_ = memory;
    constants_.store(buffer, std::memory_order_release);
    return true;
}

bool Backend::driver_uniform(uint32_t base_v, uint32_t base_i, uint32_t bytes,
                             VkDescriptorBufferInfo& out, std::string& error) {
    auto& pool = driver_cb_pool_;
    if (!pool.buffer) {
        if (!map_constants(pool.kMaxSlots * pool.kSlotBytes, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                           pool.buffer, pool.memory, pool.mapped, error)) { return false; }
        if (!flush_constants(pool.memory)) {
            vk_->unmapMemory(device_, pool.memory);
            vk_->destroyBuffer(device_, pool.buffer, nullptr);
            memory_.free_host_dedicated(pool.memory);
            pool.buffer = VK_NULL_HANDLE;
            pool.memory = VK_NULL_HANDLE;
            pool.mapped = nullptr;
            return fail(error, "driver buffer initialization failed");
        }
    }
    const auto key = (uint64_t(base_v) << 32) | base_i;
    size_t i = (key * 0x9e3779b185ebca87ull) >> 55;
    while (pool.lookup[i]) {
        const auto slot = pool.lookup[i] - 1;
        if (pool.keys[slot] == key) {
            out = {pool.buffer, slot * pool.kSlotBytes, bytes};
            return true;
        }
        i = (i + 1) % std::size(pool.lookup);
    }
    if (pool.used_slots == pool.kMaxSlots) {
        out = {}; // The caller can still use ordinary per-batch staging.
        return true;
    }
    const auto offset = pool.used_slots * pool.kSlotBytes;
    std::memcpy(pool.mapped + offset + 0x640, &base_v, sizeof(base_v));
    std::memcpy(pool.mapped + offset + 0x644, &base_i, sizeof(base_i));
    if (!flush_constants(pool.memory)) { return fail(error, "driver buffer flush failed"); }
    pool.keys[pool.used_slots] = key;
    pool.lookup[i] = ++pool.used_slots;
    out = {pool.buffer, offset, bytes};
    return true;
}

Buffer DeviceScratchRing::allocate(BufferCache& cache, BufferPlan& plan, VkDeviceSize bytes, VkDeviceSize alignment,
                                    VkDeviceSize& offset, std::string& error) {
    offset = (used_ + alignment - 1) & ~(alignment - 1);
    if (!storage_ || offset > storage_->end || bytes > storage_->end - offset) {
        const VkDeviceSize capacity = storage_ ? 2 * storage_->end : 256 * 1024;
        auto next = cache.scratch(plan, std::max(capacity, bytes), error);
        if (!next) { return {}; }
        if (storage_) { storage_->evict(); }
        storage_ = std::move(next);
        offset = 0;
    } else if (!used_) {
        plan.pin(storage_);
    }
    used_ = offset + bytes;
    return storage_;
}

void Batch::flush_profile_ticks() const {
    auto& p = *plan.profile;
    p.decode.fetch_add(prof_decode_ticks, std::memory_order_relaxed);
    p.m_new.fetch_add(prof_m_new, std::memory_order_relaxed);
    p.m_stale.fetch_add(prof_m_stale, std::memory_order_relaxed);
    p.m_np_host.fetch_add(prof_m_np_host, std::memory_order_relaxed);
    p.m_np_slice.fetch_add(prof_m_np_slice, std::memory_order_relaxed);
    p.m_np_tex.fetch_add(prof_m_np_tex, std::memory_order_relaxed);
    p.m_short_bytes.fetch_add(prof_m_short_bytes, std::memory_order_relaxed);
    p.padded_upload_bytes.fetch_add(plan.padded_upload_bytes, std::memory_order_relaxed);
    // The submitter is the only writer. Preserve the high water mark across reports.
    if (plan.padded_slots > p.padded_slots.load(std::memory_order_relaxed)) {
        p.padded_slots.store(plan.padded_slots, std::memory_order_relaxed);
    }
    p.prep_stage.fetch_add(prof_prep_stage_ticks, std::memory_order_relaxed);
    p.stage_hit.fetch_add(prof_stage_hit_ticks, std::memory_order_relaxed);
    p.last_stage_hits.fetch_add(prof_last_stage_hits, std::memory_order_relaxed);
    p.stage_miss.fetch_add(prof_prep_stage_ticks - prof_stage_hit_ticks, std::memory_order_relaxed);
    p.stage_handle.fetch_add(prof_stage_handle_ticks, std::memory_order_relaxed);
    p.stage_indexed.fetch_add(prof_stage_indexed_ticks, std::memory_order_relaxed);
    p.draws.fetch_add(prof_draws, std::memory_order_relaxed);
    p.xfb_draws.fetch_add(prof_xfb_draws, std::memory_order_relaxed);
    p.bind_runs.fetch_add(prof_bind_runs, std::memory_order_relaxed);
    p.run_binds.fetch_add(prof_run_binds, std::memory_order_relaxed);
    p.bind_state.fetch_add(prof_bind_state, std::memory_order_relaxed);
    p.bind_program.fetch_add(prof_bind_program, std::memory_order_relaxed);
    p.bind_tex.fetch_add(prof_bind_tex, std::memory_order_relaxed);
    p.bind_vertex.fetch_add(prof_bind_vertex, std::memory_order_relaxed);
    if (p.w24_diag) {
        p.tex_run_count.fetch_add(prof_tex_run_count, std::memory_order_relaxed);
        p.tex_run_ops.fetch_add(prof_tex_run_ops, std::memory_order_relaxed);
        auto old = p.tex_run_max.load(std::memory_order_relaxed);
        while (old < prof_tex_run_max && !p.tex_run_max.compare_exchange_weak(
                   old, prof_tex_run_max, std::memory_order_relaxed, std::memory_order_relaxed)) {}
        p.w24_first_use.fetch_add(w24_first_use, std::memory_order_relaxed);
        p.w24_uid_collision.fetch_add(w24_uid_collision, std::memory_order_relaxed);
        p.w24_serial_mismatch.fetch_add(w24_serial_mismatch, std::memory_order_relaxed);
        p.w24_cb2_reject.fetch_add(w24_cb2_reject, std::memory_order_relaxed);
        p.w24_write_reject.fetch_add(w24_write_reject, std::memory_order_relaxed);
        p.w24_other_reject.fetch_add(w24_other_reject, std::memory_order_relaxed);
        p.w24_cb2_ubo.fetch_add(w24_cb2_ubo, std::memory_order_relaxed);
        p.w24_cb2_handle.fetch_add(w24_cb2_handle, std::memory_order_relaxed);
        p.w24_cb2_changed.fetch_add(w24_cb2_changed, std::memory_order_relaxed);
        p.w24_global_ssbo_rev.fetch_add(w24_global_ssbo_rev, std::memory_order_relaxed);
        p.w24_device_inputs_ineligible.fetch_add(w24_device_inputs_ineligible, std::memory_order_relaxed);
        p.w24_ubo_binding_changed.fetch_add(w24_ubo_binding_changed, std::memory_order_relaxed);
        p.w24_page_stamp_failed.fetch_add(w24_page_stamp_failed, std::memory_order_relaxed);
        p.w24_write_ubo_rev.fetch_add(w24_write_ubo_rev, std::memory_order_relaxed);
        p.w24_write_page_overlap.fetch_add(w24_write_page_overlap, std::memory_order_relaxed);
        p.w24_write_ssbo_host_tex.fetch_add(w24_write_ssbo_host_tex, std::memory_order_relaxed);
    }
    p.lsh_miss_uid.fetch_add(prof_lsh_miss_uid, std::memory_order_relaxed);
    p.lsh_miss_write.fetch_add(prof_lsh_miss_write, std::memory_order_relaxed);
    p.lsh_miss_cb2.fetch_add(prof_lsh_miss_cb2, std::memory_order_relaxed);
    p.lsh_miss_dyn.fetch_add(prof_lsh_miss_dyn, std::memory_order_relaxed);
    p.lsh_miss_other.fetch_add(prof_lsh_miss_other, std::memory_order_relaxed);
    p.prep_ops.fetch_add(prof_prep_ops, std::memory_order_relaxed);
    p.prep_expanded.fetch_add(prof_prep_expanded, std::memory_order_relaxed);
    p.prep_state.fetch_add(prof_state_ticks, std::memory_order_relaxed);
    p.prep_write.fetch_add(prof_write_ticks, std::memory_order_relaxed);
    p.prep_draw.fetch_add(prof_draw_ticks, std::memory_order_relaxed);
    p.stage_buffer.fetch_add(prof_stage_buffer_ticks, std::memory_order_relaxed);
    p.prep_validate.fetch_add(prof_validate_ticks, std::memory_order_relaxed);
    p.subpage_uploads.fetch_add(plan.prof_subpage_uploads, std::memory_order_relaxed);
    p.decode_reallocs.fetch_add(prof_decode_reallocs, std::memory_order_relaxed);
    p.stage_ubo.fetch_add(prof_stage_ubo_ticks, std::memory_order_relaxed);
    p.stage_ssbo.fetch_add(prof_stage_ssbo_ticks, std::memory_order_relaxed);
    p.texture_prepare.fetch_add(prof_texture_prepare_ticks, std::memory_order_relaxed);
    p.buffer_stage.fetch_add(plan.prof_buffer_stage_ticks, std::memory_order_relaxed);
    p.buf_find.fetch_add(plan.prof_buf_find_ticks, std::memory_order_relaxed);
    p.buf_subpage.fetch_add(plan.prof_buf_subpage_ticks, std::memory_order_relaxed);
    p.buf_defer.fetch_add(plan.prof_buf_defer_ticks, std::memory_order_relaxed);
    p.fin_pad_hash.fetch_add(plan.prof_fin_pad_hash_ticks, std::memory_order_relaxed);
    p.fin_pad_copy.fetch_add(plan.prof_fin_pad_copy_ticks, std::memory_order_relaxed);
    p.fin_subpage.fetch_add(plan.prof_fin_subpage_ticks, std::memory_order_relaxed);
    p.fin_drain_work.fetch_add(plan.prof_fin_drain_work_ticks, std::memory_order_relaxed);
    p.fin_drain_wait.fetch_add(plan.prof_fin_drain_wait_ticks, std::memory_order_relaxed);
    p.fin_lookup.fetch_add(plan.prof_fin_lookup_ticks, std::memory_order_relaxed);
    p.fin_page_copy.fetch_add(plan.prof_fin_page_copy_ticks, std::memory_order_relaxed);
    p.fin_subpage_copy.fetch_add(plan.prof_fin_subpage_copy_ticks, std::memory_order_relaxed);
    p.fin_lookup_copy.fetch_add(plan.prof_fin_lookup_copy_ticks, std::memory_order_relaxed);
    p.padded_unaligned.fetch_add(plan.prof_padded_unaligned, std::memory_order_relaxed);
    p.padded_short.fetch_add(plan.prof_padded_short, std::memory_order_relaxed);
    p.digest_absent.fetch_add(plan.prof_digest_absent, std::memory_order_relaxed);
    p.digest_changed.fetch_add(plan.prof_digest_changed, std::memory_order_relaxed);
    p.digest_forced.fetch_add(plan.prof_digest_forced, std::memory_order_relaxed);
    p.hash_wait.fetch_add(plan.prof_hash_wait_ticks, std::memory_order_relaxed);
}

void Backend::clear_memo(Profile* profile) noexcept {
    if (profile) { profile->m_clears.fetch_add(1, std::memory_order_relaxed); }
    for (auto& table : persist_stage_memo_) { table.clear(); }
    std::memset(stage_memo_rr_, 0, sizeof(stage_memo_rr_));
    persist_keys_.clear();
    transient_keys_.clear();
    persist_memo_descs_.clear();
    persist_memo_sample_refs_.clear();
    persist_memo_padded_refs_.clear();
    next_persist_memo_id_ = 0;
    ++persist_memo_gen_;
}

void Backend::begin_prepare(Batch& batch) noexcept {
    // Never recycle an ID in a batch. Use transient IDs until the next submission boundary.
    if (next_persist_memo_id_ >= kMaxPersistMemoIds) { clear_memo(batch.plan.profile); }
    transient_keys_.clear();
    batch.persist_memo_gen = persist_memo_gen_;
    batch.object_notify_gen = object_notify_gen_.load(std::memory_order_acquire);
}

void Backend::rollback_textures(Profile* profile) noexcept {
    submit_tex_init_.finish(false);
    persist_samples_.clear();
    clear_memo(profile);
}

void Batch::reset() noexcept {
    // The epoch invalidates ordinary hits. Only enabled batches own W24 snapshots.
    if (w24_cb2 || w24_writes) {
        for (auto& hits : last_stage_hit) {
            for (auto& last : hits.entries) {
                last.cb2_valid = last.device_inputs = false;
                last.cb2_count = last.sequence = last.write_serial = 0;
            }
        }
    }
    w24_cb2 = w24_writes = false;
    prep_cache = {};
    max_persist_memo_id = next_sample_id = 0;
    transient_memo_id = kMaxPersistMemoIds + 1;
    padded_hit_cache.fill({});
    if (!++stage_memo_epoch) {
        for (auto& hits : last_stage_hit) {
            for (auto& last : hits.entries) { last.epoch = 0; }
        }
        program_cache.fill({});
        ubo_page_cache.fill({});
        stage_memo_epoch = 1;
    }
    pipe_rev = 1;
    ssbo_bind_rev = 0;
    zero_cb = {};
    scratch = nullptr;
    arena = nullptr;
    slot_stage_sets = nullptr;
    invalidations.clear();
    // Keep the entire recording state off the Win64 stack on batch reuse.
    static const State empty;
    initial = empty;
    plan.reset();
    for (auto& stage : staged_ubo) { for (auto& binding : stage) { binding = {}; } }
    for (auto& binding : staged_vb) { binding = {}; }
    if (decode_diag) { *decode_diag = {}; }
    if (pin_diag) { *pin_diag = {}; }
    if (++pin_cache_epoch == 0) {
        pin_cache.fill({});
        if (wide_pins) { wide_pins->sets.fill({}); }
        pin_cache_epoch = 1;
    }
    objects.clear();
    shaders.clear();
    work.clear();
    stages.clear();
    descriptors.clear();
    desc_samples.clear();
    indexed_stages.clear();
    indexed_samples.clear();
    upload_levels.clear();
    uploads.clear();
    counter_slices = 0;
    counter_cursor = previous_offset = 0;
    counters.reset();
    previous_counters.reset();
    recording_started = false;
    images.clear();
    host_overrides.clear();
    failed_target_resolves.clear();
    storage_images.clear();
    samplers.clear();
    layout_rollback.clear();
    synthetic_count = 0;
    bound_present_id = {};
    present.clear();
    display_upload = {};
    rendered.clear();
    layout_mutated.clear();
    prof_decode_ticks = prof_prep_stage_ticks = prof_texture_prepare_ticks = 0;
    prof_stage_ubo_ticks = prof_stage_ssbo_ticks = 0;
    prof_stage_hit_ticks = prof_stage_handle_ticks = prof_stage_indexed_ticks = 0;
    prof_validate_ticks = prof_decode_reallocs = 0;
    prof_bind_runs = prof_run_binds = prof_bind_state = prof_bind_program = prof_bind_tex = prof_bind_vertex = 0;
    prof_tex_run_count = prof_tex_run_ops = prof_tex_run_max = 0;
    w24_first_use = w24_uid_collision = w24_serial_mismatch = 0;
    w24_cb2_reject = w24_write_reject = w24_other_reject = 0;
    w24_cb2_ubo = w24_cb2_handle = w24_cb2_changed = 0;
    w24_global_ssbo_rev = w24_device_inputs_ineligible = w24_ubo_binding_changed = w24_page_stamp_failed = 0;
    w24_write_ubo_rev = w24_write_page_overlap = w24_write_ssbo_host_tex = 0;
    prof_lsh_miss_uid = prof_lsh_miss_write = prof_lsh_miss_cb2 = prof_lsh_miss_dyn = prof_lsh_miss_other = 0;
    prof_prep_ops = prof_prep_expanded = 0;
    prof_state_ticks = prof_write_ticks = prof_draw_ticks = prof_stage_buffer_ticks = 0;
    prof_draws = prof_xfb_draws = 0;
    prof_set_hit = prof_set_miss = 0;
    prof_memo_hit = prof_memo_miss = prof_last_stage_hits = 0;
    prof_m_new = prof_m_stale = prof_m_short_bytes = 0;
    prof_m_np_host = prof_m_np_slice = prof_m_np_tex = 0;
    ++render_rev;
    error.clear();
}

bool Backend::begin(Batch& batch, VkCommandBuffer cb, std::string& error) {
    record_.pending_ssbo_bounces.clear();
    record_.memo = {};
    record_.index_batch_writes(batch);
    record_.pass.starts = 0;
    record_.upload_ticks = record_.access_ticks = record_.sets_ticks = record_.pipe_draw_ticks = 0;
    record_.targets_ticks = record_.shader_ticks = 0;
    record_.miss_first_use = record_.miss_no_id = record_.miss_layout = 0;
    record_.miss_dyn_backing = record_.dyn_back_range = record_.miss_other = 0;
    record_.dyn_back_pad = record_.dyn_back_dev = record_.dyn_back_base = 0;
    record_.dyn_back_slab = record_.dyn_back_evict = 0;
    batch.initial.state_epoch = ++record_.state_epoch;
    {
        std::lock_guard lock(target_mutex_);
        for (const auto& target : target_table_) {
            if (target.owned_image) { batch.mark_layout_mutated(target.owned_image->gva); }
            // refresh_targets can acquire a previously unresolved image at an effect point.
            if (target.id.address) {
                if (const auto* pin = batch.objects.pinned(target.id)) {
                    batch.mark_layout_mutated(std::get<asagiri_texture_desc>(**pin).address);
                }
            }
        }
    }
    batch.storage_images.clear();
    if (batch.arena) { batch.arena->updates = 0; }
    record_.resolved_samples.clear();
    record_.resolved_samples.resize(size_t(batch.next_sample_id) + 1);
    ++record_.barrier_serial;
    const size_t ids = batch.transient_memo_id > kMaxPersistMemoIds + 1
                       ? batch.transient_memo_id : size_t(batch.max_persist_memo_id) + 1;
    if (record_.memo_access.size() < ids) { record_.memo_access.resize(ids); }
    record_.transient_stage_sets.clear();
    if (auto* slot = batch.slot_stage_sets) {
        const auto dgen = resource_destroy_gen(), tgen = textures_.generation();
        if (slot->pending_reset || slot->destroy_gen != dgen || slot->tex_gen != tgen ||
            slot->memo_gen != batch.persist_memo_gen) {
            slot->reset(dgen, tgen, batch.persist_memo_gen);
        }
        if (batch.max_persist_memo_id >= slot->buckets.size()) {
            slot->buckets.resize(size_t(batch.max_persist_memo_id) + 1);
        }
        record_.transient_stage_sets.resize(batch.transient_memo_id - (kMaxPersistMemoIds + 1));
    } else {
        // Standalone command recordings have no persistent owner.
        record_.transient_stage_sets.resize(ids);
    }
    batch.previous_counters = feedback_counters_;
    batch.previous_offset = counter_offset_;
    batch.recording_started = true;
    shaders_.collect();
    BatchTimer timer(batch.plan.profile != nullptr, record_.upload_ticks);
    if (!init_constants(error) || !buffers.upload(batch.plan, cb, error, constants_buffer())) { return false; }
    if (batch.counter_slices && !init_feedback(batch, cb, error)) { return false; }
    return hoist_uploads(batch, cb, error);
}

bool Backend::record(Batch& batch, VkCommandBuffer cb, State& state, const DecodedStream& stream,
                     DecodedListRange list, std::string& error) {
    record_.shadow.invalidate_graphics();
    struct Close {
        RecordContext& ctx;
        const VulkanLoader& vk;
        VkCommandBuffer cb;
        Profile* profile;
        // Time the replay loop once, excluding all nested draw/dispatch slices.
        // State-only recordings skip begin()/finish(), so take deltas here.
        uint64_t nested() const {
            return ctx.access_ticks + ctx.sets_ticks + ctx.pipe_draw_ticks + ctx.targets_ticks + ctx.shader_ticks;
        }
        uint64_t before = profile ? nested() : 0, ops = 0;
        BatchTimer timer{profile != nullptr, ops};
        ~Close() {
            if (profile) {
                timer.finish(nested() - before);
                profile->rec_ops.fetch_add(ops, std::memory_order_relaxed);
            }
            ctx.barrier(vk, cb);
        }
    } close{record_, *vk_, cb, batch.plan.profile};
    const VkRecordContext context{cb, vk_->commands, nullptr, nullptr, &batch.host_overrides};
    const InlineUpdate update{state, nullptr, error};
    auto replay_bind = [&](const auto& b) {
        // Only private replay can skip a redundant VB bind. Never
        // clear an earlier dirty bit or hide a source/mask change.
        if (b.kind == 2 && b.slot < kMaxVertexStreams) {
            const auto& old = state.bindings.vb[b.slot];
            if (old.addr == b.addr && old.size == b.size &&
                bool(state.bindings.vb_mask & (1u << b.slot)) == bool(b.size)) { return; }
        }
        if (b.kind == 2 || b.kind == 3) { apply_buffer(state, b); }
    };
    for (const auto& compact : std::span(stream.ops).subspan(list.op_begin, list.op_count)) {
        const auto index = compact.work_index;
        bool changed;
        const bool expanded = compact.needs_expansion();
        switch (expanded ? 0 : compact.code) {
            case kNvnOpSetViewport: update.apply(compact.copy_inline<Viewport>()); continue;
            case kNvnOpSetScissor: update.apply(compact.copy_inline<Scissor>()); continue;
            case kNvnOpSetStencil: update.apply(compact.copy_inline<Stencil>()); continue;
            case kNvnOpSetBlendColor: update.apply(compact.copy_inline<BlendColor>()); continue;
            case kNvnOpSetAlphaRef: update.apply(compact.copy_inline<AlphaRef>()); continue;
            case kNvnOpSetDepthRange: update.apply(compact.copy_inline<DepthRange>()); continue;
            case kNvnOpSetRaster: update.apply(compact.raster()); continue;
            case kBindBufferRun: {
                const auto [first, count] = compact.bind_run;
                for (const auto& b : std::span(stream.binds).subspan(first, count)) { replay_bind(b); }
                continue;
            }
            case kNvnOpBindBuffer: replay_bind(compact_binding(compact)); continue;
            // Only the submitter publishes queue state. Work already owns
            // the shaders and descriptor inputs for this private replay.
            case kNvnOpBindTexture:
            case kBindTextureRun:
            case kNvnOpBindImage:
            case kNvnOpSetTexturePool:
            case kNvnOpSetSamplerPool:
            case kNvnOpBindProgram:
                continue;
            case kNvnOpBindState:
                if (apply_compact_bind_state(state, compact, stream, changed, error)) { continue; }
                break;
            case kNvnOpBindVertexAttrib:
            case kNvnOpBindVertexStream:
                if (apply_compact_vertex(state, compact, stream, changed, error)) { continue; }
                break;
            case kNvnOpDraw:
                // Prepare omits Work for empty draws and clears, before changing queue state.
                if (index == kNoWorkIndex ||
                    render(batch, batch.work[index], cb, state, compact.copy_inline<Draw>(), error)) { continue; }
                break;
            case kNvnOpClearColor:
                if (index == kNoWorkIndex ||
                    render(batch, batch.work[index], cb, state, compact.copy_inline<ClearColor>(), error)) { continue; }
                break;
            case kNvnOpClearDepthStencil:
                if (index == kNoWorkIndex ||
                    render(batch, batch.work[index], cb, state, compact.copy_inline<ClearDepthStencil>(), error)) {
                    continue;
                }
                break;
            case kNvnOpBarrier:
                record_.barrier(*vk_, cb);
                if (record_barrier(context, compact.copy_inline<Barrier>(), error)) { continue; }
                break;
            case kNvnOpTransformFeedback:
                if (record_feedback(batch, cb, batch.work[index], compact.copy_inline<TransformFeedback>(), error)) {
                    continue;
                }
                break;
            case kNvnOpResetCounter: continue;
            case kNvnOpReportCounter:
            case kNvnOpReportValue: {
                // Values and timestamps were frozen at prepare time.
                const auto& data = batch.work[index].buffer;
                const auto dst = data.dst;
                const auto* buffer = buffers.resolve_raw(dst);
                if (buffer && dst.size && dst.size <= 16 && !(dst.size & 3) &&
                    !((dst.address - buffer->start) & 3) && !record_.overlaps_any(dst)) {
                    const auto* w = data.words;
                    record_.defer_control(dst);
                    record_.pending_xfb_updates.push_back({buffer->buffer, dst.address - buffer->start,
                                                           uint32_t(dst.size), {w[0], w[1], w[2], w[3]}});
                    continue;
                }
                record_.barrier(*vk_, cb);
                if (!record_report(data, buffers, batch.plan, *vk_, cb, error)) { break; }
                record_.transfer(dst, {});
                continue;
            }
            default: {
                if (record_expanded(batch, cb, state, compact, stream, error)) { continue; }
                break;
            }
        }
        error = "offset " + std::to_string(compact.offset) + ": " + op_code_name(compact.code) + " (code " +
                std::to_string(compact.code) + "): " + error;
        return false;
    }
    return true;
}

bool Backend::record_expanded(Batch& batch, VkCommandBuffer cb, State& state, const CompactOp& compact,
                              const DecodedStream& stream, std::string& error) {
    if (batch.decode_diag) { ++batch.decode_diag->record_expanded; }
    Op op;
    compact.expand(stream, op);
    if (compact.work_index == kNoWorkIndex) {
        if (op.code != kNvnOpDispatch) { update_queue_state(state, op); }
        return true;
    }
    auto& work = batch.work[compact.work_index];
    if (op.code == kNvnOpBindTargetName) {
        if (work.target_resolved) { bind_target(batch, std::get<BindTargetName>(op.value)); }
        else { callbacks_.log(user_, ASAGIRI_LOG_WARNING, "unresolved target texture"); }
        return true;
    }
    if (work.is_effect_point) {
        fire_effect_point(batch, cb, std::get<EffectPoint>(op.value));
        // A reentrant release can import a new image layout without going through move().
        ++record_.image_layout_rev;
        ++record_.effect_point_rev;
        return true;
    }
    if (buffer_op(op.code)) {
        const Span dst = work.buffer.dst;
        Span src;
        if (op.code == kNvnOpUpdateUniform || op.code == kNvnOpClearBuffer || op.code == kNvnOpCopyBuffer) {
            record_.before_transfer(*vk_, cb, dst, true);
            if (const auto* copy = std::get_if<CopyBuffer>(&op.value)) {
                src = {copy->src, dst.size};
                record_.before_transfer(*vk_, cb, src, false);
            }
        } else {
            record_.barrier(*vk_, cb);
        }
        if (!record_buffer_op(op, work.buffer, buffers, batch.plan, *vk_, cb, error)) { return false; }
        record_.transfer(dst, src);
        return true;
    }
    if (op.code == kNvnOpClearTexture || op.code == kNvnOpCopyTexture) {
        record_.barrier(*vk_, cb);
        return transfer(batch, work, cb, op, error);
    }
    return render_dispatch(batch, work, cb, state, std::get<Dispatch>(op.value), error);
}

void Backend::finish(Batch& batch, bool submitted) {
    record_.memo = {};
    // Only the current batch and its slot may retain leases after recording.
    for (auto& sample : record_.resolved_samples) {
        sample.image.reset();
        sample.sampler.reset();
    }
    if (auto* p = batch.plan.profile; p && batch.recording_started) {
        p->memo_hit.fetch_add(batch.prof_memo_hit, std::memory_order_relaxed);
        p->memo_miss.fetch_add(batch.prof_memo_miss, std::memory_order_relaxed);
        p->rec_set_hit.fetch_add(batch.prof_set_hit, std::memory_order_relaxed);
        p->rec_set_miss.fetch_add(batch.prof_set_miss, std::memory_order_relaxed);
        p->hash_bytes.fetch_add(batch.plan.hash_bytes, std::memory_order_relaxed);
        p->upload_bytes.fetch_add(batch.plan.upload_bytes, std::memory_order_relaxed);
        p->vk_updates.fetch_add(batch.arena ? batch.arena->updates : 0, std::memory_order_relaxed);
        p->rec_passes.fetch_add(record_.pass.starts, std::memory_order_relaxed);
        p->rec_upload.fetch_add(record_.upload_ticks, std::memory_order_relaxed);
        p->rec_access.fetch_add(record_.access_ticks, std::memory_order_relaxed);
        p->rec_sets.fetch_add(record_.sets_ticks, std::memory_order_relaxed);
        p->rec_pipe_draw.fetch_add(record_.pipe_draw_ticks, std::memory_order_relaxed);
        p->rec_targets.fetch_add(record_.targets_ticks, std::memory_order_relaxed);
        p->rec_shader.fetch_add(record_.shader_ticks, std::memory_order_relaxed);
        p->miss_first_use.fetch_add(record_.miss_first_use, std::memory_order_relaxed);
        p->miss_no_id.fetch_add(record_.miss_no_id, std::memory_order_relaxed);
        p->miss_layout.fetch_add(record_.miss_layout, std::memory_order_relaxed);
        p->miss_dyn_backing.fetch_add(record_.miss_dyn_backing, std::memory_order_relaxed);
        p->miss_other.fetch_add(record_.miss_other, std::memory_order_relaxed);
        p->dyn_back_range.fetch_add(record_.dyn_back_range, std::memory_order_relaxed);
        p->dyn_back_pad.fetch_add(record_.dyn_back_pad, std::memory_order_relaxed);
        p->dyn_back_dev.fetch_add(record_.dyn_back_dev, std::memory_order_relaxed);
        p->dyn_back_base.fetch_add(record_.dyn_back_base, std::memory_order_relaxed);
        p->dyn_back_slab.fetch_add(record_.dyn_back_slab, std::memory_order_relaxed);
        p->dyn_back_evict.fetch_add(record_.dyn_back_evict, std::memory_order_relaxed);
    }
    textures_.finish_recording(submitted);
    if (!submitted && batch.recording_started) {
        for (auto it = batch.layout_rollback.rbegin(); it != batch.layout_rollback.rend(); ++it) {
            it->first->layout = std::move(it->second);
        }
        feedback_counters_ = batch.previous_counters;
        counter_offset_ = batch.previous_offset;
    }
    batch.layout_rollback.clear();
    if (!submitted && !batch.present.empty()) { recycle_present(batch.present.front().image); }
    buffers.finish(batch.plan, submitted);
}

} // namespace asagiri_res
