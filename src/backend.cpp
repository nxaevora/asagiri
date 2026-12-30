// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "backend.h"

#include <bit>

#include <algorithm>
#include <cstring>

namespace asagiri_res {
using namespace asagiri_op;
using namespace asagiri_vk;

namespace {
// Both passes must skip empty work before pinning attachments or changing their tracked contents.
bool no_work(const State& state, const Op& op) {
    const auto& fb = state.framebuffer;
    switch (op.code) {
        case kNvnOpClearDepthStencil: {
            const auto& clear = std::get<ClearDepthStencil>(op.value);
            return !fb.depth.texture || (!clear.depth_enable && !(clear.stencil_mask & 0xffu));
        }
        case kNvnOpClearColor: {
            const auto& clear = std::get<ClearColor>(op.value);
            return !clear.mask || (clear.index < kMaxRenderTargets &&
                                   (clear.index >= fb.count || !fb.color[clear.index].texture));
        }
        case kNvnOpDraw: return empty_draw(std::get<Draw>(op.value));
        case kNvnOpDispatch: {
            const auto& d = std::get<Dispatch>(op.value);
            return !d.x || !d.y || !d.z;
        }
        default: return false;
    }
}

bool buffer_op(uint32_t code) {
    return code == kNvnOpReportCounter || code == kNvnOpResetCounter ||
           (code >= kNvnOpSignalEvent && code <= kNvnOpUpdateUniform);
}

bool fail(std::string& error, const char* reason) {
    error = reason;
    return false;
}

} // namespace

Batch::~Batch() {
    if (pool) { vk->destroyDescriptorPool(device, pool, nullptr); }
    for (auto view : texel_views) { vk->destroyBufferView(device, view, nullptr); }
}

Backend::~Backend() {
    pipelines_.reset();
    shaders_.shutdown();
    presents_.clear();
    textures_.shutdown();
}

void Backend::init(VkDevice device, const VulkanLoader& vk, const asagiri_create_info& info,
                   asagiri_objects::Cache& cache) {
    device_ = device;
    vk_ = &vk;
    user_ = info.user_data;
    callbacks_ = info.callbacks;
    objects_ = &cache;
    memory_.init(device, &vk, info.host_memory_type_index, info.host_memory_coherent);
    staging.init(device, &vk, &memory_);
    buffers.init(device, &vk, &memory_, &staging);
    textures_.init(device, &vk, &memory_);
    shaders_.init(device, &vk);
    pipelines_.init(vk, device);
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

void Backend::drain_invalidations() {
    std::lock_guard lock(invalid_mutex_);
    for (const auto span : invalid_) { textures_.invalidate(span.address, span.size); }
    invalid_.clear();
}

bool Backend::pin(Batch& batch, asagiri_objects::Identity id, std::string& error) {
    if (const char* reason = objects_->pin(id, callbacks_, user_, batch.objects)) { return fail(error, reason); }
    return true;
}

bool Backend::prepare(Batch& batch, QueueState& candidate, CompactOp& compact,
                      const DecodedStream& stream, std::string& error) {
    Op op;
    compact.expand(stream, op);
    auto add_work = [&]() -> Work& {
        compact.work_index = uint32_t(batch.work.size());
        return batch.work.emplace_back();
    };
    auto& state = candidate.state;
    if (no_work(state, op)) { return true; }
    if (const char* reason = objects_->capture(op, callbacks_, user_, batch.objects)) { return fail(error, reason); }
    if (op.code == kNvnOpTransformFeedback) {
        return prepare_feedback(batch, candidate, add_work(), std::get<TransformFeedback>(op.value), error);
    }
    if (op.code == kNvnOpBindBuffer) {
        const auto& binding = std::get<BindBuffer>(op.value);
        if (binding.kind == 3 && (binding.stage || binding.slot >= kMaxXfbStreams)) {
            return fail(error, "invalid transform feedback buffer slot or stage");
        }
    }
    if (op.code == kNvnOpBindProgram) {
        const auto& program = std::get<BindProgram>(op.value);
        if (program.stage_mask & 1) { candidate.feedback_stride = feedback_stride(program); }
    }
    if (buffer_op(op.code)) {
        return prepare_buffer_op(op, candidate.counters, add_work().buffer, buffers, batch.plan,
                                 batch.objects, callbacks_, user_, error);
    }
    if (op.code == kNvnOpClearTexture || op.code == kNvnOpCopyTexture) {
        auto& work = add_work();
        const auto* copy = std::get_if<CopyTexture>(&op.value);
        const auto& dest = copy ? copy->dst : std::get<ClearTexture>(op.value).target;
        const auto* region = copy ? copy->dst_region : std::get<ClearTexture>(op.value).region;
        const asagiri_objects::Identity id{ASAGIRI_OBJECT_TEXTURE, dest.texture, dest.generation};
        if (!id.address || (copy && !copy->src.texture)) { return fail(error, "missing transfer texture"); }
        if (copy && !prepare_upload(batch, {ASAGIRI_OBJECT_TEXTURE, copy->src.texture, copy->src.generation},
                                    work.upload, error)) { return false; }
        const auto& desc = std::get<asagiri_texture_desc>(*batch.objects.at(id));
        if ((region[0] || region[1] || region[2] || region[3] != desc.width || region[4] != desc.height ||
             region[5] != std::max(1u, desc.depth)) && !prepare_upload(batch, id, work.dst_upload, error)) {
            return false;
        }
        batch.mark_rendered(desc.address);
        return true;
    }
    if (op.code == kNvnOpDispatch) {
        auto& work = add_work();
        const auto& d = std::get<Dispatch>(op.value);
        if (d.x > 65535 || d.y > 65535 || d.z > 65535) { return fail(error, "oversized dispatch"); }
        return prepare_stage(batch, work, state, 5, nullptr, error);
    }
    if (op.code != kNvnOpClearColor && op.code != kNvnOpClearDepthStencil && op.code != kNvnOpDraw) {
        const auto check = validate_submission_op(vk_->commands, op);
        if (check.code != VkRecordResultCode::Ok) { error = check.error; return false; }
        update_queue_state(state, op);
        return true;
    }
    auto& work = add_work();
    if (op.code == kNvnOpDraw) {
        const auto& draw = std::get<Draw>(op.value);
        if (draw.kind > kDrawKindIndexedInstanced || (draw.kind >= kDrawKindIndexed && draw.type > 2)) {
            return fail(error, "unsupported draw kind or index format");
        }
        update_queue_state(state, op);
    }
    const auto& fb = state.framebuffer;
    bool any = false;
    auto target = [&](const Target& t) {
        if (!t.texture) { return true; }
        any = true;
        const asagiri_objects::Identity id{ASAGIRI_OBJECT_TEXTURE, t.texture, t.generation};
        if (!pin(batch, id, error)) { return false; }
        batch.mark_rendered(std::get<asagiri_texture_desc>(*batch.objects.at(id)).address);
        return true;
    };
    const bool discard = op.code == kNvnOpDraw && state.pipeline.raster.discard;
    if (!discard) {
        for (uint32_t i = 0; i < fb.count; ++i) {
            if (!target(fb.color[i])) { return false; }
        }
        if (!target(fb.depth)) { return false; }
        if (!any && !candidate.capturing) { return fail(error, "missing render targets"); }
    }
    if (op.code != kNvnOpDraw) { return true; }
    const auto& draw = std::get<Draw>(op.value);
    if (draw.mode == 7 || draw.mode == 8) { return fail(error, "quad expansion is unsupported"); }
    if (!batch.zero.valid()) {
        if (!staging.allocate(batch.plan.serial, 65536, 256, batch.zero, error)) { return false; }
        std::memset(batch.zero.mapped, 0, 65536);
        const uint32_t constant[] = {0, 0, 0, 0x3f800000, 0, 0, 0, 1};
        std::memcpy(batch.zero.mapped + 65504, constant, sizeof(constant));
    }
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
    const auto mask = work.stages.view(batch.stages).front().shader->bindings.header.in_mask;
    for (unsigned bits = state.bindings.vb_mask; bits; bits &= bits - 1) {
        const uint32_t slot = std::countr_zero(bits);
        const auto& b = state.bindings.vb[slot];
        BufferBinding binding{};
        binding.slot = slot;
        binding.addr = b.addr;
        binding.size = b.size;
        if (!prepare_vertex(batch, state.pipeline.vertex_layout, mask, binding, error)) { return false; }
    }
    if (candidate.capturing && !prepare_capture(batch, work, state, error)) { return false; }
    ++candidate.counters.draws;
    return true;
}

bool Backend::begin(Batch& batch, VkCommandBuffer cb, std::string& error) {
    batch.vk = vk_;
    batch.device = device_;
    shaders_.collect();
    return allocate_pool(batch, error) && buffers.upload(batch.plan, cb, error);
}

bool Backend::record(Batch& batch, VkCommandBuffer cb, State& state, const DecodedStream& stream,
                     DecodedListRange list, std::string& error) {
    PushState push;
    const VkRecordContext context{cb, vk_->commands};
    Op op;
    for (const auto& compact : std::span(stream.ops).subspan(list.op_begin, list.op_count)) {
        compact.expand(stream, op);
        if (no_work(state, op)) { continue; }
        if (compact.work_index == kNoWorkIndex) {
            // The pipeline re-emits all draw state for viewport zero. Avoid multiViewport state on single-view devices.
            if ((op.code == kNvnOpSetViewport && std::get<Viewport>(op.value).index) ||
                (op.code == kNvnOpSetDepthRange && std::get<DepthRange>(op.value).index) ||
                (op.code == kNvnOpSetScissor && std::get<Scissor>(op.value).index)) {
                update_queue_state(state, op);
                continue;
            }
            const auto result = record_command_list(context, state, &op, 1, false);
            if (result.code == VkRecordResultCode::Ok) { continue; }
            error = result.error;
        } else {
            auto& work = batch.work[compact.work_index];
            if (op.code == kNvnOpTransformFeedback) {
                if (record_feedback(batch, cb, work, std::get<TransformFeedback>(op.value), error)) { continue; }
            } else if (buffer_op(op.code)) {
                if (record_buffer_op(op, work.buffer, buffers, batch.plan, *vk_, cb, error)) { continue; }
            } else if (op.code == kNvnOpClearTexture || op.code == kNvnOpCopyTexture) {
                if (transfer(batch, work, cb, op, error)) { continue; }
            } else if (render(batch, work, cb, state, op, push, error)) {
                continue;
            }
        }
        error = "offset " + std::to_string(op.offset) + ": " + op_code_name(op.code) + " (code " +
                std::to_string(op.code) + "): " + error;
        return false;
    }
    return true;
}

void Backend::finish(Batch& batch, bool submitted) {
    textures_.finish_recording(submitted);
    if (!submitted) {
        for (auto& [image, layout] : batch.layouts) { image->layout = std::move(layout); }
    }
    batch.layouts.clear();
    buffers.finish(batch.plan, submitted);
}

} // namespace asagiri_res
