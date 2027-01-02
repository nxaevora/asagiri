// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "backend.h"

#include <algorithm>
#include <bit>

namespace asagiri_res {
namespace {
using namespace asagiri_op;
constexpr uint32_t kBegin = 0, kEnd = 1, kPause = 2, kResume = 3;
constexpr uint32_t kWord = sizeof(uint32_t);
constexpr uint32_t kCounts = kMaxXfbStreams * kWord;

bool fail(std::string& error, const char* reason) {
    error = reason;
    return false;
}
// Vulkan fetches the initial byte counts at DRAW_INDIRECT, then writes them at transform feedback.
void counters_ready(const VulkanLoader& vk, VkCommandBuffer cb) {
    VkMemoryBarrier ready{};
    ready.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    ready.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    ready.dstAccessMask = VK_ACCESS_TRANSFORM_FEEDBACK_COUNTER_READ_BIT_EXT |
                          VK_ACCESS_TRANSFORM_FEEDBACK_COUNTER_WRITE_BIT_EXT | VK_ACCESS_TRANSFORM_FEEDBACK_WRITE_BIT_EXT |
                          VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    vk.cmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT |
                          VK_PIPELINE_STAGE_TRANSFORM_FEEDBACK_BIT_EXT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                          0, 1, &ready, 0, nullptr, 0, nullptr);
}

void counters_to_transfer(const VulkanLoader& vk, VkCommandBuffer cb, VkPipelineStageFlags extra = 0) {
    VkMemoryBarrier ready{};
    ready.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    ready.srcAccessMask = VK_ACCESS_TRANSFORM_FEEDBACK_COUNTER_WRITE_BIT_EXT | VK_ACCESS_TRANSFORM_FEEDBACK_WRITE_BIT_EXT;
    ready.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vk.cmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFORM_FEEDBACK_BIT_EXT | extra, VK_PIPELINE_STAGE_TRANSFER_BIT,
                          0, 1, &ready, 0, nullptr, 0, nullptr);
}
} // namespace

bool Backend::prepare_feedback(Batch& batch, QueueState& candidate, Work& work, const TransformFeedback& op,
                               std::string& error) {
    if (!vk_->has_transform_feedback) { return fail(error, "VK_EXT_transform_feedback is unavailable"); }
    if ((op.address & 3) || op.address > UINT64_MAX - kWord - kCounts) {
        return fail(error, "invalid transform feedback control address");
    }
    auto& control = work.buffer;
    switch (op.kind) {
        case kBegin: {
            ++batch.counter_slices;
            candidate.capturing = candidate.feedback_initialized = true;
            if (!op.address) { return true; }
            // The begin macro stores stream zero's stride in word zero. The shader decorations
            // supply it when the bind has no raw control packet or native stage records.
            auto stride = candidate.feedback_stride;
            const auto& vs = candidate.state.bindings.active_program[0];
            if (!stride && vs.program) {
                const asagiri_vk::ShaderKey key{vs.program, vs.generation, 0, vs.set_ns};
                auto& slot = batch.program_slot(key);
                if (!slot.shader) {
                    slot.shader = shaders_.capture(key, callbacks_, user_, batch.shaders, error).get();
                    if (!slot.shader) { return false; }
                }
                stride = slot.shader->feedback_stride;
            }
            control.words[0] = stride;
            control.dst = {op.address, kWord};
            return batch.plan.write_inline(control.dst, control.words, error, true);
        }
        case kPause:
        case kEnd:
            candidate.capturing = false;
            if (!op.address) { return true; }
            control.dst = {op.address + kWord, kCounts};
            if (!candidate.feedback_initialized) { return fail(error, "missing transform feedback begin"); }
            return batch.plan.write(control.dst, error);
        case kResume:
            if (op.address) { ++batch.counter_slices; }
            if (!op.address && !candidate.feedback_initialized) {
                return fail(error, "missing transform feedback counters");
            }
            candidate.capturing = candidate.feedback_initialized = true;
            if (!op.address) { return true; }
            control.dst = {op.address + kWord, kCounts};
            return buffers.stage(batch.plan, control.dst, "feedback counters", callbacks_, user_, error);
        default: return fail(error, "invalid transform feedback operation");
    }
}

bool Backend::prepare_capture(Batch& batch, Work& work, const State& state, std::string& error) {
    const auto mask = work.stages.view(batch.stages).front().shader->feedback_mask;
    if (!mask) { return fail(error, "vertex shader lacks transform feedback outputs"); }
    for (unsigned bits = mask & state.bindings.xfb_mask; bits; bits &= bits - 1) {
        const auto slot = std::countr_zero(bits);
        const auto& b = state.bindings.xfb[slot];
        if (!b.addr) { continue; }
        if (b.addr & 3) { return fail(error, "unaligned transform feedback buffer"); }
        const Span output{b.addr, b.size};
        // A capture can be partial. Preserve untouched bytes and previous GPU writes, including
        // those of a paused capture, before giving the range to the new writer.
        if (!buffers.stage(batch.plan, output, "transform feedback", callbacks_, user_, error) ||
            !batch.plan.write(output, error)) { return false; }
        work.feedback_mask |= 1u << slot;
    }
    return true;
}

bool Backend::init_feedback(Batch& batch, VkCommandBuffer cb, std::string& error) {
    const VkDeviceSize bytes = VkDeviceSize(batch.counter_slices) * 2 * kCounts;
    batch.counters = batch.scratch->allocate(buffers, batch.plan, bytes, 16, batch.counter_cursor, error);
    if (!batch.counters) { return false; }
    vk_->cmdFillBuffer(cb, batch.counters->buffer, batch.counter_cursor, bytes, 0);
    counters_ready(*vk_, cb);
    return true;
}

void RecordContext::flush_xfb_control(const VulkanLoader& vk, VkCommandBuffer cb) {
    if (pending_xfb_updates.empty() && pending_xfb_copies.empty()) {
        // A failed allocation can leave a span without a queued command.
        if (!pending_xfb_spans.empty()) {
            pending_xfb_spans.clear();
            ++written_rev;
        }
        return;
    }
    pass.end(vk, cb);
    // Deferred writes bypass before_transfer(). Their guest spans are disjoint,
    // but an indexed vertex binding can extend over them in the same VkBuffer.
    // WAR only needs execution ordering, once for the entire pending batch.
    const auto vertex = sources & VK_PIPELINE_STAGE_VERTEX_INPUT_BIT;
    if (std::any_of(pending_xfb_copies.begin(), pending_xfb_copies.end(),
                    [](const auto& copy) { return copy.need_xfb_barrier; })) {
        counters_to_transfer(vk, cb, vertex);
    } else if (vertex) {
        vk.cmdPipelineBarrier(cb, vertex, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 0, nullptr);
    }
    for (const auto& u : pending_xfb_updates) {
        vk.cmdUpdateBuffer(cb, u.dst, u.offset, u.size, u.words);
    }
    std::array<VkBufferCopy, 64> regions;
    for (size_t i = 0; i < pending_xfb_copies.size();) {
        const auto& first = pending_xfb_copies[i];
        uint32_t count = 0;
        while (i < pending_xfb_copies.size() && count < regions.size()) {
            const auto& copy = pending_xfb_copies[i];
            if (copy.src != first.src || copy.dst != first.dst) { break; }
            regions[count++] = {copy.src_offset, copy.dst_offset, kCounts};
            ++i;
        }
        vk.cmdCopyBuffer(cb, first.src, first.dst, count, regions.data());
    }
    // Only barrier() drains the queue. It orders every transfer immediately, so
    // no interval insertion or allocation is needed in the recording destructor.
    sources |= VK_PIPELINE_STAGE_TRANSFER_BIT;
    writes |= VK_ACCESS_TRANSFER_WRITE_BIT;
    pending_xfb_updates.clear();
    pending_xfb_copies.clear();
    pending_xfb_spans.clear();
    ++written_rev;
}

bool Backend::record_feedback(Batch& batch, VkCommandBuffer cb, const Work& work, const TransformFeedback& op,
                              std::string& error) {
    // Independent captures use disjoint counter words. A resume continues the previous slice,
    // even when a queue submission boundary separates the pause from the resume.
    if (op.kind == kBegin || (op.kind == kResume && op.address)) {
        feedback_counters_ = batch.counters;
        counter_offset_ = batch.counter_cursor;
        batch.counter_cursor += 2 * kCounts;
        record_.counters_written = false;
    }
    if (op.kind == kPause || (op.kind == kResume && !op.address && !record_.pending_xfb_copies.empty())) {
        if (!record_.pending_xfb_spans.empty()) { record_.barrier(*vk_, cb); }
    }
    if (!op.address) { return true; }
    if (!feedback_counters_) { return fail(error, "missing transform feedback counters"); }
    batch.plan.pin(feedback_counters_);
    const auto counters = feedback_counters_->buffer;
    const auto span = work.buffer.dst;
    const auto control = buffers.resolve_raw(span);
    if (!control) { return fail(error, "missing transform feedback control buffer"); }
    const auto offset = span.address - control->start;
    if (op.kind == kBegin || op.kind == kEnd) {
        if (!record_.overlaps_any(span)) {
            record_.defer_control(span);
            if (op.kind == kBegin) {
                record_.pending_xfb_updates.push_back({control->buffer, offset, kWord, {work.buffer.words[0]}});
            } else {
                record_.pending_xfb_copies.push_back({counters, control->buffer, counter_offset_, offset,
                                                      record_.counters_written});
                record_.counters_written = true;
            }
            return true;
        }
        record_.barrier(*vk_, cb);
    }
    record_.before_transfer(*vk_, cb, span, op.kind != kResume);
    if (op.kind == kBegin) {
        vk_->cmdUpdateBuffer(cb, control->buffer, offset, kWord, work.buffer.words);
    } else if (op.kind == kResume) {
        const VkBufferCopy region{offset, counter_offset_, kCounts};
        vk_->cmdCopyBuffer(cb, control->buffer, counters, 1, &region);
        counters_ready(*vk_, cb);
        record_.transfer({}, span);
        return true;
    } else {
        if (record_.counters_written) { counters_to_transfer(*vk_, cb); }
        const VkBufferCopy region{counter_offset_, offset, kCounts};
        vk_->cmdCopyBuffer(cb, counters, control->buffer, 1, &region);
        // An addressless resume must not overwrite counters still being copied out.
        record_.counters_written = true;
    }
    record_.transfer(span, {});
    return true;
}

bool Backend::preserve_feedback(Batch& batch, VkCommandBuffer cb, std::string& error) {
    // A later addressless resume may arrive after this slot has been reused.
    if (!batch.counters || feedback_counters_ != batch.counters) { return true; }
    if (!carry_counters_) {
        carry_counters_ = buffers.scratch(batch.plan, 64, error);
        if (!carry_counters_) { return false; }
    }
    // The recording close barrier already orders all counter writes before this copy.
    const VkBufferCopy region{counter_offset_, 0, 2 * kCounts};
    vk_->cmdCopyBuffer(cb, feedback_counters_->buffer, carry_counters_->buffer, 1, &region);
    counters_ready(*vk_, cb);
    feedback_counters_ = carry_counters_;
    counter_offset_ = 0;
    return true;
}

bool Backend::capture_draw(VkCommandBuffer cb, State& state, const Draw& draw, uint32_t mask, std::string& error) {
    const uint32_t count = std::bit_width(mask);
    VkBuffer outputs[kMaxXfbStreams]{}, counters[kMaxXfbStreams]{};
    VkDeviceSize offsets[kMaxXfbStreams]{}, sizes[kMaxXfbStreams]{}, counter_offsets[kMaxXfbStreams]{};
    for (uint32_t slot = 0; slot < count; ++slot) {
        if (mask & (1u << slot)) { continue; }
        outputs[slot] = feedback_counters_->buffer;
        offsets[slot] = counter_offset_ + kCounts + slot * kWord;
        sizes[slot] = kWord;
    }
    for (unsigned bits = mask & state.bindings.xfb_mask; bits; bits &= bits - 1) {
        const auto slot = std::countr_zero(bits);
        const auto& b = state.bindings.xfb[slot];
        const auto dst = buffers.resolve_raw({b.addr, b.size});
        if (!dst) { return fail(error, "missing transform feedback buffer"); }
        outputs[slot] = dst->buffer;
        offsets[slot] = b.addr - dst->start;
        sizes[slot] = b.size;
        counters[slot] = feedback_counters_->buffer;
        counter_offsets[slot] = counter_offset_ + slot * kWord;
    }
    // Pause inside the pass so another draw can resume from the GPU byte counts.
    vk_->cmdBindTransformFeedbackBuffersEXT(cb, 0, count, outputs, offsets, sizes);
    vk_->cmdBeginTransformFeedbackEXT(cb, 0, count, counters, counter_offsets);
    asagiri_vk::emit_draw(vk_->commands, cb, draw);
    vk_->cmdEndTransformFeedbackEXT(cb, 0, count, counters, counter_offsets);
    return true;
}

} // namespace asagiri_res
