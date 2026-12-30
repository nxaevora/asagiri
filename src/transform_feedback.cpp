// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "backend.h"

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

void counters_to_transfer(const VulkanLoader& vk, VkCommandBuffer cb) {
    VkMemoryBarrier ready{};
    ready.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    ready.srcAccessMask = VK_ACCESS_TRANSFORM_FEEDBACK_COUNTER_WRITE_BIT_EXT | VK_ACCESS_TRANSFORM_FEEDBACK_WRITE_BIT_EXT;
    ready.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vk.cmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFORM_FEEDBACK_BIT_EXT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                          0, 1, &ready, 0, nullptr, 0, nullptr);
}
} // namespace

uint32_t Backend::feedback_stride(const BindProgram& program) {
    // The first TRANSFORM_FEEDBACK_CONTROL packet contains stream, component count, byte stride.
    constexpr uint32_t kStreamZero = 0x200301c0;
    for (uint32_t i = 0; i + 3 < program.word_count; ++i) {
        if (program.words[i] == kStreamZero) { return program.words[i + 3]; }
    }
    for (uint32_t i = 0; i < program.stage_count; ++i) {
        const auto& stage = program.stages[i];
        if (stage.stage) { continue; }
        for (uint32_t j = 0; j < stage.xfb_count; ++j) {
            if (!stage.xfb[j].buffer_index) { return stage.xfb[j].stride; }
        }
    }
    return 0;
}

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
                if (!shaders_.capture(key, callbacks_, user_, batch.shaders, error)) { return false; }
                stride = batch.shaders.at(key)->feedback_stride;
            }
            control.words[0] = stride;
            control.dst = {op.address, kWord};
            return batch.plan.write_inline(control.dst, control.words, error);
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
    if (!op.address) { return true; }
    if (!feedback_counters_) { return fail(error, "missing transform feedback counters"); }
    batch.plan.pin(feedback_counters_);
    record_.before_transfer(*vk_, cb, work.buffer.dst, op.kind != kResume);
    const auto counters = feedback_counters_->buffer;
    const auto span = work.buffer.dst;
    const auto control = buffers.resolve(span);
    if (!control) { return fail(error, "missing transform feedback control buffer"); }
    const auto offset = span.address - control->start;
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
    counters_to_transfer(*vk_, cb);
    const VkBufferCopy region{counter_offset_, 0, 2 * kCounts};
    vk_->cmdCopyBuffer(cb, feedback_counters_->buffer, carry_counters_->buffer, 1, &region);
    counters_ready(*vk_, cb);
    feedback_counters_ = carry_counters_;
    counter_offset_ = 0;
    return true;
}

bool Backend::capture_draw(VkCommandBuffer cb, State& state, const Op& op, uint32_t mask, std::string& error) {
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
        const auto dst = buffers.resolve({b.addr, b.size});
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
    const auto result = asagiri_vk::record_command_list({cb, vk_->commands}, state, &op, 1);
    vk_->cmdEndTransformFeedbackEXT(cb, 0, count, counters, counter_offsets);
    if (result.code == asagiri_vk::VkRecordResultCode::Ok) { return true; }
    error = result.error;
    return false;
}

} // namespace asagiri_res
