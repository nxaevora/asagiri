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
            return batch.plan.write(control.dst, error);
        }
        case kPause:
        case kEnd:
            candidate.capturing = false;
            if (!op.address) { return true; }
            control.dst = {op.address + kWord, kCounts};
            if (!candidate.feedback_initialized) { return fail(error, "missing transform feedback begin"); }
            return batch.plan.write(control.dst, error);
        case kResume:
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

bool Backend::record_feedback(Batch& batch, VkCommandBuffer cb, const Work& work, const TransformFeedback& op,
                              std::string& error) {
    if (!feedback_counters_) {
        // The logical NVN queue outlives command buffers and submission fences. Use its own
        // counters, with a separate scratch word per inactive slot for sparse bindings.
        feedback_counters_ = buffers.scratch(batch.plan, 2 * kCounts, error);
        if (!feedback_counters_) { return false; }
    }
    const auto counters = feedback_counters_->buffer;
    const auto span = work.buffer.dst;
    if (!span.size && op.kind != kBegin) { return true; }
    const auto control = span.size ? buffers.resolve(span) : Buffer{};
    if (span.size && !control) { return fail(error, "missing transform feedback control buffer"); }
    const auto offset = control ? span.address - control->start : 0;
    memory_barrier(*vk_, cb);
    if (op.kind == kBegin) {
        vk_->cmdFillBuffer(cb, counters, 0, kCounts, 0);
        if (control) { vk_->cmdUpdateBuffer(cb, control->buffer, offset, kWord, work.buffer.words); }
    } else if (op.kind == kResume) {
        const VkBufferCopy region{offset, 0, kCounts};
        vk_->cmdCopyBuffer(cb, control->buffer, counters, 1, &region);
    } else {
        const VkBufferCopy region{0, offset, kCounts};
        vk_->cmdCopyBuffer(cb, counters, control->buffer, 1, &region);
    }
    memory_barrier(*vk_, cb);
    return true;
}

bool Backend::capture_draw(VkCommandBuffer cb, State& state, const Op& op, uint32_t mask, std::string& error) {
    const uint32_t count = std::bit_width(mask);
    VkBuffer outputs[kMaxXfbStreams]{}, counters[kMaxXfbStreams]{};
    VkDeviceSize offsets[kMaxXfbStreams]{}, sizes[kMaxXfbStreams]{}, counter_offsets[kMaxXfbStreams]{};
    for (uint32_t slot = 0; slot < count; ++slot) {
        if (mask & (1u << slot)) { continue; }
        outputs[slot] = feedback_counters_->buffer;
        offsets[slot] = kCounts + slot * kWord;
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
        counter_offsets[slot] = slot * kWord;
    }
    // Each draw has a separate dynamic rendering scope. End inside it, then resume from
    // the GPU byte counts for the next draw, even across lists and submissions.
    vk_->cmdBindTransformFeedbackBuffersEXT(cb, 0, count, outputs, offsets, sizes);
    vk_->cmdBeginTransformFeedbackEXT(cb, 0, count, counters, counter_offsets);
    const auto result = asagiri_vk::record_command_list({cb, vk_->commands}, state, &op, 1);
    vk_->cmdEndTransformFeedbackEXT(cb, 0, count, counters, counter_offsets);
    if (result.code == asagiri_vk::VkRecordResultCode::Ok) { return true; }
    error = result.error;
    return false;
}

void Backend::feedback_barrier(VkCommandBuffer cb) {
    VkMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_TRANSFORM_FEEDBACK_WRITE_BIT_EXT |
                            VK_ACCESS_TRANSFORM_FEEDBACK_COUNTER_WRITE_BIT_EXT;
    barrier.dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT |
                            VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                            VK_ACCESS_TRANSFORM_FEEDBACK_COUNTER_READ_BIT_EXT |
                            VK_ACCESS_TRANSFORM_FEEDBACK_COUNTER_WRITE_BIT_EXT |
                            VK_ACCESS_TRANSFORM_FEEDBACK_WRITE_BIT_EXT;
    vk_->cmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFORM_FEEDBACK_BIT_EXT,
                            VK_PIPELINE_STAGE_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT |
                                VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_TRANSFORM_FEEDBACK_BIT_EXT,
                            0, 1, &barrier, 0, nullptr, 0, nullptr);
}

} // namespace asagiri_res
