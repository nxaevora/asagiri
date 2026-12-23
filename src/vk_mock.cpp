// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "vk_mock.h"

#include <cstring>
#include <vector>

namespace asagiri_vk {
namespace {

VkMock* active_mock() { return VkMock::current(); }

void record_stencil(std::vector<MockStencilCall>& calls, VkCommandBuffer command_buffer,
                    VkStencilFaceFlags face_mask, uint32_t value) {
    MockStencilCall call;
    call.command_buffer = command_buffer;
    call.face_mask = face_mask;
    call.value = value;
    calls.push_back(call);
}

extern "C" void VKAPI_CALL mock_set_viewport(VkCommandBuffer command_buffer, uint32_t first_viewport,
                                             uint32_t viewport_count, const VkViewport* p_viewports) {
    VkMock* mock = active_mock();
    if (mock == nullptr) { return; }
    MockViewportCall call;
    call.command_buffer = command_buffer;
    call.first = first_viewport;
    if (p_viewports != nullptr && viewport_count != 0) {
        call.values.assign(p_viewports, p_viewports + viewport_count);
    }
    mock->viewports.push_back(call);
}

extern "C" void VKAPI_CALL mock_set_scissor(VkCommandBuffer command_buffer, uint32_t first_scissor,
                                            uint32_t scissor_count, const VkRect2D* p_scissors) {
    VkMock* mock = active_mock();
    if (mock == nullptr) { return; }
    MockScissorCall call;
    call.command_buffer = command_buffer;
    call.first = first_scissor;
    if (p_scissors != nullptr && scissor_count != 0) {
        call.values.assign(p_scissors, p_scissors + scissor_count);
    }
    mock->scissors.push_back(call);
}

extern "C" void VKAPI_CALL mock_set_blend_constants(VkCommandBuffer command_buffer,
                                                    const float* blend_constants) {
    VkMock* mock = active_mock();
    if (mock == nullptr) { return; }
    MockBlendConstantsCall call;
    call.command_buffer = command_buffer;
    if (blend_constants != nullptr) { std::memcpy(call.constants, blend_constants, sizeof(call.constants)); }
    mock->blend_constants.push_back(call);
}

extern "C" void VKAPI_CALL mock_set_depth_bounds(VkCommandBuffer command_buffer, float min_depth_bounds,
                                                 float max_depth_bounds) {
    VkMock* mock = active_mock();
    if (mock == nullptr) { return; }
    MockDepthBoundsCall call;
    call.command_buffer = command_buffer;
    call.min_depth_bound = min_depth_bounds;
    call.max_depth_bound = max_depth_bounds;
    mock->depth_bounds.push_back(call);
}

extern "C" void VKAPI_CALL mock_set_stencil_reference(VkCommandBuffer command_buffer,
                                                      VkStencilFaceFlags face_mask, uint32_t reference) {
    VkMock* mock = active_mock();
    if (mock == nullptr) { return; }
    record_stencil(mock->stencil_references, command_buffer, face_mask, reference);
}

extern "C" void VKAPI_CALL mock_set_stencil_compare_mask(VkCommandBuffer command_buffer,
                                                         VkStencilFaceFlags face_mask, uint32_t compare_mask) {
    VkMock* mock = active_mock();
    if (mock == nullptr) { return; }
    record_stencil(mock->stencil_compare_masks, command_buffer, face_mask, compare_mask);
}

extern "C" void VKAPI_CALL mock_set_stencil_write_mask(VkCommandBuffer command_buffer,
                                                       VkStencilFaceFlags face_mask, uint32_t write_mask) {
    VkMock* mock = active_mock();
    if (mock == nullptr) { return; }
    record_stencil(mock->stencil_write_masks, command_buffer, face_mask, write_mask);
}

extern "C" void VKAPI_CALL mock_draw(VkCommandBuffer command_buffer, uint32_t vertex_count,
                                     uint32_t instance_count, uint32_t first_vertex, uint32_t first_instance) {
    VkMock* mock = active_mock();
    if (mock == nullptr) { return; }
    MockDrawCall call;
    call.command_buffer = command_buffer;
    call.vertex_count = vertex_count;
    call.instance_count = instance_count;
    call.first_vertex = first_vertex;
    call.first_instance = first_instance;
    mock->draws.push_back(call);
}

extern "C" void VKAPI_CALL mock_draw_indexed(VkCommandBuffer command_buffer, uint32_t index_count,
                                             uint32_t instance_count, uint32_t first_index, int32_t vertex_offset,
                                             uint32_t first_instance) {
    VkMock* mock = active_mock();
    if (mock == nullptr) { return; }
    MockDrawIndexedCall call;
    call.command_buffer = command_buffer;
    call.index_count = index_count;
    call.instance_count = instance_count;
    call.first_index = first_index;
    call.vertex_offset = vertex_offset;
    call.first_instance = first_instance;
    mock->draws_indexed.push_back(call);
}

extern "C" void VKAPI_CALL mock_pipeline_barrier(
    VkCommandBuffer command_buffer, VkPipelineStageFlags src_stage_mask, VkPipelineStageFlags dst_stage_mask,
    VkDependencyFlags dependency_flags, uint32_t memory_barrier_count, const VkMemoryBarrier* memory_barriers,
    uint32_t buffer_memory_barrier_count, const VkBufferMemoryBarrier* buffer_memory_barriers,
    uint32_t image_memory_barrier_count, const VkImageMemoryBarrier* image_memory_barriers) {
    VkMock* mock = active_mock();
    if (mock == nullptr) { return; }
    MockPipelineBarrierCall call;
    call.command_buffer = command_buffer;
    call.src_stage_mask = src_stage_mask;
    call.dst_stage_mask = dst_stage_mask;
    call.dependency_flags = dependency_flags;
    if (memory_barriers != nullptr && memory_barrier_count != 0) {
        call.memory_barriers.assign(memory_barriers, memory_barriers + memory_barrier_count);
    }
    if (buffer_memory_barriers != nullptr && buffer_memory_barrier_count != 0) {
        call.buffer_memory_barriers.assign(buffer_memory_barriers,
                                           buffer_memory_barriers + buffer_memory_barrier_count);
    }
    if (image_memory_barriers != nullptr && image_memory_barrier_count != 0) {
        call.image_memory_barriers.assign(image_memory_barriers, image_memory_barriers + image_memory_barrier_count);
    }
    mock->pipeline_barriers.push_back(call);
}

} // namespace

VkMock* VkMock::current_ = nullptr;

VkMock::VkMock() : previous_(current_) { current_ = this; }

VkMock::~VkMock() { current_ = previous_; }

VkMock* VkMock::current() { return current_; }

void VkMock::clear() {
    viewports.clear();
    scissors.clear();
    blend_constants.clear();
    depth_bounds.clear();
    stencil_references.clear();
    stencil_compare_masks.clear();
    stencil_write_masks.clear();
    draws.clear();
    draws_indexed.clear();
    pipeline_barriers.clear();
}

VkCommandFns VkMock::functions() const {
    VkCommandFns fns;
    fns.set_viewport = mock_set_viewport;
    fns.set_scissor = mock_set_scissor;
    fns.set_blend_constants = mock_set_blend_constants;
    fns.set_depth_bounds = mock_set_depth_bounds;
    fns.set_stencil_reference = mock_set_stencil_reference;
    fns.set_stencil_compare_mask = mock_set_stencil_compare_mask;
    fns.set_stencil_write_mask = mock_set_stencil_write_mask;
    fns.draw = mock_draw;
    fns.draw_indexed = mock_draw_indexed;
    fns.pipeline_barrier = mock_pipeline_barrier;
    return fns;
}

} // namespace asagiri_vk
