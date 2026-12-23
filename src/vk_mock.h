// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#pragma once

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif

#include "vk_record.h"

#include <cstdint>
#include <vector>

namespace asagiri_vk {

struct MockViewportCall {
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    uint32_t first = 0;
    std::vector<VkViewport> values;
};

struct MockScissorCall {
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    uint32_t first = 0;
    std::vector<VkRect2D> values;
};

struct MockBlendConstantsCall {
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    float constants[4] = {};
};

struct MockDepthBoundsCall {
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    float min_depth_bound = 0.0f;
    float max_depth_bound = 0.0f;
};

struct MockStencilCall {
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    VkStencilFaceFlags face_mask = static_cast<VkStencilFaceFlags>(0);
    uint32_t value = 0;
};

struct MockDrawCall {
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    uint32_t vertex_count = 0;
    uint32_t instance_count = 0;
    uint32_t first_vertex = 0;
    uint32_t first_instance = 0;
};

struct MockDrawIndexedCall {
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    uint32_t index_count = 0;
    uint32_t instance_count = 0;
    uint32_t first_index = 0;
    int32_t vertex_offset = 0;
    uint32_t first_instance = 0;
};

struct MockPipelineBarrierCall {
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    VkPipelineStageFlags src_stage_mask = 0;
    VkPipelineStageFlags dst_stage_mask = 0;
    VkDependencyFlags dependency_flags = 0;
    std::vector<VkMemoryBarrier> memory_barriers;
    std::vector<VkBufferMemoryBarrier> buffer_memory_barriers;
    std::vector<VkImageMemoryBarrier> image_memory_barriers;
};

// Mock Vulkan command sink. The active mock (the most recently constructed one) receives every call.
class VkMock {
public:
    VkMock();
    ~VkMock();
    VkMock(const VkMock&) = delete;
    VkMock& operator=(const VkMock&) = delete;

    VkCommandFns functions() const;
    void clear();
    static VkMock* current();

    std::vector<MockViewportCall> viewports;
    std::vector<MockScissorCall> scissors;
    std::vector<MockBlendConstantsCall> blend_constants;
    std::vector<MockDepthBoundsCall> depth_bounds;
    std::vector<MockStencilCall> stencil_references;
    std::vector<MockStencilCall> stencil_compare_masks;
    std::vector<MockStencilCall> stencil_write_masks;
    std::vector<MockDrawCall> draws;
    std::vector<MockDrawIndexedCall> draws_indexed;
    std::vector<MockPipelineBarrierCall> pipeline_barriers;

private:
    VkMock* previous_ = nullptr;
    static VkMock* current_;
};

} // namespace asagiri_vk
