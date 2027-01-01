// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#pragma once

#include "vulkan_loader.h"

void asagiri_test_wait_retired(asagiri*);
VulkanLoader& asagiri_test_loader(asagiri* instance);

namespace render_test {

// Install before submitting anything. The recording worker writes these counters and
// the fixture waits for completion before inspecting them.
struct RecordCounts {
    unsigned begin{}, end{}, graphics{}, viewport{}, scissor{}, cull{}, allocate{}, update{}, vertex{}, index{};
    unsigned read_only{}, feedback_barriers{}, in_pass_barriers{}, from_color{};
    unsigned pools{}, buffers{}, freed{}, sets{}, destroyed{}, images{}, released{};
    unsigned graphics_to_transfer{}, device_buffers{}, fills{}, global_barriers{}, transfer_dependencies{};
    bool open{};
};
inline RecordCounts counts;

template <unsigned RecordCounts::*Member, typename Fn> struct Count;
template <unsigned RecordCounts::*Member, typename R, typename... Args>
struct Count<Member, R (VKAPI_PTR *)(Args...)> {
    static inline R (VKAPI_PTR *original)(Args...);
    static R VKAPI_CALL call(Args... args) {
        ++(counts.*Member);
        return original(args...);
    }
};

template <unsigned RecordCounts::*Member, typename Fn> void count(Fn& fn) {
    Count<Member, Fn>::original = fn;
    fn = Count<Member, Fn>::call;
}

inline void observe(asagiri* instance) {
    auto& vk = asagiri_test_loader(instance);
    counts = {};
    count<&RecordCounts::viewport>(vk.commands.set_viewport);
    count<&RecordCounts::scissor>(vk.commands.set_scissor);
    if (vk.cmdSetCullMode) { count<&RecordCounts::cull>(vk.cmdSetCullMode); }
    count<&RecordCounts::allocate>(vk.allocateDescriptorSets);
    count<&RecordCounts::update>(vk.updateDescriptorSets);
    if (vk.updateDescriptorSetWithTemplate) { count<&RecordCounts::update>(vk.updateDescriptorSetWithTemplate); }
    count<&RecordCounts::vertex>(vk.cmdBindVertexBuffers);
    if (vk.cmdBindVertexBuffers2) { count<&RecordCounts::vertex>(vk.cmdBindVertexBuffers2); }
    count<&RecordCounts::index>(vk.cmdBindIndexBuffer);
    static PFN_vkCmdBeginRendering begin;
    static PFN_vkCmdEndRendering end;
    static PFN_vkCmdBindPipeline bind;
    static PFN_vkCmdPipelineBarrier barrier;
    begin = vk.cmdBeginRendering;
    end = vk.cmdEndRendering;
    bind = vk.cmdBindPipeline;
    barrier = vk.cmdPipelineBarrier;
    vk.cmdBeginRendering = [](VkCommandBuffer cb, const VkRenderingInfo* info) {
        ++counts.begin;
        counts.open = true;
        if (info->pDepthAttachment &&
            info->pDepthAttachment->imageLayout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL) {
            ++counts.read_only;
        }
        begin(cb, info);
    };
    vk.cmdEndRendering = [](VkCommandBuffer cb) {
        ++counts.end;
        counts.open = false;
        end(cb);
    };
    vk.cmdBindPipeline = [](VkCommandBuffer cb, VkPipelineBindPoint point, VkPipeline pipe) {
        if (point == VK_PIPELINE_BIND_POINT_GRAPHICS) { ++counts.graphics; }
        bind(cb, point, pipe);
    };
    vk.cmdPipelineBarrier = [](VkCommandBuffer cb, VkPipelineStageFlags src, VkPipelineStageFlags dst,
                               VkDependencyFlags flags, uint32_t n, const VkMemoryBarrier* mem, uint32_t b,
                               const VkBufferMemoryBarrier* buffers, uint32_t i, const VkImageMemoryBarrier* images) {
        if (src == VK_PIPELINE_STAGE_ALL_COMMANDS_BIT && dst == src) { ++counts.global_barriers; }
        if (n && (mem->srcAccessMask & VK_ACCESS_TRANSFER_WRITE_BIT) &&
            (mem->dstAccessMask & VK_ACCESS_TRANSFER_READ_BIT) &&
            (mem->dstAccessMask & VK_ACCESS_SHADER_READ_BIT)) { ++counts.transfer_dependencies; }
        if (n && (src & VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT) &&
            (mem->dstAccessMask & VK_ACCESS_TRANSFER_WRITE_BIT)) { ++counts.graphics_to_transfer; }
        if (counts.open) { ++counts.in_pass_barriers; }
        for (uint32_t j = 0; j < i; ++j) {
            if (images[j].oldLayout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) { ++counts.from_color; }
        }
        if (n && (mem->srcAccessMask & VK_ACCESS_TRANSFORM_FEEDBACK_WRITE_BIT_EXT) &&
            (mem->dstAccessMask & VK_ACCESS_TRANSFORM_FEEDBACK_WRITE_BIT_EXT)) { ++counts.feedback_barriers; }
        barrier(cb, src, dst, flags, n, mem, b, buffers, i, images);
    };
}
} // namespace render_test
