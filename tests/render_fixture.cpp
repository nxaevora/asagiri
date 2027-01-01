// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "render_fixture.h"

namespace render_test {

bool Fixture::submit(const std::vector<uint32_t>& list, uint64_t present_object,
                     std::vector<asagiri_command_list> extra) {
    if (signal) { ctx.vk.destroySemaphore(ctx.device, signal, nullptr); }
    if (fence) { ctx.vk.destroyFence(ctx.device, fence, nullptr); }
    fence = VK_NULL_HANDLE;
    signal = VK_NULL_HANDLE;
    VkFenceCreateInfo fi{};
    fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (ctx.vk.createFence(ctx.device, &fi, nullptr, &fence) != VK_SUCCESS) { return false; }
    const asagiri_command_list commands{sizeof(commands), ASAGIRI_INTERFACE_VERSION, list.data(),
                                        list.size() * sizeof(uint32_t)};
    asagiri_submission submission{};
    submission.size = sizeof(submission);
    submission.version = ASAGIRI_INTERFACE_VERSION;
    submission.host_buffers = host_buffers.data();
    submission.host_buffer_count = uint32_t(host_buffers.size());
    submission.sync_token = ++serial;
    submission.completion_fence = handle_to_u64(fence);
    if (!list.empty()) { extra.insert(extra.begin(), commands); }
    submission.command_list_count = uint32_t(extra.size());
    submission.command_lists = extra.data();
    char name[34]{};
    const asagiri_submission_target target{sizeof(target), ASAGIRI_INTERFACE_VERSION, name, VK_IMAGE_LAYOUT_UNDEFINED,
                                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL};
    asagiri_vulkan_handle semaphore{};
    if (present_object) {
        std::snprintf(name, sizeof(name), "present:%016llx:%08x", static_cast<unsigned long long>(present_object), 1u);
        VkSemaphoreCreateInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        if (ctx.vk.createSemaphore(ctx.device, &si, nullptr, &signal) != VK_SUCCESS) { return false; }
        semaphore = handle_to_u64(signal);
        submission.signal_semaphores = &semaphore;
        submission.signal_semaphore_count = 1;
        submission.targets = &target;
        submission.target_count = 1;
        submission.frame_number = serial;
        submission.is_frame_last = 1;
    }
    if (asagiri_submission_submit(instance, &submission, nullptr) != ASAGIRI_RESULT_OK) { return false; }
    std::unique_lock lock(mutex);
    if (!cv.wait_for(lock, std::chrono::seconds(15), [&] {
        return done == serial && (!present_object || frame == serial);
    })) { return false; }
    lock.unlock();
    return !present_object || consume(name);
}

bool Fixture::consume(const char* name) {
    asagiri_target target{};
    target.size = sizeof(target);
    target.version = ASAGIRI_INTERFACE_VERSION;
    target.name = name;
    if (asagiri_target_acquire(instance, &target) != ASAGIRI_RESULT_OK || !target.width || !target.height ||
        !target.image || target.semaphore != handle_to_u64(signal) ||
        target.layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) { return false; }
    auto& vk = ctx.vk.loader;
    const VkDevice dev = ctx.device;
    VkCommandPool pool{};
    VkBuffer buffer{};
    VkDeviceMemory memory{};
    void* mapped = nullptr;
    auto copy = [&]() {
        VkCommandPoolCreateInfo pi{};
        pi.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pi.queueFamilyIndex = ctx.queueFamily;
        if (vk.createCommandPool(dev, &pi, nullptr, &pool) != VK_SUCCESS) { return false; }
        VkCommandBufferAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool = pool;
        ai.commandBufferCount = 1;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        VkCommandBuffer cb{};
        if (vk.allocateCommandBuffers(dev, &ai, &cb) != VK_SUCCESS) { return false; }
        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = VkDeviceSize{target.width} * target.height * 4;
        bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if (vk.createBuffer(dev, &bi, nullptr, &buffer) != VK_SUCCESS) { return false; }
        VkMemoryRequirements req{};
        vk.getBufferMemoryRequirements(dev, buffer, &req);
        if (!(req.memoryTypeBits & (1u << host_type))) { return false; }
        VkMemoryAllocateInfo mi{};
        mi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mi.allocationSize = req.size;
        mi.memoryTypeIndex = host_type;
        if (vk.allocateMemory(dev, &mi, nullptr, &memory) != VK_SUCCESS ||
            vk.bindBufferMemory(dev, buffer, memory, 0) != VK_SUCCESS) { return false; }
        VkCommandBufferBeginInfo begin{};
        begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        if (vk.beginCommandBuffer(cb, &begin) != VK_SUCCESS) { return false; }
        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {target.width, target.height, 1};
        vk.cmdCopyImageToBuffer(cb, u64_to_handle<VkImage>(target.image), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                buffer, 1, &region);
        VkMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vk.cmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier,
                              0, nullptr, 0, nullptr);
        if (vk.endCommandBuffer(cb) != VK_SUCCESS || vk.resetFences(dev, 1, &fence) != VK_SUCCESS) { return false; }
        VkPipelineStageFlags stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        VkSubmitInfo info{};
        info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        info.waitSemaphoreCount = 1;
        info.pWaitSemaphores = &signal;
        info.pWaitDstStageMask = &stage;
        info.commandBufferCount = 1;
        info.pCommandBuffers = &cb;
        if (ctx.vk.queueSubmit(ctx.queue, 1, &info, fence) != VK_SUCCESS ||
            vk.waitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS ||
            vk.mapMemory(dev, memory, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS) { return false; }
        VkMappedMemoryRange range{};
        range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        range.memory = memory;
        range.size = VK_WHOLE_SIZE;
        if (vk.invalidateMappedMemoryRanges(dev, 1, &range) != VK_SUCCESS) { return false; }
        pixels.resize(bi.size);
        std::memcpy(pixels.data(), mapped, pixels.size());
        return true;
    };
    const bool ok = copy();
    if (mapped) { vk.unmapMemory(dev, memory); }
    if (pool) { vk.destroyCommandPool(dev, pool, nullptr); }
    if (buffer) { vk.destroyBuffer(dev, buffer, nullptr); }
    if (memory) { vk.freeMemory(dev, memory, nullptr); }
    return asagiri_target_release(instance, &target) == ASAGIRI_RESULT_OK && ok;
}

} // namespace render_test
