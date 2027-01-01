// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "vulkan_loader.h"

#if !defined(_WIN32)
#include <dlfcn.h>
#endif

VulkanLoader::~VulkanLoader() {
    if (module == nullptr) { return; }
#if defined(_WIN32)
    FreeLibrary(module);
#else
    dlclose(module);
#endif
}

PFN_vkVoidFunction VulkanLoader::libraryProc(const char* name) const {
#if defined(_WIN32)
    return reinterpret_cast<PFN_vkVoidFunction>(GetProcAddress(module, name));
#else
    return reinterpret_cast<PFN_vkVoidFunction>(dlsym(module, name));
#endif
}

bool VulkanLoader::loadLibrary(std::string& error) {
#if defined(_WIN32)
    module = LoadLibraryW(L"vulkan-1.dll");
    if (module == nullptr) {
        error = "LoadLibraryW(vulkan-1.dll) failed";
        return false;
    }
#else
#if defined(__APPLE__)
    constexpr const char* names[] = {"libvulkan.1.dylib", "libvulkan.dylib", "libMoltenVK.dylib"};
#else
    constexpr const char* names[] = {"libvulkan.so.1", "libvulkan.so"};
#endif
    for (const char* name : names) {
        module = dlopen(name, RTLD_NOW | RTLD_LOCAL);
        if (module != nullptr) { break; }
    }
    if (module == nullptr) {
        const char* detail = dlerror();
        error = detail != nullptr ? detail : "dlopen failed for the Vulkan loader";
        return false;
    }
#endif
    // The library receives no VkInstance, so the device dispatch entry point comes from the loader module.
    getDeviceProcAddr = reinterpret_cast<PFN_vkGetDeviceProcAddr>(libraryProc("vkGetDeviceProcAddr"));
    if (getDeviceProcAddr == nullptr) {
        error = "missing Vulkan function vkGetDeviceProcAddr";
        return false;
    }
    return true;
}

bool VulkanLoader::loadDevice(VkDevice device, std::string& error) {
    has_vk13_dynamic_state = false;
    has_transform_feedback = false;
    cmdBindTransformFeedbackBuffersEXT = nullptr;
    cmdBeginTransformFeedbackEXT = nullptr;
    cmdEndTransformFeedbackEXT = nullptr;
    commands = {};
    cmdBeginRendering = nullptr;
    cmdEndRendering = nullptr;
    if (!getDeviceProcAddr) {
        error = "missing Vulkan function vkGetDeviceProcAddr";
        return false;
    }
    error.clear();
    auto require = [&]<typename Function>(const char* name, Function& out) {
        if (!error.empty()) { return; }
        out = reinterpret_cast<Function>(getDeviceProcAddr(device, name));
        if (!out) { error = std::string("missing Vulkan function ") + name; }
    };

    require("vkCreateCommandPool", createCommandPool);
    require("vkDestroyCommandPool", destroyCommandPool);
    require("vkAllocateCommandBuffers", allocateCommandBuffers);
    require("vkFreeCommandBuffers", freeCommandBuffers);
    require("vkBeginCommandBuffer", beginCommandBuffer);
    require("vkEndCommandBuffer", endCommandBuffer);
    require("vkResetCommandPool", resetCommandPool);

    require("vkCreateFence", createFence);
    require("vkDestroyFence", destroyFence);
    require("vkWaitForFences", waitForFences);
    require("vkResetFences", resetFences);

    require("vkAllocateMemory", allocateMemory);
    require("vkFreeMemory", freeMemory);
    require("vkMapMemory", mapMemory);
    require("vkUnmapMemory", unmapMemory);
    require("vkFlushMappedMemoryRanges", flushMappedMemoryRanges);
    require("vkInvalidateMappedMemoryRanges", invalidateMappedMemoryRanges);

    require("vkCreateBuffer", createBuffer);
    require("vkDestroyBuffer", destroyBuffer);
    require("vkGetBufferMemoryRequirements", getBufferMemoryRequirements);
    require("vkBindBufferMemory", bindBufferMemory);
    require("vkCreateBufferView", createBufferView);
    require("vkDestroyBufferView", destroyBufferView);

    require("vkCreateImage", createImage);
    require("vkDestroyImage", destroyImage);
    require("vkGetImageMemoryRequirements", getImageMemoryRequirements);
    require("vkBindImageMemory", bindImageMemory);
    require("vkCreateImageView", createImageView);
    require("vkDestroyImageView", destroyImageView);
    require("vkCreateSampler", createSampler);
    require("vkDestroySampler", destroySampler);

    require("vkCreateDescriptorSetLayout", createDescriptorSetLayout);
    require("vkDestroyDescriptorSetLayout", destroyDescriptorSetLayout);
    require("vkCreateDescriptorPool", createDescriptorPool);
    require("vkDestroyDescriptorPool", destroyDescriptorPool);
    require("vkResetDescriptorPool", resetDescriptorPool);
    require("vkAllocateDescriptorSets", allocateDescriptorSets);
    require("vkUpdateDescriptorSets", updateDescriptorSets);

    require("vkCreateShaderModule", createShaderModule);
    require("vkDestroyShaderModule", destroyShaderModule);
    require("vkCreatePipelineLayout", createPipelineLayout);
    require("vkDestroyPipelineLayout", destroyPipelineLayout);
    require("vkCreatePipelineCache", createPipelineCache);
    require("vkDestroyPipelineCache", destroyPipelineCache);
    require("vkCreateGraphicsPipelines", createGraphicsPipelines);
    require("vkCreateComputePipelines", createComputePipelines);
    require("vkDestroyPipeline", destroyPipeline);

    require("vkCmdPipelineBarrier", cmdPipelineBarrier);
    require("vkCmdCopyBuffer", cmdCopyBuffer);
    require("vkCmdFillBuffer", cmdFillBuffer);
    require("vkCmdUpdateBuffer", cmdUpdateBuffer);
    require("vkCmdCopyImage", cmdCopyImage);
    require("vkCmdCopyBufferToImage", cmdCopyBufferToImage);
    require("vkCmdCopyImageToBuffer", cmdCopyImageToBuffer);
    require("vkCmdBlitImage", cmdBlitImage);
    require("vkCmdResolveImage", cmdResolveImage);
    require("vkCmdClearColorImage", cmdClearColorImage);
    require("vkCmdClearDepthStencilImage", cmdClearDepthStencilImage);
    require("vkCmdClearAttachments", cmdClearAttachments);

    require("vkCmdBindPipeline", cmdBindPipeline);
    require("vkCmdBindDescriptorSets", cmdBindDescriptorSets);
    require("vkCmdBindVertexBuffers", cmdBindVertexBuffers);
    require("vkCmdBindIndexBuffer", cmdBindIndexBuffer);
    require("vkCmdPushConstants", cmdPushConstants);
    require("vkCmdSetDepthBias", cmdSetDepthBias);
    require("vkCmdSetLineWidth", cmdSetLineWidth);
    require("vkCmdDispatch", cmdDispatch);

    commands.pipeline_barrier = cmdPipelineBarrier;
    require("vkCmdSetViewport", commands.set_viewport);
    require("vkCmdSetScissor", commands.set_scissor);
    require("vkCmdSetBlendConstants", commands.set_blend_constants);
    require("vkCmdSetDepthBounds", commands.set_depth_bounds);
    require("vkCmdSetStencilReference", commands.set_stencil_reference);
    require("vkCmdSetStencilCompareMask", commands.set_stencil_compare_mask);
    require("vkCmdSetStencilWriteMask", commands.set_stencil_write_mask);
    require("vkCmdDraw", commands.draw);
    require("vkCmdDrawIndexed", commands.draw_indexed);
    if (!error.empty()) { return false; }

    // ScarletNX requests Vulkan 1.3. An enabled KHR extension also supplies a complete pair.
    // Publish both commands from the same family or leave dynamic rendering unavailable.
    auto loadRendering = [&](const char* begin, const char* end) {
        auto beginFn = reinterpret_cast<PFN_vkCmdBeginRendering>(getDeviceProcAddr(device, begin));
        auto endFn = reinterpret_cast<PFN_vkCmdEndRendering>(getDeviceProcAddr(device, end));
        if (!beginFn || !endFn) { return false; }
        cmdBeginRendering = beginFn;
        cmdEndRendering = endFn;
        return true;
    };
    if (!loadRendering("vkCmdBeginRendering", "vkCmdEndRendering") &&
        !loadRendering("vkCmdBeginRenderingKHR", "vkCmdEndRenderingKHR")) {
        error = "missing Vulkan function pair vkCmdBeginRendering/vkCmdEndRendering (core or KHR)";
        return false;
    }
    commands.copy_buffer = cmdCopyBuffer;
    commands.fill_buffer = cmdFillBuffer;
    commands.update_buffer = cmdUpdateBuffer;
    commands.bind_vertex_buffers = cmdBindVertexBuffers;
    commands.bind_index_buffer = cmdBindIndexBuffer;
    commands.copy_buffer_to_image = cmdCopyBufferToImage;
    commands.copy_image_to_buffer = cmdCopyImageToBuffer;
    commands.copy_image = cmdCopyImage;
    commands.blit_image = cmdBlitImage;
    commands.resolve_image = cmdResolveImage;
    commands.clear_color_image = cmdClearColorImage;
    commands.clear_depth_stencil_image = cmdClearDepthStencilImage;
    commands.clear_attachments = cmdClearAttachments;
    commands.begin_rendering = cmdBeginRendering;
    commands.end_rendering = cmdEndRendering;

    // A recording must be able to bind, begin and end feedback on this same device.
    const auto bind = getDeviceProcAddr(device, "vkCmdBindTransformFeedbackBuffersEXT");
    const auto begin = getDeviceProcAddr(device, "vkCmdBeginTransformFeedbackEXT");
    const auto end = getDeviceProcAddr(device, "vkCmdEndTransformFeedbackEXT");
    if (bind && begin && end) {
        cmdBindTransformFeedbackBuffersEXT = reinterpret_cast<PFN_vkCmdBindTransformFeedbackBuffersEXT>(bind);
        cmdBeginTransformFeedbackEXT = reinterpret_cast<PFN_vkCmdBeginTransformFeedbackEXT>(begin);
        cmdEndTransformFeedbackEXT = reinterpret_cast<PFN_vkCmdEndTransformFeedbackEXT>(end);
        has_transform_feedback = true;
    }

    auto optional = [&]<typename Function>(const char* name, const char* alias, Function& out) {
        auto proc = getDeviceProcAddr(device, name);
        if (!proc) { proc = getDeviceProcAddr(device, alias); }
        out = reinterpret_cast<Function>(proc);
    };
    optional("vkCreateDescriptorUpdateTemplate", "vkCreateDescriptorUpdateTemplateKHR", createDescriptorUpdateTemplate);
    optional("vkDestroyDescriptorUpdateTemplate", "vkDestroyDescriptorUpdateTemplateKHR", destroyDescriptorUpdateTemplate);
    optional("vkUpdateDescriptorSetWithTemplate", "vkUpdateDescriptorSetWithTemplateKHR", updateDescriptorSetWithTemplate);
    optional("vkCmdSetCullMode", "vkCmdSetCullModeEXT", cmdSetCullMode);
    optional("vkCmdSetFrontFace", "vkCmdSetFrontFaceEXT", cmdSetFrontFace);
    optional("vkCmdSetPrimitiveTopology", "vkCmdSetPrimitiveTopologyEXT", cmdSetPrimitiveTopology);
    optional("vkCmdSetDepthTestEnable", "vkCmdSetDepthTestEnableEXT", cmdSetDepthTestEnable);
    optional("vkCmdSetDepthWriteEnable", "vkCmdSetDepthWriteEnableEXT", cmdSetDepthWriteEnable);
    optional("vkCmdSetDepthCompareOp", "vkCmdSetDepthCompareOpEXT", cmdSetDepthCompareOp);
    optional("vkCmdSetDepthBoundsTestEnable", "vkCmdSetDepthBoundsTestEnableEXT", cmdSetDepthBoundsTestEnable);
    optional("vkCmdSetStencilTestEnable", "vkCmdSetStencilTestEnableEXT", cmdSetStencilTestEnable);
    optional("vkCmdSetStencilOp", "vkCmdSetStencilOpEXT", cmdSetStencilOp);
    optional("vkCmdSetRasterizerDiscardEnable", "vkCmdSetRasterizerDiscardEnableEXT", cmdSetRasterizerDiscardEnable);
    optional("vkCmdSetDepthBiasEnable", "vkCmdSetDepthBiasEnableEXT", cmdSetDepthBiasEnable);
    optional("vkCmdSetPrimitiveRestartEnable", "vkCmdSetPrimitiveRestartEnableEXT", cmdSetPrimitiveRestartEnable);
    optional("vkCmdBindVertexBuffers2", "vkCmdBindVertexBuffers2EXT", cmdBindVertexBuffers2);
    has_vk13_dynamic_state = cmdSetCullMode && cmdSetFrontFace && cmdSetPrimitiveTopology && cmdSetDepthTestEnable &&
                             cmdSetDepthWriteEnable && cmdSetDepthCompareOp && cmdSetDepthBoundsTestEnable &&
                             cmdSetStencilTestEnable && cmdSetStencilOp && cmdSetRasterizerDiscardEnable &&
                             cmdSetDepthBiasEnable && cmdSetPrimitiveRestartEnable;
    return true;
}
