// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "vulkan_loader.h"

#if !defined(_WIN32)
#include <dlfcn.h>
#endif

namespace {

template <typename Function>
bool loadDeviceProc(PFN_vkGetDeviceProcAddr getProc, VkDevice device, const char* name, Function& out,
                    std::string& error) {
    out = reinterpret_cast<Function>(getProc(device, name));
    if (out == nullptr) {
        error = std::string("missing Vulkan function ") + name;
        return false;
    }
    return true;
}

} // namespace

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
    const PFN_vkGetDeviceProcAddr getProc = getDeviceProcAddr;
    bool ok = true;
    ok = ok && loadDeviceProc(getProc, device, "vkCreateCommandPool", createCommandPool, error);
    ok = ok && loadDeviceProc(getProc, device, "vkDestroyCommandPool", destroyCommandPool, error);
    ok = ok && loadDeviceProc(getProc, device, "vkAllocateCommandBuffers", allocateCommandBuffers, error);
    ok = ok && loadDeviceProc(getProc, device, "vkFreeCommandBuffers", freeCommandBuffers, error);
    ok = ok && loadDeviceProc(getProc, device, "vkBeginCommandBuffer", beginCommandBuffer, error);
    ok = ok && loadDeviceProc(getProc, device, "vkEndCommandBuffer", endCommandBuffer, error);
    ok = ok && loadDeviceProc(getProc, device, "vkWaitForFences", waitForFences, error);
    ok = ok && loadDeviceProc(getProc, device, "vkResetCommandPool", resetCommandPool, error);
    ok = ok && loadDeviceProc(getProc, device, "vkCreateBuffer", createBuffer, error);
    ok = ok && loadDeviceProc(getProc, device, "vkDestroyBuffer", destroyBuffer, error);
    ok = ok && loadDeviceProc(getProc, device, "vkGetBufferMemoryRequirements", getBufferMemoryRequirements, error);
    ok = ok && loadDeviceProc(getProc, device, "vkAllocateMemory", allocateMemory, error);
    ok = ok && loadDeviceProc(getProc, device, "vkFreeMemory", freeMemory, error);
    ok = ok && loadDeviceProc(getProc, device, "vkBindBufferMemory", bindBufferMemory, error);
    ok = ok && loadDeviceProc(getProc, device, "vkMapMemory", mapMemory, error);
    ok = ok && loadDeviceProc(getProc, device, "vkUnmapMemory", unmapMemory, error);
    ok = ok && loadDeviceProc(getProc, device, "vkInvalidateMappedMemoryRanges", invalidateMappedMemoryRanges, error);
    ok = ok && loadDeviceProc(getProc, device, "vkCmdCopyBuffer", cmdCopyBuffer, error);
    ok = ok && loadDeviceProc(getProc, device, "vkCmdPipelineBarrier", cmdPipelineBarrier, error);
    commands.pipeline_barrier = cmdPipelineBarrier;
    ok = ok && loadDeviceProc(getProc, device, "vkCmdSetViewport", commands.set_viewport, error);
    ok = ok && loadDeviceProc(getProc, device, "vkCmdSetScissor", commands.set_scissor, error);
    ok = ok && loadDeviceProc(getProc, device, "vkCmdSetBlendConstants", commands.set_blend_constants, error);
    ok = ok && loadDeviceProc(getProc, device, "vkCmdSetDepthBounds", commands.set_depth_bounds, error);
    ok = ok && loadDeviceProc(getProc, device, "vkCmdSetStencilReference", commands.set_stencil_reference, error);
    ok = ok && loadDeviceProc(getProc, device, "vkCmdSetStencilCompareMask", commands.set_stencil_compare_mask, error);
    ok = ok && loadDeviceProc(getProc, device, "vkCmdSetStencilWriteMask", commands.set_stencil_write_mask, error);
    ok = ok && loadDeviceProc(getProc, device, "vkCmdDraw", commands.draw, error);
    ok = ok && loadDeviceProc(getProc, device, "vkCmdDrawIndexed", commands.draw_indexed, error);
    ok = ok && loadDeviceProc(getProc, device, "vkCreateFence", createFence, error);
    ok = ok && loadDeviceProc(getProc, device, "vkDestroyFence", destroyFence, error);
    ok = ok && loadDeviceProc(getProc, device, "vkResetFences", resetFences, error);
    return ok;
}
