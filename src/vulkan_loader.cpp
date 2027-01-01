// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "vulkan_loader.h"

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
    if (module != nullptr) { FreeLibrary(module); }
}

bool VulkanLoader::loadLibrary(std::string& error) {
    module = LoadLibraryW(L"vulkan-1.dll");
    if (module == nullptr) {
        error = "LoadLibraryW(vulkan-1.dll) failed";
        return false;
    }
    // The library receives no VkInstance, so the device dispatch entry point comes from the loader module.
    getDeviceProcAddr = reinterpret_cast<PFN_vkGetDeviceProcAddr>(GetProcAddress(module, "vkGetDeviceProcAddr"));
    if (getDeviceProcAddr == nullptr) {
        error = "GetProcAddress(vkGetDeviceProcAddr) failed";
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
    ok = ok && loadDeviceProc(getProc, device, "vkCreateFence", createFence, error);
    ok = ok && loadDeviceProc(getProc, device, "vkDestroyFence", destroyFence, error);
    ok = ok && loadDeviceProc(getProc, device, "vkResetFences", resetFences, error);
    ok = ok && loadDeviceProc(getProc, device, "vkCreateImage", createImage, error);
    ok = ok && loadDeviceProc(getProc, device, "vkDestroyImage", destroyImage, error);
    ok = ok && loadDeviceProc(getProc, device, "vkGetImageMemoryRequirements", getImageMemoryRequirements, error);
    ok = ok && loadDeviceProc(getProc, device, "vkBindImageMemory", bindImageMemory, error);
    return ok;
}
