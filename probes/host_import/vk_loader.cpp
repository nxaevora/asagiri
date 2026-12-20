// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "vk_loader.h"

namespace {

template <typename Function>
bool loadInstanceProc(PFN_vkGetInstanceProcAddr getProc, VkInstance instance, const char* name, Function& out,
                      std::string& error) {
    out = reinterpret_cast<Function>(getProc(instance, name));
    if (out == nullptr) {
        error = std::string("missing Vulkan function ") + name;
        return false;
    }
    return true;
}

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

VulkanApi::~VulkanApi() {
    if (module != nullptr) { FreeLibrary(module); }
}

bool VulkanApi::loadLibrary(std::string& error) {
    module = LoadLibraryW(L"vulkan-1.dll");
    if (module == nullptr) {
        error = "LoadLibraryW(vulkan-1.dll) failed";
        return false;
    }
    getInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(GetProcAddress(module, "vkGetInstanceProcAddr"));
    if (getInstanceProcAddr == nullptr) {
        error = "GetProcAddress(vkGetInstanceProcAddr) failed";
        return false;
    }
    return true;
}

bool VulkanApi::loadGlobal(std::string& error) {
    const PFN_vkGetInstanceProcAddr getProc = getInstanceProcAddr;
    bool ok = true;
    ok = ok && loadInstanceProc(getProc, nullptr, "vkCreateInstance", createInstance, error);
    ok = ok && loadInstanceProc(getProc, nullptr, "vkEnumerateInstanceLayerProperties",
                                enumerateInstanceLayerProperties, error);
    ok = ok && loadInstanceProc(getProc, nullptr, "vkEnumerateInstanceExtensionProperties",
                                enumerateInstanceExtensionProperties, error);
    return ok;
}

bool VulkanApi::loadInstance(VkInstance instance, std::string& error) {
    const PFN_vkGetInstanceProcAddr getProc = getInstanceProcAddr;
    bool ok = true;
    ok = ok && loadInstanceProc(getProc, instance, "vkDestroyInstance", destroyInstance, error);
    ok = ok && loadInstanceProc(getProc, instance, "vkEnumeratePhysicalDevices", enumeratePhysicalDevices, error);
    ok = ok &&
         loadInstanceProc(getProc, instance, "vkGetPhysicalDeviceProperties2", getPhysicalDeviceProperties2, error);
    ok = ok && loadInstanceProc(getProc, instance, "vkGetPhysicalDeviceMemoryProperties",
                                getPhysicalDeviceMemoryProperties, error);
    ok = ok && loadInstanceProc(getProc, instance, "vkGetPhysicalDeviceQueueFamilyProperties",
                                getPhysicalDeviceQueueFamilyProperties, error);
    ok = ok && loadInstanceProc(getProc, instance, "vkEnumerateDeviceExtensionProperties",
                                enumerateDeviceExtensionProperties, error);
    ok = ok && loadInstanceProc(getProc, instance, "vkCreateDevice", createDevice, error);
    ok = ok && loadInstanceProc(getProc, instance, "vkGetDeviceProcAddr", getDeviceProcAddr, error);
    return ok;
}

bool VulkanApi::loadDebugUtils(VkInstance instance, std::string& error) {
    const PFN_vkGetInstanceProcAddr getProc = getInstanceProcAddr;
    bool ok = true;
    ok = ok && loadInstanceProc(getProc, instance, "vkCreateDebugUtilsMessengerEXT", createDebugUtilsMessenger, error);
    ok =
        ok && loadInstanceProc(getProc, instance, "vkDestroyDebugUtilsMessengerEXT", destroyDebugUtilsMessenger, error);
    return ok;
}

bool VulkanApi::loadDevice(VkDevice device, std::string& error) {
    const PFN_vkGetDeviceProcAddr getProc = getDeviceProcAddr;
    bool ok = true;
    ok = ok && loadDeviceProc(getProc, device, "vkDestroyDevice", destroyDevice, error);
    ok = ok && loadDeviceProc(getProc, device, "vkGetDeviceQueue", getDeviceQueue, error);
    ok = ok && loadDeviceProc(getProc, device, "vkCreateBuffer", createBuffer, error);
    ok = ok && loadDeviceProc(getProc, device, "vkDestroyBuffer", destroyBuffer, error);
    ok = ok && loadDeviceProc(getProc, device, "vkGetBufferMemoryRequirements", getBufferMemoryRequirements, error);
    ok = ok && loadDeviceProc(getProc, device, "vkGetBufferMemoryRequirements2", getBufferMemoryRequirements2, error);
    ok = ok && loadDeviceProc(getProc, device, "vkAllocateMemory", allocateMemory, error);
    ok = ok && loadDeviceProc(getProc, device, "vkFreeMemory", freeMemory, error);
    ok = ok && loadDeviceProc(getProc, device, "vkBindBufferMemory", bindBufferMemory, error);
    ok = ok && loadDeviceProc(getProc, device, "vkMapMemory", mapMemory, error);
    ok = ok && loadDeviceProc(getProc, device, "vkUnmapMemory", unmapMemory, error);
    ok = ok && loadDeviceProc(getProc, device, "vkCreateCommandPool", createCommandPool, error);
    ok = ok && loadDeviceProc(getProc, device, "vkDestroyCommandPool", destroyCommandPool, error);
    ok = ok && loadDeviceProc(getProc, device, "vkAllocateCommandBuffers", allocateCommandBuffers, error);
    ok = ok && loadDeviceProc(getProc, device, "vkFreeCommandBuffers", freeCommandBuffers, error);
    ok = ok && loadDeviceProc(getProc, device, "vkResetCommandPool", resetCommandPool, error);
    ok = ok && loadDeviceProc(getProc, device, "vkBeginCommandBuffer", beginCommandBuffer, error);
    ok = ok && loadDeviceProc(getProc, device, "vkEndCommandBuffer", endCommandBuffer, error);
    ok = ok && loadDeviceProc(getProc, device, "vkCmdBindPipeline", cmdBindPipeline, error);
    ok = ok && loadDeviceProc(getProc, device, "vkCmdBindDescriptorSets", cmdBindDescriptorSets, error);
    ok = ok && loadDeviceProc(getProc, device, "vkCmdPushConstants", cmdPushConstants, error);
    ok = ok && loadDeviceProc(getProc, device, "vkCmdDispatch", cmdDispatch, error);
    ok = ok && loadDeviceProc(getProc, device, "vkCmdBindVertexBuffers", cmdBindVertexBuffers, error);
    ok = ok && loadDeviceProc(getProc, device, "vkCmdPipelineBarrier", cmdPipelineBarrier, error);
    ok = ok && loadDeviceProc(getProc, device, "vkCmdCopyBuffer", cmdCopyBuffer, error);
    ok = ok && loadDeviceProc(getProc, device, "vkCmdResetQueryPool", cmdResetQueryPool, error);
    ok = ok && loadDeviceProc(getProc, device, "vkCmdWriteTimestamp", cmdWriteTimestamp, error);
    ok = ok && loadDeviceProc(getProc, device, "vkGetQueryPoolResults", getQueryPoolResults, error);
    ok = ok && loadDeviceProc(getProc, device, "vkUpdateDescriptorSets", updateDescriptorSets, error);
    ok = ok && loadDeviceProc(getProc, device, "vkCreateDescriptorSetLayout", createDescriptorSetLayout, error);
    ok = ok && loadDeviceProc(getProc, device, "vkDestroyDescriptorSetLayout", destroyDescriptorSetLayout, error);
    ok = ok && loadDeviceProc(getProc, device, "vkCreateDescriptorPool", createDescriptorPool, error);
    ok = ok && loadDeviceProc(getProc, device, "vkDestroyDescriptorPool", destroyDescriptorPool, error);
    ok = ok && loadDeviceProc(getProc, device, "vkAllocateDescriptorSets", allocateDescriptorSets, error);
    ok = ok && loadDeviceProc(getProc, device, "vkCreatePipelineLayout", createPipelineLayout, error);
    ok = ok && loadDeviceProc(getProc, device, "vkDestroyPipelineLayout", destroyPipelineLayout, error);
    ok = ok && loadDeviceProc(getProc, device, "vkCreateShaderModule", createShaderModule, error);
    ok = ok && loadDeviceProc(getProc, device, "vkDestroyShaderModule", destroyShaderModule, error);
    ok = ok && loadDeviceProc(getProc, device, "vkCreateComputePipelines", createComputePipelines, error);
    ok = ok && loadDeviceProc(getProc, device, "vkDestroyPipeline", destroyPipeline, error);
    ok = ok && loadDeviceProc(getProc, device, "vkCreateFence", createFence, error);
    ok = ok && loadDeviceProc(getProc, device, "vkDestroyFence", destroyFence, error);
    ok = ok && loadDeviceProc(getProc, device, "vkWaitForFences", waitForFences, error);
    ok = ok && loadDeviceProc(getProc, device, "vkResetFences", resetFences, error);
    ok = ok && loadDeviceProc(getProc, device, "vkQueueSubmit", queueSubmit, error);
    ok = ok && loadDeviceProc(getProc, device, "vkQueueWaitIdle", queueWaitIdle, error);
    ok = ok && loadDeviceProc(getProc, device, "vkCreateQueryPool", createQueryPool, error);
    ok = ok && loadDeviceProc(getProc, device, "vkDestroyQueryPool", destroyQueryPool, error);
    return ok;
}

bool VulkanApi::loadHostImport(VkDevice device, std::string& error) {
    return loadDeviceProc(getDeviceProcAddr, device, "vkGetMemoryHostPointerPropertiesEXT",
                          getMemoryHostPointerProperties, error);
}
