// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#pragma once

#include "asagiri/asagiri.h"
#include "vulkan_loader.h"

#include <cstring>
#include <string>
#include <vector>

namespace render_test {

constexpr uint32_t kNoQueueFamily = 0xFFFFFFFFu;

template <typename Handle> asagiri_vulkan_handle handle_to_u64(Handle value) {
    return static_cast<asagiri_vulkan_handle>(reinterpret_cast<uintptr_t>(value));
}

template <typename Handle> Handle u64_to_handle(asagiri_vulkan_handle value) {
    return reinterpret_cast<Handle>(static_cast<uintptr_t>(value));
}

struct TestVulkan {
    VulkanLoader loader;
    PFN_vkGetInstanceProcAddr getInstanceProcAddr = nullptr;
    PFN_vkCreateInstance createInstance = nullptr;
    PFN_vkDestroyInstance destroyInstance = nullptr;
    PFN_vkEnumeratePhysicalDevices enumeratePhysicalDevices = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties getPhysicalDeviceQueueFamilyProperties = nullptr;
    PFN_vkEnumerateDeviceExtensionProperties enumerateDeviceExtensionProperties = nullptr;
    PFN_vkGetPhysicalDeviceFeatures2 getPhysicalDeviceFeatures2 = nullptr;
    PFN_vkCreateDevice createDevice = nullptr;
    PFN_vkDestroyDevice destroyDevice = nullptr;
    PFN_vkGetDeviceQueue getDeviceQueue = nullptr;
    PFN_vkCreateSemaphore createSemaphore = nullptr;
    PFN_vkDestroySemaphore destroySemaphore = nullptr;
    PFN_vkCreateFence createFence = nullptr;
    PFN_vkDestroyFence destroyFence = nullptr;
    PFN_vkWaitForFences waitForFences = nullptr;
    PFN_vkQueueSubmit queueSubmit = nullptr;
    PFN_vkDeviceWaitIdle deviceWaitIdle = nullptr;
};

template <typename Function>
inline bool loadInstanceProc(PFN_vkGetInstanceProcAddr getProc, VkInstance instance, const char* name, Function& out,
                      std::string& error) {
    out = reinterpret_cast<Function>(getProc(instance, name));
    if (out == nullptr) {
        error = std::string("missing Vulkan function ") + name;
        return false;
    }
    return true;
}

template <typename Function>
inline bool loadDeviceProc(PFN_vkGetDeviceProcAddr getProc, VkDevice device, const char* name, Function& out,
                    std::string& error) {
    out = reinterpret_cast<Function>(getProc(device, name));
    if (out == nullptr) {
        error = std::string("missing Vulkan function ") + name;
        return false;
    }
    return true;
}

inline bool loadVulkanLibrary(TestVulkan& vk, std::string& error) {
    if (!vk.loader.loadLibrary(error)) { return false; }
    vk.getInstanceProcAddr =
        reinterpret_cast<PFN_vkGetInstanceProcAddr>(vk.loader.libraryProc("vkGetInstanceProcAddr"));
    if (vk.getInstanceProcAddr == nullptr) {
        error = "missing Vulkan function vkGetInstanceProcAddr";
        return false;
    }
    return loadInstanceProc(vk.getInstanceProcAddr, nullptr, "vkCreateInstance", vk.createInstance, error);
}

inline bool loadInstanceFunctions(TestVulkan& vk, VkInstance instance, std::string& error) {
    bool ok = true;
    ok = ok && loadInstanceProc(vk.getInstanceProcAddr, instance, "vkDestroyInstance", vk.destroyInstance, error);
    ok = ok && loadInstanceProc(vk.getInstanceProcAddr, instance, "vkEnumeratePhysicalDevices",
                                vk.enumeratePhysicalDevices, error);
    ok = ok && loadInstanceProc(vk.getInstanceProcAddr, instance, "vkGetPhysicalDeviceQueueFamilyProperties",
                                vk.getPhysicalDeviceQueueFamilyProperties, error);
    ok = ok && loadInstanceProc(vk.getInstanceProcAddr, instance, "vkEnumerateDeviceExtensionProperties",
                                vk.enumerateDeviceExtensionProperties, error);
    ok = ok && loadInstanceProc(vk.getInstanceProcAddr, instance, "vkGetPhysicalDeviceFeatures2",
                                vk.getPhysicalDeviceFeatures2, error);
    ok = ok && loadInstanceProc(vk.getInstanceProcAddr, instance, "vkCreateDevice", vk.createDevice, error);
    return ok;
}

inline bool loadDeviceFunctions(TestVulkan& vk, VkDevice device, std::string& error) {
    const PFN_vkGetDeviceProcAddr getProc = vk.loader.getDeviceProcAddr;
    bool ok = true;
    ok = ok && loadDeviceProc(getProc, device, "vkDestroyDevice", vk.destroyDevice, error);
    ok = ok && loadDeviceProc(getProc, device, "vkGetDeviceQueue", vk.getDeviceQueue, error);
    ok = ok && loadDeviceProc(getProc, device, "vkCreateSemaphore", vk.createSemaphore, error);
    ok = ok && loadDeviceProc(getProc, device, "vkDestroySemaphore", vk.destroySemaphore, error);
    ok = ok && loadDeviceProc(getProc, device, "vkCreateFence", vk.createFence, error);
    ok = ok && loadDeviceProc(getProc, device, "vkDestroyFence", vk.destroyFence, error);
    ok = ok && loadDeviceProc(getProc, device, "vkWaitForFences", vk.waitForFences, error);
    ok = ok && loadDeviceProc(getProc, device, "vkQueueSubmit", vk.queueSubmit, error);
    ok = ok && loadDeviceProc(getProc, device, "vkDeviceWaitIdle", vk.deviceWaitIdle, error);
    return ok;
}

struct TestContext {
    TestVulkan vk;
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queueFamily = 0;
    bool transformFeedback = false;
    bool dualSrcBlend = false;
    bool depthBiasClamp = false;
    bool samplerAnisotropy = false;
    bool vertexStores = false, fragmentStores = false;
};

inline bool queryOptionalFeatures(TestContext& ctx, std::string& error) {
    uint32_t count = 0;
    const auto enumerate = ctx.vk.enumerateDeviceExtensionProperties;
    if (enumerate(ctx.physicalDevice, nullptr, &count, nullptr) != VK_SUCCESS) {
        error = "vkEnumerateDeviceExtensionProperties count failed";
        return false;
    }
    std::vector<VkExtensionProperties> extensions(count);
    if (count && enumerate(ctx.physicalDevice, nullptr, &count, extensions.data()) != VK_SUCCESS) {
        error = "vkEnumerateDeviceExtensionProperties failed";
        return false;
    }
    VkPhysicalDeviceTransformFeedbackFeaturesEXT feedback{};
    feedback.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT;
    VkPhysicalDeviceFeatures2 available{};
    available.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    for (const auto& ext : extensions) {
        if (std::strcmp(ext.extensionName, VK_EXT_TRANSFORM_FEEDBACK_EXTENSION_NAME) == 0) {
            available.pNext = &feedback;
            break;
        }
    }
    ctx.vk.getPhysicalDeviceFeatures2(ctx.physicalDevice, &available);
    ctx.transformFeedback = feedback.transformFeedback;
    ctx.dualSrcBlend = available.features.dualSrcBlend;
    ctx.depthBiasClamp = available.features.depthBiasClamp;
    ctx.samplerAnisotropy = available.features.samplerAnisotropy;
    ctx.vertexStores = available.features.vertexPipelineStoresAndAtomics;
    ctx.fragmentStores = available.features.fragmentStoresAndAtomics;
    return true;
}

inline bool createTestContext(TestContext& ctx, std::string& error) {
    if (!loadVulkanLibrary(ctx.vk, error)) { return false; }

    VkApplicationInfo application{};
    application.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    application.pApplicationName = "asagiri-test-submission-loop";
    application.applicationVersion = 1;
    application.pEngineName = "none";
    application.engineVersion = 0;
    application.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo instanceInfo{};
    instanceInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    instanceInfo.pApplicationInfo = &application;
    VkResult result = ctx.vk.createInstance(&instanceInfo, nullptr, &ctx.instance);
    if (result != VK_SUCCESS) {
        error = "vkCreateInstance failed";
        return false;
    }
    if (!loadInstanceFunctions(ctx.vk, ctx.instance, error)) { return false; }

    uint32_t deviceCount = 0;
    result = ctx.vk.enumeratePhysicalDevices(ctx.instance, &deviceCount, nullptr);
    if (result != VK_SUCCESS || deviceCount == 0) {
        error = "no Vulkan physical device";
        return false;
    }
    std::vector<VkPhysicalDevice> devices(deviceCount);
    result = ctx.vk.enumeratePhysicalDevices(ctx.instance, &deviceCount, devices.data());
    if (result != VK_SUCCESS) {
        error = "vkEnumeratePhysicalDevices failed";
        return false;
    }
    ctx.physicalDevice = devices[0];

    uint32_t familyCount = 0;
    ctx.vk.getPhysicalDeviceQueueFamilyProperties(ctx.physicalDevice, &familyCount, nullptr);
    if (familyCount == 0) {
        error = "no Vulkan queue family";
        return false;
    }
    std::vector<VkQueueFamilyProperties> families(familyCount);
    ctx.vk.getPhysicalDeviceQueueFamilyProperties(ctx.physicalDevice, &familyCount, families.data());
    uint32_t selected = kNoQueueFamily;
    for (uint32_t i = 0; i < familyCount; ++i) {
        if ((families[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0) {
            selected = i;
            break;
        }
    }
    if (selected == kNoQueueFamily) {
        for (uint32_t i = 0; i < familyCount; ++i) {
            if ((families[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0) {
                selected = i;
                break;
            }
        }
    }
    if (selected == kNoQueueFamily) {
        error = "no graphics or compute queue family";
        return false;
    }
    ctx.queueFamily = selected;
    if (!queryOptionalFeatures(ctx, error)) { return false; }

    const float queuePriority = 1.0f;
    VkDeviceQueueCreateInfo queueInfo{};
    queueInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queueInfo.queueFamilyIndex = ctx.queueFamily;
    queueInfo.queueCount = 1;
    queueInfo.pQueuePriorities = &queuePriority;
    VkPhysicalDeviceVulkan13Features features{};
    features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    features.dynamicRendering = VK_TRUE;
    VkDeviceCreateInfo deviceInfo{};
    VkPhysicalDeviceFeatures core{};
    core.independentBlend = VK_TRUE;
    core.dualSrcBlend = ctx.dualSrcBlend;
    core.depthBiasClamp = ctx.depthBiasClamp;
    core.samplerAnisotropy = ctx.samplerAnisotropy;
    core.vertexPipelineStoresAndAtomics = ctx.vertexStores;
    core.fragmentStoresAndAtomics = ctx.fragmentStores;
    VkPhysicalDeviceTransformFeedbackFeaturesEXT feedback{};
    const char* extension = VK_EXT_TRANSFORM_FEEDBACK_EXTENSION_NAME;
    if (ctx.transformFeedback) {
        feedback.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT;
        feedback.transformFeedback = VK_TRUE;
        features.pNext = &feedback;
        deviceInfo.enabledExtensionCount = 1;
        deviceInfo.ppEnabledExtensionNames = &extension;
    }
    deviceInfo.pEnabledFeatures = &core;
    deviceInfo.pNext = &features;
    deviceInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    deviceInfo.queueCreateInfoCount = 1;
    deviceInfo.pQueueCreateInfos = &queueInfo;
    result = ctx.vk.createDevice(ctx.physicalDevice, &deviceInfo, nullptr, &ctx.device);
    if (result != VK_SUCCESS) {
        error = "vkCreateDevice failed";
        return false;
    }
    if (!loadDeviceFunctions(ctx.vk, ctx.device, error) || !ctx.vk.loader.loadDevice(ctx.device, error)) { return false; }
    if (ctx.transformFeedback && !ctx.vk.loader.has_transform_feedback) {
        error = "VK_EXT_transform_feedback enabled but its device commands are missing";
        return false;
    }
    ctx.vk.getDeviceQueue(ctx.device, ctx.queueFamily, 0, &ctx.queue);
    if (ctx.queue == VK_NULL_HANDLE) {
        error = "vkGetDeviceQueue returned a null queue";
        return false;
    }
    return true;
}

inline void destroyTestContext(TestContext& ctx) {
    if (ctx.device != VK_NULL_HANDLE) {
        if (ctx.vk.deviceWaitIdle != nullptr) { ctx.vk.deviceWaitIdle(ctx.device); }
        if (ctx.vk.destroyDevice != nullptr) { ctx.vk.destroyDevice(ctx.device, nullptr); }
        ctx.device = VK_NULL_HANDLE;
    }
    if (ctx.instance != VK_NULL_HANDLE) {
        if (ctx.vk.destroyInstance != nullptr) { ctx.vk.destroyInstance(ctx.instance, nullptr); }
        ctx.instance = VK_NULL_HANDLE;
    }
}

} // namespace render_test
