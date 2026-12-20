// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "bench.h"
#include "cases.h"
#include "gpu_context.h"
#include "host_memory.h"
#include "probe_common.h"
#include "vk_loader.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

constexpr int kExitOk = 0;
constexpr int kExitCaseFailed = 1;
constexpr int kExitSetupFailed = 2;
constexpr int kDefaultDevice = -1;

struct PhysicalInfo {
    VkPhysicalDeviceProperties properties{};
    VkPhysicalDeviceDriverProperties driver{};
    VkPhysicalDeviceMaintenance3Properties maintenance{};
    VkPhysicalDeviceExternalMemoryHostPropertiesEXT host{};
};

VKAPI_ATTR VkBool32 VKAPI_CALL debugUtilsCallback(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                                                  VkDebugUtilsMessageTypeFlagsEXT types,
                                                  const VkDebugUtilsMessengerCallbackDataEXT* data, void* userData) {
    (void)severity;
    (void)types;
    (void)data;
    auto* count = static_cast<std::atomic<uint32_t>*>(userData);
    count->fetch_add(1, std::memory_order_relaxed);
    return VK_FALSE;
}

bool parseArgs(int argc, char** argv, int& deviceIndex) {
    deviceIndex = kDefaultDevice;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--device") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "error: --device needs an index\n");
                return false;
            }
            char* end = nullptr;
            const long value = std::strtol(argv[++i], &end, 10);
            if (end == argv[i] || *end != '\0' || value < 0) {
                std::fprintf(stderr, "error: --device index is not valid\n");
                return false;
            }
            deviceIndex = static_cast<int>(value);
            continue;
        }
        std::fprintf(stderr, "error: unknown argument\n");
        return false;
    }
    return true;
}

const char* deviceTypeName(VkPhysicalDeviceType type) {
    switch (type) {
        case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return "discrete";
        case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return "integrated";
        case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return "virtual";
        case VK_PHYSICAL_DEVICE_TYPE_CPU: return "cpu";
        default: return "other";
    }
}

bool enumerateInstanceLayers(VulkanApi& api, std::vector<VkLayerProperties>& layers, std::string& error) {
    uint32_t count = 0;
    VkResult result = api.enumerateInstanceLayerProperties(&count, nullptr);
    if (result != VK_SUCCESS) {
        error = std::string("vkEnumerateInstanceLayerProperties failed: ") + formatVkResult(result);
        return false;
    }
    layers.resize(count);
    if (count == 0) { return true; }
    result = api.enumerateInstanceLayerProperties(&count, layers.data());
    if (result != VK_SUCCESS) {
        error = std::string("vkEnumerateInstanceLayerProperties failed: ") + formatVkResult(result);
        return false;
    }
    return true;
}

bool enumerateInstanceExtensions(VulkanApi& api, std::vector<VkExtensionProperties>& extensions, std::string& error) {
    uint32_t count = 0;
    VkResult result = api.enumerateInstanceExtensionProperties(nullptr, &count, nullptr);
    if (result != VK_SUCCESS) {
        error = std::string("vkEnumerateInstanceExtensionProperties failed: ") + formatVkResult(result);
        return false;
    }
    extensions.resize(count);
    if (count == 0) { return true; }
    result = api.enumerateInstanceExtensionProperties(nullptr, &count, extensions.data());
    if (result != VK_SUCCESS) {
        error = std::string("vkEnumerateInstanceExtensionProperties failed: ") + formatVkResult(result);
        return false;
    }
    return true;
}

bool hasExtension(const std::vector<VkExtensionProperties>& extensions, const char* name) {
    for (const VkExtensionProperties& extension : extensions) {
        if (std::string(extension.extensionName) == name) { return true; }
    }
    return false;
}

void queryPhysicalInfo(VulkanApi& api, VkPhysicalDevice physicalDevice, bool queryHost, PhysicalInfo& info) {
    info = PhysicalInfo{};
    info.driver.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
    info.maintenance.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES;
    info.maintenance.pNext = nullptr;
    info.driver.pNext = &info.maintenance;
    info.host.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT;
    if (queryHost) {
        info.host.pNext = nullptr;
        info.maintenance.pNext = &info.host;
    }
    VkPhysicalDeviceProperties2 properties2{};
    properties2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    properties2.pNext = &info.driver;
    api.getPhysicalDeviceProperties2(physicalDevice, &properties2);
    info.properties = properties2.properties;
}

bool enumerateDeviceExtensions(VulkanApi& api, VkPhysicalDevice physicalDevice,
                               std::vector<VkExtensionProperties>& extensions, std::string& error) {
    uint32_t count = 0;
    VkResult result = api.enumerateDeviceExtensionProperties(physicalDevice, nullptr, &count, nullptr);
    if (result != VK_SUCCESS) {
        error = std::string("vkEnumerateDeviceExtensionProperties failed: ") + formatVkResult(result);
        return false;
    }
    extensions.resize(count);
    if (count == 0) { return true; }
    result = api.enumerateDeviceExtensionProperties(physicalDevice, nullptr, &count, extensions.data());
    if (result != VK_SUCCESS) {
        error = std::string("vkEnumerateDeviceExtensionProperties failed: ") + formatVkResult(result);
        return false;
    }
    return true;
}

bool queryQueueFamilies(VulkanApi& api, VkPhysicalDevice physicalDevice,
                        std::vector<VkQueueFamilyProperties>& families) {
    uint32_t count = 0;
    api.getPhysicalDeviceQueueFamilyProperties(physicalDevice, &count, nullptr);
    families.resize(count);
    if (count > 0) { api.getPhysicalDeviceQueueFamilyProperties(physicalDevice, &count, families.data()); }
    return !families.empty();
}

bool chooseQueueFamily(const std::vector<VkQueueFamilyProperties>& families, uint32_t& index) {
    const auto pick = [&families, &index](VkQueueFlags required, bool needTimestamp) -> bool {
        for (uint32_t i = 0; i < static_cast<uint32_t>(families.size()); ++i) {
            const bool matches = (families[i].queueFlags & required) == required;
            const bool timestamp = !needTimestamp || families[i].timestampValidBits > 0;
            if (matches && timestamp) {
                index = i;
                return true;
            }
        }
        return false;
    };
    if (pick(VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT, true)) return true;
    if (pick(VK_QUEUE_COMPUTE_BIT, true)) return true;
    if (pick(VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT, false)) return true;
    return pick(VK_QUEUE_COMPUTE_BIT, false);
}

void printHostPointerTypes(GpuContext& context) {
    if (!context.hasHostImport) {
        std::printf("host pointer memory types: skipped (VK_EXT_external_memory_host not present)\n");
        return;
    }
    HostMemory probe;
    if (!probe.reserve(static_cast<size_t>(kProbeBytes), true) || !probe.commitAll()) {
        std::printf("host pointer memory types: skipped (VirtualAlloc failed)\n");
        return;
    }
    VkMemoryHostPointerPropertiesEXT properties{};
    properties.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
    const VkResult result = context.api->getMemoryHostPointerProperties(
        context.device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, probe.data(), &properties);
    if (result != VK_SUCCESS) {
        std::printf("host pointer memory types: failed (vkGetMemoryHostPointerPropertiesEXT, %s)\n",
                    formatVkResult(result).c_str());
        return;
    }
    std::printf("host pointer memory types: 0x%08X\n", properties.memoryTypeBits);
    for (uint32_t index = 0; index < context.memoryProperties.memoryTypeCount; ++index) {
        if ((properties.memoryTypeBits & (1u << index)) == 0) { continue; }
        const VkMemoryPropertyFlags flags = context.memoryProperties.memoryTypes[index].propertyFlags;
        std::printf("  memory type %u: %s\n", index, memoryPropertyNames(flags).c_str());
    }
}

void printWatchCounts(const WatchCounts& counts) {
    if (counts.reportedKnown) {
        std::printf("pages: reported %zu, expected %zu\n", counts.reported, counts.expected);
    } else {
        std::printf("pages: reported n/a, expected %zu\n", counts.expected);
    }
}

struct Runtime {
    VulkanApi api;
    VkInstance instance = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT messenger = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    std::atomic<uint32_t> validationMessages{0};
    bool layerEnabled = false;
    bool debugUtilsAvailable = false;

    bool countValidation() const { return layerEnabled && debugUtilsAvailable; }

    void shutdown() {
        if (device != VK_NULL_HANDLE) {
            if (api.destroyDevice != nullptr) { api.destroyDevice(device, nullptr); }
            device = VK_NULL_HANDLE;
        }
        if (messenger != VK_NULL_HANDLE) {
            if (api.destroyDebugUtilsMessenger != nullptr) {
                api.destroyDebugUtilsMessenger(instance, messenger, nullptr);
            }
            messenger = VK_NULL_HANDLE;
        }
        if (instance != VK_NULL_HANDLE) {
            if (api.destroyInstance != nullptr) { api.destroyInstance(instance, nullptr); }
            instance = VK_NULL_HANDLE;
        }
    }
};

struct DeviceResources {
    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    PhysicalInfo info{};
    std::vector<VkQueueFamilyProperties> queueFamilies;
    uint32_t queueFamily = 0;
    VkPhysicalDeviceMemoryProperties memoryProperties{};
    bool hasHostImport = false;
};

struct CaseOutcomes {
    CaseResult small;
    CaseResult large;
    CaseResult pieces;
    CaseResult lateWrite;
    CaseResult watch;
    CaseResult watchReset;
    CaseResult watchSubmit;
    CaseResult committedBlocks;
    CaseResult holes;
    WatchCounts watchCounts;
    WatchCounts watchResetCounts;
    WatchCounts watchSubmitCounts;
    std::string speedOutput;
};

void printError(const std::string& error) { std::fprintf(stderr, "error: %s\n", error.c_str()); }

bool createVulkanInstance(Runtime& runtime, std::string& error) {
    std::vector<VkLayerProperties> layers;
    if (!enumerateInstanceLayers(runtime.api, layers, error)) { return false; }
    for (const VkLayerProperties& layer : layers) {
        if (std::string(layer.layerName) == "VK_LAYER_KHRONOS_validation") { runtime.layerEnabled = true; }
    }
    std::vector<VkExtensionProperties> instanceExtensions;
    if (!enumerateInstanceExtensions(runtime.api, instanceExtensions, error)) { return false; }
    runtime.debugUtilsAvailable = hasExtension(instanceExtensions, VK_EXT_DEBUG_UTILS_EXTENSION_NAME);

    VkApplicationInfo application{};
    application.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    application.pApplicationName = "asagiri-host-import";
    application.applicationVersion = 1;
    application.pEngineName = "none";
    application.engineVersion = 0;
    application.apiVersion = VK_API_VERSION_1_2;

    std::vector<const char*> enabledLayers;
    if (runtime.layerEnabled) { enabledLayers.push_back("VK_LAYER_KHRONOS_validation"); }
    std::vector<const char*> enabledExtensions;
    if (runtime.layerEnabled && runtime.debugUtilsAvailable) {
        enabledExtensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    }
    VkInstanceCreateInfo instanceInfo{};
    instanceInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    instanceInfo.pApplicationInfo = &application;
    instanceInfo.enabledLayerCount = static_cast<uint32_t>(enabledLayers.size());
    instanceInfo.ppEnabledLayerNames = enabledLayers.empty() ? nullptr : enabledLayers.data();
    instanceInfo.enabledExtensionCount = static_cast<uint32_t>(enabledExtensions.size());
    instanceInfo.ppEnabledExtensionNames = enabledExtensions.empty() ? nullptr : enabledExtensions.data();
    const VkResult result = runtime.api.createInstance(&instanceInfo, nullptr, &runtime.instance);
    if (result != VK_SUCCESS) {
        error = std::string("vkCreateInstance failed: ") + formatVkResult(result);
        return false;
    }
    return runtime.api.loadInstance(runtime.instance, error);
}

bool setupValidation(Runtime& runtime, std::string& error) {
    if (!runtime.countValidation()) { return true; }
    if (!runtime.api.loadDebugUtils(runtime.instance, error)) { return false; }
    VkDebugUtilsMessengerCreateInfoEXT messengerInfo{};
    messengerInfo.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
    messengerInfo.messageSeverity =
        VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
    messengerInfo.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                                VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                                VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
    messengerInfo.pfnUserCallback = debugUtilsCallback;
    messengerInfo.pUserData = &runtime.validationMessages;
    const VkResult result =
        runtime.api.createDebugUtilsMessenger(runtime.instance, &messengerInfo, nullptr, &runtime.messenger);
    if (result != VK_SUCCESS) {
        error = std::string("vkCreateDebugUtilsMessengerEXT failed: ") + formatVkResult(result);
        return false;
    }
    return true;
}

bool enumeratePhysicalDevices(Runtime& runtime, std::vector<VkPhysicalDevice>& devices, std::string& error) {
    uint32_t deviceCount = 0;
    VkResult result = runtime.api.enumeratePhysicalDevices(runtime.instance, &deviceCount, nullptr);
    if (result != VK_SUCCESS) {
        error = std::string("vkEnumeratePhysicalDevices failed: ") + formatVkResult(result);
        return false;
    }
    devices.resize(deviceCount);
    if (deviceCount > 0) {
        result = runtime.api.enumeratePhysicalDevices(runtime.instance, &deviceCount, devices.data());
        if (result != VK_SUCCESS) {
            error = std::string("vkEnumeratePhysicalDevices failed: ") + formatVkResult(result);
            return false;
        }
    }
    if (devices.empty()) {
        error = "no Vulkan physical device";
        return false;
    }
    return true;
}

void printDeviceList(Runtime& runtime, const std::vector<VkPhysicalDevice>& devices) {
    std::printf("devices:\n");
    for (uint32_t i = 0; i < static_cast<uint32_t>(devices.size()); ++i) {
        PhysicalInfo info;
        queryPhysicalInfo(runtime.api, devices[i], false, info);
        std::printf("  [%u] %s (%s, driver %s %s)\n", i, info.properties.deviceName,
                    deviceTypeName(info.properties.deviceType), info.driver.driverName, info.driver.driverInfo);
    }
}

bool selectDevice(Runtime& runtime, const std::vector<VkPhysicalDevice>& devices, int requested, int& selected,
                  std::string& error) {
    selected = requested;
    if (selected == kDefaultDevice) {
        selected = 0;
        for (uint32_t i = 0; i < static_cast<uint32_t>(devices.size()); ++i) {
            PhysicalInfo info;
            queryPhysicalInfo(runtime.api, devices[i], false, info);
            if (info.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
                selected = static_cast<int>(i);
                break;
            }
        }
    }
    if (selected < 0 || selected >= static_cast<int>(devices.size())) {
        error = "device index is out of range";
        return false;
    }
    return true;
}

bool queryDeviceDetails(Runtime& runtime, VkPhysicalDevice physicalDevice, DeviceResources& details,
                        std::string& error) {
    details.physicalDevice = physicalDevice;
    std::vector<VkExtensionProperties> deviceExtensions;
    if (!enumerateDeviceExtensions(runtime.api, physicalDevice, deviceExtensions, error)) { return false; }
    details.hasHostImport = hasExtension(deviceExtensions, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
    queryPhysicalInfo(runtime.api, physicalDevice, details.hasHostImport, details.info);
    runtime.api.getPhysicalDeviceMemoryProperties(physicalDevice, &details.memoryProperties);
    if (!queryQueueFamilies(runtime.api, physicalDevice, details.queueFamilies)) {
        error = "no queue families";
        return false;
    }
    if (!chooseQueueFamily(details.queueFamilies, details.queueFamily)) {
        error = "no compute queue family";
        return false;
    }
    return true;
}

void printDeviceInfo(int selected, const DeviceResources& details) {
    std::printf("device: [%d] %s\n", selected, details.info.properties.deviceName);
    std::printf("driver: %s %s\n", details.info.driver.driverName, details.info.driver.driverInfo);
    if (details.hasHostImport) {
        std::printf("minImportedHostPointerAlignment: %llu bytes\n",
                    static_cast<unsigned long long>(details.info.host.minImportedHostPointerAlignment));
    } else {
        std::printf("minImportedHostPointerAlignment: n/a (VK_EXT_external_memory_host not present)\n");
    }
    std::printf("maxMemoryAllocationSize: %llu bytes\n",
                static_cast<unsigned long long>(details.info.maintenance.maxMemoryAllocationSize));
    std::printf("maxMemoryAllocationCount: %u\n", details.info.properties.limits.maxMemoryAllocationCount);
}

bool createLogicalDevice(Runtime& runtime, const DeviceResources& details, std::string& error) {
    const float queuePriority = 1.0f;
    VkDeviceQueueCreateInfo queueInfo{};
    queueInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queueInfo.queueFamilyIndex = details.queueFamily;
    queueInfo.queueCount = 1;
    queueInfo.pQueuePriorities = &queuePriority;
    const char* deviceExtensionNames[] = {VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME};
    VkDeviceCreateInfo deviceInfo{};
    deviceInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    deviceInfo.queueCreateInfoCount = 1;
    deviceInfo.pQueueCreateInfos = &queueInfo;
    deviceInfo.enabledExtensionCount = details.hasHostImport ? 1u : 0u;
    deviceInfo.ppEnabledExtensionNames = details.hasHostImport ? deviceExtensionNames : nullptr;
    const VkResult result = runtime.api.createDevice(details.physicalDevice, &deviceInfo, nullptr, &runtime.device);
    if (result != VK_SUCCESS) {
        error = std::string("vkCreateDevice failed: ") + formatVkResult(result);
        return false;
    }
    return true;
}

bool loadDeviceFunctions(Runtime& runtime, bool hasHostImport, std::string& error) {
    if (!runtime.api.loadDevice(runtime.device, error)) { return false; }
    return !hasHostImport || runtime.api.loadHostImport(runtime.device, error);
}

bool setupContext(Runtime& runtime, const DeviceResources& details, GpuContext& context, std::string& error) {
    context.api = &runtime.api;
    context.physicalDevice = details.physicalDevice;
    context.device = runtime.device;
    context.queueFamily = details.queueFamily;
    context.memoryProperties = details.memoryProperties;
    context.minImportAlignment = details.hasHostImport ? details.info.host.minImportedHostPointerAlignment : 0;
    context.maxAllocationSize = details.info.maintenance.maxMemoryAllocationSize;
    context.maxAllocationCount = details.info.properties.limits.maxMemoryAllocationCount;
    context.maxStorageBufferRange = details.info.properties.limits.maxStorageBufferRange;
    context.maxWorkGroupCountX = details.info.properties.limits.maxComputeWorkGroupCount[0];
    context.queueHasGraphics = (details.queueFamilies[details.queueFamily].queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0;
    context.hasHostImport = details.hasHostImport;
    context.timestampPeriodNs = static_cast<double>(details.info.properties.limits.timestampPeriod);
    context.timestampValidBits = details.queueFamilies[details.queueFamily].timestampValidBits;
    runtime.api.getDeviceQueue(runtime.device, details.queueFamily, 0, &context.queue);
    const VkCallResult setup = context.setupCompute();
    if (!setup.ok()) {
        error = std::string(setup.call) + " failed: " + formatVkResult(setup.result);
        return false;
    }
    return true;
}

void printQueueGraphicsNotice(const GpuContext& context) {
    if (!context.queueHasGraphics) {
        std::printf("vertex buffer bind: skipped (selected queue family has no VK_QUEUE_GRAPHICS_BIT)\n");
    }
}

void runAllCases(GpuContext& context, CaseOutcomes& outcomes) {
    // The holes case runs last: on some drivers a rejected import makes later allocations fail.
    outcomes.small = runCaseSmall(context);
    outcomes.large = runCaseLarge(context);
    outcomes.pieces = runCasePieces(context);
    outcomes.lateWrite = runCaseLateWrite(context);
    outcomes.watch = runCaseWatch(context, outcomes.watchCounts);
    outcomes.watchReset = runCaseWatchReset(context, outcomes.watchResetCounts);
    outcomes.watchSubmit = runCaseWatchSubmit(context, outcomes.watchSubmitCounts);
    outcomes.committedBlocks = runCaseCommittedBlocks(context);
    runBenchmarks(context, outcomes.speedOutput);
    outcomes.holes = runCaseHoles(context);
}

void printCaseOutcomes(const CaseOutcomes& outcomes) {
    printCaseResult("small", outcomes.small);
    printCaseResult("large", outcomes.large);
    printCaseResult("pieces", outcomes.pieces);
    printCaseResult("committed-blocks", outcomes.committedBlocks);
    printCaseResult("holes", outcomes.holes);
    printCaseResult("late-write", outcomes.lateWrite);
    printCaseResult("watch", outcomes.watch);
    printWatchCounts(outcomes.watchCounts);
    printCaseResult("watch-reset", outcomes.watchReset);
    printWatchCounts(outcomes.watchResetCounts);
    printCaseResult("watch-submit", outcomes.watchSubmit);
    printWatchCounts(outcomes.watchSubmitCounts);
    std::fputs(outcomes.speedOutput.c_str(), stdout);
}

void printValidationSummary(const Runtime& runtime) {
    if (!runtime.layerEnabled) {
        std::printf("validation: Khronos validation layer not present, messages: 0\n");
        return;
    }
    if (runtime.countValidation()) {
        std::printf("validation: Khronos validation layer, messages: %u\n", runtime.validationMessages.load());
        return;
    }
    std::printf("validation: Khronos validation layer, messages: unavailable (VK_EXT_debug_utils not present)\n");
}

} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    int requestedDevice = kDefaultDevice;
    if (!parseArgs(argc, argv, requestedDevice)) { return kExitSetupFailed; }

    Runtime runtime;
    std::string error;
    if (!runtime.api.loadLibrary(error) || !runtime.api.loadGlobal(error) || !createVulkanInstance(runtime, error) ||
        !setupValidation(runtime, error)) {
        printError(error);
        runtime.shutdown();
        return kExitSetupFailed;
    }

    std::vector<VkPhysicalDevice> physicalDevices;
    if (!enumeratePhysicalDevices(runtime, physicalDevices, error)) {
        printError(error);
        runtime.shutdown();
        return kExitSetupFailed;
    }
    printDeviceList(runtime, physicalDevices);

    int selected = 0;
    if (!selectDevice(runtime, physicalDevices, requestedDevice, selected, error)) {
        printError(error);
        runtime.shutdown();
        return kExitSetupFailed;
    }

    DeviceResources details;
    if (!queryDeviceDetails(runtime, physicalDevices[static_cast<size_t>(selected)], details, error)) {
        printError(error);
        runtime.shutdown();
        return kExitSetupFailed;
    }
    printDeviceInfo(selected, details);

    if (!createLogicalDevice(runtime, details, error) || !loadDeviceFunctions(runtime, details.hasHostImport, error)) {
        printError(error);
        runtime.shutdown();
        return kExitSetupFailed;
    }

    GpuContext context;
    if (!setupContext(runtime, details, context, error)) {
        printError(error);
        context.destroyCompute();
        runtime.shutdown();
        return kExitSetupFailed;
    }

    printHostPointerTypes(context);
    printQueueGraphicsNotice(context);

    CaseOutcomes outcomes;
    runAllCases(context, outcomes);
    printCaseOutcomes(outcomes);

    context.destroyCompute();
    runtime.shutdown();
    printValidationSummary(runtime);
    return (outcomes.small.ok() && outcomes.lateWrite.ok()) ? kExitOk : kExitCaseFailed;
}
