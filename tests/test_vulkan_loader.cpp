// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "vulkan_loader.h"

#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <string>

namespace {

int failures = 0;

void expect(const char* what, bool ok) {
    if (!ok) {
        std::fprintf(stderr, "%s failed\n", what);
        ++failures;
    }
}

// The device handle points at an export table. None of these function pointers are called.
struct DeviceExports {
    PFN_vkCmdBeginRendering begin = nullptr;
    PFN_vkCmdEndRendering end = nullptr;
    PFN_vkCmdBeginRenderingKHR begin_khr = nullptr;
    PFN_vkCmdEndRenderingKHR end_khr = nullptr;
    const char* missing = nullptr;
    const char* missing_alias = nullptr;
};

VKAPI_ATTR void VKAPI_CALL core_begin(VkCommandBuffer, const VkRenderingInfo*) {}
VKAPI_ATTR void VKAPI_CALL core_end(VkCommandBuffer) {}
VKAPI_ATTR void VKAPI_CALL khr_begin(VkCommandBuffer, const VkRenderingInfoKHR*) {}
VKAPI_ATTR void VKAPI_CALL khr_end(VkCommandBuffer) {}
VKAPI_ATTR void VKAPI_CALL other_command() {}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL get_device_proc(VkDevice device, const char* name) {
    const auto& exports = *reinterpret_cast<const DeviceExports*>(device);
    if (exports.missing_alias && std::strcmp(name, exports.missing_alias) == 0) { return nullptr; }
    if (exports.missing && std::strcmp(name, exports.missing) == 0) { return nullptr; }
    if (std::strcmp(name, "vkCmdBeginRendering") == 0) {
        return reinterpret_cast<PFN_vkVoidFunction>(exports.begin);
    }
    if (std::strcmp(name, "vkCmdEndRendering") == 0) { return reinterpret_cast<PFN_vkVoidFunction>(exports.end); }
    if (std::strcmp(name, "vkCmdBeginRenderingKHR") == 0) {
        return reinterpret_cast<PFN_vkVoidFunction>(exports.begin_khr);
    }
    if (std::strcmp(name, "vkCmdEndRenderingKHR") == 0) {
        return reinterpret_cast<PFN_vkVoidFunction>(exports.end_khr);
    }
    return other_command;
}

void test_rendering_pairs() {
    VulkanLoader loader;
    loader.getDeviceProcAddr = get_device_proc;
    // Reuse the loader so a partial or absent pair cannot retain a command from the previous device.
    for (unsigned mask = 0; mask < 16; ++mask) {
        DeviceExports exports{mask & 1 ? core_begin : nullptr, mask & 2 ? core_end : nullptr,
                              mask & 4 ? khr_begin : nullptr, mask & 8 ? khr_end : nullptr};
        std::string error = "previous error";
        const bool core = exports.begin && exports.end;
        const bool khr = exports.begin_khr && exports.end_khr;
        const bool loaded = loader.loadDevice(reinterpret_cast<VkDevice>(&exports), error);
        expect("complete pair required", loaded == (core || khr));
        expect("pair diagnostic", loaded ? error.empty() : error.find("vkCmdBeginRendering") != std::string::npos);
        const auto begin = core ? core_begin : khr ? khr_begin : nullptr;
        const auto end = core ? core_end : khr ? khr_end : nullptr;
        expect("recorder rendering aliases", loader.commands.begin_rendering == begin &&
                                             loader.commands.end_rendering == end);
        if (loader.cmdBeginRendering != begin || loader.cmdEndRendering != end) {
            std::fprintf(stderr, "wrong dynamic rendering pair for export mask %#x\n", mask);
            ++failures;
        }
        expect("command pool", loader.createCommandPool != nullptr);
        expect("graphics pipeline", loader.createGraphicsPipelines != nullptr);
        expect("shader module", loader.createShaderModule != nullptr);
        expect("descriptor updates", loader.updateDescriptorSets != nullptr);
        expect("image upload", loader.cmdCopyBufferToImage != nullptr);
        expect("barrier dispatch",
               loader.cmdPipelineBarrier && loader.commands.pipeline_barrier == loader.cmdPipelineBarrier);
    }
}

void test_dynamic_state() {
    DeviceExports exports{core_begin, core_end, nullptr, nullptr, "vkCmdSetCullMode"};
    VulkanLoader loader;
    loader.getDeviceProcAddr = get_device_proc;
    std::string error;
    expect("EXT fallback", loader.loadDevice(reinterpret_cast<VkDevice>(&exports), error) &&
                               loader.has_vk13_dynamic_state && loader.cmdSetCullMode);
    exports.missing_alias = "vkCmdSetCullModeEXT";
    expect("static state fallback", loader.loadDevice(reinterpret_cast<VkDevice>(&exports), error) &&
                                        !loader.has_vk13_dynamic_state && !loader.cmdSetCullMode);
}

void test_missing_required_commands() {
    {
        DeviceExports exports;
        VulkanLoader loader;
        std::string error;
        expect("missing device resolver", !loader.loadDevice(reinterpret_cast<VkDevice>(&exports), error));
        expect("resolver error", error == "missing Vulkan function vkGetDeviceProcAddr");
    }
    for (const char* name : {"vkCreateCommandPool", "vkCreateShaderModule", "vkCreateImageView", "vkCmdDraw",
                             "vkCmdClearAttachments", "vkResetFences"}) {
        DeviceExports exports{core_begin, core_end, khr_begin, khr_end, name};
        VulkanLoader loader;
        loader.getDeviceProcAddr = get_device_proc;
        std::string error = "previous error";
        expect(name, !loader.loadDevice(reinterpret_cast<VkDevice>(&exports), error));
        expect(name, error == std::string("missing Vulkan function ") + name);
    }
}

} // namespace

int main() {
    test_rendering_pairs();
    test_dynamic_state();
    test_missing_required_commands();
    return failures == 0 ? 0 : 1;
}
