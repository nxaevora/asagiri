// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#pragma once

#include "vulkan_fixture.h"

#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <thread>

namespace render_test {

struct Fixture {
    TestContext ctx;
    asagiri* instance = nullptr;
    std::map<uint64_t, std::vector<uint8_t>> memory;
    std::map<uint64_t, asagiri_texture_desc> textures;
    std::map<uint64_t, asagiri_program_desc> programs;
    std::map<uint64_t, asagiri_pool_desc> pools;
    std::map<uint64_t, asagiri_event_desc> events;
    std::map<uint64_t, asagiri_sync_desc> syncs;
    std::map<uint32_t, asagiri_shader> shaders;
    std::map<std::pair<uint64_t, uint32_t>, asagiri_shader> program_shaders;
    std::vector<std::pair<uint64_t, uint64_t>> object_find_calls;
    asagiri_effect_point_fn effect = nullptr;
    asagiri_memory_find_run_fn find_run = nullptr;
    std::vector<asagiri_host_buffer_bind> host_buffers;
    std::vector<uint8_t> pixels;
    std::vector<std::pair<uint64_t, uint64_t>> written;
    std::thread::id submitter = std::this_thread::get_id();
    VkFence fence = VK_NULL_HANDLE;
    VkSemaphore signal = VK_NULL_HANDLE;
    bool split = false;
    uint32_t ready_count = 0;
    uint32_t host_type = UINT32_MAX;
    uint32_t max_anisotropy = 0;
    std::mutex mutex;
    std::condition_variable cv;
    uint64_t serial = 0, done = 0, frame = 0;

    ~Fixture() {
        if (instance) { asagiri_destroy(instance); }
        if (signal) { ctx.vk.destroySemaphore(ctx.device, signal, nullptr); }
        if (fence) { ctx.vk.destroyFence(ctx.device, fence, nullptr); }
        destroyTestContext(ctx);
    }

    static void* find(void* data, uint64_t address, uint64_t size) {
        auto& f = *static_cast<Fixture*>(data);
        if (f.split && (address % 4096 + size > 4096)) { return nullptr; }
        auto it = f.memory.upper_bound(address);
        if (it == f.memory.begin()) { return nullptr; }
        --it;
        const uint64_t offset = address - it->first;
        if (offset > it->second.size() || size > it->second.size() - offset) { return nullptr; }
        return it->second.data() + offset;
    }

    static bool object(void* data, uint64_t address, uint64_t generation, asagiri_object_desc* out) {
        auto& f = *static_cast<Fixture*>(data);
        if (generation != 1 || f.submitter != std::this_thread::get_id()) { return false; }
        f.object_find_calls.emplace_back(address, generation);
        auto lookup = [&](auto& table, asagiri_object_kind kind) {
            const auto it = table.find(address);
            if (it == table.end()) { return false; }
            out->kind = kind;
            out->data = &it->second;
            out->data_size = sizeof(it->second);
            return true;
        };
        return lookup(f.textures, ASAGIRI_OBJECT_TEXTURE) || lookup(f.programs, ASAGIRI_OBJECT_PROGRAM) ||
               lookup(f.pools, ASAGIRI_OBJECT_POOL) || lookup(f.events, ASAGIRI_OBJECT_EVENT) ||
               lookup(f.syncs, ASAGIRI_OBJECT_SYNC);
    }

    static void ready(void* data, uint64_t, const asagiri_vulkan_handle* buffers, uint32_t count) {
        auto& f = *static_cast<Fixture*>(data);
        f.ready_count = count;
        std::vector<VkCommandBuffer> cbs;
        for (uint32_t i = 0; i < count; ++i) { cbs.push_back(u64_to_handle<VkCommandBuffer>(buffers[i])); }
        VkSubmitInfo submit{};
        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.commandBufferCount = count;
        submit.pCommandBuffers = cbs.data();
        submit.signalSemaphoreCount = f.signal ? 1 : 0;
        submit.pSignalSemaphores = &f.signal;
        if (f.ctx.vk.queueSubmit(f.ctx.queue, 1, &submit, f.fence) != VK_SUCCESS) { std::abort(); }
    }

    bool init(asagiri_log_fn log = nullptr, asagiri_command_buffers_ready_fn handoff = ready,
              asagiri_memory_find_fn lookup = find) {
        std::string error;
        if (!createTestContext(ctx, error)) {
            std::fprintf(stderr, "Vulkan bootstrap failed: %s\n", error.c_str());
            return false;
        }
        VkPhysicalDeviceMemoryProperties memory_props{};
        PFN_vkGetPhysicalDeviceMemoryProperties properties = nullptr;
        if (!loadInstanceProc(ctx.vk.getInstanceProcAddr, ctx.instance, "vkGetPhysicalDeviceMemoryProperties",
                              properties, error)) { return false; }
        properties(ctx.physicalDevice, &memory_props);
        for (uint32_t i = 0; i < memory_props.memoryTypeCount; ++i) {
            if (memory_props.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
                host_type = i;
                break;
            }
        }
        asagiri_create_info info{};
        info.size = sizeof(info);
        info.version = ASAGIRI_INTERFACE_VERSION;
        info.device = handle_to_u64(ctx.device);
        info.queue = handle_to_u64(ctx.queue);
        info.queue_family_index = ctx.queueFamily;
        info.host_memory_type_index = host_type;
        info.host_memory_coherent = 0; // Exercise explicit flush and invalidate even on unified memory.
        info.max_anisotropy = max_anisotropy;
        info.settings = {sizeof(info.settings), ASAGIRI_INTERFACE_VERSION, 0};
        info.user_data = this;
        auto& cb = info.callbacks;
        cb.size = sizeof(cb);
        cb.version = ASAGIRI_INTERFACE_VERSION;
        cb.memory_find = lookup;
        cb.memory_find_run = [](void* data, uint64_t addr, uint64_t len, uint64_t* run) {
            if (auto fn = static_cast<Fixture*>(data)->find_run) { return fn(data, addr, len, run); }
            auto* p = find(data, addr, len);
            *run = p ? len : 0;
            return p;
        };
        cb.object_find = object;
        cb.command_buffers_ready = handoff;
        cb.log = log ? log : [](void*, asagiri_log_level, const char* msg) { std::fprintf(stderr, "%s\n", msg); };
        cb.effect_point = effect ? effect : +[](void*, const char*, asagiri_vulkan_handle, const asagiri_target*, uint32_t) {};
        cb.shader_get = [](void* data, uint64_t program, uint64_t, uint32_t stage, asagiri_shader* out) {
            auto& f = *static_cast<Fixture*>(data);
            if (std::this_thread::get_id() != f.submitter) { return ASAGIRI_RESULT_UNSUPPORTED; }
            if (auto it = f.program_shaders.find({program, stage}); it != f.program_shaders.end()) {
                *out = it->second;
                return ASAGIRI_RESULT_OK;
            }
            if (!f.shaders.contains(stage)) { return ASAGIRI_RESULT_UNSUPPORTED; }
            *out = f.shaders.at(stage);
            return ASAGIRI_RESULT_OK;
        };
        cb.range_gpu_written = [](void* data, uint64_t gva, uint64_t size) {
            auto& f = *static_cast<Fixture*>(data);
            if (std::this_thread::get_id() != f.submitter) { std::abort(); }
            f.written.emplace_back(gva, size);
        };
        cb.submission_done = [](void* data, uint64_t id) {
            auto& f = *static_cast<Fixture*>(data);
            std::lock_guard guard(f.mutex);
            f.done = id;
            f.cv.notify_all();
        };
        cb.frame_done = [](void* data, uint64_t id) {
            auto& f = *static_cast<Fixture*>(data);
            std::lock_guard guard(f.mutex);
            f.frame = id;
            f.cv.notify_all();
        };
        cb.submit_readback = [](void* data, asagiri_vulkan_handle command, asagiri_vulkan_handle fence) {
            auto& ctx = static_cast<Fixture*>(data)->ctx;
            auto buffer = u64_to_handle<VkCommandBuffer>(command);
            VkSubmitInfo info{};
            info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            info.commandBufferCount = 1;
            info.pCommandBuffers = &buffer;
            return ctx.vk.queueSubmit(ctx.queue, 1, &info, u64_to_handle<VkFence>(fence)) == VK_SUCCESS
                       ? ASAGIRI_RESULT_OK : ASAGIRI_RESULT_UNSUPPORTED;
        };
        return asagiri_create(&info, &instance) == ASAGIRI_RESULT_OK;
    }

    bool submit(const std::vector<uint32_t>& list, uint64_t present_object = 0,
                std::vector<asagiri_command_list> extra = {});
    bool consume(const char* name);
};

} // namespace render_test
