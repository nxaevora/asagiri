// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "asagiri/asagiri.h"
#include "object_cache.h"
#include "range_table.h"
#include "vulkan_loader.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

bool asagiri_test_has_reader(asagiri*);
asagiri_objects::Cache& asagiri_test_object_cache(asagiri* instance);
extern "C" const char* asagiri_validate_range(const asagiri_range* range);
extern "C" asagiri_result asagiri_test_range_mark_gpu_written(asagiri* instance, uint64_t address, uint64_t length,
                                                             uint64_t writer_sync_token,
                                                             asagiri_vulkan_handle writer_fence,
                                                             asagiri_vulkan_handle device_buffer = 0,
                                                             uint64_t device_offset = 0);
extern "C" size_t asagiri_test_range_count(asagiri* instance);
extern "C" bool asagiri_test_range_get(asagiri* instance, size_t index, uint64_t* start, uint64_t* end,
                                       uint32_t* state, uint64_t* writer_sync_token,
                                       asagiri_vulkan_handle* writer_fence, asagiri_vulkan_handle* device_buffer,
                                       uint64_t* device_offset);

VkViewport asagiri_test_viewport(asagiri* instance);

namespace {

constexpr uint64_t kBaseAddress = 0x100000;
constexpr uint64_t kRangeSize = 2048;
constexpr uint64_t kSubOffset = 256;
constexpr uint64_t kSubLength = 256;
constexpr uint64_t kHalfRange = kRangeSize / 2;
constexpr asagiri_vulkan_handle kFenceA = 0x101;
constexpr asagiri_vulkan_handle kFenceB = 0x102;
constexpr asagiri_vulkan_handle kFenceOther = 0x55;
constexpr uint32_t kHostMemoryTypeIndex = 7;
constexpr uint64_t kDesignReadbackChunkBytes = 16ull * 1024ull * 1024ull;
constexpr asagiri_vulkan_handle kDeviceBufferA = 0x9001;
constexpr uint64_t kDeviceOffset = 4096;
constexpr auto kCallbackTimeout = std::chrono::seconds(5);
constexpr auto kRetirementPollInterval = std::chrono::milliseconds(1);
constexpr auto kEarlyCompletionWindow = std::chrono::milliseconds(100);

int failures = 0;

void expect_result(const char* what, asagiri_result got, asagiri_result want) {
    if (got != want) {
        std::fprintf(stderr, "%s: result %d is not %d\n", what, static_cast<int>(got), static_cast<int>(want));
        failures++;
    }
}

void expect_true(const char* what, bool value) {
    if (!value) {
        std::fprintf(stderr, "%s: condition is false\n", what);
        failures++;
    }
}

template <typename Handle> asagiri_vulkan_handle handle_to_u64(Handle value) {
    return static_cast<asagiri_vulkan_handle>(reinterpret_cast<uintptr_t>(value));
}

template <typename Handle> Handle u64_to_handle(asagiri_vulkan_handle value) {
    return reinterpret_cast<Handle>(static_cast<uintptr_t>(value));
}

struct RecordedCopy {
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    asagiri_vulkan_handle source = 0;
    asagiri_vulkan_handle destination = 0;
    VkDeviceSize source_offset = 0;
    VkDeviceSize destination_offset = 0;
    VkDeviceSize size = 0;
};

struct RecordedBarrier {
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    VkPipelineStageFlags src_stage_mask = 0;
    VkPipelineStageFlags dst_stage_mask = 0;
    VkAccessFlags src_access_mask = 0;
    VkAccessFlags dst_access_mask = 0;
};

struct RecordedMemoryRange {
    asagiri_vulkan_handle memory = 0;
    VkDeviceSize offset = 0;
    VkDeviceSize size = 0;
};

struct RecordedSubmit {
    asagiri_vulkan_handle command_buffer = 0;
    asagiri_vulkan_handle fence = 0;
    std::thread::id thread;
};

struct RecordedBufferCreate {
    asagiri_vulkan_handle buffer = 0;
    VkDeviceSize size = 0;
    VkBufferUsageFlags usage = 0;
};

struct RecordedMemoryAllocate {
    asagiri_vulkan_handle memory = 0;
    VkDeviceSize size = 0;
    uint32_t memory_type_index = 0;
};

struct LoaderRecorder {
    std::mutex mutex;
    std::condition_variable wait_cv;
    bool pause_first_wait = false;
    VkResult first_wait_result = VK_SUCCESS;
    std::vector<asagiri_vulkan_handle> waited_fences;
    std::vector<asagiri_vulkan_handle> freed_command_buffers;
    VkResult wait_result = VK_SUCCESS;
    VkResult create_pool_result = VK_SUCCESS;
    VkResult allocate_buffers_result = VK_SUCCESS;
    VkResult create_fence_result = VK_SUCCESS;
    VkResult create_buffer_result = VK_SUCCESS;
    VkResult allocate_memory_result = VK_SUCCESS;
    VkResult bind_buffer_memory_result = VK_SUCCESS;
    VkResult map_memory_result = VK_SUCCESS;
    VkResult reset_command_pool_result = VK_SUCCESS;
    VkResult begin_result = VK_SUCCESS;
    VkResult end_result = VK_SUCCESS;
    VkResult reset_fences_result = VK_SUCCESS;
    VkResult invalidate_result = VK_SUCCESS;
    uint32_t memory_type_bits = UINT32_MAX;
    uint64_t next_pool = 1;
    uint64_t next_command_buffer = 1;
    uint64_t next_fence = 1;
    uint64_t next_buffer = 1;
    uint64_t next_memory = 1;
    std::vector<VkViewport> viewports;
    uint32_t copy_commands = 0;
    std::vector<RecordedCopy> copies;
    std::vector<RecordedBarrier> barriers;
    std::vector<RecordedMemoryRange> invalidates;
    std::vector<asagiri_vulkan_handle> command_pool_resets;
    std::vector<asagiri_vulkan_handle> fence_resets;
    std::vector<asagiri_vulkan_handle> created_fences;
    std::vector<asagiri_vulkan_handle> destroyed_fences;
    std::vector<asagiri_vulkan_handle> destroyed_buffers;
    std::vector<asagiri_vulkan_handle> freed_memories;
    std::vector<asagiri_vulkan_handle> unmapped_memories;
    std::vector<VkCommandBufferUsageFlags> begin_flags;
    std::vector<RecordedBufferCreate> created_buffers;
    std::vector<RecordedMemoryAllocate> allocated_memories;
    std::map<uint64_t, std::vector<uint8_t>> device_buffers;
    std::map<uint64_t, std::vector<uint8_t>> host_memories;
    std::map<uint64_t, uint64_t> buffer_memory;
    std::map<uint64_t, VkDeviceSize> buffer_sizes;
};

LoaderRecorder g_loader_state;

VkResult VKAPI_CALL fake_create_command_pool(VkDevice, const VkCommandPoolCreateInfo*, const VkAllocationCallbacks*,
                                             VkCommandPool* out_pool) {
    std::lock_guard<std::mutex> lock(g_loader_state.mutex);
    if (g_loader_state.create_pool_result != VK_SUCCESS) { return g_loader_state.create_pool_result; }
    if (out_pool != nullptr) { *out_pool = u64_to_handle<VkCommandPool>(g_loader_state.next_pool++); }
    return VK_SUCCESS;
}

void VKAPI_CALL fake_destroy_command_pool(VkDevice, VkCommandPool, const VkAllocationCallbacks*) {}

VkResult VKAPI_CALL fake_allocate_command_buffers(VkDevice, const VkCommandBufferAllocateInfo* info,
                                                  VkCommandBuffer* buffers) {
    std::lock_guard<std::mutex> lock(g_loader_state.mutex);
    if (g_loader_state.allocate_buffers_result != VK_SUCCESS) { return g_loader_state.allocate_buffers_result; }
    if (info != nullptr && buffers != nullptr) {
        for (uint32_t i = 0; i < info->commandBufferCount; ++i) {
            buffers[i] = u64_to_handle<VkCommandBuffer>(g_loader_state.next_command_buffer++);
        }
    }
    return VK_SUCCESS;
}

void VKAPI_CALL fake_free_command_buffers(VkDevice, VkCommandPool, uint32_t count, const VkCommandBuffer* buffers) {
    std::lock_guard<std::mutex> lock(g_loader_state.mutex);
    for (uint32_t i = 0; i < count; ++i) {
        g_loader_state.freed_command_buffers.push_back(handle_to_u64(buffers[i]));
    }
}

VkResult VKAPI_CALL fake_begin_command_buffer(VkCommandBuffer, const VkCommandBufferBeginInfo* info) {
    std::lock_guard<std::mutex> lock(g_loader_state.mutex);
    if (g_loader_state.begin_result != VK_SUCCESS) { return g_loader_state.begin_result; }
    g_loader_state.begin_flags.push_back(info != nullptr ? info->flags : 0);
    return VK_SUCCESS;
}

VkResult VKAPI_CALL fake_end_command_buffer(VkCommandBuffer) {
    std::lock_guard<std::mutex> lock(g_loader_state.mutex);
    return g_loader_state.end_result;
}

void VKAPI_CALL fake_set_viewport(VkCommandBuffer, uint32_t, uint32_t count, const VkViewport* values) {
    std::lock_guard<std::mutex> lock(g_loader_state.mutex);
    for (uint32_t i = 0; i < count; ++i) { g_loader_state.viewports.push_back(values[i]); }
}

VkResult VKAPI_CALL fake_wait_for_fences(VkDevice, uint32_t fence_count, const VkFence* fences, VkBool32, uint64_t) {
    std::unique_lock<std::mutex> lock(g_loader_state.mutex);
    if (fences != nullptr) {
        for (uint32_t i = 0; i < fence_count; ++i) {
            g_loader_state.waited_fences.push_back(handle_to_u64(fences[i]));
        }
    }
    g_loader_state.wait_cv.notify_all();
    if (g_loader_state.pause_first_wait && g_loader_state.waited_fences.size() == 1) {
        g_loader_state.wait_cv.wait(lock, [] { return !g_loader_state.pause_first_wait; });
        return g_loader_state.first_wait_result;
    }
    return g_loader_state.wait_result;
}

VkResult VKAPI_CALL fake_create_fence(VkDevice, const VkFenceCreateInfo*, const VkAllocationCallbacks*,
                                      VkFence* out_fence) {
    std::lock_guard<std::mutex> lock(g_loader_state.mutex);
    if (g_loader_state.create_fence_result != VK_SUCCESS) { return g_loader_state.create_fence_result; }
    if (out_fence != nullptr) {
        const uint64_t handle = g_loader_state.next_fence++;
        *out_fence = u64_to_handle<VkFence>(handle);
        g_loader_state.created_fences.push_back(handle);
    }
    return VK_SUCCESS;
}

void VKAPI_CALL fake_destroy_fence(VkDevice, VkFence fence, const VkAllocationCallbacks*) {
    std::lock_guard<std::mutex> lock(g_loader_state.mutex);
    g_loader_state.destroyed_fences.push_back(handle_to_u64(fence));
}

VkResult VKAPI_CALL fake_reset_fences(VkDevice, uint32_t fence_count, const VkFence* fences) {
    std::lock_guard<std::mutex> lock(g_loader_state.mutex);
    if (g_loader_state.reset_fences_result != VK_SUCCESS) { return g_loader_state.reset_fences_result; }
    if (fences != nullptr) {
        for (uint32_t i = 0; i < fence_count; ++i) { g_loader_state.fence_resets.push_back(handle_to_u64(fences[i])); }
    }
    return VK_SUCCESS;
}

VkResult VKAPI_CALL fake_reset_command_pool(VkDevice, VkCommandPool pool, VkCommandPoolResetFlags) {
    std::lock_guard<std::mutex> lock(g_loader_state.mutex);
    if (g_loader_state.reset_command_pool_result != VK_SUCCESS) {
        return g_loader_state.reset_command_pool_result;
    }
    g_loader_state.command_pool_resets.push_back(handle_to_u64(pool));
    return VK_SUCCESS;
}

VkResult VKAPI_CALL fake_create_buffer(VkDevice, const VkBufferCreateInfo* info, const VkAllocationCallbacks*,
                                       VkBuffer* out_buffer) {
    std::lock_guard<std::mutex> lock(g_loader_state.mutex);
    if (g_loader_state.create_buffer_result != VK_SUCCESS) { return g_loader_state.create_buffer_result; }
    if (info == nullptr || out_buffer == nullptr) { return VK_ERROR_INITIALIZATION_FAILED; }
    const uint64_t handle = g_loader_state.next_buffer++;
    *out_buffer = u64_to_handle<VkBuffer>(handle);
    g_loader_state.buffer_sizes[handle] = info->size;
    RecordedBufferCreate record;
    record.buffer = handle;
    record.size = info->size;
    record.usage = info->usage;
    g_loader_state.created_buffers.push_back(record);
    return VK_SUCCESS;
}

void VKAPI_CALL fake_destroy_buffer(VkDevice, VkBuffer buffer, const VkAllocationCallbacks*) {
    std::lock_guard<std::mutex> lock(g_loader_state.mutex);
    const uint64_t handle = handle_to_u64(buffer);
    g_loader_state.destroyed_buffers.push_back(handle);
    g_loader_state.buffer_sizes.erase(handle);
    g_loader_state.buffer_memory.erase(handle);
}

void VKAPI_CALL fake_get_buffer_memory_requirements(VkDevice, VkBuffer buffer,
                                                    VkMemoryRequirements* out_requirements) {
    std::lock_guard<std::mutex> lock(g_loader_state.mutex);
    if (out_requirements == nullptr) { return; }
    VkDeviceSize size = 0;
    const auto it = g_loader_state.buffer_sizes.find(handle_to_u64(buffer));
    if (it != g_loader_state.buffer_sizes.end()) { size = it->second; }
    out_requirements->size = size;
    out_requirements->alignment = 1;
    out_requirements->memoryTypeBits = g_loader_state.memory_type_bits;
}

VkResult VKAPI_CALL fake_allocate_memory(VkDevice, const VkMemoryAllocateInfo* info, const VkAllocationCallbacks*,
                                         VkDeviceMemory* out_memory) {
    std::lock_guard<std::mutex> lock(g_loader_state.mutex);
    if (g_loader_state.allocate_memory_result != VK_SUCCESS) { return g_loader_state.allocate_memory_result; }
    if (info == nullptr || out_memory == nullptr) { return VK_ERROR_INITIALIZATION_FAILED; }
    const uint64_t handle = g_loader_state.next_memory++;
    *out_memory = u64_to_handle<VkDeviceMemory>(handle);
    g_loader_state.host_memories[handle] = std::vector<uint8_t>(static_cast<size_t>(info->allocationSize), 0);
    RecordedMemoryAllocate record;
    record.memory = handle;
    record.size = info->allocationSize;
    record.memory_type_index = info->memoryTypeIndex;
    g_loader_state.allocated_memories.push_back(record);
    return VK_SUCCESS;
}

void VKAPI_CALL fake_free_memory(VkDevice, VkDeviceMemory memory, const VkAllocationCallbacks*) {
    std::lock_guard<std::mutex> lock(g_loader_state.mutex);
    const uint64_t handle = handle_to_u64(memory);
    g_loader_state.freed_memories.push_back(handle);
    g_loader_state.host_memories.erase(handle);
}

VkResult VKAPI_CALL fake_bind_buffer_memory(VkDevice, VkBuffer buffer, VkDeviceMemory memory, VkDeviceSize) {
    std::lock_guard<std::mutex> lock(g_loader_state.mutex);
    if (g_loader_state.bind_buffer_memory_result != VK_SUCCESS) {
        return g_loader_state.bind_buffer_memory_result;
    }
    g_loader_state.buffer_memory[handle_to_u64(buffer)] = handle_to_u64(memory);
    return VK_SUCCESS;
}

VkResult VKAPI_CALL fake_map_memory(VkDevice, VkDeviceMemory memory, VkDeviceSize offset, VkDeviceSize, VkMemoryMapFlags,
                                    void** out_data) {
    std::lock_guard<std::mutex> lock(g_loader_state.mutex);
    if (g_loader_state.map_memory_result != VK_SUCCESS) { return g_loader_state.map_memory_result; }
    if (out_data == nullptr) { return VK_ERROR_INITIALIZATION_FAILED; }
    const auto it = g_loader_state.host_memories.find(handle_to_u64(memory));
    if (it == g_loader_state.host_memories.end() || offset > it->second.size()) {
        return VK_ERROR_MEMORY_MAP_FAILED;
    }
    *out_data = it->second.data() + offset;
    return VK_SUCCESS;
}

void VKAPI_CALL fake_unmap_memory(VkDevice, VkDeviceMemory memory) {
    std::lock_guard<std::mutex> lock(g_loader_state.mutex);
    g_loader_state.unmapped_memories.push_back(handle_to_u64(memory));
}

VkResult VKAPI_CALL fake_invalidate_mapped_memory_ranges(VkDevice, uint32_t range_count,
                                                         const VkMappedMemoryRange* ranges) {
    std::lock_guard<std::mutex> lock(g_loader_state.mutex);
    if (g_loader_state.invalidate_result != VK_SUCCESS) { return g_loader_state.invalidate_result; }
    if (ranges != nullptr) {
        for (uint32_t i = 0; i < range_count; ++i) {
            RecordedMemoryRange record;
            record.memory = handle_to_u64(ranges[i].memory);
            record.offset = ranges[i].offset;
            record.size = ranges[i].size;
            g_loader_state.invalidates.push_back(record);
        }
    }
    return VK_SUCCESS;
}

void VKAPI_CALL fake_cmd_pipeline_barrier(VkCommandBuffer command_buffer, VkPipelineStageFlags src_stage_mask,
                                          VkPipelineStageFlags dst_stage_mask, VkDependencyFlags, uint32_t memory_count,
                                          const VkMemoryBarrier* memory_barriers, uint32_t,
                                          const VkBufferMemoryBarrier*, uint32_t, const VkImageMemoryBarrier*) {
    std::lock_guard<std::mutex> lock(g_loader_state.mutex);
    RecordedBarrier record;
    record.command_buffer = command_buffer;
    record.src_stage_mask = src_stage_mask;
    record.dst_stage_mask = dst_stage_mask;
    if (memory_count != 0 && memory_barriers != nullptr) {
        record.src_access_mask = memory_barriers[0].srcAccessMask;
        record.dst_access_mask = memory_barriers[0].dstAccessMask;
    }
    g_loader_state.barriers.push_back(record);
}

void VKAPI_CALL fake_cmd_copy_buffer(VkCommandBuffer command_buffer, VkBuffer source, VkBuffer destination,
                                     uint32_t region_count, const VkBufferCopy* regions) {
    std::lock_guard<std::mutex> lock(g_loader_state.mutex);
    ++g_loader_state.copy_commands;
    if (regions == nullptr) { return; }
    for (uint32_t i = 0; i < region_count; ++i) {
        const VkBufferCopy& region = regions[i];
        RecordedCopy record;
        record.command_buffer = command_buffer;
        record.source = handle_to_u64(source);
        record.destination = handle_to_u64(destination);
        record.source_offset = region.srcOffset;
        record.destination_offset = region.dstOffset;
        record.size = region.size;
        g_loader_state.copies.push_back(record);
        const auto binding = g_loader_state.buffer_memory.find(record.destination);
        const auto source_bytes = g_loader_state.device_buffers.find(record.source);
        if (binding == g_loader_state.buffer_memory.end() || source_bytes == g_loader_state.device_buffers.end()) {
            continue;
        }
        const auto destination_bytes = g_loader_state.host_memories.find(binding->second);
        if (destination_bytes == g_loader_state.host_memories.end()) { continue; }
        const std::vector<uint8_t>& from = source_bytes->second;
        std::vector<uint8_t>& to = destination_bytes->second;
        if (record.source_offset <= from.size() && record.size <= from.size() - record.source_offset &&
            record.destination_offset <= to.size() && record.size <= to.size() - record.destination_offset) {
            std::memcpy(to.data() + record.destination_offset, from.data() + record.source_offset,
                        static_cast<size_t>(record.size));
        }
    }
}

void reset_loader(VkResult wait_result = VK_SUCCESS) {
    std::lock_guard<std::mutex> lock(g_loader_state.mutex);
    g_loader_state.pause_first_wait = false;
    g_loader_state.first_wait_result = VK_SUCCESS;
    g_loader_state.freed_command_buffers.clear();
    g_loader_state.waited_fences.clear();
    g_loader_state.wait_result = wait_result;
    g_loader_state.create_pool_result = VK_SUCCESS;
    g_loader_state.allocate_buffers_result = VK_SUCCESS;
    g_loader_state.create_fence_result = VK_SUCCESS;
    g_loader_state.create_buffer_result = VK_SUCCESS;
    g_loader_state.allocate_memory_result = VK_SUCCESS;
    g_loader_state.bind_buffer_memory_result = VK_SUCCESS;
    g_loader_state.map_memory_result = VK_SUCCESS;
    g_loader_state.reset_command_pool_result = VK_SUCCESS;
    g_loader_state.begin_result = VK_SUCCESS;
    g_loader_state.end_result = VK_SUCCESS;
    g_loader_state.reset_fences_result = VK_SUCCESS;
    g_loader_state.invalidate_result = VK_SUCCESS;
    g_loader_state.memory_type_bits = UINT32_MAX;
    g_loader_state.viewports.clear();
    g_loader_state.copy_commands = 0;
    g_loader_state.copies.clear();
    g_loader_state.barriers.clear();
    g_loader_state.invalidates.clear();
    g_loader_state.command_pool_resets.clear();
    g_loader_state.fence_resets.clear();
    g_loader_state.created_fences.clear();
    g_loader_state.destroyed_fences.clear();
    g_loader_state.destroyed_buffers.clear();
    g_loader_state.freed_memories.clear();
    g_loader_state.unmapped_memories.clear();
    g_loader_state.begin_flags.clear();
    g_loader_state.created_buffers.clear();
    g_loader_state.allocated_memories.clear();
    g_loader_state.device_buffers.clear();
    g_loader_state.host_memories.clear();
    g_loader_state.buffer_memory.clear();
    g_loader_state.buffer_sizes.clear();
}

std::vector<asagiri_vulkan_handle> waited_fences() {
    std::lock_guard<std::mutex> lock(g_loader_state.mutex);
    return g_loader_state.waited_fences;
}

std::vector<RecordedCopy> recorded_copies() {
    std::lock_guard<std::mutex> lock(g_loader_state.mutex);
    return g_loader_state.copies;
}

std::vector<RecordedBarrier> recorded_barriers() {
    std::lock_guard<std::mutex> lock(g_loader_state.mutex);
    return g_loader_state.barriers;
}

std::vector<RecordedMemoryRange> recorded_invalidates() {
    std::lock_guard<std::mutex> lock(g_loader_state.mutex);
    return g_loader_state.invalidates;
}

std::vector<asagiri_vulkan_handle> command_pool_resets() {
    std::lock_guard<std::mutex> lock(g_loader_state.mutex);
    return g_loader_state.command_pool_resets;
}

std::vector<asagiri_vulkan_handle> reset_fences() {
    std::lock_guard<std::mutex> lock(g_loader_state.mutex);
    return g_loader_state.fence_resets;
}

std::vector<asagiri_vulkan_handle> created_fences() {
    std::lock_guard<std::mutex> lock(g_loader_state.mutex);
    return g_loader_state.created_fences;
}

std::vector<asagiri_vulkan_handle> destroyed_fences() {
    std::lock_guard<std::mutex> lock(g_loader_state.mutex);
    return g_loader_state.destroyed_fences;
}

std::vector<asagiri_vulkan_handle> destroyed_buffers() {
    std::lock_guard<std::mutex> lock(g_loader_state.mutex);
    return g_loader_state.destroyed_buffers;
}

std::vector<asagiri_vulkan_handle> freed_memories() {
    std::lock_guard<std::mutex> lock(g_loader_state.mutex);
    return g_loader_state.freed_memories;
}

std::vector<asagiri_vulkan_handle> unmapped_memories() {
    std::lock_guard<std::mutex> lock(g_loader_state.mutex);
    return g_loader_state.unmapped_memories;
}

std::vector<RecordedBufferCreate> created_buffers() {
    std::lock_guard<std::mutex> lock(g_loader_state.mutex);
    return g_loader_state.created_buffers;
}

std::vector<RecordedMemoryAllocate> allocated_memories() {
    std::lock_guard<std::mutex> lock(g_loader_state.mutex);
    return g_loader_state.allocated_memories;
}

void set_device_buffer(asagiri_vulkan_handle handle, std::vector<uint8_t> bytes) {
    std::lock_guard<std::mutex> lock(g_loader_state.mutex);
    g_loader_state.device_buffers[handle] = std::move(bytes);
}

void set_allocate_memory_result(VkResult result) {
    std::lock_guard<std::mutex> lock(g_loader_state.mutex);
    g_loader_state.allocate_memory_result = result;
}

void set_create_buffer_result(VkResult result) {
    std::lock_guard<std::mutex> lock(g_loader_state.mutex);
    g_loader_state.create_buffer_result = result;
}

void set_map_memory_result(VkResult result) {
    std::lock_guard<std::mutex> lock(g_loader_state.mutex);
    g_loader_state.map_memory_result = result;
}

void set_begin_result(VkResult result) {
    std::lock_guard<std::mutex> lock(g_loader_state.mutex);
    g_loader_state.begin_result = result;
}

struct MemoryFindCall {
    uint64_t address = 0;
    uint64_t length = 0;
    std::thread::id thread;
};

struct TestState {
    std::mutex mutex;
    std::condition_variable done_cv;
    uint64_t done_token = 0;
    bool wait_for_completion_in_find = false;
    bool completed_in_find = false;
    std::vector<uint32_t> ready_counts;
    asagiri_texture_desc texture{};
    uint32_t object_finds = 0;
    std::thread::id find_thread;
    int log_count = 0;
    int warning_count = 0;
    int error_count = 0;
    std::string last_error;
    std::string last_message;
    std::vector<MemoryFindCall> finds;
    bool find_null = false;
    bool split_runs = false;
    bool mapped_by_address = false;
    size_t fail_submit = 0;
    std::vector<uint8_t> host_buffer = std::vector<uint8_t>(kRangeSize);
    asagiri_result submit_result = ASAGIRI_RESULT_OK;
    std::vector<RecordedSubmit> submits;
};

void* on_memory_find(void* user_data, uint64_t address, uint64_t length) {
    TestState* state = static_cast<TestState*>(user_data);
    std::unique_lock<std::mutex> lock(state->mutex);
    if (state->wait_for_completion_in_find) {
        state->completed_in_find = state->done_cv.wait_for(lock, kCallbackTimeout, [state] {
            return state->done_token != 0;
        });
    }
    MemoryFindCall call;
    call.address = address;
    call.length = length;
    call.thread = std::this_thread::get_id();
    state->finds.push_back(call);
    if (state->find_null) { return nullptr; }
    if (state->mapped_by_address) {
        const auto offset = address - kBaseAddress;
        if (offset > state->host_buffer.size() || length > state->host_buffer.size() - offset) { return nullptr; }
        return state->host_buffer.data() + offset;
    }
    return state->host_buffer.data();
}

bool on_object_find(void* user, uint64_t address, uint64_t generation, asagiri_object_desc* desc) {
    auto* state = static_cast<TestState*>(user);
    ++state->object_finds;
    state->find_thread = std::this_thread::get_id();
    if (address != 0x1234 || generation != 7) { return false; }
    *desc = {sizeof(*desc), ASAGIRI_INTERFACE_VERSION, ASAGIRI_OBJECT_TEXTURE, &state->texture, sizeof(state->texture)};
    return true;
}

asagiri_result dummy_shader_get(void*, uint64_t, uint64_t, uint32_t, asagiri_shader*) {
    return ASAGIRI_RESULT_UNSUPPORTED;
}

void on_submission_done(void* user_data, uint64_t token) {
    auto* state = static_cast<TestState*>(user_data);
    std::lock_guard<std::mutex> lock(state->mutex);
    state->done_token = token;
    state->done_cv.notify_all();
}

void dummy_frame_done(void*, uint64_t) {}

void dummy_effect_point(void*, const char*, asagiri_vulkan_handle, const asagiri_target*, uint32_t) {}

void on_command_buffers_ready(void* user_data, uint64_t, const asagiri_vulkan_handle*, uint32_t count) {
    auto* state = static_cast<TestState*>(user_data);
    std::lock_guard<std::mutex> lock(state->mutex);
    state->ready_counts.push_back(count);
}

asagiri_result on_submit_readback(void* user_data, asagiri_vulkan_handle command_buffer,
                                  asagiri_vulkan_handle fence) {
    TestState* state = static_cast<TestState*>(user_data);
    std::lock_guard<std::mutex> lock(state->mutex);
    RecordedSubmit submit;
    submit.command_buffer = command_buffer;
    submit.fence = fence;
    submit.thread = std::this_thread::get_id();
    state->submits.push_back(submit);
    if (state->submits.size() == state->fail_submit) { return ASAGIRI_RESULT_UNSUPPORTED; }
    return state->submit_result;
}

void dummy_range_gpu_written(void*, uint64_t, uint64_t) {}

void on_log(void* user_data, asagiri_log_level level, const char* message) {
    TestState* state = static_cast<TestState*>(user_data);
    std::lock_guard<std::mutex> lock(state->mutex);
    state->log_count++;
    if (level == ASAGIRI_LOG_WARNING) { state->warning_count++; }
    if (level == ASAGIRI_LOG_ERROR) {
        state->error_count++;
        state->last_error = message ? message : "";
    }
    if (message != nullptr) { state->last_message = message; }
}

asagiri_create_info make_create_info(TestState* state) {
    asagiri_create_info info{};
    info.size = sizeof(info);
    info.version = ASAGIRI_INTERFACE_VERSION;
    info.device = 1;
    info.queue = 1;
    info.queue_family_index = 0;
    info.host_memory_type_index = 0;
    info.host_memory_coherent = 1;
    info.settings.size = sizeof(info.settings);
    info.settings.version = ASAGIRI_INTERFACE_VERSION;
    info.settings.flags = 0;
    info.callbacks.size = sizeof(info.callbacks);
    info.callbacks.version = ASAGIRI_INTERFACE_VERSION;
    info.callbacks.memory_find = on_memory_find;
    info.callbacks.memory_find_run = [](void* data, uint64_t addr, uint64_t len, uint64_t* run) {
        auto& state = *static_cast<TestState*>(data);
        if (state.split_runs) {
            const auto offset = addr - kBaseAddress;
            if (offset == 4096) { *run = 0; return static_cast<void*>(nullptr); }
            *run = std::min<uint64_t>(4096, len);
            return static_cast<void*>(state.host_buffer.data() + (offset ? 0 : 4096));
        }
        auto* p = on_memory_find(data, addr, len);
        *run = p ? len : 0;
        return p;
    };
    info.callbacks.object_find = on_object_find;
    info.callbacks.shader_get = dummy_shader_get;
    info.callbacks.submission_done = on_submission_done;
    info.callbacks.frame_done = dummy_frame_done;
    info.callbacks.effect_point = dummy_effect_point;
    info.callbacks.log = on_log;
    info.callbacks.command_buffers_ready = on_command_buffers_ready;
    info.callbacks.submit_readback = on_submit_readback;
    info.callbacks.range_gpu_written = dummy_range_gpu_written;
    info.user_data = state;
    return info;
}

asagiri_range make_range(uint64_t address, uint64_t length) {
    asagiri_range range{};
    range.size = sizeof(range);
    range.version = ASAGIRI_INTERFACE_VERSION;
    range.address = address;
    range.length = length;
    return range;
}

asagiri* create_instance(TestState& state, uint32_t host_memory_coherent = 1u) {
    reset_loader();
    asagiri_create_info info = make_create_info(&state);
    info.host_memory_type_index = kHostMemoryTypeIndex;
    info.host_memory_coherent = host_memory_coherent;
    asagiri* instance = nullptr;
    expect_result("create(valid)", asagiri_create(&info, &instance), ASAGIRI_RESULT_OK);
    expect_true("create(valid) sets instance", instance != nullptr);
    return instance;
}

void expect_fields(const char* what, uint64_t got_start, uint64_t got_end, uint32_t got_state, uint64_t got_token,
                   uint64_t got_fence, asagiri_vulkan_handle got_device_buffer, uint64_t got_device_offset,
                   uint64_t start, uint64_t end, RangeState state, uint64_t token, uint64_t fence,
                   asagiri_vulkan_handle device_buffer = 0, uint64_t device_offset = 0) {
    if (got_start != start || got_end != end || got_state != static_cast<uint32_t>(state) ||
        got_token != token || got_fence != fence || got_device_buffer != device_buffer ||
        got_device_offset != device_offset) {
        std::fprintf(stderr,
                     "%s: entry [%llu, %llu) state %u token %llu fence %llu device buffer %llu offset %llu differs "
                     "from [%llu, %llu) state %u token %llu fence %llu device buffer %llu offset %llu\n",
                     what, static_cast<unsigned long long>(got_start), static_cast<unsigned long long>(got_end),
                     static_cast<unsigned>(got_state), static_cast<unsigned long long>(got_token),
                     static_cast<unsigned long long>(got_fence),
                     static_cast<unsigned long long>(got_device_buffer),
                     static_cast<unsigned long long>(got_device_offset), static_cast<unsigned long long>(start),
                     static_cast<unsigned long long>(end), static_cast<unsigned>(state),
                     static_cast<unsigned long long>(token), static_cast<unsigned long long>(fence),
                     static_cast<unsigned long long>(device_buffer),
                     static_cast<unsigned long long>(device_offset));
        failures++;
    }
}

void expect_table_entry(const char* what, const RangeEntry& got, uint64_t start, uint64_t end, RangeState state,
                        uint64_t token, asagiri_vulkan_handle fence, asagiri_vulkan_handle device_buffer = 0,
                        uint64_t device_offset = 0) {
    expect_fields(what, got.start, got.end, static_cast<uint32_t>(got.state), got.writer_sync_token, got.writer_fence,
                  got.device_buffer, got.device_offset, start, end, state, token, fence, device_buffer,
                  device_offset);
}

struct EntryView {
    uint64_t start = 0;
    uint64_t end = 0;
    uint32_t state = 0;
    uint64_t writer_sync_token = 0;
    asagiri_vulkan_handle writer_fence = 0;
    asagiri_vulkan_handle device_buffer = 0;
    uint64_t device_offset = 0;
};

std::vector<EntryView> read_entries(asagiri* instance) {
    std::vector<EntryView> entries;
    const size_t count = asagiri_test_range_count(instance);
    entries.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        EntryView entry;
        if (!asagiri_test_range_get(instance, i, &entry.start, &entry.end, &entry.state, &entry.writer_sync_token,
                                    &entry.writer_fence, &entry.device_buffer, &entry.device_offset)) {
            expect_true("range entry get", false);
        }
        entries.push_back(entry);
    }
    return entries;
}

void expect_view_entry(const char* what, const EntryView& got, uint64_t start, uint64_t end, RangeState state,
                       uint64_t token, asagiri_vulkan_handle fence, asagiri_vulkan_handle device_buffer = 0,
                       uint64_t device_offset = 0) {
    expect_fields(what, got.start, got.end, got.state, got.writer_sync_token, got.writer_fence, got.device_buffer,
                  got.device_offset, start, end, state, token, fence, device_buffer, device_offset);
}

void test_interface_contract() {
    expect_true("interface version is 5", ASAGIRI_INTERFACE_VERSION == 5u);
    expect_true("range all address is 0", ASAGIRI_RANGE_ALL_ADDRESS == 0ull);
    expect_true("range all length is UINT64_MAX", ASAGIRI_RANGE_ALL_LENGTH == UINT64_MAX);

    asagiri_range range = make_range(kBaseAddress, kSubLength);
    expect_true("valid range accepted", asagiri_validate_range(&range) == nullptr);
    expect_true("NULL range rejected", asagiri_validate_range(nullptr) != nullptr);

    range = make_range(kBaseAddress, kSubLength);
    range.size = static_cast<uint32_t>(sizeof(range) - 1);
    expect_true("range size mismatch rejected", asagiri_validate_range(&range) != nullptr);

    range = make_range(kBaseAddress, kSubLength);
    range.version = ASAGIRI_INTERFACE_VERSION + 1u;
    expect_true("range version mismatch rejected", asagiri_validate_range(&range) != nullptr);

    range = make_range(kBaseAddress, 0);
    expect_true("zero length rejected", asagiri_validate_range(&range) != nullptr);

    range = make_range(UINT64_MAX, 2);
    expect_true("address + length overflow rejected", asagiri_validate_range(&range) != nullptr);

    range = make_range(UINT64_MAX, 1);
    expect_true("address at UINT64_MAX rejected", asagiri_validate_range(&range) != nullptr);

    range = make_range(UINT64_MAX - 1, 2);
    expect_true("address + length above UINT64_MAX rejected", asagiri_validate_range(&range) != nullptr);

    range = make_range(1, UINT64_MAX);
    expect_true("(1, UINT64_MAX) rejected", asagiri_validate_range(&range) != nullptr);

    range = make_range(ASAGIRI_RANGE_ALL_ADDRESS, ASAGIRI_RANGE_ALL_LENGTH);
    expect_true("sentinel range accepted", asagiri_validate_range(&range) == nullptr);
}

void test_clear_writer_fence() {
    RangeTable table;
    const uint64_t middle = kBaseAddress + kHalfRange;
    const uint64_t end = kBaseAddress + kRangeSize;
    table.mark_gpu_written(kBaseAddress, kHalfRange, 1, kFenceA, kDeviceBufferA, kDeviceOffset);
    table.mark_gpu_written(middle, kHalfRange, 1, 0, kDeviceBufferA, kDeviceOffset + kHalfRange);
    table.mark_gpu_written(end, kHalfRange, 2, kFenceA, kDeviceBufferA, kDeviceOffset + kRangeSize);
    table.mark_gpu_written(end + kHalfRange, kHalfRange, 1, kFenceB, kDeviceBufferA, 0);
    expect_true("distinct writer metadata before completion", table.entries().size() == 4);
    table.clear_writer_fence(1);
    expect_true("cleared contiguous entries merged", table.entries().size() == 3);
    if (table.entries().size() != 3) { return; }
    expect_table_entry("pending data retained", table.entries()[0], kBaseAddress, end, RangeState::GPU_WRITTEN,
                       1, 0, kDeviceBufferA, kDeviceOffset);
    expect_table_entry("other token retained", table.entries()[1], end, end + kHalfRange, RangeState::GPU_WRITTEN,
                       2, kFenceA, kDeviceBufferA, kDeviceOffset + kRangeSize);
    expect_table_entry("all matching fences cleared", table.entries()[2], end + kHalfRange, end + kRangeSize,
                       RangeState::GPU_WRITTEN, 1, 0, kDeviceBufferA, 0);
}

asagiri_submission make_submission() {
    asagiri_submission submission{};
    submission.size = sizeof(submission);
    submission.version = ASAGIRI_INTERFACE_VERSION;
    submission.sync_token = 1;
    submission.completion_fence = kFenceA;
    return submission;
}

bool wait_for_fence_clear(asagiri* instance, uint64_t token) {
    const auto deadline = std::chrono::steady_clock::now() + kCallbackTimeout;
    do {
        const auto pending = read_entries(instance);
        if (pending.size() == 1 && pending[0].writer_sync_token == token && pending[0].writer_fence == 0) {
            return true;
        }
        std::this_thread::sleep_for(kRetirementPollInterval);
    } while (std::chrono::steady_clock::now() < deadline);
    return false;
}

void test_fence_retirement(VkResult reader_wait) {
    TestState state;
    asagiri* instance = create_instance(state);
    if (instance == nullptr) { return; }
    const auto submission = make_submission();
    expect_result("seed writer", asagiri_test_range_mark_gpu_written(instance, kBaseAddress, kRangeSize,
                                                                    submission.sync_token, kFenceA),
                  ASAGIRI_RESULT_OK);
    state.wait_for_completion_in_find = true;
    {
        std::lock_guard<std::mutex> lock(g_loader_state.mutex);
        g_loader_state.pause_first_wait = true;
        g_loader_state.first_wait_result = reader_wait;
    }
    const auto left = make_range(kBaseAddress, kHalfRange);
    asagiri_result read_result{};
    std::thread reader([&] { read_result = asagiri_range_need_read(instance, &left); });
    {
        std::unique_lock<std::mutex> lock(g_loader_state.mutex);
        expect_true("reader entered fence wait", g_loader_state.wait_cv.wait_for(lock, kCallbackTimeout, [] {
            return g_loader_state.waited_fences.size() == 1;
        }));
    }
    expect_result("submit writer", asagiri_submission_submit(instance, &submission, nullptr), ASAGIRI_RESULT_OK);
    expect_true("no new readers can borrow the retiring fence", wait_for_fence_clear(instance, submission.sync_token));
    {
        std::unique_lock<std::mutex> lock(state.mutex);
        expect_true("no recycle while reader is inside Vulkan",
                    !state.done_cv.wait_for(lock, kEarlyCompletionWindow, [&] { return state.done_token != 0; }));
    }
    {
        std::lock_guard<std::mutex> lock(g_loader_state.mutex);
        g_loader_state.pause_first_wait = false;
        g_loader_state.wait_cv.notify_all();
    }
    reader.join();
    expect_result("reader wait result", read_result,
                  reader_wait == VK_SUCCESS ? ASAGIRI_RESULT_OK : ASAGIRI_RESULT_UNSUPPORTED);
    if (reader_wait == VK_SUCCESS) { expect_true("memory_find does not pin completion", state.completed_in_find); }
    {
        std::unique_lock<std::mutex> lock(state.mutex);
        expect_true("recycle after reader exits Vulkan", state.done_cv.wait_for(lock, kCallbackTimeout, [&] {
            return state.done_token == submission.sync_token;
        }));
    }
    // The right half is still GPU_WRITTEN, so a stale fence would be waited on here.
    const auto right = make_range(kBaseAddress + kHalfRange, kHalfRange);
    expect_result("read after recycle", asagiri_range_need_read(instance, &right), ASAGIRI_RESULT_OK);
    expect_true("no wait after recycle", waited_fences() == std::vector<asagiri_vulkan_handle>{kFenceA, kFenceA});
    expect_result("destroy writer", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
}

void test_submission_snapshots() {
    TestState state;
    state.texture.size = sizeof(state.texture);
    state.texture.version = ASAGIRI_INTERFACE_VERSION;
    state.texture.width = 1280;
    asagiri* instance = create_instance(state);
    if (!instance) { return; }

    // The first list binds one color target and sets viewport depth. The second supplies the rectangle.
    uint32_t targets[4 + 128 + 8] = {asagiri_op::kNvnOpSetRenderTargets, 512, 512, 0, 1, 0, 0x1234, 0, 7};
    const uint32_t depth[] = {asagiri_op::kNvnOpSetDepthRange, 16, 16, 0, 0, 0,
                              std::bit_cast<uint32_t>(0.25f), std::bit_cast<uint32_t>(0.75f)};
    std::memcpy(targets + 4 + 128, depth, sizeof(depth));
    uint32_t viewport[] = {asagiri_op::kNvnOpSetViewport, 24, 24, 0, 0, 0, 0,
                           std::bit_cast<uint32_t>(1280.0f), std::bit_cast<uint32_t>(720.0f), 0};
    const asagiri_command_list lists[] = {
        {sizeof(asagiri_command_list), ASAGIRI_INTERFACE_VERSION, targets, sizeof(targets)},
        {sizeof(asagiri_command_list), ASAGIRI_INTERFACE_VERSION, viewport, sizeof(viewport)},
    };
    auto flush = make_submission();
    flush.command_list_count = 2;
    flush.command_lists = lists;
    const char* reason = "old refusal";
    expect_result("submit two lists", asagiri_submission_submit(instance, &flush, &reason), ASAGIRI_RESULT_OK);
    expect_true("successful submission clears reason", !reason);
    expect_true("flush pins texture before returning",
                state.object_finds == 1 && state.find_thread == std::this_thread::get_id());
    std::memset(targets, 0, sizeof(targets));
    std::memset(viewport, 0, sizeof(viewport));
    {
        std::unique_lock<std::mutex> lock(state.mutex);
        expect_true("flush completed", state.done_cv.wait_for(lock, kCallbackTimeout, [&] {
            return state.done_token == flush.sync_token;
        }));
    }
    {
        std::lock_guard<std::mutex> lock(g_loader_state.mutex);
        const auto& calls = g_loader_state.viewports;
        expect_true("defer viewport until a draw", calls.empty());
        const auto vp = asagiri_test_viewport(instance);
        expect_true("recorder combines NVN state across lists", vp.width == 1280.0f &&
                    vp.height == -720.0f && vp.minDepth == 0.25f && vp.maxDepth == 0.75f);
        g_loader_state.waited_fences.clear();
        g_loader_state.pause_first_wait = true;
    }

    char name[] = "present:0000000000001234:00000007";
    asagiri_submission_target target{sizeof(target), ASAGIRI_INTERFACE_VERSION, name,
                                     VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL};
    auto present = make_submission();
    present.sync_token = 2;
    present.completion_fence = kFenceB;
    present.is_frame_last = 1;
    present.targets = &target;
    present.target_count = 1;
    expect_result("present requires a signal", asagiri_submission_submit(instance, &present, &reason),
                  ASAGIRI_RESULT_UNSUPPORTED);
    const asagiri_vulkan_handle signal = 0x42;
    present.signal_semaphores = &signal;
    present.signal_semaphore_count = 1;
    name[8] = 'F';
    expect_result("reject noncanonical present name", asagiri_submission_submit(instance, &present, &reason),
                  ASAGIRI_RESULT_UNSUPPORTED);
    name[8] = '0';
    // This mock has no Vulkan image commands. Exercise lease and target-only copies on the real device fixture.
    const uint32_t rebind[4 + 128] = {asagiri_op::kNvnOpSetRenderTargets, 512, 512, 0, 1, 0, 0x1234, 0, 7};
    const asagiri_command_list keep{sizeof(keep), ASAGIRI_INTERFACE_VERSION, rebind, sizeof(rebind)};
    present.target_count = 0;
    present.command_lists = &keep;
    present.command_list_count = 1;
    expect_result("rebind after flush", asagiri_submission_submit(instance, &present, &reason),
                  ASAGIRI_RESULT_OK);
    {
        std::unique_lock<std::mutex> lock(g_loader_state.mutex);
        expect_true("rebind submission waiting for completion",
                    g_loader_state.wait_cv.wait_for(lock, kCallbackTimeout, [] {
                        return !g_loader_state.waited_fences.empty();
                    }));
    }

    const asagiri_objects::Identity id{ASAGIRI_OBJECT_TEXTURE, 0x1234, 7};
    asagiri_objects::Snapshot probe;
    const auto info = make_create_info(&state);
    expect_true("target in cache", !asagiri_test_object_cache(instance).pin(id, info.callbacks, &state, probe));
    std::weak_ptr<const asagiri_objects::Payload> retained;
    if (probe.contains(id)) { retained = probe.at(id); }
    probe.clear();
    expect_true("object_find on submit thread only", state.find_thread == std::this_thread::get_id());
    expect_true("rebind reuses flush descriptor", state.object_finds == 1);
    state.texture.width = 640;
    const asagiri_object_event event{sizeof(event), ASAGIRI_INTERFACE_VERSION, id.kind, id.address, id.generation};
    expect_result("invalidate during presentation", asagiri_object_changed(instance, &event), ASAGIRI_RESULT_OK);
    {
        const auto saved = retained.lock();
        expect_true("in-flight present owns immutable copy",
                    saved && std::get<asagiri_texture_desc>(*saved).width == 1280);
    }
    present.sync_token = 3;
    present.completion_fence = kFenceOther;
    expect_result("same address after change", asagiri_submission_submit(instance, &present, &reason), ASAGIRI_RESULT_OK);
    expect_true("changed texture fetched again", state.object_finds == 2);
    expect_result("remove while in flight", asagiri_object_removed(instance, &event), ASAGIRI_RESULT_OK);
    expect_true("removal releases only live cache",
                asagiri_test_object_cache(instance).size() == 0 && !retained.expired());
    std::memset(name, 0, sizeof(name));
    {
        std::lock_guard<std::mutex> lock(g_loader_state.mutex);
        g_loader_state.pause_first_wait = false;
        g_loader_state.wait_cv.notify_all();
    }
    expect_result("destroy drains present", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
    expect_true("only accepted submissions handed off", state.ready_counts == std::vector<uint32_t>{1, 1, 1});
    expect_true("in-flight descriptor released", retained.expired());
}

void test_failed_command_buffers(bool fail_begin) {
    TestState state;
    asagiri* instance = create_instance(state);
    if (instance == nullptr) { return; }
    {
        std::lock_guard<std::mutex> lock(g_loader_state.mutex);
        if (fail_begin) {
            g_loader_state.begin_result = VK_ERROR_DEVICE_LOST;
        } else {
            g_loader_state.end_result = VK_ERROR_DEVICE_LOST;
        }
    }
    const asagiri_command_list list{sizeof(asagiri_command_list), ASAGIRI_INTERFACE_VERSION, nullptr, 0};
    const asagiri_command_list lists[]{list, list};
    auto submission = make_submission();
    submission.command_lists = lists;
    submission.command_list_count = 2;
    expect_result("submit with recording failure", asagiri_submission_submit(instance, &submission, nullptr),
                  ASAGIRI_RESULT_OK);
    expect_result("drain failed recording", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
    expect_true("failed buffers not submitted", state.ready_counts == std::vector<uint32_t>{0});
    const char* operation = fail_begin ? "vkBeginCommandBuffer" : "vkEndCommandBuffer";
    // Completion diagnostics can follow the recording error at shutdown.
    expect_true("recording errors logged",
                state.error_count == 1 && state.last_error.find(operation) != std::string::npos);
    expect_true("pool owns the primary", g_loader_state.freed_command_buffers.empty());
}

void test_local_updates() {
    RangeTable table;
    for (uint64_t i = 0; i < 1500; ++i) { table.mark_gpu_written(i * 32, 16, i, 1, 3, i * 32); }
    const auto* storage = table.entries().data();
    table.invalidate(16, 16);
    table.invalidate(64, 16);
    table.mark_read_back(96, 16, 3);
    table.clear_writer_fence(4);
    expect_true("local transitions keep storage", table.entries().data() == storage &&
                table.entries().size() == 1500 && table.entries()[2].state == RangeState::INVALIDATED &&
                table.entries()[3].state == RangeState::CLEAN && !table.entries()[4].writer_fence);

    // A split and a merge cancel out without growing a full vector.
    RangeTable pair;
    pair.mark_gpu_written(0, 8, 1, 1, 3, 0);
    pair.mark_gpu_written(8, 8, 2, 1, 3, 8);
    pair.mark_read_back(0, 8, 1);
    storage = pair.entries().data();
    pair.mark_read_back(8, 4, 2);
    expect_true("partial read merges left without reallocating", pair.entries().data() == storage &&
                pair.entries().size() == 2 && pair.entries()[0].end == 12 && pair.entries()[1].device_offset == 12);
    pair.invalidate(12, 4);
    pair.invalidate(6, 8);
    expect_true("partial invalidation merges right", pair.entries().data() == storage &&
                pair.entries().size() == 2 && pair.entries()[1].start == 6 && pair.entries()[1].end == 16);
}

void test_range_differential() {
    // A byte model has no splitting, merging or device offset adjustments.
    struct Byte {
        RangeState state{};
        uint64_t token{}, serial{}, fence{}, buffer{}, offset{};
        int payload = -1;
        bool present = false, immediate = false;
        bool operator==(const Byte&) const = default;
    };
    std::array<Byte, 128> model{};
    RangeTable table;
    std::mt19937 rng(0x913);
    for (unsigned trial = 0; trial < 10000; ++trial) {
        const auto start = rng() % model.size();
        const auto end = std::min(model.size(), start + 1 + rng() % 32);
        const uint64_t token = 1 + rng() % 4, serial = rng() % 3;
        switch (rng() % 6) {
        case 0:
        case 1: {
            RangeWrite w{start, end - start, token, 8, rng() % 3 + 1, start + 32, {}, serial};
            if (w.length <= kRangeInlineMaxBytes && rng() % 2) {
                w.inline_len = uint8_t(w.length);
                w.inline_immediate = (token & 1) != 0;
                for (auto& byte : w.inline_data) { byte = uint8_t(rng()); }
            }
            table.mark_gpu_written_batch({&w, 1});
            for (auto i = start; i < end; ++i) {
                model[i] = {RangeState::GPU_WRITTEN, token, serial, 8, w.device_buffer, i + 32,
                            w.inline_len ? w.inline_data[i - start] : -1, true, w.inline_immediate};
            }
            break;
        }
        case 2:
            table.invalidate(start, end - start);
            for (auto i = start; i < end; ++i) {
                if (model[i].present) { model[i] = {RangeState::INVALIDATED, 0, 0, 0, 0, 0, -1, true}; }
            }
            break;
        case 3:
            table.clear_writer_fence(token, serial);
            for (auto& b : model) {
                if (b.token == token && (!b.serial || b.serial == serial)) { b.fence = 0; }
            }
            break;
        default: {
            std::vector<RangeEntry> reads;
            table.query_gpu_written(start, end - start, reads);
            const bool stale = rng() % 3 == 0;
            if (stale) { for (auto& e : reads) { ++e.writer_serial; } }
            table.mark_read_back(reads);
            for (auto i = start; !stale && i < end; ++i) {
                auto& b = model[i];
                if (b.state == RangeState::GPU_WRITTEN) {
                    b = {RangeState::CLEAN, 0, 0, 0, b.buffer, b.offset, -1, true};
                }
            }
            break;
        }
        }
        std::array<Byte, 128> actual{};
        uint64_t previous = 0;
        // Check the raw intervals too, leaving adjacent completions unmerged across operations.
        const auto& snapshot = trial % 32 ? table.raw_entries() : table.entries();
        for (const auto& e : snapshot) {
            if (e.start < previous || e.end <= e.start || e.end > actual.size() ||
                (e.inline_len && (e.inline_len != e.end - e.start || e.inline_len > kRangeInlineMaxBytes)) ||
                (e.inline_clean_mask && (e.state != RangeState::GPU_WRITTEN || !e.inline_len ||
                                         e.inline_clean_mask >= (1u << e.inline_len) - 1u || trial % 32 == 0))) {
                expect_true("valid differential intervals", false);
                return;
            }
            for (auto i = e.start; i < e.end; ++i) {
                const auto offset = e.device_buffer ? e.device_offset + i - e.start : 0;
                if (e.inline_clean_mask && (e.inline_clean_mask & (1u << (i - e.start)))) {
                    actual[i] = {RangeState::CLEAN, 0, 0, 0, e.device_buffer, offset, -1, true};
                    continue;
                }
                actual[i] = {e.state, e.writer_sync_token, e.writer_serial, e.writer_fence, e.device_buffer, offset,
                             e.inline_len ? e.inline_data[i - e.start] : -1, true, e.inline_immediate};
            }
            previous = e.end;
        }
        if (actual != model) {
            std::fprintf(stderr, "range differential mismatch at trial %u\n", trial);
            ++failures;
            return;
        }
    }
}

void test_range_table_split_and_merge() {
    RangeTable table;
    table.mark_gpu_written(kBaseAddress, kRangeSize, 1, kFenceA, 0, 0);
    expect_true("mark_gpu_written makes one entry", table.entries().size() == 1);
    if (table.entries().size() == 1) {
        expect_table_entry("mark_gpu_written entry", table.entries()[0], kBaseAddress, kBaseAddress + kRangeSize,
                           RangeState::GPU_WRITTEN, 1, kFenceA);
    }

    table.invalidate(kBaseAddress + kSubOffset, kSubLength);
    expect_true("invalidate splits into three entries", table.entries().size() == 3);
    if (table.entries().size() == 3) {
        expect_table_entry("split left", table.entries()[0], kBaseAddress, kBaseAddress + kSubOffset,
                           RangeState::GPU_WRITTEN, 1, kFenceA);
        expect_table_entry("split middle", table.entries()[1], kBaseAddress + kSubOffset,
                           kBaseAddress + kSubOffset + kSubLength, RangeState::INVALIDATED, 0, 0);
        expect_table_entry("split right", table.entries()[2], kBaseAddress + kSubOffset + kSubLength,
                           kBaseAddress + kRangeSize, RangeState::GPU_WRITTEN, 1, kFenceA);
    }

    std::vector<RangeEntry> written;
    table.query_gpu_written(kBaseAddress, kRangeSize, written);
    expect_true("query_gpu_written skips invalidated", written.size() == 2);
    if (written.size() == 2) {
        expect_table_entry("query left", written[0], kBaseAddress, kBaseAddress + kSubOffset,
                           RangeState::GPU_WRITTEN, 1, kFenceA);
        expect_table_entry("query right", written[1], kBaseAddress + kSubOffset + kSubLength,
                           kBaseAddress + kRangeSize, RangeState::GPU_WRITTEN, 1, kFenceA);
    }

    table.mark_gpu_written(kBaseAddress + kSubOffset, kSubLength, 1, kFenceA, 0, 0);
    expect_true("adjacent entries merge back", table.entries().size() == 1);
    if (table.entries().size() == 1) {
        expect_table_entry("merged entry", table.entries()[0], kBaseAddress, kBaseAddress + kRangeSize,
                           RangeState::GPU_WRITTEN, 1, kFenceA);
    }

    RangeTable adjacent;
    adjacent.mark_gpu_written(kBaseAddress, kHalfRange, 2, kFenceB, 0, 0);
    adjacent.mark_gpu_written(kBaseAddress + kHalfRange, kHalfRange, 2, kFenceB, 0, 0);
    expect_true("adjacent same metadata merge", adjacent.entries().size() == 1);
    if (adjacent.entries().size() == 1) {
        expect_table_entry("adjacent merged entry", adjacent.entries()[0], kBaseAddress, kBaseAddress + kRangeSize,
                           RangeState::GPU_WRITTEN, 2, kFenceB);
    }

    RangeTable different;
    different.mark_gpu_written(kBaseAddress, kHalfRange, 2, kFenceB, 0, 0);
    different.mark_gpu_written(kBaseAddress + kHalfRange, kHalfRange, 3, kFenceA, 0, 0);
    expect_true("adjacent different metadata stay split", different.entries().size() == 2);
}

void test_range_table_read_back_guard() {
    RangeTable table;
    table.mark_gpu_written(kBaseAddress, kRangeSize, 5, kFenceA, 0, 0);
    table.mark_read_back(kBaseAddress, kRangeSize, 4);
    expect_true("older token does not clear",
                table.entries().size() == 1 && table.entries()[0].state == RangeState::GPU_WRITTEN);

    table.mark_read_back(kBaseAddress, kRangeSize, 5);
    expect_true("matching token clears", table.entries().size() == 1 &&
                                             table.entries()[0].state == RangeState::CLEAN &&
                                             table.entries()[0].writer_sync_token == 0 &&
                                             table.entries()[0].writer_fence == 0);

    table.mark_gpu_written(kBaseAddress + kSubOffset, kSubLength, 6, kFenceB, 0, 0);
    table.mark_read_back(kBaseAddress, kRangeSize, 5);
    const std::vector<RangeEntry>& entries = table.entries();
    expect_true("newer write survives older read-back", entries.size() == 3);
    if (entries.size() == 3) {
        expect_table_entry("guard left clean", entries[0], kBaseAddress, kBaseAddress + kSubOffset, RangeState::CLEAN,
                           0, 0);
        expect_table_entry("guard middle written", entries[1], kBaseAddress + kSubOffset,
                           kBaseAddress + kSubOffset + kSubLength, RangeState::GPU_WRITTEN, 6, kFenceB);
        expect_table_entry("guard right clean", entries[2], kBaseAddress + kSubOffset + kSubLength,
                           kBaseAddress + kRangeSize, RangeState::CLEAN, 0, 0);
    }

    table.mark_read_back(kBaseAddress + kSubOffset, kSubLength, 6);
    expect_true("matching token clears middle",
                table.entries().size() == 1 && table.entries()[0].state == RangeState::CLEAN);

    table.clear();
    expect_true("clear removes all entries", table.entries().empty());
}

void test_public_range_rejects_invalid_arguments() {
    TestState state;
    asagiri* instance = create_instance(state);
    asagiri_range valid = make_range(kBaseAddress, kSubLength);
    expect_result("range_need_read(NULL instance)", asagiri_range_need_read(nullptr, &valid),
                  ASAGIRI_RESULT_INVALID_ARGUMENT);
    expect_result("range_need_write(NULL instance)", asagiri_range_need_write(nullptr, &valid),
                  ASAGIRI_RESULT_INVALID_ARGUMENT);
    expect_result("range_need_read(NULL instance, NULL range)", asagiri_range_need_read(nullptr, nullptr),
                  ASAGIRI_RESULT_INVALID_ARGUMENT);
    expect_result("range_need_write(NULL instance, NULL range)", asagiri_range_need_write(nullptr, nullptr),
                  ASAGIRI_RESULT_INVALID_ARGUMENT);
    if (instance == nullptr) { return; }

    auto expect_rejected_range = [instance](const char* what, const asagiri_range& range) {
        expect_result(what, asagiri_range_need_read(instance, &range), ASAGIRI_RESULT_INVALID_ARGUMENT);
        expect_result(what, asagiri_range_need_write(instance, &range), ASAGIRI_RESULT_INVALID_ARGUMENT);
    };

    const int logs_before = state.log_count;
    expect_result("range_need_read(NULL range)", asagiri_range_need_read(instance, nullptr),
                  ASAGIRI_RESULT_INVALID_ARGUMENT);
    expect_result("range_need_write(NULL range)", asagiri_range_need_write(instance, nullptr),
                  ASAGIRI_RESULT_INVALID_ARGUMENT);
    expect_true("NULL range calls log twice", state.log_count == logs_before + 2);
    expect_true("NULL range calls log errors", state.error_count == 2);

    asagiri_range bad = make_range(kBaseAddress, kSubLength);
    bad.size = static_cast<uint32_t>(sizeof(bad) - 1);
    expect_rejected_range("range with bad size", bad);

    bad = make_range(kBaseAddress, kSubLength);
    bad.version = ASAGIRI_INTERFACE_VERSION + 1u;
    expect_rejected_range("range with bad version", bad);

    bad = make_range(kBaseAddress, 0);
    expect_rejected_range("range with zero length", bad);

    bad = make_range(UINT64_MAX, 2);
    expect_rejected_range("range with overflow", bad);

    bad = make_range(1, UINT64_MAX);
    expect_rejected_range("range (1, UINT64_MAX)", bad);

    expect_true("rejected calls leave table empty", asagiri_test_range_count(instance) == 0);
    expect_true("rejected calls do not call memory_find", state.finds.empty());
    expect_true("rejected calls do not wait on fences", waited_fences().empty());
    expect_result("destroy instance", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
}

void test_range_need_write_invalidates_covered_subrange() {
    TestState state;
    asagiri* instance = create_instance(state);
    if (instance == nullptr) { return; }
    expect_result("seed GPU_WRITTEN range",
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress, kRangeSize, 7, kFenceA),
                  ASAGIRI_RESULT_OK);
    asagiri_range write_range = make_range(kBaseAddress + kSubOffset, kSubLength);
    expect_result("range_need_write covered sub-range", asagiri_range_need_write(instance, &write_range),
                  ASAGIRI_RESULT_OK);

    const std::vector<EntryView> entries = read_entries(instance);
    expect_true("invalidate makes three entries", entries.size() == 3);
    if (entries.size() == 3) {
        expect_view_entry("write invalidate left", entries[0], kBaseAddress, kBaseAddress + kSubOffset,
                          RangeState::GPU_WRITTEN, 7, kFenceA);
        expect_view_entry("write invalidate middle", entries[1], kBaseAddress + kSubOffset,
                          kBaseAddress + kSubOffset + kSubLength, RangeState::INVALIDATED, 0, 0);
        expect_view_entry("write invalidate right", entries[2], kBaseAddress + kSubOffset + kSubLength,
                          kBaseAddress + kRangeSize, RangeState::GPU_WRITTEN, 7, kFenceA);
    }
    expect_true("range_need_write does not call memory_find", state.finds.empty());
    expect_true("range_need_write does not wait on fences", waited_fences().empty());
    expect_result("destroy instance", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
}

void test_range_need_read_calls_memory_find_on_caller_thread() {
    TestState state;
    asagiri* instance = create_instance(state);
    if (instance == nullptr) { return; }
    expect_result("seed GPU_WRITTEN range",
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress, kRangeSize, 3, kFenceA),
                  ASAGIRI_RESULT_OK);
    reset_loader();
    const std::thread::id caller_thread = std::this_thread::get_id();
    asagiri_range read_range = make_range(kBaseAddress, kRangeSize);
    expect_result("range_need_read GPU_WRITTEN range", asagiri_range_need_read(instance, &read_range),
                  ASAGIRI_RESULT_OK);

    const std::vector<asagiri_vulkan_handle> fences = waited_fences();
    expect_true("read waits on one fence", fences.size() == 1 && fences[0] == kFenceA);
    expect_true("read calls memory_find once", state.finds.size() == 1);
    if (state.finds.size() == 1) {
        expect_true("memory_find receives start", state.finds[0].address == kBaseAddress);
        expect_true("memory_find receives length", state.finds[0].length == kRangeSize);
        expect_true("memory_find runs on caller thread", state.finds[0].thread == caller_thread);
    }
    expect_true("read logs no warning", state.warning_count == 0);

    const std::vector<EntryView> entries = read_entries(instance);
    expect_true("read marks entry CLEAN", entries.size() == 1 &&
                                              entries[0].state == static_cast<uint32_t>(RangeState::CLEAN) &&
                                              entries[0].writer_sync_token == 0 && entries[0].writer_fence == 0);

    reset_loader();
    const size_t finds_after_read = state.finds.size();
    expect_result("range_need_read CLEAN range", asagiri_range_need_read(instance, &read_range), ASAGIRI_RESULT_OK);
    expect_true("CLEAN read does not call memory_find", state.finds.size() == finds_after_read);
    expect_true("CLEAN read does not wait on fences", waited_fences().empty());
    expect_result("destroy instance", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
}

void test_range_need_read_partial_range_splits_table() {
    TestState state;
    asagiri* instance = create_instance(state);
    if (instance == nullptr) { return; }
    expect_result("seed GPU_WRITTEN range",
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress, kRangeSize, 4, kFenceB),
                  ASAGIRI_RESULT_OK);
    reset_loader();
    asagiri_range read_range = make_range(kBaseAddress + kSubOffset, kSubLength);
    expect_result("range_need_read partial range", asagiri_range_need_read(instance, &read_range), ASAGIRI_RESULT_OK);

    const std::vector<asagiri_vulkan_handle> fences = waited_fences();
    expect_true("partial read waits on fence", fences.size() == 1 && fences[0] == kFenceB);
    expect_true("partial read calls memory_find once", state.finds.size() == 1);
    if (state.finds.size() == 1) {
        expect_true("partial read memory_find address", state.finds[0].address == kBaseAddress + kSubOffset);
        expect_true("partial read memory_find length", state.finds[0].length == kSubLength);
    }

    const std::vector<EntryView> entries = read_entries(instance);
    expect_true("partial read makes three entries", entries.size() == 3);
    if (entries.size() == 3) {
        expect_view_entry("partial read left", entries[0], kBaseAddress, kBaseAddress + kSubOffset,
                          RangeState::GPU_WRITTEN, 4, kFenceB);
        expect_view_entry("partial read middle", entries[1], kBaseAddress + kSubOffset,
                          kBaseAddress + kSubOffset + kSubLength, RangeState::CLEAN, 0, 0);
        expect_view_entry("partial read right", entries[2], kBaseAddress + kSubOffset + kSubLength,
                          kBaseAddress + kRangeSize, RangeState::GPU_WRITTEN, 4, kFenceB);
    }
    expect_result("destroy instance", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
}

void test_range_need_read_null_memory_find() {
    TestState state;
    asagiri* instance = create_instance(state);
    if (instance == nullptr) { return; }
    expect_result("seed GPU_WRITTEN range",
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress, kRangeSize, 5, kFenceOther),
                  ASAGIRI_RESULT_OK);
    reset_loader();
    state.find_null = true;
    asagiri_range read_range = make_range(kBaseAddress, kRangeSize);
    expect_result("read with NULL memory_find", asagiri_range_need_read(instance, &read_range), ASAGIRI_RESULT_OK);
    expect_true("NULL memory_find calls memory_find once", state.finds.size() == 1);
    expect_true("NULL memory_find logs one warning", state.warning_count == 1 && state.log_count == 1);
    expect_true("NULL memory_find log has context", state.last_message.find("memory_find") != std::string::npos);

    std::vector<EntryView> entries = read_entries(instance);
    expect_true("NULL memory_find keeps entry GPU_WRITTEN",
                entries.size() == 1 && entries[0].state == static_cast<uint32_t>(RangeState::GPU_WRITTEN));

    state.find_null = false;
    reset_loader();
    expect_result("read after host memory appears", asagiri_range_need_read(instance, &read_range), ASAGIRI_RESULT_OK);
    expect_true("second read calls memory_find", state.finds.size() == 2);
    entries = read_entries(instance);
    expect_true("second read marks entry CLEAN",
                entries.size() == 1 && entries[0].state == static_cast<uint32_t>(RangeState::CLEAN));
    expect_result("destroy instance", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
}

void test_range_need_read_flush_all_sentinel() {
    TestState state;
    asagiri* instance = create_instance(state);
    if (instance == nullptr) { return; }
    expect_result("seed flush range 0",
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress, 512, 10, kFenceA),
                  ASAGIRI_RESULT_OK);
    expect_result("seed flush range 1",
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress + 1024, 1024, 11, kFenceB),
                  ASAGIRI_RESULT_OK);
    expect_result("seed flush range 2",
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress + 4096, 512, 12, kFenceA),
                  ASAGIRI_RESULT_OK);
    reset_loader();
    asagiri_range all = make_range(ASAGIRI_RANGE_ALL_ADDRESS, ASAGIRI_RANGE_ALL_LENGTH);
    expect_result("range_need_read flush-all", asagiri_range_need_read(instance, &all), ASAGIRI_RESULT_OK);

    std::vector<asagiri_vulkan_handle> fences = waited_fences();
    std::sort(fences.begin(), fences.end());
    expect_true("flush-all waits each unique fence once",
                fences.size() == 2 && fences[0] == kFenceA && fences[1] == kFenceB);
    expect_true("flush-all calls memory_find for each entry", state.finds.size() == 3);
    if (state.finds.size() == 3) {
        expect_true("flush-all find 0",
                    state.finds[0].address == kBaseAddress && state.finds[0].length == 512);
        expect_true("flush-all find 1",
                    state.finds[1].address == kBaseAddress + 1024 && state.finds[1].length == 1024);
        expect_true("flush-all find 2",
                    state.finds[2].address == kBaseAddress + 4096 && state.finds[2].length == 512);
    }

    const std::vector<EntryView> entries = read_entries(instance);
    expect_true("flush-all marks three entries CLEAN", entries.size() == 3);
    for (const EntryView& entry : entries) {
        expect_true("flush-all entry CLEAN", entry.state == static_cast<uint32_t>(RangeState::CLEAN));
    }

    reset_loader();
    const size_t finds_after_flush = state.finds.size();
    expect_result("range_need_read flush-all again", asagiri_range_need_read(instance, &all), ASAGIRI_RESULT_OK);
    expect_true("second flush-all does no work",
                waited_fences().empty() && state.finds.size() == finds_after_flush);

    asagiri_range bad = make_range(1, UINT64_MAX);
    reset_loader();
    expect_result("range_need_read (1, UINT64_MAX)", asagiri_range_need_read(instance, &bad),
                  ASAGIRI_RESULT_INVALID_ARGUMENT);
    expect_result("range_need_read (1, UINT64_MAX) write", asagiri_range_need_write(instance, &bad),
                  ASAGIRI_RESULT_INVALID_ARGUMENT);
    expect_true("rejected sentinel changes nothing", asagiri_test_range_count(instance) == 3);
    expect_result("destroy instance", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
}

void test_range_need_write_flush_all_sentinel() {
    TestState state;
    asagiri* instance = create_instance(state);
    if (instance == nullptr) { return; }
    expect_result("seed write flush range 0",
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress, kRangeSize, 13, kFenceA),
                  ASAGIRI_RESULT_OK);
    expect_result("seed write flush range 1",
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress + 4096, kRangeSize, 14, kFenceB),
                  ASAGIRI_RESULT_OK);
    asagiri_range bad = make_range(1, UINT64_MAX);
    expect_result("range_need_write (1, UINT64_MAX)", asagiri_range_need_write(instance, &bad),
                  ASAGIRI_RESULT_INVALID_ARGUMENT);
    expect_true("rejected invalidate-all keeps entries", asagiri_test_range_count(instance) == 2);

    asagiri_range all = make_range(ASAGIRI_RANGE_ALL_ADDRESS, ASAGIRI_RANGE_ALL_LENGTH);
    expect_result("range_need_write flush-all", asagiri_range_need_write(instance, &all), ASAGIRI_RESULT_OK);
    expect_true("invalidate-all clears entries", asagiri_test_range_count(instance) == 0);
    expect_result("destroy instance", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
}

void test_range_need_read_wait_failure_keeps_range() {
    TestState state;
    asagiri* instance = create_instance(state);
    if (instance == nullptr) { return; }
    expect_result("seed wait failure range",
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress, kRangeSize, 9, kFenceOther),
                  ASAGIRI_RESULT_OK);
    reset_loader(VK_ERROR_DEVICE_LOST);
    asagiri_range read_range = make_range(kBaseAddress, kRangeSize);
    expect_result("range_need_read wait failure", asagiri_range_need_read(instance, &read_range),
                  ASAGIRI_RESULT_UNSUPPORTED);
    if (asagiri_test_has_reader(instance)) {
        std::fprintf(stderr, "reader leaked after fence failure\n");
        std::abort();
    }
    expect_true("wait failure logs one error", state.error_count == 1);
    expect_true("wait failure does not call memory_find", state.finds.empty());
    const std::vector<EntryView> entries = read_entries(instance);
    expect_true("wait failure leaves entry GPU_WRITTEN",
                entries.size() == 1 && entries[0].state == static_cast<uint32_t>(RangeState::GPU_WRITTEN));
    expect_result("destroy instance", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
}

void test_concurrent_range_calls() {
    TestState state;
    asagiri* instance = create_instance(state);
    if (instance == nullptr) { return; }
    expect_result("seed concurrent range 0",
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress, kRangeSize, 20, kFenceA),
                  ASAGIRI_RESULT_OK);
    expect_result("seed concurrent range 1",
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress + 4096, kRangeSize, 21, kFenceB),
                  ASAGIRI_RESULT_OK);
    constexpr int kThreadCount = 4;
    constexpr int kIterationCount = 100;
    std::atomic<bool> failed{false};
    std::vector<std::thread> threads;
    threads.reserve(kThreadCount);
    for (int thread_index = 0; thread_index < kThreadCount; ++thread_index) {
        threads.emplace_back([instance, thread_index, &failed] {
            for (int i = 0; i < kIterationCount; ++i) {
                const uint64_t offset = static_cast<uint64_t>((thread_index % 2) * 4096 + (i % 4) * kSubOffset);
                asagiri_range range = make_range(kBaseAddress + offset, kSubLength);
                asagiri_result result = (i % 2 == 0) ? asagiri_range_need_read(instance, &range)
                                                     : asagiri_range_need_write(instance, &range);
                if (result != ASAGIRI_RESULT_OK) { failed.store(true); }
                if (i % 17 == 0) {
                    asagiri_range all = make_range(ASAGIRI_RANGE_ALL_ADDRESS, ASAGIRI_RANGE_ALL_LENGTH);
                    result = (thread_index % 2 == 0) ? asagiri_range_need_read(instance, &all)
                                                     : asagiri_range_need_write(instance, &all);
                    if (result != ASAGIRI_RESULT_OK) { failed.store(true); }
                }
            }
        });
    }
    for (std::thread& thread : threads) { thread.join(); }
    expect_true("concurrent range calls return OK", !failed.load());
    expect_result("destroy after concurrent calls", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
}

std::vector<uint8_t> make_pattern(size_t size, uint8_t seed) {
    std::vector<uint8_t> bytes(size);
    for (size_t i = 0; i < size; ++i) {
        bytes[i] = static_cast<uint8_t>((i * 131u + static_cast<size_t>(seed) * 17u + 29u) & 0xFFu);
    }
    return bytes;
}

bool bytes_equal(const uint8_t* data, const std::vector<uint8_t>& source, size_t source_offset, size_t length) {
    if (data == nullptr || source_offset > source.size() || length > source.size() - source_offset) { return false; }
    for (size_t i = 0; i < length; ++i) {
        if (data[i] != source[source_offset + i]) { return false; }
    }
    return true;
}

bool all_bytes_equal(const std::vector<uint8_t>& bytes, uint8_t value) {
    for (uint8_t byte : bytes) {
        if (byte != value) { return false; }
    }
    return true;
}

void test_range_table_device_buffer_metadata() {
    RangeTable table;
    constexpr uint64_t kBufferBase = 0x4000;
    table.mark_gpu_written(kBaseAddress, kRangeSize, 1, kFenceA, kDeviceBufferA, kBufferBase);
    expect_true("device entry count", table.entries().size() == 1);
    if (table.entries().size() == 1) {
        expect_table_entry("device entry", table.entries()[0], kBaseAddress, kBaseAddress + kRangeSize,
                           RangeState::GPU_WRITTEN, 1, kFenceA, kDeviceBufferA, kBufferBase);
    }
    std::vector<RangeEntry> written;
    table.query_gpu_written(kBaseAddress + kSubOffset, kSubLength, written);
    expect_true("device query count", written.size() == 1);
    if (written.size() == 1) {
        expect_table_entry("device query", written[0], kBaseAddress + kSubOffset,
                           kBaseAddress + kSubOffset + kSubLength, RangeState::GPU_WRITTEN, 1, kFenceA,
                           kDeviceBufferA, kBufferBase + kSubOffset);
    }
    table.invalidate(kBaseAddress + kSubOffset, kSubLength);
    expect_true("device invalidate count", table.entries().size() == 3);
    if (table.entries().size() == 3) {
        expect_table_entry("device invalidate left", table.entries()[0], kBaseAddress, kBaseAddress + kSubOffset,
                           RangeState::GPU_WRITTEN, 1, kFenceA, kDeviceBufferA, kBufferBase);
        expect_table_entry("device invalidate middle", table.entries()[1], kBaseAddress + kSubOffset,
                           kBaseAddress + kSubOffset + kSubLength, RangeState::INVALIDATED, 0, 0, 0, 0);
        expect_table_entry("device invalidate right", table.entries()[2], kBaseAddress + kSubOffset + kSubLength,
                           kBaseAddress + kRangeSize, RangeState::GPU_WRITTEN, 1, kFenceA, kDeviceBufferA,
                           kBufferBase + kSubOffset + kSubLength);
    }
    table.mark_gpu_written(kBaseAddress + kSubOffset, kSubLength, 1, kFenceA, kDeviceBufferA,
                           kBufferBase + kSubOffset);
    expect_true("device contiguous merge count", table.entries().size() == 1);
    if (table.entries().size() == 1) {
        expect_table_entry("device contiguous merge", table.entries()[0], kBaseAddress, kBaseAddress + kRangeSize,
                           RangeState::GPU_WRITTEN, 1, kFenceA, kDeviceBufferA, kBufferBase);
    }
    table.mark_read_back(kBaseAddress, kRangeSize, 1);
    expect_true("device read-back count", table.entries().size() == 1);
    if (table.entries().size() == 1) {
        expect_table_entry("device read-back keeps buffer", table.entries()[0], kBaseAddress,
                           kBaseAddress + kRangeSize, RangeState::CLEAN, 0, 0, kDeviceBufferA, kBufferBase);
    }
    RangeTable gap;
    gap.mark_gpu_written(kBaseAddress, kHalfRange, 1, kFenceA, kDeviceBufferA, kBufferBase);
    gap.mark_gpu_written(kBaseAddress + kHalfRange, kHalfRange, 1, kFenceA, kDeviceBufferA,
                         kBufferBase + kHalfRange + 64);
    expect_true("device non-contiguous stays split", gap.entries().size() == 2);
}

void test_range_need_read_device_buffer_coherent() {
    TestState state;
    asagiri* instance = create_instance(state, 1u);
    if (instance == nullptr) { return; }
    const std::vector<uint8_t> source = make_pattern(static_cast<size_t>(kDeviceOffset + kRangeSize), 3);
    expect_result("seed coherent device range",
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress, kRangeSize, 30, kFenceA,
                                                      kDeviceBufferA, kDeviceOffset),
                  ASAGIRI_RESULT_OK);
    reset_loader();
    set_device_buffer(kDeviceBufferA, source);
    state.host_buffer.assign(kRangeSize, 0);
    const std::thread::id caller_thread = std::this_thread::get_id();
    asagiri_range read_range = make_range(kBaseAddress, kRangeSize);
    expect_result("coherent readback", asagiri_range_need_read(instance, &read_range), ASAGIRI_RESULT_OK);
    expect_true("coherent readback copies exact bytes",
                bytes_equal(state.host_buffer.data(), source, kDeviceOffset, kRangeSize));
    const std::vector<RecordedBufferCreate> created = created_buffers();
    expect_true("coherent creates one staging buffer", created.size() == 1);
    if (created.size() == 1) {
        expect_true("staging buffer usage is TRANSFER_DST", created[0].usage == VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        expect_true("staging buffer size is range size", created[0].size == kRangeSize);
    }
    const std::vector<RecordedMemoryAllocate> allocations = allocated_memories();
    expect_true("coherent allocates one staging memory", allocations.size() == 1);
    if (allocations.size() == 1) {
        expect_true("staging memory uses create_info type index",
                    allocations[0].memory_type_index == kHostMemoryTypeIndex);
    }
    const std::vector<RecordedCopy> copies = recorded_copies();
    expect_true("coherent makes one copy", copies.size() == 1);
    if (copies.size() == 1 && created.size() == 1) {
        expect_true("copy source is entry device buffer", copies[0].source == kDeviceBufferA);
        expect_true("copy destination is staging buffer", copies[0].destination == created[0].buffer);
        expect_true("copy source offset is device_offset", copies[0].source_offset == kDeviceOffset);
        expect_true("copy destination offset is 0", copies[0].destination_offset == 0);
        expect_true("copy size is range size", copies[0].size == kRangeSize);
    }
    const std::vector<RecordedBarrier> barriers = recorded_barriers();
    expect_true("coherent makes two barriers", barriers.size() == 2);
    if (barriers.size() == 2) {
        expect_true("barrier 0 stage mask",
                    barriers[0].src_stage_mask == VK_PIPELINE_STAGE_ALL_COMMANDS_BIT &&
                        barriers[0].dst_stage_mask == VK_PIPELINE_STAGE_TRANSFER_BIT);
        expect_true("barrier 0 access mask", barriers[0].src_access_mask == VK_ACCESS_MEMORY_WRITE_BIT &&
                                                 barriers[0].dst_access_mask == VK_ACCESS_TRANSFER_READ_BIT);
        expect_true("barrier 1 stage mask", barriers[1].src_stage_mask == VK_PIPELINE_STAGE_TRANSFER_BIT &&
                                                barriers[1].dst_stage_mask == VK_PIPELINE_STAGE_HOST_BIT);
        expect_true("barrier 1 access mask", barriers[1].src_access_mask == VK_ACCESS_TRANSFER_WRITE_BIT &&
                                                 barriers[1].dst_access_mask == VK_ACCESS_HOST_READ_BIT);
    }
    expect_true("coherent resets command pool once", command_pool_resets().size() == 1);
    const std::vector<asagiri_vulkan_handle> created_readback_fences = created_fences();
    expect_true("coherent creates one fence", created_readback_fences.size() == 1);
    const std::vector<asagiri_vulkan_handle> fence_resets = reset_fences();
    expect_true("coherent resets readback fence once",
                created_readback_fences.size() == 1 && fence_resets.size() == 1 &&
                    fence_resets[0] == created_readback_fences[0]);
    const std::vector<RecordedSubmit> submits = state.submits;
    expect_true("coherent calls submit_readback once", submits.size() == 1);
    if (submits.size() == 1 && created_readback_fences.size() == 1) {
        expect_true("submit uses readback fence", submits[0].fence == created_readback_fences[0]);
        expect_true("submit runs on caller thread", submits[0].thread == caller_thread);
    }
    const std::vector<asagiri_vulkan_handle> fence_waits = waited_fences();
    expect_true("coherent waits writer fence and readback fence",
                fence_waits.size() == 2 && created_readback_fences.size() == 1 && fence_waits[0] == kFenceA &&
                    fence_waits[1] == created_readback_fences[0]);
    expect_true("coherent does not invalidate mapped ranges", recorded_invalidates().empty());
    expect_true("coherent logs no warning", state.warning_count == 0 && state.error_count == 0);
    const std::vector<EntryView> entries = read_entries(instance);
    expect_true("coherent marks entry CLEAN", entries.size() == 1 &&
                                                  entries[0].state == static_cast<uint32_t>(RangeState::CLEAN));
    expect_result("destroy coherent instance", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
    expect_true("destroy destroys readback fence",
                created_readback_fences.size() == 1 && destroyed_fences().size() == 1 &&
                    destroyed_fences()[0] == created_readback_fences[0]);
    expect_true("destroy destroys staging resources",
                destroyed_buffers().size() == 1 && freed_memories().size() == 1 && unmapped_memories().size() == 1);
}

void test_range_need_read_non_coherent_invalidates() {
    TestState state;
    asagiri* instance = create_instance(state, 0u);
    if (instance == nullptr) { return; }
    const std::vector<uint8_t> source = make_pattern(kRangeSize, 4);
    expect_result("seed non-coherent device range",
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress, kRangeSize, 31, kFenceB,
                                                      kDeviceBufferA, 0),
                  ASAGIRI_RESULT_OK);
    reset_loader();
    set_device_buffer(kDeviceBufferA, source);
    state.host_buffer.assign(kRangeSize, 0);
    asagiri_range read_range = make_range(kBaseAddress, kRangeSize);
    expect_result("non-coherent readback", asagiri_range_need_read(instance, &read_range), ASAGIRI_RESULT_OK);
    expect_true("non-coherent readback copies exact bytes", bytes_equal(state.host_buffer.data(), source, 0, kRangeSize));
    const std::vector<RecordedMemoryRange> invalidates = recorded_invalidates();
    const std::vector<RecordedMemoryAllocate> allocations = allocated_memories();
    expect_true("non-coherent invalidates once", invalidates.size() == 1 && allocations.size() == 1);
    if (invalidates.size() == 1 && allocations.size() == 1) {
        expect_true("invalidate memory is staging memory", invalidates[0].memory == allocations[0].memory);
        expect_true("invalidate offset is 0", invalidates[0].offset == 0);
        expect_true("invalidate size is VK_WHOLE_SIZE", invalidates[0].size == VK_WHOLE_SIZE);
    }
    expect_result("destroy non-coherent instance", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
}

void test_batched_readback(size_t count) {
    TestState state;
    asagiri* instance = create_instance(state, 0u);
    if (!instance) { return; }
    reset_loader();
    state.mapped_by_address = true;
    std::vector<uint8_t> expected;
    std::vector<uint8_t> sources[4];
    for (size_t i = 0; i < count; ++i) {
        const auto buffer = i % 4;
        const size_t length = count == 128 ? size_t{16} << (i % 13) : 2688;
        auto bytes = make_pattern(length, uint8_t(i + i / 256));
        auto& source = sources[buffer];
        const auto offset = source.size();
        source.insert(source.end(), bytes.begin(), bytes.end());
        expect_result("seed disjoint range",
                      asagiri_test_range_mark_gpu_written(instance, kBaseAddress + expected.size(), length,
                                                          i + 1, 0, kDeviceBufferA + buffer, offset),
                      ASAGIRI_RESULT_OK);
        expected.insert(expected.end(), bytes.begin(), bytes.end());
        expected.resize(expected.size() + 16, 0xee);
    }
    for (size_t i = 0; i < 4; ++i) { set_device_buffer(kDeviceBufferA + i, std::move(sources[i])); }
    state.host_buffer.assign(expected.size(), 0xee);
    const auto all = make_range(ASAGIRI_RANGE_ALL_ADDRESS, ASAGIRI_RANGE_ALL_LENGTH);
    expect_result("read disjoint ranges", asagiri_range_need_read(instance, &all), ASAGIRI_RESULT_OK);
    expect_true("one submission and one wait", state.submits.size() == 1 && waited_fences().size() == 1);
    expect_true("one command per source", g_loader_state.copy_commands == 4 && recorded_copies().size() == count);
    expect_true("one barrier pair and invalidate", recorded_barriers().size() == 2 && recorded_invalidates().size() == 1);
    expect_true("exact bytes including gaps", state.host_buffer == expected);
    expect_result("repeat read", asagiri_range_need_read(instance, &all), ASAGIRI_RESULT_OK);
    expect_true("all completed entries clean", state.finds.size() == count);
    expect_result("destroy batched reader", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
}

void test_split_runs() {
    TestState state;
    state.split_runs = true;
    state.host_buffer.resize(3 * 4096);
    asagiri* instance = create_instance(state, 0u);
    if (!instance) { return; }
    reset_loader();
    auto source = make_pattern(3 * 4096, 7);
    std::fill_n(source.begin(), 4096, 0x55);
    set_device_buffer(kDeviceBufferA, source);
    expect_result("seed split runs", asagiri_test_range_mark_gpu_written(instance, kBaseAddress, source.size(),
                  70, kFenceA, kDeviceBufferA, 0), ASAGIRI_RESULT_OK);
    const auto range = make_range(kBaseAddress, source.size());
    expect_result("read split runs", asagiri_range_need_read(instance, &range), ASAGIRI_RESULT_OK);
    auto entries = read_entries(instance);
    expect_true("unmapped page remains GPU written", entries.size() == 3 &&
                entries[1].state == uint32_t(RangeState::GPU_WRITTEN) && entries[1].device_offset == 4096);
    expect_true("one batched submission", state.submits.size() == 1 && recorded_invalidates().size() == 1);
    expect_true("discontiguous mapped pages", bytes_equal(state.host_buffer.data(), source, 8192, 4096) &&
                bytes_equal(state.host_buffer.data() + 4096, source, 0, 4096));
    state.split_runs = false;
    state.mapped_by_address = true;
    expect_result("retry mapped hole", asagiri_range_need_read(instance, &range), ASAGIRI_RESULT_OK);
    expect_true("only missing page retried", state.submits.size() == 2 && state.finds.size() == 1 &&
                state.finds[0].address == kBaseAddress + 4096 && state.finds[0].length == 4096 &&
                bytes_equal(state.host_buffer.data() + 4096, source, 4096, 4096));
    expect_result("destroy split reader", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
}

void test_two_chunk_readback(bool interrupt) {
    constexpr size_t mib = 1024 * 1024;
    constexpr size_t first = 8 * mib, second = 12 * mib;
    TestState state;
    asagiri* instance = create_instance(state, 0u);
    if (!instance) { return; }
    reset_loader();
    state.mapped_by_address = true;
    state.host_buffer.assign(first + second, 0xee);
    auto expected = make_pattern(first + second, 43);
    std::fill(expected.begin() + kDesignReadbackChunkBytes, expected.end(), 0x71);
    set_device_buffer(kDeviceBufferA, expected);
    expect_result("first range", asagiri_test_range_mark_gpu_written(instance, kBaseAddress, first, 1, 0,
                                                                     kDeviceBufferA, 0), ASAGIRI_RESULT_OK);
    expect_result("split range", asagiri_test_range_mark_gpu_written(instance, kBaseAddress + first, second, 2, 0,
                                                                     kDeviceBufferA, first), ASAGIRI_RESULT_OK);
    const auto all = make_range(ASAGIRI_RANGE_ALL_ADDRESS, ASAGIRI_RANGE_ALL_LENGTH);
    state.fail_submit = interrupt ? 2 : 0;
    expect_result("20 MiB read", asagiri_range_need_read(instance, &all),
                  interrupt ? ASAGIRI_RESULT_UNSUPPORTED : ASAGIRI_RESULT_OK);
    const auto copies = recorded_copies();
    expect_true("pack first chunk before splitting", copies.size() == 3 && copies[1].destination_offset == first &&
                copies[1].size == 8 * mib && copies[2].size == 4 * mib && copies[2].destination_offset == 0);
    expect_true("two submits and barrier pairs", state.submits.size() == 2 && recorded_barriers().size() == 4);
    if (interrupt) {
        const auto entries = read_entries(instance);
        expect_true("only whole entries retire", entries.size() == 2 && entries[0].state == uint32_t(RangeState::CLEAN) &&
                    entries[1].state == uint32_t(RangeState::GPU_WRITTEN));
        expect_true("no failed bytes landed", state.host_buffer.back() == 0xee && waited_fences().size() == 1);
        expect_result("retry split range", asagiri_range_need_read(instance, &all), ASAGIRI_RESULT_OK);
        expect_true("retry only the split entry", state.finds.size() == 3 &&
                    state.finds.back().address == kBaseAddress + first && state.finds.back().length == second);
    }
    expect_true("one wait and invalidate per success", waited_fences().size() == 2 && recorded_invalidates().size() == 2);
    expect_true("exact 20 MiB readback", state.host_buffer == expected);
    expect_result("destroy chunked reader", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
}

void test_deferred_compaction() {
    constexpr uint64_t base = 0x8000, count = 200, bytes = 16;
    RangeTable table;
    for (bool publish : {false, true}) {
        table.clear();
        for (uint64_t i = 0; i < count; ++i) {
            table.mark_gpu_written(base + bytes * i, bytes, i + 1, 1, kDeviceBufferA, i * bytes);
        }
        for (uint64_t i = 0; i < count; ++i) {
            const auto address = base + bytes * ((i * 73) % count);
            table.invalidate(address, bytes);
            expect_true("immediate invalidation", !table.overlaps_gpu_written(address, bytes));
        }
        expect_true("no shifts during sweep", table.raw_entries().size() == count &&
                    !table.overlaps_gpu_written(base, count * bytes));
        if (publish) {
            RangeWrite next{base + count * bytes, bytes, 1, 0, kDeviceBufferA, 0, {}, 3};
            table.mark_gpu_written_batch(std::span(&next, 1));
            expect_true("publication folds invalidations", table.raw_entries().size() == 2 &&
                        table.matches_gpu_written(next.address, bytes, 1, 3));
        }
        const auto& entries = table.entries();
        expect_true("canonical invalidated range", entries.size() == (publish ? 2u : 1u) &&
                    entries.front().start == base && entries.front().end == base + count * bytes &&
                    entries.front().state == RangeState::INVALIDATED);
    }
}

void test_repeated_pending_writes() {
    RangeTable table;
    for (unsigned i = 0; i < 32; ++i) {
        table.mark_gpu_written(0x1000 + 16 * i, 16, i, 1, kDeviceBufferA, 16 * i);
    }
    const auto* storage = table.raw_entries().data();
    table.invalidate(0x1000, 16);
    const RangeWrite writes[] = {
        {0x11f0, 16, 4, 8, 0, 0, {}, 10},
        {0x1000, 16, 5, 9, 0, 0, {}, 11, 16, true, {7}},
        {0x11f0, 16, 6, 10, 0, 0, {}, 12, 16, true, {8}},
    };
    table.mark_gpu_written_batch(writes);
    const auto& e = table.entries();
    expect_true("replace exact writers in place", e.data() == storage && e.size() == 32 &&
                e.front().inline_data[0] == 7 && e.front().writer_serial == 11 &&
                e[1].device_buffer == kDeviceBufferA && e[1].device_offset == 16 &&
                !e.back().device_buffer && !e.back().device_offset && e.back().inline_immediate &&
                e.back().inline_data[0] == 8 && e.back().writer_serial == 12 && e.back().writer_fence == 10);
    // A late partial overlap needs the ordinary split sweep, even when
    // every earlier address matched an existing pending write.
    const RangeWrite overlap[] = {
        {0x1000, 16, 7, 11, 0, 0, {}, 13, 16, true, {1, 2, 3, 4, 5}},
        {0x1004, 4, 8, 12, 0, 0, {}, 14, 4, false, {9}},
    };
    table.mark_gpu_written_batch(overlap);
    const auto& pieces = table.entries();
    expect_true("overlap fallback preserves inline bytes and latest writer", pieces.size() == 34 &&
                pieces[0].end == 0x1004 && pieces[0].inline_len == 4 && pieces[0].inline_data[3] == 4 &&
                pieces[1].writer_serial == 14 && !pieces[1].inline_immediate && pieces[1].inline_data[0] == 9 &&
                pieces[2].start == 0x1008 && pieces[2].writer_serial == 13 && pieces[2].inline_len == 8);
}

void test_invalidation_gaps() {
    RangeTable table;
    const RangeWrite spans[] = {{100, 10, 1, 0, kDeviceBufferA, 0, {}, 1},
                                {120, 10, 1, 0, kDeviceBufferA, 20, {}, 1},
                                {140, 10, 1, 0, kDeviceBufferA, 40, {}, 1}};
    table.mark_gpu_written_batch(spans);
    table.invalidate(100, 30);
    table.invalidate(1, 99);
    table.invalidate(150, 8);
    table.invalidate(105, 20);
    const auto& v = table.entries();
    expect_true("no-op invalidations preserve gaps", v.size() == 3 &&
                v[0].start == 100 && v[0].end == 110 && v[0].state == RangeState::INVALIDATED &&
                v[1].start == 120 && v[1].end == 130 && v[1].state == RangeState::INVALIDATED &&
                v[2].start == 140 && v[2].end == 150 && v[2].state == RangeState::GPU_WRITTEN);
}

void test_readback_reconciliation() {
    RangeTable table;
    RangeWrite old{100, 100, 1, 0, kDeviceBufferA, 0, {}, 31};
    table.mark_gpu_written_batch(std::span(&old, 1));
    std::vector<RangeEntry> snapshot;
    table.query_gpu_written(110, 80, snapshot);
    table.invalidate(120, 10);
    RangeWrite newer{140, 10, 1, 0, kDeviceBufferA, 40, {}, 32};
    table.mark_gpu_written_batch(std::span(&newer, 1));
    table.mark_read_back(snapshot);
    const auto& entries = table.entries();
    expect_true("retain concurrent CPU and GPU replacements", entries.size() == 7 &&
                entries[0].state == RangeState::GPU_WRITTEN && entries[1].state == RangeState::CLEAN &&
                entries[2].state == RangeState::INVALIDATED && entries[3].state == RangeState::CLEAN &&
                entries[4].writer_serial == 32 && entries[5].state == RangeState::CLEAN &&
                entries[6].state == RangeState::GPU_WRITTEN && entries[6].device_offset == 90);
}

void test_range_need_read_chunked_copy() {
    constexpr uint64_t kLargeLength = kDesignReadbackChunkBytes + kSubLength;
    constexpr uint64_t kPayloadOffset = 64;
    TestState state;
    asagiri* instance = create_instance(state, 1u);
    if (instance == nullptr) { return; }
    const std::vector<uint8_t> source = make_pattern(static_cast<size_t>(kPayloadOffset + kLargeLength), 5);
    expect_result("seed chunked device range",
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress, kLargeLength, 32, kFenceA,
                                                      kDeviceBufferA, kPayloadOffset),
                  ASAGIRI_RESULT_OK);
    reset_loader();
    set_device_buffer(kDeviceBufferA, source);
    state.host_buffer.assign(static_cast<size_t>(kLargeLength), 0);
    asagiri_range read_range = make_range(kBaseAddress, kLargeLength);
    expect_result("chunked readback", asagiri_range_need_read(instance, &read_range), ASAGIRI_RESULT_OK);
    const std::vector<RecordedCopy> copies = recorded_copies();
    expect_true("chunked read makes two copies", copies.size() == 2);
    if (copies.size() == 2) {
        expect_true("first chunk size is 16 MiB", copies[0].size == kDesignReadbackChunkBytes);
        expect_true("first chunk source offset", copies[0].source_offset == kPayloadOffset);
        expect_true("first chunk destination offset is 0", copies[0].destination_offset == 0);
        expect_true("second chunk size is remaining bytes", copies[1].size == kSubLength);
        expect_true("second chunk source offset",
                    copies[1].source_offset == kPayloadOffset + kDesignReadbackChunkBytes);
        expect_true("second chunk destination offset is 0", copies[1].destination_offset == 0);
    }
    const std::vector<RecordedBufferCreate> created = created_buffers();
    expect_true("chunked read creates one staging buffer capped at 16 MiB",
                created.size() == 1 && created[0].size == kDesignReadbackChunkBytes);
    expect_true("chunked read makes two barrier pairs", recorded_barriers().size() == 4);
    expect_true("chunked read resets pool twice", command_pool_resets().size() == 2);
    expect_true("chunked read resets fence twice", reset_fences().size() == 2);
    expect_true("chunked read submits twice", state.submits.size() == 2);
    expect_true("chunked read copies exact bytes",
                bytes_equal(state.host_buffer.data(), source, kPayloadOffset, kLargeLength));
    expect_result("destroy chunked instance", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
}

void test_staging_memory_compatibility() {
    TestState state;
    asagiri* instance = create_instance(state, 0);
    if (!instance) { return; }
    const auto source = make_pattern(kRangeSize, 6);
    set_device_buffer(kDeviceBufferA, source);
    state.host_buffer.assign(kRangeSize, 0xFF);
    expect_result("seed noncoherent readback",
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress, kRangeSize, 33, kFenceA,
                                                     kDeviceBufferA, 0),
                  ASAGIRI_RESULT_OK);
    const auto range = make_range(kBaseAddress, kRangeSize);
    {
        std::lock_guard<std::mutex> lock(g_loader_state.mutex);
        g_loader_state.memory_type_bits = ~(1u << kHostMemoryTypeIndex);
    }
    expect_result("incompatible staging memory", asagiri_range_need_read(instance, &range),
                  ASAGIRI_RESULT_UNSUPPORTED);
    expect_true("no incompatible allocation", allocated_memories().empty() && destroyed_buffers().size() == 1 &&
                                               state.submits.empty());
    {
        std::lock_guard<std::mutex> lock(g_loader_state.mutex);
        g_loader_state.memory_type_bits = 1u << kHostMemoryTypeIndex;
        g_loader_state.invalidate_result = VK_ERROR_MEMORY_MAP_FAILED;
    }
    expect_result("invalidate failure", asagiri_range_need_read(instance, &range), ASAGIRI_RESULT_UNSUPPORTED);
    expect_true("failed invalidate keeps guest bytes", all_bytes_equal(state.host_buffer, 0xFF));
    expect_true("failed invalidate diagnosed",
                state.last_message.find("vkInvalidateMappedMemoryRanges") != std::string::npos);
    {
        std::lock_guard<std::mutex> lock(g_loader_state.mutex);
        g_loader_state.invalidate_result = VK_SUCCESS;
    }
    expect_result("retry after invalidate", asagiri_range_need_read(instance, &range), ASAGIRI_RESULT_OK);
    expect_true("retry returns device bytes", state.host_buffer == source);
    expect_result("destroy staging test", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
}

void test_range_need_read_staging_allocation_failure() {
    TestState state;
    asagiri* instance = create_instance(state, 1u);
    if (instance == nullptr) { return; }
    const std::vector<uint8_t> source = make_pattern(kRangeSize, 6);
    expect_result("seed allocation failure range",
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress, kRangeSize, 33, kFenceA,
                                                      kDeviceBufferA, 0),
                  ASAGIRI_RESULT_OK);
    reset_loader();
    set_device_buffer(kDeviceBufferA, source);
    state.host_buffer.assign(kRangeSize, 0xFF);
    set_allocate_memory_result(VK_ERROR_OUT_OF_DEVICE_MEMORY);
    asagiri_range read_range = make_range(kBaseAddress, kRangeSize);
    expect_result("staging allocation failure", asagiri_range_need_read(instance, &read_range),
                  ASAGIRI_RESULT_OUT_OF_MEMORY);
    expect_true("staging allocation failure logs one error", state.error_count == 1);
    expect_true("staging allocation failure log names the call",
                state.last_message.find("vkAllocateMemory") != std::string::npos &&
                    state.last_message.find("VkResult") != std::string::npos);
    expect_true("staging allocation failure submits nothing", state.submits.empty());
    expect_true("staging allocation failure leaves bytes unchanged", all_bytes_equal(state.host_buffer, 0xFF));
    std::vector<EntryView> entries = read_entries(instance);
    expect_true("staging allocation failure leaves entry GPU_WRITTEN", entries.size() == 1);
    if (entries.size() == 1) {
        expect_view_entry("staging allocation failure entry", entries[0], kBaseAddress, kBaseAddress + kRangeSize,
                          RangeState::GPU_WRITTEN, 33, kFenceA, kDeviceBufferA, 0);
    }
    expect_true("staging allocation failure frees partial buffer", destroyed_buffers().size() == 1);

    reset_loader();
    set_device_buffer(kDeviceBufferA, source);
    expect_result("readback after staging allocation failure", asagiri_range_need_read(instance, &read_range),
                  ASAGIRI_RESULT_OK);
    expect_true("retry after allocation failure copies exact bytes",
                bytes_equal(state.host_buffer.data(), source, 0, kRangeSize));
    entries = read_entries(instance);
    expect_true("retry marks entry CLEAN", entries.size() == 1 &&
                                               entries[0].state == static_cast<uint32_t>(RangeState::CLEAN));
    expect_result("destroy allocation failure instance", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
}

void test_range_need_read_map_memory_failure() {
    TestState state;
    asagiri* instance = create_instance(state, 1u);
    if (instance == nullptr) { return; }
    const std::vector<uint8_t> source = make_pattern(kRangeSize, 7);
    expect_result("seed map failure range",
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress, kRangeSize, 34, kFenceA,
                                                      kDeviceBufferA, 0),
                  ASAGIRI_RESULT_OK);
    reset_loader();
    set_device_buffer(kDeviceBufferA, source);
    state.host_buffer.assign(kRangeSize, 0xEE);
    set_map_memory_result(VK_ERROR_OUT_OF_HOST_MEMORY);
    asagiri_range read_range = make_range(kBaseAddress, kRangeSize);
    expect_result("staging map failure", asagiri_range_need_read(instance, &read_range),
                  ASAGIRI_RESULT_OUT_OF_MEMORY);
    expect_true("staging map failure logs one error",
                state.error_count == 1 && state.last_message.find("vkMapMemory") != std::string::npos);
    expect_true("staging map failure leaves bytes unchanged", all_bytes_equal(state.host_buffer, 0xEE));
    const std::vector<EntryView> entries = read_entries(instance);
    expect_true("staging map failure leaves entry GPU_WRITTEN",
                entries.size() == 1 && entries[0].state == static_cast<uint32_t>(RangeState::GPU_WRITTEN));
    expect_result("destroy map failure instance", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
}

void test_range_need_read_create_buffer_failure() {
    TestState state;
    asagiri* instance = create_instance(state, 1u);
    if (instance == nullptr) { return; }
    const std::vector<uint8_t> source = make_pattern(kRangeSize, 11);
    expect_result("seed create buffer failure range",
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress, kRangeSize, 39, kFenceA,
                                                      kDeviceBufferA, 0),
                  ASAGIRI_RESULT_OK);
    reset_loader();
    set_device_buffer(kDeviceBufferA, source);
    state.host_buffer.assign(kRangeSize, 0xDD);
    set_create_buffer_result(VK_ERROR_OUT_OF_DEVICE_MEMORY);
    asagiri_range read_range = make_range(kBaseAddress, kRangeSize);
    expect_result("staging create buffer failure", asagiri_range_need_read(instance, &read_range),
                  ASAGIRI_RESULT_OUT_OF_MEMORY);
    expect_true("staging create buffer failure logs one error",
                state.error_count == 1 &&
                    state.last_message.find("asagiri_range_need_read: vkCreateBuffer failed") != std::string::npos);
    const std::string expected_vk_result =
        "VkResult " + std::to_string(static_cast<int>(VK_ERROR_OUT_OF_DEVICE_MEMORY));
    expect_true("staging create buffer failure logs VkResult",
                state.last_message.find(expected_vk_result) != std::string::npos);
    expect_true("staging create buffer failure creates no staging buffer", created_buffers().empty());
    expect_true("staging create buffer failure allocates no memory", allocated_memories().empty());
    expect_true("staging create buffer failure submits nothing", state.submits.empty());
    expect_true("staging create buffer failure leaves bytes unchanged", all_bytes_equal(state.host_buffer, 0xDD));
    const std::vector<EntryView> entries = read_entries(instance);
    expect_true("staging create buffer failure leaves entry GPU_WRITTEN", entries.size() == 1);
    if (entries.size() == 1) {
        expect_view_entry("staging create buffer failure entry", entries[0], kBaseAddress, kBaseAddress + kRangeSize,
                          RangeState::GPU_WRITTEN, 39, kFenceA, kDeviceBufferA, 0);
    }
    expect_result("destroy create buffer failure instance", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
}

void test_range_need_read_submit_failure() {
    TestState state;
    asagiri* instance = create_instance(state, 1u);
    if (instance == nullptr) { return; }
    const std::vector<uint8_t> source = make_pattern(kRangeSize, 8);
    expect_result("seed submit failure range",
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress, kRangeSize, 35, kFenceA,
                                                      kDeviceBufferA, 0),
                  ASAGIRI_RESULT_OK);
    reset_loader();
    set_device_buffer(kDeviceBufferA, source);
    state.host_buffer.assign(kRangeSize, 0xAA);
    state.submit_result = ASAGIRI_RESULT_UNSUPPORTED;
    asagiri_range read_range = make_range(kBaseAddress, kRangeSize);
    expect_result("submit_readback failure", asagiri_range_need_read(instance, &read_range),
                  ASAGIRI_RESULT_UNSUPPORTED);
    expect_true("submit_readback failure calls callback once", state.submits.size() == 1);
    expect_true("submit_readback failure logs one error",
                state.error_count == 1 && state.last_message.find("submit_readback") != std::string::npos);
    expect_true("submit_readback failure leaves bytes unchanged", all_bytes_equal(state.host_buffer, 0xAA));
    expect_true("submit_readback failure does not wait on readback fence", waited_fences().size() == 1);
    expect_true("submit_readback failure does not invalidate", recorded_invalidates().empty());
    const std::vector<EntryView> entries = read_entries(instance);
    expect_true("submit_readback failure leaves entry GPU_WRITTEN", entries.size() == 1);
    if (entries.size() == 1) {
        expect_view_entry("submit_readback failure entry", entries[0], kBaseAddress, kBaseAddress + kRangeSize,
                          RangeState::GPU_WRITTEN, 35, kFenceA, kDeviceBufferA, 0);
    }
    state.submit_result = ASAGIRI_RESULT_OK;
    expect_result("destroy submit failure instance", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
}

void test_range_need_read_begin_command_buffer_failure() {
    TestState state;
    asagiri* instance = create_instance(state, 1u);
    if (instance == nullptr) { return; }
    const std::vector<uint8_t> source = make_pattern(kRangeSize, 9);
    expect_result("seed begin failure range",
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress, kRangeSize, 36, kFenceA,
                                                      kDeviceBufferA, 0),
                  ASAGIRI_RESULT_OK);
    reset_loader();
    set_device_buffer(kDeviceBufferA, source);
    state.host_buffer.assign(kRangeSize, 0xCC);
    set_begin_result(VK_ERROR_DEVICE_LOST);
    asagiri_range read_range = make_range(kBaseAddress, kRangeSize);
    expect_result("vkBeginCommandBuffer failure", asagiri_range_need_read(instance, &read_range),
                  ASAGIRI_RESULT_UNSUPPORTED);
    expect_true("vkBeginCommandBuffer failure logs one error",
                state.error_count == 1 && state.last_message.find("vkBeginCommandBuffer") != std::string::npos);
    expect_true("vkBeginCommandBuffer failure submits nothing", state.submits.empty());
    expect_true("vkBeginCommandBuffer failure records no copy", recorded_copies().empty());
    expect_true("vkBeginCommandBuffer failure leaves bytes unchanged", all_bytes_equal(state.host_buffer, 0xCC));
    const std::vector<EntryView> entries = read_entries(instance);
    expect_true("vkBeginCommandBuffer failure leaves entry GPU_WRITTEN",
                entries.size() == 1 && entries[0].state == static_cast<uint32_t>(RangeState::GPU_WRITTEN));
    expect_result("destroy begin failure instance", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
}

void test_range_need_read_null_device_buffer_skips_copy() {
    TestState state;
    asagiri* instance = create_instance(state, 1u);
    if (instance == nullptr) { return; }
    expect_result("seed null device buffer range",
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress, kRangeSize, 37, kFenceA, 0, 0),
                  ASAGIRI_RESULT_OK);
    reset_loader();
    state.host_buffer.assign(kRangeSize, 0x5A);
    asagiri_range read_range = make_range(kBaseAddress, kRangeSize);
    expect_result("null device buffer read", asagiri_range_need_read(instance, &read_range), ASAGIRI_RESULT_OK);
    expect_true("null device buffer makes no copy", recorded_copies().empty());
    expect_true("null device buffer creates no staging buffer", created_buffers().empty());
    expect_true("null device buffer allocates no memory", allocated_memories().empty());
    expect_true("null device buffer submits nothing", state.submits.empty());
    expect_true("null device buffer resets no command pool", command_pool_resets().empty());
    expect_true("null device buffer invalidates nothing", recorded_invalidates().empty());
    expect_true("null device buffer leaves bytes unchanged", all_bytes_equal(state.host_buffer, 0x5A));
    const std::vector<asagiri_vulkan_handle> fence_waits = waited_fences();
    expect_true("null device buffer waits writer fence only", fence_waits.size() == 1 && fence_waits[0] == kFenceA);
    const std::vector<EntryView> entries = read_entries(instance);
    expect_true("null device buffer marks entry CLEAN", entries.size() == 1 &&
                                                           entries[0].state == static_cast<uint32_t>(RangeState::CLEAN));
    expect_result("destroy null device buffer instance", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
}

void test_range_need_read_flush_all_copies_device_buffer() {
    TestState state;
    asagiri* instance = create_instance(state, 1u);
    if (instance == nullptr) { return; }
    const std::vector<uint8_t> source = make_pattern(kRangeSize, 10);
    expect_result("seed flush-all device range",
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress, kRangeSize, 38, kFenceB,
                                                      kDeviceBufferA, 0),
                  ASAGIRI_RESULT_OK);
    reset_loader();
    set_device_buffer(kDeviceBufferA, source);
    state.host_buffer.assign(kRangeSize, 0);
    asagiri_range all = make_range(ASAGIRI_RANGE_ALL_ADDRESS, ASAGIRI_RANGE_ALL_LENGTH);
    expect_result("flush-all device readback", asagiri_range_need_read(instance, &all), ASAGIRI_RESULT_OK);
    const std::vector<RecordedCopy> copies = recorded_copies();
    expect_true("flush-all makes one device copy",
                copies.size() == 1 && copies[0].source == kDeviceBufferA && copies[0].size == kRangeSize);
    expect_true("flush-all calls submit_readback", state.submits.size() == 1);
    expect_true("flush-all copies exact bytes", bytes_equal(state.host_buffer.data(), source, 0, kRangeSize));
    const std::vector<EntryView> entries = read_entries(instance);
    expect_true("flush-all marks device entry CLEAN",
                entries.size() == 1 && entries[0].state == static_cast<uint32_t>(RangeState::CLEAN));
    expect_result("destroy flush-all device instance", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
}

} // namespace

VulkanLoader::~VulkanLoader() {}

bool VulkanLoader::loadLibrary(std::string&) { return true; }

bool VulkanLoader::loadDevice(VkDevice, std::string&) {
    createCommandPool = fake_create_command_pool;
    destroyCommandPool = fake_destroy_command_pool;
    allocateCommandBuffers = fake_allocate_command_buffers;
    freeCommandBuffers = fake_free_command_buffers;
    beginCommandBuffer = fake_begin_command_buffer;
    endCommandBuffer = fake_end_command_buffer;
    commands.set_viewport = fake_set_viewport;
    waitForFences = fake_wait_for_fences;
    resetCommandPool = fake_reset_command_pool;
    createBuffer = fake_create_buffer;
    destroyBuffer = fake_destroy_buffer;
    getBufferMemoryRequirements = fake_get_buffer_memory_requirements;
    allocateMemory = fake_allocate_memory;
    freeMemory = fake_free_memory;
    bindBufferMemory = fake_bind_buffer_memory;
    mapMemory = fake_map_memory;
    unmapMemory = fake_unmap_memory;
    invalidateMappedMemoryRanges = fake_invalidate_mapped_memory_ranges;
    cmdCopyBuffer = fake_cmd_copy_buffer;
    cmdPipelineBarrier = fake_cmd_pipeline_barrier;
    createFence = fake_create_fence;
    destroyFence = fake_destroy_fence;
    resetFences = fake_reset_fences;
    return true;
}

int main() {
    test_deferred_compaction();
    test_repeated_pending_writes();
    test_invalidation_gaps();
    test_interface_contract();
    test_submission_snapshots();
    test_clear_writer_fence();
    test_fence_retirement(VK_SUCCESS);
    test_fence_retirement(VK_ERROR_DEVICE_LOST);
    test_failed_command_buffers(true);
    test_failed_command_buffers(false);
    test_local_updates();
    test_range_differential();
    test_range_table_split_and_merge();
    test_range_table_read_back_guard();
    test_public_range_rejects_invalid_arguments();
    test_range_need_write_invalidates_covered_subrange();
    test_range_need_read_calls_memory_find_on_caller_thread();
    test_range_need_read_partial_range_splits_table();
    test_range_need_read_null_memory_find();
    test_range_need_read_flush_all_sentinel();
    test_range_need_write_flush_all_sentinel();
    test_range_need_read_wait_failure_keeps_range();
    test_concurrent_range_calls();
    test_range_table_device_buffer_metadata();
    test_range_need_read_device_buffer_coherent();
    test_range_need_read_non_coherent_invalidates();
    test_split_runs();
    test_batched_readback(128);
    test_batched_readback(1072);
    test_two_chunk_readback(false);
    test_two_chunk_readback(true);
    test_readback_reconciliation();
    test_range_need_read_chunked_copy();
    test_staging_memory_compatibility();
    test_range_need_read_staging_allocation_failure();
    test_range_need_read_map_memory_failure();
    test_range_need_read_create_buffer_failure();
    test_range_need_read_submit_failure();
    test_range_need_read_begin_command_buffer_failure();
    test_range_need_read_null_device_buffer_skips_copy();
    test_range_need_read_flush_all_copies_device_buffer();
    return failures == 0 ? 0 : 1;
}
