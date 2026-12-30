// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "asagiri/asagiri.h"
#include "op_decode.h"
#include "range_table.h"
#include "vulkan_loader.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

extern "C" const char* asagiri_validate_range(const asagiri_range* range);
extern "C" asagiri_result asagiri_test_range_mark_gpu_written(asagiri* instance, uint64_t address, uint64_t length,
                                                             uint64_t writer_sync_token,
                                                             asagiri_vulkan_handle device_buffer = 0,
                                                             uint64_t device_offset = 0);
extern "C" size_t asagiri_test_range_count(asagiri* instance);
extern "C" bool asagiri_test_range_get(asagiri* instance, size_t index, uint64_t* start, uint64_t* end,
                                       uint32_t* state, uint64_t* writer_sync_token,
                                       asagiri_vulkan_handle* device_buffer, uint64_t* device_offset);

namespace {

constexpr uint64_t kBaseAddress = 0x100000;
constexpr uint64_t kRangeSize = 2048;
constexpr uint64_t kSubOffset = 256;
constexpr uint64_t kSubLength = 256;
constexpr uint64_t kHalfRange = kRangeSize / 2;
constexpr asagiri_vulkan_handle kFenceA = 0x101;
constexpr int kWaitTimeoutSeconds = 30;
constexpr uint32_t kHostMemoryTypeIndex = 7;
constexpr uint64_t kDesignReadbackChunkBytes = 16ull * 1024ull * 1024ull;
constexpr asagiri_vulkan_handle kDeviceBufferA = 0x9001;
constexpr uint64_t kDeviceOffset = 4096;
constexpr uint64_t kMultiRunPageBytes = 4096;
constexpr uint64_t kMultiRunLength = 3 * kMultiRunPageBytes;
constexpr uint64_t kTargetPoolObject = 0x300000;
constexpr uint32_t kTargetPoolGeneration = 3;
constexpr uint64_t kTargetPoolGpuAddress = 0x4000000;
constexpr uint64_t kTargetPoolOffset = 0x1000;
constexpr uint64_t kTargetStorageSize = 0x2000;
constexpr uint64_t kTargetTextureObject = 0x200000;
constexpr uint32_t kTargetTextureGeneration = 1;
constexpr uint64_t kStorageBufferAddress = 0x5000000;
constexpr uint64_t kStorageBufferSize = 0x4000;
constexpr uint64_t kUniformBufferAddress = 0x6000000;
constexpr uint64_t kUniformBufferSize = 0x1000;
constexpr int kProbeTimeoutSeconds = 5;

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
    std::vector<asagiri_vulkan_handle> waited_fences;
    bool block_waits = false;
    bool wait_entered = false;
    bool release_wait = false;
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
    uint64_t next_pool = 1;
    uint64_t next_command_buffer = 1;
    uint64_t next_fence = 1;
    uint64_t next_buffer = 1;
    uint64_t next_memory = 1;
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

void VKAPI_CALL fake_free_command_buffers(VkDevice, VkCommandPool, uint32_t, const VkCommandBuffer*) {}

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

VkResult VKAPI_CALL fake_wait_for_fences(VkDevice, uint32_t fence_count, const VkFence* fences, VkBool32, uint64_t) {
    std::unique_lock<std::mutex> lock(g_loader_state.mutex);
    if (fences != nullptr) {
        for (uint32_t i = 0; i < fence_count; ++i) {
            g_loader_state.waited_fences.push_back(handle_to_u64(fences[i]));
        }
    }
    if (g_loader_state.block_waits) {
        g_loader_state.wait_entered = true;
        g_loader_state.wait_cv.notify_all();
        g_loader_state.wait_cv.wait(lock, [] { return g_loader_state.release_wait; });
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
    out_requirements->memoryTypeBits = 0xFFFFFFFFu;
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
    g_loader_state.waited_fences.clear();
    g_loader_state.block_waits = false;
    g_loader_state.wait_entered = false;
    g_loader_state.release_wait = false;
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

void set_wait_blocked(bool blocked) {
    std::lock_guard<std::mutex> lock(g_loader_state.mutex);
    g_loader_state.block_waits = blocked;
    g_loader_state.wait_entered = false;
    g_loader_state.release_wait = false;
}

bool wait_for_fence_wait_entered() {
    std::unique_lock<std::mutex> lock(g_loader_state.mutex);
    return g_loader_state.wait_cv.wait_for(lock, std::chrono::seconds(kWaitTimeoutSeconds),
                                           [] { return g_loader_state.wait_entered; });
}

void release_fence_wait() {
    std::lock_guard<std::mutex> lock(g_loader_state.mutex);
    g_loader_state.block_waits = false;
    g_loader_state.release_wait = true;
    g_loader_state.wait_cv.notify_all();
}

void set_wait_result(VkResult result) {
    std::lock_guard<std::mutex> lock(g_loader_state.mutex);
    g_loader_state.wait_result = result;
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

struct MockTexture {
    uint64_t address = 0;
    uint64_t generation = 0;
    asagiri_texture_desc desc{};
};

struct MockPool {
    uint64_t address = 0;
    uint64_t generation = 0;
    asagiri_pool_desc desc{};
};

struct RangeWrittenCall {
    uint64_t address = 0;
    uint64_t length = 0;
    std::thread::id thread;
    bool saw_marked = false;
    uint64_t saw_token = 0;
};

struct ProbeResult {
    std::mutex mutex;
    std::condition_variable cv;
    bool done = false;
    bool marked = false;
    uint64_t writer_token = 0;
};

struct TestState {
    std::mutex mutex;
    std::condition_variable cv;
    int log_count = 0;
    int warning_count = 0;
    int error_count = 0;
    std::string last_message;
    std::vector<MemoryFindCall> finds;
    std::vector<uint64_t> ready_tokens;
    std::vector<uint64_t> done_tokens;
    bool block_done = false;
    bool done_entered = false;
    bool release_done = false;
    bool find_null = false;
    bool split_run = false;
    uint64_t split_base = 0;
    bool hole_run = false;
    uint64_t hole_start = 0;
    uint64_t hole_end = 0;
    std::vector<uint8_t> host_buffer = std::vector<uint8_t>(kRangeSize);
    asagiri_result submit_result = ASAGIRI_RESULT_OK;
    std::vector<RecordedSubmit> submits;
    asagiri* instance = nullptr;
    std::vector<MockTexture> textures;
    std::vector<MockPool> pools;
    std::vector<RangeWrittenCall> written;
    std::vector<std::thread> probe_threads;
};

void* on_memory_find(void* user_data, uint64_t address, uint64_t length) {
    TestState* state = static_cast<TestState*>(user_data);
    std::lock_guard<std::mutex> lock(state->mutex);
    MemoryFindCall call;
    call.address = address;
    call.length = length;
    call.thread = std::this_thread::get_id();
    state->finds.push_back(call);
    if (state->find_null) { return nullptr; }
    return state->host_buffer.data();
}

void* on_memory_find_run(void* user_data, uint64_t address, uint64_t max_length, uint64_t* out_length) {
    TestState* state = static_cast<TestState*>(user_data);
    if (out_length == nullptr) { return nullptr; }
    *out_length = 0;
    std::lock_guard<std::mutex> lock(state->mutex);
    MemoryFindCall call;
    call.address = address;
    call.length = max_length;
    call.thread = std::this_thread::get_id();
    state->finds.push_back(call);
    if (state->find_null) { return nullptr; }
    if (state->hole_run) {
        if (address < state->hole_end && address + max_length > state->hole_start) {
            if (address >= state->hole_start) { return nullptr; }
            max_length = state->hole_start - address;
        }
        const uint64_t offset = address - state->split_base;
        if (offset > state->host_buffer.size() || max_length > state->host_buffer.size() - offset) {
            return nullptr;
        }
        *out_length = max_length;
        return state->host_buffer.data() + offset;
    }
    if (!state->split_run) {
        *out_length = max_length;
        return state->host_buffer.data();
    }
    const uint64_t offset = address - state->split_base;
    uint64_t run_end = 0;
    if (offset < kMultiRunPageBytes) {
        run_end = kMultiRunPageBytes;
    } else if (offset < 2 * kMultiRunPageBytes) {
        return nullptr;
    } else if (offset < kMultiRunLength) {
        run_end = kMultiRunLength;
    } else {
        return nullptr;
    }
    uint64_t run_len = run_end - offset;
    if (run_len > max_length) { run_len = max_length; }
    if (offset > state->host_buffer.size() || run_len > state->host_buffer.size() - offset) { return nullptr; }
    *out_length = run_len;
    return state->host_buffer.data() + offset;
}

bool on_object_find(void* user_data, uint64_t address, uint64_t generation, asagiri_object_desc* out_desc) {
    TestState* state = static_cast<TestState*>(user_data);
    if (out_desc == nullptr) { return false; }
    std::lock_guard<std::mutex> lock(state->mutex);
    for (MockTexture& texture : state->textures) {
        if (texture.address == address && texture.generation == generation) {
            out_desc->size = sizeof(*out_desc);
            out_desc->version = ASAGIRI_INTERFACE_VERSION;
            out_desc->kind = ASAGIRI_OBJECT_TEXTURE;
            out_desc->data = &texture.desc;
            out_desc->data_size = sizeof(texture.desc);
            return true;
        }
    }
    for (MockPool& pool : state->pools) {
        if (pool.address == address && pool.generation == generation) {
            out_desc->size = sizeof(*out_desc);
            out_desc->version = ASAGIRI_INTERFACE_VERSION;
            out_desc->kind = ASAGIRI_OBJECT_POOL;
            out_desc->data = &pool.desc;
            out_desc->data_size = sizeof(pool.desc);
            return true;
        }
    }
    return false;
}

asagiri_result dummy_shader_get(void*, uint64_t, uint64_t, uint32_t, asagiri_shader*) {
    return ASAGIRI_RESULT_UNSUPPORTED;
}

void on_submission_done(void* user_data, uint64_t sync_token) {
    TestState* state = static_cast<TestState*>(user_data);
    std::unique_lock<std::mutex> lock(state->mutex);
    if (state->block_done) {
        state->done_entered = true;
        state->cv.notify_all();
        state->cv.wait(lock, [state] { return state->release_done; });
    }
    state->done_tokens.push_back(sync_token);
    state->cv.notify_all();
}

void on_command_buffers_ready(void* user_data, uint64_t sync_token, const asagiri_vulkan_handle*, uint32_t) {
    TestState* state = static_cast<TestState*>(user_data);
    std::lock_guard<std::mutex> lock(state->mutex);
    state->ready_tokens.push_back(sync_token);
    state->cv.notify_all();
}

bool wait_for_done_token(TestState& state, uint64_t token) {
    std::unique_lock<std::mutex> lock(state.mutex);
    return state.cv.wait_for(lock, std::chrono::seconds(kWaitTimeoutSeconds),
                             [&state, token] {
                                 return std::find(state.done_tokens.begin(), state.done_tokens.end(), token) !=
                                        state.done_tokens.end();
                             });
}

void dummy_frame_done(void*, uint64_t) {}

void dummy_effect_point(void*, const char*, asagiri_vulkan_handle, const asagiri_target*, uint32_t) {}

asagiri_result on_submit_readback(void* user_data, asagiri_vulkan_handle command_buffer,
                                  asagiri_vulkan_handle fence) {
    TestState* state = static_cast<TestState*>(user_data);
    std::lock_guard<std::mutex> lock(state->mutex);
    RecordedSubmit submit;
    submit.command_buffer = command_buffer;
    submit.fence = fence;
    submit.thread = std::this_thread::get_id();
    state->submits.push_back(submit);
    return state->submit_result;
}

void on_range_gpu_written(void* user_data, uint64_t address, uint64_t length) {
    TestState* state = static_cast<TestState*>(user_data);
    asagiri* instance = state->instance;
    RangeWrittenCall call;
    call.address = address;
    call.length = length;
    call.thread = std::this_thread::get_id();
    std::shared_ptr<ProbeResult> probe = std::make_shared<ProbeResult>();
    std::thread probe_thread([instance, address, length, probe] {
        bool found = false;
        uint64_t token = 0;
        const size_t count = asagiri_test_range_count(instance);
        for (size_t i = 0; i < count; ++i) {
            uint64_t start = 0;
            uint64_t end = 0;
            uint32_t state_value = 0;
            uint64_t writer_token = 0;
            asagiri_vulkan_handle device_buffer = 0;
            uint64_t device_offset = 0;
            if (asagiri_test_range_get(instance, i, &start, &end, &state_value, &writer_token,
                                       &device_buffer, &device_offset) &&
                start == address && end == address + length &&
                state_value == static_cast<uint32_t>(RangeState::GPU_WRITTEN)) {
                found = true;
                token = writer_token;
                break;
            }
        }
        std::lock_guard<std::mutex> lock(probe->mutex);
        probe->marked = found;
        probe->writer_token = token;
        probe->done = true;
        probe->cv.notify_all();
    });
    bool probe_done = false;
    {
        std::unique_lock<std::mutex> lock(probe->mutex);
        probe_done = probe->cv.wait_for(lock, std::chrono::seconds(kProbeTimeoutSeconds),
                                        [&probe] { return probe->done; });
        call.saw_marked = probe_done && probe->marked;
        call.saw_token = probe->writer_token;
    }
    {
        std::lock_guard<std::mutex> lock(state->mutex);
        state->written.push_back(call);
        state->probe_threads.push_back(std::move(probe_thread));
    }
}

void on_log(void* user_data, asagiri_log_level level, const char* message) {
    TestState* state = static_cast<TestState*>(user_data);
    std::lock_guard<std::mutex> lock(state->mutex);
    state->log_count++;
    if (level == ASAGIRI_LOG_WARNING) { state->warning_count++; }
    if (level == ASAGIRI_LOG_ERROR) { state->error_count++; }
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
    info.callbacks.memory_find_run = on_memory_find_run;
    info.callbacks.object_find = on_object_find;
    info.callbacks.shader_get = dummy_shader_get;
    info.callbacks.submission_done = on_submission_done;
    info.callbacks.frame_done = dummy_frame_done;
    info.callbacks.effect_point = dummy_effect_point;
    info.callbacks.log = on_log;
    info.callbacks.command_buffers_ready = on_command_buffers_ready;
    info.callbacks.submit_readback = on_submit_readback;
    info.callbacks.range_gpu_written = on_range_gpu_written;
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

struct TestSubmission {
    std::vector<uint8_t> bytes;
    asagiri_command_list list{};
    asagiri_submission submission{};
};

void init_test_submission(TestSubmission& out, uint64_t sync_token, asagiri_vulkan_handle completion_fence,
                          const std::vector<uint8_t>& bytes = {}) {
    out.bytes = bytes;
    out.list.size = sizeof(out.list);
    out.list.version = ASAGIRI_INTERFACE_VERSION;
    out.list.data = out.bytes.empty() ? nullptr : out.bytes.data();
    out.list.length = out.bytes.size();
    out.submission.size = sizeof(out.submission);
    out.submission.version = ASAGIRI_INTERFACE_VERSION;
    out.submission.command_lists = &out.list;
    out.submission.command_list_count = 1;
    out.submission.sync_token = sync_token;
    out.submission.frame_number = 0;
    out.submission.completion_fence = completion_fence;
    out.submission.is_frame_last = 0;
}

asagiri* create_instance(TestState& state, uint32_t host_memory_coherent = 1u) {
    reset_loader();
    asagiri_create_info info = make_create_info(&state);
    info.host_memory_type_index = kHostMemoryTypeIndex;
    info.host_memory_coherent = host_memory_coherent;
    asagiri* instance = nullptr;
    expect_result("create(valid)", asagiri_create(&info, &instance), ASAGIRI_RESULT_OK);
    expect_true("create(valid) sets instance", instance != nullptr);
    state.instance = instance;
    return instance;
}

void expect_fields(const char* what, uint64_t got_start, uint64_t got_end, uint32_t got_state, uint64_t got_token,
                   asagiri_vulkan_handle got_device_buffer, uint64_t got_device_offset,
                   uint64_t start, uint64_t end, RangeState state, uint64_t token,
                   asagiri_vulkan_handle device_buffer = 0, uint64_t device_offset = 0) {
    if (got_start != start || got_end != end || got_state != static_cast<uint32_t>(state) ||
        got_token != token || got_device_buffer != device_buffer || got_device_offset != device_offset) {
        std::fprintf(stderr,
                     "%s: entry [%llu, %llu) state %u token %llu device buffer %llu offset %llu differs "
                     "from [%llu, %llu) state %u token %llu device buffer %llu offset %llu\n",
                     what, static_cast<unsigned long long>(got_start), static_cast<unsigned long long>(got_end),
                     static_cast<unsigned>(got_state), static_cast<unsigned long long>(got_token),
                     static_cast<unsigned long long>(got_device_buffer),
                     static_cast<unsigned long long>(got_device_offset), static_cast<unsigned long long>(start),
                     static_cast<unsigned long long>(end), static_cast<unsigned>(state),
                     static_cast<unsigned long long>(token), static_cast<unsigned long long>(device_buffer),
                     static_cast<unsigned long long>(device_offset));
        failures++;
    }
}

void expect_table_entry(const char* what, const RangeEntry& got, uint64_t start, uint64_t end, RangeState state,
                        uint64_t token, asagiri_vulkan_handle device_buffer = 0,
                        uint64_t device_offset = 0) {
    expect_fields(what, got.start, got.end, static_cast<uint32_t>(got.state), got.writer_sync_token,
                  got.device_buffer, got.device_offset, start, end, state, token, device_buffer, device_offset);
}

struct EntryView {
    uint64_t start = 0;
    uint64_t end = 0;
    uint32_t state = 0;
    uint64_t writer_sync_token = 0;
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
                                    &entry.device_buffer, &entry.device_offset)) {
            expect_true("range entry get", false);
        }
        entries.push_back(entry);
    }
    return entries;
}

void expect_view_entry(const char* what, const EntryView& got, uint64_t start, uint64_t end, RangeState state,
                       uint64_t token, asagiri_vulkan_handle device_buffer = 0,
                       uint64_t device_offset = 0) {
    expect_fields(what, got.start, got.end, got.state, got.writer_sync_token, got.device_buffer,
                  got.device_offset, start, end, state, token, device_buffer, device_offset);
}

void test_interface_contract() {
    expect_true("interface version is 4", ASAGIRI_INTERFACE_VERSION == 4u);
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

void test_range_table_split_and_merge() {
    RangeTable table;
    table.mark_gpu_written(kBaseAddress, kRangeSize, 1, 0, 0);
    expect_true("mark_gpu_written makes one entry", table.entries().size() == 1);
    if (table.entries().size() == 1) {
        expect_table_entry("mark_gpu_written entry", table.entries()[0], kBaseAddress, kBaseAddress + kRangeSize,
                           RangeState::GPU_WRITTEN, 1);
    }

    table.invalidate(kBaseAddress + kSubOffset, kSubLength);
    expect_true("invalidate splits into three entries", table.entries().size() == 3);
    if (table.entries().size() == 3) {
        expect_table_entry("split left", table.entries()[0], kBaseAddress, kBaseAddress + kSubOffset,
                           RangeState::GPU_WRITTEN, 1);
        expect_table_entry("split middle", table.entries()[1], kBaseAddress + kSubOffset,
                           kBaseAddress + kSubOffset + kSubLength, RangeState::INVALIDATED, 0, 0);
        expect_table_entry("split right", table.entries()[2], kBaseAddress + kSubOffset + kSubLength,
                           kBaseAddress + kRangeSize, RangeState::GPU_WRITTEN, 1);
    }

    std::vector<RangeEntry> written;
    table.query_gpu_written(kBaseAddress, kRangeSize, written);
    expect_true("query_gpu_written skips invalidated", written.size() == 2);
    if (written.size() == 2) {
        expect_table_entry("query left", written[0], kBaseAddress, kBaseAddress + kSubOffset,
                           RangeState::GPU_WRITTEN, 1);
        expect_table_entry("query right", written[1], kBaseAddress + kSubOffset + kSubLength,
                           kBaseAddress + kRangeSize, RangeState::GPU_WRITTEN, 1);
    }

    table.mark_gpu_written(kBaseAddress + kSubOffset, kSubLength, 1, 0, 0);
    expect_true("adjacent entries merge back", table.entries().size() == 1);
    if (table.entries().size() == 1) {
        expect_table_entry("merged entry", table.entries()[0], kBaseAddress, kBaseAddress + kRangeSize,
                           RangeState::GPU_WRITTEN, 1);
    }

    RangeTable adjacent;
    adjacent.mark_gpu_written(kBaseAddress, kHalfRange, 2, 0, 0);
    adjacent.mark_gpu_written(kBaseAddress + kHalfRange, kHalfRange, 2, 0, 0);
    expect_true("adjacent same metadata merge", adjacent.entries().size() == 1);
    if (adjacent.entries().size() == 1) {
        expect_table_entry("adjacent merged entry", adjacent.entries()[0], kBaseAddress, kBaseAddress + kRangeSize,
                           RangeState::GPU_WRITTEN, 2);
    }

    RangeTable different;
    different.mark_gpu_written(kBaseAddress, kHalfRange, 2, 0, 0);
    different.mark_gpu_written(kBaseAddress + kHalfRange, kHalfRange, 3, 0, 0);
    expect_true("adjacent different metadata stay split", different.entries().size() == 2);
}

void test_range_table_read_back_guard() {
    RangeTable table;
    table.mark_gpu_written(kBaseAddress, kRangeSize, 5, 0, 0);
    table.mark_read_back(kBaseAddress, kRangeSize, 4);
    expect_true("older token does not clear",
                table.entries().size() == 1 && table.entries()[0].state == RangeState::GPU_WRITTEN);

    table.mark_read_back(kBaseAddress, kRangeSize, 5);
    expect_true("matching token clears", table.entries().size() == 1 &&
                                             table.entries()[0].state == RangeState::CLEAN &&
                                             table.entries()[0].writer_sync_token == 0);

    table.mark_gpu_written(kBaseAddress + kSubOffset, kSubLength, 6, 0, 0);
    table.mark_read_back(kBaseAddress, kRangeSize, 5);
    const std::vector<RangeEntry>& entries = table.entries();
    expect_true("newer write survives older read-back", entries.size() == 3);
    if (entries.size() == 3) {
        expect_table_entry("guard left clean", entries[0], kBaseAddress, kBaseAddress + kSubOffset, RangeState::CLEAN,
                           0, 0);
        expect_table_entry("guard middle written", entries[1], kBaseAddress + kSubOffset,
                           kBaseAddress + kSubOffset + kSubLength, RangeState::GPU_WRITTEN, 6);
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
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress, kRangeSize, 7),
                  ASAGIRI_RESULT_OK);
    asagiri_range write_range = make_range(kBaseAddress + kSubOffset, kSubLength);
    expect_result("range_need_write covered sub-range", asagiri_range_need_write(instance, &write_range),
                  ASAGIRI_RESULT_OK);

    const std::vector<EntryView> entries = read_entries(instance);
    expect_true("invalidate makes three entries", entries.size() == 3);
    if (entries.size() == 3) {
        expect_view_entry("write invalidate left", entries[0], kBaseAddress, kBaseAddress + kSubOffset,
                          RangeState::GPU_WRITTEN, 7);
        expect_view_entry("write invalidate middle", entries[1], kBaseAddress + kSubOffset,
                          kBaseAddress + kSubOffset + kSubLength, RangeState::INVALIDATED, 0, 0);
        expect_view_entry("write invalidate right", entries[2], kBaseAddress + kSubOffset + kSubLength,
                          kBaseAddress + kRangeSize, RangeState::GPU_WRITTEN, 7);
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
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress, kRangeSize, 3),
                  ASAGIRI_RESULT_OK);
    reset_loader();
    const std::thread::id caller_thread = std::this_thread::get_id();
    asagiri_range read_range = make_range(kBaseAddress, kRangeSize);
    expect_result("range_need_read GPU_WRITTEN range", asagiri_range_need_read(instance, &read_range),
                  ASAGIRI_RESULT_OK);

    const std::vector<asagiri_vulkan_handle> fences = waited_fences();
    expect_true("read does not wait on fences", fences.empty());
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
                                              entries[0].writer_sync_token == 0);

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
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress, kRangeSize, 4),
                  ASAGIRI_RESULT_OK);
    reset_loader();
    asagiri_range read_range = make_range(kBaseAddress + kSubOffset, kSubLength);
    expect_result("range_need_read partial range", asagiri_range_need_read(instance, &read_range), ASAGIRI_RESULT_OK);

    const std::vector<asagiri_vulkan_handle> fences = waited_fences();
    expect_true("partial read does not wait on fences", fences.empty());
    expect_true("partial read calls memory_find once", state.finds.size() == 1);
    if (state.finds.size() == 1) {
        expect_true("partial read memory_find address", state.finds[0].address == kBaseAddress + kSubOffset);
        expect_true("partial read memory_find length", state.finds[0].length == kSubLength);
    }

    const std::vector<EntryView> entries = read_entries(instance);
    expect_true("partial read makes three entries", entries.size() == 3);
    if (entries.size() == 3) {
        expect_view_entry("partial read left", entries[0], kBaseAddress, kBaseAddress + kSubOffset,
                          RangeState::GPU_WRITTEN, 4);
        expect_view_entry("partial read middle", entries[1], kBaseAddress + kSubOffset,
                          kBaseAddress + kSubOffset + kSubLength, RangeState::CLEAN, 0, 0);
        expect_view_entry("partial read right", entries[2], kBaseAddress + kSubOffset + kSubLength,
                          kBaseAddress + kRangeSize, RangeState::GPU_WRITTEN, 4);
    }
    expect_result("destroy instance", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
}

void test_range_need_read_null_memory_find() {
    TestState state;
    asagiri* instance = create_instance(state);
    if (instance == nullptr) { return; }
    expect_result("seed GPU_WRITTEN range",
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress, kRangeSize, 5),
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
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress, 512, 10),
                  ASAGIRI_RESULT_OK);
    expect_result("seed flush range 1",
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress + 1024, 1024, 11),
                  ASAGIRI_RESULT_OK);
    expect_result("seed flush range 2",
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress + 4096, 512, 12),
                  ASAGIRI_RESULT_OK);
    reset_loader();
    asagiri_range all = make_range(ASAGIRI_RANGE_ALL_ADDRESS, ASAGIRI_RANGE_ALL_LENGTH);
    expect_result("range_need_read flush-all", asagiri_range_need_read(instance, &all), ASAGIRI_RESULT_OK);

    const std::vector<asagiri_vulkan_handle> fences = waited_fences();
    expect_true("flush-all does not wait on fences", fences.empty());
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
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress, kRangeSize, 13),
                  ASAGIRI_RESULT_OK);
    expect_result("seed write flush range 1",
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress + 4096, kRangeSize, 14),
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
    constexpr uint64_t kToken = 9;
    expect_result("seed wait failure range",
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress, kRangeSize, kToken),
                  ASAGIRI_RESULT_OK);
    TestSubmission submission;
    init_test_submission(submission, kToken, kFenceA);
    set_wait_result(VK_ERROR_DEVICE_LOST);
    const char* reason = nullptr;
    expect_result("submit failing completion fence",
                  asagiri_submission_submit(instance, &submission.submission, &reason), ASAGIRI_RESULT_OK);
    expect_true("completion wait failure arrives", wait_for_done_token(state, kToken));
    const int errors_before = state.error_count;
    asagiri_range read_range = make_range(kBaseAddress, kRangeSize);
    expect_result("range_need_read completion wait failure", asagiri_range_need_read(instance, &read_range),
                  ASAGIRI_RESULT_UNSUPPORTED);
    expect_true("completion wait failure logs one error", state.error_count == errors_before + 1);
    expect_true("completion wait failure does not call memory_find", state.finds.empty());
    const std::vector<EntryView> entries = read_entries(instance);
    expect_true("completion wait failure leaves entry GPU_WRITTEN",
                entries.size() == 1 && entries[0].state == static_cast<uint32_t>(RangeState::GPU_WRITTEN));
    expect_result("destroy instance", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
}

void test_concurrent_range_calls() {
    TestState state;
    asagiri* instance = create_instance(state);
    if (instance == nullptr) { return; }
    expect_result("seed concurrent range 0",
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress, kRangeSize, 20),
                  ASAGIRI_RESULT_OK);
    expect_result("seed concurrent range 1",
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress + 4096, kRangeSize, 21),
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
    table.mark_gpu_written(kBaseAddress, kRangeSize, 1, kDeviceBufferA, kBufferBase);
    expect_true("device entry count", table.entries().size() == 1);
    if (table.entries().size() == 1) {
        expect_table_entry("device entry", table.entries()[0], kBaseAddress, kBaseAddress + kRangeSize,
                           RangeState::GPU_WRITTEN, 1, kDeviceBufferA, kBufferBase);
    }
    std::vector<RangeEntry> written;
    table.query_gpu_written(kBaseAddress + kSubOffset, kSubLength, written);
    expect_true("device query count", written.size() == 1);
    if (written.size() == 1) {
        expect_table_entry("device query", written[0], kBaseAddress + kSubOffset,
                           kBaseAddress + kSubOffset + kSubLength, RangeState::GPU_WRITTEN, 1,
                           kDeviceBufferA, kBufferBase + kSubOffset);
    }
    table.invalidate(kBaseAddress + kSubOffset, kSubLength);
    expect_true("device invalidate count", table.entries().size() == 3);
    if (table.entries().size() == 3) {
        expect_table_entry("device invalidate left", table.entries()[0], kBaseAddress, kBaseAddress + kSubOffset,
                           RangeState::GPU_WRITTEN, 1, kDeviceBufferA, kBufferBase);
        expect_table_entry("device invalidate middle", table.entries()[1], kBaseAddress + kSubOffset,
                           kBaseAddress + kSubOffset + kSubLength, RangeState::INVALIDATED, 0, 0, 0);
        expect_table_entry("device invalidate right", table.entries()[2], kBaseAddress + kSubOffset + kSubLength,
                           kBaseAddress + kRangeSize, RangeState::GPU_WRITTEN, 1, kDeviceBufferA,
                           kBufferBase + kSubOffset + kSubLength);
    }
    table.mark_gpu_written(kBaseAddress + kSubOffset, kSubLength, 1, kDeviceBufferA,
                           kBufferBase + kSubOffset);
    expect_true("device contiguous merge count", table.entries().size() == 1);
    if (table.entries().size() == 1) {
        expect_table_entry("device contiguous merge", table.entries()[0], kBaseAddress, kBaseAddress + kRangeSize,
                           RangeState::GPU_WRITTEN, 1, kDeviceBufferA, kBufferBase);
    }
    table.mark_read_back(kBaseAddress, kRangeSize, 1);
    expect_true("device read-back count", table.entries().size() == 1);
    if (table.entries().size() == 1) {
        expect_table_entry("device read-back keeps buffer", table.entries()[0], kBaseAddress,
                           kBaseAddress + kRangeSize, RangeState::CLEAN, 0, kDeviceBufferA, kBufferBase);
    }
    RangeTable gap;
    gap.mark_gpu_written(kBaseAddress, kHalfRange, 1, kDeviceBufferA, kBufferBase);
    gap.mark_gpu_written(kBaseAddress + kHalfRange, kHalfRange, 1, kDeviceBufferA,
                         kBufferBase + kHalfRange + 64);
    expect_true("device non-contiguous stays split", gap.entries().size() == 2);
}

void test_range_need_read_device_buffer_coherent() {
    TestState state;
    asagiri* instance = create_instance(state, 1u);
    if (instance == nullptr) { return; }
    const std::vector<uint8_t> source = make_pattern(static_cast<size_t>(kDeviceOffset + kRangeSize), 3);
    expect_result("seed coherent device range",
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress, kRangeSize, 30,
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
    expect_true("coherent waits readback fence only",
                fence_waits.size() == 1 && created_readback_fences.size() == 1 &&
                    fence_waits[0] == created_readback_fences[0]);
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
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress, kRangeSize, 31,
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

void test_range_need_read_chunked_copy() {
    constexpr uint64_t kLargeLength = kDesignReadbackChunkBytes + kSubLength;
    constexpr uint64_t kPayloadOffset = 64;
    TestState state;
    asagiri* instance = create_instance(state, 1u);
    if (instance == nullptr) { return; }
    const std::vector<uint8_t> source = make_pattern(static_cast<size_t>(kPayloadOffset + kLargeLength), 5);
    expect_result("seed chunked device range",
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress, kLargeLength, 32,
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

void test_range_need_read_staging_allocation_failure() {
    TestState state;
    asagiri* instance = create_instance(state, 1u);
    if (instance == nullptr) { return; }
    const std::vector<uint8_t> source = make_pattern(kRangeSize, 6);
    expect_result("seed allocation failure range",
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress, kRangeSize, 33,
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
                          RangeState::GPU_WRITTEN, 33, kDeviceBufferA, 0);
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
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress, kRangeSize, 34,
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
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress, kRangeSize, 39,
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
                          RangeState::GPU_WRITTEN, 39, kDeviceBufferA, 0);
    }
    expect_result("destroy create buffer failure instance", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
}

void test_range_need_read_submit_failure() {
    TestState state;
    asagiri* instance = create_instance(state, 1u);
    if (instance == nullptr) { return; }
    const std::vector<uint8_t> source = make_pattern(kRangeSize, 8);
    expect_result("seed submit failure range",
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress, kRangeSize, 35,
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
    expect_true("submit_readback failure does not wait on fences", waited_fences().empty());
    expect_true("submit_readback failure does not invalidate", recorded_invalidates().empty());
    const std::vector<EntryView> entries = read_entries(instance);
    expect_true("submit_readback failure leaves entry GPU_WRITTEN", entries.size() == 1);
    if (entries.size() == 1) {
        expect_view_entry("submit_readback failure entry", entries[0], kBaseAddress, kBaseAddress + kRangeSize,
                          RangeState::GPU_WRITTEN, 35, kDeviceBufferA, 0);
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
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress, kRangeSize, 36,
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
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress, kRangeSize, 37, 0, 0),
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
    expect_true("null device buffer does not wait on fences", fence_waits.empty());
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
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress, kRangeSize, 38,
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

void test_range_need_read_after_submission_completion() {
    TestState state;
    asagiri* instance = create_instance(state, 1u);
    if (instance == nullptr) { return; }
    constexpr uint64_t kToken = 40;
    const std::vector<uint8_t> source = make_pattern(static_cast<size_t>(kDeviceOffset + kRangeSize), 12);
    expect_result("seed completed token range",
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress, kRangeSize, kToken,
                                                      kDeviceBufferA, kDeviceOffset),
                  ASAGIRI_RESULT_OK);
    TestSubmission submission;
    init_test_submission(submission, kToken, kFenceA);
    const char* reason = nullptr;
    expect_result("submit completion fence",
                  asagiri_submission_submit(instance, &submission.submission, &reason), ASAGIRI_RESULT_OK);
    expect_true("completion thread finishes submission", wait_for_done_token(state, kToken));
    const std::vector<asagiri_vulkan_handle> completion_waits = waited_fences();
    expect_true("completion thread waits completion fence once",
                completion_waits.size() == 1 && completion_waits[0] == kFenceA);
    reset_loader();
    set_device_buffer(kDeviceBufferA, source);
    state.host_buffer.assign(kRangeSize, 0);
    asagiri_range read_range = make_range(kBaseAddress, kRangeSize);
    expect_result("range_need_read after completion", asagiri_range_need_read(instance, &read_range),
                  ASAGIRI_RESULT_OK);
    const std::vector<asagiri_vulkan_handle> read_waits = waited_fences();
    expect_true("range_need_read does not wait completion fence",
                read_waits.size() == 1 && read_waits[0] != kFenceA);
    expect_true("readback copies exact bytes",
                bytes_equal(state.host_buffer.data(), source, kDeviceOffset, kRangeSize));
    const std::vector<EntryView> entries = read_entries(instance);
    expect_true("completed token read marks CLEAN",
                entries.size() == 1 && entries[0].state == static_cast<uint32_t>(RangeState::CLEAN));
    expect_result("destroy completed instance", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
}

void test_range_need_read_waits_for_in_flight_token() {
    TestState state;
    asagiri* instance = create_instance(state, 0u);
    if (instance == nullptr) { return; }
    constexpr uint64_t kToken = 41;
    expect_result("seed in-flight token range",
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress, kRangeSize, kToken),
                  ASAGIRI_RESULT_OK);
    set_wait_blocked(true);
    state.block_done = true;
    TestSubmission submission;
    init_test_submission(submission, kToken, kFenceA);
    const char* reason = nullptr;
    expect_result("submit blocked completion fence",
                  asagiri_submission_submit(instance, &submission.submission, &reason), ASAGIRI_RESULT_OK);
    expect_true("completion thread waits on fence", wait_for_fence_wait_entered());
    std::atomic<bool> reader_started{false};
    std::atomic<bool> reader_done{false};
    asagiri_result reader_result = ASAGIRI_RESULT_INVALID_ARGUMENT;
    std::thread reader([instance, &state, &reader_started, &reader_done, &reader_result] {
        {
            std::lock_guard<std::mutex> lock(state.mutex);
            reader_started.store(true, std::memory_order_release);
        }
        state.cv.notify_all();
        asagiri_range read_range = make_range(kBaseAddress, kRangeSize);
        reader_result = asagiri_range_need_read(instance, &read_range);
        reader_done.store(true, std::memory_order_release);
        state.cv.notify_all();
    });
    {
        std::unique_lock<std::mutex> lock(state.mutex);
        state.cv.wait_for(lock, std::chrono::seconds(kWaitTimeoutSeconds),
                          [&reader_started] { return reader_started.load(std::memory_order_acquire); });
        const bool reader_finished_early =
            state.cv.wait_for(lock, std::chrono::milliseconds(100),
                              [&reader_done] { return reader_done.load(std::memory_order_acquire); });
        expect_true("reader blocks on in-flight token", !reader_finished_early);
        expect_true("reader does not read before token completion", state.finds.empty());
    }
    release_fence_wait();
    {
        std::unique_lock<std::mutex> lock(state.mutex);
        const bool done_entered =
            state.cv.wait_for(lock, std::chrono::seconds(kWaitTimeoutSeconds),
                              [&state] { return state.done_entered; });
        expect_true("submission_done starts after token notify", done_entered);
        const bool reader_finished_before_done =
            state.cv.wait_for(lock, std::chrono::seconds(kWaitTimeoutSeconds),
                              [&reader_done] { return reader_done.load(std::memory_order_acquire); });
        expect_true("reader finishes before submission_done returns", reader_finished_before_done);
        state.release_done = true;
        state.cv.notify_all();
    }
    reader.join();
    expect_result("in-flight wait read result", reader_result, ASAGIRI_RESULT_OK);
    expect_true("wait read calls memory_find once", state.finds.size() == 1);
    const std::vector<EntryView> entries = read_entries(instance);
    expect_true("wait read marks entry CLEAN",
                entries.size() == 1 && entries[0].state == static_cast<uint32_t>(RangeState::CLEAN));
    expect_true("done arrives after release", wait_for_done_token(state, kToken));
    expect_result("destroy in-flight wait instance", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
}

void test_range_need_read_unaligned_start_hole() {
    constexpr uint64_t kStart = 0x1800;
    constexpr uint64_t kLength = 0x1800;
    constexpr uint64_t kHoleStart = 0x1000;
    constexpr uint64_t kHoleEnd = 0x2000;
    constexpr uint64_t kMappedStart = kHoleEnd;
    constexpr uint64_t kMappedLength = 0x1000;
    TestState state;
    asagiri* instance = create_instance(state, 1u);
    if (instance == nullptr) { return; }
    const std::vector<uint8_t> source = make_pattern(static_cast<size_t>(kDeviceOffset + kLength), 17);
    expect_result("seed unaligned-start device range",
                  asagiri_test_range_mark_gpu_written(instance, kStart, kLength, 60, kDeviceBufferA, kDeviceOffset),
                  ASAGIRI_RESULT_OK);
    reset_loader();
    set_device_buffer(kDeviceBufferA, source);
    state.host_buffer.assign(static_cast<size_t>(kLength), 0xA5);
    state.hole_run = true;
    state.split_base = kStart;
    state.hole_start = kHoleStart;
    state.hole_end = kHoleEnd;
    asagiri_range read_range = make_range(kStart, kLength);
    expect_result("unaligned-start hole range_need_read", asagiri_range_need_read(instance, &read_range),
                  ASAGIRI_RESULT_OK);

    expect_true("unaligned hole calls memory_find_run for hole and mapped bytes", state.finds.size() == 2);
    if (state.finds.size() == 2) {
        expect_true("unaligned hole find 0 address and length",
                    state.finds[0].address == kStart && state.finds[0].length == kLength);
        expect_true("unaligned hole find 1 address and length",
                    state.finds[1].address == kMappedStart && state.finds[1].length == kMappedLength);
    }
    const std::vector<RecordedCopy> copies = recorded_copies();
    expect_true("unaligned hole makes one device copy", copies.size() == 1);
    if (copies.size() == 1) {
        expect_true("unaligned hole copy source offset and size",
                    copies[0].source_offset == kDeviceOffset + (kMappedStart - kStart) &&
                        copies[0].size == kMappedLength);
    }
    expect_true("unaligned hole copies mapped bytes",
                bytes_equal(state.host_buffer.data() + (kMappedStart - kStart), source,
                            kDeviceOffset + (kMappedStart - kStart), kMappedLength));
    bool hole_unchanged = true;
    for (size_t i = 0; i < static_cast<size_t>(kMappedStart - kStart); ++i) {
        if (state.host_buffer[i] != 0xA5) { hole_unchanged = false; }
    }
    expect_true("unaligned hole leaves hole bytes unchanged", hole_unchanged);

    const std::vector<EntryView> entries = read_entries(instance);
    expect_true("unaligned hole makes two entries", entries.size() == 2);
    if (entries.size() == 2) {
        expect_view_entry("unaligned hole unmapped part stays GPU_WRITTEN", entries[0], kStart, kMappedStart,
                          RangeState::GPU_WRITTEN, 60, kDeviceBufferA, kDeviceOffset);
        expect_view_entry("unaligned hole mapped part CLEAN", entries[1], kMappedStart, kStart + kLength,
                          RangeState::CLEAN, 0, kDeviceBufferA,
                          kDeviceOffset + (kMappedStart - kStart));
    }
    expect_result("destroy unaligned hole instance", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
}

void test_range_need_read_multi_run_readback() {
    TestState state;
    asagiri* instance = create_instance(state, 1u);
    if (instance == nullptr) { return; }
    const std::vector<uint8_t> source = make_pattern(static_cast<size_t>(kDeviceOffset + kMultiRunLength), 13);
    expect_result("seed multi-run device range",
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress, kMultiRunLength, 50,
                                                      kDeviceBufferA, kDeviceOffset),
                  ASAGIRI_RESULT_OK);
    reset_loader();
    set_device_buffer(kDeviceBufferA, source);
    state.host_buffer.assign(static_cast<size_t>(kMultiRunLength), 0xA5);
    state.split_run = true;
    state.split_base = kBaseAddress;
    asagiri_range all = make_range(ASAGIRI_RANGE_ALL_ADDRESS, ASAGIRI_RANGE_ALL_LENGTH);
    expect_result("multi-run range_need_read", asagiri_range_need_read(instance, &all), ASAGIRI_RESULT_OK);

    expect_true("multi-run calls memory_find_run for both runs and the hole", state.finds.size() == 3);
    if (state.finds.size() == 3) {
        expect_true("multi-run find 0 address and length",
                    state.finds[0].address == kBaseAddress && state.finds[0].length == kMultiRunLength);
        expect_true("multi-run find 1 address and length",
                    state.finds[1].address == kBaseAddress + kMultiRunPageBytes &&
                        state.finds[1].length == kMultiRunLength - kMultiRunPageBytes);
        expect_true("multi-run find 2 address and length",
                    state.finds[2].address == kBaseAddress + 2 * kMultiRunPageBytes &&
                        state.finds[2].length == kMultiRunPageBytes);
    }
    expect_true("multi-run logs one warning", state.warning_count == 1 && state.error_count == 0);
    expect_true("multi-run warning names memory_find_run",
                state.last_message.find("memory_find_run") != std::string::npos);

    const std::vector<RecordedCopy> copies = recorded_copies();
    expect_true("multi-run makes two device copies", copies.size() == 2);
    if (copies.size() == 2) {
        expect_true("multi-run copy 0 source offset is device_offset",
                    copies[0].source_offset == kDeviceOffset && copies[0].size == kMultiRunPageBytes);
        expect_true("multi-run copy 1 source offset is device_offset + two pages",
                    copies[1].source_offset == kDeviceOffset + 2 * kMultiRunPageBytes &&
                        copies[1].size == kMultiRunPageBytes);
    }
    expect_true("multi-run copies exact bytes of first run",
                bytes_equal(state.host_buffer.data(), source, kDeviceOffset, kMultiRunPageBytes));
    bool hole_unchanged = true;
    for (size_t i = static_cast<size_t>(kMultiRunPageBytes); i < static_cast<size_t>(2 * kMultiRunPageBytes); ++i) {
        if (state.host_buffer[i] != 0xA5) { hole_unchanged = false; }
    }
    expect_true("multi-run leaves hole bytes unchanged", hole_unchanged);
    expect_true("multi-run copies exact bytes of second run",
                bytes_equal(state.host_buffer.data() + 2 * kMultiRunPageBytes, source,
                            kDeviceOffset + 2 * kMultiRunPageBytes, kMultiRunPageBytes));

    const std::vector<EntryView> entries = read_entries(instance);
    expect_true("multi-run makes three entries", entries.size() == 3);
    if (entries.size() == 3) {
        expect_view_entry("multi-run first run CLEAN", entries[0], kBaseAddress, kBaseAddress + kMultiRunPageBytes,
                          RangeState::CLEAN, 0, kDeviceBufferA, kDeviceOffset);
        expect_view_entry("multi-run hole stays GPU_WRITTEN", entries[1], kBaseAddress + kMultiRunPageBytes,
                          kBaseAddress + 2 * kMultiRunPageBytes, RangeState::GPU_WRITTEN, 50, kDeviceBufferA,
                          kDeviceOffset + kMultiRunPageBytes);
        expect_view_entry("multi-run second run CLEAN", entries[2], kBaseAddress + 2 * kMultiRunPageBytes,
                          kBaseAddress + kMultiRunLength, RangeState::CLEAN, 0, kDeviceBufferA,
                          kDeviceOffset + 2 * kMultiRunPageBytes);
    }
    expect_result("destroy multi-run instance", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
}

void put_u32(std::vector<uint8_t>& out, size_t offset, uint32_t value) {
    out[offset] = static_cast<uint8_t>(value & 0xFFu);
    out[offset + 1] = static_cast<uint8_t>((value >> 8) & 0xFFu);
    out[offset + 2] = static_cast<uint8_t>((value >> 16) & 0xFFu);
    out[offset + 3] = static_cast<uint8_t>((value >> 24) & 0xFFu);
}

void put_u64(std::vector<uint8_t>& out, size_t offset, uint64_t value) {
    put_u32(out, offset, static_cast<uint32_t>(value & 0xFFFFFFFFu));
    put_u32(out, offset + 4, static_cast<uint32_t>(value >> 32));
}

void append_u32(std::vector<uint8_t>& out, uint32_t value) {
    out.push_back(static_cast<uint8_t>(value & 0xFFu));
    out.push_back(static_cast<uint8_t>((value >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>((value >> 16) & 0xFFu));
    out.push_back(static_cast<uint8_t>((value >> 24) & 0xFFu));
}

void append_entry(std::vector<uint8_t>& list, uint32_t code, const std::vector<uint8_t>& legacy) {
    const uint32_t payload_bytes = static_cast<uint32_t>(legacy.size());
    append_u32(list, code);
    append_u32(list, payload_bytes);
    append_u32(list, payload_bytes);
    append_u32(list, 0);
    list.insert(list.end(), legacy.begin(), legacy.end());
}

void append_set_render_targets(std::vector<uint8_t>& list, uint64_t texture, uint32_t generation) {
    std::vector<uint8_t> legacy(512, 0);
    put_u32(legacy, 0, 1);
    put_u64(legacy, 8, texture);
    put_u32(legacy, 16, generation);
    append_entry(list, asagiri_op::kNvnOpSetRenderTargets, legacy);
}

void append_clear_color(std::vector<uint8_t>& list) {
    std::vector<uint8_t> legacy(24, 0);
    put_u32(legacy, 4, 0xFu);
    append_entry(list, asagiri_op::kNvnOpClearColor, legacy);
}

void append_clear_depth_stencil(std::vector<uint8_t>& list) {
    std::vector<uint8_t> legacy(16, 0);
    put_u32(legacy, 4, 1);
    append_entry(list, asagiri_op::kNvnOpClearDepthStencil, legacy);
}

void append_draw(std::vector<uint8_t>& list) {
    std::vector<uint8_t> legacy(40, 0);
    put_u32(legacy, 12, 3);
    append_entry(list, asagiri_op::kNvnOpDraw, legacy);
}

void append_bind_buffer(std::vector<uint8_t>& list, uint32_t kind, uint32_t stage, uint32_t slot, uint64_t address,
                        uint64_t size) {
    std::vector<uint8_t> legacy(32, 0);
    put_u32(legacy, 0, kind);
    put_u32(legacy, 4, stage);
    put_u32(legacy, 8, slot);
    put_u64(legacy, 16, address);
    put_u64(legacy, 24, size);
    append_entry(list, asagiri_op::kNvnOpBindBuffer, legacy);
}

asagiri_texture_desc make_texture_desc(uint64_t pool_address, uint32_t pool_generation, uint64_t pool_offset,
                                       uint64_t storage_size) {
    asagiri_texture_desc desc{};
    desc.size = sizeof(desc);
    desc.version = ASAGIRI_INTERFACE_VERSION;
    desc.pool = pool_address;
    desc.pool_offset = pool_offset;
    desc.storage_size = storage_size;
    desc.pool_generation = pool_generation;
    return desc;
}

asagiri_pool_desc make_pool_desc(uint64_t gpu_address) {
    asagiri_pool_desc desc{};
    desc.size = sizeof(desc);
    desc.version = ASAGIRI_INTERFACE_VERSION;
    desc.pool_kind = ASAGIRI_POOL_MEMORY;
    desc.gpu_address = gpu_address;
    return desc;
}

void register_target_objects(TestState& state) {
    MockPool pool;
    pool.address = kTargetPoolObject;
    pool.generation = kTargetPoolGeneration;
    pool.desc = make_pool_desc(kTargetPoolGpuAddress);
    state.pools.push_back(pool);
    MockTexture texture;
    texture.address = kTargetTextureObject;
    texture.generation = kTargetTextureGeneration;
    texture.desc = make_texture_desc(kTargetPoolObject, kTargetPoolGeneration, kTargetPoolOffset, kTargetStorageSize);
    state.textures.push_back(texture);
}

void join_probe_threads(TestState& state) {
    std::vector<std::thread> threads;
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        threads.swap(state.probe_threads);
    }
    for (std::thread& thread : threads) {
        if (thread.joinable()) { thread.join(); }
    }
}

void expect_no_submission_events(TestState& state, const char* what) {
    std::unique_lock<std::mutex> lock(state.mutex);
    const bool got_event = state.cv.wait_for(lock, std::chrono::milliseconds(100), [&state] {
        return !state.ready_tokens.empty() || !state.done_tokens.empty();
    });
    expect_true(what, !got_event);
}

void test_submission_marks_render_target() {
    TestState state;
    asagiri* instance = create_instance(state, 1u);
    if (instance == nullptr) { return; }
    register_target_objects(state);
    std::vector<uint8_t> list;
    append_set_render_targets(list, kTargetTextureObject, kTargetTextureGeneration);
    append_clear_color(list);
    append_clear_depth_stencil(list);
    append_draw(list);
    constexpr uint64_t kToken = 61;
    TestSubmission submission;
    init_test_submission(submission, kToken, kFenceA, list);
    const char* reason = nullptr;
    expect_result("target submission submit", asagiri_submission_submit(instance, &submission.submission, &reason),
                  ASAGIRI_RESULT_OK);
    expect_true("target submission sets no reason", reason == nullptr);
    expect_true("target submission completes", wait_for_done_token(state, kToken));
    join_probe_threads(state);
    const uint64_t expected_start = kTargetPoolGpuAddress + kTargetPoolOffset;
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        expect_true("target callback fires once", state.written.size() == 1);
        if (state.written.size() == 1) {
            expect_true("target callback address", state.written[0].address == expected_start);
            expect_true("target callback length", state.written[0].length == kTargetStorageSize);
            expect_true("target callback on submit thread", state.written[0].thread == std::this_thread::get_id());
            expect_true("target callback sees marked range", state.written[0].saw_marked);
            expect_true("target callback sees writer token", state.written[0].saw_token == kToken);
        }
    }
    const std::vector<EntryView> entries = read_entries(instance);
    expect_true("target marks one entry", entries.size() == 1);
    if (entries.size() == 1) {
        expect_view_entry("target entry", entries[0], expected_start, expected_start + kTargetStorageSize,
                          RangeState::GPU_WRITTEN, kToken);
    }
    expect_result("destroy target instance", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
}

void test_submission_marks_storage_buffer_and_deduplicates() {
    TestState state;
    asagiri* instance = create_instance(state, 1u);
    if (instance == nullptr) { return; }
    std::vector<uint8_t> list;
    append_bind_buffer(list, 0, 0, 2, kUniformBufferAddress, kUniformBufferSize);
    append_bind_buffer(list, 1, 0, 0, kStorageBufferAddress, kStorageBufferSize);
    append_bind_buffer(list, 1, 0, 1, kStorageBufferAddress, kStorageBufferSize);
    append_draw(list);
    constexpr uint64_t kToken = 62;
    TestSubmission submission;
    init_test_submission(submission, kToken, kFenceA, list);
    const char* reason = nullptr;
    expect_result("storage submission submit", asagiri_submission_submit(instance, &submission.submission, &reason),
                  ASAGIRI_RESULT_OK);
    expect_true("storage submission sets no reason", reason == nullptr);
    expect_true("storage submission completes", wait_for_done_token(state, kToken));
    join_probe_threads(state);
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        expect_true("storage callback fires once", state.written.size() == 1);
        bool uniform_reported = false;
        for (const RangeWrittenCall& call : state.written) {
            if (call.address == kUniformBufferAddress) { uniform_reported = true; }
        }
        expect_true("uniform bind does not call range_gpu_written", !uniform_reported);
        if (state.written.size() == 1) {
            expect_true("storage callback address", state.written[0].address == kStorageBufferAddress);
            expect_true("storage callback length", state.written[0].length == kStorageBufferSize);
            expect_true("storage callback on submit thread", state.written[0].thread == std::this_thread::get_id());
            expect_true("storage callback sees marked range", state.written[0].saw_marked);
            expect_true("storage callback sees writer token", state.written[0].saw_token == kToken);
        }
    }
    const std::vector<EntryView> entries = read_entries(instance);
    expect_true("storage marks one deduplicated entry", entries.size() == 1);
    bool uniform_marked = false;
    for (const EntryView& entry : entries) {
        if (entry.start <= kUniformBufferAddress && kUniformBufferAddress < entry.end) { uniform_marked = true; }
    }
    expect_true("uniform bind leaves no range-table entry", !uniform_marked);
    if (entries.size() == 1) {
        expect_view_entry("storage entry", entries[0], kStorageBufferAddress, kStorageBufferAddress + kStorageBufferSize,
                          RangeState::GPU_WRITTEN, kToken);
    }
    expect_result("destroy storage instance", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
}

void test_submission_refuses_malformed_command_list() {
    TestState state;
    asagiri* instance = create_instance(state, 1u);
    if (instance == nullptr) { return; }
    expect_result("seed malformed guard range",
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress, kRangeSize, 5), ASAGIRI_RESULT_OK);
    const std::vector<EntryView> before = read_entries(instance);
    TestSubmission truncated;
    init_test_submission(truncated, 63, kFenceA, std::vector<uint8_t>{1, 2, 3, 4});
    const char* reason = nullptr;
    expect_result("malformed truncated submit",
                  asagiri_submission_submit(instance, &truncated.submission, &reason), ASAGIRI_RESULT_INVALID_ARGUMENT);
    expect_true("malformed truncated sets reason", reason != nullptr);
    std::vector<uint8_t> unknown;
    append_u32(unknown, 99);
    append_u32(unknown, 0);
    append_u32(unknown, 0);
    append_u32(unknown, 0);
    TestSubmission unsupported;
    init_test_submission(unsupported, 64, kFenceA, unknown);
    reason = nullptr;
    expect_result("malformed unsupported submit",
                  asagiri_submission_submit(instance, &unsupported.submission, &reason), ASAGIRI_RESULT_UNSUPPORTED);
    expect_true("malformed unsupported sets reason", reason != nullptr);
    expect_no_submission_events(state, "malformed submits enqueue nothing");
    const std::vector<EntryView> after = read_entries(instance);
    expect_true("malformed leaves range table unchanged",
                after.size() == before.size() && after.size() == 1 && after[0].start == kBaseAddress &&
                    after[0].end == kBaseAddress + kRangeSize &&
                    after[0].state == static_cast<uint32_t>(RangeState::GPU_WRITTEN) &&
                    after[0].writer_sync_token == 5);
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        expect_true("malformed calls range_gpu_written zero times", state.written.empty());
        expect_true("malformed logs each refusal once", state.error_count == 2);
    }
    expect_result("destroy malformed instance", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
}

void test_submission_refuses_object_find_miss() {
    TestState state;
    asagiri* instance = create_instance(state, 1u);
    if (instance == nullptr) { return; }
    std::vector<uint8_t> list;
    append_set_render_targets(list, kTargetTextureObject, kTargetTextureGeneration);
    append_draw(list);
    TestSubmission submission;
    init_test_submission(submission, 65, kFenceA, list);
    const char* reason = nullptr;
    expect_result("texture miss submit", asagiri_submission_submit(instance, &submission.submission, &reason),
                  ASAGIRI_RESULT_UNSUPPORTED);
    expect_true("texture miss sets reason", reason != nullptr);
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        expect_true("texture miss logs one warning", state.warning_count == 1 && state.error_count == 0);
    }
    MockTexture texture;
    texture.address = kTargetTextureObject;
    texture.generation = kTargetTextureGeneration;
    texture.desc = make_texture_desc(kTargetPoolObject, kTargetPoolGeneration, kTargetPoolOffset, kTargetStorageSize);
    state.textures.push_back(texture);
    init_test_submission(submission, 66, kFenceA, list);
    reason = nullptr;
    expect_result("pool miss submit", asagiri_submission_submit(instance, &submission.submission, &reason),
                  ASAGIRI_RESULT_UNSUPPORTED);
    expect_true("pool miss sets reason", reason != nullptr);
    MockPool pool;
    pool.address = kTargetPoolObject;
    pool.generation = kTargetPoolGeneration;
    pool.desc = make_pool_desc(0);
    state.pools.push_back(pool);
    init_test_submission(submission, 67, kFenceA, list);
    reason = nullptr;
    expect_result("zero pool submit", asagiri_submission_submit(instance, &submission.submission, &reason),
                  ASAGIRI_RESULT_UNSUPPORTED);
    expect_true("zero pool sets reason", reason != nullptr);
    state.pools[0].desc = make_pool_desc(UINT64_MAX - 0x10);
    state.textures[0].desc = make_texture_desc(kTargetPoolObject, kTargetPoolGeneration, 0x100, kTargetStorageSize);
    init_test_submission(submission, 68, kFenceA, list);
    reason = nullptr;
    expect_result("overflow submit", asagiri_submission_submit(instance, &submission.submission, &reason),
                  ASAGIRI_RESULT_UNSUPPORTED);
    expect_true("overflow sets reason", reason != nullptr);
    expect_no_submission_events(state, "object misses enqueue nothing");
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        expect_true("object misses log four warnings", state.warning_count == 4 && state.error_count == 0);
        expect_true("object misses call range_gpu_written zero times", state.written.empty());
    }
    expect_true("object misses leave range table empty", asagiri_test_range_count(instance) == 0);
    expect_result("destroy object miss instance", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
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
    test_interface_contract();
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
    test_range_need_read_after_submission_completion();
    test_range_need_read_waits_for_in_flight_token();
    test_range_need_read_unaligned_start_hole();
    test_range_need_read_multi_run_readback();
    test_concurrent_range_calls();
    test_range_table_device_buffer_metadata();
    test_range_need_read_device_buffer_coherent();
    test_range_need_read_non_coherent_invalidates();
    test_range_need_read_chunked_copy();
    test_range_need_read_staging_allocation_failure();
    test_range_need_read_map_memory_failure();
    test_range_need_read_create_buffer_failure();
    test_range_need_read_submit_failure();
    test_range_need_read_begin_command_buffer_failure();
    test_range_need_read_null_device_buffer_skips_copy();
    test_range_need_read_flush_all_copies_device_buffer();
    test_submission_marks_render_target();
    test_submission_marks_storage_buffer_and_deduplicates();
    test_submission_refuses_malformed_command_list();
    test_submission_refuses_object_find_miss();
    return failures == 0 ? 0 : 1;
}
