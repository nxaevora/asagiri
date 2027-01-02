// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "asagiri/asagiri.h"
#include "vulkan_loader.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

extern "C" asagiri_result asagiri_test_target_register(asagiri* instance, const char* name,
                                                       asagiri_vulkan_handle image,
                                                       asagiri_vulkan_handle semaphore, uint32_t layout,
                                                       uint32_t width, uint32_t height);

namespace {

constexpr int kWaitTimeoutSeconds = 30;
constexpr uint32_t kTestDeviceMemoryType = 5;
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

struct EffectRecord {
    std::string point_name;
    asagiri_vulkan_handle command_buffer = 0;
    bool buffer_active = false;
    uint32_t target_count = 0;
    bool targets_null = false;
    std::vector<std::string> names;
    std::vector<asagiri_vulkan_handle> images;
    std::vector<asagiri_vulkan_handle> semaphores;
    std::vector<uint32_t> widths;
    std::vector<uint32_t> heights;
    std::thread::id thread;
};

std::mutex g_active_mutex;
std::vector<uint64_t> g_active_buffers;

uint64_t buffer_handle(VkCommandBuffer buffer) {
    return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(buffer));
}

void mark_buffer_active(VkCommandBuffer buffer) {
    std::lock_guard<std::mutex> lock(g_active_mutex);
    g_active_buffers.push_back(buffer_handle(buffer));
}

void mark_buffer_inactive(VkCommandBuffer buffer) {
    std::lock_guard<std::mutex> lock(g_active_mutex);
    const uint64_t handle = buffer_handle(buffer);
    for (auto it = g_active_buffers.begin(); it != g_active_buffers.end(); ++it) {
        if (*it == handle) {
            g_active_buffers.erase(it);
            return;
        }
    }
}

bool buffer_is_active(uint64_t handle) {
    std::lock_guard<std::mutex> lock(g_active_mutex);
    return std::find(g_active_buffers.begin(), g_active_buffers.end(), handle) != g_active_buffers.end();
}

struct LogState {
    std::mutex mutex;
    std::condition_variable cv;
    int warnings = 0;
    int errors = 0;
    std::string message;
    std::vector<uint64_t> done_tokens;
    std::vector<std::string> callback_order;
    std::vector<EffectRecord> effects;
    std::thread::id ready_thread;
    asagiri_vulkan_handle ready_handle = 0;
    uint32_t ready_handle_count = 0;
    int ready_count = 0;
    bool texture_present = false;
    uint64_t texture_address = 0;
    uint32_t texture_generation = 0;
    uint32_t texture_width = 0;
    uint32_t texture_height = 0;
    asagiri_texture_desc texture_desc{};
    float render_scale = 1.0f;
    bool texture_b_present = false;
    uint64_t texture_b_address = 0;
    uint32_t texture_b_generation = 0;
    asagiri_texture_desc texture_b_desc{};

    int error_count() {
        std::lock_guard<std::mutex> lock(mutex);
        return errors;
    }

    int warning_count() {
        std::lock_guard<std::mutex> lock(mutex);
        return warnings;
    }

    std::string last_message() {
        std::lock_guard<std::mutex> lock(mutex);
        return message;
    }

    bool wait_for_done(uint64_t token) {
        std::unique_lock<std::mutex> lock(mutex);
        return cv.wait_for(lock, std::chrono::seconds(kWaitTimeoutSeconds), [this, token] {
            return std::find(done_tokens.begin(), done_tokens.end(), token) != done_tokens.end();
        });
    }

    bool wait_for_ready(int count) {
        std::unique_lock<std::mutex> lock(mutex);
        return cv.wait_for(lock, std::chrono::seconds(kWaitTimeoutSeconds),
                           [this, count] { return ready_count >= count; });
    }

    std::vector<EffectRecord> effects_copy() {
        std::lock_guard<std::mutex> lock(mutex);
        return effects;
    }

    std::vector<std::string> order_copy() {
        std::lock_guard<std::mutex> lock(mutex);
        return callback_order;
    }

    std::thread::id ready_thread_copy() {
        std::lock_guard<std::mutex> lock(mutex);
        return ready_thread;
    }

    asagiri_vulkan_handle ready_handle_copy() {
        std::lock_guard<std::mutex> lock(mutex);
        return ready_handle;
    }

    uint32_t ready_handle_count_copy() {
        std::lock_guard<std::mutex> lock(mutex);
        return ready_handle_count;
    }
};

void* dummy_memory_find(void*, uint64_t, uint64_t) { return nullptr; }

void* dummy_memory_find_run(void*, uint64_t, uint64_t, uint64_t* out_length) {
    if (out_length != nullptr) { *out_length = 0; }
    return nullptr;
}

bool test_object_find(void* user_data, uint64_t address, uint64_t generation, asagiri_object_desc* out) {
    LogState* state = static_cast<LogState*>(user_data);
    if (state == nullptr || out == nullptr) { return false; }
    std::lock_guard<std::mutex> lock(state->mutex);
    asagiri_texture_desc* data = nullptr;
    if (state->texture_present && address == state->texture_address && generation == state->texture_generation) {
        data = &state->texture_desc;
    } else if (state->texture_b_present && address == state->texture_b_address &&
               generation == state->texture_b_generation) {
        data = &state->texture_b_desc;
    }
    if (data == nullptr) { return false; }
    out->size = sizeof(*out);
    out->version = ASAGIRI_INTERFACE_VERSION;
    out->kind = ASAGIRI_OBJECT_TEXTURE;
    out->data = data;
    out->data_size = sizeof(*data);
    return true;
}

asagiri_result dummy_shader_get(void*, uint64_t, uint64_t, uint32_t, asagiri_shader*) {
    return ASAGIRI_RESULT_UNSUPPORTED;
}

void on_submission_done(void* user_data, uint64_t sync_token) {
    LogState* state = static_cast<LogState*>(user_data);
    std::lock_guard<std::mutex> lock(state->mutex);
    state->done_tokens.push_back(sync_token);
    state->cv.notify_all();
}

void dummy_frame_done(void*, uint64_t) {}

void on_effect_point(void* user_data, const char* point_name, asagiri_vulkan_handle command_buffer,
                     const asagiri_target* targets, uint32_t target_count) {
    LogState* state = static_cast<LogState*>(user_data);
    EffectRecord record;
    record.point_name = point_name != nullptr ? point_name : "";
    record.command_buffer = command_buffer;
    record.buffer_active = buffer_is_active(command_buffer);
    record.target_count = target_count;
    record.targets_null = target_count != 0 && targets == nullptr;
    record.thread = std::this_thread::get_id();
    if (targets != nullptr) {
        for (uint32_t i = 0; i < target_count; ++i) {
            record.names.push_back(targets[i].name != nullptr ? targets[i].name : "");
            record.images.push_back(targets[i].image);
            record.semaphores.push_back(targets[i].semaphore);
            record.widths.push_back(targets[i].width);
            record.heights.push_back(targets[i].height);
        }
    }
    std::lock_guard<std::mutex> lock(state->mutex);
    state->callback_order.push_back("effect");
    state->effects.push_back(std::move(record));
}

void on_log(void* user_data, asagiri_log_level level, const char* message) {
    LogState* state = static_cast<LogState*>(user_data);
    std::lock_guard<std::mutex> lock(state->mutex);
    if (level == ASAGIRI_LOG_WARNING) { state->warnings++; }
    if (level == ASAGIRI_LOG_ERROR) { state->errors++; }
    if (message != nullptr) { state->message = message; }
}

void on_command_buffers_ready(void* user_data, uint64_t sync_token, const asagiri_vulkan_handle* handles,
                              uint32_t handle_count) {
    (void)sync_token;
    LogState* state = static_cast<LogState*>(user_data);
    std::lock_guard<std::mutex> lock(state->mutex);
    state->callback_order.push_back("ready");
    state->ready_thread = std::this_thread::get_id();
    state->ready_handle_count = handle_count;
    state->ready_handle = handle_count != 0 && handles != nullptr ? handles[0] : 0;
    state->ready_count++;
    state->cv.notify_all();
}

asagiri_result dummy_submit_readback(void*, asagiri_vulkan_handle, asagiri_vulkan_handle) {
    return ASAGIRI_RESULT_OK;
}

void dummy_range_gpu_written(void*, uint64_t, uint64_t) {}

VkResult VKAPI_CALL fake_create_command_pool(VkDevice, const VkCommandPoolCreateInfo*,
                                             const VkAllocationCallbacks*, VkCommandPool* out_pool) {
    if (out_pool != nullptr) { *out_pool = reinterpret_cast<VkCommandPool>(static_cast<uintptr_t>(1)); }
    return VK_SUCCESS;
}

void VKAPI_CALL fake_destroy_command_pool(VkDevice, VkCommandPool, const VkAllocationCallbacks*) {}

VkResult VKAPI_CALL fake_allocate_command_buffers(VkDevice, const VkCommandBufferAllocateInfo* info,
                                                  VkCommandBuffer* out_buffers) {
    if (info == nullptr || out_buffers == nullptr) { return VK_ERROR_INITIALIZATION_FAILED; }
    for (uint32_t i = 0; i < info->commandBufferCount; ++i) {
        out_buffers[i] = reinterpret_cast<VkCommandBuffer>(static_cast<uintptr_t>(0x9000u + i));
    }
    return VK_SUCCESS;
}

void VKAPI_CALL fake_free_command_buffers(VkDevice, VkCommandPool, uint32_t, const VkCommandBuffer*) {}

std::atomic<int> g_fail_begin_command_buffer{0};

VkResult VKAPI_CALL fake_begin_command_buffer(VkCommandBuffer buffer, const VkCommandBufferBeginInfo*) {
    if (g_fail_begin_command_buffer.exchange(0) > 0) { return VK_ERROR_OUT_OF_HOST_MEMORY; }
    mark_buffer_active(buffer);
    return VK_SUCCESS;
}

VkResult VKAPI_CALL fake_end_command_buffer(VkCommandBuffer buffer) {
    mark_buffer_inactive(buffer);
    return VK_SUCCESS;
}

std::atomic<bool> g_hold_completions{false};

VkResult VKAPI_CALL fake_wait_for_fences(VkDevice, uint32_t, const VkFence*, VkBool32, uint64_t) {
    while (g_hold_completions.load()) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
    return VK_SUCCESS;
}

struct FakeCreatedImage {
    VkImage image = VK_NULL_HANDLE;
    VkImageType image_type = VK_IMAGE_TYPE_2D;
    VkImageTiling tiling = VK_IMAGE_TILING_OPTIMAL;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0;
    uint32_t height = 0;
    VkImageUsageFlags usage = 0;
};

struct FakeAllocation {
    VkDeviceMemory memory = VK_NULL_HANDLE;
    uint32_t memory_type_index = 0;
};

struct FakeBarrierRecord {
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    VkImageMemoryBarrier barrier{};
};

std::mutex g_fake_vk_mutex;
std::vector<FakeCreatedImage> g_created_images;
std::vector<FakeAllocation> g_allocations;
std::vector<VkImage> g_destroyed_images;
std::vector<VkDeviceMemory> g_freed_memories;
std::vector<std::pair<VkImage, VkDeviceMemory>> g_image_memory;
std::vector<FakeBarrierRecord> g_barrier_records;
uint64_t g_next_fake_image = 0x110000;
uint64_t g_next_fake_buffer = 0x180000;
uint64_t g_next_fake_memory = 0x210000;
std::atomic<int> g_fail_allocate_memory{0};
std::atomic<int> g_fail_bind_image_memory{0};

void reset_fake_vk() {
    std::lock_guard<std::mutex> lock(g_fake_vk_mutex);
    g_created_images.clear();
    g_allocations.clear();
    g_destroyed_images.clear();
    g_freed_memories.clear();
    g_image_memory.clear();
    g_barrier_records.clear();
    g_next_fake_image = 0x110000;
    g_next_fake_buffer = 0x180000;
    g_next_fake_memory = 0x210000;
    g_fail_allocate_memory.store(0);
    g_fail_bind_image_memory.store(0);
    g_hold_completions.store(false);
}

VkResult VKAPI_CALL fake_create_buffer(VkDevice, const VkBufferCreateInfo*, const VkAllocationCallbacks*, VkBuffer* out) {
    if (!out) { return VK_ERROR_INITIALIZATION_FAILED; }
    std::lock_guard lock(g_fake_vk_mutex);
    *out = reinterpret_cast<VkBuffer>(static_cast<uintptr_t>(g_next_fake_buffer++));
    return VK_SUCCESS;
}

void VKAPI_CALL fake_destroy_buffer(VkDevice, VkBuffer, const VkAllocationCallbacks*) {}

void VKAPI_CALL fake_get_buffer_memory_requirements(VkDevice, VkBuffer, VkMemoryRequirements* out) {
    if (!out) { return; }
    out->size = 0x1000;
    out->alignment = 0x1000;
    out->memoryTypeBits = 0xffu;
}

VkResult VKAPI_CALL fake_create_image(VkDevice, const VkImageCreateInfo* info, const VkAllocationCallbacks*,
                                      VkImage* out_image) {
    if (info == nullptr || out_image == nullptr) { return VK_ERROR_INITIALIZATION_FAILED; }
    std::lock_guard<std::mutex> lock(g_fake_vk_mutex);
    FakeCreatedImage record;
    record.image = reinterpret_cast<VkImage>(static_cast<uintptr_t>(g_next_fake_image++));
    record.image_type = info->imageType;
    record.tiling = info->tiling;
    record.format = info->format;
    record.width = info->extent.width;
    record.height = info->extent.height;
    record.usage = info->usage;
    g_created_images.push_back(record);
    *out_image = record.image;
    return VK_SUCCESS;
}

void VKAPI_CALL fake_destroy_image(VkDevice, VkImage image, const VkAllocationCallbacks*) {
    std::lock_guard<std::mutex> lock(g_fake_vk_mutex);
    g_destroyed_images.push_back(image);
}

void VKAPI_CALL fake_get_image_memory_requirements(VkDevice, VkImage, VkMemoryRequirements* out_requirements) {
    if (out_requirements == nullptr) { return; }
    out_requirements->size = 0x1000;
    out_requirements->alignment = 0x1000;
    out_requirements->memoryTypeBits = 0xFFu;
}

VkResult VKAPI_CALL fake_allocate_memory(VkDevice, const VkMemoryAllocateInfo* info,
                                         const VkAllocationCallbacks*, VkDeviceMemory* out_memory) {
    if (g_fail_allocate_memory.exchange(0) > 0) { return VK_ERROR_OUT_OF_DEVICE_MEMORY; }
    if (info == nullptr || out_memory == nullptr) { return VK_ERROR_INITIALIZATION_FAILED; }
    std::lock_guard<std::mutex> lock(g_fake_vk_mutex);
    FakeAllocation record;
    record.memory = reinterpret_cast<VkDeviceMemory>(static_cast<uintptr_t>(g_next_fake_memory++));
    record.memory_type_index = info->memoryTypeIndex;
    g_allocations.push_back(record);
    *out_memory = record.memory;
    return VK_SUCCESS;
}

void VKAPI_CALL fake_free_memory(VkDevice, VkDeviceMemory memory, const VkAllocationCallbacks*) {
    std::lock_guard<std::mutex> lock(g_fake_vk_mutex);
    g_freed_memories.push_back(memory);
}

VkResult VKAPI_CALL fake_bind_image_memory(VkDevice, VkImage image, VkDeviceMemory memory, VkDeviceSize) {
    if (g_fail_bind_image_memory.exchange(0) > 0) { return VK_ERROR_OUT_OF_DEVICE_MEMORY; }
    std::lock_guard<std::mutex> lock(g_fake_vk_mutex);
    g_image_memory.emplace_back(image, memory);
    return VK_SUCCESS;
}

void VKAPI_CALL fake_cmd_pipeline_barrier(VkCommandBuffer command_buffer, VkPipelineStageFlags, VkPipelineStageFlags,
                                          VkDependencyFlags, uint32_t memory_barrier_count,
                                          const VkMemoryBarrier*, uint32_t buffer_memory_barrier_count,
                                          const VkBufferMemoryBarrier*, uint32_t image_memory_barrier_count,
                                          const VkImageMemoryBarrier* image_memory_barriers) {
    (void)memory_barrier_count;
    (void)buffer_memory_barrier_count;
    std::lock_guard<std::mutex> lock(g_fake_vk_mutex);
    if (image_memory_barriers == nullptr) { return; }
    for (uint32_t i = 0; i < image_memory_barrier_count; ++i) {
        FakeBarrierRecord record;
        record.command_buffer = command_buffer;
        record.barrier = image_memory_barriers[i];
        g_barrier_records.push_back(record);
    }
}

std::vector<FakeCreatedImage> fake_created_images_copy() {
    std::lock_guard<std::mutex> lock(g_fake_vk_mutex);
    return g_created_images;
}

bool fake_image_destroyed(VkImage image);

size_t fake_image_count(uint32_t width, uint32_t height) {
    const auto images = fake_created_images_copy();
    return static_cast<size_t>(std::count_if(images.begin(), images.end(), [&](const FakeCreatedImage& image) {
        return image.width == width && image.height == height;
    }));
}

VkImage fake_find_image(uint32_t width, uint32_t height) {
    const auto images = fake_created_images_copy();
    const auto it = std::find_if(images.begin(), images.end(), [&](const FakeCreatedImage& image) {
        return image.width == width && image.height == height;
    });
    return it == images.end() ? VK_NULL_HANDLE : it->image;
}

std::vector<FakeAllocation> fake_allocations_copy() {
    std::lock_guard<std::mutex> lock(g_fake_vk_mutex);
    return g_allocations;
}

std::vector<FakeBarrierRecord> fake_barrier_records_copy() {
    std::lock_guard<std::mutex> lock(g_fake_vk_mutex);
    return g_barrier_records;
}

VkDeviceMemory fake_memory_for_image(VkImage image) {
    std::lock_guard<std::mutex> lock(g_fake_vk_mutex);
    for (const auto& entry : g_image_memory) {
        if (entry.first == image) { return entry.second; }
    }
    return VK_NULL_HANDLE;
}

bool fake_image_destroyed(VkImage image) {
    std::lock_guard<std::mutex> lock(g_fake_vk_mutex);
    return std::find(g_destroyed_images.begin(), g_destroyed_images.end(), image) != g_destroyed_images.end();
}

size_t fake_freed_count() {
    std::lock_guard<std::mutex> lock(g_fake_vk_mutex);
    return g_freed_memories.size();
}

bool fake_memory_freed(VkDeviceMemory memory) {
    std::lock_guard<std::mutex> lock(g_fake_vk_mutex);
    return std::find(g_freed_memories.begin(), g_freed_memories.end(), memory) != g_freed_memories.end();
}

asagiri* create_instance(LogState& state, uint32_t device_memory_type = kTestDeviceMemoryType,
                         asagiri_result expected = ASAGIRI_RESULT_OK) {
    asagiri_create_info info{};
    info.size = sizeof(info);
    info.version = ASAGIRI_INTERFACE_VERSION;
    info.device = 1;
    info.queue = 1;
    info.queue_family_index = 0;
    info.host_memory_type_index = 0;
    info.host_memory_coherent = 1;
    info.device_memory_type_index = device_memory_type;
    info.render_scale = state.render_scale;
    info.settings.size = sizeof(info.settings);
    info.settings.version = ASAGIRI_INTERFACE_VERSION;
    info.settings.flags = 0;
    info.callbacks.size = sizeof(info.callbacks);
    info.callbacks.version = ASAGIRI_INTERFACE_VERSION;
    info.callbacks.memory_find = dummy_memory_find;
    info.callbacks.memory_find_run = dummy_memory_find_run;
    info.callbacks.object_find = test_object_find;
    info.callbacks.shader_get = dummy_shader_get;
    info.callbacks.submission_done = on_submission_done;
    info.callbacks.frame_done = dummy_frame_done;
    info.callbacks.effect_point = on_effect_point;
    info.callbacks.log = on_log;
    info.callbacks.command_buffers_ready = on_command_buffers_ready;
    info.callbacks.submit_readback = dummy_submit_readback;
    info.callbacks.range_gpu_written = dummy_range_gpu_written;
    info.user_data = &state;
    asagiri* instance = nullptr;
    expect_result("create(valid)", asagiri_create(&info, &instance), expected);
    expect_true("create result sets expected instance", (instance != nullptr) == (expected == ASAGIRI_RESULT_OK));
    return instance;
}

asagiri_target make_target(const char* name) {
    asagiri_target target{};
    target.size = sizeof(target);
    target.version = ASAGIRI_INTERFACE_VERSION;
    target.name = name;
    return target;
}

constexpr uint32_t kOpEffectPoint = 0x100u;
constexpr uint32_t kOpBindTargetName = 0x101u;

void put_u32_le(std::vector<uint8_t>& out, size_t offset, uint32_t value) {
    out[offset] = static_cast<uint8_t>(value & 0xFFu);
    out[offset + 1] = static_cast<uint8_t>((value >> 8) & 0xFFu);
    out[offset + 2] = static_cast<uint8_t>((value >> 16) & 0xFFu);
    out[offset + 3] = static_cast<uint8_t>((value >> 24) & 0xFFu);
}

void put_u64_le(std::vector<uint8_t>& out, size_t offset, uint64_t value) {
    put_u32_le(out, offset, static_cast<uint32_t>(value & 0xFFFFFFFFu));
    put_u32_le(out, offset + 4, static_cast<uint32_t>(value >> 32));
}

void append_u32_le(std::vector<uint8_t>& out, uint32_t value) {
    out.push_back(static_cast<uint8_t>(value & 0xFFu));
    out.push_back(static_cast<uint8_t>((value >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>((value >> 16) & 0xFFu));
    out.push_back(static_cast<uint8_t>((value >> 24) & 0xFFu));
}

void append_synthetic_entry(std::vector<uint8_t>& list, uint32_t code, const std::vector<uint8_t>& payload) {
    append_u32_le(list, code);
    append_u32_le(list, static_cast<uint32_t>(payload.size()));
    append_u32_le(list, static_cast<uint32_t>(payload.size()));
    append_u32_le(list, 0u);
    list.insert(list.end(), payload.begin(), payload.end());
}

std::vector<uint8_t> make_effect_point_payload(const char* point_name) {
    const size_t name_len = std::strlen(point_name);
    std::vector<uint8_t> payload(8 + name_len, 0);
    put_u32_le(payload, 0, static_cast<uint32_t>(name_len));
    std::memcpy(payload.data() + 8, point_name, name_len);
    while (payload.size() % 8 != 0) { payload.push_back(0); }
    return payload;
}

std::vector<uint8_t> make_bind_target_name_payload(const char* target_name, uint64_t texture, uint32_t generation) {
    const size_t name_len = std::strlen(target_name);
    std::vector<uint8_t> payload(16 + name_len, 0);
    put_u64_le(payload, 0, texture);
    put_u32_le(payload, 8, generation);
    put_u32_le(payload, 12, static_cast<uint32_t>(name_len));
    std::memcpy(payload.data() + 16, target_name, name_len);
    while (payload.size() % 8 != 0) { payload.push_back(0); }
    return payload;
}

asagiri_result submit_command_list(asagiri* instance, const std::vector<uint8_t>& bytes, uint64_t token,
                                   asagiri_vulkan_handle fence) {
    asagiri_command_list list{};
    list.size = sizeof(list);
    list.version = ASAGIRI_INTERFACE_VERSION;
    list.data = bytes.empty() ? nullptr : bytes.data();
    list.length = bytes.size();
    asagiri_submission submission{};
    submission.size = sizeof(submission);
    submission.version = ASAGIRI_INTERFACE_VERSION;
    submission.command_lists = &list;
    submission.command_list_count = 1;
    submission.sync_token = token;
    submission.frame_number = 0;
    submission.completion_fence = fence;
    submission.is_frame_last = 0;
    const char* reason = nullptr;
    return asagiri_submission_submit(instance, &submission, &reason);
}

asagiri_result submit_command_list_target(asagiri* instance, const std::vector<uint8_t>& bytes, uint64_t token,
                                          asagiri_vulkan_handle fence, const char* target_name,
                                          uint32_t entry_layout, uint32_t exit_layout) {
    asagiri_command_list list{};
    list.size = sizeof(list);
    list.version = ASAGIRI_INTERFACE_VERSION;
    list.data = bytes.empty() ? nullptr : bytes.data();
    list.length = bytes.size();
    asagiri_submission_target target{};
    target.size = sizeof(target);
    target.version = ASAGIRI_INTERFACE_VERSION;
    target.name = target_name;
    target.entry_layout = entry_layout;
    target.exit_layout = exit_layout;
    asagiri_submission submission{};
    submission.size = sizeof(submission);
    submission.version = ASAGIRI_INTERFACE_VERSION;
    submission.command_lists = &list;
    submission.command_list_count = 1;
    submission.sync_token = token;
    submission.frame_number = 0;
    submission.completion_fence = fence;
    submission.is_frame_last = 0;
    submission.targets = &target;
    submission.target_count = 1;
    const char* reason = nullptr;
    return asagiri_submission_submit(instance, &submission, &reason);
}

void set_texture_desc(LogState& state, uint64_t address, uint32_t generation, uint32_t format, uint32_t width,
                      uint32_t height, uint8_t depth_stencil) {
    state.texture_address = address;
    state.texture_generation = generation;
    state.texture_desc = asagiri_texture_desc{};
    state.texture_desc.size = sizeof(asagiri_texture_desc);
    state.texture_desc.version = ASAGIRI_INTERFACE_VERSION;
    state.texture_desc.address = address;
    state.texture_desc.pool_generation = generation;
    state.texture_desc.format = format;
    state.texture_desc.target = 1;
    state.texture_desc.width = width;
    state.texture_desc.height = height;
    state.texture_desc.levels = 1;
    state.texture_desc.samples = 1;
    state.texture_desc.depth_stencil = depth_stencil;
}

void test_bind_target_and_effect_point() {
    reset_fake_vk();
    LogState state;
    state.texture_present = true;
    set_texture_desc(state, 0x10000, 7, 0x25, 1280, 720, 0);
    asagiri* instance = create_instance(state);
    if (instance == nullptr) { return; }
    const std::thread::id main_thread = std::this_thread::get_id();

    std::vector<uint8_t> list_a;
    append_synthetic_entry(list_a, kOpBindTargetName,
                           make_bind_target_name_payload("scene_color", 0x10000, 7));
    append_synthetic_entry(list_a, kOpEffectPoint, make_effect_point_payload("post_lit_ao"));
    expect_result("submit bind and effect", submit_command_list(instance, list_a, 51, 0x55550051), ASAGIRI_RESULT_OK);
    expect_true("bind submission done arrives", state.wait_for_done(51));

    asagiri_vulkan_handle created_image = 0;
    {
        const std::vector<EffectRecord> effects = state.effects_copy();
        expect_true("bind+effect fires one effect point", effects.size() == 1);
        if (!effects.empty()) {
            const EffectRecord& effect = effects[0];
            expect_true("effect point name is post_lit_ao", effect.point_name == "post_lit_ao");
            expect_true("effect point command buffer is active",
                        effect.command_buffer != 0 && effect.buffer_active);
            expect_true("effect point command buffer matches ready handle",
                        effect.command_buffer == state.ready_handle_copy() && state.ready_handle_count_copy() == 1);
            expect_true("effect point runs on asagiri thread",
                        effect.thread != main_thread && effect.thread == state.ready_thread_copy());
            expect_true("bind target is in effect targets", effect.target_count == 1 && !effect.targets_null);
            if (effect.target_count == 1) {
                created_image = effect.images[0];
                expect_true("bind target name", effect.names[0] == "scene_color");
                expect_true("bind target has created image", created_image != 0);
                expect_true("bind target has semaphore 0", effect.semaphores[0] == 0);
                expect_true("bind target width from object_find", effect.widths[0] == 1280u);
                expect_true("bind target height from object_find", effect.heights[0] == 720u);
            }
        }
        const std::vector<std::string> order = state.order_copy();
        expect_true("effect point fires before command_buffers_ready",
                    order.size() == 2 && order[0] == "effect" && order[1] == "ready");
    }

    asagiri_target bound = make_target("scene_color");
    expect_result("acquire bound scene_color", asagiri_target_acquire(instance, &bound), ASAGIRI_RESULT_OK);
    expect_true("acquire returns created image", created_image != 0 && bound.image == created_image);
    expect_true("acquire returns semaphore 0", bound.semaphore == 0);
    expect_true("acquire returns width", bound.width == 1280u);
    expect_true("acquire returns height", bound.height == 720u);
    expect_true("acquire returns undefined layout", bound.layout == VK_IMAGE_LAYOUT_UNDEFINED);
    bound.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    expect_result("release bound scene_color", asagiri_target_release(instance, &bound), ASAGIRI_RESULT_OK);

    constexpr asagiri_vulkan_handle kMockImage = 0x11110001;
    constexpr asagiri_vulkan_handle kPresentImage = 0x22220002;
    expect_result("register mock scene_color",
                  asagiri_test_target_register(instance, "scene_color", kMockImage, 0x9999, 3, 10, 10),
                  ASAGIRI_RESULT_OK);
    expect_result("register mock present",
                  asagiri_test_target_register(instance, ASAGIRI_TARGET_PRESENT, kPresentImage, 0, 2, 640, 480),
                  ASAGIRI_RESULT_OK);

    std::vector<uint8_t> list_b;
    append_synthetic_entry(list_b, kOpBindTargetName,
                           make_bind_target_name_payload("scene_color", 0x10000, 7));
    append_synthetic_entry(list_b, kOpEffectPoint, make_effect_point_payload("post_lit_ao"));
    expect_result("submit bind and effect with mock image", submit_command_list(instance, list_b, 52, 0x55550052),
                  ASAGIRI_RESULT_OK);
    expect_true("mock bind submission done arrives", state.wait_for_done(52));

    {
        const std::vector<EffectRecord> effects = state.effects_copy();
        expect_true("second submission fires effect point", effects.size() == 2);
        if (effects.size() == 2) {
            const EffectRecord& effect = effects[1];
            expect_true("second effect point name is post_lit_ao", effect.point_name == "post_lit_ao");
            expect_true("second effect point has active cb",
                        effect.command_buffer != 0 && effect.buffer_active &&
                            effect.command_buffer == state.ready_handle_copy());
            expect_true("effect point sees all registered targets",
                        effect.target_count == 2 && !effect.targets_null);
            if (effect.target_count == 2) {
                expect_true("first target is scene_color", effect.names[0] == "scene_color");
                expect_true("first target has cached image", created_image != 0 && effect.images[0] == created_image);
                expect_true("first target semaphore is 0", effect.semaphores[0] == 0);
                expect_true("first target updated width", effect.widths[0] == 1280u);
                expect_true("first target updated height", effect.heights[0] == 720u);
                expect_true("second target is present", effect.names[1] == ASAGIRI_TARGET_PRESENT);
                expect_true("second target image", effect.images[1] == kPresentImage);
                expect_true("second target semaphore is 0", effect.semaphores[1] == 0);
            }
        }
        const std::vector<std::string> order = state.order_copy();
        expect_true("effect point before command_buffers_ready for second submit",
                    order.size() == 4 && order[2] == "effect" && order[3] == "ready");
    }

    asagiri_target acquired = make_target("scene_color");
    expect_result("acquire scene_color after rebind", asagiri_target_acquire(instance, &acquired), ASAGIRI_RESULT_OK);
    expect_true("acquire returns cached image", created_image != 0 && acquired.image == created_image);
    expect_true("acquire returns semaphore 0", acquired.semaphore == 0);
    expect_true("acquire returns imported layout", acquired.layout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    expect_true("acquire returns width", acquired.width == 1280);
    expect_true("acquire returns height", acquired.height == 720);
    acquired.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    expect_result("release scene_color after rebind", asagiri_target_release(instance, &acquired), ASAGIRI_RESULT_OK);

    const int warnings_before = state.warning_count();
    std::vector<uint8_t> list_c;
    append_synthetic_entry(list_c, kOpBindTargetName, make_bind_target_name_payload("missing_target", 0x9999, 1));
    append_synthetic_entry(list_c, kOpEffectPoint, make_effect_point_payload("post_lit_ao"));
    expect_result("submit missing bind", submit_command_list(instance, list_c, 53, 0x55550053), ASAGIRI_RESULT_OK);
    expect_true("missing bind submission done arrives", state.wait_for_done(53));
    expect_true("missing bind logs one warning", state.warning_count() == warnings_before + 1);
    {
        const std::vector<EffectRecord> effects = state.effects_copy();
        expect_true("missing bind still fires effect point", effects.size() == 3);
        if (effects.size() == 3) {
            expect_true("missing bind skips target", effects[2].target_count == 2);
            for (const std::string& name : effects[2].names) {
                expect_true("missing target absent", name != "missing_target");
            }
        }
    }
    asagiri_target missing = make_target("missing_target");
    expect_result("acquire missing target", asagiri_target_acquire(instance, &missing), ASAGIRI_RESULT_UNSUPPORTED);
    expect_result("destroy", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
}

void test_skipped_list_does_not_shift_target_bindings() {
    reset_fake_vk();
    LogState state;
    state.texture_present = true;
    set_texture_desc(state, 0x20000, 1, 0x25, 100, 50, 0);
    state.texture_b_present = true;
    state.texture_b_address = 0x30000;
    state.texture_b_generation = 2;
    state.texture_b_desc = asagiri_texture_desc{};
    state.texture_b_desc.size = sizeof(asagiri_texture_desc);
    state.texture_b_desc.version = ASAGIRI_INTERFACE_VERSION;
    state.texture_b_desc.address = 0x30000;
    state.texture_b_desc.pool_generation = 2;
    state.texture_b_desc.format = 0x25;
    state.texture_b_desc.width = 640;
    state.texture_b_desc.height = 360;
    state.texture_b_desc.levels = 1;
    state.texture_b_desc.samples = 1;
    asagiri* instance = create_instance(state);
    if (instance == nullptr) { return; }

    std::vector<uint8_t> list0;
    append_synthetic_entry(list0, kOpBindTargetName,
                           make_bind_target_name_payload("skipped_color", 0x20000, 1));
    append_synthetic_entry(list0, kOpEffectPoint, make_effect_point_payload("skipped_point"));
    std::vector<uint8_t> list1;
    append_synthetic_entry(list1, kOpBindTargetName,
                           make_bind_target_name_payload("kept_color", 0x30000, 2));
    append_synthetic_entry(list1, kOpEffectPoint, make_effect_point_payload("kept_point"));

    asagiri_command_list lists[2]{};
    lists[0].size = sizeof(lists[0]);
    lists[0].version = ASAGIRI_INTERFACE_VERSION;
    lists[0].data = list0.data();
    lists[0].length = list0.size();
    lists[1].size = sizeof(lists[1]);
    lists[1].version = ASAGIRI_INTERFACE_VERSION;
    lists[1].data = list1.data();
    lists[1].length = list1.size();
    asagiri_submission submission{};
    submission.size = sizeof(submission);
    submission.version = ASAGIRI_INTERFACE_VERSION;
    submission.command_lists = lists;
    submission.command_list_count = 2;
    submission.sync_token = 61;
    submission.frame_number = 0;
    submission.completion_fence = 0x55550061;
    submission.is_frame_last = 0;
    const char* reason = nullptr;
    g_fail_begin_command_buffer.store(1);
    expect_result("submit two lists with first begin failure", asagiri_submission_submit(instance, &submission, &reason),
                  ASAGIRI_RESULT_OK);
    expect_true("skipped list submission done arrives", state.wait_for_done(61));
    g_fail_begin_command_buffer.store(0);

    // All lists share one primary. A begin failure rejects the entire recording.
    expect_true("failed begin has no ready buffer", state.ready_handle_count_copy() == 0);
    expect_true("failed begin has no effects", state.effects_copy().empty());
    expect_result("destroy failed recorder", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
    instance = create_instance(state);
    if (!instance) { return; }
    expect_result("record surviving list", submit_command_list(instance, list1, 62, 0x55550062), ASAGIRI_RESULT_OK);
    expect_true("surviving list retires", state.wait_for_done(62));
    expect_true("surviving list yields one ready buffer", state.ready_handle_count_copy() == 1);
    const std::vector<EffectRecord> effects = state.effects_copy();
    expect_true("skipped list does not fire its effect point", effects.size() == 1);
    if (effects.size() == 1) {
        const EffectRecord& effect = effects[0];
        expect_true("second list fires its effect point", effect.point_name == "kept_point");
        expect_true("second list effect has one target", effect.target_count == 1 && !effect.targets_null);
        if (effect.target_count == 1) {
            expect_true("second list applies own target name", effect.names[0] == "kept_color");
            expect_true("second list applies own target width", effect.widths[0] == 640u);
            expect_true("second list applies own target height", effect.heights[0] == 360u);
        }
    }
    // Two valid lists share one active primary, preserving the binding at each point.
    submission.sync_token = 63;
    submission.completion_fence = 0x55550063;
    expect_result("submit both lists", asagiri_submission_submit(instance, &submission, &reason), ASAGIRI_RESULT_OK);
    expect_true("both lists retired", state.wait_for_done(63));
    const auto both = state.effects_copy();
    expect_true("one command buffer retains both effect points", state.ready_handle_count_copy() == 1 &&
                both.size() == 3 && both[1].point_name == "skipped_point" && both[2].point_name == "kept_point" &&
                both[1].command_buffer == both[2].command_buffer && both[1].target_count == 2 &&
                both[1].widths[1] == 100 && both[2].widths[0] == 640);
    expect_result("destroy", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
}

void test_acquire_zero_image_refusal() {
    LogState state;
    asagiri* instance = create_instance(state);
    if (instance == nullptr) { return; }
    expect_result("register zero image target",
                  asagiri_test_target_register(instance, ASAGIRI_TARGET_PRESENT, 0, 0x1234, 5, 64, 64),
                  ASAGIRI_RESULT_OK);
    const int errors_before = state.error_count();
    asagiri_target target = make_target(ASAGIRI_TARGET_PRESENT);
    expect_result("acquire zero image target", asagiri_target_acquire(instance, &target),
                  ASAGIRI_RESULT_UNSUPPORTED);
    expect_true("zero image refusal changes nothing",
                target.image == 0 && target.semaphore == 0 && target.layout == 0 && target.width == 0 &&
                    target.height == 0);
    expect_true("zero image refusal logs one error", state.error_count() == errors_before + 1);
    expect_true("zero image refusal logs no warning", state.warning_count() == 0);
    expect_true("zero image refusal message contains reason",
                state.last_message().find("image") != std::string::npos);
    expect_result("destroy", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
    expect_true("zero image refusal keeps target not acquired", state.warning_count() == 0);
}

void test_validation_and_unknown_target() {
    LogState state;
    asagiri* instance = create_instance(state);
    if (instance == nullptr) { return; }
    asagiri_target valid = make_target(ASAGIRI_TARGET_PRESENT);

    expect_result("acquire(NULL instance)", asagiri_target_acquire(nullptr, &valid),
                  ASAGIRI_RESULT_INVALID_ARGUMENT);
    expect_result("release(NULL instance)", asagiri_target_release(nullptr, &valid),
                  ASAGIRI_RESULT_INVALID_ARGUMENT);
    expect_result("acquire(NULL target)", asagiri_target_acquire(instance, nullptr),
                  ASAGIRI_RESULT_INVALID_ARGUMENT);
    expect_result("release(NULL target)", asagiri_target_release(instance, nullptr),
                  ASAGIRI_RESULT_INVALID_ARGUMENT);

    asagiri_target bad_size = make_target(ASAGIRI_TARGET_PRESENT);
    bad_size.size = static_cast<uint32_t>(sizeof(bad_size) - 1);
    expect_result("acquire(bad size)", asagiri_target_acquire(instance, &bad_size),
                  ASAGIRI_RESULT_INVALID_ARGUMENT);
    expect_result("release(bad size)", asagiri_target_release(instance, &bad_size),
                  ASAGIRI_RESULT_INVALID_ARGUMENT);

    asagiri_target bad_version = make_target(ASAGIRI_TARGET_PRESENT);
    bad_version.version = ASAGIRI_INTERFACE_VERSION + 1u;
    expect_result("acquire(bad version)", asagiri_target_acquire(instance, &bad_version),
                  ASAGIRI_RESULT_INVALID_ARGUMENT);
    expect_result("release(bad version)", asagiri_target_release(instance, &bad_version),
                  ASAGIRI_RESULT_INVALID_ARGUMENT);

    asagiri_target null_name = make_target(nullptr);
    expect_result("acquire(NULL name)", asagiri_target_acquire(instance, &null_name),
                  ASAGIRI_RESULT_INVALID_ARGUMENT);
    expect_result("release(NULL name)", asagiri_target_release(instance, &null_name),
                  ASAGIRI_RESULT_INVALID_ARGUMENT);

    asagiri_target unknown = make_target(ASAGIRI_TARGET_SHADOW_MASK);
    expect_result("acquire(unknown)", asagiri_target_acquire(instance, &unknown), ASAGIRI_RESULT_UNSUPPORTED);
    expect_result("release(unknown)", asagiri_target_release(instance, &unknown), ASAGIRI_RESULT_UNSUPPORTED);
    expect_true("unknown acquire leaves fields unchanged",
                unknown.image == 0 && unknown.semaphore == 0 && unknown.layout == 0 && unknown.width == 0 &&
                    unknown.height == 0);
    expect_true("invalid calls log one error each", state.error_count() == 10);
    expect_true("invalid calls log no warning", state.warning_count() == 0);
    expect_result("destroy", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
}

void test_round_trip_layout_and_mismatch() {
    LogState state;
    asagiri* instance = create_instance(state);
    if (instance == nullptr) { return; }
    constexpr asagiri_vulkan_handle kImage = 0x11110001;
    constexpr asagiri_vulkan_handle kSemaphore = 0x22220002;
    constexpr uint32_t kLayout = 3;
    constexpr uint32_t kUpdatedLayout = 7;
    constexpr uint32_t kWidth = 1920;
    constexpr uint32_t kHeight = 1080;
    expect_result("register present",
                  asagiri_test_target_register(instance, ASAGIRI_TARGET_PRESENT, kImage, kSemaphore, kLayout,
                                               kWidth, kHeight),
                  ASAGIRI_RESULT_OK);

    asagiri_target target = make_target(ASAGIRI_TARGET_PRESENT);
    expect_result("acquire present", asagiri_target_acquire(instance, &target), ASAGIRI_RESULT_OK);
    expect_true("acquire fills image", target.image == kImage);
    expect_true("acquire fills semaphore", target.semaphore == kSemaphore);
    expect_true("acquire fills layout", target.layout == kLayout);
    expect_true("acquire fills width", target.width == kWidth);
    expect_true("acquire fills height", target.height == kHeight);

    asagiri_target second = make_target(ASAGIRI_TARGET_PRESENT);
    expect_result("double acquire", asagiri_target_acquire(instance, &second), ASAGIRI_RESULT_INVALID_ARGUMENT);
    expect_true("double acquire leaves fields unchanged",
                second.image == 0 && second.semaphore == 0 && second.layout == 0 && second.width == 0 &&
                    second.height == 0);

    target.layout = kUpdatedLayout;
    expect_result("release present", asagiri_target_release(instance, &target), ASAGIRI_RESULT_OK);

    asagiri_target again = make_target(ASAGIRI_TARGET_PRESENT);
    expect_result("acquire after release", asagiri_target_acquire(instance, &again), ASAGIRI_RESULT_OK);
    expect_true("release updates layout", again.layout == kUpdatedLayout);

    asagiri_target mismatch = again;
    mismatch.image = kImage + 1;
    mismatch.layout = 99;
    expect_result("release with image mismatch", asagiri_target_release(instance, &mismatch),
                  ASAGIRI_RESULT_INVALID_ARGUMENT);

    asagiri_target final_release = again;
    final_release.layout = kUpdatedLayout;
    expect_result("release after mismatch", asagiri_target_release(instance, &final_release), ASAGIRI_RESULT_OK);

    asagiri_target after_mismatch = make_target(ASAGIRI_TARGET_PRESENT);
    expect_result("acquire after mismatch", asagiri_target_acquire(instance, &after_mismatch), ASAGIRI_RESULT_OK);
    expect_true("mismatch left layout unchanged", after_mismatch.layout == kUpdatedLayout);
    expect_result("release final", asagiri_target_release(instance, &after_mismatch), ASAGIRI_RESULT_OK);

    asagiri_target not_acquired = make_target(ASAGIRI_TARGET_PRESENT);
    not_acquired.image = kImage;
    not_acquired.layout = kUpdatedLayout;
    expect_result("release without acquire", asagiri_target_release(instance, &not_acquired),
                  ASAGIRI_RESULT_INVALID_ARGUMENT);

    asagiri_target last = make_target(ASAGIRI_TARGET_PRESENT);
    expect_result("acquire after release without acquire", asagiri_target_acquire(instance, &last),
                  ASAGIRI_RESULT_OK);
    expect_true("release without acquire left entry unchanged", last.layout == kUpdatedLayout);
    expect_result("release last", asagiri_target_release(instance, &last), ASAGIRI_RESULT_OK);
    expect_true("round trip logs three errors", state.error_count() == 3);
    expect_true("round trip logs no warning", state.warning_count() == 0);
    expect_result("destroy", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
}

void test_snapshot_layout_update() {
    LogState state;
    asagiri* instance = create_instance(state);
    if (instance == nullptr) { return; }
    constexpr asagiri_vulkan_handle kImage = 0x33330003;
    constexpr asagiri_vulkan_handle kSemaphore = 0x44440004;
    constexpr uint32_t kEntryLayout = 2;
    constexpr uint32_t kExitLayout = 9;
    constexpr uint32_t kWidth = 640;
    constexpr uint32_t kHeight = 480;
    constexpr uint64_t kToken = 41;
    expect_result("register snapshot target",
                  asagiri_test_target_register(instance, ASAGIRI_TARGET_PRESENT, kImage, kSemaphore, kEntryLayout,
                                               kWidth, kHeight),
                  ASAGIRI_RESULT_OK);
    asagiri_submission_target target_spec{};
    target_spec.size = sizeof(target_spec);
    target_spec.version = ASAGIRI_INTERFACE_VERSION;
    target_spec.name = ASAGIRI_TARGET_PRESENT;
    target_spec.entry_layout = kEntryLayout;
    target_spec.exit_layout = kExitLayout;
    asagiri_command_list list{};
    list.size = sizeof(list);
    list.version = ASAGIRI_INTERFACE_VERSION;
    list.data = nullptr;
    list.length = 0;
    asagiri_submission submission{};
    submission.size = sizeof(submission);
    submission.version = ASAGIRI_INTERFACE_VERSION;
    submission.command_lists = &list;
    submission.command_list_count = 1;
    submission.sync_token = kToken;
    submission.targets = &target_spec;
    submission.target_count = 1;
    submission.completion_fence = 0x55550005;
    submission.is_frame_last = 0;
    const char* reason = nullptr;
    expect_result("submit with target layout", asagiri_submission_submit(instance, &submission, &reason),
                  ASAGIRI_RESULT_OK);
    expect_true("snapshot done token arrives", state.wait_for_done(kToken));
    asagiri_target target = make_target(ASAGIRI_TARGET_PRESENT);
    expect_result("acquire after snapshot", asagiri_target_acquire(instance, &target), ASAGIRI_RESULT_OK);
    expect_true("snapshot exit layout applied", target.layout == kExitLayout);
    expect_true("snapshot keeps image", target.image == kImage);
    expect_true("snapshot keeps width", target.width == kWidth);
    expect_true("snapshot keeps height", target.height == kHeight);
    expect_result("release after snapshot", asagiri_target_release(instance, &target), ASAGIRI_RESULT_OK);
    expect_result("destroy", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
}

void test_concurrent_acquire_release() {
    LogState state;
    asagiri* instance = create_instance(state);
    if (instance == nullptr) { return; }
    constexpr int kThreadCount = 4;
    constexpr int kIterationCount = 100;
    const char* names[kThreadCount] = {ASAGIRI_TARGET_SCENE_COLOR, ASAGIRI_TARGET_SCENE_DEPTH,
                                       ASAGIRI_TARGET_GBUFFER_NORMAL, ASAGIRI_TARGET_GBUFFER_ALBEDO};
    for (int i = 0; i < kThreadCount; ++i) {
        expect_result("register concurrent target",
                      asagiri_test_target_register(instance, names[i], 0x6000u + static_cast<uint32_t>(i),
                                                   0x7000u + static_cast<uint32_t>(i),
                                                   static_cast<uint32_t>(i + 1), 100u + static_cast<uint32_t>(i),
                                                   200u + static_cast<uint32_t>(i)),
                      ASAGIRI_RESULT_OK);
    }
    std::atomic<bool> failed{false};
    std::vector<std::thread> threads;
    threads.reserve(kThreadCount);
    for (int index = 0; index < kThreadCount; ++index) {
        threads.emplace_back([instance, index, &names, &failed] {
            const asagiri_vulkan_handle want_image = 0x6000u + static_cast<uint32_t>(index);
            const uint32_t want_layout = static_cast<uint32_t>(index + 1);
            for (int i = 0; i < kIterationCount; ++i) {
                asagiri_target target = make_target(names[index]);
                if (asagiri_target_acquire(instance, &target) != ASAGIRI_RESULT_OK ||
                    target.image != want_image || target.layout != want_layout ||
                    target.width != 100u + static_cast<uint32_t>(index) ||
                    target.height != 200u + static_cast<uint32_t>(index)) {
                    failed.store(true);
                    return;
                }
                target.layout = want_layout;
                if (asagiri_target_release(instance, &target) != ASAGIRI_RESULT_OK) {
                    failed.store(true);
                    return;
                }
            }
        });
    }
    for (std::thread& thread : threads) { thread.join(); }
    expect_true("concurrent target calls return OK", !failed.load());
    expect_true("concurrent target calls log no error", state.error_count() == 0);
    expect_result("destroy", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
}

void test_destroy_warns_when_target_acquired() {
    LogState state;
    asagiri* instance = create_instance(state);
    if (instance == nullptr) { return; }
    expect_result("register destroy target",
                  asagiri_test_target_register(instance, ASAGIRI_TARGET_PRESENT, 0x8000, 0x8001, 1u, 32u, 32u),
                  ASAGIRI_RESULT_OK);
    asagiri_target target = make_target(ASAGIRI_TARGET_PRESENT);
    expect_result("acquire before destroy", asagiri_target_acquire(instance, &target), ASAGIRI_RESULT_OK);
    expect_result("destroy with acquired target", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
    expect_true("destroy warns for acquired target", state.warning_count() == 1);
    expect_true("destroy warning names target",
                state.last_message().find(ASAGIRI_TARGET_PRESENT) != std::string::npos);
}

void test_production_image_creation() {
    reset_fake_vk();
    LogState state;
    state.texture_present = true;
    set_texture_desc(state, 0x40000, 9, 0x25, 640, 360, 0);
    asagiri* instance = create_instance(state);
    if (instance == nullptr) { return; }
    std::vector<uint8_t> list;
    append_synthetic_entry(list, kOpBindTargetName,
                           make_bind_target_name_payload(ASAGIRI_TARGET_PRESENT, 0x40000, 9));
    constexpr uint32_t kExitLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    expect_result("submit bind present",
                  submit_command_list_target(instance, list, 71, 0x55550071, ASAGIRI_TARGET_PRESENT,
                                             VK_IMAGE_LAYOUT_UNDEFINED, kExitLayout),
                  ASAGIRI_RESULT_OK);
    expect_true("bind present done arrives", state.wait_for_done(71));

    const std::vector<FakeCreatedImage> created = fake_created_images_copy();
    expect_true("one target image created", fake_image_count(640, 360) == 1);
    VkImage expected_image = fake_find_image(640, 360);
    if (expected_image != VK_NULL_HANDLE) {
        const auto found = std::find_if(created.begin(), created.end(), [expected_image](const auto& image) {
            return image.image == expected_image;
        });
        expect_true("image is 2D", found != created.end() && found->image_type == VK_IMAGE_TYPE_2D);
        expect_true("image tiling is optimal", found != created.end() && found->tiling == VK_IMAGE_TILING_OPTIMAL);
        expect_true("image format is RGBA8 UNORM", found != created.end() && found->format == VK_FORMAT_R8G8B8A8_UNORM);
        expect_true("image extent matches texture", found != created.end() && found->width == 640u && found->height == 360u);
        const VkImageUsageFlags expected_usage =
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
        expect_true("image color usage bits", found != created.end() && found->usage == expected_usage);
    }
    const std::vector<FakeAllocation> allocations = fake_allocations_copy();
    expect_true("one target image memory allocation", allocations.size() >= 1);
    if (!allocations.empty()) {
        const auto expected_memory = fake_memory_for_image(expected_image);
        const auto found = std::find_if(allocations.begin(), allocations.end(), [expected_memory](const auto& a) {
            return a.memory == expected_memory;
        });
        expect_true("allocation uses device memory type",
                    found != allocations.end() && found->memory_type_index == kTestDeviceMemoryType);
    }

    asagiri_target target = make_target(ASAGIRI_TARGET_PRESENT);
    expect_result("acquire created present", asagiri_target_acquire(instance, &target), ASAGIRI_RESULT_OK);
    const asagiri_vulkan_handle expected_handle =
        static_cast<asagiri_vulkan_handle>(reinterpret_cast<uintptr_t>(expected_image));
    expect_true("acquire returns fake image", expected_handle != 0 && target.image == expected_handle);
    expect_true("acquire semaphore is 0", target.semaphore == 0);
    expect_true("acquire width", target.width == 640u);
    expect_true("acquire height", target.height == 360u);
    expect_true("acquire layout is exit layout", target.layout == kExitLayout);
    expect_result("release created present", asagiri_target_release(instance, &target), ASAGIRI_RESULT_OK);
    expect_result("destroy creation instance", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
    const VkDeviceMemory expected_memory = fake_memory_for_image(expected_image);
    expect_true("destroyed target image", expected_image != VK_NULL_HANDLE && fake_image_destroyed(expected_image));
    expect_true("freed target image memory", expected_memory != VK_NULL_HANDLE && fake_memory_freed(expected_memory));
}

void test_image_creation_failure_cleanup() {
    reset_fake_vk();
    LogState state;
    state.texture_present = true;
    set_texture_desc(state, 0x50000, 3, 0x25, 64, 64, 0);
    asagiri* instance = create_instance(state);
    if (instance == nullptr) { return; }
    std::vector<uint8_t> list;
    append_synthetic_entry(list, kOpBindTargetName,
                           make_bind_target_name_payload(ASAGIRI_TARGET_SCENE_COLOR, 0x50000, 3));

    const int errors_before_allocate = state.error_count();
    g_fail_allocate_memory.store(1);
    expect_result("submit bind with allocate failure",
                  submit_command_list(instance, list, 72, 0x55550072), ASAGIRI_RESULT_OK);
    expect_true("allocate failure submission done arrives", state.wait_for_done(72));
    expect_true("allocate failure logs one error", state.error_count() == errors_before_allocate + 1);
    const VkImage allocation_failed_image = fake_find_image(64, 64);
    expect_true("allocate failure destroys partial image",
                allocation_failed_image != VK_NULL_HANDLE && fake_image_destroyed(allocation_failed_image));
    expect_true("allocate failure frees no memory", fake_freed_count() == 0);
    asagiri_target refused_allocate = make_target(ASAGIRI_TARGET_SCENE_COLOR);
    expect_result("acquire after allocate failure", asagiri_target_acquire(instance, &refused_allocate),
                  ASAGIRI_RESULT_UNSUPPORTED);
    expect_true("failed target image is 0",
                refused_allocate.image == 0 && refused_allocate.semaphore == 0 && refused_allocate.layout == 0 &&
                    refused_allocate.width == 0 && refused_allocate.height == 0);

    const int errors_before_bind = state.error_count();
    const size_t freed_before_bind = fake_freed_count();
    g_fail_bind_image_memory.store(1);
    expect_result("submit bind with bind failure", submit_command_list(instance, list, 73, 0x55550073),
                  ASAGIRI_RESULT_OK);
    expect_true("bind failure submission done arrives", state.wait_for_done(73));
    expect_true("bind failure logs one error", state.error_count() == errors_before_bind + 1);
    const VkImage bind_failed_image = fake_find_image(64, 64);
    expect_true("bind failure destroys partial image",
                bind_failed_image != VK_NULL_HANDLE && fake_image_destroyed(bind_failed_image));
    expect_true("bind failure keeps pooled allocation for safe reuse", fake_freed_count() == freed_before_bind);
    asagiri_target refused_bind = make_target(ASAGIRI_TARGET_SCENE_COLOR);
    expect_result("acquire after bind failure", asagiri_target_acquire(instance, &refused_bind),
                  ASAGIRI_RESULT_UNSUPPORTED);
    expect_result("destroy failure instance", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
}

void test_retire_time_image_recycling() {
    reset_fake_vk();
    LogState state;
    state.texture_present = true;
    set_texture_desc(state, 0x60000, 11, 0x25, 320, 180, 0);
    asagiri* instance = create_instance(state);
    if (instance == nullptr) { return; }
    std::vector<uint8_t> list_a;
    append_synthetic_entry(list_a, kOpBindTargetName,
                           make_bind_target_name_payload(ASAGIRI_TARGET_SCENE_COLOR, 0x60000, 11));
    expect_result("submit first scene_color bind", submit_command_list(instance, list_a, 81, 0x55550081),
                  ASAGIRI_RESULT_OK);
    expect_true("first scene_color bind done", state.wait_for_done(81));

    asagiri_target old_target = make_target(ASAGIRI_TARGET_SCENE_COLOR);
    expect_result("acquire first scene_color", asagiri_target_acquire(instance, &old_target), ASAGIRI_RESULT_OK);
    const asagiri_vulkan_handle old_image_handle = old_target.image;
    const VkImage old_image = reinterpret_cast<VkImage>(static_cast<uintptr_t>(old_image_handle));
    const VkDeviceMemory old_memory = fake_memory_for_image(old_image);
    expect_true("first scene_color image exists", old_image_handle != 0 && old_memory != VK_NULL_HANDLE);

    state.texture_b_present = true;
    state.texture_b_address = 0x70000;
    state.texture_b_generation = 12;
    state.texture_b_desc = asagiri_texture_desc{};
    state.texture_b_desc.size = sizeof(asagiri_texture_desc);
    state.texture_b_desc.version = ASAGIRI_INTERFACE_VERSION;
    state.texture_b_desc.address = 0x70000;
    state.texture_b_desc.pool_generation = 12;
    state.texture_b_desc.format = 0x25;
    state.texture_b_desc.width = 320;
    state.texture_b_desc.height = 180;
    state.texture_b_desc.levels = 1;
    state.texture_b_desc.samples = 1;
    std::vector<uint8_t> list_b;
    append_synthetic_entry(list_b, kOpBindTargetName,
                           make_bind_target_name_payload(ASAGIRI_TARGET_SCENE_COLOR, 0x70000, 12));

    g_hold_completions.store(true);
    expect_result("submit rebind scene_color while in flight",
                  submit_command_list(instance, list_b, 82, 0x55550082), ASAGIRI_RESULT_OK);
    expect_true("rebind ready arrives", state.wait_for_ready(2));
    expect_true("old image not destroyed before submission_done", !fake_image_destroyed(old_image));
    g_hold_completions.store(false);
    expect_true("rebind submission done arrives", state.wait_for_done(82));

    std::vector<uint8_t> empty_list;
    expect_result("submit completion probe 1", submit_command_list(instance, empty_list, 83, 0x55550083),
                  ASAGIRI_RESULT_OK);
    expect_true("completion probe 1 done", state.wait_for_done(83));
    expect_true("old image kept while target is acquired", !fake_image_destroyed(old_image));

    old_target.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    expect_result("release old acquired target", asagiri_target_release(instance, &old_target), ASAGIRI_RESULT_OK);
    expect_true("old image kept until next submission", !fake_image_destroyed(old_image));

    expect_result("submit completion probe 2", submit_command_list(instance, empty_list, 84, 0x55550084),
                  ASAGIRI_RESULT_OK);
    expect_true("completion probe 2 done", state.wait_for_done(84));
    expect_true("old cache image remains valid after target rebind", !fake_image_destroyed(old_image));

    asagiri_target new_target = make_target(ASAGIRI_TARGET_SCENE_COLOR);
    expect_result("acquire rebound scene_color", asagiri_target_acquire(instance, &new_target), ASAGIRI_RESULT_OK);
    expect_true("rebound image differs from old image",
                new_target.image != 0 && new_target.image != old_image_handle);
    const VkImage new_image = reinterpret_cast<VkImage>(static_cast<uintptr_t>(new_target.image));
    const VkDeviceMemory new_memory = fake_memory_for_image(new_image);
    expect_true("rebound image is not destroyed yet", !fake_image_destroyed(new_image));
    new_target.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    expect_result("release rebound scene_color", asagiri_target_release(instance, &new_target), ASAGIRI_RESULT_OK);
    expect_result("destroy recycle instance", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
    expect_true("rebound image destroyed at destroy", fake_image_destroyed(new_image));
    expect_true("rebound memory freed at destroy", new_memory != VK_NULL_HANDLE && fake_memory_freed(new_memory));
    expect_true("old cache image destroyed at destroy", fake_image_destroyed(old_image));
    expect_true("old cache image memory freed at destroy", old_memory != VK_NULL_HANDLE && fake_memory_freed(old_memory));
}

void test_retire_waits_for_token_completion() {
    reset_fake_vk();
    LogState state;
    state.texture_present = true;
    set_texture_desc(state, 0x60000, 11, 0x25, 320, 180, 0);
    asagiri* instance = create_instance(state);
    if (instance == nullptr) { return; }
    std::vector<uint8_t> list_a;
    append_synthetic_entry(list_a, kOpBindTargetName,
                           make_bind_target_name_payload(ASAGIRI_TARGET_SCENE_COLOR, 0x60000, 11));
    expect_result("submit token gate first scene_color bind",
                  submit_command_list(instance, list_a, 81, 0x55550081), ASAGIRI_RESULT_OK);
    expect_true("token gate first scene_color bind done", state.wait_for_done(81));

    asagiri_target old_target = make_target(ASAGIRI_TARGET_SCENE_COLOR);
    expect_result("token gate acquire first scene_color", asagiri_target_acquire(instance, &old_target),
                  ASAGIRI_RESULT_OK);
    const asagiri_vulkan_handle old_image_handle = old_target.image;
    const VkImage old_image = reinterpret_cast<VkImage>(static_cast<uintptr_t>(old_image_handle));
    const VkDeviceMemory old_memory = fake_memory_for_image(old_image);
    expect_true("token gate first scene_color image exists",
                old_image_handle != 0 && old_memory != VK_NULL_HANDLE);
    old_target.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    expect_result("token gate release old acquired target", asagiri_target_release(instance, &old_target),
                  ASAGIRI_RESULT_OK);

    state.texture_b_present = true;
    state.texture_b_address = 0x70000;
    state.texture_b_generation = 12;
    state.texture_b_desc = asagiri_texture_desc{};
    state.texture_b_desc.size = sizeof(asagiri_texture_desc);
    state.texture_b_desc.version = ASAGIRI_INTERFACE_VERSION;
    state.texture_b_desc.address = 0x70000;
    state.texture_b_desc.pool_generation = 12;
    state.texture_b_desc.format = 0x25;
    state.texture_b_desc.width = 320;
    state.texture_b_desc.height = 180;
    state.texture_b_desc.levels = 1;
    state.texture_b_desc.samples = 1;
    std::vector<uint8_t> list_b;
    append_synthetic_entry(list_b, kOpBindTargetName,
                           make_bind_target_name_payload(ASAGIRI_TARGET_SCENE_COLOR, 0x70000, 12));

    g_hold_completions.store(true);
    expect_result("token gate submit rebind while completions held",
                  submit_command_list(instance, list_b, 82, 0x55550082), ASAGIRI_RESULT_OK);
    expect_true("token gate rebind ready arrives", state.wait_for_ready(2));

    std::vector<uint8_t> empty_list;
    expect_result("token gate submit held probe", submit_command_list(instance, empty_list, 83, 0x55550083),
                  ASAGIRI_RESULT_OK);
    expect_true("token gate held probe ready arrives", state.wait_for_ready(3));
    expect_true("old image kept while its retire token is incomplete", !fake_image_destroyed(old_image));

    g_hold_completions.store(false);
    expect_true("token gate rebind submission done arrives", state.wait_for_done(82));
    expect_true("token gate held probe done arrives", state.wait_for_done(83));
    expect_result("token gate submit completion probe", submit_command_list(instance, empty_list, 84, 0x55550084),
                  ASAGIRI_RESULT_OK);
    expect_true("token gate completion probe done arrives", state.wait_for_done(84));
    expect_true("old cache image remains valid after token completion", !fake_image_destroyed(old_image));
    expect_result("destroy token gate instance", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
    expect_true("old image destroyed at backend shutdown", fake_image_destroyed(old_image));
    expect_true("old memory freed at backend shutdown", fake_memory_freed(old_memory));
}

void test_layout_barrier_recorded() {
    reset_fake_vk();
    LogState state;
    state.texture_present = true;
    set_texture_desc(state, 0x80000, 5, 0x25, 320, 180, 0);
    asagiri* instance = create_instance(state);
    if (instance == nullptr) { return; }
    std::vector<uint8_t> list;
    append_synthetic_entry(list, kOpBindTargetName,
                           make_bind_target_name_payload(ASAGIRI_TARGET_PRESENT, 0x80000, 5));
    constexpr uint32_t kExitLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    expect_result("submit barrier present",
                  submit_command_list_target(instance, list, 91, 0x55550091, ASAGIRI_TARGET_PRESENT,
                                             VK_IMAGE_LAYOUT_UNDEFINED, kExitLayout),
                  ASAGIRI_RESULT_OK);
    expect_true("barrier submission done arrives", state.wait_for_done(91));

    asagiri_target target = make_target(ASAGIRI_TARGET_PRESENT);
    expect_result("acquire barrier present", asagiri_target_acquire(instance, &target), ASAGIRI_RESULT_OK);
    expect_true("target layout follows barrier", target.layout == kExitLayout);

    const std::vector<FakeBarrierRecord> records = fake_barrier_records_copy();
    expect_true("one image barrier recorded", records.size() == 1);
    if (records.size() == 1) {
        const FakeBarrierRecord& record = records[0];
        const asagiri_vulkan_handle barrier_image =
            static_cast<asagiri_vulkan_handle>(reinterpret_cast<uintptr_t>(record.barrier.image));
        expect_true("barrier image matches target", barrier_image == target.image);
        expect_true("barrier old layout is UNDEFINED", record.barrier.oldLayout == VK_IMAGE_LAYOUT_UNDEFINED);
        expect_true("barrier new layout is TRANSFER_SRC",
                    record.barrier.newLayout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        expect_true("barrier aspect is color",
                    (record.barrier.subresourceRange.aspectMask & VK_IMAGE_ASPECT_COLOR_BIT) != 0);
        const asagiri_vulkan_handle barrier_buffer =
            static_cast<asagiri_vulkan_handle>(reinterpret_cast<uintptr_t>(record.command_buffer));
        expect_true("barrier recorded on ready command buffer",
                    barrier_buffer != 0 && barrier_buffer == state.ready_handle_copy());
    }
    target.layout = kExitLayout;
    expect_result("release barrier present", asagiri_target_release(instance, &target), ASAGIRI_RESULT_OK);
    expect_result("destroy barrier instance", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
}

void test_shared_target_image_and_removal() {
    reset_fake_vk();
    LogState state;
    state.texture_present = true;
    set_texture_desc(state, 0xa0000, 22, 0x25, 320, 180, 0);
    asagiri* instance = create_instance(state);
    if (instance == nullptr) { return; }
    std::vector<uint8_t> list;
    append_synthetic_entry(list, kOpBindTargetName,
                           make_bind_target_name_payload("scene_color", 0xa0000, 22));
    append_synthetic_entry(list, kOpBindTargetName,
                           make_bind_target_name_payload("shadow_color", 0xa0000, 22));
    append_synthetic_entry(list, kOpEffectPoint, make_effect_point_payload("post_lit_ao"));
    expect_result("bind shared target aliases", submit_command_list(instance, list, 104, 0x55550104),
                  ASAGIRI_RESULT_OK);
    expect_true("shared target submission done", state.wait_for_done(104));
    const auto effects = state.effects_copy();
    expect_true("shared target effect has two aliases", !effects.empty() && effects.back().target_count == 2);
    asagiri_vulkan_handle shared_image = 0;
    if (!effects.empty() && effects.back().target_count == 2) {
        shared_image = effects.back().images[0];
        expect_true("both target names use the same texture-cache image",
                    shared_image != 0 && effects.back().images[1] == shared_image);
    }
    expect_true("one Vulkan image allocated for aliased target", fake_image_count(320, 180) == 1);

    asagiri_target first = make_target("scene_color");
    asagiri_target second = make_target("shadow_color");
    expect_result("acquire first alias", asagiri_target_acquire(instance, &first), ASAGIRI_RESULT_OK);
    expect_result("acquire second alias", asagiri_target_acquire(instance, &second), ASAGIRI_RESULT_OK);
    expect_true("both acquired aliases retain one image", first.image == shared_image && second.image == shared_image);
    const VkImage image = reinterpret_cast<VkImage>(static_cast<uintptr_t>(shared_image));
    const VkDeviceMemory memory = fake_memory_for_image(image);
    asagiri_object_event removed{sizeof(removed), ASAGIRI_INTERFACE_VERSION, ASAGIRI_OBJECT_TEXTURE, 0xa0000, 22};
    expect_result("remove shared acquired texture", asagiri_object_removed(instance, &removed), ASAGIRI_RESULT_OK);
    expect_true("shared image remains live while aliases are acquired", !fake_image_destroyed(image));
    first.layout = second.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    expect_result("release first removed alias", asagiri_target_release(instance, &first), ASAGIRI_RESULT_OK);
    expect_result("release second removed alias", asagiri_target_release(instance, &second), ASAGIRI_RESULT_OK);
    std::vector<uint8_t> empty;
    expect_result("submit after shared target removal", submit_command_list(instance, empty, 105, 0x55550105),
                  ASAGIRI_RESULT_OK);
    expect_true("shared target removal submission done", state.wait_for_done(105));
    asagiri_target refused_first = make_target("scene_color");
    asagiri_target refused_second = make_target("shadow_color");
    expect_result("removed first alias cannot be reacquired", asagiri_target_acquire(instance, &refused_first),
                  ASAGIRI_RESULT_UNSUPPORTED);
    expect_result("removed second alias cannot be reacquired", asagiri_target_acquire(instance, &refused_second),
                  ASAGIRI_RESULT_UNSUPPORTED);
    expect_result("destroy shared target instance", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
    expect_true("shared image retired after invalidation and release", fake_image_destroyed(image));
    expect_true("shared image memory retired", memory != VK_NULL_HANDLE && fake_memory_freed(memory));
}

void test_depth_layout_continuity_and_target_lifetime() {
    reset_fake_vk();
    LogState state;
    state.texture_present = true;
    set_texture_desc(state, 0x90000, 21, 0x34, 256, 128, 1);
    asagiri* instance = create_instance(state);
    if (instance == nullptr) { return; }
    std::vector<uint8_t> list;
    append_synthetic_entry(list, kOpBindTargetName,
                           make_bind_target_name_payload(ASAGIRI_TARGET_SCENE_DEPTH, 0x90000, 21));
    expect_result("depth target first transition",
                  submit_command_list_target(instance, list, 101, 0x55550101, ASAGIRI_TARGET_SCENE_DEPTH,
                                             VK_IMAGE_LAYOUT_UNDEFINED,
                                             VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
                  ASAGIRI_RESULT_OK);
    expect_true("depth first submission done", state.wait_for_done(101));
    expect_result("depth target second transition",
                  submit_command_list_target(instance, list, 102, 0x55550102, ASAGIRI_TARGET_SCENE_DEPTH,
                                             VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                                             VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
                  ASAGIRI_RESULT_OK);
    expect_true("depth second submission done", state.wait_for_done(102));

    const auto barriers = fake_barrier_records_copy();
    expect_true("depth transitions recorded twice", barriers.size() == 2);
    if (barriers.size() == 2) {
        expect_true("depth aspect used for first transition",
                    (barriers[0].barrier.subresourceRange.aspectMask & VK_IMAGE_ASPECT_DEPTH_BIT) != 0 &&
                        !(barriers[0].barrier.subresourceRange.aspectMask & VK_IMAGE_ASPECT_COLOR_BIT));
        expect_true("second transition starts at first exit layout",
                    barriers[1].barrier.oldLayout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        expect_true("both transitions use one image", barriers[0].barrier.image == barriers[1].barrier.image);
    }

    asagiri_target acquired = make_target(ASAGIRI_TARGET_SCENE_DEPTH);
    expect_result("acquire depth image before removal", asagiri_target_acquire(instance, &acquired),
                  ASAGIRI_RESULT_OK);
    const VkImage image = reinterpret_cast<VkImage>(static_cast<uintptr_t>(acquired.image));
    const VkDeviceMemory memory = fake_memory_for_image(image);
    asagiri_object_event removed{sizeof(removed), ASAGIRI_INTERFACE_VERSION, ASAGIRI_OBJECT_TEXTURE, 0x90000, 21};
    expect_result("remove acquired target texture", asagiri_object_removed(instance, &removed), ASAGIRI_RESULT_OK);
    expect_true("removed target remains alive while acquired", !fake_image_destroyed(image));
    acquired.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    expect_result("release acquired removed target", asagiri_target_release(instance, &acquired), ASAGIRI_RESULT_OK);
    std::vector<uint8_t> empty;
    expect_result("drain target removal invalidation", submit_command_list(instance, empty, 103, 0x55550103),
                  ASAGIRI_RESULT_OK);
    expect_true("target removal drain done", state.wait_for_done(103));
    asagiri_target refused = make_target(ASAGIRI_TARGET_SCENE_DEPTH);
    expect_result("removed target cannot be reacquired", asagiri_target_acquire(instance, &refused),
                  ASAGIRI_RESULT_UNSUPPORTED);
    expect_result("destroy depth target instance", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
    expect_true("removed target image retired", fake_image_destroyed(image));
    expect_true("removed target memory retired", memory != VK_NULL_HANDLE && fake_memory_freed(memory));
}

void test_scaled_target_dimensions() {
    reset_fake_vk();
    LogState state;
    state.render_scale = 2.0f;
    state.texture_present = true;
    set_texture_desc(state, 0x40000, 9, 0x25, 1920, 1080, 0);
    asagiri* instance = create_instance(state);
    if (instance == nullptr) { return; }
    std::vector<uint8_t> list;
    append_synthetic_entry(list, kOpBindTargetName,
                           make_bind_target_name_payload(ASAGIRI_TARGET_SCENE_COLOR, 0x40000, 9));
    append_synthetic_entry(list, kOpEffectPoint, make_effect_point_payload("post_lit_ao"));
    expect_result("submit scaled bind", submit_command_list(instance, list, 111, 0x55550111), ASAGIRI_RESULT_OK);
    expect_true("scaled bind done arrives", state.wait_for_done(111));
    expect_true("scaled target image uses scaled extent", fake_image_count(3840, 2160) == 1);
    const std::vector<EffectRecord> effects = state.effects_copy();
    expect_true("scaled bind fires one effect", effects.size() == 1 && effects[0].target_count == 1);
    if (effects.size() == 1 && effects[0].target_count == 1) {
        expect_true("scaled effect width from target", effects[0].widths[0] == 3840u);
        expect_true("scaled effect height from target", effects[0].heights[0] == 2160u);
    }
    asagiri_target target = make_target(ASAGIRI_TARGET_SCENE_COLOR);
    expect_result("acquire scaled target", asagiri_target_acquire(instance, &target), ASAGIRI_RESULT_OK);
    expect_true("acquired scaled width", target.width == 3840u);
    expect_true("acquired scaled height", target.height == 2160u);
    target.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    expect_result("release scaled target", asagiri_target_release(instance, &target), ASAGIRI_RESULT_OK);
    expect_result("destroy scaled instance", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
}

void test_unit_render_scale_target_dimensions() {
    reset_fake_vk();
    LogState state;
    state.render_scale = 1.0f;
    state.texture_present = true;
    set_texture_desc(state, 0x42000, 3, 0x25, 1920, 1080, 0);
    asagiri* instance = create_instance(state);
    if (instance == nullptr) { return; }
    std::vector<uint8_t> list;
    append_synthetic_entry(list, kOpBindTargetName,
                           make_bind_target_name_payload(ASAGIRI_TARGET_SCENE_COLOR, 0x42000, 3));
    append_synthetic_entry(list, kOpEffectPoint, make_effect_point_payload("post_lit_ao"));
    expect_result("submit unit scale bind", submit_command_list(instance, list, 112, 0x55550112),
                  ASAGIRI_RESULT_OK);
    expect_true("unit scale bind done arrives", state.wait_for_done(112));
    expect_true("unit render scale keeps target extent", fake_image_count(1920, 1080) == 1 &&
                fake_image_count(3840, 2160) == 0);
    const std::vector<EffectRecord> effects = state.effects_copy();
    expect_true("unit scale bind fires one effect", effects.size() == 1 && effects[0].target_count == 1);
    if (effects.size() == 1 && effects[0].target_count == 1) {
        expect_true("unit scale effect width is desc width", effects[0].widths[0] == 1920u);
        expect_true("unit scale effect height is desc height", effects[0].heights[0] == 1080u);
    }
    asagiri_target target = make_target(ASAGIRI_TARGET_SCENE_COLOR);
    expect_result("acquire unit scale target", asagiri_target_acquire(instance, &target), ASAGIRI_RESULT_OK);
    expect_true("unit scale acquired width", target.width == 1920u);
    expect_true("unit scale acquired height", target.height == 1080u);
    target.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    expect_result("release unit scale target", asagiri_target_release(instance, &target), ASAGIRI_RESULT_OK);
    expect_result("destroy unit scale instance", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
}

void test_invalid_device_memory_type() {
    reset_fake_vk();
    LogState state;
    asagiri* instance = create_instance(state, VK_MAX_MEMORY_TYPES, ASAGIRI_RESULT_INVALID_ARGUMENT);
    expect_true("invalid device memory index does not create instance", instance == nullptr);
}

} // namespace

VulkanLoader::~VulkanLoader() {}

bool VulkanLoader::loadLibrary(std::string&) { return true; }

bool VulkanLoader::loadDevice(VkDevice, std::string&) {
    resetCommandPool = [](VkDevice, VkCommandPool, VkCommandPoolResetFlags) { return VK_SUCCESS; };
    cmdPipelineBarrier = [](VkCommandBuffer, VkPipelineStageFlags, VkPipelineStageFlags, VkDependencyFlags,
                            uint32_t, const VkMemoryBarrier*, uint32_t, const VkBufferMemoryBarrier*,
                            uint32_t, const VkImageMemoryBarrier*) {};
    createCommandPool = fake_create_command_pool;
    destroyCommandPool = fake_destroy_command_pool;
    allocateCommandBuffers = fake_allocate_command_buffers;
    freeCommandBuffers = fake_free_command_buffers;
    beginCommandBuffer = fake_begin_command_buffer;
    endCommandBuffer = fake_end_command_buffer;
    waitForFences = fake_wait_for_fences;
    createBuffer = fake_create_buffer;
    destroyBuffer = fake_destroy_buffer;
    getBufferMemoryRequirements = fake_get_buffer_memory_requirements;
    createImage = fake_create_image;
    destroyImage = fake_destroy_image;
    getImageMemoryRequirements = fake_get_image_memory_requirements;
    bindImageMemory = fake_bind_image_memory;
    allocateMemory = fake_allocate_memory;
    freeMemory = fake_free_memory;
    cmdPipelineBarrier = fake_cmd_pipeline_barrier;
    return true;
}

int main() {
    test_validation_and_unknown_target();
    test_round_trip_layout_and_mismatch();
    test_snapshot_layout_update();
    test_concurrent_acquire_release();
    test_destroy_warns_when_target_acquired();
    test_bind_target_and_effect_point();
    test_skipped_list_does_not_shift_target_bindings();
    test_acquire_zero_image_refusal();
    test_production_image_creation();
    test_image_creation_failure_cleanup();
    test_retire_time_image_recycling();
    test_retire_waits_for_token_completion();
    test_layout_barrier_recorded();
    test_depth_layout_continuity_and_target_lifetime();
    test_shared_target_image_and_removal();
    test_scaled_target_dimensions();
    test_unit_render_scale_target_dimensions();
    test_invalid_device_memory_type();
    return failures == 0 ? 0 : 1;
}
