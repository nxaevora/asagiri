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
#include <vector>

extern "C" asagiri_result asagiri_test_target_register(asagiri* instance, const char* name,
                                                       asagiri_vulkan_handle image,
                                                       asagiri_vulkan_handle semaphore, uint32_t layout,
                                                       uint32_t width, uint32_t height);

namespace {

constexpr int kWaitTimeoutSeconds = 30;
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
    bool texture_present = false;
    uint64_t texture_address = 0;
    uint32_t texture_generation = 0;
    uint32_t texture_width = 0;
    uint32_t texture_height = 0;
    asagiri_texture_desc texture_desc{};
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

VkResult VKAPI_CALL fake_wait_for_fences(VkDevice, uint32_t, const VkFence*, VkBool32, uint64_t) {
    return VK_SUCCESS;
}

asagiri* create_instance(LogState& state) {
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
    expect_result("create(valid)", asagiri_create(&info, &instance), ASAGIRI_RESULT_OK);
    expect_true("create(valid) sets instance", instance != nullptr);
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

void test_bind_target_and_effect_point() {
    LogState state;
    state.texture_present = true;
    state.texture_address = 0x10000;
    state.texture_generation = 7;
    state.texture_width = 1280;
    state.texture_height = 720;
    state.texture_desc.size = sizeof(asagiri_texture_desc);
    state.texture_desc.version = ASAGIRI_INTERFACE_VERSION;
    state.texture_desc.width = 1280;
    state.texture_desc.height = 720;
    asagiri* instance = create_instance(state);
    if (instance == nullptr) { return; }
    const std::thread::id main_thread = std::this_thread::get_id();

    std::vector<uint8_t> list_a;
    append_synthetic_entry(list_a, kOpBindTargetName,
                           make_bind_target_name_payload("scene_color", 0x10000, 7));
    append_synthetic_entry(list_a, kOpEffectPoint, make_effect_point_payload("post_lit_ao"));
    expect_result("submit bind and effect", submit_command_list(instance, list_a, 51, 0x55550051), ASAGIRI_RESULT_OK);
    expect_true("bind submission done arrives", state.wait_for_done(51));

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
                expect_true("bind target name", effect.names[0] == "scene_color");
                expect_true("zero image target has image 0", effect.images[0] == 0);
                expect_true("bind target has semaphore 0", effect.semaphores[0] == 0);
                expect_true("bind target width from object_find", effect.widths[0] == 1280u);
                expect_true("bind target height from object_find", effect.heights[0] == 720u);
            }
        }
        const std::vector<std::string> order = state.order_copy();
        expect_true("effect point fires before command_buffers_ready",
                    order.size() == 2 && order[0] == "effect" && order[1] == "ready");
    }

    const int errors_before = state.error_count();
    asagiri_target refused = make_target("scene_color");
    expect_result("acquire zero-image bound target", asagiri_target_acquire(instance, &refused),
                  ASAGIRI_RESULT_UNSUPPORTED);
    expect_true("zero-image acquire changes nothing",
                refused.image == 0 && refused.semaphore == 0 && refused.layout == 0 && refused.width == 0 &&
                    refused.height == 0);
    expect_true("zero-image acquire logs one error", state.error_count() == errors_before + 1);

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
                expect_true("first target keeps mock image", effect.images[0] == kMockImage);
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
    expect_result("acquire mock scene_color", asagiri_target_acquire(instance, &acquired), ASAGIRI_RESULT_OK);
    expect_true("acquire returns mock image", acquired.image == kMockImage);
    expect_true("acquire returns semaphore 0", acquired.semaphore == 0);
    expect_true("acquire returns layout", acquired.layout == 3);
    expect_true("acquire returns width", acquired.width == 1280);
    expect_true("acquire returns height", acquired.height == 720);
    acquired.layout = 3;
    expect_result("release mock scene_color", asagiri_target_release(instance, &acquired), ASAGIRI_RESULT_OK);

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
    LogState state;
    state.texture_present = true;
    state.texture_address = 0x20000;
    state.texture_generation = 1;
    state.texture_desc.size = sizeof(asagiri_texture_desc);
    state.texture_desc.version = ASAGIRI_INTERFACE_VERSION;
    state.texture_desc.width = 100;
    state.texture_desc.height = 50;
    state.texture_b_present = true;
    state.texture_b_address = 0x30000;
    state.texture_b_generation = 2;
    state.texture_b_desc.size = sizeof(asagiri_texture_desc);
    state.texture_b_desc.version = ASAGIRI_INTERFACE_VERSION;
    state.texture_b_desc.width = 640;
    state.texture_b_desc.height = 360;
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
    asagiri_submission submission{};
    submission.size = sizeof(submission);
    submission.version = ASAGIRI_INTERFACE_VERSION;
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
    return failures == 0 ? 0 : 1;
}
