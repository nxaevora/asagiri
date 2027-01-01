// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "asagiri/asagiri.h"
#include "object_cache.h"
#include "vulkan_fixture.h"

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <vector>

asagiri_objects::Cache& asagiri_test_object_cache(asagiri* instance);

namespace {

using namespace render_test;

constexpr int kCallbackTimeoutSeconds = 30;
// A full memory barrier with an eight-byte raw payload and no side block.
constexpr uint32_t kBarrierList[] = {asagiri_op::kNvnOpBarrier, 8, 8, 0, 1, 0};
constexpr uint32_t kObjectEventCycles = 10000;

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

enum class CallbackKind { CommandBuffersReady, SubmissionDone, FrameDone, DestroyReturned };

struct CallbackEvent {
    CallbackKind kind = CallbackKind::CommandBuffersReady;
    uint64_t sync_token = 0;
    uint64_t frame_number = 0;
    uint32_t command_buffer_count = 0;
    bool handles_nonzero = true;
};

struct EngineSubmission {
    uint64_t sync_token = 0;
    VkSemaphore wait_semaphore = VK_NULL_HANDLE;
    bool has_wait = false;
    VkSemaphore signal_semaphore = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
};

struct ObjectFindCall {
    uint64_t address = 0;
    uint64_t generation = 0;
};

struct RangeWrittenCall {
    uint64_t address = 0;
    uint64_t length = 0;
};

struct EngineState {
    TestContext* context = nullptr;
    std::mutex mutex;
    std::condition_variable cv;
    std::vector<CallbackEvent> events;
    std::vector<EngineSubmission> submissions;
    std::vector<ObjectFindCall> object_find_calls;
    std::vector<RangeWrittenCall> written_ranges;
    int log_count = 0;
    asagiri_log_level last_log_level = ASAGIRI_LOG_INFO;
    std::string last_log_message;
    bool submit_failed = false;
};

bool findSubmission(EngineState& state, uint64_t sync_token, EngineSubmission& out) {
    std::lock_guard<std::mutex> lock(state.mutex);
    for (const EngineSubmission& submission : state.submissions) {
        if (submission.sync_token == sync_token) {
            out = submission;
            return true;
        }
    }
    return false;
}

void failTimeout(const char* what) {
    std::fprintf(stderr, "%s: timeout after %d seconds\n", what, kCallbackTimeoutSeconds);
    std::exit(1);
}

void waitForEventCount(EngineState& state, size_t count, const char* what) {
    std::unique_lock<std::mutex> lock(state.mutex);
    const bool ready = state.cv.wait_for(lock, std::chrono::seconds(kCallbackTimeoutSeconds),
                                         [&state, count] { return state.events.size() >= count; });
    if (!ready) { failTimeout(what); }
}

void* onMemoryFind(void*, uint64_t, uint64_t) { return nullptr; }

void* onMemoryFindRun(void*, uint64_t, uint64_t, uint64_t* outLength) {
    if (outLength != nullptr) { *outLength = 0; }
    return nullptr;
}

bool onObjectFind(void* user_data, uint64_t address, uint64_t generation, asagiri_object_desc*) {
    EngineState* state = static_cast<EngineState*>(user_data);
    if (state == nullptr) { return false; }
    std::lock_guard<std::mutex> lock(state->mutex);
    ObjectFindCall call;
    call.address = address;
    call.generation = generation;
    state->object_find_calls.push_back(call);
    return false;
}

asagiri_result onShaderGet(void*, uint64_t, uint64_t, uint32_t, asagiri_shader*) { return ASAGIRI_RESULT_UNSUPPORTED; }

void onEffectPoint(void*, const char*, asagiri_vulkan_handle, const asagiri_target*, uint32_t) {}

void onLog(void* user_data, asagiri_log_level level, const char* message) {
    EngineState* state = static_cast<EngineState*>(user_data);
    std::lock_guard<std::mutex> lock(state->mutex);
    state->log_count++;
    state->last_log_level = level;
    state->last_log_message = message == nullptr ? "" : message;
}

void onCommandBuffersReady(void* user_data, uint64_t sync_token, const asagiri_vulkan_handle* command_buffers,
                           uint32_t command_buffer_count) {
    EngineState* state = static_cast<EngineState*>(user_data);
    CallbackEvent event;
    event.kind = CallbackKind::CommandBuffersReady;
    event.sync_token = sync_token;
    event.command_buffer_count = command_buffer_count;
    if (command_buffer_count != 0 && command_buffers == nullptr) { event.handles_nonzero = false; }
    for (uint32_t i = 0; i < command_buffer_count; ++i) {
        if (command_buffers == nullptr || command_buffers[i] == 0) { event.handles_nonzero = false; }
    }

    EngineSubmission submission;
    if (!findSubmission(*state, sync_token, submission)) {
        {
            std::lock_guard<std::mutex> lock(state->mutex);
            state->submit_failed = true;
            state->events.push_back(event);
        }
        state->cv.notify_all();
        return;
    }

    std::vector<VkCommandBuffer> buffers;
    buffers.reserve(command_buffer_count);
    if (command_buffers != nullptr) {
        for (uint32_t i = 0; i < command_buffer_count; ++i) {
            buffers.push_back(u64_to_handle<VkCommandBuffer>(command_buffers[i]));
        }
    }
    VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    VkSubmitInfo submitInfo{};
    submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.waitSemaphoreCount = submission.has_wait ? 1u : 0u;
    submitInfo.pWaitSemaphores = submission.has_wait ? &submission.wait_semaphore : nullptr;
    submitInfo.pWaitDstStageMask = submission.has_wait ? &waitStage : nullptr;
    submitInfo.commandBufferCount = static_cast<uint32_t>(buffers.size());
    submitInfo.pCommandBuffers = buffers.empty() ? nullptr : buffers.data();
    submitInfo.signalSemaphoreCount = 1;
    submitInfo.pSignalSemaphores = &submission.signal_semaphore;
    const VkResult result = state->context->vk.queueSubmit(state->context->queue, 1, &submitInfo, submission.fence);
    {
        std::lock_guard<std::mutex> lock(state->mutex);
        if (result != VK_SUCCESS) { state->submit_failed = true; }
        state->events.push_back(event);
    }
    state->cv.notify_all();
}

void onSubmitDone(void* user_data, uint64_t sync_token) {
    EngineState* state = static_cast<EngineState*>(user_data);
    CallbackEvent event;
    event.kind = CallbackKind::SubmissionDone;
    event.sync_token = sync_token;
    {
        std::lock_guard<std::mutex> lock(state->mutex);
        state->events.push_back(event);
    }
    state->cv.notify_all();
}

void onFrameDone(void* user_data, uint64_t frame_number) {
    EngineState* state = static_cast<EngineState*>(user_data);
    CallbackEvent event;
    event.kind = CallbackKind::FrameDone;
    event.frame_number = frame_number;
    {
        std::lock_guard<std::mutex> lock(state->mutex);
        state->events.push_back(event);
    }
    state->cv.notify_all();
}

asagiri_result onSubmitReadback(void*, asagiri_vulkan_handle, asagiri_vulkan_handle) { return ASAGIRI_RESULT_OK; }

void onRangeGpuWritten(void* user_data, uint64_t address, uint64_t length) {
    EngineState* state = static_cast<EngineState*>(user_data);
    if (state == nullptr) { return; }
    std::lock_guard<std::mutex> lock(state->mutex);
    RangeWrittenCall call;
    call.address = address;
    call.length = length;
    state->written_ranges.push_back(call);
}

asagiri_create_info makeCreateInfo(TestContext& ctx, EngineState& state) {
    asagiri_create_info info{};
    info.size = sizeof(info);
    info.version = ASAGIRI_INTERFACE_VERSION;
    info.device = handle_to_u64(ctx.device);
    info.queue = handle_to_u64(ctx.queue);
    info.queue_family_index = ctx.queueFamily;
    info.host_memory_type_index = 0;
    info.host_memory_coherent = 1;
    info.settings.size = sizeof(info.settings);
    info.settings.version = ASAGIRI_INTERFACE_VERSION;
    info.settings.flags = 0;
    info.callbacks.size = sizeof(info.callbacks);
    info.callbacks.version = ASAGIRI_INTERFACE_VERSION;
    info.callbacks.memory_find = onMemoryFind;
    info.callbacks.memory_find_run = onMemoryFindRun;
    info.callbacks.object_find = onObjectFind;
    info.callbacks.shader_get = onShaderGet;
    info.callbacks.submission_done = onSubmitDone;
    info.callbacks.frame_done = onFrameDone;
    info.callbacks.effect_point = onEffectPoint;
    info.callbacks.log = onLog;
    info.callbacks.command_buffers_ready = onCommandBuffersReady;
    info.callbacks.submit_readback = onSubmitReadback;
    info.callbacks.range_gpu_written = onRangeGpuWritten;
    info.user_data = &state;
    return info;
}

void testCreateValidAndDestroy(TestContext& ctx) {
    EngineState state;
    state.context = &ctx;
    asagiri_create_info info = makeCreateInfo(ctx, state);
    asagiri* instance = nullptr;
    expect_result("create(valid)", asagiri_create(&info, &instance), ASAGIRI_RESULT_OK);
    expect_true("create(valid) sets instance", instance != nullptr);
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        expect_true("create(valid) does not log", state.log_count == 0);
    }
    if (instance != nullptr) { expect_result("destroy(instance)", asagiri_destroy(instance), ASAGIRI_RESULT_OK); }
    expect_result("destroy(NULL)", asagiri_destroy(nullptr), ASAGIRI_RESULT_INVALID_ARGUMENT);
}

void testUnsupportedCalls(TestContext& ctx) {
    EngineState state;
    state.context = &ctx;
    asagiri_create_info info = makeCreateInfo(ctx, state);
    asagiri* instance = nullptr;
    expect_result("create(valid)", asagiri_create(&info, &instance), ASAGIRI_RESULT_OK);
    if (instance == nullptr) {
        expect_true("create(valid) sets instance", false);
        return;
    }

    asagiri_object_event object{};
    object.size = sizeof(object);
    object.version = ASAGIRI_INTERFACE_VERSION;
    object.kind = ASAGIRI_OBJECT_TEXTURE;
    object.address = 0x1000;
    expect_result("add texture", asagiri_object_changed(instance, &object), ASAGIRI_RESULT_OK);
    object.generation++;
    expect_result("replace texture generation", asagiri_object_changed(instance, &object), ASAGIRI_RESULT_OK);
    expect_true("generation update replaces one entry", asagiri_test_object_cache(instance).size() == 1);
    object.kind = ASAGIRI_OBJECT_POOL;
    expect_result("add pool at same address", asagiri_object_changed(instance, &object), ASAGIRI_RESULT_OK);
    expect_true("object kind distinguishes entries", asagiri_test_object_cache(instance).size() == 2);
    expect_result("remove pool", asagiri_object_removed(instance, &object), ASAGIRI_RESULT_OK);
    object.kind = ASAGIRI_OBJECT_TEXTURE;
    for (uint32_t i = 0; i < kObjectEventCycles; ++i) {
        object.generation = i + 1;
        expect_result("object_changed", asagiri_object_changed(instance, &object), ASAGIRI_RESULT_OK);
        expect_true("one live object", asagiri_test_object_cache(instance).size() == 1);
        expect_result("object_removed", asagiri_object_removed(instance, &object), ASAGIRI_RESULT_OK);
        expect_true("no live objects after removal", asagiri_test_object_cache(instance).size() == 0);
        object.address++;
    }
    expect_result("remove unknown object", asagiri_object_removed(instance, &object), ASAGIRI_RESULT_OK);
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        expect_true("valid object events do not log", state.log_count == 0);
    }

    expect_result("object_changed(NULL object)", asagiri_object_changed(instance, nullptr),
                  ASAGIRI_RESULT_INVALID_ARGUMENT);
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        expect_true("invalid object event logs once", state.log_count == 1);
        expect_true("invalid object event logs error", state.last_log_level == ASAGIRI_LOG_ERROR);
        state.log_count = 0;
    }

    auto expectInvalidRange = [&state](const char* what, asagiri_result result) {
        expect_result(what, result, ASAGIRI_RESULT_INVALID_ARGUMENT);
        std::lock_guard<std::mutex> lock(state.mutex);
        expect_true("invalid range call logs once", state.log_count == 1);
        expect_true("invalid range call logs error", state.last_log_level == ASAGIRI_LOG_ERROR);
        state.log_count = 0;
        state.last_log_level = ASAGIRI_LOG_INFO;
    };

    asagiri_range range{};
    range.size = sizeof(range);
    range.version = ASAGIRI_INTERFACE_VERSION;
    expectInvalidRange("range_need_read", asagiri_range_need_read(instance, &range));
    expectInvalidRange("range_need_write", asagiri_range_need_write(instance, &range));

    auto expectInvalidTarget = [&state](const char* what, asagiri_result result) {
        expect_result(what, result, ASAGIRI_RESULT_INVALID_ARGUMENT);
        std::lock_guard<std::mutex> lock(state.mutex);
        expect_true("invalid target call logs once", state.log_count == 1);
        expect_true("invalid target call logs error", state.last_log_level == ASAGIRI_LOG_ERROR);
        state.log_count = 0;
        state.last_log_level = ASAGIRI_LOG_INFO;
    };

    asagiri_target target{};
    target.size = sizeof(target);
    target.version = ASAGIRI_INTERFACE_VERSION;
    expectInvalidTarget("target_acquire", asagiri_target_acquire(instance, &target));
    expectInvalidTarget("target_release", asagiri_target_release(instance, &target));

    expect_result("destroy(instance)", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
}

void testSubmissionValidation(TestContext& ctx) {
    EngineState state;
    state.context = &ctx;
    asagiri_create_info info = makeCreateInfo(ctx, state);
    asagiri* instance = nullptr;
    expect_result("create(valid)", asagiri_create(&info, &instance), ASAGIRI_RESULT_OK);
    if (instance == nullptr) {
        expect_true("create(valid) sets instance", false);
        return;
    }

    VkFenceCreateInfo fenceInfo{};
    fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    fenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    VkFence fence = VK_NULL_HANDLE;
    expect_true("create validation fence", ctx.vk.createFence(ctx.device, &fenceInfo, nullptr, &fence) == VK_SUCCESS);
    VkSemaphoreCreateInfo semaphoreInfo{};
    semaphoreInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    VkSemaphore semaphore = VK_NULL_HANDLE;
    expect_true("create validation semaphore",
                ctx.vk.createSemaphore(ctx.device, &semaphoreInfo, nullptr, &semaphore) == VK_SUCCESS);

    asagiri_command_list list{};
    list.size = sizeof(list);
    list.version = ASAGIRI_INTERFACE_VERSION;
    list.data = kBarrierList;
    list.length = sizeof(kBarrierList);
    asagiri_submission_target target{};
    target.size = sizeof(target);
    target.version = ASAGIRI_INTERFACE_VERSION;
    target.name = "screen";
    target.entry_layout = 0;
    target.exit_layout = 0;
    const asagiri_vulkan_handle signalSemaphore = handle_to_u64(semaphore);
    asagiri_submission base{};
    base.size = sizeof(base);
    base.version = ASAGIRI_INTERFACE_VERSION;
    base.command_lists = &list;
    base.command_list_count = 1;
    base.sync_token = 99;
    base.wait_semaphores = nullptr;
    base.wait_semaphore_count = 0;
    base.signal_semaphores = &signalSemaphore;
    base.signal_semaphore_count = 1;
    base.targets = &target;
    base.target_count = 1;
    base.frame_number = 0;
    base.completion_fence = handle_to_u64(fence);
    base.is_frame_last = 0;

    auto expectInvalid = [&state](const char* what, asagiri_result result, const char* reason) {
        expect_result(what, result, ASAGIRI_RESULT_INVALID_ARGUMENT);
        expect_true("invalid submission sets reason", reason != nullptr);
        std::lock_guard<std::mutex> lock(state.mutex);
        expect_true("invalid submission logs once", state.log_count == 1);
        expect_true("invalid submission logs error", state.last_log_level == ASAGIRI_LOG_ERROR);
        expect_true("invalid submission logs the reason", reason != nullptr && state.last_log_message == reason);
        expect_true("invalid submission records no callback", state.events.empty());
        state.log_count = 0;
        state.last_log_level = ASAGIRI_LOG_INFO;
        state.last_log_message.clear();
    };
    auto submitAndCheck = [&instance, &expectInvalid](const char* what, const asagiri_submission* submission) {
        const char* reason = nullptr;
        const asagiri_result result = asagiri_submission_submit(instance, submission, &reason);
        expectInvalid(what, result, reason);
    };

    submitAndCheck("submission_submit(NULL submission)", nullptr);

    asagiri_submission submission = base;
    submission.size = static_cast<uint32_t>(sizeof(submission) - 1);
    submitAndCheck("submission_submit(size mismatch)", &submission);

    submission = base;
    submission.version = ASAGIRI_INTERFACE_VERSION + 1u;
    submitAndCheck("submission_submit(version mismatch)", &submission);

    submission = base;
    submission.command_lists = nullptr;
    submission.command_list_count = 1;
    submitAndCheck("submission_submit(command_lists NULL)", &submission);

    asagiri_command_list badList = list;
    badList.size = static_cast<uint32_t>(sizeof(badList) - 1);
    submission = base;
    submission.command_lists = &badList;
    submitAndCheck("submission_submit(command list size mismatch)", &submission);

    badList = list;
    badList.version = ASAGIRI_INTERFACE_VERSION + 1u;
    submission = base;
    submission.command_lists = &badList;
    submitAndCheck("submission_submit(command list version mismatch)", &submission);

    badList = list;
    badList.data = nullptr;
    badList.length = sizeof(kBarrierList);
    submission = base;
    submission.command_lists = &badList;
    submitAndCheck("submission_submit(command list data NULL)", &submission);

    submission = base;
    submission.wait_semaphores = nullptr;
    submission.wait_semaphore_count = 1;
    submitAndCheck("submission_submit(wait_semaphores NULL)", &submission);

    submission = base;
    submission.signal_semaphores = nullptr;
    submission.signal_semaphore_count = 1;
    submitAndCheck("submission_submit(signal_semaphores NULL)", &submission);

    submission = base;
    submission.targets = nullptr;
    submission.target_count = 1;
    submitAndCheck("submission_submit(targets NULL)", &submission);

    asagiri_submission_target badTarget = target;
    badTarget.size = static_cast<uint32_t>(sizeof(badTarget) - 1);
    submission = base;
    submission.targets = &badTarget;
    submitAndCheck("submission_submit(target size mismatch)", &submission);

    badTarget = target;
    badTarget.version = ASAGIRI_INTERFACE_VERSION + 1u;
    submission = base;
    submission.targets = &badTarget;
    submitAndCheck("submission_submit(target version mismatch)", &submission);

    badTarget = target;
    badTarget.name = nullptr;
    submission = base;
    submission.targets = &badTarget;
    submitAndCheck("submission_submit(target name NULL)", &submission);

    submission = base;
    submission.completion_fence = 0;
    submitAndCheck("submission_submit(completion_fence 0)", &submission);

    submission = base;
    submission.is_frame_last = 2;
    submitAndCheck("submission_submit(is_frame_last 2)", &submission);

    uint8_t hostBytes[4] = {1, 2, 3, 4};
    asagiri_host_buffer_bind hostBind{};
    hostBind.stage = 2;
    hostBind.slot = 0;
    hostBind.size = sizeof(hostBytes);
    hostBind.data = hostBytes;
    submission = base;
    submission.host_buffers = nullptr;
    submission.host_buffer_count = 1;
    submitAndCheck("submission_submit(host_buffers NULL)", &submission);

    asagiri_host_buffer_bind badHost = hostBind;
    badHost.data = nullptr;
    submission = base;
    submission.host_buffers = &badHost;
    submission.host_buffer_count = 1;
    submitAndCheck("submission_submit(host buffer data NULL)", &submission);

    badHost = hostBind;
    badHost.size = 0;
    submission = base;
    submission.host_buffers = &badHost;
    submission.host_buffer_count = 1;
    submitAndCheck("submission_submit(host buffer size 0)", &submission);
    badHost.size = UINT64_MAX;
    submitAndCheck("submission_submit(host buffer size overflow)", &submission);

    submission = base;
    submission.completion_fence = 0;
    const asagiri_result nullReasonResult = asagiri_submission_submit(instance, &submission, nullptr);
    expect_result("submission_submit(out_reason NULL)", nullReasonResult, ASAGIRI_RESULT_INVALID_ARGUMENT);
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        expect_true("out_reason NULL logs once", state.log_count == 1);
        expect_true("out_reason NULL logs error", state.last_log_level == ASAGIRI_LOG_ERROR);
        expect_true("out_reason NULL records no callback", state.events.empty());
        state.log_count = 0;
        state.last_log_level = ASAGIRI_LOG_INFO;
        state.last_log_message.clear();
    }

    // A valid first list and a valid prefix of list 1 must both be discarded on refusal.
    auto rejectSecond = [&](const uint32_t* bytes, size_t length, const char* name, const char* code,
                            asagiri_log_level level = ASAGIRI_LOG_ERROR) {
        asagiri_command_list lists[]{list, list};
        lists[1].data = bytes;
        lists[1].length = length;
        submission = base;
        submission.command_lists = lists;
        submission.command_list_count = 2;
        const char* reason = nullptr;
        expect_result("bad second list", asagiri_submission_submit(instance, &submission, &reason),
                      ASAGIRI_RESULT_UNSUPPORTED);
        const std::string text = reason ? reason : "";
        expect_true("refusal identifies list and byte offset",
                    text.find("list 1") != std::string::npos && text.find("offset 24") != std::string::npos);
        expect_true("refusal names opcode and number",
                    text.find(name) != std::string::npos && text.find(code) != std::string::npos);
        std::lock_guard<std::mutex> lock(state.mutex);
        expect_true("one refusal log", state.log_count == 1 && state.last_log_level == level &&
                                        state.last_log_message == text);
        state.log_count = 0;
    };
    const uint32_t unknown[] = {7, 8, 8, 0, 1, 0, 999, 0, 0, 0};
    const uint32_t dispatch[] = {7, 8, 8, 0, 1, 0, 16, 16, 16, 0, 1, 1, 1, 0};
    const uint32_t missing_pool[] = {7, 8, 8, 0, 1, 0, 1, 16, 16, 0, 0x1234, 0, 7, 8};
    const uint32_t viewport[] = {7, 8, 8, 0, 1, 0, 4, 24, 24, 0, 16, 0, 0, 0, 0, 0};
    const uint32_t draw[] = {7, 8, 8, 0, 1, 0, 15, 40, 40, 0, 0, 1, 0, 3, 0, 0, 0, 0, 0, 1};
    rejectSecond(unknown, sizeof(unknown), "UNKNOWN", "999");
    rejectSecond(dispatch, sizeof(dispatch), "DISPATCH", "code 16");
    rejectSecond(missing_pool, sizeof(missing_pool), "SET_TEXTURE_POOL", "code 1", ASAGIRI_LOG_WARNING);
    rejectSecond(viewport, sizeof(viewport), "SET_VIEWPORT", "code 4");
    rejectSecond(draw, sizeof(draw), "DRAW", "code 15");
    rejectSecond(draw, sizeof(draw) - sizeof(uint32_t), "DRAW", "code 15");

    expect_result("destroy(instance)", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
    expect_true("refused submissions produce no ready or completion callbacks", state.events.empty());
    if (semaphore != VK_NULL_HANDLE) { ctx.vk.destroySemaphore(ctx.device, semaphore, nullptr); }
    if (fence != VK_NULL_HANDLE) { ctx.vk.destroyFence(ctx.device, fence, nullptr); }
}

void testSubmissionLoop(TestContext& ctx) {
    EngineState* state = new EngineState();
    state->context = &ctx;
    asagiri_create_info info = makeCreateInfo(ctx, *state);
    asagiri* instance = nullptr;
    expect_result("create(valid)", asagiri_create(&info, &instance), ASAGIRI_RESULT_OK);
    if (instance == nullptr) {
        expect_true("create(valid) sets instance", false);
        delete state;
        return;
    }

    const uint64_t tokens[3] = {1, 2, 3};
    const uint64_t frames[3] = {0, 0, 1};
    const uint32_t frameLast[3] = {0, 1, 1};
    VkFence fences[3] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkSemaphore semaphores[3] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
    for (int i = 0; i < 3; ++i) {
        VkFenceCreateInfo fenceInfo{};
        fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        expect_true("create submission fence",
                    ctx.vk.createFence(ctx.device, &fenceInfo, nullptr, &fences[i]) == VK_SUCCESS);
        VkSemaphoreCreateInfo semaphoreInfo{};
        semaphoreInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        expect_true("create submission semaphore",
                    ctx.vk.createSemaphore(ctx.device, &semaphoreInfo, nullptr, &semaphores[i]) == VK_SUCCESS);
    }
    {
        std::lock_guard<std::mutex> lock(state->mutex);
        for (int i = 0; i < 3; ++i) {
            EngineSubmission record;
            record.sync_token = tokens[i];
            record.fence = fences[i];
            record.signal_semaphore = semaphores[i];
            record.has_wait = i == 1;
            record.wait_semaphore = i == 1 ? semaphores[0] : VK_NULL_HANDLE;
            state->submissions.push_back(record);
        }
    }

    asagiri_command_list list{};
    list.size = sizeof(list);
    list.version = ASAGIRI_INTERFACE_VERSION;
    list.data = kBarrierList;
    list.length = sizeof(kBarrierList);
    for (int i = 0; i < 3; ++i) {
        const asagiri_vulkan_handle signalHandle = handle_to_u64(semaphores[i]);
        asagiri_vulkan_handle waitHandle = 0;
        asagiri_submission submission{};
        submission.size = sizeof(submission);
        submission.version = ASAGIRI_INTERFACE_VERSION;
        submission.command_lists = &list;
        submission.command_list_count = 1;
        submission.sync_token = tokens[i];
        if (i == 1) {
            waitHandle = handle_to_u64(semaphores[0]);
            submission.wait_semaphores = &waitHandle;
            submission.wait_semaphore_count = 1;
        }
        submission.signal_semaphores = &signalHandle;
        submission.signal_semaphore_count = 1;
        submission.targets = nullptr;
        submission.target_count = 0;
        submission.frame_number = frames[i];
        submission.completion_fence = handle_to_u64(fences[i]);
        submission.is_frame_last = frameLast[i];
        const char* reason = nullptr;
        const asagiri_result result = asagiri_submission_submit(instance, &submission, &reason);
        expect_result("submission_submit(valid)", result, ASAGIRI_RESULT_OK);
        expect_true("submission_submit(valid) sets no reason", reason == nullptr);
    }

    waitForEventCount(*state, 8, "three-submission callbacks");
    std::vector<CallbackEvent> events;
    {
        std::lock_guard<std::mutex> lock(state->mutex);
        events = state->events;
        expect_true("three submissions do not fail to submit", !state->submit_failed);
        expect_true("three submissions do not log", state->log_count == 0);
    }
    expect_true("eight callbacks recorded", events.size() == 8);

    auto findTokenEvent = [&events](CallbackKind kind, uint64_t token) {
        for (size_t i = 0; i < events.size(); ++i) {
            if (events[i].kind == kind && events[i].sync_token == token) { return i; }
        }
        return events.size();
    };

    std::vector<uint64_t> readyTokens;
    for (const CallbackEvent& event : events) {
        if (event.kind == CallbackKind::CommandBuffersReady) {
            expect_true("command_buffers_ready returns one buffer", event.command_buffer_count == 1);
            expect_true("command_buffers_ready handles are not 0", event.handles_nonzero);
            readyTokens.push_back(event.sync_token);
        }
    }
    expect_true("three command_buffers_ready callbacks", readyTokens.size() == 3);
    for (size_t i = 0; i < readyTokens.size() && i < 3; ++i) {
        expect_true("command_buffers_ready in submit order", readyTokens[i] == tokens[i]);
    }
    for (uint64_t token : tokens) {
        const size_t readyIndex = findTokenEvent(CallbackKind::CommandBuffersReady, token);
        const size_t doneIndex = findTokenEvent(CallbackKind::SubmissionDone, token);
        expect_true("command_buffers_ready before submission_done", readyIndex < doneIndex);
    }

    std::vector<uint64_t> doneTokens;
    std::vector<CallbackEvent> completionEvents;
    for (const CallbackEvent& event : events) {
        if (event.kind == CallbackKind::SubmissionDone) {
            doneTokens.push_back(event.sync_token);
            completionEvents.push_back(event);
        } else if (event.kind == CallbackKind::FrameDone) {
            completionEvents.push_back(event);
        }
    }
    expect_true("three submission_done callbacks", doneTokens.size() == 3);
    for (size_t i = 0; i < doneTokens.size() && i < 3; ++i) {
        expect_true("submission_done in submit order", doneTokens[i] == tokens[i]);
    }
    expect_true("five completion callbacks", completionEvents.size() == 5);
    if (completionEvents.size() == 5) {
        expect_true("completion order: submission_done token 1",
                    completionEvents[0].kind == CallbackKind::SubmissionDone && completionEvents[0].sync_token == 1);
        expect_true("completion order: submission_done token 2",
                    completionEvents[1].kind == CallbackKind::SubmissionDone && completionEvents[1].sync_token == 2);
        expect_true("completion order: frame_done 0",
                    completionEvents[2].kind == CallbackKind::FrameDone && completionEvents[2].frame_number == 0);
        expect_true("completion order: submission_done token 3",
                    completionEvents[3].kind == CallbackKind::SubmissionDone && completionEvents[3].sync_token == 3);
        expect_true("completion order: frame_done 1",
                    completionEvents[4].kind == CallbackKind::FrameDone && completionEvents[4].frame_number == 1);
    }

    expect_result("destroy(instance)", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
    for (int i = 0; i < 3; ++i) {
        if (semaphores[i] != VK_NULL_HANDLE) { ctx.vk.destroySemaphore(ctx.device, semaphores[i], nullptr); }
        if (fences[i] != VK_NULL_HANDLE) { ctx.vk.destroyFence(ctx.device, fences[i], nullptr); }
    }
    delete state;
}

void appendU32(std::vector<uint8_t>& out, uint32_t value) {
    out.push_back(static_cast<uint8_t>(value & 0xFFu));
    out.push_back(static_cast<uint8_t>((value >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>((value >> 16) & 0xFFu));
    out.push_back(static_cast<uint8_t>((value >> 24) & 0xFFu));
}

void appendU64(std::vector<uint8_t>& out, uint64_t value) {
    appendU32(out, static_cast<uint32_t>(value & 0xFFFFFFFFu));
    appendU32(out, static_cast<uint32_t>(value >> 32));
}

std::vector<uint8_t> makeSetTexturePoolList(uint64_t pool, uint32_t generation, uint32_t native_epoch) {
    constexpr uint32_t kSetTexturePoolCode = 1u;
    constexpr uint32_t kSetPoolBytes = 16u;
    std::vector<uint8_t> list;
    appendU32(list, kSetTexturePoolCode);
    appendU32(list, kSetPoolBytes);
    appendU32(list, kSetPoolBytes);
    appendU32(list, 0u);
    appendU64(list, pool);
    appendU32(list, generation);
    appendU32(list, native_epoch);
    return list;
}

void testPoolValidation(TestContext& ctx) {
    EngineState state;
    state.context = &ctx;
    asagiri_create_info info = makeCreateInfo(ctx, state);
    asagiri* instance = nullptr;
    expect_result("pool validation create", asagiri_create(&info, &instance), ASAGIRI_RESULT_OK);
    if (instance == nullptr) {
        expect_true("pool validation create sets instance", false);
        return;
    }

    constexpr uint64_t kPoolAddress = 0x12345000ULL;
    constexpr uint32_t kPoolGeneration = 7u;
    std::vector<uint8_t> missing_list = makeSetTexturePoolList(kPoolAddress, kPoolGeneration, 1u);
    asagiri_command_list missing_cl{};
    missing_cl.size = sizeof(missing_cl);
    missing_cl.version = ASAGIRI_INTERFACE_VERSION;
    missing_cl.data = missing_list.data();
    missing_cl.length = missing_list.size();
    asagiri_submission missing_submission{};
    missing_submission.size = sizeof(missing_submission);
    missing_submission.version = ASAGIRI_INTERFACE_VERSION;
    missing_submission.command_lists = &missing_cl;
    missing_submission.command_list_count = 1;
    missing_submission.sync_token = 101;
    missing_submission.completion_fence = 0x1234;
    const char* reason = nullptr;
    expect_result("non-zero missing pool is refused",
                  asagiri_submission_submit(instance, &missing_submission, &reason), ASAGIRI_RESULT_UNSUPPORTED);
    const char* kExpectedMissingReason = "asagiri_submission_submit: list 0: offset 0: SET_TEXTURE_POOL (code 1): texture pool not found";
    expect_true("missing pool sets texture pool reason",
                reason != nullptr && std::string(reason) == kExpectedMissingReason);
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        expect_true("missing pool calls object_find once", state.object_find_calls.size() == 1);
        if (state.object_find_calls.size() == 1) {
            expect_true("missing pool object_find address", state.object_find_calls[0].address == kPoolAddress);
            expect_true("missing pool object_find generation", state.object_find_calls[0].generation == kPoolGeneration);
        }
        expect_true("missing pool logs once", state.log_count == 1);
        expect_true("missing pool logs warning", state.last_log_level == ASAGIRI_LOG_WARNING);
        expect_true("missing pool records no callbacks", state.events.empty());
        state.log_count = 0;
        state.last_log_level = ASAGIRI_LOG_INFO;
        state.last_log_message.clear();
        state.object_find_calls.clear();
    }

    VkFenceCreateInfo fence_info{};
    fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence fence = VK_NULL_HANDLE;
    expect_true("create pool fence", ctx.vk.createFence(ctx.device, &fence_info, nullptr, &fence) == VK_SUCCESS);
    VkSemaphoreCreateInfo semaphore_info{};
    semaphore_info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    VkSemaphore semaphore = VK_NULL_HANDLE;
    expect_true("create pool semaphore",
                ctx.vk.createSemaphore(ctx.device, &semaphore_info, nullptr, &semaphore) == VK_SUCCESS);
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        EngineSubmission record;
        record.sync_token = 102;
        record.fence = fence;
        record.signal_semaphore = semaphore;
        record.has_wait = false;
        state.submissions.push_back(record);
    }
    std::vector<uint8_t> zero_list = makeSetTexturePoolList(0ULL, 9u, 2u);
    asagiri_command_list zero_cl{};
    zero_cl.size = sizeof(zero_cl);
    zero_cl.version = ASAGIRI_INTERFACE_VERSION;
    zero_cl.data = zero_list.data();
    zero_cl.length = zero_list.size();
    const asagiri_vulkan_handle signal_handle = handle_to_u64(semaphore);
    asagiri_submission zero_submission{};
    zero_submission.size = sizeof(zero_submission);
    zero_submission.version = ASAGIRI_INTERFACE_VERSION;
    zero_submission.command_lists = &zero_cl;
    zero_submission.command_list_count = 1;
    zero_submission.sync_token = 102;
    zero_submission.signal_semaphores = &signal_handle;
    zero_submission.signal_semaphore_count = 1;
    zero_submission.completion_fence = handle_to_u64(fence);
    reason = nullptr;
    expect_result("zero pool is accepted", asagiri_submission_submit(instance, &zero_submission, &reason),
                  ASAGIRI_RESULT_OK);
    expect_true("zero pool sets no reason", reason == nullptr);
    waitForEventCount(state, 2, "zero pool callbacks");
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        expect_true("zero pool does not call object_find", state.object_find_calls.empty());
        expect_true("zero pool does not log", state.log_count == 0);
        expect_true("zero pool does not fail submit", !state.submit_failed);
    }
    expect_result("destroy pool validation instance", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
    if (semaphore != VK_NULL_HANDLE) { ctx.vk.destroySemaphore(ctx.device, semaphore, nullptr); }
    if (fence != VK_NULL_HANDLE) { ctx.vk.destroyFence(ctx.device, fence, nullptr); }
}

std::vector<uint8_t> makeStorageDrawList(uint64_t address, uint64_t size) {
    constexpr uint32_t kBindBufferCode = 13u;
    constexpr uint32_t kBindBufferPayloadBytes = 32u;
    constexpr uint32_t kDrawCode = 15u;
    constexpr uint32_t kDrawPayloadBytes = 40u;
    std::vector<uint8_t> list;
    appendU32(list, kBindBufferCode);
    appendU32(list, kBindBufferPayloadBytes);
    appendU32(list, kBindBufferPayloadBytes);
    appendU32(list, 0u);
    appendU32(list, 1u);
    appendU32(list, 2u);
    appendU32(list, 0u);
    appendU32(list, 0u);
    // Bind a different range from the clear below. A skipped draw must not
    // report a write to this storage binding, even with a host override.
    appendU64(list, address + size);
    appendU64(list, size);
    appendU32(list, kDrawCode);
    appendU32(list, kDrawPayloadBytes);
    appendU32(list, kDrawPayloadBytes);
    appendU32(list, 0u);
    for (int i = 0; i < 8; ++i) { appendU32(list, 0u); }
    appendU64(list, 0ULL);
    // The full renderer correctly skips a zero-vertex draw. Issue a real GPU
    // write so both submissions must report exactly the same storage range.
    constexpr uint32_t kClearBufferCode = 35;
    appendU32(list, kClearBufferCode);
    appendU32(list, 24);
    appendU32(list, 24);
    appendU32(list, 0);
    appendU64(list, address);
    appendU64(list, size);
    appendU32(list, 0);
    appendU32(list, 0);
    return list;
}

void testHostBufferOverrides(TestContext& ctx) {
    EngineState state;
    state.context = &ctx;
    asagiri_create_info info = makeCreateInfo(ctx, state);
    asagiri* instance = nullptr;
    expect_result("host override create", asagiri_create(&info, &instance), ASAGIRI_RESULT_OK);
    if (instance == nullptr) {
        expect_true("host override create sets instance", false);
        return;
    }

    VkFence fences[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    VkSemaphore semaphores[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    for (int i = 0; i < 2; ++i) {
        VkFenceCreateInfo fenceInfo{};
        fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        expect_true("create host override fence",
                    ctx.vk.createFence(ctx.device, &fenceInfo, nullptr, &fences[i]) == VK_SUCCESS);
        VkSemaphoreCreateInfo semaphoreInfo{};
        semaphoreInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        expect_true("create host override semaphore",
                    ctx.vk.createSemaphore(ctx.device, &semaphoreInfo, nullptr, &semaphores[i]) == VK_SUCCESS);
    }
    const uint64_t tokens[2] = {201, 202};
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        for (int i = 0; i < 2; ++i) {
            EngineSubmission record;
            record.sync_token = tokens[i];
            record.fence = fences[i];
            record.signal_semaphore = semaphores[i];
            record.has_wait = false;
            state.submissions.push_back(record);
        }
    }

    constexpr uint64_t kStorageAddress = 0x56780000ULL;
    constexpr uint64_t kStorageSize = 0x100ULL;
    std::vector<uint8_t> list_bytes = makeStorageDrawList(kStorageAddress, kStorageSize);
    asagiri_command_list list{};
    list.size = sizeof(list);
    list.version = ASAGIRI_INTERFACE_VERSION;
    list.data = list_bytes.data();
    list.length = list_bytes.size();

    auto submit = [&instance, &list, &fences, &semaphores](int index, const asagiri_host_buffer_bind* hosts,
                                                           uint32_t host_count, const char* what) {
        const asagiri_vulkan_handle signalHandle = handle_to_u64(semaphores[index]);
        asagiri_submission submission{};
        submission.size = sizeof(submission);
        submission.version = ASAGIRI_INTERFACE_VERSION;
        submission.command_lists = &list;
        submission.command_list_count = 1;
        submission.sync_token = index == 0 ? 201 : 202;
        submission.signal_semaphores = &signalHandle;
        submission.signal_semaphore_count = 1;
        submission.completion_fence = handle_to_u64(fences[index]);
        submission.host_buffer_count = host_count;
        submission.host_buffers = hosts;
        const char* reason = nullptr;
        expect_result(what, asagiri_submission_submit(instance, &submission, &reason), ASAGIRI_RESULT_OK);
        expect_true("host override submit sets no reason", reason == nullptr);
    };

    submit(0, nullptr, 0, "submit with no host overrides");
    waitForEventCount(state, 2, "no host override callbacks");
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        expect_true("no host override records one range", state.written_ranges.size() == 1);
        if (state.written_ranges.size() == 1) {
            expect_true("no host override range address", state.written_ranges[0].address == kStorageAddress);
            expect_true("no host override range length", state.written_ranges[0].length == kStorageSize);
        }
        expect_true("no host override does not log", state.log_count == 0);
        state.written_ranges.clear();
    }

    uint8_t hostData[16];
    for (size_t i = 0; i < sizeof(hostData); ++i) { hostData[i] = static_cast<uint8_t>(0xA0u + i); }
    asagiri_host_buffer_bind hostBind{};
    hostBind.stage = 2;
    hostBind.slot = 0;
    hostBind.size = sizeof(hostData);
    hostBind.data = hostData;
    submit(1, &hostBind, 1, "submit with host override");
    waitForEventCount(state, 4, "host override callbacks");
    {
        std::lock_guard<std::mutex> lock(state.mutex);
        expect_true("host override records one matching range", state.written_ranges.size() == 1);
        if (state.written_ranges.size() == 1) {
            expect_true("host override range address", state.written_ranges[0].address == kStorageAddress);
            expect_true("host override range length", state.written_ranges[0].length == kStorageSize);
        }
        expect_true("host override does not log", state.log_count == 0);
        expect_true("host override does not fail submit", !state.submit_failed);
    }

    expect_result("destroy host override instance", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
    for (int i = 0; i < 2; ++i) {
        if (semaphores[i] != VK_NULL_HANDLE) { ctx.vk.destroySemaphore(ctx.device, semaphores[i], nullptr); }
        if (fences[i] != VK_NULL_HANDLE) { ctx.vk.destroyFence(ctx.device, fences[i], nullptr); }
    }
}

void testDestroyDrains(TestContext& ctx) {
    EngineState* state = new EngineState();
    state->context = &ctx;
    asagiri_create_info info = makeCreateInfo(ctx, *state);
    asagiri* instance = nullptr;
    expect_result("create(valid)", asagiri_create(&info, &instance), ASAGIRI_RESULT_OK);
    if (instance == nullptr) {
        expect_true("create(valid) sets instance", false);
        delete state;
        return;
    }

    VkFenceCreateInfo fenceInfo{};
    fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence fence = VK_NULL_HANDLE;
    expect_true("create drain fence", ctx.vk.createFence(ctx.device, &fenceInfo, nullptr, &fence) == VK_SUCCESS);
    VkSemaphoreCreateInfo semaphoreInfo{};
    semaphoreInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    VkSemaphore semaphore = VK_NULL_HANDLE;
    expect_true("create drain semaphore",
                ctx.vk.createSemaphore(ctx.device, &semaphoreInfo, nullptr, &semaphore) == VK_SUCCESS);
    {
        std::lock_guard<std::mutex> lock(state->mutex);
        EngineSubmission record;
        record.sync_token = 7;
        record.fence = fence;
        record.signal_semaphore = semaphore;
        record.has_wait = false;
        record.wait_semaphore = VK_NULL_HANDLE;
        state->submissions.push_back(record);
    }

    asagiri_command_list list{};
    list.size = sizeof(list);
    list.version = ASAGIRI_INTERFACE_VERSION;
    list.data = kBarrierList;
    list.length = sizeof(kBarrierList);
    const asagiri_vulkan_handle signalHandle = handle_to_u64(semaphore);
    asagiri_submission submission{};
    submission.size = sizeof(submission);
    submission.version = ASAGIRI_INTERFACE_VERSION;
    submission.command_lists = &list;
    submission.command_list_count = 1;
    submission.sync_token = 7;
    submission.signal_semaphores = &signalHandle;
    submission.signal_semaphore_count = 1;
    submission.frame_number = 0;
    submission.completion_fence = handle_to_u64(fence);
    submission.is_frame_last = 0;
    const char* reason = nullptr;
    expect_result("submission_submit(valid)", asagiri_submission_submit(instance, &submission, &reason),
                  ASAGIRI_RESULT_OK);

    waitForEventCount(*state, 1, "drain command_buffers_ready");
    {
        std::lock_guard<std::mutex> lock(state->mutex);
        expect_true("drain first event is command_buffers_ready",
                    !state->events.empty() && state->events[0].kind == CallbackKind::CommandBuffersReady &&
                        state->events[0].sync_token == 7);
    }

    expect_result("destroy(instance) drains", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
    {
        std::lock_guard<std::mutex> lock(state->mutex);
        CallbackEvent marker;
        marker.kind = CallbackKind::DestroyReturned;
        state->events.push_back(marker);
        bool foundDone = false;
        size_t doneIndex = state->events.size();
        const size_t destroyIndex = state->events.size() - 1;
        for (size_t i = 0; i < state->events.size(); ++i) {
            if (state->events[i].kind == CallbackKind::SubmissionDone && state->events[i].sync_token == 7) {
                foundDone = true;
                doneIndex = i;
                break;
            }
        }
        expect_true("drain submission_done arrived", foundDone);
        expect_true("drain destroy returned after submission_done", foundDone && doneIndex < destroyIndex);
    }
    if (semaphore != VK_NULL_HANDLE) { ctx.vk.destroySemaphore(ctx.device, semaphore, nullptr); }
    if (fence != VK_NULL_HANDLE) { ctx.vk.destroyFence(ctx.device, fence, nullptr); }
    delete state;
}

} // namespace

int main() {
    TestContext ctx;
    std::string error;
    if (!createTestContext(ctx, error)) {
        std::fprintf(stderr, "Vulkan bootstrap failed: %s\n", error.c_str());
        destroyTestContext(ctx);
        return 1;
    }
    testCreateValidAndDestroy(ctx);
    testUnsupportedCalls(ctx);
    testSubmissionValidation(ctx);
    testSubmissionLoop(ctx);
    testPoolValidation(ctx);
    testHostBufferOverrides(ctx);
    testDestroyDrains(ctx);
    destroyTestContext(ctx);
    return failures == 0 ? 0 : 1;
}
