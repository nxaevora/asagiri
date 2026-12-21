// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "asagiri/asagiri.h"

#include <cstdint>
#include <cstdio>

namespace {

struct LogState {
    int count = 0;
    asagiri_log_level last_level = ASAGIRI_LOG_INFO;
};

void* dummy_memory_find(void*, uint64_t, uint64_t) {
    return nullptr;
}

bool dummy_object_find(void*, uint64_t, uint64_t, asagiri_object_desc*) {
    return false;
}

asagiri_result dummy_shader_get(void*, uint64_t, uint64_t, uint32_t, asagiri_shader*) {
    return ASAGIRI_RESULT_UNSUPPORTED;
}

void dummy_submission_done(void*, uint64_t) {}

void dummy_frame_done(void*, uint64_t) {}

void dummy_effect_point(void*, const char*, asagiri_vulkan_handle, const asagiri_target*, uint32_t) {}

void dummy_log(void* user_data, asagiri_log_level level, const char*) {
    LogState* state = static_cast<LogState*>(user_data);
    if (state != nullptr) {
        state->count++;
        state->last_level = level;
    }
}

void dummy_command_buffers_ready(void*, uint64_t, const asagiri_vulkan_handle*, uint32_t) {}

asagiri_create_info make_valid_info(LogState* state) {
    asagiri_create_info info{};
    info.size = sizeof(info);
    info.version = ASAGIRI_INTERFACE_VERSION;
    info.device = 1;
    info.queue = 1;
    info.queue_family_index = 0;
    info.settings.size = sizeof(info.settings);
    info.settings.version = ASAGIRI_INTERFACE_VERSION;
    info.settings.flags = 0;
    info.callbacks.size = sizeof(info.callbacks);
    info.callbacks.version = ASAGIRI_INTERFACE_VERSION;
    info.callbacks.memory_find = dummy_memory_find;
    info.callbacks.object_find = dummy_object_find;
    info.callbacks.shader_get = dummy_shader_get;
    info.callbacks.submission_done = dummy_submission_done;
    info.callbacks.frame_done = dummy_frame_done;
    info.callbacks.effect_point = dummy_effect_point;
    info.callbacks.log = dummy_log;
    info.callbacks.command_buffers_ready = dummy_command_buffers_ready;
    info.user_data = state;
    return info;
}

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

void expect_create_rejected(const char* what, const asagiri_create_info& info) {
    asagiri* out = nullptr;
    expect_result(what, asagiri_create(&info, &out), ASAGIRI_RESULT_INVALID_ARGUMENT);
    expect_true("rejected create leaves out_instance NULL", out == nullptr);
}

void test_create_invalid_arguments() {
    asagiri* out = nullptr;
    expect_result("create(NULL, &out)", asagiri_create(nullptr, &out), ASAGIRI_RESULT_INVALID_ARGUMENT);
    expect_true("create(NULL, &out) leaves out NULL", out == nullptr);

    LogState state;
    asagiri_create_info info = make_valid_info(&state);
    expect_result("create(&info, NULL)", asagiri_create(&info, nullptr), ASAGIRI_RESULT_INVALID_ARGUMENT);
}

void test_create_rejects_null_log() {
    LogState state;
    asagiri_create_info info = make_valid_info(&state);
    info.callbacks.log = nullptr;
    asagiri* out = nullptr;
    expect_result("create(log NULL)", asagiri_create(&info, &out), ASAGIRI_RESULT_INVALID_ARGUMENT);
    expect_true("create(log NULL) leaves out NULL", out == nullptr);
}

void test_create_rejects_wrong_version() {
    LogState state;
    asagiri_create_info info = make_valid_info(&state);
    info.version = 2u;
    asagiri* out = nullptr;
    expect_result("create(version 2)", asagiri_create(&info, &out), ASAGIRI_RESULT_INVALID_ARGUMENT);
    expect_true("create(version 2) leaves out NULL", out == nullptr);
}

void test_create_rejects_bad_headers_and_flags() {
    LogState state;
    asagiri_create_info info = make_valid_info(&state);
    info.size = static_cast<uint32_t>(sizeof(info) - 1);
    expect_create_rejected("create(size mismatch)", info);

    info = make_valid_info(&state);
    info.settings.size = static_cast<uint32_t>(sizeof(info.settings) - 1);
    expect_create_rejected("create(settings size mismatch)", info);

    info = make_valid_info(&state);
    info.settings.version = 2u;
    expect_create_rejected("create(settings version mismatch)", info);

    info = make_valid_info(&state);
    info.settings.flags = 2u;
    expect_create_rejected("create(unknown settings flag)", info);

    info = make_valid_info(&state);
    info.callbacks.size = static_cast<uint32_t>(sizeof(info.callbacks) - 1);
    expect_create_rejected("create(callbacks size mismatch)", info);

    info = make_valid_info(&state);
    info.callbacks.version = 2u;
    expect_create_rejected("create(callbacks version mismatch)", info);
}

void test_create_rejects_each_null_callback() {
    LogState state;
    asagiri_create_info info = make_valid_info(&state);

    info.callbacks.memory_find = nullptr;
    expect_create_rejected("create(memory_find NULL)", info);

    info = make_valid_info(&state);
    info.callbacks.object_find = nullptr;
    expect_create_rejected("create(object_find NULL)", info);

    info = make_valid_info(&state);
    info.callbacks.shader_get = nullptr;
    expect_create_rejected("create(shader_get NULL)", info);

    info = make_valid_info(&state);
    info.callbacks.submission_done = nullptr;
    expect_create_rejected("create(submission_done NULL)", info);

    info = make_valid_info(&state);
    info.callbacks.frame_done = nullptr;
    expect_create_rejected("create(frame_done NULL)", info);

    info = make_valid_info(&state);
    info.callbacks.effect_point = nullptr;
    expect_create_rejected("create(effect_point NULL)", info);

    info = make_valid_info(&state);
    info.callbacks.log = nullptr;
    expect_create_rejected("create(log NULL)", info);

    info = make_valid_info(&state);
    info.callbacks.command_buffers_ready = nullptr;
    expect_create_rejected("create(command_buffers_ready NULL)", info);
}

void test_create_rejects_zero_handles() {
    LogState state;
    asagiri_create_info info = make_valid_info(&state);

    info.device = 0;
    expect_create_rejected("create(device 0)", info);

    info = make_valid_info(&state);
    info.queue = 0;
    expect_create_rejected("create(queue 0)", info);
}

void test_create_valid_and_destroy() {
    LogState state;
    asagiri_create_info info = make_valid_info(&state);
    asagiri* instance = nullptr;
    expect_result("create(valid)", asagiri_create(&info, &instance), ASAGIRI_RESULT_OK);
    expect_true("create(valid) sets instance", instance != nullptr);
    expect_true("create(valid) does not log", state.count == 0);
    if (instance != nullptr) {
        expect_result("destroy(instance)", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
    }
    expect_result("destroy(NULL)", asagiri_destroy(nullptr), ASAGIRI_RESULT_INVALID_ARGUMENT);
}

void test_unsupported_calls() {
    LogState state;
    asagiri_create_info info = make_valid_info(&state);
    asagiri* instance = nullptr;
    expect_result("create(valid)", asagiri_create(&info, &instance), ASAGIRI_RESULT_OK);
    if (instance == nullptr) {
        expect_true("create(valid) sets instance", false);
        return;
    }

    auto expect_unsupported = [&state](const char* what, asagiri_result result) {
        expect_result(what, result, ASAGIRI_RESULT_UNSUPPORTED);
        expect_true("unsupported call logs once", state.count == 1);
        expect_true("unsupported call logs error", state.last_level == ASAGIRI_LOG_ERROR);
        state.count = 0;
        state.last_level = ASAGIRI_LOG_INFO;
    };

    asagiri_submission submission{};
    submission.size = sizeof(submission);
    submission.version = ASAGIRI_INTERFACE_VERSION;
    const char* reason = nullptr;
    expect_unsupported("submission_submit", asagiri_submission_submit(instance, &submission, &reason));
    expect_true("submission_submit sets reason", reason != nullptr);

    expect_unsupported("submission_submit(out_reason NULL)",
                       asagiri_submission_submit(instance, &submission, nullptr));

    asagiri_object_event object{};
    object.size = sizeof(object);
    object.version = ASAGIRI_INTERFACE_VERSION;
    expect_unsupported("object_changed", asagiri_object_changed(instance, &object));
    expect_unsupported("object_removed", asagiri_object_removed(instance, &object));

    asagiri_range range{};
    range.size = sizeof(range);
    range.version = ASAGIRI_INTERFACE_VERSION;
    expect_unsupported("range_need_read", asagiri_range_need_read(instance, &range));
    expect_unsupported("range_need_write", asagiri_range_need_write(instance, &range));

    asagiri_target target{};
    target.size = sizeof(target);
    target.version = ASAGIRI_INTERFACE_VERSION;
    expect_unsupported("target_acquire", asagiri_target_acquire(instance, &target));
    expect_unsupported("target_release", asagiri_target_release(instance, &target));

    expect_result("destroy(instance)", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
}

} // namespace

int main() {
    test_create_invalid_arguments();
    test_create_rejects_null_log();
    test_create_rejects_wrong_version();
    test_create_rejects_bad_headers_and_flags();
    test_create_rejects_each_null_callback();
    test_create_rejects_zero_handles();
    test_create_valid_and_destroy();
    test_unsupported_calls();
    return failures == 0 ? 0 : 1;
}
