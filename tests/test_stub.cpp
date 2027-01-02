// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "asagiri/asagiri.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>

extern "C" const char* asagiri_validate_object_event(const asagiri_object_event* object);

namespace {

constexpr const char* kInvalidArgumentMessage = "asagiri_create: invalid argument";
constexpr const char* kMaxAnisotropyMessage = "asagiri_create: max_anisotropy is out of range";
constexpr const char* kRenderScaleMessage = "asagiri_create: render_scale is out of range";

struct LogState {
    int count = 0;
    asagiri_log_level last_level = ASAGIRI_LOG_INFO;
    const char* last_message = nullptr;
};

void* dummy_memory_find(void*, uint64_t, uint64_t) { return nullptr; }

void* dummy_memory_find_run(void*, uint64_t, uint64_t, uint64_t* out_length) {
    if (out_length != nullptr) { *out_length = 0; }
    return nullptr;
}

bool dummy_object_find(void*, uint64_t, uint64_t, asagiri_object_desc*) { return false; }

asagiri_result dummy_shader_get(void*, uint64_t, uint64_t, uint32_t, asagiri_shader*) {
    return ASAGIRI_RESULT_UNSUPPORTED;
}

void dummy_submission_done(void*, uint64_t) {}

void dummy_frame_done(void*, uint64_t) {}

void dummy_effect_point(void*, const char*, asagiri_vulkan_handle, const asagiri_target*, uint32_t) {}

void dummy_log(void* user_data, asagiri_log_level level, const char* message) {
    LogState* state = static_cast<LogState*>(user_data);
    if (state != nullptr) {
        state->count++;
        state->last_level = level;
        state->last_message = message;
    }
}

void dummy_command_buffers_ready(void*, uint64_t, const asagiri_vulkan_handle*, uint32_t) {}

asagiri_result dummy_submit_readback(void*, asagiri_vulkan_handle, asagiri_vulkan_handle) {
    return ASAGIRI_RESULT_OK;
}

void dummy_range_gpu_written(void*, uint64_t, uint64_t) {}

asagiri_create_info make_valid_info(LogState* state) {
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
    info.callbacks.object_find = dummy_object_find;
    info.callbacks.shader_get = dummy_shader_get;
    info.callbacks.submission_done = dummy_submission_done;
    info.callbacks.frame_done = dummy_frame_done;
    info.callbacks.effect_point = dummy_effect_point;
    info.callbacks.log = dummy_log;
    info.callbacks.command_buffers_ready = dummy_command_buffers_ready;
    info.callbacks.submit_readback = dummy_submit_readback;
    info.callbacks.range_gpu_written = dummy_range_gpu_written;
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
    info.version = ASAGIRI_INTERFACE_VERSION + 1u;
    asagiri* out = nullptr;
    expect_result("create(version + 1)", asagiri_create(&info, &out), ASAGIRI_RESULT_INVALID_ARGUMENT);
    expect_true("create(version + 1) leaves out NULL", out == nullptr);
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
    info.settings.version = ASAGIRI_INTERFACE_VERSION + 1u;
    expect_create_rejected("create(settings version mismatch)", info);

    info = make_valid_info(&state);
    info.settings.flags = 2u;
    expect_create_rejected("create(unknown settings flag)", info);

    info = make_valid_info(&state);
    info.callbacks.size = static_cast<uint32_t>(sizeof(info.callbacks) - 1);
    expect_create_rejected("create(callbacks size mismatch)", info);

    info = make_valid_info(&state);
    info.callbacks.version = ASAGIRI_INTERFACE_VERSION + 1u;
    expect_create_rejected("create(callbacks version mismatch)", info);
}

void test_create_rejects_each_null_callback() {
    LogState state;
    asagiri_create_info info = make_valid_info(&state);

    info.callbacks.memory_find = nullptr;
    expect_create_rejected("create(memory_find NULL)", info);

    info = make_valid_info(&state);
    info.callbacks.memory_find_run = nullptr;
    expect_create_rejected("create(memory_find_run NULL)", info);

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

    info = make_valid_info(&state);
    info.callbacks.submit_readback = nullptr;
    expect_create_rejected("create(submit_readback NULL)", info);

    info = make_valid_info(&state);
    info.callbacks.range_gpu_written = nullptr;
    expect_create_rejected("create(range_gpu_written NULL)", info);
}

void test_create_rejects_bad_host_memory_coherent() {
    LogState state;
    asagiri_create_info info = make_valid_info(&state);
    info.host_memory_coherent = 2u;
    expect_create_rejected("create(host_memory_coherent 2)", info);

    info = make_valid_info(&state);
    info.host_memory_coherent = UINT32_MAX;
    expect_create_rejected("create(host_memory_coherent UINT32_MAX)", info);

    info.host_memory_coherent = 1;
    info.host_memory_type_index = 32;
    expect_create_rejected("create(host_memory_type_index 32)", info);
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

void test_create_max_anisotropy() {
    LogState state;
    asagiri_create_info info = make_valid_info(&state);
    info.max_anisotropy = 17u;
    info.device = 0;
    expect_create_rejected("create(max_anisotropy 17)", info);
    expect_true("max_anisotropy refusal names the field",
                state.last_message != nullptr && std::strcmp(state.last_message, kMaxAnisotropyMessage) == 0);

    const uint32_t accepted[] = {0u, 1u, 16u};
    for (uint32_t value : accepted) {
        LogState accepted_state;
        asagiri_create_info accepted_info = make_valid_info(&accepted_state);
        accepted_info.max_anisotropy = value;
        // device 0 reaches the handle check, so acceptance is visible before the Vulkan loader runs.
        accepted_info.device = 0;
        asagiri* out = nullptr;
        expect_result("create(accepted max_anisotropy)", asagiri_create(&accepted_info, &out),
                      ASAGIRI_RESULT_INVALID_ARGUMENT);
        expect_true("accepted max_anisotropy leaves out NULL", out == nullptr);
        expect_true("accepted max_anisotropy passes validation",
                    accepted_state.last_message != nullptr &&
                        std::strcmp(accepted_state.last_message, kInvalidArgumentMessage) == 0);
    }
}

void test_create_render_scale() {
    const float rejected[] = {4.1f, -1.0f, std::numeric_limits<float>::quiet_NaN(),
                              std::numeric_limits<float>::infinity()};
    for (float value : rejected) {
        LogState state;
        asagiri_create_info info = make_valid_info(&state);
        info.render_scale = value;
        info.device = 0;
        expect_create_rejected("create(rejected render_scale)", info);
        expect_true("render_scale refusal names the field",
                    state.last_message != nullptr && std::strcmp(state.last_message, kRenderScaleMessage) == 0);
    }

    const float accepted[] = {0.0f, 1.0f, 2.0f, 4.0f};
    for (float value : accepted) {
        LogState accepted_state;
        asagiri_create_info accepted_info = make_valid_info(&accepted_state);
        accepted_info.render_scale = value;
        // device 0 reaches the handle check, so acceptance is visible before the Vulkan loader runs.
        accepted_info.device = 0;
        asagiri* out = nullptr;
        expect_result("create(accepted render_scale)", asagiri_create(&accepted_info, &out),
                      ASAGIRI_RESULT_INVALID_ARGUMENT);
        expect_true("accepted render_scale leaves out NULL", out == nullptr);
        expect_true("accepted render_scale passes validation",
                    accepted_state.last_message != nullptr &&
                        std::strcmp(accepted_state.last_message, kInvalidArgumentMessage) == 0);
    }
}

void test_object_event_validation() {
    asagiri_object_event event{};
    event.size = sizeof(event);
    event.version = ASAGIRI_INTERFACE_VERSION;
    const asagiri_object_kind kinds[] = {ASAGIRI_OBJECT_TEXTURE, ASAGIRI_OBJECT_POOL, ASAGIRI_OBJECT_PROGRAM,
                                         ASAGIRI_OBJECT_EVENT, ASAGIRI_OBJECT_SYNC};
    for (asagiri_object_kind kind : kinds) {
        event.kind = kind;
        expect_true("valid object event header", asagiri_validate_object_event(&event) == nullptr);
    }
    expect_true("NULL object event", asagiri_validate_object_event(nullptr) != nullptr);
    event.kind = ASAGIRI_OBJECT_TEXTURE;
    event.size = static_cast<uint32_t>(sizeof(event) - 1);
    expect_true("object event size mismatch", asagiri_validate_object_event(&event) != nullptr);
    event.size = sizeof(event);
    event.version = ASAGIRI_INTERFACE_VERSION + 1u;
    expect_true("object event version mismatch", asagiri_validate_object_event(&event) != nullptr);
    event.version = ASAGIRI_INTERFACE_VERSION;
    event.kind = static_cast<asagiri_object_kind>(ASAGIRI_OBJECT_SYNC + 1);
    expect_true("object event kind mismatch", asagiri_validate_object_event(&event) != nullptr);
}

void test_object_events_reject_null_instance() {
    asagiri_object_event event{};
    event.size = sizeof(event);
    event.version = ASAGIRI_INTERFACE_VERSION;
    event.kind = ASAGIRI_OBJECT_TEXTURE;
    expect_result("object_changed(NULL instance)", asagiri_object_changed(nullptr, &event),
                  ASAGIRI_RESULT_INVALID_ARGUMENT);
    expect_result("object_changed(NULL instance, NULL object)", asagiri_object_changed(nullptr, nullptr),
                  ASAGIRI_RESULT_INVALID_ARGUMENT);
    expect_result("object_removed(NULL instance)", asagiri_object_removed(nullptr, &event),
                  ASAGIRI_RESULT_INVALID_ARGUMENT);
    expect_result("object_removed(NULL instance, NULL object)", asagiri_object_removed(nullptr, nullptr),
                  ASAGIRI_RESULT_INVALID_ARGUMENT);
}

void test_range_events_reject_null_instance() {
    asagiri_range range{};
    range.size = sizeof(range);
    range.version = ASAGIRI_INTERFACE_VERSION;
    range.address = 0x1000;
    range.length = 0x100;
    expect_result("range_need_read(NULL instance)", asagiri_range_need_read(nullptr, &range),
                  ASAGIRI_RESULT_INVALID_ARGUMENT);
    expect_result("range_need_read(NULL instance, NULL range)", asagiri_range_need_read(nullptr, nullptr),
                  ASAGIRI_RESULT_INVALID_ARGUMENT);
    expect_result("range_need_write(NULL instance)", asagiri_range_need_write(nullptr, &range),
                  ASAGIRI_RESULT_INVALID_ARGUMENT);
    expect_result("range_need_write(NULL instance, NULL range)", asagiri_range_need_write(nullptr, nullptr),
                  ASAGIRI_RESULT_INVALID_ARGUMENT);
}

void test_submission_submit_rejects_null_instance() {
    asagiri_submission submission{};
    submission.size = sizeof(submission);
    submission.version = ASAGIRI_INTERFACE_VERSION;
    const char* reason = nullptr;
    expect_result("submission_submit(NULL instance)", asagiri_submission_submit(nullptr, &submission, &reason),
                  ASAGIRI_RESULT_INVALID_ARGUMENT);
    expect_true("submission_submit(NULL instance) sets reason", reason != nullptr);

    reason = nullptr;
    expect_result("submission_submit(NULL instance, NULL submission)",
                  asagiri_submission_submit(nullptr, nullptr, &reason), ASAGIRI_RESULT_INVALID_ARGUMENT);
    expect_true("submission_submit(NULL instance, NULL submission) sets reason", reason != nullptr);
}

} // namespace

int main() {
    test_create_invalid_arguments();
    test_create_rejects_null_log();
    test_create_rejects_wrong_version();
    test_create_rejects_bad_headers_and_flags();
    test_create_rejects_each_null_callback();
    test_create_rejects_bad_host_memory_coherent();
    test_create_rejects_zero_handles();
    test_create_max_anisotropy();
    test_create_render_scale();
    test_object_event_validation();
    test_object_events_reject_null_instance();
    test_range_events_reject_null_instance();
    test_submission_submit_rejects_null_instance();
    return failures == 0 ? 0 : 1;
}
