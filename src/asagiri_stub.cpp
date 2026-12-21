// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "asagiri/asagiri.h"

#include <cstdlib>

struct asagiri {
    asagiri_callbacks callbacks;
    void* user_data;
};

namespace {

constexpr const char* kSubmissionUnsupported = "asagiri_submission_submit: unsupported";
constexpr const char* kObjectChangedUnsupported = "asagiri_object_changed: unsupported";
constexpr const char* kObjectRemovedUnsupported = "asagiri_object_removed: unsupported";
constexpr const char* kRangeReadUnsupported = "asagiri_range_need_read: unsupported";
constexpr const char* kRangeWriteUnsupported = "asagiri_range_need_write: unsupported";
constexpr const char* kTargetAcquireUnsupported = "asagiri_target_acquire: unsupported";
constexpr const char* kTargetReleaseUnsupported = "asagiri_target_release: unsupported";
constexpr const char* kCreateInvalidArgument = "asagiri_create: invalid argument";
constexpr const char* kCreateOutOfMemory = "asagiri_create: out of memory";

bool header_ok(uint32_t size, uint32_t version, size_t expected_size) {
    return size == expected_size && version == ASAGIRI_INTERFACE_VERSION;
}

void log_refusal(const asagiri_callbacks* callbacks, void* user_data, bool callbacks_ok, const char* reason) {
    if (callbacks_ok && callbacks->log != nullptr) {
        callbacks->log(user_data, ASAGIRI_LOG_ERROR, reason);
    }
}

asagiri_result refuse(asagiri* instance, const char* reason, const char** out_reason) {
    if (out_reason != nullptr) {
        *out_reason = reason;
    }
    if (instance != nullptr && instance->callbacks.log != nullptr) {
        instance->callbacks.log(instance->user_data, ASAGIRI_LOG_ERROR, reason);
    }
    return ASAGIRI_RESULT_UNSUPPORTED;
}

} // namespace

extern "C" asagiri_result asagiri_create(const asagiri_create_info* info, asagiri** out_instance) {
    if (info == nullptr || out_instance == nullptr) {
        return ASAGIRI_RESULT_INVALID_ARGUMENT;
    }
    if (!header_ok(info->size, info->version, sizeof(*info))) {
        return ASAGIRI_RESULT_INVALID_ARGUMENT;
    }
    const bool settings_ok = header_ok(info->settings.size, info->settings.version, sizeof(info->settings));
    const bool callbacks_ok = header_ok(info->callbacks.size, info->callbacks.version, sizeof(info->callbacks));
    if (!settings_ok || (info->settings.flags & ~ASAGIRI_SETTING_DEBUG_FENCE_CHECKS) != 0) {
        log_refusal(&info->callbacks, info->user_data, callbacks_ok, kCreateInvalidArgument);
        return ASAGIRI_RESULT_INVALID_ARGUMENT;
    }
    if (!callbacks_ok || info->callbacks.memory_find == nullptr || info->callbacks.object_find == nullptr ||
        info->callbacks.shader_get == nullptr || info->callbacks.submission_done == nullptr ||
        info->callbacks.frame_done == nullptr || info->callbacks.effect_point == nullptr ||
        info->callbacks.log == nullptr || info->callbacks.command_buffers_ready == nullptr) {
        log_refusal(&info->callbacks, info->user_data, callbacks_ok, kCreateInvalidArgument);
        return ASAGIRI_RESULT_INVALID_ARGUMENT;
    }
    if (info->device == 0 || info->queue == 0) {
        log_refusal(&info->callbacks, info->user_data, true, kCreateInvalidArgument);
        return ASAGIRI_RESULT_INVALID_ARGUMENT;
    }
    asagiri* instance = static_cast<asagiri*>(std::malloc(sizeof(asagiri)));
    if (instance == nullptr) {
        log_refusal(&info->callbacks, info->user_data, true, kCreateOutOfMemory);
        return ASAGIRI_RESULT_OUT_OF_MEMORY;
    }
    instance->callbacks = info->callbacks;
    instance->user_data = info->user_data;
    *out_instance = instance;
    return ASAGIRI_RESULT_OK;
}

extern "C" asagiri_result asagiri_destroy(asagiri* instance) {
    if (instance == nullptr) {
        return ASAGIRI_RESULT_INVALID_ARGUMENT;
    }
    std::free(instance);
    return ASAGIRI_RESULT_OK;
}

extern "C" asagiri_result asagiri_submission_submit(asagiri* instance, const asagiri_submission* submission,
                                                    const char** out_reason) {
    (void)submission;
    return refuse(instance, kSubmissionUnsupported, out_reason);
}

extern "C" asagiri_result asagiri_object_changed(asagiri* instance, const asagiri_object_event* object) {
    (void)object;
    return refuse(instance, kObjectChangedUnsupported, nullptr);
}

extern "C" asagiri_result asagiri_object_removed(asagiri* instance, const asagiri_object_event* object) {
    (void)object;
    return refuse(instance, kObjectRemovedUnsupported, nullptr);
}

extern "C" asagiri_result asagiri_range_need_read(asagiri* instance, const asagiri_range* range) {
    (void)range;
    return refuse(instance, kRangeReadUnsupported, nullptr);
}

extern "C" asagiri_result asagiri_range_need_write(asagiri* instance, const asagiri_range* range) {
    (void)range;
    return refuse(instance, kRangeWriteUnsupported, nullptr);
}

extern "C" asagiri_result asagiri_target_acquire(asagiri* instance, asagiri_target* target) {
    (void)target;
    return refuse(instance, kTargetAcquireUnsupported, nullptr);
}

extern "C" asagiri_result asagiri_target_release(asagiri* instance, const asagiri_target* target) {
    (void)target;
    return refuse(instance, kTargetReleaseUnsupported, nullptr);
}
