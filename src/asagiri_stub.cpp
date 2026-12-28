// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "asagiri/asagiri.h"

#include "range_table.h"
#include "vulkan_loader.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <mutex>
#include <new>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

struct TargetSnapshot {
    std::string name;
    uint32_t entry_layout = 0;
    uint32_t exit_layout = 0;
};

struct CommandListSnapshot {
    std::vector<uint8_t> bytes;
};

struct Snapshot {
    uint64_t sync_token = 0;
    uint64_t frame_number = 0;
    uint32_t is_frame_last = 0;
    asagiri_vulkan_handle completion_fence = 0;
    std::vector<CommandListSnapshot> command_lists;
    std::vector<asagiri_vulkan_handle> wait_semaphores;
    std::vector<asagiri_vulkan_handle> signal_semaphores;
    std::vector<TargetSnapshot> targets;
    std::vector<asagiri_vulkan_handle> command_buffers;
};

struct StoredObjectEvent {
    asagiri_object_event event{};
    bool removed = false;
};

struct asagiri {
    asagiri_callbacks callbacks{};
    void* user_data = nullptr;
    VkDevice device = VK_NULL_HANDLE;
    VulkanLoader loader;
    VkCommandPool command_pool = VK_NULL_HANDLE;
    uint32_t host_memory_type_index = 0;
    bool host_memory_coherent = false;
    std::mutex retire_mutex;
    std::vector<VkCommandBuffer> retire_queue;

    std::mutex object_event_mutex;
    std::vector<StoredObjectEvent> object_events;

    std::mutex range_mutex;
    RangeTable range_table;

    std::mutex submit_mutex;
    std::condition_variable submit_cv;
    std::deque<Snapshot> submit_queue;
    uint64_t in_flight = 0;
    std::atomic<bool> stop{false};

    std::mutex record_mutex;
    std::condition_variable record_cv;
    std::deque<Snapshot> record_queue;

    std::thread asagiri_thread;
    std::thread completion_thread;
};

namespace {

constexpr size_t kSnapshotQueueBound = 16;

constexpr size_t kTextureDescSize = sizeof(asagiri_texture_desc);
constexpr size_t kPoolDescSize = sizeof(asagiri_pool_desc);
constexpr size_t kProgramDescSize = sizeof(asagiri_program_desc);
constexpr size_t kEventDescSize = sizeof(asagiri_event_desc);
constexpr size_t kSyncDescSize = sizeof(asagiri_sync_desc);
constexpr size_t kBindingLayoutHeaderSize = sizeof(asagiri_binding_layout);
constexpr size_t kBindingEntrySize = sizeof(asagiri_binding_entry);

constexpr const char* kObjectChangedCall = "asagiri_object_changed";
constexpr const char* kObjectRemovedCall = "asagiri_object_removed";
constexpr const char* kObjectEventNull = "object is NULL";
constexpr const char* kObjectEventHeader = "invalid object header";
constexpr const char* kObjectEventKind = "invalid object kind";
constexpr const char* kObjectEventOutOfMemory = "out of memory";
constexpr const char* kObjectDescNull = "object desc is NULL";
constexpr const char* kObjectDescHeader = "invalid object desc header";
constexpr const char* kObjectDescKind = "invalid object desc kind";
constexpr const char* kObjectDescDataNull = "object data is NULL";
constexpr const char* kObjectDescDataSize = "object data_size mismatch";
constexpr const char* kObjectDescPayloadHeader = "invalid object payload header";
constexpr const char* kBindingLayoutNull = "binding_layout is NULL";
constexpr const char* kBindingLayoutSmall = "binding_layout_size is too small";
constexpr const char* kBindingLayoutHeader = "invalid binding_layout header";
constexpr const char* kBindingLayoutOverflow = "binding_layout entry_count overflow";
constexpr const char* kBindingLayoutMismatch = "binding_layout_size mismatch";

constexpr const char* kRangeReadCall = "asagiri_range_need_read";
constexpr const char* kRangeWriteCall = "asagiri_range_need_write";
constexpr const char* kRangeNull = "range is NULL";
constexpr const char* kRangeHeader = "invalid range header";
constexpr const char* kRangeLengthZero = "range length is 0";
constexpr const char* kRangeOverflow = "range address + length overflow";
constexpr const char* kRangeOutOfMemory = "out of memory";
constexpr const char* kRangeHostNull = "memory_find returned NULL";
constexpr size_t kRangeLogSize = 192;
constexpr const char* kTargetAcquireUnsupported = "asagiri_target_acquire: unsupported";
constexpr const char* kTargetReleaseUnsupported = "asagiri_target_release: unsupported";
constexpr const char* kCreateInvalidArgument = "asagiri_create: invalid argument";
constexpr const char* kCreateOutOfMemory = "asagiri_create: out of memory";
constexpr const char* kCreateThreadFailed = "asagiri_create: thread start failed";
constexpr const char* kSubmissionInstanceNull = "asagiri_submission_submit: instance is NULL";
constexpr const char* kSubmissionNull = "asagiri_submission_submit: submission is NULL";
constexpr const char* kSubmissionHeader = "asagiri_submission_submit: invalid submission header";
constexpr const char* kSubmissionCommandListsNull = "asagiri_submission_submit: command_lists is NULL";
constexpr const char* kSubmissionCommandListHeader = "asagiri_submission_submit: invalid command list header";
constexpr const char* kSubmissionCommandListDataNull = "asagiri_submission_submit: command list data is NULL";
constexpr const char* kSubmissionWaitSemaphoresNull = "asagiri_submission_submit: wait_semaphores is NULL";
constexpr const char* kSubmissionSignalSemaphoresNull = "asagiri_submission_submit: signal_semaphores is NULL";
constexpr const char* kSubmissionTargetsNull = "asagiri_submission_submit: targets is NULL";
constexpr const char* kSubmissionTargetHeader = "asagiri_submission_submit: invalid target header";
constexpr const char* kSubmissionTargetNameNull = "asagiri_submission_submit: target name is NULL";
constexpr const char* kSubmissionCompletionFenceZero = "asagiri_submission_submit: completion_fence is 0";
constexpr const char* kSubmissionFrameLastInvalid = "asagiri_submission_submit: is_frame_last is greater than 1";
constexpr const char* kSubmissionOutOfMemory = "asagiri_submission_submit: out of memory";

bool header_ok(uint32_t size, uint32_t version, size_t expected_size) {
    return size == expected_size && version == ASAGIRI_INTERFACE_VERSION;
}

void log_refusal(const asagiri_callbacks* callbacks, void* user_data, bool callbacks_ok, const char* reason) {
    if (callbacks_ok && callbacks->log != nullptr) { callbacks->log(user_data, ASAGIRI_LOG_ERROR, reason); }
}

asagiri_result refuse(asagiri* instance, const char* reason, const char** out_reason) {
    if (out_reason != nullptr) { *out_reason = reason; }
    if (instance != nullptr && instance->callbacks.log != nullptr) {
        instance->callbacks.log(instance->user_data, ASAGIRI_LOG_ERROR, reason);
    }
    return ASAGIRI_RESULT_UNSUPPORTED;
}

asagiri_result reject_submission(asagiri* instance, const char* reason, const char** out_reason,
                                 asagiri_result result) {
    if (out_reason != nullptr) { *out_reason = reason; }
    if (instance != nullptr && instance->callbacks.log != nullptr) {
        instance->callbacks.log(instance->user_data, ASAGIRI_LOG_ERROR, reason);
    }
    return result;
}

const char* validate_object_event(const asagiri_object_event* object) {
    if (object == nullptr) { return kObjectEventNull; }
    if (!header_ok(object->size, object->version, sizeof(*object))) { return kObjectEventHeader; }
    switch (object->kind) {
    case ASAGIRI_OBJECT_TEXTURE:
    case ASAGIRI_OBJECT_POOL:
    case ASAGIRI_OBJECT_PROGRAM:
    case ASAGIRI_OBJECT_EVENT:
    case ASAGIRI_OBJECT_SYNC:
        return nullptr;
    }
    return kObjectEventKind;
}

const char* validate_object_desc(const asagiri_object_desc* desc) {
    if (desc == nullptr) { return kObjectDescNull; }
    if (!header_ok(desc->size, desc->version, sizeof(*desc))) { return kObjectDescHeader; }
    size_t expected_size = 0;
    switch (desc->kind) {
    case ASAGIRI_OBJECT_TEXTURE:
        expected_size = kTextureDescSize;
        break;
    case ASAGIRI_OBJECT_POOL:
        expected_size = kPoolDescSize;
        break;
    case ASAGIRI_OBJECT_PROGRAM:
        expected_size = kProgramDescSize;
        break;
    case ASAGIRI_OBJECT_EVENT:
        expected_size = kEventDescSize;
        break;
    case ASAGIRI_OBJECT_SYNC:
        expected_size = kSyncDescSize;
        break;
    default:
        return kObjectDescKind;
    }
    if (desc->data == nullptr) { return kObjectDescDataNull; }
    if (desc->data_size != expected_size) { return kObjectDescDataSize; }
    uint32_t inner_size = 0;
    uint32_t inner_version = 0;
    const uint8_t* bytes = static_cast<const uint8_t*>(desc->data);
    std::memcpy(&inner_size, bytes, sizeof(inner_size));
    std::memcpy(&inner_version, bytes + sizeof(inner_size), sizeof(inner_version));
    if (!header_ok(inner_size, inner_version, expected_size)) { return kObjectDescPayloadHeader; }
    return nullptr;
}

const char* validate_range(const asagiri_range* range) {
    if (range == nullptr) { return kRangeNull; }
    if (!header_ok(range->size, range->version, sizeof(*range))) { return kRangeHeader; }
    if (range->length == 0) { return kRangeLengthZero; }
    if (range->address > UINT64_MAX - range->length) { return kRangeOverflow; }
    return nullptr;
}

const char* validate_binding_layout(const void* layout, size_t layout_size) {
    if (layout == nullptr) { return kBindingLayoutNull; }
    if (layout_size < kBindingLayoutHeaderSize) { return kBindingLayoutSmall; }
    asagiri_binding_layout header{};
    std::memcpy(&header, layout, sizeof(header));
    if (!header_ok(header.size, header.version, kBindingLayoutHeaderSize) ||
        header.entry_size != kBindingEntrySize) {
        return kBindingLayoutHeader;
    }
    if (static_cast<size_t>(header.entry_count) > (SIZE_MAX - kBindingLayoutHeaderSize) / kBindingEntrySize) {
        return kBindingLayoutOverflow;
    }
    const size_t expected_size =
        kBindingLayoutHeaderSize + static_cast<size_t>(header.entry_count) * kBindingEntrySize;
    if (layout_size != expected_size) { return kBindingLayoutMismatch; }
    return nullptr;
}

asagiri_result reject_object_event(asagiri* instance, const char* call_name, const char* detail,
                                   asagiri_result result) {
    if (instance->callbacks.log != nullptr) {
        char message[128];
        std::snprintf(message, sizeof(message), "%s: %s", call_name, detail);
        instance->callbacks.log(instance->user_data, ASAGIRI_LOG_ERROR, message);
    }
    return result;
}

asagiri_result accept_object_event(asagiri* instance, const asagiri_object_event* object, bool removed,
                                   const char* call_name) {
    if (instance == nullptr) { return ASAGIRI_RESULT_INVALID_ARGUMENT; }
    if (object == nullptr) {
        return reject_object_event(instance, call_name, kObjectEventNull, ASAGIRI_RESULT_INVALID_ARGUMENT);
    }
    const asagiri_object_event copy = *object;
    const char* reason = validate_object_event(&copy);
    if (reason != nullptr) {
        return reject_object_event(instance, call_name, reason, ASAGIRI_RESULT_INVALID_ARGUMENT);
    }
    try {
        std::lock_guard<std::mutex> lock(instance->object_event_mutex);
        StoredObjectEvent stored;
        stored.event = copy;
        stored.removed = removed;
        instance->object_events.push_back(stored);
    } catch (const std::bad_alloc&) {
        return reject_object_event(instance, call_name, kObjectEventOutOfMemory, ASAGIRI_RESULT_OUT_OF_MEMORY);
    }
    if (instance->callbacks.log != nullptr) {
        char message[160];
        std::snprintf(message, sizeof(message), "%s: accepted kind %u address %llu generation %llu", call_name,
                      static_cast<unsigned>(copy.kind), static_cast<unsigned long long>(copy.address),
                      static_cast<unsigned long long>(copy.generation));
        instance->callbacks.log(instance->user_data, ASAGIRI_LOG_INFO, message);
    }
    return ASAGIRI_RESULT_OK;
}

asagiri_result validate_range_call(asagiri* instance, const asagiri_range* range, const char* call_name,
                                   asagiri_range* out) {
    if (instance == nullptr || out == nullptr) { return ASAGIRI_RESULT_INVALID_ARGUMENT; }
    if (range == nullptr) {
        return reject_object_event(instance, call_name, kRangeNull, ASAGIRI_RESULT_INVALID_ARGUMENT);
    }
    *out = *range;
    const char* reason = validate_range(out);
    if (reason != nullptr) {
        return reject_object_event(instance, call_name, reason, ASAGIRI_RESULT_INVALID_ARGUMENT);
    }
    return ASAGIRI_RESULT_OK;
}

template <typename Handle> Handle to_vulkan_handle(asagiri_vulkan_handle value) {
    return reinterpret_cast<Handle>(static_cast<uintptr_t>(value));
}

template <typename Handle> asagiri_vulkan_handle from_vulkan_handle(Handle value) {
    return static_cast<asagiri_vulkan_handle>(reinterpret_cast<uintptr_t>(value));
}

void log_range_warning(asagiri* instance, const char* call_name, const char* detail, uint64_t address,
                       uint64_t length) {
    if (instance->callbacks.log == nullptr) { return; }
    char message[kRangeLogSize];
    std::snprintf(message, sizeof(message), "%s: %s address %llu length %llu", call_name, detail,
                  static_cast<unsigned long long>(address), static_cast<unsigned long long>(length));
    instance->callbacks.log(instance->user_data, ASAGIRI_LOG_WARNING, message);
}

void log_vulkan_error(asagiri* instance, const char* prefix, VkResult result) {
    if (instance->callbacks.log == nullptr) { return; }
    char message[160];
    std::snprintf(message, sizeof(message), "%s (VkResult %d)", prefix, static_cast<int>(result));
    instance->callbacks.log(instance->user_data, ASAGIRI_LOG_ERROR, message);
}

const char* validate_submission(const asagiri_submission* submission) {
    if (submission == nullptr) { return kSubmissionNull; }
    if (!header_ok(submission->size, submission->version, sizeof(*submission))) { return kSubmissionHeader; }
    if (submission->command_list_count != 0 && submission->command_lists == nullptr) {
        return kSubmissionCommandListsNull;
    }
    for (uint32_t i = 0; i < submission->command_list_count; ++i) {
        const asagiri_command_list& list = submission->command_lists[i];
        if (!header_ok(list.size, list.version, sizeof(list))) { return kSubmissionCommandListHeader; }
        if (list.length != 0 && list.data == nullptr) { return kSubmissionCommandListDataNull; }
    }
    if (submission->wait_semaphore_count != 0 && submission->wait_semaphores == nullptr) {
        return kSubmissionWaitSemaphoresNull;
    }
    if (submission->signal_semaphore_count != 0 && submission->signal_semaphores == nullptr) {
        return kSubmissionSignalSemaphoresNull;
    }
    if (submission->target_count != 0 && submission->targets == nullptr) { return kSubmissionTargetsNull; }
    for (uint32_t i = 0; i < submission->target_count; ++i) {
        const asagiri_submission_target& target = submission->targets[i];
        if (!header_ok(target.size, target.version, sizeof(target))) { return kSubmissionTargetHeader; }
        if (target.name == nullptr) { return kSubmissionTargetNameNull; }
    }
    if (submission->completion_fence == 0) { return kSubmissionCompletionFenceZero; }
    if (submission->is_frame_last > 1) { return kSubmissionFrameLastInvalid; }
    return nullptr;
}

Snapshot copy_submission(const asagiri_submission& submission) {
    Snapshot snapshot;
    snapshot.sync_token = submission.sync_token;
    snapshot.frame_number = submission.frame_number;
    snapshot.is_frame_last = submission.is_frame_last;
    snapshot.completion_fence = submission.completion_fence;

    snapshot.command_lists.reserve(submission.command_list_count);
    for (uint32_t i = 0; i < submission.command_list_count; ++i) {
        const asagiri_command_list& source = submission.command_lists[i];
        CommandListSnapshot copy;
        if (source.length != 0) {
            const uint8_t* begin = static_cast<const uint8_t*>(source.data);
            copy.bytes.assign(begin, begin + source.length);
        }
        snapshot.command_lists.push_back(std::move(copy));
    }
    if (submission.wait_semaphore_count != 0) {
        snapshot.wait_semaphores.assign(submission.wait_semaphores,
                                        submission.wait_semaphores + submission.wait_semaphore_count);
    }
    if (submission.signal_semaphore_count != 0) {
        snapshot.signal_semaphores.assign(submission.signal_semaphores,
                                          submission.signal_semaphores + submission.signal_semaphore_count);
    }
    snapshot.targets.reserve(submission.target_count);
    for (uint32_t i = 0; i < submission.target_count; ++i) {
        const asagiri_submission_target& source = submission.targets[i];
        TargetSnapshot copy;
        copy.name = source.name;
        copy.entry_layout = source.entry_layout;
        copy.exit_layout = source.exit_layout;
        snapshot.targets.push_back(std::move(copy));
    }
    return snapshot;
}

void record_snapshot(asagiri* instance, Snapshot& snapshot) {
    const uint32_t count = static_cast<uint32_t>(snapshot.command_lists.size());
    if (count == 0) { return; }
    std::vector<VkCommandBuffer> buffers(count, VK_NULL_HANDLE);
    VkCommandBufferAllocateInfo allocate_info{};
    allocate_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocate_info.commandPool = instance->command_pool;
    allocate_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocate_info.commandBufferCount = count;
    const VkResult allocate_result =
        instance->loader.allocateCommandBuffers(instance->device, &allocate_info, buffers.data());
    if (allocate_result != VK_SUCCESS) {
        log_vulkan_error(instance, "asagiri thread: vkAllocateCommandBuffers failed", allocate_result);
        return;
    }
    for (VkCommandBuffer buffer : buffers) {
        VkCommandBufferBeginInfo begin_info{};
        begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VkResult result = instance->loader.beginCommandBuffer(buffer, &begin_info);
        if (result != VK_SUCCESS) {
            log_vulkan_error(instance, "asagiri thread: vkBeginCommandBuffer failed", result);
            continue;
        }
        result = instance->loader.endCommandBuffer(buffer);
        if (result != VK_SUCCESS) {
            log_vulkan_error(instance, "asagiri thread: vkEndCommandBuffer failed", result);
            continue;
        }
        snapshot.command_buffers.push_back(from_vulkan_handle(buffer));
    }
}

void free_retired_command_buffers(asagiri* instance) {
    std::vector<VkCommandBuffer> retired;
    {
        std::lock_guard<std::mutex> lock(instance->retire_mutex);
        retired.swap(instance->retire_queue);
    }
    if (retired.empty()) { return; }
    instance->loader.freeCommandBuffers(instance->device, instance->command_pool,
                                        static_cast<uint32_t>(retired.size()), retired.data());
}

void asagiri_thread_main(asagiri* instance) {
    for (;;) {
        Snapshot snapshot;
        {
            std::unique_lock<std::mutex> lock(instance->submit_mutex);
            instance->submit_cv.wait(lock, [instance] {
                return instance->stop.load(std::memory_order_acquire) || !instance->submit_queue.empty();
            });
            if (instance->submit_queue.empty()) { return; }
            snapshot = std::move(instance->submit_queue.front());
            instance->submit_queue.pop_front();
        }
        instance->submit_cv.notify_all();
        free_retired_command_buffers(instance);
        record_snapshot(instance, snapshot);
        const asagiri_vulkan_handle* handles =
            snapshot.command_buffers.empty() ? nullptr : snapshot.command_buffers.data();
        instance->callbacks.command_buffers_ready(instance->user_data, snapshot.sync_token, handles,
                                                  static_cast<uint32_t>(snapshot.command_buffers.size()));
        {
            std::lock_guard<std::mutex> lock(instance->record_mutex);
            instance->record_queue.push_back(std::move(snapshot));
        }
        instance->record_cv.notify_one();
    }
}

void completion_thread_main(asagiri* instance) {
    for (;;) {
        Snapshot snapshot;
        {
            std::unique_lock<std::mutex> lock(instance->record_mutex);
            instance->record_cv.wait(lock, [instance] {
                return instance->stop.load(std::memory_order_acquire) || !instance->record_queue.empty();
            });
            if (instance->record_queue.empty()) { return; }
            snapshot = std::move(instance->record_queue.front());
            instance->record_queue.pop_front();
        }
        const VkFence fence = to_vulkan_handle<VkFence>(snapshot.completion_fence);
        const VkResult wait_result = instance->loader.waitForFences(instance->device, 1, &fence, VK_TRUE, UINT64_MAX);
        if (wait_result != VK_SUCCESS) {
            log_vulkan_error(instance, "completion thread: vkWaitForFences failed", wait_result);
        }
        instance->callbacks.submission_done(instance->user_data, snapshot.sync_token);
        if (snapshot.is_frame_last == 1) { instance->callbacks.frame_done(instance->user_data, snapshot.frame_number); }
        if (!snapshot.command_buffers.empty()) {
            std::lock_guard<std::mutex> lock(instance->retire_mutex);
            for (asagiri_vulkan_handle handle : snapshot.command_buffers) {
                instance->retire_queue.push_back(to_vulkan_handle<VkCommandBuffer>(handle));
            }
        }
        {
            std::lock_guard<std::mutex> lock(instance->submit_mutex);
            --instance->in_flight;
        }
        instance->submit_cv.notify_all();
    }
}

} // namespace

// Internal validation entry points used by the host tests until submission_submit decodes objects.
extern "C" const char* asagiri_validate_object_event(const asagiri_object_event* object) {
    return validate_object_event(object);
}

extern "C" const char* asagiri_validate_object_desc(const asagiri_object_desc* desc) {
    return validate_object_desc(desc);
}

extern "C" const char* asagiri_validate_binding_layout(const void* layout, size_t layout_size) {
    return validate_binding_layout(layout, layout_size);
}

extern "C" const char* asagiri_validate_range(const asagiri_range* range) { return validate_range(range); }

// Internal range table entry points used by host tests until submission_submit marks GPU-written ranges.
extern "C" asagiri_result asagiri_test_range_mark_gpu_written(asagiri* instance, uint64_t address, uint64_t length,
                                                             uint64_t writer_sync_token,
                                                             asagiri_vulkan_handle writer_fence) {
    if (instance == nullptr) { return ASAGIRI_RESULT_INVALID_ARGUMENT; }
    if (length == 0 || address > UINT64_MAX - length) { return ASAGIRI_RESULT_INVALID_ARGUMENT; }
    try {
        std::lock_guard<std::mutex> lock(instance->range_mutex);
        instance->range_table.mark_gpu_written(address, length, writer_sync_token, writer_fence);
    } catch (const std::bad_alloc&) {
        return ASAGIRI_RESULT_OUT_OF_MEMORY;
    }
    return ASAGIRI_RESULT_OK;
}

extern "C" size_t asagiri_test_range_count(asagiri* instance) {
    if (instance == nullptr) { return 0; }
    std::lock_guard<std::mutex> lock(instance->range_mutex);
    return instance->range_table.entries().size();
}

extern "C" bool asagiri_test_range_get(asagiri* instance, size_t index, uint64_t* start, uint64_t* end,
                                       uint32_t* state, uint64_t* writer_sync_token,
                                       asagiri_vulkan_handle* writer_fence) {
    if (instance == nullptr || start == nullptr || end == nullptr || state == nullptr ||
        writer_sync_token == nullptr || writer_fence == nullptr) {
        return false;
    }
    std::lock_guard<std::mutex> lock(instance->range_mutex);
    if (index >= instance->range_table.entries().size()) { return false; }
    const RangeEntry& entry = instance->range_table.entries()[index];
    *start = entry.start;
    *end = entry.end;
    *state = static_cast<uint32_t>(entry.state);
    *writer_sync_token = entry.writer_sync_token;
    *writer_fence = entry.writer_fence;
    return true;
}

extern "C" asagiri_result asagiri_create(const asagiri_create_info* info, asagiri** out_instance) {
    if (info == nullptr || out_instance == nullptr) { return ASAGIRI_RESULT_INVALID_ARGUMENT; }
    if (!header_ok(info->size, info->version, sizeof(*info))) { return ASAGIRI_RESULT_INVALID_ARGUMENT; }
    const bool settings_ok = header_ok(info->settings.size, info->settings.version, sizeof(info->settings));
    const bool callbacks_ok = header_ok(info->callbacks.size, info->callbacks.version, sizeof(info->callbacks));
    if (!settings_ok || (info->settings.flags & ~ASAGIRI_SETTING_DEBUG_FENCE_CHECKS) != 0) {
        log_refusal(&info->callbacks, info->user_data, callbacks_ok, kCreateInvalidArgument);
        return ASAGIRI_RESULT_INVALID_ARGUMENT;
    }
    if (!callbacks_ok || info->callbacks.memory_find == nullptr || info->callbacks.object_find == nullptr ||
        info->callbacks.shader_get == nullptr || info->callbacks.submission_done == nullptr ||
        info->callbacks.frame_done == nullptr || info->callbacks.effect_point == nullptr ||
        info->callbacks.log == nullptr || info->callbacks.command_buffers_ready == nullptr ||
        info->callbacks.submit_readback == nullptr || info->callbacks.range_gpu_written == nullptr) {
        log_refusal(&info->callbacks, info->user_data, callbacks_ok, kCreateInvalidArgument);
        return ASAGIRI_RESULT_INVALID_ARGUMENT;
    }
    if (info->host_memory_coherent > 1u) {
        log_refusal(&info->callbacks, info->user_data, true, kCreateInvalidArgument);
        return ASAGIRI_RESULT_INVALID_ARGUMENT;
    }
    if (info->device == 0 || info->queue == 0) {
        log_refusal(&info->callbacks, info->user_data, true, kCreateInvalidArgument);
        return ASAGIRI_RESULT_INVALID_ARGUMENT;
    }

    asagiri* instance = new (std::nothrow) asagiri();
    if (instance == nullptr) {
        log_refusal(&info->callbacks, info->user_data, true, kCreateOutOfMemory);
        return ASAGIRI_RESULT_OUT_OF_MEMORY;
    }
    instance->callbacks = info->callbacks;
    instance->user_data = info->user_data;
    instance->device = to_vulkan_handle<VkDevice>(info->device);
    instance->host_memory_type_index = info->host_memory_type_index;
    instance->host_memory_coherent = info->host_memory_coherent != 0;

    std::string error;
    if (!instance->loader.loadLibrary(error) || !instance->loader.loadDevice(instance->device, error)) {
        const std::string message = "asagiri_create: Vulkan loader failed: " + error;
        log_refusal(&instance->callbacks, instance->user_data, true, message.c_str());
        delete instance;
        return ASAGIRI_RESULT_UNSUPPORTED;
    }

    VkCommandPoolCreateInfo pool_info{};
    pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool_info.queueFamilyIndex = info->queue_family_index;
    const VkResult pool_result =
        instance->loader.createCommandPool(instance->device, &pool_info, nullptr, &instance->command_pool);
    if (pool_result != VK_SUCCESS) {
        char message[160];
        std::snprintf(message, sizeof(message), "asagiri_create: vkCreateCommandPool failed (VkResult %d)",
                      static_cast<int>(pool_result));
        log_refusal(&instance->callbacks, instance->user_data, true, message);
        delete instance;
        return ASAGIRI_RESULT_UNSUPPORTED;
    }

    try {
        instance->asagiri_thread = std::thread(asagiri_thread_main, instance);
        instance->completion_thread = std::thread(completion_thread_main, instance);
    } catch (const std::system_error&) {
        instance->stop.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lock(instance->submit_mutex);
            instance->submit_cv.notify_all();
        }
        {
            std::lock_guard<std::mutex> lock(instance->record_mutex);
            instance->record_cv.notify_all();
        }
        if (instance->asagiri_thread.joinable()) { instance->asagiri_thread.join(); }
        if (instance->completion_thread.joinable()) { instance->completion_thread.join(); }
        instance->loader.destroyCommandPool(instance->device, instance->command_pool, nullptr);
        log_refusal(&instance->callbacks, instance->user_data, true, kCreateThreadFailed);
        delete instance;
        return ASAGIRI_RESULT_OUT_OF_MEMORY;
    }

    *out_instance = instance;
    return ASAGIRI_RESULT_OK;
}

extern "C" asagiri_result asagiri_destroy(asagiri* instance) {
    if (instance == nullptr) { return ASAGIRI_RESULT_INVALID_ARGUMENT; }
    {
        std::unique_lock<std::mutex> lock(instance->submit_mutex);
        instance->submit_cv.wait(lock, [instance] { return instance->in_flight == 0; });
        instance->stop.store(true, std::memory_order_release);
        instance->submit_cv.notify_all();
    }
    {
        std::lock_guard<std::mutex> lock(instance->record_mutex);
        instance->record_cv.notify_all();
    }
    if (instance->asagiri_thread.joinable()) { instance->asagiri_thread.join(); }
    if (instance->completion_thread.joinable()) { instance->completion_thread.join(); }
    if (instance->command_pool != VK_NULL_HANDLE) {
        instance->loader.destroyCommandPool(instance->device, instance->command_pool, nullptr);
        instance->command_pool = VK_NULL_HANDLE;
    }
    delete instance;
    return ASAGIRI_RESULT_OK;
}

extern "C" asagiri_result asagiri_submission_submit(asagiri* instance, const asagiri_submission* submission,
                                                    const char** out_reason) {
    if (instance == nullptr) {
        return reject_submission(nullptr, kSubmissionInstanceNull, out_reason, ASAGIRI_RESULT_INVALID_ARGUMENT);
    }
    const char* reason = validate_submission(submission);
    if (reason != nullptr) { return reject_submission(instance, reason, out_reason, ASAGIRI_RESULT_INVALID_ARGUMENT); }
    Snapshot snapshot;
    try {
        snapshot = copy_submission(*submission);
        std::unique_lock<std::mutex> lock(instance->submit_mutex);
        instance->submit_cv.wait(lock, [instance] { return instance->submit_queue.size() < kSnapshotQueueBound; });
        instance->submit_queue.push_back(std::move(snapshot));
        ++instance->in_flight;
    } catch (const std::bad_alloc&) {
        return reject_submission(instance, kSubmissionOutOfMemory, out_reason, ASAGIRI_RESULT_OUT_OF_MEMORY);
    }
    instance->submit_cv.notify_all();
    return ASAGIRI_RESULT_OK;
}

extern "C" asagiri_result asagiri_object_changed(asagiri* instance, const asagiri_object_event* object) {
    return accept_object_event(instance, object, false, kObjectChangedCall);
}

extern "C" asagiri_result asagiri_object_removed(asagiri* instance, const asagiri_object_event* object) {
    return accept_object_event(instance, object, true, kObjectRemovedCall);
}

extern "C" asagiri_result asagiri_range_need_read(asagiri* instance, const asagiri_range* range) {
    asagiri_range copy{};
    const asagiri_result check = validate_range_call(instance, range, kRangeReadCall, &copy);
    if (check != ASAGIRI_RESULT_OK) { return check; }
    std::vector<RangeEntry> written;
    std::vector<asagiri_vulkan_handle> fences;
    try {
        {
            std::lock_guard<std::mutex> lock(instance->range_mutex);
            instance->range_table.query_gpu_written(copy.address, copy.length, written);
        }
        for (const RangeEntry& entry : written) {
            if (entry.writer_fence == 0) { continue; }
            bool seen = false;
            for (asagiri_vulkan_handle fence : fences) {
                if (fence == entry.writer_fence) {
                    seen = true;
                    break;
                }
            }
            if (!seen) { fences.push_back(entry.writer_fence); }
        }
    } catch (const std::bad_alloc&) {
        return reject_object_event(instance, kRangeReadCall, kRangeOutOfMemory, ASAGIRI_RESULT_OUT_OF_MEMORY);
    }
    for (asagiri_vulkan_handle fence_handle : fences) {
        const VkFence fence = to_vulkan_handle<VkFence>(fence_handle);
        const VkResult wait_result = instance->loader.waitForFences(instance->device, 1, &fence, VK_TRUE, UINT64_MAX);
        if (wait_result != VK_SUCCESS) {
            log_vulkan_error(instance, "asagiri_range_need_read: vkWaitForFences failed", wait_result);
            return ASAGIRI_RESULT_UNSUPPORTED;
        }
    }
    std::vector<RangeEntry> read_back;
    try {
        read_back.reserve(written.size());
        for (const RangeEntry& entry : written) {
            const uint64_t length = entry.end - entry.start;
            void* host = instance->callbacks.memory_find(instance->user_data, entry.start, length);
            if (host == nullptr) {
                log_range_warning(instance, kRangeReadCall, kRangeHostNull, entry.start, length);
                continue;
            }
            // The device-to-host copy into host is added by the Vulkan readback task.
            (void)host;
            read_back.push_back(entry);
        }
        if (!read_back.empty()) {
            std::lock_guard<std::mutex> lock(instance->range_mutex);
            for (const RangeEntry& entry : read_back) {
                instance->range_table.mark_read_back(entry.start, entry.end - entry.start, entry.writer_sync_token);
            }
        }
    } catch (const std::bad_alloc&) {
        return reject_object_event(instance, kRangeReadCall, kRangeOutOfMemory, ASAGIRI_RESULT_OUT_OF_MEMORY);
    }
    return ASAGIRI_RESULT_OK;
}

extern "C" asagiri_result asagiri_range_need_write(asagiri* instance, const asagiri_range* range) {
    asagiri_range copy{};
    const asagiri_result check = validate_range_call(instance, range, kRangeWriteCall, &copy);
    if (check != ASAGIRI_RESULT_OK) { return check; }
    const bool clear_all = copy.address == ASAGIRI_RANGE_ALL_ADDRESS && copy.length == ASAGIRI_RANGE_ALL_LENGTH;
    try {
        std::lock_guard<std::mutex> lock(instance->range_mutex);
        if (clear_all) {
            instance->range_table.clear();
        } else {
            instance->range_table.invalidate(copy.address, copy.length);
        }
    } catch (const std::bad_alloc&) {
        return reject_object_event(instance, kRangeWriteCall, kRangeOutOfMemory, ASAGIRI_RESULT_OUT_OF_MEMORY);
    }
    return ASAGIRI_RESULT_OK;
}

extern "C" asagiri_result asagiri_target_acquire(asagiri* instance, asagiri_target* target) {
    (void)target;
    return refuse(instance, kTargetAcquireUnsupported, nullptr);
}

extern "C" asagiri_result asagiri_target_release(asagiri* instance, const asagiri_target* target) {
    (void)target;
    return refuse(instance, kTargetReleaseUnsupported, nullptr);
}
