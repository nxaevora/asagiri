// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "asagiri/asagiri.h"

#include "host_buffer.h"
#include "op_decode.h"
#include "range_table.h"
#include "target_image.h"
#include "vulkan_loader.h"

#include <algorithm>
#include <array>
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

struct TargetBindingSnapshot {
    std::string name;
    uint32_t width = 0;
    uint32_t height = 0;
    uint64_t texture_address = 0;
    uint32_t texture_generation = 0;
    uint32_t nvn_format = 0;
    bool depth_stencil = false;
    uint32_t levels = 0;
    uint32_t samples = 0;
    uint64_t object_address = 0;
    uint32_t object_generation = 0;
    bool resolved = false;
};

struct CommandListSnapshot {
    std::vector<uint8_t> bytes;
    std::vector<TargetBindingSnapshot> target_bindings;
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
    std::vector<HostBufferOverride> host_overrides;
};

struct TargetEntry {
    std::string name;
    asagiri_vulkan_handle image = 0;
    asagiri_vulkan_handle semaphore = 0;
    uint32_t layout = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    bool acquired = false;
    asagiri_vulkan_handle acquired_image = 0;
};

struct ImageCacheEntry {
    uint64_t texture_address = 0;
    uint32_t texture_generation = 0;
    uint64_t object_address = 0;
    uint32_t object_generation = 0;
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0;
    uint32_t height = 0;
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
};

struct RetiredImage {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    uint64_t retire_after_token = 0;
};

struct StoredObjectEvent {
    asagiri_object_event event{};
    bool removed = false;
};

constexpr size_t kSnapshotQueueBound = 16;

// Fixed-capacity snapshot queue. Push and pop do not allocate.
class SnapshotQueue {
public:
    bool empty() const { return count_ == 0; }
    bool full() const { return count_ == kSnapshotQueueBound; }
    void push(Snapshot&& snapshot) {
        slots_[(head_ + count_) % kSnapshotQueueBound] = std::move(snapshot);
        ++count_;
    }
    Snapshot pop() {
        Snapshot snapshot = std::move(slots_[head_]);
        head_ = (head_ + 1) % kSnapshotQueueBound;
        --count_;
        return snapshot;
    }

private:
    std::array<Snapshot, kSnapshotQueueBound> slots_{};
    size_t head_ = 0;
    size_t count_ = 0;
};

struct asagiri {
    asagiri_callbacks callbacks{};
    void* user_data = nullptr;
    VkDevice device = VK_NULL_HANDLE;
    VulkanLoader loader;
    VkCommandPool command_pool = VK_NULL_HANDLE;
    uint32_t queue_family_index = 0;
    uint32_t host_memory_type_index = 0;
    uint32_t device_memory_type_index = 0;
    bool host_memory_coherent = false;
    std::mutex retire_mutex;
    std::vector<VkCommandBuffer> retire_queue;

    std::mutex object_event_mutex;
    std::vector<StoredObjectEvent> object_events;

    std::mutex range_mutex;
    RangeTable range_table;

    std::mutex target_mutex;
    std::vector<TargetEntry> target_table;
    std::vector<ImageCacheEntry> image_cache;
    std::vector<RetiredImage> retired_images;
    std::atomic<uint64_t> newest_submitted_token{0};

    std::mutex completion_mutex;
    std::condition_variable completion_cv;
    std::vector<uint64_t> in_flight_tokens;
    std::vector<uint64_t> failed_tokens;
    std::vector<uint64_t> completed_tokens;

    std::mutex readback_mutex;
    VkCommandPool readback_pool = VK_NULL_HANDLE;
    VkCommandBuffer readback_cb = VK_NULL_HANDLE;
    VkFence readback_fence = VK_NULL_HANDLE;
    VkBuffer staging_buf = VK_NULL_HANDLE;
    VkDeviceMemory staging_mem = VK_NULL_HANDLE;
    void* staging_ptr = nullptr;
    VkDeviceSize staging_cap = 0;

    std::mutex submit_mutex;
    std::condition_variable submit_cv;
    SnapshotQueue submit_queue;
    uint64_t in_flight = 0;
    std::atomic<bool> stop{false};

    std::mutex record_mutex;
    std::condition_variable record_cv;
    std::deque<Snapshot> record_queue;

    std::thread asagiri_thread;
    std::thread completion_thread;
};

namespace {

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
constexpr const char* kRangeRunNull = "memory_find_run returned NULL";
constexpr const char* kRangeWaitFailed = "sync token wait failed";
constexpr const char* kCompletionRecordError = "completion thread: failed sync token record out of memory";
constexpr size_t kRangeLogSize = 192;
constexpr uint64_t kRangePageBytes = 4096;
constexpr VkDeviceSize kReadbackChunkBytes = 16u * 1024u * 1024u;
constexpr const char* kReadbackCreatePoolError = "asagiri_range_need_read: vkCreateCommandPool failed";
constexpr const char* kReadbackAllocateBuffersError = "asagiri_range_need_read: vkAllocateCommandBuffers failed";
constexpr const char* kReadbackCreateFenceError = "asagiri_range_need_read: vkCreateFence failed";
constexpr const char* kReadbackCreateBufferError = "asagiri_range_need_read: vkCreateBuffer failed";
constexpr const char* kReadbackAllocateMemoryError = "asagiri_range_need_read: vkAllocateMemory failed";
constexpr const char* kReadbackBindMemoryError = "asagiri_range_need_read: vkBindBufferMemory failed";
constexpr const char* kReadbackMapMemoryError = "asagiri_range_need_read: vkMapMemory failed";
constexpr const char* kReadbackResetPoolError = "asagiri_range_need_read: vkResetCommandPool failed";
constexpr const char* kReadbackBeginError = "asagiri_range_need_read: vkBeginCommandBuffer failed";
constexpr const char* kReadbackEndError = "asagiri_range_need_read: vkEndCommandBuffer failed";
constexpr const char* kReadbackResetFenceError = "asagiri_range_need_read: vkResetFences failed";
constexpr const char* kReadbackSubmitError = "asagiri_range_need_read: submit_readback failed";
constexpr const char* kReadbackWaitError = "asagiri_range_need_read: readback vkWaitForFences failed";
constexpr const char* kTargetAcquireCall = "asagiri_target_acquire";
constexpr const char* kTargetReleaseCall = "asagiri_target_release";
constexpr const char* kTargetRegisterCall = "asagiri_test_target_register";
constexpr const char* kTargetNull = "target is NULL";
constexpr const char* kTargetHeader = "invalid target header";
constexpr const char* kTargetNameNull = "target name is NULL";
constexpr const char* kTargetNameUnknown = "unknown target name";
constexpr const char* kTargetImageMissing = "target image is 0";
constexpr const char* kTargetAlreadyAcquired = "target is already acquired";
constexpr const char* kTargetNotAcquired = "target is not acquired";
constexpr const char* kTargetImageMismatch = "target image does not match";
constexpr const char* kTargetOutOfMemory = "out of memory";
constexpr const char* kDestroyTargetAcquired = "asagiri_destroy: target is still acquired";
constexpr const char* kTargetImageCreateFailed = "asagiri thread: target image creation failed";
constexpr const char* kSubmissionTargetFormatUnsupported =
    "asagiri_submission_submit: render target format unsupported";
constexpr VkAccessFlags kLayoutBarrierAccess = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
constexpr size_t kTargetLogSize = 256;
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
constexpr const char* kSubmissionHostBuffersNull = "asagiri_submission_submit: host_buffers is NULL";
constexpr const char* kSubmissionHostBufferDataNull = "asagiri_submission_submit: host buffer data is NULL";
constexpr const char* kSubmissionHostBufferSizeZero = "asagiri_submission_submit: host buffer size is 0";
constexpr const char* kSubmissionCompletionFenceZero = "asagiri_submission_submit: completion_fence is 0";
constexpr const char* kSubmissionFrameLastInvalid = "asagiri_submission_submit: is_frame_last is greater than 1";
constexpr const char* kSubmissionOutOfMemory = "asagiri_submission_submit: out of memory";
constexpr const char* kSubmissionDecodeUnsupported = "asagiri_submission_submit: unsupported command list op";
constexpr const char* kSubmissionDecodeInvalid = "asagiri_submission_submit: invalid command list bytes";
constexpr const char* kSubmissionDecodeOutOfMemory = "asagiri_submission_submit: command list decode out of memory";
constexpr const char* kRecordDecodeFailed = "asagiri thread: command list decode failed";
constexpr const char* kRecordOutOfMemory = "asagiri thread: out of memory";
constexpr const char* kSubmissionTargetTextureMissing = "asagiri_submission_submit: render target texture not found";
constexpr const char* kSubmissionTargetPoolMissing = "asagiri_submission_submit: render target pool not found";
constexpr const char* kSubmissionTargetDescInvalid = "asagiri_submission_submit: render target descriptor invalid";
constexpr const char* kSubmissionTargetPoolZero = "asagiri_submission_submit: render target pool gpu_address is 0";
constexpr const char* kSubmissionTargetOverflow = "asagiri_submission_submit: render target range overflow";
constexpr const char* kSubmissionTexturePoolMissing = "asagiri_submission_submit: texture pool not found";
constexpr const char* kSubmissionSamplerPoolMissing = "asagiri_submission_submit: sampler pool not found";
constexpr const char* kSubmissionPoolDescInvalid = "asagiri_submission_submit: pool descriptor invalid";
constexpr size_t kSubmissionLogSize = 256;
// NVN_BIND_STORAGE is 1 in NvnBindKind (nvn_params.h).
constexpr uint32_t kBindKindStorage = 1;

bool header_ok(uint32_t size, uint32_t version, size_t expected_size) {
    return size == expected_size && version == ASAGIRI_INTERFACE_VERSION;
}

void log_refusal(const asagiri_callbacks* callbacks, void* user_data, bool callbacks_ok, const char* reason) {
    if (callbacks_ok && callbacks->log != nullptr) { callbacks->log(user_data, ASAGIRI_LOG_ERROR, reason); }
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

struct ReadbackError {
    asagiri_result result = ASAGIRI_RESULT_OK;
    bool is_vulkan = true;
    const char* prefix = nullptr;
    int code = 0;
};

void set_readback_error(ReadbackError& error, asagiri_result result, bool is_vulkan, const char* prefix, int code) {
    error.result = result;
    error.is_vulkan = is_vulkan;
    error.prefix = prefix;
    error.code = code;
}

void log_readback_error(asagiri* instance, const ReadbackError& error) {
    if (error.result == ASAGIRI_RESULT_OK) { return; }
    if (error.is_vulkan) {
        log_vulkan_error(instance, error.prefix, static_cast<VkResult>(error.code));
        return;
    }
    if (instance->callbacks.log == nullptr) { return; }
    char message[160];
    std::snprintf(message, sizeof(message), "%s (asagiri_result %d)", error.prefix, error.code);
    instance->callbacks.log(instance->user_data, ASAGIRI_LOG_ERROR, message);
}

void destroy_staging_resources(asagiri* instance, VkBuffer buffer, VkDeviceMemory memory, void* mapped) {
    if (mapped != nullptr && memory != VK_NULL_HANDLE) {
        instance->loader.unmapMemory(instance->device, memory);
    }
    if (buffer != VK_NULL_HANDLE) { instance->loader.destroyBuffer(instance->device, buffer, nullptr); }
    if (memory != VK_NULL_HANDLE) { instance->loader.freeMemory(instance->device, memory, nullptr); }
}

ReadbackError ensure_readback_objects(asagiri* instance) {
    ReadbackError error;
    if (instance->readback_pool != VK_NULL_HANDLE) { return error; }
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandPoolCreateInfo pool_info{};
    pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool_info.queueFamilyIndex = instance->queue_family_index;
    VkResult result = instance->loader.createCommandPool(instance->device, &pool_info, nullptr, &pool);
    if (result != VK_SUCCESS) {
        set_readback_error(error, ASAGIRI_RESULT_UNSUPPORTED, true, kReadbackCreatePoolError, result);
        return error;
    }
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cb_info{};
    cb_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cb_info.commandPool = pool;
    cb_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cb_info.commandBufferCount = 1;
    result = instance->loader.allocateCommandBuffers(instance->device, &cb_info, &cb);
    if (result != VK_SUCCESS) {
        instance->loader.destroyCommandPool(instance->device, pool, nullptr);
        set_readback_error(error, ASAGIRI_RESULT_UNSUPPORTED, true, kReadbackAllocateBuffersError, result);
        return error;
    }
    VkFence fence = VK_NULL_HANDLE;
    VkFenceCreateInfo fence_info{};
    fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    result = instance->loader.createFence(instance->device, &fence_info, nullptr, &fence);
    if (result != VK_SUCCESS) {
        instance->loader.freeCommandBuffers(instance->device, pool, 1, &cb);
        instance->loader.destroyCommandPool(instance->device, pool, nullptr);
        set_readback_error(error, ASAGIRI_RESULT_UNSUPPORTED, true, kReadbackCreateFenceError, result);
        return error;
    }
    instance->readback_pool = pool;
    instance->readback_cb = cb;
    instance->readback_fence = fence;
    return error;
}

ReadbackError grow_staging_buffer(asagiri* instance, VkDeviceSize required) {
    ReadbackError error;
    if (instance->staging_cap >= required && instance->staging_ptr != nullptr) { return error; }
    VkBuffer buffer = VK_NULL_HANDLE;
    VkBufferCreateInfo buffer_info{};
    buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    buffer_info.size = required;
    buffer_info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkResult result = instance->loader.createBuffer(instance->device, &buffer_info, nullptr, &buffer);
    if (result != VK_SUCCESS) {
        set_readback_error(error, ASAGIRI_RESULT_OUT_OF_MEMORY, true, kReadbackCreateBufferError, result);
        return error;
    }
    VkMemoryRequirements requirements{};
    instance->loader.getBufferMemoryRequirements(instance->device, buffer, &requirements);
    VkMemoryAllocateInfo alloc_info{};
    alloc_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    alloc_info.allocationSize = requirements.size;
    alloc_info.memoryTypeIndex = instance->host_memory_type_index;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    result = instance->loader.allocateMemory(instance->device, &alloc_info, nullptr, &memory);
    if (result != VK_SUCCESS) {
        destroy_staging_resources(instance, buffer, VK_NULL_HANDLE, nullptr);
        set_readback_error(error, ASAGIRI_RESULT_OUT_OF_MEMORY, true, kReadbackAllocateMemoryError, result);
        return error;
    }
    result = instance->loader.bindBufferMemory(instance->device, buffer, memory, 0);
    if (result != VK_SUCCESS) {
        destroy_staging_resources(instance, buffer, memory, nullptr);
        set_readback_error(error, ASAGIRI_RESULT_OUT_OF_MEMORY, true, kReadbackBindMemoryError, result);
        return error;
    }
    void* mapped = nullptr;
    result = instance->loader.mapMemory(instance->device, memory, 0, VK_WHOLE_SIZE, 0, &mapped);
    if (result != VK_SUCCESS || mapped == nullptr) {
        const VkResult map_result = result != VK_SUCCESS ? result : VK_ERROR_MEMORY_MAP_FAILED;
        destroy_staging_resources(instance, buffer, memory, nullptr);
        set_readback_error(error, ASAGIRI_RESULT_OUT_OF_MEMORY, true, kReadbackMapMemoryError, map_result);
        return error;
    }
    destroy_staging_resources(instance, instance->staging_buf, instance->staging_mem, instance->staging_ptr);
    instance->staging_buf = buffer;
    instance->staging_mem = memory;
    instance->staging_ptr = mapped;
    instance->staging_cap = required;
    return error;
}

ReadbackError copy_entry_to_host(asagiri* instance, const RangeEntry& entry, void* host) {
    ReadbackError error;
    const VkDevice device = instance->device;
    const uint64_t total = entry.end - entry.start;
    std::lock_guard<std::mutex> lock(instance->readback_mutex);
    error = ensure_readback_objects(instance);
    if (error.result != ASAGIRI_RESULT_OK) { return error; }
    uint64_t offset = 0;
    while (offset < total) {
        const uint64_t remaining = total - offset;
        const VkDeviceSize chunk =
            remaining < kReadbackChunkBytes ? static_cast<VkDeviceSize>(remaining) : kReadbackChunkBytes;
        error = grow_staging_buffer(instance, chunk);
        if (error.result != ASAGIRI_RESULT_OK) { return error; }
        VkResult result = instance->loader.resetCommandPool(device, instance->readback_pool, 0);
        if (result != VK_SUCCESS) {
            set_readback_error(error, ASAGIRI_RESULT_UNSUPPORTED, true, kReadbackResetPoolError, result);
            return error;
        }
        VkCommandBufferBeginInfo begin_info{};
        begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        result = instance->loader.beginCommandBuffer(instance->readback_cb, &begin_info);
        if (result != VK_SUCCESS) {
            set_readback_error(error, ASAGIRI_RESULT_UNSUPPORTED, true, kReadbackBeginError, result);
            return error;
        }
        VkMemoryBarrier to_transfer{};
        to_transfer.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        to_transfer.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        to_transfer.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        instance->loader.cmdPipelineBarrier(instance->readback_cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                            VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &to_transfer, 0, nullptr, 0, nullptr);
        VkBufferCopy region{};
        region.srcOffset = entry.device_offset + offset;
        region.dstOffset = 0;
        region.size = chunk;
        instance->loader.cmdCopyBuffer(instance->readback_cb, to_vulkan_handle<VkBuffer>(entry.device_buffer),
                                       instance->staging_buf, 1, &region);
        VkMemoryBarrier to_host{};
        to_host.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        to_host.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        to_host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        instance->loader.cmdPipelineBarrier(instance->readback_cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                            VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &to_host, 0, nullptr, 0, nullptr);
        result = instance->loader.endCommandBuffer(instance->readback_cb);
        if (result != VK_SUCCESS) {
            set_readback_error(error, ASAGIRI_RESULT_UNSUPPORTED, true, kReadbackEndError, result);
            return error;
        }
        result = instance->loader.resetFences(device, 1, &instance->readback_fence);
        if (result != VK_SUCCESS) {
            set_readback_error(error, ASAGIRI_RESULT_UNSUPPORTED, true, kReadbackResetFenceError, result);
            return error;
        }
        const asagiri_result submit_result = instance->callbacks.submit_readback(
            instance->user_data, from_vulkan_handle(instance->readback_cb),
            from_vulkan_handle(instance->readback_fence));
        if (submit_result != ASAGIRI_RESULT_OK) {
            set_readback_error(error, ASAGIRI_RESULT_UNSUPPORTED, false, kReadbackSubmitError,
                               static_cast<int>(submit_result));
            return error;
        }
        result = instance->loader.waitForFences(device, 1, &instance->readback_fence, VK_TRUE, UINT64_MAX);
        if (result != VK_SUCCESS) {
            set_readback_error(error, ASAGIRI_RESULT_UNSUPPORTED, true, kReadbackWaitError, result);
            return error;
        }
        if (!instance->host_memory_coherent) {
            VkMappedMemoryRange invalidate{};
            invalidate.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
            invalidate.memory = instance->staging_mem;
            invalidate.offset = 0;
            invalidate.size = VK_WHOLE_SIZE;
            instance->loader.invalidateMappedMemoryRanges(device, 1, &invalidate);
        }
        if (instance->staging_ptr == nullptr) {
            set_readback_error(error, ASAGIRI_RESULT_OUT_OF_MEMORY, true, kReadbackMapMemoryError,
                               VK_ERROR_MEMORY_MAP_FAILED);
            return error;
        }
        std::memcpy(static_cast<uint8_t*>(host) + offset, instance->staging_ptr, static_cast<size_t>(chunk));
        offset += chunk;
    }
    return error;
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
    if (submission->host_buffer_count != 0 && submission->host_buffers == nullptr) {
        return kSubmissionHostBuffersNull;
    }
    for (uint32_t i = 0; i < submission->host_buffer_count; ++i) {
        const asagiri_host_buffer_bind& host = submission->host_buffers[i];
        if (host.data == nullptr) { return kSubmissionHostBufferDataNull; }
        if (host.size == 0) { return kSubmissionHostBufferSizeZero; }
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
    copy_host_overrides(submission, snapshot.host_overrides);
    return snapshot;
}

struct WriteRange {
    uint64_t address = 0;
    uint64_t length = 0;
};

void add_write_range(std::vector<WriteRange>& ranges, uint64_t address, uint64_t length) {
    if (length == 0 || address > UINT64_MAX - length) { return; }
    for (const WriteRange& existing : ranges) {
        if (existing.address == address && existing.length == length) { return; }
    }
    WriteRange range;
    range.address = address;
    range.length = length;
    ranges.push_back(range);
}

asagiri_result reject_decode(asagiri* instance, const asagiri_op::DecodeResult& decoded, const char** out_reason) {
    asagiri_result result = ASAGIRI_RESULT_INVALID_ARGUMENT;
    const char* reason = kSubmissionDecodeInvalid;
    if (decoded.code == asagiri_op::DecodeResultCode::UnsupportedOp) {
        result = ASAGIRI_RESULT_UNSUPPORTED;
        reason = kSubmissionDecodeUnsupported;
    } else if (decoded.code == asagiri_op::DecodeResultCode::OutOfMemory) {
        result = ASAGIRI_RESULT_OUT_OF_MEMORY;
        reason = kSubmissionDecodeOutOfMemory;
    }
    if (out_reason != nullptr) { *out_reason = reason; }
    if (instance->callbacks.log != nullptr) {
        char message[kSubmissionLogSize];
        std::snprintf(message, sizeof(message), "%s: %s", reason, decoded.error.c_str());
        instance->callbacks.log(instance->user_data, ASAGIRI_LOG_ERROR, message);
    }
    return result;
}

asagiri_result reject_object_miss(asagiri* instance, const char* reason, const char** out_reason,
                                  uint64_t address) {
    if (out_reason != nullptr) { *out_reason = reason; }
    if (instance->callbacks.log != nullptr) {
        char message[kSubmissionLogSize];
        std::snprintf(message, sizeof(message), "%s: object address %llu", reason,
                      static_cast<unsigned long long>(address));
        instance->callbacks.log(instance->user_data, ASAGIRI_LOG_WARNING, message);
    }
    return ASAGIRI_RESULT_UNSUPPORTED;
}

bool object_payload_ok(const asagiri_object_desc& desc, asagiri_object_kind kind, size_t payload_size) {
    if (validate_object_desc(&desc) != nullptr) { return false; }
    return desc.kind == kind && desc.data_size == payload_size;
}

asagiri_result collect_target_ranges(asagiri* instance, const asagiri_op::Target& target,
                                     std::vector<WriteRange>& ranges, const char** out_reason) {
    if (target.texture == 0) { return ASAGIRI_RESULT_OK; }
    asagiri_object_desc texture_desc{};
    if (!instance->callbacks.object_find(instance->user_data, target.texture, target.generation, &texture_desc)) {
        return reject_object_miss(instance, kSubmissionTargetTextureMissing, out_reason, target.texture);
    }
    if (!object_payload_ok(texture_desc, ASAGIRI_OBJECT_TEXTURE, sizeof(asagiri_texture_desc))) {
        return reject_object_miss(instance, kSubmissionTargetDescInvalid, out_reason, target.texture);
    }
    asagiri_texture_desc texture{};
    std::memcpy(&texture, texture_desc.data, sizeof(texture));
    asagiri_object_desc pool_desc{};
    if (!instance->callbacks.object_find(instance->user_data, texture.pool, texture.pool_generation, &pool_desc)) {
        return reject_object_miss(instance, kSubmissionTargetPoolMissing, out_reason, texture.pool);
    }
    if (!object_payload_ok(pool_desc, ASAGIRI_OBJECT_POOL, sizeof(asagiri_pool_desc))) {
        return reject_object_miss(instance, kSubmissionTargetDescInvalid, out_reason, texture.pool);
    }
    asagiri_pool_desc pool{};
    std::memcpy(&pool, pool_desc.data, sizeof(pool));
    if (pool.gpu_address == 0) {
        return reject_object_miss(instance, kSubmissionTargetPoolZero, out_reason, texture.pool);
    }
    if (texture.pool_offset > UINT64_MAX - pool.gpu_address) {
        return reject_object_miss(instance, kSubmissionTargetOverflow, out_reason, target.texture);
    }
    const uint64_t start = pool.gpu_address + texture.pool_offset;
    if (texture.storage_size > UINT64_MAX - start) {
        return reject_object_miss(instance, kSubmissionTargetOverflow, out_reason, target.texture);
    }
    add_write_range(ranges, start, texture.storage_size);
    return ASAGIRI_RESULT_OK;
}

asagiri_result collect_pool_descriptor(asagiri* instance, const asagiri_op::SetPool& op, const char* missing_reason,
                                       const char** out_reason) {
    if (op.pool == 0) { return ASAGIRI_RESULT_OK; }
    asagiri_object_desc pool_desc{};
    if (!instance->callbacks.object_find(instance->user_data, op.pool, op.generation, &pool_desc)) {
        return reject_object_miss(instance, missing_reason, out_reason, op.pool);
    }
    if (!object_payload_ok(pool_desc, ASAGIRI_OBJECT_POOL, sizeof(asagiri_pool_desc))) {
        return reject_object_miss(instance, kSubmissionPoolDescInvalid, out_reason, op.pool);
    }
    return ASAGIRI_RESULT_OK;
}

asagiri_result collect_render_target_ranges(asagiri* instance, const asagiri_op::RenderTargets& targets,
                                            bool has_targets, std::vector<WriteRange>& ranges,
                                            const char** out_reason) {
    if (!has_targets) { return ASAGIRI_RESULT_OK; }
    for (uint32_t i = 0; i < targets.count; ++i) {
        const asagiri_result result = collect_target_ranges(instance, targets.color[i], ranges, out_reason);
        if (result != ASAGIRI_RESULT_OK) { return result; }
    }
    return collect_target_ranges(instance, targets.depth, ranges, out_reason);
}

void update_storage_binding(std::vector<asagiri_op::BindBuffer>& bindings, const asagiri_op::BindBuffer& op) {
    if (op.kind != kBindKindStorage) { return; }
    for (asagiri_op::BindBuffer& existing : bindings) {
        if (existing.stage == op.stage && existing.slot == op.slot) {
            existing = op;
            return;
        }
    }
    bindings.push_back(op);
}

void collect_storage_ranges(const std::vector<asagiri_op::BindBuffer>& bindings,
                            std::vector<WriteRange>& ranges) {
    for (const asagiri_op::BindBuffer& binding : bindings) {
        add_write_range(ranges, binding.addr, binding.size);
    }
}

void resolve_target_binding(asagiri* instance, const asagiri_op::BindTargetName& op,
                            TargetBindingSnapshot& binding) {
    binding.name = op.name;
    binding.resolved = false;
    asagiri_object_desc texture_desc{};
    if (!instance->callbacks.object_find(instance->user_data, op.texture, op.generation, &texture_desc)) {
        reject_object_miss(instance, kSubmissionTargetTextureMissing, nullptr, op.texture);
        return;
    }
    if (!object_payload_ok(texture_desc, ASAGIRI_OBJECT_TEXTURE, sizeof(asagiri_texture_desc))) {
        reject_object_miss(instance, kSubmissionTargetDescInvalid, nullptr, op.texture);
        return;
    }
    asagiri_texture_desc texture{};
    std::memcpy(&texture, texture_desc.data, sizeof(texture));
    binding.width = texture.width;
    binding.height = texture.height;
    binding.texture_address = texture.address;
    binding.texture_generation = texture.pool_generation;
    binding.nvn_format = texture.format;
    binding.depth_stencil = texture.depth_stencil != 0;
    binding.levels = texture.levels;
    binding.samples = texture.samples;
    binding.object_address = op.texture;
    binding.object_generation = op.generation;
    if (nvn_format_to_vk(texture.format, texture.depth_stencil != 0) == VK_FORMAT_UNDEFINED) {
        if (instance->callbacks.log != nullptr) {
            char message[kSubmissionLogSize];
            std::snprintf(message, sizeof(message), "%s: format %u target %s",
                          kSubmissionTargetFormatUnsupported, texture.format, op.name.c_str());
            instance->callbacks.log(instance->user_data, ASAGIRI_LOG_WARNING, message);
        }
        return;
    }
    binding.resolved = true;
}

asagiri_result collect_submission_writes(asagiri* instance, const asagiri_submission& submission,
                                         std::vector<WriteRange>& ranges,
                                         std::vector<std::vector<TargetBindingSnapshot>>& target_bindings,
                                         const char** out_reason) {
    asagiri_op::RenderTargets targets{};
    bool has_targets = false;
    std::vector<asagiri_op::BindBuffer> bindings;
    target_bindings.resize(submission.command_list_count);
    for (uint32_t i = 0; i < submission.command_list_count; ++i) {
        const asagiri_command_list& list = submission.command_lists[i];
        const uint8_t* data = list.length == 0 ? nullptr : static_cast<const uint8_t*>(list.data);
        const asagiri_op::DecodeResult decoded = asagiri_op::decode_command_list(data, list.length);
        if (decoded.code != asagiri_op::DecodeResultCode::Ok) {
            return reject_decode(instance, decoded, out_reason);
        }
        std::vector<TargetBindingSnapshot>& list_bindings = target_bindings[i];
        for (const asagiri_op::DecodedOp& op : decoded.ops) {
            switch (op.code) {
                case asagiri_op::kNvnOpSetRenderTargets:
                    targets = std::get<asagiri_op::RenderTargets>(op.value);
                    has_targets = true;
                    break;
                case asagiri_op::kNvnOpBindBuffer:
                    update_storage_binding(bindings, std::get<asagiri_op::BindBuffer>(op.value));
                    break;
                case asagiri_op::kNvnOpSetTexturePool: {
                    const asagiri_result result =
                        collect_pool_descriptor(instance, std::get<asagiri_op::SetPool>(op.value),
                                                kSubmissionTexturePoolMissing, out_reason);
                    if (result != ASAGIRI_RESULT_OK) { return result; }
                    break;
                }
                case asagiri_op::kNvnOpSetSamplerPool: {
                    const asagiri_result result =
                        collect_pool_descriptor(instance, std::get<asagiri_op::SetPool>(op.value),
                                                kSubmissionSamplerPoolMissing, out_reason);
                    if (result != ASAGIRI_RESULT_OK) { return result; }
                    break;
                }
                case asagiri_op::kNvnOpBindTargetName: {
                    TargetBindingSnapshot binding;
                    resolve_target_binding(instance, std::get<asagiri_op::BindTargetName>(op.value), binding);
                    list_bindings.push_back(std::move(binding));
                    break;
                }
                case asagiri_op::kNvnOpClearColor:
                case asagiri_op::kNvnOpClearDepthStencil:
                case asagiri_op::kNvnOpDraw: {
                    const asagiri_result result =
                        collect_render_target_ranges(instance, targets, has_targets, ranges, out_reason);
                    if (result != ASAGIRI_RESULT_OK) { return result; }
                    collect_storage_ranges(bindings, ranges);
                    break;
                }
                default:
                    break;
            }
        }
    }
    return ASAGIRI_RESULT_OK;
}

void log_record_error(asagiri* instance, const char* message);
void apply_target_binding(asagiri* instance, const TargetBindingSnapshot& binding);
void apply_target_layouts(asagiri* instance, const Snapshot& snapshot, VkCommandBuffer buffer);
void fire_effect_point(asagiri* instance, const std::string& point_name, VkCommandBuffer buffer);

void process_recorded_op(asagiri* instance, const std::vector<TargetBindingSnapshot>& target_bindings,
                         const asagiri_op::DecodedOp& op, VkCommandBuffer buffer, size_t& binding_index) {
    if (op.code == asagiri_op::kNvnOpBindTargetName) {
        if (binding_index >= target_bindings.size()) { return; }
        const TargetBindingSnapshot& binding = target_bindings[binding_index++];
        if (!binding.resolved) { return; }
        try {
            apply_target_binding(instance, binding);
        } catch (const std::bad_alloc&) {
            log_record_error(instance, kRecordOutOfMemory);
        }
        return;
    }
    if (op.code == asagiri_op::kNvnOpEffectPoint) {
        const asagiri_op::EffectPoint& point = std::get<asagiri_op::EffectPoint>(op.value);
        // This library records no render passes, so no render pass is active on buffer.
        try {
            fire_effect_point(instance, point.point_name, buffer);
        } catch (const std::bad_alloc&) {
            log_record_error(instance, kRecordOutOfMemory);
        }
    }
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
    VkCommandBuffer open_buffer = VK_NULL_HANDLE;
    for (uint32_t i = 0; i < count; ++i) {
        VkCommandBuffer buffer = buffers[i];
        VkCommandBufferBeginInfo begin_info{};
        begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VkResult result = instance->loader.beginCommandBuffer(buffer, &begin_info);
        if (result != VK_SUCCESS) {
            log_vulkan_error(instance, "asagiri thread: vkBeginCommandBuffer failed", result);
            continue;
        }
        if (open_buffer != VK_NULL_HANDLE) {
            result = instance->loader.endCommandBuffer(open_buffer);
            if (result != VK_SUCCESS) {
                log_vulkan_error(instance, "asagiri thread: vkEndCommandBuffer failed", result);
            } else {
                snapshot.command_buffers.push_back(from_vulkan_handle(open_buffer));
            }
        }
        open_buffer = buffer;
        const CommandListSnapshot& list = snapshot.command_lists[i];
        const uint8_t* data = list.bytes.empty() ? nullptr : list.bytes.data();
        const asagiri_op::DecodeResult decoded = asagiri_op::decode_command_list(data, list.bytes.size());
        if (decoded.code != asagiri_op::DecodeResultCode::Ok) {
            char message[kSubmissionLogSize];
            std::snprintf(message, sizeof(message), "%s: %s", kRecordDecodeFailed, decoded.error.c_str());
            log_record_error(instance, message);
        } else {
            size_t binding_index = 0;
            for (const asagiri_op::DecodedOp& op : decoded.ops) {
                process_recorded_op(instance, list.target_bindings, op, open_buffer, binding_index);
            }
        }
    }
    if (open_buffer != VK_NULL_HANDLE) {
        apply_target_layouts(instance, snapshot, open_buffer);
        const VkResult result = instance->loader.endCommandBuffer(open_buffer);
        if (result != VK_SUCCESS) {
            log_vulkan_error(instance, "asagiri thread: vkEndCommandBuffer failed", result);
        } else {
            snapshot.command_buffers.push_back(from_vulkan_handle(open_buffer));
        }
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

TargetEntry* find_target_entry(std::vector<TargetEntry>& table, const char* name) {
    for (TargetEntry& entry : table) {
        if (std::strcmp(entry.name.c_str(), name) == 0) { return &entry; }
    }
    return nullptr;
}

void log_record_error(asagiri* instance, const char* message) {
    if (instance->callbacks.log != nullptr) {
        instance->callbacks.log(instance->user_data, ASAGIRI_LOG_ERROR, message);
    }
}

ImageCacheEntry* find_image_cache_locked(asagiri* instance, const TargetBindingSnapshot& binding, VkFormat format) {
    for (ImageCacheEntry& entry : instance->image_cache) {
        if (entry.texture_address == binding.texture_address &&
            entry.texture_generation == binding.texture_generation &&
            entry.object_address == binding.object_address &&
            entry.object_generation == binding.object_generation && entry.format == format &&
            entry.width == binding.width && entry.height == binding.height) {
            return &entry;
        }
    }
    return nullptr;
}

ImageCacheEntry* find_image_cache_by_image_locked(asagiri* instance, VkImage image) {
    for (ImageCacheEntry& entry : instance->image_cache) {
        if (entry.image == image) { return &entry; }
    }
    return nullptr;
}

void push_retired_image_locked(asagiri* instance, VkImage image, VkDeviceMemory memory) {
    if (image == VK_NULL_HANDLE) { return; }
    RetiredImage retired;
    retired.image = image;
    retired.memory = memory;
    retired.retire_after_token = instance->newest_submitted_token.load(std::memory_order_acquire);
    instance->retired_images.push_back(retired);
}

void retire_entry_image_locked(asagiri* instance, TargetEntry* entry) {
    if (entry->image == 0) { return; }
    const asagiri_vulkan_handle old_handle = entry->image;
    const VkImage old_image = to_vulkan_handle<VkImage>(old_handle);
    for (auto it = instance->image_cache.begin(); it != instance->image_cache.end(); ++it) {
        if (it->image != old_image) { continue; }
        bool shared = false;
        for (const TargetEntry& other : instance->target_table) {
            if (&other != entry && other.image == old_handle) {
                shared = true;
                break;
            }
        }
        if (!shared) {
            push_retired_image_locked(instance, it->image, it->memory);
            instance->image_cache.erase(it);
        }
        break;
    }
    entry->image = 0;
    entry->semaphore = 0;
    entry->layout = VK_IMAGE_LAYOUT_UNDEFINED;
}

void apply_target_binding(asagiri* instance, const TargetBindingSnapshot& binding) {
    const VkFormat format = nvn_format_to_vk(binding.nvn_format, binding.depth_stencil);
    TargetImageCreateError create_error;
    bool create_failed = false;
    {
        std::lock_guard<std::mutex> lock(instance->target_mutex);
        TargetEntry* entry = find_target_entry(instance->target_table, binding.name.c_str());
        if (entry == nullptr) {
            TargetEntry created;
            created.name = binding.name;
            instance->target_table.push_back(std::move(created));
            entry = &instance->target_table.back();
        }
        ImageCacheEntry* cached = find_image_cache_locked(instance, binding, format);
        if (cached != nullptr) {
            const asagiri_vulkan_handle cached_handle = from_vulkan_handle(cached->image);
            if (entry->image != cached_handle) {
                retire_entry_image_locked(instance, entry);
                entry->image = cached_handle;
                entry->layout = static_cast<uint32_t>(cached->layout);
            }
            entry->semaphore = 0;
            entry->width = binding.width;
            entry->height = binding.height;
        } else {
            TargetImageHandle handle;
            if (!target_image_create(instance->loader, instance->device, instance->device_memory_type_index,
                                     binding.width, binding.height, format, binding.depth_stencil, handle,
                                     create_error)) {
                retire_entry_image_locked(instance, entry);
                entry->width = binding.width;
                entry->height = binding.height;
                create_failed = true;
            } else {
                retire_entry_image_locked(instance, entry);
                ImageCacheEntry cache_entry;
                cache_entry.texture_address = binding.texture_address;
                cache_entry.texture_generation = binding.texture_generation;
                cache_entry.object_address = binding.object_address;
                cache_entry.object_generation = binding.object_generation;
                cache_entry.image = handle.image;
                cache_entry.memory = handle.memory;
                cache_entry.format = format;
                cache_entry.width = binding.width;
                cache_entry.height = binding.height;
                cache_entry.layout = VK_IMAGE_LAYOUT_UNDEFINED;
                try {
                    instance->image_cache.push_back(cache_entry);
                } catch (...) {
                    target_image_destroy(instance->loader, instance->device, handle.image, handle.memory);
                    throw;
                }
                entry->image = from_vulkan_handle(handle.image);
                entry->semaphore = 0;
                entry->layout = VK_IMAGE_LAYOUT_UNDEFINED;
                entry->width = binding.width;
                entry->height = binding.height;
            }
        }
    }
    if (create_failed && instance->callbacks.log != nullptr) {
        char message[kSubmissionLogSize];
        std::snprintf(message, sizeof(message), "%s: %s", kTargetImageCreateFailed, create_error.stage);
        log_vulkan_error(instance, message, create_error.result);
    }
}

void fire_effect_point(asagiri* instance, const std::string& point_name, VkCommandBuffer buffer) {
    std::vector<std::string> names;
    std::vector<asagiri_target> targets;
    {
        std::lock_guard<std::mutex> lock(instance->target_mutex);
        names.reserve(instance->target_table.size());
        targets.reserve(instance->target_table.size());
        for (const TargetEntry& entry : instance->target_table) {
            names.push_back(entry.name);
            asagiri_target target{};
            target.size = sizeof(target);
            target.version = ASAGIRI_INTERFACE_VERSION;
            target.image = entry.image;
            target.semaphore = entry.semaphore;
            target.layout = entry.layout;
            target.width = entry.width;
            target.height = entry.height;
            targets.push_back(target);
        }
    }
    for (size_t i = 0; i < targets.size(); ++i) { targets[i].name = names[i].c_str(); }
    instance->callbacks.effect_point(instance->user_data, point_name.c_str(), from_vulkan_handle(buffer),
                                     targets.empty() ? nullptr : targets.data(),
                                     static_cast<uint32_t>(targets.size()));
}

void log_target_error(asagiri* instance, const char* call, const char* reason, const char* name,
                      asagiri_log_level level) {
    if (instance == nullptr || instance->callbacks.log == nullptr) { return; }
    char message[kTargetLogSize];
    if (name == nullptr) {
        std::snprintf(message, sizeof(message), "%s: %s", call, reason);
    } else {
        std::snprintf(message, sizeof(message), "%s: %s: %s", call, reason, name);
    }
    instance->callbacks.log(instance->user_data, level, message);
}

asagiri_result validate_target_call(asagiri* instance, const asagiri_target* target, const char* call) {
    if (instance == nullptr) { return ASAGIRI_RESULT_INVALID_ARGUMENT; }
    if (target == nullptr) {
        log_target_error(instance, call, kTargetNull, nullptr, ASAGIRI_LOG_ERROR);
        return ASAGIRI_RESULT_INVALID_ARGUMENT;
    }
    if (!header_ok(target->size, target->version, sizeof(*target))) {
        log_target_error(instance, call, kTargetHeader, nullptr, ASAGIRI_LOG_ERROR);
        return ASAGIRI_RESULT_INVALID_ARGUMENT;
    }
    if (target->name == nullptr) {
        log_target_error(instance, call, kTargetNameNull, nullptr, ASAGIRI_LOG_ERROR);
        return ASAGIRI_RESULT_INVALID_ARGUMENT;
    }
    return ASAGIRI_RESULT_OK;
}

asagiri_result acquire_target_entry(asagiri* instance, asagiri_target* target, const char*& reason) {
    std::lock_guard<std::mutex> lock(instance->target_mutex);
    TargetEntry* entry = find_target_entry(instance->target_table, target->name);
    if (entry == nullptr) {
        reason = kTargetNameUnknown;
        return ASAGIRI_RESULT_UNSUPPORTED;
    }
    if (entry->image == 0) {
        reason = kTargetImageMissing;
        return ASAGIRI_RESULT_UNSUPPORTED;
    }
    if (entry->acquired) {
        reason = kTargetAlreadyAcquired;
        return ASAGIRI_RESULT_INVALID_ARGUMENT;
    }
    entry->acquired = true;
    entry->acquired_image = entry->image;
    target->image = entry->image;
    target->semaphore = entry->semaphore;
    target->layout = entry->layout;
    target->width = entry->width;
    target->height = entry->height;
    reason = nullptr;
    return ASAGIRI_RESULT_OK;
}

asagiri_result release_target_entry(asagiri* instance, const asagiri_target* target, const char*& reason) {
    std::lock_guard<std::mutex> lock(instance->target_mutex);
    TargetEntry* entry = find_target_entry(instance->target_table, target->name);
    if (entry == nullptr) {
        reason = kTargetNameUnknown;
        return ASAGIRI_RESULT_UNSUPPORTED;
    }
    if (!entry->acquired) {
        reason = kTargetNotAcquired;
        return ASAGIRI_RESULT_INVALID_ARGUMENT;
    }
    if (entry->acquired_image != target->image) {
        reason = kTargetImageMismatch;
        return ASAGIRI_RESULT_INVALID_ARGUMENT;
    }
    if (entry->image == entry->acquired_image) {
        entry->layout = target->layout;
        ImageCacheEntry* cached = find_image_cache_by_image_locked(instance, to_vulkan_handle<VkImage>(entry->image));
        if (cached != nullptr) { cached->layout = static_cast<VkImageLayout>(target->layout); }
    }
    entry->acquired = false;
    entry->acquired_image = 0;
    reason = nullptr;
    return ASAGIRI_RESULT_OK;
}

struct LayoutBarrierRecord {
    std::string name;
    asagiri_vulkan_handle image = 0;
    VkImageMemoryBarrier barrier{};
};

void apply_target_layouts(asagiri* instance, const Snapshot& snapshot, VkCommandBuffer buffer) {
    if (snapshot.targets.empty() || buffer == VK_NULL_HANDLE) { return; }
    std::vector<LayoutBarrierRecord> records;
    {
        std::lock_guard<std::mutex> lock(instance->target_mutex);
        for (const TargetSnapshot& target : snapshot.targets) {
            TargetEntry* entry = find_target_entry(instance->target_table, target.name.c_str());
            if (entry == nullptr || entry->image == 0) { continue; }
            const VkImage image = to_vulkan_handle<VkImage>(entry->image);
            ImageCacheEntry* cached = find_image_cache_by_image_locked(instance, image);
            LayoutBarrierRecord record;
            record.name = target.name;
            record.image = entry->image;
            record.barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            record.barrier.srcAccessMask = kLayoutBarrierAccess;
            record.barrier.dstAccessMask = kLayoutBarrierAccess;
            record.barrier.oldLayout = static_cast<VkImageLayout>(entry->layout);
            record.barrier.newLayout = static_cast<VkImageLayout>(target.exit_layout);
            record.barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            record.barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            record.barrier.image = image;
            record.barrier.subresourceRange.aspectMask =
                cached != nullptr ? target_image_aspect_mask(cached->format) : VK_IMAGE_ASPECT_COLOR_BIT;
            record.barrier.subresourceRange.baseMipLevel = 0;
            record.barrier.subresourceRange.levelCount = 1;
            record.barrier.subresourceRange.baseArrayLayer = 0;
            record.barrier.subresourceRange.layerCount = 1;
            records.push_back(record);
        }
    }
    if (records.empty()) { return; }
    std::vector<VkImageMemoryBarrier> barriers;
    barriers.reserve(records.size());
    for (const LayoutBarrierRecord& record : records) { barriers.push_back(record.barrier); }
    instance->loader.cmdPipelineBarrier(buffer, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                        0, 0, nullptr, 0, nullptr, static_cast<uint32_t>(barriers.size()),
                                        barriers.data());
    std::lock_guard<std::mutex> lock(instance->target_mutex);
    for (const LayoutBarrierRecord& record : records) {
        TargetEntry* entry = find_target_entry(instance->target_table, record.name.c_str());
        if (entry == nullptr || entry->image != record.image) { continue; }
        entry->layout = static_cast<uint32_t>(record.barrier.newLayout);
        ImageCacheEntry* cached = find_image_cache_by_image_locked(instance, record.barrier.image);
        if (cached != nullptr) { cached->layout = record.barrier.newLayout; }
    }
}

bool token_completed(asagiri* instance, uint64_t token) {
    std::lock_guard<std::mutex> lock(instance->completion_mutex);
    return std::find(instance->completed_tokens.begin(), instance->completed_tokens.end(), token) !=
           instance->completed_tokens.end();
}

bool image_is_acquired_locked(asagiri* instance, VkImage image) {
    const asagiri_vulkan_handle handle = from_vulkan_handle(image);
    for (const TargetEntry& entry : instance->target_table) {
        if (entry.acquired && entry.acquired_image == handle) { return true; }
    }
    return false;
}

void prune_completed_tokens_locked(asagiri* instance) {
    const uint64_t newest = instance->newest_submitted_token.load(std::memory_order_acquire);
    std::lock_guard<std::mutex> lock(instance->completion_mutex);
    std::vector<uint64_t>& tokens = instance->completed_tokens;
    tokens.erase(std::remove_if(tokens.begin(), tokens.end(), [instance, newest](uint64_t token) {
                     if (token == newest) { return false; }
                     for (const RetiredImage& retired : instance->retired_images) {
                         if (retired.retire_after_token == token) { return false; }
                     }
                     return true;
                 }),
                 tokens.end());
}

void free_retired_images(asagiri* instance) {
    std::vector<RetiredImage> to_destroy;
    {
        std::lock_guard<std::mutex> lock(instance->target_mutex);
        std::vector<RetiredImage>& retired = instance->retired_images;
        for (size_t i = 0; i < retired.size();) {
            const RetiredImage& candidate = retired[i];
            const bool done = candidate.retire_after_token == 0 ||
                              token_completed(instance, candidate.retire_after_token);
            if (!done || image_is_acquired_locked(instance, candidate.image)) {
                ++i;
                continue;
            }
            const asagiri_vulkan_handle handle = from_vulkan_handle(candidate.image);
            for (TargetEntry& entry : instance->target_table) {
                const bool acquired_this_image = entry.acquired && entry.acquired_image == handle;
                if (entry.image == handle && !acquired_this_image) {
                    entry.image = 0;
                    entry.semaphore = 0;
                    entry.layout = VK_IMAGE_LAYOUT_UNDEFINED;
                }
            }
            try {
                to_destroy.push_back(candidate);
            } catch (const std::bad_alloc&) {
                ++i;
                continue;
            }
            retired.erase(retired.begin() + static_cast<std::vector<RetiredImage>::difference_type>(i));
        }
        prune_completed_tokens_locked(instance);
    }
    for (const RetiredImage& retired : to_destroy) {
        target_image_destroy(instance->loader, instance->device, retired.image, retired.memory);
    }
}

void retire_removed_texture(asagiri* instance, uint64_t address, uint64_t generation) {
    std::lock_guard<std::mutex> lock(instance->target_mutex);
    std::vector<ImageCacheEntry>& cache = instance->image_cache;
    for (size_t i = 0; i < cache.size();) {
        ImageCacheEntry& entry = cache[i];
        const bool match =
            (entry.object_address == address && entry.object_generation == static_cast<uint32_t>(generation)) ||
            (entry.texture_address == address && entry.texture_generation == static_cast<uint32_t>(generation));
        if (!match) {
            ++i;
            continue;
        }
        push_retired_image_locked(instance, entry.image, entry.memory);
        const asagiri_vulkan_handle handle = from_vulkan_handle(entry.image);
        for (TargetEntry& target : instance->target_table) {
            const bool acquired_this_image = target.acquired && target.acquired_image == handle;
            if (target.image == handle && !acquired_this_image) {
                target.image = 0;
                target.semaphore = 0;
                target.layout = VK_IMAGE_LAYOUT_UNDEFINED;
            }
        }
        cache.erase(cache.begin() + static_cast<std::vector<ImageCacheEntry>::difference_type>(i));
    }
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
            snapshot = instance->submit_queue.pop();
        }
        instance->submit_cv.notify_all();
        free_retired_command_buffers(instance);
        free_retired_images(instance);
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

bool token_present(const std::vector<uint64_t>& tokens, uint64_t token) {
    return std::find(tokens.begin(), tokens.end(), token) != tokens.end();
}

void erase_token(std::vector<uint64_t>& tokens, uint64_t token) {
    const auto it = std::find(tokens.begin(), tokens.end(), token);
    if (it != tokens.end()) { tokens.erase(it); }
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
        const bool wait_failed = wait_result != VK_SUCCESS;
        if (wait_failed) {
            log_vulkan_error(instance, "completion thread: vkWaitForFences failed", wait_result);
        }
        bool failed_recorded = !wait_failed;
        {
            std::lock_guard<std::mutex> lock(instance->completion_mutex);
            if (wait_failed) {
                try {
                    instance->failed_tokens.push_back(snapshot.sync_token);
                    failed_recorded = true;
                } catch (const std::bad_alloc&) {
                    failed_recorded = false;
                }
            }
            erase_token(instance->in_flight_tokens, snapshot.sync_token);
        }
        if (!failed_recorded && instance->callbacks.log != nullptr) {
            instance->callbacks.log(instance->user_data, ASAGIRI_LOG_ERROR, kCompletionRecordError);
        }
        instance->completion_cv.notify_all();
        instance->callbacks.submission_done(instance->user_data, snapshot.sync_token);
        {
            std::lock_guard<std::mutex> lock(instance->completion_mutex);
            try {
                instance->completed_tokens.push_back(snapshot.sync_token);
            } catch (const std::bad_alloc&) {
            }
        }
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

extern "C" asagiri_result asagiri_test_target_register(asagiri* instance, const char* name,
                                                       asagiri_vulkan_handle image,
                                                       asagiri_vulkan_handle semaphore, uint32_t layout,
                                                       uint32_t width, uint32_t height) {
    if (instance == nullptr) { return ASAGIRI_RESULT_INVALID_ARGUMENT; }
    if (name == nullptr) {
        log_target_error(instance, kTargetRegisterCall, kTargetNameNull, nullptr, ASAGIRI_LOG_ERROR);
        return ASAGIRI_RESULT_INVALID_ARGUMENT;
    }
    try {
        std::lock_guard<std::mutex> lock(instance->target_mutex);
        TargetEntry* entry = find_target_entry(instance->target_table, name);
        if (entry == nullptr) {
            TargetEntry created;
            created.name = name;
            instance->target_table.push_back(std::move(created));
            entry = &instance->target_table.back();
        }
        entry->image = image;
        entry->semaphore = semaphore;
        entry->layout = layout;
        entry->width = width;
        entry->height = height;
        entry->acquired = false;
        entry->acquired_image = 0;
    } catch (const std::bad_alloc&) {
        log_target_error(instance, kTargetRegisterCall, kTargetOutOfMemory, name, ASAGIRI_LOG_ERROR);
        return ASAGIRI_RESULT_OUT_OF_MEMORY;
    }
    return ASAGIRI_RESULT_OK;
}

// Internal range table entry points used by host tests until submission_submit marks GPU-written ranges.
extern "C" asagiri_result asagiri_test_range_mark_gpu_written(asagiri* instance, uint64_t address, uint64_t length,
                                                             uint64_t writer_sync_token,
                                                             asagiri_vulkan_handle device_buffer,
                                                             uint64_t device_offset) {
    if (instance == nullptr) { return ASAGIRI_RESULT_INVALID_ARGUMENT; }
    if (length == 0 || address > UINT64_MAX - length) { return ASAGIRI_RESULT_INVALID_ARGUMENT; }
    try {
        std::lock_guard<std::mutex> lock(instance->range_mutex);
        instance->range_table.mark_gpu_written(address, length, writer_sync_token, device_buffer, device_offset);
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
                                       asagiri_vulkan_handle* device_buffer, uint64_t* device_offset) {
    if (instance == nullptr || start == nullptr || end == nullptr || state == nullptr ||
        writer_sync_token == nullptr || device_buffer == nullptr || device_offset == nullptr) {
        return false;
    }
    std::lock_guard<std::mutex> lock(instance->range_mutex);
    if (index >= instance->range_table.entries().size()) { return false; }
    const RangeEntry& entry = instance->range_table.entries()[index];
    *start = entry.start;
    *end = entry.end;
    *state = static_cast<uint32_t>(entry.state);
    *writer_sync_token = entry.writer_sync_token;
    *device_buffer = entry.device_buffer;
    *device_offset = entry.device_offset;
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
    if (!callbacks_ok || info->callbacks.memory_find == nullptr ||
        info->callbacks.memory_find_run == nullptr || info->callbacks.object_find == nullptr ||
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
    instance->queue_family_index = info->queue_family_index;
    instance->host_memory_type_index = info->host_memory_type_index;
    instance->device_memory_type_index = info->device_memory_type_index;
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
        instance->completion_cv.notify_all();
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
        instance->completion_cv.notify_all();
    }
    {
        std::lock_guard<std::mutex> lock(instance->record_mutex);
        instance->record_cv.notify_all();
    }
    if (instance->asagiri_thread.joinable()) { instance->asagiri_thread.join(); }
    if (instance->completion_thread.joinable()) { instance->completion_thread.join(); }
    {
        std::vector<std::string> acquired_names;
        std::vector<ImageCacheEntry> cached_images;
        std::vector<RetiredImage> retired_list;
        {
            std::lock_guard<std::mutex> lock(instance->target_mutex);
            for (const TargetEntry& entry : instance->target_table) {
                if (entry.acquired) { acquired_names.push_back(entry.name); }
            }
            cached_images.swap(instance->image_cache);
            retired_list.swap(instance->retired_images);
        }
        for (const std::string& name : acquired_names) {
            if (instance->callbacks.log == nullptr) { break; }
            char message[kTargetLogSize];
            std::snprintf(message, sizeof(message), "%s: %s", kDestroyTargetAcquired, name.c_str());
            instance->callbacks.log(instance->user_data, ASAGIRI_LOG_WARNING, message);
        }
        for (const ImageCacheEntry& entry : cached_images) {
            target_image_destroy(instance->loader, instance->device, entry.image, entry.memory);
        }
        for (const RetiredImage& retired : retired_list) {
            target_image_destroy(instance->loader, instance->device, retired.image, retired.memory);
        }
    }
    destroy_staging_resources(instance, instance->staging_buf, instance->staging_mem, instance->staging_ptr);
    instance->staging_buf = VK_NULL_HANDLE;
    instance->staging_mem = VK_NULL_HANDLE;
    instance->staging_ptr = nullptr;
    instance->staging_cap = 0;
    if (instance->readback_fence != VK_NULL_HANDLE) {
        instance->loader.destroyFence(instance->device, instance->readback_fence, nullptr);
        instance->readback_fence = VK_NULL_HANDLE;
    }
    if (instance->readback_cb != VK_NULL_HANDLE && instance->readback_pool != VK_NULL_HANDLE) {
        instance->loader.freeCommandBuffers(instance->device, instance->readback_pool, 1, &instance->readback_cb);
        instance->readback_cb = VK_NULL_HANDLE;
    }
    if (instance->readback_pool != VK_NULL_HANDLE) {
        instance->loader.destroyCommandPool(instance->device, instance->readback_pool, nullptr);
        instance->readback_pool = VK_NULL_HANDLE;
    }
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
    std::vector<WriteRange> ranges;
    std::vector<std::vector<TargetBindingSnapshot>> target_bindings;
    bool token_inserted = false;
    try {
        const asagiri_result collect_result =
            collect_submission_writes(instance, *submission, ranges, target_bindings, out_reason);
        if (collect_result != ASAGIRI_RESULT_OK) { return collect_result; }
        snapshot = copy_submission(*submission);
        for (size_t i = 0; i < snapshot.command_lists.size() && i < target_bindings.size(); ++i) {
            snapshot.command_lists[i].target_bindings = std::move(target_bindings[i]);
        }
        {
            std::lock_guard<std::mutex> lock(instance->completion_mutex);
            instance->in_flight_tokens.push_back(submission->sync_token);
        }
        token_inserted = true;
        if (!ranges.empty()) {
            std::lock_guard<std::mutex> lock(instance->range_mutex);
            RangeTable updated = instance->range_table;
            for (const WriteRange& range : ranges) {
                updated.mark_gpu_written(range.address, range.length, submission->sync_token, 0, 0);
            }
            instance->range_table = std::move(updated);
        }
        std::unique_lock<std::mutex> lock(instance->submit_mutex);
        instance->submit_cv.wait(lock, [instance] { return !instance->submit_queue.full(); });
        instance->submit_queue.push(std::move(snapshot));
        ++instance->in_flight;
        instance->newest_submitted_token.store(submission->sync_token, std::memory_order_release);
    } catch (const std::bad_alloc&) {
        if (token_inserted) {
            std::lock_guard<std::mutex> lock(instance->completion_mutex);
            erase_token(instance->in_flight_tokens, submission->sync_token);
        }
        instance->completion_cv.notify_all();
        return reject_submission(instance, kSubmissionOutOfMemory, out_reason, ASAGIRI_RESULT_OUT_OF_MEMORY);
    }
    instance->submit_cv.notify_all();
    for (const WriteRange& range : ranges) {
        instance->callbacks.range_gpu_written(instance->user_data, range.address, range.length);
    }
    return ASAGIRI_RESULT_OK;
}

extern "C" asagiri_result asagiri_object_changed(asagiri* instance, const asagiri_object_event* object) {
    return accept_object_event(instance, object, false, kObjectChangedCall);
}

extern "C" asagiri_result asagiri_object_removed(asagiri* instance, const asagiri_object_event* object) {
    const asagiri_result result = accept_object_event(instance, object, true, kObjectRemovedCall);
    if (result == ASAGIRI_RESULT_OK && instance != nullptr && object != nullptr &&
        object->kind == ASAGIRI_OBJECT_TEXTURE) {
        try {
            retire_removed_texture(instance, object->address, object->generation);
        } catch (const std::bad_alloc&) {
        }
    }
    return result;
}

extern "C" asagiri_result asagiri_range_need_read(asagiri* instance, const asagiri_range* range) {
    asagiri_range copy{};
    const asagiri_result check = validate_range_call(instance, range, kRangeReadCall, &copy);
    if (check != ASAGIRI_RESULT_OK) { return check; }
    std::vector<RangeEntry> written;
    std::vector<uint64_t> tokens;
    try {
        {
            std::lock_guard<std::mutex> lock(instance->range_mutex);
            instance->range_table.query_gpu_written(copy.address, copy.length, written);
        }
        for (const RangeEntry& entry : written) {
            if (entry.writer_sync_token == 0) { continue; }
            if (!token_present(tokens, entry.writer_sync_token)) { tokens.push_back(entry.writer_sync_token); }
        }
    } catch (const std::bad_alloc&) {
        return reject_object_event(instance, kRangeReadCall, kRangeOutOfMemory, ASAGIRI_RESULT_OUT_OF_MEMORY);
    }
    if (!tokens.empty()) {
        bool wait_failed = false;
        {
            std::unique_lock<std::mutex> lock(instance->completion_mutex);
            instance->completion_cv.wait(lock, [instance, &tokens] {
                if (instance->stop.load(std::memory_order_acquire)) { return true; }
                for (uint64_t token : tokens) {
                    if (token_present(instance->in_flight_tokens, token)) { return false; }
                }
                return true;
            });
            for (uint64_t token : tokens) {
                if (token_present(instance->failed_tokens, token) ||
                    token_present(instance->in_flight_tokens, token)) {
                    wait_failed = true;
                    break;
                }
            }
        }
        if (wait_failed) {
            return reject_object_event(instance, kRangeReadCall, kRangeWaitFailed, ASAGIRI_RESULT_UNSUPPORTED);
        }
    }
    std::vector<RangeEntry> read_back;
    try {
        read_back.reserve(written.size());
        for (const RangeEntry& entry : written) {
            const uint64_t length = entry.end - entry.start;
            uint64_t offset = 0;
            bool warned = false;
            while (offset < length) {
                const uint64_t remaining = length - offset;
                uint64_t run_len = 0;
                void* host = instance->callbacks.memory_find_run(instance->user_data, entry.start + offset,
                                                                 remaining, &run_len);
                if (host == nullptr || run_len == 0 || run_len > remaining) {
                    if (!warned) {
                        log_range_warning(instance, kRangeReadCall, kRangeRunNull, entry.start + offset, remaining);
                        warned = true;
                    }
                    const uint64_t page_left = kRangePageBytes - ((entry.start + offset) % kRangePageBytes);
                    offset = page_left <= remaining ? offset + page_left : length;
                    continue;
                }
                RangeEntry run = entry;
                run.start = entry.start + offset;
                run.end = run.start + run_len;
                run.device_offset = entry.device_buffer != 0 ? entry.device_offset + offset : 0;
                if (run.device_buffer != 0) {
                    const ReadbackError error = copy_entry_to_host(instance, run, host);
                    if (error.result != ASAGIRI_RESULT_OK) {
                        log_readback_error(instance, error);
                        return error.result;
                    }
                }
                read_back.push_back(run);
                offset += run_len;
            }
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
    const asagiri_result check = validate_target_call(instance, target, kTargetAcquireCall);
    if (check != ASAGIRI_RESULT_OK) { return check; }
    const char* reason = nullptr;
    const asagiri_result result = acquire_target_entry(instance, target, reason);
    if (reason != nullptr) { log_target_error(instance, kTargetAcquireCall, reason, target->name, ASAGIRI_LOG_ERROR); }
    return result;
}

extern "C" asagiri_result asagiri_target_release(asagiri* instance, const asagiri_target* target) {
    const asagiri_result check = validate_target_call(instance, target, kTargetReleaseCall);
    if (check != ASAGIRI_RESULT_OK) { return check; }
    const char* reason = nullptr;
    const asagiri_result result = release_target_entry(instance, target, reason);
    if (reason != nullptr) { log_target_error(instance, kTargetReleaseCall, reason, target->name, ASAGIRI_LOG_ERROR); }
    return result;
}
