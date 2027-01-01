// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "asagiri/asagiri.h"

#include "backend.h"
#include "buffer_study.h"
#include "object_cache.h"
#include "range_table.h"
#include "vk_record.h"
#include "host_buffer.h"
#include "vulkan_loader.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cinttypes>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <array>
#include <bit>
#include <type_traits>
#include <mutex>
#include <new>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

struct TargetSnapshot {
    std::string name;
    asagiri_objects::Identity texture{};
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
constexpr size_t kSnapshotQueueBound = 16;
constexpr unsigned kSubmissionSlotCount = 24;
constexpr unsigned kNoSlot = kSubmissionSlotCount;
static_assert(kSubmissionSlotCount <= 32);


struct TargetEntry {
    std::string name;
    asagiri_vulkan_handle image = 0, semaphore = 0;
    uint32_t layout = 0, width = 0, height = 0;
    bool acquired = false;
    asagiri_vulkan_handle acquired_image = 0;
};
struct Snapshot {
    uint64_t sync_token = 0;
    uint64_t frame_number = 0;
    uint32_t is_frame_last = 0;
    asagiri_vulkan_handle completion_fence = 0;
    asagiri_op::DecodedStream stream;
    std::shared_ptr<asagiri_res::Batch> batch;
    std::vector<asagiri_vulkan_handle> wait_semaphores;
    std::vector<asagiri_vulkan_handle> signal_semaphores;
    std::vector<TargetSnapshot> targets;
    std::vector<RangeWrite> writes;
    std::vector<RangeWrite> host_ranges;
    unsigned slot_id = kNoSlot;
    asagiri_vulkan_handle command_buffer = 0;
};

static_assert(std::is_nothrow_move_assignable_v<Snapshot>);

template<class T, size_t N>
class FixedRing {
    std::array<T, N> slots_;
    size_t head_ = 0, count_ = 0;
public:
    size_t size() const { return count_; }
    bool empty() const { return count_ == 0; }
    T& front() { return slots_[head_]; }
    void pop_front() { head_ = (head_ + 1) % N; --count_; }
    void push_back_noexcept(T&& item) noexcept {
        if (count_ == N) { std::terminate(); }
        slots_[(head_ + count_) % N] = std::move(item);
        ++count_;
    }
};

struct SubmissionPoolSlot {
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer primary = VK_NULL_HANDLE;
    asagiri_res::DescriptorPoolArena descriptors;
    asagiri_res::SlotStageSetCache stage_sets;
    asagiri_res::DeviceScratchRing scratch;
    std::shared_ptr<asagiri_res::Batch> abandoned;
};

using asagiri_res::Profile;
using asagiri_res::ProfileTimer;


struct DecodeWindow {
    asagiri_op::DecodeDiag totals;
    uint64_t batches = 0, frames = 0, rejected = 0, mismatches = 0;

    void add(const asagiri_op::DecodeDiag& diag, bool last, bool failed) {
        totals.add(diag);
        ++batches;
        frames += last;
        rejected += failed;
        mismatches += !diag.reconciled();
    }

    void flush(asagiri_log_fn log, void* user) {
        if (batches && log) {
            char line[2048];
            size_t used = std::snprintf(line, sizeof(line),
                "asagiri-w26-decode batches=%" PRIu64 " frames=%" PRIu64 " rejected=%" PRIu64
                " mismatches=%" PRIu64 " saturated=%d", batches, frames, rejected, mismatches, int(totals.saturated));
            totals.visit([&](const char* key, uint64_t value) {
                if (used < sizeof(line)) {
                    used += std::snprintf(line + used, sizeof(line) - used, " %s=%" PRIu64, key, value);
                }
            });
            log(user, ASAGIRI_LOG_INFO, used < sizeof(line) ? line : "asagiri-w26-decode lost=1");
        }
        *this = {};
    }
};

struct DecodeStudy {
    asagiri_op::DecodeProbe probe;
    DecodeWindow rejected;
    DecodeWindow completed;
};

struct asagiri {
    struct Wave24Config {
        bool cb2 = false;
        bool writes = false;
        bool tex_run = false;
        bool pipe = false;
        bool diag = false;
    } w24;
    std::unique_ptr<Profile> profile;
    bool stage_diag = false, wide_pins = false, decode_small = false, stage_fast = false, pin_epochs = false;
    bool pin_view = false;
    // Only rollback and completion fold totals here, under record_mutex.
    std::unique_ptr<asagiri_res::BufferWindow> buffer_window;
    std::unique_ptr<DecodeStudy> decode;
    // Rejected submissions never reach the completion ring. The submitter
    // accumulates their counts under record_mutex only on rollback.
    std::unique_ptr<asagiri_objects::PinWindow> rejected_pins;
#ifdef ASAGIRI_TEST_PUBLICATION
    size_t test_last_texture_run_count = 0;
#endif
    std::mutex stream_pool_mutex;
    asagiri_op::DecodedStream stream_pool[kSnapshotQueueBound];
    size_t pooled = 0;
    std::mutex batch_pool_mutex;
    std::array<std::shared_ptr<asagiri_res::Batch>, kSnapshotQueueBound> batch_pool{};
    size_t pooled_batches = 0, pooled_bytes = 0;

    std::shared_ptr<asagiri_res::Batch> take_batch() {
        std::lock_guard lock(batch_pool_mutex);
        if (!pooled_batches) { return std::make_shared<asagiri_res::Batch>(); }
        auto batch = std::move(batch_pool[--pooled_batches]);
        pooled_bytes -= batch->arena_bytes();
        return batch;
    }

    // Completion can beat the last range_gpu_written callback. Both owners
    // drop their references here so only the second can clear the arenas.
    void release_batch(std::shared_ptr<asagiri_res::Batch> batch) {
        {
            std::lock_guard lock(batch_pool_mutex);
            if (batch.use_count() != 1) {
                batch.reset();
                return;
            }
        }
        batch->reset();
        std::lock_guard lock(batch_pool_mutex);
        const auto bytes = batch->arena_bytes();
        if (pooled_batches < batch_pool.size() && bytes <= 32 * 1024 * 1024 - pooled_bytes) {
            pooled_bytes += bytes;
            batch_pool[pooled_batches++] = std::move(batch);
        }
    }
    asagiri_callbacks callbacks{};
    void* user_data = nullptr;
    VkDevice device = VK_NULL_HANDLE;
    VulkanLoader loader;
    asagiri_res::Backend backend;
    // The single submitter prepares changes away from the published queue.
    asagiri_res::QueueState queue_candidate;
    std::array<SubmissionPoolSlot, kSubmissionSlotCount> slots;
    uint32_t free_slots = (1u << kSubmissionSlotCount) - 1;
    uint32_t abandoned_slots = 0;
    uint32_t queue_family_index = 0;
    uint32_t host_memory_type_index = 0;
    uint32_t device_memory_type_index = 0;
    bool host_memory_coherent = false;
    std::mutex retire_mutex;
    uint32_t retire_slots = 0;

    asagiri_objects::Cache objects;

    std::mutex range_mutex;
    RangeTable range_table;
    std::condition_variable record_done_cv;
    uint64_t recorded_serial = 0;
    uint32_t readers = 0;
    std::atomic<uint32_t> mapping_readers{0};
    std::atomic<bool> sticky_device_error{false};
    std::atomic<bool> closing{false};
    uint32_t range_fence_waiters = 0;
    std::condition_variable range_fence_cv;

    std::mutex target_mutex;
    std::vector<TargetEntry> target_table;
    std::atomic<uint64_t> newest_submitted_serial{0};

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
    FixedRing<Snapshot, kSnapshotQueueBound> submit_ring;
    uint64_t in_flight = 0;
    std::atomic<bool> stop{false};

    std::mutex record_mutex;
    std::condition_variable record_cv;
    FixedRing<Snapshot, kSubmissionSlotCount> record_ring;

    std::thread asagiri_thread;
    std::thread completion_thread;
};

namespace {

constexpr size_t kBindingLayoutHeaderSize = sizeof(asagiri_binding_layout);
constexpr size_t kBindingEntrySize = sizeof(asagiri_binding_entry);

constexpr const char* kObjectChangedCall = "asagiri_object_changed";
constexpr const char* kObjectRemovedCall = "asagiri_object_removed";
constexpr const char* kObjectEventNull = "object is NULL";
constexpr const char* kObjectEventHeader = "invalid object header";
constexpr const char* kObjectEventKind = "invalid object kind";
constexpr const char* kObjectEventOutOfMemory = "out of memory";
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
constexpr const char* kRangeHostNull = "invalid memory_find_run result";
constexpr size_t kRangeLogSize = 192;
constexpr VkDeviceSize kReadbackChunkBytes = 16u * 1024u * 1024u;
constexpr const char* kReadbackCreatePoolError = "asagiri_range_need_read: vkCreateCommandPool failed";
constexpr const char* kReadbackAllocateBuffersError = "asagiri_range_need_read: vkAllocateCommandBuffers failed";
constexpr const char* kReadbackCreateFenceError = "asagiri_range_need_read: vkCreateFence failed";
constexpr const char* kReadbackCreateBufferError = "asagiri_range_need_read: vkCreateBuffer failed";
constexpr const char* kReadbackAllocateMemoryError = "asagiri_range_need_read: vkAllocateMemory failed";
constexpr const char* kReadbackMemoryTypeError = "asagiri_range_need_read: incompatible host memory type";
constexpr const char* kReadbackInvalidateError = "asagiri_range_need_read: vkInvalidateMappedMemoryRanges failed";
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
        instance->objects.notify(copy, removed);
        instance->backend.notify(copy);
    } catch (const std::bad_alloc&) {
        return reject_object_event(instance, call_name, kObjectEventOutOfMemory, ASAGIRI_RESULT_OUT_OF_MEMORY);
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
    if ((requirements.memoryTypeBits & (1u << instance->host_memory_type_index)) == 0) {
        destroy_staging_resources(instance, buffer, VK_NULL_HANDLE, nullptr);
        set_readback_error(error, ASAGIRI_RESULT_UNSUPPORTED, false, kReadbackMemoryTypeError,
                           ASAGIRI_RESULT_UNSUPPORTED);
        return error;
    }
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

using asagiri_res::PendingDigest;
using asagiri_mem::kGuestPageBytes;

struct ReadbackSlice {
    uint64_t gva, token, serial;
    asagiri_vulkan_handle source;
    VkBufferCopy region;
    uint8_t* host;
};

ReadbackError copy_readback_chunk(asagiri* instance, std::span<const ReadbackSlice> slices, VkDeviceSize chunk,
                                  std::vector<const ReadbackSlice*>& order, std::vector<VkBufferCopy>& regions,
                                  std::vector<PendingDigest>& seeds) {
    // Group device commands without changing the order of potentially aliased host writes.
    order.clear();
    for (const auto& slice : slices) { order.push_back(&slice); }
    std::sort(order.begin(), order.end(), [](const auto* a, const auto* b) { return a->source < b->source; });

    const VkDevice device = instance->device;
    std::lock_guard lock(instance->readback_mutex);
    auto error = ensure_readback_objects(instance);
    if (error.result != ASAGIRI_RESULT_OK) { return error; }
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
    for (size_t first = 0; first < order.size();) {
        const auto source = order[first]->source;
        regions.clear();
        do {
            regions.push_back(order[first++]->region);
        } while (first < order.size() && order[first]->source == source);
        instance->loader.cmdCopyBuffer(instance->readback_cb, to_vulkan_handle<VkBuffer>(source),
                                       instance->staging_buf, uint32_t(regions.size()), regions.data());
    }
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
        result = instance->loader.invalidateMappedMemoryRanges(device, 1, &invalidate);
        if (result != VK_SUCCESS) {
            set_readback_error(error, ASAGIRI_RESULT_UNSUPPORTED, true, kReadbackInvalidateError, result);
            return error;
        }
    }
    if (instance->staging_ptr == nullptr) {
        set_readback_error(error, ASAGIRI_RESULT_OUT_OF_MEMORY, true, kReadbackMapMemoryError,
                           VK_ERROR_MEMORY_MAP_FAILED);
        return error;
    }
    for (const auto& slice : slices) {
        const auto* bytes = static_cast<const uint8_t*>(instance->staging_ptr) + slice.region.dstOffset;
        std::memcpy(slice.host, bytes, size_t(slice.region.size));
        // Guest bytes can change immediately. Only fingerprint complete pages in this immutable slice.
        for (auto off = -slice.gva & asagiri_mem::kGuestPageMask; off + kGuestPageBytes <= slice.region.size;
             off += kGuestPageBytes) {
            seeds.push_back({slice.gva + off, slice.token, slice.serial,
                             asagiri_mem::hash_bytes_128(bytes + off, kGuestPageBytes)});
        }
    }
    return error;
}

constexpr size_t kLocalReads = 8;
struct ReadSnapshot {
    std::array<RangeEntry, kLocalReads> local;
    std::vector<RangeEntry> overflow;
    std::span<const RangeEntry> entries;

    void clear() {
        for (auto& entry : local) { entry.owner.reset(); }
        overflow.clear();
        entries = {};
    }
};

ReadbackError copy_entries_to_host(asagiri* instance, ReadSnapshot& snapshot, size_t& completed,
                                   std::vector<PendingDigest>& seeds) {
    ProfileTimer timer(instance->profile.get(), &Profile::rb_copy);
    // Resolve every mapping on the caller thread before taking the staging lock.
    auto& written = snapshot.entries;
    uint8_t* local[kLocalReads];
    std::vector<uint8_t*> extra;
    size_t count = 0;
    if (written.size() > kLocalReads) { extra.reserve(written.size()); }
    // A split or hole needs a separate completion list so only mapped bytes land.
    std::vector<RangeEntry> mapped;
    bool split = false, warned = false;
    for (size_t i = 0; i < written.size(); ++i) {
        const auto& entry = written[i];
        for (auto addr = entry.start; addr < entry.end;) {
            const auto remaining = entry.end - addr;
            uint64_t run = 0;
            auto* host = instance->callbacks.memory_find_run(instance->user_data, addr, remaining, &run);
            if (!split && (!host || run != remaining)) {
                mapped.assign(written.begin(), written.begin() + i);
                split = true;
            }
            if (!host || !run || run > remaining) {
                if (!warned) { log_range_warning(instance, kRangeReadCall, kRangeHostNull, addr, remaining); }
                warned = true;
                addr += std::min<uint64_t>(remaining, kGuestPageBytes - (addr & asagiri_mem::kGuestPageMask));
                continue;
            }
            if (split) {
                auto& piece = mapped.emplace_back(entry);
                piece.start = addr;
                piece.end = addr + run;
                if (piece.device_buffer) { piece.device_offset += addr - entry.start; }
                if (entry.inline_len) {
                    piece.inline_len = uint8_t(run);
                    std::memcpy(piece.inline_data.data(), entry.inline_data.data() + (addr - entry.start), run);
                }
            }
            if (count < kLocalReads) {
                local[count] = static_cast<uint8_t*>(host);
            } else {
                if (count == kLocalReads) { extra.assign(local, local + count); }
                extra.push_back(static_cast<uint8_t*>(host));
            }
            ++count;
            addr += run;
        }
    }
    auto* hosts = count > kLocalReads ? extra.data() : local;
    if (split) {
        snapshot.overflow.swap(mapped);
        written = snapshot.overflow;
    }
    if (written.empty()) { return {}; }

    auto is_inline = [](const RangeEntry& entry) {
        return entry.inline_len && entry.inline_len == entry.end - entry.start;
    };
    auto copy_inline = [&](size_t first, size_t last) {
        uint64_t entries = 0, bytes = 0;
        for (size_t i = first; i < last; ++i) {
            const auto& entry = written[i];
            if (!is_inline(entry)) { continue; }
            std::memcpy(hosts[i], entry.inline_data.data(), entry.inline_len);
            ++entries;
            bytes += entry.inline_len;
        }
        if (entries && instance->profile) {
            instance->profile->rb_entries.fetch_add(entries, std::memory_order_relaxed);
            instance->profile->rb_bytes.fetch_add(bytes, std::memory_order_relaxed);
        }
    };
    const bool any_device = std::any_of(written.begin(), written.end(), [&](const auto& entry) {
        return entry.device_buffer && !is_inline(entry);
    });
    if (!any_device) {
        copy_inline(0, written.size());
        if (instance->profile) { instance->profile->rb_inline.fetch_add(1, std::memory_order_relaxed); }
        completed = written.size();
        return {};
    }

    // A chunk contains at most one slice per entry. Allocate all scratch before
    // recording so a later chunk cannot fail to allocate after an earlier copy.
    std::vector<ReadbackSlice> slices;
    std::vector<const ReadbackSlice*> order;
    std::vector<VkBufferCopy> regions;
    size_t pages = 0;
    for (const auto& entry : written) {
        if (entry.device_buffer) { pages += (entry.end - entry.start) / kGuestPageBytes; }
    }
    seeds.reserve(pages);
    slices.reserve(written.size());
    order.reserve(written.size());
    regions.reserve(written.size());
    size_t next = 0;
    uint64_t offset = 0;
    while (next < written.size()) {
        const size_t chunk_start = next;
        slices.clear();
        VkDeviceSize used = 0;
        while (next < written.size() && used < kReadbackChunkBytes) {
            const auto& entry = written[next];
            if (!entry.device_buffer || (!offset && is_inline(entry))) { ++next; continue; }
            const auto length = entry.end - entry.start;
            const auto bytes = std::min<VkDeviceSize>(length - offset, kReadbackChunkBytes - used);
            slices.push_back({entry.start + offset, entry.writer_sync_token, entry.writer_serial, entry.device_buffer,
                              {entry.device_offset + offset, used, bytes}, hosts[next] + offset});
            used += bytes;
            offset += bytes;
            if (offset == length) { ++next; offset = 0; }
        }
        if (used) {
            auto error = copy_readback_chunk(instance, slices, used, order, regions, seeds);
            if (error.result != ASAGIRI_RESULT_OK) { return error; }
            if (auto* profile = instance->profile.get()) {
                // Count a split entry only in the chunk that finishes it.
                profile->rb_entries.fetch_add(slices.size() - (offset != 0), std::memory_order_relaxed);
                profile->rb_bytes.fetch_add(used, std::memory_order_relaxed);
            }
        }
        // Publish host-known bytes only after the device copies in this chunk succeeded.
        copy_inline(chunk_start, next);
        // A range crossing a chunk boundary remains GPU-owned until its final slice lands.
        completed = next;
    }
    return {};
}

struct ReadbackWaitResult {
    asagiri_result result = ASAGIRI_RESULT_OK;
    VkResult vk = VK_SUCCESS;
};

bool is_inline_immediate(const RangeEntry& entry) {
    return entry.inline_immediate && entry.inline_len && entry.inline_len == entry.end - entry.start;
}

// A small read maps before taking range_mutex. Pin the instance through the
// callback and the snapshot's destruction, without taking a second lock on
// the immediate path. Only shutdown needs a locked wakeup from the last pin.
constexpr uint32_t kMappingsClosed = 1u << 31;
struct ReaderGuard {
    asagiri* instance;
    bool active = false;
    bool mapping = false;

    bool begin_mapping() {
        auto count = instance->mapping_readers.load(std::memory_order_relaxed);
        while (count < kMappingsClosed - 1) {
            if (instance->mapping_readers.compare_exchange_weak(count, count + 1, std::memory_order_acquire)) {
                mapping = true;
                return true;
            }
        }
        return false;
    }
    void unpin_locked() {
        if (instance->mapping_readers.fetch_sub(1, std::memory_order_release) == kMappingsClosed + 1) {
            instance->range_fence_cv.notify_all();
        }
        mapping = false;
    }
    void leave_locked() {
        if (--instance->readers == 0) { instance->range_fence_cv.notify_all(); }
        active = false;
    }
    ~ReaderGuard() {
        if (mapping) {
            auto count = instance->mapping_readers.load(std::memory_order_relaxed);
            while (!(count & kMappingsClosed)) {
                if (instance->mapping_readers.compare_exchange_weak(count, count - 1, std::memory_order_release)) {
                    return;
                }
            }
            std::lock_guard lock(instance->range_mutex);
            unpin_locked();
            return;
        }
        if (!active) { return; }
        std::lock_guard lock(instance->range_mutex);
        leave_locked();
    }
};

ReadbackWaitResult wait_for_range_writers(asagiri* instance, const asagiri_range& range,
                                          ReadSnapshot& snapshot, ReaderGuard& reader) {
    asagiri_vulkan_handle local[kLocalReads];
    std::vector<asagiri_vulkan_handle> extra;
    std::span<asagiri_vulkan_handle> fences;
    auto& written = snapshot.entries;
    std::unique_lock lock(instance->range_mutex);
    ++instance->readers;
    reader.active = true;
    auto* profile = instance->profile.get();
    if (reader.mapping) { reader.unpin_locked(); }
    else if (profile) { profile->rb_calls.fetch_add(1, std::memory_order_relaxed); }
    ProfileTimer timer(profile, &Profile::rb_wait);
    {
        for (;;) {
            if (instance->stop.load(std::memory_order_acquire) ||
                instance->sticky_device_error.load(std::memory_order_acquire)) { return {ASAGIRI_RESULT_UNSUPPORTED}; }
            written = instance->range_table.query_gpu_written(range.address, range.length, snapshot.local,
                                                               snapshot.overflow);
            if (std::none_of(written.begin(), written.end(), [&](const auto& entry) {
                    return !is_inline_immediate(entry) && entry.writer_fence &&
                           entry.writer_serial > instance->recorded_serial;
                })) { break; }
            instance->record_done_cv.wait(lock);
        }
        if (written.size() > kLocalReads) { extra.resize(written.size()); }
        auto* storage = extra.empty() ? local : extra.data();
        fences = {storage, size_t(0)};
        for (const RangeEntry& entry : written) {
            if (is_inline_immediate(entry)) { continue; }
            if (entry.writer_serial && !entry.device_buffer) { return {ASAGIRI_RESULT_UNSUPPORTED}; }
            const auto fence = entry.writer_fence;
            if (fence != 0 && std::find(fences.begin(), fences.end(), fence) == fences.end()) {
                storage[fences.size()] = fence;
                fences = {storage, fences.size() + 1};
            }
        }
        if (fences.empty()) { return {}; }
        // Pin the snapshot after all allocations succeed, before completion can retire a fence.
        ++instance->range_fence_waiters;
        lock.unlock();
    }
    // Release the pin before any engine callback or readback submission, even on a failed wait.
    struct WaiterGuard {
        asagiri* instance;
        ~WaiterGuard() {
            std::lock_guard<std::mutex> lock(instance->range_mutex);
            if (--instance->range_fence_waiters == 0) { instance->range_fence_cv.notify_all(); }
        }
    } guard{instance};
    for (asagiri_vulkan_handle handle : fences) {
        const VkFence fence = to_vulkan_handle<VkFence>(handle);
        const VkResult result = instance->loader.waitForFences(instance->device, 1, &fence, VK_TRUE, UINT64_MAX);
        if (result != VK_SUCCESS) { return {ASAGIRI_RESULT_UNSUPPORTED, result}; }
    }
    return {};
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

asagiri_result reject_list(asagiri* instance, uint32_t index, const std::string& detail, const char** out_reason) {
    // Keep the C string alive after the temporary decode result and snapshot have been destroyed.
    thread_local std::string reason;
    reason = "asagiri_submission_submit: list " + std::to_string(index) + ": " + detail;
    return reject_submission(instance, reason.c_str(), out_reason, ASAGIRI_RESULT_UNSUPPORTED);
}

constexpr std::string_view kPresentPrefix = "present:";

bool parse_present_name(std::string_view name, asagiri_objects::Identity& texture) {
    constexpr size_t kAddressDigits = 16;
    constexpr size_t kGenerationDigits = 8;
    name.remove_prefix(kPresentPrefix.size());
    if (name.size() != kAddressDigits + 1 + kGenerationDigits || name[kAddressDigits] != ':') { return false; }
    auto parse = [](std::string_view digits, uint64_t& value) {
        if (digits.find_first_not_of("0123456789abcdef") != std::string_view::npos) { return false; }
        return std::from_chars(digits.data(), digits.data() + digits.size(), value, 16).ec == std::errc{} && value;
    };
    texture.kind = ASAGIRI_OBJECT_TEXTURE;
    return parse(name.substr(0, kAddressDigits), texture.address) &&
           parse(name.substr(kAddressDigits + 1), texture.generation);
}

const char* capture_present(asagiri* instance, Snapshot& snapshot, TargetSnapshot& target) {
    if (target.name == ASAGIRI_TARGET_PRESENT) { target.texture = snapshot.batch->bound_present_id; }
    else if (!parse_present_name(target.name, target.texture)) { return "invalid present texture identity"; }
    if (!snapshot.is_frame_last || snapshot.signal_semaphores.empty() || !snapshot.signal_semaphores.front() ||
        target.exit_layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
        return "present requires a final submission, signal semaphore and transfer source layout";
    }
    // A target-only present may reference an image written by an earlier flush.
    const asagiri_objects::Payload* payload = nullptr;
    if (const char* reason = instance->objects.pin(target.texture, instance->callbacks, instance->user_data,
                                                    snapshot.batch->objects, &payload,
                                                    snapshot.batch->bypass_pin(target.texture.kind))) { return reason; }
    snapshot.batch->mark_layout_mutated(std::get<asagiri_texture_desc>(*payload).address);
    return nullptr;
}

asagiri_result prepare_submission(asagiri* instance, const asagiri_submission& submission, Snapshot& snapshot,
                                  asagiri_res::QueueState& candidate, const char** out_reason) {
    ProfileTimer timer_total(instance->profile.get(), &Profile::prep_total);
    instance->backend.begin_prepare(*snapshot.batch);
    snapshot.batch->w24_cb2 = instance->w24.cb2;
    snapshot.batch->w24_writes = instance->w24.writes;
    candidate.counters.batch_now_ns = 0;
    snapshot.sync_token = submission.sync_token;
    snapshot.frame_number = submission.frame_number;
    snapshot.is_frame_last = submission.is_frame_last;
    snapshot.completion_fence = submission.completion_fence;
    copy_host_overrides(submission, snapshot.batch->host_overrides);

    auto& stream = snapshot.stream;
    {
        std::lock_guard lock(instance->stream_pool_mutex);
        if (instance->pooled) { stream = std::move(instance->stream_pool[--instance->pooled]); }
    }
    auto* diag = snapshot.batch->decode_diag.get();
    if (diag) { diag->reserve_growth += stream.lists.capacity() < submission.command_list_count; }
    stream.lists.reserve(submission.command_list_count);
    size_t total_bytes = 0;
    for (uint32_t i = 0; i < submission.command_list_count; ++i) {
        total_bytes += std::min(submission.command_lists[i].length, SIZE_MAX - total_bytes);
    }
    auto* reallocs = instance->profile ? &snapshot.batch->prof_decode_reallocs : nullptr;
    if (diag) {
        uint64_t growth = 0;
        stream.reserve_bytes(total_bytes, &growth, instance->w24.tex_run);
        diag->reserve_growth += growth;
        if (reallocs) { *reallocs += growth; }
    } else {
        stream.reserve_bytes(total_bytes, reallocs, instance->w24.tex_run);
    }
    std::string error;
    for (uint32_t i = 0; i < submission.command_list_count; ++i) {
        const asagiri_command_list& source = submission.command_lists[i];
        {
            asagiri_res::BatchTimer timer(instance->profile != nullptr, snapshot.batch->prof_decode_ticks);
            const auto* data = static_cast<const uint8_t*>(source.data);
            const bool ok = diag
                ? asagiri_op::append_counted(data, source.length, stream, error, reallocs, instance->w24.tex_run, *diag)
                : instance->decode_small
                ? asagiri_op::append_small(data, source.length, stream, error, reallocs, instance->w24.tex_run)
                : asagiri_op::decode_command_stream_append(data, source.length, stream, error, reallocs,
                                                            asagiri_op::ProgramDecode::Submission, instance->w24.tex_run);
            if (diag) {
                timer.finish();
                instance->decode->probe.observe(*diag, data, source.length, source.version, instance->w24.tex_run, ok);
            }
            if (!ok) {
                if (stream.status == asagiri_op::DecodeResultCode::OutOfMemory) {
                    return reject_submission(instance, kSubmissionOutOfMemory, out_reason, ASAGIRI_RESULT_OUT_OF_MEMORY);
                }
                return reject_list(instance, i, error, out_reason);
            }
        }
#ifdef ASAGIRI_TEST_PUBLICATION
        instance->test_last_texture_run_count = stream.texture_runs.size();
#endif
        if (const auto* op = instance->backend.prepare_stream(*snapshot.batch, candidate, stream,
                                                              stream.lists.back(), error)) {
            if (op->code == asagiri_op::kNvnOpSetTexturePool || op->code == asagiri_op::kNvnOpSetSamplerPool) {
                const char* pool_reason = op->code == asagiri_op::kNvnOpSetTexturePool
                                              ? kSubmissionTexturePoolMissing
                                              : kSubmissionSamplerPoolMissing;
                if (submission.command_list_count > 1) {
                    return reject_list(instance, i, "offset " + std::to_string(op->offset) + ": " +
                                       asagiri_op::op_code_name(op->code) + " (code " +
                                       std::to_string(op->code) + "): " + pool_reason, out_reason);
                }
                if (out_reason != nullptr) { *out_reason = pool_reason; }
                if (instance->callbacks.log != nullptr) {
                    instance->callbacks.log(instance->user_data, ASAGIRI_LOG_WARNING, pool_reason);
                }
                return ASAGIRI_RESULT_UNSUPPORTED;
            }
            const std::string location = "offset " + std::to_string(op->offset) + ": " +
                                         asagiri_op::op_code_name(op->code) + " (code " +
                                         std::to_string(op->code) + "): ";
            return reject_list(instance, i, location + error, out_reason);
        }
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
        if (copy.name.starts_with(kPresentPrefix) ||
            (copy.name == ASAGIRI_TARGET_PRESENT && snapshot.is_frame_last && snapshot.batch->bound_present_id.address)) {
            if (!snapshot.batch->present.empty() ||
                (copy.name.starts_with(kPresentPrefix) && submission.target_count != 1)) {
                return reject_submission(instance, "present must be the only target", out_reason,
                                         ASAGIRI_RESULT_UNSUPPORTED);
            }
            if (const char* error = capture_present(instance, snapshot, copy)) {
                return reject_submission(instance, error, out_reason, ASAGIRI_RESULT_UNSUPPORTED);
            }
            error.clear();
            if (!instance->backend.prepare_upload(*snapshot.batch, copy.texture, snapshot.batch->display_upload, error) ||
                !instance->backend.validate_present(*snapshot.batch, copy.texture, error)) {
                return reject_list(instance, submission.command_list_count, "present: " + error, out_reason);
            }
            snapshot.batch->present.push_back({copy.name, snapshot.signal_semaphores.front(), copy.texture, {}});
            if (snapshot.stream.lists.empty()) {
                snapshot.stream.lists.emplace_back();
            }
        }
        snapshot.targets.push_back(std::move(copy));
    }
    auto& batch = *snapshot.batch;
    if (!instance->backend.buffers.finalize_stage(batch.plan, batch.error)) {
        return reject_list(instance, submission.command_list_count, batch.error, out_reason);
    }
    return ASAGIRI_RESULT_OK;
}

// Only the recorder touches the pools. Completion hands back a bit after the
// fence and submission_done, before releasing the corresponding capacity.
bool record_snapshot(asagiri* instance, Snapshot& snapshot) {
    auto& batch = *snapshot.batch;
    auto& backend = instance->backend;
    backend.import_target_layouts();
    backend.apply_invalidations(batch);
    if (snapshot.stream.lists.empty() && batch.present.empty()) { return true; }
    {
        std::lock_guard lock(instance->retire_mutex);
        instance->free_slots |= std::exchange(instance->retire_slots, 0u);
    }
    const unsigned id = std::countr_zero(instance->free_slots);
    if (id >= kSubmissionSlotCount) { std::terminate(); }
    auto& slot = instance->slots[id];
    auto& vk = instance->loader;
    const auto device = instance->device;
    auto check = [&](VkResult result, const char* name) {
        if (result == VK_SUCCESS) { return true; }
        log_vulkan_error(instance, name, result);
        return false;
    };
    if (!slot.pool) {
        VkCommandPoolCreateInfo pool{};
        pool.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pool.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
        pool.queueFamilyIndex = instance->queue_family_index;
        if (!check(vk.createCommandPool(device, &pool, nullptr, &slot.pool),
                   "asagiri thread: vkCreateCommandPool failed")) { return false; }
        VkCommandBufferAllocateInfo alloc{};
        alloc.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        alloc.commandPool = slot.pool;
        alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        alloc.commandBufferCount = 1;
        if (!check(vk.allocateCommandBuffers(device, &alloc, &slot.primary),
                   "asagiri thread: vkAllocateCommandBuffers failed")) { return false; }
    } else {
        if (!check(vk.resetCommandPool(device, slot.pool, 0), "asagiri thread: vkResetCommandPool failed")) {
            return false;
        }
        bool invalidated;
        if (!slot.descriptors.reset(vk, device, instance->backend.resource_destroy_gen(), &invalidated)) {
            batch.error = "vkResetDescriptorPool failed";
            return false;
        }
        // A state-only submission can skip Backend::begin. Keep the invalidation pending.
        slot.stage_sets.pending_reset |= invalidated;
    }
    snapshot.slot_id = id;
    slot.stage_sets.slot_bit = 1u << id;
    batch.slot_stage_sets = &slot.stage_sets;
    batch.arena = &slot.descriptors;
    slot.scratch.reset();
    batch.scratch = &slot.scratch;
    const auto cb = slot.primary;
    VkCommandBufferBeginInfo begin{};
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (!check(vk.beginCommandBuffer(cb, &begin), "asagiri thread: vkBeginCommandBuffer failed")) { return false; }
    if (batch.resources() && !backend.begin(batch, cb, batch.error)) { return false; }
    const asagiri_op::DecodedListRange all{0, uint32_t(snapshot.stream.ops.size())};
    if (!backend.record(batch, cb, batch.initial, snapshot.stream, all, batch.error) ||
        !backend.preserve_feedback(batch, cb, batch.error) ||
        (!batch.present.empty() && !backend.display(batch, cb, batch.error))) { return false; }
    backend.refresh_targets(batch);
    for (const auto& target : snapshot.targets) {
        if (!target.texture.address && !backend.record_target_layout(cb, target.name, target.exit_layout)) {
            batch.error = "failed to record target layout";
            return false;
        }
    }
    if (!check(vk.endCommandBuffer(cb), "asagiri thread: vkEndCommandBuffer failed")) { return false; }
    if (!snapshot.writes.empty()) {
        asagiri_res::Buffer last_owner;
        for (auto& w : snapshot.writes) {
            if (!last_owner || w.address < last_owner->start || w.address + w.length > last_owner->end) {
                last_owner = backend.buffers.resolve({w.address, w.length});
                if (!last_owner) { batch.error = "missing output buffer"; return false; }
            }
            w.device_buffer = from_vulkan_handle(last_owner->buffer);
            w.device_offset = w.address - last_owner->start;
            w.owner = last_owner;
        }
        std::lock_guard lock(instance->range_mutex);
        for (const auto& w : snapshot.writes) { instance->range_table.patch_device_binding(w); }
    }
    instance->free_slots &= ~(1u << id);
    snapshot.command_buffer = from_vulkan_handle(cb);
    return true;
}

void asagiri_thread_main(asagiri* instance) {
    for (;;) {
        Snapshot snapshot;
        {
            std::unique_lock<std::mutex> lock(instance->submit_mutex);
            instance->submit_cv.wait(lock, [instance] {
                return instance->closing.load(std::memory_order_acquire) || !instance->submit_ring.empty();
            });
            if (instance->submit_ring.empty()) { return; }
            snapshot = std::move(instance->submit_ring.front());
            instance->submit_ring.pop_front();
        }
        instance->submit_cv.notify_all();
        auto& batch = *snapshot.batch;
        bool recorded = false;
        if (!instance->sticky_device_error.load(std::memory_order_acquire)) {
            try {
                ProfileTimer timer(instance->profile.get(), &Profile::record);
                recorded = record_snapshot(instance, snapshot);
            } catch (const std::bad_alloc&) {
                log_vulkan_error(instance, "asagiri thread: recording failed", VK_ERROR_OUT_OF_HOST_MEMORY);
            }
            if (batch.resources()) { instance->backend.finish(batch, recorded); }
            if (!recorded && snapshot.slot_id != kNoSlot) {
                // The failed recording never reached the GPU. Discard it here.
                auto& slot = instance->slots[snapshot.slot_id];
                instance->loader.resetCommandPool(instance->device, slot.pool, 0);
                slot.descriptors.reset(instance->loader, instance->device, instance->backend.resource_destroy_gen());
                slot.stage_sets.reset(0, 0, 0);
                snapshot.slot_id = kNoSlot;
            }
            if (!recorded && !batch.error.empty()) {
                instance->callbacks.log(instance->user_data, ASAGIRI_LOG_ERROR, batch.error.c_str());
            }
        }
        auto& stream = snapshot.stream;
        const auto bytes = stream.ops.capacity() * sizeof(asagiri_op::CompactOp) +
                           stream.binds.capacity() * sizeof(asagiri_op::CompactBufferBind) +
                           stream.texture_runs.capacity() * sizeof(asagiri_op::CompactTextureBind) +
                           stream.arena.capacity() * sizeof(uint64_t) +
                           stream.lists.capacity() * sizeof(asagiri_op::DecodedListRange);
        stream.clear();
        if (bytes <= 16 * 1024 * 1024) {
            std::lock_guard lock(instance->stream_pool_mutex);
            if (instance->pooled < kSnapshotQueueBound) {
                instance->stream_pool[instance->pooled++] = std::move(stream);
            }
        }
        if (recorded) {
            instance->backend.refresh_targets(batch);
            for (const auto& target : snapshot.targets) {
                if (!target.texture.address) { instance->backend.apply_target_layout(target.name, target.exit_layout); }
            }
            if (snapshot.command_buffer) { instance->backend.publish(batch); }
        }
        if (!recorded && batch.plan.shadow) { ++batch.plan.shadow->lost; }
        // An empty handoff still signals the engine fence on a recording failure.
        instance->callbacks.command_buffers_ready(instance->user_data, snapshot.sync_token,
            snapshot.command_buffer ? &snapshot.command_buffer : nullptr, snapshot.command_buffer ? 1 : 0);
        {
            std::lock_guard lock(instance->range_mutex);
            if (!recorded) { instance->sticky_device_error.store(true, std::memory_order_release); }
            instance->recorded_serial = batch.plan.serial;
            instance->record_done_cv.notify_all();
        }
        {
            std::lock_guard lock(instance->record_mutex);
            instance->record_ring.push_back_noexcept(std::move(snapshot));
        }
        instance->record_cv.notify_one();
    }
}

void completion_thread_main(asagiri* instance) {
    asagiri_res::StageWindow window;
    asagiri_res::BufferCalibration calibration;
    if (instance->buffer_window) { calibration.start = asagiri_res::BufferClock::read(); }
    auto flush_buffer = [&] {
        asagiri_res::BufferWindow completed;
        {
            std::lock_guard lock(instance->record_mutex);
            std::swap(completed, *instance->buffer_window);
        }
        completed.report(calibration, instance->callbacks.log, instance->user_data);
    };
    auto flush_decode = [&] {
        if (!instance->decode) { return; }
        auto& window = instance->decode->completed;
        {
            std::lock_guard lock(instance->record_mutex);
            auto& rejected = instance->decode->rejected;
            window.totals.add(rejected.totals);
            window.batches += rejected.batches;
            window.rejected += rejected.rejected;
            window.mismatches += rejected.mismatches;
            rejected = {};
        }
        window.flush(instance->callbacks.log, instance->user_data);
    };
    asagiri_objects::ViewWindow view_window;
    asagiri_objects::PinWindow pins;
    auto flush_pins = [&] {
        if (!instance->rejected_pins) { return; }
        asagiri_objects::PinWindow rejected;
        {
            std::lock_guard lock(instance->record_mutex);
            std::swap(rejected, *instance->rejected_pins);
        }
        if (instance->pin_epochs) { instance->objects.flush_mutations(instance->callbacks.log, instance->user_data); }
        pins.flush(instance->callbacks.log, instance->user_data);
        rejected.flush(instance->callbacks.log, instance->user_data, true);
    };
    for (;;) {
        Snapshot snapshot;
        {
            std::unique_lock<std::mutex> lock(instance->record_mutex);
            auto rejected_full = [instance] {
                return (instance->rejected_pins && instance->rejected_pins->batches >= 65536) ||
                       (instance->decode && instance->decode->rejected.batches >= 65536) ||
                       (instance->buffer_window && instance->buffer_window->stage.batches >= 65536);
            };
            instance->record_cv.wait(lock, [&] {
                return instance->closing.load(std::memory_order_acquire) || !instance->record_ring.empty() ||
                       rejected_full();
            });
            if (instance->buffer_window && instance->buffer_window->stage.batches >= 65536) {
                lock.unlock();
                flush_buffer();
                continue;
            }
            if (instance->decode && instance->decode->rejected.batches >= 65536) {
                lock.unlock();
                flush_decode();
                continue;
            }
            if (rejected_full()) {
                asagiri_objects::PinWindow rejected;
                std::swap(rejected, *instance->rejected_pins);
                lock.unlock();
                if (instance->pin_epochs) {
                    instance->objects.flush_mutations(instance->callbacks.log, instance->user_data);
                }
                rejected.flush(instance->callbacks.log, instance->user_data, true);
                continue;
            }
            if (instance->record_ring.empty()) { break; }
            snapshot = std::move(instance->record_ring.front());
            instance->record_ring.pop_front();
        }
        const VkFence fence = to_vulkan_handle<VkFence>(snapshot.completion_fence);
        const VkResult wait_result = instance->loader.waitForFences(instance->device, 1, &fence, VK_TRUE, UINT64_MAX);
        const auto completed_serial = snapshot.batch->plan.serial;
        if (wait_result != VK_SUCCESS) {
            log_vulkan_error(instance, "completion thread: vkWaitForFences failed", wait_result);
        }
        {
            // submission_done lets the engine immediately reset or destroy this fence.
            std::unique_lock<std::mutex> lock(instance->range_mutex);
            instance->range_table.clear_writer_fence(snapshot.sync_token, completed_serial);
            instance->range_fence_cv.wait(lock, [instance] { return instance->range_fence_waiters == 0; });
        }
        instance->backend.staging.reclaim(completed_serial, wait_result == VK_SUCCESS);
        instance->callbacks.submission_done(instance->user_data, snapshot.sync_token);
        if (snapshot.batch->decode_diag) {
            auto& window = instance->decode->completed;
            window.add(*snapshot.batch->decode_diag, snapshot.is_frame_last == 1, false);
            if (window.frames >= 600 || window.batches >= 65536) { flush_decode(); }
        }
        if (const auto& view = snapshot.batch->objects.view) {
            view_window.add(view->counts, snapshot.is_frame_last == 1);
            if (view_window.frames >= 600 || view_window.batches >= 65536) {
                instance->objects.flush_views(view_window, instance->callbacks.log, instance->user_data);
            }
        }
        if (snapshot.batch->pin_diag) {
            if (instance->pin_epochs) {
                instance->objects.retire_epochs(*snapshot.batch->pin_diag, wait_result == VK_SUCCESS);
            }
            pins.add(*snapshot.batch->pin_diag, snapshot.is_frame_last == 1);
            if (pins.frames >= 600 || pins.batches >= 65536) { flush_pins(); }
        }
        if (const auto& plan = snapshot.batch->plan; plan.shadow) {
            bool full;
            {
                std::lock_guard lock(instance->record_mutex);
                auto& w = *instance->buffer_window;
                w.add(plan, snapshot.is_frame_last == 1, snapshot.frame_number, wait_result != VK_SUCCESS);
                full = w.stage.frames >= 600 || w.stage.batches >= 65536;
            }
            if (full) { flush_buffer(); }
        } else if (plan.diag) {
            window.add(asagiri_res::stage_totals(plan), snapshot.is_frame_last == 1);
            if (window.frames >= 600 || window.batches >= 65536) {
                window.flush(instance->callbacks.log, instance->user_data);
            }
        }
        const bool pooled = snapshot.slot_id != kNoSlot;
        // An unconfirmed command buffer must keep every resource it references.
        if (pooled && wait_result != VK_SUCCESS) {
            instance->slots[snapshot.slot_id].abandoned = std::move(snapshot.batch);
        }
        if (wait_result == VK_SUCCESS) { instance->release_batch(std::move(snapshot.batch)); }
        else { snapshot.batch.reset(); }
        if (pooled && wait_result == VK_SUCCESS) {
            std::lock_guard lock(instance->retire_mutex);
            instance->retire_slots |= 1u << snapshot.slot_id;
        }
        // A frame callback can release the next producer immediately. Make the
        // completed slot visible first, even if the callback wakes another core.
        if (instance->profile) {
            instance->profile->complete(snapshot.is_frame_last == 1, Profile::Clock::now(),
                                        instance->callbacks.log, instance->user_data);
        }
        if (snapshot.is_frame_last == 1) { instance->callbacks.frame_done(instance->user_data, snapshot.frame_number); }
        {
            std::lock_guard lock(instance->submit_mutex);
            if (pooled && wait_result != VK_SUCCESS) { ++instance->abandoned_slots; }
            --instance->in_flight;
        }
        instance->submit_cv.notify_all();
    }
    window.flush(instance->callbacks.log, instance->user_data);
    if (instance->pin_view) { instance->objects.flush_views(view_window, instance->callbacks.log, instance->user_data); }
    flush_pins();
    flush_decode();
    if (instance->buffer_window) { flush_buffer(); }
}

} // namespace

// Internal validation and cache access for host tests.
extern "C" const char* asagiri_validate_object_event(const asagiri_object_event* object) {
    return validate_object_event(object);
}

extern "C" const char* asagiri_validate_binding_layout(const void* layout, size_t layout_size) {
    return validate_binding_layout(layout, layout_size);
}

extern "C" const char* asagiri_validate_range(const asagiri_range* range) { return validate_range(range); }

#ifdef ASAGIRI_TEST_PUBLICATION
// submission_done precedes slot retirement. Tests that count warm allocations need the latter.
void asagiri_test_wait_retired(asagiri* instance) {
    std::unique_lock lock(instance->submit_mutex);
    instance->submit_cv.wait(lock, [instance] { return instance->in_flight == 0; });
}

const void* asagiri_test_pooled_batch(asagiri* instance) {
    std::lock_guard lock(instance->batch_pool_mutex);
    if (instance->pooled_batches != 1) { return nullptr; }
    const auto& batch = instance->batch_pool[0];
    if (batch->plan.serial || !batch->images.empty() || !batch->samplers.empty() ||
        !batch->work.empty() || batch->prep_cache.fb_valid || batch->arena) { return nullptr; }
    return batch.get();
}

const asagiri_res::Profile* asagiri_test_profile(asagiri* instance) { return instance->profile.get(); }

const asagiri_res::QueueState& asagiri_test_queue_state(asagiri* instance) { return instance->backend.queue; }

bool asagiri_test_stage_fast(asagiri* instance) { return instance->stage_fast; }
bool asagiri_test_decode_small(asagiri* instance) { return instance->decode_small; }

size_t asagiri_test_last_texture_run_count(asagiri* instance) {
    return instance->test_last_texture_run_count;
}

const asagiri_res::Backend& asagiri_test_backend(asagiri* instance) { return instance->backend; }

const asagiri_res::SlotStageSetCache& asagiri_test_stage_sets(asagiri* instance, unsigned id) {
    return instance->slots.at(id).stage_sets;
}

asagiri_res::BufferCache& asagiri_test_buffers(asagiri* instance) { return instance->backend.buffers; }

bool asagiri_test_has_reader(asagiri* instance) {
    std::lock_guard lock(instance->range_mutex);
    return instance->readers != 0 || (instance->mapping_readers.load() & ~kMappingsClosed);
}
#endif

VulkanLoader& asagiri_test_loader(asagiri* instance) { return instance->loader; }

VkViewport asagiri_test_viewport(asagiri* instance) {
    return asagiri_vk::upper_left_viewport(instance->backend.queue.state.viewports[0]);
}

asagiri_objects::Cache& asagiri_test_object_cache(asagiri* instance) { return instance->objects; }

// Internal range table entry points used by host tests.
extern "C" asagiri_result asagiri_test_range_mark_gpu_written(asagiri* instance, uint64_t address, uint64_t length,
                                                             uint64_t writer_sync_token,
                                                             asagiri_vulkan_handle writer_fence,
                                                             asagiri_vulkan_handle device_buffer,
                                                             uint64_t device_offset) {
    if (instance == nullptr) { return ASAGIRI_RESULT_INVALID_ARGUMENT; }
    if (length == 0 || address > UINT64_MAX - length) { return ASAGIRI_RESULT_INVALID_ARGUMENT; }
    try {
        std::lock_guard<std::mutex> lock(instance->range_mutex);
        instance->range_table.mark_gpu_written(address, length, writer_sync_token, writer_fence, device_buffer,
                                               device_offset);
    } catch (const std::bad_alloc&) {
        return ASAGIRI_RESULT_OUT_OF_MEMORY;
    }
    return ASAGIRI_RESULT_OK;
}

extern "C" size_t asagiri_test_range_count(asagiri* instance) {
    if (instance == nullptr) { return 0; }
    std::lock_guard<std::mutex> lock(instance->range_mutex);
    try { return instance->range_table.entries().size(); }
    catch (const std::bad_alloc&) { return 0; }
}

extern "C" bool asagiri_test_range_get(asagiri* instance, size_t index, uint64_t* start, uint64_t* end,
                                       uint32_t* state, uint64_t* writer_sync_token,
                                       asagiri_vulkan_handle* writer_fence, asagiri_vulkan_handle* device_buffer,
                                       uint64_t* device_offset) {
    if (instance == nullptr || start == nullptr || end == nullptr || state == nullptr ||
        writer_sync_token == nullptr || writer_fence == nullptr || device_buffer == nullptr ||
        device_offset == nullptr) {
        return false;
    }
    std::lock_guard<std::mutex> lock(instance->range_mutex);
    std::span<const RangeEntry> entries;
    try { entries = instance->range_table.entries(); }
    catch (const std::bad_alloc&) { return false; }
    if (index >= entries.size()) { return false; }
    const auto& entry = entries[index];
    *start = entry.start;
    *end = entry.end;
    *state = static_cast<uint32_t>(entry.state);
    *writer_sync_token = entry.writer_sync_token;
    *writer_fence = entry.writer_fence;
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
    if (!callbacks_ok || info->callbacks.memory_find == nullptr || !info->callbacks.memory_find_run ||
        info->callbacks.object_find == nullptr ||
        info->callbacks.shader_get == nullptr || info->callbacks.submission_done == nullptr ||
        info->callbacks.frame_done == nullptr || info->callbacks.effect_point == nullptr ||
        info->callbacks.log == nullptr || info->callbacks.command_buffers_ready == nullptr ||
        info->callbacks.submit_readback == nullptr || info->callbacks.range_gpu_written == nullptr) {
        log_refusal(&info->callbacks, info->user_data, callbacks_ok, kCreateInvalidArgument);
        return ASAGIRI_RESULT_INVALID_ARGUMENT;
    }
    if (info->host_memory_type_index >= VK_MAX_MEMORY_TYPES || info->device_memory_type_index >= VK_MAX_MEMORY_TYPES ||
        info->host_memory_coherent > 1u) {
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

    try {
        const auto* direct = std::getenv("ASAGIRI_W26_DECODE_DIAG");
        const auto* alias = std::getenv("SNX_ARCEUS_ASAGIRI_W26_DECODE_DIAG");
        const auto valid = [](const char* value) {
            return !value || !std::strcmp(value, "0") || !std::strcmp(value, "1");
        };
        if (!valid(direct) || !valid(alias) || (direct && alias && std::strcmp(direct, alias))) {
            if (instance->callbacks.log) {
                instance->callbacks.log(instance->user_data, ASAGIRI_LOG_WARNING,
                                        "Invalid or conflicting ASAGIRI_W26_DECODE_DIAG settings, disabled");
            }
        } else if (Profile::enabled(direct) || Profile::enabled(alias)) {
            instance->decode = std::make_unique<DecodeStudy>();
        }
        const auto* pins = std::getenv("ASAGIRI_W26_PIN_CACHE");
        const auto* pins_alias = std::getenv("SNX_ARCEUS_ASAGIRI_W26_PIN_CACHE");
        if (!valid(pins) || !valid(pins_alias) || (pins && pins_alias && std::strcmp(pins, pins_alias))) {
            if (instance->callbacks.log) {
                instance->callbacks.log(instance->user_data, ASAGIRI_LOG_WARNING,
                                        "Invalid or conflicting ASAGIRI_W26_PIN_CACHE settings, disabled");
            }
        } else {
            instance->wide_pins = Profile::enabled(pins) || Profile::enabled(pins_alias);
        }
        if (Profile::enabled(std::getenv("ASAGIRI_W26_PIN_DIAG")) ||
            Profile::enabled(std::getenv("SNX_ARCEUS_ASAGIRI_W26_PIN_DIAG"))) {
            instance->rejected_pins = std::make_unique<asagiri_objects::PinWindow>();
        }
        instance->stage_diag = Profile::enabled(std::getenv("ASAGIRI_W26_STAGE_DIAG")) ||
                               Profile::enabled(std::getenv("SNX_ARCEUS_ASAGIRI_W26_STAGE_DIAG"));
        if (Profile::enabled_from_env()) { instance->profile = std::make_unique<Profile>(); }
        instance->w24.cb2 = Profile::strict_switch("ASAGIRI_W24_CB2");
        instance->w24.writes = Profile::strict_switch("ASAGIRI_W24_WRITES");
        instance->w24.tex_run = Profile::strict_switch("ASAGIRI_W24_TEX_RUN");
        instance->w24.pipe = Profile::strict_switch("ASAGIRI_W24_PIPE");
        instance->w24.diag = Profile::strict_switch("ASAGIRI_W24_DIAG") && instance->profile != nullptr;
        auto inactive = [](const char* key) {
            auto* value = std::getenv(key);
            return !value || !std::strcmp(value, "0");
        };
        const auto* shadow = std::getenv("ASAGIRI_W26_BUFFER_SHADOW");
        const auto* shadow_alias = std::getenv("SNX_ARCEUS_ASAGIRI_W26_BUFFER_SHADOW");
        if ((shadow && std::strcmp(shadow, "0")) || (shadow_alias && std::strcmp(shadow_alias, "0"))) {
            auto pair_ok = [&](const char* a, const char* b) {
                return valid(a) && valid(b) && (!a || !b || !std::strcmp(a, b));
            };
            if (pair_ok(shadow, shadow_alias) && instance->stage_diag &&
                pair_ok(std::getenv("ASAGIRI_W26_STAGE_DIAG"), std::getenv("SNX_ARCEUS_ASAGIRI_W26_STAGE_DIAG")) &&
                !instance->profile && inactive("ASAGIRI_W24_DIAG") && inactive("SNX_ARCEUS_ASAGIRI_W24_DIAG") &&
                inactive("ASAGIRI_W26_PIN_DIAG") && inactive("SNX_ARCEUS_ASAGIRI_W26_PIN_DIAG") &&
                inactive("ASAGIRI_W26_DECODE_DIAG") && inactive("SNX_ARCEUS_ASAGIRI_W26_DECODE_DIAG") &&
                inactive("ASAGIRI_W26_PAGE_INDEX") && inactive("SNX_ARCEUS_ASAGIRI_W26_PAGE_INDEX") &&
                inactive("ASAGIRI_W26_WRITE_MASK") && inactive("SNX_ARCEUS_ASAGIRI_W26_WRITE_MASK") &&
                inactive("ASAGIRI_W26_FINISH_RUN") && inactive("SNX_ARCEUS_ASAGIRI_W26_FINISH_RUN")) {
                instance->buffer_window = std::make_unique<asagiri_res::BufferWindow>();
            } else if (instance->callbacks.log) {
                instance->callbacks.log(instance->user_data, ASAGIRI_LOG_WARNING,
                    "ASAGIRI_W26_BUFFER_SHADOW disabled. Require literal 1 and standalone W26_STAGE_DIAG=1");
            }
        }
        const auto* small = std::getenv("ASAGIRI_W26_DECODE_SMALL");
        const auto* small_alias = std::getenv("SNX_ARCEUS_ASAGIRI_W26_DECODE_SMALL");
        if ((small && std::strcmp(small, "0")) || (small_alias && std::strcmp(small_alias, "0"))) {
            if (valid(small) && valid(small_alias) && (!small || !small_alias || !std::strcmp(small, small_alias)) &&
                !instance->decode && !instance->stage_diag && !instance->rejected_pins && !instance->wide_pins &&
                inactive("ASAGIRI_W24_DIAG") && inactive("SNX_ARCEUS_ASAGIRI_W24_DIAG") &&
                inactive("ASAGIRI_W26_BUFFER_SHADOW") && inactive("SNX_ARCEUS_ASAGIRI_W26_BUFFER_SHADOW") &&
                inactive("ASAGIRI_W26_PAGE_INDEX") && inactive("SNX_ARCEUS_ASAGIRI_W26_PAGE_INDEX") &&
                inactive("ASAGIRI_W26_WRITE_MASK") && inactive("SNX_ARCEUS_ASAGIRI_W26_WRITE_MASK") &&
                inactive("ASAGIRI_W26_FINISH_RUN") && inactive("SNX_ARCEUS_ASAGIRI_W26_FINISH_RUN")) {
                instance->decode_small = true;
            } else if (instance->callbacks.log) {
                instance->callbacks.log(instance->user_data, ASAGIRI_LOG_WARNING,
                    "ASAGIRI_W26_DECODE_SMALL disabled. Require literal 1 without competing probes or pin cache");
            }
        }
        const auto* fast = std::getenv("ASAGIRI_W26_STAGE_FAST");
        const auto* fast_alias = std::getenv("SNX_ARCEUS_ASAGIRI_W26_STAGE_FAST");
        if ((fast && std::strcmp(fast, "0")) || (fast_alias && std::strcmp(fast_alias, "0"))) {
            if (valid(fast) && valid(fast_alias) && (!fast || !fast_alias || !std::strcmp(fast, fast_alias)) &&
                !instance->decode_small && !instance->decode && !instance->stage_diag && !instance->rejected_pins && !instance->wide_pins &&
                inactive("ASAGIRI_W24_DIAG") && inactive("SNX_ARCEUS_ASAGIRI_W24_DIAG") &&
                inactive("ASAGIRI_W26_BUFFER_SHADOW") && inactive("SNX_ARCEUS_ASAGIRI_W26_BUFFER_SHADOW") &&
                inactive("ASAGIRI_W26_PAGE_INDEX") && inactive("SNX_ARCEUS_ASAGIRI_W26_PAGE_INDEX") &&
                inactive("ASAGIRI_W26_WRITE_MASK") && inactive("SNX_ARCEUS_ASAGIRI_W26_WRITE_MASK") &&
                inactive("ASAGIRI_W26_FINISH_RUN") && inactive("SNX_ARCEUS_ASAGIRI_W26_FINISH_RUN")) {
                instance->stage_fast = true;
            } else if (instance->callbacks.log) {
                instance->callbacks.log(instance->user_data, ASAGIRI_LOG_WARNING,
                    "ASAGIRI_W26_STAGE_FAST disabled. Require literal 1 without competing probes or other W26 experiments");
            }
        }
        const auto* epoch = std::getenv("ASAGIRI_W26_PIN_EPOCH_DIAG");
        const auto* epoch_alias = std::getenv("SNX_ARCEUS_ASAGIRI_W26_PIN_EPOCH_DIAG");
        if ((epoch && std::strcmp(epoch, "0")) || (epoch_alias && std::strcmp(epoch_alias, "0"))) {
            if (valid(epoch) && valid(epoch_alias) && (!epoch || !epoch_alias || !std::strcmp(epoch, epoch_alias)) &&
                !instance->stage_fast && !instance->decode_small && !instance->decode && !instance->stage_diag &&
                !instance->rejected_pins && !instance->wide_pins && !instance->profile &&
                inactive("ASAGIRI_W24_DIAG") && inactive("SNX_ARCEUS_ASAGIRI_W24_DIAG") &&
                inactive("ASAGIRI_W26_BUFFER_SHADOW") && inactive("SNX_ARCEUS_ASAGIRI_W26_BUFFER_SHADOW")) {
                std::unique_ptr<asagiri_objects::PinWindow> rejected(new (std::nothrow) asagiri_objects::PinWindow);
                if (rejected && instance->objects.enable_epochs()) {
                    instance->pin_epochs = true;
                    instance->rejected_pins = std::move(rejected);
                }
            }
            if (!instance->pin_epochs && instance->callbacks.log) {
                instance->callbacks.log(instance->user_data, ASAGIRI_LOG_WARNING,
                    "ASAGIRI_W26_PIN_EPOCH_DIAG disabled. Require standalone literal 1 and diagnostic storage");
            }
        }
        const auto* view = std::getenv("ASAGIRI_W26_PIN_VIEW");
        const auto* view_alias = std::getenv("SNX_ARCEUS_ASAGIRI_W26_PIN_VIEW");
        if (view || view_alias) {
            bool isolated = valid(view) && valid(view_alias) && (!view || !view_alias || !std::strcmp(view, view_alias));
            for (const auto* key : {"ASAGIRI_PROFILE", "ASAGIRI_W24_DIAG", "ASAGIRI_W24_CB2", "ASAGIRI_W24_WRITES",
                                    "ASAGIRI_W24_TEX_RUN", "ASAGIRI_W24_PIPE", "ASAGIRI_W26_STAGE_DIAG",
                                    "ASAGIRI_W26_PIN_DIAG", "ASAGIRI_W26_PIN_EPOCH_DIAG", "ASAGIRI_W26_DECODE_DIAG",
                                    "ASAGIRI_W26_BUFFER_SHADOW", "ASAGIRI_W26_PIN_CACHE", "ASAGIRI_W26_DECODE_SMALL",
                                    "ASAGIRI_W26_STAGE_FAST", "ASAGIRI_W26_INTERVALS", "ASAGIRI_W26_PAGE_INDEX",
                                    "ASAGIRI_W26_WRITE_MASK", "ASAGIRI_W26_FINISH_RUN", "ASAGIRI_W26_PUBLISH_PROBE",
                                    "ASAGIRI_W26_WATCH_SORT", "ASAGIRI_W26_SERIAL_LEAF", "ASAGIRI_W26_BRIDGE_DIAG",
                                    "ASAGIRI_W26_SCRATCH_KEEP", "ASAGIRI_W26_PENDING_RADIX"}) {
                char alias_key[96];
                std::snprintf(alias_key, sizeof(alias_key), "SNX_ARCEUS_%s", key);
                isolated = isolated && inactive(key) && inactive(alias_key);
            }
            for (const auto* key : {"SNX_ARCEUS_W24_CV", "SNX_ARCEUS_W25_CV", "SNX_ARCEUS_W25_JOIN",
                                    "SNX_ARCEUS_W25_COUNT", "SNX_ARCEUS_W25_SPARSE", "SNX_ARCEUS_W26_JOIN"}) {
                isolated = isolated && inactive(key);
            }
            if (isolated && (Profile::enabled(view) || Profile::enabled(view_alias))) {
                instance->pin_view = instance->objects.enable_views();
            }
            if (!instance->pin_view && instance->callbacks.log &&
                (!inactive("ASAGIRI_W26_PIN_VIEW") || !inactive("SNX_ARCEUS_ASAGIRI_W26_PIN_VIEW"))) {
                instance->callbacks.log(instance->user_data, ASAGIRI_LOG_WARNING,
                                        "ASAGIRI_W26_PIN_VIEW disabled. Require standalone literal 1 and view storage");
            }
        }
        if (instance->profile) { instance->profile->w24_diag = instance->w24.diag; }
        if (Profile::strict_switch("ASAGIRI_W24_DIAG") && !instance->profile && instance->callbacks.log) {
            instance->callbacks.log(instance->user_data, ASAGIRI_LOG_WARNING,
                                    "ASAGIRI_W24_DIAG requires ASAGIRI_PROFILE=1; diagnostics disabled");
        }
        instance->backend.init(instance->device, instance->loader, *info, instance->objects);
    } catch (const std::bad_alloc&) {
        delete instance;
        return ASAGIRI_RESULT_OUT_OF_MEMORY;
    }
    try {
        instance->asagiri_thread = std::thread(asagiri_thread_main, instance);
        instance->completion_thread = std::thread(completion_thread_main, instance);
    } catch (const std::system_error&) {
        instance->closing.store(true, std::memory_order_release);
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
        std::unique_lock lock(instance->range_mutex);
        instance->mapping_readers.fetch_or(kMappingsClosed, std::memory_order_acq_rel);
        instance->range_fence_cv.wait(lock, [&] {
            return instance->mapping_readers.load(std::memory_order_acquire) == kMappingsClosed;
        });
        instance->stop.store(true, std::memory_order_release);
        instance->record_done_cv.notify_all();
        instance->range_fence_cv.wait(lock, [&] { return instance->readers == 0; });
    }
    {
        std::unique_lock<std::mutex> lock(instance->submit_mutex);
        instance->submit_cv.wait(lock, [instance] { return instance->in_flight == 0; });
        instance->closing.store(true, std::memory_order_release);
        instance->submit_cv.notify_all();
    }
    {
        std::lock_guard<std::mutex> lock(instance->record_mutex);
        instance->record_cv.notify_all();
    }
    if (instance->asagiri_thread.joinable()) { instance->asagiri_thread.join(); }
    if (instance->completion_thread.joinable()) { instance->completion_thread.join(); }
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
    for (auto& slot : instance->slots) {
        if (slot.pool) { instance->loader.destroyCommandPool(instance->device, slot.pool, nullptr); }
        slot.descriptors.destroy(instance->loader, instance->device);
        slot.stage_sets.reset(0, 0, 0);
        slot.abandoned.reset();
    }
    instance->backend.warn_acquired();
    delete instance;
    return ASAGIRI_RESULT_OK;
}

extern "C" asagiri_result asagiri_submission_submit(asagiri* instance, const asagiri_submission* submission,
                                                    const char** out_reason) {
    if (instance == nullptr) {
        return reject_submission(nullptr, kSubmissionInstanceNull, out_reason, ASAGIRI_RESULT_INVALID_ARGUMENT);
    }
    if (out_reason) { *out_reason = nullptr; }
    const char* reason = validate_submission(submission);
    if (reason != nullptr) { return reject_submission(instance, reason, out_reason, ASAGIRI_RESULT_INVALID_ARGUMENT); }
    auto& backend = instance->backend;
    if (instance->sticky_device_error.load(std::memory_order_acquire)) {
        return refuse(instance, "asagiri recording failed", out_reason);
    }
    const auto serial = ++backend.serial;
    struct Rollback {
        asagiri_res::Backend& backend;
        uint64_t serial;
        Profile* profile;
        asagiri_res::Batch& batch;
        asagiri* instance;
        ~Rollback() {
            if (!serial) { return; }
            if (batch.plan.shadow) {
                std::lock_guard lock(instance->record_mutex);
                instance->buffer_window->add(batch.plan, false, 0, true);
                if (instance->buffer_window->stage.batches == 65536) { instance->record_cv.notify_one(); }
            }
            if (batch.decode_diag) {
                std::lock_guard lock(instance->record_mutex);
                auto& rejected = instance->decode->rejected;
                rejected.add(*batch.decode_diag, false, true);
                if (rejected.batches == 65536) { instance->record_cv.notify_one(); }
            }
            if (batch.pin_diag) {
                if (instance->pin_epochs) { instance->objects.seal_epochs(*batch.pin_diag, batch.objects, false); }
                std::lock_guard lock(instance->record_mutex);
                instance->rejected_pins->add(*batch.pin_diag, false);
                if (instance->rejected_pins->batches == 65536) { instance->record_cv.notify_one(); }
            }
            backend.buffers.rollback_padded_ubos(batch.plan);
            backend.rollback_textures(profile);
            backend.staging.discard_submission(serial);
        }
    };
    try {
        Snapshot snapshot;
        auto batch = snapshot.batch = instance->take_batch();
        Rollback rollback{backend, serial, instance->profile.get(), *batch, instance};
        if (instance->pin_view) { instance->objects.begin_view(batch->objects); }
        if (instance->decode && !batch->decode_diag) {
            batch->decode_diag = std::make_unique<asagiri_op::DecodeDiag>();
        }
        if (instance->rejected_pins) {
            if (instance->pin_epochs) {
                if (!batch->pin_diag) { batch->pin_diag.reset(new (std::nothrow) asagiri_objects::PinDiag); }
                if (batch->pin_diag) { instance->objects.begin_epochs(*batch->pin_diag); }
                else { instance->objects.lost_epochs(); }
            } else if (!batch->pin_diag) {
                batch->pin_diag = std::make_unique<asagiri_objects::PinDiag>();
            }
        }
        if (instance->wide_pins && !batch->wide_pins) {
            batch->wide_pins = std::make_unique<asagiri_res::PinCache>();
            if (batch->pin_diag) {
                batch->wide_pins->history = std::make_unique<asagiri_res::PinCache::History>();
            }
        }
        if (instance->stage_diag) { batch->plan.diag.emplace(); }
        if (instance->buffer_window && !batch->plan.shadow) {
            batch->plan.shadow = std::make_unique<asagiri_res::BufferShadow>();
        }
        batch->plan.profile = instance->profile.get();
        batch->plan.stage_fast = instance->stage_fast;
        batch->plan.serial = serial;
        batch->plan.sync_token = submission->sync_token;
        auto& candidate = instance->queue_candidate;
        candidate = backend.queue;
        {
            std::lock_guard lock(instance->range_mutex);
            batch->plan.owned.copy_gpu_written(instance->range_table);
            // Event ADD needs the original writer, which the coverage union deliberately drops.
            const auto& entries = instance->range_table.raw_entries();
            std::erase_if(candidate.counters.events, [&](const auto& event) {
                const auto address = event.first;
                auto it = std::lower_bound(entries.begin(), entries.end(), address,
                                           [](const RangeEntry& e, uint64_t at) { return e.end <= at; });
                return it == entries.end() || it->start != address || it->inline_len != 4 || it->inline_clean_mask ||
                       it->writer_sync_token != event.second.serial ||
                       std::memcmp(it->inline_data.data(), &event.second.value, 4);
            });
        }
        backend.drain_invalidations(*batch);
        struct PrepareDigestGuard {
            asagiri_res::BufferCache& buffers;
            bool active = true;
            explicit PrepareDigestGuard(asagiri_res::BufferCache& cache) : buffers(cache) { buffers.begin_prepare(); }
            ~PrepareDigestGuard() { if (active) { buffers.end_prepare(); } }
        } guard(backend.buffers);
        batch->initial = candidate.state;
        batch->plan.defer_subpages = true;
        const auto result = prepare_submission(instance, *submission, snapshot, candidate, out_reason);
        if (result != ASAGIRI_RESULT_OK) { return result; }
        snapshot.writes.reserve(batch->plan.writes.size());
        for (const auto& w : batch->plan.writes) {
            const auto span = w.span;
            snapshot.writes.push_back({span.address, span.size, snapshot.sync_token, snapshot.completion_fence,
                                       0, 0, {}, serial, w.inline_len, w.inline_immediate, w.inline_data});
        }
        const bool has_draw = std::any_of(snapshot.stream.ops.begin(), snapshot.stream.ops.end(),
                                          [](const auto& op) { return op.code == asagiri_op::kNvnOpDraw; });
        if (has_draw) {
            for (const auto& bind : snapshot.stream.binds) {
                if (bind.kind != kBindKindStorage || bind.size == 0) { continue; }
                const bool already_reported = std::any_of(snapshot.host_ranges.begin(), snapshot.host_ranges.end(),
                    [&](const RangeWrite& write) { return write.address == bind.addr && write.length == bind.size; }) ||
                    std::any_of(snapshot.writes.begin(), snapshot.writes.end(), [&](const RangeWrite& write) {
                        return write.address == bind.addr && write.length == bind.size;
                    });
                if (!already_reported) {
                    snapshot.host_ranges.push_back({bind.addr, bind.size, snapshot.sync_token,
                                                    snapshot.completion_fence, 0, 0, {}, serial, 0, false, {}});
                }
            }
        }
        {
            ProfileTimer flush_timer(instance->profile.get(), &Profile::submit_commit);
            if (!backend.staging.flush_submission(serial, batch->error)) {
                return reject_list(instance, 0, batch->error, out_reason);
            }
        }
        // The sole producer reserves capacity before exposing any pending writer.
        {
            ProfileTimer timer(instance->profile.get(), &Profile::submit_wait);
            std::unique_lock lock(instance->submit_mutex);
            instance->submit_cv.wait(lock, [instance] {
                return instance->abandoned_slots == kSubmissionSlotCount ||
                    (instance->submit_ring.size() < kSnapshotQueueBound &&
                     instance->in_flight + instance->abandoned_slots < kSubmissionSlotCount);
            });
            if (instance->abandoned_slots == kSubmissionSlotCount ||
                instance->sticky_device_error.load(std::memory_order_acquire)) {
                lock.unlock();
                return refuse(instance, "asagiri recording unavailable", out_reason);
            }
        }
        ProfileTimer commit_timer(instance->profile.get(), &Profile::submit_commit);
        // Whole input pages exclude earlier GPU owners. A concurrent guest
        // invalidation either reaches the prepare log or dirties the new entry.
        try {
            backend.buffers.commit_clean_digests(batch->plan);
        } catch (const std::bad_alloc&) {
            // The digest table is optional. Discard any partial insertion.
            backend.buffers.erase_digests(0, UINT64_MAX);
        }
        try {
            std::lock_guard lock(instance->range_mutex);
            if (!snapshot.writes.empty()) { instance->range_table.mark_gpu_written_batch(snapshot.writes); }
            // No readback of an older writer can reseed between publication and erasure.
            backend.buffers.commit_writes(batch->plan);
            backend.buffers.commit_padded_ubos(batch->plan);
            guard.active = false;
        } catch (const std::bad_alloc&) {
            // Range publication failed before changing the table. Uploads
            // will be discarded, so their speculative digests must go too.
            backend.buffers.erase_digests(0, UINT64_MAX);
            throw;
        }
        // Publish host-override ranges while the snapshot still owns them.
        // Moving the snapshot into the submit ring empties its vector.
        for (const auto& w : snapshot.host_ranges) {
            instance->callbacks.range_gpu_written(instance->user_data, w.address, w.length);
        }
        if (instance->profile) {
            batch->flush_profile_ticks();
            instance->profile->uploads.fetch_add(batch->plan.uploads.size() + batch->plan.deferred_uploads.size(),
                                                 std::memory_order_relaxed);
            instance->profile->clean_skip_bytes.fetch_add(batch->plan.clean_skip_bytes, std::memory_order_relaxed);
            instance->profile->clean_fast_bytes.fetch_add(batch->plan.clean_fast_bytes, std::memory_order_relaxed);
            instance->profile->span_hits.fetch_add(batch->plan.span_hits, std::memory_order_relaxed);
        }
        auto newest = instance->newest_submitted_serial.load(std::memory_order_relaxed);
        while (newest < batch->plan.serial &&
               !instance->newest_submitted_serial.compare_exchange_weak(newest, batch->plan.serial,
                                                                        std::memory_order_release,
                                                                        std::memory_order_relaxed)) {}
        if (instance->pin_view) { instance->objects.seal_view(batch->objects); }
        if (instance->pin_epochs && batch->pin_diag) {
            instance->objects.seal_epochs(*batch->pin_diag, batch->objects, true);
        }
        // No allocation or refusal is possible after the range table commits.
        {
            std::lock_guard lock(instance->submit_mutex);
            instance->submit_ring.push_back_noexcept(std::move(snapshot));
            ++instance->in_flight;
        }
        instance->submit_cv.notify_all();
        backend.commit_textures();
        rollback.serial = 0;
        backend.queue = std::move(candidate);
        for (const auto& w : batch->plan.writes) {
            const auto span = w.span;
            instance->callbacks.range_gpu_written(instance->user_data, span.address, span.size);
        }
        instance->release_batch(std::move(batch));
        return ASAGIRI_RESULT_OK;
    } catch (const std::bad_alloc&) {
        return reject_submission(instance, kSubmissionOutOfMemory, out_reason, ASAGIRI_RESULT_OUT_OF_MEMORY);
    }
}

void retire_removed_texture(asagiri* instance, uint64_t address, uint64_t generation) {
    instance->backend.remove_target_texture({ASAGIRI_OBJECT_TEXTURE, address, uint32_t(generation)});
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
    ReaderGuard reader{instance};
    try {
        ReadSnapshot snapshot;
        if (copy.length <= kRangeInlineMaxBytes) {
            if (!reader.begin_mapping()) { return ASAGIRI_RESULT_UNSUPPORTED; }
            auto* profile = instance->profile.get();
            if (profile) { profile->rb_calls.fetch_add(1, std::memory_order_relaxed); }
            uint64_t run = 0;
            auto* host = static_cast<uint8_t*>(instance->callbacks.memory_find_run(
                instance->user_data, copy.address, copy.length, &run));
            if (host && run == copy.length) {
                std::unique_lock lock(instance->range_mutex);
                if (instance->stop.load(std::memory_order_acquire) ||
                    instance->sticky_device_error.load(std::memory_order_acquire)) { return ASAGIRI_RESULT_UNSUPPORTED; }
                const auto written = instance->range_table.query_gpu_written(copy.address, copy.length,
                                                                              snapshot.local, snapshot.overflow);
                if (written.empty()) { return ASAGIRI_RESULT_OK; }
                if (std::all_of(written.begin(), written.end(), is_inline_immediate)) {
                    ProfileTimer timer(profile, &Profile::rb_copy);
                    uint64_t bytes = 0;
                    for (const auto& entry : written) {
                        std::memcpy(host + (entry.start - copy.address), entry.inline_data.data(), entry.inline_len);
                        bytes += entry.inline_len;
                    }
                    instance->range_table.mark_read_back(written);
                    if (profile) {
                        profile->rb_entries.fetch_add(written.size(), std::memory_order_relaxed);
                        profile->rb_bytes.fetch_add(bytes, std::memory_order_relaxed);
                        profile->rb_inline.fetch_add(1, std::memory_order_relaxed);
                    }
                    // lock dies before snapshot, which in turn dies before reader.
                    return ASAGIRI_RESULT_OK;
                }
                lock.unlock();
                snapshot.clear();
            }
        }
        const auto wait = wait_for_range_writers(instance, copy, snapshot, reader);
        if (wait.vk != VK_SUCCESS) {
            log_vulkan_error(instance, "asagiri_range_need_read: vkWaitForFences failed", wait.vk);
        }
        if (wait.result != ASAGIRI_RESULT_OK) { return wait.result; }
        size_t completed = 0;
        std::vector<PendingDigest> seeds;
        const auto error = copy_entries_to_host(instance, snapshot, completed, seeds);
        {
            std::lock_guard lock(instance->range_mutex);
            if (completed) {
                if (error.result == ASAGIRI_RESULT_OK && !seeds.empty()) {
                    instance->backend.buffers.seed_digests(seeds, instance->range_table);
                }
                instance->range_table.mark_read_back(snapshot.entries.first(completed));
            }
            // Destruction may reclaim the device as soon as the last reader leaves.
            snapshot.clear();
            if (error.result == ASAGIRI_RESULT_OK) { reader.leave_locked(); }
        }
        if (error.result != ASAGIRI_RESULT_OK) { log_readback_error(instance, error); }
        return error.result;
    } catch (const std::bad_alloc&) {
        return reject_object_event(instance, kRangeReadCall, kRangeOutOfMemory, ASAGIRI_RESULT_OUT_OF_MEMORY);
    }
}

extern "C" asagiri_result asagiri_range_need_write(asagiri* instance, const asagiri_range* range) {
    asagiri_range copy{};
    const asagiri_result check = validate_range_call(instance, range, kRangeWriteCall, &copy);
    if (check != ASAGIRI_RESULT_OK) { return check; }
    const bool clear_all = copy.address == ASAGIRI_RANGE_ALL_ADDRESS && copy.length == ASAGIRI_RANGE_ALL_LENGTH;
    try {
        std::lock_guard<std::mutex> lock(instance->range_mutex);
        instance->backend.invalidate({copy.address, copy.length});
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
    if (!instance || !target || !header_ok(target->size, target->version, sizeof(*target)) || !target->name) {
        return reject_submission(instance, "invalid target acquire", nullptr, ASAGIRI_RESULT_INVALID_ARGUMENT);
    }
    const char* reason = nullptr;
    const auto result = instance->backend.acquire(*target, reason);
    return reason ? reject_submission(instance, reason, nullptr, result) : result;
}

extern "C" asagiri_result asagiri_target_release(asagiri* instance, const asagiri_target* target) {
    if (!instance || !target || !header_ok(target->size, target->version, sizeof(*target)) || !target->name) {
        return reject_submission(instance, "invalid target release", nullptr, ASAGIRI_RESULT_INVALID_ARGUMENT);
    }
    const char* reason = nullptr;
    const auto result = instance->backend.release(*target, reason);
    return reason ? reject_submission(instance, reason, nullptr, result) : result;
}

extern "C" asagiri_result asagiri_test_target_register(asagiri* instance, const char* name,
                                                       asagiri_vulkan_handle image, asagiri_vulkan_handle semaphore,
                                                       uint32_t layout, uint32_t width, uint32_t height) {
    if (!instance || !name || std::strlen(name) > asagiri_op::kMaxSyntheticNameBytes) {
        return ASAGIRI_RESULT_INVALID_ARGUMENT;
    }
    try {
        instance->backend.register_target({name, image, semaphore, layout, width, height, false, {}});
        return ASAGIRI_RESULT_OK;
    } catch (const std::bad_alloc&) { return ASAGIRI_RESULT_OUT_OF_MEMORY; }
}
