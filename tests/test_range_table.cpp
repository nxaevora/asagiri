// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "asagiri/asagiri.h"
#include "range_table.h"
#include "vulkan_loader.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

extern "C" const char* asagiri_validate_range(const asagiri_range* range);
extern "C" asagiri_result asagiri_test_range_mark_gpu_written(asagiri* instance, uint64_t address, uint64_t length,
                                                             uint64_t writer_sync_token,
                                                             asagiri_vulkan_handle writer_fence);
extern "C" size_t asagiri_test_range_count(asagiri* instance);
extern "C" bool asagiri_test_range_get(asagiri* instance, size_t index, uint64_t* start, uint64_t* end,
                                       uint32_t* state, uint64_t* writer_sync_token,
                                       asagiri_vulkan_handle* writer_fence);

namespace {

constexpr uint64_t kBaseAddress = 0x100000;
constexpr uint64_t kRangeSize = 2048;
constexpr uint64_t kSubOffset = 256;
constexpr uint64_t kSubLength = 256;
constexpr uint64_t kHalfRange = kRangeSize / 2;
constexpr asagiri_vulkan_handle kFenceA = 0x101;
constexpr asagiri_vulkan_handle kFenceB = 0x102;
constexpr asagiri_vulkan_handle kFenceOther = 0x55;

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

struct LoaderRecorder {
    std::mutex mutex;
    std::vector<asagiri_vulkan_handle> waited_fences;
    VkResult wait_result = VK_SUCCESS;
};

LoaderRecorder g_loader_state;

VkResult VKAPI_CALL fake_create_command_pool(VkDevice, const VkCommandPoolCreateInfo*, const VkAllocationCallbacks*,
                                             VkCommandPool* out_pool) {
    if (out_pool != nullptr) { *out_pool = u64_to_handle<VkCommandPool>(1); }
    return VK_SUCCESS;
}

void VKAPI_CALL fake_destroy_command_pool(VkDevice, VkCommandPool, const VkAllocationCallbacks*) {}

VkResult VKAPI_CALL fake_allocate_command_buffers(VkDevice, const VkCommandBufferAllocateInfo*, VkCommandBuffer*) {
    return VK_SUCCESS;
}

void VKAPI_CALL fake_free_command_buffers(VkDevice, VkCommandPool, uint32_t, const VkCommandBuffer*) {}

VkResult VKAPI_CALL fake_begin_command_buffer(VkCommandBuffer, const VkCommandBufferBeginInfo*) {
    return VK_SUCCESS;
}

VkResult VKAPI_CALL fake_end_command_buffer(VkCommandBuffer) { return VK_SUCCESS; }

VkResult VKAPI_CALL fake_wait_for_fences(VkDevice, uint32_t fence_count, const VkFence* fences, VkBool32, uint64_t) {
    std::lock_guard<std::mutex> lock(g_loader_state.mutex);
    if (fences != nullptr) {
        for (uint32_t i = 0; i < fence_count; ++i) {
            g_loader_state.waited_fences.push_back(handle_to_u64(fences[i]));
        }
    }
    return g_loader_state.wait_result;
}

void reset_loader(VkResult wait_result = VK_SUCCESS) {
    std::lock_guard<std::mutex> lock(g_loader_state.mutex);
    g_loader_state.waited_fences.clear();
    g_loader_state.wait_result = wait_result;
}

std::vector<asagiri_vulkan_handle> waited_fences() {
    std::lock_guard<std::mutex> lock(g_loader_state.mutex);
    return g_loader_state.waited_fences;
}

struct MemoryFindCall {
    uint64_t address = 0;
    uint64_t length = 0;
    std::thread::id thread;
};

struct TestState {
    std::mutex mutex;
    int log_count = 0;
    int warning_count = 0;
    int error_count = 0;
    std::string last_message;
    std::vector<MemoryFindCall> finds;
    bool find_null = false;
    std::vector<uint8_t> host_buffer = std::vector<uint8_t>(kRangeSize);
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

bool dummy_object_find(void*, uint64_t, uint64_t, asagiri_object_desc*) { return false; }

asagiri_result dummy_shader_get(void*, uint64_t, uint64_t, uint32_t, asagiri_shader*) {
    return ASAGIRI_RESULT_UNSUPPORTED;
}

void dummy_submission_done(void*, uint64_t) {}

void dummy_frame_done(void*, uint64_t) {}

void dummy_effect_point(void*, const char*, asagiri_vulkan_handle, const asagiri_target*, uint32_t) {}

void dummy_command_buffers_ready(void*, uint64_t, const asagiri_vulkan_handle*, uint32_t) {}

asagiri_result dummy_submit_readback(void*, asagiri_vulkan_handle, asagiri_vulkan_handle) {
    return ASAGIRI_RESULT_OK;
}

void dummy_range_gpu_written(void*, uint64_t, uint64_t) {}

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
    info.callbacks.object_find = dummy_object_find;
    info.callbacks.shader_get = dummy_shader_get;
    info.callbacks.submission_done = dummy_submission_done;
    info.callbacks.frame_done = dummy_frame_done;
    info.callbacks.effect_point = dummy_effect_point;
    info.callbacks.log = on_log;
    info.callbacks.command_buffers_ready = dummy_command_buffers_ready;
    info.callbacks.submit_readback = dummy_submit_readback;
    info.callbacks.range_gpu_written = dummy_range_gpu_written;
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

asagiri* create_instance(TestState& state) {
    reset_loader();
    asagiri_create_info info = make_create_info(&state);
    asagiri* instance = nullptr;
    expect_result("create(valid)", asagiri_create(&info, &instance), ASAGIRI_RESULT_OK);
    expect_true("create(valid) sets instance", instance != nullptr);
    return instance;
}

void expect_fields(const char* what, uint64_t got_start, uint64_t got_end, uint32_t got_state, uint64_t got_token,
                   uint64_t got_fence, uint64_t start, uint64_t end, RangeState state, uint64_t token,
                   uint64_t fence) {
    if (got_start != start || got_end != end || got_state != static_cast<uint32_t>(state) ||
        got_token != token || got_fence != fence) {
        std::fprintf(stderr,
                     "%s: entry [%llu, %llu) state %u token %llu fence %llu differs from [%llu, %llu) state %u "
                     "token %llu fence %llu\n",
                     what, static_cast<unsigned long long>(got_start), static_cast<unsigned long long>(got_end),
                     static_cast<unsigned>(got_state), static_cast<unsigned long long>(got_token),
                     static_cast<unsigned long long>(got_fence), static_cast<unsigned long long>(start),
                     static_cast<unsigned long long>(end), static_cast<unsigned>(state),
                     static_cast<unsigned long long>(token), static_cast<unsigned long long>(fence));
        failures++;
    }
}

void expect_table_entry(const char* what, const RangeEntry& got, uint64_t start, uint64_t end, RangeState state,
                        uint64_t token, asagiri_vulkan_handle fence) {
    expect_fields(what, got.start, got.end, static_cast<uint32_t>(got.state), got.writer_sync_token, got.writer_fence,
                  start, end, state, token, fence);
}

struct EntryView {
    uint64_t start = 0;
    uint64_t end = 0;
    uint32_t state = 0;
    uint64_t writer_sync_token = 0;
    asagiri_vulkan_handle writer_fence = 0;
};

std::vector<EntryView> read_entries(asagiri* instance) {
    std::vector<EntryView> entries;
    const size_t count = asagiri_test_range_count(instance);
    entries.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        EntryView entry;
        if (!asagiri_test_range_get(instance, i, &entry.start, &entry.end, &entry.state, &entry.writer_sync_token,
                                    &entry.writer_fence)) {
            expect_true("range entry get", false);
        }
        entries.push_back(entry);
    }
    return entries;
}

void expect_view_entry(const char* what, const EntryView& got, uint64_t start, uint64_t end, RangeState state,
                       uint64_t token, asagiri_vulkan_handle fence) {
    expect_fields(what, got.start, got.end, got.state, got.writer_sync_token, got.writer_fence, start, end, state,
                  token, fence);
}

void test_interface_contract() {
    expect_true("interface version is 3", ASAGIRI_INTERFACE_VERSION == 3u);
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
    table.mark_gpu_written(kBaseAddress, kRangeSize, 1, kFenceA);
    expect_true("mark_gpu_written makes one entry", table.entries().size() == 1);
    if (table.entries().size() == 1) {
        expect_table_entry("mark_gpu_written entry", table.entries()[0], kBaseAddress, kBaseAddress + kRangeSize,
                           RangeState::GPU_WRITTEN, 1, kFenceA);
    }

    table.invalidate(kBaseAddress + kSubOffset, kSubLength);
    expect_true("invalidate splits into three entries", table.entries().size() == 3);
    if (table.entries().size() == 3) {
        expect_table_entry("split left", table.entries()[0], kBaseAddress, kBaseAddress + kSubOffset,
                           RangeState::GPU_WRITTEN, 1, kFenceA);
        expect_table_entry("split middle", table.entries()[1], kBaseAddress + kSubOffset,
                           kBaseAddress + kSubOffset + kSubLength, RangeState::INVALIDATED, 0, 0);
        expect_table_entry("split right", table.entries()[2], kBaseAddress + kSubOffset + kSubLength,
                           kBaseAddress + kRangeSize, RangeState::GPU_WRITTEN, 1, kFenceA);
    }

    std::vector<RangeEntry> written;
    table.query_gpu_written(kBaseAddress, kRangeSize, written);
    expect_true("query_gpu_written skips invalidated", written.size() == 2);
    if (written.size() == 2) {
        expect_table_entry("query left", written[0], kBaseAddress, kBaseAddress + kSubOffset,
                           RangeState::GPU_WRITTEN, 1, kFenceA);
        expect_table_entry("query right", written[1], kBaseAddress + kSubOffset + kSubLength,
                           kBaseAddress + kRangeSize, RangeState::GPU_WRITTEN, 1, kFenceA);
    }

    table.mark_gpu_written(kBaseAddress + kSubOffset, kSubLength, 1, kFenceA);
    expect_true("adjacent entries merge back", table.entries().size() == 1);
    if (table.entries().size() == 1) {
        expect_table_entry("merged entry", table.entries()[0], kBaseAddress, kBaseAddress + kRangeSize,
                           RangeState::GPU_WRITTEN, 1, kFenceA);
    }

    RangeTable adjacent;
    adjacent.mark_gpu_written(kBaseAddress, kHalfRange, 2, kFenceB);
    adjacent.mark_gpu_written(kBaseAddress + kHalfRange, kHalfRange, 2, kFenceB);
    expect_true("adjacent same metadata merge", adjacent.entries().size() == 1);
    if (adjacent.entries().size() == 1) {
        expect_table_entry("adjacent merged entry", adjacent.entries()[0], kBaseAddress, kBaseAddress + kRangeSize,
                           RangeState::GPU_WRITTEN, 2, kFenceB);
    }

    RangeTable different;
    different.mark_gpu_written(kBaseAddress, kHalfRange, 2, kFenceB);
    different.mark_gpu_written(kBaseAddress + kHalfRange, kHalfRange, 3, kFenceA);
    expect_true("adjacent different metadata stay split", different.entries().size() == 2);
}

void test_range_table_read_back_guard() {
    RangeTable table;
    table.mark_gpu_written(kBaseAddress, kRangeSize, 5, kFenceA);
    table.mark_read_back(kBaseAddress, kRangeSize, 4);
    expect_true("older token does not clear",
                table.entries().size() == 1 && table.entries()[0].state == RangeState::GPU_WRITTEN);

    table.mark_read_back(kBaseAddress, kRangeSize, 5);
    expect_true("matching token clears", table.entries().size() == 1 &&
                                             table.entries()[0].state == RangeState::CLEAN &&
                                             table.entries()[0].writer_sync_token == 0 &&
                                             table.entries()[0].writer_fence == 0);

    table.mark_gpu_written(kBaseAddress + kSubOffset, kSubLength, 6, kFenceB);
    table.mark_read_back(kBaseAddress, kRangeSize, 5);
    const std::vector<RangeEntry>& entries = table.entries();
    expect_true("newer write survives older read-back", entries.size() == 3);
    if (entries.size() == 3) {
        expect_table_entry("guard left clean", entries[0], kBaseAddress, kBaseAddress + kSubOffset, RangeState::CLEAN,
                           0, 0);
        expect_table_entry("guard middle written", entries[1], kBaseAddress + kSubOffset,
                           kBaseAddress + kSubOffset + kSubLength, RangeState::GPU_WRITTEN, 6, kFenceB);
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
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress, kRangeSize, 7, kFenceA),
                  ASAGIRI_RESULT_OK);
    asagiri_range write_range = make_range(kBaseAddress + kSubOffset, kSubLength);
    expect_result("range_need_write covered sub-range", asagiri_range_need_write(instance, &write_range),
                  ASAGIRI_RESULT_OK);

    const std::vector<EntryView> entries = read_entries(instance);
    expect_true("invalidate makes three entries", entries.size() == 3);
    if (entries.size() == 3) {
        expect_view_entry("write invalidate left", entries[0], kBaseAddress, kBaseAddress + kSubOffset,
                          RangeState::GPU_WRITTEN, 7, kFenceA);
        expect_view_entry("write invalidate middle", entries[1], kBaseAddress + kSubOffset,
                          kBaseAddress + kSubOffset + kSubLength, RangeState::INVALIDATED, 0, 0);
        expect_view_entry("write invalidate right", entries[2], kBaseAddress + kSubOffset + kSubLength,
                          kBaseAddress + kRangeSize, RangeState::GPU_WRITTEN, 7, kFenceA);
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
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress, kRangeSize, 3, kFenceA),
                  ASAGIRI_RESULT_OK);
    reset_loader();
    const std::thread::id caller_thread = std::this_thread::get_id();
    asagiri_range read_range = make_range(kBaseAddress, kRangeSize);
    expect_result("range_need_read GPU_WRITTEN range", asagiri_range_need_read(instance, &read_range),
                  ASAGIRI_RESULT_OK);

    const std::vector<asagiri_vulkan_handle> fences = waited_fences();
    expect_true("read waits on one fence", fences.size() == 1 && fences[0] == kFenceA);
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
                                              entries[0].writer_sync_token == 0 && entries[0].writer_fence == 0);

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
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress, kRangeSize, 4, kFenceB),
                  ASAGIRI_RESULT_OK);
    reset_loader();
    asagiri_range read_range = make_range(kBaseAddress + kSubOffset, kSubLength);
    expect_result("range_need_read partial range", asagiri_range_need_read(instance, &read_range), ASAGIRI_RESULT_OK);

    const std::vector<asagiri_vulkan_handle> fences = waited_fences();
    expect_true("partial read waits on fence", fences.size() == 1 && fences[0] == kFenceB);
    expect_true("partial read calls memory_find once", state.finds.size() == 1);
    if (state.finds.size() == 1) {
        expect_true("partial read memory_find address", state.finds[0].address == kBaseAddress + kSubOffset);
        expect_true("partial read memory_find length", state.finds[0].length == kSubLength);
    }

    const std::vector<EntryView> entries = read_entries(instance);
    expect_true("partial read makes three entries", entries.size() == 3);
    if (entries.size() == 3) {
        expect_view_entry("partial read left", entries[0], kBaseAddress, kBaseAddress + kSubOffset,
                          RangeState::GPU_WRITTEN, 4, kFenceB);
        expect_view_entry("partial read middle", entries[1], kBaseAddress + kSubOffset,
                          kBaseAddress + kSubOffset + kSubLength, RangeState::CLEAN, 0, 0);
        expect_view_entry("partial read right", entries[2], kBaseAddress + kSubOffset + kSubLength,
                          kBaseAddress + kRangeSize, RangeState::GPU_WRITTEN, 4, kFenceB);
    }
    expect_result("destroy instance", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
}

void test_range_need_read_null_memory_find() {
    TestState state;
    asagiri* instance = create_instance(state);
    if (instance == nullptr) { return; }
    expect_result("seed GPU_WRITTEN range",
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress, kRangeSize, 5, kFenceOther),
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
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress, 512, 10, kFenceA),
                  ASAGIRI_RESULT_OK);
    expect_result("seed flush range 1",
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress + 1024, 1024, 11, kFenceB),
                  ASAGIRI_RESULT_OK);
    expect_result("seed flush range 2",
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress + 4096, 512, 12, kFenceA),
                  ASAGIRI_RESULT_OK);
    reset_loader();
    asagiri_range all = make_range(ASAGIRI_RANGE_ALL_ADDRESS, ASAGIRI_RANGE_ALL_LENGTH);
    expect_result("range_need_read flush-all", asagiri_range_need_read(instance, &all), ASAGIRI_RESULT_OK);

    std::vector<asagiri_vulkan_handle> fences = waited_fences();
    std::sort(fences.begin(), fences.end());
    expect_true("flush-all waits each unique fence once",
                fences.size() == 2 && fences[0] == kFenceA && fences[1] == kFenceB);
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
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress, kRangeSize, 13, kFenceA),
                  ASAGIRI_RESULT_OK);
    expect_result("seed write flush range 1",
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress + 4096, kRangeSize, 14, kFenceB),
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
    expect_result("seed wait failure range",
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress, kRangeSize, 9, kFenceOther),
                  ASAGIRI_RESULT_OK);
    reset_loader(VK_ERROR_DEVICE_LOST);
    asagiri_range read_range = make_range(kBaseAddress, kRangeSize);
    expect_result("range_need_read wait failure", asagiri_range_need_read(instance, &read_range),
                  ASAGIRI_RESULT_UNSUPPORTED);
    expect_true("wait failure logs one error", state.error_count == 1);
    expect_true("wait failure does not call memory_find", state.finds.empty());
    const std::vector<EntryView> entries = read_entries(instance);
    expect_true("wait failure leaves entry GPU_WRITTEN",
                entries.size() == 1 && entries[0].state == static_cast<uint32_t>(RangeState::GPU_WRITTEN));
    expect_result("destroy instance", asagiri_destroy(instance), ASAGIRI_RESULT_OK);
}

void test_concurrent_range_calls() {
    TestState state;
    asagiri* instance = create_instance(state);
    if (instance == nullptr) { return; }
    expect_result("seed concurrent range 0",
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress, kRangeSize, 20, kFenceA),
                  ASAGIRI_RESULT_OK);
    expect_result("seed concurrent range 1",
                  asagiri_test_range_mark_gpu_written(instance, kBaseAddress + 4096, kRangeSize, 21, kFenceB),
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
    test_concurrent_range_calls();
    return failures == 0 ? 0 : 1;
}
