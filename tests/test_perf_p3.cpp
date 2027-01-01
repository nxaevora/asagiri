// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "increment_fixture.h"
#include "record_counts.h"
#include "textured_fixture.h"
#include "range_table.h"

#include <atomic>
#include <cstdlib>
#include <utility>

extern thread_local bool asagiri_test_fail_publication;
const void* asagiri_test_pooled_batch(asagiri*);
bool asagiri_test_has_reader(asagiri*);
extern "C" size_t asagiri_test_range_count(asagiri*);
extern "C" bool asagiri_test_range_get(asagiri*, size_t, uint64_t*, uint64_t*, uint32_t*, uint64_t*,
                                       uint64_t*, uint64_t*, uint64_t*);

namespace {
using namespace std::chrono_literals;

void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "perf_p3: %s\n", what); std::abort(); }
}

constexpr asagiri_range output{sizeof(asagiri_range), kVersion, increment::kBuffer, increment::kBytes};
std::thread::id recorder;
PFN_vkResetCommandPool reset_pool;
PFN_vkResetDescriptorPool reset_sets;
PFN_vkWaitForFences wait_fences;
PFN_vkBeginCommandBuffer begin_cb;
VkCommandPool abandoned;
bool fail_wait;
unsigned resets, set_resets;

void watch(Fixture& f) {
    observe(f.instance);
    auto& vk = asagiri_test_loader(f.instance);
    count<&RecordCounts::pools>(vk.createCommandPool);
    count<&RecordCounts::buffers>(vk.allocateCommandBuffers);
    count<&RecordCounts::freed>(vk.freeCommandBuffers);
    count<&RecordCounts::sets>(vk.createDescriptorPool);
    count<&RecordCounts::destroyed>(vk.destroyDescriptorPool);
    count<&RecordCounts::images>(vk.createImage);
    count<&RecordCounts::released>(vk.destroyImage);
    resets = set_resets = 0;
    begin_cb = vk.beginCommandBuffer;
    vk.beginCommandBuffer = [](VkCommandBuffer cb, const VkCommandBufferBeginInfo* info) {
        recorder = std::this_thread::get_id();
        return begin_cb(cb, info);
    };
    reset_pool = vk.resetCommandPool;
    vk.resetCommandPool = [](VkDevice dev, VkCommandPool pool, VkCommandPoolResetFlags flags) {
        check(recorder == std::this_thread::get_id(), "command pool reset thread");
        check(pool != abandoned, "abandoned command pool reset");
        ++resets;
        return reset_pool(dev, pool, flags);
    };
    reset_sets = vk.resetDescriptorPool;
    vk.resetDescriptorPool = [](VkDevice dev, VkDescriptorPool pool, VkDescriptorPoolResetFlags flags) {
        check(recorder == std::this_thread::get_id(), "descriptor pool reset thread");
        ++set_resets;
        return reset_sets(dev, pool, flags);
    };
}

void frames(bool templates) {
    Fixture f;
    check(f.init(), "init");
    setup(f);
    auto& loader = asagiri_test_loader(f.instance);
    if (!templates) {
        loader.createDescriptorUpdateTemplate = nullptr;
        loader.updateDescriptorSetWithTemplate = nullptr;
        loader.destroyDescriptorUpdateTemplate = nullptr;
    }
    watch(f);
    static unsigned template_updates;
    static PFN_vkUpdateDescriptorSetWithTemplate update;
    template_updates = 0;
    update = loader.updateDescriptorSetWithTemplate;
    if (update) {
        loader.updateDescriptorSetWithTemplate = [](VkDevice device, VkDescriptorSet set,
                                                     VkDescriptorUpdateTemplate handle, const void* payload) {
            ++template_updates;
            update(device, set, handle, payload);
        };
    }
    auto list = draw(0, kFloat);
    Words last(list.end() - 14, list.end());
    list.resize(list.size() - last.size());
    const asagiri_command_list extra{sizeof(extra), kVersion, last.data(), last.size() * 4};
    const void* pooled = nullptr;
    for (int i = 0; i < 200; ++i) {
        if (i == 24) {
            check(counts.update && (template_updates != 0) == (update != nullptr), "template and fallback updates");
            counts = {};
            resets = set_resets = 0;
        }
        check(f.submit(list, kTarget, {extra, extra, extra}) && verify(f, 0), "multi-list output");
        check(f.ready_count == 1, "one primary");
        if (i < 6) {
            asagiri_test_wait_retired(f.instance);
            const auto* batch = asagiri_test_pooled_batch(f.instance);
            check(batch && (!i || batch == pooled), "reuse clean batch");
            pooled = batch;
        }
    }
    check(counts.update == 0, "reuse warm descriptors");
    check(counts.begin == 176 && counts.end == 176, "one pass per four lists");
    check(!counts.pools && !counts.buffers && !counts.freed && !counts.sets && !counts.destroyed &&
          !counts.images && !counts.released, "steady-state allocation");
    check(resets == 176 && set_resets == 0 && counts.allocate == 0, "steady descriptor stock");
}

void overflow() {
    Fixture f;
    check(f.init(), "init overflow");
    increment::setup(f);
    watch(f);
    Words list = increment::commands(true);
    constexpr unsigned base = 0x400000;
    f.memory[base].resize(4096 * increment::kBytes);
    for (unsigned i = 0; i < 4096; ++i) {
        list.insert(list.end(), {kNvnOpBindBuffer, 32, 32, 0, 1, increment::kCompute, 0, 0,
                                 base + i * increment::kBytes, 0, increment::kBytes, 0,
                                 kNvnOpDispatch, 16, 16, 0, 1, 1, 1, 0});
    }
    check(f.submit(list) && counts.sets >= 2 && counts.allocate > 4096, "descriptor pool overflow");
    const auto chunks = counts.sets;
    asagiri_test_wait_retired(f.instance);
    check(f.submit(increment::commands(false)), "reclaim overflow");
    check(set_resets == chunks && set_resets > resets, "reset both chunks");
    for (int i = 1; i < 30; ++i) { check(f.submit(increment::commands(false)), "reuse after overflow"); }
    check(set_resets == chunks, "reuse reclaimed stock without further resets");
}

PFN_vkCreateCommandPool create_pool;
void abandon() {
    Fixture f;
    check(f.init(), "init abandon");
    increment::setup(f);
    watch(f);
    auto& vk = asagiri_test_loader(f.instance);
    create_pool = vk.createCommandPool;
    vk.createCommandPool = [](VkDevice dev, const VkCommandPoolCreateInfo* info, const VkAllocationCallbacks* a,
                              VkCommandPool* pool) {
        auto result = create_pool(dev, info, a, pool);
        if (!abandoned) { abandoned = *pool; }
        return result;
    };
    wait_fences = vk.waitForFences;
    fail_wait = true;
    vk.waitForFences = [](VkDevice dev, uint32_t n, const VkFence* fences, VkBool32 all, uint64_t timeout) {
        auto result = wait_fences(dev, n, fences, all, timeout);
        if (std::exchange(fail_wait, false)) { return VK_ERROR_DEVICE_LOST; }
        return result;
    };
    for (int i = 0; i < 8; ++i) { check(f.submit(increment::commands(i == 0)), "completion after wait error"); }
    check(counts.pools >= 2 && resets, "quarantine failed slot");
    abandoned = VK_NULL_HANDLE;
}

// Gate either side of the device-binding patch. Each async submission owns a
// distinct engine fence until the instance drains.
struct Async : Fixture {
    std::array<VkFence, 128> fences{};
    bool blocked = false, resume = false;
    void pause() {
        std::unique_lock lock(mutex);
        blocked = true;
        cv.notify_all();
        check(cv.wait_for(lock, 10s, [&] { return resume; }), "gate timeout");
    }
    void await() {
        std::unique_lock lock(mutex);
        check(cv.wait_for(lock, 10s, [&] { return blocked; }), "recorder did not reach gate");
    }
    void release() {
        std::lock_guard lock(mutex);
        resume = true;
        cv.notify_all();
    }
    void wait() {
        std::unique_lock lock(mutex);
        check(cv.wait_for(lock, 10s, [&] { return done == serial; }), "completion timeout");
    }
    static void handoff(void* data, uint64_t token, const uint64_t* handles, uint32_t n) {
        auto& f = static_cast<Async&>(*static_cast<Fixture*>(data));
        if (token == 1) { f.pause(); }
        check(n <= 1, "coalesced callback");
        VkCommandBuffer cb = n ? u64_to_handle<VkCommandBuffer>(*handles) : VK_NULL_HANDLE;
        VkSubmitInfo info{};
        info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        info.commandBufferCount = n;
        info.pCommandBuffers = &cb;
        check(f.ctx.vk.queueSubmit(f.ctx.queue, 1, &info, f.fences[token]) == VK_SUCCESS, "submit");
    }
    Async() {
        check(init(nullptr, handoff), "async init");
        increment::setup(*this);
    }
    ~Async() {
        if (instance) { asagiri_destroy(instance); instance = nullptr; }
        for (auto h : fences) { if (h) { ctx.vk.destroyFence(ctx.device, h, nullptr); } }
    }
    void enqueue(const Words& words, asagiri_result expected = ASAGIRI_RESULT_OK) {
        VkFenceCreateInfo fi{};
        fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        auto& h = fences[++serial];
        check(ctx.vk.createFence(ctx.device, &fi, nullptr, &h) == VK_SUCCESS, "fence");
        const asagiri_command_list list{sizeof(list), kVersion, words.data(), words.size() * 4};
        asagiri_submission sub{};
        sub.size = sizeof(sub);
        sub.version = kVersion;
        sub.sync_token = serial;
        sub.completion_fence = handle_to_u64(h);
        sub.command_list_count = !words.empty();
        sub.command_lists = &list;
        check(asagiri_submission_submit(instance, &sub, nullptr) == expected, "async submit");
    }
};

std::atomic<bool> queued;
void overlap(bool report) {
    queued = false;
    Async f;
    auto& vk = asagiri_test_loader(f.instance);
    wait_fences = vk.waitForFences;
    vk.waitForFences = [](VkDevice dev, uint32_t n, const VkFence* fences, VkBool32 all, uint64_t timeout) {
        check(queued.load(), "wait before ready callback");
        return wait_fences(dev, n, fences, all, timeout);
    };
    if (report) {
        f.enqueue({kNvnOpReportValue, 16, 16, 0, 17, 0, increment::kBuffer, 0});
    } else {
        f.enqueue(increment::commands(true));
    }
    f.await();
    f.enqueue({});
    std::atomic<bool> finished = false;
    std::thread reader([&] {
        check(asagiri_range_need_read(f.instance, &output) == ASAGIRI_RESULT_OK, "readback rendezvous");
        finished = true;
    });
    while (!asagiri_test_has_reader(f.instance) && !finished) { std::this_thread::yield(); }
    std::this_thread::sleep_for(20ms);
    check(!finished, "read returned before queue submission");
    queued = true;
    f.release();
    reader.join();
    f.wait();
    for (unsigned i = 0; i < (report ? 1u : increment::kCount); ++i) {
        uint32_t value;
        std::memcpy(&value, f.memory[increment::kBuffer].data() + i * 4, 4);
        check(value == i + 17, "asynchronous readback bytes");
    }
}

void invalidate() {
    Async f;
    f.enqueue({});
    f.await();
    f.enqueue(increment::commands(true));
    auto prefix = output;
    prefix.length /= 2;
    check(asagiri_range_need_write(f.instance, &prefix) == ASAGIRI_RESULT_OK, "invalidate prefix");
    f.release();
    f.wait();
    for (size_t i : {0, 1}) {
        uint64_t start, end, token, fence, device, offset;
        uint32_t state;
        check(asagiri_test_range_get(f.instance, i, &start, &end, &state, &token, &fence, &device, &offset),
              "split writer");
        check(start == output.address + i * prefix.length && end == start + prefix.length, "split bounds");
        if (!i) { check(state == unsigned(RangeState::INVALIDATED) && !device, "no resurrection"); }
        else { check(state == unsigned(RangeState::GPU_WRITTEN) && device && offset == prefix.length, "suffix"); }
    }
}

void failure(bool stop) {
    Async f;
    if (!stop) {
        asagiri_test_loader(f.instance).beginCommandBuffer = [](VkCommandBuffer, const VkCommandBufferBeginInfo*) {
            return VK_ERROR_OUT_OF_DEVICE_MEMORY;
        };
    }
    f.enqueue(increment::commands(true));
    f.await();
    std::thread reader([&] {
        check(asagiri_range_need_read(f.instance, &output) == ASAGIRI_RESULT_UNSUPPORTED, "cancel readback");
        if (stop) { f.release(); }
    });
    while (!asagiri_test_has_reader(f.instance)) { std::this_thread::yield(); }
    if (stop) {
        check(asagiri_destroy(f.instance) == ASAGIRI_RESULT_OK, "shutdown");
        f.instance = nullptr;
    } else {
        f.release();
        f.wait();
        f.enqueue({}, ASAGIRI_RESULT_UNSUPPORTED);
    }
    reader.join();
}

void publication() {
    Async f;
    asagiri_test_fail_publication = true;
    f.enqueue(increment::commands(true), ASAGIRI_RESULT_OUT_OF_MEMORY);
    asagiri_test_fail_publication = false;
    check(!asagiri_test_range_count(f.instance) && asagiri_range_need_read(f.instance, &output) == ASAGIRI_RESULT_OK,
          "no orphan writer");
    f.enqueue(increment::commands(true));
    f.wait();
}

void capacity() {
    Async f;
    f.enqueue({});
    f.await();
    for (int i = 0; i < 16; ++i) { f.enqueue({}); }
    std::thread unblock([&] {
        std::this_thread::sleep_for(50ms);
        check(asagiri_test_range_count(f.instance) == 0, "writer published before capacity");
        f.release();
    });
    f.enqueue(increment::commands(true));
    unblock.join();
    f.wait();
}

void torture() {
    Async f;
    setup(f);
    auto list = draw(0, kFloat);
    f.enqueue(list);
    f.await();
    f.enqueue(list);
    f.release();
    std::atomic<bool> run{true};
    std::thread changes([&] {
        const asagiri_object_event event{sizeof(event), kVersion, ASAGIRI_OBJECT_PROGRAM, 0x780000, 1};
        while (run) {
            check(asagiri_object_changed(f.instance, &event) == ASAGIRI_RESULT_OK &&
                  asagiri_object_removed(f.instance, &event) == ASAGIRI_RESULT_OK, "object events");
            std::this_thread::sleep_for(100us);
        }
    });
    const asagiri_range texture{sizeof(texture), kVersion, kTexture, 1};
    std::thread writer([&] {
        while (run) {
            check(asagiri_range_need_write(f.instance, &texture) == ASAGIRI_RESULT_OK, "CPU invalidation");
            std::this_thread::sleep_for(1ms);
        }
    });
    std::thread reader([&] {
        while (run) {
            check(asagiri_range_need_read(f.instance, &output) == ASAGIRI_RESULT_OK, "CPU read");
            std::this_thread::yield();
        }
    });
    for (int i = 0; i < 100; ++i) { f.enqueue(list); }
    f.wait();
    run = false;
    reader.join();
    writer.join();
    changes.join();
}
} // namespace

int main() {
    overlap(false);
    overlap(true);
    invalidate();
    publication();
    capacity();
    failure(false);
    failure(true);
    abandon();
    frames(true);
    frames(false);
    torture();
    overflow();
}
