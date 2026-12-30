// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "profile.h"
#include "range_table.h"
#include "render_fixture.h"
#include "record_counts.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

const asagiri_res::Profile* asagiri_test_profile(asagiri*);
bool asagiri_test_has_reader(asagiri*);

namespace {
using namespace asagiri_op;
using render_test::Fixture;
using List = std::vector<uint32_t>;

void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "perf_p9: %s\n", what); std::abort(); }
}

void intervals() {
    RangeTable t;
    RangeWrite counter{0x1000, 16, 1, 2, 3, 0, {}};
    counter.inline_len = 16;
    counter.inline_immediate = true;
    for (unsigned i = 0; i < 16; ++i) { counter.inline_data[i] = uint8_t(i); }
    auto matches = [&](const RangeEntry& entry, unsigned offset, unsigned length) {
        return entry.state == RangeState::GPU_WRITTEN && entry.inline_immediate && entry.inline_len == length &&
               entry.end - entry.start == length &&
               !std::memcmp(entry.inline_data.data(), counter.inline_data.data() + offset, length);
    };
    t.mark_gpu_written_batch({&counter, 1});
    t.invalidate(0x9000, 4096);
    check(matches(t.entries()[0], 0, 16), "unrelated invalidation");
    std::vector<RangeEntry> out;
    t.query_gpu_written(0x1008, 8, out);
    check(out.size() == 1 && matches(out[0], 8, 8), "timestamp slice");
    t.mark_read_back(out);
    check(t.entries().size() == 2 && matches(t.entries()[0], 0, 8) &&
          t.entries()[1].state == RangeState::CLEAN && !t.entries()[1].inline_len &&
          !t.entries()[1].inline_immediate, "counter prefix survives");
    t.clear();
    auto value = counter;
    value.inline_immediate = false;
    t.mark_gpu_written_batch({&value, 1});
    out.clear();
    t.query_gpu_written(0x1008, 8, out);
    check(out.size() == 1 && out[0].inline_len == 8 && !out[0].inline_immediate, "fenced inline slice");
    t.clear();
    counter.address = 0x2000;
    RangeWrite writes[]{counter, {0x2004, 4, 1, 2, 3, 4, {}}};
    t.mark_gpu_written_batch(writes);
    check(t.entries().size() == 3 && matches(t.entries()[0], 0, 4) && !t.entries()[1].inline_len &&
          !t.entries()[1].inline_immediate && matches(t.entries()[2], 8, 8), "partial batch overwrite");
    t.mark_gpu_written(0x200a, 2, 4, 0, 3, 10);
    check(t.entries().size() == 5 && matches(t.entries()[2], 8, 2) && matches(t.entries()[4], 12, 4),
          "single overwrite slices");
    t.clear();
    writes[0].address = 0x3000;
    writes[0].length = writes[0].inline_len = 8;
    writes[1] = writes[0];
    writes[1].address += 8;
    writes[1].device_offset += 8;
    std::copy_n(counter.inline_data.begin() + 8, 8, writes[1].inline_data.begin());
    t.mark_gpu_written_batch(writes);
    t.clear_writer_fence(1);
    check(t.entries().size() == 2 && matches(t.entries()[0], 0, 8) && matches(t.entries()[1], 8, 8),
          "distinct adjacent reports");
    t.invalidate(0x3006, 4);
    check(t.entries().size() == 3 && matches(t.entries()[0], 0, 6) && !t.entries()[1].inline_len &&
          !t.entries()[1].inline_immediate && matches(t.entries()[2], 10, 6), "invalidation slices");
}

void append(List& list, uint32_t code, std::initializer_list<uint32_t> raw) {
    auto size = uint32_t(raw.size() * 4);
    list.insert(list.end(), {code, size, size, 0});
    list.insert(list.end(), raw);
}

unsigned submits;
bool fail;
PFN_vkQueueSubmit submit;

void read(Fixture& f, uint64_t addr = ASAGIRI_RANGE_ALL_ADDRESS, uint64_t size = ASAGIRI_RANGE_ALL_LENGTH) {
    const asagiri_range range{sizeof(range), ASAGIRI_INTERFACE_VERSION, addr, size};
    // The producer is either retired or paused outside queue submission.
    submit = f.ctx.vk.queueSubmit;
    f.ctx.vk.queueSubmit = [](VkQueue q, uint32_t n, const VkSubmitInfo* infos, VkFence fence) {
        ++submits;
        return fail ? VK_ERROR_OUT_OF_HOST_MEMORY : submit(q, n, infos, fence);
    };
    const auto result = asagiri_range_need_read(f.instance, &range);
    f.ctx.vk.queueSubmit = submit;
    check(result == (fail ? ASAGIRI_RESULT_UNSUPPORTED : ASAGIRI_RESULT_OK), "readback result");
}

// Stop before binding patch, then hold completion before it clears the writer fence.
void pending_writers() {
    using namespace std::chrono_literals;
    Fixture f;
    check(f.init(), "pending fixture");
    constexpr uint32_t base = 0x10000, src = 0x20000, event = 0x30000;
    auto& bytes = f.memory[base];
    bytes.assign(256, 0xcd);
    f.memory[src].assign(4, 0x55);
    auto& e = f.events[event];
    e.size = sizeof(e);
    e.version = ASAGIRI_INTERFACE_VERSION;
    e.pool = 0x41000;
    e.gpu_address = base + 20;
    List list;
    append(list, kNvnOpReportCounter, {1, 0, base, 0});
    append(list, kNvnOpReportValue, {77, 0, base + 16, 0});
    append(list, kNvnOpSignalEvent, {event, 0, 1, 0, 123, 0});
    append(list, kNvnOpUpdateUniform, {base, 0, 256, 24, 2, 0, 42, 43});
    append(list, kNvnOpClearBuffer, {base + 32, 0, 4, 0, 91, 0});
    if (f.ctx.transformFeedback) {
        append(list, kNvnOpTransformFeedback, {0, 0, base + 40, 0});
        append(list, kNvnOpTransformFeedback, {1, 0, 0, 0});
    }
    append(list, kNvnOpReportCounter, {1, 0, base + 48, 0});
    append(list, kNvnOpCopyBuffer, {src, 0, base + 52, 0, 4, 0});

    static Fixture* active;
    active = &f;
    static unsigned waits;
    static bool recording, completion, resume, retire;
    auto& vk = asagiri_test_loader(f.instance);
    static const auto begin = vk.beginCommandBuffer;
    static const auto wait = vk.waitForFences;
    vk.beginCommandBuffer = [](VkCommandBuffer cb, const VkCommandBufferBeginInfo* info) {
        if (std::this_thread::get_id() != active->submitter) {
            std::unique_lock lock(active->mutex);
            recording = true;
            active->cv.notify_all();
            check(active->cv.wait_for(lock, 5s, [] { return resume; }), "immediate read blocked on recording");
        }
        return begin(cb, info);
    };
    vk.waitForFences = [](VkDevice dev, uint32_t n, const VkFence* fences, VkBool32 all, uint64_t timeout) {
        if (n == 1 && fences[0] == active->fence) {
            if (std::this_thread::get_id() == active->submitter) {
                ++waits;
            } else {
                std::unique_lock lock(active->mutex);
                completion = true;
                active->cv.notify_all();
                check(active->cv.wait_for(lock, 10s, [] { return retire; }), "completion timeout");
            }
        }
        return wait(dev, n, fences, all, timeout);
    };
    VkFenceCreateInfo fi{};
    fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    check(f.ctx.vk.createFence(f.ctx.device, &fi, nullptr, &f.fence) == VK_SUCCESS, "writer fence");
    const asagiri_command_list commands{sizeof(commands), ASAGIRI_INTERFACE_VERSION, list.data(), list.size() * 4};
    asagiri_submission sub{};
    sub.size = sizeof(sub);
    sub.version = ASAGIRI_INTERFACE_VERSION;
    sub.sync_token = 1;
    sub.completion_fence = render_test::handle_to_u64(f.fence);
    sub.command_list_count = 1;
    sub.command_lists = &commands;
    check(asagiri_submission_submit(f.instance, &sub, nullptr) == ASAGIRI_RESULT_OK, "publish pending writes");
    {
        std::unique_lock lock(f.mutex);
        check(f.cv.wait_for(lock, 10s, [] { return recording; }), "recording gate");
    }
    auto word = [&](size_t offset) {
        uint32_t value;
        std::memcpy(&value, bytes.data() + offset, 4);
        return value;
    };
    read(f, base + 8, 8);
    check(word(0) == 0xcdcdcdcd && (word(8) != 0xcdcdcdcd || word(12) != 0xcdcdcdcd), "early timestamp only");
    read(f, base + 24, 8);
    read(f, base + 32, 4);
    check(word(24) == 42 && word(28) == 43 && word(32) == 91, "early uniform and fill");
    if (f.ctx.transformFeedback) {
        read(f, base + 40, 4);
        check(!word(40), "early feedback stride");
    }
    check(!waits && !submits, "unrecorded inline reads");
    bytes[8] ^= 0xff;
    const auto changed = bytes[8];
    // Begin a fenced read while its device binding is still missing. Let the
    // recorder proceed only after this reader has entered the range table.
    std::thread release([&] {
        while (!asagiri_test_has_reader(f.instance)) { std::this_thread::yield(); }
        std::lock_guard lock(f.mutex);
        resume = true;
        f.cv.notify_all();
    });
    const asagiri_range value{sizeof(value), ASAGIRI_INTERFACE_VERSION, base + 16, 4};
    check(asagiri_range_need_read(f.instance, &value) == ASAGIRI_RESULT_OK &&
          waits == 1 && word(16) == 77, "value waits for writer");
    release.join();
    {
        std::unique_lock lock(f.mutex);
        check(f.cv.wait_for(lock, 10s, [] { return completion; }), "completion gate");
    }
    read(f, base, 16);
    check(word(0) == 1000 && bytes[8] == changed && waits == 1 && !submits, "clean timestamp and immediate prefix");
    read(f, base + 20, 4);
    check(waits == 2 && !submits && word(20) == 123, "event waits for writer");
    read(f, base + 48, 16);
    check(waits == 3 && submits == 1 && word(48) == 1000 && word(52) == 0x55555555,
          "mixed range waits for writer and copies device bytes");
    {
        std::lock_guard lock(f.mutex);
        retire = true;
        f.cv.notify_all();
    }
    asagiri_test_wait_retired(f.instance);
    submits = 0;
}

void split_inline() {
    constexpr uint32_t base = 0x40000;
    Fixture f;
    f.find_run = [](void* data, uint64_t addr, uint64_t size, uint64_t* run) {
        *run = std::min<uint64_t>(size, 2);
        return Fixture::find(data, base + (addr - base == 0 ? 8 : 0), *run);
    };
    check(f.init(), "split fixture");
    auto& bytes = f.memory[base];
    bytes.resize(16);
    List list;
    append(list, kNvnOpReportValue, {0x12345678, 0, base, 0});
    check(f.submit(list), "split report");
    asagiri_test_wait_retired(f.instance);
    read(f, base, 4);
    check(!submits && bytes[8] == 0x78 && bytes[9] == 0x56 && bytes[0] == 0x34 && bytes[1] == 0x12,
          "split inline bytes without device copy");
}

void readbacks() {
    Fixture f;
    check(f.init(), "fixture");
    constexpr uint32_t base = 0x10000, src = 0x20000, dst = 0x30000, event = 0x40000;
    auto& bytes = f.memory[base];
    bytes.assign(256, 0xcd);
    auto word = [&](size_t offset) {
        uint64_t value;
        std::memcpy(&value, bytes.data() + offset, sizeof(value));
        return value;
    };
    auto& e = f.events[event];
    e.size = sizeof(e);
    e.version = ASAGIRI_INTERFACE_VERSION;
    e.pool = 0x41000;
    e.gpu_address = base + 20;
    List list;
    append(list, kNvnOpReportCounter, {16, 0, base, 0});
    append(list, kNvnOpReportValue, {0xdeadbeef, 0, base + 16, 0});
    append(list, kNvnOpSignalEvent, {event, 0, 1, 0, 123, 0});
    append(list, kNvnOpUpdateUniform, {base, 0, 256, 24, 2, 0, 1, 2});
    append(list, kNvnOpClearBuffer, {base + 33, 0, 6, 0, 0x44332211, 0});
    if (f.ctx.transformFeedback) {
        append(list, kNvnOpTransformFeedback, {0, 0, base + 40, 0});
        append(list, kNvnOpTransformFeedback, {1, 0, 0, 0});
    }
    // Copy from the device before any host reads to check that the GPU commands still ran.
    constexpr uint32_t mirror = 0x50000;
    f.memory[mirror].assign(48, 0xcd);
    append(list, kNvnOpCopyBuffer, {base, 0, mirror, 0, 32, 0});
    append(list, kNvnOpCopyBuffer, {base + 33, 0, mirror + 33, 0, 6, 0});
    if (f.ctx.transformFeedback) { append(list, kNvnOpCopyBuffer, {base + 40, 0, mirror + 40, 0, 4, 0}); }
    check(f.submit(list), "host-known writes");
    constexpr uint64_t stale = 0xcdcdcdcdcdcdcdcdull;
    read(f, base + 8, 8);
    check(word(8) && word(8) != stale && word(0) == stale, "only timestamp lands");
    read(f, base, 8);
    read(f, base + 16, 4);
    read(f, base + 20, 4);
    read(f, base + 24, 8);
    read(f, base + 33, 6);
    if (f.ctx.transformFeedback) {
        read(f, base + 40, 4);
        check(word(40) == 0xcdcdcdcd00000000ull, "begin stride without program");
    }
    check(!submits && !word(0) && word(16) == 0x7bdeadbeefull && word(24) == 0x200000001ull &&
          word(32) == 0xcd221144332211cdull, "zero-submit reports, event, uniform and unaligned fill");
    const auto* profile = asagiri_test_profile(f.instance);
    if (profile) {
        check(profile->rb_inline == profile->rb_calls && profile->rb_inline == 6u + f.ctx.transformFeedback &&
              profile->rb_entries == profile->rb_calls && profile->rb_bytes == 38u + 4u * f.ctx.transformFeedback,
              "inline path accounting");
    }

    read(f, mirror, 48);
    check(submits == 1 && !std::memcmp(bytes.data(), f.memory[mirror].data(), 48), "device matches inline data");
    submits = 0;
    f.memory[src].assign(64, 0x55);
    f.memory[dst].assign(64, 0);
    list.clear();
    append(list, kNvnOpReportCounter, {1, 0, base, 0});
    append(list, kNvnOpCopyBuffer, {src, 0, dst, 0, 64, 0});
    check(f.submit(list), "mixed writes");
    fail = true;
    read(f);
    check(submits == 1 && !word(0) && !f.memory[dst][0], "failed chunk leaves both ranges pending");
    fail = false;
    submits = 0;
    read(f);
    check(submits == 1 && word(0) == 1000 && f.memory[dst] == f.memory[src], "one mixed copy");
    bytes[0] = f.memory[dst][0] = 0;
    read(f);
    check(submits == 1 && !bytes[0] && !f.memory[dst][0], "both ranges clean");
    list.clear();
    append(list, kNvnOpReportCounter, {16, 0, base, 0});
    append(list, kNvnOpCopyBuffer, {src, 0, base, 0, 16, 0});
    check(f.submit(list), "overwrite report");
    read(f);
    check(submits == 2 && word(0) == 0x5555555555555555ull && word(8) == word(0), "device overwrite wins");
}
} // namespace

int main() {
    intervals();
    pending_writers();
    split_inline();
    readbacks();
}
