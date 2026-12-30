// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "profile.h"
#include "range_table.h"
#include "render_fixture.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

const asagiri_res::Profile* asagiri_test_profile(asagiri*);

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
    for (unsigned i = 0; i < 16; ++i) { counter.inline_data[i] = uint8_t(i); }
    auto matches = [&](const RangeEntry& entry, unsigned offset, unsigned length) {
        return entry.state == RangeState::GPU_WRITTEN && entry.inline_len == length &&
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
          t.entries()[1].state == RangeState::CLEAN && !t.entries()[1].inline_len, "counter prefix survives");
    t.clear();
    counter.address = 0x2000;
    RangeWrite writes[]{counter, {0x2004, 4, 1, 2, 3, 4, {}}};
    t.mark_gpu_written_batch(writes);
    check(t.entries().size() == 3 && matches(t.entries()[0], 0, 4) && !t.entries()[1].inline_len &&
          matches(t.entries()[2], 8, 8), "partial batch overwrite");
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
          matches(t.entries()[2], 10, 6), "invalidation slices");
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
    // Intercept only the synchronous readback callback after the producer has retired.
    submit = f.ctx.vk.queueSubmit;
    f.ctx.vk.queueSubmit = [](VkQueue q, uint32_t n, const VkSubmitInfo* infos, VkFence fence) {
        ++submits;
        return fail ? VK_ERROR_OUT_OF_HOST_MEMORY : submit(q, n, infos, fence);
    };
    const auto result = asagiri_range_need_read(f.instance, &range);
    f.ctx.vk.queueSubmit = submit;
    check(result == (fail ? ASAGIRI_RESULT_UNSUPPORTED : ASAGIRI_RESULT_OK), "readback result");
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
    readbacks();
}
