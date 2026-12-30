// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "render_fixture.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace {

using render_test::Fixture;
using namespace asagiri_op;
using List = std::vector<uint32_t>;

void check(bool ok, const char* reason) {
    if (!ok) {
        std::fprintf(stderr, "test_buffer_cache: %s\n", reason);
        std::exit(1);
    }
}

void append(List& list, uint32_t code, std::initializer_list<uint32_t> raw,
            std::initializer_list<uint32_t> native = {}) {
    const auto bytes = uint32_t(raw.size() * 4);
    const auto extra = uint32_t(native.size() * 4);
    list.insert(list.end(), {code, bytes + extra, bytes, extra});
    list.insert(list.end(), raw);
    list.insert(list.end(), native);
}

void copy(List& list, uint64_t src, uint64_t dst, uint32_t size) {
    append(list, kNvnOpCopyBuffer, {uint32_t(src), uint32_t(src >> 32), uint32_t(dst), uint32_t(dst >> 32), size, 0});
}

void read(Fixture& f, uint64_t address, uint64_t bytes) {
    const asagiri_range range{sizeof(range), ASAGIRI_INTERFACE_VERSION, address, bytes};
    check(asagiri_range_need_read(f.instance, &range) == ASAGIRI_RESULT_OK, "device range readback");
}

template <typename T>
T get(Fixture& f, uint64_t address) {
    const void* ptr = Fixture::find(&f, address, sizeof(T));
    check(ptr != nullptr, "mapped read");
    T result;
    std::memcpy(&result, ptr, sizeof(T));
    return result;
}

void transfers(Fixture& f) {
    constexpr uint64_t src = 0x100000ffcu;
    constexpr uint32_t dst = 0x20000, clear = 0x30000, saved = 0x40000;
    f.split = true;
    std::vector<uint8_t> expected(64);
    for (uint32_t i = 0; i < expected.size(); ++i) { expected[i] = uint8_t(i * 3); }
    // Two different allocations meet 4 bytes into the transfer. A single memory_find cannot span the source.
    f.memory[src].assign(expected.begin(), expected.begin() + 4);
    f.memory[src + 4].assign(expected.begin() + 4, expected.end());
    f.memory[dst].assign(64, 0xcd);
    f.memory[clear].assign(64, 0xab);
    f.memory[saved].assign(64, 0);
    constexpr uint32_t words[] = {0xdeadbeef, 0x12345678, 0x11223344};
    List list;
    copy(list, src, dst, 64);
    append(list, kNvnOpClearBuffer, {clear, 0, 64, 0, 0x11223344, 0});
    append(list, kNvnOpUpdateUniform, {dst, 0, 256, 16, 3, 0, words[0], words[1], words[2], 0});
    std::memcpy(expected.data() + 16, words, sizeof(words));
    check(f.submit(list), "submit copy, fill and update");
    check(get<uint32_t>(f, dst) == 0xcdcdcdcd, "guest remains stale before readback");
    // Copy through the previous GPU result before reading it back. Re-uploading stale host bytes will fail this check.
    list.clear();
    copy(list, dst, saved, 64);
    copy(list, dst, dst + 8, 48);
    append(list, kNvnOpClearBuffer, {clear + 3, 0, 14, 0, 0x01020304, 0});
    append(list, kNvnOpUpdateUniform, {clear, 0, 256, 31, 1, 0, 0x12345678, 0});
    check(f.submit(list), "submit overlapping copy and unaligned updates");
    read(f, saved, 64);
    check(f.memory.at(saved) == expected, "preserve GPU writes across submissions");
    std::memmove(expected.data() + 8, expected.data(), 48);
    read(f, dst, 64);
    check(f.memory.at(dst) == expected, "overlapping copy has memmove semantics");
    std::vector<uint8_t> pattern(64);
    constexpr uint8_t full[] = {0x44, 0x33, 0x22, 0x11};
    constexpr uint8_t partial[] = {4, 3, 2, 1};
    for (uint32_t i = 0; i < 64; ++i) {
        pattern[i] = i >= 3 && i < 17 ? partial[(i - 3) % 4] : full[i % 4];
    }
    std::memcpy(pattern.data() + 31, words + 1, 4);
    read(f, clear, 64);
    check(f.memory.at(clear) == pattern, "unaligned fill and update preserve adjacent bytes");
    // A CPU write supersedes only this slice of the device copy.
    const asagiri_range edited{sizeof(edited), ASAGIRI_INTERFACE_VERSION, dst + 4, 4};
    check(asagiri_range_need_write(f.instance, &edited) == ASAGIRI_RESULT_OK, "invalidate CPU write");
    f.memory.at(dst)[5] ^= 0xff;
    list.clear();
    copy(list, dst, saved, 64);
    check(f.submit(list), "copy edited buffer");
    read(f, saved, 64);
    check(f.memory.at(saved) == f.memory.at(dst), "CPU writes replace cached source");
    f.split = false;
}

void sparse_copy() {
    static unsigned warnings = 0;
    const unsigned before = warnings;
    Fixture f;
    check(f.init([](void*, asagiri_log_level level, const char* msg) {
        if (level != ASAGIRI_LOG_WARNING) { return; }
        ++warnings;
        check(std::strstr(msg, "address=0xabcffd") && std::strstr(msg, "size=8200") &&
                  std::strstr(msg, "role=copy source"), "sparse source warning identifies the requested span");
    }), "sparse copy fixture");
    // The first upload chunk is entirely absent. The last word still maps, and the second copy
    // must retain a GPU-written word even after all the host mappings disappear.
    constexpr uint32_t chunk = 1u << 20, large = 0x200000, saved = 0x400000;
    f.memory[large + chunk].assign(4, 0x61);
    f.memory[saved].assign(chunk + 4, 0xcd);
    List list;
    copy(list, large, saved, chunk + 4);
    check(f.submit(list), "submit missing first upload chunk");
    read(f, saved, chunk + 4);
    check(get<uint32_t>(f, saved) == 0 && get<uint32_t>(f, saved + chunk) == 0x61616161 &&
              warnings == before, "check mappings over the full span before warning");
    f.memory.erase(large + chunk);
    list.clear();
    append(list, kNvnOpClearBuffer, {large + 4, 0, 4, 0, 0xaabbccdd, 0});
    copy(list, large, saved, 12);
    check(f.submit(list), "submit sparse buffer with resident GPU data");
    read(f, saved, 12);
    check(get<uint32_t>(f, saved) == 0 && get<uint32_t>(f, saved + 4) == 0xaabbccdd &&
              get<uint32_t>(f, saved + 8) == 0 && warnings == before, "zero-fill around GPU writes");

    constexpr uint32_t src = 0xabcffd, page = src + 3 + 4096, dst = 0xd00000, size = 8200;
    f.memory[src] = {1, 2, 3};
    f.memory[page].assign(4096, 0x57);
    std::vector<uint8_t> expected(size);
    std::copy_n(f.memory[src].begin(), 3, expected.begin());
    std::fill_n(expected.begin() + (page - src), 4096, 0x57);
    list.clear();
    copy(list, src, dst, size);
    for (unsigned pass = 0; pass < 3; ++pass) {
        f.memory[dst].assign(size, 0xcd);
        check(f.submit(list), "submit sparse buffer copy");
        read(f, dst, size);
        check(f.memory.at(dst) == expected, "holes and unmapped cached pages read as zero");
        check(warnings == before + (pass != 0), "warn once per instance only for a fully unmapped source");
        f.memory.erase(src);
        f.memory.erase(page);
        std::fill(expected.begin(), expected.end(), 0);
    }
}

void counters(Fixture& f) {
    constexpr uint32_t base = 0x50000;
    constexpr uint32_t value = 0x60004;
    f.memory[base].assign(17 * 16 + 32, 0xcd);
    f.memory[value - 4].assign(16, 0xcd);
    List list;
    for (uint32_t type = 0; type <= 16; ++type) {
        const uint32_t count = type == 15 ? 4 : 1;
        const uint32_t kind = type == 15 ? 1 : type == 16 ? 2 : 0;
        const uint32_t address = base + type * 16;
        append(list, kNvnOpReportCounter, {type, 0, address, 0},
               {1, 40, type, 0, address, 0, kind, count, 4, 0});
    }
    append(list, kNvnOpResetCounter, {3, 0}, {1, 16, 3, 3});
    append(list, kNvnOpReportCounter, {3, 0, base + 17 * 16, 0});
    append(list, kNvnOpReportValue, {0xaabbccdd, 0, value, 0});
    f.written.clear();
    check(f.submit(list), "submit all counter types");
    check(std::find(f.written.begin(), f.written.end(), std::pair<uint64_t, uint64_t>{value, 4}) != f.written.end(),
          "REPORT_VALUE publishes exactly four bytes");
    read(f, base, 18 * 16);
    uint64_t last = 0;
    for (uint32_t type = 0; type < 18; ++type) {
        const uint32_t address = base + type * 16;
        if (type == 15) {
            for (uint32_t i = 0; i < 4; ++i) {
                check(get<uint32_t>(f, address + 4 * i) == 1000, "four consecutive multi-counter words");
            }
            continue;
        }
        const auto stamp = get<uint64_t>(f, address + 8);
        check(stamp > last && stamp != 0xcdcdcdcdcdcdcdcdull, "nonzero increasing counter timestamp");
        last = stamp;
        const auto expected = type == 0 || type == 2 || type == 16 || type == 17 ? 0u : 1000u;
        check(get<uint64_t>(f, address) == expected, "counter value or reset result");
    }
    read(f, value - 4, 16);
    check(get<uint32_t>(f, value) == 0xaabbccdd && get<uint32_t>(f, value - 4) == 0xcdcdcdcd &&
              get<uint64_t>(f, value + 4) == 0xcdcdcdcdcdcdcdcdull, "report value leaves neighbors intact");
    list.clear();
    append(list, kNvnOpReportCounter, {16, 0, base + 18 * 16, 0});
    check(f.submit(list), "another timestamp");
    read(f, base + 18 * 16, 16);
    check(get<uint64_t>(f, base + 18 * 16 + 8) > last, "clock state persists across submissions");
}

void events(Fixture& f) {
    constexpr uint32_t event = 0x70000, sync = 0x71000, word = 0x80000;
    auto& e = f.events[event];
    e.size = sizeof(e);
    e.version = ASAGIRI_INTERFACE_VERSION;
    e.pool = 0x72000;
    e.gpu_address = word;
    auto& s = f.syncs[sync];
    s.size = sizeof(s);
    s.version = ASAGIRI_INTERFACE_VERSION;
    s.serial = 1;
    f.memory[word] = {2, 0, 0, 0};
    List list;
    append(list, kNvnOpSignalEvent, {event, 0, 1, 1, 3, 0});
    append(list, kNvnOpWaitEvent, {event, 0, 1, 0, 5, 0});
    append(list, kNvnOpFenceSync, {sync, 0, 1, 0, 1, 0});
    check(f.submit(list), "submit event ADD and fence");
    list.clear();
    append(list, kNvnOpWaitSync, {sync, 0, 1, 0});
    append(list, kNvnOpSignalEvent, {event, 0, 1, 1, 7, 0});
    append(list, kNvnOpWaitEvent, {event, 0, 1, 1, 11, 0});
    check(f.submit(list), "submit sync wait and event increment");
    read(f, word, 4);
    check(get<uint32_t>(f, word) == 12, "event ADD observes CPU and prior GPU values");
    list.clear();
    append(list, kNvnOpSignalEvent, {event, 0, 1, 0, 0xffffffff, 0});
    append(list, kNvnOpSignalEvent, {event, 0, 1, 1, 4, 0});
    append(list, kNvnOpWaitEvent, {event, 0, 1, 0, 3, 0});
    check(f.submit(list), "submit event SET and ADD");
    read(f, word, 4);
    check(get<uint32_t>(f, word) == 3, "same-submission event wrap");
}

} // namespace

int main() {
    sparse_copy();
    sparse_copy(); // A second instance gets its own warning.
    Fixture f;
    if (!f.init()) { return 1; }
    f.serial = 1000; // Guest sync tokens need not match the internal staging serial.
    transfers(f);
    counters(f);
    events(f);
}
