// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "increment_fixture.h"
#include "record_counts.h"
#include "ssbo_shaders.h"
#include "textured_fixture.h"

#include <cstdlib>
#include <memory>

#define CHECK(...) do { if (!(__VA_ARGS__)) { \
    std::fprintf(stderr, "SSBO line %d: %s\n", __LINE__, #__VA_ARGS__); std::abort(); \
} } while (false)

namespace {
constexpr uint32_t a = 0x600000, b = 0x700000, c = 0x800000;

void bind_storage(Words& list, uint32_t stage, uint32_t slot, uint32_t address, uint32_t length = 64) {
    list.insert(list.end(), {kNvnOpBindBuffer, 32, 32, 0, 1, stage, slot, 0, address, 0, length, 0});
}

void read(Fixture& f, uint32_t address, uint32_t length) {
    const asagiri_range r{sizeof(r), kVersion, address, length};
    CHECK(asagiri_range_need_read(f.instance, &r) == ASAGIRI_RESULT_OK);
}

void store(Fixture& f, uint32_t base, uint32_t offset, uint32_t value) {
    std::memcpy(f.memory[base].data() + offset, &value, 4);
}

uint32_t load(Fixture& f, uint32_t base, uint32_t offset) {
    uint32_t value;
    std::memcpy(&value, f.memory[base].data() + offset, 4);
    return value;
}

Words compute_program() {
    auto list = increment::commands(true);
    list.resize(list.size() - 20);
    return list;
}

void dispatch(Words& list, uint32_t input, uint32_t output, uint32_t bytes = 64) {
    bind_storage(list, increment::kCompute, 0, input, bytes);
    bind_storage(list, increment::kCompute, 1, output);
    list.insert(list.end(), {kNvnOpDispatch, 16, 16, 0, 4, 1, 1, 0});
}

void compute() {
    auto guest = std::make_unique<Fixture>();
    auto& f = *guest;
    CHECK(f.init());
    increment::setup(f);
    // Count copies from the +16 guest view to aligned scratch. Exact
    // aliases must share one slice even when only the second can write.
    static unsigned copies;
    static PFN_vkCmdCopyBuffer copy;
    auto& vk = asagiri_test_loader(f.instance);
    copy = vk.cmdCopyBuffer;
    vk.cmdCopyBuffer = [](VkCommandBuffer cb, VkBuffer src, VkBuffer dst, uint32_t n, const VkBufferCopy* spans) {
        for (uint32_t i = 0; i < n; ++i) {
            if (spans[i].size == 64 && spans[i].srcOffset == 16 && !(spans[i].dstOffset & 63)) { ++copies; }
        }
        copy(cb, src, dst, n, spans);
    };
    Bindings<2> layout{increment::kLayout.header, {increment::kLayout.ssbo, increment::kLayout.ssbo}};
    layout.header.entry_count = 2;
    layout.entries[0].aux_flags = 0;
    layout.entries[1].binding++;
    layout.entries[1].source_offset += 16;
    f.shaders[5] = {sizeof(asagiri_shader), kVersion, kStorageCompute, std::size(kStorageCompute),
                    &layout, sizeof(layout)};
    f.memory[a].resize(512 * 1024);
    f.memory[b].assign(256, 0xcd);
    f.memory[c].resize(256);
    for (unsigned i = 0; i < 16; ++i) { store(f, a, 4 + i * 4, i + 1); }
    auto check = [&](uint32_t base, uint32_t offset, unsigned rounds) {
        read(f, base + offset, 64);
        for (unsigned i = 0; i < 16; ++i) {
            uint32_t expected = i + 1;
            for (unsigned j = 0; j < rounds; ++j) { expected = expected * 3 + i + 17; }
            CHECK(load(f, base, offset + i * 4) == expected);
        }
    };
    auto list = compute_program();
    dispatch(list, a + 4, b + 16);
    CHECK(f.submit(list));
    check(b, 16, 1);
    for (unsigned i = 0; i < 256; ++i) {
        if (i < 16 || i >= 80) { CHECK(f.memory[b][i] == 0xcd); }
    }

    // An oversized input forces the ring to grow. Both readers must see
    // the result, including the aligned view starting three words earlier.
    list.clear();
    dispatch(list, a + 4, b + 12, 384 * 1024);
    dispatch(list, b + 12, c + 4);
    dispatch(list, b, c + 128, 76);
    CHECK(f.submit(list));
    check(c, 4, 2);
    check(c, 128, 2);

    list.clear();
    dispatch(list, a + 4, b + 16);
    dispatch(list, b + 16, b + 16);
    copies = 0;
    CHECK(f.submit(list));
    CHECK(copies == 2);
    check(b, 16, 2);
    asagiri_test_wait_retired(f.instance);

    // Reject before the worker can enqueue a copy or publish ownership.
    list.clear();
    dispatch(list, b + 16, b, 32);
    const asagiri_command_list commands{sizeof(commands), kVersion, list.data(), list.size() * 4};
    asagiri_submission submission{};
    submission.size = sizeof(submission);
    submission.version = kVersion;
    submission.sync_token = ++f.serial;
    CHECK(vk.resetFences(f.ctx.device, 1, &f.fence) == VK_SUCCESS);
    submission.completion_fence = handle_to_u64(f.fence);
    submission.command_list_count = 1;
    submission.command_lists = &commands;
    const char* reason = nullptr;
    const auto written = f.written.size();
    CHECK(asagiri_submission_submit(f.instance, &submission, &reason) == ASAGIRI_RESULT_UNSUPPORTED);
    CHECK(reason && std::strstr(reason, "overlapping unaligned writable storage buffers"));
    CHECK(f.written.size() == written);
    list.clear();
    dispatch(list, b + 16, c);
    CHECK(f.submit(list));
    check(c, 0, 3);
}

void graphics() {
    auto guest = std::make_unique<Fixture>();
    auto& f = *guest;
    CHECK(f.init());
    if (!f.ctx.fragmentStores) { return; }
    setup(f);
    observe(f.instance);
    Bindings<2> layout{kFs.header, {kFs.entries[0], kFs.entries[0]}};
    layout.header.entry_count = 2;
    layout.entries[1].binding++;
    layout.entries[1].source_offset += 16;
    layout.entries[1].aux_flags = 1;
    f.shaders[1] = {sizeof(asagiri_shader), kVersion, kStorageFragment, std::size(kStorageFragment),
                    &layout, sizeof(layout)};
    f.memory[a].resize(128);
    f.memory[b].assign(128, 0xcd);
    store(f, a, 20, 37);
    store(f, b, 36, 11);
    auto list = draw(0, kFloat);
    const Words issue(list.end() - 14, list.end());
    list.resize(list.size() - 14);
    bind_storage(list, 1, 0, a + 20);
    bind_storage(list, 1, 1, b + 36);
    for (int i = 0; i < 2; ++i) { list.insert(list.end(), issue.begin(), issue.end()); }
    CHECK(f.submit(list, kTarget));
    CHECK(!counts.in_pass_barriers && counts.begin == counts.end);
    CHECK(f.pixels.size() == kSide * kSide * 4);
    constexpr Pixel color{37, 0, 0, 255};
    for (size_t i = 0; i < f.pixels.size(); i += 4) { CHECK(!std::memcmp(&f.pixels[i], color.data(), 4)); }
    read(f, b + 36, 64);
    CHECK(load(f, b, 36) == 11 + 2 * kSide * kSide * 37);
    CHECK(load(f, b, 40) == 0xcdcdcdcd);
}

void memo() {
    auto guest = std::make_unique<Fixture>();
    auto& f = *guest;
    CHECK(f.init());
    setup(f);
    f.memory[a].resize(64);
    auto list = draw(0, kFloat);
    const Words issue(list.end() - 14, list.end());
    list.resize(list.size() - 14);
    bind_storage(list, 1, 0, a + 8, 16);
    list.insert(list.end(), issue.begin(), issue.end());
    list.insert(list.end(), issue.begin(), issue.end());
    list.insert(list.end(), {kNvnOpCopyBuffer, 24, 24, 0, kStorage, 0, a + 8, 0, 16, 0});
    list.insert(list.end(), issue.begin(), issue.end());
    CHECK(f.submit(list, kTarget) && verify(f, 0));
}
} // namespace

int main() {
    compute();
    graphics();
    memo();
}
