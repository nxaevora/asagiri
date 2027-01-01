// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "backend.h"
#include "increment_fixture.h"
#include "record_counts.h"
#include "xfb_shaders.h"
#include "textured_fixture.h"

#include <cstdlib>
#include <set>

const asagiri_res::Backend& asagiri_test_backend(asagiri*);
const asagiri_res::Profile* asagiri_test_profile(asagiri*);
const asagiri_res::SlotStageSetCache& asagiri_test_stage_sets(asagiri*, unsigned);

namespace wave15_ubo {
using namespace asagiri_res;

// Generated with glslangValidator -V -Os -g0. The only descriptor is the fragment
// UBO. Each pixel checks the first word, two far offsets, and one word from
// [256, 4096) so a full frame checks every byte that a shrinking slot must clear.
#if 0
#version 450
layout(location=0) in vec2 pos;
void main() { gl_Position = vec4(pos, 0, 1); }
#endif
constexpr uint32_t kVertex[] = {
    0x07230203, 0x00010000, 0x0008000b, 0x0000001b, 0x00000000, 0x00020011, 0x00000001, 0x0006000b, 0x00000001,
    0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0007000f, 0x00000000,
    0x00000004, 0x6e69616d, 0x00000000, 0x0000000d, 0x00000012, 0x00030047, 0x0000000b, 0x00000002, 0x00050048,
    0x0000000b, 0x00000000, 0x0000000b, 0x00000000, 0x00050048, 0x0000000b, 0x00000001, 0x0000000b, 0x00000001,
    0x00050048, 0x0000000b, 0x00000002, 0x0000000b, 0x00000003, 0x00050048, 0x0000000b, 0x00000003, 0x0000000b,
    0x00000004, 0x00040047, 0x00000012, 0x0000001e, 0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003,
    0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000004, 0x00040015,
    0x00000008, 0x00000020, 0x00000000, 0x0004002b, 0x00000008, 0x00000009, 0x00000001, 0x0004001c, 0x0000000a,
    0x00000006, 0x00000009, 0x0006001e, 0x0000000b, 0x00000007, 0x00000006, 0x0000000a, 0x0000000a, 0x00040020,
    0x0000000c, 0x00000003, 0x0000000b, 0x0004003b, 0x0000000c, 0x0000000d, 0x00000003, 0x00040015, 0x0000000e,
    0x00000020, 0x00000001, 0x0004002b, 0x0000000e, 0x0000000f, 0x00000000, 0x00040017, 0x00000010, 0x00000006,
    0x00000002, 0x00040020, 0x00000011, 0x00000001, 0x00000010, 0x0004003b, 0x00000011, 0x00000012, 0x00000001,
    0x0004002b, 0x00000006, 0x00000014, 0x00000000, 0x0004002b, 0x00000006, 0x00000015, 0x3f800000, 0x00040020,
    0x00000019, 0x00000003, 0x00000007, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8,
    0x00000005, 0x0004003d, 0x00000010, 0x00000013, 0x00000012, 0x00050051, 0x00000006, 0x00000016, 0x00000013,
    0x00000000, 0x00050051, 0x00000006, 0x00000017, 0x00000013, 0x00000001, 0x00070050, 0x00000007, 0x00000018,
    0x00000016, 0x00000017, 0x00000014, 0x00000015, 0x00050041, 0x00000019, 0x0000001a, 0x0000000d, 0x0000000f,
    0x0003003e, 0x0000001a, 0x00000018, 0x000100fd, 0x00010038,
};

#if 0
#version 450
layout(set=1, binding=3) uniform CB3 { uvec4 bank[4096]; };
layout(location=0) out vec4 color;
void main() {
    uint pixel = uint(gl_FragCoord.y) * 64u + uint(gl_FragCoord.x);
    uint word = 64u + pixel % 960u;
    bool far_dirty = (bank[256].x | bank[4095].x) != 0u;
    bool tail_dirty = bank[word / 4u][word % 4u] != 0u;
    color = vec4(float(bank[0].x & 255u) / 255.0, far_dirty, tail_dirty, 1.0);
}
#endif
constexpr uint32_t kFragment[] = {
    0x07230203, 0x00010000, 0x0008000b, 0x0000004c, 0x00000000, 0x00020011, 0x00000001, 0x0006000b, 0x00000001,
    0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0007000f, 0x00000004,
    0x00000004, 0x6e69616d, 0x00000000, 0x0000000c, 0x0000003c, 0x00030010, 0x00000004, 0x00000007, 0x00040047,
    0x0000000c, 0x0000000b, 0x0000000f, 0x00040047, 0x00000023, 0x00000006, 0x00000010, 0x00030047, 0x00000024,
    0x00000002, 0x00050048, 0x00000024, 0x00000000, 0x00000023, 0x00000000, 0x00040047, 0x00000026, 0x00000021,
    0x00000003, 0x00040047, 0x00000026, 0x00000022, 0x00000001, 0x00040047, 0x0000003c, 0x0000001e, 0x00000000,
    0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00040015, 0x00000006, 0x00000020, 0x00000000,
    0x00030016, 0x00000009, 0x00000020, 0x00040017, 0x0000000a, 0x00000009, 0x00000004, 0x00040020, 0x0000000b,
    0x00000001, 0x0000000a, 0x0004003b, 0x0000000b, 0x0000000c, 0x00000001, 0x0004002b, 0x00000006, 0x0000000d,
    0x00000001, 0x00040020, 0x0000000e, 0x00000001, 0x00000009, 0x0004002b, 0x00000006, 0x00000012, 0x00000040,
    0x0004002b, 0x00000006, 0x00000014, 0x00000000, 0x0004002b, 0x00000006, 0x0000001b, 0x000003c0, 0x00020014,
    0x0000001e, 0x00040017, 0x00000021, 0x00000006, 0x00000004, 0x0004002b, 0x00000006, 0x00000022, 0x00001000,
    0x0004001c, 0x00000023, 0x00000021, 0x00000022, 0x0003001e, 0x00000024, 0x00000023, 0x00040020, 0x00000025,
    0x00000002, 0x00000024, 0x0004003b, 0x00000025, 0x00000026, 0x00000002, 0x00040015, 0x00000027, 0x00000020,
    0x00000001, 0x0004002b, 0x00000027, 0x00000028, 0x00000000, 0x0004002b, 0x00000027, 0x00000029, 0x00000100,
    0x00040020, 0x0000002a, 0x00000002, 0x00000006, 0x0004002b, 0x00000027, 0x0000002d, 0x00000fff, 0x0004002b,
    0x00000006, 0x00000034, 0x00000004, 0x00040020, 0x0000003b, 0x00000003, 0x0000000a, 0x0004003b, 0x0000003b,
    0x0000003c, 0x00000003, 0x0004002b, 0x00000006, 0x0000003f, 0x000000ff, 0x0004002b, 0x00000009, 0x00000045,
    0x00000000, 0x0004002b, 0x00000009, 0x00000046, 0x3f800000, 0x0004002b, 0x00000009, 0x0000004b, 0x3b808081,
    0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x00050041, 0x0000000e,
    0x0000000f, 0x0000000c, 0x0000000d, 0x0004003d, 0x00000009, 0x00000010, 0x0000000f, 0x0004006d, 0x00000006,
    0x00000011, 0x00000010, 0x00050084, 0x00000006, 0x00000013, 0x00000011, 0x00000012, 0x00050041, 0x0000000e,
    0x00000015, 0x0000000c, 0x00000014, 0x0004003d, 0x00000009, 0x00000016, 0x00000015, 0x0004006d, 0x00000006,
    0x00000017, 0x00000016, 0x00050080, 0x00000006, 0x00000018, 0x00000013, 0x00000017, 0x00050089, 0x00000006,
    0x0000001c, 0x00000018, 0x0000001b, 0x00050080, 0x00000006, 0x0000001d, 0x00000012, 0x0000001c, 0x00070041,
    0x0000002a, 0x0000002b, 0x00000026, 0x00000028, 0x00000029, 0x00000014, 0x0004003d, 0x00000006, 0x0000002c,
    0x0000002b, 0x00070041, 0x0000002a, 0x0000002e, 0x00000026, 0x00000028, 0x0000002d, 0x00000014, 0x0004003d,
    0x00000006, 0x0000002f, 0x0000002e, 0x000500c5, 0x00000006, 0x00000030, 0x0000002c, 0x0000002f, 0x000500ab,
    0x0000001e, 0x00000031, 0x00000030, 0x00000014, 0x00050086, 0x00000006, 0x00000035, 0x0000001d, 0x00000034,
    0x00050089, 0x00000006, 0x00000037, 0x0000001d, 0x00000034, 0x00070041, 0x0000002a, 0x00000038, 0x00000026,
    0x00000028, 0x00000035, 0x00000037, 0x0004003d, 0x00000006, 0x00000039, 0x00000038, 0x000500ab, 0x0000001e,
    0x0000003a, 0x00000039, 0x00000014, 0x00070041, 0x0000002a, 0x0000003d, 0x00000026, 0x00000028, 0x00000028,
    0x00000014, 0x0004003d, 0x00000006, 0x0000003e, 0x0000003d, 0x000500c7, 0x00000006, 0x00000040, 0x0000003e,
    0x0000003f, 0x00040070, 0x00000009, 0x00000041, 0x00000040, 0x00050085, 0x00000009, 0x00000043, 0x00000041,
    0x0000004b, 0x000600a9, 0x00000009, 0x00000047, 0x00000031, 0x00000046, 0x00000045, 0x000600a9, 0x00000009,
    0x00000049, 0x0000003a, 0x00000046, 0x00000045, 0x00070050, 0x0000000a, 0x0000004a, 0x00000043, 0x00000047,
    0x00000049, 0x00000046, 0x0003003e, 0x0000003c, 0x0000004a, 0x000100fd, 0x00010038,
};

void check(bool ok, const char* why) {
    if (!ok) { std::fprintf(stderr, "wave15 UBO: %s\n", why); std::abort(); }
}

constexpr uint32_t kStaticProgram = 0x5000;
constexpr uint32_t kBase = 0x600000;
constexpr asagiri_binding_layout kEmptyVs{sizeof(asagiri_binding_layout), kVersion, 0, 0, 0,
                                          sizeof(asagiri_binding_entry), 1, 0};
constexpr Bindings<1> kDynamic{
    {sizeof(asagiri_binding_layout), kVersion, 1, 1, 1, sizeof(asagiri_binding_entry), 0, 1},
    {{3, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, ASAGIRI_BINDING_CB, 3, 65536, 0, 0}},
};
// The other four banks take all dynamic offsets, leaving CB3 static.
constexpr auto kStatic = [] {
    Bindings<5> fs{};
    fs.header = kDynamic.header;
    fs.header.entry_count = 5;
    fs.entries[0] = kDynamic.entries[0];
    unsigned i = 1;
    for (uint32_t bank : {5, 6, 7, 9}) {
        fs.entries[i++] = {bank, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, ASAGIRI_BINDING_CB, bank, 16, 0, 0};
    }
    return fs;
}();

struct Copy {
    VkBuffer src, dst;
    VkDeviceSize size;
};
struct Binding {
    VkDescriptorSet set;
    uint32_t offset;
};
std::vector<Copy> copies;
std::vector<Binding> bindings;

void init(Fixture& f) {
    check(f.init(), "fixture");
    setup(f);
    f.shaders[0] = {sizeof(asagiri_shader), kVersion, kVertex, std::size(kVertex), &kEmptyVs, sizeof(kEmptyVs)};
    f.shaders[1] = {sizeof(asagiri_shader), kVersion, kFragment, std::size(kFragment), &kDynamic, sizeof(kDynamic)};
    f.programs[kStaticProgram] = f.programs.at(kProgram);
    f.program_shaders[{kStaticProgram, 1}] = {sizeof(asagiri_shader), kVersion, kFragment, std::size(kFragment),
                                             &kStatic, sizeof(kStatic)};
    observe(f.instance);
    auto& vk = asagiri_test_loader(f.instance);
    // Allocate the render target before measuring. Its first creation resets
    // the slot lookup independently of any UBO or shader.
    auto clear = draw(0, kFloat);
    for (size_t i = 0; i < clear.size(); i += 4 + clear[i + 1] / 4) {
        if (clear[i] == kNvnOpBindProgram) { clear.resize(i); break; }
    }
    check(f.submit(clear), "initialize attachment");
    asagiri_test_wait_retired(f.instance);
    count<&RecordCounts::fills>(vk.cmdFillBuffer);
    static PFN_vkCmdCopyBuffer copy;
    static PFN_vkCmdBindDescriptorSets bind;
    copy = vk.cmdCopyBuffer;
    bind = vk.cmdBindDescriptorSets;
    vk.cmdCopyBuffer = [](VkCommandBuffer cb, VkBuffer src, VkBuffer dst, uint32_t n, const VkBufferCopy* regions) {
        for (uint32_t i = 0; i < n; ++i) { copies.push_back({src, dst, regions[i].size}); }
        copy(cb, src, dst, n, regions);
    };
    vk.cmdBindDescriptorSets = [](VkCommandBuffer cb, VkPipelineBindPoint point, VkPipelineLayout layout,
                                  uint32_t first, uint32_t n, const VkDescriptorSet* sets,
                                  uint32_t count, const uint32_t* offsets) {
        if (point == VK_PIPELINE_BIND_POINT_GRAPHICS && first <= 1 && first + n > 1 && count == 1) {
            bindings.push_back({sets[1 - first], offsets[0]});
        }
        bind(cb, point, layout, first, n, sets, count, offsets);
    };
}

struct Commands {
    Words list, program, issue;
    Commands() {
        const auto raw = draw(0, kFloat);
        for (size_t i = 0; i < raw.size(); i += 4 + raw[i + 1] / 4) {
            const auto begin = raw.begin() + i, end = begin + 4 + raw[i + 1] / 4;
            if (raw[i] == kNvnOpDraw) { issue.assign(begin, end); }
            else if (raw[i] == kNvnOpBindProgram) { program.assign(begin, end); }
            else if (raw[i] != kNvnOpBindBuffer || raw[i + 4] == 2) { list.insert(list.end(), begin, end); }
        }
        select(false);
    }
    void select(bool fixed) {
        const auto address = fixed ? kStaticProgram : kProgram;
        program[4] = program[4 + program[2] / 4 + 2] = address;
        list.insert(list.end(), program.begin(), program.end());
    }
    void add(uint32_t addr, uint32_t size, uint32_t x = 0, uint32_t y = 0,
             uint32_t width = kSide, uint32_t height = kSide) {
        list.insert(list.end(), {kNvnOpBindBuffer, 32, 32, 0, 0, 1, 0, 0, addr, 0, size, 0,
                                 kNvnOpSetScissor, 24, 24, 0, 0, x, y, width, height, 0});
        list.insert(list.end(), issue.begin(), issue.end());
    }
};

void submit(Fixture& f, const Commands& cmd) {
    copies.clear();
    bindings.clear();
    counts = {};
    check(f.submit(cmd.list, kTarget), "submit and readback");
    asagiri_test_wait_retired(f.instance);
    check(f.pixels.size() == kSide * kSide * 4, "readback size");
}

void pixel(const Fixture& f, unsigned index, uint8_t value, bool dirty = false) {
    const Pixel expected{value, 0, uint8_t(dirty ? 255 : 0), 255};
    const auto* got = &f.pixels[index * 4];
    if (std::memcmp(got, expected.data(), 4)) {
        std::fprintf(stderr, "pixel %u: got %u %u %u %u, expected %u 0 %u 255\n", index,
                     got[0], got[1], got[2], got[3], expected[0], expected[2]);
        std::abort();
    }
}

void solid(const Fixture& f, uint8_t value, bool dirty = false) {
    for (unsigned i = 0; i < kSide * kSide; ++i) { pixel(f, i, value, dirty); }
}

} // namespace wave15_ubo

namespace asagiri_res {
struct Wave15Test {
    static const auto& slot(const Fixture& f, unsigned i) {
        return asagiri_test_backend(f.instance).buffers.padded_slots_[i];
    }
    static uint32_t used(const Fixture& f) { return asagiri_test_backend(f.instance).buffers.padded_used_; }
    static uint64_t copied(const Fixture& f, bool zero = false) {
        const auto& b = asagiri_test_backend(f.instance);
        VkBuffer slab{};
        uint32_t offset = 0;
        wave15_ubo::check(b.buffers.resolve_padded(0, slab, offset), "resolve first padded slab");
        uint64_t bytes = 0;
        for (const auto& copy : wave15_ubo::copies) {
            if (copy.dst == slab && (copy.src == b.constants_buffer()) == zero) { bytes += copy.size; }
        }
        return bytes;
    }
};
} // namespace asagiri_res

namespace wave15_ubo {

void persistence() {
    Fixture f;
    init(f);
    const auto& p = *asagiri_test_profile(f.instance);
    auto& data = f.memory[kBase];
    data.resize(256);
    data[0] = 35;
    Commands cmd;
    cmd.add(kBase, 256);
    submit(f, cmd);
    solid(f, 35);
    check(!counts.fills && !p.m_np_host && !p.m_short_bytes && Wave15Test::copied(f) == 256 &&
          Wave15Test::copied(f, true) == 65536 - 256, "T1 exact 256-byte upload and zero tail");
    check(bindings.size() == 1, "T2 first descriptor set");
    const auto initial = bindings.front();
    for (unsigned frame = 2; frame <= 4; ++frame) {
        const auto hits = p.memo_hit.load(), sets = p.rec_set_hit.load(), first = p.miss_first_use.load();
        const auto updates = p.vk_updates.load();
        if (frame == 4) { data[0] = 89; }
        submit(f, cmd);
        solid(f, data[0]);
        check(Wave15Test::copied(f) == (frame == 4 ? 256u : 0u) && !Wave15Test::copied(f, true),
              "T2 unchanged uploads skipped, changed bytes alone copied");
        check(p.memo_hit == hits + 1 && p.rec_set_hit == sets + 1 && p.miss_first_use == first &&
              p.vk_updates == updates && !counts.update && bindings.size() == 1 &&
              bindings.front().set == initial.set && bindings.front().offset == initial.offset, "T2 persistent hits");
    }
    data[36] = 137;
    Commands unaligned;
    unaligned.add(kBase + 36, 4);
    submit(f, unaligned);
    solid(f, 137);
    check(!counts.fills && !p.m_np_host && !p.m_short_bytes && Wave15Test::copied(f) == 4, "T1 unaligned UBO");
}

void sharing() {
    Fixture f;
    init(f);
    auto& data = f.memory[kBase];
    data.resize(11 * 512);
    Commands cmd;
    constexpr uint32_t width = kSide / 10;
    for (unsigned i = 0; i < 10; ++i) {
        data[512 * i] = uint8_t(13 + i);
        cmd.add(kBase + 512 * i, 256u << (i % 3), width * i, 0, width);
    }
    submit(f, cmd);
    const auto& p = *asagiri_test_profile(f.instance);
    check(p.memo_miss == 1 && p.memo_hit == 9 && p.rec_set_hit == 9 && p.vk_updates == 1 &&
          counts.update == 1 && bindings.size() == 10, "T3 one shared stage and set");
    for (unsigned i = 0; i < 10; ++i) {
        check(bindings[i].set == bindings.front().set && bindings[i].offset == i * 65536, "T3 dynamic slot offset");
        for (unsigned x = width * i; x < width * (i + 1); ++x) {
            for (unsigned y = 0; y < kSide; ++y) {
                const auto index = y * kSide + x;
                const auto offset = (64 + index % 960) * 4;
                const auto size = 256u << (i % 3);
                pixel(f, index, data[i * 512], offset < size && data[i * 512 + offset] != 0);
            }
        }
    }
}

void eviction() {
    Fixture f;
    init(f);
    static_assert(kMaxPaddedSlots == 2048);
    constexpr uint32_t small = kBase + 4096, filler = kBase + 8192;
    auto& old = f.memory[kBase];
    old.assign(4096, 0xc3);
    old[0] = 99;
    f.memory[small].resize(256);
    f.memory[small][0] = 101;
    auto& data = f.memory[filler];
    data.resize(4 * kMaxPaddedSlots);

    // Use a separate shader for the static key so thousands of dynamic draws
    // cannot evict it from the stage memo table.
    Commands first;
    first.select(true);
    first.add(kBase, 4096);
    submit(f, first);
    solid(f, 99, true);
    const auto initial = Wave15Test::slot(f, 0);
    check(initial.address == kBase && initial.size == 4096 && initial.epoch, "T4 old static slot");
    Commands live;
    for (unsigned i = 1; i < kMaxPaddedSlots; ++i) {
        data[i * 4] = uint8_t(i % 233 + 1);
        live.add(filler + i * 4, 4, i % kSide, i / kSide, 1, 1);
    }
    submit(f, live);
    check(Wave15Test::used(f) == kMaxPaddedSlots, "T4 full pool");
    Commands shrink;
    shrink.add(small, 256);
    submit(f, shrink);
    solid(f, 101);
    const auto replacement = Wave15Test::slot(f, 0);
    check(replacement.address == small &&
          Wave15Test::copied(f, true) == 4096 - 256 && !counts.fills, "T4 zero only the shrinking tail");

    // The eviction clock now points at slot 1. Pin every slot except 0, forcing
    // the old static address back to the same slot ID with a different epoch.
    // One more draw must take the host fallback and leave every prior draw intact.
    const auto& p = *asagiri_test_profile(f.instance);
    const auto stale = p.m_stale.load(), host = p.m_np_host.load();
    live.select(true);
    live.add(kBase, 4096, 0, 0, 1, 1);
    live.select(false);
    live.add(small, 256, 0, 32, 1, 1);
    submit(f, live);
    pixel(f, 0, 99, true);
    for (unsigned i = 1; i < kMaxPaddedSlots; ++i) { pixel(f, i, data[i * 4]); }
    pixel(f, 32 * kSide, 101);
    const auto& restored = Wave15Test::slot(f, 0);
    check(p.m_stale == stale + 1 && restored.address == kBase && restored.epoch != replacement.epoch &&
          replacement.epoch != initial.epoch,
          "T4 stale static memo must fail epoch validation");
    check(Wave15Test::used(f) == kMaxPaddedSlots && p.m_np_host == host + 1 && p.m_short_bytes == 65536,
          "T4 all slots live, overflow uses host padding");
}

void rollback(bool fixed) {
    Fixture f;
    init(f);
    f.memory[kBase].resize(256);
    f.memory[kBase][0] = 22;
    Commands first;
    if (fixed) { first.select(true); }
    first.add(kBase, 256);
    submit(f, first);
    solid(f, 22);
    const auto old = Wave15Test::slot(f, 0);
    f.memory[kBase][0] = 44;
    f.memory[kBase + 512].resize(256);
    f.memory[kBase + 512][0] = 66;
    auto changed = first;
    changed.add(kBase + 512, 256, kSide / 2, 0, kSide / 2);
    // Decoder processes lists sequentially. Put the malformed op in list 2
    // so list 1 has already prepared both the update and the new allocation.
    const uint32_t bad[]{kNvnOpDraw, 40, 40, 0};
    const asagiri_command_list invalid{sizeof(invalid), kVersion, bad, sizeof(bad)};
    check(!f.submit(changed.list, 0, {invalid}), "T5 reject second list");
    const auto& restored = Wave15Test::slot(f, 0);
    check(Wave15Test::used(f) == 1 && restored.address == old.address && restored.size == old.size &&
          restored.epoch == old.epoch && restored.committed_valid && restored.committed_size == old.size &&
          restored.committed_digest == old.committed_digest, "T5 rollback restores old digest and drops new slot");
    submit(f, changed);
    check(Wave15Test::copied(f) == 512 && Wave15Test::used(f) == 2, "T5 both uploads must be retried");
    for (unsigned i = 0; i < kSide * kSide; ++i) { pixel(f, i, i % kSide < kSide / 2 ? 44 : 66); }

    // This frame starts with a CPU-padded draw. The second draw must bypass
    // that slot and the cached stage after the GPU changes the first word.
    auto gpu = first;
    gpu.list.insert(gpu.list.end(), {kNvnOpClearBuffer, 24, 24, 0, kBase, 0, 4, 0, 88, 0});
    gpu.add(kBase, 256, kSide / 2, 0, kSide / 2);
    submit(f, gpu);
    for (unsigned i = 0; i < kSide * kSide; ++i) { pixel(f, i, i % kSide < kSide / 2 ? 44 : 88); }
    check(counts.fills && !Wave15Test::copied(f) && f.memory[kBase][0] == 44, "T5 GPU scratch wins over guest");
    submit(f, first);
    solid(f, 88);
}

void overflow_ways() {
    Fixture f;
    init(f);
    Commands cmd;
    for (unsigned i = 0; i < 10; ++i) {
        const auto addr = kBase + 0x20000 * i;
        f.memory[addr].resize(65536);
        f.memory[addr][0] = uint8_t(40 + i);
        cmd.add(addr, 65536, i * 6, 0, 6);
    }
    submit(f, cmd);
    const auto& p = *asagiri_test_profile(f.instance);
    const auto& slot = asagiri_test_stage_sets(f.instance, 0);
    check(p.vk_updates == 10 && counts.update == 10 && bindings.size() == 10 && slot.extra_ways.size() == 6,
          "T6 four inline sets plus six overflow ways");
    std::set<VkDescriptorSet> sets;
    for (const auto& b : bindings) { sets.insert(b.set); }
    check(sets.size() == 10, "T6 ten distinct descriptor sets");
    const auto hits = p.rec_set_hit.load(), backing = p.miss_dyn_backing.load();
    submit(f, cmd);
    check(p.rec_set_hit == hits + 10 && p.miss_dyn_backing == backing && p.vk_updates == 10 &&
          !counts.update && bindings.size() == 10, "T6 ten warm hits");
    for (unsigned i = 0; i < 10; ++i) {
        check(sets.erase(bindings[i].set) == 1, "T6 reused set");
        pixel(f, i * 6, uint8_t(40 + i));
    }
    auto reset = slot;
    check(reset.pinned_images.empty() && reset.pinned_samplers.empty(), "T6 buffer-only cache");
    reset.reset(0, 0, 0);
    check(reset.extra_ways.empty() && reset.buckets.empty(), "T6 discard overflow ways on reset");
}

void host_override() {
    Fixture f;
    init(f);
    auto& guest = f.memory[kBase];
    guest.resize(256);
    guest[0] = 35;
    uint8_t value = 77;
    for (bool fixed : {false, true}) {
        Commands cmd;
        if (fixed) { cmd.select(true); }
        cmd.add(kBase, 256);
        submit(f, cmd);
        solid(f, 35);
        f.host_buffers = {{1, 0, sizeof(value), &value}};
        submit(f, cmd);
        solid(f, value);
        ++value;
        submit(f, cmd);
        solid(f, value);
        f.host_buffers.clear();
        submit(f, cmd);
        solid(f, 35);
    }
}

void run() {
    host_override();
    persistence();
    sharing();
    eviction();
    rollback(false);
    rollback(true);
    overflow_ways();
}
} // namespace wave15_ubo

namespace wave15_pages {
using namespace asagiri_res;
constexpr uint64_t page = 4096, region = 65536;

void check(bool ok, const char* why) {
    if (!ok) { std::fprintf(stderr, "wave15 T7/T8: %s\n", why); std::abort(); }
}

struct Frames {
    render_test::Fixture f;
    DeviceMemoryAllocator memory;
    StagingRing ring;
    BufferCache cache;
    Profile profile;
    BufferPlan plan;
    asagiri_callbacks callbacks{};
    std::string error;
    uint64_t serial = 0, sparse = 0;
    unsigned finds = 0;

    Frames() {
        check(f.init(), "fixture");
        auto& vk = f.ctx.vk.loader;
        memory.init(f.ctx.device, &vk, f.host_type, false);
        ring.init(f.ctx.device, &vk, &memory);
        cache.init(f.ctx.device, &vk, &memory, &ring);
        cache.set_trust_write_notify(false);
        callbacks.memory_find = [](void* user, uint64_t address, uint64_t length) -> void* {
            auto& self = *static_cast<Frames*>(user);
            ++self.finds;
            if (self.sparse && address == self.sparse && length == page) { return nullptr; }
            return render_test::Fixture::find(&self.f, address, length);
        };
    }

    void begin() {
        plan.reset();
        check(!plan.defer_subpages && plan.deferred_subpages.empty() && plan.staged_pages.empty() &&
              plan.written_pages_min == UINT64_MAX && !plan.written_pages_max, "reset");
        plan.serial = ++serial;
        plan.defer_subpages = true;
        plan.profile = &profile;
        finds = 0;
        cache.begin_prepare();
    }
    void stage(uint64_t address, uint64_t length) {
        check(cache.stage(plan, {address, length}, "ubo", callbacks, this, error), "stage");
    }
    void finalize() {
        check(plan.uploads.empty() && plan.deferred_uploads.empty() && plan.subpage_digests.empty() &&
              !plan.upload_bytes && !plan.hash_bytes && !plan.prof_subpage_uploads, "work deferred until finalize");
        check(cache.finalize_stage(plan, error), "finalize");
    }
    void submit() {
        auto& ctx = f.ctx;
        auto& vk = ctx.vk.loader;
        VkCommandPoolCreateInfo pool_info{};
        pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pool_info.queueFamilyIndex = ctx.queueFamily;
        VkCommandPool pool{};
        check(vk.createCommandPool(ctx.device, &pool_info, nullptr, &pool) == VK_SUCCESS, "command pool");
        VkCommandBufferAllocateInfo alloc{};
        alloc.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        alloc.commandPool = pool;
        alloc.commandBufferCount = 1;
        VkCommandBuffer cb{};
        check(vk.allocateCommandBuffers(ctx.device, &alloc, &cb) == VK_SUCCESS, "command buffer");
        VkCommandBufferBeginInfo info{};
        info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        check(vk.beginCommandBuffer(cb, &info) == VK_SUCCESS && ring.flush_submission(serial, error) &&
              cache.upload(plan, cb, error), "upload");
        for (const auto& w : plan.writes) {
            const auto* dst = cache.resolve_raw(w.span);
            check(dst != nullptr, "counter backing");
            memory_barrier(vk, cb);
            vk.cmdFillBuffer(cb, dst->buffer, w.span.address - dst->start, w.span.size, 0x12345678);
        }
        VkSubmitInfo submit{};
        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &cb;
        check(vk.endCommandBuffer(cb) == VK_SUCCESS &&
              ctx.vk.queueSubmit(ctx.queue, 1, &submit, VK_NULL_HANDLE) == VK_SUCCESS &&
              ctx.vk.deviceWaitIdle(ctx.device) == VK_SUCCESS, "submit");
        vk.destroyCommandPool(ctx.device, pool, nullptr);
        cache.finish(plan, true);
        cache.commit_clean_digests(plan);
        cache.commit_writes(plan);
        ring.reclaim(serial);
    }
};

void runs(Frames& x) {
    PageRunSet top;
    constexpr auto last = UINT64_MAX - (page - 1);
    check(top.insert(last) && top.insert(last - page) && top.contains(last) &&
          !top.erase_range_and_check(last, last) && !top.erase_range_and_check(last + 1, last) &&
          top.erase_range_and_check(last + 17, UINT64_MAX) && !top.contains(last) && top.contains(last - page),
          "G4 saturate the last page and reject empty or reversed ranges");
    auto& p = x.plan;
    constexpr auto base = 8 * region, mid = base + 32 * page, end = base + 64 * page;
    x.f.memory[base].assign(64 * page, 0x5a);
    x.begin();
    x.stage(base, end - base);
    auto& pages = p.staged_pages;
    check(p.hash_page_total == 64 && pages.next_start_after(base - 1) == base &&
          pages.next_start_after(base) == UINT64_MAX, "one contiguous 256 KiB run");
    for (auto at = base; at < end; at += page) {
        check(pages.contains_range(at + 1, end - 1) && pages.contains(at), "covered subrange");
    }
    x.stage(base + 3, 5 * page);
    x.stage(base + 2 * page, 60 * page);
    check(x.finds == 1 && p.hash_page_total == 64, "same and cross-region multi-page hits");
    check(p.write({mid + 16, 16}, x.error) && p.restaged_pages.contains(mid) && !pages.contains(mid) &&
          pages.contains_range(base, mid) && pages.contains_range(mid + page, end) &&
          !pages.contains_range(mid - page, mid + page) && pages.next_start_after(base) == mid + page &&
          pages.next_start_after(mid) == mid + page && pages.next_start_after(mid + page) == UINT64_MAX,
          "T7 a partial write removes exactly one whole page");
    x.stage(mid + 256, 32);
    x.finalize();
    check(p.deferred_uploads.size() == 1 && p.uploads.size() == 1 && p.uploads[0].address == mid + 256 &&
          !p.deferred_subpages[0].check_cache && p.has_fallback, "whole page precedes overlapping subpage");
    x.submit();

    // Start with two genuinely separate device buffers in different submissions.
    x.f.memory[region].assign(2 * region, 0x47);
    for (auto address : {region, 2 * region}) {
        x.begin();
        x.stage(address, region);
        x.finalize();
        x.submit();
    }
    constexpr Span cross{2 * region - page, 2 * page};
    check(!x.cache.resolve_raw(cross), "separate backing before migration");
    x.begin();
    x.stage(region, region);
    x.stage(2 * region, region);
    // request() already coalesces adjacent intervals. Move its last-request
    // hint away to observe that the cross-region hit still calls request().
    check(pages.contains_range(region, 3 * region) && p.request({base, 4}, x.error) &&
          p.last_req_start == base, "adjacent staged ranges");
    x.stage(cross.address, cross.size);
    check(x.finds == 2 && p.last_req_start == region && p.last_req_end == 3 * region, "G2 cross-region request");
    x.finalize();
    x.submit();
    const auto* merged = x.cache.resolve_raw(cross);
    check(merged && merged->start == region && merged->end == 3 * region, "one backing across the boundary");

    // A failed page lookup enters written_pages even without a GPU write.
    // A later wide request must stop at that page and at the next staged run.
    x.begin();
    x.sparse = base + 4 * page;
    x.stage(x.sparse + 16, 32);
    x.sparse = 0;
    x.stage(base + 8 * page, 2 * page);
    x.stage(base, 12 * page);
    check(p.written_pages_min == base + 4 * page && p.written_pages_max == base + 5 * page &&
          p.hash_page_total == 11 && p.deferred_runs.size() == 4 && p.deferred_runs[1].page_count == 4 &&
          p.deferred_runs[2].page_count == 3 && p.deferred_runs[3].page_count == 2 &&
          !pages.contains(base + 4 * page), "widening stops at written and staged boundaries");
    x.finalize();
    x.submit();
}

void subpages(Frames& x) {
    constexpr uint64_t base = 16 * region, a = base + 64, b = base + 256, c = base + 512, hole = base + 3072;
    auto& bytes = x.f.memory[base];
    bytes.assign(page / 2, 0x41);
    auto& p = x.plan;
    auto counter = [&] { check(p.write({base, 16}, x.error), "GPU counter"); };
    auto begin = [&] { x.begin(); counter(); };
    auto upload = [&](size_t i, uint64_t at) {
        const std::array<uint8_t, 64> zeros{};
        check(i < p.uploads.size() && p.uploads[i].address == at && p.uploads[i].source.size == 64 &&
              !std::memcmp(p.uploads[i].source.mapped, at == hole ? zeros.data() : &bytes[at - base], 64),
              "T8 exact upload bytes and capture order");
    };
    begin();
    for (auto at : {a, b, c}) { x.stage(at, 64); }
    x.finalize();
    check(p.uploads.size() == 3 && p.subpage_digests.size() == 3, "seed three exact subpage digests");
    x.submit();
    ++bytes[b - base];
    ++bytes[c - base];
    begin();
    for (auto at : {b, a, hole, c, b}) { x.stage(at, 64); }
    x.stage(a + 8, 32);
    check(x.finds == 4 && p.deferred_subpages.size() == 4, "defer each exact gap once");
    x.finalize();
    check(p.hash_bytes == 256 && p.clean_skip_bytes == 64 && p.prof_subpage_uploads == 3 &&
          p.upload_bytes == 192 && p.uploads.size() == 3, "hits, misses and sparse zeros");
    upload(0, b);
    upload(1, hole);
    upload(2, c);
    x.submit();

    begin();
    x.stage(b, 64);
    x.stage(hole, 64);
    check(p.write({b + 8, 4}, x.error), "interleaved overwrite");
    x.finalize();
    check(p.clean_skip_bytes == 128 && p.uploads.empty(), "cache valid for reads preceding the write");
    x.submit();
    begin();
    x.stage(b, 64);
    x.finalize();
    upload(0, b); // Same guest bytes after the GPU overwrote the old contents.
    x.submit();

    begin();
    x.stage(a, 64);
    x.cache.invalidate(a + 2, 1);
    x.finalize();
    upload(0, a); // Digest lookup must see invalidations after stage().
    x.submit();
    begin();
    x.stage(a, 64);
    x.finalize();
    upload(0, a); // Invalidation also disqualified publication of the new digest.
    x.submit();

    bytes.resize(page, 0x5e);
    ++bytes[a - base];
    x.begin();
    x.stage(base, page);
    counter();
    x.stage(b, 64);
    x.finalize();
    check(p.deferred_uploads.size() == 1 && !p.deferred_subpages[0].check_cache && p.clean_skip_bytes == 0,
          "interleaved whole-page replacement forbids a stale subpage hit");
    upload(0, b);
    x.submit();
    --bytes[a - base];
    begin();
    x.stage(a, 64);
    x.stage(b, 64);
    x.finalize();
    check(p.clean_skip_bytes == 64 && p.uploads.size() == 1, "erase old overlaps and retain the final subpage");
    upload(0, a);
    x.submit();
}

void run() {
    Frames frames;
    runs(frames);
    subpages(frames);
}
} // namespace wave15_pages

namespace wave15_record {
static void check(bool ok, const char* why) {
    if (!ok) { std::fprintf(stderr, "%s\n", why); std::abort(); }
}

static void regions() {
    using namespace asagiri_res;
    RecordContext ctx;
    auto batch = std::make_unique<Batch>();
    std::string error;
    constexpr uint64_t first = 0x400100, second = 0xa00000;
    auto& plan = batch->plan;
    check(plan.write({first, 64}, error) && plan.write({second, 128}, error), "T9 plan writes");
    ctx.index_batch_writes(*batch);
    auto overlaps = [&](uint64_t at, uint64_t bytes) { return ctx.may_overlap_batch_write(*batch, {at, bytes}); };
    constexpr uint32_t far_vb = 0x700000;
    const auto bit = ((uint64_t(far_vb) >> 20) * 0x9e3779b97f4a7c15ull) >> 54;
    check(!ctx.write_region_all && ctx.batch_write_min == first && ctx.batch_write_max == second + 128 &&
          !(ctx.write_region_bloom[bit >> 6] & (uint64_t{1} << (bit & 63))) &&
          !overlaps(far_vb, 64) && !overlaps(first + 64, 16), "T9 disjoint region and exact same-region gap");
    VulkanLoader vk;
    static unsigned barriers;
    vk.cmdPipelineBarrier = [](VkCommandBuffer, VkPipelineStageFlags, VkPipelineStageFlags, VkDependencyFlags,
                               uint32_t, const VkMemoryBarrier*, uint32_t, const VkBufferMemoryBarrier*,
                               uint32_t, const VkImageMemoryBarrier*) { ++barriers; };
    State state;
    asagiri_vk::apply_buffer(state, {2, 0, 0, 0, far_vb, 64});
    asagiri_vk::CachedShader shader;
    shader.bindings.dyn_cb_count = 1;
    Work work;
    work.used_streams = 1;
    auto& stage = work.stages.append(batch->stages);
    stage.shader = &shader;
    stage.dyn_cb[0] = {first + 64, 16};
    Draw draw{};
    auto issue = [&] { ctx.access(*batch, work, state, &draw, vk, {}); };
    ctx.transfer({first, 64}, {});
    issue();
    check(!barriers && ctx.read.empty() && (ctx.sources & VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT),
          "T9 filtered reads still publish graphics execution");
    stage.dyn_cb[0] = {first + 63, 16};
    issue();
    check(barriers == 1 && ctx.read.size() == 1, "T9 one-byte RAW");
    ctx.before_transfer(vk, {}, {first, 64}, true);
    check(barriers == 2 && ctx.read.empty(), "T9 one-byte WAR");
    check(overlaps(second - 1, 2) && !overlaps(second - 1, 1) && overlaps(first + 64, second - first) &&
          !overlaps(first + 64, second - first - 64), "T9 two-region and wide intervals");
    constexpr uint64_t wide = 64 * 1024 * 1024 + 1;
    check(plan.write({second, wide}, error), "T9 large write");
    ctx.index_batch_writes(*batch);
    check(ctx.write_region_all && overlaps(second + wide - 1, 1) && !overlaps(second + wide, 1) &&
          !overlaps(far_vb, 16), "T9 wide-write exact fallback");
    plan.reset();
    ctx.index_batch_writes(*batch);
    check(!ctx.write_region_all && !overlaps(first, 64) && ctx.batch_write_min == UINT64_MAX && !ctx.batch_write_max,
          "T9 clear filter for next batch");
}

static void append(Words& dst, const Words& src) { dst.insert(dst.end(), src.begin(), src.end()); }

static Words compute_draw(Fixture& f) {
    increment::setup(f);
    // The compute shader computes x*3+17 at word zero, yielding the quad's
    // exact depth input -0.5f. The subsequent copy restores the next seed.
    constexpr uint32_t seed = 0x3faaaaa5, source = 0x420000;
    static_assert(seed * 3u + 17u == std::bit_cast<uint32_t>(-0.5f));
    auto& bytes = f.memory[increment::kBuffer];
    std::memcpy(bytes.data(), &seed, 4);
    f.memory[source] = bytes;
    auto list = increment::commands(true);
    append(list, draw(0, kFloat, increment::kBuffer));
    append(list, {kNvnOpCopyBuffer, 24, 24, 0, source, 0, increment::kBuffer, 0, 16, 0});
    return list;
}

static void hazards() {
    Fixture f;
    check(f.init(), "T9 fixture");
    setup(f);
    auto& vk = asagiri_test_loader(f.instance);
    static PFN_vkCmdPipelineBarrier barrier;
    static unsigned raw, war;
    barrier = vk.cmdPipelineBarrier;
    vk.cmdPipelineBarrier = [](VkCommandBuffer cb, VkPipelineStageFlags src, VkPipelineStageFlags dst,
                               VkDependencyFlags flags, uint32_t n, const VkMemoryBarrier* mem, uint32_t b,
                               const VkBufferMemoryBarrier* buffers, uint32_t i, const VkImageMemoryBarrier* images) {
        if (n && src == VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT && (mem->srcAccessMask & VK_ACCESS_SHADER_WRITE_BIT) &&
            (mem->dstAccessMask & VK_ACCESS_UNIFORM_READ_BIT)) { ++raw; }
        if (n && src == VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT && !mem->srcAccessMask &&
            (mem->dstAccessMask & VK_ACCESS_TRANSFER_WRITE_BIT)) { ++war; }
        barrier(cb, src, dst, flags, n, mem, b, buffers, i, images);
    };
    check(f.submit(compute_draw(f), kTarget) && verify(f, 0), "T9 compute SSBO to UBO pixels");
    asagiri_test_wait_retired(f.instance);
    check(raw == 1 && war == 1, "T9 SSBO-to-UBO RAW and UBO-to-copy WAR barriers");
}

constexpr uint32_t kCaptureOutput = 0xa00000, kControl = 0xa10000;

static void capture(Fixture& f, Words& list) {
    constexpr uint32_t program = 0x8800, input = 0x980000;
    static constexpr asagiri_binding_layout xfb{sizeof(xfb), kVersion, 0, 0, 0, sizeof(asagiri_binding_entry), 1, 1};
    f.programs[program] = f.programs[kProgram];
    f.programs[program].stage_mask = 1;
    f.program_shaders[{program, 0}] = {sizeof(asagiri_shader), kVersion, kCaptureVertex,
                                       std::size(kCaptureVertex), &xfb, sizeof(xfb)};
    // kCaptureVertex maps (x,y) to (x/2+1/4,y/2). Include the indexed
    // quad's sentinel vertex and a final vertex to complete the triangle.
    constexpr float vertices[][2] = {{-0.5f, 0}, {-2.5f, 2}, {1.5f, 2}, {1.5f, -2}, {-2.5f, -2}, {-0.5f, 0}};
    f.memory[input].resize(sizeof(vertices));
    std::memcpy(f.memory[input].data(), vertices, sizeof(vertices));
    f.memory[kCaptureOutput].resize(sizeof(vertices));
    f.memory[kControl].resize(20);
    append(list, {kNvnOpSetRaster, 32, 16, 16, 1, 1, 0, 0, kNativeVersion, 16, 1, 1});
    append(list, {kNvnOpBindProgram, 784, 744, 40, program, 0, 1, 0, 1, 1});
    list.resize(list.size() + 744 / 4 - 6);
    append(list, {kNativeVersion, 40, program, 0, 1, 1, 1, 0, 1, 0});
    // The preceding quad established the same vec2 input format and stride.
    append(list, {kNvnOpBindBuffer, 32, 32, 0, 2, 0, 0, 0, input, 0, sizeof(vertices), 0,
                  kNvnOpBindBuffer, 32, 32, 0, 3, 0, 0, 0, kCaptureOutput, 0, sizeof(vertices), 0,
                  kNvnOpTransformFeedback, 16, 16, 0, 0, 0, kControl, 0,
                  kNvnOpDraw, 40, 40, 0, 0, 4, 0, 6, 0, 0, 0, 0, 0, 1,
                  kNvnOpTransformFeedback, 16, 16, 0, 1, 0, kControl, 0,
                  kNvnOpSetRaster, 32, 16, 16, 1, 0, 0, 0, kNativeVersion, 16, 1, 0});
}

static void stress() {
    Fixture f;
    check(f.init(), "T10 fixture");
    setup(f);
    observe(f.instance);
    auto list = compute_draw(f);
    VertexInput vb = kFloat;
    if (f.ctx.transformFeedback) {
        capture(f, list);
        vb.address = kCaptureOutput;
    }
    // Counter writes share a 4 KiB page with the first dynamic UBO.
    f.memory[kUniform].resize(128);
    append(list, {kNvnOpReportCounter, 16, 16, 0, 1, 0, kUniform + 64, 0,
                  kNvnOpReportValue, 16, 16, 0, 42, 0, kUniform + 80, 0});
    append(list, draw(0, vb));
    for (unsigned i = 0; i < 6; ++i) {
        const auto address = 0xc00000u + 0x20000u * i;
        f.memory[address] = f.memory[kUniform];
        append(list, draw(0, vb, address));
    }
    constexpr uint32_t short_cb = 0x700024;
    f.memory[short_cb].resize(4);
    std::memcpy(f.memory[short_cb].data(), f.memory[kUniform].data(), 4);
    append(list, draw(0, vb, short_cb, 4));
    for (unsigned frame = 0; frame < 8; ++frame) {
        if (frame == 3) {
            auto rejected = list;
            append(rejected, {kNvnOpReportCounter, 16, 16, 0, 1, 0, 0, 0});
            const auto notifications = f.written.size();
            f.memory[short_cb][3] = 0;
            check(!f.submit(rejected) && f.written.size() == notifications, "T10 rejected batch stays unpublished");
            f.memory[short_cb][3] = 0xbf;
        }
        counts = {};
        check(f.submit(list, kTarget) && verify(f, 0), "T10 combined frame pixels");
        asagiri_test_wait_retired(f.instance);
        check(!counts.in_pass_barriers && (!f.ctx.transformFeedback || counts.feedback_barriers),
              "T10 ordered XFB vertex fetch");
        if (f.ctx.transformFeedback) {
            const asagiri_range control{sizeof(control), kVersion, kControl, 20};
            check(asagiri_range_need_read(f.instance, &control) == ASAGIRI_RESULT_OK, "T10 XFB control readback");
            const uint32_t expected[] = {8, 48, 0, 0, 0};
            check(!std::memcmp(f.memory[kControl].data(), expected, sizeof(expected)), "T10 captured six vertices");
        }
    }
    const asagiri_range value{sizeof(value), kVersion, kUniform + 80, 4};
    check(asagiri_range_need_read(f.instance, &value) == ASAGIRI_RESULT_OK &&
          f.memory[kUniform][80] == 42, "T10 neighboring counter owner");
}

static void profile() {
    using namespace asagiri_res;
    Profile p;
    auto batch = std::make_unique<Batch>();
    batch->plan.profile = &p;
    batch->plan.padded_slots = 7;
    batch->plan.padded_upload_bytes = 3072;
    batch->flush_profile_ticks();
    batch->plan.padded_slots = 2;
    batch->plan.padded_upload_bytes = 1024;
    batch->flush_profile_ticks();
    p.frames = 2;
    std::string line;
    p.report(Profile::Clock::now(), Profile::fast_now(), false,
             [](void* data, asagiri_log_level, const char* message) { *static_cast<std::string*>(data) = message; },
             &line);
    check(line.find("padded_up_kb=2.0 padded_slots=7") != std::string::npos &&
          !p.padded_upload_bytes && p.padded_slots == 7, "T10 padded upload average and slot high water mark");
}

void run() {
    profile();
    hazards();
    regions();
    stress();
}
} // namespace wave15_record

int main() {
#ifdef _WIN32
    _putenv_s("ASAGIRI_PROFILE", "1");
#else
    setenv("ASAGIRI_PROFILE", "1", 1);
#endif
    wave15_ubo::run();
    wave15_pages::run();
    wave15_record::run();
}
