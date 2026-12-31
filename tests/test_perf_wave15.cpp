// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "backend.h"
#include "record_counts.h"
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

void run() {
    persistence();
    sharing();
    eviction();
    rollback(false);
    rollback(true);
    overflow_ways();
}
} // namespace wave15_ubo

int main() {
#ifdef _WIN32
    _putenv_s("ASAGIRI_PROFILE", "1");
#else
    setenv("ASAGIRI_PROFILE", "1", 1);
#endif
    wave15_ubo::run();
}
