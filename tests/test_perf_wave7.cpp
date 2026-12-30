// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "backend.h"
#include "textured_fixture.h"
#include "record_counts.h"
#include "profile.h"

#include <cstdlib>

const asagiri_res::Profile* asagiri_test_profile(asagiri*);

namespace {
void check(bool ok, const char* why) {
    if (!ok) { std::fprintf(stderr, "wave7: %s\n", why); std::abort(); }
}

// glslang -V -Os -g0 dual.frag
#if 0
#version 450
layout(location=0) in vec2 uv;
layout(location=0) out vec4 color;
layout(set=1,binding=3) uniform A { vec4 a; };
layout(set=1,binding=5) uniform B { vec4 b; };
void main() {
    color = b.z == 0.75 && uv.x < 100 ? a : vec4(0,0,1,1);
}
#endif
constexpr uint32_t kDual[] = {
    0x07230203, 0x00010000, 0x0008000b, 0x00000033, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0007000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x00000009, 0x0000001b, 0x00030010,
    0x00000004, 0x00000007, 0x00040047, 0x00000009, 0x0000001e, 0x00000000, 0x00030047, 0x0000000b,
    0x00000002, 0x00050048, 0x0000000b, 0x00000000, 0x00000023, 0x00000000, 0x00040047, 0x0000000d,
    0x00000021, 0x00000005, 0x00040047, 0x0000000d, 0x00000022, 0x00000001, 0x00040047, 0x0000001b,
    0x0000001e, 0x00000000, 0x00030047, 0x00000027, 0x00000002, 0x00050048, 0x00000027, 0x00000000,
    0x00000023, 0x00000000, 0x00040047, 0x00000029, 0x00000021, 0x00000003, 0x00040047, 0x00000029,
    0x00000022, 0x00000001, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016,
    0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000004, 0x00040020, 0x00000008,
    0x00000003, 0x00000007, 0x0004003b, 0x00000008, 0x00000009, 0x00000003, 0x00020014, 0x0000000a,
    0x0003001e, 0x0000000b, 0x00000007, 0x00040020, 0x0000000c, 0x00000002, 0x0000000b, 0x0004003b,
    0x0000000c, 0x0000000d, 0x00000002, 0x00040015, 0x0000000e, 0x00000020, 0x00000001, 0x0004002b,
    0x0000000e, 0x0000000f, 0x00000000, 0x00040015, 0x00000010, 0x00000020, 0x00000000, 0x0004002b,
    0x00000010, 0x00000011, 0x00000002, 0x00040020, 0x00000012, 0x00000002, 0x00000006, 0x0004002b,
    0x00000006, 0x00000015, 0x3f400000, 0x00040017, 0x00000019, 0x00000006, 0x00000002, 0x00040020,
    0x0000001a, 0x00000001, 0x00000019, 0x0004003b, 0x0000001a, 0x0000001b, 0x00000001, 0x0004002b,
    0x00000010, 0x0000001c, 0x00000000, 0x00040020, 0x0000001d, 0x00000001, 0x00000006, 0x0004002b,
    0x00000006, 0x00000020, 0x42c80000, 0x0003001e, 0x00000027, 0x00000007, 0x00040020, 0x00000028,
    0x00000002, 0x00000027, 0x0004003b, 0x00000028, 0x00000029, 0x00000002, 0x00040020, 0x0000002a,
    0x00000002, 0x00000007, 0x0004002b, 0x00000006, 0x0000002e, 0x00000000, 0x0004002b, 0x00000006,
    0x0000002f, 0x3f800000, 0x0007002c, 0x00000007, 0x00000030, 0x0000002e, 0x0000002e, 0x0000002f,
    0x0000002f, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005,
    0x00060041, 0x00000012, 0x00000013, 0x0000000d, 0x0000000f, 0x00000011, 0x0004003d, 0x00000006,
    0x00000014, 0x00000013, 0x000500b4, 0x0000000a, 0x00000016, 0x00000014, 0x00000015, 0x000300f7,
    0x00000018, 0x00000000, 0x000400fa, 0x00000016, 0x00000017, 0x00000018, 0x000200f8, 0x00000017,
    0x00050041, 0x0000001d, 0x0000001e, 0x0000001b, 0x0000001c, 0x0004003d, 0x00000006, 0x0000001f,
    0x0000001e, 0x000500b8, 0x0000000a, 0x00000021, 0x0000001f, 0x00000020, 0x000200f9, 0x00000018,
    0x000200f8, 0x00000018, 0x000700f5, 0x0000000a, 0x00000022, 0x00000016, 0x00000005, 0x00000021,
    0x00000017, 0x000300f7, 0x00000026, 0x00000000, 0x000400fa, 0x00000022, 0x00000025, 0x0000002d,
    0x000200f8, 0x00000025, 0x00050041, 0x0000002a, 0x0000002b, 0x00000029, 0x0000000f, 0x0004003d,
    0x00000007, 0x0000002c, 0x0000002b, 0x000200f9, 0x00000026, 0x000200f8, 0x0000002d, 0x000200f9,
    0x00000026, 0x000200f8, 0x00000026, 0x000700f5, 0x00000007, 0x00000032, 0x0000002c, 0x00000025,
    0x00000030, 0x0000002d, 0x0003003e, 0x00000009, 0x00000032, 0x000100fd, 0x00010038,
};

Bindings<6> layout(uint32_t stage) {
    Bindings<6> result{};
    result.header = {sizeof(asagiri_binding_layout), kVersion, stage, stage, 6, sizeof(asagiri_binding_entry), 1, 1};
    unsigned i = 0;
    for (uint32_t slot : {5, 3, 8, 7, 4, 6}) {
        result.entries[i++] = {slot, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, ASAGIRI_BINDING_CB, slot, 16, 0, 0};
    }
    return result;
}

void texture_writes() {
    static unsigned reads;
    constexpr uint32_t alternate = kTexture + 4096;
    Fixture f;
    auto lookup = [](void* user, uint64_t address, uint64_t size) {
        auto* bytes = Fixture::find(user, address, size);
        if (address == kTexTable + 32 && size == 32 && ++reads == 2) {
            // Expose the copied TIC to the host on the first lookup after CopyBuffer.
            const uint32_t changed = alternate;
            std::memcpy(static_cast<uint8_t*>(bytes) + 4, &changed, 4);
        }
        return bytes;
    };
    check(f.init(nullptr, Fixture::ready, lookup), "texture fixture");
    setup(f);
    f.memory[alternate].assign(64, 255);
    constexpr uint32_t src = 0x600000, counter = 0x700000;
    f.memory[src].resize(4);
    std::memcpy(f.memory[src].data(), &alternate, 4);
    f.memory[counter].resize(16);
    auto list = draw(0, kFloat);
    Words indexed(list.end() - 14, list.end());
    // First use owns the texture upload. The second draw populates the fragment memo.
    list.insert(list.end(), indexed.begin(), indexed.end());
    list.insert(list.end(), {kNvnOpReportCounter, 16, 16, 0, 16, 0, counter, 0});
    list.insert(list.end(), indexed.begin(), indexed.end());
    list.insert(list.end(), {kNvnOpCopyBuffer, 24, 24, 0, src, 0, kTexTable + 36, 0, 4, 0});
    list.insert(list.end(), indexed.begin(), indexed.end());
    check(f.submit(list, kTarget), "texture writes");
    const auto* profile = asagiri_test_profile(f.instance);
    check(profile && profile->memo_hit >= 4, "unrelated report preserves memo");
    check(reads == 2 && f.pixels.size() == kSide * kSide * 4 &&
          std::all_of(f.pixels.begin(), f.pixels.end(), [](auto v) { return v == 255; }), "changed TIC invalidates memo");
}

void dynamic_ubo(bool templates) {
    const auto vs = layout(0), fs = layout(1);
    Fixture f;
    check(f.init(), "fixture");
    setup(f);
    f.shaders[0] = {sizeof(asagiri_shader), kVersion, kQuadVertex, std::size(kQuadVertex), &vs, sizeof(vs)};
    f.shaders[1] = {sizeof(asagiri_shader), kVersion, kDual, std::size(kDual), &fs, sizeof(fs)};
    auto& vk = asagiri_test_loader(f.instance);
    if (!templates) { vk.createDescriptorUpdateTemplate = nullptr; }
    observe(f.instance);
    static PFN_vkCmdBindDescriptorSets bind;
    static PFN_vkCmdCopyBuffer copy;
    static unsigned binds[2];
    static bool war;
    binds[0] = binds[1] = 0;
    war = false;
    bind = vk.cmdBindDescriptorSets;
    copy = vk.cmdCopyBuffer;
    vk.cmdBindDescriptorSets = [](VkCommandBuffer cb, VkPipelineBindPoint point, VkPipelineLayout pl, uint32_t first,
                                  uint32_t n, const VkDescriptorSet* sets, uint32_t count, const uint32_t* offsets) {
        check(first < 2 && n == 1 && count == 4, "four dynamic offsets per stage");
        ++binds[first];
        bind(cb, point, pl, first, n, sets, count, offsets);
    };
    vk.cmdCopyBuffer = [](VkCommandBuffer cb, VkBuffer src, VkBuffer dst, uint32_t n, const VkBufferCopy* regions) {
        if (counts.begin) { war = counts.graphics_to_transfer != 0; }
        copy(cb, src, dst, n, regions);
    };
    constexpr uint32_t red = 0x600100, green = red + 256, sentinel = green + 256;
    auto uniform = [&](uint32_t address, std::array<float, 4> value) {
        auto& bytes = f.memory[address];
        bytes.resize(sizeof(value));
        std::memcpy(bytes.data(), value.data(), sizeof(value));
    };
    uniform(red, {1, 0, 0, 1});
    uniform(green, {0, 1, 0, 1});
    uniform(sentinel, {0, 0, 0.75f, 1});
    auto list = draw(0, kFloat);
    Words indexed(list.end() - 14, list.end());
    list.resize(list.size() - 14);
    list.insert(list.end(), {kNvnOpBindBuffer, 32, 32, 0, 0, 1, 2, 0, sentinel, 0, 16, 0});
    for (auto address : {red, green}) {
        list.insert(list.end(), {kNvnOpBindBuffer, 32, 32, 0, 0, 1, 0, 0, address, 0, 16, 0});
        list.insert(list.end(), {kNvnOpSetScissor, 24, 24, 0, 0, address == red ? 0u : kSide / 2, 0, kSide / 2, kSide, 0});
        list.insert(list.end(), indexed.begin(), indexed.end());
    }
    list.insert(list.end(), {kNvnOpCopyBuffer, 24, 24, 0, red, 0, green, 0, 16, 0});
    check(f.submit(list, kTarget), "submit");
    asagiri_test_wait_retired(f.instance);
    check(war, "barrier before overwriting second dynamic uniform");
    check(f.pixels.size() == kSide * kSide * 4, "read pixels");
    for (unsigned i = 0; i < kSide * kSide; ++i) {
        const Pixel expected = i % kSide < kSide / 2 ? Pixel{255, 0, 0, 255} : Pixel{0, 255, 0, 255};
        check(!std::memcmp(f.pixels.data() + 4 * i, expected.data(), 4), "dynamic binding order and offsets");
    }
    const auto* profile = asagiri_test_profile(f.instance);
    check(profile && profile->memo_hit >= 2 && profile->rec_set_hit >= 2, "both stages hit");
    check(binds[0] == 1 && binds[1] == 2 && counts.update == 2 && counts.allocate == 2, "reuse descriptor sets");
}
} // namespace

namespace asagiri_res {
struct PrepareTest {
    static void bank0(Fixture& f) {
        asagiri_create_info info{};
        info.host_memory_type_index = f.host_type;
        asagiri_objects::Cache objects;
        Backend backend;
        backend.init(f.ctx.device, f.ctx.vk.loader, info, objects);
        Batch b;
        b.plan.serial = 1;
        State state{};
        state.bindings.active_program[0] = {1, 0, 1, 1, 1};
        asagiri_program_desc program{};
        program.stage_mask = 1;
        b.objects[{ASAGIRI_OBJECT_PROGRAM, 1, 1}] = std::make_shared<asagiri_objects::Payload>(program);
        auto shader = std::make_shared<asagiri_vk::CachedShader>();
        b.shaders[{1, 1, 0, 0}] = shader;
        shader->bindings.uses_bank0 = shader->bindings.memo_eligible = true;
        shader->bindings.entries = {{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, ASAGIRI_BINDING_CB, 0, 2048, 0, 0}};
        auto issue = [&](uint32_t base) {
            Work work;
            asagiri_op::Draw d{};
            d.kind = asagiri_vk::kDrawKindBaseVertex;
            d.base_vertex = base;
            std::string error;
            check(backend.prepare_stage(b, work, state, 0, &d, error), "prepare driver constants");
            uint32_t value;
            std::memcpy(&value, b.prep_cache.driver_cb.slice.mapped + 0x640, sizeof(value));
            check(value == base, "base vertex in bank zero");
            return b.stages.back().memo_id;
        };
        auto id = issue(4);
        check(id && issue(4) == id && issue(8) != id, "base vertex memo key");
        backend.finish(b, false);
        b.stage_memo_epoch = UINT32_MAX;
        b.reset();
        check(b.stage_memo_epoch == 1 && b.stage_memo[0].empty(), "memo epoch wrap");
    }
};
} // namespace asagiri_res

int main() {
#ifdef _WIN32
    _putenv_s("ASAGIRI_PROFILE", "1");
#else
    setenv("ASAGIRI_PROFILE", "1", 1);
#endif
    VkDeviceSize base;
    uint32_t offset;
    asagiri_res::split_dynamic_offset(0x200000100ull, base, offset);
    check(base == 0x200000000ull && offset == 256, "large device offset");
    texture_writes();
    dynamic_ubo(true);
    dynamic_ubo(false);
    Fixture f;
    check(f.init(), "bank zero fixture");
    asagiri_res::PrepareTest::bank0(f);
    setup(f);
    check(f.submit(draw(0, kFloat), kTarget) && verify(f, 0), "textured baseline");
}
