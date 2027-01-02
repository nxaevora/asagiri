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
layout(set=1,binding=7) uniform A { vec4 a; };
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
    0x00000023, 0x00000000, 0x00040047, 0x00000029, 0x00000021, 0x00000007, 0x00040047, 0x00000029,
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

// glslang -V -Os -g0 mat.frag
#if 0
#version 450
layout(location=0) in vec2 uv;
layout(location=0) out vec4 color;
layout(set=1,binding=3) uniform Tint { vec4 tint; };
layout(set=1,binding=34) uniform sampler2D tex;
void main() { color = texture(tex, uv) * tint; }
#endif
constexpr uint32_t kMaterial[] = {
    0x07230203, 0x00010000, 0x0008000b, 0x0000001d, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0007000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x00000009, 0x00000011, 0x00030010,
    0x00000004, 0x00000007, 0x00040047, 0x00000009, 0x0000001e, 0x00000000, 0x00040047, 0x0000000d,
    0x00000021, 0x00000022, 0x00040047, 0x0000000d, 0x00000022, 0x00000001, 0x00040047, 0x00000011,
    0x0000001e, 0x00000000, 0x00030047, 0x00000014, 0x00000002, 0x00050048, 0x00000014, 0x00000000,
    0x00000023, 0x00000000, 0x00040047, 0x00000016, 0x00000021, 0x00000003, 0x00040047, 0x00000016,
    0x00000022, 0x00000001, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016,
    0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000004, 0x00040020, 0x00000008,
    0x00000003, 0x00000007, 0x0004003b, 0x00000008, 0x00000009, 0x00000003, 0x00090019, 0x0000000a,
    0x00000006, 0x00000001, 0x00000000, 0x00000000, 0x00000000, 0x00000001, 0x00000000, 0x0003001b,
    0x0000000b, 0x0000000a, 0x00040020, 0x0000000c, 0x00000000, 0x0000000b, 0x0004003b, 0x0000000c,
    0x0000000d, 0x00000000, 0x00040017, 0x0000000f, 0x00000006, 0x00000002, 0x00040020, 0x00000010,
    0x00000001, 0x0000000f, 0x0004003b, 0x00000010, 0x00000011, 0x00000001, 0x0003001e, 0x00000014,
    0x00000007, 0x00040020, 0x00000015, 0x00000002, 0x00000014, 0x0004003b, 0x00000015, 0x00000016,
    0x00000002, 0x00040015, 0x00000017, 0x00000020, 0x00000001, 0x0004002b, 0x00000017, 0x00000018,
    0x00000000, 0x00040020, 0x00000019, 0x00000002, 0x00000007, 0x00050036, 0x00000002, 0x00000004,
    0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003d, 0x0000000b, 0x0000000e, 0x0000000d,
    0x0004003d, 0x0000000f, 0x00000012, 0x00000011, 0x00050057, 0x00000007, 0x00000013, 0x0000000e,
    0x00000012, 0x00050041, 0x00000019, 0x0000001a, 0x00000016, 0x00000018, 0x0004003d, 0x00000007,
    0x0000001b, 0x0000001a, 0x00050085, 0x00000007, 0x0000001c, 0x00000013, 0x0000001b, 0x0003003e,
    0x00000009, 0x0000001c, 0x000100fd, 0x00010038,
};

void bindless_material() {
    Fixture f;
    check(f.init(), "material fixture");
    setup(f);
    // Both handle banks also have dynamic descriptors. Only their handle words select the texture.
    constexpr Bindings<4> fs{
        {sizeof(asagiri_binding_layout), kVersion, 1, 1, 4, sizeof(asagiri_binding_entry), 1, 1},
        {{3, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, ASAGIRI_BINDING_CB, 3, 16, 0, 0},
         {4, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, ASAGIRI_BINDING_CB, 4, 16, 0, 0},
         {5, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, ASAGIRI_BINDING_CB, 5, 16, 0, 0},
         {34, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, ASAGIRI_BINDING_TEX, 4, 2, 5,
          (1u << 16) | (1u << 20) | (1u << 21) | 3}},
    };
    f.shaders[1] = {sizeof(asagiri_shader), kVersion, kMaterial, std::size(kMaterial), &fs, sizeof(fs)};
    constexpr uint32_t second = kTexture + 4096;
    auto& table = f.memory[kTexTable];
    std::memcpy(table.data(), table.data() + 32, 32);
    std::memcpy(table.data() + 4, &second, 4);
    f.memory[kTexture].assign(64, 255);
    f.memory[second].assign(64, 0);
    for (unsigned i = 3; i < 64; i += 4) { f.memory[second][i] = 255; }

    constexpr uint32_t red = 0x600000, green = red + 256, m1 = green + 256, m2 = m1 + 256, sampler = m2 + 256;
    constexpr uint32_t same = sampler + 256;
    for (auto addr : {red, green, m1, m2, sampler, same}) { f.memory[addr].resize(256); }
    const float colors[][4] = {{1, 0, 0, 1}, {0, 1, 0, 1}};
    std::memcpy(f.memory[red].data(), colors[0], 16);
    std::memcpy(f.memory[green].data(), colors[1], 16);
    f.memory[m1][8] = f.memory[same][8] = 1;
    f.memory[sampler][14] = 16;

    auto list = draw(0, kFloat);
    const Words indexed(list.end() - 14, list.end());
    list.resize(list.size() - 14);
    auto bind = [&](uint32_t slot, uint32_t addr) {
        list.insert(list.end(), {kNvnOpBindBuffer, 32, 32, 0, 0, 1, slot, 0, addr, 0, 256, 0});
    };
    auto issue = [&](uint32_t x) {
        list.insert(list.end(), {kNvnOpSetScissor, 24, 24, 0, 0, x, 0, 16, kSide, 0});
        list.insert(list.end(), indexed.begin(), indexed.end());
    };
    bind(0, red);
    bind(1, m1);
    bind(2, sampler);
    issue(0); // First use uploads the texture.
    issue(16);
    bind(0, green);
    bind(1, same);
    issue(32);
    const auto original = list;
    bind(1, m2);
    issue(48);
    check(f.submit(list, kTarget), "draw bindless materials");
    asagiri_test_wait_retired(f.instance);
    const auto* profile = asagiri_test_profile(f.instance);
    check(profile && profile->memo_hit == 4 && profile->rec_set_hit >= 4, "reuse material with new tint");
    check(f.pixels.size() == kSide * kSide * 4, "material pixels");
    for (unsigned i = 0; i < kSide * kSide; ++i) {
        const auto x = i % kSide;
        const Pixel expected = x < 32 ? Pixel{255, 0, 0, 255} : x < 48 ? Pixel{0, 255, 0, 255} : Pixel{0, 0, 0, 255};
        check(!std::memcmp(f.pixels.data() + 4 * i, expected.data(), 4), "material address or tint changed");
    }
    for (auto addr : {same, sampler, m2}) {
        list = original;
        if (addr == m2) {
            // The primary word is already zero. A stale read returns the same
            // bits, so only the pre-lookup ownership check can reject this hit.
            bind(1, m2);
            issue(32);
            issue(32);
        }
        const auto offset = addr == sampler ? 12u : 8u;
        list.insert(list.end(), {kNvnOpUpdateUniform, 32, 32, 0, addr, 0, 256, offset, 1, 0, 0, 0});
        issue(48);
        check(!f.submit(list), "reject GPU-written bindless handle");
    }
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
        check(first + n <= 2 && n && count == 4 * n, "four dynamic offsets per stage");
        for (uint32_t i = first; i < first + n; ++i) { ++binds[i]; }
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
        list.insert(list.end(), {kNvnOpBindBuffer, 32, 32, 0, 0, 1, 4, 0, address, 0, 16, 0});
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
    static void pin_hints() {
        using namespace asagiri_objects;
        struct Engine {
            std::vector<std::pair<uint64_t, uint64_t>> calls;
            asagiri_texture_desc desc{};
            uint64_t reject = 0;
        };
        auto exercise = [](bool wide, bool diagnose, uint64_t stride) {
            Engine engine;
            Cache objects;
            auto backend = std::make_unique<Backend>();
            backend->objects_ = &objects;
            backend->user_ = &engine;
            backend->callbacks_.object_find = [](void* user, uint64_t address, uint64_t gen, asagiri_object_desc* out) {
                auto& e = *static_cast<Engine*>(user);
                e.calls.emplace_back(address, gen);
                if (address == e.reject) { return false; }
                e.desc.size = sizeof(e.desc);
                e.desc.version = ASAGIRI_INTERFACE_VERSION;
                e.desc.address = address;
                e.desc.pool = 0x7000;
                e.desc.pool_generation = 1;
                e.desc.width = uint32_t(e.calls.size());
                out->kind = ASAGIRI_OBJECT_TEXTURE;
                out->data = &e.desc;
                out->data_size = sizeof(e.desc);
                return true;
            };
            auto storage = std::make_unique<Batch>();
            auto& b = *storage;
            const auto bytes = b.arena_bytes();
            if (wide) { b.wide_pins = std::make_unique<PinCache>(); }
            check(b.arena_bytes() == bytes + (wide ? sizeof(PinCache) : 0), "pin arena charge");
            if (diagnose) {
                b.pin_diag = std::make_unique<PinDiag>();
                if (wide) { b.wide_pins->history = std::make_unique<PinCache::History>(); }
            }
            std::string error;
            auto pin = [&](Identity id) {
                error.clear();
                const auto* p = backend->pin_payload(b, id, error);
                if (p) { check(b.objects.contains(id) && p == b.objects.at(id).get(), "exact snapshot identity"); }
                return p;
            };
            constexpr Identity a{ASAGIRI_OBJECT_TEXTURE, 0x100000, 1};
            for (unsigned pass = 0; pass < 3; ++pass) {
                for (unsigned i = 0; i < 803; ++i) {
                    const Identity id{a.kind, a.address + stride * i, 1};
                    const auto* p = pin(id);
                    check(p && std::get<asagiri_texture_desc>(*p).width == i + 1, "stable payload");
                }
            }
            check(engine.calls.size() == 803 && b.objects.size() == 803, "one lookup per identity");
            if (diagnose) {
                const auto& c = b.pin_diag->kinds[a.kind];
                check(c.reconciled() && c.lookup == 803 && c.attempts() == 2409, "pin traffic reconciles");
                check(wide ? c.hit == 1606 && !c.snapshot : c.replaced_snapshot > 1500, "working set reuse");
            }
            auto retained = b.objects.at(a);
            objects.notify({sizeof(asagiri_object_event), ASAGIRI_INTERFACE_VERSION,
                            ASAGIRI_OBJECT_POOL, 0x7000, 1}, true);
            check(pin(a) == retained.get(), "in-flight snapshot survives pool notification");
            b.reset();
            check(pin(a) != retained.get() && engine.calls.size() == 804, "pool revision after recycle");
            check(std::get<asagiri_texture_desc>(*retained).width == 1, "retained payload unchanged");
            b.reset();

            // Three keys deliberately share a set. A failed third lookup must
            // not evict either resident. A successful one replaces the LRU.
            auto collision = [&](Identity id) {
                while (PinCache::index(id) != PinCache::index(a)) { ++id.address; }
                return id;
            };
            const auto second = collision({a.kind, a.address + 1, 1});
            const auto third = collision({a.kind, second.address + 1, 1});
            check(pin(a) && pin(second) && pin(a), "colliding identities");
            engine.reject = third.address;
            check(!pin(third) && error == "object_find failed", "first failure");
            check(pin(second) && pin(a), "both residents survive failed lookup");
            engine.reject = 0;
            check(pin(third) && pin(a) && pin(second), "replacement and snapshot recovery");
            if (wide && diagnose) {
                const auto& c = b.pin_diag->kinds[a.kind];
                check(c.hit == 4 && c.failure == 1 && c.replaced_snapshot == 1 && c.reconciled(), "LRU accounting");
            }
            check(!pin({a.kind, 0, 1}) && error == "missing object address or generation", "invalid address");
            check(!pin({a.kind, a.address, 0}) && error == "missing object address or generation", "invalid generation");
            if (wide) {
                auto& slot = b.wide_pins->sets[PinCache::index(a)].ways[0];
                const auto other = b.objects.at(second).get();
                for (const auto wrong : {Identity{a.kind, a.address, 2}, Identity{ASAGIRI_OBJECT_SYNC, a.address, 1}}) {
                    slot = {wrong.address, wrong.generation, other, wrong.kind, b.pin_cache_epoch};
                    check(pin(a) == b.objects.at(a).get(), "kind and generation checked on collision");
                }
            }
            asagiri_program_desc program{};
            program.stage_mask = 1;
            const Identity key{ASAGIRI_OBJECT_PROGRAM, 1, 1};
            b.objects.sparse[key] = std::make_shared<Payload>(program);
            check(pin(key) && !backend->capture_program(b, {1, 42, 1, 1, 1}, error) &&
                  error == "recorded program revision or stage mask mismatch", "program revision after hit");
            auto before = b.objects.at(key);
            if (wide) {
                const auto& slot = b.wide_pins->sets[PinCache::index(key)].ways[0];
                const auto epoch = slot.epoch;
                b.reset();
                check(epoch && slot.epoch == epoch && b.pin_cache_epoch != epoch, "no clear on ordinary recycle");
            }
            b.pin_cache_epoch = UINT32_MAX;
            b.reset();
            if (wide) {
                for (const auto& set : b.wide_pins->sets) {
                    check(!set.ways[0].epoch && !set.ways[1].epoch, "both ways cleared on epoch wrap");
                }
            }
            b.objects.sparse[key] = std::make_shared<Payload>(program);
            check(pin(key) != before.get(), "fresh payload after wrap");
            return engine.calls;
        };
        for (uint64_t stride : {256u, 4096u, 8192u}) {
            const auto baseline = exercise(false, true, stride);
            check(baseline == exercise(true, true, stride) && baseline == exercise(true, false, stride),
                  "identical callback order");
        }
    }

    static void bank0(Fixture& f) {
        asagiri_create_info info{};
        info.host_memory_type_index = f.host_type;
        asagiri_objects::Cache objects;
        Backend backend;
        backend.init(f.ctx.device, f.ctx.vk.loader, info, objects);
        Batch b;
        b.plan.serial = 1;
        State state{};
        // Keep this test on the staging path, including the transient memo arena.
        state.bindings.set_buffer(1, 0, 0, 0x1000, 256);
        state.bindings.active_program[0] = {1, 0, 1, 1, 1};
        asagiri_program_desc program{};
        program.stage_mask = 1;
        b.objects.sparse[{ASAGIRI_OBJECT_PROGRAM, 1, 1}] = std::make_shared<asagiri_objects::Payload>(program);
        auto shader = std::make_shared<asagiri_vk::CachedShader>();
        b.shaders[{1, 1, 0, 0}] = shader;
        shader->bindings.uses_bank0 = shader->bindings.memo_eligible = true;
        shader->bindings.entries = {{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, ASAGIRI_BINDING_CB, 0, 2048, 0, 0}};
        auto issue = [&](uint32_t base, bool reused = false) {
            Work work;
            asagiri_op::Draw d{};
            d.kind = asagiri_vk::kDrawKindBaseVertex;
            d.base_vertex = base;
            std::string error;
            check(backend.prepare_stage(b, work, state, 0, &d, error), "prepare driver constants");
            if (reused) { return b.stages.back().memo_id; }
            uint32_t value;
            std::memcpy(&value, b.prep_cache.driver_cb.slice.mapped + 0x640, sizeof(value));
            check(value == base, "base vertex in bank zero");
            return b.stages.back().memo_id;
        };
        const asagiri_objects::Identity key{ASAGIRI_OBJECT_PROGRAM, 1, 1};
        const auto original = b.objects.at(key);
        check(!b.pin_diag, "pin diagnostics default off");
        b.pin_diag = std::make_unique<asagiri_objects::PinDiag>();
        std::string error;
        check(backend.pin_payload(b, key, error) == original.get() &&
              backend.pin_payload(b, key, error) == original.get(), "repeated pin");
        check(std::any_of(b.pin_cache.begin(), b.pin_cache.end(), [&](const auto& slot) {
            return slot.epoch == b.pin_cache_epoch && slot.payload == original.get();
        }), "pin cached");
        // Kind is in the low bits of the hash. Same address and generation
        // across kinds exercise replacement without probing for a collision.
        const asagiri_objects::Identity sync{ASAGIRI_OBJECT_SYNC, key.address, key.generation};
        b.objects.sparse[sync] = std::make_shared<asagiri_objects::Payload>(asagiri_sync_desc{});
        check(backend.pin_payload(b, sync, error) == b.objects.at(sync).get() &&
              backend.pin_payload(b, key, error) == original.get(), "alternating collision");
        const auto& pins = b.pin_diag->kinds[key.kind];
        check(pins.empty == 1 && pins.hit == 1 && pins.replacement == 1 && pins.snapshot == 2 &&
              pins.recent == 1 && pins.replaced_snapshot == 1 && pins.reconciled(), "program hint counts");
        check(b.pin_diag->kinds[sync.kind].replacement == 1 && b.pin_diag->sequence == 4, "sync hint counts");
        check(!backend.capture_program(b, {1, 42, 1, 1, 1}, error) && pins.program_reject == 1,
              "revision mismatch after hint hit");
        error.clear();
        auto id = issue(4);
        check(id && issue(4) == id && issue(8) != id, "base vertex memo key");
        // Find two draw bases in one set without assuming a particular hash value.
        auto& table = backend.persist_stage_memo_[0];
        check(table.size() == 4096, "four ways per set");
        bool collided = false;
        for (uint32_t base = 10; base < 2059 && !collided; ++base) {
            const auto fresh = issue(base);
            for (size_t i = 0; i < table.size(); i += 4) {
                const auto& a = table[i];
                const auto& other = table[i + 1];
                if (!a.id || other.id != fresh) { continue; }
                const auto prior = a.id;
                const auto prior_base = uint32_t(backend.transient_keys_.keys[a.key_begin + 2] >> 32);
                check(issue(prior_base, true) == prior && issue(base, true) == fresh, "both ways resident");
                collided = true;
                break;
            }
        }
        check(collided, "exercise a memo collision");
        backend.finish(b, false);
        b.stage_memo_epoch = UINT32_MAX;
        backend.rollback_textures();
        b.reset();
        check(b.stage_memo_epoch == 1 && backend.persist_stage_memo_[0].empty(), "memo epoch wrap");
        auto replacement = std::make_shared<asagiri_objects::Payload>(program);
        b.objects.sparse[key] = replacement;
        check(backend.pin_payload(b, key, error) == replacement.get(), "pin refreshed after reset");
        check(b.pin_diag->sequence == 1 && b.pin_diag->kinds[key.kind].stale == 1 &&
              b.pin_diag->kinds[key.kind].attempts() == 1, "reset clears counts but records stale hint");
        b.pin_cache_epoch = UINT32_MAX;
        b.reset();
        check(b.pin_cache_epoch == 1 && std::none_of(b.pin_cache.begin(), b.pin_cache.end(),
              [](const auto& slot) { return slot.payload; }), "pin epoch wrap");
    }
};
} // namespace asagiri_res

int main() {
#ifdef _WIN32
    _putenv_s("ASAGIRI_PROFILE", "1");
#else
    setenv("ASAGIRI_PROFILE", "1", 1);
#endif
    asagiri_res::PrepareTest::pin_hints();
    VkDeviceSize base;
    uint32_t offset;
    asagiri_res::split_dynamic_offset(0x200000100ull, base, offset);
    check(base == 0x200000000ull && offset == 256, "large device offset");
    bindless_material();
    texture_writes();
    dynamic_ubo(true);
    dynamic_ubo(false);
    Fixture f;
    check(f.init(), "bank zero fixture");
    asagiri_res::PrepareTest::bank0(f);
    setup(f);
    check(f.submit(draw(0, kFloat), kTarget) && verify(f, 0), "textured baseline");
}
