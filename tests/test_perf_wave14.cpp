// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "backend.h"
#include "record_counts.h"
#include "textured_fixture.h"

#include <cstdlib>

const asagiri_res::Backend& asagiri_test_backend(asagiri*);
const asagiri_res::SlotStageSetCache& asagiri_test_stage_sets(asagiri*, unsigned);
const asagiri_res::Profile* asagiri_test_profile(asagiri*);

namespace asagiri_res {
namespace {
// Synthetic FS. Generate with glslangValidator -V -Os -g0 and validate with spirv-val.
#if 0
#version 450
layout(set=1, binding=0) uniform CB0 {
    layout(offset=1296) uvec3 storage;
    layout(offset=1600) uvec2 bases;
};
layout(location=0) in vec2 uv;
layout(location=0) out vec4 color;
void main() {
    if (uv.x > 10.0) discard;
    color = vec4(bases, storage.z, 255.0) / 255.0;
}
#endif
constexpr uint32_t kDriverFragment[] = {
    0x07230203, 0x00010000, 0x0008000b, 0x00000032, 0x00000000, 0x00020011, 0x00000001, 0x0006000b, 0x00000001,
    0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0007000f, 0x00000004,
    0x00000004, 0x6e69616d, 0x00000000, 0x00000009, 0x00000017, 0x00030010, 0x00000004, 0x00000007, 0x00040047,
    0x00000009, 0x0000001e, 0x00000000, 0x00040047, 0x00000017, 0x0000001e, 0x00000000, 0x00030047, 0x0000001a,
    0x00000002, 0x00050048, 0x0000001a, 0x00000000, 0x00000023, 0x00000510, 0x00050048, 0x0000001a, 0x00000001,
    0x00000023, 0x00000640, 0x00040047, 0x0000001c, 0x00000021, 0x00000000, 0x00040047, 0x0000001c, 0x00000022,
    0x00000001, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020,
    0x00040017, 0x00000007, 0x00000006, 0x00000002, 0x00040020, 0x00000008, 0x00000001, 0x00000007, 0x0004003b,
    0x00000008, 0x00000009, 0x00000001, 0x00040015, 0x0000000a, 0x00000020, 0x00000000, 0x0004002b, 0x0000000a,
    0x0000000b, 0x00000000, 0x00040020, 0x0000000c, 0x00000001, 0x00000006, 0x0004002b, 0x00000006, 0x0000000f,
    0x41200000, 0x00020014, 0x00000010, 0x00040017, 0x00000015, 0x00000006, 0x00000004, 0x00040020, 0x00000016,
    0x00000003, 0x00000015, 0x0004003b, 0x00000016, 0x00000017, 0x00000003, 0x00040017, 0x00000018, 0x0000000a,
    0x00000003, 0x00040017, 0x00000019, 0x0000000a, 0x00000002, 0x0004001e, 0x0000001a, 0x00000018, 0x00000019,
    0x00040020, 0x0000001b, 0x00000002, 0x0000001a, 0x0004003b, 0x0000001b, 0x0000001c, 0x00000002, 0x00040015,
    0x0000001d, 0x00000020, 0x00000001, 0x0004002b, 0x0000001d, 0x0000001e, 0x00000001, 0x00040020, 0x0000001f,
    0x00000002, 0x00000019, 0x0004002b, 0x0000001d, 0x00000023, 0x00000000, 0x0004002b, 0x0000000a, 0x00000024,
    0x00000002, 0x00040020, 0x00000025, 0x00000002, 0x0000000a, 0x0004002b, 0x00000006, 0x00000029, 0x437f0000,
    0x0004002b, 0x00000006, 0x00000030, 0x3b808081, 0x0007002c, 0x00000015, 0x00000031, 0x00000030, 0x00000030,
    0x00000030, 0x00000030, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005,
    0x00050041, 0x0000000c, 0x0000000d, 0x00000009, 0x0000000b, 0x0004003d, 0x00000006, 0x0000000e, 0x0000000d,
    0x000500ba, 0x00000010, 0x00000011, 0x0000000e, 0x0000000f, 0x000300f7, 0x00000013, 0x00000000, 0x000400fa,
    0x00000011, 0x00000012, 0x00000013, 0x000200f8, 0x00000012, 0x000100fc, 0x000200f8, 0x00000013, 0x00050041,
    0x0000001f, 0x00000020, 0x0000001c, 0x0000001e, 0x0004003d, 0x00000019, 0x00000021, 0x00000020, 0x00040070,
    0x00000007, 0x00000022, 0x00000021, 0x00060041, 0x00000025, 0x00000026, 0x0000001c, 0x00000023, 0x00000024,
    0x0004003d, 0x0000000a, 0x00000027, 0x00000026, 0x00040070, 0x00000006, 0x00000028, 0x00000027, 0x00050051,
    0x00000006, 0x0000002a, 0x00000022, 0x00000000, 0x00050051, 0x00000006, 0x0000002b, 0x00000022, 0x00000001,
    0x00070050, 0x00000015, 0x0000002c, 0x0000002a, 0x0000002b, 0x00000028, 0x00000029, 0x00050085, 0x00000015,
    0x0000002e, 0x0000002c, 0x00000031, 0x0003003e, 0x00000017, 0x0000002e, 0x000100fd, 0x00010038,
};

void check(bool ok, const char* why) {
    if (!ok) { std::fprintf(stderr, "wave14: %s\n", why); std::abort(); }
}

void init(Fixture& f) {
    check(f.init(), "fixture");
    setup(f);
    observe(f.instance);
    for (auto addr : {kVertices, kIndices, kUniform, kStorage}) { f.memory[addr].resize(4096); }
    std::memcpy(f.memory[kUniform].data() + 256, f.memory.at(kUniform + 256).data(), 16);
    f.memory.erase(kUniform + 256);
}

void submit(Fixture& f, const Words& list) {
    counts = {};
    check(f.submit(list, kTarget), "submit");
    asagiri_test_wait_retired(f.instance);
}

void warm(Fixture& f, const Words& list) {
    for (unsigned i = 0; i < 3; ++i) { submit(f, list); }
}

void hits(Fixture& f, const Words& list, unsigned draws = 1) {
    const auto& p = *asagiri_test_profile(f.instance);
    const auto miss = p.memo_miss.load(), hit = p.memo_hit.load(), sets = p.rec_set_hit.load();
    const auto first = p.miss_first_use.load(), updates = p.vk_updates.load();
    submit(f, list);
    check(p.memo_hit == hit + 2 * draws && p.memo_miss == miss, "both stages hit persistent memo");
    check(p.rec_set_hit == sets + 2 * draws && p.miss_first_use == first, "both stages hit warmed slot");
    check(p.vk_updates == updates && !counts.update, "no descriptor updates");
}

asagiri_vk::StageBindingMeta metadata(Fixture& f, uint32_t stage) {
    asagiri_vk::ShaderCache cache;
    asagiri_vk::ShaderSnapshot snapshot;
    asagiri_callbacks cb{};
    cb.shader_get = [](void* data, uint64_t, uint64_t, uint32_t s, asagiri_shader* out) {
        *out = static_cast<Fixture*>(data)->shaders.at(s);
        return ASAGIRI_RESULT_OK;
    };
    std::string error;
    auto shader = cache.capture({kProgram, 1, stage, 1}, cb, &f, snapshot, error);
    check(bool(shader), "capture");
    return shader->bindings;
}

void move_binding(Words& code, uint32_t from, uint32_t to) {
    for (size_t i = 5; i < code.size(); i += code[i] >> 16) {
        if (code[i] == ((4u << 16) | 71) && code[i + 2] == 33 && code[i + 3] == from) {
            code[i + 3] = to; // OpDecorate Binding
            return;
        }
    }
    check(false, "fixture binding");
}
} // namespace

struct Wave14Test {
    static const StageMemo& current(const Backend& b, unsigned stage) {
        const auto& table = b.persist_stage_memo_[stage];
        auto it = std::find_if(table.begin(), table.end(), [&](const StageMemo& m) {
            return m.persist_ok && m.validated_serial == b.serial;
        });
        check(it != table.end(), "persistent stage");
        return *it;
    }

    static void uniforms() {
        Fixture f;
        init(f);
        Bindings<6> layout{};
        layout.header = kVs.header;
        layout.header.entry_count = 6;
        constexpr uint32_t banks[] = {7, 4, 9, 3, 6, 5};
        for (unsigned i = 0; i < 6; ++i) {
            auto& e = layout.entries[i];
            e = kVs.entries[0];
            e.binding = e.source_bank = banks[i];
        }
        Words code(std::begin(kQuadVertex), std::end(kQuadVertex));
        move_binding(code, 3, 9);
        f.shaders[0] = {sizeof(asagiri_shader), kVersion, code.data(), code.size(), &layout, sizeof(layout)};
        const auto meta = metadata(f, 0);
        check(meta.dyn_cb_count == 4 && meta.static_ubo_mask == 3, "T1 only CB3 and CB4 are static");
        constexpr uint32_t expected[] = {5, 6, 7, 9};
        for (unsigned i = 0; i < 4; ++i) {
            check(meta.entries[meta.dyn_cb_entries[i]].binding == expected[i], "T1 dynamic offset order");
        }

        auto commands = [](uint32_t mode, uint32_t cb3 = kUniform) {
            auto list = draw(mode, kFloat);
            for (size_t i = 0; i < list.size(); i += 4 + list[i + 1] / 4) {
                if (list[i] == kNvnOpBindBuffer && !list[i + 4]) { list[i + 6] = 6; } // CB9
            }
            for (uint32_t slot = 0; slot < 5; ++slot) {
                list.insert(list.begin(), {kNvnOpBindBuffer, 32, 32, 0, 0, 0, slot, 0, slot ? kUniform : cb3, 0, 16, 0});
            }
            return list;
        };
        const auto a = commands(0), b = commands(1);
        warm(f, a);
        auto pair = a;
        pair.insert(pair.end(), b.begin(), b.end());
        hits(f, pair, 2);
        check(verify(f, 1), "T1 CB9 rotates within frame");
        hits(f, a);
        check(verify(f, 0), "T1 CB9 rotates across frames");
        hits(f, b);
        check(verify(f, 1), "T1 CB9 returns to second offset");

        // T4. Collide in the top 11 bits so a 2048-set two-way table would also thrash.
        const auto& backend = asagiri_test_backend(f.instance);
        const auto& memo = current(backend, 0);
        const auto* key = backend.persist_keys_.keys.data() + memo.key_begin;
        check(memo.key_words == 6 && key[2] == kUniform, "T4 static CB3 key");
        std::vector<uint32_t> ring{kUniform};
        for (uint32_t addr = 0x800000; ring.size() < 3 && addr < 0x40000000; addr += 4096) {
            uint64_t hash = 0;
            for (unsigned i = 0; i < memo.key_words; ++i) {
                hash = (hash ^ (i == 2 ? addr : key[i])) * 0x9e3779b185ebca87ull;
            }
            if ((hash >> 53) != (memo.hash >> 53)) { continue; }
            f.memory[addr] = f.memory[kUniform];
            ring.push_back(addr);
        }
        check(ring.size() == 3, "T4 find three colliding keys");
        for (auto addr : ring) { submit(f, commands(0, addr)); }
        for (auto addr : ring) {
            hits(f, commands(0, addr));
            check(verify(f, 0), "T4 rotating static ring");
        }
    }

    static void textures() {
        Fixture f;
        init(f);
        Bindings<27> layout{};
        layout.header = kFs.header;
        layout.header.entry_count = 27;
        layout.entries[0] = kFs.entries[0];
        for (unsigned i = 0; i < 24; ++i) {
            auto& e = layout.entries[i + 1];
            e = kFs.entries[1];
            e.binding += i;
            e.source_offset += 2 * i;
        }
        layout.entries[25] = kFs.entries[2];
        layout.entries[26] = kFs.entries[3];
        Words code(std::begin(kQuadFragment), std::end(kQuadFragment));
        move_binding(code, 34, 57); // Sample the 24th texture.
        f.shaders[1] = {sizeof(asagiri_shader), kVersion, code.data(), code.size(), &layout, sizeof(layout)};
        const auto meta = metadata(f, 1);
        check(meta.memo_tex_handles && meta.memo_tex_count == 24 && !meta.uses_bank2, "T2 memoize all 24 handles");

        auto& table = f.memory[kTexTable];
        f.pools[kTexPool].entry_count = 3;
        f.pools[kTexPool].byte_size = 96;
        table.resize(96);
        std::memcpy(table.data() + 64, table.data() + 32, 32);
        constexpr uint32_t alt = kTexture + 4096;
        constexpr Pixel gold{241, 204, 27, 255};
        f.memory[alt] = f.memory[kTexture];
        std::memcpy(f.memory[alt].data(), gold.data(), 4);
        std::memcpy(table.data() + 68, &alt, 4);
        auto commands = [](unsigned changed) {
            auto list = draw(0, kFloat);
            for (unsigned i = 1; i < 24; ++i) {
                const auto handle = (1u << 20) | (i == changed ? 2u : 1u);
                list.insert(list.begin(), {kNvnOpBindTexture, 24, 24, 0, 1, i, handle, 0, 0, 0});
            }
            return list;
        };
        const auto list = commands(0);
        warm(f, list);
        hits(f, list);
        check(verify(f, 0), "T2 original texture");
        const auto& p = *asagiri_test_profile(f.instance);
        for (unsigned i = 16; i < 24; ++i) {
            const auto miss = p.memo_miss.load();
            submit(f, commands(i));
            check(p.memo_miss == miss + 1, "T2 high handle invalidates only FS");
        }
        check(!std::memcmp(f.pixels.data(), gold.data(), 4), "T2 changed texture 24");
        const auto miss = p.memo_miss.load();
        const auto stale = p.m_stale.load();
        std::memcpy(table.data() + 68, &kTexture, 4); // silent TIC write
        submit(f, commands(23));
        check(p.memo_miss == miss + 1 && p.m_stale == stale + 1 && verify(f, 0), "T2 revalidate high TIC bytes");
    }

    static void driver() {
        Fixture f;
        init(f);
        // Keep the fixture quad but permit any base instance (make base == 7 compare base to itself).
        Words code(std::begin(kQuadVertex), std::end(kQuadVertex));
        for (size_t i = 5; i < code.size(); i += code[i] >> 16) {
            if (code[i] == ((5u << 16) | 170) && code[i + 4] == 0x3d) { code[i + 4] = code[i + 3]; }
        }
        f.shaders[0].spirv_words = code.data();
        auto* vertices = f.memory[kVertices].data();
        std::memcpy(vertices + 7 * 8, vertices + 8, 4 * 8);
        Bindings<1> fs{kFs.header, {{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, ASAGIRI_BINDING_CB, 0, 1616, 0, 0}}};
        fs.header.entry_count = 1;
        f.shaders[1] = {sizeof(asagiri_shader), kVersion, kDriverFragment, std::size(kDriverFragment), &fs, sizeof(fs)};
        auto commands = [](unsigned base, bool ssbo) {
            auto list = draw(0, kFloat);
            for (size_t i = 0; i < list.size(); i += 4 + list[i + 1] / 4) {
                if (list[i] != kNvnOpBindBuffer) { continue; }
                if (list[i + 4] == 1 && !ssbo) { list[i + 8] = list[i + 10] = 0; }
                if (list[i + 4] == 2) { list[i + 10] = 11 * 8; }
            }
            list[list.size() - 3] = 7;
            list[list.size() - 2] = base;
            return list;
        };
        auto pixels = [&](Pixel expected) {
            check(f.pixels.size() == kSide * kSide * 4, "T3 readback");
            for (size_t i = 0; i < f.pixels.size(); i += 4) {
                check(!std::memcmp(f.pixels.data() + i, expected.data(), 4), "T3 shader CB0 bases and SSBO size");
            }
        };
        const auto list = commands(3, false);
        warm(f, list);
        pixels({7, 3, 0, 255});
        const auto& backend = asagiri_test_backend(f.instance);
        const auto& pool = backend.driver_cb_pool_;
        const auto info = backend.persist_memo_descs_[current(backend, 1).template_descriptors.begin].host;
        check(pool.buffer && pool.used_slots == 1 && info.buffer == pool.buffer && !info.offset, "T3 immutable slot");
        hits(f, list);
        auto churn = list;
        churn.insert(churn.begin(), {kNvnOpBindBuffer, 32, 32, 0, 1, 1, 0, 0, kStorage, 0, 16, 0});
        hits(f, churn); // commands() unbinds the previous SSBO before drawing
        pixels({7, 3, 0, 255});
        const auto& p = *asagiri_test_profile(f.instance);
        const auto slices = p.m_np_slice.load();
        submit(f, commands(3, true));
        pixels({7, 3, 16, 255});
        check(pool.used_slots == 1 && p.m_np_slice == slices + 1, "T3 SSBO requires staging");

        // Pairs [10,264] fill the 255 remaining slots. Instance 4 must fall back.
        auto fill = commands(10, false);
        Words op(fill.end() - 14, fill.end());
        for (unsigned i = 11; i <= 265; ++i) {
            op[op.size() - 2] = i == 265 ? 4 : i;
            fill.insert(fill.end(), op.begin(), op.end());
        }
        submit(f, fill);
        pixels({7, 4, 0, 255});
        check(pool.used_slots == 256 && p.m_np_slice == slices + 2, "T3 overflow requires staging");
        submit(f, list);
        pixels({7, 3, 0, 255});
        check(pool.used_slots == 256 && p.m_np_slice == slices + 2, "T3 first pair survives overflow");
    }

    static void flushes() {
        Fixture f;
        check(f.init(), "T3 flush fixture");
        auto& vk = f.ctx.vk.loader;
        static PFN_vkFlushMappedMemoryRanges flush;
        static unsigned calls;
        flush = vk.flushMappedMemoryRanges;
        calls = 0;
        vk.flushMappedMemoryRanges = [](VkDevice device, uint32_t count, const VkMappedMemoryRange* ranges) {
            check(count == 1 && !ranges->offset && ranges->size == VK_WHOLE_SIZE, "T3 flush entire mapping");
            ++calls;
            return flush(device, count, ranges);
        };
        asagiri_objects::Cache objects;
        Backend b;
        asagiri_create_info info{};
        info.host_memory_type_index = f.host_type;
        info.host_memory_coherent = false;
        b.init(f.ctx.device, vk, info, objects);
        std::string error;
        VkDescriptorBufferInfo first{}, next{};
        check(b.driver_uniform(7, 3, 1616, first, error) && calls == 2, "T3 zero pool and publish first slot");
        check(b.driver_uniform(8, 3, 1616, next, error) && calls == 3 && next.offset == 2048, "T3 publish next slot");
        check(b.driver_uniform(7, 3, 2048, next, error) && calls == 3 && next.offset == first.offset &&
              next.buffer == first.buffer && next.range == 2048, "T3 immutable slot needs no flush on hit");
        vk.flushMappedMemoryRanges = flush;
    }

    static void zeros() {
        Fixture f;
        init(f);
        auto vs = kVs;
        vs.entries[0].source_offset = 65536; // Short, bound CB3 still needs its original bytes plus padding.
        f.shaders[0].binding_layout = &vs;
        Bindings<7> fs{};
        fs.header = kFs.header;
        fs.header.entry_count = 7;
        // All SSBO and draw constants are outside this short CB0. CB1 and CB3 are unbound.
        fs.entries[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, ASAGIRI_BINDING_CB, 0, 16, 0, 0};
        fs.entries[1] = {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, ASAGIRI_BINDING_CB, 1, 65536, 0, 0};
        fs.entries[2] = {3, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, ASAGIRI_BINDING_CB, 3, 65536, 0, 0};
        std::copy_n(kFs.entries, 4, fs.entries + 3);
        f.shaders[1].binding_layout = &fs;
        f.shaders[1].binding_layout_size = sizeof(fs);
        warm(f, draw(0, kFloat));
        check(verify(f, 0), "T3 short CB0 with real SSBO");
        const auto& profile = *asagiri_test_profile(f.instance);
        check(!profile.m_np_host && !profile.m_short_bytes && profile.memo_hit >= 2,
              "T3 short CBs persist with device padding");
        const auto& backend = asagiri_test_backend(f.instance);
        check(current(backend, 0).persist_ok, "T3 padded vertex stage stays persistent");
        const auto first = current(backend, 1).template_descriptors.begin;
        for (unsigned i = 0; i < 3; ++i) {
            const auto info = backend.persist_memo_descs_[first + i].host;
            check(info.buffer && info.buffer == backend.constants_buffer() && !info.offset &&
                  info.range == (i ? 65536 : 16), "T3 full immutable zero range");
        }
    }
};
} // namespace asagiri_res

namespace asagiri_res {
struct BufferCacheTest {
    static size_t hint(const OwnedSpans& spans) { return spans.last_hit_; }
    static void seed(BufferCache& cache, uint64_t address, const uint8_t* bytes) {
        std::lock_guard lock(cache.digest_mutex_);
        cache.subpage_digests_.insert({address, 64, asagiri_mem::hash_bytes_128(bytes, 64)});
    }
};
} // namespace asagiri_res

namespace wave14_ops {
using namespace asagiri_op;
using namespace asagiri_res;
using namespace asagiri_vk;
using Commands = std::vector<uint32_t>;

void check(bool pass, const char* why) {
    if (!pass) { std::fprintf(stderr, "wave14 T5: %s\n", why); std::abort(); }
}

void append(Commands& list, uint32_t code, const Commands& raw, const Commands& native = {}) {
    const auto r = uint32_t(raw.size() * 4), n = uint32_t(native.size() * 4);
    list.insert(list.end(), {code, r + n, r, n});
    list.insert(list.end(), raw.begin(), raw.end());
    list.insert(list.end(), native.begin(), native.end());
}

void rollback() {
    Commands good;
    append(good, kNvnOpBindState, {6, 1, 0, 0, 0, 0, 0, 0}, {1, 16, 6, 21});
    DecodedStream stream;
    std::string error;
    auto decode = [&](const Commands& list) {
        return decode_command_stream_append(reinterpret_cast<const uint8_t*>(list.data()), list.size() * 4,
                                            stream, error);
    };
    check(decode(good), "seed valid list");
    const auto saved = stream.arena;
    auto reject = [&](const Commands& bad) {
        const auto full = decode_command_list(reinterpret_cast<const uint8_t*>(bad.data()), bad.size() * 4);
        check(full.code != DecodeResultCode::Ok && !decode(bad) && stream.status == full.code &&
              !error.empty() && error == full.error, "exact diagnostic");
        check(stream.arena == saved && stream.ops.size() == 1 && stream.lists.size() == 1 &&
              stream.lists[0].op_count == 1, "atomic list rollback");
        DecodedOp op;
        stream.ops.front().expand(stream, op);
        check(std::get<BindState>(op.value).values.patches == 21, "retained active fields");
    };
    auto bad = good;
    append(bad, kNvnOpReportCounter, {17, 0, 0, 0});
    reject(bad);
    bad = good;
    append(bad, kNvnOpBindState, {7, 1, 0, 0, 0, 0, 0, 0}, {1, 24, 6, 0, 0, 0});
    reject(bad);
    bad = good;
    Commands native(152 / 4);
    native[0] = 1;
    native[1] = 152;
    native[9] = 1;
    native[10] = 6;
    append(bad, kNvnOpBindProgram, Commands(744 / 4), native);
    reject(bad);
    bad = good;
    append(bad, kNvnOpBindVertexAttrib, Commands(18), {1, 16, 0, 0});
    reject(bad);
    bad = good;
    append(bad, UINT32_MAX, {});
    reject(bad);
    // Reuse previously occupied storage for smaller legacy forms.
    Commands list;
    append(list, kNvnOpBindBuffer, {1, 0, 3, 1, 128, 0, 64, 0});
    append(list, kNvnOpBindTexture, {0, 3, 14, 0, 0, 0});
    append(list, kNvnOpReportCounter, {2, 0, 16, 0});
    append(list, kNvnOpResetCounter, {1, 0});
    check(decode(list) && error.empty(), "append after errors");
    DecodedOp op;
    stream.ops[1].expand(stream, op);
    const auto& buffer = std::get<BindBuffer>(op.value);
    const auto texture = stream.ops[2].copy_inline<BindTexture>();
    const auto report = stream.ops[3].copy_inline<ReportCounter>();
    const auto reset = stream.ops[4].copy_inline<ResetCounter>();
    check(buffer.addr == 128 && !buffer.has_native && !buffer.buffer && !buffer.generation && !buffer.resolved &&
          texture.handle == 14 && !texture.has_native && !texture.texture && !texture.generation && !texture.resolved &&
          !report.has_native && !report.query_kind && !report.report_count && !report.stride &&
          !reset.has_native && !reset.reset_word_table_index, "absent native fields are reset");
    for (const auto& item : stream.ops) { check(!item.flags && item.work_index == kNoWorkIndex, "fresh headers"); }
}

void bind_states() {
    constexpr unsigned sizes[]{56, 64, 56, 32, 72, 144, 16, 24, 32, 24, 32};
    constexpr unsigned active[]{40, 48, 44, 16, 56, 128, 4, 8, 16, 8, 8};
    VkRecordState expected, actual;
    std::string error;
    auto same = [](const BindStateValues& a, const BindStateValues& b) {
        return a.sync == b.sync && !std::memcmp(&a, &b, offsetof(BindStateValues, condition) + sizeof(a.condition));
    };
    for (uint32_t kind = 0; kind < std::size(sizes); ++kind) {
        Commands native{1, sizes[kind], kind};
        native.resize(sizes[kind] / 4);
        auto apply = [&] {
            Commands list;
            append(list, kNvnOpBindState, {kind, 1, 0, 0, 0, 0, 0, 0}, native);
            DecodedStream compact;
            const auto* data = reinterpret_cast<const uint8_t*>(list.data());
            const auto full = decode_command_list(data, list.size() * 4);
            check(full.code == DecodeResultCode::Ok &&
                  decode_command_stream_append(data, list.size() * 4, compact, error), "decode field mutation");
            for (bool first : {true, false}) {
                bool changed = !first;
                actual.dirty_mask = expected.dirty_mask = 0;
                actual.dynamic_dirty_mask = expected.dynamic_dirty_mask = 0;
                update_queue_state(expected, full.ops.front());
                check(apply_compact_bind_state(actual, compact.ops.front(), compact, changed, error) &&
                      changed == first, "first mutation changes the state, duplicate does not");
                check(actual.dirty_mask == expected.dirty_mask && actual.dynamic_dirty_mask == expected.dynamic_dirty_mask &&
                      actual.fixed_state_rev == expected.fixed_state_rev &&
                      same(actual.pipeline.bind_state[kind], expected.pipeline.bind_state[kind]), "exact state parity");
                if (kind == 2) {
                    for (unsigned i = 0; i < 8; ++i) {
                        check(actual.pipeline.has_blend_target[i] == expected.pipeline.has_blend_target[i] &&
                              same(actual.pipeline.blend_targets[i], expected.pipeline.blend_targets[i]), "blend target");
                    }
                }
            }
        };
        apply();
        for (unsigned i = 0; i < active[kind] + (kind == 10 ? 8u : 0u); ++i) {
            // Render-enable skips the native alignment gap preceding its 64-bit sync.
            const unsigned offset = i < active[kind] ? 12 + i : 24 + i - active[kind];
            native[offset / 4] ^= 1u << (8 * (offset % 4));
            apply();
        }
    }
}

void hints() {
    OwnedSpans spans;
    for (uint64_t start : {100, 200, 300}) { check(spans.mark_gpu_written(start, 10), "add new span"); }
    for (unsigned i = 0; i < 64; ++i) {
        check(!spans.mark_gpu_written(202, 8) && BufferCacheTest::hint(spans) == 1, "repeat contained span");
    }
    check(spans.mark_gpu_written(110, 190) && spans.entries().size() == 1 &&
          spans.contains_entire(100, 210), "merge through both neighbors");
    check(spans.mark_gpu_written(500, 16) && spans.erase_range(150, 20) && !BufferCacheTest::hint(spans) &&
          spans.entries().size() == 3 && !spans.overlaps_gpu_written(150, 20), "split resets hint");
    check(!spans.mark_gpu_written(500, 16) && BufferCacheTest::hint(spans) == 2, "hint after split");
    RangeTable table;
    table.mark_gpu_written(400, 16, 1, 0, 1, 0);
    spans.copy_gpu_written(table);
    check(!BufferCacheTest::hint(spans) && spans.contains_entire(400, 16), "copy resets hint");
    spans.mark_gpu_written(500, 16);
    spans.clear();
    check(!BufferCacheTest::hint(spans) && spans.empty(), "clear resets hint");
}

void timers() {
    constexpr uint64_t base = 0x700000;
    std::array<uint8_t, 12288> bytes{};
    BufferCache cache;
    Profile profile;
    auto batch = std::make_unique<Batch>();
    auto& plan = batch->plan;
    asagiri_callbacks cb{};
    cb.memory_find = [](void* data, uint64_t address, uint64_t size) -> void* {
        check(address >= base && address + size <= base + 12288, "bounded stage callback");
        return static_cast<uint8_t*>(data) + (address - base);
    };
    std::string error;
    BufferCacheTest::seed(cache, base + 16, bytes.data() + 16);
    for (bool enabled : {false, true}) {
        plan.profile = enabled ? &profile : nullptr;
        cache.begin_prepare();
        plan.owned.mark_gpu_written(base, 16);
        check(cache.stage(plan, {base + 16, 64}, "ubo", cb, bytes.data(), error) &&
              cache.stage(plan, {base + 4096, 8192}, "vertex", cb, bytes.data(), error), "timed buffer stage");
        cache.end_prepare();
        check(bool(plan.prof_buf_find_ticks) == enabled && bool(plan.prof_buf_subpage_ticks) == enabled &&
              bool(plan.prof_buf_defer_ticks) == enabled, "opt-in stage slices");
        if (enabled) { batch->flush_profile_ticks(); }
        plan.reset();
        check(!plan.prof_buf_find_ticks && !plan.prof_buf_subpage_ticks && !plan.prof_buf_defer_ticks, "timer reset");
    }
    std::string line;
    check(profile.buf_find && profile.buf_subpage && profile.buf_defer, "stage slices published");
    profile.report(profile.start + std::chrono::seconds(5), profile.start_fast + 5000000000ull, false,
                   [](void* data, asagiri_log_level, const char* text) { *static_cast<std::string*>(data) = text; },
                   &line);
    check(line.contains(" buf_find_us=") && line.contains(" buf_subpage_us=") && line.contains(" buf_defer_us=") &&
          !profile.buf_find && !profile.buf_subpage && !profile.buf_defer, "stage slices reported and drained");
}

void run() {
    rollback();
    bind_states();
    hints();
    timers();
}
} // namespace wave14_ops

namespace wave14_record {
static void check(bool ok, const char* why) {
    if (!ok) { std::fprintf(stderr, "%s\n", why); std::abort(); }
}

static void layouts() {
    Fixture f;
    check(f.init(), "T6 fixture");
    setup(f);
    constexpr uint32_t source = kTarget + 1;
    auto& desc = f.textures[source] = f.textures[kTarget];
    desc.address = kTexture;
    desc.target = 4;
    desc.depth = 2;
    desc.storage_size *= 2;
    f.memory[kTexture].resize(desc.storage_size);
    // Two 2D TICs alias different layers of one array. Visit the untouched
    // layer first and let the real fragment shader read the second.
    auto* tic = f.memory[kTexTable].data();
    std::memcpy(tic, tic + 32, 32);
    const uint32_t dimensions[] = {kSide * 4 / 32, (1 << 23) | (kSide - 1), kSide - 1};
    std::memcpy(tic + 12, dimensions, sizeof(dimensions));
    std::memcpy(tic + 32, tic, 32);
    const uint32_t next = kTexture + desc.layer_stride;
    std::memcpy(tic + 36, &next, sizeof(next));
    Bindings<5> fs{kFs.header, {kFs.entries[0], kFs.entries[1], kFs.entries[1], kFs.entries[2], kFs.entries[3]}};
    fs.header.entry_count = 5;
    fs.entries[1].binding = 35;
    fs.entries[1].source_offset = 10;
    f.shaders[1].binding_layout = &fs;
    f.shaders[1].binding_layout_size = sizeof(fs);
    f.memory[kStorage + 256] = f.memory[kStorage];

    auto list = draw(0, kFloat);
    list.insert(list.end() - 14, {kNvnOpBindTexture, 24, 24, 0, 1, 1, 1 << 20, 0, 0, 0});
    auto clear = [&](uint32_t layer) {
        Words op(list.begin(), list.begin() + 132);
        op[6] = source;
        op[9] = 1;
        op[10] = 2;
        op[11] = (1 << 16) | layer;
        op.insert(op.end(), {kNvnOpClearColor, 24, 24, 0, 0, 15, bits(float(layer)), 0, 0, bits(1)});
        return op;
    };
    auto submit = [&](const Words& commands) {
        check(f.submit(commands), "T6 submit");
        asagiri_test_wait_retired(f.instance);
    };
    auto& vk = asagiri_test_loader(f.instance);
    static PFN_vkCmdPipelineBarrier barrier;
    static unsigned transitions;
    barrier = vk.cmdPipelineBarrier;
    vk.cmdPipelineBarrier = [](VkCommandBuffer cb, VkPipelineStageFlags src, VkPipelineStageFlags dst,
                               VkDependencyFlags flags, uint32_t n, const VkMemoryBarrier* mem, uint32_t b,
                               const VkBufferMemoryBarrier* buffers, uint32_t i, const VkImageMemoryBarrier* images) {
        for (uint32_t j = 0; j < i; ++j) {
            const auto& t = images[j];
            if (t.oldLayout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL &&
                t.newLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL &&
                t.subresourceRange.baseArrayLayer == 1 && t.subresourceRange.layerCount == 1 &&
                (t.srcAccessMask & VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT) &&
                (t.dstAccessMask & VK_ACCESS_SHADER_READ_BIT)) { ++transitions; }
        }
        barrier(cb, src, dst, flags, n, mem, b, buffers, i, images);
    };
    submit(clear(0));
    submit(clear(1));
    submit(list);
    submit(list);
    const auto& slot = asagiri_test_stage_sets(f.instance, 0);
    const auto& p = *asagiri_test_profile(f.instance);
    check(slot.pinned_images.size() == 1, "T6 both layers share one image");
    std::weak_ptr<asagiri_res::TextureImage> weak = slot.pinned_images.front();
    size_t id = 0;
    for (size_t i = 1; i < slot.buckets.size(); ++i) {
        const auto& way = slot.buckets[i].ways[0];
        if (way.set && way.dyn_image_count) { id = i; }
    }
    check(id != 0, "T6 warm sample");
    auto way = [&]() -> const auto& { return slot.buckets.at(id).ways[0]; };
    check(way().dyn_image_count == 2 && !way().dyn_image_overflow && way().dyn_images[0] == weak.lock().get() &&
          way().dyn_images[0] == way().dyn_images[1] && way().dyn_views[0].base_layer == 0 &&
          way().dyn_views[1].base_layer == 1, "T6 distinct views of same image");
    const auto old_set = way().set;
    const auto rev = way().dyn_image_revs[1];
    // A different FS memo ID reads the layers first. The original way must
    // accept the restored layout instead of building another descriptor set.
    auto restore = list;
    restore.insert(restore.end() - 14, {kNvnOpBindBuffer, 32, 32, 0, 1, 1, 0, 0, kStorage + 256, 0, 16, 0});
    restore.insert(restore.end(), list.begin(), list.end());
    submit(clear(1));
    const auto misses = p.miss_layout.load(), hits = p.rec_set_hit.load();
    transitions = 0;
    submit(restore);
    check(p.miss_layout == misses && p.rec_set_hit >= hits + 3 && transitions == 1 && way().set == old_set &&
          !slot.buckets.at(id).ways[1].set && way().dyn_image_revs[1] > rev &&
          way().dyn_image_revs[1] == weak.lock()->layout_rev, "T6 hit after restoring sampled layout");

    submit(clear(1));
    check(weak.lock()->layout.state(0, 0)->layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL &&
          weak.lock()->layout.state(0, 1)->layout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
          "T6 only second layer needs a barrier");
    transitions = 0;
    submit(list);
    check(p.miss_layout == misses + 1 && transitions == 1 && slot.buckets.at(id).ways[1].set &&
          weak.lock()->layout.state(0, 1)->layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
          "T6 second layer requires layout miss and color-to-sampled barrier");
    const asagiri_range changed{sizeof(changed), kVersion, next, 64};
    check(asagiri_range_need_write(f.instance, &changed) == ASAGIRI_RESULT_OK, "T6 invalidate layer");
    submit(clear(0));
    check(weak.expired() && slot.pinned_images.empty(), "T6 release evicted attachment");
    submit(clear(1));
    submit(list);
    check(slot.pinned_images.size() == 1 && slot.pinned_images.front()->gva == kTexture &&
          slot.pinned_images.front()->layout.state(0, 1)->layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
          "T6 bind replacement image");
}

static void hazards() {
    using namespace asagiri_res;
    VulkanLoader vk;
    static unsigned barriers, updates;
    vk.cmdPipelineBarrier = [](VkCommandBuffer, VkPipelineStageFlags, VkPipelineStageFlags, VkDependencyFlags,
                               uint32_t, const VkMemoryBarrier*, uint32_t, const VkBufferMemoryBarrier*,
                               uint32_t, const VkImageMemoryBarrier*) { ++barriers; };
    vk.cmdUpdateBuffer = [](VkCommandBuffer, VkBuffer, VkDeviceSize, VkDeviceSize, const void*) { ++updates; };
    RecordContext ctx;
    static_assert(std::size(ctx.read_seen) == 2048);
    auto batch = std::make_unique<Batch>();
    batch->plan.writes.emplace_back();
    Work work;
    work.used_streams = 1;
    State state;
    Draw d{};
    auto issue = [&](uint32_t address) {
        asagiri_vk::apply_buffer(state, {2, 0, 0, 0, address, 16});
        ctx.access(*batch, work, state, &d, vk, {});
    };
    ctx.transfer({kVertices + 16, 16}, {kVertices + 64, 16});
    issue(kVertices);
    issue(kVertices + 32);
    check(!barriers && ctx.written_min == kVertices + 16 && ctx.written_max == kVertices + 32 &&
          ctx.read_min == kVertices && ctx.read_max == kVertices + 80, "T7 adjacent reads and transfer bounds");
    ctx.defer_control({kVertices + 128, 4});
    ctx.pending_xfb_updates.push_back({});
    issue(kVertices + 80);
    check(!updates && !barriers, "T7 gap inside bounds stays disjoint");
    issue(kVertices + 120);
    check(updates == 1 && barriers == 1 && ctx.written_min == UINT64_MAX && !ctx.written_max &&
          ctx.pending_xfb_spans.empty() && ctx.read_min == kVertices + 120 && ctx.read_max == kVertices + 136,
          "T7 deferred control expands bounds and forces a barrier");
    ctx.transfer({kVertices + 16, 16}, {});
    issue(kVertices + 31);
    check(barriers == 2 && ctx.written.empty() && ctx.read_min == kVertices + 31, "T7 one-byte RAW");
    ctx.barrier(vk, {});
    check(ctx.written_min == UINT64_MAX && !ctx.written_max && ctx.read_min == UINT64_MAX && !ctx.read_max,
          "T7 barrier resets both bounds");
}

static void vertices() {
    Fixture f;
    check(f.init(), "T7 fixture");
    setup(f);
    observe(f.instance);
    const auto issue = [&](VertexInput input, bool rebind) {
        auto list = draw(0, input);
        const Words repeat(list.end() - 14, list.end());
        list.insert(list.end(), repeat.begin(), repeat.end());
        if (rebind) {
            list.insert(list.end(), {kNvnOpBindBuffer, 32, 32, 0, 2, 0, 0, 0, kVertices + 1024, 0, 40, 0});
            list.insert(list.end(), repeat.begin(), repeat.end());
        }
        counts = {};
        check(f.submit(list, kTarget) && verify(f, 0), "T7 vertex pixels");
        asagiri_test_wait_retired(f.instance);
        return counts.vertex;
    };
    f.memory[kVertices + 1024] = f.memory[kVertices];
    check(issue(kFloat, false) == 1, "T7 unchanged vertex stream binds once");
    check(issue(kFloat, true) == 2, "T7 rebound stream changes offset");
    check(issue(kScaled, false) == 2, "T7 scaled stream needs a fresh conversion");
}

static void framebuffer() {
    asagiri_vk::VkRecordState state;
    asagiri_op::RenderTargets targets;
    auto bind = [&] { asagiri_vk::update_queue_state(state, {kNvnOpSetRenderTargets, targets}); };
    const auto rev = state.fb_rev;
    bind();
    check(state.has_framebuffer && state.fb_rev == rev + 1, "T7 first empty framebuffer");
    state.dirty_mask = state.dynamic_dirty_mask = 0;
    bind();
    check(state.fb_rev == rev + 1 && !state.dirty_mask && !state.dynamic_dirty_mask, "T7 duplicate targets");
    targets.count = 1;
    targets.color[0].texture = kTarget;
    bind();
    bind();
    targets.color[0].has_view = 1;
    bind();
    targets.color[0].view.base_layer = 1;
    bind();
    check(state.fb_rev == rev + 4 && (state.dirty_mask & asagiri_vk::kDirtyTargets), "T7 attachment revisions");
}

void run() {
    layouts();
    hazards();
    vertices();
    framebuffer();
}
} // namespace wave14_record

int main() {
#ifdef _WIN32
    _putenv_s("ASAGIRI_PROFILE", "1");
#else
    setenv("ASAGIRI_PROFILE", "1", 1);
#endif
    asagiri_res::Wave14Test::uniforms();
    asagiri_res::Wave14Test::textures();
    asagiri_res::Wave14Test::driver();
    asagiri_res::Wave14Test::zeros();
    asagiri_res::Wave14Test::flushes();
    wave14_ops::run();
    wave14_record::run();
}
