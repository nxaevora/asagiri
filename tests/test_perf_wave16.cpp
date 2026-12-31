// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "backend.h"
#include "record_counts.h"
#include "textured_fixture.h"

#include <cstdlib>

const asagiri_res::Profile* asagiri_test_profile(asagiri*);
asagiri_res::BufferCache& asagiri_test_buffers(asagiri*);
extern thread_local bool asagiri_test_fail_publication;

namespace asagiri_res {
struct BufferCacheTest {
    static void threads(BufferCache& cache, unsigned n) { cache.max_threads_ = n; }
    static uint32_t used(const BufferCache& cache) { return cache.padded_used_; }
    static const PaddedSlot& slot(const BufferCache& cache, uint32_t i) { return cache.padded_slots_[i]; }
};
} // namespace asagiri_res

namespace wave16_padded {
using namespace asagiri_res;

void check(bool ok, const char* why) {
    if (!ok) { std::fprintf(stderr, "wave16 T1: %s\n", why); std::abort(); }
}

void staged(Fixture& f) {
    DeviceMemoryAllocator memory;
    auto& vk = f.ctx.vk.loader;
    memory.init(f.ctx.device, &vk, f.host_type, false);
    StagingRing ring;
    ring.init(f.ctx.device, &vk, &memory);
    BufferCache cache;
    cache.init(f.ctx.device, &vk, &memory, &ring);
    BufferPlan plan;
    Profile profile;
    asagiri_callbacks cb{};
    cb.memory_find = Fixture::find;
    std::string error;
    constexpr uint32_t base = 0x800000, size = 256;
    auto& bytes = f.memory[base];
    bytes.assign(size, 0x37);
    auto begin = [&](uint64_t serial) {
        plan.reset();
        check(plan.deferred_padded.empty(), "clear deferred pointers");
        plan.serial = serial;
        plan.profile = &profile;
        plan.defer_subpages = true;
        cache.begin_prepare();
    };
    auto stage = [&](uint64_t address, uint32_t length, uint32_t expected) {
        uint32_t id, epoch;
        check(cache.stage_padded_ubo(plan, {address, length}, "ubo", cb, &f, id, epoch, error) &&
              id == expected && epoch, "assign slot");
    };
    for (unsigned frame = 1; frame <= 4; ++frame) {
        begin(frame);
        if (frame == 3) { ++bytes.back(); }
        stage(base, size, 0);
        stage(base, size, 0);
        check(plan.deferred_padded.size() == 1 && plan.deferred_padded[0].host == bytes.data() &&
              plan.padded_uploads.empty() && plan.padded_commits.empty() && !plan.padded_upload_bytes &&
              plan.padded_rollbacks.size() == (frame == 1), "defer one check for repeated contiguous UBO");
        const bool changed = frame == 1 || frame >= 3;
        const auto digest = asagiri_mem::hash_bytes_128(bytes.data(), size);
        check(cache.finalize_stage(plan, error) && plan.deferred_padded[0].computed == digest &&
              plan.deferred_padded[0].changed == changed && plan.padded_uploads.size() == changed &&
              plan.padded_commits.size() == changed && plan.padded_upload_bytes == (changed ? size : 0),
              "changed, unchanged and retry after failed publication");
        if (changed) {
            const auto& upload = plan.padded_uploads.front();
            check(upload.source.size == size && upload.valid_size == size &&
                  !std::memcmp(upload.source.mapped, bytes.data(), size) &&
                  plan.padded_commits.front().digest == digest, "exact prefix and digest");
        }
        if (frame == 3) {
            cache.rollback_padded_ubos(plan);
            check(BufferCacheTest::slot(cache, 0).committed_digest != digest, "keep prior committed digest");
        } else {
            cache.commit_padded_ubos(plan);
        }
        cache.end_prepare();
        ring.discard_submission(frame);
    }
    begin(5);
    constexpr auto sparse = base + 8192 - 16;
    f.memory[sparse].assign(16, 0x71);
    stage(sparse, 32, 1);
    stage(base + 16384, 32, 2);
    check(plan.deferred_padded.empty() && plan.padded_uploads.size() == 2 && plan.padded_upload_bytes == 64,
          "sparse and unmapped spans use immediate copies");
    for (unsigned i = 0; i < 32; ++i) {
        check(plan.padded_uploads[0].source.mapped[i] == (i < 16 ? 0x71 : 0) &&
              !plan.padded_uploads[1].source.mapped[i], "shared scratch consumed before reuse");
    }
    cache.rollback_padded_ubos(plan);
    cache.end_prepare();
    ring.discard_submission(5);
}

void run() {
    Fixture f;
    check(f.init(), "fixture");
    staged(f);
    setup(f);
    auto layout = kVs;
    layout.entries[0].source_offset = 65536;
    f.shaders[0].binding_layout = &layout;
    auto& cache = asagiri_test_buffers(f.instance);
    const auto list = draw(0, kFloat);
    const uint32_t bad[]{UINT32_MAX, 0, 0, 0};
    const asagiri_command_list invalid{sizeof(invalid), kVersion, bad, sizeof(bad)};
    check(!f.submit(list, 0, {invalid}) && !BufferCacheTest::used(cache), "reject before finalize drops slot");
    auto rejected = list;
    rejected.insert(rejected.end(), {kNvnOpClearBuffer, 24, 24, 0, 0x900000, 0, 4, 0, 42, 0});
    asagiri_test_fail_publication = true;
    const bool submitted = f.submit(rejected);
    asagiri_test_fail_publication = false;
    check(!submitted && !BufferCacheTest::used(cache), "publication failure after finalize drops slot");
    check(f.submit(list, kTarget) && verify(f, 0) && BufferCacheTest::used(cache) == 1,
          "retry reassigns one deferred slot and renders");
    f.memory[kUniform] = f.memory[kUniform + 256];
    check(f.submit(draw(1, kFloat, kUniform), kTarget) && verify(f, 1) &&
          BufferCacheTest::slot(cache, 0).committed_digest ==
              asagiri_mem::hash_bytes_128(f.memory[kUniform].data(), 16), "changed deferred bytes reach draw");
}
} // namespace wave16_padded

namespace wave16_stage {

// Synthetic shader, glslangValidator -V -Os -g0. R observes both dynamic
// offsets and the static CB. G observes the last indirect handle and B observes CB2.
#if 0
#version 450
layout(location=0) in vec2 uv;
layout(location=0) out vec4 color;
layout(set=1, binding=3) uniform Fixed { uint base; };
layout(set=1, binding=5) uniform Aligned { uint aligned; };
layout(set=1, binding=6) uniform Padded { uint short_cb; layout(offset=65520) uint tail; };
layout(set=1, binding=41) uniform sampler2D indirect;
layout(set=1, binding=42) uniform sampler2D direct;
void main() {
    color = vec4(float(base + aligned + short_cb + tail) / 255.0,
                 texture(indirect, uv).r, texture(direct, uv).r, 1.0);
}
#endif
constexpr uint32_t kFragment[] = {
    0x07230203, 0x00010000, 0x0008000b, 0x0000003a, 0x00000000, 0x00020011, 0x00000001, 0x0006000b, 0x00000001,
    0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001, 0x0007000f, 0x00000004,
    0x00000004, 0x6e69616d, 0x00000000, 0x00000009, 0x0000002d, 0x00030010, 0x00000004, 0x00000007, 0x00040047,
    0x00000009, 0x0000001e, 0x00000000, 0x00030047, 0x0000000b, 0x00000002, 0x00050048, 0x0000000b, 0x00000000,
    0x00000023, 0x00000000, 0x00040047, 0x0000000d, 0x00000021, 0x00000003, 0x00040047, 0x0000000d, 0x00000022,
    0x00000001, 0x00030047, 0x00000013, 0x00000002, 0x00050048, 0x00000013, 0x00000000, 0x00000023, 0x00000000,
    0x00040047, 0x00000015, 0x00000021, 0x00000005, 0x00040047, 0x00000015, 0x00000022, 0x00000001, 0x00030047,
    0x00000019, 0x00000002, 0x00050048, 0x00000019, 0x00000000, 0x00000023, 0x00000000, 0x00050048, 0x00000019,
    0x00000001, 0x00000023, 0x0000fff0, 0x00040047, 0x0000001b, 0x00000021, 0x00000006, 0x00040047, 0x0000001b,
    0x00000022, 0x00000001, 0x00040047, 0x00000029, 0x00000021, 0x00000029, 0x00040047, 0x00000029, 0x00000022,
    0x00000001, 0x00040047, 0x0000002d, 0x0000001e, 0x00000000, 0x00040047, 0x00000032, 0x00000021, 0x0000002a,
    0x00040047, 0x00000032, 0x00000022, 0x00000001, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002,
    0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000004, 0x00040020, 0x00000008,
    0x00000003, 0x00000007, 0x0004003b, 0x00000008, 0x00000009, 0x00000003, 0x00040015, 0x0000000a, 0x00000020,
    0x00000000, 0x0003001e, 0x0000000b, 0x0000000a, 0x00040020, 0x0000000c, 0x00000002, 0x0000000b, 0x0004003b,
    0x0000000c, 0x0000000d, 0x00000002, 0x00040015, 0x0000000e, 0x00000020, 0x00000001, 0x0004002b, 0x0000000e,
    0x0000000f, 0x00000000, 0x00040020, 0x00000010, 0x00000002, 0x0000000a, 0x0003001e, 0x00000013, 0x0000000a,
    0x00040020, 0x00000014, 0x00000002, 0x00000013, 0x0004003b, 0x00000014, 0x00000015, 0x00000002, 0x0004001e,
    0x00000019, 0x0000000a, 0x0000000a, 0x00040020, 0x0000001a, 0x00000002, 0x00000019, 0x0004003b, 0x0000001a,
    0x0000001b, 0x00000002, 0x0004002b, 0x0000000e, 0x0000001f, 0x00000001, 0x00090019, 0x00000026, 0x00000006,
    0x00000001, 0x00000000, 0x00000000, 0x00000000, 0x00000001, 0x00000000, 0x0003001b, 0x00000027, 0x00000026,
    0x00040020, 0x00000028, 0x00000000, 0x00000027, 0x0004003b, 0x00000028, 0x00000029, 0x00000000, 0x00040017,
    0x0000002b, 0x00000006, 0x00000002, 0x00040020, 0x0000002c, 0x00000001, 0x0000002b, 0x0004003b, 0x0000002c,
    0x0000002d, 0x00000001, 0x0004003b, 0x00000028, 0x00000032, 0x00000000, 0x0004002b, 0x00000006, 0x00000037,
    0x3f800000, 0x0004002b, 0x00000006, 0x00000039, 0x3b808081, 0x00050036, 0x00000002, 0x00000004, 0x00000000,
    0x00000003, 0x000200f8, 0x00000005, 0x00050041, 0x00000010, 0x00000011, 0x0000000d, 0x0000000f, 0x0004003d,
    0x0000000a, 0x00000012, 0x00000011, 0x00050041, 0x00000010, 0x00000016, 0x00000015, 0x0000000f, 0x0004003d,
    0x0000000a, 0x00000017, 0x00000016, 0x00050080, 0x0000000a, 0x00000018, 0x00000012, 0x00000017, 0x00050041,
    0x00000010, 0x0000001c, 0x0000001b, 0x0000000f, 0x0004003d, 0x0000000a, 0x0000001d, 0x0000001c, 0x00050080,
    0x0000000a, 0x0000001e, 0x00000018, 0x0000001d, 0x00050041, 0x00000010, 0x00000020, 0x0000001b, 0x0000001f,
    0x0004003d, 0x0000000a, 0x00000021, 0x00000020, 0x00050080, 0x0000000a, 0x00000022, 0x0000001e, 0x00000021,
    0x00040070, 0x00000006, 0x00000023, 0x00000022, 0x00050085, 0x00000006, 0x00000025, 0x00000023, 0x00000039,
    0x0004003d, 0x00000027, 0x0000002a, 0x00000029, 0x0004003d, 0x0000002b, 0x0000002e, 0x0000002d, 0x00050057,
    0x00000007, 0x0000002f, 0x0000002a, 0x0000002e, 0x00050051, 0x00000006, 0x00000031, 0x0000002f, 0x00000000,
    0x0004003d, 0x00000027, 0x00000033, 0x00000032, 0x00050057, 0x00000007, 0x00000035, 0x00000033, 0x0000002e,
    0x00050051, 0x00000006, 0x00000036, 0x00000035, 0x00000000, 0x00070050, 0x00000007, 0x00000038, 0x00000025,
    0x00000031, 0x00000036, 0x00000037, 0x0003003e, 0x00000009, 0x00000038, 0x000100fd, 0x00010038,
};

static void check(bool ok, const char* why) {
    if (!ok) { std::fprintf(stderr, "T2: %s\n", why); std::abort(); }
}

struct Bind {
    VkDescriptorSet set;
    uint32_t aligned, padded;
};

static void consecutive(bool overflow) {
    constexpr uint32_t handle_banks[] = {4, 8, 10, 11, 12, 13, 14, 15};
    Bindings<14> layout{};
    layout.header = kFs.header;
    layout.header.entry_count = std::size(layout.entries);
    unsigned n = 0;
    for (uint32_t bank : {3, 5, 6, 7, 9}) {
        layout.entries[n++] = {bank, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, ASAGIRI_BINDING_CB,
                               bank, bank == 6 ? 65536u : 16u, 0, 0};
    }
    for (uint32_t bank : handle_banks) {
        auto& e = layout.entries[n++];
        e = kFs.entries[1];
        e.binding += n - 6;
        e.aux_flags |= 1u << 20;
        e.source_bank = bank;
        e.source_offset = 2;
    }
    if (overflow) {
        // A combined handle makes CB15 the ninth source, beyond the wide-read cache.
        layout.entries[5].aux_flags |= (1u << 21) | 3;
        layout.entries[5].aux_bank = 16;
    }
    layout.entries[n] = kFs.entries[1];
    layout.entries[n].binding = 42; // CB2 slot zero, even though uses_bank2 is false.

    static std::atomic<bool> refused;
    Fixture f;
    check(f.init([](void*, asagiri_log_level level, const char* message) {
        if (std::strstr(message, "indirect descriptor depends on GPU-written bytes")) { refused = true; }
        else if (level == ASAGIRI_LOG_ERROR) { std::fprintf(stderr, "%s\n", message); }
    }), "fixture");
    setup(f);
    f.shaders[1] = {sizeof(asagiri_shader), kVersion, kFragment, std::size(kFragment), &layout, sizeof(layout)};
    constexpr uint32_t pool = 0x5000, table = 0x230000, second = kTexture + 4096, third = kTexture + 8192;
    auto& tic = f.memory[kTexTable];
    f.pools[kTexPool].entry_count = 3;
    f.pools[kTexPool].byte_size = 96;
    tic.resize(96);
    std::memcpy(tic.data() + 64, tic.data() + 32, 32);
    std::memcpy(tic.data() + 68, &second, 4);
    f.pools[pool] = f.pools[kTexPool];
    f.pools[pool].gpu_address = f.pools[pool].storage_address = table;
    f.memory[table] = tic;
    std::memcpy(f.memory[table].data() + 68, &third, 4);
    f.memory[kTexture].assign(64, 40);
    f.memory[second].assign(64, 160);
    f.memory[third].assign(64, 220);

    constexpr uint32_t data = 0x600000, handles = 0x610000, alternate = handles + 2048;
    auto& cb = f.memory[data];
    cb.resize(4096);
    cb[0] = 2;
    cb[256] = 11;
    cb[512] = 4;
    cb[768] = 19;
    cb[1024] = 29;
    cb[1280] = 47;
    auto& words = f.memory[handles];
    words.resize(4096);
    for (unsigned i = 0; i <= 8; ++i) {
        const uint32_t handle = (1u << 20) | (i < 8 ? 1u : 2u);
        std::memcpy(words.data() + 256 * i + 8, &handle, 4);
    }

    auto list = draw(0, kFloat);
    const Words indexed(list.end() - 14, list.end());
    list.resize(list.size() - 14);
    auto bind = [&](uint32_t bank, uint32_t address, uint32_t size) {
        list.insert(list.end(), {kNvnOpBindBuffer, 32, 32, 0, 0, 1, bank - 3, 0, address, 0, size, 0});
    };
    auto issue = [&](unsigned i) {
        list.insert(list.end(), {kNvnOpSetScissor, 24, 24, 0, 0, i * 8, 0, 8, kSide, 0});
        list.insert(list.end(), indexed.begin(), indexed.end());
    };
    for (unsigned i = 0; i < std::size(handle_banks); ++i) { bind(handle_banks[i], handles + 256 * i, 256); }
    if (overflow) { bind(16, handles, 256); }
    bind(3, data, 16);
    bind(5, data + 512, 16);
    bind(6, data + 1024, 4);
    issue(0);
    bind(5, data + 768, 16);
    issue(1); // dynamic CB
    bind(6, data + 1280, 4);
    issue(2); // padded dynamic CB
    bind(3, data + 256, 16);
    issue(3); // static CB
    bind(15, alternate, 256);
    issue(4); // only a handle bank changes
    list.insert(list.end(), {kNvnOpBindTexture, 24, 24, 0, 1, 0, (1u << 20) | 2, 0, 0, 0});
    issue(5); // only CB2 changes
    list.insert(list.end(), {kNvnOpSetTexturePool, 16, 16, 0, pool, 0, 1, 0});
    issue(6); // only pool changes
    bind(15, alternate, 16);
    issue(7); // new span, same word. Miss the fast path, reuse the full memo.

    static PFN_vkCmdBindDescriptorSets original;
    static std::vector<Bind> binds;
    auto& vk = asagiri_test_loader(f.instance);
    original = vk.cmdBindDescriptorSets;
    vk.cmdBindDescriptorSets = [](VkCommandBuffer cmd, VkPipelineBindPoint point, VkPipelineLayout pl, uint32_t first,
                                 uint32_t count, const VkDescriptorSet* sets, uint32_t num, const uint32_t* offsets) {
        if (point == VK_PIPELINE_BIND_POINT_GRAPHICS && first <= 1 && first + count > 1) {
            check(num >= 4, "FS offsets");
            binds.push_back({sets[1 - first], offsets[num - 4], offsets[num - 3]});
        }
        original(cmd, point, pl, first, count, sets, num, offsets);
    };
    auto submit = [&] {
        binds.clear();
        check(f.submit(list, kTarget), "draw");
        asagiri_test_wait_retired(f.instance);
    };
    submit(); // upload images
    submit(); // warm persistent descriptors
    const auto& p = *asagiri_test_profile(f.instance);
    const auto fast = p.last_stage_hits.load(), hit = p.memo_hit.load(), updates = p.vk_updates.load();
    submit();
    constexpr Pixel expected[] = {{35, 40, 40, 255}, {50, 40, 40, 255}, {68, 40, 40, 255}, {77, 40, 40, 255},
                                  {77, 160, 40, 255}, {77, 160, 160, 255}, {77, 220, 220, 255}, {77, 220, 220, 255}};
    check(f.pixels.size() == kSide * kSide * 4, "readback size");
    for (unsigned i = 0; i < kSide * kSide; ++i) {
        const auto stripe = i % kSide / 8;
        if (std::memcmp(f.pixels.data() + 4 * i, expected[stripe].data(), 4)) {
            std::fprintf(stderr, "T2: stale descriptor at stripe %u, overflow=%d\n", stripe, int(overflow));
            std::abort();
        }
    }
    check(p.memo_hit == hit + 16 && p.vk_updates == updates, "all warmed stages hit memo");
    // Seven consecutive VS hits plus two dynamic FS rotations when all handle banks fit.
    check(p.last_stage_hits == fast + (overflow ? 7 : 9),
          "fast hits exclude static, handle, CB2, pool, size and overflow changes");
    check(binds.size() == 7 && binds[0].set == binds[1].set && binds[1].set == binds[2].set &&
          binds[1].aligned == binds[0].aligned + 256 && binds[1].padded == binds[0].padded &&
          binds[2].aligned == binds[1].aligned && binds[2].padded == binds[1].padded + 65536,
          "rotate normal and padded dynamic offsets within one descriptor set");
    for (size_t i = 3; i < binds.size(); ++i) {
        check(binds[i].set != binds[i - 1].set, "mutation switches descriptor set");
    }

    if (overflow) { return; }
    // A GPU-owned handle cannot be decoded from the guest snapshot. The
    // normal key path must run and refuse this exact draw before submission.
    list.insert(list.end(), {kNvnOpClearBuffer, 24, 24, 0, alternate + 8, 0, 4, 0, (1u << 20) | 1, 0});
    issue(7);
    refused = false;
    check(!f.submit(list) && refused, "GPU write to handle word must invalidate last stage");
}

void run() {
    consecutive(false);
    consecutive(true);
}

} // namespace wave16_stage

namespace wave16_chunks {
using namespace asagiri_res;

void check(bool ok, const char* why) {
    if (!ok) { std::fprintf(stderr, "wave16 T3: %s\n", why); std::abort(); }
}

void parity(Fixture& f, unsigned threads) {
    constexpr uint64_t base = 0x800000, page = 4096, small = 0xa00000;
    constexpr auto cap = BufferPlan::HashChunk::kCap;
    static_assert(cap == 128 && BufferPlan::kStagedSpanSets == 2048);
    DeviceMemoryAllocator memory;
    auto& vk = f.ctx.vk.loader;
    memory.init(f.ctx.device, &vk, f.host_type, false);
    StagingRing ring;
    ring.init(f.ctx.device, &vk, &memory);
    BufferCache cache;
    cache.init(f.ctx.device, &vk, &memory, &ring);
    cache.set_trust_write_notify(false);
    BufferCacheTest::threads(cache, threads);
    BufferPlan plan;
    asagiri_callbacks cb{};
    cb.memory_find = Fixture::find;
    std::string error;
    auto& bytes = f.memory[base];
    bytes.resize(300 * page);
    auto& neighbors = f.memory[small];
    neighbors.assign(page, 0x34);
    uint64_t serial = 0;

    for (unsigned n : {1, 15, 16, 127, 128, 129, 143, 144, 256, 300}) {
        for (size_t i = 0; i < n * page; ++i) { bytes[i] = uint8_t(i * 97 + i / page + n); }
        cache.erase_digests(base, n * page);
        for (unsigned pass = 0; pass < 3; ++pass) {
            // Initial upload, all clean, then dirty runs spanning chunk boundaries.
            auto dirty = [&](unsigned i) {
                return !pass || (pass == 2 && (!i || i + 1 == n || i % cap == 0 || (i + 1) % cap == 0));
            };
            if (pass == 2) {
                for (unsigned i = 0; i < n; ++i) {
                    if (dirty(i)) { bytes[(i + 1) * page - 1] ^= 0x1d; }
                }
            }
            plan.reset();
            plan.serial = ++serial;
            plan.defer_subpages = true;
            cache.begin_prepare();
            // Split a large request at a non-chunk boundary. Hash chunks may
            // straddle host mappings, but no copy may read past either one.
            const unsigned split = n == 300 ? 73 : n;
            check(cache.stage(plan, {base, split * page}, "vertex", cb, &f, error), "first run");
            if (split < n) {
                check(cache.stage(plan, {base + split * page, (n - split) * page}, "vertex", cb, &f, error),
                      "second run");
            }
            check(plan.hash_page_total == n && plan.hash_chunk_count == (n + cap - 1) / cap &&
                  plan.hash_chunks[plan.hash_chunk_count - 1]->count == (n - 1) % cap + 1, "exact chunk fill");
            uint32_t slot, epoch;
            ++neighbors[16];
            ++neighbors[128];
            check(plan.write({small, 16}, error) &&
                  cache.stage(plan, {small + 16, 32}, "ubo", cb, &f, error) &&
                  cache.stage_padded_ubo(plan, {small + 128, 64}, "ubo", cb, &f, slot, epoch, error) &&
                  plan.uploads.empty() && plan.padded_uploads.empty(), "mix subpage and padded checks");
            check(cache.finalize_stage(plan, error) && plan.uploads.size() == 1 && plan.padded_uploads.size() == 1 &&
                  !std::memcmp(plan.uploads[0].source.mapped, neighbors.data() + 16, 32) &&
                  !std::memcmp(plan.padded_uploads[0].source.mapped, neighbors.data() + 128, 64),
                  "parallel finalization preserves small spans");
            size_t digest_index = 0, upload_index = 0;
            for (unsigned i = 0; i < n; ++i) {
                const auto& item = plan.hash_chunks[i / cap]->pages[i % cap];
                const auto address = base + i * page;
                const auto* host = bytes.data() + i * page;
                const auto digest = asagiri_mem::hash_bytes_128(host, page);
                check(item.gva == address && item.host == host && item.computed == digest && item.changed == dirty(i),
                      "page order, digest and dirty bit match the scalar reference");
                if (!dirty(i)) { continue; }
                check(plan.digests.at(digest_index++) == std::pair{address, digest}, "commit order");
                if (i && i != split && dirty(i - 1)) { continue; }
                auto end = i + 1;
                while (end < n && end != split && dirty(end)) { ++end; }
                const auto& u = plan.deferred_uploads.at(upload_index++);
                check(u.address == address && u.source.size == (end - i) * page &&
                      !std::memcmp(u.source.mapped, host, u.source.size), "dirty run bounds and bytes");
            }
            check(digest_index == plan.digests.size() && upload_index == plan.deferred_uploads.size(),
                  "no duplicate uploads or commits");
            cache.commit_clean_digests(plan);
            cache.commit_writes(plan);
            cache.commit_padded_ubos(plan);
            ring.discard_submission(serial);
        }
    }
}

void run() {
    Fixture f;
    check(f.init(), "fixture");
    parity(f, 1);
    parity(f, 4);
}
} // namespace wave16_chunks

int main() {
#ifdef _WIN32
    _putenv_s("ASAGIRI_PROFILE", "1");
#else
    setenv("ASAGIRI_PROFILE", "1", 1);
#endif
    wave16_padded::run();
    wave16_stage::run();
    wave16_chunks::run();
}
