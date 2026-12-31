// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "backend.h"
#include "record_counts.h"
#include "textured_fixture.h"

#include <cstdlib>

const asagiri_res::Profile* asagiri_test_profile(asagiri*);
asagiri_res::BufferCache& asagiri_test_buffers(asagiri*);

#define CHECK(...) do { if (!(__VA_ARGS__)) { \
    std::fprintf(stderr, "wave17 line %d: %s\n", __LINE__, #__VA_ARGS__); std::abort(); \
} } while (false)

namespace asagiri_res {
struct BufferCacheTest {
    static void parallel(BufferCache& cache) { cache.max_threads_ = 4; }
    static bool queued(BufferCache& cache) {
        std::lock_guard lock(cache.hash_mutex_);
        return cache.workers_.size() == 3 && !cache.pending_chunks_.empty();
    }
    static bool drained(BufferCache& cache) {
        std::lock_guard lock(cache.hash_mutex_);
        return cache.pending_chunks_.empty() && !cache.active_workers_ && !cache.next_chunk_;
    }
};
} // namespace asagiri_res

namespace wave17_buffers {
using namespace asagiri_res;
constexpr uint64_t base = 0x800000, page = 4096;

// T1. The queue keeps pointers even after workers finish. Check the order
// at allocation and on return, independent of scheduler timing.
void overlap(Fixture& f) {
    auto cache = std::make_unique<BufferCache>();
    auto batch = std::make_unique<Batch>();
    auto& plan = batch->plan;
    auto& vk = f.ctx.vk.loader;
    DeviceMemoryAllocator memory;
    memory.init(f.ctx.device, &vk, f.host_type, false);
    StagingRing ring;
    ring.init(f.ctx.device, &vk, &memory);
    cache->init(f.ctx.device, &vk, &memory, &ring);
    cache->set_trust_write_notify(false);
    BufferCacheTest::parallel(*cache);
    static BufferCache* observed;
    static PFN_vkCreateBuffer create;
    static unsigned allocations;
    observed = cache.get();
    create = vk.createBuffer;
    vk.createBuffer = [](VkDevice device, const VkBufferCreateInfo* info, const VkAllocationCallbacks* a, VkBuffer* out) {
        CHECK(BufferCacheTest::queued(*observed));
        if (++allocations == 1) { return VK_ERROR_OUT_OF_DEVICE_MEMORY; }
        return create(device, info, a, out);
    };

    constexpr uint32_t pages = 4 * BufferPlan::HashChunk::kCap + 17;
    constexpr uint64_t small = base + 0x200000;
    auto& src = f.memory[base];
    auto& bytes = f.memory[small];
    src.resize(pages * page);
    bytes.resize(page);
    for (size_t i = 0; i < src.size(); ++i) { src[i] = uint8_t(i + i / page); }
    for (size_t i = 0; i < bytes.size(); ++i) { bytes[i] = uint8_t(i * 23); }
    asagiri_callbacks cb{};
    cb.memory_find = Fixture::find;
    std::string error;
    auto counters = std::make_unique<Profile>();
    auto& profile = *counters;
    for (unsigned frame = 1; frame <= 4; ++frame) {
        if (frame == 3) { ++src[64]; ++bytes[32]; ++bytes[257]; }
        plan.reset();
        plan.serial = frame;
        plan.profile = &profile;
        plan.defer_subpages = true;
        cache->begin_prepare();
        uint32_t slot, epoch;
        CHECK(cache->stage_padded_ubo(plan, {small + 256, 512}, "ubo", cb, &f, slot, epoch, error) && slot == 0);
        CHECK(plan.owned.mark_gpu_written(small, 16));
        CHECK(cache->stage(plan, {small + 32, 16}, "subpage", cb, &f, error));
        CHECK(cache->stage(plan, {base, src.size()}, "vertex", cb, &f, error));
        CHECK(plan.hash_page_total == pages && plan.deferred_padded.size() == 1 && plan.padded_uploads.empty());
        const bool ok = cache->finalize_stage(plan, error);
        CHECK(BufferCacheTest::drained(*cache));
        if (frame == 1) {
            CHECK(!ok && error == "vkCreateBuffer failed for staging" && allocations == 1);
            CHECK(plan.deferred_padded[0].changed && plan.padded_commits.empty() && plan.digests.empty());
            cache->rollback_padded_ubos(plan);
            cache->end_prepare();
        } else {
            CHECK(ok && allocations == 2);
            CHECK(plan.prof_digest_absent == (frame == 2 ? pages + 1 : 0));
            CHECK(plan.prof_digest_changed == (frame == 3 ? 2 : 0));
            CHECK(!plan.prof_digest_forced && plan.prof_fin_subpage_ticks && plan.prof_fin_lookup_copy_ticks);
            CHECK(plan.prof_fin_pad_hash_ticks && plan.prof_fin_drain_work_ticks);
            CHECK(plan.prof_hash_wait_ticks >= plan.prof_fin_pad_hash_ticks + plan.prof_fin_pad_copy_ticks +
                  plan.prof_fin_subpage_ticks + plan.prof_fin_drain_work_ticks + plan.prof_fin_drain_wait_ticks +
                  plan.prof_fin_lookup_copy_ticks);
            if (frame < 4) {
                CHECK(plan.prof_fin_pad_copy_ticks && plan.padded_uploads.size() == 1);
                const auto& ubo = plan.padded_uploads[0];
                CHECK(ubo.valid_size == 512 && !std::memcmp(ubo.source.mapped, bytes.data() + 256, 512));
                CHECK(plan.uploads.size() == 1 && !std::memcmp(plan.uploads[0].source.mapped, bytes.data() + 32, 16));
                CHECK(plan.digests.size() == (frame == 2 ? pages : 1));
                for (const auto& u : plan.deferred_uploads) {
                    CHECK(!std::memcmp(u.source.mapped, src.data() + (u.address - base), u.source.size));
                }
            } else {
                CHECK(!plan.prof_fin_pad_copy_ticks && plan.padded_uploads.empty() &&
                      plan.deferred_uploads.empty() && plan.uploads.empty());
            }
            batch->flush_profile_ticks();
            cache->commit_clean_digests(plan);
            cache->commit_writes(plan);
            cache->commit_padded_ubos(plan);
        }
        ring.discard_submission(frame);
    }
    vk.createBuffer = create;
    observed = nullptr;

    // The first read widens to two pages. An intervening write on the
    // first page forces a subpage restage without a digest lookup.
    plan.reset();
    plan.serial = 5;
    plan.profile = &profile;
    plan.defer_subpages = true;
    cache->begin_prepare();
    CHECK(cache->stage(plan, {base + 64, page}, "first", cb, &f, error));
    CHECK(plan.write({base + 16, 4}, error));
    CHECK(cache->stage(plan, {base + 32, 16}, "second", cb, &f, error));
    CHECK(cache->finalize_stage(plan, error) && plan.prof_digest_forced == 1);
    CHECK(!plan.prof_digest_changed && !plan.prof_digest_absent && plan.uploads.size() == 1);
    batch->flush_profile_ticks();
    cache->end_prepare();
    ring.discard_submission(5);

    CHECK(profile.digest_absent == pages + 1 && profile.digest_changed == 2);
    std::string line;
    profile.frames = 1;
    profile.report(Profile::Clock::now(), Profile::fast_now(), false,
                   [](void* out, asagiri_log_level, const char* msg) { *static_cast<std::string*>(out) = msg; }, &line);
    for (auto name : {"rec_ops_us=", "rec_targets_us=", "rec_shader_us=",
                      "fin_pad_hash_us=", "fin_pad_copy_us=", "fin_subpage_us=", "fin_drain_work_us=",
                      "fin_drain_wait_us=", "fin_lookup_copy_us=", "padded_unaligned=", "padded_short=",
                      "digest_absent=", "digest_changed=2.0", "digest_forced=1.0"}) {
        CHECK(line.find(name) != std::string::npos);
    }
    CHECK(!profile.fin_pad_hash && !profile.fin_pad_copy && !profile.digest_changed && !profile.digest_absent);
}

void pixels(Fixture& f) {
    setup(f);
    auto layout = kVs;
    layout.entries[0].source_offset = 65536;
    f.shaders[0].binding_layout = &layout;
    auto& cache = asagiri_test_buffers(f.instance);
    cache.set_trust_write_notify(false);
    BufferCacheTest::parallel(cache);
    constexpr uint32_t dst = 0xc00000, bytes = 256 * page;
    f.memory[dst].resize(bytes);
    for (unsigned mode : {0u, 1u}) {
        auto list = draw(mode, kFloat);
        list.insert(list.end(), {kNvnOpCopyBuffer, 24, 24, 0, base, 0, dst, 0, bytes, 0});
        CHECK(f.submit(list, kTarget) && verify(f, mode));
    }
    const asagiri_range range{sizeof(range), kVersion, dst, bytes};
    CHECK(asagiri_range_need_read(f.instance, &range) == ASAGIRI_RESULT_OK);
    CHECK(!std::memcmp(f.memory[dst].data(), f.memory[base].data(), bytes));
    const auto* p = asagiri_test_profile(f.instance);
    CHECK(p && p->padded_short && p->fin_pad_copy && p->fin_pad_hash && p->fin_drain_work);
}

// T2. Use new offsets for each lookup to avoid the existing exact-span cache.
void pages(Fixture& f) {
    auto cache = std::make_unique<BufferCache>();
    auto storage = std::make_unique<BufferPlan>();
    auto& plan = *storage;
    auto counters = std::make_unique<Profile>();
    auto& profile = *counters;
    asagiri_callbacks cb{};
    cb.memory_find = Fixture::find;
    std::string error;
    auto reset = [&] {
        plan.reset();
        for (auto& e : plan.last_staged_page) { CHECK(e.page == UINT64_MAX); }
        plan.profile = &profile;
        plan.defer_subpages = true;
    };
    auto stage = [&](uint64_t address, uint64_t length = 16) {
        CHECK(cache->stage(plan, {address, length}, "test", cb, &f, error));
    };
    auto slot = [&](uint64_t address) -> const BufferPlan::StagedPageCacheEntry& {
        const auto p = address / page;
        return plan.last_staged_page[(p ^ (p >> 5)) & 7];
    };
    reset();
    for (unsigned i = 0; i < 8; ++i) {
        const auto address = base + i * page;
        stage(address);
        CHECK(slot(address).page == address / page);
    }
    for (unsigned i = 0; i < 8; ++i) { stage(base + i * page + 64); }
    CHECK(plan.span_hits == 8 && plan.hash_page_total == 8);
    CHECK(plan.write({base + 128, 4}, error));
    stage(base + 120);
    CHECK(plan.deferred_subpages.size() == 2 && plan.span_hits == 8);
    CHECK(plan.deferred_subpages[0].length == 8 && plan.deferred_subpages[1].address == base + 132);
    CHECK(slot(base).write_rev != plan.writes.size());
    stage(base + page + 80);
    CHECK(slot(base + page).write_rev == plan.writes.size() && plan.span_hits == 8);
    plan.has_large_write = true;
    stage(base + page + 96);
    CHECK(plan.span_hits == 8);
    stage(base + 8 * page);
    CHECK(slot(base + 8 * page).page != base / page + 8);

    // Two sparse CPU-only spans in one page cannot confer whole-page coverage.
    reset();
    constexpr auto sparse = base + 0x600000;
    f.memory[sparse].assign(64, 0x57);
    stage(sparse);
    stage(sparse + 32);
    CHECK(slot(sparse).page == UINT64_MAX && plan.deferred_subpages.size() == 2);

    reset();
    CHECK(plan.owned.mark_gpu_written(base + 256, 4));
    stage(base + 64);
    CHECK(slot(base).page == UINT64_MAX && !plan.staged_pages.contains(base));
    // Even knowledge of whole-page coverage is insufficient on an owned page.
    plan.staged_pages.insert(base);
    stage(base + 96);
    CHECK(slot(base).page == UINT64_MAX);

    for (auto boundary : {base + page, base + 65536}) {
        reset();
        stage(boundary - 64);
        stage(boundary - 8);
        CHECK(plan.hash_page_total == 2 && !plan.span_hits);
        const auto expected = boundary == base + page ? base + 65536 : base + 131072;
        CHECK(plan.requests.size() == 1 && plan.requests[0].end == expected);
        CHECK(slot(boundary).page == UINT64_MAX);
    }
}
} // namespace wave17_buffers

// T3. Fast and overflow bindings, active fields and render-enable sync.
void test_bindings() {
    using namespace asagiri_vk;
    using namespace asagiri_op;
    auto state = std::make_unique<VkRecordState>();
    auto& table = state->bindings;
    auto op = std::make_unique<DecodedOp>();
    VkRecordContext ctx{};
    // Legacy binding operations retain metadata but emit no Vulkan calls.
    ctx.command_buffer = reinterpret_cast<VkCommandBuffer>(state.get());
    auto record = [&] {
        CHECK(record_command_list(ctx, *state, op.get(), 1).code == VkRecordResultCode::Ok);
    };
    auto bind = [&](uint32_t stage, uint32_t slot, bool native) {
        op->code = kNvnOpBindTexture;
        const auto handle = 0xabc0000000000000ull | uint64_t(stage) << 32 | slot;
        op->value = BindTexture{stage, slot, handle, slot & 1, native ? handle + 1 : 0,
                                native ? 17u : 0u, uint32_t(native), native};
        record();
        const auto* found = table.find_texture(stage, slot);
        CHECK(found && found->stage == stage && found->slot == slot && found->handle == handle &&
              found->plural == (slot & 1) && found->has_native == native && found->resolved == native &&
              found->texture == (native ? handle + 1 : 0) && found->generation == (native ? 17u : 0u));
    };
    for (uint32_t stage = 0; stage < kMaxProgramStages; ++stage) {
        for (uint32_t slot = 0; slot < 32; ++slot) {
            CHECK(!table.find_texture(stage, slot));
            bind(stage, slot, true);
            CHECK(table.find_texture(stage, slot) == &table.tex_fast[stage][slot]);
        }
        CHECK(table.tex_mask[stage] == UINT32_MAX);
        for (uint32_t slot : {32u, 63u, 127u}) { bind(stage, slot, true); }
    }
    CHECK(table.extra_textures.size() == 3 * kMaxProgramStages);
    auto copy = std::make_unique<BindingTable>(table);
    CHECK(table == *copy);
    bind(5, 31, false);
    CHECK(table != *copy && copy->find_texture(5, 31)->has_native);
    table = *copy;
    bind(0, 32, false);
    CHECK(table != *copy && table.extra_textures.size() == copy->extra_textures.size());
    for (uint32_t slot = 0; slot < kMaxXfbStreams; ++slot) {
        op->code = kNvnOpBindBuffer;
        op->value = BindBuffer{3, 0, slot, 0, 0x1000 + slot * 256, 128};
        record();
        const auto* found = table.find_buffer(3, 0, slot);
        CHECK(found == &table.xfb[slot] && found->addr == 0x1000 + slot * 256 && found->size == 128);
    }
    CHECK(table.xfb_mask == 15);
    table.clear();
    for (uint32_t stage = 0; stage < kMaxProgramStages; ++stage) {
        CHECK(!table.tex_mask[stage]);
        for (uint32_t slot = 0; slot < kMaxBindSlots; ++slot) { CHECK(!table.find_texture(stage, slot)); }
    }
    CHECK(!table.xfb_mask && table.extra_textures.empty() && table.extra_buffers.empty());
    const auto empty = std::make_unique<BindingTable>();
    CHECK(table == *empty);
    bind(1, 9, false);
    *copy = table;
    CHECK(*copy == table && !copy->find_texture(5, 31) && !copy->find_texture(0, 32));

    // The full decoder independently names every field, including floats,
    // the native alignment gap and the 64-bit render-enable sync.
    auto compact = std::make_unique<VkRecordState>();
    constexpr uint32_t sizes[]{56, 64, 56, 32, 72, 144, 16, 24, 32, 24, 32};
    for (uint32_t kind = 0; kind < kBindStateKindCount; ++kind) {
        const auto n = sizes[kind];
        Words list{kNvnOpBindState, 32 + n, 32, n, kind, 1, 0, 0, 0, 0, 0, 0, 1, n, kind};
        while (list.size() < 12 + n / 4) { list.push_back(0x3f000000u + uint32_t(list.size())); }
        if (kind == 2) { list[15] = 7; }
        if (kind == kStateRenderEnable) { list[18] = list[19] = 0; }
        for (unsigned pass = 0; pass < 3; ++pass) {
            if (pass == 2) {
                if (kind == kStateRenderEnable) { list[19] = 0xfedcba98u; } // Sync alone changes.
                else { list[15] ^= 1; }
            }
            auto* bytes = reinterpret_cast<const uint8_t*>(list.data());
            const auto full = decode_command_list(bytes, list.size() * 4);
            DecodedStream stream;
            std::string error;
            CHECK(full.code == DecodeResultCode::Ok);
            CHECK(decode_command_stream_append(bytes, list.size() * 4, stream, error));
            const auto& expected = std::get<BindState>(full.ops.front().value).values;
            bool changed = pass == 1;
            CHECK(apply_compact_bind_state(*compact, stream.ops.front(), stream, changed, error));
            CHECK(changed == (pass != 1));
            update_queue_state(*state, full.ops.front());
            for (auto* s : {state.get(), compact.get()}) {
                auto& saved = s->pipeline.bind_state[kind];
                CHECK(s->pipeline.has_bind_state[kind]);
                CHECK(!std::memcmp(&saved, &expected, offsetof(BindStateValues, condition) + sizeof(expected.condition)));
                CHECK(saved.sync == (pass && kind != kStateRenderEnable ? UINT64_MAX : expected.sync));
                if (kind != kStateRenderEnable) { saved.sync = UINT64_MAX; } // Inactive bytes stay untouched.
                if (kind == 2) {
                    CHECK(s->pipeline.has_blend_target[expected.target]);
                    CHECK(s->pipeline.blend_targets[expected.target].target == expected.target);
                }
            }
        }
    }
}

namespace wave17_graphics {

// glslang -V -Os -g0 dual.frag
#if 0
#version 450
layout(location=0) in vec2 uv;
layout(location=0) out vec4 color;
layout(location=1) out vec4 secondary;
layout(set=1,binding=7) uniform A { vec4 a; };
layout(set=1,binding=5) uniform B { vec4 b; };
void main() {
    color = uv.x < 2 ? a : vec4(0);
    secondary = b;
}
#endif
constexpr uint32_t kDualFragment[] = {
    0x07230203, 0x00010000, 0x0008000b, 0x0000002c, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0008000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x00000009, 0x0000000c, 0x00000025,
    0x00030010, 0x00000004, 0x00000007, 0x00040047, 0x00000009, 0x0000001e, 0x00000000, 0x00040047,
    0x0000000c, 0x0000001e, 0x00000000, 0x00030047, 0x00000019, 0x00000002, 0x00050048, 0x00000019,
    0x00000000, 0x00000023, 0x00000000, 0x00040047, 0x0000001b, 0x00000021, 0x00000007, 0x00040047,
    0x0000001b, 0x00000022, 0x00000001, 0x00040047, 0x00000025, 0x0000001e, 0x00000001, 0x00030047,
    0x00000026, 0x00000002, 0x00050048, 0x00000026, 0x00000000, 0x00000023, 0x00000000, 0x00040047,
    0x00000028, 0x00000021, 0x00000005, 0x00040047, 0x00000028, 0x00000022, 0x00000001, 0x00020013,
    0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017,
    0x00000007, 0x00000006, 0x00000004, 0x00040020, 0x00000008, 0x00000003, 0x00000007, 0x0004003b,
    0x00000008, 0x00000009, 0x00000003, 0x00040017, 0x0000000a, 0x00000006, 0x00000002, 0x00040020,
    0x0000000b, 0x00000001, 0x0000000a, 0x0004003b, 0x0000000b, 0x0000000c, 0x00000001, 0x00040015,
    0x0000000d, 0x00000020, 0x00000000, 0x0004002b, 0x0000000d, 0x0000000e, 0x00000000, 0x00040020,
    0x0000000f, 0x00000001, 0x00000006, 0x0004002b, 0x00000006, 0x00000012, 0x40000000, 0x00020014,
    0x00000013, 0x0003001e, 0x00000019, 0x00000007, 0x00040020, 0x0000001a, 0x00000002, 0x00000019,
    0x0004003b, 0x0000001a, 0x0000001b, 0x00000002, 0x00040015, 0x0000001c, 0x00000020, 0x00000001,
    0x0004002b, 0x0000001c, 0x0000001d, 0x00000000, 0x00040020, 0x0000001e, 0x00000002, 0x00000007,
    0x0004002b, 0x00000006, 0x00000022, 0x00000000, 0x0007002c, 0x00000007, 0x00000023, 0x00000022,
    0x00000022, 0x00000022, 0x00000022, 0x0004003b, 0x00000008, 0x00000025, 0x00000003, 0x0003001e,
    0x00000026, 0x00000007, 0x00040020, 0x00000027, 0x00000002, 0x00000026, 0x0004003b, 0x00000027,
    0x00000028, 0x00000002, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8,
    0x00000005, 0x00050041, 0x0000000f, 0x00000010, 0x0000000c, 0x0000000e, 0x0004003d, 0x00000006,
    0x00000011, 0x00000010, 0x000500b8, 0x00000013, 0x00000014, 0x00000011, 0x00000012, 0x000300f7,
    0x00000018, 0x00000000, 0x000400fa, 0x00000014, 0x00000017, 0x00000021, 0x000200f8, 0x00000017,
    0x00050041, 0x0000001e, 0x0000001f, 0x0000001b, 0x0000001d, 0x0004003d, 0x00000007, 0x00000020,
    0x0000001f, 0x000200f9, 0x00000018, 0x000200f8, 0x00000021, 0x000200f9, 0x00000018, 0x000200f8,
    0x00000018, 0x000700f5, 0x00000007, 0x0000002b, 0x00000020, 0x00000017, 0x00000023, 0x00000021,
    0x0003003e, 0x00000009, 0x0000002b, 0x00050041, 0x0000001e, 0x00000029, 0x00000028, 0x0000001d,
    0x0004003d, 0x00000007, 0x0000002a, 0x00000029, 0x0003003e, 0x00000025, 0x0000002a, 0x000100fd,
    0x00010038,
};

// Deliberately list the higher binding first in both stages.
constexpr Bindings<2> layout(uint32_t stage, uint32_t low) {
    return {{sizeof(asagiri_binding_layout), kVersion, stage, stage, 2, sizeof(asagiri_binding_entry), 1, 1},
            {{low + 2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, ASAGIRI_BINDING_CB, low + 2, 16, 0, 0},
             {low, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, ASAGIRI_BINDING_CB, low, 16, 0, 0}}};
}

constexpr uint32_t kDual = 0x5000, kBase = 0x600000;

Words commands() {
    auto list = draw(1, kFloat, kUniform + 256, 4);
    Words indexed(list.end() - 14, list.end()), attrib, program;
    list.resize(list.size() - indexed.size());
    for (size_t i = 0; i < list.size();) {
        const auto end = i + 4 + list[i + 1] / 4;
        if (list[i] == kNvnOpBindVertexAttrib) { attrib.assign(list.begin() + i, list.begin() + end); }
        if (list[i] == kNvnOpBindProgram) { program.assign(list.begin() + i, list.begin() + end); }
        i = end;
    }
    auto stripe = [&](uint32_t x, uint32_t width) {
        list.insert(list.end(), {kNvnOpSetScissor, 24, 24, 0, 0, x, 0, width, kSide, 0});
        list.insert(list.end(), indexed.begin(), indexed.end());
    };
    auto ubo = [&](uint32_t stage, uint32_t binding, uint32_t offset) {
        list.insert(list.end(), {kNvnOpBindBuffer, 32, 32, 0, 0, stage, binding - 3, 0, kBase + offset, 0, 16, 0});
    };

    // T4. Four independently visible stripes reinterpret the same XY bits.
    stripe(0, 8);
    ubo(0, 3, 4); // unaligned after the first short UBO
    uint32_t x = 8;
    for (auto format : {0x17u, 0x18u, kFloat.format}) {
        attrib[4 + attrib[2] / 4 + 3] = format;
        list.insert(list.end(), attrib.begin(), attrib.end());
        stripe(x, 8);
        x += 8;
    }

    // Switch programs and specialize location 1 as the secondary blend source.
    program[4] = program[4 + program[2] / 4 + 2] = kDual;
    list.insert(list.end(), program.begin(), program.end());
    auto state = [&](Words native) {
        list.insert(list.end(), {kNvnOpBindState, 88, 32, 56, native[2], 1, 0, 0, 0, 0, 0, 0});
        native.resize(14);
        list.insert(list.end(), native.begin(), native.end());
    };
    state({kNativeVersion, 56, 0, 3, 8, 1});
    state({kNativeVersion, 56, 2, 0, 0, 0, 0, 0, 1, 1, 2, 18, 2, 1});

    // T5. All offsets differ and all buffers share one 64 KiB backing.
    ubo(0, 5, 256); ubo(0, 3, 512);
    ubo(1, 7, 768); ubo(1, 5, 1024);
    stripe(32, 16);
    ubo(0, 5, 1280); ubo(0, 3, 1536);
    ubo(1, 7, 1792); ubo(1, 5, 2048);
    stripe(48, 8);
    ubo(1, 7, 2304); ubo(1, 5, 2560);
    stripe(56, 8);
    return list;
}

void run() {
    constexpr auto vs = layout(0, 3), fs = layout(1, 5);
    auto storage = std::make_unique<Fixture>();
    auto& f = *storage;
    CHECK(f.init());
    setup(f);
    if (!f.ctx.dualSrcBlend) {
        for (auto format : {0x17u, 0x18u, kFloat.format}) {
            CHECK(f.submit(draw(1, {format, kVertices, 8}), kTarget) && verify(f, 1));
        }
        return;
    }
    asagiri_test_buffers(f.instance).set_trust_write_notify(false);
    f.programs[kDual] = f.programs[kProgram];
    f.program_shaders[{kDual, 0}] =
        {sizeof(asagiri_shader), kVersion, kQuadVertex, std::size(kQuadVertex), &vs, sizeof(vs)};
    f.program_shaders[{kDual, 1}] =
        {sizeof(asagiri_shader), kVersion, kDualFragment, std::size(kDualFragment), &fs, sizeof(fs)};
    observe(f.instance);
    auto& vk = asagiri_test_loader(f.instance);
    count<&RecordCounts::destroyed>(vk.destroyShaderModule);
    static PFN_vkCmdBindDescriptorSets bind;
    static PFN_vkCmdDrawIndexed issue;
    static unsigned draws;
    static std::vector<Words> calls;
    bind = vk.cmdBindDescriptorSets;
    issue = vk.commands.draw_indexed;
    vk.commands.draw_indexed = [](VkCommandBuffer cb, uint32_t n, uint32_t instances, uint32_t first,
                                  int32_t vertex, uint32_t base) {
        ++draws;
        issue(cb, n, instances, first, vertex, base);
    };
    vk.cmdBindDescriptorSets = [](VkCommandBuffer cb, VkPipelineBindPoint point, VkPipelineLayout layout,
                                  uint32_t first, uint32_t n, const VkDescriptorSet* sets,
                                  uint32_t count, const uint32_t* offsets) {
        if (draws >= 4 && point == VK_PIPELINE_BIND_POINT_GRAPHICS) {
            auto& call = calls.emplace_back(Words{draws, first, n});
            if (count) { call.insert(call.end(), offsets, offsets + count); }
        }
        bind(cb, point, layout, first, n, sets, count, offsets);
    };

    auto& page = f.memory[kBase];
    page.resize(4096);
    auto uniform = [&](uint32_t offset, std::array<float, 4> value) {
        std::memcpy(page.data() + offset, value.data(), sizeof(value));
    };
    for (auto offset : {256u, 512u, 1280u, 1536u}) { uniform(offset, {0.25f}); }
    uniform(1024, {}); uniform(2048, {0, 0, 0, 1}); uniform(2560, {});
    uniform(1792, {0, 0, 1, 1}); uniform(2304, {0, 1, 1, 1});

    // T6. Vary the first dual-source color and evict both programs between groups
    // of submissions. The next Backend::begin must collect the retired variants.
    const auto list = commands();
    const auto* p = asagiri_test_profile(f.instance);
    CHECK(p);
    bool initial = false, changed = false;
    for (unsigned frame = 0; frame < 24; ++frame) {
        if (frame && frame % 6 == 0) {
            for (auto id : {kProgram, kDual}) {
                const asagiri_object_event event{sizeof(event), kVersion, ASAGIRI_OBJECT_PROGRAM, id, 1};
                CHECK(asagiri_object_changed(f.instance, &event) == ASAGIRI_RESULT_OK);
            }
        }
        uniform(4, {0.25f, float(frame % 2)});
        uniform(768, {float(frame % 2), 1, 0, 1});
        calls.clear();
        draws = 0;
        CHECK(f.submit(list, kTarget));
        asagiri_test_wait_retired(f.instance);
        CHECK(f.pixels.size() == 4 * kSide * kSide);
        for (unsigned i = 0; i < kSide * kSide; ++i) {
            const auto x = i % kSide, y = i / kSide;
            const Pixel expected = x < 32 ? kTexels[y < 32 ? 0 : 2] :
                                   x < 48 ? Pixel{uint8_t(255 * (frame % 2)), 255, 0, 255} :
                                   x < 56 ? Pixel{255, 0, 255, 255} : Pixel{0, 255, 255, 255};
            CHECK(!std::memcmp(f.pixels.data() + 4 * i, expected.data(), 4));
        }
        initial |= p->digest_absent > 0;
        changed |= p->digest_changed && p->padded_short && p->padded_unaligned && p->span_hits &&
                   p->fin_pad_hash && p->fin_pad_copy && p->fin_subpage && p->fin_drain_work && p->fin_lookup_copy &&
                   p->rec_ops && p->rec_targets && p->rec_shader && p->rec_set_hit;
        CHECK(draws == 7);
        CHECK(calls == std::vector<Words>{{4, 0, 2, 512, 256, 1024, 768},
                                          {5, 0, 2, 1536, 1280, 2048, 1792},
                                          {6, 1, 1, 2560, 2304}});
    }
    CHECK(counts.graphics >= 5 * 24 && counts.destroyed >= 6);
    CHECK(initial && changed);
}
} // namespace wave17_graphics

int main() {
#ifdef _WIN32
    _putenv_s("ASAGIRI_PROFILE", "1");
#else
    setenv("ASAGIRI_PROFILE", "1", 1);
#endif
    auto f = std::make_unique<Fixture>();
    CHECK(f->init());
    wave17_buffers::overlap(*f);
    wave17_buffers::pixels(*f);
    wave17_buffers::pages(*f);
    f.reset();
    test_bindings();
    wave17_graphics::run();
}
