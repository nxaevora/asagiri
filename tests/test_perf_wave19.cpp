// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "backend.h"
#include "record_counts.h"
#include "textured_fixture.h"

#include <cstdlib>

const asagiri_res::Profile* asagiri_test_profile(asagiri*);
asagiri_res::BufferCache& asagiri_test_buffers(asagiri*);

#define CHECK(...) do { if (!(__VA_ARGS__)) { \
    std::fprintf(stderr, "wave19 line %d: %s\n", __LINE__, #__VA_ARGS__); std::abort(); \
} } while (false)

#include "hash_fixture.h"

namespace wave19_buffers {
using namespace asagiri_res;

void coverage() {
    constexpr uint64_t base = 0x800000, page = 4096, region = 65536;
    auto guest = std::make_unique<Fixture>();
    guest->memory[base].resize(2 * region);
    auto cache = std::make_unique<BufferCache>();
    auto profile = std::make_unique<Profile>();
    auto storage = std::make_unique<BufferPlan>();
    auto& plan = *storage;
    asagiri_callbacks cb{};
    cb.memory_find = Fixture::find;
    std::string error;
    auto reset = [&] {
        plan.reset();
        plan.serial = 1;
        plan.profile = profile.get();
        plan.defer_subpages = true;
    };
    auto stage = [&](Span span) { CHECK(cache->stage(plan, span, "UBO", cb, guest.get(), error)); };
    cache->begin_prepare();

    // Bytes on either side of a GPU interval must stay narrow, even when
    // the entire page is mapped and the request lies outside owned's bounds.
    constexpr Span exact{base + 32, 16};
    for (const auto offset : {16u, 48u}) {
        reset();
        CHECK(plan.owned.mark_gpu_written(base + offset, 16));
        stage(exact);
        CHECK(!plan.hash_page_total && plan.deferred_subpages.size() == 1);
        const auto& sub = plan.deferred_subpages[0];
        CHECK(sub.address == exact.address && sub.length == exact.size);
        CHECK(!stage_fast_hit(plan, {base + 128, 16}));
    }
    // Force the page cache and the exact-span cache independently.
    constexpr Span alias{base + page + 32, 16}, disjoint{base + 2 * page, 16};
    stage({base + page, 16});
    const auto ticks = plan.prof_buffer_stage_ticks;
    for (unsigned i = 0; i < 32; ++i) {
        CHECK(stage_fast_hit(plan, alias));
        CHECK(stage_fast_hit(plan, exact));
    }
    CHECK(plan.span_hits == 64 && plan.prof_buffer_stage_ticks > ticks);
    CHECK(plan.write(disjoint, error) && plan.batch_writes_rev == 1);
    CHECK(!stage_fast_hit(plan, alias)); // M2, page
    CHECK(!stage_fast_hit(plan, exact)); // M2, exact span
    CHECK(plan.span_hits == 64);
    stage(exact);
    stage({base + page + 64, 16});
    CHECK(stage_fast_hit(plan, alias) && stage_fast_hit(plan, exact));
    CHECK(plan.write(disjoint, error) && plan.batch_writes_rev == 1 && plan.writes.size() == 2);
    CHECK(!stage_fast_hit(plan, alias) && !stage_fast_hit(plan, exact));
    stage(exact);
    CHECK(plan.write(exact, error) && !stage_fast_hit(plan, exact));
    CHECK(plan.write({base + 4 * region, 65 * page}, error) && plan.has_large_write);
    stage({base + page + 128, 16});
    CHECK(!stage_fast_hit(plan, alias));

    // Insert before, between and after existing runs. Verify every page
    // appears once and cross-region coverage still requests one backing.
    reset();
    CHECK(!stage_fast_hit(plan, alias) && !stage_fast_hit(plan, exact));
    stage({base + 17 * page, page});
    stage({base + 14 * page, page});
    stage({base + 13 * page, 7 * page});
    CHECK(plan.hash_page_total == 7 && plan.staged_pages.contains_range(base + 13 * page, base + 20 * page));
    CHECK(plan.request({base + 4 * region, page}, error));
    stage({base + region - 8, 16});
    CHECK(plan.last_req_start == base && plan.last_req_end == base + 2 * region && plan.hash_page_total == 7);

    // Isolate a per-binding hit by evicting both span caches.
    reset();
    BufferPlan::StagedBinding binding{};
    auto bind = [&] { CHECK(cache->stage_binding(plan, binding, alias, "VB", cb, guest.get(), error)); };
    bind();
    plan.last_staged_page.fill({});
    ++plan.staged_spans_epoch;
    bind();
    CHECK(plan.span_hits == 1 && plan.hash_page_total == 1);
    CHECK(plan.write(disjoint, error));
    bind();
    CHECK(plan.span_hits == 1);
    reset();
    ++plan.serial;
    CHECK(plan.write(disjoint, error)); // Same raw write count as the previous binding.
    bind();
    CHECK(!plan.span_hits && plan.hash_page_total == 1);
    cache->end_prepare();
}

void run() {
    coverage();
    hash_fixture::run();
}
} // namespace wave19_buffers

namespace wave19_cache {
using namespace asagiri_res;

void alternating(Fixture& f) {
    // Warm the texture upload before counting either stage.
    auto list = draw(0, kFloat);
    CHECK(f.submit(list, kTarget) && verify(f, 0));
    asagiri_test_wait_retired(f.instance);
    const auto& p = *asagiri_test_profile(f.instance);
    const auto hits = p.last_stage_hits.load();
    Words program;
    for (size_t i = 0; i < list.size();) {
        const auto end = i + 4 + list[i + 1] / 4;
        if (list[i] == kNvnOpBindProgram) { program.assign(list.begin() + i, list.begin() + end); }
        i = end;
    }
    CHECK(!program.empty());
    const Words issue(list.end() - 14, list.end());
    for (unsigned i = 1; i < 100; ++i) {
        const auto id = kProgram + i % 10;
        f.programs[id] = f.programs[kProgram];
        program[4] = program[4 + program[2] / 4 + 2] = id;
        list.insert(list.end(), program.begin(), program.end());
        list.insert(list.end(), issue.begin(), issue.end());
    }
    CHECK(f.submit(list, kTarget) && verify(f, 0));
    asagiri_test_wait_retired(f.instance);
    CHECK(p.last_stage_hits >= hits + 160); // At least 80 complete VS/FS pairs.
}

void mutations(bool indirect) {
    auto fixture = std::make_unique<Fixture>();
    auto& f = *fixture;
    CHECK(f.init());
    setup(f);
    // Use a dynamic CB as the handle source in one run, CB2 in the other.
    Bindings<5> fs{};
    fs.header = kFs.header;
    fs.header.entry_count = 5;
    std::copy_n(kFs.entries, 4, fs.entries);
    fs.entries[4] = kVs.entries[0];
    if (indirect) {
        fs.entries[1].source_bank = 3;
        fs.entries[1].source_offset = 0;
        fs.entries[1].aux_flags |= 1u << 20;
    }
    f.shaders[1].binding_layout = &fs;
    f.shaders[1].binding_layout_size = sizeof(fs);
    constexpr uint32_t other = kTexture + 4096, data = 0x600000;
    auto& tic = f.memory[kTexTable];
    f.pools[kTexPool].entry_count = 3;
    f.pools[kTexPool].byte_size = 96;
    tic.resize(96);
    std::memcpy(tic.data() + 64, tic.data() + 32, 32);
    std::memcpy(tic.data() + 68, &other, 4);
    f.memory[kTexture].assign(64, 160);
    f.memory[other].assign(64, 224);
    f.memory[data].resize(4096);
    auto list = draw(0, kFloat);
    const Words issue(list.end() - 14, list.end());
    list.resize(list.size() - issue.size());
    for (unsigned i = 0; i < 2; ++i) {
        const uint32_t handle = (1u << 20) | (1 + i);
        std::memcpy(f.memory[data].data() + i * 256, &handle, 4);
        if (indirect || !i) {
            list.insert(list.end(), {kNvnOpBindBuffer, 32, 32, 0, 0, 1, 0, 0, data + 256 * i, 0, 16, 0});
        } else {
            list.insert(list.end(), {kNvnOpBindTexture, 24, 24, 0, 1, 0, handle, 0, 0, 0});
        }
        list.insert(list.end(), {kNvnOpSetScissor, 24, 24, 0, 0, i * 32, 0, 32, kSide, 0});
        list.insert(list.end(), issue.begin(), issue.end());
    }
    CHECK(f.submit(list, kTarget));
    asagiri_test_wait_retired(f.instance);
    const auto& p = *asagiri_test_profile(f.instance);
    const auto hits = p.last_stage_hits.load();
    CHECK(f.submit(list, kTarget));
    asagiri_test_wait_retired(f.instance);
    CHECK(p.last_stage_hits == hits + 1); // Only VS is unchanged.
    CHECK(f.pixels.size() == 4 * kSide * kSide);
    for (unsigned i = 0; i < kSide * kSide; ++i) {
        CHECK(f.pixels[i * 4] == (i % kSide < 32 ? 160 : 224));
    }
}

void rotations(Fixture& f) {
    // One VS memo rotates over 20 independent ordinary regions plus a padded
    // offset. Its second pass fits only if overflow extends beyond 16 ways.
    auto list = draw(0, kFloat);
    const Words issue(list.end() - 14, list.end());
    list.resize(list.size() - issue.size());
    const auto& p = *asagiri_test_profile(f.instance);
    const auto pad = p.dyn_back_pad.load(), dev = p.dyn_back_dev.load(), evict = p.dyn_back_evict.load();
    const auto hits = p.last_stage_hits.load();
    auto add = [&](unsigned i) {
        const auto addr = 0x800000u + i * 0x20000;
        f.memory[addr] = f.memory[kUniform];
        list.insert(list.end(), {kNvnOpBindBuffer, 32, 32, 0, 0, 0, 0, 0, addr, 0, i ? 16u : 4u, 0});
        list.insert(list.end(), issue.begin(), issue.end());
    };
    for (unsigned pass = 0; pass < 2; ++pass) {
        for (unsigned i = 0; i <= 20; ++i) { add(i); }
    }
    for (unsigned i = 21; i <= 40; ++i) { add(i); }
    // All nine newly admitted regions must survive, including overflow
    // replacements. Cycling just the inline victims would thrash here.
    for (unsigned i = 32; i <= 40; ++i) { add(i); }
    CHECK(f.submit(list, kTarget) && verify(f, 0));
    asagiri_test_wait_retired(f.instance);
    CHECK(p.last_stage_hits >= hits + 70);
    CHECK(p.dyn_back_pad == pad + 1 && p.dyn_back_dev == dev + 39);
    CHECK(p.dyn_back_evict == evict + 9 && !p.dyn_back_base && !p.dyn_back_range);
}

void replay(Fixture& f) {
    auto objects = std::make_unique<asagiri_objects::Cache>();
    auto backend = std::make_unique<Backend>();
    auto batch = std::make_unique<Batch>();
    auto& state = batch->initial;
    asagiri_create_info info{};
    info.host_memory_type_index = f.host_type;
    backend->init(f.ctx.device, f.ctx.vk.loader, info, *objects);
    auto bind = [&](uint32_t addr, uint32_t size) {
        const Words list{kNvnOpBindBuffer, 32, 32, 0, 2, 0, 2, 0, addr, 0, size, 0};
        DecodedStream stream;
        std::string error;
        CHECK(decode_command_stream_append(reinterpret_cast<const uint8_t*>(list.data()), list.size() * 4,
                                           stream, error));
        CHECK(backend->record(*batch, {}, state, stream, stream.lists.front(), error));
    };
    state.vb_dirty_mask = state.dirty_mask = 0;
    bind(kVertices, 40);
    CHECK(state.vb_dirty_mask == 4 && (state.dirty_mask & asagiri_vk::kDirtyVertexLayout));
    state.vb_dirty_mask = state.dirty_mask = 0;
    bind(kVertices, 40);
    CHECK(!state.vb_dirty_mask);
    bind(kVertices, 56);
    bind(kVertices, 56);
    CHECK(state.vb_dirty_mask == 4 && state.bindings.vb[2].size == 56);
    state.vb_dirty_mask = 0;
    bind(kVertices + 256, 56);
    CHECK(state.vb_dirty_mask == 4 && state.bindings.vb[2].addr == kVertices + 256);
    state.vb_dirty_mask = state.dirty_mask = 0;
    bind(0, 0);
    CHECK(state.vb_dirty_mask == 4 && !state.bindings.vb_mask && (state.dirty_mask & asagiri_vk::kDirtyVertexLayout));
}

void run() {
    for (bool rotate : {false, true}) {
        auto f = std::make_unique<Fixture>();
        CHECK(f->init());
        setup(*f);
        if (rotate) { rotations(*f); }
        else { alternating(*f); replay(*f); }
    }
    mutations(false);
    mutations(true);
}
} // namespace wave19_cache

int main() {
#ifdef _WIN32
    _putenv_s("ASAGIRI_PROFILE", "1");
#else
    setenv("ASAGIRI_PROFILE", "1", 1);
#endif
    wave19_buffers::run();
    wave19_cache::run();
}
