// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "backend.h"
#include "record_counts.h"
#include "textured_fixture.h"
#include "xfb_shaders.h"

#include <bit>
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

// Compare publication, ownership revalidation and errors after each edit.
// Expire page hints to exercise both exact ways even on fully mapped pages.
void checked_staging(bool profiled) {
    constexpr uint64_t base = 0x800000, region = 65536;
    constexpr Span span{base + 64, 32}, adjacent{base + 128, 16};
    struct Guest {
        Fixture f;
        std::vector<std::pair<uint64_t, uint64_t>> reads;
    };
    asagiri_callbacks cb{};
    cb.memory_find = [](void* data, uint64_t a, uint64_t n) {
        auto& guest = *static_cast<Guest*>(data);
        guest.reads.emplace_back(a, n);
        return Fixture::find(&guest.f, a, n);
    };
    struct Side {
        Guest guest;
        BufferCache cache;
        BufferPlan plan;
        BufferPlan::StagedBinding binding{};
        std::string error;
    };
    auto left = std::make_unique<Side>(), right = std::make_unique<Side>();
    auto profile = std::make_unique<Profile>();
    for (auto* s : {left.get(), right.get()}) {
        s->guest.f.memory[base].resize(2 * region);
        s->cache.begin_prepare();
    }
    auto reset = [&](uint64_t serial) {
        for (auto* s : {left.get(), right.get()}) {
            s->plan.reset();
            CHECK(!s->plan.stage_fast);
            s->plan.stage_fast = s == right.get();
            s->plan.profile = profiled ? profile.get() : nullptr;
            s->plan.serial = serial;
            s->plan.defer_subpages = true;
        }
    };
    auto& a = left->plan;
    auto& b = right->plan;
    // A wrapped byte extent would alias one live write or an empty vector.
    constexpr auto wrap = (SIZE_MAX >> std::countr_zero(sizeof(BufferPlan::Write))) + 1;
    CHECK(b.writes.empty() && b.same_revision(0) && !b.same_revision(1) && !b.same_revision(wrap));
    b.writes.emplace_back();
    CHECK(b.same_revision(1) && !b.same_revision(0) && !b.same_revision(wrap + 1) && !b.same_revision(SIZE_MAX));
    b.writes.clear();
    CHECK(b.same_revision(0) && !b.same_revision(wrap));

    auto stage = [&](Span request, bool bind = false, bool expected = true) {
        auto run = [&](Side& s) {
            s.error.clear();
            return bind ? s.cache.stage_binding(s.plan, s.binding, request, "VB", cb, &s.guest, s.error)
                        : s.cache.stage(s.plan, request, "UBO", cb, &s.guest, s.error);
        };
        CHECK(run(*left) == expected && run(*right) == expected);
        CHECK(left->error == right->error && left->guest.reads == right->guest.reads);
        CHECK(a.span_hits == b.span_hits && a.hash_page_total == b.hash_page_total &&
              a.deferred_subpages.size() == b.deferred_subpages.size());
        CHECK((b.prof_buffer_stage_ticks != 0) == profiled);
        const auto& x = left->binding;
        const auto& y = right->binding;
        CHECK(x.span.address == y.span.address && x.span.size == y.span.size && x.serial == y.serial &&
              x.write_rev == y.write_rev && x.stamp == y.stamp);
        const auto set = BufferPlan::span_index(request);
        CHECK(a.staged_spans_rr[set] == b.staged_spans_rr[set]);
        for (unsigned i = 0; i < 2; ++i) {
            const auto& l = a.staged_spans[set][i];
            const auto& r = b.staged_spans[set][i];
            CHECK(l.address == r.address && l.size == r.size && l.epoch == r.epoch && l.stamp == r.stamp &&
                  l.write_rev == r.write_rev && l.writes == r.writes);
        }
    };
    auto write = [&](Span w) {
        CHECK(a.write(w, left->error) && b.write(w, right->error));
    };
    reset(1);
    stage(span, true);
    stage(span, true);
    stage(adjacent);
    stage(adjacent, true);
    stage({base + 256, 16}, true);
    stage({base + 256, 8}, true);
    stage(span, true);
    reset(2);
    stage(span, true);
    for (uint8_t way : {0, 1}) {
        reset(3 + way);
        for (auto* plan : {&a, &b}) { plan->staged_spans_rr[BufferPlan::span_index(span)] = way; }
        stage(span);
        a.last_staged_page.fill({});
        b.last_staged_page.fill({});
        stage(span);
        write({base + region, 8});
        stage(span, true); // unchanged stamp
        write(adjacent);
        stage(span, true); // changed stamp, disjoint write
        write(adjacent);
        stage(span); // repeated write, unchanged union
        a.write_stamp_gen_ = b.write_stamp_gen_ = UINT32_MAX;
        write(span);
        stage(span, true); // exact overlap must reuse this way
        write({base + 4 * region, 65 * 4096});
        stage(span, true); // large write still permits exact slow revalidation
        stage(span);
        stage({base + region - 8, 16});
    }
    reset(7);
    stage(span, true);
    stage({base, 0}, true, false);
    stage({UINT64_MAX - 7, 16}, false, false);
    stage({UINT64_MAX - 32, 8}, true, false);
    cb.memory_find = nullptr;
    stage({base + 8 * region, 16}, true, false);
    left->cache.end_prepare();
    right->cache.end_prepare();
}

void run() {
    checked_staging(false);
    checked_staging(true);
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

namespace wave19_stream {
using namespace asagiri_res;

// T3. Native stream zero follows an unrelated stream. Two legacy packets
// override it in order, even if the winning stride is zero.
Words program(uint32_t count = 8, uint32_t stride = 8, uint32_t mask = 1) {
    Words list{kNvnOpBindProgram, 744 + 152, 744, 152, kProgram, 0, 1, 0, mask, 1, count, 0,
               0x200301c0, 0, 2, stride, 0x200301c0, 0, 2, 44};
    list.resize(4 + 744 / 4);
    list.insert(list.end(), {kNativeVersion, 152, kProgram, 0, 1, mask, 1, 0, 1, 1});
    list.resize(list.size() + 56 / 4);
    list.insert(list.end(), {2, 1, 100, 0, 0, 24, 0});
    list.resize(4 + (744 + 152) / 4);
    return list;
}

Words buffer(uint32_t kind, uint32_t stage, uint32_t slot, uint32_t addr, uint32_t bytes = 16) {
    return {kNvnOpBindBuffer, 56, 32, 24, kind, stage, slot, 0, addr, 0, bytes, 0,
            kNativeVersion, 24, 0, 0, 0, 0};
}

void append(Words& list, const Words& next) { list.insert(list.end(), next.begin(), next.end()); }

void parity(Fixture& f) {
    asagiri_objects::Cache objects;
    auto backend = std::make_unique<Backend>();
    asagiri_create_info info{};
    info.host_memory_type_index = f.host_type;
    info.user_data = &f;
    info.callbacks.object_find = Fixture::object;
    backend->init(f.ctx.device, f.ctx.vk.loader, info, objects);
    auto batch = std::make_unique<Batch>();
    auto& q = backend->queue;
    std::string error;
    auto decode = [&](const Words& w, DecodedStream& stream, ProgramDecode mode = ProgramDecode::Submission) {
        return decode_command_stream_append(reinterpret_cast<const uint8_t*>(w.data()), w.size() * 4,
                                            stream, error, nullptr, mode);
    };
    auto compare = [&](uint32_t count, uint32_t first, uint32_t mask, uint32_t expected) {
        const auto w = program(count, first, mask);
        DecodedStream full, fast;
        CHECK(decode(w, full, ProgramDecode::Full) && decode(w, fast));
        CHECK(fast.arena.empty() && fast.ops.size() == 1 && full.ops.size() == 1);
        auto expanded = std::make_unique<DecodedOp>();
        full.ops[0].expand(full, *expanded);
        const auto& b = std::get<BindProgram>(expanded->value);
        CHECK(b.word_count == count && b.stage_count == 1 && b.stages[0].xfb[1].stride == 24);
        if (count >= 4) { CHECK(b.words[3] == first); }
        q.feedback_stride = 99;
        uint32_t reference = 99;
        CHECK(fast.ops[0].program(fast) == full.ops[0].program(full, &reference));
        CHECK(!backend->prepare_stream(*batch, q, fast, fast.lists[0], error));
        CHECK(q.feedback_stride == expected && reference == expected);
    };
    compare(8, 8, 1, 8);
    compare(8, 0, 1, 0);
    compare(3, 8, 1, 24);
    compare(0, 0, 1, 24);
    compare(8, 8, 2, 99);

    // A legacy winner must not hide errors in the native records. Leave
    // earlier lists intact and discard even a valid prefix of the bad list.
    for (uint32_t field : {0, 4, 56}) {
        auto invalid = program();
        invalid[4 + (744 + 40 + field) / 4] = 7;
        auto list = buffer(0, 1, 2, kUniform);
        append(list, invalid);
        DecodedStream fast, full;
        CHECK(decode(program(), fast));
        CHECK(!decode(list, full, ProgramDecode::Full));
        const auto reason = error;
        CHECK(!decode(list, fast) && error == reason && fast.status == full.status);
        CHECK(fast.lists.size() == 1 && fast.ops.size() == 1 && fast.arena.empty());
        uint32_t saved = 0;
        CHECK(fast.ops[0].program(fast, &saved).program == kProgram && saved == 8);
    }

    auto ref = std::make_unique<State>(q.state);
    auto bind = [&](uint32_t kind, uint32_t stage, uint32_t slot, uint32_t bytes = 16) {
        auto list = buffer(kind, stage, slot, kUniform, bytes);
        auto legacy = decode_command_list(reinterpret_cast<const uint8_t*>(list.data()), list.size() * 4);
        DecodedStream fast;
        CHECK(legacy.ops.size() == 1 && decode(list, fast));
        ref->dirty_mask = q.state.dirty_mask = 0;
        ref->vb_dirty_mask = q.state.vb_dirty_mask = 0;
        asagiri_vk::update_queue_state(*ref, legacy.ops[0]);
        CHECK(!backend->prepare_stream(*batch, q, fast, fast.lists[0], error));
        CHECK(ref->bindings == q.state.bindings && ref->dirty_mask == q.state.dirty_mask &&
              ref->vb_dirty_mask == q.state.vb_dirty_mask);
    };
    const auto& b = q.state.bindings;
    bind(0, 2, 15);
    bind(0, 2, 15);
    CHECK(b.ubo_mask[2] == 0x8000 && b.ubo_rev[2] == 1);
    ref->bindings.ubo_mask[2] = q.state.bindings.ubo_mask[2] = 0;
    bind(0, 2, 15);
    bind(0, 2, 15, 0);
    bind(0, 2, 16);
    CHECK(!b.ubo_mask[2] && b.ubo_rev[2] == 3);
    bind(1, 4, 0);
    bind(1, 4, 0);
    bind(1, 4, 16);
    bind(1, 5, 0);
    bind(1, 6, 0);
    CHECK(batch->ssbo_bind_rev == 1 && b.ssbo_mask[4] == 1 && b.ssbo_mask[5] == 1);
    bind(1, 4, 0, 0);
    CHECK(batch->ssbo_bind_rev == 2 && !b.ssbo_mask[4]);
    bind(2, 0, 3);
    bind(2, 0, 3);
    CHECK(b.vb_mask == 8 && q.state.vb_dirty_mask == 8);
    bind(2, 0, 3, 0);
    bind(3, 0, 3);
    CHECK(!b.vb_mask && b.xfb_mask == 8 && !q.state.vb_dirty_mask);
    CHECK(!batch->prof_prep_ops && !batch->prof_prep_expanded);

    auto profile = std::make_unique<Profile>();
    batch->plan.profile = profile.get();
    const Words pool{kNvnOpSetSamplerPool, 16, 16, 0, kTexPool, 0, 1, 0};
    for (bool pool_first : {false, true}) {
        for (const auto& rejected : {buffer(3, 1, 0, kUniform), buffer(3, 0, 4, kUniform)}) {
            auto list = program();
            append(list, buffer(0, 2, 15, kUniform, 0));
            const auto offset = list.size() * 4;
            append(list, pool_first ? pool : rejected);
            append(list, pool_first ? rejected : pool);
            DecodedStream fast;
            CHECK(decode(list, fast));
            const auto* bad = backend->prepare_stream(*batch, q, fast, fast.lists[0], error);
            CHECK(bad && bad->offset == offset && ref->bindings == b);
            CHECK(error == (pool_first ? "descriptor pool kind mismatch" :
                                         "invalid transform feedback buffer slot or stage"));
        }
    }
    batch->flush_profile_ticks();
    CHECK(profile->prep_ops == 12 && profile->prep_expanded == 2);
    DecodedStream reserved;
    reserved.reserve_bytes(64 * 32);
    CHECK(reserved.ops.empty() && reserved.ops.capacity() >= 64);
}

void capture(Fixture& f) {
    if (!f.ctx.transformFeedback) { std::fprintf(stderr, "Skipped XFB capture on unsupported device\n"); return; }
    static constexpr asagiri_binding_layout xfb{sizeof(xfb), kVersion, 0, 0, 0, sizeof(asagiri_binding_entry), 1, 1};
    f.shaders[0] = {sizeof(asagiri_shader), kVersion, kCaptureVertex, std::size(kCaptureVertex), &xfb, sizeof(xfb)};
    constexpr uint32_t output = 0x500100, control = 0x510100;
    constexpr float expected[]{-0.25f, 0.5f, 0.75f, 0.5f, 0.75f, -0.5f};
    constexpr uint32_t counters[]{8, 24, 0, 0, 0};
    f.memory[output].resize(sizeof(expected), 0xcd);
    f.memory[control].resize(sizeof(counters), 0xcd);
    Words list;
    auto emit = [&](uint32_t op, const Words& raw, const Words& native = {}) {
        const uint32_t r = raw.size() * 4, n = native.size() * 4;
        list.insert(list.end(), {op, r + n, r, n});
        append(list, raw);
        append(list, native);
    };
    emit(kNvnOpSetRenderTargets, Words(128));
    const auto side = std::bit_cast<uint32_t>(16.f);
    emit(kNvnOpSetViewport, {0, 0, 0, side, side, 0});
    emit(kNvnOpSetScissor, {0, 0, 0, 16, 16, 0});
    emit(kNvnOpSetRaster, {1, 1, 0, 0}, {kNativeVersion, 16, 1, 1});
    append(list, program());
    append(list, buffer(2, 0, 0, kFloat.address, 40));
    Words stream{1, 8}, attrib{1};
    stream.resize(34);
    attrib.resize(18);
    emit(kNvnOpBindVertexStream, stream);
    emit(kNvnOpBindVertexAttrib, attrib, {kNativeVersion, 24, 1, 0x16, 0, 0});
    append(list, buffer(3, 0, 0, output, sizeof(expected)));
    emit(kNvnOpTransformFeedback, {0, 0, control, 0});
    emit(kNvnOpDraw, {0, 4, 0, 3, 0, 0, 1, 0, 0, 1});
    emit(kNvnOpTransformFeedback, {1, 0, control, 0});
    CHECK(f.submit(list));
    asagiri_test_wait_retired(f.instance);
    for (auto address : {output, control}) {
        const asagiri_range range{sizeof(range), kVersion, address, f.memory[address].size()};
        CHECK(asagiri_range_need_read(f.instance, &range) == ASAGIRI_RESULT_OK);
    }
    CHECK(!std::memcmp(f.memory[output].data(), expected, sizeof(expected)));
    CHECK(!std::memcmp(f.memory[control].data(), counters, sizeof(counters)));
    CHECK(asagiri_test_profile(f.instance)->prep_ops == 12);
}

void merged_writes() {
    constexpr uint64_t base = 0x800000, page = 4096;
    auto cache = std::make_unique<BufferCache>();
    auto plan = std::make_unique<BufferPlan>();
    cache->begin_prepare();
    for (uint64_t i = 1; i <= 4; ++i) { plan->digests.emplace_back(base + i * page, asagiri_mem::Digest128{1, i}); }
    for (uint64_t i = 0; i < 6; ++i) { plan->subpage_digests.push_back({base + i * 4, 4, {1, i}}); }
    cache->commit_clean_digests(*plan);
    cache->commit_writes(*plan);

    plan->reset();
    cache->begin_prepare();
    std::string error;
    constexpr unsigned offsets[]{8, 0, 4, 0, 16};
    for (uint32_t i = 0; i < std::size(offsets); ++i) {
        CHECK(plan->write_inline({base + offsets[i], 4}, &i, error));
    }
    CHECK(plan->write({base + 2 * page - 4, 8}, error));
    plan->erased_pages.push_back(base + 3 * page);
    CHECK(plan->batch_writes.entries().size() == 3 && plan->writes.size() == 6);
    cache->commit_writes(*plan);
    for (uint32_t i = 0; i < std::size(offsets); ++i) {
        const auto& w = plan->writes[i];
        CHECK(w.span.address == base + offsets[i] && w.inline_len == 4 && !std::memcmp(w.inline_data.data(), &i, 4));
    }
    for (unsigned i = 0; i < 6; ++i) {
        CHECK(BufferCacheTest::has_digest(*cache, base + i * 4, 4) == (i == 3 || i == 5));
    }
    for (unsigned i = 1; i <= 4; ++i) { CHECK(BufferCacheTest::has_digest(*cache, base + i * page) == (i == 4)); }
}

void run() {
    merged_writes();
    auto f = std::make_unique<Fixture>();
    CHECK(f->init());
    setup(*f);
    f->programs[kProgram].stage_mask = 1;
    parity(*f);
    capture(*f);
}
} // namespace wave19_stream

int main() {
#ifdef _WIN32
    _putenv_s("ASAGIRI_PROFILE", "1");
#else
    setenv("ASAGIRI_PROFILE", "1", 1);
#endif
    wave19_buffers::run();
    wave19_cache::run();
    wave19_stream::run();
}
