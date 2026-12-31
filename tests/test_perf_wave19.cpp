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

int main() {
#ifdef _WIN32
    _putenv_s("ASAGIRI_PROFILE", "1");
#else
    setenv("ASAGIRI_PROFILE", "1", 1);
#endif
    wave19_buffers::run();
}
