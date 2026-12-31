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
    Profile profile;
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
    CHECK(profile.digest_absent == pages + 1 && profile.digest_changed == 2);
    std::string line;
    profile.frames = 1;
    profile.report(Profile::Clock::now(), 0, false,
                   [](void* out, asagiri_log_level, const char* msg) { *static_cast<std::string*>(out) = msg; }, &line);
    for (auto name : {"fin_pad_hash_us=", "fin_pad_copy_us=", "fin_subpage_us=", "fin_drain_work_us=",
                      "fin_drain_wait_us=", "fin_lookup_copy_us=", "padded_unaligned=", "padded_short=",
                      "digest_absent=", "digest_changed=2.0", "digest_forced=0.0"}) {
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
    Profile profile;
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
        CHECK(plan.requests.size() == 1 && plan.requests[0].end == (boundary == base + page ? base + 65536 : base + 131072));
        CHECK(slot(boundary).page == UINT64_MAX);
    }
}
} // namespace wave17_buffers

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
}
