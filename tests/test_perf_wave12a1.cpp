// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "buffer_cache.h"
#include "render_fixture.h"

#include <cstdlib>

asagiri_res::BufferCache& asagiri_test_buffers(asagiri*);

namespace asagiri_res {
struct BufferCacheTest {
    static void threads(BufferCache& cache, unsigned n) { cache.max_threads_ = n; }
    static bool drained(BufferCache& cache) {
        std::lock_guard lock(cache.hash_mutex_);
        return !cache.workers_.empty() && cache.pending_chunks_.empty() && !cache.active_workers_;
    }
    static bool published(BufferCache& cache, size_t count) {
        std::lock_guard lock(cache.hash_mutex_);
        return cache.pending_chunks_.size() == count;
    }
};
} // namespace asagiri_res

namespace {
using namespace asagiri_res;
using render_test::Fixture;
constexpr uint32_t base = 0x800000, dst = 0xc00000, page = 4096;

void check(bool ok, const char* why) {
    if (!ok) { std::fprintf(stderr, "wave12a1: %s\n", why); std::abort(); }
}

void parity(Fixture& f, unsigned threads) {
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
    uint64_t serial = 0;
    auto& bytes = f.memory[base];
    constexpr auto cap = BufferPlan::HashChunk::kCap;
    for (unsigned n : {1, 63, 64, 65, 231}) {
        bytes.resize(n * page);
        for (size_t i = 0; i < bytes.size(); ++i) { bytes[i] = uint8_t(i * 67 + i / page); }
        cache.erase_digests(base, bytes.size());
        for (unsigned pass = 0; pass < 5; ++pass) {
            if (pass == 2) {
                bytes.back() ^= 9;
                if (n > 64) { bytes[63 * page + 1] ^= 7; }
            }
            if (pass == 3) { for (unsigned i = 0; i < n; ++i) { ++bytes[i * page]; } }
            plan.serial = ++serial;
            cache.begin_prepare();
            check(cache.stage(plan, {base, bytes.size()}, "input", cb, &f, error), "T1 stage");
            check(plan.hash_page_total == n && plan.hash_chunk_count == (n + cap - 1) / cap &&
                  BufferCacheTest::published(cache, threads > 1 ? n / cap : 0), "T1 published before finalize");
            if (pass == 4) { cache.invalidate(base, 1); }
            check(cache.finalize_stage(plan, error), "T1 finalize");
            size_t dirty = 0, uploads = 0;
            for (unsigned i = 0; i < n; ++i) {
                const auto& item = plan.hash_chunks[i / cap]->pages[i % cap];
                const bool changed = pass == 0 || pass == 3 || (pass == 4 && !i) ||
                                     (pass == 2 && (i == n - 1 || (i == 63 && n > 64)));
                const auto digest = asagiri_mem::hash_bytes_128(bytes.data() + i * page, page);
                check(item.computed == digest && item.changed == changed, "T1 page parity");
                if (!changed) { continue; }
                check(plan.digests.at(dirty++) == std::pair{uint64_t(base + i * page), digest}, "T1 digest order");
                if (!i || !plan.hash_chunks[(i - 1) / cap]->pages[(i - 1) % cap].changed) {
                    check(plan.deferred_uploads.at(uploads++).address == base + i * page, "T1 run start");
                }
            }
            size_t uploaded = 0;
            for (const auto& u : plan.deferred_uploads) {
                check(!std::memcmp(bytes.data() + (u.address - base), u.source.mapped, u.source.size), "T1 bytes");
                uploaded += u.source.size;
            }
            check(dirty == plan.digests.size() && uploads == plan.deferred_uploads.size() &&
                  uploaded == dirty * page, "T1 dirty runs");
            cache.commit_clean_digests(plan);
            cache.commit_writes(plan);
            ring.discard_submission(serial);
            auto* first = plan.hash_chunks[0].get();
            plan.reset();
            check(!plan.hash_chunk_count && !plan.hash_page_total && !first->count &&
                  first == plan.hash_chunks[0].get(), "T1 retained chunks");
        }
    }

    // A GPU-owned neighbor outside the requested bytes still prevents widening.
    cache.begin_prepare();
    plan.serial = ++serial;
    plan.owned.mark_gpu_written(base + 32, 4);
    Profile profile;
    plan.profile = &profile;
    auto stage = [&](uint32_t offset) {
        check(cache.stage(plan, {base + offset, 8}, "gap", cb, &f, error), "T3 gap");
    };
    stage(0);
    stage(48);
    check(plan.uploads.size() == 2 && plan.erased_pages == std::vector<uint64_t>{base}, "T3 one page erasure");
    check(plan.write({base + page, 4}, error) && plan.batch_writes_rev == 1, "T4 new coverage");
    check(plan.write({base + page, 2}, error) && plan.batch_writes_rev == 1, "T4 repeat coverage");
    stage(0);
    check(plan.span_hits == 1, "T4 unrelated span hit");
    check(plan.write({base + 4, 4}, error) && plan.batch_writes_rev == 2, "T4 changed coverage");
    stage(0);
    check(plan.span_hits == 1 && !plan.staged_subpages.overlaps_gpu_written(base + 4, 4), "T4 overlap");
    cache.end_prepare();
    ring.discard_submission(serial);
    plan.reset();
    check(plan.batch_writes.empty() && !plan.batch_writes_rev, "T4 reset");
}

std::vector<uint32_t> copy(uint32_t bytes) {
    return {asagiri_op::kNvnOpCopyBuffer, 24, 24, 0, base, 0, dst, 0, bytes, 0};
}

void rollback(Fixture& f) {
    auto& cache = asagiri_test_buffers(f.instance);
    BufferCacheTest::threads(cache, 3);
    cache.set_trust_write_notify(false);
    constexpr uint32_t bytes = 256 * page;
    f.memory[base].assign(bytes, 0x42);
    f.memory[dst].resize(bytes);
    const uint32_t bad[] = {UINT32_MAX, 0, 0, 0};
    const asagiri_command_list invalid{sizeof(invalid), ASAGIRI_INTERFACE_VERSION, bad, sizeof(bad)};
    check(!f.submit(copy(bytes), 0, {invalid}) && f.written.empty(), "T2 refusal");
    check(BufferCacheTest::drained(cache), "T2 abort drained");
    std::fill(f.memory[base].begin(), f.memory[base].end(), 0x79);
    check(f.submit(copy(bytes)) && BufferCacheTest::drained(cache), "T2 retry");
    const asagiri_range range{sizeof(range), ASAGIRI_INTERFACE_VERSION, dst, bytes};
    check(asagiri_range_need_read(f.instance, &range) == ASAGIRI_RESULT_OK &&
          f.memory[dst] == f.memory[base], "T2 exact retry");
}

void fragmented(bool tracked) {
    static unsigned lookups, runs;
    lookups = runs = 0;
    Fixture f;
    f.find_run = [](void*, uint64_t, uint64_t, uint64_t* run) -> void* { ++runs; *run = 0; return nullptr; };
    check(f.init(nullptr, Fixture::ready, [](void* data, uint64_t address, uint64_t size) {
        ++lookups;
        return Fixture::find(data, address, size);
    }), "T3 fixture");
    auto& cache = asagiri_test_buffers(f.instance);
    cache.set_trust_write_notify(tracked);
    constexpr uint32_t block = 65536;
    for (unsigned i = 0; i < 4; ++i) { f.memory[base + i * block].assign(block, uint8_t(11 + i)); }
    f.memory[dst].resize(4 * block);
    check(f.submit(copy(4 * block)) && lookups >= 4 && lookups <= 8 && !runs, "T3 bounded memory_find only");
    f.find_run = nullptr;
    const asagiri_range range{sizeof(range), ASAGIRI_INTERFACE_VERSION, dst, 4 * block};
    check(asagiri_range_need_read(f.instance, &range) == ASAGIRI_RESULT_OK, "T3 read");
    for (unsigned i = 0; i < 4; ++i) {
        check(!std::memcmp(f.memory[dst].data() + i * block, f.memory[base + i * block].data(), block), "T3 bytes");
    }
}
} // namespace

int main() {
    Fixture f;
    check(f.init(), "fixture");
    parity(f, 1);
    parity(f, 4);
    rollback(f);
    fragmented(false);
    fragmented(true);
}
