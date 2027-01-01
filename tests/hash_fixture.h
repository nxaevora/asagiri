// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#pragma once

namespace asagiri_res {
struct BufferCacheTest {
    static void threads(BufferCache& c, unsigned n) { c.max_threads_ = n; }
    static bool has_digest(BufferCache& c, uint64_t address, uint32_t length = 0) {
        std::shared_lock lock(c.digest_mutex_);
        return length ? c.subpage_digests_.find(address, length) != nullptr : c.digests_.find(address) != nullptr;
    }
    static bool drained(BufferCache& c) {
        std::lock_guard lock(c.hash_mutex_);
        return c.pending_jobs_.empty() && !c.next_job_ && !c.active_workers_;
    }
    static bool published(BufferCache& c, size_t pages, size_t padded, size_t subpages) {
        using Kind = BufferCache::HashJob::Kind;
        std::lock_guard lock(c.hash_mutex_);
        auto count = [&](Kind kind) {
            return size_t(std::count_if(c.pending_jobs_.begin(), c.pending_jobs_.end(),
                                        [kind](const auto& job) { return job.kind == kind; }));
        };
        return count(Kind::Pages) == pages && count(Kind::PaddedRange) == padded &&
               count(Kind::SubpageRange) == subpages;
    }
    static bool compared(BufferCache& c) {
        std::lock_guard lock(c.hash_mutex_);
        CHECK(c.workers_.size() == 3 && c.pending_jobs_.size() == 10);
        return c.next_job_ == c.pending_jobs_.size() && !c.active_workers_;
    }
};
} // namespace asagiri_res

namespace hash_fixture {
using namespace asagiri_res;
constexpr uint32_t base = 0x800000, padded = 0xa00000, sparse = 0xb00000;
constexpr unsigned page = 4096, count = 273, late = 128 + 69;
static_assert(BufferPlan::HashChunk::kCap == 128);

struct Result {
    std::vector<uint8_t> uploads, pixels;
    std::vector<std::pair<uint64_t, asagiri_mem::Digest128>> digests;
    bool operator==(const Result&) const = default;
};

// T1. Each tile reads its own short VS uniform and sparse FS storage buffer.
// The vertex binding covers two whole chunks and a 17-page tail.
void render(Fixture& f, unsigned threads) {
    auto& cache = asagiri_test_buffers(f.instance);
    cache.set_trust_write_notify(false);
    BufferCacheTest::threads(cache, threads);
    auto list = draw(0, kFloat);
    const Words indexed(list.end() - 14, list.end());
    list.resize(list.size() - indexed.size());
    list.insert(list.end(), {kNvnOpBindBuffer, 32, 32, 0, 2, 0, 0, 0, base, 0, count * page, 0});
    for (unsigned i = 0; i < 256; ++i) {
        list.insert(list.end(), {kNvnOpBindBuffer, 32, 32, 0, 0, 0, 0, 0, padded + i * 256, 0, 4, 0,
                                 kNvnOpBindBuffer, 32, 32, 0, 1, 1, 0, 0, sparse + i * 256, 0, 16, 0,
                                 kNvnOpSetScissor, 24, 24, 0, 0, (i % 16) * 4, (i / 16) * 4, 4, 4, 0});
        list.insert(list.end(), indexed.begin(), indexed.end());
    }
    CHECK(f.submit(list, kTarget) && verify(f, 0));
    asagiri_test_wait_retired(f.instance);
}

// A fresh staging ring makes its first allocation inside copy_padded.
// GA1 requires all jobs to have retired even before this allocation fails.
void fail_copy(BufferCache& cache, BufferPlan& plan, VulkanLoader& vk, std::string& error) {
    static BufferCache* observed;
    observed = &cache;
    const auto create = vk.createBuffer;
    vk.createBuffer = [](VkDevice, const VkBufferCreateInfo*, const VkAllocationCallbacks*, VkBuffer*) {
        CHECK(BufferCacheTest::drained(*observed));
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    };
    CHECK(!cache.finalize_stage(plan, error) && error == "vkCreateBuffer failed for staging");
    vk.createBuffer = create;
    observed = nullptr;
    CHECK(BufferCacheTest::drained(cache) && plan.deferred_padded[0].changed);
    CHECK(plan.padded_commits.empty() && plan.padded_uploads.empty());
    cache.rollback_padded_ubos(plan);
    cache.end_prepare();
}

// Inject writes into the successful allocation on retry. Both worker
// decisions must be refreshed after padded allocation, before publication.
void retry_copy(BufferCache& cache, BufferPlan& plan, Fixture& f, std::string& error) {
    auto& vk = f.ctx.vk.loader;
    static decltype(vk.createBuffer) create;
    static Fixture* guest;
    static BufferCache* observed;
    guest = &f;
    observed = &cache;
    create = vk.createBuffer;
    vk.createBuffer = [](VkDevice device, const VkBufferCreateInfo* info, const VkAllocationCallbacks* alloc,
                         VkBuffer* out) {
        if (guest) {
            CHECK(BufferCacheTest::drained(*observed));
            ++guest->memory.at(base)[late * page + 64];
            observed->invalidate(base + late * page + 64, 1);
            constexpr auto last = sparse + 256 * (count - 1);
            ++guest->memory.at(last)[8];
            observed->invalidate(last + 8, 1);
            guest = nullptr;
        }
        return create(device, info, alloc, out);
    };
    CHECK(cache.finalize_stage(plan, error) && !guest);
    vk.createBuffer = create;
    observed = nullptr;
}

Result exercise(unsigned threads, bool diag = false, asagiri_log_fn log = nullptr, bool shadow = false) {
    auto fixture = std::make_unique<Fixture>();
    auto& f = *fixture;
    CHECK(f.init(log));
    setup(f);
    auto& src = f.memory[base];
    src = f.memory[kVertices];
    src.resize(count * page);
    auto& constants = f.memory[padded];
    constants.resize(count * 256);
    for (unsigned i = 0; i < count; ++i) {
        src[i * page + 64] = uint8_t(i);
        std::memcpy(constants.data() + i * 256, f.memory[kUniform].data(), 16);
        constants[i * 256 + 8] = uint8_t(i);
        auto& block = f.memory[sparse + i * 256];
        block = f.memory[kStorage];
        block[8] = uint8_t(i + 7);
    }
    Result result;
    render(f, threads);
    result.pixels = f.pixels;

    auto& vk = f.ctx.vk.loader;
    DeviceMemoryAllocator memory;
    memory.init(f.ctx.device, &vk, f.host_type, false);
    StagingRing ring;
    ring.init(f.ctx.device, &vk, &memory);
    auto cache = std::make_unique<BufferCache>();
    cache->init(f.ctx.device, &vk, &memory, &ring);
    cache->set_trust_write_notify(false);
    BufferCacheTest::threads(*cache, threads);
    auto storage = std::make_unique<BufferPlan>();
    auto& plan = *storage;
    auto profile = std::make_unique<Profile>();
    asagiri_callbacks cb{};
    cb.memory_find = Fixture::find;
    std::string error;
    decltype(&plan.deferred_padded[0]) first_pad = nullptr;
    decltype(&plan.deferred_subpages[0]) first_sub = nullptr;
    for (unsigned frame = 1; frame <= 6; ++frame) {
        if (frame == 3) {
            for (unsigned i : {63u, 64u, 127u, 128u, count - 1}) { ++src[i * page + 64]; }
            ++f.memory[sparse + 256 * 259][8];
        }
        plan.reset();
        CHECK(!plan.diag);
        if (diag) { plan.diag.emplace(); }
        if (shadow && !plan.shadow) { plan.shadow = std::make_unique<BufferShadow>(); }
        plan.profile = profile.get();
        plan.serial = frame;
        plan.defer_subpages = true;
        cache->begin_prepare();
        CHECK(cache->stage(plan, {base, src.size()}, "vertex", cb, &f, error));
        for (unsigned i = 0; i < count; ++i) {
            uint32_t slot, epoch;
            CHECK(cache->stage_padded_ubo(plan, {padded + 256 * i, 16}, "ubo", cb, &f, slot, epoch, error));
            CHECK(slot == i && cache->stage(plan, {sparse + 256 * i, 16}, "ssbo", cb, &f, error));
            if (i == 63 && threads > 1) {
                // M1. Both first chunks must be published even before the next append.
                CHECK(BufferCacheTest::published(*cache, 2, 1, 1));
            }
            if (frame == 1 && i == 0) {
                first_pad = &plan.deferred_padded[0];
                first_sub = &plan.deferred_subpages[0];
            }
        }
        CHECK(first_pad == &plan.deferred_padded[0] && first_sub == &plan.deferred_subpages[0]);
        CHECK(plan.hash_page_total == count && plan.hash_chunk_count == 3);
        CHECK(plan.deferred_padded.size() == count && plan.deferred_subpages.size() == count);
        if (threads > 1) { CHECK(BufferCacheTest::published(*cache, 2, 4, 4)); }
        else { CHECK(BufferCacheTest::drained(*cache)); }
        if (frame == 6) {
            // Abort without entering finalize or waiting for workers first.
            cache->end_prepare();
            CHECK(BufferCacheTest::drained(*cache));
            cache->rollback_padded_ubos(plan);
            plan.reset();
            ring.discard_submission(frame);
            break;
        }
        if (frame == 1) {
            fail_copy(*cache, plan, vk, error);
            ring.discard_submission(frame);
            continue;
        }
        const auto& chunk = *plan.hash_chunks[1];
        const auto& target = chunk.pages[late - 128];
        if (frame == 3 || frame == 5) {
            if (threads > 1) {
                // Release the queue lock on each unsuccessful poll. Only workers
                // have run so far, and none can still read the mutated page.
                while (!BufferCacheTest::compared(*cache)) { std::this_thread::yield(); }
                CHECK(first_pad->computed == asagiri_mem::hash_bytes_128(first_pad->host, first_pad->size));
                CHECK(first_sub->computed == asagiri_mem::hash_bytes_128(first_sub->host, first_sub->length));
                // The writer must overturn an actual hit, even when the
                // individual invalidation leaves the guest bytes unchanged.
                const auto& small = plan.deferred_subpages[129];
                CHECK(small.compared_gen && small.was_present && small.hit);
                CHECK(target.was_present && !target.changed && !(chunk.dirty_hi & (1ull << 5)));
            }
            std::thread writer([&] {
                ++src[late * page + 64];
                ++constants[256 * 130 + 8];
                if (frame == 5) {
                    ++f.memory[sparse + 129 * 256][8];
                    cache->invalidate(0, UINT64_MAX);
                } else {
                    cache->invalidate(sparse + 129 * 256 + 8, 1);
                    cache->invalidate(base + late * page + 64, 1);
                    cache->invalidate(padded + 256 * 130 + 8, 1);
                }
            });
            writer.join();
        }
        if (frame == 2) { retry_copy(*cache, plan, f, error); }
        else { CHECK(cache->finalize_stage(plan, error)); }
        CHECK(BufferCacheTest::drained(*cache));
        if (frame == 3 || frame == 5) {
            CHECK(!plan.deferred_subpages[129].hit);
        }
        CHECK(plan.prof_fin_lookup_ticks + plan.prof_fin_page_copy_ticks + plan.prof_fin_subpage_copy_ticks <=
              plan.prof_fin_lookup_copy_ticks);
        if (frame == 3) {
            CHECK(target.changed && (chunk.dirty_hi & (1ull << 5))); // W18 M1
            CHECK(plan.prof_digest_absent == 3 && plan.prof_digest_changed == 6);
        }
        CHECK(plan.prof_hash_wait_ticks >= plan.prof_fin_pad_hash_ticks + plan.prof_fin_pad_copy_ticks +
              plan.prof_fin_subpage_ticks + plan.prof_fin_drain_work_ticks + plan.prof_fin_drain_wait_ticks +
              plan.prof_fin_lookup_copy_ticks);
        const auto pages = frame == 2 || frame == 5 ? count : frame == 3 ? 6u : 0u;
        // Frame two invalidated the last subpage, so it cannot publish
        // a reusable digest until frame three. The late invalidation of
        // subpage 129 similarly prevents publication until frame four.
        const auto small = frame == 2 || frame == 5 ? count : frame == 3 ? 3u : 1u;
        const auto prefixes = frame == 2 ? count : frame == 3 || frame == 5 ? 1u : 0u;
        CHECK(plan.digests.size() == pages && plan.upload_bytes == pages * page + small * 16);
        if (diag) {
            const auto& d = *plan.diag;
            CHECK(d.reconciled() && d.attempts == count + 1 && d.drains == 1);
            CHECK(d.deferred_pages == count && d.page_hash_bytes == count * page);
            CHECK(d.padded_hash_bytes == count * 16 && d.subpage_hash_bytes == count * 16);
            CHECK(d.copy_bytes == plan.upload_bytes && d.padded_copy_bytes == prefixes * 16);
            CHECK(d.subpages == count && d.subpage_bytes == count * 16);
            if (frame == 5) {
                CHECK(d.page_rehash_bytes == count * page && d.subpage_rehash_bytes == count * 16);
                CHECK(d.padded_rehash_bytes == count * 16);
            }
        }
        if (shadow) {
            const auto& s = *plan.shadow;
            CHECK(s.terminals() == count + 1 && !s.false_positive);
            CHECK(s.pages[1] == pages && s.pages[0] == count - pages);
            CHECK(s.allocated_bytes == plan.upload_bytes + prefixes * 16);
            CHECK(s.allocations == plan.deferred_uploads.size() + small + prefixes);
            CHECK(s.publications == (threads == 1 ? 0 : 13));
        }
        CHECK(plan.uploads.size() == small && plan.subpage_digests.size() == small);
        CHECK(plan.padded_uploads.size() == prefixes && plan.padded_commits.size() == prefixes);
        auto save = [&](uint64_t addr, const StagingSlice& slice) {
            const auto* bytes = Fixture::find(&f, addr, slice.size);
            CHECK(bytes && !std::memcmp(slice.mapped, bytes, slice.size));
            result.uploads.insert(result.uploads.end(), slice.mapped, slice.mapped + slice.size);
        };
        bool reuploaded = false;
        for (const auto& u : plan.deferred_uploads) {
            save(u.address, u.source);
            reuploaded |= u.address <= target.gva && target.gva + page <= u.address + u.source.size;
        }
        CHECK(frame != 3 || reuploaded);
        for (const auto& u : plan.uploads) { save(u.address, u.source); }
        for (const auto& u : plan.padded_uploads) { save(padded + 256 * u.slot_id, u.source); }
        auto digest = [&](uint64_t addr, size_t size, asagiri_mem::Digest128 value) {
            const auto* bytes = static_cast<const uint8_t*>(Fixture::find(&f, addr, size));
            CHECK(bytes && asagiri_mem::hash_bytes_128(bytes, size) == value);
            result.digests.emplace_back(addr, value);
        };
        for (const auto& [addr, hash] : plan.digests) { digest(addr, page, hash); }
        for (const auto& s : plan.subpage_digests) { digest(s.address, s.length, s.digest); }
        for (const auto& p : plan.padded_commits) { digest(padded + 256 * p.slot_id, p.size, p.digest); }
        cache->commit_clean_digests(plan);
        cache->commit_writes(plan);
        cache->commit_padded_ubos(plan);
        ring.discard_submission(frame);
    }
    return result;
}

void run() {
    const auto serial = exercise(1);
    CHECK(serial == exercise(4));
}
} // namespace hash_fixture
