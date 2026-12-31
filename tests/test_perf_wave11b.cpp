// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "buffer_cache.h"
#include "record_counts.h"
#include "render_fixture.h"

#include <algorithm>
#include <cstdlib>

asagiri_res::BufferCache& asagiri_test_buffers(asagiri*);

namespace asagiri_res {
struct BufferCacheTest {
    static void force_wrap(PageSet& set) { set.epoch_ = UINT32_MAX; }
    static unsigned threads(const BufferCache& cache) { return cache.max_threads_; }
    static size_t workers(const BufferCache& cache) { return cache.workers_.size(); }
    static bool digest(BufferCache& cache, uint64_t page, asagiri_mem::Digest128& out) {
        std::lock_guard lock(cache.digest_mutex_);
        const auto* digest = cache.digests_.find(page);
        if (digest) { out = *digest; }
        return digest != nullptr;
    }
};
} // namespace asagiri_res

namespace {
using namespace asagiri_res;
using namespace asagiri_op;
using render_test::Fixture;
using List = std::vector<uint32_t>;
constexpr uint32_t kPage = 4096, kBytes = 129 * kPage;
constexpr uint32_t kSource = 0x100000, kResult = 0x300000;

void check(bool ok, const char* why) {
    if (!ok) { std::fprintf(stderr, "wave11b: %s\n", why); std::abort(); }
}

void env(const char* name, const char* value) {
#if defined(_WIN32)
    check(!_putenv_s(name, value ? value : ""), "set environment");
#else
    check(!(value ? setenv(name, value, 1) : unsetenv(name)), "set environment");
#endif
}

void thread_config() {
    auto configured = [](const char* primary, const char* fallback) {
        env("SNX_ARCEUS_ASAGIRI_HASH_THREADS", primary);
        env("ASAGIRI_HASH_THREADS", fallback);
        BufferCache cache;
        cache.init({}, nullptr, nullptr, nullptr);
        check(!BufferCacheTest::workers(cache), "init starts no workers");
        return BufferCacheTest::threads(cache);
    };
    const unsigned cores = std::thread::hardware_concurrency();
    const auto expected = cores >= 4 ? std::min(6u, cores / 2) : 1u;
    check(configured(nullptr, nullptr) == expected && configured(nullptr, "4x") == expected, "thread default");
    check(configured("6", "2") == 6 && configured(nullptr, "2") == 2, "thread variable priority");
    check(configured(nullptr, "-1") == 1 && configured(nullptr, "99") == 8, "thread bounds");
}

void copy(List& list, uint32_t src, uint32_t dst, uint32_t bytes) {
    list.insert(list.end(), {kNvnOpCopyBuffer, 24, 24, 0, src, 0, dst, 0, bytes, 0});
}

void read(Fixture& f, uint32_t bytes) {
    const asagiri_range range{sizeof(range), ASAGIRI_INTERFACE_VERSION, kResult, bytes};
    check(asagiri_range_need_read(f.instance, &range) == ASAGIRI_RESULT_OK, "read GPU result");
}

struct Copy {
    VkDeviceSize offset, bytes;
    unsigned barriers;
};
std::vector<Copy> copies;
void observe_copies(Fixture& f) {
    render_test::observe(f.instance);
    auto& vk = asagiri_test_loader(f.instance);
    static PFN_vkCmdCopyBuffer original;
    original = vk.cmdCopyBuffer;
    vk.cmdCopyBuffer = [](VkCommandBuffer cb, VkBuffer src, VkBuffer dst, uint32_t count, const VkBufferCopy* list) {
        for (uint32_t i = 0; i < count; ++i) {
            copies.push_back({list[i].dstOffset, list[i].size, render_test::counts.transfer_dependencies});
        }
        original(cb, src, dst, count, list);
    };
    copies.clear();
}

struct Results {
    std::vector<asagiri_mem::Digest128> digests;
    std::vector<uint8_t> bytes;
    bool operator==(const Results&) const = default;
};

Results frames(unsigned threads) {
    env("ASAGIRI_HASH_THREADS", threads == 1 ? "1" : "4");
    Fixture f;
    check(f.init(), "T3 instance");
    observe_copies(f);
    auto& cache = asagiri_test_buffers(f.instance);
    check(!BufferCacheTest::workers(cache), "T3 lazy worker creation");
    auto& source = f.memory[kSource];
    source.resize(kBytes);
    for (size_t i = 0; i < source.size(); ++i) { source[i] = uint8_t(i * 17 + i / kPage); }
    List list;
    copy(list, kSource, kResult, kBytes);
    Results out;
    for (unsigned frame = 0; frame < 3; ++frame) {
        if (frame == 2) {
            for (auto i : {31, 32, 128}) { source[i * kPage + 9] ^= 0xa5; }
        }
        copies.clear();
        f.memory[kResult].assign(kBytes, 0xcd);
        f.split = frame == 1; // Force one host mapping per page on the unchanged frame.
        check(f.submit(list), "T3 submit");
        asagiri_test_wait_retired(f.instance);
        f.split = false;
        // The final command copies the device buffer into the readback destination.
        if (frame == 0) {
            check(copies.size() == 2 && !copies[0].offset && copies[0].bytes == kBytes, "T3 cold upload");
        } else if (frame == 1) {
            check(copies.size() == 1, "T3 unchanged pages");
        } else {
            check(copies.size() == 3, "T3 two dirty runs");
            if (copies[0].offset > copies[1].offset) { std::swap(copies[0], copies[1]); }
            check(copies[0].offset == 31 * kPage && copies[0].bytes == 2 * kPage &&
                  copies[1].offset == 128 * kPage && copies[1].bytes == kPage, "T3 exact coalescing");
        }
        check(BufferCacheTest::workers(cache) == threads - 1, "T3 requested worker count");
        for (uint32_t off = 0; off < kBytes; off += kPage) {
            auto& d = out.digests.emplace_back();
            check(BufferCacheTest::digest(cache, kSource + off, d) &&
                  d == asagiri_mem::hash_bytes_128(source.data() + off, kPage), "T3 committed page digest");
        }
        read(f, kBytes);
        const auto& result = f.memory[kResult];
        check(result == source, "T3 uploaded GPU bytes");
        out.bytes.insert(out.bytes.end(), result.begin(), result.end());
    }
    return out;
}

void overlap() {
    Fixture f;
    check(f.init(), "T4 instance");
    observe_copies(f);
    auto& cache = asagiri_test_buffers(f.instance);
    f.memory[kSource].assign(kPage, 0x37);
    f.memory[kResult].resize(kPage + 128);
    List list;
    copy(list, kSource, kResult, kPage);
    list.insert(list.end(), {kNvnOpClearBuffer, 24, 24, 0, kSource + 16, 0, 16, 0, 0xabcd1234, 0});
    copy(list, kSource + 64, kResult + kPage, 128);
    check(f.submit(list), "T4 submit");
    asagiri_test_wait_retired(f.instance);
    check(!BufferCacheTest::workers(cache), "T4 tiny submission runs inline");
    check(copies.size() == 4 && !copies[0].offset && copies[0].bytes == kPage &&
          copies[1].offset == 64 && copies[1].bytes == 128, "T4 deferred copy before partial copy");
    check(copies[0].barriers < copies[1].barriers && copies[1].barriers < copies[2].barriers,
          "T4 barrier between overlapping writes and before draw");
    asagiri_mem::Digest128 stale;
    check(!BufferCacheTest::digest(cache, kSource, stale), "T4 written page digest discarded");
    read(f, kPage + 128);
    check(std::ranges::all_of(f.memory[kResult], [](auto b) { return b == 0x37; }), "T4 both reads preserved");
}

void rollback() {
    Fixture f;
    check(f.init(), "T5 instance");
    auto& cache = asagiri_test_buffers(f.instance);
    auto& vk = asagiri_test_loader(f.instance);
    static const auto create = vk.createBuffer;
    static unsigned staging_allocations = 0;
    vk.createBuffer = [](VkDevice dev, const VkBufferCreateInfo* info, const VkAllocationCallbacks* a, VkBuffer* out) {
        if (info->size == StagingRing::kDefaultChunkBytes && ++staging_allocations == 1) {
            return VK_ERROR_OUT_OF_DEVICE_MEMORY;
        }
        return create(dev, info, a, out);
    };
    f.memory[kSource].assign(kBytes, 0x56);
    f.memory[kResult].resize(kBytes + 32);
    List list;
    copy(list, kSource, kResult, kBytes);
    check(!f.submit(list) && staging_allocations == 1 && BufferCacheTest::workers(cache) == 3,
          "T5 staging failure after parallel hashing");
    // Partial pages now join the whole pages at finalization. A malformed
    // second list must reject both before allocating any more staging.
    f.memory[0x200000].assign(32, 0x78);
    copy(list, 0x200000, kResult + kBytes, 32);
    const uint32_t bad[] = {UINT32_MAX, 0, 0, 0};
    const asagiri_command_list extra{sizeof(extra), ASAGIRI_INTERFACE_VERSION, bad, sizeof(bad)};
    check(!f.submit(list, 0, {extra}) && staging_allocations == 1 && f.written.empty(),
          "T5 rejected list never publishes writes");
    asagiri_mem::Digest128 stale;
    check(!BufferCacheTest::digest(cache, kSource, stale), "T5 rejected digest discarded");
    check(f.submit(list) && staging_allocations == 2, "T5 retry stages whole pages and partial spans in one allocation");
    asagiri_test_wait_retired(f.instance);
    read(f, kBytes + 32);
    const auto& result = f.memory[kResult];
    check(std::equal(result.begin(), result.begin() + kBytes, f.memory[kSource].begin()) &&
          std::equal(result.begin() + kBytes, result.end(), f.memory[0x200000].begin()), "T5 clean retry");
}

void pages() {
    PageSet set;
    // All three keys start in slot 15, forcing the chain to wrap around.
    constexpr uint64_t a = 2584 * kPage, b = 6765 * kPage, c = 9349 * kPage;
    for (auto page : {a, b, c}) { set.insert(page); }
    set.erase(a);
    check(!set.contains(a) && set.contains(b) && set.contains(c), "T6 backward shift");
    set.erase(c);
    check(!set.contains(c) && set.contains(b), "T6 vacated slot");
    set.clear();
    check(!set.contains(b), "T6 clear");
    BufferCacheTest::force_wrap(set);
    set.insert(0);
    set.clear();
    check(!set.contains(0) && !set.contains(b), "T6 wrap removes old and current epochs");
    for (uint32_t i = 0; i < 8192; ++i) { set.insert(i * kPage); }
    set.erase_range(100 * kPage + 1, 7000 * kPage);
    set.erase_range(kPage - 1, kPage + 1);
    for (uint32_t i = 0; i < 8192; ++i) {
        check(set.contains(i * kPage) == ((i >= 2 && i < 100) || i >= 7000), "T6 range deletion");
    }
}

void collisions() {
    BufferCache cache;
    BufferPlan plan;
    Profile profile;
    plan.profile = &profile;
    plan.owned.mark_gpu_written(0x100000, 0x100000);
    // Three equal-sized spans in set 385. Fully owned spans need no Vulkan resources.
    std::string error;
    auto stage = [&](uint64_t addr) { check(cache.stage(plan, {addr, 8192}, "test", {}, nullptr, error), "span"); };
    for (auto addr : {0x106000, 0x180000, 0x106000, 0x180000}) { stage(addr); }
    check(plan.span_hits == 2, "two ways retain both colliding spans");
    for (auto addr : {0x1fa000, 0x180000, 0x106000, 0x180000}) { stage(addr); }
    check(plan.span_hits == 3, "round-robin eviction");
}
} // namespace

int main() {
    env("SNX_ARCEUS_ASAGIRI_WW_BUFFERS", "0");
    thread_config();
    pages();
    const auto parallel = frames(4);
    check(parallel == frames(1), "T3 identical serial and parallel digests and GPU bytes");
    env("ASAGIRI_HASH_THREADS", "4");
    overlap();
    rollback();
    collisions();
}
