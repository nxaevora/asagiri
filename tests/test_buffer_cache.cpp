// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "render_fixture.h"
#include "buffer_cache.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <thread>

asagiri_res::BufferCache& asagiri_test_buffers(asagiri*);
extern "C" asagiri_result asagiri_test_range_mark_gpu_written(asagiri*, uint64_t, uint64_t, uint64_t,
                                                             asagiri_vulkan_handle, asagiri_vulkan_handle, uint64_t);

namespace {

using render_test::Fixture;
using namespace asagiri_op;
using List = std::vector<uint32_t>;

void check(bool ok, const char* reason) {
    if (!ok) {
        std::fprintf(stderr, "test_buffer_cache: %s\n", reason);
        std::exit(1);
    }
}

void append(List& list, uint32_t code, std::initializer_list<uint32_t> raw,
            std::initializer_list<uint32_t> native = {}) {
    const auto bytes = uint32_t(raw.size() * 4);
    const auto extra = uint32_t(native.size() * 4);
    list.insert(list.end(), {code, bytes + extra, bytes, extra});
    list.insert(list.end(), raw);
    list.insert(list.end(), native);
}

void copy(List& list, uint64_t src, uint64_t dst, uint32_t size) {
    append(list, kNvnOpCopyBuffer, {uint32_t(src), uint32_t(src >> 32), uint32_t(dst), uint32_t(dst >> 32), size, 0});
}

void read(Fixture& f, uint64_t address, uint64_t bytes) {
    const asagiri_range range{sizeof(range), ASAGIRI_INTERFACE_VERSION, address, bytes};
    check(asagiri_range_need_read(f.instance, &range) == ASAGIRI_RESULT_OK, "device range readback");
}

template <typename T>
T get(Fixture& f, uint64_t address) {
    const void* ptr = Fixture::find(&f, address, sizeof(T));
    check(ptr != nullptr, "mapped read");
    T result;
    std::memcpy(&result, ptr, sizeof(T));
    return result;
}

void page_digests() {
    using namespace asagiri_mem;
    // These pages all start in slot 4095. Deletion must shift through the wrap to slot zero.
    asagiri_res::PageDigestTable chain;
    for (uint64_t i : {2584, 6765, 9349}) { chain.insert_or_assign(i * 4096, {i, i}); }
    chain.mark_clean(9349 * 4096);
    chain.erase_range(2584 * 4096, 2584 * 4096 + 1);
    check(chain.find(6765 * 4096) && chain.find(9349 * 4096), "wrapped backward shift");
    bool clean;
    check(chain.find(9349 * 4096, &clean) && clean, "shift preserves clean bit");
    chain.mark_dirty_range(0, UINT64_MAX);
    check(chain.find(9349 * 4096, &clean) && !clean, "full invalidation preserves digest");
    asagiri_res::PageDigestTable table;
    for (uint64_t i = 0; i < 8192; ++i) { table.insert_or_assign(i * 4096, {i, ~i}, i % 2); }
    for (uint64_t i = 0; i < 8192; ++i) {
        const auto* d = table.find(i * 4096, &clean);
        check(clean == bool(i % 2), "rehash retained clean bit");
        check(d && *d == Digest128{i, ~i}, "rehash retained every page");
    }
    table.erase_range(4095, 4097);
    table.erase_range(2000 * 4096, 5000 * 4096);
    for (uint64_t i = 0; i < 8192; ++i) {
        check(bool(table.find(i * 4096)) == (i >= 2 && (i < 2000 || i >= 5000)), "erase keeps probe chains");
    }
    table.insert_or_assign(8191 * 4096, {5, 6});
    check(table.find(8191 * 4096)->hi == 6, "replace existing digest");
    table.erase_range(0, UINT64_MAX);
    for (uint64_t i = 0; i < 8192; ++i) { check(!table.find(i * 4096), "full invalidation"); }

    std::vector<uint8_t> data(4097, 0x3c);
    auto* bytes = data.data() + 1;
    bytes[0] = 0x9e;
    const auto original = hash_bytes_128(bytes, 4096);
    std::swap(bytes[0], bytes[128]);
    check(hash_bytes_128(bytes, 4096) != original, "stripe order");
    std::swap(bytes[0], bytes[128]);
    for (unsigned bit = 0; bit < 4096 * 8; ++bit) {
        bytes[bit / 8] ^= 1u << (bit % 8);
        check(hash_bytes_128(bytes, 4096) != original, "every page bit matters");
        bytes[bit / 8] ^= 1u << (bit % 8);
    }
    check(hash_bytes_128(bytes, 4096) == original, "stable page digest");
    for (unsigned n : {0, 1, 7, 15, 16, 63, 64, 65, 255, 256, 383, 4096}) {
        const auto digest = hash_bytes_128(bytes, n);
        check(digest != hash_bytes_128(bytes, n ? n - 1 : 1), "length changes hash");
        for (unsigned i = 0; i < n; ++i) {
            bytes[i] ^= 1;
            check(digest != hash_bytes_128(bytes, n), "single bit changes hash");
            bytes[i] ^= 1;
        }
    }
}

void readback_pages(Fixture& f) {
    constexpr uint32_t page = 0x900000;
    RangeTable live;
    const RangeWrite split[] = {{page, 2048, 11, 0, 1, 0, {}, 1}, {page + 2048, 2048, 11, 0, 2, 0, {}, 1}};
    live.mark_gpu_written_batch(split);
    check(live.matches_gpu_written(page, 4096, 11, 1) && !live.matches_gpu_written(page, 4096, 11, 2) &&
          !live.matches_gpu_written(page, 4096, 12, 1), "continuous writer identity");
    auto& bytes = f.memory[page];
    bytes.assign(4096, 0x55);
    auto fill = [&] {
        List list;
        append(list, kNvnOpClearBuffer, {page, 0, 4096, 0, 0x55555555, 0});
        check(f.submit(list), "write GPU page");
    };
    auto uploads = [&](uint64_t offset = 0) {
        asagiri_res::BufferPlan plan;
        plan.serial = UINT64_MAX;
        asagiri_callbacks cb{};
        cb.memory_find = Fixture::find;
        std::string error;
        auto& cache = asagiri_test_buffers(f.instance);
        cache.begin_prepare();
        check(cache.stage(plan, {page + offset, 4096}, "test", cb, &f, error) &&
              cache.finalize_stage(plan, error), "restage page");
        cache.end_prepare();
        return plan.uploads.size() + plan.deferred_uploads.size();
    };
    fill();
    read(f, page, 4096);
    check(uploads() == 0, "full readback reused");
    bytes[33] ^= 1;
    check(uploads() == 1, "CPU edit uploaded");
    bytes[33] ^= 1;
    fill();
    read(f, page, 4095);
    check(uploads() == 1, "partial readback cannot seed page");

    // One mapped page followed by two separate runs. Only the first run
    // covers a complete page, so only that page can seed the digest table.
    bytes.resize(8192);
    List pages;
    append(pages, kNvnOpClearBuffer, {page, 0, 8192, 0, 0x55555555, 0});
    check(f.submit(pages), "write split pages");
    f.find_run = [](void* data, uint64_t addr, uint64_t len, uint64_t* run) {
        *run = std::min<uint64_t>(len, addr == page ? 4096 : 2048);
        return Fixture::find(data, addr, *run);
    };
    read(f, page, 8192);
    f.find_run = nullptr;
    check(uploads() == 0, "first mapped run seeded");
    check(uploads(4096) == 1, "partial runs cannot seed page");

    // Interpose after the writer snapshot, before readback can publish the digest.
    static auto submit = f.ctx.vk.queueSubmit;
    static asagiri* instance = f.instance;
    static bool replace;
    for (bool gpu : {false, true}) {
        fill();
        replace = gpu;
        f.ctx.vk.queueSubmit = [](VkQueue queue, uint32_t count, const VkSubmitInfo* info, VkFence fence) {
            std::thread writer([] {
                const asagiri_range word{sizeof(word), ASAGIRI_INTERFACE_VERSION, page + 128, 4};
                auto result = replace ? asagiri_test_range_mark_gpu_written(instance, word.address, word.length,
                                                                            9999, 0, 0, 0)
                                      : asagiri_range_need_write(instance, &word);
                check(result == ASAGIRI_RESULT_OK, "replace part of live writer");
            });
            writer.join();
            return submit(queue, count, info, fence);
        };
        read(f, page, 4096);
        f.ctx.vk.queueSubmit = submit;
        check(uploads() == 1, gpu ? "newer writer blocks seed" : "CPU invalidation blocks seed");
    }
}

void transfers(Fixture& f) {
    constexpr uint64_t src = 0x100000ffcu;
    constexpr uint32_t dst = 0x20000, clear = 0x30000, saved = 0x40000;
    f.split = true;
    std::vector<uint8_t> expected(64);
    for (uint32_t i = 0; i < expected.size(); ++i) { expected[i] = uint8_t(i * 3); }
    // Two different allocations meet 4 bytes into the transfer. A single memory_find cannot span the source.
    f.memory[src].assign(expected.begin(), expected.begin() + 4);
    f.memory[src + 4].assign(expected.begin() + 4, expected.end());
    f.memory[dst].assign(64, 0xcd);
    f.memory[clear].assign(64, 0xab);
    f.memory[saved].assign(64, 0);
    constexpr uint32_t words[] = {0xdeadbeef, 0x12345678, 0x11223344};
    List list;
    copy(list, src, dst, 64);
    append(list, kNvnOpClearBuffer, {clear, 0, 64, 0, 0x11223344, 0});
    append(list, kNvnOpUpdateUniform, {dst, 0, 256, 16, 3, 0, words[0], words[1], words[2], 0});
    std::memcpy(expected.data() + 16, words, sizeof(words));
    check(f.submit(list), "submit copy, fill and update");
    check(get<uint32_t>(f, dst) == 0xcdcdcdcd, "guest remains stale before readback");
    // Copy through the previous GPU result before reading it back. Re-uploading stale host bytes will fail this check.
    list.clear();
    copy(list, dst, saved, 64);
    copy(list, dst, dst + 8, 48);
    append(list, kNvnOpClearBuffer, {clear + 3, 0, 14, 0, 0x01020304, 0});
    append(list, kNvnOpUpdateUniform, {clear, 0, 256, 31, 1, 0, 0x12345678, 0});
    check(f.submit(list), "submit overlapping copy and unaligned updates");
    read(f, saved, 64);
    check(f.memory.at(saved) == expected, "preserve GPU writes across submissions");
    std::memmove(expected.data() + 8, expected.data(), 48);
    read(f, dst, 64);
    check(f.memory.at(dst) == expected, "overlapping copy has memmove semantics");
    std::vector<uint8_t> pattern(64);
    constexpr uint8_t full[] = {0x44, 0x33, 0x22, 0x11};
    constexpr uint8_t partial[] = {4, 3, 2, 1};
    for (uint32_t i = 0; i < 64; ++i) {
        pattern[i] = i >= 3 && i < 17 ? partial[(i - 3) % 4] : full[i % 4];
    }
    std::memcpy(pattern.data() + 31, words + 1, 4);
    read(f, clear, 64);
    check(f.memory.at(clear) == pattern, "unaligned fill and update preserve adjacent bytes");
    // A CPU write supersedes only this slice of the device copy.
    const asagiri_range edited{sizeof(edited), ASAGIRI_INTERFACE_VERSION, dst + 4, 4};
    check(asagiri_range_need_write(f.instance, &edited) == ASAGIRI_RESULT_OK, "invalidate CPU write");
    f.memory.at(dst)[5] ^= 0xff;
    list.clear();
    copy(list, dst, saved, 64);
    check(f.submit(list), "copy edited buffer");
    read(f, saved, 64);
    check(f.memory.at(saved) == f.memory.at(dst), "CPU writes replace cached source");
    f.split = false;
}

void sparse_copy() {
    static unsigned warnings = 0;
    const unsigned before = warnings;
    Fixture f;
    check(f.init([](void*, asagiri_log_level level, const char* msg) {
        if (level != ASAGIRI_LOG_WARNING) { return; }
        ++warnings;
        check(std::strstr(msg, "address=0xabcffd") && std::strstr(msg, "size=8200") &&
                  std::strstr(msg, "role=copy source"), "sparse source warning identifies the requested span");
    }), "sparse copy fixture");
    // The first upload chunk is entirely absent. The last word still maps, and the second copy
    // must retain a GPU-written word even after all the host mappings disappear.
    constexpr uint32_t chunk = 1u << 20, large = 0x200000, saved = 0x400000;
    f.memory[large + chunk].assign(4, 0x61);
    f.memory[saved].assign(chunk + 4, 0xcd);
    List list;
    copy(list, large, saved, chunk + 4);
    check(f.submit(list), "submit missing first upload chunk");
    read(f, saved, chunk + 4);
    check(get<uint32_t>(f, saved) == 0 && get<uint32_t>(f, saved + chunk) == 0x61616161 &&
              warnings == before, "check mappings over the full span before warning");
    f.memory.erase(large + chunk);
    list.clear();
    append(list, kNvnOpClearBuffer, {large + 4, 0, 4, 0, 0xaabbccdd, 0});
    copy(list, large, saved, 12);
    check(f.submit(list), "submit sparse buffer with resident GPU data");
    read(f, saved, 12);
    check(get<uint32_t>(f, saved) == 0 && get<uint32_t>(f, saved + 4) == 0xaabbccdd &&
              get<uint32_t>(f, saved + 8) == 0 && warnings == before, "zero-fill around GPU writes");

    constexpr uint32_t src = 0xabcffd, page = src + 3 + 4096, dst = 0xd00000, size = 8200;
    f.memory[src] = {1, 2, 3};
    f.memory[page].assign(4096, 0x57);
    std::vector<uint8_t> expected(size);
    std::copy_n(f.memory[src].begin(), 3, expected.begin());
    std::fill_n(expected.begin() + (page - src), 4096, 0x57);
    list.clear();
    copy(list, src, dst, size);
    for (unsigned pass = 0; pass < 3; ++pass) {
        f.memory[dst].assign(size, 0xcd);
        check(f.submit(list), "submit sparse buffer copy");
        read(f, dst, size);
        check(f.memory.at(dst) == expected, "holes and unmapped cached pages read as zero");
        check(warnings == before + (pass != 0), "warn once per instance only for a fully unmapped source");
        f.memory.erase(src);
        f.memory.erase(page);
        std::fill(expected.begin(), expected.end(), 0);
    }
}

void subpages(Fixture& f) {
    constexpr uint32_t page = 0x100000, dst = 0x110000;
    auto& src = f.memory[page];
    src.assign(4096, 0x29);
    f.memory[dst].resize(4096);
    auto run = [&](unsigned offset) {
        List list;
        copy(list, page + offset, dst, 256);
        check(f.submit(list), "subpage copy");
        read(f, dst, 256);
        check(std::equal(src.begin() + offset, src.begin() + offset + 256, f.memory[dst].begin()), "page contents");
    };
    run(0);
    run(256);
    src[300] ^= 0xff;
    run(256);

    List list;
    append(list, kNvnOpClearBuffer, {page, 0, 64, 0, 0x76543210, 0});
    check(f.submit(list), "publish neighboring GPU write");
    run(256);
    read(f, page, 64);
    check(get<uint32_t>(f, page) == 0x76543210, "subpage staging preserved GPU neighbor");

    f.split = true;
    src.resize(2048);
    list.clear();
    copy(list, page + 2048, dst, 256);
    check(f.submit(list), "sparse upper half");
    read(f, dst, 256);
    check(std::all_of(f.memory[dst].begin(), f.memory[dst].begin() + 256, [](auto v) { return !v; }), "hole");
    f.split = false;
}

// Count recorded copy regions and transfer dependencies independently of the driver.
void staging(Fixture& f) {
    using namespace asagiri_res;
    auto& vk = f.ctx.vk.loader;
    DeviceMemoryAllocator mem;
    mem.init(f.ctx.device, &vk, f.host_type, false);
    StagingRing ring;
    ring.init(f.ctx.device, &vk, &mem);
    BufferCache cache;
    cache.init(f.ctx.device, &vk, &mem, &ring);
    asagiri_callbacks callbacks{};
    callbacks.memory_find = Fixture::find;
    constexpr uint32_t base = 0x200000;
    auto& src = f.memory[base];
    src.assign(4096 * 64, 7);
    std::string error;
    auto stage = [&](BufferPlan& plan, unsigned offset) {
        check(cache.stage(plan, {base + offset, 256}, "UBO", callbacks, &f, error), "stage UBO");
    };
    static unsigned transfers = 0, barriers = 0, regions = 0;
    static const auto copy = vk.cmdCopyBuffer;
    static const auto barrier = vk.cmdPipelineBarrier;
    vk.cmdCopyBuffer = [](VkCommandBuffer cb, VkBuffer src, VkBuffer dst, uint32_t count, const VkBufferCopy* list) {
        ++transfers;
        regions += count;
        copy(cb, src, dst, count, list);
    };
    vk.cmdPipelineBarrier = [](VkCommandBuffer cb, VkPipelineStageFlags from, VkPipelineStageFlags to,
                               VkDependencyFlags flags, uint32_t count, const VkMemoryBarrier* b, uint32_t nb,
                               const VkBufferMemoryBarrier* buffers, uint32_t ni, const VkImageMemoryBarrier* images) {
        if (from == VK_PIPELINE_STAGE_TRANSFER_BIT && (to & VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT) && count == 1 &&
            b->srcAccessMask == VK_ACCESS_TRANSFER_WRITE_BIT && (b->dstAccessMask & VK_ACCESS_SHADER_READ_BIT)) {
            ++barriers;
        }
        barrier(cb, from, to, flags, count, b, nb, buffers, ni, images);
    };
    VkCommandPoolCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    info.queueFamilyIndex = f.ctx.queueFamily;
    VkCommandPool pool{};
    check(vk.createCommandPool(f.ctx.device, &info, nullptr, &pool) == VK_SUCCESS, "upload pool");
    VkCommandBufferAllocateInfo alloc{};
    alloc.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    alloc.commandPool = pool;
    alloc.commandBufferCount = 1;
    VkCommandBuffer cb{};
    check(vk.allocateCommandBuffers(f.ctx.device, &alloc, &cb) == VK_SUCCESS, "upload command buffer");
    VkCommandBufferBeginInfo begin{};
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    check(vk.beginCommandBuffer(cb, &begin) == VK_SUCCESS, "begin uploads");
    BufferPlan first;
    first.serial = 1;
    for (unsigned i = 0; i < 64; ++i) { stage(first, i * 4096); }
    check(cache.finalize_stage(first, error) && first.deferred_uploads.size() == 64 &&
          ring.flush_submission(first.serial, error) &&
          cache.upload(first, cb, error), "64 dirty pages");
    check(transfers == 1 && regions == 64 && barriers == 1, "one copy per buffer pair and one upload barrier");
    BufferPlan ordered;
    ordered.serial = first.serial;
    check(ordered.request({base, 8192}, error), "request fallback destinations");
    ordered.has_fallback = true;
    ordered.written_pages.insert(base);
    auto slice = first.deferred_uploads.front().source;
    slice.size = 64;
    ordered.uploads = {{base, slice}, {base + 128, slice}, {base + 4096, slice}, {base + 32, slice}};
    check(cache.upload(ordered, cb, error) && transfers == 3 && regions == 68 && barriers == 3,
          "flush only on overlapping subranges");
    cache.finish(ordered, true);
    vk.cmdCopyBuffer = copy;
    vk.cmdPipelineBarrier = barrier;
    // The immediate transfer read makes a missing upload dependency visible to sync validation.
    auto dst = cache.scratch(first, 4096, error);
    auto uploaded = cache.resolve({base, 4096});
    check(dst && uploaded, "upload buffers");
    const VkBufferCopy read{0, 0, 4096};
    copy(cb, uploaded->buffer, dst->buffer, 1, &read);
    check(vk.endCommandBuffer(cb) == VK_SUCCESS, "end uploads");
    VkSubmitInfo submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cb;
    check(f.ctx.vk.queueSubmit(f.ctx.queue, 1, &submit, VK_NULL_HANDLE) == VK_SUCCESS &&
          f.ctx.vk.deviceWaitIdle(f.ctx.device) == VK_SUCCESS, "submit uploads");
    vk.destroyCommandPool(f.ctx.device, pool, nullptr);
    cache.finish(first, true);
    cache.commit(first);
    BufferPlan second;
    second.serial = 2;
    stage(second, 256);
    stage(second, 4096);
    check(second.write({base + 4096, 65 * 4096}, error), "large overlapping write");
    check(second.staged_pages.contains(base) && !second.staged_pages.contains(base + 4096),
          "large write preserves unrelated pages");
    check(cache.finalize_stage(second, error) && second.uploads.empty() && second.deferred_uploads.empty() &&
          second.digests.empty(), "unchanged pages need no upload or commit");
    src[300]++;
    BufferPlan third;
    third.serial = 3;
    stage(third, 256);
    stage(third, 512);
    check(third.write({base, 64}, error), "mark partial GPU write");
    check(cache.finalize_stage(third, error) && third.deferred_uploads.size() == 1 &&
          third.deferred_uploads[0].source.size == 4096, "changed page staged once");
    cache.commit(third);
    check(third.owned.overlaps_gpu_written(base, 64) && !third.owned.overlaps_gpu_written(base + 64, 1),
          "exact write visible immediately");
    BufferPlan fourth;
    fourth.serial = 4;
    stage(fourth, 256);
    check(fourth.write({base, 64}, error), "overwrite staged page");
    check(!fourth.staged_pages.contains(base) && fourth.owned.contains_entire(base, 64) &&
          !fourth.owned.contains_entire(base, 65), "write removes staged page");
    stage(fourth, 768);
    check(cache.finalize_stage(fourth, error) && fourth.deferred_uploads.size() == 1,
          "written page excluded from commit");
    check(fourth.uploads.size() == 1 && fourth.uploads.back().source.size == 256, "write invalidates staged page");
    check(fourth.has_fallback, "overwritten full upload must preserve order");
    BufferPlan partial;
    partial.serial = 5;
    check(partial.write({base, 16}, error), "partial GPU ownership");
    stage(partial, 256);
    stage(partial, 256);
    check(partial.uploads.size() == 1 && !partial.has_fallback, "reuse sub-page");
    check(cache.stage(partial, {base + 384, 384}, "UBO", callbacks, &f, error), "overlap sub-page");
    check(partial.uploads.size() == 2 && partial.uploads.back().address == base + 512 &&
          partial.uploads.back().source.size == 256 && !partial.has_fallback, "upload only missing tail");
    check(partial.write({base + 400, 16}, error) && partial.has_fallback &&
          partial.staged_subpages.entries().size() == 2, "split overwritten sub-page");

    BufferPlan flat;
    for (unsigned i : {5, 3, 1, 4, 4, 3}) {
        check(flat.request({i * 65536u, 12}, error), "flat request");
    }
    check(flat.requests.size() == 2 && flat.requests[0].start == 65536 && flat.requests[0].end == 131072 &&
          flat.requests[1].start == 3 * 65536 && flat.requests[1].end == 6 * 65536, "sorted union");
    BufferPlan mixed;
    mixed.serial = 6;
    check(mixed.write({base + 32, 64}, error) && mixed.write({base + 128, 16}, error), "track two writes");
    stage(mixed, 0);
    check(mixed.uploads.size() == 3 &&
          mixed.uploads[0].address == base && mixed.uploads[0].source.size == 32 &&
          mixed.uploads[1].address == base + 96 && mixed.uploads[1].source.size == 32 &&
          mixed.uploads[2].address == base + 144 && mixed.uploads[2].source.size == 112, "exact CPU neighbors");
    check(mixed.write({base, 65 * 4096}, error), "track large write");
    stage(mixed, 4096);
    check(mixed.uploads.size() == 3, "large GPU write covers page");

    Profile profile;
    BufferPlan watched;
    cache.set_trust_write_notify(true);
    uint64_t serial = 20;
    auto start = [&] {
        watched.reset();
        watched.serial = ++serial;
        watched.profile = &profile;
        cache.begin_prepare();
    };
    auto probe = [&](uint64_t bytes, size_t uploads, const char* why) {
        start();
        stage(watched, 0);
        check(cache.finalize_stage(watched, error) && watched.hash_bytes == bytes &&
              watched.uploads.size() + watched.deferred_uploads.size() == uploads, why);
    };
    static unsigned calls;
    static uint64_t mapped_address, mapped_size;
    callbacks.memory_find = [](void* user, uint64_t address, uint64_t size) {
        ++calls;
        mapped_address = address;
        mapped_size = size;
        return Fixture::find(user, address, size);
    };
    auto request = [&](uint64_t offset, uint64_t length) {
        calls = 0;
        check(cache.stage(watched, {base + offset, length}, "clean run", callbacks, &f, error), "stage run");
    };
    cache.erase_digests(base, 16384);
    start();
    request(0, 16384);
    check(calls && watched.hash_bytes == 16384, "cold pages are mapped");
    cache.commit(watched);
    start();
    request(0, 16384);
    check(!calls && watched.clean_fast_bytes == 16384 && !watched.hash_bytes, "skip clean run without mapping");
    cache.commit(watched);
    cache.invalidate(base + 4096, 4096);
    start();
    request(0, 16384);
    check(calls == 1 && mapped_address == base + 4096 && mapped_size == 4096 &&
          watched.clean_fast_bytes == 12288 && watched.hash_bytes == 4096, "map only the dirty page");
    cache.commit(watched);
    start();
    request(64, 32);
    check(!calls && watched.clean_fast_bytes == 4096, "clean partial skips mapping");
    cache.commit(watched);
    start();
    check(watched.write({base + 128, 65 * 4096}, error), "large write shares first page");
    request(64, 32);
    check(calls == 1 && mapped_address == base + 64 && mapped_size == 32 && !watched.clean_fast_bytes,
          "never widen across GPU-owned neighbor");
    cache.end_prepare();
    callbacks.memory_find = Fixture::find;
    cache.erase_digests(base, 4096);
    probe(4096, 1, "initial watched page");
    cache.commit(watched);
    ++src[0];
    probe(0, 0, "clean page skips hash");
    cache.invalidate(base, 1);
    probe(4096, 1, "changed page uploads");
    cache.commit(watched);
    cache.invalidate(base + 1, 1);
    probe(4096, 0, "false dirty keeps digest");
    check(watched.reverified_pages.size() == 1, "reverified page queued");
    cache.commit(watched);
    probe(0, 0, "reverified page clean");
    cache.invalidate(base, 4096);
    ++src[1];
    probe(4096, 1, "changed before race");
    std::thread writer([&] { cache.invalidate(base, 1); });
    writer.join();
    cache.commit(watched);
    probe(4096, 0, "invalidation survives commit");
    cache.commit(watched);
    start();
    watched.owned.mark_gpu_written(base + 256, 16);
    check(cache.stage(watched, {base, 64}, "partial", callbacks, &f, error), "partial upload");
    cache.end_prepare();
    probe(0, 0, "rejected partial upload preserves digest");
    cache.commit(watched);
    cache.erase_digests(base + 4096, 4096);
    start();
    stage(watched, 4096);
    watched.owned.mark_gpu_written(base + 256, 16);
    stage(watched, 0);
    check(watched.erased_pages.size() == 1 && watched.erased_pages.front() == base, "local erasure queued");
    cache.commit(watched);
    start();
    stage(watched, 4096);
    check(watched.clean_skip_bytes == 4096 && !watched.hash_bytes, "partial upload leaves static page clean");
    stage(watched, 0);
    check(watched.hash_bytes == 4096 && watched.uploads.size() == 1, "partial upload erases digest");
    cache.commit(watched);
    for (bool all : {false, true}) {
        cache.erase_digests(base, 8192);
        start();
        stage(watched, 0);
        stage(watched, 4096);
        std::thread dirty([&] {
            if (all) { cache.invalidate(0, UINT64_MAX); }
            else {
                cache.invalidate(base + 4096, 4096);
                cache.invalidate(base + 4097, 1);
            }
        });
        dirty.join();
        cache.commit(watched);
        start();
        stage(watched, 0);
        check(watched.clean_skip_bytes == (all ? 0 : 4096), "static page survives only local invalidation");
        stage(watched, 4096);
        check(watched.hash_bytes == (all ? 8192 : 4096), "invalidated pages rechecked");
        cache.commit(watched);
    }
    probe(0, 0, "clean after recheck");
    cache.commit(watched);
    cache.invalidate(base, 1);
    probe(4096, 0, "reverify before large write");
    check(watched.write({base, 65 * 4096}, error), "large write after recheck");
    cache.commit(watched);
    probe(4096, 1, "large write erases reverified page");
    cache.commit(watched);
    cache.set_trust_write_notify(false);
    probe(4096, 0, "default hashes every page");
    cache.end_prepare();

    // Changing modes during prepare must leave newly committed digests dirty.
    start();
    ++src[2];
    std::thread enable([&] { cache.set_trust_write_notify(true); });
    enable.join();
    stage(watched, 256);
    check(watched.deferred_runs.size() == 1 && !watched.hash_bytes && watched.uploads.empty(),
          "prepare keeps its hash mode for widened pages");
    check(cache.finalize_stage(watched, error) && watched.deferred_uploads.size() == 1 &&
          watched.hash_bytes == 4096 && watched.upload_bytes == 4096 && watched.prof_hash_wait_ticks &&
          watched.prof_buffer_stage_ticks >= watched.prof_hash_wait_ticks, "deferred hash counters");
    cache.commit(watched);
    probe(4096, 0, "mode change forces recheck");
    cache.commit(watched);
    probe(0, 0, "reverified digest clean");
    cache.commit(watched);
    cache.set_trust_write_notify(false);

    start();
    auto vertex = [&] {
        check(cache.stage(watched, {base, 32768}, "vertex", callbacks, &f, error), "stage vertex span");
    };
    vertex();
    vertex();
    check(watched.span_hits == 1, "reuse entire vertex span");
    check(watched.write({base + 32768, 16}, error), "adjacent GPU write");
    vertex();
    check(watched.span_hits == 2, "disjoint write preserves vertex span");
    const auto before = watched.uploads.size();
    check(watched.write({base + 16, 16}, error), "overlapping GPU write");
    vertex();
    check(watched.span_hits == 2, "overlapping write forces full span check");
    for (size_t i = before; i < watched.uploads.size(); ++i) {
        const auto& u = watched.uploads[i];
        check(u.address + u.source.size <= base + 16 || u.address >= base + 32, "preserve GPU bytes");
    }
    vertex();
    check(watched.span_hits == 3, "reuse refreshed span");
    cache.end_prepare();
    watched.staged_spans_epoch = UINT32_MAX;
    start();
    vertex();
    check(watched.staged_spans_epoch == 1 && !watched.span_hits && !watched.requests.empty(), "span epoch wrap");
    cache.end_prepare();
}

void counters(Fixture& f) {
    constexpr uint32_t base = 0x50000;
    constexpr uint32_t value = 0x60004;
    f.memory[base].assign(17 * 16 + 32, 0xcd);
    f.memory[value - 4].assign(16, 0xcd);
    List list;
    for (uint32_t type = 0; type <= 16; ++type) {
        const uint32_t count = type == 15 ? 4 : 1;
        const uint32_t kind = type == 15 ? 1 : type == 16 ? 2 : 0;
        const uint32_t address = base + type * 16;
        append(list, kNvnOpReportCounter, {type, 0, address, 0},
               {1, 40, type, 0, address, 0, kind, count, 4, 0});
    }
    append(list, kNvnOpResetCounter, {3, 0}, {1, 16, 3, 3});
    append(list, kNvnOpReportCounter, {3, 0, base + 17 * 16, 0});
    append(list, kNvnOpReportValue, {0xaabbccdd, 0, value, 0});
    f.written.clear();
    check(f.submit(list), "submit all counter types");
    check(std::find(f.written.begin(), f.written.end(), std::pair<uint64_t, uint64_t>{value, 4}) != f.written.end(),
          "REPORT_VALUE publishes exactly four bytes");
    read(f, base, 18 * 16);
    uint64_t last = 0;
    for (uint32_t type = 0; type < 18; ++type) {
        const uint32_t address = base + type * 16;
        if (type == 15) {
            for (uint32_t i = 0; i < 4; ++i) {
                check(get<uint32_t>(f, address + 4 * i) == 1000, "four consecutive multi-counter words");
            }
            continue;
        }
        const auto stamp = get<uint64_t>(f, address + 8);
        check(stamp > last && stamp != 0xcdcdcdcdcdcdcdcdull, "nonzero increasing counter timestamp");
        last = stamp;
        const auto expected = type == 0 || type == 2 || type == 16 || type == 17 ? 0u : 1000u;
        check(get<uint64_t>(f, address) == expected, "counter value or reset result");
    }
    read(f, value - 4, 16);
    check(get<uint32_t>(f, value) == 0xaabbccdd && get<uint32_t>(f, value - 4) == 0xcdcdcdcd &&
              get<uint64_t>(f, value + 4) == 0xcdcdcdcdcdcdcdcdull, "report value leaves neighbors intact");
    list.clear();
    append(list, kNvnOpReportCounter, {16, 0, base + 18 * 16, 0});
    check(f.submit(list), "another timestamp");
    read(f, base + 18 * 16, 16);
    check(get<uint64_t>(f, base + 18 * 16 + 8) > last, "clock state persists across submissions");
}

void events(Fixture& f) {
    constexpr uint32_t event = 0x70000, sync = 0x71000, word = 0x80000;
    auto& e = f.events[event];
    e.size = sizeof(e);
    e.version = ASAGIRI_INTERFACE_VERSION;
    e.pool = 0x72000;
    e.gpu_address = word;
    auto& s = f.syncs[sync];
    s.size = sizeof(s);
    s.version = ASAGIRI_INTERFACE_VERSION;
    s.serial = 1;
    f.memory[word] = {2, 0, 0, 0};
    List list;
    append(list, kNvnOpSignalEvent, {event, 0, 1, 1, 3, 0});
    append(list, kNvnOpWaitEvent, {event, 0, 1, 0, 5, 0});
    append(list, kNvnOpFenceSync, {sync, 0, 1, 0, 1, 0});
    check(f.submit(list), "submit event ADD and fence");
    list.clear();
    append(list, kNvnOpWaitSync, {sync, 0, 1, 0});
    append(list, kNvnOpSignalEvent, {event, 0, 1, 1, 7, 0});
    append(list, kNvnOpWaitEvent, {event, 0, 1, 1, 11, 0});
    check(f.submit(list), "submit sync wait and event increment");
    read(f, word, 4);
    check(get<uint32_t>(f, word) == 12, "event ADD observes CPU and prior GPU values");
    list.clear();
    append(list, kNvnOpSignalEvent, {event, 0, 1, 0, 0xffffffff, 0});
    append(list, kNvnOpSignalEvent, {event, 0, 1, 1, 4, 0});
    append(list, kNvnOpWaitEvent, {event, 0, 1, 0, 3, 0});
    check(f.submit(list), "submit event SET and ADD");
    read(f, word, 4);
    check(get<uint32_t>(f, word) == 3, "same-submission event wrap");
}

} // namespace

int main() {
    page_digests();
    sparse_copy();
    sparse_copy(); // A second instance gets its own warning.
    Fixture f;
    if (!f.init()) { return 1; }
    f.serial = 1000; // Guest sync tokens need not match the internal staging serial.
    transfers(f);
    counters(f);
    events(f);
    subpages(f);
    staging(f);
    readback_pages(f);
}
