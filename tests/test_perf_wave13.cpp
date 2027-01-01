// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "backend.h"
#include "record_counts.h"
#include "textured_fixture.h"

#include <cstdlib>
#include <set>

const asagiri_res::SlotStageSetCache& asagiri_test_stage_sets(asagiri*, unsigned);
const asagiri_res::Profile* asagiri_test_profile(asagiri*);

namespace wave13_record {

static void check(bool ok, const char* why) {
    if (!ok) { std::fprintf(stderr, "T4: %s\n", why); std::abort(); }
}

constexpr unsigned kSlots = 24;

struct Burst : Fixture {
    std::array<VkFence, kSlots> fences{};
    std::atomic<unsigned> handed{0};

    static void submit_one(void* data, uint64_t token, const asagiri_vulkan_handle* buffers, uint32_t count) {
        auto& f = *static_cast<Burst*>(static_cast<Fixture*>(data));
        if (!f.fences[0]) { return Fixture::ready(data, token, buffers, count); }
        check(count == 1, "record slot");
        const auto cb = u64_to_handle<VkCommandBuffer>(*buffers);
        VkSubmitInfo submit{};
        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &cb;
        check(f.ctx.vk.queueSubmit(f.ctx.queue, 1, &submit, f.fences[token % kSlots]) == VK_SUCCESS, "submit slot");
        ++f.handed;
    }

    void all(const Words& list) {
        VkFenceCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        for (auto& next : fences) {
            check(ctx.vk.createFence(ctx.device, &info, nullptr, &next) == VK_SUCCESS, "slot fence");
        }
        // Delay submission_done until the recorder has consumed all 24 slots.
        std::unique_lock hold(mutex);
        handed = 0;
        const asagiri_command_list commands{sizeof(commands), kVersion, list.data(), list.size() * sizeof(uint32_t)};
        for (unsigned i = 0; i < kSlots; ++i) {
            asagiri_submission sub{};
            sub.size = sizeof(sub);
            sub.version = kVersion;
            sub.sync_token = ++serial;
            sub.completion_fence = handle_to_u64(fences[serial % kSlots]);
            sub.command_list_count = 1;
            sub.command_lists = &commands;
            check(asagiri_submission_submit(instance, &sub, nullptr) == ASAGIRI_RESULT_OK, "submit burst");
        }
        const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(15);
        while (handed != kSlots && std::chrono::steady_clock::now() < end) { std::this_thread::yield(); }
        check(handed == kSlots, "burst timeout");
        hold.unlock();
        asagiri_test_wait_retired(instance);
        for (auto& old : fences) {
            ctx.vk.destroyFence(ctx.device, old, nullptr);
            old = {};
        }
    }
};

static void all_slots() {
    Burst f;
    check(f.init(nullptr, Burst::submit_one), "slot fixture");
    setup(f);
    observe(f.instance);
    // Supply hashable whole pages so staging chunk destruction cannot invalidate the slots.
    for (auto address : {kVertices, kIndices, kUniform, kStorage}) { f.memory[address].resize(4096); }
    auto list = draw(0, kFloat);
    const Words issue(list.end() - 14, list.end());
    for (uint32_t address : {0x500000u, 0x700000u, 0x900000u}) {
        f.memory[address] = f.memory[kUniform];
        list.insert(list.end(), {kNvnOpBindBuffer, 32, 32, 0, 0, 0, 0, 0, address, 0, 16, 0});
        list.insert(list.end(), issue.begin(), issue.end());
    }
    check(f.submit(list), "initial upload");
    asagiri_test_wait_retired(f.instance);
    f.all(list);
    constexpr uint32_t all = (1u << kSlots) - 1;
    for (unsigned i = 0; i < kSlots; ++i) {
        const auto& slot = asagiri_test_stage_sets(f.instance, i);
        check(slot.slot_bit == (1u << i) && slot.pinned_images.size() == 1 && slot.pinned_samplers.size() == 1 &&
              slot.pinned_images.front()->pinned_slot_mask == all && slot.pinned_samplers.front()->pinned_slot_mask == all,
              "24 independent image and sampler leases");
        std::set<VkBuffer> buffers;
        for (const auto& bucket : slot.buckets) {
            for (const auto& way : bucket.ways) {
                if (way.set && way.dyn_count) { buffers.insert(way.dyn_info[0].buffer); }
            }
        }
        check(buffers.size() == 4, "four distinct UBO backing buffers");
    }
    const auto& p = *asagiri_test_profile(f.instance);
    const auto first = p.miss_first_use.load(), backing = p.miss_dyn_backing.load(), hits = p.rec_set_hit.load();
    counts = {};
    f.all(list);
    check(p.miss_first_use == first && p.miss_dyn_backing == backing && p.rec_set_hit == hits + 8 * kSlots &&
          !counts.update, "all four ways warm on every slot");
}

static void layouts_and_eviction() {
    Fixture f;
    check(f.init(), "layout fixture");
    setup(f);
    observe(f.instance);
    constexpr uint32_t source = kTarget + 1, replacement = kTarget + 2;
    auto& image = f.textures[source] = f.textures[kTarget];
    image.address = kTexture;
    f.memory[kTexture].resize(image.storage_size);
    const uint32_t dimensions[] = {kSide * 4 / 32, (1 << 23) | (kSide - 1), kSide - 1};
    std::memcpy(f.memory[kTexTable].data() + 32 + 12, dimensions, sizeof(dimensions));
    f.textures[replacement] = image;
    f.textures[replacement].pool_offset = 256; // Same GVA, different storage identity.
    const auto list = draw(0, kFloat);
    auto clear = [&](uint32_t id) {
        Words op(list.begin(), list.begin() + 132);
        op[6] = id;
        op.insert(op.end(), {kNvnOpClearColor, 24, 24, 0, 0, 15, bits(1), 0, 0, bits(1)});
        return op;
    };
    auto submit = [&](const Words& commands) {
        check(f.submit(commands), "record");
        asagiri_test_wait_retired(f.instance);
    };
    submit(clear(source));
    submit(list);
    submit(list);
    const auto& slot = asagiri_test_stage_sets(f.instance, 0);
    const auto& p = *asagiri_test_profile(f.instance);
    check(slot.pinned_images.size() == 1, "retain read-only sample");
    std::weak_ptr<asagiri_res::TextureImage> original = slot.pinned_images.front();
    size_t id = 0;
    for (size_t i = 1; i < slot.buckets.size(); ++i) {
        const auto& way = slot.buckets[i].ways[0];
        if (way.set && way.dyn_image_count && way.dyn_images[0] == original.lock().get()) { id = i; }
    }
    check(id != 0, "track the image even when first bound as static");
    submit(clear(source));
    const auto misses = p.miss_layout.load();
    counts = {};
    submit(list);
    const auto& second = slot.buckets.at(id).ways[1];
    check(p.miss_layout == misses + 1 && counts.from_color && second.set &&
          second.dyn_image_revs[0] == original.lock()->layout_rev &&
          original.lock()->layout.state(0, 0)->layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
          "attachment transition invalidates the read-only set");
    const auto old_set = second.set;
    auto change = list;
    const auto replace = clear(replacement);
    change.insert(change.end(), replace.begin(), replace.end());
    change.insert(change.end(), list.begin(), list.end());
    submit(change);
    check(slot.pending_reset && slot.pinned_images.size() == 2 && slot.pinned_images.front() == original.lock() &&
          slot.pinned_images.back()->gva == kTexture && slot.pinned_images.back() != original.lock(),
          "mid-command replacement keeps the original image leased");
    bool found = false;
    for (const auto& bucket : slot.buckets) {
        for (const auto& way : bucket.ways) {
            check(way.set != old_set, "discard stale lookup");
            if (way.set && way.dyn_image_count && way.dyn_images[0] == slot.pinned_images.back().get()) { found = true; }
        }
    }
    check(found, "bind replacement descriptor");
    std::weak_ptr<asagiri_res::TextureImage> next = slot.pinned_images.back();
    submit(clear(kTarget));
    check(original.expired() && slot.pinned_images.empty() && !next.expired(), "release on next idle reuse");
    submit(list);
    check(slot.pinned_images.size() == 1 && slot.pinned_images.front() == next.lock(), "renew slot lease");
    const asagiri_range range{sizeof(range), kVersion, kTexture, 64};
    check(asagiri_range_need_write(f.instance, &range) == ASAGIRI_RESULT_OK, "invalidate sampled image");
    submit(clear(kTarget));
    check(next.expired() && slot.pinned_images.empty() && slot.pinned_samplers.empty(), "release evicted texture");
}

void run() {
    all_slots();
    layouts_and_eviction();
}
} // namespace wave13_record

const asagiri_res::Backend& asagiri_test_backend(asagiri*);

namespace asagiri_res {
struct Wave13Test {
    static void check(bool ok, const char* why) {
        if (!ok) { std::fprintf(stderr, "wave13: %s\n", why); std::abort(); }
    }

    // Move the fixture's real vertex UBO from dynamic bank 3 to a static bank.
    struct Vertex {
        Bindings<1> layout = kVs;
        Words code{std::begin(kQuadVertex), std::end(kQuadVertex)};
        Vertex(Fixture& f, uint32_t bank) {
            setup(f);
            for (size_t i = 5; i < code.size(); i += code[i] >> 16) {
                if (code[i] == ((4u << 16) | 71) && code[i + 2] == 33 && code[i + 3] == 3) {
                    code[i + 3] = bank; // OpDecorate Binding
                }
            }
            layout.entries[0].source_bank = layout.entries[0].binding = bank;
            f.shaders[0] = {sizeof(asagiri_shader), kVersion, code.data(), code.size(), &layout, sizeof(layout)};
            for (auto address : {kVertices, kIndices, kUniform, kStorage}) { f.memory[address].resize(4096); }
        }
    };

    static void constants() {
        Fixture f;
        check(f.init(), "T1 fixture");
        Vertex vs(f, 0);
        observe(f.instance);
        auto list = draw(0, kFloat);
        list[list.size() - 3] = list[list.size() - 2] = 0; // zero base vertex and instance
        for (size_t i = 0; i < list.size(); i += 4 + list[i + 1] / 4) {
            if (list[i] == kNvnOpBindBuffer && list[i + 4] == 1) {
                list[i + 8] = list[i + 10] = 0; // unbound read-only FS storage
            }
        }
        check(f.submit(list), "T1 initial texture upload");
        const auto& backend = asagiri_test_backend(f.instance);
        VkBuffer zero{};
        for (unsigned i = 0; i < 2; ++i) {
            asagiri_test_wait_retired(f.instance);
            counts = {};
            check(f.submit(list), "T1 zero draw");
            asagiri_test_wait_retired(f.instance);
            if (!i) { zero = backend.constants_buffer(); }
            check(zero && backend.constants_buffer() == zero && (!i || !counts.update), "T1 warm zero descriptors");
            for (const auto& table : backend.persist_stage_memo_) {
                auto it = std::find_if(table.begin(), table.end(), [&](const StageMemo& m) {
                    return m.persist_ok && m.validated_serial == backend.serial;
                });
                check(it != table.end(), "T1 persistent stage");
                const auto info = backend.persist_memo_descs_[it->template_descriptors.begin].host;
                check(info.buffer == zero && info.offset == 0, "T1 same immutable backing");
            }
        }

        asagiri_objects::Cache objects;
        Backend local;
        asagiri_create_info info{};
        info.host_memory_type_index = f.host_type;
        local.init(f.ctx.device, f.ctx.vk.loader, info, objects);
        Batch b;
        b.plan.serial = 1;
        State state{};
        state.bindings.active_program[0] = {1, 0, 1, 1, 1};
        asagiri_program_desc program{};
        program.stage_mask = 1;
        b.objects.sparse[{ASAGIRI_OBJECT_PROGRAM, 1, 1}] = std::make_shared<asagiri_objects::Payload>(program);
        auto shader = std::make_shared<asagiri_vk::CachedShader>();
        b.shaders[{1, 1, 0, 0}] = shader;
        shader->bindings.entries = {{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, ASAGIRI_BINDING_CB, 0, 2048, 0, 0},
                                    {18, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, ASAGIRI_BINDING_SSBO, 0, 0x110, 0, 1}};
        std::string error;
        Draw d{};
        VkDescriptorBufferInfo prev{};
        for (unsigned i = 0; i < 2; ++i) {
            Work w;
            check(local.prepare_stage(b, w, state, 0, &d, error), "T1 writable fallback");
            auto desc = b.stages.back().descriptors.view(b.descriptors);
            const auto dst = desc[1].host;
            check(dst.buffer && dst.buffer != desc[0].host.buffer &&
                  (prev.buffer != dst.buffer || prev.offset != dst.offset), "T1 writable SSBO must be private");
            prev = dst;
        }
        local.staging.discard_submission(1);

        // V5 host overrides must bind copied host bytes directly. The guest
        // slot intentionally has no readable backing; descriptor preparation
        // must not fall through to a guest memory lookup or a guest VkBuffer.
        Batch host_batch;
        host_batch.plan.serial = 2;
        host_batch.objects.sparse = b.objects.sparse;
        State host_state{};
        host_state.bindings.active_program[0] = {1, 0, 1, 1, 1};
        host_state.bindings.set_descriptor_buffer(0, 0, 0, 0x12340000, 256);
        auto host_shader = std::make_shared<asagiri_vk::CachedShader>();
        host_batch.shaders[{1, 1, 0, 0}] = host_shader;
        host_shader->bindings.entries = {
            {3, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, ASAGIRI_BINDING_CB, 3, 32, 0, 0}};
        HostBufferOverride host_override;
        host_override.stage = 0;
        host_override.slot = 0;
        host_override.size = 16;
        host_override.bytes = {0x91, 0x82, 0x73, 0x64, 0x55, 0x46, 0x37, 0x28,
                               0x19, 0x0a, 0xfb, 0xec, 0xdd, 0xce, 0xbf, 0xa0};
        host_batch.host_overrides.push_back(host_override);
        Work host_work;
        check(local.prepare_stage(host_batch, host_work, host_state, 0, &d, error),
              "V5 host override descriptor preparation");
        auto host_stages = host_work.stages.view(host_batch.stages);
        check(!host_stages.empty(), "V5 host override stage was recorded");
        auto host_descriptors = host_stages.back().descriptors.view(host_batch.descriptors);
        check(host_descriptors.size() == 1 && host_descriptors[0].host.buffer != VK_NULL_HANDLE &&
                  host_descriptors[0].host.range == 32,
              "V5 host override uses a staged UBO descriptor");
        check(host_batch.plan.uploads.empty(), "V5 host override avoids guest buffer upload");
        local.staging.discard_submission(2);
    }

    static void samples() {
        Fixture f;
        check(f.init(), "T2 fixture");
        setup(f);
        const auto& b = asagiri_test_backend(f.instance);
        const auto list = draw(0, kFloat);
        auto frame = [&] {
            check(f.submit(list, kTarget), "T2 sample draw");
            asagiri_test_wait_retired(f.instance);
        };
        frame(); // The first use owns the transfer and cannot be promoted.
        frame();
        auto stamp = b.next_sample_stamp_;
        frame();
        check(stamp && stamp == b.next_sample_stamp_ && verify(f, 0), "T2 no re-decode on stable TIC/TSC");
        constexpr uint32_t other = kTexture + 4096;
        auto& bytes = f.memory[other] = f.memory[kTexture];
        constexpr Pixel gold{230, 191, 3, 255};
        std::memcpy(bytes.data(), gold.data(), 4);
        std::memcpy(f.memory[kTexTable].data() + 36, &other, 4);
        frame();
        check(stamp != b.next_sample_stamp_ && !std::memcmp(f.pixels.data(), gold.data(), 4),
              "T2 silent TIC edit must sample new pixels");
        frame();
        stamp = b.next_sample_stamp_;
        f.memory[kSamplerTable][63] ^= 1;
        frame();
        check(stamp != b.next_sample_stamp_, "T2 silent TSC edit");
        stamp = b.next_sample_stamp_;
        const asagiri_object_event event{sizeof(event), kVersion, ASAGIRI_OBJECT_POOL, kTexPool, 1};
        check(asagiri_object_changed(f.instance, &event) == ASAGIRI_RESULT_OK, "T2 pool notification");
        frame();
        check(stamp != b.next_sample_stamp_, "T2 revalidate after same-generation notification");
    }

    static void rollover() {
        Backend backend;
        Batch batch;
        auto& samples = backend.persist_samples_;
        const auto gen = samples.gen();
        PreparedSampleCache::Key key{};
        for (uint32_t i = 0; i < kMaxPersistSamples; ++i) {
            key.handle = i;
            check(samples.lookup(key).persist_slot_id == i, "T2 dense sample IDs");
        }
        check(samples.lookup(key).persist_slot_id == key.handle && samples.gen() == gen, "T2 hit at capacity");
        key.handle++;
        check(!samples.lookup(key).persist_slot_id && samples.gen() != gen, "T2 dense ID recycling");
        backend.begin_prepare(batch);
        const auto memo = batch.persist_memo_gen;
        backend.next_persist_memo_id_ = kMaxPersistMemoIds;
        backend.persist_stage_memo_[0].resize(2);
        backend.begin_prepare(batch);
        check(batch.persist_memo_gen != memo && !backend.next_persist_memo_id_ &&
              backend.persist_stage_memo_[0].empty(), "T3 memo rollover invalidates slot IDs");
    }

    static void stages() {
        Fixture f;
        check(f.init(), "T3 fixture");
        Vertex vs(f, 1);
        auto& program = f.programs[kProgram];
        program.shader_base = kUniform - 256;
        program.stage_cb_offset[0] = 256;
        const auto& b = asagiri_test_backend(f.instance);
        const auto& p = *asagiri_test_profile(f.instance);
        auto frame = [&](unsigned mode) {
            check(f.submit(draw(mode, kFloat), kTarget), "T3 static UBO submission");
            asagiri_test_wait_retired(f.instance);
            check(verify(f, mode), "T3 updated static UBO reaches GPU");
        };
        frame(0);
        frame(0); // promote upload-free sample
        const auto hits = p.memo_hit.load(), misses = p.memo_miss.load();
        std::memcpy(f.memory[kUniform].data(), f.memory[kUniform + 256].data(), 16);
        frame(1);
        check(p.memo_hit == hits + 2 && p.memo_miss == misses, "T3 both stages reused");
        const auto gen = b.persist_memo_gen_, samples = b.persist_samples_.gen();
        const uint32_t bad[] = {UINT32_MAX, 0, 0, 0};
        const asagiri_command_list invalid{sizeof(invalid), kVersion, bad, sizeof(bad)};
        check(!f.submit(draw(1, kFloat), 0, {invalid}), "T3 refusal");
        check(b.persist_memo_gen_ != gen && b.persist_samples_.gen() != samples && !b.persist_samples_.size() &&
              b.persist_memo_descs_.empty() && b.persist_stage_memo_[0].empty() && b.persist_stage_memo_[1].empty(),
              "T3 rollback clears all templates");
        frame(1);
    }
};
} // namespace asagiri_res

namespace asagiri_res {
struct BufferCacheTest {
    static bool cached(BufferCache& cache, uint64_t address, uint32_t length) {
        std::lock_guard lock(cache.digest_mutex_);
        return cache.subpage_digests_.find(address, length);
    }
};
} // namespace asagiri_res

namespace wave13_buf {
using namespace asagiri_res;
using render_test::Fixture;
constexpr uint32_t page = 4096, base = 0x800000, address = base + 256;

void check(bool ok, const char* why) {
    if (!ok) { std::fprintf(stderr, "wave13 T5: %s\n", why); std::abort(); }
}

void table() {
    SubpageDigestTable table;
    for (uint64_t i = 0; i < 16384; ++i) {
        table.insert({(i / 2) * page + i % 2 * 64, 32, {i, ~i}});
    }
    table.erase_range(33, 64);
    table.erase_range(page + 97, page * 2 + 31);
    table.erase_range(1000 * page + 64, 7000 * page + 63);
    for (uint64_t i = 0; i < 16384; ++i) {
        const auto* digest = table.find((i / 2) * page + i % 2 * 64, 32);
        const bool erased = i == 4 || (i >= 2001 && i <= 14000);
        check(erased ? !digest : digest && digest->lo == i, "point and wide erases preserve unrelated spans");
    }
    table.insert({page * 2, 32, {5, 7}});
    check(table.find(page * 2, 32) && !table.find(page * 2, 31), "exact key on recycled slot");
    table.erase_range(0, UINT64_MAX);
    for (uint64_t i = 0; i <= 16384; ++i) { table.insert({i * page, 4, {i, ~i}}); }
    check(!table.find(page, 4) && table.find(16384 * page, 4), "bounded cache reset");
    table.erase_range(16384 * page, 16384 * page + 1);
    check(!table.find(16384 * page, 4), "page index repopulated after reset");
}

void frames(Fixture& f, bool tracked) {
    DeviceMemoryAllocator memory;
    auto& vk = f.ctx.vk.loader;
    memory.init(f.ctx.device, &vk, f.host_type, false);
    StagingRing ring;
    ring.init(f.ctx.device, &vk, &memory);
    BufferCache cache;
    cache.init(f.ctx.device, &vk, &memory, &ring);
    cache.set_trust_write_notify(tracked);
    auto& bytes = f.memory[base];
    bytes.assign(page, 0x45);
    auto* data = bytes.data() + (address - base);
    BufferPlan plan;
    Profile profile;
    asagiri_callbacks cb{};
    cb.memory_find = Fixture::find;
    std::string error;
    uint64_t serial = 0;
    auto counter = [&] {
        const uint64_t report[2]{serial, serial + 1};
        check(plan.write_inline({base, 16}, report, error), "ReportCounter");
    };
    auto begin = [&](bool report = true) {
        plan.reset();
        plan.serial = ++serial;
        plan.profile = &profile;
        cache.begin_prepare();
        if (report) { counter(); }
    };
    auto finish = [&](bool accept = true) {
        check(cache.finalize_stage(plan, error), "finalize");
        if (accept) {
            cache.commit_clean_digests(plan);
            cache.commit_writes(plan);
        } else {
            cache.end_prepare();
        }
        ring.discard_submission(serial);
    };
    auto stage = [&](uint32_t len, bool hit) {
        check(cache.stage(plan, {address, len}, "ubo", cb, &f, error), "stage");
        check(plan.prof_subpage_uploads == !hit && plan.clean_skip_bytes == (hit ? len : 0) &&
              plan.staged_subpages.contains_entire(address, len), "upload and clean skip counters");
        if (!hit) {
            const auto& upload = plan.uploads.back();
            check(upload.address == address && upload.source.size == len &&
                  !std::memcmp(data, upload.source.mapped, len), "staged UBO bytes");
        }
        const auto hashed = plan.hash_bytes;
        check(cache.stage(plan, {address + 4, len - 8}, "ubo", cb, &f, error) &&
              plan.hash_bytes == hashed && plan.prof_subpage_uploads == !hit, "reuse staged subrange");
    };
    auto frame = [&](bool hit, uint32_t len = 64) {
        begin();
        stage(len, hit);
        finish();
    };
    frame(false);
    frame(true);
    ++data[40];
    frame(false);
    begin();
    check(plan.write({address + 56, 4}, error), "second consecutive write on the same page");
    finish();
    frame(false);

    ++data[23];
    begin();
    stage(64, false);
    finish(false);
    frame(false);
    cache.invalidate(address + 63, 1);
    frame(false);
    cache.erase_digests(address, 1);
    frame(false);
    for (bool invalidate : {false, true}) {
        ++data[0];
        begin();
        stage(128, false);
        if (invalidate) { cache.invalidate(address + 96, 1); }
        finish();
        check(BufferCacheTest::cached(cache, address, 128) == !invalidate, "mid-prepare invalidation");
        --data[0];
        frame(false);
    }
    for (bool partial : {false, true}) {
        ++data[0];
        begin(false);
        check(cache.stage(plan, {base, page}, "whole", cb, &f, error), "whole-page stage");
        if (partial) { counter(); }
        finish();
        check(plan.digests.size() == 1, "whole-page upload");
        --data[0];
        frame(false);
    }
    RangeTable live;
    live.mark_gpu_written(base, page, 77, 1, 1, 0);
    ++data[0];
    const PendingDigest seed{base, 77, 0, asagiri_mem::hash_bytes_128(bytes.data(), page)};
    cache.seed_digests({&seed, 1}, live);
    --data[0];
    frame(false);
    frame(true);
}

void run() {
    table();
    Fixture f;
    check(f.init(), "fixture");
    frames(f, false);
    frames(f, true);

    // Confirm the device data as well as the prepare/commit counters.
    constexpr uint32_t dst = 0x900000;
    f.memory[dst].resize(128);
    auto& bytes = f.memory[base];
    for (uint32_t len : {64, 64, 128, 64}) {
        bytes[address - base] = len == 128 ? 0x99 : 0x55;
        check(f.submit({asagiri_op::kNvnOpReportCounter, 16, 16, 0, 1, 0, base, 0,
                        asagiri_op::kNvnOpCopyBuffer, 24, 24, 0, address, 0, dst, 0, len, 0}), "submit UBO copy");
        const asagiri_range range{sizeof(range), ASAGIRI_INTERFACE_VERSION, dst, len};
        check(asagiri_range_need_read(f.instance, &range) == ASAGIRI_RESULT_OK &&
              !std::memcmp(f.memory[dst].data(), bytes.data() + (address - base), len), "device ABA readback");
    }
}
} // namespace wave13_buf

namespace wave13_ops {
using namespace asagiri_res;
using namespace asagiri_vk;

void check(bool pass, const char* reason) {
    if (!pass) { std::fprintf(stderr, "wave13 ops: %s\n", reason); std::abort(); }
}

void run() {
    Fixture f;
    check(f.init(), "fixture");
    setup(f);
    check(f.submit(draw(0, kFloat), kTarget) && verify(f, 0), "compact draw");
    asagiri_objects::Cache objects;
    auto backend = std::make_unique<Backend>();
    auto batch = std::make_unique<Batch>();
    auto& loader = f.ctx.vk.loader;
    asagiri_create_info info{};
    info.host_memory_type_index = f.host_type;
    info.user_data = &f;
    info.callbacks.object_find = Fixture::object;
    backend->init(f.ctx.device, loader, info, objects);
    QueueState q;
    State expected, replay;
    std::string error;
    auto same = [&](const State& s) {
        const auto& a = s.pipeline;
        const auto& b = expected.pipeline;
        const auto& v = s.viewports[1];
        const auto& w = expected.viewports[1];
        auto equal = [](const BindStateValues& x, const BindStateValues& y) {
            return x.sync == y.sync && !std::memcmp(&x, &y, offsetof(BindStateValues, condition) + sizeof(x.condition));
        };
        for (unsigned i = 0; i < kBindStateKindCount; ++i) {
            check(a.has_bind_state[i] == b.has_bind_state[i] && equal(a.bind_state[i], b.bind_state[i]), "state payload");
        }
        for (unsigned i = 0; i < 8; ++i) {
            check(a.has_blend_target[i] == b.has_blend_target[i] &&
                  equal(a.blend_targets[i], b.blend_targets[i]), "blend payload");
        }
        check(s.fixed_state_rev == expected.fixed_state_rev && s.dynamic_dirty_mask == expected.dynamic_dirty_mask &&
              s.dirty_mask == expected.dirty_mask && bits(a.alpha_ref) == bits(b.alpha_ref) &&
              a.depth_range_mode == b.depth_range_mode && a.depth_range_index == b.depth_range_index &&
              !std::memcmp(&a.raster, &b.raster, sizeof(a.raster)) &&
              v.x == w.x && v.y == w.y && v.width == w.width && v.height == w.height &&
              v.has_viewport == w.has_viewport && v.min_depth == w.min_depth && v.max_depth == w.max_depth &&
              !std::memcmp(s.scissors, expected.scissors, sizeof(s.scissors)) &&
              s.has_scissor[1] == expected.has_scissor[1] &&
              !std::memcmp(s.blend_constants, expected.blend_constants, sizeof(s.blend_constants)) &&
              !std::memcmp(s.stencil, expected.stencil, sizeof(s.stencil)), "state parity");
    };
    auto test = [&](uint32_t code, const Words& raw, const Words& native = {}, bool valid = true) {
        const auto r = uint32_t(raw.size() * 4), n = uint32_t(native.size() * 4);
        Words list{code, r + n, r, n};
        list.insert(list.end(), raw.begin(), raw.end());
        list.insert(list.end(), native.begin(), native.end());
        const auto* bytes = reinterpret_cast<const uint8_t*>(list.data());
        const auto decoded = decode_command_list(bytes, list.size() * 4);
        DecodedStream stream;
        check(decoded.code == DecodeResultCode::Ok &&
              decode_command_stream_append(bytes, list.size() * 4, stream, error), "decode");
        const auto& op = decoded.ops.front();
        const auto result = validate_submission_op(loader.commands, op);
        check((result.code == VkRecordResultCode::Ok) == valid, "expected validity");
        for (auto* state : {&q.state, &expected, &replay}) { state->dirty_mask = state->dynamic_dirty_mask = 0; }
        const auto rev = batch->pipe_rev;
        check(backend->prepare(*batch, q, stream.ops.front(), stream, error) == valid, "direct validation");
        check(error == result.error, "diagnostic parity");
        if (valid) {
            update_queue_state(expected, op);
            check(backend->record(*batch, {}, replay, stream, stream.lists.front(), error), "private replay");
        }
        same(q.state);
        if (code != kNvnOpBindTexture) { same(replay); }
        if (code == kNvnOpSetRaster) { check(batch->pipe_rev == rev + (valid && raw[0] <= 3), "raster revision"); }
    };
    test(kNvnOpSetDepthRange, {1, 2, bits(0.25f), bits(0.75f)});
    test(kNvnOpSetViewport, {1, bits(-1), bits(3), bits(10), bits(-4), 0});
    test(kNvnOpSetScissor, {1, uint32_t(-3), 2, 6, 7, 0});
    test(kNvnOpSetBlendColor, {bits(1), bits(-2), 0, 0x80000000u});
    test(kNvnOpSetAlphaRef, {bits(0.25f), 0});
    for (unsigned i = 0; i < 3; ++i) { test(kNvnOpSetStencil, {i, i + 1, 42, 0}); }
    for (unsigned i = 0; i < 6; ++i) {
        Words native{kNativeVersion, 16, i, 1};
        if (i == 0 || i == 2) { native = {kNativeVersion, 24, i, 1, bits(0.25f), bits(0.75f)}; }
        test(kNvnOpSetRaster, {i, 0, 0, 0}, native);
    }
    for (unsigned i = 0; i < 2; ++i) {
        test(kNvnOpBindTexture, {1, 3, 0x1234, i, 0, 0}, {kNativeVersion, 24, kTarget, 0, 1, 1});
        check(q.state.bindings.cb2_rev[1] == 1 && q.state.bindings.cb2_words[1][14] == 0x1234 &&
              batch->objects.size() == 1 && !replay.bindings.cb2_rev[1], "native texture pin and change-only CB2");
    }
    test(kNvnOpSetDepthRange, {1, 0, 0, bits(2)}, {}, false);
    test(kNvnOpSetViewport, {16, 0, 0, 0, 0, 0}, {}, false);
    test(kNvnOpSetViewport, {1, 0, 0, 0x7fc12345, 0, 0}, {}, false);
    test(kNvnOpSetScissor, {1, INT32_MAX, 0, 1, 1, 0}, {}, false);
    test(kNvnOpSetScissor, {1, 0, 0, uint32_t(-1), 1, 0}, {}, false);
    test(kNvnOpSetStencil, {0, 4, 0, 0}, {}, false);
    test(kNvnOpSetStencil, {3, 1, 0, 0}, {}, false);
    test(kNvnOpSetRaster, {0, 0, 0, 0}, {kNativeVersion, 24, 0, 1, bits(1), bits(0)}, false);
    const auto saved = loader.commands;
    loader.commands = {};
    test(kNvnOpSetBlendColor, {0, 0, 0, 0}, {}, false);
    test(kNvnOpSetStencil, {2, 1, 0, 0}, {}, false);
    loader.commands = saved;

    constexpr unsigned sizes[]{56, 64, 56, 32, 72, 144, 16, 24, 32, 24, 32};
    for (unsigned i = 0; i < std::size(sizes); ++i) {
        Words native(sizes[i] / 4);
        native[0] = kNativeVersion;
        native[1] = sizes[i];
        native[2] = i;
        const Words raw{i, 1, 0, 0, 0, 0, 0, 0};
        test(kNvnOpBindState, raw, native);
        for (size_t field = 3; field < native.size(); ++field) {
            native[field] = 0x80000000u;
            test(kNvnOpBindState, raw, native);
            test(kNvnOpBindState, raw, native);
        }
    }
    Profile profile;
    batch->plan.profile = &profile;
    {
        PrepTimer timer(*batch, batch->prof_state_ticks);
        test(kNvnOpSetAlphaRef, {bits(0.5f), 0});
        DecodedStream stream;
        CompactOp op;
        op.code = kNvnOpDraw;
        check(backend->prepare(*batch, q, op, stream, error), "empty draw");
        op.code = kNvnOpReportCounter;
        ReportCounter report{};
        report.address = 0x10000;
        std::memcpy(op.data, &report, sizeof(report));
        check(backend->prepare(*batch, q, op, stream, error), "first report");
        const auto first = q.counters.last_tick_ns;
        check(first && first == q.counters.batch_now_ns, "lazy clock");
        check(backend->prepare(*batch, q, op, stream, error) && q.counters.last_tick_ns == first + 16 &&
              q.counters.batch_now_ns == first, "second tick from submission clock");
    }
    batch->flush_profile_ticks();
    check(profile.prep_state && profile.prep_write && profile.prep_draw && !profile.draws, "profile slices");
    std::string line;
    profile.report(profile.start + std::chrono::seconds(5), profile.start_fast + 5000000000ull, false,
                   [](void* user, asagiri_log_level, const char* msg) { *static_cast<std::string*>(user) = msg; },
                   &line);
    check(line.contains(" prep_state_us=") && line.contains(" prep_write_us=") && line.contains(" prep_draw_us=") &&
          !profile.prep_state && !profile.prep_write && !profile.prep_draw, "report drains all timers");
    batch->reset();
    check(!batch->prof_state_ticks && !batch->prof_write_ticks && !batch->prof_draw_ticks &&
          !batch->prof_draws && !batch->prof_xfb_draws, "batch reset");
}
} // namespace wave13_ops

extern thread_local bool asagiri_test_fail_publication;

namespace wave13_mask {
constexpr uint64_t base = 0x610000;

void check(bool ok, const char* why) {
    if (!ok) { std::fprintf(stderr, "wave13 T6: %s\n", why); std::abort(); }
}

void partial_event() {
    render_test::Fixture f;
    static std::atomic<bool> refused;
    check(f.init([](void*, asagiri_log_level, const char* message) {
        if (std::strstr(message, "SIGNAL_EVENT ADD depends on an unknown GPU write")) { refused = true; }
    }), "event fixture");
    constexpr uint32_t event = 0x620000;
    auto& e = f.events[event];
    e.size = sizeof(e);
    e.version = ASAGIRI_INTERFACE_VERSION;
    e.pool = 0x630000;
    e.gpu_address = base;
    f.memory[base].resize(4);
    auto signal = [&](uint32_t mode) {
        return f.submit({asagiri_op::kNvnOpSignalEvent, 24, 24, 0, event, 0, 1, mode, 42, 0});
    };
    check(signal(0) && signal(1), "intact event shadow");
    const asagiri_range range{sizeof(range), ASAGIRI_INTERFACE_VERSION, base, 2};
    check(asagiri_range_need_read(f.instance, &range) == ASAGIRI_RESULT_OK && f.memory[base][0] == 84,
          "read low two bytes of SignalEvent");
    check(!signal(1) && refused, "partial event must reject stale shadow");
}

void run() {
    RangeTable table;
    RangeWrite report{base, 16, 7, 17, 0, 0, {}, 9, 16, true};
    for (unsigned i = 0; i < 16; ++i) { report.inline_data[i] = uint8_t(12 + i); }
    auto publish = [&] { table.mark_gpu_written_batch({&report, 1}); };
    auto retire = [&](uint64_t offset, uint64_t size) { table.mark_read_back(base + offset, size, 7, 9); };
    auto live = [&](const RangeEntry& e, uint64_t offset, uint64_t size) {
        return e.start == base + offset && e.end == base + offset + size &&
               e.state == RangeState::GPU_WRITTEN && !e.inline_clean_mask && e.inline_len == size &&
               e.inline_immediate && !std::memcmp(e.inline_data.data(), report.inline_data.data() + offset, size);
    };
    publish();
    const auto* storage = table.raw_entries().data();
    table.mark_read_back(base, 16, 7, 8);
    check(live(*storage, 0, 16), "stale writer cannot retire bytes");
    retire(0, 8);
    check(table.raw_entries().size() == 1 && table.raw_entries().data() == storage &&
          storage->inline_clean_mask == 0xff, "retire low half in place");
    check(!table.overlaps_gpu_written(base, 8) && table.overlaps_gpu_written(base + 8, 8) &&
          !table.matches_gpu_written(base, 16, 7, 9) && table.matches_gpu_written(base + 8, 8, 7, 9),
          "masked overlap and exact writer coverage");
    std::array<RangeEntry, 1> scratch;
    std::vector<RangeEntry> out;
    const auto tail = table.query_gpu_written(base, 16, scratch, out);
    check(tail.size() == 1 && tail.data() == scratch.data() && live(tail.front(), 8, 8), "inline tail");
    asagiri_res::OwnedSpans owned;
    owned.copy_gpu_written(table);
    check(owned.entries().size() == 1 && owned.entries().front().start == base + 8 &&
          owned.entries().front().end == base + 16, "only the GPU half remains owned");
    table.mark_read_back(tail);
    check(table.raw_entries().size() == 1 && table.raw_entries().data() == storage &&
          storage->state == RangeState::CLEAN && !storage->inline_clean_mask && !storage->inline_len,
          "last bytes retire the owner in place");

    publish();
    retire(0, 8);
    asagiri_test_fail_publication = true;
    bool failed = false;
    try { publish(); } catch (const std::bad_alloc&) { failed = true; }
    asagiri_test_fail_publication = false;
    check(failed && table.raw_entries().size() == 1 && table.raw_entries().data() == storage &&
          storage->inline_clean_mask == 0xff, "failed publication preserves mask");
    for (auto& b : report.inline_data) { b ^= 0xff; }
    publish();
    check(table.raw_entries().size() == 1 && table.raw_entries().data() == storage &&
          live(*storage, 0, 16), "batch overwrites masked counter in place");
    table.query_gpu_written(base, 16, out);
    check(out.size() == 1 && live(out.front(), 0, 16), "all new bytes visible");

    retire(4, 8);
    auto bound = report;
    bound.device_buffer = 12;
    bound.device_offset = 128;
    table.patch_device_binding(bound);
    const auto split = table.query_gpu_written(base, 16, scratch, out);
    check(split.data() == out.data() && split.size() == 2 && live(split[0], 0, 4) && live(split[1], 12, 4) &&
          split[1].device_offset == 140, "middle read returns exact slices after scratch overflow");
    owned.copy_gpu_written(table);
    check(owned.entries().size() == 2 && !owned.overlaps_gpu_written(base + 4, 8), "middle clean gap");
    const auto& pieces = table.entries();
    check(pieces.size() == 3 && live(pieces[0], 0, 4) && pieces[1].state == RangeState::CLEAN &&
          pieces[1].start == base + 4 && pieces[1].end == base + 12 && pieces[1].device_offset == 132 &&
          !pieces[1].inline_len && !pieces[1].owner && live(pieces[2], 12, 4), "materialize middle read");

    publish();
    retire(0, 8);
    table.clear_writer_fence(7, 9);
    check(table.raw_entries().size() == 1 && !table.raw_entries().front().writer_fence &&
          table.raw_entries().front().inline_clean_mask == 0xff, "completion defers expansion");
    const auto& after = table.entries();
    check(after.size() == 2 && after[0].state == RangeState::CLEAN && live(after[1], 8, 8) &&
          !after[1].writer_fence, "materialize after fence retirement");
    publish();
    retire(0, 8);
    table.invalidate(base + 4, 8);
    const auto& invalidated = table.entries();
    check(invalidated.size() == 3 && invalidated[0].state == RangeState::CLEAN && invalidated[0].end == base + 4 &&
          invalidated[1].state == RangeState::INVALIDATED && invalidated[1].end == base + 12 &&
          live(invalidated[2], 12, 4), "invalidate across mask boundary");

    publish();
    for (unsigned i = 1; i < 16; i += 2) { retire(i, 1); }
    check(table.raw_entries().size() == 1 && table.raw_entries().front().inline_clean_mask == 0xaaaa,
          "alternating byte retirements");
    RangeWrite overwrite{base + 6, 4, 8, 20, 0, 0, {}, 10};
    table.mark_gpu_written_batch({&overwrite, 1});
    check(table.entries().size() == 13 && table.matches_gpu_written(base + 6, 4, 8, 10) &&
          !table.overlaps_gpu_written(base + 5, 1) && live(table.entries()[7], 10, 1),
          "slow batch merge materializes all masked pieces");
    partial_event();
}
} // namespace wave13_mask

namespace wave13_access {
using namespace asagiri_res;

void check(bool pass, const char* reason) {
    if (!pass) { std::fprintf(stderr, "wave13 access: %s\n", reason); std::abort(); }
}

void update_between_draws() {
    Fixture f;
    check(f.init(), "T7 fixture");
    setup(f);
    auto& vk = asagiri_test_loader(f.instance);
    static PFN_vkCmdPipelineBarrier barrier;
    static PFN_vkCmdUpdateBuffer update;
    static PFN_vkCmdDrawIndexed indexed;
    static bool updated, visible;
    static unsigned draws;
    barrier = vk.cmdPipelineBarrier;
    update = vk.cmdUpdateBuffer;
    indexed = vk.commands.draw_indexed;
    updated = visible = false;
    draws = 0;
    vk.cmdUpdateBuffer = [](VkCommandBuffer cb, VkBuffer dst, VkDeviceSize offset, VkDeviceSize size, const void* data) {
        update(cb, dst, offset, size, data);
        if (draws == 1 && size == 8) { updated = true; }
    };
    vk.cmdPipelineBarrier = [](VkCommandBuffer cb, VkPipelineStageFlags src, VkPipelineStageFlags dst,
                               VkDependencyFlags flags, uint32_t n, const VkMemoryBarrier* mem, uint32_t b,
                               const VkBufferMemoryBarrier* buffers, uint32_t i, const VkImageMemoryBarrier* images) {
        if (updated && n && (mem->srcAccessMask & VK_ACCESS_TRANSFER_WRITE_BIT) &&
            (mem->dstAccessMask & VK_ACCESS_SHADER_READ_BIT)) { visible = true; }
        barrier(cb, src, dst, flags, n, mem, b, buffers, i, images);
    };
    vk.commands.draw_indexed = [](VkCommandBuffer cb, uint32_t count, uint32_t instances, uint32_t first,
                                  int32_t base, uint32_t instance) {
        if (++draws == 2) { check(visible, "T7 transfer visible before second SSBO read"); }
        indexed(cb, count, instances, first, base, instance);
    };
    auto list = draw(0, kFloat);
    const Words repeat(list.end() - 14, list.end());
    list.insert(list.end(), {kNvnOpUpdateUniform, 32, 32, 0, kStorage, 0, 16, 0, 2, 0, 0xdead1234, 0});
    list.insert(list.end(), repeat.begin(), repeat.end());
    check(f.submit(list, kTarget) && verify(f, 0) && draws == 2, "T7 same static SSBO across UPDATE_UNIFORM");
}

void run() {
    update_between_draws();
    auto batch = std::make_unique<Batch>();
    batch->plan.writes.emplace_back();
    Work work;
    auto& stage = work.stages.append(batch->stages);
    asagiri_vk::CachedShader shader;
    stage.shader = &shader;
    stage.memo_id = 1;
    auto& meta = shader.bindings;
    meta.entries.resize(64);
    meta.entries[63] = {3, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, ASAGIRI_BINDING_CB, 3, 16, 0, 0};
    stage.descriptors.append(batch->descriptors, 64);
    const Span uniform{kUniform, 16};
    batch->descriptors[63].device = uniform;
    stage.static_dev_mask = uint64_t{1} << 63;
    static unsigned barriers;
    barriers = 0;
    VulkanLoader vk;
    vk.cmdPipelineBarrier = [](VkCommandBuffer, VkPipelineStageFlags src, VkPipelineStageFlags dst, VkDependencyFlags,
                               uint32_t count, const VkMemoryBarrier* mem, uint32_t, const VkBufferMemoryBarrier*,
                               uint32_t, const VkImageMemoryBarrier*) {
        check((src & VK_PIPELINE_STAGE_TRANSFER_BIT) && (dst & VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT) &&
              count == 1 && (mem->srcAccessMask & VK_ACCESS_TRANSFER_WRITE_BIT) &&
              (mem->dstAccessMask & VK_ACCESS_UNIFORM_READ_BIT), "T7 uniform dependency");
        ++barriers;
    };
    RecordContext ctx;
    ctx.memo_access.resize(2);
    State state;
    Draw d{};
    auto issue = [&] { ctx.access(*batch, work, state, &d, vk, {}); };
    // Seed a successful static check. Inject transfer publication directly:
    // before_transfer would also advance barrier_serial on the prior read,
    // masking a missing written_rev check in the subsequent draw.
    ctx.transfer({kStorage, 4}, {});
    issue();
    const auto& stamp = ctx.memo_access[1];
    check(!barriers && stamp.check_barrier == ctx.barrier_serial && stamp.check_written_rev == ctx.written_rev &&
          stamp.pub_barrier == ctx.barrier_serial && ctx.overlaps_any(uniform), "T7 static read published");
    ctx.transfer({kUniform + 4, 4}, {});
    check(stamp.check_barrier == ctx.barrier_serial && stamp.check_written_rev != ctx.written_rev,
          "T7 write revision advances independently");
    issue();
    check(barriers == 1 && ctx.written.empty() && ctx.overlaps_any(uniform), "T7 recheck after intervening write");

    // A memo hit may change only the dynamic CB without changing written_rev.
    meta.dyn_cb_count = 1;
    meta.dynamic_cb_slot[0] = 0;
    stage.dyn_cb[0] = {kUniform + 256, 16};
    ctx.transfer({kStorage, 4}, {});
    issue();
    stage.dyn_cb[0] = {kStorage, 16};
    issue();
    check(barriers == 2, "T7 dynamic CB checked on a static stamp hit");

    stage.memo_id = 0;
    meta.entries.push_back(meta.entries[63]);
    stage.descriptors.append(batch->descriptors).device = {kStorage + 256, 16};
    stage.static_dev_overflow = true;
    ctx.transfer({kStorage + 256, 4}, {});
    issue();
    check(barriers == 3, "T7 overflow checks descriptor 64");
}
} // namespace wave13_access

int main() {
#ifdef _WIN32
    _putenv_s("ASAGIRI_PROFILE", "1");
#else
    setenv("ASAGIRI_PROFILE", "1", 1);
#endif
    asagiri_res::Wave13Test::rollover();
    asagiri_res::Wave13Test::constants();
    asagiri_res::Wave13Test::samples();
    asagiri_res::Wave13Test::stages();
    wave13_record::run();
    wave13_buf::run();
    wave13_ops::run();
    wave13_mask::run();
    wave13_access::run();
}
