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
        b.objects[{ASAGIRI_OBJECT_PROGRAM, 1, 1}] = std::make_shared<asagiri_objects::Payload>(program);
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
}
