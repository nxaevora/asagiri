// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "backend.h"
#include "record_counts.h"
#include "textured_fixture.h"

#include <cstdlib>

const asagiri_res::Profile* asagiri_test_profile(asagiri*);
asagiri_res::BufferCache& asagiri_test_buffers(asagiri*);

#define CHECK(...) do { if (!(__VA_ARGS__)) { \
    std::fprintf(stderr, "wave18 line %d: %s\n", __LINE__, #__VA_ARGS__); std::abort(); \
} } while (false)

namespace asagiri_res {
struct BufferCacheTest {
    static void threads(BufferCache& c, unsigned n) { c.max_threads_ = n; }
    static bool drained(BufferCache& c) {
        std::lock_guard lock(c.hash_mutex_);
        return c.pending_jobs_.empty() && !c.next_job_ && !c.active_workers_;
    }
    static bool compared(BufferCache& c) {
        std::lock_guard lock(c.hash_mutex_);
        CHECK(c.workers_.size() == 3 && c.pending_jobs_.size() == 2);
        return c.next_job_ == 2 && !c.active_workers_;
    }
};
} // namespace asagiri_res

namespace wave18_buffers {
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
    CHECK(BufferCacheTest::drained(cache) && plan.deferred_padded.front().changed);
    CHECK(plan.padded_commits.empty() && plan.padded_uploads.empty());
    cache.rollback_padded_ubos(plan);
    cache.end_prepare();
}

Result exercise(unsigned threads) {
    auto fixture = std::make_unique<Fixture>();
    auto& f = *fixture;
    CHECK(f.init());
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
    for (unsigned frame = 1; frame <= 5; ++frame) {
        if (frame == 3) {
            for (unsigned i : {63u, 64u, 127u, 128u, count - 1}) { ++src[i * page + 64]; }
            ++constants[256 * 130 + 8];
            ++f.memory[sparse + 256 * 259][8];
        }
        plan.reset();
        plan.profile = profile.get();
        plan.serial = frame;
        plan.defer_subpages = true;
        cache->begin_prepare();
        CHECK(cache->stage(plan, {base, src.size()}, "vertex", cb, &f, error));
        for (unsigned i = 0; i < count; ++i) {
            uint32_t slot, epoch;
            CHECK(cache->stage_padded_ubo(plan, {padded + 256 * i, 16}, "ubo", cb, &f, slot, epoch, error));
            CHECK(slot == i && cache->stage(plan, {sparse + 256 * i, 16}, "ssbo", cb, &f, error));
        }
        CHECK(plan.hash_page_total == count && plan.hash_chunk_count == 3);
        CHECK(plan.deferred_padded.size() == count && plan.deferred_subpages.size() == count);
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
                CHECK(target.was_present && !target.changed && !(chunk.dirty_hi & (1ull << 5)));
            }
            std::thread writer([&] {
                ++src[late * page + 64];
                if (frame == 5) { cache->invalidate(0, UINT64_MAX); }
                else { cache->invalidate(base + late * page + 64, 1); }
            });
            writer.join();
        }
        CHECK(cache->finalize_stage(plan, error) && BufferCacheTest::drained(*cache));
        if (frame == 3) {
            CHECK(target.changed && (chunk.dirty_hi & (1ull << 5))); // M1
            CHECK(plan.prof_digest_absent == 1 && plan.prof_digest_changed == 6);
        }
        CHECK(plan.prof_hash_wait_ticks >= plan.prof_fin_pad_hash_ticks + plan.prof_fin_pad_copy_ticks +
              plan.prof_fin_subpage_ticks + plan.prof_fin_drain_work_ticks + plan.prof_fin_drain_wait_ticks +
              plan.prof_fin_lookup_copy_ticks);
        const auto pages = frame == 2 || frame == 5 ? count : frame == 3 ? 6u : 0u;
        const auto small = frame == 2 || frame == 5 ? count : frame == 3 ? 1u : 0u;
        const auto prefixes = frame == 5 ? 0 : small;
        CHECK(plan.digests.size() == pages && plan.upload_bytes == pages * page + small * 16);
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
} // namespace wave18_buffers

namespace asagiri_res {
struct PrepareTest {
    static const Stage& vertex(Backend& backend, Batch& batch) {
        Work work;
        Draw draw{};
        std::string error;
        CHECK(backend.prepare_stage(batch, work, batch.initial, 0, &draw, error));
        return batch.stages.back();
    }
};
} // namespace asagiri_res

namespace wave18_cache {
using namespace asagiri_res;

// T2. Each program creates distinct VS and FS shader UIDs. Warm up the
// texture upload first so even the first FS can populate the memo.
void alternating(Fixture& f) {
    auto list = draw(0, kFloat, kUniform, 4);
    CHECK(f.submit(list, kTarget) && verify(f, 0));
    asagiri_test_wait_retired(f.instance);
    const auto& p = *asagiri_test_profile(f.instance);
    const auto hits = p.last_stage_hits.load(), shorts = p.padded_short.load();
    Words program;
    for (size_t i = 0; i < list.size();) {
        const auto end = i + 4 + list[i + 1] / 4;
        if (list[i] == kNvnOpBindProgram) { program.assign(list.begin() + i, list.begin() + end); }
        i = end;
    }
    CHECK(!program.empty());
    const Words issue(list.end() - 14, list.end());
    for (unsigned i = 1; i < 60; ++i) {
        const auto id = kProgram + i % 3;
        f.programs[id] = f.programs[kProgram];
        program[4] = program[4 + program[2] / 4 + 2] = id;
        list.insert(list.end(), program.begin(), program.end());
        list.insert(list.end(), issue.begin(), issue.end());
    }
    CHECK(f.submit(list, kTarget) && verify(f, 0));
    asagiri_test_wait_retired(f.instance);
    CHECK(p.last_stage_hits == hits + 2 * (60 - 3));
    CHECK(p.padded_short == shorts + 1);
}

void run() {
    auto fixture = std::make_unique<Fixture>();
    auto& f = *fixture;
    CHECK(f.init());
    setup(f);
    alternating(f);

    auto profile = std::make_unique<Profile>();
    auto objects = std::make_unique<asagiri_objects::Cache>();
    auto backend = std::make_unique<Backend>();
    auto batch = std::make_unique<Batch>();
    asagiri_create_info info{};
    info.host_memory_type_index = f.host_type;
    info.user_data = &f;
    info.callbacks.memory_find = Fixture::find;
    info.callbacks.object_find = Fixture::object;
    info.callbacks.shader_get = [](void* user, uint64_t, uint64_t, uint32_t stage, asagiri_shader* shader) {
        *shader = static_cast<Fixture*>(user)->shaders.at(stage);
        return ASAGIRI_RESULT_OK;
    };
    backend->init(f.ctx.device, f.ctx.vk.loader, info, *objects);
    auto& cache = backend->buffers;
    auto& plan = batch->plan;
    plan.profile = profile.get();
    plan.defer_subpages = true;
    plan.serial = 1;
    cache.begin_prepare();
    std::string error;

    // New offsets on the second pass exclude hits in the exact span cache.
    constexpr uint64_t base = 0x800000, page = 4096;
    f.memory[base].resize(64 * page);
    for (uint64_t off : {0u, 64u}) {
        for (unsigned i = 0; i < 64; ++i) {
            const Span span{base + i * page + off, 16};
            CHECK(cache.stage(plan, span, "UBO", info.callbacks, &f, error));
        }
    }
    CHECK(plan.span_hits == 64 && plan.hash_page_total == 64);

    auto& bindings = batch->initial.bindings;
    bindings.active_program[0] = {kProgram, 1, 1, 1, 1};
    bindings.set_buffer(0, 0, 0, kUniform, 4);
    auto issue = [&]() -> const Stage& { return PrepareTest::vertex(*backend, *batch); };
    CHECK(issue().dyn_padded_mask == 1 && issue().dyn_padded_mask == 1 && plan.prof_padded_short == 1);
    CHECK(plan.write({kUniform + 8, 4}, error));
    CHECK(issue().dyn_padded_mask == 1);
    const auto after_disjoint = plan.prof_padded_short;
    CHECK(plan.write({kUniform, 4}, error));
    const auto& owned = issue();
    CHECK(!owned.dyn_padded_mask && !owned.dynamic(0));
    CHECK(after_disjoint == 2);
    const auto device = owned.descriptors.view(batch->descriptors).front().device;
    CHECK(device.address == kUniform && device.size == 4);

    // Pin the remaining slots in this serial. Two attempts at the same new
    // address must both reach the pool and use the host fallback.
    for (uint32_t i = 1; i < kMaxPaddedSlots; ++i) {
        uint32_t slot, epoch;
        CHECK(cache.stage_padded_ubo(plan, {base + i * 16, 4}, "UBO", info.callbacks, &f, slot, epoch, error));
        CHECK(slot == i);
    }
    bindings.set_buffer(0, 0, 0, kUniform + 256, 4);
    for (unsigned i = 0; i < 2; ++i) {
        const auto before = plan.prof_padded_short;
        const auto& fallback = issue();
        CHECK(!fallback.dynamic(0) && fallback.descriptors.view(batch->descriptors).front().host.buffer);
        CHECK(plan.prof_padded_short > before);
        for (auto& entry : batch->padded_hit_cache) { CHECK(entry.slot != UINT32_MAX); }
    }
    cache.end_prepare();
    cache.rollback_padded_ubos(plan);
    backend->staging.discard_submission(plan.serial);
}
} // namespace wave18_cache

namespace wave18_stream {
using namespace asagiri_res;

// T3. Use the same shader and descriptor layout for every short UBO.
// The first quad covers the target, then each distinct slot draws one pixel.
void slabs(Fixture& f) {
    auto layout = kVs;
    layout.entries[0].source_offset = kPaddedSlotBytes;
    f.shaders[0].binding_layout = &layout;
    constexpr uint32_t base = 0x900000;
    const auto& source = f.memory.at(kUniform);
    auto& bytes = f.memory[base];
    bytes.resize(1025 * 16);
    for (uint32_t i = 0; i < 1025; ++i) {
        std::memcpy(bytes.data() + 16 * i, source.data(), 16);
    }
    // Slot 1024 has a distinct depth. Reading offset zero of slab 0
    // instead of slab 1 would leave the scissored pixel red.
    std::memcpy(bytes.data() + 1024 * 16, f.memory.at(kUniform + 256).data(), 16);
    auto submit = [&](uint32_t first, uint32_t end) {
        auto list = draw(0, kFloat, base + first * 16);
        const Words issue(list.end() - 14, list.end());
        list.insert(list.end(), {kNvnOpSetScissor, 24, 24, 0, 0, 0, 0, 1, 1, 0});
        for (uint32_t i = first + 1; i < end; ++i) {
            list.insert(list.end(), {kNvnOpBindBuffer, 32, 32, 0, 0, 0, 0, 0, base + 16 * i, 0, 16, 0});
            list.insert(list.end(), issue.begin(), issue.end());
        }
        CHECK(f.submit(list, kTarget));
        asagiri_test_wait_retired(f.instance);
    };
    auto& buffers = asagiri_test_buffers(f.instance);
    VkBuffer first{}, last{}, next{};
    uint32_t offset = 0;
    submit(0, 300);
    CHECK(verify(f, 0));
    const auto original = f.pixels;
    CHECK(buffers.resolve_padded(0, first, offset) && first && !offset);
    CHECK(buffers.resolve_padded(299, last, offset) && first == last && offset == 299 * kPaddedSlotBytes);
    CHECK(!buffers.resolve_padded(1024, next, offset));
    const auto& p = *asagiri_test_profile(f.instance);
    // Both stages hit after warmup, allowing an extra FS miss on the initial texture upload.
    CHECK(p.padded_slots == 300 && p.last_stage_hits >= 597 && p.rec_set_hit >= 597 && !p.miss_dyn_backing);
    submit(300, 1025);
    CHECK(buffers.resolve_padded(1023, last, offset) && first == last && offset == 1023 * kPaddedSlotBytes);
    CHECK(buffers.resolve_padded(1024, next, offset) && next && first != next && !offset);
    CHECK(p.padded_slots == 1025);
    const Pixel magenta{255, 0, 255, 255};
    CHECK(f.pixels.size() == original.size() && !std::memcmp(f.pixels.data(), magenta.data(), 4));
    CHECK(!std::memcmp(f.pixels.data() + 4, original.data() + 4, original.size() - 4));
    f.shaders[0].binding_layout = &kVs;
}

// T4. Compare the list loop with the previous one-op entry point. Guard
// both ends of the selected range with validly decoded but rejected ops.
void parity(Fixture& f) {
    asagiri_objects::Cache objects;
    auto backend = std::make_unique<Backend>();
    asagiri_create_info info{};
    info.host_memory_type_index = f.host_type;
    info.user_data = &f;
    info.callbacks.object_find = Fixture::object;
    backend->init(f.ctx.device, f.ctx.vk.loader, info, objects);
    const Words mixed{
        kNvnOpBindBuffer, 32, 32, 0, 1, 1, 0, 0, kStorage, 0, 16, 0,
        kNvnOpBindState, 48, 32, 16, 6, 1, 0, 0, 0, 0, 0, 0, kNativeVersion, 16, 6, 27,
        kNvnOpSetTexturePool, 16, 16, 0, kTexPool, 0, 1, 0,
        kNvnOpBindTexture, 24, 24, 0, 1, 0, 0x100001, 0, 0, 0,
        kNvnOpClearBuffer, 24, 24, 0, 0xd00000, 0, 4, 0, 33, 0,
        kNvnOpReportValue, 16, 16, 0, 77, 0, 0xd00004, 0,
        kNvnOpDraw, 40, 40, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 1};
    const Words bad_bind{kNvnOpBindBuffer, 32, 32, 0, 3, 1, 0, 0, 0x4000, 0, 4, 0};
    const Words bad_pool{kNvnOpSetSamplerPool, 16, 16, 0, kTexPool, 0, 1, 0};
    auto compare = [&](const Words& list, bool profile, const char* reason = nullptr) {
        DecodedStream stream;
        std::string error, reference_error;
        for (const auto* commands : {&bad_bind, &list, &bad_pool}) {
            CHECK(decode_command_stream_append(reinterpret_cast<const uint8_t*>(commands->data()),
                                               commands->size() * 4, stream, error));
        }
        const auto range = stream.lists[1];
        auto reference = stream;
        auto expected = std::make_unique<Batch>(), actual = std::make_unique<Batch>();
        auto old = std::make_unique<QueueState>(), now = std::make_unique<QueueState>();
        const CompactOp* rejected = nullptr;
        for (auto& op : std::span(reference.ops).subspan(range.op_begin, range.op_count)) {
            if (!backend->prepare(*expected, *old, op, reference, reference_error)) { rejected = &op; break; }
        }
        auto counters = std::make_unique<Profile>();
        if (profile) { actual->plan.profile = counters.get(); }
        const auto start = Profile::fast_now();
        const auto* failed = backend->prepare_stream(*actual, *now, stream, range, error);
        const auto elapsed = Profile::fast_now() - start;
        CHECK(error == reference_error && error == (reason ? reason : ""));
        CHECK(bool(failed) == bool(reason) && bool(failed) == bool(rejected));
        if (failed) {
            CHECK(failed->code == rejected->code && failed->offset == mixed.size() * 4 &&
                  failed->offset == rejected->offset);
        }
        CHECK(now->state.bindings == old->state.bindings && now->state.pipeline.bind_state[6].patches == 27);
        CHECK(actual->ssbo_bind_rev == expected->ssbo_bind_rev && actual->pipe_rev == expected->pipe_rev);
        CHECK(actual->work.size() == 2 && actual->work.size() == expected->work.size());
        CHECK(actual->plan.writes.size() == 2 && actual->plan.writes.size() == expected->plan.writes.size());
        for (size_t i = 0; i < stream.ops.size(); ++i) {
            CHECK(stream.ops[i].work_index == reference.ops[i].work_index);
        }
        for (size_t i = 0; i < actual->plan.writes.size(); ++i) {
            const auto& a = actual->plan.writes[i];
            const auto& b = expected->plan.writes[i];
            CHECK(a.span.address == b.span.address && a.span.size == b.span.size && a.inline_len == b.inline_len &&
                  a.inline_immediate == b.inline_immediate && a.inline_data == b.inline_data);
        }
        if (profile) {
            actual->flush_profile_ticks();
            CHECK(counters->prep_state && counters->prep_state == actual->prof_state_ticks);
            CHECK(counters->prep_write && counters->prep_draw);
            CHECK(counters->prep_state + counters->prep_write + counters->prep_draw <= elapsed);
        } else {
            CHECK(!actual->prof_state_ticks && !actual->prof_write_ticks && !actual->prof_draw_ticks);
        }
    };
    compare(mixed, false);
    compare(mixed, true);
    for (bool expanded_first : {false, true}) {
        auto list = mixed;
        const auto& first = expanded_first ? bad_pool : bad_bind;
        const auto& second = expanded_first ? bad_bind : bad_pool;
        list.insert(list.end(), first.begin(), first.end());
        list.insert(list.end(), second.begin(), second.end());
        compare(list, true, expanded_first ? "descriptor pool kind mismatch" :
                                            "invalid transform feedback buffer slot or stage");
    }

    // A later malformed list cannot mask the first preparation failure.
    auto failing = mixed;
    failing.insert(failing.end(), bad_bind.begin(), bad_bind.end());
    const asagiri_command_list lists[]{
        {sizeof(asagiri_command_list), kVersion, mixed.data(), mixed.size() * 4},
        {sizeof(asagiri_command_list), kVersion, failing.data(), failing.size() * 4},
        {sizeof(asagiri_command_list), kVersion, mixed.data(), 4}};
    asagiri_submission submission{};
    submission.size = sizeof(submission);
    submission.version = kVersion;
    submission.sync_token = ++f.serial;
    submission.completion_fence = handle_to_u64(f.fence);
    submission.command_list_count = std::size(lists);
    submission.command_lists = lists;
    const char* reason = nullptr;
    CHECK(asagiri_submission_submit(f.instance, &submission, &reason) == ASAGIRI_RESULT_UNSUPPORTED);
    CHECK(reason && "asagiri_submission_submit: list 1: offset " + std::to_string(mixed.size() * 4) +
                    ": BIND_BUFFER (code 13): invalid transform feedback buffer slot or stage" == reason);
}

void run() {
    auto f = std::make_unique<Fixture>();
    CHECK(f->init());
    setup(*f);
    slabs(*f);
    parity(*f);
}
} // namespace wave18_stream

int main() {
#ifdef _WIN32
    _putenv_s("ASAGIRI_PROFILE", "1");
#else
    setenv("ASAGIRI_PROFILE", "1", 1);
#endif
    wave18_buffers::run();
    wave18_cache::run();
    wave18_stream::run();
}
