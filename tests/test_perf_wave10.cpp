// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "backend.h"
#include "textured_fixture.h"
#include "record_counts.h"

#include <atomic>
#include <thread>

#include <cstdlib>

bool asagiri_test_has_reader(asagiri*);

namespace asagiri_res {
namespace {
std::string error;
void check(bool ok, const char* why) {
    if (!ok) { std::fprintf(stderr, "wave10: %s (%s)\n", why, error.c_str()); std::abort(); }
}

void retire_ranges() {
    auto owner = std::make_shared<DeviceBuffer>();
    RangeTable table;
    for (unsigned i = 0; i < 9; ++i) {
        table.mark_gpu_written(i * 16, 16, i + 1, 0, 1, i * 16, owner);
    }
    check(owner.use_count() == 10, "nine owners");
    table.mark_read_back(0, 16, 1);
    table.mark_read_back(16, 16, 2);
    check(owner.use_count() == 8 && table.raw_entries().size() == 9, "release owners without shifting");
    table.invalidate(32, 32);
    table.mark_read_back(64, 8, 5);
    table.mark_read_back(72, 8, 5);
    check(!table.overlaps_gpu_written(0, 80) && table.raw_entries().size() > 7, "retire both halves");
    const auto& entries = table.entries();
    check(entries.size() == 7 && entries[0].state == RangeState::CLEAN && entries[0].end == 32 &&
          entries[1].state == RangeState::INVALIDATED && entries[2].device_offset == 64, "compact on query");
    table.clear();
    for (unsigned i = 0; i < 9; ++i) {
        table.mark_gpu_written(16 * i, 16, i, 0, 1, 16 * i);
    }
    std::array<RangeEntry, 8> stack;
    std::vector<RangeEntry> overflow;
    const auto few = table.query_gpu_written(8, 120, stack, overflow);
    check(few.data() == stack.data() && few.size() == 8 && !overflow.capacity() &&
          few[0].device_offset == 8, "eight on stack");
    const auto many = table.query_gpu_written(0, 144, stack, overflow);
    check(many.data() == overflow.data() && many.size() == 9, "ninth spills");
}

void reader_shutdown() {
    Fixture f;
    constexpr uint32_t base = 0x80000;
    static std::atomic<unsigned> waiting;
    static std::atomic<bool> release;
    f.find_run = [](void* data, uint64_t addr, uint64_t len, uint64_t* run) {
        if (addr >= base + 16) {
            ++waiting;
            while (!release.load()) { std::this_thread::yield(); }
        }
        *run = len;
        return Fixture::find(data, addr, len);
    };
    check(f.init(), "reader fixture");
    auto& bytes = f.memory[base];
    bytes.assign(16 * 9, 0xcd);
    Words commands;
    for (unsigned i = 0; i < 9; ++i) {
        commands.insert(commands.end(), {kNvnOpReportCounter, 16, 16, 0, 1, 0, base + 16 * i, 0});
    }
    check(f.submit(commands), "publish counters");
    asagiri_test_wait_retired(f.instance);
    auto read = [&](uint64_t offset) {
        asagiri_range range{sizeof(range), kVersion, base + offset, 8};
        return asagiri_range_need_read(f.instance, &range);
    };
    check(read(0) == ASAGIRI_RESULT_OK && read(8) == ASAGIRI_RESULT_OK &&
          !asagiri_test_has_reader(f.instance), "split counter balances readers");
    std::thread readers[8];
    unsigned i = 0;
    for (auto& t : readers) {
        t = std::thread([&, offset = 16 * ++i] { check(read(offset) == ASAGIRI_RESULT_OK, "reader exits"); });
    }
    const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (waiting.load() != 8) {
        check(std::chrono::steady_clock::now() < limit, "all readers reach mapping callback");
        std::this_thread::yield();
    }
    // Blocked readers keep the instance alive until shutdown refuses new snapshots.
    std::thread destroy([&] { check(asagiri_destroy(f.instance) == ASAGIRI_RESULT_OK, "destroy"); });
    while (read(0) == ASAGIRI_RESULT_OK) {
        check(std::chrono::steady_clock::now() < limit, "shutdown stops readers");
        std::this_thread::yield();
    }
    release = true;
    for (auto& t : readers) { t.join(); }
    destroy.join();
    f.instance = nullptr;
    for (unsigned j = 0; j < 9; ++j) { check(bytes[16 * j] != 0xcd, "counter landed before destroy"); }
}

constexpr uint32_t bank = 0x600000;
unsigned lookups;
bool sparse;

void stage_spans(Backend& backend, Batch& batch, Fixture& f, const asagiri_callbacks& cb) {
    auto& plan = batch.plan;
    Profile profile;
    plan.profile = &profile;
    auto stage = [&](Span span) {
        check(backend.buffers.stage(plan, span, "vertex", cb, &f, error), "stage span");
    };
    // Three pages between starts spread these addresses across distinct slots.
    constexpr uint32_t base = 0x1000000;
    for (unsigned pass = 0; pass < 2; ++pass) {
        for (unsigned i = 0; i < 600; ++i) {
            const auto addr = base + i * 3 * 4096;
            if (!pass) { f.memory[addr].resize(4096); }
            stage({addr, 4096});
        }
    }
    check(plan.span_hits > 570, "600 repeated spans");
    constexpr uint64_t addr = base * 2;
    f.memory[addr].resize(4096);
    check(plan.write({addr + 16, 16}, error), "GPU middle");
    const auto n = plan.uploads.size();
    stage({addr + 16, 16});
    check(plan.uploads.size() == n, "preserve owned span");
    stage({addr, 48});
    check(plan.uploads.size() == n + 2 && plan.uploads[n].address == addr &&
          plan.uploads[n].source.size == 16 && plan.uploads.back().address == addr + 32,
          "stage around GPU middle");
    backend.buffers.end_prepare(); // Direct staging may have published full hash chunks.
    plan.profile = nullptr;
}
} // namespace

struct PrepareTest {
    static void run(Fixture& f) {
        asagiri_create_info info{};
        info.host_memory_type_index = f.host_type;
        info.user_data = &f;
        info.callbacks.object_find = Fixture::object;
        info.callbacks.memory_find = [](void* user, uint64_t addr, uint64_t size) -> void* {
            if (addr >= bank && addr < bank + 4096) {
                ++lookups;
                if (sparse && size > 4) { return nullptr; }
            }
            return Fixture::find(user, addr, size);
        };
        info.callbacks.shader_get = [](void* user, uint64_t, uint64_t, uint32_t stage, asagiri_shader* out) {
            *out = static_cast<Fixture*>(user)->shaders.at(stage);
            return ASAGIRI_RESULT_OK;
        };
        asagiri_objects::Cache objects;
        Backend backend;
        backend.init(f.ctx.device, f.ctx.vk.loader, info, objects);
        Batch b;
        b.plan.serial = 1;
        QueueState queue;
        auto& state = queue.state;
        DecodedStream stream;
        auto list = draw(0, kFloat);
        check(decode_command_stream_append(reinterpret_cast<const uint8_t*>(list.data()), list.size() * 4,
                                           stream, error), "decode");
        for (auto& op : stream.ops) { check(backend.prepare(b, queue, op, stream, error), "prepare"); }
        Op op;
        stream.ops.back().expand(stream, op);
        auto& d = std::get<Draw>(op.value);
        auto issue = [&](unsigned index) {
            Work work;
            check(backend.prepare_stage(b, work, state, index, &d, error), "prepare stage");
            return b.stages.back().memo_id;
        };
        check(b.desc_samples.size() == 2 && b.desc_samples.front().upload && !b.stages.back().memo_id,
              "first upload uncached");
        const auto fs = issue(1);
        check(fs && !b.desc_samples.back().upload, "one upload");
        b.mark_rendered(kTargetBytes + 0x8000);
        check(issue(1) == fs && b.desc_samples.size() == 2, "reuse across target switch");

        auto bind = [&](uint32_t kind, uint64_t addr, uint64_t size) {
            BindBuffer binding{kind, 0, 0, 0, addr, size};
            CompactOp compact{};
            compact.code = kNvnOpBindBuffer;
            std::memcpy(compact.data, &binding, sizeof(compact.data));
            check(backend.prepare(b, queue, compact, stream, error), "compact bind");
        };
        const auto pipe = b.pipe_rev;
        auto& cache = b.prep_cache;
        for (auto addr : {kVertices, kVertices + 256}) {
            bind(2, addr, 40);
            check(b.pipe_rev == pipe && cache.gfx_vb_mask == state.bindings.vb_mask &&
                  backend.validate_render(b, b.work.back(), state, op, cache.gfx_in_mask, error), "VB rebind");
        }
        bind(2, 0, 0);
        check(cache.gfx_vb_mask != state.bindings.vb_mask &&
              backend.validate_render(b, b.work.back(), state, op, cache.gfx_in_mask, error) &&
              !cache.gfx_vb_mask, "unbind validates constant input");
        error.clear();

        auto shader = std::make_shared<asagiri_vk::CachedShader>();
        shader->uid = 100;
        shader->bindings.uses_bank0 = shader->bindings.memo_eligible = true;
        shader->bindings.entries = {{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, ASAGIRI_BINDING_CB, 0, 2048, 0, 0}};
        b.program_slot({kProgram, 1, 0, 1}).shader = shader.get();
        bind(1, bank, 64);
        const auto vs = issue(0);
        const auto rev = b.ssbo_bind_rev;
        bind(1, bank, 64);
        check(vs && b.ssbo_bind_rev == rev && issue(0) == vs, "bank zero hit");
        bind(1, bank + 256, 32);
        check(b.ssbo_bind_rev == rev + 1 && issue(0) != vs, "SSBO changes driver constants");
        uint32_t words[3];
        std::memcpy(words, cache.driver_cb.slice.mapped + 0x110, sizeof(words));
        check(words[0] == bank + 256 && words[1] == 0 && words[2] == 32, "new SSBO address and size");
        stage_spans(backend, b, f, info.callbacks);
        backend.finish(b, false);
        b.reset();
        check(!b.ssbo_bind_rev, "reset revision");

        b.plan.serial = 2;
        Bindings<8> layout{};
        layout.header = {sizeof(asagiri_binding_layout), kVersion, 1, 1, 8, sizeof(asagiri_binding_entry), 1, 1};
        auto& bytes = f.memory[bank];
        bytes.resize(4096);
        for (unsigned i = 0; i < 8; ++i) {
            layout.entries[i] = {34 + i, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, ASAGIRI_BINDING_TEX,
                                 3, i * 2, 0, (1u << 16) | (1u << 20)};
            bytes[i * 8] = uint8_t(i);
        }
        f.shaders[1].binding_layout = &layout;
        f.shaders[1].binding_layout_size = sizeof(layout);
        auto& active = state.bindings.active_program[1];
        active.program = kProgram + 1;
        b.objects.sparse[{ASAGIRI_OBJECT_PROGRAM, active.program, 1}] =
            std::make_shared<asagiri_objects::Payload>(f.programs[kProgram]);
        state.bindings.texture_pool = {};
        state.bindings.sampler_pool = {};
        state.bindings.set_buffer(0, 1, 0, bank, 4096);
        lookups = 0;
        const auto id = issue(1);
        check(id && lookups == 1, "one bank mapping");
        check(issue(1) == id && lookups == 1, "consecutive hit skips handle reads");
        sparse = true;
        // Force both caches cold against the synthetic sparse mapping.
        for (auto& last : b.last_stage_hit[1].entries) { last.epoch = 0; }
        b.ubo_page_cache.fill({});
        lookups = 0;
        check(issue(1) == id && lookups == 10, "sparse words match");
        sparse = false;
        check(b.plan.write({bank + 4, 4}, error), "write between handles");
        lookups = 0;
        check(issue(1) == id && lookups == 9, "write between handles");
        check(b.plan.write({bank + 8, 4}, error), "write handle");
        Work work;
        check(!backend.prepare_stage(b, work, state, 1, &d, error) &&
              error == "indirect descriptor depends on GPU-written bytes", "stale handle");
        error.clear();
        b.plan.owned.clear();
        shader->key.stage = 1;
        shader->bindings.indexed_tables = {{117, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 256,
                                             ASAGIRI_BINDING_TEX, 3, 0, 0, 1u << 19}};
        for (unsigned i = 0; i < 260; ++i) { bytes[i] = uint8_t(i); }
        auto indexed = [&](Stage& stage, bool ok) {
            stage.shader = shader.get();
            unsigned calls = 0;
            auto word = [&](uint32_t, uint64_t off) {
                ++calls;
                uint32_t v;
                std::memcpy(&v, bytes.data() + off * 4, 4);
                return v;
            };
            check(backend.prepare_indexed(b, stage, state, word, error) == ok, "indexed result");
            check(bool(calls) == sparse, "indexed mapping");
        };
        for (unsigned size : {256, 260}) {
            state.bindings.set_buffer(0, 1, 0, bank, size);
            Stage fast{}, slow{};
            indexed(fast, true);
            sparse = true;
            indexed(slow, true);
            sparse = false;
            auto& a = b.indexed_stages.at(fast.indexed_stage);
            auto& bdata = b.indexed_stages.at(slow.indexed_stage);
            check(!std::memcmp(a.texmap.mapped, bdata.texmap.mapped, a.texmap.size) &&
                  !std::memcmp(a.funcs.mapped, bdata.funcs.mapped, a.funcs.size), "unaligned table parity");
        }
        state.bindings.set_buffer(0, 1, 0, bank, 4096);
        auto extra = shader->bindings.indexed_tables.front();
        extra.source_offset = 256;
        shader->bindings.indexed_tables.push_back(extra);
        Stage overflow{};
        indexed(overflow, false);
        check(error == "indexed texture tables exceed 256 unique descriptors", "indexed overflow");
        backend.finish(b, false);
    }
};
} // namespace asagiri_res

int main() {
    asagiri_res::retire_ranges();
    asagiri_res::reader_shutdown();
    Fixture f;
    asagiri_res::check(f.init(), "fixture");
    setup(f);
    asagiri_res::PrepareTest::run(f);
    setup(f);
    f.textures[kTarget + 1] = f.textures[kTarget];
    f.textures[kTarget + 1].address += 0x8000;
    auto list = draw(0, kFloat);
    Words again(list.end() - 14, list.end());
    list.insert(list.end(), again.begin(), again.end());
    Words target(list.begin(), list.begin() + 132);
    target[6] = kTarget + 1;
    list.insert(list.end(), target.begin(), target.end());
    list.insert(list.end(), again.begin(), again.end());
    target[6] = kTarget;
    list.insert(list.end(), target.begin(), target.end());
    list.insert(list.end(), again.begin(), again.end());
    asagiri_res::check(f.submit(list, kTarget) && verify(f, 0), "cross-pass pixels");
}
