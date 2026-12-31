// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "backend.h"
#include "textured_fixture.h"

#include <cstdlib>

namespace asagiri_res {
namespace {
std::string error;
void check(bool ok, const char* why) {
    if (!ok) { std::fprintf(stderr, "wave10: %s (%s)\n", why, error.c_str()); std::abort(); }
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
        check(b.desc_samples.size() == 1 && b.desc_samples.front().upload && !b.stages.back().memo_id,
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
        cache.programs[0].shader = shader;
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
        b.objects[{ASAGIRI_OBJECT_PROGRAM, active.program, 1}] =
            std::make_shared<asagiri_objects::Payload>(f.programs[kProgram]);
        state.bindings.texture_pool = {};
        state.bindings.sampler_pool = {};
        state.bindings.set_buffer(0, 1, 0, bank, 4096);
        lookups = 0;
        const auto id = issue(1);
        check(id && lookups == 1, "one bank mapping");
        sparse = true;
        lookups = 0;
        check(issue(1) == id && lookups == 9, "sparse words match");
        sparse = false;
        b.plan.owned.mark_gpu_written(bank + 4, 4);
        lookups = 0;
        check(issue(1) == id && lookups == 8, "write between handles");
        b.plan.owned.mark_gpu_written(bank + 8, 4);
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
            stage.shader = shader;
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
            check(!std::memcmp(fast.texmap.mapped, slow.texmap.mapped, fast.texmap.size) &&
                  !std::memcmp(fast.funcs.mapped, slow.funcs.mapped, fast.funcs.size), "unaligned table parity");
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
