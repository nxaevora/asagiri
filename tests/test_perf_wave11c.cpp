// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "backend.h"
#include "increment_fixture.h"
#include "textured_fixture.h"

#include <cstdlib>

namespace asagiri_res {
namespace {
std::string error;
void check(bool ok, const char* why) {
    if (!ok) { std::fprintf(stderr, "wave11c: %s (%s)\n", why, error.c_str()); std::abort(); }
}

constexpr uint32_t kBank = 0x400000;
unsigned page_calls, exact_calls;

void variants_and_dispatch(Fixture& f) {
    // Reinterpret the same XY float bits through signed and unsigned vertex interfaces.
    // Repeat one interface and return to it after selecting the original shader.
    Words list;
    for (const auto format : {0x17u, 0x17u, 0x18u, kFloat.format, 0x17u}) {
        const auto ops = draw(0, {format, kVertices, 8});
        list.insert(list.end(), ops.begin(), ops.end());
    }
    check(f.submit(list, kTarget) && verify(f, 0), "T8 specialized vertex variants");
    increment::setup(f);
    auto compute = increment::commands(true);
    auto again = increment::commands(false);
    compute.insert(compute.end(), again.begin(), again.end());
    const asagiri_range range{sizeof(range), kVersion, increment::kBuffer, increment::kBytes};
    check(f.submit(compute) && asagiri_range_need_read(f.instance, &range) == ASAGIRI_RESULT_OK, "T8 dispatch");
    for (uint32_t i = 0; i < increment::kCount; ++i) {
        uint32_t value;
        std::memcpy(&value, f.memory[increment::kBuffer].data() + 4 * i, 4);
        check(value == 4 * (i + 17), "T8 dispatch readback");
    }
}
} // namespace

struct PrepareTest {
    asagiri_objects::Cache objects;
    Backend backend;
    Batch b;
    State state{};
    Draw d{};

    explicit PrepareTest(Fixture& f) {
        asagiri_create_info info{};
        info.host_memory_type_index = f.host_type;
        info.user_data = &f;
        info.callbacks.object_find = Fixture::object;
        info.callbacks.memory_find = [](void* user, uint64_t addr, uint64_t size) -> void* {
            if (addr >= kBank) { ++(size == 4096 ? page_calls : exact_calls); }
            return Fixture::find(user, addr, size);
        };
        backend.init(f.ctx.device, f.ctx.vk.loader, info, objects);
        b.plan.serial = 1;
    }
    ~PrepareTest() {
        backend.finish(b, false);
        backend.staging.discard_submission(b.plan.serial);
    }

    asagiri_vk::CachedShader* program(uint64_t address) {
        asagiri_program_desc desc{};
        desc.stage_mask = desc.set_ns = 1;
        b.objects.sparse[{ASAGIRI_OBJECT_PROGRAM, address, 1}] = std::make_shared<asagiri_objects::Payload>(desc);
        auto shader = std::make_shared<asagiri_vk::CachedShader>();
        shader->key = {address, 1, 0, 1};
        shader->uid = address;
        b.shaders.emplace(shader->key, shader);
        return shader.get();
    }

    Stage& issue(uint64_t address = kProgram) {
        state.bindings.active_program[0] = {address, 1, 1, 1, 1};
        Work work;
        check(backend.prepare_stage(b, work, state, 0, &d, error), "prepare stage");
        return b.stages.back();
    }

    void collisions() {
        auto setup_driver = [&] {
            auto& meta = program(kProgram)->bindings;
            meta.memo_eligible = meta.uses_bank0 = true;
            meta.entries = {{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, ASAGIRI_BINDING_CB, 0, 2048, 0, 0}};
        };
        setup_driver();
        state.bindings.set_buffer(1, 0, 0, kBank, 256);
        d.kind = asagiri_vk::kDrawKindBaseVertex;
        // Cancel the packed draw base with the next word. Distinct keys then have identical full hashes.
        constexpr uint64_t factor = 0x9e3779b185ebca87ull;
        auto collide = [&](uint32_t base) {
            d.base_vertex = base;
            b.ssbo_bind_rev = (kProgram * factor * factor ^ (uint64_t(base) << 32)) * factor - 1;
            return issue().memo_id;
        };
        const auto first = collide(1);
        const auto second = collide(2);
        check(first && second && first != second && collide(1) == first && collide(2) == second,
              "T7 full hash collision preserves both keys");
        auto& table = backend.persist_stage_memo_[0];
        check(table.size() == 4096 && table[0].hash == 0 && table[1].hash == 0 &&
              table[0].key_words == 4 && table[1].key_begin == 4 && backend.transient_keys_.keys.size() == 8,
              "T7 compact arena");
        const auto third = collide(3);
        const auto fourth = collide(4);
        check(third != first && third != second && fourth != third && collide(1) == first &&
              collide(2) == second && collide(3) == third && collide(4) == fourth, "T7 all four ways resident");
        const auto fifth = collide(5);
        check(collide(2) == second && collide(1) != first && collide(3) == third && collide(5) == fifth,
              "T7 round-robin eviction");
        --table[0].key_words;
        check(collide(5) != fifth, "T7 key length mismatch");
        const auto cap = backend.transient_keys_.keys.capacity();
        const auto epoch = b.stage_memo_epoch;
        backend.staging.discard_submission(1);
        b.reset();
        b.plan.serial = 2;
        backend.begin_prepare(b);
        check(backend.transient_keys_.keys.empty() && backend.transient_keys_.keys.capacity() == cap && b.stage_memo_epoch != epoch,
              "T7 reset retains key arena");
        setup_driver();
        check(collide(1) == kMaxPersistMemoIds + 1 && backend.transient_keys_.keys.size() == 4, "T7 stale keys ignored");
    }

    void programs() {
        auto* a = program(kProgram);
        auto* other = program(kProgram + 1);
        for (auto* shader : {a, other}) {
            shader->bindings.entries = {{2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, ASAGIRI_BINDING_CB, 2, 256, 0, 0}};
        }
        asagiri_op::BindProgram bind{};
        bind.program = kProgram;
        bind.set_ns = bind.generation = bind.program_mask = 1;
        check(backend.capture_op(b, {kNvnOpBindProgram, bind}, error), "T8 capture");
        ++bind.set_ns;
        check(!backend.capture_op(b, {kNvnOpBindProgram, bind}, error) &&
              error == "recorded program revision or stage mask mismatch", "T8 revalidate warm pin");
        error.clear();
        check(issue().shader == a, "T8 base");
        const auto slice = b.prep_cache.cb2[0].slice;
        check(issue(kProgram + 1).shader == other && b.program_cache.size() == 512 &&
              b.program_slot(a->key).shader == a && b.program_slot(other->key).shader == other,
              "T8 program switch retains both slots");
        check(issue().shader == a && b.shaders.at(a->key).use_count() == 1 &&
              b.shaders.at(other->key).use_count() == 1, "T8 stage borrows shader");
        for (auto& desc : b.descriptors) {
            check(desc.host.buffer == slice.buffer && desc.host.offset == slice.offset, "T8 CB2 across programs");
        }
        ++state.bindings.cb2_rev[0];
        issue();
        check(b.prep_cache.cb2[0].slice.mapped != slice.mapped, "T8 changed CB2");
    }

    void samples() {
        auto& meta = program(kProgram)->bindings;
        meta.entries = {{34, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, ASAGIRI_BINDING_TEX, 2, 8, 0, 1u << 16}};
        state.bindings.texture_pool = {kTexPool, 1};
        state.bindings.sampler_pool = {kSamplerPool, 1};
        auto use = [&](uint32_t handle) {
            state.bindings.cb2_words[0][8] = handle;
            return issue().descriptors.view(b.descriptors).front().sample_index;
        };
        constexpr uint32_t handle = (1u << 20) | 1;
        const auto first = use(handle);
        const auto view = use(handle);
        check(first != view && b.desc_samples.size() == 2 && b.desc_samples[first].upload &&
              !b.desc_samples[first].cache_id && !b.desc_samples[view].upload && b.desc_samples[view].cache_id &&
              use(handle) == view && b.desc_samples.size() == 2, "T9 share only upload-free sample");
        for (unsigned i = 2; i < 80; ++i) { use(i); }
        check(use(handle) == view && b.desc_samples.size() == 80, "T9 growth preserves sample index");
        const auto epoch = backend.persist_samples_.gen();
        backend.persist_samples_.clear();
        check(backend.persist_samples_.gen() != epoch && !backend.persist_samples_.size() &&
              use(handle) != view && b.desc_samples.size() == 81, "T9 epoch invalidation");
    }

    void revalidation(Fixture& f) {
        auto& meta = program(kProgram)->bindings;
        meta.entries = {{34, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, ASAGIRI_BINDING_TEX, 2, 8, 0, 1u << 16}};
        meta.memo_eligible = meta.uses_tex = meta.uses_bank2 = true;
        state.bindings.texture_pool = {kTexPool, 1};
        state.bindings.sampler_pool = {kSamplerPool, 1};
        state.bindings.cb2_words[0][8] = (1u << 20) | 1;
        check(!issue().memo_id, "T4 upload");
        const auto id = issue().memo_id;
        const auto count = b.desc_samples.size();
        check(id && b.plan.write({kBank, 4}, error) && issue().memo_id == id, "T4 disjoint memo hit");
        ++state.bindings.cb2_rev[0]; // Force just the stage to miss.
        const auto next = issue().memo_id;
        check(next != id && b.desc_samples.size() == count, "T4 disjoint sample hit");
        check(b.plan.write({kTexTable + 32, 4}, error) && issue().memo_id != next &&
              b.desc_samples.size() == count + 1, "T4 recheck texture and stage on overlap");

        auto& cb = program(kProgram + 1)->bindings;
        cb.entries = {{3, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, ASAGIRI_BINDING_CB, 3, 32, 0, 0}};
        cb.memo_eligible = true;
        cb.static_ubo_mask = 1;
        f.memory[kBank].resize(4096);
        state.bindings.set_buffer(0, 0, 0, kBank + 8, 32);
        const auto padded_id = issue(kProgram + 1).memo_id;
        check(padded_id && issue(kProgram + 1).memo_id == padded_id &&
              b.plan.write({kBank + 256, 4}, error) && issue(kProgram + 1).memo_id == padded_id,
              "T4 static padded UBO survives disjoint writes");
        check(b.plan.write({kBank + 8, 4}, error) && issue(kProgram + 1).memo_id != padded_id,
              "T4 static padded UBO veto on overlap");
    }

    void crossing(Fixture& f, bool split) {
        auto& meta = program(kProgram)->bindings;
        for (unsigned i = 0; i < 2; ++i) {
            meta.entries.push_back({34 + i, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, ASAGIRI_BINDING_TEX,
                                    3, 1023 + i, 0, (1u << 16) | (1u << 20)});
            meta.memo_tex[i] = {3, 1023 + i, 0, 0, false, 0};
        }
        meta.memo_eligible = meta.memo_tex_handles = meta.uses_tex = true;
        meta.memo_tex_count = 2;
        meta.memo_tex_bank_count = 1;
        meta.memo_tex_banks[0] = {3, 1023, 1024};
        auto& bytes = f.memory[kBank];
        bytes.resize(8192);
        bytes[4092] = 37;
        if (split) {
            f.memory[kBank + 4096].assign(4096, 0);
            f.memory[kBank + 4096][0] = 81;
        } else {
            f.memory.erase(kBank + 4096);
            bytes[4096] = 81;
        }
        f.split = split;
        page_calls = exact_calls = 0;
        state.bindings.set_buffer(0, 0, 0, kBank, 8192);
        const auto id = issue().memo_id;
        check(id && issue().memo_id == id && backend.persist_keys_.keys.at(2) == (uint64_t{81} << 32 | 37),
              "T6 identical packed handles across page boundary");
        check(page_calls == 2 && (split ? exact_calls == 3 : !exact_calls), "T6 fast hit skips second read");
        // A stale index must fall back to re-reading the split handle words.
        auto& last = b.last_stage_hit[0].lookup(kProgram);
        ++last.memo_id;
        check(issue().memo_id == id && last.memo_id == id && page_calls == 2 &&
              (split ? exact_calls == 6 : !exact_calls), "T6 stale ID, cached pair or exact fallback");
        check(b.plan.write({kBank + 4096, 4}, error), "T6 second page becomes owned");
        Work work;
        check(!backend.prepare_stage(b, work, state, 0, &d, error) &&
              error == "indirect descriptor depends on GPU-written bytes", "T6 second page invalidation");
        error.clear();
        f.split = false;
    }

    void pages(Fixture& f) {
        page_calls = exact_calls = 0;
        auto& meta = program(kProgram)->bindings;
        meta.entries = {{34, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, ASAGIRI_BINDING_TEX,
                         3, 3, 0, (1u << 16) | (1u << 20)}};
        meta.memo_eligible = meta.memo_tex_handles = meta.uses_tex = true;
        meta.memo_tex_count = meta.memo_tex_bank_count = 1;
        meta.memo_tex_banks[0] = {3, 3, 3};
        meta.memo_tex[0] = {3, 3, 0, 0, false, 0};
        f.memory[kBank].resize(4096);
        f.memory[kBank + 4096].resize(64);
        f.memory[kBank][12] = f.memory[kBank + 4096][12] = 1;
        state.bindings.set_buffer(0, 0, 0, kBank, 4096);
        const auto id = issue().memo_id;
        check(id && issue().memo_id == id && page_calls == 1 && !exact_calls, "T10 single page mapping");
        state.bindings.set_buffer(0, 0, 0, kBank + 4096, 64);
        check(issue().memo_id == id && page_calls == 2 && exact_calls == 1, "T10 partial mapping fallback");
        state.bindings.set_buffer(0, 0, 0, kBank, 4096);
        check(b.plan.write({kBank + 64, 4}, error) && issue().memo_id == id && page_calls == 2 && exact_calls == 1,
              "T10 exact read on partially GPU-written page");
        check(b.plan.write({kBank + 12, 4}, error), "T10 write handle");
        Work work;
        check(!backend.prepare_stage(b, work, state, 0, &d, error) &&
              error == "indirect descriptor depends on GPU-written bytes", "T10 stale handle refused before hit");
    }
};
} // namespace asagiri_res

int main() {
    using namespace asagiri_res;
    Fixture f;
    check(f.init(), "fixture");
    setup(f);
    PrepareTest(f).collisions();
    PrepareTest(f).programs();
    variants_and_dispatch(f);
    PrepareTest(f).samples();
    PrepareTest(f).revalidation(f);
    PrepareTest(f).pages(f);
    PrepareTest(f).crossing(f, false);
    PrepareTest(f).crossing(f, true);
}
