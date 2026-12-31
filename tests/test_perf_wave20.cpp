// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "backend.h"
#include "textured_fixture.h"

#include <cstdlib>


#define CHECK(...) do { if (!(__VA_ARGS__)) { \
    std::fprintf(stderr, "wave20 line %d: %s\n", __LINE__, #__VA_ARGS__); std::abort(); \
} } while (false)

namespace {
using namespace asagiri_res;

void dense_binds(Fixture& f) {
    auto backend = std::make_unique<Backend>();
    asagiri_objects::Cache objects;
    asagiri_create_info info{};
    backend->init(f.ctx.device, f.ctx.vk.loader, info, objects);
    auto full = std::make_unique<Batch>(), fast = std::make_unique<Batch>();
    auto reference = std::make_unique<QueueState>();
    auto replay = std::make_unique<State>(), expected = std::make_unique<State>();
    auto profile = std::make_unique<Profile>();
    fast->plan.profile = profile.get();
    DecodedStream a, b;
    std::string error;
    auto decode = [&](const Words& list, DecodedStream& stream, ProgramDecode mode) {
        return decode_command_stream_append(reinterpret_cast<const uint8_t*>(list.data()), list.size() * 4,
                                            stream, error, nullptr, mode);
    };
    uint32_t seed = 17;
    auto next = [&] { return (seed = seed * 1664525 + 1013904223) >> 8; };
    for (unsigned round = 0; round < 250; ++round) {
        Words list;
        for (unsigned i = 0; i < 100; ++i) {
            if (i && i < 99 && next() % 8 == 0) {
                list.insert(list.end(), {kNvnOpSetAlphaRef, 8, 8, 0, bits(0.5f), 0});
                continue;
            }
            const auto kind = next() % 4;
            list.insert(list.end(), {kNvnOpBindBuffer, 32, 32, 0, kind, kind == 3 ? 0 : next() % 6,
                                     next() % (kind == 3 ? 4 : 16), 0, next(), 1, next() % 8 * 16, 0});
        }
        CHECK(decode(list, a, ProgramDecode::Full) && decode(list, b, ProgramDecode::Submission));
        CHECK(b.ops[b.lists.back().op_begin].offset == 0 && b.ops.back().code == kBindBufferRun);
        size_t index = a.lists.back().op_begin;
        for (auto& op : std::span(b.ops).subspan(b.lists.back().op_begin)) {
            CHECK(op.offset == a.ops[index].offset);
            if (op.code != kBindBufferRun) { CHECK(op.code == a.ops[index++].code); continue; }
            const auto [first, count] = op.bind_run;
            for (auto& bind : std::span(b.binds).subspan(first, count)) {
                const auto& src = a.ops[index++];
                CHECK(src.code == kNvnOpBindBuffer);
                BindBuffer old{};
                std::memcpy(static_cast<void*>(&old), src.data, sizeof(src.data));
                CHECK(bind.kind == old.kind && bind.stage == old.stage && bind.slot == old.slot &&
                      bind.addr == old.addr && bind.size == old.size);
            }
        }
        CHECK(index == a.ops.size());
        CHECK(!backend->prepare_stream(*full, *reference, a, a.lists.back(), error));
        CHECK(!backend->prepare_stream(*fast, backend->queue, b, b.lists.back(), error));
        auto same = [](const State& x, const State& y) {
            CHECK(x.bindings == y.bindings && x.dirty_mask == y.dirty_mask && x.vb_dirty_mask == y.vb_dirty_mask);
        };
        same(reference->state, backend->queue.state);
        CHECK(full->ssbo_bind_rev == fast->ssbo_bind_rev);
        CHECK(backend->record(*full, VK_NULL_HANDLE, *expected, a, a.lists.back(), error));
        CHECK(backend->record(*fast, VK_NULL_HANDLE, *replay, b, b.lists.back(), error));
        same(*expected, *replay);
    }
    CHECK(fast->prof_prep_ops == 25000 && fast->prof_run_binds == b.binds.size() && fast->prof_bind_runs >= 250);
    const auto saved = b.binds.size();
    Words bad{kNvnOpBindBuffer, 32, 32, 0, 0, 0, 1, 0, 64, 0, 16, 0,
              kNvnOpBindBuffer, 56, 32, 24, 1, 0, 1, 0, 64, 0, 16, 0, 123, 24, 0, 0, 0, 0};
    CHECK(!decode(bad, a, ProgramDecode::Full));
    const auto reason = error;
    CHECK(!decode(bad, b, ProgramDecode::Submission) && error == reason && saved == b.binds.size());
    b.clear();
    CHECK(b.binds.empty());
}
} // namespace

int main() {
    auto f = std::make_unique<Fixture>();
    CHECK(f->init());
    setup(*f);
    dense_binds(*f);
    CHECK(f->submit(draw(0, kScaled), kTarget) && verify(*f, 0));
}
