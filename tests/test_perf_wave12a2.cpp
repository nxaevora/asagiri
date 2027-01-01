// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "backend.h"
#include "textured_fixture.h"

#include <cstdlib>

namespace asagiri_res {
namespace {
std::string error;

void check(bool ok, const char* why) {
    if (!ok) { std::fprintf(stderr, "wave12a2: %s (%s)\n", why, error.c_str()); std::abort(); }
}

Words command(uint32_t op, const Words& raw, const Words& native = {}) {
    const auto r = uint32_t(raw.size() * 4), n = uint32_t(native.size() * 4);
    Words list{op, r + n, r, n};
    list.insert(list.end(), raw.begin(), raw.end());
    list.insert(list.end(), native.begin(), native.end());
    return list;
}

Words bind(uint32_t kind, uint32_t value, uint32_t target = 0) {
    Words native{kNativeVersion, 56, kind, target, value};
    native.resize(14);
    return command(kNvnOpBindState, {kind, 1, 0, 0, 0, 0, 0, 0}, native);
}

Words attrib(uint32_t slot) {
    Words raw(18);
    raw[0] = 1;
    return command(kNvnOpBindVertexAttrib, raw, {kNativeVersion, 24, 1, kFloat.format, 0, slot});
}

Words streams(uint32_t stride, uint32_t count = 1) {
    Words raw(34);
    raw[0] = count;
    raw[1] = stride;
    return command(kNvnOpBindVertexStream, raw);
}

Words program(bool packet, uint32_t ns = 1) {
    Words raw{kProgram, 0, ns, 0, 3, 3, packet ? 4u : 0u, 0, 0x200301c0, 0, 0, 40};
    raw.resize(744 / 4);
    Words native{kNativeVersion, 152, kProgram, 0, 1, 3, ns, 0, 3, 1};
    native.resize(152 / 4);
    native[(40 + 56) / 4] = 1;
    native[(40 + 64) / 4] = 24;
    return command(kNvnOpBindProgram, raw, native);
}

bool append(DecodedStream& stream, const Words& list) {
    return decode_command_stream_append(reinterpret_cast<const uint8_t*>(list.data()), list.size() * 4, stream, error);
}

DecodeResult reference(const Words& list) {
    return decode_command_list(reinterpret_cast<const uint8_t*>(list.data()), list.size() * 4);
}

void segmented() {
    Words all;
    DecodedStream split;
    unsigned ops_growth = 0, arena_growth = 0;
    for (unsigned i = 0; i < 64; ++i) {
        auto segment = streams(4 * (i + 1));
        const auto a = attrib(i & 15);
        const auto d = command(kNvnOpDraw, {0, 4, 0, 3, 0, 0, i, 0, 0, 1});
        segment.insert(segment.end(), a.begin(), a.end());
        segment.insert(segment.end(), d.begin(), d.end());
        const auto ops_cap = split.ops.capacity(), arena_cap = split.arena.capacity();
        check(append(split, segment), "T7 segment");
        ops_growth += ops_cap != split.ops.capacity();
        arena_growth += arena_cap != split.arena.capacity();
        all.insert(all.end(), segment.begin(), segment.end());
    }
    check(ops_growth <= 8 && arena_growth <= 8, "T7 geometric growth");
    DecodedStream one;
    one.reserve_bytes(all.size() * 4);
    check(append(one, all) && one.ops.size() == split.ops.size() && one.arena == split.arena,
          "T7 identical arena");
    auto compare = [&] {
        check(split.lists.size() == 64 && split.ops.size() == one.ops.size() && split.arena == one.arena,
              "T7 segmented sizes");
        for (unsigned i = 0; i < 64; ++i) {
            const auto list = split.lists[i];
            check(list.op_begin == 3 * i && list.op_count == 3, "T7 list ranges");
            for (unsigned j = 0; j < 3; ++j) {
                auto op = split.ops[3 * i + j];
                // Diagnostic offsets are relative to each list's first byte.
                op.offset += one.ops[3 * i].offset;
                // The unused end of the inline byte array is not a decoded field.
                const auto payload = j == 2 ? sizeof(Draw) : sizeof(CompactOp::Ref);
                check(!std::memcmp(&op, &one.ops[3 * i + j], offsetof(CompactOp, data) + payload),
                      "T7 byte-identical headers and payloads");
            }
        }
    };
    compare();
    auto bad = streams(8);
    bad.insert(bad.end(), {kNvnOpBindVertexAttrib, 8, 8, 0, 1, 0});
    const auto expected = reference(bad);
    check(!append(split, bad) && split.status == expected.code && error == expected.error &&
          error.find("152") != std::string::npos, "T7 late diagnostic");
    compare();
    check(append(split, streams(4)) && split.lists.back().op_begin == one.ops.size() &&
          split.ops.back().arena.word == one.arena.size(), "T7 append after rollback");
}
} // namespace

struct PrepareTest {
    asagiri_objects::Cache objects;
    Backend backend;
    Batch batch;
    QueueState q;
    State reference_state{}, recorded{};

    explicit PrepareTest(Fixture& f) {
        asagiri_create_info info{};
        info.host_memory_type_index = f.host_type;
        info.user_data = &f;
        info.callbacks.object_find = Fixture::object;
        info.callbacks.memory_find = Fixture::find;
        backend.init(f.ctx.device, f.ctx.vk.loader, info, objects);
        batch.plan.serial = 1;
    }

    void state(const Words& list, bool change, bool vertex = false) {
        const auto decoded = reference(list);
        DecodedStream stream;
        check(decoded.code == DecodeResultCode::Ok && append(stream, list), "T5 valid state");
        const auto rev = batch.pipe_rev;
        auto& s = q.state;
        const auto layout = s.vertex_layout_rev, fixed = s.fixed_state_rev;
        s.dirty_mask = recorded.dirty_mask = reference_state.dirty_mask = 0;
        s.dynamic_dirty_mask = recorded.dynamic_dirty_mask = reference_state.dynamic_dirty_mask = 0;
        asagiri_vk::update_queue_state(reference_state, decoded.ops.front());
        check(backend.prepare(batch, q, stream.ops.front(), stream, error), "T5 prepare state");
        check(batch.pipe_rev == rev + change, "T5 pipe_rev first/changed binds only");
        check(s.vertex_layout_rev == layout + (vertex && change) && s.fixed_state_rev == fixed + (!vertex && change),
              "T5 revisions");
        check(s.dirty_mask == (change ? vertex ? asagiri_vk::kDirtyVertexLayout : asagiri_vk::kDirtyFixedState : 0),
              "T5 changed state only");
        check(backend.record(batch, {}, recorded, stream, stream.lists.front(), error), "T5 record state");
        for (const auto* actual : {&s, &recorded}) {
            check(actual->dirty_mask == reference_state.dirty_mask &&
                  actual->dynamic_dirty_mask == reference_state.dynamic_dirty_mask &&
                  actual->fixed_state_rev == reference_state.fixed_state_rev &&
                  actual->vertex_layout_rev == reference_state.vertex_layout_rev &&
                  !std::memcmp(&actual->pipeline.vertex_layout, &reference_state.pipeline.vertex_layout,
                               sizeof(actual->pipeline.vertex_layout)) &&
                  actual->pipeline.bind_state[0].alpha_test == reference_state.pipeline.bind_state[0].alpha_test &&
                  actual->pipeline.bind_state[2].target == reference_state.pipeline.bind_state[2].target &&
                  actual->pipeline.blend_targets[3].advanced_mode == reference_state.pipeline.blend_targets[3].advanced_mode,
                  "T5 expanded/compact parity");
        }
    }

    void commands(bool xfb) {
        state(bind(0, 0), true);
        state(bind(0, 0), false);
        state(bind(0, 1), true);
        state(bind(2, 0, 3), true);
        state(bind(2, 1, 1), true);
        state(bind(2, 0, 3), false);
        state(bind(2, 1, 3), true);
        state(attrib(0), true, true);
        state(attrib(0), false, true);
        state(attrib(1), true, true);
        state(streams(8), true, true);
        state(streams(8), false, true);
        state(streams(16), true, true);

        auto run = [&](const Words& list, const char* reason = nullptr) {
            DecodedStream stream;
            check(append(stream, list), "T5 decode");
            const auto ok = backend.prepare(batch, q, stream.ops.front(), stream, error);
            check(reason ? !ok && error == reason : ok, "T5 exact prepare result");
        };
        for (bool packet : {false, true}) {
            const auto list = program(packet);
            const auto ref = reference(list);
            check(ref.code == DecodeResultCode::Ok && backend.capture_op(batch, ref.ops.front(), error), "T5 program");
            asagiri_vk::update_queue_state(reference_state, ref.ops.front());
            run(list);
            const auto& b = q.state.bindings.active_program[1];
            check(b.program == reference_state.bindings.active_program[1].program && b.generation == 1 &&
                  b.set_ns == 1 && b.program_mask == 3 && b.stage_mask == 3 &&
                  q.feedback_stride == (packet ? 40u : 24u), "T5 native and legacy stride precedence");
        }
        const auto mismatch = program(false, 2);
        check(!backend.capture_op(batch, reference(mismatch).ops.front(), error), "T5 program revision error");
        const auto stale = error;
        run(mismatch, stale.c_str());
        const auto bad_streams = streams(16, 17);
        const auto expected = asagiri_vk::validate_submission_op({}, reference(bad_streams).ops.front());
        run(bad_streams, expected.error.c_str());
        run(command(kNvnOpDraw, {7, 4, 0, 3, 0, 0, 0, 0, 0, 1}), "unsupported draw kind or index format");
        run(command(kNvnOpReportCounter, {15, 0, 0, 0}), "invalid device buffer span");
        run(command(kNvnOpReportCounter, {15, 0, 0x8100, 0}));
        check(batch.plan.writes.back().inline_immediate && batch.plan.writes.back().inline_len == 16 &&
              batch.work.back().buffer.words[3] == 1000, "T5 report counter");
        run(command(kNvnOpReportValue, {42, 0, 0x8200, 0}));
        check(!batch.plan.writes.back().inline_immediate && batch.work.back().buffer.words[0] == 42,
              "T5 value report waits");
        run(command(kNvnOpResetCounter, {16, 0}));
        check(q.counters.reset_mask == 2, "T5 counter reset selector");
        if (xfb) {
            run(command(kNvnOpTransformFeedback, {0, 0, 3, 0}), "invalid transform feedback control address");
            run(command(kNvnOpTransformFeedback, {0, 0, 0x8300, 0}));
            check(q.capturing && batch.work.back().buffer.words[0] == 40, "T5 transform feedback stride");
            run(command(kNvnOpTransformFeedback, {1, 0, 0, 0}));
            check(!q.capturing, "T5 transform feedback end");
        }
        for (auto bad : {command(kNvnOpDraw, {0, 1}), bind(12, 1), command(kNvnOpBindVertexAttrib, {1, 0}),
                         command(kNvnOpBindVertexStream, {1, 0}), command(kNvnOpBindProgram, {1, 0}),
                         command(kNvnOpTransformFeedback, {4, 0, 0, 0}), command(kNvnOpReportCounter, {17, 0, 0, 0})}) {
            const auto ref = reference(bad);
            DecodedStream stream;
            check(!append(stream, bad) && ref.code == stream.status && ref.error == error && !error.empty(),
                  "T5 malformed differential");
        }
    }

    void vertex_cache() {
        auto& s = q.state;
        s.pipeline.raster.discard = 1;
        auto& layout = s.pipeline.vertex_layout;
        layout.attrib_count = 3;
        layout.attribs[0] = {1, kFloat.format, 0, 2};
        layout.attribs[1] = {1, kScaled.format, 0, 2};
        layout.attribs[2] = {1, kFloat.format, 0, 16};
        s.bindings.vb_mask = 4;
        Draw d{};
        d.mode = 4;
        auto validate = [&](uint32_t mask, uint16_t expected) {
            Work work;
            const bool ok = backend.validate_render(batch, work, s, d, mask, error);
            return expected == UINT16_MAX ? !ok && error == "invalid vertex stream" : ok && work.used_streams == expected;
        };
        check(validate(3, 4) && validate(3, 4), "T6 shared scaled and unscaled stream");
        // A synthetic invalid slot makes a redundant vertex reconstruction observable.
        layout.attribs[0].stream_index = 16;
        ++batch.pipe_rev;
        check(validate(3, 4), "T6 fixed state preserves input cache");
        s.bindings.vb_mask = 0;
        check(validate(3, UINT16_MAX), "T6 vb_mask miss");
        layout.attribs[0].stream_index = 2;
        check(validate(3, 0), "T6 unbound constant");
        check(validate(7, UINT16_MAX), "T6 in_mask miss");
        layout.attribs[2].stream_index = 3;
        s.bindings.vb_mask = 12;
        check(validate(7, 12), "T6 rebind");
        layout.attribs[0].stream_index = 16;
        ++s.vertex_layout_rev;
        check(validate(7, UINT16_MAX), "T6 vertex_layout_rev miss");
    }
};
} // namespace asagiri_res

int main() {
    using namespace asagiri_res;
    segmented();
    Fixture f;
    check(f.init(), "fixture");
    setup(f);
    PrepareTest(f).commands(f.ctx.vk.loader.has_transform_feedback);
    PrepareTest(f).vertex_cache();
    check(f.submit(draw(0, kFloat), kTarget) && verify(f, 0), "T5 compact draw readback");
}
