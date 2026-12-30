// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "backend.h"
#include "textured_fixture.h"

#include <cstdlib>

namespace asagiri_res {
namespace {
std::string error;
void check(bool ok, const char* why) {
    if (!ok) { std::fprintf(stderr, "perf_wave6: %s (%s)\n", why, error.c_str()); std::abort(); }
}

void compact_ops(Backend& backend, const VulkanLoader& vk) {
    Batch batch;
    QueueState q;
    State ref{}, recorded{};
    DecodedStream stream;
    auto& c = stream.ops.emplace_back();
    auto run = [&](uint16_t code, const auto& payload) {
        static_assert(sizeof(payload) <= sizeof(c.data));
        c = {};
        c.code = code;
        std::memcpy(c.data, &payload, sizeof(payload));
        Op op;
        c.expand(stream, op);
        auto expected = asagiri_vk::validate_submission_op(vk.commands, op);
        const auto rev = batch.pipe_rev;
        q.state.dirty_mask = recorded.dirty_mask = ref.dirty_mask = 0;
        check(backend.prepare(batch, q, c, stream, error) == (expected.code == asagiri_vk::VkRecordResultCode::Ok),
              "compact validation");
        if (!expected.error.empty()) {
            check(expected.error == error && batch.pipe_rev == rev, "invalid state rejected");
            error.clear();
            return;
        }
        asagiri_vk::update_queue_state(ref, op);
        check(backend.record(batch, {}, recorded, stream, {0, 1}, error), "compact record");
        check(batch.pipe_rev == rev + (code == kNvnOpSetRaster && std::get<SetRaster>(op.value).which <= 3),
              "fixed state revision");
        for (auto* s : {&q.state, &recorded}) {
            check(s->dirty_mask == ref.dirty_mask &&
                  !std::memcmp(s->viewports, ref.viewports, sizeof(ref.viewports)) &&
                  !std::memcmp(s->scissors, ref.scissors, sizeof(ref.scissors)) &&
                  !std::memcmp(s->stencil, ref.stencil, sizeof(ref.stencil)) &&
                  !std::memcmp(s->blend_constants, ref.blend_constants, sizeof(ref.blend_constants)) &&
                  !std::memcmp(s->bindings.cb2_words, ref.bindings.cb2_words, sizeof(ref.bindings.cb2_words)) &&
                  !std::memcmp(s->bindings.cb2_rev, ref.bindings.cb2_rev, sizeof(ref.bindings.cb2_rev)) &&
                  s->pipeline.alpha_ref == ref.pipeline.alpha_ref &&
                  !std::memcmp(&s->pipeline.raster, &ref.pipeline.raster, sizeof(ref.pipeline.raster)), "state parity");
        }
    };
    for (unsigned i = 0; i < 32; ++i) {
        run(kNvnOpSetViewport, Viewport{i, 1, 2, i & 1 ? -2.f : 4.f, 4});
        run(kNvnOpSetScissor, Scissor{i, -2, 1, 5, i & 1 ? -1 : 4});
        run(kNvnOpSetStencil, Stencil{i % 4, i % 5, i});
        run(kNvnOpSetBlendColor, BlendColor{{i, 2, 3, 4}});
        run(kNvnOpSetAlphaRef, AlphaRef{i});
        run(kNvnOpSetDepthRange, DepthRange{i, 0, 0, i & 1 ? 0x40000000u : 0x3f800000u});
        run(kNvnOpBindTexture, BindTexture{i % 7, i, i + 1});
        run(kNvnOpSetRaster, i);
    }
}
} // namespace

struct PrepareTest {
    static void run(Fixture& f) {
        auto& vk = f.ctx.vk.loader;
        asagiri_create_info info{};
        info.host_memory_type_index = f.host_type;
        info.user_data = &f;
        info.callbacks.object_find = Fixture::object;
        info.callbacks.memory_find = Fixture::find;
        info.callbacks.shader_get = [](void* data, uint64_t, uint64_t, uint32_t stage, asagiri_shader* out) {
            *out = static_cast<Fixture*>(data)->shaders.at(stage);
            return ASAGIRI_RESULT_OK;
        };
        asagiri_objects::Cache objects;
        Backend backend;
        backend.init(f.ctx.device, vk, info, objects);
        compact_ops(backend, vk);
    }
};
} // namespace asagiri_res

int main() {
    Fixture f;
    asagiri_res::check(f.init(), "fixture");
    setup(f);
    asagiri_res::PrepareTest::run(f);
    auto list = draw(0, kFloat);
    Words again(list.end() - 14, list.end());
    for (unsigned i = 1; i < 20; ++i) { list.insert(list.end(), again.begin(), again.end()); }
    asagiri_res::check(f.submit(list, kTarget) && verify(f, 0), "twenty textured draws");
}
