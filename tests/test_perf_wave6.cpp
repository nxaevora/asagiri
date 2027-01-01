// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "backend.h"
#include "textured_fixture.h"
#include "record_counts.h"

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
            static const asagiri_vk::BindingTable unbound;
            const auto& cb2 = s == &recorded ? unbound : ref.bindings;
            const bool skipped = s == &recorded && code == kNvnOpBindTexture;
            check(s->dirty_mask == (skipped ? 0u : ref.dirty_mask) &&
                  std::equal(std::begin(s->viewports), std::end(s->viewports), ref.viewports,
                             [](const auto& a, const auto& b) {
                                 return a.has_viewport == b.has_viewport && a.x == b.x && a.y == b.y &&
                                        a.width == b.width && a.height == b.height &&
                                        a.min_depth == b.min_depth && a.max_depth == b.max_depth;
                             }) &&
                  !std::memcmp(s->has_scissor, ref.has_scissor, sizeof(ref.has_scissor)) &&
                  s->pipeline.depth_range_index == ref.pipeline.depth_range_index &&
                  s->pipeline.depth_range_mode == ref.pipeline.depth_range_mode &&
                  !std::memcmp(s->scissors, ref.scissors, sizeof(ref.scissors)) &&
                  !std::memcmp(s->stencil, ref.stencil, sizeof(ref.stencil)) &&
                  !std::memcmp(s->blend_constants, ref.blend_constants, sizeof(ref.blend_constants)) &&
                  !std::memcmp(s->bindings.cb2_words, cb2.cb2_words, sizeof(ref.bindings.cb2_words)) &&
                  !std::memcmp(s->bindings.cb2_rev, cb2.cb2_rev, sizeof(ref.bindings.cb2_rev)) &&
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
unsigned descriptor_reads;
void* lookup(void* user, uint64_t address, uint64_t size) {
    if ((address >= kTexTable && address < kTexTable + 128) ||
        (address >= kSamplerTable && address < kSamplerTable + 64)) { ++descriptor_reads; }
    return Fixture::find(user, address, size);
}

void rendered_target() {
    Fixture f;
    check(f.init(nullptr, Fixture::ready, lookup), "rendered fixture");
    setup(f);
    observe(f.instance);
    constexpr uint32_t dest = kTarget + 1;
    auto& target = f.textures[dest] = f.textures[kTarget];
    target.address += 0x10000;
    f.memory[target.address].resize(target.storage_size);
    auto& pool = f.pools[kTexPool];
    pool.entry_count = 4;
    pool.byte_size = 128;
    auto& table = f.memory[kTexTable];
    table.resize(128);
    std::memcpy(table.data() + 96, table.data() + 32, 32);
    uint32_t tic[8];
    std::memcpy(tic, table.data() + 32, sizeof(tic));
    tic[1] = kTargetBytes;
    tic[3] = kSide * 4 / 32;
    tic[4] = (1 << 23) | (kSide - 1);
    tic[5] = kSide - 1;
    std::memcpy(table.data() + 64, tic, sizeof(tic));
    auto source = draw(0, kFloat);
    Words again(source.end() - 14, source.end());
    auto sample = draw(0, kFloat);
    sample[6] = dest;
    for (size_t i = 0; i < sample.size(); i += 4 + sample[i + 1] / 4) {
        if (sample[i] == kNvnOpBindTexture) { sample[i + 6] = (1 << 20) | 2; }
    }
    auto pair = [&](unsigned n) {
        auto list = source;
        for (unsigned i = 1; i < n; ++i) { list.insert(list.end(), again.begin(), again.end()); }
        list.insert(list.end(), sample.begin(), sample.end());
        for (unsigned i = 1; i < n; ++i) { list.insert(list.end(), again.begin(), again.end()); }
        return list;
    };
    check(f.submit(pair(1), dest), "single rendered sample");
    auto expected = f.pixels;
    const auto updates = counts.update;
    counts = {};
    descriptor_reads = 0;
    check(f.submit(pair(10), dest) && f.pixels == expected, "repeat rendered sample pixels");
    check(updates && counts.update == 0 && descriptor_reads == 4, "reuse across repeated targets");

    auto list = pair(1);
    for (unsigned i = 0; i < 20; ++i) {
        const unsigned slot = i % 3 + 1;
        const unsigned address = 0x700000 + i * 256;
        f.memory[address] = f.memory[kUniform];
        list.insert(list.end(), {kNvnOpBindBuffer, 32, 32, 0, 0, 0, 0, 0, address, 0, 16, 0});
        list.insert(list.end(), {kNvnOpBindTexture, 24, 24, 0, 1, 0, (1 << 20) | slot, 0, 0, 0});
        list.insert(list.end(), again.begin(), again.end());
    }
    descriptor_reads = 0;
    check(f.submit(list, dest) && descriptor_reads == 6, "three samples across twenty distinct uniforms");
}

void reports(Fixture& f) {
    constexpr uint32_t base = 0x900000;
    auto& bytes = f.memory[base];
    bytes.resize(4096);
    auto list = draw(0, kFloat);
    Words again(list.end() - 14, list.end());
    list.resize(list.size() - 14);
    auto append = [&](uint32_t code, std::initializer_list<uint32_t> words) {
        const auto size = uint32_t(words.size() * 4);
        list.insert(list.end(), {code, size, size, 0});
        list.insert(list.end(), words);
    };
    for (unsigned i = 0; i < 32; ++i) {
        append(kNvnOpResetCounter, {15, 0});
        list.insert(list.end(), again.begin(), again.end());
        append(kNvnOpReportCounter, {15, 0, base + i * 32, 0});
        append(kNvnOpReportValue, {100 + i, 0, base + i * 32 + 16, 0});
    }
    observe(f.instance);
    auto read = [&] {
        const asagiri_range range{sizeof(range), kVersion, base, bytes.size()};
        check(asagiri_range_need_read(f.instance, &range) == ASAGIRI_RESULT_OK, "land reports");
    };
    auto word = [&](size_t offset) {
        uint32_t value;
        std::memcpy(&value, bytes.data() + offset, 4);
        return value;
    };
    check(f.submit(list, kTarget) && counts.begin == 1 && verify(f, 0), "deferred reports in one pass");
    read();
    for (unsigned i = 0; i < 32; ++i) {
        for (unsigned j = 0; j < 4; ++j) { check(word(i * 32 + 4 * j) == 1000, "multi-counter bytes"); }
        check(word(i * 32 + 16) == 100 + i, "report value");
    }
    // Use a fresh source so stale device contents cannot satisfy the copy.
    append(kNvnOpReportValue, {0xabc123, 0, base + 2048, 0});
    append(kNvnOpCopyBuffer, {base + 2048, 0, base + 3072, 0, 4, 0});
    list.insert(list.end(), again.begin(), again.end());
    check(f.submit(list, kTarget), "copy deferred report");
    read();
    check(word(3072) == 0xabc123, "flush report before copy");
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
    asagiri_res::rendered_target();
    Fixture f;
    asagiri_res::check(f.init(), "fixture");
    setup(f);
    asagiri_res::PrepareTest::run(f);
    asagiri_res::reports(f);
    auto list = draw(0, kFloat);
    Words again(list.end() - 14, list.end());
    for (unsigned i = 1; i < 20; ++i) { list.insert(list.end(), again.begin(), again.end()); }
    asagiri_res::check(f.submit(list, kTarget) && verify(f, 0), "twenty textured draws");
}
