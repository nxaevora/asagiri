// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "backend.h"
#include "textured_fixture.h"

#include <cstdlib>

const asagiri_res::Backend& asagiri_test_backend(asagiri*);
void asagiri_test_wait_retired(asagiri*);

namespace {
void check(bool ok, const char* why) {
    if (!ok) { std::fprintf(stderr, "wave12replay: %s\n", why); std::abort(); }
}

// T8. Select the next frame's descriptors after drawing. Only prepare commits these
// bindings. The next worker replay starts with that queue state and no descriptor ops.
void replay() {
    Fixture f;
    check(f.init(), "init");
    setup(f);
    constexpr uint32_t xfb = 0x460000, image = 17, tex = (1u << 20) | 1;
    f.memory[xfb].resize(256);
    f.memory[kStorage + 256] = f.memory[kStorage];
    auto first = draw(0, kFloat);
    first.insert(first.end(), {kNvnOpBindBuffer, 32, 32, 0, 0, 0, 0, 0, kUniform + 256, 0, 16, 0,
                               kNvnOpBindBuffer, 32, 32, 0, 1, 1, 0, 0, kStorage + 256, 0, 16, 0,
                               kNvnOpBindBuffer, 32, 32, 0, 3, 0, 0, 0, xfb, 0, 256, 0,
                               kNvnOpBindImage, 144, 144, 0, 1, 0, 1, 0, image});
    first.resize(first.size() + 144 / 4 - 5);
    auto queue = [&] {
        asagiri_test_wait_retired(f.instance);
        const auto& b = asagiri_test_backend(f.instance).queue.state.bindings;
        for (auto stage : {0u, 1u}) {
            const auto& p = b.active_program[stage];
            check(p.program == kProgram && p.generation == 1 && p.set_ns == 1 && p.stage_mask == 3 &&
                  p.program_mask == 3, "active program");
        }
        check(b.texture_pool.pool == kTexPool && b.texture_pool.generation == 1 &&
              b.sampler_pool.pool == kSamplerPool && b.sampler_pool.generation == 1, "pools");
        check(b.cb2_words[1][8] == tex && b.image_bound(1, 0) && b.cb2_words[1][72] == image,
              "texture and image descriptors");
        auto bound = [&](uint32_t kind, uint32_t stage, uint64_t address, uint64_t size) {
            const auto* slot = b.find_buffer(kind, stage, 0);
            return slot && slot->addr == address && slot->size == size;
        };
        check(bound(0, 0, kUniform + 256, 16) && bound(1, 1, kStorage + 256, 16) &&
              bound(2, 0, kFloat.address, 5 * kFloat.stride) && bound(3, 0, xfb, 256), "queue buffers");
        return b.cb2_rev[1];
    };
    check(f.submit(first, kTarget) && verify(f, 0), "first draw captures bindings before trailing rebinds");
    const auto revision = queue();
    auto full = draw(1, kFloat);
    Words inherited;
    for (size_t i = 0; i < full.size();) {
        const auto next = i + 4 + full[i + 1] / 4;
        switch (full[i]) {
            case kNvnOpBindProgram:
            case kNvnOpSetTexturePool:
            case kNvnOpSetSamplerPool:
            case kNvnOpBindTexture:
            case kNvnOpBindBuffer: break;
            default: inherited.insert(inherited.end(), full.begin() + i, full.begin() + next); break;
        }
        i = next;
    }
    check(f.submit(inherited, kTarget) && verify(f, 1), "draw with inherited program, descriptors and VB");
    check(queue() == revision, "inherited draw preserves committed queue state");
    const auto pixels = f.pixels;
    full.insert(full.end() - 14, {kNvnOpBindBuffer, 32, 32, 0, 1, 1, 0, 0, kStorage + 256, 0, 16, 0});
    check(f.submit(full, kTarget) && f.pixels == pixels, "inherited and explicit bindings match");
    check(queue() == revision, "explicit rebind preserves queue state");
}
} // namespace

int main() {
    replay();
}
