// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "textured_fixture.h"
#include "record_counts.h"

static bool sample_dimension(uint32_t type) {
    Fixture f;
    if (!f.init()) { return false; }
    setup(f);
    auto* tic = f.memory[kTexTable].data() + 32;
    const uint32_t shape[] = {(type << 23) | 1, (1u << 16) | 1};
    std::memcpy(tic + 16, shape, sizeof(shape));
    f.memory[kTexture].resize(6 * 64, 255);
    if (!f.submit(draw(0, kFloat), kTarget)) { return false; }
    if (type != 2) { return verify(f, 0); }
    // A 3D image cannot supply the shader's 2D view. Null alpha fails the alpha test.
    if (f.pixels.size() != kSide * kSide * 4) { return false; }
    constexpr Pixel clear{0, 0, 0, 255};
    for (size_t i = 0; i < f.pixels.size(); i += 4) {
        if (std::memcmp(f.pixels.data() + i, clear.data(), 4)) { return false; }
    }
    return true;
}

int main() {
    for (auto type : {3u, 5u, 2u}) {
        if (!sample_dimension(type)) {
            std::fprintf(stderr, "2D shader with TIC type %u failed\n", type);
            return 1;
        }
    }
    Fixture fixture;
    if (!fixture.init()) { return 1; }
    setup(fixture);
    for (const auto input : {kFloat, kSnorm, kScaled}) {
        for (uint32_t mode : {0u, 1u}) {
            if (!fixture.submit(draw(mode, input), kTarget) || !verify(fixture, mode)) {
                std::fprintf(stderr, "vertex format 0x%x failed in depth mode %u\n", input.format, mode);
                return 1;
            }
        }
    }
    observe(fixture.instance);
    auto& vk = asagiri_test_loader(fixture.instance);
    count<&RecordCounts::device_buffers>(vk.createBuffer);
    count<&RecordCounts::fills>(vk.cmdFillBuffer);
    constexpr uint32_t address = kUniform + 36;
    auto& guest = fixture.memory[address];
    guest.assign(fixture.memory[kUniform].begin(), fixture.memory[kUniform].begin() + 4);
    const auto short_cb = draw(0, kFloat, address, 4);
    if (!fixture.submit(short_cb, kTarget) || !verify(fixture, 0) || counts.fills) {
        std::fprintf(stderr, "CPU uniform was not padded in staging\n");
        return 1;
    }
    // Keep the guest word stale. The device copy must win both in this draw and the next submission.
    guest.assign(4, 0);
    Words device_cb;
    if (fixture.ctx.transformFeedback) {
        // Reserve the counter slice first. The padded uniform must use a distinct, aligned offset.
        device_cb = {kNvnOpTransformFeedback, 16, 16, 0, 0, 0, 0, 0,
                     kNvnOpTransformFeedback, 16, 16, 0, 1, 0, kUniform + 4096 + 64, 0};
    }
    device_cb.insert(device_cb.end(), short_cb.begin(), short_cb.end());
    Words updated{kNvnOpClearBuffer, 24, 24, 0, address, 0, 4, 0, bits(-0.5f), 0};
    updated.insert(updated.end(), device_cb.begin(), device_cb.end());
    if (!fixture.submit(updated, kTarget) || !verify(fixture, 0) || !counts.fills) {
        std::fprintf(stderr, "pending GPU uniform was not preserved\n");
        return 1;
    }
    const auto created = counts.device_buffers;
    if (!fixture.submit(device_cb, kTarget) || !verify(fixture, 0) || counts.device_buffers != created) {
        std::fprintf(stderr, "warm GPU uniform did not reuse scratch\n");
        return 1;
    }
    return 0;
}
