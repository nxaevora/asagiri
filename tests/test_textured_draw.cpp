// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "textured_fixture.h"
#include "record_counts.h"

int main() {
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
