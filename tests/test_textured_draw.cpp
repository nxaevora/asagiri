// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "textured_fixture.h"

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
    return 0;
}
