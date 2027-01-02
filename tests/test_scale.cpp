// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "scale.h"

#include <cstdint>
#include <cstdio>

namespace {

int failures = 0;

void expect_dim(const char* what, uint32_t got, uint32_t want) {
    if (got != want) {
        std::fprintf(stderr, "%s: dimension %u is not %u\n", what, got, want);
        failures++;
    }
}

void test_scale_dim() {
    expect_dim("scale_dim(1920, 1.0f)", asagiri_res::scale_dim(1920, 1.0f), 1920);
    expect_dim("scale_dim(1920, 2.0f)", asagiri_res::scale_dim(1920, 2.0f), 3840);
    expect_dim("scale_dim(1920, 0.5f)", asagiri_res::scale_dim(1920, 0.5f), 960);
    expect_dim("scale_dim(1920, 1.333333f)", asagiri_res::scale_dim(1920, 1.333333f), 2560);
    expect_dim("scale_dim(1, 0.1f)", asagiri_res::scale_dim(1, 0.1f), 1);
    expect_dim("scale_dim(0, 1.0f)", asagiri_res::scale_dim(0, 1.0f), 1);
}

} // namespace

int main() {
    test_scale_dim();
    return failures == 0 ? 0 : 1;
}
