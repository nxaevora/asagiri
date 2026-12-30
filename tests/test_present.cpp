// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "render_fixture.h"
#include "record_counts.h"

#include <bit>

namespace {

using render_test::Fixture;
using Words = std::vector<uint32_t>;
constexpr uint32_t kAddress = 0xabcde;
constexpr uint32_t kGva = 0x800000;
constexpr uint32_t kWidth = 32;
constexpr uint32_t kHeight = 16;

Words clear(uint32_t color) {
    constexpr uint32_t one = std::bit_cast<uint32_t>(1.f);
    return {asagiri_op::kNvnOpClearColor, 24, 24, 0, 0, 15, color & 1 ? one : 0, color & 2 ? one : 0,
            color & 4 ? one : 0, one};
}

bool matches(const Fixture& f, uint32_t color) {
    if (f.pixels.size() != kWidth * kHeight * 4) { return false; }
    for (size_t i = 0; i < f.pixels.size(); ++i) {
        if (f.pixels[i] != (((color | 8u) >> (i % 4)) & 1u) * 255u) { return false; }
    }
    return true;
}
} // namespace

int main() {
    Fixture f;
    if (!f.init()) { return 1; }
    auto& rt = f.textures[kAddress];
    rt.size = sizeof(rt);
    rt.version = ASAGIRI_INTERFACE_VERSION;
    rt.address = kGva;
    rt.format = 0x25;
    rt.width = kWidth;
    rt.height = kHeight;
    rt.target = rt.levels = rt.depth = 1;
    rt.linear_stride = kWidth * 4;
    rt.storage_size = rt.layer_stride = rt.linear_stride * kHeight;
    f.memory[kGva].resize(rt.storage_size, 255);
    // Empty work needs neither a framebuffer nor a shader. Exercise every draw kind and dispatch axis.
    Words empty = clear(1);
    empty.insert(empty.end(), {asagiri_op::kNvnOpClearDepthStencil, 16, 16, 0, 0, 1, 0, 255});
    for (uint32_t kind = 0; kind <= 4; ++kind) {
        for (uint32_t count : {0u, 3u}) {
            empty.insert(empty.end(), {asagiri_op::kNvnOpDraw, 40, 40, 0, kind, 4, 1, count,
                                       0, 0, 0, 0, 0, count ? 0u : 1u});
        }
    }
    for (uint32_t axis = 0; axis < 3; ++axis) {
        empty.insert(empty.end(), {asagiri_op::kNvnOpDispatch, 16, 16, 0, axis != 0, axis != 1, axis != 2, 0});
    }
    if (!f.submit(empty) || !f.written.empty()) { return 12; }
    // No prior GPU producer. The first present must use the guest surface.
    if (!f.submit({}, kAddress) || !matches(f, 7)) { return 2; }

    Words bind{asagiri_op::kNvnOpSetRenderTargets, 512, 512, 0, 1, 0, kAddress, 0, 1};
    bind.resize(4 + 128);
    bind.insert(bind.end(), {asagiri_op::kNvnOpClearDepthStencil, 16, 16, 0, 0, 1, 0, 255});
    bind.insert(bind.end(), {asagiri_op::kNvnOpClearColor, 24, 24, 0, 1, 15, 0, 0, 0, 0});
    if (!f.submit(bind)) { return 3; }
    for (uint32_t color = 0; color < 7; ++color) {
        // Inherited framebuffer, an independent flush, then no lists at all. Alternate with direct presents.
        if (color % 2 == 0) {
            if (!f.submit(clear(color)) || !f.submit({}, kAddress)) { return 4; }
        } else if (!f.submit(clear(color), kAddress)) {
            return 5;
        }
        if (!matches(f, color)) { return 6; }
    }
    // A late refusal must roll back both the display lease and the first clear's recorded layout.
    Words rejected = clear(2);
    auto masked = clear(3);
    masked[5] = 1;
    rejected.insert(rejected.end(), masked.begin(), masked.end());
    render_test::observe(f.instance);
    if (f.submit(rejected, kAddress)) { return 9; }
    if (f.frame == f.serial || f.done == f.serial) { return 10; }
    if (render_test::counts.begin != 1 || render_test::counts.end != 1) { return 13; }
    // The previous successful present left the source in TRANSFER_SRC. A leaked
    // COLOR_ATTACHMENT layout would cause a spurious transition on this retry.
    render_test::counts = {};
    if (!f.submit({}, kAddress) || !matches(f, 6) || render_test::counts.from_color) { return 11; }
    const asagiri_range write{sizeof(write), ASAGIRI_INTERFACE_VERSION, kGva + 1, 1};
    if (asagiri_range_need_write(f.instance, &write) != ASAGIRI_RESULT_OK ||
        !f.submit({}, kAddress) || !matches(f, 7)) { return 7; }

    asagiri_target target{};
    target.size = sizeof(target);
    target.version = ASAGIRI_INTERFACE_VERSION;
    target.name = "present:00000000000abcde:00000001";
    if (asagiri_target_acquire(f.instance, &target) != ASAGIRI_RESULT_UNSUPPORTED ||
        asagiri_target_release(f.instance, &target) != ASAGIRI_RESULT_UNSUPPORTED) { return 8; }
    return 0;
}
