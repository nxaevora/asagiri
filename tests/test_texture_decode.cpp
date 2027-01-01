// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors

#include "texture_decode.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

using namespace asagiri_tex;

void check(bool ok, const char* what) {
    if (ok) { return; }
    std::fprintf(stderr, "block decoder test failed: %s\n", what);
    std::exit(1);
}

void astc() {
    // Deterministic synthetic block and expected pixels from the independent ScarletNX C reference build.
    const uint8_t block[] = {0x13, 0x10, 0x78, 0x92, 0x33, 0xbd, 0x73, 0xcf,
                             0x6a, 0x97, 0xd0, 0x9f, 0xf0, 0x38, 0x6a, 0x0e};
    const std::array<uint8_t, 64> expected = {
        0xe6, 0xcc, 0xee, 0xff, 0xf0, 0xc4, 0xf8, 0xff, 0xe8, 0xcb, 0xf0, 0xff, 0xeb, 0xc8, 0xf3, 0xff,
        0xe9, 0xca, 0xf1, 0xff, 0xed, 0xc7, 0xf5, 0xff, 0xeb, 0xc8, 0xf3, 0xff, 0xea, 0xc9, 0xf2, 0xff,
        0xec, 0xc8, 0xf4, 0xff, 0xa3, 0xf7, 0xa3, 0xff, 0xa5, 0xf6, 0xa5, 0xff, 0xa3, 0xf7, 0xa3, 0xff,
        0xa5, 0xf6, 0xa5, 0xff, 0xa2, 0xf7, 0xa2, 0xff, 0xa6, 0xf6, 0xa6, 0xff, 0xa2, 0xf7, 0xa2, 0xff,
    };
    std::array<uint8_t, 64> out{};
    check(decode_rgba8(map_nvn_format(0x79, true), 4, 4, block, out) && out == expected, "ASTC interpolation");

    // A valid constant-color block at top left, followed by three illegal blocks.
    const uint8_t blocks[64] = {0xfc, 0xfd, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
                                0x12, 0x12, 0x34, 0x34, 0x56, 0x56, 0x78, 0x78};
    for (uint32_t f = 0x79; f <= 0x94; ++f) {
        const auto fmt = map_nvn_format(f, true);
        const uint32_t w = fmt.block_w + 1, h = fmt.block_h + 1;
        std::vector<uint8_t> pixels(w * h * 4 + 1, 0x44);
        check(decode_rgba8(fmt, w, h, blocks, pixels) && pixels.back() == 0x44, "ASTC partial edge");
        for (uint32_t y = 0; y < h; ++y) {
            for (uint32_t x = 0; x < w; ++x) {
                auto* p = &pixels[(y * w + x) * 4];
                if (x < fmt.block_w && y < fmt.block_h) {
                    check(p[0] == 0x12 && p[1] == 0x34 && p[2] == 0x56 && p[3] == 0x78, "void extent");
                } else {
                    check(p[0] == 255 && p[1] == 0 && p[2] == 255 && p[3] == 255, "ASTC error color");
                }
            }
        }
    }
}

void etc2() {
    const uint8_t opaque[16] = {0x12, 0x34, 0x56, 0, 0, 0, 0, 0, 0xff};
    std::array<uint8_t, 64> pixels{};
    check(decode_rgba8(map_nvn_format(0x9d, true), 5, 3, opaque, pixels), "ETC2 partial row");
    for (size_t y = 0; y < 3; ++y) {
        const auto* p = pixels.data() + y * 20;
        check(p[0] == 19 && p[1] == 53 && p[2] == 87 && p[3] == 255 && p[8] == 36 && p[16] == 255,
              "ETC2 individual colors and block stride");
    }
    const uint8_t alpha[16] = {0x3d};
    check(decode_rgba8(map_nvn_format(0xa0, true), 4, 4, alpha, pixels) && pixels[3] == 0x3d && pixels[63] == 0x3d,
          "ETC2 EAC alpha channel");
    const uint8_t punch[8] = {0, 0, 0, 0, 0, 1};
    check(decode_rgba8(map_tic_format(0x0a, false, true), 4, 4, punch, pixels) && !pixels[3] && pixels[7] == 255,
          "ETC2 punch-through alpha");
}

void invalid_input() {
    std::array<uint8_t, 16> blocks{};
    std::array<uint8_t, 64> out{};
    auto f = map_nvn_format(0x79, true);
    check(!decode_rgba8(f, 4, 4, std::span(blocks).first(15), out) &&
              !decode_rgba8(f, 4, 4, blocks, std::span(out).first(63)) &&
              !decode_rgba8(f, UINT32_MAX, UINT32_MAX, blocks, out) &&
              !decode_rgba8(f, 0, 1, blocks, out) &&
              !decode_rgba8(map_nvn_format(0x44, true), 4, 4, blocks, out),
          "invalid input");
    f.block_w = 255;
    check(!decode_rgba8(f, 4, 4, blocks, out) && std::all_of(out.begin(), out.end(), [](uint8_t v) { return !v; }),
          "unsupported footprint and untouched destination");
}

} // namespace

int main() {
    astc();
    etc2();
    invalid_input();
}
