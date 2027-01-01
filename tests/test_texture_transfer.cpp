// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "render_fixture.h"

#include <array>
#include <bit>

namespace {

using render_test::Fixture;
using Words = std::vector<uint32_t>;
using Box = std::array<uint32_t, 6>;
using Pixel = std::array<uint8_t, 4>;

constexpr uint32_t kA = 0x1000, kB = 0x2000, kC = 0x3000, kD = 0x4000;
constexpr uint32_t kWidth = 16, kHeight = 8;
constexpr Box kWhole{0, 0, 0, kWidth, kHeight, 1};
constexpr Pixel kRed{255, 0, 0, 255}, kGreen{0, 255, 0, 255}, kBlue{0, 0, 255, 255};

void texture(Fixture& f, uint32_t id) {
    auto& desc = f.textures[id];
    desc.size = sizeof(desc);
    desc.version = ASAGIRI_INTERFACE_VERSION;
    desc.address = uint64_t(id) * 256;
    desc.target = 1;
    desc.format = 0x25;
    desc.width = kWidth;
    desc.height = kHeight;
    desc.samples = desc.depth = desc.levels = desc.block_width = desc.block_height = 1;
    desc.bytes_per_block = 4;
    desc.dim = 2;
    desc.linear_stride = kWidth * 4;
    desc.layer_stride = desc.storage_size = desc.linear_stride * kHeight;
    for (uint32_t i = 0; i < 4; ++i) { desc.swizzle[i] = 2 + i; }
    auto& bytes = f.memory[desc.address];
    bytes.resize(desc.storage_size);
    for (size_t i = 0; i < bytes.size(); i += 4) { std::memcpy(&bytes[i], kBlue.data(), 4); }
}

void clear(Words& list, uint32_t id, const Box& rect, Pixel color, uint32_t mask = 15) {
    list.insert(list.end(), {asagiri_op::kNvnOpClearTexture, 104, 104, 0, id, 0, 1});
    list.resize(list.size() + 11);
    list.insert(list.end(), {0, mask});
    list.insert(list.end(), rect.begin(), rect.end());
    for (auto c : color) { list.push_back(std::bit_cast<uint32_t>(float(c) / 255.0f)); }
}

void copy(Words& list, uint32_t dst, uint32_t src, uint32_t flags, const Box& to, const Box& from) {
    list.insert(list.end(), {asagiri_op::kNvnOpCopyTexture, 168, 168, 0});
    for (uint32_t object : {dst, src}) {
        list.insert(list.end(), {object, 0, 1});
        list.resize(list.size() + 11);
    }
    list.insert(list.end(), {flags, 0});
    list.insert(list.end(), to.begin(), to.end());
    list.insert(list.end(), from.begin(), from.end());
}

template <typename Expected>
bool verify(const Fixture& f, Expected expected) {
    if (f.pixels.size() != kWidth * kHeight * 4) { return false; }
    for (uint32_t y = 0; y < kHeight; ++y) {
        for (uint32_t x = 0; x < kWidth; ++x) {
            const auto* actual = &f.pixels[4 * (x + y * kWidth)];
            const auto want = expected(x, y);
            if (std::memcmp(actual, want.data(), 4) == 0) { continue; }
            std::fprintf(stderr, "submission %llu pixel (%u,%u) got %u %u %u %u, expected %u %u %u %u\n",
                         static_cast<unsigned long long>(f.serial), x, y, actual[0], actual[1], actual[2], actual[3],
                         want[0], want[1], want[2], want[3]);
            return false;
        }
    }
    return true;
}

} // namespace

int main() {
    Fixture f;
    if (!f.init()) { return 1; }
    for (uint32_t id : {kA, kB, kC, kD}) { texture(f, id); }

    // Full clear, scissored clear, mirrored blit and plain GPU copy. The destination is never a render target.
    Words list;
    clear(list, kA, kWhole, kRed);
    clear(list, kA, {1, 1, 0, 3, 2, 1}, kGreen);
    clear(list, kA, kWhole, kBlue, 0);
    copy(list, kB, kA, 4 | 8, kWhole, kWhole);
    copy(list, kC, kB, 0, kWhole, kWhole);
    if (!f.submit(list, kC) || !verify(f, [](uint32_t x, uint32_t y) {
        return (x >= 12 && x < 15 && y >= 5 && y < 7) ? kGreen : kRed;
    })) { return 1; }

    // An overlapping self-copy must snapshot the source. A zero-sized copy must have no effect.
    list.clear();
    copy(list, kC, kC, 0, {0, 0, 0, 14, 8, 1}, {2, 0, 0, 14, 8, 1});
    copy(list, kC, kB, 0, {0, 0, 0, 0, 8, 1}, kWhole);
    if (!f.submit(list, kC) || !verify(f, [](uint32_t x, uint32_t y) {
        return ((x >= 10 && x < 13) || x == 14) && y >= 5 && y < 7 ? kGreen : kRed;
    })) { return 1; }

    // A partial write to a new image must retain the surrounding guest texels.
    list.clear();
    copy(list, kD, kA, 0, {4, 0, 0, 6, 4, 1}, {1, 1, 0, 3, 2, 1});
    clear(list, kD, {0, 4, 0, 8, 4, 1}, kRed);
    if (!f.submit(list, kD) || !verify(f, [](uint32_t x, uint32_t y) {
        if (y >= 4 && x < 8) { return kRed; }
        return y < 4 && x >= 4 && x < 10 ? kGreen : kBlue;
    })) { return 1; }
    return 0;
}
