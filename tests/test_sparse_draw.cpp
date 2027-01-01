// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "render_fixture.h"
#include "sparse_shaders.h"

#include <array>
#include <bit>

namespace {

using render_test::Fixture;
using namespace asagiri_op;
using Words = std::vector<uint32_t>;
using Pixel = std::array<uint8_t, 4>;

constexpr uint32_t kVersion = ASAGIRI_INTERFACE_VERSION;
constexpr uint32_t kColor = 0x1000, kDepth = 0x2000, kProgram = 0x3000, kPool = 0x4000;
constexpr uint32_t kColorBytes = 0x100000, kDepthBytes = 0x200000, kTable = 0x300000;
constexpr uint32_t kSide = 16, kPitch = kSide * 4;
constexpr asagiri_binding_layout kVs{
    sizeof(kVs), kVersion, 0, 0, 0, sizeof(asagiri_binding_entry), 0, 0,
};
constexpr struct {
    asagiri_binding_layout header;
    asagiri_binding_entry entries[2];
} kFs{
    {sizeof(asagiri_binding_layout), kVersion, 1, 1, 2, sizeof(asagiri_binding_entry), 0, 2},
    {{34, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, ASAGIRI_BINDING_TEX, 2, 8, 0, 1u << 16},
     {35, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, ASAGIRI_BINDING_TEX, 2, 10, 0, 1u << 16}},
};

void setup(Fixture& f) {
    using namespace render_test;
    f.shaders[0] = {sizeof(asagiri_shader), kVersion, kSparseVertex, std::size(kSparseVertex), &kVs, sizeof(kVs)};
    f.shaders[1] = {sizeof(asagiri_shader), kVersion, kSparseFragment, std::size(kSparseFragment), &kFs, sizeof(kFs)};
    auto& p = f.programs[kProgram];
    p.size = sizeof(p);
    p.version = kVersion;
    p.set_ns = 1;
    p.stage_mask = 3;
    for (uint32_t object : {kColor, kDepth}) {
        auto& t = f.textures[object];
        t.size = sizeof(t);
        t.version = kVersion;
        t.address = object == kColor ? kColorBytes : kDepthBytes;
        t.target = 1;
        t.format = object == kColor ? 0x25 : 0x35;
        t.depth_stencil = object == kDepth;
        t.width = t.height = kSide;
        t.depth = t.samples = t.levels = t.block_width = t.block_height = 1;
        t.bytes_per_block = 4;
        t.dim = 2;
        t.linear_stride = kPitch;
        t.storage_size = t.layer_stride = kPitch * kSide;
        f.memory[t.address].resize(t.storage_size);
    }

    // TIC 1 aliases the bound D24S8 image. Entry zero must resolve to a transparent fallback.
    constexpr uint32_t tic[8]{0x0d | (2 << 19), kDepthBytes, 2 << 21, kPitch / 32,
                              (1 << 23) | (kSide - 1), kSide - 1};
    auto& pool = f.pools[kPool];
    pool.size = sizeof(pool);
    pool.version = kVersion;
    pool.pool_kind = ASAGIRI_POOL_TEXTURE;
    pool.gpu_address = pool.storage_address = kTable;
    pool.entry_count = 2;
    pool.byte_size = 2 * sizeof(tic);
    f.memory[kTable].resize(pool.byte_size);
    std::memcpy(f.memory[kTable].data() + sizeof(tic), tic, sizeof(tic));
}

uint32_t bits(float f) { return std::bit_cast<uint32_t>(f); }

Words commands(uint32_t start) {
    Words list;
    auto append = [&](uint32_t op, const Words& raw, const Words& native = {}) {
        const auto r = uint32_t(raw.size() * 4), n = uint32_t(native.size() * 4);
        list.insert(list.end(), {op, r + n, r, n});
        list.insert(list.end(), raw.begin(), raw.end());
        list.insert(list.end(), native.begin(), native.end());
    };
    Words targets(512 / 4);
    targets[0] = 2;
    targets[64 / 4] = kColor; // Leave color slot zero unused.
    targets[72 / 4] = 1;
    targets[456 / 4] = kDepth;
    targets[464 / 4] = 1;
    append(kNvnOpSetRenderTargets, targets);
    append(kNvnOpClearColor, {1, 15, 0, 0, bits(1), bits(1)});
    append(kNvnOpClearDepthStencil, {bits(0.25f), 1, 59, 255});
    append(kNvnOpSetScissor, {0, start, 0, kSide / 2, kSide, 0});
    append(kNvnOpClearDepthStencil, {bits(0.75f), 1, 0, 0});
    append(kNvnOpSetScissor, {0, 0, 0, kSide, kSide, 0});

    Words program{kProgram, 0, 1, 0, 3, 3};
    program.resize(744 / 4);
    Words native{kNativeVersion, 264, kProgram, 0, 1, 3, 1, 0, 3, 2};
    native.resize(264 / 4);
    native[(40 + kProgramStageRecordBytes) / 4] = 1;
    append(kNvnOpBindProgram, program, native);
    append(kNvnOpSetTexturePool, {kPool, 0, 1, 0});
    append(kNvnOpBindTexture, {1, 0, 1, 0, 0, 0});
    append(kNvnOpBindTexture, {1, 1, 0, 0, 0, 0});
    Words depth{kNativeVersion, 64, 1, 1, 0, 2}; // Test LESS, no depth writes.
    depth.resize(64 / 4);
    append(kNvnOpBindState, {1, 1, 0, 0, 0, 0, 0, 0}, depth);
    // Ignore the hole at color 0 and both masked-out clears without touching the active attachments.
    append(kNvnOpClearColor, {0, 15, bits(1), 0, 0, bits(1)});
    append(kNvnOpClearColor, {1, 0, bits(1), 0, 0, bits(1)});
    append(kNvnOpClearDepthStencil, {bits(1), 0, 0, 0});
    append(kNvnOpDraw, {0, 4, 0, 3, 0, 0, 0, 0, 0, 1});
    return list;
}

bool verify(const Fixture& f, uint32_t start) {
    if (f.pixels.size() != kSide * kSide * 4) { return false; }
    for (uint32_t y = 0; y < kSide; ++y) {
        for (uint32_t x = 0; x < kSide; ++x) {
            // z=0.5 passes only against the scissored half. Red encodes the sampled depth there.
            const bool drawn = x >= start && x < start + kSide / 2;
            const Pixel expected = drawn ? Pixel{191, 255, 0, 255} : Pixel{0, 0, 255, 255};
            const auto* pixel = &f.pixels[(y * kSide + x) * 4];
            if (std::memcmp(pixel, expected.data(), 4) != 0) {
                std::fprintf(stderr, "scissor x=%u pixel (%u,%u) got %u %u %u %u, expected %u %u %u %u\n",
                             start, x, y, pixel[0], pixel[1], pixel[2], pixel[3],
                             expected[0], expected[1], expected[2], expected[3]);
                return false;
            }
        }
    }
    return true;
}

} // namespace

int main() {
    Fixture f;
    if (!f.init()) { return 1; }
    setup(f);
    for (uint32_t x : {0u, kSide / 2}) {
        if (!f.submit(commands(x), kColor) || !verify(f, x)) { return 1; }
    }
    return 0;
}
