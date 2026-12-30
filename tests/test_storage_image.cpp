// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "render_fixture.h"
#include "storage_shader.h"

#include <array>

namespace {

using namespace asagiri_op;
using render_test::Fixture;
using Words = std::vector<uint32_t>;
constexpr uint32_t kVersion = ASAGIRI_INTERFACE_VERSION;
constexpr uint32_t kCompute = 5, kMask = 1u << kCompute;
constexpr uint32_t kOutput = 0x1000, kProgram = 0x2000, kPool = 0x3000;
constexpr uint32_t kAddress = 0x100000, kTable = 0x200000, kUniform = 0x300000;
constexpr uint32_t kWidth = 16, kHeight = 8, kPitch = kWidth * 4;
constexpr uint32_t kImage2D = 3 | (3u << 8), kR32ui = 1u << 4, kBindless = 1u << 2;

struct Layout {
    asagiri_binding_layout header{sizeof(header), kVersion, kCompute, 0, 3, sizeof(asagiri_binding_entry), 0, 0};
    asagiri_binding_entry entries[3]{
        {98, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, ASAGIRI_BINDING_IMG, 0, 72, 0, kImage2D},
        {99, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, ASAGIRI_BINDING_IMG, 0, 74, 0, kImage2D},
        {100, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, ASAGIRI_BINDING_IMG, 0, 76, 0, kImage2D | kR32ui},
    };
};

void setup(Fixture& f, const Layout& layout) {
    using render_test::kStorageShader;
    f.shaders[kCompute] = {sizeof(asagiri_shader), kVersion, kStorageShader, std::size(kStorageShader),
                           &layout, sizeof(layout)};
    auto& program = f.programs[kProgram];
    program.size = sizeof(program);
    program.version = kVersion;
    program.stage_mask = kMask;
    program.set_ns = 1;
    program.compute_block[0] = 8;
    program.compute_block[1] = 4;
    program.compute_block[2] = 1;

    // The display descriptor and TIC 1 must address the same image, including pitch and format.
    auto& t = f.textures[kOutput];
    t.size = sizeof(t);
    t.version = kVersion;
    t.address = kAddress;
    t.target = 1;
    t.format = 0x25;
    t.width = kWidth;
    t.height = kHeight;
    t.depth = t.samples = t.levels = t.block_width = t.block_height = 1;
    t.bytes_per_block = 4;
    t.dim = 2;
    t.linear_stride = kPitch;
    t.storage_size = t.layer_stride = kPitch * kHeight;
    f.memory[kAddress].resize(t.storage_size, 0xcd);

    constexpr uint32_t rgba = 0x08 | (2 << 7) | (2 << 10) | (2 << 13) | (2 << 16);
    constexpr uint32_t identity = (2 << 19) | (3 << 22) | (4 << 25) | (5 << 28);
    constexpr uint32_t tic[8]{rgba | identity, kAddress, 2 << 21, kPitch / 32,
                              (1 << 23) | (kWidth - 1), kHeight - 1};
    auto& pool = f.pools[kPool];
    pool.size = sizeof(pool);
    pool.version = kVersion;
    pool.pool_kind = ASAGIRI_POOL_TEXTURE;
    pool.gpu_address = pool.storage_address = kTable;
    pool.entry_count = 2;
    pool.byte_size = 2 * sizeof(tic);
    f.memory[kTable].resize(pool.byte_size);
    std::memcpy(f.memory[kTable].data() + sizeof(tic), tic, sizeof(tic));
    f.memory[kUniform].resize(16);
    f.memory[kUniform][4] = 1; // CB3 word 1 points to TIC 1.
}

Words commands(bool bindless) {
    Words list;
    auto append = [&](uint32_t op, const Words& raw, const Words& native = {}) {
        const auto r = uint32_t(raw.size() * 4), n = uint32_t(native.size() * 4);
        list.insert(list.end(), {op, r + n, r, n});
        list.insert(list.end(), raw.begin(), raw.end());
        list.insert(list.end(), native.begin(), native.end());
    };
    Words program{kProgram, 0, 1, 0, kMask, kMask};
    program.resize(744 / 4);
    constexpr uint32_t bytes = 40 + kProgramStageRecordBytes;
    Words native{kNativeVersion, bytes, kProgram, 0, 1, kMask, 1, 0, kMask, 1,
                 kCompute, 1, 0, 0, 0, 0, 0, 8, 4, 1};
    native.resize(bytes / 4);
    append(kNvnOpBindProgram, program, native);
    append(kNvnOpSetTexturePool, {kPool, 0, 1, 0});
    // CB2 words 74 and 76 select the zero TIC. Bindless output must ignore CB2 word 72.
    Words images{kCompute, 0, 3, 1, bindless ? 0u : 1u};
    images.resize(144 / 4);
    append(kNvnOpBindImage, images);
    if (bindless) { append(kNvnOpBindBuffer, {0, kCompute, 0, 0, kUniform, 0, 16, 0}); }
    append(kNvnOpDispatch, {kWidth / 8, kHeight / 4, 1, 0});
    return list;
}

bool run(bool bindless) {
    Layout layout;
    if (bindless) {
        auto& output = layout.entries[0];
        output.source_bank = 3;
        output.source_offset = 1;
        output.aux_flags |= kBindless;
    }
    Fixture f;
    if (!f.init()) { return false; }
    setup(f, layout);
    if (!f.submit(commands(bindless), kOutput) || f.pixels.size() != kPitch * kHeight) { return false; }
    for (uint32_t y = 0; y < kHeight; ++y) {
        for (uint32_t x = 0; x < kWidth; ++x) {
            const std::array<uint8_t, 4> expected{uint8_t(x * 13), uint8_t(y * 29), 37, 255};
            const auto* pixel = &f.pixels[y * kPitch + x * 4];
            if (!std::memcmp(pixel, expected.data(), 4)) { continue; }
            std::fprintf(stderr, "storage image %s pixel (%u,%u) got %u %u %u %u, expected %u %u %u %u\n",
                         bindless ? "CB3" : "CB2", x, y, pixel[0], pixel[1], pixel[2], pixel[3],
                         expected[0], expected[1], expected[2], expected[3]);
            return false;
        }
    }
    return true;
}

} // namespace

int main() { return run(false) && run(true) ? 0 : 1; }
