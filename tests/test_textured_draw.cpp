// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "render_fixture.h"
#include "textured_shaders.h"

#include <array>
#include <bit>

namespace {

using namespace render_test;
using namespace asagiri_op;
using Words = std::vector<uint32_t>;
using Pixel = std::array<uint8_t, 4>;

constexpr uint32_t kVersion = ASAGIRI_INTERFACE_VERSION;
constexpr uint32_t kSide = 64;
constexpr uint32_t kTarget = 0x1000, kProgram = 0x2000, kTexPool = 0x3000, kSamplerPool = 0x4000;
constexpr uint32_t kTargetBytes = 0x100000, kTexTable = 0x200000, kSamplerTable = 0x210000, kTexture = 0x220000;
constexpr uint32_t kVertices = 0x300000, kIndices = 0x310000, kUniform = 0x320000, kStorage = 0x330000;
constexpr Pixel kTexels[] = {{255, 0, 0, 255}, {0, 255, 0, 127}, {0, 0, 255, 128}, {37, 83, 229, 255}};

struct VertexInput {
    uint32_t format, address, stride;
};
constexpr VertexInput kFloat{0x16, kVertices, 8};
constexpr VertexInput kSnorm{0x69, kVertices + 256, 4};
constexpr VertexInput kScaled{0x5c, kVertices + 512, 8};

template <size_t N> struct Bindings {
    asagiri_binding_layout header;
    asagiri_binding_entry entries[N];
};

constexpr Bindings<1> kVs{
    {sizeof(asagiri_binding_layout), kVersion, 0, 0, 1, sizeof(asagiri_binding_entry), 1, 1},
    {{3, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, ASAGIRI_BINDING_CB, 3, 16, 0, 0}},
};
constexpr Bindings<4> kFs{
    {sizeof(asagiri_binding_layout), kVersion, 1, 1, 4, sizeof(asagiri_binding_entry), 1, 1},
    {{18, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, ASAGIRI_BINDING_SSBO, 0, 0x510, 1, 0},
     {34, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, ASAGIRI_BINDING_TEX, 2, 8, 0, 1u << 16},
     {106, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, ASAGIRI_BINDING_AUX, 0, 0, 0, 0},
     {108, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, ASAGIRI_BINDING_AUX, 0, 0, 0, 0}},
};

void setup(Fixture& f) {
    f.shaders[0] = {sizeof(asagiri_shader), kVersion, kQuadVertex, std::size(kQuadVertex), &kVs, sizeof(kVs)};
    f.shaders[1] = {sizeof(asagiri_shader), kVersion, kQuadFragment, std::size(kQuadFragment), &kFs, sizeof(kFs)};
    auto& p = f.programs[kProgram];
    p.size = sizeof(p);
    p.version = kVersion;
    p.set_ns = 1;
    p.stage_mask = 3;

    auto& rt = f.textures[kTarget];
    rt.size = sizeof(rt);
    rt.version = kVersion;
    rt.address = kTargetBytes;
    rt.target = 1;
    rt.format = 0x25; // RGBA8 UNORM
    rt.width = rt.height = kSide;
    rt.depth = rt.levels = rt.samples = rt.block_width = rt.block_height = 1;
    rt.bytes_per_block = 4;
    rt.dim = 2;
    rt.linear_stride = kSide * 4;
    rt.layer_stride = rt.storage_size = kSide * rt.linear_stride;
    for (uint32_t i = 0; i < 4; ++i) { rt.swizzle[i] = 2 + i; }
    f.memory[kTargetBytes].resize(rt.storage_size);

    // Leave entry zero unbound. A wrong handle or a fallback repeat sampler changes the edge pixels.
    constexpr uint32_t rgba = 0x08 | (2 << 7) | (2 << 10) | (2 << 13) | (2 << 16);
    constexpr uint32_t identity = (2 << 19) | (3 << 22) | (4 << 25) | (5 << 28);
    const uint32_t tic[8]{rgba | identity, kTexture, 2 << 21, 1, (1 << 23) | 1, 1};
    const uint32_t tsc[8]{2 | (2 << 3) | (2 << 6), 0x11};
    auto pool = [&](uint32_t object, uint32_t kind, uint32_t gva, const uint32_t* descriptor) {
        auto& desc = f.pools[object];
        desc.size = sizeof(desc);
        desc.version = kVersion;
        desc.pool_kind = kind;
        desc.gpu_address = desc.storage_address = gva;
        desc.entry_count = 2;
        desc.byte_size = 64;
        auto& bytes = f.memory[gva];
        bytes.resize(desc.byte_size);
        std::memcpy(bytes.data() + 32, descriptor, 32);
    };
    pool(kTexPool, ASAGIRI_POOL_TEXTURE, kTexTable, tic);
    pool(kSamplerPool, ASAGIRI_POOL_SAMPLER, kSamplerTable, tsc);
    auto& source = f.memory[kTexture];
    source.resize(64);
    std::memcpy(source.data(), kTexels, 8);
    std::memcpy(source.data() + 32, kTexels + 2, 8);

    // Vertex zero is a sentinel. Indexed instancing must apply base vertex one and base instance seven.
    constexpr int32_t xy[][2] = {{0, 0}, {-1, 1}, {1, 1}, {1, -1}, {-1, -1}};
    float vertices[std::size(xy)][2];
    uint32_t packed[std::size(xy)];
    for (size_t i = 0; i < std::size(xy); ++i) {
        const auto [x, y] = xy[i];
        vertices[i][0] = float(x);
        vertices[i][1] = float(y);
        packed[i] = (uint32_t(x * 511) & 0x3ffu) | ((uint32_t(y * 511) & 0x3ffu) << 10);
    }
    constexpr uint16_t indices[] = {0, 1, 2, 0, 2, 3};
    constexpr float first[4] = {-0.5f}, second[4] = {0.25f};
    constexpr uint32_t storage[4] = {0xdead1234};
    auto store = [&](uint32_t address, const auto& value) {
        auto& bytes = f.memory[address];
        bytes.resize(sizeof(value));
        std::memcpy(bytes.data(), &value, sizeof(value));
    };
    store(kFloat.address, vertices);
    store(kSnorm.address, packed);
    store(kScaled.address, xy);
    store(kIndices, indices);
    store(kUniform, first);
    store(kUniform + 256, second);
    store(kStorage, storage);
}

uint32_t bits(float f) { return std::bit_cast<uint32_t>(f); }

Words draw(uint32_t mode, VertexInput input) {
    Words list;
    auto append = [&](uint32_t op, const Words& raw, const Words& native = {}) {
        const auto r = uint32_t(raw.size() * 4), n = uint32_t(native.size() * 4);
        list.insert(list.end(), {op, r + n, r, n});
        list.insert(list.end(), raw.begin(), raw.end());
        list.insert(list.end(), native.begin(), native.end());
    };
    Words targets{1, 0, kTarget, 0, 1};
    targets.resize(512 / 4);
    append(kNvnOpSetRenderTargets, targets);
    append(kNvnOpSetViewport, {0, 0, 0, bits(kSide), bits(kSide), 0});
    append(kNvnOpSetScissor, {0, 0, 0, kSide, kSide, 0});
    append(kNvnOpSetDepthRange, {0, mode, 0, bits(1)});
    append(kNvnOpClearColor, {0, 15, bits(float(mode)), 0, 0, bits(1)});

    Words program{kProgram, 0, 1, 0, 3, 3};
    program.resize(744 / 4);
    Words native{kNativeVersion, 264, kProgram, 0, 1, 3, 1, 0, 3, 2};
    native.resize(264 / 4);
    native[(40 + kProgramStageRecordBytes) / 4] = 1;
    append(kNvnOpBindProgram, program, native);
    append(kNvnOpSetTexturePool, {kTexPool, 0, 1, 0});
    append(kNvnOpSetSamplerPool, {kSamplerPool, 0, 1, 0});
    append(kNvnOpBindTexture, {1, 0, (1 << 20) | 1, 0, 0, 0});
    append(kNvnOpBindBuffer, {0, 0, 0, 0, kUniform + mode * 256, 0, 16, 0});
    append(kNvnOpBindBuffer, {1, 1, 0, 0, kStorage, 0, 16, 0});
    append(kNvnOpBindBuffer, {2, 0, 0, 0, input.address, 0, 5 * input.stride, 0});

    Words stream{1, input.stride};
    stream.resize(136 / 4);
    append(kNvnOpBindVertexStream, stream);
    Words attrib{1};
    attrib.resize(72 / 4);
    append(kNvnOpBindVertexAttrib, attrib, {kNativeVersion, 24, 1, input.format, 0, 0});
    Words color{kNativeVersion, 56, 0, 3, 5}; // COPY, GREATER
    color.resize(56 / 4);
    append(kNvnOpBindState, {0, 1, 0, 0, 0, 0, 0, 0}, color);
    append(kNvnOpSetAlphaRef, {bits(0.5f), 0});
    append(kNvnOpDraw, {4, 4, 1, 6, kIndices, 0, 0, 1, 7, 1});
    return list;
}

bool verify(const Fixture& f, uint32_t mode) {
    if (f.pixels.size() != kSide * kSide * 4) { return false; }
    // Both depth conventions yield z = 0.25. The shader emits magenta on a depth, SSBO, SMAP or RS mismatch.
    const Pixel clear{uint8_t(mode * 255), 0, 0, 255};
    for (uint32_t y = 0; y < kSide; ++y) {
        for (uint32_t x = 0; x < kSide; ++x) {
            const auto& texel = kTexels[(y >= kSide / 2) * 2 + (x >= kSide / 2)];
            const auto& expected = texel[3] < 128 ? clear : texel;
            const auto* pixel = &f.pixels[(y * kSide + x) * 4];
            if (std::memcmp(pixel, expected.data(), 4) != 0) {
                std::fprintf(stderr, "depth mode %u pixel (%u,%u) got %u %u %u %u, expected %u %u %u %u\n",
                             mode, x, y, pixel[0], pixel[1], pixel[2], pixel[3],
                             expected[0], expected[1], expected[2], expected[3]);
                return false;
            }
        }
    }
    return true;
}

} // namespace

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
