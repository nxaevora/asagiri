// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "increment_fixture.h"
#include "record_counts.h"
#include "textured_fixture.h"

namespace {

// glslangValidator -V --target-env vulkan1.1 -Os -g0 write.vert
// #version 450
// layout(std430, set=0, binding=18) writeonly buffer Output { float depth; };
// void main() {
//     depth = float(gl_VertexIndex) - 1.5;
//     gl_Position = vec4(0.0);
//     gl_PointSize = 1.0;
// }
constexpr uint32_t kWrite[] = {
    0x07230203u, 0x00010300u, 0x0008000bu, 0x00000023u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
    0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
    0x0007000fu, 0x00000000u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000du, 0x0000001au, 0x00030047u,
    0x00000007u, 0x00000002u, 0x00040048u, 0x00000007u, 0x00000000u, 0x00000019u, 0x00050048u, 0x00000007u,
    0x00000000u, 0x00000023u, 0x00000000u, 0x00030047u, 0x00000009u, 0x00000019u, 0x00040047u, 0x00000009u,
    0x00000021u, 0x00000012u, 0x00040047u, 0x00000009u, 0x00000022u, 0x00000000u, 0x00040047u, 0x0000000du,
    0x0000000bu, 0x0000002au, 0x00030047u, 0x00000018u, 0x00000002u, 0x00050048u, 0x00000018u, 0x00000000u,
    0x0000000bu, 0x00000000u, 0x00050048u, 0x00000018u, 0x00000001u, 0x0000000bu, 0x00000001u, 0x00050048u,
    0x00000018u, 0x00000002u, 0x0000000bu, 0x00000003u, 0x00050048u, 0x00000018u, 0x00000003u, 0x0000000bu,
    0x00000004u, 0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u,
    0x00000020u, 0x0003001eu, 0x00000007u, 0x00000006u, 0x00040020u, 0x00000008u, 0x0000000cu, 0x00000007u,
    0x0004003bu, 0x00000008u, 0x00000009u, 0x0000000cu, 0x00040015u, 0x0000000au, 0x00000020u, 0x00000001u,
    0x0004002bu, 0x0000000au, 0x0000000bu, 0x00000000u, 0x00040020u, 0x0000000cu, 0x00000001u, 0x0000000au,
    0x0004003bu, 0x0000000cu, 0x0000000du, 0x00000001u, 0x0004002bu, 0x00000006u, 0x00000010u, 0x3fc00000u,
    0x00040020u, 0x00000012u, 0x0000000cu, 0x00000006u, 0x00040017u, 0x00000014u, 0x00000006u, 0x00000004u,
    0x00040015u, 0x00000015u, 0x00000020u, 0x00000000u, 0x0004002bu, 0x00000015u, 0x00000016u, 0x00000001u,
    0x0004001cu, 0x00000017u, 0x00000006u, 0x00000016u, 0x0006001eu, 0x00000018u, 0x00000014u, 0x00000006u,
    0x00000017u, 0x00000017u, 0x00040020u, 0x00000019u, 0x00000003u, 0x00000018u, 0x0004003bu, 0x00000019u,
    0x0000001au, 0x00000003u, 0x0004002bu, 0x00000006u, 0x0000001bu, 0x00000000u, 0x0007002cu, 0x00000014u,
    0x0000001cu, 0x0000001bu, 0x0000001bu, 0x0000001bu, 0x0000001bu, 0x00040020u, 0x0000001du, 0x00000003u,
    0x00000014u, 0x0004002bu, 0x0000000au, 0x0000001fu, 0x00000001u, 0x0004002bu, 0x00000006u, 0x00000020u,
    0x3f800000u, 0x00040020u, 0x00000021u, 0x00000003u, 0x00000006u, 0x00050036u, 0x00000002u, 0x00000004u,
    0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x0004003du, 0x0000000au, 0x0000000eu, 0x0000000du,
    0x0004006fu, 0x00000006u, 0x0000000fu, 0x0000000eu, 0x00050083u, 0x00000006u, 0x00000011u, 0x0000000fu,
    0x00000010u, 0x00050041u, 0x00000012u, 0x00000013u, 0x00000009u, 0x0000000bu, 0x0003003eu, 0x00000013u,
    0x00000011u, 0x00050041u, 0x0000001du, 0x0000001eu, 0x0000001au, 0x0000000bu, 0x0003003eu, 0x0000001eu,
    0x0000001cu, 0x00050041u, 0x00000021u, 0x00000022u, 0x0000001au, 0x0000001fu, 0x0003003eu, 0x00000022u,
    0x00000020u, 0x000100fdu, 0x00010038u,
};

// Overwrite a storage word twice, then consume it as a vertex shader uniform.
// Only the second value produces the expected pixels.
bool storage_dependencies() {
    Fixture f;
    if (!f.init()) { return false; }
    if (!f.ctx.vertexStores) { return true; }
    setup(f);
    observe(f.instance);
    constexpr uint32_t id = 0x6000;
    constexpr Bindings<1> meta{
        {sizeof(asagiri_binding_layout), kVersion, 0, 0, 1, sizeof(asagiri_binding_entry), 0, 0},
        {{18, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, ASAGIRI_BINDING_SSBO, 0, 0x110, 1, 1}},
    };
    f.programs[id] = f.programs.at(kProgram);
    f.programs[id].stage_mask = 1;
    f.program_shaders[{id, 0}] = {sizeof(asagiri_shader), kVersion, kWrite, std::size(kWrite), &meta, sizeof(meta)};
    f.memory[kUniform].assign(16, 0);
    Words list{kNvnOpBindProgram, 784, 744, 40, id, 0, 1, 0, 1, 1};
    list.resize(4 + 744 / 4);
    list.insert(list.end(), {kNativeVersion, 40, id, 0, 1, 1, 1, 0, 1, 0});
    list.insert(list.end(), {kNvnOpBindBuffer, 32, 32, 0, 1, 0, 0, 0, kUniform, 0, 16, 0});
    auto discard = [&](uint32_t on) {
        list.insert(list.end(), {kNvnOpSetRaster, 32, 16, 16, 1, on, 0, 0, kNativeVersion, 16, 1, on});
    };
    discard(1);
    for (uint32_t first : {0u, 1u}) {
        list.insert(list.end(), {kNvnOpDraw, 40, 40, 0, 0, 0, 0, 1, 0, 0, first, 0, 0, 1});
    }
    discard(0);
    auto reader = draw(0, kFloat);
    list.insert(list.end(), reader.begin(), reader.end());
    return f.submit(list, kTarget) && verify(f, 0) && counts.begin == 4 && counts.end == 4 && !counts.in_pass_barriers;
}

bool overwrite() {
    Fixture f;
    if (!f.init()) { return false; }
    setup(f);
    constexpr uint32_t alias = 0x5000;
    auto& image = f.textures[alias] = f.textures.at(kTarget);
    image.address = kTexture;
    image.width = image.height = 2;
    image.linear_stride = 32;
    image.storage_size = image.layer_stride = 64;
    auto list = draw(0, kFloat);
    Words indexed(list.end() - 14, list.end());
    // The first draw sees the host upload. Clear its source, then resample only on the right.
    list.insert(list.end(), {kNvnOpClearTexture, 104, 104, 0, alias, 0, 1});
    list.resize(list.size() + 11);
    list.insert(list.end(), {0, 15, 0, 0, 0, 2, 2, 1, 0, bits(1), 0, bits(1)});
    list.insert(list.end(), {kNvnOpSetScissor, 24, 24, 0, 0, kSide / 2, 0, kSide / 2, kSide, 0});
    list.insert(list.end(), indexed.begin(), indexed.end());
    if (!f.submit(list, kTarget) || f.pixels.size() != kSide * kSide * 4) { return false; }
    for (unsigned y = 0; y < kSide; ++y) {
        for (unsigned x = 0; x < kSide; ++x) {
            const Pixel expected = x >= kSide / 2 ? Pixel{0, 255, 0, 255} : kTexels[y >= kSide / 2 ? 2 : 0];
            if (std::memcmp(f.pixels.data() + 4 * (y * kSide + x), expected.data(), 4)) { return false; }
        }
    }
    return true;
}

} // namespace

int main() {
    if (!storage_dependencies()) { std::fprintf(stderr, "storage dependencies failed\n"); return 7; }
    if (!overwrite()) { std::fprintf(stderr, "sample after clear failed\n"); return 5; }
    Fixture fixture;
    if (!fixture.init()) { return 1; }
    setup(fixture);
    observe(fixture.instance);
    // Alternate 30 uniform offsets within the same backing VkBuffer. The final draw
    // must replace the first draw's bad depth with the expected color.
    auto list = draw(0, kFloat);
    Words indexed(list.end() - 14, list.end());
    list.resize(list.size() - indexed.size());
    for (uint32_t i = 0; i < 200; ++i) {
        const uint32_t slot = i < 29 ? i + 1 : 0;
        if (slot) { fixture.memory[kUniform + 256 * slot] = fixture.memory.at(kUniform + 256); }
        list.insert(list.end(), {kNvnOpBindBuffer, 32, 32, 0, 0, 0, 0, 0, kUniform + 256 * slot, 0, 16, 0});
        list.insert(list.end(), indexed.begin(), indexed.end());
    }
    if (!fixture.submit(list, kTarget) || !verify(fixture, 0)) { return 2; }
    if (counts.begin != 1 || counts.end != 1 || counts.graphics != 1 || counts.viewport != 1 ||
        counts.scissor != 1 || counts.vertex != 1 || counts.index != 1 || counts.in_pass_barriers ||
        counts.allocate != 31 || counts.update != 31 ||
        (asagiri_test_loader(fixture.instance).has_vk13_dynamic_state && counts.cull != 1)) {
        std::fprintf(stderr, "passes %u/%u pipelines %u viewport %u scissor %u cull %u vertex %u index %u sets %u/%u\n",
                     counts.begin, counts.end, counts.graphics, counts.viewport, counts.scissor, counts.cull,
                     counts.vertex, counts.index, counts.allocate, counts.update);
        return 3;
    }
    counts = {};
    list = draw(0, kFloat);
    list.insert(list.end(), {kNvnOpSetViewport, 24, 24, 0, 0, 0, 0, bits(kSide / 2), bits(kSide), 0});
    list.insert(list.end(), indexed.begin(), indexed.end());
    list.insert(list.end(), {kNvnOpBarrier, 8, 8, 0, 1, 0});
    list.insert(list.end(), indexed.begin(), indexed.end());
    if (!fixture.submit(list, kTarget) || counts.begin != 2 || counts.end != 2 || counts.viewport != 2 ||
        counts.graphics != 1 || counts.in_pass_barriers) { return 4; }

    increment::setup(fixture);
    counts = {};
    list = draw(0, kFloat);
    const auto compute = increment::commands(true);
    list.insert(list.end(), compute.begin(), compute.end());
    list.insert(list.end(), indexed.begin(), indexed.end());
    if (!fixture.submit(list, kTarget) || !verify(fixture, 0) || counts.begin != 2 || counts.end != 2 ||
        counts.graphics != 2 || counts.viewport != 2 || counts.vertex != 2 || counts.index != 2) { return 6; }

    return 0;
}
