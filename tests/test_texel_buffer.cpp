// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "render_fixture.h"

#include <algorithm>

namespace {

using namespace asagiri_op;
using Words = std::vector<uint32_t>;

constexpr uint32_t kVersion = ASAGIRI_INTERFACE_VERSION;
constexpr uint32_t kCompute = 5, kMask = 1u << kCompute;
constexpr uint32_t kProgram = 0x9000, kBuffer = 0x250100;
constexpr uint32_t kPool = 0x3000, kTable = 0x200000, kUniform = 0x300000;
constexpr uint32_t kGroups = 32, kLocalSize = 4, kCount = kGroups * kLocalSize, kBytes = kCount * 4;

// glslangValidator -V --target-env vulkan1.1 -Os -g0 texel.comp
// #version 450
// layout(local_size_x = 4) in;
// layout(set = 0, binding = 109, r32ui) uniform uimageBuffer pixels;
// void main() {
//     uint i = gl_GlobalInvocationID.x;
//     imageAtomicAdd(pixels, int(i), i + 17u);
// }
constexpr uint32_t kAtomicAdd[] = {
    0x07230203u, 0x00010300u, 0x0008000bu, 0x0000001fu, 0x00000000u, 0x00020011u, 0x00000001u, 0x00020011u,
    0x0000002fu, 0x0006000bu, 0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu,
    0x00000000u, 0x00000001u, 0x0006000fu, 0x00000005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000bu,
    0x00060010u, 0x00000004u, 0x00000011u, 0x00000004u, 0x00000001u, 0x00000001u, 0x00040047u, 0x0000000bu,
    0x0000000bu, 0x0000001cu, 0x00040047u, 0x00000012u, 0x00000021u, 0x0000006du, 0x00040047u, 0x00000012u,
    0x00000022u, 0x00000000u, 0x00040047u, 0x0000001eu, 0x0000000bu, 0x00000019u, 0x00020013u, 0x00000002u,
    0x00030021u, 0x00000003u, 0x00000002u, 0x00040015u, 0x00000006u, 0x00000020u, 0x00000000u, 0x00040017u,
    0x00000009u, 0x00000006u, 0x00000003u, 0x00040020u, 0x0000000au, 0x00000001u, 0x00000009u, 0x0004003bu,
    0x0000000au, 0x0000000bu, 0x00000001u, 0x0004002bu, 0x00000006u, 0x0000000cu, 0x00000000u, 0x00040020u,
    0x0000000du, 0x00000001u, 0x00000006u, 0x00090019u, 0x00000010u, 0x00000006u, 0x00000005u, 0x00000000u,
    0x00000000u, 0x00000000u, 0x00000002u, 0x00000021u, 0x00040020u, 0x00000011u, 0x00000000u, 0x00000010u,
    0x0004003bu, 0x00000011u, 0x00000012u, 0x00000000u, 0x00040015u, 0x00000014u, 0x00000020u, 0x00000001u,
    0x0004002bu, 0x00000006u, 0x00000017u, 0x00000011u, 0x00040020u, 0x00000019u, 0x0000000bu, 0x00000006u,
    0x0004002bu, 0x00000006u, 0x0000001bu, 0x00000001u, 0x0004002bu, 0x00000006u, 0x0000001du, 0x00000004u,
    0x0006002cu, 0x00000009u, 0x0000001eu, 0x0000001du, 0x0000001bu, 0x0000001bu, 0x00050036u, 0x00000002u,
    0x00000004u, 0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x00050041u, 0x0000000du, 0x0000000eu,
    0x0000000bu, 0x0000000cu, 0x0004003du, 0x00000006u, 0x0000000fu, 0x0000000eu, 0x0004007cu, 0x00000014u,
    0x00000015u, 0x0000000fu, 0x00050080u, 0x00000006u, 0x00000018u, 0x0000000fu, 0x00000017u, 0x0006003cu,
    0x00000019u, 0x0000001au, 0x00000012u, 0x00000015u, 0x0000000cu, 0x000700eau, 0x00000006u, 0x0000001cu,
    0x0000001au, 0x0000001bu, 0x0000000cu, 0x00000018u, 0x000100fdu, 0x00010038u,
};

constexpr uint32_t kImageBuffer = 1 | (1u << 8), kR32ui = 1u << 4, kBindless = 1u << 2;
struct Layout {
    asagiri_binding_layout header{sizeof(header), kVersion, kCompute, 0, 1, sizeof(asagiri_binding_entry), 0, 0};
    asagiri_binding_entry image{109, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 1, ASAGIRI_BINDING_IMG,
                                0, 72, 0, kImageBuffer | kR32ui};
};

Words commands(bool bind, bool bindless, uint32_t handle = 1) {
    Words list;
    auto append = [&](uint32_t code, const Words& raw, const Words& native = {}) {
        const auto r = uint32_t(raw.size() * 4), n = uint32_t(native.size() * 4);
        list.insert(list.end(), {code, r + n, r, n});
        list.insert(list.end(), raw.begin(), raw.end());
        list.insert(list.end(), native.begin(), native.end());
    };
    if (bind) {
        Words program{kProgram, 0, 1, 0, kMask, kMask};
        program.resize(744 / 4);
        constexpr uint32_t bytes = 40 + kProgramStageRecordBytes;
        Words native{kNativeVersion, bytes, kProgram, 0, 1, kMask, 1, 0, kMask, 1,
                     kCompute, 1, 0, 0, 0, 0, 0, kLocalSize, 1, 1};
        native.resize(bytes / 4);
        append(kNvnOpBindProgram, program, native);
        append(kNvnOpSetTexturePool, {kPool, 0, 1, 0});
        Words images{kCompute, 0, 1, 0, bindless ? 0u : handle};
        images.resize(144 / 4);
        append(kNvnOpBindImage, images);
        if (bindless) { append(kNvnOpBindBuffer, {0, kCompute, 0, 0, kUniform, 0, 16, 0}); }
    }
    append(kNvnOpDispatch, {kGroups, 1, 1, 0});
    return list;
}

bool run(bool bindless) {
    Layout layout;
    if (bindless) {
        layout.image.source_bank = 3;
        layout.image.source_offset = 1;
        layout.image.aux_flags |= kBindless;
    }
    render_test::Fixture f;
    if (!f.init()) { return false; }
    auto& p = f.programs[kProgram];
    p.size = sizeof(p);
    p.version = kVersion;
    p.stage_mask = kMask;
    p.set_ns = 1;
    p.compute_block[0] = kLocalSize;
    p.compute_block[1] = p.compute_block[2] = 1;
    f.shaders[kCompute] = {sizeof(asagiri_shader), kVersion, kAtomicAdd, std::size(kAtomicAdd), &layout, sizeof(layout)};
    // Raw atomics reinterpret an RGBA8 guest buffer as 32-bit unsigned words.
    constexpr uint32_t rgba = 0x08 | (2 << 7) | (2 << 10) | (2 << 13) | (2 << 16);
    constexpr uint32_t tic[8]{rgba, kBuffer, 0, 0, (6 << 23) | (kCount - 1)};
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
    f.memory[kUniform][4] = 1;
    auto& bytes = f.memory[kBuffer];
    bytes.resize(kBytes);
    for (uint32_t i = 0; i < kCount; ++i) {
        const uint32_t input = 100 + i;
        std::memcpy(bytes.data() + i * 4, &input, 4);
    }
    // The second dispatch inherits both bindings and reads the first dispatch's GPU-written texel buffer.
    if (!f.submit(commands(true, bindless)) || !f.submit(commands(false, bindless))) { return false; }
    // Rebind slot zero to the empty TIC. Writes now target isolated scratch storage.
    if (!bindless && !f.submit(commands(true, false, 0))) { return false; }
    const auto range = std::pair<uint64_t, uint64_t>{kBuffer, kBytes};
    if (std::count(f.written.begin(), f.written.end(), range) != 2) {
        std::fprintf(stderr, "missing writable texel buffer range on dispatch\n");
        return false;
    }
    const asagiri_range request{sizeof(request), kVersion, kBuffer, kBytes};
    if (asagiri_range_need_read(f.instance, &request) != ASAGIRI_RESULT_OK) { return false; }
    for (uint32_t i = 0; i < kCount; ++i) {
        const uint32_t expected = 100 + i + 2 * (i + 17);
        uint32_t actual;
        std::memcpy(&actual, bytes.data() + i * 4, 4);
        if (actual != expected) {
            std::fprintf(stderr, "compute word %u, expected %u, got %u\n", i, expected, actual);
            return false;
        }
    }
    return true;
}

} // namespace

int main() { return run(false) && run(true) ? 0 : 1; }
