// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "render_fixture.h"

#include <algorithm>

namespace {

using namespace asagiri_op;
using Words = std::vector<uint32_t>;

constexpr uint32_t kVersion = ASAGIRI_INTERFACE_VERSION;
constexpr uint32_t kCompute = 5, kMask = 1u << kCompute;
constexpr uint32_t kProgram = 0x9000, kBuffer = 0x250000;
constexpr uint32_t kGroups = 32, kLocalSize = 4, kCount = kGroups * kLocalSize, kBytes = kCount * 4;

// glslangValidator -V --target-env vulkan1.1 -Os -g0 increment.comp
// #version 450
// layout(local_size_x = 4) in;
// layout(std430, set = 0, binding = 18) buffer Data { uint values[]; };
// void main() {
//     uint i = gl_GlobalInvocationID.x;
//     values[i] = values[i] * 3u + i + 17u;
// }
constexpr uint32_t kIncrement[] = {
    0x07230203u, 0x00010300u, 0x0008000bu, 0x00000025u, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000bu,
    0x00000001u, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0x00000000u, 0x0003000eu, 0x00000000u, 0x00000001u,
    0x0006000fu, 0x00000005u, 0x00000004u, 0x6e69616du, 0x00000000u, 0x0000000bu, 0x00060010u, 0x00000004u,
    0x00000011u, 0x00000004u, 0x00000001u, 0x00000001u, 0x00040047u, 0x0000000bu, 0x0000000bu, 0x0000001cu,
    0x00040047u, 0x00000010u, 0x00000006u, 0x00000004u, 0x00030047u, 0x00000011u, 0x00000002u, 0x00050048u,
    0x00000011u, 0x00000000u, 0x00000023u, 0x00000000u, 0x00040047u, 0x00000013u, 0x00000021u, 0x00000012u,
    0x00040047u, 0x00000013u, 0x00000022u, 0x00000000u, 0x00040047u, 0x00000024u, 0x0000000bu, 0x00000019u,
    0x00020013u, 0x00000002u, 0x00030021u, 0x00000003u, 0x00000002u, 0x00040015u, 0x00000006u, 0x00000020u,
    0x00000000u, 0x00040017u, 0x00000009u, 0x00000006u, 0x00000003u, 0x00040020u, 0x0000000au, 0x00000001u,
    0x00000009u, 0x0004003bu, 0x0000000au, 0x0000000bu, 0x00000001u, 0x0004002bu, 0x00000006u, 0x0000000cu,
    0x00000000u, 0x00040020u, 0x0000000du, 0x00000001u, 0x00000006u, 0x0003001du, 0x00000010u, 0x00000006u,
    0x0003001eu, 0x00000011u, 0x00000010u, 0x00040020u, 0x00000012u, 0x0000000cu, 0x00000011u, 0x0004003bu,
    0x00000012u, 0x00000013u, 0x0000000cu, 0x00040015u, 0x00000014u, 0x00000020u, 0x00000001u, 0x0004002bu,
    0x00000014u, 0x00000015u, 0x00000000u, 0x00040020u, 0x00000018u, 0x0000000cu, 0x00000006u, 0x0004002bu,
    0x00000006u, 0x0000001bu, 0x00000003u, 0x0004002bu, 0x00000006u, 0x0000001fu, 0x00000011u, 0x0004002bu,
    0x00000006u, 0x00000022u, 0x00000004u, 0x0004002bu, 0x00000006u, 0x00000023u, 0x00000001u, 0x0006002cu,
    0x00000009u, 0x00000024u, 0x00000022u, 0x00000023u, 0x00000023u, 0x00050036u, 0x00000002u, 0x00000004u,
    0x00000000u, 0x00000003u, 0x000200f8u, 0x00000005u, 0x00050041u, 0x0000000du, 0x0000000eu, 0x0000000bu,
    0x0000000cu, 0x0004003du, 0x00000006u, 0x0000000fu, 0x0000000eu, 0x00060041u, 0x00000018u, 0x00000019u,
    0x00000013u, 0x00000015u, 0x0000000fu, 0x0004003du, 0x00000006u, 0x0000001au, 0x00000019u, 0x00050084u,
    0x00000006u, 0x0000001cu, 0x0000001au, 0x0000001bu, 0x00050080u, 0x00000006u, 0x0000001eu, 0x0000001cu,
    0x0000000fu, 0x00050080u, 0x00000006u, 0x00000020u, 0x0000001eu, 0x0000001fu, 0x0003003eu, 0x00000019u,
    0x00000020u, 0x000100fdu, 0x00010038u,
};

constexpr struct {
    asagiri_binding_layout header;
    asagiri_binding_entry ssbo;
} kLayout{
    {sizeof(asagiri_binding_layout), kVersion, kCompute, 0, 1, sizeof(asagiri_binding_entry), 0, 0},
    {18, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, ASAGIRI_BINDING_SSBO, 0, 0x310, 1, 1},
};

Words commands(bool bind) {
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
        append(kNvnOpBindBuffer, {1, kCompute, 0, 0, kBuffer, 0, kBytes, 0});
    }
    append(kNvnOpDispatch, {kGroups, 1, 1, 0});
    return list;
}

} // namespace

int main() {
    render_test::Fixture f;
    if (!f.init()) { return 1; }
    auto& p = f.programs[kProgram];
    p.size = sizeof(p);
    p.version = kVersion;
    p.stage_mask = kMask;
    p.set_ns = 1;
    p.compute_block[0] = kLocalSize;
    p.compute_block[1] = p.compute_block[2] = 1;
    f.shaders[kCompute] = {sizeof(asagiri_shader), kVersion, kIncrement, std::size(kIncrement), &kLayout, sizeof(kLayout)};
    auto& bytes = f.memory[kBuffer];
    bytes.resize(kBytes);
    for (uint32_t i = 0; i < kCount; ++i) {
        const uint32_t input = 100 + i;
        std::memcpy(bytes.data() + i * 4, &input, 4);
    }
    // The second dispatch inherits both bindings and reads the first dispatch's GPU-written SSBO.
    if (!f.submit(commands(true)) || !f.submit(commands(false))) { return 1; }
    // No invocation means no output ownership, even with the previous writable SSBO still bound.
    if (!f.submit({kNvnOpDispatch, 16, 16, 0, 32, 0, 1, 0})) { return 1; }
    const auto range = std::pair<uint64_t, uint64_t>{kBuffer, kBytes};
    if (std::count(f.written.begin(), f.written.end(), range) != 2) {
        std::fprintf(stderr, "missing writable SSBO range on dispatch\n");
        return 1;
    }
    const asagiri_range request{sizeof(request), kVersion, kBuffer, kBytes};
    if (asagiri_range_need_read(f.instance, &request) != ASAGIRI_RESULT_OK) { return 1; }
    for (uint32_t i = 0; i < kCount; ++i) {
        const uint32_t first = (100 + i) * 3 + i + 17;
        const uint32_t expected = first * 3 + i + 17;
        uint32_t actual;
        std::memcpy(&actual, bytes.data() + i * 4, 4);
        if (actual != expected) {
            std::fprintf(stderr, "compute word %u, expected %u, got %u\n", i, expected, actual);
            return 1;
        }
    }
    // Read and transform 64 disjoint input pages in one command buffer.
    constexpr uint32_t base = 0x400000;
    Words batch;
    for (unsigned i = 0; i < 64; ++i) {
        const uint32_t address = base + 4096 * i;
        f.memory[address].assign(4096, uint8_t(i));
        batch.insert(batch.end(), {kNvnOpBindBuffer, 32, 32, 0, 1, kCompute, 0, 0, address, 0, kBytes, 0,
                                   kNvnOpDispatch, 16, 16, 0, kGroups, 1, 1, 0});
    }
    if (!f.submit(batch)) { return 1; }
    for (unsigned i = 0; i < 64; ++i) {
        const uint32_t address = base + 4096 * i;
        asagiri_range range{sizeof(range), kVersion, address, kBytes};
        if (asagiri_range_need_read(f.instance, &range) != ASAGIRI_RESULT_OK) { return 1; }
        for (unsigned j = 0; j < kCount; ++j) {
            uint32_t value;
            std::memcpy(&value, f.memory[address].data() + j * 4, 4);
            if (value != 0x01010101u * i * 3 + j + 17) { return 1; }
        }
    }
    return 0;
}
