// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "render_fixture.h"
#include "record_counts.h"
#include "sparse_shaders.h"
#include "village_shaders.h"

#include <array>
#include <bit>
#include <initializer_list>

namespace {

using namespace asagiri_op;
using namespace render_test;
using Words = std::vector<uint32_t>;

constexpr uint32_t kVersion = ASAGIRI_INTERFACE_VERSION;
constexpr uint32_t kShadow = 0x1000, kDepth = 0x2000, kNormal = 0x3000, kDisplay = 0x4000;
constexpr uint32_t kPool = 0x5000, kTable = 0x500000, kWidth = 32, kHeight = 8;
constexpr asagiri_binding_layout kVs{sizeof(kVs), kVersion, 0, 0, 0, sizeof(asagiri_binding_entry), 0, 0};
constexpr asagiri_binding_layout kDepthFs{sizeof(kDepthFs), kVersion, 1, 1, 0, sizeof(asagiri_binding_entry), 0, 0};
constexpr asagiri_binding_layout kShadowFs{sizeof(kShadowFs), kVersion, 1, 1, 0, sizeof(asagiri_binding_entry), 0, 3};
constexpr asagiri_binding_layout kIntegerVs{sizeof(kIntegerVs), kVersion, 0, 0, 0, sizeof(asagiri_binding_entry), 1, 0};
constexpr asagiri_binding_layout kIntegerFs{sizeof(kIntegerFs), kVersion, 1, 1, 0, sizeof(asagiri_binding_entry), 0, 2};
constexpr struct {
    asagiri_binding_layout header;
    asagiri_binding_entry entries[3];
} kResolveFs{
    {sizeof(asagiri_binding_layout), kVersion, 1, 1, 3, sizeof(asagiri_binding_entry), 0, 1},
    {{34, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, ASAGIRI_BINDING_TEX, 2, 8, 0, 1u << 16},
     {35, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, ASAGIRI_BINDING_TEX, 2, 10, 0, 1u << 16},
     {36, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, ASAGIRI_BINDING_TEX, 2, 12, 0, 1u << 16}},
};

uint32_t bits(float x) { return std::bit_cast<uint32_t>(x); }

template <size_t N, typename T> asagiri_shader shader(const uint32_t (&code)[N], const T& bindings) {
    return {sizeof(asagiri_shader), kVersion, code, N, &bindings, sizeof(bindings)};
}

void setup(Fixture& f) {
    f.shaders[0] = shader(kSparseVertex, kVs);
    auto& pool = f.pools[kPool];
    pool.size = sizeof(pool);
    pool.version = kVersion;
    pool.pool_kind = ASAGIRI_POOL_TEXTURE;
    pool.gpu_address = pool.storage_address = kTable;
    pool.entry_count = 4;
    pool.byte_size = 32 * pool.entry_count;
    f.memory[kTable].resize(pool.byte_size);
    auto texture = [&](uint32_t id, uint32_t format, uint32_t tic0) {
        auto& t = f.textures[id];
        t.size = sizeof(t);
        t.version = kVersion;
        t.address = id * 256;
        t.target = 1;
        t.format = format;
        t.depth_stencil = id == kDepth;
        t.width = kWidth;
        t.height = kHeight;
        t.depth = t.samples = t.levels = t.block_width = t.block_height = 1;
        t.bytes_per_block = id == kShadow ? 1 : 4;
        t.dim = 2;
        t.linear_stride = t.bytes_per_block * kWidth;
        t.storage_size = t.layer_stride = t.linear_stride * kHeight;
        f.memory[t.address].resize(t.storage_size);
        if (!tic0) { return; }
        const uint32_t tic[8]{tic0 | (2 << 19) | (3 << 22), uint32_t(t.address), 2 << 21,
                              uint32_t(t.linear_stride / 32), (1 << 23) | (kWidth - 1), kHeight - 1};
        std::memcpy(f.memory[kTable].data() + (id >> 12) * sizeof(tic), tic, sizeof(tic));
    };
    texture(kShadow, 0x03, 0x1d | (4 << 7));
    texture(kDepth, 0x34, 0x2f | (7 << 7));
    texture(kNormal, 0x13, 0x0c | (1 << 7) | (1 << 10));
    texture(kDisplay, 0x25, 0);
}

struct Commands {
    Words list;
    void append(uint32_t op, const Words& raw, const Words& native = {}) {
        const auto r = uint32_t(raw.size() * 4), n = uint32_t(native.size() * 4);
        list.insert(list.end(), {op, r + n, r, n});
        list.insert(list.end(), raw.begin(), raw.end());
        list.insert(list.end(), native.begin(), native.end());
    }
    void program(Fixture& f, uint32_t id, bool fragment = true) {
        auto& p = f.programs[id];
        p.size = sizeof(p);
        p.version = kVersion;
        p.set_ns = 1;
        p.stage_mask = fragment ? 3 : 1;
        Words raw{id, 0, 1, 0, 3, p.stage_mask};
        raw.resize(744 / 4);
        const uint32_t count = fragment ? 2 : 1, size = 40 + count * kProgramStageRecordBytes;
        Words native{kNativeVersion, size, id, 0, 1, 3, 1, 0, p.stage_mask, count};
        native.resize(size / 4);
        if (fragment) { native[(40 + kProgramStageRecordBytes) / 4] = 1; }
        append(kNvnOpBindProgram, raw, native);
    }
    void targets(std::initializer_list<uint32_t> colors, bool depth) {
        Words raw(512 / 4);
        raw[0] = colors.size();
        size_t offset = 8 / 4;
        for (auto id : colors) {
            raw[offset] = id;
            raw[offset + 2] = id != 0;
            offset += 56 / 4;
        }
        if (depth) {
            raw[456 / 4] = kDepth;
            raw[464 / 4] = 1;
        }
        append(kNvnOpSetRenderTargets, raw);
    }
    void depth_state(bool enabled, bool write) {
        Words native{kNativeVersion, 64, 1, enabled, write, 2}; // LESS
        native.resize(64 / 4);
        append(kNvnOpBindState, {1, 1, 0, 0, 0, 0, 0, 0}, native);
    }
    void scissor(uint32_t x, uint32_t width) { append(kNvnOpSetScissor, {0, x, 0, width, kHeight, 0}); }
    void draw() { append(kNvnOpDraw, {0, 4, 0, 3, 0, 0, 0, 0, 0, 1}); }
};

bool sparse_shadow(Fixture& f) {
    // Both interfaces start as float. The draw must specialize VS location 0 to signed and FS location 1 to unsigned.
    f.shaders[0] = shader(kIntegerInput, kIntegerVs);
    f.shaders[1] = shader(kIntegerOutput, kIntegerFs);
    constexpr uint32_t vertices = 0x600000;
    f.memory[vertices] = {255, 255, 3, 255, 255, 3, 0, 0}; // RG8_SINT triangle (-1,-1), (3,-1), (-1,3).
    Commands cmd;
    cmd.program(f, 0xa000);
    cmd.targets({0, kShadow}, false);
    cmd.depth_state(false, false);
    cmd.scissor(3 * kWidth / 4, kWidth / 4);
    cmd.append(kNvnOpBindBuffer, {2, 0, 0, 0, vertices, 0, 8, 0});
    Words stream{1, 2};
    stream.resize(136 / 4);
    cmd.append(kNvnOpBindVertexStream, stream);
    Words attrib{1};
    attrib.resize(72 / 4);
    cmd.append(kNvnOpBindVertexAttrib, attrib, {kNativeVersion, 24, 1, 0x10, 0, 0});
    cmd.draw();
    return f.submit(cmd.list);
}

bool draw(Fixture& f) {
    Commands vs;
    vs.program(f, 0x6000, false);
    vs.targets({}, false);
    vs.append(kNvnOpSetRaster, {1, 1, 0, 0}, {kNativeVersion, 16, 1, 1});
    vs.draw(); // Attachmentless rasterizer discard still executes the vertex stage.
    vs.append(kNvnOpSetRaster, {1, 0, 0, 0}, {kNativeVersion, 16, 1, 0});
    vs.targets({}, true);
    vs.append(kNvnOpClearDepthStencil, {bits(1), 1, 0, 0});
    vs.depth_state(true, true);
    vs.scissor(0, kWidth / 4);
    if (f.ctx.depthBiasClamp) {
        // Saturate the constant offset against the negative clamp independently of depth precision.
        vs.append(kNvnOpBindState, {3, 1, 0, 0, 0, 0, 0, 0}, {kNativeVersion, 32, 3, 0, 0, 2, 4, 0});
        vs.append(kNvnOpSetRaster, {2, 0, bits(-0x1p27f), bits(-0.0625f)},
                  {kNativeVersion, 24, 2, 0, bits(-0x1p28f), bits(-0.0625f)});
    }
    vs.draw();
    if (!f.submit(vs.list)) { return false; }

    f.shaders[1] = shader(kDepthFragment, kDepthFs);
    Commands depth;
    depth.program(f, 0x7000);
    depth.append(kNvnOpBindState, {3, 1, 0, 0, 0, 0, 0, 0}, {kNativeVersion, 32, 3, 0, 0, 2, 0, 0});
    depth.scissor(kWidth / 4, kWidth / 4);
    depth.draw(); // Same depth-only target, explicit gl_FragDepth.
    if (!f.submit(depth.list)) { return false; }

    f.shaders[1] = shader(kShadowFragment, kShadowFs);
    Commands shadow;
    shadow.program(f, 0x8000);
    shadow.targets({kShadow, kNormal}, true);
    shadow.scissor(0, kWidth);
    shadow.append(kNvnOpClearColor, {0, 1, 47, 0, 0, 0});
    shadow.append(kNvnOpClearColor, {1, 3, bits(1), bits(-1), 0, 0});
    shadow.depth_state(true, false);
    shadow.draw(); // z = 0.5 passes only on the untouched half.
    return f.submit(shadow.list) && sparse_shadow(f);
}

bool resolve_pixels(Fixture& f, uint32_t program, const asagiri_shader& fragment) {
    f.shaders[0] = shader(kSparseVertex, kVs);
    f.shaders[1] = fragment;
    Commands resolve;
    resolve.program(f, program);
    resolve.targets({kDisplay}, true);
    resolve.depth_state(false, false);
    resolve.scissor(0, kWidth);
    // A skipped second draw must not inherit the first resolve's pixels.
    resolve.append(kNvnOpClearColor, {0, 15, 0, 0, 0, 0});
    resolve.append(kNvnOpSetTexturePool, {kPool, 0, 1, 0});
    for (uint32_t i = 0; i < 3; ++i) { resolve.append(kNvnOpBindTexture, {1, i, i + 1, 0, 0, 0}); }
    for (unsigned i = 0; i < 5; ++i) { resolve.draw(); }
    counts = {};
    return f.submit(resolve.list, kDisplay) && counts.begin == 2 && counts.end == 2 &&
           counts.read_only == 1 && counts.in_pass_barriers == 0;
}

bool verify(const Fixture& f) {
    if (f.pixels.size() != kWidth * kHeight * 4) { return false; }
    using Pixel = std::array<uint8_t, 4>;
    const Pixel quarters[] = {
        {47, uint8_t(f.ctx.depthBiasClamp ? 112 : 128), 255, 0}, // VS depth, optionally clamped bias.
        {47, 64, 255, 0},                                       // Explicit gl_FragDepth.
        {203, 255, 0, 255},                                     // Native uint output.
        {139, 255, 0, 255},                                     // Specialized sparse output.
    };
    for (size_t i = 0; i < kWidth * kHeight; ++i) {
        const auto x = i % kWidth;
        const auto& want = quarters[x / (kWidth / 4)];
        const auto* p = f.pixels.data() + i * 4;
        if (std::memcmp(p, want.data(), 4) != 0) {
            std::fprintf(stderr, "pixel (%zu,%zu) got %u %u %u %u, expected %u %u %u %u\n",
                         x, i / kWidth, p[0], p[1], p[2], p[3], want[0], want[1], want[2], want[3]);
            return false;
        }
    }
    return true;
}

} // namespace

int main() {
    Fixture f;
    if (!f.init()) { return 1; }
    setup(f);
    observe(f.instance);
    if (!draw(f) || !resolve_pixels(f, 0x9000, shader(kResolveFragment, kResolveFs)) || !verify(f)) { return 1; }
    // Only binding 34 should change type, though bindings 35 and 36 share its original float image type.
    return resolve_pixels(f, 0xb000, shader(kResolveFloatFragment, kResolveFs)) && verify(f) ? 0 : 1;
}
