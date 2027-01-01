// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "graphics_pipeline.h"
#include "shader_interface.h"
#include "textured_fixture.h"

#include <cstdlib>

namespace {
// glslang -V -Os -g0 src1.vert
#if 0
#version 450
layout(location=0) in vec2 pos;
layout(location=1) out float amount;
void main() {
    gl_Position = vec4(pos, 0, 1);
    amount = 0.5;
}
#endif
constexpr uint32_t vert[] = {
    0x07230203, 0x00010000, 0x0008000b, 0x0000001e, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0008000f, 0x00000000, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000d, 0x00000012, 0x0000001c,
    0x00030047, 0x0000000b, 0x00000002, 0x00050048, 0x0000000b, 0x00000000, 0x0000000b, 0x00000000,
    0x00050048, 0x0000000b, 0x00000001, 0x0000000b, 0x00000001, 0x00050048, 0x0000000b, 0x00000002,
    0x0000000b, 0x00000003, 0x00050048, 0x0000000b, 0x00000003, 0x0000000b, 0x00000004, 0x00040047,
    0x00000012, 0x0000001e, 0x00000000, 0x00040047, 0x0000001c, 0x0000001e, 0x00000001, 0x00020013,
    0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017,
    0x00000007, 0x00000006, 0x00000004, 0x00040015, 0x00000008, 0x00000020, 0x00000000, 0x0004002b,
    0x00000008, 0x00000009, 0x00000001, 0x0004001c, 0x0000000a, 0x00000006, 0x00000009, 0x0006001e,
    0x0000000b, 0x00000007, 0x00000006, 0x0000000a, 0x0000000a, 0x00040020, 0x0000000c, 0x00000003,
    0x0000000b, 0x0004003b, 0x0000000c, 0x0000000d, 0x00000003, 0x00040015, 0x0000000e, 0x00000020,
    0x00000001, 0x0004002b, 0x0000000e, 0x0000000f, 0x00000000, 0x00040017, 0x00000010, 0x00000006,
    0x00000002, 0x00040020, 0x00000011, 0x00000001, 0x00000010, 0x0004003b, 0x00000011, 0x00000012,
    0x00000001, 0x0004002b, 0x00000006, 0x00000014, 0x00000000, 0x0004002b, 0x00000006, 0x00000015,
    0x3f800000, 0x00040020, 0x00000019, 0x00000003, 0x00000007, 0x00040020, 0x0000001b, 0x00000003,
    0x00000006, 0x0004003b, 0x0000001b, 0x0000001c, 0x00000003, 0x0004002b, 0x00000006, 0x0000001d,
    0x3f000000, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005,
    0x0004003d, 0x00000010, 0x00000013, 0x00000012, 0x00050051, 0x00000006, 0x00000016, 0x00000013,
    0x00000000, 0x00050051, 0x00000006, 0x00000017, 0x00000013, 0x00000001, 0x00070050, 0x00000007,
    0x00000018, 0x00000016, 0x00000017, 0x00000014, 0x00000015, 0x00050041, 0x00000019, 0x0000001a,
    0x0000000d, 0x0000000f, 0x0003003e, 0x0000001a, 0x00000018, 0x0003003e, 0x0000001c, 0x0000001d,
    0x000100fd, 0x00010038,
};

// glslang -V -Os -g0 src1.frag
#if 0
#version 450
layout(location=1) in float amount;
layout(location=0) out vec4 primary;
layout(location=1) out vec4 secondary;
void main() {
    primary = vec4(0, 1, 0, 1);
    secondary = vec4(0, 0, 0, amount);
}
#endif
constexpr uint32_t frag[] = {
    0x07230203, 0x00010000, 0x0008000b, 0x00000012, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0008000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000, 0x00000009, 0x0000000d, 0x0000000f,
    0x00030010, 0x00000004, 0x00000007, 0x00040047, 0x00000009, 0x0000001e, 0x00000000, 0x00040047,
    0x0000000d, 0x0000001e, 0x00000001, 0x00040047, 0x0000000f, 0x0000001e, 0x00000001, 0x00020013,
    0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017,
    0x00000007, 0x00000006, 0x00000004, 0x00040020, 0x00000008, 0x00000003, 0x00000007, 0x0004003b,
    0x00000008, 0x00000009, 0x00000003, 0x0004002b, 0x00000006, 0x0000000a, 0x00000000, 0x0004002b,
    0x00000006, 0x0000000b, 0x3f800000, 0x0007002c, 0x00000007, 0x0000000c, 0x0000000a, 0x0000000b,
    0x0000000a, 0x0000000b, 0x0004003b, 0x00000008, 0x0000000d, 0x00000003, 0x00040020, 0x0000000e,
    0x00000001, 0x00000006, 0x0004003b, 0x0000000e, 0x0000000f, 0x00000001, 0x00050036, 0x00000002,
    0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0003003e, 0x00000009, 0x0000000c,
    0x0004003d, 0x00000006, 0x00000010, 0x0000000f, 0x00070050, 0x00000007, 0x00000011, 0x0000000a,
    0x0000000a, 0x0000000a, 0x00000010, 0x0003003e, 0x0000000d, 0x00000011, 0x000100fd, 0x00010038,
};


void check(bool ok, const char* why) {
    if (!ok) { std::fprintf(stderr, "dual source: %s\n", why); std::abort(); }
}

void specialization() {
    using namespace asagiri_vk;
    PipelineKey pipeline{};
    asagiri_vk::RenderTargets targets{};
    targets.color_count = 1;
    targets.color[0].format = VK_FORMAT_R8G8B8A8_UNORM;
    auto& color = pipeline.bind_state[0];
    pipeline.has_bind_state[0] = true;
    color.logic_op = VK_LOGIC_OP_COPY;
    color.blend_enable[0] = 1;
    check(!uses_dual_src_blend(pipeline, targets), "ordinary blending");
    for (auto factor : {16, 17, 18, 19, 0x21, 0x22, 0x23, 0x24}) {
        pipeline.blend_targets[0].blend_func[1] = factor;
        check(uses_dual_src_blend(pipeline, targets), "secondary blend factor");
    }
    color.blend_enable[0] = 0;
    check(!uses_dual_src_blend(pipeline, targets), "blend disabled");
    color.blend_enable[0] = 1;
    color.logic_op = VK_LOGIC_OP_XOR;
    check(!uses_dual_src_blend(pipeline, targets), "logic op");
    color.logic_op = VK_LOGIC_OP_COPY;
    targets.color_count = 2;
    check(!uses_dual_src_blend(pipeline, targets), "multiple targets");
    targets.color_count = 1;
    targets.color[0].format = VK_FORMAT_R8_UINT;
    check(!uses_dual_src_blend(pipeline, targets), "integer target");

    std::string error;
    Words source(std::begin(frag), std::end(frag)), out, again;
    check(specialize_interface(source, false, 0, 0, out, error, true) &&
          out.size() == source.size() + 4, "emit one index");
    std::vector<uint32_t> location(out[3], ~0u), index(out[3], ~0u);
    unsigned inputs = 0, outputs = 0;
    for (size_t i = 5; i < out.size(); i += out[i] >> 16) {
        const auto* p = out.data() + i;
        if ((p[0] & 0xffff) == 71 && p[2] == 30) { location[p[1]] = p[3]; }
        if ((p[0] & 0xffff) == 71 && p[2] == 32) { index[p[1]] = p[3]; }
        if ((p[0] & 0xffff) != 59) { continue; }
        if (p[3] == 1 && location[p[2]] == 1 && index[p[2]] == ~0u) { ++inputs; }
        if (p[3] == 3 && location[p[2]] == 0 && index[p[2]] == 1) { ++outputs; }
    }
    check(inputs == 1 && outputs == 1, "preserve input and remap secondary output");
    check(specialize_interface(out, false, 0, 0, again, error, true) && again.empty(), "already specialized");
}
} // namespace

int main() {
    specialization();
    {
        Fixture ordinary;
        check(ordinary.init(), "ordinary fixture");
        setup(ordinary);
        check(ordinary.submit(draw(0, kFloat), kTarget) && verify(ordinary, 0), "ordinary blending");
    }
    Fixture f;
    check(f.init(), "fixture");
    if (!f.ctx.dualSrcBlend) { return 0; }
    setup(f);
    const asagiri_binding_layout vs{sizeof(vs), kVersion, 0, 0, 0, sizeof(asagiri_binding_entry), 1, 2};
    const asagiri_binding_layout fs{sizeof(fs), kVersion, 1, 1, 0, sizeof(asagiri_binding_entry), 2, 3};
    f.shaders[0] = {sizeof(asagiri_shader), kVersion, vert, std::size(vert), &vs, sizeof(vs)};
    f.shaders[1] = {sizeof(asagiri_shader), kVersion, frag, std::size(frag), &fs, sizeof(fs)};
    auto list = draw(1, kFloat);
    const Words indexed(list.end() - 14, list.end());
    list.resize(list.size() - 14);
    auto state = [&](Words native) {
        list.insert(list.end(), {kNvnOpBindState, 88, 32, 56, native[2], 1, 0, 0, 0, 0, 0, 0});
        native.resize(14);
        list.insert(list.end(), native.begin(), native.end());
    };
    state({kNativeVersion, 56, 0, 3, 8, 1});
    state({kNativeVersion, 56, 2, 0, 0, 0, 0, 0, 1, 1, 2, 18, 2, 1});
    list.insert(list.end(), indexed.begin(), indexed.end());
    check(f.submit(list, kTarget) && f.pixels.size() == kSide * kSide * 4, "render dual source");
    for (size_t i = 0; i < f.pixels.size(); i += 4) {
        const auto* p = f.pixels.data() + i;
        check((p[0] == 127 || p[0] == 128) && p[1] == 255 && !p[2] && p[3] == 255, "green plus half red");
    }
}
