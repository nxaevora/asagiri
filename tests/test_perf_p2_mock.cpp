// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "pipeline_fixture.h"

int main() {
    VulkanLoader vk;
    VkMock mock;
    setup(vk, mock);
    vk.has_vk13_dynamic_state = true;
    GraphicsPipelineCache cache;
    cache.init(vk, device);
    GraphicsShaders shaders;
    shaders[0] = std::make_shared<CachedShader>();
    shaders[0]->stage = VK_SHADER_STAGE_VERTEX_BIT;
    shaders[0]->module = reinterpret_cast<VkShaderModule>(8);
    shaders[0]->uid = 1;
    VkRecordState state;
    asagiri_op::Draw draw{};
    draw.mode = 4;
    draw.count = 3;
    RenderPassController pass;
    RecordedStateShadow shadow;
    VertexBindings bindings;
    auto t = targets();
    std::string error;
    asagiri_op::ClearColor clear{2, 15, {}};
    asagiri_op::ClearDepthStencil depth{std::bit_cast<uint32_t>(1.f), 1, 0, 0};
    check(pass.clear_color(vk, cb, t, state, clear, cache, error), "load clear");
    check(pass.clear_depth_stencil(vk, cb, t, state, depth, cache, error), "in-pass depth clear");
    auto issue = [&] {
        check(pass.begin(vk, cb, t, error), "begin");
        check(cache.bind(cb, t, state, draw, shaders, layout, bindings, error, &shadow), "pipeline");
        state.dirty_mask = 0;
        vk.commands.draw(cb, 3, 1, 0, 0);
    };
    for (unsigned i = 0; i < 100; ++i) {
        state.dirty_mask = kDirtyBuffers | kDirtyDescriptors;
        issue();
    }
    check(capture.begin == 1 && !capture.end && capture.clear == 1 && mock.draws.size() == 100 &&
          capture.bind == 1 && capture.culls == 1 && mock.viewports.size() == 1 && mock.scissors.size() == 1,
          "one pass and one state emission");
    state.viewports[0] = {true, 0, 0, 640, 480, 0, 1};
    state.dirty_mask = kDirtyDynamicState;
    issue();
    check(mock.viewports.size() == 2 && capture.culls == 1 && capture.bind == 1, "only viewport changes");
    t.color[2].view = reinterpret_cast<VkImageView>(9);
    state.dirty_mask = kDirtyTargets;
    issue();
    t.depth_read_only = true;
    issue();
    pass.end(vk, cb);
    check(capture.begin == 3 && capture.end == 3 &&
          capture.depth.imageLayout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL, "attachment changes");
    shadow.invalidate_graphics();
    issue();
    pass.end(vk, cb);
    check(capture.bind == 2 && capture.culls == 2 && mock.viewports.size() == 3, "new command buffer");
}
