// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "backend.h"
#include "pipeline_fixture.h"
#include "record_counts.h"
#include "textured_fixture.h"

namespace asagiri_vk {
extern thread_local uint64_t asagiri_test_pipeline_lookups;
}

namespace {

// Force a shadow miss so this observes the hot table separately from the
// immediately preceding pipeline and the full unordered map.
void hot_pipelines() {
    VulkanLoader vk;
    VkMock mock;
    setup(vk, mock);
    vk.has_vk13_dynamic_state = true;
    GraphicsPipelineCache cache;
    cache.init(vk, device);
    auto vs = std::make_unique<CachedShader>();
    GraphicsShaders shaders{vs.get()};
    vs->uid = 7;
    vs->module = reinterpret_cast<VkShaderModule>(8);
    vs->stage = VK_SHADER_STAGE_VERTEX_BIT;
    vs->bindings.header.in_mask = 1;
    VkRecordState state;
    auto& input = state.pipeline.vertex_layout;
    input.attrib_count = input.stream_count = 1;
    input.attribs[0] = {1, kFloat.format, 0, 0};
    input.stride[0] = kFloat.stride;
    auto t = targets();
    RecordedStateShadow shadow;
    VertexBindings vb;
    Draw d{kDrawKindIndexed, 4};
    std::string error;
    auto bind = [&](bool full, const char* why) {
        const auto before = asagiri_test_pipeline_lookups;
        check(cache.bind(cb, t, state, d, shaders, layout, vb, error, &shadow), "pipeline bind");
        check(asagiri_test_pipeline_lookups == before + full, why);
    };
    bind(true, "initial epoch zero");
    bind(true, "standalone states bypass hot cache");
    state.state_epoch = 11;
    bind(true, "first in epoch");
    bind(false, "hot hit");
    ++state.fixed_state_rev;
    bind(true, "fixed revision");
    ++state.vertex_layout_rev;
    bind(true, "vertex revision");
    apply_buffer(state, {2, 0, 0, 0, kVertices, 40});
    bind(true, "new vertex stream");
    vb = {};
    bind(false, "reuse stream");
    check(vb.used[0] && !vb.used[16], "hot hit restores vertex input");
    ++state.fb_rev;
    bind(true, "framebuffer revision");
    d.mode = 1;
    bind(true, "line class");
    d.mode = 3;
    state.pipeline.bind_state[9].restart_enable = 1;
    bind(false, "line strip shares line class");
    check(capture.restart && capture.topology == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP &&
          shadow.topology == capture.topology, "actual topology after a hot hit");
    state.dynamic_dirty_mask = kDynRasterDepth;
    state.dirty_mask = kDirtyDynamicState;
    state.pipeline.bind_state[9].restart_enable = 0;
    bind(false, "reuse after line strip");
    check(!capture.restart && capture.topology == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP, "reuse preserves topology");
    state.dirty_mask = kDirtyAll;
    state.dynamic_dirty_mask = kDynAll;
    state.pipeline.raster.discard = 1;
    bind(true, "raster discard");
    ++vs->uid;
    bind(true, "specialized shader");
    ++state.state_epoch;
    bind(true, "submission epoch");
    vk.has_vk13_dynamic_state = false;
    bind(true, "static topology fallback");
    bind(true, "fallback bypasses hot cache");
}

void dynamic_groups() {
    Fixture f;
    check(f.init(), "dynamic state fixture");
    setup(f);
    observe(f.instance);
    auto& vk = asagiri_test_loader(f.instance);
    static auto blend = vk.commands.set_blend_constants;
    static auto stencil = vk.commands.set_stencil_reference;
    static auto bias = vk.cmdSetDepthBias;
    static unsigned blends, refs, biases;
    vk.commands.set_blend_constants = [](VkCommandBuffer c, const float* color) {
        if (color[0] == 0.5f) { ++blends; }
        blend(c, color);
    };
    vk.commands.set_stencil_reference = [](VkCommandBuffer c, VkStencilFaceFlags face, uint32_t ref) {
        if (ref == 11) { ++refs; }
        stencil(c, face, ref);
    };
    vk.cmdSetDepthBias = [](VkCommandBuffer c, float units, float clamp, float factor) {
        if (units == 2.f) { ++biases; }
        bias(c, units, clamp, factor);
    };
    auto list = draw(0, kFloat);
    const Words repeat(list.end() - 14, list.end());
    auto then_draw = [&](const Words& op) {
        list.insert(list.end(), op.begin(), op.end());
        list.insert(list.end(), repeat.begin(), repeat.end());
    };
    then_draw({kNvnOpSetScissor, 24, 24, 0, 0, 0, 0, kSide / 2, kSide, 0});
    then_draw({kNvnOpSetBlendColor, 16, 16, 0, bits(0.5f), 0, 0, 0});
    then_draw({kNvnOpSetStencil, 16, 16, 0, 0, 3, 11, 0});
    then_draw({kNvnOpSetRaster, 40, 16, 24, 2, 0, bits(2), 0, kNativeVersion, 24, 2, 0, bits(2), 0});
    check(f.submit(list, kTarget) && verify(f, 0), "dynamic state pixels");
    check(counts.scissor == 2 && counts.viewport == 1 && blends == 1 && refs == 2 && biases == 1,
          "each dirty group emits its changed commands");
}

void hazards() {
    using namespace asagiri_res;
    VulkanLoader vk;
    vk.has_transform_feedback = true;
    static unsigned barriers;
    vk.cmdPipelineBarrier = [](VkCommandBuffer, VkPipelineStageFlags, VkPipelineStageFlags, VkDependencyFlags,
                               uint32_t, const VkMemoryBarrier*, uint32_t, const VkBufferMemoryBarrier*,
                               uint32_t, const VkImageMemoryBarrier*) { ++barriers; };
    RecordContext ctx;
    Batch batch;
    batch.plan.writes.emplace_back();
    Work work;
    work.used_streams = 1;
    VkRecordState state;
    apply_buffer(state, {2, 0, 0, 0, kVertices, 40});
    apply_buffer(state, {3, 0, 0, 0, kVertices + 36, 4});
    Draw d{};
    auto issue = [&] { ctx.access(batch, work, state, &d, vk, cb); };
    ctx.transfer({kVertices + 40, 20}, {});
    issue();
    issue();
    check(barriers == 0 && ctx.read.size() == 1 && ctx.overlaps_any({kVertices, 4}),
          "adjacent transfer, deduplicated read");
    check(std::any_of(std::begin(ctx.read_seen), std::end(ctx.read_seen),
                      [&](auto& s) { return s.address == kVertices && s.revision == ctx.written_rev; }),
          "published read cached");
    work.feedback_mask = 1;
    issue();
    check(barriers == 1 && ctx.read.size() == 1 && ctx.written.size() == 1, "XFB WAR and full publication");
    work.feedback_mask = 0;
    issue();
    check(barriers == 2 && ctx.written.empty(), "XFB RAW despite same-draw read publication");
    ctx.defer_control({kVertices, 4});
    ctx.pending_xfb_updates.push_back({});
    vk.cmdUpdateBuffer = [](VkCommandBuffer, VkBuffer, VkDeviceSize, VkDeviceSize, const void*) {};
    issue();
    check(barriers == 3 && ctx.pending_xfb_spans.empty(), "deferred control invalidates read check");
    ctx.before_transfer(vk, cb, {kVertices + 39, 1}, true);
    check(barriers == 4 && ctx.read.empty(), "transfer WAR");

    // A writer visited before the VB must not let the later read cache the
    // post-write revision. Only the following draw needs a dependency.
    CachedShader writer;
    writer.bindings.entries.push_back({18, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, ASAGIRI_BINDING_SSBO,
                                       0, 0x110, 1, 1});
    auto& stage = work.stages.append(batch.stages);
    stage.shader = &writer;
    stage.static_dev_mask = 1;
    stage.descriptors.append(batch.descriptors).device = {kVertices, 4};
    work.buffer_writer = true;
    issue();
    check(barriers == 4, "no self-dependency");
    work.stages = {};
    work.buffer_writer = false;
    issue();
    check(barriers == 5, "read after SSBO and VB alias");
}

void vertex_replay() {
    Fixture f;
    check(f.init(), "vertex fixture");
    setup(f);
    observe(f.instance);
    constexpr auto blank = kVertices + 1024;
    f.memory[blank].resize(40);
    auto list = draw(0, {kFloat.format, blank, kFloat.stride});
    const Words repeat(list.end() - 14, list.end());
    list.insert(list.end(), repeat.begin(), repeat.end());
    list.insert(list.end(), {kNvnOpBindBuffer, 32, 32, 0, 2, 0, 0, 0, kVertices, 0, 40, 0});
    list.insert(list.end(), repeat.begin(), repeat.end());
    check(f.submit(list, kTarget) && verify(f, 0) && counts.vertex == 2, "worker rebinds changed VB offset");
    // A changed range at the same offset must also refresh the Vulkan binding.
    f.memory[kVertices].resize(48);
    list.insert(list.end(), {kNvnOpBindBuffer, 32, 32, 0, 2, 0, 0, 0, kVertices, 0, 48, 0});
    list.insert(list.end(), repeat.begin(), repeat.end());
    counts = {};
    check(f.submit(list, kTarget) && verify(f, 0) && counts.vertex == 3, "worker rebinds changed VB size");
    VkRecordState state;
    state.vb_dirty_mask = 0;
    apply_buffer(state, {2, 0, 7, 0, kVertices, 40});
    check(state.vb_dirty_mask == (1u << 7), "mark only the changed vertex source");

    counts = {};
    list = draw(0, kScaled);
    list.insert(list.end(), repeat.begin(), repeat.end());
    // Keep the sentinel unchanged. The overlapping transfer still needs a WAR barrier.
    list.insert(list.end(), {kNvnOpClearBuffer, 24, 24, 0, kScaled.address, 0, 4, 0, 0, 0});
    list.insert(list.end(), repeat.begin(), repeat.end());
    check(f.submit(list, kTarget) && verify(f, 0) && counts.vertex == 3 &&
          counts.graphics_to_transfer >= 2 && !counts.in_pass_barriers, "scaled stream snapshots and transfer dependency");
}

} // namespace

int main() {
    hot_pipelines();
    vertex_replay();
    dynamic_groups();
    hazards();
}
