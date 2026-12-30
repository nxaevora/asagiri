// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "graphics_pipeline.h"
#include "vertex_format.h"
#include "vk_mock.h"

#include <bit>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

namespace {

using namespace asagiri_vk;
const auto cb = reinterpret_cast<VkCommandBuffer>(1);
const auto device = reinterpret_cast<VkDevice>(2);
const auto layout = reinterpret_cast<VkPipelineLayout>(3);

void check(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "test_graphics_pipeline: %s\n", message);
        std::exit(1);
    }
}

void vertex_formats() {
    auto range = [](uint32_t index, std::initializer_list<VkFormat> expected) {
        for (auto format : expected) {
            if (vertex_format(index) != format) {
                std::fprintf(stderr, "unexpected vertex format at NVN index 0x%x\n", index);
                std::exit(1);
            }
            ++index;
        }
    };
    range(0x22, {VK_FORMAT_R32G32B32_SFLOAT, VK_FORMAT_R32G32B32_UINT, VK_FORMAT_R32G32B32_SINT,
                 VK_FORMAT_R8G8B8A8_UNORM});
    range(0x3d, {VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_FORMAT_A2B10G10R10_UINT_PACK32,
                 VK_FORMAT_B10G11R11_UFLOAT_PACK32});
    // Each channel count has 8-, 16- and 32-bit pairs. The converted 32-bit pairs reach vertex fetch as floats.
    range(0x51, {VK_FORMAT_R8_USCALED, VK_FORMAT_R8_SSCALED, VK_FORMAT_R16_USCALED, VK_FORMAT_R16_SSCALED,
                 VK_FORMAT_R32_SFLOAT, VK_FORMAT_R32_SFLOAT});
    range(0x57, {VK_FORMAT_R8G8_USCALED, VK_FORMAT_R8G8_SSCALED, VK_FORMAT_R16G16_USCALED, VK_FORMAT_R16G16_SSCALED,
                 VK_FORMAT_R32G32_SFLOAT, VK_FORMAT_R32G32_SFLOAT});
    range(0x5d, {VK_FORMAT_R8G8B8_USCALED, VK_FORMAT_R8G8B8_SSCALED, VK_FORMAT_R16G16B16_USCALED,
                 VK_FORMAT_R16G16B16_SSCALED, VK_FORMAT_R32G32B32_SFLOAT, VK_FORMAT_R32G32B32_SFLOAT});
    range(0x63, {VK_FORMAT_R8G8B8A8_USCALED, VK_FORMAT_R8G8B8A8_SSCALED, VK_FORMAT_R16G16B16A16_USCALED,
                 VK_FORMAT_R16G16B16A16_SSCALED, VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT});
    range(0x69, {VK_FORMAT_A2B10G10R10_SNORM_PACK32, VK_FORMAT_A2B10G10R10_SINT_PACK32,
                 VK_FORMAT_A2B10G10R10_USCALED_PACK32, VK_FORMAT_A2B10G10R10_SSCALED_PACK32});
    for (uint32_t i = 0; i < 12; ++i) {
        check(vertex_format(0x6d + i) == vertex_format(0x25 + i), "RGBX uses the matching RGBA vertex format");
    }
    for (uint32_t i = 0x99; i <= 0x9c; ++i) {
        check(vertex_format(i) == VK_FORMAT_B8G8R8A8_UNORM, "BGRA vertex fetch always uses UNORM");
    }
    for (uint32_t i = 0; i < 0x400; ++i) {
        const bool valid = (i >= 1 && i <= 0x30) || (i >= 0x37 && i <= 0x40) ||
                           (i >= 0x51 && i <= 0x78) || (i >= 0x95 && i <= 0x9c);
        check((vertex_format(i) != VK_FORMAT_UNDEFINED) == valid, "10-bit vertex format domain");
    }
    for (uint32_t i : {0x55u, 0x5bu, 0x61u, 0x67u}) {
        check(vertex_scale(i) == VertexScale::Unsigned && vertex_scale(i + 1) == VertexScale::Signed,
              "32-bit scaled input signedness");
    }
}

struct Capture {
    unsigned begin{}, end{}, clear{}, create{}, destroy{}, bind{}, caches{}, destroyed_caches{};
    bool reject{};
    VkExtent2D extent{};
    uint32_t layers{}, colors{}, dynamic{}, streams{}, attrs{}, divisor{}, stencil_ops{};
    VkRenderingAttachmentInfo attachments[8]{}, depth{}, stencil{};
    VkClearAttachment cleared{};
    VkClearRect rect{};
    VkFormat formats[8]{};
    VkPipelineColorBlendAttachmentState blend[8]{};
    VkVertexInputAttributeDescription inputs[32]{};
    VkVertexInputBindingDescription bindings[17]{};
    VkPipelineDepthStencilStateCreateInfo tests{};
    VkPrimitiveTopology topology{};
    VkCullModeFlags cull{};
    VkFrontFace front{};
    VkBool32 bias{}, discard{}, restart{};
    float factor{}, units{}, clamp{};
} capture;

VKAPI_ATTR VkResult VKAPI_CALL create(VkDevice, VkPipelineCache driver_cache, uint32_t count,
                                       const VkGraphicsPipelineCreateInfo* info, const VkAllocationCallbacks*,
                                       VkPipeline* pipeline) {
    check(count == 1 && driver_cache && !info->renderPass && info->layout == layout, "dynamic pipeline");
    const auto& f = *static_cast<const VkPipelineRenderingCreateInfo*>(info->pNext);
    check(f.sType == VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO && f.colorAttachmentCount <= 8 &&
              f.colorAttachmentCount == info->pColorBlendState->attachmentCount &&
              f.depthAttachmentFormat == VK_FORMAT_D24_UNORM_S8_UINT && f.stencilAttachmentFormat == f.depthAttachmentFormat,
          "pipeline formats");
    check(info->pViewportState->viewportCount == 1 && info->pViewportState->scissorCount == 1 &&
              !info->pViewportState->pViewports && !info->pViewportState->pScissors, "dynamic viewport");
    ++capture.create;
    if (capture.reject) { return VK_ERROR_OUT_OF_HOST_MEMORY; }
    for (uint32_t i = 0; i < f.colorAttachmentCount; ++i) {
        capture.formats[i] = f.pColorAttachmentFormats[i];
        capture.blend[i] = info->pColorBlendState->pAttachments[i];
    }
    const auto& v = *info->pVertexInputState;
    capture.streams = v.vertexBindingDescriptionCount;
    capture.attrs = v.vertexAttributeDescriptionCount;
    for (uint32_t i = 0; i < capture.streams; ++i) { capture.bindings[i] = v.pVertexBindingDescriptions[i]; }
    for (uint32_t i = 0; i < capture.attrs; ++i) { capture.inputs[i] = v.pVertexAttributeDescriptions[i]; }
    if (v.pNext) {
        const auto& divisors = *static_cast<const VkPipelineVertexInputDivisorStateCreateInfoEXT*>(v.pNext);
        capture.divisor = divisors.pVertexBindingDivisors->divisor;
    }
    capture.dynamic = info->pDynamicState->dynamicStateCount;
    capture.tests = *info->pDepthStencilState;
    capture.topology = info->pInputAssemblyState->topology;
    capture.restart = info->pInputAssemblyState->primitiveRestartEnable;
    capture.cull = info->pRasterizationState->cullMode;
    capture.front = info->pRasterizationState->frontFace;
    capture.bias = info->pRasterizationState->depthBiasEnable;
    capture.discard = info->pRasterizationState->rasterizerDiscardEnable;
    *pipeline = reinterpret_cast<VkPipeline>(uintptr_t(capture.create));
    return VK_SUCCESS;
}

void setup(VulkanLoader& vk, VkMock& mock) {
    capture = {};
    vk.commands = mock.functions();
    vk.cmdBeginRendering = [](VkCommandBuffer, const VkRenderingInfo* info) {
        ++capture.begin;
        capture.extent = info->renderArea.extent;
        capture.layers = info->layerCount;
        capture.colors = info->colorAttachmentCount;
        for (uint32_t i = 0; i < capture.colors; ++i) { capture.attachments[i] = info->pColorAttachments[i]; }
        capture.depth = info->pDepthAttachment ? *info->pDepthAttachment : VkRenderingAttachmentInfo{};
        capture.stencil = info->pStencilAttachment ? *info->pStencilAttachment : VkRenderingAttachmentInfo{};
    };
    vk.cmdEndRendering = [](VkCommandBuffer) { ++capture.end; };
    vk.cmdClearAttachments = [](VkCommandBuffer, uint32_t count, const VkClearAttachment* attachment, uint32_t rects,
                                const VkClearRect* rect) {
        check(count == 1 && rects == 1, "one attachment and rect");
        ++capture.clear;
        capture.cleared = *attachment;
        capture.rect = *rect;
    };
    vk.createPipelineCache = [](VkDevice, const VkPipelineCacheCreateInfo*, const VkAllocationCallbacks*,
                                VkPipelineCache* cache) {
        ++capture.caches;
        *cache = reinterpret_cast<VkPipelineCache>(4);
        return VK_SUCCESS;
    };
    vk.destroyPipelineCache = [](VkDevice, VkPipelineCache, const VkAllocationCallbacks*) { ++capture.destroyed_caches; };
    vk.createGraphicsPipelines = create;
    vk.destroyPipeline = [](VkDevice, VkPipeline, const VkAllocationCallbacks*) { ++capture.destroy; };
    vk.cmdBindPipeline = [](VkCommandBuffer, VkPipelineBindPoint, VkPipeline) { ++capture.bind; };
    vk.cmdSetLineWidth = [](VkCommandBuffer, float) {};
    vk.cmdSetDepthBias = [](VkCommandBuffer, float units, float clamp, float factor) {
        capture.units = units;
        capture.clamp = clamp;
        capture.factor = factor;
    };
    vk.cmdSetCullMode = [](VkCommandBuffer, VkCullModeFlags mode) { capture.cull = mode; };
    vk.cmdSetFrontFace = [](VkCommandBuffer, VkFrontFace front) { capture.front = front; };
    vk.cmdSetPrimitiveTopology = [](VkCommandBuffer, VkPrimitiveTopology topology) { capture.topology = topology; };
    vk.cmdSetDepthTestEnable = [](VkCommandBuffer, VkBool32 value) { capture.tests.depthTestEnable = value; };
    vk.cmdSetDepthWriteEnable = [](VkCommandBuffer, VkBool32 value) { capture.tests.depthWriteEnable = value; };
    vk.cmdSetDepthCompareOp = [](VkCommandBuffer, VkCompareOp op) { capture.tests.depthCompareOp = op; };
    vk.cmdSetDepthBoundsTestEnable = [](VkCommandBuffer, VkBool32) {};
    vk.cmdSetStencilTestEnable = [](VkCommandBuffer, VkBool32) {};
    vk.cmdSetStencilOp = [](VkCommandBuffer, VkStencilFaceFlags, VkStencilOp, VkStencilOp, VkStencilOp, VkCompareOp) {
        ++capture.stencil_ops;
    };
    vk.cmdSetRasterizerDiscardEnable = [](VkCommandBuffer, VkBool32 value) { capture.discard = value; };
    vk.cmdSetDepthBiasEnable = [](VkCommandBuffer, VkBool32 value) { capture.bias = value; };
    vk.cmdSetPrimitiveRestartEnable = [](VkCommandBuffer, VkBool32 value) { capture.restart = value; };
}

RenderTargets targets() {
    RenderTargets t;
    t.color_count = 3;
    t.color[1] = {reinterpret_cast<VkImageView>(5), VK_FORMAT_R16_SFLOAT, {1280, 720}, 3};
    t.color[2] = {reinterpret_cast<VkImageView>(6), VK_FORMAT_R8G8B8A8_SRGB, {1920, 1080}, 2};
    t.depth = {reinterpret_cast<VkImageView>(7), VK_FORMAT_D24_UNORM_S8_UINT, {1350, 600}, 4};
    return t;
}

void passes() {
    VulkanLoader vk;
    VkMock mock;
    setup(vk, mock);
    GraphicsPipelineCache cache;
    RenderPassController pass;
    std::string error;
    VkRecordState state;
    auto t = targets();
    asagiri_op::ClearColor clear{2, 15, {0x7fc12345, 5, 6, 7}};
    check(pass.clear_color(vk, cb, t, state, clear, cache, error) && pass.matches(t), "start clear-only pass");
    check(capture.begin == 1 && !capture.clear && capture.colors == 3 && !capture.attachments[0].imageView &&
              capture.attachments[1].loadOp == VK_ATTACHMENT_LOAD_OP_LOAD &&
              capture.attachments[2].loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR &&
              capture.attachments[2].clearValue.color.uint32[0] == 0x7fc12345 &&
              capture.attachments[2].storeOp == VK_ATTACHMENT_STORE_OP_STORE && capture.extent.width == 1280 &&
              capture.extent.height == 600 && capture.layers == 2, "sparse MRT, load clear and minimum extent");
    check(pass.begin(vk, cb, t, error) && capture.begin == 1, "reuse pass");
    state.has_scissor[0] = true;
    state.scissors[0] = {{-20, 300}, {100, 400}};
    check(pass.clear_color(vk, cb, t, state, clear, cache, error) && capture.clear == 1 &&
              capture.cleared.colorAttachment == 2 && capture.rect.layerCount == 2 &&
              capture.rect.rect.extent.width == 80 && capture.rect.rect.extent.height == 300,
          "in-pass scissored clear");
    state.scissors[0].offset.x = 2000;
    check(pass.clear_color(vk, cb, t, state, clear, cache, error) && capture.clear == 1, "empty clear");
    state.has_scissor[0] = false;
    pass.end(vk, cb);
    pass.end(vk, cb);
    check(capture.end == 1 && !pass.open(), "idempotent end");
    asagiri_op::ClearDepthStencil z{std::bit_cast<uint32_t>(2.f), 1, 0xabc, 0};
    check(pass.clear_depth_stencil(vk, cb, t, state, z, cache, error) &&
              capture.depth.loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR && capture.depth.clearValue.depthStencil.depth == 1 &&
              capture.stencil.loadOp == VK_ATTACHMENT_LOAD_OP_LOAD, "preserve existing stencil");
    pass.end(vk, cb);
    t.depth.defined = false;
    check(pass.clear_depth_stencil(vk, cb, t, state, z, cache, error) &&
              capture.stencil.loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR && !capture.stencil.clearValue.depthStencil.stencil,
          "initialize new stencil");
    z.depth_enable = 0;
    z.stencil_mask = 255;
    check(pass.clear_depth_stencil(vk, cb, t, state, z, cache, error) &&
              capture.cleared.aspectMask == VK_IMAGE_ASPECT_STENCIL_BIT &&
              capture.cleared.clearValue.depthStencil.stencil == 0xbc, "in-pass stencil");
    t.depth_read_only = t.depth.defined = true;
    check(!pass.matches(t) && pass.begin(vk, cb, t, error) && capture.end == 3 &&
              capture.depth.imageLayout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL &&
              capture.depth.storeOp == VK_ATTACHMENT_STORE_OP_NONE && capture.stencil.storeOp == VK_ATTACHMENT_STORE_OP_NONE,
          "sample read-only depth");
    check(!pass.clear_depth_stencil(vk, cb, t, state, z, cache, error), "reject writes to sampled depth");
    t.depth.samples = VK_SAMPLE_COUNT_2_BIT;
    check(!pass.begin(vk, cb, t, error) && capture.end == 3, "reject incompatible targets without closing pass");
    check(pass.begin(vk, cb, {}, error) && capture.colors == 0 && capture.extent.width == 1 &&
              capture.extent.height == 1 && capture.layers == 1, "attachmentless rendering");
    pass.end(vk, cb);

    t = targets();
    t.color[1].format = VK_FORMAT_R8_UINT;
    t.color[2].format = VK_FORMAT_R16G16_SNORM;
    t.depth.format = VK_FORMAT_D32_SFLOAT;
    clear = {1, 1, {203, 0, 0, 0}};
    check(pass.clear_color(vk, cb, t, state, clear, cache, error) &&
              capture.attachments[1].loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR &&
              capture.attachments[1].clearValue.color.uint32[0] == 203 && !capture.stencil.imageView,
          "R-only integer clear and no stencil for D32");
    auto count = capture.clear;
    clear.mask = 14;
    check(pass.clear_color(vk, cb, t, state, clear, cache, error) && capture.clear == count,
          "ignore writes to absent components");
    clear = {2, 1, {}};
    check(!pass.clear_color(vk, cb, t, state, clear, cache, error) && capture.clear == count,
          "a genuine partial clear cannot overwrite the other stored component");
    clear.mask = 3;
    check(pass.clear_color(vk, cb, t, state, clear, cache, error) && capture.clear == count + 1 &&
              capture.cleared.colorAttachment == 2, "RG mask covers both stored channels");
    pass.end(vk, cb);
}

void pipelines(bool dynamic) {
    VulkanLoader vk;
    VkMock mock;
    setup(vk, mock);
    vk.has_vk13_dynamic_state = dynamic;
    GraphicsPipelineCache cache;
    cache.init(vk, device);
    std::string error;
    VkRecordState state;
    auto t = targets();
    GraphicsShaders shaders;
    shaders[0] = std::make_shared<CachedShader>();
    shaders[0]->stage = VK_SHADER_STAGE_VERTEX_BIT;
    shaders[0]->module = reinterpret_cast<VkShaderModule>(8);
    shaders[0]->bindings.header.in_mask = 0b1101;
    auto& p = state.pipeline;
    auto& input = p.vertex_layout;
    input.stream_count = 3;
    input.attrib_count = 3;
    input.stride[2] = 24;
    input.divisor[2] = 3;
    input.attribs[0] = {1, 0x22, 4, 2};
    input.attribs[1] = {1, 0xffff, 0, 900}; // Ignored by this shader.
    input.attribs[2] = {1, 0x27, 12, 0};
    BufferBinding buffer;
    buffer.kind = 2;
    buffer.slot = 2;
    buffer.size = 300;
    state.bindings.buffers.push_back(buffer);
    p.has_bind_state[0] = p.has_bind_state[1] = p.has_bind_state[3] = p.has_bind_state[5] = true;
    p.bind_state[0].logic_op = 3;
    p.bind_state[0].blend_enable[1] = p.bind_state[0].blend_enable[2] = 1;
    p.has_blend_target[1] = p.has_blend_target[2] = true;
    p.blend_targets[1].blend_func[0] = 5;
    p.blend_targets[2].blend_func[0] = 0x63;
    p.blend_targets[2].rgb_equation = 3;
    p.bind_state[5].channel_mask[2][3] = 1;
    auto& depth = p.bind_state[1];
    depth.depth_test_enable = depth.depth_write_enable = depth.stencil_test_enable = 1;
    depth.depth_func = 4;
    depth.front_func = 0x206;
    depth.front_zpass = 3;
    depth.front_zfail = 8;
    auto& poly = p.bind_state[3];
    poly.front_face = 1;
    poly.cull_face = 2;
    poly.polygon_mode = 2;
    poly.polygon_offset_enables = 4;
    p.bind_state[9].restart_enable = 1;
    p.raster.polygon_offset_units = 3.25f;
    p.raster.polygon_offset_factor = -2.5f;
    p.raster.polygon_offset_clamp = 0.125f;
    state.viewports[0] = {true, 5, 8, 640, 480, 0.1f, 0.9f};
    asagiri_op::Draw draw;
    draw.kind = 2;
    draw.mode = 5;
    VertexBindings used;
    auto bind = [&] { return cache.bind(cb, t, state, draw, shaders, layout, used, error); };
    capture.reject = true;
    check(!bind() && capture.create == 1 && capture.bind == 0 && mock.viewports.empty(), "failed pipeline");
    capture.reject = false;
    check(bind() && bind() && capture.create == 2 && capture.caches == 1 && capture.bind == 2, "retry and reuse");
    check(capture.formats[0] == VK_FORMAT_UNDEFINED && capture.formats[1] == VK_FORMAT_R16_SFLOAT &&
              capture.blend[1].srcColorBlendFactor == VK_BLEND_FACTOR_SRC_ALPHA &&
              capture.blend[2].srcColorBlendFactor == VK_BLEND_FACTOR_CONSTANT_ALPHA &&
              capture.blend[2].colorBlendOp == VK_BLEND_OP_REVERSE_SUBTRACT && capture.blend[2].colorWriteMask == 8,
          "sparse formats and indexed blends");
    check(capture.streams == 2 && capture.attrs == 3 && used.used[2] && used.used[16] && !used.used[0] &&
              capture.bindings[0].stride == 24 && capture.bindings[0].inputRate == VK_VERTEX_INPUT_RATE_INSTANCE &&
              capture.divisor == 3 && capture.inputs[0].format == VK_FORMAT_R32G32B32_SFLOAT &&
              capture.inputs[1].binding == 16 && capture.inputs[1].offset == 16 &&
              capture.inputs[1].format == VK_FORMAT_R32G32B32A32_UINT && capture.inputs[2].location == 3 &&
              capture.inputs[2].binding == 16 && !capture.inputs[2].offset, "vertex streams, divisors and missing inputs");
    check(capture.dynamic == (dynamic ? 21u : 9u) && capture.cull == VK_CULL_MODE_BACK_BIT &&
              capture.front == VK_FRONT_FACE_COUNTER_CLOCKWISE && capture.topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP &&
              capture.restart && capture.bias && capture.units == 3.25f && capture.factor == -2.5f &&
              capture.clamp == 0.125f && !capture.discard &&
              capture.tests.depthTestEnable && capture.tests.depthWriteEnable &&
              capture.tests.depthCompareOp == VK_COMPARE_OP_LESS_OR_EQUAL, "raster state");
    check(dynamic ? capture.stencil_ops == 4 :
                    capture.tests.front.compareOp == VK_COMPARE_OP_GREATER_OR_EQUAL &&
                    capture.tests.front.passOp == VK_STENCIL_OP_REPLACE &&
                    capture.tests.front.depthFailOp == VK_STENCIL_OP_DECREMENT_AND_WRAP, "stencil state");
    check(mock.viewports.back().values[0].y == 488 && mock.viewports.back().values[0].height == -480 &&
              mock.scissors.back().values[0].extent.height == 600, "upper-left viewport");
    t.depth_read_only = true;
    poly.cull_face = 1;
    draw.mode = 4;
    check(bind() && capture.create == (dynamic ? 2u : 3u) && !capture.tests.depthWriteEnable &&
              !mock.stencil_write_masks.back().value && !capture.restart, "dynamic or static fallback");
    auto before = capture.create;
    draw.mode = 1;
    check(bind() && capture.create == ++before, "topology class switch");
    shaders[0] = std::make_shared<CachedShader>(*shaders[0]);
    check(bind() && capture.create == ++before, "recycled shader module handle");
    input.attribs[0].stream_index = 16;
    check(!bind() && capture.create == before, "refuse invalid stream");
    input.attribs[0].stream_index = 0;
    poly.polygon_mode = 3;
    check(!bind() && capture.create == before, "refuse invalid polygon mode");
    poly.polygon_mode = 2;
    input.attrib_count = 4;
    input.attribs[0] = {1, 0x69, 0, 2};
    input.attribs[2] = {1, 0x55, 4, 2};
    input.attribs[3] = {1, 0x5c, 8, 2};
    check(bind() && capture.streams == 3 && capture.inputs[0].format == VK_FORMAT_A2B10G10R10_SNORM_PACK32,
          "interleaved packed and scaled attributes");
    const VertexScale scales[]{VertexScale::None, VertexScale::Unsigned, VertexScale::Signed};
    for (uint32_t i = 0; i < 3; ++i) {
        const auto slot = capture.inputs[i].binding;
        check(slot < 3 && used.source[slot] == 2 && used.scale[slot] == scales[i] &&
                  capture.bindings[slot].stride == 24 && capture.bindings[slot].inputRate == VK_VERTEX_INPUT_RATE_INSTANCE,
              "converted bindings retain stride and divisor of the source stream");
    }
    t.color[1].format = VK_FORMAT_R8_UINT;
    t.color[2].format = VK_FORMAT_R16G16_SNORM;
    poly.polygon_offset_enables = 2; // Line bias only, while polygon mode is fill.
    p.raster.discard = 1;
    check(bind() && capture.discard && !capture.bias && !capture.blend[1].blendEnable && capture.blend[2].blendEnable,
          "rasterizer discard, polygon mode bias and integer target blend suppression");
    cache.reset();
    check(capture.destroy == capture.create - 1 && capture.destroyed_caches == 1, "pipeline lifetime");
}

} // namespace

int main() {
    vertex_formats();
    passes();
    pipelines(false);
    pipelines(true);
}
