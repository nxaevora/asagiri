// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#pragma once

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

struct Capture {
    unsigned culls{}, begin{}, end{}, clear{}, create{}, destroy{}, bind{}, caches{}, destroyed_caches{};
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
    vk.cmdSetCullMode = [](VkCommandBuffer, VkCullModeFlags mode) { ++capture.culls; capture.cull = mode; };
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

} // namespace
