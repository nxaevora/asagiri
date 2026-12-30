// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "backend.h"

#include <algorithm>

namespace asagiri_res {

Image Backend::texture(Batch& batch, asagiri_objects::Identity id, std::string& error) {
    const auto found = batch.objects.find(id);
    if (found == batch.objects.end()) { error = "missing texture descriptor"; return {}; }
    auto image = textures_.resolve(std::get<asagiri_texture_desc>(*found->second), error, id.generation);
    if (image) { batch.images.push_back(image); }
    return image;
}

bool Backend::move(Batch& batch, VkCommandBuffer cb, const Image& image, const ImageViewKey& view,
                   VkImageLayout layout, std::string& error) {
    VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    VkAccessFlags access = VK_ACCESS_SHADER_READ_BIT;
    switch (layout) {
        case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
            stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
            access = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            break;
        case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
            stage = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
            access = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            break;
        case VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL:
            access |= VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
            break;
        case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
        case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
            stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
            access = layout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL ? VK_ACCESS_TRANSFER_READ_BIT :
                                                                      VK_ACCESS_TRANSFER_WRITE_BIT;
            break;
        case VK_IMAGE_LAYOUT_GENERAL:
            access |= VK_ACCESS_SHADER_WRITE_BIT;
            break;
        default: break;
    }
    if (batch.layouts.try_emplace(image.get(), image->layout).second) { batch.images.push_back(image); }
    if (!image->layout.transition(cb, vk_->cmdPipelineBarrier, image->image, view.aspect, view.base_mip,
                                  view.mip_count, view.base_layer, view.layer_count, layout, stage, access)) {
        error = "invalid image subresource transition";
        return false;
    }
    return true;
}

bool Backend::render(Batch& batch, Work& work, VkCommandBuffer cb, State& state, const Op& op,
                     asagiri_vk::PushState& push, std::string& error) {
    using namespace asagiri_vk;
    VkPipelineLayout layout{};
    if (op.code == asagiri_op::kNvnOpDispatch) {
        const auto& d = std::get<asagiri_op::Dispatch>(op.value);
        if (!d.x || !d.y || !d.z) { return true; }
        VkPipeline pipeline{};
        auto& stage = work.stages.front();
        if (!shaders_.specialize(stage.shader, stage.interface_key, error) ||
            !shaders_.compute_pipeline(stage.shader, layout, pipeline, error)) { return false; }
        bool read_only = false;
        if (!bind_sets(batch, work, cb, layout, true, {}, read_only, error)) { return false; }
        memory_barrier(*vk_, cb);
        vk_->cmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vk_->cmdDispatch(cb, d.x, d.y, d.z);
        memory_barrier(*vk_, cb);
        return true;
    }
    const auto* draw = std::get_if<asagiri_op::Draw>(&op.value);
    if (draw) {
        update_queue_state(state, op);
        if (empty_draw(*draw)) { return true; }
    }

    RenderTargets targets;
    const bool discard = draw && state.pipeline.raster.discard;
    targets.color_count = discard ? 0 : state.framebuffer.count;
    std::array<Image, 9> images;
    std::array<ImageViewKey, 9> views;
    auto attachment = [&](const asagiri_op::Target& t, uint32_t i, RenderAttachment& a) {
        if (!t.texture) { return true; }
        auto& image = images[i];
        image = texture(batch, {ASAGIRI_OBJECT_TEXTURE, t.texture, t.generation}, error);
        if (!image) { return false; }
        auto& key = views[i];
        key.is_attachment = true;
        key.format = image->format.vk_format;
        key.aspect = image->format.aspect;
        if (t.has_view) {
            if (t.view.flags & 1) { key.base_mip = t.view.base_level; }
            if (t.view.flags & 2) {
                key.base_layer = t.view.base_layer;
                key.layer_count = std::max(1u, t.view.layer_count);
            }
            if (t.view.flags & 4) {
                key.format = asagiri_tex::map_nvn_format(t.view.format, memory_.d24s8_supported()).vk_format;
            }
        }
        if (key.layer_count > 1) { key.view_type = VK_IMAGE_VIEW_TYPE_2D_ARRAY; }
        a.view = textures_.view(*image, key, error);
        if (!a.view) { return false; }
        a.format = key.format;
        a.layers = key.layer_count;
        a.extent = {std::max(1u, image->width >> key.base_mip), std::max(1u, image->height >> key.base_mip)};
        a.samples = image->samples;
        a.defined = image->layout.state(key.base_mip, key.base_layer)->layout != VK_IMAGE_LAYOUT_UNDEFINED;
        return true;
    };
    for (uint32_t i = 0; i < targets.color_count; ++i) {
        if (!attachment(state.framebuffer.color[i], i, targets.color[i])) { return false; }
    }
    if (!discard && !attachment(state.framebuffer.depth, 8, targets.depth)) { return false; }

    GraphicsShaders shaders;
    if (draw) {
        // ABI v3 shader_get has no draw state. Match the interface to the consumed
        // attributes and the actual attachment slots, including holes in the MRT.
        for (auto& stage : work.stages) {
            auto& shader = stage.shader;
            auto key = stage.interface_key;
            auto classify = [&](uint32_t slot, VkFormat format) {
                const auto type = numeric(format);
                if (type != Numeric::Float) { key.integer |= 1u << slot; }
                if (type == Numeric::Sint) { key.sign |= 1u << slot; }
            };
            if (shader->key.stage == 0) {
                const auto& inputs = state.pipeline.vertex_layout;
                for (uint32_t i = 0; i < inputs.attrib_count; ++i) {
                    const auto& attr = inputs.attribs[i];
                    if (attr.enabled && (shader->bindings.header.in_mask & (1u << i))) {
                        classify(i, vertex_format(attr.format_index));
                    }
                }
            } else if (shader->key.stage == 1) {
                for (uint32_t i = 0; i < targets.color_count; ++i) { classify(i, targets.color[i].format); }
            }
            if (!shaders_.specialize(shader, key, error)) { return false; }
            shaders[shader->key.stage] = shader;
        }
        if (!shaders_.graphics_layout(shaders, layout, error) ||
            !bind_sets(batch, work, cb, layout, false, images[8], targets.depth_read_only, error)) { return false; }
        if (!batch.plan.writes.empty()) { memory_barrier(*vk_, cb); }
    }
    for (uint32_t i = 0; i < targets.color_count; ++i) {
        if (draw && batch.storage_images.contains(images[i].get())) {
            error = "simultaneous storage and color attachment writes";
            return false;
        }
        if (images[i] && !move(batch, cb, images[i], views[i], VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, error)) {
            return false;
        }
    }
    const auto depth_layout = targets.depth_read_only ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL :
                                                        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    if (images[8] && !move(batch, cb, images[8], views[8], depth_layout, error)) { return false; }

    RenderPassController pass;
    bool ok;
    if (draw) {
        VertexBindings bindings;
        if (!pipelines_.bind(cb, targets, state, *draw, shaders, layout, bindings, error)) { return false; }
        for (uint32_t slot = 0; slot < 17; ++slot) {
            if (!bindings.used[slot]) { continue; }
            VkBuffer vertex = batch.zero.buffer;
            VkDeviceSize offset = batch.zero.offset + 65504;
            if (slot != 16) {
                for (const auto& b : state.bindings.buffers) {
                    if (b.kind != 2 || b.slot != bindings.source[slot] || !b.size) { continue; }
                    const auto buffer = buffers.resolve({b.addr, b.size});
                    if (!buffer) { error = "missing vertex stream"; return false; }
                    vertex = buffer->buffer;
                    offset = b.addr - buffer->start;
                    if (bindings.scale[slot] != VertexScale::None &&
                        !scale_vertex(batch, cb, bindings.scale[slot], b.size, vertex, offset, error)) {
                        return false;
                    }
                    break;
                }
            }
            vk_->cmdBindVertexBuffers(cb, slot, 1, &vertex, &offset);
        }
        if (draw->kind >= kDrawKindIndexed) {
            if (work.indices.valid()) {
                vk_->cmdBindIndexBuffer(cb, work.indices.buffer, work.indices.offset, VK_INDEX_TYPE_UINT16);
            } else {
                auto index = buffers.resolve({draw->address, uint64_t(draw->count) << draw->type});
                if (!index) { error = "missing index stream"; return false; }
                vk_->cmdBindIndexBuffer(cb, index->buffer, draw->address - index->start,
                                        draw->type == 1 ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32);
            }
        }
        push_constants(*vk_, cb, layout, state.pipeline, *draw, push);
        if (!pass.begin(*vk_, cb, targets, error)) { return false; }
        if (work.feedback_mask) {
            ok = capture_draw(cb, state, op, work.feedback_mask, error);
        } else {
            const auto result = record_command_list({cb, vk_->commands}, state, &op, 1);
            ok = result.code == VkRecordResultCode::Ok;
            if (!ok) { error = result.error; }
        }
    } else if (auto* color = std::get_if<asagiri_op::ClearColor>(&op.value)) {
        ok = pass.clear_color(*vk_, cb, targets, state, *color, pipelines_, error);
    } else {
        const auto& clear = std::get<asagiri_op::ClearDepthStencil>(op.value);
        ok = pass.clear_depth_stencil(*vk_, cb, targets, state, clear, pipelines_, error);
    }
    pass.end(*vk_, cb);
    if (work.feedback_mask) { feedback_barrier(cb); }
    if (pass.clear_serial()) { push.valid = false; }
    return ok;
}

} // namespace asagiri_res
