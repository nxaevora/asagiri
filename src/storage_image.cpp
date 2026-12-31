// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "backend.h"

#include <algorithm>

namespace asagiri_res {
namespace {

VkImageViewType storage_type(uint32_t flags, const asagiri_tex::DecodedTic& tic) {
    // The low two dimension bits alone cannot distinguish 2D arrays and volumes.
    switch ((flags >> 8) & 7) {
        case 4: return VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        case 5: return VK_IMAGE_VIEW_TYPE_3D;
        case 0:
            if (tic.tex_type == 2) { return VK_IMAGE_VIEW_TYPE_3D; }
            if (tic.tex_type == 5) { return VK_IMAGE_VIEW_TYPE_2D_ARRAY; }
            break;
        default: break;
    }
    return VK_IMAGE_VIEW_TYPE_2D;
}

VkFormat storage_format(const asagiri_tex::FormatInfo& format, uint32_t kind) {
    using asagiri_tex::FormatKind;
    if (format.aspect != VK_IMAGE_ASPECT_COLOR_BIT || format.block_w != 1 || format.block_h != 1) {
        return VK_FORMAT_UNDEFINED;
    }
    // The translator declares an explicit R32ui format for its raw loads and atomics.
    if (kind == 1) { return format.bytes_per_block == 4 ? VK_FORMAT_R32_UINT : VK_FORMAT_UNDEFINED; }
    const auto actual = format.kind == FormatKind::Uint ? 2u : format.kind == FormatKind::Sint ? 3u : 0u;
    if (actual == kind) { return asagiri_tex::sampled_format(format, false); }
    if (format.bytes_per_block != 4) { return VK_FORMAT_UNDEFINED; }
    if (kind == 2) { return VK_FORMAT_R32_UINT; }
    if (kind == 3) { return VK_FORMAT_R32_SINT; }
    return format.vk_format == VK_FORMAT_R32_UINT || format.vk_format == VK_FORMAT_R32_SINT ?
               VK_FORMAT_R32_SFLOAT : VK_FORMAT_R8G8B8A8_UNORM;
}

} // namespace

bool Backend::validate_storage(Descriptor& dst, const Sample& sample, uint32_t flags, std::string& error) {
    const auto& tic = sample.tic;
    uint32_t layer = 0;
    auto image = submit_tex_init_.resolve(tic, layer, error);
    if (!image) { return false; }
    dst.storage_gva = image->gva;
    ImageViewKey key;
    key.is_storage = true;
    key.view_type = storage_type(flags, tic);
    key.format = storage_format(asagiri_tex::map_tic_format(tic.tic0, false, true), (flags >> 4) & 3);
    if (key.format == VK_FORMAT_UNDEFINED || !(image->usage & VK_IMAGE_USAGE_STORAGE_BIT)) {
        error = "unsupported storage TIC format " + std::to_string(tic.tic0 & 127);
        return false;
    }
    key.base_layer = layer;
    key.base_mip = std::min(tic.base_level, image->levels - 1);
    if (key.view_type == VK_IMAGE_VIEW_TYPE_2D_ARRAY) { key.layer_count = tic.depth; }
    return submit_tex_init_.view(*image, key, error) != VK_NULL_HANDLE;
}

bool Backend::bind_storage(Batch& batch, Descriptor& dst, uint32_t flags, VkCommandBuffer cb, std::string& error) {
    const auto& sample = batch.desc_samples[dst.sample_index];
    const auto& tic = sample.tic;
    const uint32_t kind = (flags >> 4) & 3;
    ImageViewKey key;
    key.is_storage = true;
    key.view_type = storage_type(flags, tic);
    Image image;
    if (!tic.tic0 || !tic.gva) {
        // Never let writes through a null binding affect a sampled fallback or a subsequent draw.
        asagiri_texture_desc desc{};
        desc.target = key.view_type == VK_IMAGE_VIEW_TYPE_3D ? 2 : key.view_type == VK_IMAGE_VIEW_TYPE_2D_ARRAY ? 4 : 1;
        desc.width = desc.height = desc.depth = desc.levels = 1;
        desc.format = kind == 0 ? 0x25 : kind == 3 ? 0x0c : 0x0b;
        image = textures_.create_private(desc, error);
        if (!image) { return false; }
        batch.pin(image);
        if (!move(batch, cb, image, key, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, error)) { return false; }
        const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        const VkClearColorValue zero{};
        vk_->cmdClearColorImage(cb, image->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &range);
        key.format = image->format.vk_format;
    } else {
        uint32_t layer = 0;
        image = textures_.resolve(tic, layer, error);
        if (!image) { return false; }
        batch.pin(image);
        key.format = storage_format(asagiri_tex::map_tic_format(tic.tic0, false, true), kind);
        if (key.format == VK_FORMAT_UNDEFINED || !(image->usage & VK_IMAGE_USAGE_STORAGE_BIT)) {
            error = "unsupported storage TIC format " + std::to_string(tic.tic0 & 127);
            return false;
        }
        key.base_layer = layer;
        key.base_mip = std::min(tic.base_level, image->levels - 1);
        if (key.view_type == VK_IMAGE_VIEW_TYPE_2D_ARRAY) { key.layer_count = tic.depth; }
        if (sample.upload) {
            if (layer) {
                auto levels = *sample.upload;
                for (auto& level : levels) { level.layer += layer; }
                if (!upload_image(batch, cb, image, levels, error)) { return false; }
            } else if (!upload_image(batch, cb, image, *sample.upload, error)) {
                return false;
            }
        }
    }
    const auto view = textures_.view(*image, key, error);
    if (!view || !move(batch, cb, image, key, VK_IMAGE_LAYOUT_GENERAL, error)) { return false; }
    batch.storage_images.insert(image.get());
    dst.image = {VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_GENERAL};
    return true;
}

} // namespace asagiri_res
