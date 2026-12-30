// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "backend.h"

namespace asagiri_res {

static bool valid_display(const TextureImage& source, std::string& error) {
    if (source.format.aspect != VK_IMAGE_ASPECT_COLOR_BIT || source.type != VK_IMAGE_TYPE_2D ||
        source.format.kind == asagiri_tex::FormatKind::Uint || source.format.kind == asagiri_tex::FormatKind::Sint) {
        error = "invalid display surface";
        return false;
    }
    return true;
}

bool Backend::validate_present(Batch& batch, asagiri_objects::Identity id, std::string& error) {
    auto source = submit_tex_init_.resolve(std::get<asagiri_texture_desc>(*batch.objects.at(id)), error, id.generation);
    if (!source || !valid_display(*source, error)) { return false; }
    if (source->layout.state(0, 0)->layout == VK_IMAGE_LAYOUT_UNDEFINED) {
        error = "uninitialized display surface";
        return false;
    }
    return true;
}

bool Backend::display(Batch& batch, VkCommandBuffer cb, std::string& error) {
    auto& lease = batch.present.front();
    auto source = texture(batch, lease.id, error);
    if (!source) { return false; }
    if (!valid_display(*source, error)) { return false; }
    if (!upload_image(batch, cb, source, batch.display_upload.view(batch.upload_levels), error)) { return false; }
    if (source->layout.state(0, 0)->layout == VK_IMAGE_LAYOUT_UNDEFINED) {
        error = "uninitialized display surface";
        return false;
    }

    // The engine can still be reading the previous frame when the guest reuses its render target.
    asagiri_texture_desc display{};
    display.format = 0x25;
    display.width = source->width;
    display.height = source->height;
    display.target = display.depth = display.levels = 1;
    std::array<Image, 4> stale;
    {
        std::lock_guard lock(present_mutex_);
        for (size_t i = 0; i < free_present_.size(); ++i) {
            auto& image = free_present_[i];
            if (!image) { continue; }
            if (image->width != display.width || image->height != display.height) { stale[i] = std::move(image); }
            else if (!lease.image) { lease.image = std::move(image); }
        }
    }
    if (!lease.image) { lease.image = textures_.create_private(display, error); }
    if (!lease.image || !move(batch, cb, source, {}, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, error) ||
        !move(batch, cb, lease.image, {}, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, error)) { return false; }
    const VkImageSubresourceLayers plane{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    const auto format = source->format.vk_format;
    if (format == VK_FORMAT_R8G8B8A8_UNORM || format == VK_FORMAT_R8G8B8A8_SRGB) {
        // Preserve encoded sRGB bytes. The consumer interprets these as the final display values.
        const VkImageCopy copy{plane, {}, plane, {}, {display.width, display.height, 1}};
        vk_->cmdCopyImage(cb, source->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, lease.image->image,
                          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
    } else {
        const VkOffset3D corner{static_cast<int32_t>(display.width), static_cast<int32_t>(display.height), 1};
        const VkImageBlit blit{plane, {{}, corner}, plane, {{}, corner}};
        vk_->cmdBlitImage(cb, source->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, lease.image->image,
                          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_NEAREST);
    }
    return move(batch, cb, lease.image, {}, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, error);
}

void Backend::publish(Batch& batch) {
    if (batch.present.empty()) { return; }
    std::lock_guard lock(present_mutex_);
    presents_.splice(presents_.end(), batch.present);
}

bool Backend::acquire(asagiri_target& target) {
    std::lock_guard lock(present_mutex_);
    for (auto& lease : presents_) {
        if (lease.acquired || lease.name != target.name) { continue; }
        lease.acquired = true;
        target.image = reinterpret_cast<uintptr_t>(lease.image->image);
        target.semaphore = lease.semaphore;
        target.width = lease.image->width;
        target.height = lease.image->height;
        target.layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        return true;
    }
    return false;
}

void Backend::recycle_present(Image& image) {
    if (!image) { return; }
    std::lock_guard lock(present_mutex_);
    for (auto& free : free_present_) {
        if (!free) { free = std::move(image); break; }
    }
}

bool Backend::release(const asagiri_target& target) {
    std::list<Present> retired;
    std::lock_guard lock(present_mutex_);
    for (auto it = presents_.begin(); it != presents_.end(); ++it) {
        if (it->acquired && it->name == target.name && reinterpret_cast<uintptr_t>(it->image->image) == target.image) {
            if (!it->image->layout.set_external_layout(0, 0, static_cast<VkImageLayout>(target.layout))) { return false; }
            for (auto& free : free_present_) {
                if (!free) { free = std::move(it->image); break; }
            }
            retired.splice(retired.end(), presents_, it);
            return true;
        }
    }
    return false;
}

} // namespace asagiri_res
