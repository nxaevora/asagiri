// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "backend.h"
#include "scale.h"
#include "target_image.h"

#include <algorithm>
#include <cstring>

namespace asagiri_res {

void present_image_extent(const TextureImage& image, uint32_t& width, uint32_t& height) {
    width = image.is_scaled ? image.scaled_width : image.width;
    height = image.is_scaled ? image.scaled_height : image.height;
}

std::shared_ptr<TextureImage> create_present_image(TextureCache& textures, const asagiri_texture_desc& display,
                                                   std::string& error) {
    // The display descriptor is already scaled; scaling again would double the extent.
    return textures.create_private(display, error, false);
}

static bool valid_display(const TextureImage& source, std::string& error) {
    if (source.format.aspect != VK_IMAGE_ASPECT_COLOR_BIT || source.type != VK_IMAGE_TYPE_2D ||
        source.format.kind == asagiri_tex::FormatKind::Uint || source.format.kind == asagiri_tex::FormatKind::Sint) {
        error = "invalid display surface";
        return false;
    }
    return true;
}

bool Backend::validate_present(Batch& batch, asagiri_objects::Identity id, std::string& error) {
    auto source = submit_tex_init_.resolve(std::get<asagiri_texture_desc>(*batch.objects.at(id)), error, id.generation,
                                           ScaleMode::Target);
    if (!source || !valid_display(*source, error)) { return false; }
    if (source->layout.state(0, 0)->layout == VK_IMAGE_LAYOUT_UNDEFINED) {
        error = "uninitialized display surface";
        return false;
    }
    return true;
}

bool Backend::display(Batch& batch, VkCommandBuffer cb, std::string& error) {
    auto& lease = batch.present.front();
    // The present source is a render target; resolve it at scaled dimensions so display() sees scaled extents.
    auto source = texture(batch, lease.id, error, ScaleMode::Target);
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
    present_image_extent(*source, display.width, display.height);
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
    if (!lease.image) { lease.image = create_present_image(textures_, display, error); }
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

NamedTargetEntry* Backend::find_target(std::string_view name) {
    for (auto& entry : target_table_) {
        if (entry.name == name) { return &entry; }
    }
    return nullptr;
}

asagiri_vulkan_handle Backend::register_target(NamedTargetEntry target) {
    std::lock_guard lock(target_mutex_);
    if (auto* entry = find_target(target.name)) {
        if (entry->acquired || entry->released) {
            entry->pending_external = PendingTargetImage{target.image, target.semaphore, target.layout,
                                                         target.width, target.height};
            return 0;
        }
        const auto old_image = entry->image;
        *entry = std::move(target);
        entry->external_image = entry->image != 0;
        return old_image;
    }
    else {
        target.external_image = target.image != 0;
        target_table_.push_back(std::move(target));
    }
    return 0;
}

asagiri_vulkan_handle Backend::target_image(std::string_view name) {
    std::lock_guard lock(target_mutex_);
    const auto* entry = find_target(name);
    return entry ? entry->image : 0;
}

bool Backend::record_target_layout(Batch& batch, VkCommandBuffer cb, std::string_view name, uint32_t layout) {
    std::lock_guard lock(target_mutex_);
    auto* entry = find_target(name);
    if (!entry || !entry->image || entry->acquired || entry->released || layout == VK_IMAGE_LAYOUT_UNDEFINED) {
        return true;
    }
    if (entry->layout != layout) {
        // Rebinding or removing the name must not free an in-flight barrier's image.
        if (entry->owned_image) { batch.pin(entry->owned_image); }
        VkImageMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        barrier.oldLayout = static_cast<VkImageLayout>(entry->layout);
        barrier.newLayout = static_cast<VkImageLayout>(layout);
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = reinterpret_cast<VkImage>(static_cast<uintptr_t>(entry->image));
        barrier.subresourceRange.aspectMask = entry->owned_image ? entry->owned_image->format.aspect : entry->aspect;
        barrier.subresourceRange.levelCount = 1;
        barrier.subresourceRange.layerCount = 1;
        vk_->cmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                0, 0, nullptr, 0, nullptr, 1, &barrier);
        if (entry->owned_image) {
            if (!entry->owned_image->layout.set_external_layout(0, 0, static_cast<VkImageLayout>(layout))) { return false; }
            ++entry->owned_image->layout_rev;
            ++record_.image_layout_rev;
        }
        entry->layout = layout;
    }
    return true;
}

void Backend::bind_target(Batch& batch, const asagiri_op::BindTargetName& op) {
    const asagiri_objects::Identity id{ASAGIRI_OBJECT_TEXTURE, op.texture, op.generation};
    const auto& desc = std::get<asagiri_texture_desc>(*batch.objects.at(id));
    std::lock_guard lock(target_mutex_);
    auto* entry = find_target(op.view());
    if (!entry) {
        entry = &target_table_.emplace_back();
        entry->name = op.view();
    }
    const auto format = nvn_format_to_vk(desc.format, desc.depth_stencil != 0);
    const auto aspect = target_image_aspect_mask(format);
    const uint32_t scaled_width = scale_dim(desc.width, render_scale_);
    const uint32_t scaled_height = scale_dim(desc.height, render_scale_);
    if (entry->acquired || entry->released) {
        entry->pending_external = PendingTargetImage{0, 0, VK_IMAGE_LAYOUT_UNDEFINED, scaled_width, scaled_height,
                                                     id, desc, aspect, true, true};
        entry->pending_remove = false;
        return;
    }
    if (entry->external_image && entry->id == id) {
        entry->width = desc.width;
        entry->height = desc.height;
        entry->aspect = aspect;
        entry->descriptor = desc;
        entry->has_descriptor = true;
        return;
    }
    if (entry->owned_image && entry->id != id) { entry->owned_image.reset(); }
    entry->id = id;
    entry->width = scaled_width;
    entry->height = scaled_height;
    entry->aspect = aspect;
    entry->descriptor = desc;
    entry->has_descriptor = true;
    entry->external_image = false;
    entry->pending_remove = false;
    entry->semaphore = 0;
    entry->image = entry->owned_image ? reinterpret_cast<uintptr_t>(entry->owned_image->image) : 0;
}

// A named target can precede the first draw. Resolve it from the saved
// descriptor on the recorder thread, which owns the live layout state.
void Backend::refresh_targets(Batch& batch) {
    std::lock_guard lock(target_mutex_);
    for (auto& entry : target_table_) {
        if (entry.acquired || entry.released || entry.pending_remove || entry.external_image || !entry.id.address) { continue; }
        if (std::find(batch.failed_target_resolves.begin(), batch.failed_target_resolves.end(), entry.id) !=
            batch.failed_target_resolves.end()) { continue; }
        const asagiri_texture_desc* desc = nullptr;
        if (const auto* pin = batch.objects.pinned(entry.id)) {
            desc = &std::get<asagiri_texture_desc>(**pin);
        } else if (entry.has_descriptor) {
            desc = &entry.descriptor;
        }
        if (desc) {
            auto image = textures_.existing(*desc, entry.id.generation);
            if (!image) {
                std::string error;
                image = textures_.resolve(*desc, error, entry.id.generation, ScaleMode::Target);
                if (!image && callbacks_.log) {
                    callbacks_.log(user_, ASAGIRI_LOG_ERROR,
                                   error.empty() ? "target image resolution failed" : error.c_str());
                }
            }
            if (image) {
                entry.owned_image = std::move(image);
                if (entry.owned_image->is_scaled) {
                    entry.width = entry.owned_image->scaled_width;
                    entry.height = entry.owned_image->scaled_height;
                }
                entry.image = reinterpret_cast<uintptr_t>(entry.owned_image->image);
                entry.aspect = entry.owned_image->format.aspect;
                entry.layout = entry.owned_image->layout.state(0, 0)->layout;
            } else {
                entry.owned_image.reset();
                entry.image = 0;
                batch.failed_target_resolves.push_back(entry.id);
            }
        }
    }
}

void Backend::remove_target_texture(asagiri_objects::Identity id) {
    std::lock_guard lock(target_mutex_);
    for (auto& entry : target_table_) {
        if (entry.id != id) { continue; }
        if (entry.owned_image && entry.owned_image->storage_size) {
            std::lock_guard invalid_lock(invalid_mutex_);
            invalid_.push_back({entry.owned_image->gva, entry.owned_image->storage_size});
        }
        if (entry.acquired) {
            entry.pending_remove = true;
            entry.pending_external.reset();
            continue;
        }
        entry.image = 0;
        entry.semaphore = 0;
        entry.layout = VK_IMAGE_LAYOUT_UNDEFINED;
        entry.owned_image.reset();
        entry.id = {};
        entry.descriptor = {};
        entry.has_descriptor = false;
        entry.released = false;
        entry.external_image = false;
        entry.pending_remove = false;
        entry.pending_external.reset();
    }
}

void Backend::apply_target_layout(std::string_view name, uint32_t layout) {
    std::lock_guard lock(target_mutex_);
    auto* entry = find_target(name);
    if (entry && !entry->acquired && !entry->released && layout != VK_IMAGE_LAYOUT_UNDEFINED) {
        entry->layout = layout;
    }
}

void Backend::import_target_layouts() {
    std::lock_guard lock(target_mutex_);
    for (auto& entry : target_table_) {
        if (!entry.released) { continue; }
        // release() already validated the layout. A failed subresource
        // split must stop recording before the stale layout is used.
        if (!entry.owned_image->layout.set_external_layout(0, 0, static_cast<VkImageLayout>(entry.layout))) {
            throw std::bad_alloc();
        }
        // A cross-frame cache hit must observe layouts imported outside Backend::move.
        ++entry.owned_image->layout_rev;
        ++record_.image_layout_rev;
        entry.released = false;
    }
}

void Backend::warn_acquired() {
    // Both workers have joined and destroy has exclusive ownership.
    for (const auto& entry : target_table_) {
        if (entry.acquired) { callbacks_.log(user_, ASAGIRI_LOG_WARNING, entry.name.c_str()); }
    }
}

void Backend::fire_effect_point(Batch& batch, VkCommandBuffer cb, const asagiri_op::EffectPoint& op) {
    record_.barrier(*vk_, cb);
    refresh_targets(batch);
    auto& targets = effect_targets_;
    auto& labels = effect_names_;
    uint32_t count = 0;
    {
        std::lock_guard lock(target_mutex_);
        count = uint32_t(target_table_.size());
        targets.resize(count);
        labels.resize(count);
        for (uint32_t i = 0; i < count; ++i) {
            auto& e = target_table_[i];
            if (e.owned_image) { batch.pin(e.owned_image); }
            std::memcpy(labels[i].data(), e.name.c_str(), e.name.size() + 1);
            targets[i] = {sizeof(asagiri_target), ASAGIRI_INTERFACE_VERSION, labels[i].data(),
                          e.image, e.semaphore, e.layout, e.width, e.height};
        }
    }
    EffectName point;
    std::memcpy(point.data(), op.point_name, op.name_bytes);
    point[op.name_bytes] = 0;
    callbacks_.effect_point(user_, point.data(), reinterpret_cast<uintptr_t>(cb), count ? targets.data() : nullptr, count);
    // A reentrant engine callback can return a borrowed image here.
    import_target_layouts();
    record_.shadow.invalidate_graphics();
    record_.sources |= VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    record_.writes |= VK_ACCESS_MEMORY_WRITE_BIT;
}

asagiri_result Backend::acquire(asagiri_target& target, const char*& reason) {
    std::lock_guard lock(present_mutex_);
    for (auto& lease : presents_) {
        if (lease.acquired || lease.name != target.name) { continue; }
        lease.acquired = true;
        target.image = reinterpret_cast<uintptr_t>(lease.image->image);
        target.semaphore = lease.semaphore;
        present_image_extent(*lease.image, target.width, target.height);
        target.layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        return ASAGIRI_RESULT_OK;
    }
    std::lock_guard registry(target_mutex_);
    auto* entry = find_target(target.name);
    if (!entry) { reason = "unknown target name"; return ASAGIRI_RESULT_UNSUPPORTED; }
    if (!entry->image) {
        reason = "target has no image";
        return ASAGIRI_RESULT_UNSUPPORTED;
    }
    if (entry->acquired) { reason = "target is already acquired"; return ASAGIRI_RESULT_INVALID_ARGUMENT; }
    entry->acquired = true;
    target.image = entry->image;
    target.semaphore = entry->semaphore;
    target.layout = entry->layout;
    target.width = entry->width;
    target.height = entry->height;
    return ASAGIRI_RESULT_OK;
}

void Backend::recycle_present(Image& image) {
    if (!image) { return; }
    std::lock_guard lock(present_mutex_);
    for (auto& free : free_present_) {
        if (!free) { free = std::move(image); break; }
    }
}

asagiri_result Backend::release(const asagiri_target& target, const char*& reason) {
    std::list<Present> retired;
    std::lock_guard lock(present_mutex_);
    for (auto it = presents_.begin(); it != presents_.end(); ++it) {
        if (it->acquired && it->name == target.name && reinterpret_cast<uintptr_t>(it->image->image) == target.image) {
            if (!it->image->layout.set_external_layout(0, 0, static_cast<VkImageLayout>(target.layout))) {
                reason = "invalid present layout";
                return ASAGIRI_RESULT_INVALID_ARGUMENT;
            }
            for (auto& free : free_present_) {
                if (!free) { free = std::move(it->image); break; }
            }
            retired.splice(retired.end(), presents_, it);
            return ASAGIRI_RESULT_OK;
        }
    }
    std::lock_guard registry(target_mutex_);
    auto* entry = find_target(target.name);
    if (!entry) { reason = "unknown target name"; return ASAGIRI_RESULT_UNSUPPORTED; }
    if (!entry->acquired || entry->image != target.image) {
        reason = "target not acquired or image mismatch";
        return ASAGIRI_RESULT_INVALID_ARGUMENT;
    }
    if (entry->owned_image) {
        // Validate against immutable format data, never the worker's mutable layout tracker.
        ImageLayoutTracker check(1, 1, entry->owned_image->format.aspect);
        if (!check.set_external_layout(0, 0, static_cast<VkImageLayout>(target.layout))) {
            reason = "invalid target layout";
            return ASAGIRI_RESULT_INVALID_ARGUMENT;
        }
    }
    entry->layout = target.layout;
    entry->acquired = false;
    // The releasing thread cannot mutate the recorder's image layout tracker.
    entry->released = bool(entry->owned_image);
    if (entry->pending_remove) {
        entry->image = 0;
        entry->semaphore = 0;
        entry->layout = VK_IMAGE_LAYOUT_UNDEFINED;
        entry->owned_image.reset();
        entry->id = {};
        entry->descriptor = {};
        entry->has_descriptor = false;
        entry->released = false;
        entry->external_image = false;
        entry->pending_remove = false;
        entry->pending_external.reset();
    } else if (entry->pending_external) {
        const auto pending = *entry->pending_external;
        entry->image = pending.image;
        entry->semaphore = pending.semaphore;
        entry->layout = pending.layout;
        entry->width = pending.width;
        entry->height = pending.height;
        entry->owned_image.reset();
        entry->id = pending.has_id ? pending.id : asagiri_objects::Identity{};
        entry->descriptor = pending.descriptor;
        entry->has_descriptor = pending.has_descriptor;
        entry->aspect = pending.aspect;
        entry->released = false;
        entry->external_image = pending.image != 0;
        entry->pending_external.reset();
    }
    return ASAGIRI_RESULT_OK;
}

} // namespace asagiri_res
