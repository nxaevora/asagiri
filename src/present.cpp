// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "backend.h"
#include "target_image.h"

#include <cstring>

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

NamedTargetEntry* Backend::find_target(std::string_view name) {
    for (auto& entry : target_table_) {
        if (entry.name == name) { return &entry; }
    }
    return nullptr;
}

void Backend::register_target(NamedTargetEntry target) {
    std::lock_guard lock(target_mutex_);
    if (auto* entry = find_target(target.name)) { *entry = std::move(target); }
    else { target_table_.push_back(std::move(target)); }
}

TargetAllocation::~TargetAllocation() {
    if (image) { target_image_destroy(*vk, device, image, memory); }
}

void Backend::bind_target(Batch& batch, const asagiri_op::BindTargetName& op) {
    const asagiri_objects::Identity id{ASAGIRI_OBJECT_TEXTURE, op.texture, op.generation};
    const auto& desc = std::get<asagiri_texture_desc>(*batch.objects.at(id));
    std::unique_lock lock(target_mutex_);
    auto* entry = find_target(op.view());
    if (!entry) {
        entry = &target_table_.emplace_back();
        entry->name = op.view();
    }
    if ((entry->acquired && !entry->leased) || entry->released) { return; }
    if (entry->id != id) {
        if (entry->allocation) { batch.target_pins.push_back(std::move(entry->allocation)); }
        if (entry->owned_image) { batch.pin(entry->owned_image); }
        entry->owned_image.reset();
        entry->image = 0;
        entry->layout = VK_IMAGE_LAYOUT_UNDEFINED;
    }
    entry->id = id;
    entry->width = desc.width;
    entry->height = desc.height;
    entry->semaphore = 0;

    // A rendered texture or display lease takes precedence over a stand-alone target.
    if (entry->owned_image || textures_.existing(desc, id.generation) ||
        (op.view() == ASAGIRI_TARGET_PRESENT && !batch.present.empty())) { return; }
    if (!entry->allocation) {
        for (const auto& cached : target_images_) {
            if (cached->id == id) { entry->allocation = cached; break; }
        }
    }
    if (!entry->allocation) {
        const VkFormat format = nvn_format_to_vk(desc.format, desc.depth_stencil != 0);
        auto allocation = std::make_shared<TargetAllocation>();
        allocation->device = device_;
        allocation->vk = vk_;
        allocation->id = id;
        allocation->format = format;
        TargetImageHandle handle;
        TargetImageCreateError error;
        if (!target_image_create(*vk_, device_, target_memory_type_, desc.width, desc.height,
                                 format, desc.depth_stencil != 0, handle, error)) {
            lock.unlock();
            callbacks_.log(user_, ASAGIRI_LOG_ERROR, error.stage ? error.stage : "target image creation failed");
            return;
        }
        allocation->image = handle.image;
        allocation->memory = handle.memory;
        target_images_.push_back(allocation);
        entry->allocation = std::move(allocation);
    }
    entry->image = reinterpret_cast<uintptr_t>(entry->allocation->image);
    entry->layout = entry->allocation->layout;
    batch.target_pins.push_back(entry->allocation);
}

void Backend::transition_target(Batch& batch, VkCommandBuffer cb, std::string_view name, uint32_t exit_layout) {
    std::lock_guard lock(target_mutex_);
    auto* entry = find_target(name);
    if (!entry || !entry->allocation || entry->acquired || exit_layout == VK_IMAGE_LAYOUT_UNDEFINED) { return; }
    auto& image = *entry->allocation;
    if (image.layout == exit_layout) { return; }
    batch.target_pins.push_back(entry->allocation);
    VkImageMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.oldLayout = static_cast<VkImageLayout>(image.layout);
    barrier.newLayout = static_cast<VkImageLayout>(exit_layout);
    barrier.srcAccessMask = image.layout ? VK_ACCESS_MEMORY_WRITE_BIT : 0;
    barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image.image;
    barrier.subresourceRange = {target_image_aspect_mask(image.format), 0, 1, 0, 1};
    vk_->cmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                            0, 0, nullptr, 0, nullptr, 1, &barrier);
    image.layout = entry->layout = exit_layout;
}

void Backend::refresh_targets(Batch& batch) {
    std::lock_guard lock(target_mutex_);
    // The last batch reference drops only after its fence and submission_done.
    std::erase_if(target_images_, [](const auto& image) { return image.use_count() == 1; });
    for (auto& entry : target_table_) {
        if (entry.acquired || entry.released || !entry.id.address) { continue; }
        if (auto it = batch.objects.find(entry.id); it != batch.objects.end()) {
            const auto& desc = std::get<asagiri_texture_desc>(*it->second);
            auto image = textures_.existing(desc, entry.id.generation);
            if (image || entry.owned_image) {
                entry.allocation.reset();
                entry.owned_image = std::move(image);
                entry.image = entry.owned_image ? reinterpret_cast<uintptr_t>(entry.owned_image->image) : 0;
            }
        }
        if (entry.owned_image) { entry.layout = entry.owned_image->layout.state(0, 0)->layout; }
    }
}

void Backend::apply_target_layout(std::string_view name, uint32_t layout) {
    std::lock_guard lock(target_mutex_);
    auto* entry = find_target(name);
    if (entry && !entry->acquired && !entry->released) { entry->layout = layout; }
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
            if (e.allocation) { batch.target_pins.push_back(e.allocation); }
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
        target.width = lease.image->width;
        target.height = lease.image->height;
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
    entry->leased = entry->allocation;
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
    if (entry->leased && reinterpret_cast<uintptr_t>(entry->leased->image) == target.image) {
        entry->leased->layout = target.layout;
        if (entry->allocation == entry->leased) { entry->layout = target.layout; }
        entry->leased.reset();
        entry->acquired = false;
        return ASAGIRI_RESULT_OK;
    }
    if (!entry->acquired || entry->leased || entry->image != target.image) {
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
    return ASAGIRI_RESULT_OK;
}

} // namespace asagiri_res
