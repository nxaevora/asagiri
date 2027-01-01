// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "image_layout.h"

#include <algorithm>
#include <new>
#include <stdexcept>

namespace asagiri_res {
namespace {

constexpr VkAccessFlags kWriteAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                           VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                                           VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
constexpr VkImageAspectFlags kDepthStencil = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;

bool needs_barrier(SubresourceState before, SubresourceState after) {
    return before.layout != after.layout || ((before.access | after.access) & kWriteAccessMask) != 0;
}

SubresourceState after_use(SubresourceState before, SubresourceState next) {
    if (!needs_barrier(before, next)) {
        // A later write must wait for all readers since the last barrier, including readers in other stages.
        next.stage |= before.stage;
        next.access |= before.access;
    }
    return next;
}

VkImageMemoryBarrier make_barrier(VkImage image, VkImageSubresourceRange range, SubresourceState before,
                                  SubresourceState after, bool discard) {
    VkImageMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.srcAccessMask = before.access;
    barrier.dstAccessMask = after.access;
    barrier.oldLayout = discard ? VK_IMAGE_LAYOUT_UNDEFINED : before.layout;
    barrier.newLayout = after.layout;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange = range;
    return barrier;
}

} // namespace

ImageLayoutTracker::ImageLayoutTracker(uint32_t levels, uint32_t layers, VkImageAspectFlags aspects)
    : levels_(levels), layers_(layers), aspects_(aspects) {}

const SubresourceState* ImageLayoutTracker::state(uint32_t mip, uint32_t layer) const {
    if (mip >= levels_ || layer >= layers_) { return nullptr; }
    return uniform() ? &uniform_state_ : &per_sub_[mip * layers_ + layer];
}

bool ImageLayoutTracker::valid(const VkImageSubresourceRange& range, VkImageLayout layout) const {
    if (uint64_t(levels_) * layers_ > UINT32_MAX || range.baseMipLevel >= levels_ || range.baseArrayLayer >= layers_ ||
        !range.levelCount || range.levelCount > levels_ - range.baseMipLevel ||
        !range.layerCount || range.layerCount > layers_ - range.baseArrayLayer) {
        return false;
    }
    const bool color = aspects_ == VK_IMAGE_ASPECT_COLOR_BIT;
    if (!color && (!aspects_ || (aspects_ & ~kDepthStencil))) { return false; }
    if (!range.aspectMask || (range.aspectMask & ~aspects_)) { return false; }
    switch (layout) {
        case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL: return color;
        case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
        case VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL: return !color;
        case VK_IMAGE_LAYOUT_GENERAL:
        case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
        case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
        case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
        case VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL:
        case VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL: return true;
        default: return false;
    }
}

void ImageLayoutTracker::reserve_split(const VkImageSubresourceRange& range) {
    if (uniform() && (range.levelCount != levels_ || range.layerCount != layers_)) {
        per_sub_.reserve(levels_ * layers_);
    }
}

void ImageLayoutTracker::commit(const VkImageSubresourceRange& range, SubresourceState next) {
    const bool whole = range.levelCount == levels_ && range.layerCount == layers_;
    if (uniform()) {
        if (whole) {
            uniform_state_ = after_use(uniform_state_, next);
            return;
        }
        per_sub_.resize(levels_ * layers_, uniform_state_);
    }
    for (uint32_t mip = range.baseMipLevel; mip < range.baseMipLevel + range.levelCount; ++mip) {
        for (uint32_t layer = range.baseArrayLayer; layer < range.baseArrayLayer + range.layerCount; ++layer) {
            auto& previous = per_sub_[mip * layers_ + layer];
            previous = after_use(previous, next);
        }
    }
    if (whole && std::all_of(per_sub_.begin(), per_sub_.end(), [&](const auto& s) { return s == per_sub_.front(); })) {
        uniform_state_ = per_sub_.front();
        per_sub_.clear();
    }
}

bool ImageLayoutTracker::set_external_layout(uint32_t mip, uint32_t layer, VkImageLayout layout) {
    const VkImageSubresourceRange range{aspects_, mip, 1, layer, 1};
    if (!valid(range, layout)) { return false; }
    try {
        reserve_split(range);
    } catch (const std::bad_alloc&) {
        return false;
    } catch (const std::length_error&) {
        return false;
    }
    // The release contract reports layout only. Conservatively include any consumer access on the graphics queue.
    commit(range, {layout, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT});
    return true;
}

bool ImageLayoutTracker::needs_update(VkImageAspectFlags aspect, uint32_t mip, uint32_t levels,
                                      uint32_t layer, uint32_t layers, VkImageLayout layout,
                                      VkPipelineStageFlags stage, VkAccessFlags access) const noexcept {
    const SubresourceState next{layout, stage, access};
    if (!stage || !valid({aspect, mip, levels, layer, layers}, layout) || (access & kWriteAccessMask)) { return true; }
    if (uniform()) { return uniform_state_ != next; }
    for (uint32_t m = mip; m < mip + levels; ++m) {
        for (uint32_t l = layer; l < layer + layers; ++l) {
            if (*state(m, l) != next) { return true; }
        }
    }
    return false;
}

bool ImageLayoutTracker::transition(VkCommandBuffer cb, PFN_vkCmdPipelineBarrier barrier_fn, VkImage image,
                                    VkImageAspectFlags aspect, uint32_t base_mip, uint32_t mip_count,
                                    uint32_t base_layer, uint32_t layer_count, VkImageLayout new_layout,
                                    VkPipelineStageFlags dst_stage, VkAccessFlags dst_access, bool discard_contents) {
    VkImageSubresourceRange range{aspect, base_mip, mip_count, base_layer, layer_count};
    if (!cb || !barrier_fn || !image || !dst_stage || !valid(range, new_layout)) { return false; }
    // Separate depth/stencil layouts are not assumed. A depth-only discard must preserve stencil and vice versa.
    const bool discard = discard_contents && aspect == aspects_;
    range.aspectMask = aspects_;
    const SubresourceState next{new_layout, dst_stage, dst_access};
    try {
        if (uniform() || (mip_count == 1 && layer_count == 1)) {
            const auto before = *state(base_mip, base_layer);
            const bool barrier = needs_barrier(before, next);
            if (!barrier && after_use(before, next) == before) { return true; }
            reserve_split(range);
            if (barrier) {
                const auto image_barrier = make_barrier(image, range, before, next, discard);
                barrier_fn(cb, before.stage, dst_stage, 0, 0, nullptr, 0, nullptr, 1, &image_barrier);
            }
        } else {
            // Find equal runs of layers and extend each matching rectangle across successive mips.
            std::vector<VkImageMemoryBarrier> barriers;
            std::vector<uint32_t> last(layer_count, UINT32_MAX);
            VkPipelineStageFlags src_stage = 0;
            for (uint32_t mip = base_mip; mip < base_mip + mip_count; ++mip) {
                for (uint32_t layer = base_layer; layer < base_layer + layer_count;) {
                    const auto before = *state(mip, layer);
                    const uint32_t start = layer++;
                    while (layer < base_layer + layer_count && *state(mip, layer) == before) { ++layer; }
                    if (!needs_barrier(before, next)) { continue; }
                    src_stage |= before.stage;
                    auto& index = last[start - base_layer];
                    if (index != UINT32_MAX) {
                        auto& prior = barriers[index].subresourceRange;
                        if (prior.baseMipLevel + prior.levelCount == mip && prior.layerCount == layer - start &&
                            *state(mip - 1, start) == before) {
                            ++prior.levelCount;
                            continue;
                        }
                    }
                    index = static_cast<uint32_t>(barriers.size());
                    const VkImageSubresourceRange run{aspects_, mip, 1, start, layer - start};
                    barriers.push_back(make_barrier(image, run, before, next, discard));
                }
            }
            if (!barriers.empty()) {
                barrier_fn(cb, src_stage, dst_stage, 0, 0, nullptr, 0, nullptr, static_cast<uint32_t>(barriers.size()),
                           barriers.data());
            }
        }
    } catch (const std::bad_alloc&) {
        return false;
    } catch (const std::length_error&) {
        return false;
    }
    commit(range, next);
    return true;
}

} // namespace asagiri_res
