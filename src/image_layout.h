// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#pragma once

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan.h>

#include <cstdint>
#include <vector>

namespace asagiri_res {

struct SubresourceState {
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkPipelineStageFlags stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    VkAccessFlags access = 0;

    bool operator==(const SubresourceState&) const = default;
};

// One tracker per image on the recording thread. Record against a copy and commit it only for a successful batch.
class ImageLayoutTracker {
public:
    explicit ImageLayoutTracker(uint32_t levels = 1, uint32_t layers = 1,
                                VkImageAspectFlags aspects = VK_IMAGE_ASPECT_COLOR_BIT);

    // Call outside rendering. The aspect mask selects the operation's planes. Combined depth/stencil layouts move
    // together. Failure leaves both the command buffer and tracked state unchanged.
    bool transition(VkCommandBuffer cb, PFN_vkCmdPipelineBarrier barrier_fn, VkImage image, VkImageAspectFlags aspect,
                    uint32_t base_mip, uint32_t mip_count, uint32_t base_layer, uint32_t layer_count,
                    VkImageLayout new_layout, VkPipelineStageFlags dst_stage, VkAccessFlags dst_access,
                    bool discard_contents = false);

    // The consumer has finished using the acquired subresource. Adopt its final layout without recording a command.
    bool set_external_layout(uint32_t mip, uint32_t layer, VkImageLayout layout);

    bool needs_update(VkImageAspectFlags aspect, uint32_t mip, uint32_t levels, uint32_t layer, uint32_t layers,
                      VkImageLayout layout, VkPipelineStageFlags stage, VkAccessFlags access) const noexcept;
    bool uniform() const { return per_sub_.empty(); }
    const SubresourceState* state(uint32_t mip, uint32_t layer) const;

private:
    uint32_t levels_;
    uint32_t layers_;
    VkImageAspectFlags aspects_;
    SubresourceState uniform_state_;
    std::vector<SubresourceState> per_sub_;

    bool valid(const VkImageSubresourceRange& range, VkImageLayout layout) const;
    void reserve_split(const VkImageSubresourceRange& range);
    void commit(const VkImageSubresourceRange& range, SubresourceState next);
};

} // namespace asagiri_res
