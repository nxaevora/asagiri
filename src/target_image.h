// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#pragma once

#include "vulkan_loader.h"

#include <cstdint>

// Maps an NVN texture format code to a Vulkan format; VK_FORMAT_UNDEFINED refuses the format.
VkFormat nvn_format_to_vk(uint32_t nvn_format, bool depth_stencil);

// Vulkan objects owned by one target image.
struct TargetImageHandle {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
};

// Failing Vulkan stage and result of one target image creation.
struct TargetImageCreateError {
    const char* stage = nullptr;
    VkResult result = VK_SUCCESS;
};

// Creates a 2D optimal-tiling image, allocates its device memory and binds it. Partial objects are destroyed on failure.
bool target_image_create(const VulkanLoader& loader, VkDevice device, uint32_t memory_type_index, uint32_t width,
                         uint32_t height, VkFormat format, bool depth_stencil, TargetImageHandle& out,
                         TargetImageCreateError& error);

// Destroys the image and then frees its memory. NULL handles are ignored.
void target_image_destroy(const VulkanLoader& loader, VkDevice device, VkImage image, VkDeviceMemory memory);

// Returns the aspect mask of a supported target image format.
VkImageAspectFlags target_image_aspect_mask(VkFormat format);
