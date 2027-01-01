// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "target_image.h"

namespace {

constexpr const char* kStageExtent = "invalid image extent";
constexpr const char* kStageFormat = "unsupported image format";
constexpr const char* kStageCreateImage = "vkCreateImage";
constexpr const char* kStageAllocateMemory = "vkAllocateMemory";
constexpr const char* kStageBindImageMemory = "vkBindImageMemory";

constexpr VkImageUsageFlags kColorUsage =
    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
    VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
constexpr VkImageUsageFlags kDepthUsage =
    VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
    VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;

// NVN format codes and their Vulkan formats from the engine's vk/format.c table.
VkFormat color_format_to_vk(uint32_t nvn_format) {
    switch (nvn_format) {
        case 0x01u:
            return VK_FORMAT_R8_UNORM;
        case 0x05u:
            return VK_FORMAT_R16_SFLOAT;
        case 0x0au:
            return VK_FORMAT_R32_SFLOAT;
        case 0x0du:
            return VK_FORMAT_R8G8_UNORM;
        case 0x25u:
        case 0x6du:
            return VK_FORMAT_R8G8B8A8_UNORM;
        case 0x29u:
            return VK_FORMAT_R16G16B16A16_SFLOAT;
        case 0x37u:
        case 0x38u:
            return VK_FORMAT_R8G8B8A8_SRGB;
        case 0x3fu:
            return VK_FORMAT_B10G11R11_UFLOAT_PACK32;
        default:
            return VK_FORMAT_UNDEFINED;
    }
}

VkFormat depth_format_to_vk(uint32_t nvn_format) {
    switch (nvn_format) {
        case 0x32u:
            return VK_FORMAT_D16_UNORM;
        case 0x33u:
        case 0x35u:
            return VK_FORMAT_D24_UNORM_S8_UINT;
        case 0x34u:
            return VK_FORMAT_D32_SFLOAT;
        case 0x36u:
            return VK_FORMAT_D32_SFLOAT_S8_UINT;
        default:
            return VK_FORMAT_UNDEFINED;
    }
}

} // namespace

VkFormat nvn_format_to_vk(uint32_t nvn_format, bool depth_stencil) {
    return depth_stencil ? depth_format_to_vk(nvn_format) : color_format_to_vk(nvn_format);
}

bool target_image_create(const VulkanLoader& loader, VkDevice device, uint32_t memory_type_index, uint32_t width,
                         uint32_t height, VkFormat format, bool depth_stencil, TargetImageHandle& out,
                         TargetImageCreateError& error) {
    out = TargetImageHandle{};
    error = TargetImageCreateError{};
    if (width == 0 || height == 0) {
        error.stage = kStageExtent;
        error.result = VK_ERROR_INITIALIZATION_FAILED;
        return false;
    }
    if (format == VK_FORMAT_UNDEFINED) {
        error.stage = kStageFormat;
        error.result = VK_ERROR_FORMAT_NOT_SUPPORTED;
        return false;
    }
    VkImageCreateInfo image_info{};
    image_info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    image_info.imageType = VK_IMAGE_TYPE_2D;
    image_info.format = format;
    image_info.extent.width = width;
    image_info.extent.height = height;
    image_info.extent.depth = 1;
    image_info.mipLevels = 1;
    image_info.arrayLayers = 1;
    image_info.samples = VK_SAMPLE_COUNT_1_BIT;
    image_info.tiling = VK_IMAGE_TILING_OPTIMAL;
    image_info.usage = depth_stencil ? kDepthUsage : kColorUsage;
    image_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    image_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkResult result = loader.createImage(device, &image_info, nullptr, &out.image);
    if (result != VK_SUCCESS) {
        out.image = VK_NULL_HANDLE;
        error.stage = kStageCreateImage;
        error.result = result;
        return false;
    }
    VkMemoryRequirements requirements{};
    loader.getImageMemoryRequirements(device, out.image, &requirements);
    if (memory_type_index >= 32 || !(requirements.memoryTypeBits & (1u << memory_type_index))) {
        target_image_destroy(loader, device, out.image, VK_NULL_HANDLE);
        out.image = VK_NULL_HANDLE;
        error.stage = "incompatible target memory type";
        error.result = VK_ERROR_FEATURE_NOT_PRESENT;
        return false;
    }
    VkMemoryAllocateInfo alloc_info{};
    alloc_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    alloc_info.allocationSize = requirements.size;
    alloc_info.memoryTypeIndex = memory_type_index;
    result = loader.allocateMemory(device, &alloc_info, nullptr, &out.memory);
    if (result != VK_SUCCESS) {
        target_image_destroy(loader, device, out.image, VK_NULL_HANDLE);
        out.image = VK_NULL_HANDLE;
        out.memory = VK_NULL_HANDLE;
        error.stage = kStageAllocateMemory;
        error.result = result;
        return false;
    }
    result = loader.bindImageMemory(device, out.image, out.memory, 0);
    if (result != VK_SUCCESS) {
        target_image_destroy(loader, device, out.image, out.memory);
        out = TargetImageHandle{};
        error.stage = kStageBindImageMemory;
        error.result = result;
        return false;
    }
    return true;
}

void target_image_destroy(const VulkanLoader& loader, VkDevice device, VkImage image, VkDeviceMemory memory) {
    if (image != VK_NULL_HANDLE && loader.destroyImage != nullptr) { loader.destroyImage(device, image, nullptr); }
    if (memory != VK_NULL_HANDLE && loader.freeMemory != nullptr) { loader.freeMemory(device, memory, nullptr); }
}

VkImageAspectFlags target_image_aspect_mask(VkFormat format) {
    switch (format) {
        case VK_FORMAT_D16_UNORM:
        case VK_FORMAT_D32_SFLOAT:
            return VK_IMAGE_ASPECT_DEPTH_BIT;
        case VK_FORMAT_D24_UNORM_S8_UINT:
        case VK_FORMAT_D32_SFLOAT_S8_UINT:
            return VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
        default:
            return VK_IMAGE_ASPECT_COLOR_BIT;
    }
}
