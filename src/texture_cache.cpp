// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors

#include "texture_cache.h"

#include "blocklinear.h"
#include "buffer_cache.h"
#include "scale.h"

#include <algorithm>
#include <bit>
#include <iterator>

namespace asagiri_res {
namespace {

using namespace asagiri_tex;

constexpr uint32_t kMaxSamplers = 3072;
constexpr uint32_t kMaxImageExtent = 16384;
constexpr VkImageAspectFlags kDepthStencil = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
constexpr VkFormat kColor32[] = {
    VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_SRGB, VK_FORMAT_R8G8B8A8_SNORM,
    VK_FORMAT_R8G8B8A8_UINT, VK_FORMAT_R8G8B8A8_SINT, VK_FORMAT_B8G8R8A8_UNORM,
    VK_FORMAT_B8G8R8A8_SRGB, VK_FORMAT_R32_SFLOAT, VK_FORMAT_R32_UINT, VK_FORMAT_R32_SINT,
    VK_FORMAT_R16G16_SFLOAT, VK_FORMAT_R16G16_UNORM, VK_FORMAT_R16G16_SNORM,
    VK_FORMAT_R16G16_UINT, VK_FORMAT_R16G16_SINT, VK_FORMAT_B10G11R11_UFLOAT_PACK32,
    VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_FORMAT_A2B10G10R10_UINT_PACK32,
};

bool color32(VkFormat format) {
    return std::find(std::begin(kColor32), std::end(kColor32), format) != std::end(kColor32);
}

bool compatible(const FormatInfo& format, VkFormat view) {
    if (view == VK_FORMAT_UNDEFINED) { return false; }
    return format.vk_format == view || format.srgb_twin == view || (color32(format.vk_format) && color32(view));
}

VkImageType image_type(VkImageViewType view) {
    switch (view) {
        case VK_IMAGE_VIEW_TYPE_1D:
        case VK_IMAGE_VIEW_TYPE_1D_ARRAY: return VK_IMAGE_TYPE_1D;
        case VK_IMAGE_VIEW_TYPE_2D:
        case VK_IMAGE_VIEW_TYPE_2D_ARRAY:
        case VK_IMAGE_VIEW_TYPE_CUBE:
        case VK_IMAGE_VIEW_TYPE_CUBE_ARRAY: return VK_IMAGE_TYPE_2D;
        case VK_IMAGE_VIEW_TYPE_3D: return VK_IMAGE_TYPE_3D;
        default: return VK_IMAGE_TYPE_MAX_ENUM;
    }
}

struct ImageExtent {
    uint32_t width, height;
    bool scaled;
};

// Small targets can round back to their guest dimensions at fractional scales.
ImageExtent effective_extent(uint32_t width, uint32_t height, float scale) {
    if (scale == 1.0f) { return {width, height, false}; }
    const auto w = scale_dim(width, scale), h = scale_dim(height, scale);
    return {w, h, w != width || h != height};
}

bool cube(VkImageViewType view) {
    return view == VK_IMAGE_VIEW_TYPE_CUBE || view == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
}

bool compressed_block(const FormatInfo& f) {
    return f.block_w > 1 && !f.is_astc && !f.is_etc;
}

uint32_t layer_count(const asagiri_texture_desc& desc) {
    if (desc.target == 2) { return 1; }
    return std::max(cube(nvn_view_type(desc.target)) ? 6u : 1u, desc.depth);
}

VkImageUsageFlags image_usage(const FormatInfo& format) {
    VkImageUsageFlags usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                              VK_IMAGE_USAGE_SAMPLED_BIT;
    if (format.aspect & kDepthStencil) { return usage | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT; }
    if ((format.block_w > 1 && !format.is_astc && !format.is_etc) ||
        format.vk_format == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32) {
        return usage;
    }
    usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    const bool packed = format.vk_format >= VK_FORMAT_R4G4B4A4_UNORM_PACK16 &&
                        format.vk_format <= VK_FORMAT_A1R5G5B5_UNORM_PACK16;
    // Mutable sRGB surfaces can expose their linear twin to storage descriptors. Views restrict their own usage.
    if (!packed && (format.kind != FormatKind::Srgb || color32(format.srgb_twin))) {
        usage |= VK_IMAGE_USAGE_STORAGE_BIT;
    }
    return usage;
}

bool can_view(const TextureImage& image, const ImageViewKey& key) {
    if (!compatible(image.format, key.format) || !key.aspect || (key.aspect & ~image.format.aspect) ||
        key.base_mip >= image.levels || !key.mip_count || key.mip_count > image.levels - key.base_mip ||
        !key.layer_count || (key.is_attachment && key.is_storage)) {
        return false;
    }
    const VkImageType type = image_type(key.view_type);
    const bool slice = image.type == VK_IMAGE_TYPE_3D && type == VK_IMAGE_TYPE_2D && key.is_attachment;
    if (type != image.type && !slice) { return false; }
    const uint32_t layers = slice ? std::max(1u, image.depth >> key.base_mip) : image.array_layers;
    if (key.base_layer >= layers || key.layer_count > layers - key.base_layer) { return false; }
    if (cube(key.view_type)) {
        if (key.is_attachment || !(image.flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) || key.layer_count % 6 ||
            (key.view_type == VK_IMAGE_VIEW_TYPE_CUBE && key.layer_count != 6)) {
            return false;
        }
    } else if (key.view_type != VK_IMAGE_VIEW_TYPE_1D_ARRAY && key.view_type != VK_IMAGE_VIEW_TYPE_2D_ARRAY &&
               key.layer_count != 1) {
        return false;
    }
    if (key.is_storage && !(image.usage & VK_IMAGE_USAGE_STORAGE_BIT)) { return false; }
    if (key.is_attachment && (!(image.usage & (VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                                               VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)) || type == VK_IMAGE_TYPE_3D)) {
        return false;
    }
    for (auto s : key.swizzle) {
        if (s > VK_COMPONENT_SWIZZLE_A) { return false; }
    }
    return true;
}

bool fits(const TextureImage& image, const DecodedTic& tic, const FormatInfo& format, uint32_t& layer) {
    const auto view = tic_view_type(tic.tex_type);
    if (image.type != image_type(view) || tic.width != image.width || tic.height != image.height ||
        tic.levels > image.levels || !compatible(image.format, format.vk_format) ||
        format.bytes_per_block != image.format.bytes_per_block || format.block_w != image.format.block_w ||
        format.block_h != image.format.block_h || format.is_astc != image.format.is_astc ||
        format.is_etc != image.format.is_etc ||
        (cube(view) && !(image.flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT))) {
        return false;
    }
    const uint64_t offset = tic.gva - image.gva;
    if (offset >= image.storage_size || !image.layer_stride || offset % image.layer_stride) { return false; }
    const uint64_t base = offset / image.layer_stride;
    if (base >= image.array_layers) { return false; }
    if (image.type == VK_IMAGE_TYPE_3D ? tic.depth != image.depth : tic.depth > image.array_layers - base) {
        return false;
    }
    layer = static_cast<uint32_t>(base);
    return true;
}

bool defined(const TextureImage& image, const ImageViewKey& range) {
    for (uint32_t mip = 0; mip < range.mip_count; ++mip) {
        for (uint32_t layer = 0; layer < range.layer_count; ++layer) {
            const auto* state = image.layout.state(range.base_mip + mip, range.base_layer + layer);
            if (!state || state->layout == VK_IMAGE_LAYOUT_UNDEFINED) { return false; }
        }
    }
    return true;
}

} // namespace

ImageViewKey sampled_range(const DecodedTic& tic, uint32_t base_layer, uint32_t levels) {
    ImageViewKey key;
    key.view_type = tic_view_type(tic.tex_type);
    key.base_layer = base_layer;
    if (cube(key.view_type) || key.view_type == VK_IMAGE_VIEW_TYPE_1D_ARRAY ||
        key.view_type == VK_IMAGE_VIEW_TYPE_2D_ARRAY) {
        key.layer_count = tic.depth;
    }
    key.base_mip = std::min(tic.base_level, levels - 1);
    const auto last = std::clamp(tic.max_level, key.base_mip, levels - 1);
    key.mip_count = last - key.base_mip + 1;
    return key;
}

void TextureInitTracker::remember(uint64_t address) {
    if (saved_.contains(address)) { return; }
    auto [first, last] = by_gva_.equal_range(address);
    previous_.insert(first, last);
    saved_.insert(address);
}

std::shared_ptr<TextureImage> TextureInitTracker::resolve(const asagiri_texture_desc& desc, std::string& error,
                                                          uint64_t generation, ScaleMode mode) {
    remember(desc.address);
    return TextureCache::resolve(desc, error, generation, mode);
}

std::shared_ptr<TextureImage> TextureInitTracker::resolve(const DecodedTic& tic, uint32_t& layer, std::string& error) {
    remember(tic.gva);
    return TextureCache::resolve(tic, layer, error);
}

void TextureInitTracker::define(const std::shared_ptr<TextureImage>& image, ImageViewKey range) {
    if (defined(*image, range)) { return; }
    if (!image->touched_serial) {
        layouts_.emplace_back(image, image->layout);
        image->touched_serial = 1;
    }
    for (uint32_t layer = 0; layer < range.layer_count; ++layer) {
        for (uint32_t mip = 0; mip < range.mip_count; ++mip) {
            if (!image->layout.set_external_layout(range.base_mip + mip, range.base_layer + layer,
                                                   VK_IMAGE_LAYOUT_GENERAL)) { throw std::bad_alloc(); }
        }
    }
}

void TextureInitTracker::finish(bool accepted) noexcept {
    for (auto& [image, layout] : layouts_) {
        if (!accepted) { image->layout = std::move(layout); }
        image->touched_serial = 0;
    }
    if (!accepted && (!layouts_.empty() || !saved_.empty())) { ++generation_; }
    layouts_.clear();
    if (!accepted) {
        for (auto address : saved_) {
            by_gva_.erase(address);
            while (previous_.contains(address)) { by_gva_.insert(previous_.extract(previous_.find(address))); }
        }
    }
    if (by_gva_.empty()) { max_storage_size_ = 0; }
    saved_.clear();
    previous_.clear();
}

void TextureImage::evict() {
    // In-flight leases can still pin an image after replacement at the same guest address.
    ++layout_rev;
    if (destroy_gen_) { destroy_gen_->fetch_add(1, std::memory_order_release); }
}

TextureImage::~TextureImage() {
    if (image && destroy_gen_) { destroy_gen_->fetch_add(1, std::memory_order_release); }
    for (const auto& [key, view] : views_) { loader_->destroyImageView(device_, view, nullptr); }
    if (image) { loader_->destroyImage(device_, image, nullptr); }
    if (allocation_.valid()) { allocator_->free_device(allocation_); }
}

TextureSampler::~TextureSampler() {
    if (sampler && destroy_gen_) { destroy_gen_->fetch_add(1, std::memory_order_release); }
    if (sampler) { loader_->destroySampler(device_, sampler, nullptr); }
}

void TextureCache::init(VkDevice device, const VulkanLoader* loader, DeviceMemoryAllocator* allocator,
                        std::atomic<uint64_t>* destroy_gen, float render_scale) {
    shutdown();
    device_ = device;
    loader_ = loader;
    allocator_ = allocator;
    destroy_gen_ = destroy_gen;
    render_scale_ = render_scale;
}

void TextureCache::shutdown() {
    pending_fallbacks_.clear();
    fallbacks_.clear();
    by_gva_.clear();
    max_storage_size_ = 0;
    default_sampler_.reset();
    shadow_sampler_.reset();
    samplers_.clear();
    serial_ = 0;
    render_scale_ = 1.0f;
    device_ = VK_NULL_HANDLE;
    loader_ = nullptr;
    allocator_ = nullptr;
}

std::shared_ptr<TextureImage> TextureCache::create_image(const asagiri_texture_desc& desc, FormatInfo format,
                                                          std::string& error, bool scale_target) {
    const auto view = nvn_view_type(desc.target);
    const auto type = image_type(view);
    const uint32_t layers = layer_count(desc);
    const uint32_t depth = type == VK_IMAGE_TYPE_3D ? desc.depth : 1;
    const uint32_t height = type == VK_IMAGE_TYPE_1D ? 1 : desc.height;
    const uint32_t levels = std::max(desc.levels, 1u);
    const auto [scaled_width, scaled_height, is_scaled] =
        effective_extent(desc.width, height, scale_target ? render_scale_ : 1.0f);
    const uint32_t longest = std::max({desc.width, height, depth});
    if (!format.bytes_per_block || type == VK_IMAGE_TYPE_MAX_ENUM || !desc.width || !height || !depth ||
        longest > kMaxImageExtent || scaled_width > kMaxImageExtent || scaled_height > kMaxImageExtent ||
        layers > 2048 || depth > 2048 || levels > static_cast<uint32_t>(std::bit_width(longest)) || desc.samples > 1 ||
        (cube(view) && (desc.width != height || layers % 6)) ||
        (type == VK_IMAGE_TYPE_3D && (format.aspect & kDepthStencil))) {
        error = "unsupported image format, dimensions or sample count";
        return {};
    }
    uint64_t stride = desc.layer_stride;
    if (!stride) {
        if (desc.linear_stride) {
            stride = uint64_t(desc.linear_stride) * asagiri_bl::ceil_div(height, format.block_h) * depth;
        } else {
            stride = asagiri_bl::compute_layer_stride(desc.width, height, depth, levels, format.block_w, format.block_h,
                                                       format.bytes_per_block, desc.tile_y, desc.tile_z, depth > 1);
        }
    }
    if (!stride || stride > UINT64_MAX / layers) {
        error = "invalid image layer stride";
        return {};
    }
    const auto size = desc.storage_size ? desc.storage_size : stride * layers;
    if (size > UINT64_MAX - desc.address) {
        error = "image guest range overflow";
        return {};
    }
    auto result = std::make_shared<TextureImage>();
    result->device_ = device_;
    result->loader_ = loader_;
    result->allocator_ = allocator_;
    result->destroy_gen_ = destroy_gen_;
    result->gva = desc.address;
    result->storage_size = size;
    result->layer_stride = stride;
    result->width = desc.width;
    result->height = height;
    result->scaled_width = scaled_width;
    result->scaled_height = scaled_height;
    result->is_scaled = is_scaled;
    result->depth = depth;
    result->array_layers = layers;
    result->levels = levels;
    result->type = type;
    result->format = format;
    result->layout = ImageLayoutTracker(levels, layers, format.aspect);

    VkImageCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    info.imageType = type;
    info.extent = {scaled_width, scaled_height, depth};
    info.arrayLayers = layers;
    info.mipLevels = levels;
    info.samples = result->samples;
    info.format = format.vk_format;
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    info.usage = image_usage(format);
    if (type == VK_IMAGE_TYPE_2D && layers >= 6 && desc.width == height) {
        info.flags |= VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
    }
    if (type == VK_IMAGE_TYPE_3D) { info.flags |= VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT; }

    // A Maxwell TIC can reinterpret the same 32-bit render target as a different numeric format.
    VkImageFormatListCreateInfo list{};
    const VkFormat twins[] = {format.vk_format, format.srgb_twin};
    if (format.srgb_twin != VK_FORMAT_UNDEFINED || color32(info.format)) {
        list.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO;
        list.pViewFormats = color32(info.format) ? kColor32 : twins;
        list.viewFormatCount = color32(info.format) ? std::size(kColor32) : std::size(twins);
        info.pNext = &list;
        info.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
        if (info.usage & VK_IMAGE_USAGE_STORAGE_BIT) { info.flags |= VK_IMAGE_CREATE_EXTENDED_USAGE_BIT; }
    }
    result->usage = info.usage;
    result->flags = info.flags;
    if (metadata_only_) { return result; }
    VkImage image = VK_NULL_HANDLE;
    if (loader_->createImage(device_, &info, nullptr, &image) != VK_SUCCESS) {
        error = "vkCreateImage failed for texture";
        return {};
    }
    result->image = image;
    VkMemoryRequirements req{};
    loader_->getImageMemoryRequirements(device_, image, &req);
    if (!allocator_->allocate_device(MemoryPoolKind::DeviceImage, req, result->allocation_, error)) { return {}; }
    const auto& allocation = result->allocation_;
    if (loader_->bindImageMemory(device_, image, allocation.memory, allocation.offset) != VK_SUCCESS) {
        error = "vkBindImageMemory failed for texture";
        return {};
    }
    return result;
}

std::shared_ptr<TextureImage> TextureCache::create_private(const asagiri_texture_desc& desc, std::string& error,
                                                            bool scale_target) {
    if (!allocator_ || !allocator_->ensure_probed(error)) { return {}; }
    return create_image(desc, map_nvn_format(desc.format, allocator_->d24s8_supported()), error, scale_target);
}

std::shared_ptr<TextureImage> TextureCache::create_private_unscaled(const TextureImage& source, std::string& error) {
    if (!allocator_ || !allocator_->ensure_probed(error)) { return {}; }
    asagiri_texture_desc desc{};
    desc.address = source.gva;
    desc.storage_size = source.storage_size;
    desc.layer_stride = source.layer_stride;
    desc.width = source.width;
    desc.height = source.height;
    desc.depth = source.type == VK_IMAGE_TYPE_3D ? source.depth : source.array_layers;
    desc.levels = source.levels;
    desc.target = source.type == VK_IMAGE_TYPE_3D ? 2 : source.type == VK_IMAGE_TYPE_1D ? 0 :
                  (source.array_layers > 1 ? 4 : 1);
    return create_image(desc, source.format, error, false);
}

bool TextureCache::Entry::matches(const asagiri_texture_desc& desc, uint64_t gen, const FormatInfo& format) const {
    const auto type = image_type(nvn_view_type(desc.target));
    if (descriptor.format && (gen != generation || descriptor.format != desc.format || descriptor.pool != desc.pool ||
                              descriptor.pool_generation != desc.pool_generation || descriptor.target != desc.target ||
                              descriptor.pool_offset != desc.pool_offset || descriptor.tile_x != desc.tile_x ||
                              descriptor.tile_y != desc.tile_y || descriptor.tile_z != desc.tile_z ||
                              descriptor.linear_stride != desc.linear_stride)) {
        return false;
    }
    return image->type == type && image->format.vk_format == format.vk_format && image->width == desc.width &&
           image->format.bytes_per_block == format.bytes_per_block && image->format.block_w == format.block_w &&
           image->format.block_h == format.block_h && image->height == (type == VK_IMAGE_TYPE_1D ? 1 : desc.height) &&
           image->depth == (type == VK_IMAGE_TYPE_3D ? desc.depth : 1) && image->array_layers == layer_count(desc) &&
           image->levels == std::max(desc.levels, 1u) && desc.samples <= 1 &&
           (!desc.layer_stride || image->layer_stride == desc.layer_stride) &&
           (!desc.storage_size || image->storage_size == desc.storage_size);
}

std::shared_ptr<TextureImage> TextureCache::existing(const asagiri_texture_desc& desc, uint64_t generation) {
    const auto [begin, end] = by_gva_.equal_range(desc.address);
    if (begin == end) { return {}; }
    const auto format = map_nvn_format(desc.format, allocator_->d24s8_supported());
    for (auto it = begin; it != end; ++it) {
        if (it->second.matches(desc, generation, format)) { return it->second.image; }
    }
    return {};
}

std::shared_ptr<TextureImage> TextureCache::resolve(const asagiri_texture_desc& desc, std::string& error,
                                                    uint64_t generation, ScaleMode mode) {
    if (!allocator_ || !allocator_->ensure_probed(error)) { return {}; }
    const auto format = map_nvn_format(desc.format, allocator_->d24s8_supported());
    const auto [begin, end] = by_gva_.equal_range(desc.address);
    auto accepts = [&](const TextureImage& image) {
        switch (mode) {
            case ScaleMode::Unscaled:
                return !image.is_scaled;
            case ScaleMode::Target:
                return image.is_scaled == effective_extent(image.width, image.height, render_scale_).scaled;
            case ScaleMode::Preserve:
            case ScaleMode::PreserveOrTarget:
                return true;
        }
        return false;
    };
    for (auto it = begin; it != end; ++it) {
        auto& entry = it->second;
        if (!entry.matches(desc, generation, format)) { continue; }
        if (!accepts(*entry.image)) { continue; }
        entry.generation = generation;
        entry.descriptor = desc;
        return entry.image;
    }
    const bool scale_target = mode == ScaleMode::Target ||
                              (mode == ScaleMode::PreserveOrTarget && !compressed_block(format));
    auto image = create_image(desc, format, error, scale_target);
    if (image) {
        by_gva_.emplace(desc.address, Entry{generation, image, desc});
        max_storage_size_ = std::max(max_storage_size_, image->storage_size);
        // Old leases stay alive through their fences. A new descriptor supersedes prior definitions at this GVA.
        for (auto it = by_gva_.lower_bound(desc.address); it != by_gva_.end() && it->first == desc.address;) {
            if (it->second.image == image) { break; }
            it->second.image->evict();
            it = by_gva_.erase(it);
        }
        ++generation_;
    }
    return image;
}

std::shared_ptr<TextureImage> TextureCache::resolve(const DecodedTic& tic, uint32_t& alias_base_layer,
                                                    std::string& error) {
    alias_base_layer = 0;
    if (!tic.gva || !tic.depth || (tic.header_version != 2 && tic.header_version != 3 && tic.header_version != 4) ||
        tic_view_type(tic.tex_type) == VK_IMAGE_VIEW_TYPE_MAX_ENUM) {
        error = "invalid or unsupported texture header";
        return {};
    }
    if (!allocator_ || !allocator_->ensure_probed(error)) { return {}; }
    const auto format = map_tic_format(tic.tic0, tic.srgb, allocator_->d24s8_supported());
    if (auto match = find_tic(tic, format, alias_base_layer)) { return match; }
    if (tic.header_version == 2 && tic.pitch < uint64_t(asagiri_bl::ceil_div(tic.width, format.block_w)) *
                                                  format.bytes_per_block) {
        error = "texture pitch is smaller than one block row";
        return {};
    }
    static constexpr uint32_t targets[] = {0, 1, 2, 8, 3, 4, 10, 7, 9};
    asagiri_texture_desc desc{};
    desc.address = tic.gva;
    desc.target = targets[tic.tex_type];
    desc.width = tic.width;
    desc.height = tic.height;
    desc.depth = tic.depth;
    desc.levels = tic.levels;
    desc.linear_stride = tic.pitch;
    desc.tile_y = tic.tile_y;
    desc.tile_z = tic.tile_z;
    auto image = create_image(desc, format, error);
    if (image) {
        // find_tic prefers newer entries at the same base and nearer array aliases.
        // An overlapping insertion can supersede a previously resolved view without an eviction.
        bool shadows = false;
        for (auto it = by_gva_.upper_bound(tic.gva); it != by_gva_.begin();) {
            --it;
            const auto delta = tic.gva - it->first;
            if (delta >= max_storage_size_) { break; }
            if (delta < it->second.image->storage_size) {
                shadows = true;
                ++it->second.image->layout_rev;
            }
        }
        if (shadows) { ++generation_; }
        by_gva_.emplace(tic.gva, Entry{0, image});
        max_storage_size_ = std::max(max_storage_size_, image->storage_size);
    }
    return image;
}

std::shared_ptr<TextureImage> TextureCache::find_tic(const DecodedTic& tic, const FormatInfo& format,
                                                      uint32_t& alias_base_layer) const {
    auto it = by_gva_.upper_bound(tic.gva);
    while (it != by_gva_.begin()) {
        --it;
        if (tic.gva - it->first >= max_storage_size_) { break; }
        if (fits(*it->second.image, tic, format, alias_base_layer)) { return it->second.image; }
    }
    return {};
}

bool TextureCache::initialized(const asagiri_texture_desc& desc, uint64_t generation) const {
    const auto [first, last] = by_gva_.equal_range(desc.address);
    if (first == last) { return false; }
    const auto format = map_nvn_format(desc.format, allocator_->d24s8_supported());
    for (auto it = first; it != last; ++it) {
        const auto& entry = it->second;
        if (!entry.matches(desc, generation, format)) { continue; }
        ImageViewKey range;
        range.mip_count = entry.image->levels;
        range.layer_count = entry.image->array_layers;
        return defined(*entry.image, range);
    }
    return false;
}

bool TextureCache::initialized(const DecodedTic& tic) const {
    if (by_gva_.empty() || !tic.gva || !tic.depth || !tic.levels) { return false; }
    uint32_t layer = 0;
    const auto format = map_tic_format(tic.tic0, tic.srgb, allocator_->d24s8_supported());
    const auto image = find_tic(tic, format, layer);
    return image && defined(*image, sampled_range(tic, layer, image->levels));
}

void TextureCache::invalidate(uint64_t gva, uint64_t size) {
    if (!size || by_gva_.empty()) { return; }
    const Span span{gva, size};
    invalidate_batch({&span, 1});
}

void TextureCache::invalidate_batch(std::span<const Span> spans) {
    if (spans.empty() || by_gva_.empty()) { return; }
    if (!spans.front().address && spans.front().size == UINT64_MAX) {
        for (auto& [address, entry] : by_gva_) { entry.image->evict(); }
        by_gva_.clear();
        max_storage_size_ = 0;
        ++generation_;
        return;
    }
    const auto first = spans.front().address;
    auto it = by_gva_.lower_bound(first - std::min(first, max_storage_size_));
    const auto count = by_gva_.size();
    // Each image only needs the first dirty span ending after its start.
    for (const auto& span : spans) {
        if (!span.size) { continue; }
        const auto end = span.address + std::min(span.size, UINT64_MAX - span.address);
        while (it != by_gva_.end() && it->first < end) {
            if (it->first >= span.address || it->second.image->storage_size > span.address - it->first) {
                it->second.image->evict();
                it = by_gva_.erase(it);
            } else {
                ++it;
            }
        }
        if (it == by_gva_.end()) { break; }
    }
    if (count != by_gva_.size()) { ++generation_; }
    if (by_gva_.empty()) { max_storage_size_ = 0; }
}

VkImageView TextureCache::view(TextureImage& image, ImageViewKey key, std::string& error) {
    if (key.format == VK_FORMAT_UNDEFINED) { key.format = image.format.vk_format; }
    if (key.is_attachment || key.is_storage) {
        std::fill(std::begin(key.swizzle), std::end(key.swizzle), 0);
        key.mip_count = 1;
    }
    if (key.is_storage) {
        if (key.format == VK_FORMAT_R8G8B8A8_SRGB) { key.format = VK_FORMAT_R8G8B8A8_UNORM; }
        if (key.format == VK_FORMAT_B8G8R8A8_SRGB) { key.format = VK_FORMAT_B8G8R8A8_UNORM; }
    }
    if (!key.is_attachment && key.aspect == kDepthStencil) { key.aspect = VK_IMAGE_ASPECT_DEPTH_BIT; }
    if (!can_view(image, key)) {
        error = "incompatible image view or subresource range";
        return VK_NULL_HANDLE;
    }
    if (metadata_only_) { return (VkImageView)1; }
    auto [it, inserted] = image.views_.try_emplace(key, VK_NULL_HANDLE);
    if (!inserted) { return it->second; }

    VkImageViewCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    info.image = image.image;
    info.viewType = key.view_type;
    info.format = key.format;
    auto swizzle = [&](unsigned i) { return static_cast<VkComponentSwizzle>(key.swizzle[i]); };
    info.components = {swizzle(0), swizzle(1), swizzle(2), swizzle(3)};
    info.subresourceRange = {key.aspect, key.base_mip, key.mip_count, key.base_layer, key.layer_count};
    // Restrict the view to the actual role. In particular sRGB views cannot inherit storage usage.
    VkImageViewUsageCreateInfo usage{};
    usage.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO;
    usage.usage = key.is_storage ? VK_IMAGE_USAGE_STORAGE_BIT : VK_IMAGE_USAGE_SAMPLED_BIT;
    if (key.is_attachment) {
        usage.usage = (key.aspect & kDepthStencil) ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
                                                  : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    }
    info.pNext = &usage;
    if (loader_->createImageView(device_, &info, nullptr, &it->second) != VK_SUCCESS) {
        image.views_.erase(it);
        error = "vkCreateImageView failed for texture";
        return VK_NULL_HANDLE;
    }
    return it->second;
}

std::shared_ptr<TextureSampler> TextureCache::sampler(const SamplerKey& key, std::string& error) {
    if (auto it = samplers_.find(key); it != samplers_.end()) {
        it->second->last_use_ = ++serial_;
        return it->second;
    }
    if (!loader_ || key.wrap_u > 3 || key.wrap_v > 3 || key.wrap_w > 3 || key.mag_filter > 1 || key.min_filter > 1 ||
        key.mip_mode > 1 || key.compare_op > 7 || key.max_aniso > 16 || key.reduction > 2 ||
        key.border_color > VK_BORDER_COLOR_INT_OPAQUE_WHITE || key.unnormalized) {
        error = "unsupported sampler state";
        return {};
    }
    if (samplers_.size() >= kMaxSamplers) {
        auto oldest = samplers_.end();
        for (auto it = samplers_.begin(); it != samplers_.end(); ++it) {
            if (it->second.use_count() == 1 &&
                (oldest == samplers_.end() || it->second->last_use_ < oldest->second->last_use_)) {
                oldest = it;
            }
        }
        if (oldest == samplers_.end()) {
            error = "all cached samplers are in flight";
            return {};
        }
        if (destroy_gen_) { destroy_gen_->fetch_add(1, std::memory_order_release); }
        samplers_.erase(oldest);
    }
    VkSamplerCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    info.addressModeU = static_cast<VkSamplerAddressMode>(key.wrap_u);
    info.addressModeV = static_cast<VkSamplerAddressMode>(key.wrap_v);
    info.addressModeW = static_cast<VkSamplerAddressMode>(key.wrap_w);
    info.magFilter = static_cast<VkFilter>(key.mag_filter);
    info.minFilter = static_cast<VkFilter>(key.min_filter);
    info.mipmapMode = static_cast<VkSamplerMipmapMode>(key.mip_mode);
    info.compareEnable = key.compare_enable != 0;
    info.compareOp = static_cast<VkCompareOp>(key.compare_op);
    info.anisotropyEnable = key.max_aniso > 1;
    info.maxAnisotropy = static_cast<float>(std::max<uint8_t>(1, key.max_aniso));
    info.borderColor = static_cast<VkBorderColor>(key.border_color);
    info.mipLodBias = std::clamp(key.lod_bias_fixed / 256.0f, -15.0f, 15.0f);
    info.minLod = key.min_lod_fixed / 256.0f;
    info.maxLod = std::max(info.minLod, key.max_lod_fixed / 256.0f);
    VkSamplerReductionModeCreateInfo reduction{};
    if (key.reduction && !info.compareEnable) {
        reduction.sType = VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO;
        reduction.reductionMode = static_cast<VkSamplerReductionMode>(key.reduction);
        info.pNext = &reduction;
    }
    auto result = std::make_shared<TextureSampler>();
    VkSampler handle = VK_NULL_HANDLE;
    if (loader_->createSampler(device_, &info, nullptr, &handle) != VK_SUCCESS) {
        error = "vkCreateSampler failed";
        return {};
    }
    result->sampler = handle;
    result->destroy_gen_ = destroy_gen_;
    result->device_ = device_;
    result->loader_ = loader_;
    result->last_use_ = ++serial_;
    samplers_.emplace(key, result);
    return result;
}

std::shared_ptr<TextureImage> TextureCache::fallback(FormatKind kind, VkImageViewType type, std::string& error) {
    const auto dim = image_type(type);
    asagiri_texture_desc desc{};
    desc.target = dim == VK_IMAGE_TYPE_1D ? 0 : dim == VK_IMAGE_TYPE_3D ? 2 : 4;
    desc.width = desc.height = desc.levels = 1;
    desc.depth = dim == VK_IMAGE_TYPE_2D ? 6 : 1;
    switch (kind) {
        case FormatKind::Depth:
        case FormatKind::DepthStencil: desc.format = 0x34; break;
        case FormatKind::Uint:
        case FormatKind::Stencil: desc.format = 0x27; break;
        case FormatKind::Sint: desc.format = 0x28; break;
        default: desc.format = 0x25; break;
    }
    if (dim == VK_IMAGE_TYPE_MAX_ENUM || (desc.format == 0x34 && dim != VK_IMAGE_TYPE_2D)) {
        error = "unsupported fallback image type";
        return {};
    }
    const auto key = std::make_pair(map_nvn_format(desc.format, true).vk_format, dim);
    if (auto it = fallbacks_.find(key); it != fallbacks_.end()) { return it->second; }
    auto image = create_private(desc, error);
    if (image) { fallbacks_.emplace(key, image); }
    return image;
}

std::shared_ptr<TextureSampler> TextureCache::fallback_sampler(std::string& error) {
    if (!default_sampler_) {
        SamplerKey key;
        key.wrap_u = key.wrap_v = key.wrap_w = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        default_sampler_ = sampler(key, error);
    }
    return default_sampler_;
}

bool TextureCache::null_sampled(VkCommandBuffer cb, VkImageViewType type, bool shadow, VkDescriptorImageInfo& out,
                                std::string& error, std::shared_ptr<TextureSampler>* out_sampler) {
    out = {};
    auto image = fallback(shadow ? FormatKind::Depth : FormatKind::Unorm, type, error);
    if (!image) { return false; }
    if (shadow && !shadow_sampler_) {
        SamplerKey key;
        key.wrap_u = key.wrap_v = key.wrap_w = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        key.compare_enable = 1;
        key.compare_op = VK_COMPARE_OP_NEVER;
        shadow_sampler_ = sampler(key, error);
    }
    auto sample = shadow ? shadow_sampler_ : fallback_sampler(error);
    if (!sample) { return false; }
    ImageViewKey key;
    key.view_type = type;
    key.layer_count = cube(type) ? 6 : 1;
    key.aspect = image->format.aspect;
    const auto sampled_view = view(*image, key, error);
    if (!sampled_view) { return false; }

    constexpr auto layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    if (image->layout.state(0, 0)->layout != layout) {
        pending_fallbacks_.push_back(image);
        constexpr auto transfer = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        const VkImageSubresourceRange range{key.aspect, 0, 1, 0, image->array_layers};
        auto transition = [&](VkImageLayout next, VkPipelineStageFlags stage, VkAccessFlags access) {
            return image->layout.transition(cb, loader_->cmdPipelineBarrier, image->image, range.aspectMask, 0, 1,
                                            0, range.layerCount, next, stage, access);
        };
        if (!transition(transfer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT)) {
            error = "cannot transition fallback texture for clearing";
            return false;
        }
        if (shadow) {
            const VkClearDepthStencilValue zero{};
            loader_->cmdClearDepthStencilImage(cb, image->image, transfer, &zero, 1, &range);
        } else {
            const VkClearColorValue zero{};
            loader_->cmdClearColorImage(cb, image->image, transfer, &zero, 1, &range);
        }
        if (!transition(layout, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_SHADER_READ_BIT)) {
            error = "cannot transition fallback texture for sampling";
            return false;
        }
    }
    out = {sample->sampler, sampled_view, layout};
    if (out_sampler) { *out_sampler = sample; }
    return true;
}

void TextureCache::finish_recording(bool submitted) {
    if (!submitted) {
        for (const auto& image : pending_fallbacks_) {
            image->layout = ImageLayoutTracker(1, image->array_layers, image->format.aspect);
        }
    }
    pending_fallbacks_.clear();
}

} // namespace asagiri_res
