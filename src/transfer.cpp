// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors

#include "backend.h"
#include "scale.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>

namespace asagiri_res {
namespace {

using asagiri_op::Target;
using asagiri_tex::FormatInfo;
using asagiri_tex::FormatKind;

constexpr uint32_t kViewLevels = 1, kViewLayers = 2, kViewTarget = 32;
constexpr uint32_t kLinear = 1, kMirrorX = 4, kMirrorY = 8, kMirrorZ = 16;
constexpr uint32_t kOneDArray = 3;
constexpr VkImageLayout kSrc = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
constexpr VkImageLayout kDst = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;

bool fail(std::string& error, const char* reason) {
    error = reason;
    return false;
}

int32_t scaled_offset(uint32_t value, float scale) {
    // Offsets are non-negative; zero stays zero because scale_dim has a 1 pixel minimum.
    return static_cast<int32_t>(value ? asagiri_res::scale_dim(value, scale) : 0u);
}

asagiri_objects::Identity identity(const Target& t) {
    return {ASAGIRI_OBJECT_TEXTURE, t.texture, t.generation};
}

struct Region {
    ImageViewKey view;
    VkOffset3D offset{};
    VkExtent3D extent{};
    VkExtent3D mip{};

    bool empty() const { return !extent.width || !extent.height || !extent.depth; }
    bool full() const {
        return extent.width == mip.width && extent.height == mip.height && extent.depth == mip.depth;
    }
    VkOffset3D end() const {
        return {offset.x + int32_t(extent.width), offset.y + int32_t(extent.height), offset.z + int32_t(extent.depth)};
    }
    VkImageSubresourceLayers layers(VkImageAspectFlags aspect) const {
        return {aspect, view.base_mip, view.base_layer, view.layer_count};
    }
};

bool compressed(const FormatInfo& f) {
    return f.block_w > 1 && !f.is_astc && !f.is_etc;
}

bool region(const TextureImage& image, const Target& target, uint32_t type, const uint32_t* box, Region& r,
            std::string& error) {
    const auto& v = target.view;
    const uint32_t flags = target.has_view ? v.flags : 0;
    const uint32_t level = flags & kViewLevels ? v.base_level : 0;
    const uint32_t base = flags & kViewLayers ? v.base_layer : 0;
    const bool one_d = (flags & kViewTarget ? v.target : type) == kOneDArray;
    const uint32_t x = box[0], y = one_d ? 0 : box[1], z = one_d ? box[1] : box[2];
    const uint32_t w = box[3], h = one_d ? 1 : box[4], d = one_d ? box[4] : box[5];
    if (!w || !h || !d) { return true; }
    if (level >= image.levels) { return fail(error, "texture transfer mip out of range"); }

    const bool volume = image.type == VK_IMAGE_TYPE_3D;
    r.mip = {std::max(1u, image.width >> level), std::max(1u, image.height >> level),
             std::max(1u, image.depth >> level)};
    const uint32_t limit = volume ? r.mip.depth : image.array_layers;
    if (uint64_t(x) + w > r.mip.width || uint64_t(y) + h > r.mip.height || uint64_t(base) + z + d > limit ||
        ((flags & kViewLayers) && v.layer_count && uint64_t(z) + d > v.layer_count)) {
        return fail(error, "texture transfer region out of range");
    }
    if (compressed(image.format)) {
        auto aligned = [](uint32_t pos, uint32_t size, uint32_t edge, uint32_t block) {
            return pos % block == 0 && (size % block == 0 || pos + size == edge);
        };
        if (!aligned(x, w, r.mip.width, image.format.block_w) || !aligned(y, h, r.mip.height, image.format.block_h)) {
            return fail(error, "compressed texture copy is not block aligned");
        }
    }
    r.view.aspect = image.format.aspect;
    r.view.base_mip = level;
    r.view.base_layer = volume ? 0 : base + z;
    r.view.layer_count = volume ? 1 : d;
    r.offset = {int32_t(x), int32_t(y), volume ? int32_t(base + z) : 0};
    r.extent = {w, h, volume ? d : 1};
    if (image.is_scaled && image.width && image.height && image.scaled_width && image.scaled_height) {
        const float scale_x = static_cast<float>(image.scaled_width) / static_cast<float>(image.width);
        const float scale_y = static_cast<float>(image.scaled_height) / static_cast<float>(image.height);
        r.offset.x = scaled_offset(x, scale_x);
        r.offset.y = scaled_offset(y, scale_y);
        r.extent.width = asagiri_res::scale_dim(w, scale_x);
        r.extent.height = asagiri_res::scale_dim(h, scale_y);
        r.mip.width = asagiri_res::scale_dim(r.mip.width, scale_x);
        r.mip.height = asagiri_res::scale_dim(r.mip.height, scale_y);
    }
    return true;
}

VkImageAspectFlags clear_aspects(VkImageAspectFlags available, uint32_t mask) {
    if (available == VK_IMAGE_ASPECT_COLOR_BIT) { return (mask & 15) ? available : 0; }
    VkImageAspectFlags aspects = 0;
    if (mask & 1) { aspects |= VK_IMAGE_ASPECT_DEPTH_BIT; }
    if ((mask & 2) || (available == VK_IMAGE_ASPECT_STENCIL_BIT && (mask & 1))) {
        aspects |= VK_IMAGE_ASPECT_STENCIL_BIT;
    }
    return available & aspects;
}

bool clear_rect(const VulkanLoader& vk, VkCommandBuffer cb, TextureCache& textures,
                asagiri_vk::GraphicsPipelineCache& pipelines, TextureImage& image, const Region& r,
                const asagiri_op::ClearTexture& clear, VkImageAspectFlags aspects, std::string& error) {
    auto view = r.view;
    view.is_attachment = true;
    if (image.type == VK_IMAGE_TYPE_1D) {
        view.view_type = VK_IMAGE_VIEW_TYPE_1D_ARRAY;
    } else {
        view.view_type = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    }
    // A 3D mip has one tracked subresource but its 2D attachment view selects individual slices.
    if (image.type == VK_IMAGE_TYPE_3D) {
        view.base_layer = uint32_t(r.offset.z);
        view.layer_count = r.extent.depth;
    }
    auto handle = textures.view(image, view, error);
    if (!handle) { return false; }
    const asagiri_vk::RenderAttachment attachment{handle, image.format.vk_format, {r.mip.width, r.mip.height},
                                                  view.layer_count, image.samples, true};
    const VkRect2D bounds{{r.offset.x, r.offset.y}, {r.extent.width, r.extent.height}};
    // The region is already scaled by region() when image.is_scaled; do not scale again in clear().
    const asagiri_vk::RenderPassController::ClearScissor clear_bounds(bounds, true);
    asagiri_vk::RenderPassController pass;
    asagiri_vk::RenderTargets targets;
    bool ok;
    if (aspects == VK_IMAGE_ASPECT_COLOR_BIT) {
        targets.color_count = 1;
        targets.color[0] = attachment;
        asagiri_op::ClearColor color{};
        color.mask = clear.mask & 15;
        std::memcpy(color.color, clear.color, sizeof(color.color));
        ok = pass.clear_color(vk, cb, targets, clear_bounds, color, pipelines, error);
    } else {
        targets.depth = attachment;
        asagiri_op::ClearDepthStencil ds{};
        ds.depth_enable = (aspects & VK_IMAGE_ASPECT_DEPTH_BIT) != 0;
        ds.stencil_mask = (aspects & VK_IMAGE_ASPECT_STENCIL_BIT) ? 0xffu : 0u;
        ds.depth_bits = clear.color[0];
        ds.stencil = clear.color[1];
        ok = pass.clear_depth_stencil(vk, cb, targets, clear_bounds, ds, pipelines, error);
    }
    pass.end(vk, cb);
    return ok;
}

uint32_t block_bytes(const FormatInfo& f) {
    if (f.expand_rgb32) { return 16; }
    if (f.is_astc || f.is_etc) { return 4; }
    return f.bytes_per_block;
}

bool copy_region(const VulkanLoader& vk, VkCommandBuffer cb, const TextureImage& src, const Region& from,
                 const TextureImage& dst, const Region& to, uint32_t flags, std::string& error) {
    const auto& a = src.format;
    const auto& b = dst.format;
    const bool color = a.aspect == VK_IMAGE_ASPECT_COLOR_BIT;
    if (a.aspect != b.aspect || (!color && a.vk_format != b.vk_format) || src.samples != dst.samples ||
        src.type != dst.type || (flags & ~0x1fu)) {
        return fail(error, "incompatible texture copy");
    }
    const bool unscaled = from.extent.width == to.extent.width && from.extent.height == to.extent.height &&
                          from.extent.depth == to.extent.depth && from.view.layer_count == to.view.layer_count;
    const bool packed = compressed(a) || compressed(b);
    const bool direct = unscaled && !(flags & (kMirrorX | kMirrorY | kMirrorZ)) &&
                        block_bytes(a) == block_bytes(b) && compressed(a) == compressed(b);
    const bool integer = a.kind == FormatKind::Uint || a.kind == FormatKind::Sint;
    const bool dst_integer = b.kind == FormatKind::Uint || b.kind == FormatKind::Sint;
    if (!direct && (packed || src.samples != VK_SAMPLE_COUNT_1_BIT || integer != dst_integer ||
                    (integer && a.kind != b.kind))) {
        return fail(error, "unsupported texture blit formats");
    }

    if (!cb) { return true; }
    for (auto aspect : {VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_ASPECT_STENCIL_BIT}) {
        if (!(a.aspect & aspect)) { continue; }
        if (direct) {
            const VkImageCopy copy{from.layers(aspect), from.offset, to.layers(aspect), to.offset, from.extent};
            vk.cmdCopyImage(cb, src.image, kSrc, dst.image, kDst, 1, &copy);
            continue;
        }
        const auto filter = (flags & kLinear) && color && !integer ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
        VkImageBlit blit{from.layers(aspect), {from.offset, from.end()}, to.layers(aspect), {to.offset, to.end()}};
        auto& bounds = blit.dstOffsets;
        if (flags & kMirrorX) { std::swap(bounds[0].x, bounds[1].x); }
        if ((flags & kMirrorY) && src.type != VK_IMAGE_TYPE_1D) { std::swap(bounds[0].y, bounds[1].y); }
        if ((flags & kMirrorZ) && src.type == VK_IMAGE_TYPE_3D) { std::swap(bounds[0].z, bounds[1].z); }

        // Array layers are discrete. Match NVN's integer source layer step, reversing it for MIRROR_Z.
        const uint32_t count = to.view.layer_count;
        const uint32_t step = from.view.layer_count / count;
        blit.srcSubresource.layerCount = blit.dstSubresource.layerCount = 1;
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t layer = (flags & kMirrorZ) ? from.view.layer_count - 1 - i * step : i * step;
            blit.srcSubresource.baseArrayLayer = from.view.base_layer + layer;
            blit.dstSubresource.baseArrayLayer = to.view.base_layer + i;
            vk.cmdBlitImage(cb, src.image, kSrc, dst.image, kDst, 1, &blit, filter);
        }
    }
    return true;
}

} // namespace

bool validate_transfer_region(const TextureImage& image, const asagiri_op::Target& target, uint32_t type,
                              const uint32_t* box, VkOffset3D& offset, VkExtent3D& extent, VkExtent3D& mip,
                              std::string& error) {
    Region r;
    if (!region(image, target, type, box, r, error)) { return false; }
    offset = r.offset;
    extent = r.extent;
    mip = r.mip;
    return true;
}

bool Backend::validate_transfer(Batch& batch, const Op& op, std::string& error) {
    auto desc = [&](const Target& t) -> const asagiri_texture_desc& {
        return std::get<asagiri_texture_desc>(*batch.objects.at(identity(t)));
    };
    Region from, to;
    if (const auto* clear = std::get_if<asagiri_op::ClearTexture>(&op.value)) {
        const auto& t = clear->target;
        auto dst = submit_tex_init_.resolve(desc(t), error, t.generation, ScaleMode::PreserveOrTarget);
        if (!dst || !region(*dst, t, desc(t).target, clear->region, to, error)) { return false; }
        const auto aspects = clear_aspects(dst->format.aspect, clear->mask);
        if (!aspects || to.empty()) { return true; }
        if (compressed(dst->format)) { return fail(error, "compressed texture clear"); }
        if (aspects == VK_IMAGE_ASPECT_COLOR_BIT && (clear->mask & 15) != 15) {
            asagiri_vk::RenderTargets targets;
            targets.color_count = 1;
            targets.color[0] = {(VkImageView)1, dst->format.vk_format, {to.mip.width, to.mip.height}};
            asagiri_op::ClearColor color{};
            color.mask = clear->mask & 15;
            // A color clear validates only the attachment format and mask.
            if (!asagiri_vk::validate_graphics(targets, batch.initial, color, 0, error)) { return false; }
        }
        submit_tex_init_.define(dst, to.view);
        return true;
    }
    const auto& copy = std::get<asagiri_op::CopyTexture>(op.value);
    auto src = submit_tex_init_.resolve(desc(copy.src), error, copy.src.generation, ScaleMode::Preserve);
    auto dst = submit_tex_init_.resolve(desc(copy.dst), error, copy.dst.generation,
                                        src && src->is_scaled ? ScaleMode::PreserveOrTarget : ScaleMode::Preserve);
    if (!src || !dst || !region(*src, copy.src, desc(copy.src).target, copy.src_region, from, error) ||
        !region(*dst, copy.dst, desc(copy.dst).target, copy.dst_region, to, error)) { return false; }
    if (from.empty() || to.empty()) { return true; }
    if (!copy_region(*vk_, VK_NULL_HANDLE, *src, from, *dst, to, copy.flags, error)) { return false; }
    submit_tex_init_.define(dst, to.view);
    return true;
}

bool Backend::transfer(Batch& batch, Work& work, VkCommandBuffer cb, const Op& op, std::string& error) {
    auto desc = [&](const Target& t) -> const asagiri_texture_desc& {
        return std::get<asagiri_texture_desc>(*batch.objects.at(identity(t)));
    };
    if (op.code == asagiri_op::kNvnOpClearTexture) {
        const auto& clear = std::get<asagiri_op::ClearTexture>(op.value);
        auto img = texture(batch, identity(clear.target), error, ScaleMode::PreserveOrTarget);
        if (!img) { return false; }
        if (!(clear.mask & 15)) { return true; }
        Region r;
        if (!region(*img, clear.target, desc(clear.target).target, clear.region, r, error)) { return false; }
        const auto aspects = clear_aspects(img->format.aspect, clear.mask);
        if (!aspects || r.empty()) { return true; }
        if (compressed(img->format)) { return fail(error, "compressed texture clear"); }
        const bool color = aspects == VK_IMAGE_ASPECT_COLOR_BIT;
        const bool complete = color ? (clear.mask & 15) == 15 : aspects == img->format.aspect;
        if (!r.full() || !complete || img->samples != VK_SAMPLE_COUNT_1_BIT) {
            if (!work.dst_upload.empty() && !upload_image(batch, cb, img, work.dst_upload.view(batch.upload_levels), error)) { return false; }
            const auto layout = color ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL :
                                        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            if (!move(batch, cb, img, r.view, layout, error)) { return false; }
            return clear_rect(*vk_, cb, textures_, pipelines_, *img, r, clear, aspects, error);
        }
        if (!move(batch, cb, img, r.view, kDst, error)) { return false; }
        VkImageSubresourceRange range{aspects, r.view.base_mip, 1, r.view.base_layer, r.view.layer_count};
        if (color) {
            // NVN already carries float, signed or unsigned words in the Vulkan union's bit representation.
            VkClearColorValue value{};
            std::memcpy(value.uint32, clear.color, sizeof(clear.color));
            vk_->cmdClearColorImage(cb, img->image, kDst, &value, 1, &range);
        } else {
            const float depth = std::bit_cast<float>(clear.color[0]);
            VkClearDepthStencilValue ds{std::isnan(depth) ? 0.0f : std::clamp(depth, 0.0f, 1.0f), clear.color[1] & 255};
            vk_->cmdClearDepthStencilImage(cb, img->image, kDst, &ds, 1, &range);
        }
        return true;
    }

    const auto& copy = std::get<asagiri_op::CopyTexture>(op.value);
    auto src = texture(batch, identity(copy.src), error, ScaleMode::Preserve);
    if (!src) { return false; }
    auto dst = texture(batch, identity(copy.dst), error,
                       src->is_scaled ? ScaleMode::PreserveOrTarget : ScaleMode::Preserve);
    if (!dst) { return false; }
    Region from, to;
    if (!region(*src, copy.src, desc(copy.src).target, copy.src_region, from, error) ||
        !region(*dst, copy.dst, desc(copy.dst).target, copy.dst_region, to, error)) { return false; }
    if (from.empty() || to.empty()) { return true; }
    if (!upload_image(batch, cb, src, work.upload.view(batch.upload_levels), error)) { return false; }
    if (!to.full() && !work.dst_upload.empty() &&
        !upload_image(batch, cb, dst, work.dst_upload.view(batch.upload_levels), error)) { return false; }
    if (!move(batch, cb, src, from.view, kSrc, error)) { return false; }
    if (src == dst) {
        // GENERAL alone cannot legalize overlapping copy regions. Pin a snapshot through the batch fence.
        auto snapshot = textures_.create_private(desc(copy.src), error, src->is_scaled);
        if (!snapshot) { return false; }
        batch.pin(snapshot);
        if (!move(batch, cb, snapshot, from.view, kDst, error) ||
            !copy_region(*vk_, cb, *src, from, *snapshot, from, 0, error) ||
            !move(batch, cb, snapshot, from.view, kSrc, error)) { return false; }
        src = std::move(snapshot);
    }
    if (!move(batch, cb, dst, to.view, kDst, error)) { return false; }
    return copy_region(*vk_, cb, *src, from, *dst, to, copy.flags, error);
}

} // namespace asagiri_res
