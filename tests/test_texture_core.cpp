// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors

#include "blocklinear.h"
#include "scale.h"
#include "texture_cache.h"
#include "vulkan_fixture.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace asagiri_res {
void present_image_extent(const TextureImage& image, uint32_t& width, uint32_t& height);
std::shared_ptr<TextureImage> create_present_image(TextureCache& textures, const asagiri_texture_desc& display,
                                                   std::string& error);
}

namespace {

using namespace asagiri_res;
using namespace asagiri_tex;

struct CapturedExtent {
    uint32_t width = 0, height = 0;
};
CapturedExtent g_captured_extent;
PFN_vkCreateImage g_real_create_image = nullptr;

VKAPI_ATTR VkResult VKAPI_CALL capture_create_image(VkDevice device, const VkImageCreateInfo* info,
                                                    const VkAllocationCallbacks* callbacks, VkImage* image) {
    g_captured_extent = {info->extent.width, info->extent.height};
    return g_real_create_image(device, info, callbacks, image);
}

void check(bool ok, const char* message, const std::string& detail = {}) {
    if (ok) { return; }
    std::fprintf(stderr, "texture test failed: %s %s\n", message, detail.c_str());
    std::exit(1);
}

void formats() {
    for (uint32_t f = 0; f <= 0xa1; ++f) {
        const auto info = map_nvn_format(f, true);
        const bool valid = f >= 1 && f <= 0xa0 && (f < 0x19 || f > 0x21) && (f < 0x51 || f > 0x6c);
        check((info.vk_format != VK_FORMAT_UNDEFINED) == valid && bool(info.bytes_per_block) == valid,
              "texture format coverage");
    }
    check(map_nvn_format(0x33, true).vk_format == VK_FORMAT_D24_UNORM_S8_UINT &&
              map_nvn_format(0x35, false).vk_format == VK_FORMAT_D32_SFLOAT_S8_UINT &&
              map_nvn_format(0x34, true).vk_format == VK_FORMAT_D32_SFLOAT,
          "depth fallback");
    check(map_nvn_format(0x4f, true).vk_format == VK_FORMAT_BC6H_SFLOAT_BLOCK &&
              map_nvn_format(0x50, true).vk_format == VK_FORMAT_BC6H_UFLOAT_BLOCK,
          "signed and unsigned BC6H");
    check(map_nvn_format(0x22, true).expand_rgb32 && map_nvn_format(0x22, true).bytes_per_block == 12,
          "guest RGB32 pitch");
    check(map_tic_format(0x57, false, true).block_w == 10 && map_tic_format(0x57, false, true).block_h == 6 &&
              map_tic_format(0x46, true, true).vk_format == VK_FORMAT_R8G8B8A8_SRGB,
          "sparse ASTC codes");
    check(map_tic_format(0x24, true, true).vk_format == VK_FORMAT_BC1_RGBA_SRGB_BLOCK &&
              map_tic_format(0x26, false, true).vk_format == VK_FORMAT_BC3_UNORM_BLOCK &&
              map_tic_format(0x28 | (1u << 7), false, true).vk_format == VK_FORMAT_BC5_SNORM_BLOCK &&
              map_tic_format(0x17, false, true).vk_format == VK_FORMAT_BC7_UNORM_BLOCK,
          "BC texture headers");
}

void descriptors() {
    uint32_t words[8] = {0x08u | (2u << 7) | (2u << 19) | (3u << 22) | (4u << 25) | (5u << 28),
                         0x12345678, 0xabcd | (3u << 21), 4u << 28 | 3u << 3 | 1u << 6,
                         31u | (1u << 22) | (8u << 23), 31u | (1u << 16), 0, 0x42};
    const auto tic = decode_tic(words);
    check(sizeof(words) == 32 && tic.gva == 0xabcd12345678ull && tic.width == 32 && tic.height == 32 &&
              tic.depth == 12 && tic.levels == 5 && tic.base_level == 2 && tic.max_level == 4 && tic.srgb &&
              tic.tile_y == 3 && tic.tile_z == 1 && tic_view_type(tic.tex_type) == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY,
          "cube array TIC");
    const auto sw = tic_swizzle(tic, map_nvn_format(0x99, true));
    check(sw.r == VK_COMPONENT_SWIZZLE_B && sw.b == VK_COMPONENT_SWIZZLE_R && sw.a == VK_COMPONENT_SWIZZLE_ONE,
          "BGRX swizzle");
    check(tic_reads_stencil(0x0d | 3u << 19) && tic_reads_stencil(0x0e | 2u << 19) &&
              !tic_reads_stencil(0x0e | 3u << 19),
          "stencil component");
    words[2] = 2u << 21;
    words[3] = 8;
    words[4] = 1u << 23;
    check(decode_tic(words).pitch == 256, "pitch header");
    uint32_t tsc[8] = {2u | 6u << 3 | 7u << 6 | 3u << 10 | 1u << 13 | 5u << 20,
                       2u | 2u << 4 | 3u << 6 | 1u << 10 | 0x1f00u << 12, 0x400100, 0, 0, 0, 0, 0x3f800000};
    const auto shadow = decode_tsc(tsc, FormatKind::Depth, true);
    check(shadow.wrap_u == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE &&
              shadow.wrap_v == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER &&
              shadow.wrap_w == VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT && shadow.mag_filter && shadow.min_filter &&
              shadow.mip_mode && shadow.compare_enable && shadow.compare_op == VK_COMPARE_OP_LESS_OR_EQUAL &&
              shadow.max_aniso == 10 && !shadow.reduction && shadow.lod_bias_fixed == -256 &&
              shadow.min_lod_fixed == 256 && shadow.max_lod_fixed == 1024 &&
              shadow.border_color == VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK,
          "TSC fields and shadow override");
    const auto integer = decode_tsc(tsc, FormatKind::Uint);
    check(!integer.mag_filter && !integer.min_filter && !integer.mip_mode && integer.max_aniso == 1 &&
              integer.reduction == 1 && integer.border_color == VK_BORDER_COLOR_INT_OPAQUE_BLACK,
          "integer texture sampler");
    const auto fmt = map_tic_format(tic.tic0, tic.srgb, true);
    check(sampled_format(fmt, tic.srgb && srgb_convert(tsc)) == VK_FORMAT_R8G8B8A8_SRGB, "sRGB view");
    tsc[0] = tsc[1] = 0;
    check(sampled_format(fmt, tic.srgb && srgb_convert(tsc)) == VK_FORMAT_R8G8B8A8_UNORM &&
              decode_tsc(tsc, FormatKind::Float).max_lod_fixed == 320,
          "linear view and disabled mip filtering");
}

void block_layouts() {
    using namespace asagiri_bl;
    check(gob_x_offset(16) == 32 && gob_x_offset(32) == 256 && gob_y_offset(1) == 16 && gob_y_offset(6) == 192,
          "GOB bit positions");
    for (uint32_t code : {1u, 0x25u, 0x29u, 0x3fu, 0x35u, 0x42u, 0x44u, 0x4au, 0x4du, 0x79u}) {
        const auto f = map_nvn_format(code, true);
        uint64_t offset = 0;
        for (uint32_t mip = 0; mip < 5; ++mip) {
            const auto lv = compute_level_layout(77, 53, 12, f.block_w, f.block_h, f.bytes_per_block, 4, 3, true, mip);
            check(lv.offset == offset && lv.size && lv.depth == std::max(1u, 12u >> mip), "mip chain offsets");
            if (mip == 4) { check(!lv.bh && !lv.bd, "mip tile shrink"); }
            offset += lv.size;
            std::vector<uint8_t> in(size_t(lv.row_bytes) * lv.block_rows * lv.depth);
            for (size_t i = 0; i < in.size(); ++i) { in[i] = static_cast<uint8_t>(i * 43 + (i >> 8)); }
            std::vector<uint8_t> tiled(lv.size + 1, 0xab), out(in.size());
            retile_level(in.data(), tiled.data(), lv.size, lv);
            untile_level(tiled.data(), lv.size, out.data(), lv);
            check(tiled.back() == 0xab && in == out, "3D mip tile round-trip");
            untile_level(tiled.data(), 0, out.data(), lv);
            check(std::all_of(out.begin(), out.end(), [](uint8_t b) { return b == 0; }), "truncated mip zero fill");
        }
        check(compute_layer_stride(77, 53, 12, 5, f.block_w, f.block_h, f.bytes_per_block, 4, 3, true) >= offset,
              "aligned layer stride");
    }
    check(!compute_level_layout(UINT32_MAX, 1, 1, 1, 1, 16, 0, 0, false, 0).size &&
              !compute_level_layout(1024, 1024, 1, 1, 1, 4, 0, 0, false, 32).size &&
              !compute_layer_stride(1, 1, 1, 1, 1, 1, 1, 255, 0, false),
          "layout overflow and invalid shifts");
}

asagiri_texture_desc surface(uint32_t format) {
    asagiri_texture_desc desc{};
    desc.address = 0x200000;
    desc.target = 1;
    desc.format = format;
    desc.width = desc.height = 32;
    desc.depth = desc.levels = 1;
    return desc;
}

void images(TextureCache& cache) {
    std::string error;
    constexpr std::pair<uint32_t, VkFormat> formats[] = {
        {1, VK_FORMAT_R8_UNORM}, {0x25, VK_FORMAT_R8G8B8A8_UNORM}, {0x38, VK_FORMAT_R8G8B8A8_SRGB},
        {5, VK_FORMAT_R16_SFLOAT}, {0x29, VK_FORMAT_R16G16B16A16_SFLOAT}, {0x3f, VK_FORMAT_B10G11R11_UFLOAT_PACK32},
    };
    for (const auto& [format, expected] : formats) {
        auto image = cache.create_private(surface(format), error);
        check(image && image->format.vk_format == expected && (image->usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT),
              "color image", error);
        ImageViewKey key;
        key.is_attachment = true;
        auto view = cache.view(*image, key, error);
        key.swizzle[1] = VK_COMPONENT_SWIZZLE_R;
        key.mip_count = 4;
        check(view && cache.view(*image, key, error) == view, "canonical attachment view", error);
    }

    auto desc = surface(0x25);
    desc.depth = 6;
    desc.target = 4;
    desc.layer_stride = 4096;
    auto array = cache.resolve(desc, error, 1);
    check(array && array == cache.resolve(desc, error, 1) && array != cache.create_private(desc, error),
          "descriptor reuse and private ownership", error);
    DecodedTic tic;
    tic.header_version = 3;
    tic.tic0 = 8 | (2u << 7);
    tic.width = tic.height = 32;
    tic.gva = desc.address + 4 * desc.layer_stride;
    uint32_t layer = 0;
    check(cache.resolve(tic, layer, error) == array && layer == 4, "array-layer alias", error);
    ImageViewKey key;
    key.base_layer = layer;
    key.format = VK_FORMAT_R8G8B8A8_SRGB;
    auto face = cache.view(*array, key, error);
    check(face && cache.view(*array, key, error) == face, "sRGB twin", error);
    key.base_layer = 0;
    key.layer_count = 6;
    key.view_type = VK_IMAGE_VIEW_TYPE_CUBE;
    check(cache.view(*array, key, error) != VK_NULL_HANDLE, "cube alias", error);
    key.base_layer = 1;
    check(!cache.view(*array, key, error), "out-of-range cube rejected");
    auto replacement = cache.resolve(desc, error, 2);
    check(replacement && replacement != array && cache.resolve(tic, layer, error) == replacement,
          "new generation replaces GVA lookup");
    cache.invalidate(tic.gva, 1);
    check(cache.resolve(desc, error, 2) != replacement && array->image, "overlap invalidation retains live leases");

    auto depth = cache.resolve(surface(0x35), error);
    check(depth && (depth->usage & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) &&
              !(depth->usage & VK_IMAGE_USAGE_STORAGE_BIT),
          "depth attachment and sampling", error);
    tic.tic0 = 0x0d;
    tic.gva = desc.address;
    check(cache.resolve(tic, layer, error) == depth && layer == 0, "depth TIC uses attachment image", error);
    key = {};
    key.aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
    check(cache.view(*depth, key, error), "depth sampled view", error);
    key.aspect = VK_IMAGE_ASPECT_STENCIL_BIT;
    check(cache.view(*depth, key, error), "stencil sampled view", error);
    key.aspect = depth->format.aspect;
    key.is_attachment = true;
    check(cache.view(*depth, key, error), "depth/stencil attachment", error);

    tic.tic0 = 0x17;
    tic.gva += 0x800000;
    auto bc = cache.resolve(tic, layer, error);
    check(bc && bc->format.vk_format == VK_FORMAT_BC7_UNORM_BLOCK &&
              !(bc->usage & (VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)),
          "BC7 sample-only image", error);
    check(cache.view(*bc, {}, error), "BC7 image view", error);
}

void upload_reuse(TextureCache& cache) {
    std::string error;
    auto desc = surface(0x25);
    desc.address = 0x400000;
    desc.target = 4;
    desc.depth = 4;
    desc.levels = 3;
    desc.layer_stride = 8192;
    desc.pool_generation = 9;
    auto image = cache.resolve(desc, error, 7);
    check(image && !cache.initialized(desc, 7), "new descriptor needs an upload", error);
    constexpr auto layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    check(image->layout.set_external_layout(0, 0, layout) && !cache.initialized(desc, 7),
          "first subresource cannot stand in for the entire image");

    DecodedTic tic;
    tic.header_version = 3;
    tic.tic0 = 8 | (2u << 7);
    tic.tex_type = 5;
    tic.width = tic.height = 32;
    tic.depth = 2;
    tic.levels = 3;
    tic.base_level = 1;
    tic.max_level = 2;
    tic.gva = desc.address + 2 * desc.layer_stride;
    check(!cache.initialized(tic), "missing alias layers");
    for (uint32_t layer = 2; layer < 4; ++layer) {
        check(image->layout.set_external_layout(1, layer, layout), "define sampled mip");
    }
    check(!cache.initialized(tic), "last requested mip remains undefined");
    tic.max_level = 1;
    check(cache.initialized(tic) && !cache.initialized(desc, 7), "only the selected layers and mip are required");
    tic.height = 16;
    check(!cache.initialized(tic), "different TIC dimensions");
    tic.height = 32;
    tic.tic0 = 0x0d;
    check(!cache.initialized(tic), "incompatible TIC format");
    for (uint32_t layer = 0; layer < 4; ++layer) {
        for (uint32_t mip = 0; mip < 3; ++mip) {
            check(image->layout.set_external_layout(mip, layer, layout), "define whole texture");
        }
    }
    check(cache.initialized(desc, 7) && !cache.initialized(desc, 8), "descriptor generation");
    auto other = desc;
    other.pool_generation++;
    check(!cache.initialized(other, 7), "backing pool generation");
    other = desc;
    other.tile_y++;
    check(!cache.initialized(other, 7) && cache.resolve(other, error, 7) != image,
          "same-generation layout change recreates the image");
}

void target_pixel(render_test::TestContext& ctx, TextureCache& cache, float scale, VkCommandBuffer cb,
                  VkBuffer buffer, VkDeviceSize offset) {
    const auto& vk = ctx.vk.loader;
    std::string error;
    auto desc = surface(0x25);
    desc.width = desc.height = 1;
    auto image = cache.resolve(desc, error, 7, ScaleMode::Target);
    const uint32_t extent = scale == 2.0f ? 2 : 1;
    check(image && image->scaled_width == extent && image->scaled_height == extent &&
              image->is_scaled == (extent != 1), "rounded target extent", error);
    const auto generation = cache.generation();
    const auto handle = image->image;
    check(image->layout.transition(cb, vk.cmdPipelineBarrier, handle, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1,
                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   VK_ACCESS_TRANSFER_WRITE_BIT), "target clear transition");
    const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    const VkClearColorValue red{{1.f, 0.f, 0.f, 1.f}};
    vk.cmdClearColorImage(cb, handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &red, 1, &range);

    auto again = cache.resolve(desc, error, 7, ScaleMode::Target);
    check(again && again->image == handle && cache.generation() == generation, "repeated target resolve at scale", std::to_string(scale));
    DecodedTic tic;
    tic.header_version = 3;
    tic.tic0 = 8 | (2u << 7);
    tic.gva = desc.address;
    uint32_t layer = 0;
    auto sampled = cache.resolve(tic, layer, error);
    check(sampled && sampled->image == handle && layer == 0, "sampled target alias", error);
    if (extent == 1) {
        check(cache.resolve(desc, error, 7, ScaleMode::Unscaled) == image, "same-size unscaled alias", error);
    }
    auto target = cache.resolve(desc, error, 7, ScaleMode::Target);
    check(target && target->image == handle && cache.generation() == generation, "target after sampling", error);
    check(target->layout.transition(cb, vk.cmdPipelineBarrier, handle, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1,
                                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                    VK_ACCESS_TRANSFER_READ_BIT), "target read transition");
    VkBufferImageCopy copy{};
    copy.bufferOffset = offset;
    copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.imageExtent = {1, 1, 1};
    vk.cmdCopyImageToBuffer(cb, target->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buffer, 1, &copy);
}

void clear_readback(render_test::TestContext& ctx, DeviceMemoryAllocator& allocator, TextureCache& cache) {
    const auto& vk = ctx.vk.loader;
    std::string error;
    VkCommandPoolCreateInfo pool_info{};
    pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool_info.queueFamilyIndex = ctx.queueFamily;
    VkCommandPool pool{};
    check(vk.createCommandPool(ctx.device, &pool_info, nullptr, &pool) == VK_SUCCESS, "command pool");
    VkCommandBufferAllocateInfo allocate{};
    allocate.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocate.commandPool = pool;
    allocate.commandBufferCount = 1;
    VkCommandBuffer cb{};
    check(vk.allocateCommandBuffers(ctx.device, &allocate, &cb) == VK_SUCCESS, "command buffer");
    VkCommandBufferBeginInfo begin{};
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    VkDescriptorImageInfo info{};
    auto image = cache.fallback(FormatKind::Float, VK_IMAGE_VIEW_TYPE_2D, error);
    check(image && vk.beginCommandBuffer(cb, &begin) == VK_SUCCESS, "fallback setup", error);
    check(cache.null_sampled(cb, VK_IMAGE_VIEW_TYPE_2D, false, info, error) &&
              info.imageLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL && info.sampler && info.imageView,
          "null TIC", error);
    check(vk.endCommandBuffer(cb) == VK_SUCCESS && vk.resetCommandPool(ctx.device, pool, 0) == VK_SUCCESS,
          "discarded batch");
    cache.finish_recording(false);
    check(image->layout.state(0, 0)->layout == VK_IMAGE_LAYOUT_UNDEFINED, "fallback layout rolled back");
    check(vk.beginCommandBuffer(cb, &begin) == VK_SUCCESS, "begin");
    VkDescriptorImageInfo cube{}, shadow{};
    check(cache.null_sampled(cb, VK_IMAGE_VIEW_TYPE_CUBE, false, cube, error) && cube.imageView != info.imageView &&
              cube.sampler == info.sampler && cache.null_sampled(cb, VK_IMAGE_VIEW_TYPE_2D, true, shadow, error) &&
              shadow.sampler != info.sampler,
          "cube and shadow fallbacks", error);

    VkBufferCreateInfo buffer_info{};
    buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    buffer_info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    constexpr std::array scales{1.f, 1.25f, 2.f};
    constexpr std::array<uint8_t, 24> zero{};
    constexpr std::array<uint8_t, 4> red{255, 0, 0, 255};
    buffer_info.size = zero.size() + scales.size() * red.size();
    VkBuffer buffer{};
    check(vk.createBuffer(ctx.device, &buffer_info, nullptr, &buffer) == VK_SUCCESS, "readback buffer");
    VkMemoryRequirements req{};
    vk.getBufferMemoryRequirements(ctx.device, buffer, &req);
    VkDeviceMemory memory{};
    check(allocator.allocate_host_dedicated(req, memory, error) &&
              vk.bindBufferMemory(ctx.device, buffer, memory, 0) == VK_SUCCESS,
          "readback allocation", error);
    check(image->layout.transition(cb, vk.cmdPipelineBarrier, image->image, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 6,
                                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   VK_ACCESS_TRANSFER_READ_BIT),
          "readback transition");
    VkBufferImageCopy copy{};
    copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 6};
    copy.imageExtent = {1, 1, 1};
    vk.cmdCopyImageToBuffer(cb, image->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buffer, 1, &copy);
    std::array<TextureCache, scales.size()> targets;
    for (size_t i = 0; i < scales.size(); ++i) {
        targets[i].init(ctx.device, &vk, &allocator, nullptr, scales[i]);
        target_pixel(ctx, targets[i], scales[i], cb, buffer, zero.size() + i * red.size());
    }
    VkMemoryBarrier host{};
    host.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    host.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vk.cmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &host, 0, nullptr, 0,
                          nullptr);
    check(vk.endCommandBuffer(cb) == VK_SUCCESS, "end");
    VkSubmitInfo submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cb;
    check(ctx.vk.queueSubmit(ctx.queue, 1, &submit, VK_NULL_HANDLE) == VK_SUCCESS &&
              ctx.vk.deviceWaitIdle(ctx.device) == VK_SUCCESS,
          "submit fallback initialization");
    cache.finish_recording(true);

    void* mapped = nullptr;
    check(vk.mapMemory(ctx.device, memory, 0, VK_WHOLE_SIZE, 0, &mapped) == VK_SUCCESS, "map readback");
    VkMappedMemoryRange range{};
    range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    range.memory = memory;
    range.size = VK_WHOLE_SIZE;
    check(vk.invalidateMappedMemoryRanges(ctx.device, 1, &range) == VK_SUCCESS, "invalidate readback");
    check(std::memcmp(mapped, zero.data(), zero.size()) == 0, "all six faces cleared to zero");
    const auto* pixels = static_cast<const uint8_t*>(mapped) + zero.size();
    for (size_t i = 0; i < targets.size(); ++i) {
        check(std::memcmp(pixels + i * red.size(), red.data(), red.size()) == 0, "target contents after reuse");
        targets[i].shutdown();
    }
    vk.unmapMemory(ctx.device, memory);
    vk.destroyBuffer(ctx.device, buffer, nullptr);
    allocator.free_host_dedicated(memory);
    vk.destroyCommandPool(ctx.device, pool, nullptr);
}

void scaling(render_test::TestContext& ctx, DeviceMemoryAllocator& allocator, TextureCache& cache) {
    std::string error;
    g_real_create_image = ctx.vk.loader.createImage;
    ctx.vk.loader.createImage = capture_create_image;
    auto desc = surface(0x25);
    desc.width = 32;
    desc.height = 16;
    desc.linear_stride = 128;

    TextureCache scaled_cache;
    scaled_cache.init(ctx.device, &ctx.vk.loader, &allocator, nullptr, 2.0f);
    desc.address = 0x600000;
    auto plain = scaled_cache.resolve(desc, error, 1);
    check(plain && plain->width == 32 && plain->height == 16 && !plain->is_scaled &&
              plain->scaled_width == 32 && plain->scaled_height == 16 && g_captured_extent.width == 32 &&
              g_captured_extent.height == 16,
          "unscaled target extent", error);

    auto target = desc;
    target.address = 0x700000;
    auto scaled = scaled_cache.create_private(target, error, true);
    check(scaled && scaled->width == 32 && scaled->height == 16 && scaled->is_scaled &&
              scaled->scaled_width == 64 && scaled->scaled_height == 32 && g_captured_extent.width == 64 &&
              g_captured_extent.height == 32,
          "scaled target extent", error);

    uint32_t present_width = 0, present_height = 0;
    present_image_extent(*scaled, present_width, present_height);
    check(present_width == 64 && present_height == 32, "scaled present source uses scaled extent", error);
    asagiri_texture_desc display{};
    display.format = 0x25;
    display.width = present_width;
    display.height = present_height;
    display.target = display.depth = display.levels = 1;
    display.address = 0x900000;
    auto lease = create_present_image(scaled_cache, display, error);
    check(lease && lease->width == 64 && lease->height == 32 && !lease->is_scaled &&
              lease->scaled_width == 64 && lease->scaled_height == 32 && g_captured_extent.width == 64 &&
              g_captured_extent.height == 32,
          "present display is not double scaled", error);
    TextureImage scaled_lease;
    scaled_lease.width = 32;
    scaled_lease.height = 16;
    scaled_lease.scaled_width = 64;
    scaled_lease.scaled_height = 32;
    scaled_lease.is_scaled = true;
    present_image_extent(scaled_lease, present_width, present_height);
    check(present_width == 64 && present_height == 32, "scaled lease image uses scaled extent", error);
    TextureImage plain_source;
    plain_source.width = 32;
    plain_source.height = 16;
    plain_source.scaled_width = 64;
    plain_source.scaled_height = 32;
    plain_source.is_scaled = false;
    present_image_extent(plain_source, present_width, present_height);
    check(present_width == 32 && present_height == 16, "unscaled present source uses guest extent", error);

    target.address = 0x800000;
    auto cached = scaled_cache.resolve(target, error, 5, ScaleMode::Target);
    check(cached && cached->is_scaled && cached->width == 32 && cached->height == 16 &&
              cached->scaled_width == 64 && cached->scaled_height == 32 &&
              scaled_cache.resolve(target, error, 5, ScaleMode::Target) == cached &&
              scaled_cache.existing(target, 5) == cached,
          "scaled target cache match", error);

    auto preserve_desc = target;
    preserve_desc.address = 0xA00000;
    auto preserve_scaled = scaled_cache.resolve(preserve_desc, error, 9, ScaleMode::Target);
    check(preserve_scaled && preserve_scaled->is_scaled && preserve_scaled->scaled_width == 64 &&
              preserve_scaled->scaled_height == 32,
          "preserve source scaled image", error);
    const auto preserve_generation = scaled_cache.generation();
    auto preserved = scaled_cache.resolve(preserve_desc, error, 9, ScaleMode::Preserve);
    check(preserved && preserved == preserve_scaled && preserved->is_scaled &&
              scaled_cache.generation() == preserve_generation,
          "preserve reuses scaled image without eviction", error);
    auto preserve_miss = preserve_desc;
    preserve_miss.address = 0xB00000;
    auto preserve_unscaled = scaled_cache.resolve(preserve_miss, error, 9, ScaleMode::Preserve);
    check(preserve_unscaled && !preserve_unscaled->is_scaled && preserve_unscaled->width == 32 &&
              preserve_unscaled->height == 16 && preserve_unscaled->scaled_width == 32 &&
              preserve_unscaled->scaled_height == 16,
          "preserve miss creates unscaled", error);

    auto or_desc = preserve_desc;
    or_desc.address = 0xC00000;
    auto or_scaled = scaled_cache.resolve(or_desc, error, 9, ScaleMode::PreserveOrTarget);
    check(or_scaled && or_scaled->is_scaled && or_scaled->scaled_width == 64 && or_scaled->scaled_height == 32,
          "preserve-or-target uncompressed miss is scaled", error);
    check(scaled_cache.resolve(or_desc, error, 9, ScaleMode::PreserveOrTarget) == or_scaled,
          "preserve-or-target reuses scaled image", error);
    check(scaled_cache.resolve(preserve_miss, error, 9, ScaleMode::PreserveOrTarget) == preserve_unscaled,
          "preserve-or-target reuses unscaled image", error);
    auto compressed_desc = target;
    compressed_desc.address = 0xD00000;
    compressed_desc.format = 0x4d;
    compressed_desc.linear_stride = 0;
    compressed_desc.layer_stride = 0;
    compressed_desc.storage_size = 0;
    auto compressed_or = scaled_cache.resolve(compressed_desc, error, 9, ScaleMode::PreserveOrTarget);
    check(compressed_or && !compressed_or->is_scaled && compressed_or->width == 32 && compressed_or->height == 16 &&
              compressed_or->scaled_width == 32 && compressed_or->scaled_height == 16,
          "preserve-or-target compressed miss is unscaled", error);

    auto same = cache.resolve(target, error, 6, ScaleMode::Target);
    check(same && !same->is_scaled && same->width == 32 && same->height == 16 && same->scaled_width == 32 &&
              same->scaled_height == 16 && g_captured_extent.width == 32 && g_captured_extent.height == 16,
          "unit render scale is a no-op", error);

    scaled_cache.shutdown();
    ctx.vk.loader.createImage = g_real_create_image;
}

void same_aspect_ratios() {
    check(asagiri_res::same_aspect(1920, 1080, 1280, 720), "matching 16:9 aspect");
    check(!asagiri_res::same_aspect(1920, 1080, 1024, 1024), "non-matching aspect");
    check(!asagiri_res::same_aspect(0, 1080, 1280, 720) && !asagiri_res::same_aspect(1920, 0, 1280, 720) &&
              !asagiri_res::same_aspect(1920, 1080, 0, 720) && !asagiri_res::same_aspect(1920, 1080, 1280, 0) &&
              !asagiri_res::same_aspect(0, 0, 0, 0),
          "zero dimensions never match");
}

void gpu_checks(render_test::TestContext& ctx) {
    std::string error;
    PFN_vkGetPhysicalDeviceMemoryProperties properties{};
    check(render_test::loadInstanceProc(ctx.vk.getInstanceProcAddr, ctx.instance, "vkGetPhysicalDeviceMemoryProperties",
                                        properties, error),
          "load memory properties", error);
    VkPhysicalDeviceMemoryProperties props{};
    properties(ctx.physicalDevice, &props);
    uint32_t host = 0;
    while (host < props.memoryTypeCount && !(props.memoryTypes[host].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
        ++host;
    }
    check(host < props.memoryTypeCount, "host memory type");
    DeviceMemoryAllocator allocator;
    allocator.init(ctx.device, &ctx.vk.loader, host, props.memoryTypes[host].propertyFlags &
                                                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    TextureCache cache;
    cache.init(ctx.device, &ctx.vk.loader, &allocator);
    images(cache);
    upload_reuse(cache);
    scaling(ctx, allocator, cache);
    clear_readback(ctx, allocator, cache);
    cache.shutdown();
}

} // namespace

int main() {
    formats();
    descriptors();
    block_layouts();
    same_aspect_ratios();
    std::string error;
    render_test::TestContext ctx;
    check(render_test::createTestContext(ctx, error), "Vulkan startup", error);
    gpu_checks(ctx);
    render_test::destroyTestContext(ctx);
}
