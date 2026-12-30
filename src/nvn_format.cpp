// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors

#include "nvn_format.h"

namespace asagiri_tex {
namespace {

using Kind = FormatKind;

constexpr FormatInfo color(VkFormat format, uint8_t bytes, Kind kind = Kind::Unorm,
                           VkFormat twin = VK_FORMAT_UNDEFINED) {
    return {format, twin, VK_IMAGE_ASPECT_COLOR_BIT, kind, bytes};
}

constexpr FormatInfo bc(VkFormat format, uint8_t bytes, Kind kind, VkFormat twin = VK_FORMAT_UNDEFINED) {
    return {format, twin, VK_IMAGE_ASPECT_COLOR_BIT, kind, bytes, 4, 4};
}

constexpr FormatInfo depth(VkFormat format, uint8_t bytes, Kind kind = Kind::Depth) {
    VkImageAspectFlags aspect = 0;
    if (kind != Kind::Stencil) { aspect |= VK_IMAGE_ASPECT_DEPTH_BIT; }
    if (kind != Kind::Depth) { aspect |= VK_IMAGE_ASPECT_STENCIL_BIT; }
    return {format, VK_FORMAT_UNDEFINED, aspect, kind, bytes};
}

struct Footprint {
    uint8_t tic;
    uint8_t width;
    uint8_t height;
};

// In NVN order. The corresponding Maxwell codes are sparse.
constexpr Footprint kAstc[] = {
    {0x40, 4, 4}, {0x50, 5, 4}, {0x41, 5, 5},   {0x51, 6, 5},    {0x42, 6, 6},   {0x55, 8, 5},   {0x52, 8, 6},
    {0x44, 8, 8}, {0x56, 10, 5}, {0x57, 10, 6}, {0x53, 10, 8}, {0x45, 10, 10}, {0x54, 12, 10}, {0x46, 12, 12},
};

FormatInfo block_conversion(bool srgb, uint8_t bytes, uint8_t w, uint8_t h, bool astc) {
    auto info = srgb ? color(VK_FORMAT_R8G8B8A8_SRGB, bytes, Kind::Srgb, VK_FORMAT_R8G8B8A8_UNORM)
                     : color(VK_FORMAT_R8G8B8A8_UNORM, bytes, Kind::Unorm, VK_FORMAT_R8G8B8A8_SRGB);
    info.block_w = w;
    info.block_h = h;
    info.is_astc = astc;
    info.is_etc = !astc;
    return info;
}

} // namespace

FormatInfo map_nvn_format(uint32_t f, bool d24s8_ok) {
    if (f >= 0x6d && f <= 0x78) {
        auto info = map_nvn_format(f - 0x6d + 0x25, d24s8_ok);
        info.is_rgbx = true;
        return info;
    }
    if (f >= 0x79 && f <= 0x94) {
        const auto& fp = kAstc[(f - 0x79) % 14];
        return block_conversion(f >= 0x87, 16, fp.width, fp.height, true);
    }
    if (f >= 0x9d && f <= 0xa0) { return block_conversion(f >= 0x9f, (f & 1) ? 8 : 16, 4, 4, false); }
    if (f >= 0x22 && f <= 0x24) {
        auto info = map_nvn_format(f + 12, d24s8_ok);
        info.bytes_per_block = 12;
        info.expand_rgb32 = true;
        return info;
    }
    if (f >= 0x95 && f <= 0x9c) {
        static constexpr VkFormat formats[] = {
            VK_FORMAT_B5G6R5_UNORM_PACK16, VK_FORMAT_B5G5R5A1_UNORM_PACK16,
            VK_FORMAT_B5G5R5A1_UNORM_PACK16, VK_FORMAT_A1R5G5B5_UNORM_PACK16,
        };
        auto info = f <= 0x98 ? color(formats[f - 0x95], 2)
                  : f <= 0x9a ? color(VK_FORMAT_B8G8R8A8_UNORM, 4, Kind::Unorm, VK_FORMAT_B8G8R8A8_SRGB)
                              : color(VK_FORMAT_B8G8R8A8_SRGB, 4, Kind::Srgb, VK_FORMAT_B8G8R8A8_UNORM);
        info.is_bgra = f != 0x98;
        info.is_rgbx = f == 0x96 || f == 0x99 || f == 0x9b;
        return info;
    }
    if (f == 0x37 || f == 0x3a) {
        auto info = f == 0x37 ? map_nvn_format(0x38, d24s8_ok) : color(VK_FORMAT_A1R5G5B5_UNORM_PACK16, 2);
        info.is_rgbx = true;
        return info;
    }
    switch (f) {
        case 0x01: return color(VK_FORMAT_R8_UNORM, 1);
        case 0x02: return color(VK_FORMAT_R8_SNORM, 1, Kind::Snorm);
        case 0x03: return color(VK_FORMAT_R8_UINT, 1, Kind::Uint);
        case 0x04: return color(VK_FORMAT_R8_SINT, 1, Kind::Sint);
        case 0x05: return color(VK_FORMAT_R16_SFLOAT, 2, Kind::Float);
        case 0x06: return color(VK_FORMAT_R16_UNORM, 2);
        case 0x07: return color(VK_FORMAT_R16_SNORM, 2, Kind::Snorm);
        case 0x08: return color(VK_FORMAT_R16_UINT, 2, Kind::Uint);
        case 0x09: return color(VK_FORMAT_R16_SINT, 2, Kind::Sint);
        case 0x0a: return color(VK_FORMAT_R32_SFLOAT, 4, Kind::Float);
        case 0x0b: return color(VK_FORMAT_R32_UINT, 4, Kind::Uint);
        case 0x0c: return color(VK_FORMAT_R32_SINT, 4, Kind::Sint);
        case 0x0d: return color(VK_FORMAT_R8G8_UNORM, 2);
        case 0x0e: return color(VK_FORMAT_R8G8_SNORM, 2, Kind::Snorm);
        case 0x0f: return color(VK_FORMAT_R8G8_UINT, 2, Kind::Uint);
        case 0x10: return color(VK_FORMAT_R8G8_SINT, 2, Kind::Sint);
        case 0x11: return color(VK_FORMAT_R16G16_SFLOAT, 4, Kind::Float);
        case 0x12: return color(VK_FORMAT_R16G16_UNORM, 4);
        case 0x13: return color(VK_FORMAT_R16G16_SNORM, 4, Kind::Snorm);
        case 0x14: return color(VK_FORMAT_R16G16_UINT, 4, Kind::Uint);
        case 0x15: return color(VK_FORMAT_R16G16_SINT, 4, Kind::Sint);
        case 0x16: return color(VK_FORMAT_R32G32_SFLOAT, 8, Kind::Float);
        case 0x17: return color(VK_FORMAT_R32G32_UINT, 8, Kind::Uint);
        case 0x18: return color(VK_FORMAT_R32G32_SINT, 8, Kind::Sint);
        case 0x25: return color(VK_FORMAT_R8G8B8A8_UNORM, 4, Kind::Unorm, VK_FORMAT_R8G8B8A8_SRGB);
        case 0x26: return color(VK_FORMAT_R8G8B8A8_SNORM, 4, Kind::Snorm);
        case 0x27: return color(VK_FORMAT_R8G8B8A8_UINT, 4, Kind::Uint);
        case 0x28: return color(VK_FORMAT_R8G8B8A8_SINT, 4, Kind::Sint);
        case 0x29: return color(VK_FORMAT_R16G16B16A16_SFLOAT, 8, Kind::Float);
        case 0x2a: return color(VK_FORMAT_R16G16B16A16_UNORM, 8);
        case 0x2b: return color(VK_FORMAT_R16G16B16A16_SNORM, 8, Kind::Snorm);
        case 0x2c: return color(VK_FORMAT_R16G16B16A16_UINT, 8, Kind::Uint);
        case 0x2d: return color(VK_FORMAT_R16G16B16A16_SINT, 8, Kind::Sint);
        case 0x2e: return color(VK_FORMAT_R32G32B32A32_SFLOAT, 16, Kind::Float);
        case 0x2f: return color(VK_FORMAT_R32G32B32A32_UINT, 16, Kind::Uint);
        case 0x30: return color(VK_FORMAT_R32G32B32A32_SINT, 16, Kind::Sint);
        case 0x31: return depth(VK_FORMAT_S8_UINT, 1, Kind::Stencil);
        case 0x32: return depth(VK_FORMAT_D16_UNORM, 2);
        case 0x34: return depth(VK_FORMAT_D32_SFLOAT, 4);
        case 0x33:
        case 0x35:
            return depth(d24s8_ok ? VK_FORMAT_D24_UNORM_S8_UINT : VK_FORMAT_D32_SFLOAT_S8_UINT, 4,
                         Kind::DepthStencil);
        case 0x36: return depth(VK_FORMAT_D32_SFLOAT_S8_UINT, 8, Kind::DepthStencil);
        case 0x38: return color(VK_FORMAT_R8G8B8A8_SRGB, 4, Kind::Srgb, VK_FORMAT_R8G8B8A8_UNORM);
        case 0x39: return color(VK_FORMAT_R4G4B4A4_UNORM_PACK16, 2);
        case 0x3b: return color(VK_FORMAT_R5G5B5A1_UNORM_PACK16, 2);
        case 0x3c: return color(VK_FORMAT_R5G6B5_UNORM_PACK16, 2);
        case 0x3d: return color(VK_FORMAT_A2B10G10R10_UNORM_PACK32, 4);
        case 0x3e: return color(VK_FORMAT_A2B10G10R10_UINT_PACK32, 4, Kind::Uint);
        case 0x3f: return color(VK_FORMAT_B10G11R11_UFLOAT_PACK32, 4, Kind::Float);
        case 0x40: return color(VK_FORMAT_E5B9G9R9_UFLOAT_PACK32, 4, Kind::Float);
        case 0x41: return bc(VK_FORMAT_BC1_RGB_UNORM_BLOCK, 8, Kind::Unorm, VK_FORMAT_BC1_RGB_SRGB_BLOCK);
        case 0x42: return bc(VK_FORMAT_BC1_RGBA_UNORM_BLOCK, 8, Kind::Unorm, VK_FORMAT_BC1_RGBA_SRGB_BLOCK);
        case 0x43: return bc(VK_FORMAT_BC2_UNORM_BLOCK, 16, Kind::Unorm, VK_FORMAT_BC2_SRGB_BLOCK);
        case 0x44: return bc(VK_FORMAT_BC3_UNORM_BLOCK, 16, Kind::Unorm, VK_FORMAT_BC3_SRGB_BLOCK);
        case 0x45: return bc(VK_FORMAT_BC1_RGB_SRGB_BLOCK, 8, Kind::Srgb, VK_FORMAT_BC1_RGB_UNORM_BLOCK);
        case 0x46: return bc(VK_FORMAT_BC1_RGBA_SRGB_BLOCK, 8, Kind::Srgb, VK_FORMAT_BC1_RGBA_UNORM_BLOCK);
        case 0x47: return bc(VK_FORMAT_BC2_SRGB_BLOCK, 16, Kind::Srgb, VK_FORMAT_BC2_UNORM_BLOCK);
        case 0x48: return bc(VK_FORMAT_BC3_SRGB_BLOCK, 16, Kind::Srgb, VK_FORMAT_BC3_UNORM_BLOCK);
        case 0x49: return bc(VK_FORMAT_BC4_UNORM_BLOCK, 8, Kind::Unorm);
        case 0x4a: return bc(VK_FORMAT_BC4_SNORM_BLOCK, 8, Kind::Snorm);
        case 0x4b: return bc(VK_FORMAT_BC5_UNORM_BLOCK, 16, Kind::Unorm);
        case 0x4c: return bc(VK_FORMAT_BC5_SNORM_BLOCK, 16, Kind::Snorm);
        case 0x4d: return bc(VK_FORMAT_BC7_UNORM_BLOCK, 16, Kind::Unorm, VK_FORMAT_BC7_SRGB_BLOCK);
        case 0x4e: return bc(VK_FORMAT_BC7_SRGB_BLOCK, 16, Kind::Srgb, VK_FORMAT_BC7_UNORM_BLOCK);
        case 0x4f: return bc(VK_FORMAT_BC6H_SFLOAT_BLOCK, 16, Kind::Float);
        case 0x50: return bc(VK_FORMAT_BC6H_UFLOAT_BLOCK, 16, Kind::Float);
        default: return {};
    }
}

FormatInfo map_tic_format(uint32_t tic0, bool srgb, bool d24s8_ok) {
    const uint32_t f = tic0 & 0x7f;
    const uint32_t ct = (tic0 >> 7) & 7;
    const auto nvn = [d24s8_ok](uint32_t code) { return map_nvn_format(code, d24s8_ok); };
    // The 8- and 16-bit families share the same normalized/integer order. Only 16-bit includes float.
    const auto channel = [ct, nvn](uint32_t base, bool half = false) {
        if (half && ct == 7) { return nvn(base - 1); }
        return nvn(base + (ct == 1 ? 1 : ct == 4 ? 2 : ct == 3 ? 3 : 0));
    };
    const auto wide = [ct, nvn](uint32_t base) { return nvn(base + (ct == 7 ? 0 : ct == 4 ? 1 : 2)); };
    switch (f) {
        case 0x01: return wide(0x2e);
        case 0x02: return wide(0x22);
        case 0x03: return channel(0x2a, true);
        case 0x04: return wide(0x16);
        case 0x06:
        case 0x0a:
        case 0x0b: {
            auto info = block_conversion(srgb, f == 0x0b ? 16 : 8, 4, 4, false);
            info.etc_punchthrough = f == 0x0a;
            return info;
        }
        case 0x07:
        case 0x08: return srgb && (ct == 2 || ct == 0) ? nvn(0x38) : channel(0x25);
        case 0x09: return nvn(ct == 4 ? 0x3e : 0x3d);
        case 0x0c: return channel(0x12, true);
        case 0x0d:
        case 0x0e:
        case 0x29:
        case 0x2a:
        case 0x2b: {
            auto info = nvn(0x35);
            info.stencil_first = f == 0x0e || f == 0x29;
            return info;
        }
        case 0x0f: return wide(0x0a);
        case 0x10: return nvn(0x4f);
        case 0x11: return nvn(0x50);
        case 0x12:
        case 0x13:
        case 0x14:
        case 0x15: return nvn(0x39 + f - 0x12);
        case 0x17: return nvn(srgb ? 0x4e : 0x4d);
        case 0x18: return channel(0x0d);
        case 0x1b: return channel(0x06, true);
        case 0x1c:
        case 0x1d: return channel(0x01);
        case 0x20: return nvn(0x40);
        case 0x21: return nvn(0x3f);
        case 0x24:
        case 0x25:
        case 0x26: return nvn((srgb ? 0x46 : 0x42) + f - 0x24);
        case 0x27: return nvn(ct == 1 ? 0x4a : 0x49);
        case 0x28: return nvn(ct == 1 ? 0x4c : 0x4b);
        case 0x2f: return nvn(0x34);
        case 0x30: return nvn(0x36);
        case 0x3a: return nvn(0x32);
    }
    for (const auto& fp : kAstc) {
        if (fp.tic == f) { return block_conversion(srgb, 16, fp.width, fp.height, true); }
    }
    return {};
}

} // namespace asagiri_tex
