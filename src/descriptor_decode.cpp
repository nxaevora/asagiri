// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors

#include "descriptor_decode.h"

#include <algorithm>
#include <bit>

namespace asagiri_tex {

DecodedTic decode_tic(const uint32_t tic[8]) {
    DecodedTic d;
    d.tic0 = tic[0];
    d.gva = (uint64_t(tic[2] & 0xffff) << 32) | tic[1];
    d.header_version = (tic[2] >> 21) & 7;
    d.tex_type = (tic[4] >> 23) & 15;
    d.srgb = (tic[4] & (1u << 22)) != 0;
    d.reads_stencil = tic_reads_stencil(d.tic0);
    for (unsigned i = 0; i < 4; ++i) { d.swizzle[i] = (tic[0] >> (19 + i * 3)) & 7; }
    d.width = (tic[4] & 0xffff) + 1;
    if (d.header_version == 0 && d.tex_type == 6) {
        d.width += (tic[3] & 0xffff) << 16;
        return d;
    }
    if (d.tex_type != 0 && d.tex_type != 4) { d.height = (tic[5] & 0xffff) + 1; }
    d.depth = ((tic[5] >> 16) & 0x3fff) + 1;
    if (d.tex_type == 3) { d.depth = 6; }
    if (d.tex_type == 8) { d.depth *= 6; }
    if (d.header_version == 2) {
        d.pitch = (tic[3] & 0xffff) << 5;
    } else if (d.header_version == 3 || d.header_version == 4) {
        d.tile_y = (tic[3] >> 3) & 7;
        d.tile_z = (tic[3] >> 6) & 7;
        if (d.tex_type != 7) {
            d.levels = (tic[3] >> 28) + 1;
            d.base_level = tic[7] & 15;
            d.max_level = (tic[7] >> 4) & 15;
        }
    }
    return d;
}

SamplerKey decode_tsc(const uint32_t tsc[8], FormatKind kind, bool shadow) {
    constexpr uint8_t wrap[] = {
        VK_SAMPLER_ADDRESS_MODE_REPEAT, VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT,
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT,
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER, VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT,
    };
    constexpr uint8_t aniso[] = {1, 2, 4, 6, 8, 10, 12, 16};
    SamplerKey k;
    k.wrap_u = wrap[tsc[0] & 7];
    k.wrap_v = wrap[(tsc[0] >> 3) & 7];
    k.wrap_w = wrap[(tsc[0] >> 6) & 7];
    k.compare_enable = shadow || ((tsc[0] >> 9) & 1);
    k.compare_op = (tsc[0] >> 10) & 7;
    const auto mip = (tsc[1] >> 6) & 3;
    const auto bias = static_cast<int>((tsc[1] >> 12) & 0x1fff);
    k.lod_bias_fixed = static_cast<int16_t>(bias >= 0x1000 ? bias - 0x2000 : bias);
    k.min_lod_fixed = tsc[2] & 0xfff;
    k.max_lod_fixed = mip <= 1 ? k.min_lod_fixed + 64 : std::max<uint32_t>(k.min_lod_fixed, (tsc[2] >> 12) & 0xfff);
    const auto reduction = (tsc[1] >> 10) & 3;
    if (reduction < 3 && !k.compare_enable) { k.reduction = reduction; }

    if (kind == FormatKind::Uint || kind == FormatKind::Sint || kind == FormatKind::Stencil) {
        if (tsc[4] | tsc[5] | tsc[6]) {
            k.border_color = VK_BORDER_COLOR_INT_OPAQUE_WHITE;
        } else {
            k.border_color = tsc[7] ? VK_BORDER_COLOR_INT_OPAQUE_BLACK : VK_BORDER_COLOR_INT_TRANSPARENT_BLACK;
        }
    } else {
        k.max_aniso = aniso[(tsc[0] >> 20) & 7];
        k.mag_filter = (tsc[1] & 3) == 2;
        k.min_filter = ((tsc[1] >> 4) & 3) == 2;
        k.mip_mode = mip == 3;
        if (std::bit_cast<float>(tsc[7]) < 0.5f) {
            k.border_color = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
        } else {
            const float rgb = std::bit_cast<float>(tsc[4]) + std::bit_cast<float>(tsc[5]) + std::bit_cast<float>(tsc[6]);
            k.border_color = rgb < 1.5f ? VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK : VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
        }
    }
    return k;
}

VkFormat sampled_format(const FormatInfo& format, bool srgb) {
    if (format.srgb_twin == VK_FORMAT_UNDEFINED || srgb == (format.kind == FormatKind::Srgb)) {
        return format.vk_format;
    }
    return format.srgb_twin;
}

namespace {

template <typename Code>
VkComponentMapping swizzle(const Code* codes, const FormatInfo& format, bool tic) {
    using S = VkComponentSwizzle;
    if (format.aspect != VK_IMAGE_ASPECT_COLOR_BIT) {
        return {VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_ONE};
    }
    const auto component = [&](Code code) {
        constexpr S lut[] = {VK_COMPONENT_SWIZZLE_ZERO, VK_COMPONENT_SWIZZLE_ZERO, VK_COMPONENT_SWIZZLE_R,
                             VK_COMPONENT_SWIZZLE_G, VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_A,
                             VK_COMPONENT_SWIZZLE_ONE, VK_COMPONENT_SWIZZLE_ONE};
        S channel = !tic && code == 1 ? VK_COMPONENT_SWIZZLE_ONE : lut[code & 7];
        if (tic && format.is_bgra) {
            if (channel == VK_COMPONENT_SWIZZLE_R) { return VK_COMPONENT_SWIZZLE_B; }
            if (channel == VK_COMPONENT_SWIZZLE_B) { return VK_COMPONENT_SWIZZLE_R; }
        }
        return format.is_rgbx && channel == VK_COMPONENT_SWIZZLE_A ? VK_COMPONENT_SWIZZLE_ONE : channel;
    };
    return {component(codes[0]), component(codes[1]), component(codes[2]), component(codes[3])};
}

} // namespace

VkComponentMapping tic_swizzle(const DecodedTic& tic, const FormatInfo& format) {
    return swizzle(tic.swizzle, format, true);
}

VkComponentMapping nvn_swizzle(const uint32_t codes[4], const FormatInfo& format) {
    return swizzle(codes, format, false);
}

VkImageViewType tic_view_type(uint32_t tex_type) {
    switch (tex_type) {
        case 0: return VK_IMAGE_VIEW_TYPE_1D;
        case 1:
        case 7: return VK_IMAGE_VIEW_TYPE_2D;
        case 2: return VK_IMAGE_VIEW_TYPE_3D;
        case 3: return VK_IMAGE_VIEW_TYPE_CUBE;
        case 4: return VK_IMAGE_VIEW_TYPE_1D_ARRAY;
        case 5: return VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        case 8: return VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
        default: return VK_IMAGE_VIEW_TYPE_MAX_ENUM;
    }
}

VkImageViewType nvn_view_type(uint32_t target) {
    switch (target) {
        case 0: return VK_IMAGE_VIEW_TYPE_1D;
        case 1:
        case 5:
        case 7: return VK_IMAGE_VIEW_TYPE_2D;
        case 2: return VK_IMAGE_VIEW_TYPE_3D;
        case 3: return VK_IMAGE_VIEW_TYPE_1D_ARRAY;
        case 4:
        case 6: return VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        case 8: return VK_IMAGE_VIEW_TYPE_CUBE;
        case 9: return VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
        default: return VK_IMAGE_VIEW_TYPE_MAX_ENUM;
    }
}

} // namespace asagiri_tex
