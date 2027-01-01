// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#pragma once

#include "nvn_format.h"

#include <compare>
#include <cstdint>

namespace asagiri_tex {

struct DecodedTic {
    uint64_t gva = 0;
    uint32_t header_version = 0; // 0=buffer, 2=pitch linear, 3/4=block linear
    uint32_t tic0 = 0;
    uint32_t width = 1;
    uint32_t height = 1;
    uint32_t depth = 1;          // Layer count for arrays, 6*layers for cube_array, depth for 3D
    uint32_t tex_type = 1;       // 0=1D,1=2D,2=3D,3=CUBE,4=1D_ARR,5=2D_ARR,6=BUF,7=2D_NOMIP,8=CUBE_ARR
    uint32_t levels = 1;
    uint32_t base_level = 0;
    uint32_t max_level = 0;
    uint32_t pitch = 0;          // Valid when header_version == 2
    uint8_t tile_y = 0;
    uint8_t tile_z = 0;
    bool srgb = false;
    bool reads_stencil = false;
    uint8_t swizzle[4] = {};     // Raw 3-bit codes from tic[0] bits 19..30
};

struct SamplerKey {
    uint8_t wrap_u = 0;
    uint8_t wrap_v = 0;
    uint8_t wrap_w = 0;
    uint8_t mag_filter = 0;     // 0=NEAREST, 1=LINEAR
    uint8_t min_filter = 0;     // 0=NEAREST, 1=LINEAR
    uint8_t mip_mode = 0;       // 0=NEAREST, 1=LINEAR
    uint8_t compare_enable = 0;
    uint8_t compare_op = 0;
    uint8_t max_aniso = 1;      // 1,2,4,6,8,10,12,16
    uint8_t reduction = 0;      // 0=AVG, 1=MIN, 2=MAX
    uint8_t border_color = 0;   // VkBorderColor enum value
    uint8_t unnormalized = 0;
    int16_t lod_bias_fixed = 0; // signed 13-bit 4.8 fixed point
    uint16_t min_lod_fixed = 0; // unsigned 12-bit 4.8 fixed point
    uint16_t max_lod_fixed = 0; // unsigned 12-bit 4.8 fixed point

    auto operator<=>(const SamplerKey&) const = default;
};

DecodedTic decode_tic(const uint32_t tic[8]);
SamplerKey decode_tsc(const uint32_t tsc[8], FormatKind kind, bool shadow = false);
inline bool srgb_convert(const uint32_t tsc[8]) { return (tsc[0] & (1u << 13)) != 0; }
VkFormat sampled_format(const FormatInfo& format, bool srgb);
VkComponentMapping tic_swizzle(const DecodedTic& tic, const FormatInfo& format);
VkComponentMapping nvn_swizzle(const uint32_t swizzle[4], const FormatInfo& format);
VkImageViewType tic_view_type(uint32_t tex_type);
VkImageViewType nvn_view_type(uint32_t target);

} // namespace asagiri_tex
