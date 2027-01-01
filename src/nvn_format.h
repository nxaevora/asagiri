// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>

namespace asagiri_tex {

enum class FormatKind : uint8_t {
    Unorm = 0,
    Snorm,
    Uint,
    Sint,
    Float,
    Srgb,
    Depth,
    Stencil,
    DepthStencil,
};

struct FormatInfo {
    VkFormat vk_format = VK_FORMAT_UNDEFINED;
    VkFormat srgb_twin = VK_FORMAT_UNDEFINED; // Linear <-> sRGB counterpart for MUTABLE_FORMAT
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    FormatKind kind = FormatKind::Unorm;
    uint8_t bytes_per_block = 0; // Guest bytes per texel or compressed block
    uint8_t block_w = 1;
    uint8_t block_h = 1;
    bool is_bgra = false;        // True for BGR/BGRA formats (swizzle R/B swap when TIC-sampled)
    bool is_rgbx = false;        // True for RGBX/BGRX (alpha forced to ONE)
    bool expand_rgb32 = false;   // True for 96-bit RGB32* -> expand to 128-bit RGBA32* on upload
    bool is_astc = false;        // True for ASTC (CPU decode to RGBA8_{UNORM,SRGB} when native ASTC unavailable)
    bool is_etc = false;         // True for ETC1/ETC2 (CPU decode to RGBA8_{UNORM,SRGB} on desktop GPUs)
    bool etc_punchthrough = false;
    bool stencil_first = false;
};

// Maps NVNformat (0x01..0xA0) to FormatInfo. d24s8_ok=false maps D24/D24S8 to D32F_S8.
FormatInfo map_nvn_format(uint32_t nvn_format, bool d24s8_ok);

// Maps Maxwell TIC word 0 (format = tic[0] & 0x7F, comp_type = (tic[0] >> 7) & 7, srgb = (tic[4] >> 22) & 1).
FormatInfo map_tic_format(uint32_t tic0, bool srgb, bool d24s8_ok);

// True when a TIC reads the stencil channel of a D24S8/S8D24 texture (format.c:220-223).
inline bool tic_reads_stencil(uint32_t tic0) {
    const uint32_t f = tic0 & 0x7Fu;
    const uint32_t x = (tic0 >> 19) & 7u;
    return (f == 0x0Du && x == 3u) || (f == 0x0Eu && x == 2u);
}

} // namespace asagiri_tex
