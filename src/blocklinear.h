// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#pragma once

#include <algorithm>
#include <cstdint>

namespace asagiri_bl {

inline constexpr uint32_t kGobSizeX = 64u;
inline constexpr uint32_t kGobSizeY = 8u;
inline constexpr uint32_t kGobSize = 512u;
inline constexpr uint32_t kGobShiftX = 6u;
inline constexpr uint32_t kGobShiftY = 3u;
inline constexpr uint32_t kGobShift = 9u;

inline uint32_t ceil_div(uint32_t n, uint32_t d) { return d ? n / d + (n % d != 0) : 0; }
inline uint64_t align_up_u64(uint64_t v, uint64_t a) {
    if (!a) { return v; }
    const uint64_t padding = (a - v % a) % a;
    return padding > UINT64_MAX - v ? 0 : v + padding;
}

// Byte offset within a 64x8 GOB for byte column x and block row y.
// The low four bits stay linear, so each aligned 16-byte run is contiguous.
inline uint32_t gob_x_offset(uint32_t x) {
    return ((x & 32u) << 3) | ((x & 16u) << 1) | (x & 15u);
}

inline uint32_t gob_y_offset(uint32_t y) {
    return (((y & 7u) >> 1) << 6) | ((y & 1u) << 4);
}

struct LevelLayout {
    uint64_t offset = 0;         // Byte offset within one array layer
    uint64_t size = 0;           // Byte size of this level
    uint32_t width = 1;          // Mip width in texels
    uint32_t height = 1;         // Mip height in texels
    uint32_t depth = 1;          // Mip depth (3D slices) or 1 for 2D/array
    uint32_t row_bytes = 0;      // Tight pitch-linear row width in bytes (ceil_div(w, bw) * bpp)
    uint32_t block_rows = 0;     // ceil_div(h, bh)
    uint32_t gobs_x = 1;         // GOBs per row
    uint8_t bh = 0;              // Shrunk log2(block_height_in_gobs)
    uint8_t bd = 0;              // Shrunk log2(block_depth_in_slices)
};


// Invalid dimensions or overflow return a zero-sized layout and stride.
LevelLayout compute_level_layout(uint32_t w, uint32_t h, uint32_t d, uint32_t bw, uint32_t bh_px, uint32_t bpp,
                                 uint8_t tile_y, uint8_t tile_z, bool is_3d, uint32_t target_level);
uint64_t compute_layer_stride(uint32_t w, uint32_t h, uint32_t d, uint32_t levels, uint32_t bw, uint32_t bh_px,
                              uint32_t bpp, uint8_t tile_y, uint8_t tile_z, bool is_3d);

// Pointers start at the requested mip. The tight buffer must contain row_bytes * block_rows * depth bytes.
void untile_level(const uint8_t* src, uint64_t src_size, uint8_t* dst, const LevelLayout& lv);
void retile_level(const uint8_t* src, uint8_t* dst, uint64_t dst_size, const LevelLayout& lv);

} // namespace asagiri_bl
