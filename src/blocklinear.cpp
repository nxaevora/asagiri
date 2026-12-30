// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors

#include "blocklinear.h"

#include <cstring>

namespace asagiri_bl {
namespace {

uint8_t shrink_exp(uint8_t exponent, uint32_t units) {
    while (exponent && units <= (1u << (exponent - 1))) { --exponent; }
    return exponent;
}

uint64_t tiled_size(const LevelLayout& lv) {
    if (lv.bh > 7 || lv.bd > 7 || !lv.depth || !lv.block_rows || !lv.row_bytes ||
        lv.gobs_x < ceil_div(lv.row_bytes, kGobSizeX)) {
        return 0;
    }
    const uint64_t columns = uint64_t(lv.gobs_x) << (kGobShift + lv.bh + lv.bd);
    const uint64_t rows = ceil_div(lv.block_rows, kGobSizeY << lv.bh);
    const uint64_t slices = ceil_div(lv.depth, 1u << lv.bd);
    if (columns > UINT64_MAX / rows / slices) { return 0; }
    return columns * rows * slices;
}

template <bool Untile>
void transfer(const uint8_t* src, uint8_t* dst, uint64_t tiled_bytes, const LevelLayout& lv) {
    const uint64_t size = tiled_size(lv);
    if (!src || !dst || !size || size > SIZE_MAX) { return; }
    const uint32_t shift = kGobShift + lv.bh + lv.bd;
    const uint32_t blocks_y = ceil_div(lv.block_rows, kGobSizeY << lv.bh);
    uint64_t linear = 0;
    for (uint32_t z = 0; z < lv.depth; ++z) {
        const uint64_t slice = uint64_t(z >> lv.bd) * blocks_y;
        const uint64_t slice_gob = uint64_t(z & ((1u << lv.bd) - 1)) << lv.bh;
        for (uint32_t y = 0; y < lv.block_rows; ++y) {
            const uint32_t gy = y >> kGobShiftY;
            const uint64_t slab = ((slice + (gy >> lv.bh)) * lv.gobs_x) << shift;
            const uint64_t gob = slice_gob + (gy & ((1u << lv.bh) - 1));
            const uint64_t row = slab + (gob << kGobShift) + gob_y_offset(y);
            for (uint64_t x = 0; x < lv.row_bytes; x += 16) {
                const uint64_t offset = row + ((x >> kGobShiftX) << shift) + gob_x_offset(static_cast<uint32_t>(x));
                const size_t bytes = std::min<uint64_t>(16, lv.row_bytes - x);
                if (offset <= tiled_bytes && bytes <= tiled_bytes - offset) {
                    if constexpr (Untile) {
                        std::memcpy(dst + linear, src + offset, bytes);
                    } else {
                        std::memcpy(dst + offset, src + linear, bytes);
                    }
                } else if constexpr (Untile) {
                    std::memset(dst + linear, 0, bytes);
                }
                linear += bytes;
            }
        }
    }
}

} // namespace

LevelLayout compute_level_layout(uint32_t w, uint32_t h, uint32_t d, uint32_t bw, uint32_t bh_px, uint32_t bpp,
                                 uint8_t tile_y, uint8_t tile_z, bool is_3d, uint32_t target_level) {
    if (!w || !h || (is_3d && !d) || !bw || !bh_px || !bpp || tile_y > 7 || tile_z > 7 || target_level >= 32) {
        return {};
    }
    LevelLayout lv;
    for (uint32_t i = 0; i <= target_level; ++i) {
        lv.offset += lv.size;
        lv.width = std::max(1u, w >> i);
        lv.height = std::max(1u, h >> i);
        lv.depth = is_3d ? std::max(1u, d >> i) : 1;
        const uint32_t blocks_x = ceil_div(lv.width, bw);
        if (blocks_x > UINT32_MAX / bpp) { return {}; }
        lv.row_bytes = blocks_x * bpp;
        lv.block_rows = ceil_div(lv.height, bh_px);
        lv.gobs_x = ceil_div(lv.row_bytes, kGobSizeX);
        lv.bh = shrink_exp(tile_y, ceil_div(lv.block_rows, kGobSizeY));
        lv.bd = is_3d ? shrink_exp(tile_z, lv.depth) : 0;
        lv.size = tiled_size(lv);
        if (!lv.size || lv.size > UINT64_MAX - lv.offset) { return {}; }
    }
    return lv;
}

uint64_t compute_layer_stride(uint32_t w, uint32_t h, uint32_t d, uint32_t levels, uint32_t bw, uint32_t bh_px,
                              uint32_t bpp, uint8_t tile_y, uint8_t tile_z, bool is_3d) {
    if (!levels) { return 0; }
    const auto last = compute_level_layout(w, h, d, bw, bh_px, bpp, tile_y, tile_z, is_3d, levels - 1);
    if (!last.size) { return 0; }
    const auto first = compute_level_layout(w, h, d, bw, bh_px, bpp, tile_y, tile_z, is_3d, 0);
    return align_up_u64(last.offset + last.size, uint64_t(kGobSize) << (first.bh + first.bd));
}

void untile_level(const uint8_t* src, uint64_t src_size, uint8_t* dst, const LevelLayout& lv) {
    transfer<true>(src, dst, src_size, lv);
}

void retile_level(const uint8_t* src, uint8_t* dst, uint64_t dst_size, const LevelLayout& lv) {
    transfer<false>(src, dst, dst_size, lv);
}

} // namespace asagiri_bl
