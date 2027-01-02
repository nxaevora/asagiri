// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#pragma once

#include <cstdint>

namespace asagiri_res {

// Scale a dimension with the engine vk_sc formula, rounded to nearest with a 1 pixel minimum.
inline uint32_t scale_dim(uint32_t v, float scale) {
    const uint32_t scaled = static_cast<uint32_t>(static_cast<float>(v) * scale + 0.5f);
    return scaled < 1u ? 1u : scaled;
}

// Match the engine vk_scale_same_aspect predicate: zero dimensions never match.
inline bool same_aspect(uint32_t tex_w, uint32_t tex_h, uint32_t target_w, uint32_t target_h) {
    if (!tex_w || !tex_h || !target_w || !target_h) { return false; }
    return uint64_t(target_w) * tex_h == uint64_t(target_h) * tex_w;
}

} // namespace asagiri_res
