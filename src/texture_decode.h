// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#pragma once

#include "nvn_format.h"

#include <cstdint>
#include <span>

namespace asagiri_tex {

// One tightly packed mip of one layer or 3D slice. The input and output spans must be disjoint.
// ASTC LDR or ETC2 RGB, punch-through alpha and RGBA. Malformed ASTC blocks decode to opaque magenta.
bool decode_rgba8(const FormatInfo& format, uint32_t width, uint32_t height, std::span<const uint8_t> blocks,
                  std::span<uint8_t> rgba);

} // namespace asagiri_tex
