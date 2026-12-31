// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace asagiri_vk {

// Specialize 32-bit vertex inputs or fragment outputs for the draw. Empty output reuses the original module.
bool specialize_interface(const std::vector<uint32_t>& source, bool vertex, uint32_t integer_mask,
                          uint32_t signed_mask, std::vector<uint32_t>& out, std::string& error, bool dual_src = false);

} // namespace asagiri_vk
