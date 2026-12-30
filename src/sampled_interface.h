// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace asagiri_vk {

// Mask bits 0..31 select combined image samplers at bindings 34..65. Empty output reuses the original module.
bool specialize_sampled(const std::vector<uint32_t>& source, uint32_t integer_mask, uint32_t signed_mask,
                        std::vector<uint32_t>& out, std::string& error);

} // namespace asagiri_vk
