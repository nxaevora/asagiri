// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#pragma once

#include "asagiri/asagiri.h"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

// One copied host-buffer override. The library owns bytes after the submit copy.
struct HostBufferOverride {
    uint32_t stage = 0;
    uint32_t slot = 0;
    uint64_t size = 0;
    std::vector<uint8_t> bytes;
};

// Copies every valid host-buffer override into out. Entries with NULL data or zero size are skipped.
inline void copy_host_overrides(const asagiri_submission& submission, std::vector<HostBufferOverride>& out) {
    out.clear();
    if (submission.host_buffer_count == 0 || submission.host_buffers == nullptr) { return; }
    out.reserve(submission.host_buffer_count);
    for (uint32_t i = 0; i < submission.host_buffer_count; ++i) {
        const asagiri_host_buffer_bind& source = submission.host_buffers[i];
        if (source.data == nullptr || source.size == 0) { continue; }
        HostBufferOverride copy;
        copy.stage = source.stage;
        copy.slot = source.slot;
        copy.size = source.size;
        const uint8_t* begin = static_cast<const uint8_t*>(source.data);
        copy.bytes.assign(begin, begin + static_cast<size_t>(source.size));
        out.push_back(std::move(copy));
    }
}

// Matches on (stage, slot) only. Returns nullptr when no entry matches.
inline const HostBufferOverride* find_host_override(const std::vector<HostBufferOverride>& overrides, uint32_t stage,
                                                    uint32_t slot) {
    for (const HostBufferOverride& entry : overrides) {
        if (entry.stage == stage && entry.slot == slot) { return &entry; }
    }
    return nullptr;
}
