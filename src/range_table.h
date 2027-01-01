// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#pragma once

#include "asagiri/asagiri.h"

#include <array>
#include <bit>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace asagiri_res { struct DeviceBuffer; }
using RangeOwner = std::shared_ptr<asagiri_res::DeviceBuffer>;

inline constexpr uint8_t kRangeInlineMaxBytes = 16;

// State of one interval [start, end) in the range table.
enum class RangeState : uint8_t {
    CLEAN = 0,
    GPU_WRITTEN = 1,
    INVALIDATED = 2,
};

// One sorted, non-overlapping interval of guest GPU memory.
struct RangeEntry {
    uint64_t start = 0;
    uint64_t end = 0;
    RangeState state = RangeState::CLEAN;
    uint64_t writer_sync_token = 0;
    asagiri_vulkan_handle writer_fence = 0;
    asagiri_vulkan_handle device_buffer = 0;
    uint64_t device_offset = 0;
    RangeOwner owner;
    uint64_t writer_serial = 0;
    uint8_t inline_len = 0;
    bool inline_immediate = false;
    // Only a GPU_WRITTEN inline entry can be masked. Bit i retires byte
    // start+i without splitting the backing interval under the range lock.
    uint16_t inline_clean_mask = 0;
    std::array<uint8_t, kRangeInlineMaxBytes> inline_data{};

    // [lo, hi) must be contained in this inline entry.
    uint16_t inline_bits(uint64_t lo, uint64_t hi) const noexcept {
        return uint16_t(((1u << (hi - lo)) - 1u) << (lo - start));
    }

    // Called for GPU_WRITTEN entries only. Emit precise live runs and allow
    // a fixed-size scratch query to stop at the first overflow.
    bool for_each_live(uint64_t lo, uint64_t hi, auto emit) const {
        if (!inline_clean_mask) { return emit(lo, hi); }
        unsigned bits = inline_bits(lo, hi) & ~unsigned(inline_clean_mask);
        while (bits) {
            const unsigned first = std::countr_zero(bits);
            const unsigned last = first + std::countr_one(bits >> first);
            if (!emit(start + first, start + last)) { return false; }
            bits &= ~((1u << last) - 1u);
        }
        return true;
    }
};

struct RangeWrite {
    uint64_t address, length, writer_sync_token;
    asagiri_vulkan_handle writer_fence, device_buffer;
    uint64_t device_offset;
    RangeOwner owner;
    uint64_t writer_serial = 0;
    uint8_t inline_len = 0;
    bool inline_immediate = false;
    std::array<uint8_t, kRangeInlineMaxBytes> inline_data{};
};

// Sorted, non-overlapping intervals [start, end) with sub-range split and adjacent merge.
class RangeTable {
public:
    // Sets [address, address + length) to GPU_WRITTEN with the writer metadata and device copy.
    void mark_gpu_written(uint64_t address, uint64_t length, uint64_t writer_sync_token,
                          asagiri_vulkan_handle writer_fence, asagiri_vulkan_handle device_buffer,
                          uint64_t device_offset, RangeOwner owner = {});
    // Apply all valid writes at once, with later writes taking precedence.
    void mark_gpu_written_batch(std::span<const RangeWrite> writes);
    void patch_device_binding(const RangeWrite& write) noexcept;
    bool matches_gpu_written(uint64_t address, uint64_t length, uint64_t token, uint64_t serial) const noexcept;
    bool overlaps_gpu_written(uint64_t address, uint64_t length) const noexcept;
    // Appends the GPU_WRITTEN sub-ranges that overlap [address, address + length), clipped to it.
    void query_gpu_written(uint64_t address, uint64_t length, std::vector<RangeEntry>& out) const;
    std::span<const RangeEntry> query_gpu_written(uint64_t address, uint64_t length, std::span<RangeEntry> scratch,
                                                 std::vector<RangeEntry>& overflow) const;
    // Retires a completed writer's fence without discarding its pending device data.
    void clear_writer_fence(uint64_t writer_sync_token, uint64_t serial = 0) noexcept;
    // Marks [address, address + length) CLEAN only where the state is GPU_WRITTEN and the token matches.
    void mark_read_back(uint64_t address, uint64_t length, uint64_t writer_sync_token, uint64_t serial = 0);
    // Completed, sorted, non-overlapping subranges from query_gpu_written.
    void mark_read_back(std::span<const RangeEntry> completed);
    // Sets [address, address + length) to INVALIDATED and clears its writer metadata.
    void invalidate(uint64_t address, uint64_t length);
    void clear();
    const std::vector<RangeEntry>& entries() const {
        compact_if_needed();
        return entries_;
    }
    // Sorted and disjoint. Pending inline writers may contain retired bytes.
    // Adjacent clean or invalidated entries may still be separate.
    const std::vector<RangeEntry>& raw_entries() const noexcept { return entries_; }

private:
    void compact_if_needed() const;
    void transition(uint64_t start, uint64_t end, const RangeEntry* writer);
    mutable bool needs_compact_ = false;
    mutable std::vector<RangeEntry> entries_;
    // Empty between calls so a submission snapshot only copies live intervals.
    mutable std::vector<RangeEntry> merged_;
    std::vector<size_t> sorted_, active_;
};
