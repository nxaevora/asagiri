// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "range_table.h"

#include <algorithm>

namespace {

bool range_ok(uint64_t address, uint64_t length) {
    return length != 0 && address <= UINT64_MAX - length;
}

bool same_metadata(const RangeEntry& a, const RangeEntry& b) {
    return a.state == b.state && a.writer_sync_token == b.writer_sync_token && a.writer_fence == b.writer_fence &&
           a.device_buffer == b.device_buffer;
}

bool device_contiguous(const RangeEntry& left, uint64_t device_offset) {
    if (left.device_buffer == 0) { return true; }
    return left.device_offset + (left.end - left.start) == device_offset;
}

uint64_t clipped_device_offset(const RangeEntry& entry, uint64_t piece_start) {
    if (entry.device_buffer == 0) { return 0; }
    return entry.device_offset + (piece_start - entry.start);
}

bool merge_adjacent(RangeEntry& left, const RangeEntry& right) {
    if (left.end != right.start || !same_metadata(left, right) || !device_contiguous(left, right.device_offset)) {
        return false;
    }
    left.end = right.end;
    return true;
}

void push_entry(std::vector<RangeEntry>& out, uint64_t start, uint64_t end, RangeState state,
                uint64_t writer_sync_token, asagiri_vulkan_handle writer_fence, asagiri_vulkan_handle device_buffer,
                uint64_t device_offset, RangeOwner owner = {}) {
    if (start >= end) { return; }
    if (device_buffer == 0) { device_offset = 0; }
    RangeEntry entry;
    entry.start = start;
    entry.end = end;
    entry.state = state;
    entry.writer_sync_token = writer_sync_token;
    entry.writer_fence = writer_fence;
    entry.device_buffer = device_buffer;
    entry.device_offset = device_offset;
    entry.owner = std::move(owner);
    if (!out.empty() && merge_adjacent(out.back(), entry)) { return; }
    out.push_back(entry);
}

void push_clipped(std::vector<RangeEntry>& out, const RangeEntry& entry, uint64_t start, uint64_t end) {
    if (start >= end) { return; }
    push_entry(out, start, end, entry.state, entry.writer_sync_token, entry.writer_fence, entry.device_buffer,
               clipped_device_offset(entry, start), entry.owner);
}

} // namespace

void RangeTable::mark_gpu_written(uint64_t address, uint64_t length, uint64_t writer_sync_token,
                                  asagiri_vulkan_handle writer_fence, asagiri_vulkan_handle device_buffer,
                                  uint64_t device_offset, RangeOwner owner) {
    if (!range_ok(address, length)) { return; }
    const uint64_t end = address + length;
    std::vector<RangeEntry> out;
    out.reserve(entries_.size() + 1);
    for (const RangeEntry& entry : entries_) {
        if (entry.start < address) { push_clipped(out, entry, entry.start, std::min(entry.end, address)); }
    }
    push_entry(out, address, end, RangeState::GPU_WRITTEN, writer_sync_token, writer_fence, device_buffer,
               device_offset, std::move(owner));
    for (const RangeEntry& entry : entries_) {
        if (entry.end > end) { push_clipped(out, entry, std::max(entry.start, end), entry.end); }
    }
    entries_.swap(out);
}

void RangeTable::query_gpu_written(uint64_t address, uint64_t length, std::vector<RangeEntry>& out) const {
    if (!range_ok(address, length)) { return; }
    const uint64_t end = address + length;
    for (const RangeEntry& entry : entries_) {
        if (entry.end <= address) { continue; }
        if (entry.start >= end) { break; }
        if (entry.state != RangeState::GPU_WRITTEN) { continue; }
        const uint64_t start = std::max(entry.start, address);
        const uint64_t stop = std::min(entry.end, end);
        if (start < stop) { push_clipped(out, entry, start, stop); }
    }
}

void RangeTable::clear_writer_fence(uint64_t writer_sync_token) noexcept {
    // Clearing can only merge entries. Compact in place so completion never needs to allocate.
    auto out = entries_.begin();
    for (RangeEntry entry : entries_) {
        if (entry.writer_sync_token == writer_sync_token) { entry.writer_fence = 0; }
        if (out != entries_.begin() && merge_adjacent(out[-1], entry)) { continue; }
        *out++ = entry;
    }
    entries_.erase(out, entries_.end());
}

void RangeTable::mark_read_back(uint64_t address, uint64_t length, uint64_t writer_sync_token) {
    if (!range_ok(address, length)) { return; }
    const uint64_t end = address + length;
    std::vector<RangeEntry> out;
    out.reserve(entries_.size() + 2);
    for (const RangeEntry& entry : entries_) {
        if (entry.end <= address || entry.start >= end) {
            push_entry(out, entry.start, entry.end, entry.state, entry.writer_sync_token, entry.writer_fence,
                       entry.device_buffer, entry.device_offset, entry.owner);
            continue;
        }
        if (entry.start < address) { push_clipped(out, entry, entry.start, address); }
        const uint64_t mid_start = std::max(entry.start, address);
        const uint64_t mid_end = std::min(entry.end, end);
        if (entry.state == RangeState::GPU_WRITTEN && entry.writer_sync_token == writer_sync_token) {
            push_entry(out, mid_start, mid_end, RangeState::CLEAN, 0, 0, entry.device_buffer,
                       clipped_device_offset(entry, mid_start));
        } else {
            push_clipped(out, entry, mid_start, mid_end);
        }
        if (entry.end > end) { push_clipped(out, entry, end, entry.end); }
    }
    entries_.swap(out);
}

void RangeTable::invalidate(uint64_t address, uint64_t length) {
    if (!range_ok(address, length)) { return; }
    const uint64_t end = address + length;
    std::vector<RangeEntry> out;
    out.reserve(entries_.size() + 2);
    for (const RangeEntry& entry : entries_) {
        if (entry.end <= address || entry.start >= end) {
            push_entry(out, entry.start, entry.end, entry.state, entry.writer_sync_token, entry.writer_fence,
                       entry.device_buffer, entry.device_offset, entry.owner);
            continue;
        }
        if (entry.start < address) { push_clipped(out, entry, entry.start, address); }
        const uint64_t mid_start = std::max(entry.start, address);
        const uint64_t mid_end = std::min(entry.end, end);
        push_entry(out, mid_start, mid_end, RangeState::INVALIDATED, 0, 0, 0, 0);
        if (entry.end > end) { push_clipped(out, entry, end, entry.end); }
    }
    entries_.swap(out);
}

void RangeTable::clear() { entries_.clear(); }
