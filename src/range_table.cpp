// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "range_table.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <new>

namespace {

bool range_ok(uint64_t address, uint64_t length) {
    return length != 0 && address <= UINT64_MAX - length;
}

bool same_metadata(const RangeEntry& a, const RangeEntry& b) {
    return a.writer_serial == b.writer_serial && a.state == b.state && a.writer_sync_token == b.writer_sync_token &&
           a.writer_fence == b.writer_fence && a.device_buffer == b.device_buffer;
}

bool device_contiguous(const RangeEntry& left, uint64_t device_offset) {
    if (left.device_buffer == 0) { return true; }
    return left.device_offset + (left.end - left.start) == device_offset;
}

uint64_t clipped_device_offset(const RangeEntry& entry, uint64_t piece_start) {
    if (entry.device_buffer == 0) { return 0; }
    return entry.device_offset + (piece_start - entry.start);
}

bool can_merge(const RangeEntry& left, const RangeEntry& right) {
    if (left.inline_len || right.inline_len) { return false; }
    // Adjacent pending writes can resolve to distinct device buffers.
    if (left.writer_serial && !left.device_buffer) { return false; }
    return left.end == right.start && same_metadata(left, right) && device_contiguous(left, right.device_offset);
}

bool merge_adjacent(RangeEntry& left, const RangeEntry& right) {
    if (!can_merge(left, right)) { return false; }
    left.end = right.end;
    return true;
}

using InlineData = std::array<uint8_t, kRangeInlineMaxBytes>;

void slice_inline(const uint8_t* src, uint8_t length, uint64_t base, uint64_t start, uint64_t end,
                  uint8_t& out_len, InlineData& out_data) {
    out_len = 0;
    out_data = {};
    const auto offset = start - base;
    const auto size = end - start;
    if (!length || length > kRangeInlineMaxBytes || offset > length || size > length - offset) { return; }
    out_len = uint8_t(size);
    std::memcpy(out_data.data(), src + offset, out_len);
}

void push_entry(std::vector<RangeEntry>& out, uint64_t start, uint64_t end, RangeState state,
                uint64_t writer_sync_token, asagiri_vulkan_handle writer_fence, asagiri_vulkan_handle device_buffer,
                uint64_t device_offset, RangeOwner owner = {}, uint64_t serial = 0,
                uint8_t inline_len = 0, const InlineData& inline_data = {}, bool inline_immediate = false) {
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
    entry.writer_serial = serial;
    if (state == RangeState::GPU_WRITTEN && inline_len == end - start && inline_len <= kRangeInlineMaxBytes) {
        entry.inline_len = inline_len;
        entry.inline_immediate = inline_immediate;
        entry.inline_data = inline_data;
    }
    if (!out.empty() && merge_adjacent(out.back(), entry)) { return; }
    out.push_back(entry);
}

void push_clipped(std::vector<RangeEntry>& out, const RangeEntry& entry, uint64_t start, uint64_t end) {
    if (start >= end) { return; }
    uint8_t length;
    InlineData data;
    slice_inline(entry.inline_data.data(), entry.inline_len, entry.start, start, end, length, data);
    push_entry(out, start, end, entry.state, entry.writer_sync_token, entry.writer_fence, entry.device_buffer,
               clipped_device_offset(entry, start), entry.owner, entry.writer_serial, length, data, entry.inline_immediate);
}

auto first_after(auto& entries, uint64_t address) {
    return std::lower_bound(entries.begin(), entries.end(), address,
                            [](const RangeEntry& entry, uint64_t at) { return entry.end <= at; });
}

RangeEntry clipped(RangeEntry entry, uint64_t start, uint64_t end) {
    entry.inline_clean_mask = 0; // Only live or already materialized bytes are clipped.
    if (entry.inline_len) {
        const auto original = entry.inline_data;
        slice_inline(original.data(), entry.inline_len, entry.start, start, end, entry.inline_len, entry.inline_data);
    }
    if (!entry.inline_len) { entry.inline_immediate = false; }
    entry.device_offset = clipped_device_offset(entry, start);
    entry.start = start;
    entry.end = end;
    return entry;
}

// Fold a sorted window, moving owners only after the first merge.
template <class Update>
auto compact(auto first, auto last, Update update) {
    auto out = first;
    for (auto it = first; it != last; ++it) {
        update(*it);
        if (out != first && merge_adjacent(out[-1], *it)) { continue; }
        if (out != it) { *out = std::move(*it); }
        ++out;
    }
    return out;
}

} // namespace

// A CPU write invalidates covered bytes. A readback only retires its own writer.
// Gaps in the table stay gaps, and only the two boundary entries can split.
void RangeTable::transition(uint64_t start, uint64_t end, const RangeEntry* writer) {
    auto& entries = entries_;
    if (entries.empty() || end <= entries.front().start || start >= entries.back().end) { return; }
    auto first = first_after(entries, start);
    if (first == entries.end() || first->start >= end) { return; }
    auto last = std::lower_bound(first, entries.end(), end,
                                 [](const RangeEntry& e, uint64_t at) { return e.start < at; });
    auto matches = [&](const RangeEntry& e) {
        if (!writer) { return e.state != RangeState::INVALIDATED; }
        return e.state == RangeState::GPU_WRITTEN && e.writer_sync_token == writer->writer_sync_token &&
               e.writer_serial == writer->writer_serial;
    };
    if (std::none_of(first, last, matches)) { return; }

    const bool left = first->start < start && matches(*first);
    const bool right = last[-1].end > end && matches(last[-1]);
    if ((left && first->inline_clean_mask) || (right && last[-1].inline_clean_mask)) {
        // Only splitting a masked boundary needs its individual runs.
        compact_if_needed();
        transition(start, end, writer);
        return;
    }
    auto replacement = [&](const RangeEntry& e) -> RangeEntry {
        const auto lo = std::max(start, e.start);
        const auto hi = std::min(end, e.end);
        return {lo, hi, writer ? RangeState::CLEAN : RangeState::INVALIDATED, 0, 0,
                writer ? e.device_buffer : 0, writer ? clipped_device_offset(e, lo) : 0, {}};
    };

    // Include adjacent neighbors in the fold without copying their owners.
    if (!left && first != entries.begin()) { --first; }
    if (!right && last != entries.end()) { ++last; }
    auto changes = [&](const RangeEntry& e) { return e.end > start && e.start < end && matches(e); };
    // A split may be paid for by a merge. Allocate only for net growth, before
    // touching live entries, and shift the unrelated suffix at most once.
    auto preview = [&](const RangeEntry& e, RangeEntry& temp) -> const RangeEntry& {
        if (!changes(e)) { return e; }
        temp = replacement(e);
        return temp;
    };
    size_t growth = left + right;
    for (auto it = first + 1; growth && it != last; ++it) {
        RangeEntry a, b;
        if (can_merge(preview(it[-1], a), preview(*it, b))) { --growth; }
    }
    if (growth) {
        const auto index = first - entries.begin();
        const auto count = last - first;
        entries.insert(last, growth, RangeEntry{});
        first = entries.begin() + index;
        last = first + count;
    }
    RangeEntry prefix, suffix;
    if (left) { prefix = clipped(*first, first->start, start); }
    if (right) { suffix = clipped(last[-1], end, last[-1].end); }
    auto out = compact(first, last, [&](RangeEntry& e) {
        if (changes(e)) { e = replacement(e); }
    });
    if (left) {
        std::move_backward(first, out, out + 1);
        *first = std::move(prefix);
        ++out;
    }
    if (right) { *out++ = std::move(suffix); }
    if (out != last + growth) { entries.erase(out, last + growth); }
}

void RangeTable::compact_if_needed() const {
    if (!needs_compact_) { return; }
    // Every bit transition inside an inline interval adds one piece. Reserve
    // before retaining any owners, so allocation failure leaves no partial copy.
    auto pieces = entries_.size();
    for (const auto& e : entries_) {
        const unsigned mask = e.inline_clean_mask;
        if (!mask) { continue; }
        const unsigned changes = (mask ^ (mask << 1)) & e.inline_bits(e.start, e.end) & ~1u;
        pieces += std::popcount(changes);
    }
    if (pieces == entries_.size()) {
        auto out = compact(entries_.begin(), entries_.end(), [](RangeEntry&) {});
        entries_.erase(out, entries_.end());
    } else {
        if (pieces > merged_.max_size()) { throw std::bad_alloc{}; }
        merged_.reserve(pieces);
        for (const auto& e : entries_) {
            if (!e.inline_clean_mask) {
                if (merged_.empty() || !merge_adjacent(merged_.back(), e)) { merged_.push_back(e); }
                continue;
            }
            auto cursor = e.start;
            auto clean_until = [&](uint64_t stop) {
                push_entry(merged_, cursor, stop, RangeState::CLEAN, 0, 0, e.device_buffer,
                           clipped_device_offset(e, cursor));
            };
            e.for_each_live(e.start, e.end, [&](uint64_t lo, uint64_t hi) {
                clean_until(lo);
                push_clipped(merged_, e, lo, hi);
                cursor = hi;
                return true;
            });
            clean_until(e.end);
        }
        entries_.swap(merged_);
        merged_.clear();
    }
    needs_compact_ = false;
}

void RangeTable::mark_gpu_written(uint64_t address, uint64_t length, uint64_t writer_sync_token,
                                  asagiri_vulkan_handle writer_fence, asagiri_vulkan_handle device_buffer,
                                  uint64_t device_offset, RangeOwner owner) {
    if (!range_ok(address, length)) { return; }
    const uint64_t end = address + length;
    compact_if_needed();
    RangeEntry write{address, end, RangeState::GPU_WRITTEN, writer_sync_token, writer_fence, device_buffer,
                     device_buffer ? device_offset : 0, std::move(owner)};
    if (entries_.empty() || entries_.back().end <= address) {
        if (entries_.empty() || !merge_adjacent(entries_.back(), write)) { entries_.push_back(std::move(write)); }
        return;
    }
    auto first = first_after(entries_, address);
    if (first->start == address && first->end == end) {
        *first = std::move(write);
        if (first + 1 != entries_.end() && merge_adjacent(*first, first[1])) { entries_.erase(first + 1); }
        if (first != entries_.begin() && merge_adjacent(first[-1], *first)) { entries_.erase(first); }
        return;
    }

    // Only the two boundary intervals can survive a partial overwrite. Move the suffix at most once.
    auto last = std::lower_bound(first, entries_.end(), end,
                                 [](const RangeEntry& entry, uint64_t at) { return entry.start < at; });
    std::array<RangeEntry, 3> parts;
    size_t n = 0;
    if (first->start < address) { parts[n++] = clipped(*first, first->start, address); }
    parts[n++] = std::move(write);
    if (last != first && last[-1].end > end) { parts[n++] = clipped(last[-1], end, last[-1].end); }
    const auto index = size_t(first - entries_.begin());
    const auto removed = size_t(last - first);
    if (removed < n) { entries_.insert(last, n - removed, RangeEntry{}); }
    if (removed > n) { entries_.erase(first + n, last); }
    for (size_t i = 0; i < n; ++i) { entries_[index + i] = std::move(parts[i]); }
    // Fold adjoining pieces and immediate neighbors without reallocating the table.
    auto begin = entries_.begin() + (index ? index - 1 : 0);
    auto stop = entries_.begin() + std::min(entries_.size(), index + n + 1);
    entries_.erase(compact(begin, stop, [](RangeEntry&) {}), stop);
}

#ifdef ASAGIRI_TEST_PUBLICATION
thread_local bool asagiri_test_fail_publication = false;
#endif

void RangeTable::mark_gpu_written_batch(std::span<const RangeWrite> writes) {
    if (writes.empty()) { return; }
#ifdef ASAGIRI_TEST_PUBLICATION
    if (asagiri_test_fail_publication) { throw std::bad_alloc{}; }
#endif
    sorted_.clear();
    sorted_.reserve(writes.size());
    bool ordered = true;
    for (size_t i = 0; i < writes.size(); ++i) {
        if (!range_ok(writes[i].address, writes[i].length)) { continue; }
        if (!sorted_.empty() && writes[sorted_.back()].address > writes[i].address) { ordered = false; }
        sorted_.push_back(i);
    }
    if (sorted_.empty()) { return; }
    active_.reserve(sorted_.size());
    if (!ordered) {
        std::sort(sorted_.begin(), sorted_.end(), [&](size_t a, size_t b) {
            return writes[a].address < writes[b].address ||
                   (writes[a].address == writes[b].address && a < b);
        });
    }

    // Repeated pending writers often replace complete intervals. Validate
    // the entire batch before touching a live owner. Pending and inline writes
    // cannot merge with neighbors. Equal addresses retain submission order.
    if (!entries_.empty()) {
        auto prior = first_after(entries_, writes[sorted_.front()].address);
        for (auto index : sorted_) {
            const auto& w = writes[index];
            while (prior != entries_.end() && prior->end <= w.address) { ++prior; }
            const bool pending = w.writer_serial && !w.device_buffer;
            const bool exact_inline = w.inline_len == w.length && w.inline_len <= kRangeInlineMaxBytes;
            if ((!pending && !exact_inline) || prior == entries_.end() ||
                prior->start != w.address || prior->end != w.address + w.length) { break; }
            active_.push_back(size_t(prior - entries_.begin()));
        }
        if (active_.size() == sorted_.size()) {
            for (size_t i = 0; i < sorted_.size(); ++i) {
                const auto& w = writes[sorted_[i]];
                auto& e = entries_[active_[i]];
                e = {w.address, w.address + w.length, RangeState::GPU_WRITTEN, w.writer_sync_token,
                     w.writer_fence, w.device_buffer, w.device_buffer ? w.device_offset : 0, w.owner, w.writer_serial};
                if (w.inline_len) {
                    slice_inline(w.inline_data.data(), w.inline_len, w.address, e.start, e.end,
                                 e.inline_len, e.inline_data);
                    e.inline_immediate = e.inline_len && w.inline_immediate;
                }
            }
            active_.clear();
            sorted_.clear();
            // Assignment above reset each overwritten inline mask. Keep
            // unrelated masks lazy and leave the vector in place.
            return;
        }
        active_.clear();
    }

    compact_if_needed();
    // Each write can split at most one materialized interval into three.
    if (sorted_.size() > (merged_.max_size() - entries_.size()) / 2) { throw std::bad_alloc{}; }
    merged_.reserve(entries_.size() + 2 * sorted_.size());
    // Sweep sorted starts with a heap of original ordinals. Expired writers hidden beneath
    // a newer one are discarded lazily. Each ordinal enters and leaves the heap once.
    const auto older = [](size_t a, size_t b) { return a < b; };
    auto prior = entries_.begin();
    uint64_t consumed = 0;
    auto keep_until = [&](uint64_t limit) {
        while (prior != entries_.end() && prior->start < limit) {
            push_clipped(merged_, *prior, std::max(prior->start, consumed), std::min(prior->end, limit));
            if (prior->end > limit) { break; }
            ++prior;
        }
    };
    size_t next = 0;
    auto cursor = writes[sorted_.front()].address;
    while (next < sorted_.size() || !active_.empty()) {
        while (next < sorted_.size() && writes[sorted_[next]].address == cursor) {
            active_.push_back(sorted_[next++]);
            std::push_heap(active_.begin(), active_.end(), older);
        }
        const uint64_t start = next == sorted_.size() ? UINT64_MAX : writes[sorted_[next]].address;
        while (!active_.empty()) {
            const auto& top = writes[active_.front()];
            if (top.address + top.length > cursor) { break; }
            std::pop_heap(active_.begin(), active_.end(), older);
            active_.pop_back();
        }
        if (active_.empty()) {
            cursor = start;
            continue;
        }
        const auto& w = writes[active_.front()];
        const auto stop = std::min(start, w.address + w.length);
        keep_until(cursor);
        uint8_t length;
        InlineData data;
        slice_inline(w.inline_data.data(), w.inline_len, w.address, cursor, stop, length, data);
        push_entry(merged_, cursor, stop, RangeState::GPU_WRITTEN, w.writer_sync_token, w.writer_fence,
                   w.device_buffer, w.device_offset + (cursor - w.address), w.owner, w.writer_serial, length, data, w.inline_immediate);
        consumed = cursor = stop;
    }
    keep_until(UINT64_MAX);
    entries_.swap(merged_);
    needs_compact_ = false;
    merged_.clear();
    sorted_.clear();
}

bool RangeTable::matches_gpu_written(uint64_t address, uint64_t length, uint64_t token, uint64_t serial) const noexcept {
    if (!range_ok(address, length)) { return false; }
    const auto end = address + length;
    for (auto it = first_after(entries_, address); it != entries_.end() && it->start <= address; ++it) {
        if (it->state != RangeState::GPU_WRITTEN || it->writer_sync_token != token ||
            it->writer_serial != serial) { return false; }
        if (it->inline_clean_mask && (it->inline_bits(address, std::min(end, it->end)) & it->inline_clean_mask)) {
            return false;
        }
        if (it->end >= end) { return true; }
        address = it->end;
    }
    return false;
}

bool RangeTable::overlaps_gpu_written(uint64_t address, uint64_t length) const noexcept {
    if (!range_ok(address, length)) { return false; }
    for (auto it = first_after(entries_, address); it != entries_.end() && it->start < address + length; ++it) {
        if (it->state != RangeState::GPU_WRITTEN) { continue; }
        if (!it->inline_clean_mask ||
            (it->inline_bits(std::max(it->start, address), std::min(it->end, address + length)) &
             ~it->inline_clean_mask)) { return true; }
    }
    return false;
}

// Keep small snapshots on the caller's stack. Fall back to the full query
// only when a ninth disjoint writer actually overlaps the requested range.
std::span<const RangeEntry> RangeTable::query_gpu_written(uint64_t address, uint64_t length,
                                                         std::span<RangeEntry> scratch,
                                                         std::vector<RangeEntry>& overflow) const {
    if (!range_ok(address, length)) { return {}; }
    const uint64_t end = address + length;
    size_t count = 0;
    for (auto it = first_after(entries_, address); it != entries_.end() && it->start < end; ++it) {
        if (it->state != RangeState::GPU_WRITTEN) { continue; }
        auto emit = [&](uint64_t lo, uint64_t hi) {
            auto piece = clipped(*it, lo, hi);
            if (count && merge_adjacent(scratch[count - 1], piece)) { return true; }
            if (count == scratch.size()) { return false; }
            scratch[count++] = std::move(piece);
            return true;
        };
        if (!it->for_each_live(std::max(it->start, address), std::min(it->end, end), emit)) {
            overflow.clear();
            query_gpu_written(address, length, overflow);
            return overflow;
        }
    }
    return scratch.first(count);
}

void RangeTable::query_gpu_written(uint64_t address, uint64_t length, std::vector<RangeEntry>& out) const {
    if (!range_ok(address, length)) { return; }
    const uint64_t end = address + length;
    for (auto it = first_after(entries_, address); it != entries_.end() && it->start < end; ++it) {
        if (it->state == RangeState::GPU_WRITTEN) {
            it->for_each_live(std::max(it->start, address), std::min(it->end, end), [&](uint64_t lo, uint64_t hi) {
                push_clipped(out, *it, lo, hi);
                return true;
            });
        }
    }
}

void RangeTable::patch_device_binding(const RangeWrite& w) noexcept {
    const auto end = w.address + w.length;
    for (auto it = first_after(entries_, w.address); it != entries_.end() && it->start < end; ++it) {
        if (it->state != RangeState::GPU_WRITTEN || it->writer_sync_token != w.writer_sync_token ||
            it->writer_serial != w.writer_serial || it->start < w.address || it->end > end) { continue; }
        it->device_buffer = w.device_buffer;
        it->device_offset = w.device_offset + (it->start - w.address);
        it->owner = w.owner;
    }
}

void RangeTable::clear_writer_fence(uint64_t writer_sync_token, uint64_t serial) noexcept {
    // Clearing can only merge entries. Compact in place so completion never needs to allocate.
    bool has_masked = false;
    auto out = compact(entries_.begin(), entries_.end(), [&](RangeEntry& entry) {
        has_masked |= entry.inline_clean_mask != 0;
        if (entry.writer_sync_token == writer_sync_token && (!entry.writer_serial || entry.writer_serial == serial)) {
            entry.writer_fence = 0;
        }
    });
    entries_.erase(out, entries_.end());
    needs_compact_ = has_masked;
}

void RangeTable::mark_read_back(uint64_t address, uint64_t length, uint64_t writer_sync_token, uint64_t serial) {
    if (!range_ok(address, length)) { return; }
    RangeEntry entry{};
    entry.start = address;
    entry.end = address + length;
    entry.writer_sync_token = writer_sync_token;
    entry.writer_serial = serial;
    mark_read_back(std::span(&entry, 1));
}

void RangeTable::mark_read_back(std::span<const RangeEntry> completed) {
    // A concurrent CPU invalidation or newer submission may have split or
    // replaced a writer. Retire exact matches without moving the suffix.
    if (completed.size() <= 16) {
        for (const auto& entry : completed) {
            if (entry.start >= entry.end) { continue; }
            auto it = first_after(entries_, entry.start);
            if (it != entries_.end() && it->state == RangeState::GPU_WRITTEN && it->inline_len &&
                it->start <= entry.start && entry.end <= it->end) {
                if (it->writer_sync_token != entry.writer_sync_token || it->writer_serial != entry.writer_serial) {
                    continue;
                }
                it->inline_clean_mask |= it->inline_bits(entry.start, entry.end);
                if (it->inline_clean_mask == it->inline_bits(it->start, it->end)) {
                    *it = {it->start, it->end, RangeState::CLEAN, 0, 0, it->device_buffer, it->device_offset, {}};
                }
                needs_compact_ = true;
                continue;
            }
            if (it == entries_.end() || it->start != entry.start || it->end != entry.end) {
                transition(entry.start, entry.end, &entry);
                continue;
            }
            if (it->state != RangeState::GPU_WRITTEN || it->writer_sync_token != entry.writer_sync_token ||
                it->writer_serial != entry.writer_serial) { continue; }
            *it = {it->start, it->end, RangeState::CLEAN, 0, 0, it->device_buffer, it->device_offset, {}};
            if ((it != entries_.begin() && can_merge(it[-1], *it)) ||
                (it + 1 != entries_.end() && can_merge(*it, it[1]))) {
                needs_compact_ = true;
            }
        }
        return;
    }
    compact_if_needed();
    std::vector<RangeEntry> out;
    out.reserve(entries_.size() + 2);
    auto next = completed.begin();
    for (const auto& entry : entries_) {
        auto cursor = entry.start;
        while (next != completed.end() && next->start < entry.end) {
            if (next->end > cursor && entry.state == RangeState::GPU_WRITTEN &&
                entry.writer_sync_token == next->writer_sync_token && entry.writer_serial == next->writer_serial) {
                const auto start = std::max(cursor, next->start);
                push_clipped(out, entry, cursor, start);
                cursor = std::min(entry.end, next->end);
                push_entry(out, start, cursor, RangeState::CLEAN, 0, 0, entry.device_buffer,
                           clipped_device_offset(entry, start));
            }
            if (next->end > entry.end) { break; }
            ++next;
        }
        push_clipped(out, entry, cursor, entry.end);
    }
    entries_.swap(out);
    needs_compact_ = false;
}

void RangeTable::invalidate(uint64_t address, uint64_t length) {
    if (!range_ok(address, length)) { return; }
    const auto end = address + length;
    if (entries_.empty() || end <= entries_.front().start || address >= entries_.back().end) { return; }
    auto first = first_after(entries_, address);
    if (first == entries_.end() || first->start >= end) { return; }
    auto last = std::lower_bound(first, entries_.end(), end,
                                 [](const RangeEntry& e, uint64_t at) { return e.start < at; });
    if ((first->start < address && first->state != RangeState::INVALIDATED) ||
        (last[-1].end > end && last[-1].state != RangeState::INVALIDATED)) {
        transition(address, end, nullptr);
        return;
    }

    // Release owners immediately. Folding adjacent holes here would move
    // the same suffix once per notification during a write-watch sweep.
    bool changed = false;
    for (auto it = first; it != last; ++it) {
        if (it->state == RangeState::INVALIDATED) { continue; }
        *it = {it->start, it->end, RangeState::INVALIDATED, 0, 0, 0, 0, {}};
        changed = true;
    }
    if (changed && (last - first > 1 || (first != entries_.begin() && can_merge(first[-1], *first)) ||
                    (last != entries_.end() && can_merge(last[-1], *last)))) {
        needs_compact_ = true;
    }
}

void RangeTable::clear() {
    entries_.clear();
    needs_compact_ = false;
}
