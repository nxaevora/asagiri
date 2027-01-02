// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2027 the NXAevora contributors
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace asagiri_res {

#define SHADOW_FIELDS(X) \
    X(evictions) X(stamp_replacements) X(reset_bytes) X(false_positive) X(displaced_ways) \
    X(page_shifts) X(subpage_shifts) X(shift_bytes) X(publications) X(allocations) X(allocated_bytes) \
    X(tail_ticks) X(pad_hash_ticks) X(pad_copy_ticks) X(compare_ticks) X(page_walk_ticks) \
    X(subpage_walk_ticks) X(residual_ticks) X(lost)

struct ShadowCounts {
    enum Page { Hit, Empty, Conflict, Stale, Multi, Bypass, Pages };
    enum Path { Primary, Way0, Way1, Revalidate, Covered, Owned, Mixed, New, Error, Binding, Paths };
    uint64_t cells[Pages][Paths][2]{};
    // Consecutive equal decisions within one deferred mapping, never across mappings.
    uint64_t runs[2][5]{}, pages[2]{};
#define FIELD(name) uint64_t name = 0;
    SHADOW_FIELDS(FIELD)
#undef FIELD

    void run(bool dirty, size_t n) {
        if (!n) { return; }
        pages[dirty] += n;
        ++runs[dirty][n == 1 ? 0 : n <= 4 ? 1 : n <= 16 ? 2 : n <= 64 ? 3 : 4];
    }
    void shift(uint64_t& counter, size_t n, size_t size) {
        counter += n;
        shift_bytes += n * size;
    }
    void add(const ShadowCounts& other) {
        for (size_t i = 0; i < Pages; ++i) {
            for (size_t j = 0; j < Paths; ++j) {
                for (size_t k = 0; k < 2; ++k) { cells[i][j][k] += other.cells[i][j][k]; }
            }
        }
        for (size_t i = 0; i < 2; ++i) {
            pages[i] += other.pages[i];
            for (size_t j = 0; j < 5; ++j) { runs[i][j] += other.runs[i][j]; }
        }
#define SUM(name) name += other.name;
        SHADOW_FIELDS(SUM)
#undef SUM
    }
    template<class F> void visit(F emit) const {
#define EMIT(name) emit(#name, name);
        SHADOW_FIELDS(EMIT)
#undef EMIT
    }
    uint64_t terminals() const {
        uint64_t n = 0;
        for (const auto& row : cells) {
            for (const auto& cell : row) { n += cell[0] + cell[1]; }
        }
        return n;
    }
};
#undef SHADOW_FIELDS

struct BufferShadow : ShadowCounts {
    struct Tag {
        uint64_t region;
        uint32_t page, large;
        uint16_t mask;
    };
    std::array<Tag, 256> tags{};
    static_assert(sizeof(tags) <= 6144);
    bool disabled = false;
    BufferShadow() { reset_bytes = sizeof(tags); }
    static uint16_t bit(uint64_t address) { return uint16_t(1u << ((address >> 12) & 15)); }
    Tag& slot(uint64_t region) { return tags[(region ^ (region >> 8)) & 255]; }
    void publish(uint64_t address, uint32_t page, uint32_t large) {
        if (disabled) { return; }
        const auto region = address >> 16;
        auto& t = slot(region);
        if (t.mask && (t.region != region || t.page != page || t.large != large)) {
            ++(t.region == region ? stamp_replacements : evictions);
            t.mask = 0;
        }
        t = {region, page, large, uint16_t(t.mask | bit(address))};
    }
    void invalidate(uint64_t address, uint64_t length, bool wrap) {
        if (disabled || !length) { return; }
        if (wrap || length > 64 * 4096 || length > UINT64_MAX - address) {
            tags.fill({});
            reset_bytes += sizeof(tags);
            disabled = true;
            return;
        }
        for (auto r = address >> 16; r <= (address + length - 1) >> 16; ++r) {
            auto& t = slot(r);
            if (t.mask && t.region == r) {
                ++stamp_replacements;
                t.mask = 0;
            }
        }
    }
};

} // namespace asagiri_res
