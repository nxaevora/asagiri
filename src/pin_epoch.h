// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#pragma once

#include "object_cache.h"

#include <algorithm>
#include <atomic>
#include <bitset>
#include <chrono>

namespace asagiri_objects {

// Identity-only shadow. No guest pointers, payloads, shared owners or lookup
// results escape the real snapshot. Only the submitter accesses the index.
struct PinEpochStudy {
    static constexpr size_t capacity = 1024, buckets = 2048, limit = 16;
    using Clock = std::chrono::steady_clock;
    struct Mutations {
        std::array<uint64_t, ASAGIRI_OBJECT_SYNC + 1> notify{};
        uint64_t sealed{}, removed{}, published{}, replaced{}, rejected{}, abandoned{}, lost{};
    } mutations;
    std::atomic<uint64_t> live_epoch{1};

    // Under Cache::mutex_. Zero is terminal, including after another mutation.
    void advance() noexcept {
        const auto old = live_epoch.load(std::memory_order_relaxed);
        if (old) { live_epoch.store(old == UINT64_MAX ? 0 : old + 1, std::memory_order_release); }
    }

    // Model a cache reference and one lease per submitted batch. A shared
    // index contributes bytes only once, even across multiple in-flight slots.
    struct Lease { uint64_t bytes{}, refs{}; };
    std::array<Lease, 32> leases{}; // slot zero means no view
    uint64_t retained{};
    uint8_t owner{};
    void release(uint8_t slot) noexcept {
        if (slot && !--leases[slot].refs) { retained -= leases[slot].bytes; }
    }

    // Submitter only. The dense membership survives an epoch change until seal.
    std::array<Identity, capacity> keys{};
    std::array<uint16_t, buckets> index{};
    std::bitset<capacity> membership;
    uint64_t trained_epoch{};
    PinDiag* active{};
    static size_t hash(Identity id) noexcept {
        return ((id.address * 0x2545f4914f6cdd1dull) ^ (id.generation * 0xbf58476d1ce4e5b9ull) ^
                (uint64_t(id.kind) * 0x94d049bb133111ebull)) >> 53;
    }
    bool build(const Snapshot& snapshot) noexcept {
        index.fill(0);
        size_t n = 0;
        for (const auto& [id, payload] : snapshot.sparse) {
            if (!payload || !id.address || !id.generation || n == capacity) { return false; }
            auto pos = hash(id);
            for (size_t i = 0; index[pos]; ++i) {
                if (i + 1 == limit) { return false; }
                pos = (pos + 1) & (buckets - 1);
            }
            keys[n] = id;
            index[pos] = static_cast<uint16_t>(++n);
        }
        return true;
    }
    enum class Source { Invalid, SnapshotHit, Live, Lookup };
    void observe(Identity id, Source source) noexcept {
        if (!active) { return; }
        auto& s = active->epochs;
        if (!s.available) { ++s.cold; return; }
        auto pos = hash(id);
        for (size_t i = 0; i < limit && index[pos]; ++i, pos = (pos + 1) & (buckets - 1)) {
            const auto k = index[pos] - 1;
            if (keys[k] != id) { continue; }
            if (membership[k]) {
                ++s.member;
                s.mismatch += source != Source::SnapshotHit;
                return;
            }
            if (!s.fallback && live_epoch.load(std::memory_order_acquire) == s.start) {
                if (source != Source::Live) { ++s.mismatch; break; }
                membership[k] = true;
                ++s.admitted;
                return;
            }
            break;
        }
        if (s.fallback) { ++s.stopped; return; }
        s.fallback = 1;
        s.first_min = s.first_max = s.first_sum = active->sequence;
        if (live_epoch.load(std::memory_order_acquire) != s.start) { ++s.stale; }
        else { ++s.missing; }
    }
};

} // namespace asagiri_objects
