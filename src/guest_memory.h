// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#pragma once

#include "asagiri/asagiri.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace asagiri_mem {

inline constexpr uint64_t kGuestPageBytes = 4096;
inline constexpr uint64_t kGuestPageMask = kGuestPageBytes - 1;

namespace detail {

// A virtual pool can cross discontiguous host pages. Only use memory_find on the submission thread.
inline bool copy_guest_range(const asagiri_callbacks& cb, void* user, uint64_t gva, void* dst, uint64_t length,
                             bool allow_holes, bool* mapped = nullptr) {
    if (mapped) { *mapped = false; }
    if (!cb.memory_find || !dst || !gva || !length || length > UINT64_MAX - gva || length > SIZE_MAX) { return false; }
    if (void* direct = cb.memory_find(user, gva, length)) {
        std::memcpy(dst, direct, static_cast<size_t>(length));
        if (mapped) { *mapped = true; }
        return true;
    }
    auto* out = static_cast<uint8_t*>(dst);
    bool any_mapped = false;
    while (length != 0) {
        const auto step = static_cast<size_t>(std::min(length, kGuestPageBytes - (gva & kGuestPageMask)));
        if (void* page = cb.memory_find(user, gva, step)) {
            std::memcpy(out, page, step);
            any_mapped = true;
        } else if (allow_holes) {
            std::memset(out, 0, step);
        } else {
            return false;
        }
        out += step;
        gva += step;
        length -= step;
    }
    if (mapped) { *mapped = any_mapped; }
    return true;
}

} // namespace detail

// Sparse buffer reads succeed even if every page reads as zero. Report actual mappings separately.
inline bool copy_from_guest(const asagiri_callbacks& cb, void* user, uint64_t gva, void* dst, uint64_t length,
                            bool* mapped = nullptr) {
    return detail::copy_guest_range(cb, user, gva, dst, length, true, mapped);
}

// Require the entire span to be readable. Discard the destination on failure.
inline bool copy_from_guest_strict(const asagiri_callbacks& cb, void* user, uint64_t gva, void* dst, uint64_t length) {
    return detail::copy_guest_range(cb, user, gva, dst, length, false);
}

// Non-cryptographic fingerprint for guest dirty-page checks.
struct Digest128 {
    uint64_t lo = 0;
    uint64_t hi = 0;
    bool operator==(const Digest128&) const = default;
};

inline Digest128 hash_bytes_128(const uint8_t* p, size_t n) {
    uint64_t h0 = 0x9e3779b97f4a7c15ull ^ static_cast<uint64_t>(n);
    uint64_t h1 = 0xbf58476d1ce4e5b9ull ^ (static_cast<uint64_t>(n) << 32);
    size_t i = 0;
    if (n >= 64) {
        uint64_t h2 = 0x94d049bb133111ebull, h3 = 0x2545f4914f6cdd1dull;
        auto mix = [](uint64_t h, uint64_t a, uint64_t b) {
            h = (h ^ a) * 0x9e3779b185ebca87ull;
            h = (std::rotl(h, 27) + b) * 0xc2b2ae3d27d4eb4full;
            return h ^ (h >> 31);
        };
        for (; n - i >= 64; i += 64) {
            uint64_t words[8];
            std::memcpy(words, p + i, sizeof(words));
            h0 = mix(h0, words[0], words[4]);
            h1 = mix(h1, words[1], words[5]);
            h2 = mix(h2, words[2], words[6]);
            h3 = mix(h3, words[3], words[7]);
        }
        h0 += std::rotl(h2, 17) ^ std::rotl(h3, 41);
        h1 += std::rotl(h3, 23) ^ std::rotl(h2, 37);
    }
    for (; n - i >= 16; i += 16) {
        uint64_t w0 = 0;
        uint64_t w1 = 0;
        std::memcpy(&w0, p + i, 8);
        std::memcpy(&w1, p + i + 8, 8);
        h0 = (h0 ^ w0) * 0x9e3779b185ebca87ull;
        h0 ^= h0 >> 31;
        h1 = (h1 ^ w1) * 0xc2b2ae3d27d4eb4full;
        h1 ^= h1 >> 29;
        h0 += h1;
    }
    for (; i < n; ++i) {
        h0 = (h0 ^ p[i]) * 0x100000001b3ull;
        h1 = (h1 ^ (static_cast<uint64_t>(p[i]) << ((i & 7u) * 8u))) * 0x94d049bb133111ebull;
    }
    h0 ^= h0 >> 33;
    h0 *= 0xff51afd7ed558ccdull;
    h0 ^= h0 >> 33;
    h1 ^= h1 >> 30;
    h1 *= 0xc4ceb9fe1a85ec53ull;
    h1 ^= h1 >> 31;
    return {h0, h1};
}

} // namespace asagiri_mem
