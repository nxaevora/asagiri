// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#pragma once

#include "asagiri/asagiri.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#endif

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

namespace detail {
inline Digest128 finish_digest(uint64_t h0, uint64_t h1) {
    h0 ^= h0 >> 33;
    h0 *= 0xff51afd7ed558ccdull;
    h0 ^= h0 >> 33;
    h1 ^= h1 >> 30;
    h1 *= 0xc4ceb9fe1a85ec53ull;
    h1 ^= h1 >> 31;
    return {h0, h1};
}
} // namespace detail

// These fingerprints never leave the process. Choose the same implementation for
// all callers for the lifetime of the cache.
#if defined(__x86_64__) || defined(_M_X64)
namespace detail {
inline bool avx2_supported() {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_cpu_supports("avx2");
#else
    int info[4];
    __cpuidex(info, 1, 0);
    if (!(info[2] & (1 << 27)) || (_xgetbv(0) & 6) != 6) { return false; }
    __cpuidex(info, 7, 0);
    return (info[1] & (1 << 5)) != 0;
#endif
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2"), always_inline))
#endif
inline size_t hash_stripes(const uint8_t* p, size_t n, uint64_t& h0, uint64_t& h1) {
    const auto primes = _mm256_set_epi64x(0x2545f4914f6cdd1d, 0x165667b19e3779f9,
                                          0x27d4eb2fc2b2ae63, 0x517cc1b727220a95);
    // Vary the secret by stripe. A fixed secret and additive accumulators
    // alone would make exchanging two 128-byte stripes invisible.
    auto secret = primes;
    __m256i lanes[4]{};
    size_t i = 0;
    for (; n - i >= 128; i += 128) {
        for (unsigned j = 0; j < 4; ++j) {
            const auto data = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i + j * 32));
            const auto x = _mm256_xor_si256(data, secret);
            const auto product = _mm256_mul_epu32(x, _mm256_srli_epi64(x, 32));
            const auto swapped = _mm256_shuffle_epi32(data, 0x4e);
            lanes[j] = _mm256_add_epi64(_mm256_add_epi64(lanes[j], product), swapped);
        }
        secret = _mm256_add_epi64(secret, primes);
    }
    uint64_t words[16];
    std::memcpy(words, lanes, sizeof(words));
    for (auto w : words) {
        h0 = std::rotl(h0 ^ w, 27) * 0x9e3779b185ebca87ull;
        h1 = std::rotl(h1 + w, 31) * 0xc2b2ae3d27d4eb4full;
    }
    return i;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2"), noinline))
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
inline size_t hash_blocks(const uint8_t* p, size_t n, uint64_t& h0, uint64_t& h1) {
    return hash_stripes(p, n, h0, h1);
}

// Keep the AVX2 ABI boundary outside the page loop, including on Win64.
template<class Page>
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2"), noinline))
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
inline void hash_blocks_batch(Page* pages, size_t count) {
    static_assert(kGuestPageBytes % 128 == 0);
    for (size_t i = 0; i < count; ++i) {
        uint64_t h0 = 0x9e3779b97f4a7c15ull ^ kGuestPageBytes;
        uint64_t h1 = 0xbf58476d1ce4e5b9ull ^ (uint64_t{kGuestPageBytes} << 32);
        hash_stripes(pages[i].host, kGuestPageBytes, h0, h1);
        pages[i].computed = finish_digest(h0, h1);
    }
}
} // namespace detail
#endif

inline Digest128 hash_bytes_128(const uint8_t* p, size_t n) {
    uint64_t h0 = 0x9e3779b97f4a7c15ull ^ static_cast<uint64_t>(n);
    uint64_t h1 = 0xbf58476d1ce4e5b9ull ^ (static_cast<uint64_t>(n) << 32);
    size_t i = 0;
#if defined(__x86_64__) || defined(_M_X64)
    static const bool has_avx2 = detail::avx2_supported();
    if (n >= 256 && has_avx2) { i = detail::hash_blocks(p, n, h0, h1); }
#endif
    if (!i && n >= 64) {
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
    return detail::finish_digest(h0, h1);
}

template<class Page>
inline void hash_pages_128(Page* pages, size_t count) {
#if defined(__x86_64__) || defined(_M_X64)
    static const bool has_avx2 = detail::avx2_supported();
    if (has_avx2) { return detail::hash_blocks_batch(pages, count); }
#endif
    for (size_t i = 0; i < count; ++i) { pages[i].computed = hash_bytes_128(pages[i].host, kGuestPageBytes); }
}

} // namespace asagiri_mem
