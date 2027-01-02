// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2027 the NXAevora contributors
#pragma once

#include "op_decode.h"

#include <array>
#include <chrono>

namespace asagiri_op {

// Keep the names and the bounded accumulator in the same order.
#define ASAGIRI_DECODE_FIELDS(X) \
    X(attempts) X(commits) X(failures) X(raw_bytes) X(native_bytes) X(logical) \
    X(buffer) X(texture) X(state) X(program) X(raster) X(draw) X(other) \
    X(physical) X(side_entries) X(run_headers) X(arena_requested) X(arena_padded) \
    X(temp_copy_bytes) X(reserve_growth) X(append_growth) X(record_expanded) \
    X(probed) X(bypass) X(bypass_bytes) X(probed_bytes) X(reused_bytes) X(evictions) \
    X(distance_1) X(distance_2_4) X(distance_5_16) X(distance_older) X(verify_ns) X(copy_ns)

struct DecodeDiag {
#define FIELD(name) uint64_t name = 0;
    ASAGIRI_DECODE_FIELDS(FIELD)
#undef FIELD
    bool saturated = false;

    void add(const DecodeDiag& d) noexcept {
        auto sum = [&](uint64_t& dst, uint64_t value) {
            if (value > UINT64_MAX - dst) {
                saturated = true;
                dst = UINT64_MAX;
            } else {
                dst += value;
            }
        };
#define FIELD(name) sum(name, d.name);
        ASAGIRI_DECODE_FIELDS(FIELD)
#undef FIELD
        saturated |= d.saturated;
    }

    template<class F> void visit(F emit) const {
#define FIELD(name) emit(#name, name);
        ASAGIRI_DECODE_FIELDS(FIELD)
#undef FIELD
    }

    bool reconciled() const noexcept {
        return attempts == commits + failures && attempts == probed + bypass &&
               logical == physical + side_entries - run_headers &&
               logical == buffer + texture + state + program + raster + draw + other;
    }
};
#undef ASAGIRI_DECODE_FIELDS

// One submit owner, one FIFO. Only complete validated lists enter the ring.
// Every eligible occurrence occupies a slot, even a hit. Search newest first.
struct DecodeProbe {
    using Clock = std::chrono::steady_clock;
    static constexpr size_t limit = 16 * 1024;
    struct Entry {
        uint64_t ordinal;
        uint32_t version;
        bool texture_runs;
        size_t length;
        uint8_t bytes[limit];
    };
    std::array<Entry, 16> entries;
    size_t next = 0, count = 0;
    uint64_t ordinal = 0;

    void observe(DecodeDiag& d, const void* data, size_t length, uint32_t version,
                 bool texture_runs, bool valid) noexcept {
        if (++ordinal == 0) { count = next = 0; }
        if (!valid || !data || !length || length > limit) {
            ++d.bypass;
            if (length > UINT64_MAX - d.bypass_bytes) {
                d.saturated = true;
                d.bypass_bytes = UINT64_MAX;
            } else {
                d.bypass_bytes += length;
            }
            return;
        }
        ++d.probed;
        d.probed_bytes += length;
        const auto start = Clock::now();
        for (size_t i = 0; i < count; ++i) {
            const auto& e = entries[(next + entries.size() - i - 1) % entries.size()];
            if (e.length != length || e.version != version || e.texture_runs != texture_runs ||
                std::memcmp(e.bytes, data, length)) { continue; }
            const auto gap = ordinal - e.ordinal;
            if (gap == 1) { ++d.distance_1; }
            else if (gap <= 4) { ++d.distance_2_4; }
            else if (gap <= 16) { ++d.distance_5_16; }
            else { ++d.distance_older; }
            d.reused_bytes += length;
            break;
        }
        const auto verified = Clock::now();
        auto& e = entries[next];
        e.ordinal = ordinal;
        e.length = length;
        e.version = version;
        e.texture_runs = texture_runs;
        std::memcpy(e.bytes, data, length);
        next = (next + 1) % entries.size();
        if (count == entries.size()) { ++d.evictions; }
        else { ++count; }
        d.copy_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - verified).count();
        d.verify_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(verified - start).count();
    }
};

bool append_counted(const uint8_t*, size_t, DecodedStream&, std::string&, uint64_t*, bool, DecodeDiag&);

} // namespace asagiri_op
