// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "host_buffer.h"

#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

int failures = 0;

void expect_true(const char* what, bool value) {
    if (!value) {
        std::fprintf(stderr, "%s: condition is false\n", what);
        failures++;
    }
}

template <typename T> void expect_value(const char* what, T got, T want) {
    if (!(got == want)) {
        std::fprintf(stderr, "%s: value mismatch\n", what);
        failures++;
    }
}

void test_copy_overrides() {
    std::vector<uint8_t> source_bytes = {0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88};
    asagiri_host_buffer_bind bind{};
    bind.stage = 2;
    bind.slot = 7;
    bind.program_address = 0x123456789ABCDEF0ULL;
    bind.size = source_bytes.size();
    bind.data = source_bytes.data();
    asagiri_submission submission{};
    submission.host_buffer_count = 1;
    submission.host_buffers = &bind;

    std::vector<HostBufferOverride> overrides;
    copy_host_overrides(submission, overrides);
    expect_value("copy override count", overrides.size(), size_t{1});
    if (overrides.size() != 1) { return; }
    const HostBufferOverride& entry = overrides[0];
    expect_value("copy override stage", entry.stage, 2u);
    expect_value("copy override slot", entry.slot, 7u);
    expect_value("copy override program address", entry.program_address, uint64_t{0x123456789ABCDEF0ULL});
    expect_value("copy override size", entry.size, uint64_t{8});
    expect_value("copy override byte count", entry.bytes.size(), source_bytes.size());
    for (size_t i = 0; i < source_bytes.size() && i < entry.bytes.size(); ++i) {
        expect_value("copy override byte", entry.bytes[i], source_bytes[i]);
    }

    for (uint8_t& byte : source_bytes) { byte = 0; }
    const std::vector<uint8_t> expected = {0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88};
    if (entry.bytes.size() == expected.size()) {
        for (size_t i = 0; i < expected.size(); ++i) {
            expect_value("copy override byte after source mutation", entry.bytes[i], expected[i]);
        }
    } else {
        expect_true("copy override byte count after source mutation", false);
    }
}

void test_copy_empty() {
    asagiri_submission submission{};
    submission.host_buffer_count = 0;
    submission.host_buffers = nullptr;
    std::vector<HostBufferOverride> overrides;
    copy_host_overrides(submission, overrides);
    expect_true("empty override list copies none", overrides.empty());
}

void test_find_override() {
    std::vector<HostBufferOverride> overrides(2);
    overrides[0].stage = 3;
    overrides[0].slot = 5;
    overrides[0].size = 4;
    overrides[0].bytes = {1, 2, 3, 4};
    overrides[1].stage = 5;
    overrides[1].slot = 3;
    overrides[1].size = 8;
    overrides[1].bytes = {5, 6, 7, 8, 9, 10, 11, 12};

    const HostBufferOverride* match = find_host_override(overrides, 3, 5, 0);
    expect_true("find override match is not NULL", match != nullptr);
    if (match != nullptr) {
        expect_value("find override stage", match->stage, 3u);
        expect_value("find override slot", match->slot, 5u);
        expect_value("find override size", match->size, uint64_t{4});
    }
    const HostBufferOverride* second = find_host_override(overrides, 5, 3, 0);
    expect_true("find override second match is not NULL", second != nullptr);
    if (second != nullptr) {
        expect_value("find override second size", second->size, uint64_t{8});
        expect_value("find override second first byte", second->bytes[0], uint8_t{5});
    }
    expect_true("find override non-matching pair is NULL", find_host_override(overrides, 3, 3, 0) == nullptr);
    expect_true("find override empty list is NULL", find_host_override({}, 0, 0, 0) == nullptr);
}

void test_find_scoped_override() {
    std::vector<HostBufferOverride> overrides(2);
    overrides[0].stage = 1;
    overrides[0].slot = 0;
    overrides[0].program_address = 0xAAAA;
    overrides[0].size = 1;
    overrides[0].bytes = {0x11};
    overrides[1].stage = 1;
    overrides[1].slot = 0;
    overrides[1].program_address = 0xBBBB;
    overrides[1].size = 1;
    overrides[1].bytes = {0x22};

    const HostBufferOverride* first = find_host_override(overrides, 1, 0, 0xAAAA);
    expect_true("find scoped first match is not NULL", first != nullptr);
    if (first != nullptr) {
        expect_value("find scoped first size", first->size, uint64_t{1});
        expect_value("find scoped first byte", first->bytes[0], uint8_t{0x11});
    }
    const HostBufferOverride* second = find_host_override(overrides, 1, 0, 0xBBBB);
    expect_true("find scoped second match is not NULL", second != nullptr);
    if (second != nullptr) {
        expect_value("find scoped second size", second->size, uint64_t{1});
        expect_value("find scoped second byte", second->bytes[0], uint8_t{0x22});
    }
    expect_true("find scoped other program is NULL", find_host_override(overrides, 1, 0, 0xCCCC) == nullptr);
    expect_true("find scoped zero query is NULL", find_host_override(overrides, 1, 0, 0) == nullptr);
}

void test_find_scoped_prefers_exact() {
    std::vector<HostBufferOverride> overrides(2);
    overrides[0].stage = 1;
    overrides[0].slot = 0;
    overrides[0].program_address = 0;
    overrides[0].size = 1;
    overrides[0].bytes = {0x33};
    overrides[1].stage = 1;
    overrides[1].slot = 0;
    overrides[1].program_address = 0xAAAA;
    overrides[1].size = 1;
    overrides[1].bytes = {0x44};

    const HostBufferOverride* exact = find_host_override(overrides, 1, 0, 0xAAAA);
    expect_true("find exact preferred match is not NULL", exact != nullptr);
    if (exact != nullptr) {
        expect_value("find exact preferred size", exact->size, uint64_t{1});
        expect_value("find exact preferred byte", exact->bytes[0], uint8_t{0x44});
    }
    const HostBufferOverride* wildcard = find_host_override(overrides, 1, 0, 0xBBBB);
    expect_true("find wildcard fallback match is not NULL", wildcard != nullptr);
    if (wildcard != nullptr) {
        expect_value("find wildcard fallback size", wildcard->size, uint64_t{1});
        expect_value("find wildcard fallback byte", wildcard->bytes[0], uint8_t{0x33});
    }
}

void test_find_wildcard_only() {
    std::vector<HostBufferOverride> overrides(1);
    overrides[0].stage = 1;
    overrides[0].slot = 0;
    overrides[0].program_address = 0;
    overrides[0].size = 1;
    overrides[0].bytes = {0x55};

    const HostBufferOverride* wildcard = find_host_override(overrides, 1, 0, 0xBBBB);
    expect_true("find wildcard only match is not NULL", wildcard != nullptr);
    if (wildcard != nullptr) {
        expect_value("find wildcard only size", wildcard->size, uint64_t{1});
        expect_value("find wildcard only byte", wildcard->bytes[0], uint8_t{0x55});
    }
    expect_true("find wildcard only non-NULL at zero", find_host_override(overrides, 1, 0, 0) != nullptr);
}

void test_stage_copy_size_policy() {
    HostBufferOverride entry;
    entry.bytes = {0x91, 0x82, 0x73, 0x64};
    std::vector<uint8_t> staged(8, 0xff);
    copy_host_override_bytes(entry, staged.size(), staged.data());
    const std::vector<uint8_t> expected{0x91, 0x82, 0x73, 0x64, 0, 0, 0, 0};
    expect_true("short host override is copied and zero padded", staged == expected);
    std::vector<uint8_t> clipped(2, 0);
    copy_host_override_bytes(entry, clipped.size(), clipped.data());
    expect_true("long host override is clipped to descriptor range",
                clipped == std::vector<uint8_t>({0x91, 0x82}));
}

} // namespace

int main() {
    test_copy_overrides();
    test_copy_empty();
    test_find_override();
    test_find_scoped_override();
    test_find_scoped_prefers_exact();
    test_find_wildcard_only();
    test_stage_copy_size_policy();
    return failures == 0 ? 0 : 1;
}
