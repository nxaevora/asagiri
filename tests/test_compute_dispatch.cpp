// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "increment_fixture.h"
#include "record_counts.h"

#include <algorithm>

using namespace increment;

namespace {
unsigned readback_waits;
PFN_vkWaitForFences wait_fences;

VkResult VKAPI_CALL count_wait(VkDevice dev, uint32_t n, const VkFence* fences, VkBool32 all, uint64_t timeout) {
    ++readback_waits;
    return wait_fences(dev, n, fences, all, timeout);
}
} // namespace

int main() {
    render_test::Fixture f;
    if (!f.init()) { return 1; }
    setup(f);
    auto& bytes = f.memory[kBuffer];
    for (uint32_t i = 0; i < kCount; ++i) {
        const uint32_t input = 100 + i;
        std::memcpy(bytes.data() + i * 4, &input, 4);
    }
    // The second dispatch inherits both bindings and reads the first dispatch's GPU-written SSBO.
    if (!f.submit(commands(true)) || !f.submit(commands(false))) { return 1; }
    // No invocation means no output ownership, even with the previous writable SSBO still bound.
    if (!f.submit({kNvnOpDispatch, 16, 16, 0, 32, 0, 1, 0})) { return 1; }
    const auto range = std::pair<uint64_t, uint64_t>{kBuffer, kBytes};
    if (std::count(f.written.begin(), f.written.end(), range) != 2) {
        std::fprintf(stderr, "missing writable SSBO range on dispatch\n");
        return 1;
    }
    const asagiri_range request{sizeof(request), kVersion, kBuffer, kBytes};
    if (asagiri_range_need_read(f.instance, &request) != ASAGIRI_RESULT_OK) { return 1; }
    for (uint32_t i = 0; i < kCount; ++i) {
        const uint32_t first = (100 + i) * 3 + i + 17;
        const uint32_t expected = first * 3 + i + 17;
        uint32_t actual;
        std::memcpy(&actual, bytes.data() + i * 4, 4);
        if (actual != expected) {
            std::fprintf(stderr, "compute word %u, expected %u, got %u\n", i, expected, actual);
            return 1;
        }
    }
    // Read and transform 64 disjoint input pages in one command buffer.
    constexpr uint32_t base = 0x400000;
    Words batch;
    for (unsigned i = 0; i < 64; ++i) {
        const uint32_t address = base + 4096 * i;
        f.memory[address].assign(4096, uint8_t(i));
        batch.insert(batch.end(), {kNvnOpBindBuffer, 32, 32, 0, 1, kCompute, 0, 0, address, 0, kBytes, 0,
                                   kNvnOpDispatch, 16, 16, 0, kGroups, 1, 1, 0});
    }
    if (!f.submit(batch)) { return 1; }
    // The fixture has waited for submission_done. Count only the readback fence.
    auto& vk = asagiri_test_loader(f.instance);
    wait_fences = vk.waitForFences;
    vk.waitForFences = count_wait;
    const asagiri_range all{sizeof(all), kVersion, ASAGIRI_RANGE_ALL_ADDRESS, ASAGIRI_RANGE_ALL_LENGTH};
    if (asagiri_range_need_read(f.instance, &all) != ASAGIRI_RESULT_OK || readback_waits != 1) { return 1; }
    for (unsigned i = 0; i < 64; ++i) {
        const uint32_t address = base + 4096 * i;
        for (unsigned j = 0; j < kCount; ++j) {
            uint32_t value;
            std::memcpy(&value, f.memory[address].data() + j * 4, 4);
            if (value != 0x01010101u * i * 3 + j + 17) { return 1; }
        }
    }
    return 0;
}
