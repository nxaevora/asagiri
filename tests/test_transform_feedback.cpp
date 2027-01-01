// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "render_fixture.h"
#include "record_counts.h"
#include "xfb_shaders.h"

#include <algorithm>
#include <array>
#include <bit>

namespace {

using namespace asagiri_op;
using namespace render_test;
using Words = std::vector<uint32_t>;

constexpr uint32_t kVersion = ASAGIRI_INTERFACE_VERSION;
constexpr uint32_t kCapture = 0x1000, kDisplay = 0x2000, kTarget = 0x3000, kPoints = 0x4000;
constexpr uint32_t kSource = 0x200000, kOutput = 0x300100, kControl = 0x310100, kColor = 0x400000;
constexpr uint32_t kSide = 16, kStride = 8;
constexpr float kPositions[][2] = {{-1, 1}, {1, 1}, {1, -1}, {-1, 1}, {1, -1}, {-1, -1}};
constexpr uint32_t kBytes = sizeof(kPositions);
constexpr asagiri_binding_layout kXfb{sizeof(kXfb), kVersion, 0, 0, 0, sizeof(asagiri_binding_entry), 1, 1};
constexpr asagiri_binding_layout kMulti{sizeof(kMulti), kVersion, 0, 0, 0, sizeof(asagiri_binding_entry), 1, 7};
constexpr asagiri_binding_layout kVs{sizeof(kVs), kVersion, 0, 0, 0, sizeof(asagiri_binding_entry), 1, 0};
constexpr asagiri_binding_layout kFs{sizeof(kFs), kVersion, 1, 1, 0, sizeof(asagiri_binding_entry), 0, 1};

void setup(Fixture& f) {
    for (uint32_t id : {kCapture, kDisplay, kPoints}) {
        auto& p = f.programs[id];
        p.size = sizeof(p);
        p.version = kVersion;
        p.set_ns = 1;
        p.stage_mask = id == kCapture ? 1 : 3;
    }
    auto& rt = f.textures[kTarget];
    rt.size = sizeof(rt);
    rt.version = kVersion;
    rt.address = kColor;
    rt.target = 1;
    rt.format = 0x25; // RGBA8 UNORM
    rt.width = rt.height = kSide;
    rt.depth = rt.samples = rt.levels = rt.block_width = rt.block_height = 1;
    rt.bytes_per_block = 4;
    rt.dim = 2;
    rt.linear_stride = kSide * 4;
    rt.layer_stride = rt.storage_size = kSide * rt.linear_stride;
    for (uint32_t i = 0; i < 4; ++i) { rt.swizzle[i] = 2 + i; }
    f.memory[kColor].resize(rt.storage_size);
    f.memory[kSource].resize(kBytes);
    std::memcpy(f.memory[kSource].data(), kPositions, kBytes);
    f.memory[kOutput].resize(kBytes, 0xcd);
    f.memory[kControl].resize(20, 0xcd);
}

uint32_t bits(float f) { return std::bit_cast<uint32_t>(f); }

struct Commands {
    Words list;

    void append(uint32_t op, const Words& raw, const Words& native = {}) {
        const auto r = uint32_t(raw.size() * 4), n = uint32_t(native.size() * 4);
        list.insert(list.end(), {op, r + n, r, n});
        list.insert(list.end(), raw.begin(), raw.end());
        list.insert(list.end(), native.begin(), native.end());
    }

    void buffer(uint32_t kind, uint32_t address, uint32_t slot = 0, uint32_t bytes = kBytes) {
        append(kNvnOpBindBuffer, {kind, 0, slot, 0, address, 0, bytes, 0}, {kNativeVersion, 24, 0, 0, 0, 0});
    }

    void pass(uint32_t id) {
        const bool capture = id != kDisplay;
        Words targets(512 / 4);
        if (!capture) {
            targets[0] = 1;
            targets[2] = kTarget;
            targets[4] = 1;
        }
        append(kNvnOpSetRenderTargets, targets);
        append(kNvnOpSetViewport, {0, 0, 0, bits(kSide), bits(kSide), 0});
        append(kNvnOpSetScissor, {0, 0, 0, kSide, kSide, 0});
        append(kNvnOpSetRaster, {1, capture, 0, 0}, {kNativeVersion, 16, 1, capture}); // DISCARD

        const uint32_t mask = id == kCapture ? 1 : 3;
        Words program{id, 0, 1, 0, mask, mask, 0, 0};
        // nvn_program_xfb_words: stream zero captures either XY or three outputs (XYZ, X, X).
        if (id == kPoints) {
            program.insert(program.end(), {0x200301c0, 0, 3, 12, 0x20010a00, 0x222120,
                                           0x200301c4, 0, 1, 4, 0x20010a20, 0x24,
                                           0x200301c8, 0, 1, 4, 0x20010a40, 0x28,
                                           0x200301cc, 0, 0, 0});
        } else if (capture) {
            program.insert(program.end(), {0x200301c0, 0, 2, kStride, 0x20010a00, 0x2120,
                                           0x200301c4, 0, 0, 0, 0x200301c8, 0, 0, 0, 0x200301cc, 0, 0, 0});
        }
        program[6] = uint32_t(program.size() - 8);
        program.resize(744 / 4);
        // The engine emits a native header with no stage records for graphics.
        append(kNvnOpBindProgram, program, {kNativeVersion, 40, id, 0, 1, mask, 1, 0, mask, 0});
        buffer(2, capture ? kSource : kOutput);
        Words stream{1, kStride};
        stream.resize(136 / 4);
        append(kNvnOpBindVertexStream, stream);
        Words attrib{1};
        attrib.resize(72 / 4);
        append(kNvnOpBindVertexAttrib, attrib, {kNativeVersion, 24, 1, 0x16, 0, 0});
    }

    void draw(uint32_t first, uint32_t count, uint32_t mode = 4) {
        append(kNvnOpDraw, {0, mode, 0, count, 0, 0, first, 0, 0, 1});
    }

    void feedback(uint32_t kind, uint32_t address) {
        append(kNvnOpTransformFeedback, {kind, 0, address, 0});
    }
};

bool written(const Fixture& f, uint64_t address, uint32_t length) {
    // Adjacent words can be published together or in separate callback ranges.
    for (uint64_t at = address; at < address + length; at += 4) {
        if (!std::any_of(f.written.begin(), f.written.end(), [at](auto span) {
                return span.first <= at && at + 4 <= span.first + span.second;
            })) {
            std::fprintf(stderr, "missing transform feedback ownership at 0x%llx\n", static_cast<unsigned long long>(at));
            return false;
        }
    }
    return true;
}

bool read(Fixture& f, uint32_t address, uint32_t length) {
    const asagiri_range range{sizeof(range), kVersion, address, length};
    return asagiri_range_need_read(f.instance, &range) == ASAGIRI_RESULT_OK;
}

bool counters(Fixture& f, const std::array<uint32_t, 5>& expected) {
    // Begin writes the stride. Pause and End write four byte counts at offsets 4..16.
    if (!written(f, kControl + 4, 16) || !read(f, kControl, 20)) { return false; }
    for (size_t i = 0; i < expected.size(); ++i) {
        uint32_t actual;
        std::memcpy(&actual, f.memory[kControl].data() + 4 * i, 4);
        if (actual != expected[i]) {
            std::fprintf(stderr, "XFB control word %zu expected %u, got %u\n", i, expected[i], actual);
            return false;
        }
    }
    return true;
}

bool verify(Fixture& f) {
    if (f.pixels.size() != kSide * kSide * 4 || !read(f, kOutput, kBytes)) { return false; }
    for (size_t i = 0; i < std::size(kPositions); ++i) {
        const float expected[] = {kPositions[i][0] * 0.5f + 0.25f, kPositions[i][1] * 0.5f};
        if (std::memcmp(f.memory[kOutput].data() + kStride * i, expected, kStride)) {
            std::fprintf(stderr, "unexpected transform feedback vertex %zu\n", i);
            return false;
        }
    }
    // The equal-weight blend places the quad at x = [-0.25, 0.75], y = [-0.5, 0.5].
    for (uint32_t y = 0; y < kSide; ++y) {
        for (uint32_t x = 0; x < kSide; ++x) {
            const bool inside = x >= 6 && x < 14 && y >= 4 && y < 12;
            const std::array<uint8_t, 4> expected{0, uint8_t(inside ? 255 : 0), 0, 255};
            if (std::memcmp(&f.pixels[4 * (y * kSide + x)], expected.data(), 4)) {
                std::fprintf(stderr, "unexpected skinned pixel at (%u,%u)\n", x, y);
                return false;
            }
        }
    }
    return true;
}

int run(bool split, bool hazards = false, bool pause = false) {
    Fixture f;
    if (!f.init()) { return 1; }
    if (!f.ctx.transformFeedback) { return 77; }
    setup(f);
    f.program_shaders[{kCapture, 0}] = {sizeof(asagiri_shader), kVersion, kCaptureVertex,
                                        std::size(kCaptureVertex), &kXfb, sizeof(kXfb)};
    f.shaders[0] = {sizeof(asagiri_shader), kVersion, kSkinnedVertex, std::size(kSkinnedVertex), &kVs, sizeof(kVs)};
    f.shaders[1] = {sizeof(asagiri_shader), kVersion, kSkinnedFragment, std::size(kSkinnedFragment), &kFs, sizeof(kFs)};
    Commands capture;
    capture.pass(kCapture);
    if (hazards) {
        observe(f.instance);
        for (unsigned i = 0; i < 16; ++i) {
            const uint32_t address = kOutput + i * 256;
            f.memory[address].resize(kBytes);
            capture.buffer(3, address);
            capture.feedback(0, 0);
            capture.draw(3, 3);
            capture.feedback(1, 0);
        }
        // Overwrite the first capture, then immediately consume the second writer's vertices.
        capture.buffer(3, kOutput);
        capture.feedback(0, 0);
        capture.draw(0, 6);
        capture.feedback(1, 0);
        capture.pass(kDisplay);
        capture.append(kNvnOpClearColor, {0, 15, 0, 0, 0, bits(1)});
        capture.draw(0, 6);
        // Two capture scopes, then the color clear and the dependent vertex fetch.
        if (!f.submit(capture.list, kTarget) || counts.begin != 4 || counts.end != 4 ||
            counts.feedback_barriers != 2 || counts.in_pass_barriers) {
            std::fprintf(stderr, "capture scopes %u/%u barriers %u\n", counts.begin, counts.end, counts.feedback_barriers);
            return 1;
        }
        return verify(f) ? 0 : 1;
    }
    static VkBuffer initial, resumed;
    if (pause) {
        auto& vk = asagiri_test_loader(f.instance);
        static PFN_vkCmdBeginTransformFeedbackEXT begin;
        begin = vk.cmdBeginTransformFeedbackEXT;
        initial = resumed = {};
        vk.cmdBeginTransformFeedbackEXT = [](VkCommandBuffer cb, uint32_t first, uint32_t count,
                                              const VkBuffer* buffers, const VkDeviceSize* offsets) {
            (initial ? resumed : initial) = buffers[0];
            begin(cb, first, count, buffers, offsets);
        };
    }
    capture.buffer(3, kOutput);
    capture.feedback(0, kControl); // Begin
    capture.draw(0, 3);
    if (pause && !split) {
        capture.feedback(2, kControl);
        capture.feedback(3, kControl);
    } else if (pause) {
        capture.feedback(2, 0);
        if (!f.submit(capture.list)) { return 1; }
        asagiri_test_wait_retired(f.instance);
        Commands other;
        other.append(kNvnOpClearBuffer, {kControl + 64, 0, 4, 0, 0, 0});
        for (unsigned i = 0; i < 26; ++i) {
            if (!f.submit(other.list)) { return 1; }
            asagiri_test_wait_retired(f.instance);
        }
        capture.list.clear();
        capture.feedback(3, 0);
    } else if (split) {
        capture.feedback(2, kControl); // Pause with byte reports
        if (!f.submit(capture.list) || !written(f, kControl, 4) || !written(f, kOutput, 24) ||
            !counters(f, {kStride, 24, 0, 0, 0})) { return 1; }
        f.written.clear();
        capture.list.clear();
        capture.feedback(3, 0); // Resume keeps the stream offset and prior bindings.
    }
    capture.draw(3, 3);
    capture.feedback(1, kControl); // End
    Commands display;
    display.pass(kDisplay);
    display.append(kNvnOpClearColor, {0, 15, 0, 0, 0, bits(1)});
    display.draw(0, 6);
    // Exercise both direct XFB -> vertex fetch in one command buffer and a later submission.
    if (!split) { capture.list.insert(capture.list.end(), display.list.begin(), display.list.end()); }
    if (!f.submit(capture.list, split ? 0 : kTarget) || (!split && !written(f, kControl, 4)) ||
        !written(f, kOutput + (split ? 24 : 0), split ? 24 : kBytes) ||
        !counters(f, {kStride, kBytes, 0, 0, 0})) { return 1; }
    if (pause && split && (!initial || !resumed || initial == resumed)) {
        std::fprintf(stderr, "resume retained a recyclable counter buffer\n");
        return 1;
    }
    const auto& guest = f.memory.at(kOutput);
    if (!std::all_of(guest.begin(), guest.end(), [](uint8_t b) { return b == 0xcd; })) {
        std::fprintf(stderr, "reading transform feedback counts also changed the guest vertices\n");
        return 1;
    }

    if (split && !f.submit(display.list, kTarget)) { return 1; }
    return verify(f) ? 0 : 1;
}

int deferred_controls() {
    Fixture f;
    if (!f.init()) { return 1; }
    if (!f.ctx.transformFeedback) { return 77; }
    setup(f);
    f.program_shaders[{kCapture, 0}] = {sizeof(asagiri_shader), kVersion, kCaptureVertex,
                                        std::size(kCaptureVertex), &kXfb, sizeof(kXfb)};
    observe(f.instance);
    auto& vk = asagiri_test_loader(f.instance);
    static PFN_vkCmdUpdateBuffer update;
    static PFN_vkCmdCopyBuffer copy;
    static PFN_vkCmdPipelineBarrier barrier;
    static unsigned strides, reports, dependencies, misplaced;
    update = vk.cmdUpdateBuffer;
    copy = vk.cmdCopyBuffer;
    barrier = vk.cmdPipelineBarrier;
    vk.cmdUpdateBuffer = [](VkCommandBuffer cb, VkBuffer dst, VkDeviceSize offset, VkDeviceSize size, const void* data) {
        if (size == 4) {
            ++strides;
            if (counts.open || !counts.end) { ++misplaced; }
        }
        update(cb, dst, offset, size, data);
    };
    vk.cmdCopyBuffer = [](VkCommandBuffer cb, VkBuffer src, VkBuffer dst, uint32_t n, const VkBufferCopy* regions) {
        for (uint32_t i = 0; i < n; ++i) {
            if (regions[i].size == 16) {
                ++reports;
                if (counts.open || !counts.end) { ++misplaced; }
            }
        }
        copy(cb, src, dst, n, regions);
    };
    vk.cmdPipelineBarrier = [](VkCommandBuffer cb, VkPipelineStageFlags src, VkPipelineStageFlags dst,
                               VkDependencyFlags flags, uint32_t n, const VkMemoryBarrier* mem, uint32_t b,
                               const VkBufferMemoryBarrier* buffers, uint32_t i, const VkImageMemoryBarrier* images) {
        if (src == VK_PIPELINE_STAGE_TRANSFORM_FEEDBACK_BIT_EXT && dst == VK_PIPELINE_STAGE_TRANSFER_BIT) {
            ++dependencies;
        }
        barrier(cb, src, dst, flags, n, mem, b, buffers, i, images);
    };
    Commands list;
    list.pass(kCapture);
    for (unsigned i = 0; i < 8; ++i) {
        const auto address = kControl + i * 32;
        f.memory[address].resize(20);
        f.memory[kOutput + i * 256].resize(kBytes);
        list.buffer(3, kOutput + i * 256);
        list.feedback(0, address);
        list.draw(0, 6);
        list.feedback(1, address);
    }
    if (!f.submit(list.list) || counts.begin != 1 || counts.end != 1 || counts.in_pass_barriers ||
        dependencies != 1 || strides != 8 || reports != 8 || misplaced) {
        std::fprintf(stderr, "deferred scopes %u/%u dependencies %u strides %u copies %u misplaced %u\n",
                     counts.begin, counts.end, dependencies, strides, reports, misplaced);
        return 1;
    }
    for (unsigned i = 0; i < 8; ++i) {
        const auto address = kControl + i * 32;
        if (!read(f, address, 20)) { return 1; }
        const uint32_t expected[] = {kStride, kBytes, 0, 0, 0};
        if (std::memcmp(f.memory[address].data(), expected, sizeof(expected))) { return 1; }
    }
    counts = {};
    list.list.clear();
    for (unsigned i = 0; i < 2; ++i) {
        list.buffer(3, kOutput + i * 256);
        list.feedback(0, kControl);
        list.draw(0, 3 + i * 3);
        list.feedback(1, kControl);
    }
    if (!f.submit(list.list) || counts.begin != 2 || !counts.transfer_dependencies ||
        !counters(f, {kStride, kBytes, 0, 0, 0})) {
        std::fprintf(stderr, "control reuse was not ordered\n");
        return 1;
    }
    counts = {};
    list.list.clear();
    list.buffer(2, kSource);
    list.buffer(3, kOutput);
    list.feedback(0, kControl);
    list.draw(0, 6);
    list.feedback(1, kControl);
    // The next capture consumes the byte count as vertex data, with a fresh counter slice.
    list.buffer(2, kControl + 4, 0, 16);
    list.buffer(3, kOutput + 256);
    list.feedback(0, 0);
    list.draw(0, 2, 1);
    list.feedback(1, 0);
    if (!f.submit(list.list) || counts.begin != 2 || !counts.transfer_dependencies || counts.in_pass_barriers) {
        std::fprintf(stderr, "draw missed pending control bytes\n");
        return 1;
    }
    return 0;
}

int controls() {
    Fixture f;
    if (!f.init()) { return 1; }
    if (!f.ctx.transformFeedback) { return 77; }
    setup(f);
    observe(f.instance);
    count<&RecordCounts::device_buffers>(asagiri_test_loader(f.instance).createBuffer);
    Commands control;
    control.pass(kCapture);
    control.feedback(0, kControl);
    control.feedback(1, kControl);
    // Resuming from the just-written control must order the two transfers even without a draw.
    control.feedback(3, kControl);
    control.feedback(2, 0);
    for (int i = 0; i < 2; ++i) {
        counts = {};
        if (!f.submit(control.list) || counts.global_barriers || !counts.transfer_dependencies ||
            (i && counts.device_buffers)) {
            std::fprintf(stderr, "control barriers %u dependencies %u buffers %u\n",
                         counts.global_barriers, counts.transfer_dependencies, counts.device_buffers);
            return 1;
        }
        asagiri_test_wait_retired(f.instance);
    }
    Commands end_resume;
    end_resume.feedback(0, 0);
    end_resume.feedback(1, kControl);
    end_resume.feedback(3, kControl);
    counts = {};
    if (!f.submit(end_resume.list) || counts.transfer_dependencies != 1) {
        std::fprintf(stderr, "missing End to Resume dependency\n");
        return 1;
    }
    return 0;
}

int points() {
    Fixture f;
    if (!f.init()) { return 1; }
    if (!f.ctx.transformFeedback) { return 77; }
    setup(f);
    // The fragment stage remains bound during discard. Each point emits XYZ and two independent scalars.
    f.shaders[0] = {sizeof(asagiri_shader), kVersion, kPointsVertex, std::size(kPointsVertex), &kMulti, sizeof(kMulti)};
    f.shaders[1] = {sizeof(asagiri_shader), kVersion, kSkinnedFragment, std::size(kSkinnedFragment), &kFs, sizeof(kFs)};
    constexpr uint32_t address[] = {kOutput, kOutput + 0x100, kOutput + 0x200};
    constexpr uint32_t stride[] = {12, 4, 4};
    constexpr uint32_t count = std::size(kPositions);
    Commands capture;
    capture.pass(kPoints);
    for (uint32_t slot = 0; slot < 3; ++slot) {
        const uint32_t bytes = count * stride[slot];
        f.memory[address[slot]].assign(bytes, 0xcd);
        capture.buffer(3, address[slot], slot, bytes);
    }
    capture.feedback(0, kControl);
    capture.draw(0, count, 0); // POINTS
    capture.feedback(1, kControl);
    if (!f.submit(capture.list) || !written(f, kControl, 4) || !counters(f, {12, 72, 24, 24, 0})) { return 1; }
    for (uint32_t slot = 0; slot < 3; ++slot) {
        const uint32_t bytes = count * stride[slot];
        if (!written(f, address[slot], bytes) || !read(f, address[slot], bytes)) { return 1; }
        for (uint32_t i = 0; i < count; ++i) {
            const auto [x, y] = kPositions[i];
            const float z = float(i + 1) * 0.125f;
            const float expected[][3] = {{x, y, z}, {x + z}, {y - z}};
            if (std::memcmp(f.memory[address[slot]].data() + i * stride[slot], expected[slot], stride[slot])) {
                std::fprintf(stderr, "unexpected transform feedback point %u in slot %u\n", i, slot);
                return 1;
            }
        }
    }
    return 0;
}

} // namespace

int main() {
    if (const int result = run(false, true)) { return result; }
    if (const int result = run(false)) { return result; }
    if (const int result = run(true)) { return result; }
    if (const int result = run(true, false, true)) { return result; }
    if (const int result = run(false, false, true)) { return result; }
    if (const int result = deferred_controls()) { return result; }
    if (const int result = controls()) { return result; }
    return points();
}
