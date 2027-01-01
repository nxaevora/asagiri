// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "op_decode.h"
#include "vk_mock.h"
#include "vk_record.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace op = asagiri_op;
namespace vkr = asagiri_vk;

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

void expect_decode_ok(const char* what, const op::DecodeResult& result) {
    if (result.code != op::DecodeResultCode::Ok) {
        std::fprintf(stderr, "%s: decode failed: %s\n", what, result.error.c_str());
        failures++;
    }
}

void expect_record_ok(const char* what, const vkr::VkRecordResult& result) {
    if (result.code != vkr::VkRecordResultCode::Ok) {
        std::fprintf(stderr, "%s: record failed: %s\n", what, result.error.c_str());
        failures++;
    }
}

void expect_record_error(const char* what, const vkr::VkRecordResult& result, vkr::VkRecordResultCode code,
                         const char* text1 = nullptr, const char* text2 = nullptr) {
    if (result.code != code) {
        std::fprintf(stderr, "%s: result code %u is not %u (%s)\n", what, static_cast<unsigned>(result.code),
                     static_cast<unsigned>(code), result.error.c_str());
        failures++;
    }
    if (text1 != nullptr && result.error.find(text1) == std::string::npos) {
        std::fprintf(stderr, "%s: error text does not contain %s: %s\n", what, text1, result.error.c_str());
        failures++;
    }
    if (text2 != nullptr && result.error.find(text2) == std::string::npos) {
        std::fprintf(stderr, "%s: error text does not contain %s: %s\n", what, text2, result.error.c_str());
        failures++;
    }
}

void put_u16(std::vector<uint8_t>& out, size_t offset, uint16_t value) {
    out[offset] = static_cast<uint8_t>(value & 0xFFu);
    out[offset + 1] = static_cast<uint8_t>((value >> 8) & 0xFFu);
}

void put_u32(std::vector<uint8_t>& out, size_t offset, uint32_t value) {
    out[offset] = static_cast<uint8_t>(value & 0xFFu);
    out[offset + 1] = static_cast<uint8_t>((value >> 8) & 0xFFu);
    out[offset + 2] = static_cast<uint8_t>((value >> 16) & 0xFFu);
    out[offset + 3] = static_cast<uint8_t>((value >> 24) & 0xFFu);
}

void put_u64(std::vector<uint8_t>& out, size_t offset, uint64_t value) {
    put_u32(out, offset, static_cast<uint32_t>(value & 0xFFFFFFFFu));
    put_u32(out, offset + 4, static_cast<uint32_t>(value >> 32));
}

void put_f32(std::vector<uint8_t>& out, size_t offset, float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    put_u32(out, offset, bits);
}

float bits_to_float(uint32_t bits) {
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

void append_u32(std::vector<uint8_t>& out, uint32_t value) {
    out.push_back(static_cast<uint8_t>(value & 0xFFu));
    out.push_back(static_cast<uint8_t>((value >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>((value >> 16) & 0xFFu));
    out.push_back(static_cast<uint8_t>((value >> 24) & 0xFFu));
}

void append_entry(std::vector<uint8_t>& list, uint32_t code, const std::vector<uint8_t>& legacy,
                  const std::vector<uint8_t>& native) {
    const uint32_t raw_bytes = static_cast<uint32_t>(legacy.size());
    const uint32_t native_bytes = static_cast<uint32_t>(native.size());
    append_u32(list, code);
    append_u32(list, raw_bytes + native_bytes);
    append_u32(list, raw_bytes);
    append_u32(list, native_bytes);
    list.insert(list.end(), legacy.begin(), legacy.end());
    list.insert(list.end(), native.begin(), native.end());
}

std::vector<uint8_t> make_native(uint32_t size) {
    std::vector<uint8_t> native(size, 0);
    if (size >= op::kNativeHeaderBytes) {
        put_u32(native, 0, op::kNativeVersion);
        put_u32(native, 4, size);
    }
    return native;
}

op::DecodeResult decode(const std::vector<uint8_t>& list) {
    return op::decode_command_list(list.data(), list.size());
}

op::DecodedOp decode_single(const char* what, uint32_t code, const std::vector<uint8_t>& legacy,
                            const std::vector<uint8_t>& native = {}) {
    std::vector<uint8_t> list;
    append_entry(list, code, legacy, native);
    const op::DecodeResult result = decode(list);
    expect_decode_ok(what, result);
    expect_value(what, result.ops.size(), size_t{1});
    if (result.ops.size() != 1) { return op::DecodedOp{}; }
    return result.ops[0];
}

VkCommandBuffer test_command_buffer() {
    return reinterpret_cast<VkCommandBuffer>(static_cast<uintptr_t>(0x1234));
}

struct Fixture {
    vkr::VkMock mock;
    vkr::VkRecordState state;
    vkr::VkRecordContext context;

    Fixture() {
        context.command_buffer = test_command_buffer();
        context.functions = mock.functions();
    }
};

bool record_decoded(const char* what, Fixture& fixture, const op::DecodedOp& decoded) {
    const vkr::VkRecordResult result = vkr::record_command_list(fixture.context, fixture.state, &decoded, 1);
    expect_record_ok(what, result);
    return result.code == vkr::VkRecordResultCode::Ok;
}

int log_count = 0;
std::string last_log;

void capture_log(void*, const char* message) {
    log_count++;
    last_log = message;
}

void expect_viewport(const vkr::MockViewportCall& call, const op::Viewport& value, float min_depth, float max_depth) {
    expect_value("viewport command buffer", call.command_buffer, test_command_buffer());
    expect_value("viewport first", call.first, value.index);
    expect_value("viewport count", call.values.size(), size_t{1});
    if (call.values.empty()) { return; }
    expect_value("viewport x", call.values[0].x, value.x);
    expect_value("viewport y", call.values[0].y, value.y + value.height);
    expect_value("viewport width", call.values[0].width, value.width);
    expect_value("viewport height", call.values[0].height, -value.height);
    expect_value("viewport min depth", call.values[0].minDepth, min_depth);
    expect_value("viewport max depth", call.values[0].maxDepth, max_depth);
}

void test_viewport() {
    std::vector<uint8_t> legacy(24, 0);
    put_u32(legacy, 0, 2);
    put_f32(legacy, 4, -1.5f);
    put_f32(legacy, 8, 2.25f);
    put_f32(legacy, 12, 640.5f);
    put_f32(legacy, 16, 360.25f);
    const op::DecodedOp decoded = decode_single("viewport decode", op::kNvnOpSetViewport, legacy);
    const op::Viewport& value = std::get<op::Viewport>(decoded.value);
    Fixture fixture;
    if (!record_decoded("viewport record", fixture, decoded)) { return; }
    expect_value("viewport calls", fixture.mock.viewports.size(), size_t{1});
    if (fixture.mock.viewports.empty()) { return; }
    expect_viewport(fixture.mock.viewports[0], value, 0.0f, 1.0f);
}

void test_scissor() {
    std::vector<uint8_t> legacy(24, 0);
    put_u32(legacy, 0, 1);
    put_u32(legacy, 4, static_cast<uint32_t>(-10));
    put_u32(legacy, 8, 20u);
    put_u32(legacy, 12, 100u);
    put_u32(legacy, 16, 200u);
    const op::DecodedOp decoded = decode_single("scissor decode", op::kNvnOpSetScissor, legacy);
    const op::Scissor& value = std::get<op::Scissor>(decoded.value);
    Fixture fixture;
    if (!record_decoded("scissor record", fixture, decoded)) { return; }
    expect_value("scissor calls", fixture.mock.scissors.size(), size_t{1});
    if (fixture.mock.scissors.empty()) { return; }
    const vkr::MockScissorCall& call = fixture.mock.scissors[0];
    expect_value("scissor command buffer", call.command_buffer, test_command_buffer());
    expect_value("scissor first", call.first, value.index);
    expect_value("scissor count", call.values.size(), size_t{1});
    if (call.values.empty()) { return; }
    expect_value("scissor x", call.values[0].offset.x, 0);
    expect_value("scissor y", call.values[0].offset.y, value.y);
    expect_value("scissor width", call.values[0].extent.width, static_cast<uint32_t>(value.width + value.x));
    expect_value("scissor height", call.values[0].extent.height, static_cast<uint32_t>(value.height));
}

void put_target(std::vector<uint8_t>& out, size_t offset, uint64_t texture, uint32_t generation, uint32_t has_view,
                uint32_t seed) {
    put_u64(out, offset + 0, texture);
    put_u32(out, offset + 8, generation);
    put_u32(out, offset + 12, has_view);
    const size_t view = offset + 16;
    out[view + 0] = static_cast<uint8_t>(seed + 1);
    out[view + 1] = static_cast<uint8_t>(seed + 2);
    out[view + 2] = static_cast<uint8_t>(seed + 3);
    put_u16(out, view + 4, static_cast<uint16_t>(seed + 4));
    put_u16(out, view + 6, static_cast<uint16_t>(seed + 5));
    put_u32(out, view + 8, seed + 6);
    for (uint32_t i = 0; i < 4; ++i) { put_u32(out, view + 12 + i * 4, seed + 7 + i); }
    put_u32(out, view + 28, seed + 11);
    put_u32(out, view + 32, seed + 12);
}

void expect_target_equal(const char* what, const op::Target& got, const op::Target& want) {
    expect_value(what, got.texture, want.texture);
    expect_value(what, got.generation, want.generation);
    expect_value(what, got.has_view, want.has_view);
    expect_value(what, got.view.flags, want.view.flags);
    expect_value(what, got.view.base_level, want.view.base_level);
    expect_value(what, got.view.level_count, want.view.level_count);
    expect_value(what, got.view.base_layer, want.view.base_layer);
    expect_value(what, got.view.layer_count, want.view.layer_count);
    expect_value(what, got.view.format, want.view.format);
    for (uint32_t i = 0; i < 4; ++i) { expect_value(what, got.view.swizzle[i], want.view.swizzle[i]); }
    expect_value(what, got.view.depth_stencil_mode, want.view.depth_stencil_mode);
    expect_value(what, got.view.target, want.view.target);
}

void test_render_targets() {
    std::vector<uint8_t> legacy(512, 0);
    put_u32(legacy, 0, 2);
    for (uint32_t i = 0; i < 8; ++i) {
        put_target(legacy, 8 + i * 56, 0x100000000ULL + i, 100 + i, i & 1u, 10 + i * 10);
    }
    put_target(legacy, 456, 0x200000000ULL, 200, 1, 200);
    const op::DecodedOp decoded = decode_single("render_targets decode", op::kNvnOpSetRenderTargets, legacy);
    const op::RenderTargets& value = std::get<op::RenderTargets>(decoded.value);
    Fixture fixture;
    if (!record_decoded("render_targets record", fixture, decoded)) { return; }
    expect_value("render_targets count", fixture.state.framebuffer.count, value.count);
    for (uint32_t i = 0; i < op::kMaxRenderTargets; ++i) {
        expect_target_equal("render_targets color", fixture.state.framebuffer.color[i], value.color[i]);
    }
    expect_target_equal("render_targets depth", fixture.state.framebuffer.depth, value.depth);
}

void test_clear_color() {
    std::vector<uint8_t> legacy(24, 0);
    put_u32(legacy, 0, 5);
    put_u32(legacy, 4, 0xFu);
    put_f32(legacy, 8, 1.0f);
    put_f32(legacy, 12, 0.5f);
    put_f32(legacy, 16, 0.25f);
    put_f32(legacy, 20, -1.0f);
    const op::DecodedOp decoded = decode_single("clear_color decode", op::kNvnOpClearColor, legacy);
    const op::ClearColor& value = std::get<op::ClearColor>(decoded.value);
    Fixture fixture;
    if (!record_decoded("clear_color record", fixture, decoded)) { return; }
    expect_value("clear_color intents", fixture.state.clear_colors.size(), size_t{1});
    if (fixture.state.clear_colors.empty()) { return; }
    const vkr::ClearColorIntent& intent = fixture.state.clear_colors[0];
    expect_value("clear_color index", intent.index, value.index);
    expect_value("clear_color mask", intent.mask, value.mask);
    for (uint32_t i = 0; i < 4; ++i) {
        expect_value("clear_color component", intent.color[i], bits_to_float(value.color[i]));
    }
    expect_true("clear_color no Vulkan call", fixture.mock.blend_constants.empty() && fixture.mock.draws.empty());
}

void test_clear_depth_stencil() {
    std::vector<uint8_t> legacy(16, 0);
    put_f32(legacy, 0, 1.0f);
    put_u32(legacy, 4, 1);
    put_u32(legacy, 8, 0x55);
    put_u32(legacy, 12, 0xFF);
    const op::DecodedOp decoded = decode_single("clear_depth_stencil decode", op::kNvnOpClearDepthStencil, legacy);
    const op::ClearDepthStencil& value = std::get<op::ClearDepthStencil>(decoded.value);
    Fixture fixture;
    if (!record_decoded("clear_depth_stencil record", fixture, decoded)) { return; }
    expect_value("clear_depth_stencil intents", fixture.state.clear_depth_stencils.size(), size_t{1});
    if (fixture.state.clear_depth_stencils.empty()) { return; }
    const vkr::ClearDepthStencilIntent& intent = fixture.state.clear_depth_stencils[0];
    expect_value("clear_depth_stencil depth", intent.depth, bits_to_float(value.depth_bits));
    expect_value("clear_depth_stencil depth_enable", intent.depth_enable, value.depth_enable != 0);
    expect_value("clear_depth_stencil stencil", intent.stencil, value.stencil);
    expect_value("clear_depth_stencil stencil_mask", intent.stencil_mask, value.stencil_mask);
}

void expect_stencil_call(const char* what, const std::vector<vkr::MockStencilCall>& calls,
                         const op::Stencil& value) {
    expect_value(what, calls.size(), size_t{1});
    if (calls.empty()) { return; }
    expect_value(what, calls[0].command_buffer, test_command_buffer());
    expect_value(what, calls[0].face_mask, static_cast<VkStencilFaceFlags>(value.face));
    expect_value(what, calls[0].value, value.value);
}

void test_stencil() {
    for (uint32_t which = 0; which <= 2; ++which) {
        std::vector<uint8_t> legacy(16, 0);
        put_u32(legacy, 0, which);
        put_u32(legacy, 4, 3);
        put_u32(legacy, 8, 0x10u + which);
        put_u32(legacy, 12, 0);
        const op::DecodedOp decoded = decode_single("stencil decode", op::kNvnOpSetStencil, legacy);
        const op::Stencil& value = std::get<op::Stencil>(decoded.value);
        Fixture fixture;
        if (!record_decoded("stencil record", fixture, decoded)) { continue; }
        if (which == 0) {
            expect_stencil_call("stencil reference", fixture.mock.stencil_references, value);
            expect_true("stencil compare empty", fixture.mock.stencil_compare_masks.empty());
            expect_true("stencil write empty", fixture.mock.stencil_write_masks.empty());
        } else if (which == 1) {
            expect_stencil_call("stencil compare", fixture.mock.stencil_compare_masks, value);
            expect_true("stencil reference empty", fixture.mock.stencil_references.empty());
            expect_true("stencil write empty", fixture.mock.stencil_write_masks.empty());
        } else {
            expect_stencil_call("stencil write", fixture.mock.stencil_write_masks, value);
            expect_true("stencil reference empty", fixture.mock.stencil_references.empty());
            expect_true("stencil compare empty", fixture.mock.stencil_compare_masks.empty());
        }
    }
}

void test_blend_color() {
    std::vector<uint8_t> legacy(16, 0);
    put_f32(legacy, 0, 1.0f);
    put_f32(legacy, 4, 0.5f);
    put_f32(legacy, 8, 0.0f);
    put_f32(legacy, 12, -1.0f);
    const op::DecodedOp decoded = decode_single("blend_color decode", op::kNvnOpSetBlendColor, legacy);
    const op::BlendColor& value = std::get<op::BlendColor>(decoded.value);
    Fixture fixture;
    if (!record_decoded("blend_color record", fixture, decoded)) { return; }
    expect_value("blend_color calls", fixture.mock.blend_constants.size(), size_t{1});
    if (fixture.mock.blend_constants.empty()) { return; }
    const vkr::MockBlendConstantsCall& call = fixture.mock.blend_constants[0];
    expect_value("blend_color command buffer", call.command_buffer, test_command_buffer());
    for (uint32_t i = 0; i < 4; ++i) {
        expect_value("blend_color component", call.constants[i], bits_to_float(value.color[i]));
    }
}

void test_alpha_ref() {
    std::vector<uint8_t> legacy(8, 0);
    put_u32(legacy, 0, 0x3E800000u);
    put_u32(legacy, 4, 0xDEADBEEFu);
    const op::DecodedOp decoded = decode_single("alpha_ref decode", op::kNvnOpSetAlphaRef, legacy);
    const op::AlphaRef& value = std::get<op::AlphaRef>(decoded.value);
    Fixture fixture;
    if (!record_decoded("alpha_ref record", fixture, decoded)) { return; }
    expect_value("alpha_ref value", fixture.state.pipeline.alpha_ref, bits_to_float(value.bits));
}

op::DecodedOp decode_barrier(const char* what, uint32_t bits) {
    std::vector<uint8_t> legacy(8, 0);
    put_u32(legacy, 0, bits);
    return decode_single(what, op::kNvnOpBarrier, legacy);
}

void expect_barrier_memory(const char* what, const vkr::MockPipelineBarrierCall& call, VkPipelineStageFlags src_stage,
                           VkPipelineStageFlags dst_stage, VkAccessFlags src_access, VkAccessFlags dst_access) {
    expect_value(what, call.src_stage_mask, src_stage);
    expect_value(what, call.dst_stage_mask, dst_stage);
    expect_value(what, call.dependency_flags, static_cast<VkDependencyFlags>(0));
    expect_value(what, call.memory_barriers.size(), size_t{1});
    expect_true(what, call.buffer_memory_barriers.empty());
    expect_true(what, call.image_memory_barriers.empty());
    if (call.memory_barriers.empty()) { return; }
    expect_value(what, call.memory_barriers[0].sType, VK_STRUCTURE_TYPE_MEMORY_BARRIER);
    expect_true(what, call.memory_barriers[0].pNext == nullptr);
    expect_value(what, call.memory_barriers[0].srcAccessMask, src_access);
    expect_value(what, call.memory_barriers[0].dstAccessMask, dst_access);
}

void test_barrier() {
    const VkPipelineStageFlags all_commands = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    const VkAccessFlags full_src_access = VK_ACCESS_MEMORY_WRITE_BIT;
    const VkAccessFlags full_dst_access =
        static_cast<VkAccessFlags>(VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
    const VkPipelineStageFlags color_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    const VkAccessFlags color_access =
        static_cast<VkAccessFlags>(VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
    struct Case {
        uint32_t bits;
        VkPipelineStageFlags src_stage;
        VkPipelineStageFlags dst_stage;
        VkAccessFlags src_access;
        VkAccessFlags dst_access;
    };
    const Case cases[] = {
        {0x1FFu, all_commands, all_commands, full_src_access, full_dst_access},
        {0u, all_commands, all_commands, full_src_access, full_dst_access},
        {0x200u, all_commands, all_commands, full_src_access, full_dst_access},
        {1u << 0, all_commands, all_commands, full_src_access, full_dst_access},
        {1u << 3, all_commands, all_commands, full_src_access, full_dst_access},
        {1u << 4, all_commands, all_commands, full_src_access, full_dst_access},
        {1u << 5, all_commands, all_commands, full_src_access, full_dst_access},
        {1u << 6, all_commands, all_commands, full_src_access, full_dst_access},
        {1u << 7, all_commands, all_commands, full_src_access, full_dst_access},
        {1u << 8, all_commands, all_commands, full_src_access, full_dst_access},
        {1u << 1, color_stage, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
         VK_ACCESS_SHADER_READ_BIT},
        {1u << 2, color_stage, color_stage, color_access, color_access},
        {(1u << 1) | (1u << 2), color_stage,
         static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | color_stage), color_access,
         static_cast<VkAccessFlags>(VK_ACCESS_SHADER_READ_BIT | color_access)},
    };
    for (const Case& item : cases) {
        const op::DecodedOp decoded = decode_barrier("barrier decode", item.bits);
        const op::Barrier& value = std::get<op::Barrier>(decoded.value);
        expect_value("barrier bits", value.bits, item.bits);
        Fixture fixture;
        if (!record_decoded("barrier record", fixture, decoded)) { continue; }
        expect_value("barrier calls", fixture.mock.pipeline_barriers.size(), size_t{1});
        if (fixture.mock.pipeline_barriers.empty()) { continue; }
        const vkr::MockPipelineBarrierCall& call = fixture.mock.pipeline_barriers[0];
        expect_value("barrier command buffer", call.command_buffer, test_command_buffer());
        expect_barrier_memory("barrier", call, item.src_stage, item.dst_stage, item.src_access, item.dst_access);
    }

    const op::DecodedOp decoded = decode_barrier("barrier missing function decode", 1u);
    Fixture fixture;
    fixture.context.functions.pipeline_barrier = nullptr;
    fixture.context.log = capture_log;
    fixture.context.log_user_data = nullptr;
    log_count = 0;
    last_log.clear();
    const vkr::VkRecordResult result = vkr::record_command_list(fixture.context, fixture.state, &decoded, 1);
    expect_record_error("barrier missing function", result, vkr::VkRecordResultCode::MissingFunction,
                        "vkCmdPipelineBarrier", "is NULL");
    expect_value("barrier missing function log", log_count, 1);
    expect_true("barrier missing function no call", fixture.mock.pipeline_barriers.empty());

    op::DecodedOp wrong;
    wrong.code = op::kNvnOpBarrier;
    Fixture wrong_fixture;
    const vkr::VkRecordResult wrong_result =
        vkr::record_command_list(wrong_fixture.context, wrong_fixture.state, &wrong, 1);
    expect_record_error("barrier wrong value", wrong_result, vkr::VkRecordResultCode::InvalidArgument,
                        "decoded value type mismatch");
    expect_true("barrier wrong value no call", wrong_fixture.mock.pipeline_barriers.empty());
}

void test_depth_range() {
    std::vector<uint8_t> legacy(16, 0);
    put_u32(legacy, 0, 1);
    put_u32(legacy, 4, 2);
    put_f32(legacy, 8, 0.25f);
    put_f32(legacy, 12, 0.75f);
    const op::DecodedOp range = decode_single("depth_range decode", op::kNvnOpSetDepthRange, legacy);
    const op::Viewport rect{1, -1.0f, 2.0f, 640.0f, 360.0f};
    const op::DecodedOp viewport{op::kNvnOpSetViewport, rect};
    {
        Fixture fixture;
        if (!record_decoded("viewport first", fixture, viewport)) { return; }
        if (!record_decoded("depth_range after viewport", fixture, range)) { return; }
        expect_true("depth_range leaves depth bounds alone", fixture.mock.depth_bounds.empty());
        expect_value("depth_range index", fixture.state.pipeline.depth_range_index, 1u);
        expect_value("depth_range mode", fixture.state.pipeline.depth_range_mode, 2u);
        expect_value("depth_range viewport calls", fixture.mock.viewports.size(), size_t{2});
        if (fixture.mock.viewports.size() != 2) { return; }
        expect_viewport(fixture.mock.viewports[0], rect, 0.0f, 1.0f);
        expect_viewport(fixture.mock.viewports[1], rect, 0.25f, 0.75f);
    }
    {
        Fixture fixture;
        fixture.context.functions.set_depth_bounds = nullptr;
        if (!record_decoded("depth_range first", fixture, range)) { return; }
        expect_true("depth_range deferred", fixture.mock.viewports.empty());
        const op::Viewport other{0, 1.0f, 3.0f, 32.0f, 32.0f};
        if (!record_decoded("other viewport", fixture, {op::kNvnOpSetViewport, other})) { return; }
        if (!record_decoded("viewport after depth_range", fixture, viewport)) { return; }
        expect_value("independent viewport calls", fixture.mock.viewports.size(), size_t{2});
        if (fixture.mock.viewports.size() != 2) { return; }
        expect_viewport(fixture.mock.viewports[0], other, 0.0f, 1.0f);
        expect_viewport(fixture.mock.viewports[1], rect, 0.25f, 0.75f);
    }
}

void test_viewport_validation() {
    const op::DecodedOp valid[] = {{op::kNvnOpSetViewport, op::Viewport{vkr::kMaxViewports - 1}},
                                   {op::kNvnOpSetDepthRange, op::DepthRange{vkr::kMaxViewports - 1}}};
    const op::DecodedOp invalid[] = {{op::kNvnOpSetViewport, op::Viewport{vkr::kMaxViewports}},
                                     {op::kNvnOpSetDepthRange, op::DepthRange{vkr::kMaxViewports}}};
    Fixture fixture;
    for (const auto& decoded : invalid) {
        const op::DecodedOp list[] = {valid[0], decoded};
        const auto result = vkr::record_command_list(fixture.context, fixture.state, list, 2);
        expect_record_error("bad viewport index", result, vkr::VkRecordResultCode::InvalidArgument, "viewport index");
        expect_true("bad viewport no calls", fixture.mock.viewports.empty());
        expect_true("bad viewport no state", !fixture.state.viewports[vkr::kMaxViewports - 1].has_viewport);
    }
    fixture.context.functions.set_viewport = nullptr;
    for (const auto& decoded : valid) {
        const auto result = vkr::record_command_list(fixture.context, fixture.state, &decoded, 1);
        expect_record_error("missing viewport", result, vkr::VkRecordResultCode::MissingFunction, "vkCmdSetViewport");
    }
}

void test_set_raster() {
    const uint32_t sizes[6] = {24, 16, 24, 16, 16, 16};
    for (uint32_t which = 0; which <= 5; ++which) {
        std::vector<uint8_t> legacy(16, 0);
        put_u32(legacy, 0, which);
        std::vector<uint8_t> native = make_native(sizes[which]);
        put_u32(native, 8, which);
        switch (which) {
            case 0:
                put_u32(native, 12, 1);
                put_f32(native, 16, 0.25f);
                put_f32(native, 20, 0.75f);
                break;
            case 1: put_u32(native, 12, 1); break;
            case 2:
                put_f32(native, 12, 5.0f);
                put_f32(native, 16, 2.5f);
                put_f32(native, 20, 4.0f);
                break;
            case 3: put_u32(native, 12, 1); break;
            case 4: put_f32(native, 12, 3.5f); break;
            case 5: put_f32(native, 12, 8.0f); break;
            default: break;
        }
        const op::DecodedOp decoded = decode_single("set_raster decode", op::kNvnOpSetRaster, legacy, native);
        const op::SetRaster& value = std::get<op::SetRaster>(decoded.value);
        Fixture fixture;
        if (!record_decoded("set_raster record", fixture, decoded)) { continue; }
        expect_value("set_raster which", fixture.state.pipeline.raster.which, value.values.which);
        switch (which) {
            case 0:
                expect_value("set_raster depth_bounds_enabled", fixture.state.pipeline.raster.depth_bounds_enabled,
                             value.values.depth_bounds_enabled);
                expect_value("set_raster min_depth", fixture.state.pipeline.raster.min_depth, value.values.min_depth);
                expect_value("set_raster max_depth", fixture.state.pipeline.raster.max_depth, value.values.max_depth);
                expect_value("set_raster depth_bounds calls", fixture.mock.depth_bounds.size(), size_t{1});
                if (!fixture.mock.depth_bounds.empty()) {
                    expect_value("set_raster depth_bounds min", fixture.mock.depth_bounds[0].min_depth_bound,
                                 value.values.min_depth);
                    expect_value("set_raster depth_bounds max", fixture.mock.depth_bounds[0].max_depth_bound,
                                 value.values.max_depth);
                }
                break;
            case 1:
                expect_value("set_raster discard", fixture.state.pipeline.raster.discard, value.values.discard);
                break;
            case 2:
                expect_value("set_raster polygon_offset_factor", fixture.state.pipeline.raster.polygon_offset_factor,
                             5.0f);
                expect_value("set_raster polygon_offset_units", fixture.state.pipeline.raster.polygon_offset_units,
                             value.values.polygon_offset_units);
                expect_value("set_raster polygon_offset_clamp", fixture.state.pipeline.raster.polygon_offset_clamp,
                             value.values.polygon_offset_clamp);
                break;
            case 3:
                expect_value("set_raster depth_clamp_near", fixture.state.pipeline.raster.depth_clamp_near,
                             value.values.depth_clamp_near);
                break;
            case 4:
                expect_value("set_raster line_width", fixture.state.pipeline.raster.line_width,
                             value.values.line_width);
                break;
            case 5:
                expect_value("set_raster point_size", fixture.state.pipeline.raster.point_size,
                             value.values.point_size);
                break;
            default: break;
        }
    }
}

void test_bind_vertex_stream() {
    std::vector<uint8_t> legacy(136, 0);
    put_u32(legacy, 0, 3);
    for (uint32_t i = 0; i < op::kMaxVertexStreams; ++i) {
        put_u32(legacy, 4 + i * 4, 16 + i * 4);
        put_u32(legacy, 68 + i * 4, i % 3);
    }
    const op::DecodedOp decoded = decode_single("bind_vertex_stream decode", op::kNvnOpBindVertexStream, legacy);
    const op::BindVertexStream& value = std::get<op::BindVertexStream>(decoded.value);
    Fixture fixture;
    if (!record_decoded("bind_vertex_stream record", fixture, decoded)) { return; }
    const vkr::VertexLayoutKey& layout = fixture.state.pipeline.vertex_layout;
    expect_value("bind_vertex_stream count", layout.stream_count, value.count);
    for (uint32_t i = 0; i < op::kMaxVertexStreams; ++i) {
        expect_value("bind_vertex_stream stride", layout.stride[i], value.stride[i]);
        expect_value("bind_vertex_stream divisor", layout.divisor[i], value.divisor[i]);
    }
}

void test_bind_vertex_attrib() {
    std::vector<uint8_t> legacy(72, 0);
    put_u32(legacy, 0, 2);
    for (uint32_t i = 0; i < op::kMaxVertexAttribs; ++i) { put_u32(legacy, 4 + i * 4, 0x2000 + i); }
    std::vector<uint8_t> native = make_native(8 + 2 * 16);
    put_u32(native, 8, 1);
    put_u32(native, 12, 10);
    put_u32(native, 16, 20);
    put_u32(native, 20, 1);
    put_u32(native, 24, 0);
    put_u32(native, 28, 1023);
    put_u32(native, 32, 16383);
    put_u32(native, 36, 31);
    const op::DecodedOp decoded = decode_single("bind_vertex_attrib decode", op::kNvnOpBindVertexAttrib, legacy,
                                                native);
    const op::BindVertexAttrib& value = std::get<op::BindVertexAttrib>(decoded.value);
    Fixture fixture;
    if (!record_decoded("bind_vertex_attrib record", fixture, decoded)) { return; }
    const vkr::VertexLayoutKey& layout = fixture.state.pipeline.vertex_layout;
    expect_value("bind_vertex_attrib count", layout.attrib_count, value.count);
    for (uint32_t i = 0; i < value.count; ++i) {
        expect_value("bind_vertex_attrib enabled", layout.attribs[i].enabled, value.attribs[i].enabled);
        expect_value("bind_vertex_attrib format", layout.attribs[i].format_index, value.attribs[i].format_index);
        expect_value("bind_vertex_attrib offset", layout.attribs[i].relative_offset,
                     value.attribs[i].relative_offset);
        expect_value("bind_vertex_attrib stream", layout.attribs[i].stream_index, value.attribs[i].stream_index);
    }
}

void test_bind_buffer() {
    std::vector<uint8_t> legacy(32, 0);
    put_u32(legacy, 0, 2);
    put_u32(legacy, 4, 1);
    put_u32(legacy, 8, 5);
    put_u32(legacy, 12, 1);
    put_u64(legacy, 16, static_cast<uint64_t>(0x0102030405060708ULL));
    put_u64(legacy, 24, static_cast<uint64_t>(0x1000ULL));
    constexpr uint64_t object = 0x1122334455667788ULL;
    std::vector<uint8_t> native = make_native(24);
    put_u64(native, 8, object);
    put_u32(native, 16, 13);
    put_u32(native, 20, 1);
    const op::DecodedOp decoded = decode_single("bind_buffer decode", op::kNvnOpBindBuffer, legacy, native);
    const op::BindBuffer& value = std::get<op::BindBuffer>(decoded.value);
    Fixture fixture;
    if (!record_decoded("bind_buffer record", fixture, decoded)) { return; }
    expect_value("bind_buffer entries", fixture.state.bindings.extra_buffers.size(), size_t{1});
    if (fixture.state.bindings.extra_buffers.empty()) { return; }
    const vkr::BufferBinding& entry = fixture.state.bindings.extra_buffers[0];
    expect_value("bind_buffer kind", entry.kind, value.kind);
    expect_value("bind_buffer stage", entry.stage, value.stage);
    expect_value("bind_buffer slot", entry.slot, value.slot);
    expect_value("bind_buffer plural", entry.plural, value.plural);
    expect_value("bind_buffer addr", entry.addr, value.addr);
    expect_value("bind_buffer size", entry.size, value.size);
    expect_true("bind_buffer native", entry.has_native);
    expect_value("bind_buffer object", entry.buffer, object);
    expect_value("bind_buffer generation", entry.generation, 13u);
    expect_value("bind_buffer resolved", entry.resolved, 1u);

    const auto rebind = decode_single("legacy buffer", op::kNvnOpBindBuffer, legacy);
    if (!record_decoded("rebind buffer", fixture, rebind)) { return; }
    expect_value("rebind buffer entries", fixture.state.bindings.extra_buffers.size(), size_t{1});
    if (fixture.state.bindings.extra_buffers.empty()) { return; }
    expect_true("rebind buffer clears native", !fixture.state.bindings.extra_buffers[0].has_native);
}

void test_bind_buffer_host_override() {
    std::vector<uint8_t> pattern(64);
    for (size_t i = 0; i < pattern.size(); ++i) { pattern[i] = static_cast<uint8_t>((i * 3 + 1) & 0xFFu); }
    HostBufferOverride override_entry;
    override_entry.stage = 5;
    override_entry.slot = 3;
    override_entry.size = pattern.size();
    override_entry.bytes = pattern;
    std::vector<HostBufferOverride> overrides;
    overrides.push_back(override_entry);

    std::vector<uint8_t> matched(32, 0);
    put_u32(matched, 0, 1);
    put_u32(matched, 4, 5);
    put_u32(matched, 8, 3);
    put_u32(matched, 12, 1);
    put_u64(matched, 16, static_cast<uint64_t>(0x12340000ULL));
    put_u64(matched, 24, pattern.size());
    const op::DecodedOp matched_op = decode_single("bind_buffer override decode", op::kNvnOpBindBuffer, matched);
    Fixture matched_fixture;
    matched_fixture.context.host_overrides = &overrides;
    matched_fixture.context.log = capture_log;
    log_count = 0;
    if (record_decoded("bind_buffer override record", matched_fixture, matched_op)) {
        expect_value("bind_buffer override entries", matched_fixture.state.bindings.extra_buffers.size(), size_t{1});
        if (!matched_fixture.state.bindings.extra_buffers.empty()) {
            const vkr::BufferBinding& entry = matched_fixture.state.bindings.extra_buffers[0];
            expect_value("bind_buffer override host size", entry.host_size, uint64_t{64});
            expect_true("bind_buffer override host data is not NULL", entry.host_data != nullptr);
            if (entry.host_data != nullptr) {
                expect_true("bind_buffer override host data matches pattern",
                            std::memcmp(entry.host_data, pattern.data(), pattern.size()) == 0);
            }
            expect_value("bind_buffer override guest size", entry.size, uint64_t{64});
        }
        expect_value("bind_buffer override no warning log count", log_count, 0);
    }

    std::vector<uint8_t> unmatched(32, 0);
    put_u32(unmatched, 0, 2);
    put_u32(unmatched, 4, 5);
    put_u32(unmatched, 8, 4);
    put_u32(unmatched, 12, 0);
    put_u64(unmatched, 16, static_cast<uint64_t>(0x22220000ULL));
    put_u64(unmatched, 24, static_cast<uint64_t>(0x80ULL));
    const op::DecodedOp unmatched_op = decode_single("bind_buffer non-match decode", op::kNvnOpBindBuffer, unmatched);
    Fixture unmatched_fixture;
    unmatched_fixture.context.host_overrides = &overrides;
    unmatched_fixture.context.log = capture_log;
    if (record_decoded("bind_buffer non-match record", unmatched_fixture, unmatched_op)) {
        expect_value("bind_buffer non-match entries", unmatched_fixture.state.bindings.extra_buffers.size(), size_t{1});
        if (!unmatched_fixture.state.bindings.extra_buffers.empty()) {
            const vkr::BufferBinding& entry = unmatched_fixture.state.bindings.extra_buffers[0];
            expect_true("bind_buffer non-match keeps guest data", entry.host_data == nullptr);
            expect_value("bind_buffer non-match host size", entry.host_size, uint64_t{0});
            expect_value("bind_buffer non-match guest addr", entry.addr, uint64_t{0x22220000ULL});
            expect_value("bind_buffer non-match guest size", entry.size, uint64_t{0x80ULL});
        }
    }

    std::vector<uint8_t> mismatched(32, 0);
    put_u32(mismatched, 0, 3);
    put_u32(mismatched, 4, 5);
    put_u32(mismatched, 8, 3);
    put_u32(mismatched, 12, 0);
    put_u64(mismatched, 16, static_cast<uint64_t>(0x33330000ULL));
    put_u64(mismatched, 24, 32);
    const op::DecodedOp mismatched_op = decode_single("bind_buffer size mismatch decode", op::kNvnOpBindBuffer,
                                                      mismatched);
    Fixture mismatch_fixture;
    mismatch_fixture.context.host_overrides = &overrides;
    mismatch_fixture.context.log = capture_log;
    log_count = 0;
    if (record_decoded("bind_buffer size mismatch record", mismatch_fixture, mismatched_op)) {
        expect_value("bind_buffer size mismatch logs once", log_count, 1);
        expect_true("bind_buffer size mismatch log text",
                    last_log.find("host override") != std::string::npos && last_log.find("64") != std::string::npos);
        expect_value("bind_buffer size mismatch entries", mismatch_fixture.state.bindings.extra_buffers.size(), size_t{1});
        if (!mismatch_fixture.state.bindings.extra_buffers.empty()) {
            const vkr::BufferBinding& entry = mismatch_fixture.state.bindings.extra_buffers[0];
            expect_value("bind_buffer size mismatch guest size", entry.size, uint64_t{32});
            expect_value("bind_buffer size mismatch host size", entry.host_size, uint64_t{64});
            expect_true("bind_buffer size mismatch host data is not NULL", entry.host_data != nullptr);
            if (entry.host_data != nullptr) {
                expect_true("bind_buffer size mismatch host data matches pattern",
                            std::memcmp(entry.host_data, pattern.data(), pattern.size()) == 0);
            }
        }
    }
}

void test_bind_texture() {
    std::vector<uint8_t> legacy(24, 0);
    put_u32(legacy, 0, 3);
    put_u32(legacy, 4, 17);
    put_u64(legacy, 8, static_cast<uint64_t>(0xAABBCCDDEEFF0011ULL));
    put_u32(legacy, 16, 1);
    constexpr uint64_t object = 0x8877665544332211ULL;
    std::vector<uint8_t> native = make_native(24);
    put_u64(native, 8, object);
    put_u32(native, 16, 42);
    put_u32(native, 20, 1);
    const op::DecodedOp decoded = decode_single("bind_texture decode", op::kNvnOpBindTexture, legacy, native);
    const op::BindTexture& value = std::get<op::BindTexture>(decoded.value);
    Fixture fixture;
    if (!record_decoded("bind_texture record", fixture, decoded)) { return; }
    const auto& table = fixture.state.bindings;
    const auto* found = table.find_texture(value.stage, value.slot);
    expect_true("bind_texture entry", found && table.tex_mask[value.stage] == (1u << value.slot));
    if (!found) { return; }
    const auto& entry = *found;
    expect_value("bind_texture stage", entry.stage, value.stage);
    expect_value("bind_texture slot", entry.slot, value.slot);
    expect_value("bind_texture handle", entry.handle, value.handle);
    expect_value("bind_texture plural", entry.plural, value.plural);
    expect_true("bind_texture native", entry.has_native);
    expect_value("bind_texture object", entry.texture, object);
    expect_value("bind_texture generation", entry.generation, 42u);
    expect_value("bind_texture resolved", entry.resolved, 1u);

    const auto rebind = decode_single("legacy texture", op::kNvnOpBindTexture, legacy);
    if (!record_decoded("rebind texture", fixture, rebind)) { return; }
    expect_true("rebind texture entry", table.find_texture(value.stage, value.slot) == found &&
                                          table.tex_mask[value.stage] == (1u << value.slot));
    expect_true("rebind texture clears native", !entry.has_native);
}

void test_set_pool() {
    std::vector<uint8_t> texture(16, 0);
    put_u64(texture, 0, static_cast<uint64_t>(0x1122334455667788ULL));
    put_u32(texture, 8, 7u);
    put_u32(texture, 12, 3u);
    const op::DecodedOp texture_op = decode_single("set_texture_pool decode", op::kNvnOpSetTexturePool, texture);
    Fixture fixture;
    if (!record_decoded("set_texture_pool record", fixture, texture_op)) { return; }
    expect_value("set_texture_pool handle", fixture.state.bindings.texture_pool.pool, static_cast<uint64_t>(0x1122334455667788ULL));
    expect_value("set_texture_pool sampler stays 0", fixture.state.bindings.sampler_pool.pool, static_cast<uint64_t>(0ULL));

    std::vector<uint8_t> sampler(16, 0);
    put_u64(sampler, 0, static_cast<uint64_t>(0xAABBCCDDEEFF0011ULL));
    put_u32(sampler, 8, 11u);
    put_u32(sampler, 12, 5u);
    const op::DecodedOp sampler_op = decode_single("set_sampler_pool decode", op::kNvnOpSetSamplerPool, sampler);
    if (!record_decoded("set_sampler_pool record", fixture, sampler_op)) { return; }
    expect_value("set_sampler_pool handle", fixture.state.bindings.sampler_pool.pool, static_cast<uint64_t>(0xAABBCCDDEEFF0011ULL));
    expect_value("set_sampler_pool texture unchanged", fixture.state.bindings.texture_pool.pool, static_cast<uint64_t>(0x1122334455667788ULL));

    std::vector<uint8_t> clear(16, 0);
    const op::DecodedOp clear_texture = decode_single("clear texture pool decode", op::kNvnOpSetTexturePool, clear);
    if (!record_decoded("clear texture pool record", fixture, clear_texture)) { return; }
    expect_value("clear texture pool handle", fixture.state.bindings.texture_pool.pool, static_cast<uint64_t>(0ULL));
    expect_value("clear texture pool sampler unchanged", fixture.state.bindings.sampler_pool.pool,
                 static_cast<uint64_t>(0xAABBCCDDEEFF0011ULL));

    const op::DecodedOp clear_sampler = decode_single("clear sampler pool decode", op::kNvnOpSetSamplerPool, clear);
    if (!record_decoded("clear sampler pool record", fixture, clear_sampler)) { return; }
    expect_value("clear sampler pool handle", fixture.state.bindings.sampler_pool.pool, static_cast<uint64_t>(0ULL));
}

void test_bind_program() {
    std::vector<uint8_t> legacy(744, 0);
    const uint64_t program = 0x1122334455667788ULL;
    const uint64_t set_ns = 0x8877665544332211ULL;
    put_u64(legacy, 0, program);
    put_u64(legacy, 8, set_ns);
    put_u32(legacy, 16, 0x05u);
    put_u32(legacy, 20, 0x03u);
    put_u32(legacy, 24, 0);
    std::vector<uint8_t> native = make_native(40);
    put_u64(native, 8, program);
    put_u32(native, 16, 0xABCDEF01u);
    put_u32(native, 20, 0x05u);
    put_u64(native, 24, set_ns);
    put_u32(native, 32, 0x03u);
    put_u32(native, 36, 0);
    const op::DecodedOp decoded = decode_single("bind_program decode", op::kNvnOpBindProgram, legacy, native);
    const op::BindProgram& value = std::get<op::BindProgram>(decoded.value);
    Fixture fixture;
    if (!record_decoded("bind_program record", fixture, decoded)) { return; }
    const vkr::ProgramBinding& entry = fixture.state.bindings.active_program[0];
    expect_value("unused stage", fixture.state.bindings.active_program[2].program, uint64_t{0});
    expect_value("bind_program program", entry.program, value.program);
    expect_value("bind_program set_ns", entry.set_ns, value.set_ns);
    expect_value("bind_program stage_mask", entry.stage_mask, value.stage_mask);
    expect_value("bind_program program_mask", entry.program_mask, value.program_mask);
    expect_value("bind_program generation", entry.generation, value.generation);
}

void test_bind_state() {
    const uint32_t sizes[11] = {56, 64, 56, 32, 72, 144, 16, 24, 32, 24, 32};
    Fixture fixture;
    for (uint32_t kind = 0; kind <= 10; ++kind) {
        std::vector<uint8_t> legacy(32, 0);
        put_u32(legacy, 0, kind);
        put_u32(legacy, 4, 1);
        for (uint32_t i = 0; i < 5; ++i) { put_u32(legacy, 8 + i * 4, 0x100 + kind * 0x10 + i); }
        std::vector<uint8_t> native = make_native(sizes[kind]);
        put_u32(native, 8, kind);
        switch (kind) {
            case 0:
                put_u32(native, 12, 5);
                put_u32(native, 16, 9);
                for (uint32_t i = 0; i < 8; ++i) { put_u32(native, 20 + i * 4, i + 1); }
                break;
            case 1:
                for (uint32_t j = 0; j < 12; ++j) { put_u32(native, 12 + j * 4, 20 + j); }
                break;
            case 2:
                put_u32(native, 12, 1);
                put_u32(native, 16, 2);
                put_u32(native, 20, 3);
                put_u32(native, 24, 1);
                put_u32(native, 28, 0);
                put_u32(native, 32, 4);
                put_u32(native, 36, 5);
                for (uint32_t i = 0; i < 4; ++i) { put_u32(native, 40 + i * 4, 6 + i); }
                break;
            case 3:
                put_u32(native, 12, 2);
                put_u32(native, 16, 1);
                put_u32(native, 20, 3);
                put_u32(native, 24, 4);
                break;
            case 4:
                put_u32(native, 12, 1);
                put_u32(native, 16, 0);
                put_u32(native, 20, 1);
                put_u32(native, 24, 1);
                put_u32(native, 28, 0);
                put_u32(native, 32, 4);
                put_u32(native, 36, 2);
                put_u32(native, 40, 8);
                put_u32(native, 44, 1);
                put_u32(native, 48, 3);
                for (uint32_t i = 0; i < 4; ++i) { put_u32(native, 52 + i * 4, 0x11111111u * (i + 1)); }
                break;
            case 5:
                for (uint32_t r = 0; r < 8; ++r) {
                    for (uint32_t c = 0; c < 4; ++c) {
                        put_u32(native, 12 + (r * 4 + c) * 4, r * 4 + c + 1);
                    }
                }
                break;
            case 6: put_u32(native, 12, 7); break;
            case 7:
                put_f32(native, 12, 1.5f);
                put_f32(native, 16, 2.25f);
                break;
            case 8:
                put_f32(native, 12, 1.25f);
                put_f32(native, 16, 2.5f);
                put_f32(native, 20, 3.75f);
                put_f32(native, 24, 4.0f);
                break;
            case 9:
                put_u32(native, 12, 1);
                put_u32(native, 16, 0x1234);
                break;
            case 10:
                put_u32(native, 12, 3);
                put_u32(native, 16, 1);
                put_u64(native, 24, static_cast<uint64_t>(0x0102030405060708ULL));
                break;
            default: break;
        }
        const op::DecodedOp decoded = decode_single("bind_state decode", op::kNvnOpBindState, legacy, native);
        const op::BindState& value = std::get<op::BindState>(decoded.value);
        if (!record_decoded("bind_state record", fixture, decoded)) { continue; }
        expect_true("bind_state recorded", fixture.state.pipeline.has_bind_state[kind]);
        const op::BindStateValues& stored = fixture.state.pipeline.bind_state[kind];
        expect_value("bind_state kind", stored.kind, value.values.kind);
        switch (kind) {
            case 0:
                expect_value("bind_state logic_op", stored.logic_op, value.values.logic_op);
                expect_value("bind_state blend_enable", stored.blend_enable[0], value.values.blend_enable[0]);
                break;
            case 1:
                expect_value("bind_state depth_func", stored.depth_func, value.values.depth_func);
                expect_value("bind_state front_zpass", stored.front_zpass, value.values.front_zpass);
                break;
            case 2:
                expect_value("bind_state rgb_equation", stored.rgb_equation, value.values.rgb_equation);
                expect_value("bind_state blend_func", stored.blend_func[3], value.values.blend_func[3]);
                break;
            case 3: expect_value("bind_state cull_face", stored.cull_face, value.values.cull_face); break;
            case 4: expect_value("bind_state samples", stored.samples, value.values.samples); break;
            case 5:
                expect_value("bind_state channel_mask", stored.channel_mask[7][3], value.values.channel_mask[7][3]);
                break;
            case 6: expect_value("bind_state patches", stored.patches, value.values.patches); break;
            case 7:
                expect_value("bind_state inner_levels", stored.inner_levels[1], value.values.inner_levels[1]);
                break;
            case 8:
                expect_value("bind_state outer_levels", stored.outer_levels[3], value.values.outer_levels[3]);
                break;
            case 9:
                expect_value("bind_state restart_index", stored.restart_index, value.values.restart_index);
                break;
            case 10: expect_value("bind_state sync", stored.sync, value.values.sync); break;
            default: break;
        }
    }
}

void test_draw() {
    for (uint32_t kind = 0; kind <= 4; ++kind) {
        std::vector<uint8_t> legacy(40, 0);
        put_u32(legacy, 0, kind);
        put_u32(legacy, 4, 1);
        put_u32(legacy, 8, 3);
        put_u32(legacy, 12, 1234);
        put_u64(legacy, 16, static_cast<uint64_t>(0x1122334455667788ULL));
        put_u32(legacy, 24, 5);
        put_u32(legacy, 28, 7);
        put_u32(legacy, 32, 9);
        put_u32(legacy, 36, 2);
        const op::DecodedOp decoded = decode_single("draw decode", op::kNvnOpDraw, legacy);
        const op::Draw& value = std::get<op::Draw>(decoded.value);
        Fixture fixture;
        if (!record_decoded("draw record", fixture, decoded)) { continue; }
        expect_value("draw pipeline mode", fixture.state.pipeline.draw_mode, value.mode);
        expect_value("draw pipeline type", fixture.state.pipeline.index_type, value.type);
        const bool instanced = kind == 1 || kind == 4;
        if (kind < 2) {
            expect_value("draw calls", fixture.mock.draws.size(), size_t{1});
            expect_true("draw indexed empty", fixture.mock.draws_indexed.empty());
            if (!fixture.mock.draws.empty()) {
                const vkr::MockDrawCall& call = fixture.mock.draws[0];
                expect_value("draw command buffer", call.command_buffer, test_command_buffer());
                expect_value("draw vertex_count", call.vertex_count, value.count);
                expect_value("draw instance_count", call.instance_count, instanced ? value.instances : 1u);
                expect_value("draw first_vertex", call.first_vertex, value.first);
                expect_value("draw first_instance", call.first_instance, instanced ? value.base_instance : 0u);
            }
        } else {
            expect_value("draw indexed calls", fixture.mock.draws_indexed.size(), size_t{1});
            expect_true("draw empty", fixture.mock.draws.empty());
            if (!fixture.mock.draws_indexed.empty()) {
                const vkr::MockDrawIndexedCall& call = fixture.mock.draws_indexed[0];
                expect_value("draw indexed command buffer", call.command_buffer, test_command_buffer());
                expect_value("draw indexed index_count", call.index_count, value.count);
                expect_value("draw indexed instance_count", call.instance_count, instanced ? value.instances : 1u);
                expect_value("draw indexed first_index", call.first_index, 0u);
                expect_value("draw indexed vertex_offset", call.vertex_offset,
                             kind == 2 ? 0 : static_cast<int32_t>(value.base_vertex));
                expect_value("draw indexed first_instance", call.first_instance, instanced ? value.base_instance : 0u);
            }
        }
    }
}

void test_pool_and_image_state() {
    const op::DecodedOp ops[] = {
        {op::kNvnOpSetTexturePool, op::Pool{0x1000, 1, 2}},
        {op::kNvnOpSetSamplerPool, op::Pool{0x2000, 3, 4}},
        {op::kNvnOpSetTexturePool, op::Pool{0x3000, 5, 6}},
        {op::kNvnOpBindImage, op::BindImage{5, 126, 2, 1, {0x123456789ULL, 2}}},
        {op::kNvnOpBindImage, op::BindImage{5, 127, 1, 0, {3}}},
        {op::kNvnOpBindImage, op::BindImage{0, 127, 1, 0, {4}}},
    };
    Fixture fixture;
    for (const auto& decoded : ops) {
        expect_record_ok("binding preflight", vkr::validate_submission_op({}, decoded));
        if (!record_decoded("binding state", fixture, decoded)) { return; }
    }
    const auto& table = fixture.state.bindings;
    expect_true("texture pool replaced", table.texture_pool.pool == 0x3000 && table.texture_pool.generation == 5 &&
                                             table.texture_pool.native_epoch == 6);
    expect_true("sampler pool retained", table.sampler_pool.pool == 0x2000 && table.sampler_pool.generation == 3 &&
                                             table.sampler_pool.native_epoch == 4);
    expect_true("images use independent slots", table.images.size() == 3 && table.extra_textures.empty() &&
                                                   std::ranges::all_of(table.tex_mask, [](auto mask) { return !mask; }));
    if (table.images.size() != 3) { return; }
    const auto& images = table.images;
    expect_true("plural image retained", images[0].slot == 126 && images[0].handle == 0x123456789ULL &&
                                             images[0].stage == 5 && images[0].plural == 1);
    expect_true("image slot replaced", images[1].slot == 127 && images[1].handle == 3 && images[1].stage == 5 &&
                                           images[1].plural == 0);
    expect_true("other image stage", images[2].slot == 127 && images[2].handle == 4 && images[2].stage == 0);
}

void test_submission_preflight() {
    Fixture fixture;
    const auto& functions = fixture.context.functions;
    const op::DecodedOp barrier{op::kNvnOpBarrier, op::Barrier{1}};
    const op::DecodedOp viewport{op::kNvnOpSetViewport, op::Viewport{0, 0, 8, 16, -8}};
    const op::DecodedOp reverse_z{op::kNvnOpSetDepthRange, op::DepthRange{0, 0, 0x3f800000u, 0}};
    expect_record_ok("barrier preflight", vkr::validate_submission_op(functions, barrier));
    expect_record_ok("flipped viewport", vkr::validate_submission_op(functions, viewport));
    expect_record_ok("reverse depth range", vkr::validate_submission_op(functions, reverse_z));
    expect_record_error("missing submission function", vkr::validate_submission_op({}, barrier),
                        vkr::VkRecordResultCode::MissingFunction, "vkCmdPipelineBarrier");

    const op::DecodedOp unsupported[] = {
        {op::kNvnOpDraw, op::Draw{}},
        {op::kNvnOpClearColor, op::ClearColor{}},
        {op::kNvnOpClearDepthStencil, op::ClearDepthStencil{}},
        {op::kNvnOpDispatch, op::Dispatch{}},
        {op::kNvnOpReportCounter, op::ReportCounter{}},
        {op::kNvnOpFenceSync, op::FenceSync{}},
        {op::kNvnOpCopyBuffer, op::CopyBuffer{}},
    };
    for (const auto& decoded : unsupported) {
        const auto result = vkr::validate_submission_op(functions, decoded);
        expect_record_error("unsupported submission", result, vkr::VkRecordResultCode::UnsupportedOp,
                            op::op_code_name(decoded.code));
    }
    op::SetRaster bounds;
    bounds.which = vkr::kRasterWhichDepthBounds;
    bounds.values.min_depth = 1.0f;
    bounds.values.max_depth = 0.0f;
    const op::DecodedOp invalid[] = {
        {op::kNvnOpSetViewport, op::Viewport{0, 0, 0, -1, 8}},
        {op::kNvnOpSetViewport, op::Viewport{0, 0, 0, 8, std::numeric_limits<float>::infinity()}},
        {op::kNvnOpSetScissor, op::Scissor{0, -1, 0, -1, 8}},
        {op::kNvnOpSetScissor, op::Scissor{0, 0, INT32_MAX, 8, 8}},
        {op::kNvnOpSetScissor, op::Scissor{vkr::kMaxViewports, 0, 0, 8, 8}},
        {op::kNvnOpSetDepthRange, op::DepthRange{0, 0, 0, 0x40000000u}},
        {op::kNvnOpSetRaster, bounds},
        {op::kNvnOpSetSamplerPool, op::Draw{}},
        {op::kNvnOpBindImage, op::BindImage{0, 127, 2}},
        {op::kNvnOpBindImage, op::BindImage{0, 0, op::kMaxImageBinds + 1}},
    };
    for (const auto& decoded : invalid) {
        const auto result = vkr::validate_submission_op(functions, decoded);
        expect_record_error("invalid submission state", result, vkr::VkRecordResultCode::InvalidArgument);
    }
    const auto& mock = fixture.mock;
    expect_true("preflight emits no commands", mock.pipeline_barriers.empty() && mock.viewports.empty() &&
                                                   mock.draws.empty() && mock.depth_bounds.empty() &&
                                                   mock.scissors.empty());
}

void test_unsupported_op() {
    Fixture fixture;
    fixture.context.log = capture_log;
    fixture.context.log_user_data = nullptr;

    op::DecodedOp unsupported;
    unsupported.code = op::kNvnOpReportCounter;
    log_count = 0;
    last_log.clear();
    const vkr::VkRecordResult result = vkr::record_command_list(fixture.context, fixture.state, &unsupported, 1);
    expect_record_error("unsupported op", result, vkr::VkRecordResultCode::UnsupportedOp, "REPORT_COUNTER", "25");
    expect_value("unsupported op log count", log_count, 1);
    expect_true("unsupported op log text", last_log.find("REPORT_COUNTER") != std::string::npos);

    op::DecodedOp unknown;
    unknown.code = 999;
    log_count = 0;
    last_log.clear();
    const vkr::VkRecordResult unknown_result =
        vkr::record_command_list(fixture.context, fixture.state, &unknown, 1);
    expect_record_error("unknown op", unknown_result, vkr::VkRecordResultCode::UnsupportedOp, "UNKNOWN", "999");
    expect_value("unknown op log count", log_count, 1);
    expect_true("unknown op log text", last_log.find("999") != std::string::npos);

    std::vector<uint8_t> buffer_legacy(32, 0);
    put_u64(buffer_legacy, 16, static_cast<uint64_t>(0x1000ULL));
    const op::DecodedOp bind_buffer = decode_single("unsupported list bind_buffer decode", op::kNvnOpBindBuffer,
                                                    buffer_legacy);
    const op::DecodedOp ops[2] = {bind_buffer, unsupported};
    log_count = 0;
    const vkr::VkRecordResult list_result = vkr::record_command_list(fixture.context, fixture.state, ops, 2);
    expect_record_error("unsupported list", list_result, vkr::VkRecordResultCode::UnsupportedOp, "REPORT_COUNTER");
    expect_true("unsupported list state unchanged", fixture.state.bindings.extra_buffers.empty());
    expect_true("unsupported list no Vulkan call", fixture.mock.viewports.empty() && fixture.mock.draws.empty());
}

} // namespace

int main() {
    test_viewport();
    test_viewport_validation();
    test_scissor();
    test_render_targets();
    test_clear_color();
    test_clear_depth_stencil();
    test_stencil();
    test_blend_color();
    test_alpha_ref();
    test_barrier();
    test_depth_range();
    test_set_raster();
    test_bind_vertex_stream();
    test_bind_vertex_attrib();
    test_bind_buffer();
    test_bind_buffer_host_override();
    test_bind_texture();
    test_set_pool();
    test_bind_program();
    test_bind_state();
    test_draw();
    test_pool_and_image_state();
    test_submission_preflight();
    test_unsupported_op();
    return failures == 0 ? 0 : 1;
}
