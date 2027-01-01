// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "op_decode.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <iterator>
#include <string>
#include <vector>

namespace op = asagiri_op;

#ifdef ASAGIRI_TEST_COMPACT_STREAM
void check_stream(const std::vector<uint8_t>& wire);
#endif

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

void expect_ok(const char* what, const op::DecodeResult& result) {
    if (result.code != op::DecodeResultCode::Ok) {
        std::fprintf(stderr, "%s: decode failed: %s\n", what, result.error.c_str());
        failures++;
    }
}

void expect_error(const char* what, const op::DecodeResult& result, op::DecodeResultCode code,
                  const char* text1 = nullptr, const char* text2 = nullptr) {
    if (result.code != code) {
        std::fprintf(stderr, "%s: result code %u is not %u (%s)\n", what, static_cast<unsigned>(result.code),
                     static_cast<unsigned>(code), result.error.c_str());
        failures++;
    }
    if (!result.ops.empty()) {
        std::fprintf(stderr, "%s: error result has decoded ops\n", what);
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

void append_u32(std::vector<uint8_t>& out, uint32_t value) {
    out.push_back(static_cast<uint8_t>(value & 0xFFu));
    out.push_back(static_cast<uint8_t>((value >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>((value >> 16) & 0xFFu));
    out.push_back(static_cast<uint8_t>((value >> 24) & 0xFFu));
}

void append_header(std::vector<uint8_t>& list, uint32_t code, uint32_t bytes, uint32_t raw_bytes,
                   uint32_t native_bytes) {
    append_u32(list, code);
    append_u32(list, bytes);
    append_u32(list, raw_bytes);
    append_u32(list, native_bytes);
}

void append_entry(std::vector<uint8_t>& list, uint32_t code, const std::vector<uint8_t>& legacy,
                  const std::vector<uint8_t>& native) {
    const uint32_t raw_bytes = static_cast<uint32_t>(legacy.size());
    const uint32_t native_bytes = static_cast<uint32_t>(native.size());
    append_header(list, code, raw_bytes + native_bytes, raw_bytes, native_bytes);
    list.insert(list.end(), legacy.begin(), legacy.end());
    list.insert(list.end(), native.begin(), native.end());
}

std::vector<uint8_t> make_native(uint32_t size, uint32_t version = op::kNativeVersion) {
    std::vector<uint8_t> native(size, 0);
    if (size >= op::kNativeHeaderBytes) {
        put_u32(native, 0, version);
        put_u32(native, 4, size);
    }
    return native;
}

op::DecodeResult decode(const std::vector<uint8_t>& list) {
    auto result = op::decode_command_list(list.data(), list.size());
#ifdef ASAGIRI_TEST_COMPACT_STREAM
    // Exercise the same field assertions and malformed payloads through both paths.
    op::DecodedStream stream;
    std::string error;
    const bool ok = op::decode_command_stream_append(list.data(), list.size(), stream, error);
    expect_value("compact success", ok, result.code == op::DecodeResultCode::Ok);
    expect_value("compact status", stream.status, result.code);
    expect_value("compact diagnostic", error, result.error);
    expect_value("compact count", stream.ops.size(), result.ops.size());
    if (ok && stream.ops.size() == result.ops.size()) {
        for (size_t i = 0; i < stream.ops.size(); ++i) {
            auto& legacy = result.ops[i];
            op::DecodedOp expanded;
            stream.ops[i].expand(stream, expanded);
            expect_value("compact opcode", expanded.code, legacy.code);
            expect_value("compact offset", expanded.offset, legacy.offset);
            expect_value("compact type", expanded.value.index(), legacy.value.index());
            legacy = expanded;
        }
    }
#endif
    return result;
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

void expect_target(const char* what, const op::Target& target, uint64_t texture, uint32_t generation,
                   uint32_t has_view, uint32_t seed) {
    expect_value(what, target.texture, texture);
    expect_value(what, target.generation, generation);
    expect_value(what, target.has_view, has_view);
    expect_value(what, target.view.flags, seed + 1);
    expect_value(what, target.view.base_level, seed + 2);
    expect_value(what, target.view.level_count, seed + 3);
    expect_value(what, target.view.base_layer, seed + 4);
    expect_value(what, target.view.layer_count, seed + 5);
    expect_value(what, target.view.format, seed + 6);
    for (uint32_t i = 0; i < 4; ++i) { expect_value(what, target.view.swizzle[i], seed + 7 + i); }
    expect_value(what, target.view.depth_stencil_mode, seed + 11);
    expect_value(what, target.view.target, seed + 12);
}

void test_draw() {
    std::vector<uint8_t> legacy(40, 0);
    put_u32(legacy, 0, 2);
    put_u32(legacy, 4, 1);
    put_u32(legacy, 8, 3);
    put_u32(legacy, 12, 1234);
    put_u64(legacy, 16, static_cast<uint64_t>(0x1122334455667788ULL));
    put_u32(legacy, 24, 5);
    put_u32(legacy, 28, 7);
    put_u32(legacy, 32, 9);
    put_u32(legacy, 36, 2);
    std::vector<uint8_t> list;
    append_entry(list, op::kNvnOpDraw, legacy, {});
    const op::DecodeResult result = decode(list);
    expect_ok("draw", result);
    expect_value("draw ops", result.ops.size(), size_t{1});
    if (result.ops.size() != 1) { return; }
    expect_value("draw code", result.ops[0].code, op::kNvnOpDraw);
    const op::Draw& value = std::get<op::Draw>(result.ops[0].value);
    expect_value("draw kind", value.kind, 2u);
    expect_value("draw mode", value.mode, 1u);
    expect_value("draw type", value.type, 3u);
    expect_value("draw count", value.count, 1234u);
    expect_value("draw first", value.first, 5u);
    expect_value("draw base_vertex", value.base_vertex, 7u);
    expect_value("draw base_instance", value.base_instance, 9u);
    expect_value("draw instances", value.instances, 2u);
    expect_value("draw address", value.address, UINT64_C(0x1122334455667788));
}

void test_bind_texture() {
    std::vector<uint8_t> legacy(24, 0);
    put_u32(legacy, 0, 3);
    put_u32(legacy, 4, 17);
    put_u64(legacy, 8, static_cast<uint64_t>(0xAABBCCDDEEFF0011ULL));
    put_u32(legacy, 16, 1);
    std::vector<uint8_t> list;
    append_entry(list, op::kNvnOpBindTexture, legacy, {});
    const op::DecodeResult result = decode(list);
    expect_ok("bind_texture", result);
    expect_value("bind_texture ops", result.ops.size(), size_t{1});
    if (result.ops.size() != 1) { return; }
    const op::BindTexture& value = std::get<op::BindTexture>(result.ops[0].value);
    expect_value("bind_texture stage", value.stage, 3u);
    expect_value("bind_texture slot", value.slot, 17u);
    expect_value("bind_texture handle", value.handle, UINT64_C(0xAABBCCDDEEFF0011));
    expect_value("bind_texture plural", value.plural, 1u);
    expect_true("bind_texture legacy only", !value.has_native);
}

void test_bind_buffer() {
    std::vector<uint8_t> legacy(40, 0);
    put_u32(legacy, 0, 2);
    put_u32(legacy, 4, 1);
    put_u32(legacy, 8, 5);
    put_u32(legacy, 12, 1);
    put_u64(legacy, 16, 0x0102030405060708ULL);
    put_u64(legacy, 24, 0x1000ULL);
    std::vector<uint8_t> list;
    append_entry(list, op::kNvnOpBindBuffer, legacy, {});
    const op::DecodeResult result = decode(list);
    expect_ok("bind_buffer", result);
    expect_value("bind_buffer ops", result.ops.size(), size_t{1});
    if (result.ops.size() != 1) { return; }
    const op::BindBuffer& value = std::get<op::BindBuffer>(result.ops[0].value);
    expect_value("bind_buffer kind", value.kind, 2u);
    expect_value("bind_buffer stage", value.stage, 1u);
    expect_value("bind_buffer slot", value.slot, 5u);
    expect_value("bind_buffer plural", value.plural, 1u);
    expect_value("bind_buffer addr", value.addr, UINT64_C(0x0102030405060708));
    expect_value("bind_buffer size", value.size, UINT64_C(0x1000));
    expect_true("bind_buffer legacy only", !value.has_native);
}

void test_native_bindings() {
    const uint64_t texture = 0x12345678ABCDEF00ULL;
    const uint64_t buffer = 0xFEDCBA9876543210ULL;
    for (uint32_t resolved : {0u, 1u}) {
        std::vector<uint8_t> list;
        std::vector<uint8_t> native = make_native(24);
        put_u64(native, 8, texture);
        put_u32(native, 16, 9);
        put_u32(native, 20, resolved);
        append_entry(list, op::kNvnOpBindTexture, std::vector<uint8_t>(24), native);
        put_u64(native, 8, buffer);
        put_u32(native, 16, 3);
        append_entry(list, op::kNvnOpBindBuffer, std::vector<uint8_t>(32), native);

        const op::DecodeResult result = decode(list);
        expect_ok("native bindings", result);
        expect_value("native bindings count", result.ops.size(), size_t{2});
        if (result.ops.size() != 2) { continue; }
        const auto& tex = std::get<op::BindTexture>(result.ops[0].value);
        expect_true("bind_texture has_native", tex.has_native);
        expect_value("bind_texture texture", tex.texture, texture);
        expect_value("bind_texture generation", tex.generation, 9u);
        expect_value("bind_texture resolved", tex.resolved, resolved);
        const auto& buf = std::get<op::BindBuffer>(result.ops[1].value);
        expect_true("bind_buffer has_native", buf.has_native);
        expect_value("bind_buffer buffer", buf.buffer, buffer);
        expect_value("bind_buffer generation", buf.generation, 3u);
        expect_value("bind_buffer resolved", buf.resolved, resolved);
    }

    for (uint32_t code : {op::kNvnOpBindTexture, op::kNvnOpBindBuffer}) {
        std::vector<uint8_t> legacy(code == op::kNvnOpBindTexture ? 24 : 32);
        for (uint32_t size : {16u, 32u}) {
            std::vector<uint8_t> list;
            append_entry(list, code, legacy, make_native(size));
            expect_error("binding native size", decode(list), op::DecodeResultCode::InvalidNativeBlock);
        }
        std::vector<uint8_t> list;
        append_entry(list, code, legacy, make_native(24, 2));
        expect_error("binding native version", decode(list), op::DecodeResultCode::InvalidNativeVersion);
        list.clear();
        legacy.resize(legacy.size() - 8);
        append_entry(list, code, legacy, make_native(24));
        expect_error("short binding payload", decode(list), op::DecodeResultCode::InvalidLegacyPayload);
    }
}

void test_bind_vertex_stream() {
    std::vector<uint8_t> legacy(136, 0);
    put_u32(legacy, 0, 3);
    for (uint32_t i = 0; i < 16; ++i) {
        put_u32(legacy, 4 + i * 4, 16 + i * 4);
        put_u32(legacy, 68 + i * 4, i % 3);
    }
    std::vector<uint8_t> list;
    append_entry(list, op::kNvnOpBindVertexStream, legacy, {});
    const op::DecodeResult result = decode(list);
    expect_ok("bind_vertex_stream", result);
    expect_value("bind_vertex_stream ops", result.ops.size(), size_t{1});
    if (result.ops.size() != 1) { return; }
    const op::BindVertexStream& value = std::get<op::BindVertexStream>(result.ops[0].value);
    expect_value("bind_vertex_stream count", value.count, 3u);
    for (uint32_t i = 0; i < 16; ++i) {
        expect_value("bind_vertex_stream stride", value.stride[i], 16 + i * 4);
        expect_value("bind_vertex_stream divisor", value.divisor[i], i % 3);
    }
}

void test_viewport() {
    std::vector<uint8_t> legacy(24, 0);
    put_u32(legacy, 0, 2);
    put_f32(legacy, 4, -1.5f);
    put_f32(legacy, 8, 2.25f);
    put_f32(legacy, 12, 640.5f);
    put_f32(legacy, 16, 360.25f);
    std::vector<uint8_t> list;
    append_entry(list, op::kNvnOpSetViewport, legacy, {});
    const op::DecodeResult result = decode(list);
    expect_ok("viewport", result);
    expect_value("viewport ops", result.ops.size(), size_t{1});
    if (result.ops.size() != 1) { return; }
    const op::Viewport& value = std::get<op::Viewport>(result.ops[0].value);
    expect_value("viewport index", value.index, 2u);
    expect_value("viewport x", value.x, -1.5f);
    expect_value("viewport y", value.y, 2.25f);
    expect_value("viewport width", value.width, 640.5f);
    expect_value("viewport height", value.height, 360.25f);
}

void test_scissor() {
    std::vector<uint8_t> legacy(24, 0);
    put_u32(legacy, 0, 1);
    put_u32(legacy, 4, static_cast<uint32_t>(-10));
    put_u32(legacy, 8, 20u);
    put_u32(legacy, 12, 100u);
    put_u32(legacy, 16, 200u);
    std::vector<uint8_t> list;
    append_entry(list, op::kNvnOpSetScissor, legacy, {});
    const op::DecodeResult result = decode(list);
    expect_ok("scissor", result);
    expect_value("scissor ops", result.ops.size(), size_t{1});
    if (result.ops.size() != 1) { return; }
    const op::Scissor& value = std::get<op::Scissor>(result.ops[0].value);
    expect_value("scissor index", value.index, 1u);
    expect_value("scissor x", value.x, -10);
    expect_value("scissor y", value.y, 20);
    expect_value("scissor width", value.width, 100);
    expect_value("scissor height", value.height, 200);
}

void test_render_targets() {
    std::vector<uint8_t> legacy(512, 0);
    put_u32(legacy, 0, 2);
    for (uint32_t i = 0; i < 8; ++i) {
        put_target(legacy, 8 + i * 56, 0x100000000ULL + i, 100 + i, i & 1u, 10 + i * 10);
    }
    put_target(legacy, 456, 0x200000000ULL, 200, 1, 200);
    std::vector<uint8_t> list;
    append_entry(list, op::kNvnOpSetRenderTargets, legacy, {});
    const op::DecodeResult result = decode(list);
    expect_ok("render_targets", result);
    expect_value("render_targets ops", result.ops.size(), size_t{1});
    if (result.ops.size() != 1) { return; }
    const op::RenderTargets& value = std::get<op::RenderTargets>(result.ops[0].value);
    expect_value("render_targets count", value.count, 2u);
    for (uint32_t i = 0; i < 8; ++i) {
        expect_target("render_targets color", value.color[i], 0x100000000ULL + i, 100 + i, i & 1u,
                      10 + i * 10);
    }
    expect_target("render_targets depth", value.depth, 0x200000000ULL, 200, 1, 200);
}

void test_stencil() {
    std::vector<uint8_t> legacy(16, 0);
    put_u32(legacy, 0, 1);
    put_u32(legacy, 4, 3);
    put_u32(legacy, 8, 0xAB);
    put_u32(legacy, 12, 0x12345678);
    std::vector<uint8_t> list;
    append_entry(list, op::kNvnOpSetStencil, legacy, {});
    const op::DecodeResult result = decode(list);
    expect_ok("stencil", result);
    expect_value("stencil ops", result.ops.size(), size_t{1});
    if (result.ops.size() != 1) { return; }
    const op::Stencil& value = std::get<op::Stencil>(result.ops[0].value);
    expect_value("stencil which", value.which, 1u);
    expect_value("stencil face", value.face, 3u);
    expect_value("stencil value", value.value, 0xABu);
    expect_value("stencil reserved", value.reserved, 0x12345678u);
}

void test_blend_color() {
    std::vector<uint8_t> legacy(16, 0);
    put_u32(legacy, 0, 0x3F800000);
    put_u32(legacy, 4, 0x3F000000);
    put_u32(legacy, 8, 0x00000000);
    put_u32(legacy, 12, 0xBF800000);
    std::vector<uint8_t> list;
    append_entry(list, op::kNvnOpSetBlendColor, legacy, {});
    const op::DecodeResult result = decode(list);
    expect_ok("blend_color", result);
    expect_value("blend_color ops", result.ops.size(), size_t{1});
    if (result.ops.size() != 1) { return; }
    const op::BlendColor& value = std::get<op::BlendColor>(result.ops[0].value);
    expect_value("blend_color 0", value.color[0], 0x3F800000u);
    expect_value("blend_color 1", value.color[1], 0x3F000000u);
    expect_value("blend_color 2", value.color[2], 0x00000000u);
    expect_value("blend_color 3", value.color[3], 0xBF800000u);
}

void test_alpha_ref() {
    std::vector<uint8_t> legacy(8, 0);
    put_u32(legacy, 0, 0x3E800000);
    put_u32(legacy, 4, 0xDEADBEEF);
    std::vector<uint8_t> list;
    append_entry(list, op::kNvnOpSetAlphaRef, legacy, {});
    const op::DecodeResult result = decode(list);
    expect_ok("alpha_ref", result);
    expect_value("alpha_ref ops", result.ops.size(), size_t{1});
    if (result.ops.size() != 1) { return; }
    const op::AlphaRef& value = std::get<op::AlphaRef>(result.ops[0].value);
    expect_value("alpha_ref bits", value.bits, 0x3E800000u);
    expect_value("alpha_ref reserved", value.reserved, 0xDEADBEEFu);
}

void test_barrier() {
    std::vector<uint8_t> legacy(8, 0);
    put_u32(legacy, 0, 0x1FFu);
    put_u32(legacy, 4, 0xDEADBEEFu);
    std::vector<uint8_t> list;
    append_entry(list, op::kNvnOpBarrier, legacy, {});
    const op::DecodeResult result = decode(list);
    expect_ok("barrier", result);
    expect_value("barrier ops", result.ops.size(), size_t{1});
    if (result.ops.size() != 1) { return; }
    expect_value("barrier code", result.ops[0].code, op::kNvnOpBarrier);
    const op::Barrier& value = std::get<op::Barrier>(result.ops[0].value);
    expect_value("barrier bits", value.bits, 0x1FFu);
    expect_value("barrier reserved", value.reserved, 0xDEADBEEFu);
    const char* name = op::op_code_name(op::kNvnOpBarrier);
    expect_true("barrier name", name != nullptr && std::strcmp(name, "BARRIER") == 0);
}

void test_depth_range() {
    std::vector<uint8_t> legacy(16, 0);
    put_u32(legacy, 0, 1);
    put_u32(legacy, 4, 2);
    put_u32(legacy, 8, 0x00000000);
    put_u32(legacy, 12, 0x3F800000);
    std::vector<uint8_t> list;
    append_entry(list, op::kNvnOpSetDepthRange, legacy, {});
    const op::DecodeResult result = decode(list);
    expect_ok("depth_range", result);
    expect_value("depth_range ops", result.ops.size(), size_t{1});
    if (result.ops.size() != 1) { return; }
    const op::DepthRange& value = std::get<op::DepthRange>(result.ops[0].value);
    expect_value("depth_range index", value.index, 1u);
    expect_value("depth_range mode", value.depth_mode, 2u);
    expect_value("depth_range near_bits", value.near_bits, 0x00000000u);
    expect_value("depth_range far_bits", value.far_bits, 0x3F800000u);
}

void test_clear_color() {
    std::vector<uint8_t> legacy(24, 0);
    put_u32(legacy, 0, 5);
    put_u32(legacy, 4, 0xF);
    put_u32(legacy, 8, 0x11111111);
    put_u32(legacy, 12, 0x22222222);
    put_u32(legacy, 16, 0x33333333);
    put_u32(legacy, 20, 0x44444444);
    std::vector<uint8_t> list;
    append_entry(list, op::kNvnOpClearColor, legacy, {});
    const op::DecodeResult result = decode(list);
    expect_ok("clear_color", result);
    expect_value("clear_color ops", result.ops.size(), size_t{1});
    if (result.ops.size() != 1) { return; }
    const op::ClearColor& value = std::get<op::ClearColor>(result.ops[0].value);
    expect_value("clear_color index", value.index, 5u);
    expect_value("clear_color mask", value.mask, 0xFu);
    expect_value("clear_color 0", value.color[0], 0x11111111u);
    expect_value("clear_color 1", value.color[1], 0x22222222u);
    expect_value("clear_color 2", value.color[2], 0x33333333u);
    expect_value("clear_color 3", value.color[3], 0x44444444u);
}

void test_clear_depth_stencil() {
    std::vector<uint8_t> legacy(16, 0);
    put_u32(legacy, 0, 0x3F800000);
    put_u32(legacy, 4, 1);
    put_u32(legacy, 8, 0x55);
    put_u32(legacy, 12, 0xFF);
    std::vector<uint8_t> list;
    append_entry(list, op::kNvnOpClearDepthStencil, legacy, {});
    const op::DecodeResult result = decode(list);
    expect_ok("clear_depth_stencil", result);
    expect_value("clear_depth_stencil ops", result.ops.size(), size_t{1});
    if (result.ops.size() != 1) { return; }
    const op::ClearDepthStencil& value = std::get<op::ClearDepthStencil>(result.ops[0].value);
    expect_value("clear_depth_stencil depth_bits", value.depth_bits, 0x3F800000u);
    expect_value("clear_depth_stencil depth_enable", value.depth_enable, 1u);
    expect_value("clear_depth_stencil stencil", value.stencil, 0x55u);
    expect_value("clear_depth_stencil stencil_mask", value.stencil_mask, 0xFFu);
}

void test_bind_state() {
    const uint32_t sizes[11] = {56, 64, 56, 32, 72, 144, 16, 24, 32, 24, 32};
    for (uint32_t kind = 0; kind <= 10; ++kind) {
        std::vector<uint8_t> legacy(32, 0);
        const uint32_t words = (kind % 5) + 1;
        put_u32(legacy, 0, kind);
        put_u32(legacy, 4, words);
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
                for (uint32_t i = 0; i < 4; ++i) {
                    put_u32(native, 52 + i * 4, 0x11111111u * (i + 1));
                }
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
                put_u64(native, 24, 0x0102030405060708ULL);
                break;
            default: break;
        }
        std::vector<uint8_t> list;
        append_entry(list, op::kNvnOpBindState, legacy, native);
        const op::DecodeResult result = decode(list);
        expect_ok("bind_state", result);
        expect_value("bind_state ops", result.ops.size(), size_t{1});
        if (result.ops.size() != 1) { continue; }
        const op::BindState& state = std::get<op::BindState>(result.ops[0].value);
        expect_value("bind_state kind", state.kind, kind);
        expect_value("bind_state words", state.words, words);
        for (uint32_t i = 0; i < 5; ++i) {
            expect_value("bind_state w", state.w[i], 0x100 + kind * 0x10 + i);
        }
        expect_value("bind_state values kind", state.values.kind, kind);
        switch (kind) {
            case 0:
                expect_value("bind_state logic_op", state.values.logic_op, 5u);
                expect_value("bind_state alpha_test", state.values.alpha_test, 9u);
                for (uint32_t i = 0; i < 8; ++i) {
                    expect_value("bind_state blend_enable", state.values.blend_enable[i], i + 1);
                }
                break;
            case 1:
                expect_value("bind_state depth_test_enable", state.values.depth_test_enable, 20u);
                expect_value("bind_state depth_write_enable", state.values.depth_write_enable, 21u);
                expect_value("bind_state depth_func", state.values.depth_func, 22u);
                expect_value("bind_state stencil_test_enable", state.values.stencil_test_enable, 23u);
                expect_value("bind_state front_func", state.values.front_func, 24u);
                expect_value("bind_state front_fail", state.values.front_fail, 25u);
                expect_value("bind_state front_zfail", state.values.front_zfail, 26u);
                expect_value("bind_state front_zpass", state.values.front_zpass, 27u);
                expect_value("bind_state back_func", state.values.back_func, 28u);
                expect_value("bind_state back_fail", state.values.back_fail, 29u);
                expect_value("bind_state back_zfail", state.values.back_zfail, 30u);
                expect_value("bind_state back_zpass", state.values.back_zpass, 31u);
                break;
            case 2:
                expect_value("bind_state target", state.values.target, 1u);
                expect_value("bind_state advanced_mode", state.values.advanced_mode, 2u);
                expect_value("bind_state advanced_overlap", state.values.advanced_overlap, 3u);
                expect_value("bind_state advanced_premultiplied_src", state.values.advanced_premultiplied_src, 1u);
                expect_value("bind_state advanced_normalized_dst", state.values.advanced_normalized_dst, 0u);
                expect_value("bind_state rgb_equation", state.values.rgb_equation, 4u);
                expect_value("bind_state alpha_equation", state.values.alpha_equation, 5u);
                for (uint32_t i = 0; i < 4; ++i) {
                    expect_value("bind_state blend_func", state.values.blend_func[i], 6 + i);
                }
                break;
            case 3:
                expect_value("bind_state cull_face", state.values.cull_face, 2u);
                expect_value("bind_state front_face", state.values.front_face, 1u);
                expect_value("bind_state polygon_mode", state.values.polygon_mode, 3u);
                expect_value("bind_state polygon_offset_enables", state.values.polygon_offset_enables, 4u);
                break;
            case 4:
                expect_value("bind_state enable", state.values.enable, 1u);
                expect_value("bind_state alpha_to_coverage_enable", state.values.alpha_to_coverage_enable, 0u);
                expect_value("bind_state dither", state.values.dither, 1u);
                expect_value("bind_state sample_locations_enable", state.values.sample_locations_enable, 1u);
                expect_value("bind_state grid_enable", state.values.grid_enable, 0u);
                expect_value("bind_state samples", state.values.samples, 4u);
                expect_value("bind_state coverage_modulation_mode", state.values.coverage_modulation_mode, 2u);
                expect_value("bind_state raster_samples", state.values.raster_samples, 8u);
                expect_value("bind_state coverage_to_color_enable", state.values.coverage_to_color_enable, 1u);
                expect_value("bind_state coverage_to_color_output", state.values.coverage_to_color_output, 3u);
                for (uint32_t i = 0; i < 4; ++i) {
                    expect_value("bind_state sample_locations", state.values.sample_locations[i],
                                 0x11111111u * (i + 1));
                }
                break;
            case 5:
                for (uint32_t r = 0; r < 8; ++r) {
                    for (uint32_t c = 0; c < 4; ++c) {
                        expect_value("bind_state channel_mask", state.values.channel_mask[r][c], r * 4 + c + 1);
                    }
                }
                break;
            case 6: expect_value("bind_state patches", state.values.patches, 7u); break;
            case 7:
                expect_value("bind_state inner_levels 0", state.values.inner_levels[0], 1.5f);
                expect_value("bind_state inner_levels 1", state.values.inner_levels[1], 2.25f);
                break;
            case 8:
                expect_value("bind_state outer_levels 0", state.values.outer_levels[0], 1.25f);
                expect_value("bind_state outer_levels 1", state.values.outer_levels[1], 2.5f);
                expect_value("bind_state outer_levels 2", state.values.outer_levels[2], 3.75f);
                expect_value("bind_state outer_levels 3", state.values.outer_levels[3], 4.0f);
                break;
            case 9:
                expect_value("bind_state restart_enable", state.values.restart_enable, 1u);
                expect_value("bind_state restart_index", state.values.restart_index, 0x1234u);
                break;
            case 10:
                expect_value("bind_state form", state.values.form, 3u);
                expect_value("bind_state condition", state.values.condition, 1u);
                expect_value("bind_state sync", state.values.sync, UINT64_C(0x0102030405060708));
                break;
            default: break;
        }
    }
}

void test_bind_program() {
    std::vector<uint8_t> legacy(744, 0);
    const uint64_t program = static_cast<uint64_t>(0x1122334455667788ULL);
    const uint64_t set_ns = 0x8877665544332211ULL;
    put_u64(legacy, 0, program);
    put_u64(legacy, 8, set_ns);
    put_u32(legacy, 16, 0x05);
    put_u32(legacy, 20, 0x03);
    put_u32(legacy, 24, 178);
    put_u32(legacy, 28, 0xDEADBEEF); // Reserved word
    for (uint32_t i = 0; i < 178; ++i) { put_u32(legacy, 32 + i * 4, 0x1000 + i); }
    std::vector<uint8_t> native = make_native(40 + 2 * 112);
    put_u64(native, 8, program);
    put_u32(native, 16, 0xABCDEF01);
    put_u32(native, 20, 0x05);
    put_u64(native, 24, set_ns);
    put_u32(native, 32, 0x03);
    put_u32(native, 36, 2);
    const size_t r0 = 40;
    put_u32(native, r0 + 0, 0);
    put_u32(native, r0 + 4, 0);
    put_u32(native, r0 + 8, 0x10);
    put_u32(native, r0 + 12, 0x20);
    put_u32(native, r0 + 16, 0x30);
    put_u32(native, r0 + 20, 0x40);
    put_u32(native, r0 + 24, 0x50);
    put_u32(native, r0 + 28, 0x60);
    put_u32(native, r0 + 32, 0x70);
    put_u32(native, r0 + 36, 0x80);
    put_u32(native, r0 + 40, 0x90);
    put_u32(native, r0 + 44, 0xA0);
    put_u32(native, r0 + 48, 0xB0);
    put_u32(native, r0 + 52, 0xC0);
    put_u32(native, r0 + 56, 2);
    put_u32(native, r0 + 60, 1);
    put_u32(native, r0 + 64, 0x24);
    put_u32(native, r0 + 68, 0x33);
    put_u32(native, r0 + 72, 2);
    put_u32(native, r0 + 76, 0x48);
    put_u32(native, r0 + 80, 0x66);
    const size_t r1 = 40 + 112;
    put_u32(native, r1 + 0, 2);
    put_u32(native, r1 + 4, 1);
    for (uint32_t i = 0; i < 17; ++i) { put_u32(native, r1 + 8 + i * 4, 100 + i); }
    std::vector<uint8_t> list;
    append_entry(list, op::kNvnOpBindProgram, legacy, native);
    const op::DecodeResult result = decode(list);
    expect_ok("bind_program", result);
    expect_value("bind_program ops", result.ops.size(), size_t{1});
    if (result.ops.size() != 1) { return; }
    const op::BindProgram& value = std::get<op::BindProgram>(result.ops[0].value);
    expect_value("bind_program program", value.program, program);
    expect_value("bind_program set_ns", value.set_ns, set_ns);
    expect_value("bind_program stage_mask", value.stage_mask, 0x05u);
    expect_value("bind_program program_mask", value.program_mask, 0x03u);
    expect_value("bind_program word_count", value.word_count, 178u);
    for (uint32_t i = 0; i < 178; ++i) {
        expect_value("bind_program word", value.words[i], 0x1000 + i);
    }
    expect_value("bind_program generation", value.generation, 0xABCDEF01u);
    expect_value("bind_program stage_count", value.stage_count, 2u);
    const op::ProgramStage& graphics = value.stages[0];
    expect_value("bind_program graphics stage", graphics.stage, 0u);
    expect_value("bind_program graphics kind", graphics.kind, 0u);
    expect_value("bind_program code_offset", graphics.code_offset, 0x10u);
    expect_value("bind_program cb_offset", graphics.cb_offset, 0x20u);
    expect_value("bind_program header_value", graphics.header_value, 0x30u);
    expect_value("bind_program header_control", graphics.header_control, 0x40u);
    expect_value("bind_program fragment_d8", graphics.fragment_d8, 0x50u);
    expect_value("bind_program fragment_489", graphics.fragment_489, 0x60u);
    expect_value("bind_program fragment_65b", graphics.fragment_65b, 0x70u);
    expect_value("bind_program fragment_1d5", graphics.fragment_1d5, 0x80u);
    expect_value("bind_program fragment_3d0", graphics.fragment_3d0, 0x90u);
    expect_value("bind_program fragment_3d1", graphics.fragment_3d1, 0xA0u);
    expect_value("bind_program fragment_084", graphics.fragment_084, 0xB0u);
    expect_value("bind_program fragment_3c7", graphics.fragment_3c7, 0xC0u);
    expect_value("bind_program xfb_count", graphics.xfb_count, 2u);
    expect_value("bind_program xfb0 buffer", graphics.xfb[0].buffer_index, 1u);
    expect_value("bind_program xfb0 stride", graphics.xfb[0].stride, 0x24u);
    expect_value("bind_program xfb0 layout", graphics.xfb[0].layout_id, 0x33u);
    expect_value("bind_program xfb1 buffer", graphics.xfb[1].buffer_index, 2u);
    expect_value("bind_program xfb1 stride", graphics.xfb[1].stride, 0x48u);
    expect_value("bind_program xfb1 layout", graphics.xfb[1].layout_id, 0x66u);
    expect_value("bind_program xfb2 buffer", graphics.xfb[2].buffer_index, 0u);
    expect_value("bind_program xfb3 buffer", graphics.xfb[3].buffer_index, 0u);
    const op::ProgramStage& compute = value.stages[1];
    expect_value("bind_program compute stage", compute.stage, 2u);
    expect_value("bind_program compute kind", compute.kind, 1u);
    expect_value("bind_program compute_code_offset", compute.compute_code_offset, 100u);
    expect_value("bind_program compute_cb_offset", compute.compute_cb_offset, 101u);
    expect_value("bind_program compute_h6fc", compute.compute_h6fc, 102u);
    expect_value("bind_program compute_h710", compute.compute_h710, 103u);
    expect_value("bind_program compute_h70c", compute.compute_h70c, 104u);
    expect_value("bind_program compute_block_x", compute.compute_block_x, 105u);
    expect_value("bind_program compute_block_y", compute.compute_block_y, 106u);
    expect_value("bind_program compute_block_z", compute.compute_block_z, 107u);
    expect_value("bind_program compute_shared_bytes", compute.compute_shared_bytes, 108u);
    expect_value("bind_program compute_local_pos", compute.compute_local_pos, 109u);
    expect_value("bind_program compute_local_neg", compute.compute_local_neg, 110u);
    expect_value("bind_program compute_local_crs", compute.compute_local_crs, 111u);
    expect_value("bind_program compute_barriers", compute.compute_barriers, 112u);
    expect_value("bind_program compute_h6f8", compute.compute_h6f8, 113u);
    expect_value("bind_program compute_h778_low", compute.compute_h778_low, 114u);
    expect_value("bind_program compute_h778_high", compute.compute_h778_high, 115u);
    expect_value("bind_program compute_flags", compute.compute_flags, 116u);
}

void test_bind_vertex_attrib() {
    std::vector<uint8_t> legacy(72, 0);
    put_u32(legacy, 0, 3);
    for (uint32_t i = 0; i < 16; ++i) { put_u32(legacy, 4 + i * 4, 0x2000 + i); }
    std::vector<uint8_t> native = make_native(8 + 3 * 16);
    put_u32(native, 8, 1);
    put_u32(native, 12, 10);
    put_u32(native, 16, 20);
    put_u32(native, 20, 1);
    put_u32(native, 24, 0);
    put_u32(native, 28, 1023);
    put_u32(native, 32, 16383);
    put_u32(native, 36, 31);
    put_u32(native, 40, 1);
    put_u32(native, 44, 0);
    put_u32(native, 48, 0);
    put_u32(native, 52, 0);
    std::vector<uint8_t> list;
    append_entry(list, op::kNvnOpBindVertexAttrib, legacy, native);
    const op::DecodeResult result = decode(list);
    expect_ok("bind_vertex_attrib", result);
    expect_value("bind_vertex_attrib ops", result.ops.size(), size_t{1});
    if (result.ops.size() != 1) { return; }
    const op::BindVertexAttrib& value = std::get<op::BindVertexAttrib>(result.ops[0].value);
    expect_value("bind_vertex_attrib count", value.count, 3u);
    for (uint32_t i = 0; i < 16; ++i) {
        expect_value("bind_vertex_attrib w", value.w[i], 0x2000 + i);
    }
    expect_value("bind_vertex_attrib 0 enabled", value.attribs[0].enabled, 1u);
    expect_value("bind_vertex_attrib 0 format", value.attribs[0].format_index, 10u);
    expect_value("bind_vertex_attrib 0 offset", value.attribs[0].relative_offset, 20u);
    expect_value("bind_vertex_attrib 0 stream", value.attribs[0].stream_index, 1u);
    expect_value("bind_vertex_attrib 1 enabled", value.attribs[1].enabled, 0u);
    expect_value("bind_vertex_attrib 1 format", value.attribs[1].format_index, 1023u);
    expect_value("bind_vertex_attrib 1 offset", value.attribs[1].relative_offset, 16383u);
    expect_value("bind_vertex_attrib 1 stream", value.attribs[1].stream_index, 31u);
    expect_value("bind_vertex_attrib 2 enabled", value.attribs[2].enabled, 1u);
    expect_value("bind_vertex_attrib 2 format", value.attribs[2].format_index, 0u);
    expect_value("bind_vertex_attrib 2 offset", value.attribs[2].relative_offset, 0u);
    expect_value("bind_vertex_attrib 2 stream", value.attribs[2].stream_index, 0u);
    expect_value("bind_vertex_attrib 3 enabled", value.attribs[3].enabled, 0u);
}

void test_set_raster() {
    const uint32_t sizes[6] = {24, 16, 24, 16, 16, 16};
    for (uint32_t which = 0; which <= 5; ++which) {
        // Padding after the known words must not displace the native polygon offset.
        std::vector<uint8_t> legacy(which == 2 ? 96 : 16, 0);
        put_u32(legacy, 0, which);
        put_u32(legacy, 4, 0x11);
        put_u32(legacy, 8, 0x22);
        put_u32(legacy, 12, 0x33);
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
        std::vector<uint8_t> list;
        append_entry(list, op::kNvnOpSetRaster, legacy, native);
        const op::DecodeResult result = decode(list);
        expect_ok("set_raster", result);
        expect_value("set_raster ops", result.ops.size(), size_t{1});
        if (result.ops.size() != 1) { continue; }
        const op::SetRaster& raster = std::get<op::SetRaster>(result.ops[0].value);
        expect_value("set_raster which", raster.which, which);
        expect_value("set_raster w0", raster.w[0], 0x11u);
        expect_value("set_raster w1", raster.w[1], 0x22u);
        expect_value("set_raster w2", raster.w[2], 0x33u);
        expect_value("set_raster values which", raster.values.which, which);
        switch (which) {
            case 0:
                expect_value("set_raster depth_bounds_enabled", raster.values.depth_bounds_enabled, 1u);
                expect_value("set_raster min_depth", raster.values.min_depth, 0.25f);
                expect_value("set_raster max_depth", raster.values.max_depth, 0.75f);
                break;
            case 1: expect_value("set_raster discard", raster.values.discard, 1u); break;
            case 2:
                expect_value("set_raster polygon_offset_factor", raster.values.polygon_offset_factor, 5.0f);
                expect_value("set_raster polygon_offset_units", raster.values.polygon_offset_units, 2.5f);
                expect_value("set_raster polygon_offset_clamp", raster.values.polygon_offset_clamp, 4.0f);
                break;
            case 3: expect_value("set_raster depth_clamp_near", raster.values.depth_clamp_near, 1u); break;
            case 4: expect_value("set_raster line_width", raster.values.line_width, 3.5f); break;
            case 5: expect_value("set_raster point_size", raster.values.point_size, 8.0f); break;
            default: break;
        }
    }
}

void test_set_pool() {
    expect_value("set_texture_pool op code", op::kNvnOpSetTexturePool, 1u);
    expect_value("set_sampler_pool op code", op::kNvnOpSetSamplerPool, 2u);
    const char* texture_name = op::op_code_name(1);
    expect_true("set_texture_pool name", texture_name != nullptr && std::strcmp(texture_name, "SET_TEXTURE_POOL") == 0);
    const char* sampler_name = op::op_code_name(2);
    expect_true("set_sampler_pool name", sampler_name != nullptr && std::strcmp(sampler_name, "SET_SAMPLER_POOL") == 0);

    std::vector<uint8_t> texture(16, 0);
    put_u64(texture, 0, static_cast<uint64_t>(0x1122334455667788ULL));
    put_u32(texture, 8, 7u);
    put_u32(texture, 12, 3u);
    std::vector<uint8_t> texture_list;
    append_entry(texture_list, op::kNvnOpSetTexturePool, texture, {});
    const op::DecodeResult texture_result = decode(texture_list);
    expect_ok("set_texture_pool", texture_result);
    expect_value("set_texture_pool ops", texture_result.ops.size(), size_t{1});
    if (texture_result.ops.size() == 1) {
        expect_value("set_texture_pool code", texture_result.ops[0].code, op::kNvnOpSetTexturePool);
        const op::SetPool& value = std::get<op::SetPool>(texture_result.ops[0].value);
        expect_value("set_texture_pool pool", value.pool, static_cast<uint64_t>(0x1122334455667788ULL));
        expect_value("set_texture_pool generation", value.generation, 7u);
        expect_value("set_texture_pool native_epoch", value.native_epoch, 3u);
    }

    std::vector<uint8_t> sampler(16, 0);
    put_u64(sampler, 0, static_cast<uint64_t>(0xAABBCCDDEEFF0011ULL));
    put_u32(sampler, 8, 11u);
    put_u32(sampler, 12, 5u);
    std::vector<uint8_t> sampler_list;
    append_entry(sampler_list, op::kNvnOpSetSamplerPool, sampler, {});
    const op::DecodeResult sampler_result = decode(sampler_list);
    expect_ok("set_sampler_pool", sampler_result);
    expect_value("set_sampler_pool ops", sampler_result.ops.size(), size_t{1});
    if (sampler_result.ops.size() == 1) {
        expect_value("set_sampler_pool code", sampler_result.ops[0].code, op::kNvnOpSetSamplerPool);
        const op::SetPool& value = std::get<op::SetPool>(sampler_result.ops[0].value);
        expect_value("set_sampler_pool pool", value.pool, static_cast<uint64_t>(0xAABBCCDDEEFF0011ULL));
        expect_value("set_sampler_pool generation", value.generation, 11u);
        expect_value("set_sampler_pool native_epoch", value.native_epoch, 5u);
    }
}

void test_set_pool_errors() {
    {
        std::vector<uint8_t> list;
        append_entry(list, op::kNvnOpSetTexturePool, std::vector<uint8_t>(8, 0), {});
        expect_error("set_texture_pool short payload", decode(list), op::DecodeResultCode::InvalidLegacyPayload,
                     "raw_bytes 8 is not 16");
    }
    {
        std::vector<uint8_t> list;
        append_entry(list, op::kNvnOpSetSamplerPool, std::vector<uint8_t>(16, 0), make_native(8));
        expect_error("set_sampler_pool with native block", decode(list), op::DecodeResultCode::InvalidNativeBlock,
                     "native_bytes");
    }
    {
        std::vector<uint8_t> list;
        append_header(list, 25, 0, 0, 0);
        expect_error("report counter malformed payload", decode(list), op::DecodeResultCode::InvalidLegacyPayload,
                     "raw_bytes");
    }
}

void test_header_parsing() {
    std::vector<uint8_t> list;
    append_u32(list, op::kNvnOpSetAlphaRef);
    append_u32(list, 8);
    append_u32(list, 8);
    append_u32(list, 0);
    append_u32(list, 0x3E800000);
    append_u32(list, 0xCAFEBABE);
    const op::DecodeResult result = decode(list);
    expect_ok("header parsing", result);
    expect_value("header parsing ops", result.ops.size(), size_t{1});
    if (result.ops.size() != 1) { return; }
    expect_value("header parsing code", result.ops[0].code, op::kNvnOpSetAlphaRef);
    const op::AlphaRef& value = std::get<op::AlphaRef>(result.ops[0].value);
    expect_value("header parsing bits", value.bits, 0x3E800000u);
    expect_value("header parsing reserved", value.reserved, 0xCAFEBABEu);
}

void test_error_cases() {
    std::vector<uint8_t> short_header(15, 0);
    expect_error("truncated header", decode(short_header), op::DecodeResultCode::TruncatedHeader,
                 "header needs 16 bytes");

    std::vector<uint8_t> truncated;
    append_header(truncated, op::kNvnOpDraw, 40, 40, 0);
    truncated.resize(truncated.size() + 16, 0);
    expect_error("truncated payload", decode(truncated), op::DecodeResultCode::TruncatedPayload,
                 "payload needs 40 bytes");

    std::vector<uint8_t> unknown;
    append_header(unknown, 999, 0, 0, 0);
    expect_error("unknown op", decode(unknown), op::DecodeResultCode::UnsupportedOp, "UNKNOWN", "999");

    std::vector<uint8_t> unsupported;
    append_entry(unsupported, 8, std::vector<uint8_t>(8), {});
    expect_error("unexpanded CALL", decode(unsupported), op::DecodeResultCode::UnsupportedOp, "CALL", "8");

    std::vector<uint8_t> bad_align;
    append_header(bad_align, op::kNvnOpDraw, 20, 20, 0);
    bad_align.resize(bad_align.size() + 20, 0);
    expect_error("bytes not multiple of 8", decode(bad_align), op::DecodeResultCode::InvalidEntrySize,
                 "not a multiple of 8");

    std::vector<uint8_t> bad_raw_align;
    append_header(bad_raw_align, op::kNvnOpDraw, 24, 20, 4);
    bad_raw_align.resize(bad_raw_align.size() + 24, 0);
    expect_error("raw_bytes not multiple of 8", decode(bad_raw_align), op::DecodeResultCode::InvalidEntrySize,
                 "raw_bytes 20");

    std::vector<uint8_t> bad_split;
    append_header(bad_split, op::kNvnOpDraw, 40, 32, 0);
    bad_split.resize(bad_split.size() + 40, 0);
    expect_error("raw plus native mismatch", decode(bad_split), op::DecodeResultCode::InvalidEntrySize,
                 "is not bytes");

    std::vector<uint8_t> typed_native;
    append_entry(typed_native, op::kNvnOpDraw, std::vector<uint8_t>(40, 0), make_native(8));
    expect_error("typed op with native", decode(typed_native), op::DecodeResultCode::InvalidNativeBlock,
                 "native_bytes 8");

    std::vector<uint8_t> raw_no_native;
    append_entry(raw_no_native, op::kNvnOpBindVertexAttrib, std::vector<uint8_t>(72, 0), {});
    expect_error("raw op without native", decode(raw_no_native), op::DecodeResultCode::InvalidNativeBlock,
                 "native_bytes is 0");

    std::vector<uint8_t> small_legacy;
    append_entry(small_legacy, op::kNvnOpDraw, std::vector<uint8_t>(24, 0), {});
    expect_error("legacy too small", decode(small_legacy), op::DecodeResultCode::InvalidLegacyPayload,
                 "less than legacy size 40");

    std::vector<uint8_t> short_barrier;
    append_entry(short_barrier, op::kNvnOpBarrier, {}, {});
    expect_error("barrier payload too small", decode(short_barrier), op::DecodeResultCode::InvalidLegacyPayload,
                 "less than legacy size 8");

    std::vector<uint8_t> barrier_with_native;
    append_entry(barrier_with_native, op::kNvnOpBarrier, std::vector<uint8_t>(8, 0), make_native(8));
    expect_error("barrier typed op with native", decode(barrier_with_native), op::DecodeResultCode::InvalidNativeBlock,
                 "native_bytes 8");

    expect_error("null data", op::decode_command_list(nullptr, 4), op::DecodeResultCode::InvalidArgument,
                 "data is NULL");

    const op::DecodeResult empty_null = op::decode_command_list(nullptr, 0);
    expect_value("null data zero length code", empty_null.code, op::DecodeResultCode::Ok);
    expect_true("null data zero length ops empty", empty_null.ops.empty());

    std::vector<uint8_t> empty_list;
    const op::DecodeResult empty_result = decode(empty_list);
    expect_value("empty list code", empty_result.code, op::DecodeResultCode::Ok);
    expect_true("empty list ops empty", empty_result.ops.empty());

    std::vector<uint8_t> valid_then_bad;
    std::vector<uint8_t> draw_legacy(40, 0);
    put_u32(draw_legacy, 12, 1);
    append_entry(valid_then_bad, op::kNvnOpDraw, draw_legacy, {});
    append_header(valid_then_bad, 999, 0, 0, 0);
    expect_error("valid then bad", decode(valid_then_bad), op::DecodeResultCode::UnsupportedOp, "UNKNOWN",
                 "999");
}

void test_native_errors() {
    {
        std::vector<uint8_t> list;
        append_entry(list, op::kNvnOpBindProgram, std::vector<uint8_t>(736), make_native(40));
        expect_error("short program", decode(list), op::DecodeResultCode::InvalidLegacyPayload,
                     "less than legacy size 744");
    }
    {
        std::vector<uint8_t> list;
        append_entry(list, op::kNvnOpBindProgram, std::vector<uint8_t>(744), make_native(32));
        expect_error("short native program", decode(list), op::DecodeResultCode::InvalidNativeBlock,
                     "truncated native program header");
    }
    {
        std::vector<uint8_t> list;
        std::vector<uint8_t> legacy(32);
        put_u32(legacy, 4, 1);
        append_entry(list, op::kNvnOpBindState, legacy, make_native(8));
        expect_error("short native state", decode(list), op::DecodeResultCode::InvalidNativeBlock, "native_bytes 8");
    }
    {
        std::vector<uint8_t> list;
        append_entry(list, op::kNvnOpSetRaster, std::vector<uint8_t>(16), make_native(8));
        expect_error("short native raster", decode(list), op::DecodeResultCode::InvalidNativeBlock, "native_bytes 8");
    }
    {
        std::vector<uint8_t> legacy(72, 0);
        put_u32(legacy, 0, 1);
        std::vector<uint8_t> native = make_native(8 + 16, 2);
        std::vector<uint8_t> list;
        append_entry(list, op::kNvnOpBindVertexAttrib, legacy, native);
        expect_error("native version mismatch", decode(list), op::DecodeResultCode::InvalidNativeVersion,
                     "native_version 2");
    }
    {
        std::vector<uint8_t> legacy(72, 0);
        put_u32(legacy, 0, 1);
        std::vector<uint8_t> native = make_native(24);
        put_u32(native, 4, 32);
        std::vector<uint8_t> list;
        append_entry(list, op::kNvnOpBindVertexAttrib, legacy, native);
        expect_error("native declared bytes mismatch", decode(list), op::DecodeResultCode::InvalidNativeBlock,
                     "declares 32 bytes");
    }
    {
        std::vector<uint8_t> legacy(32, 0);
        put_u32(legacy, 0, 0);
        put_u32(legacy, 4, 1);
        std::vector<uint8_t> native = make_native(56);
        put_u32(native, 8, 1);
        std::vector<uint8_t> list;
        append_entry(list, op::kNvnOpBindState, legacy, native);
        expect_error("state kind mismatch", decode(list), op::DecodeResultCode::InvalidNativeBlock,
                     "native state kind 1");
    }
    {
        std::vector<uint8_t> legacy(32, 0);
        put_u32(legacy, 0, 11);
        put_u32(legacy, 4, 1);
        std::vector<uint8_t> native = make_native(56);
        put_u32(native, 8, 11);
        std::vector<uint8_t> list;
        append_entry(list, op::kNvnOpBindState, legacy, native);
        expect_error("state kind greater than 10", decode(list), op::DecodeResultCode::InvalidLegacyPayload,
                     "greater than 10");
    }
    {
        std::vector<uint8_t> legacy(32, 0);
        put_u32(legacy, 0, 0);
        put_u32(legacy, 4, 0);
        std::vector<uint8_t> native = make_native(56);
        put_u32(native, 8, 0);
        std::vector<uint8_t> list;
        append_entry(list, op::kNvnOpBindState, legacy, native);
        expect_error("state words zero", decode(list), op::DecodeResultCode::InvalidLegacyPayload,
                     "is not 1..5");
    }
    {
        std::vector<uint8_t> legacy(32, 0);
        put_u32(legacy, 0, 0);
        put_u32(legacy, 4, 1);
        std::vector<uint8_t> native = make_native(64);
        put_u32(native, 8, 0);
        std::vector<uint8_t> list;
        append_entry(list, op::kNvnOpBindState, legacy, native);
        expect_error("state native size mismatch", decode(list), op::DecodeResultCode::InvalidNativeBlock,
                     "is not 56");
    }
    {
        std::vector<uint8_t> legacy(16, 0);
        put_u32(legacy, 0, 0);
        std::vector<uint8_t> native = make_native(24);
        put_u32(native, 8, 1);
        std::vector<uint8_t> list;
        append_entry(list, op::kNvnOpSetRaster, legacy, native);
        expect_error("raster which mismatch", decode(list), op::DecodeResultCode::InvalidNativeBlock,
                     "native raster which 1");
    }
    {
        std::vector<uint8_t> legacy(16, 0);
        put_u32(legacy, 0, 6);
        std::vector<uint8_t> native = make_native(16);
        put_u32(native, 8, 6);
        std::vector<uint8_t> list;
        append_entry(list, op::kNvnOpSetRaster, legacy, native);
        expect_error("raster which greater than 5", decode(list), op::DecodeResultCode::InvalidLegacyPayload,
                     "greater than 5");
    }
    {
        std::vector<uint8_t> legacy(72, 0);
        put_u32(legacy, 0, 17);
        std::vector<uint8_t> native = make_native(8 + 17 * 16);
        std::vector<uint8_t> list;
        append_entry(list, op::kNvnOpBindVertexAttrib, legacy, native);
        expect_error("attrib count greater than 16", decode(list), op::DecodeResultCode::InvalidLegacyPayload,
                     "greater than 16");
    }
    {
        std::vector<uint8_t> legacy(72, 0);
        put_u32(legacy, 0, 1);
        std::vector<uint8_t> native = make_native(8 + 2 * 16);
        std::vector<uint8_t> list;
        append_entry(list, op::kNvnOpBindVertexAttrib, legacy, native);
        expect_error("attrib native size mismatch", decode(list), op::DecodeResultCode::InvalidNativeBlock,
                     "for count 1");
    }
    {
        std::vector<uint8_t> legacy(512, 0);
        put_u32(legacy, 0, 9);
        std::vector<uint8_t> list;
        append_entry(list, op::kNvnOpSetRenderTargets, legacy, {});
        expect_error("render target count greater than 8", decode(list),
                     op::DecodeResultCode::InvalidLegacyPayload, "greater than 8");
    }
    auto make_program = [](uint32_t stage_count, uint32_t xfb_count, uint32_t stage_kind, uint32_t stage_value) {
        std::vector<uint8_t> legacy(744, 0);
        put_u64(legacy, 0, 0x1000);
        put_u64(legacy, 8, 0x2000);
        put_u32(legacy, 16, 0x01);
        put_u32(legacy, 20, 0x01);
        put_u32(legacy, 24, 0);
        std::vector<uint8_t> native = make_native(40 + stage_count * 112);
        put_u64(native, 8, 0x1000);
        put_u32(native, 16, 1);
        put_u32(native, 20, 0x01);
        put_u64(native, 24, 0x2000);
        put_u32(native, 32, 0x01);
        put_u32(native, 36, stage_count);
        if (stage_count > 0) {
            put_u32(native, 40 + 0, stage_value);
            put_u32(native, 40 + 4, stage_kind);
            put_u32(native, 40 + 56, xfb_count);
        }
        std::vector<uint8_t> list;
        append_entry(list, op::kNvnOpBindProgram, legacy, native);
        return list;
    };
    expect_error("program stage_count greater than 6", decode(make_program(7, 0, 0, 0)),
                 op::DecodeResultCode::InvalidNativeBlock, "stage_count 7");
    expect_error("program xfb_count greater than 4", decode(make_program(1, 5, 0, 0)),
                 op::DecodeResultCode::InvalidNativeBlock, "xfb_count 5");
    expect_error("program stage kind greater than 1", decode(make_program(1, 0, 2, 0)),
                 op::DecodeResultCode::InvalidNativeBlock, "kind 2");
    expect_error("program stage index greater than 5", decode(make_program(1, 0, 0, 6)),
                 op::DecodeResultCode::InvalidNativeBlock, "stage 6");
}

// NvnOpCode order and padded payload sizes from ScarletNX nvn_cmdlist.h. CALL is expanded by its serializer.
struct WireEntry {
    const char* name;
    std::vector<uint8_t> raw;
    std::vector<uint8_t> native;

    WireEntry(const char* name, uint32_t bytes, uint32_t side_bytes = 0)
        : name(name), raw(bytes), native(make_native(side_bytes)) {}
};

void put_words(std::vector<uint8_t>& raw, size_t offset, std::initializer_list<uint32_t> words) {
    for (uint32_t word : words) {
        put_u32(raw, offset, word);
        offset += 4;
    }
}

void expect_wire_error(uint32_t code, const WireEntry& entry, op::DecodeResultCode reason) {
    std::vector<uint8_t> list;
    append_entry(list, op::kNvnOpBarrier, std::vector<uint8_t>(8), {});
    append_entry(list, code, entry.raw, entry.native);
    expect_error(entry.name, decode(list), reason, "offset 24", entry.name);
}

void test_wire_errors(uint32_t code, const WireEntry& entry) {
    using Error = op::DecodeResultCode;
    WireEntry bad = entry;
    bad.raw.resize(entry.raw.size() - 8);
    expect_wire_error(code, bad, Error::InvalidLegacyPayload);
    bad.raw.resize(entry.raw.size() + 8);
    expect_wire_error(code, bad, Error::InvalidLegacyPayload);
    bad = entry;
    bad.native = make_native(8);
    expect_wire_error(code, bad, Error::InvalidNativeBlock);

    if (code != op::kNvnOpReportCounter && code != op::kNvnOpResetCounter) { return; }
    bad = entry;
    put_u32(bad.native, 0, 2);
    expect_wire_error(code, bad, Error::InvalidNativeVersion);
    auto mismatch = [&](size_t offset) {
        bad = entry;
        put_u32(bad.native, offset, 0);
        expect_wire_error(code, bad, Error::InvalidNativeBlock);
    };
    mismatch(8);
    if (code == op::kNvnOpReportCounter) {
        for (size_t offset : {16, 24, 28, 32}) { mismatch(offset); }
    } else {
        mismatch(12);
    }
    std::vector<uint8_t> list;
    append_entry(list, code, entry.raw, {});
    const auto result = decode(list);
    expect_ok("counter without side block", result);
    expect_value("legacy counter count", result.ops.size(), size_t{1});
    if (result.ops.size() != 1) { return; }
    const auto& value = result.ops[0].value;
    const bool native = code == op::kNvnOpReportCounter ? std::get<op::ReportCounter>(value).has_native
                                                       : std::get<op::ResetCounter>(value).has_native;
    expect_true("legacy counter", !native);
}

void test_wire_bounds(const WireEntry* entries) {
    constexpr auto invalid = op::DecodeResultCode::InvalidLegacyPayload;
    auto bad_word = [&](uint32_t code, size_t offset, uint32_t word) {
        auto bad = entries[code];
        put_u32(bad.raw, offset, word);
        expect_wire_error(code, bad, invalid);
    };
    bad_word(op::kNvnOpClearTexture, 56, 3);
    bad_word(op::kNvnOpReportCounter, 0, 17);
    bad_word(op::kNvnOpResetCounter, 0, 17);
    bad_word(op::kNvnOpBindImage, 0, 6);
    bad_word(op::kNvnOpBindImage, 4, 113);
    bad_word(op::kNvnOpBindImage, 4, UINT32_MAX);
    bad_word(op::kNvnOpBindImage, 8, 0);
    bad_word(op::kNvnOpBindImage, 8, 17);
    bad_word(op::kNvnOpTransformFeedback, 0, 4);
    bad_word(op::kNvnOpCopyBufferTexture, 100, 2);
    bad_word(op::kNvnOpDownsample, 112, 2);

    for (uint32_t code : {op::kNvnOpCopyBuffer, op::kNvnOpClearBuffer}) {
        auto bad = entries[code];
        put_u64(bad.raw, 0, UINT64_MAX - 3);
        expect_wire_error(code, bad, invalid);
    }
    auto copy = entries[op::kNvnOpCopyBuffer];
    put_u64(copy.raw, 8, UINT64_MAX - 3);
    expect_wire_error(op::kNvnOpCopyBuffer, copy, invalid);

    auto update = entries[op::kNvnOpUpdateUniform];
    update.raw.resize(16);
    expect_wire_error(op::kNvnOpUpdateUniform, update, invalid);
    for (uint32_t words : {0u, 2u, 186u}) {
        update.raw.resize(24 + 4 * words);
        put_words(update.raw, 8, {1024, 0, words});
        if (words != 0) { put_u32(update.raw, update.raw.size() - 4, 0xdeadbeef); }
        std::vector<uint8_t> list;
        append_entry(list, op::kNvnOpUpdateUniform, update.raw, {});
        const auto result = decode(list);
        expect_ok("valid uniform payload", result);
        expect_value("uniform op count", result.ops.size(), size_t{1});
        if (result.ops.size() != 1) { continue; }
        const auto& value = std::get<op::UpdateUniform>(result.ops[0].value);
        expect_value("uniform word count", value.words, words);
        if (words != 0) { expect_value("last uniform word", value.data[words - 1], 0xdeadbeefu); }
    }
    put_u32(update.raw, 16, 187);
    update.raw.resize(776);
    expect_wire_error(op::kNvnOpUpdateUniform, update, invalid);
    bad_word(op::kNvnOpUpdateUniform, 16, UINT32_MAX);
    bad_word(op::kNvnOpUpdateUniform, 16, 2);
    update.raw.resize(32);
    put_words(update.raw, 12, {0xfffffffc, 2});
    expect_wire_error(op::kNvnOpUpdateUniform, update, invalid);
    put_u32(update.raw, 12, 0);
    put_u64(update.raw, 0, UINT64_MAX - 3);
    expect_wire_error(op::kNvnOpUpdateUniform, update, invalid);
}

constexpr uint64_t kWireSrc = 0x1122334455667700;
constexpr uint64_t kWireDst = 0x8877665544332200;
constexpr uint64_t kWireBytes = 0x100000080;

void fill_wire_entries(WireEntry* entries) {
    for (uint32_t code : {op::kNvnOpSetTexturePool, op::kNvnOpSetSamplerPool}) {
        put_u64(entries[code].raw, 0, kWireSrc + code);
        put_words(entries[code].raw, 8, {code + 10, code + 20});
    }
    put_u32(entries[op::kNvnOpBindState].raw, 4, 1);
    put_words(entries[op::kNvnOpDispatch].raw, 0, {2, 3, 4, 5});
    put_target(entries[op::kNvnOpClearTexture].raw, 0, kWireDst, 7, 1, 10);
    put_words(entries[op::kNvnOpClearTexture].raw, 56, {2, 15, 1, 2, 3, 4, 5, 6, 10, 11, 12, 13});
    put_target(entries[op::kNvnOpCopyTexture].raw, 0, kWireDst, 7, 1, 10);
    put_target(entries[op::kNvnOpCopyTexture].raw, 56, kWireSrc, 8, 1, 20);
    put_words(entries[op::kNvnOpCopyTexture].raw, 112, {9, 10, 1, 2, 3, 4, 5, 6, 11, 12, 13, 14, 15, 16});
    put_words(entries[op::kNvnOpReportCounter].raw, 0, {15, 42});
    put_u64(entries[op::kNvnOpReportCounter].raw, 8, kWireDst);
    put_u32(entries[op::kNvnOpReportCounter].native, 8, 15);
    put_u64(entries[op::kNvnOpReportCounter].native, 16, kWireDst);
    put_words(entries[op::kNvnOpReportCounter].native, 24, {1, 4, 4});
    put_words(entries[op::kNvnOpBindImage].raw, 0, {5, 112, 16, 1});
    for (uint32_t i = 0; i < 16; ++i) { put_u64(entries[op::kNvnOpBindImage].raw, 16 + i * 8, kWireSrc + i); }
    put_words(entries[op::kNvnOpResetCounter].raw, 0, {6, 7});
    put_words(entries[op::kNvnOpResetCounter].native, 8, {6, 6});
    put_words(entries[op::kNvnOpTransformFeedback].raw, 0, {2, 3});
    put_u64(entries[op::kNvnOpTransformFeedback].raw, 8, kWireDst);
    put_u64(entries[op::kNvnOpSignalEvent].raw, 0, kWireDst);
    put_words(entries[op::kNvnOpSignalEvent].raw, 8, {12, 1, 99, 2});
    put_u64(entries[op::kNvnOpWaitEvent].raw, 0, kWireSrc);
    put_words(entries[op::kNvnOpWaitEvent].raw, 8, {13, 1, 101, 14});
    put_words(entries[op::kNvnOpReportValue].raw, 0, {123, 4});
    put_u64(entries[op::kNvnOpReportValue].raw, 8, kWireDst);
    put_u64(entries[op::kNvnOpFenceSync].raw, 0, kWireDst);
    put_words(entries[op::kNvnOpFenceSync].raw, 8, {8, 0, 1});
    put_u64(entries[op::kNvnOpWaitSync].raw, 0, kWireSrc);
    put_words(entries[op::kNvnOpWaitSync].raw, 8, {9, 10});
    put_u64(entries[op::kNvnOpCopyBuffer].raw, 0, kWireSrc);
    put_u64(entries[op::kNvnOpCopyBuffer].raw, 8, kWireDst);
    put_u64(entries[op::kNvnOpCopyBuffer].raw, 16, kWireBytes);
    put_u64(entries[op::kNvnOpClearBuffer].raw, 0, kWireDst);
    put_u64(entries[op::kNvnOpClearBuffer].raw, 8, kWireBytes);
    put_words(entries[op::kNvnOpClearBuffer].raw, 16, {0x11223344, 11});
    put_u64(entries[op::kNvnOpUpdateUniform].raw, 0, kWireDst);
    put_words(entries[op::kNvnOpUpdateUniform].raw, 8, {512, 64, 3, 90, 91, 92, 93});
    put_u64(entries[op::kNvnOpCopyBufferTexture].raw, 0, kWireSrc);
    put_target(entries[op::kNvnOpCopyBufferTexture].raw, 8, kWireDst, 7, 1, 10);
    put_words(entries[op::kNvnOpCopyBufferTexture].raw, 64, {1, 2, 3, 4, 5, 6, 3, 256, 2048, 1, 55});
    put_target(entries[op::kNvnOpDownsample].raw, 0, kWireSrc, 8, 1, 20);
    put_target(entries[op::kNvnOpDownsample].raw, 56, kWireDst, 7, 1, 10);
    put_words(entries[op::kNvnOpDownsample].raw, 112, {1, 9});
}

void check_wire_fields(const op::DecodeResult& result) {
    auto value = [&](uint32_t code) -> const op::DecodedValue& {
        return result.ops[code < 8 ? code - 1 : code - 2].value;
    };
    for (uint32_t code : {op::kNvnOpSetTexturePool, op::kNvnOpSetSamplerPool}) {
        const auto& pool = std::get<op::Pool>(value(code));
        expect_true("pool",
                    pool.pool == kWireSrc + code && pool.generation == code + 10 && pool.native_epoch == code + 20);
    }
    const auto& dispatch = std::get<op::Dispatch>(value(op::kNvnOpDispatch));
    expect_true("dispatch", dispatch.x == 2 && dispatch.y == 3 && dispatch.z == 4 && dispatch.reserved == 5);
    const auto& clear = std::get<op::ClearTexture>(value(op::kNvnOpClearTexture));
    expect_target("clear target", clear.target, kWireDst, 7, 1, 10);
    expect_true("clear kind and mask", clear.kind == 2 && clear.mask == 15);
    for (uint32_t i = 0; i < 4; ++i) { expect_value("clear color", clear.color[i], i + 10); }
    const auto& copy = std::get<op::CopyTexture>(value(op::kNvnOpCopyTexture));
    expect_target("copy destination", copy.dst, kWireDst, 7, 1, 10);
    expect_target("copy source", copy.src, kWireSrc, 8, 1, 20);
    expect_true("copy flags", copy.flags == 9 && copy.reserved == 10);
    const auto& report = std::get<op::ReportCounter>(value(op::kNvnOpReportCounter));
    expect_true("report counter", report.type == 15 && report.reserved == 42 && report.address == kWireDst &&
                                      report.has_native && report.query_kind == 1 && report.report_count == 4 &&
                                      report.stride == 4);
    const auto& images = std::get<op::BindImage>(value(op::kNvnOpBindImage));
    expect_true("images", images.stage == 5 && images.first == 112 && images.count == 16 && images.plural == 1);
    for (uint32_t i = 0; i < 16; ++i) { expect_value("image handle", images.handle[i], kWireSrc + i); }
    const auto& reset = std::get<op::ResetCounter>(value(op::kNvnOpResetCounter));
    expect_true("reset counter", reset.type == 6 && reset.reserved == 7 && reset.has_native &&
                                     reset.reset_word_table_index == 6);
    const auto& xfb = std::get<op::TransformFeedback>(value(op::kNvnOpTransformFeedback));
    expect_true("transform feedback", xfb.kind == 2 && xfb.reserved == 3 && xfb.address == kWireDst);
    const auto& signal = std::get<op::SignalEvent>(value(op::kNvnOpSignalEvent));
    expect_true("signal event", signal.event == kWireDst && signal.generation == 12 && signal.mode == 1 &&
                                    signal.value == 99 && signal.location == 2);
    const auto& wait = std::get<op::WaitEvent>(value(op::kNvnOpWaitEvent));
    expect_true("wait event", wait.event == kWireSrc && wait.generation == 13 && wait.mode == 1 && wait.value == 101 &&
                                  wait.reserved == 14);
    const auto& rv = std::get<op::ReportValue>(value(op::kNvnOpReportValue));
    expect_true("report value", rv.value == 123 && rv.reserved == 4 && rv.address == kWireDst);
    const auto& fence = std::get<op::FenceSync>(value(op::kNvnOpFenceSync));
    expect_true("fence sync",
                fence.sync == kWireDst && fence.generation == 8 && fence.condition == 0 && fence.flags == 1);
    const auto& sync = std::get<op::WaitSync>(value(op::kNvnOpWaitSync));
    expect_true("wait sync", sync.sync == kWireSrc && sync.generation == 9 && sync.reserved == 10);
    const auto& buffer = std::get<op::CopyBuffer>(value(op::kNvnOpCopyBuffer));
    expect_true("copy buffer", buffer.src == kWireSrc && buffer.dst == kWireDst && buffer.size == kWireBytes);
    const auto& fill = std::get<op::ClearBuffer>(value(op::kNvnOpClearBuffer));
    expect_true("clear buffer",
                fill.dst == kWireDst && fill.size == kWireBytes && fill.value == 0x11223344 && fill.reserved == 11);
    const auto& update = std::get<op::UpdateUniform>(value(op::kNvnOpUpdateUniform));
    expect_true("update uniform", update.address == kWireDst && update.size256 == 512 && update.offset == 64 &&
                                      update.words == 3 && update.reserved == 90);
    for (uint32_t i = 0; i < 3; ++i) { expect_value("uniform data", update.data[i], i + 91); }
    const auto& transfer = std::get<op::CopyBufferTexture>(value(op::kNvnOpCopyBufferTexture));
    expect_target("transfer target", transfer.target, kWireDst, 7, 1, 10);
    expect_true("transfer", transfer.buffer == kWireSrc && transfer.flags == 3 && transfer.row_stride == 256 &&
                                transfer.image_stride == 2048 && transfer.to_texture == 1 && transfer.reserved == 55);
    for (uint32_t i = 0; i < 6; ++i) {
        expect_value("clear region", clear.region[i], i + 1);
        expect_value("copy destination region", copy.dst_region[i], i + 1);
        expect_value("copy source region", copy.src_region[i], i + 11);
        expect_value("transfer region", transfer.region[i], i + 1);
    }
    const auto& down = std::get<op::Downsample>(value(op::kNvnOpDownsample));
    expect_target("downsample source", down.src, kWireSrc, 8, 1, 20);
    expect_target("downsample destination", down.dst, kWireDst, 7, 1, 10);
    expect_true("downsample", down.tiled == 1 && down.reserved == 9);
}

void test_all_wire_ops() {
    WireEntry entries[] = {
        {"NONE", 0},                      {"SET_TEXTURE_POOL", 16},         {"SET_SAMPLER_POOL", 16},
        {"SET_RENDER_TARGETS", 512},      {"SET_VIEWPORT", 24},             {"SET_SCISSOR", 24},
        {"CLEAR_COLOR", 24},              {"BARRIER", 8},                   {"CALL", 8},
        {"SET_STENCIL", 16},              {"SET_BLEND_COLOR", 16},          {"SET_ALPHA_REF", 8},
        {"BIND_TEXTURE", 24, 24},         {"BIND_BUFFER", 32, 24},          {"BIND_STATE", 32, 56},
        {"DRAW", 40},                     {"DISPATCH", 16},                 {"BIND_PROGRAM", 744, 40},
        {"SET_RASTER", 16, 24},           {"BIND_VERTEX_ATTRIB", 72, 8},    {"BIND_VERTEX_STREAM", 136},
        {"SET_DEPTH_RANGE", 16},          {"CLEAR_DEPTH_STENCIL", 16},      {"CLEAR_TEXTURE", 104},
        {"COPY_TEXTURE", 168},            {"REPORT_COUNTER", 16, 40},       {"BIND_IMAGE", 144},
        {"RESET_COUNTER", 8, 16},         {"TRANSFORM_FEEDBACK", 16},       {"SIGNAL_EVENT", 24},
        {"WAIT_EVENT", 24},               {"REPORT_VALUE", 16},             {"FENCE_SYNC", 24},
        {"WAIT_SYNC", 16},                {"COPY_BUFFER", 24},              {"CLEAR_BUFFER", 24},
        {"UPDATE_UNIFORM", 40},           {"COPY_BUFFER_TEXTURE", 112},     {"DOWNSAMPLE", 120},
    };
    static_assert(std::size(entries) == 39);
    fill_wire_entries(entries);
    test_wire_bounds(entries);

    std::vector<uint8_t> list;
    size_t offsets[std::size(entries)]{};
    for (uint32_t code = 1; code < std::size(entries); ++code) {
        if (code == 8) { continue; }
        const auto& entry = entries[code];
        const char* name = op::op_code_name(code);
        expect_true(entry.name, name != nullptr && std::strcmp(name, entry.name) == 0);
        if (code <= 2 || code == 16 || code >= 23) { test_wire_errors(code, entry); }
        offsets[code] = list.size();
        append_entry(list, code, entry.raw, entry.native);
    }
    const auto result = decode(list);
    expect_ok("all wire ops", result);
    expect_value("all wire ops count", result.ops.size(), size_t{37});
    if (result.ops.size() != 37) { return; }
    for (size_t i = 0; i < result.ops.size(); ++i) {
        const uint32_t code = static_cast<uint32_t>(i < 7 ? i + 1 : i + 2);
        expect_value(entries[code].name, result.ops[i].code, code);
        expect_value("wire offset", result.ops[i].offset, offsets[code]);
    }
    check_wire_fields(result);
#ifdef ASAGIRI_TEST_COMPACT_STREAM
    auto& program = entries[op::kNvnOpBindProgram];
    program.native = make_native(40 + 2 * op::kProgramStageRecordBytes);
    put_u32(program.native, 36, 2);
    put_words(program.native, 40 + 56, {1, 3, 32, 9});
    put_u32(program.native, 40 + op::kProgramStageRecordBytes, 1);
    list.clear();
    for (uint32_t code = 1; code < std::size(entries); ++code) {
        if (code != op::kNvnOpCall) { append_entry(list, code, entries[code].raw, entries[code].native); }
    }
    check_stream(list);
#endif
}

void test_multiple_ops() {
    std::vector<uint8_t> list;
    std::vector<uint8_t> draw(40, 0);
    put_u32(draw, 0, 1);
    put_u32(draw, 12, 7);
    append_entry(list, op::kNvnOpDraw, draw, {});
    std::vector<uint8_t> alpha(8, 0);
    put_u32(alpha, 0, 0x3F000000);
    append_entry(list, op::kNvnOpSetAlphaRef, alpha, {});
    std::vector<uint8_t> clear(24, 0);
    put_u32(clear, 0, 2);
    put_u32(clear, 4, 0x3);
    put_u32(clear, 8, 0x3F800000);
    append_entry(list, op::kNvnOpClearColor, clear, {});
    const op::DecodeResult result = decode(list);
    expect_ok("multiple ops", result);
    expect_value("multiple ops count", result.ops.size(), size_t{3});
    if (result.ops.size() != 3) { return; }
    expect_value("multiple ops code 0", result.ops[0].code, op::kNvnOpDraw);
    expect_value("multiple ops code 1", result.ops[1].code, op::kNvnOpSetAlphaRef);
    expect_value("multiple ops code 2", result.ops[2].code, op::kNvnOpClearColor);
    expect_value("multiple ops draw count", std::get<op::Draw>(result.ops[0].value).count, 7u);
    expect_value("multiple ops alpha bits", std::get<op::AlphaRef>(result.ops[1].value).bits, 0x3F000000u);
    expect_value("multiple ops clear index", std::get<op::ClearColor>(result.ops[2].value).index, 2u);
}

std::vector<uint8_t> make_effect_point_payload(const char* point_name, uint32_t declared_name_bytes) {
    const size_t actual = std::strlen(point_name);
    const size_t header = 8;
    std::vector<uint8_t> payload(header + actual, 0);
    put_u32(payload, 0, declared_name_bytes);
    put_u32(payload, 4, 0x5A5A5A5Au);
    std::memcpy(payload.data() + header, point_name, actual);
    while (payload.size() % 8 != 0) { payload.push_back(0); }
    return payload;
}

std::vector<uint8_t> make_bind_target_name_payload(const char* target_name, uint64_t texture,
                                                   uint32_t generation, uint32_t declared_name_bytes) {
    const size_t actual = std::strlen(target_name);
    const size_t header = 16;
    std::vector<uint8_t> payload(header + actual, 0);
    put_u64(payload, 0, texture);
    put_u32(payload, 8, generation);
    put_u32(payload, 12, declared_name_bytes);
    std::memcpy(payload.data() + header, target_name, actual);
    while (payload.size() % 8 != 0) { payload.push_back(0); }
    return payload;
}

void test_name_limits() {
    for (auto code : {op::kNvnOpEffectPoint, op::kNvnOpBindTargetName}) {
        for (unsigned n : {1u, 128u, 129u}) {
            std::string name(n, 'x');
            const bool bind = code == op::kNvnOpBindTargetName;
            std::vector<uint8_t> list;
            append_entry(list, code, bind ? make_bind_target_name_payload(name.c_str(), 1, 2, n)
                                          : make_effect_point_payload(name.c_str(), n), {});
            auto result = decode(list);
            if (n > 128) {
                expect_error("overlong synthetic name", result, op::DecodeResultCode::InvalidLegacyPayload);
                continue;
            }
            op::DecodedStream stream;
            std::string error;
            expect_true("compact name", op::decode_command_stream_append(list.data(), list.size(), stream, error));
            if (stream.ops.empty()) { continue; }
            expect_value("packed name bytes", stream.ops[0].arena.bytes, (bind ? 16u : 4u) + n);
            op::DecodedOp expanded;
            stream.ops[0].expand(stream, expanded);
            expect_true("expanded name", (bind ? std::get<op::BindTargetName>(expanded.value).view()
                                               : std::get<op::EffectPoint>(expanded.value).view()) == name);
        }
    }
}

void test_effect_point() {
    expect_value("effect_point op code", op::kNvnOpEffectPoint, 0x100u);
    const std::vector<uint8_t> payload = make_effect_point_payload("post_lit_ao", 11);
    std::vector<uint8_t> list;
    append_entry(list, op::kNvnOpEffectPoint, payload, {});
    const op::DecodeResult result = decode(list);
    expect_ok("effect_point", result);
    expect_value("effect_point ops", result.ops.size(), size_t{1});
    if (result.ops.size() != 1) { return; }
    expect_value("effect_point code", result.ops[0].code, 0x100u);
    const op::EffectPoint& value = std::get<op::EffectPoint>(result.ops[0].value);
    expect_value("effect_point name", value.view(), std::string_view("post_lit_ao"));
}

void test_effect_point_errors() {
    {
        const std::vector<uint8_t> payload = make_effect_point_payload("post_lit_ao", 11);
        std::vector<uint8_t> list;
        append_entry(list, op::kNvnOpEffectPoint, payload, make_native(8));
        expect_error("effect_point with native block", decode(list), op::DecodeResultCode::InvalidLegacyPayload,
                     "native_bytes");
    }
    {
        const std::vector<uint8_t> payload = make_effect_point_payload("", 0);
        std::vector<uint8_t> list;
        append_entry(list, op::kNvnOpEffectPoint, payload, {});
        expect_error("effect_point name_bytes 0", decode(list), op::DecodeResultCode::InvalidLegacyPayload,
                     "name_bytes");
    }
    {
        const std::vector<uint8_t> payload = make_effect_point_payload("post_lit_ao", 64);
        std::vector<uint8_t> list;
        append_entry(list, op::kNvnOpEffectPoint, payload, {});
        expect_error("effect_point name out of bounds", decode(list), op::DecodeResultCode::InvalidLegacyPayload,
                     "exceeds raw_bytes");
    }
    {
        std::vector<uint8_t> list;
        append_entry(list, op::kNvnOpEffectPoint, {}, {});
        expect_error("effect_point short payload", decode(list), op::DecodeResultCode::InvalidLegacyPayload,
                     "header size");
    }
}

void test_bind_target_name() {
    expect_value("bind_target_name op code", op::kNvnOpBindTargetName, 0x101u);
    const std::vector<uint8_t> payload =
        make_bind_target_name_payload("scene_color", static_cast<uint64_t>(0x1122334455667788ULL), 7, 11);
    std::vector<uint8_t> list;
    append_entry(list, op::kNvnOpBindTargetName, payload, {});
    const op::DecodeResult result = decode(list);
    expect_ok("bind_target_name", result);
    expect_value("bind_target_name ops", result.ops.size(), size_t{1});
    if (result.ops.size() != 1) { return; }
    expect_value("bind_target_name code", result.ops[0].code, 0x101u);
    const op::BindTargetName& value = std::get<op::BindTargetName>(result.ops[0].value);
    expect_value("bind_target_name texture", value.texture, uint64_t{static_cast<uint64_t>(0x1122334455667788ULL)});
    expect_value("bind_target_name generation", value.generation, 7u);
    expect_value("bind_target_name name", value.view(), std::string_view("scene_color"));
}

void test_bind_target_name_errors() {
    {
        const std::vector<uint8_t> payload =
            make_bind_target_name_payload("scene_color", 0x1000ULL, 7, 11);
        std::vector<uint8_t> list;
        append_entry(list, op::kNvnOpBindTargetName, payload, make_native(8));
        expect_error("bind_target_name with native block", decode(list), op::DecodeResultCode::InvalidLegacyPayload,
                     "native_bytes");
    }
    {
        const std::vector<uint8_t> payload = make_bind_target_name_payload("", 0x1000ULL, 7, 0);
        std::vector<uint8_t> list;
        append_entry(list, op::kNvnOpBindTargetName, payload, {});
        expect_error("bind_target_name name_bytes 0", decode(list), op::DecodeResultCode::InvalidLegacyPayload,
                     "name_bytes");
    }
    {
        const std::vector<uint8_t> payload = make_bind_target_name_payload("scene_color", 0x1000ULL, 7, 64);
        std::vector<uint8_t> list;
        append_entry(list, op::kNvnOpBindTargetName, payload, {});
        expect_error("bind_target_name name out of bounds", decode(list), op::DecodeResultCode::InvalidLegacyPayload,
                     "exceeds raw_bytes");
    }
    {
        const std::vector<uint8_t> payload = make_bind_target_name_payload("", 0x1000ULL, 7, 0);
        std::vector<uint8_t> list;
        append_entry(list, op::kNvnOpBindTargetName, std::vector<uint8_t>(payload.begin(), payload.begin() + 8), {});
        expect_error("bind_target_name short payload", decode(list), op::DecodeResultCode::InvalidLegacyPayload,
                     "header size");
    }
}

} // namespace

int main() {
    test_draw();
    test_bind_texture();
    test_bind_buffer();
    test_native_bindings();
    test_bind_vertex_stream();
    test_viewport();
    test_scissor();
    test_render_targets();
    test_stencil();
    test_blend_color();
    test_alpha_ref();
    test_barrier();
    test_depth_range();
    test_clear_color();
    test_clear_depth_stencil();
    test_bind_state();
    test_bind_program();
    test_bind_vertex_attrib();
    test_set_raster();
    test_set_pool();
    test_set_pool_errors();
    test_header_parsing();
    test_error_cases();
    test_native_errors();
    test_multiple_ops();
    test_all_wire_ops();
    test_name_limits();
    test_effect_point();
    test_effect_point_errors();
    test_bind_target_name();
    test_bind_target_name_errors();
    return failures == 0 ? 0 : 1;
}
