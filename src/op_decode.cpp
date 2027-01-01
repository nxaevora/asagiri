// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "op_decode.h"

#include <cstring>
#include <new>
#include <string>
#include <utility>
#include <vector>

namespace asagiri_op {
namespace {

constexpr uint32_t kLegacySetPoolBytes = 16;
constexpr uint32_t kLegacyDrawBytes = 40;
constexpr uint32_t kLegacyBindTextureBytes = 24;
constexpr uint32_t kLegacyBindBufferBytes = 32;
constexpr uint32_t kLegacyBindVertexStreamBytes = 132;
constexpr uint32_t kLegacyViewportBytes = 20;
constexpr uint32_t kLegacyScissorBytes = 20;
constexpr uint32_t kLegacyRenderTargetsBytes = 512;
constexpr uint32_t kLegacyStencilBytes = 16;
constexpr uint32_t kLegacyBlendColorBytes = 16;
constexpr uint32_t kLegacyAlphaRefBytes = 8;
constexpr uint32_t kLegacyBarrierBytes = 8;
constexpr uint32_t kLegacyDepthRangeBytes = 16;
constexpr uint32_t kLegacyClearColorBytes = 24;
constexpr uint32_t kLegacyClearDepthStencilBytes = 16;
constexpr uint32_t kLegacyBindStateBytes = 28;
constexpr uint32_t kLegacyBindProgramBytes = 740;
constexpr uint32_t kLegacyBindVertexAttribBytes = 68;
constexpr uint32_t kLegacySetRasterBytes = 16;
constexpr uint32_t kEffectPointHeaderBytes = 8;
constexpr uint32_t kBindTargetNameHeaderBytes = 16;

constexpr uint32_t kTargetBytes = 56;
constexpr uint32_t kRenderTargetsColorOffset = 8;
constexpr uint32_t kRenderTargetsDepthOffset = 456;
constexpr uint32_t kProgramStageHeaderBytes = 40;
constexpr uint32_t kProgramStageFieldOffset = 8;

constexpr uint32_t kStateColor0 = 0;
constexpr uint32_t kStateDepthStencil = 1;
constexpr uint32_t kStateBlend = 2;
constexpr uint32_t kStatePolygon = 3;
constexpr uint32_t kStateMultisample = 4;
constexpr uint32_t kStateChannelMask = 5;
constexpr uint32_t kStatePatchSize = 6;
constexpr uint32_t kStateInnerTessellation = 7;
constexpr uint32_t kStateOuterTessellation = 8;
constexpr uint32_t kStatePrimitiveRestart = 9;
constexpr uint32_t kStateRenderEnable = 10;

constexpr uint32_t kRasterDepthBounds = 0;
constexpr uint32_t kRasterDiscard = 1;
constexpr uint32_t kRasterPolygonOffset = 2;
constexpr uint32_t kRasterDepthClamp = 3;
constexpr uint32_t kRasterLineWidth = 4;
constexpr uint32_t kRasterPointSize = 5;

constexpr uint32_t kStageKindGraphics = 0;
constexpr uint32_t kStageKindCompute = 1;

struct OpNameEntry {
    uint32_t code;
    const char* name;
};

constexpr OpNameEntry kOpNames[] = {
    {kNvnOpSetTexturePool, "SET_TEXTURE_POOL"},
    {kNvnOpSetSamplerPool, "SET_SAMPLER_POOL"},
    {kNvnOpSetRenderTargets, "SET_RENDER_TARGETS"},
    {kNvnOpSetViewport, "SET_VIEWPORT"},
    {kNvnOpSetScissor, "SET_SCISSOR"},
    {kNvnOpClearColor, "CLEAR_COLOR"},
    {kNvnOpBarrier, "BARRIER"},
    {kNvnOpSetStencil, "SET_STENCIL"},
    {kNvnOpSetBlendColor, "SET_BLEND_COLOR"},
    {kNvnOpSetAlphaRef, "SET_ALPHA_REF"},
    {kNvnOpBindTexture, "BIND_TEXTURE"},
    {kNvnOpBindBuffer, "BIND_BUFFER"},
    {kNvnOpBindState, "BIND_STATE"},
    {kNvnOpDraw, "DRAW"},
    {kNvnOpBindProgram, "BIND_PROGRAM"},
    {kNvnOpSetRaster, "SET_RASTER"},
    {kNvnOpBindVertexAttrib, "BIND_VERTEX_ATTRIB"},
    {kNvnOpBindVertexStream, "BIND_VERTEX_STREAM"},
    {kNvnOpSetDepthRange, "SET_DEPTH_RANGE"},
    {kNvnOpClearDepthStencil, "CLEAR_DEPTH_STENCIL"},
    {25, "REPORT_COUNTER"},
    {27, "RESET_COUNTER"},
    {31, "REPORT_VALUE"},
    {kNvnOpEffectPoint, "EFFECT_POINT"},
    {kNvnOpBindTargetName, "BIND_TARGET_NAME"},
};

struct EntryError {
    DecodeResultCode code = DecodeResultCode::Ok;
    std::string reason;
};

struct NativeView {
    const uint8_t* data = nullptr;
    uint32_t size = 0;
};

uint16_t read_u16(const uint8_t* p) {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8));
}

uint32_t read_u32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

uint64_t read_u64(const uint8_t* p) {
    const uint64_t low = read_u32(p);
    const uint64_t high = read_u32(p + 4);
    return low | (high << 32);
}

int32_t read_i32(const uint8_t* p) {
    return static_cast<int32_t>(read_u32(p));
}

float read_f32(const uint8_t* p) {
    const uint32_t bits = read_u32(p);
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

const char* find_op_name(uint32_t code) {
    for (const OpNameEntry& entry : kOpNames) {
        if (entry.code == code) { return entry.name; }
    }
    return nullptr;
}

bool is_supported_code(uint32_t code) {
    switch (code) {
        case kNvnOpSetTexturePool:
        case kNvnOpSetSamplerPool:
        case kNvnOpSetRenderTargets:
        case kNvnOpSetViewport:
        case kNvnOpSetScissor:
        case kNvnOpClearColor:
        case kNvnOpBarrier:
        case kNvnOpSetStencil:
        case kNvnOpSetBlendColor:
        case kNvnOpSetAlphaRef:
        case kNvnOpBindTexture:
        case kNvnOpBindBuffer:
        case kNvnOpBindState:
        case kNvnOpDraw:
        case kNvnOpBindProgram:
        case kNvnOpSetRaster:
        case kNvnOpBindVertexAttrib:
        case kNvnOpBindVertexStream:
        case kNvnOpSetDepthRange:
        case kNvnOpClearDepthStencil:
        case kNvnOpEffectPoint:
        case kNvnOpBindTargetName:
            return true;
        default:
            return false;
    }
}

bool set_error(EntryError& err, DecodeResultCode code, std::string reason) {
    err.code = code;
    err.reason = std::move(reason);
    return false;
}

DecodeResult fail(DecodeResultCode code, std::string message) {
    DecodeResult result;
    result.code = code;
    result.error = "decode_command_list: " + std::move(message);
    return result;
}

bool require_typed(uint32_t raw_bytes, uint32_t native_bytes, uint32_t legacy_bytes, EntryError& err) {
    if (raw_bytes < legacy_bytes) {
        return set_error(err, DecodeResultCode::InvalidLegacyPayload,
                         "raw_bytes " + std::to_string(raw_bytes) + " is less than legacy size " +
                             std::to_string(legacy_bytes));
    }
    if (native_bytes != 0) {
        return set_error(err, DecodeResultCode::InvalidNativeBlock,
                         "typed op has native_bytes " + std::to_string(native_bytes));
    }
    return true;
}

bool require_raw(uint32_t raw_bytes, uint32_t native_bytes, uint32_t legacy_bytes, EntryError& err) {
    if (raw_bytes < legacy_bytes) {
        return set_error(err, DecodeResultCode::InvalidLegacyPayload,
                         "raw_bytes " + std::to_string(raw_bytes) + " is less than legacy size " +
                             std::to_string(legacy_bytes));
    }
    if (native_bytes == 0) {
        return set_error(err, DecodeResultCode::InvalidNativeBlock, "native_bytes is 0 for a raw-word op");
    }
    return true;
}

bool open_native(const uint8_t* payload, uint32_t raw_bytes, uint32_t native_bytes, NativeView& out,
                 EntryError& err) {
    if (native_bytes < kNativeHeaderBytes) {
        return set_error(err, DecodeResultCode::InvalidNativeBlock,
                         "native_bytes " + std::to_string(native_bytes) + " is smaller than 8");
    }
    if (native_bytes % kEntryAlignBytes != 0) {
        return set_error(err, DecodeResultCode::InvalidNativeBlock,
                         "native_bytes " + std::to_string(native_bytes) + " is not a multiple of 8");
    }
    const uint8_t* block = payload + raw_bytes;
    const uint32_t version = read_u32(block);
    if (version != kNativeVersion) {
        return set_error(err, DecodeResultCode::InvalidNativeVersion,
                         "native_version " + std::to_string(version) + " is not " + std::to_string(kNativeVersion));
    }
    const uint32_t declared_bytes = read_u32(block + 4);
    if (declared_bytes != native_bytes) {
        return set_error(err, DecodeResultCode::InvalidNativeBlock,
                         "native block declares " + std::to_string(declared_bytes) + " bytes but header has " +
                             std::to_string(native_bytes));
    }
    out.data = block;
    out.size = native_bytes;
    return true;
}

void read_target(const uint8_t* p, Target& out) {
    out.texture = read_u64(p + 0);
    out.generation = read_u32(p + 8);
    out.has_view = read_u32(p + 12);
    const uint8_t* view = p + 16;
    out.view.flags = static_cast<uint32_t>(view[0]);
    out.view.base_level = static_cast<uint32_t>(view[1]);
    out.view.level_count = static_cast<uint32_t>(view[2]);
    out.view.base_layer = read_u16(view + 4);
    out.view.layer_count = read_u16(view + 6);
    out.view.format = read_u32(view + 8);
    for (uint32_t i = 0; i < 4; ++i) { out.view.swizzle[i] = read_u32(view + 12 + i * 4); }
    out.view.depth_stencil_mode = read_u32(view + 28);
    out.view.target = read_u32(view + 32);
}

bool decode_render_targets(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes, RenderTargets& out,
                           EntryError& err) {
    if (!require_typed(raw_bytes, native_bytes, kLegacyRenderTargetsBytes, err)) { return false; }
    out.count = read_u32(p + 0);
    if (out.count > kMaxRenderTargets) {
        return set_error(err, DecodeResultCode::InvalidLegacyPayload,
                         "render target count " + std::to_string(out.count) + " is greater than 8");
    }
    for (uint32_t i = 0; i < kMaxRenderTargets; ++i) {
        read_target(p + kRenderTargetsColorOffset + i * kTargetBytes, out.color[i]);
    }
    read_target(p + kRenderTargetsDepthOffset, out.depth);
    return true;
}

bool decode_viewport(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes, Viewport& out, EntryError& err) {
    if (!require_typed(raw_bytes, native_bytes, kLegacyViewportBytes, err)) { return false; }
    out.index = read_u32(p + 0);
    out.x = read_f32(p + 4);
    out.y = read_f32(p + 8);
    out.width = read_f32(p + 12);
    out.height = read_f32(p + 16);
    return true;
}

bool decode_scissor(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes, Scissor& out, EntryError& err) {
    if (!require_typed(raw_bytes, native_bytes, kLegacyScissorBytes, err)) { return false; }
    out.index = read_u32(p + 0);
    out.x = read_i32(p + 4);
    out.y = read_i32(p + 8);
    out.width = read_i32(p + 12);
    out.height = read_i32(p + 16);
    return true;
}

bool decode_clear_color(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes, ClearColor& out,
                        EntryError& err) {
    if (!require_typed(raw_bytes, native_bytes, kLegacyClearColorBytes, err)) { return false; }
    out.index = read_u32(p + 0);
    out.mask = read_u32(p + 4);
    for (uint32_t i = 0; i < 4; ++i) { out.color[i] = read_u32(p + 8 + i * 4); }
    return true;
}

bool decode_stencil(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes, Stencil& out, EntryError& err) {
    if (!require_typed(raw_bytes, native_bytes, kLegacyStencilBytes, err)) { return false; }
    out.which = read_u32(p + 0);
    out.face = read_u32(p + 4);
    out.value = read_u32(p + 8);
    out.reserved = read_u32(p + 12);
    return true;
}

bool decode_blend_color(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes, BlendColor& out,
                        EntryError& err) {
    if (!require_typed(raw_bytes, native_bytes, kLegacyBlendColorBytes, err)) { return false; }
    for (uint32_t i = 0; i < 4; ++i) { out.color[i] = read_u32(p + i * 4); }
    return true;
}

bool decode_alpha_ref(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes, AlphaRef& out,
                      EntryError& err) {
    if (!require_typed(raw_bytes, native_bytes, kLegacyAlphaRefBytes, err)) { return false; }
    out.bits = read_u32(p + 0);
    out.reserved = read_u32(p + 4);
    return true;
}

bool decode_barrier(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes, Barrier& out, EntryError& err) {
    if (!require_typed(raw_bytes, native_bytes, kLegacyBarrierBytes, err)) { return false; }
    out.bits = read_u32(p + 0);
    out.reserved = read_u32(p + 4);
    return true;
}

bool decode_bind_texture(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes, BindTexture& out,
                         EntryError& err) {
    if (!require_typed(raw_bytes, native_bytes, kLegacyBindTextureBytes, err)) { return false; }
    out.stage = read_u32(p + 0);
    out.slot = read_u32(p + 4);
    out.handle = read_u64(p + 8);
    out.plural = read_u32(p + 16);
    return true;
}

bool decode_bind_buffer(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes, BindBuffer& out,
                        EntryError& err) {
    if (!require_typed(raw_bytes, native_bytes, kLegacyBindBufferBytes, err)) { return false; }
    out.kind = read_u32(p + 0);
    out.stage = read_u32(p + 4);
    out.slot = read_u32(p + 8);
    out.plural = read_u32(p + 12);
    out.addr = read_u64(p + 16);
    out.size = read_u64(p + 24);
    return true;
}

bool decode_draw(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes, Draw& out, EntryError& err) {
    if (!require_typed(raw_bytes, native_bytes, kLegacyDrawBytes, err)) { return false; }
    out.kind = read_u32(p + 0);
    out.mode = read_u32(p + 4);
    out.type = read_u32(p + 8);
    out.count = read_u32(p + 12);
    out.first = read_u32(p + 16);
    out.base_vertex = read_u32(p + 20);
    out.base_instance = read_u32(p + 24);
    out.instances = read_u32(p + 28);
    out.address = read_u64(p + 32);
    return true;
}

bool decode_bind_vertex_stream(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes, BindVertexStream& out,
                               EntryError& err) {
    if (!require_typed(raw_bytes, native_bytes, kLegacyBindVertexStreamBytes, err)) { return false; }
    out.count = read_u32(p + 0);
    for (uint32_t i = 0; i < kMaxVertexStreams; ++i) {
        out.stride[i] = read_u32(p + 4 + i * 4);
        out.divisor[i] = read_u32(p + 68 + i * 4);
    }
    return true;
}

bool decode_depth_range(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes, DepthRange& out,
                        EntryError& err) {
    if (!require_typed(raw_bytes, native_bytes, kLegacyDepthRangeBytes, err)) { return false; }
    out.index = read_u32(p + 0);
    out.depth_mode = read_u32(p + 4);
    out.near_bits = read_u32(p + 8);
    out.far_bits = read_u32(p + 12);
    return true;
}

bool decode_clear_depth_stencil(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes,
                                ClearDepthStencil& out, EntryError& err) {
    if (!require_typed(raw_bytes, native_bytes, kLegacyClearDepthStencilBytes, err)) { return false; }
    out.depth_bits = read_u32(p + 0);
    out.depth_enable = read_u32(p + 4);
    out.stencil = read_u32(p + 8);
    out.stencil_mask = read_u32(p + 12);
    return true;
}

uint32_t bind_state_native_size(uint32_t kind) {
    switch (kind) {
        case kStateColor0: return 56;
        case kStateDepthStencil: return 64;
        case kStateBlend: return 56;
        case kStatePolygon: return 32;
        case kStateMultisample: return 72;
        case kStateChannelMask: return 144;
        case kStatePatchSize: return 16;
        case kStateInnerTessellation: return 24;
        case kStateOuterTessellation: return 32;
        case kStatePrimitiveRestart: return 24;
        case kStateRenderEnable: return 32;
        default: return 0;
    }
}

bool decode_bind_state_values(const uint8_t* n, uint32_t kind, BindStateValues& out, EntryError& err) {
    const uint32_t expected = bind_state_native_size(kind);
    switch (kind) {
        case kStateColor0:
            out.logic_op = read_u32(n + 12);
            out.alpha_test = read_u32(n + 16);
            for (uint32_t i = 0; i < 8; ++i) { out.blend_enable[i] = read_u32(n + 20 + i * 4); }
            break;
        case kStateDepthStencil:
            out.depth_test_enable = read_u32(n + 12);
            out.depth_write_enable = read_u32(n + 16);
            out.depth_func = read_u32(n + 20);
            out.stencil_test_enable = read_u32(n + 24);
            out.front_func = read_u32(n + 28);
            out.front_fail = read_u32(n + 32);
            out.front_zfail = read_u32(n + 36);
            out.front_zpass = read_u32(n + 40);
            out.back_func = read_u32(n + 44);
            out.back_fail = read_u32(n + 48);
            out.back_zfail = read_u32(n + 52);
            out.back_zpass = read_u32(n + 56);
            break;
        case kStateBlend:
            out.target = read_u32(n + 12);
            out.advanced_mode = read_u32(n + 16);
            out.advanced_overlap = read_u32(n + 20);
            out.advanced_premultiplied_src = read_u32(n + 24);
            out.advanced_normalized_dst = read_u32(n + 28);
            out.rgb_equation = read_u32(n + 32);
            out.alpha_equation = read_u32(n + 36);
            for (uint32_t i = 0; i < 4; ++i) { out.blend_func[i] = read_u32(n + 40 + i * 4); }
            break;
        case kStatePolygon:
            out.cull_face = read_u32(n + 12);
            out.front_face = read_u32(n + 16);
            out.polygon_mode = read_u32(n + 20);
            out.polygon_offset_enables = read_u32(n + 24);
            break;
        case kStateMultisample:
            out.enable = read_u32(n + 12);
            out.alpha_to_coverage_enable = read_u32(n + 16);
            out.dither = read_u32(n + 20);
            out.sample_locations_enable = read_u32(n + 24);
            out.grid_enable = read_u32(n + 28);
            out.samples = read_u32(n + 32);
            out.coverage_modulation_mode = read_u32(n + 36);
            out.raster_samples = read_u32(n + 40);
            out.coverage_to_color_enable = read_u32(n + 44);
            out.coverage_to_color_output = read_u32(n + 48);
            for (uint32_t i = 0; i < 4; ++i) { out.sample_locations[i] = read_u32(n + 52 + i * 4); }
            break;
        case kStateChannelMask:
            for (uint32_t r = 0; r < 8; ++r) {
                for (uint32_t c = 0; c < 4; ++c) { out.channel_mask[r][c] = read_u32(n + 12 + (r * 4 + c) * 4); }
            }
            break;
        case kStatePatchSize: out.patches = read_u32(n + 12); break;
        case kStateInnerTessellation:
            out.inner_levels[0] = read_f32(n + 12);
            out.inner_levels[1] = read_f32(n + 16);
            break;
        case kStateOuterTessellation:
            for (uint32_t i = 0; i < 4; ++i) { out.outer_levels[i] = read_f32(n + 12 + i * 4); }
            break;
        case kStatePrimitiveRestart:
            out.restart_enable = read_u32(n + 12);
            out.restart_index = read_u32(n + 16);
            break;
        case kStateRenderEnable:
            out.form = read_u32(n + 12);
            out.condition = read_u32(n + 16);
            out.sync = read_u64(n + 24);
            break;
        default:
            return set_error(err, DecodeResultCode::InvalidNativeBlock,
                             "state kind " + std::to_string(kind) + " is not 0..10");
    }
    if (expected == 0) {
        return set_error(err, DecodeResultCode::InvalidNativeBlock, "state kind has no native size");
    }
    return true;
}

bool decode_bind_state(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes, BindState& out,
                       EntryError& err) {
    if (!require_raw(raw_bytes, native_bytes, kLegacyBindStateBytes, err)) { return false; }
    out.kind = read_u32(p + 0);
    out.words = read_u32(p + 4);
    for (uint32_t i = 0; i < kBindStateMaxWords; ++i) { out.w[i] = read_u32(p + 8 + i * 4); }
    if (out.kind > kStateRenderEnable) {
        return set_error(err, DecodeResultCode::InvalidLegacyPayload,
                         "state kind " + std::to_string(out.kind) + " is greater than 10");
    }
    if (out.words < 1 || out.words > kBindStateMaxWords) {
        return set_error(err, DecodeResultCode::InvalidLegacyPayload,
                         "state words " + std::to_string(out.words) + " is not 1..5");
    }
    NativeView native;
    if (!open_native(p, raw_bytes, native_bytes, native, err)) { return false; }
    const uint8_t* n = native.data;
    const uint32_t native_kind = read_u32(n + 8);
    if (native_kind != out.kind) {
        return set_error(err, DecodeResultCode::InvalidNativeBlock,
                         "native state kind " + std::to_string(native_kind) + " is not legacy kind " +
                             std::to_string(out.kind));
    }
    const uint32_t expected = bind_state_native_size(out.kind);
    if (native.size != expected) {
        return set_error(err, DecodeResultCode::InvalidNativeBlock,
                         "native_bytes " + std::to_string(native.size) + " is not " + std::to_string(expected) +
                             " for state kind " + std::to_string(out.kind));
    }
    out.values.kind = out.kind;
    return decode_bind_state_values(n, out.kind, out.values, err);
}

uint32_t raster_native_size(uint32_t which) {
    switch (which) {
        case kRasterDepthBounds: return 24;
        case kRasterDiscard: return 16;
        case kRasterPolygonOffset: return 24;
        case kRasterDepthClamp: return 16;
        case kRasterLineWidth: return 16;
        case kRasterPointSize: return 16;
        default: return 0;
    }
}

bool decode_set_raster_values(const uint8_t* n, uint32_t which, RasterValues& out, EntryError& err) {
    switch (which) {
        case kRasterDepthBounds:
            out.depth_bounds_enabled = read_u32(n + 12);
            out.min_depth = read_f32(n + 16);
            out.max_depth = read_f32(n + 20);
            break;
        case kRasterDiscard: out.discard = read_u32(n + 12); break;
        case kRasterPolygonOffset:
            out.polygon_offset_factor = read_u32(n + 12);
            out.polygon_offset_units = read_f32(n + 16);
            out.polygon_offset_clamp = read_f32(n + 20);
            break;
        case kRasterDepthClamp: out.depth_clamp_near = read_u32(n + 12); break;
        case kRasterLineWidth: out.line_width = read_f32(n + 12); break;
        case kRasterPointSize: out.point_size = read_f32(n + 12); break;
        default:
            return set_error(err, DecodeResultCode::InvalidNativeBlock,
                             "raster which " + std::to_string(which) + " is not 0..5");
    }
    return true;
}

bool decode_set_raster(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes, SetRaster& out,
                       EntryError& err) {
    if (!require_raw(raw_bytes, native_bytes, kLegacySetRasterBytes, err)) { return false; }
    out.which = read_u32(p + 0);
    for (uint32_t i = 0; i < kRasterWordCount; ++i) { out.w[i] = read_u32(p + 4 + i * 4); }
    if (out.which > kRasterPointSize) {
        return set_error(err, DecodeResultCode::InvalidLegacyPayload,
                         "raster which " + std::to_string(out.which) + " is greater than 5");
    }
    NativeView native;
    if (!open_native(p, raw_bytes, native_bytes, native, err)) { return false; }
    const uint8_t* n = native.data;
    const uint32_t native_which = read_u32(n + 8);
    if (native_which != out.which) {
        return set_error(err, DecodeResultCode::InvalidNativeBlock,
                         "native raster which " + std::to_string(native_which) + " is not legacy which " +
                             std::to_string(out.which));
    }
    const uint32_t expected = raster_native_size(out.which);
    if (native.size != expected) {
        return set_error(err, DecodeResultCode::InvalidNativeBlock,
                         "native_bytes " + std::to_string(native.size) + " is not " + std::to_string(expected) +
                             " for raster which " + std::to_string(out.which));
    }
    out.values.which = out.which;
    return decode_set_raster_values(n, out.which, out.values, err);
}

bool decode_bind_vertex_attrib(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes,
                               BindVertexAttrib& out, EntryError& err) {
    if (!require_raw(raw_bytes, native_bytes, kLegacyBindVertexAttribBytes, err)) { return false; }
    out.count = read_u32(p + 0);
    for (uint32_t i = 0; i < kMaxVertexAttribs; ++i) { out.w[i] = read_u32(p + 4 + i * 4); }
    if (out.count > kMaxVertexAttribs) {
        return set_error(err, DecodeResultCode::InvalidLegacyPayload,
                         "vertex attrib count " + std::to_string(out.count) + " is greater than 16");
    }
    NativeView native;
    if (!open_native(p, raw_bytes, native_bytes, native, err)) { return false; }
    const uint32_t expected = kNativeHeaderBytes + out.count * 16;
    if (native.size != expected) {
        return set_error(err, DecodeResultCode::InvalidNativeBlock,
                         "native_bytes " + std::to_string(native.size) + " is not " + std::to_string(expected) +
                             " for count " + std::to_string(out.count));
    }
    for (uint32_t i = 0; i < out.count; ++i) {
        const uint8_t* a = native.data + kNativeHeaderBytes + i * 16;
        out.attribs[i].enabled = read_u32(a + 0);
        out.attribs[i].format_index = read_u32(a + 4);
        out.attribs[i].relative_offset = read_u32(a + 8);
        out.attribs[i].stream_index = read_u32(a + 12);
    }
    return true;
}

bool decode_bind_program(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes, BindProgram& out,
                         EntryError& err) {
    if (!require_raw(raw_bytes, native_bytes, kLegacyBindProgramBytes, err)) { return false; }
    out.program = read_u64(p + 0);
    out.set_ns = read_u64(p + 8);
    out.stage_mask = read_u32(p + 16);
    out.program_mask = read_u32(p + 20);
    out.word_count = read_u32(p + 24);
    for (uint32_t i = 0; i < kMaxProgramWords; ++i) { out.words[i] = read_u32(p + 28 + i * 4); }
    if (out.word_count > kMaxProgramWords) {
        return set_error(err, DecodeResultCode::InvalidLegacyPayload,
                         "program word_count " + std::to_string(out.word_count) + " is greater than 178");
    }
    NativeView native;
    if (!open_native(p, raw_bytes, native_bytes, native, err)) { return false; }
    const uint8_t* n = native.data;
    if (read_u64(n + 8) != out.program) {
        return set_error(err, DecodeResultCode::InvalidNativeBlock, "native program address does not match legacy");
    }
    out.generation = read_u32(n + 16);
    if (read_u32(n + 20) != out.stage_mask) {
        return set_error(err, DecodeResultCode::InvalidNativeBlock, "native stage_mask does not match legacy");
    }
    if (read_u64(n + 24) != out.set_ns) {
        return set_error(err, DecodeResultCode::InvalidNativeBlock, "native set_ns does not match legacy");
    }
    if (read_u32(n + 32) != out.program_mask) {
        return set_error(err, DecodeResultCode::InvalidNativeBlock, "native program_mask does not match legacy");
    }
    out.stage_count = read_u32(n + 36);
    if (out.stage_count > kMaxProgramStages) {
        return set_error(err, DecodeResultCode::InvalidNativeBlock,
                         "stage_count " + std::to_string(out.stage_count) + " is greater than 6");
    }
    const uint64_t expected =
        static_cast<uint64_t>(kProgramStageHeaderBytes) +
        static_cast<uint64_t>(out.stage_count) * static_cast<uint64_t>(kProgramStageRecordBytes);
    if (native.size != expected) {
        return set_error(err, DecodeResultCode::InvalidNativeBlock,
                         "native_bytes " + std::to_string(native.size) + " is not " + std::to_string(expected) +
                             " for stage_count " + std::to_string(out.stage_count));
    }
    for (uint32_t s = 0; s < out.stage_count; ++s) {
        const uint8_t* r = n + kProgramStageHeaderBytes + s * kProgramStageRecordBytes;
        ProgramStage& stage = out.stages[s];
        stage.stage = read_u32(r + 0);
        stage.kind = read_u32(r + 4);
        if (stage.stage >= kMaxProgramStages) {
            return set_error(err, DecodeResultCode::InvalidNativeBlock,
                             "stage record stage " + std::to_string(stage.stage) + " is greater than 5");
        }
        if (stage.kind == kStageKindGraphics) {
            stage.code_offset = read_u32(r + 8);
            stage.cb_offset = read_u32(r + 12);
            stage.header_value = read_u32(r + 16);
            stage.header_control = read_u32(r + 20);
            stage.fragment_d8 = read_u32(r + 24);
            stage.fragment_489 = read_u32(r + 28);
            stage.fragment_65b = read_u32(r + 32);
            stage.fragment_1d5 = read_u32(r + 36);
            stage.fragment_3d0 = read_u32(r + 40);
            stage.fragment_3d1 = read_u32(r + 44);
            stage.fragment_084 = read_u32(r + 48);
            stage.fragment_3c7 = read_u32(r + 52);
            stage.xfb_count = read_u32(r + 56);
            if (stage.xfb_count > kMaxXfbStreams) {
                return set_error(err, DecodeResultCode::InvalidNativeBlock,
                                 "xfb_count " + std::to_string(stage.xfb_count) + " is greater than 4");
            }
            for (uint32_t x = 0; x < kMaxXfbStreams; ++x) {
                const uint8_t* xfb = r + 60 + x * 12;
                stage.xfb[x].buffer_index = read_u32(xfb + 0);
                stage.xfb[x].stride = read_u32(xfb + 4);
                stage.xfb[x].layout_id = read_u32(xfb + 8);
            }
        } else if (stage.kind == kStageKindCompute) {
            const uint8_t* c = r + kProgramStageFieldOffset;
            stage.compute_code_offset = read_u32(c + 0);
            stage.compute_cb_offset = read_u32(c + 4);
            stage.compute_h6fc = read_u32(c + 8);
            stage.compute_h710 = read_u32(c + 12);
            stage.compute_h70c = read_u32(c + 16);
            stage.compute_block_x = read_u32(c + 20);
            stage.compute_block_y = read_u32(c + 24);
            stage.compute_block_z = read_u32(c + 28);
            stage.compute_shared_bytes = read_u32(c + 32);
            stage.compute_local_pos = read_u32(c + 36);
            stage.compute_local_neg = read_u32(c + 40);
            stage.compute_local_crs = read_u32(c + 44);
            stage.compute_barriers = read_u32(c + 48);
            stage.compute_h6f8 = read_u32(c + 52);
            stage.compute_h778_low = read_u32(c + 56);
            stage.compute_h778_high = read_u32(c + 60);
            stage.compute_flags = read_u32(c + 64);
        } else {
            return set_error(err, DecodeResultCode::InvalidNativeBlock,
                             "stage record kind " + std::to_string(stage.kind) + " is not 0 or 1");
        }
    }
    return true;
}

bool check_synthetic_header(uint32_t raw_bytes, uint32_t native_bytes, uint32_t header_bytes, EntryError& err) {
    if (native_bytes != 0) {
        return set_error(err, DecodeResultCode::InvalidLegacyPayload,
                         "synthetic op has native_bytes " + std::to_string(native_bytes));
    }
    if (raw_bytes < header_bytes) {
        return set_error(err, DecodeResultCode::InvalidLegacyPayload,
                         "raw_bytes " + std::to_string(raw_bytes) + " is less than header size " +
                             std::to_string(header_bytes));
    }
    return true;
}

bool decode_synthetic_name(const uint8_t* p, uint32_t name_offset, uint32_t name_bytes, uint32_t raw_bytes,
                           std::string& out, EntryError& err) {
    if (name_bytes == 0) {
        return set_error(err, DecodeResultCode::InvalidLegacyPayload, "name_bytes is 0");
    }
    if (name_offset > raw_bytes || name_bytes > raw_bytes - name_offset) {
        return set_error(err, DecodeResultCode::InvalidLegacyPayload,
                         "name_bytes " + std::to_string(name_bytes) + " exceeds raw_bytes " +
                             std::to_string(raw_bytes));
    }
    out.assign(reinterpret_cast<const char*>(p + name_offset), name_bytes);
    return true;
}

bool decode_effect_point(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes, EffectPoint& out,
                         EntryError& err) {
    if (!check_synthetic_header(raw_bytes, native_bytes, kEffectPointHeaderBytes, err)) { return false; }
    const uint32_t name_bytes = read_u32(p + 0);
    return decode_synthetic_name(p, kEffectPointHeaderBytes, name_bytes, raw_bytes, out.point_name, err);
}

bool decode_bind_target_name(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes, BindTargetName& out,
                             EntryError& err) {
    if (!check_synthetic_header(raw_bytes, native_bytes, kBindTargetNameHeaderBytes, err)) { return false; }
    out.texture = read_u64(p + 0);
    out.generation = read_u32(p + 8);
    const uint32_t name_bytes = read_u32(p + 12);
    return decode_synthetic_name(p, kBindTargetNameHeaderBytes, name_bytes, raw_bytes, out.name, err);
}

bool decode_set_pool(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes, SetPool& out, EntryError& err) {
    if (!check_synthetic_header(raw_bytes, native_bytes, kLegacySetPoolBytes, err)) { return false; }
    out.pool = read_u64(p + 0);
    out.generation = read_u32(p + 8);
    out.native_epoch = read_u32(p + 12);
    return true;
}

bool decode_entry(uint32_t code, const uint8_t* payload, uint32_t raw_bytes, uint32_t native_bytes, DecodedOp& out,
                  EntryError& err) {
    switch (code) {
        case kNvnOpSetTexturePool:
        case kNvnOpSetSamplerPool: {
            SetPool op;
            if (!decode_set_pool(payload, raw_bytes, native_bytes, op, err)) { return false; }
            out.value = std::move(op);
            return true;
        }
        case kNvnOpSetRenderTargets: {
            RenderTargets op;
            if (!decode_render_targets(payload, raw_bytes, native_bytes, op, err)) { return false; }
            out.value = std::move(op);
            return true;
        }
        case kNvnOpSetViewport: {
            Viewport op;
            if (!decode_viewport(payload, raw_bytes, native_bytes, op, err)) { return false; }
            out.value = std::move(op);
            return true;
        }
        case kNvnOpSetScissor: {
            Scissor op;
            if (!decode_scissor(payload, raw_bytes, native_bytes, op, err)) { return false; }
            out.value = std::move(op);
            return true;
        }
        case kNvnOpClearColor: {
            ClearColor op;
            if (!decode_clear_color(payload, raw_bytes, native_bytes, op, err)) { return false; }
            out.value = std::move(op);
            return true;
        }
        case kNvnOpBarrier: {
            Barrier op;
            if (!decode_barrier(payload, raw_bytes, native_bytes, op, err)) { return false; }
            out.value = std::move(op);
            return true;
        }
        case kNvnOpSetStencil: {
            Stencil op;
            if (!decode_stencil(payload, raw_bytes, native_bytes, op, err)) { return false; }
            out.value = std::move(op);
            return true;
        }
        case kNvnOpSetBlendColor: {
            BlendColor op;
            if (!decode_blend_color(payload, raw_bytes, native_bytes, op, err)) { return false; }
            out.value = std::move(op);
            return true;
        }
        case kNvnOpSetAlphaRef: {
            AlphaRef op;
            if (!decode_alpha_ref(payload, raw_bytes, native_bytes, op, err)) { return false; }
            out.value = std::move(op);
            return true;
        }
        case kNvnOpBindTexture: {
            BindTexture op;
            if (!decode_bind_texture(payload, raw_bytes, native_bytes, op, err)) { return false; }
            out.value = std::move(op);
            return true;
        }
        case kNvnOpBindBuffer: {
            BindBuffer op;
            if (!decode_bind_buffer(payload, raw_bytes, native_bytes, op, err)) { return false; }
            out.value = std::move(op);
            return true;
        }
        case kNvnOpBindState: {
            BindState op;
            if (!decode_bind_state(payload, raw_bytes, native_bytes, op, err)) { return false; }
            out.value = std::move(op);
            return true;
        }
        case kNvnOpDraw: {
            Draw op;
            if (!decode_draw(payload, raw_bytes, native_bytes, op, err)) { return false; }
            out.value = std::move(op);
            return true;
        }
        case kNvnOpBindProgram: {
            BindProgram op;
            if (!decode_bind_program(payload, raw_bytes, native_bytes, op, err)) { return false; }
            out.value = std::move(op);
            return true;
        }
        case kNvnOpSetRaster: {
            SetRaster op;
            if (!decode_set_raster(payload, raw_bytes, native_bytes, op, err)) { return false; }
            out.value = std::move(op);
            return true;
        }
        case kNvnOpBindVertexAttrib: {
            BindVertexAttrib op;
            if (!decode_bind_vertex_attrib(payload, raw_bytes, native_bytes, op, err)) { return false; }
            out.value = std::move(op);
            return true;
        }
        case kNvnOpBindVertexStream: {
            BindVertexStream op;
            if (!decode_bind_vertex_stream(payload, raw_bytes, native_bytes, op, err)) { return false; }
            out.value = std::move(op);
            return true;
        }
        case kNvnOpSetDepthRange: {
            DepthRange op;
            if (!decode_depth_range(payload, raw_bytes, native_bytes, op, err)) { return false; }
            out.value = std::move(op);
            return true;
        }
        case kNvnOpClearDepthStencil: {
            ClearDepthStencil op;
            if (!decode_clear_depth_stencil(payload, raw_bytes, native_bytes, op, err)) { return false; }
            out.value = std::move(op);
            return true;
        }
        case kNvnOpEffectPoint: {
            EffectPoint op;
            if (!decode_effect_point(payload, raw_bytes, native_bytes, op, err)) { return false; }
            out.value = std::move(op);
            return true;
        }
        case kNvnOpBindTargetName: {
            BindTargetName op;
            if (!decode_bind_target_name(payload, raw_bytes, native_bytes, op, err)) { return false; }
            out.value = std::move(op);
            return true;
        }
        default:
            return set_error(err, DecodeResultCode::UnsupportedOp, "unsupported op code");
    }
}

} // namespace

const char* op_code_name(uint32_t code) { return find_op_name(code); }

DecodeResult decode_command_list(const uint8_t* data, size_t length) {
    DecodeResult result;
    if (data == nullptr) {
        if (length != 0) {
            return fail(DecodeResultCode::InvalidArgument,
                        "data is NULL with length " + std::to_string(length));
        }
        return result;
    }
    try {
        std::vector<DecodedOp> ops;
        size_t offset = 0;
        while (offset < length) {
            const size_t remaining = length - offset;
            if (remaining < kEntryHeaderBytes) {
                return fail(DecodeResultCode::TruncatedHeader,
                            "entry at offset " + std::to_string(offset) + ": header needs 16 bytes, " +
                                std::to_string(remaining) + " remain");
            }
            const uint8_t* entry = data + offset;
            const uint32_t code = read_u32(entry + 0);
            const uint32_t bytes = read_u32(entry + 4);
            const uint32_t raw_bytes = read_u32(entry + 8);
            const uint32_t native_bytes = read_u32(entry + 12);
            const std::string where = "entry at offset " + std::to_string(offset);
            if (bytes % kEntryAlignBytes != 0) {
                return fail(DecodeResultCode::InvalidEntrySize,
                            where + ": bytes " + std::to_string(bytes) + " is not a multiple of 8");
            }
            if (raw_bytes % kEntryAlignBytes != 0) {
                return fail(DecodeResultCode::InvalidEntrySize,
                            where + ": raw_bytes " + std::to_string(raw_bytes) + " is not a multiple of 8");
            }
            const uint64_t split = static_cast<uint64_t>(raw_bytes) + static_cast<uint64_t>(native_bytes);
            if (split != static_cast<uint64_t>(bytes)) {
                return fail(DecodeResultCode::InvalidEntrySize,
                            where + ": raw_bytes " + std::to_string(raw_bytes) + " plus native_bytes " +
                                std::to_string(native_bytes) + " is not bytes " + std::to_string(bytes));
            }
            if (bytes > remaining - kEntryHeaderBytes) {
                return fail(DecodeResultCode::TruncatedPayload,
                            where + ": payload needs " + std::to_string(bytes) + " bytes, " +
                                std::to_string(remaining - kEntryHeaderBytes) + " remain");
            }
            const char* name = find_op_name(code);
            const std::string name_text = name != nullptr ? name : "UNKNOWN";
            if (!is_supported_code(code)) {
                return fail(DecodeResultCode::UnsupportedOp,
                            where + ": unsupported op " + name_text + " (code " + std::to_string(code) + ")");
            }
            const uint8_t* payload = entry + kEntryHeaderBytes;
            DecodedOp op;
            op.code = code;
            EntryError err;
            if (!decode_entry(code, payload, raw_bytes, native_bytes, op, err)) {
                return fail(err.code, where + ": op " + name_text + " (code " + std::to_string(code) + "): " +
                                           err.reason);
            }
            ops.push_back(std::move(op));
            offset += static_cast<size_t>(kEntryHeaderBytes) + static_cast<size_t>(bytes);
        }
        result.ops = std::move(ops);
        return result;
    } catch (const std::bad_alloc&) {
        return fail(DecodeResultCode::OutOfMemory, "out of memory");
    }
}

} // namespace asagiri_op
