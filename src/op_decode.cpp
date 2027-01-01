// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "op_decode.h"
#include "decode_diag.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <memory>
#include <new>
#include <string>
#include <utility>
#include <vector>

namespace asagiri_op {
namespace {

constexpr uint32_t kLegacyPoolBytes = 16;
constexpr uint32_t kLegacyDrawBytes = 40;
constexpr uint32_t kLegacyDispatchBytes = 16;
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
constexpr uint32_t kLegacyBindProgramBytes = 744;
constexpr uint32_t kLegacyBindVertexAttribBytes = 68;
constexpr uint32_t kLegacySetRasterBytes = 16;
constexpr uint32_t kLegacyClearTextureBytes = 104;
constexpr uint32_t kLegacyCopyTextureBytes = 168;
constexpr uint32_t kLegacyReportCounterBytes = 16;
constexpr uint32_t kLegacyBindImageBytes = 144;
constexpr uint32_t kLegacyResetCounterBytes = 8;
constexpr uint32_t kLegacyTransformFeedbackBytes = 16;
constexpr uint32_t kLegacySignalEventBytes = 24;
constexpr uint32_t kLegacyWaitEventBytes = 24;
constexpr uint32_t kLegacyReportValueBytes = 16;
constexpr uint32_t kLegacyFenceSyncBytes = 24;
constexpr uint32_t kLegacyWaitSyncBytes = 16;
constexpr uint32_t kLegacyCopyBufferBytes = 24;
constexpr uint32_t kLegacyClearBufferBytes = 24;
constexpr uint32_t kUpdateUniformHeaderBytes = 24;
constexpr uint32_t kLegacyCopyBufferTextureBytes = 112;
constexpr uint32_t kLegacyDownsampleBytes = 120;

constexpr uint32_t kReportCounterNativeBytes = 40;
constexpr uint32_t kResetCounterNativeBytes = 16;
constexpr uint32_t kCounterMulti = 15;
constexpr uint32_t kCounterTimestamp = 16;
constexpr uint32_t kQuerySingle = 0;
constexpr uint32_t kQueryMulti = 1;
constexpr uint32_t kQueryTimestamp = 2;
constexpr uint32_t kMultiReportCount = 4;
constexpr uint32_t kReportStride = 4;
constexpr uint32_t kClearKindUint = 2;
constexpr uint32_t kXfbKindCount = 4;

constexpr uint32_t kBindObjectNativeBytes = 24;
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
    {kNvnOpCall, "CALL"},
    {kNvnOpSetStencil, "SET_STENCIL"},
    {kNvnOpSetBlendColor, "SET_BLEND_COLOR"},
    {kNvnOpSetAlphaRef, "SET_ALPHA_REF"},
    {kNvnOpBindTexture, "BIND_TEXTURE"},
    {kNvnOpBindBuffer, "BIND_BUFFER"},
    {kNvnOpBindState, "BIND_STATE"},
    {kNvnOpDraw, "DRAW"},
    {kNvnOpDispatch, "DISPATCH"},
    {kNvnOpBindProgram, "BIND_PROGRAM"},
    {kNvnOpSetRaster, "SET_RASTER"},
    {kNvnOpBindVertexAttrib, "BIND_VERTEX_ATTRIB"},
    {kNvnOpBindVertexStream, "BIND_VERTEX_STREAM"},
    {kNvnOpSetDepthRange, "SET_DEPTH_RANGE"},
    {kNvnOpClearDepthStencil, "CLEAR_DEPTH_STENCIL"},
    {kNvnOpClearTexture, "CLEAR_TEXTURE"},
    {kNvnOpCopyTexture, "COPY_TEXTURE"},
    {kNvnOpReportCounter, "REPORT_COUNTER"},
    {kNvnOpBindImage, "BIND_IMAGE"},
    {kNvnOpResetCounter, "RESET_COUNTER"},
    {kNvnOpTransformFeedback, "TRANSFORM_FEEDBACK"},
    {kNvnOpSignalEvent, "SIGNAL_EVENT"},
    {kNvnOpWaitEvent, "WAIT_EVENT"},
    {kNvnOpReportValue, "REPORT_VALUE"},
    {kNvnOpFenceSync, "FENCE_SYNC"},
    {kNvnOpWaitSync, "WAIT_SYNC"},
    {kNvnOpCopyBuffer, "COPY_BUFFER"},
    {kNvnOpClearBuffer, "CLEAR_BUFFER"},
    {kNvnOpUpdateUniform, "UPDATE_UNIFORM"},
    {kNvnOpCopyBufferTexture, "COPY_BUFFER_TEXTURE"},
    {kNvnOpEffectPoint, "EFFECT_POINT"},
    {kNvnOpBindTargetName, "BIND_TARGET_NAME"},
    {kNvnOpDownsample, "DOWNSAMPLE"},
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

void copy_words(void* dst, const uint8_t* src, size_t bytes) {
    if constexpr (std::endian::native == std::endian::little) {
        std::memcpy(dst, src, bytes);
    } else {
        for (size_t i = 0; i < bytes; i += 4) {
            const auto word = read_u32(src + i);
            std::memcpy(static_cast<uint8_t*>(dst) + i, &word, sizeof(word));
        }
    }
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

std::string entry_description(size_t offset, const uint8_t* entry, size_t remaining) {
    std::string where = "entry at offset " + std::to_string(offset);
    if (remaining >= sizeof(uint32_t)) {
        const uint32_t code = read_u32(entry);
        const char* name = find_op_name(code);
        where += ": op ";
        where += name ? name : "UNKNOWN";
        where += " (code " + std::to_string(code) + ")";
    }
    return where;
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

bool require_legacy(uint32_t raw_bytes, uint32_t legacy_bytes, EntryError& err) {
    if (raw_bytes < legacy_bytes) {
        return set_error(err, DecodeResultCode::InvalidLegacyPayload,
                         "raw_bytes " + std::to_string(raw_bytes) + " is less than legacy size " +
                             std::to_string(legacy_bytes));
    }
    return true;
}

bool require_no_native(uint32_t native_bytes, EntryError& err) {
    if (native_bytes != 0) {
        return set_error(err, DecodeResultCode::InvalidNativeBlock,
                         "typed op has native_bytes " + std::to_string(native_bytes));
    }
    return true;
}

bool require_typed(uint32_t raw_bytes, uint32_t native_bytes, uint32_t legacy_bytes, EntryError& err) {
    return require_legacy(raw_bytes, legacy_bytes, err) && require_no_native(native_bytes, err);
}

bool require_size(uint32_t raw_bytes, uint32_t expected, EntryError& err) {
    if (raw_bytes == expected) { return true; }
    return set_error(err, DecodeResultCode::InvalidLegacyPayload,
                     "raw_bytes " + std::to_string(raw_bytes) + " is not " + std::to_string(expected));
}

bool require_fixed(uint32_t raw_bytes, uint32_t native_bytes, uint32_t expected, EntryError& err) {
    return require_size(raw_bytes, expected, err) && require_no_native(native_bytes, err);
}

bool require_raw(uint32_t raw_bytes, uint32_t native_bytes, uint32_t legacy_bytes, EntryError& err) {
    if (!require_legacy(raw_bytes, legacy_bytes, err)) { return false; }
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

bool check_render_targets(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes, EntryError& err) {
    if (!require_typed(raw_bytes, native_bytes, kLegacyRenderTargetsBytes, err)) { return false; }
    const auto count = read_u32(p + 0);
    if (count > kMaxRenderTargets) {
        return set_error(err, DecodeResultCode::InvalidLegacyPayload,
                         "render target count " + std::to_string(count) + " is greater than 8");
    }
    return true;
}

bool decode_render_targets(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes, RenderTargets& out,
                           EntryError& err) {
    if (!check_render_targets(p, raw_bytes, native_bytes, err)) { return false; }
    out.count = read_u32(p);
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

bool check_bind_object(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes, NativeView& native,
                       EntryError& err) {
    if (!open_native(p, raw_bytes, native_bytes, native, err)) { return false; }
    if (native.size != kBindObjectNativeBytes) {
        return set_error(err, DecodeResultCode::InvalidNativeBlock,
                         "native_bytes " + std::to_string(native.size) + " is not " +
                             std::to_string(kBindObjectNativeBytes) + " for an object binding");
    }
    return true;
}

template <typename Binding>
bool decode_bind_object(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes, Binding& out,
                        uint64_t& object, EntryError& err) {
    if (native_bytes == 0) { return true; }
    NativeView native;
    if (!check_bind_object(p, raw_bytes, native_bytes, native, err)) { return false; }
    object = read_u64(native.data + 8);
    out.generation = read_u32(native.data + 16);
    out.resolved = read_u32(native.data + 20);
    out.has_native = true;
    return true;
}

bool decode_bind_texture(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes, BindTexture& out,
                         EntryError& err) {
    if (!require_legacy(raw_bytes, kLegacyBindTextureBytes, err)) { return false; }
    out.stage = read_u32(p + 0);
    out.slot = read_u32(p + 4);
    out.handle = read_u64(p + 8);
    out.plural = read_u32(p + 16);
    return decode_bind_object(p, raw_bytes, native_bytes, out, out.texture, err);
}

bool decode_bind_buffer(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes, BindBuffer& out,
                        EntryError& err) {
    if (!require_legacy(raw_bytes, kLegacyBindBufferBytes, err)) { return false; }
    out.kind = read_u32(p + 0);
    out.stage = read_u32(p + 4);
    out.slot = read_u32(p + 8);
    out.plural = read_u32(p + 12);
    out.addr = read_u64(p + 16);
    out.size = read_u64(p + 24);
    return decode_bind_object(p, raw_bytes, native_bytes, out, out.buffer, err);
}

bool decode_draw(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes, Draw& out, EntryError& err) {
    if (!require_typed(raw_bytes, native_bytes, kLegacyDrawBytes, err)) { return false; }
    out.kind = read_u32(p + 0);
    out.mode = read_u32(p + 4);
    out.type = read_u32(p + 8);
    out.count = read_u32(p + 12);
    out.address = read_u64(p + 16);
    out.first = read_u32(p + 24);
    out.base_vertex = read_u32(p + 28);
    out.base_instance = read_u32(p + 32);
    out.instances = read_u32(p + 36);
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

constexpr size_t compact_state_size(uint32_t kind) {
    return kind > kStateRenderEnable ? 0 : field_size(kind) + (kind == kStateRenderEnable ? sizeof(uint64_t) : 0);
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

bool check_bind_state(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes, NativeView& native,
                      EntryError& err) {
    if (!require_raw(raw_bytes, native_bytes, kLegacyBindStateBytes, err)) { return false; }
    const auto kind = read_u32(p), words = read_u32(p + 4);
    if (kind > kStateRenderEnable) {
        return set_error(err, DecodeResultCode::InvalidLegacyPayload,
                         "state kind " + std::to_string(kind) + " is greater than 10");
    }
    if (words < 1 || words > kBindStateMaxWords) {
        return set_error(err, DecodeResultCode::InvalidLegacyPayload,
                         "state words " + std::to_string(words) + " is not 1..5");
    }
    if (!open_native(p, raw_bytes, native_bytes, native, err)) { return false; }
    const uint32_t expected = bind_state_native_size(kind);
    if (native.size != expected) {
        return set_error(err, DecodeResultCode::InvalidNativeBlock,
                         "native_bytes " + std::to_string(native.size) + " is not " + std::to_string(expected) +
                             " for state kind " + std::to_string(kind));
    }
    const uint8_t* n = native.data;
    const uint32_t native_kind = read_u32(n + 8);
    if (native_kind != kind) {
        return set_error(err, DecodeResultCode::InvalidNativeBlock,
                         "native state kind " + std::to_string(native_kind) + " is not legacy kind " +
                             std::to_string(kind));
    }
    return true;
}

bool decode_bind_state(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes, BindState& out,
                       EntryError& err) {
    NativeView native;
    if (!check_bind_state(p, raw_bytes, native_bytes, native, err)) { return false; }
    out.kind = read_u32(p + 0);
    out.words = read_u32(p + 4);
    for (uint32_t i = 0; i < kBindStateMaxWords; ++i) { out.w[i] = read_u32(p + 8 + i * 4); }
    const auto* n = native.data;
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

void decode_set_raster_values(const uint8_t* n, uint32_t which, RasterValues& out) {
    switch (which) {
        case kRasterDepthBounds:
            out.depth_bounds_enabled = read_u32(n + 12);
            out.min_depth = read_f32(n + 16);
            out.max_depth = read_f32(n + 20);
            break;
        case kRasterDiscard: out.discard = read_u32(n + 12); break;
        case kRasterPolygonOffset:
            out.polygon_offset_factor = read_f32(n + 12);
            out.polygon_offset_units = read_f32(n + 16);
            out.polygon_offset_clamp = read_f32(n + 20);
            break;
        case kRasterDepthClamp: out.depth_clamp_near = read_u32(n + 12); break;
        case kRasterLineWidth: out.line_width = read_f32(n + 12); break;
        case kRasterPointSize: out.point_size = read_f32(n + 12); break;
    }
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
    const uint32_t expected = raster_native_size(out.which);
    if (native.size != expected) {
        return set_error(err, DecodeResultCode::InvalidNativeBlock,
                         "native_bytes " + std::to_string(native.size) + " is not " + std::to_string(expected) +
                             " for raster which " + std::to_string(out.which));
    }
    const uint8_t* n = native.data;
    const uint32_t native_which = read_u32(n + 8);
    if (native_which != out.which) {
        return set_error(err, DecodeResultCode::InvalidNativeBlock,
                         "native raster which " + std::to_string(native_which) + " is not legacy which " +
                             std::to_string(out.which));
    }
    out.values.which = out.which;
    decode_set_raster_values(n, out.which, out.values);
    return true;
}

bool check_bind_vertex_attrib(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes, NativeView& native,
                              EntryError& err) {
    if (!require_raw(raw_bytes, native_bytes, kLegacyBindVertexAttribBytes, err)) { return false; }
    const auto count = read_u32(p);
    if (count > kMaxVertexAttribs) {
        return set_error(err, DecodeResultCode::InvalidLegacyPayload,
                         "vertex attrib count " + std::to_string(count) + " is greater than 16");
    }
    if (!open_native(p, raw_bytes, native_bytes, native, err)) { return false; }
    const uint32_t expected = kNativeHeaderBytes + count * 16;
    if (native.size != expected) {
        return set_error(err, DecodeResultCode::InvalidNativeBlock,
                         "native_bytes " + std::to_string(native.size) + " is not " + std::to_string(expected) +
                             " for count " + std::to_string(count));
    }
    return true;
}

bool decode_bind_vertex_attrib(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes,
                               BindVertexAttrib& out, EntryError& err) {
    NativeView native;
    if (!check_bind_vertex_attrib(p, raw_bytes, native_bytes, native, err)) { return false; }
    out.count = read_u32(p + 0);
    for (uint32_t i = 0; i < kMaxVertexAttribs; ++i) { out.w[i] = read_u32(p + 4 + i * 4); }
    for (uint32_t i = 0; i < out.count; ++i) {
        const uint8_t* a = native.data + kNativeHeaderBytes + i * 16;
        out.attribs[i].enabled = read_u32(a + 0);
        out.attribs[i].format_index = read_u32(a + 4);
        out.attribs[i].relative_offset = read_u32(a + 8);
        out.attribs[i].stream_index = read_u32(a + 12);
    }
    return true;
}

bool decode_program_header(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes, auto& out,
                           NativeView& native, EntryError& err) {
    if (!require_raw(raw_bytes, native_bytes, kLegacyBindProgramBytes, err)) { return false; }
    out.program = read_u64(p + 0);
    out.set_ns = read_u64(p + 8);
    out.stage_mask = read_u32(p + 16);
    out.program_mask = read_u32(p + 20);
    out.word_count = read_u32(p + 24);
    if (out.word_count > kMaxProgramWords) {
        return set_error(err, DecodeResultCode::InvalidLegacyPayload,
                         "program word_count " + std::to_string(out.word_count) + " is greater than 178");
    }
    if (!open_native(p, raw_bytes, native_bytes, native, err)) { return false; }
    if (native.size < kProgramStageHeaderBytes) {
        return set_error(err, DecodeResultCode::InvalidNativeBlock, "truncated native program header");
    }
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
    return true;
}

bool check_program_stage(const uint8_t* r, uint32_t stage, uint32_t kind, uint32_t& streams, EntryError& err) {
    if (stage >= kMaxProgramStages) {
        return set_error(err, DecodeResultCode::InvalidNativeBlock,
                         "stage record stage " + std::to_string(stage) + " is greater than 5");
    }
    if (kind == kStageKindGraphics) {
        streams = read_u32(r + 56);
        if (streams > kMaxXfbStreams) {
            return set_error(err, DecodeResultCode::InvalidNativeBlock,
                             "xfb_count " + std::to_string(streams) + " is greater than 4");
        }
    } else if (kind != kStageKindCompute) {
        return set_error(err, DecodeResultCode::InvalidNativeBlock,
                         "stage record kind " + std::to_string(kind) + " is not 0 or 1");
    }
    return true;
}

bool decode_submission_program(const uint8_t* p, const uint8_t* n, const auto& header,
                               CompactOp& op, EntryError& err) {
    uint32_t stride = 0;
    bool found = !(header.stage_mask & 1);
    // The first complete legacy packet wins, even if its stride is zero.
    for (uint32_t i = 0; !found && i + 3 < header.word_count; ++i) {
        if (read_u32(p + 32 + i * 4) == 0x200301c0) {
            stride = read_u32(p + 32 + (i + 3) * 4);
            found = true;
        }
    }
    // Validate every stage even after finding a stride. No stage records
    // need to be materialized or retained on the submission path.
    for (uint32_t i = 0; i < header.stage_count; ++i) {
        const auto* r = n + kProgramStageHeaderBytes + i * kProgramStageRecordBytes;
        const auto stage = read_u32(r);
        uint32_t streams = 0;
        if (!check_program_stage(r, stage, read_u32(r + 4), streams, err)) { return false; }
        if (found || stage) { continue; }
        for (uint32_t j = 0; j < streams; ++j) {
            const auto* xfb = r + 60 + j * 12;
            if (!read_u32(xfb)) {
                stride = read_u32(xfb + 4);
                found = true;
                break;
            }
        }
    }
    std::construct_at(&op.program_info, CompactOp::ProgramInfo{header, stride});
    op.flags = CompactOp::kBindingOnly;
    return true;
}

bool decode_program_stages(const uint8_t* n, uint32_t stage_count, auto store, EntryError& err) {
    for (uint32_t s = 0; s < stage_count; ++s) {
        const uint8_t* r = n + kProgramStageHeaderBytes + s * kProgramStageRecordBytes;
        ProgramStage stage{};
        stage.stage = read_u32(r + 0);
        stage.kind = read_u32(r + 4);
        if (!check_program_stage(r, stage.stage, stage.kind, stage.xfb_count, err)) { return false; }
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
            for (uint32_t x = 0; x < kMaxXfbStreams; ++x) {
                const uint8_t* xfb = r + 60 + x * 12;
                stage.xfb[x].buffer_index = read_u32(xfb + 0);
                stage.xfb[x].stride = read_u32(xfb + 4);
                stage.xfb[x].layout_id = read_u32(xfb + 8);
            }
        } else {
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
        }
        store(s, stage);
    }
    return true;
}

bool decode_bind_program(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes, BindProgram& out,
                         EntryError& err) {
    NativeView native;
    if (!decode_program_header(p, raw_bytes, native_bytes, out, native, err)) { return false; }
    for (uint32_t i = 0; i < kMaxProgramWords; ++i) { out.words[i] = read_u32(p + 32 + i * 4); }
    return decode_program_stages(native.data, out.stage_count,
                                 [&](uint32_t i, const ProgramStage& stage) { out.stages[i] = stage; }, err);
}

bool decode_pool(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes, Pool& out, EntryError& err) {
    if (!require_fixed(raw_bytes, native_bytes, kLegacyPoolBytes, err)) { return false; }
    out.pool = read_u64(p);
    out.generation = read_u32(p + 8);
    out.native_epoch = read_u32(p + 12);
    return true;
}

bool decode_dispatch(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes, Dispatch& out, EntryError& err) {
    if (!require_fixed(raw_bytes, native_bytes, kLegacyDispatchBytes, err)) { return false; }
    out.x = read_u32(p);
    out.y = read_u32(p + 4);
    out.z = read_u32(p + 8);
    out.reserved = read_u32(p + 12);
    return true;
}

template <size_t Count> void read_words(const uint8_t* p, uint32_t (&words)[Count]) {
    for (size_t i = 0; i < Count; ++i) { words[i] = read_u32(p + i * 4); }
}

bool decode_clear_texture(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes, ClearTexture& out,
                          EntryError& err) {
    if (!require_fixed(raw_bytes, native_bytes, kLegacyClearTextureBytes, err)) { return false; }
    read_target(p, out.target);
    out.kind = read_u32(p + 56);
    out.mask = read_u32(p + 60);
    if (out.kind > kClearKindUint) {
        return set_error(err, DecodeResultCode::InvalidLegacyPayload, "invalid texture clear kind");
    }
    read_words(p + 64, out.region);
    read_words(p + 88, out.color);
    return true;
}

bool decode_copy_texture(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes, CopyTexture& out,
                         EntryError& err) {
    if (!require_fixed(raw_bytes, native_bytes, kLegacyCopyTextureBytes, err)) { return false; }
    read_target(p, out.dst);
    read_target(p + kTargetBytes, out.src);
    out.flags = read_u32(p + 112);
    out.reserved = read_u32(p + 116);
    read_words(p + 120, out.dst_region);
    read_words(p + 144, out.src_region);
    return true;
}

bool decode_report_counter(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes, ReportCounter& out,
                           EntryError& err) {
    if (!require_size(raw_bytes, kLegacyReportCounterBytes, err)) { return false; }
    out.type = read_u32(p);
    out.reserved = read_u32(p + 4);
    out.address = read_u64(p + 8);
    if (out.type > kCounterTimestamp) {
        return set_error(err, DecodeResultCode::InvalidLegacyPayload, "invalid report counter type");
    }
    if (native_bytes == 0) { return true; }
    NativeView native;
    if (!open_native(p, raw_bytes, native_bytes, native, err)) { return false; }
    if (native.size != kReportCounterNativeBytes) {
        return set_error(err, DecodeResultCode::InvalidNativeBlock, "invalid native report counter size");
    }
    const uint8_t* n = native.data;
    if (read_u32(n + 8) != out.type || read_u64(n + 16) != out.address) {
        return set_error(err, DecodeResultCode::InvalidNativeBlock, "native report counter does not match legacy");
    }
    out.query_kind = read_u32(n + 24);
    out.report_count = read_u32(n + 28);
    out.stride = read_u32(n + 32);
    const uint32_t kind = out.type == kCounterTimestamp ? kQueryTimestamp
                          : out.type == kCounterMulti   ? kQueryMulti
                                                        : kQuerySingle;
    const uint32_t count = out.type == kCounterMulti ? kMultiReportCount : 1;
    if (out.query_kind != kind || out.report_count != count || out.stride != kReportStride) {
        return set_error(err, DecodeResultCode::InvalidNativeBlock, "invalid native counter query layout");
    }
    out.has_native = true;
    return true;
}

bool decode_bind_image(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes, BindImage& out,
                       EntryError& err) {
    if (!require_fixed(raw_bytes, native_bytes, kLegacyBindImageBytes, err)) { return false; }
    out.stage = read_u32(p);
    out.first = read_u32(p + 4);
    out.count = read_u32(p + 8);
    out.plural = read_u32(p + 12);
    if (!valid_image_binding(out)) {
        return set_error(err, DecodeResultCode::InvalidLegacyPayload, "invalid image stage or slot range");
    }
    for (uint32_t i = 0; i < out.count; ++i) { out.handle[i] = read_u64(p + 16 + i * 8); }
    return true;
}

bool decode_reset_counter(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes, ResetCounter& out,
                          EntryError& err) {
    if (!require_size(raw_bytes, kLegacyResetCounterBytes, err)) { return false; }
    out.type = read_u32(p);
    out.reserved = read_u32(p + 4);
    if (out.type > kCounterTimestamp) {
        return set_error(err, DecodeResultCode::InvalidLegacyPayload, "invalid reset counter type");
    }
    if (native_bytes == 0) { return true; }
    NativeView native;
    if (!open_native(p, raw_bytes, native_bytes, native, err)) { return false; }
    if (native.size != kResetCounterNativeBytes) {
        return set_error(err, DecodeResultCode::InvalidNativeBlock, "invalid native reset counter size");
    }
    out.reset_word_table_index = read_u32(native.data + 12);
    if (read_u32(native.data + 8) != out.type || out.reset_word_table_index != out.type) {
        return set_error(err, DecodeResultCode::InvalidNativeBlock, "native reset counter does not match legacy");
    }
    out.has_native = true;
    return true;
}

bool decode_transform_feedback(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes, TransformFeedback& out,
                               EntryError& err) {
    if (!require_fixed(raw_bytes, native_bytes, kLegacyTransformFeedbackBytes, err)) { return false; }
    out.kind = read_u32(p);
    out.reserved = read_u32(p + 4);
    out.address = read_u64(p + 8);
    if (out.kind >= kXfbKindCount) {
        return set_error(err, DecodeResultCode::InvalidLegacyPayload, "invalid transform feedback kind");
    }
    return true;
}

bool decode_signal_event(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes, SignalEvent& out,
                         EntryError& err) {
    if (!require_fixed(raw_bytes, native_bytes, kLegacySignalEventBytes, err)) { return false; }
    out.event = read_u64(p);
    out.generation = read_u32(p + 8);
    out.mode = read_u32(p + 12);
    out.value = read_u32(p + 16);
    out.location = read_u32(p + 20);
    return true;
}

bool decode_wait_event(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes, WaitEvent& out,
                       EntryError& err) {
    if (!require_fixed(raw_bytes, native_bytes, kLegacyWaitEventBytes, err)) { return false; }
    out.event = read_u64(p);
    out.generation = read_u32(p + 8);
    out.mode = read_u32(p + 12);
    out.value = read_u32(p + 16);
    out.reserved = read_u32(p + 20);
    return true;
}

constexpr uint32_t kEffectPointHeaderBytes = 8;
constexpr uint32_t kBindTargetNameHeaderBytes = 16;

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
                           char* out, EntryError& err) {
    if (name_bytes == 0) {
        return set_error(err, DecodeResultCode::InvalidLegacyPayload, "name_bytes is 0");
    }
    if (name_offset > raw_bytes || name_bytes > raw_bytes - name_offset) {
        return set_error(err, DecodeResultCode::InvalidLegacyPayload,
                         "name_bytes " + std::to_string(name_bytes) + " exceeds raw_bytes " +
                             std::to_string(raw_bytes));
    }
    if (name_bytes > kMaxSyntheticNameBytes) {
        return set_error(err, DecodeResultCode::InvalidLegacyPayload, "synthetic name exceeds 128 bytes");
    }
    std::memcpy(out, p + name_offset, name_bytes);
    return true;
}

bool decode_effect_point(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes, EffectPoint& out,
                         EntryError& err) {
    if (!check_synthetic_header(raw_bytes, native_bytes, kEffectPointHeaderBytes, err)) { return false; }
    out.name_bytes = read_u32(p + 0);
    return decode_synthetic_name(p, kEffectPointHeaderBytes, out.name_bytes, raw_bytes, out.point_name, err);
}

bool decode_bind_target_name(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes, BindTargetName& out,
                             EntryError& err) {
    if (!check_synthetic_header(raw_bytes, native_bytes, kBindTargetNameHeaderBytes, err)) { return false; }
    out.texture = read_u64(p + 0);
    out.generation = read_u32(p + 8);
    out.name_bytes = read_u32(p + 12);
    return decode_synthetic_name(p, kBindTargetNameHeaderBytes, out.name_bytes, raw_bytes, out.name, err);
}

bool decode_report_value(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes, ReportValue& out,
                         EntryError& err) {
    if (!require_fixed(raw_bytes, native_bytes, kLegacyReportValueBytes, err)) { return false; }
    out.value = read_u32(p);
    out.reserved = read_u32(p + 4);
    out.address = read_u64(p + 8);
    return true;
}

bool decode_fence_sync(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes, FenceSync& out,
                       EntryError& err) {
    if (!require_fixed(raw_bytes, native_bytes, kLegacyFenceSyncBytes, err)) { return false; }
    out.sync = read_u64(p);
    out.generation = read_u32(p + 8);
    out.condition = read_u32(p + 12);
    out.flags = read_u32(p + 16);
    return true;
}

bool decode_wait_sync(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes, WaitSync& out, EntryError& err) {
    if (!require_fixed(raw_bytes, native_bytes, kLegacyWaitSyncBytes, err)) { return false; }
    out.sync = read_u64(p);
    out.generation = read_u32(p + 8);
    out.reserved = read_u32(p + 12);
    return true;
}

bool decode_copy_buffer(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes, CopyBuffer& out,
                        EntryError& err) {
    if (!require_fixed(raw_bytes, native_bytes, kLegacyCopyBufferBytes, err)) { return false; }
    out.src = read_u64(p);
    out.dst = read_u64(p + 8);
    out.size = read_u64(p + 16);
    if (out.src > UINT64_MAX - out.size || out.dst > UINT64_MAX - out.size) {
        return set_error(err, DecodeResultCode::InvalidLegacyPayload, "buffer copy range overflows");
    }
    return true;
}

bool decode_clear_buffer(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes, ClearBuffer& out,
                         EntryError& err) {
    if (!require_fixed(raw_bytes, native_bytes, kLegacyClearBufferBytes, err)) { return false; }
    out.dst = read_u64(p);
    out.size = read_u64(p + 8);
    out.value = read_u32(p + 16);
    out.reserved = read_u32(p + 20);
    if (out.dst > UINT64_MAX - out.size) {
        return set_error(err, DecodeResultCode::InvalidLegacyPayload, "buffer clear range overflows");
    }
    return true;
}

bool decode_uniform_header(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes, auto& out,
                           EntryError& err) {
    if (!require_typed(raw_bytes, native_bytes, kUpdateUniformHeaderBytes, err)) { return false; }
    out.address = read_u64(p);
    out.size256 = read_u32(p + 8);
    out.offset = read_u32(p + 12);
    out.words = read_u32(p + 16);
    out.reserved = read_u32(p + 20);
    if (out.words > kMaxUpdateUniformWords) {
        return set_error(err, DecodeResultCode::InvalidLegacyPayload, "too many uniform update words");
    }
    const uint32_t data_bytes = out.words * 4;
    const uint32_t padded = (data_bytes + kEntryAlignBytes - 1) & ~(kEntryAlignBytes - 1);
    if (!require_size(raw_bytes, kUpdateUniformHeaderBytes + padded, err)) { return false; }
    if (out.offset > UINT32_MAX - data_bytes || out.address > UINT64_MAX - out.offset - data_bytes) {
        return set_error(err, DecodeResultCode::InvalidLegacyPayload, "uniform update range overflows");
    }
    return true;
}

bool decode_update_uniform(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes, UpdateUniform& out,
                           EntryError& err) {
    if (!decode_uniform_header(p, raw_bytes, native_bytes, out, err)) { return false; }
    for (uint32_t i = 0; i < out.words; ++i) { out.data[i] = read_u32(p + kUpdateUniformHeaderBytes + i * 4); }
    return true;
}

bool decode_copy_buffer_texture(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes, CopyBufferTexture& out,
                                EntryError& err) {
    if (!require_fixed(raw_bytes, native_bytes, kLegacyCopyBufferTextureBytes, err)) { return false; }
    out.buffer = read_u64(p);
    read_target(p + 8, out.target);
    read_words(p + 64, out.region);
    out.flags = read_u32(p + 88);
    out.row_stride = read_u32(p + 92);
    out.image_stride = read_u32(p + 96);
    out.to_texture = read_u32(p + 100);
    out.reserved = read_u32(p + 104);
    if (out.to_texture > 1) {
        return set_error(err, DecodeResultCode::InvalidLegacyPayload, "invalid buffer texture copy direction");
    }
    return true;
}

bool decode_downsample(const uint8_t* p, uint32_t raw_bytes, uint32_t native_bytes, Downsample& out,
                       EntryError& err) {
    if (!require_fixed(raw_bytes, native_bytes, kLegacyDownsampleBytes, err)) { return false; }
    read_target(p, out.src);
    read_target(p + kTargetBytes, out.dst);
    out.tiled = read_u32(p + 112);
    out.reserved = read_u32(p + 116);
    if (out.tiled > 1) {
        return set_error(err, DecodeResultCode::InvalidLegacyPayload, "invalid downsample tiled flag");
    }
    return true;
}

// Keep one opcode-to-type mapping for both decoders and the recorder.
template<bool general_only = false, class Visitor>
bool dispatch(uint32_t code, Visitor visit) {
    switch (code) {
        case kNvnOpSetTexturePool:
        case kNvnOpSetSamplerPool:
            return visit.template operator()<Pool>(decode_pool);
        case kNvnOpSetRenderTargets:
            return visit.template operator()<RenderTargets>(decode_render_targets);
        case kNvnOpSetViewport:
            return visit.template operator()<Viewport>(decode_viewport);
        case kNvnOpSetScissor:
            return visit.template operator()<Scissor>(decode_scissor);
        case kNvnOpClearColor:
            return visit.template operator()<ClearColor>(decode_clear_color);
        case kNvnOpBarrier:
            return visit.template operator()<Barrier>(decode_barrier);
        case kNvnOpSetStencil:
            return visit.template operator()<Stencil>(decode_stencil);
        case kNvnOpSetBlendColor:
            return visit.template operator()<BlendColor>(decode_blend_color);
        case kNvnOpSetAlphaRef:
            return visit.template operator()<AlphaRef>(decode_alpha_ref);
        case kNvnOpBindTexture:
            if constexpr (general_only) { return false; }
            else { return visit.template operator()<BindTexture>(decode_bind_texture); }
        case kNvnOpBindBuffer:
            if constexpr (general_only) { return false; }
            else { return visit.template operator()<BindBuffer>(decode_bind_buffer); }
        case kNvnOpBindState:
            return visit.template operator()<BindState>(decode_bind_state);
        case kNvnOpDraw:
            return visit.template operator()<Draw>(decode_draw);
        case kNvnOpDispatch:
            return visit.template operator()<Dispatch>(decode_dispatch);
        case kNvnOpBindProgram:
            return visit.template operator()<BindProgram>(decode_bind_program);
        case kNvnOpSetRaster:
            return visit.template operator()<SetRaster>(decode_set_raster);
        case kNvnOpBindVertexAttrib:
            return visit.template operator()<BindVertexAttrib>(decode_bind_vertex_attrib);
        case kNvnOpBindVertexStream:
            return visit.template operator()<BindVertexStream>(decode_bind_vertex_stream);
        case kNvnOpSetDepthRange:
            return visit.template operator()<DepthRange>(decode_depth_range);
        case kNvnOpClearDepthStencil:
            return visit.template operator()<ClearDepthStencil>(decode_clear_depth_stencil);
        case kNvnOpClearTexture:
            return visit.template operator()<ClearTexture>(decode_clear_texture);
        case kNvnOpCopyTexture:
            return visit.template operator()<CopyTexture>(decode_copy_texture);
        case kNvnOpReportCounter:
            return visit.template operator()<ReportCounter>(decode_report_counter);
        case kNvnOpBindImage:
            return visit.template operator()<BindImage>(decode_bind_image);
        case kNvnOpResetCounter:
            return visit.template operator()<ResetCounter>(decode_reset_counter);
        case kNvnOpTransformFeedback:
            return visit.template operator()<TransformFeedback>(decode_transform_feedback);
        case kNvnOpSignalEvent:
            return visit.template operator()<SignalEvent>(decode_signal_event);
        case kNvnOpWaitEvent:
            return visit.template operator()<WaitEvent>(decode_wait_event);
        case kNvnOpReportValue:
            return visit.template operator()<ReportValue>(decode_report_value);
        case kNvnOpFenceSync:
            return visit.template operator()<FenceSync>(decode_fence_sync);
        case kNvnOpWaitSync:
            return visit.template operator()<WaitSync>(decode_wait_sync);
        case kNvnOpCopyBuffer:
            return visit.template operator()<CopyBuffer>(decode_copy_buffer);
        case kNvnOpClearBuffer:
            return visit.template operator()<ClearBuffer>(decode_clear_buffer);
        case kNvnOpUpdateUniform:
            return visit.template operator()<UpdateUniform>(decode_update_uniform);
        case kNvnOpCopyBufferTexture:
            return visit.template operator()<CopyBufferTexture>(decode_copy_buffer_texture);
        case kNvnOpEffectPoint:
            return visit.template operator()<EffectPoint>(decode_effect_point);
        case kNvnOpBindTargetName:
            return visit.template operator()<BindTargetName>(decode_bind_target_name);
        case kNvnOpDownsample:
            return visit.template operator()<Downsample>(decode_downsample);
        default: return false;
    }
}

// Keep the large decoded temporaries and switch spills off the bind path.
template<class Visitor>
[[gnu::noinline]] bool visit_general(uint32_t code, Visitor& visit) {
    return dispatch<true, Visitor&>(code, visit);
}

template<bool small = false, class Visitor>
DecodeResult walk(const uint8_t* data, size_t length, Visitor visit) {
    if (!data && length) {
        return fail(DecodeResultCode::InvalidArgument, "data is NULL with length " + std::to_string(length));
    }
    size_t offset = 0;
    EntryError err;
    while (offset < length) {
        const size_t remaining = length - offset;
        const uint8_t* entry = data + offset;
        auto where = [&] { return entry_description(offset, entry, remaining); };
        if (remaining < kEntryHeaderBytes) {
            return fail(DecodeResultCode::TruncatedHeader,
                        where() + ": header needs 16 bytes, " + std::to_string(remaining) + " remain");
        }
        const uint32_t code = read_u32(entry + 0);
        const uint32_t bytes = read_u32(entry + 4);
        const uint32_t raw_bytes = read_u32(entry + 8);
        const uint32_t native_bytes = read_u32(entry + 12);
        if (bytes % kEntryAlignBytes != 0) {
            return fail(DecodeResultCode::InvalidEntrySize,
                        where() + ": bytes " + std::to_string(bytes) + " is not a multiple of 8");
        }
        if (raw_bytes % kEntryAlignBytes != 0) {
            return fail(DecodeResultCode::InvalidEntrySize,
                        where() + ": raw_bytes " + std::to_string(raw_bytes) + " is not a multiple of 8");
        }
        const uint64_t split = static_cast<uint64_t>(raw_bytes) + static_cast<uint64_t>(native_bytes);
        if (split != static_cast<uint64_t>(bytes)) {
            return fail(DecodeResultCode::InvalidEntrySize,
                        where() + ": raw_bytes " + std::to_string(raw_bytes) + " plus native_bytes " +
                            std::to_string(native_bytes) + " is not bytes " + std::to_string(bytes));
        }
        if (bytes > remaining - kEntryHeaderBytes) {
            return fail(DecodeResultCode::TruncatedPayload,
                        where() + ": payload needs " + std::to_string(bytes) + " bytes, " +
                            std::to_string(remaining - kEntryHeaderBytes) + " remain");
        }
        const uint8_t* payload = entry + kEntryHeaderBytes;
        auto general = [&] {
            auto typed = [&]<class T>(auto decode) {
                return visit.template operator()<T>(code, offset, payload, raw_bytes, native_bytes, decode, err);
            };
            if constexpr (small) { return visit_general(code, typed); }
            else { return dispatch(code, typed); }
        };
        bool ok;
        if constexpr (small) {
            if (code == kNvnOpBindBuffer) {
                ok = visit.template operator()<BindBuffer>(code, offset, payload, raw_bytes, native_bytes,
                                                           decode_bind_buffer, err);
            } else if (code == kNvnOpBindTexture) {
                ok = visit.template operator()<BindTexture>(code, offset, payload, raw_bytes, native_bytes,
                                                            decode_bind_texture, err);
            } else {
                ok = general();
            }
        } else {
            ok = general();
        }
        if (!ok) {
            if (err.code == DecodeResultCode::Ok) { set_error(err, DecodeResultCode::UnsupportedOp, "unsupported op code"); }
            return fail(err.code, where() + ": " + err.reason);
        }
        offset += kEntryHeaderBytes + size_t(bytes);
    }
    return {};
}

// Compute the exact storage for a validated payload.
template<class T>
size_t arena_bytes(const uint8_t* p, size_t raw) {
    auto count = [](const uint8_t* p, size_t size, size_t at, uint32_t limit) {
        return size >= at + 4 ? std::min(read_u32(p + at), limit) : 0u;
    };
    if constexpr (std::is_same_v<T, EffectPoint>) {
        return offsetof(T, point_name) + read_u32(p);
    } else if constexpr (std::is_same_v<T, BindTargetName>) {
        return offsetof(T, name) + read_u32(p + 12);
    } else if constexpr (std::is_same_v<T, RenderTargets>) {
        auto slots = count(p, raw, 0, kMaxRenderTargets);
        // Legacy lists can also carry nonempty inactive targets. Trim only the empty suffix.
        if (raw >= kLegacyRenderTargetsBytes) {
            const auto* colors = p + kRenderTargetsColorOffset;
            for (size_t i = kMaxRenderTargets * kTargetBytes; i > slots * kTargetBytes; --i) {
                if (colors[i - 1]) { slots = 1 + (i - 1) / kTargetBytes; break; }
            }
        }
        return offsetof(T, color) + sizeof(Target) * (1 + slots);
    } else if constexpr (std::is_same_v<T, BindImage>) {
        return offsetof(T, handle) + 8 * count(p, raw, 8, kMaxImageBinds);
    } else {
        return sizeof(T);
    }
}
} // namespace

const char* op_code_name(uint32_t code) { return find_op_name(code); }

DecodeResult decode_command_list(const uint8_t* data, size_t length) {
    try {
        std::vector<DecodedOp> ops;
        auto result = walk(data, length, [&]<class T>(auto code, auto offset, auto p, auto raw, auto native,
                                                      auto decode, EntryError& err) {
            auto& op = ops.emplace_back();
            op.code = code;
            op.offset = offset;
            return decode(p, raw, native, op.value.emplace<T>(), err);
        });
        if (result.code == DecodeResultCode::Ok) { result.ops = std::move(ops); }
        return result;
    } catch (const std::bad_alloc&) {
        return fail(DecodeResultCode::OutOfMemory, {});
    }
}

void DecodedStream::reserve_bytes(size_t bytes, uint64_t* reallocs, bool texture_runs_enabled) {
    // Estimate one op per 32 wire bytes. Cap the estimate at 2.5 MiB so
    // lists dominated by large payloads leave room for the arena.
    // A growing sequence of short lists must not copy the entire prefix on each append.
    auto grow = [reallocs](auto& v, size_t extra) {
        const size_t limit = std::min<size_t>(UINT32_MAX, v.max_size());
        const auto need = v.size() + std::min(extra, limit - v.size());
        const auto cap = v.capacity();
        if (need > cap) {
            v.reserve(std::max(need, cap + std::min(cap, limit - cap)));
            if (reallocs) { ++*reallocs; }
        }
    };
    grow(ops, std::min<size_t>(bytes / 32, 40 * 1024));
    grow(arena, bytes / 16);
    if (texture_runs_enabled) { grow(texture_runs, std::min<size_t>(bytes / 48, 40 * 1024)); }
}

template<bool counted, bool small = false>
static bool append_list(const uint8_t* data, size_t length, DecodedStream& out, std::string& error,
                        uint64_t* reallocs, ProgramDecode programs, bool texture_runs_enabled, DecodeDiag* d) {
    const size_t begin = out.ops.size(), first_word = out.arena.size(), first_bind = out.binds.size();
    const size_t first_texture_run = out.texture_runs.size();
    size_t logical_count = 0;
    error.clear();
    try {
        if (data && length) {
            if constexpr (counted) {
                uint64_t growth = 0;
                out.reserve_bytes(length, &growth, texture_runs_enabled);
                d->reserve_growth += growth;
                if (reallocs) { *reallocs += growth; }
            } else {
                out.reserve_bytes(length, reallocs, texture_runs_enabled);
            }
        }
        auto result = walk<small>(data, length, [&]<class T>(auto code, auto offset, auto p, auto raw, auto native,
                                                      auto decode, EntryError& err) {
            ++logical_count;
            if constexpr (counted) {
                d->raw_bytes += raw;
                d->native_bytes += native;
                switch (code) {
                    case kNvnOpBindBuffer: ++d->buffer; break;
                    case kNvnOpBindTexture: ++d->texture; break;
                    case kNvnOpBindState: ++d->state; break;
                    case kNvnOpBindProgram: ++d->program; break;
                    case kNvnOpSetRaster: ++d->raster; break;
                    case kNvnOpDraw: ++d->draw; break;
                    default: ++d->other; break;
                }
            }
            static_assert(std::is_trivially_copyable_v<T>);
            if constexpr (std::is_same_v<T, BindBuffer>) {
                if (programs == ProgramDecode::Submission && raw >= kLegacyBindBufferBytes) {
                    const auto kind = read_u32(p), stage = read_u32(p + 4), slot = read_u32(p + 8);
                    // Leave refused XFB binds standalone for prepare's first-error offset.
                    if (kind <= 3 && stage <= UINT8_MAX && slot <= UINT8_MAX &&
                        (kind != 3 || (!stage && slot < kMaxXfbStreams))) {
                        NativeView object;
                        if (!require_legacy(raw, kLegacyBindBufferBytes, err) ||
                            (native && !check_bind_object(p, raw, native, object, err))) { return false; }
                        if (out.binds.size() >= UINT32_MAX) { throw std::bad_alloc(); }
                        if (out.ops.size() == begin || out.ops.back().code != kBindBufferRun) {
                            if (out.ops.size() >= UINT32_MAX) { throw std::bad_alloc(); }
                            if (reallocs && out.ops.size() == out.ops.capacity()) { ++*reallocs; }
                            if constexpr (counted) { d->append_growth += out.ops.size() == out.ops.capacity(); }
                            if constexpr (counted) { ++d->run_headers; }
                            out.ops.emplace_back(kBindBufferRun, offset).bind_run = {uint32_t(out.binds.size()), 0};
                        }
                        if (reallocs && out.binds.size() == out.binds.capacity()) { ++*reallocs; }
                        if constexpr (counted) { d->append_growth += out.binds.size() == out.binds.capacity(); }
                        out.binds.push_back({read_u64(p + 16), read_u64(p + 24),
                                             uint8_t(kind), uint8_t(stage), uint8_t(slot), 0});
                        ++out.ops.back().bind_run.count;
                        return true;
                    }
                }
            }
            if (out.ops.size() >= UINT32_MAX) { throw std::bad_alloc(); }
            if (out.ops.size() == out.ops.capacity() && reallocs) { ++*reallocs; }
            if constexpr (counted) { d->append_growth += out.ops.size() == out.ops.capacity(); }
            auto& op = out.ops.emplace_back(static_cast<uint16_t>(code), offset);
            auto allocate = [&](size_t bytes) {
                const size_t words_add = (bytes + 7) / 8;
                if (words_add > UINT32_MAX - out.arena.size()) { throw std::bad_alloc(); }
                op.arena = {uint32_t(out.arena.size()), uint32_t(bytes)};
                if (out.arena.size() + words_add > out.arena.capacity() && reallocs) { ++*reallocs; }
                if constexpr (counted) {
                    d->arena_requested += bytes;
                    d->append_growth += out.arena.size() + words_add > out.arena.capacity();
                }
                // resize zeroes alignment gaps and the last partial word.
                out.arena.resize(out.arena.size() + words_add);
                return reinterpret_cast<uint8_t*>(out.arena.data() + op.arena.word);
            };
            if constexpr (std::is_same_v<T, BindBuffer>) {
                static_assert(offsetof(T, has_native) == sizeof(op.data));
                if constexpr (std::endian::native != std::endian::little) {
                    BindBuffer value{};
                    if (!decode(p, raw, native, value, err)) { return false; }
                    std::memcpy(op.data, &value, sizeof(op.data));
                    op.flags = value.has_native;
                    return true;
                }
                if (!require_legacy(raw, kLegacyBindBufferBytes, err)) { return false; }
                NativeView object;
                if (native && !check_bind_object(p, raw, native, object, err)) { return false; }
                static_assert(offsetof(T, buffer) == kLegacyBindBufferBytes);
                copy_words(op.data, p, kLegacyBindBufferBytes);
                auto* fields = op.data + kLegacyBindBufferBytes;
                if (native) { copy_words(fields, object.data + 8, 16); }
                else { std::memset(fields, 0, 16); }
                op.flags = native != 0;
            } else if constexpr (std::is_same_v<T, SetRaster>) {
                SetRaster value{};
                if (!decode(p, raw, native, value, err)) { return false; }
                // A forward-compatible raw payload can include trailing extension words.
                std::memcpy(op.data, p, kLegacySetRasterBytes);
                static_assert(kLegacySetRasterBytes + 24 <= sizeof(op.data));
                std::memcpy(op.data + kLegacySetRasterBytes, p + raw, native);
            } else if constexpr (sizeof(T) <= sizeof(op.data)) {
                // The byte array provides storage for the decoded value. Value
                // initialization also covers optional native fields on legacy ops.
                static_assert(alignof(T) <= alignof(CompactOp) && offsetof(CompactOp, data) % alignof(T) == 0);
                auto* value = std::construct_at(reinterpret_cast<T*>(op.data));
                return decode(p, raw, native, *value, err);
            } else if constexpr (std::is_same_v<T, BindProgram>) {
                struct Header : ProgramBinding { uint32_t word_count, stage_count; } h;
                NativeView view;
                if (!decode_program_header(p, raw, native, h, view, err)) { return false; }
                if (programs == ProgramDecode::Submission) {
                    return decode_submission_program(p, view.data, h, op, err);
                }
                const auto words = h.word_count * sizeof(uint32_t);
                const auto prefix = offsetof(T, words) + words;
                auto* dst = allocate(prefix + 8 + h.stage_count * sizeof(ProgramStage));
                static_assert(offsetof(ProgramBinding, generation) == offsetof(T, word_count));
                std::memcpy(dst, static_cast<const ProgramBinding*>(&h), offsetof(T, word_count));
                std::memcpy(dst + offsetof(T, word_count), &h.word_count, 4);
                copy_words(dst + offsetof(T, words), p + 32, words);
                std::memcpy(dst + prefix, &h.generation, 4);
                std::memcpy(dst + prefix + 4, &h.stage_count, 4);
                return decode_program_stages(view.data, h.stage_count, [&](uint32_t i, const ProgramStage& stage) {
                    std::memcpy(dst + prefix + 8 + i * sizeof(stage), &stage, sizeof(stage));
                }, err);
            } else if constexpr (std::is_same_v<T, BindState>) {
                NativeView view;
                if (!check_bind_state(p, raw, native, view, err)) { return false; }
                const auto kind = read_u32(p);
                auto* dst = allocate(offsetof(T, values) + compact_state_size(kind));
                copy_words(dst, p, kLegacyBindStateBytes);
                const auto size = field_size(kind);
                copy_words(dst + offsetof(T, values), view.data + 12, size);
                if (kind == kStateRenderEnable) {
                    const auto sync = read_u64(view.data + 24);
                    std::memcpy(dst + offsetof(T, values) + size, &sync, sizeof(sync));
                }
            } else if constexpr (std::is_same_v<T, RenderTargets>) {
                if (!check_render_targets(p, raw, native, err)) { return false; }
                const auto bytes = arena_bytes<T>(p, raw);
                auto* dst = allocate(bytes);
                Target target;
                read_target(p + kRenderTargetsDepthOffset, target);
                std::memcpy(dst, &target, sizeof(target));
                copy_words(dst + sizeof(Target), p, 4);
                for (size_t offset = sizeof(Target) + offsetof(T, color), i = 0; offset < bytes;
                     offset += sizeof(Target), ++i) {
                    read_target(p + kRenderTargetsColorOffset + i * kTargetBytes, target);
                    std::memcpy(dst + offset, &target, sizeof(target));
                }
            } else if constexpr (std::is_same_v<T, BindVertexAttrib>) {
                NativeView view;
                if (!check_bind_vertex_attrib(p, raw, native, view, err)) { return false; }
                static_assert(offsetof(T, attribs) == kLegacyBindVertexAttribBytes && sizeof(VertexAttribValue) == 16);
                auto* dst = allocate(kLegacyBindVertexAttribBytes + native - kNativeHeaderBytes);
                copy_words(dst, p, kLegacyBindVertexAttribBytes);
                copy_words(dst + kLegacyBindVertexAttribBytes, view.data + kNativeHeaderBytes, native - kNativeHeaderBytes);
            } else if constexpr (std::is_same_v<T, UpdateUniform>) {
                struct Header { uint64_t address; uint32_t size256, offset, words, reserved; } h;
                if (!decode_uniform_header(p, raw, native, h, err)) { return false; }
                static_assert(sizeof(h) == offsetof(T, data));
                auto* dst = allocate(sizeof(h) + h.words * 4);
                std::memcpy(dst, &h, sizeof(h));
                copy_words(dst + sizeof(h), p + kUpdateUniformHeaderBytes, h.words * 4);
            } else {
                T value{};
                if (!decode(p, raw, native, value, err)) { return false; }
                const auto bytes = arena_bytes<T>(p, raw);
                if constexpr (counted) { d->temp_copy_bytes += bytes; }
                std::memcpy(allocate(bytes), &value, bytes);
            }
            return true;
        });
        out.status = result.code;
        if (result.code == DecodeResultCode::Ok) {
            const size_t end = out.ops.size();
            if (texture_runs_enabled && programs == ProgramDecode::Submission) {
                size_t read = begin, write = begin;
                while (read < end) {
                    size_t run_end = read + 1;
                    if (out.ops[read].code == kNvnOpBindTexture) {
                        while (run_end < end && out.ops[run_end].code == kNvnOpBindTexture) { ++run_end; }
                    }
                    const size_t count = run_end - read;
                    if (count >= 2 && out.ops[read].code == kNvnOpBindTexture) {
                        if (out.texture_runs.size() > UINT32_MAX || count > UINT32_MAX) { throw std::bad_alloc(); }
                        const uint32_t first = uint32_t(out.texture_runs.size());
                        for (size_t i = read; i < run_end; ++i) {
                            if constexpr (counted) { d->append_growth += out.texture_runs.size() == out.texture_runs.capacity(); }
                            out.texture_runs.push_back({out.ops[i].offset, out.ops[i].copy_inline<BindTexture>()});
                        }
                        CompactOp compact = out.ops[read];
                        if constexpr (counted) { ++d->run_headers; }
                        compact.code = kBindTextureRun;
                        compact.flags = 0;
                        compact.texture_run = {first, uint32_t(count)};
                        out.ops[write++] = compact;
                    } else {
                        out.ops[write++] = out.ops[read];
                    }
                    read = run_end;
                }
                out.ops.resize(write);
            }
            if (logical_count > UINT32_MAX) { throw std::bad_alloc(); }
            if constexpr (counted) { d->append_growth += out.lists.size() == out.lists.capacity(); }
            out.lists.push_back({uint32_t(begin), uint32_t(out.ops.size() - begin), uint32_t(logical_count)});
            if constexpr (counted) {
                d->logical = logical_count;
                d->physical = out.ops.size() - begin;
                d->side_entries = out.binds.size() - first_bind + out.texture_runs.size() - first_texture_run;
                d->arena_padded = (out.arena.size() - first_word) * sizeof(uint64_t);
            }
            return true;
        }
        error = std::move(result.error);
    } catch (const std::bad_alloc&) {
        out.status = DecodeResultCode::OutOfMemory;
    }
    out.binds.resize(first_bind);
    out.texture_runs.resize(first_texture_run);
    out.ops.resize(begin);
    out.arena.resize(first_word);
    return false;
}

bool decode_command_stream_append(const uint8_t* data, size_t length, DecodedStream& out, std::string& error,
                                  uint64_t* reallocs, ProgramDecode programs, bool texture_runs_enabled) {
    return append_list<false>(data, length, out, error, reallocs, programs, texture_runs_enabled, nullptr);
}

bool append_small(const uint8_t* data, size_t length, DecodedStream& out, std::string& error,
                  uint64_t* reallocs, bool texture_runs_enabled) {
    return append_list<false, true>(data, length, out, error, reallocs, ProgramDecode::Submission,
                                    texture_runs_enabled, nullptr);
}

bool append_counted(const uint8_t* data, size_t length, DecodedStream& out, std::string& error,
                    uint64_t* reallocs, bool texture_runs_enabled, DecodeDiag& totals) {
    DecodeDiag delta;
    ++totals.attempts;
    if (!append_list<true>(data, length, out, error, reallocs, ProgramDecode::Submission,
                           texture_runs_enabled, &delta)) {
        ++totals.failures;
        return false;
    }
    ++totals.commits;
    totals.add(delta);
    return true;
}

ProgramBinding CompactOp::arena_program(const DecodedStream& stream, uint32_t* feedback_stride) const noexcept {
    const auto* src = reinterpret_cast<const uint8_t*>(stream.arena.data() + arena.word);
    auto word = [](const uint8_t* p) {
        uint32_t v;
        std::memcpy(&v, p, sizeof(v));
        return v;
    };
    ProgramBinding binding;
    static_assert(offsetof(BindProgram, word_count) == offsetof(ProgramBinding, generation));
    std::memcpy(static_cast<void*>(&binding), src, offsetof(BindProgram, word_count));
    const auto count = word(src + offsetof(BindProgram, word_count));
    const auto* words = src + offsetof(BindProgram, words);
    const auto* suffix = words + count * sizeof(uint32_t);
    binding.generation = word(suffix);
    if (!feedback_stride || !(binding.stage_mask & 1)) { return binding; }

    // The first legacy TRANSFORM_FEEDBACK_CONTROL packet overrides native stream zero.
    for (uint32_t i = 0; i + 3 < count; ++i) {
        if (word(words + i * 4) == 0x200301c0) {
            *feedback_stride = word(words + (i + 3) * 4);
            return binding;
        }
    }
    const auto stage_count = word(suffix + 4);
    for (uint32_t i = 0; i < stage_count; ++i) {
        const auto* stage = suffix + 8 + i * sizeof(ProgramStage);
        if (word(stage + offsetof(ProgramStage, stage))) { continue; }
        const auto streams = word(stage + offsetof(ProgramStage, xfb_count));
        for (uint32_t j = 0; j < streams; ++j) {
            const auto* xfb = stage + offsetof(ProgramStage, xfb) + j * sizeof(XfbStream);
            if (!word(xfb + offsetof(XfbStream, buffer_index))) {
                *feedback_stride = word(xfb + offsetof(XfbStream, stride));
                return binding;
            }
        }
    }
    *feedback_stride = 0;
    return binding;
}

SetRaster CompactOp::raster() const noexcept {
    SetRaster value{};
    const auto* p = reinterpret_cast<const uint8_t*>(data);
    value.values.which = value.which = read_u32(p);
    for (unsigned i = 0; i < kRasterWordCount; ++i) { value.w[i] = read_u32(p + 4 + i * 4); }
    decode_set_raster_values(p + kLegacySetRasterBytes, value.which, value.values);
    return value;
}

void CompactOp::expand(const DecodedStream& stream, DecodedOp& out) const noexcept {
    out.code = code;
    out.offset = offset;
    if (code == kNvnOpBindProgram && flags == kBindingOnly) {
        auto& value = out.value.emplace<BindProgram>();
        const auto& b = program_info.binding;
        value.program = b.program;
        value.set_ns = b.set_ns;
        value.stage_mask = b.stage_mask;
        value.program_mask = b.program_mask;
        value.generation = b.generation;
        return;
    }
    dispatch(code, [&]<class T>(auto) {
        auto& value = out.value.emplace<T>();
        if constexpr (std::is_same_v<T, BindBuffer>) {
            std::memcpy(static_cast<void*>(&value), data, sizeof(data));
            value.has_native = flags != 0;
        } else if constexpr (std::is_same_v<T, SetRaster>) {
            value = raster();
        } else if constexpr (sizeof(T) <= sizeof(data)) {
            std::memcpy(static_cast<void*>(&value), data, sizeof(T));
        } else {
            const auto* src = reinterpret_cast<const uint8_t*>(stream.arena.data() + arena.word);
            if constexpr (std::is_same_v<T, BindProgram>) {
                std::memcpy(static_cast<void*>(&value), src, offsetof(T, words));
                const size_t words = value.word_count * 4;
                std::memcpy(value.words, src + offsetof(T, words), words);
                const size_t prefix = offsetof(T, words) + words;
                std::memcpy(reinterpret_cast<uint8_t*>(&value) + offsetof(T, generation), src + prefix,
                            arena.bytes - prefix);
            } else if constexpr (std::is_same_v<T, BindState>) {
                std::memcpy(static_cast<void*>(&value), src, offsetof(T, values));
                bind_state(stream).store(value.values);
            } else if constexpr (std::is_same_v<T, RenderTargets>) {
                std::memcpy(&value.depth, src, sizeof(Target));
                std::memcpy(static_cast<void*>(&value), src + sizeof(Target), arena.bytes - sizeof(Target));
            } else {
                std::memcpy(static_cast<void*>(&value), src, arena.bytes);
            }
        }
        return true;
    });
}

} // namespace asagiri_op
