// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "vk_record.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <new>
#include <string>
#include <utility>
#include <vector>

namespace asagiri_vk {
namespace {

using namespace asagiri_op;

constexpr uint32_t kBarrierBitWaitIdle = 1u << 0;
constexpr uint32_t kBarrierBitFragment = 1u << 1;
constexpr uint32_t kBarrierBitTiled = 1u << 2;
constexpr uint32_t kBarrierBitRefCnt = 1u << 3;
constexpr uint32_t kBarrierBitInvalidate = 1u << 4;
constexpr uint32_t kBarrierBitShaderCache = 1u << 5;
constexpr uint32_t kBarrierBitTextureCache = 1u << 6;
constexpr uint32_t kBarrierBit4B2 = 1u << 7;
constexpr uint32_t kBarrierBitMemory = 1u << 8;
constexpr uint32_t kBarrierBitMask = 0x1FFu;

struct BarrierMasks {
    VkPipelineStageFlags src_stage = 0;
    VkPipelineStageFlags dst_stage = 0;
    VkAccessFlags src_access = 0;
    VkAccessFlags dst_access = 0;
};

float bits_to_float(uint32_t bits) {
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

void add_full_memory_barrier(BarrierMasks& masks) {
    masks.src_stage |= VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    masks.dst_stage |= VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    masks.src_access |= VK_ACCESS_MEMORY_WRITE_BIT;
    masks.dst_access |= VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
}

// GUESS: idle, cache, memory and unknown bits use a full memory barrier. FRAGMENT orders color writes before fragment
// reads. TILED orders color attachment reads and writes. Bits above 8 are ignored, as in the engine.
BarrierMasks map_barrier_bits(uint32_t bits) {
    BarrierMasks masks;
    const uint32_t known = bits & kBarrierBitMask;
    if (known == 0) {
        add_full_memory_barrier(masks);
        return masks;
    }
    if ((known & (kBarrierBitWaitIdle | kBarrierBitRefCnt | kBarrierBitInvalidate | kBarrierBitShaderCache |
                  kBarrierBitTextureCache | kBarrierBit4B2 | kBarrierBitMemory)) != 0) {
        add_full_memory_barrier(masks);
        return masks;
    }
    if ((known & kBarrierBitFragment) != 0) {
        masks.src_stage |= VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        masks.src_access |= VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        masks.dst_stage |= VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
        masks.dst_access |= VK_ACCESS_SHADER_READ_BIT;
    }
    if ((known & kBarrierBitTiled) != 0) {
        const VkPipelineStageFlags stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        const VkAccessFlags access = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        masks.src_stage |= stage;
        masks.dst_stage |= stage;
        masks.src_access |= access;
        masks.dst_access |= access;
    }
    return masks;
}

std::string op_name(uint32_t code) {
    const char* name = op_code_name(code);
    return name != nullptr ? name : "UNKNOWN";
}

std::string op_label(uint32_t code) {
    return op_name(code) + " (code " + std::to_string(code) + ")";
}

VkRecordResult refuse(const VkRecordContext& context, VkRecordResultCode code, std::string reason) {
    VkRecordResult result;
    result.code = code;
    result.error = "record_command_list: " + std::move(reason);
    if (context.log != nullptr) { context.log(context.log_user_data, result.error.c_str()); }
    return result;
}

template <typename Function>
bool require_function(Function function, const char* name, VkRecordResultCode& code, std::string& reason) {
    if (function != nullptr) { return true; }
    code = VkRecordResultCode::MissingFunction;
    reason = std::string(name) + " is NULL";
    return false;
}

template <typename Value>
bool require_value(const auto& op, VkRecordResultCode& code, std::string& reason) {
    if (std::holds_alternative<Value>(op.value)) { return true; }
    code = VkRecordResultCode::InvalidArgument;
    reason = "op " + op_label(op.code) + ": decoded value type mismatch";
    return false;
}

bool invalid_op(uint32_t opcode, std::string detail, VkRecordResultCode& code, std::string& reason) {
    code = VkRecordResultCode::InvalidArgument;
    reason = "op " + op_label(opcode) + ": " + std::move(detail);
    return false;
}

bool valid_stencil_face(uint32_t face) {
    return face == kStencilFaceFront || face == kStencilFaceBack || face == kStencilFaceBoth;
}

// ABI v3 does not expose support for VK_EXT_depth_range_unrestricted.
bool valid_depth(float depth) { return depth >= 0.0f && depth <= 1.0f; }

bool validate_viewport(const VkCommandFns& functions, uint32_t opcode, uint32_t index, VkRecordResultCode& code,
                       std::string& reason) {
    if (index >= kMaxViewports) {
        return invalid_op(opcode, "viewport index " + std::to_string(index) + " is out of range", code, reason);
    }
    return require_function(functions.set_viewport, "vkCmdSetViewport", code, reason);
}

template <class T>
bool validate_state_value(const VkCommandFns& functions, uint32_t opcode, const T& value,
                          VkRecordResultCode& code, std::string& reason) {
    if constexpr (std::is_same_v<T, Viewport>) {
        return validate_viewport(functions, opcode, value.index, code, reason);
    } else if constexpr (std::is_same_v<T, Scissor>) {
        if (value.index >= kMaxViewports) { return invalid_op(opcode, "invalid scissor index", code, reason); }
        if (value.width < 0 || value.height < 0) {
            return invalid_op(opcode, "scissor size " + std::to_string(value.width) + "x" +
                              std::to_string(value.height) + " is negative", code, reason);
        }
        return require_function(functions.set_scissor, "vkCmdSetScissor", code, reason);
    } else if constexpr (std::is_same_v<T, Stencil>) {
        if (value.which > kStencilWhichWriteMask) {
            return invalid_op(opcode, "stencil which " + std::to_string(value.which) + " is not 0..2", code, reason);
        }
        if (!valid_stencil_face(value.face)) {
            return invalid_op(opcode, "stencil face " + std::to_string(value.face) + " is not 1..3", code, reason);
        }
        if (value.which == kStencilWhichReference) {
            return require_function(functions.set_stencil_reference, "vkCmdSetStencilReference", code, reason);
        }
        if (value.which == kStencilWhichCompareMask) {
            return require_function(functions.set_stencil_compare_mask, "vkCmdSetStencilCompareMask", code, reason);
        }
        return require_function(functions.set_stencil_write_mask, "vkCmdSetStencilWriteMask", code, reason);
    } else if constexpr (std::is_same_v<T, BlendColor>) {
        return require_function(functions.set_blend_constants, "vkCmdSetBlendConstants", code, reason);
    } else if constexpr (std::is_same_v<T, DepthRange>) {
        return validate_viewport(functions, opcode, value.index, code, reason);
    } else if constexpr (std::is_same_v<T, SetRaster>) {
        if (value.which > kMaxRasterWhich) {
            return invalid_op(opcode, "raster which " + std::to_string(value.which) + " is not 0.." +
                              std::to_string(kMaxRasterWhich), code, reason);
        }
        if (value.which == kRasterWhichDepthBounds) {
            return require_function(functions.set_depth_bounds, "vkCmdSetDepthBounds", code, reason);
        }
        return true;
    } else {
        static_assert(std::is_same_v<T, AlphaRef> || std::is_same_v<T, BindTexture>);
        return true;
    }
}

bool validate_state(const VkCommandFns& functions, const auto& op, VkRecordResultCode& code,
                    std::string& reason) {
    auto check = [&]<class T>() {
        return require_value<T>(op, code, reason) &&
               validate_state_value(functions, op.code, std::get<T>(op.value), code, reason);
    };
    switch (op.code) {
        case kNvnOpSetViewport: return check.template operator()<Viewport>();
        case kNvnOpSetScissor: return check.template operator()<Scissor>();
        case kNvnOpSetStencil: return check.template operator()<Stencil>();
        case kNvnOpSetBlendColor: return check.template operator()<BlendColor>();
        case kNvnOpSetAlphaRef: return check.template operator()<AlphaRef>();
        case kNvnOpSetDepthRange: return check.template operator()<DepthRange>();
        case kNvnOpSetRaster: return check.template operator()<SetRaster>();
        case kNvnOpBindTexture: return check.template operator()<BindTexture>();
        default: return false;
    }
}

bool validate_op(const VkCommandFns& functions, const DecodedOp& op, VkRecordResultCode& code,
                 std::string& reason) {
    switch (op.code) {
        case kNvnOpBindTexture:
        case kNvnOpSetViewport:
        case kNvnOpSetScissor:
        case kNvnOpSetStencil:
        case kNvnOpSetBlendColor:
        case kNvnOpSetAlphaRef:
        case kNvnOpSetDepthRange:
        case kNvnOpSetRaster:
            return validate_state(functions, op, code, reason);

        case kNvnOpSetTexturePool:
        case kNvnOpSetSamplerPool:
            return require_value<Pool>(op, code, reason);
        case kNvnOpBindImage: {
            if (!require_value<BindImage>(op, code, reason)) { return false; }
            if (!valid_image_binding(std::get<BindImage>(op.value))) {
                return invalid_op(op.code, "image stage or slot range is invalid", code, reason);
            }
            return true;
        }
        case kNvnOpSetRenderTargets: {
            if (!require_value<RenderTargets>(op, code, reason)) { return false; }
            const RenderTargets& value = std::get<RenderTargets>(op.value);
            if (value.count > kMaxRenderTargets) {
                return invalid_op(op.code, "render target count " + std::to_string(value.count) + " is greater than " +
                                                std::to_string(kMaxRenderTargets),
                                        code, reason);
            }
            return true;
        }
        case kNvnOpClearColor: {
            if (!require_value<ClearColor>(op, code, reason)) { return false; }
            const ClearColor& value = std::get<ClearColor>(op.value);
            if (value.index >= kMaxRenderTargets) {
                return invalid_op(op.code, "clear color index " + std::to_string(value.index) + " is not less than " +
                                                std::to_string(kMaxRenderTargets),
                                        code, reason);
            }
            return true;
        }
        case kNvnOpBarrier:
            if (!require_value<Barrier>(op, code, reason)) { return false; }
            return require_function(functions.pipeline_barrier, "vkCmdPipelineBarrier", code, reason);
        case kNvnOpBindVertexAttrib: {
            if (!require_value<BindVertexAttrib>(op, code, reason)) { return false; }
            const BindVertexAttrib& value = std::get<BindVertexAttrib>(op.value);
            if (value.count > kMaxVertexAttribs) {
                return invalid_op(op.code, "vertex attrib count " + std::to_string(value.count) + " is greater than " +
                                                std::to_string(kMaxVertexAttribs),
                                        code, reason);
            }
            return true;
        }
        case kNvnOpBindVertexStream: {
            if (!require_value<BindVertexStream>(op, code, reason)) { return false; }
            const BindVertexStream& value = std::get<BindVertexStream>(op.value);
            if (value.count > kMaxVertexStreams) {
                return invalid_op(op.code, "vertex stream count " + std::to_string(value.count) + " is greater than " +
                                                std::to_string(kMaxVertexStreams),
                                        code, reason);
            }
            return true;
        }
        case kNvnOpBindBuffer:
            return require_value<BindBuffer>(op, code, reason);
        case kNvnOpBindProgram:
            return require_value<BindProgram>(op, code, reason);
        case kNvnOpBindState: {
            if (!require_value<BindState>(op, code, reason)) { return false; }
            const BindState& value = std::get<BindState>(op.value);
            if (value.kind >= kBindStateKindCount) {
                return invalid_op(op.code, "state kind " + std::to_string(value.kind) + " is not 0.." +
                                                std::to_string(kBindStateKindCount - 1),
                                        code, reason);
            }
            return true;
        }
        case kNvnOpDraw: {
            if (!require_value<Draw>(op, code, reason)) { return false; }
            const Draw& value = std::get<Draw>(op.value);
            if (value.kind <= kDrawKindArraysInstanced) {
                return require_function(functions.draw, "vkCmdDraw", code, reason);
            }
            if (value.kind <= kDrawKindIndexedInstanced) {
                return require_function(functions.draw_indexed, "vkCmdDrawIndexed", code, reason);
            }
            return invalid_op(op.code, "draw kind " + std::to_string(value.kind) + " is outside 0..4",
                                    code, reason);
        }
        case kNvnOpEffectPoint:
            return require_value<EffectPoint>(op, code, reason);
        case kNvnOpBindTargetName:
            return require_value<BindTargetName>(op, code, reason);
        case kNvnOpClearDepthStencil:
            return require_value<ClearDepthStencil>(op, code, reason);
        default:
            code = VkRecordResultCode::UnsupportedOp;
            reason = "unsupported op " + op_label(op.code);
            return false;
    }
}

void store_buffer_binding(BindingTable& table, const BindBuffer& op) {
    BufferBinding entry;
    entry.kind = op.kind;
    entry.stage = op.stage;
    entry.slot = op.slot;
    entry.plural = op.plural;
    entry.addr = op.addr;
    entry.size = op.size;
    entry.buffer = op.buffer;
    entry.generation = op.generation;
    entry.resolved = op.resolved;
    entry.has_native = op.has_native;
    for (BufferBinding& existing : table.extra_buffers) {
        if (existing.kind == entry.kind && existing.stage == entry.stage && existing.slot == entry.slot) {
            existing = entry;
            return;
        }
    }
    table.extra_buffers.push_back(entry);
}

template <typename Binding>
void store_slot(std::vector<Binding>& slots, const Binding& entry) {
    for (Binding& existing : slots) {
        if (existing.stage == entry.stage && existing.slot == entry.slot) {
            existing = entry;
            return;
        }
    }
    slots.push_back(entry);
}

void store_texture_binding(BindingTable& table, const BindTexture& op) {
    TextureBinding entry;
    entry.stage = op.stage;
    entry.slot = op.slot;
    entry.plural = op.plural;
    entry.handle = op.handle;
    entry.texture = op.texture;
    entry.generation = op.generation;
    entry.resolved = op.resolved;
    entry.has_native = op.has_native;
    store_slot(table.textures, entry);
}

bool mark_bind_state_change(VkRecordState& state, uint32_t kind) {
    if (kind <= 6 && kind != 1) {
        state.dirty_mask |= kDirtyFixedState;
        ++state.fixed_state_rev;
    }
    if (kind == 1 || kind == 3 || kind == 9) {
        state.dirty_mask |= kDirtyDynamicState;
        state.dynamic_dirty_mask |= kDynRasterDepth;
        if (kind == 1) { state.dynamic_dirty_mask |= kDynStencil; }
    }
    return kind <= 6 || kind == 9;
}

// A blend bind updates one target. Also retain the last selected target in bind_state
// even when the destination already contains these values.
bool apply_bind_state(VkRecordState& state, uint32_t kind, const BindStateValues& value) {
    auto& pipeline = state.pipeline;
    const auto target = value.target & 7;
    const auto& old = kind == 2 ? pipeline.blend_targets[target] : pipeline.bind_state[kind];
    // Compare the exact float bits, excluding possible alignment padding before sync.
    constexpr auto bytes = offsetof(BindStateValues, condition) + sizeof(value.condition);
    const bool same = pipeline.has_bind_state[kind] && (kind != 2 || pipeline.has_blend_target[target]) &&
                      old.sync == value.sync && !std::memcmp(&old, &value, bytes);
    if (!same || (kind == 2 && pipeline.bind_state[kind].target != value.target)) {
        pipeline.bind_state[kind] = value;
    }
    if (same) { return false; }
    pipeline.has_bind_state[kind] = true;
    if (kind == 2) {
        pipeline.blend_targets[target] = value;
        pipeline.has_blend_target[target] = true;
    }
    return mark_bind_state_change(state, kind);
}

bool apply_attribs(VkRecordState& state, uint32_t count, const void* attribs) {
    auto& layout = state.pipeline.vertex_layout;
    static_assert(std::has_unique_object_representations_v<VertexAttribValue>);
    const auto bytes = count * sizeof(VertexAttribValue);
    if (layout.attrib_count == count && !std::memcmp(layout.attribs, attribs, bytes)) { return false; }
    std::memcpy(layout.attribs, attribs, bytes);
    std::fill(layout.attribs + count, std::end(layout.attribs), VertexAttribValue{});
    layout.attrib_count = count;
    state.dirty_mask |= kDirtyVertexLayout;
    ++state.vertex_layout_rev;
    return true;
}

bool apply_streams(VkRecordState& state, const BindVertexStream& value) {
    auto& layout = state.pipeline.vertex_layout;
    if (layout.stream_count == value.count && !std::memcmp(layout.stride, value.stride, sizeof(value.stride)) &&
        !std::memcmp(layout.divisor, value.divisor, sizeof(value.divisor))) { return false; }
    layout.stream_count = value.count;
    std::memcpy(layout.stride, value.stride, sizeof(value.stride));
    std::memcpy(layout.divisor, value.divisor, sizeof(value.divisor));
    state.dirty_mask |= kDirtyVertexLayout;
    ++state.vertex_layout_rev;
    return true;
}

void emit_barrier(const VkRecordContext& context, const Barrier& barrier) {
    const BarrierMasks masks = map_barrier_bits(barrier.bits);
    VkMemoryBarrier memory{};
    memory.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    memory.srcAccessMask = masks.src_access;
    memory.dstAccessMask = masks.dst_access;
    context.functions.pipeline_barrier(context.command_buffer, masks.src_stage, masks.dst_stage, 0, 1,
                                       &memory, 0, nullptr, 0, nullptr);
}

void emit_viewport(const VkRecordContext& context, uint32_t index, const ViewportState& vp) {
    if (!context.command_buffer || !vp.width || !vp.height) { return; }
    const VkViewport viewport = upper_left_viewport(vp);
    context.functions.set_viewport(context.command_buffer, index, 1, &viewport);
}

void merge_raster(RasterValues& dest, const SetRaster& op) {
    const auto& src = op.values;
    dest.which = op.which;
    switch (op.which) {
        case 0:
            dest.depth_bounds_enabled = src.depth_bounds_enabled;
            dest.min_depth = src.min_depth;
            dest.max_depth = src.max_depth;
            break;
        case 1: dest.discard = src.discard; break;
        case 2:
            dest.polygon_offset_factor = src.polygon_offset_factor;
            dest.polygon_offset_units = src.polygon_offset_units;
            dest.polygon_offset_clamp = src.polygon_offset_clamp;
            break;
        case 3: dest.depth_clamp_near = src.depth_clamp_near; break;
        case 4: dest.line_width = src.line_width; break;
        case 5: dest.point_size = src.point_size; break;
    }
}

template <class T>
void apply_state_value(VkRecordState& state, const T& value, const VkRecordContext* context, bool legacy) {
    if constexpr (std::is_same_v<T, Viewport>) {
        state.dirty_mask |= kDirtyDynamicState;
        state.dynamic_dirty_mask |= kDynViewportScissor;
        ViewportState& vp = state.viewports[value.index];
        vp.x = value.x;
        vp.y = value.y;
        vp.width = value.width;
        vp.height = value.height;
        vp.has_viewport = true;
        if (context) { emit_viewport(*context, value.index, vp); }
    } else if constexpr (std::is_same_v<T, Scissor>) {
        state.dirty_mask |= kDirtyDynamicState;
        state.dynamic_dirty_mask |= kDynViewportScissor;
        auto& scissor = state.scissors[value.index];
        state.has_scissor[value.index] = true;
        scissor.offset = {std::max(0, value.x), std::max(0, value.y)};
        auto extent = [](int32_t origin, int32_t size) {
            return static_cast<uint32_t>(std::max(0, size + std::min(0, origin)));
        };
        scissor.extent = {extent(value.x, value.width), extent(value.y, value.height)};
        if (context) {
            context->functions.set_scissor(context->command_buffer, value.index, 1, &scissor);
        }
    } else if constexpr (std::is_same_v<T, Stencil>) {
        state.dirty_mask |= kDirtyDynamicState;
        state.dynamic_dirty_mask |= kDynStencil;
        const VkStencilFaceFlags face_mask = static_cast<VkStencilFaceFlags>(value.face);
        for (unsigned side = 0; side < 2; ++side) {
            if (face_mask & (1u << side)) { state.stencil[value.which][side] = value.value; }
        }
        if (!context) { return; }
        if (value.which == kStencilWhichReference) {
            context->functions.set_stencil_reference(context->command_buffer, face_mask, value.value);
        } else if (value.which == kStencilWhichCompareMask) {
            context->functions.set_stencil_compare_mask(context->command_buffer, face_mask, value.value);
        } else {
            context->functions.set_stencil_write_mask(context->command_buffer, face_mask, value.value);
        }
    } else if constexpr (std::is_same_v<T, BlendColor>) {
        state.dirty_mask |= kDirtyDynamicState;
        state.dynamic_dirty_mask |= kDynBlendConst;
        auto& constants = state.blend_constants;
        for (uint32_t i = 0; i < kColorComponentCount; ++i) { constants[i] = bits_to_float(value.color[i]); }
        if (context) { context->functions.set_blend_constants(context->command_buffer, constants); }
    } else if constexpr (std::is_same_v<T, AlphaRef>) {
        state.dirty_mask |= kDirtyDynamicState;
        state.pipeline.alpha_ref = bits_to_float(value.bits);
    } else if constexpr (std::is_same_v<T, DepthRange>) {
        state.dirty_mask |= kDirtyDynamicState;
        state.dynamic_dirty_mask |= kDynViewportScissor;
        state.pipeline.depth_range_index = value.index;
        state.pipeline.depth_range_mode = value.depth_mode;
        ViewportState& vp = state.viewports[value.index];
        vp.min_depth = bits_to_float(value.near_bits);
        vp.max_depth = bits_to_float(value.far_bits);
        if (context && vp.has_viewport) { emit_viewport(*context, value.index, vp); }
    } else if constexpr (std::is_same_v<T, SetRaster>) {
        if (value.which == 3) {
            state.dirty_mask |= kDirtyFixedState;
            ++state.fixed_state_rev;
        }
        state.dirty_mask |= kDirtyDynamicState;
        state.dynamic_dirty_mask |= kDynRasterDepth;
        merge_raster(state.pipeline.raster, value);
        if (context && value.which == kRasterWhichDepthBounds) {
            context->functions.set_depth_bounds(context->command_buffer, value.values.min_depth,
                                               value.values.max_depth);
        }
    } else if constexpr (std::is_same_v<T, BindTexture>) {
        state.dirty_mask |= kDirtyDescriptors;
        if (legacy) { store_texture_binding(state.bindings, value); }
        if (value.stage < kMaxProgramStages && value.slot < kMaxBindSlots) {
            auto& slot = state.bindings.cb2_words[value.stage][8 + 2 * value.slot];
            const auto handle = static_cast<uint32_t>(value.handle);
            if (slot != handle) {
                slot = handle;
                ++state.bindings.cb2_rev[value.stage];
            }
        }
    }
}

void apply_state(const VkRecordContext& context, VkRecordState& state, const auto& op, bool legacy) {
    auto apply = [&](const auto& value) {
        apply_state_value(state, value, context.command_buffer ? &context : nullptr, legacy);
    };
    switch (op.code) {
        case kNvnOpSetViewport: return apply(std::get<Viewport>(op.value));
        case kNvnOpSetScissor: return apply(std::get<Scissor>(op.value));
        case kNvnOpSetStencil: return apply(std::get<Stencil>(op.value));
        case kNvnOpSetBlendColor: return apply(std::get<BlendColor>(op.value));
        case kNvnOpSetAlphaRef: return apply(std::get<AlphaRef>(op.value));
        case kNvnOpSetDepthRange: return apply(std::get<DepthRange>(op.value));
        case kNvnOpSetRaster: return apply(std::get<SetRaster>(op.value));
        case kNvnOpBindTexture: return apply(std::get<BindTexture>(op.value));
        default: break;
    }
}

void apply_op(const VkRecordContext& context, VkRecordState& state, const DecodedOp& op, bool legacy) {
    switch (op.code) {
        case kNvnOpBindTexture:
        case kNvnOpSetViewport:
        case kNvnOpSetScissor:
        case kNvnOpSetStencil:
        case kNvnOpSetBlendColor:
        case kNvnOpSetAlphaRef:
        case kNvnOpSetDepthRange:
        case kNvnOpSetRaster:
            apply_state(context, state, op, legacy);
            break;

        case kNvnOpSetTexturePool:
            state.dirty_mask |= kDirtyDescriptors;
            state.bindings.texture_pool = std::get<Pool>(op.value);
            break;
        case kNvnOpSetSamplerPool:
            state.dirty_mask |= kDirtyDescriptors;
            state.bindings.sampler_pool = std::get<Pool>(op.value);
            break;
        case kNvnOpBindImage: {
            state.dirty_mask |= kDirtyDescriptors;
            const auto& value = std::get<BindImage>(op.value);
            for (uint32_t i = 0; i < value.count; ++i) {
                const ImageBinding entry{value.stage, value.first + i, value.plural, value.handle[i]};
                if (legacy) { store_slot(state.bindings.images, entry); }
                auto& mask = entry.slot < 32 ? state.bindings.image_bound_mask[value.stage]
                                              : state.bindings.image_bound_high[value.stage][entry.slot / 32 - 1];
                mask |= 1u << (entry.slot % 32);
                auto& slot = state.bindings.cb2_words[value.stage][72 + 2 * entry.slot];
                const auto handle = static_cast<uint32_t>(entry.handle);
                if (slot != handle) {
                    slot = handle;
                    ++state.bindings.cb2_rev[value.stage];
                }
            }
            break;
        }
        case kNvnOpSetRenderTargets: {
            ++state.fb_rev;
            state.dirty_mask |= kDirtyTargets;
            // An equal-size target swap can add or remove the depth/stencil attachment.
            state.dynamic_dirty_mask |= kDynViewportScissor | kDynStencil | kDynRasterDepth;
            const RenderTargets& value = std::get<RenderTargets>(op.value);
            state.framebuffer.count = value.count;
            for (uint32_t i = 0; i < kMaxRenderTargets; ++i) { state.framebuffer.color[i] = value.color[i]; }
            state.framebuffer.depth = value.depth;
            break;
        }
        case kNvnOpClearColor: {
            if (!context.command_buffer) { break; }
            const ClearColor& value = std::get<ClearColor>(op.value);
            ClearColorIntent intent;
            intent.index = value.index;
            intent.mask = value.mask;
            for (uint32_t i = 0; i < kColorComponentCount; ++i) {
                intent.color[i] = bits_to_float(value.color[i]);
            }
            state.clear_colors.push_back(intent);
            break;
        }
        case kNvnOpBarrier:
            if (context.command_buffer) { emit_barrier(context, std::get<Barrier>(op.value)); }
            break;
        case kNvnOpBindVertexAttrib: {
            const auto& value = std::get<BindVertexAttrib>(op.value);
            apply_attribs(state, value.count, value.attribs);
            break;
        }
        case kNvnOpBindVertexStream:
            apply_streams(state, std::get<BindVertexStream>(op.value));
            break;
        case kNvnOpBindBuffer: {
            const auto& b = std::get<BindBuffer>(op.value);
            apply_buffer(state, b);
            if (legacy) { store_buffer_binding(state.bindings, b); }
            break;
        }
        case kNvnOpBindProgram: {
            const auto& b = std::get<BindProgram>(op.value);
            apply_program(state, {b.program, b.set_ns, b.stage_mask, b.program_mask, b.generation});
            break;
        }
        case kNvnOpBindState: {
            const auto& b = std::get<BindState>(op.value);
            apply_bind_state(state, b.kind, b.values);
            break;
        }
        case kNvnOpDraw: {
            const Draw& value = std::get<Draw>(op.value);
            apply_draw(state, value);
            if (!context.command_buffer || empty_draw(value)) { break; }
            emit_draw(context.functions, context.command_buffer, value);
            break;
        }
        case kNvnOpClearDepthStencil: {
            if (!context.command_buffer) { break; }
            const ClearDepthStencil& value = std::get<ClearDepthStencil>(op.value);
            ClearDepthStencilIntent intent;
            intent.depth = bits_to_float(value.depth_bits);
            intent.depth_enable = value.depth_enable != 0;
            intent.stencil = value.stencil;
            intent.stencil_mask = value.stencil_mask;
            state.clear_depth_stencils.push_back(intent);
            break;
        }
        default: break;
    }
}

} // namespace

VkViewport upper_left_viewport(const ViewportState& vp) {
    return {vp.x, vp.y + vp.height, vp.width, -vp.height, std::clamp(vp.min_depth, 0.0f, 1.0f),
            std::clamp(vp.max_depth, 0.0f, 1.0f)};
}

void BindingTable::set_buffer(uint32_t kind, uint32_t stage, uint32_t slot, uint64_t addr, uint64_t size) {
    auto bind = [&](auto& slots, auto& mask) {
        if (slot >= std::size(slots)) { return; }
        slots[slot] = {addr, size};
        if (size) { mask |= 1u << slot; }
        else { mask &= ~(1u << slot); }
    };
    if (kind == 0 && stage < kMaxProgramStages) { bind(ubo[stage], ubo_mask[stage]); }
    if (kind == 1 && stage < kMaxProgramStages) { bind(ssbo[stage], ssbo_mask[stage]); }
    if (kind == 2) { bind(vb, vb_mask); }
    if (kind == 3 && !stage) { bind(xfb, xfb_mask); }
}

const HotBufferSlot* BindingTable::find_buffer(uint32_t kind, uint32_t stage, uint32_t slot) const {
    if (slot >= 16) { return nullptr; }
    const auto bit = 1u << slot;
    if (kind == 0 && stage < kMaxProgramStages && (ubo_mask[stage] & bit)) { return &ubo[stage][slot]; }
    if (kind == 1 && stage < kMaxProgramStages && (ssbo_mask[stage] & bit)) { return &ssbo[stage][slot]; }
    if (kind == 2 && (vb_mask & bit)) { return &vb[slot]; }
    if (kind == 3 && !stage && slot < kMaxXfbStreams && (xfb_mask & bit)) { return &xfb[slot]; }
    return nullptr;
}

bool BindingTable::image_bound(uint32_t stage, uint32_t slot) const {
    if (stage >= kMaxProgramStages || slot >= kMaxBindSlots) { return false; }
    const auto mask = slot < 32 ? image_bound_mask[stage] : image_bound_high[stage][slot / 32 - 1];
    return (mask >> (slot % 32)) & 1;
}

void apply_buffer(VkRecordState& state, const asagiri_op::BindBuffer& b) {
    const auto previous = state.bindings.vb_mask;
    state.bindings.set_buffer(b.kind, b.stage, b.slot, b.addr, b.size);
    state.dirty_mask |= kDirtyBuffers;
    if (b.kind <= 1) { state.dirty_mask |= kDirtyDescriptors; }
    if (b.kind == 2 && b.slot < asagiri_op::kMaxVertexStreams) { state.vb_dirty_mask |= 1u << b.slot; }
    if (previous != state.bindings.vb_mask) { state.dirty_mask |= kDirtyVertexLayout; }
}

void apply_program(VkRecordState& state, const ProgramBinding& binding) {
    state.dirty_mask |= kDirtyProgram;
    for (uint32_t stage = 0; stage < kMaxProgramStages; ++stage) {
        const auto bit = 1u << stage;
        if (binding.stage_mask & bit) {
            state.bindings.active_program[stage] = binding.program_mask & bit ? binding : ProgramBinding{};
        }
    }
}

bool apply_compact_bind_state(VkRecordState& state, const CompactOp& op, const DecodedStream& stream,
                              bool& fixed_changed, std::string& error) {
    const auto value = op.bind_state(stream);
    if (value.kind >= kBindStateKindCount) {
        error = "op " + op_label(op.code) + ": state kind " + std::to_string(value.kind) + " is not 0.." +
                std::to_string(kBindStateKindCount - 1);
        return false;
    }
    // Each slot holds a single kind for its lifetime. Only the active fields
    // can change, including the selected blend target and exact float bits.
    auto& pipeline = state.pipeline;
    uint32_t target = 0;
    if (value.kind == 2) { std::memcpy(&target, value.data, sizeof(target)); }
    auto& last = pipeline.bind_state[value.kind];
    auto& old = value.kind == 2 ? pipeline.blend_targets[target & 7] : last;
    const bool same = pipeline.has_bind_state[value.kind] &&
                      (value.kind != 2 || pipeline.has_blend_target[target & 7]) &&
                      old.sync == value.sync &&
                      !std::memcmp(reinterpret_cast<const uint8_t*>(&old) + value.offset, value.data, value.size);
    if (!same || (value.kind == 2 && last.target != target)) { value.store(last); }
    if (!same) {
        pipeline.has_bind_state[value.kind] = true;
        if (value.kind == 2) {
            value.store(old);
            pipeline.has_blend_target[target & 7] = true;
        }
    }
    fixed_changed = !same && mark_bind_state_change(state, value.kind);
    return true;
}

bool apply_compact_vertex(VkRecordState& state, const CompactOp& op, const DecodedStream& stream,
                          bool& changed, std::string& error) {
    const auto* src = reinterpret_cast<const uint8_t*>(stream.arena.data() + op.arena.word);
    const bool attrib = op.code == kNvnOpBindVertexAttrib;
    const auto limit = attrib ? kMaxVertexAttribs : kMaxVertexStreams;
    uint32_t count;
    std::memcpy(&count, src, sizeof(count));
    if (count > limit) {
        error = "op " + op_label(op.code) + (attrib ? ": vertex attrib count " : ": vertex stream count ") +
                std::to_string(count) + " is greater than " + std::to_string(limit);
        return false;
    }
    if (attrib) {
        changed = apply_attribs(state, count, src + offsetof(BindVertexAttrib, attribs));
    } else {
        BindVertexStream value;
        std::memcpy(&value, src, sizeof(value));
        changed = apply_streams(state, value);
    }
    return true;
}

bool validate_barrier(const VkCommandFns& functions, std::string& error) {
    if (functions.pipeline_barrier) { return true; }
    error = op_label(kNvnOpBarrier) + ": vkCmdPipelineBarrier is NULL";
    return false;
}

bool record_barrier(const VkRecordContext& context, const Barrier& barrier, std::string& error) {
    if (!context.command_buffer) {
        error = "record_command_list: command buffer is VK_NULL_HANDLE";
        return false;
    }
    if (!context.functions.pipeline_barrier) {
        error = "record_command_list: op index 0: vkCmdPipelineBarrier is NULL";
        return false;
    }
    emit_barrier(context, barrier);
    return true;
}

void update_queue_state(VkRecordState& state, const asagiri_op::DecodedOp& op) {
    apply_op({}, state, op, false);
}

template <class T>
static const char* invalid_extent(const T& v) {
    if constexpr (std::is_same_v<T, Viewport>) {
        if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.width) ||
            !std::isfinite(v.height) || v.width < 0.0f || !std::isfinite(v.y + v.height)) {
            return "invalid viewport extent or origin";
        }
    } else if constexpr (std::is_same_v<T, Scissor>) {
        if (v.index >= kMaxViewports || v.x > INT32_MAX - v.width || v.y > INT32_MAX - v.height) {
            return "invalid scissor index or rectangle";
        }
    } else if constexpr (std::is_same_v<T, DepthRange>) {
        if (!valid_depth(bits_to_float(v.near_bits)) || !valid_depth(bits_to_float(v.far_bits))) {
            return "viewport depth outside [0, 1]";
        }
    } else if constexpr (std::is_same_v<T, SetRaster>) {
        const auto& b = v.values;
        if (v.which == kRasterWhichDepthBounds &&
            (!valid_depth(b.min_depth) || !valid_depth(b.max_depth) || b.min_depth > b.max_depth)) {
            return "invalid raster depth bounds";
        }
    }
    return nullptr;
}

static VkRecordResult validate_extents(const auto& op) {
    const char* reason = nullptr;
    switch (op.code) {
        case kNvnOpSetViewport: reason = invalid_extent(std::get<Viewport>(op.value)); break;
        case kNvnOpSetScissor: reason = invalid_extent(std::get<Scissor>(op.value)); break;
        case kNvnOpSetDepthRange: reason = invalid_extent(std::get<DepthRange>(op.value)); break;
        case kNvnOpSetRaster: reason = invalid_extent(std::get<SetRaster>(op.value)); break;
        default: break;
    }
    if (reason) { return {VkRecordResultCode::InvalidArgument, op_label(op.code) + ": " + reason}; }
    return {};
}

static bool update_inline(const InlineUpdate& update, uint32_t opcode, const auto& value) {
    if (update.validate) {
        VkRecordResultCode code = VkRecordResultCode::Ok;
        if (!validate_state_value(*update.validate, opcode, value, code, update.error)) {
            if (code == VkRecordResultCode::MissingFunction) {
                update.error = op_label(opcode) + ": " + update.error;
            }
            return false;
        }
        if (const char* reason = invalid_extent(value)) {
            update.error = op_label(opcode) + ": " + reason;
            return false;
        }
    }
    apply_state_value(update.state, value, nullptr, false);
    return true;
}

bool InlineUpdate::apply(const Viewport& value) const {
    return update_inline(*this, kNvnOpSetViewport, value);
}

bool InlineUpdate::apply(const Scissor& value) const {
    return update_inline(*this, kNvnOpSetScissor, value);
}

bool InlineUpdate::apply(const Stencil& value) const {
    return update_inline(*this, kNvnOpSetStencil, value);
}

bool InlineUpdate::apply(const BlendColor& value) const {
    return update_inline(*this, kNvnOpSetBlendColor, value);
}

bool InlineUpdate::apply(const AlphaRef& value) const {
    return update_inline(*this, kNvnOpSetAlphaRef, value);
}

bool InlineUpdate::apply(const DepthRange& value) const {
    return update_inline(*this, kNvnOpSetDepthRange, value);
}

bool InlineUpdate::apply(const SetRaster& value) const {
    return update_inline(*this, kNvnOpSetRaster, value);
}

bool InlineUpdate::apply(const BindTexture& value) const {
    return update_inline(*this, kNvnOpBindTexture, value);
}

bool InlineStateOp::decode(const CompactOp& compact) {
    if (compact.flags) { return false; }
    code = compact.code;
    auto unpack = [&](auto& v) {
        static_assert(sizeof(v) <= sizeof(compact.data));
        std::memcpy(&v, compact.data, sizeof(v));
        return true;
    };
    switch (code) {
        case kNvnOpBindTexture: return unpack(value.emplace<BindTexture>());
        case kNvnOpSetViewport: return unpack(value.emplace<Viewport>());
        case kNvnOpSetScissor: return unpack(value.emplace<Scissor>());
        case kNvnOpSetStencil: return unpack(value.emplace<Stencil>());
        case kNvnOpSetBlendColor: return unpack(value.emplace<BlendColor>());
        case kNvnOpSetAlphaRef: return unpack(value.emplace<AlphaRef>());
        case kNvnOpSetDepthRange: return unpack(value.emplace<DepthRange>());
        case kNvnOpSetRaster: value = compact.raster(); return true;
        default: return false;
    }
}

VkRecordResult validate_inline(const VkCommandFns& functions, const InlineStateOp& op) {
    VkRecordResult result;
    if (!validate_state(functions, op, result.code, result.error)) {
        if (result.code == VkRecordResultCode::MissingFunction) {
            result.error = op_label(op.code) + ": " + result.error;
        }
        return result;
    }
    return validate_extents(op);
}

void apply_inline(VkRecordState& state, const InlineStateOp& op) {
    apply_state({}, state, op, false);
}

VkRecordResult validate_submission_op(const VkCommandFns& functions, const asagiri_op::DecodedOp& op) {
    // Tests exercise draws and collect clear intents. Submission requires actual attachments and pipelines.
    if (op.code == kNvnOpDraw || op.code == kNvnOpClearColor || op.code == kNvnOpClearDepthStencil) {
        return {VkRecordResultCode::UnsupportedOp, "unsupported op " + op_label(op.code)};
    }
    VkRecordResult result;
    if (!validate_op(functions, op, result.code, result.error)) {
        if (result.code == VkRecordResultCode::MissingFunction) {
            result.error = op_label(op.code) + ": " + result.error;
        }
        return result;
    }
    return validate_extents(op);
}

VkRecordResult record_command_list(const VkRecordContext& context, VkRecordState& state,
                                   const asagiri_op::DecodedOp* ops, size_t op_count, bool legacy) {
    if (context.command_buffer == VK_NULL_HANDLE) {
        return refuse(context, VkRecordResultCode::InvalidArgument, "command buffer is VK_NULL_HANDLE");
    }
    if (ops == nullptr && op_count != 0) {
        return refuse(context, VkRecordResultCode::InvalidArgument,
                      "ops is NULL with op_count " + std::to_string(op_count));
    }
    for (size_t i = 0; i < op_count; ++i) {
        VkRecordResultCode code = VkRecordResultCode::Ok;
        std::string reason;
        if (!validate_op(context.functions, ops[i], code, reason)) {
            return refuse(context, code, "op index " + std::to_string(i) + ": " + reason);
        }
    }
    try {
        for (size_t i = 0; i < op_count; ++i) { apply_op(context, state, ops[i], legacy); }
    } catch (const std::bad_alloc&) {
        return refuse(context, VkRecordResultCode::OutOfMemory, "out of memory");
    }
    return {};
}

} // namespace asagiri_vk
