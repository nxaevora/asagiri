// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#pragma once

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif

#include "host_buffer.h"
#include "op_decode.h"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace asagiri_vk {

inline constexpr uint32_t kBindStateKindCount = 11;
inline constexpr uint32_t kColorComponentCount = 4;
inline constexpr uint32_t kMaxViewports = 16;
inline constexpr uint32_t kMaxRasterWhich = 5;
inline constexpr uint32_t kRasterWhichDepthBounds = 0;
inline constexpr uint32_t kStencilWhichReference = 0;
inline constexpr uint32_t kStencilWhichCompareMask = 1;
inline constexpr uint32_t kStencilWhichWriteMask = 2;
inline constexpr uint32_t kStencilFaceFront = 1;
inline constexpr uint32_t kStencilFaceBack = 2;
inline constexpr uint32_t kStencilFaceBoth = kStencilFaceFront | kStencilFaceBack;
inline constexpr uint32_t kDrawKindArrays = 0;
inline constexpr uint32_t kDrawKindArraysInstanced = 1;
inline constexpr uint32_t kDrawKindIndexed = 2;
inline constexpr uint32_t kDrawKindBaseVertex = 3;
inline constexpr uint32_t kDrawKindIndexedInstanced = 4;
inline constexpr uint32_t kDirtyProgram = 1u << 0;
inline constexpr uint32_t kDirtyTargets = 1u << 1;
inline constexpr uint32_t kDirtyVertexLayout = 1u << 2;
inline constexpr uint32_t kDirtyFixedState = 1u << 3;
inline constexpr uint32_t kDirtyDynamicState = 1u << 4;
inline constexpr uint32_t kDirtyBuffers = 1u << 5;
inline constexpr uint32_t kDirtyDescriptors = 1u << 6;
inline constexpr uint32_t kDirtyAll = kDirtyProgram | kDirtyTargets | kDirtyVertexLayout | kDirtyFixedState |
                                      kDirtyDynamicState | kDirtyBuffers | kDirtyDescriptors;

inline constexpr uint8_t kDynViewportScissor = 1u << 0;
inline constexpr uint8_t kDynBlendConst = 1u << 1;
inline constexpr uint8_t kDynStencil = 1u << 2;
inline constexpr uint8_t kDynRasterDepth = 1u << 3;
inline constexpr uint8_t kDynAll = kDynViewportScissor | kDynBlendConst | kDynStencil | kDynRasterDepth;
inline constexpr uint32_t kAllVertexSlots = 0x1ffffu;

inline bool instanced(const asagiri_op::Draw& d) {
    return d.kind == kDrawKindArraysInstanced || d.kind == kDrawKindIndexedInstanced;
}

inline bool empty_draw(const asagiri_op::Draw& d) { return !d.count || !d.instances; }

// Vertex input state for pipeline creation (decode-once pipeline cache task).
struct VertexLayoutKey {
    uint32_t stream_count = 0;
    uint32_t stride[asagiri_op::kMaxVertexStreams] = {};
    uint32_t divisor[asagiri_op::kMaxVertexStreams] = {};
    uint32_t attrib_count = 0;
    asagiri_op::VertexAttribValue attribs[asagiri_op::kMaxVertexAttribs] = {};
};

// State that needs a pipeline. No Vulkan pipeline is created in this task.
struct PipelineKey {
    asagiri_op::RasterValues raster;
    float alpha_ref = 0.0f;
    uint32_t depth_range_index = 0;
    uint32_t depth_range_mode = 0;
    uint32_t draw_mode = 0;
    uint32_t index_type = 0;
    VertexLayoutKey vertex_layout;
    asagiri_op::BindStateValues bind_state[kBindStateKindCount] = {};
    bool has_bind_state[kBindStateKindCount] = {};
    asagiri_op::BindStateValues blend_targets[8] = {};
    bool has_blend_target[8] = {};
};

// Render target views for framebuffer creation (render pass task).
struct FramebufferKey {
    uint32_t count = 0;
    asagiri_op::Target color[asagiri_op::kMaxRenderTargets] = {};
    asagiri_op::Target depth;
};

inline bool same_framebuffer(const FramebufferKey& a, const auto& b) {
    auto same = [](const asagiri_op::Target& a, const asagiri_op::Target& b) {
        return a.texture == b.texture && a.generation == b.generation && a.has_view == b.has_view &&
               (!a.has_view || !std::memcmp(&a.view, &b.view, sizeof(a.view)));
    };
    return a.count == b.count && same(a.depth, b.depth) &&
           std::equal(a.color, a.color + a.count, b.color, same);
}

struct BufferBinding {
    uint32_t kind = 0;
    uint32_t stage = 0;
    uint32_t slot = 0;
    uint32_t plural = 0;
    uint64_t addr = 0;
    uint64_t size = 0;
    uint64_t buffer = 0;
    uint32_t generation = 0;
    uint32_t resolved = 0;
    bool has_native = false;
    const uint8_t* host_data = nullptr;
    uint64_t host_size = 0;
    bool operator==(const BufferBinding&) const = default;
};

struct TextureBinding {
    uint32_t stage = 0;
    uint32_t slot = 0;
    uint32_t plural = 0;
    uint64_t handle = 0;
    uint64_t texture = 0;
    uint32_t generation = 0;
    uint32_t resolved = 0;
    bool has_native = false;
    bool operator==(const TextureBinding&) const = default;
};

struct ImageBinding {
    uint32_t stage = 0;
    uint32_t slot = 0;
    uint32_t plural = 0;
    uint64_t handle = 0;
    bool operator==(const ImageBinding&) const = default;
};

using asagiri_op::ProgramBinding;

struct HotBufferSlot {
    uint64_t addr = 0;
    uint64_t size = 0;
    bool operator==(const HotBufferSlot&) const = default;
};

// Only the legacy recorder retains native texture metadata. Copying a
// submission snapshot must not copy 192 unused texture entries.
struct TextureSlots {
    uint32_t tex_mask[asagiri_op::kMaxProgramStages]{};
    TextureBinding tex_fast[asagiri_op::kMaxProgramStages][32];

    TextureSlots() = default;
    TextureSlots(const TextureSlots& other) noexcept { *this = other; }
    TextureSlots& operator=(const TextureSlots& other) noexcept {
        for (unsigned s = 0; s < std::size(tex_mask); ++s) {
            tex_mask[s] = other.tex_mask[s];
            for (auto bits = tex_mask[s]; bits; bits &= bits - 1) {
                const auto i = std::countr_zero(bits);
                tex_fast[s][i] = other.tex_fast[s][i];
            }
        }
        return *this;
    }
    bool operator==(const TextureSlots& other) const {
        for (unsigned s = 0; s < std::size(tex_mask); ++s) {
            if (tex_mask[s] != other.tex_mask[s]) { return false; }
            for (auto bits = tex_mask[s]; bits; bits &= bits - 1) {
                const auto i = std::countr_zero(bits);
                if (tex_fast[s][i] != other.tex_fast[s][i]) { return false; }
            }
        }
        return true;
    }
};

struct BindingTable : TextureSlots {
    asagiri_op::Pool texture_pool;
    asagiri_op::Pool sampler_pool;
    HotBufferSlot ubo[asagiri_op::kMaxProgramStages][16]{};
    HotBufferSlot ssbo[asagiri_op::kMaxProgramStages][16]{};
    HotBufferSlot vb[asagiri_op::kMaxVertexStreams]{};
    HotBufferSlot xfb[asagiri_op::kMaxXfbStreams]{};
    uint16_t ubo_mask[asagiri_op::kMaxProgramStages]{};
    uint16_t ssbo_mask[asagiri_op::kMaxProgramStages]{};
    uint16_t vb_mask = 0;
    uint8_t xfb_mask = 0;
    uint32_t image_bound_mask[asagiri_op::kMaxProgramStages]{};
    uint32_t image_bound_high[asagiri_op::kMaxProgramStages][3]{};
    ProgramBinding active_program[asagiri_op::kMaxProgramStages] = {};
    uint32_t ubo_rev[asagiri_op::kMaxProgramStages]{}, pool_rev = 0;
    uint32_t cb2_rev[asagiri_op::kMaxProgramStages]{};
    uint32_t cb2_words[asagiri_op::kMaxProgramStages][512] = {};

    // UBO and SSBO binds share the same 16-slot layout. A single comparison
    // covers both slot data and mask, including explicitly unbound slots.
    bool set_descriptor_buffer(uint32_t kind, uint32_t stage, uint32_t slot, uint64_t addr, uint64_t size) {
        if (stage >= asagiri_op::kMaxProgramStages || slot >= std::size(ubo[stage])) { return false; }
        auto& dst = kind ? ssbo[stage][slot] : ubo[stage][slot];
        auto& mask = kind ? ssbo_mask[stage] : ubo_mask[stage];
        const auto bit = 1u << slot;
        if (dst.addr == addr && dst.size == size && bool(mask & bit) == bool(size)) { return false; }
        dst = {addr, size};
        if (size) { mask |= bit; }
        else { mask &= ~bit; }
        if (!kind) { ++ubo_rev[stage]; }
        return true;
    }
    void set_buffer(uint32_t kind, uint32_t stage, uint32_t slot, uint64_t addr, uint64_t size) {
        if (kind <= 1) {
            set_descriptor_buffer(kind, stage, slot, addr, size);
            return;
        }
        auto bind = [&](auto& slots, auto& mask) {
            if (slot >= std::size(slots)) { return; }
            slots[slot] = {addr, size};
            if (size) { mask |= 1u << slot; }
            else { mask &= ~(1u << slot); }
        };
        if (kind == 2) { bind(vb, vb_mask); }
        if (kind == 3 && !stage) { bind(xfb, xfb_mask); }
    }
    void set_buffer(const BufferBinding& b) { set_buffer(b.kind, b.stage, b.slot, b.addr, b.size); }
    const HotBufferSlot* find_buffer(uint32_t kind, uint32_t stage, uint32_t slot) const;
    const TextureBinding* find_texture(uint32_t stage, uint32_t slot) const;
    bool image_bound(uint32_t stage, uint32_t slot) const;
    bool operator==(const BindingTable&) const = default;
    void clear();

    // Only the legacy list recorder retains the original native binding metadata.
    std::vector<BufferBinding> extra_buffers;
    std::vector<TextureBinding> extra_textures;
    std::vector<ImageBinding> images;
};

struct ClearColorIntent {
    uint32_t index = 0;
    uint32_t mask = 0;
    float color[kColorComponentCount] = {};
};

struct ClearDepthStencilIntent {
    float depth = 0.0f;
    bool depth_enable = false;
    uint32_t stencil = 0;
    uint32_t stencil_mask = 0;
};

// NVN can set the depth range before it supplies the viewport rectangle.
struct ViewportState {
    bool has_viewport = false;
    float x = 0.0f;
    float y = 0.0f;
    float width = 0.0f;
    float height = 0.0f;
    float min_depth = 0.0f;
    float max_depth = 1.0f;
};

// Host-owned recording state. The recorder never writes to game memory.
struct VkRecordState {
    uint64_t state_epoch = 0;
    uint64_t fixed_state_rev = 1;
    uint64_t vertex_layout_rev = 1;
    uint64_t fb_rev = 1;
    uint32_t dirty_mask = kDirtyAll;
    uint32_t vb_dirty_mask = kAllVertexSlots;
    uint8_t dynamic_dirty_mask = kDynAll;
    bool has_framebuffer = false;
    PipelineKey pipeline;
    FramebufferKey framebuffer;
    BindingTable bindings;
    ViewportState viewports[kMaxViewports];
    VkRect2D scissors[kMaxViewports] = {};
    bool has_scissor[kMaxViewports] = {};
    float blend_constants[4] = {};
    uint32_t stencil[3][2] = {{0, 0}, {0xff, 0xff}, {0xff, 0xff}};
    std::vector<ClearColorIntent> clear_colors;
    std::vector<ClearDepthStencilIntent> clear_depth_stencils;
};

// Preflight and recording share the same logical state transitions.
template<class Binding = asagiri_op::BindBuffer>
inline void apply_buffer(VkRecordState& state, const Binding& b) {
    const auto previous = state.bindings.vb_mask;
    state.bindings.set_buffer(b.kind, b.stage, b.slot, b.addr, b.size);
    state.dirty_mask |= kDirtyBuffers;
    if (b.kind <= 1) { state.dirty_mask |= kDirtyDescriptors; }
    if (b.kind == 2 && b.slot < asagiri_op::kMaxVertexStreams) { state.vb_dirty_mask |= 1u << b.slot; }
    if (previous != state.bindings.vb_mask) { state.dirty_mask |= kDirtyVertexLayout; }
}
void apply_program(VkRecordState&, const ProgramBinding&);
bool invalid_bind_state(uint32_t kind, std::string& error);

inline bool mark_bind_state_change(VkRecordState& state, uint32_t kind) {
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

inline bool apply_bind_state(VkRecordState& state, const asagiri_op::BindStateFields& value) {
    // Each slot holds a single kind for its lifetime. Only the active fields
    // can change, including the selected blend target and exact float bits.
    auto& pipeline = state.pipeline;
    uint32_t target = 0;
    if (value.kind == 2) { std::memcpy(&target, value.data, sizeof(target)); }
    auto& last = pipeline.bind_state[value.kind];
    auto& old = value.kind == 2 ? pipeline.blend_targets[target & 7] : last;
    const bool same = pipeline.has_bind_state[value.kind] &&
                      (value.kind != 2 || pipeline.has_blend_target[target & 7]) &&
                      (value.kind != asagiri_op::kStateRenderEnable || old.sync == value.sync) &&
                      !std::memcmp(reinterpret_cast<const uint8_t*>(&old) + value.offset, value.data, value.size);
    if (!same || (value.kind == 2 && last.target != target)) { value.store(last); }
    if (!same) {
        pipeline.has_bind_state[value.kind] = true;
        if (value.kind == 2) {
            value.store(old);
            pipeline.has_blend_target[target & 7] = true;
        }
        mark_bind_state_change(state, value.kind);
    }
    return !same;
}

inline bool apply_compact_bind_state(VkRecordState& state, const asagiri_op::BindStateFields& value,
                                     bool& changed, std::string& error) {
    if (value.kind >= kBindStateKindCount) { return invalid_bind_state(value.kind, error); }
    changed = apply_bind_state(state, value);
    return true;
}

inline bool apply_compact_bind_state(VkRecordState& state, const asagiri_op::CompactOp& op,
                                     const asagiri_op::DecodedStream& stream, bool& changed, std::string& error) {
    return apply_compact_bind_state(state, op.bind_state(stream), changed, error);
}

bool apply_compact_vertex(VkRecordState&, const asagiri_op::CompactOp&, const asagiri_op::DecodedStream&,
                          bool& changed, std::string& error);
inline void apply_draw(VkRecordState& state, const asagiri_op::Draw& draw) {
    state.pipeline.draw_mode = draw.mode;
    state.pipeline.index_type = draw.type;
}
void update_queue_state(VkRecordState& state, const asagiri_op::DecodedOp& op);
VkViewport upper_left_viewport(const ViewportState& vp);

struct VkCommandFns {
    PFN_vkCmdSetViewport set_viewport = nullptr;
    PFN_vkCmdSetScissor set_scissor = nullptr;
    PFN_vkCmdSetBlendConstants set_blend_constants = nullptr;
    PFN_vkCmdSetDepthBounds set_depth_bounds = nullptr;
    PFN_vkCmdSetStencilReference set_stencil_reference = nullptr;
    PFN_vkCmdSetStencilCompareMask set_stencil_compare_mask = nullptr;
    PFN_vkCmdSetStencilWriteMask set_stencil_write_mask = nullptr;
    PFN_vkCmdDraw draw = nullptr;
    PFN_vkCmdDrawIndexed draw_indexed = nullptr;
    PFN_vkCmdPipelineBarrier pipeline_barrier = nullptr;
    PFN_vkCmdCopyBuffer copy_buffer = nullptr;
    PFN_vkCmdFillBuffer fill_buffer = nullptr;
    PFN_vkCmdUpdateBuffer update_buffer = nullptr;
    PFN_vkCmdBindVertexBuffers bind_vertex_buffers = nullptr;
    PFN_vkCmdBindIndexBuffer bind_index_buffer = nullptr;
    PFN_vkCmdCopyBufferToImage copy_buffer_to_image = nullptr;
    PFN_vkCmdCopyImageToBuffer copy_image_to_buffer = nullptr;
    PFN_vkCmdCopyImage copy_image = nullptr;
    PFN_vkCmdBlitImage blit_image = nullptr;
    PFN_vkCmdResolveImage resolve_image = nullptr;
    PFN_vkCmdClearColorImage clear_color_image = nullptr;
    PFN_vkCmdClearDepthStencilImage clear_depth_stencil_image = nullptr;
    PFN_vkCmdClearAttachments clear_attachments = nullptr;
    PFN_vkCmdBeginRendering begin_rendering = nullptr;
    PFN_vkCmdEndRendering end_rendering = nullptr;
};

using VkRecordLogFn = void (*)(void* user_data, const char* message);

inline void emit_draw(const VkCommandFns& fns, VkCommandBuffer cb, const asagiri_op::Draw& d) {
    const auto count = instanced(d) ? d.instances : 1u;
    const auto base = instanced(d) ? d.base_instance : 0u;
    if (d.kind <= kDrawKindArraysInstanced) {
        fns.draw(cb, d.count, count, d.first, base);
    } else {
        const auto vertex = d.kind == kDrawKindIndexed ? 0 : static_cast<int32_t>(d.base_vertex);
        fns.draw_indexed(cb, d.count, count, 0, vertex, base);
    }
}

struct VkRecordContext {
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    VkCommandFns functions;
    VkRecordLogFn log = nullptr;
    void* log_user_data = nullptr;
    const std::vector<HostBufferOverride>* host_overrides = nullptr;
};

enum class VkRecordResultCode : uint32_t {
    Ok = 0,
    InvalidArgument = 1,
    UnsupportedOp = 2,
    MissingFunction = 3,
    OutOfMemory = 4
};

struct VkRecordResult {
    VkRecordResultCode code = VkRecordResultCode::Ok;
    std::string error;
};

inline bool valid_stencil_face(uint32_t face) {
    return face == kStencilFaceFront || face == kStencilFaceBack || face == kStencilFaceBoth;
}

inline bool valid_depth(float depth) { return depth >= 0.0f && depth <= 1.0f; }

template <class T>
inline const char* invalid_extent(const T& v) {
    using namespace asagiri_op;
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
        if (!valid_depth(std::bit_cast<float>(v.near_bits)) || !valid_depth(std::bit_cast<float>(v.far_bits))) {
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

inline void merge_raster(asagiri_op::RasterValues& dest, const asagiri_op::SetRaster& op) {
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
inline void apply_state_value(VkRecordState& state, const T& value) {
    using namespace asagiri_op;
    if constexpr (std::is_same_v<T, Viewport>) {
        state.dirty_mask |= kDirtyDynamicState;
        state.dynamic_dirty_mask |= kDynViewportScissor;
        ViewportState& vp = state.viewports[value.index];
        vp.x = value.x;
        vp.y = value.y;
        vp.width = value.width;
        vp.height = value.height;
        vp.has_viewport = true;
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
    } else if constexpr (std::is_same_v<T, Stencil>) {
        state.dirty_mask |= kDirtyDynamicState;
        state.dynamic_dirty_mask |= kDynStencil;
        const VkStencilFaceFlags face_mask = static_cast<VkStencilFaceFlags>(value.face);
        for (unsigned side = 0; side < 2; ++side) {
            if (face_mask & (1u << side)) { state.stencil[value.which][side] = value.value; }
        }
    } else if constexpr (std::is_same_v<T, BlendColor>) {
        state.dirty_mask |= kDirtyDynamicState;
        state.dynamic_dirty_mask |= kDynBlendConst;
        auto& constants = state.blend_constants;
        for (uint32_t i = 0; i < kColorComponentCount; ++i) { constants[i] = std::bit_cast<float>(value.color[i]); }
    } else if constexpr (std::is_same_v<T, AlphaRef>) {
        state.dirty_mask |= kDirtyDynamicState;
        state.pipeline.alpha_ref = std::bit_cast<float>(value.bits);
    } else if constexpr (std::is_same_v<T, DepthRange>) {
        state.dirty_mask |= kDirtyDynamicState;
        state.dynamic_dirty_mask |= kDynViewportScissor;
        state.pipeline.depth_range_index = value.index;
        state.pipeline.depth_range_mode = value.depth_mode;
        ViewportState& vp = state.viewports[value.index];
        vp.min_depth = std::bit_cast<float>(value.near_bits);
        vp.max_depth = std::bit_cast<float>(value.far_bits);
    } else if constexpr (std::is_same_v<T, SetRaster>) {
        if (value.which == 3) {
            state.dirty_mask |= kDirtyFixedState;
            ++state.fixed_state_rev;
        }
        state.dirty_mask |= kDirtyDynamicState;
        state.dynamic_dirty_mask |= kDynRasterDepth;
        merge_raster(state.pipeline.raster, value);
    } else if constexpr (std::is_same_v<T, BindTexture>) {
        state.dirty_mask |= kDirtyDescriptors;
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

// Checks the submission path without emitting commands or changing recording state.
struct InlineStateOp {
    uint32_t code;
    std::variant<asagiri_op::BindTexture, asagiri_op::Viewport, asagiri_op::Scissor, asagiri_op::Stencil,
                 asagiri_op::BlendColor, asagiri_op::AlphaRef, asagiri_op::DepthRange, asagiri_op::SetRaster> value;
    bool decode(const asagiri_op::CompactOp& compact);
};

// Private replay passes nullptr for validate. The submitter takes the same
// fast path on valid values and formats diagnostics only on failure.
struct InlineUpdate {
    VkRecordState& state;
    const VkCommandFns* validate;
    std::string& error;

    template<class T>
    bool apply(const T& value) const {
        using namespace asagiri_op;
        if (validate) {
            const auto& f = *validate;
            if constexpr (std::is_same_v<T, Viewport> || std::is_same_v<T, DepthRange>) {
                if (value.index >= kMaxViewports || !f.set_viewport || invalid_extent(value)) {
                    constexpr auto code = std::is_same_v<T, Viewport> ? kNvnOpSetViewport : kNvnOpSetDepthRange;
                    return reject({code, value});
                }
            } else if constexpr (std::is_same_v<T, Scissor>) {
                if (value.width < 0 || value.height < 0 || !f.set_scissor || invalid_extent(value)) {
                    return reject({kNvnOpSetScissor, value});
                }
            } else if constexpr (std::is_same_v<T, Stencil>) {
                const auto set = value.which == kStencilWhichReference ? f.set_stencil_reference :
                                 value.which == kStencilWhichCompareMask ? f.set_stencil_compare_mask :
                                 f.set_stencil_write_mask;
                if (value.which > kStencilWhichWriteMask || !valid_stencil_face(value.face) || !set) {
                    return reject({kNvnOpSetStencil, value});
                }
            } else if constexpr (std::is_same_v<T, BlendColor>) {
                if (!f.set_blend_constants) { return reject({kNvnOpSetBlendColor, value}); }
            } else if constexpr (std::is_same_v<T, SetRaster>) {
                if (value.which > kMaxRasterWhich || (value.which == kRasterWhichDepthBounds && !f.set_depth_bounds) ||
                    invalid_extent(value)) { return reject({kNvnOpSetRaster, value}); }
            } else {
                static_assert(std::is_same_v<T, AlphaRef> || std::is_same_v<T, BindTexture>);
            }
        }
        apply_state_value(state, value);
        return true;
    }

    bool reject(const InlineStateOp& op) const;
};

bool validate_barrier(const VkCommandFns&, std::string& error);
bool record_barrier(const VkRecordContext&, const asagiri_op::Barrier&, std::string& error);
VkRecordResult validate_inline(const VkCommandFns&, const InlineStateOp&);
void apply_inline(VkRecordState&, const InlineStateOp&);
VkRecordResult validate_submission_op(const VkCommandFns& functions, const asagiri_op::DecodedOp& op);

// Records decoded ops into context.command_buffer. On error, logs one line and leaves state and the command buffer
// unchanged (the whole list is validated before any op is applied).
VkRecordResult record_command_list(const VkRecordContext& context, VkRecordState& state,
                                   const asagiri_op::DecodedOp* ops, size_t op_count, bool legacy = true);

} // namespace asagiri_vk
