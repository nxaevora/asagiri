// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#pragma once

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif

#include "op_decode.h"

#include <vulkan/vulkan.h>

#include <cstddef>
#include <cstdint>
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
};

struct ImageBinding {
    uint32_t stage = 0;
    uint32_t slot = 0;
    uint32_t plural = 0;
    uint64_t handle = 0;
};

using asagiri_op::ProgramBinding;

struct HotBufferSlot {
    uint64_t addr = 0;
    uint64_t size = 0;
};

struct BindingTable {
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
    uint32_t cb2_rev[asagiri_op::kMaxProgramStages]{};
    uint32_t cb2_words[asagiri_op::kMaxProgramStages][512] = {};

    void set_buffer(uint32_t kind, uint32_t stage, uint32_t slot, uint64_t addr, uint64_t size);
    void set_buffer(const BufferBinding& b) { set_buffer(b.kind, b.stage, b.slot, b.addr, b.size); }
    const HotBufferSlot* find_buffer(uint32_t kind, uint32_t stage, uint32_t slot) const;
    bool image_bound(uint32_t stage, uint32_t slot) const;

    // Only the legacy list recorder retains the original native binding metadata.
    std::vector<BufferBinding> extra_buffers;
    std::vector<TextureBinding> textures;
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
void apply_buffer(VkRecordState&, const asagiri_op::BindBuffer&);
void apply_program(VkRecordState&, const ProgramBinding&);
bool apply_compact_bind_state(VkRecordState&, const asagiri_op::CompactOp&, const asagiri_op::DecodedStream&,
                              bool& fixed_changed, std::string& error);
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

// Submission checks and applies one concrete value. Private replay receives
// only validated ops, so it passes nullptr for validate.
struct InlineUpdate {
    VkRecordState& state;
    const VkCommandFns* validate;
    std::string& error;

    bool apply(const asagiri_op::Viewport&) const;
    bool apply(const asagiri_op::Scissor&) const;
    bool apply(const asagiri_op::Stencil&) const;
    bool apply(const asagiri_op::BlendColor&) const;
    bool apply(const asagiri_op::AlphaRef&) const;
    bool apply(const asagiri_op::DepthRange&) const;
    bool apply(const asagiri_op::SetRaster&) const;
    bool apply(const asagiri_op::BindTexture&) const;
};

// Checks the submission path without emitting commands or changing recording state.
struct InlineStateOp {
    uint32_t code;
    std::variant<asagiri_op::BindTexture, asagiri_op::Viewport, asagiri_op::Scissor, asagiri_op::Stencil,
                 asagiri_op::BlendColor, asagiri_op::AlphaRef, asagiri_op::DepthRange, asagiri_op::SetRaster> value;
    bool decode(const asagiri_op::CompactOp& compact);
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
