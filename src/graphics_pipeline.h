// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#pragma once

#include "shader_cache.h"
#include "vertex_format.h"

namespace asagiri_vk {

struct RenderAttachment {
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkExtent2D extent{};
    uint32_t layers = 1;
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
    bool defined = true;
};

struct RenderTargets {
    uint32_t color_count = 0;
    RenderAttachment color[8];
    RenderAttachment depth;
    bool depth_read_only = false;
    uint8_t color_general_mask = 0;
};

struct Formats {
    uint32_t count = 0;
    VkFormat color[8]{};
    VkFormat depth = VK_FORMAT_UNDEFINED;
    VkFormat stencil = VK_FORMAT_UNDEFINED;
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
    auto operator<=>(const Formats&) const = default;
};

struct Area {
    VkExtent2D extent{1, 1};
    uint32_t layers = 1;
};

// Immutable while attachment views and dimensions are unchanged. Per-draw
// depth read-only and color layout flags remain in RenderTargets.
struct TargetDescription {
    Formats formats;
    Area area;
};

bool describe_targets(const RenderTargets&, TargetDescription&, std::string& error);

bool uses_dual_src_blend(const PipelineKey& pipeline, const RenderTargets& targets);

// Non-owning arguments to a graphics operation. Never retained after validation or recording.
struct GraphicsOp {
    const asagiri_op::Draw* draw = nullptr;
    const asagiri_op::ClearColor* color = nullptr;
    const asagiri_op::ClearDepthStencil* depth = nullptr;
    GraphicsOp(const asagiri_op::Draw& d) : draw(&d) {}
    GraphicsOp(const asagiri_op::ClearColor& c) : color(&c) {}
    GraphicsOp(const asagiri_op::ClearDepthStencil& d) : depth(&d) {}
    GraphicsOp(const asagiri_op::DecodedOp& op) {
        draw = std::get_if<asagiri_op::Draw>(&op.value);
        color = std::get_if<asagiri_op::ClearColor>(&op.value);
        if (!draw && !color) { depth = &std::get<asagiri_op::ClearDepthStencil>(op.value); }
    }
};

bool validate_graphics(const RenderTargets& targets, const VkRecordState& state, const GraphicsOp& op,
                       uint32_t mask, std::string& error, uint16_t* used_streams = nullptr, bool input_cached = false);

// Binding 16 is the constant stream in the constants buffer at kConstVertexOffset.
struct VertexBindings {
    uint32_t used_mask = 0;
    bool has_scaled = false;
    bool used[17] = {};
    uint32_t source[16] = {};
    VertexScale scale[16] = {};
};

// Graphics state belongs to one command buffer. Never carry a binding across a reset.
struct RecordedStateShadow {
    VkExtent2D extent{};
    VkPipeline pipeline{};
    VkPipelineLayout layout{};
    uint64_t shader_uids[5]{};
    uint32_t mode{};
    VkPrimitiveTopology topology{};
    bool indexed{}, read_only{}, discard{};
    VertexBindings bindings;
    VkDescriptorSet sets[5]{};
    uint32_t dyn_count[5]{}, dyn_offsets[5][kMaxDynamicCb]{};
    VkPipelineLayout set_layout{};
    // Track only the slots used by the previous draw. A source can be rebound
    // while unused, then become live again after its dirty bit was cleared.
    uint32_t vb_used_mask{};
    bool vb_scaled{};
    uint8_t vb_source[16]{};
    VertexScale vb_scale[16]{};
    VkBuffer vertices[17]{}, index{};
    VkDeviceSize offsets[17]{}, sizes[17]{}, index_offset{};
    VkIndexType index_type{};
    PushState push;

    // Store the exact arguments last sent to each dynamic command, including float bits.
    bool dynamic_valid = false;
    std::array<std::array<uint32_t, 6>, 25> dynamic{};
    void invalidate_graphics() { *this = {}; }
};

class GraphicsPipelineCache {
public:
    GraphicsPipelineCache();
    ~GraphicsPipelineCache();
    GraphicsPipelineCache(const GraphicsPipelineCache&) = delete;
    GraphicsPipelineCache& operator=(const GraphicsPipelineCache&) = delete;

    void init(const VulkanLoader& loader, VkDevice device, float render_scale = 1.0f);
    void reset();

    // A null or invalidated shadow emits all dynamic state on the next bind.
    bool bind(VkCommandBuffer cb, const RenderTargets& targets, const VkRecordState& state, const asagiri_op::Draw& draw,
              const GraphicsShaders& shaders, VkPipelineLayout layout, VertexBindings& bindings, std::string& error,
              RecordedStateShadow* shadow = nullptr, const TargetDescription* cached = nullptr);

private:
    friend class RenderPassController;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// One controller per command buffer. If !matches(), end the old pass and transition the new attachments before
// begin() or clear_*(). End before barriers, transfers, or vkEndCommandBuffer.
class RenderPassController {
public:
    // ClearTexture supplies a rectangle directly. Framebuffer clears use the
    // current scissor, or the full attachment when it is disabled.
    struct ClearScissor {
        const VkRect2D* rect;
        bool already_scaled = false;
        ClearScissor(const VkRecordState& state) : rect(state.has_scissor[0] ? state.scissors : nullptr) {}
        ClearScissor(const VkRect2D& value, bool scaled = false) : rect(&value), already_scaled(scaled) {}
    };
    uint64_t starts = 0;
    bool matches(const RenderTargets& targets) const;
    void end(const VulkanLoader& loader, VkCommandBuffer cb);
    bool begin(const VulkanLoader& loader, VkCommandBuffer cb, const RenderTargets& targets, std::string& error);
    bool clear_color(const VulkanLoader& loader, VkCommandBuffer cb, const RenderTargets& targets,
                     ClearScissor bounds, const asagiri_op::ClearColor& clear, GraphicsPipelineCache& pipelines,
                     std::string& error);
    bool clear_depth_stencil(const VulkanLoader& loader, VkCommandBuffer cb, const RenderTargets& targets,
                             ClearScissor bounds, const asagiri_op::ClearDepthStencil& clear,
                             GraphicsPipelineCache& pipelines, std::string& error);

    bool open() const { return open_; }
    // A masked clear uses push constants. Invalidate the command buffer's PushState if this changes.
    uint64_t clear_serial() const { return clear_serial_; }

private:
    bool open_ = false;
    RenderTargets active_;
    uint64_t clear_serial_ = 0;

    bool start(const VulkanLoader& loader, VkCommandBuffer cb, const RenderTargets& targets,
               const VkClearAttachment* clear, std::string& error);
    bool clear(const VulkanLoader& loader, VkCommandBuffer cb, const RenderTargets& targets, ClearScissor bounds,
               VkClearAttachment attachment, uint32_t mask, GraphicsPipelineCache& pipelines, std::string& error);
};

} // namespace asagiri_vk
