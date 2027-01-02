// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "graphics_pipeline.h"
#include "guest_memory.h"
#include "scale.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <unordered_map>

namespace asagiri_vk {
namespace {

constexpr unsigned kColor = 0;
constexpr unsigned kDepthStencil = 1;
constexpr unsigned kPolygon = 3;
constexpr unsigned kMultisample = 4;
constexpr unsigned kChannelMask = 5;
constexpr unsigned kPatchSize = 6;
constexpr unsigned kPrimitiveRestart = 9;
constexpr unsigned kConstantBinding = 16;
constexpr VkShaderStageFlagBits kStages[] = {
    VK_SHADER_STAGE_VERTEX_BIT, VK_SHADER_STAGE_FRAGMENT_BIT, VK_SHADER_STAGE_GEOMETRY_BIT,
    VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT};

bool fail(std::string& error, const char* reason) {
    error = reason;
    return false;
}

VkImageAspectFlags aspects(VkFormat format) {
    switch (format) {
        case VK_FORMAT_D16_UNORM:
        case VK_FORMAT_X8_D24_UNORM_PACK32:
        case VK_FORMAT_D32_SFLOAT: return VK_IMAGE_ASPECT_DEPTH_BIT;
        case VK_FORMAT_S8_UINT: return VK_IMAGE_ASPECT_STENCIL_BIT;
        case VK_FORMAT_D16_UNORM_S8_UINT:
        case VK_FORMAT_D24_UNORM_S8_UINT:
        case VK_FORMAT_D32_SFLOAT_S8_UINT: return VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
        case VK_FORMAT_UNDEFINED: return 0;
        default: return VK_IMAGE_ASPECT_COLOR_BIT;
    }
}

// A clear can use Vulkan's whole-attachment path if it covers all stored components.
uint32_t color_channels(VkFormat format) {
    if ((format >= VK_FORMAT_R8_UNORM && format <= VK_FORMAT_R8_SRGB) ||
        (format >= VK_FORMAT_R16_UNORM && format <= VK_FORMAT_R16_SFLOAT) ||
        (format >= VK_FORMAT_R32_UINT && format <= VK_FORMAT_R32_SFLOAT)) {
        return 1;
    }
    if ((format >= VK_FORMAT_R8G8_UNORM && format <= VK_FORMAT_R8G8_SRGB) ||
        (format >= VK_FORMAT_R16G16_UNORM && format <= VK_FORMAT_R16G16_SFLOAT) ||
        (format >= VK_FORMAT_R32G32_UINT && format <= VK_FORMAT_R32G32_SFLOAT)) {
        return 3;
    }
    if (format == VK_FORMAT_B10G11R11_UFLOAT_PACK32 || format == VK_FORMAT_R5G6B5_UNORM_PACK16 ||
        format == VK_FORMAT_B5G6R5_UNORM_PACK16) {
        return 7;
    }
    return 15;
}

bool describe(const RenderTargets& targets, Formats& formats, Area& area, std::string& error) {
    if (targets.color_count > 8) { return fail(error, "too many rendering attachments"); }
    bool first = true;
    auto include = [&](const RenderAttachment& a) {
        if (!a.extent.width || !a.extent.height || !a.layers || !std::has_single_bit(uint32_t(a.samples)) ||
            a.samples > VK_SAMPLE_COUNT_64_BIT) {
            return fail(error, "invalid attachment dimensions or sample count");
        }
        if (first) {
            first = false;
            formats.samples = a.samples;
            area = {a.extent, a.layers};
        } else {
            if (formats.samples != a.samples) { return fail(error, "incompatible attachment sample counts"); }
            area.extent.width = std::min(area.extent.width, a.extent.width);
            area.extent.height = std::min(area.extent.height, a.extent.height);
            area.layers = std::min(area.layers, a.layers);
        }
        return true;
    };
    formats.count = targets.color_count;
    for (uint32_t i = 0; i < formats.count; ++i) {
        const auto& a = targets.color[i];
        if (!a.view) { continue; } // Preserve holes in the shader output locations.
        if (aspects(a.format) != VK_IMAGE_ASPECT_COLOR_BIT) { return fail(error, "invalid color format"); }
        if (!include(a)) { return false; }
        formats.color[i] = a.format;
    }
    if (targets.depth.view) {
        const auto mask = aspects(targets.depth.format);
        if (mask == 0 || mask == VK_IMAGE_ASPECT_COLOR_BIT) { return fail(error, "invalid depth/stencil format"); }
        if (!include(targets.depth)) { return false; }
        if (mask & VK_IMAGE_ASPECT_DEPTH_BIT) { formats.depth = targets.depth.format; }
        if (mask & VK_IMAGE_ASPECT_STENCIL_BIT) { formats.stencil = targets.depth.format; }
    }
    return true;
}

uint32_t scaled_dim(uint32_t value, float scale) {
    // scale_dim has a 1 pixel minimum; zero stays zero for offsets and empty rects.
    return value ? asagiri_res::scale_dim(value, scale) : 0u;
}

int32_t scaled_coord(int32_t value, float scale) {
    if (!value) { return 0; }
    if (value < 0) { return -static_cast<int32_t>(scaled_dim(static_cast<uint32_t>(-int64_t(value)), scale)); }
    return static_cast<int32_t>(scaled_dim(static_cast<uint32_t>(value), scale));
}

VkRect2D scaled_scissor(const VkRect2D& rect, float scale) {
    if (scale == 1.0f) { return rect; }
    return {{scaled_coord(rect.offset.x, scale), scaled_coord(rect.offset.y, scale)},
            {scaled_dim(rect.extent.width, scale), scaled_dim(rect.extent.height, scale)}};
}

ViewportState scaled_viewport(const ViewportState& vp, float scale) {
    if (scale == 1.0f) { return vp; }
    ViewportState scaled = vp;
    scaled.x = vp.x * scale;
    scaled.y = vp.y * scale;
    scaled.width = vp.width * scale;
    scaled.height = vp.height * scale;
    return scaled;
}

VkRect2D scissor(const VkRect2D* rect, VkExtent2D extent) {
    if (!rect) { return {{0, 0}, extent}; }
    const auto& s = *rect;
    auto clip = [](int64_t x, uint32_t limit) { return std::clamp<int64_t>(x, 0, limit); };
    const auto x = clip(s.offset.x, extent.width);
    const auto y = clip(s.offset.y, extent.height);
    return {{int32_t(x), int32_t(y)},
            {uint32_t(clip(int64_t(s.offset.x) + s.extent.width, extent.width) - x),
             uint32_t(clip(int64_t(s.offset.y) + s.extent.height, extent.height) - y)}};
}

VkCompareOp compare_op(uint32_t v) {
    if (v >= 1 && v <= 8) { return VkCompareOp(v - 1); }
    if (v >= 0x200 && v <= 0x207) { return VkCompareOp(v - 0x200); }
    return VK_COMPARE_OP_ALWAYS;
}

VkStencilOp stencil_op(uint32_t v) {
    return v >= 1 && v <= 8 ? VkStencilOp(v - 1) : VK_STENCIL_OP_KEEP;
}

VkBlendOp blend_op(uint32_t v) {
    return v >= 1 && v <= 5 ? VkBlendOp(v - 1) : VK_BLEND_OP_ADD;
}

VkBlendFactor blend_factor(uint32_t v, VkBlendFactor fallback) {
    switch (v) {
        case 1: return VK_BLEND_FACTOR_ZERO;
        case 2: return VK_BLEND_FACTOR_ONE;
        case 3: return VK_BLEND_FACTOR_SRC_COLOR;
        case 4: return VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
        case 5: return VK_BLEND_FACTOR_SRC_ALPHA;
        case 6: return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        case 7: return VK_BLEND_FACTOR_DST_ALPHA;
        case 8: return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
        case 9: return VK_BLEND_FACTOR_DST_COLOR;
        case 10: return VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
        case 11: return VK_BLEND_FACTOR_SRC_ALPHA_SATURATE;
        case 14: case 0x41: case 0x61: return VK_BLEND_FACTOR_CONSTANT_COLOR;
        case 15: case 0x42: case 0x62: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR;
        case 0x43: case 0x63: return VK_BLEND_FACTOR_CONSTANT_ALPHA;
        case 0x44: case 0x64: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA;
        case 16: case 0x21: return VK_BLEND_FACTOR_SRC1_COLOR;
        case 17: case 0x22: return VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR;
        case 18: case 0x23: return VK_BLEND_FACTOR_SRC1_ALPHA;
        case 19: case 0x24: return VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA;
        default: return fallback;
    }
}

struct Module {
    VkShaderModule module{};
    uint64_t uid{};
    auto operator<=>(const Module&) const = default;
};

struct Stencil {
    VkStencilOp fail{}, pass{}, depth_fail{};
    VkCompareOp compare{};
    auto operator<=>(const Stencil&) const = default;

    VkStencilOpState vk() const { return {fail, pass, depth_fail, compare, 0, 0, 0}; }
};

struct Raster {
    VkPrimitiveTopology topology{};
    VkCullModeFlags cull{};
    VkFrontFace front{};
    VkCompareOp depth_compare{};
    Stencil stencil[2]{};
    uint32_t restart{}, discard{}, depth_bias{}, depth_test{}, depth_write{}, depth_bounds{}, stencil_test{};
    auto operator<=>(const Raster&) const = default;
};

struct Blend {
    VkBlendFactor src{}, dst{}, src_alpha{}, dst_alpha{};
    VkBlendOp color_op{}, alpha_op{};
    VkColorComponentFlags mask{};
    uint32_t enabled{};
    auto operator<=>(const Blend&) const = default;
};

struct Stream {
    uint32_t slot{}, stride{}, divisor{};
    auto operator<=>(const Stream&) const = default;
};

struct Attrib {
    uint32_t location{}, slot{}, offset{};
    VkFormat format{};
    auto operator<=>(const Attrib&) const = default;
};

struct GraphicsPipelineKey {
    Module shaders[5];
    VkPipelineLayout layout{};
    Formats formats;
    VkPrimitiveTopology topology{};
    VkPolygonMode polygon = VK_POLYGON_MODE_FILL;
    VkLogicOp logic = VK_LOGIC_OP_COPY;
    uint32_t dynamic{}, depth_clamp{}, alpha_coverage{};
    uint32_t patches{};
    Blend blend[8]{};
    uint32_t stream_count{}, attrib_count{};
    Stream streams[17]{};
    Attrib attribs[32]{};
    Raster fallback;
    bool operator==(const GraphicsPipelineKey& k) const {
        return layout == k.layout && std::equal(shaders, shaders + 5, k.shaders) &&
               formats.count == k.formats.count && formats.depth == k.formats.depth &&
               formats.stencil == k.formats.stencil && formats.samples == k.formats.samples &&
               std::equal(formats.color, formats.color + formats.count, k.formats.color) &&
               topology == k.topology && polygon == k.polygon && logic == k.logic && dynamic == k.dynamic &&
               depth_clamp == k.depth_clamp && alpha_coverage == k.alpha_coverage && patches == k.patches &&
               stream_count == k.stream_count && attrib_count == k.attrib_count &&
               std::equal(blend, blend + formats.count, k.blend) &&
               std::equal(streams, streams + stream_count, k.streams) &&
               std::equal(attribs, attribs + attrib_count, k.attribs) && (dynamic || fallback == k.fallback);
    }
};

struct KeyHash {
    size_t operator()(const GraphicsPipelineKey& k) const noexcept {
        uint64_t h = 0;
        auto mix = [&](const void* data, size_t n) {
            auto* p = static_cast<const uint8_t*>(data);
            while (n) {
                uint64_t w = 0;
                const auto bytes = std::min(n, sizeof(w));
                std::memcpy(&w, p, bytes);
                h = (h ^ w) * 0x9e3779b185ebca87ull;
                h ^= h >> 29;
                n -= bytes;
                p += bytes;
            }
        };
        // Handles and contiguous 32-bit fields. Skip unused array tails.
        mix(k.shaders, sizeof(k.shaders));
        mix(&k.layout, sizeof(k.layout));
        mix(&k.formats.count, sizeof(k.formats.count));
        mix(k.formats.color, k.formats.count * sizeof(VkFormat));
        mix(&k.formats.depth, 3 * sizeof(uint32_t));
        mix(&k.topology, 7 * sizeof(uint32_t));
        mix(k.blend, k.formats.count * sizeof(Blend));
        mix(&k.stream_count, 2 * sizeof(uint32_t));
        mix(k.streams, k.stream_count * sizeof(Stream));
        mix(k.attribs, k.attrib_count * sizeof(Attrib));
        if (!k.dynamic) { mix(&k.fallback, sizeof(Raster)); }
        return h;
    }
};

bool vertex_input(GraphicsPipelineKey& key, const VkRecordState& state, uint32_t mask, VertexBindings& output,
                  std::string& error, uint16_t* used_streams = nullptr) {
    const auto& layout = state.pipeline.vertex_layout;
    for (uint32_t i = 0; i < 32; ++i) {
        if (!(mask & (1u << i))) { continue; }
        auto& attrib = key.attribs[key.attrib_count++];
        attrib = {i, kConstantBinding, 0, VK_FORMAT_R32G32B32A32_SFLOAT};
        if (i < 16 && i < layout.attrib_count && layout.attribs[i].enabled) {
            const auto& input = layout.attribs[i];
            const uint32_t slot = input.stream_index;
            if (slot >= 16) { return fail(error, "invalid vertex stream"); }
            const auto format = vertex_format(input.format_index);
            if (format == VK_FORMAT_UNDEFINED) {
                error = "unsupported NVN vertex format " + std::to_string(input.format_index);
                return false;
            }
            if (state.bindings.vb_mask & (1u << slot)) {
                if (used_streams) { *used_streams |= 1u << slot; }
                attrib = {i, slot, input.relative_offset, format};
                if (vertex_scale(input.format_index) != VertexScale::None) { continue; }
                output.source[slot] = slot;
            } else if (numeric(format) != Numeric::Float) {
                attrib.format = numeric(format) == Numeric::Uint ? VK_FORMAT_R32G32B32A32_UINT : VK_FORMAT_R32G32B32A32_SINT;
                attrib.offset = 16;
            }
        }
        output.used[attrib.slot] = true;
    }
    // Converted inputs may share a stream with ordinary inputs or with the opposite signedness.
    // Keep direct bindings intact and give each distinct conversion its own scratch stream.
    for (uint32_t i = 0; i < key.attrib_count; ++i) {
        auto& attrib = key.attribs[i];
        if (attrib.slot == kConstantBinding) { continue; }
        const auto scale = vertex_scale(layout.attribs[attrib.location].format_index);
        if (scale == VertexScale::None) { continue; }
        uint32_t slot = 0;
        while (slot < kConstantBinding && output.used[slot] &&
               (output.source[slot] != attrib.slot || output.scale[slot] != scale)) { ++slot; }
        if (slot == kConstantBinding) { return fail(error, "vertex binding limit exceeded"); }
        output.source[slot] = attrib.slot;
        output.scale[slot] = scale;
        output.has_scaled = true;
        output.used[slot] = true;
        attrib.slot = slot;
    }
    for (uint32_t i = 0; i <= kConstantBinding; ++i) {
        if (!output.used[i]) { continue; }
        output.used_mask |= 1u << i;
        auto& stream = key.streams[key.stream_count++];
        stream.slot = i;
        if (i < kConstantBinding && output.source[i] < layout.stream_count) {
            stream.stride = layout.stride[output.source[i]];
            stream.divisor = layout.divisor[output.source[i]];
        }
    }
    return true;
}

bool raster_state(Raster& raster, const PipelineKey& state, const asagiri_op::Draw& draw, const Formats& formats,
                  bool read_only, std::string& error) {
    const bool strip = draw.mode == 3 || draw.mode == 5 || draw.mode == 6 || draw.mode == 9 || draw.mode == 11 ||
                       draw.mode == 13;
    raster.restart = raster.topology != VK_PRIMITIVE_TOPOLOGY_PATCH_LIST && strip && draw.kind >= kDrawKindIndexed &&
                     state.bind_state[kPrimitiveRestart].restart_enable;
    const auto& poly = state.bind_state[kPolygon];
    const uint32_t polygon = state.has_bind_state[kPolygon] ? poly.polygon_mode : 2;
    if (polygon > 2 || poly.cull_face > 3) { return fail(error, "invalid polygon mode or cull face"); }
    raster.front = poly.front_face ? VK_FRONT_FACE_COUNTER_CLOCKWISE : VK_FRONT_FACE_CLOCKWISE;
    raster.cull = poly.cull_face;
    raster.depth_bias = (poly.polygon_offset_enables & (1u << polygon)) != 0;
    raster.discard = state.raster.discard;

    const auto& depth = state.bind_state[kDepthStencil];
    raster.depth_test = formats.depth && depth.depth_test_enable;
    raster.depth_write = raster.depth_test && depth.depth_write_enable && !read_only;
    raster.depth_compare = compare_op(depth.depth_func);
    raster.depth_bounds = formats.depth && state.raster.depth_bounds_enabled;
    raster.stencil_test = formats.stencil && depth.stencil_test_enable;
    if (raster.stencil_test) {
        raster.stencil[0] = {stencil_op(depth.front_fail), stencil_op(depth.front_zpass),
                             stencil_op(depth.front_zfail), compare_op(depth.front_func)};
        raster.stencil[1] = {stencil_op(depth.back_fail), stencil_op(depth.back_zpass),
                             stencil_op(depth.back_zfail), compare_op(depth.back_func)};
    }
    return true;
}

// Quad indices are expanded by the draw path before submission.
constexpr VkPrimitiveTopology modes[] = {
    VK_PRIMITIVE_TOPOLOGY_POINT_LIST, VK_PRIMITIVE_TOPOLOGY_LINE_LIST, VK_PRIMITIVE_TOPOLOGY_MAX_ENUM,
    VK_PRIMITIVE_TOPOLOGY_LINE_STRIP, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP,
    VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN, VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY,
    VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY,
    VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY, VK_PRIMITIVE_TOPOLOGY_PATCH_LIST};

bool assemble(GraphicsPipelineKey& key, Raster& raster, const PipelineKey& state, const asagiri_op::Draw& draw,
              bool read_only, std::string& error) {
    if (draw.mode >= std::size(modes) || draw.mode == 2) { return fail(error, "unsupported draw topology"); }
    if (draw.mode >= 10 && draw.mode <= 13 && !key.shaders[2].module) {
        return fail(error, "adjacency draw needs geometry shader");
    }
    raster.topology = modes[draw.mode];
    if (key.shaders[3].module || key.shaders[4].module || draw.mode == 14) {
        if (!key.shaders[3].module || !key.shaders[4].module) { return fail(error, "incomplete tessellation stages"); }
        key.patches = state.has_bind_state[kPatchSize] ? state.bind_state[kPatchSize].patches : 1;
        if (!key.patches || key.patches > 32) { return fail(error, "invalid patch size"); }
        raster.topology = VK_PRIMITIVE_TOPOLOGY_PATCH_LIST;
    }
    key.topology = raster.topology;
    if (key.dynamic) {
        if (draw.mode == 3) { key.topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST; }
        if (draw.mode == 5 || draw.mode == 6 || draw.mode == 9) { key.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST; }
        if (key.patches) { key.topology = VK_PRIMITIVE_TOPOLOGY_PATCH_LIST; }
    }
    if (!raster_state(raster, state, draw, key.formats, read_only, error)) { return false; }
    key.polygon = VkPolygonMode(2 - (state.has_bind_state[kPolygon] ? state.bind_state[kPolygon].polygon_mode : 2));
    key.depth_clamp = state.raster.depth_clamp_near;
    key.alpha_coverage = state.bind_state[kMultisample].alpha_to_coverage_enable;
    if (!key.dynamic) { key.fallback = raster; }
    const auto& color = state.bind_state[kColor];
    if (state.has_bind_state[kColor]) {
        if (color.logic_op > 15) { return fail(error, "invalid logic operation"); }
        key.logic = VkLogicOp(color.logic_op);
    }
    for (uint32_t i = 0; i < key.formats.count; ++i) {
        if (!key.formats.color[i]) { continue; }
        auto& b = key.blend[i];
        for (unsigned c = 0; c < 4; ++c) {
            if (!state.has_bind_state[kChannelMask] || state.bind_state[kChannelMask].channel_mask[i][c]) {
                b.mask |= 1u << c;
            }
        }
        if (!color.blend_enable[i] || key.logic != VK_LOGIC_OP_COPY || numeric(key.formats.color[i]) != Numeric::Float) {
            continue;
        }
        const auto& values = state.blend_targets[i];
        if (values.advanced_mode) { return fail(error, "advanced blend not supported"); }
        b.enabled = true;
        b.src = blend_factor(values.blend_func[0], VK_BLEND_FACTOR_ONE);
        b.dst = blend_factor(values.blend_func[1], VK_BLEND_FACTOR_ZERO);
        b.src_alpha = blend_factor(values.blend_func[2], VK_BLEND_FACTOR_ONE);
        b.dst_alpha = blend_factor(values.blend_func[3], VK_BLEND_FACTOR_ZERO);
        b.color_op = blend_op(values.rgb_equation);
        b.alpha_op = blend_op(values.alpha_equation);
    }
    return true;
}

constexpr VkDynamicState kDynamicStates[] = {
    VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_LINE_WIDTH, VK_DYNAMIC_STATE_DEPTH_BIAS,
    VK_DYNAMIC_STATE_BLEND_CONSTANTS, VK_DYNAMIC_STATE_DEPTH_BOUNDS, VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK,
    VK_DYNAMIC_STATE_STENCIL_WRITE_MASK, VK_DYNAMIC_STATE_STENCIL_REFERENCE,
    VK_DYNAMIC_STATE_CULL_MODE, VK_DYNAMIC_STATE_FRONT_FACE, VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY,
    VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE, VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE, VK_DYNAMIC_STATE_DEPTH_COMPARE_OP,
    VK_DYNAMIC_STATE_DEPTH_BOUNDS_TEST_ENABLE, VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE, VK_DYNAMIC_STATE_STENCIL_OP,
    VK_DYNAMIC_STATE_RASTERIZER_DISCARD_ENABLE, VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE, VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE};
constexpr uint32_t kBaseDynamicCount = 9;

VkResult create_pipeline(const VulkanLoader& vk, VkDevice device, VkPipelineCache cache,
                         const GraphicsPipelineKey& key, VkPipeline* out) {
    VkPipelineShaderStageCreateInfo stages[5]{};
    uint32_t count = 0;
    for (uint32_t i = 0; i < 5; ++i) {
        if (!key.shaders[i].module) { continue; }
        auto& stage = stages[count++];
        stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stage.stage = kStages[i];
        stage.module = key.shaders[i].module;
        stage.pName = "main";
    }

    VkVertexInputBindingDescription streams[17]{};
    VkVertexInputAttributeDescription attrs[32]{};
    VkVertexInputBindingDivisorDescriptionEXT divisors[16]{};
    VkPipelineVertexInputDivisorStateCreateInfoEXT divisor{};
    divisor.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT;
    divisor.pVertexBindingDivisors = divisors;
    for (uint32_t i = 0; i < key.stream_count; ++i) {
        const auto& s = key.streams[i];
        streams[i] = {s.slot, s.stride, s.divisor ? VK_VERTEX_INPUT_RATE_INSTANCE : VK_VERTEX_INPUT_RATE_VERTEX};
        if (s.divisor > 1) { divisors[divisor.vertexBindingDivisorCount++] = {s.slot, s.divisor}; }
    }
    for (uint32_t i = 0; i < key.attrib_count; ++i) {
        const auto& a = key.attribs[i];
        attrs[i] = {a.location, a.slot, a.format, a.offset};
    }
    VkPipelineVertexInputStateCreateInfo vertex{};
    vertex.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    if (divisor.vertexBindingDivisorCount) { vertex.pNext = &divisor; }
    vertex.vertexBindingDescriptionCount = key.stream_count;
    vertex.pVertexBindingDescriptions = streams;
    vertex.vertexAttributeDescriptionCount = key.attrib_count;
    vertex.pVertexAttributeDescriptions = attrs;

    const auto& f = key.fallback;
    VkPipelineInputAssemblyStateCreateInfo assembly{};
    assembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    assembly.topology = key.topology;
    assembly.primitiveRestartEnable = f.restart;
    VkPipelineTessellationStateCreateInfo tess{};
    tess.sType = VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO;
    tess.patchControlPoints = key.patches;
    VkPipelineViewportStateCreateInfo viewport{};
    viewport.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    viewport.viewportCount = viewport.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo raster{};
    raster.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    raster.depthClampEnable = key.depth_clamp;
    raster.rasterizerDiscardEnable = f.discard;
    raster.polygonMode = key.polygon;
    raster.cullMode = f.cull;
    raster.frontFace = f.front;
    raster.depthBiasEnable = f.depth_bias;
    raster.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = key.formats.samples;
    ms.alphaToCoverageEnable = key.alpha_coverage;
    VkPipelineDepthStencilStateCreateInfo depth{};
    depth.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    depth.depthTestEnable = f.depth_test;
    depth.depthWriteEnable = f.depth_write;
    depth.depthCompareOp = f.depth_compare;
    depth.depthBoundsTestEnable = f.depth_bounds;
    depth.stencilTestEnable = f.stencil_test;
    depth.front = f.stencil[0].vk();
    depth.back = f.stencil[1].vk();
    depth.maxDepthBounds = 1.0f;
    VkPipelineColorBlendAttachmentState blends[8]{};
    for (uint32_t i = 0; i < key.formats.count; ++i) {
        const auto& b = key.blend[i];
        blends[i] = {b.enabled, b.src, b.dst, b.color_op, b.src_alpha, b.dst_alpha, b.alpha_op, b.mask};
    }
    VkPipelineColorBlendStateCreateInfo blend{};
    blend.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    blend.logicOpEnable = key.logic != VK_LOGIC_OP_COPY;
    blend.logicOp = key.logic;
    blend.attachmentCount = key.formats.count;
    blend.pAttachments = blends;
    VkPipelineDynamicStateCreateInfo dynamic{};
    dynamic.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dynamic.dynamicStateCount = key.dynamic ? std::size(kDynamicStates) : kBaseDynamicCount;
    dynamic.pDynamicStates = kDynamicStates;
    VkPipelineRenderingCreateInfo rendering{};
    rendering.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    rendering.colorAttachmentCount = key.formats.count;
    rendering.pColorAttachmentFormats = key.formats.color;
    rendering.depthAttachmentFormat = key.formats.depth;
    rendering.stencilAttachmentFormat = key.formats.stencil;
    VkGraphicsPipelineCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    info.pNext = &rendering;
    info.stageCount = count;
    info.pStages = stages;
    info.pVertexInputState = &vertex;
    info.pInputAssemblyState = &assembly;
    if (key.patches) { info.pTessellationState = &tess; }
    info.pViewportState = &viewport;
    info.pRasterizationState = &raster;
    info.pMultisampleState = &ms;
    info.pDepthStencilState = &depth;
    info.pColorBlendState = &blend;
    info.pDynamicState = &dynamic;
    info.layout = key.layout;
    return vk.createGraphicsPipelines(device, cache, 1, &info, nullptr, out);
}

void set_dynamic(const VulkanLoader& vk, VkCommandBuffer cb, const VkRecordState& state, const Raster& raster,
                 VkExtent2D extent, float render_scale, bool read_only, RecordedStateShadow& shadow, uint8_t groups) {
    auto changed = [&](size_t slot, const auto& value) {
        static_assert(sizeof(value) <= sizeof(shadow.dynamic[0]));
        auto* last = shadow.dynamic[slot].data();
        if (shadow.dynamic_valid && !std::memcmp(last, &value, sizeof(value))) { return false; }
        std::memcpy(last, &value, sizeof(value));
        return true;
    };
    const auto& cmd = vk.commands;
    if (groups & kDynViewportScissor) {
        const auto& vp = state.viewports[0];
        const auto scaled = state.has_scissor[0] ? scaled_scissor(state.scissors[0], render_scale) : VkRect2D{};
        auto rect = scissor(state.has_scissor[0] ? &scaled : nullptr, extent);
        auto viewport = upper_left_viewport(scaled_viewport(vp, render_scale));
        if (!vp.has_viewport || !vp.width || !vp.height) {
            if (vp.has_viewport) { rect.extent = {}; }
            viewport = {0, float(extent.height), float(extent.width), -float(extent.height), viewport.minDepth,
                        viewport.maxDepth};
        }
        if (changed(0, viewport)) { cmd.set_viewport(cb, 0, 1, &viewport); }
        if (changed(1, rect)) { cmd.set_scissor(cb, 0, 1, &rect); }
    }
    if ((groups & kDynBlendConst) && changed(4, state.blend_constants)) {
        cmd.set_blend_constants(cb, state.blend_constants);
    }
    if (groups & kDynRasterDepth) {
        const auto& rs = state.pipeline.raster;
        const float width = rs.line_width > 0 ? rs.line_width : 1.0f;
        const float bias[] = {rs.polygon_offset_units, rs.polygon_offset_clamp, rs.polygon_offset_factor};
        const float bounds[] = {std::clamp(rs.min_depth, 0.0f, 1.0f),
                                raster.depth_bounds ? std::clamp(rs.max_depth, 0.0f, 1.0f) : 1.0f};
        if (changed(2, width)) { vk.cmdSetLineWidth(cb, width); }
        if (changed(3, bias)) { vk.cmdSetDepthBias(cb, bias[0], bias[1], bias[2]); }
        if (changed(5, bounds)) { cmd.set_depth_bounds(cb, bounds[0], bounds[1]); }
    }
    if (groups & kDynStencil) {
        for (uint32_t i = 0; i < 2; ++i) {
            const auto face = i ? VK_STENCIL_FACE_BACK_BIT : VK_STENCIL_FACE_FRONT_BIT;
            const auto ref = state.stencil[kStencilWhichReference][i];
            const auto compare = state.stencil[kStencilWhichCompareMask][i];
            const auto write = read_only ? 0 : state.stencil[kStencilWhichWriteMask][i];
            if (changed(6 + i, ref)) { cmd.set_stencil_reference(cb, face, ref); }
            if (changed(8 + i, compare)) { cmd.set_stencil_compare_mask(cb, face, compare); }
            if (changed(10 + i, write)) { cmd.set_stencil_write_mask(cb, face, write); }
            const auto& s = raster.stencil[i];
            if (vk.has_vk13_dynamic_state && changed(12 + i, s)) {
                vk.cmdSetStencilOp(cb, face, s.fail, s.pass, s.depth_fail, s.compare);
            }
        }
    }
    if ((groups & kDynRasterDepth) && vk.has_vk13_dynamic_state) {
        if (changed(14, raster.cull)) { vk.cmdSetCullMode(cb, raster.cull); }
        if (changed(15, raster.front)) { vk.cmdSetFrontFace(cb, raster.front); }
        if (changed(16, raster.topology)) { vk.cmdSetPrimitiveTopology(cb, raster.topology); }
        if (changed(17, raster.depth_test)) { vk.cmdSetDepthTestEnable(cb, raster.depth_test); }
        if (changed(18, raster.depth_write)) { vk.cmdSetDepthWriteEnable(cb, raster.depth_write); }
        if (changed(19, raster.depth_compare)) { vk.cmdSetDepthCompareOp(cb, raster.depth_compare); }
        if (changed(20, raster.depth_bounds)) { vk.cmdSetDepthBoundsTestEnable(cb, raster.depth_bounds); }
        if (changed(21, raster.stencil_test)) { vk.cmdSetStencilTestEnable(cb, raster.stencil_test); }
        if (changed(22, raster.discard)) { vk.cmdSetRasterizerDiscardEnable(cb, raster.discard); }
        if (changed(23, raster.depth_bias)) { vk.cmdSetDepthBiasEnable(cb, raster.depth_bias); }
        if (changed(24, raster.restart)) { vk.cmdSetPrimitiveRestartEnable(cb, raster.restart); }
    }
    shadow.extent = extent;
    shadow.dynamic_valid = true;
}

} // namespace

bool describe_targets(const RenderTargets& targets, TargetDescription& out, std::string& error) {
    out = {};
    return describe(targets, out.formats, out.area, error);
}

bool uses_dual_src_blend(const PipelineKey& pipeline, const RenderTargets& targets) {
    const auto& color = pipeline.bind_state[kColor];
    if (targets.color_count != 1 || !color.blend_enable[0] ||
        (pipeline.has_bind_state[kColor] && color.logic_op != VK_LOGIC_OP_COPY) ||
        numeric(targets.color[0].format) != Numeric::Float) { return false; }
    for (auto factor : pipeline.blend_targets[0].blend_func) {
        switch (blend_factor(factor, VK_BLEND_FACTOR_ZERO)) {
            case VK_BLEND_FACTOR_SRC1_COLOR:
            case VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR:
            case VK_BLEND_FACTOR_SRC1_ALPHA:
            case VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA: return true;
            default: break;
        }
    }
    return false;
}

bool validate_graphics(const RenderTargets& targets, const VkRecordState& state, const GraphicsOp& op,
                       uint32_t mask, std::string& error, uint16_t* used_streams, bool input_cached) {
    GraphicsPipelineKey key{};
    Area area;
    if (!describe(targets, key.formats, area, error)) { return false; }
    if (op.draw) {
        Raster raster{};
        if (!assemble(key, raster, state.pipeline, *op.draw, targets.depth_read_only, error)) { return false; }
        if (input_cached) { return true; }
        VertexBindings used{};
        if (used_streams) { *used_streams = 0; }
        return vertex_input(key, state, mask, used, error, used_streams);
    }
    if (const auto* clear = op.color) {
        const auto required = color_channels(key.formats.color[clear->index]);
        if ((clear->mask & required) && (clear->mask & required) != required) {
            return fail(error, "masked clear needs a graphics clear pipeline");
        }
    } else {
        const auto stencil = op.depth->stencil_mask & 255;
        if (targets.depth_read_only) { return fail(error, "clear of read-only depth/stencil attachment"); }
        if ((aspects(targets.depth.format) & VK_IMAGE_ASPECT_STENCIL_BIT) && stencil && stencil != 255) {
            return fail(error, "masked stencil clear");
        }
    }
    return true;
}

#ifdef ASAGIRI_TEST_PIPELINE
thread_local uint64_t asagiri_test_pipeline_lookups = 0;
#endif

struct GraphicsPipelineCache::Impl {
    const VulkanLoader& vk;
    VkDevice device;
    float render_scale = 1.0f;
    VkPipelineCache cache{};
    std::unordered_map<GraphicsPipelineKey, VkPipeline, KeyHash> pipelines;

    // Revisions identify immutable state only within this replay. The layout
    // and specialized module UIDs must still match on every probe.
    struct HotKey {
        uint64_t epoch, vs, fs;
        VkPipelineLayout layout;
        uint64_t fb, fixed, vertex;
        uint16_t vb_mask;
        uint8_t topology;
        bool discard;
        bool operator==(const HotKey&) const = default;
    };
    struct HotEntry {
        HotKey key;
        VkPipeline pipeline;
        VertexBindings bindings;
    };
    HotEntry hot_[512]{};

    HotEntry& probe(const HotKey& k) {
        uint64_t h = k.vs ^ std::rotl(k.fs, 13) ^ std::rotl(k.fixed, 26) ^ std::rotl(k.vertex, 39) ^
                     std::rotl(k.fb, 52) ^ (uint64_t(k.vb_mask) << 9) ^ (k.topology << 1) ^ k.discard;
        return hot_[(h * 0x9e3779b185ebca87ull) >> 55];
    }

    Impl(const VulkanLoader& loader, VkDevice device, float render_scale = 1.0f)
        : vk(loader), device(device), render_scale(render_scale) {}
    ~Impl() {
        for (const auto& pair : pipelines) { vk.destroyPipeline(device, pair.second, nullptr); }
        if (cache) { vk.destroyPipelineCache(device, cache, nullptr); }
    }

    bool get(const GraphicsPipelineKey& key, VkPipeline& out, std::string& error) {
        if (!cache) {
            VkPipelineCacheCreateInfo info{};
            info.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
            if (vk.createPipelineCache(device, &info, nullptr, &cache) != VK_SUCCESS) {
                cache = VK_NULL_HANDLE;
                return fail(error, "vkCreatePipelineCache failed");
            }
        }
#ifdef ASAGIRI_TEST_PIPELINE
        ++asagiri_test_pipeline_lookups;
#endif
        // Allocate the node before creating an owned handle. A failed creation must remain retryable.
        auto [it, inserted] = pipelines.try_emplace(key);
        if (inserted) {
            const auto result = create_pipeline(vk, device, cache, key, &it->second);
            if (result != VK_SUCCESS) {
                if (it->second) { vk.destroyPipeline(device, it->second, nullptr); }
                pipelines.erase(it);
                error = "vkCreateGraphicsPipelines failed (" + std::to_string(result) + ")";
                return false;
            }
        }
        out = it->second;
        return true;
    }
};

GraphicsPipelineCache::GraphicsPipelineCache() = default;
GraphicsPipelineCache::~GraphicsPipelineCache() = default;

void GraphicsPipelineCache::init(const VulkanLoader& loader, VkDevice device, float render_scale) {
    impl_ = std::make_unique<Impl>(loader, device, render_scale);
}

void GraphicsPipelineCache::reset() { impl_.reset(); }

bool GraphicsPipelineCache::bind(VkCommandBuffer cb, const RenderTargets& targets, const VkRecordState& state,
                                 const asagiri_op::Draw& draw, const GraphicsShaders& shaders, VkPipelineLayout layout,
                                 VertexBindings& bindings, std::string& error, RecordedStateShadow* shadow,
                                 const TargetDescription* cached) {
    if (!impl_ || !impl_->device || !layout || !cb || !shaders[0]) {
        return fail(error, "graphics pipeline missing device, layout, command buffer or vertex shader");
    }
    const auto& vk = impl_->vk;
    RecordedStateShadow local;
    auto& last = shadow ? *shadow : local;
    const auto dirty = state.dirty_mask;
    const bool indexed = draw.kind >= kDrawKindIndexed;
    const bool discard = state.pipeline.raster.discard;
    const bool same_draw = last.dynamic_valid && last.mode == draw.mode && last.indexed == indexed &&
                           last.read_only == targets.depth_read_only && last.discard == discard;
    const bool unchanged = same_draw && !(dirty & (kDirtyDynamicState | kDirtyTargets));
    auto dynamic = [&](const Raster& raster, VkExtent2D extent) {
        const bool narrow = same_draw && last.extent.width == extent.width && last.extent.height == extent.height;
        const auto groups = narrow ? state.dynamic_dirty_mask : kDynAll;
        if (groups) {
            set_dynamic(vk, cb, state, raster, extent, impl_->render_scale, targets.depth_read_only, last, groups);
        }
    };
    bool reuse = last.pipeline && last.layout == layout && same_draw &&
                 !(dirty & (kDirtyTargets | kDirtyVertexLayout | kDirtyFixedState)) &&
                 (vk.has_vk13_dynamic_state || !(dirty & kDirtyDynamicState));
    // Program binds can be redundant, and sampled integer views can specialize
    // a shader without another BindProgram. Check the actual UIDs in both cases.
    for (size_t i = 0; reuse && i < shaders.size(); ++i) {
        reuse = last.shader_uids[i] == (shaders[i] ? shaders[i]->uid : 0);
    }
    Raster raster;
    Area area;
    const auto& extent = cached ? cached->area.extent : area.extent;
    auto refresh = [&] {
        if (cached) {
            return raster_state(raster, state.pipeline, draw, cached->formats, targets.depth_read_only, error);
        }
        Formats formats;
        return describe(targets, formats, area, error) &&
               raster_state(raster, state.pipeline, draw, formats, targets.depth_read_only, error);
    };
    if (reuse) {
        if (!unchanged) {
            raster.topology = last.topology;
            if (!refresh()) { return false; }
            dynamic(raster, extent);
        }
        bindings = last.bindings;
        return true;
    }

    Impl::HotKey hot_key;
    Impl::HotEntry* entry = nullptr;
    if (vk.has_vk13_dynamic_state && state.state_epoch && !shaders[2] && !shaders[3] && !shaders[4] &&
        draw.mode < 10 && draw.mode != 2) {
        const uint8_t topology = draw.mode == 0 ? 0 : draw.mode == 1 || draw.mode == 3 ? 1 : 2;
        hot_key = {state.state_epoch, shaders[0]->uid, shaders[1] ? shaders[1]->uid : 0, layout,
                   state.fb_rev, state.fixed_state_rev, state.vertex_layout_rev, state.bindings.vb_mask,
                   topology, discard};
        entry = &impl_->probe(hot_key);
    }
    VkPipeline pipeline;
    bool update = !unchanged;
    if (entry && entry->key == hot_key) {
        pipeline = entry->pipeline;
        bindings = entry->bindings;
        // The key encodes the topology class, while Vulkan consumes the actual mode.
        raster.topology = modes[draw.mode];
        if (!unchanged && !refresh()) { return false; }
    } else {
        GraphicsPipelineKey key{};
        key.dynamic = vk.has_vk13_dynamic_state;
        key.layout = layout;
        for (uint32_t i = 0; i < shaders.size(); ++i) {
            if (!shaders[i]) { continue; }
            if (!shaders[i]->module || shaders[i]->stage != kStages[i]) { return fail(error, "invalid shader stage"); }
            key.shaders[i] = {shaders[i]->module, shaders[i]->uid};
        }
        VertexBindings used;
        if (cached) { key.formats = cached->formats; }
        else if (!describe(targets, key.formats, area, error)) { return false; }
        if (!assemble(key, raster, state.pipeline, draw, targets.depth_read_only, error) ||
            !vertex_input(key, state, shaders[0]->bindings.header.in_mask, used, error) ||
            !impl_->get(key, pipeline, error)) { return false; }
        if (entry) { *entry = {hot_key, pipeline, used}; }
        update |= last.extent.width != extent.width || last.extent.height != extent.height;
        bindings = used;
    }
    if (last.pipeline != pipeline) { vk.cmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline); }
    if (update) { dynamic(raster, extent); }
    last.pipeline = pipeline;
    last.layout = layout;
    last.mode = draw.mode;
    last.indexed = indexed;
    last.discard = state.pipeline.raster.discard;
    last.read_only = targets.depth_read_only;
    last.topology = raster.topology;
    for (size_t i = 0; i < shaders.size(); ++i) { last.shader_uids[i] = shaders[i] ? shaders[i]->uid : 0; }
    last.bindings = bindings;
    return true;
}

bool RenderPassController::matches(const RenderTargets& targets) const {
    auto same = [](const RenderAttachment& a, const RenderAttachment& b) {
        return a.view == b.view && a.format == b.format && a.extent.width == b.extent.width &&
               a.extent.height == b.extent.height && a.layers == b.layers && a.samples == b.samples;
    };
    if (!open_ || active_.color_count != targets.color_count || active_.depth_read_only != targets.depth_read_only ||
        active_.color_general_mask != targets.color_general_mask || !same(active_.depth, targets.depth)) {
        return false;
    }
    for (uint32_t i = 0; i < targets.color_count; ++i) {
        if (!same(active_.color[i], targets.color[i])) { return false; }
    }
    return true;
}

void RenderPassController::end(const VulkanLoader& loader, VkCommandBuffer cb) {
    if (!open_) { return; }
    loader.cmdEndRendering(cb);
    open_ = false;
}

bool RenderPassController::start(const VulkanLoader& loader, VkCommandBuffer cb, const RenderTargets& targets,
                                 const VkClearAttachment* clear, std::string& error) {
    if (!cb || !loader.cmdBeginRendering || !loader.cmdEndRendering) {
        return fail(error, "missing dynamic rendering commands");
    }
    Formats formats;
    Area area;
    if (!describe(targets, formats, area, error)) { return false; }
    const auto attachment = [&](const RenderAttachment& a, VkImageAspectFlags aspect, uint32_t slot = 0) {
        const bool color = aspect == VK_IMAGE_ASPECT_COLOR_BIT;
        const bool read_only = !color && targets.depth_read_only;
        VkRenderingAttachmentInfo info{};
        info.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        info.imageView = a.view;
        const auto color_layout = targets.color_general_mask & (1u << slot) ? VK_IMAGE_LAYOUT_GENERAL :
                                                                                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        info.imageLayout = color ? color_layout :
                           read_only ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL :
                                       VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        info.storeOp = read_only ? VK_ATTACHMENT_STORE_OP_NONE : VK_ATTACHMENT_STORE_OP_STORE;
        info.loadOp = a.defined ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        if (clear && (clear->aspectMask & aspect) && (!color || clear->colorAttachment == slot)) {
            info.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            info.clearValue = clear->clearValue;
        } else if (!color && !a.defined && clear && !(clear->aspectMask & VK_IMAGE_ASPECT_COLOR_BIT)) {
            // Clearing one plane on a new combined image must initialize the other plane too.
            info.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            info.clearValue.depthStencil = {1.0f, 0};
        }
        return info;
    };
    VkRenderingAttachmentInfo colors[8]{};
    for (uint32_t i = 0; i < formats.count; ++i) {
        colors[i] = attachment(targets.color[i], VK_IMAGE_ASPECT_COLOR_BIT, i);
    }
    const auto depth = attachment(targets.depth, VK_IMAGE_ASPECT_DEPTH_BIT);
    const auto stencil = attachment(targets.depth, VK_IMAGE_ASPECT_STENCIL_BIT);
    VkRenderingInfo info{};
    info.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    info.renderArea.extent = area.extent;
    info.layerCount = area.layers;
    info.colorAttachmentCount = formats.count;
    info.pColorAttachments = colors;
    if (formats.depth) { info.pDepthAttachment = &depth; }
    if (formats.stencil) { info.pStencilAttachment = &stencil; }
    end(loader, cb);
    loader.cmdBeginRendering(cb, &info);
    ++starts;
    open_ = true;
    active_ = targets;
    return true;
}

bool RenderPassController::begin(const VulkanLoader& loader, VkCommandBuffer cb, const RenderTargets& targets,
                                 std::string& error) {
    return matches(targets) || start(loader, cb, targets, nullptr, error);
}

bool RenderPassController::clear_color(const VulkanLoader& loader, VkCommandBuffer cb, const RenderTargets& targets,
                                       ClearScissor bounds, const asagiri_op::ClearColor& clear,
                                       GraphicsPipelineCache& pipelines, std::string& error) {
    if (clear.index >= 8 || clear.mask > 15) { return fail(error, "invalid color clear slot or mask"); }
    if (!clear.mask || clear.index >= targets.color_count || !targets.color[clear.index].view) { return true; }
    VkClearAttachment attachment{};
    attachment.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    attachment.colorAttachment = clear.index;
    std::memcpy(attachment.clearValue.color.uint32, clear.color, sizeof(clear.color));
    return this->clear(loader, cb, targets, bounds, attachment, clear.mask, pipelines, error);
}

bool RenderPassController::clear_depth_stencil(const VulkanLoader& loader, VkCommandBuffer cb,
                                               const RenderTargets& targets, ClearScissor bounds,
                                               const asagiri_op::ClearDepthStencil& clear,
                                               GraphicsPipelineCache& pipelines, std::string& error) {
    if (!targets.depth.view) { return true; }
    const auto mask = clear.stencil_mask & 0xffu;
    VkClearAttachment attachment{};
    if (clear.depth_enable) { attachment.aspectMask |= VK_IMAGE_ASPECT_DEPTH_BIT; }
    if (mask) { attachment.aspectMask |= VK_IMAGE_ASPECT_STENCIL_BIT; }
    attachment.aspectMask &= aspects(targets.depth.format);
    if (!attachment.aspectMask) { return true; }
    if (targets.depth_read_only) { return fail(error, "clear of read-only depth/stencil attachment"); }
    const float depth = std::bit_cast<float>(clear.depth_bits);
    attachment.clearValue.depthStencil = {std::isnan(depth) ? 0.0f : std::clamp(depth, 0.0f, 1.0f), clear.stencil & 0xffu};
    return this->clear(loader, cb, targets, bounds, attachment, mask, pipelines, error);
}

bool RenderPassController::clear(const VulkanLoader& loader, VkCommandBuffer cb, const RenderTargets& targets,
                                 ClearScissor bounds, VkClearAttachment attachment, uint32_t mask,
                                 GraphicsPipelineCache& pipelines, std::string& error) {
    Formats formats;
    Area area;
    if (!describe(targets, formats, area, error)) { return false; }
    VkRect2D scaled{};
    const VkRect2D* bounds_rect = bounds.rect;
    if (bounds_rect && !bounds.already_scaled) {
        const float render_scale = pipelines.impl_ ? pipelines.impl_->render_scale : 1.0f;
        scaled = scaled_scissor(*bounds_rect, render_scale);
        bounds_rect = &scaled;
    }
    const VkClearRect rect{scissor(bounds_rect, area.extent), 0, area.layers};
    if (!rect.rect.extent.width || !rect.rect.extent.height) { return true; }
    uint32_t required = 0;
    if (attachment.aspectMask == VK_IMAGE_ASPECT_COLOR_BIT) {
        required = color_channels(formats.color[attachment.colorAttachment]);
        if (!(mask & required)) { return true; }
    } else if (attachment.aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT) {
        required = 255;
    }
    if ((mask & required) != required) {
        return fail(error, "masked clear needs a graphics clear pipeline");
    }
    if (!matches(targets) && rect.rect.extent.width == area.extent.width && rect.rect.extent.height == area.extent.height) {
        // Materialize the clear immediately, even if the next operation is a transfer or end of submission.
        return start(loader, cb, targets, &attachment, error);
    }
    if (!loader.cmdClearAttachments) { return fail(error, "missing vkCmdClearAttachments"); }
    if (!begin(loader, cb, targets, error)) { return false; }
    loader.cmdClearAttachments(cb, 1, &attachment, 1, &rect);
    return true;
}

} // namespace asagiri_vk
