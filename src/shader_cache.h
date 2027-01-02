// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#pragma once

#include "asagiri/asagiri.h"
#include "vulkan_loader.h"

#include <array>
#include <atomic>
#include <compare>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace asagiri_vk {

struct ShaderKey {
    uint64_t program = 0;
    uint64_t generation = 0;
    uint32_t stage = 0;
    uint64_t set_ns = 0;

    auto operator<=>(const ShaderKey&) const = default;
};

inline constexpr uint32_t kStorageBase[] = {0x110, 0x510, 0x410, 0x210, 0x310, 0x310};

inline constexpr uint32_t kMaxDynamicCb = 4;
inline constexpr uint32_t kEntryLimit = 128;
inline constexpr size_t kMaxMemoTex = 32;
struct StageBindingMeta {
    struct MemoTexSource {
        uint32_t bank = 0, offset = 0, aux_bank = 0, aux_off = 0;
        bool combined = false;
        int8_t bank_slot = -1, aux_bank_slot = -1;
    };
    static constexpr size_t kMaxMemoTexBanks = 8;
    struct MemoTexBank {
        uint8_t bank = 0;
        uint32_t min_word = 0, max_word = 0;
    };
    uint8_t memo_tex_bank_count = 0;
    MemoTexBank memo_tex_banks[kMaxMemoTexBanks]{};
    bool uses_cb2_ubo = false, memo_tex_handles = false, memo_tex_bank_overflow = false;
    uint8_t memo_tex_count = 0;
    MemoTexSource memo_tex[kMaxMemoTex]{};
    uint8_t dyn_cb_count = 0;
    uint8_t dyn_cb_entries[kMaxDynamicCb]{};
    uint32_t dyn_cb_bytes[kMaxDynamicCb]{}, dyn_cb_min_size[kMaxDynamicCb]{};
    std::array<uint8_t, kEntryLimit> dynamic_cb_slot = [] {
        std::array<uint8_t, kEntryLimit> slots;
        slots.fill(UINT8_MAX);
        return slots;
    }();
    uint32_t static_ubo_mask = 0;
    uint16_t tex_handle_ubo_mask = 0;
    bool memo_eligible = false;
    bool uses_bank0 = false, uses_bank2 = false, uses_tex = false, uses_indirect_tex = false;
    uint32_t ubo_mask = 0, ssbo_mask = 0;
    asagiri_binding_layout header{};
    std::vector<asagiri_binding_entry> entries;
    std::vector<asagiri_binding_entry> indexed_tables;
};

inline VkDescriptorType effective_descriptor_type(const StageBindingMeta& meta, size_t index) {
    return meta.dynamic_cb_slot[index] != UINT8_MAX ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC :
           static_cast<VkDescriptorType>(meta.entries[index].descriptor_type);
}

struct InterfaceKey {
    uint32_t integer = 0, sign = 0;
    uint32_t sampled_integer = 0, sampled_sign = 0;
    bool dual_src = false;
    auto operator<=>(const InterfaceKey&) const = default;
};

union DescriptorTemplateSlot {
    VkDescriptorBufferInfo buffer;
    VkDescriptorImageInfo image;
    VkBufferView texel_view;
};
static_assert(sizeof(DescriptorTemplateSlot) == 24);
inline constexpr uint32_t kTemplateSlots = 64;

struct CachedShader {
    VkDescriptorUpdateTemplate update_template{};
    uint32_t template_slot_count = 0;
    uint64_t uid = 0;
    ShaderKey key;
    StageBindingMeta bindings;
    std::vector<uint32_t> spirv;
    uint32_t feedback_mask = 0;
    uint32_t feedback_stride = 0;
    // Worker-only variants share the base shader's lifetime and revision.
    std::map<InterfaceKey, std::shared_ptr<CachedShader>> interfaces;
    VkShaderStageFlagBits stage{};
    VkShaderModule module = VK_NULL_HANDLE;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    VkPipeline compute = VK_NULL_HANDLE;
};

using ShaderRef = std::shared_ptr<CachedShader>;
using ShaderSnapshot = std::map<ShaderKey, ShaderRef>;
// A single graphics operation borrows materialized shaders in NVN stage order.
// The batch pins the bases and the worker's variant memo owns each selected shader.
using GraphicsShaders = std::array<const CachedShader*, 5>;

inline constexpr VkShaderStageFlags kGraphicsPushStages =
    VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT |
    VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT | VK_SHADER_STAGE_GEOMETRY_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

struct ScarletPushConstants {
    uint32_t base_instance = 0;
    float depth_mode_fix = 0;
    float vs_pad0 = 0;
    float vs_pad1 = 0;
    float alpha_test_enable = 0;
    float alpha_test_func = 0;
    float alpha_ref = 0;
    float point_coord_flip = 0;
    uint32_t scaled_mask_lo = 0;
    uint32_t scaled_mask_hi = 0;
    uint32_t aspect_mask_lo = 0;
    uint32_t aspect_mask_hi = 0;
};
static_assert(sizeof(ScarletPushConstants) == 48);

// Reset this cache at the start of every command buffer.
struct PushState {
    VkPipelineLayout layout = VK_NULL_HANDLE;
    ScarletPushConstants constants;
    bool valid = false;
};

ScarletPushConstants make_push_constants(const PipelineKey& pipeline, const asagiri_op::Draw& draw,
                                         uint64_t scaled_mask, uint64_t aspect_mask);
void push_constants(const VulkanLoader& loader, VkCommandBuffer cb, VkPipelineLayout layout, const PipelineKey& pipeline,
                    const asagiri_op::Draw& draw, PushState& state, uint64_t scaled_mask, uint64_t aspect_mask);

class ShaderCache {
public:
    void init(VkDevice device, const VulkanLoader* loader);
    void shutdown();

    // capture runs on the submit thread. notify can concurrently invalidate the engine's borrowed data.
    ShaderRef capture(ShaderKey key, const asagiri_callbacks& callbacks, void* user, ShaderSnapshot& out, std::string& error);
    void notify(const asagiri_object_event& event);

    // Only the Vulkan worker creates layouts and modules or collects unpinned modules.
    bool materialize(const ShaderRef& shader, std::string& error);
    bool specialize(ShaderRef& shader, InterfaceKey key, std::string& error);
    bool graphics_layout(const GraphicsShaders& shaders, VkPipelineLayout& out, std::string& error);
    bool compute_pipeline(const ShaderRef& shader, VkPipelineLayout& layout, VkPipeline& pipeline,
                          std::string& error);
    void collect();

private:
    struct Binding {
        uint32_t binding;
        VkDescriptorType type;
        uint32_t count;
        auto operator<=>(const Binding&) const = default;
    };
    struct SetKey {
        VkShaderStageFlags stages = 0;
        std::vector<Binding> bindings;
        auto operator<=>(const SetKey&) const = default;
    };
    struct LayoutKey {
        uint32_t count = 0;
        std::array<VkDescriptorSetLayout, 5> sets{};
        auto operator<=>(const LayoutKey&) const = default;
    };

    bool get_set_layout(const CachedShader* shader, VkDescriptorSetLayout& out, std::string& error);

    bool get_pipeline_layout(const LayoutKey& key, VkPipelineLayout& out, std::string& error);
    void destroy_module(CachedShader& shader);

    std::mutex mutex_;
    std::atomic<uint64_t> next_uid_{1}; // Capture and specialization run on different threads.
    ShaderSnapshot live_;
    VkDevice device_ = VK_NULL_HANDLE;
    const VulkanLoader* loader_ = nullptr;
    std::vector<ShaderRef> modules_;
    std::map<SetKey, VkDescriptorSetLayout> set_layouts_;
    std::map<LayoutKey, VkPipelineLayout> pipeline_layouts_;
};

} // namespace asagiri_vk
