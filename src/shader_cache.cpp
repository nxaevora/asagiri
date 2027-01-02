// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors

#include "shader_cache.h"
#include "sampled_interface.h"
#include "shader_interface.h"

#include <algorithm>
#include <cstring>

namespace asagiri_vk {
namespace {

constexpr uint32_t kCompute = 5;
constexpr uint32_t kSets[] = {0, 1, 4, 2, 3, 0};
constexpr VkShaderStageFlagBits kStages[] = {
    VK_SHADER_STAGE_VERTEX_BIT, VK_SHADER_STAGE_FRAGMENT_BIT, VK_SHADER_STAGE_GEOMETRY_BIT,
    VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
    VK_SHADER_STAGE_COMPUTE_BIT,
};

// The translator's SNX_VKB_* slots. Only indexed texture tables share a binding.
constexpr uint32_t kSsbo = 18, kTex = 34, kImg = 98, kRs = 106, kFmt = 107, kSmap = 108;
constexpr uint32_t kImgBuf = 109, kTexArray = 117, kTexFuncs = 118, kTexDepth = 119, kTexMap = 120;
constexpr uint32_t kSharedBinding = 1u << 22;
constexpr uint32_t kIndexedTables = 10;

bool valid_binding(const asagiri_binding_entry& entry, uint32_t stage) {
    const auto id = entry.binding;
    const auto type = entry.descriptor_type;
    if (entry.descriptor_count != ((id == kTexArray || id == kTexDepth) ? 256u : 1u)) { return false; }
    switch (entry.kind) {
    case ASAGIRI_BINDING_CB:
        return id < kSsbo && type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER && entry.source_bank == id &&
               entry.source_offset <= 65536;
    case ASAGIRI_BINDING_SSBO:
        return id >= kSsbo && id < kTex && type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER &&
               entry.source_bank < kSsbo && entry.aux_bank <= 1 && entry.aux_flags <= 1;
    case ASAGIRI_BINDING_TEX:
        return ((id >= kTex && id < kImg) || id == kTexArray) && type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    case ASAGIRI_BINDING_IMG:
        return (id >= kImg && id < kRs && type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) ||
               (id >= kImgBuf && id < kTexArray && type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER);
    case ASAGIRI_BINDING_AUX:
        if (id == kSmap) { return stage != kCompute && type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; }
        if (id == kTexDepth) { return type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; }
        return type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER &&
               ((id == kRs && stage == 1) || (id == kFmt && stage == kCompute) || id == kTexFuncs || id == kTexMap);
    default:
        return false;
    }
}

// Graphics program records need not contain per-stage metadata. The translated
// vertex shader declares which output buffers the Vulkan pipeline actually writes.
void reflect_feedback(CachedShader& shader) {
    const auto& words = shader.spirv;
    constexpr uint32_t kExecutionMode = 16, kXfb = 11, kDecorate = 71, kBuffer = 36, kStride = 37;
    bool xfb = false;
    uint32_t mask = 0;
    std::map<uint32_t, uint32_t> buffers, strides;
    for (size_t i = 5; i < words.size();) {
        const auto count = words[i] >> 16, op = words[i] & 0xffff;
        if (!count || count > words.size() - i || op == 54) { break; } // OpFunction
        if (op == kExecutionMode && count >= 3 && words[i + 2] == kXfb) { xfb = true; }
        if (op == kDecorate && count == 4) {
            if (words[i + 2] == kBuffer && words[i + 3] < asagiri_op::kMaxXfbStreams) {
                buffers[words[i + 1]] = words[i + 3];
                mask |= 1u << words[i + 3];
            } else if (words[i + 2] == kStride) {
                strides[words[i + 1]] = words[i + 3];
            }
        }
        i += count;
    }
    if (!xfb) { return; }
    shader.feedback_mask = mask;
    for (auto [id, buffer] : buffers) {
        if (!buffer && strides.contains(id)) { shader.feedback_stride = strides.at(id); break; }
    }
}

bool copy_shader(const asagiri_shader& raw, CachedShader& shader) {
    if (raw.size != sizeof(raw) || raw.version != ASAGIRI_INTERFACE_VERSION ||
        !raw.spirv_words || raw.spirv_word_count < 5 || raw.spirv_word_count > shader.spirv.max_size() ||
        raw.spirv_words[0] != 0x07230203u || !raw.binding_layout ||
        raw.binding_layout_size < sizeof(asagiri_binding_layout)) {
        return false;
    }
    auto& meta = shader.bindings;
    auto& h = meta.header;
    std::memcpy(&h, raw.binding_layout, sizeof(h));
    if (h.size != sizeof(h) || h.version != ASAGIRI_INTERFACE_VERSION || h.stage != shader.key.stage ||
        h.descriptor_set != kSets[h.stage] || h.entry_size != sizeof(asagiri_binding_entry) ||
        h.entry_count > kEntryLimit || raw.binding_layout_size != sizeof(h) + h.entry_count * h.entry_size) {
        return false;
    }
    if (h.entry_count) {
        meta.entries.resize(h.entry_count);
        std::memcpy(meta.entries.data(), static_cast<const uint8_t*>(raw.binding_layout) + sizeof(h),
                    h.entry_count * h.entry_size);
    }
    meta.memo_eligible = true;
    size_t tex_total = 0;
    const auto base = kStorageBase[h.stage];
    bool seen[kTexMap + 1]{};
    for (const auto& e : meta.entries) {
        if (!valid_binding(e, h.stage)) { return false; }
        const auto bank = e.source_bank;
        const auto off = e.source_offset;
        if (e.kind == ASAGIRI_BINDING_CB) {
            meta.uses_bank0 |= bank == 0;
            meta.uses_cb2_ubo |= bank == 2;
            if (bank >= 3) { meta.ubo_mask |= 1u << (bank - 3); }
        } else if (e.kind == ASAGIRI_BINDING_SSBO) {
            if (bank || off < base || off >= base + 256 || (e.aux_flags & 1)) { meta.memo_eligible = false; }
            else { meta.ssbo_mask |= 1u << ((off - base) / 16); }
        } else if (e.kind == ASAGIRI_BINDING_TEX) {
            meta.uses_tex = true;
            if (!(e.aux_flags & kSharedBinding) && e.binding != kTexArray && e.binding != kTexDepth) {
                if (tex_total < kMaxMemoTex) {
                    const bool combined = e.aux_flags & (1u << 21);
                    meta.memo_tex[tex_total] = {e.aux_flags & (1u << 20) ? bank : 2u, off,
                                                combined ? e.aux_bank : 0u, e.aux_flags & 0xffffu, combined};
                }
                ++tex_total;
            }
            auto handle_bank = [&](uint32_t source) {
                meta.uses_indirect_tex = true;
                if (source >= 3 && source <= 17) {
                    const auto bit = uint16_t(1u << (source - 3));
                    meta.tex_handle_ubo_mask |= bit;
                }
            };
            if (e.aux_flags & (1u << 20)) { handle_bank(bank); }
            if (e.aux_flags & (1u << 21)) { handle_bank(e.aux_bank); }
        } else if (e.kind == ASAGIRI_BINDING_IMG || e.binding == kFmt) {
            meta.memo_eligible = false;
        }
        const bool shared = (e.aux_flags & kSharedBinding) != 0;
        if (shared != seen[e.binding] || (shared && e.binding != kTexArray)) { return false; }
        seen[e.binding] = true;
        if (e.binding == kTexArray) {
            if (meta.indexed_tables.size() == kIndexedTables) { return false; }
            meta.indexed_tables.push_back(e);
        }
    }
    if (!meta.indexed_tables.empty()) { meta.memo_eligible = false; }
    meta.memo_tex_handles = tex_total && tex_total <= kMaxMemoTex;
    meta.memo_tex_count = meta.memo_tex_handles ? uint8_t(tex_total) : 0;
    auto bank_word = [&](uint32_t bank, uint32_t word) -> int8_t {
        if (bank == 2 || bank > 17) { return -1; }
        for (unsigned i = 0; i < meta.memo_tex_bank_count; ++i) {
            auto& range = meta.memo_tex_banks[i];
            if (range.bank == bank) {
                range.min_word = std::min(range.min_word, word);
                range.max_word = std::max(range.max_word, word);
                return int8_t(i);
            }
        }
        if (meta.memo_tex_bank_count == meta.kMaxMemoTexBanks) {
            // The full key reads this bank word by word. A last-hit check cannot see its binding.
            meta.memo_tex_bank_overflow = true;
            return -1;
        }
        const auto slot = meta.memo_tex_bank_count++;
        meta.memo_tex_banks[slot] = {uint8_t(bank), word, word};
        return int8_t(slot);
    };
    for (unsigned i = 0; i < meta.memo_tex_count; ++i) {
        auto& src = meta.memo_tex[i];
        src.bank_slot = bank_word(src.bank, src.offset);
        if (src.combined) { src.aux_bank_slot = bank_word(src.aux_bank, src.aux_off); }
    }
    meta.uses_bank2 = meta.uses_cb2_ubo || (meta.uses_tex && !meta.memo_tex_handles);
    meta.static_ubo_mask = meta.ubo_mask;
    if (h.stage < 2) {
        // Vulkan consumes offsets in layout binding order, independent of shader entry order.
        uint8_t indices[kEntryLimit];
        unsigned count = 0;
        for (size_t i = 0; i < meta.entries.size(); ++i) {
            const auto& e = meta.entries[i];
            if (e.kind == ASAGIRI_BINDING_CB && e.source_bank >= 3 && !(e.aux_flags & kSharedBinding)) {
                indices[count++] = uint8_t(i);
            }
        }
        meta.dyn_cb_count = uint8_t(std::min(count, kMaxDynamicCb));
        if (count > kMaxDynamicCb) {
            // Favor rotating per-draw banks over scene globals. CB bindings are unique.
            constexpr uint8_t rank[] = {14, 13, 2, 1, 3, 4, 0, 5, 6, 7, 8, 9, 10, 11, 12}; // CB3..17
            std::nth_element(indices, indices + kMaxDynamicCb, indices + count, [&](auto a, auto b) {
                return rank[meta.entries[a].source_bank - 3] < rank[meta.entries[b].source_bank - 3];
            });
        }
        std::sort(indices, indices + meta.dyn_cb_count, [&](auto a, auto b) {
            return meta.entries[a].binding < meta.entries[b].binding;
        });
        for (uint8_t d = 0; d < meta.dyn_cb_count; ++d) {
            const auto i = indices[d];
            meta.dyn_cb_entries[d] = i;
            const auto off = meta.entries[i].source_offset;
            meta.dyn_cb_min_size[d] = off;
            meta.dyn_cb_bytes[d] = std::clamp((off + 15u) & ~15u, 16u, 65536u);
            meta.dynamic_cb_slot[i] = d;
            meta.static_ubo_mask &= ~(1u << (meta.entries[i].source_bank - 3));
        }
    }
    // Large texture tables still key on the addresses of their handle sources.
    if (!meta.memo_tex_handles) { meta.static_ubo_mask |= meta.tex_handle_ubo_mask; }
    shader.spirv.assign(raw.spirv_words, raw.spirv_words + raw.spirv_word_count);
    shader.stage = kStages[h.stage];
    if (h.stage == 0) { reflect_feedback(shader); }
    return true;
}

bool fail(std::string& error, const char* reason) {
    error = reason;
    return false;
}

} // namespace

void ShaderCache::init(VkDevice device, const VulkanLoader* loader) {
    device_ = device;
    loader_ = loader;
}

ShaderRef ShaderCache::capture(ShaderKey key, const asagiri_callbacks& callbacks, void* user, ShaderSnapshot& out,
                          std::string& error) {
    auto reject = [&](const char* reason) -> ShaderRef {
        error = std::string(reason) + " program=" + std::to_string(key.program) +
                " generation=" + std::to_string(key.generation) + " stage=" + std::to_string(key.stage);
        return {};
    };
    if (auto it = out.find(key); it != out.end()) { return it->second; }
    if (!key.program || !key.generation || key.generation > UINT32_MAX || key.stage > kCompute ||
        !callbacks.shader_get) {
        return reject("Invalid shader key or missing shader_get");
    }
    std::unique_lock lock(mutex_);
    if (auto it = live_.find(key); it != live_.end()) {
        if (it->second->spirv.empty()) { return reject("Concurrent shader_get"); }
        out.emplace(key, it->second);
        return it->second;
    }

    // Reserve a slot before calling into the engine without the mutex. An object removal
    // erases it before freeing the borrowed words, so check its identity before reading.
    auto shader = std::make_shared<CachedShader>();
    shader->uid = next_uid_.fetch_add(1, std::memory_order_relaxed);
    shader->key = key;
    live_.emplace(key, shader);
    lock.unlock();
    asagiri_shader raw{};
    raw.size = sizeof(raw);
    raw.version = ASAGIRI_INTERFACE_VERSION;
    const auto result = callbacks.shader_get(user, key.program, key.generation, key.stage, &raw);
    lock.lock();
    const auto it = live_.find(key);
    if (it == live_.end() || it->second != shader) { return reject("Program changed during shader_get"); }
    auto node = live_.extract(it);
    if (result != ASAGIRI_RESULT_OK) { return reject("shader_get failed"); }
    if (!copy_shader(raw, *shader)) { return reject("Invalid SPIR-V or binding layout"); }
    live_.insert(std::move(node));
    out.emplace(key, shader);
    return shader;
}

void ShaderCache::notify(const asagiri_object_event& event) {
    if (event.kind != ASAGIRI_OBJECT_PROGRAM) { return; }
    std::lock_guard lock(mutex_);
    auto it = live_.lower_bound({event.address});
    while (it != live_.end() && it->first.program == event.address) { it = live_.erase(it); }
}

bool ShaderCache::get_set_layout(const CachedShader* shader, VkDescriptorSetLayout& out, std::string& error) {
    SetKey key;
    if (shader && !shader->bindings.entries.empty()) {
        key.stages = shader->stage;
        for (size_t i = 0; i < shader->bindings.entries.size(); ++i) {
            const auto& e = shader->bindings.entries[i];
            if (e.aux_flags & kSharedBinding) { continue; }
            key.bindings.push_back({e.binding, effective_descriptor_type(shader->bindings, i), e.descriptor_count});
        }
        std::sort(key.bindings.begin(), key.bindings.end());
    }
    if (auto it = set_layouts_.find(key); it != set_layouts_.end()) {
        out = it->second;
        return true;
    }
    std::vector<VkDescriptorSetLayoutBinding> bindings;
    bindings.reserve(key.bindings.size());
    for (auto b : key.bindings) { bindings.push_back({b.binding, b.type, b.count, key.stages, nullptr}); }
    VkDescriptorSetLayoutCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    info.bindingCount = static_cast<uint32_t>(bindings.size());
    info.pBindings = bindings.data();
    auto it = set_layouts_.emplace(std::move(key), VK_NULL_HANDLE).first;
    if (loader_->createDescriptorSetLayout(device_, &info, nullptr, &it->second) != VK_SUCCESS) {
        set_layouts_.erase(it);
        return fail(error, "vkCreateDescriptorSetLayout failed");
    }
    out = it->second;
    return true;
}

bool ShaderCache::specialize(ShaderRef& shader, InterfaceKey key, std::string& error) {
    if (!key.integer && !key.sampled_integer && !key.dual_src) { return true; }
    auto& variants = shader->interfaces;
    auto it = variants.find(key);
    if (it == variants.end()) {
        std::vector<uint32_t> words;
        if (!specialize_interface(shader->spirv, shader->key.stage == 0, key.integer, key.sign,
                                  words, error, key.dual_src)) {
            return false;
        }
        if (key.sampled_integer) {
            std::vector<uint32_t> sampled;
            if (!specialize_sampled(words.empty() ? shader->spirv : words, key.sampled_integer,
                                    key.sampled_sign, sampled, error)) { return false; }
            if (!sampled.empty()) { words = std::move(sampled); }
        }
        ShaderRef variant;
        if (!words.empty()) {
            variant = std::make_shared<CachedShader>();
            variant->uid = next_uid_.fetch_add(1, std::memory_order_relaxed);
            variant->key = shader->key;
            variant->stage = shader->stage;
            variant->bindings = shader->bindings;
            variant->feedback_mask = shader->feedback_mask;
            variant->feedback_stride = shader->feedback_stride;
            variant->spirv = std::move(words);
        }
        it = variants.emplace(key, std::move(variant)).first;
    }
    if (it->second) { shader = it->second; }
    return true;
}

bool ShaderCache::materialize(const ShaderRef& shader, std::string& error) {
    if (!shader || shader->spirv.empty() || !loader_ || !device_) { return fail(error, "Shader unavailable"); }
    if (shader->module) { return true; }
    if (!get_set_layout(shader.get(), shader->set_layout, error)) { return false; }
    VkShaderModuleCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    info.codeSize = shader->spirv.size() * sizeof(uint32_t);
    info.pCode = shader->spirv.data();
    modules_.push_back(shader);
    VkShaderModule module = VK_NULL_HANDLE;
    if (loader_->createShaderModule(device_, &info, nullptr, &module) != VK_SUCCESS) {
        modules_.pop_back();
        return fail(error, "vkCreateShaderModule failed");
    }
    shader->module = module;
    if (loader_->createDescriptorUpdateTemplate && loader_->destroyDescriptorUpdateTemplate &&
        loader_->updateDescriptorSetWithTemplate && shader->bindings.indexed_tables.empty() &&
        !shader->bindings.entries.empty()) {
        VkDescriptorUpdateTemplateEntry entries[kTemplateSlots];
        uint32_t n = 0;
        for (size_t i = 0; i < shader->bindings.entries.size(); ++i) {
            const auto& e = shader->bindings.entries[i];
            if (e.aux_flags & kSharedBinding) { continue; }
            if (n == kTemplateSlots || e.descriptor_count != 1) { return true; }
            entries[n] = {e.binding, 0, 1, effective_descriptor_type(shader->bindings, i),
                          n * sizeof(DescriptorTemplateSlot), sizeof(DescriptorTemplateSlot)};
            ++n;
        }
        VkDescriptorUpdateTemplateCreateInfo update{};
        update.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO;
        update.templateType = VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_DESCRIPTOR_SET;
        update.descriptorSetLayout = shader->set_layout;
        update.descriptorUpdateEntryCount = n;
        update.pDescriptorUpdateEntries = entries;
        VkDescriptorUpdateTemplate handle{};
        if (n && loader_->createDescriptorUpdateTemplate(device_, &update, nullptr, &handle) == VK_SUCCESS) {
            shader->update_template = handle;
            shader->template_slot_count = n;
        }
    }
    return true;
}

bool ShaderCache::get_pipeline_layout(const LayoutKey& key, VkPipelineLayout& out, std::string& error) {
    auto [it, inserted] = pipeline_layouts_.try_emplace(key, VK_NULL_HANDLE);
    if (inserted) {
        VkPushConstantRange push{kGraphicsPushStages, 0, sizeof(ScarletPushConstants)};
        VkPipelineLayoutCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        info.setLayoutCount = key.count;
        info.pSetLayouts = key.sets.data();
        if (key.count != 1) { // Only graphics pipelines consume the translator's push constants.
            info.pushConstantRangeCount = 1;
            info.pPushConstantRanges = &push;
        }
        if (loader_->createPipelineLayout(device_, &info, nullptr, &it->second) != VK_SUCCESS) {
            pipeline_layouts_.erase(it);
            return fail(error, "vkCreatePipelineLayout failed");
        }
    }
    out = it->second;
    return true;
}

bool ShaderCache::graphics_layout(const GraphicsShaders& shaders, VkPipelineLayout& out, std::string& error) {
    out = VK_NULL_HANDLE;
    if (!shaders[0]) { return fail(error, "Missing vertex shader"); }
    LayoutKey key;
    key.count = shaders[2] || shaders[3] || shaders[4] ? 5 : 2;
    for (uint32_t i = 0; i < key.count; ++i) {
        const auto* shader = shaders[i];
        auto& set = key.sets[kSets[i]];
        if (!shader) {
            if (!get_set_layout(nullptr, set, error)) { return false; }
        } else {
            if (shader->key.stage != i) { return fail(error, "Mismatched graphics shader stage"); }
            if (!shader->module || !shader->set_layout) { return fail(error, "Missing graphics shader module"); }
            set = shader->set_layout;
        }
    }
    return get_pipeline_layout(key, out, error);
}

bool ShaderCache::compute_pipeline(const ShaderRef& shader, VkPipelineLayout& layout, VkPipeline& pipeline,
                                   std::string& error) {
    layout = VK_NULL_HANDLE;
    pipeline = VK_NULL_HANDLE;
    if (!shader || shader->key.stage != kCompute) { return fail(error, "Missing compute shader"); }
    if (!materialize(shader, error)) { return false; }
    LayoutKey key{1, {shader->set_layout}};
    if (!get_pipeline_layout(key, layout, error)) { return false; }
    if (!shader->compute) {
        VkComputePipelineCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        info.stage.pName = "main";
        info.stage.module = shader->module;
        info.layout = layout;
        VkPipeline result = VK_NULL_HANDLE;
        if (loader_->createComputePipelines(device_, VK_NULL_HANDLE, 1, &info, nullptr, &result) != VK_SUCCESS) {
            if (result) { loader_->destroyPipeline(device_, result, nullptr); }
            return fail(error, "vkCreateComputePipelines failed");
        }
        shader->compute = result;
    }
    pipeline = shader->compute;
    return true;
}

void ShaderCache::destroy_module(CachedShader& shader) {
    if (shader.compute) { loader_->destroyPipeline(device_, shader.compute, nullptr); }
    loader_->destroyShaderModule(device_, shader.module, nullptr);
    shader.compute = VK_NULL_HANDLE;
    shader.module = VK_NULL_HANDLE;
    if (shader.update_template) {
        loader_->destroyDescriptorUpdateTemplate(device_, shader.update_template, nullptr);
        shader.update_template = VK_NULL_HANDLE;
        shader.template_slot_count = 0;
    }
    shader.set_layout = VK_NULL_HANDLE;
}

void ShaderCache::collect() {
    // Only this worker owns modules_. An evicted shader with no snapshot pins can now retire.
    std::erase_if(modules_, [this](const auto& shader) {
        if (shader.use_count() != 1) { return false; }
        destroy_module(*shader);
        return true;
    });
}

void ShaderCache::shutdown() {
    for (auto& module : modules_) { destroy_module(*module); }
    modules_.clear();
    live_.clear();
    for (auto& [key, layout] : pipeline_layouts_) { loader_->destroyPipelineLayout(device_, layout, nullptr); }
    pipeline_layouts_.clear();
    for (auto& [key, layout] : set_layouts_) { loader_->destroyDescriptorSetLayout(device_, layout, nullptr); }
    set_layouts_.clear();
    device_ = VK_NULL_HANDLE;
    loader_ = nullptr;
}

ScarletPushConstants make_push_constants(const PipelineKey& pipeline, const asagiri_op::Draw& draw,
                                         uint64_t scaled_mask, uint64_t aspect_mask) {
    ScarletPushConstants pc{};
    if (draw.kind == 1 || draw.kind == 4) { pc.base_instance = draw.base_instance; }
    pc.depth_mode_fix = pipeline.depth_range_mode == 1 ? 0.0f : 1.0f;
    const uint32_t fn = pipeline.has_bind_state[0] ? pipeline.bind_state[0].alpha_test : 8u;
    pc.alpha_test_enable = fn == 8 || fn == 0x207 ? 0.0f : 1.0f;
    if (fn >= 0x200 && fn <= 0x207) {
        pc.alpha_test_func = static_cast<float>(fn - 0x200);
    } else {
        pc.alpha_test_func = static_cast<float>(fn >= 1 && fn <= 8 ? fn - 1 : 7);
    }
    pc.alpha_ref = pipeline.alpha_ref;
    pc.scaled_mask_lo = static_cast<uint32_t>(scaled_mask);
    pc.scaled_mask_hi = static_cast<uint32_t>(scaled_mask >> 32);
    pc.aspect_mask_lo = static_cast<uint32_t>(aspect_mask);
    pc.aspect_mask_hi = static_cast<uint32_t>(aspect_mask >> 32);
    return pc;
}

void push_constants(const VulkanLoader& loader, VkCommandBuffer cb, VkPipelineLayout layout, const PipelineKey& pipeline,
                    const asagiri_op::Draw& draw, PushState& state, uint64_t scaled_mask, uint64_t aspect_mask) {
    const auto pc = make_push_constants(pipeline, draw, scaled_mask, aspect_mask);
    if (state.valid && state.layout == layout && std::memcmp(&pc, &state.constants, sizeof(pc)) == 0) { return; }
    loader.cmdPushConstants(cb, layout, kGraphicsPushStages, 0, sizeof(pc), &pc);
    state = {layout, pc, true};
}

} // namespace asagiri_vk
