// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "shader_cache.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace {

using namespace asagiri_vk;
constexpr uint32_t kVersion = ASAGIRI_INTERFACE_VERSION;
constexpr uint32_t kSets[] = {0, 1, 4, 2, 3, 0};
constexpr asagiri_binding_entry kCb{3, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, ASAGIRI_BINDING_CB, 3, 16, 0, 0};
constexpr asagiri_binding_entry kArray{117, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 256, ASAGIRI_BINDING_TEX,
                                       2, 8, 0, 1u << 26};
constexpr asagiri_binding_entry kShared{117, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 256, ASAGIRI_BINDING_TEX,
                                        2, 24, 0, (1u << 26) | (1u << 22)};

void check(bool pass, const char* name) {
    if (!pass) {
        std::fprintf(stderr, "Failed: %s\n", name);
        std::abort();
    }
}

struct Fixture {
    ShaderCache cache;
    ShaderSnapshot pins;
    VulkanLoader vk;
    asagiri_callbacks callbacks{};
    std::thread::id submitter = std::this_thread::get_id();
    std::string error;
    uint32_t words[5]{0x07230203, 0x10000, 0, 7, 0};
    struct Wire {
        asagiri_binding_layout layout;
        asagiri_binding_entry entries[12];
    } wire{};
    asagiri_shader raw{};
    uint32_t queries = 0;
    bool invalidate = false;
    asagiri_result status = ASAGIRI_RESULT_OK;

    uintptr_t sets = 0, layouts = 0, modules = 0, compute = 0;
    uint32_t pushes = 0;
    enum Fail { None, Set, Layout, Module, Compute } fail = None;
    std::vector<VkDescriptorSetLayoutBinding> bindings;
    std::vector<VkDescriptorSetLayout> pipeline_sets;
    ScarletPushConstants push{};

    static Fixture& get(VkDevice d) { return *reinterpret_cast<Fixture*>(d); }

    void prepare(uint32_t stage, std::initializer_list<asagiri_binding_entry> entries = {kCb}) {
        wire.layout = {sizeof(wire.layout), kVersion, stage, kSets[stage], static_cast<uint32_t>(entries.size()),
                       sizeof(asagiri_binding_entry), 11, 42};
        std::copy(entries.begin(), entries.end(), wire.entries);
        raw = {sizeof(raw), kVersion, words, 5, &wire,
               sizeof(wire.layout) + entries.size() * sizeof(asagiri_binding_entry)};
    }

    Fixture() {
        prepare(0);
        callbacks.shader_get = [](void* user, uint64_t addr, uint64_t gen, uint32_t, asagiri_shader* shader) {
            auto& f = *static_cast<Fixture*>(user);
            check(std::this_thread::get_id() == f.submitter && addr == 42 && gen == 7, "submit thread + identity");
            ++f.queries;
            *shader = f.raw;
            if (f.invalidate) {
                f.cache.notify({sizeof(asagiri_object_event), kVersion, ASAGIRI_OBJECT_PROGRAM, addr, gen});
                shader->spirv_words = reinterpret_cast<const uint32_t*>(uintptr_t{4});
            }
            return f.status;
        };
        vk.createDescriptorSetLayout = [](VkDevice d, const VkDescriptorSetLayoutCreateInfo* info,
                                          const VkAllocationCallbacks*, VkDescriptorSetLayout* out) {
            auto& f = get(d);
            if (f.fail == Set) { return VK_ERROR_OUT_OF_DEVICE_MEMORY; }
            f.bindings.clear();
            for (uint32_t i = 0; i < info->bindingCount; ++i) { f.bindings.push_back(info->pBindings[i]); }
            *out = reinterpret_cast<VkDescriptorSetLayout>(++f.sets);
            return VK_SUCCESS;
        };
        vk.createShaderModule = [](VkDevice d, const VkShaderModuleCreateInfo* info, const VkAllocationCallbacks*,
                                   VkShaderModule* out) {
            auto& f = get(d);
            if (f.fail == Module) { return VK_ERROR_OUT_OF_DEVICE_MEMORY; }
            check(info->codeSize == 20 && info->pCode[3] == 7 && info->pCode != f.words, "owned SPIR-V");
            *out = reinterpret_cast<VkShaderModule>(++f.modules);
            return VK_SUCCESS;
        };
        vk.createPipelineLayout = [](VkDevice d, const VkPipelineLayoutCreateInfo* info,
                                     const VkAllocationCallbacks*, VkPipelineLayout* out) {
            auto& f = get(d);
            if (f.fail == Layout) { return VK_ERROR_OUT_OF_DEVICE_MEMORY; }
            f.pipeline_sets.assign(info->pSetLayouts, info->pSetLayouts + info->setLayoutCount);
            if (info->setLayoutCount == 1) {
                check(info->pushConstantRangeCount == 0, "compute has no push constants");
            } else {
                check(info->pushConstantRangeCount == 1 && info->pPushConstantRanges[0].offset == 0 &&
                          info->pPushConstantRanges[0].size == 48 &&
                          info->pPushConstantRanges[0].stageFlags == VK_SHADER_STAGE_ALL_GRAPHICS,
                      "graphics push range");
            }
            *out = reinterpret_cast<VkPipelineLayout>(++f.layouts);
            return VK_SUCCESS;
        };
        vk.createComputePipelines = [](VkDevice d, VkPipelineCache, uint32_t count,
                                       const VkComputePipelineCreateInfo* info, const VkAllocationCallbacks*,
                                       VkPipeline* out) {
            auto& f = get(d);
            check(count == 1 && info->stage.stage == VK_SHADER_STAGE_COMPUTE_BIT &&
                      !std::strcmp(info->stage.pName, "main") && info->layout && info->stage.module, "compute stage");
            *out = reinterpret_cast<VkPipeline>(++f.compute);
            return f.fail == Compute ? VK_ERROR_OUT_OF_DEVICE_MEMORY : VK_SUCCESS;
        };
        vk.destroyShaderModule = [](VkDevice d, VkShaderModule, const VkAllocationCallbacks*) { --get(d).modules; };
        vk.destroyDescriptorSetLayout = [](VkDevice d, VkDescriptorSetLayout, const VkAllocationCallbacks*) {
            --get(d).sets;
        };
        vk.destroyPipelineLayout = [](VkDevice d, VkPipelineLayout, const VkAllocationCallbacks*) { --get(d).layouts; };
        vk.destroyPipeline = [](VkDevice d, VkPipeline, const VkAllocationCallbacks*) { --get(d).compute; };
        vk.cmdPushConstants = [](VkCommandBuffer cb, VkPipelineLayout layout, VkShaderStageFlags flags,
                                 uint32_t offset, uint32_t bytes, const void* data) {
            auto& f = *reinterpret_cast<Fixture*>(cb);
            check(layout && flags == VK_SHADER_STAGE_ALL_GRAPHICS && !offset && bytes == 48, "push arguments");
            ++f.pushes;
            std::memcpy(&f.push, data, bytes);
        };
        cache.init(reinterpret_cast<VkDevice>(this), &vk);
    }

    ~Fixture() {
        cache.shutdown();
        check(!sets && !layouts && !modules && !compute, "resources destroyed");
    }

    ShaderRef capture(uint32_t stage, uint64_t ns = 0) {
        ShaderKey key{42, 7, stage, ns};
        check(cache.capture(key, callbacks, this, pins, error) != nullptr, "shader captured");
        return pins.at(key);
    }

    void reject(const char* what) {
        check(!cache.capture({42, 7, 0}, callbacks, this, pins, error) && pins.empty() &&
                  error.find("program=42 generation=7 stage=0") != std::string::npos, what);
        prepare(0);
    }
};

void malformed() {
    Fixture f;
    f.raw.version++;
    f.reject("shader version");
    f.raw.spirv_word_count = 4;
    f.reject("truncated SPIR-V");
    f.raw.spirv_word_count = SIZE_MAX;
    f.reject("overflow");
    f.words[0] = 0;
    f.reject("SPIR-V magic");
    f.words[0] = 0x07230203;
    f.raw.binding_layout_size--;
    f.reject("truncated binding record");
    f.wire.layout.entry_count = UINT32_MAX;
    f.reject("oversize layout");
    f.wire.layout.entry_size--;
    f.reject("wire entry size");
    f.wire.layout.descriptor_set = 1;
    f.reject("wrong set");
    f.wire.layout.stage = UINT32_MAX;
    f.reject("wrong stage");
    f.wire.entries[0].binding = UINT32_MAX;
    f.reject("invalid binding slot");
    f.wire.entries[0].descriptor_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    f.reject("wrong descriptor type");
    f.prepare(0, {kShared});
    f.reject("orphan shared binding");
    f.prepare(0, {kArray, kArray});
    f.reject("duplicate binding");
    f.prepare(0, {kArray, kShared, kShared, kShared, kShared, kShared, kShared, kShared, kShared, kShared, kShared});
    f.reject("too many tables");
    f.status = ASAGIRI_RESULT_UNSUPPORTED;
    f.reject("callback failure");
    f.status = ASAGIRI_RESULT_OK;
    f.invalidate = true;
    f.reject("removal from shader_get before dereferencing borrowed data");
    f.invalidate = false;
    f.capture(0);
}

void pin_and_layout() {
    Fixture f;
    f.prepare(0, {kArray, kShared, kCb});
    auto vertex = f.capture(0);
    GraphicsShaders stages{vertex.get()};
    f.pins.clear();
    check(f.capture(0) == vertex && f.queries == 1 && !f.modules, "cache hit and lazy module");
    f.prepare(0, {kCb, kArray, kShared});
    auto reordered = f.capture(0, 1);
    check(reordered != vertex && f.queries == 2, "set_ns participates in lookup");
    f.words[3] = 0;
    f.wire.entries[1].source_offset = 0;
    check(stages[0]->bindings.entries.size() == 3 && stages[0]->bindings.indexed_tables.size() == 2 &&
              stages[0]->bindings.indexed_tables[0].source_offset == 8 &&
              stages[0]->bindings.indexed_tables[1].source_offset == 24, "preserved table metadata");
    std::thread worker([&] {
        check(f.cache.materialize(vertex, f.error), "materialize vertex shader");
        check(f.bindings.size() == 2 && f.bindings[0].binding == 3 && f.bindings[1].binding == 117 &&
                  f.bindings[1].descriptorCount == 256 && f.bindings[1].stageFlags == VK_SHADER_STAGE_VERTEX_BIT,
              "sorted shared layout");
        check(f.cache.materialize(reordered, f.error) && reordered->set_layout == stages[0]->set_layout &&
                  f.sets == 1 && f.modules == 2, "layout key excludes binding order and source");
        VkPipelineLayout layout{};
        check(f.cache.graphics_layout(stages, layout, f.error) && f.pipeline_sets.size() == 2 &&
                  f.pipeline_sets[0] == stages[0]->set_layout && f.pipeline_sets[1] && f.bindings.empty(),
              "empty fragment layout");
        VkPipelineLayout reused{};
        check(f.cache.graphics_layout(stages, reused, f.error) && layout == reused && f.layouts == 1, "layout reuse");
    });
    worker.join();
    f.cache.notify({0, 0, ASAGIRI_OBJECT_TEXTURE, 42, 7});
    check(f.capture(0) == vertex && f.queries == 2, "unrelated invalidation");
    f.cache.notify({0, 0, ASAGIRI_OBJECT_PROGRAM, 42, 8});
    f.cache.collect();
    check(f.modules == 2, "in-flight shaders preserved across invalidation");
    f.pins.clear();
    reordered.reset();
    f.cache.collect();
    check(f.modules == 1, "last snapshot retirement");
    f.words[3] = 7;
    const auto fresh = f.capture(0);
    check(stages[0]->uid && fresh->uid > stages[0]->uid && fresh != vertex && f.queries == 3,
          "recapture after change assigns a new shader identity");
    stages = {};
    vertex.reset();
    f.cache.collect();
    check(!f.modules, "deferred module destruction");
}

void all_stages() {
    Fixture f;
    GraphicsShaders stages{};
    for (uint32_t i = 0; i < stages.size(); ++i) {
        f.prepare(i);
        const auto shader = f.capture(i);
        check(f.cache.materialize(shader, f.error), "materialize graphics stage");
        stages[i] = shader.get(); // Pinned by the fixture snapshot.
    }
    VkPipelineLayout layout{};
    check(f.cache.graphics_layout(stages, layout, f.error) && f.pipeline_sets.size() == 5 && f.sets == 5,
          "five distinct stage layouts");
    for (uint32_t i = 0; i < stages.size(); ++i) {
        check(f.pipeline_sets[kSets[i]] == stages[i]->set_layout, "NVN stage mapping");
    }
    stages[3] = stages[4] = nullptr;
    check(f.cache.graphics_layout(stages, layout, f.error) && f.pipeline_sets[2] == f.pipeline_sets[3] &&
              f.pipeline_sets[2] && f.pipeline_sets[4] == stages[2]->set_layout, "tessellation set holes");

    f.prepare(5);
    auto cs = f.capture(5);
    VkPipeline pipeline{};
    f.fail = Fixture::Compute;
    check(!f.cache.compute_pipeline(cs, layout, pipeline, f.error) && !f.compute && !pipeline, "partial compute error");
    f.fail = Fixture::None;
    check(f.cache.compute_pipeline(cs, layout, pipeline, f.error) && f.pipeline_sets.size() == 1 &&
              f.pipeline_sets[0] == cs->set_layout && f.bindings[0].stageFlags == VK_SHADER_STAGE_COMPUTE_BIT,
          "compute set");
    check(f.cache.compute_pipeline(cs, layout, pipeline, f.error) && f.compute == 1, "compute reuse");
    f.cache.notify({0, 0, ASAGIRI_OBJECT_PROGRAM, 42, 7});
    f.pins.clear();
    cs.reset();
    f.cache.collect();
    check(!f.compute, "compute retirement");
}

void retry_and_push() {
    Fixture f;
    const auto vertex = f.capture(0);
    GraphicsShaders stages{vertex.get()};
    VkPipelineLayout layout{};
    auto create = [&] {
        return f.cache.materialize(vertex, f.error) && f.cache.graphics_layout(stages, layout, f.error);
    };
    for (auto fail : {Fixture::Set, Fixture::Module, Fixture::Layout}) {
        f.fail = fail;
        check(!create() && !layout, "Vulkan failure");
    }
    f.fail = Fixture::None;
    check(create() && f.modules == 1, "retry after failure");
    PipelineKey key{};
    asagiri_op::Draw draw{};
    draw.base_instance = 7;
    PushState state{};
    uint64_t scaled_mask = 0, aspect_mask = 0;
    auto emit = [&] {
        push_constants(f.vk, reinterpret_cast<VkCommandBuffer>(&f), layout, key, draw, state, scaled_mask,
                       aspect_mask);
    };
    emit();
    emit();
    check(f.pushes == 1 && f.push.base_instance == 0 && f.push.depth_mode_fix == 1 &&
              !f.push.alpha_test_enable && f.push.alpha_test_func == 7 && !f.push.scaled_mask_lo &&
              !f.push.scaled_mask_hi && !f.push.aspect_mask_lo && !f.push.aspect_mask_hi, "defaults and push reuse");
    draw.kind = 4;
    key.has_bind_state[0] = true;
    key.bind_state[0].alpha_test = 5;
    key.alpha_ref = 0.5f;
    key.depth_range_mode = 1;
    emit();
    check(f.pushes == 2 && f.push.base_instance == 7 && f.push.depth_mode_fix == 0 && f.push.alpha_test_enable == 1 &&
              f.push.alpha_test_func == 4 && f.push.alpha_ref == 0.5f && !f.push.aspect_mask_hi, "updated push values");
    draw.kind = 1;
    key.bind_state[0].alpha_test = 0x204;
    emit();
    check(f.pushes == 2, "equivalent GL function");
    layout = reinterpret_cast<VkPipelineLayout>(uintptr_t{17});
    emit();
    check(f.pushes == 3, "push again on layout change");
    key.bind_state[0].alpha_test = 0x207;
    emit();
    check(f.pushes == 4 && !f.push.alpha_test_enable && f.push.alpha_test_func == 7, "GL always disabled");

    scaled_mask = (uint64_t{1} << 0) | (uint64_t{1} << 33) | (uint64_t{1} << 63);
    aspect_mask = (uint64_t{1} << 31) | (uint64_t{1} << 32);
    emit();
    check(f.pushes == 5 && f.push.scaled_mask_lo == 0x1u && f.push.scaled_mask_hi == 0x80000002u &&
              f.push.aspect_mask_lo == 0x80000000u && f.push.aspect_mask_hi == 0x1u, "mask halves");
    emit();
    check(f.pushes == 5, "mask push reuse");
    scaled_mask |= uint64_t{1} << 40;
    emit();
    check(f.pushes == 6 && f.push.scaled_mask_lo == 0x1u && f.push.scaled_mask_hi == 0x80000102u &&
              f.push.aspect_mask_lo == 0x80000000u && f.push.aspect_mask_hi == 0x1u, "mask bit re-emits");
    aspect_mask |= uint64_t{1} << 5;
    emit();
    check(f.pushes == 7 && f.push.scaled_mask_hi == 0x80000102u && f.push.aspect_mask_lo == 0x80000020u,
          "aspect mask bit re-emits");
}

} // namespace

int main() {
    malformed();
    pin_and_layout();
    all_stages();
    retry_and_push();
    return 0;
}
