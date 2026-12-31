// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "backend.h"
#include "increment_fixture.h"
#include "record_counts.h"
#include "textured_fixture.h"

#include <cstdlib>

const asagiri_res::Backend& asagiri_test_backend(asagiri*);
const asagiri_res::SlotStageSetCache& asagiri_test_stage_sets(asagiri*, unsigned);
const asagiri_res::Profile* asagiri_test_profile(asagiri*);

namespace asagiri_res {
struct PrepareTest {
    static const RecordContext& retired(asagiri* instance) {
        asagiri_test_wait_retired(instance);
        return asagiri_test_backend(instance).record_;
    }
    static void eviction(Fixture&);
};
} // namespace asagiri_res

namespace {
using asagiri_res::PrepareTest;
void check(bool ok, const char* why) {
    if (!ok) { std::fprintf(stderr, "wave12ab: %s\n", why); std::abort(); }
}

struct Bind {
    VkCommandBuffer cb;
    VkPipelineLayout layout;
    VkPipelineBindPoint point;
    uint32_t first, count;
    VkDescriptorSet sets[2];
    std::vector<uint32_t> offsets;
};
std::vector<Bind> calls;
PFN_vkCmdBindDescriptorSets bind;
void watch(Fixture& f) {
    observe(f.instance);
    calls.clear();
    auto& vk = asagiri_test_loader(f.instance);
    bind = vk.cmdBindDescriptorSets;
    vk.cmdBindDescriptorSets = [](VkCommandBuffer cb, VkPipelineBindPoint point, VkPipelineLayout layout, uint32_t first,
                                  uint32_t n, const VkDescriptorSet* sets, uint32_t count, const uint32_t* offsets) {
        check(n && n <= 2, "unexpected set count");
        Bind call{cb, layout, point, first, n, {}, {}};
        std::copy_n(sets, n, call.sets);
        if (count) { call.offsets.assign(offsets, offsets + count); }
        calls.push_back(std::move(call));
        bind(cb, point, layout, first, n, sets, count, offsets);
    };
}

void combined() {
    Fixture f;
    check(f.init(), "combined fixture");
    setup(f);
    watch(f);
    // Give FS an extra dynamic binding, with a different offset in the same backing as VS.
    Bindings<5> fs{kFs.header, {}};
    std::copy_n(kFs.entries, 4, fs.entries);
    fs.entries[4] = kVs.entries[0];
    fs.header.entry_count = 5;
    constexpr uint32_t program = kProgram + 1;
    f.programs[program] = f.programs[kProgram];
    auto& shader = f.program_shaders[{program, 1}] = f.shaders[1];
    shader.binding_layout = &fs;
    shader.binding_layout_size = sizeof(fs);
    auto list = draw(0, kFloat);
    for (size_t i = 0; i < list.size(); i += 4 + list[i + 1] / 4) {
        if (list[i] == kNvnOpBindProgram) { list[i + 4] = list[i + 4 + 744 / 4 + 2] = program; }
    }
    const Words issue(list.end() - 14, list.end());
    list.insert(list.end() - 14, {kNvnOpBindBuffer, 32, 32, 0, 0, 1, 0, 0, kUniform + 256, 0, 16, 0});
    list.insert(list.end(), issue.begin(), issue.end()); // Both sets unchanged.
    for (uint32_t stage : {0u, 1u}) {
        list.insert(list.end(), {kNvnOpBindBuffer, 32, 32, 0, 0, stage, 0, 0, kUniform + (1 - stage) * 256, 0, 16, 0});
        list.insert(list.end(), issue.begin(), issue.end());
    }
    auto original = draw(0, kFloat);
    list.insert(list.end(), original.begin(), original.end());
    check(f.submit(list, kTarget) && verify(f, 0), "T8 layout change pixels");
    asagiri_test_wait_retired(f.instance);
    check(calls.size() == 4 && calls[0].point == VK_PIPELINE_BIND_POINT_GRAPHICS &&
          calls[0].first == 0 && calls[0].count == 2 && calls[0].offsets.size() == 2 &&
          calls[0].offsets[0] + 256 == calls[0].offsets[1], "T8 VS then FS offsets, one combined bind");
    for (uint32_t i : {0u, 1u}) {
        const auto& one = calls[i + 1];
        check(one.layout == calls[0].layout && one.count == 1 && one.first == i &&
              one.offsets.size() == 1 && one.offsets.front() == calls[0].offsets[1 - i], "T8 single changed stage");
    }
    check(calls[3].layout != calls[0].layout && calls[3].count == 2 && calls[3].first == 0 &&
          calls[3].offsets == Words{calls[0].offsets.front()}, "T8 changed layout binds both sets");

    calls.clear();
    increment::setup(f);
    check(f.submit(increment::commands(true)), "compute");
    asagiri_test_wait_retired(f.instance);
    check(calls.size() == 1 && calls[0].point == VK_PIPELINE_BIND_POINT_COMPUTE &&
          calls[0].first == 0 && calls[0].count == 1 && calls[0].offsets.empty(), "T8 compute set");
}

void dynamic_images() {
    Fixture f;
    check(f.init(), "image fixture");
    setup(f);
    constexpr uint32_t source = kTarget + 1, other = kTarget + 2;
    f.textures[source] = f.textures[other] = f.textures[kTarget];
    f.textures[source].address = kTexture;
    f.textures[other].address += 0x8000;
    f.memory[kTexture].resize(f.textures[source].storage_size);
    const uint32_t dimensions[] = {kSide * 4 / 32, (1 << 23) | (kSide - 1), kSide - 1};
    std::memcpy(f.memory[kTexTable].data() + 32 + 12, dimensions, sizeof(dimensions));
    f.memory[kStorage + 256] = f.memory[kStorage];
    auto a = draw(0, kFloat), b = a;
    b[6] = other;
    Words clear(a.begin(), a.begin() + 132);
    clear[6] = source;
    clear.insert(clear.end(), {kNvnOpClearColor, 24, 24, 0, 0, 15, bits(1), 0, 0, bits(1)});
    // First creation of each attachment invalidates slot lookups. Measure only layout transitions.
    auto prime = clear;
    for (auto target : {kTarget, other}) {
        auto next = clear;
        next[6] = target;
        prime.insert(prime.end(), next.begin(), next.end());
    }
    check(f.submit(prime), "initialize attachments");
    asagiri_test_wait_retired(f.instance);
    Words passes = clear;
    passes.insert(passes.end(), a.begin(), a.end());
    passes.insert(passes.end(), b.begin(), b.end());
    // Force resolution of the same sample through a new FS memo id.
    passes.insert(passes.end(), {kNvnOpBindBuffer, 32, 32, 0, 1, 1, 0, 0, kStorage + 256, 0, 16, 0});
    passes.insert(passes.end(), a.end() - 14, a.end());
    check(f.submit(passes), "unrelated target transition");
    const auto& r = PrepareTest::retired(f.instance);
    const auto& buckets = asagiri_test_stage_sets(f.instance, 0).buckets;
    const auto& fs = buckets.at(2);
    const auto& sample = r.resolved_samples.at(1);
    check(fs.ways[0].set && !fs.ways[1].set && fs.ways[0].dyn_image_count == 1 && !fs.ways[0].dyn_image_overflow &&
          !sample.is_static && sample.raw_image == fs.ways[0].dyn_images[0] && sample.raw_image->gva == kTexture &&
          sample.layout_rev == fs.ways[0].layout_rev && sample.layout_rev < buckets.at(3).ways[0].layout_rev,
          "T9 retain both stage and resolved sample across unrelated passes");
    const auto first_rev = fs.ways[0].dyn_image_revs[0];
    passes.insert(passes.end(), clear.begin(), clear.end());
    passes.insert(passes.end(), a.begin(), a.end());
    check(f.submit(passes), "sample after source transition");
    PrepareTest::retired(f.instance);
    const auto& ways = buckets.at(2).ways;
    const auto& current = r.resolved_samples.at(1);
    // The second draw after the first clear refreshes way 0 once way 1
    // restores shader-read layout. The final clear still needs a fresh way.
    check(ways[0].set && ways[1].set && ways[2].set && first_rev < ways[0].dyn_image_revs[0] &&
          ways[0].dyn_image_revs[0] == ways[1].dyn_image_revs[0] &&
          ways[1].dyn_image_revs[0] < ways[2].dyn_image_revs[0] && ways[2].dyn_image_revs[0] == current.image_layout_rev &&
          current.raw_image && current.raw_image->layout_rev == current.image_layout_rev &&
          current.raw_image->layout.state(0, 0)->layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
          "T9 changed source invalidates both caches");
}

void dynamic_buffers(bool same_backing) {
    Fixture f;
    check(f.init(), "dynamic fixture");
    setup(f);
    // A 12-byte minimum rounds up to 16. Both ranges are valid dynamic bindings.
    auto vs = kVs;
    vs.entries[0].source_offset = 12;
    f.shaders[0].binding_layout = &vs;
    constexpr uint32_t other = 0x600100;
    f.memory[other] = f.memory[kUniform];
    auto list = draw(0, kFloat);
    Words issue(list.end() - 14, list.end());
    for (auto i : {1, 0, 1, 0}) {
        uint32_t address = i && !same_backing ? other : kUniform;
        uint32_t bytes = i && same_backing ? 12 : 16;
        list.insert(list.end(), {kNvnOpBindBuffer, 32, 32, 0, 0, 0, 0, 0, address, 0, bytes, 0});
        list.insert(list.end(), issue.begin(), issue.end());
    }
    check(f.submit(list, kTarget) && verify(f, 0), "ping-pong pixels");
    const auto& r = PrepareTest::retired(f.instance);
    const auto& ways = asagiri_test_stage_sets(f.instance, 0).buckets.at(1).ways;
    const auto& first = ways[0].dyn_info[0];
    const auto& second = ways[1].dyn_info[0];
    check(ways[0].set && ways[1].set && ways[0].set != ways[1].set &&
          (first.buffer == second.buffer) == same_backing && (first.range != second.range) == same_backing &&
          r.miss_dyn_backing == 1 && r.dyn_back_range == uint64_t(same_backing) &&
          asagiri_test_profile(f.instance)->rec_set_hit >= 6, "T9 both UBO ways hit");
}

void persistent() {
    Fixture f;
    check(f.init(), "persistent fixture");
    setup(f);
    watch(f);
    const auto list = draw(0, kFloat);
    for (int i = 0; i < 3; ++i) {
        counts = {};
        check(f.submit(list, kTarget) && verify(f, 0), "warm frame pixels");
        asagiri_test_wait_retired(f.instance);
        check(counts.update == (i ? 0u : 2u) && calls.back().cb == calls.front().cb &&
              calls.back().sets[1] == calls.front().sets[1], "T10 same slot, no warm updates");
    }
    auto changed = list;
    f.memory[kStorage + 256] = f.memory[kStorage];
    changed.insert(changed.end() - 14, {kNvnOpBindBuffer, 32, 32, 0, 1, 1, 0, 0, kStorage + 256, 0, 16, 0});
    check(f.submit(changed, kTarget) && verify(f, 0), "new key on warm slot");
    asagiri_test_wait_retired(f.instance);
    check(counts.update == 1 && calls.back().sets[1] != calls.front().sets[1], "T10 warm cursor protects retained sets");
    counts = {};
    const asagiri_range range{sizeof(range), kVersion, kTexture, 64};
    check(asagiri_range_need_write(f.instance, &range) == ASAGIRI_RESULT_OK &&
          f.submit(list, kTarget) && verify(f, 0), "replace sampled image");
    asagiri_test_wait_retired(f.instance);
    check(counts.update == 2, "T10 image eviction refreshes both sets");
    PrepareTest::eviction(f);
}
} // namespace

namespace asagiri_res {
void PrepareTest::eviction(Fixture& f) {
    auto& vk = f.ctx.vk.loader;
    auto device = f.ctx.device;
    asagiri_create_info info{};
    info.host_memory_type_index = f.host_type;
    asagiri_objects::Cache objects;
    Backend backend;
    backend.init(device, vk, info, objects);
    BufferPlan plan;
    std::string error;
    auto data = backend.buffers.scratch(plan, 8192, error);
    check(bool(data), "scratch");
    VkDescriptorSetLayoutBinding binding{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    ci.bindingCount = 1;
    ci.pBindings = &binding;
    VkDescriptorSetLayout layout{};
    check(vk.createDescriptorSetLayout(device, &ci, nullptr, &layout) == VK_SUCCESS, "set layout");
    DescriptorPoolArena arena;
    VkDescriptorBufferInfo uniform{data->buffer, 0, 16};
    VkWriteDescriptorSet w{};
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    w.pBufferInfo = &uniform;
    auto resolve = [&] {
        VkDescriptorSet set{};
        check(arena.resolve(vk, device, layout, {&w, 1}, backend.resource_destroy_gen(), set, error), "set");
        return set;
    };
    auto prior = resolve();
    auto invalidated = [&](const char* why) {
        const auto next = resolve();
        check(next != prior && resolve() == next, why);
        prior = next;
    };
    auto image = backend.textures_.resolve(f.textures[kTarget], error);
    check(bool(image), "image");
    backend.textures_.invalidate(kTargetBytes, 1);
    invalidated("T10 mid-frame pinned eviction");
    image.reset();
    invalidated("T10 image destruction");
    auto buffer = backend.buffers.scratch(plan, 4096, error);
    check(bool(buffer), "transient buffer");
    plan.pins.clear();
    buffer.reset();
    invalidated("T10 buffer destruction");
    DeviceScratchRing scratch;
    VkDeviceSize offset;
    auto old = scratch.allocate(backend.buffers, plan, 256, 256, offset, error);
    check(old && scratch.allocate(backend.buffers, plan, old->end, 256, offset, error), "scratch growth");
    invalidated("T10 pinned scratch replacement");
    StagingSlice slice;
    check(backend.staging.allocate(1, StagingRing::kDefaultChunkBytes + 1, 256, slice, error), "oversized staging");
    backend.staging.reclaim(1);
    invalidated("T10 chunk destruction");
    auto sampler = backend.textures_.sampler({}, error);
    check(bool(sampler), "sampler");
    backend.textures_.shutdown();
    sampler.reset();
    invalidated("T10 sampler destruction");

    static unsigned resets;
    static PFN_vkResetDescriptorPool reset;
    reset = vk.resetDescriptorPool;
    vk.resetDescriptorPool = [](VkDevice d, VkDescriptorPool p, VkDescriptorPoolResetFlags flags) {
        ++resets;
        return reset(d, p, flags);
    };
    for (uniform.range = 1; uniform.range <= 4097; ++uniform.range) { resolve(); }
    check(arena.reset(vk, device, backend.resource_destroy_gen()) && resets == 2, "T10 reclaim both pools");
    const auto updates = arena.updates;
    uniform.range = 16;
    resolve();
    check(arena.updates == updates + 1, "T10 reclaimed keys cleared");
    arena.destroy(vk, device);
    vk.resetDescriptorPool = reset;
    vk.destroyDescriptorSetLayout(device, layout, nullptr);
}
} // namespace asagiri_res

int main() {
#ifdef _WIN32
    _putenv_s("ASAGIRI_PROFILE", "1");
#else
    setenv("ASAGIRI_PROFILE", "1", 1);
#endif
    combined();
    dynamic_images();
    dynamic_buffers(false);
    dynamic_buffers(true);
    persistent();
}
