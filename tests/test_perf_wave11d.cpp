// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "backend.h"
#include "record_counts.h"
#include "storage_shader.h"
#include "textured_fixture.h"

#include <cstdlib>

const asagiri_res::Backend& asagiri_test_backend(asagiri*);

namespace asagiri_res {
struct PrepareTest {
    static const RecordContext& retired(asagiri* instance) {
        asagiri_test_wait_retired(instance);
        return asagiri_test_backend(instance).record_;
    }
};
} // namespace asagiri_res

namespace {

using asagiri_res::PrepareTest;

void check(bool ok, const char* why) {
    if (!ok) { std::fprintf(stderr, "wave11d: %s\n", why); std::abort(); }
}

constexpr uint32_t kOther = kTarget + 1, kSource = kTarget + 2, kCopy = kTarget + 3;

void setup_passes(Fixture& f) {
    check(f.init(), "fixture");
    setup(f);
    observe(f.instance);
    f.textures[kOther] = f.textures[kTarget];
    f.textures[kOther].address += 0x8000;
}

void second_pass(Words& list, bool change_storage = false) {
    auto second = draw(0, kFloat);
    second[6] = kOther;
    if (change_storage) {
        second.insert(second.end() - 14, {kNvnOpBindBuffer, 32, 32, 0, 1, 1, 0, 0, kStorage + 256, 0, 16, 0});
    }
    list.insert(list.end(), second.begin(), second.end());
}

void static_sets() {
    Fixture f;
    setup_passes(f);
    auto list = draw(0, kFloat);
    second_pass(list);
    // Initialize both attachments and consume the one-time texture upload before measuring.
    check(f.submit(list), "warm static passes");
    asagiri_test_wait_retired(f.instance);
    counts = {};
    check(f.submit(list, kOther) && verify(f, 0), "static pixels");
    const auto& r = PrepareTest::retired(f.instance);
    const auto& sets = r.stage_sets;
    check(counts.begin == 2 && counts.update == 0 && sets.size() == 3, "two passes retain warm sets");
    for (size_t i : {1, 2}) {
        check(sets[i].ways[0].set && !sets[i].ways[0].uses_dynamic_image && sets[i].ways[0].layout_rev < r.image_layout_rev &&
              sets[i].ways[0].colors[0]->gva == kTargetBytes, "retained both sets from first pass");
    }

    // Force a second fragment set for the same texture. Only its SSBO changes.
    f.memory[kStorage + 256] = f.memory[kStorage];
    list = draw(0, kFloat);
    second_pass(list, true);
    check(f.submit(list, kOther) && verify(f, 0), "changed SSBO pixels");
    PrepareTest::retired(f.instance);
    check(sets.size() == 4 && sets[3].ways[0].set && !sets[3].ways[0].uses_dynamic_image &&
          sets[2].ways[0].layout_rev < sets[3].ways[0].layout_rev, "second fragment set in later pass");
    check(r.resolved_samples.size() == 2 && r.resolved_samples[1].valid && r.resolved_samples[1].is_static &&
          r.resolved_samples[1].layout_rev == sets[2].ways[0].layout_rev, "reuse resolved sample across passes");

    f.memory[kTexTable].assign(64, 0);
    check(f.submit(list), "unbound texture");
    PrepareTest::retired(f.instance);
    const auto& fallback = r.resolved_samples.at(1);
    check(fallback.is_fallback && fallback.is_static && fallback.layout_rev == sets.at(2).ways[0].layout_rev &&
          fallback.layout_rev < sets.at(3).ways[0].layout_rev, "fallback sample stays static");
}

enum class Use { Color, Depth, CopySource, Storage, StorageLayer };

void write_storage(Fixture& f, Words& list) {
    constexpr uint32_t stage = 5, program = kProgram + 1, mask = 1u << stage, image2d = 3 | (3u << 8);
    static constexpr Bindings<3> layout{
        {sizeof(asagiri_binding_layout), kVersion, stage, 0, 3, sizeof(asagiri_binding_entry), 0, 0},
        {{98, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, ASAGIRI_BINDING_IMG, 0, 72, 0, image2d},
         {99, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, ASAGIRI_BINDING_IMG, 0, 74, 0, image2d},
         {100, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, ASAGIRI_BINDING_IMG, 0, 76, 0, image2d | (1u << 4)}},
    };
    f.shaders[stage] = {sizeof(asagiri_shader), kVersion, kStorageShader, std::size(kStorageShader),
                        &layout, sizeof(layout)};
    auto& p = f.programs[program] = f.programs[kProgram];
    p.stage_mask = mask;
    p.compute_block[0] = 8;
    p.compute_block[1] = 4;
    p.compute_block[2] = 1;
    constexpr uint32_t bytes = 40 + kProgramStageRecordBytes;
    list.insert(list.end(), {kNvnOpBindProgram, 744 + bytes, 744, bytes, program, 0, 1, 0, mask, mask});
    list.resize(list.size() + 744 / 4 - 6);
    list.insert(list.end(), {kNativeVersion, bytes, program, 0, 1, mask, 1, 0, mask, 1,
                             stage, 1, 0, 0, 0, 0, 0, 8, 4, 1});
    list.resize(list.size() + bytes / 4 - 20);
    list.insert(list.end(), {kNvnOpBindImage, 144, 144, 0, stage, 0, 3, 1, 1});
    list.resize(list.size() + 144 / 4 - 5);
    list.insert(list.end(), {kNvnOpDispatch, 16, 16, 0, 1, 1, 1, 0});
}

void set_source(Fixture& f, bool depth) {
    auto& source = f.textures[kSource] = f.textures[kTarget];
    source.address = kTexture;
    f.memory[kTexture].resize(source.storage_size);
    // The TIC and the mutating operation must address the same image and pitch.
    const uint32_t dimensions[] = {kSide * 4 / 32, (1 << 23) | (kSide - 1), kSide - 1};
    auto* tic = f.memory[kTexTable].data() + 32;
    std::memcpy(tic + 12, dimensions, sizeof(dimensions));
    if (depth) {
        source.format = 0x34;
        source.depth_stencil = 1;
        const uint32_t d32 = 0x2f | (7 << 7) | (2 << 19);
        std::memcpy(tic, &d32, 4);
    }
}

void dynamic_sets(Use use) {
    Fixture f;
    setup_passes(f);
    const bool depth = use == Use::Depth;
    set_source(f, depth);
    uint32_t layer = 0;
    if (use == Use::StorageLayer) {
        // Create the array first so the storage and sampled TICs alias its second layer.
        auto& desc = f.textures[kSource];
        desc.target = 4;
        desc.depth = 2;
        desc.address -= desc.layer_stride;
        desc.storage_size *= 2;
        Words targets = draw(0, kFloat);
        targets.resize(132);
        targets[6] = kSource;
        targets.insert(targets.end(), {kNvnOpClearColor, 24, 24, 0, 0, 15, bits(1), 0, 0, bits(1)});
        check(f.submit(targets), "warm array image");
        layer = 1;
    }
    auto list = draw(0, kFloat);
    if (use == Use::CopySource) {
        f.textures[kCopy] = f.textures[kSource];
        f.textures[kCopy].address += 0x8000;
        list.insert(list.end(), {kNvnOpCopyTexture, 168, 168, 0});
        for (auto id : {kCopy, kSource}) {
            list.insert(list.end(), {id, 0, 1});
            list.resize(list.size() + 11);
        }
        list.insert(list.end(), {0, 0, 0, 0, 0, kSide, kSide, 1, 0, 0, 0, kSide, kSide, 1});
    } else if (use == Use::Storage || use == Use::StorageLayer) {
        write_storage(f, list);
    } else {
        Words targets(list.begin(), list.begin() + 132);
        const auto index = depth ? 4 + 456 / 4 : 6;
        targets[index] = kSource;
        targets[index + 2] = 1;
        list.insert(list.end(), targets.begin(), targets.end());
        if (depth) { list.insert(list.end(), {kNvnOpClearDepthStencil, 16, 16, 0, bits(1), 1, 0, 0}); }
        else { list.insert(list.end(), {kNvnOpClearColor, 24, 24, 0, 0, 15, bits(1), 0, 0, bits(1)}); }
    }
    second_pass(list);
    check(f.submit(list) && f.submit(list), "sample, transition and sample again");
    const auto& r = PrepareTest::retired(f.instance);
    const auto& sets = r.stage_sets;
    check(sets.size() == 3 && sets[1].ways[0].set && sets[2].ways[1].set && !sets[1].ways[0].uses_dynamic_image &&
          sets[2].ways[1].uses_dynamic_image, "only the fragment set uses a dynamic image");
    check(sets[1].ways[0].colors[0]->gva == kTargetBytes && sets[2].ways[1].colors[0]->gva == f.textures[kOther].address &&
          sets[2].ways[1].layout_rev > sets[1].ways[0].layout_rev, "refresh dynamic set after layout and attachment changes");
    const auto& sample = r.resolved_samples.at(1);
    check(sample.valid && !sample.is_static && sample.raw_image && sample.raw_image->gva == f.textures[kSource].address &&
          sample.layout_rev == sets[2].ways[1].layout_rev && sample.info.imageLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL &&
          sample.raw_image->layout.state(0, layer)->layout == sample.info.imageLayout, "restore readable layout");
}

void effect(void* user, const char*, asagiri_vulkan_handle command, const asagiri_target* targets, uint32_t count) {
    auto& f = *static_cast<Fixture*>(user);
    check(count == 1 && targets->image, "resolve named texture");
    auto target = targets[0];
    check(asagiri_target_acquire(f.instance, &target) == ASAGIRI_RESULT_OK &&
          target.layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, "acquire sampled image");
    VkImageMemoryBarrier b{};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = u64_to_handle<VkImage>(target.image);
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    b.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    b.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
    b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    f.ctx.vk.loader.cmdPipelineBarrier(u64_to_handle<VkCommandBuffer>(command), VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                       VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
    target.layout = b.newLayout;
    check(asagiri_target_release(f.instance, &target) == ASAGIRI_RESULT_OK, "release changed layout");
}

void named_targets() {
    Fixture f;
    f.effect = effect;
    setup_passes(f);
    set_source(f, false);
    auto first = draw(0, kFloat);
    check(f.submit(first) && f.submit(first, kSource), "present sampled image");
    const auto& r = PrepareTest::retired(f.instance);
    check(r.stage_sets.at(2).ways[0].uses_dynamic_image && !r.resolved_samples.at(1).is_static, "present target");
    // Only the callback changes layout between the draws. The second batch inherits the name.
    for (bool bind : {true, false}) {
        auto list = first;
        if (bind) { list.insert(list.end(), {kNvnOpBindTargetName, 24, 24, 0, kSource, 0, 1, 1, 'x', 0}); }
        list.insert(list.end(), {kNvnOpEffectPoint, 16, 16, 0, 1, 0, 'y', 0});
        list.insert(list.end(), first.end() - 14, first.end());
        check(f.submit(list), "draw after effect");
        PrepareTest::retired(f.instance);
        const auto& fs = r.stage_sets.at(2).ways[1];
        const auto& sample = r.resolved_samples.at(1);
        check(fs.uses_dynamic_image && !sample.is_static && fs.layout_rev > r.stage_sets[1].ways[0].layout_rev &&
              sample.raw_image->layout.state(0, 0)->layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
              "restore callback layout with unchanged attachments");
    }
}

} // namespace

int main() {
    static_sets();
    for (auto use : {Use::Color, Use::Depth, Use::CopySource, Use::Storage, Use::StorageLayer}) {
        dynamic_sets(use);
    }
    named_targets();
}
