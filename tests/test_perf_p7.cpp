// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "backend.h"
#include "textured_fixture.h"

#include <cstdlib>

namespace {
using namespace asagiri_res;

void check(bool ok, const char* why) {
    if (!ok) { std::fprintf(stderr, "perf_p7: %s\n", why); std::exit(1); }
}

unsigned textures, samplers;
constexpr uint32_t replacement = kTexture + 4096;
bool replace_tic;

void* lookup(void* user, uint64_t address, uint64_t size) {
    auto* bytes = Fixture::find(user, address, size);
    if (address >= kTexTable && address < kTexTable + 160) {
        ++textures;
        // Expose the updated guest descriptor on the first lookup following the pool write.
        if (replace_tic && textures == 2 && bytes && size == 32) {
            std::memcpy(static_cast<uint8_t*>(bytes) + 4, &replacement, 4);
        }
    }
    if (address >= kSamplerTable && address < kSamplerTable + 160) { ++samplers; }
    return bytes;
}

void samples() {
    Fixture f;
    check(f.init(nullptr, Fixture::ready, lookup), "fixture");
    setup(f);
    for (auto pool : {kTexPool, kSamplerPool}) {
        auto& desc = f.pools[pool];
        desc.entry_count = 5;
        desc.byte_size = 160;
        auto& bytes = f.memory[desc.gpu_address];
        bytes.resize(160);
        for (unsigned i = 2; i <= 4; ++i) { std::memcpy(bytes.data() + i * 32, bytes.data() + 32, 32); }
    }
    auto list = draw(0, kFloat);
    Words indexed(list.end() - 14, list.end());
    list.resize(list.size() - indexed.size());
    for (unsigned i = 0; i < 200; ++i) {
        const unsigned id = 1 + i % 4;
        list.insert(list.end(), {kNvnOpBindTexture, 24, 24, 0, 1, 0, (id << 20) | id, 0, 0, 0});
        list.insert(list.end(), indexed.begin(), indexed.end());
    }
    check(f.submit(list, kTarget) && verify(f, 0), "repeated samples");
    check(textures == 4 && samplers == 4, "four TIC/TSC pairs across 200 draws");

    textures = samplers = 0;
    replace_tic = true;
    f.memory[replacement].assign(64, 255);
    list = draw(0, kFloat);
    list.insert(list.end(), {kNvnOpClearBuffer, 24, 24, 0, kTexTable + 36, 0, 4, 0, replacement, 0});
    list.insert(list.end(), indexed.begin(), indexed.end());
    check(f.submit(list, kTarget) && textures == 2 && samplers == 2, "pool write requires fresh descriptors");
    check(std::all_of(f.pixels.begin(), f.pixels.end(), [](uint8_t b) { return b == 255; }), "updated TIC pixels");
}

void descriptors() {
    VulkanLoader vk;
    static uintptr_t next;
    vk.createDescriptorPool = [](VkDevice, const VkDescriptorPoolCreateInfo*, const VkAllocationCallbacks*,
                                 VkDescriptorPool* out) { *out = u64_to_handle<VkDescriptorPool>(1); return VK_SUCCESS; };
    vk.allocateDescriptorSets = [](VkDevice, const VkDescriptorSetAllocateInfo*, VkDescriptorSet* out) {
        *out = u64_to_handle<VkDescriptorSet>(++next);
        return VK_SUCCESS;
    };
    vk.updateDescriptorSets = [](VkDevice, uint32_t, const VkWriteDescriptorSet*, uint32_t, const VkCopyDescriptorSet*) {};
    DescriptorPoolArena arena;
    VkDescriptorBufferInfo buffer{u64_to_handle<VkBuffer>(1), 0, 256};
    VkDescriptorImageInfo image{u64_to_handle<VkSampler>(2), u64_to_handle<VkImageView>(3), VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet writes[2]{};
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    writes[0].descriptorCount = 1;
    writes[0].pBufferInfo = &buffer;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[1].descriptorCount = 1;
    writes[1].dstBinding = 1;
    writes[1].pImageInfo = &image;
    auto resolve = [&](unsigned layout = 1) {
        VkDescriptorSet set{};
        std::string error;
        check(arena.resolve(vk, {}, u64_to_handle<VkDescriptorSetLayout>(layout), writes, set, error), "resolve");
        return set;
    };
    const auto first = resolve();
    check(first == resolve() && first != resolve(2), "layout and identical keys");
    auto change = [&](auto& field, auto value) {
        const auto old = field;
        field = value;
        check(resolve() != first, "single field must distinguish descriptor keys");
        field = old;
    };
    change(buffer.offset, 256);
    change(buffer.range, 512);
    change(buffer.buffer, u64_to_handle<VkBuffer>(2));
    change(image.imageView, u64_to_handle<VkImageView>(4));
    change(image.sampler, u64_to_handle<VkSampler>(5));
    change(image.imageLayout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    check(first == resolve(), "original descriptor still cached");
}

void profile() {
    using namespace std::chrono_literals;
    check(!Profile::enabled(nullptr) && !Profile::enabled("0") && !Profile::enabled("10") && Profile::enabled("1"),
          "strict opt in");
    Profile p;
    std::string line;
    auto log = [](void* user, asagiri_log_level level, const char* text) {
        check(level == ASAGIRI_LOG_INFO, "info level");
        *static_cast<std::string*>(user) = text;
    };
    p.prep_stage = 6000;
    p.prep_total = 9000;
    p.submit_commit = 11000;
    p.decode = 5000;
    p.draws = 24;
    p.memo_hit = 12;
    p.hash_bytes = 4096;
    p.clean_skip_bytes = 8192;
    p.clean_fast_bytes = 4096;
    p.span_hits = 6;
    p.rec_passes = 4;
    p.rb_wait = 7000;
    p.rb_copy = 11000;
    p.rb_calls = 3;
    p.rb_entries = 9;
    p.rb_bytes = 5120;
    p.rb_inline = 2;
    p.complete(true, p.start + 4999ms, log, &line);
    check(line.empty(), "no early report");
    p.complete(true, p.start + 5s, log, &line);
    check(line.contains("rb_wait_us=3.5 rb_copy_us=5.5 rb_calls=1.5 rb_entries=4.5 rb_kb=2.5 rb_inline=1.0") &&
          !p.rb_wait && !p.rb_copy && !p.rb_calls && !p.rb_entries && !p.rb_bytes && !p.rb_inline, "readback averages and reset");
    check(line.contains("prep_stage_us=3.0 prep_total_us=4.5 submit_commit_us=5.5") &&
          !p.prep_stage && !p.prep_total && !p.submit_commit, "preparation averages and reset");
    check(line.contains("memo=6.0/0.0 rec_set=0.0/0.0 hash_kb=2.0 up_kb=0.0 vk_upd=0.0 passes=2.0") &&
          line.contains("clean_skip_kb=4.0 span_hit=3.0 clean_fast_kb=2.0") &&
          !p.clean_fast_bytes && !p.clean_skip_bytes && !p.span_hits &&
          !p.memo_hit && !p.hash_bytes && !p.rec_passes, "batch counters");
    check(line.starts_with("ASAGIRI_PROFILE frames=2 decode_us=2.5") && line.contains("draws=12.0") &&
          !p.draws && !p.decode && !p.frames, "five second averages and reset");
}
} // namespace

int main() {
    profile();
    descriptors();
    samples();
}
