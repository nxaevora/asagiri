// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "backend.h"

#include <algorithm>
#include <cstring>

namespace asagiri_res {
namespace {

// One descriptor set per chunk. This keeps both SSBO ranges and dispatch counts
// inside Vulkan's portable limits even for a large guest vertex pool.
constexpr VkDeviceSize kScaleChunk = 16ull << 20;
constexpr uint32_t kGroupBytes = 128 * sizeof(uint32_t);

// Generated with glslangValidator -Os -g0 -V scale.comp
// #version 450
// layout(local_size_x = 128) in;
// layout(std430, binding = 0) buffer Stream { uint words[]; };
// layout(binding = 1) uniform Mode { uint is_signed; };
// void main() {
//     uint i = gl_GlobalInvocationID.x;
//     if (i >= words.length()) return;
//     uint word = words[i];
//     words[i] = floatBitsToUint(is_signed != 0 ? float(int(word)) : float(word));
// }
constexpr uint32_t kScaleShader[] = {
    0x7230203, 0x10000, 0x8000b, 0x43, 0x0, 0x20011, 0x1, 0x6000b, 0x1, 0x4c534c47, 0x6474732e, 0x3035342e,
    0x0, 0x3000e, 0x0, 0x1, 0x6000f, 0x5, 0x4, 0x6e69616d, 0x0, 0xb, 0x60010, 0x4,
    0x11, 0x80, 0x1, 0x1, 0x40047, 0xb, 0xb, 0x1c, 0x40047, 0x11, 0x6, 0x4,
    0x30047, 0x12, 0x3, 0x50048, 0x12, 0x0, 0x23, 0x0, 0x40047, 0x14, 0x21, 0x0,
    0x40047, 0x14, 0x22, 0x0, 0x30047, 0x25, 0x2, 0x50048, 0x25, 0x0, 0x23, 0x0,
    0x40047, 0x27, 0x21, 0x1, 0x40047, 0x27, 0x22, 0x0, 0x40047, 0x3b, 0xb, 0x19,
    0x20013, 0x2, 0x30021, 0x3, 0x2, 0x40015, 0x6, 0x20, 0x0, 0x40017, 0x9, 0x6,
    0x3, 0x40020, 0xa, 0x1, 0x9, 0x4003b, 0xa, 0xb, 0x1, 0x4002b, 0x6, 0xc,
    0x0, 0x40020, 0xd, 0x1, 0x6, 0x3001d, 0x11, 0x6, 0x3001e, 0x12, 0x11, 0x40020,
    0x13, 0x2, 0x12, 0x4003b, 0x13, 0x14, 0x2, 0x40015, 0x16, 0x20, 0x1, 0x20014,
    0x19, 0x4002b, 0x16, 0x1f, 0x0, 0x40020, 0x21, 0x2, 0x6, 0x3001e, 0x25, 0x6,
    0x40020, 0x26, 0x2, 0x25, 0x4003b, 0x26, 0x27, 0x2, 0x30016, 0x2b, 0x20, 0x4002b,
    0x6, 0x39, 0x80, 0x4002b, 0x6, 0x3a, 0x1, 0x6002c, 0x9, 0x3b, 0x39, 0x3a,
    0x3a, 0x50036, 0x2, 0x4, 0x0, 0x3, 0x200f8, 0x5, 0x300f7, 0x3c, 0x0, 0x300fb,
    0xc, 0x3d, 0x200f8, 0x3d, 0x50041, 0xd, 0xe, 0xb, 0xc, 0x4003d, 0x6, 0xf,
    0xe, 0x50044, 0x6, 0x15, 0x14, 0x0, 0x4007c, 0x16, 0x17, 0x15, 0x4007c, 0x6,
    0x18, 0x17, 0x500ae, 0x19, 0x1a, 0xf, 0x18, 0x300f7, 0x1c, 0x0, 0x400fa, 0x1a,
    0x1b, 0x1c, 0x200f8, 0x1b, 0x200f9, 0x3c, 0x200f8, 0x1c, 0x60041, 0x21, 0x22, 0x14,
    0x1f, 0xf, 0x4003d, 0x6, 0x23, 0x22, 0x50041, 0x21, 0x28, 0x27, 0x1f, 0x4003d,
    0x6, 0x29, 0x28, 0x500ab, 0x19, 0x2a, 0x29, 0xc, 0x300f7, 0x2f, 0x0, 0x400fa,
    0x2a, 0x2e, 0x33, 0x200f8, 0x2e, 0x4007c, 0x16, 0x31, 0x23, 0x4006f, 0x2b, 0x32,
    0x31, 0x200f9, 0x2f, 0x200f8, 0x33, 0x40070, 0x2b, 0x35, 0x23, 0x200f9, 0x2f, 0x200f8,
    0x2f, 0x700f5, 0x2b, 0x42, 0x32, 0x2e, 0x35, 0x33, 0x4007c, 0x6, 0x37, 0x42,
    0x3003e, 0x22, 0x37, 0x200f9, 0x3c, 0x200f8, 0x3c, 0x100fd, 0x10038,
};

} // namespace

bool Backend::prepare_vertex(Batch& batch, const asagiri_vk::VertexLayoutKey& layout, uint32_t mask,
                             const asagiri_vk::BufferBinding& binding, std::string& error) {
    using namespace asagiri_vk;
    bool used = false, convert[2]{};
    for (uint32_t i = 0; i < layout.attrib_count; ++i) {
        const auto& attr = layout.attribs[i];
        if (!(mask & (1u << i)) || !attr.enabled || attr.stream_index != binding.slot) { continue; }
        used = true;
        const auto scale = vertex_scale(attr.format_index);
        if (scale != VertexScale::None) { convert[scale == VertexScale::Signed] = true; }
    }
    if (!used) { return true; }
    if (!buffers.stage(batch.plan, {binding.addr, binding.size}, "vertex", callbacks_, user_, error)) { return false; }
    for (uint32_t mode = 0; mode < 2; ++mode) {
        if (!convert[mode]) { continue; }
        auto& param = batch.scale_modes[mode];
        if (!param.valid()) {
            if (!staging.allocate(batch.plan.serial, 16, 256, param, error)) { return false; }
            std::memcpy(param.mapped, &mode, sizeof(mode));
        }
        const auto chunks = static_cast<uint32_t>(1 + (binding.size - 1) / kScaleChunk);
        batch.sets += chunks;
        batch.counts[VK_DESCRIPTOR_TYPE_STORAGE_BUFFER] += chunks;
        batch.counts[VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER] += chunks;
    }
    return true;
}

bool Backend::scale_vertex(Batch& batch, VkCommandBuffer cb, asagiri_vk::VertexScale scale, VkDeviceSize size,
                           VkBuffer& vertex, VkDeviceSize& offset, std::string& error) {
    using namespace asagiri_vk;
    if (!scale_shader_) {
        auto shader = std::make_shared<CachedShader>();
        shader->key.stage = 5;
        shader->stage = VK_SHADER_STAGE_COMPUTE_BIT;
        shader->bindings.entries = {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, ASAGIRI_BINDING_SSBO, 0, 0, 0, 0},
            {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, ASAGIRI_BINDING_CB, 0, 0, 0, 0},
        };
        shader->spirv.assign(std::begin(kScaleShader), std::end(kScaleShader));
        scale_shader_ = std::move(shader);
    }
    VkPipelineLayout layout{};
    VkPipeline pipeline{};
    if (!shaders_.compute_pipeline(scale_shader_, layout, pipeline, error)) { return false; }

    // Snapshot after prior GPU writes. Convert all complete words in a private stream,
    // so interleaved native attributes still fetch their original bytes.
    const auto scratch = buffers.scratch(batch.plan, size, error);
    if (!scratch) { return false; }
    const VkBufferCopy copy{offset, 0, size};
    memory_barrier(*vk_, cb);
    vk_->cmdCopyBuffer(cb, vertex, scratch->buffer, 1, &copy);
    memory_barrier(*vk_, cb);
    vk_->cmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    const auto& mode = batch.scale_modes[scale == VertexScale::Signed];
    for (VkDeviceSize base = 0; base < size; base += kScaleChunk) {
        const VkDeviceSize bytes = std::min(kScaleChunk, size - base);
        VkDescriptorSetAllocateInfo alloc{};
        alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        alloc.descriptorPool = batch.pool;
        alloc.descriptorSetCount = 1;
        alloc.pSetLayouts = &scale_shader_->set_layout;
        VkDescriptorSet set{};
        if (vk_->allocateDescriptorSets(device_, &alloc, &set) != VK_SUCCESS) {
            error = "vertex conversion descriptor allocation failed";
            return false;
        }
        const VkDescriptorBufferInfo info[] = {{scratch->buffer, base, bytes}, {mode.buffer, mode.offset, mode.size}};
        VkWriteDescriptorSet writes[2]{};
        for (uint32_t i = 0; i < 2; ++i) {
            auto& write = writes[i];
            write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            write.dstSet = set;
            write.dstBinding = i;
            write.descriptorCount = 1;
            write.descriptorType = i ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            write.pBufferInfo = &info[i];
        }
        vk_->updateDescriptorSets(device_, 2, writes, 0, nullptr);
        vk_->cmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
        vk_->cmdDispatch(cb, static_cast<uint32_t>((bytes + kGroupBytes - 1) / kGroupBytes), 1, 1);
    }
    memory_barrier(*vk_, cb);
    vertex = scratch->buffer;
    offset = 0;
    return true;
}

} // namespace asagiri_res
