// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "backend.h"

#include <algorithm>
#include <cstring>

namespace asagiri_res {
namespace {
constexpr uint32_t kStorageBase[] = {0x110, 0x510, 0x410, 0x210, 0x310, 0x310};

Span binding(const State& state, uint32_t stage, uint32_t kind, uint32_t slot) {
    for (const auto& b : state.bindings.buffers) {
        if (b.kind == kind && b.stage == stage && b.slot == slot) { return {b.addr, b.size}; }
    }
    return {};
}

void driver_constants(const State& state, const asagiri_op::Draw* draw, void* base, uint32_t size) {
    auto write = [&](uint32_t offset, uint32_t value) {
        if (offset + 4 <= size) { std::memcpy(static_cast<uint8_t*>(base) + offset, &value, 4); }
    };
    for (const auto& b : state.bindings.buffers) {
        if (b.slot >= 16 || b.stage > 5 || (b.stage == 5) != (draw == nullptr)) { continue; }
        if (b.kind != 1 && !(b.stage == 5 && b.kind == 0)) { continue; }
        const uint32_t offset = (b.kind == 1 ? kStorageBase[b.stage] : 0x210u) + b.slot * 16;
        write(offset, uint32_t(b.addr));
        write(offset + 4, uint32_t(b.addr >> 32));
        write(offset + 8, uint32_t(b.size));
    }
    if (draw) {
        write(0x640, draw->kind >= asagiri_vk::kDrawKindBaseVertex ? draw->base_vertex : 0);
        write(0x644, asagiri_vk::instanced(*draw) ? draw->base_instance : 0);
    }
}

VkDescriptorBufferInfo host_info(const StagingSlice& slice, uint64_t size) {
    return {slice.buffer, slice.offset, size};
}
} // namespace

bool Backend::prepare_stage(Batch& batch, Work& work, const State& state, uint32_t stage,
                            const asagiri_op::Draw* draw, std::string& error) {
    const auto& active = state.bindings.active_program[stage];
    const asagiri_objects::Identity id{ASAGIRI_OBJECT_PROGRAM, active.program, active.generation};
    if (!id.address) { error = "no bound shader for stage " + std::to_string(stage); return false; }
    if (!pin(batch, id, error)) { return false; }
    const auto& program = std::get<asagiri_program_desc>(*batch.objects.at(id));
    if (active.set_ns != program.set_ns || !(program.stage_mask & (1u << stage))) {
        error = "stale program binding";
        return false;
    }
    const asagiri_vk::ShaderKey key{id.address, id.generation, stage, active.set_ns};
    if (!shaders_.capture(key, callbacks_, user_, batch.shaders, error)) { return false; }
    auto& pass = work.stages.emplace_back();
    pass.shader = batch.shaders.at(key);
    const auto& meta = pass.shader->bindings;
    if (meta.entries.empty()) { return true; }
    ++batch.sets;
    auto allocate = [&](uint32_t size, StagingSlice& slice) {
        if (!staging.allocate(batch.plan.serial, size, 256, slice, error)) { return false; }
        std::memset(slice.mapped, 0, size);
        return true;
    };
    auto bank_span = [&](uint32_t bank) -> Span {
        if (bank == 1 && program.stage_cb_offset[stage] &&
            program.shader_base <= UINT64_MAX - program.stage_cb_offset[stage]) {
            return {program.shader_base + program.stage_cb_offset[stage], 65536};
        }
        return bank >= 3 && bank <= 17 ? binding(state, stage, 0, bank - 3) : Span{};
    };
    bool stale = false;
    auto word = [&](uint32_t bank, uint64_t index) {
        if (bank == 2 && index < 512) { return state.bindings.cb2_words[stage][index]; }
        const auto span = bank_span(bank);
        uint32_t value = 0;
        if (span.valid() && index < span.size / 4) {
            const auto address = span.address + index * 4;
            std::vector<RangeEntry> writes;
            batch.plan.owned.query_gpu_written(address, 4, writes);
            if (!writes.empty()) { stale = true; return 0u; }
            asagiri_mem::copy_from_guest_strict(callbacks_, user_, address, &value, 4);
        }
        return value;
    };
    for (const auto& entry : meta.entries) {
        if (entry.descriptor_count != 1) { error = "indexed descriptor array"; return false; }
        ++batch.counts[static_cast<VkDescriptorType>(entry.descriptor_type)];
        auto& dst = pass.descriptors.emplace_back();
        const uint32_t bank = entry.source_bank, off = entry.source_offset;
        if (entry.kind == ASAGIRI_BINDING_CB) {
            const uint32_t bytes = std::clamp((off + 15u) & ~15u, 16u, 65536u);
            auto span = bank_span(bank);
            if (span.valid()) {
                dst.device = {span.address, std::min<uint64_t>(bytes, span.size)};
            } else {
                StagingSlice slice;
                if (!allocate(bytes, slice)) { return false; }
                if (bank == 0) {
                    driver_constants(state, draw, slice.mapped, bytes);
                } else if (bank == 2) {
                    const auto& table = state.bindings.cb2_words[stage];
                    std::memcpy(slice.mapped, table, std::min<size_t>(bytes, sizeof(table)));
                }
                dst.host = host_info(slice, bytes);
            }
        } else if (entry.kind == ASAGIRI_BINDING_SSBO) {
            const uint32_t base = kStorageBase[stage];
            if (!bank && off >= base && off < base + 256) {
                dst.device = binding(state, stage, 1, (off - base) / 16);
            } else {
                const uint64_t idx = off / 4;
                const uint64_t address = word(bank, idx) | (uint64_t(word(bank, idx + 1)) << 32);
                uint32_t size = entry.aux_bank ? word(bank, idx + 2) : 0;
                if (!entry.aux_bank && address) {
                    // No explicit byte count. Restrict the binding to the contiguous mapped prefix.
                    for (uint32_t step = 1u << 24; step >= 4; step >>= 1) {
                        if (step + size <= (1u << 24) && step + size <= UINT64_MAX - address &&
                            callbacks_.memory_find(user_, address, size + step)) { size += step; }
                    }
                }
                dst.device = {address, size};
            }
            if (!dst.device.address || !dst.device.size) {
                StagingSlice slice;
                if (!allocate(256, slice)) { return false; }
                dst.host = host_info(slice, 256);
                dst.device = {};
            } else if (dst.device.address & 63u) {
                error = "unaligned storage buffer";
                return false;
            }
        } else if (entry.kind == ASAGIRI_BINDING_AUX) {
            if (entry.binding == 106) {
                if (!batch.rs.valid()) {
                    if (!allocate(32, batch.rs)) { return false; }
                    const float rs[] = {1.f, 1.f, 1.f, 0.f};
                    std::memcpy(batch.rs.mapped, rs, sizeof(rs));
                }
                dst.host = host_info(batch.rs, 32);
            } else if (entry.binding == 108) {
                if (!batch.smap.valid()) {
                    if (!allocate(256, batch.smap)) { return false; }
                    std::memset(batch.smap.mapped, 0xff, 16 * sizeof(uint32_t));
                }
                dst.host = host_info(batch.smap, 256);
            } else {
                error = "unsupported auxiliary descriptor " + std::to_string(entry.binding);
                return false;
            }
        } else if (entry.kind == ASAGIRI_BINDING_TEX) {
            const uint32_t flags = entry.aux_flags;
            uint32_t handle = word(flags & (1u << 20) ? bank : 2, off);
            if (flags & (1u << 21)) { handle |= word(entry.aux_bank, flags & 0xffff); }
            if (!prepare_texture(batch, state, dst.sample, handle, flags, error)) { return false; }
        } else {
            error = "storage image descriptors are unsupported";
            return false;
        }
        if (stale) { error = "indirect descriptor depends on GPU-written bytes"; return false; }
        if (dst.device.size && !buffers.stage(batch.plan, dst.device, callbacks_, user_, error)) { return false; }
    }
    // All input descriptors on this stage see bytes from before the draw/dispatch.
    for (size_t i = 0; i < meta.entries.size(); ++i) {
        const auto& entry = meta.entries[i];
        auto span = pass.descriptors[i].device;
        if (entry.kind == ASAGIRI_BINDING_SSBO && (entry.aux_flags & 1) && span.size &&
            !batch.plan.write(span, error)) { return false; }
    }
    return true;
}

bool Backend::allocate_pool(Batch& batch, std::string& error) {
    if (!batch.sets) { return true; }
    std::vector<VkDescriptorPoolSize> sizes;
    for (const auto& [type, count] : batch.counts) { sizes.push_back({type, count}); }
    VkDescriptorPoolCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    info.maxSets = batch.sets;
    info.poolSizeCount = static_cast<uint32_t>(sizes.size());
    info.pPoolSizes = sizes.data();
    if (vk_->createDescriptorPool(device_, &info, nullptr, &batch.pool) != VK_SUCCESS) {
        error = "vkCreateDescriptorPool failed";
        return false;
    }
    return true;
}

bool Backend::bind_sets(Batch& batch, Work& work, VkCommandBuffer cb, VkPipelineLayout layout, bool compute,
                        const Image& depth, bool& read_only, std::string& error) {
    for (auto& stage : work.stages) {
        const auto& meta = stage.shader->bindings;
        if (meta.entries.empty()) { continue; }
        VkDescriptorSetAllocateInfo alloc{};
        alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        alloc.descriptorPool = batch.pool;
        alloc.descriptorSetCount = 1;
        alloc.pSetLayouts = &stage.shader->set_layout;
        VkDescriptorSet set{};
        if (vk_->allocateDescriptorSets(device_, &alloc, &set) != VK_SUCCESS) {
            error = "vkAllocateDescriptorSets failed";
            return false;
        }
        std::vector<VkWriteDescriptorSet> writes(meta.entries.size());
        std::vector<VkDescriptorImageInfo> images(writes.size());
        for (size_t i = 0; i < writes.size(); ++i) {
            const auto& e = meta.entries[i];
            auto& binding = stage.descriptors[i];
            auto& write = writes[i];
            write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            write.dstSet = set;
            write.dstBinding = e.binding;
            write.descriptorType = static_cast<VkDescriptorType>(e.descriptor_type);
            write.descriptorCount = 1;
            if (e.kind == ASAGIRI_BINDING_TEX) {
                if (!sampled(batch, cb, binding.sample, depth, read_only, images[i], error)) { return false; }
                write.pImageInfo = &images[i];
            } else {
                const auto span = binding.device;
                if (span.size) {
                    auto buffer = buffers.resolve(span);
                    if (!buffer) { error = "missing descriptor buffer"; return false; }
                    binding.host = {buffer->buffer, span.address - buffer->start, span.size};
                    if (e.kind == ASAGIRI_BINDING_CB && ((span.address & 255) || span.size < e.source_offset)) {
                        // The source can contain a prior GPU update. Copy on-device and pad a short binding with zeros.
                        const uint32_t bytes = std::clamp((e.source_offset + 15u) & ~15u, 16u, 65536u);
                        auto aligned = buffers.scratch(batch.plan, bytes, error);
                        if (!aligned) { return false; }
                        memory_barrier(*vk_, cb);
                        if (span.size < bytes) {
                            vk_->cmdFillBuffer(cb, aligned->buffer, 0, bytes, 0);
                            memory_barrier(*vk_, cb);
                        }
                        const VkBufferCopy copy{binding.host.offset, 0, span.size};
                        vk_->cmdCopyBuffer(cb, buffer->buffer, aligned->buffer, 1, &copy);
                        memory_barrier(*vk_, cb);
                        binding.host = {aligned->buffer, 0, bytes};
                    }
                }
                write.pBufferInfo = &binding.host;
            }
        }
        vk_->updateDescriptorSets(device_, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
        const auto point = compute ? VK_PIPELINE_BIND_POINT_COMPUTE : VK_PIPELINE_BIND_POINT_GRAPHICS;
        vk_->cmdBindDescriptorSets(cb, point, layout, meta.header.descriptor_set, 1, &set, 0, nullptr);
    }
    return true;
}

} // namespace asagiri_res
