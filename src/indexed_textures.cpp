// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors

#include "backend.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <map>

namespace asagiri_res {
namespace {

// The translated program shares one compact texture array among all indexed tables in its stage.
constexpr uint32_t kTableSize = 256;
constexpr uint32_t kMaxTables = 10;
constexpr uint32_t kShadow = 1u << 19;

VkImageViewType indexed_type(uint32_t flags) {
    constexpr VkImageViewType types[] = {
        VK_IMAGE_VIEW_TYPE_1D, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_VIEW_TYPE_3D, VK_IMAGE_VIEW_TYPE_CUBE,
        VK_IMAGE_VIEW_TYPE_1D_ARRAY, VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_IMAGE_VIEW_TYPE_3D, VK_IMAGE_VIEW_TYPE_CUBE_ARRAY,
    };
    return types[(flags >> 16) & 7];
}

uint64_t bank_bytes(const Batch& batch, const Stage& stage, const State& state, uint32_t bank) {
    const auto& key = stage.shader->key;
    if (bank == 1) {
        const auto it = batch.objects.find({ASAGIRI_OBJECT_PROGRAM, key.program, key.generation});
        if (it == batch.objects.end()) { return 0; }
        const auto& program = std::get<asagiri_program_desc>(*it->second);
        return program.stage_cb_offset[key.stage] ? 65536 : 0;
    }
    if (bank == 2) { return sizeof(state.bindings.cb2_words[0]); }
    if (bank < 3 || bank > 17) { return 0; }
    const auto* b = state.bindings.find_buffer(0, key.stage, bank - 3);
    return b && b->addr ? std::min<uint64_t>(b->size, 65536) : 0;
}

bool active_attachment(const Batch& batch, const State& state, uint64_t address) {
    auto matches = [&](const asagiri_op::Target& target) {
        if (!target.texture) { return false; }
        const auto it = batch.objects.find({ASAGIRI_OBJECT_TEXTURE, target.texture, target.generation});
        if (it == batch.objects.end()) { return false; }
        const auto& desc = std::get<asagiri_texture_desc>(*it->second);
        return address == desc.address || (address > desc.address && address - desc.address < desc.storage_size);
    };
    if (matches(state.framebuffer.depth)) { return true; }
    for (uint32_t i = 0; i < state.framebuffer.count; ++i) {
        if (matches(state.framebuffer.color[i])) { return true; }
    }
    return false;
}

} // namespace

bool Backend::prepare_indexed(Batch& batch, Stage& stage, const State& state,
                              const std::function<uint32_t(uint32_t, uint64_t)>& word, std::string& error) {
    const auto& tables = stage.shader->bindings.indexed_tables;
    if (tables.empty()) { return true; }
    if (tables.size() > kMaxTables) {
        error = "too many indexed texture tables";
        return false;
    }
    const auto flags = tables.front().aux_flags;
    const bool shadow = flags & kShadow;
    const auto type = indexed_type(flags);
    std::array<uint32_t, kMaxTables * kTableSize> map{};
    std::array<uint32_t, kTableSize> funcs;
    funcs.fill(VK_COMPARE_OP_LESS_OR_EQUAL | 8u);
    stage.table.append(batch.indexed_samples, kTableSize);
    if (shadow) { stage.shadows.append(batch.indexed_samples, kTableSize); }
    for (auto& sample : stage.table.view(batch.indexed_samples)) { sample.shader_type = sample.type = type; }
    for (auto& sample : stage.shadows.view(batch.indexed_samples)) {
        sample.shader_type = sample.type = type;
        sample.shadow = true;
    }

    // Index zero can name a real descriptor. Reserve a separate null entry only for out-of-range reads.
    std::map<uint64_t, uint32_t> slots;
    constexpr uint64_t missing = UINT64_MAX;
    for (size_t table = 0; table < tables.size(); ++table) {
        const auto& entry = tables[table];
        const auto bank = entry.source_bank & 31u;
        const auto size = bank_bytes(batch, stage, state, bank);
        const auto shift = entry.aux_flags >> 28;
        for (uint32_t k = 0; k < kTableSize; ++k) {
            const uint64_t at = uint64_t(entry.source_offset) * 4 + (uint64_t(k) << shift);
            uint64_t handle = missing;
            if (at + 4 <= size) {
                const uint32_t bits = (at & 3u) * 8;
                uint32_t value = word(bank, at / 4) >> bits;
                if (bits) { value |= word(bank, at / 4 + 1) << (32 - bits); }
                handle = value;
            }
            const auto [it, inserted] = slots.try_emplace(handle, static_cast<uint32_t>(slots.size()));
            const auto id = it->second;
            if (id >= kTableSize) {
                error = "indexed texture tables exceed 256 unique descriptors";
                return false;
            }
            map[table * kTableSize + k] = id;
            if (!inserted || handle == missing) { continue; }
            Sample sample;
            if (!prepare_texture(batch, state, sample, static_cast<uint32_t>(handle), flags, error)) { return false; }
            const auto& tic = sample.tic;
            if (!tic.tic0 || !tic.gva || sample.type != type || active_attachment(batch, state, tic.gva)) { continue; }
            const auto format = asagiri_tex::map_tic_format(tic.tic0, tic.srgb, true);
            const bool depth = (format.aspect & VK_IMAGE_ASPECT_DEPTH_BIT) && !tic.reads_stencil;
            if (shadow) {
                if (format.kind == asagiri_tex::FormatKind::Uint || format.kind == asagiri_tex::FormatKind::Sint ||
                    tic.reads_stencil) {
                    continue;
                }
                funcs[id] = sample.sampler.compare_op | (depth ? 8u : 0u);
            }
            if (shadow && depth) {
                stage.shadows.view(batch.indexed_samples)[id] = std::move(sample);
            } else {
                sample.shadow = false;
                sample.sampler.compare_enable = 0;
                stage.table.view(batch.indexed_samples)[id] = std::move(sample);
            }
        }
    }
    auto upload = [&](const auto& data, StagingSlice& slice) {
        if (!staging.allocate(batch.plan.serial, sizeof(data), 256, slice, error)) { return false; }
        std::memcpy(slice.mapped, data.data(), sizeof(data));
        return true;
    };
    return upload(map, stage.texmap) && (!shadow || upload(funcs, stage.funcs));
}

bool Backend::bind_indexed(Batch& batch, Stage& stage, VkCommandBuffer cb, const Image& depth, bool& read_only,
                           std::span<const Image> attachments, uint8_t& color_general_mask,
                           std::vector<VkDescriptorImageInfo>& colors, std::vector<VkDescriptorImageInfo>& shadows,
                           std::string& error) {
    auto bind = [&](std::span<Sample> table, std::vector<VkDescriptorImageInfo>& infos) {
        infos.resize(table.size());
        VkDescriptorImageInfo fallback{};
        for (size_t i = 0; i < table.size(); ++i) {
            auto& sample = table[i];
            if (!sample.tic.gva) {
                if (!fallback.imageView && !sampled(batch, cb, sample, depth, read_only, attachments, color_general_mask, fallback, error)) {
                    return false;
                }
                infos[i] = fallback;
            } else if (!sampled(batch, cb, sample, depth, read_only, attachments, color_general_mask, infos[i], error)) {
                return false;
            }
        }
        return true;
    };
    return bind(stage.table.view(batch.indexed_samples), colors) && bind(stage.shadows.view(batch.indexed_samples), shadows);
}

} // namespace asagiri_res
