// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors

#include "backend.h"

#include <algorithm>
#include <array>
#include <cstring>

namespace asagiri_res {
namespace {

constexpr uint32_t kShadow = 1u << 19;

VkImageViewType indexed_type(uint32_t flags) {
    constexpr VkImageViewType types[] = {
        VK_IMAGE_VIEW_TYPE_1D, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_VIEW_TYPE_3D, VK_IMAGE_VIEW_TYPE_CUBE,
        VK_IMAGE_VIEW_TYPE_1D_ARRAY, VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_IMAGE_VIEW_TYPE_3D, VK_IMAGE_VIEW_TYPE_CUBE_ARRAY,
    };
    return types[(flags >> 16) & 7];
}

Span indexed_bank(const Batch& batch, const Stage& stage, const State& state, uint32_t bank) {
    const auto& key = stage.shader->key;
    if (bank == 1) {
        const auto it = batch.objects.find({ASAGIRI_OBJECT_PROGRAM, key.program, key.generation});
        if (it == batch.objects.end()) { return {}; }
        const auto& program = std::get<asagiri_program_desc>(*it->second);
        const auto off = program.stage_cb_offset[key.stage];
        if (!off) { return {}; }
        return {program.shader_base <= UINT64_MAX - off ? program.shader_base + off : 0, 65536};
    }
    if (bank == 2) { return {0, sizeof(state.bindings.cb2_words[0])}; }
    if (bank < 3 || bank > 17) { return {}; }
    const auto* b = state.bindings.find_buffer(0, key.stage, bank - 3);
    return b && b->addr ? Span{b->addr, std::min<uint64_t>(b->size, 65536)} : Span{};
}

} // namespace

bool Backend::prepare_indexed(Batch& batch, Stage& stage, const State& state,
                              const std::function<uint32_t(uint32_t, uint64_t)>& word, std::string& error) {
    BatchTimer timer(batch.plan.profile != nullptr, batch.prof_stage_indexed_ticks);
    const auto& tables = stage.shader->bindings.indexed_tables;
    if (tables.empty()) { return true; }
    if (tables.size() > IndexedScratch::kMaxTables) {
        error = "too many indexed texture tables";
        return false;
    }
    std::array<Span, asagiri_op::kMaxRenderTargets + 1> active;
    size_t count = 0;
    auto remember = [&](const asagiri_op::Target& target) {
        if (!target.texture) { return; }
        const auto it = batch.objects.find({ASAGIRI_OBJECT_TEXTURE, target.texture, target.generation});
        if (it == batch.objects.end()) { return; }
        const auto& desc = std::get<asagiri_texture_desc>(*it->second);
        active[count++] = {desc.address, desc.storage_size};
    };
    remember(state.framebuffer.depth);
    for (uint32_t i = 0; i < state.framebuffer.count; ++i) { remember(state.framebuffer.color[i]); }
    auto active_attachment = [&](uint64_t address) {
        for (size_t i = 0; i < count; ++i) {
            const auto span = active[i];
            if (address == span.address || (address > span.address && address - span.address < span.size)) { return true; }
        }
        return false;
    };

    if (batch.indexed_stages.size() >= UINT32_MAX) { throw std::bad_alloc(); }
    stage.indexed_stage = uint32_t(batch.indexed_stages.size());
    auto& indexed = batch.indexed_stages.emplace_back();
    const auto flags = tables.front().aux_flags;
    const bool shadow = flags & kShadow;
    const auto type = indexed_type(flags);
    // All indexed tables in the stage share one compact texture array.
    constexpr uint32_t kTableSize = IndexedScratch::kTableSize;
    if (!indexed_scratch_) { indexed_scratch_ = std::make_unique<IndexedScratch>(); }
    auto& map = indexed_scratch_->map;
    map.fill(0);
    std::array<uint32_t, kTableSize> funcs;
    funcs.fill(VK_COMPARE_OP_LESS_OR_EQUAL | 8u);
    indexed.table.append(batch.indexed_samples, kTableSize);
    if (shadow) { indexed.shadows.append(batch.indexed_samples, kTableSize); }
    for (auto& sample : indexed.table.view(batch.indexed_samples)) { sample.shader_type = sample.type = type; }
    for (auto& sample : indexed.shadows.view(batch.indexed_samples)) {
        sample.shader_type = sample.type = type;
        sample.shadow = true;
    }

    // Index zero can name a real descriptor. Reserve a separate null entry only for out-of-range reads.
    constexpr uint64_t empty = UINT64_MAX - 1;
    auto& slots = indexed_scratch_->slots;
    slots.fill({empty, 0});
    uint32_t used = 0;
    constexpr uint64_t missing = UINT64_MAX;
    for (size_t table = 0; table < tables.size(); ++table) {
        const auto& entry = tables[table];
        const auto bank = entry.source_bank & 31u;
        const auto span = indexed_bank(batch, stage, state, bank);
        const auto size = span.size;
        const auto shift = entry.aux_flags >> 28;
        const auto base = uint64_t(entry.source_offset) * 4;
        const uint8_t* slice = nullptr;
        if (span.valid() && !(size & 3) && base < size) {
            const auto last = base + (uint64_t(kTableSize - 1) << shift);
            const auto len = std::min(size, last + 4) - base;
            if (!batch.plan.owned.overlaps_gpu_written(span.address + base, len)) {
                slice = static_cast<const uint8_t*>(callbacks_.memory_find(user_, span.address + base, len));
            }
        }
        for (uint32_t k = 0; k < kTableSize; ++k) {
            const uint64_t at = base + (uint64_t(k) << shift);
            uint64_t handle = missing;
            if (at + 4 <= size) {
                uint32_t value;
                if (slice) {
                    std::memcpy(&value, slice + (at - base), 4);
                } else {
                    const uint32_t bits = (at & 3u) * 8;
                    value = word(bank, at / 4) >> bits;
                    if (bits) { value |= word(bank, at / 4 + 1) << (32 - bits); }
                }
                handle = value;
            }
            size_t pos = (handle * 0x9e3779b185ebca87ull) >> 55;
            while (slots[pos].key != empty && slots[pos].key != handle) { pos = (pos + 1) & (slots.size() - 1); }
            const bool inserted = slots[pos].key == empty;
            if (inserted) { slots[pos] = {handle, used++}; }
            const auto id = slots[pos].id;
            if (id >= kTableSize) {
                error = "indexed texture tables exceed 256 unique descriptors";
                return false;
            }
            map[table * kTableSize + k] = id;
            if (!inserted || handle == missing) { continue; }
            Sample sample;
            if (!prepare_texture(batch, state, sample, static_cast<uint32_t>(handle), flags, error)) { return false; }
            const auto& tic = sample.tic;
            if (!tic.tic0 || !tic.gva || sample.type != type || active_attachment(tic.gva)) { continue; }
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
                indexed.shadows.view(batch.indexed_samples)[id] = std::move(sample);
            } else {
                sample.shadow = false;
                sample.sampler.compare_enable = 0;
                indexed.table.view(batch.indexed_samples)[id] = std::move(sample);
            }
        }
    }
    auto upload = [&](const auto& data, StagingSlice& slice) {
        if (!staging.allocate(batch.plan.serial, sizeof(data), 256, slice, error)) { return false; }
        std::memcpy(slice.mapped, data.data(), sizeof(data));
        return true;
    };
    return upload(map, indexed.texmap) && (!shadow || upload(funcs, indexed.funcs));
}

bool Backend::bind_indexed(Batch& batch, Stage& stage, VkCommandBuffer cb, const Image& depth, bool& read_only,
                           std::span<const Image> attachments, uint8_t& color_general_mask,
                           std::vector<VkDescriptorImageInfo>& colors, std::vector<VkDescriptorImageInfo>& shadows,
                           std::string& error) {
    if (stage.indexed_stage == UINT32_MAX) { return true; }
    auto& indexed = batch.indexed_stages[stage.indexed_stage];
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
    return bind(indexed.table.view(batch.indexed_samples), colors) && bind(indexed.shadows.view(batch.indexed_samples), shadows);
}

} // namespace asagiri_res
