// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "backend.h"
#include "guest_memory.h"
#include "scale.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <type_traits>
#include <utility>

namespace asagiri_res {

void SlotStageSetCache::clear_lookup(uint64_t dgen, uint64_t tgen) {
    // Previously bound sets can still be in use in this command buffer.
    buckets.clear();
    extra_ways.clear();
    destroy_gen = dgen;
    tex_gen = tgen;
    pending_reset = true;
}

void SlotStageSetCache::reset(uint64_t dgen, uint64_t tgen, uint64_t mgen) {
    clear_lookup(dgen, tgen);
    for (auto& image : pinned_images) { image->pinned_slot_mask &= ~slot_bit; }
    for (auto& sampler : pinned_samplers) { sampler->pinned_slot_mask &= ~slot_bit; }
    pinned_images.clear();
    pinned_samplers.clear();
    memo_gen = mgen;
    pending_reset = false;
}

void DescriptorPoolArena::destroy(const VulkanLoader& vk, VkDevice device) {
    for (auto view : views) { vk.destroyBufferView(device, view, nullptr); }
    for (auto& chunk : chunks_) { vk.destroyDescriptorPool(device, chunk.pool, nullptr); }
}

void DescriptorPoolArena::invalidate(uint64_t gen) {
    if (used_) { std::fill(slots_.begin(), slots_.end(), Entry{}); }
    arena_.clear();
    used_ = 0;
    cached_destroy_gen_ = gen;
}

bool DescriptorPoolArena::reset(const VulkanLoader& vk, VkDevice device, uint64_t gen, bool* out_invalidated) {
    // Slot fence complete. A warm set remains exclusively owned by its key, so leave the
    // cursor past all such sets. Rewind only if all keys have been discarded.
    const bool had_views = !views.empty();
    for (auto view : views) { vk.destroyBufferView(device, view, nullptr); }
    views.clear();
    const bool reclaim = active_ || total_sets_ > kMaxRecycledSets;
    const bool invalidated = reclaim || had_views || cached_destroy_gen_ != gen;
    if (out_invalidated) { *out_invalidated = invalidated; }
    if (!invalidated) { return true; }
    invalidate(gen);
    if (!reclaim) {
        for (auto& [layout, stock] : stocks_) { stock.cursor = 0; }
        return true;
    }
    stocks_.clear();
    total_sets_ = 0;
    for (size_t i = 0; i < chunks_.size() && i <= active_; ++i) {
        auto& chunk = chunks_[i];
        if (vk.resetDescriptorPool(device, chunk.pool, 0) != VK_SUCCESS) { return false; }
        chunk.sets = 0;
        chunk.remaining = chunk.capacity;
    }
    active_ = 0;
    return true;
}

bool DescriptorPoolArena::allocate(const VulkanLoader& vk, VkDevice device, VkDescriptorSetLayout layout,
                                   std::span<VkWriteDescriptorSet> writes, std::span<const VkDescriptorType> singles,
                                   VkDescriptorSet& set, std::string& error) {
    auto& stock = stocks_[layout];
    if (stock.cursor < stock.sets.size()) {
        set = stock.sets[stock.cursor++];
        return true;
    }
    constexpr uint32_t max_sets = 4096;
    constexpr VkDescriptorType types[] = {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
        VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC};
    constexpr uint32_t defaults[] = {16384, 32768, 8192, 1024, 1024, 16384};
    std::array<uint32_t, std::size(types)> need{};
    for (auto& w : writes) {
        for (size_t i = 0; i < need.size(); ++i) {
            if (w.descriptorType == types[i]) { need[i] += w.descriptorCount; }
        }
    }
    for (auto type : singles) {
        for (size_t i = 0; i < need.size(); ++i) {
            if (type == types[i]) { ++need[i]; }
        }
    }
    for (;; ++active_) {
        const bool fresh = active_ == chunks_.size();
        if (fresh) {
            auto& chunk = chunks_.emplace_back();
            VkDescriptorPoolSize sizes[std::size(types)];
            for (size_t i = 0; i < need.size(); ++i) {
                chunk.remaining[i] = chunk.capacity[i] = std::max(defaults[i], need[i]);
                sizes[i] = {types[i], chunk.capacity[i]};
            }
            VkDescriptorPoolCreateInfo info{};
            info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
            info.maxSets = max_sets;
            info.poolSizeCount = std::size(types);
            info.pPoolSizes = sizes;
            if (vk.createDescriptorPool(device, &info, nullptr, &chunk.pool) != VK_SUCCESS) {
                chunks_.pop_back();
                error = "vkCreateDescriptorPool failed";
                return false;
            }
        }
        auto& chunk = chunks_[active_];
        bool fits = chunk.sets < max_sets;
        for (size_t i = 0; i < need.size(); ++i) { fits &= chunk.remaining[i] >= need[i]; }
        if (!fits) { continue; }
        VkDescriptorSetAllocateInfo alloc{};
        alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        alloc.descriptorPool = chunk.pool;
        alloc.descriptorSetCount = 1;
        alloc.pSetLayouts = &layout;
        auto result = vk.allocateDescriptorSets(device, &alloc, &set);
        if (result == VK_SUCCESS) {
            ++chunk.sets;
            stock.sets.push_back(set);
            ++stock.cursor;
            ++total_sets_;
            for (size_t i = 0; i < need.size(); ++i) { chunk.remaining[i] -= need[i]; }
            return true;
        }
        if (fresh || (result != VK_ERROR_OUT_OF_POOL_MEMORY && result != VK_ERROR_FRAGMENTED_POOL)) {
            error = "vkAllocateDescriptorSets failed";
            return false;
        }
    }
}

void DescriptorPoolArena::grow() {
    std::vector<Entry> table(std::max<size_t>(4096, slots_.size() * 2));
    const size_t mask = table.size() - 1;
    for (const auto& entry : slots_) {
        if (!entry.set) { continue; }
        size_t i = entry.hash & mask;
        while (table[i].set) { i = (i + 1) & mask; }
        table[i] = entry;
    }
    slots_.swap(table);
}

bool DescriptorPoolArena::resolve(const VulkanLoader& vk, VkDevice device, VkDescriptorSetLayout layout,
                                 std::span<VkWriteDescriptorSet> writes, uint64_t gen, VkDescriptorSet& set,
                                 std::string& error) {
    // Serialize values only. Neither stack pointers nor struct padding identify a binding.
    key_.clear();
    auto append = [&](auto value) {
        if constexpr (std::is_pointer_v<decltype(value)>) { key_.push_back(reinterpret_cast<uintptr_t>(value)); }
        else { key_.push_back(static_cast<uint64_t>(value)); }
    };
    append(layout);
    append(static_cast<uint32_t>(writes.size()));
    uint32_t total = 0;
    for (const auto& w : writes) { total += w.descriptorCount; }
    append(total);
    for (const auto& w : writes) {
        append(w.dstBinding);
        append(w.dstArrayElement);
        append(w.descriptorType);
        append(w.descriptorCount);
        for (uint32_t i = 0; i < w.descriptorCount; ++i) {
            if (w.pBufferInfo) {
                append(w.pBufferInfo[i].buffer);
                append(w.pBufferInfo[i].offset);
                append(w.pBufferInfo[i].range);
            } else if (w.pImageInfo) {
                append(w.pImageInfo[i].sampler);
                append(w.pImageInfo[i].imageView);
                append(w.pImageInfo[i].imageLayout);
            } else {
                append(w.pTexelBufferView[i]);
            }
        }
    }
    return resolve_key(vk, device, layout, writes, {}, {}, {}, gen, set, error);
}

bool DescriptorPoolArena::resolve_template(const VulkanLoader& vk, VkDevice device, VkDescriptorSetLayout layout,
                                            VkDescriptorUpdateTemplate tmpl, std::span<const DescriptorTemplateSlot> slots,
                                            std::span<const VkDescriptorType> types, uint64_t shader_uid, uint64_t gen,
                                            VkDescriptorSet& set, std::string& error) {
    // Layout bindings are sorted, but template payload order follows the shader.
    key_.resize(4 + slots.size_bytes() / sizeof(uint64_t));
    key_[0] = (uint64_t)layout;
    key_[1] = UINT64_MAX;
    // Set layouts live to shutdown. Template handles may be recycled after shader collection.
    key_[2] = shader_uid;
    key_[3] = slots.size();
    std::memcpy(key_.data() + 4, slots.data(), slots.size_bytes());
    return resolve_key(vk, device, layout, {}, tmpl, slots, types, gen, set, error);
}

bool DescriptorPoolArena::resolve_key(const VulkanLoader& vk, VkDevice device, VkDescriptorSetLayout layout,
                                     std::span<VkWriteDescriptorSet> writes, VkDescriptorUpdateTemplate tmpl,
                                     std::span<const DescriptorTemplateSlot> slots, std::span<const VkDescriptorType> types,
                                     uint64_t gen, VkDescriptorSet& set, std::string& error) {
    // Eviction can happen mid-command-buffer. Never rewind stocks until the slot retires.
    if (cached_destroy_gen_ != gen) { invalidate(gen); }
    if (used_ * 2 >= slots_.size()) { grow(); }
    uint64_t hash = 0x9e3779b97f4a7c15ull;
    for (auto word : key_) {
        hash = (hash ^ word) * 0x9e3779b185ebca87ull;
        hash ^= hash >> 29;
    }
    hash = (hash ^ (hash >> 30)) * 0xbf58476d1ce4e5b9ull;
    hash = (hash ^ (hash >> 27)) * 0x94d049bb133111ebull;
    hash ^= hash >> 31;
    const size_t mask = slots_.size() - 1;
    size_t i = hash & mask;
    while (slots_[i].set) {
        const auto& entry = slots_[i];
        if (entry.hash == hash && entry.length == key_.size() &&
            std::equal(key_.begin(), key_.end(), arena_.begin() + entry.offset)) {
            set = entry.set;
            return true;
        }
        i = (i + 1) & mask;
    }
    if (!allocate(vk, device, layout, writes, types, set, error)) { return false; }
    ++updates;
    if (tmpl) {
        vk.updateDescriptorSetWithTemplate(device, set, tmpl, slots.data());
    } else {
        for (auto& w : writes) { w.dstSet = set; }
        vk.updateDescriptorSets(device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
    }
    const auto offset = arena_.size();
    arena_.insert(arena_.end(), key_.begin(), key_.end());
    slots_[i] = {hash, offset, key_.size(), set};
    ++used_;
    return true;
}

namespace {
constexpr uint32_t kSharedBinding = 1u << 22;
constexpr uint32_t kRs = 106, kFmt = 107, kSmap = 108;
constexpr uint32_t kArray = 117, kFuncs = 118, kDepth = 119, kMap = 120;
constexpr uint32_t kTexFirst = 34, kTexLimit = 98;
using asagiri_vk::kStorageBase;

Span binding(const State& state, uint32_t stage, uint32_t kind, uint32_t slot) {
    if (const auto* b = state.bindings.find_buffer(kind, stage, slot)) { return {b->addr, b->size}; }
    return {};
}

bool no_gfx_ssbos(const asagiri_vk::BindingTable& b) {
    return !(b.ssbo_mask[0] | b.ssbo_mask[1] | b.ssbo_mask[2] | b.ssbo_mask[3] | b.ssbo_mask[4]);
}

// Check the same offsets as driver_constants. CB lengths are rounded to 16 bytes.
bool driver_zero_in_range(const State& state, const asagiri_op::Draw* draw, uint32_t bytes) {
    const auto& b = state.bindings;
    auto outside = [bytes](uint32_t mask, uint32_t start) {
        return !mask || start + 16u * std::countr_zero(mask) >= bytes;
    };
    if (!draw) { return outside(b.ssbo_mask[5], kStorageBase[5]) && outside(b.ubo_mask[5], 0x210); }
    if (bytes > 0x640 && draw->kind >= asagiri_vk::kDrawKindBaseVertex && draw->base_vertex) { return false; }
    if (bytes > 0x644 && asagiri_vk::instanced(*draw) && draw->base_instance) { return false; }
    for (unsigned i = 0; i < 5; ++i) {
        if (!outside(b.ssbo_mask[i], kStorageBase[i])) { return false; }
    }
    return true;
}

void driver_constants(const State& state, const asagiri_op::Draw* draw, void* base, uint32_t size) {
    auto write = [&](uint32_t offset, uint32_t value) {
        if (offset + 4 <= size) { std::memcpy(static_cast<uint8_t*>(base) + offset, &value, 4); }
    };
    auto emit = [&](unsigned mask, const asagiri_vk::HotBufferSlot* slots, uint32_t start) {
        for (; mask; mask &= mask - 1) {
            const auto slot = std::countr_zero(mask);
            const auto& b = slots[slot];
            const auto offset = start + slot * 16;
            write(offset, uint32_t(b.addr));
            write(offset + 4, uint32_t(b.addr >> 32));
            write(offset + 8, uint32_t(b.size));
        }
    };
    const auto& b = state.bindings;
    for (unsigned i = draw ? 0 : 5; i < (draw ? 5u : 6u); ++i) {
        emit(b.ssbo_mask[i], b.ssbo[i], kStorageBase[i]);
    }
    if (!draw) { emit(b.ubo_mask[5], b.ubo[5], 0x210); }
    if (draw) {
        write(0x640, draw->kind >= asagiri_vk::kDrawKindBaseVertex ? draw->base_vertex : 0);
        write(0x644, asagiri_vk::instanced(*draw) ? draw->base_instance : 0);
    }
}

VkDescriptorBufferInfo host_info(const StagingSlice& slice, uint64_t size) {
    return {slice.buffer, slice.offset, size};
}
} // namespace

const uint8_t* Backend::handle_slice(Batch& batch, uint64_t addr, uint64_t len) const {
    using namespace asagiri_mem;
    const auto page = addr & ~kGuestPageMask;
    auto& owned = batch.plan.owned;
    auto find = [&](uint64_t address, uint64_t size) {
        return static_cast<const uint8_t*>(callbacks_.memory_find(user_, address, size));
    };
    auto lookup = [&](uint64_t base) -> const Batch::UboPage* {
        auto& slot = batch.ubo_page_cache[(base * 0x9e3779b185ebca87ull) >> 56];
        if (slot.epoch != batch.stage_memo_epoch || slot.page != base) {
            const auto* host = find(base, kGuestPageBytes);
            if (!host) { return nullptr; }
            slot = {base, host, batch.plan.batch_writes_rev, batch.stage_memo_epoch,
                    !owned.overlaps_gpu_written(base, kGuestPageBytes)};
        } else if (slot.writes_checked != batch.plan.batch_writes_rev) {
            if (slot.clean_page) {
                slot.clean_page = !batch.plan.batch_writes.overlaps_gpu_written(base, kGuestPageBytes);
            }
            slot.writes_checked = batch.plan.batch_writes_rev;
        }
        return &slot;
    };
    if (len <= kGuestPageBytes && page <= UINT64_MAX - kGuestPageBytes) {
        if (const auto* first = lookup(page)) {
            if (len <= kGuestPageBytes - (addr - page)) {
                if (!first->clean_page && owned.overlaps_gpu_written(addr, len)) { return nullptr; }
                return first->host + (addr - page);
            }
            if (first->clean_page && page <= UINT64_MAX - 2 * kGuestPageBytes) {
                const auto* second = lookup(page + kGuestPageBytes);
                if (second && second->clean_page && second->host == first->host + kGuestPageBytes) {
                    return first->host + (addr - page);
                }
            }
        }
    }
    return owned.overlaps_gpu_written(addr, len) ? nullptr : find(addr, len);
}

bool Backend::prepare_stage(Batch& batch, Work& work, const State& state, uint32_t stage,
                            const asagiri_op::Draw* draw, std::string& error) {
    const auto& active = state.bindings.active_program[stage];
    const asagiri_objects::Identity id{ASAGIRI_OBJECT_PROGRAM, active.program, active.generation};
    if (!id.address) { error = "no bound shader for stage " + std::to_string(stage); return false; }
    BatchTimer timer(batch.plan.profile != nullptr, batch.prof_prep_stage_ticks);
    struct NestedBufferTime {
        Batch& batch;
        uint64_t initial;
        ~NestedBufferTime() {
            if (batch.plan.profile) { batch.prof_stage_buffer_ticks += batch.plan.prof_buffer_stage_ticks - initial; }
        }
    } buffers_in_stage{batch, batch.plan.prof_buffer_stage_ticks};
    const asagiri_vk::ShaderKey shader_key{id.address, id.generation, stage, active.set_ns};
    auto& memo = batch.program_slot(shader_key);
    if (!memo.desc) {
        const auto* payload = pin_payload(batch, id, error);
        if (!payload) { return false; }
        const auto& program = std::get<asagiri_program_desc>(*payload);
        if (active.set_ns != program.set_ns || !(program.stage_mask & (1u << stage))) {
            error = "stale program binding";
            return false;
        }
        if (!memo.shader) {
            memo.shader = shaders_.capture(shader_key, callbacks_, user_, batch.shaders, error).get();
            if (!memo.shader) { return false; }
        }
        memo.desc = &program;
    }
    const auto& program = *memo.desc;
    auto& pass = work.stages.append(batch.stages);
    pass.shader = memo.shader;
    const auto& meta = pass.shader->bindings;
    // Host bytes are submission-local and never part of a persistent descriptor key.
    const bool overridden = !batch.host_overrides.empty() &&
        std::any_of(batch.host_overrides.begin(), batch.host_overrides.end(), [stage, &id](const auto& bind) {
            return bind.stage == stage && (bind.program_address == 0 || bind.program_address == id.address);
        });
    const bool eligible = !overridden && stage < 2 && meta.memo_eligible && (!meta.uses_bank0 || draw);
    if (!eligible && batch.plan.profile) {
        batch.plan.profile->memo_ineligible.fetch_add(1, std::memory_order_relaxed);
    }
    if (meta.entries.empty()) { return true; }
    auto allocate_raw = [&](uint32_t size, StagingSlice& slice) {
        return staging.allocate(batch.plan.serial, size, 256, slice, error);
    };
    auto allocate = [&](uint32_t size, StagingSlice& slice) {
        if (!allocate_raw(size, slice)) { return false; }
        std::memset(slice.mapped, 0, size);
        return true;
    };
    auto zero = [&](uint32_t bytes, VkDescriptorBufferInfo& out) {
        if (bytes <= kConstVertexOffset - kConstZeroOffset && vk_->createBuffer) {
            if (!ensure_constants(error)) { return false; }
            out = {constants_buffer(), kConstZeroOffset, bytes};
            return true;
        }
        if (batch.zero_cb.size < bytes && !allocate(std::max(2048u, bytes), batch.zero_cb)) { return false; }
        out = host_info(batch.zero_cb, bytes);
        return true;
    };
    const auto base_v = draw && draw->kind >= asagiri_vk::kDrawKindBaseVertex ? draw->base_vertex : 0u;
    const auto base_i = draw && asagiri_vk::instanced(*draw) ? draw->base_instance : 0u;
    auto bank_span = [&](uint32_t bank) -> Span {
        if (bank == 1 && program.stage_cb_offset[stage] &&
            program.shader_base <= UINT64_MAX - program.stage_cb_offset[stage]) {
            return {program.shader_base + program.stage_cb_offset[stage], 65536};
        }
        return bank >= 3 && bank <= 17 ? binding(state, stage, 0, bank - 3) : Span{};
    };
    auto host_override = [&](uint32_t bank) -> const HostBufferOverride* {
        // NVN UBO banks 3..17 map directly to engine buffer slots 0..14.
        if (bank < 3 || bank > 17) { return nullptr; }
        return find_host_override(batch.host_overrides, stage, bank - 3, id.address);
    };
    auto padded = [&](Span span, uint32_t& slot, uint32_t& epoch) {
        // Dynamic and static paths (including memo replay) only reach here
        // for an unaligned address or a span shorter than the shader reads.
        if (batch.plan.profile) {
            ++((span.address & 255) ? batch.plan.prof_padded_unaligned : batch.plan.prof_padded_short);
        }
        return buffers.stage_padded_ubo(batch.plan, span, "UBO", callbacks_, user_, slot, epoch, error);
    };
    const auto& b = state.bindings;
    const uint64_t bank0_key = (uint64_t(base_v) << 32) | base_i;
    const uint64_t ssbo_key = meta.uses_bank0 && !no_gfx_ssbos(b) ? batch.ssbo_bind_rev + 1 : 0;
    const auto tex_gen = submit_tex_init_.generation();
    auto miss = [&](uint64_t& counter) {
        if (batch.plan.profile) { ++counter; }
        return false;
    };
    auto diag_count = [&](uint64_t& counter) {
        if (batch.plan.profile && batch.plan.profile->w24_diag) { ++counter; }
    };
    auto cb2_snapshot_matches = [&](const LastStageHit& last) {
        if (!batch.w24_cb2 || !last.cb2_valid || !meta.memo_tex_handles || meta.memo_tex_bank_overflow ||
            meta.uses_cb2_ubo || meta.uses_bank2) { return false; }
        unsigned seen = 0;
        auto check_word = [&](uint32_t bank, uint32_t index) {
            if (bank != 2) { return true; }
            if (index >= std::size(b.cb2_words[stage]) || seen >= last.cb2_count ||
                last.cb2_indices[seen] != index || last.cb2_values[seen] != b.cb2_words[stage][index]) {
                return false;
            }
            ++seen;
            return true;
        };
        for (uint8_t i = 0; i < meta.memo_tex_count; ++i) {
            const auto& source = meta.memo_tex[i];
            if (!check_word(source.bank, source.offset) ||
                (source.combined && !check_word(source.aux_bank, source.aux_off))) { return false; }
        }
        return seen == last.cb2_count;
    };
    auto same_inputs = [&](const LastStageHit& last) {
        const auto constants = bank_span(1);
        if (last.constants.address != constants.address || last.constants.size != constants.size) { return false; }
        for (auto mask = meta.ubo_mask; mask; mask &= mask - 1) {
            const auto slot = std::countr_zero(mask);
            if (last.static_ubos[slot] != b.ubo[stage][slot] || !bank_span(slot + 3).valid()) { return false; }
        }
        return true;
    };
    auto device_eligible = [&](const LastStageHit& last, const StageMemo& entry) {
        return last.device_inputs && !entry.has_unaligned_ssbo && !entry.static_dev_overflow &&
               (!meta.uses_tex || meta.memo_tex_handles);
    };
    // write_inline appends one record per stamp, even for repeated writes.
    // A stamp mismatch needs the complete suffix, including overwritten pages.
    bool refresh_epochs = false;
    auto prove_writes = [&](const LastStageHit& last, const StageMemo& entry, bool pages_changed) {
        const auto& plan = batch.plan;
        if (!device_eligible(last, entry) ||
            last.overflow || last.large_gen != plan.large_write_gen_ || plan.has_large_write ||
            last.sequence != last.write_count || plan.write_stamp_gen_ != plan.writes.size() ||
            last.write_count >= plan.writes.size() || !same_inputs(last)) { return false; }
        const auto constants = last.constants;
        if (!pages_changed) { return true; }
        if (plan.writes.size() - last.write_count > 16) { return false; }

        // A write evicts entire 4 KiB staging pages. Reject shared pages
        // and masked 64 KiB aliases even for byte-disjoint destinations.
        uint32_t expected[LastStageHit::kMaxStagePages];
        std::copy_n(last.epochs, last.bucket_count, expected);
        const auto& arena = entry.persist_ok ? persist_keys_ : transient_keys_;
        for (size_t n = last.write_count; n < plan.writes.size(); ++n) {
            const auto w = plan.writes[n].span;
            if (!w.valid() || w.size > 64 * 4096) { return false; }
            const auto end = w.address + w.size - 1;
            auto disjoint = [&](Span dep) {
                if (!dep.valid()) { return false; }
                const auto tail = dep.address + dep.size - 1;
                if ((dep.address >> 12) <= (end >> 12) && (w.address >> 12) <= (tail >> 12)) { return false; }
                if ((tail >> 16) - (dep.address >> 16) >= LastStageHit::kMaxStagePages) { return false; }
                for (auto page = dep.address >> 16; page <= (tail >> 16); ++page) {
                    for (auto dst = w.address >> 16; dst <= (end >> 16); ++dst) {
                        if (page != dst && (page & 1023) == (dst & 1023)) { return false; }
                    }
                }
                return true;
            };
            if (constants.size && !disjoint(constants)) { return false; }
            for (auto mask = meta.ubo_mask; mask; mask &= mask - 1) {
                if (!disjoint(bank_span(3 + std::countr_zero(mask)))) { return false; }
            }
            for (unsigned i = 0; i < meta.memo_tex_bank_count; ++i) {
                if (!disjoint(last.handle_ubos[i])) { return false; }
            }
            for (unsigned i = 0; i < entry.tex_span_count; ++i) {
                if (!disjoint(arena.spans[entry.tex_span_begin + i])) { return false; }
            }
            for (auto page = w.address >> 16; page <= (end >> 16); ++page) {
                for (unsigned i = 0; i < last.bucket_count; ++i) {
                    if (last.buckets[i] == (page & 1023)) { expected[i] = uint32_t(n + 1); }
                }
            }
        }
        for (unsigned i = 0; i < last.bucket_count; ++i) {
            if (expected[i] != plan.page_write_epoch_[last.buckets[i]]) { return false; }
        }
        refresh_epochs = true;
        return true;
    };
    auto matches = [&](const LastStageHit& last) {
        const auto& table = persist_stage_memo_[stage];
        if (last.epoch != batch.stage_memo_epoch || last.memo_gen != persist_memo_gen_ ||
            last.shader_uid != pass.shader->uid ||
            last.memo_index >= table.size()) {
            diag_count(last.epoch != batch.stage_memo_epoch ? batch.w24_first_use : batch.w24_uid_collision);
            return miss(batch.prof_lsh_miss_uid);
        }
        const auto& entry = table[last.memo_index];
        if (entry.validated_serial != batch.plan.serial) {
            diag_count(batch.w24_serial_mismatch);
            return miss(batch.prof_lsh_miss_other);
        }
        if (entry.id != last.memo_id || entry.key_words != last.key_words) {
            diag_count(batch.w24_other_reject);
            return miss(batch.prof_lsh_miss_other);
        }
        if (meta.uses_bank0 && (last.bank0_key != bank0_key || last.ssbo_key != ssbo_key)) { return miss(batch.prof_lsh_miss_other); }
        if (meta.ssbo_mask && last.ssbo_bind_rev != batch.ssbo_bind_rev) { return miss(batch.prof_lsh_miss_other); }
        // Packed texture keys can read CB2 even when the shader has no CB2 descriptor.
        if ((meta.uses_bank2 || meta.uses_tex) && last.cb2_rev != b.cb2_rev[stage]) {
            if (!cb2_snapshot_matches(last)) {
                diag_count(batch.w24_cb2_reject);
                diag_count(meta.uses_bank2 ? batch.w24_cb2_ubo : batch.w24_cb2_handle);
                diag_count(batch.w24_cb2_changed);
                return miss(batch.prof_lsh_miss_cb2);
            }
        }
        if (meta.uses_tex && (last.tex_gen != tex_gen || last.pool_rev != b.pool_rev)) { return miss(batch.prof_lsh_miss_other); }
        // A dynamic UBO can also supply a handle. Its offset alone may
        // change freely only if the shader reads no handles from it.
        if (meta.memo_tex_bank_overflow) { return miss(batch.prof_lsh_miss_other); }
        for (unsigned i = 0; i < meta.memo_tex_bank_count; ++i) {
            const auto cur = bank_span(meta.memo_tex_banks[i].bank);
            const auto old = last.handle_ubos[i];
            if (old.address != cur.address || old.size != cur.size) { return miss(batch.prof_lsh_miss_other); }
        }
        if (batch.w24_writes && (last.write_serial != batch.plan.serial ||
            last.sequence != last.write_count || batch.plan.write_stamp_gen_ != batch.plan.writes.size() ||
            last.write_count > batch.plan.writes.size())) { return miss(batch.prof_lsh_miss_write); }
        if (last.write_count != batch.plan.writes.size()) {
            // Every handle word was CPU-owned at validation. Unchanged bank
            // coverage proves that ownership still holds, even for split handles.
            if (meta.ssbo_mask || entry.has_host_ubo || last.ssbo_bind_rev != batch.ssbo_bind_rev ||
                ((last.ubo_rev != b.ubo_rev[stage] || !last.unchanged(batch.plan)) &&
                 (!batch.w24_writes || !prove_writes(last, entry, !last.unchanged(batch.plan))))) {
                diag_count(batch.w24_write_reject);
                if (meta.ssbo_mask || entry.has_host_ubo) { diag_count(batch.w24_write_ssbo_host_tex); }
                else if (last.ubo_rev != b.ubo_rev[stage]) {
                    if (batch.plan.profile && batch.plan.profile->w24_diag) {
                        ++batch.w24_write_ubo_rev;
                        if (last.ssbo_bind_rev != batch.ssbo_bind_rev) { ++batch.w24_global_ssbo_rev; }
                        else if (!batch.w24_writes || !device_eligible(last, entry)) {
                            ++batch.w24_device_inputs_ineligible;
                        } else if (last.overflow || last.large_gen != batch.plan.large_write_gen_ ||
                                   batch.plan.has_large_write) {
                            ++batch.w24_page_stamp_failed;
                        } else if (!same_inputs(last)) { ++batch.w24_ubo_binding_changed; }
                        else { ++batch.w24_page_stamp_failed; }
                    }
                } else if (!last.unchanged(batch.plan)) { diag_count(batch.w24_write_page_overlap); }
                return miss(batch.prof_lsh_miss_write);
            }
            const auto& arena = entry.persist_ok ? persist_keys_ : transient_keys_;
            for (uint32_t k = 0; k < entry.tex_span_count; ++k) {
                const auto span = arena.spans[entry.tex_span_begin + k];
                if (batch.plan.batch_writes.overlaps_gpu_written(span.address, span.size)) {
                    diag_count(batch.w24_write_reject);
                    diag_count(batch.w24_write_ssbo_host_tex);
                    return miss(batch.prof_lsh_miss_write);
                }
            }
        }
        return true;
    };
    auto* snapshot = eligible ? &batch.last_stage_hit[stage].lookup(pass.shader->uid) : nullptr;
    const bool candidate_hit = snapshot && matches(*snapshot);
    // Classify live inputs once, even if a later slot forces the full key
    // path. Only exact ordinary spans can bypass the alignment/size tests.
    uint32_t dynamic_mask = 0, static_mask = meta.static_ubo_mask;
    for (uint8_t d = 0; d < meta.dyn_cb_count; ++d) {
        const auto& e = meta.entries[meta.dyn_cb_entries[d]];
        // Dynamic slots are always drawn from CB3..17 by copy_shader().
        const auto bank = e.source_bank - 3;
        if (host_override(e.source_bank)) {
            static_mask |= 1u << bank;
            continue;
        }
        const auto& raw = b.ubo[stage][bank];
        Span span = (b.ubo_mask[stage] & (1u << bank)) ? Span{raw.addr, raw.size} : Span{};
        const bool regular = candidate_hit && span.size &&
                             snapshot->regular_inputs[d].address == span.address &&
                             snapshot->regular_inputs[d].size == span.size;
        if (regular || (span.valid() && !(span.address & 255) && span.size >= meta.dyn_cb_min_size[d])) {
            span.size = std::min<uint64_t>(span.size, meta.dyn_cb_bytes[d]);
            pass.dyn_cb[d] = span;
            dynamic_mask |= 1u << d;
            continue;
        }
        if (span.valid()) {
            span.size = std::min<uint64_t>(span.size, meta.dyn_cb_bytes[d]);
            // A successfully staged slot stays pinned for this serial. Any new
            // GPU-written interval requires a fresh ownership check.
            const auto hash = (span.address ^ (span.size << 32)) * 0x9e3779b185ebca87ull;
            auto& hit = batch.padded_hit_cache[hash >> 60];
            uint32_t slot = UINT32_MAX;
            if (hit.serial == batch.plan.serial && hit.span.address == span.address && hit.span.size == span.size &&
                (hit.writes == batch.plan.writes.size() || batch.plan.unchanged(span, hit.stamp))) {
                slot = hit.slot;
            } else if (!batch.plan.owned.overlaps_gpu_written(span.address, span.size)) {
                uint32_t epoch;
                if (!padded(span, slot, epoch)) { return false; }
                if (slot != UINT32_MAX) {
                    hit = {span, batch.plan.serial, batch.plan.writes.size(), slot, batch.plan.stamp(span.address)};
                }
            }
            if (slot != UINT32_MAX) {
                pass.dyn_cb[d] = {slot, 0};
                pass.dyn_padded_mask |= uint8_t(1u << d);
                dynamic_mask |= 1u << d;
                continue;
            }
        }
        static_mask |= 1u << (e.source_bank - 3);
    }
    // The shader fixes the number and order of the referenced slots. Compare
    // the complete packed key on a hit, including both halves of each binding.
    bool stale = false;
    auto word = [&](uint32_t bank, uint64_t index) {
        if (bank == 2 && index < 512) { return state.bindings.cb2_words[stage][index]; }
        const auto span = bank_span(bank);
        uint32_t value = 0;
        if (span.valid() && index < span.size / 4) {
            const auto address = span.address + index * 4;
            if (batch.plan.owned.overlaps_gpu_written(address, 4)) { stale = true; return 0u; }
            asagiri_mem::copy_from_guest(callbacks_, user_, address, &value, 4);
        }
        return value;
    };
    uint32_t pre_handles[asagiri_vk::kMaxMemoTex];
    bool have_pre_handles = false;
    StageMemo::Key key;
    uint64_t hash = 0;
    size_t words = 0;
    auto append_key = [&](uint64_t value) {
        key[words++] = value;
        hash = (hash ^ value) * 0x9e3779b185ebca87ull;
    };
    StageMemo* cached = nullptr;
    // Attribute the existing stage timer to the descriptor without a second clock pair.
    auto stage_ubo = [&](Span span, uint8_t d) {
        const auto before = batch.plan.prof_buffer_stage_ticks;
        const bool ok = d != UINT8_MAX && pass.dyn_cb[d].valid() ?
            buffers.stage_binding(batch.plan, batch.staged_ubo[stage][d], span, "UBO", callbacks_, user_, error) :
            buffers.stage(batch.plan, span, "UBO", callbacks_, user_, error);
        if (batch.plan.profile) { batch.prof_stage_ubo_ticks += batch.plan.prof_buffer_stage_ticks - before; }
        return ok;
    };
    auto stage_device = [&](size_t i, Span span) {
        if (meta.entries[i].kind == ASAGIRI_BINDING_CB) { return stage_ubo(span, meta.dynamic_cb_slot[i]); }
        const auto before = batch.plan.prof_buffer_stage_ticks;
        const bool ok = buffers.stage(batch.plan, span, "SSBO", callbacks_, user_, error);
        if (batch.plan.profile) { batch.prof_stage_ssbo_ticks += batch.plan.prof_buffer_stage_ticks - before; }
        return ok;
    };
    auto dynamic = [&](size_t i) {
        return pass.dynamic(meta.dynamic_cb_slot[i]);
    };
    auto track_inputs = [&](LastStageHit& last) {
        last.bucket_count = 0;
        last.overflow = meta.uses_indirect_tex && !meta.memo_tex_handles;
        last.large_gen = batch.plan.large_write_gen_;
        // CB2 is inline and covered by cb2_rev. Track the program constant
        // bank and every static, dynamic and padded guest binding.
        last.track(batch.plan, bank_span(1));
        for (auto mask = meta.ubo_mask; mask; mask &= mask - 1) {
            last.track(batch.plan, bank_span(3 + std::countr_zero(mask)));
        }
        for (unsigned i = 0; i < meta.memo_tex_bank_count; ++i) {
            last.track(batch.plan, last.handle_ubos[i]);
        }
    };
    auto remember_inputs = [&](LastStageHit& last, const StageMemo& entry) {
        for (uint8_t d = 0; d < meta.dyn_cb_count; ++d) {
            const auto& raw = b.ubo[stage][meta.entries[meta.dyn_cb_entries[d]].source_bank - 3];
            last.regular_inputs[d] = pass.dyn_cb[d].valid() ? Span{raw.addr, raw.size} : Span{};
        }
        if (batch.w24_writes) {
            last.constants = bank_span(1);
            last.device_inputs = !pass.dyn_padded_mask && !entry.has_host_ubo && !meta.ssbo_mask;
            for (const auto& e : meta.entries) {
                if (e.kind != ASAGIRI_BINDING_CB) { continue; }
                const auto span = bank_span(e.source_bank);
                if (!span.valid() || (span.address & 255) || span.size < e.source_offset ||
                    host_override(e.source_bank)) { last.device_inputs = false; break; }
            }
            for (unsigned i = 0; i < meta.memo_tex_bank_count; ++i) {
                const auto& range = meta.memo_tex_banks[i];
                const auto span = bank_span(range.bank);
                if (!span.valid() || range.max_word >= span.size / 4) { last.device_inputs = false; }
            }
        }
        for (auto mask = batch.w24_writes ? meta.ubo_mask : static_mask; mask; mask &= mask - 1) {
            const auto slot = std::countr_zero(mask);
            last.static_ubos[slot] = b.ubo[stage][slot];
        }
        for (unsigned i = 0; i < meta.memo_tex_bank_count; ++i) {
            last.handle_ubos[i] = bank_span(meta.memo_tex_banks[i].bank);
        }
        track_inputs(last);
    };
    auto remember = [&](const StageMemo& entry) {
        auto& last = *snapshot;
        last.epoch = batch.stage_memo_epoch;
        last.memo_gen = persist_memo_gen_;
        last.memo_index = uint32_t(&entry - persist_stage_memo_[stage].data());
        last.memo_id = entry.id;
        last.key_words = entry.key_words;
        last.shader_uid = pass.shader->uid;
        last.dynamic_mask = dynamic_mask;
        last.bank0_key = bank0_key;
        last.ssbo_key = ssbo_key;
        last.ssbo_bind_rev = batch.ssbo_bind_rev;
        last.write_count = batch.plan.writes.size();
        last.cb2_rev = b.cb2_rev[stage];
        last.pool_rev = b.pool_rev;
        last.tex_gen = tex_gen;
        last.ubo_rev = b.ubo_rev[stage];
        if (batch.w24_writes) {
            last.write_serial = batch.plan.serial;
            last.sequence = batch.plan.write_stamp_gen_;
        }
        remember_inputs(last, entry);
        if (!batch.w24_cb2) { return; }
        last.cb2_count = 0;
        last.cb2_valid = meta.memo_tex_handles && !meta.memo_tex_bank_overflow &&
                         !meta.uses_cb2_ubo && !meta.uses_bank2;
        auto save_cb2_word = [&](uint32_t bank, uint32_t index) {
            if (!last.cb2_valid || bank != 2) { return; }
            if (index >= std::size(b.cb2_words[stage]) || last.cb2_count == LastStageHit::kMaxCb2Words) {
                last.cb2_valid = false;
                last.cb2_count = 0;
                return;
            }
            const auto slot = last.cb2_count++;
            last.cb2_indices[slot] = uint16_t(index);
            last.cb2_values[slot] = b.cb2_words[stage][index];
        };
        if (last.cb2_valid) {
            for (uint8_t i = 0; i < meta.memo_tex_count; ++i) {
                const auto& source = meta.memo_tex[i];
                save_cb2_word(source.bank, source.offset);
                if (source.combined) { save_cb2_word(source.aux_bank, source.aux_off); }
                if (!last.cb2_valid) { break; }
            }
        }
    };
    if (eligible) {
        auto& table = persist_stage_memo_[stage];
        auto& last = *snapshot;
        auto same_static = [&] {
            if (last.ubo_rev == b.ubo_rev[stage]) { return true; }
            for (auto mask = static_mask; mask; mask &= mask - 1) {
                const auto slot = std::countr_zero(mask);
                if (last.static_ubos[slot] != b.ubo[stage][slot]) { return false; }
            }
            return true;
        };
        auto reuse = [&](const StageMemo& entry) {
            for (uint8_t d = 0; d < meta.dyn_cb_count; ++d) {
                if (pass.dyn_cb[d].valid() && !stage_ubo(pass.dyn_cb[d], d)) { return false; }
            }
            work.has_unaligned_ssbo |= entry.has_unaligned_ssbo;
            pass.descriptors = entry.batch_descriptors;
            pass.interface_key = entry.interface_key;
            pass.memo_id = entry.id;
            pass.static_dev_mask = entry.static_dev_mask;
            pass.static_dev_overflow = entry.static_dev_overflow;
            if (entry.persist_ok) { batch.max_persist_memo_id = std::max(batch.max_persist_memo_id, entry.id); }
            return true;
        };
        auto finish_hit = [&] {
            if (batch.plan.profile) {
                ++batch.prof_memo_hit;
                batch.prof_stage_hit_ticks += timer.finish();
            }
            return true;
        };
        if (candidate_hit && last.dynamic_mask == dynamic_mask && same_static()) {
            const auto& entry = table[last.memo_index];
            if (!reuse(entry)) { return false; }
            // A CB2 revision mismatch already proved all saved words equal.
            // Keep the words and update only the revision after staging.
            if (batch.w24_cb2 && last.cb2_rev != b.cb2_rev[stage]) { last.cb2_rev = b.cb2_rev[stage]; }
            if (last.ubo_rev != b.ubo_rev[stage]) {
                if (!batch.w24_writes) { track_inputs(last); }
                else if (last.write_count == batch.plan.writes.size() && !same_inputs(last)) {
                    // With appended writes, prove_writes already checked every binding.
                    remember_inputs(last, entry);
                }
                last.ubo_rev = b.ubo_rev[stage];
            }
            if (batch.w24_writes && last.write_count != batch.plan.writes.size()) {
                if (refresh_epochs) {
                    for (unsigned i = 0; i < last.bucket_count; ++i) {
                        last.epochs[i] = batch.plan.page_write_epoch_[last.buckets[i]];
                    }
                }
                last.sequence = batch.plan.write_stamp_gen_;
            }
            last.write_count = batch.plan.writes.size();
            if (batch.plan.profile) { ++batch.prof_last_stage_hits; }
            return finish_hit();
        }
        if (candidate_hit && batch.plan.profile) { ++batch.prof_lsh_miss_dyn; }
        append_key(pass.shader->uid);
        append_key(dynamic_mask);
        if (meta.uses_bank0) {
            append_key(bank0_key);
            append_key(ssbo_key);
        }
        if (meta.uses_bank2) { append_key(b.cb2_rev[stage]); }
        if (meta.memo_tex_handles) {
            BatchTimer handles(batch.plan.profile != nullptr, batch.prof_stage_handle_ticks);
            // A write in a gap between handles only rules out the wide read.
            // Check the individual words in that case and on sparse mappings.
            const uint8_t* slices[asagiri_vk::StageBindingMeta::kMaxMemoTexBanks]{};
            for (unsigned i = 0; i < meta.memo_tex_bank_count; ++i) {
                const auto& mb = meta.memo_tex_banks[i];
                const auto span = bank_span(mb.bank);
                if (!span.valid() || mb.max_word >= span.size / 4) { continue; }
                const auto addr = span.address + uint64_t(mb.min_word) * 4;
                const auto len = (uint64_t(mb.max_word) - mb.min_word + 1) * 4;
                slices[i] = handle_slice(batch, addr, len);
            }
            auto handle_word = [&](int8_t slot, uint32_t bank, uint32_t index) {
                if (slot >= 0 && slices[slot]) {
                    uint32_t value;
                    const auto delta = index - meta.memo_tex_banks[slot].min_word;
                    std::memcpy(&value, slices[slot] + uint64_t(delta) * 4, 4);
                    return value;
                }
                return word(bank, index);
            };
            for (uint8_t t = 0; t < meta.memo_tex_count; ++t) {
                const auto& source = meta.memo_tex[t];
                auto handle = handle_word(source.bank_slot, source.bank, source.offset);
                if (source.combined) {
                    handle |= handle_word(source.aux_bank_slot, source.aux_bank, source.aux_off);
                }
                pre_handles[t] = handle;
            }
            // A GPU-owned word returns zero, which may itself be a cached handle.
            if (stale) { error = "indirect descriptor depends on GPU-written bytes"; return false; }
            have_pre_handles = true;
            for (uint8_t t = 0; t < meta.memo_tex_count; t += 2) {
                uint64_t packed = pre_handles[t];
                if (t + 1 < meta.memo_tex_count) { packed |= uint64_t(pre_handles[t + 1]) << 32; }
                append_key(packed);
            }
        }
        if (meta.uses_tex) {
            append_key(tex_gen);
            append_key(b.texture_pool.pool);
            append_key(b.sampler_pool.pool);
            append_key((uint64_t(b.texture_pool.generation) << 32) | b.sampler_pool.generation);
        }
        auto pack = [&](unsigned mask, const auto& slots) {
            for (; mask; mask &= mask - 1) {
                const auto& slot = slots[std::countr_zero(mask)];
                append_key(slot.addr);
                append_key(slot.size);
            }
        };
        pack(static_mask, b.ubo[stage]);
        pack(meta.ssbo_mask, b.ssbo[stage]);
        if (table.empty()) { table.resize(4096); }
        const size_t set_idx = hash >> 54;
        auto* ways = &table[set_idx * 4];
        const auto serial = batch.plan.serial;
        auto live = [serial](const StageMemo& way) {
            return way.id && (way.persist_ok || way.validated_serial == serial);
        };
        StageMemo* available = nullptr;
        for (unsigned w = 0; w < 4; ++w) {
            auto& way = ways[w];
            if (!live(way)) {
                if (!available) { available = &way; }
                continue;
            }
            if (way.hash != hash || way.key_words != words) { continue; }
            const auto& arena = way.persist_ok ? persist_keys_ : transient_keys_;
            if (std::equal(key.begin(), key.begin() + words, arena.keys.begin() + way.key_begin)) {
                cached = &way;
                break;
            }
        }
        bool hit = cached != nullptr;
        if (!cached) {
            if (batch.plan.profile) { ++batch.prof_m_new; }
            cached = available;
            if (!cached) {
                auto& rr = stage_memo_rr_[stage][set_idx];
                cached = &ways[rr];
                rr = (rr + 1) & 3;
            }
        } else if (cached->validated_serial != serial) {
            // SSBO revisions are batch-local. Only immutable driver data can cross submissions.
            hit = cached->tex_gen == submit_tex_init_.generation() &&
                  cached->object_notify_gen == batch.object_notify_gen && cached->samples_gen == persist_samples_.gen() &&
                  cached->bank1 == bank_span(1).address && (!meta.uses_bank0 || no_gfx_ssbos(state.bindings));
            // Static descriptors embed a slot offset. Re-stage the guest bytes
            // and reject an old template even if its slot ID has been recycled.
            const auto padded_refs = std::span(persist_memo_padded_refs_).subspan(cached->padded_begin,
                                                                                cached->padded_count);
            for (const auto& ref : padded_refs) {
                if (!hit || batch.plan.owned.overlaps_gpu_written(ref.span.address, ref.span.size)) {
                    hit = false;
                    break;
                }
                uint32_t slot, epoch;
                if (!padded(ref.span, slot, epoch)) { return false; }
                hit = slot == ref.slot_id && epoch == ref.epoch;
            }
            const auto tpl = cached->template_descriptors.view(persist_memo_descs_);
            const auto refs = std::span(persist_memo_sample_refs_).subspan(cached->sample_begin, cached->sample_count);
            for (const auto& ref : refs) {
                if (!hit) { break; }
                const auto slot = tpl[ref.descriptor].sample_index;
                if (persist_samples_.at(slot).value.persist_stamp != ref.stamp) { hit = false; break; }
                uint32_t index;
                if (!validate_persist_sample(batch, state, slot, index, error)) { return false; }
                hit = index != UINT32_MAX;
            }
            if (hit) {
                auto* dst = &pass.descriptors.append(batch.descriptors, uint32_t(tpl.size()));
                std::copy(tpl.begin(), tpl.end(), dst);
                for (const auto& ref : refs) {
                    auto& index = dst[ref.descriptor].sample_index;
                    index = persist_samples_.at(index).batch_sample_index;
                }
                for (uint8_t d = 0; d < meta.dyn_cb_count; ++d) {
                    if (pass.dyn_cb[d].valid()) { dst[meta.dyn_cb_entries[d]].device = pass.dyn_cb[d]; }
                    else if (pass.dyn_padded_mask & (1u << d)) { dst[meta.dyn_cb_entries[d]].device = {}; }
                }
                if (cached->static_dev_overflow) {
                    for (size_t i = 0; i < tpl.size(); ++i) {
                        if (dst[i].device.valid() && !dynamic(i) && !stage_device(i, dst[i].device)) { return false; }
                    }
                } else {
                    for (auto mask = cached->static_dev_mask; mask; mask &= mask - 1) {
                        const auto i = std::countr_zero(mask);
                        if (!stage_device(i, dst[i].device)) { return false; }
                    }
                }
                cached->validated_serial = serial;
                cached->batch_descriptors = pass.descriptors;
                cached->writes = batch.plan.batch_writes_rev;
            } else {
                if (batch.plan.profile) { ++batch.prof_m_stale; }
                cached->persist_ok = false;
                cached->validated_serial = 0;
                cached->id = 0;
            }
        } else if (cached->writes != batch.plan.batch_writes_rev) {
            hit = !cached->has_host_ubo;
            const auto& arena = cached->persist_ok ? persist_keys_ : transient_keys_;
            for (uint32_t k = 0; hit && k < cached->tex_span_count; ++k) {
                const auto span = arena.spans[cached->tex_span_begin + k];
                if (batch.plan.batch_writes.overlaps_gpu_written(span.address, span.size)) { hit = false; }
            }
            if (hit) { cached->writes = batch.plan.batch_writes_rev; }
        }
        if (hit) {
            if (!reuse(*cached)) { return false; }
            remember(*cached);
            return finish_hit();
        }
    }
    if (batch.plan.profile) { ++batch.prof_memo_miss; }
    auto& driver = batch.prep_cache.driver_cb;
    auto driver_matches = [&](uint32_t bytes) {
        if (!driver.slice.valid() || driver.slice.size < bytes || driver.base_v != base_v ||
            driver.base_i != base_i) { return false; }
        const auto& b = state.bindings;
        for (unsigned i = 0; i < 5; ++i) {
            if (driver.mask[i] != b.ssbo_mask[i]) { return false; }
            for (unsigned mask = driver.mask[i]; mask; mask &= mask - 1) {
                const auto j = std::countr_zero(mask);
                const auto& a = driver.slots[i][j];
                if (a.addr != b.ssbo[i][j].addr || a.size != b.ssbo[i][j].size) { return false; }
            }
        }
        return true;
    };
    if (!meta.indexed_tables.empty() && !prepare_indexed(batch, pass, state, word, error)) { return false; }
    if (stale) { error = "indexed table depends on GPU-written bytes"; return false; }
    // Only successfully memoized stages own the spans appended during this pass.
    struct SpanRollback {
        std::vector<Span>& spans;
        size_t begin;
        ~SpanRollback() { spans.resize(begin); }
    } rollback{transient_keys_.spans, transient_keys_.spans.size()};
    auto read_tex_handle_word = [&](uint32_t bank, uint64_t index) {
        if (cached && bank != 2) {
            const auto span = bank_span(bank);
            if (span.valid() && index < span.size / 4) {
                transient_keys_.spans.push_back({span.address + index * 4, 4});
            }
        }
        return word(bank, index);
    };
    uint8_t pre_tex_idx = 0;
    bool has_host_ubo = false, has_unaligned_ssbo = false;
    // CB1 and CB3..17 each have at most one descriptor in a shader.
    PaddedRef padded_refs[16];
    uint8_t padded_count = 0;
    StagingSlice formats;
    auto* descs = &pass.descriptors.append(batch.descriptors, uint32_t(meta.entries.size()));
    for (size_t i = 0; i < meta.entries.size(); ++i) {
        const auto& entry = meta.entries[i];
        auto& dst = descs[i];
        if (entry.aux_flags & kSharedBinding) { continue; }
        if (entry.binding == kArray || entry.binding == kDepth) { continue; }
        const uint32_t bank = entry.source_bank, off = entry.source_offset;
        if (entry.kind == ASAGIRI_BINDING_CB) {
            const uint32_t bytes = std::clamp((off + 15u) & ~15u, 16u, 65536u);
            const auto d = meta.dynamic_cb_slot[i];
            if (d != UINT8_MAX && (pass.dyn_padded_mask & (1u << d))) { continue; }
            if (const auto* override_entry = host_override(bank)) {
                StagingSlice slice;
                if (!allocate_raw(bytes, slice)) { return false; }
                copy_host_override_bytes(*override_entry, bytes, slice.mapped);
                dst.host = host_info(slice, bytes);
                has_host_ubo = true;
                continue;
            }
            auto span = bank_span(bank);
            if (span.valid()) {
                span.size = std::min<uint64_t>(bytes, span.size);
                if (((span.address & 255) || span.size < off) &&
                    !batch.plan.owned.overlaps_gpu_written(span.address, span.size)) {
                    uint32_t slot, epoch;
                    if (!padded(span, slot, epoch)) { return false; }
                    if (slot != UINT32_MAX) {
                        dst.padded_slot = slot;
                        dst.padded_bytes = bytes;
                        if (cached) {
                            padded_refs[padded_count++] = {uint32_t(i), slot, epoch, span};
                            rollback.spans.push_back(span);
                        }
                        continue;
                    }
                    StagingSlice slice;
                    has_host_ubo = true;
                    if (batch.plan.profile) { batch.prof_m_short_bytes += bytes; }
                    if (!allocate_raw(bytes, slice)) { return false; }
                    bool mapped;
                    if (!asagiri_mem::copy_from_guest(callbacks_, user_, span.address, slice.mapped, span.size, &mapped)) {
                        error = "invalid guest uniform buffer";
                        return false;
                    }
                    if (bytes > span.size) { std::memset(slice.mapped + span.size, 0, bytes - span.size); }
                    if (!mapped) { buffers.warn_unmapped(span, "UBO", callbacks_, user_); }
                    dst.host = host_info(slice, bytes);
                } else {
                    dst.device = span;
                }
            } else {
                StagingSlice slice;
                if (bank != 2 && (bank || driver_zero_in_range(state, draw, bytes))) {
                    if (!zero(bytes, dst.host)) { return false; }
                    continue;
                }
                if (!bank && draw) {
                    if (no_gfx_ssbos(state.bindings) && bytes <= DriverCbPool::kSlotBytes && vk_->createBuffer) {
                        if (!driver_uniform(base_v, base_i, bytes, dst.host, error)) { return false; }
                        if (dst.host.buffer) { continue; }
                    }
                    if (driver_matches(bytes)) {
                        dst.host = host_info(driver.slice, bytes);
                        continue;
                    }
                }
                auto& cb2 = batch.prep_cache.cb2[stage];
                if (bank == 2 && cb2.slice.valid() && cb2.rev == state.bindings.cb2_rev[stage] &&
                    cb2.slice.size >= bytes) {
                    dst.host = host_info(cb2.slice, bytes);
                    continue;
                }
                if (bank == 2) {
                    if (!allocate_raw(bytes, slice)) { return false; }
                    cb2.slice = slice;
                    cb2.rev = state.bindings.cb2_rev[stage];
                    const auto& table = state.bindings.cb2_words[stage];
                    const auto copy = std::min<size_t>(bytes, sizeof(table));
                    std::memcpy(slice.mapped, table, copy);
                    if (bytes > copy) { std::memset(slice.mapped + copy, 0, bytes - copy); }
                } else {
                    if (!allocate(bytes, slice)) { return false; }
                    if (bank == 0) {
                        driver_constants(state, draw, slice.mapped, bytes);
                        if (draw) {
                            driver.slice = slice;
                            driver.base_v = base_v;
                            driver.base_i = base_i;
                            std::memcpy(driver.mask, state.bindings.ssbo_mask, sizeof(driver.mask));
                            std::memcpy(driver.slots, state.bindings.ssbo, sizeof(driver.slots));
                        }
                    }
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
                // A writable fallback must never alias the immutable constants.
                if (entry.aux_flags & 1) {
                    if (!allocate(256, slice)) { return false; }
                    dst.host = host_info(slice, 256);
                } else if (!zero(256, dst.host)) { return false; }
                dst.device = {};
            } else if (dst.device.address & 63u) {
                work.has_unaligned_ssbo = has_unaligned_ssbo = true;
            }
        } else if (entry.kind == ASAGIRI_BINDING_AUX) {
            if (entry.binding == kRs || entry.binding == kSmap) { continue; }
            if (entry.binding == kFmt) {
                if (!allocate(320 * sizeof(uint32_t), formats)) { return false; }
                dst.host = host_info(formats, formats.size);
            } else {
                if (pass.indexed_stage == UINT32_MAX || (entry.binding != kFuncs && entry.binding != kMap)) {
                    error = "inconsistent indexed texture table metadata";
                    return false;
                }
                auto& indexed = batch.indexed_stages[pass.indexed_stage];
                auto& slice = entry.binding == kFuncs ? indexed.funcs : indexed.texmap;
                if (!slice.valid()) {
                    error = "inconsistent indexed texture table metadata";
                    return false;
                }
                dst.host = host_info(slice, slice.size);
            }
        } else if (entry.kind == ASAGIRI_BINDING_TEX) {
            const uint32_t flags = entry.aux_flags;
            uint32_t handle;
            if (have_pre_handles) {
                handle = pre_handles[pre_tex_idx++];
            } else {
                handle = read_tex_handle_word(flags & (1u << 20) ? bank : 2, off);
                if (flags & (1u << 21)) { handle |= read_tex_handle_word(entry.aux_bank, flags & 0xffff); }
            }
            if (!prepare_texture_index(batch, state, dst.sample_index, handle, flags, error, false,
                                       cached ? &transient_keys_.spans : nullptr)) { return false; }
            if (batch.desc_samples[dst.sample_index].upload) { cached = nullptr; }
        } else if (entry.kind == ASAGIRI_BINDING_IMG) {
            const uint32_t flags = entry.aux_flags;
            const uint32_t source = (flags & 4u) ? bank : 2u;
            const uint32_t handle = word(source, off);
            if (stale) { error = "image handle depends on GPU-written bytes"; return false; }
            // An absent CB2 image binding cannot implicitly select an unrelated texture at TIC index zero.
            const bool bound = handle || source != 2 ||
                               (off >= 72 && !(off & 1) && state.bindings.image_bound(stage, (off - 72) / 2));
            if (bound) {
                if (!prepare_texture_index(batch, state, dst.sample_index, handle, flags, error, true)) { return false; }
            } else {
                if (batch.desc_samples.size() >= UINT32_MAX) { throw std::bad_alloc(); }
                dst.sample_index = uint32_t(batch.desc_samples.size());
                batch.desc_samples.emplace_back();
            }
            const auto& sample = batch.desc_samples[dst.sample_index];
            const auto& tic = sample.tic;
            if (entry.descriptor_type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER) {
                if (!prepare_texel(batch, dst, tic, flags, error)) { return false; }
                work.buffer_writer |= dst.device.valid();
                continue;
            }
            work.storage = true;
            if (tic.gva && tic.tic0) {
                if (!validate_storage(dst, sample, flags, error)) { return false; }
                batch.mark_rendered(tic.gva);
                // A TIC may point at a nonzero layer of a larger array image.
                if (dst.storage_gva != tic.gva) { batch.mark_layout_mutated(dst.storage_gva); }
            }
        }
        if (stale) { error = "indirect descriptor depends on GPU-written bytes"; return false; }
        if (dst.device.size && !stage_device(i, dst.device)) { return false; }
    }
    // Count one admission failure per miss. A host copy takes precedence over
    // the generic staging slice and sample failures below.
    const bool no_handles = meta.uses_tex && !meta.memo_tex_handles;
    if (batch.plan.profile) {
        if (has_host_ubo) { ++batch.prof_m_np_host; }
        else if (no_handles) { ++batch.prof_m_np_tex; }
    }
    // Profiling also classifies transient uploads and private writable fallbacks
    // that were excluded from the table before this pass.
    const bool candidate = cached && next_persist_memo_id_ < kMaxPersistMemoIds;
    bool immutable = !has_unaligned_ssbo && !has_host_ubo && !no_handles && (candidate || batch.plan.profile);
    pass.static_dev_overflow = meta.entries.size() > 64;
    // All input descriptors on this stage see bytes from before the draw/dispatch.
    for (size_t i = 0; i < meta.entries.size(); ++i) {
        const auto& entry = meta.entries[i];
        auto span = descs[i].device;
        if (span.valid() && !dynamic(i) && i < 64) { pass.static_dev_mask |= uint64_t{1} << i; }
        if (immutable) {
            if (entry.kind == ASAGIRI_BINDING_TEX && entry.binding != kArray && !(entry.aux_flags & kSharedBinding)) {
                const auto& sample = batch.desc_samples[descs[i].sample_index];
                const auto slot = sample.persist_slot_id;
                immutable = slot < persist_samples_.size() && persist_samples_.at(slot).cross_frame_ok &&
                            persist_samples_.at(slot).value.persist_stamp == sample.persist_stamp;
                if (!immutable && batch.plan.profile) { ++batch.prof_m_np_tex; }
            } else if (descs[i].host.buffer && descs[i].host.buffer != constants_buffer() &&
                       descs[i].host.buffer != driver_cb_pool_.buffer) {
                if (batch.plan.profile) { ++batch.prof_m_np_slice; }
                immutable = false;
            } else if (entry.kind == ASAGIRI_BINDING_CB && span.valid() &&
                       ((span.address & 255) || span.size < entry.source_offset)) {
                // An owned short/unaligned UBO can become a host copy in the next batch.
                if (batch.plan.profile) { ++batch.prof_m_np_host; }
                immutable = false;
            }
        }
        if (entry.kind == ASAGIRI_BINDING_TEX && entry.binding >= 34 && entry.binding < 66) {
            const auto& sample = batch.desc_samples[descs[i].sample_index];
            const uint32_t slot = entry.binding - 34;
            if (sample.sampled_kind) { pass.interface_key.sampled_integer |= 1u << slot; }
            if (sample.sampled_kind == 2) { pass.interface_key.sampled_sign |= 1u << slot; }
            if (!formats.valid()) { continue; }
            const uint32_t cls = sample.fmt_cls, bytes = sample.fmt_bytes;
            std::memcpy(formats.mapped + (8 + slot) * 16, &cls, 4);
            std::memcpy(formats.mapped + (48 + slot) * 16, &bytes, 4);
        }
        if (entry.kind == ASAGIRI_BINDING_SSBO && (entry.aux_flags & 1) && span.size) {
            work.buffer_writer = true;
            if (!batch.plan.write(span, error)) { return false; }
        }
    }
    const bool persist = candidate && immutable;
    auto& arena = persist ? persist_keys_ : transient_keys_;
    const auto span_count = rollback.spans.size() - rollback.begin;
    if (cached && batch.transient_memo_id != UINT32_MAX && arena.keys.size() <= UINT32_MAX - words &&
        rollback.spans.size() <= UINT32_MAX && (!persist || arena.spans.size() <= UINT32_MAX - span_count)) {
        *cached = {};
        cached->hash = hash;
        cached->key_begin = uint32_t(arena.keys.size());
        arena.keys.insert(arena.keys.end(), key.begin(), key.begin() + words);
        cached->key_words = uint8_t(words);
        cached->writes = batch.plan.batch_writes_rev;
        cached->has_host_ubo = has_host_ubo;
        cached->has_unaligned_ssbo = has_unaligned_ssbo;
        cached->validated_serial = batch.plan.serial;
        cached->batch_descriptors = pass.descriptors;
        cached->interface_key = pass.interface_key;
        cached->static_dev_mask = pass.static_dev_mask;
        cached->static_dev_overflow = pass.static_dev_overflow;
        cached->tex_span_count = uint32_t(span_count);
        if (persist) {
            cached->persist_ok = true;
            cached->bank1 = bank_span(1).address;
            cached->tex_gen = submit_tex_init_.generation();
            cached->object_notify_gen = batch.object_notify_gen;
            cached->samples_gen = persist_samples_.gen();
            cached->tex_span_begin = uint32_t(arena.spans.size());
            arena.spans.insert(arena.spans.end(), rollback.spans.begin() + rollback.begin, rollback.spans.end());
            auto* tpl = &cached->template_descriptors.append(persist_memo_descs_, pass.descriptors.count);
            std::copy_n(descs, pass.descriptors.count, tpl);
            cached->padded_begin = uint32_t(persist_memo_padded_refs_.size());
            cached->padded_count = padded_count;
            if (padded_count) {
                persist_memo_padded_refs_.insert(persist_memo_padded_refs_.end(), padded_refs, padded_refs + padded_count);
            }
            cached->sample_begin = uint32_t(persist_memo_sample_refs_.size());
            for (uint32_t i = 0; i < pass.descriptors.count; ++i) {
                if (meta.entries[i].kind != ASAGIRI_BINDING_TEX) { continue; }
                const auto& sample = batch.desc_samples[tpl[i].sample_index];
                tpl[i].sample_index = sample.persist_slot_id;
                persist_memo_sample_refs_.push_back({i, sample.persist_stamp});
                ++cached->sample_count;
            }
            batch.max_persist_memo_id = cached->id = ++next_persist_memo_id_;
        } else {
            cached->tex_span_begin = uint32_t(rollback.begin);
            rollback.begin = rollback.spans.size();
            cached->id = batch.transient_memo_id++;
        }
        pass.memo_id = cached->id;
        remember(*cached);
    }
    return true;
}

static bool layout_ok(RecordContext::StageSetEntry& way, const RecordContext& record, uint64_t tex_gen,
                      const TextureImage* depth, std::span<const Image> attachments) {
    if (!way.uses_dynamic_image) { return true; }
    if (way.effect_rev != record.effect_point_rev) { return false; }
    if (way.dyn_image_overflow) {
        return way.tex_gen == tex_gen && way.layout_rev == record.image_layout_rev && way.depth == depth &&
               way.color_count == attachments.size() &&
               std::equal(attachments.begin(), attachments.end(), way.colors.begin(),
                          [](const Image& a, const TextureImage* b) { return a.get() == b; });
    }
    for (uint8_t i = 0; i < way.dyn_image_count; ++i) {
        const auto* image = way.dyn_images[i];
        if ((image == depth) != bool(way.dyn_depth_mask & (1u << i)) ||
            color_attachment_mask(attachments, image)) { return false; }
        if (image->layout_rev != way.dyn_image_revs[i]) {
            // A replacement can also bump layout_rev on a still-pinned image.
            // Transient ways do not participate in the persistent slot reset.
            if (way.tex_gen != tex_gen) { return false; }
            // An earlier draw may have restored this exact view. Only accept
            // a revision change when move() would leave the tracker untouched.
            const auto& v = way.dyn_views[i];
            if (image->layout.needs_update(v.aspect, v.base_mip, v.mip_count, v.base_layer, v.layer_count,
                                           v.expected.layout, v.expected.stage, v.expected.access)) { return false; }
            way.dyn_image_revs[i] = image->layout_rev;
        }
    }
    return true;
}

static void track_image(RecordContext::StageSetEntry& way, const TextureImage* image, bool depth,
                        const RecordContext::TrackedView& view) {
    if (way.dyn_image_overflow) { return; }
    for (uint8_t i = 0; i < way.dyn_image_count; ++i) {
        if (way.dyn_images[i] == image && way.dyn_views[i] == view) { return; }
    }
    if (!view.aspect || way.dyn_image_count == way.kMaxDynImages) {
        way.dyn_image_overflow = true;
        return;
    }
    const auto i = way.dyn_image_count++;
    way.dyn_images[i] = image;
    way.dyn_views[i] = view;
    way.dyn_image_revs[i] = image->layout_rev;
    if (depth) { way.dyn_depth_mask |= 1u << i; }
}

struct Backend::StageSetBuild {
    VkDescriptorBufferInfo resolved_dyn[asagiri_vk::kMaxDynamicCb];
    uint32_t offsets[asagiri_vk::kMaxDynamicCb];
    VkDescriptorSet set;
    bool compute, read_only;
    uint8_t color_general;
    uint64_t scaled_mask = 0, aspect_mask = 0;
};

static std::pair<uint32_t, uint32_t> target_aspect_extent(std::span<const Image> attachments, const Image& depth) {
    const TextureImage* target = nullptr;
    for (const auto& attachment : attachments) {
        if (attachment) {
            target = attachment.get();
            break;
        }
    }
    if (!target) { target = depth.get(); }
    return target ? std::pair<uint32_t, uint32_t>{target->width, target->height}
                  : std::pair<uint32_t, uint32_t>{0u, 0u};
}

bool Backend::build_stage_set(Batch& batch, Stage& stage, VkCommandBuffer cb, const Image& depth,
                              std::span<const Image> attachments, RecordContext::StageSetBucket* bucket,
                              StageSetBuild& build, std::string& error) {
    auto& [resolved_dyn, offsets, set, compute, stage_ro, stage_color_general, build_scaled_mask, build_aspect_mask] =
        build;
    const bool build_masks = stage.shader->key.stage == 1 && render_scale_ != 1.0f;
    const auto [target_w, target_h] =
        build_masks ? target_aspect_extent(attachments, depth) : std::pair<uint32_t, uint32_t>{0u, 0u};
    build_scaled_mask = 0;
    build_aspect_mask = 0;
    const auto& meta = stage.shader->bindings;
    RecordContext::StageSetEntry* cached = nullptr;
    if (bucket) {
        for (auto& way : bucket->ways) {
            if (!way.set) { cached = &way; break; }
        }
        if (!cached) {
            // Do not evict a persistent entry until the replacement proves cacheable.
            const bool persistent = batch.slot_stage_sets && stage.memo_id <= kMaxPersistMemoIds;
            cached = persistent ? &record_.pending_way : &bucket->ways[bucket->rr];
        }
        cached->set = VK_NULL_HANDLE;
        cached->dyn_image_count = cached->dyn_depth_mask = 0;
        cached->tex_gen = textures_.generation();
        cached->dyn_image_overflow = stage.indexed_stage != UINT32_MAX;
    }
    auto* local_bufs = record_.local_bufs;
    auto& writes = writes_;
    auto& texels = texels_;
    auto& colors = colors_;
    auto& shadows = shadows_;
    writes.clear();
    const auto tmpl = stage.shader->update_template;
    auto* slots = record_.slots;
    auto* types = record_.types;
    size_t n = 0;
    if (tmpl) { std::memset(slots, 0, stage.shader->template_slot_count * sizeof(*slots)); }
    else { writes.reserve(meta.entries.size()); }
    texels.resize(meta.entries.size());
    colors.clear();
    shadows.clear();
    if (!bind_indexed(batch, stage, cb, depth, stage_ro, attachments, stage_color_general,
                      colors, shadows, error)) { return false; }
    for (size_t i = 0; i < meta.entries.size(); ++i) {
        const auto& e = meta.entries[i];
        if (e.aux_flags & kSharedBinding) { continue; }
        auto& binding = stage.descriptors.view(batch.descriptors)[i];
        const auto type = effective_descriptor_type(meta, i);
        if (tmpl) { types[n] = type; }
        else {
            auto& write = writes.emplace_back();
            write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            write.dstBinding = e.binding;
            write.descriptorType = type;
            write.descriptorCount = e.descriptor_count;
        }
        if (cached && e.kind == ASAGIRI_BINDING_IMG) { cached->dyn_image_overflow = true; }
        if (e.binding == kArray || e.binding == kDepth) {
            const auto& array = e.binding == kDepth ? shadows : colors;
            if (array.size() != e.descriptor_count) { error = "invalid indexed texture array"; return false; }
            writes.back().pImageInfo = array.data();
        } else if (e.descriptor_type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER) {
            if (!bind_texel(batch, binding, cb, texels[i], error)) { return false; }
            if (tmpl) { slots[n].texel_view = texels[i]; }
            else { writes.back().pTexelBufferView = &texels[i]; }
        } else if (e.kind == ASAGIRI_BINDING_IMG || e.kind == ASAGIRI_BINDING_TEX) {
            if (e.kind == ASAGIRI_BINDING_TEX) {
                auto& sample = batch.desc_samples[binding.sample_index];
                if (sample.upload) { cached = nullptr; }
                binding.image = {};
                Image image;
                Sampler sampler;
                RecordContext::TrackedView view;
                const bool track_masks = build_masks && e.binding >= kTexFirst && e.binding < kTexLimit;
                if (!sampled(batch, cb, sample, depth, stage_ro, attachments, stage_color_general, binding.image,
                             error, (cached || track_masks) ? &image : nullptr,
                             cached ? &sampler : nullptr, cached ? &view : nullptr)) {
                    return false;
                }
                if (track_masks && image && image->is_scaled) {
                    const uint32_t slot = e.binding - kTexFirst;
                    build_scaled_mask |= uint64_t{1} << slot;
                    if (same_aspect(image->width, image->height, target_w, target_h)) {
                        build_aspect_mask |= uint64_t{1} << slot;
                    }
                }
                if (cached) {
                    // A read-only image this frame may become an attachment next frame.
                    track_image(*cached, image.get(), image == depth, view);
                    if (batch.slot_stage_sets && stage.memo_id <= kMaxPersistMemoIds) {
                        batch.slot_stage_sets->pin(image, sampler);
                    }
                }
            }
            if (tmpl) {
                slots[n].image.sampler = binding.image.sampler;
                slots[n].image.imageView = binding.image.imageView;
                slots[n].image.imageLayout = binding.image.imageLayout;
            } else { writes.back().pImageInfo = &binding.image; }
        } else {
            auto& info = tmpl ? slots[n].buffer : local_bufs[n];
            info = binding.host;
            if (e.kind == ASAGIRI_BINDING_AUX) {
                if (e.binding == kRs) { info = {constants_buffer(), kConstRsOffset, 32}; }
                if (e.binding == kSmap) { info = {constants_buffer(), kConstSmapOffset, 256}; }
            }
            const auto ds = meta.dynamic_cb_slot[i];
            const bool resolved = stage.dynamic(ds);
            const auto span = binding.device;
            if (resolved) {
                info = resolved_dyn[ds];
            } else if (binding.padded_slot != UINT32_MAX) {
                uint32_t offset;
                if (!buffers.resolve_padded(binding.padded_slot, info.buffer, offset)) {
                    error = "missing padded uniform buffer";
                    return false;
                }
                info.offset = offset;
                info.range = binding.padded_bytes;
            } else if (e.kind == ASAGIRI_BINDING_SSBO && span.size && (span.address & 63u)) {
                cached = nullptr;
                const auto& pending = record_.pending_ssbo_bounces;
                const auto it = std::find_if(pending.begin(), pending.end(), [&](const auto& b) {
                    return span.address == b.span.address && span.size == b.span.size;
                });
                if (it == pending.end()) { error = "missing storage buffer bounce"; return false; }
                info = {it->scratch_buffer, it->scratch_offset, span.size};
            } else if (span.size) {
                auto buffer = buffers.resolve_raw(span);
                if (!buffer) { error = "missing descriptor buffer"; return false; }
                info = {buffer->buffer, span.address - buffer->start, span.size};
                if (e.kind == ASAGIRI_BINDING_CB && ((span.address & 255) || span.size < e.source_offset)) {
                    cached = nullptr;
                    // The source can contain a prior GPU update. Copy on-device and pad a short binding with zeros.
                    const uint32_t bytes = std::clamp((e.source_offset + 15u) & ~15u, 16u, 65536u);
                    VkDeviceSize offset;
                    auto aligned = batch.scratch->allocate(buffers, batch.plan, bytes, 256, offset, error);
                    if (!aligned) { return false; }
                    record_.pass.end(*vk_, cb);
                    // RecordContext::access has already ordered prior writers of the source.
                    VkMemoryBarrier ready{};
                    ready.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
                    ready.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                    if (span.size < bytes) {
                        const auto tail = span.size & ~VkDeviceSize{3};
                        vk_->cmdFillBuffer(cb, aligned->buffer, offset + tail, bytes - tail, 0);
                        if (tail != span.size) {
                            ready.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                            vk_->cmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                    0, 1, &ready, 0, nullptr, 0, nullptr);
                        }
                    }
                    const VkBufferCopy copy{info.offset, offset, span.size};
                    vk_->cmdCopyBuffer(cb, buffer->buffer, aligned->buffer, 1, &copy);
                    record_.sources |= VK_PIPELINE_STAGE_TRANSFER_BIT;
                    ready.dstAccessMask = VK_ACCESS_UNIFORM_READ_BIT;
                    const auto stages = compute ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT :
                        stage.shader->key.stage == 0 ? VK_PIPELINE_STAGE_VERTEX_SHADER_BIT :
                        stage.shader->key.stage == 1 ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT :
                                                      VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT;
                    vk_->cmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, stages,
                                            0, 1, &ready, 0, nullptr, 0, nullptr);
                    info = {aligned->buffer, offset, bytes};
                }
            }
            if (ds != UINT8_MAX && !resolved) {
                split_dynamic_offset(info.offset, info.offset, offsets[ds]);
                resolved_dyn[ds] = info;
            }
            if (!tmpl) { writes.back().pBufferInfo = &info; }
        }
        ++n;
    }
    if (tmpl) {
        if (!batch.arena->resolve_template(*vk_, device_, stage.shader->set_layout, tmpl, {slots, n}, {types, n},
                                           stage.shader->uid, resource_destroy_gen(), set, error)) { return false; }
    } else if (!batch.arena->resolve(*vk_, device_, stage.shader->set_layout, writes, resource_destroy_gen(),
                                     set, error)) { return false; }
    if (cached && batch.storage_images.empty() && !stage_color_general) {
        cached->color_count = uint8_t(attachments.size());
        for (size_t i = 0; i < attachments.size(); ++i) { cached->colors[i] = attachments[i].get(); }
        cached->layout_rev = record_.image_layout_rev;
        cached->shader_uid = stage.shader->uid;
        cached->depth = depth.get();
        cached->depth_ro = stage_ro;
        cached->scaled_mask = build_scaled_mask;
        cached->aspect_mask = build_aspect_mask;
        cached->aspect_target_w = build_masks ? target_w : 0;
        cached->aspect_target_h = build_masks ? target_h : 0;
        cached->uses_dynamic_image = cached->dyn_image_count || cached->dyn_image_overflow;
        cached->effect_rev = record_.effect_point_rev;
        cached->dyn_count = meta.dyn_cb_count;
        cached->dyn_padded_mask = stage.dyn_padded_mask;
        std::copy_n(resolved_dyn, meta.dyn_cb_count, cached->dyn_info);
        std::copy_n(offsets, meta.dyn_cb_count, cached->dyn_static_off);
        cached->set = set;
        if (cached == &record_.pending_way) {
            auto& extra = batch.slot_stage_sets->extra_ways;
            if (bucket->extra_count < SlotStageSetCache::kMaxExtraWaysPerBucket) {
                extra.push_back({*cached, bucket->extra_head});
                bucket->extra_head = uint32_t(extra.size() - 1);
                ++bucket->extra_count;
            } else {
                // Previously only the four inline ways could be victims. A
                // cold overflow chain could permanently crowd out a hot loop.
                const auto local = std::size(bucket->ways);
                const unsigned victim = bucket->rr;
                if (victim < local) {
                    bucket->ways[victim] = *cached;
                } else {
                    auto i = bucket->extra_head;
                    for (auto n = local; n < victim; ++n) { i = extra[i].next; }
                    extra[i].entry = *cached;
                }
                bucket->rr = uint8_t((victim + 1) % (local + bucket->extra_count));
                if (batch.plan.profile) { ++record_.dyn_back_evict; }
            }
        } else {
            bucket->rr = (bucket->rr + 1) & 3;
        }
    }
    return true;
}

static bool visit_storage(Batch& batch, Work& work, auto visit) {
    for (auto& stage : work.stages.view(batch.stages)) {
        const auto& entries = stage.shader->bindings.entries;
        const auto bindings = stage.descriptors.view(batch.descriptors);
        for (size_t i = 0; i < entries.size(); ++i) {
            const auto& e = entries[i];
            const bool texel = e.descriptor_type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
            if (!texel && e.kind != ASAGIRI_BINDING_SSBO) { continue; }
            const auto span = bindings[i].device;
            if (span.valid() && !visit(span, texel || (e.aux_flags & 1), texel)) { return false; }
        }
    }
    return true;
}

// Reject unsupported aliases before submission. The recorder runs asynchronously
// and cannot return a refusal to the caller once the batch is published.
bool Backend::validate_ssbo_aliases(Batch& batch, Work& work, std::string& error) {
    return visit_storage(batch, work, [&](Span a, bool write, bool texel) {
        if (texel || !(a.address & 63u)) { return true; }
        return visit_storage(batch, work, [&](Span b, bool other_write, bool other_texel) {
            if ((!write && !other_write) || a.address >= b.address + b.size || b.address >= a.address + a.size ||
                (!other_texel && a.address == b.address && a.size == b.size)) { return true; }
            error = "overlapping unaligned writable storage buffers";
            return false;
        });
    });
}

bool Backend::bounce_ssbos(Batch& batch, Work& work, VkCommandBuffer cb, bool compute, std::string& error) {
    if (!batch.scratch) { error = "missing device scratch ring"; return false; }
    auto& pending = record_.pending_ssbo_bounces;
    bool any_writable = false;
    auto collect = [&](Span span, bool write, bool texel) {
        if (texel || !(span.address & 63u)) { return true; }
        any_writable |= write;
        for (auto& b : pending) {
            if (b.span.address == span.address && b.span.size == span.size) {
                b.writable |= write;
                return true;
            }
        }
        const auto* src = buffers.resolve_raw(span);
        if (!src) { error = "missing descriptor buffer"; return false; }
        auto& b = pending.emplace_back();
        b.span = span;
        b.writable = write;
        b.src_buffer = src->buffer;
        b.src_offset = span.address - src->start;
        auto aligned = batch.scratch->allocate(buffers, batch.plan, span.size, 64, b.scratch_offset, error);
        if (!aligned) { return false; }
        b.scratch_buffer = aligned->buffer;
        return true;
    };
    if (!visit_storage(batch, work, collect)) { return false; }
    if (pending.empty()) { return true; }
    record_.pass.end(*vk_, cb);
    for (const auto& b : pending) {
        const VkBufferCopy copy{b.src_offset, b.scratch_offset, b.span.size};
        vk_->cmdCopyBuffer(cb, b.src_buffer, b.scratch_buffer, 1, &copy);
    }
    VkMemoryBarrier ready{};
    ready.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    ready.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    ready.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | (any_writable ? VK_ACCESS_SHADER_WRITE_BIT : 0);
    const auto dst = compute ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT;
    vk_->cmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, dst, 0, 1, &ready, 0, nullptr, 0, nullptr);
    record_.sources |= VK_PIPELINE_STAGE_TRANSFER_BIT;
    return true;
}

bool Backend::bind_sets(Batch& batch, Work& work, VkCommandBuffer cb, VkPipelineLayout layout, bool compute,
                        const Image& depth, bool& read_only, std::span<const Image> attachments,
                        uint8_t& color_general_mask, std::string& error, uint64_t* scaled_mask,
                        uint64_t* aspect_mask) {
    auto& shadow = record_.shadow;
    BatchTimer timer(batch.plan.profile != nullptr, record_.sets_ticks);
    if (scaled_mask) { *scaled_mask = 0; }
    if (aspect_mask) { *aspect_mask = 0; }
    const auto [target_w, target_h] = target_aspect_extent(attachments, depth);
    record_.pending_ssbo_bounces.clear();
    if (work.has_unaligned_ssbo && !bounce_ssbos(batch, work, cb, compute, error)) { return false; }
    uint32_t dirty = 0;
    auto bind = [&](uint32_t index, VkDescriptorSet set, const uint32_t* offsets, uint32_t count) {
        if (!compute) {
            if (shadow.set_layout != layout) {
                shadow.set_layout = layout;
                std::fill_n(shadow.sets, 5, VK_NULL_HANDLE);
                std::fill_n(shadow.dyn_count, 5, 0);
            }
            auto& bound = shadow.sets[index];
            if (bound == set && shadow.dyn_count[index] == count &&
                std::equal(offsets, offsets + count, shadow.dyn_offsets[index])) { return; }
            shadow.dyn_count[index] = count;
            std::copy_n(offsets, count, shadow.dyn_offsets[index]);
            bound = set;
            if (index < 2) {
                dirty |= 1u << index;
                return;
            }
        }
        const auto point = compute ? VK_PIPELINE_BIND_POINT_COMPUTE : VK_PIPELINE_BIND_POINT_GRAPHICS;
        vk_->cmdBindDescriptorSets(cb, point, layout, index, 1, &set, count, count ? offsets : nullptr);
    };
    // Resolve storage views first so simultaneous sampled aliases can use the same GENERAL layout.
    if (work.storage) {
        batch.storage_images.clear();
        for (auto& stage : work.stages.view(batch.stages)) {
            const auto& entries = stage.shader->bindings.entries;
            for (size_t i = 0; i < entries.size(); ++i) {
                if (entries[i].descriptor_type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE &&
                    !bind_storage(batch, stage.descriptors.view(batch.descriptors)[i], entries[i].aux_flags, cb, error)) {
                    return false;
                }
            }
        }
    }
    // The batch pins device regions. Reuse a dynamic UBO backing across
    // adjacent slots and stages, even if a static descriptor resolved another.
    const DeviceBuffer* last_buf = nullptr;
    for (auto& stage : work.stages.view(batch.stages)) {
        const auto& meta = stage.shader->bindings;
        if (meta.entries.empty()) { continue; }
        StageSetBuild build;
        auto& resolved_dyn = build.resolved_dyn;
        auto& offsets = build.offsets;
        for (uint8_t d = 0; d < meta.dyn_cb_count; ++d) {
            const auto span = stage.dyn_cb[d];
            if (stage.dyn_padded_mask & (1u << d)) {
                VkBuffer slab{};
                if (!buffers.resolve_padded(uint32_t(span.address), slab, offsets[d])) {
                    error = "missing padded uniform buffer";
                    return false;
                }
                resolved_dyn[d] = {slab, 0, meta.dyn_cb_bytes[d]};
                continue;
            }
            if (!span.valid()) { continue; }
            if (!last_buf || span.address < last_buf->start || span.address + span.size > last_buf->end) {
                last_buf = buffers.resolve_raw(span);
                if (!last_buf) { error = "missing descriptor buffer"; return false; }
            }
            resolved_dyn[d] = {last_buf->buffer, 0, span.size};
            split_dynamic_offset(span.address - last_buf->start, resolved_dyn[d].offset, offsets[d]);
        }

        RecordContext::StageSetBucket* bucket = nullptr;
        if (!compute && stage.memo_id && batch.storage_images.empty()) {
            auto* slot = batch.slot_stage_sets;
            if (slot && stage.memo_id <= kMaxPersistMemoIds) {
                // Earlier stages can evict resources while resolving their descriptors.
                const auto dgen = resource_destroy_gen(), tgen = textures_.generation();
                if (slot->destroy_gen != dgen || slot->tex_gen != tgen) {
                    slot->clear_lookup(dgen, tgen);
                    slot->buckets.resize(size_t(batch.max_persist_memo_id) + 1);
                }
                bucket = &slot->buckets[stage.memo_id];
            } else {
                const auto base = slot ? kMaxPersistMemoIds + 1 : 0;
                bucket = &record_.transient_stage_sets[stage.memo_id - base];
            }
        }
        RecordContext::StageSetEntry* cached = nullptr;
        // Attribute a miss once to the closest compatible way. Prefer
        // range-only, then 4 GiB base, then ordinary vs padded regions.
        enum class Mismatch { None, Range, Base, Device, Slab, Padded, Unseen };
        auto backing = Mismatch::Unseen;
        bool layout_miss = false;
        if (bucket) {
            auto matches = [&](RecordContext::StageSetEntry& way) {
                if (!way.set || way.shader_uid != stage.shader->uid || way.dyn_count != meta.dyn_cb_count) { return false; }
                if (!layout_ok(way, record_, textures_.generation(), depth.get(), attachments)) {
                    layout_miss = true;
                    return false;
                }
                if (way.scaled_mask != 0) {
                    const bool stored_empty = way.aspect_target_w == 0 && way.aspect_target_h == 0;
                    const bool current_empty = target_w == 0 && target_h == 0;
                    if (stored_empty != current_empty) { return false; }
                    if (!stored_empty &&
                        !same_aspect(way.aspect_target_w, way.aspect_target_h, target_w, target_h)) {
                        return false;
                    }
                }
                auto reason = Mismatch::None;
                for (uint8_t d = 0; d < meta.dyn_cb_count; ++d) {
                    if (!stage.dynamic(d)) { offsets[d] = way.dyn_static_off[d]; continue; }
                    const auto& info = way.dyn_info[d];
                    const auto& current = resolved_dyn[d];
                    if (info.buffer == current.buffer && info.offset == current.offset && info.range == current.range) {
                        continue;
                    }
                    if (!batch.plan.profile) { return false; }
                    if (info.buffer != current.buffer) {
                        const bool mixed = (way.dyn_padded_mask ^ stage.dyn_padded_mask) & (1u << d);
                        const bool slab = stage.dyn_padded_mask & (1u << d);
                        reason = std::max(reason, mixed ? Mismatch::Padded : slab ? Mismatch::Slab : Mismatch::Device);
                    } else {
                        reason = std::max(reason, info.offset != current.offset ? Mismatch::Base : Mismatch::Range);
                    }
                }
                if (reason == Mismatch::None) { return true; }
                backing = std::min(backing, reason);
                return false;
            };
            for (auto& way : bucket->ways) {
                if (matches(way)) { cached = &way; break; }
            }
            if (!cached && bucket->extra_count) {
                // Only persistent slot buckets can link overflow nodes.
                for (auto i = bucket->extra_head; i != UINT32_MAX;) {
                    auto& node = batch.slot_stage_sets->extra_ways[i];
                    if (matches(node.entry)) { cached = &node.entry; break; }
                    i = node.next;
                }
            }
            if (cached) {
                auto& first = bucket->ways[0];
                if (cached != &first) {
                    // Move the complete entry, leaving overflow links in place.
                    std::swap(first, *cached);
                    cached = &first;
                }
                if (batch.plan.profile) { ++batch.prof_set_hit; }
                read_only |= cached->depth_ro;
                if (stage.shader->key.stage == 1) {
                    if (scaled_mask) { *scaled_mask = cached->scaled_mask; }
                    if (aspect_mask) { *aspect_mask = cached->aspect_mask; }
                }
                bind(meta.header.descriptor_set, cached->set, offsets, meta.dyn_cb_count);
                continue;
            }
        }
        if (batch.plan.profile) {
            ++batch.prof_set_miss;
            if (!stage.memo_id) { ++record_.miss_no_id; }
            else if (bucket && std::none_of(std::begin(bucket->ways), std::end(bucket->ways),
                                           [](const auto& way) { return way.set; })) { ++record_.miss_first_use; }
            else if (backing != Mismatch::Unseen) {
                ++record_.miss_dyn_backing;
                if (backing == Mismatch::Range) { ++record_.dyn_back_range; }
                else if (backing == Mismatch::Base) { ++record_.dyn_back_base; }
                else if (backing == Mismatch::Device) { ++record_.dyn_back_dev; }
                else if (backing == Mismatch::Slab) { ++record_.dyn_back_slab; }
                else { ++record_.dyn_back_pad; }
            }
            else if (layout_miss) { ++record_.miss_layout; }
            else { ++record_.miss_other; }
        }
        build.compute = compute;
        build.read_only = false;
        build.color_general = 0;
        if (!build_stage_set(batch, stage, cb, depth, attachments, bucket, build, error)) { return false; }
        read_only |= build.read_only;
        color_general_mask |= build.color_general;
        if (stage.shader->key.stage == 1) {
            if (scaled_mask) { *scaled_mask = build.scaled_mask; }
            if (aspect_mask) { *aspect_mask = build.aspect_mask; }
        }
        bind(meta.header.descriptor_set, build.set, offsets, meta.dyn_cb_count);
    }
    if (dirty == 3) {
        // Vulkan orders dynamic offsets by set, then by binding within that set.
        uint32_t combined[2 * asagiri_vk::kMaxDynamicCb];
        const auto vs = shadow.dyn_count[0], fs = shadow.dyn_count[1];
        std::copy_n(shadow.dyn_offsets[0], vs, combined);
        std::copy_n(shadow.dyn_offsets[1], fs, combined + vs);
        vk_->cmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 2, shadow.sets,
                                   vs + fs, vs + fs ? combined : nullptr);
    } else if (dirty) {
        const auto index = dirty - 1;
        const auto count = shadow.dyn_count[index];
        vk_->cmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, index, 1, shadow.sets + index,
                                   count, count ? shadow.dyn_offsets[index] : nullptr);
    }
    return true;
}

} // namespace asagiri_res
