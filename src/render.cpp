// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "backend.h"

#include <algorithm>
#include <bit>
#include <cstring>

namespace asagiri_res {

namespace {
// Sorted, disjoint guest intervals since the last dependency. Adjacent streams collapse
// into one entry, but adjacent draws do not count as overlapping writes.
auto first_candidate(std::vector<Span>& spans, Span span) {
    return std::lower_bound(spans.begin(), spans.end(), span.address,
                            [](Span s, uint64_t address) { return s.address + s.size < address; });
}

bool overlaps(std::vector<Span>& spans, Span span) {
    // Sorted and disjoint: front/back maintain the exact bounding box even
    // through coalescing, deferred XFB flushes and barrier clears.
    if (spans.empty() || span.address + span.size <= spans.front().address ||
        span.address >= spans.back().address + spans.back().size) { return false; }
    auto it = first_candidate(spans, span);
    if (it != spans.end() && it->address + it->size == span.address) { ++it; }
    return it != spans.end() && it->address < span.address + span.size;
}

void include(std::vector<Span>& spans, Span span, uint64_t& low, uint64_t& high) {
    low = std::min(low, span.address);
    high = std::max(high, span.address + span.size);
    auto first = first_candidate(spans, span);
    auto end = span.address + span.size;
    auto last = first;
    while (last != spans.end() && last->address <= end) {
        span.address = std::min(span.address, last->address);
        end = std::max(end, last->address + last->size);
        ++last;
    }
    if (first == last) { spans.insert(first, span); }
    else {
        *first = {span.address, end - span.address};
        spans.erase(first + 1, last);
    }
}
} // namespace

bool RecordContext::overlaps_any(Span span) {
    return overlaps(written, span) || overlaps(read, span) || overlaps(pending_xfb_spans, span);
}

void RecordContext::defer_control(Span span) {
    include(pending_xfb_spans, span, written_min, written_max);
    ++written_rev;
}

void RecordContext::barrier(const VulkanLoader& vk, VkCommandBuffer cb) {
    ++barrier_serial;
    flush_xfb_control(vk, cb);
    // ALL_GRAPHICS already covers the indexed fetch marker on this barrier.
    sources &= ~VK_PIPELINE_STAGE_VERTEX_INPUT_BIT;
    // Also reset after flushing a deferred span whose command failed to queue.
    written_min = read_min = UINT64_MAX;
    written_max = read_max = 0;
    pass.end(vk, cb);
    if (!sources) { return; }
    VkMemoryBarrier dependency{};
    dependency.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    dependency.srcAccessMask = writes;
    dependency.dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT |
                               VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                               VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    VkPipelineStageFlags dst = VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                               VK_PIPELINE_STAGE_TRANSFER_BIT;
    if (vk.has_transform_feedback) {
        dst |= VK_PIPELINE_STAGE_TRANSFORM_FEEDBACK_BIT_EXT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT;
        dependency.dstAccessMask |= VK_ACCESS_TRANSFORM_FEEDBACK_COUNTER_READ_BIT_EXT |
                                    VK_ACCESS_TRANSFORM_FEEDBACK_COUNTER_WRITE_BIT_EXT |
                                    VK_ACCESS_TRANSFORM_FEEDBACK_WRITE_BIT_EXT;
    }
    vk.cmdPipelineBarrier(cb, sources, dst, 0, 1, &dependency, 0, nullptr, 0, nullptr);
    written.clear();
    ++written_rev;
    read.clear();
    sources = writes = 0;
    storage_written = counters_written = false;
}

void RecordContext::before_transfer(const VulkanLoader& vk, VkCommandBuffer cb, Span span, bool write) {
    pass.end(vk, cb);
    if (overlaps(pending_xfb_spans, span) || overlaps(written, span) || (write && overlaps(read, span))) {
        barrier(vk, cb);
    }
}

void RecordContext::transfer(Span dst, Span src) {
    sources |= VK_PIPELINE_STAGE_TRANSFER_BIT;
    if (dst.valid()) {
        writes |= VK_ACCESS_TRANSFER_WRITE_BIT;
        include(written, dst, written_min, written_max);
        ++written_rev;
    }
    if (src.valid()) { include(read, src, read_min, read_max); }
}

static uint64_t region_bit(uint64_t region) {
    return (region * 0x9e3779b97f4a7c15ull) >> 54;
}

void RecordContext::index_batch_writes(const Batch& batch) {
    std::fill_n(write_region_bloom, std::size(write_region_bloom), 0);
    batch_write_min = UINT64_MAX;
    batch_write_max = 0;
    write_region_all = false;
    write_regions_ready = true;
    for (auto [start, end] : batch.plan.batch_writes.entries()) {
        batch_write_min = std::min(batch_write_min, start);
        batch_write_max = std::max(batch_write_max, end);
        const auto first = start >> 20, last = (end - 1) >> 20;
        if (last - first >= 64) { write_region_all = true; }
        if (write_region_all) { continue; }
        for (auto region = first; region <= last; ++region) {
            const auto bit = region_bit(region);
            write_region_bloom[bit >> 6] |= uint64_t{1} << (bit & 63);
        }
    }
}

bool RecordContext::may_overlap_batch_write(const Batch& batch, Span span) const {
    // Standalone recording without begin() lacks a complete plan of future writes.
    if (!write_regions_ready) { return true; }
    const auto end = span.address + span.size;
    if (batch.plan.writes.empty() || end <= batch_write_min || span.address >= batch_write_max) { return false; }
    if (!write_region_all) {
        auto has = [&](uint64_t region) {
            const auto bit = region_bit(region);
            return write_region_bloom[bit >> 6] & (uint64_t{1} << (bit & 63));
        };
        const auto first = span.address >> 20, last = (end - 1) >> 20;
        if (first == last && !has(first)) { return false; }
        if (last == first + 1 && !has(first) && !has(last)) { return false; }
    }
    // Region collisions and wide spans still need an exact byte-range test.
    return batch.plan.batch_writes.overlaps_gpu_written(span.address, span.size);
}

void RecordContext::access(Batch& batch, Work& work, const State& state, const asagiri_op::Draw* draw,
                           const VulkanLoader& vk, VkCommandBuffer cb) {
    BatchTimer timer(batch.plan.profile != nullptr, access_ticks);
    // Check the complete draw before publishing any of its aliases. Otherwise an SSBO
    // read and write in the same draw would create a dependency on the draw itself.
    const auto stages = work.stages.view(batch.stages);
    // Read-only draws can publish the reads from a complete hazard scan.
    // Writers still need a second walk, after checking all aliases.
    const bool single_pass = draw && written_max && !work.buffer_writer && !work.feedback_mask && !work.storage;
    Span relevant[16];
    unsigned rel_count = 0;
    bool overflow = false;
    auto visit = [&](bool publish, auto use) {
        for (auto& stage : stages) {
            // A memo hit shares static descriptors, but each draw can read a different UBO.
            const auto& meta = stage.shader->bindings;
            for (unsigned d = 0; d < meta.dyn_cb_count; ++d) {
                if (stage.dyn_cb[d].valid() && use(stage.dyn_cb[d], false, false)) { return true; }
            }
            if (!stage.static_dev_mask && !stage.static_dev_overflow) { continue; }
            // Static read publication survives a new write. The hazard check
            // must be repeated after every write, including deferred control.
            auto* stamp = stage.memo_id && !work.buffer_writer ? &memo_access[stage.memo_id] : nullptr;
            if (stamp) {
                if (publish) {
                    if (stamp->pub_barrier == barrier_serial) { continue; }
                } else if (stamp->check_barrier == barrier_serial && stamp->check_written_rev == written_rev &&
                           (!single_pass || stamp->pub_barrier == barrier_serial)) {
                    continue;
                }
            }
            const auto bindings = stage.descriptors.view(batch.descriptors);
            auto visit_static = [&](size_t i) {
                const auto& e = meta.entries[i];
                const bool write = (e.kind == ASAGIRI_BINDING_SSBO && (e.aux_flags & 1)) ||
                                   e.descriptor_type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
                return use(bindings[i].device, write, false);
            };
            if (stage.static_dev_overflow) {
                for (size_t i = 0; i < meta.entries.size(); ++i) {
                    const auto d = meta.dynamic_cb_slot[i];
                    if (stage.dynamic(d)) { continue; }
                    if (bindings[i].device.valid() && visit_static(i)) { return true; }
                }
            } else {
                for (auto bits = stage.static_dev_mask; bits; bits &= bits - 1) {
                    if (visit_static(std::countr_zero(bits))) { return true; }
                }
            }
            if (stamp) {
                if (publish) { stamp->pub_barrier = barrier_serial; }
                else {
                    stamp->check_barrier = barrier_serial;
                    stamp->check_written_rev = written_rev;
                }
            }
        }
        if (!draw) { return false; }
        for (unsigned bits = work.used_streams; bits; bits &= bits - 1) {
            const auto& b = state.bindings.vb[std::countr_zero(bits)];
            if (b.addr && b.size && use(Span{b.addr, b.size}, false, false)) { return true; }
        }
        if (draw->kind >= asagiri_vk::kDrawKindIndexed && !work.indices.valid()) {
            if (use(Span{draw->address, uint64_t(draw->count) << draw->type}, false, false)) { return true; }
        }
        for (unsigned i = 0; i < asagiri_op::kMaxXfbStreams; ++i) {
            if (work.feedback_mask & (1u << i)) {
                const auto& b = state.bindings.xfb[i];
                if (use(Span{b.addr, b.size}, true, true)) { return true; }
            }
        }
        return false;
    };
    auto lookup = [&](Span span) -> ReadSeen& {
        const auto hash = (span.address ^ std::rotl(span.size, 31)) * 0x9e3779b185ebca87ull;
        return read_seen[hash >> 53];
    };
    auto published = [&](const ReadSeen& seen, Span span) {
        return seen.barrier == barrier_serial && seen.address == span.address && seen.size == span.size;
    };
    bool hazard = (work.feedback_mask && counters_written) || (work.storage && storage_written);
    if (!hazard && (written_max || ((work.buffer_writer || work.feedback_mask) && read_max))) {
        hazard = visit(false, [&](Span span, bool write, bool) {
            if (!write && !work.storage && !may_overlap_batch_write(batch, span)) { return false; }
            if (single_pass) {
                if (rel_count < std::size(relevant)) { relevant[rel_count++] = span; }
                else { overflow = true; }
            }
            const auto end = span.address + span.size;
            if (span.address < written_max && end > written_min) {
                if (!write) {
                    const auto& seen = lookup(span);
                    if (published(seen, span) && seen.revision == written_rev) { return false; }
                }
                if (overlaps(pending_xfb_spans, span) || overlaps(written, span)) { return true; }
            }
            return write && span.address < read_max && end > read_min && overlaps(read, span);
        });
    }
    if (hazard) { barrier(vk, cb); }
    // Keep the execution dependency even if every read is filtered out.
    sources |= draw ? VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    if (work.storage) {
        storage_written = true;
        writes |= VK_ACCESS_SHADER_WRITE_BIT;
    }
    if (batch.plan.writes.empty()) { return; }
    // A writer and a reader in this draw may alias. Reads were checked
    // against the revision *before* any of this draw's writes were published.
    const auto checked_rev = written_rev;
    auto publish_read = [&](Span span) {
        auto& seen = lookup(span);
        if (!published(seen, span)) { include(read, span, read_min, read_max); }
        seen = {span.address, span.size, barrier_serial, checked_rev};
    };
    // A hazard short-circuits the scan, and its barrier invalidates any prior
    // publications. In that case (or on overflow), replay the entire draw.
    if (single_pass && !hazard && !overflow) {
        for (unsigned i = 0; i < rel_count; ++i) { publish_read(relevant[i]); }
        for (const auto& stage : stages) {
            if (stage.memo_id && (stage.static_dev_mask || stage.static_dev_overflow)) {
                memo_access[stage.memo_id].pub_barrier = barrier_serial;
            }
        }
        return;
    }
    visit(true, [&](Span span, bool write, bool capture) {
        if (write) {
            include(written, span, written_min, written_max);
            ++written_rev;
        } else {
            if (!work.storage && !may_overlap_batch_write(batch, span)) { return false; }
            publish_read(span);
        }
        if (capture) {
            counters_written = true;
            sources |= VK_PIPELINE_STAGE_TRANSFORM_FEEDBACK_BIT_EXT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT;
            writes |= VK_ACCESS_TRANSFORM_FEEDBACK_WRITE_BIT_EXT | VK_ACCESS_TRANSFORM_FEEDBACK_COUNTER_WRITE_BIT_EXT;
        } else if (write) {
            writes |= VK_ACCESS_SHADER_WRITE_BIT;
        }
        return false;
    });
}

Image Backend::texture(Batch& batch, asagiri_objects::Identity id, std::string& error, ScaleMode mode) {
    const auto* found = batch.objects.pinned(id);
    if (!found) { error = "missing texture descriptor"; return {}; }
    auto image = textures_.resolve(std::get<asagiri_texture_desc>(**found), error, id.generation, mode);
    if (image) { batch.pin(image); }
    return image;
}

bool Backend::move(Batch& batch, VkCommandBuffer cb, const Image& image, const ImageViewKey& view,
                   VkImageLayout layout, std::string& error) {
    auto next = sampled_state(layout);
    auto& stage = next.stage;
    auto& access = next.access;
    switch (layout) {
        case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
            stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
            access = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            break;
        case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
            stage = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
            access = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            break;
        case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
        case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
            stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
            access = layout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL ? VK_ACCESS_TRANSFER_READ_BIT :
                                                                      VK_ACCESS_TRANSFER_WRITE_BIT;
            break;
        case VK_IMAGE_LAYOUT_GENERAL:
            access |= VK_ACCESS_SHADER_WRITE_BIT;
            if (image->usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) {
                stage |= VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
                access |= VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            }
            break;
        default: break;
    }
    if (!image->layout.needs_update(view.aspect, view.base_mip, view.mip_count, view.base_layer, view.layer_count,
                                    layout, stage, access)) { return true; }
    record_.pass.end(*vk_, cb);
    if (image->touched_serial != batch.plan.serial) {
        batch.pin(image);
        batch.layout_rollback.emplace_back(image.get(), image->layout);
        image->touched_serial = batch.plan.serial;
    }
    if (!image->layout.transition(cb, vk_->cmdPipelineBarrier, image->image, view.aspect, view.base_mip,
                                  view.mip_count, view.base_layer, view.layer_count, layout, stage, access)) {
        error = "invalid image subresource transition";
        return false;
    }
    ++image->layout_rev;
    // The overflow fallback also covers stencil-only views that can
    // transition both depth/stencil planes back to shader read-only.
    ++record_.image_layout_rev;
    return true;
}

bool Backend::attachments(Batch& batch, const State& state, bool discard, bool preparing,
                          asagiri_vk::RenderTargets& targets, std::array<Image, 9>& images,
                          std::array<ImageViewKey, 9>& views, std::string& error) {
    using namespace asagiri_vk;
    targets.color_count = discard ? 0 : state.framebuffer.count;
    auto attachment = [&](const asagiri_op::Target& t, uint32_t i, RenderAttachment& a) {
        if (!t.texture) { return true; }
        auto& image = images[i];
        const asagiri_objects::Identity id{ASAGIRI_OBJECT_TEXTURE, t.texture, t.generation};
        if (preparing) {
            image = submit_tex_init_.resolve(std::get<asagiri_texture_desc>(*batch.objects.at(id)), error,
                                             t.generation, ScaleMode::Target);
        } else {
            const auto* found = batch.objects.pinned(id);
            if (!found) { error = "missing texture descriptor"; return false; }
            image = textures_.resolve(std::get<asagiri_texture_desc>(**found), error, t.generation,
                                      ScaleMode::Target);
            if (image) { batch.pin(image); }
        }
        if (!image) { return false; }
        auto& key = views[i];
        key.is_attachment = true;
        key.format = image->format.vk_format;
        key.aspect = image->format.aspect;
        if (t.has_view) {
            if (t.view.flags & 1) { key.base_mip = t.view.base_level; }
            if (t.view.flags & 2) {
                key.base_layer = t.view.base_layer;
                key.layer_count = std::max(1u, t.view.layer_count);
            }
            if (t.view.flags & 4) {
                key.format = asagiri_tex::map_nvn_format(t.view.format, memory_.d24s8_supported()).vk_format;
            }
        }
        if (key.layer_count > 1) { key.view_type = VK_IMAGE_VIEW_TYPE_2D_ARRAY; }
        a.view = preparing ? submit_tex_init_.view(*image, key, error) : textures_.view(*image, key, error);
        if (!a.view) { return false; }
        a.format = key.format;
        a.layers = key.layer_count;
        a.extent = {std::max(1u, (image->is_scaled ? image->scaled_width : image->width) >> key.base_mip),
                    std::max(1u, (image->is_scaled ? image->scaled_height : image->height) >> key.base_mip)};
        a.samples = image->samples;
        a.defined = image->layout.state(key.base_mip, key.base_layer)->layout != VK_IMAGE_LAYOUT_UNDEFINED;
        return true;
    };
    for (uint32_t i = 0; i < targets.color_count; ++i) {
        if (!attachment(state.framebuffer.color[i], i, targets.color[i])) { return false; }
    }
    if (!discard && !attachment(state.framebuffer.depth, 8, targets.depth)) { return false; }

    return true;
}

bool Backend::record_targets(Batch& batch, const State& state, bool discard, std::string& error) {
    BatchTimer timer(batch.plan.profile != nullptr, record_.targets_ticks);
    auto& m = record_.memo;
    if (!m.valid || m.discard != discard || m.tex_gen != textures_.generation() ||
        !same_framebuffer(m.key, state.framebuffer)) {
        m.valid = false;
        m.targets = {};
        m.images = {};
        m.views = {};
        if (!attachments(batch, state, discard, false, m.targets, m.images, m.views, error) ||
            !asagiri_vk::describe_targets(m.targets, m.description, error)) { return false; }
        m.key = state.framebuffer;
        m.discard = discard;
        m.tex_gen = textures_.generation();
        m.valid = true;
    } else {
        // A preceding clear or draw may have initialized an attachment.
        for (size_t i = 0; i < m.images.size(); ++i) {
            auto& a = i == 8 ? m.targets.depth : m.targets.color[i];
            if (!a.defined && m.images[i]) {
                const auto& v = m.views[i];
                a.defined = m.images[i]->layout.state(v.base_mip, v.base_layer)->layout != VK_IMAGE_LAYOUT_UNDEFINED;
            }
        }
    }
    return true;
}

bool Backend::validate_render(Batch& batch, Work& work, const State& state, const asagiri_vk::GraphicsOp& op,
                              uint32_t mask, std::string& error, bool framebuffer_checked) {
    BatchTimer timer(batch.plan.profile != nullptr, batch.prof_validate_ticks);
    auto& cache = batch.prep_cache;
    auto& targets = cache.targets;
    auto& images = cache.images;
    auto& views = cache.views;
    const auto* draw = op.draw;
    const bool discard = draw && state.pipeline.raster.discard;
    const auto& fb = state.framebuffer;
    const bool hit = cache.fb_valid && cache.fb_discard == discard && cache.tex_gen == submit_tex_init_.generation() &&
                     (framebuffer_checked || same_framebuffer(cache.fb_key, fb));
    if (!hit) {
        cache.fb_valid = false;
        targets = {};
        images = {};
        views = {};
        if (!attachments(batch, state, discard, true, targets, images, views, error)) { return false; }
        ++cache.fb_serial;
    }
    if (work.storage) {
        for (auto& stage : work.stages.view(batch.stages)) {
            for (const auto& d : stage.descriptors.view(batch.descriptors)) {
                if (!d.storage_gva) { continue; }
                for (unsigned i = 0; i < targets.color_count; ++i) {
                    if (images[i] && images[i]->gva == d.storage_gva) {
                        error = "simultaneous storage and color attachment writes";
                        return false;
                    }
                }
            }
        }
    }
    // Vertex input survives unrelated fixed state, topology and attachment changes.
    const bool input_hit = draw && cache.gfx_valid && cache.gfx_layout_rev == state.vertex_layout_rev &&
                           cache.gfx_in_mask == mask && cache.gfx_vb_mask == state.bindings.vb_mask;
    if (input_hit) {
        work.used_streams = cache.used_streams;
        if (cache.gfx_fb_serial == cache.fb_serial && cache.gfx_pipe_rev == batch.pipe_rev &&
            cache.gfx_draw_mode == draw->mode && cache.gfx_depth_ro == targets.depth_read_only) { return true; }
    }
    if (!asagiri_vk::validate_graphics(targets, state, op, mask, error, &work.used_streams, input_hit)) {
        return false;
    }
    if (!hit) {
        for (unsigned i = 0; i < images.size(); ++i) {
            if (images[i]) { submit_tex_init_.define(images[i], views[i]); }
        }
        cache.fb_key = fb;
        cache.fb_discard = discard;
        cache.tex_gen = submit_tex_init_.generation();
        cache.fb_valid = true;
    }
    if (draw) {
        cache.gfx_valid = true;
        cache.gfx_fb_serial = cache.fb_serial;
        cache.gfx_pipe_rev = batch.pipe_rev;
        cache.gfx_layout_rev = state.vertex_layout_rev;
        cache.used_streams = work.used_streams;
        cache.gfx_vb_mask = state.bindings.vb_mask;
        cache.gfx_in_mask = mask;
        cache.gfx_draw_mode = draw->mode;
        cache.gfx_depth_ro = targets.depth_read_only;
    }
    return true;
}

void Backend::flush_ssbo_writebacks(VkCommandBuffer cb, bool compute) {
    const auto& pending = record_.pending_ssbo_bounces;
    if (std::none_of(pending.begin(), pending.end(), [](const auto& b) { return b.writable; })) { return; }
    if (!compute) { record_.pass.end(*vk_, cb); }
    // The shader may leave part of the initial copy untouched.
    VkMemoryBarrier ready{};
    ready.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    ready.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    ready.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    const auto src = compute ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT;
    vk_->cmdPipelineBarrier(cb, src | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                            0, 1, &ready, 0, nullptr, 0, nullptr);
    for (const auto& b : pending) {
        if (!b.writable) { continue; }
        const VkBufferCopy copy{b.scratch_offset, b.src_offset, b.span.size};
        vk_->cmdCopyBuffer(cb, b.scratch_buffer, b.src_buffer, 1, &copy);
    }
    record_.sources |= VK_PIPELINE_STAGE_TRANSFER_BIT;
    record_.writes |= VK_ACCESS_TRANSFER_WRITE_BIT;
}

bool Backend::render_dispatch(Batch& batch, Work& work, VkCommandBuffer cb, State& state,
                              const asagiri_op::Dispatch& d, std::string& error) {
    using namespace asagiri_vk;
    RecordContext::BounceScope cleanup{record_};
    VkPipelineLayout layout{};
    if (!d.x || !d.y || !d.z) { return true; }
    record_.barrier(*vk_, cb);
    record_.shadow.invalidate_graphics();
    record_.access(batch, work, state, nullptr, *vk_, cb);
    BatchTimer shader_timer(batch.plan.profile != nullptr, record_.shader_ticks);
    VkPipeline pipeline{};
    auto& stage = work.stages.view(batch.stages).front();
    ShaderRef shader = batch.shaders.at(stage.shader->key);
    if (!shaders_.specialize(shader, stage.interface_key, error) ||
        !shaders_.compute_pipeline(shader, layout, pipeline, error)) { return false; }
    stage.shader = shader.get();
    shader_timer.finish();
    bool read_only = false;
    uint8_t unused = 0;
    if (!bind_sets(batch, work, cb, layout, true, {}, read_only, {}, unused, error)) { return false; }
    if (work.storage) { batch.storage_images.clear(); }
    vk_->cmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vk_->cmdDispatch(cb, d.x, d.y, d.z);
    if (work.has_unaligned_ssbo) { flush_ssbo_writebacks(cb, true); }
    return true;
}

bool Backend::render(Batch& batch, Work& work, VkCommandBuffer cb, State& state, const asagiri_vk::GraphicsOp& op,
                     std::string& error) {
    using namespace asagiri_vk;
    RecordContext::BounceScope cleanup{record_};
    auto& pass = record_.pass;
    auto& shadow = record_.shadow;
    const auto clears = pass.clear_serial();
    VkPipelineLayout layout{};
    uint64_t scaled_mask = 0, aspect_mask = 0;
    const auto* draw = op.draw;
    if (draw) {
        apply_draw(state, *draw);
        if (empty_draw(*draw)) { return true; }
    }

    const bool discard = draw && state.pipeline.raster.discard;
    if (!record_targets(batch, state, discard, error)) { return false; }
    auto& memo = record_.memo;
    // Only these two layout flags vary per operation. The active pass owns
    // its own snapshot, so reset the flags even for clears and reuse the views.
    auto& targets = memo.targets;
    targets.depth_read_only = false;
    targets.color_general_mask = 0;
    const auto& images = memo.images;
    const auto& views = memo.views;

    GraphicsShaders shaders{};
    if (draw) {
        record_.access(batch, work, state, draw, *vk_, cb);
        BatchTimer shader_timer(batch.plan.profile != nullptr, record_.shader_ticks);
        // shader_get has no draw state. Match the interface to the consumed
        // attributes and the actual attachment slots, including holes in the MRT.
        for (auto& stage : work.stages.view(batch.stages)) {
            const auto* base = stage.shader;
            const auto st = base->key.stage;
            auto key = stage.interface_key;
            auto classify = [](uint32_t slot, VkFormat format, uint32_t& integer, uint32_t& sign) {
                const auto type = numeric(format);
                if (type != Numeric::Float) { integer |= 1u << slot; }
                if (type == Numeric::Sint) { sign |= 1u << slot; }
            };
            if (st == 0) {
                if (memo.vs_base != base || memo.vs_layout_rev != state.vertex_layout_rev) {
                    memo.vs_base = base;
                    memo.vs_layout_rev = state.vertex_layout_rev;
                    memo.vs_integer = memo.vs_sign = 0;
                    const auto& inputs = state.pipeline.vertex_layout;
                    for (uint32_t i = 0; i < inputs.attrib_count; ++i) {
                        const auto& attr = inputs.attribs[i];
                        if (attr.enabled && (base->bindings.header.in_mask & (1u << i))) {
                            classify(i, vertex_format(attr.format_index), memo.vs_integer, memo.vs_sign);
                        }
                    }
                }
                key.integer |= memo.vs_integer;
                key.sign |= memo.vs_sign;
            } else if (st == 1) {
                key.dual_src = targets.color_count == 1 && state.pipeline.bind_state[0].blend_enable[0] &&
                               uses_dual_src_blend(state.pipeline, targets);
                for (uint32_t i = 0; i < targets.color_count; ++i) {
                    classify(i, targets.color[i].format, key.integer, key.sign);
                }
            }
            auto& variant = memo.variants[st];
            if (variant.base != base || variant.key != key) {
                ShaderRef shader = batch.shaders.at(base->key);
                if (!shaders_.specialize(shader, key, error) || !shaders_.materialize(shader, error)) { return false; }
                variant = {base, key, std::move(shader)};
            }
            stage.shader = variant.shader.get();
            shaders[st] = stage.shader;
        }
        if (memo.layout && work.stages.count == 2 && shaders[0] && shaders[1] &&
            memo.uids[0] == shaders[0]->uid && memo.uids[1] == shaders[1]->uid &&
            !memo.uids[2] && !memo.uids[3] && !memo.uids[4]) {
            layout = memo.layout;
        } else {
            std::array<uint64_t, 5> uids{};
            for (size_t i = 0; i < shaders.size(); ++i) {
                if (shaders[i]) { uids[i] = shaders[i]->uid; }
            }
            if (!memo.layout || memo.uids != uids) {
                if (!shaders_.graphics_layout(shaders, memo.layout, error)) { return false; }
                memo.uids = uids;
            }
            layout = memo.layout;
        }
        shader_timer.finish();
        // Resolve descriptors first. Each image transition or scratch copy closes an
        // open scope before recording commands. This also establishes depth_read_only.
        if (!bind_sets(batch, work, cb, layout, false, images[8], targets.depth_read_only,
                       {images.data(), targets.color_count}, targets.color_general_mask, error,
                       &scaled_mask, &aspect_mask)) { return false; }
    }
    BatchTimer pipe_timer(batch.plan.profile != nullptr, record_.pipe_draw_ticks);
    VertexBindings bindings;
    if (draw) {
        if (!pipelines_.bind(cb, targets, state, *draw, shaders, layout, bindings, error, &shadow,
                             &memo.description)) { return false; }
        state.dirty_mask = 0;
        state.dynamic_dirty_mask = 0;
        if (bindings.has_scaled) { pass.end(*vk_, cb); }
    }
    pipe_timer.split(record_.targets_ticks);
    const bool continuing = pass.matches(targets);
    if (!continuing) { pass.end(*vk_, cb); }
    for (uint32_t i = 0; i < targets.color_count; ++i) {
        if (work.storage && batch.storage_images.contains(images[i].get())) {
            error = "simultaneous storage and color attachment writes";
            return false;
        }
        const auto color_layout = targets.color_general_mask & (1u << i) ? VK_IMAGE_LAYOUT_GENERAL :
                                                                          VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        if (!continuing && images[i] && !move(batch, cb, images[i], views[i], color_layout, error)) {
            return false;
        }
    }
    if (work.storage) { batch.storage_images.clear(); }
    const auto depth_layout = targets.depth_read_only ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL :
                                                        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    if (!continuing && images[8] && !move(batch, cb, images[8], views[8], depth_layout, error)) { return false; }

    pipe_timer.split(record_.pipe_draw_ticks);
    bool ok;
    if (draw) {
        uint32_t changed = 0;
        // Unscaled inputs always use their own slot as source, so the live mask
        // identifies all sources unless either draw uses a conversion stream.
        const bool same_sources = shadow.vb_used_mask && bindings.used_mask == shadow.vb_used_mask &&
                                  !bindings.has_scaled && !shadow.vb_scaled && !state.vb_dirty_mask;
        for (auto bits = same_sources ? 0u : bindings.used_mask; bits; bits &= bits - 1) {
            const auto slot = std::countr_zero(bits);
            VkBuffer vertex = constants_buffer();
            VkDeviceSize offset = kConstVertexOffset;
            VkDeviceSize size = kConstRsOffset - kConstVertexOffset;
            if (slot != 16) {
                const auto source = bindings.source[slot];
                const auto scale = bindings.scale[slot];
                // A converted stream needs a fresh snapshot even if its source binding is unchanged.
                if (scale == VertexScale::None && !(state.vb_dirty_mask & (1u << source)) &&
                    (shadow.vb_used_mask & (1u << slot)) && shadow.vb_source[slot] == source &&
                    shadow.vb_scale[slot] == scale) { continue; }
                shadow.vb_source[slot] = uint8_t(source);
                shadow.vb_scale[slot] = scale;
                if (const auto* binding = state.bindings.find_buffer(2, 0, source)) {
                    const auto& b = *binding;
                    const auto buffer = buffers.resolve_raw({b.addr, b.size});
                    if (!buffer) { error = "missing vertex stream"; return false; }
                    vertex = buffer->buffer;
                    offset = b.addr - buffer->start;
                    size = b.size;
                    if (scale != VertexScale::None &&
                        !scale_vertex(batch, cb, scale, b.size, vertex, offset, error)) {
                        return false;
                    }
                }
            }
            if (vertex != shadow.vertices[slot] || offset != shadow.offsets[slot] || size != shadow.sizes[slot]) {
                changed |= 1u << slot;
                shadow.vertices[slot] = vertex;
                shadow.offsets[slot] = offset;
                shadow.sizes[slot] = size;
            }
        }
        shadow.vb_used_mask = bindings.used_mask;
        shadow.vb_scaled = bindings.has_scaled;
        state.vb_dirty_mask = 0;
        while (changed) {
            const uint32_t first = std::countr_zero(changed);
            const uint32_t count = std::countr_one(changed >> first);
            // A single VkBuffer can also hold unrelated uniforms and transfer destinations.
            // Limit vertex fetches to the guest stream instead of the remainder of the allocation.
            if (vk_->cmdBindVertexBuffers2) {
                vk_->cmdBindVertexBuffers2(cb, first, count, shadow.vertices + first, shadow.offsets + first,
                                           shadow.sizes + first, nullptr);
            } else {
                vk_->cmdBindVertexBuffers(cb, first, count, shadow.vertices + first, shadow.offsets + first);
            }
            changed &= ~(((1u << count) - 1) << first);
        }
        if (draw->kind >= kDrawKindIndexed) {
            // Indexed vertex fetches can cover the remainder of a shared buffer.
            record_.sources |= VK_PIPELINE_STAGE_VERTEX_INPUT_BIT;
            auto bind = [&](VkBuffer buffer, VkDeviceSize offset, VkIndexType type) {
                if (shadow.index == buffer && shadow.index_offset == offset && shadow.index_type == type) { return; }
                vk_->cmdBindIndexBuffer(cb, buffer, offset, type);
                shadow.index = buffer;
                shadow.index_offset = offset;
                shadow.index_type = type;
            };
            if (work.indices.valid()) {
                bind(work.indices.buffer, work.indices.offset, VK_INDEX_TYPE_UINT16);
            } else {
                auto index = buffers.resolve_raw({draw->address, uint64_t(draw->count) << draw->type});
                if (!index) { error = "missing index stream"; return false; }
                bind(index->buffer, draw->address - index->start,
                     draw->type == 1 ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32);
            }
        }
        push_constants(*vk_, cb, layout, state.pipeline, *draw, shadow.push, scaled_mask, aspect_mask);
        if (!pass.begin(*vk_, cb, targets, error)) { return false; }
        if (work.feedback_mask) {
            if (!feedback_counters_) { error = "missing capture counters"; return false; }
            batch.plan.pin(feedback_counters_);
            ok = capture_draw(cb, state, *draw, work.feedback_mask, error);
        } else {
            emit_draw(vk_->commands, cb, *draw);
            ok = true;
        }
        if (ok && work.has_unaligned_ssbo) { flush_ssbo_writebacks(cb, false); }
    } else if (auto* color = op.color) {
        ok = pass.clear_color(*vk_, cb, targets, state, *color, pipelines_, error);
    } else {
        const auto& clear = *op.depth;
        ok = pass.clear_depth_stencil(*vk_, cb, targets, state, clear, pipelines_, error);
    }
    if (pass.clear_serial() != clears) { shadow.invalidate_graphics(); }
    return ok;
}

} // namespace asagiri_res
