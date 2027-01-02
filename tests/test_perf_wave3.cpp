// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "backend.h"
#include "render_fixture.h"

#include <cstdlib>
#include <random>

namespace asagiri_res {
namespace {
void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "perf_wave3: %s\n", what); std::abort(); }
}

void control_reader() {
    // A uniform read alone must drain the pending counter copy, even without another buffer writer.
    RecordContext record;
    VulkanLoader vk;
    static unsigned copies, barriers;
    vk.cmdCopyBuffer = [](VkCommandBuffer, VkBuffer, VkBuffer, uint32_t n, const VkBufferCopy* regions) {
        check(n == 1 && regions[0].size == 16, "copy counter words");
        ++copies;
    };
    vk.cmdPipelineBarrier = [](VkCommandBuffer, VkPipelineStageFlags src, VkPipelineStageFlags dst,
                               VkDependencyFlags, uint32_t n, const VkMemoryBarrier* m, uint32_t,
                               const VkBufferMemoryBarrier*, uint32_t, const VkImageMemoryBarrier*) {
        check(copies == 1 && (src & VK_PIPELINE_STAGE_TRANSFER_BIT) &&
              (dst & VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT) && n && (m->srcAccessMask & VK_ACCESS_TRANSFER_WRITE_BIT) &&
              (m->dstAccessMask & VK_ACCESS_UNIFORM_READ_BIT), "control copy before uniform read");
        ++barriers;
    };
    record.defer_control({0x1004, 16});
    record.pending_xfb_copies.push_back({{}, {}, 0, 4, false});
    Batch b;
    State state{};
    Work w;
    auto& stage = w.stages.append(b.stages);
    asagiri_vk::CachedShader shader;
    stage.shader = &shader;
    stage.shader->bindings.entries.push_back({0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, ASAGIRI_BINDING_CB, 3, 16, 0, 0});
    stage.static_dev_mask = 1;
    stage.descriptors.append(b.descriptors).device = {0x1004, 16};
    asagiri_op::Draw draw{};
    record.access(b, w, state, &draw, vk, {});
    check(copies == 1 && barriers == 1 && record.pending_xfb_spans.empty(), "pending control UBO");
}

void deferred_writes() {
    static unsigned barriers, updates, copies;
    static VkPipelineStageFlags expected;
    VulkanLoader vk;
    vk.cmdPipelineBarrier = [](VkCommandBuffer, VkPipelineStageFlags src, VkPipelineStageFlags dst,
                               VkDependencyFlags, uint32_t n, const VkMemoryBarrier* m, uint32_t,
                               const VkBufferMemoryBarrier*, uint32_t, const VkImageMemoryBarrier*) {
        check(!updates && !copies && !barriers && src == expected && dst == VK_PIPELINE_STAGE_TRANSFER_BIT,
              "one dependency before all deferred transfers");
        if (src & VK_PIPELINE_STAGE_TRANSFORM_FEEDBACK_BIT_EXT) {
            check(n == 1 && (m->srcAccessMask & VK_ACCESS_TRANSFORM_FEEDBACK_COUNTER_WRITE_BIT_EXT) &&
                  m->dstAccessMask == VK_ACCESS_TRANSFER_READ_BIT, "preserve counter visibility");
        } else {
            check(!n && !m, "vertex WAR needs execution ordering only");
        }
        ++barriers;
    };
    vk.cmdUpdateBuffer = [](VkCommandBuffer, VkBuffer, VkDeviceSize, VkDeviceSize, const void*) { ++updates; };
    vk.cmdCopyBuffer = [](VkCommandBuffer, VkBuffer, VkBuffer, uint32_t, const VkBufferCopy*) { ++copies; };
    for (unsigned mask = 0; mask < 4; ++mask) {
        RecordContext record;
        barriers = updates = copies = 0;
        expected = (mask & 1 ? VK_PIPELINE_STAGE_VERTEX_INPUT_BIT : 0) |
                   (mask & 2 ? VK_PIPELINE_STAGE_TRANSFORM_FEEDBACK_BIT_EXT : 0);
        record.sources = VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT | (expected & VK_PIPELINE_STAGE_VERTEX_INPUT_BIT);
        record.flush_xfb_control(vk, {});
        check(!barriers, "no dependency without pending transfers");
        record.pending_xfb_updates.resize(8);
        record.pending_xfb_copies.push_back({{}, {}, 0, 4, bool(mask & 2)});
        record.flush_xfb_control(vk, {});
        check(barriers == unsigned(mask != 0) && updates == 8 && copies == 1, "deferred transfer batch");
    }
}

void owned() {
    RangeTable table;
    auto buffer = std::make_shared<DeviceBuffer>();
    table.mark_gpu_written(64, 128, 5, 0, 3, 0, buffer);
    table.mark_gpu_written(192, 64, 6, 0, 3, 128, buffer);
    table.invalidate(72, 4);
    table.mark_read_back(92, 16, 5);
    const auto refs = buffer.use_count();
    OwnedSpans spans;
    spans.copy_gpu_written(table);
    check(spans.entries().size() == 3 && buffer.use_count() == refs, "ownership snapshot");
    std::mt19937 rng(11);
    for (unsigned i = 0; i < 10000; ++i) {
        auto start = 1 + rng() % 4096, size = 1 + rng() % 32;
        if (i % 5 == 4) {
            spans.mark_gpu_written(start, size);
            table.mark_gpu_written(start, size, i, 0, 0, 0);
        }
        check(spans.overlaps_gpu_written(start, size) == table.overlaps_gpu_written(start, size), "ownership overlap");
    }
    spans.mark_gpu_written(1, 5000);
    const auto* data = spans.entries().data();
    for (unsigned i = 1; i <= 1000; ++i) { spans.mark_gpu_written(i, 16); }
    check(spans.entries().size() == 1 && spans.entries().data() == data, "already owned");
    spans.mark_gpu_written(UINT64_MAX - 2, 8);
    check(spans.overlaps_gpu_written(UINT64_MAX - 1, 8), "bounded interval");
}

asagiri_texture_desc surface(uint64_t address) {
    asagiri_texture_desc desc{};
    desc.address = address;
    desc.target = 1;
    desc.format = 0x25;
    desc.width = desc.height = 32;
    desc.depth = desc.samples = desc.levels = 1;
    desc.linear_stride = 128;
    desc.storage_size = 4096;
    return desc;
}
} // namespace

struct PrepareTest {
    static void textures(Backend& backend) {
        TextureInitTracker reference(&backend.memory_);
        auto& cache = backend.submit_tex_init_;
        std::mt19937 rng(17);
        std::vector<asagiri_texture_desc> textures;
        std::vector<Image> before, sequential;
        std::string error;
        for (unsigned i = 0; i < 500; ++i) {
            auto d = surface(0x10000 + i * 8192 + rng() % 512);
            if (!i) { d.storage_size = 32768; }
            textures.push_back(d);
            before.push_back(cache.resolve(d, error, 1));
            sequential.push_back(reference.resolve(d, error, 1));
            check(before.back() && sequential.back(), "texture creation");
        }
        cache.finish(true);
        reference.finish(true);
        std::vector<Span> dirty{{textures[0].address + 32767, 1}};
        for (unsigned i = 1; i < 200; ++i) {
            auto start = 0x20000 + rng() % (490 * 8192);
            if (i % 4 == 0) { start = dirty.back().address + dirty.back().size; }
            dirty.push_back({start, 1 + rng() % 16384});
        }
        for (auto span : dirty) {
            backend.invalidate(span);
            reference.invalidate(span.address, span.size);
        }
        Batch batch;
        backend.drain_invalidations(batch);
        for (size_t i = 1; i < batch.invalidations.size(); ++i) {
            auto prev = batch.invalidations[i-1];
            check(prev.address + prev.size < batch.invalidations[i].address, "sorted merged invalidations");
        }
        for (unsigned i = 0; i < textures.size(); ++i) {
            bool hit = cache.resolve(textures[i], error, 1) == before[i];
            check(hit == (reference.resolve(textures[i], error, 1) == sequential[i]), "invalidation parity");
            check(i || !hit, "invalidate final byte of large image");
        }
        const auto generation = cache.generation();
        backend.rollback_textures();
        check(cache.generation() != generation, "rollback invalidates attachment cache");
        Batch retry;
        backend.drain_invalidations(retry);
        check(retry.invalidations.size() == batch.invalidations.size(), "retry retains worker invalidations");
        backend.commit_textures();
        cache.invalidate(0, UINT64_MAX);
    }

    static void memo(Backend& backend) {
        Batch b;
        Work w;
        QueueState candidate{};
        auto& state = candidate.state;
        auto desc = surface(0x10000);
        b.objects.sparse[{ASAGIRI_OBJECT_TEXTURE, 1, 1}] = std::make_shared<asagiri_objects::Payload>(desc);
        state.framebuffer.count = 1;
        state.framebuffer.color[0].texture = state.framebuffer.color[0].generation = 1;
        asagiri_op::Draw draw{};
        draw.mode = 4;
        draw.count = 3;
        std::string error;
        auto validate = [&](unsigned mask = 0) {
            return backend.validate_render(b, w, state, {asagiri_op::kNvnOpDraw, draw}, mask, error);
        };
        check(validate() && validate() && b.prep_cache.fb_serial == 1, "stable framebuffer");
        w.storage = true;
        w.stages.append(b.stages).descriptors.append(b.descriptors).storage_gva = desc.address;
        check(!validate() && error.find("simultaneous") != std::string::npos, "storage conflict on hit");
        w.storage = false;
        backend.commit_textures();
        backend.submit_tex_init_.invalidate(desc.address, 1);
        check(validate() && b.prep_cache.fb_serial == 2, "invalidated framebuffer");
        draw.mode = 2;
        check(!validate(), "invalid topology");
        draw.mode = 4;
        auto& layout = state.pipeline.vertex_layout;
        layout.attrib_count = 1;
        layout.attribs[0].enabled = true;
        layout.attribs[0].stream_index = 16;
        check(!validate(1), "input mask changed");
        layout.attribs[0].stream_index = 0;
        layout.attribs[0].format_index = 0x16;
        check(validate(1), "valid vertex format");
        state.bindings.vb_mask = 1;
        check(validate(1) && b.prep_cache.gfx_vb_mask == 1, "vertex buffer mask changed");
        layout.attribs[0].stream_index = 16;
        asagiri_op::CompactOp bind;
        bind.code = asagiri_op::kNvnOpBindBuffer;
        asagiri_op::BindBuffer vertex{};
        vertex.kind = 2;
        vertex.addr = 0x20000;
        vertex.size = 64;
        // The invalid stream above makes a fresh validation observable.
        std::memcpy(bind.data, &vertex, sizeof(bind.data));
        check(backend.prepare(b, candidate, bind, {}, error) && validate(1), "same mask reuses validation");
        vertex.size = 0;
        std::memcpy(bind.data, &vertex, sizeof(bind.data));
        check(backend.prepare(b, candidate, bind, {}, error) && !validate(1), "unbind revalidates input");
        state.framebuffer.color[0].has_view = 1;
        check(!validate(1) && !b.prep_cache.fb_valid, "failed validation cannot cache a new view");
        backend.rollback_textures();
    }

    static void record_cache(Backend& backend) {
        Batch b;
        b.plan.serial = 19;
        State state{};
        state.framebuffer.count = 1;
        auto& color = state.framebuffer.color[0];
        color.texture = color.generation = 1;
        for (unsigned i : {1, 2}) {
            b.objects.sparse[{ASAGIRI_OBJECT_TEXTURE, i, 1}] =
                std::make_shared<asagiri_objects::Payload>(surface(i * 65536));
        }
        std::string error;
        auto& m = backend.record_.memo;
        auto resolve = [&] { check(backend.record_targets(b, state, false, error), "resolve attachment"); };
        resolve();
        const auto first = m.images[0];
        check(first && !m.targets.color[0].defined, "new attachment");
        check(first->layout.set_external_layout(0, 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL), "define");
        auto node = b.objects.sparse.extract({ASAGIRI_OBJECT_TEXTURE, 1, 1});
        resolve();
        check(m.images[0] == first && m.targets.color[0].defined, "refresh defined on memo hit");
        b.objects.sparse.insert(std::move(node));
        backend.textures_.invalidate(65536, 1);
        resolve();
        check(m.images[0] != first, "record generation changed");
        color.texture = 2;
        resolve();
        check(m.images[0] == b.images.back() && b.images.size() == 3, "record framebuffer changed");
        backend.finish(b, true);
        check(!m.images[0] && !m.valid, "release recorded images");

        auto image = std::make_shared<TextureImage>();
        auto sampler = std::make_shared<TextureSampler>();
        auto levels = std::make_shared<std::vector<UploadLevel>>();
        b.prep_cache.images[1] = image;
        b.images.push_back(image);
        b.samplers.push_back(sampler);
        b.indexed_samples.emplace_back().upload = levels;
        b.desc_samples.emplace_back().upload = levels;
        b.upload_levels.emplace_back();
        b.plan.staged_pages.insert(4096);
        b.plan.staged_subpages.mark_gpu_written(4096, 1);
        b.plan.request({4096, 8}, error);
        b.reset();
        check(image.use_count() == 1 && sampler.use_count() == 1 && levels.use_count() == 1 &&
              b.upload_levels.empty() && b.indexed_samples.empty() && !b.plan.serial &&
              !b.plan.staged_pages.contains(4096) && b.plan.staged_subpages.empty() &&
              b.plan.request({4096, 8}, error) && b.plan.requests.size() == 1, "release pooled state");
    }

    static void constants(Backend& backend) {
        Batch b;
        b.plan.serial = 1;
        State state{};
        state.bindings.active_program[0] = {1, 0, 1, 1, 1};
        asagiri_program_desc program{};
        program.stage_mask = 1;
        b.objects.sparse[{ASAGIRI_OBJECT_PROGRAM, 1, 1}] = std::make_shared<asagiri_objects::Payload>(program);
        auto shader = std::make_shared<asagiri_vk::CachedShader>();
        b.shaders[{1, 1, 0, 0}] = shader;
        shader->bindings.entries = {{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, ASAGIRI_BINDING_CB, 0, 2048, 0, 0},
                                    {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, ASAGIRI_BINDING_SSBO, 0, 0x110, 0, 0},
                                    {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, ASAGIRI_BINDING_SSBO, 0, 0x120, 0, 1}};
        std::string error;
        asagiri_op::Draw draw{};
        auto issue = [&] {
            Work w;
            check(backend.prepare_stage(b, w, state, 0, &draw, error), "prepare stage");
            return w.stages.view(b.stages).front().descriptors.view(b.descriptors);
        };
        auto d = issue();
        const auto offset = d[0].host.offset;
        check(!b.zero_cb.valid() && !offset && d[0].host.buffer == backend.constants_buffer() &&
              d[1].host.buffer == d[0].host.buffer && !d[1].host.offset && d[2].host.buffer != d[0].host.buffer,
              "immutable zero constants");
        check(issue()[0].host.offset == offset, "reuse across draws");
        draw.kind = asagiri_vk::kDrawKindBaseVertex;
        draw.base_vertex = 1;
        const auto bases = issue()[0].host;
        const auto reused = issue()[0].host;
        check(bases.buffer && bases.buffer != backend.constants_buffer() && reused.buffer == bases.buffer &&
              reused.offset == bases.offset, "reuse immutable driver constants");
        draw.kind = asagiri_vk::kDrawKindArrays;
        draw.base_instance = 9;
        check(issue()[0].host.offset == offset, "ignore unused draw fields");
        draw.base_vertex = 0;
        state.bindings.ssbo_mask[3] = 1;
        const auto storage = issue()[0].host;
        const auto other = storage.offset;
        check(storage.buffer && storage.buffer != backend.constants_buffer() && storage.buffer != bases.buffer,
              "other stage storage binding requires private constants");
        state.bindings.ssbo[3][0].addr += 256;
        check(issue()[0].host.offset != other, "active storage address changes driver constants");
        shader->bindings.entries[0].source_bank = 2;
        const auto first = issue()[0].host.offset;
        check(issue()[0].host.offset == first, "unchanged handle table");
        asagiri_vk::update_queue_state(state, {asagiri_op::kNvnOpBindTexture, asagiri_op::BindTexture{0, 3, 123}});
        check(issue()[0].host.offset != first, "texture binding invalidates handle slice");
        uint32_t word;
        std::memcpy(&word, b.prep_cache.cb2[0].slice.mapped + 14 * 4, sizeof(word));
        check(word == 123, "new handle bytes");
        backend.staging.discard_submission(1);
        b.reset();
        check(!b.program_slot({1, 1, 0, 0}).shader && !b.prep_cache.cb2[0].slice.valid() &&
              b.descriptors.empty() && b.objects.empty() && b.shaders.empty(), "drop stage memo");
    }
};
} // namespace asagiri_res

int main() {
    using namespace asagiri_res;
    owned();
    control_reader();
    deferred_writes();
    render_test::Fixture f;
    check(f.init(), "fixture");
    asagiri_objects::Cache objects;
    Backend backend;
    asagiri_create_info info{};
    info.host_memory_type_index = f.host_type;
    backend.init(f.ctx.device, f.ctx.vk.loader, info, objects);
    PrepareTest::textures(backend);
    PrepareTest::memo(backend);
    PrepareTest::record_cache(backend);
    PrepareTest::constants(backend);
}
