// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "backend.h"
#include "textured_fixture.h"

#include <cstdlib>

namespace asagiri_res {
namespace {
std::string error;
void check(bool ok, const char* why) {
    if (!ok) { std::fprintf(stderr, "perf_wave5: %s (%s)\n", why, error.c_str()); std::abort(); }
}

void formats() {
    using namespace asagiri_tex;
    for (auto tic : {0x108u, 0x208u, 0x188u, 0x383u, 0x2fu, 0x30u, 0x3au, 0x24u}) {
        for (unsigned flags = 0; flags < 16; ++flags) {
            Sample s{};
            s.tic.tic0 = tic;
            s.tic.gva = 4096;
            s.raw = flags & 1;
            s.shadow = flags & 2;
            s.tic.reads_stencil = flags & 4;
            const bool d24 = flags & 8;
            s.classify(d24);
            const auto fmt = map_tic_format(tic, false, d24);
            const bool integer = fmt.kind == FormatKind::Sint || fmt.kind == FormatKind::Uint;
            const bool raw = s.raw && fmt.aspect == VK_IMAGE_ASPECT_COLOR_BIT && fmt.block_w == 1 &&
                             fmt.bytes_per_block == 4;
            const bool sampled = !s.shadow && (integer || raw || s.tic.reads_stencil);
            const bool sign = sampled && !raw && !s.tic.reads_stencil && fmt.kind == FormatKind::Sint;
            check(bool(s.sampled_kind) == sampled && (s.sampled_kind == 2) == sign, "sampled interface");
            check(s.fmt_bytes == fmt.bytes_per_block &&
                  s.fmt_cls == (tic == 0x383 ? 1 : !integer && fmt.bytes_per_block == 4 ? 2 : 0), "format table");
        }
    }
}

void buffers(Backend& backend) {
    Batch batch;
    QueueState candidate;
    State reference{}, recorded{};
    DecodedStream stream;
    for (unsigned kind : {0, 1, 2, 3, 2}) {
        BindBuffer b{kind, 0, 3, 0, 4096, 128};
        if (kind == 2 && candidate.state.bindings.vb_mask) { b.size = 0; }
        auto& compact = stream.ops.emplace_back();
        compact.code = kNvnOpBindBuffer;
        std::memcpy(compact.data, &b, sizeof(compact.data));
        const auto rev = batch.pipe_rev;
        reference.dirty_mask = candidate.state.dirty_mask = recorded.dirty_mask = 0;
        asagiri_vk::update_queue_state(reference, {kNvnOpBindBuffer, b});
        check(backend.prepare(batch, candidate, compact, stream, error), "prepare bind");
        check(backend.record(batch, {}, recorded, stream, {uint32_t(stream.ops.size() - 1), 1}, error), "record bind");
        check(batch.pipe_rev == rev, "vertex revision");
        for (auto* state : {&candidate.state, &recorded}) {
            auto* slot = state->bindings.find_buffer(kind, 0, 3);
            if (state == &recorded && kind < 2) {
                check(!slot && !state->dirty_mask, "private replay skips UBO and SSBO");
                continue;
            }
            check(state->dirty_mask == reference.dirty_mask && (b.size ? slot && slot->addr == 4096 &&
                  slot->size == b.size : !slot), "compact binding parity");
        }
    }
    BindBuffer bad{3, 0, kMaxXfbStreams};
    std::memcpy(stream.ops.back().data, &bad, sizeof(stream.ops.back().data));
    check(!backend.prepare(batch, candidate, stream.ops.back(), stream, error), "reject XFB overflow");
    error.clear();
}
} // namespace

struct PrepareTest {
    static void run(Fixture& f) {
        auto& vk = f.ctx.vk.loader;
        static unsigned copies, updates;
        static const auto copy = vk.cmdCopyBufferToImage;
        vk.cmdCopyBufferToImage = [](VkCommandBuffer cb, VkBuffer src, VkImage dst, VkImageLayout layout,
                                     uint32_t n, const VkBufferImageCopy* regions) {
            ++copies;
            copy(cb, src, dst, layout, n, regions);
        };
        static const auto update = vk.updateDescriptorSets;
        vk.updateDescriptorSets = [](VkDevice device, uint32_t n, const VkWriteDescriptorSet* writes,
                                     uint32_t count, const VkCopyDescriptorSet* list) {
            ++updates;
            update(device, n, writes, count, list);
        };
        static const auto update_template = vk.updateDescriptorSetWithTemplate;
        if (update_template) {
            vk.updateDescriptorSetWithTemplate = [](VkDevice dev, VkDescriptorSet set,
                                                      VkDescriptorUpdateTemplate tmpl, const void* data) {
                ++updates;
                update_template(dev, set, tmpl, data);
            };
        }
        asagiri_create_info info{};
        info.host_memory_type_index = f.host_type;
        info.user_data = &f;
        info.callbacks.object_find = Fixture::object;
        info.callbacks.memory_find = Fixture::find;
        info.callbacks.shader_get = [](void* data, uint64_t, uint64_t, uint32_t stage, asagiri_shader* out) {
            *out = static_cast<Fixture*>(data)->shaders.at(stage);
            return ASAGIRI_RESULT_OK;
        };
        asagiri_objects::Cache objects;
        Backend backend;
        backend.init(f.ctx.device, vk, info, objects);
        buffers(backend);
        Batch b;
        b.plan.serial = 1;
        QueueState queue;
        DecodedStream stream;
        auto list = draw(0, kFloat);
        check(decode_command_stream_append(reinterpret_cast<const uint8_t*>(list.data()), list.size() * 4,
                                           stream, error), "decode");
        for (auto& compact : stream.ops) {
            check(backend.prepare(b, queue, compact, stream, error), "prepare");
        }
        Op op;
        stream.ops.back().expand(stream, op);
        const auto& d = std::get<Draw>(op.value);
        auto& state = queue.state;
        auto prepare = [&] {
            Work work;
            for (uint32_t i : {0, 1}) { check(backend.prepare_stage(b, work, state, i, &d, error), "stage"); }
            return work;
        };
        auto stage = [&](Work& work, unsigned index = 1) -> Stage& { return work.stages.view(b.stages)[index]; };
        auto& first = b.work.back();
        check(!stage(first).memo_id && b.desc_samples.size() == 2 && b.desc_samples.front().upload &&
              !b.desc_samples.front().cache_id,
              "upload must not enter memo");
        auto second = prepare();
        auto third = prepare();
        const auto id = stage(second).memo_id;
        check(id && stage(third).memo_id == id && stage(third).descriptors.begin == stage(second).descriptors.begin &&
              b.desc_samples.size() == 2 && !b.desc_samples.back().upload, "reuse clean sample");
        check(stage(first, 0).memo_id && stage(first, 0).memo_id == stage(third, 0).memo_id, "reuse uniform");
        state.bindings.set_buffer(0, 0, 0, kUniform + 256, 16);
        auto changed = prepare();
        check(stage(changed, 0).memo_id == stage(first, 0).memo_id &&
              stage(changed, 0).dyn_cb[0].address == kUniform + 256, "changed uniform");
        auto texture = [&](uint32_t handle) {
            asagiri_vk::update_queue_state(state, {kNvnOpBindTexture, BindTexture{1, 0, handle}});
        };
        constexpr uint32_t original = (1 << 20) | 1;
        auto& rev = state.bindings.cb2_rev[1];
        const auto before = rev;
        texture(original);
        check(rev == before, "unchanged texture keeps CB2 revision");
        texture(1);
        auto alternate = prepare();
        texture(original);
        auto rebound = prepare();
        check(rev == before + 2 && stage(alternate).memo_id && stage(alternate).memo_id != id &&
              stage(rebound).memo_id == id, "CB2 handle round trip");
        const Op image_bind{kNvnOpBindImage, BindImage{1, 0, 1, 0, {17}}};
        asagiri_vk::update_queue_state(state, image_bind);
        asagiri_vk::update_queue_state(state, image_bind);
        check(rev == before + 3 && state.bindings.image_bound(1, 0), "unchanged image keeps revision");
        b.mark_rendered(kTexture);
        auto written = prepare();
        b.mark_rendered(kTexture);
        auto rewritten = prepare();
        check(stage(written).memo_id && stage(rewritten).memo_id == stage(written).memo_id, "repeated RT write");
        const auto sample_id = b.desc_samples.back().cache_id;
        auto replacement = f.textures[kTarget];
        replacement.address = kTexture;
        check(bool(backend.submit_tex_init_.resolve(replacement, error, 2)), "replace sampled target");
        const auto sample_count = b.desc_samples.size();
        auto replaced = prepare();
        check(sample_id && b.desc_samples.size() > sample_count && b.next_sample_id > sample_id &&
              stage(replaced).memo_id != stage(written).memo_id, "replacement invalidates both caches");

        DescriptorPoolArena arena;
        b.arena = &arena;
        VkCommandPoolCreateInfo pi{};
        pi.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pi.queueFamilyIndex = f.ctx.queueFamily;
        VkCommandPool pool{};
        check(vk.createCommandPool(f.ctx.device, &pi, nullptr, &pool) == VK_SUCCESS, "pool");
        VkCommandBufferAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool = pool;
        ai.commandBufferCount = 1;
        VkCommandBuffer cb{};
        check(vk.allocateCommandBuffers(f.ctx.device, &ai, &cb) == VK_SUCCESS, "command buffer");
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        check(vk.beginCommandBuffer(cb, &bi) == VK_SUCCESS && backend.staging.flush_submission(1, error) &&
              backend.begin(b, cb, error), "begin");
        State recorded{};
        auto setup_ops = stream.lists[0];
        --setup_ops.op_count;
        check(backend.record(b, cb, recorded, stream, setup_ops, error), "record setup");
        auto render = [&](Work& w) { check(backend.render(b, w, cb, recorded, op, error), "record draw"); };
        render(first);
        render(second);
        auto& r = backend.record_;
        auto& hit = r.transient_stage_sets[id].ways[0];
        const auto set = hit.set;
        const auto count = updates;
        backend.writes_.clear();
        render(third);
        check(set && hit.set == set && updates == count && backend.writes_.empty(), "reuse recorded set");
        render(alternate);
        const auto before_return = updates;
        Profile profile;
        b.plan.profile = &profile;
        const auto hits = b.prof_set_hit;
        render(rebound);
        check(b.prof_set_hit == hits + 2 && updates == before_return, "restore both recorded sets without updates");
        b.plan.profile = nullptr;
        check(copies == 1, "upload exactly once");
        r.pass.end(vk, cb);
        auto found = std::find_if(b.images.begin(), b.images.end(), [](auto& i) { return i->gva == kTexture; });
        check(found != b.images.end(), "sampled texture pinned");
        auto image = *found;
        // Switch the color target without changing the fragment memo or layout revision.
        auto& memo = r.memo;
        const auto previous = memo.images[0];
        const auto attachment = memo.targets.color[0];
        const auto previous_view = memo.views[0];
        ImageViewKey feedback{};
        feedback.is_attachment = true;
        feedback.format = image->format.vk_format;
        memo.images[0] = image;
        memo.views[0] = feedback;
        auto& color = memo.targets.color[0];
        color.view = backend.textures_.view(*image, feedback, error);
        color.format = feedback.format;
        color.extent = {image->width, image->height};
        color.defined = true;
        check(color.view && hit.layout_rev == r.image_layout_rev && hit.colors[0] == previous.get(),
              "prime color key");
        render(third);
        check(image->layout.state(0, 0)->layout == VK_IMAGE_LAYOUT_GENERAL, "feedback bypasses cached set");
        auto starts = r.pass.starts;
        render(third);
        check(r.pass.starts == starts + 1, "feedback draws have an intervening barrier");
        const Op clear{kNvnOpClearColor, ClearColor{0, 15}};
        Work clear_work;
        check(backend.render(b, clear_work, cb, recorded, clear, error) &&
              image->layout.state(0, 0)->layout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
              "clear leaves the feedback pass");
        memo.images[0] = previous;
        memo.targets.color[0] = attachment;
        memo.views[0] = previous_view;
        render(third);
        check(image->layout.state(0, 0)->layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
              "detached feedback image returns to sampled layout");
        r.pass.end(vk, cb);
        ImageViewKey view;
        check(backend.move(b, cb, image, view, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, error), "attachment layout");
        render(third);
        check(image->layout.state(0, 0)->layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, "restore sampled layout");
        r.pass.end(vk, cb);
        auto depth = std::make_shared<TextureImage>();
        bool ro = false;
        uint8_t mask = 0;
        b.plan.profile = &profile;
        const auto prior = b.prof_set_hit;
        check(backend.bind_sets(b, third, cb, r.shadow.set_layout, false, {}, ro, {}, mask, error) &&
              b.prof_set_hit == prior + 2 && !ro, "prime depth key");
        check(backend.bind_sets(b, third, cb, r.shadow.set_layout, false, depth, ro, {}, mask, error) &&
              b.prof_set_hit == prior + 4 && !ro, "unrelated depth retains both sets");
        b.plan.profile = nullptr;
        auto depth_desc = f.textures[kTarget];
        depth_desc.address = 0x900000;
        depth_desc.format = 0x35;
        depth_desc.width = depth_desc.height = 32;
        // This simulated attachment switch bypasses prepare() and its layout tracking.
        b.mark_layout_mutated(depth_desc.address);
        auto z = backend.textures_.resolve(depth_desc, error);
        check(bool(z), "depth image");
        Sample sampled_depth{};
        sampled_depth.cache_id = uint32_t(r.resolved_samples.size());
        r.resolved_samples.emplace_back();
        sampled_depth.type = VK_IMAGE_VIEW_TYPE_2D;
        sampled_depth.tic.header_version = 3;
        sampled_depth.tic.gva = depth_desc.address;
        sampled_depth.tic.tic0 = 0x0d;
        sampled_depth.tic.width = sampled_depth.tic.height = 32;
        VkDescriptorImageInfo info_z{};
        check(backend.sampled(b, cb, sampled_depth, {}, ro, {}, mask, info_z, error) && !ro &&
              r.resolved_samples.back().raw_image == z.get(), "sample detached depth");
        check(backend.sampled(b, cb, sampled_depth, z, ro, {}, mask, info_z, error) && ro &&
              info_z.imageLayout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL, "depth alias recheck");
        r.barrier(vk, cb);
        check(vk.endCommandBuffer(cb) == VK_SUCCESS, "end");
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        check(f.ctx.vk.queueSubmit(f.ctx.queue, 1, &si, {}) == VK_SUCCESS &&
              f.ctx.vk.deviceWaitIdle(f.ctx.device) == VK_SUCCESS, "submit");
        backend.finish(b, true);
        vk.destroyCommandPool(f.ctx.device, pool, nullptr);
        arena.destroy(vk, f.ctx.device);
        b.reset();
        check(b.desc_samples.empty() && !b.max_persist_memo_id && b.transient_memo_id == kMaxPersistMemoIds + 1, "reset memo");
    }
};
} // namespace asagiri_res

int main() {
    asagiri_res::formats();
    Fixture f;
    asagiri_res::check(f.init(), "fixture");
    setup(f);
    asagiri_res::PrepareTest::run(f);
    auto list = draw(0, kFloat);
    Words again(list.end() - 14, list.end());
    list.insert(list.end(), again.begin(), again.end());
    asagiri_res::check(f.submit(list, kTarget) && verify(f, 0), "repeated textured draw pixels");
}
