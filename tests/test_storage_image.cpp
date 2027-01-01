// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "backend.h"
#include "render_fixture.h"
#include <cstdlib>
#include "storage_shader.h"

#include <array>

namespace {

using namespace asagiri_op;
using render_test::Fixture;
using Words = std::vector<uint32_t>;
constexpr uint32_t kVersion = ASAGIRI_INTERFACE_VERSION;
constexpr uint32_t kCompute = 5, kMask = 1u << kCompute;
constexpr uint32_t kOutput = 0x1000, kProgram = 0x2000, kPool = 0x3000;
constexpr uint32_t kAddress = 0x100000, kTable = 0x200000, kUniform = 0x300000;
constexpr uint32_t kWidth = 16, kHeight = 8, kPitch = kWidth * 4;
constexpr uint32_t kImage2D = 3 | (3u << 8), kR32ui = 1u << 4, kBindless = 1u << 2;

struct Layout {
    asagiri_binding_layout header{sizeof(header), kVersion, kCompute, 0, 3, sizeof(asagiri_binding_entry), 0, 0};
    asagiri_binding_entry entries[3]{
        {98, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, ASAGIRI_BINDING_IMG, 0, 72, 0, kImage2D},
        {99, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, ASAGIRI_BINDING_IMG, 0, 74, 0, kImage2D},
        {100, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, ASAGIRI_BINDING_IMG, 0, 76, 0, kImage2D | kR32ui},
    };
};

void setup(Fixture& f, const Layout& layout) {
    using render_test::kStorageShader;
    f.shaders[kCompute] = {sizeof(asagiri_shader), kVersion, kStorageShader, std::size(kStorageShader),
                           &layout, sizeof(layout)};
    auto& program = f.programs[kProgram];
    program.size = sizeof(program);
    program.version = kVersion;
    program.stage_mask = kMask;
    program.set_ns = 1;
    program.compute_block[0] = 8;
    program.compute_block[1] = 4;
    program.compute_block[2] = 1;

    // The display descriptor and TIC 1 must address the same image, including pitch and format.
    auto& t = f.textures[kOutput];
    t.size = sizeof(t);
    t.version = kVersion;
    t.address = kAddress;
    t.target = 1;
    t.format = 0x25;
    t.width = kWidth;
    t.height = kHeight;
    t.depth = t.samples = t.levels = t.block_width = t.block_height = 1;
    t.bytes_per_block = 4;
    t.dim = 2;
    t.linear_stride = kPitch;
    t.storage_size = t.layer_stride = kPitch * kHeight;
    f.memory[kAddress].resize(t.storage_size, 0xcd);

    constexpr uint32_t rgba = 0x08 | (2 << 7) | (2 << 10) | (2 << 13) | (2 << 16);
    constexpr uint32_t identity = (2 << 19) | (3 << 22) | (4 << 25) | (5 << 28);
    constexpr uint32_t tic[8]{rgba | identity, kAddress, 2 << 21, kPitch / 32,
                              (1 << 23) | (kWidth - 1), kHeight - 1};
    auto& pool = f.pools[kPool];
    pool.size = sizeof(pool);
    pool.version = kVersion;
    pool.pool_kind = ASAGIRI_POOL_TEXTURE;
    pool.gpu_address = pool.storage_address = kTable;
    pool.entry_count = 2;
    pool.byte_size = 2 * sizeof(tic);
    f.memory[kTable].resize(pool.byte_size);
    std::memcpy(f.memory[kTable].data() + sizeof(tic), tic, sizeof(tic));
    f.memory[kUniform].resize(16);
    f.memory[kUniform][4] = 1; // CB3 word 1 points to TIC 1.
}

Words commands(bool bindless) {
    Words list;
    auto append = [&](uint32_t op, const Words& raw, const Words& native = {}) {
        const auto r = uint32_t(raw.size() * 4), n = uint32_t(native.size() * 4);
        list.insert(list.end(), {op, r + n, r, n});
        list.insert(list.end(), raw.begin(), raw.end());
        list.insert(list.end(), native.begin(), native.end());
    };
    Words program{kProgram, 0, 1, 0, kMask, kMask};
    program.resize(744 / 4);
    constexpr uint32_t bytes = 40 + kProgramStageRecordBytes;
    Words native{kNativeVersion, bytes, kProgram, 0, 1, kMask, 1, 0, kMask, 1,
                 kCompute, 1, 0, 0, 0, 0, 0, 8, 4, 1};
    native.resize(bytes / 4);
    append(kNvnOpBindProgram, program, native);
    append(kNvnOpSetTexturePool, {kPool, 0, 1, 0});
    // CB2 words 74 and 76 select the zero TIC. Bindless output must ignore CB2 word 72.
    Words images{kCompute, 0, 3, 1, bindless ? 0u : 1u};
    images.resize(144 / 4);
    append(kNvnOpBindImage, images);
    if (bindless) { append(kNvnOpBindBuffer, {0, kCompute, 0, 0, kUniform, 0, 16, 0}); }
    append(kNvnOpDispatch, {kWidth / 8, kHeight / 4, 1, 0});
    return list;
}

bool run(bool bindless) {
    Layout layout;
    if (bindless) {
        auto& output = layout.entries[0];
        output.source_bank = 3;
        output.source_offset = 1;
        output.aux_flags |= kBindless;
    }
    Fixture f;
    if (!f.init()) { return false; }
    setup(f, layout);
    if (!f.submit(commands(bindless), kOutput) || f.pixels.size() != kPitch * kHeight) { return false; }
    for (uint32_t y = 0; y < kHeight; ++y) {
        for (uint32_t x = 0; x < kWidth; ++x) {
            const std::array<uint8_t, 4> expected{uint8_t(x * 13), uint8_t(y * 29), 37, 255};
            const auto* pixel = &f.pixels[y * kPitch + x * 4];
            if (!std::memcmp(pixel, expected.data(), 4)) { continue; }
            std::fprintf(stderr, "storage image %s pixel (%u,%u) got %u %u %u %u, expected %u %u %u %u\n",
                         bindless ? "CB3" : "CB2", x, y, pixel[0], pixel[1], pixel[2], pixel[3],
                         expected[0], expected[1], expected[2], expected[3]);
            return false;
        }
    }
    return true;
}

} // namespace

namespace asagiri_res {
struct PrepareTest {
    static void storage_pin() {
        std::string error;
        auto check = [&](bool ok, const char* why) {
            if (!ok) { std::fprintf(stderr, "storage: %s (%s)\n", why, error.c_str()); std::abort(); }
        };
        Layout layout;
        Fixture f;
        check(f.init(), "fixture");
        setup(f, layout);
        auto& vk = f.ctx.vk.loader;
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
        DescriptorPoolArena arena;
        Batch b;
        b.plan.serial = 1;
        b.arena = &arena;
        QueueState queue;
        DecodedStream stream;
        const auto list = commands(false);
        check(decode_command_stream_append(reinterpret_cast<const uint8_t*>(list.data()), list.size() * 4,
                                           stream, error), "decode");
        for (auto& compact : stream.ops) {
            check(backend.prepare(b, queue, compact, stream, error), "prepare");
        }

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

        uint32_t layer = 0;
        auto& sample = b.desc_samples.front();
        auto image = backend.textures_.resolve(sample.tic, layer, error);
        check(image && image->gva == kAddress, "resolve output");
        sample.upload.reset();
        check(backend.move(b, cb, image, {}, VK_IMAGE_LAYOUT_GENERAL, error), "prime GENERAL");
        // Keep the layout snapshot, but remove the upload pin while the test
        // holds its own reference. The descriptor must independently pin it.
        std::erase(b.images, image);
        image->pinned_serial = 0;
        State state{};
        check(backend.record(b, cb, state, stream, stream.lists.front(), error) &&
              vk.endCommandBuffer(cb) == VK_SUCCESS, "record dispatch");
        std::weak_ptr<TextureImage> live = image;
        image.reset();
        // Evict before even submitting so the fence cannot already have signaled.
        backend.textures_.invalidate(kAddress, 1);
        check(!live.expired() && std::count(b.images.begin(), b.images.end(), live.lock()) == 1,
              "storage descriptor retains evicted image");
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        check(f.ctx.vk.queueSubmit(f.ctx.queue, 1, &si, {}) == VK_SUCCESS &&
              f.ctx.vk.deviceWaitIdle(f.ctx.device) == VK_SUCCESS, "dispatch after eviction");
        backend.finish(b, true);
        vk.destroyCommandPool(f.ctx.device, pool, nullptr);
        arena.destroy(vk, f.ctx.device);
        b.reset();
        check(live.expired(), "release retired image");
    }
};
} // namespace asagiri_res

int main() {
    asagiri_res::PrepareTest::storage_pin();
    return run(false) && run(true) ? 0 : 1;
}
