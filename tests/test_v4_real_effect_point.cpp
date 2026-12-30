// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "textured_fixture.h"
#include "record_counts.h"

#include <cstdlib>

namespace {

void check(bool ok, const char* why) {
    if (!ok) { std::fprintf(stderr, "real effect: %s\n", why); std::abort(); }
}

unsigned calls;

void effect(void* data, const char* point, asagiri_vulkan_handle command, const asagiri_target* targets,
            uint32_t count) {
    auto& f = *static_cast<Fixture*>(data);
    check(std::this_thread::get_id() != f.submitter && command && !counts.open, "outside rendering on worker");
    check(!std::strcmp(point, ASAGIRI_EFFECT_POINT_POST_LIT_AO) && count == 1, "effect point");
    const auto& t = targets[0];
    check(!std::strcmp(t.name, ASAGIRI_TARGET_SCENE_COLOR) && t.image && t.width == kSide && t.height == kSide &&
          t.layout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, "live scene color");
    ++calls;
    // The registry lock must not be held while calling the engine.
    asagiri_target borrowed = t;
    check(asagiri_target_acquire(f.instance, &borrowed) == ASAGIRI_RESULT_OK && borrowed.image == t.image,
          "reentrant acquire");
    auto& vk = f.ctx.vk.loader;
    const auto cb = u64_to_handle<VkCommandBuffer>(command);
    VkImageMemoryBarrier b{};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = u64_to_handle<VkImage>(t.image);
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    b.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vk.cmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                          0, 0, nullptr, 0, nullptr, 1, &b);
    const VkClearColorValue black{{0, 0, 0, 1}};
    vk.cmdClearColorImage(cb, b.image, b.newLayout, &black, 1, &b.subresourceRange);
    std::swap(b.oldLayout, b.newLayout);
    std::swap(b.srcAccessMask, b.dstAccessMask);
    b.dstAccessMask |= VK_ACCESS_COLOR_ATTACHMENT_READ_BIT;
    vk.cmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                          0, 0, nullptr, 0, nullptr, 1, &b);
    // The next draw has the same state but must restore the scissor.
    const VkRect2D empty{};
    vk.commands.set_scissor(cb, 0, 1, &empty);
    auto bad = borrowed;
    bad.layout = VK_IMAGE_LAYOUT_UNDEFINED;
    check(asagiri_target_release(f.instance, &bad) == ASAGIRI_RESULT_INVALID_ARGUMENT, "reject invalid layout");
    check(asagiri_target_release(f.instance, &borrowed) == ASAGIRI_RESULT_OK, "reentrant release");
}

void append(Words& list, uint32_t op, const char* name) {
    const uint32_t n = uint32_t(std::strlen(name));
    const uint32_t header = op == kNvnOpEffectPoint ? 8 : 16;
    const uint32_t bytes = (header + n + 7) & ~7u;
    list.insert(list.end(), {op, bytes, bytes, 0});
    if (op == kNvnOpEffectPoint) { list.insert(list.end(), {n, 0}); }
    else { list.insert(list.end(), {kTarget, 0, 1, n}); }
    auto start = list.size();
    list.resize(start + (bytes - header) / 4);
    std::memcpy(list.data() + start, name, n);
}

} // namespace

int main() {
    Fixture f;
    f.effect = effect;
    check(f.init(), "init");
    setup(f);
    observe(f.instance);
    auto list = draw(0, kFloat);
    Words again(list.end() - 14, list.end());
    append(list, kNvnOpBindTargetName, ASAGIRI_TARGET_SCENE_COLOR);
    append(list, kNvnOpEffectPoint, ASAGIRI_EFFECT_POINT_POST_LIT_AO);
    list.insert(list.end(), again.begin(), again.end());
    check(f.submit(list, kTarget), "submit");
    check(calls == 1 && counts.begin == 2 && counts.graphics == 2 && counts.scissor == 2 && verify(f, 0),
          "graphics state restored after effect");
}
