// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "image_layout.h"
#include "vk_mock.h"

#include <cstdio>
#include <cstdlib>

namespace {

using asagiri_res::ImageLayoutTracker;
using asagiri_vk::VkMock;
const auto cb = reinterpret_cast<VkCommandBuffer>(1);
const auto image = reinterpret_cast<VkImage>(2);
constexpr auto color = VK_IMAGE_ASPECT_COLOR_BIT;
constexpr auto transfer = VK_PIPELINE_STAGE_TRANSFER_BIT;
constexpr auto fragment = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
constexpr auto general = VK_IMAGE_LAYOUT_GENERAL;

void check(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "test_image_layout: %s\n", message);
        std::exit(1);
    }
}

void test_dependencies() {
    VkMock mock;
    ImageLayoutTracker tracker(3, 4);
    const auto use = [&](VkPipelineStageFlags stage, VkAccessFlags access, bool discard = false) {
        check(tracker.transition(cb, mock.functions().pipeline_barrier, image, color, 0, 3, 0, 4, general, stage, access,
                                 discard), "transition");
    };
    auto& calls = mock.pipeline_barriers;
    use(transfer, VK_ACCESS_TRANSFER_WRITE_BIT);
    check(tracker.uniform() && tracker.state(2, 3)->layout == general && calls.size() == 1, "uniform state");
    const auto& first = calls.front();
    check(first.command_buffer == cb && first.src_stage_mask == VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT &&
              first.dst_stage_mask == transfer && first.image_memory_barriers.size() == 1 &&
              first.memory_barriers.empty() && first.buffer_memory_barriers.empty(), "first barrier scopes");
    const auto& barrier = first.image_memory_barriers.front();
    check(barrier.sType == VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER && barrier.oldLayout == VK_IMAGE_LAYOUT_UNDEFINED &&
              barrier.newLayout == general && barrier.image == image && barrier.srcAccessMask == 0 &&
              barrier.dstAccessMask == VK_ACCESS_TRANSFER_WRITE_BIT && barrier.srcQueueFamilyIndex == VK_QUEUE_FAMILY_IGNORED &&
              barrier.dstQueueFamilyIndex == VK_QUEUE_FAMILY_IGNORED && barrier.subresourceRange.levelCount == 3 &&
              barrier.subresourceRange.layerCount == 4 && barrier.subresourceRange.aspectMask == color, "first barrier");
    use(transfer, VK_ACCESS_TRANSFER_WRITE_BIT);
    check(calls.size() == 2 && calls.back().image_memory_barriers.front().oldLayout == general, "write after write");
    use(fragment, VK_ACCESS_SHADER_READ_BIT);
    check(calls.size() == 3 && calls.back().src_stage_mask == transfer &&
              calls.back().image_memory_barriers.front().srcAccessMask == VK_ACCESS_TRANSFER_WRITE_BIT,
          "same-layout read observes write");
    use(transfer, VK_ACCESS_TRANSFER_READ_BIT);
    use(transfer, VK_ACCESS_TRANSFER_READ_BIT);
    check(calls.size() == 3, "no redundant read barriers");
    use(transfer, VK_ACCESS_TRANSFER_WRITE_BIT, true);
    const auto& discard = calls.back().image_memory_barriers.front();
    check(calls.size() == 4 && calls.back().src_stage_mask == (fragment | transfer) &&
              discard.srcAccessMask == (VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT) &&
              discard.oldLayout == VK_IMAGE_LAYOUT_UNDEFINED, "discard waits for prior readers");
}

void test_subresources() {
    VkMock mock;
    ImageLayoutTracker tracker(3, 4);
    const auto fn = mock.functions().pipeline_barrier;
    check(tracker.transition(cb, fn, image, color, 0, 3, 1, 2, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, transfer,
                             VK_ACCESS_TRANSFER_WRITE_BIT), "middle layers");
    check(!tracker.uniform() && tracker.state(2, 1)->layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL &&
              tracker.state(1, 3)->layout == VK_IMAGE_LAYOUT_UNDEFINED, "partial transition preserves neighbors");
    check(tracker.transition(cb, fn, image, color, 0, 3, 0, 4, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, fragment,
                             VK_ACCESS_SHADER_READ_BIT), "full range");
    const auto& calls = mock.pipeline_barriers;
    check(calls.size() == 2 && calls.back().image_memory_barriers.size() == 3 &&
              calls.back().src_stage_mask == (VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT | transfer),
          "batch and merge equal runs");
    for (uint32_t i = 0; i < 3; ++i) {
        const auto& b = calls.back().image_memory_barriers[i];
        const auto& range = b.subresourceRange;
        check(range.baseMipLevel == 0 && range.levelCount == 3 && range.baseArrayLayer == (i == 2 ? 3 : i) &&
                  range.layerCount == (i == 1 ? 2u : 1u) &&
                  b.oldLayout == (i == 1 ? VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED),
              "merged barrier rectangle");
    }
    check(tracker.uniform(), "collapse identical states");
    auto recording = tracker;
    check(recording.set_external_layout(2, 1, general) && calls.size() == 2 &&
              recording.state(2, 1)->layout == general && recording.state(1, 1)->layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
          "adopt release layout without recording");
    check(recording.transition(cb, fn, image, color, 2, 1, 1, 1, general, fragment, VK_ACCESS_SHADER_READ_BIT) &&
              calls.size() == 3 && calls.back().src_stage_mask == VK_PIPELINE_STAGE_ALL_COMMANDS_BIT &&
              calls.back().image_memory_barriers.front().oldLayout == general, "wait for consumer");
    check(tracker.uniform() && tracker.state(2, 1)->layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
          "abandoned recording does not alter committed layouts");
}

void test_depth_stencil() {
    VkMock mock;
    constexpr auto depth = VK_IMAGE_ASPECT_DEPTH_BIT;
    constexpr auto both = depth | VK_IMAGE_ASPECT_STENCIL_BIT;
    ImageLayoutTracker tracker(1, 1, both);
    check(tracker.set_external_layout(0, 0, general), "combined image");
    check(tracker.transition(cb, mock.functions().pipeline_barrier, image, depth, 0, 1, 0, 1,
                             VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
                             VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, true), "depth clear");
    const auto& b = mock.pipeline_barriers.back().image_memory_barriers.front();
    check(b.oldLayout == general && b.subresourceRange.aspectMask == both, "depth-only discard preserves stencil");
}

void test_invalid() {
    VkMock mock;
    const auto fn = mock.functions().pipeline_barrier;
    ImageLayoutTracker tracker(2, 3);
    check(tracker.set_external_layout(1, 1, general), "seed");
    const auto before = *tracker.state(1, 1);
    check(!tracker.state(2, 0) && !tracker.state(0, 3) && !tracker.set_external_layout(1, 1, VK_IMAGE_LAYOUT_UNDEFINED) &&
              !tracker.set_external_layout(1, 3, general), "invalid release");
    check(!tracker.transition(cb, nullptr, image, color, 0, 2, 0, 3, general, transfer, 0) &&
              !tracker.transition(nullptr, fn, image, color, 0, 2, 0, 3, general, transfer, 0) &&
              !tracker.transition(cb, fn, VK_NULL_HANDLE, color, 0, 2, 0, 3, general, transfer, 0) &&
              !tracker.transition(cb, fn, image, color, 0, 2, 0, 3, general, 0, 0), "invalid command");
    check(!tracker.transition(cb, fn, image, color, 0, 0, 0, 3, general, transfer, 0) &&
              !tracker.transition(cb, fn, image, color, 1, UINT32_MAX, 0, 3, general, transfer, 0) &&
              !tracker.transition(cb, fn, image, color, 0, 2, UINT32_MAX, 2, general, transfer, 0) &&
              !tracker.transition(cb, fn, image, VK_IMAGE_ASPECT_DEPTH_BIT, 0, 2, 0, 3, general, transfer, 0) &&
              !tracker.transition(cb, fn, image, color, 0, 2, 0, 3, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                                  transfer, 0), "invalid range, layout or aspect");
    check(mock.pipeline_barriers.empty() && *tracker.state(1, 1) == before &&
              tracker.state(0, 0)->layout == VK_IMAGE_LAYOUT_UNDEFINED, "no partial effect");
}

} // namespace

int main() {
    test_dependencies();
    test_subresources();
    test_depth_stencil();
    test_invalid();
}
