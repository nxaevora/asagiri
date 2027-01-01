// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "render_fixture.h"
#include "record_counts.h"

#include <bit>
#include <cstdio>
#include <cstdlib>

namespace {

using render_test::Fixture;
using Words = std::vector<uint32_t>;
constexpr uint32_t kAddress = 0xabcde;
constexpr uint32_t kGva = 0x800000;
constexpr uint32_t kWidth = 32;
constexpr uint32_t kHeight = 16;

Words clear(uint32_t color) {
    constexpr uint32_t one = std::bit_cast<uint32_t>(1.f);
    return {asagiri_op::kNvnOpClearColor, 24, 24, 0, 0, 15, color & 1 ? one : 0, color & 2 ? one : 0,
            color & 4 ? one : 0, one};
}

constexpr auto name = "present:00000000000abcde:00000001";
asagiri_target early{};

void ready(void* data, uint64_t token, const asagiri_vulkan_handle* buffers, uint32_t count) {
    auto& f = *static_cast<Fixture*>(data);
    if (early.name) {
        // Acquire before even queuing the producer, when its fence cannot have signaled yet.
        const auto result = asagiri_target_acquire(f.instance, &early);
        if (count ? result != ASAGIRI_RESULT_OK || !early.image || early.semaphore != render_test::handle_to_u64(f.signal)
                  : result != ASAGIRI_RESULT_UNSUPPORTED) {
            std::fprintf(stderr, "unexpected present lease at command handoff\n");
            std::abort();
        }
    }
    Fixture::ready(data, token, buffers, count);
}

bool early_present(Fixture& f, bool fail, asagiri_target* keep = nullptr) {
    auto& vk = asagiri_test_loader(f.instance);
    if (fail) { vk.endCommandBuffer = [](VkCommandBuffer) { return VK_ERROR_OUT_OF_HOST_MEMORY; }; }
    if (vk.resetFences(f.ctx.device, 1, &f.fence) != VK_SUCCESS) { return false; }
    f.ctx.vk.destroySemaphore(f.ctx.device, f.signal, nullptr);
    f.signal = VK_NULL_HANDLE;
    VkSemaphoreCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    if (f.ctx.vk.createSemaphore(f.ctx.device, &info, nullptr, &f.signal) != VK_SUCCESS) { return false; }
    early = {};
    early.size = sizeof(early);
    early.version = ASAGIRI_INTERFACE_VERSION;
    early.name = keep ? ASAGIRI_TARGET_PRESENT : name;
    const auto signal = render_test::handle_to_u64(f.signal);
    const asagiri_submission_target target{sizeof(target), early.version, early.name, VK_IMAGE_LAYOUT_UNDEFINED,
                                           VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL};
    asagiri_submission submit{};
    submit.size = sizeof(submit);
    submit.version = early.version;
    submit.sync_token = submit.frame_number = ++f.serial;
    submit.completion_fence = render_test::handle_to_u64(f.fence);
    submit.signal_semaphores = &signal;
    const uint32_t bind[] = {asagiri_op::kNvnOpBindTargetName, 24, 24, 0, kAddress, 0, 1, 7,
                             0x73657270, 0x00746e65}; // "present"
    const asagiri_command_list list{sizeof(list), early.version, bind, sizeof(bind)};
    if (keep) {
        submit.command_lists = &list;
        submit.command_list_count = 1;
    }
    submit.targets = &target;
    submit.signal_semaphore_count = submit.target_count = submit.is_frame_last = 1;
    if (asagiri_submission_submit(f.instance, &submit, nullptr) != ASAGIRI_RESULT_OK) { return false; }
    asagiri_test_wait_retired(f.instance);
    if (f.frame != f.serial || f.done != f.serial || f.ready_count != unsigned(!fail)) { return false; }
    if (keep) { *keep = early; return true; }
    return fail || asagiri_target_release(f.instance, &early) == ASAGIRI_RESULT_OK;
}

bool matches(const Fixture& f, uint32_t color) {
    if (f.pixels.size() != kWidth * kHeight * 4) { return false; }
    for (size_t i = 0; i < f.pixels.size(); ++i) {
        if (f.pixels[i] != (((color | 8u) >> (i % 4)) & 1u) * 255u) { return false; }
    }
    return true;
}
} // namespace

int main() {
    Fixture f;
    if (!f.init(nullptr, ready)) { return 1; }
    auto& rt = f.textures[kAddress];
    rt.size = sizeof(rt);
    rt.version = ASAGIRI_INTERFACE_VERSION;
    rt.address = kGva;
    rt.format = 0x25;
    rt.width = kWidth;
    rt.height = kHeight;
    rt.target = rt.levels = rt.depth = 1;
    rt.linear_stride = kWidth * 4;
    rt.storage_size = rt.layer_stride = rt.linear_stride * kHeight;
    f.memory[kGva].resize(rt.storage_size, 255);
    // Empty work needs neither a framebuffer nor a shader. Exercise every draw kind and dispatch axis.
    Words empty = clear(1);
    empty.insert(empty.end(), {asagiri_op::kNvnOpClearDepthStencil, 16, 16, 0, 0, 1, 0, 255});
    for (uint32_t kind = 0; kind <= 4; ++kind) {
        for (uint32_t count : {0u, 3u}) {
            empty.insert(empty.end(), {asagiri_op::kNvnOpDraw, 40, 40, 0, kind, 4, 1, count,
                                       0, 0, 0, 0, 0, count ? 0u : 1u});
        }
    }
    for (uint32_t axis = 0; axis < 3; ++axis) {
        empty.insert(empty.end(), {asagiri_op::kNvnOpDispatch, 16, 16, 0, axis != 0, axis != 1, axis != 2, 0});
    }
    if (!f.submit(empty) || !f.written.empty()) { return 12; }
    // No prior GPU producer. The first present must use the guest surface.
    if (!f.submit({}, kAddress) || !matches(f, 7)) { return 2; }

    Words bind{asagiri_op::kNvnOpSetRenderTargets, 512, 512, 0, 1, 0, kAddress, 0, 1};
    bind.resize(4 + 128);
    bind.insert(bind.end(), {asagiri_op::kNvnOpClearDepthStencil, 16, 16, 0, 0, 1, 0, 255});
    bind.insert(bind.end(), {asagiri_op::kNvnOpClearColor, 24, 24, 0, 1, 15, 0, 0, 0, 0});
    if (!f.submit(bind)) { return 3; }
    for (uint32_t color = 0; color < 7; ++color) {
        // Inherited framebuffer, an independent flush, then no lists at all. Alternate with direct presents.
        if (color % 2 == 0) {
            if (!f.submit(clear(color)) || !f.submit({}, kAddress)) { return 4; }
        } else if (!f.submit(clear(color), kAddress)) {
            return 5;
        }
        if (!matches(f, color)) { return 6; }
    }
    // Reject the entire list before recording the first clear or acquiring a display lease.
    Words rejected = clear(2);
    auto masked = clear(3);
    masked[5] = 1;
    rejected.insert(rejected.end(), masked.begin(), masked.end());
    render_test::observe(f.instance);
    if (f.submit(rejected, kAddress)) { return 9; }
    if (f.frame == f.serial || f.done == f.serial) { return 10; }
    if (render_test::counts.begin != 0 || render_test::counts.end != 0) { return 13; }
    // The previous successful present left the source in TRANSFER_SRC. A leaked
    // COLOR_ATTACHMENT layout would cause a spurious transition on this retry.
    render_test::counts = {};
    if (!f.submit({}, kAddress) || !matches(f, 6) || render_test::counts.from_color) { return 11; }
    const asagiri_range write{sizeof(write), ASAGIRI_INTERFACE_VERSION, kGva + 1, 1};
    if (asagiri_range_need_write(f.instance, &write) != ASAGIRI_RESULT_OK ||
        !f.submit({}, kAddress) || !matches(f, 7)) { return 7; }

    asagiri_target target{};
    target.size = sizeof(target);
    target.version = ASAGIRI_INTERFACE_VERSION;
    target.name = name;
    if (asagiri_target_acquire(f.instance, &target) != ASAGIRI_RESULT_UNSUPPORTED ||
        asagiri_target_release(f.instance, &target) != ASAGIRI_RESULT_UNSUPPORTED) { return 8; }
    render_test::count<&render_test::RecordCounts::images>(asagiri_test_loader(f.instance).createImage);
    for (unsigned i = 0; i < 6; ++i) {
        if (!early_present(f, false) || render_test::counts.images) { return 14; }
    }
    // Keep two canonical leases alive together and release in reverse order.
    asagiri_target first{}, second{};
    if (!early_present(f, false, &first)) { return 16; }
    const auto first_signal = f.signal;
    f.signal = VK_NULL_HANDLE;
    const bool pair = early_present(f, false, &second) && first.image != second.image &&
                      first.semaphore != second.semaphore &&
                      asagiri_target_release(f.instance, &second) == ASAGIRI_RESULT_OK &&
                      asagiri_target_release(f.instance, &first) == ASAGIRI_RESULT_OK;
    f.ctx.vk.destroySemaphore(f.ctx.device, first_signal, nullptr);
    if (!pair) { return 17; }
    if (!early_present(f, true)) { return 15; }
    return 0;
}
