// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "backend.h"

namespace asagiri_res {
namespace {

using asagiri_tex::FormatKind;

// Match the image type emitted by the shader translator. Raw loads and atomics
// always address 32-bit words, even for a TIC describing smaller components.
VkFormat storage_format(const asagiri_tex::FormatInfo& f, uint32_t kind) {
    if (kind == 1) { return VK_FORMAT_R32_UINT; }
    if (kind == 0) {
        return f.kind == FormatKind::Uint || f.kind == FormatKind::Sint ? VK_FORMAT_UNDEFINED : f.vk_format;
    }
    if (kind == 3) { return f.kind == FormatKind::Sint ? f.vk_format : VK_FORMAT_UNDEFINED; }
    if (f.kind == FormatKind::Uint) { return f.vk_format; }
    switch (f.vk_format) {
        case VK_FORMAT_R8_SINT: return VK_FORMAT_R8_UINT;
        case VK_FORMAT_R8G8_SINT: return VK_FORMAT_R8G8_UINT;
        case VK_FORMAT_R8G8B8A8_SINT: return VK_FORMAT_R8G8B8A8_UINT;
        case VK_FORMAT_R16_SINT: return VK_FORMAT_R16_UINT;
        case VK_FORMAT_R16G16_SINT: return VK_FORMAT_R16G16_UINT;
        case VK_FORMAT_R16G16B16A16_SINT: return VK_FORMAT_R16G16B16A16_UINT;
        case VK_FORMAT_R32_SFLOAT:
        case VK_FORMAT_R32_SINT: return VK_FORMAT_R32_UINT;
        case VK_FORMAT_R32G32_SFLOAT:
        case VK_FORMAT_R32G32_SINT: return VK_FORMAT_R32G32_UINT;
        case VK_FORMAT_R32G32B32A32_SFLOAT:
        case VK_FORMAT_R32G32B32A32_SINT: return VK_FORMAT_R32G32B32A32_UINT;
        default: return VK_FORMAT_UNDEFINED;
    }
}

} // namespace

bool Backend::prepare_texel(Batch& batch, Descriptor& descriptor, const asagiri_tex::DecodedTic& tic,
                            uint32_t flags, std::string& error) {
    const uint32_t kind = (flags >> 4) & 3;
    if (!tic.gva || !tic.tic0) {
        descriptor.device = {};
        descriptor.texel_format = kind == 0 ? VK_FORMAT_R32_SFLOAT : kind == 3 ? VK_FORMAT_R32_SINT : VK_FORMAT_R32_UINT;
        return true;
    }
    const auto f = asagiri_tex::map_tic_format(tic.tic0, false, true);
    if (tic.header_version != 0 || tic.tex_type != 6 || !tic.gva || !f.bytes_per_block || f.block_w != 1 ||
        f.block_h != 1 || f.expand_rgb32 || f.aspect != VK_IMAGE_ASPECT_COLOR_BIT) {
        error = "invalid storage texel buffer TIC";
        return false;
    }
    const VkFormat format = storage_format(f, kind);
    const uint64_t bytes = uint64_t(tic.width) * f.bytes_per_block;
    const uint64_t element = kind == 1 ? 4 : f.bytes_per_block;
    // Buffer cache regions are 64 KiB aligned. The ABI does not expose device
    // limits, so require the portable Vulkan texel buffer offset alignment.
    if (format == VK_FORMAT_UNDEFINED || bytes < element || bytes > (64ull << 20) || tic.gva % 256) {
        error = "unsupported storage texel buffer format, size or alignment";
        return false;
    }
    descriptor.texel_format = format;
    descriptor.device = {tic.gva, bytes / element * element};
    // IMGBUF has no read-only flag. Preserve prior GPU writes during staging
    // and publish ownership for the whole visible view after submission.
    return buffers.stage(batch.plan, descriptor.device, "storage texel", callbacks_, user_, error) &&
           batch.plan.write(descriptor.device, error);
}

bool Backend::bind_texel(Batch& batch, Descriptor& descriptor, VkCommandBuffer cb,
                         VkBufferView& out, std::string& error) {
    VkBufferViewCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO;
    info.format = descriptor.texel_format;
    if (descriptor.device.valid()) {
        const auto buffer = buffers.resolve(descriptor.device);
        if (!buffer) {
            error = "unresolved storage texel buffer";
            return false;
        }
        info.buffer = buffer->buffer;
        info.offset = descriptor.device.address - buffer->start;
        info.range = descriptor.device.size;
    } else {
        // An unbound writable image must not alias guest data or another slot.
        info.range = 65536 * 4;
        const auto buffer = buffers.scratch(batch.plan, info.range, error);
        if (!buffer) { return false; }
        info.buffer = buffer->buffer;
        record_.pass.end(*vk_, cb);
        vk_->cmdFillBuffer(cb, info.buffer, 0, info.range, 0);
        memory_barrier(*vk_, cb);
    }
    batch.arena->views.push_back(VK_NULL_HANDLE);
    if (vk_->createBufferView(device_, &info, nullptr, &batch.arena->views.back()) != VK_SUCCESS) {
        batch.arena->views.pop_back();
        error = "vkCreateBufferView failed for storage texel buffer";
        return false;
    }
    out = batch.arena->views.back();
    return true;
}

} // namespace asagiri_res
