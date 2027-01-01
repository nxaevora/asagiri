// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "vk_memory.h"

#include <algorithm>
#include <bit>
#include <new>
#include <utility>

namespace asagiri_res {
namespace {

constexpr VkDeviceSize kProbeBufferBytes = 4096;
constexpr uint32_t kProbeExtent = 64;

uint32_t type_bit(uint32_t index) { return index < 32 ? 1u << index : 0u; }

bool fail(std::string& error, const char* message) {
    error = message;
    return false;
}

bool vk_error(std::string& error, const char* call, VkResult result) {
    error = std::string(call) + " failed (" + std::to_string(result) + ")";
    return false;
}

} // namespace

void DeviceMemoryAllocator::init(VkDevice device, const VulkanLoader* loader, uint32_t host_type_index,
                                 bool host_coherent, uint32_t device_type_index) {
    std::lock_guard lock(mutex_);
    shutdown_locked();
    device_ = device;
    loader_ = loader;
    host_type_index_ = host_type_index;
    requested_device_type_index_ = device_type_index;
    host_coherent_ = host_coherent;
}

void DeviceMemoryAllocator::shutdown() {
    std::lock_guard lock(mutex_);
    shutdown_locked();
}

void DeviceMemoryAllocator::shutdown_locked() {
    for (const auto& slab : slabs_) { loader_->freeMemory(device_, slab.memory, nullptr); }
    for (VkDeviceMemory memory : dedicated_) { loader_->freeMemory(device_, memory, nullptr); }
    slabs_.clear();
    dedicated_.clear();
    device_ = VK_NULL_HANDLE;
    loader_ = nullptr;
    requested_device_type_index_ = UINT32_MAX;
    probed_ = false;
    d24s8_supported_ = false;
}

bool DeviceMemoryAllocator::d24s8_supported() const {
    if (probed_.load(std::memory_order_acquire)) { return d24s8_supported_; }
    std::lock_guard lock(mutex_);
    return d24s8_supported_;
}

bool DeviceMemoryAllocator::ensure_probed(std::string& error) {
    if (probed_.load(std::memory_order_acquire)) { return true; }
    std::lock_guard lock(mutex_);
    error.clear();
    return ensure_probed_locked(error);
}

bool DeviceMemoryAllocator::ensure_probed_locked(std::string& error) {
    if (probed_) { return true; }
    if (!device_ || !loader_ || !loader_->createBuffer || !loader_->getBufferMemoryRequirements ||
        !loader_->destroyBuffer || !loader_->createImage || !loader_->getImageMemoryRequirements ||
        !loader_->destroyImage) {
        return fail(error, "device memory probe unavailable");
    }

    VkBufferCreateInfo buffer_info{};
    buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    buffer_info.size = kProbeBufferBytes;
    buffer_info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                        VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                        VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkResult result = loader_->createBuffer(device_, &buffer_info, nullptr, &buffer);
    if (result != VK_SUCCESS) { return vk_error(error, "vkCreateBuffer", result); }
    VkMemoryRequirements buffer_req{};
    loader_->getBufferMemoryRequirements(device_, buffer, &buffer_req);
    loader_->destroyBuffer(device_, buffer, nullptr);

    VkImageCreateInfo image_info{};
    image_info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    image_info.imageType = VK_IMAGE_TYPE_2D;
    image_info.format = VK_FORMAT_R8G8B8A8_UNORM;
    image_info.extent = {kProbeExtent, kProbeExtent, 1};
    image_info.mipLevels = 1;
    image_info.arrayLayers = 1;
    image_info.samples = VK_SAMPLE_COUNT_1_BIT;
    image_info.tiling = VK_IMAGE_TILING_OPTIMAL;
    constexpr VkImageUsageFlags usage =
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    image_info.usage = usage | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    VkImage image = VK_NULL_HANDLE;
    result = loader_->createImage(device_, &image_info, nullptr, &image);
    if (result != VK_SUCCESS) { return vk_error(error, "vkCreateImage", result); }
    VkMemoryRequirements image_req{};
    loader_->getImageMemoryRequirements(device_, image, &image_req);
    loader_->destroyImage(device_, image, nullptr);

    image_info.format = VK_FORMAT_D24_UNORM_S8_UINT;
    image_info.usage = usage | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    result = loader_->createImage(device_, &image_info, nullptr, &image);
    if (result == VK_SUCCESS) {
        loader_->destroyImage(device_, image, nullptr);
    } else if (result != VK_ERROR_FORMAT_NOT_SUPPORTED) {
        return vk_error(error, "vkCreateImage (D24S8)", result);
    }
    d24s8_supported_ = result == VK_SUCCESS;

    // Use the V5-selected memory type when it is compatible with both buffers
    // and optimal images. Older callers keep the automatic non-host preference.
    const uint32_t common = buffer_req.memoryTypeBits & image_req.memoryTypeBits;
    const uint32_t preferred = common & ~type_bit(host_type_index_);
    if (requested_device_type_index_ != UINT32_MAX) {
        if (!(common & type_bit(requested_device_type_index_))) {
            return fail(error, "configured device memory type cannot back buffers and optimal images");
        }
        device_type_index_ = requested_device_type_index_;
    } else {
        device_type_index_ = common ? std::countr_zero(preferred ? preferred : common) : host_type_index_;
    }
    probed_ = true;
    return true;
}

uint32_t DeviceMemoryAllocator::select_device_type_locked(uint32_t type_bits) const {
    if (type_bits & type_bit(device_type_index_)) { return device_type_index_; }
    const uint32_t other = type_bits & ~type_bit(host_type_index_);
    return std::countr_zero(other ? other : type_bits);
}

bool DeviceMemoryAllocator::Slab::take(const VkMemoryRequirements& req, VkDeviceSize& offset) {
    for (size_t i = 0; i < spans.size(); ++i) {
        const Span span = spans[i];
        if (!span.free || span.size < req.size) { continue; }
        const VkDeviceSize remainder = span.offset % req.alignment;
        const VkDeviceSize pad = remainder ? req.alignment - remainder : 0;
        if (pad > span.size - req.size) { continue; }
        const VkDeviceSize tail = span.size - pad - req.size;
        // All offsets are bounded by the slab. Grow before modifying the old span in case allocation fails.
        spans.insert(spans.begin() + i, (pad != 0) + (tail != 0), Span{});
        if (pad) { spans[i++] = {span.offset, pad, true}; }
        offset = span.offset + pad;
        spans[i++] = {offset, req.size, false};
        if (tail) { spans[i] = {offset + req.size, tail, true}; }
        return true;
    }
    return false;
}

void DeviceMemoryAllocator::Slab::release(const MemorySlice& slice) {
    auto it = std::lower_bound(spans.begin(), spans.end(), slice.offset,
                               [](const Span& span, VkDeviceSize offset) { return span.offset < offset; });
    if (it == spans.end() || it->offset != slice.offset || it->size != slice.size || it->free) { return; }
    it->free = true;
    if (it + 1 != spans.end() && (it + 1)->free) {
        it->size += (it + 1)->size;
        spans.erase(it + 1);
    }
    if (it != spans.begin() && (it - 1)->free) {
        (it - 1)->size += it->size;
        spans.erase(it);
    }
}

bool DeviceMemoryAllocator::allocate_locked(VkDeviceSize size, uint32_t type, VkDeviceMemory& memory,
                                            std::string& error) {
    if (!device_ || !loader_ || !loader_->allocateMemory || !loader_->freeMemory) {
        return fail(error, "device memory allocator unavailable");
    }
    VkMemoryAllocateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    info.allocationSize = size;
    info.memoryTypeIndex = type;
    VkDeviceMemory allocated = VK_NULL_HANDLE;
    const VkResult result = loader_->allocateMemory(device_, &info, nullptr, &allocated);
    if (result != VK_SUCCESS) { return vk_error(error, "vkAllocateMemory", result); }
    memory = allocated;
    return true;
}

bool DeviceMemoryAllocator::allocate_dedicated_locked(VkDeviceSize size, uint32_t type, VkDeviceMemory& memory,
                                                      std::string& error) {
    dedicated_.reserve(dedicated_.size() + 1);
    if (!allocate_locked(size, type, memory, error)) { return false; }
    dedicated_.push_back(memory);
    return true;
}

void DeviceMemoryAllocator::free_dedicated_locked(VkDeviceMemory memory) {
    auto it = std::find(dedicated_.begin(), dedicated_.end(), memory);
    if (it == dedicated_.end()) { return; }
    loader_->freeMemory(device_, memory, nullptr);
    *it = dedicated_.back();
    dedicated_.pop_back();
}

bool DeviceMemoryAllocator::allocate_device(MemoryPoolKind kind, const VkMemoryRequirements& req, MemorySlice& out,
                                            std::string& error) try {
    out = {};
    error.clear();
    if (!req.size || !req.memoryTypeBits || !std::has_single_bit(req.alignment) ||
        (kind != MemoryPoolKind::DeviceBuffer && kind != MemoryPoolKind::DeviceImage)) {
        return fail(error, "invalid device memory requirements");
    }

    std::lock_guard lock(mutex_);
    if (!ensure_probed_locked(error)) { return false; }
    const uint32_t type = select_device_type_locked(req.memoryTypeBits);
    if (req.size >= kDedicatedThreshold) {
        VkDeviceMemory memory = VK_NULL_HANDLE;
        if (!allocate_dedicated_locked(req.size, type, memory, error)) { return false; }
        out = {memory, 0, req.size, UINT32_MAX, kind};
        return true;
    }
    for (uint32_t i = 0; i < slabs_.size(); ++i) {
        auto& slab = slabs_[i];
        VkDeviceSize offset = 0;
        if (slab.kind == kind && slab.type == type && slab.take(req, offset)) {
            out = {slab.memory, offset, req.size, i, kind};
            return true;
        }
    }

    // Reserve all bookkeeping before vkAllocateMemory so publishing the new block cannot throw.
    if (slabs_.size() >= UINT32_MAX) { return fail(error, "device memory slab limit reached"); }
    slabs_.reserve(slabs_.size() + 1);
    Slab slab{kind, type, VK_NULL_HANDLE, {{0, req.size, false}, {req.size, kSlabBytes - req.size, true}}};
    if (!allocate_locked(kSlabBytes, type, slab.memory, error)) { return false; }
    out = {slab.memory, 0, req.size, static_cast<uint32_t>(slabs_.size()), kind};
    slabs_.push_back(std::move(slab));
    return true;
} catch (const std::bad_alloc&) {
    return fail(error, "out of memory");
}

void DeviceMemoryAllocator::free_device(const MemorySlice& slice) {
    if (!slice.valid()) { return; }
    std::lock_guard lock(mutex_);
    if (slice.block_index == UINT32_MAX) {
        free_dedicated_locked(slice.memory);
    } else if (slice.block_index < slabs_.size()) {
        auto& slab = slabs_[slice.block_index];
        if (slice.memory == slab.memory && slice.kind == slab.kind) { slab.release(slice); }
    }
}

bool DeviceMemoryAllocator::allocate_host_dedicated(const VkMemoryRequirements& req, VkDeviceMemory& out_mem,
                                                    std::string& error) try {
    out_mem = VK_NULL_HANDLE;
    error.clear();
    std::lock_guard lock(mutex_);
    if (!req.size || !(req.memoryTypeBits & type_bit(host_type_index_))) {
        return fail(error, "incompatible host memory requirements");
    }
    return allocate_dedicated_locked(req.size, host_type_index_, out_mem, error);
} catch (const std::bad_alloc&) {
    return fail(error, "out of memory");
}

void DeviceMemoryAllocator::free_host_dedicated(VkDeviceMemory mem) {
    std::lock_guard lock(mutex_);
    free_dedicated_locked(mem);
}

} // namespace asagiri_res
