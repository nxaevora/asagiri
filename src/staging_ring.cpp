// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors

#include "staging_ring.h"

#include <algorithm>
#include <new>
#include <utility>

namespace asagiri_res {

void StagingRing::init(VkDevice device, const VulkanLoader* loader, DeviceMemoryAllocator* allocator) {
    std::lock_guard lock(mutex_);
    shutdown_locked();
    device_ = device;
    loader_ = loader;
    allocator_ = allocator;
}

void StagingRing::shutdown() {
    std::lock_guard lock(mutex_);
    shutdown_locked();
}

void StagingRing::shutdown_locked() {
    for (auto& chunk : active_) { destroy_chunk_locked(chunk); }
    active_.clear();
    while (idle_count_) { destroy_chunk_locked(idle_[--idle_count_]); }
    device_ = VK_NULL_HANDLE;
    loader_ = nullptr;
    allocator_ = nullptr;
}

bool StagingRing::create_chunk_locked(VkDeviceSize size, Chunk& chunk, std::string& error) {
    VkBufferCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.size = chunk.oversized ? (size + 4095) & ~VkDeviceSize{4095} : kDefaultChunkBytes;
    info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer buffer = VK_NULL_HANDLE;
    if (loader_->createBuffer(device_, &info, nullptr, &buffer) != VK_SUCCESS) {
        error = "vkCreateBuffer failed for staging";
        return false;
    }
    chunk.buffer = buffer;
    VkMemoryRequirements req{};
    loader_->getBufferMemoryRequirements(device_, buffer, &req);
    if (req.size < info.size) {
        error = "invalid staging buffer memory requirements";
        return false;
    }
    VkDeviceMemory memory = VK_NULL_HANDLE;
    if (!allocator_->allocate_host_dedicated(req, memory, error)) { return false; }
    chunk.memory = memory;
    if (loader_->bindBufferMemory(device_, buffer, memory, 0) != VK_SUCCESS) {
        error = "vkBindBufferMemory failed for staging";
        return false;
    }
    void* mapped = nullptr;
    if (loader_->mapMemory(device_, memory, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS || !mapped) {
        error = "vkMapMemory failed for staging";
        return false;
    }
    chunk.mapped = static_cast<uint8_t*>(mapped);
    return true;
}

void StagingRing::destroy_chunk_locked(Chunk& chunk) {
    if (chunk.mapped) { loader_->unmapMemory(device_, chunk.memory); }
    if (chunk.buffer) { loader_->destroyBuffer(device_, chunk.buffer, nullptr); }
    if (chunk.memory) { allocator_->free_host_dedicated(chunk.memory); }
    chunk = {};
}

bool StagingRing::allocate(uint64_t sync_token, VkDeviceSize size, VkDeviceSize alignment, StagingSlice& out,
                           std::string& error) {
    std::lock_guard lock(mutex_);
    out = {};
    Chunk next;
    try {
        if (!device_ || !loader_ || !allocator_ || size == 0 || size > SIZE_MAX - 4095) {
            error = "invalid staging allocation";
            return false;
        }
        alignment = std::max<VkDeviceSize>(alignment, 256);
        if (size <= kDefaultChunkBytes) {
            for (auto it = active_.rbegin(); it != active_.rend(); ++it) {
                if (it->owner != sync_token || it->oversized || !it->dirty) { continue; }
                const VkDeviceSize remainder = it->used % alignment;
                const VkDeviceSize padding = remainder ? alignment - remainder : 0;
                const VkDeviceSize available = kDefaultChunkBytes - it->used;
                if (padding > available || size > available - padding) { break; }
                const VkDeviceSize offset = it->used + padding;
                it->used = offset + size;
                out = {it->buffer, offset, size, it->mapped + offset};
                return true;
            }
        }
        if (size <= kDefaultChunkBytes && idle_count_) {
            next = std::exchange(idle_[--idle_count_], {});
        } else {
            next.oversized = size > kDefaultChunkBytes;
            if (!create_chunk_locked(size, next, error)) {
                destroy_chunk_locked(next);
                return false;
            }
        }
        next.owner = sync_token;
        next.used = size;
        next.dirty = true;
        active_.push_back(next);
        out = {next.buffer, 0, size, next.mapped};
        return true;
    } catch (const std::bad_alloc&) {
        destroy_chunk_locked(next);
        error.clear();
        return false;
    }
}

bool StagingRing::flush_submission(uint64_t sync_token, std::string& error) {
    std::lock_guard lock(mutex_);
    for (auto& chunk : active_) {
        if (chunk.owner != sync_token || !chunk.dirty) { continue; }
        if (!allocator_->host_coherent()) {
            // The engine does not expose nonCoherentAtomSize. Map and flush the entire exclusive allocation.
            VkMappedMemoryRange range{};
            range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
            range.memory = chunk.memory;
            range.offset = 0;
            range.size = VK_WHOLE_SIZE;
            if (loader_->flushMappedMemoryRanges(device_, 1, &range) != VK_SUCCESS) {
                try {
                    error = "vkFlushMappedMemoryRanges failed for staging";
                } catch (const std::bad_alloc&) {
                    error.clear();
                }
                return false;
            }
        }
        chunk.dirty = false;
    }
    return true;
}

void StagingRing::release_locked(uint64_t first, uint64_t last) {
    for (size_t i = 0; i < active_.size();) {
        Chunk& chunk = active_[i];
        if (chunk.owner < first || chunk.owner > last) {
            ++i;
            continue;
        }
        if (!chunk.oversized && idle_count_ < kMaxIdleChunks) {
            idle_[idle_count_++] = chunk;
        } else {
            destroy_chunk_locked(chunk);
        }
        chunk = active_.back();
        active_.pop_back();
    }
}

void StagingRing::reclaim(uint64_t completed_sync_token) {
    std::lock_guard lock(mutex_);
    release_locked(0, completed_sync_token);
}

void StagingRing::discard_submission(uint64_t sync_token) {
    std::lock_guard lock(mutex_);
    release_locked(sync_token, sync_token);
}

} // namespace asagiri_res
