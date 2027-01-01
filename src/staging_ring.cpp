// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors

#include "staging_ring.h"

#include <algorithm>
#include <new>
#include <utility>

namespace asagiri_res {

void StagingRing::init(VkDevice device, const VulkanLoader* loader, DeviceMemoryAllocator* allocator,
                       std::atomic<uint64_t>* destroy_gen) {
    std::lock_guard lock(mutex_);
    shutdown_locked();
    device_ = device;
    loader_ = loader;
    allocator_ = allocator;
    destroy_gen_ = destroy_gen;
}

void StagingRing::shutdown() {
    std::lock_guard lock(mutex_);
    shutdown_locked();
}

void StagingRing::cache_tail(const Chunk& chunk) noexcept {
    if (chunk.oversized) { return; }
    hot_buffer_ = chunk.buffer;
    hot_mapped_ = chunk.mapped;
    hot_used_ = chunk.used;
    hot_serial_ = chunk.last_owner;
}

void StagingRing::sync_hot_locked() noexcept {
    if (!hot_buffer_) { return; }
    for (auto it = active_.rbegin(); it != active_.rend(); ++it) {
        if (it->buffer == hot_buffer_) {
            it->used = hot_used_;
            break;
        }
    }
    hot_buffer_ = {};
    hot_mapped_ = nullptr;
    hot_used_ = hot_serial_ = 0;
}

void StagingRing::shutdown_locked() {
    sync_hot_locked();
    for (auto& chunk : active_) { destroy_chunk_locked(chunk); }
    active_.clear();
    rollback_ = {};
    completed_serial_ = 0;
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
    if (chunk.buffer && destroy_gen_) { destroy_gen_->fetch_add(1, std::memory_order_release); }
    if (chunk.mapped) { loader_->unmapMemory(device_, chunk.memory); }
    if (chunk.buffer) { loader_->destroyBuffer(device_, chunk.buffer, nullptr); }
    if (chunk.memory) { allocator_->free_host_dedicated(chunk.memory); }
    chunk = {};
}

bool StagingRing::allocate(uint64_t sync_token, VkDeviceSize size, VkDeviceSize alignment, StagingSlice& out,
                           std::string& error) {
    alignment = std::max<VkDeviceSize>(alignment, 256);
    if (hot_buffer_ && hot_serial_ == sync_token && size && size <= kDefaultChunkBytes) {
        const auto remainder = hot_used_ % alignment;
        const auto padding = remainder ? alignment - remainder : 0;
        const auto available = kDefaultChunkBytes - hot_used_;
        if (padding <= available && size <= available - padding) {
            const auto offset = hot_used_ + padding;
            hot_used_ = offset + size;
            out = {hot_buffer_, offset, size, hot_mapped_ + offset};
            return true;
        }
    }
    std::lock_guard lock(mutex_);
    sync_hot_locked();
    out = {};
    Chunk next;
    try {
        if (!device_ || !loader_ || !allocator_ || size == 0 || size > SIZE_MAX - 4095) {
            error = "invalid staging allocation";
            return false;
        }
        // Keep the mark through flush. Publishing pending ranges can still fail afterwards.
        if (rollback_.serial != sync_token) { rollback_ = {}; }
        if (size <= kDefaultChunkBytes) {
            for (auto it = active_.rbegin(); it != active_.rend(); ++it) {
                if (it->oversized || it->abandoned || it->last_owner > sync_token) { continue; }
                const bool shared = it->last_owner < sync_token;
                if (shared && (!allocator_->host_coherent() || rollback_.tail_buffer)) { continue; }
                const VkDeviceSize remainder = it->used % alignment;
                const VkDeviceSize padding = remainder ? alignment - remainder : 0;
                const VkDeviceSize available = kDefaultChunkBytes - it->used;
                if (padding > available || size > available - padding) { break; }
                const VkDeviceSize offset = it->used + padding;
                if (shared) { rollback_ = {sync_token, it->buffer, it->used, it->last_owner}; }
                it->last_owner = sync_token;
                it->dirty = true;
                it->used = offset + size;
                cache_tail(*it);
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
        next.first_owner = next.last_owner = sync_token;
        next.used = size;
        next.dirty = true;
        active_.push_back(next);
        cache_tail(next);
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
    sync_hot_locked();
    for (auto& chunk : active_) {
        if (chunk.last_owner != sync_token || !chunk.dirty) { continue; }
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

void StagingRing::recycle_locked(size_t index) noexcept {
    auto& chunk = active_[index];
    if (!chunk.oversized && idle_count_ < kMaxIdleChunks) {
        chunk.used = chunk.first_owner = chunk.last_owner = 0;
        chunk.dirty = false;
        idle_[idle_count_++] = chunk;
    } else {
        destroy_chunk_locked(chunk);
    }
    chunk = active_.back();
    active_.pop_back();
}

void StagingRing::reclaim(uint64_t completed, bool confirmed) noexcept {
    std::lock_guard lock(mutex_);
    completed_serial_ = std::max(completed_serial_, completed);
    for (size_t i = active_.size(); i--;) {
        auto& chunk = active_[i];
        // Retain just the chunks that could contain unconfirmed work. A later
        // coherent append can already have advanced the shared tail.
        if (!confirmed && chunk.first_owner <= completed_serial_ && completed_serial_ <= chunk.last_owner) {
            chunk.abandoned = true;
        }
        if (!chunk.abandoned && chunk.last_owner <= completed_serial_) { recycle_locked(i); }
    }
}

void StagingRing::discard_submission(uint64_t serial) noexcept {
    std::lock_guard lock(mutex_);
    sync_hot_locked();
    for (size_t i = active_.size(); i--;) {
        if (active_[i].first_owner == serial) { recycle_locked(i); }
    }
    if (rollback_.serial != serial) { return; }
    for (size_t i = 0; i < active_.size(); ++i) {
        auto& chunk = active_[i];
        if (chunk.buffer != rollback_.tail_buffer) { continue; }
        chunk.used = rollback_.prev_used;
        chunk.last_owner = rollback_.prev_last_owner;
        chunk.dirty = false;
        if (!chunk.abandoned && chunk.last_owner <= completed_serial_) { recycle_locked(i); }
        break;
    }
    rollback_ = {};
}

} // namespace asagiri_res
