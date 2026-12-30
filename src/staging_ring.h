// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#pragma once

#include "vk_memory.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace asagiri_res {

struct StagingSlice {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    VkDeviceSize size = 0;
    uint8_t* mapped = nullptr;
    bool valid() const { return buffer != VK_NULL_HANDLE && mapped != nullptr; }
};

// Each submission owns its chunks exclusively through fence retirement, including the last partial chunk.
// The caller supplies a monotonically increasing internal serial and finishes writing before flush_submission.
class StagingRing {
public:
    static constexpr VkDeviceSize kDefaultChunkBytes = 16ull * 1024 * 1024;
    static constexpr size_t kMaxIdleChunks = 4;

    ~StagingRing() { shutdown(); }
    void init(VkDevice device, const VulkanLoader* loader, DeviceMemoryAllocator* allocator);
    void shutdown();

    bool allocate(uint64_t sync_token, VkDeviceSize size, VkDeviceSize alignment, StagingSlice& out,
                  std::string& error);
    bool flush_submission(uint64_t sync_token, std::string& error);
    void reclaim(uint64_t completed_sync_token);
    void discard_submission(uint64_t sync_token);

private:
    struct Chunk {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        uint8_t* mapped = nullptr;
        VkDeviceSize used = 0;
        uint64_t owner = 0;
        bool oversized = false;
        bool dirty = false;
    };

    bool create_chunk_locked(VkDeviceSize size, Chunk& chunk, std::string& error);
    void destroy_chunk_locked(Chunk& chunk);
    void release_locked(uint64_t first, uint64_t last);
    void shutdown_locked();

    VkDevice device_ = VK_NULL_HANDLE;
    const VulkanLoader* loader_ = nullptr;
    DeviceMemoryAllocator* allocator_ = nullptr;
    std::mutex mutex_;
    std::vector<Chunk> active_;
    // The completion and rollback paths must never allocate.
    std::array<Chunk, kMaxIdleChunks> idle_{};
    size_t idle_count_ = 0;
};

} // namespace asagiri_res
