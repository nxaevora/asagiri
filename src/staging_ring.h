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

// Coherent submissions may append to a live tail. Noncoherent flushes require exclusive chunks.
// The caller supplies a monotonically increasing internal serial and finishes writing before flush_submission.
class StagingRing {
public:
    static constexpr VkDeviceSize kDefaultChunkBytes = 16ull * 1024 * 1024;
    static constexpr size_t kMaxIdleChunks = 16;

    ~StagingRing() { shutdown(); }
    void init(VkDevice device, const VulkanLoader* loader, DeviceMemoryAllocator* allocator,
              std::atomic<uint64_t>* destroy_gen = nullptr);
    void shutdown();

    bool allocate(uint64_t sync_token, VkDeviceSize size, VkDeviceSize alignment, StagingSlice& out,
                  std::string& error);
    bool flush_submission(uint64_t sync_token, std::string& error);
    void reclaim(uint64_t completed_sync_token, bool confirmed = true) noexcept;
    void discard_submission(uint64_t sync_token) noexcept;

private:
    struct Chunk {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        uint8_t* mapped = nullptr;
        VkDeviceSize used = 0;
        uint64_t first_owner = 0, last_owner = 0;
        bool oversized = false;
        bool dirty = false;
        bool abandoned = false;
    };

    bool create_chunk_locked(VkDeviceSize size, Chunk& chunk, std::string& error);
    void destroy_chunk_locked(Chunk& chunk);
    void recycle_locked(size_t index) noexcept;
    struct RollbackMark {
        uint64_t serial = 0;
        VkBuffer tail_buffer{};
        VkDeviceSize prev_used = 0;
        uint64_t prev_last_owner = 0;
    } rollback_;
    uint64_t completed_serial_ = 0;
    void shutdown_locked();

    VkDevice device_ = VK_NULL_HANDLE;
    const VulkanLoader* loader_ = nullptr;
    DeviceMemoryAllocator* allocator_ = nullptr;
    std::atomic<uint64_t>* destroy_gen_ = nullptr;
    // Only the producer touches the unpublished tail. Reclaim uses owner serials.
    VkBuffer hot_buffer_{};
    uint8_t* hot_mapped_ = nullptr;
    VkDeviceSize hot_used_ = 0;
    uint64_t hot_serial_ = 0;
    void sync_hot_locked() noexcept;
    void cache_tail(const Chunk& chunk) noexcept;
    std::mutex mutex_;
    std::vector<Chunk> active_;
    // The completion and rollback paths must never allocate.
    std::array<Chunk, kMaxIdleChunks> idle_{};
    size_t idle_count_ = 0;
};

} // namespace asagiri_res
