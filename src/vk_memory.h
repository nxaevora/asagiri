// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#pragma once

#include "vulkan_loader.h"

#include <cstdint>
#include <mutex>
#include <atomic>
#include <string>
#include <vector>

namespace asagiri_res {

enum class MemoryPoolKind : uint8_t { DeviceBuffer, DeviceImage };

struct MemorySlice {
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    VkDeviceSize size = 0;
    uint32_t block_index = UINT32_MAX; // Dedicated allocations have no slab index.
    MemoryPoolKind kind = MemoryPoolKind::DeviceBuffer;

    bool valid() const { return memory != VK_NULL_HANDLE; }
};

// The loader and device outlive the allocator. Destroy bound resources and retire their GPU work before freeing.
class DeviceMemoryAllocator {
public:
    static constexpr VkDeviceSize kSlabBytes = 32ull * 1024 * 1024;
    static constexpr VkDeviceSize kDedicatedThreshold = kSlabBytes / 2;

    ~DeviceMemoryAllocator() { shutdown(); }
    void init(VkDevice device, const VulkanLoader* loader, uint32_t host_type_index, bool host_coherent,
              uint32_t device_type_index = UINT32_MAX);
    void shutdown();

    // Call before choosing the first depth image format. Device allocations also probe on first use.
    bool ensure_probed(std::string& error);
    bool d24s8_supported() const;
    bool allocate_device(MemoryPoolKind kind, const VkMemoryRequirements& req, MemorySlice& out, std::string& error);
    void free_device(const MemorySlice& slice);

    bool allocate_host_dedicated(const VkMemoryRequirements& req, VkDeviceMemory& out_mem, std::string& error);
    void free_host_dedicated(VkDeviceMemory mem);
    bool host_coherent() const { return host_coherent_; }
    uint32_t host_type_index() const { return host_type_index_; }

private:
    // Keep live and free spans in offset order. Freeing can then coalesce neighbors without allocating.
    struct Span {
        VkDeviceSize offset;
        VkDeviceSize size;
        bool free;
    };
    struct Slab {
        MemoryPoolKind kind;
        uint32_t type;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        std::vector<Span> spans;

        bool take(const VkMemoryRequirements& req, VkDeviceSize& offset);
        void release(const MemorySlice& slice);
    };

    bool ensure_probed_locked(std::string& error);
    uint32_t select_device_type_locked(uint32_t type_bits) const;
    bool allocate_locked(VkDeviceSize size, uint32_t type, VkDeviceMemory& memory, std::string& error);
    bool allocate_dedicated_locked(VkDeviceSize size, uint32_t type, VkDeviceMemory& memory, std::string& error);
    void free_dedicated_locked(VkDeviceMemory memory);
    void shutdown_locked();

    VkDevice device_ = VK_NULL_HANDLE;
    const VulkanLoader* loader_ = nullptr;
    uint32_t host_type_index_ = 0;
    uint32_t requested_device_type_index_ = UINT32_MAX;
    bool host_coherent_ = true;

    mutable std::mutex mutex_;
    std::atomic<bool> probed_{false};
    uint32_t device_type_index_ = 0;
    bool d24s8_supported_ = false;
    std::vector<Slab> slabs_;
    std::vector<VkDeviceMemory> dedicated_;
};

} // namespace asagiri_res
