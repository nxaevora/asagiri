// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#pragma once

#include "probe_common.h"
#include "vk_loader.h"

#include <string>

struct MemoryChoice {
    uint32_t index = 0;
    VkMemoryPropertyFlags flags = 0;
    bool found = false;
};

bool pickMemoryType(const VkPhysicalDeviceMemoryProperties& properties, uint32_t typeBits,
                    VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred, VkMemoryPropertyFlags avoided,
                    MemoryChoice& choice);
std::string memoryPropertyNames(VkMemoryPropertyFlags flags);

struct GpuContext {
    VulkanApi* api = nullptr;
    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queueFamily = 0;
    VkPhysicalDeviceMemoryProperties memoryProperties{};
    VkDeviceSize minImportAlignment = 0;
    VkDeviceSize maxAllocationSize = 0;
    uint32_t maxAllocationCount = 0;
    VkDeviceSize maxStorageBufferRange = 0;
    uint32_t maxWorkGroupCountX = 0;
    bool queueHasGraphics = false;
    bool hasHostImport = false;
    double timestampPeriodNs = 0.0;
    uint32_t timestampValidBits = 0;

    VkDescriptorSetLayout descriptorSetLayout = VK_NULL_HANDLE;
    VkDescriptorPool descriptorPool = VK_NULL_HANDLE;
    VkDescriptorSet descriptorSet = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkCommandPool commandPool = VK_NULL_HANDLE;
    VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkQueryPool queryPool = VK_NULL_HANDLE;

    VkCallResult setupCompute();
    void destroyCompute();
    void updateDescriptors(VkBuffer input, VkBuffer partials);
    VkCallResult beginCommand();
    VkCallResult submitAndWait();
    void recordDispatch(uint32_t workgroups, uint32_t count, uint32_t strideWords, bool bindVertex, VkBuffer input);
    void recordHostReadBarrier(VkBuffer partials);
};

class GpuBuffer {
  public:
    explicit GpuBuffer(GpuContext& context);
    ~GpuBuffer();
    GpuBuffer(const GpuBuffer&) = delete;
    GpuBuffer& operator=(const GpuBuffer&) = delete;

    CaseResult createPlain(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags required,
                           VkMemoryPropertyFlags preferred, VkMemoryPropertyFlags avoided = 0);
    CaseResult createImported(void* hostPointer, VkDeviceSize size, VkBufferUsageFlags usage, double* allocateMs);
    void destroyBuffer();
    VkDeviceMemory takeMemory();
    VkBuffer handle() const { return buffer_; }
    VkDeviceMemory memory() const { return memory_; }
    VkDeviceSize size() const { return size_; }
    uint32_t memoryTypeIndex() const { return memoryTypeIndex_; }
    VkMemoryPropertyFlags memoryFlags() const { return memoryFlags_; }

  private:
    void releaseAll();
    GpuContext* context_;
    VkBuffer buffer_ = VK_NULL_HANDLE;
    VkDeviceMemory memory_ = VK_NULL_HANDLE;
    VkDeviceSize size_ = 0;
    uint32_t memoryTypeIndex_ = 0;
    VkMemoryPropertyFlags memoryFlags_ = 0;
};

uint32_t workgroupCount(uint32_t count);
bool alignHostImport(VkDeviceSize requested, VkDeviceSize alignment, VkDeviceSize& aligned, CaseResult& skipped);
VkDeviceSize clampDispatchBytes(const GpuContext& context, VkDeviceSize requested);

CaseResult runVerifiedDispatch(GpuContext& context, VkBuffer input, VkBuffer partials, void* partialsHost,
                               uint32_t workgroups, uint32_t count, uint32_t strideWords, bool bindVertex,
                               uint32_t expectedSum, bool timed, double* elapsedNs);
CaseResult verifyLinearSum(GpuContext& context, VkBuffer input, VkDeviceSize bytes, bool bindVertex,
                           uint32_t expectedSum);
