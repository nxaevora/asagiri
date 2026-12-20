// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "gpu_context.h"

#include "read_spv.h"

#include <cstdint>
#include <limits>

namespace {

constexpr uint32_t kNoMemoryType = std::numeric_limits<uint32_t>::max();
constexpr uint32_t kTimestampWidthBits = 64;

uint64_t timestampDelta(uint64_t start, uint64_t end, uint32_t validBits) {
    if (validBits == 0) { return 0; }
    uint64_t delta = end - start;
    if (validBits < kTimestampWidthBits) { delta &= (uint64_t{1} << validBits) - 1; }
    return delta;
}

std::string requirementTooLargeReason(VkDeviceSize required, VkDeviceSize size) {
    return "buffer requirements.size " + std::to_string(required) + " exceeds size " + std::to_string(size);
}

} // namespace

bool pickMemoryType(const VkPhysicalDeviceMemoryProperties& properties, uint32_t typeBits,
                    VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred, VkMemoryPropertyFlags avoided,
                    MemoryChoice& choice) {
    choice = MemoryChoice{};
    uint32_t preferredWithAvoided = kNoMemoryType;
    uint32_t fallbackWithoutAvoided = kNoMemoryType;
    uint32_t fallbackWithAvoided = kNoMemoryType;
    for (uint32_t index = 0; index < properties.memoryTypeCount; ++index) {
        if ((typeBits & (1u << index)) == 0) { continue; }
        const VkMemoryPropertyFlags flags = properties.memoryTypes[index].propertyFlags;
        if ((flags & required) != required) { continue; }
        const bool hasAvoided = (flags & avoided) != 0;
        if ((flags & preferred) == preferred) {
            if (!hasAvoided) {
                choice = MemoryChoice{index, flags, true};
                return true;
            }
            if (preferredWithAvoided == kNoMemoryType) { preferredWithAvoided = index; }
        }
        if (!hasAvoided && fallbackWithoutAvoided == kNoMemoryType) { fallbackWithoutAvoided = index; }
        if (fallbackWithAvoided == kNoMemoryType) { fallbackWithAvoided = index; }
    }
    uint32_t selected = preferredWithAvoided;
    if (selected == kNoMemoryType) {
        selected = fallbackWithoutAvoided != kNoMemoryType ? fallbackWithoutAvoided : fallbackWithAvoided;
    }
    if (selected == kNoMemoryType) { return false; }
    choice = MemoryChoice{selected, properties.memoryTypes[selected].propertyFlags, true};
    return true;
}

std::string memoryPropertyNames(VkMemoryPropertyFlags flags) {
    std::string text;
    const auto add = [&text](const char* name) {
        if (!text.empty()) { text += " | "; }
        text += name;
    };
    if (flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) add("DEVICE_LOCAL");
    if (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) add("HOST_VISIBLE");
    if (flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) add("HOST_COHERENT");
    if (flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) add("HOST_CACHED");
    if (flags & VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT) add("LAZILY_ALLOCATED");
    if (flags & VK_MEMORY_PROPERTY_PROTECTED_BIT) add("PROTECTED");
    if (flags & VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD) add("DEVICE_COHERENT_AMD");
    if (flags & VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD) add("DEVICE_UNCACHED_AMD");
    if (flags & VK_MEMORY_PROPERTY_RDMA_CAPABLE_BIT_NV) add("RDMA_CAPABLE_NV");
    if (text.empty()) { text = "none"; }
    return text;
}

VkCallResult GpuContext::setupCompute() {
    VkDescriptorSetLayoutBinding bindings[2]{};
    bindings[0].binding = 0;
    bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[0].descriptorCount = 1;
    bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    bindings[1].binding = 1;
    bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[1].descriptorCount = 1;
    bindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    VkDescriptorSetLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layoutInfo.bindingCount = 2;
    layoutInfo.pBindings = bindings;
    VkCallResult checked = vkCheck(api->createDescriptorSetLayout(device, &layoutInfo, nullptr, &descriptorSetLayout),
                                   "vkCreateDescriptorSetLayout");
    if (!checked.ok()) return checked;

    VkDescriptorPoolSize poolSize{};
    poolSize.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    poolSize.descriptorCount = 2;
    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.maxSets = 1;
    poolInfo.poolSizeCount = 1;
    poolInfo.pPoolSizes = &poolSize;
    checked = vkCheck(api->createDescriptorPool(device, &poolInfo, nullptr, &descriptorPool), "vkCreateDescriptorPool");
    if (!checked.ok()) return checked;

    VkDescriptorSetAllocateInfo allocateInfo{};
    allocateInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocateInfo.descriptorPool = descriptorPool;
    allocateInfo.descriptorSetCount = 1;
    allocateInfo.pSetLayouts = &descriptorSetLayout;
    checked = vkCheck(api->allocateDescriptorSets(device, &allocateInfo, &descriptorSet), "vkAllocateDescriptorSets");
    if (!checked.ok()) return checked;

    VkPushConstantRange pushRange{};
    pushRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pushRange.offset = 0;
    pushRange.size = kPushConstantSize;
    VkPipelineLayoutCreateInfo pipelineLayoutInfo{};
    pipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pipelineLayoutInfo.setLayoutCount = 1;
    pipelineLayoutInfo.pSetLayouts = &descriptorSetLayout;
    pipelineLayoutInfo.pushConstantRangeCount = 1;
    pipelineLayoutInfo.pPushConstantRanges = &pushRange;
    checked = vkCheck(api->createPipelineLayout(device, &pipelineLayoutInfo, nullptr, &pipelineLayout),
                      "vkCreatePipelineLayout");
    if (!checked.ok()) return checked;

    VkShaderModuleCreateInfo shaderInfo{};
    shaderInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    shaderInfo.codeSize = sizeof(kReadCompSpv);
    shaderInfo.pCode = kReadCompSpv;
    VkShaderModule shader = VK_NULL_HANDLE;
    checked = vkCheck(api->createShaderModule(device, &shaderInfo, nullptr, &shader), "vkCreateShaderModule");
    if (!checked.ok()) return checked;

    VkComputePipelineCreateInfo pipelineInfo{};
    pipelineInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipelineInfo.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pipelineInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pipelineInfo.stage.module = shader;
    pipelineInfo.stage.pName = "main";
    pipelineInfo.layout = pipelineLayout;
    checked = vkCheck(api->createComputePipelines(device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &pipeline),
                      "vkCreateComputePipelines");
    api->destroyShaderModule(device, shader, nullptr);
    if (!checked.ok()) return checked;

    VkCommandPoolCreateInfo commandPoolInfo{};
    commandPoolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    commandPoolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    commandPoolInfo.queueFamilyIndex = queueFamily;
    checked = vkCheck(api->createCommandPool(device, &commandPoolInfo, nullptr, &commandPool), "vkCreateCommandPool");
    if (!checked.ok()) return checked;

    VkCommandBufferAllocateInfo commandInfo{};
    commandInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    commandInfo.commandPool = commandPool;
    commandInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    commandInfo.commandBufferCount = 1;
    checked = vkCheck(api->allocateCommandBuffers(device, &commandInfo, &commandBuffer), "vkAllocateCommandBuffers");
    if (!checked.ok()) return checked;

    VkFenceCreateInfo fenceInfo{};
    fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    checked = vkCheck(api->createFence(device, &fenceInfo, nullptr, &fence), "vkCreateFence");
    if (!checked.ok()) return checked;

    VkQueryPoolCreateInfo queryInfo{};
    queryInfo.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    queryInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
    queryInfo.queryCount = 2;
    checked = vkCheck(api->createQueryPool(device, &queryInfo, nullptr, &queryPool), "vkCreateQueryPool");
    return checked;
}

void GpuContext::destroyCompute() {
    if (api == nullptr || device == VK_NULL_HANDLE) { return; }
    if (queryPool != VK_NULL_HANDLE) {
        api->destroyQueryPool(device, queryPool, nullptr);
        queryPool = VK_NULL_HANDLE;
    }
    if (fence != VK_NULL_HANDLE) {
        api->destroyFence(device, fence, nullptr);
        fence = VK_NULL_HANDLE;
    }
    if (commandPool != VK_NULL_HANDLE) {
        api->destroyCommandPool(device, commandPool, nullptr);
        commandPool = VK_NULL_HANDLE;
        commandBuffer = VK_NULL_HANDLE;
    }
    if (pipeline != VK_NULL_HANDLE) {
        api->destroyPipeline(device, pipeline, nullptr);
        pipeline = VK_NULL_HANDLE;
    }
    if (pipelineLayout != VK_NULL_HANDLE) {
        api->destroyPipelineLayout(device, pipelineLayout, nullptr);
        pipelineLayout = VK_NULL_HANDLE;
    }
    if (descriptorPool != VK_NULL_HANDLE) {
        api->destroyDescriptorPool(device, descriptorPool, nullptr);
        descriptorPool = VK_NULL_HANDLE;
        descriptorSet = VK_NULL_HANDLE;
    }
    if (descriptorSetLayout != VK_NULL_HANDLE) {
        api->destroyDescriptorSetLayout(device, descriptorSetLayout, nullptr);
        descriptorSetLayout = VK_NULL_HANDLE;
    }
}

void GpuContext::updateDescriptors(VkBuffer input, VkBuffer partials) {
    VkDescriptorBufferInfo inputInfo{};
    inputInfo.buffer = input;
    inputInfo.offset = 0;
    inputInfo.range = VK_WHOLE_SIZE;
    VkDescriptorBufferInfo outputInfo{};
    outputInfo.buffer = partials;
    outputInfo.offset = 0;
    outputInfo.range = VK_WHOLE_SIZE;

    VkWriteDescriptorSet writes[2]{};
    writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[0].dstSet = descriptorSet;
    writes[0].dstBinding = 0;
    writes[0].descriptorCount = 1;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[0].pBufferInfo = &inputInfo;
    writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[1].dstSet = descriptorSet;
    writes[1].dstBinding = 1;
    writes[1].descriptorCount = 1;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[1].pBufferInfo = &outputInfo;
    api->updateDescriptorSets(device, 2, writes, 0, nullptr);
}

VkCallResult GpuContext::beginCommand() {
    VkCallResult checked = vkCheck(api->resetCommandPool(device, commandPool, 0), "vkResetCommandPool");
    if (!checked.ok()) return checked;
    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    return vkCheck(api->beginCommandBuffer(commandBuffer, &beginInfo), "vkBeginCommandBuffer");
}

VkCallResult GpuContext::submitAndWait() {
    VkCallResult checked = vkCheck(api->endCommandBuffer(commandBuffer), "vkEndCommandBuffer");
    if (!checked.ok()) return checked;
    checked = vkCheck(api->resetFences(device, 1, &fence), "vkResetFences");
    if (!checked.ok()) return checked;
    VkSubmitInfo submitInfo{};
    submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submitInfo.commandBufferCount = 1;
    submitInfo.pCommandBuffers = &commandBuffer;
    checked = vkCheck(api->queueSubmit(queue, 1, &submitInfo, fence), "vkQueueSubmit");
    if (!checked.ok()) return checked;
    return vkCheck(api->waitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX), "vkWaitForFences");
}

void GpuContext::recordDispatch(uint32_t workgroups, uint32_t count, uint32_t strideWords, bool bindVertex,
                                VkBuffer input) {
    api->cmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    api->cmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout, 0, 1, &descriptorSet, 0,
                               nullptr);
    const uint32_t params[4] = {count, strideWords, 0, 0};
    api->cmdPushConstants(commandBuffer, pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(params), params);
    if (bindVertex && queueHasGraphics) {
        const VkDeviceSize offset = 0;
        api->cmdBindVertexBuffers(commandBuffer, 0, 1, &input, &offset);
    }
    api->cmdDispatch(commandBuffer, workgroups, 1, 1);
}

void GpuContext::recordHostReadBarrier(VkBuffer partials) {
    VkBufferMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.buffer = partials;
    barrier.offset = 0;
    barrier.size = VK_WHOLE_SIZE;
    api->cmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0,
                            nullptr, 1, &barrier, 0, nullptr);
}

GpuBuffer::GpuBuffer(GpuContext& context) : context_(&context) {}

GpuBuffer::~GpuBuffer() { releaseAll(); }

void GpuBuffer::destroyBuffer() {
    if (buffer_ != VK_NULL_HANDLE) {
        context_->api->destroyBuffer(context_->device, buffer_, nullptr);
        buffer_ = VK_NULL_HANDLE;
    }
}

VkDeviceMemory GpuBuffer::takeMemory() {
    VkDeviceMemory memory = memory_;
    memory_ = VK_NULL_HANDLE;
    return memory;
}

void GpuBuffer::releaseAll() {
    destroyBuffer();
    if (memory_ != VK_NULL_HANDLE) {
        context_->api->freeMemory(context_->device, memory_, nullptr);
        memory_ = VK_NULL_HANDLE;
    }
    size_ = 0;
    memoryTypeIndex_ = 0;
    memoryFlags_ = 0;
}

CaseResult GpuBuffer::createPlain(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags required,
                                  VkMemoryPropertyFlags preferred, VkMemoryPropertyFlags avoided) {
    releaseAll();
    VkBufferCreateInfo bufferInfo{};
    bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bufferInfo.size = size;
    bufferInfo.usage = usage;
    bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer createdBuffer = VK_NULL_HANDLE;
    VkCallResult checked =
        vkCheck(context_->api->createBuffer(context_->device, &bufferInfo, nullptr, &createdBuffer), "vkCreateBuffer");
    if (!checked.ok()) return CaseResult::failed(checked.call, checked.result);
    buffer_ = createdBuffer;

    VkMemoryRequirements requirements{};
    context_->api->getBufferMemoryRequirements(context_->device, buffer_, &requirements);
    MemoryChoice choice;
    if (!pickMemoryType(context_->memoryProperties, requirements.memoryTypeBits, required, preferred, avoided,
                        choice)) {
        releaseAll();
        return CaseResult::skipped("no matching memory type");
    }
    VkMemoryAllocateInfo allocateInfo{};
    allocateInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocateInfo.allocationSize = requirements.size;
    allocateInfo.memoryTypeIndex = choice.index;
    VkDeviceMemory allocatedMemory = VK_NULL_HANDLE;
    checked = vkCheck(context_->api->allocateMemory(context_->device, &allocateInfo, nullptr, &allocatedMemory),
                      "vkAllocateMemory");
    if (!checked.ok()) {
        releaseAll();
        return CaseResult::failed(checked.call, checked.result);
    }
    memory_ = allocatedMemory;
    checked = vkCheck(context_->api->bindBufferMemory(context_->device, buffer_, memory_, 0), "vkBindBufferMemory");
    if (!checked.ok()) {
        releaseAll();
        return CaseResult::failed(checked.call, checked.result);
    }
    size_ = size;
    memoryTypeIndex_ = choice.index;
    memoryFlags_ = choice.flags;
    return CaseResult::okResult();
}

CaseResult GpuBuffer::createImported(void* hostPointer, VkDeviceSize size, VkBufferUsageFlags usage,
                                     double* allocateMs) {
    releaseAll();
    if (!context_->hasHostImport) { return CaseResult::skipped("VK_EXT_external_memory_host not present"); }
    const VkDeviceSize alignment = context_->minImportAlignment == 0 ? 1 : context_->minImportAlignment;
    if ((reinterpret_cast<uintptr_t>(hostPointer) % alignment) != 0) {
        return CaseResult::skipped("host pointer alignment");
    }
    if ((size % alignment) != 0) { return CaseResult::skipped("allocation size alignment"); }

    VkMemoryHostPointerPropertiesEXT hostProperties{};
    hostProperties.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
    VkCallResult checked = vkCheck(
        context_->api->getMemoryHostPointerProperties(
            context_->device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, hostPointer, &hostProperties),
        "vkGetMemoryHostPointerPropertiesEXT");
    if (!checked.ok()) return CaseResult::failed(checked.call, checked.result);

    VkExternalMemoryBufferCreateInfo externalInfo{};
    externalInfo.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
    externalInfo.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    VkBufferCreateInfo bufferInfo{};
    bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bufferInfo.pNext = &externalInfo;
    bufferInfo.size = size;
    bufferInfo.usage = usage;
    bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer createdBuffer = VK_NULL_HANDLE;
    checked =
        vkCheck(context_->api->createBuffer(context_->device, &bufferInfo, nullptr, &createdBuffer), "vkCreateBuffer");
    if (!checked.ok()) {
        releaseAll();
        return CaseResult::failed(checked.call, checked.result);
    }
    buffer_ = createdBuffer;

    VkMemoryDedicatedRequirements dedicated{};
    dedicated.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS;
    VkMemoryRequirements2 requirements2{};
    requirements2.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2;
    requirements2.pNext = &dedicated;
    VkBufferMemoryRequirementsInfo2 requirementsInfo{};
    requirementsInfo.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2;
    requirementsInfo.buffer = buffer_;
    context_->api->getBufferMemoryRequirements2(context_->device, &requirementsInfo, &requirements2);
    const VkMemoryRequirements& requirements = requirements2.memoryRequirements;
    if (requirements.size > size) {
        const std::string reason = requirementTooLargeReason(requirements.size, size);
        releaseAll();
        return CaseResult::skipped(reason.c_str());
    }
    // The specification forbids VkMemoryDedicatedAllocateInfo in a host-pointer
    // import chain (VUID-VkMemoryAllocateInfo-pNext-02806), so skip this buffer.
    if (dedicated.requiresDedicatedAllocation != VK_FALSE) {
        releaseAll();
        return CaseResult::skipped("buffer requires a dedicated allocation, which host pointer import forbids");
    }
    const uint32_t typeBits = hostProperties.memoryTypeBits & requirements.memoryTypeBits;
    MemoryChoice choice;
    bool found = pickMemoryType(context_->memoryProperties, typeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0, choice);
    if (!found) {
        found =
            pickMemoryType(context_->memoryProperties, typeBits, 0, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0, choice);
    }
    if (!found) {
        releaseAll();
        return CaseResult::skipped("no memory type accepts host pointer");
    }

    VkImportMemoryHostPointerInfoEXT importInfo{};
    importInfo.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT;
    importInfo.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    importInfo.pHostPointer = hostPointer;
    VkMemoryAllocateInfo allocateInfo{};
    allocateInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocateInfo.pNext = &importInfo;
    allocateInfo.allocationSize = size;
    allocateInfo.memoryTypeIndex = choice.index;

    VkDeviceMemory allocatedMemory = VK_NULL_HANDLE;
    const double start = nowSeconds();
    const VkResult allocateResult =
        context_->api->allocateMemory(context_->device, &allocateInfo, nullptr, &allocatedMemory);
    if (allocateMs != nullptr) { *allocateMs = (nowSeconds() - start) * 1000.0; }
    checked = vkCheck(allocateResult, "vkAllocateMemory");
    if (!checked.ok()) {
        releaseAll();
        return CaseResult::failed(checked.call, checked.result);
    }
    memory_ = allocatedMemory;
    checked = vkCheck(context_->api->bindBufferMemory(context_->device, buffer_, memory_, 0), "vkBindBufferMemory");
    if (!checked.ok()) {
        releaseAll();
        return CaseResult::failed(checked.call, checked.result);
    }
    size_ = size;
    memoryTypeIndex_ = choice.index;
    memoryFlags_ = choice.flags;
    return CaseResult::okResult();
}

uint32_t workgroupCount(uint32_t count) { return (count + kUnitsPerWorkgroup - 1) / kUnitsPerWorkgroup; }

VkDeviceSize clampDispatchBytes(const GpuContext& context, VkDeviceSize requested) {
    VkDeviceSize limit = requested;
    if (context.maxStorageBufferRange != 0 && context.maxStorageBufferRange < limit) {
        limit = context.maxStorageBufferRange;
    }
    const VkDeviceSize workgroupBytes =
        static_cast<VkDeviceSize>(context.maxWorkGroupCountX) * kUnitsPerWorkgroup * sizeof(uint32_t);
    if (context.maxWorkGroupCountX != 0 && workgroupBytes < limit) { limit = workgroupBytes; }
    return limit;
}

bool alignHostImport(VkDeviceSize requested, VkDeviceSize alignment, VkDeviceSize& aligned, CaseResult& skipped) {
    if (alignment == 0) { alignment = 1; }
    aligned = (requested / alignment) * alignment;
    if (aligned == 0) {
        skipped = CaseResult::skipped("allocation smaller than minImportedHostPointerAlignment");
        return false;
    }
    return true;
}

CaseResult runVerifiedDispatch(GpuContext& context, VkBuffer input, VkBuffer partials, void* partialsHost,
                               uint32_t workgroups, uint32_t count, uint32_t strideWords, bool bindVertex,
                               uint32_t expectedSum, bool timed, double* elapsedNs) {
    context.updateDescriptors(input, partials);
    VkCallResult checked = context.beginCommand();
    if (!checked.ok()) return CaseResult::failed(checked.call, checked.result);

    if (timed) {
        context.api->cmdResetQueryPool(context.commandBuffer, context.queryPool, 0, 2);
        context.api->cmdWriteTimestamp(context.commandBuffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, context.queryPool, 0);
    }
    context.recordDispatch(workgroups, count, strideWords, bindVertex, input);
    if (timed) {
        context.api->cmdWriteTimestamp(context.commandBuffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, context.queryPool,
                                       1);
    }
    context.recordHostReadBarrier(partials);

    checked = context.submitAndWait();
    if (!checked.ok()) return CaseResult::failed(checked.call, checked.result);

    if (timed) {
        uint64_t stamps[2] = {0, 0};
        checked = vkCheck(context.api->getQueryPoolResults(context.device, context.queryPool, 0, 2, sizeof(stamps),
                                                           stamps, sizeof(uint64_t),
                                                           VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT),
                          "vkGetQueryPoolResults");
        if (!checked.ok()) return CaseResult::failed(checked.call, checked.result);
        const uint64_t delta = timestampDelta(stamps[0], stamps[1], context.timestampValidBits);
        if (elapsedNs != nullptr) { *elapsedNs = static_cast<double>(delta) * context.timestampPeriodNs; }
    }

    const uint32_t* words = static_cast<const uint32_t*>(partialsHost);
    uint32_t sum = 0;
    for (uint32_t i = 0; i < workgroups; ++i) { sum += words[i]; }
    if (sum != expectedSum) { return CaseResult::failed("sum check", VK_SUCCESS); }
    return CaseResult::okResult();
}

CaseResult verifyLinearSum(GpuContext& context, VkBuffer input, VkDeviceSize bytes, bool bindVertex,
                           uint32_t expectedSum) {
    const uint32_t count = static_cast<uint32_t>(bytes / sizeof(uint32_t));
    const uint32_t workgroups = workgroupCount(count);
    const VkDeviceSize partialBytes = static_cast<VkDeviceSize>(workgroups) * sizeof(uint32_t);
    GpuBuffer partials(context);
    CaseResult result =
        partials.createPlain(partialBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
    if (!result.ok()) return result;
    void* mapped = nullptr;
    const VkResult mapResult = context.api->mapMemory(context.device, partials.memory(), 0, partialBytes, 0, &mapped);
    VkCallResult checked = vkCheck(mapResult, "vkMapMemory");
    if (!checked.ok()) return CaseResult::failed(checked.call, checked.result);
    result = runVerifiedDispatch(context, input, partials.handle(), mapped, workgroups, count, 0, bindVertex,
                                 expectedSum, false, nullptr);
    context.api->unmapMemory(context.device, partials.memory());
    return result;
}
