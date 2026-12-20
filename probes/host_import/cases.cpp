// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "cases.h"

#include "host_memory.h"

#include <algorithm>
#include <cstdio>
#include <iterator>
#include <memory>
#include <vector>

namespace {

constexpr uint32_t kWatchPageIndices[] = {0, 1, 7, 31, 1023, 16383};
constexpr VkBufferUsageFlags kStorageVertexUsage =
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
constexpr uint32_t kCommittedBlockStep = 2;
constexpr uint32_t kSeedCommittedBlocks = 0x6A09E667u;

enum class WatchResetOrder { BeforeImport, AfterImport };
enum class WatchGpuRead { None, FullRange };

CaseResult reserveCommitted(HostMemory& host, VkDeviceSize bytes) {
    if (!host.reserve(static_cast<size_t>(bytes), true) || !host.commitAll()) {
        return CaseResult::skipped("VirtualAlloc failed");
    }
    return CaseResult::okResult();
}

CaseResult runImportCase(GpuContext& context, VkDeviceSize bytes, uint32_t seed, VkBufferUsageFlags usage,
                         bool bindVertex) {
    if (!context.hasHostImport) { return CaseResult::skipped("VK_EXT_external_memory_host not present"); }
    VkDeviceSize aligned = 0;
    CaseResult skipped;
    const VkDeviceSize limit = clampDispatchBytes(context, bytes);
    if (!alignHostImport(limit, context.minImportAlignment, aligned, skipped)) { return skipped; }
    HostMemory host;
    CaseResult result = reserveCommitted(host, aligned);
    if (!result.ok()) return result;
    const size_t wordCount = static_cast<size_t>(aligned / sizeof(uint32_t));
    fillPattern(reinterpret_cast<uint32_t*>(host.data()), wordCount, seed);
    const uint32_t expected = sumLinear(reinterpret_cast<const uint32_t*>(host.data()), wordCount);
    GpuBuffer buffer(context);
    result = buffer.createImported(host.data(), aligned, usage, nullptr);
    if (!result.ok()) return result;
    return verifyLinearSum(context, buffer.handle(), aligned, bindVertex, expected);
}

CaseResult runGpuReadOnce(GpuContext& context, VkBuffer input, VkDeviceSize bytes) {
    const uint32_t count = static_cast<uint32_t>(bytes / sizeof(uint32_t));
    const uint32_t workgroups = workgroupCount(count);
    const VkDeviceSize partialBytes = static_cast<VkDeviceSize>(workgroups) * sizeof(uint32_t);
    GpuBuffer partials(context);
    CaseResult result =
        partials.createPlain(partialBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
    if (!result.ok()) return result;
    context.updateDescriptors(input, partials.handle());
    VkCallResult checked = context.beginCommand();
    if (checked.ok()) {
        context.recordDispatch(workgroups, count, 0, false, input);
        checked = context.submitAndWait();
    }
    if (!checked.ok()) return CaseResult::failed(checked.call, checked.result);
    return CaseResult::okResult();
}

CaseResult runWatchCase(GpuContext& context, WatchResetOrder resetOrder, WatchGpuRead gpuRead, WatchCounts& counts) {
    counts.expected = std::size(kWatchPageIndices);
    if (!context.hasHostImport) { return CaseResult::skipped("VK_EXT_external_memory_host not present"); }
    const VkDeviceSize alignment = context.minImportAlignment == 0 ? 1 : context.minImportAlignment;
    if ((kWatchBytes % alignment) != 0) {
        return CaseResult::skipped("minImportedHostPointerAlignment does not divide watch range");
    }
    HostMemory host;
    CaseResult result = reserveCommitted(host, kWatchBytes);
    if (!result.ok()) return result;
    const bool resetBeforeImport = resetOrder == WatchResetOrder::BeforeImport;
    if (resetBeforeImport && !host.resetWriteWatch()) { return CaseResult::skipped("ResetWriteWatch failed"); }
    GpuBuffer buffer(context);
    result = buffer.createImported(host.data(), kWatchBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, nullptr);
    if (!result.ok()) return result;
    if (!resetBeforeImport && !host.resetWriteWatch()) { return CaseResult::skipped("ResetWriteWatch failed"); }
    if (gpuRead == WatchGpuRead::FullRange) {
        result = runGpuReadOnce(context, buffer.handle(), kWatchBytes);
        if (!result.ok()) return result;
    }

    for (uint32_t i = 0; i < static_cast<uint32_t>(std::size(kWatchPageIndices)); ++i) {
        const size_t offset = static_cast<size_t>(kWatchPageIndices[i] * kPageBytes);
        host.data()[offset] = static_cast<uint8_t>(0x40u + i);
    }
    std::vector<uintptr_t> actual;
    if (!host.getWriteWatchPages(actual)) { return CaseResult::failed("GetWriteWatch", VK_ERROR_UNKNOWN); }
    counts.reported = actual.size();
    counts.reportedKnown = true;
    std::vector<uintptr_t> expected;
    expected.reserve(std::size(kWatchPageIndices));
    for (const uint32_t pageIndex : kWatchPageIndices) {
        expected.push_back(reinterpret_cast<uintptr_t>(host.data()) + static_cast<uintptr_t>(pageIndex * kPageBytes));
    }
    std::sort(actual.begin(), actual.end());
    std::sort(expected.begin(), expected.end());
    if (actual != expected) { return CaseResult::failed("write watch pages", VK_SUCCESS); }
    return CaseResult::okResult();
}

} // namespace

CaseResult runCaseSmall(GpuContext& context) {
    return runImportCase(context, kSmallBytes, kSeedSmall, kStorageVertexUsage, true);
}

CaseResult runCaseLarge(GpuContext& context) {
    if (context.maxAllocationCount == 0) { return CaseResult::skipped("maxMemoryAllocationCount is zero"); }
    VkDeviceSize limit = kLargeLimitBytes;
    if (context.maxAllocationSize != 0 && context.maxAllocationSize < limit) { limit = context.maxAllocationSize; }
    limit = clampDispatchBytes(context, limit);
    VkDeviceSize aligned = 0;
    CaseResult skipped;
    if (!alignHostImport(limit, context.minImportAlignment, aligned, skipped)) { return skipped; }
    std::printf("large size: %llu bytes\n", static_cast<unsigned long long>(aligned));
    return runImportCase(context, aligned, kSeedLarge, kStorageVertexUsage, true);
}

CaseResult runCasePieces(GpuContext& context) {
    if (!context.hasHostImport) { return CaseResult::skipped("VK_EXT_external_memory_host not present"); }
    const VkDeviceSize alignment = context.minImportAlignment == 0 ? 1 : context.minImportAlignment;
    if ((kPieceBytes % alignment) != 0) {
        return CaseResult::skipped("minImportedHostPointerAlignment does not divide 256 MB");
    }
    VkDeviceSize pieceBytes = 0;
    CaseResult skipped;
    if (!alignHostImport(clampDispatchBytes(context, kPieceBytes), alignment, pieceBytes, skipped)) { return skipped; }
    HostMemory host;
    CaseResult result = reserveCommitted(host, pieceBytes * kPieceCount);
    if (!result.ok()) return result;
    std::vector<std::unique_ptr<GpuBuffer>> buffers;
    buffers.reserve(kPieceCount);
    for (uint32_t i = 0; i < kPieceCount; ++i) {
        auto buffer = std::make_unique<GpuBuffer>(context);
        void* pointer = host.data() + static_cast<size_t>(i * pieceBytes);
        result = buffer->createImported(pointer, pieceBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, nullptr);
        if (!result.ok()) return result;
        buffers.push_back(std::move(buffer));
    }
    return CaseResult::okResult();
}

CaseResult runCaseCommittedBlocks(GpuContext& context) {
    if (!context.hasHostImport) { return CaseResult::skipped("VK_EXT_external_memory_host not present"); }
    const VkDeviceSize alignment = context.minImportAlignment == 0 ? 1 : context.minImportAlignment;
    if ((kHoleBlockBytes % alignment) != 0) {
        return CaseResult::skipped("minImportedHostPointerAlignment does not divide hole block");
    }
    HostMemory host;
    if (!host.reserve(static_cast<size_t>(kHolesBytes), true)) {
        return CaseResult::skipped("VirtualAlloc reserve failed");
    }
    for (uint32_t block = 0; block < kHoleBlockCount; block += kCommittedBlockStep) {
        if (!host.commit(static_cast<size_t>(block * kHoleBlockBytes), static_cast<size_t>(kHoleBlockBytes))) {
            return CaseResult::skipped("VirtualAlloc commit failed");
        }
    }
    const size_t wordCount = static_cast<size_t>(kHoleBlockBytes / sizeof(uint32_t));
    std::vector<std::unique_ptr<GpuBuffer>> buffers;
    std::vector<uint32_t> expectedSums;
    buffers.reserve(kHoleBlockCount / kCommittedBlockStep);
    expectedSums.reserve(kHoleBlockCount / kCommittedBlockStep);
    for (uint32_t block = 0; block < kHoleBlockCount; block += kCommittedBlockStep) {
        uint8_t* pointer = host.data() + static_cast<size_t>(block * kHoleBlockBytes);
        fillPattern(reinterpret_cast<uint32_t*>(pointer), wordCount, kSeedCommittedBlocks);
        expectedSums.push_back(sumLinear(reinterpret_cast<const uint32_t*>(pointer), wordCount));
        auto buffer = std::make_unique<GpuBuffer>(context);
        CaseResult result =
            buffer->createImported(pointer, kHoleBlockBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, nullptr);
        if (!result.ok()) return result;
        buffers.push_back(std::move(buffer));
    }
    CaseResult first =
        verifyLinearSum(context, buffers.front()->handle(), kHoleBlockBytes, false, expectedSums.front());
    if (!first.ok()) return first;
    return verifyLinearSum(context, buffers.back()->handle(), kHoleBlockBytes, false, expectedSums.back());
}

CaseResult runCaseHoles(GpuContext& context) {
    if (!context.hasHostImport) { return CaseResult::skipped("VK_EXT_external_memory_host not present"); }
    const VkDeviceSize alignment = context.minImportAlignment == 0 ? 1 : context.minImportAlignment;
    if ((kHolesBytes % alignment) != 0) {
        return CaseResult::skipped("minImportedHostPointerAlignment does not divide hole range");
    }
    HostMemory host;
    if (!host.reserve(static_cast<size_t>(kHolesBytes), true)) {
        return CaseResult::skipped("VirtualAlloc reserve failed");
    }
    for (uint32_t block = 0; block < kHoleBlockCount; block += kCommittedBlockStep) {
        if (!host.commit(static_cast<size_t>(block * kHoleBlockBytes), static_cast<size_t>(kHoleBlockBytes))) {
            return CaseResult::skipped("VirtualAlloc commit failed");
        }
    }
    GpuBuffer buffer(context);
    return buffer.createImported(host.data(), kHolesBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, nullptr);
}

CaseResult runCaseLateWrite(GpuContext& context) {
    if (!context.hasHostImport) { return CaseResult::skipped("VK_EXT_external_memory_host not present"); }
    VkDeviceSize aligned = 0;
    CaseResult skipped;
    if (!alignHostImport(kLateWriteBytes, context.minImportAlignment, aligned, skipped)) { return skipped; }
    HostMemory host;
    CaseResult result = reserveCommitted(host, aligned);
    if (!result.ok()) return result;
    const size_t wordCount = static_cast<size_t>(aligned / sizeof(uint32_t));
    fillPattern(reinterpret_cast<uint32_t*>(host.data()), wordCount, kSeedLateFirst);
    GpuBuffer buffer(context);
    result = buffer.createImported(host.data(), aligned, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, nullptr);
    if (!result.ok()) return result;
    if ((buffer.memoryFlags() & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) == 0) {
        return CaseResult::skipped("memory type is not host coherent");
    }
    fillPattern(reinterpret_cast<uint32_t*>(host.data()), wordCount, kSeedLateSecond);
    const uint32_t expected = sumLinear(reinterpret_cast<const uint32_t*>(host.data()), wordCount);
    return verifyLinearSum(context, buffer.handle(), aligned, false, expected);
}

CaseResult runCaseWatch(GpuContext& context, WatchCounts& counts) {
    return runWatchCase(context, WatchResetOrder::BeforeImport, WatchGpuRead::None, counts);
}

CaseResult runCaseWatchReset(GpuContext& context, WatchCounts& counts) {
    return runWatchCase(context, WatchResetOrder::AfterImport, WatchGpuRead::None, counts);
}

CaseResult runCaseWatchSubmit(GpuContext& context, WatchCounts& counts) {
    return runWatchCase(context, WatchResetOrder::AfterImport, WatchGpuRead::FullRange, counts);
}
