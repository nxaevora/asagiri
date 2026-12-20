// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "bench.h"

#include "host_memory.h"

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

struct BenchPattern {
    std::vector<uint32_t> words;
    uint32_t linearSum = 0;
    uint32_t stridedSum = 0;
};

struct BenchRow {
    CaseResult result;
    double linearGBs = 0.0;
    double stridedGBs = 0.0;
    uint32_t memoryTypeIndex = 0;
    VkMemoryPropertyFlags memoryFlags = 0;
};

void appendFormat(std::string& output, const char* format, ...) {
    char buffer[512];
    va_list arguments;
    va_start(arguments, format);
    std::vsnprintf(buffer, sizeof(buffer), format, arguments);
    va_end(arguments);
    output += buffer;
}

BenchPattern makeBenchPattern() {
    BenchPattern pattern;
    pattern.words.resize(static_cast<size_t>(kBenchBytes / sizeof(uint32_t)));
    fillPattern(pattern.words.data(), pattern.words.size(), kSeedBench);
    pattern.linearSum = sumLinear(pattern.words.data(), pattern.words.size());
    pattern.stridedSum = sumStrided16(pattern.words.data(), kBenchBytes, kRandomStrideBytes);
    return pattern;
}

CaseResult checkTimestampSupport(const GpuContext& context) {
    if (context.timestampValidBits == 0 || context.timestampPeriodNs <= 0.0) {
        return CaseResult::skipped("timestamp queries not supported on the compute queue");
    }
    return CaseResult::okResult();
}

double medianValue(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const size_t middle = values.size() / 2;
    if ((values.size() % 2) == 0) { return (values[middle - 1] + values[middle]) * 0.5; }
    return values[middle];
}

CaseResult measurePattern(GpuContext& context, VkBuffer input, VkBuffer partials, void* partialsHost, uint32_t count,
                          uint32_t strideWords, uint32_t expectedSum, double bytesPerRun, double& medianGBs) {
    const uint32_t workgroups = workgroupCount(count);
    std::vector<double> values;
    values.reserve(kBenchRuns);
    for (uint32_t run = 0; run < kBenchRuns; ++run) {
        double elapsedNs = 0.0;
        CaseResult result = runVerifiedDispatch(context, input, partials, partialsHost, workgroups, count, strideWords,
                                                false, expectedSum, true, &elapsedNs);
        if (!result.ok()) return result;
        if (elapsedNs <= 0.0) { return CaseResult::failed("timestamp query", VK_SUCCESS); }
        values.push_back(bytesPerRun / elapsedNs);
    }
    medianGBs = medianValue(values);
    return CaseResult::okResult();
}

CaseResult measureBothPatterns(GpuContext& context, VkBuffer input, VkBuffer partials, void* partialsHost,
                               const BenchPattern& pattern, BenchRow& row) {
    const uint32_t linearCount = static_cast<uint32_t>(kBenchBytes / sizeof(uint32_t));
    CaseResult result = measurePattern(context, input, partials, partialsHost, linearCount, 0, pattern.linearSum,
                                       static_cast<double>(kBenchBytes), row.linearGBs);
    if (!result.ok()) return result;

    const uint32_t stridedCount = static_cast<uint32_t>(kBenchBytes / kRandomStrideBytes);
    const double stridedBytes = static_cast<double>(stridedCount) * kStridedElementBytes;
    return measurePattern(context, input, partials, partialsHost, stridedCount, kRandomStrideBytes / sizeof(uint32_t),
                          pattern.stridedSum, stridedBytes, row.stridedGBs);
}

void appendRow(std::string& output, const char* name, const BenchRow& row) {
    if (row.result.ok()) {
        appendFormat(output, "%-15s %9.3f  %9.3f\n", name, row.linearGBs, row.stridedGBs);
        return;
    }
    if (row.result.state == CaseState::Skipped) {
        appendFormat(output, "speed %s: skipped (%s)\n", name, row.result.reason.c_str());
        return;
    }
    appendFormat(output, "speed %s: failed (%s, %s)\n", name, row.result.call.c_str(),
                 formatVkResult(row.result.result).c_str());
}

void appendSumSummary(std::string& output, const BenchRow& deviceLocal, const BenchRow& imported,
                      const BenchRow& hostVisible) {
    const BenchRow* rows[] = {&deviceLocal, &imported, &hostVisible};
    for (const BenchRow* row : rows) {
        if (row->result.state == CaseState::Failed && row->result.call == "sum check") {
            appendFormat(output, "speed sums: failed (sum check, %s)\n", formatVkResult(row->result.result).c_str());
            return;
        }
    }
    for (const BenchRow* row : rows) {
        if (!row->result.ok()) {
            output += "speed sums: not checked\n";
            return;
        }
    }
    output += "speed sums: ok\n";
}

CaseResult uploadToDeviceLocal(GpuContext& context, GpuBuffer& target, const uint32_t* words) {
    GpuBuffer staging(context);
    CaseResult result =
        staging.createPlain(kBenchBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
    if (!result.ok()) return result;
    void* mapped = nullptr;
    VkCallResult checked =
        vkCheck(context.api->mapMemory(context.device, staging.memory(), 0, kBenchBytes, 0, &mapped), "vkMapMemory");
    if (!checked.ok()) return CaseResult::failed(checked.call, checked.result);
    std::memcpy(mapped, words, static_cast<size_t>(kBenchBytes));
    context.api->unmapMemory(context.device, staging.memory());

    checked = context.beginCommand();
    if (!checked.ok()) return CaseResult::failed(checked.call, checked.result);
    VkBufferCopy region{};
    region.srcOffset = 0;
    region.dstOffset = 0;
    region.size = kBenchBytes;
    context.api->cmdCopyBuffer(context.commandBuffer, staging.handle(), target.handle(), 1, &region);
    VkBufferMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.buffer = target.handle();
    barrier.offset = 0;
    barrier.size = VK_WHOLE_SIZE;
    context.api->cmdPipelineBarrier(context.commandBuffer, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 1, &barrier, 0, nullptr);
    checked = context.submitAndWait();
    if (!checked.ok()) return CaseResult::failed(checked.call, checked.result);
    return CaseResult::okResult();
}

BenchRow runDeviceLocalRow(GpuContext& context, VkBuffer partials, void* partialsHost, const BenchPattern& pattern) {
    BenchRow row;
    GpuBuffer local(context);
    row.result = local.createPlain(kBenchBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
    if (!row.result.ok()) return row;
    row.result = uploadToDeviceLocal(context, local, pattern.words.data());
    if (!row.result.ok()) return row;
    row.result = measureBothPatterns(context, local.handle(), partials, partialsHost, pattern, row);
    return row;
}

BenchRow runHostVisibleRow(GpuContext& context, VkBuffer partials, void* partialsHost, const BenchPattern& pattern) {
    BenchRow row;
    GpuBuffer visible(context);
    row.result = visible.createPlain(kBenchBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0,
                                     VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (!row.result.ok()) return row;
    row.memoryTypeIndex = visible.memoryTypeIndex();
    row.memoryFlags = visible.memoryFlags();
    void* mapped = nullptr;
    VkCallResult checked =
        vkCheck(context.api->mapMemory(context.device, visible.memory(), 0, kBenchBytes, 0, &mapped), "vkMapMemory");
    if (!checked.ok()) {
        row.result = CaseResult::failed(checked.call, checked.result);
        return row;
    }
    std::memcpy(mapped, pattern.words.data(), static_cast<size_t>(kBenchBytes));
    context.api->unmapMemory(context.device, visible.memory());
    row.result = measureBothPatterns(context, visible.handle(), partials, partialsHost, pattern, row);
    return row;
}

void runImportedRow(GpuContext& context, VkBuffer partials, void* partialsHost, const BenchPattern& pattern,
                    BenchRow& row, double& importMs, double& freeMs) {
    if (!context.hasHostImport) {
        row.result = CaseResult::skipped("VK_EXT_external_memory_host not present");
        return;
    }
    const VkDeviceSize alignment = context.minImportAlignment == 0 ? 1 : context.minImportAlignment;
    if ((kBenchBytes % alignment) != 0) {
        row.result = CaseResult::skipped("minImportedHostPointerAlignment does not divide 64 MB");
        return;
    }
    HostMemory host;
    if (!host.reserve(static_cast<size_t>(kBenchBytes), true) || !host.commitAll()) {
        row.result = CaseResult::skipped("VirtualAlloc failed");
        return;
    }
    std::memcpy(host.data(), pattern.words.data(), static_cast<size_t>(kBenchBytes));
    GpuBuffer imported(context);
    row.result = imported.createImported(host.data(), kBenchBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &importMs);
    if (row.result.ok()) {
        row.result = measureBothPatterns(context, imported.handle(), partials, partialsHost, pattern, row);
    }
    imported.destroyBuffer();
    const VkDeviceMemory memory = imported.takeMemory();
    if (memory != VK_NULL_HANDLE) {
        const double start = nowSeconds();
        context.api->freeMemory(context.device, memory, nullptr);
        freeMs = (nowSeconds() - start) * 1000.0;
    }
}

} // namespace

void runBenchmarks(GpuContext& context, std::string& output) {
    const CaseResult timeCheck = checkTimestampSupport(context);
    if (!timeCheck.ok()) {
        appendFormat(output, "speed: skipped (%s)\n", timeCheck.reason.c_str());
        return;
    }

    const BenchPattern pattern = makeBenchPattern();
    const uint32_t partialCount = workgroupCount(static_cast<uint32_t>(kBenchBytes / sizeof(uint32_t)));
    const VkDeviceSize partialBytes = static_cast<VkDeviceSize>(partialCount) * sizeof(uint32_t);
    GpuBuffer partials(context);
    CaseResult partialResult =
        partials.createPlain(partialBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
    if (!partialResult.ok()) {
        if (partialResult.state == CaseState::Skipped) {
            appendFormat(output, "speed: skipped (%s)\n", partialResult.reason.c_str());
        } else {
            appendFormat(output, "speed: failed (%s, %s)\n", partialResult.call.c_str(),
                         formatVkResult(partialResult.result).c_str());
        }
        return;
    }
    void* partialsHost = nullptr;
    VkCallResult checked = vkCheck(
        context.api->mapMemory(context.device, partials.memory(), 0, partialBytes, 0, &partialsHost), "vkMapMemory");
    if (!checked.ok()) {
        appendFormat(output, "speed: failed (%s, %s)\n", checked.call, formatVkResult(checked.result).c_str());
        return;
    }

    appendFormat(output, "speed (median of %u runs, timestamp queries, GB/s):\n", kBenchRuns);
    appendFormat(output, "%-15s %9s  %9s\n", "memory", "linear", "stride16/128");

    const BenchRow deviceLocal = runDeviceLocalRow(context, partials.handle(), partialsHost, pattern);
    appendRow(output, "device-local", deviceLocal);

    BenchRow importedRow;
    double importMs = 0.0;
    double freeMs = 0.0;
    runImportedRow(context, partials.handle(), partialsHost, pattern, importedRow, importMs, freeMs);
    appendRow(output, "imported", importedRow);

    const BenchRow hostVisible = runHostVisibleRow(context, partials.handle(), partialsHost, pattern);
    appendRow(output, "host-visible", hostVisible);
    if (hostVisible.result.ok()) {
        appendFormat(output, "host-visible memory type: %u (%s)\n", hostVisible.memoryTypeIndex,
                     memoryPropertyNames(hostVisible.memoryFlags).c_str());
    }

    if (importedRow.result.ok()) {
        appendFormat(output, "cpu time one import: %.3f ms, one free: %.3f ms (64 MiB)\n", importMs, freeMs);
    } else if (importedRow.result.state == CaseState::Skipped) {
        appendFormat(output, "cpu time one import and one free: skipped (%s)\n", importedRow.result.reason.c_str());
    } else {
        appendFormat(output, "cpu time one import and one free: failed (%s, %s)\n", importedRow.result.call.c_str(),
                     formatVkResult(importedRow.result.result).c_str());
    }
    appendSumSummary(output, deviceLocal, importedRow, hostVisible);
    context.api->unmapMemory(context.device, partials.memory());
}
