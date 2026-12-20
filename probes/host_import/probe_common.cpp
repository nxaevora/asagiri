// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "probe_common.h"

#include <algorithm>
#include <cstdio>

VkCallResult vkCheck(VkResult result, const char* call) {
    if (result == VK_SUCCESS) { return VkCallResult{}; }
    return VkCallResult{call, result};
}

std::string formatVkResult(VkResult result) {
    switch (result) {
        case VK_SUCCESS: return "VK_SUCCESS";
        case VK_NOT_READY: return "VK_NOT_READY";
        case VK_TIMEOUT: return "VK_TIMEOUT";
        case VK_EVENT_SET: return "VK_EVENT_SET";
        case VK_EVENT_RESET: return "VK_EVENT_RESET";
        case VK_INCOMPLETE: return "VK_INCOMPLETE";
        case VK_ERROR_OUT_OF_HOST_MEMORY: return "VK_ERROR_OUT_OF_HOST_MEMORY";
        case VK_ERROR_OUT_OF_DEVICE_MEMORY: return "VK_ERROR_OUT_OF_DEVICE_MEMORY";
        case VK_ERROR_INITIALIZATION_FAILED: return "VK_ERROR_INITIALIZATION_FAILED";
        case VK_ERROR_DEVICE_LOST: return "VK_ERROR_DEVICE_LOST";
        case VK_ERROR_MEMORY_MAP_FAILED: return "VK_ERROR_MEMORY_MAP_FAILED";
        case VK_ERROR_LAYER_NOT_PRESENT: return "VK_ERROR_LAYER_NOT_PRESENT";
        case VK_ERROR_EXTENSION_NOT_PRESENT: return "VK_ERROR_EXTENSION_NOT_PRESENT";
        case VK_ERROR_FEATURE_NOT_PRESENT: return "VK_ERROR_FEATURE_NOT_PRESENT";
        case VK_ERROR_INCOMPATIBLE_DRIVER: return "VK_ERROR_INCOMPATIBLE_DRIVER";
        case VK_ERROR_TOO_MANY_OBJECTS: return "VK_ERROR_TOO_MANY_OBJECTS";
        case VK_ERROR_FORMAT_NOT_SUPPORTED: return "VK_ERROR_FORMAT_NOT_SUPPORTED";
        case VK_ERROR_FRAGMENTED_POOL: return "VK_ERROR_FRAGMENTED_POOL";
        case VK_ERROR_UNKNOWN: return "VK_ERROR_UNKNOWN";
        case VK_ERROR_OUT_OF_POOL_MEMORY: return "VK_ERROR_OUT_OF_POOL_MEMORY";
        case VK_ERROR_INVALID_EXTERNAL_HANDLE: return "VK_ERROR_INVALID_EXTERNAL_HANDLE";
        case VK_ERROR_VALIDATION_FAILED_EXT: return "VK_ERROR_VALIDATION_FAILED_EXT";
        case VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS: return "VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS";
        default: break;
    }
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "VkResult(%d)", static_cast<int>(result));
    return buffer;
}

CaseResult CaseResult::okResult() { return CaseResult{}; }

CaseResult CaseResult::failed(const char* callName, VkResult vkResult) {
    CaseResult result;
    result.state = CaseState::Failed;
    result.call = callName;
    result.result = vkResult;
    return result;
}

CaseResult CaseResult::skipped(const char* why) {
    CaseResult result;
    result.state = CaseState::Skipped;
    result.reason = why;
    return result;
}

void printCaseResult(const char* name, const CaseResult& result) {
    if (result.state == CaseState::Ok) {
        std::printf("case %s: ok\n", name);
        return;
    }
    if (result.state == CaseState::Skipped) {
        std::printf("case %s: skipped (%s)\n", name, result.reason.c_str());
        return;
    }
    std::printf("case %s: failed (%s, %s)\n", name, result.call.c_str(), formatVkResult(result.result).c_str());
}

uint32_t patternWord(size_t index, uint32_t seed) { return (static_cast<uint32_t>(index) * kPatternMultiplier) ^ seed; }

void fillPattern(uint32_t* words, size_t wordCount, uint32_t seed) {
    for (size_t i = 0; i < wordCount; ++i) { words[i] = patternWord(i, seed); }
}

uint32_t sumLinear(const uint32_t* words, size_t wordCount) {
    uint32_t sum = 0;
    for (size_t i = 0; i < wordCount; ++i) { sum += words[i]; }
    return sum;
}

uint32_t sumStrided16(const uint32_t* words, VkDeviceSize byteSize, uint32_t strideBytes) {
    const VkDeviceSize strideWords = strideBytes / sizeof(uint32_t);
    const size_t count = static_cast<size_t>(byteSize / strideBytes);
    uint32_t sum = 0;
    for (size_t i = 0; i < count; ++i) {
        const size_t base = i * static_cast<size_t>(strideWords);
        sum += words[base] + words[base + 1] + words[base + 2] + words[base + 3];
    }
    return sum;
}

double nowSeconds() {
    LARGE_INTEGER counter;
    LARGE_INTEGER frequency;
    QueryPerformanceCounter(&counter);
    QueryPerformanceFrequency(&frequency);
    return static_cast<double>(counter.QuadPart) / static_cast<double>(frequency.QuadPart);
}
