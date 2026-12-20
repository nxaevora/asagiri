// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#pragma once

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif

#include <windows.h>
#include <vulkan/vulkan.h>

#include <cstddef>
#include <cstdint>
#include <string>

inline constexpr VkDeviceSize kKib = 1024;
inline constexpr VkDeviceSize kMib = 1024 * kKib;
inline constexpr VkDeviceSize kGib = 1024 * kMib;

inline constexpr VkDeviceSize kSmallBytes = 64 * kMib;
inline constexpr VkDeviceSize kLargeLimitBytes = 2 * kGib;
inline constexpr VkDeviceSize kPieceBytes = 256 * kMib;
inline constexpr uint32_t kPieceCount = 16;
inline constexpr VkDeviceSize kHoleBlockBytes = 2 * kMib;
inline constexpr uint32_t kHoleBlockCount = 8;
inline constexpr VkDeviceSize kHolesBytes = kHoleBlockBytes * kHoleBlockCount;
inline constexpr VkDeviceSize kLateWriteBytes = 64 * kMib;
inline constexpr VkDeviceSize kWatchBytes = 64 * kMib;
inline constexpr VkDeviceSize kBenchBytes = 64 * kMib;
inline constexpr VkDeviceSize kProbeBytes = 1 * kMib;
inline constexpr uint32_t kBenchRuns = 10;
inline constexpr uint32_t kRandomStrideBytes = 128;
inline constexpr uint32_t kCacheLineBytes = 64;
inline constexpr uint32_t kStridedElementBytes = 16;
static_assert(kRandomStrideBytes > kCacheLineBytes, "the random read stride must be larger than a cache line");

inline constexpr uint32_t kWorkgroupSize = 256;
inline constexpr uint32_t kItemsPerThread = 16;
inline constexpr uint32_t kUnitsPerWorkgroup = kWorkgroupSize * kItemsPerThread;
inline constexpr uint32_t kPushConstantSize = 16;

inline constexpr uint32_t kSeedSmall = 0x13579BDFu;
inline constexpr uint32_t kSeedLarge = 0x2468ACE1u;
inline constexpr uint32_t kSeedLateFirst = 0x0F1E2D3Cu;
inline constexpr uint32_t kSeedLateSecond = 0x5A6B7C8Du;
inline constexpr uint32_t kSeedBench = 0x31415927u;
inline constexpr VkDeviceSize kPageBytes = 4096;

inline constexpr uint32_t kPatternMultiplier = 0x9E3779B1u;

struct VkCallResult {
    const char* call = nullptr;
    VkResult result = VK_SUCCESS;
    bool ok() const { return call == nullptr; }
};

VkCallResult vkCheck(VkResult result, const char* call);
std::string formatVkResult(VkResult result);

enum class CaseState { Ok, Failed, Skipped };

struct CaseResult {
    CaseState state = CaseState::Ok;
    std::string call;
    VkResult result = VK_SUCCESS;
    std::string reason;
    bool ok() const { return state == CaseState::Ok; }
    static CaseResult okResult();
    static CaseResult failed(const char* callName, VkResult vkResult);
    static CaseResult skipped(const char* why);
};

void printCaseResult(const char* name, const CaseResult& result);

uint32_t patternWord(size_t index, uint32_t seed);
void fillPattern(uint32_t* words, size_t wordCount, uint32_t seed);
uint32_t sumLinear(const uint32_t* words, size_t wordCount);
uint32_t sumStrided16(const uint32_t* words, VkDeviceSize byteSize, uint32_t strideBytes);
double nowSeconds();
