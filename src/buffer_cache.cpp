// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "buffer_cache.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace asagiri_res {
namespace {
constexpr uint64_t kRegionSize = 65536;
constexpr uint64_t kPage = asagiri_mem::kGuestPageBytes;
constexpr uint64_t kMask = kRegionSize - 1;
constexpr uint64_t kUploadBatch = 1024 * 1024;
}

DeviceBuffer::~DeviceBuffer() {
    if (buffer) { vk->destroyBuffer(device, buffer, nullptr); }
    if (memory.valid()) { allocator->free_device(memory); }
}

void memory_barrier(const VulkanLoader& vk, VkCommandBuffer cb) {
    VkMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT;
    vk.cmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1,
                          &barrier, 0, nullptr, 0, nullptr);
}

bool BufferPlan::request(Span span, std::string& error) {
    if (!span.valid() || span.address + span.size > UINT64_MAX - kMask) {
        error = "invalid device buffer span";
        return false;
    }
    uint64_t start = span.address & ~kMask;
    uint64_t end = (span.address + span.size + kMask) & ~kMask;
    auto it = requests.lower_bound(start);
    if (it != requests.begin() && std::prev(it)->second > start) { --it; }
    while (it != requests.end() && it->first < end) {
        start = std::min(start, it->first);
        end = std::max(end, it->second);
        it = requests.erase(it);
    }
    requests.emplace_hint(it, start, end);
    return true;
}

bool BufferPlan::write(Span span, std::string& error) {
    if (!request(span, error)) { return false; }
    owned.mark_gpu_written(span.address, span.size, sync_token, 0, 0, 0);
    writes.push_back(span);
    return true;
}

void BufferCache::init(VkDevice device, const VulkanLoader* vk, DeviceMemoryAllocator* allocator, StagingRing* staging) {
    device_ = device;
    vk_ = vk;
    allocator_ = allocator;
    staging_ = staging;
}

void BufferCache::warn_unmapped(Span span, const char* role, const asagiri_callbacks& callbacks, void* user) {
    if (warned_unmapped_ || !callbacks.log) { return; }
    warned_unmapped_ = true;
    char message[160];
    std::snprintf(message, sizeof(message), "zero-filled unmapped guest buffer address=0x%llx size=%llu role=%s",
                  static_cast<unsigned long long>(span.address), static_cast<unsigned long long>(span.size), role);
    callbacks.log(user, ASAGIRI_LOG_WARNING, message);
}

bool BufferCache::stage(BufferPlan& plan, Span span, const char* role, const asagiri_callbacks& callbacks, void* user,
                        std::string& error) {
    if (!plan.request(span, error)) { return false; }
    std::vector<RangeEntry> skip;
    plan.owned.query_gpu_written(span.address, span.size, skip);
    // A span with resident GPU writes is never entirely missing, even if every host read hits a hole.
    bool has_data = !skip.empty();
    uint64_t cursor = span.address;
    auto copy_until = [&](uint64_t end) {
        while (cursor < end) {
            const uint64_t length = std::min(end - cursor, kUploadBatch);
            std::vector<uint8_t> bytes(length);
            bool mapped;
            if (!asagiri_mem::copy_from_guest(callbacks, user, cursor, bytes.data(), length, &mapped)) {
                error = "invalid guest buffer read at " + std::to_string(cursor);
                return false;
            }
            has_data |= mapped;
            uint64_t run = 0;
            auto flush = [&](uint64_t limit) {
                if (limit <= run) { return true; }
                StagingSlice slice;
                if (!staging_->allocate(plan.serial, limit - run, 4, slice, error)) { return false; }
                std::memcpy(slice.mapped, bytes.data() + run, limit - run);
                plan.uploads.push_back({cursor + run, slice});
                return true;
            };
            for (uint64_t off = 0; off < length;) {
                const uint64_t addr = cursor + off;
                const uint64_t n = std::min(length - off, kPage - addr % kPage);
                // Only complete pages can establish validity of future subranges.
                if (n == kPage) {
                    const auto digest = asagiri_mem::hash_bytes_128(bytes.data() + off, n);
                    bool same = false;
                    if (auto p = plan.digests.find(addr); p != plan.digests.end()) {
                        same = p->second == digest;
                    } else {
                        std::lock_guard lock(digest_mutex_);
                        const auto it = digests_.find(addr);
                        same = it != digests_.end() && it->second == digest;
                    }
                    plan.digests[addr] = digest;
                    if (same) {
                        if (!flush(off)) { return false; }
                        run = off + n;
                    }
                } else {
                    plan.digests.erase(addr - addr % kPage);
                    invalidate(addr, n);
                }
                off += n;
            }
            if (!flush(length)) { return false; }
            cursor += length;
        }
        return true;
    };
    for (const auto& slice : skip) {
        if (!copy_until(slice.start)) { return false; }
        cursor = slice.end;
    }
    if (!copy_until(span.address + span.size)) { return false; }
    if (!has_data) { warn_unmapped(span, role, callbacks, user); }
    return true;
}

void BufferCache::invalidate(uint64_t address, uint64_t size) {
    std::lock_guard lock(digest_mutex_);
    const auto end = size > UINT64_MAX - address ? UINT64_MAX : address + size;
    digests_.erase(digests_.lower_bound(address - address % kPage), digests_.lower_bound(end));
}

void BufferCache::commit(const BufferPlan& plan) {
    {
        std::lock_guard lock(digest_mutex_);
        for (auto& [address, digest] : plan.digests) { digests_[address] = digest; }
    }
    for (auto span : plan.writes) { invalidate(span.address, span.size); }
}

Buffer BufferCache::create(uint64_t start, uint64_t end, std::string& error) {
    auto result = std::make_shared<DeviceBuffer>();
    result->device = device_;
    result->vk = vk_;
    result->allocator = allocator_;
    result->start = start;
    result->end = end;
    VkBufferCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.size = end - start;
    info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                 VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                 VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                 VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT;
    if (vk_->has_transform_feedback) {
        info.usage |= VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT |
                      VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_COUNTER_BUFFER_BIT_EXT;
    }
    if (vk_->createBuffer(device_, &info, nullptr, &result->buffer) != VK_SUCCESS) {
        error = "vkCreateBuffer failed";
        return {};
    }
    VkMemoryRequirements req{};
    vk_->getBufferMemoryRequirements(device_, result->buffer, &req);
    if (!allocator_->allocate_device(MemoryPoolKind::DeviceBuffer, req, result->memory, error)) { return {}; }
    const auto& mem = result->memory;
    if (vk_->bindBufferMemory(device_, result->buffer, mem.memory, mem.offset) != VK_SUCCESS) {
        error = "vkBindBufferMemory failed";
        return {};
    }
    return result;
}

Buffer BufferCache::scratch(BufferPlan& plan, VkDeviceSize bytes, std::string& error) {
    auto result = create(0, bytes, error);
    if (result) { plan.pins.push_back(result); }
    return result;
}

Buffer BufferCache::resolve(Span span) const {
    auto it = regions_.upper_bound(span.address);
    if (it == regions_.begin()) { return {}; }
    const auto& buffer = std::prev(it)->second;
    return span.valid() && buffer->end >= span.address + span.size ? buffer : Buffer{};
}

bool BufferCache::upload(BufferPlan& plan, VkCommandBuffer cb, std::string& error) {
    if (plan.requests.empty()) { return true; }
    memory_barrier(*vk_, cb);
    for (const auto& [first, last] : plan.requests) {
        if (auto existing = resolve({first, last - first})) {
            plan.pins.push_back(existing);
            continue;
        }
        uint64_t start = first, end = last;
        auto begin = regions_.lower_bound(start);
        if (begin != regions_.begin() && std::prev(begin)->second->end > start) { --begin; }
        auto stop = begin;
        while (stop != regions_.end() && stop->first < end) {
            start = std::min(start, stop->first);
            end = std::max(end, stop->second->end);
            ++stop;
        }
        if (!plan.migrated) { plan.original = regions_; plan.migrated = true; }
        auto buffer = create(start, end, error);
        if (!buffer) { return false; }
        for (auto it = begin; it != stop; ++it) {
            const auto& old = it->second;
            plan.pins.push_back(old);
            const VkBufferCopy copy{0, old->start - start, old->end - old->start};
            vk_->cmdCopyBuffer(cb, old->buffer, buffer->buffer, 1, &copy);
        }
        if (begin != stop) { memory_barrier(*vk_, cb); }
        regions_.erase(begin, stop);
        regions_.emplace(start, buffer);
        plan.pins.push_back(buffer);
    }
    for (const auto& upload : plan.uploads) {
        const auto dst = resolve({upload.address, upload.source.size});
        if (!dst) { error = "missing upload destination"; return false; }
        const VkBufferCopy copy{upload.source.offset, upload.address - dst->start, upload.source.size};
        vk_->cmdCopyBuffer(cb, upload.source.buffer, dst->buffer, 1, &copy);
        memory_barrier(*vk_, cb);
    }
    return true;
}

void BufferCache::finish(BufferPlan& plan, bool submitted) {
    if (plan.migrated && !submitted) { regions_.swap(plan.original); }
    plan.original.clear();
}

} // namespace asagiri_res
