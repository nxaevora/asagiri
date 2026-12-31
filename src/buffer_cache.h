// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#pragma once

#include "guest_memory.h"
#include "profile.h"
#include "range_table.h"
#include "staging_ring.h"

#include <atomic>
#include <condition_variable>
#include <map>
#include <memory>
#include <thread>
#include <vector>

namespace asagiri_res {

struct DeviceBuffer {
    uint64_t pinned_serial = 0;
    VkDevice device{};
    const VulkanLoader* vk = nullptr;
    DeviceMemoryAllocator* allocator = nullptr;
    VkBuffer buffer{};
    MemorySlice memory;
    uint64_t start = 0, end = 0;

    ~DeviceBuffer();
};

using Buffer = std::shared_ptr<DeviceBuffer>;

struct Span {
    uint64_t address = 0;
    uint64_t size = 0;
    bool valid() const { return address && size && size <= UINT64_MAX - address; }
};

// Linear probing with backward-shift deletion. Page addresses are always aligned.
class PageSet {
public:
    bool contains(uint64_t page) const;
    void insert(uint64_t page);
    void erase(uint64_t page);
    void clear() noexcept;
    bool erase_and_check(uint64_t page);
    bool erase_range_and_check(uint64_t lo, uint64_t hi);
    void erase_range(uint64_t lo, uint64_t hi);

private:
    friend struct BufferCacheTest;
    struct Slot {
        uint64_t page = 0;
        uint32_t epoch = 0;
    };
    std::vector<Slot> slots_;
    uint32_t epoch_ = 1;
    size_t count_ = 0;
    size_t home(uint64_t page) const;
    size_t find(uint64_t page) const;
};

class PageDigestTable {
public:
    bool is_clean(uint64_t page) const;
    const asagiri_mem::Digest128* find(uint64_t page, bool* clean = nullptr) const;
    void insert_or_assign(uint64_t page, asagiri_mem::Digest128 digest, bool clean = false);
    void mark_clean(uint64_t page);
    void mark_dirty_range(uint64_t lo, uint64_t hi);
    void erase_range(uint64_t lo, uint64_t hi);

private:
    struct Slot {
        uint64_t page = UINT64_MAX;
        asagiri_mem::Digest128 digest;
    };
    static_assert(sizeof(Slot) == 24);
    std::vector<Slot> slots_;
    size_t count_ = 0;
    size_t locate(uint64_t page) const;
    void erase(size_t hole);
};

struct PendingDigest {
    uint64_t page, token, serial;
    asagiri_mem::Digest128 digest;
};

// Submission preparation needs byte coverage, not device allocation lifetimes.
class OwnedSpans {
public:
    struct Interval { uint64_t start, end; };
    bool erase_range(uint64_t address, uint64_t size);
    void clear() noexcept { entries_.clear(); }
    void copy_gpu_written(const RangeTable& table);
    bool contains_entire(uint64_t address, uint64_t size) const;
    bool overlaps_gpu_written(uint64_t address, uint64_t size) const;
    void mark_gpu_written(uint64_t address, uint64_t size);
    const std::vector<Interval>& entries() const { return entries_; }
    bool empty() const { return entries_.empty(); }
private:
    std::vector<Interval> entries_;
};

struct BufferPlan {
    struct StagedSpanSlot {
        uint64_t address = 0;
        uint64_t size = 0;
        size_t writes = 0;
        uint32_t epoch = 0;
    };
    static constexpr size_t kStagedSpanSets = 1024;
    StagedSpanSlot staged_spans[kStagedSpanSets][2]{};
    uint8_t staged_spans_rr[kStagedSpanSets]{};
    uint32_t staged_spans_epoch = 1;

    struct Upload {
        uint64_t address;
        StagingSlice source;
    };
    struct DeferredRun {
        uint64_t gva;
        const uint8_t* host;
        uint32_t page_count;
    };
    struct HashPageWork {
        uint64_t gva;
        const uint8_t* host;
        asagiri_mem::Digest128 previous{}, computed{};
        bool known = false, changed = false;
    };
    Profile* profile = nullptr;
    uint64_t prof_buffer_stage_ticks = 0, prof_hash_wait_ticks = 0;
    std::vector<uint64_t> erased_pages;
    std::vector<uint64_t> reverified_pages;
    uint64_t serial = 0;
    uint64_t sync_token = 0;
    OwnedSpans owned;
    OwnedSpans staged_subpages;
    std::vector<OwnedSpans::Interval> requests;
    uint64_t last_req_start = 0, last_req_end = 0;
    std::vector<std::pair<uint64_t, asagiri_mem::Digest128>> digests;
    PageSet written_pages;
    PageSet staged_pages;
    std::vector<Upload> uploads;
    std::vector<DeferredRun> deferred_runs;
    std::vector<HashPageWork> hash_work;
    std::vector<Upload> deferred_uploads;
    bool has_fallback = false, has_large_write = false;
    uint64_t hash_bytes = 0, upload_bytes = 0, clean_skip_bytes = 0, clean_fast_bytes = 0, span_hits = 0;
    struct Write {
        Span span;
        uint8_t inline_len = 0;
        bool inline_immediate = false;
        std::array<uint8_t, kRangeInlineMaxBytes> inline_data{};
    };
    std::vector<Write> writes;
    std::vector<Buffer> pins;
    std::vector<Buffer> original;
    bool migrated = false;

    void reset() noexcept {
        profile = nullptr;
        prof_buffer_stage_ticks = prof_hash_wait_ticks = 0;
        if (++staged_spans_epoch == 0) {
            for (auto& set : staged_spans) { set[0].epoch = set[1].epoch = 0; }
            staged_spans_epoch = 1;
        }
        erased_pages.clear();
        reverified_pages.clear();
        serial = sync_token = last_req_start = last_req_end = 0;
        hash_bytes = upload_bytes = clean_skip_bytes = clean_fast_bytes = span_hits = 0;
        has_fallback = has_large_write = migrated = false;
        owned.clear();
        staged_subpages.clear();
        requests.clear();
        digests.clear();
        written_pages.clear();
        staged_pages.clear();
        uploads.clear();
        deferred_runs.clear();
        hash_work.clear();
        deferred_uploads.clear();
        writes.clear();
        pins.clear();
        original.clear();
    }

    void pin(const Buffer& buffer) {
        if (serial && buffer->pinned_serial == serial) { return; }
        pins.push_back(buffer);
        buffer->pinned_serial = serial;
    }
    bool request(Span span, std::string& error);
    bool write(Span span, std::string& error);
    bool write_inline(Span span, const void* bytes, std::string& error, bool immediate = false);
};

void memory_barrier(const VulkanLoader& vk, VkCommandBuffer cb);

// Submission snapshots own upload pages, old regions used for migration and every active device binding.
class BufferCache {
public:
    ~BufferCache();
    void init(VkDevice device, const VulkanLoader* vk, DeviceMemoryAllocator* allocator, StagingRing* staging);
    bool stage(BufferPlan& plan, Span span, const char* role, const asagiri_callbacks& callbacks, void* user,
               std::string& error);
    bool finalize_stage(BufferPlan& plan, std::string& error);
    void warn_unmapped(Span span, const char* role, const asagiri_callbacks& callbacks, void* user);
    void invalidate(uint64_t address, uint64_t size);
    void set_trust_write_notify(bool on) noexcept;
    void begin_prepare();
    void end_prepare() noexcept;
    void erase_digests(uint64_t address, uint64_t size);
    void seed_digests(std::span<const PendingDigest> pages, const RangeTable& live);
    void commit(const BufferPlan& plan);

    // Only the recorder changes the region map. Resolve all requests before emitting the first draw.
    bool upload(BufferPlan& plan, VkCommandBuffer cb, std::string& error);
    void finish(BufferPlan& plan, bool submitted);
    Buffer resolve(Span span) const;
    // The recording batch already pins the backing region.
    const DeviceBuffer* resolve_raw(Span span) const;
    Buffer scratch(BufferPlan& plan, VkDeviceSize bytes, std::string& error);

private:
    VkDevice device_{};
    const VulkanLoader* vk_ = nullptr;
    DeviceMemoryAllocator* allocator_ = nullptr;
    StagingRing* staging_ = nullptr;
    bool warned_unmapped_ = false; // Submission thread only, one cache per instance.
    std::vector<uint8_t> stage_scratch_;
    std::mutex digest_mutex_;
    bool trust_write_notify_ = false;
    bool trust_write_notify_cached_ = false; // Only the submission thread reads this snapshot.
    bool in_prepare_ = false, in_prepare_clear_all_ = false;
    std::vector<OwnedSpans::Interval> in_prepare_invalidated_;
    static constexpr size_t kMaxPrepareInvalidations = 4096;
    void record_prepare_invalidation_locked(uint64_t address, uint64_t end) noexcept;
    void reset_prepare_locked(bool active) noexcept;
    PageDigestTable digests_;

    // Only the submission thread publishes work. All workers finish before the batch leaves prepare.
    friend struct BufferCacheTest;
    unsigned max_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex hash_mutex_;
    std::condition_variable hash_ready_, hash_done_;
    std::span<BufferPlan::HashPageWork> hash_pages_;
    std::atomic<size_t> next_index_{};
    uint64_t generation_ = 0;
    size_t remaining_ = 0;
    bool stopping_ = false;
    void hash_worker();
    void hash_chunks();
    void hash_pages(std::span<BufferPlan::HashPageWork> work);

    // Recorder only. Keep the last region index valid across vector reallocations.
    struct PendingCopy {
        VkBuffer src, dst;
        VkBufferCopy copy;
    };
    std::vector<Buffer> regions_;
    mutable size_t last_resolved_ = SIZE_MAX;
    std::vector<PendingCopy> pending_;
    std::vector<VkBufferCopy> upload_regions_;
    std::vector<Span> destinations_;

    void flush_uploads(VkCommandBuffer cb);
    Buffer create(uint64_t start, uint64_t end, std::string& error);
};

} // namespace asagiri_res
