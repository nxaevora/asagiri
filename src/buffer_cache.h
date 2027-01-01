// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#pragma once

#include "guest_memory.h"
#include "buffer_shadow.h"
#include "profile.h"
#include "range_table.h"
#include "staging_ring.h"
#include "stage_diag.h"

#include <optional>

#include <array>
#include <bit>
#include <condition_variable>
#include <map>
#include <memory>
#include <shared_mutex>
#include <thread>
#include <type_traits>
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

    std::atomic<uint64_t>* destroy_gen = nullptr;
    void evict() const {
        if (destroy_gen) { destroy_gen->fetch_add(1, std::memory_order_release); }
    }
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
    bool empty() const noexcept { return !count_; }
    bool contains(uint64_t page) const;
    bool insert(uint64_t page);
    void erase(uint64_t page);
    void clear() noexcept;
    bool erase_and_check(uint64_t page);
    bool erase_range_and_check(uint64_t lo, uint64_t hi);
    void erase_range(uint64_t lo, uint64_t hi);

private:
    friend struct BufferCacheTest;
    friend class SubpageDigestTable;
    struct Slot {
        uint64_t page = 0;
        uint32_t epoch = 0;
        uint32_t head = UINT32_MAX; // Optional index of the first digest for this page.
    };
    std::vector<Slot> slots_;
    uint32_t epoch_ = 1;
    size_t count_ = 0;
    size_t home(uint64_t page) const;
    size_t find(uint64_t page) const;
};

class PageDigestTable {
public:
    void prefetch(uint64_t page) const;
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

struct SubpageDigest {
    uint64_t address;
    uint32_t length;
    asagiri_mem::Digest128 digest;
};

// The exact-key table probes indices. Nodes keep stable indices across backward
// shifts, so an erase only walks chains on the pages touched by the write.
class SubpageDigestTable {
public:
    const asagiri_mem::Digest128* find(uint64_t address, uint32_t length) const;
    void erase_range(uint64_t lo, uint64_t hi) noexcept;
    void insert(const SubpageDigest& entry); // Caller erased every overlapping span.

private:
    friend struct BufferCacheTest;
    static constexpr uint32_t kMaxSubpageEntries = 16384, kNone = UINT32_MAX;
    struct Node {
        uint64_t address;
        uint32_t length, next;
        asagiri_mem::Digest128 digest;
    };
    std::vector<Node> nodes_;
    std::vector<uint32_t> slots_;
    PageSet subpage_pages_;
    uint32_t count_ = 0, free_ = kNone;
    size_t locate(uint64_t address, uint32_t length) const;
    void erase_slot(size_t hole) noexcept;
    void erase_page(PageSet::Slot& page, uint64_t lo, uint64_t hi) noexcept;
    void clear() noexcept;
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
    void clear() noexcept { entries_.clear(); last_hit_ = 0; }
    void copy_gpu_written(const RangeTable& table);
    const Interval* covering(uint64_t address, uint64_t size) const;
    bool contains_entire(uint64_t address, uint64_t size) const { return covering(address, size) != nullptr; }
    bool overlaps_gpu_written(uint64_t address, uint64_t size) const;
    bool mark_gpu_written(uint64_t address, uint64_t size);
    size_t shifted(size_t pos, uint64_t start, uint64_t end) const {
        const bool left = pos && entries_[pos - 1].end == start;
        const bool right = pos < entries_.size() && entries_[pos].start == end;
        if (left != right) { return 0; }
        return entries_.size() - pos - size_t(right);
    }
    void mark_gap(size_t pos, uint64_t start, uint64_t end);
    const std::vector<Interval>& entries() const { return entries_; }
    bool empty() const { return entries_.empty(); }
private:
    friend struct BufferCacheTest;
    mutable size_t last_hit_ = 0;
    std::vector<Interval> entries_;
};

// Whole pages only. Adjacent staged ranges can coalesce across device
// regions, so coverage alone does not guarantee a single backing buffer.
class PageRunSet {
    static constexpr uint64_t kPage = asagiri_mem::kGuestPageBytes;
    OwnedSpans spans_;
public:
    static constexpr uint64_t page_end(uint64_t end) noexcept {
        return end > UINT64_MAX - (kPage - 1) ? UINT64_MAX : (end + (kPage - 1)) & ~(kPage - 1);
    }
    bool empty() const noexcept { return spans_.empty(); }
    void clear() noexcept { spans_.clear(); }
    bool contains(uint64_t page) const { return spans_.contains_entire(page, kPage); }
    bool insert(uint64_t page) { return spans_.mark_gpu_written(page, kPage); }
    bool erase_and_check(uint64_t page) { return spans_.erase_range(page, kPage); }
    bool erase_range_and_check(uint64_t lo, uint64_t hi) {
        if (hi <= lo) { return false; }
        lo &= ~(kPage - 1);
        return spans_.erase_range(lo, page_end(hi) - lo);
    }
    bool contains_range(uint64_t lo, uint64_t hi) const {
        return hi > lo && spans_.contains_entire(lo, hi - lo);
    }
    uint64_t next_start_after(uint64_t address) const;

    // A monotone walk needs one search. Retain an index across insertions
    // since an insertion can move or coalesce either neighbor.
    size_t locate(uint64_t page) const;
    uint64_t run_end(size_t& pos, uint64_t page) const {
        const auto& runs = spans_.entries();
        while (pos < runs.size() && runs[pos].end <= page) { ++pos; }
        return pos < runs.size() && runs[pos].start <= page ? runs[pos].end : 0;
    }
    uint64_t next_start(size_t pos) const {
        const auto& runs = spans_.entries();
        return pos < runs.size() ? runs[pos].start : UINT64_MAX;
    }
    size_t shifted(size_t pos, uint64_t start, uint64_t end) const {
        return spans_.shifted(pos, start, end);
    }
    void insert_gap(size_t& pos, uint64_t address, uint64_t length) {
        const bool left = pos && spans_.entries()[pos - 1].end == address;
        spans_.mark_gap(pos, address, address + length);
        if (left) { --pos; }
    }
};

inline constexpr uint32_t kPaddedSlotBytes = 65536, kPaddedSlotsPerSlab = 1024;
inline constexpr uint32_t kMaxPaddedSlabs = 2, kMaxPaddedSlots = kPaddedSlotsPerSlab * kMaxPaddedSlabs;

struct PaddedSlot {
    uint64_t address = 0;
    uint32_t size = 0, epoch = 0;
    uint64_t staged_serial = 0;
    asagiri_mem::Digest128 committed_digest{};
    uint32_t committed_size = 0;
    bool committed_valid = false;
};

// A worker borrows only the sealed array, never the growing directory.
// Recycle arrays after draining, replacing each item before publication.
template<class T>
class DeferredChecks {
public:
    static constexpr size_t kCap = 64;
    size_t size() const { return size_; }
    bool empty() const { return !size_; }
    void clear() noexcept { size_ = 0; }
    T& operator[](size_t i) { return (*chunks_[i / kCap])[i % kCap]; }
    T* append(T item) {
        if (size_ == chunks_.size() * kCap) { chunks_.push_back(std::make_unique<Chunk>()); }
        auto& chunk = *chunks_[size_ / kCap];
        chunk[size_++ % kCap] = item;
        return size_ % kCap == 0 ? chunk.data() : nullptr;
    }
private:
    using Chunk = std::array<T, kCap>;
    std::vector<std::unique_ptr<Chunk>> chunks_;
    size_t size_ = 0;
};

struct BufferPlan {
    static constexpr uint64_t kRegionBytes = 65536;
    struct PaddedUpload {
        uint32_t slot_id;
        StagingSlice source;
        uint32_t valid_size;
    };
    struct PaddedCommit {
        uint32_t slot_id;
        asagiri_mem::Digest128 digest;
        uint32_t size;
    };
    struct PaddedRollback {
        uint32_t slot_id, prev_clock;
        PaddedSlot previous;
        bool was_new_slot;
    };
    struct DeferredPaddedCheck {
        uint32_t slot_id;
        uint64_t address;
        const uint8_t* host;
        uint32_t size;
        bool needs_copy_guest;
        asagiri_mem::Digest128 computed{};
        bool changed = false;
    };
    DeferredChecks<DeferredPaddedCheck> deferred_padded;
    std::vector<PaddedUpload> padded_uploads;
    std::vector<PaddedCommit> padded_commits;
    std::vector<PaddedRollback> padded_rollbacks;
    bool uses_padded_ubo = false;
    uint64_t padded_upload_bytes = 0;
    uint32_t padded_slots = 0;

    // A collision only forces an ownership recheck. Epoch zero means
    // untouched since reset or the last generation wrap.
    struct WriteStamp {
        uint32_t page, large;
        bool operator==(const WriteStamp&) const = default;
    };
    uint32_t page_write_epoch_[1024]{};
    uint32_t write_stamp_gen_ = 0, large_write_gen_ = 0;
    void stamp_write(Span span);
    WriteStamp stamp(uint64_t address) const {
        return {page_write_epoch_[(address >> 16) & 1023], large_write_gen_};
    }
    bool unchanged(Span span, WriteStamp snapshot) const {
        return (span.address >> 16) == ((span.address + span.size - 1) >> 16) && stamp(span.address) == snapshot;
    }

    struct StagedBinding {
        Span span;
        uint64_t serial = 0;
        size_t write_rev = 0;
        WriteStamp stamp{};
    };
    struct StagedPageCacheEntry {
        uint32_t writes = 0;
        uint64_t page = UINT64_MAX;
        size_t write_rev = 0;
        WriteStamp stamp{};
    };
    static constexpr size_t kLastStagedPages = 64;
    std::array<StagedPageCacheEntry, kLastStagedPages> last_staged_page{};

    struct StagedSpanSlot {
        uint64_t address = 0;
        uint64_t size = 0;
        uint32_t writes = 0;
        uint32_t epoch = 0;
        size_t write_rev = 0;
        WriteStamp stamp{};
    };
    static constexpr size_t kStagedSpanSets = 2048;
    static size_t span_index(Span span) {
        const auto hash = (span.address * 0x9e3779b185ebca87ull) ^ (span.size * 0xbf58476d1ce4e5b9ull);
        return hash >> (64 - std::countr_zero(kStagedSpanSets));
    }
    StagedPageCacheEntry& page_slot(uint64_t page) {
        return last_staged_page[(page ^ (page >> 6)) & (kLastStagedPages - 1)];
    }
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
    struct DeferredSubpage {
        uint64_t address;
        const uint8_t* host;
        uint32_t length;
        bool reusable, check_cache;
        asagiri_mem::Digest128 computed{};
        bool hit = false, was_present = false;
        uint64_t compared_gen = 0;
    };
    struct HashPageWork {
        uint64_t gva;
        const uint8_t* host;
        asagiri_mem::Digest128 computed{};
        bool changed = false, was_present = false;
    };
    struct HashChunk {
        static constexpr size_t kCap = 128;
        std::array<HashPageWork, kCap> pages;
        uint64_t dirty_lo = 0, dirty_hi = 0;
        uint32_t count = 0;
    };
    std::optional<StageDiag> diag;
    Profile* profile = nullptr;
    uint64_t prof_buffer_stage_ticks = 0, prof_hash_wait_ticks = 0, prof_subpage_uploads = 0;
    uint64_t prof_buf_find_ticks = 0, prof_buf_subpage_ticks = 0, prof_buf_defer_ticks = 0;
    uint64_t prof_fin_pad_hash_ticks = 0, prof_fin_pad_copy_ticks = 0, prof_fin_subpage_ticks = 0;
    uint64_t prof_fin_lookup_ticks = 0, prof_fin_page_copy_ticks = 0, prof_fin_subpage_copy_ticks = 0;
    uint64_t prof_fin_drain_work_ticks = 0, prof_fin_drain_wait_ticks = 0, prof_fin_lookup_copy_ticks = 0;
    uint64_t prof_padded_unaligned = 0, prof_padded_short = 0;
    uint64_t prof_digest_absent = 0, prof_digest_changed = 0, prof_digest_forced = 0;
    std::vector<uint64_t> erased_pages;
    std::vector<uint64_t> reverified_pages;
    uint64_t serial = 0;
    uint64_t sync_token = 0;
    OwnedSpans owned;
    // Only newly covered bytes can invalidate a previous ownership check.
    OwnedSpans batch_writes;
    uint32_t batch_writes_rev = 0;
    OwnedSpans staged_subpages;
    std::vector<OwnedSpans::Interval> requests;
    uint64_t last_req_start = 0, last_req_end = 0;
    std::vector<std::pair<uint64_t, asagiri_mem::Digest128>> digests;
    std::vector<SubpageDigest> subpage_digests;
    PageSet written_pages, restaged_pages;
    uint64_t written_pages_min = UINT64_MAX, written_pages_max = 0;
    PageRunSet staged_pages;
    std::unique_ptr<BufferShadow> shadow;
    DeferredChecks<DeferredSubpage> deferred_subpages;
    std::vector<Upload> uploads;
    std::vector<DeferredRun> deferred_runs;
    std::vector<std::unique_ptr<HashChunk>> hash_chunks;
    size_t hash_chunk_count = 0, hash_page_total = 0;
    std::vector<Upload> deferred_uploads;
    bool has_fallback = false, has_large_write = false, defer_subpages = false, stage_fast = false;
    uint64_t hash_bytes = 0, upload_bytes = 0, clean_skip_bytes = 0, clean_fast_bytes = 0, span_hits = 0;
    struct Write {
        Span span;
        uint8_t inline_len = 0;
        bool inline_immediate = false;
        std::array<uint8_t, kRangeInlineMaxBytes> inline_data{};
    };
    std::vector<Write> writes;
    // Compare byte extents without dividing by sizeof(Write) on each probe.
    bool same_revision(size_t revision) const {
        if (writes.empty()) { return revision == 0; }
        if (revision > SIZE_MAX / sizeof(Write)) { return false; }
        const auto end = reinterpret_cast<uintptr_t>(std::to_address(writes.end()));
        return end - reinterpret_cast<uintptr_t>(writes.data()) == revision * sizeof(Write);
    }
    std::vector<Buffer> pins;
    std::vector<Buffer> original;
    bool migrated = false;

    void reset() noexcept {
        if (shadow) { *shadow = {}; }
        diag.reset();
        stage_fast = false;
        profile = nullptr;
        deferred_padded.clear();
        padded_uploads.clear();
        padded_commits.clear();
        padded_rollbacks.clear();
        uses_padded_ubo = false;
        padded_upload_bytes = padded_slots = 0;
        prof_buffer_stage_ticks = prof_hash_wait_ticks = prof_subpage_uploads = 0;
        prof_buf_find_ticks = prof_buf_subpage_ticks = prof_buf_defer_ticks = 0;
        prof_fin_pad_hash_ticks = prof_fin_pad_copy_ticks = prof_fin_subpage_ticks = 0;
        prof_fin_lookup_ticks = prof_fin_page_copy_ticks = prof_fin_subpage_copy_ticks = 0;
        prof_fin_drain_work_ticks = prof_fin_drain_wait_ticks = prof_fin_lookup_copy_ticks = 0;
        prof_padded_unaligned = prof_padded_short = 0;
        prof_digest_absent = prof_digest_changed = prof_digest_forced = 0;
        last_staged_page.fill({});
        if (write_stamp_gen_) { std::fill_n(page_write_epoch_, 1024, 0u); }
        write_stamp_gen_ = large_write_gen_ = 0;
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
        batch_writes.clear();
        batch_writes_rev = 0;
        staged_subpages.clear();
        requests.clear();
        digests.clear();
        subpage_digests.clear();
        restaged_pages.clear();
        written_pages.clear();
        written_pages_min = UINT64_MAX;
        written_pages_max = 0;
        defer_subpages = false;
        deferred_subpages.clear();
        staged_pages.clear();
        uploads.clear();
        deferred_runs.clear();
        for (size_t i = 0; i < hash_chunk_count; ++i) { hash_chunks[i]->count = 0; }
        hash_chunk_count = hash_page_total = 0;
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
    bool mark_written_page(uint64_t page) {
        if (!written_pages.insert(page)) { return false; }
        written_pages_min = std::min(written_pages_min, page);
        written_pages_max = std::max(written_pages_max, page + asagiri_mem::kGuestPageBytes);
        return true;
    }
    bool request(Span span, std::string& error);
    bool write(Span span, std::string& error);
    bool write_inline(Span span, const void* bytes, std::string& error, bool immediate = false);
};

// Consumed immediately by the same submitter, before any callback or edit.
struct StageMiss {
    static constexpr uint16_t unchecked = UINT16_MAX;
    static constexpr uint16_t hit = UINT16_MAX - 1;
    static_assert(BufferPlan::kStagedSpanSets <= hit);
    uint16_t set = unchecked;
    uint16_t stale = 2;
};

// Revalidate only if a write could have touched the cached region.
// stage() supplies its own inclusive timer around the probe and any fallback.
template<bool Diagnose, bool Checked>
[[gnu::always_inline]] inline bool stage_lookup(BufferPlan& plan, Span span, StageMiss* miss) {
    if constexpr (Diagnose) { ++plan.diag->attempts; }
    if (plan.has_large_write || !span.valid() ||
        span.address + span.size > UINT64_MAX - (BufferPlan::kRegionBytes - 1)) {
        if constexpr (Diagnose) {
            ++plan.diag->fallback;
            ++(plan.has_large_write ? plan.diag->large_write : plan.diag->invalid);
        }
        return false;
    }
    constexpr auto page_bytes = asagiri_mem::kGuestPageBytes;
    const auto page = span.address / page_bytes;
    if (page == (span.address + span.size - 1) / page_bytes) {
        const auto& cached = plan.page_slot(page);
        if constexpr (Diagnose) { ++plan.diag->single_page; }
        if (cached.page == page && cached.stamp == plan.stamp(span.address)) {
            if constexpr (Diagnose) { ++plan.diag->page_hit; }
            if constexpr (!Checked) { if (plan.profile) { ++plan.span_hits; } }
            return true;
        }
        if constexpr (Diagnose) {
            if (cached.page == page) { ++plan.diag->stamp_mismatch; }
            else if (cached.page != UINT64_MAX) { ++plan.diag->page_conflict; }
        }
    }
    const auto index = BufferPlan::span_index(span);
    if constexpr (Checked) { miss->set = static_cast<uint16_t>(index); }
    const auto& ways = plan.staged_spans[index];
    for (const auto& way : ways) {
        if (way.epoch != plan.staged_spans_epoch || way.address != span.address || way.size != span.size) { continue; }
        if (Checked ? !plan.same_revision(way.write_rev) : way.write_rev != plan.writes.size()) {
            if constexpr (Diagnose) { ++plan.diag->rev_check; }
            if (!plan.unchanged(span, way.stamp)) {
                if constexpr (Checked) {
                    if (miss->stale == 2) { miss->stale = static_cast<uint16_t>(&way - ways); }
                }
                continue;
            }
            if constexpr (Diagnose) { ++plan.diag->rev_hit; }
        }
        if constexpr (Diagnose) { ++(&way == ways ? plan.diag->way0 : plan.diag->way1); }
        if constexpr (!Checked) { if (plan.profile) { ++plan.span_hits; } }
        return true;
    }
    if constexpr (Diagnose) { ++plan.diag->fallback; }
    return false;
}

template<bool Diagnose>
inline bool stage_probe(BufferPlan& plan, Span span) {
    return stage_lookup<Diagnose, false>(plan, span, nullptr);
}

inline bool stage_fast_hit(BufferPlan& plan, Span span, bool timed = true) {
    BatchTimer timer(timed && plan.profile, plan.prof_buffer_stage_ticks);
    return plan.diag ? stage_probe<true>(plan, span) : stage_probe<false>(plan, span);
}

void memory_barrier(const VulkanLoader& vk, VkCommandBuffer cb);

// Submission snapshots own upload pages, old regions used for migration and every active device binding.
class BufferCache {
public:
    BufferCache() { padded_lookup_.fill(UINT32_MAX); }
    ~BufferCache();
    void init(VkDevice device, const VulkanLoader* vk, DeviceMemoryAllocator* allocator, StagingRing* staging,
              std::atomic<uint64_t>* destroy_gen = nullptr);
    [[gnu::always_inline]] bool stage(BufferPlan& plan, Span span, const char* role,
                                      const asagiri_callbacks& callbacks, void* user, std::string& error) {
        if (!plan.stage_fast) { return stage_regular(plan, span, role, callbacks, user, error); }
        if (plan.profile) { return stage_profiled(plan, nullptr, span, role, callbacks, user, error); }
        const auto miss = checked_probe(plan, span.address, span.size);
        return miss.set == StageMiss::hit || stage_slow(plan, span, role, callbacks, user, error, miss);
    }
    [[gnu::always_inline]] bool stage_binding(BufferPlan& plan, BufferPlan::StagedBinding& last, Span span,
                                              const char* role, const asagiri_callbacks& callbacks,
                                              void* user, std::string& error) {
        if (!plan.stage_fast) { return stage_binding_regular(plan, last, span, role, callbacks, user, error); }
        if (plan.profile) { return stage_profiled(plan, &last, span, role, callbacks, user, error); }
        return binding_hit(plan, last, span) || binding_miss(plan, last, span, role, callbacks, user, error);
    }

private:
    [[gnu::always_inline]] static bool binding_hit(const BufferPlan& plan, const BufferPlan::StagedBinding& last,
                                                  Span span) {
        return !plan.has_large_write && span.size && last.span.address == span.address && last.span.size == span.size &&
               last.serial == plan.serial && (plan.same_revision(last.write_rev) || plan.unchanged(span, last.stamp));
    }
    static StageMiss checked_probe(BufferPlan&, uint64_t address, uint64_t size);
    bool stage_profiled(BufferPlan&, BufferPlan::StagedBinding*, Span, const char*, const asagiri_callbacks&,
                        void*, std::string&);
    bool binding_miss(BufferPlan&, BufferPlan::StagedBinding&, Span, const char*, const asagiri_callbacks&,
                      void*, std::string&);
    bool stage_regular(BufferPlan& plan, Span span, const char* role, const asagiri_callbacks& callbacks,
                       void* user, std::string& error) {
        BatchTimer timer(plan.profile != nullptr, plan.prof_buffer_stage_ticks);
        if (plan.diag && plan.shadow) { return stage_observed(plan, span, role, callbacks, user, error); }
        return stage_fast_hit(plan, span, false) || stage_slow(plan, span, role, callbacks, user, error);
    }
    bool stage_binding_regular(BufferPlan& plan, BufferPlan::StagedBinding& last, Span span,
                               const char* role, const asagiri_callbacks& callbacks, void* user, std::string& error) {
        BatchTimer timer(plan.profile != nullptr, plan.prof_buffer_stage_ticks);
        if (!plan.has_large_write && span.size && last.span.address == span.address && last.span.size == span.size &&
            last.serial == plan.serial &&
            (last.write_rev == plan.writes.size() || plan.unchanged(span, last.stamp))) {
            if (plan.diag) {
                ++plan.diag->binding_hit;
                if (plan.shadow) { ++plan.shadow->cells[ShadowCounts::Bypass][ShadowCounts::Binding][0]; }
            }
            if (plan.profile) { ++plan.span_hits; }
            return true;
        }
        if (plan.diag && plan.shadow) {
            if (!stage_observed(plan, span, role, callbacks, user, error)) { return false; }
        } else if (!stage_fast_hit(plan, span, false) && !stage_slow(plan, span, role, callbacks, user, error)) {
            return false;
        }
        last = {span, plan.serial, plan.writes.size(), plan.stamp(span.address)};
        return true;
    }

public:
    bool stage_padded_ubo(BufferPlan& plan, Span span, const char* role, const asagiri_callbacks& callbacks,
                          void* user, uint32_t& out_slot, uint32_t& out_epoch, std::string& error);
    void commit_padded_ubos(const BufferPlan& plan) noexcept;
    void rollback_padded_ubos(const BufferPlan& plan) noexcept;
    bool finalize_stage(BufferPlan& plan, std::string& error);
    void warn_unmapped(Span span, const char* role, const asagiri_callbacks& callbacks, void* user);
    void invalidate(uint64_t address, uint64_t size);
    void set_trust_write_notify(bool on) noexcept;
    void begin_prepare();
    void end_prepare() noexcept;
    void erase_digests(uint64_t address, uint64_t size);
    void seed_digests(std::span<const PendingDigest> pages, const RangeTable& live);
    // Single submitter. Publish input digests before taking the range lock,
    // then retire written digests under that lock after publishing writers.
    void commit_clean_digests(const BufferPlan& plan);
    void commit_writes(const BufferPlan& plan) noexcept;

    // Only the recorder changes the region map. Resolve all requests before emitting the first draw.
    bool upload(BufferPlan& plan, VkCommandBuffer cb, std::string& error, VkBuffer zero_buffer = VK_NULL_HANDLE);
    bool resolve_padded(uint32_t slot_id, VkBuffer& buffer, uint32_t& offset) const;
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
    std::atomic<uint64_t>* destroy_gen_ = nullptr;
    bool warned_unmapped_ = false; // Submission thread only, one cache per instance.
    std::shared_mutex digest_mutex_;
    std::atomic<uint64_t> digest_mutation_gen_{1};
    void compare_subpage(BufferPlan::DeferredSubpage& s, uint64_t generation) const;
    bool trust_write_notify_ = false;
    bool trust_write_notify_cached_ = false; // Only the submission thread reads this snapshot.
    bool in_prepare_ = false, in_prepare_clear_all_ = false;
    std::vector<OwnedSpans::Interval> in_prepare_invalidated_;
    static constexpr size_t kMaxPrepareInvalidations = 4096;
    void record_prepare_invalidation_locked(uint64_t address, uint64_t end) noexcept;
    void reset_prepare_locked(bool active) noexcept;
    PageDigestTable digests_;
    SubpageDigestTable subpage_digests_;

    // Only the submission thread publishes work. All workers finish before the batch leaves prepare.
    friend struct BufferCacheTest;
    unsigned max_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex hash_mutex_;
    std::condition_variable hash_ready_, hash_done_;
    using HashChunk = BufferPlan::HashChunk;
    struct HashJob {
        enum class Kind { Pages, PaddedRange, SubpageRange } kind;
        union {
            HashChunk* chunk;
            BufferPlan::DeferredPaddedCheck* padded;
            BufferPlan::DeferredSubpage* subpages;
        };
        size_t count = 0;
        HashJob(HashChunk* c) : kind(Kind::Pages), chunk(c) {}
        HashJob(BufferPlan::DeferredPaddedCheck* p, size_t n) : kind(Kind::PaddedRange), padded(p), count(n) {}
        HashJob(BufferPlan::DeferredSubpage* s, size_t n) : kind(Kind::SubpageRange), subpages(s), count(n) {}
    };
    std::vector<HashJob> pending_jobs_;
    size_t next_job_ = 0, active_workers_ = 0;
    bool stopping_ = false;
    bool stage_observed(BufferPlan&, Span, const char*, const asagiri_callbacks&, void*, std::string&);
    template<class... Token>
    bool stage_slow(BufferPlan&, Span, const char*, const asagiri_callbacks&, void*, std::string&, Token...);
    void hash_worker();
    bool queue_job(HashJob job);
    void hash_job(HashJob job);
    void compare_page(HashChunk& chunk, size_t i) const;
    void drain_hash_workers(bool discard, uint64_t* wait_ticks = nullptr) noexcept;
    template<class T> void defer_check(BufferPlan&, DeferredChecks<T>& checks, std::type_identity_t<T> item);
    void defer_pages(BufferPlan& plan, uint64_t address, const uint8_t* bytes, uint64_t length);

    // Single submitter. Only the write-watch path touches this scratch.
    static constexpr size_t kUploadBatch = 1024 * 1024;
    struct TrackedScratch {
        static constexpr size_t kPages = kUploadBatch / asagiri_mem::kGuestPageBytes;
        asagiri_mem::Digest128 previous[kPages], hashes[kPages];
        bool known[kPages], unchanged[kPages], trust;
    } tracked_scratch_;

    // Submit-only logical slots. The recorder consumes immutable upload commands,
    // never the table, which may already describe a later queued submission.
    friend struct Wave15Test;
    std::array<PaddedSlot, kMaxPaddedSlots> padded_slots_{};
    std::array<uint32_t, 2 * kMaxPaddedSlots> padded_lookup_;
    uint32_t padded_used_ = 0, padded_clock_ = 0;
    uint8_t padded_copy_buf_[kPaddedSlotBytes];
    uint32_t padded_find(uint64_t address, uint32_t size) const noexcept;
    void padded_erase(const PaddedSlot& slot) noexcept;

    // Recorder only. Slot contents change in queue order behind memory_barrier.
    std::array<Buffer, kMaxPaddedSlabs> padded_slabs_{};
    std::array<uint32_t, kMaxPaddedSlots> padded_dirty_bytes_{};
    std::array<bool, kMaxPaddedSlots> padded_zeroed_{};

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
