// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "buffer_cache.h"

#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>

namespace asagiri_res {
namespace {
constexpr uint64_t kRegionSize = BufferPlan::kRegionBytes;
constexpr uint64_t kPage = asagiri_mem::kGuestPageBytes;
constexpr uint64_t kMask = kRegionSize - 1;
constexpr uint64_t kEmpty = UINT64_MAX;
constexpr uint64_t kCleanBit = 1;
constexpr uint64_t slot_page(uint64_t raw) { return raw & ~kCleanBit; }
constexpr bool slot_clean(uint64_t raw) { return (raw & kCleanBit) != 0; }
}

static size_t home_slot(uint64_t page, size_t capacity) {
    const uint64_t hash = (page / kPage) * 0x9e3779b97f4a7c15ull;
    return hash >> (64 - std::countr_zero(capacity));
}

size_t PageSet::home(uint64_t page) const {
    return home_slot(page, slots_.size());
}

size_t PageSet::find(uint64_t page) const {
    size_t i = home(page);
    while (slots_[i].epoch == epoch_ && slots_[i].page != page) { i = (i + 1) & (slots_.size() - 1); }
    return i;
}

bool PageSet::contains(uint64_t page) const {
    return !slots_.empty() && slots_[find(page)].epoch == epoch_;
}

bool PageSet::insert(uint64_t page) {
    if (count_ * 2 >= slots_.size()) {
        std::vector<Slot> old(std::max<size_t>(16, 2 * slots_.size()));
        slots_.swap(old);
        for (const auto& slot : old) {
            if (slot.epoch == epoch_) { slots_[find(slot.page)] = slot; }
        }
    }
    auto& slot = slots_[find(page)];
    if (slot.epoch == epoch_) { return false; }
    slot = {page, epoch_};
    ++count_;
    return true;
}

void PageSet::clear() noexcept {
    count_ = 0;
    if (++epoch_ == 0) {
        std::fill(slots_.begin(), slots_.end(), Slot{});
        epoch_ = 1;
    }
}

bool PageSet::erase_and_check(uint64_t page) {
    const auto old = count_;
    erase(page);
    return count_ != old;
}

bool PageSet::erase_range_and_check(uint64_t lo, uint64_t hi) {
    const auto old = count_;
    erase_range(lo, hi);
    return count_ != old;
}

void PageSet::erase(uint64_t page) {
    if (slots_.empty()) { return; }
    auto hole = find(page);
    if (slots_[hole].epoch != epoch_) { return; }
    --count_;
    const size_t mask = slots_.size() - 1;
    for (size_t i = (hole + 1) & mask; slots_[i].epoch == epoch_; i = (i + 1) & mask) {
        const size_t start = home(slots_[i].page);
        if (((hole - start) & mask) < ((i - start) & mask)) {
            slots_[hole] = slots_[i];
            hole = i;
        }
    }
    slots_[hole].epoch = 0;
}

void PageSet::erase_range(uint64_t lo, uint64_t hi) {
    if (!count_ || lo >= hi) { return; }
    const auto first = lo / kPage;
    const auto last = (hi - 1) / kPage;
    if (last - first <= count_ / 4) {
        for (auto i = first; i <= last; ++i) { erase(i * kPage); }
        return;
    }
    for (size_t i = 0; count_ && i < slots_.size();) {
        const auto& slot = slots_[i];
        if (slot.epoch == epoch_ && slot.page >= first * kPage && slot.page < hi) { erase(slot.page); }
        else { ++i; }
    }
}

size_t PageDigestTable::locate(uint64_t page) const {
    page = slot_page(page);
    size_t i = home_slot(page, slots_.size());
    while (slots_[i].page != kEmpty && slot_page(slots_[i].page) != page) { i = (i + 1) & (slots_.size() - 1); }
    return i;
}

void PageDigestTable::prefetch(uint64_t page) const {
#if defined(__GNUC__) || defined(__clang__)
    if (count_) { __builtin_prefetch(&slots_[home_slot(page, slots_.size())]); }
#elif defined(_M_X64)
    if (count_) { _mm_prefetch(reinterpret_cast<const char*>(&slots_[home_slot(page, slots_.size())]), _MM_HINT_T0); }
#else
    (void)page;
#endif
}

bool PageDigestTable::is_clean(uint64_t page) const {
    if (!count_) { return false; }
    const auto raw = slots_[locate(page)].page;
    return raw != kEmpty && slot_clean(raw);
}

const asagiri_mem::Digest128* PageDigestTable::find(uint64_t page, bool* clean) const {
    if (clean) { *clean = false; }
    if (!count_) { return nullptr; }
    const auto& slot = slots_[locate(page)];
    if (slot.page == kEmpty) { return nullptr; }
    if (clean) { *clean = slot_clean(slot.page); }
    return &slot.digest;
}

void PageDigestTable::insert_or_assign(uint64_t page, asagiri_mem::Digest128 digest, bool clean) {
    page &= ~(kPage - 1);
    if (count_ * 2 >= slots_.size()) {
        std::vector<Slot> old(std::max<size_t>(4096, 2 * slots_.size()));
        slots_.swap(old);
        for (const auto& slot : old) {
            if (slot.page != kEmpty) { slots_[locate(slot.page)] = slot; }
        }
    }
    auto& slot = slots_[locate(page)];
    if (slot.page == kEmpty) { ++count_; }
    slot = {page | (clean ? kCleanBit : 0), digest};
}

void PageDigestTable::mark_clean(uint64_t page) {
    if (!count_) { return; }
    auto& raw = slots_[locate(page)].page;
    if (raw != kEmpty) { raw |= kCleanBit; }
}

void PageDigestTable::mark_dirty_range(uint64_t lo, uint64_t hi) {
    if (!count_ || lo >= hi) { return; }
    const auto first = lo / kPage, last = (hi - 1) / kPage;
    if ((hi - lo) / kPage <= count_ / 4 || first == last) {
        for (auto i = first; i <= last; ++i) {
            auto& raw = slots_[locate(i * kPage)].page;
            if (raw != kEmpty) { raw = slot_page(raw); }
        }
    } else {
        for (auto& slot : slots_) {
            const auto page = slot_page(slot.page);
            if (slot.page != kEmpty && page >= first * kPage && page < hi) { slot.page = page; }
        }
    }
}

void PageDigestTable::erase(size_t hole) {
    if (slots_[hole].page == kEmpty) { return; }
    --count_;
    const size_t mask = slots_.size() - 1;
    for (size_t i = (hole + 1) & mask; slots_[i].page != kEmpty; i = (i + 1) & mask) {
        const auto start = home_slot(slot_page(slots_[i].page), slots_.size());
        if (((hole - start) & mask) < ((i - start) & mask)) {
            slots_[hole] = slots_[i];
            hole = i;
        }
    }
    slots_[hole] = {};
}

void PageDigestTable::erase_range(uint64_t lo, uint64_t hi) {
    if (!count_ || lo >= hi) { return; }
    const uint64_t first = lo / kPage;
    const uint64_t last = (hi - 1) / kPage;
    if ((hi - lo) / kPage <= count_ / 4 || first == last) {
        for (auto i = first; i <= last; ++i) { erase(locate(i * kPage)); }
        return;
    }
    // Recheck the same slot after deletion because another page may have shifted into it.
    for (size_t i = 0; count_ && i < slots_.size();) {
        if (slots_[i].page != kEmpty && slot_page(slots_[i].page) >= first * kPage && slot_page(slots_[i].page) < hi) { erase(i); }
        else { ++i; }
    }
}

static size_t subpage_home(uint64_t address, uint32_t length, size_t capacity) {
    const auto hash = (address * 0x9e3779b185ebca87ull) ^ (length * 0xbf58476d1ce4e5b9ull);
    return hash >> (64 - std::countr_zero(capacity));
}

size_t SubpageDigestTable::locate(uint64_t address, uint32_t length) const {
    size_t i = subpage_home(address, length, slots_.size());
    while (slots_[i] != kNone) {
        const auto& node = nodes_[slots_[i]];
        if (node.address == address && node.length == length) { break; }
        i = (i + 1) & (slots_.size() - 1);
    }
    return i;
}

const asagiri_mem::Digest128* SubpageDigestTable::find(uint64_t address, uint32_t length) const {
    if (!count_) { return nullptr; }
    const auto index = slots_[locate(address, length)];
    return index == kNone ? nullptr : &nodes_[index].digest;
}

void SubpageDigestTable::clear() noexcept {
    slots_.clear();
    nodes_.clear();
    subpage_pages_.clear();
    count_ = 0;
    free_ = kNone;
}

void SubpageDigestTable::insert(const SubpageDigest& entry) {
    if (count_ == kMaxSubpageEntries) { clear(); }
    if (slots_.empty()) { slots_.assign(2 * kMaxSubpageEntries, kNone); }
    const auto page = entry.address & ~(kPage - 1);
    subpage_pages_.insert(page);
    auto& head = subpage_pages_.slots_[subpage_pages_.find(page)].head;
    uint32_t index = free_;
    if (index == kNone) {
        index = uint32_t(nodes_.size());
        nodes_.emplace_back();
    } else {
        free_ = nodes_[index].next;
    }
    nodes_[index] = {entry.address, entry.length, head, entry.digest};
    slots_[locate(entry.address, entry.length)] = index;
    head = index;
    ++count_;
}

void SubpageDigestTable::erase_slot(size_t hole) noexcept {
    const size_t mask = slots_.size() - 1;
    for (size_t i = (hole + 1) & mask; slots_[i] != kNone; i = (i + 1) & mask) {
        const auto& node = nodes_[slots_[i]];
        const auto start = subpage_home(node.address, node.length, slots_.size());
        if (((hole - start) & mask) < ((i - start) & mask)) {
            slots_[hole] = slots_[i];
            hole = i;
        }
    }
    slots_[hole] = kNone;
}

void SubpageDigestTable::erase_page(PageSet::Slot& page, uint64_t lo, uint64_t hi) noexcept {
    auto* link = &page.head;
    while (*link != kNone) {
        const auto index = *link;
        auto& node = nodes_[index];
        if (node.address < hi && node.address + node.length > lo) {
            erase_slot(locate(node.address, node.length));
            *link = node.next;
            node.next = free_;
            free_ = index;
            --count_;
        } else {
            link = &node.next;
        }
    }
    if (page.head == kNone) { subpage_pages_.erase(page.page); }
}

void SubpageDigestTable::erase_range(uint64_t lo, uint64_t hi) noexcept {
    if (!count_ || hi <= lo) { return; }
    if (!lo && hi == UINT64_MAX) { clear(); return; }
    auto& pages = subpage_pages_;
    const auto first = lo / kPage, last = (hi - 1) / kPage;
    if ((hi - lo) / kPage <= std::max<size_t>(64, pages.count_ / 4)) {
        for (auto i = first; count_ && i <= last; ++i) {
            auto& page = pages.slots_[pages.find(i * kPage)];
            if (page.epoch == pages.epoch_) { erase_page(page, lo, hi); }
        }
        return;
    }
    for (size_t i = 0; count_ && i < pages.slots_.size();) {
        auto& page = pages.slots_[i];
        if (page.epoch == pages.epoch_ && page.page >= first * kPage && page.page < hi) {
            const auto before = pages.count_;
            erase_page(page, lo, hi);
            if (before != pages.count_) { continue; } // Backward shift may have filled this slot.
        }
        ++i;
    }
}

DeviceBuffer::~DeviceBuffer() {
    if (buffer) {
        evict();
        vk->destroyBuffer(device, buffer, nullptr);
    }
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
    if (start >= last_req_start && end <= last_req_end) { return true; }
    auto first = std::lower_bound(requests.begin(), requests.end(), start,
                                  [](auto e, uint64_t at) { return e.end < at; });
    auto last = first;
    while (last != requests.end() && last->start <= end) {
        start = std::min(start, last->start);
        end = std::max(end, last->end);
        ++last;
    }
    if (first == last) { requests.insert(first, {start, end}); }
    else {
        *first = {start, end};
        requests.erase(first + 1, last);
    }
    last_req_start = start;
    last_req_end = end;
    return true;
}

void OwnedSpans::copy_gpu_written(const RangeTable& table) {
    clear();
    entries_.reserve(table.raw_entries().size());
    for (const auto& e : table.raw_entries()) {
        if (e.state != RangeState::GPU_WRITTEN) { continue; }
        e.for_each_live(e.start, e.end, [&](uint64_t lo, uint64_t hi) {
            if (!empty() && entries_.back().end == lo) { entries_.back().end = hi; }
            else { entries_.push_back({lo, hi}); }
            return true;
        });
    }
}

const OwnedSpans::Interval* OwnedSpans::covering(uint64_t address, uint64_t size) const {
    if (!size || empty() || address == UINT64_MAX) { return nullptr; }
    const auto end = address + std::min(size, UINT64_MAX - address);
    if (last_hit_ < entries_.size()) {
        const auto& hit = entries_[last_hit_];
        if (hit.start <= address && hit.end >= end) { return &hit; }
    }
    if (address < entries_.front().start || end > entries_.back().end) { return nullptr; }
    const auto it = std::lower_bound(entries_.begin(), entries_.end(), address,
                                     [](Interval e, uint64_t at) { return e.end <= at; });
    if (it == entries_.end() || it->start > address || it->end < end) { return nullptr; }
    last_hit_ = size_t(it - entries_.begin());
    return &*it;
}

size_t PageRunSet::locate(uint64_t page) const {
    const auto& runs = spans_.entries();
    if (runs.empty() || page >= runs.back().end) { return runs.size(); }
    if (page < runs.front().end) { return 0; }
    return size_t(std::lower_bound(runs.begin(), runs.end(), page,
                                   [](auto e, uint64_t at) { return e.end <= at; }) - runs.begin());
}

uint64_t PageRunSet::next_start_after(uint64_t address) const {
    const auto& runs = spans_.entries();
    if (runs.empty() || address >= runs.back().start) { return UINT64_MAX; }
    return std::upper_bound(runs.begin(), runs.end(), address,
                            [](uint64_t at, auto e) { return at < e.start; })->start;
}

bool OwnedSpans::overlaps_gpu_written(uint64_t address, uint64_t size) const {
    if (!size || empty()) { return false; }
    const auto end = address + std::min(size, UINT64_MAX - address);
    if (end <= entries_.front().start || address >= entries_.back().end) { return false; }
    auto it = std::lower_bound(entries_.begin(), entries_.end(), address,
                               [](Interval e, uint64_t at) { return e.end <= at; });
    return it != entries_.end() && it->start < end;
}

bool OwnedSpans::mark_gpu_written(uint64_t address, uint64_t size) {
    const auto end = address + std::min(size, UINT64_MAX - address);
    if (end == address) { return false; }
    if (last_hit_ < entries_.size()) {
        const auto& hit = entries_[last_hit_];
        if (hit.start <= address && hit.end >= end) { return false; }
    }
    if (empty() || entries_.back().end < address) {
        entries_.push_back({address, end});
        last_hit_ = entries_.size() - 1;
        return true;
    }
    auto first = std::lower_bound(entries_.begin(), entries_.end(), address,
                                  [](Interval e, uint64_t at) { return e.end < at; });
    last_hit_ = size_t(first - entries_.begin());
    if (first->start > end) { entries_.insert(first, {address, end}); return true; }
    if (first->start <= address && first->end >= end) { return false; }
    auto last = first + 1;
    while (last != entries_.end() && last->start <= end) { ++last; }
    first->start = std::min(first->start, address);
    first->end = std::max(last[-1].end, end);
    entries_.erase(first + 1, last);
    return true;
}

// The caller has already located this uncovered gap. Fold either adjacent
// interval without a second search through the staged bytes.
void OwnedSpans::mark_gap(size_t pos, uint64_t start, uint64_t end) {
    auto it = entries_.begin() + pos;
    const bool right = it != entries_.end() && it->start == end;
    if (pos && it[-1].end == start) {
        it[-1].end = right ? it->end : end;
        if (right) { entries_.erase(it); }
    } else if (right) {
        it->start = start;
    } else {
        entries_.insert(it, {start, end});
    }
}

bool OwnedSpans::erase_range(uint64_t address, uint64_t size) {
    const auto end = address + std::min(size, UINT64_MAX - address);
    if (entries_.empty() || address >= entries_.back().end || end <= entries_.front().start) { return false; }
    last_hit_ = 0;
    auto first = std::lower_bound(entries_.begin(), entries_.end(), address,
                                  [](Interval e, uint64_t at) { return e.end <= at; });
    if (end == address || first == entries_.end() || first->start >= end) { return false; }
    if (first->start < address) {
        const auto tail = first->end;
        first->end = address;
        ++first;
        if (tail > end) {
            entries_.insert(first, {end, tail});
            return true;
        }
    }
    auto last = first;
    while (last != entries_.end() && last->end <= end) { ++last; }
    if (last != entries_.end() && last->start < end) { last->start = end; }
    entries_.erase(first, last);
    return true;
}

void BufferPlan::stamp_write(Span span) {
    if (!span.size) { return; }
    if (shadow) { shadow->invalidate(span.address, span.size, write_stamp_gen_ == UINT32_MAX); }
    if (!++write_stamp_gen_) {
        ++large_write_gen_;
        std::fill_n(page_write_epoch_, 1024, 0u);
        write_stamp_gen_ = 1;
    }
    const auto first = span.address >> 16;
    const auto last = (span.address + span.size - 1) >> 16;
    if (span.size > UINT64_MAX - span.address || last - first >= 64) {
        ++large_write_gen_;
        return;
    }
    for (auto p = first; p <= last; ++p) { page_write_epoch_[p & 1023] = write_stamp_gen_; }
}

bool BufferPlan::write(Span span, std::string& error) {
    return write_inline(span, nullptr, error);
}

bool BufferPlan::write_inline(Span span, const void* bytes, std::string& error, bool immediate) {
    if (!request(span, error)) { return false; }
    auto& w = writes.emplace_back(Write{span});
    stamp_write(span);
    if (bytes && span.size && span.size <= kRangeInlineMaxBytes) {
        w.inline_len = uint8_t(span.size);
        w.inline_immediate = immediate;
        std::memcpy(w.inline_data.data(), bytes, w.inline_len);
    }
    bool invalidated = !staged_subpages.empty() && staged_subpages.erase_range(span.address, span.size);
    const auto end = span.address + span.size;
    const auto first = span.address & ~(kPage - 1);
    const auto last = (end - 1) & ~(kPage - 1);
    if (span.size > 64 * kPage) {
        has_large_write = true;
    } else {
        for (auto p = first; p <= last; p += kPage) { mark_written_page(p); }
    }
    if (!staged_pages.empty()) {
        // Only boundary pages can have uncovered bytes after this write.
        // For a one-page write the erase itself reports previous coverage.
        if (first != last) {
            if (staged_pages.contains(first)) { restaged_pages.insert(first); }
            if (staged_pages.contains(last)) { restaged_pages.insert(last); }
        }
        if (staged_pages.erase_range_and_check(span.address, end)) {
            if (first == last) { restaged_pages.insert(first); }
            invalidated = true;
        }
    }
    if (invalidated) { has_fallback = true; }
    // Interleaved captures need exact ownership immediately. Update only the affected intervals.
    owned.mark_gpu_written(span.address, span.size);
    if (batch_writes.mark_gpu_written(span.address, span.size)) { ++batch_writes_rev; }
    return true;
}

static unsigned hash_threads() {
    const char* env = std::getenv("SNX_ARCEUS_ASAGIRI_HASH_THREADS");
    if (!env) { env = std::getenv("ASAGIRI_HASH_THREADS"); }
    if (env) {
        char* end;
        const long value = std::strtol(env, &end, 10);
        if (end != env && !*end) { return unsigned(std::clamp(value, 1L, 8L)); }
    }
    const unsigned cores = std::thread::hardware_concurrency();
    return cores >= 4 ? std::min(6u, cores / 2) : 1;
}

BufferCache::~BufferCache() {
    if (workers_.empty()) { return; }
    {
        std::lock_guard lock(hash_mutex_);
        stopping_ = true;
    }
    hash_ready_.notify_all();
    for (auto& worker : workers_) { worker.join(); }
}

void BufferCache::init(VkDevice device, const VulkanLoader* vk, DeviceMemoryAllocator* allocator, StagingRing* staging,
                       std::atomic<uint64_t>* destroy_gen) {
    device_ = device;
    vk_ = vk;
    allocator_ = allocator;
    destroy_gen_ = destroy_gen;
    staging_ = staging;
    max_threads_ = hash_threads();
#if defined(_WIN32)
    const char* env = std::getenv("SNX_ARCEUS_ASAGIRI_WW_BUFFERS");
    if (!env) { env = std::getenv("ASAGIRI_WW_BUFFERS"); }
    set_trust_write_notify(env && std::atoi(env) > 0);
#endif
}

void BufferCache::warn_unmapped(Span span, const char* role, const asagiri_callbacks& callbacks, void* user) {
    if (warned_unmapped_ || !callbacks.log) { return; }
    warned_unmapped_ = true;
    char message[160];
    std::snprintf(message, sizeof(message), "zero-filled unmapped guest buffer address=0x%llx size=%llu role=%s",
                  static_cast<unsigned long long>(span.address), static_cast<unsigned long long>(span.size), role);
    callbacks.log(user, ASAGIRI_LOG_WARNING, message);
}

static bool copy_upload(StagingRing* staging, BufferPlan& plan, std::vector<BufferPlan::Upload>& uploads,
                        uint64_t address, const uint8_t* bytes, uint64_t length, std::string& error) {
    if (!length) { return true; }
    StagingSlice slice;
    if (!staging->allocate(plan.serial, length, 4, slice, error)) { return false; }
    std::memcpy(slice.mapped, bytes, length);
    uploads.push_back({address, slice});
    if (plan.diag) {
        plan.diag->copy_bytes += length;
        if (plan.shadow) { ++plan.shadow->allocations; plan.shadow->allocated_bytes += length; }
    }
    if (plan.profile) { plan.upload_bytes += length; }
    return true;
}

static bool finish_subpage(StagingRing* staging, BufferPlan& plan, const BufferPlan::DeferredSubpage& s,
                           std::string& error) {
    if (auto& d = plan.diag) {
        if (s.reusable) { d->subpage_hash_bytes += s.length; }
        if (!s.reusable) { ++d->gpu_forced; }
        else if (!s.check_cache) { ++d->restage_forced; }
        else if (!s.hit) { ++(s.was_present ? d->changed : d->absent); }
    }
    if (s.reusable && plan.profile) { plan.hash_bytes += s.length; }
    if (s.hit) {
        if (plan.profile) { plan.clean_skip_bytes += s.length; }
        return true;
    }
    if (!copy_upload(staging, plan, plan.uploads, s.address, s.host, s.length, error)) { return false; }
    if (s.reusable) { plan.subpage_digests.push_back({s.address, s.length, s.computed}); }
    if (plan.profile) { ++plan.prof_subpage_uploads; }
    return true;
}

template<class T>
void BufferCache::defer_check(BufferPlan& plan, DeferredChecks<T>& checks, std::type_identity_t<T> item) {
    auto* full = checks.append(item);
    if (full && max_threads_ > 1 && queue_job({full, DeferredChecks<T>::kCap}) && plan.shadow) {
        ++plan.shadow->publications;
    }
}

// Independently inspect immutable interval views. OwnedSpans::covering also
// updates its lookup hint, which would perturb the baseline under observation.
static bool covers(const auto& spans, uint64_t start, uint64_t end) {
    auto it = std::lower_bound(spans.begin(), spans.end(), start,
                               [](const auto& e, uint64_t at) { return e.end <= at; });
    return it != spans.end() && it->start <= start && it->end >= end;
}

static bool staged(const BufferPlan& plan, uint64_t lo, uint64_t hi) {
    auto pos = plan.staged_pages.locate(lo);
    return plan.staged_pages.run_end(pos, lo) >= hi;
}

static bool whole_cpu(const BufferPlan& plan, uint64_t lo) {
    return staged(plan, lo, lo + kPage) && !plan.written_pages.contains(lo) &&
           !plan.owned.overlaps_gpu_written(lo, kPage) && !plan.staged_subpages.overlaps_gpu_written(lo, kPage) &&
           covers(plan.requests, lo, lo + kPage);
}

bool BufferCache::stage_observed(BufferPlan& plan, Span span, const char* role,
                                 const asagiri_callbacks& callbacks, void* user, std::string& error) {
    using C = ShadowCounts;
    auto& s = *plan.shadow;
    const auto& d = *plan.diag;
    const auto end = span.address + span.size, lo = span.address & ~(kPage - 1);
    const bool valid = span.valid() && end <= UINT64_MAX - kMask;
    C::Page row = C::Bypass;
    bool predicted = false;
    if (valid && !plan.has_large_write) {
        row = C::Multi;
        if (end <= lo + kPage) {
            const auto& primary = plan.page_slot(lo / kPage);
            const auto stamp = plan.stamp(lo);
            row = primary.page == lo / kPage ? (primary.stamp == stamp ? C::Hit : C::Stale)
                                             : (primary.page == UINT64_MAX ? C::Empty : C::Conflict);
            if (row != C::Hit && !s.disabled) {
                const auto& t = s.slot(lo >> 16);
                predicted = t.region == (lo >> 16) && (t.mask & s.bit(lo)) &&
                            t.page == stamp.page && t.large == stamp.large;
                if (predicted && (!whole_cpu(plan, lo) || !plan.unchanged(span, {t.page, t.large}))) {
                    ++s.false_positive;
                }
            }
        }
    }
    struct Terminal {
        ShadowCounts& counts;
        C::Page row;
        bool hit;
        C::Path path = C::Error;
        ~Terminal() { ++counts.cells[row][path][hit]; }
    } terminal{s, row, predicted};
    const auto w0 = d.way0, w1 = d.way1, slow = d.slow_revalidated;
    if (stage_probe<true>(plan, span)) {
        terminal.path = d.way0 != w0 ? C::Way0 : d.way1 != w1 ? C::Way1 : C::Primary;
        if (predicted && terminal.path != C::Primary) { ++s.displaced_ways; }
        return true;
    }
    const auto hi = PageRunSet::page_end(end);
    const bool covered = valid && staged(plan, lo, hi);
    if (!stage_slow(plan, span, role, callbacks, user, error)) { return false; }
    if (d.slow_revalidated != slow) { terminal.path = C::Revalidate; }
    else if (covered) { terminal.path = C::Covered; }
    else if (covers(plan.owned.entries(), span.address, end)) { terminal.path = C::Owned; }
    else if (staged(plan, lo, hi) && !plan.owned.overlaps_gpu_written(lo, hi - lo)) { terminal.path = C::New; }
    else { terminal.path = C::Mixed; }
    return true;
}

// Scalar arguments and a four-byte result keep the common probe in registers on Win64.
[[gnu::noinline]] StageMiss BufferCache::checked_probe(BufferPlan& plan, uint64_t address, uint64_t size) {
    StageMiss miss;
    if (stage_lookup<false, true>(plan, {address, size}, &miss)) { miss.set = StageMiss::hit; }
    return miss;
}

bool BufferCache::binding_miss(BufferPlan& plan, BufferPlan::StagedBinding& last, Span span, const char* role,
                               const asagiri_callbacks& callbacks, void* user, std::string& error) {
    const auto miss = checked_probe(plan, span.address, span.size);
    if (miss.set != StageMiss::hit && !stage_slow(plan, span, role, callbacks, user, error, miss)) { return false; }
    last = {span, plan.serial, plan.writes.size(), plan.stamp(span.address)};
    return true;
}

bool BufferCache::stage_profiled(BufferPlan& plan, BufferPlan::StagedBinding* last, Span span, const char* role,
                                const asagiri_callbacks& callbacks, void* user, std::string& error) {
    BatchTimer timer(true, plan.prof_buffer_stage_ticks);
    // Only profiled binding calls defer their guard until the inclusive timer starts.
    if (last && binding_hit(plan, *last, span)) {
        ++plan.span_hits;
        return true;
    }
    const auto miss = checked_probe(plan, span.address, span.size);
    if (miss.set == StageMiss::hit) {
        ++plan.span_hits;
    } else if (!stage_slow(plan, span, role, callbacks, user, error, miss)) {
        return false;
    }
    if (last) { *last = {span, plan.serial, plan.writes.size(), plan.stamp(span.address)}; }
    return true;
}

template<class... Token>
bool BufferCache::stage_slow(BufferPlan& plan, Span span, const char* role, const asagiri_callbacks& callbacks,
                             void* user, std::string& error, Token... token) {
    // Ordinary callers pass no token. Invalid spans and large writes bypass the checked lookup.
    constexpr bool Checked = sizeof...(Token) != 0;
    const StageMiss miss{token...};
    if constexpr (Checked) {
        if (miss.set == StageMiss::unchecked) { return stage_slow(plan, span, role, callbacks, user, error); }
    } else if (!span.valid() || span.address + span.size > UINT64_MAX - kMask) {
        error = "invalid device buffer span";
        return false;
    }
    const auto end = span.address + span.size;
    const auto page = span.address / kPage;
    const bool single = !plan.has_large_write && span.size <= kPage && page == (end - 1) / kPage;
    const auto span_idx = Checked ? miss.set : BufferPlan::span_index(span);
    auto& ways = plan.staged_spans[span_idx];
    auto& victim = plan.staged_spans_rr[span_idx];
    // The inline lookup exhausted both ways unless a write intervened.
    for (uint8_t i = Checked ? static_cast<uint8_t>(miss.stale) : 0; i < 2 && !plan.writes.empty(); ++i) {
        auto& way = ways[i];
        if constexpr (!Checked) {
            if (way.epoch != plan.staged_spans_epoch || way.address != span.address || way.size != span.size) { continue; }
        }
        if (way.writes == plan.batch_writes_rev || !plan.batch_writes.overlaps_gpu_written(span.address, span.size)) {
            if (plan.diag) { ++plan.diag->slow_revalidated; }
            way.writes = plan.batch_writes_rev;
            way.write_rev = plan.writes.size();
            way.stamp = plan.stamp(span.address);
            if (plan.profile) { ++plan.span_hits; }
            return true;
        }
        victim = i;
        break;
    }
    const auto page_start = span.address & ~(kPage - 1);
    const auto page_end = PageRunSet::page_end(end);
    auto remember = [&](bool covered) {
        // Only a whole CPU page implies a valid backing for every contained span.
        if (single && covered) {
            plan.page_slot(page) = {plan.batch_writes_rev, page, plan.writes.size(), plan.stamp(span.address)};
            if (plan.shadow && whole_cpu(plan, page_start)) {
                const auto stamp = plan.stamp(span.address);
                plan.shadow->publish(span.address, stamp.page, stamp.large);
            }
        }
        ways[victim] = {span.address, span.size, plan.batch_writes_rev, plan.staged_spans_epoch,
                        plan.writes.size(), plan.stamp(span.address)};
        victim ^= 1;
    };
    // Coalesced staged pages can straddle independently allocated buffers.
    // Request a common backing before accepting such a hit.
    const bool same_region = (span.address & ~kMask) == ((end - 1) & ~kMask);
    if (!same_region && !plan.request(span, error)) { return false; }
    auto pos = plan.staged_pages.locate(page_start);
    if (plan.staged_pages.run_end(pos, page_start) >= page_end) {
        remember(single && !plan.owned.overlaps_gpu_written(page_start, kPage));
        return true;
    }
    if (same_region && !plan.request(span, error)) { return false; }
    const auto& owned = plan.owned;
    // Keep the interval bordering each gap. Even a disjoint request can
    // share its first or last page with bytes already owned by the GPU.
    const auto& entries = owned.entries();
    auto next = entries.end();
    if (!entries.empty() && span.address < entries.back().end) {
        next = end <= entries.front().start ? entries.begin() :
            std::lower_bound(entries.begin(), entries.end(), span.address,
                             [](auto e, uint64_t at) { return e.end <= at; });
    }
    if (next != entries.end() && next->start <= span.address && next->end >= end) {
        remember(false);
        return true;
    }
    bool has_data = false;
    // Capture the old digests while testing the clean bits. The guest
    // mapping callback runs without the lock and may return just one page.
    auto* tracked = trust_write_notify_cached_ ? &tracked_scratch_ : nullptr;
    bool whole_page = false;
    auto mark_pages = [&](uint64_t address, uint64_t length, const uint8_t* deferred = nullptr) {
        BatchTimer defer(plan.profile || plan.diag, plan.prof_buf_defer_ticks);
        if (auto& s = plan.shadow) {
            s->shift(s->page_shifts, plan.staged_pages.shifted(pos, address, address + length),
                     sizeof(OwnedSpans::Interval));
        }
        plan.staged_pages.insert_gap(pos, address, length);
        whole_page = true;
        if (deferred) {
            defer_pages(plan, address, deferred, length);
            if (auto& d = plan.diag) {
                ++d->deferred_runs;
                d->deferred_pages += length / kPage;
                d->single_runs += length == kPage;
            }
        }
    };
    auto mapped_pages = [&](uint64_t address, const uint8_t* bytes, uint64_t length) {
        has_data = true;
        if (!tracked) {
            mark_pages(address, length, bytes);
            return true;
        }
        const auto& snapshot = *tracked;
        auto& hashes = tracked->hashes;
        auto& unchanged = tracked->unchanged;
        const auto count = length / kPage;
        if (plan.diag) { plan.diag->tracked_hash_bytes += length; }
        for (size_t i = 0; i < count; ++i) {
            hashes[i] = asagiri_mem::hash_bytes_128(bytes + i * kPage, kPage);
            if (plan.profile) { plan.hash_bytes += kPage; }
            unchanged[i] = snapshot.known[i] && snapshot.previous[i] == hashes[i];
            if (snapshot.trust && unchanged[i]) { plan.reverified_pages.push_back(address + i * kPage); }
        }
        mark_pages(address, length);
        uint64_t run = 0;
        for (size_t i = 0; i < count; ++i) {
            const auto off = i * kPage;
            if (unchanged[i]) {
                if (!copy_upload(staging_, plan, plan.uploads, address + run, bytes + run, off - run, error)) { return false; }
                run = off + kPage;
            } else {
                if (plan.diag) { ++(snapshot.known[i] ? plan.diag->changed : plan.diag->absent); }
                if (plan.digests.empty()) { plan.digests.reserve(std::max<size_t>(64, count)); }
                plan.digests.emplace_back(address + off, hashes[i]);
            }
        }
        return copy_upload(staging_, plan, plan.uploads, address + run, bytes + run, length - run, error);
    };
    uint64_t cursor = span.address;
    // Bound both clean and dirty runs so a single dirty page cannot force
    // a host lookup for clean neighbors. Never call the guest under the lock.
    auto skip_clean = [&](uint64_t page, uint64_t& length) {
        if (!tracked) { return false; }
        {
            auto& snapshot = *tracked;
            std::lock_guard lock(digest_mutex_);
            snapshot.trust = trust_write_notify_;
            const bool clean = snapshot.trust && digests_.is_clean(page);
            if (clean) {
                uint64_t run = kPage;
                while (run < length && digests_.is_clean(page + run)) { run += kPage; }
                length = run;
            } else {
                for (size_t i = 0; i < length / kPage; ++i) {
                    bool next_clean;
                    const auto* old = digests_.find(page + i * kPage, &next_clean);
                    if (snapshot.trust && next_clean) { length = i * kPage; break; }
                    snapshot.known[i] = old != nullptr;
                    if (old) { snapshot.previous[i] = *old; }
                }
                return false;
            }
        }
        has_data = true;
        mark_pages(page, length);
        if (plan.diag) { plan.diag->clean_bytes += length; }
        if (plan.profile) {
            plan.clean_skip_bytes += length;
            plan.clean_fast_bytes += length;
        }
        return true;
    };
    uint64_t previous_lookup = UINT64_MAX;
    auto find = [&](uint64_t address, uint64_t length) {
        if (auto& d = plan.diag) {
            ++d->lookups;
            d->retries += previous_lookup == address;
            previous_lookup = address;
        }
        BatchTimer timer(plan.profile || plan.diag, plan.prof_buf_find_ticks);
        return static_cast<const uint8_t*>(callbacks.memory_find(user, address, length));
    };
    uint64_t fail_end = 0;
    auto copy_until = [&](uint64_t end) {
        while (cursor < end) {
            const auto page = cursor & ~(kPage - 1);
            const auto n = std::min(end - cursor, kPage - (cursor - page));
            if (const auto run_end = plan.staged_pages.run_end(pos, page)) {
                has_data = true;
                cursor = std::min(end, run_end);
                continue;
            }
            if (!callbacks.memory_find) {
                error = "invalid guest buffer read at " + std::to_string(cursor);
                return false;
            }
            const bool written = !plan.written_pages.empty();
            const bool can_widen = !written || !plan.written_pages.contains(page);
            if (n == kPage && can_widen) {
                uint64_t length = kPage;
                const auto cap = std::min<uint64_t>(cursor < fail_end ? kRegionSize : kUploadBatch, end - cursor);
                if (cap >= 2 * kPage) {
                    BatchTimer scan(plan.profile || plan.diag, plan.prof_buf_defer_ticks);
                    const auto max_end = std::min(cursor + cap, plan.staged_pages.next_start(pos));
                    if (!written || max_end <= plan.written_pages_min || cursor >= plan.written_pages_max) {
                        length = (max_end - cursor) & ~(kPage - 1);
                    } else {
                        while (length + kPage <= max_end - cursor && !plan.written_pages.contains(cursor + length)) {
                            length += kPage;
                        }
                        if (auto& d = plan.diag) {
                            ++d->boundary_scans;
                            const bool stopped = length + kPage <= max_end - cursor;
                            d->boundary_stops += stopped;
                            d->pages_probed += length / kPage - 1 + stopped;
                        }
                    }
                    if (plan.diag) { plan.diag->scan_ticks += scan.finish(); }
                }
                if (skip_clean(cursor, length)) {
                    cursor += length;
                    continue;
                }
                const auto* direct = find(cursor, length);
                if (direct) {
                    if (!mapped_pages(cursor, direct, length)) { return false; }
                    cursor += length;
                    continue;
                }
                // After a wide miss, bound subsequent scans and probes to the
                // physical pool granule until we leave the fragmented run.
                if (length > kRegionSize) {
                    fail_end = cursor + length;
                    direct = find(cursor, kRegionSize);
                    if (direct) {
                        if (!mapped_pages(cursor, direct, kRegionSize)) { return false; }
                        cursor += kRegionSize;
                        continue;
                    }
                }
                // A discontiguous range can still contain fully mapped, reusable pages.
                if (length > kPage) {
                    direct = find(cursor, kPage);
                    if (direct) {
                        if (!mapped_pages(cursor, direct, kPage)) { return false; }
                        cursor += kPage;
                        continue;
                    }
                }
            } else if (page && can_widen &&
                       (next == entries.begin() || std::prev(next)->end <= page) &&
                       (next == entries.end() || next->start >= page + kPage)) {
                uint64_t length = kPage;
                if (skip_clean(page, length)) {
                    cursor += n;
                    continue;
                }
                const auto* full = find(page, kPage);
                if (full) {
                    if (!mapped_pages(page, full, kPage)) { return false; }
                    cursor += n;
                    continue;
                }
            }
            // A sparse mapping or a GPU-owned neighbor forbids widening. Only update the requested bytes.
            const auto limit = cursor + n;
            const auto find_start = plan.prof_buf_find_ticks;
            BatchTimer subpage(plan.profile || plan.diag, plan.prof_buf_subpage_ticks);
            while (cursor < limit) {
                const auto& spans = plan.staged_subpages.entries();
                auto it = spans.end();
                if (!spans.empty() && spans.back().end > cursor) {
                    it = std::lower_bound(spans.begin(), spans.end(), cursor,
                                          [](auto e, uint64_t at) { return e.end <= at; });
                }
                if (it != spans.end() && it->start <= cursor) {
                    has_data = true;
                    cursor = std::min(limit, it->end);
                    continue;
                }
                const auto len = (it == spans.end() ? limit : std::min(limit, it->start)) - cursor;
                // Small writes already erase their own pages at commit.
                if (plan.shadow) {
                    auto& tag = plan.shadow->slot(page >> 16);
                    if (tag.region == page >> 16) { tag.mask &= ~BufferShadow::bit(page); }
                    plan.shadow->shift(plan.shadow->subpage_shifts,
                        plan.staged_subpages.shifted(size_t(it - spans.begin()), cursor, cursor + len),
                        sizeof(OwnedSpans::Interval));
                }
                if (plan.mark_written_page(page)) { plan.erased_pages.push_back(page); }
                if (plan.diag) {
                    ++plan.diag->subpages;
                    plan.diag->subpage_bytes += len;
                }
                const auto* bytes = find(cursor, len);
                // The gap is contained in one page. A failed exact lookup is a
                // sparse hole, so hash and copy zeros without an intermediate copy.
                static constexpr uint8_t zeros[kPage]{};
                if (bytes) { has_data = true; }
                else { bytes = zeros; }
                const bool reusable = !plan.batch_writes.overlaps_gpu_written(cursor, len);
                // An earlier whole-page copy can replace these bytes before
                // subpage copies execute. Capture that decision at stage time.
                const bool check_cache = reusable && !plan.restaged_pages.contains(page);
                if (plan.defer_subpages) {
                    defer_check(plan, plan.deferred_subpages, {cursor, bytes, uint32_t(len), reusable, check_cache});
                } else {
                    BufferPlan::DeferredSubpage s{cursor, bytes, uint32_t(len), reusable, check_cache};
                    if (reusable) { s.computed = asagiri_mem::hash_bytes_128(bytes, len); }
                    if (check_cache) {
                        std::lock_guard lock(digest_mutex_);
                        const auto* prev = subpage_digests_.find(cursor, s.length);
                        if (plan.diag) { s.was_present = prev != nullptr; }
                        s.hit = prev && *prev == s.computed;
                    }
                    if (!finish_subpage(staging_, plan, s, error)) { return false; }
                }
                plan.staged_subpages.mark_gap(size_t(it - spans.begin()), cursor, cursor + len);
                cursor += len;
            }
            // Keep the three reported slices disjoint even for sparse mappings.
            subpage.finish(plan.prof_buf_find_ticks - find_start);
        }
        return true;
    };
    for (; next != entries.end() && next->start < end; ++next) {
        has_data = true;
        if (!copy_until(next->start)) { return false; }
        cursor = std::min(end, next->end);
    }
    if (!copy_until(end)) { return false; }
    if (!has_data) { warn_unmapped(span, role, callbacks, user); }
    remember(whole_page);
    return true;
}

// Both entry points are also called from inline wrappers in other translation units.
template bool BufferCache::stage_slow<>(BufferPlan&, Span, const char*, const asagiri_callbacks&, void*, std::string&);
template bool BufferCache::stage_slow<StageMiss>(BufferPlan&, Span, const char*, const asagiri_callbacks&, void*,
                                                 std::string&, StageMiss);

void BufferCache::defer_pages(BufferPlan& plan, uint64_t address, const uint8_t* bytes, uint64_t length) {
    plan.deferred_runs.push_back({address, bytes, uint32_t(length / kPage)});
    auto remaining = uint32_t(length / kPage);
    while (remaining) {
        if (!plan.hash_chunk_count || plan.hash_chunks[plan.hash_chunk_count - 1]->count == HashChunk::kCap) {
            if (plan.hash_chunk_count == plan.hash_chunks.size()) {
                plan.hash_chunks.push_back(std::make_unique<HashChunk>());
            }
            ++plan.hash_chunk_count;
        }
        auto& chunk = *plan.hash_chunks[plan.hash_chunk_count - 1];
        const auto take = std::min(remaining, uint32_t(HashChunk::kCap) - chunk.count);
        auto* dst = chunk.pages.data() + chunk.count;
        for (uint32_t i = 0; i < take; ++i) {
            dst[i].gva = address;
            dst[i].host = bytes;
            address += kPage;
            bytes += kPage;
        }
        chunk.count += take;
        plan.hash_page_total += take;
        remaining -= take;
        if (chunk.count == HashChunk::kCap && max_threads_ > 1 && queue_job(&chunk) && plan.shadow) {
            ++plan.shadow->publications;
        }
    }
}

bool BufferCache::queue_job(HashJob job) {
    if (workers_.empty()) {
        workers_.reserve(max_threads_ - 1);
        try {
            for (unsigned i = 1; i < max_threads_; ++i) { workers_.emplace_back(&BufferCache::hash_worker, this); }
        } catch (const std::system_error&) {
            max_threads_ = unsigned(workers_.size()) + 1;
            if (workers_.empty()) { return false; } // All work falls back to the submitter.
        }
    }
    bool wake;
    {
        std::lock_guard lock(hash_mutex_);
        pending_jobs_.push_back(job);
        wake = active_workers_ < workers_.size();
    }
    if (wake) { hash_ready_.notify_one(); }
    return true;
}

// The caller holds a shared digest lock and has exclusive use of the chunk.
void BufferCache::compare_page(HashChunk& chunk, size_t i) const {
    auto& page = chunk.pages[i];
    const auto* prev = digests_.find(page.gva);
    page.was_present = prev != nullptr;
    page.changed = !prev || *prev != page.computed;
    auto& mask = i < 64 ? chunk.dirty_lo : chunk.dirty_hi;
    const uint64_t bit = uint64_t{1} << (i & 63);
    if (page.changed) { mask |= bit; }
    else { mask &= ~bit; }
}

// The caller holds the shared digest lock for the entire comparison.
void BufferCache::compare_subpage(BufferPlan::DeferredSubpage& s, uint64_t generation) const {
    const auto* prev = subpage_digests_.find(s.address, s.length);
    s.was_present = prev != nullptr;
    s.hit = prev && *prev == s.computed;
    s.compared_gen = generation;
}

// Both helpers and the stealing submitter release hash_mutex_ before
// entering here. Range jobs only write their own output slots.
void BufferCache::hash_job(HashJob job) {
    switch (job.kind) {
    case HashJob::Kind::PaddedRange:
        for (size_t i = 0; i < job.count; ++i) {
            auto& p = job.padded[i];
            p.computed = asagiri_mem::hash_bytes_128(p.host, p.size);
        }
        break;
    case HashJob::Kind::SubpageRange: {
        for (size_t i = 0; i < job.count; ++i) {
            auto& s = job.subpages[i];
            if (s.reusable) { s.computed = asagiri_mem::hash_bytes_128(s.host, s.length); }
        }
        std::shared_lock lock(digest_mutex_);
        const auto generation = digest_mutation_gen_.load(std::memory_order_relaxed);
        for (size_t i = 0; i < job.count; ++i) {
            auto& s = job.subpages[i];
            if (s.check_cache) { compare_subpage(s, generation); }
        }
        break;
    }
    case HashJob::Kind::Pages: {
        auto& chunk = *job.chunk;
        asagiri_mem::hash_pages_128(chunk.pages.data(), chunk.count);
        chunk.dirty_lo = chunk.dirty_hi = 0;
        std::shared_lock lock(digest_mutex_);
        for (size_t i = 0; i < chunk.count; ++i) {
            if (i + 8 < chunk.count) { digests_.prefetch(chunk.pages[i + 8].gva); }
            compare_page(chunk, i);
        }
        break;
    }
    }
}

void BufferCache::hash_worker() {
    std::unique_lock lock(hash_mutex_);
    for (;;) {
        hash_ready_.wait(lock, [&] { return stopping_ || next_job_ < pending_jobs_.size(); });
        if (stopping_) { return; }
        const auto job = pending_jobs_[next_job_++];
        ++active_workers_;
        lock.unlock();
        hash_job(job);
        lock.lock();
        if (!--active_workers_ && next_job_ == pending_jobs_.size()) { hash_done_.notify_all(); }
    }
}

void BufferCache::drain_hash_workers(bool discard, uint64_t* wait_ticks) noexcept {
    if (workers_.empty()) { return; }
    std::unique_lock lock(hash_mutex_);
    while (!discard && next_job_ < pending_jobs_.size()) {
        const auto job = pending_jobs_[next_job_++];
        lock.unlock();
        hash_job(job);
        lock.lock();
    }
    pending_jobs_.clear();
    next_job_ = 0;
    if (active_workers_) {
        const auto start = wait_ticks ? Profile::fast_now() : 0;
        hash_done_.wait(lock, [&] { return active_workers_ == 0; });
        if (wait_ticks) { *wait_ticks += Profile::fast_now() - start; }
    }
}

static bool padded_changed(const PaddedSlot& slot, uint32_t size, asagiri_mem::Digest128 digest) {
    return !slot.committed_valid || slot.committed_size != size || slot.committed_digest != digest;
}

static bool copy_padded(StagingRing& staging, BufferPlan& plan, uint32_t id, const uint8_t* bytes, uint32_t size,
                        asagiri_mem::Digest128 digest, std::string& error) {
    StagingSlice slice;
    if (!staging.allocate(plan.serial, size, 4, slice, error)) { return false; }
    std::memcpy(slice.mapped, bytes, size);
    plan.padded_uploads.push_back({id, slice, size});
    plan.padded_commits.push_back({id, digest, size});
    if (plan.diag) {
        plan.diag->padded_copy_bytes += size;
        if (plan.shadow) { ++plan.shadow->allocations; plan.shadow->allocated_bytes += size; }
    }
    if (plan.profile) { plan.padded_upload_bytes += size; }
    return true;
}

static void merge_invalidations(std::vector<OwnedSpans::Interval>& dirty) {
    if (dirty.size() > 1) {
        std::sort(dirty.begin(), dirty.end(), [](auto a, auto b) { return a.start < b.start; });
        size_t count = 0;
        for (auto span : dirty) {
            if (count && dirty[count - 1].end >= span.start) {
                dirty[count - 1].end = std::max(dirty[count - 1].end, span.end);
            } else {
                dirty[count++] = span;
            }
        }
        dirty.resize(count);
    }
}

static bool invalidated(const std::vector<OwnedSpans::Interval>& dirty, uint64_t address, uint64_t length = kPage) {
    if (dirty.empty()) { return false; }
    const auto it = std::lower_bound(dirty.begin(), dirty.end(), address,
                                     [](auto e, uint64_t at) { return e.end <= at; });
    return it != dirty.end() && it->start < address + length;
}

bool BufferCache::finalize_stage(BufferPlan& plan, std::string& error) {
    if (!plan.hash_page_total && plan.deferred_subpages.empty() && plan.deferred_padded.empty()) { return true; }
    BatchTimer stage_timer(plan.profile != nullptr, plan.prof_buffer_stage_ticks);
    BatchTimer wait_timer(plan.profile || plan.diag, plan.prof_hash_wait_ticks);

    // Even a failed queue allocation must leave no borrowed plan storage
    // in use when the caller rolls back this submission.
    struct DiscardOnFailure {
        BufferCache* cache;
        ~DiscardOnFailure() { if (cache) { cache->drain_hash_workers(true); } }
    } pending{this};

    const bool profile = plan.profile != nullptr;
    const bool details = profile || plan.shadow;
    uint64_t tail_ticks = 0;
    BatchTimer tail_timer(bool(plan.shadow), tail_ticks);
    // Full chunks were already published by defer_pages.
    constexpr uint32_t kMinTail = 16;
    if (max_threads_ > 1 && plan.hash_chunk_count) {
        auto& tail = *plan.hash_chunks[plan.hash_chunk_count - 1];
        if (tail.count >= kMinTail && tail.count < HashChunk::kCap && queue_job(&tail) && plan.shadow) {
            ++plan.shadow->publications;
        }
    }

    // Measure submitter time only. Charge scheduling or inline hashing
    // to each range type and all stolen work to the drain below.
    auto ranges = [&]<class T>(DeferredChecks<T>& checks, uint64_t& ticks) {
        constexpr auto cap = DeferredChecks<T>::kCap;
        const auto count = checks.size();
        // If the pool failed to start, no early work was accepted.
        const auto first = max_threads_ > 1 ? count - count % cap : 0;
        if (first == count) { return; }
        BatchTimer timer(profile, ticks);
        for (size_t i = first; i < count; i += cap) {
            const auto length = std::min(cap, count - i);
            HashJob job{&checks[i], length};
            if (max_threads_ == 1 || length < kMinTail || !queue_job(job)) { hash_job(job); }
            else if (plan.shadow) { ++plan.shadow->publications; }
        }
    };
    ranges(plan.deferred_padded, plan.prof_fin_pad_hash_ticks);
    ranges(plan.deferred_subpages, plan.prof_fin_subpage_ticks);

    if (plan.shadow) { plan.shadow->tail_ticks += tail_timer.finish(); }
    const auto waited = plan.prof_fin_drain_wait_ticks;
    const bool time_drain = profile || plan.diag;
    BatchTimer drain(time_drain && (plan.hash_chunk_count || !workers_.empty()), plan.prof_fin_drain_work_ticks);
    if (max_threads_ == 1) {
        for (size_t i = 0; i < plan.hash_chunk_count; ++i) {
            hash_job(plan.hash_chunks[i].get());
        }
    } else {
        if (plan.hash_chunk_count) {
            auto& tail = *plan.hash_chunks[plan.hash_chunk_count - 1];
            if (tail.count < kMinTail) { hash_job(&tail); }
        }
        drain_hash_workers(false, time_drain ? &plan.prof_fin_drain_wait_ticks : nullptr);
    }
    drain.finish(plan.prof_fin_drain_wait_ticks - waited);
    // Workers never write diagnostic totals. All queued hashes have now finished.
    if (plan.diag) {
        ++plan.diag->drains;
        plan.diag->page_hash_bytes += plan.hash_page_total * kPage;
    }

    // Only the submitter touches logical slots or staging. Preserve upload
    // order and retain separate comparison and copy timings.
    std::vector<OwnedSpans::Interval> dirty;
    if (!plan.deferred_padded.empty()) {
        BatchTimer timer(details, plan.prof_fin_pad_hash_ticks);
        // A write may follow the early hash. Never hold the digest lock
        // while reading guest bytes or allocating staging storage.
        bool refresh_all;
        {
            std::shared_lock lock(digest_mutex_);
            refresh_all = in_prepare_clear_all_;
            dirty = in_prepare_invalidated_;
        }
        if (refresh_all || !dirty.empty()) {
            merge_invalidations(dirty);
            for (size_t i = 0; i < plan.deferred_padded.size(); ++i) {
                auto& p = plan.deferred_padded[i];
                if (refresh_all || invalidated(dirty, p.address, p.size)) {
                    if (plan.diag) { plan.diag->padded_rehash_bytes += p.size; }
                    hash_job({&p, 1});
                }
            }
            dirty.clear();
        }
        for (size_t i = 0; i < plan.deferred_padded.size(); ++i) {
            auto& p = plan.deferred_padded[i];
            if (plan.diag) { plan.diag->padded_hash_bytes += p.size; }
            p.changed = padded_changed(padded_slots_[p.slot_id], p.size, p.computed);
            if (p.changed) {
                timer.split(plan.prof_fin_pad_copy_ticks);
                if (!copy_padded(*staging_, plan, p.slot_id, p.host, p.size, p.computed, error)) { return false; }
                timer.split(plan.prof_fin_pad_hash_ticks);
            }
        }
    }
    pending.cache = nullptr;
    if (!plan.hash_page_total && plan.deferred_subpages.empty()) { return true; }
    BatchTimer lookup_copy(profile, plan.prof_fin_lookup_copy_ticks);
    BatchTimer part(details, plan.prof_fin_lookup_ticks);
    // Refresh after padded allocation. Writes during that allocation
    // must also invalidate any worker decisions on pages and subpages.
    bool clear_all;
    {
        std::shared_lock lock(digest_mutex_);
        clear_all = in_prepare_clear_all_;
        if (clear_all || !in_prepare_invalidated_.empty()) {
            dirty = in_prepare_invalidated_;
            lock.unlock();
            merge_invalidations(dirty);
            for (size_t i = 0; i < plan.deferred_subpages.size(); ++i) {
                auto& s = plan.deferred_subpages[i];
                if (s.reusable && (clear_all || invalidated(dirty, s.address, s.length))) {
                    // An invalidation can occur between hashing and taking
                    // the worker's shared lock. Recheck changed inputs even
                    // if the worker already observed the new generation.
                    if (plan.diag) { plan.diag->subpage_rehash_bytes += s.length; }
                    const auto refreshed = asagiri_mem::hash_bytes_128(s.host, s.length);
                    if (refreshed != s.computed) { s.compared_gen = 0; }
                    s.computed = refreshed;
                }
            }
            lock.lock();
        }
        const auto generation = digest_mutation_gen_.load(std::memory_order_relaxed);
        for (size_t i = 0; i < plan.deferred_subpages.size(); ++i) {
            auto& s = plan.deferred_subpages[i];
            if (!s.check_cache) {
                if (profile) { ++plan.prof_digest_forced; }
                continue;
            }
            if (s.compared_gen != generation) { compare_subpage(s, generation); }
            if (profile && !s.hit) { ++(s.was_present ? plan.prof_digest_changed : plan.prof_digest_absent); }
        }
    }

    // A notification may have arrived after the worker comparison.
    // Rehash affected bytes too, so commit describes the new upload.
    if (clear_all || !dirty.empty()) {
        for (size_t c = 0; c < plan.hash_chunk_count; ++c) {
            auto& chunk = *plan.hash_chunks[c];
            if (clear_all) {
                if (plan.diag) { plan.diag->page_rehash_bytes += chunk.count * kPage; }
                hash_job(&chunk);
                continue;
            }
            for (size_t i = 0; i < chunk.count; ++i) {
                auto& page = chunk.pages[i];
                if (!invalidated(dirty, page.gva)) { continue; }
                if (plan.diag) { plan.diag->page_rehash_bytes += kPage; }
                page.computed = asagiri_mem::hash_bytes_128(page.host, kPage);
                std::shared_lock lock(digest_mutex_);
                compare_page(chunk, i);
            }
        }
    }
    if (plan.profile) { plan.hash_bytes += plan.hash_page_total * kPage; }
    auto at = [&](size_t index) -> const BufferPlan::HashPageWork& {
        return plan.hash_chunks[index / HashChunk::kCap]->pages[index % HashChunk::kCap];
    };

    part.split(plan.prof_fin_page_copy_ticks);
    // A host mapping is contiguous only within its own run. Stage adjacent dirty pages together.
    size_t idx = 0;
    for (const auto& run : plan.deferred_runs) {
        const size_t end = idx + run.page_count;
        if (plan.shadow) {
            for (size_t i = idx; i < end;) {
                const auto begin = i;
                const bool dirty = at(i++).changed;
                while (i < end && at(i).changed == dirty) { ++i; }
                plan.shadow->run(dirty, i - begin);
            }
        }
        while (idx < end) {
            const auto& chunk = *plan.hash_chunks[idx / HashChunk::kCap];
            const auto mask = (idx & 64) ? chunk.dirty_hi : chunk.dirty_lo;
            // A mapping may end partway through a mask word. Never skip
            // the beginning of the next run, even when this word is clean.
            const auto bits = mask & (~uint64_t{0} << (idx & 63));
            idx = std::min(end, (idx & ~size_t{63}) + std::countr_zero(bits));
            if (!bits || idx == end) { continue; }
            const auto& first = at(idx);
            const auto begin = idx;
            do {
                const auto& page = at(idx);
                if (plan.diag) { ++(page.was_present ? plan.diag->changed : plan.diag->absent); }
                if (profile) { ++(page.was_present ? plan.prof_digest_changed : plan.prof_digest_absent); }
                plan.digests.emplace_back(page.gva, page.computed);
                ++idx;
            } while (idx < end && at(idx).changed);
            const auto bytes = (idx - begin) * kPage;
            if (!copy_upload(staging_, plan, plan.deferred_uploads, first.gva, first.host, bytes, error)) {
                return false;
            }
        }
    }
    part.split(plan.prof_fin_subpage_copy_ticks);
    // upload() emits whole-page runs first, then these spans in capture order.
    for (size_t i = 0; i < plan.deferred_subpages.size(); ++i) {
        if (!finish_subpage(staging_, plan, plan.deferred_subpages[i], error)) { return false; }
    }
    return true;
}

void BufferCache::set_trust_write_notify(bool on) noexcept {
    std::lock_guard lock(digest_mutex_);
    if (on == trust_write_notify_) { return; }
    digest_mutation_gen_.fetch_add(1, std::memory_order_relaxed);
    record_prepare_invalidation_locked(0, UINT64_MAX);
    trust_write_notify_ = on;
    digests_.mark_dirty_range(0, UINT64_MAX);
}

void BufferCache::reset_prepare_locked(bool active) noexcept {
    in_prepare_ = active;
    in_prepare_clear_all_ = false;
    in_prepare_invalidated_.clear();
}

void BufferCache::begin_prepare() {
    std::lock_guard lock(digest_mutex_);
    trust_write_notify_cached_ = trust_write_notify_;
    reset_prepare_locked(true);
}

void BufferCache::end_prepare() noexcept {
    // Abort can happen at any operation after a full chunk was published.
    drain_hash_workers(true);
    std::lock_guard lock(digest_mutex_);
    reset_prepare_locked(false);
}

// A write notification cannot fail after the caller has modified guest memory.
void BufferCache::record_prepare_invalidation_locked(uint64_t address, uint64_t end) noexcept {
    if (!in_prepare_ || in_prepare_clear_all_ || end <= address) { return; }
    if ((address || end != UINT64_MAX) && in_prepare_invalidated_.size() < kMaxPrepareInvalidations) {
        const auto mask = kPage - 1;
        const auto hi = end > UINT64_MAX - mask ? UINT64_MAX : (end + mask) & ~mask;
        try {
            in_prepare_invalidated_.push_back({address & ~mask, hi});
            return;
        } catch (const std::bad_alloc&) {
            // Recheck every page next time if the invalidation log cannot grow.
        }
    }
    in_prepare_clear_all_ = true;
    in_prepare_invalidated_.clear();
}

void BufferCache::invalidate(uint64_t address, uint64_t size) {
    std::lock_guard lock(digest_mutex_);
    digest_mutation_gen_.fetch_add(1, std::memory_order_relaxed);
    const auto end = address + std::min(size, UINT64_MAX - address);
    if (trust_write_notify_) { digests_.mark_dirty_range(address, end); }
    else { digests_.erase_range(address, end); }
    subpage_digests_.erase_range(address, end);
    record_prepare_invalidation_locked(address, end);
}

void BufferCache::erase_digests(uint64_t address, uint64_t size) {
    std::lock_guard lock(digest_mutex_);
    digest_mutation_gen_.fetch_add(1, std::memory_order_relaxed);
    const auto end = size > UINT64_MAX - address ? UINT64_MAX : address + size;
    digests_.erase_range(address, end);
    subpage_digests_.erase_range(address, end);
    record_prepare_invalidation_locked(address, end);
}

void BufferCache::seed_digests(std::span<const PendingDigest> pages, const RangeTable& live) {
    if (pages.empty()) { return; }
    std::lock_guard lock(digest_mutex_);
    digest_mutation_gen_.fetch_add(1, std::memory_order_relaxed);
    for (const auto& p : pages) {
        if (live.matches_gpu_written(p.page, kPage, p.token, p.serial)) {
            subpage_digests_.erase_range(p.page, p.page + kPage);
            digests_.insert_or_assign(p.page, p.digest);
        }
    }
}

void BufferCache::commit_clean_digests(const BufferPlan& plan) {
    if (plan.digests.empty() && plan.reverified_pages.empty() && plan.subpage_digests.empty()) { return; }
    std::lock_guard lock(digest_mutex_);
    digest_mutation_gen_.fetch_add(1, std::memory_order_relaxed);
    // An invalidation during preparation must survive publication of this snapshot.
    auto& dirty = in_prepare_invalidated_;
    merge_invalidations(dirty);
    auto valid = [&](uint64_t page) {
        return !in_prepare_clear_all_ && !invalidated(dirty, page);
    };
    // Large writes bypass written_pages. Keep those pages out of the
    // speculative publication too, including partial edge pages.
    auto read_only = [&](uint64_t page) {
        return !plan.written_pages.contains(page) &&
               (!plan.has_large_write || !plan.batch_writes.overlaps_gpu_written(page, kPage));
    };
    for (const auto& [address, digest] : plan.digests) {
        // The upload replaces old bytes even if an interleaved write
        // prevents publication of the whole-page digest.
        subpage_digests_.erase_range(address, address + kPage);
        if (read_only(address)) { digests_.insert_or_assign(address, digest, trust_write_notify_ && valid(address)); }
    }
    for (const auto& entry : plan.subpage_digests) {
        // Erase even on a mid-prepare invalidation. An older, shorter
        // overlapping span may not have been covered by that notification.
        subpage_digests_.erase_range(entry.address, entry.address + entry.length);
        if (valid(entry.address & ~(kPage - 1)) && !plan.batch_writes.overlaps_gpu_written(entry.address, entry.length)) {
            subpage_digests_.insert(entry);
        }
    }
    if (trust_write_notify_ && !in_prepare_clear_all_) {
        for (auto address : plan.reverified_pages) {
            if (read_only(address) && valid(address)) { digests_.mark_clean(address); }
        }
    }
}

void BufferCache::commit_writes(const BufferPlan& plan) noexcept {
    std::lock_guard lock(digest_mutex_);
    digest_mutation_gen_.fetch_add(1, std::memory_order_relaxed);
    for (auto page : plan.erased_pages) { digests_.erase_range(page, page + kPage); }
    // Only invalidation can use the sorted byte union. The range table and
    // callbacks still consume every writer in its original order.
    uint64_t last_page = UINT64_MAX;
    for (const auto& span : plan.batch_writes.entries()) {
        subpage_digests_.erase_range(span.start, span.end);
        const auto page = (span.end - 1) / kPage;
        if (page != last_page) {
            digests_.erase_range(span.start, span.end);
            last_page = page;
        }
    }
    reset_prepare_locked(false);
}

namespace {
constexpr uint32_t kLookupMask = 2 * kMaxPaddedSlots - 1;
static_assert(std::has_single_bit(kMaxPaddedSlots));

uint32_t padded_home(uint64_t address, uint32_t size) noexcept {
    return ((address ^ std::rotl(uint64_t(size), 31)) * 0x9e3779b185ebca87ull) >>
           (64 - std::countr_one(kLookupMask));
}
} // namespace

uint32_t BufferCache::padded_find(uint64_t address, uint32_t size) const noexcept {
    auto i = padded_home(address, size);
    while (padded_lookup_[i] != UINT32_MAX) {
        const auto& slot = padded_slots_[padded_lookup_[i]];
        if (slot.address == address && slot.size == size) { break; }
        i = (i + 1) & kLookupMask;
    }
    return i;
}

void BufferCache::padded_erase(const PaddedSlot& slot) noexcept {
    auto hole = padded_find(slot.address, slot.size);
    for (auto i = (hole + 1) & kLookupMask; padded_lookup_[i] != UINT32_MAX; i = (i + 1) & kLookupMask) {
        const auto& other = padded_slots_[padded_lookup_[i]];
        const auto home = padded_home(other.address, other.size);
        if (((hole - home) & kLookupMask) < ((i - home) & kLookupMask)) {
            padded_lookup_[hole] = padded_lookup_[i];
            hole = i;
        }
    }
    padded_lookup_[hole] = UINT32_MAX;
}

bool BufferCache::stage_padded_ubo(BufferPlan& plan, Span span, const char* role,
                                   const asagiri_callbacks& callbacks, void* user,
                                   uint32_t& out_slot, uint32_t& out_epoch, std::string& error) {
    out_slot = UINT32_MAX;
    out_epoch = 0;
    if (!vk_ || !vk_->createBuffer) { return true; }
    if (!span.valid() || span.size > kPaddedSlotBytes || !callbacks.memory_find) {
        error = "invalid guest uniform buffer";
        return false;
    }
    const auto size = uint32_t(span.size);
    auto index = padded_find(span.address, size);
    uint32_t id = padded_lookup_[index];
    const bool assign = id == UINT32_MAX;
    if (assign) {
        id = padded_used_;
        if (id == kMaxPaddedSlots) {
            id = padded_clock_;
            while (padded_slots_[id].staged_serial == plan.serial) {
                id = (id + 1) % kMaxPaddedSlots;
                if (id == padded_clock_) { return true; } // Every slot is live in this batch.
            }
        }
    }
    auto& slot = padded_slots_[id];
    if (assign || slot.staged_serial != plan.serial) {
        const auto* bytes = static_cast<const uint8_t*>(callbacks.memory_find(user, span.address, size));
        if (bytes && plan.defer_subpages) {
            defer_check(plan, plan.deferred_padded, {id, span.address, bytes, size, false});
        } else {
            // Sparse reads use shared scratch. Consume it before the next
            // lookup and report errors at the original draw.
            if (!bytes) {
                bool mapped;
                if (!asagiri_mem::copy_from_guest(callbacks, user, span.address, padded_copy_buf_, size, &mapped)) {
                    error = "invalid guest uniform buffer";
                    return false;
                }
                if (!mapped) { warn_unmapped(span, role, callbacks, user); }
                bytes = padded_copy_buf_;
            }
            if (plan.diag) { plan.diag->padded_hash_bytes += size; }
            const auto digest = asagiri_mem::hash_bytes_128(bytes, size);
            if ((assign || padded_changed(slot, size, digest)) &&
                !copy_padded(*staging_, plan, id, bytes, size, digest, error)) { return false; }
        }
        // Log only assignments. Existing keys retain their committed
        // contents until commit, and a rejected serial is never reused.
        if (assign) {
            plan.padded_rollbacks.push_back({id, padded_clock_, slot, id == padded_used_});
            if (id == padded_used_) {
                ++padded_used_;
                slot.epoch = 1;
            } else {
                padded_erase(slot);
                index = padded_find(span.address, size);
                padded_clock_ = (id + 1) % kMaxPaddedSlots;
                if (++slot.epoch == 0) { ++slot.epoch; }
            }
            slot.address = span.address;
            slot.size = size;
            slot.committed_valid = false;
            padded_lookup_[index] = id;
        }
        slot.staged_serial = plan.serial;
    }
    out_slot = id;
    out_epoch = slot.epoch;
    plan.uses_padded_ubo = true;
    plan.padded_slots = padded_used_;
    return true;
}

void BufferCache::commit_padded_ubos(const BufferPlan& plan) noexcept {
    for (const auto& c : plan.padded_commits) {
        auto& slot = padded_slots_[c.slot_id];
        slot.committed_digest = c.digest;
        slot.committed_size = c.size;
        slot.committed_valid = true;
    }
}

void BufferCache::rollback_padded_ubos(const BufferPlan& plan) noexcept {
    for (auto it = plan.padded_rollbacks.rbegin(); it != plan.padded_rollbacks.rend(); ++it) {
        auto& slot = padded_slots_[it->slot_id];
        padded_erase(slot);
        slot = it->previous;
        padded_clock_ = it->prev_clock;
        if (it->was_new_slot) { --padded_used_; }
        else { padded_lookup_[padded_find(slot.address, slot.size)] = it->slot_id; }
    }
}

bool BufferCache::resolve_padded(uint32_t slot_id, VkBuffer& buffer, uint32_t& offset) const {
    if (slot_id >= kMaxPaddedSlots) { return false; }
    const auto& slab = padded_slabs_[slot_id / kPaddedSlotsPerSlab];
    if (!slab) { return false; }
    buffer = slab->buffer;
    offset = (slot_id % kPaddedSlotsPerSlab) * kPaddedSlotBytes;
    return true;
}

Buffer BufferCache::create(uint64_t start, uint64_t end, std::string& error) {
    auto result = std::make_shared<DeviceBuffer>();
    result->device = device_;
    result->vk = vk_;
    result->allocator = allocator_;
    result->destroy_gen = destroy_gen_;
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
    if (result) { plan.pin(result); }
    return result;
}

Buffer BufferCache::resolve(Span span) const {
    return resolve_raw(span) ? regions_[last_resolved_] : Buffer{};
}

const DeviceBuffer* BufferCache::resolve_raw(Span span) const {
    if (!span.valid()) { return {}; }
    const uint64_t end = span.address + span.size;
    if (last_resolved_ < regions_.size()) {
        const auto& last = regions_[last_resolved_];
        if (last->start <= span.address && end <= last->end) { return last.get(); }
    }
    auto it = std::upper_bound(regions_.begin(), regions_.end(), span.address,
                               [](uint64_t address, const Buffer& b) { return address < b->start; });
    if (it == regions_.begin() || (*--it)->end < end) { return {}; }
    last_resolved_ = size_t(it - regions_.begin());
    return it->get();
}

void BufferCache::flush_uploads(VkCommandBuffer cb) {
    if (pending_.empty()) { return; }
    // Destinations are disjoint within this group. Sources are immutable constants or staged data.
    std::sort(pending_.begin(), pending_.end(), [](const PendingCopy& a, const PendingCopy& b) {
        return a.dst == b.dst ? std::less<VkBuffer>{}(a.src, b.src) : std::less<VkBuffer>{}(a.dst, b.dst);
    });
    for (size_t i = 0; i < pending_.size();) {
        const auto& first = pending_[i];
        upload_regions_.clear();
        do {
            upload_regions_.push_back(pending_[i++].copy);
        } while (i < pending_.size() && pending_[i].src == first.src && pending_[i].dst == first.dst);
        vk_->cmdCopyBuffer(cb, first.src, first.dst, uint32_t(upload_regions_.size()), upload_regions_.data());
    }
    pending_.clear();
    destinations_.clear();
    VkMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT |
                            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT |
                            VK_ACCESS_TRANSFER_WRITE_BIT;
    if (vk_->has_transform_feedback) { barrier.dstAccessMask |= VK_ACCESS_TRANSFORM_FEEDBACK_WRITE_BIT_EXT; }
    vk_->cmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_VERTEX_INPUT_BIT |
                            VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                            VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &barrier, 0, nullptr, 0, nullptr);
}

bool BufferCache::upload(BufferPlan& plan, VkCommandBuffer cb, std::string& error, VkBuffer zero_buffer) {
    if (plan.requests.empty() && plan.padded_uploads.empty() && !plan.uses_padded_ubo) { return true; }
    pending_.clear();
    destinations_.clear();
    bool synchronized = !plan.uploads.empty() || !plan.deferred_uploads.empty() || !plan.padded_uploads.empty();
    if (synchronized) { memory_barrier(*vk_, cb); }
    for (const auto& [first, last] : plan.requests) {
        if (auto existing = resolve({first, last - first})) {
            plan.pin(existing);
            continue;
        }
        uint64_t start = first, end = last;
        auto begin = std::lower_bound(regions_.begin(), regions_.end(), start,
                                      [](const Buffer& b, uint64_t at) { return b->start < at; });
        if (begin != regions_.begin() && (*std::prev(begin))->end > start) { --begin; }
        auto stop = begin;
        while (stop != regions_.end() && (*stop)->start < end) {
            start = std::min(start, (*stop)->start);
            end = std::max(end, (*stop)->end);
            ++stop;
        }
        if (!plan.migrated) { plan.original = regions_; plan.migrated = true; }
        auto buffer = create(start, end, error);
        if (!buffer) { return false; }
        if (begin != stop && !synchronized) {
            memory_barrier(*vk_, cb);
            synchronized = true;
        }
        for (auto it = begin; it != stop; ++it) {
            const auto& old = *it;
            plan.pin(old);
            old->evict();
            const VkBufferCopy copy{0, old->start - start, old->end - old->start};
            vk_->cmdCopyBuffer(cb, old->buffer, buffer->buffer, 1, &copy);
        }
        if (begin != stop) { memory_barrier(*vk_, cb); }
        last_resolved_ = SIZE_MAX;
        regions_.insert(regions_.erase(begin, stop), buffer);
        plan.pin(buffer);
    }
    auto emit_upload = [&](const BufferPlan::Upload& upload) {
        // The requests above already pin all destinations after migration.
        const auto* dst = resolve_raw({upload.address, upload.source.size});
        if (!dst) { error = "missing upload destination"; return false; }
        const VkBufferCopy copy{upload.source.offset, upload.address - dst->start, upload.source.size};
        // Only a write or a partial mapping can make a page appear twice.
        const auto end = upload.address + copy.size;
        bool track = plan.has_large_write;
        if (plan.has_fallback && !track) {
            for (auto p = upload.address & ~(kPage - 1); p < end; p += kPage) {
                if (plan.written_pages.contains(p)) { track = true; break; }
            }
        }
        if (plan.has_fallback && track) {
            auto it = std::lower_bound(destinations_.begin(), destinations_.end(), upload.address,
                                       [](Span s, uint64_t at) { return s.address + s.size <= at; });
            if (it != destinations_.end() && it->address < end) {
                flush_uploads(cb);
                it = destinations_.end();
            }
            destinations_.insert(it, {upload.address, copy.size});
        }
        pending_.push_back({upload.source.buffer, dst->buffer, copy});
        return true;
    };
    // A later GPU write may have forced a subpage copy overlapping an earlier deferred page.
    for (const auto& upload : plan.deferred_uploads) {
        if (!emit_upload(upload)) { return false; }
    }
    for (const auto& upload : plan.uploads) {
        if (!emit_upload(upload)) { return false; }
    }
    if (plan.uses_padded_ubo) {
        for (const auto& slab : padded_slabs_) {
            if (slab) { plan.pin(slab); }
        }
    }
    for (const auto& u : plan.padded_uploads) {
        auto& slab = padded_slabs_[u.slot_id / kPaddedSlotsPerSlab];
        if (!slab) {
            slab = create(0, VkDeviceSize(kPaddedSlotsPerSlab) * kPaddedSlotBytes, error);
            if (!slab) { return false; }
            plan.pin(slab);
        }
        const VkDeviceSize offset = (u.slot_id % kPaddedSlotsPerSlab) * kPaddedSlotBytes;
        // The tail beyond the old prefix is already zero. The new prefix and
        // any newly exposed tail are disjoint and share the final copy barrier.
        const auto end = padded_zeroed_[u.slot_id] ? padded_dirty_bytes_[u.slot_id] : kPaddedSlotBytes;
        if (u.valid_size < end) {
            if (!zero_buffer) { error = "missing uniform zero buffer"; return false; }
            pending_.push_back({zero_buffer, slab->buffer, {0, offset + u.valid_size, end - u.valid_size}});
        }
        padded_zeroed_[u.slot_id] = true;
        padded_dirty_bytes_[u.slot_id] = u.valid_size;
        pending_.push_back({u.source.buffer, slab->buffer, {u.source.offset, offset, u.valid_size}});
    }
    flush_uploads(cb);
    return true;
}

void BufferCache::finish(BufferPlan& plan, bool submitted) {
    last_resolved_ = SIZE_MAX;
    if (plan.migrated && !submitted) { regions_.swap(plan.original); }
    plan.original.clear();
}

} // namespace asagiri_res
