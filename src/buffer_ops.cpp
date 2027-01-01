// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "buffer_ops.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstring>

namespace asagiri_res {
namespace {

using namespace asagiri_op;

bool fail(std::string& error, const char* reason) {
    error = reason;
    return false;
}

// GM20B's 614.4 MHz timer. Match engines.c's minimum 16 ns increment without overflowing a nanoseconds product.
// The interface has no guest clock callback, so sample monotonic time on the submit thread.
uint64_t ticks(CounterState& state) {
    using namespace std::chrono;
    if (!state.batch_now_ns) {
        state.batch_now_ns = duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
    }
    const uint64_t ns = std::max(state.last_tick_ns + 16, state.batch_now_ns);
    state.last_tick_ns = ns;
    return ns / 625 * 384 + ns % 625 * 384 / 625;
}

void report(CounterState& state, uint32_t type, BufferOp& data) {
    // The single-queue renderer estimates statistics from draws, as in engines.c's non-query fallback.
    constexpr uint32_t kVertices = 2, kMulti = 15, kTimestamp = 16;
    const bool reset = state.reset_mask & (1u << type);
    const uint64_t draws = state.draws - state.reset[type];
    const uint64_t count = type == 0 || type == kTimestamp ? 0 :
                           type == kVertices ? draws * 3 : reset ? draws * 1000 : 1000;
    if (type == kMulti) {
        std::fill_n(data.words, 4, uint32_t(count));
    } else {
        const uint64_t pair[]{count, ticks(state)};
        std::memcpy(data.words, pair, sizeof(pair));
    }
}

template <class T>
const T* descriptor(const asagiri_objects::Snapshot& objects, asagiri_object_kind kind, uint64_t address,
                    uint32_t generation) {
    const auto it = objects.find({kind, address, generation});
    return it != objects.end() && it->second ? std::get_if<T>(it->second.get()) : nullptr;
}

bool event_value(uint64_t address, const CounterState& state, const BufferPlan& plan, const asagiri_callbacks& callbacks,
                 void* user, uint32_t& value, std::string& error) {
    if (!plan.owned.overlaps_gpu_written(address, 4)) {
        return asagiri_mem::copy_from_guest_strict(callbacks, user, address, &value, 4) ||
               fail(error, "SIGNAL_EVENT ADD on unmapped guest word");
    }
    const auto it = state.events.find(address);
    if (it == state.events.end()) {
        return fail(error, "SIGNAL_EVENT ADD depends on an unknown GPU write");
    }
    // A capture or shader write since the cached signal can replace the word.
    for (auto w = plan.writes.rbegin(); w != plan.writes.rend(); ++w) {
        if (w->span.address >= address + 4 || w->span.address + w->span.size <= address) { continue; }
        if (w->span.address != address || w->inline_len != 4 ||
            std::memcmp(w->inline_data.data(), &it->second.value, 4)) {
            return fail(error, "SIGNAL_EVENT ADD depends on an unknown GPU write");
        }
        break;
    }
    value = it->second.value;
    return true;
}

void copy(const VulkanLoader& vk, VkCommandBuffer cb, VkBuffer src, VkDeviceSize from, VkBuffer dst,
          VkDeviceSize to, VkDeviceSize size) {
    const VkBufferCopy region{from, to, size};
    vk.cmdCopyBuffer(cb, src, dst, 1, &region);
}

// vkCmdFillBuffer and vkCmdUpdateBuffer require aligned destinations. A byte-granular copy from a tiny
// transfer buffer keeps neighboring GPU-written bytes intact, without sampling stale guest memory.
bool fill(const VulkanLoader& vk, VkCommandBuffer cb, BufferCache& cache, BufferPlan& plan, VkBuffer dst,
          VkDeviceSize offset, VkDeviceSize size, uint32_t value, std::string& error) {
    const auto head = std::min(size, (4 - (offset & 3)) & VkDeviceSize{3});
    const auto tail = (size - head) & 3;
    const auto middle = size - head - tail;
    const auto aligned = std::rotr(value, int(head * 8));
    if (head || tail) {
        const auto tmp = cache.scratch(plan, 8, error);
        if (!tmp) { return false; }
        const uint32_t ends[]{value, aligned};
        vk.cmdUpdateBuffer(cb, tmp->buffer, 0, sizeof(ends), ends);
        memory_barrier(vk, cb);
        if (head) { copy(vk, cb, tmp->buffer, 0, dst, offset, head); }
        if (tail) { copy(vk, cb, tmp->buffer, 4, dst, offset + head + middle, tail); }
    }
    if (middle) { vk.cmdFillBuffer(cb, dst, offset + head, middle, aligned); }
    return true;
}

bool finish_write(uint32_t code, CounterState& counters, const BufferOp& data, BufferPlan& plan,
                  const void* bytes, std::string& error) {
    // Value reports and events can signal GPU completion even when their bytes are known.
    const bool immediate = code == kNvnOpReportCounter || code == kNvnOpClearBuffer ||
                           code == kNvnOpUpdateUniform;
    if (!(bytes ? plan.write_inline(data.dst, bytes, error, immediate) : plan.write(data.dst, error))) {
        return false;
    }
    // Invalidate any overlapping event shadow, even when another operation has the same submission serial.
    auto& events = counters.events;
    if (!events.empty()) {
        const auto begin = events.lower_bound(data.dst.address > 3 ? data.dst.address - 3 : 0);
        events.erase(begin, events.lower_bound(data.dst.address + data.dst.size));
    }
    if (code == kNvnOpSignalEvent) { events[data.dst.address] = {plan.sync_token, data.words[0]}; }
    return true;
}

bool record_update(VkBuffer dst, VkDeviceSize offset, VkDeviceSize size, const uint32_t* words,
                   BufferCache& cache, BufferPlan& plan, const VulkanLoader& vk, VkCommandBuffer cb, std::string& error) {
    if (offset & 3) {
        const auto tmp = cache.scratch(plan, size, error);
        if (!tmp) { return false; }
        vk.cmdUpdateBuffer(cb, tmp->buffer, 0, size, words);
        memory_barrier(vk, cb);
        copy(vk, cb, tmp->buffer, 0, dst, offset, size);
    } else {
        vk.cmdUpdateBuffer(cb, dst, offset, size, words);
    }
    return true;
}

} // namespace

bool prepare_counter(const CompactOp& op, CounterState& counters, BufferOp& data, BufferPlan& plan, std::string& error) {
    switch (op.code) {
        case kNvnOpReportCounter: {
            const auto& r = op.copy_inline<ReportCounter>();
            if (r.type >= counters.reset.size()) { return fail(error, "invalid report type"); }
            data.dst = {r.address, 16};
            report(counters, r.type, data);
            break;
        }
        case kNvnOpResetCounter: {
            auto type = op.copy_inline<ResetCounter>().type;
            if (type >= counters.reset.size()) { return fail(error, "invalid counter reset type"); }
            // Reset selectors 0, 1 and 16 all issue CLEAR_REPORT_ZPASS_PIXEL_COUNT.
            if (!type || type == 16) { type = 1; }
            counters.reset[type] = counters.draws;
            counters.reset_mask |= 1u << type;
            return true;
        }
        case kNvnOpReportValue: {
            const auto& r = op.copy_inline<ReportValue>();
            data.dst = {r.address, 4};
            data.words[0] = r.value;
            break;
        }
        default: return fail(error, "unsupported buffer operation");
    }
    return finish_write(op.code, counters, data, plan, data.words, error);
}

bool record_report(const BufferOp& data, BufferCache& cache, BufferPlan& plan,
                   const VulkanLoader& vk, VkCommandBuffer cb, std::string& error) {
    const auto* dst = cache.resolve_raw(data.dst);
    if (!dst) { return fail(error, "missing buffer operation destination"); }
    return record_update(dst->buffer, data.dst.address - dst->start, data.dst.size, data.words, cache, plan, vk, cb, error);
}

bool prepare_buffer_op(const DecodedOp& op, CounterState& counters, BufferOp& data, BufferCache& cache,
                       BufferPlan& plan, const asagiri_objects::Snapshot& objects, const asagiri_callbacks& callbacks,
                       void* user, std::string& error) {
    data = {};
    const void* bytes = nullptr;
    uint8_t pattern[kRangeInlineMaxBytes];
    switch (op.code) {
        case kNvnOpSignalEvent: {
            const auto& s = std::get<SignalEvent>(op.value);
            const auto* d = descriptor<asagiri_event_desc>(objects, ASAGIRI_OBJECT_EVENT, s.event, s.generation);
            if (!d || !d->gpu_address || d->gpu_address > UINT64_MAX - 4 || s.mode > 1) {
                return fail(error, "invalid SIGNAL_EVENT object, address or mode");
            }
            uint32_t old = 0;
            if (s.mode == 1 && !event_value(d->gpu_address, counters, plan, callbacks, user, old, error)) {
                return false;
            }
            data.dst = {d->gpu_address, 4};
            data.words[0] = old + s.value;
            bytes = data.words;
            break;
        }
        case kNvnOpWaitEvent: {
            const auto& w = std::get<WaitEvent>(op.value);
            // nvn_native's single queue proceeds even if an external signal has not arrived. Order any prior writes.
            if (w.mode > 1 || !descriptor<asagiri_event_desc>(objects, ASAGIRI_OBJECT_EVENT, w.event, w.generation)) {
                return fail(error, "invalid WAIT_EVENT object or mode");
            }
            return true;
        }
        case kNvnOpFenceSync: {
            const auto& f = std::get<FenceSync>(op.value);
            // The engine owns sync serials, FLUSH_FOR_CPU and completion signaling at the submission fence.
            if (f.condition || (f.flags & ~1u) ||
                !descriptor<asagiri_sync_desc>(objects, ASAGIRI_OBJECT_SYNC, f.sync, f.generation)) {
                return fail(error, "invalid FENCE_SYNC object or condition");
            }
            return true;
        }
        case kNvnOpWaitSync: {
            const auto& w = std::get<WaitSync>(op.value);
            return descriptor<asagiri_sync_desc>(objects, ASAGIRI_OBJECT_SYNC, w.sync, w.generation) ||
                   fail(error, "invalid WAIT_SYNC object");
        }
        case kNvnOpCopyBuffer: {
            const auto& c = std::get<CopyBuffer>(op.value);
            if (!c.size || c.src == c.dst) { return true; }
            if (!cache.stage(plan, {c.src, c.size}, "copy source", callbacks, user, error)) { return false; }
            data.dst = {c.dst, c.size};
            break;
        }
        case kNvnOpClearBuffer: {
            const auto& c = std::get<ClearBuffer>(op.value);
            if (!c.size) { return true; }
            data.dst = {c.dst, c.size};
            if (c.size <= kRangeInlineMaxBytes) {
                uint8_t word[4];
                std::memcpy(word, &c.value, sizeof(word));
                for (size_t i = 0; i < c.size; ++i) { pattern[i] = word[i & 3]; }
                bytes = pattern;
            }
            break;
        }
        case kNvnOpUpdateUniform: {
            const auto& u = std::get<UpdateUniform>(op.value);
            if (!u.words) { return true; }
            if (u.words > kMaxUpdateUniformWords || u.address > UINT64_MAX - u.offset) {
                return fail(error, "invalid UPDATE_UNIFORM range");
            }
            data.dst = {u.address + u.offset, uint64_t(u.words) * 4};
            if (data.dst.size <= kRangeInlineMaxBytes) { bytes = u.data; }
            break;
        }
        default: return fail(error, "unsupported buffer operation");
    }
    return finish_write(op.code, counters, data, plan, bytes, error);
}

bool record_buffer_op(const DecodedOp& op, BufferOp& data, BufferCache& cache, BufferPlan& plan,
                      const VulkanLoader& vk, VkCommandBuffer cb, std::string& error) {
    if (op.code == kNvnOpFenceSync || op.code == kNvnOpWaitSync || op.code == kNvnOpWaitEvent) {
        memory_barrier(vk, cb);
        return true;
    }
    const auto size = data.dst.size;
    if (!size) { return true; }
    const auto dst = cache.resolve_raw(data.dst);
    if (!dst) { return fail(error, "missing buffer operation destination"); }
    const auto offset = data.dst.address - dst->start;
    if (op.code == kNvnOpCopyBuffer) {
        const auto& c = std::get<CopyBuffer>(op.value);
        const auto src = cache.resolve_raw({c.src, size});
        if (!src) { return fail(error, "missing copy source"); }
        const auto from = c.src - src->start;
        if (src == dst && from < offset + size && offset < from + size) {
            const auto tmp = cache.scratch(plan, size, error);
            if (!tmp) { return false; }
            copy(vk, cb, src->buffer, from, tmp->buffer, 0, size);
            memory_barrier(vk, cb);
            copy(vk, cb, tmp->buffer, 0, dst->buffer, offset, size);
        } else {
            copy(vk, cb, src->buffer, from, dst->buffer, offset, size);
        }
    } else if (op.code == kNvnOpClearBuffer) {
        const auto value = std::get<ClearBuffer>(op.value).value;
        if (!fill(vk, cb, cache, plan, dst->buffer, offset, size, value, error)) { return false; }
    } else {
        const auto* words = op.code == kNvnOpUpdateUniform ? std::get<UpdateUniform>(op.value).data : data.words;
        return record_update(dst->buffer, offset, size, words, cache, plan, vk, cb, error);
    }
    return true;
}

} // namespace asagiri_res
