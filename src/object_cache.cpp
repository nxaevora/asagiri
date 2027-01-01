// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "object_cache.h"
#include "pin_epoch.h"

#include <cinttypes>
#include <cstdio>
#include <cstring>

namespace {

bool has_backing_pool(const asagiri_objects::Payload& payload) {
    if (auto* texture = std::get_if<asagiri_texture_desc>(&payload)) { return texture->pool != 0; }
    if (auto* pool = std::get_if<asagiri_pool_desc>(&payload)) { return pool->memory_pool != 0; }
    if (auto* event = std::get_if<asagiri_event_desc>(&payload)) { return event->pool != 0; }
    return false;
}

template <typename T>
const char* copy_payload(const asagiri_object_desc& desc, asagiri_objects::Payload& out) {
    if (desc.data_size != sizeof(T)) { return "object data_size mismatch"; }
    T& value = out.emplace<T>();
    std::memcpy(&value, desc.data, sizeof(value));
    if (value.size != sizeof(T) || value.version != ASAGIRI_INTERFACE_VERSION) {
        return "invalid object payload header";
    }
    return nullptr;
}

const char* copy_descriptor(const asagiri_object_desc& desc, asagiri_objects::Payload& out) {
    if (desc.size != sizeof(desc) || desc.version != ASAGIRI_INTERFACE_VERSION) { return "invalid object desc header"; }
    if (!desc.data) { return "object data is NULL"; }
    switch (desc.kind) {
        case ASAGIRI_OBJECT_TEXTURE: return copy_payload<asagiri_texture_desc>(desc, out);
        case ASAGIRI_OBJECT_POOL: return copy_payload<asagiri_pool_desc>(desc, out);
        case ASAGIRI_OBJECT_PROGRAM: return copy_payload<asagiri_program_desc>(desc, out);
        case ASAGIRI_OBJECT_EVENT: return copy_payload<asagiri_event_desc>(desc, out);
        case ASAGIRI_OBJECT_SYNC: return copy_payload<asagiri_sync_desc>(desc, out);
    }
    return "invalid object desc kind";
}

} // namespace

extern "C" const char* asagiri_validate_object_desc(const asagiri_object_desc* desc) {
    asagiri_objects::Payload copy;
    return desc ? copy_descriptor(*desc, copy) : "object desc is NULL";
}

namespace asagiri_objects {

Cache::Cache() = default;
Cache::~Cache() = default;

bool Cache::enable_epochs() noexcept {
    epochs_.reset(new (std::nothrow) PinEpochStudy);
    return bool(epochs_);
}

void Cache::begin_epochs(PinDiag& diag) noexcept {
    auto& w = *epochs_;
    w.active = &diag;
    for (auto& kind : diag.kinds) { kind.study = &w; }
    w.membership.reset();
    auto& s = diag.epochs;
    std::lock_guard lock(mutex_);
    s.start = w.live_epoch.load(std::memory_order_acquire);
    if (w.owner && w.trained_epoch == s.start && s.start) {
        s.available = 1;
        diag.lease = w.owner;
        ++w.leases[w.owner].refs;
    }
}

void Cache::seal_epochs(PinDiag& diag, const Snapshot& snapshot, bool accepted) noexcept {
    auto& w = *epochs_;
    auto& s = diag.epochs;
    w.active = nullptr;
    PinCounts all;
    for (auto& kind : diag.kinds) {
        kind.study = nullptr;
        all.add(kind);
    }
    s.keys = snapshot.size();
    s.mismatch += !all.reconciled() || all.attempts() != diag.sequence ||
                  all.attempts() != all.hit + s.cold + s.admitted + s.member + s.fallback + s.stopped;
    const bool verified = accepted && !s.mismatch && !all.failure && !all.lookup && !all.invalid &&
                          !all.program_reject && !all.publish_reject && all.live == snapshot.size();
    // After a miss, wait for a new ordinary batch to train. Never learn
    // from the fallback suffix or from a map populated by callbacks.
    bool built = false;
    if (verified && !s.available && !snapshot.empty() && s.start &&
        w.live_epoch.load(std::memory_order_acquire) == s.start) {
        const auto start = PinEpochStudy::Clock::now();
        built = w.build(snapshot);
        s.build_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(PinEpochStudy::Clock::now() - start).count();
        s.overflow = !built;
    }
    std::lock_guard lock(mutex_);
    ++w.mutations.sealed;
    s.end = w.live_epoch.load(std::memory_order_acquire);
    s.stable = s.end && s.start == s.end;
    s.full = verified && s.stable && s.available && !s.fallback && s.admitted;
    if (w.owner && (w.trained_epoch != s.end || (accepted && s.fallback))) {
        const auto start = PinEpochStudy::Clock::now();
        w.release(std::exchange(w.owner, 0));
        s.drop_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(PinEpochStudy::Clock::now() - start).count();
    }
    if (built && s.stable) {
        for (uint8_t i = 1; i < w.leases.size(); ++i) {
            if (w.leases[i].refs) { continue; }
            w.owner = i;
            w.trained_epoch = s.end;
            w.leases[i] = {sizeof(w.keys) + sizeof(w.index) +
                           s.keys * (sizeof(Payload) + sizeof(std::shared_ptr<const Payload>)), 1};
            w.retained += w.leases[i].bytes;
            s.trained = 1;
            break;
        }
        if (!w.owner) { ++s.lost; }
    }
    if (!accepted) { w.release(std::exchange(diag.lease, 0)); }
    s.skipped = !s.available && !s.trained;
    s.peak_bytes = w.retained;
}

void Cache::retire_epochs(const PinDiag& diag, bool completed) noexcept {
    std::lock_guard lock(mutex_);
    if (completed) { epochs_->release(diag.lease); }
    else { ++epochs_->mutations.abandoned; }
}

// Mutation totals use completion-window boundaries, including events between
// batches and after the last submission. Never call the logger under mutex_.
void Cache::flush_mutations(asagiri_log_fn log, void* user) {
    PinEpochStudy::Mutations m;
    uint64_t epoch, retained;
    {
        std::lock_guard lock(mutex_);
        m = std::exchange(epochs_->mutations, {});
        epoch = epochs_->live_epoch.load(std::memory_order_acquire);
        retained = epochs_->retained;
    }
    uint64_t total = 0;
    for (auto n : m.notify) { total += n; }
    if (!log || !(m.sealed || total || m.published || m.rejected || m.abandoned || m.lost)) { return; }
    char line[768];
    std::snprintf(line, sizeof(line),
        "asagiri-w26-mutations live_epoch=%" PRIu64 " sealed=%" PRIu64 " notify=%" PRIu64 " texture=%" PRIu64
        " pool=%" PRIu64 " program=%" PRIu64 " event=%" PRIu64 " sync=%" PRIu64 " removed=%" PRIu64
        " published=%" PRIu64 " replaced=%" PRIu64 " publish_reject=%" PRIu64 " abandoned=%" PRIu64
        " retained_bytes_est=%" PRIu64 " lost=%" PRIu64,
        epoch, m.sealed, total, m.notify[0], m.notify[1], m.notify[2], m.notify[3], m.notify[4], m.removed,
        m.published, m.replaced, m.rejected, m.abandoned, retained, m.lost);
    log(user, ASAGIRI_LOG_INFO, line);
}

void EpochStats::add(const EpochStats& s) {
    if (!start) { start = s.start; }
    end = s.end;
    stable += s.stable;
    available += s.available;
    full += s.full;
    trained += s.trained;
    skipped += s.skipped;
    overflow += s.overflow;
    lost += s.lost;
    admitted += s.admitted;
    member += s.member;
    fallback += s.fallback;
    stopped += s.stopped;
    cold += s.cold;
    stale += s.stale;
    missing += s.missing;
    mismatch += s.mismatch;
    first_sum += s.first_sum;
    if (s.first_min && (!first_min || first_min > s.first_min)) { first_min = s.first_min; }
    first_max = std::max(first_max, s.first_max);
    keys += s.keys;
    peak_bytes = std::max(peak_bytes, s.peak_bytes);
    build_ns += s.build_ns;
    drop_ns += s.drop_ns;
}

void EpochStats::emit(asagiri_log_fn log, void* user, bool rejected, uint64_t batches, uint64_t frames) const {
    char line[1536];
    std::snprintf(line, sizeof(line),
        "asagiri-w26-pin-epoch rejected=%d batches=%" PRIu64 " frames=%" PRIu64 " start=%" PRIu64
        " end=%" PRIu64 " stable=%" PRIu64 " available=%" PRIu64 " full=%" PRIu64 " trained=%" PRIu64
        " train_skip=%" PRIu64 " overflow=%" PRIu64 " keys=%" PRIu64 " view_hit=%" PRIu64
        " member_hit=%" PRIu64 " cold=%" PRIu64 " fallback=%" PRIu64 " stale=%" PRIu64
        " missing=%" PRIu64 " stopped=%" PRIu64 " first_sum=%" PRIu64 " first_min=%" PRIu64
        " first_max=%" PRIu64 " peak_bytes_est=%" PRIu64 " build_ns=%" PRIu64 " drop_ns=%" PRIu64
        " mismatches=%" PRIu64 " lost=%" PRIu64,
        int(rejected), batches, frames, start, end, stable, available, full, trained, skipped, overflow, keys,
        admitted, member, cold, fallback, stale, missing, stopped, first_sum, first_min, first_max,
        peak_bytes, build_ns, drop_ns, mismatch, lost);
    log(user, ASAGIRI_LOG_INFO, line);
}

void Cache::lost_epochs() noexcept {
    std::lock_guard lock(mutex_);
    ++epochs_->mutations.lost;
}

void PinCounts::add(const PinCounts& o) {
    hit += o.hit;
    empty += o.empty;
    replacement += o.replacement;
    stale += o.stale;
    bypass += o.bypass;
    snapshot += o.snapshot;
    live += o.live;
    lookup += o.lookup;
    invalid += o.invalid;
    failure += o.failure;
    generation_reject += o.generation_reject;
    pool_reject += o.pool_reject;
    publish_reject += o.publish_reject;
    program_reject += o.program_reject;
    replaced_snapshot += o.replaced_snapshot;
    recent += o.recent;
    medium_gap += o.medium_gap;
    long_gap += o.long_gap;
}

void PinWindow::add(const PinDiag& diag, bool last) {
    ++batches;
    frames += last;
    if (diag.epochs.start || diag.epochs.skipped) {
        if (!epochs) { epochs.emplace(); }
        epochs->add(diag.epochs);
    }
    for (size_t i = 0; i < kinds.size(); ++i) {
        kinds[i].add(diag.kinds[i]);
        mismatches += !diag.kinds[i].reconciled();
    }
}

void PinWindow::flush(asagiri_log_fn log, void* user, bool rejected) {
    if (!batches) { return; }
    if (log) {
        static constexpr const char* names[]{"texture", "pool", "program", "event", "sync"};
        static_assert(std::size(names) == std::tuple_size_v<PinKinds>);
        auto emit = [&](const char* kind, const PinCounts& c) {
            char line[1024];
            std::snprintf(line, sizeof(line),
                "asagiri-w26-pin kind=%s rejected=%d batches=%" PRIu64 " frames=%" PRIu64 " mismatches=%" PRIu64
                " attempts=%" PRIu64 " outer_hit=%" PRIu64 " empty=%" PRIu64 " replacement=%" PRIu64
                " stale_epoch=%" PRIu64 " bypass=%" PRIu64 " snapshot_hit=%" PRIu64 " live_hit=%" PRIu64
                " lookup=%" PRIu64 " invalid=%" PRIu64 " failure=%" PRIu64 " revision_reject=%" PRIu64
                " generation_reject=%" PRIu64 " pool_reject=%" PRIu64 " publish_reject=%" PRIu64
                " program_reject=%" PRIu64 " replaced_snapshot=%" PRIu64 " victim_le8=%" PRIu64
                " victim_9_64=%" PRIu64 " victim_gt64=%" PRIu64,
                kind, int(rejected), batches, frames, mismatches, c.attempts(), c.hit, c.empty, c.replacement,
                c.stale, c.bypass, c.snapshot, c.live, c.lookup, c.invalid, c.failure,
                c.pool_reject + c.publish_reject + c.program_reject, c.generation_reject, c.pool_reject,
                c.publish_reject, c.program_reject, c.replaced_snapshot, c.recent, c.medium_gap, c.long_gap);
            log(user, ASAGIRI_LOG_INFO, line);
        };
        PinCounts all;
        for (const auto& c : kinds) { all.add(c); }
        emit("all", all);
        if (epochs) { epochs->emit(log, user, rejected, batches, frames); }
        for (size_t i = 0; i < kinds.size(); ++i) {
            if (kinds[i].attempts()) { emit(names[i], kinds[i]); }
        }
    }
    *this = {};
}

void Cache::notify(const asagiri_object_event& event, bool removed) {
    const auto key = std::pair{event.kind, event.address};
    std::lock_guard<std::mutex> lock(mutex_);
    if (epochs_) {
        epochs_->advance();
        if (size_t(event.kind) < epochs_->mutations.notify.size()) { ++epochs_->mutations.notify[event.kind]; }
        else { ++epochs_->mutations.lost; }
        epochs_->mutations.removed += removed;
    }
    ++revision_;
    // v3 merges all pool kinds in notifications. Recheck dependent descriptors lazily.
    if (event.kind == ASAGIRI_OBJECT_POOL) { ++pool_revision_; }
    if (removed) {
        live_.erase(key);
    } else {
        // Even a same-generation change can update descriptor contents.
        live_.insert_or_assign(key, Entry{event.generation, nullptr});
    }
}

size_t Cache::size() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return live_.size();
}

const char* Cache::pin(Identity id, const asagiri_callbacks& callbacks, void* user, Snapshot& out,
                       const Payload** result, PinCounts* counts) {
    auto fail = [&](const char* reason) {
        if (counts) { ++counts->failure; }
        return reason;
    };
    if (!id.address || !id.generation) {
        if (counts) {
            ++counts->invalid;
            if (counts->study) { counts->study->observe(id, PinEpochStudy::Source::Invalid); }
        }
        return fail("missing object address or generation");
    }
    if (auto it = out.find(id); it != out.end()) {
        if (counts) {
            ++counts->snapshot;
            if (counts->study) { counts->study->observe(id, PinEpochStudy::Source::SnapshotHit); }
        }
        if (result) { *result = it->second.get(); }
        return nullptr;
    }
    const auto key = std::pair{id.kind, id.address};
    uint64_t revision;
    std::shared_ptr<const Payload> cached;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto it = live_.find(key);
        if (it != live_.end() && it->second.generation == id.generation &&
            (!it->second.pool_revision || it->second.pool_revision == pool_revision_)) {
            cached = it->second.payload;
        } else if (counts && it != live_.end()) {
            ++(it->second.generation != id.generation ? counts->generation_reject : counts->pool_reject);
        }
        if (counts && counts->study) {
            using Source = PinEpochStudy::Source;
            counts->study->observe(id, cached ? Source::Live : Source::Lookup);
        }
        revision = revision_;
    }
    if (counts) { ++(cached ? counts->live : counts->lookup); }
    if (!cached) {
        asagiri_object_desc desc{};
        desc.size = sizeof(desc);
        desc.version = ASAGIRI_INTERFACE_VERSION;
        if (!callbacks.object_find(user, id.address, id.generation, &desc)) { return fail("object_find failed"); }
        if (desc.kind != id.kind) { return fail("object_find returned a different kind"); }
        auto payload = std::make_shared<Payload>();
        if (const char* error = copy_descriptor(desc, *payload)) { return fail(error); }
        cached = std::move(payload);
        // A racing change/removal must not be undone by publishing an older engine snapshot.
        std::lock_guard<std::mutex> lock(mutex_);
        if (revision == revision_) {
            const uint64_t dependency = has_backing_pool(*cached) ? pool_revision_ : 0;
            if (epochs_) { epochs_->advance(); }
            const auto result = live_.insert_or_assign(key, Entry{id.generation, cached, dependency});
            if (epochs_) {
                ++epochs_->mutations.published;
                epochs_->mutations.replaced += !result.second;
            }
        } else {
            if (epochs_) { ++epochs_->mutations.rejected; }
            if (counts) { ++counts->publish_reject; }
        }
    }
    const auto it = out.emplace(id, std::move(cached)).first;
    if (result) { *result = it->second.get(); }
    return nullptr;
}

const char* Cache::capture(const asagiri_op::DecodedOp& op, const asagiri_callbacks& callbacks, void* user,
                           Snapshot& out) {
    using namespace asagiri_op;
    auto texture = [&](const Target& target) -> const char* {
        if (!target.texture) { return nullptr; }
        return pin({ASAGIRI_OBJECT_TEXTURE, target.texture, target.generation}, callbacks, user, out);
    };
    switch (op.code) {
        case kNvnOpSetTexturePool:
        case kNvnOpSetSamplerPool: {
            const auto& pool = std::get<Pool>(op.value);
            const Identity id{ASAGIRI_OBJECT_POOL, pool.pool, pool.generation};
            if (const char* error = pin(id, callbacks, user, out)) { return error; }
            const auto kind = op.code == kNvnOpSetTexturePool ? ASAGIRI_POOL_TEXTURE : ASAGIRI_POOL_SAMPLER;
            const auto& desc = std::get<asagiri_pool_desc>(*out.at(id));
            return desc.pool_kind == kind ? nullptr : "descriptor pool kind mismatch";
        }
        case kNvnOpSetRenderTargets: {
            const auto& targets = std::get<RenderTargets>(op.value);
            for (uint32_t i = 0; i < targets.count; ++i) {
                if (const char* error = texture(targets.color[i])) { return error; }
            }
            return texture(targets.depth);
        }
        case kNvnOpBindTexture: {
            const auto& bind = std::get<BindTexture>(op.value);
            if (!bind.has_native || !bind.resolved) { return nullptr; }
            return pin({ASAGIRI_OBJECT_TEXTURE, bind.texture, bind.generation}, callbacks, user, out);
        }
        case kNvnOpBindProgram: {
            const auto& bind = std::get<BindProgram>(op.value);
            if (!bind.program && !bind.program_mask) { return nullptr; }
            const Identity id{ASAGIRI_OBJECT_PROGRAM, bind.program, bind.generation};
            if (const char* error = pin(id, callbacks, user, out)) { return error; }
            const auto& desc = std::get<asagiri_program_desc>(*out.at(id));
            // SetShaders can replace the program contents without changing its object generation.
            if (desc.set_ns != bind.set_ns || desc.stage_mask != bind.program_mask) {
                return "recorded program revision or stage mask mismatch";
            }
            return nullptr;
        }
        case kNvnOpClearTexture: return texture(std::get<ClearTexture>(op.value).target);
        case kNvnOpCopyBufferTexture: return texture(std::get<CopyBufferTexture>(op.value).target);
        case kNvnOpCopyTexture: {
            const auto& copy = std::get<CopyTexture>(op.value);
            if (const char* error = texture(copy.src)) { return error; }
            return texture(copy.dst);
        }
        case kNvnOpDownsample: {
            const auto& down = std::get<Downsample>(op.value);
            if (const char* error = texture(down.src)) { return error; }
            return texture(down.dst);
        }
        case kNvnOpSignalEvent: {
            const auto& signal = std::get<SignalEvent>(op.value);
            return pin({ASAGIRI_OBJECT_EVENT, signal.event, signal.generation}, callbacks, user, out);
        }
        case kNvnOpWaitEvent: {
            const auto& wait = std::get<WaitEvent>(op.value);
            return pin({ASAGIRI_OBJECT_EVENT, wait.event, wait.generation}, callbacks, user, out);
        }
        case kNvnOpFenceSync: {
            const auto& fence = std::get<FenceSync>(op.value);
            return pin({ASAGIRI_OBJECT_SYNC, fence.sync, fence.generation}, callbacks, user, out);
        }
        case kNvnOpWaitSync: {
            const auto& wait = std::get<WaitSync>(op.value);
            return pin({ASAGIRI_OBJECT_SYNC, wait.sync, wait.generation}, callbacks, user, out);
        }
        default: return nullptr;
    }
}

} // namespace asagiri_objects
