// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "object_cache.h"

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
        for (size_t i = 0; i < kinds.size(); ++i) {
            if (kinds[i].attempts()) { emit(names[i], kinds[i]); }
        }
    }
    *this = {};
}

void Cache::notify(const asagiri_object_event& event, bool removed) {
    const auto key = std::pair{event.kind, event.address};
    std::lock_guard<std::mutex> lock(mutex_);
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
        if (counts) { ++counts->invalid; }
        return fail("missing object address or generation");
    }
    if (auto it = out.find(id); it != out.end()) {
        if (counts) { ++counts->snapshot; }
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
            live_.insert_or_assign(key, Entry{id.generation, cached, dependency});
        } else if (counts) { ++counts->publish_reject; }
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
