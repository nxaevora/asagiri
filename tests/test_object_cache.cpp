// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "object_cache.h"
#include "pin_epoch.h"

#include <string>
#include <thread>

#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <utility>

namespace op = asagiri_op;
using asagiri_objects::Cache;
using asagiri_objects::Identity;
using asagiri_objects::Snapshot;

namespace {

void check(bool ok, const char* what) {
    if (ok) { return; }
    std::fprintf(stderr, "object cache: %s\n", what);
    std::exit(1);
}

template <typename T> const T& payload(const Snapshot& snapshot, Identity id) {
    check(snapshot.contains(id), "missing snapshot identity");
    const auto* value = std::get_if<T>(snapshot.at(id).get());
    check(value != nullptr, "wrong snapshot payload type");
    return *value;
}

struct Fixture {
    Cache cache;
    std::map<std::pair<uint64_t, uint64_t>, asagiri_object_desc> engine;
    size_t lookups = 0;
    enum class DuringFind { None, Change, Remove } during_find = DuringFind::None;

    template <typename T> asagiri_object_desc& add(Identity id, T& data) {
        data.size = sizeof(data);
        data.version = ASAGIRI_INTERFACE_VERSION;
        auto& desc = engine[{id.address, id.generation}];
        desc = {sizeof(desc), ASAGIRI_INTERFACE_VERSION, id.kind, &data, sizeof(data)};
        return desc;
    }

    void notify(Identity id, bool removed = false) {
        cache.notify({sizeof(asagiri_object_event), ASAGIRI_INTERFACE_VERSION, id.kind, id.address, id.generation},
                     removed);
    }

    static bool find(void* user, uint64_t address, uint64_t generation, asagiri_object_desc* out) {
        auto& f = *static_cast<Fixture*>(user);
        ++f.lookups;
        check(out && out->size == sizeof(*out) && out->version == ASAGIRI_INTERFACE_VERSION, "bad lookup header");
        const auto it = f.engine.find({address, generation});
        if (it == f.engine.end()) { return false; }
        *out = it->second;
        const auto action = std::exchange(f.during_find, DuringFind::None);
        if (action != DuringFind::None) { f.notify({out->kind, address, generation}, action == DuringFind::Remove); }
        return true;
    }

    bool capture(Snapshot& snapshot, const op::DecodedOp& command) {
        asagiri_callbacks callbacks{};
        callbacks.object_find = find;
        return cache.capture(command, callbacks, this, snapshot) == nullptr;
    }
};

void test_epoch_replay() {
    using namespace asagiri_objects;
    Fixture f;
    check(f.cache.enable_epochs(), "study allocation");
    asagiri_callbacks cb{};
    cb.object_find = Fixture::find;
    constexpr Identity a{ASAGIRI_OBJECT_SYNC, 0x100, 1}, b{a.kind, 0x200, 1}, c{a.kind, 0x300, 1};
    asagiri_sync_desc data{};
    data.serial = 7;
    for (auto id : {a, b, c}) { f.add(id, data); }
    Snapshot snapshot;
    PinDiag d;
    auto begin = [&] {
        snapshot.clear();
        d = {};
        f.cache.begin_epochs(d);
    };
    auto pin = [&](Identity id) {
        return !f.cache.pin(id, cb, &f, snapshot, nullptr, d.bypass(id.kind));
    };
    auto seal = [&](bool accepted = true) {
        f.cache.seal_epochs(d, snapshot, accepted);
        check(!d.epochs.mismatch && !d.epochs.lost && !d.kinds[a.kind].study, "pin reconciliation");
    };
    begin();
    check(pin(a) && pin(b) && pin(c), "cold lookup");
    seal();
    check(d.epochs.start == 1 && d.epochs.end == 4 && !d.epochs.stable && !d.epochs.trained, "lookup mutation");
    begin();
    check(pin(a) && pin(b), "ordinary stable batch");
    seal();
    const auto bytes = d.epochs.peak_bytes;
    check(d.epochs.stable && d.epochs.trained && d.epochs.cold == 2 && bytes, "train verified subset");
    begin();
    check(pin(a) && pin(a) && pin(b), "covered repeats");
    seal();
    check(d.epochs.full && d.epochs.admitted == 2 && d.epochs.member == 1 && bytes == d.epochs.peak_bytes,
          "full coverage without duplicate bytes");
    auto delayed = d;
    begin();
    check(pin(a) && pin(c) && pin(b) && pin(a), "fallback sequence");
    seal();
    check(d.epochs.available && d.epochs.admitted == 1 && d.epochs.first_sum == 2 && d.epochs.missing &&
          d.epochs.member == 1 && d.epochs.stopped == 1 && !d.epochs.trained, "first miss stops admission");
    f.cache.retire_epochs(d, true);
    begin();
    check(pin(a) && pin(b), "retrain");
    seal();
    check(d.epochs.trained && d.epochs.peak_bytes == bytes * 2, "retained old generation");
    f.cache.retire_epochs(delayed, true);
    begin();
    check(pin(a), "first before notify");
    data.serial = 8;
    std::thread notify([&] { f.notify(a); f.notify(b); });
    notify.join();
    check(pin(a) && pin(b) && pin(a), "old A and new B");
    seal();
    check(d.epochs.member == 2 && d.epochs.stale && d.epochs.first_min == 3 && !d.epochs.stable &&
          payload<asagiri_sync_desc>(snapshot, a).serial == 7 &&
          payload<asagiri_sync_desc>(snapshot, b).serial == 8, "membership must survive invalidation");
    f.cache.retire_epochs(d, false);
    begin();
    f.during_find = Fixture::DuringFind::Remove;
    check(pin(a), "reentrant removal");
    check(!pin({a.kind, 0, 0}), "invalid identity");
    seal(false);
    check(d.kinds[a.kind].publish_reject == 1 && !d.epochs.trained, "rejected publication");
    f.notify({ASAGIRI_OBJECT_POOL, 0x400, 1});
    begin();
    check(pin(c), "stable rejected batch");
    seal(false);
    check(d.epochs.stable && !d.epochs.trained, "do not train rejected batches");
    std::string line;
    auto log = [](void* user, asagiri_log_level, const char* msg) { *static_cast<std::string*>(user) = msg; };
    f.cache.flush_mutations(log, &line);
    check(line.find("notify=4 texture=0 pool=1 program=0 event=0 sync=3 removed=1 published=4 replaced=1 "
                    "publish_reject=1 abandoned=1") != std::string::npos, "mutation reasons");

    PinWindow w;
    for (int i = 0; i < 600; ++i) { w.add(d, true); }
    check(w.epochs && w.epochs->stable == 600 && w.frames == 600, "completion totals");
    w.flush(nullptr, nullptr);
    check(!w.epochs && !w.batches && !w.frames, "window reset");
    PinEpochStudy shadow;
    shadow.live_epoch.store(UINT64_MAX);
    shadow.advance();
    shadow.advance();
    check(!shadow.live_epoch.load(), "epoch must never wrap to a live value");
    Snapshot many;
    auto value = std::make_shared<Payload>();
    for (uint64_t i = 1; i <= 1025; ++i) { many.emplace(Identity{a.kind, i, 1}, value); }
    check(!shadow.build(many), "identity cap");
    many.clear();
    for (uint64_t i = 1; many.size() < 17; ++i) {
        const Identity id{a.kind, i, 1};
        if (shadow.hash(id) == shadow.hash(a)) { many.emplace(id, value); }
    }
    check(!shadow.build(many), "bounded collision chain");
}

// Both callers observe a miss before either publishes. Advancing the study
// epoch must not reject the second publication through the revision guard.
void test_epoch_publication() {
    using namespace asagiri_objects;
    Cache cache;
    check(cache.enable_epochs(), "enable publication study");
    PinDiag diag;
    cache.begin_epochs(diag);
    constexpr Identity id{ASAGIRI_OBJECT_SYNC, 0x700, 1};
    struct Pair {
        std::atomic<unsigned> ready{};
        asagiri_sync_desc data{};
    } pair;
    pair.data.size = sizeof(pair.data);
    pair.data.version = ASAGIRI_INTERFACE_VERSION;
    asagiri_callbacks cb{};
    cb.object_find = [](void* user, uint64_t, uint64_t, asagiri_object_desc* out) {
        auto& p = *static_cast<Pair*>(user);
        ++p.ready;
        while (p.ready.load() != 2) { std::this_thread::yield(); }
        *out = {sizeof(*out), ASAGIRI_INTERFACE_VERSION, ASAGIRI_OBJECT_SYNC, &p.data, sizeof(p.data)};
        return true;
    };
    Snapshot a, b;
    std::thread other([&] { check(!cache.pin(id, cb, &pair, a), "racing lookup"); });
    check(!cache.pin(id, cb, &pair, b, nullptr, diag.bypass(id.kind)), "observed lookup");
    other.join();
    cache.seal_epochs(diag, b, true);
    check(a.at(id) != b.at(id) && diag.epochs.end == 3 && !diag.epochs.stable && !diag.epochs.trained,
          "replacement publication did not advance independently");
    std::string line;
    cache.flush_mutations([](void* p, asagiri_log_level, const char* msg) {
        *static_cast<std::string*>(p) = msg;
    }, &line);
    check(line.find("published=2 replaced=1 publish_reject=0") != std::string::npos, "publication accounting");
}

void test_pin_counts() {
    Fixture f;
    asagiri_callbacks cb{};
    cb.object_find = Fixture::find;
    asagiri_objects::PinDiag diag;
    Snapshot snapshot;
    constexpr Identity texture{ASAGIRI_OBJECT_TEXTURE, 0x8000, 1};
    asagiri_texture_desc desc{};
    desc.pool = 0x7000;
    f.add(texture, desc);
    auto pin = [&](Identity id) {
        return f.cache.pin(id, cb, &f, snapshot, nullptr, diag.bypass(id.kind)) == nullptr;
    };
    check(pin(texture) && pin(texture), "lookup then snapshot");
    snapshot.clear();
    check(pin(texture), "live hit");
    snapshot.clear();
    f.notify({ASAGIRI_OBJECT_POOL, desc.pool, 1}, true);
    f.during_find = Fixture::DuringFind::Remove;
    check(pin(texture) && !f.cache.size(), "pool invalidation and rejected publication");
    snapshot.clear();
    check(pin(texture), "fresh lookup after removal");
    check(!pin({texture.kind, texture.address, 2}) && !pin({texture.kind, 0, 1}), "pin rejection");
    const auto& c = diag.kinds[texture.kind];
    check(c.bypass == 7 && c.snapshot == 1 && c.live == 1 && c.lookup == 4 && c.invalid == 1 &&
          c.failure == 2 && c.publish_reject == 1 && c.pool_reject == 1 && c.generation_reject == 1 &&
          f.lookups == 4 && c.reconciled(), "separate rejection reasons and bypass outcomes");
}

void test_texture_references() {
    Fixture f;
    constexpr Identity a{ASAGIRI_OBJECT_TEXTURE, 0x100000001, 11};
    constexpr Identity b{ASAGIRI_OBJECT_TEXTURE, 0x200000001, 12};
    asagiri_texture_desc src{}, dst{};
    f.add(a, src);
    f.add(b, dst);
    const op::Target first{.texture = a.address, .generation = a.generation, .view = {}};
    const op::Target second{.texture = b.address, .generation = b.generation, .view = {}};
    auto expect_targets = [&](const op::DecodedOp& command, bool both) {
        Snapshot snapshot;
        check(f.capture(snapshot, command), "texture capture failed");
        check(snapshot.contains(a) && snapshot.contains(b) == both && snapshot.size() == (both ? 2u : 1u),
              "wrong texture references");
    };
    op::RenderTargets targets;
    targets.count = 3;
    targets.color[0] = targets.color[2] = first;
    targets.depth = second;
    expect_targets({op::kNvnOpSetRenderTargets, targets}, true);
    expect_targets({op::kNvnOpClearTexture, op::ClearTexture{.target = first}}, false);
    expect_targets({op::kNvnOpCopyBufferTexture, op::CopyBufferTexture{.target = first}}, false);
    expect_targets({op::kNvnOpCopyTexture, op::CopyTexture{.dst = second, .src = first}}, true);
    expect_targets({op::kNvnOpDownsample, op::Downsample{.src = first, .dst = second}}, true);
    op::BindTexture bind{.texture = a.address, .generation = a.generation, .resolved = 1, .has_native = true};
    expect_targets({op::kNvnOpBindTexture, bind}, false);
    Snapshot empty;
    bind.has_native = false;
    check(f.capture(empty, {op::kNvnOpBindTexture, bind}) && empty.empty(), "legacy texture was pinned");
    bind.has_native = true;
    bind.resolved = 0;
    check(f.capture(empty, {op::kNvnOpBindTexture, bind}) && empty.empty(), "unresolved texture was pinned");
    check(f.lookups == 2 && f.cache.size() == 2, "texture cache missed a repeated reference");
}

void test_snapshot_lifetime() {
    Fixture f;
    constexpr Identity old{ASAGIRI_OBJECT_SYNC, 0x1234, 8};
    constexpr Identity next{old.kind, old.address, 9};
    const op::DecodedOp wait{op::kNvnOpWaitSync, op::WaitSync{old.address, old.generation}};
    const op::DecodedOp fence{op::kNvnOpFenceSync, op::FenceSync{next.address, next.generation}};
    asagiri_sync_desc data{};
    data.serial = 1;
    f.add(old, data);
    Snapshot first, shared, changed, replacement;
    check(f.capture(first, wait) && f.capture(shared, wait), "initial sync capture");
    check(first.contains(old) && first == shared && f.lookups == 1, "snapshots did not share the cached copy");
    std::weak_ptr<const asagiri_objects::Payload> original = first.at(old);

    data.serial = 2;
    f.notify(old);
    check(f.capture(first, wait) && f.lookups == 1, "one snapshot mixed two revisions");
    check(f.capture(changed, wait) && f.lookups == 2, "same-generation change did not refresh");
    check(payload<asagiri_sync_desc>(first, old).serial == 1 && payload<asagiri_sync_desc>(changed, old).serial == 2,
          "sync payloads were not copied independently");
    first.clear();
    check(!original.expired(), "shared copy released too soon");
    shared.clear();
    check(original.expired(), "invalidated copy retained after last snapshot");

    check(!f.capture(replacement, fence) && replacement.empty(), "wrong generation was reused");
    data.serial = 3;
    f.add(next, data);
    check(f.capture(replacement, fence) && payload<asagiri_sync_desc>(replacement, next).serial == 3,
          "new generation did not replace live entry");
    check(f.cache.size() == 1, "cache grew for multiple generations");
    f.notify(next, true);
    f.engine.clear();
    Snapshot missing;
    check(f.cache.size() == 0 && !f.capture(missing, fence), "removed object remained cached");
    check(payload<asagiri_sync_desc>(changed, old).serial == 2 &&
              payload<asagiri_sync_desc>(replacement, next).serial == 3,
          "removal invalidated older snapshots");
}

void test_program_revision() {
    Fixture f;
    constexpr Identity id{ASAGIRI_OBJECT_PROGRAM, 0x2000, 7};
    asagiri_program_desc desc{};
    desc.set_ns = 0x1122334455667788;
    desc.stage_mask = 0x11;
    desc.stage_code_offset[4] = 123;
    f.add(id, desc);
    op::BindProgram bind;
    bind.program = id.address;
    bind.generation = id.generation;
    bind.set_ns = desc.set_ns;
    bind.stage_mask = 1;
    bind.program_mask = desc.stage_mask;
    Snapshot before, after;
    check(f.capture(before, {op::kNvnOpBindProgram, bind}), "valid program with subset stage mask rejected");
    bind.program_mask = 1;
    check(!f.capture(before, {op::kNvnOpBindProgram, bind}), "wrong program mask accepted on a cache hit");
    bind.program_mask = desc.stage_mask;
    ++desc.set_ns;
    desc.stage_code_offset[4] = 321;
    f.notify(id);
    Snapshot stale;
    check(!f.capture(stale, {op::kNvnOpBindProgram, bind}), "stale program revision accepted");
    bind.set_ns = desc.set_ns;
    check(f.capture(after, {op::kNvnOpBindProgram, bind}), "updated program revision rejected");
    check(payload<asagiri_program_desc>(before, id).stage_code_offset[4] == 123 &&
              payload<asagiri_program_desc>(after, id).stage_code_offset[4] == 321,
          "program revisions aliased engine storage");
}

void test_pool_kinds() {
    Fixture f;
    constexpr Identity id{ASAGIRI_OBJECT_POOL, 0x3000, 6};
    asagiri_pool_desc desc{};
    f.add(id, desc);
    const op::Pool pool{id.address, id.generation, 19};
    for (auto kind : {ASAGIRI_POOL_SAMPLER, ASAGIRI_POOL_TEXTURE, ASAGIRI_POOL_MEMORY}) {
        desc.pool_kind = kind;
        f.notify(id);
        Snapshot snapshot;
        check(f.capture(snapshot, {op::kNvnOpSetTexturePool, pool}) == (kind == ASAGIRI_POOL_TEXTURE),
              "texture pool subtype check");
        check(f.capture(snapshot, {op::kNvnOpSetSamplerPool, pool}) == (kind == ASAGIRI_POOL_SAMPLER),
              "sampler pool subtype check");
        if (kind != ASAGIRI_POOL_MEMORY) {
            check(payload<asagiri_pool_desc>(snapshot, id).pool_kind == kind, "wrong pool subtype stored");
        }
    }
}

void test_backing_pool_invalidation() {
    Fixture f;
    constexpr Identity memory{ASAGIRI_OBJECT_POOL, 0x1000, 5};
    constexpr Identity texture{ASAGIRI_OBJECT_TEXTURE, 0x1100, 6};
    constexpr Identity pool{ASAGIRI_OBJECT_POOL, 0x1200, 7};
    constexpr Identity event{ASAGIRI_OBJECT_EVENT, 0x1300, 8};
    constexpr Identity sync{ASAGIRI_OBJECT_SYNC, 0x1400, 9};
    asagiri_texture_desc image{};
    image.pool = memory.address;
    image.pool_generation = memory.generation;
    asagiri_pool_desc descriptors{};
    descriptors.pool_kind = ASAGIRI_POOL_TEXTURE;
    descriptors.memory_pool = memory.address;
    descriptors.memory_pool_generation = memory.generation;
    asagiri_event_desc signal{};
    signal.pool = memory.address;
    asagiri_sync_desc fence{};
    f.add(texture, image);
    f.add(pool, descriptors);
    f.add(event, signal);
    f.add(sync, fence);
    auto capture = [&](Snapshot& snapshot) {
        const op::Target target{texture.address, texture.generation, 0, {}};
        check(f.capture(snapshot, {op::kNvnOpClearTexture, op::ClearTexture{target}}), "backed texture");
        check(f.capture(snapshot, {op::kNvnOpSetTexturePool, op::Pool{pool.address, pool.generation}}), "backed pool");
        check(f.capture(snapshot, {op::kNvnOpWaitEvent, op::WaitEvent{event.address, event.generation}}),
              "backed event");
        check(f.capture(snapshot, {op::kNvnOpWaitSync, op::WaitSync{sync.address, sync.generation}}),
              "independent sync");
    };
    Snapshot before;
    capture(before);
    for (bool removed : {false, true}) {
        const size_t lookups = f.lookups;
        f.notify(memory, removed);
        Snapshot after;
        capture(after);
        check(f.lookups == lookups + 3, "wrong lookup count after backing pool invalidation");
        for (Identity id : {texture, pool, event}) {
            check(before.at(id) != after.at(id), "stale descriptor reused after backing pool invalidation");
        }
        check(before.at(sync) == after.at(sync), "unrelated sync invalidated by pool change");
        before = std::move(after);
    }
}

void test_reentrant_notification() {
    for (auto action : {Fixture::DuringFind::Change, Fixture::DuringFind::Remove}) {
        Fixture f;
        constexpr Identity id{ASAGIRI_OBJECT_EVENT, 0x4000, 5};
        asagiri_event_desc event{};
        event.offset = 100;
        f.add(id, event);
        Snapshot first, second;
        f.during_find = action;
        check(f.capture(first, {op::kNvnOpSignalEvent, op::SignalEvent{id.address, id.generation}}),
              "lookup interrupted by reentrant notification");
        if (action == Fixture::DuringFind::Remove) { check(f.cache.size() == 0, "lookup undid removal"); }
        event.offset = 200;
        check(f.capture(second, {op::kNvnOpWaitEvent, op::WaitEvent{id.address, id.generation}}),
              "second event lookup failed");
        check(f.lookups == 2 && payload<asagiri_event_desc>(first, id).offset == 100 &&
                  payload<asagiri_event_desc>(second, id).offset == 200,
              "stale callback result published after notification");
    }
}

void test_bad_lookup() {
    Fixture f;
    constexpr Identity id{ASAGIRI_OBJECT_SYNC, 0x5000, 4};
    const op::DecodedOp wait{op::kNvnOpWaitSync, op::WaitSync{id.address, id.generation}};
    Snapshot snapshot;
    check(!f.capture(snapshot, {op::kNvnOpWaitSync, op::WaitSync{0, id.generation}}), "zero address accepted");
    check(!f.capture(snapshot, {op::kNvnOpWaitSync, op::WaitSync{id.address, 0}}), "zero generation accepted");
    check(f.lookups == 0, "invalid identity passed to object_find");
    auto reject = [&](const char* what) {
        check(!f.capture(snapshot, wait) && snapshot.empty() && f.cache.size() == 0, what);
    };
    reject("missing object accepted");
    asagiri_event_desc other{};
    f.add({ASAGIRI_OBJECT_EVENT, id.address, id.generation}, other);
    reject("wrong object kind accepted");
    asagiri_sync_desc sync{};
    auto& desc = f.add(id, sync);
    const auto valid = desc;
    desc.data = nullptr;
    reject("null data accepted");
    desc = valid;
    --desc.data_size;
    reject("short data accepted");
    desc = valid;
    ++desc.version;
    reject("outer version mismatch accepted");
    desc = valid;
    --sync.size;
    reject("inner size mismatch accepted");
    sync.size = sizeof(sync);
    check(f.capture(snapshot, wait), "failed lookup prevented later valid lookup");
}

} // namespace

int main() {
    test_epoch_replay();
    test_epoch_publication();
    test_pin_counts();
    test_texture_references();
    test_snapshot_lifetime();
    test_program_revision();
    test_pool_kinds();
    test_backing_pool_invalidation();
    test_reentrant_notification();
    test_bad_lookup();
    return 0;
}
