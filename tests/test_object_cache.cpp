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

void test_pin_view() {
    using namespace asagiri_objects;
    Fixture f;
    check(f.cache.enable_views(), "view storage");
    asagiri_callbacks cb{};
    cb.object_find = Fixture::find;
    constexpr Identity a{ASAGIRI_OBJECT_TEXTURE, 0x100, 1}, b{a.kind, 0x200, 1}, other{a.kind, 0x201, 1};
    constexpr Identity sync{ASAGIRI_OBJECT_SYNC, a.address, 2}, event{ASAGIRI_OBJECT_EVENT, 0x250, 1};
    constexpr Identity pool{ASAGIRI_OBJECT_POOL, 0x300, 1}, program{ASAGIRI_OBJECT_PROGRAM, 0x400, 1};
    asagiri_texture_desc ta{}, tb{};
    asagiri_sync_desc sync_data{};
    asagiri_event_desc ev{};
    asagiri_program_desc prog{};
    asagiri_pool_desc pd{};
    ta.width = 11;
    tb.width = 22;
    tb.pool = pool.address;
    pd.pool_kind = ASAGIRI_POOL_TEXTURE;
    prog.set_ns = 11;
    prog.stage_mask = 3;
    f.add(a, ta);
    f.add(b, tb);
    f.add(other, tb);
    f.add(sync, sync_data);
    f.add(pool, pd);
    f.add(program, prog);
    f.add(event, ev);
    auto pin = [&](Snapshot& s, Identity id) {
        const Payload* p{};
        check(!f.cache.pin(id, cb, &f, s, &p) && p == s.at(id).get(), "pin and reader disagree");
        return p;
    };
    auto train = [&] {
        for (int pass = 0; pass < 2; ++pass) {
            Snapshot s;
            f.cache.begin_view(s);
            for (auto id : {a, b, pool, program, sync, event}) { pin(s, id); }
            f.cache.seal_view(s);
            if (s.view->counts.lookups) { check(!s.view->counts.builds, "trained callback results"); }
            if (s.view->counts.builds) { return; }
        }
        check(false, "failed to train from stable ordinary pins");
    };
    train();
    Snapshot old;
    f.cache.begin_view(old);
    check(old.view->owner && old.empty() && !old.pinned(a), "unpinned target leaked from view");
    pin(old, a);
    std::weak_ptr<const Payload> life = old.at(a);
    check(old.size() == 1 && !old.contains(b), "membership not exact");
    for (bool removed : {false, true, false}) { f.notify(sync, removed); }
    check(f.capture(old, {op::kNvnOpWaitSync, op::WaitSync{sync.address, sync.generation}}) &&
          f.capture(old, {op::kNvnOpFenceSync, op::FenceSync{sync.address, sync.generation}}), "ordinary sync");
    pin(old, event);
    check(old.sparse.contains(sync) && old.sparse.contains(event) && old.view->counts.ordinary == 3 &&
          !old.view->counts.missing, "sync or event treated as a view miss");
    const op::Pool pp{pool.address, pool.generation, 1};
    check(f.capture(old, {op::kNvnOpSetTexturePool, pp}) && !f.capture(old, {op::kNvnOpSetSamplerPool, pp}),
          "pool subtype verification");
    op::BindProgram bind{};
    bind.program = program.address;
    bind.generation = 1;
    bind.program_mask = prog.stage_mask;
    bind.set_ns = prog.set_ns;
    check(f.capture(old, {op::kNvnOpBindProgram, bind}), "program from view");
    ++bind.set_ns;
    check(!f.capture(old, {op::kNvnOpBindProgram, bind}), "stale program accepted");
    check(old.view->counts.covered == 3 && old.view->counts.repeat == 2, "sync mutation invalidated view");
    prog.set_ns = bind.set_ns;
    f.notify(program);
    Snapshot fresh;
    f.cache.begin_view(fresh);
    check(!fresh.view->owner && f.capture(fresh, {op::kNvnOpBindProgram, bind}), "same generation program");
    check(payload<asagiri_program_desc>(old, program).set_ns == 11, "program owner replaced");
    f.notify(a, true);
    tb.width = 33;
    f.notify(pool);
    check(std::get<asagiri_texture_desc>(*pin(old, a)).width == 11 &&
          std::get<asagiri_texture_desc>(*pin(old, b)).width == 33 && old.view->counts.stale == 1,
          "old A and new pool-dependent B");
    check(!life.expired(), "owner released during invalidation");
    old.clear();
    check(life.expired() && old.empty(), "old payload leaked after recycle");

    train();
    Snapshot miss;
    f.cache.begin_view(miss);
    pin(miss, a);
    pin(miss, other);
    pin(miss, b);
    pin(miss, a);
    // The missing key was filled by a callback, which invalidates the epoch.
    check(miss.view->counts.missing == 1 && miss.view->counts.stale == 1 &&
          miss.view->counts.repeat == 1 && miss.sparse.contains(b), "callback invalidation after miss");
    pin(miss, pool);
    check(miss.view->counts.stopped == 1, "stale epoch did not stop admissions");
    f.cache.seal_view(miss);
    train();
    Snapshot race;
    f.cache.begin_view(race);
    pin(race, a);
    std::thread notify([&] { for (int i = 0; i < 200; ++i) { f.notify(event); } });
    for (int i = 0; i < 200; ++i) { pin(race, a); }
    notify.join();
    pin(race, b);
    check(race.view->counts.repeat == 200 && race.view->counts.stale == 1, "event invalidation");

    // A sync notification during a non-sync lookup rejects publication even
    // though it does not advance the descriptor view epoch.
    train();
    Snapshot bypass;
    f.cache.begin_view(bypass);
    constexpr Identity extra{a.kind, 0x555, 1};
    f.add(extra, ta);
    cb.object_find = [](void* user, uint64_t addr, uint64_t gen, asagiri_object_desc* out) {
        static_cast<Fixture*>(user)->notify({ASAGIRI_OBJECT_SYNC, addr, gen});
        return Fixture::find(user, addr, gen, out);
    };
    pin(bypass, extra);
    cb.object_find = Fixture::find;
    Snapshot verify;
    f.cache.begin_view(verify);
    check(bool(verify.view->owner), "sync callback changed view epoch");
    const auto before = f.lookups;
    pin(verify, extra);
    check(f.lookups == before + 1, "sync callback did not reject publication");
    Snapshot changed;
    f.cache.begin_view(changed);
    check(!changed.view->owner, "successful publication left stale view");
}

// Replay the observed mix through ordinary and view snapshots. The addresses
// and descriptor values are synthetic. No outer hint is needed for bypass pins.
void test_view_differential() {
    using namespace asagiri_objects;
    Fixture ordinary, trial;
    check(trial.cache.enable_views(), "enable view");
    asagiri_callbacks cb{};
    cb.object_find = Fixture::find;
    asagiri_texture_desc texture{};
    asagiri_pool_desc pool{};
    asagiri_program_desc program{};
    std::array<Identity, 803> ids;
    for (size_t i = 0; i < ids.size(); ++i) {
        auto& id = ids[i];
        id = {i < 684 ? ASAGIRI_OBJECT_TEXTURE : i < 801 ? ASAGIRI_OBJECT_PROGRAM : ASAGIRI_OBJECT_POOL,
              4096 * (i + 1), 1};
        for (auto* f : {&ordinary, &trial}) {
            if (i < 684) { f->add(id, texture); }
            else if (i < 801) { f->add(id, program); }
            else { f->add(id, pool); }
        }
    }
    ViewWindow window;
    for (int batch = 0; batch < 4; ++batch) {
        Snapshot ref, out;
        trial.cache.begin_view(out);
        for (size_t i = 0; i < 1782; ++i) {
            const auto id = ids[i % ids.size()];
            if (i == 10 || i == 500) {
                for (auto* f : {&ordinary, &trial}) { f->notify({ASAGIRI_OBJECT_SYNC, id.address, id.generation}); }
            }
            const Payload *a{}, *b{};
            check(!ordinary.cache.pin(id, cb, &ordinary, ref, &a) && !trial.cache.pin(id, cb, &trial, out, &b),
                  "working set pin");
            check(a->index() == b->index() && out.at(id).get() == b && ref.size() == out.size() &&
                  ordinary.lookups == trial.lookups, "working set diverged");
        }
        trial.cache.seal_view(out);
        const auto& c = out.view->counts;
        if (batch >= 2) {
            check(c.covered == 803 && c.repeat == 979 && !c.locks && out.sparse.empty(), "warm per-key locks");
        }
        window.add(c, true);
    }
    check(window.full == 2 && !window.mismatches && !window.warm_locks && window.total.builds == 1, "window");
    Snapshot ref, out;
    trial.cache.begin_view(out);
    auto next = ids[0];
    do { ++next.generation; } while (PinEpochStudy::hash(next) != PinEpochStudy::hash(ids[0]));
    const auto* e1 = ordinary.cache.pin(next, cb, &ordinary, ref);
    const auto* e2 = trial.cache.pin(next, cb, &trial, out);
    check(e1 && e2 && std::string(e1) == e2 && out.empty() && out.view->counts.failures == 1, "wrong generation");
}

// A late replacement can change live_ even if no notify raced the first fill.
void test_view_publication() {
    using namespace asagiri_objects;
    Fixture f;
    check(f.cache.enable_views(), "publication view");
    constexpr Identity id{ASAGIRI_OBJECT_TEXTURE, 0x100, 1};
    asagiri_texture_desc first{};
    first.width = 1;
    f.add(id, first);
    struct Delayed {
        std::atomic<bool> ready{}, release{};
        asagiri_texture_desc data{};
    } late;
    late.data = first;
    late.data.width = 2;
    asagiri_callbacks cb{};
    cb.object_find = Fixture::find;
    Snapshot pending, seed, cold, warm, next;
    std::thread other([&] {
        asagiri_callbacks delayed{};
        delayed.object_find = [](void* user, uint64_t, uint64_t, asagiri_object_desc* out) {
            auto& d = *static_cast<Delayed*>(user);
            d.ready = true;
            while (!d.release) { std::this_thread::yield(); }
            *out = {sizeof(*out), ASAGIRI_INTERFACE_VERSION, ASAGIRI_OBJECT_TEXTURE, &d.data, sizeof(d.data)};
            return true;
        };
        check(!f.cache.pin(id, delayed, &late, pending), "late lookup");
    });
    while (!late.ready) { std::this_thread::yield(); }
    check(!f.cache.pin(id, cb, &f, seed), "first lookup");
    f.cache.begin_view(cold);
    check(!f.cache.pin(id, cb, &f, cold), "training pin");
    f.cache.seal_view(cold);
    f.cache.begin_view(warm);
    check(bool(warm.view->owner), "no trained owner");
    late.release = true;
    other.join();
    check(!f.cache.pin(id, cb, &f, warm) && warm.view->counts.stale &&
          payload<asagiri_texture_desc>(warm, id).width == 2, "stale publication");
    f.cache.begin_view(next);
    check(!next.view->owner, "replacement retained view");
}

void test_view_retirement() {
    using namespace asagiri_objects;
    Snapshot abandoned;
    std::weak_ptr<const Payload> retained;
    constexpr Identity id{ASAGIRI_OBJECT_TEXTURE, 0x2000, 1};
    {
        Fixture f;
        check(f.cache.enable_views(), "retirement view");
        asagiri_callbacks cb{};
        cb.object_find = Fixture::find;
        asagiri_texture_desc data{};
        data.width = 39;
        f.add(id, data);
        Snapshot seed, cold;
        check(!f.cache.pin(id, cb, &f, seed), "seed owner");
        f.cache.begin_view(cold);
        check(!f.cache.pin(id, cb, &f, cold), "train owner");
        f.cache.seal_view(cold);
        f.cache.begin_view(abandoned);
        check(!f.cache.pin(id, cb, &f, abandoned) && abandoned.sparse.empty(), "borrowed owner");
        retained = abandoned.at(id);
        ViewWindow window;
        for (int i = 0; i < 600; ++i) { window.add(abandoned.view->counts, true); }
        std::string line;
        f.cache.flush_views(window, [](void* user, asagiri_log_level, const char* msg) {
            *static_cast<std::string*>(user) = msg;
        }, &line);
        check(line.find("available=600 full=600 attempts=600 covered=600") != std::string::npos &&
              line.find("warm_locks=0") != std::string::npos && !window.batches, "window reset");
        f.notify(id, true);
    }
    check(!retained.expired() && payload<asagiri_texture_desc>(abandoned, id).width == 39,
          "abandoned batch lost ownership");
    abandoned.clear();
    check(retained.expired() && !abandoned.contains(id), "retired view remained pinned");
}

// Alternate the first target while keeping 802 other bindings fixed. Start
// with all identities live so a miss needs no callback or epoch change.
void test_alternating_targets(unsigned targets) {
    using namespace asagiri_objects;
    Fixture ref, trial;
    check(trial.cache.enable_views(), "alternating view");
    asagiri_callbacks cb{};
    cb.object_find = Fixture::find;
    std::array<asagiri_texture_desc, 805> data{};
    auto id = [](unsigned i) { return Identity{ASAGIRI_OBJECT_TEXTURE, 4096 * (i + 1), 1}; };
    for (auto* f : {&ref, &trial}) {
        Snapshot seed;
        for (unsigned i = 0; i < 802 + targets; ++i) {
            data[i].width = 1 + i;
            f->add(id(i), data[i]);
            check(!f->cache.pin(id(i), cb, f, seed), "alternating seed");
        }
    }
    Snapshot older;
    ViewWindow window;
    auto flush = [&] {
        std::string line;
        trial.cache.flush_views(window, [](void* p, asagiri_log_level, const char* msg) {
            *static_cast<std::string*>(p) = msg;
        }, &line);
        return line;
    };
    for (unsigned frame = 0; frame < targets + 6; ++frame) {
        Snapshot baseline, out;
        trial.cache.begin_view(out);
        check(!baseline.view && out.view, "ordinary snapshots must not allocate view storage");
        const auto target = id(802 + frame % targets);
        if (frame == 1) {
            trial.cache.begin_view(older);
            check(!trial.cache.pin(target, cb, &trial, older), "older extension");
        }
        auto pin = [&](Identity key) {
            const Payload *a{}, *b{};
            check(!ref.cache.pin(key, cb, &ref, baseline, &a) && !trial.cache.pin(key, cb, &trial, out, &b),
                  "alternating pin");
            check(std::get<asagiri_texture_desc>(*a).width == std::get<asagiri_texture_desc>(*b).width &&
                  b == out.at(key).get() && baseline.size() == out.size(), "alternating result");
        };
        pin(target);
        trial.notify({ASAGIRI_OBJECT_SYNC, target.address, 1});
        for (unsigned i = 0; i < 802; ++i) { pin(id(i)); }
        pin(target);
        trial.cache.seal_view(out);
        const auto& c = out.view->counts;
        if (frame == 1) {
            trial.cache.seal_view(older);
            check(!older.view->counts.builds && older.contains(target) && !older.contains(id(802)),
                  "stale extension replaced a newer owner");
            older.clear();
        }
        check(!out.contains(id(802 + (frame + 1) % targets)) && !c.stale && !c.stopped &&
              ref.lookups == trial.lookups && !c.lookups, "alternating membership");
        if (frame < targets) {
            check(c.builds == 1, "one build per new target");
            if (frame) {
                check(c.covered == 802 && c.missing == 2 && c.sparse_hits == 1 && c.locks == 1 &&
                      out.sparse.size() == 1, "missing target stopped unrelated pins");
            }
        } else {
            if (frame == targets) { flush(); } // Discard training retirements.
            check(c.covered == 803 && c.repeat == 1 && out.sparse.empty(), "alternating coverage");
        }
        window.add(c, true);
        const auto* storage = out.view.get();
        out.clear();
        check(out.view.get() == storage && !out.view->owner && !out.view->counts.attempts &&
              !out.view->members.any() && !out.view->poisoned, "lease storage retained stale state");
    }
    check(window.full == 6 && !window.warm_locks && !window.total.builds && !window.total.missing &&
          !window.mismatches, "alternating steady state");
    check(flush().find(" drops=0 ") != std::string::npos, "warm view churn");
}

void test_view_bounds() {
    using namespace asagiri_objects;
    Fixture f;
    asagiri_callbacks cb{};
    cb.object_find = Fixture::find;
    asagiri_texture_desc desc{};
    constexpr Identity id{ASAGIRI_OBJECT_TEXTURE, 0x1000, 1};
    check(f.cache.enable_views(UINT64_MAX - 1), "near-wrap initialization");
    f.add(id, desc);
    Snapshot first;
    check(!f.cache.pin(id, cb, &f, first), "near-wrap lookup");
    Snapshot cold;
    f.cache.begin_view(cold);
    check(!f.cache.pin(id, cb, &f, cold), "near-wrap live pin");
    f.cache.seal_view(cold);
    check(cold.view->counts.builds, "last usable epoch");
    f.notify(id);
    f.notify(id);
    Snapshot disabled;
    f.cache.begin_view(disabled);
    check(!disabled.view->epoch && !disabled.view->owner, "epoch wrapped to reusable state");

    // A sync and event must not consume slots in a full descriptor view.
    {
        Fixture full;
        check(full.cache.enable_views(), "full view");
        Snapshot seed, trial;
        std::bitset<2048> used;
        for (uint64_t i = 1; used.count() != 1024; ++i) {
            const Identity key{id.kind, i, 1};
            const auto bucket = PinEpochStudy::hash(key);
            if (used[bucket]) { continue; }
            used.set(bucket);
            full.add(key, desc);
            check(!full.cache.pin(key, cb, &full, seed), "full seed");
        }
        asagiri_sync_desc sync{};
        asagiri_event_desc event{};
        const Identity s{ASAGIRI_OBJECT_SYNC, 1, 2}, e{ASAGIRI_OBJECT_EVENT, 2, 2};
        full.add(s, sync);
        full.add(e, event);
        check(!full.cache.pin(s, cb, &full, seed) && !full.cache.pin(e, cb, &full, seed), "ordinary seed");
        Snapshot extra_seed;
        const Identity extra{id.kind, 0x100000, 1};
        full.add(extra, desc);
        check(!full.cache.pin(extra, cb, &full, extra_seed), "extra seed");
        full.cache.begin_view(trial);
        for (const auto& [key, owner] : seed.sparse) {
            check(!full.cache.pin(key, cb, &full, trial) && trial.at(key) == owner, "capacity live pin");
        }
        full.cache.seal_view(trial);
        check(trial.view->counts.builds == 1, "sync/event consumed view slots");
        Snapshot excess, retained;
        full.cache.begin_view(excess);
        check(!full.cache.pin(extra, cb, &full, excess), "extra sparse pin");
        full.cache.seal_view(excess);
        full.cache.begin_view(retained);
        check(excess.view->counts.overflow && !excess.view->counts.builds && retained.view->owner == excess.view->owner &&
              !full.cache.pin(seed.sparse.begin()->first, cb, &full, retained) && retained.view->counts.covered == 1,
              "overflow replaced the full view");
    }

    for (bool collide : {false, true}) {
        Fixture big;
        check(big.cache.enable_views(), "bounded storage");
        Snapshot seed, trial;
        for (uint64_t i = 1; seed.size() < (collide ? 17u : 1025u); ++i) {
            Identity key{id.kind, i, 1};
            if (collide && PinEpochStudy::hash(key) != PinEpochStudy::hash(id)) { continue; }
            big.add(key, desc);
            check(!big.cache.pin(key, cb, &big, seed), "seed");
        }
        big.cache.begin_view(trial);
        for (const auto& [key, owner] : seed.sparse) {
            check(!big.cache.pin(key, cb, &big, trial) && trial.at(key) == owner, "live fallback");
        }
        big.cache.seal_view(trial);
        check(trial.view->counts.overflow && !trial.view->counts.builds, "overflow published partial index");
    }
}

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
    for (uint64_t i = 1; i <= 1025; ++i) { many.sparse.emplace(Identity{a.kind, i, 1}, value); }
    check(!shadow.build(many), "identity cap");
    many.clear();
    for (uint64_t i = 1; many.size() < 17; ++i) {
        const Identity id{a.kind, i, 1};
        if (shadow.hash(id) == shadow.hash(a)) { many.sparse.emplace(id, value); }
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
    check(first.contains(old) && first.at(old) == shared.at(old) && f.lookups == 1, "snapshots did not share the cached copy");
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
    test_pin_view();
    test_view_bounds();
    test_alternating_targets(2);
    test_alternating_targets(3);
    test_view_retirement();
    test_view_differential();
    test_view_publication();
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
