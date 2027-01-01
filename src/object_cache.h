// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#pragma once

#include "asagiri/asagiri.h"
#include "op_decode.h"

#include <array>
#include <compare>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <utility>
#include <variant>

namespace asagiri_objects {

struct Identity {
    asagiri_object_kind kind;
    uint64_t address;
    uint64_t generation;

    auto operator<=>(const Identity&) const = default;
};

using Payload = std::variant<asagiri_texture_desc, asagiri_pool_desc, asagiri_program_desc, asagiri_event_desc,
                             asagiri_sync_desc>;

// One immutable copy per referenced identity, shared by snapshots through submission_done.
using Snapshot = std::map<Identity, std::shared_ptr<const Payload>>;

// Only the submitter updates a batch. Rejections are reasons, not extra pin attempts.
struct PinEpochStudy;
struct PinCounts {
    PinEpochStudy* study{};
    uint64_t hit{}, empty{}, replacement{}, stale{}, bypass{};
    uint64_t snapshot{}, live{}, lookup{}, invalid{}, failure{};
    uint64_t generation_reject{}, pool_reject{}, publish_reject{}, program_reject{};
    uint64_t replaced_snapshot{}, recent{}, medium_gap{}, long_gap{};
    uint64_t attempts() const { return hit + empty + replacement + stale + bypass; }
    bool reconciled() const { return attempts() == hit + snapshot + live + lookup + invalid; }
    void add(const PinCounts& other);
};

using PinKinds = std::array<PinCounts, ASAGIRI_OBJECT_SYNC + 1>;

// Replay outcomes are a separate partition of the ordinary Cache::pin calls.
// They never replace real pins or contribute to PinCounts::attempts().
struct EpochStats {
    uint64_t start{}, end{}, stable{}, available{}, full{}, trained{}, skipped{}, overflow{}, lost{};
    uint64_t admitted{}, member{}, fallback{}, stopped{}, cold{}, stale{}, missing{}, mismatch{};
    uint64_t first_sum{}, first_min{}, first_max{}, keys{}, peak_bytes{}, build_ns{}, drop_ns{};
    void add(const EpochStats& sample);
    void emit(asagiri_log_fn log, void* user, bool rejected, uint64_t batches, uint64_t frames) const;
};

struct PinDiag {
    static constexpr size_t kSlots = 256;
    PinKinds kinds{};
    EpochStats epochs{};
    uint8_t lease{};
    uint64_t sequence{};
    // Measure reuse of the last evicted identity without retaining a payload
    // or probing the snapshot twice. Older victims are not inferred.
    struct History {
        Identity victim{};
        uint64_t last{}, victim_last{};
    };
    std::array<History, kSlots> history{};
    PinCounts* bypass(asagiri_object_kind kind) {
        ++sequence;
        auto& counts = kinds[kind];
        ++counts.bypass;
        return &counts;
    }
};

struct PinWindow {
    PinKinds kinds{};
    uint64_t batches{}, frames{}, mismatches{};
    std::optional<EpochStats> epochs;
    void add(const PinDiag& diag, bool last);
    void flush(asagiri_log_fn log, void* user, bool rejected = false);
};

class Cache {
public:
    Cache();
    ~Cache();
    bool enable_epochs() noexcept;
    void lost_epochs() noexcept;
    void begin_epochs(PinDiag& diag) noexcept;
    void seal_epochs(PinDiag& diag, const Snapshot& snapshot, bool accepted) noexcept;
    void retire_epochs(const PinDiag& diag, bool completed) noexcept;
    void flush_mutations(asagiri_log_fn log, void* user);
    void notify(const asagiri_object_event& event, bool removed);
    size_t size() const;
    // The engine may call back into notify during object_find. Never hold the cache mutex across that call.
    const char* capture(const asagiri_op::DecodedOp& op, const asagiri_callbacks& callbacks, void* user, Snapshot& out);
    const char* pin(Identity id, const asagiri_callbacks& callbacks, void* user, Snapshot& out,
                    const Payload** payload = nullptr, PinCounts* counts = nullptr);

private:
    struct Entry {
        uint64_t generation;
        std::shared_ptr<const Payload> payload;
        uint64_t pool_revision = 0;
    };

    mutable std::mutex mutex_;
    // Only the live generation occupies a cache slot. Older generations belong to their snapshots.
    std::map<std::pair<asagiri_object_kind, uint64_t>, Entry> live_;
    // Set once before starting the workers. Only diagnostics allocate this state.
    std::unique_ptr<PinEpochStudy> epochs_;
    uint64_t revision_ = 0;
    uint64_t pool_revision_ = 1;
};

} // namespace asagiri_objects
