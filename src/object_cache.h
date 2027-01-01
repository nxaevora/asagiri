// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#pragma once

#include "asagiri/asagiri.h"
#include "op_decode.h"

#include <compare>
#include <map>
#include <memory>
#include <mutex>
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

class Cache {
public:
    void notify(const asagiri_object_event& event, bool removed);
    size_t size() const;
    // The engine may call back into notify during object_find. Never hold the cache mutex across that call.
    const char* capture(const asagiri_op::DecodedOp& op, const asagiri_callbacks& callbacks, void* user, Snapshot& out);
    const char* pin(Identity id, const asagiri_callbacks& callbacks, void* user, Snapshot& out,
                    const Payload** payload = nullptr);

private:
    struct Entry {
        uint64_t generation;
        std::shared_ptr<const Payload> payload;
        uint64_t pool_revision = 0;
    };

    mutable std::mutex mutex_;
    // Only the live generation occupies a cache slot. Older generations belong to their snapshots.
    std::map<std::pair<asagiri_object_kind, uint64_t>, Entry> live_;
    uint64_t revision_ = 0;
    uint64_t pool_revision_ = 1;
};

} // namespace asagiri_objects
