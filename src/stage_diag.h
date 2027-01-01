// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2027 the NXAevora contributors
#pragma once

#include "asagiri/asagiri.h"

#include <cstdint>
#include <cstdio>

namespace asagiri_res {

// One producer per plan. Only the completion thread merges published plans.
// Reasons can overlap. Only page_hit, way0, way1 and fallback partition probes.
#define STAGE_FIELDS(X) \
    X(attempts) X(page_hit) X(way0) X(way1) X(fallback) X(single_page) X(page_conflict) \
    X(stamp_mismatch) X(rev_check) X(rev_hit) X(slow_revalidated) X(large_write) X(invalid) \
    X(binding_hit) X(boundary_scans) X(pages_probed) X(boundary_stops) X(lookups) X(retries) \
    X(deferred_runs) X(deferred_pages) X(single_runs) X(subpages) X(subpage_bytes) \
    X(gpu_forced) X(restage_forced) X(absent) X(changed) X(clean_bytes) \
    X(page_hash_bytes) X(tracked_hash_bytes) X(subpage_hash_bytes) X(padded_hash_bytes) \
    X(page_rehash_bytes) X(subpage_rehash_bytes) X(padded_rehash_bytes) \
    X(copy_bytes) X(padded_copy_bytes) X(scan_ticks) X(defer_ticks) X(find_ticks) \
    X(subpage_ticks) X(drains) X(drain_work_ticks) X(drain_wait_ticks) X(finish_other_ticks)

struct StageDiag {
#define FIELD(key) uint64_t key = 0;
    STAGE_FIELDS(FIELD)
#undef FIELD
    bool reconciled() const { return attempts == page_hit + way0 + way1 + fallback; }
};

struct StageWindow {
    StageDiag totals;
    uint64_t batches = 0, frames = 0, mismatches = 0;

    void add(const StageDiag& batch, bool last) {
#define SUM(key) totals.key += batch.key;
        STAGE_FIELDS(SUM)
#undef SUM
        ++batches;
        frames += last;
        mismatches += !batch.reconciled();
    }

    void flush(asagiri_log_fn log, void* user) {
        if (!batches) { return; }
        if (log) {
            char line[4096];
#define FORMAT(key) " " #key "=%llu"
#define VALUE(key) , static_cast<unsigned long long>(totals.key)
            std::snprintf(line, sizeof(line), "asagiri-w26-stage batches=%llu frames=%llu mismatches=%llu"
                          STAGE_FIELDS(FORMAT), static_cast<unsigned long long>(batches),
                          static_cast<unsigned long long>(frames), static_cast<unsigned long long>(mismatches)
                          STAGE_FIELDS(VALUE));
#undef VALUE
#undef FORMAT
            log(user, ASAGIRI_LOG_INFO, line);
        }
        *this = {};
    }
};
#undef STAGE_FIELDS

} // namespace asagiri_res
