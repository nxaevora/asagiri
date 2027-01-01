// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2027 the NXAevora contributors
#pragma once

#include "buffer_cache.h"

#include <cmath>
#include <cinttypes>

namespace asagiri_res {

// Both readings are taken on completion. Midpoints bound the uncertainty of
// the fast sample without timing individual probes.
struct BufferClock {
    uint64_t ns = 0, fast = 0, bracket = 0, timer_ticks = 0;
    static BufferClock read() {
        using namespace std::chrono;
        const auto a = Profile::Clock::now();
        const auto fast = Profile::fast_now();
        const auto b = Profile::Clock::now();
        const auto start = Profile::fast_now();
        const auto stop = Profile::fast_now();
        return {uint64_t(duration_cast<nanoseconds>((a + (b - a) / 2).time_since_epoch()).count()),
                fast, uint64_t(duration_cast<nanoseconds>(b - a).count()), stop - start};
    }
};

struct BufferCalibration {
    BufferClock start{};
    double previous = 0;
    uint64_t previous_frame = 0, sequence = 0;

    double finish(BufferClock end, bool tsc, bool complete, uint64_t first, uint64_t last) {
        ++sequence;
        const bool monotone = end.ns > start.ns && end.fast > start.fast;
        const double ratio = monotone ? double(end.ns - start.ns) / double(end.fast - start.fast) : 0;
        const bool stable = previous > 0 && std::abs(ratio / previous - 1) <= 0.01;
        const bool valid = complete && stable && first > previous_frame && first - previous_frame == 1 &&
                           end.bracket < (end.ns - start.ns) / 100 && start.bracket < (end.ns - start.ns) / 100;
        previous_frame = last;
        previous = complete && monotone ? ratio : 0;
        start = end;
        return valid ? (tsc ? ratio : 1.0) / 600000.0 : 0;
    }
};

inline StageDiag stage_totals(const BufferPlan& plan) {
    auto d = *plan.diag;
    d.defer_ticks = plan.prof_buf_defer_ticks - std::min(plan.prof_buf_defer_ticks, d.scan_ticks);
    d.find_ticks = plan.prof_buf_find_ticks;
    d.subpage_ticks = plan.prof_buf_subpage_ticks;
    d.drain_work_ticks = plan.prof_fin_drain_work_ticks;
    d.drain_wait_ticks = plan.prof_fin_drain_wait_ticks;
    const auto drain = d.drain_work_ticks + d.drain_wait_ticks;
    d.finish_other_ticks = plan.prof_hash_wait_ticks - std::min(plan.prof_hash_wait_ticks, drain);
    return d;
}

struct BufferWindow {
    StageWindow stage;
    ShadowCounts counts;
    uint64_t first = 0, last = 0, failures = 0;

    void add(const BufferPlan& plan, bool frame_end, uint64_t frame, bool failed) {
        auto d = stage_totals(plan);
        auto& c = counts;
        c.add(*plan.shadow);
        failures += failed;
        if (frame_end) {
            if (!stage.frames) { first = frame; }
            else if (frame <= last || frame - last != 1) { ++c.lost; }
            last = frame;
        }
        stage.add(d, frame_end);
        c.lost += plan.shadow->terminals() != d.attempts + d.binding_hit;
        c.pad_hash_ticks += plan.prof_fin_pad_hash_ticks;
        c.pad_copy_ticks += plan.prof_fin_pad_copy_ticks;
        c.compare_ticks += plan.prof_fin_lookup_ticks;
        c.page_walk_ticks += plan.prof_fin_page_copy_ticks;
        c.subpage_walk_ticks += plan.prof_fin_subpage_copy_ticks;
        const auto detail = plan.shadow->tail_ticks + plan.prof_fin_pad_hash_ticks + plan.prof_fin_pad_copy_ticks +
                            plan.prof_fin_lookup_ticks + plan.prof_fin_page_copy_ticks + plan.prof_fin_subpage_copy_ticks;
        c.lost += detail > d.finish_other_ticks || plan.prof_buf_defer_ticks < d.scan_ticks ||
                  d.drain_work_ticks + d.drain_wait_ticks > plan.prof_hash_wait_ticks;
        c.residual_ticks += d.finish_other_ticks - std::min(d.finish_other_ticks, detail);
    }

    void report(BufferCalibration& clock, asagiri_log_fn log, void* user) {
        if (!stage.batches || !log) { return; }
        const auto& d = stage.totals;
        const auto& c = counts;
        const auto start = clock.start;
        const auto end = BufferClock::read();
        const bool tsc = Profile::invariant_tsc();
        const bool complete = stage.frames == 600 && !failures && !stage.mismatches && !c.lost && !c.false_positive;
        const double scale = clock.finish(end, tsc, complete, first, last);
        char line[2048];
        size_t used = std::snprintf(line, sizeof(line),
            "asagiri-w26-shadow window=%" PRIu64 " batches=%" PRIu64 " frames=%" PRIu64
            " first=%" PRIu64 " last=%" PRIu64 " failures=%" PRIu64 " clock=%s valid=%d"
            " wall_ns=%" PRIu64 " fast_delta=%" PRIu64 " start_bracket_ns=%" PRIu64
            " end_bracket_ns=%" PRIu64 " timer_ticks=%" PRIu64 " us_per_frame_per_tick=%.12g",
            clock.sequence, stage.batches, stage.frames, first, last, failures, tsc ? "tsc" : "ns", int(scale > 0),
            end.ns > start.ns ? end.ns - start.ns : 0, end.fast > start.fast ? end.fast - start.fast : 0,
            start.bracket, end.bracket, end.timer_ticks, scale);
        c.visit([&](const char* key, uint64_t value) {
            if (used < sizeof(line)) {
                used += std::snprintf(line + used, sizeof(line) - used, " %s=%" PRIu64, key, value);
            }
        });
        log(user, ASAGIRI_LOG_INFO, used < sizeof(line) ? line : "asagiri-w26-shadow lost=1");
        const auto& clean = c.runs[0];
        const auto& dirty = c.runs[1];
        std::snprintf(line, sizeof(line),
            "asagiri-w26-runs window=%" PRIu64 " clean_pages=%" PRIu64 " dirty_pages=%" PRIu64
            " clean=%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64
            " dirty=%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64,
            clock.sequence, c.pages[0], c.pages[1], clean[0], clean[1], clean[2], clean[3], clean[4],
            dirty[0], dirty[1], dirty[2], dirty[3], dirty[4]);
        log(user, ASAGIRI_LOG_INFO, line);
        if (scale) {
            std::snprintf(line, sizeof(line),
                "asagiri-w26-us window=%" PRIu64 " scan=%.4f defer=%.4f find=%.4f subpage=%.4f"
                " tail=%.4f drain_work=%.4f drain_wait=%.4f pad_hash=%.4f pad_copy=%.4f compare=%.4f"
                " page_walk_copy=%.4f subpage_walk_copy=%.4f residual=%.4f",
                clock.sequence, d.scan_ticks * scale, d.defer_ticks * scale, d.find_ticks * scale,
                d.subpage_ticks * scale, c.tail_ticks * scale, d.drain_work_ticks * scale, d.drain_wait_ticks * scale,
                c.pad_hash_ticks * scale, c.pad_copy_ticks * scale, c.compare_ticks * scale, c.page_walk_ticks * scale,
                c.subpage_walk_ticks * scale, c.residual_ticks * scale);
            log(user, ASAGIRI_LOG_INFO, line);
        }
        constexpr const char* rows[]{"hit", "empty", "conflict", "stale", "multi", "bypass"};
        constexpr const char* paths[]{"primary", "way0", "way1", "revalidate", "covered", "owned",
                                      "mixed", "new", "error", "binding"};
        for (size_t i = 0; i < std::size(rows); ++i) {
            used = std::snprintf(line, sizeof(line), "asagiri-w26-cross window=%" PRIu64 " page=%s", clock.sequence, rows[i]);
            for (size_t j = 0; j < std::size(paths) && used < sizeof(line); ++j) {
                used += std::snprintf(line + used, sizeof(line) - used, " %s_miss=%" PRIu64 " %s_hit=%" PRIu64,
                                      paths[j], c.cells[i][j][0], paths[j], c.cells[i][j][1]);
            }
            log(user, ASAGIRI_LOG_INFO, used < sizeof(line) ? line : "asagiri-w26-cross lost=1");
        }
        stage.flush(log, user);
    }
};

} // namespace asagiri_res
