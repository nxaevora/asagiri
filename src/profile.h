// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#pragma once

#include "asagiri/asagiri.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string_view>

#if defined(_M_X64)
#include <intrin.h>
#elif defined(__x86_64__)
#include <cpuid.h>
#include <immintrin.h>
#endif

namespace asagiri_res {

// Separate the submit, record, readback and completion writers by cache line.
struct Profile {
    using Clock = std::chrono::steady_clock;
    using Counter = std::atomic<uint64_t>;
    alignas(64) Counter decode{};
    Counter prep_total{}, prep_stage{}, stage_ubo{}, stage_ssbo{}, buffer_stage{}, texture_prepare{}, hash_wait{};
    Counter submit_wait{}, submit_commit{}, memo_ineligible{}, draws{}, xfb_draws{}, uploads{};
    Counter clean_skip_bytes{}, clean_fast_bytes{}, span_hits{};

    alignas(64) Counter record{};
    Counter memo_hit{}, memo_miss{}, rec_set_hit{}, rec_set_miss{}, hash_bytes{}, upload_bytes{}, vk_updates{}, rec_passes{};

    alignas(64) Counter rb_wait{};
    Counter rb_copy{}, rb_calls{}, rb_entries{}, rb_bytes{}, rb_inline{};

    alignas(64) Clock::time_point start = Clock::now();
    uint64_t start_fast = fast_now();
    uint64_t frames = 0;

    static bool invariant_tsc() {
#if defined(_M_X64) || defined(__x86_64__)
        static const bool supported = [] {
            constexpr unsigned leaf = 0x80000007u;
#if defined(_MSC_VER)
            int regs[4];
            __cpuid(regs, static_cast<int>(0x80000000u));
            if (static_cast<unsigned>(regs[0]) < leaf) { return false; }
            __cpuid(regs, static_cast<int>(leaf));
            return (regs[3] & (1 << 8)) != 0;
#else
            unsigned a, b, c, d;
            return __get_cpuid(leaf, &a, &b, &c, &d) && (d & (1u << 8));
#endif
        }();
        return supported;
#else
        return false;
#endif
    }

    static uint64_t fast_now() {
#if defined(_M_X64) || defined(__x86_64__)
        if (invariant_tsc()) { return __rdtsc(); }
#endif
        return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
    }

    static bool enabled(const char* value) { return value && std::string_view(value) == "1"; }

    static bool enabled_from_env() {
        return enabled(std::getenv("ASAGIRI_PROFILE")) || enabled(std::getenv("SNX_ARCEUS_ASAGIRI_PROFILE"));
    }

    void complete(bool last, Clock::time_point now, asagiri_log_fn log, void* user) {
        frames += last;
        if (now - start < std::chrono::seconds(5)) { return; }
        report(now, fast_now(), invariant_tsc(), log, user);
    }

    // Calibrate hot counters against the same wall interval used for the report.
    // Coarse timers already count nanoseconds.
    void report(Clock::time_point now, uint64_t now_fast, bool tsc, asagiri_log_fn log, void* user) {
        const auto wall_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(now - start).count();
        const double ns_per_tick = !tsc ? 1.0 : now_fast > start_fast ? double(wall_ns) / (now_fast - start_fast) : 0.0;
        const double scale = frames ? 1.0 / frames : 1.0;
        auto average = [&](Counter& c) { return c.exchange(0, std::memory_order_relaxed) * scale; };
        auto micros = [&](Counter& c) { return average(c) * ns_per_tick / 1000.0; };
        const auto prep_us = micros(prep_stage), ubo_us = micros(stage_ubo), ssbo_us = micros(stage_ssbo);
        const auto texture_us = micros(texture_prepare);
        const auto self_us = std::max(0.0, prep_us - ubo_us - ssbo_us - texture_us);
        char line[1024];
        std::snprintf(line, sizeof(line),
                      "ASAGIRI_PROFILE frames=%llu decode_us=%.1f buffer_stage_us=%.1f texture_prepare_us=%.1f "
                      "record_us=%.1f rb_wait_us=%.1f rb_copy_us=%.1f rb_calls=%.1f rb_entries=%.1f rb_kb=%.1f rb_inline=%.1f "
                      "submit_wait_us=%.1f draws=%.1f xfb_draws=%.1f uploads=%.1f "
                      "prep_stage_us=%.1f prep_total_us=%.1f submit_commit_us=%.1f "
                      "memo=%.1f/%.1f rec_set=%.1f/%.1f hash_kb=%.1f up_kb=%.1f vk_upd=%.1f passes=%.1f "
                      "clean_skip_kb=%.1f span_hit=%.1f clean_fast_kb=%.1f stage_ubo_us=%.1f memo_skip=%.1f "
                      "stage_ssbo_us=%.1f hash_wait_us=%.1f stage_self_us=%.1f",
                      static_cast<unsigned long long>(frames), micros(decode), micros(buffer_stage),
                      texture_us, average(record) / 1000, average(rb_wait) / 1000,
                      average(rb_copy) / 1000, average(rb_calls), average(rb_entries), average(rb_bytes) / 1024,
                      average(rb_inline), average(submit_wait) / 1000, average(draws), average(xfb_draws), average(uploads),
                      prep_us, average(prep_total) / 1000, average(submit_commit) / 1000,
                      average(memo_hit), average(memo_miss), average(rec_set_hit), average(rec_set_miss),
                      average(hash_bytes) / 1024, average(upload_bytes) / 1024, average(vk_updates), average(rec_passes),
                      average(clean_skip_bytes) / 1024, average(span_hits), average(clean_fast_bytes) / 1024,
                      ubo_us, average(memo_ineligible), ssbo_us, micros(hash_wait), self_us);
        frames = 0;
        start = now;
        start_fast = now_fast;
        log(user, ASAGIRI_LOG_INFO, line);
    }
};

// The submission thread owns the accumulator until queue publication.
class BatchTimer {
    uint64_t* accum_;
    uint64_t start_;
public:
    BatchTimer(bool enabled, uint64_t& accum) : accum_(enabled ? &accum : nullptr) {
        if (enabled) { start_ = Profile::fast_now(); }
    }
    ~BatchTimer() {
        if (accum_) { *accum_ += Profile::fast_now() - start_; }
    }
};

class ProfileTimer {
    Profile::Counter* counter_;
    Profile::Clock::time_point start_;
public:
    ProfileTimer(Profile* profile, Profile::Counter Profile::*field)
        : counter_(profile ? &(profile->*field) : nullptr) {
        if (counter_) { start_ = Profile::Clock::now(); }
    }
    ~ProfileTimer() {
        if (counter_) {
            const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Profile::Clock::now() - start_);
            counter_->fetch_add(ns.count(), std::memory_order_relaxed);
        }
    }
};

} // namespace asagiri_res
