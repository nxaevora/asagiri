// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#pragma once

#include "asagiri/asagiri.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string_view>

namespace asagiri_res {

// Producers accumulate nanoseconds and work counts. The completion thread drains the counters every five seconds.
struct Profile {
    using Clock = std::chrono::steady_clock;
    using Counter = std::atomic<uint64_t>;
    Counter stage_ubo{}, memo_ineligible{};
    Counter prep_total{}, prep_stage{}, submit_commit{};
    Counter decode{}, buffer_stage{}, texture_prepare{}, record{}, submit_wait{};
    Counter rb_wait{}, rb_copy{}, rb_calls{}, rb_entries{}, rb_bytes{}, rb_inline{};
    Counter clean_skip_bytes{}, clean_fast_bytes{}, span_hits{};
    Counter memo_hit{}, memo_miss{}, rec_set_hit{}, rec_set_miss{}, hash_bytes{}, upload_bytes{}, vk_updates{}, rec_passes{};
    Counter draws{}, xfb_draws{}, uploads{};
    Clock::time_point start = Clock::now();
    uint64_t frames = 0;

    static bool enabled(const char* value) { return value && std::string_view(value) == "1"; }

    static bool enabled_from_env() {
        return enabled(std::getenv("ASAGIRI_PROFILE")) || enabled(std::getenv("SNX_ARCEUS_ASAGIRI_PROFILE"));
    }

    void complete(bool last, Clock::time_point now, asagiri_log_fn log, void* user) {
        frames += last;
        if (now - start < std::chrono::seconds(5)) { return; }
        const double scale = frames ? 1.0 / frames : 1.0;
        auto average = [&](Counter& c) { return c.exchange(0, std::memory_order_relaxed) * scale; };
        char line[768];
        std::snprintf(line, sizeof(line),
                      "ASAGIRI_PROFILE frames=%llu decode_us=%.1f buffer_stage_us=%.1f texture_prepare_us=%.1f "
                      "record_us=%.1f rb_wait_us=%.1f rb_copy_us=%.1f rb_calls=%.1f rb_entries=%.1f rb_kb=%.1f rb_inline=%.1f "
                      "submit_wait_us=%.1f draws=%.1f xfb_draws=%.1f uploads=%.1f "
                      "prep_stage_us=%.1f prep_total_us=%.1f submit_commit_us=%.1f "
                      "memo=%.1f/%.1f rec_set=%.1f/%.1f hash_kb=%.1f up_kb=%.1f vk_upd=%.1f passes=%.1f "
                      "clean_skip_kb=%.1f span_hit=%.1f clean_fast_kb=%.1f stage_ubo_us=%.1f memo_skip=%.1f",
                      static_cast<unsigned long long>(frames), average(decode) / 1000, average(buffer_stage) / 1000,
                      average(texture_prepare) / 1000, average(record) / 1000, average(rb_wait) / 1000,
                      average(rb_copy) / 1000, average(rb_calls), average(rb_entries), average(rb_bytes) / 1024,
                      average(rb_inline), average(submit_wait) / 1000, average(draws), average(xfb_draws), average(uploads),
                      average(prep_stage) / 1000, average(prep_total) / 1000, average(submit_commit) / 1000,
                      average(memo_hit), average(memo_miss), average(rec_set_hit), average(rec_set_miss),
                      average(hash_bytes) / 1024, average(upload_bytes) / 1024, average(vk_updates), average(rec_passes),
                      average(clean_skip_bytes) / 1024, average(span_hits), average(clean_fast_bytes) / 1024,
                      average(stage_ubo) / 1000, average(memo_ineligible));
        frames = 0;
        start = now;
        log(user, ASAGIRI_LOG_INFO, line);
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
