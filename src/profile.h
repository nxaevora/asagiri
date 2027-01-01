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
    Counter buf_find{}, buf_subpage{}, buf_defer{};
    Counter fin_lookup{}, fin_page_copy{}, fin_subpage_copy{};
    Counter fin_pad_hash{}, fin_pad_copy{}, fin_subpage{}, fin_drain_work{}, fin_drain_wait{}, fin_lookup_copy{};
    Counter padded_unaligned{}, padded_short{}, digest_absent{}, digest_changed{}, digest_forced{};
    Counter bind_runs{}, run_binds{}, bind_state{}, bind_program{}, bind_tex{}, bind_vertex{};
    Counter tex_run_count{}, tex_run_ops{}, tex_run_max{};
    Counter w24_first_use{}, w24_uid_collision{}, w24_serial_mismatch{}, w24_cb2_reject{}, w24_write_reject{}, w24_other_reject{};
    Counter w24_cb2_ubo{}, w24_cb2_handle{}, w24_cb2_same{}, w24_cb2_changed{};
    Counter w24_write_ubo_rev{}, w24_write_page_disjoint{}, w24_write_page_overlap{}, w24_write_ssbo_host_tex{};
    Counter lsh_miss_uid{}, lsh_miss_write{}, lsh_miss_cb2{}, lsh_miss_dyn{}, lsh_miss_other{};
    Counter prep_ops{}, prep_expanded{};
    Counter prep_state{}, prep_write{}, prep_draw{}, stage_buffer{};
    Counter submit_wait{}, submit_commit{}, memo_ineligible{}, draws{}, xfb_draws{}, uploads{};
    Counter clean_skip_bytes{}, clean_fast_bytes{}, span_hits{};
    Counter m_new{}, m_stale{}, m_np_host{}, m_np_slice{}, m_np_tex{}, m_short_bytes{}, m_clears{};
    Counter padded_upload_bytes{}, padded_slots{}, last_stage_hits{};

    Counter stage_hit{}, stage_miss{}, stage_handle{}, stage_indexed{}, prep_validate{}, subpage_uploads{}, decode_reallocs{};

    alignas(64) Counter record{};
    Counter memo_hit{}, memo_miss{}, rec_set_hit{}, rec_set_miss{}, hash_bytes{}, upload_bytes{}, vk_updates{}, rec_passes{};

    Counter rec_upload{}, rec_access{}, rec_sets{}, rec_pipe_draw{}, rec_ops{}, rec_targets{}, rec_shader{};
    Counter miss_first_use{}, miss_no_id{}, miss_layout{}, miss_dyn_backing{}, miss_other{}, dyn_back_range{};
    Counter dyn_back_pad{}, dyn_back_dev{}, dyn_back_base{}, dyn_back_slab{}, dyn_back_evict{};

    alignas(64) Counter rb_wait{};
    Counter rb_copy{}, rb_calls{}, rb_entries{}, rb_bytes{}, rb_inline{};

    alignas(64) Clock::time_point start = Clock::now();
    uint64_t start_fast = fast_now();
    uint64_t frames = 0;
    bool w24_diag = false;
    // Only the completion thread formats reports. Keep the growing diagnostic
    // line off its Win64 stack, allocated only when profiling is enabled.
    char line[4096];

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

    static bool strict_switch(const char* name) { return enabled(std::getenv(name)); }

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
        const auto total_us = average(prep_total) / 1000, decode_us = micros(decode), buffer_us = micros(buffer_stage);
        const auto validate_us = micros(prep_validate);
        const auto bind_runs_v = average(bind_runs), run_binds_v = average(run_binds);
        const auto bind_state_v = average(bind_state), bind_program_v = average(bind_program);
        const auto bind_tex_v = average(bind_tex), bind_vertex_v = average(bind_vertex);
        const auto tex_runs_v = average(tex_run_count), tex_run_ops_v = average(tex_run_ops);
        const auto tex_run_max_v = static_cast<double>(tex_run_max.exchange(0, std::memory_order_relaxed));
        const auto lsh_uid_v = average(lsh_miss_uid), lsh_write_v = average(lsh_miss_write);
        const auto lsh_cb2_v = average(lsh_miss_cb2), lsh_dyn_v = average(lsh_miss_dyn);
        const auto lsh_other_v = average(lsh_miss_other);
        const auto first_v = average(w24_first_use), uid_collision_v = average(w24_uid_collision);
        const auto serial_v = average(w24_serial_mismatch), cb2_v = average(w24_cb2_reject);
        const auto write_v = average(w24_write_reject), other_reject_v = average(w24_other_reject);
        const auto cb2_ubo_v = average(w24_cb2_ubo), cb2_handle_v = average(w24_cb2_handle);
        const auto cb2_same_v = average(w24_cb2_same), cb2_changed_v = average(w24_cb2_changed);
        const auto write_ubo_v = average(w24_write_ubo_rev), write_disjoint_v = average(w24_write_page_disjoint);
        const auto write_overlap_v = average(w24_write_page_overlap), write_ssbo_v = average(w24_write_ssbo_host_tex);
        const auto prep_state_v = micros(prep_state), prep_write_v = micros(prep_write), prep_draw_v = micros(prep_draw);
        const auto rec_access_v = micros(rec_access), rec_sets_v = micros(rec_sets), rec_pipe_v = micros(rec_pipe_draw);
        const auto frame_count = frames;
        // Texel buffers bypass the UBO/SSBO wrappers. Subtract the exact
        // buffer time nested in prepare_stage, including these other bindings.
        const auto external_buffer_us = std::max(0.0, buffer_us - micros(stage_buffer));
        const auto other_us = std::max(0.0, total_us - decode_us - prep_us - validate_us - external_buffer_us);
        std::snprintf(line, sizeof(line),
                      "ASAGIRI_PROFILE frames=%llu decode_us=%.1f buffer_stage_us=%.1f texture_prepare_us=%.1f "
                      "record_us=%.1f rb_wait_us=%.1f rb_copy_us=%.1f rb_calls=%.1f rb_entries=%.1f rb_kb=%.1f rb_inline=%.1f "
                      "submit_wait_us=%.1f draws=%.1f xfb_draws=%.1f uploads=%.1f "
                      "prep_stage_us=%.1f prep_total_us=%.1f submit_commit_us=%.1f "
                      "memo=%.1f/%.1f rec_set=%.1f/%.1f hash_kb=%.1f up_kb=%.1f vk_upd=%.1f passes=%.1f "
                      "clean_skip_kb=%.1f span_hit=%.1f clean_fast_kb=%.1f stage_ubo_us=%.1f memo_skip=%.1f "
                      "stage_ssbo_us=%.1f hash_wait_us=%.1f stage_self_us=%.1f "
                      "stage_hit_us=%.1f stage_miss_us=%.1f stage_handle_us=%.1f stage_indexed_us=%.1f "
                      "prep_validate_us=%.1f prep_other_us=%.1f subpage_uploads=%.1f decode_reallocs=%.1f "
                      "rec_upload_us=%.1f rec_access_us=%.1f rec_sets_us=%.1f rec_pipe_draw_us=%.1f "
                      "rec_ops_us=%.1f rec_targets_us=%.1f rec_shader_us=%.1f "
                      "first_use=%.1f no_id=%.1f layout=%.1f dyn_backing=%.1f other=%.1f dyn_back_range=%.1f "
                      "dyn_back_pad=%.1f dyn_back_dev=%.1f dyn_back_base=%.1f dyn_back_slab=%.1f dyn_back_evict=%.1f "
                      "prep_state_us=%.1f prep_write_us=%.1f prep_draw_us=%.1f "
                      "m_new=%.1f m_stale=%.1f m_np_host=%.1f m_np_slice=%.1f m_np_tex=%.1f "
                      "m_short_kb=%.1f m_clears=%.1f padded_up_kb=%.1f padded_slots=%llu "
                      "buf_find_us=%.1f buf_subpage_us=%.1f buf_defer_us=%.1f last_stage_hits=%.1f "
                      "fin_pad_hash_us=%.1f fin_pad_copy_us=%.1f fin_subpage_us=%.1f "
                      "fin_drain_work_us=%.1f fin_drain_wait_us=%.1f fin_lookup_copy_us=%.1f "
                      "fin_lookup_us=%.1f fin_page_copy_us=%.1f fin_subpage_copy_us=%.1f "
                      "padded_unaligned=%.1f padded_short=%.1f digest_absent=%.1f digest_changed=%.1f digest_forced=%.1f "
                      "prep_ops=%.1f prep_expanded=%.1f "
                      "bind_runs=%.1f run_binds=%.1f bind_state=%.1f bind_program=%.1f bind_tex=%.1f bind_vertex=%.1f "
                      "lsh_miss_uid=%.1f lsh_miss_write=%.1f lsh_miss_cb2=%.1f lsh_miss_dyn=%.1f lsh_miss_other=%.1f",
                      static_cast<unsigned long long>(frames), decode_us, buffer_us,
                      texture_us, average(record) / 1000, average(rb_wait) / 1000,
                      average(rb_copy) / 1000, average(rb_calls), average(rb_entries), average(rb_bytes) / 1024,
                      average(rb_inline), average(submit_wait) / 1000, average(draws), average(xfb_draws), average(uploads),
                      prep_us, total_us, average(submit_commit) / 1000,
                      average(memo_hit), average(memo_miss), average(rec_set_hit), average(rec_set_miss),
                      average(hash_bytes) / 1024, average(upload_bytes) / 1024, average(vk_updates), average(rec_passes),
                      average(clean_skip_bytes) / 1024, average(span_hits), average(clean_fast_bytes) / 1024,
                      ubo_us, average(memo_ineligible), ssbo_us, micros(hash_wait), self_us,
                      micros(stage_hit), micros(stage_miss), micros(stage_handle), micros(stage_indexed),
                      validate_us, other_us, average(subpage_uploads), average(decode_reallocs),
                      micros(rec_upload), rec_access_v, rec_sets_v, rec_pipe_v,
                      micros(rec_ops), micros(rec_targets), micros(rec_shader),
                      average(miss_first_use), average(miss_no_id), average(miss_layout), average(miss_dyn_backing),
                      average(miss_other), average(dyn_back_range), average(dyn_back_pad), average(dyn_back_dev),
                      average(dyn_back_base), average(dyn_back_slab), average(dyn_back_evict),
                      prep_state_v, prep_write_v, prep_draw_v,
                      average(m_new), average(m_stale), average(m_np_host), average(m_np_slice), average(m_np_tex),
                      average(m_short_bytes) / 1024, average(m_clears), average(padded_upload_bytes) / 1024,
                      static_cast<unsigned long long>(padded_slots.load(std::memory_order_relaxed)),
                      micros(buf_find), micros(buf_subpage), micros(buf_defer), average(last_stage_hits),
                      micros(fin_pad_hash), micros(fin_pad_copy), micros(fin_subpage), micros(fin_drain_work),
                      micros(fin_drain_wait), micros(fin_lookup_copy), micros(fin_lookup), micros(fin_page_copy),
                      micros(fin_subpage_copy), average(padded_unaligned), average(padded_short),
                      average(digest_absent), average(digest_changed), average(digest_forced), average(prep_ops),
                      average(prep_expanded),
                      bind_runs_v, run_binds_v, bind_state_v, bind_program_v, bind_tex_v, bind_vertex_v,
                      lsh_uid_v, lsh_write_v, lsh_cb2_v, lsh_dyn_v, lsh_other_v);
        log(user, ASAGIRI_LOG_INFO, line);
        if (w24_diag) {
            std::snprintf(line, sizeof(line),
                          "ASAGIRI_W24_DIAG frames=%llu lsh_uid=%.1f lsh_write=%.1f lsh_cb2=%.1f "
                          "lsh_dyn=%.1f lsh_other=%.1f bind_runs=%.1f run_binds=%.1f "
                          "bind_state=%.1f bind_program=%.1f bind_tex=%.1f bind_vertex=%.1f "
                          "tex_runs=%.1f tex_run_ops=%.1f tex_run_max=%.1f "
                          "first=%.1f uid_collision=%.1f serial=%.1f cb2=%.1f write=%.1f other=%.1f "
                          "cb2_ubo=%.1f cb2_handle=%.1f cb2_same=%.1f cb2_changed=%.1f "
                          "write_ubo_rev=%.1f write_page_disjoint=%.1f write_page_overlap=%.1f write_ssbo_host_tex=%.1f "
                          "first=%.1f uid_collision=%.1f serial=%.1f cb2=%.1f write=%.1f other=%.1f "
                          "cb2_ubo=%.1f cb2_handle=%.1f cb2_same=%.1f cb2_changed=%.1f "
                          "write_ubo=%.1f write_disjoint=%.1f write_overlap=%.1f write_ssbo_host_tex=%.1f "
                          "prep_state_us=%.1f prep_write_us=%.1f prep_draw_us=%.1f "
                          "rec_access_us=%.1f rec_sets_us=%.1f rec_pipe_draw_us=%.1f",
                          static_cast<unsigned long long>(frame_count), lsh_uid_v, lsh_write_v, lsh_cb2_v, lsh_dyn_v,
                          lsh_other_v, bind_runs_v, run_binds_v, bind_state_v, bind_program_v, bind_tex_v,
                          bind_vertex_v, tex_runs_v, tex_run_ops_v, tex_run_max_v,
                          first_v, uid_collision_v, serial_v, cb2_v, write_v, other_reject_v,
                          cb2_ubo_v, cb2_handle_v, cb2_same_v, cb2_changed_v,
                          write_ubo_v, write_disjoint_v, write_overlap_v, write_ssbo_v,
                          first_v, uid_collision_v, serial_v, cb2_v, write_v, other_reject_v,
                          cb2_ubo_v, cb2_handle_v, cb2_same_v, cb2_changed_v,
                          write_ubo_v, write_disjoint_v, write_overlap_v, write_ssbo_v,
                          prep_state_v, prep_write_v, prep_draw_v,
                          rec_access_v, rec_sets_v, rec_pipe_v);
            log(user, ASAGIRI_LOG_INFO, line);
        }
        frames = 0;
        start = now;
        start_fast = now_fast;
    }
};

// Each accumulator is private to the submitter or recorder until its batch flush.
class BatchTimer {
    uint64_t* accum_;
    uint64_t start_;
public:
    BatchTimer(bool enabled, uint64_t& accum) : accum_(enabled ? &accum : nullptr) {
        if (enabled) { start_ = Profile::fast_now(); }
    }
    // End one exclusive slice and start the next at the same timestamp.
    void split(uint64_t& next) {
        if (!accum_) { return; }
        const auto now = Profile::fast_now();
        *accum_ += now - start_;
        start_ = now;
        accum_ = &next;
    }
    uint64_t finish(uint64_t nested = 0) {
        if (!accum_) { return 0; }
        const auto elapsed = Profile::fast_now() - start_;
        *accum_ += elapsed - std::min(elapsed, nested);
        accum_ = nullptr;
        return elapsed;
    }
    ~BatchTimer() { finish(); }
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
