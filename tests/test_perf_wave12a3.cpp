// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "backend.h"
#include "record_counts.h"
#include "textured_fixture.h"

#include <barrier>
#include <cmath>
#include <cstdlib>

const asagiri_res::Profile* asagiri_test_profile(asagiri*);
const void* asagiri_test_pooled_batch(asagiri*);
bool asagiri_test_has_reader(asagiri*);
asagiri_res::BufferCache& asagiri_test_buffers(asagiri*);
extern thread_local bool asagiri_test_fail_publication;

namespace asagiri_res {
struct BufferCacheTest {
    enum Status { missing, dirty, clean };
    static Status status(BufferCache& cache, uint64_t page) {
        std::lock_guard lock(cache.digest_mutex_);
        bool marked = false;
        if (!cache.digests_.find(page, &marked)) { return missing; }
        return marked ? clean : dirty;
    }
};
} // namespace asagiri_res

namespace {
using namespace std::chrono_literals;
using namespace asagiri_res;

void check(bool ok, const char* why) {
    if (!ok) { std::fprintf(stderr, "wave12a3: %s\n", why); std::abort(); }
}

void enable(bool on) {
#ifdef _WIN32
    _putenv_s("SNX_ARCEUS_ASAGIRI_PROFILE", "");
    _putenv_s("ASAGIRI_PROFILE", on ? "1" : "0");
#else
    unsetenv("SNX_ARCEUS_ASAGIRI_PROFILE");
    setenv("ASAGIRI_PROFILE", on ? "1" : "0", 1);
#endif
}

void append(Words& ops, uint32_t code, std::initializer_list<uint32_t> raw) {
    const auto bytes = uint32_t(raw.size() * 4);
    ops.insert(ops.end(), {code, bytes, bytes, 0});
    ops.insert(ops.end(), raw);
}

void read(Fixture& f, uint32_t addr, uint32_t bytes) {
    const asagiri_range r{sizeof(r), kVersion, addr, bytes};
    check(asagiri_range_need_read(f.instance, &r) == ASAGIRI_RESULT_OK, "range read");
}

uint32_t word(const std::vector<uint8_t>& bytes, unsigned offset) {
    uint32_t result;
    std::memcpy(&result, bytes.data() + offset, sizeof(result));
    return result;
}

// Keep the writer fence in the range table until each reader has made its decision.
// Count the calling thread's waits separately from both retirement and device readback.
void fenced_reads() {
    Fixture f;
    check(f.init(), "fence fixture");
    constexpr uint32_t base = 0x10000, src = 0x20000, event = 0x30000;
    auto& bytes = f.memory[base];
    bytes.assign(256, 0xcd);
    f.memory[src].assign(4, 0x55);
    auto& e = f.events[event];
    e.size = sizeof(e);
    e.version = kVersion;
    e.pool = 0x41000;
    e.gpu_address = base + 12;
    Words list;
    append(list, kNvnOpUpdateUniform, {base, 0, 256, 0, 2, 0, 42, 43});
    append(list, kNvnOpReportValue, {77, 0, base + 8, 0});
    append(list, kNvnOpSignalEvent, {event, 0, 1, 0, 123, 0});
    append(list, kNvnOpClearBuffer, {base + 16, 0, 4, 0, 91, 0});
    append(list, kNvnOpCopyBuffer, {src, 0, base + 20, 0, 4, 0});

    static Fixture* active;
    active = &f;
    static unsigned waits;
    static bool pending, release;
    auto& vk = asagiri_test_loader(f.instance);
    static const auto wait = vk.waitForFences;
    vk.waitForFences = [](VkDevice dev, uint32_t count, const VkFence* fences, VkBool32 all, uint64_t timeout) {
        if (count == 1 && fences[0] == active->fence) {
            if (std::this_thread::get_id() == active->submitter) {
                ++waits;
            } else {
                std::unique_lock lock(active->mutex);
                pending = true;
                active->cv.notify_all();
                check(active->cv.wait_for(lock, 10s, [] { return release; }), "release completion");
            }
        }
        return wait(dev, count, fences, all, timeout);
    };
    VkFenceCreateInfo fi{};
    fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    check(f.ctx.vk.createFence(f.ctx.device, &fi, nullptr, &f.fence) == VK_SUCCESS, "writer fence");
    const asagiri_command_list commands{sizeof(commands), kVersion, list.data(), list.size() * 4};
    asagiri_submission sub{};
    sub.size = sizeof(sub);
    sub.version = kVersion;
    sub.sync_token = 1;
    sub.completion_fence = handle_to_u64(f.fence);
    sub.command_list_count = 1;
    sub.command_lists = &commands;
    check(asagiri_submission_submit(f.instance, &sub, nullptr) == ASAGIRI_RESULT_OK, "submit");
    {
        std::unique_lock lock(f.mutex);
        check(f.cv.wait_for(lock, 10s, [] { return pending; }), "completion gate");
    }
    read(f, base, 8);
    check(!waits && word(bytes, 0) == 42 && word(bytes, 4) == 43, "immediate pair");
    const auto* p = asagiri_test_profile(f.instance);
    check(p && p->rb_calls == 1 && p->rb_inline == 1 && p->rb_entries == 1 && p->rb_bytes == 8 &&
          !p->rb_wait, "single-lock immediate read without writer wait path");
    bytes[1] = 0xab;
    read(f, base, 8);
    check(!waits && bytes[1] == 0xab && p->rb_calls == 2 && p->rb_inline == 1 && p->rb_entries == 1 &&
          p->rb_bytes == 8 && !p->rb_wait, "clean range is not copied twice");
    read(f, base + 8, 4);
    check(waits == 1 && word(bytes, 8) == 77, "ReportValue must wait for its writer");
    read(f, base + 12, 4);
    check(waits == 2 && word(bytes, 12) == 123, "SignalEvent must wait for its writer");
    read(f, base + 16, 8);
    check(waits == 3 && word(bytes, 16) == 91 && word(bytes, 20) == 0x55555555, "mixed immediate and device wait");
    {
        std::lock_guard lock(f.mutex);
        release = true;
        f.cv.notify_all();
    }
    asagiri_test_wait_retired(f.instance);
}

void concurrent_reads() {
    constexpr uint32_t base = 0x40000, rounds = 32;
    Fixture f;
    static unsigned probes;
    f.find_run = [](void* data, uint64_t addr, uint64_t length, uint64_t* run) {
        auto& fixture = *static_cast<Fixture*>(data);
        // Re-enter range_mutex during the callback and confirm that shutdown cannot retire this mapping.
        check(asagiri_test_has_reader(fixture.instance), "mapping lifetime pin");
        ++probes;
        auto* p = Fixture::find(data, addr, length);
        *run = p ? length : 0;
        return p;
    };
    check(f.init(), "concurrent fixture");
    auto& bytes = f.memory[base];
    bytes.assign(512, 0xcd);
    auto update = [&](unsigned i) {
        Words list;
        append(list, kNvnOpUpdateUniform, {base, 0, 512, 8 * i, 2, 0, 42 + i, 43 + i});
        check(f.submit(list), "concurrent submit");
    };
    update(0);
    // Read the current pair while invalidating the previous one and submitting the next.
    // Guest addresses are disjoint so the expected contents are independent of scheduling.
    std::barrier phase(3);
    std::thread reader([&] {
        for (unsigned i = 0; i < rounds; ++i) {
            phase.arrive_and_wait();
            read(f, base + i * 8, 8);
            check(word(bytes, i * 8) == 42 + i && word(bytes, i * 8 + 4) == 43 + i, "concurrent bytes");
            phase.arrive_and_wait();
        }
    });
    std::thread writer([&] {
        for (unsigned i = 0; i < rounds; ++i) {
            phase.arrive_and_wait();
            const asagiri_range r{sizeof(r), kVersion, base + (i ? (i - 1) * 8 : 504), 8};
            check(asagiri_range_need_write(f.instance, &r) == ASAGIRI_RESULT_OK, "concurrent invalidation");
            phase.arrive_and_wait();
        }
    });
    for (unsigned i = 0; i < rounds; ++i) {
        phase.arrive_and_wait();
        update(i + 1);
        phase.arrive_and_wait();
    }
    reader.join();
    writer.join();
    check(probes == rounds, "single mapping probe per read");
}

void split_commit() {
    using T = BufferCacheTest;
    constexpr uint32_t src = 0x80000, dst = 0x90000, page = 4096;
    Fixture f;
    check(f.init(), "split fixture");
    auto& cache = asagiri_test_buffers(f.instance);
    cache.set_trust_write_notify(true);
    BufferPlan plan;
    std::string error;
    cache.begin_prepare();
    plan.digests.emplace_back(src, asagiri_mem::Digest128{1, 2});
    plan.digests.emplace_back(dst, asagiri_mem::Digest128{3, 4});
    check(plan.write({dst, page}, error), "write supersedes staged input");
    cache.commit_clean_digests(plan);
    check(T::status(cache, src) == T::clean && T::status(cache, dst) == T::missing,
          "only read-only inputs publish before the range lock");
    std::thread writer([&] {
        const asagiri_range r{sizeof(r), kVersion, src + 1, 1};
        check(asagiri_range_need_write(f.instance, &r) == ASAGIRI_RESULT_OK, "write between phases");
    });
    writer.join();
    RangeTable live;
    const RangeWrite old{dst, page, 21, 0, 0, 0, {}, 1};
    const RangeWrite next{dst, page, 22, 0, 0, 0, {}, 2};
    live.mark_gpu_written_batch({&old, 1});
    const PendingDigest seed{dst, 21, 1, {5, 6}};
    cache.seed_digests({&seed, 1}, live);
    check(T::status(cache, dst) != T::missing, "old writer may seed until publication");
    live.mark_gpu_written_batch({&next, 1});
    cache.commit_writes(plan);
    cache.seed_digests({&seed, 1}, live);
    check(T::status(cache, src) == T::dirty && T::status(cache, dst) == T::missing,
          "guest invalidation survives and stale writer cannot reseed");

    // The clean phase must be rolled back if reserving the range table fails.
    f.memory[src].assign(page, 0x76);
    f.memory[dst].assign(page, 0);
    Words list;
    append(list, kNvnOpCopyBuffer, {src, 0, dst, 0, page, 0});
    asagiri_test_fail_publication = true;
    check(!f.submit(list), "refuse range publication");
    asagiri_test_fail_publication = false;
    check(T::status(cache, src) == T::missing && f.submit(list), "retry uploads uncommitted input");
    read(f, dst, page);
    check(f.memory[dst] == f.memory[src], "exact bytes after failed publication");
}

void profiling(bool enabled) {
    enable(enabled);
    Fixture f;
    check(f.init(), "profile fixture");
    setup(f);
    const auto* p = asagiri_test_profile(f.instance);
    check(bool(p) == enabled, "profile opt-in");
    check(f.submit(draw(0, kFloat), kTarget) && verify(f, 0), "profile draw");
    asagiri_test_wait_retired(f.instance);
    const auto* b = static_cast<const Batch*>(asagiri_test_pooled_batch(f.instance));
    check(b && !b->plan.profile && !b->prof_decode_ticks && !b->prof_prep_stage_ticks, "no live batch timers");
    if (!p) {
        uint64_t ticks = 0;
        { BatchTimer timer(p != nullptr, ticks); }
        check(!ticks, "disabled timers");
        return;
    }
    // No submission or completion can race the explicit report after the retirement rendezvous.
    auto& profile = *const_cast<Profile*>(p);
    const auto report = [&] {
        std::string line;
        profile.report(profile.start + 5s, profile.start_fast + 5000000000ull, false,
                       [](void* data, asagiri_log_level, const char* msg) { *static_cast<std::string*>(data) = msg; },
                       &line);
        check(line.starts_with("ASAGIRI_PROFILE "), "profile header");
        return line;
    };
    const auto line = report();
    const auto drained = report();
    auto field = [](const std::string& text, const std::string& name) {
        const auto pos = text.find(" " + name + "=");
        check(pos != std::string::npos, name.c_str());
        const auto* start = text.c_str() + pos + name.size() + 2;
        char* end;
        const auto value = std::strtod(start, &end);
        check(end != start && (!*end || *end == ' ') && std::isfinite(value) && value >= 0, name.c_str());
        return value;
    };
    for (const auto* name : {"stage_hit_us", "stage_miss_us", "stage_handle_us", "stage_indexed_us",
                             "prep_validate_us", "prep_other_us", "subpage_uploads", "decode_reallocs",
                             "rec_upload_us", "rec_access_us", "rec_sets_us", "rec_pipe_draw_us",
                             "first_use", "no_id", "layout", "dyn_backing", "other"}) {
        field(line, name);
        check(field(drained, name) == 0, "sub-timer drain");
    }
    for (const auto* name : {"stage_miss_us", "prep_validate_us", "rec_upload_us", "rec_sets_us", "rec_pipe_draw_us"}) {
        check(field(line, name) > 0, name);
    }
}
} // namespace

int main() {
    enable(true);
    fenced_reads();
    enable(false);
    concurrent_reads();
    split_commit();
    profiling(false);
    profiling(true);
}
