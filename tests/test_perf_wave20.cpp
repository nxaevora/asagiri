// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "backend.h"
#include "record_counts.h"
#include "textured_fixture.h"

#include <cstdlib>
#include <string>

asagiri_res::BufferCache& asagiri_test_buffers(asagiri*);
const asagiri_res::Profile* asagiri_test_profile(asagiri*);

#define CHECK(...) do { if (!(__VA_ARGS__)) { \
    std::fprintf(stderr, "wave20 line %d: %s\n", __LINE__, #__VA_ARGS__); std::abort(); \
} } while (false)

static void set_test_env(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) { setenv(name, value, 1); }
    else { unsetenv(name); }
#endif
}

#include "hash_fixture.h"

namespace {
using namespace asagiri_res;

void dense_binds(Fixture& f) {
    auto backend = std::make_unique<Backend>();
    asagiri_objects::Cache objects;
    asagiri_create_info info{};
    backend->init(f.ctx.device, f.ctx.vk.loader, info, objects);
    auto full = std::make_unique<Batch>(), fast = std::make_unique<Batch>();
    auto reference = std::make_unique<QueueState>();
    auto replay = std::make_unique<State>(), expected = std::make_unique<State>();
    auto profile = std::make_unique<Profile>();
    fast->plan.profile = profile.get();
    DecodedStream a, b;
    std::string error;
    auto decode = [&](const Words& list, DecodedStream& stream, ProgramDecode mode) {
        return decode_command_stream_append(reinterpret_cast<const uint8_t*>(list.data()), list.size() * 4,
                                            stream, error, nullptr, mode);
    };
    uint32_t seed = 17;
    auto next = [&] { return (seed = seed * 1664525 + 1013904223) >> 8; };
    for (unsigned round = 0; round < 250; ++round) {
        Words list;
        for (unsigned i = 0; i < 100; ++i) {
            if (i && i < 99 && next() % 8 == 0) {
                list.insert(list.end(), {kNvnOpSetAlphaRef, 8, 8, 0, bits(0.5f), 0});
                continue;
            }
            const auto kind = next() % 4;
            list.insert(list.end(), {kNvnOpBindBuffer, 32, 32, 0, kind, kind == 3 ? 0 : next() % 6,
                                     next() % (kind == 3 ? 4 : 16), 0, next(), 1, next() % 8 * 16, 0});
        }
        CHECK(decode(list, a, ProgramDecode::Full) && decode(list, b, ProgramDecode::Submission));
        CHECK(b.ops[b.lists.back().op_begin].offset == 0 && b.ops.back().code == kBindBufferRun);
        size_t index = a.lists.back().op_begin;
        for (auto& op : std::span(b.ops).subspan(b.lists.back().op_begin)) {
            CHECK(op.offset == a.ops[index].offset);
            if (op.code != kBindBufferRun) { CHECK(op.code == a.ops[index++].code); continue; }
            const auto [first, count] = op.bind_run;
            for (auto& bind : std::span(b.binds).subspan(first, count)) {
                const auto& src = a.ops[index++];
                CHECK(src.code == kNvnOpBindBuffer);
                BindBuffer old{};
                std::memcpy(static_cast<void*>(&old), src.data, sizeof(src.data));
                CHECK(bind.kind == old.kind && bind.stage == old.stage && bind.slot == old.slot &&
                      bind.addr == old.addr && bind.size == old.size);
            }
        }
        CHECK(index == a.ops.size());
        CHECK(!backend->prepare_stream(*full, *reference, a, a.lists.back(), error));
        CHECK(!backend->prepare_stream(*fast, backend->queue, b, b.lists.back(), error));
        auto same = [](const State& x, const State& y) {
            CHECK(x.bindings == y.bindings && x.dirty_mask == y.dirty_mask && x.vb_dirty_mask == y.vb_dirty_mask);
        };
        same(reference->state, backend->queue.state);
        CHECK(full->ssbo_bind_rev == fast->ssbo_bind_rev);
        CHECK(backend->record(*full, VK_NULL_HANDLE, *expected, a, a.lists.back(), error));
        CHECK(backend->record(*fast, VK_NULL_HANDLE, *replay, b, b.lists.back(), error));
        same(*expected, *replay);
    }
    CHECK(fast->prof_prep_ops == 25000 && fast->prof_run_binds == b.binds.size() && fast->prof_bind_runs >= 250);
    fast->flush_profile_ticks();
    CHECK(profile->prep_ops == 25000 && profile->run_binds == b.binds.size());
    std::string line;
    profile->rec_access = 120000;
    profile->rec_sets = 230000;
    profile->rec_pipe_draw = 340000;
    profile->frames = 1;
    profile->report(Profile::Clock::now(), Profile::fast_now(), false,
                    [](void* out, asagiri_log_level, const char* msg) { *static_cast<std::string*>(out) = msg; }, &line);
    for (auto key : {"bind_runs=", "run_binds=", "lsh_miss_uid=", "lsh_miss_write=", "lsh_miss_cb2=",
                     "lsh_miss_dyn=", "lsh_miss_other=", "fin_lookup_us=", "fin_page_copy_us=", "fin_subpage_copy_us="}) {
        CHECK(line.find(key) != std::string::npos);
    }
    CHECK(line.find("ASAGIRI_W24_DIAG") == std::string::npos);
    CHECK(line.find("rec_access_us=120.0") != std::string::npos &&
          line.find("rec_sets_us=230.0") != std::string::npos &&
          line.find("rec_pipe_draw_us=340.0") != std::string::npos);
    line.clear();
    profile->w24_first_use = 4;
    profile->w24_uid_collision = 3;
    profile->w24_serial_mismatch = 2;
    profile->w24_cb2_reject = 5;
    profile->w24_cb2_ubo = 2;
    profile->w24_cb2_handle = 3;
    profile->w24_cb2_changed = 4;
    profile->w24_write_reject = 6;
    profile->w24_write_ubo_rev = 2;
    profile->w24_write_page_overlap = 2;
    profile->w24_write_ssbo_host_tex = 1;
    profile->tex_run_count = 7;
    profile->tex_run_ops = 21;
    profile->tex_run_max = 6;
    profile->rec_access = 120000;
    profile->rec_sets = 230000;
    profile->rec_pipe_draw = 340000;
    profile->w24_diag = true;
    profile->frames = 1;
    profile->report(Profile::Clock::now(), Profile::fast_now(), false,
                    [](void* out, asagiri_log_level, const char* msg) {
                        auto& text = *static_cast<std::string*>(out);
                        if (!text.empty()) { text += '\n'; }
                        text += msg;
                    }, &line);
    CHECK(line.find("ASAGIRI_PROFILE frames=1") != std::string::npos &&
          line.find("ASAGIRI_W24_DIAG frames=1") != std::string::npos &&
          line.find("rec_access_us=120.0") != std::string::npos &&
          line.find("rec_sets_us=230.0") != std::string::npos &&
          line.find("rec_pipe_draw_us=340.0") != std::string::npos &&
          line.find("lsh_cb2=") != std::string::npos && line.find("bind_tex=") != std::string::npos &&
          line.find("first=4.0") != std::string::npos && line.find("cb2_ubo=2.0") != std::string::npos &&
          line.find("cb2_handle=3.0") != std::string::npos && line.find("write_ubo_rev=2.0") != std::string::npos &&
          line.find("tex_run_max=6.0") != std::string::npos &&
          line.find("rec_pipe_draw_us=") != std::string::npos);
    auto once = [&](std::string_view key) {
        const auto first = line.find(key);
        return first != std::string::npos && line.find(key, first + key.size()) == std::string::npos;
    };
    CHECK(once("first=") && once("uid_collision=") && once("serial=") && once("cb2_ubo=") &&
          once("cb2_handle=") && once("write_ubo_rev=") && once("write_page_overlap=") &&
          once("write_ssbo_host_tex=") && once("tex_run_max="));
    CHECK(!profile->prep_ops && !profile->run_binds);
    const auto saved = b.binds.size();
    Words bad{kNvnOpBindBuffer, 32, 32, 0, 0, 0, 1, 0, 64, 0, 16, 0,
              kNvnOpBindBuffer, 56, 32, 24, 1, 0, 1, 0, 64, 0, 16, 0, 123, 24, 0, 0, 0, 0};
    CHECK(!decode(bad, a, ProgramDecode::Full));
    const auto reason = error;
    CHECK(!decode(bad, b, ProgramDecode::Submission) && error == reason && saved == b.binds.size());
    b.clear();
    CHECK(b.binds.empty());
}

void stamps() {
    constexpr uint64_t base = 0x800000, region = 65536;
    auto storage = std::make_unique<BufferPlan>();
    auto& plan = *storage;
    auto guest = std::make_unique<Fixture>();
    guest->memory[base].resize(region);
    auto cache = std::make_unique<BufferCache>();
    auto profile = std::make_unique<Profile>();
    asagiri_callbacks cb{};
    cb.memory_find = Fixture::find;
    std::string error;
    plan.serial = 1;
    plan.profile = profile.get();
    plan.defer_subpages = true;
    cache->begin_prepare();
    constexpr Span a{base + 32, 16};
    auto stage = [&] { CHECK(cache->stage(plan, a, "ubo", cb, guest.get(), error)); };
    stage();
    CHECK(plan.write({base + region, 4}, error));
    CHECK(stage_fast_hit(plan, a) && plan.span_hits == 1);
    CHECK(plan.write({base + region * 1024, 4}, error));
    CHECK(!stage_fast_hit(plan, a));
    stage();
    CHECK(plan.write({base + region - 1, 2}, error));
    CHECK(!stage_fast_hit(plan, a));
    stage();
    CHECK(plan.write(a, error) && !stage_fast_hit(plan, a));
    auto hit = std::make_unique<LastStageHit>();
    hit->track(plan, a);
    CHECK(hit->unchanged(plan));
    CHECK(plan.write({base + 2 * region, 64 * region + 1}, error));
    CHECK(!hit->unchanged(plan) && !stage_fast_hit(plan, a));
    plan.reset();
    CHECK(!plan.stamp(base).page && !plan.stamp(base).large);
    plan.stamp_write({base, 0});
    CHECK(!plan.write_stamp_gen_);
    plan.stamp_write({UINT64_MAX - 1, 4});
    CHECK(plan.large_write_gen_ == 1);
    plan.write_stamp_gen_ = UINT32_MAX;
    plan.stamp_write(a);
    CHECK(plan.large_write_gen_ == 2 && plan.stamp(base).page == 1);
    hit->track(plan, {base, region * 17});
    CHECK(hit->overflow);
    cache->end_prepare();
}

void stage_writes() {
    // The VS samples from a handle-only bank distinct from its dynamic UBO.
    Bindings<2> vs{kVs.header, {kVs.entries[0], kFs.entries[1]}};
    vs.header.entry_count = 2;
    vs.entries[1].source_bank = 4;
    vs.entries[1].source_offset = 0;
    vs.entries[1].aux_flags |= 1u << 20;
    auto guest = std::make_unique<Fixture>();
    auto& f = *guest;
    CHECK(f.init());
    setup(f);
    f.shaders[0].binding_layout = &vs;
    f.shaders[0].binding_layout_size = sizeof(vs);
    constexpr uint32_t bank = 0x600000, handle = (1u << 20) | 1;
    f.memory[bank].resize(256);
    std::memcpy(f.memory[bank].data(), &handle, 4);
    auto start = draw(0, kFloat);
    const Words issue(start.end() - 14, start.end());
    start.insert(start.end() - 14, {kNvnOpBindBuffer, 32, 32, 0, 0, 0, 1, 0, bank, 0, 16, 0});
    CHECK(f.submit(start, kTarget) && verify(f, 0));
    asagiri_test_wait_retired(f.instance);
    const auto& p = *asagiri_test_profile(f.instance);
    auto check = [&](uint32_t address, unsigned expected) {
        auto list = start;
        const auto hits = p.last_stage_hits.load();
        list.insert(list.end(), {kNvnOpReportValue, 16, 16, 0, 77, 0, address, 0});
        list.insert(list.end(), issue.begin(), issue.end());
        CHECK(f.submit(list, kTarget) && verify(f, 0));
        asagiri_test_wait_retired(f.instance);
        CHECK(p.last_stage_hits == hits + expected);
    };
    // The FS has storage bindings and must always use full validation.
    check(0xd00000, 1);
    check(bank + 64, 0);
    check(kUniform + 64, 0);
    check(kUniform + 1024 * 65536, 0);
    CHECK(p.lsh_miss_write >= 7);
}
} // namespace

int main() {
    Batch reset_check;
    reset_check.w24_first_use = reset_check.w24_cb2_reject = reset_check.prof_tex_run_count = 9;
    reset_check.reset();
    CHECK(!reset_check.w24_first_use && !reset_check.w24_cb2_reject && !reset_check.prof_tex_run_count);
    set_test_env("ASAGIRI_PROFILE", "1");
    struct SwitchEnv { const char* plain; const char* prefixed; };
    constexpr SwitchEnv switches[] = {
        {"ASAGIRI_W24_DIAG", "SNX_ARCEUS_ASAGIRI_W24_DIAG"},
        {"ASAGIRI_W24_CB2", "SNX_ARCEUS_ASAGIRI_W24_CB2"},
        {"ASAGIRI_W24_WRITES", "SNX_ARCEUS_ASAGIRI_W24_WRITES"},
        {"ASAGIRI_W24_TEX_RUN", "SNX_ARCEUS_ASAGIRI_W24_TEX_RUN"},
        {"ASAGIRI_W24_PIPE", "SNX_ARCEUS_ASAGIRI_W24_PIPE"},
    };
    for (const auto& sw : switches) {
        set_test_env(sw.plain, nullptr);
        set_test_env(sw.prefixed, nullptr);
        CHECK(!Profile::strict_switch(sw.plain));
        set_test_env(sw.plain, "true");
        CHECK(!Profile::strict_switch(sw.plain));
        set_test_env(sw.plain, "0");
        CHECK(!Profile::strict_switch(sw.plain));
        set_test_env(sw.plain, "1");
        CHECK(Profile::strict_switch(sw.plain));
        set_test_env(sw.plain, nullptr);
        set_test_env(sw.prefixed, "true");
        CHECK(!Profile::strict_switch(sw.plain));
        set_test_env(sw.prefixed, "0");
        CHECK(!Profile::strict_switch(sw.plain));
        set_test_env(sw.prefixed, "1");
        CHECK(Profile::strict_switch(sw.plain));
        set_test_env(sw.prefixed, nullptr);
    }
    stamps();
    hash_fixture::run();
    stage_writes();
    auto f = std::make_unique<Fixture>();
    CHECK(f->init());
    setup(*f);
    dense_binds(*f);
    CHECK(f->submit(draw(0, kScaled), kTarget) && verify(*f, 0));
}
