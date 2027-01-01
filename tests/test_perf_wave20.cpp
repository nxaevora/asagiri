// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "backend.h"
#include "record_counts.h"
#include "textured_fixture.h"

#include <cstdlib>
#include <string>

asagiri_res::BufferCache& asagiri_test_buffers(asagiri*);
const asagiri_res::Profile* asagiri_test_profile(asagiri*);
const asagiri_res::QueueState& asagiri_test_queue_state(asagiri*);
size_t asagiri_test_last_texture_run_count(asagiri*);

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

std::vector<std::pair<uint64_t, uint64_t>>* g_texture_run_reads = nullptr;

void* trace_texture_run_read(void* data, uint64_t address, uint64_t length, uint64_t* out_length) {
    if (g_texture_run_reads) { g_texture_run_reads->emplace_back(address, length); }
    if (out_length) { *out_length = 0; }
    return Fixture::find(data, address, length);
}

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

void texture_runs(Fixture& f) {
    using namespace asagiri_op;
    Backend backend;
    asagiri_objects::Cache objects;
    asagiri_create_info info{};
    info.user_data = &f;
    info.callbacks.object_find = Fixture::object;
    backend.init(f.ctx.device, f.ctx.vk.loader, info, objects);
    auto bind = [](Words& list, uint32_t stage, uint32_t slot, uint64_t handle) {
        list.insert(list.end(), {kNvnOpBindTexture, 24, 24, 0, stage, slot, uint32_t(handle),
                                 uint32_t(handle >> 32), 0, 0});
    };
    auto append_list = [&](const Words& words, DecodedStream& stream, bool compact) {
        std::string error;
        return decode_command_stream_append(reinterpret_cast<const uint8_t*>(words.data()), words.size() * 4,
                                            stream, error, nullptr, ProgramDecode::Submission, compact);
    };

    Words first;
    std::vector<size_t> prefix_ends;
    bind(first, 1, 2, 0x10001); prefix_ends.push_back(first.size());
    bind(first, 1, 2, 0x20002); prefix_ends.push_back(first.size());
    bind(first, 1, 2, 0x20002); prefix_ends.push_back(first.size());
    first.insert(first.end(), {kNvnOpSetAlphaRef, 8, 8, 0, bits(0.5f), 0}); prefix_ends.push_back(first.size());
    bind(first, 2, 3, 0x30003); prefix_ends.push_back(first.size());
    bind(first, 2, 3, 0x40004); prefix_ends.push_back(first.size());
    first.insert(first.end(), {kNvnOpSetAlphaRef, 8, 8, 0, bits(0.25f), 0}); prefix_ends.push_back(first.size());
    bind(first, 4, 5, 0x60006); prefix_ends.push_back(first.size());
    Words second;
    bind(second, 3, 4, 0x50005);

    DecodedStream baseline, compact;
    CHECK(append_list(first, baseline, false) && append_list(second, baseline, false));
    CHECK(append_list(first, compact, true) && append_list(second, compact, true));
    CHECK(baseline.lists.size() == 2 && compact.lists.size() == 2);
    CHECK(baseline.lists[0].logical_count == 8 && compact.lists[0].logical_count == 8 &&
          baseline.lists[1].logical_count == 1 && compact.lists[1].logical_count == 1);
    CHECK(compact.lists[0].op_count == 5 && compact.lists[1].op_count == 1 &&
          compact.texture_runs.size() == 5 && compact.ops[0].code == kBindTextureRun &&
          compact.ops[2].code == kBindTextureRun && compact.ops[3].code == kNvnOpSetAlphaRef &&
          compact.ops[4].code == kNvnOpBindTexture && compact.ops[5].code == kNvnOpBindTexture);
    const auto [first_run, first_count] = compact.ops[0].texture_run;
    const auto [second_run, second_count] = compact.ops[2].texture_run;
    CHECK(first_run == 0 && first_count == 3 && compact.texture_runs[0].offset == 0 &&
          compact.texture_runs[1].offset == 40 && compact.texture_runs[2].offset == 80);
    CHECK(second_run == 3 && second_count == 2 && compact.texture_runs[3].offset == 144 &&
          compact.texture_runs[4].offset == 184);

    Batch base_batch, compact_batch;
    Profile base_profile, compact_profile;
    base_batch.plan.profile = &base_profile;
    compact_batch.plan.profile = &compact_profile;
    QueueState base_state, compact_state;
    std::string prepare_error;
    for (size_t i = 0; i < baseline.lists.size(); ++i) {
        CHECK(!backend.prepare_stream(base_batch, base_state, baseline, baseline.lists[i], prepare_error));
        CHECK(!backend.prepare_stream(compact_batch, compact_state, compact, compact.lists[i], prepare_error));
        CHECK(base_state.state.bindings == compact_state.state.bindings &&
              base_state.state.dirty_mask == compact_state.state.dirty_mask &&
              base_state.state.dynamic_dirty_mask == compact_state.state.dynamic_dirty_mask);
    }
    auto expected = std::make_unique<State>(), replay = std::make_unique<State>();
    for (size_t i = 0; i < baseline.lists.size(); ++i) {
        std::string error;
        CHECK(backend.record(base_batch, VK_NULL_HANDLE, *expected, baseline, baseline.lists[i], error));
        CHECK(backend.record(compact_batch, VK_NULL_HANDLE, *replay, compact, compact.lists[i], error));
        CHECK(expected->bindings == replay->bindings && expected->dirty_mask == replay->dirty_mask);
    }
    CHECK(base_state.state.bindings.cb2_rev[1] == 2 && base_state.state.bindings.cb2_rev[2] == 2 &&
          base_state.state.bindings.cb2_rev[3] == 1 && base_state.state.bindings.cb2_rev[4] == 1);
    CHECK(base_batch.prof_prep_ops == 9 && compact_batch.prof_prep_ops == 9 &&
          base_batch.prof_bind_tex == 7 && compact_batch.prof_bind_tex == 7);

    for (size_t prefix = 0; prefix < prefix_ends.size(); ++prefix) {
        Words words(first.begin(), first.begin() + prefix_ends[prefix]);
        DecodedStream base_prefix, compact_prefix;
        CHECK(append_list(words, base_prefix, false) && append_list(words, compact_prefix, true));
        CHECK(base_prefix.lists.front().logical_count == prefix + 1 &&
              compact_prefix.lists.front().logical_count == prefix + 1);
        QueueState base_prefix_state, compact_prefix_state;
        Batch base_prefix_batch, compact_prefix_batch;
        std::string prefix_error;
        CHECK(!backend.prepare_stream(base_prefix_batch, base_prefix_state, base_prefix,
                                      base_prefix.lists.front(), prefix_error));
        CHECK(!backend.prepare_stream(compact_prefix_batch, compact_prefix_state, compact_prefix,
                                      compact_prefix.lists.front(), prefix_error));
        CHECK(base_prefix_state.state.bindings == compact_prefix_state.state.bindings &&
              base_prefix_state.state.dirty_mask == compact_prefix_state.state.dirty_mask &&
              base_prefix_state.state.dynamic_dirty_mask == compact_prefix_state.state.dynamic_dirty_mask);
    }

    auto native_bind = [&](Words& list, uint32_t slot, uint64_t handle, uint64_t object) {
        list.insert(list.end(), {kNvnOpBindTexture, 48, 24, 24, 1, slot, uint32_t(handle),
                                 uint32_t(handle >> 32), 0, 0, kNativeVersion, 24,
                                 uint32_t(object), uint32_t(object >> 32), 1, 1});
    };
    Words pin_failure;
    bind(pin_failure, 1, 0, 0x71001);
    native_bind(pin_failure, 1, 0x72002, 0x7fffffff);
    bind(pin_failure, 2, 2, 0x73003);
    DecodedStream pin_base, pin_compact;
    CHECK(append_list(pin_failure, pin_base, false) && append_list(pin_failure, pin_compact, true));
    QueueState pin_base_state, pin_compact_state;
    std::string base_error, compact_error;
    const auto* base_bad = backend.prepare_stream(base_batch, pin_base_state, pin_base, pin_base.lists[0], base_error);
    const auto* compact_bad = backend.prepare_stream(compact_batch, pin_compact_state, pin_compact,
                                                      pin_compact.lists[0], compact_error);
    CHECK(base_bad && compact_bad && base_bad->offset == 40 && compact_bad->offset == 40 &&
          base_bad->code == compact_bad->code && base_error == compact_error);
    CHECK(base_batch.prof_bind_tex == compact_batch.prof_bind_tex &&
          base_batch.prof_prep_ops == compact_batch.prof_prep_ops);
    CHECK(pin_base_state.state.bindings == pin_compact_state.state.bindings &&
          pin_base_state.state.bindings.cb2_words[1][8] == 0x71001 &&
          pin_base_state.state.bindings.cb2_words[1][10] == 0);

    // A malformed append after a valid run must leave all earlier lists and
    // run payload indices intact; runs never bridge separate list boundaries.
    const auto saved_op_count = compact.ops.size();
    const auto saved_runs = compact.texture_runs;
    const auto saved_list_count = compact.lists.size();
    Words malformed;
    bind(malformed, 1, 2, 0x60006);
    malformed.insert(malformed.end(), {kNvnOpBindTexture, 24});
    std::string error;
    CHECK(!decode_command_stream_append(reinterpret_cast<const uint8_t*>(malformed.data()), malformed.size() * 4,
                                        compact, error, nullptr, ProgramDecode::Submission, true));
    CHECK(!error.empty() && compact.ops.size() == saved_op_count &&
          compact.texture_runs.size() == saved_runs.size() && compact.lists.size() == saved_list_count);
    CHECK(compact.ops[0].code == kBindTextureRun && compact.ops[0].offset == 0 &&
          compact.ops[2].code == kBindTextureRun && compact.ops[2].offset == 144);
    CHECK(std::memcmp(compact.texture_runs.data(), saved_runs.data(),
                      saved_runs.size() * sizeof(CompactTextureBind)) == 0);
    compact.clear();
    CHECK(compact.texture_runs.empty() && compact.ops.empty() && compact.lists.empty());
    CHECK(append_list(first, compact, true) && compact.texture_runs.size() == 5 &&
          compact.ops[0].texture_run.first == 0);
}

struct TextureRunSubmission {
    std::vector<uint8_t> pixels;
    std::vector<std::pair<uint64_t, uint64_t>> reads;
    std::vector<std::pair<uint64_t, uint64_t>> object_calls;
    State state;
    uint64_t bind_tex = 0, run_entries = 0;
    bool submitted = false;
};

TextureRunSubmission submit_texture_run(bool enabled, bool fail_middle = false) {
    set_test_env("ASAGIRI_PROFILE", "1");
    set_test_env("SNX_ARCEUS_ASAGIRI_PROFILE", nullptr);
    set_test_env("ASAGIRI_W24_TEX_RUN", enabled ? "1" : "0");
    set_test_env("SNX_ARCEUS_ASAGIRI_W24_TEX_RUN", nullptr);
    Fixture f;
    CHECK(f.init());
    setup(f);
    constexpr uint64_t kTextureObjectA = kTarget + 0x100;
    constexpr uint64_t kTextureObjectB = kTarget + 0x200;
    constexpr uint64_t kTextureObjectC = kTarget + 0x300;
    f.textures[kTextureObjectA] = f.textures[kTarget];
    f.textures[kTextureObjectB] = f.textures[kTarget];
    f.textures[kTextureObjectC] = f.textures[kTarget];
    f.find_run = trace_texture_run_read;

    auto list = draw(0, kFloat);
    auto where = std::find(list.begin(), list.end(), kNvnOpBindTexture);
    CHECK(where != list.end());
    const size_t begin = static_cast<size_t>(where - list.begin());
    CHECK(begin + 10 <= list.size());
    list.erase(list.begin() + begin, list.begin() + begin + 10);
    auto append_native_bind = [](std::vector<uint32_t>& ops, uint64_t handle, uint64_t object) {
        ops.insert(ops.end(), {kNvnOpBindTexture, 48, 24, 24, 1, 0,
                               uint32_t(handle), uint32_t(handle >> 32), 0, 0,
                               kNativeVersion, 24, uint32_t(object), uint32_t(object >> 32), 1, 1});
    };
    if (fail_middle) {
        // The native object pin fails on the second logical bind. Both the
        // ordinary and compact submission paths must publish no prefix state.
        std::vector<uint32_t> replacement;
        append_native_bind(replacement, 0x00100001, kTextureObjectA);
        append_native_bind(replacement, 0x00100001, 0x7fffffff);
        replacement.insert(replacement.end(), {kNvnOpBindTexture, 24, 24, 0, 1, 0,
                                               0x00100001, 0, 0, 0});
        list.insert(list.begin() + begin, replacement.begin(), replacement.end());
    } else {
        std::vector<uint32_t> replacement;
        append_native_bind(replacement, 0x00100001, kTextureObjectA);
        append_native_bind(replacement, 0x00100001, kTextureObjectB);
        append_native_bind(replacement, 0x00100001, kTextureObjectC);
        list.insert(list.begin() + begin, replacement.begin(), replacement.end());
    }

    std::vector<std::pair<uint64_t, uint64_t>> reads;
    g_texture_run_reads = &reads;
    const auto before = asagiri_test_queue_state(f.instance).state;
    TextureRunSubmission result;
    result.submitted = f.submit(list, fail_middle ? 0 : kTarget);
    g_texture_run_reads = nullptr;
    const auto after = asagiri_test_queue_state(f.instance).state;
    const size_t decoded_runs = asagiri_test_last_texture_run_count(f.instance);
    result.reads = std::move(reads);
    result.object_calls = f.object_find_calls;
    result.state = after;
    result.run_entries = decoded_runs;
    if (fail_middle) {
        CHECK(!result.submitted);
        CHECK(before.bindings == after.bindings && before.dirty_mask == after.dirty_mask &&
              before.dynamic_dirty_mask == after.dynamic_dirty_mask && before.vb_dirty_mask == after.vb_dirty_mask);
        return result;
    }
    CHECK(result.submitted && verify(f, 0));
    asagiri_test_wait_retired(f.instance);
    result.pixels = f.pixels;
    const auto* profile = asagiri_test_profile(f.instance);
    result.bind_tex = profile->bind_tex.load(std::memory_order_relaxed);
    return result;
}

void end_to_end_texture_runs() {
    const auto baseline = submit_texture_run(false);
    const auto compact = submit_texture_run(true);
    CHECK(baseline.submitted && compact.submitted && baseline.pixels == compact.pixels);
    CHECK(baseline.state.bindings == compact.state.bindings &&
          baseline.state.dirty_mask == compact.state.dirty_mask &&
          baseline.state.dynamic_dirty_mask == compact.state.dynamic_dirty_mask &&
          baseline.state.vb_dirty_mask == compact.state.vb_dirty_mask &&
          std::equal(std::begin(baseline.state.bindings.cb2_rev), std::end(baseline.state.bindings.cb2_rev),
                     std::begin(compact.state.bindings.cb2_rev)));
    CHECK(baseline.reads == compact.reads);
    if (baseline.object_calls != compact.object_calls || baseline.object_calls.size() != 7) {
        std::fprintf(stderr, "object pin counts baseline=%zu compact=%zu\n", baseline.object_calls.size(), compact.object_calls.size());
        for (const auto& call : baseline.object_calls) { std::fprintf(stderr, "  pin %#llx\n", static_cast<unsigned long long>(call.first)); }
    }
    CHECK(baseline.object_calls == compact.object_calls && baseline.object_calls.size() == 7 &&
          baseline.object_calls[4].first == kTarget + 0x100 &&
          baseline.object_calls[5].first == kTarget + 0x200 &&
          baseline.object_calls[6].first == kTarget + 0x300);
    if (!(baseline.bind_tex == 3 && compact.bind_tex == 3 && baseline.run_entries == 0 &&
          compact.run_entries == 3)) {
        std::fprintf(stderr, "texture-run counters baseline=(%llu,%llu) compact=(%llu,%llu)\n",
                     static_cast<unsigned long long>(baseline.bind_tex),
                     static_cast<unsigned long long>(baseline.run_entries),
                     static_cast<unsigned long long>(compact.bind_tex),
                     static_cast<unsigned long long>(compact.run_entries));
    }
    CHECK(baseline.bind_tex == 3 && compact.bind_tex == 3 && baseline.run_entries == 0 &&
          compact.run_entries == 3);

    const auto failed_baseline = submit_texture_run(false, true);
    const auto failed_compact = submit_texture_run(true, true);
    CHECK(!failed_baseline.submitted && !failed_compact.submitted);
    CHECK(failed_baseline.run_entries == 0 && failed_compact.run_entries == 3);
    CHECK(failed_baseline.state.bindings == failed_compact.state.bindings &&
          std::equal(std::begin(failed_baseline.state.bindings.cb2_rev),
                     std::end(failed_baseline.state.bindings.cb2_rev),
                     std::begin(failed_compact.state.bindings.cb2_rev)) &&
          failed_baseline.reads == failed_compact.reads &&
          failed_baseline.object_calls == failed_compact.object_calls &&
          failed_baseline.object_calls.size() == 6 &&
          failed_baseline.object_calls[4].first == kTarget + 0x100 &&
          failed_baseline.object_calls[5].first == 0x7fffffff);
    set_test_env("ASAGIRI_W24_TEX_RUN", nullptr);
    set_test_env("ASAGIRI_PROFILE", nullptr);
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
    end_to_end_texture_runs();
    auto f = std::make_unique<Fixture>();
    CHECK(f->init());
    setup(*f);
    texture_runs(*f);
    dense_binds(*f);
    CHECK(f->submit(draw(0, kScaled), kTarget) && verify(*f, 0));
}
