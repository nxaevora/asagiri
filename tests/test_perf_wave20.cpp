// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "backend.h"
#include "buffer_study.h"
#include "record_counts.h"
#include "textured_fixture.h"

#include <cstdlib>
#include <string>

asagiri_res::BufferCache& asagiri_test_buffers(asagiri*);
const void* asagiri_test_pooled_batch(asagiri*);
const asagiri_res::Profile* asagiri_test_profile(asagiri*);
const asagiri_res::QueueState& asagiri_test_queue_state(asagiri*);
bool asagiri_test_stage_fast(asagiri*);
bool asagiri_test_pin_view(asagiri*);
bool asagiri_test_decode_small(asagiri*);
size_t asagiri_test_last_texture_run_count(asagiri*);

namespace asagiri_res {
struct Wave24Cb2Test {
    static bool prepare(Backend& backend, Batch& batch, Work& work, const State& state, std::string& error) {
        return backend.prepare_stage(batch, work, state, 1, nullptr, error);
    }
};
}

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
    profile->w24_write_ubo_rev = 4;
    profile->w24_global_ssbo_rev = profile->w24_device_inputs_ineligible = 1;
    profile->w24_ubo_binding_changed = profile->w24_page_stamp_failed = 1;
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
          line.find("cb2_handle=3.0") != std::string::npos && line.find("write_ubo_rev=4.0") != std::string::npos &&
          line.find("global_ssbo_rev=1.0 device_inputs_ineligible=1.0 ubo_binding_changed=1.0 page_stamp_failed=1.0") != std::string::npos &&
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

    {
        auto probe = std::make_unique<DecodeProbe>();
        auto batch = std::make_unique<Batch>();
        CHECK(!batch->decode_diag);
        batch->decode_diag = std::make_unique<DecodeDiag>();
        auto& d = *batch->decode_diag;
        DecodedStream stream;
        Words mix = first;
        for (int i = 0; i < 2; ++i) {
            mix.insert(mix.end(), {kNvnOpBindBuffer, 32, 32, 0, 0, 1, 0, 0, 1024, 0, 32, 0});
        }
        auto append = [&](const Words& words) {
            std::string error;
            const size_t n = words.size() * 4;
            const auto* data = reinterpret_cast<const uint8_t*>(words.data());
            bool ok = append_counted(data, n, stream, error, nullptr, true, d);
            probe->observe(d, data, n, 5, true, ok);
            return ok;
        };
        CHECK(append(mix) && d.logical == 10 && d.physical == 6 && d.texture == 6 &&
              d.buffer == 2 && d.other == 2 && d.run_headers == 3 && d.side_entries == 7 &&
              d.raw_bytes == 224 && d.native_bytes == 0 && d.append_growth && d.reserve_growth);
        auto truncated = mix;
        truncated.pop_back();
        CHECK(!append(truncated) && stream.ops.size() == 6 && d.logical == 10 && d.bypass == 1);
        CHECK(append(mix) && append(mix) && d.reconciled() && d.attempts == 4 &&
              d.commits == 3 && d.failures == 1 && d.distance_2_4 == 1 && d.distance_1 == 1);
        batch->reset();
        CHECK(!d.attempts && !d.physical && !d.probed && !d.record_expanded && d.reconciled());

        // Reusing the same pointer does not establish equality. Vary the last
        // byte, wire version, mode and length separately.
        DecodeProbe& fifo = *probe;
        std::array<uint8_t, 16385> bytes{};
        auto observe = [&](size_t n, uint32_t version = 5, bool runs = true) {
            fifo.observe(d, bytes.data(), n, version, runs, true);
        };
        observe(16384);
        bytes[16383] = 1;
        observe(16384);
        observe(16384, 4);
        observe(16384, 5, false);
        observe(16383);
        CHECK(!d.reused_bytes);
        bytes[16383] = 0;
        observe(16384);
        CHECK(d.distance_5_16 == 1 && d.reused_bytes == 16384);
        for (int i = 0; i < 16; ++i) { observe(16385); }
        observe(0);
        observe(16384);
        CHECK(d.bypass == 17 && d.distance_older == 1);
        for (int i = 0; i < 16; ++i) { observe(1); }
        const auto hits = d.reused_bytes;
        observe(16384);
        CHECK(d.evictions && d.reused_bytes == hits);
        DecodeDiag max;
        max.attempts = UINT64_MAX;
        max.add(max);
        CHECK(max.saturated && max.attempts == UINT64_MAX);
    }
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
    bool submitted = false, small = false, fast = false;
};

static std::string pin_log, decode_log;

TextureRunSubmission submit_texture_run(bool enabled, bool fail_middle = false, bool wide = false) {
    set_test_env("ASAGIRI_PROFILE", "1");
    set_test_env("SNX_ARCEUS_ASAGIRI_PROFILE", nullptr);
    set_test_env("ASAGIRI_W24_TEX_RUN", enabled ? "1" : "0");
    set_test_env("SNX_ARCEUS_ASAGIRI_W24_TEX_RUN", nullptr);
    pin_log.clear();
    decode_log.clear();
    Fixture f;
    CHECK(f.init([](void*, asagiri_log_level, const char* msg) {
        if (std::string_view(msg).starts_with("asagiri-w26-decode ")) { decode_log += msg; }
        if (std::string_view(msg).starts_with("asagiri-w26-pin ")) {
            pin_log += msg;
            pin_log += '\n';
        }
    }));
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
    result.fast = asagiri_test_stage_fast(f.instance);
    result.small = asagiri_test_decode_small(f.instance);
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
    const auto* pooled = static_cast<const Batch*>(asagiri_test_pooled_batch(f.instance));
    CHECK(pooled && bool(pooled->wide_pins) == wide);
    if (wide) { CHECK(bool(pooled->wide_pins->history) == bool(pooled->pin_diag)); }
    result.pixels = f.pixels;
    const auto* profile = asagiri_test_profile(f.instance);
    result.bind_tex = profile->bind_tex.load(std::memory_order_relaxed);
    return result;
}

void end_to_end_texture_runs(bool check_split) {
    set_test_env("ASAGIRI_W26_DECODE_SMALL", nullptr);
    set_test_env("SNX_ARCEUS_ASAGIRI_W26_DECODE_SMALL", nullptr);
    set_test_env("ASAGIRI_W26_PIN_DIAG", "true");
    set_test_env("SNX_ARCEUS_ASAGIRI_W26_PIN_DIAG", "0");
    set_test_env("ASAGIRI_W26_DECODE_DIAG", "0");
    set_test_env("SNX_ARCEUS_ASAGIRI_W26_DECODE_DIAG", "1");
    set_test_env("ASAGIRI_W26_PIN_CACHE", "true");
    set_test_env("SNX_ARCEUS_ASAGIRI_W26_PIN_CACHE", nullptr);
    const auto baseline = submit_texture_run(false);
    CHECK(decode_log.empty());
    set_test_env("ASAGIRI_W26_DECODE_DIAG", nullptr);
    CHECK(pin_log.empty());
    set_test_env("SNX_ARCEUS_ASAGIRI_W26_PIN_DIAG", "1");
    set_test_env("ASAGIRI_W26_PIN_CACHE", nullptr);
    set_test_env("SNX_ARCEUS_ASAGIRI_W26_PIN_CACHE", "1");
    const auto compact = submit_texture_run(true, false, true);
    set_test_env("SNX_ARCEUS_ASAGIRI_W26_PIN_CACHE", nullptr);
    CHECK(decode_log.find("batches=1 frames=1 rejected=0 mismatches=0 saturated=0 attempts=1 commits=1 failures=0") != std::string::npos);
    CHECK(decode_log.find(" probed=1 ") != std::string::npos && decode_log.find(" draw=1 ") != std::string::npos);
    set_test_env("SNX_ARCEUS_ASAGIRI_W26_DECODE_DIAG", nullptr);
    CHECK(pin_log.find("kind=all rejected=0 batches=1 frames=1 mismatches=0") != std::string::npos &&
          pin_log.find("lookup=7 invalid=0 failure=0") != std::string::npos &&
          pin_log.find("kind=texture ") != std::string::npos && pin_log.find("bypass=1 ") != std::string::npos);
    set_test_env("SNX_ARCEUS_ASAGIRI_W26_PIN_DIAG", nullptr);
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
    CHECK(pin_log.empty());
    set_test_env("ASAGIRI_W26_PIN_DIAG", "1");
    CHECK(decode_log.empty());
    set_test_env("ASAGIRI_W26_DECODE_DIAG", "1");
    set_test_env("ASAGIRI_W26_PIN_CACHE", "1");
    const auto failed_compact = submit_texture_run(true, true, true);
    set_test_env("ASAGIRI_W26_PIN_CACHE", nullptr);
    CHECK(decode_log.find("batches=1 frames=0 rejected=1 mismatches=0 saturated=0 attempts=1 commits=1 failures=0") != std::string::npos);
    set_test_env("ASAGIRI_W26_DECODE_DIAG", nullptr);
    CHECK(pin_log.find("kind=all rejected=1 batches=1 frames=0 mismatches=0") != std::string::npos &&
          pin_log.find("lookup=6 invalid=0 failure=1") != std::string::npos &&
          pin_log.find("rejected=0 ") == std::string::npos);
    set_test_env("ASAGIRI_W26_PIN_DIAG", nullptr);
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
    set_test_env("ASAGIRI_W26_PIN_CACHE", "1");
    const auto wide = submit_texture_run(false, false, true);
    CHECK(wide.pixels == baseline.pixels && wide.object_calls == baseline.object_calls &&
          wide.state.bindings == baseline.state.bindings);
    set_test_env("SNX_ARCEUS_ASAGIRI_W26_PIN_CACHE", "0");
    CHECK(submit_texture_run(false).object_calls == baseline.object_calls);
    set_test_env("ASAGIRI_W26_PIN_CACHE", nullptr);
    set_test_env("SNX_ARCEUS_ASAGIRI_W26_PIN_CACHE", nullptr);
    if (check_split) {
        set_test_env("ASAGIRI_W26_STAGE_FAST", nullptr);
        set_test_env("SNX_ARCEUS_ASAGIRI_W26_STAGE_FAST", nullptr);
        CHECK(submit_texture_run(false).fast);
        set_test_env("ASAGIRI_W26_STAGE_FAST", "true");
        CHECK(!submit_texture_run(false).fast);
        set_test_env("ASAGIRI_W26_STAGE_FAST", "1");
        const auto fast = submit_texture_run(false);
        CHECK(fast.fast && fast.pixels == baseline.pixels && fast.state.bindings == baseline.state.bindings);
        set_test_env("SNX_ARCEUS_ASAGIRI_W26_STAGE_FAST", "0");
        CHECK(!submit_texture_run(false).fast);
        set_test_env("ASAGIRI_W26_STAGE_FAST", nullptr);
        set_test_env("SNX_ARCEUS_ASAGIRI_W26_STAGE_FAST", "1");
        CHECK(submit_texture_run(false).fast);
        set_test_env("ASAGIRI_W26_STAGE_DIAG", "1");
        CHECK(!submit_texture_run(false).fast);
        set_test_env("ASAGIRI_W26_STAGE_DIAG", nullptr);
        set_test_env("SNX_ARCEUS_ASAGIRI_W26_STAGE_FAST", nullptr);
        CHECK(!baseline.small);
        set_test_env("SNX_ARCEUS_ASAGIRI_W26_DECODE_SMALL", "1");
        const auto split = submit_texture_run(true);
        CHECK(split.small && split.pixels == baseline.pixels && split.object_calls == baseline.object_calls &&
              split.state.bindings == baseline.state.bindings && split.run_entries == 3);
        set_test_env("ASAGIRI_W26_DECODE_SMALL", "0");
        CHECK(!submit_texture_run(false).small);
        set_test_env("SNX_ARCEUS_ASAGIRI_W26_DECODE_SMALL", nullptr);
        set_test_env("ASAGIRI_W26_DECODE_SMALL", "true");
        CHECK(!submit_texture_run(false).small);
        set_test_env("ASAGIRI_W26_DECODE_SMALL", "1");
        const auto failed = submit_texture_run(false, true);
        CHECK(failed.small && !failed.submitted && failed.object_calls == failed_baseline.object_calls &&
              failed.state.bindings == failed_baseline.state.bindings);
        set_test_env("ASAGIRI_W26_DECODE_DIAG", "1");
        CHECK(!submit_texture_run(false).small);
        set_test_env("ASAGIRI_W26_DECODE_DIAG", nullptr);
        set_test_env("ASAGIRI_W26_DECODE_SMALL", nullptr);
    }
    set_test_env("ASAGIRI_W24_TEX_RUN", nullptr);
    set_test_env("ASAGIRI_PROFILE", nullptr);
}

void view_submission() {
    constexpr auto plain = "ASAGIRI_W26_PIN_VIEW";
    constexpr auto alias = "SNX_ARCEUS_ASAGIRI_W26_PIN_VIEW";
    static std::string log;
    set_test_env("ASAGIRI_PROFILE", nullptr);
    set_test_env("SNX_ARCEUS_ASAGIRI_PROFILE", nullptr);
    const auto* original = std::getenv("ASAGIRI_W26_STAGE_FAST");
    const std::string saved_fast = original ? original : "";
    set_test_env("ASAGIRI_W26_STAGE_FAST", nullptr);
    const auto* prior = std::getenv("SNX_ARCEUS_ASAGIRI_W26_STAGE_FAST");
    const std::string saved = prior ? prior : "";
    set_test_env("SNX_ARCEUS_ASAGIRI_W26_STAGE_FAST", nullptr);
    auto exercise = [&](const char* a, const char* b, bool enabled, bool fast = true, bool quiet = false) {
        log.clear();
        set_test_env(plain, a);
        set_test_env(alias, b);
        {
            Fixture f;
            CHECK(f.init([](void*, asagiri_log_level, const char* msg) {
                if (std::string_view(msg).starts_with("asagiri-w26-pin-view ")) { log += msg; }
            }));
            CHECK(asagiri_test_pin_view(f.instance) == enabled);
            CHECK(asagiri_test_stage_fast(f.instance) == fast);
            setup(f);
            for (unsigned i = 0; i < (enabled ? 5u : 1u); ++i) {
                CHECK(f.submit(draw(0, kFloat), kTarget) && verify(f, 0));
                asagiri_test_wait_retired(f.instance);
            }
        }
        if (!enabled || quiet) { CHECK(log.empty()); return; }
        CHECK(log.find("batches=5 frames=5 available=3 full=3") != std::string::npos);
        CHECK(log.find("warm_locks=0 ") != std::string::npos && log.find("builds=1 ") != std::string::npos);
        CHECK(log.find("mismatches=0") != std::string::npos);
    };
    exercise(nullptr, nullptr, true, true, true);
    exercise("0", nullptr, false);
    exercise(nullptr, "0", false);
    set_test_env("ASAGIRI_W26_STAGE_FAST", "0");
    exercise(nullptr, nullptr, true, false, true);
    exercise("0", nullptr, false, false);
    set_test_env("ASAGIRI_W26_STAGE_FAST", nullptr);
    set_test_env("SNX_ARCEUS_ASAGIRI_W26_STAGE_FAST", "0");
    exercise("1", nullptr, true, false);
    set_test_env("SNX_ARCEUS_ASAGIRI_W26_STAGE_FAST", nullptr);
    set_test_env("SNX_ARCEUS_ASAGIRI_PROFILE", "1");
    exercise(nullptr, nullptr, true);
    set_test_env("SNX_ARCEUS_ASAGIRI_PROFILE", nullptr);
    set_test_env("ASAGIRI_W26_PIN_CACHE", "1");
    exercise("1", nullptr, false);
    set_test_env("ASAGIRI_W26_PIN_CACHE", nullptr);
    exercise("true", nullptr, false);
    exercise("1", "0", false);
    exercise(nullptr, "01", false);
    exercise("1", nullptr, true);
    exercise(nullptr, "1", true);
    set_test_env("SNX_ARCEUS_ASAGIRI_W26_STAGE_FAST", "1");
    exercise("1", nullptr, true);
    set_test_env("ASAGIRI_W26_STAGE_FAST", saved_fast.empty() ? nullptr : saved_fast.c_str());
    set_test_env("SNX_ARCEUS_ASAGIRI_W26_STAGE_FAST", saved.empty() ? nullptr : saved.c_str());
    set_test_env(plain, nullptr);
}

void epoch_submission() {
    constexpr auto plain = "ASAGIRI_W26_PIN_EPOCH_DIAG";
    constexpr auto alias = "SNX_ARCEUS_ASAGIRI_W26_PIN_EPOCH_DIAG";
    static std::string log;
    auto exercise = [&](const char* a, const char* b, bool enabled) {
        log.clear();
        set_test_env(plain, a);
        set_test_env(alias, b);
        {
            Fixture f;
            CHECK(f.init([](void*, asagiri_log_level, const char* msg) {
                if (std::string_view(msg).starts_with("asagiri-w26-")) { log += std::string(msg) + "\n"; }
            }));
            setup(f);
            for (unsigned i = 0; i < (enabled ? 3u : 1u); ++i) {
                CHECK(f.submit(draw(0, kFloat), kTarget) && verify(f, 0));
                asagiri_test_wait_retired(f.instance);
            }
            if (enabled) { CHECK(!f.submit({UINT32_MAX, 0, 0, 0})); }
        }
        if (!enabled) { CHECK(log.empty()); return; }
        CHECK(log.find("asagiri-w26-pin-epoch rejected=0 batches=3 frames=3") != std::string::npos);
        CHECK(log.find("stable=2 available=1 full=1 trained=1") != std::string::npos);
        CHECK(log.find("asagiri-w26-pin-epoch rejected=1 batches=1 frames=0") != std::string::npos);
        CHECK(log.find("asagiri-w26-mutations ") != std::string::npos);
        CHECK(log.find("mismatches=0 lost=0") != std::string::npos);
    };
    set_test_env("ASAGIRI_PROFILE", nullptr);
    set_test_env("SNX_ARCEUS_ASAGIRI_PROFILE", nullptr);
    const auto* prior = std::getenv("SNX_ARCEUS_ASAGIRI_W26_STAGE_FAST");
    const std::string saved = prior ? prior : "";
    set_test_env("SNX_ARCEUS_ASAGIRI_W26_STAGE_FAST", nullptr);
    exercise(nullptr, nullptr, false);
    exercise("true", nullptr, false);
    exercise("0", "1", false);
    exercise(nullptr, "1", true);
    exercise("1", nullptr, true);
    set_test_env(plain, nullptr);
    set_test_env("SNX_ARCEUS_ASAGIRI_W26_STAGE_FAST", saved.empty() ? nullptr : saved.c_str());
}

void shadow_counters() {
    using C = ShadowCounts;
    constexpr uint64_t base = 0x800000, page = 4096, region = 65536;
    auto batch = std::make_unique<Batch>();
    auto& p = batch->plan;
    auto cache = std::make_unique<BufferCache>();
    auto guest = std::make_unique<Fixture>();
    guest->memory[base].resize(6 * region);
    asagiri_callbacks cb{};
    cb.memory_find = Fixture::find;
    std::string error;
    CHECK(!p.shadow);
    const auto bytes = batch->arena_bytes();
    p.shadow = std::make_unique<BufferShadow>();
    CHECK(batch->arena_bytes() == bytes + sizeof(BufferShadow));
    auto& s = *p.shadow;
    p.diag.emplace();
    p.defer_subpages = true;
    cache->begin_prepare();
    auto stage = [&](uint64_t addr) { CHECK(cache->stage(p, {addr, 16}, "ubo", cb, guest.get(), error)); };
    stage(base);
    stage(base + 32);
    CHECK(s.cells[C::Empty][C::New][0] == 1 && s.cells[C::Hit][C::Primary][0] == 1);
    constexpr uint64_t collision = base + 65 * page;
    CHECK(&p.page_slot(base / page) == &p.page_slot(collision / page));
    stage(collision);
    stage(base);
    CHECK(s.cells[C::Conflict][C::Way0][1] == 1 && s.displaced_ways == 1);
    stage(base + 64);
    CHECK(s.cells[C::Conflict][C::Covered][1] == 1 && !s.false_positive);
    BufferPlan::StagedBinding binding{};
    for (int i = 0; i < 2; ++i) {
        CHECK(cache->stage_binding(p, binding, {base, 16}, "vb", cb, guest.get(), error));
    }
    CHECK(s.cells[C::Bypass][C::Binding][0] == 1);
    CHECK(!cache->stage(p, {base, 0}, "vb", cb, guest.get(), error));
    CHECK(s.cells[C::Bypass][C::Error][0] == 1);
    stage(base + page);
    CHECK(p.write({base + 2 * page, 4}, error) && !s.slot(base >> 16).mask);
    stage(base + 128);
    CHECK(s.cells[C::Stale][C::Covered][0] == 1 && s.slot(base >> 16).mask == 1);
    CHECK(p.write({base + 2 * page, 4}, error) && !s.slot(base >> 16).mask);
    stage(base + 2 * page + 128);
    stage(base + 2 * page - 8);
    CHECK(s.cells[C::Empty][C::Mixed][0] && s.cells[C::Multi][C::Mixed][0]);
    CHECK(p.write({base + 3 * page, 32}, error));
    stage(base + 3 * page);
    CHECK(s.cells[C::Empty][C::Owned][0]);
    CHECK(s.terminals() == p.diag->attempts + p.diag->binding_hit && !s.false_positive);
    // A forged prediction must be reported but must never suppress the lookup.
    const auto bad = base + 5 * region;
    const auto stamp = p.stamp(bad);
    s.publish(bad, stamp.page, stamp.large);
    const auto lookups = p.diag->lookups;
    stage(bad);
    CHECK(s.false_positive == 1 && p.diag->lookups > lookups);
    p.stamp_write({base, 65 * page});
    CHECK(s.disabled);
    cache->end_prepare();
    batch->reset();
    CHECK(!s.disabled && !s.terminals() && !s.false_positive && !s.slot(base >> 16).mask);
    s.publish(base, 1, 0);
    s.publish(base + page, 2, 0);
    CHECK(s.stamp_replacements == 1 && s.slot(base >> 16).mask == 2);
    s.publish(base + 257 * region, 2, 0);
    CHECK(s.evictions == 1 && s.slot(base >> 16).mask == 1);
    p.write_stamp_gen_ = UINT32_MAX;
    p.stamp_write({base, 4});
    CHECK(s.disabled);

    BufferCalibration clock;
    clock.start = {100, 300, 1, 1};
    CHECK(!clock.finish({1000100, 3000300, 1, 2}, true, true, 1, 600));
    CHECK(std::abs(clock.finish({2000100, 6000300, 1, 2}, true, true, 601, 1200) * 1800000 - 1) < 1e-9);
    CHECK(!clock.finish({3000100, 8000300, 1, 2}, true, true, 1201, 1800));
    CHECK(!clock.finish({4000100, 10000300, 1, 2}, true, true, 1802, 2401));
    CHECK(!clock.finish({4000100, 0, 1, 2}, true, true, 2402, 3001));
    CHECK(!clock.finish({5000100, 1000000, 1, 2}, false, false, 3002, 3003));
}

void stage_counters() {
    constexpr uint64_t base = 0x800000, page = 4096;
    constexpr Span span{base, 16};
    auto batch = std::make_unique<Batch>();
    auto& plan = batch->plan;
    CHECK(!plan.diag && !stage_fast_hit(plan, span));
    auto& d = plan.diag.emplace();
    auto& slot = plan.page_slot(base / page);
    auto& ways = plan.staged_spans[BufferPlan::span_index(span)];
    CHECK(!stage_fast_hit(plan, span));
    slot.page = base / page;
    CHECK(stage_fast_hit(plan, span));
    plan.stamp_write(span);
    CHECK(!stage_fast_hit(plan, span));
    slot.page++;
    ways[0] = {base, 16, 0, plan.staged_spans_epoch, 0, plan.stamp(base)};
    CHECK(stage_fast_hit(plan, span));
    std::swap(ways[0], ways[1]);
    std::string error;
    CHECK(plan.write({base + 65536, 4}, error));
    CHECK(stage_fast_hit(plan, span));
    plan.stamp_write(span);
    CHECK(!stage_fast_hit(plan, span));
    plan.has_large_write = true;
    CHECK(!stage_fast_hit(plan, span));
    CHECK(d.reconciled() && d.attempts == 7 && d.page_hit == 1 && d.way0 == 1 && d.way1 == 1);
    CHECK(d.fallback == 4 && d.stamp_mismatch == 1 && d.page_conflict == 3);
    CHECK(d.rev_check == 2 && d.rev_hit == 1 && d.large_write == 1);
    StageWindow window;
    window.add(d, false);
    batch->reset();
    CHECK(!plan.diag && !plan.prof_buf_defer_ticks && !plan.prof_hash_wait_ticks);
    auto& fresh = plan.diag.emplace();
    CHECK(!fresh.attempts && fresh.reconciled());
    auto cache = std::make_unique<BufferCache>();
    auto guest = std::make_unique<Fixture>();
    guest->memory[base].resize(8 * page);
    asagiri_callbacks cb{};
    cb.memory_find = Fixture::find;
    cache->begin_prepare();
    plan.mark_written_page(base - page);
    plan.mark_written_page(base + 3 * page);
    CHECK(cache->stage(plan, {base, 3 * page}, "vertex", cb, guest.get(), error));
    CHECK(fresh.boundary_scans == 1 && fresh.pages_probed == 2 && !fresh.boundary_stops);
    CHECK(fresh.deferred_runs == 1 && fresh.deferred_pages == 3 && fresh.lookups == 1);
    CHECK(plan.write({base + 12 * page, 4}, error));
    CHECK(cache->stage(plan, {base, 3 * page}, "vertex", cb, guest.get(), error));
    CHECK(fresh.slow_revalidated == 1 && fresh.reconciled());
    cache->end_prepare();
    window.add(fresh, true);
    CHECK(window.batches == 2 && window.frames == 1 && window.totals.attempts == 9);
    CHECK(!window.mismatches && window.totals.reconciled());
    window.flush(nullptr, nullptr);
    CHECK(!window.batches && !window.frames && !window.totals.attempts);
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

void stage_writes(bool writes) {
    set_test_env("ASAGIRI_PROFILE", "1");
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
    CHECK(asagiri_test_profile(f.instance));
    const auto& p = *asagiri_test_profile(f.instance);
    auto check = [&](uint32_t address, unsigned expected) {
        auto list = start;
        const auto hits = p.last_stage_hits.load();
        list.insert(list.end(), {kNvnOpBindBuffer, 32, 32, 0, 0, 0, 2, 0, bank, 0, 16, 0});
        list.insert(list.end(), {kNvnOpReportValue, 16, 16, 0, 77, 0, address, 0});
        list.insert(list.end(), issue.begin(), issue.end());
        CHECK(f.submit(list, kTarget) && verify(f, 0));
        asagiri_test_wait_retired(f.instance);
        CHECK(p.last_stage_hits == hits + expected);
    };
    // The FS has storage bindings and must always use full validation.
    check(0xd00000, writes ? 1 : 0);
    check(bank + 4096, writes ? 1 : 0);
    check(bank + 64, 0);
    check(kUniform + 64, 0);
    check(kUniform + 1024 * 65536, 0);
    CHECK(p.lsh_miss_write >= 7);
}

enum class Cb2Change { Unrelated, Primary, Auxiliary, RawUbo, BindImage, TextureGeneration, Eviction,
                       Rebind, Moved, Padded, GlobalSsbo, Repeat, Lost, StalePage, Large, TextureWrite, StaleMemo, Random };

using StageTrace = std::vector<std::pair<uint64_t, uint64_t>>;
struct Cb2Outcome {
    State state;
    uint64_t fast_hits = 0, cb2_misses = 0, other_misses = 0;
    uint64_t snapshot_uid = 0;
    bool snapshot_valid = false;
    bool ok = false;
    StageTrace mappings, uploads;
};

Cb2Outcome cb2_case(bool enabled, Cb2Change change, bool combined = false, bool writes = false) {
    struct TracedFixture : Fixture { StageTrace mappings; } f;
    CHECK(f.init());
    setup(f);
    auto& texture_pool = f.pools[kTexPool];
    texture_pool.entry_count = 3;
    texture_pool.byte_size = 96;
    auto& texture_table = f.memory[kTexTable];
    texture_table.resize(96);
    std::memcpy(texture_table.data() + 64, texture_table.data() + 32, 32);
    struct Layout2 {
        asagiri_binding_layout header{};
        asagiri_binding_entry entries[2]{};
    } layout;
    const uint32_t tex_word = change == Cb2Change::BindImage ? 72u : 8u;
    layout.header = {sizeof(asagiri_binding_layout), kVersion, 1, 1,
                     uint32_t(change == Cb2Change::RawUbo ? 2 : 1),
                     sizeof(asagiri_binding_entry), 1, 1};
    layout.entries[0] = {34, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, ASAGIRI_BINDING_TEX,
                         2, tex_word, combined ? 2u : 0u,
                         (1u << 16) | (combined ? (1u << 21) | 24u : 0u)};
    if (change == Cb2Change::RawUbo) {
        layout.entries[1] = {2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, ASAGIRI_BINDING_CB, 2, 32, 0, 0};
    }
    if (change >= Cb2Change::Rebind) {
        layout.header.entry_count = 2;
        layout.entries[1] = kVs.entries[0];
    }
    f.shaders[1] = {sizeof(asagiri_shader), kVersion, kQuadFragment, std::size(kQuadFragment),
                    &layout, sizeof(layout.header) + layout.header.entry_count * sizeof(asagiri_binding_entry)};

    asagiri_objects::Cache objects;
    Backend backend;
    asagiri_create_info info{};
    info.user_data = &f;
    info.callbacks.memory_find = [](void* data, uint64_t address, uint64_t size) {
        static_cast<TracedFixture*>(data)->mappings.emplace_back(address, size);
        return Fixture::find(data, address, size);
    };
    info.callbacks.object_find = Fixture::object;
    info.callbacks.shader_get = [](void* user, uint64_t, uint64_t, uint32_t stage, asagiri_shader* out) {
        *out = static_cast<Fixture*>(user)->shaders.at(stage);
        return ASAGIRI_RESULT_OK;
    };
    backend.init(f.ctx.device, f.ctx.vk.loader, info, objects);
    Batch batch;
    batch.plan.serial = 1;
    batch.w24_cb2 = enabled;
    batch.w24_writes = writes;
    QueueState queue;
    auto& state = queue.state;
    state.bindings.active_program[1] = {kProgram, 1, 2, 2, 1};
    state.bindings.texture_pool = {kTexPool, 1, 0};
    state.bindings.sampler_pool = {kSamplerPool, 1, 0};
    state.bindings.cb2_words[1][tex_word] = (1u << 20) | 1u;
    if (combined) { state.bindings.cb2_words[1][24] = 0; }
    state.bindings.cb2_rev[1] = 1;
    state.bindings.ubo_mask[1] = 1;
    state.bindings.ubo[1][0] = {kUniform, change == Cb2Change::Padded ? 8u : 16u};
    Profile profile;
    profile.w24_diag = change != Cb2Change::Random;
    batch.plan.profile = &profile;
    backend.begin_prepare(batch);
    std::string error;
    auto issue = [&] {
        Work work;
        return Wave24Cb2Test::prepare(backend, batch, work, state, error);
    };
    CHECK(issue());
    CHECK(issue()); // First use may carry a texture upload and is intentionally not memoized.
    auto* captured = batch.program_slot({kProgram, 1, 1, 1}).shader;
    CHECK(captured && batch.last_stage_hit[1].lookup(captured->uid).cb2_valid ==
          (enabled && change != Cb2Change::RawUbo));
    const auto hits = batch.prof_last_stage_hits;
    const auto cb2_misses = batch.prof_lsh_miss_cb2;
    const auto other_misses = batch.prof_lsh_miss_other;
    auto& last = batch.last_stage_hit[1].lookup(captured->uid);
    auto write = [&](uint64_t addr, uint64_t size = 4) { CHECK(batch.plan.write({addr, size}, error)); };
    switch (change) {
    case Cb2Change::Random: {
        uint32_t seed = 27;
        const auto sample = batch.stages.back().descriptors.view(batch.descriptors)[0].sample_index;
        for (unsigned i = 0; i < 100000; ++i) {
            seed = seed * 1664525u + 1013904223u;
            auto& b = state.bindings;
            b.ubo[1][1] = {seed, 64};
            b.ubo_mask[1] |= 2;
            if (!(seed & 31)) { b.ubo[1][0].addr ^= 256; }
            ++b.ubo_rev[1];
            b.cb2_words[1][40] = seed;
            ++b.cb2_rev[1];
            if (!(i % 71)) { write(kUniform + 4096); }
            CHECK(issue());
            const auto& pass = batch.stages.back();
            CHECK(pass.dyn_cb[0].address == b.ubo[1][0].addr && pass.dyn_cb[0].size == 16 &&
                  pass.descriptors.count == 2 && pass.memo_id && pass.dyn_padded_mask == 0);
            const auto desc = pass.descriptors.view(batch.descriptors);
            CHECK(desc[0].sample_index == sample);
        }
        break;
    }
    case Cb2Change::GlobalSsbo:
        ++batch.ssbo_bind_rev;
        [[fallthrough]];
    case Cb2Change::Rebind:
    case Cb2Change::Moved:
    case Cb2Change::Padded:
        state.bindings.ubo[1][1] = {kUniform + 256, 16};
        state.bindings.ubo_mask[1] |= 2;
        if (change == Cb2Change::Moved) { state.bindings.ubo[1][0].addr += 256; }
        ++state.bindings.ubo_rev[1];
        ++state.bindings.cb2_rev[1];
        write(0xd00000);
        break;
    case Cb2Change::Lost:
    case Cb2Change::Repeat:
    case Cb2Change::StalePage:
        write(change == Cb2Change::Lost ? kUniform : kUniform + 4096);
        write(kUniform + 4096);
        if (change == Cb2Change::StalePage) {
            ++state.bindings.ubo_rev[1];
            ++batch.plan.page_write_epoch_[kUniform >> 16];
        }
        break;
    case Cb2Change::Large: write(0xd00000, 65 * 65536); break;
    case Cb2Change::TextureWrite: ++state.bindings.ubo_rev[1]; write(kTexture); break;
    case Cb2Change::StaleMemo: ++last.memo_id; break;
    case Cb2Change::Unrelated:
        state.bindings.cb2_words[1][40] = 0x55;
        ++state.bindings.cb2_rev[1];
        break;
    case Cb2Change::Primary:
        state.bindings.cb2_words[1][tex_word] = (1u << 20) | 2u;
        ++state.bindings.cb2_rev[1];
        break;
    case Cb2Change::Auxiliary:
        state.bindings.cb2_words[1][24] = 1;
        ++state.bindings.cb2_rev[1];
        break;
    case Cb2Change::RawUbo:
        state.bindings.cb2_words[1][100] = 0x100;
        ++state.bindings.cb2_rev[1];
        break;
    case Cb2Change::BindImage: {
        BindImage image{};
        image.stage = 1;
        image.first = 0;
        image.count = 1;
        image.handle[0] = (1u << 20) | 2u;
        update_queue_state(state, {kNvnOpBindImage, image});
        break;
    }
    case Cb2Change::TextureGeneration:
        backend.invalidate({kTexture, 64});
        backend.drain_invalidations(batch);
        break;
    case Cb2Change::Eviction:
        captured->uid = 257; // Same 16-way LastStageHit slot as UID 1; forces replacement.
        break;
    }
    const bool ok = issue();
    const auto& latest = batch.last_stage_hit[1].lookup(captured->uid);
    CHECK(batch.w24_global_ssbo_rev + batch.w24_device_inputs_ineligible + batch.w24_ubo_binding_changed +
          batch.w24_page_stamp_failed == batch.w24_write_ubo_rev);
    if (!profile.w24_diag) { CHECK(!batch.w24_write_ubo_rev); }
    if (enabled && writes) {
        if (change == Cb2Change::GlobalSsbo) { CHECK(batch.w24_global_ssbo_rev == 1); }
        if (change == Cb2Change::Moved) { CHECK(batch.w24_ubo_binding_changed == 1); }
        if (change == Cb2Change::Padded) { CHECK(batch.w24_device_inputs_ineligible == 1); }
        if (change == Cb2Change::StalePage) { CHECK(batch.w24_page_stamp_failed == 1); }
        if (change == Cb2Change::Rebind) {
            CHECK(latest.ubo_rev == state.bindings.ubo_rev[1] && latest.cb2_rev == state.bindings.cb2_rev[1]);
            CHECK(latest.sequence == batch.plan.write_stamp_gen_ && latest.unchanged(batch.plan));
        }
        if (change == Cb2Change::Repeat) { CHECK(latest.unchanged(batch.plan)); }
        batch.flush_profile_ticks();
        CHECK(profile.w24_global_ssbo_rev == batch.w24_global_ssbo_rev &&
              profile.w24_device_inputs_ineligible == batch.w24_device_inputs_ineligible &&
              profile.w24_ubo_binding_changed == batch.w24_ubo_binding_changed &&
              profile.w24_page_stamp_failed == batch.w24_page_stamp_failed);
    }
    Cb2Outcome out{state, batch.prof_last_stage_hits - hits, batch.prof_lsh_miss_cb2 - cb2_misses,
                   batch.prof_lsh_miss_other - other_misses, latest.shader_uid, latest.cb2_valid, ok,
                   std::move(f.mappings), {}};
    for (const auto& upload : batch.plan.uploads) { out.uploads.emplace_back(upload.address, upload.source.size); }
    backend.rollback_textures(nullptr);
    return out;
}

void cb2_exact() {
    const auto unrelated_off = cb2_case(false, Cb2Change::Unrelated);
    const auto unrelated_on = cb2_case(true, Cb2Change::Unrelated);
    CHECK(unrelated_off.ok && unrelated_on.ok && unrelated_off.state.bindings == unrelated_on.state.bindings &&
          !unrelated_off.fast_hits && unrelated_off.cb2_misses == 1 && unrelated_on.fast_hits == 1 &&
          !unrelated_on.cb2_misses);

    const auto primary_off = cb2_case(false, Cb2Change::Primary);
    const auto primary_on = cb2_case(true, Cb2Change::Primary);
    CHECK(primary_off.ok && primary_on.ok && primary_off.state.bindings == primary_on.state.bindings &&
          !primary_on.fast_hits && primary_on.cb2_misses == 1);

    const auto aux_off = cb2_case(false, Cb2Change::Auxiliary, true);
    const auto aux_on = cb2_case(true, Cb2Change::Auxiliary, true);
    CHECK(aux_off.ok && aux_on.ok && aux_off.state.bindings == aux_on.state.bindings &&
          !aux_on.fast_hits && aux_on.cb2_misses == 1);

    const auto raw_on = cb2_case(true, Cb2Change::RawUbo);
    CHECK(raw_on.ok && !raw_on.fast_hits && raw_on.cb2_misses == 1);
    const auto image_on = cb2_case(true, Cb2Change::BindImage);
    CHECK(image_on.ok && !image_on.fast_hits && image_on.cb2_misses == 1);
    const auto generation_on = cb2_case(true, Cb2Change::TextureGeneration);
    CHECK(generation_on.ok && !generation_on.fast_hits && generation_on.other_misses == 1);
    const auto evicted_on = cb2_case(true, Cb2Change::Eviction);
    CHECK(evicted_on.ok && !evicted_on.fast_hits && evicted_on.snapshot_valid && evicted_on.snapshot_uid == 257);

    StageTrace mappings, uploads;
    for (unsigned flags = 0; flags < 4; ++flags) {
        auto run = [&](Cb2Change change) { return cb2_case(flags & 1, change, false, flags & 2); };
        CHECK(run(Cb2Change::Rebind).fast_hits == (flags == 3));
        CHECK(run(Cb2Change::Repeat).fast_hits == bool(flags & 2));
        if (flags == 3) {
            for (auto change : {Cb2Change::GlobalSsbo, Cb2Change::Moved, Cb2Change::Padded, Cb2Change::Lost, Cb2Change::StalePage,
                                Cb2Change::Large, Cb2Change::TextureWrite, Cb2Change::StaleMemo}) {
                const auto result = run(change);
                CHECK(!result.fast_hits);
            }
        }
        const auto random = run(Cb2Change::Random);
        CHECK(random.ok && !random.mappings.empty());
        if (!flags) { mappings = random.mappings; uploads = random.uploads; }
        CHECK(random.mappings == mappings && random.uploads == uploads);
    }
    Batch recycled;
    recycled.w24_writes = true;
    recycled.w24_cb2 = true;
    auto& prior = recycled.last_stage_hit[1].lookup(1);
    prior.write_serial = prior.sequence = 1;
    prior.cb2_valid = true;
    prior.cb2_count = 1;
    prior.cb2_indices[0] = 8;
    prior.cb2_values[0] = 0x1234;
    recycled.w24_global_ssbo_rev = recycled.w24_device_inputs_ineligible = 1;
    recycled.w24_ubo_binding_changed = recycled.w24_page_stamp_failed = 1;
    recycled.reset();
    CHECK(!recycled.w24_global_ssbo_rev && !recycled.w24_device_inputs_ineligible &&
          !recycled.w24_ubo_binding_changed && !recycled.w24_page_stamp_failed);
    CHECK(!prior.write_serial && !prior.sequence);
    CHECK(!recycled.w24_writes && !recycled.w24_cb2 && !recycled.last_stage_hit[1].lookup(1).cb2_valid &&
          recycled.last_stage_hit[1].lookup(1).cb2_count == 0);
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
    view_submission();
    epoch_submission();
    stage_counters();
    shadow_counters();
    stamps();
    // The last partial window must be logged before destroy returns, even
    // without the general profiler. Only the literal "1" enables diagnostics.
    static std::string summary, shadow_summary;
    auto capture = [](void*, asagiri_log_level, const char* text) {
        if (std::string_view(text).starts_with("asagiri-w26-shadow ")) { shadow_summary = text; }
        if (std::string_view(text).starts_with("asagiri-w26-stage ")) {
            CHECK(summary.empty());
            summary = text;
        }
    };
    set_test_env("ASAGIRI_PROFILE", nullptr);
    set_test_env("ASAGIRI_W26_STAGE_DIAG", "true");
    set_test_env("SNX_ARCEUS_ASAGIRI_W26_STAGE_DIAG", "0");
    set_test_env("ASAGIRI_W26_BUFFER_SHADOW", "1");
    set_test_env("SNX_ARCEUS_ASAGIRI_W26_BUFFER_SHADOW", nullptr);
    const auto baseline = hash_fixture::exercise(1, false, capture);
    CHECK(baseline == hash_fixture::exercise(4, false, capture));
    CHECK(summary.empty());
    set_test_env("SNX_ARCEUS_ASAGIRI_W26_STAGE_DIAG", "1");
    CHECK(baseline == hash_fixture::exercise(4, true, capture));
    CHECK(summary.find("batches=1 ") != std::string::npos &&
          summary.find("mismatches=0 attempts=") != std::string::npos &&
          summary.find("attempts=0 ") == std::string::npos &&
          summary.find("finish_other_ticks=") != std::string::npos);
    CHECK(shadow_summary.empty());
    set_test_env("ASAGIRI_W26_STAGE_DIAG", nullptr);
    set_test_env("ASAGIRI_W26_BUFFER_SHADOW", nullptr);
    set_test_env("SNX_ARCEUS_ASAGIRI_W26_BUFFER_SHADOW", "1");
    for (auto threads : {1u, 4u}) {
        summary.clear();
        shadow_summary.clear();
        CHECK(baseline == hash_fixture::exercise(threads, true, capture, true));
        CHECK(summary.find("mismatches=0") != std::string::npos);
        CHECK(shadow_summary.find("frames=1 ") != std::string::npos &&
              shadow_summary.find("valid=0 ") != std::string::npos &&
              shadow_summary.find("false_positive=0 ") != std::string::npos &&
              shadow_summary.find("lost=0") != std::string::npos);
    }
    set_test_env("SNX_ARCEUS_ASAGIRI_W26_BUFFER_SHADOW", nullptr);
    set_test_env("SNX_ARCEUS_ASAGIRI_W26_STAGE_DIAG", nullptr);
    set_test_env("ASAGIRI_W26_STAGE_DIAG", nullptr);
    set_test_env("ASAGIRI_PROFILE", "1");
    cb2_exact();
    for (unsigned flags = 0; flags < 4; ++flags) {
        set_test_env("SNX_ARCEUS_ASAGIRI_W24_WRITES", flags & 2 ? "1" : "0");
        set_test_env("SNX_ARCEUS_ASAGIRI_W24_CB2", flags & 1 ? "1" : "0");
        stage_writes(flags & 2);
        end_to_end_texture_runs(flags == 0);
    }
    auto f = std::make_unique<Fixture>();
    CHECK(f->init());
    setup(*f);
    texture_runs(*f);
    dense_binds(*f);
    CHECK(f->submit(draw(0, kScaled), kTarget) && verify(*f, 0));
}
