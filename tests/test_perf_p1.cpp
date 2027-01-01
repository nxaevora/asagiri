// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "buffer_cache.h"
#include "op_decode.h"
#include "vk_record.h"

#include <algorithm>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <random>

#if defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define ASAGIRI_TSAN
#endif
#endif

namespace {
using namespace asagiri_op;
size_t requested;
bool counting;
#ifndef ASAGIRI_TSAN
bool fail_next;
#endif

void check(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "perf_p1: %s\n", message);
        std::abort();
    }
}

void ranges() {
    std::mt19937 rng(591);
    RangeTable sequential, batched;
    for (unsigned round = 0; round < 10; ++round) {
        std::vector<RangeWrite> writes;
        for (unsigned i = 0; i < 100; ++i) {
            uint64_t start = i < 32 ? i * 64 : rng() % 4096;
            if (i >= 90) { start = writes[i - 10].address; }
            auto size = i < 32 || i >= 80 ? 64u : 1 + rng() % 128;
            uint64_t token = i < 32 ? 1 : rng() % 8;
            writes.push_back({start, size, token, token + 9, token + 4, start + 8, {}});
            sequential.mark_gpu_written(start, size, token, token + 9, token + 4, start + 8);
        }
        batched.mark_gpu_written_batch(writes);
        const auto& ref = sequential.entries();
        const auto& got = batched.entries();
        check(ref.size() == got.size(), "interval count");
        for (size_t i = 0; i < ref.size(); ++i) {
            auto& a = ref[i];
            auto& b = got[i];
            check(a.start == b.start && a.end == b.end && a.state == b.state &&
                  a.writer_sync_token == b.writer_sync_token && a.writer_fence == b.writer_fence &&
                  a.device_buffer == b.device_buffer && a.device_offset == b.device_offset && a.owner == b.owner,
                  "latest writer and clipped placement");
        }
        for (auto* table : {&sequential, &batched}) {
            table->invalidate(256, 450);
            table->mark_read_back(0, 1024, 1);
        }
        for (unsigned address = 0; address < 4400; address += 7) {
            std::vector<RangeEntry> hits;
            sequential.query_gpu_written(address, 31, hits);
            check(batched.overlaps_gpu_written(address, 31) == !hits.empty(), "overlap predicate");
        }
    }
}

void bindings() {
    using namespace asagiri_vk;
    VkRecordState state;
    for (unsigned kind = 0; kind < 4; ++kind) {
        const unsigned stage = kind < 2 ? 5 : 0;
        for (unsigned slot = 0; slot < (kind == 3 ? 4 : 16); ++slot) {
            BindBuffer b{kind, stage, slot, 0, 0x8000 + slot * 32, 32};
            state.dirty_mask = 0;
            update_queue_state(state, {kNvnOpBindBuffer, b});
            auto bound = state.bindings.find_buffer(kind, stage, slot);
            check(bound && bound->addr == b.addr && bound->size == b.size, "direct slot");
            check(state.dirty_mask == (kDirtyBuffers | (kind < 2 ? kDirtyDescriptors :
                                                       kind == 2 ? kDirtyVertexLayout : 0)), "binding dirtiness");
            b.size = 0;
            update_queue_state(state, {kNvnOpBindBuffer, b});
            check(!state.bindings.find_buffer(kind, stage, slot), "unbind slot");
        }
    }
    update_queue_state(state, {kNvnOpBindImage, BindImage{5, 127, 1}});
    check(state.bindings.image_bound(5, 127) && !state.bindings.image_bound(5, 128), "high image slot");
    check(state.bindings.extra_buffers.empty() && state.bindings.images.empty(), "no legacy metadata");
    asagiri_res::BufferPlan plan;
    std::string error;
    plan.digests.emplace_back(4096, asagiri_mem::Digest128{});
    plan.staged_pages.insert(4096);
    check(plan.write({4100, 32}, error) && !plan.staged_pages.contains(4096), "write invalidates verified page");
}
} // namespace

#ifdef ASAGIRI_TSAN
// TSan supplies its own strong operator new.
extern "C" void __sanitizer_malloc_hook(const volatile void*, size_t n) {
    if (counting) { requested += n; }
}
#else
void* operator new(size_t n) {
    if (fail_next) { fail_next = false; throw std::bad_alloc(); }
    if (counting) { requested += n; }
    if (void* p = std::malloc(n ? n : 1)) { return p; }
    throw std::bad_alloc();
}
[[gnu::noinline]] void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { ::operator delete(p); }
#endif

namespace {
void check_small(const std::vector<uint8_t>& all_ops) {
    using Words = std::vector<uint32_t>;
    const Words buffer{kNvnOpBindBuffer, 32, 32, 0, 0, 1, 3, 0, 42, 1, 4096, 1};
    const Words texture{kNvnOpBindTexture, 24, 24, 0, 1, 2, 42, 1, 1, 0};
    auto native = [](Words words) {
        words[1] += 32;
        words[2] += 8;
        words[3] = 24;
        words.insert(words.end(), {91, 92, kNativeVersion, 24, 123, 2, 9, 1});
        return words;
    };
    auto join = [](Words a, const Words& b) {
        a.insert(a.end(), b.begin(), b.end());
        return a;
    };
    auto same_texture = [](BindTexture a, BindTexture b) {
        check(a.stage == b.stage && a.slot == b.slot && a.handle == b.handle && a.plural == b.plural &&
              a.texture == b.texture && a.generation == b.generation && a.resolved == b.resolved &&
              a.has_native == b.has_native, "small texture fields");
    };
    for (bool runs : {false, true}) {
        DecodedStream ref, got;
        auto compare = [&](const uint8_t* p, size_t n, bool valid) {
            std::string a, b;
            uint64_t ra = 0, rb = 0;
            const auto before = ref.lists.size();
            const auto ops = got.ops.size(), words = got.arena.size(), binds = got.binds.size();
            const auto textures = got.texture_runs.size();
            const bool ok = decode_command_stream_append(p, n, ref, a, &ra, ProgramDecode::Submission, runs);
            check(ok == valid && append_small(p, n, got, b, &rb, runs) == ok && a == b &&
                  ref.status == got.status && ra == rb, "small status, first error and growth");
            if (!valid) {
                check(got.ops.size() == ops && got.arena.size() == words && got.binds.size() == binds &&
                      got.texture_runs.size() == textures, "small prefix survives failure");
            }
            check(got.lists.size() == before + valid && ref.ops.size() == got.ops.size() &&
                  ref.arena == got.arena && ref.binds.size() == got.binds.size() &&
                  ref.texture_runs.size() == got.texture_runs.size(), "small storage and rollback");
            for (size_t i = 0; i < ref.lists.size(); ++i) {
                auto x = ref.lists[i], y = got.lists[i];
                check(x.op_begin == y.op_begin && x.op_count == y.op_count &&
                      x.logical_count == y.logical_count, "small list boundaries");
            }
            for (size_t i = 0; i < ref.ops.size(); ++i) {
                auto& x = ref.ops[i];
                auto& y = got.ops[i];
                check(x.code == y.code && x.offset == y.offset && x.flags == y.flags &&
                      x.work_index == y.work_index, "small op header");
                if (x.code == kBindBufferRun) {
                    check(x.bind_run.first == y.bind_run.first && x.bind_run.count == y.bind_run.count, "buffer run");
                } else if (x.code == kBindTextureRun) {
                    check(x.texture_run.first == y.texture_run.first && x.texture_run.count == y.texture_run.count,
                          "texture run");
                } else if (x.code == kNvnOpBindTexture) {
                    same_texture(x.copy_inline<BindTexture>(), y.copy_inline<BindTexture>());
                } else if (x.code == kNvnOpBindBuffer) {
                    check(!std::memcmp(x.data, y.data, sizeof(x.data)), "standalone buffer");
                }
            }
            for (size_t i = 0; i < ref.binds.size(); ++i) {
                auto x = ref.binds[i], y = got.binds[i];
                check(x.addr == y.addr && x.size == y.size && x.kind == y.kind && x.stage == y.stage &&
                      x.slot == y.slot && !y.pad, "small buffer payload");
            }
            for (size_t i = 0; i < ref.texture_runs.size(); ++i) {
                check(ref.texture_runs[i].offset == got.texture_runs[i].offset, "small texture offset");
                same_texture(ref.texture_runs[i].bind, got.texture_runs[i].bind);
            }
        };
        auto list = [&](const Words& w, bool valid = true) {
            compare(reinterpret_cast<const uint8_t*>(w.data()), w.size() * 4, valid);
        };
        list(buffer);
        list(join(buffer, native(buffer)));
        check(got.ops.size() == 2 && got.ops.front().bind_run.count == 1, "separate buffer lists");
        list(texture);
        list(join(native(texture), texture));
        list(join(join(native(buffer), texture), {kNvnOpBarrier, 8, 8, 0, 42, 0}));
        for (auto fields : {Words{4, 0, 0}, Words{1, 256, 0}, Words{1, 0, 256}, Words{3, 1, 0},
                            Words{3, 0, 4}, Words{3, 0, 3}}) {
            auto w = buffer;
            std::copy(fields.begin(), fields.end(), w.begin() + 4);
            list(w);
            list(native(w));
        }
        compare(all_ops.data(), all_ops.size(), true);
        const auto prefix = join(join(texture, texture), join(buffer, buffer));
        for (auto w : {native(buffer), native(texture)}) {
            w[w.size() - 6] = 0;
            list(join(prefix, w), false);
            w[w.size() - 6] = kNativeVersion;
            w[w.size() - 5] = 8;
            list(join(prefix, w), false);
        }
        for (auto code : {kNvnOpBindBuffer, kNvnOpBindTexture}) {
            list(join(prefix, {code}), false);
            list(join(prefix, {code, 8, 8, 0, 0, 0}), false);
            list(join(prefix, {code, 0, 0xfffffff8u, 8}), false);
            list(join(prefix, {code, 32, 32, 0}), false);
            list(join(prefix, {code | 0x10000u, 0, 0, 0}), false);
        }
#ifndef ASAGIRI_TSAN
        // Reserve everything except the list boundary. Fail after both run
        // arrays have been populated and the texture compaction pass has run.
        for (bool split : {false, true}) {
            DecodedStream s;
            s.reserve_bytes(512, nullptr, runs);
            s.binds.reserve(4);
            std::string error;
            const auto* data = reinterpret_cast<const uint8_t*>(prefix.data());
            fail_next = true;
            bool ok = split ? append_small(data, prefix.size() * 4, s, error, nullptr, runs)
                            : decode_command_stream_append(data, prefix.size() * 4, s, error, nullptr,
                                                           ProgramDecode::Submission, runs);
            check(!ok && s.status == DecodeResultCode::OutOfMemory && s.ops.empty() && s.lists.empty() &&
                  s.binds.empty() && s.texture_runs.empty() && s.arena.empty(), "small late growth rollback");
        }
#endif
    }
}
} // namespace

void check_stream(const std::vector<uint8_t>& wire) {
    check_small(wire);
    static_assert(sizeof(CompactOp) == 64);
    std::vector<uint8_t> list;
    for (unsigned i = 0; i < 500; ++i) { list.insert(list.end(), wire.begin(), wire.end()); }
    for (unsigned i = 500 * 37; i < 33225; ++i) {
        const uint32_t code = i % 2 ? kNvnOpBindBuffer : kNvnOpDraw;
        const uint32_t size = i % 2 ? 32 : 40;
        const uint32_t header[] = {code, size, size, 0};
        auto p = reinterpret_cast<const uint8_t*>(header);
        list.insert(list.end(), p, p + sizeof(header));
        list.resize(list.size() + size);
    }
    DecodedStream stream;
    std::string error;
    for (unsigned pass = 0; pass < 6; ++pass) {
        stream.clear();
        requested = 0;
        counting = true;
        const bool ok = decode_command_stream_append(list.data(), list.size(), stream, error);
        counting = false;
        check(ok, error.c_str());
        check(stream.ops.size() == 33225 && stream.ops.front().work_index == kNoWorkIndex, "pooled reset");
        stream.ops.front().work_index = 17;
        std::printf("decode pass %u requested %zu bytes\n", pass, requested);
        check(pass ? requested == 0 : requested < 4 * 1024 * 1024, "decode allocation budget");
    }
    const auto words = stream.arena.size();
    auto bad = wire;
    bad.push_back(0);
    check(!decode_command_stream_append(bad.data(), bad.size(), stream, error), "truncated second list");
    check(stream.ops.size() == 33225 && stream.arena.size() == words && stream.lists.size() == 1, "rollback");
#ifndef ASAGIRI_TSAN
    fail_next = true;
    check(!decode_command_stream_append(list.data(), list.size(), stream, error) &&
          stream.status == DecodeResultCode::OutOfMemory && stream.ops.size() == 33225 &&
          stream.arena.size() == words && stream.lists.size() == 1, "allocation rollback");
#endif
    // Four short barriers force growth after the third inline operation.
    const uint32_t short_list[][6] = {
        {kNvnOpBarrier, 8, 8, 0, 1, 0}, {kNvnOpBarrier, 8, 8, 0, 2, 0},
        {kNvnOpBarrier, 8, 8, 0, 3, 0}, {kNvnOpBarrier, 8, 8, 0, 4, 0},
    };
    DecodedStream small;
    small.ops.reserve(3);
    small.arena.reserve(6);
    auto append_short = [&] {
        return decode_command_stream_append(reinterpret_cast<const uint8_t*>(short_list), sizeof(short_list),
                                            small, error);
    };
#ifndef ASAGIRI_TSAN
    fail_next = true;
    check(!append_short() && small.status == DecodeResultCode::OutOfMemory &&
          small.ops.empty() && small.arena.empty() && small.lists.empty(), "rollback during decode growth");
#endif
    check(append_short() && small.ops.size() == 4 && small.ops.back().offset == 72 &&
          small.lists.size() == 1 && small.lists.front().op_count == 4, "short operation growth");
    DecodedOp program;
    stream.ops[15].expand(stream, program);
    const auto& p = std::get<BindProgram>(program.value);
    check(p.stage_count == 2 && p.stages[0].xfb[0].buffer_index == 3 && p.stages[0].xfb[0].stride == 32, "XFB");
    ranges();
    bindings();
}
