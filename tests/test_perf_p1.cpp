// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "buffer_cache.h"
#include "op_decode.h"
#include "vk_record.h"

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

void check_stream(const std::vector<uint8_t>& wire) {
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
