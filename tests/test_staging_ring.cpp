// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors

#include "guest_memory.h"
#include "staging_ring.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <thread>
#include <string>

namespace {

using namespace asagiri_res;

void check(bool ok, const char* what) {
    if (ok) { return; }
    std::fprintf(stderr, "staging test failed: %s\n", what);
    std::exit(1);
}

struct Guest {
    std::array<uint8_t, 4 * 4096> bytes;
    uint32_t mask = 15;
    size_t calls = 0;
    bool contiguous = false;

    static void* find(void* user, uint64_t addr, uint64_t length) {
        auto& guest = *static_cast<Guest*>(user);
        guest.calls++;
        const uint64_t offset = addr - 0x10000;
        check(offset < guest.bytes.size() && length <= guest.bytes.size() - offset, "guest span bounds");
        if (guest.contiguous) { return guest.bytes.data() + offset; }
        const size_t page = offset / 4096;
        if (page != (offset + length - 1) / 4096 || !(guest.mask & (1u << page))) { return nullptr; }
        return guest.bytes.data() + offset;
    }
};

void guest_reads() {
    using namespace asagiri_mem;
    Guest guest;
    for (size_t i = 0; i < guest.bytes.size(); ++i) { guest.bytes[i] = static_cast<uint8_t>(i % 251 + 1); }
    asagiri_callbacks cb{};
    cb.memory_find = Guest::find;
    auto out = guest.bytes;
    out.fill(0);
    check(copy_from_guest_strict(cb, &guest, 0x10000, out.data(), out.size()), "discontiguous read");
    check(out == guest.bytes && guest.calls == 5, "four mapped pages after failed direct lookup");
    const auto digest = hash_bytes_128(out.data() + 3, out.size() - 3);
    out.back() ^= 1;
    check(digest != hash_bytes_128(out.data() + 3, out.size() - 3), "dirty tail");
    guest.contiguous = true;
    bool mapped = false;
    check(copy_from_guest(cb, &guest, 0x10000, out.data(), out.size(), &mapped) && mapped &&
              out == guest.bytes && guest.calls == 6,
          "direct read");
    guest.contiguous = false;
    guest.mask = 5;
    check(!copy_from_guest_strict(cb, &guest, 0x10ffd, out.data(), 4105), "strict sparse read rejected");
    mapped = false;
    check(copy_from_guest(cb, &guest, 0x10ffd, out.data(), 4105, &mapped) && mapped, "sparse unaligned read");
    check(std::equal(out.begin(), out.begin() + 3, guest.bytes.begin() + 4093) &&
              std::all_of(out.begin() + 3, out.begin() + 4099, [](uint8_t b) { return b == 0; }) &&
              std::equal(out.begin() + 4099, out.begin() + 4105, guest.bytes.begin() + 8192),
          "partial head and tail around unmapped page");
    guest.mask = 0;
    check(copy_from_guest(cb, &guest, 0x10000, out.data(), out.size(), &mapped) && !mapped &&
              std::all_of(out.begin(), out.end(), [](uint8_t b) { return b == 0; }),
          "entirely unmapped span");
    const size_t calls = guest.calls;
    check(!copy_from_guest(cb, &guest, UINT64_MAX - 1, out.data(), 3) &&
              !copy_from_guest(cb, &guest, 0, out.data(), 1) &&
              !copy_from_guest(cb, &guest, 0x10000, nullptr, 1) &&
              !copy_from_guest(cb, &guest, 0x10000, out.data(), 0) && guest.calls == calls,
          "invalid guest reads never call the engine");
}

enum class Failure { None, Create, Type, Allocate, Bind, Map, Flush };

struct Mock {
    struct Memory {
        VkDeviceSize size;
        std::unique_ptr<uint8_t[]> data;
        bool mapped = false;
        bool bound = false;
    };
    struct Buffer {
        VkDeviceSize size;
        Memory* binding = nullptr;
    };

    Failure fail{};
    unsigned creates = 0, allocations = 0, maps = 0, flushes = 0, unmaps = 0, destroys = 0, frees = 0;
    VkDeviceSize last_size = 0;

    static Mock& state(VkDevice device) { return *reinterpret_cast<Mock*>(device); }

    static VKAPI_ATTR VkResult VKAPI_CALL create(VkDevice d, const VkBufferCreateInfo* info,
                                                  const VkAllocationCallbacks*, VkBuffer* out) {
        auto& mock = state(d);
        check(info->sType == VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO && (info->usage & VK_BUFFER_USAGE_TRANSFER_SRC_BIT) &&
                  info->sharingMode == VK_SHARING_MODE_EXCLUSIVE,
              "upload-only staging buffer");
        if (mock.fail == Failure::Create) { return VK_ERROR_OUT_OF_DEVICE_MEMORY; }
        mock.creates++;
        mock.last_size = info->size;
        *out = reinterpret_cast<VkBuffer>(new Buffer{info->size});
        return VK_SUCCESS;
    }

    static VKAPI_ATTR void VKAPI_CALL requirements(VkDevice d, VkBuffer buffer, VkMemoryRequirements* out) {
        *out = {reinterpret_cast<Buffer*>(buffer)->size + 128, 128, state(d).fail == Failure::Type ? 2u : 8u};
    }

    static VKAPI_ATTR VkResult VKAPI_CALL allocate(VkDevice d, const VkMemoryAllocateInfo* info,
                                                    const VkAllocationCallbacks*, VkDeviceMemory* out) {
        auto& mock = state(d);
        check(info->memoryTypeIndex == 3 && info->allocationSize == mock.last_size + 128, "host memory requirements");
        if (mock.fail == Failure::Allocate) { return VK_ERROR_OUT_OF_HOST_MEMORY; }
        mock.allocations++;
        auto bytes = std::make_unique_for_overwrite<uint8_t[]>(info->allocationSize);
        *out = reinterpret_cast<VkDeviceMemory>(new Memory{info->allocationSize, std::move(bytes)});
        return VK_SUCCESS;
    }

    static VKAPI_ATTR VkResult VKAPI_CALL bind(VkDevice d, VkBuffer buffer, VkDeviceMemory memory,
                                                VkDeviceSize offset) {
        auto& mem = *reinterpret_cast<Memory*>(memory);
        auto& buf = *reinterpret_cast<Buffer*>(buffer);
        check(!offset && !mem.bound && mem.size >= buf.size && !buf.binding, "dedicated binding");
        if (state(d).fail == Failure::Bind) { return VK_ERROR_DEVICE_LOST; }
        buf.binding = &mem;
        mem.bound = true;
        return VK_SUCCESS;
    }

    static VKAPI_ATTR VkResult VKAPI_CALL map(VkDevice d, VkDeviceMemory memory, VkDeviceSize offset, VkDeviceSize size,
                                               VkMemoryMapFlags, void** data) {
        auto& mem = *reinterpret_cast<Memory*>(memory);
        check(mem.bound && !mem.mapped && !offset && size == VK_WHOLE_SIZE, "whole allocation mapped once");
        if (state(d).fail == Failure::Map) { return VK_ERROR_MEMORY_MAP_FAILED; }
        state(d).maps++;
        mem.mapped = true;
        *data = mem.data.get();
        return VK_SUCCESS;
    }

    static VKAPI_ATTR VkResult VKAPI_CALL flush(VkDevice d, uint32_t count, const VkMappedMemoryRange* ranges) {
        check(count == 1 && ranges->sType == VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE && !ranges->offset &&
                  ranges->size == VK_WHOLE_SIZE && reinterpret_cast<Memory*>(ranges->memory)->mapped,
              "noncoherent flush covers one entire mapping");
        state(d).flushes++;
        return state(d).fail == Failure::Flush ? VK_ERROR_DEVICE_LOST : VK_SUCCESS;
    }

    static VKAPI_ATTR void VKAPI_CALL unmap(VkDevice d, VkDeviceMemory memory) {
        auto& mem = *reinterpret_cast<Memory*>(memory);
        check(mem.mapped, "unmap exactly once");
        mem.mapped = false;
        state(d).unmaps++;
    }

    static VKAPI_ATTR void VKAPI_CALL destroy(VkDevice d, VkBuffer buffer, const VkAllocationCallbacks*) {
        auto* buf = reinterpret_cast<Buffer*>(buffer);
        if (buf->binding) { buf->binding->bound = false; }
        delete buf;
        state(d).destroys++;
    }

    static VKAPI_ATTR void VKAPI_CALL free_memory(VkDevice d, VkDeviceMemory memory, const VkAllocationCallbacks*) {
        auto* mem = reinterpret_cast<Memory*>(memory);
        check(!mem->mapped && !mem->bound, "unmap and destroy buffer before freeing memory");
        delete mem;
        state(d).frees++;
    }

    VulkanLoader vk;
    DeviceMemoryAllocator allocator;
    StagingRing ring;
    std::string error;

    explicit Mock(bool coherent) {
        vk.createBuffer = create;
        vk.getBufferMemoryRequirements = requirements;
        vk.allocateMemory = allocate;
        vk.bindBufferMemory = bind;
        vk.mapMemory = map;
        vk.flushMappedMemoryRanges = flush;
        vk.unmapMemory = unmap;
        vk.destroyBuffer = destroy;
        vk.freeMemory = free_memory;
        auto device = reinterpret_cast<VkDevice>(this);
        allocator.init(device, &vk, 3, coherent);
        ring.init(device, &vk, &allocator);
        check(!creates && !allocations, "lazy staging");
    }

    void balanced() const {
        check(creates == destroys && allocations == frees && maps == unmaps, "all staging resources released");
    }

    ~Mock() {
        ring.shutdown();
        balanced();
    }

    StagingSlice slice(uint64_t serial, VkDeviceSize size, VkDeviceSize align = 1) {
        StagingSlice out;
        check(ring.allocate(serial, size, align, out, error) && out.valid() && out.size == size, "slice allocation");
        return out;
    }
};

void coherent_lifetime() {
    Mock m(true);
    auto first = m.slice(1, 13);
    auto second = m.slice(1, 2, 0);
    auto third = m.slice(1, 1, 1024);
    check(first.buffer == second.buffer && third.buffer == first.buffer && first.offset == 0 && second.offset == 256 &&
              third.offset == 1024 && second.mapped == first.mapped + 256 && third.mapped == first.mapped + 1024,
          "aligned slices and mapped offsets");
    first.mapped[0] = 0x7f;
    check(m.ring.flush_submission(1, m.error) && !m.flushes, "coherent memory skips flush");
    auto pending = m.slice(2, 1);
    check(pending.buffer == first.buffer && pending.offset == 1280 && first.mapped[0] == 0x7f, "shared tail");
    m.ring.discard_submission(2);
    check(m.slice(3, 1).offset == pending.offset && m.creates == 1, "restore previous offset");
    std::thread completion([&] {
        for (int i = 0; i < 1000; ++i) { m.ring.reclaim(1); }
    });
    for (int i = 1; i <= 1000; ++i) {
        auto s = m.slice(3, 16);
        check(s.buffer == first.buffer && s.offset == pending.offset + i * 256, "hot append during reclaim");
        s.mapped[0] = 42;
    }
    check(m.slice(3, StagingRing::kDefaultChunkBytes).buffer != first.buffer, "multi-chunk overflow");
    completion.join();
    check(m.ring.flush_submission(3, m.error), "flush before publication");
    m.ring.discard_submission(3);
    auto reused = m.slice(4, 1);
    check(reused.buffer == first.buffer && !reused.offset && m.maps == 2, "reclaim raced rollback");
    check(m.slice(4, 1, UINT64_MAX).offset == 0 && m.creates == 2, "large alignment does not wrap");
}

void failed_wait() {
    Mock m(true);
    auto first = m.slice(1, 256);
    check(m.slice(2, 128).buffer == first.buffer, "shared before failed wait");
    m.ring.reclaim(1, false);
    m.ring.discard_submission(2);
    auto next = m.slice(3, 256);
    check(next.buffer != first.buffer, "quarantine failed chunk");
    m.ring.reclaim(3);
    check(m.slice(4, 256).buffer == next.buffer && m.maps == 2, "recycle later chunks");
}

void noncoherent_lifetime() {
    {
        Mock partial(false);
        auto first = partial.slice(1, 1);
        check(partial.ring.flush_submission(1, partial.error), "flush first noncoherent slice");
        auto pending = partial.slice(2, 1);
        check(pending.buffer != first.buffer && !pending.offset, "isolate partially used noncoherent tail");
    }
    Mock m(false);
    auto first = m.slice(1, 1);
    m.slice(1, 17);
    m.slice(1, StagingRing::kDefaultChunkBytes);
    auto pending = m.slice(2, 1);
    check(first.buffer != pending.buffer && m.creates == 3, "exclusive chunks before flush");
    check(m.ring.flush_submission(1, m.error) && m.flushes == 2, "one flush per touched chunk");
    check(m.ring.flush_submission(1, m.error) && m.flushes == 2, "clean chunks skip repeat flush");
    m.fail = Failure::Flush;
    check(!m.ring.flush_submission(2, m.error) && m.flushes == 3 && !m.error.empty(), "surface flush failure");
    m.fail = Failure::None;
    check(m.ring.flush_submission(2, m.error) && m.flushes == 4, "failed chunk remains dirty");
    m.ring.discard_submission(2);
    m.slice(3, 9);
    check(m.ring.flush_submission(3, m.error) && m.flushes == 5, "reused mapping needs flush");
    m.ring.reclaim(3);
}

void chunk_limits() {
    Mock m(true);
    constexpr auto chunk = StagingRing::kDefaultChunkBytes;
    static_assert(chunk == 16ull * 1024 * 1024 && StagingRing::kMaxIdleChunks == 16);
    m.slice(1, chunk + 1);
    check(m.last_size == chunk + 4096, "oversized chunk rounded to page");
    m.ring.reclaim(1);
    m.balanced();
    m.slice(2, chunk + 4096);
    check(m.last_size == chunk + 4096, "already aligned oversized chunk");
    m.ring.discard_submission(2);
    m.balanced();
    for (unsigned i = 0; i < 18; ++i) { m.slice(3, chunk); }
    m.ring.reclaim(3);
    check(m.last_size == chunk && m.maps - m.unmaps == 16, "bounded idle memory");
    for (unsigned i = 0; i < 16; ++i) { m.slice(4, chunk); }
    check(m.creates == 20, "all idle chunks reused");
}

void allocation_failures() {
    Mock m(false);
    StagingSlice out;
    check(!m.ring.allocate(1, 0, 1, out, m.error) && !m.ring.allocate(1, UINT64_MAX, 1, out, m.error) && !m.creates,
          "zero and overflowing sizes fail before allocation");
    for (auto fail : {Failure::Create, Failure::Type, Failure::Allocate, Failure::Bind, Failure::Map}) {
        m.fail = fail;
        m.error.clear();
        check(!m.ring.allocate(1, 1, 1, out, m.error) && !out.valid() && !m.error.empty(), "failed allocation");
        m.balanced();
    }
    m.fail = Failure::None;
    out = m.slice(1, 7);
    m.ring.shutdown();
    check(!m.ring.allocate(2, 32, 1, out, m.error) && !out.valid(), "stale output cleared on shutdown");
}

} // namespace

int main() {
    guest_reads();
    coherent_lifetime();
    failed_wait();
    noncoherent_lifetime();
    chunk_limits();
    allocation_failures();
}
