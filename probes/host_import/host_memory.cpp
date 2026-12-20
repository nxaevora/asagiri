// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "host_memory.h"

HostMemory::~HostMemory() { release(); }

void HostMemory::release() {
    if (base_ != nullptr) {
        VirtualFree(base_, 0, MEM_RELEASE);
        base_ = nullptr;
    }
    size_ = 0;
}

bool HostMemory::reserve(size_t bytes, bool writeWatch) {
    release();
    const DWORD flags = MEM_RESERVE | (writeWatch ? MEM_WRITE_WATCH : 0);
    base_ = VirtualAlloc(nullptr, bytes, flags, PAGE_NOACCESS);
    if (base_ == nullptr) { return false; }
    size_ = bytes;
    return true;
}

bool HostMemory::commit(size_t offset, size_t bytes) {
    if (base_ == nullptr || offset > size_ || bytes > size_ - offset) { return false; }
    void* target = static_cast<uint8_t*>(base_) + offset;
    return VirtualAlloc(target, bytes, MEM_COMMIT, PAGE_READWRITE) == target;
}

bool HostMemory::commitAll() { return commit(0, size_); }

bool HostMemory::resetWriteWatch() {
    if (base_ == nullptr) { return false; }
    return ResetWriteWatch(base_, size_) == 0;
}

bool HostMemory::getWriteWatchPages(std::vector<uintptr_t>& pages) const {
    pages.clear();
    if (base_ == nullptr) { return false; }
    const ULONG_PTR capacity = static_cast<ULONG_PTR>(size_ / kPageBytes + 1);
    std::vector<void*> addresses(capacity);
    ULONG_PTR count = capacity;
    DWORD granularity = 0;
    if (GetWriteWatch(0, base_, size_, addresses.data(), &count, &granularity) != 0) { return false; }
    pages.resize(static_cast<size_t>(count));
    for (ULONG_PTR i = 0; i < count; ++i) {
        pages[static_cast<size_t>(i)] = reinterpret_cast<uintptr_t>(addresses[static_cast<size_t>(i)]);
    }
    return true;
}
