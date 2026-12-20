// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#pragma once

#include "probe_common.h"

#include <vector>

class HostMemory {
  public:
    HostMemory() = default;
    ~HostMemory();
    HostMemory(const HostMemory&) = delete;
    HostMemory& operator=(const HostMemory&) = delete;

    bool reserve(size_t bytes, bool writeWatch);
    bool commit(size_t offset, size_t bytes);
    bool commitAll();
    uint8_t* data() const { return static_cast<uint8_t*>(base_); }
    size_t size() const { return size_; }
    bool resetWriteWatch();
    bool getWriteWatchPages(std::vector<uintptr_t>& pages) const;

  private:
    void release();
    void* base_ = nullptr;
    size_t size_ = 0;
};
