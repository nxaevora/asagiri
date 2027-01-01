// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#pragma once

#include "buffer_cache.h"
#include "object_cache.h"

#include <array>

namespace asagiri_res {

// Copy with logical queue state. Publish only after the complete submission is accepted.
struct CounterState {
    uint64_t draws = 0;
    uint64_t last_tick_ns = 0, batch_now_ns = 0;
    uint32_t reset_mask = 0;
    std::array<uint64_t, 17> reset{};
    struct EventWord {
        uint64_t serial;
        uint32_t value;
    };
    std::map<uint64_t, EventWord> events;
};

struct BufferOp {
    Span dst;
    uint32_t words[4]{};
};

bool prepare_counter(const asagiri_op::CompactOp&, CounterState&, BufferOp&, BufferPlan&, std::string&);
bool record_report(const BufferOp&, BufferCache&, BufferPlan&, const VulkanLoader&, VkCommandBuffer, std::string&);

bool prepare_buffer_op(const asagiri_op::DecodedOp& op, CounterState& counters, BufferOp& data, BufferCache& cache,
                       BufferPlan& plan, const asagiri_objects::Snapshot& objects, const asagiri_callbacks& callbacks,
                       void* user, std::string& error);

bool record_buffer_op(const asagiri_op::DecodedOp& op, BufferOp& data, BufferCache& cache, BufferPlan& plan,
                      const VulkanLoader& vk, VkCommandBuffer cb, std::string& error);

} // namespace asagiri_res
