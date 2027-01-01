// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "asagiri/asagiri.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <type_traits>

static int failures = 0;

static void check_offsets(const char* name, size_t size_offset, size_t version_offset) {
    if (size_offset != 0) {
        std::fprintf(stderr, "%s: size offset %zu is not 0\n", name, size_offset);
        failures++;
    }
    if (version_offset != 4) {
        std::fprintf(stderr, "%s: version offset %zu is not 4\n", name, version_offset);
        failures++;
    }
}

static void check_size(const char* name, size_t size, size_t expected) {
    if (size != expected) {
        std::fprintf(stderr, "%s: size %zu is not %zu\n", name, size, expected);
        failures++;
    }
}

static void check_interface_version() {
    if (ASAGIRI_INTERFACE_VERSION != 6u) {
        std::fprintf(stderr, "ASAGIRI_INTERFACE_VERSION %u is not 6\n", static_cast<unsigned>(ASAGIRI_INTERFACE_VERSION));
        failures++;
    }
}

static void check_target_names() {
    if (std::strcmp(ASAGIRI_TARGET_SHADOW_CASCADE_0, "shadow_cascade_0") != 0) {
        std::fprintf(stderr, "ASAGIRI_TARGET_SHADOW_CASCADE_0 mismatch\n");
        failures++;
    }
    if (std::strcmp(ASAGIRI_TARGET_SHADOW_CASCADE_1, "shadow_cascade_1") != 0) {
        std::fprintf(stderr, "ASAGIRI_TARGET_SHADOW_CASCADE_1 mismatch\n");
        failures++;
    }
}

static void check_offset(const char* name, size_t offset, size_t expected) {
    if (offset != expected) {
        std::fprintf(stderr, "%s: offset %zu is not %zu\n", name, offset, expected);
        failures++;
    }
}

static void check_create_rejects_wrong_header() {
    asagiri_create_info info{};
    info.size = 152;
    info.version = ASAGIRI_INTERFACE_VERSION;
    asagiri* out = nullptr;
    if (asagiri_create(&info, &out) != ASAGIRI_RESULT_INVALID_ARGUMENT || out != nullptr) {
        std::fprintf(stderr, "asagiri_create accepts create_info size 152\n");
        failures++;
    }
    info.size = sizeof(info);
    info.version = 4u;
    out = nullptr;
    if (asagiri_create(&info, &out) != ASAGIRI_RESULT_INVALID_ARGUMENT || out != nullptr) {
        std::fprintf(stderr, "asagiri_create accepts interface version 4\n");
        failures++;
    }
}

template <typename T>
static void check_struct(const char* name) {
    T value{};
    (void)value;
    check_offsets(name, offsetof(T, size), offsetof(T, version));
}

template <typename T>
static void check_struct_size(const char* name, size_t expected) {
    check_struct<T>(name);
    check_size(name, sizeof(T), expected);
}

extern "C" {
typedef void* (*memory_find_fn)(void*, uint64_t, uint64_t);
typedef void* (*memory_find_run_fn)(void*, uint64_t, uint64_t, uint64_t*);
typedef bool (*object_find_fn)(void*, uint64_t, uint64_t, asagiri_object_desc*);
typedef asagiri_result (*shader_get_fn)(void*, uint64_t, uint64_t, uint32_t, asagiri_shader*);
typedef void (*submission_done_fn)(void*, uint64_t);
typedef void (*frame_done_fn)(void*, uint64_t);
typedef void (*effect_point_fn)(void*, const char*, asagiri_vulkan_handle, const asagiri_target*, uint32_t);
typedef void (*log_fn)(void*, asagiri_log_level, const char*);
typedef void (*command_buffers_ready_fn)(void*, uint64_t, const asagiri_vulkan_handle*, uint32_t);
typedef asagiri_result (*create_fn)(const asagiri_create_info*, asagiri**);
typedef asagiri_result (*destroy_fn)(asagiri*);
typedef asagiri_result (*submission_submit_fn)(asagiri*, const asagiri_submission*, const char**);
typedef asagiri_result (*object_changed_fn)(asagiri*, const asagiri_object_event*);
typedef asagiri_result (*object_removed_fn)(asagiri*, const asagiri_object_event*);
typedef asagiri_result (*range_need_read_fn)(asagiri*, const asagiri_range*);
typedef asagiri_result (*range_need_write_fn)(asagiri*, const asagiri_range*);
typedef asagiri_result (*target_acquire_fn)(asagiri*, asagiri_target*);
typedef asagiri_result (*target_release_fn)(asagiri*, const asagiri_target*);
}

static_assert(std::is_same_v<asagiri_memory_find_fn, memory_find_fn>);
static_assert(std::is_same_v<asagiri_memory_find_run_fn, memory_find_run_fn>);
static_assert(std::is_same_v<asagiri_object_find_fn, object_find_fn>);
static_assert(std::is_same_v<asagiri_shader_get_fn, shader_get_fn>);
static_assert(std::is_same_v<asagiri_submission_done_fn, submission_done_fn>);
static_assert(std::is_same_v<asagiri_frame_done_fn, frame_done_fn>);
static_assert(std::is_same_v<asagiri_effect_point_fn, effect_point_fn>);
static_assert(std::is_same_v<asagiri_log_fn, log_fn>);
static_assert(std::is_same_v<asagiri_command_buffers_ready_fn, command_buffers_ready_fn>);

static_assert(std::is_same_v<decltype(asagiri_callbacks::memory_find), memory_find_fn>);
static_assert(std::is_same_v<decltype(asagiri_callbacks::memory_find_run), memory_find_run_fn>);
static_assert(std::is_same_v<decltype(asagiri_callbacks::object_find), object_find_fn>);
static_assert(std::is_same_v<decltype(asagiri_callbacks::shader_get), shader_get_fn>);
static_assert(std::is_same_v<decltype(asagiri_callbacks::submission_done), submission_done_fn>);
static_assert(std::is_same_v<decltype(asagiri_callbacks::frame_done), frame_done_fn>);
static_assert(std::is_same_v<decltype(asagiri_callbacks::effect_point), effect_point_fn>);
static_assert(std::is_same_v<decltype(asagiri_callbacks::log), log_fn>);
static_assert(std::is_same_v<decltype(asagiri_callbacks::command_buffers_ready), command_buffers_ready_fn>);

static_assert(std::is_same_v<decltype(&asagiri_create), create_fn>);
static_assert(std::is_same_v<decltype(&asagiri_destroy), destroy_fn>);
static_assert(std::is_same_v<decltype(&asagiri_submission_submit), submission_submit_fn>);
static_assert(std::is_same_v<decltype(&asagiri_object_changed), object_changed_fn>);
static_assert(std::is_same_v<decltype(&asagiri_object_removed), object_removed_fn>);
static_assert(std::is_same_v<decltype(&asagiri_range_need_read), range_need_read_fn>);
static_assert(std::is_same_v<decltype(&asagiri_range_need_write), range_need_write_fn>);
static_assert(std::is_same_v<decltype(&asagiri_target_acquire), target_acquire_fn>);
static_assert(std::is_same_v<decltype(&asagiri_target_release), target_release_fn>);

int main() {
    check_struct<asagiri_settings>("asagiri_settings");
    check_struct<asagiri_shader>("asagiri_shader");
    check_struct<asagiri_object_desc>("asagiri_object_desc");
    check_struct<asagiri_object_event>("asagiri_object_event");
    check_struct_size<asagiri_texture_desc>("asagiri_texture_desc", 120);
    check_struct_size<asagiri_pool_desc>("asagiri_pool_desc", 64);
    check_struct_size<asagiri_program_desc>("asagiri_program_desc", 104);
    check_struct_size<asagiri_event_desc>("asagiri_event_desc", 40);
    check_struct_size<asagiri_sync_desc>("asagiri_sync_desc", 32);
    check_struct_size<asagiri_binding_layout>("asagiri_binding_layout", 32);
    check_size("asagiri_binding_entry", sizeof(asagiri_binding_entry), 32);
    check_struct<asagiri_range>("asagiri_range");
    check_struct<asagiri_target>("asagiri_target");
    check_struct<asagiri_callbacks>("asagiri_callbacks");
    check_struct_size<asagiri_create_info>("asagiri_create_info", 168);
    check_offset("asagiri_create_info::device_memory_type_index",
                 offsetof(asagiri_create_info, device_memory_type_index), 152);
    check_offset("asagiri_create_info::render_scale", offsetof(asagiri_create_info, render_scale), 156);
    check_offset("asagiri_create_info::max_anisotropy", offsetof(asagiri_create_info, max_anisotropy), 160);
    check_struct<asagiri_command_list>("asagiri_command_list");
    check_struct<asagiri_submission_target>("asagiri_submission_target");
    check_struct_size<asagiri_submission>("asagiri_submission", 112);
    check_offset("asagiri_submission::host_buffer_count", offsetof(asagiri_submission, host_buffer_count), 100);
    check_offset("asagiri_submission::host_buffers", offsetof(asagiri_submission, host_buffers), 104);
    check_size("asagiri_host_buffer_bind", sizeof(asagiri_host_buffer_bind), 32);
    check_offset("asagiri_host_buffer_bind::size", offsetof(asagiri_host_buffer_bind, size), 8);
    check_offset("asagiri_host_buffer_bind::data", offsetof(asagiri_host_buffer_bind, data), 16);
    check_offset("asagiri_host_buffer_bind::program_address",
                 offsetof(asagiri_host_buffer_bind, program_address), 24);
    check_interface_version();
    check_target_names();
    check_create_rejects_wrong_header();
    return failures == 0 ? 0 : 1;
}
