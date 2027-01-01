// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "asagiri/asagiri.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static int failures = 0;

static void check_offsets(const char* name, size_t size_offset, size_t version_offset) {
    if (size_offset != 0) {
        fprintf(stderr, "%s: size offset %zu is not 0\n", name, size_offset);
        failures++;
    }
    if (version_offset != 4) {
        fprintf(stderr, "%s: version offset %zu is not 4\n", name, version_offset);
        failures++;
    }
}

static void check_size(const char* name, size_t size, size_t expected) {
    if (size != expected) {
        fprintf(stderr, "%s: size %zu is not %zu\n", name, size, expected);
        failures++;
    }
}

static void check_offset(const char* name, size_t offset, size_t expected) {
    if (offset != expected) {
        fprintf(stderr, "%s: offset %zu is not %zu\n", name, offset, expected);
        failures++;
    }
}

static void check_interface_version(void) {
    if (ASAGIRI_INTERFACE_VERSION != 6u) {
        fprintf(stderr, "ASAGIRI_INTERFACE_VERSION %u is not 6\n", (unsigned)ASAGIRI_INTERFACE_VERSION);
        failures++;
    }
}

static void check_target_names(void) {
    if (strcmp(ASAGIRI_TARGET_SHADOW_CASCADE_0, "shadow_cascade_0") != 0) {
        fprintf(stderr, "ASAGIRI_TARGET_SHADOW_CASCADE_0 mismatch\n");
        failures++;
    }
    if (strcmp(ASAGIRI_TARGET_SHADOW_CASCADE_1, "shadow_cascade_1") != 0) {
        fprintf(stderr, "ASAGIRI_TARGET_SHADOW_CASCADE_1 mismatch\n");
        failures++;
    }
}

static void* memory_find_run_probe(void* user_data, uint64_t address, uint64_t max_length, uint64_t* out_length) {
    (void)user_data;
    (void)address;
    (void)max_length;
    (void)out_length;
    return NULL;
}

static void check_memory_find_run(void) {
    asagiri_memory_find_run_fn fn = memory_find_run_probe;
    asagiri_callbacks callbacks = {0};
    callbacks.memory_find_run = fn;
    if (callbacks.memory_find_run != fn) {
        fprintf(stderr, "asagiri_callbacks::memory_find_run signature mismatch\n");
        failures++;
    }
}

static void check_settings(void) {
    asagiri_settings value = {0};
    (void)value;
    check_offsets("asagiri_settings", offsetof(asagiri_settings, size), offsetof(asagiri_settings, version));
}

static void check_shader(void) {
    asagiri_shader value = {0};
    (void)value;
    check_offsets("asagiri_shader", offsetof(asagiri_shader, size), offsetof(asagiri_shader, version));
}

static void check_object_desc(void) {
    asagiri_object_desc value = {0};
    (void)value;
    check_offsets("asagiri_object_desc", offsetof(asagiri_object_desc, size), offsetof(asagiri_object_desc, version));
}

static void check_object_event(void) {
    asagiri_object_event value = {0};
    (void)value;
    check_offsets("asagiri_object_event", offsetof(asagiri_object_event, size), offsetof(asagiri_object_event, version));
}

static void check_texture_desc(void) {
    asagiri_texture_desc value = {0};
    (void)value;
    check_offsets("asagiri_texture_desc", offsetof(asagiri_texture_desc, size), offsetof(asagiri_texture_desc, version));
    check_size("asagiri_texture_desc", sizeof(asagiri_texture_desc), 120);
}

static void check_pool_desc(void) {
    asagiri_pool_desc value = {0};
    (void)value;
    check_offsets("asagiri_pool_desc", offsetof(asagiri_pool_desc, size), offsetof(asagiri_pool_desc, version));
    check_size("asagiri_pool_desc", sizeof(asagiri_pool_desc), 64);
}

static void check_program_desc(void) {
    asagiri_program_desc value = {0};
    (void)value;
    check_offsets("asagiri_program_desc", offsetof(asagiri_program_desc, size), offsetof(asagiri_program_desc, version));
    check_size("asagiri_program_desc", sizeof(asagiri_program_desc), 104);
}

static void check_event_desc(void) {
    asagiri_event_desc value = {0};
    (void)value;
    check_offsets("asagiri_event_desc", offsetof(asagiri_event_desc, size), offsetof(asagiri_event_desc, version));
    check_size("asagiri_event_desc", sizeof(asagiri_event_desc), 40);
}

static void check_sync_desc(void) {
    asagiri_sync_desc value = {0};
    (void)value;
    check_offsets("asagiri_sync_desc", offsetof(asagiri_sync_desc, size), offsetof(asagiri_sync_desc, version));
    check_size("asagiri_sync_desc", sizeof(asagiri_sync_desc), 32);
}

static void check_binding_layout(void) {
    asagiri_binding_layout value = {0};
    (void)value;
    check_offsets("asagiri_binding_layout", offsetof(asagiri_binding_layout, size), offsetof(asagiri_binding_layout, version));
    check_size("asagiri_binding_layout", sizeof(asagiri_binding_layout), 32);
}

static void check_binding_entry(void) {
    check_size("asagiri_binding_entry", sizeof(asagiri_binding_entry), 32);
}

static void check_range(void) {
    asagiri_range value = {0};
    (void)value;
    check_offsets("asagiri_range", offsetof(asagiri_range, size), offsetof(asagiri_range, version));
}

static void check_target(void) {
    asagiri_target value = {0};
    (void)value;
    check_offsets("asagiri_target", offsetof(asagiri_target, size), offsetof(asagiri_target, version));
}

static void check_callbacks(void) {
    asagiri_callbacks value = {0};
    (void)value;
    check_offsets("asagiri_callbacks", offsetof(asagiri_callbacks, size), offsetof(asagiri_callbacks, version));
}

static void check_create_info(void) {
    asagiri_create_info value = {0};
    (void)value;
    check_offsets("asagiri_create_info", offsetof(asagiri_create_info, size), offsetof(asagiri_create_info, version));
    check_offset("asagiri_create_info::render_scale", offsetof(asagiri_create_info, render_scale), 156);
    check_offset("asagiri_create_info::max_anisotropy", offsetof(asagiri_create_info, max_anisotropy), 160);
}

static void check_host_buffer_bind(void) {
    asagiri_host_buffer_bind value = {0};
    (void)value;
    check_offset("asagiri_host_buffer_bind::program_address",
                 offsetof(asagiri_host_buffer_bind, program_address), 24);
}

static void check_command_list(void) {
    asagiri_command_list value = {0};
    (void)value;
    check_offsets("asagiri_command_list", offsetof(asagiri_command_list, size), offsetof(asagiri_command_list, version));
}

static void check_submission_target(void) {
    asagiri_submission_target value = {0};
    (void)value;
    check_offsets("asagiri_submission_target", offsetof(asagiri_submission_target, size), offsetof(asagiri_submission_target, version));
}

static void check_submission(void) {
    asagiri_submission value = {0};
    (void)value;
    check_offsets("asagiri_submission", offsetof(asagiri_submission, size), offsetof(asagiri_submission, version));
}

int main(void) {
    check_settings();
    check_shader();
    check_object_desc();
    check_object_event();
    check_texture_desc();
    check_pool_desc();
    check_program_desc();
    check_event_desc();
    check_sync_desc();
    check_binding_layout();
    check_binding_entry();
    check_range();
    check_target();
    check_callbacks();
    check_create_info();
    check_host_buffer_bind();
    check_command_list();
    check_submission_target();
    check_submission();
    check_interface_version();
    check_target_names();
    check_memory_find_run();
    return failures == 0 ? 0 : 1;
}
