// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "asagiri/asagiri.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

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

static void check_interface_version(void) {
    if (ASAGIRI_INTERFACE_VERSION != 1u) {
        fprintf(stderr, "ASAGIRI_INTERFACE_VERSION %u is not 1\n", (unsigned)ASAGIRI_INTERFACE_VERSION);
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
    check_range();
    check_target();
    check_callbacks();
    check_create_info();
    check_command_list();
    check_submission_target();
    check_submission();
    check_interface_version();
    return failures == 0 ? 0 : 1;
}
