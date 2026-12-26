// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "asagiri/asagiri.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>

extern "C" const char* asagiri_validate_object_desc(const asagiri_object_desc* desc);
extern "C" const char* asagiri_validate_binding_layout(const void* layout, size_t layout_size);

namespace {

int failures = 0;

void expect_valid(const char* what, const char* reason) {
    if (reason != nullptr) {
        std::fprintf(stderr, "%s: rejected: %s\n", what, reason);
        failures++;
    }
}

void expect_invalid(const char* what, const char* reason) {
    if (reason == nullptr) {
        std::fprintf(stderr, "%s: accepted\n", what);
        failures++;
    }
}

template <typename T> asagiri_object_desc make_desc(asagiri_object_kind kind, T& payload) {
    payload.size = static_cast<uint32_t>(sizeof(T));
    payload.version = ASAGIRI_INTERFACE_VERSION;
    asagiri_object_desc desc{};
    desc.size = sizeof(desc);
    desc.version = ASAGIRI_INTERFACE_VERSION;
    desc.kind = kind;
    desc.data = &payload;
    desc.data_size = sizeof(T);
    return desc;
}

template <typename T> void test_desc_kind(const char* name, asagiri_object_kind kind) {
    T payload{};
    asagiri_object_desc desc = make_desc(kind, payload);
    expect_valid(name, asagiri_validate_object_desc(&desc));

    desc.data_size = sizeof(T) - 1;
    expect_invalid("wrong data_size", asagiri_validate_object_desc(&desc));
    desc.data_size = sizeof(T) + 1;
    expect_invalid("wrong data_size + 1", asagiri_validate_object_desc(&desc));

    desc.data_size = sizeof(T);
    desc.data = nullptr;
    expect_invalid("NULL data", asagiri_validate_object_desc(&desc));
    desc.data = &payload;

    payload.size = static_cast<uint32_t>(sizeof(T) - 1);
    expect_invalid("wrong inner size", asagiri_validate_object_desc(&desc));
    payload.size = sizeof(T);
    payload.version = ASAGIRI_INTERFACE_VERSION + 1u;
    expect_invalid("wrong inner version", asagiri_validate_object_desc(&desc));
}

void test_object_desc_headers() {
    asagiri_texture_desc payload{};
    asagiri_object_desc desc = make_desc(ASAGIRI_OBJECT_TEXTURE, payload);
    expect_invalid("NULL object desc", asagiri_validate_object_desc(nullptr));

    desc.size = static_cast<uint32_t>(sizeof(desc) - 1);
    expect_invalid("wrong object desc size", asagiri_validate_object_desc(&desc));
    desc.size = sizeof(desc);

    desc.version = ASAGIRI_INTERFACE_VERSION + 1u;
    expect_invalid("wrong object desc version", asagiri_validate_object_desc(&desc));
    desc.version = ASAGIRI_INTERFACE_VERSION;

    desc.kind = static_cast<asagiri_object_kind>(ASAGIRI_OBJECT_SYNC + 1);
    expect_invalid("wrong object desc kind", asagiri_validate_object_desc(&desc));
}

struct TwoEntryLayout {
    asagiri_binding_layout header;
    asagiri_binding_entry entries[2];
};

static_assert(sizeof(TwoEntryLayout) == 96);

TwoEntryLayout make_valid_layout() {
    TwoEntryLayout layout{};
    layout.header.size = sizeof(asagiri_binding_layout);
    layout.header.version = ASAGIRI_INTERFACE_VERSION;
    layout.header.stage = 0;
    layout.header.descriptor_set = 0;
    layout.header.entry_count = 2;
    layout.header.entry_size = sizeof(asagiri_binding_entry);
    layout.header.in_mask = 1;
    layout.header.out_mask = 2;
    return layout;
}

void test_binding_layout() {
    TwoEntryLayout layout = make_valid_layout();
    expect_valid("valid binding_layout", asagiri_validate_binding_layout(&layout, sizeof(layout)));
    expect_invalid("NULL binding_layout", asagiri_validate_binding_layout(nullptr, sizeof(layout)));
    expect_invalid("small binding_layout", asagiri_validate_binding_layout(&layout,
                                                                         sizeof(asagiri_binding_layout) - 1));

    layout.header.size = static_cast<uint32_t>(sizeof(asagiri_binding_layout) - 1);
    expect_invalid("wrong binding_layout header size", asagiri_validate_binding_layout(&layout, sizeof(layout)));
    layout.header.size = sizeof(asagiri_binding_layout);

    layout.header.version = ASAGIRI_INTERFACE_VERSION + 1u;
    expect_invalid("wrong binding_layout header version", asagiri_validate_binding_layout(&layout, sizeof(layout)));
    layout.header.version = ASAGIRI_INTERFACE_VERSION;

    layout.header.entry_size = static_cast<uint32_t>(sizeof(asagiri_binding_entry) - 1);
    expect_invalid("wrong binding_layout entry_size", asagiri_validate_binding_layout(&layout, sizeof(layout)));
    layout.header.entry_size = sizeof(asagiri_binding_entry);

    expect_invalid("short binding_layout size", asagiri_validate_binding_layout(&layout, sizeof(layout) - 1));
    expect_invalid("long binding_layout size", asagiri_validate_binding_layout(&layout, sizeof(layout) + 1));

    layout.header.entry_count = 1;
    expect_invalid("binding_layout entry_count mismatch", asagiri_validate_binding_layout(&layout, sizeof(layout)));

    asagiri_binding_layout empty{};
    empty.size = sizeof(empty);
    empty.version = ASAGIRI_INTERFACE_VERSION;
    empty.entry_count = 0;
    empty.entry_size = sizeof(asagiri_binding_entry);
    expect_valid("binding_layout zero entries", asagiri_validate_binding_layout(&empty, sizeof(empty)));
}

} // namespace

int main() {
    test_desc_kind<asagiri_texture_desc>("texture", ASAGIRI_OBJECT_TEXTURE);
    test_desc_kind<asagiri_pool_desc>("pool", ASAGIRI_OBJECT_POOL);
    test_desc_kind<asagiri_program_desc>("program", ASAGIRI_OBJECT_PROGRAM);
    test_desc_kind<asagiri_event_desc>("event", ASAGIRI_OBJECT_EVENT);
    test_desc_kind<asagiri_sync_desc>("sync", ASAGIRI_OBJECT_SYNC);
    test_object_desc_headers();
    test_binding_layout();
    return failures == 0 ? 0 : 1;
}
