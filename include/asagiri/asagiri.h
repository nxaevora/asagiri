// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#ifndef ASAGIRI_ASAGIRI_H
#define ASAGIRI_ASAGIRI_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Version of every structure in this header. A caller sets size to sizeof(struct) and version to this value.
#define ASAGIRI_INTERFACE_VERSION 6u

// Vulkan handles cross the interface as 64-bit values. Vulkan enums and flag values cross as uint32_t.
typedef uint64_t asagiri_vulkan_handle;

// Setting flag for the debug mode that checks the guest fence contract and reports each violation.
#define ASAGIRI_SETTING_DEBUG_FENCE_CHECKS (1u << 0)

typedef enum asagiri_result {
    ASAGIRI_RESULT_OK = 0,
    ASAGIRI_RESULT_INVALID_ARGUMENT = 1,
    ASAGIRI_RESULT_UNSUPPORTED = 2,
    ASAGIRI_RESULT_OUT_OF_MEMORY = 3
} asagiri_result;

typedef enum asagiri_object_kind {
    ASAGIRI_OBJECT_TEXTURE = 0,
    ASAGIRI_OBJECT_POOL = 1,
    ASAGIRI_OBJECT_PROGRAM = 2,
    ASAGIRI_OBJECT_EVENT = 3,
    ASAGIRI_OBJECT_SYNC = 4
} asagiri_object_kind;

typedef enum asagiri_log_level {
    ASAGIRI_LOG_INFO = 0,
    ASAGIRI_LOG_WARNING = 1,
    ASAGIRI_LOG_ERROR = 2
} asagiri_log_level;

// The Asagiri instance is opaque to the engine.
typedef struct asagiri asagiri;

// No Vulkan object changes its owner through a call. The engine owns the queues and the swapchain.
// Asagiri never calls vkQueueSubmit or vkQueuePresentKHR.

// Thread safety: guest threads call object_changed, object_removed, range_need_read,
// range_need_write, target_acquire and target_release from any thread.

// The engine thread calls submission_submit. memory_find, object_find and shader_get run on the
// thread that calls submission_submit. memory_find also runs on the thread that calls
// range_need_read or range_need_write. memory_find_run runs on the thread that calls
// range_need_read. They never run on the Asagiri thread while guest threads can mutate the range.

// The Asagiri thread records command buffers and calls command_buffers_ready.
// Only the table of GPU-written ranges is shared by guest threads and the Asagiri thread, and it has its own lock.
// All other per-frame data belongs to a frame slot and needs no lock.

// Flags for create. Bit mask of ASAGIRI_SETTING_* values, 0 for defaults.
typedef struct asagiri_settings {
    uint32_t size;
    uint32_t version;
    uint32_t flags;
} asagiri_settings;

// SPIR-V words and binding layout of one stage. The engine keeps shader data alive until object_removed.
typedef struct asagiri_shader {
    uint32_t size;
    uint32_t version;
    const uint32_t* spirv_words;
    size_t spirv_word_count;
    const void* binding_layout;
    size_t binding_layout_size;
} asagiri_shader;

// Engine-side description of one texture, pool, event or sync object, valid only during submission_submit.
typedef struct asagiri_object_desc {
    uint32_t size;
    uint32_t version;
    asagiri_object_kind kind;
    const void* data;
    size_t data_size;
} asagiri_object_desc;

// Identity of an object by guest GPU address and generation.
typedef struct asagiri_object_event {
    uint32_t size;
    uint32_t version;
    asagiri_object_kind kind;
    uint64_t address;
    uint64_t generation;
} asagiri_object_event;

// Pool kinds for asagiri_pool_desc.pool_kind.
typedef enum asagiri_pool_kind {
    ASAGIRI_POOL_MEMORY = 0,
    ASAGIRI_POOL_TEXTURE = 1,
    ASAGIRI_POOL_SAMPLER = 2
} asagiri_pool_kind;

// Binding kinds for asagiri_binding_entry.kind.
typedef enum asagiri_binding_kind {
    ASAGIRI_BINDING_CB = 0,
    ASAGIRI_BINDING_SSBO = 1,
    ASAGIRI_BINDING_TEX = 2,
    ASAGIRI_BINDING_IMG = 3,
    ASAGIRI_BINDING_AUX = 4
} asagiri_binding_kind;

// Payload of ASAGIRI_OBJECT_TEXTURE. size is sizeof(asagiri_texture_desc).
typedef struct asagiri_texture_desc {
    uint32_t size;
    uint32_t version;
    uint64_t address;
    uint64_t pool;
    uint64_t pool_offset;
    uint64_t storage_size;
    uint64_t layer_stride;
    uint32_t pool_generation;
    uint32_t flags;
    uint32_t target;
    uint32_t format;
    uint32_t width;
    uint32_t height;
    uint32_t depth;
    uint32_t levels;
    uint32_t samples;
    uint32_t linear_stride;
    uint32_t swizzle[4];
    uint32_t depth_stencil_mode;
    uint8_t bytes_per_block;
    uint8_t block_width;
    uint8_t block_height;
    uint8_t dim;
    uint8_t tile_x;
    uint8_t tile_y;
    uint8_t tile_z;
    uint8_t kind;
    uint8_t depth_stencil;
    uint8_t reserved[3];
} asagiri_texture_desc;

// Payload of ASAGIRI_OBJECT_POOL. size is sizeof(asagiri_pool_desc).
typedef struct asagiri_pool_desc {
    uint32_t size;
    uint32_t version;
    uint32_t pool_kind;
    uint32_t flags;
    uint64_t gpu_address;
    uint64_t block_linear_address;
    uint64_t storage_address;
    uint64_t byte_size;
    uint64_t memory_pool;
    uint32_t memory_pool_generation;
    uint32_t entry_count;
} asagiri_pool_desc;

// Payload of ASAGIRI_OBJECT_PROGRAM. size is sizeof(asagiri_program_desc).
typedef struct asagiri_program_desc {
    uint32_t size;
    uint32_t version;
    uint64_t device;
    uint64_t set_ns;
    uint32_t device_generation;
    uint32_t stage_mask;
    uint64_t shader_base;
    uint32_t stage_code_offset[6];
    uint32_t stage_cb_offset[6];
    uint32_t compute_block[3];
    uint32_t compute_shared_bytes;
} asagiri_program_desc;

// Payload of ASAGIRI_OBJECT_EVENT. size is sizeof(asagiri_event_desc).
typedef struct asagiri_event_desc {
    uint32_t size;
    uint32_t version;
    uint64_t pool;
    uint64_t offset;
    uint64_t gpu_address;
    uint64_t cpu_address;
} asagiri_event_desc;

// Payload of ASAGIRI_OBJECT_SYNC. size is sizeof(asagiri_sync_desc).
typedef struct asagiri_sync_desc {
    uint32_t size;
    uint32_t version;
    uint64_t device;
    uint32_t state;
    uint32_t syncpoint;
    uint32_t value;
    uint32_t serial;
} asagiri_sync_desc;

// Header of asagiri_shader.binding_layout, followed by entry_count asagiri_binding_entry records.
typedef struct asagiri_binding_layout {
    uint32_t size;
    uint32_t version;
    uint32_t stage;
    uint32_t descriptor_set;
    uint32_t entry_count;
    uint32_t entry_size;
    uint32_t in_mask;
    uint32_t out_mask;
} asagiri_binding_layout;

// One binding of asagiri_binding_layout.
typedef struct asagiri_binding_entry {
    uint32_t binding;
    uint32_t descriptor_type;
    uint32_t descriptor_count;
    uint32_t kind;
    uint32_t source_bank;
    uint32_t source_offset;
    uint32_t aux_bank;
    uint32_t aux_flags;
} asagiri_binding_entry;

// Sentinel range: range_need_read flushes all GPU writes and range_need_write clears all ranges.
#define ASAGIRI_RANGE_ALL_ADDRESS 0ull
#define ASAGIRI_RANGE_ALL_LENGTH UINT64_MAX

// Guest GPU address and length in bytes of a memory range.
typedef struct asagiri_range {
    uint32_t size;
    uint32_t version;
    uint64_t address;
    uint64_t length;
} asagiri_range;

// Canonical target names.
#define ASAGIRI_TARGET_PRESENT "present"
#define ASAGIRI_TARGET_SCENE_COLOR "scene_color"
#define ASAGIRI_TARGET_SCENE_DEPTH "scene_depth"
#define ASAGIRI_TARGET_GBUFFER_NORMAL "gbuffer_normal"
#define ASAGIRI_TARGET_GBUFFER_ALBEDO "gbuffer_albedo"
#define ASAGIRI_TARGET_SHADOW_MASK "shadow_mask"
#define ASAGIRI_TARGET_SHADOW_CASCADE_0 "shadow_cascade_0"
#define ASAGIRI_TARGET_SHADOW_CASCADE_1 "shadow_cascade_1"

// Canonical effect point names.
#define ASAGIRI_EFFECT_POINT_PRE_LIT_AO "pre_lit_ao"
#define ASAGIRI_EFFECT_POINT_POST_LIT_AO "post_lit_ao"
#define ASAGIRI_EFFECT_POINT_POST_LIT_FOLIAGE "post_lit_foliage"
#define ASAGIRI_EFFECT_POINT_POST_LIT_VFOG "post_lit_vfog"

// Target names and effect point names are NUL-terminated UTF-8 strings.
// Named target with its image, layout, width and height. target_acquire fills the fields after name.
typedef struct asagiri_target {
    uint32_t size;
    uint32_t version;
    const char* name;
    asagiri_vulkan_handle image;
    asagiri_vulkan_handle semaphore;
    uint32_t layout;
    uint32_t width;
    uint32_t height;
} asagiri_target;

typedef void* (*asagiri_memory_find_fn)(void* user_data, uint64_t address, uint64_t length);
typedef void* (*asagiri_memory_find_run_fn)(void* user_data, uint64_t address, uint64_t max_length,
                                            uint64_t* out_length);
typedef bool (*asagiri_object_find_fn)(void* user_data, uint64_t address, uint64_t generation,
                                       asagiri_object_desc* out_desc);
typedef asagiri_result (*asagiri_shader_get_fn)(void* user_data, uint64_t program_address,
                                                uint64_t program_generation, uint32_t stage,
                                                asagiri_shader* out_shader);
typedef void (*asagiri_submission_done_fn)(void* user_data, uint64_t sync_token);
typedef void (*asagiri_frame_done_fn)(void* user_data, uint64_t frame_number);
typedef void (*asagiri_effect_point_fn)(void* user_data, const char* point_name,
                                        asagiri_vulkan_handle command_buffer, const asagiri_target* targets,
                                        uint32_t target_count);
typedef void (*asagiri_log_fn)(void* user_data, asagiri_log_level level, const char* message);

// Called on the Asagiri thread when the recording of one submission finished. The engine submits the handles
// to the queue with the wait and signal semaphores of the submission that carries sync_token.
// Asagiri does not reuse the command buffers until submission_done for that sync token.
typedef void (*asagiri_command_buffers_ready_fn)(void* user_data, uint64_t sync_token,
                                                 const asagiri_vulkan_handle* command_buffers,
                                                 uint32_t command_buffer_count);

// Submits command_buffer with fence for a read-back copy. Runs on the thread that calls range_need_read.
typedef asagiri_result (*asagiri_submit_readback_fn)(void* user_data, asagiri_vulkan_handle command_buffer,
                                                     asagiri_vulkan_handle fence);
// Reports that range [address, address + length) became GPU_WRITTEN. Runs on the submission_submit thread.
typedef void (*asagiri_range_gpu_written_fn)(void* user_data, uint64_t address, uint64_t length);

typedef struct asagiri_callbacks {
    uint32_t size;
    uint32_t version;
    asagiri_memory_find_fn memory_find;
    asagiri_memory_find_run_fn memory_find_run;
    asagiri_object_find_fn object_find;
    asagiri_shader_get_fn shader_get;
    asagiri_submission_done_fn submission_done;
    asagiri_frame_done_fn frame_done;
    asagiri_effect_point_fn effect_point;
    asagiri_log_fn log;
    asagiri_command_buffers_ready_fn command_buffers_ready;
    asagiri_submit_readback_fn submit_readback;
    asagiri_range_gpu_written_fn range_gpu_written;
} asagiri_callbacks;

// Engine-owned device, queue, callbacks and settings used by create.
typedef struct asagiri_create_info {
    uint32_t size;
    uint32_t version;
    asagiri_vulkan_handle device;
    asagiri_vulkan_handle queue;
    uint32_t queue_family_index;
    // Vulkan memory type index for host-visible readback memory, and 1 when that type is coherent, else 0.
    uint32_t host_memory_type_index;
    uint32_t host_memory_coherent;
    asagiri_settings settings;
    asagiri_callbacks callbacks;
    void* user_data;
    // Vulkan memory type index for device-local image memory.
    uint32_t device_memory_type_index;
    // Engine render scale. 1.0 is native resolution. Read during asagiri_create only.
    float render_scale;
    // Engine sampler anisotropy override. 0 or 1 means no override. Valid range is 0 to 16.
    uint32_t max_anisotropy;
} asagiri_create_info;

// Raw recorded command list bytes. data stays valid for the call.
typedef struct asagiri_command_list {
    uint32_t size;
    uint32_t version;
    const void* data;
    size_t length;
} asagiri_command_list;

// Entry and exit image layouts of one named target for a submission.
typedef struct asagiri_submission_target {
    uint32_t size;
    uint32_t version;
    const char* name;
    uint32_t entry_layout;
    uint32_t exit_layout;
} asagiri_submission_target;

// One host-owned buffer override for the engine buffer binding at stage and slot.
typedef struct asagiri_host_buffer_bind {
    uint32_t stage;
    uint32_t slot;
    uint64_t size;
    const void* data;
    // 0 matches every program (v5 behavior). Non-zero matches only draws whose bound program for stage
    // has id.address == program_address.
    uint64_t program_address;
} asagiri_host_buffer_bind;

// One queue submission: command lists, sync token, semaphores, target layouts and frame number.
// sync_token is passed to submission_done and frame_number is passed to frame_done.
typedef struct asagiri_submission {
    uint32_t size;
    uint32_t version;
    const asagiri_command_list* command_lists;
    uint32_t command_list_count;
    uint64_t sync_token;
    const asagiri_vulkan_handle* wait_semaphores;
    uint32_t wait_semaphore_count;
    const asagiri_vulkan_handle* signal_semaphores;
    uint32_t signal_semaphore_count;
    const asagiri_submission_target* targets;
    uint32_t target_count;
    uint64_t frame_number;
    // Engine-owned fence, created before submission_submit and signaled by the engine at vkQueueSubmit.
    asagiri_vulkan_handle completion_fence;
    // 1 when this submission is the last queue submission of its frame, else 0.
    uint32_t is_frame_last;
    // Optional host-buffer overrides; host_buffers holds host_buffer_count entries.
    uint32_t host_buffer_count;
    const asagiri_host_buffer_bind* host_buffers;
} asagiri_submission;

// Creates one Asagiri instance. Validates info, out_instance, the nested headers, all callbacks and the handles.
asagiri_result asagiri_create(const asagiri_create_info* info, asagiri** out_instance);

// Destroys the instance. A NULL instance is an invalid argument.
asagiri_result asagiri_destroy(asagiri* instance);

// Submits one queue submission. If it holds an unsupported operation, returns ASAGIRI_RESULT_UNSUPPORTED
// with a reason in out_reason (which may be NULL) before anything is recorded.
asagiri_result asagiri_submission_submit(asagiri* instance, const asagiri_submission* submission,
                                         const char** out_reason);

// Reports that an object got a new generation. Guest threads may call it any time.
asagiri_result asagiri_object_changed(asagiri* instance, const asagiri_object_event* object);

// Reports that an object went away. Guest threads may call it any time.
asagiri_result asagiri_object_removed(asagiri* instance, const asagiri_object_event* object);

// Reports that the guest CPU is about to read a range. Asagiri finishes the GPU writes and copies the bytes back.
asagiri_result asagiri_range_need_read(asagiri* instance, const asagiri_range* range);

// Reports that the guest CPU is about to write a range. Asagiri invalidates the device copy of the range.
asagiri_result asagiri_range_need_write(asagiri* instance, const asagiri_range* range);

// Fills image, semaphore, layout, width and height of target for target->name.
asagiri_result asagiri_target_acquire(asagiri* instance, asagiri_target* target);

// Returns the target to Asagiri with target->layout as its final layout.
asagiri_result asagiri_target_release(asagiri* instance, const asagiri_target* target);

#ifdef __cplusplus
}
#endif

#endif
