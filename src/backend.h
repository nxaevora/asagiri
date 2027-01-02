// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#pragma once

#include "buffer_ops.h"
#include "decode_diag.h"
#include "graphics_pipeline.h"
#include "host_buffer.h"
#include "texture_cache.h"

#include <algorithm>
#include <condition_variable>
#include <exception>
#include <functional>
#include <list>
#include <optional>
#include <set>
#include <span>
#include <unordered_map>

namespace asagiri_res {

using Image = std::shared_ptr<TextureImage>;
inline uint8_t color_attachment_mask(std::span<const Image> colors, const TextureImage* image) {
    uint8_t mask = 0;
    for (size_t i = 0; i < colors.size() && i < 8; ++i) {
        if (colors[i].get() == image) { mask |= 1u << i; }
    }
    return mask;
}

using Sampler = std::shared_ptr<TextureSampler>;
using State = asagiri_vk::VkRecordState;
using Op = asagiri_op::DecodedOp;

struct QueueState {
    State state;
    CounterState counters;
    bool capturing = false;
    bool feedback_initialized = false;
    uint32_t feedback_stride = 0;
};

struct Present {
    std::string name;
    asagiri_vulkan_handle semaphore{};
    asagiri_objects::Identity id{};
    Image image;
    bool acquired = false;
};

struct UploadLevel {
    StagingSlice bytes;
    VkExtent3D extent;
    uint32_t mip, layer;
};

inline constexpr uint32_t kMaxPersistSamples = 8192;
inline constexpr uint32_t kMaxPersistMemoIds = 8192;

// Immutable, 256-byte aligned ranges in Backend::constants_.
inline constexpr VkDeviceSize kConstZeroOffset = 0;
inline constexpr VkDeviceSize kConstVertexOffset = 65536;
inline constexpr VkDeviceSize kConstRsOffset = 65792;
inline constexpr VkDeviceSize kConstSmapOffset = 66048;
inline constexpr VkDeviceSize kConstScaleUnsignedOffset = 66304;
inline constexpr VkDeviceSize kConstScaleSignedOffset = 66560;
inline constexpr VkDeviceSize kConstTotalBytes = 67584;

struct Sample {
    uint64_t persist_stamp = 0;
    uint32_t persist_slot_id = UINT32_MAX;
    uint32_t cache_id = 0;
    asagiri_tex::DecodedTic tic;
    asagiri_tex::SamplerKey sampler;
    VkImageViewType type{};
    VkImageViewType shader_type = VK_IMAGE_VIEW_TYPE_2D;
    bool shadow = false, srgb = false, raw = false;
    uint8_t sampled_kind = 0, fmt_cls = 0, fmt_bytes = 4;
    void classify(bool d24s8);
    std::shared_ptr<std::vector<UploadLevel>> upload;
};

class PreparedSampleCache {
public:
    struct Key {
        uint64_t texture, sampler;
        uint32_t texture_generation, sampler_generation, handle, flags;
        bool storage;
        bool operator==(const Key&) const = default;
    };
    struct Entry {
        Key key{};
        Sample value;
        std::array<uint32_t, 8> tic_words{}, tsc_words{};
        Span tic, tsc, image;
        uint64_t tex_gen = 0, object_notify_gen = 0, validated_serial = 0;
        uint32_t writes = 0, batch_sample_index = UINT32_MAX, persist_slot_id = 0;
        bool valid = false, cross_frame_ok = false;
    };
    Entry& lookup(Key key);
    Entry& at(uint32_t index) { return entries_[index]; }
    uint64_t gen() const noexcept { return generation_; }
    size_t size() const noexcept { return entries_.size(); }
    void clear() noexcept {
        entries_.clear();
        std::fill(slots_.begin(), slots_.end(), 0);
        ++generation_;
    }
private:
    uint64_t generation_ = 1;
    std::vector<Entry> entries_;
    std::vector<uint32_t> slots_; // Dense index + 1. Rehashing never renumbers live samples.
    uint32_t& locate(Key key);
};

struct Descriptor {
    uint64_t storage_gva = 0;
    union {
        VkDescriptorBufferInfo host{};
        VkDescriptorImageInfo image;
    };
    Span device;
    VkFormat texel_format{};
    uint32_t sample_index = UINT32_MAX;
    uint32_t padded_slot = UINT32_MAX, padded_bytes = 0;
};
static_assert(sizeof(Descriptor) <= 64 && std::is_trivially_destructible_v<Descriptor>);

// A producer completes each slice before starting the next one in that arena.
// Reacquire views after growing the vector, including across command lists.
template<class T>
struct Slice {
    uint32_t begin = 0, count = 0;

    bool empty() const { return count == 0; }
    std::span<T> view(std::vector<T>& arena) const { return std::span(arena).subspan(begin, count); }
    T& append(std::vector<T>& arena, uint32_t n = 1) {
        if (arena.size() > UINT32_MAX - n) { throw std::bad_alloc(); }
        if (!count) { begin = uint32_t(arena.size()); }
        const auto index = arena.size();
        arena.resize(index + n);
        count += n;
        return arena[index];
    }
};

inline void split_dynamic_offset(VkDeviceSize raw, VkDeviceSize& base, uint32_t& offset) {
    base = raw & ~VkDeviceSize{UINT32_MAX};
    offset = uint32_t(raw - base);
}

struct Stage {
    Span dyn_cb[asagiri_vk::kMaxDynamicCb]{};
    uint64_t static_dev_mask = 0;
    uint32_t memo_id = 0;
    bool static_dev_overflow = false;
    // A padded dynamic binding stores its slot ID in address with size zero.
    uint8_t dyn_padded_mask = 0;
    bool dynamic(uint8_t d) const {
        return d != UINT8_MAX && (dyn_cb[d].valid() || (dyn_padded_mask & (1u << d)));
    }
    // Batch::shaders owns the bases and their specialized interfaces until reset.
    asagiri_vk::CachedShader* shader = nullptr;
    asagiri_vk::InterfaceKey interface_key;
    Slice<Descriptor> descriptors;
    uint32_t indexed_stage = UINT32_MAX;
};
static_assert(std::is_trivially_destructible_v<Stage> && sizeof(Stage) <= 120);

struct IndexedStageData {
    Slice<Sample> table, shadows;
    StagingSlice texmap, funcs;
};

struct PendingTargetImage {
    asagiri_vulkan_handle image = 0, semaphore = 0;
    uint32_t layout = 0, width = 0, height = 0;
    asagiri_objects::Identity id{};
    asagiri_texture_desc descriptor{};
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    bool has_id = false;
    bool has_descriptor = false;
};

struct NamedTargetEntry {
    std::string name;
    asagiri_vulkan_handle image = 0, semaphore = 0;
    uint32_t layout = 0, width = 0, height = 0;
    bool acquired = false;
    Image owned_image;
    asagiri_objects::Identity id{};
    bool released = false;
    bool external_image = false;
    bool pending_remove = false;
    std::optional<PendingTargetImage> pending_external;
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    asagiri_texture_desc descriptor{};
    bool has_descriptor = false;
};

struct Work {
    BufferOp buffer;
    Slice<UploadLevel> upload;
    Slice<UploadLevel> dst_upload;
    Slice<Stage> stages;
    StagingSlice indices;
    static_assert(asagiri_op::kMaxXfbStreams <= 16 && asagiri_op::kMaxVertexStreams <= 16);
    uint16_t feedback_mask = 0, used_streams = 0;
    bool storage = false, buffer_writer = false, has_unaligned_ssbo = false;
    bool target_resolved = false, is_effect_point = false;
};

// The recorder resets this cursor only after reclaiming the submission slot.
// A growing slot keeps its earlier buffers alive through the batch pins.
class DeviceScratchRing {
    Buffer storage_;
    VkDeviceSize used_ = 0;
public:
    void reset() { used_ = 0; }
    Buffer allocate(BufferCache& cache, BufferPlan& plan, VkDeviceSize bytes, VkDeviceSize alignment,
                    VkDeviceSize& offset, std::string& error);
};

class DescriptorPoolArena;

struct alignas(64) StageMemo {
    // Shader, dynamic mask, draw bases, SSBO revision, CB2, image generation, pools, packed handles and 31 bindings.
    using Key = std::array<uint64_t, 9 + (asagiri_vk::kMaxMemoTex + 1) / 2 + 2 * (15 + 16)>;
    static_assert(9 + (asagiri_vk::kMaxMemoTex + 1) / 2 + 2 * (15 + 16) <= Key{}.size());
    static_assert(Key{}.size() <= UINT8_MAX);
    uint64_t hash = 0, validated_serial = 0, bank1 = 0;
    uint64_t tex_gen = 0, object_notify_gen = 0, samples_gen = 0, static_dev_mask = 0;
    uint32_t key_begin = 0, writes = 0, tex_span_begin = 0, tex_span_count = 0, id = 0;
    uint32_t sample_begin = 0, padded_begin = 0;
    Slice<Descriptor> template_descriptors, batch_descriptors;
    asagiri_vk::InterfaceKey interface_key;
    uint8_t key_words = 0, sample_count = 0, padded_count = 0;
    bool has_host_ubo = false, has_unaligned_ssbo = false, persist_ok = false, static_dev_overflow = false;
};
static_assert(sizeof(StageMemo) <= 128);

struct PrepareCache {
    struct DriverCbCache {
        uint32_t base_v = 0, base_i = 0;
        uint16_t mask[5]{};
        asagiri_vk::HotBufferSlot slots[5][16]{};
        StagingSlice slice;
    } driver_cb;
    struct Cb2Cache {
        uint32_t rev = 0;
        StagingSlice slice;
    } cb2[asagiri_op::kMaxProgramStages];
    bool fb_has_any = false, fb_valid = false, fb_discard = false;
    uint64_t tex_gen = 0, fb_serial = 0;
    asagiri_vk::FramebufferKey fb_key{};
    asagiri_vk::RenderTargets targets{};
    std::array<Image, 9> images{};
    std::array<ImageViewKey, 9> views{};
    bool gfx_valid = false, gfx_depth_ro = false;
    uint64_t gfx_fb_serial = 0, gfx_pipe_rev = 0, gfx_layout_rev = 0;
    uint16_t used_streams = 0;
    uint32_t gfx_vb_mask = 0, gfx_in_mask = 0, gfx_draw_mode = 0;
};

// Snapshot of the inputs to one validated memo entry. A new batch expires
// all snapshots, and a table clear or replacement invalidates the index.
struct LastStageHit {
    static constexpr unsigned kMaxStagePages = 16;
    static constexpr unsigned kMaxCb2Words = asagiri_vk::kMaxMemoTex * 2;
    uint16_t buckets[kMaxStagePages]{};
    uint32_t epochs[kMaxStagePages]{};
    uint16_t cb2_indices[kMaxCb2Words]{};
    uint32_t cb2_values[kMaxCb2Words]{};
    size_t write_count = 0;
    uint32_t large_gen = 0;
    uint8_t bucket_count = 0;
    uint8_t cb2_count = 0;
    uint64_t write_serial = 0;
    uint32_t sequence = 0;
    Span constants{};
    bool device_inputs = false;
    bool overflow = false, cb2_valid = false;

    void track(const BufferPlan& plan, Span span) {
        if (!span.size || overflow) { return; }
        if (!span.valid()) { overflow = true; return; }
        for (auto p = span.address >> 16; p <= (span.address + span.size - 1) >> 16; ++p) {
            const auto bucket = uint16_t(p & 1023);
            if (std::find(buckets, buckets + bucket_count, bucket) != buckets + bucket_count) { continue; }
            if (bucket_count == kMaxStagePages) { overflow = true; return; }
            buckets[bucket_count] = bucket;
            epochs[bucket_count++] = plan.page_write_epoch_[bucket];
        }
    }
    bool unchanged(const BufferPlan& plan) const {
        if (overflow || large_gen != plan.large_write_gen_) { return false; }
        for (unsigned i = 0; i < bucket_count; ++i) {
            if (epochs[i] != plan.page_write_epoch_[buckets[i]]) { return false; }
        }
        return true;
    }

    uint32_t epoch = 0, memo_index = 0, memo_id = 0, key_words = 0;
    uint64_t memo_gen = 0, shader_uid = 0;
    uint64_t bank0_key = 0, ssbo_key = 0, ssbo_bind_rev = 0, tex_gen = 0;
    uint32_t dynamic_mask = 0, cb2_rev = 0, pool_rev = 0, ubo_rev = 0;
    Span regular_inputs[asagiri_vk::kMaxDynamicCb]{};
    Span handle_ubos[asagiri_vk::StageBindingMeta::kMaxMemoTexBanks]{};
    asagiri_vk::HotBufferSlot static_ubos[15]{};
};

// Hints borrow immutable payloads from Batch::objects. Never share an entry
// with another submission, even if its address and generation match.
struct PinCache {
    struct Slot {
        uint64_t address, generation;
        const asagiri_objects::Payload* payload;
        asagiri_object_kind kind;
        uint32_t epoch;
        bool matches(asagiri_objects::Identity id, uint32_t current) const {
            return epoch == current && address == id.address && generation == id.generation && kind == id.kind;
        }
    };
    struct alignas(64) Set { Slot ways[2]; };
    static_assert(sizeof(Set) == 64);
    static constexpr size_t kSets = 1024;
    static size_t index(asagiri_objects::Identity id) {
        // Use the high product bits so aligned object addresses spread
        // across sets even at page-sized strides.
        return ((id.address * 0x2545f4914f6cdd1dull) ^ (id.generation * 0xbf58476d1ce4e5b9ull) ^
                (uint64_t(id.kind) * 0x94d049bb133111ebull)) >> 54;
    }
    std::array<Set, kSets> sets{};
    std::array<uint8_t, kSets> victim{};
    using History = std::array<asagiri_objects::PinDiag::History, 2 * kSets>;
    std::unique_ptr<History> history;
};

struct Batch {
    void reset() noexcept;
    bool w24_cb2 = false, w24_writes = false;
    size_t arena_bytes() const {
        return (objects.view ? sizeof(asagiri_objects::ViewLease) : 0) +
               (wide_pins ? sizeof(PinCache) + (wide_pins->history ? sizeof(PinCache::History) : 0) : 0) +
               (plan.shadow ? sizeof(*plan.shadow) : 0) +
               (decode_diag ? sizeof(*decode_diag) : 0) + (pin_diag ? sizeof(*pin_diag) : 0) +
               indexed_stages.capacity() * sizeof(IndexedStageData) + indexed_samples.capacity() * sizeof(Sample) +
               plan.subpage_digests.capacity() * sizeof(SubpageDigest) +
               plan.deferred_runs.capacity() * sizeof(BufferPlan::DeferredRun) +
               plan.hash_chunks.capacity() * sizeof(BufferPlan::HashChunk) +
               plan.deferred_uploads.capacity() * sizeof(BufferPlan::Upload) +
               work.capacity() * sizeof(Work) + stages.capacity() * sizeof(Stage) +
               descriptors.capacity() * sizeof(Descriptor) + desc_samples.capacity() * sizeof(Sample);
    }
    uint64_t persist_memo_gen = 1, object_notify_gen = 1;
    uint32_t max_persist_memo_id = 0, transient_memo_id = kMaxPersistMemoIds + 1, next_sample_id = 0;
    static constexpr size_t kLastStageHitSlots = 16;
    struct StageHits {
        LastStageHit entries[kLastStageHitSlots];
        LastStageHit& lookup(uint64_t uid) {
            return entries[(uid ^ (uid >> 4)) & (kLastStageHitSlots - 1)];
        }
    } last_stage_hit[2];
    struct PaddedHit {
        Span span;
        uint64_t serial = 0;
        size_t writes = 0;
        uint32_t slot = 0;
        BufferPlan::WriteStamp stamp{};
    };
    std::array<PaddedHit, 16> padded_hit_cache{};
    uint32_t stage_memo_epoch = 1, pin_cache_epoch = 1;
    struct ProgramCacheSlot {
        asagiri_vk::ShaderKey key;
        uint32_t epoch = 0;
        const asagiri_program_desc* desc = nullptr;
        asagiri_vk::CachedShader* shader = nullptr;
    };
    std::array<ProgramCacheSlot, 512> program_cache{};
    ProgramCacheSlot& program_slot(const asagiri_vk::ShaderKey& key) {
        const uint64_t hash = (key.program ^ (key.generation << 32) ^ key.set_ns ^ (uint64_t(key.stage) << 16)) *
                              0x9e3779b185ebca87ull;
        auto& slot = program_cache[hash >> 55];
        if (slot.epoch != stage_memo_epoch || slot.key != key) { slot = {key, stage_memo_epoch}; }
        return slot;
    }
    struct UboPage {
        uint64_t page = 0;
        const uint8_t* host = nullptr;
        uint32_t writes_checked = 0;
        uint32_t epoch = 0;
        bool clean_page = false;
    };
    std::array<UboPage, 256> ubo_page_cache{};
    PrepareCache prep_cache;
    uint64_t pipe_rev = 1, ssbo_bind_rev = 0;
    StagingSlice zero_cb;
    DeviceScratchRing* scratch = nullptr;
    DescriptorPoolArena* arena = nullptr;
    struct SlotStageSetCache* slot_stage_sets = nullptr;
    std::vector<Span> invalidations;
    State initial;
    BufferPlan plan;
    BufferPlan::StagedBinding staged_ubo[asagiri_op::kMaxProgramStages][asagiri_vk::kMaxDynamicCb]{};
    BufferPlan::StagedBinding staged_vb[asagiri_op::kMaxVertexStreams]{};
    struct PinCacheSlot {
        asagiri_objects::Identity id{};
        const asagiri_objects::Payload* payload = nullptr;
        uint32_t epoch = 0;
    };
    static constexpr size_t kPinCacheSlots = asagiri_objects::PinDiag::kSlots;
    std::array<PinCacheSlot, kPinCacheSlots> pin_cache{};
    std::unique_ptr<PinCache> wide_pins;
    std::unique_ptr<asagiri_op::DecodeDiag> decode_diag;
    std::unique_ptr<asagiri_objects::PinDiag> pin_diag;
    asagiri_objects::Snapshot objects;
    asagiri_objects::PinCounts* bypass_pin(asagiri_object_kind kind) {
        return pin_diag ? pin_diag->bypass(kind) : nullptr;
    }
    asagiri_vk::ShaderSnapshot shaders;
    std::vector<Work> work;
    std::vector<Stage> stages;
    std::vector<Descriptor> descriptors;
    std::vector<Sample> desc_samples;
    std::vector<IndexedStageData> indexed_stages;
    std::vector<Sample> indexed_samples;
    std::vector<UploadLevel> upload_levels;
    std::map<std::array<uint32_t,8>,std::shared_ptr<std::vector<UploadLevel>>> uploads;
    uint32_t counter_slices = 0;
    Buffer counters, previous_counters;
    VkDeviceSize previous_offset = 0;
    bool recording_started = false;
    VkDeviceSize counter_cursor = 0;
    std::vector<Image> images;
    std::vector<HostBufferOverride> host_overrides;
    std::vector<asagiri_objects::Identity> failed_target_resolves;
    std::set<TextureImage*> storage_images;
    std::vector<Sampler> samplers;
    std::vector<std::pair<TextureImage*, ImageLayoutTracker>> layout_rollback;
    void pin(const Image& image) {
        if (image->pinned_serial == plan.serial) { return; }
        images.push_back(image);
        image->pinned_serial = plan.serial;
    }
    void pin(const Sampler& sampler) {
        if (sampler->pinned_serial == plan.serial) { return; }
        samplers.push_back(sampler);
        sampler->pinned_serial = plan.serial;
    }
    size_t synthetic_count = 0;
    asagiri_objects::Identity bound_present_id{};
    std::list<Present> present;
    Slice<UploadLevel> display_upload;
    std::vector<uint64_t> rendered, layout_mutated;
    uint64_t prof_decode_ticks = 0, prof_prep_stage_ticks = 0, prof_texture_prepare_ticks = 0;
    uint64_t prof_stage_ubo_ticks = 0, prof_stage_ssbo_ticks = 0;
    void flush_profile_ticks() const;
    uint64_t prof_stage_hit_ticks = 0, prof_stage_handle_ticks = 0, prof_stage_indexed_ticks = 0;
    uint64_t prof_validate_ticks = 0, prof_decode_reallocs = 0;
    uint64_t prof_draws = 0, prof_xfb_draws = 0;
    uint64_t prof_bind_runs = 0, prof_run_binds = 0, prof_bind_state = 0, prof_bind_program = 0, prof_bind_tex = 0, prof_bind_vertex = 0;
    uint64_t prof_tex_run_count = 0, prof_tex_run_ops = 0, prof_tex_run_max = 0;
    uint64_t w24_first_use = 0, w24_uid_collision = 0, w24_serial_mismatch = 0;
    uint64_t w24_cb2_reject = 0, w24_write_reject = 0, w24_other_reject = 0;
    uint64_t w24_cb2_ubo = 0, w24_cb2_handle = 0, w24_cb2_changed = 0;
    uint64_t w24_global_ssbo_rev = 0, w24_device_inputs_ineligible = 0;
    uint64_t w24_ubo_binding_changed = 0, w24_page_stamp_failed = 0;
    uint64_t w24_write_ubo_rev = 0, w24_write_page_overlap = 0, w24_write_ssbo_host_tex = 0;
    uint64_t prof_lsh_miss_uid = 0, prof_lsh_miss_write = 0, prof_lsh_miss_cb2 = 0, prof_lsh_miss_dyn = 0, prof_lsh_miss_other = 0;
    uint64_t prof_prep_ops = 0, prof_prep_expanded = 0;
    uint64_t prof_state_ticks = 0, prof_write_ticks = 0, prof_draw_ticks = 0, prof_stage_buffer_ticks = 0;
    uint64_t prof_set_hit = 0, prof_set_miss = 0;
    uint64_t prof_memo_hit = 0, prof_memo_miss = 0, prof_last_stage_hits = 0;
    uint64_t prof_m_new = 0, prof_m_stale = 0, prof_m_short_bytes = 0;
    uint64_t prof_m_np_host = 0, prof_m_np_slice = 0, prof_m_np_tex = 0;
    uint64_t render_rev = 0;
    // Copy sources and named targets can change layout without defining new contents.
    void mark_layout_mutated(uint64_t address) {
        const auto it = std::lower_bound(layout_mutated.begin(), layout_mutated.end(), address);
        if (it == layout_mutated.end() || *it != address) { layout_mutated.insert(it, address); }
    }
    bool was_layout_mutated(uint64_t address) const {
        return std::binary_search(layout_mutated.begin(), layout_mutated.end(), address);
    }
    void mark_rendered(uint64_t address) {
        const auto it = std::lower_bound(rendered.begin(), rendered.end(), address);
        if (it != rendered.end() && *it == address) { return; }
        rendered.insert(it, address);
        mark_layout_mutated(address);
        ++render_rev;
    }
    bool was_rendered(uint64_t address) const {
        return std::binary_search(rendered.begin(), rendered.end(), address);
    }

    bool resources() const { return work.size() != synthetic_count || !present.empty(); }
    std::string error;
};

// Time one entire state loop per command list to avoid an extra clock pair
// per bind. Each parent sees its children's exclusive ticks exactly once:
// list -> draw -> capture -> buffer, or draw -> stage -> buffer.
class PrepTimer {
    const Batch& batch_;
    uint64_t start_;
    BatchTimer timer_;

    uint64_t nested() const {
        return batch_.prof_draw_ticks + batch_.prof_write_ticks + batch_.prof_validate_ticks +
               batch_.prof_prep_stage_ticks + batch_.plan.prof_buffer_stage_ticks - batch_.prof_stage_buffer_ticks;
    }
public:
    PrepTimer(const Batch& batch, uint64_t& ticks)
        : batch_(batch), start_(batch.plan.profile ? nested() : 0), timer_(batch.plan.profile != nullptr, ticks) {}
    ~PrepTimer() {
        if (batch_.plan.profile) { timer_.finish(nested() - start_); }
    }
};

using asagiri_vk::DescriptorTemplateSlot;

class DescriptorPoolArena {
    struct SetStock {
        std::vector<VkDescriptorSet> sets;
        size_t cursor = 0;
    };
    std::unordered_map<VkDescriptorSetLayout, SetStock> stocks_;
    size_t total_sets_ = 0;
    uint64_t cached_destroy_gen_ = 0;
    void invalidate(uint64_t gen);
    static constexpr size_t kMaxRecycledSets = 4096;
    bool resolve_key(const VulkanLoader&, VkDevice, VkDescriptorSetLayout, std::span<VkWriteDescriptorSet>,
                     VkDescriptorUpdateTemplate, std::span<const DescriptorTemplateSlot>,
                     std::span<const VkDescriptorType>, uint64_t gen, VkDescriptorSet&, std::string&);
    struct Chunk {
        VkDescriptorPool pool{};
        uint32_t sets = 0;
        std::array<uint32_t, 6> remaining{}, capacity{};
    };
    std::vector<Chunk> chunks_;
    size_t active_ = 0;
    bool allocate(const VulkanLoader&, VkDevice, VkDescriptorSetLayout, std::span<VkWriteDescriptorSet>,
                  std::span<const VkDescriptorType>, VkDescriptorSet&, std::string&);
    struct Entry {
        uint64_t hash;
        size_t offset, length;
        VkDescriptorSet set;
    };
    std::vector<Entry> slots_;
    std::vector<uint64_t> arena_, key_;
    size_t used_ = 0;
    void grow();
public:
    bool resolve_template(const VulkanLoader&, VkDevice, VkDescriptorSetLayout, VkDescriptorUpdateTemplate,
                          std::span<const DescriptorTemplateSlot>, std::span<const VkDescriptorType>,
                          uint64_t shader_uid, uint64_t gen, VkDescriptorSet&, std::string&);
    uint64_t updates = 0;
    std::vector<VkBufferView> views;
    bool reset(const VulkanLoader&, VkDevice, uint64_t gen, bool* out_invalidated = nullptr);
    void destroy(const VulkanLoader&, VkDevice);
    bool resolve(const VulkanLoader&, VkDevice, VkDescriptorSetLayout,
                 std::span<VkWriteDescriptorSet>, uint64_t gen, VkDescriptorSet&, std::string&);
};

struct RecordContext {
    struct PendingSsboBounce {
        Span span;
        VkBuffer src_buffer{}, scratch_buffer{};
        VkDeviceSize src_offset = 0, scratch_offset = 0;
        bool writable = false;
    };
    std::vector<PendingSsboBounce> pending_ssbo_bounces;
    struct BounceScope {
        RecordContext& record;
        ~BounceScope() { record.pending_ssbo_bounces.clear(); }
    };

    // Shared by descriptor misses on the recording thread. Never referenced by a recorded command.
    VkDescriptorBufferInfo local_bufs[asagiri_vk::kEntryLimit];
    DescriptorTemplateSlot slots[asagiri_vk::kTemplateSlots];
    VkDescriptorType types[asagiri_vk::kTemplateSlots];
    uint64_t upload_ticks = 0, access_ticks = 0, sets_ticks = 0, pipe_draw_ticks = 0;
    uint64_t targets_ticks = 0, shader_ticks = 0;
    uint64_t miss_first_use = 0, miss_no_id = 0, miss_layout = 0, miss_dyn_backing = 0, miss_other = 0;

    uint64_t dyn_back_range = 0, dyn_back_pad = 0, dyn_back_dev = 0, dyn_back_base = 0;
    uint64_t dyn_back_slab = 0, dyn_back_evict = 0;

    struct TrackedView {
        uint16_t base_mip = 0, mip_count = 0, base_layer = 0, layer_count = 0;
        uint8_t aspect = 0;
        SubresourceState expected;
        bool operator==(const TrackedView&) const = default;
    };
    struct StageSetEntry {
        uint8_t dyn_count = 0, dyn_padded_mask = 0;
        VkDescriptorBufferInfo dyn_info[asagiri_vk::kMaxDynamicCb]{};
        uint32_t dyn_static_off[asagiri_vk::kMaxDynamicCb]{};
        // The owning slot retains sampled images across recordings.
        static constexpr uint8_t kMaxDynImages = 16;
        const TextureImage* dyn_images[kMaxDynImages]{};
        uint64_t dyn_image_revs[kMaxDynImages]{};
        TrackedView dyn_views[kMaxDynImages];
        uint16_t dyn_depth_mask = 0;
        uint8_t dyn_image_count = 0;
        bool dyn_image_overflow = false;
        uint64_t layout_rev = 0, effect_rev = 0, shader_uid = 0, tex_gen = 0;
        const TextureImage* depth = nullptr;
        uint8_t color_count = 0;
        std::array<const TextureImage*, 8> colors{};
        bool depth_ro = false, uses_dynamic_image = false;
        uint64_t scaled_mask = 0, aspect_mask = 0;
        uint32_t aspect_target_w = 0, aspect_target_h = 0;
        VkDescriptorSet set{};
    };
    StageSetEntry pending_way; // Recorder scratch until a cacheable overflow build succeeds.
    struct StageSetBucket {
        StageSetEntry ways[4];
        uint32_t extra_head = UINT32_MAX;
        uint8_t rr = 0, extra_count = 0;
    };
    struct MemoAccessStamp {
        uint64_t check_barrier = 0, check_written_rev = 0, pub_barrier = 0;
    };
    uint64_t image_layout_rev = 1, effect_point_rev = 1, barrier_serial = 1;
    std::vector<StageSetBucket> transient_stage_sets;
    std::vector<MemoAccessStamp> memo_access;
    struct ResolvedSampleEntry {
        uint64_t layout_rev = 0;
        const TextureImage* raw_image = nullptr;
        VkDescriptorImageInfo info{};
        bool is_depth = false, is_fallback = false, valid = false, is_static = false;
        uint64_t image_layout_rev = 0, effect_rev = 0;
        Image image;
        Sampler sampler;
        TrackedView view;
    };
    std::vector<ResolvedSampleEntry> resolved_samples;
    struct Memo {
        bool valid = false, discard = false;
        uint64_t tex_gen = 0;
        asagiri_vk::FramebufferKey key{};
        asagiri_vk::RenderTargets targets{};
        asagiri_vk::TargetDescription description{};
        const asagiri_vk::CachedShader* vs_base = nullptr;
        uint64_t vs_layout_rev = 0;
        uint32_t vs_integer = 0, vs_sign = 0;
        std::array<Image, 9> images{};
        std::array<ImageViewKey, 9> views{};
        struct Variant {
            const asagiri_vk::CachedShader* base = nullptr;
            asagiri_vk::InterfaceKey key{};
            asagiri_vk::ShaderRef shader;
        } variants[5];
        std::array<uint64_t, 5> uids{};
        VkPipelineLayout layout{};
    } memo;

    asagiri_vk::RenderPassController pass;
    asagiri_vk::RecordedStateShadow shadow;
    struct DeferredXfbUpdate { VkBuffer dst; VkDeviceSize offset; uint32_t size, words[4]; };
    struct DeferredXfbCopy {
        VkBuffer src, dst;
        VkDeviceSize src_offset, dst_offset;
        bool need_xfb_barrier;
    };
    std::vector<DeferredXfbUpdate> pending_xfb_updates;
    std::vector<DeferredXfbCopy> pending_xfb_copies;
    std::vector<Span> pending_xfb_spans;
    bool overlaps_any(Span);
    void defer_control(Span);
    void flush_xfb_control(const VulkanLoader&, VkCommandBuffer);
    // The submission-wide filter survives barriers. The exact sets below
    // contain only accesses since the most recent dependency.
    alignas(64) uint64_t write_region_bloom[16]{};
    uint64_t batch_write_min = UINT64_MAX, batch_write_max = 0;
    bool write_region_all = false, write_regions_ready = false;
    void index_batch_writes(const Batch&);
    bool may_overlap_batch_write(const Batch&, Span) const;
    std::vector<Span> written, read;
    // Deferred XFB control words share the write bounds until the next barrier.
    uint64_t written_min = UINT64_MAX, written_max = 0;
    uint64_t read_min = UINT64_MAX, read_max = 0;
    uint64_t state_epoch = 0, written_rev = 1;
    struct ReadSeen {
        uint64_t address, size, barrier, revision;
    };
    ReadSeen read_seen[2048]{};
    VkPipelineStageFlags sources = 0;
    VkAccessFlags writes = 0;
    bool storage_written = false, counters_written = false;

    void barrier(const VulkanLoader&, VkCommandBuffer);
    void before_transfer(const VulkanLoader&, VkCommandBuffer, Span span, bool write);
    void transfer(Span dst, Span src);
    void access(Batch&, Work&, const State&, const asagiri_op::Draw*, const VulkanLoader&, VkCommandBuffer);
};

// One cache per submission slot. Only the recorder changes masks and leases.
struct SlotStageSetCache {
    uint32_t slot_bit = 0;
    uint64_t destroy_gen = 0, tex_gen = 0, memo_gen = 0;
    bool pending_reset = false;
    // Only persistent IDs with many rotating backing regions grow beyond four ways.
    static constexpr uint8_t kMaxExtraWaysPerBucket = 28;
    struct ExtraStageSetEntry {
        RecordContext::StageSetEntry entry;
        uint32_t next = UINT32_MAX;
    };
    std::vector<ExtraStageSetEntry> extra_ways;
    std::vector<RecordContext::StageSetBucket> buckets;
    std::vector<Image> pinned_images;
    std::vector<Sampler> pinned_samplers;

    void pin(const Image& image, const Sampler& sampler) {
        if (!(image->pinned_slot_mask & slot_bit)) {
            pinned_images.push_back(image);
            image->pinned_slot_mask |= slot_bit;
        }
        if (!(sampler->pinned_slot_mask & slot_bit)) {
            pinned_samplers.push_back(sampler);
            sampler->pinned_slot_mask |= slot_bit;
        }
    }
    void clear_lookup(uint64_t dgen, uint64_t tgen);
    void reset(uint64_t dgen, uint64_t tgen, uint64_t mgen);
};

class Backend {
    friend struct PrepareTest;
    friend struct LibScaleTest;
    friend struct Wave24Cb2Test;
    friend struct Wave13Test;
    friend struct Wave14Test;
    friend struct Wave15Test;
    // Like memory_, this outlives all device resources, including slot and readback leases.
    std::atomic<uint64_t> resource_destroy_gen_{1};
    DeviceMemoryAllocator memory_;
    // Engine sampler anisotropy override from asagiri_create_info. 0 or 1 means no override.
    // Set once in Backend::init and immutable for the instance lifetime.
    uint32_t max_anisotropy_ = 0;
    // Engine render scale from asagiri_create_info. Invalid input is normalized to 1.0f.
    // Set once in Backend::init and immutable for the instance lifetime.
    float render_scale_ = 1.0f;
public:
    ~Backend();
    uint64_t resource_destroy_gen() const { return resource_destroy_gen_.load(std::memory_order_acquire); }
    void init(VkDevice device, const VulkanLoader& vk, const asagiri_create_info& info, asagiri_objects::Cache& cache);
    void invalidate(Span span);
    void drain_invalidations(Batch& batch);
    void apply_invalidations(const Batch& batch);
    void commit_textures() noexcept { submit_tex_init_.finish(true); pending_invalid_.clear(); }
    void begin_prepare(Batch& batch) noexcept;
    void rollback_textures(Profile* profile = nullptr) noexcept;
    bool validate_present(Batch& batch, asagiri_objects::Identity id, std::string& error);
    void notify(const asagiri_object_event& event) {
        if (event.kind == ASAGIRI_OBJECT_TEXTURE || event.kind == ASAGIRI_OBJECT_POOL) {
            object_notify_gen_.fetch_add(1, std::memory_order_release);
        }
        shaders_.notify(event);
    }
    void remove_target_texture(asagiri_objects::Identity id);
    QueueState queue;
    StagingRing staging;
    BufferCache buffers;
    uint64_t serial = 0;

    // Returns the first rejected op in this list, or nullptr on success.
    const asagiri_op::CompactOp* prepare_stream(Batch&, QueueState&, asagiri_op::DecodedStream&,
                                                asagiri_op::DecodedListRange, std::string&);
    bool prepare(Batch& batch, QueueState& candidate, asagiri_op::CompactOp& compact,
                 const asagiri_op::DecodedStream& stream, std::string& error);
    bool begin(Batch& batch, VkCommandBuffer cb, std::string& error);
    bool record(Batch& batch, VkCommandBuffer cb, State& state, const asagiri_op::DecodedStream& stream,
                asagiri_op::DecodedListRange list, std::string& error);
    // Default Target serves the present upload call; other callers pass an explicit mode.
    bool prepare_upload(Batch& batch, asagiri_objects::Identity id, Slice<UploadLevel>& out, std::string& error,
                        ScaleMode mode = ScaleMode::Target);
    bool upload_image(Batch& batch, VkCommandBuffer cb, const Image& image, std::span<const UploadLevel> upload,
                      std::string& error);
    bool display(Batch& batch, VkCommandBuffer cb, std::string& error);
    bool init_feedback(Batch&, VkCommandBuffer, std::string&);
    bool preserve_feedback(Batch&, VkCommandBuffer, std::string&);
    void finish(Batch& batch, bool submitted);
    void publish(Batch& batch);
    asagiri_result acquire(asagiri_target& target, const char*& reason);
    asagiri_result release(const asagiri_target& target, const char*& reason);
    asagiri_vulkan_handle register_target(NamedTargetEntry target);
    asagiri_vulkan_handle target_image(std::string_view name);
    bool record_target_layout(Batch& batch, VkCommandBuffer cb, std::string_view name, uint32_t layout);
    void apply_target_layout(std::string_view name, uint32_t layout);
    void warn_acquired();
    void import_target_layouts();
    void refresh_targets(Batch& batch);

private:
    VkDevice device_{};
    const VulkanLoader* vk_ = nullptr;
    asagiri_callbacks callbacks_{};
    void* user_ = nullptr;
    asagiri_objects::Cache* objects_ = nullptr;
    std::mutex invalid_mutex_;
    std::vector<Span> invalid_;
    TextureCache textures_;
    TextureInitTracker submit_tex_init_{&memory_};
    std::vector<Span> pending_invalid_;
    bool validate_transfer(Batch& batch, const Op& op, std::string& error);
    bool prepare_bind_texture(Batch&, QueueState&, const asagiri_op::BindTexture&, std::string&);
    bool validate_storage(Descriptor& dst, const Sample& sample, uint32_t flags, std::string& error);
    bool record_targets(Batch&, const State&, bool discard, std::string&);
    bool attachments(Batch& batch, const State& state, bool discard, bool preparing,
                     asagiri_vk::RenderTargets& targets, std::array<Image, 9>& images,
                     std::array<ImageViewKey, 9>& views, std::string& error);
    bool prepare_expanded(Batch&, QueueState&, asagiri_op::CompactOp&, const asagiri_op::DecodedStream&, std::string&);
    bool record_expanded(Batch&, VkCommandBuffer, State&, const asagiri_op::CompactOp&,
                         const asagiri_op::DecodedStream&, std::string&);
    bool prepare_draw(Batch&, QueueState&, Work&, const asagiri_op::Draw&, std::string&);
    bool prepare_targets(Batch&, const QueueState&, bool discard, std::string&);
    bool validate_render(Batch&, Work&, const State&, const asagiri_vk::GraphicsOp&,
                         uint32_t mask, std::string& error, bool framebuffer_checked = false);
    bool validate_render(Batch& batch, Work& work, const State& state, const Op& op,
                         uint32_t mask, std::string& error) {
        return validate_render(batch, work, state, asagiri_vk::GraphicsOp{op}, mask, error);
    }
    asagiri_vk::ShaderCache shaders_;
    asagiri_vk::ShaderRef scale_shader_;
    Buffer feedback_counters_, carry_counters_;
    VkDeviceSize counter_offset_ = 0;
    RecordContext record_;
    std::vector<VkWriteDescriptorSet> writes_;
    std::vector<VkBufferView> texels_;
    std::vector<VkDescriptorImageInfo> colors_, shadows_;
    // Only the submit thread touches these arenas. Published batches own all their values.
    struct MemoArena {
        std::vector<uint64_t> keys;
        std::vector<Span> spans;
        void clear() noexcept { keys.clear(); spans.clear(); }
    } persist_keys_, transient_keys_;
    struct SampleRef {
        uint32_t descriptor;
        uint64_t stamp; // A pool edit can replace a value without changing its dense index.
    };
    PreparedSampleCache persist_samples_;
    std::vector<StageMemo> persist_stage_memo_[2];
    uint8_t stage_memo_rr_[2][1024]{};
    std::vector<Descriptor> persist_memo_descs_;
    std::vector<SampleRef> persist_memo_sample_refs_;
    struct PaddedRef {
        uint32_t descriptor, slot_id, epoch;
        Span span;
    };
    std::vector<PaddedRef> persist_memo_padded_refs_;
    uint64_t persist_memo_gen_ = 1, next_sample_stamp_ = 0;
    uint32_t next_persist_memo_id_ = 0;
    std::atomic<uint64_t> object_notify_gen_{1};
    void clear_memo(Profile*) noexcept;
    bool validate_persist_sample(Batch&, const State&, uint32_t slot_id, uint32_t& index, std::string& error);

    // Submit thread only. Once published, a slot is never rewritten or recycled.
    struct DriverCbPool {
        static constexpr uint16_t kMaxSlots = 256;
        static constexpr VkDeviceSize kSlotBytes = 2048;
        VkBuffer buffer{};
        VkDeviceMemory memory{};
        uint8_t* mapped = nullptr;
        uint16_t used_slots = 0;
        uint16_t lookup[2 * kMaxSlots]{}; // slot + 1, zero is empty
        uint64_t keys[kMaxSlots]{};
    } driver_cb_pool_;
    bool driver_uniform(uint32_t base_v, uint32_t base_i, uint32_t bytes, VkDescriptorBufferInfo&, std::string&);
    bool map_constants(VkDeviceSize, VkBufferUsageFlags, VkBuffer&, VkDeviceMemory&, uint8_t*&, std::string&);
    bool flush_constants(VkDeviceMemory) const;
    std::atomic<VkBuffer> constants_{VK_NULL_HANDLE};
    std::mutex constants_mutex_;
    VkBuffer constants_buffer() const noexcept { return constants_.load(std::memory_order_acquire); }
    bool ensure_constants(std::string& error) { return init_constants(error); }
    VkDeviceMemory constants_memory_{};
    bool init_constants(std::string& error);
    bool hoist_uploads(Batch&, VkCommandBuffer, std::string&);
    bool upload_levels(Batch&, VkCommandBuffer, const Image&, std::span<const UploadLevel>, uint32_t,
                       std::string&);
    asagiri_vk::GraphicsPipelineCache pipelines_;
    void bind_target(Batch& batch, const asagiri_op::BindTargetName& op);
    void fire_effect_point(Batch& batch, VkCommandBuffer cb, const asagiri_op::EffectPoint& op);
    std::mutex target_mutex_;
    std::vector<NamedTargetEntry> target_table_;
    // Recorder-only snapshot, independent of registry changes during the callback.
    using EffectName = std::array<char, asagiri_op::kMaxSyntheticNameBytes + 1>;
    std::vector<EffectName> effect_names_;
    std::vector<asagiri_target> effect_targets_;
    NamedTargetEntry* find_target(std::string_view name);
    std::mutex present_mutex_;
    std::list<Present> presents_;
    std::array<Image, 4> free_present_{};
    void recycle_present(Image& image);

    const asagiri_objects::Payload* pin_wide(Batch&, asagiri_objects::Identity, std::string&);
    const asagiri_objects::Payload* pin_payload(Batch&, asagiri_objects::Identity, std::string&);
    bool capture_op(Batch&, const Op&, std::string&);
    const uint8_t* handle_slice(Batch&, uint64_t addr, uint64_t len) const;
    bool capture_program(Batch&, const asagiri_op::ProgramBinding&, std::string&);
    bool prepare_feedback(Batch&, QueueState&, Work&, const asagiri_op::TransformFeedback&, std::string&);
    bool prepare_capture(Batch&, Work&, const State&, std::string&);
    bool record_feedback(Batch&, VkCommandBuffer, const Work&, const asagiri_op::TransformFeedback&, std::string&);
    bool capture_draw(VkCommandBuffer, State&, const asagiri_op::Draw&, uint32_t mask, std::string&);
    bool scale_vertex(Batch& batch, VkCommandBuffer cb, asagiri_vk::VertexScale scale, VkDeviceSize size,
                      VkBuffer& vertex, VkDeviceSize& offset, std::string& error);
    bool prepare_stage(Batch& batch, Work& work, const State& state, uint32_t stage, const asagiri_op::Draw* draw,
                       std::string& error);
    // Only the submitter builds indexed texture tables. Each completed stage
    // has its own staging slice before this scratch is reused.
    struct IndexedScratch {
        static constexpr uint32_t kTableSize = 256, kMaxTables = 10;
        struct Slot { uint64_t key; uint32_t id; };
        std::array<Slot, 2 * kTableSize> slots;
        std::array<uint32_t, kTableSize * kMaxTables> map;
    };
    std::unique_ptr<IndexedScratch> indexed_scratch_;
    bool prepare_indexed(Batch&, Stage&, const State&, const std::function<uint32_t(uint32_t, uint64_t)>& word,
                         std::string& error);
    bool bind_indexed(Batch&, Stage&, VkCommandBuffer, const Image& depth, bool& read_only,
                      std::span<const Image> attachments, uint8_t& color_general_mask,
                      std::vector<VkDescriptorImageInfo>& colors, std::vector<VkDescriptorImageInfo>& shadows,
                      std::string& error);
    bool prepare_texel(Batch&, Descriptor&, const asagiri_tex::DecodedTic&, uint32_t flags, std::string& error);
    bool bind_texel(Batch&, Descriptor&, VkCommandBuffer, VkBufferView& out, std::string& error);
    bool bind_storage(Batch&, Descriptor&, uint32_t flags, VkCommandBuffer, std::string& error);
    bool prepare_texture(Batch& batch, const State& state, Sample& sample, uint32_t handle, uint32_t flags,
                         std::string& error);
    bool prepare_texture_index(Batch& batch, const State& state, uint32_t& out_index, uint32_t handle,
                               uint32_t flags, std::string& error, bool storage = false,
                               std::vector<Span>* out_spans = nullptr);
    struct StageSetBuild;
    bool build_stage_set(Batch&, Stage&, VkCommandBuffer, const Image& depth, std::span<const Image> attachments,
                         RecordContext::StageSetBucket*, StageSetBuild&, std::string&);
    static bool validate_ssbo_aliases(Batch&, Work&, std::string&);
    bool bounce_ssbos(Batch&, Work&, VkCommandBuffer, bool compute, std::string&);
    void flush_ssbo_writebacks(VkCommandBuffer, bool compute);
    bool bind_sets(Batch& batch, Work& work, VkCommandBuffer cb, VkPipelineLayout layout, bool compute,
                   const Image& depth, bool& read_only, std::span<const Image> attachments,
                   uint8_t& color_general_mask, std::string& error, uint64_t* scaled_mask = nullptr,
                   uint64_t* aspect_mask = nullptr);
    bool sampled(Batch& batch, VkCommandBuffer cb, Sample& sample, const Image& depth, bool& read_only,
                 std::span<const Image> attachments, uint8_t& color_general_mask,
                 VkDescriptorImageInfo& out, std::string& error, Image* out_image = nullptr,
                 Sampler* out_sampler = nullptr, RecordContext::TrackedView* out_view = nullptr);
    bool render_dispatch(Batch&, Work&, VkCommandBuffer, State&, const asagiri_op::Dispatch&, std::string&);
    bool render(Batch& batch, Work& work, VkCommandBuffer cb, State& state, const asagiri_vk::GraphicsOp& op,
                std::string& error);
    bool transfer(Batch& batch, Work& work, VkCommandBuffer cb, const Op& op, std::string& error);
    Image texture(Batch& batch, asagiri_objects::Identity id, std::string& error,
                  ScaleMode mode = ScaleMode::Unscaled);
    static SubresourceState sampled_state(VkImageLayout layout) {
        SubresourceState next{layout, VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT};
        if (layout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL) {
            next.stage |= VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
            next.access |= VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
        }
        return next;
    }
    bool move(Batch& batch, VkCommandBuffer cb, const Image& image, const ImageViewKey& view,
              VkImageLayout layout, std::string& error);
};

} // namespace asagiri_res
