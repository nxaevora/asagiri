// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#pragma once

#include "buffer_ops.h"
#include "graphics_pipeline.h"
#include "texture_cache.h"

#include <algorithm>
#include <condition_variable>
#include <exception>
#include <functional>
#include <list>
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

struct Sample {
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
        uint64_t tex_gen = 0;
        uint32_t epoch = 0, sample_index = UINT32_MAX;
        Span tic, tsc, image;
        uint32_t writes = 0;
        bool valid = false;
    };
    Entry& lookup(Key key);
    uint32_t epoch() const noexcept { return epoch_; }
    uint32_t max_id() const noexcept { return next_id_; }
    uint32_t issue_id() noexcept { return next_id_ == UINT32_MAX ? 0 : ++next_id_; }
    void clear() noexcept {
        used_ = next_id_ = 0;
        if (!++epoch_) {
            for (auto& slot : slots_) { slot.epoch = 0; }
            epoch_ = 1;
        }
    }
private:
    uint32_t next_id_ = 0, epoch_ = 1;
    std::vector<Entry> slots_;
    size_t used_ = 0;
    Entry& locate(Key key);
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
};
static_assert(sizeof(Descriptor) <= 56 && std::is_trivially_destructible_v<Descriptor>);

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
    uint32_t memo_id = 0;
    // Batch::shaders owns the bases and their specialized interfaces until reset.
    asagiri_vk::CachedShader* shader = nullptr;
    asagiri_vk::InterfaceKey interface_key;
    Slice<Descriptor> descriptors;
    uint32_t indexed_stage = UINT32_MAX;
};
static_assert(std::is_trivially_destructible_v<Stage> && sizeof(Stage) <= 112);

struct IndexedStageData {
    Slice<Sample> table, shadows;
    StagingSlice texmap, funcs;
};

struct NamedTargetEntry {
    std::string name;
    asagiri_vulkan_handle image = 0, semaphore = 0;
    uint32_t layout = 0, width = 0, height = 0;
    bool acquired = false;
    Image owned_image;
    asagiri_objects::Identity id{};
    bool released = false;
};

struct Work {
    BufferOp buffer;
    Slice<UploadLevel> upload;
    Slice<UploadLevel> dst_upload;
    Slice<Stage> stages;
    StagingSlice indices;
    static_assert(asagiri_op::kMaxXfbStreams <= 16 && asagiri_op::kMaxVertexStreams <= 16);
    uint16_t feedback_mask = 0, used_streams = 0;
    bool storage = false, buffer_writer = false;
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
    uint64_t hash = 0;
    uint32_t epoch = 0, key_begin = 0, writes = 0;
    uint32_t tex_span_begin = 0, tex_span_count = 0;
    uint32_t id = 0;
    Slice<Descriptor> descriptors;
    asagiri_vk::InterfaceKey interface_key;
    uint8_t key_words = 0;
    bool has_host_ubo = false;
};
static_assert(sizeof(StageMemo) <= 64);

bool same_framebuffer(const asagiri_vk::FramebufferKey&, const asagiri_vk::FramebufferKey&);

struct PrepareCache {
    struct DriverCbCache {
        uint32_t base_v = 0, base_i = 0;
        uint16_t mask[5]{};
        asagiri_vk::HotBufferSlot slots[5][16]{};
        StagingSlice slice;
    } driver_cb;
    uint32_t next_memo_id = 0;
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

struct Batch {
    void reset() noexcept;
    size_t arena_bytes() const {
        return indexed_stages.capacity() * sizeof(IndexedStageData) + indexed_samples.capacity() * sizeof(Sample) +
               plan.deferred_runs.capacity() * sizeof(BufferPlan::DeferredRun) +
               plan.hash_chunks.capacity() * sizeof(BufferPlan::HashChunk) +
               plan.deferred_uploads.capacity() * sizeof(BufferPlan::Upload) +
               (stage_memo[0].capacity() + stage_memo[1].capacity()) * sizeof(StageMemo) +
               stage_memo_keys.capacity() * sizeof(uint64_t) +
               memo_tex_spans.capacity() * sizeof(Span) + work.capacity() * sizeof(Work) + stages.capacity() * sizeof(Stage) +
               descriptors.capacity() * sizeof(Descriptor) + desc_samples.capacity() * sizeof(Sample);
    }
    // Allocate each table on first use and keep it outside the per-batch reset.
    std::vector<StageMemo> stage_memo[2];
    std::vector<uint64_t> stage_memo_keys;
    uint8_t stage_memo_rr[2][1024]{};
    uint32_t stage_memo_epoch = 1;
    // These caches share the stage memo epoch. Their pointers expire at batch reset.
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
    std::vector<Span> memo_tex_spans;
    PrepareCache prep_cache;
    uint64_t pipe_rev = 1, ssbo_bind_rev = 0;
    StagingSlice zero_cb;
    DeviceScratchRing* scratch = nullptr;
    DescriptorPoolArena* arena = nullptr;
    std::vector<Span> invalidations;
    State initial;
    BufferPlan plan;
    struct PinCacheSlot {
        asagiri_objects::Identity id{};
        const asagiri_objects::Payload* payload = nullptr;
        uint32_t epoch = 0;
    };
    static constexpr size_t kPinCacheSlots = 256;
    std::array<PinCacheSlot, kPinCacheSlots> pin_cache{};
    uint32_t pin_cache_epoch = 1;
    asagiri_objects::Snapshot objects;
    asagiri_vk::ShaderSnapshot shaders;
    std::vector<Work> work;
    std::vector<Stage> stages;
    std::vector<Descriptor> descriptors;
    std::vector<Sample> desc_samples;
    PreparedSampleCache samples;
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
    uint64_t prof_set_hit = 0, prof_set_miss = 0;
    uint64_t prof_memo_hit = 0, prof_memo_miss = 0;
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
    bool reset(const VulkanLoader&, VkDevice, uint64_t gen);
    void destroy(const VulkanLoader&, VkDevice);
    bool resolve(const VulkanLoader&, VkDevice, VkDescriptorSetLayout,
                 std::span<VkWriteDescriptorSet>, uint64_t gen, VkDescriptorSet&, std::string&);
};

struct RecordContext {
    // Shared by descriptor misses on the recording thread. Never referenced by a recorded command.
    VkDescriptorBufferInfo local_bufs[asagiri_vk::kEntryLimit];
    DescriptorTemplateSlot slots[asagiri_vk::kTemplateSlots];
    VkDescriptorType types[asagiri_vk::kTemplateSlots];
    uint64_t upload_ticks = 0, access_ticks = 0, sets_ticks = 0, pipe_draw_ticks = 0;
    uint64_t miss_first_use = 0, miss_no_id = 0, miss_layout = 0, miss_dyn_backing = 0, miss_other = 0;

    struct StageSetEntry {
        uint8_t dyn_count = 0;
        VkDescriptorBufferInfo dyn_info[asagiri_vk::kMaxDynamicCb]{};
        uint32_t dyn_static_off[asagiri_vk::kMaxDynamicCb]{};
        // Non-owning image keys are pinned in batch.images until recording completes.
        static constexpr uint8_t kMaxDynImages = 8;
        const TextureImage* dyn_images[kMaxDynImages]{};
        uint64_t dyn_image_revs[kMaxDynImages]{};
        uint8_t dyn_image_count = 0, dyn_depth_mask = 0;
        bool dyn_image_overflow = false;
        uint64_t layout_rev = 0, effect_rev = 0, shader_uid = 0;
        const TextureImage* depth = nullptr;
        uint8_t color_count = 0;
        std::array<const TextureImage*, 8> colors{};
        bool depth_ro = false, uses_dynamic_image = false;
        VkDescriptorSet set{};
    };
    struct StageSetBucket {
        StageSetEntry ways[2];
        uint8_t rr = 0;
        uint64_t access_barrier = 0;
    };
    uint64_t image_layout_rev = 1, effect_point_rev = 1, barrier_serial = 1;
    std::vector<StageSetBucket> stage_sets;
    struct ResolvedSampleEntry {
        uint64_t layout_rev = 0;
        const TextureImage* raw_image = nullptr;
        VkDescriptorImageInfo info{};
        bool is_depth = false, is_fallback = false, valid = false, is_static = false;
        uint64_t image_layout_rev = 0, effect_rev = 0;
    };
    std::vector<ResolvedSampleEntry> resolved_samples;
    struct Memo {
        bool valid = false, discard = false;
        uint64_t tex_gen = 0;
        asagiri_vk::FramebufferKey key{};
        asagiri_vk::RenderTargets targets{};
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
    std::vector<Span> written, read;
    uint64_t state_epoch = 0, written_rev = 1;
    struct ReadSeen {
        uint64_t address, size, barrier, revision;
    };
    ReadSeen read_seen[512]{};
    VkPipelineStageFlags sources = 0;
    VkAccessFlags writes = 0;
    bool storage_written = false, counters_written = false;

    void barrier(const VulkanLoader&, VkCommandBuffer);
    void before_transfer(const VulkanLoader&, VkCommandBuffer, Span span, bool write);
    void transfer(Span dst, Span src);
    void access(Batch&, Work&, const State&, const asagiri_op::Draw*, const VulkanLoader&, VkCommandBuffer);
};

class Backend {
    friend struct PrepareTest;
    // Like memory_, this outlives all device resources, including slot and readback leases.
    std::atomic<uint64_t> resource_destroy_gen_{1};
    DeviceMemoryAllocator memory_;
public:
    ~Backend();
    uint64_t resource_destroy_gen() const { return resource_destroy_gen_.load(std::memory_order_acquire); }
    void init(VkDevice device, const VulkanLoader& vk, const asagiri_create_info& info, asagiri_objects::Cache& cache);
    void invalidate(Span span);
    void drain_invalidations(Batch& batch);
    void apply_invalidations(const Batch& batch);
    void commit_textures() noexcept { submit_tex_init_.finish(true); pending_invalid_.clear(); }
    void rollback_textures() noexcept { submit_tex_init_.finish(false); }
    bool validate_present(Batch& batch, asagiri_objects::Identity id, std::string& error);
    void notify(const asagiri_object_event& event) { shaders_.notify(event); }
    QueueState queue;
    StagingRing staging;
    BufferCache buffers;
    uint64_t serial = 0;

    bool prepare(Batch& batch, QueueState& candidate, asagiri_op::CompactOp& compact,
                 const asagiri_op::DecodedStream& stream, std::string& error);
    bool begin(Batch& batch, VkCommandBuffer cb, std::string& error);
    bool record(Batch& batch, VkCommandBuffer cb, State& state, const asagiri_op::DecodedStream& stream,
                asagiri_op::DecodedListRange list, std::string& error);
    bool prepare_upload(Batch& batch, asagiri_objects::Identity id, Slice<UploadLevel>& out, std::string& error);
    bool upload_image(Batch& batch, VkCommandBuffer cb, const Image& image, std::span<const UploadLevel> upload,
                      std::string& error);
    bool display(Batch& batch, VkCommandBuffer cb, std::string& error);
    bool init_feedback(Batch&, VkCommandBuffer, std::string&);
    bool preserve_feedback(Batch&, VkCommandBuffer, std::string&);
    void finish(Batch& batch, bool submitted);
    void publish(Batch& batch);
    asagiri_result acquire(asagiri_target& target, const char*& reason);
    asagiri_result release(const asagiri_target& target, const char*& reason);
    void register_target(NamedTargetEntry target);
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
    VkBuffer constants_{};
    VkDeviceMemory constants_memory_{};
    bool init_constants(std::string& error);
    bool hoist_uploads(Batch&, VkCommandBuffer, std::string&);
    asagiri_vk::GraphicsPipelineCache pipelines_;
    void bind_target(Batch& batch, const asagiri_op::BindTargetName& op);
    void fire_effect_point(Batch& batch, VkCommandBuffer cb, const asagiri_op::EffectPoint& op);
    std::mutex target_mutex_;
    std::vector<NamedTargetEntry> target_table_;
    NamedTargetEntry* find_target(std::string_view name);
    std::mutex present_mutex_;
    std::list<Present> presents_;
    std::array<Image, 4> free_present_{};
    void recycle_present(Image& image);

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
    bool bind_sets(Batch& batch, Work& work, VkCommandBuffer cb, VkPipelineLayout layout, bool compute,
                   const Image& depth, bool& read_only, std::span<const Image> attachments,
                   uint8_t& color_general_mask, std::string& error);
    bool sampled(Batch& batch, VkCommandBuffer cb, Sample& sample, const Image& depth, bool& read_only,
                 std::span<const Image> attachments, uint8_t& color_general_mask,
                 VkDescriptorImageInfo& out, std::string& error, const TextureImage** out_dynamic = nullptr);
    bool render_dispatch(Batch&, Work&, VkCommandBuffer, State&, const asagiri_op::Dispatch&, std::string&);
    bool render(Batch& batch, Work& work, VkCommandBuffer cb, State& state, const asagiri_vk::GraphicsOp& op,
                std::string& error);
    bool transfer(Batch& batch, Work& work, VkCommandBuffer cb, const Op& op, std::string& error);
    Image texture(Batch& batch, asagiri_objects::Identity id, std::string& error);
    bool move(Batch& batch, VkCommandBuffer cb, const Image& image, const ImageViewKey& view,
              VkImageLayout layout, std::string& error);
};

} // namespace asagiri_res
