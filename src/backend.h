// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#pragma once

#include "buffer_ops.h"
#include "graphics_pipeline.h"
#include "texture_cache.h"

#include <condition_variable>
#include <functional>
#include <list>
#include <set>

namespace asagiri_res {

using Image = std::shared_ptr<TextureImage>;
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
    asagiri_tex::DecodedTic tic;
    asagiri_tex::SamplerKey sampler;
    VkImageViewType type{};
    bool shadow = false, srgb = false, raw = false;
    std::shared_ptr<std::vector<UploadLevel>> upload;
};

struct Descriptor {
    VkDescriptorBufferInfo host{};
    Span device;
    VkFormat texel_format{};
    VkDescriptorImageInfo image{};
    Sample sample;
};

struct Stage {
    asagiri_vk::ShaderRef shader;
    asagiri_vk::InterfaceKey interface_key;
    std::vector<Descriptor> descriptors;
    std::vector<Sample> table, shadows;
    StagingSlice texmap, funcs;
};

struct Work {
    BufferOp buffer;
    std::vector<UploadLevel> upload;
    std::vector<UploadLevel> dst_upload;
    std::vector<Stage> stages;
    StagingSlice indices;
    uint32_t feedback_mask = 0;
};

struct Batch {
    ~Batch();
    VkDevice device{};
    const VulkanLoader* vk = nullptr;
    VkDescriptorPool pool{};
    std::map<VkDescriptorType, uint32_t> counts;
    uint32_t sets = 0;

    State initial;
    BufferPlan plan;
    asagiri_objects::Snapshot objects;
    asagiri_vk::ShaderSnapshot shaders;
    std::map<const Op*, Work> work;
    std::map<std::array<uint32_t,8>,std::shared_ptr<std::vector<UploadLevel>>> uploads;
    StagingSlice zero, rs, smap;
    StagingSlice scale_modes[2];
    std::vector<Image> images;
    std::set<TextureImage*> storage_images;
    std::vector<VkBufferView> texel_views;
    std::vector<Sampler> samplers;
    std::map<TextureImage*, ImageLayoutTracker> layouts;
    std::list<Present> present;
    std::vector<UploadLevel> display_upload;
    std::set<uint64_t> rendered;

    bool resources() const { return !work.empty() || !present.empty(); }
    std::mutex mutex;
    std::condition_variable cv;
    bool recorded = false;
    std::string error;
};

class Backend {
    DeviceMemoryAllocator memory_;
public:
    ~Backend();
    void init(VkDevice device, const VulkanLoader& vk, const asagiri_create_info& info, asagiri_objects::Cache& cache);
    void invalidate(Span span);
    void drain_invalidations();
    void notify(const asagiri_object_event& event) { shaders_.notify(event); }
    QueueState queue;
    StagingRing staging;
    BufferCache buffers;
    uint64_t serial = 0;

    bool prepare(Batch& batch, QueueState& candidate, const Op& op, std::string& error);
    bool begin(Batch& batch, VkCommandBuffer cb, std::string& error);
    bool record(Batch& batch, VkCommandBuffer cb, State& state, const std::vector<Op>& ops, std::string& error);
    bool prepare_upload(Batch& batch, asagiri_objects::Identity id, std::vector<UploadLevel>& out, std::string& error);
    bool upload_image(Batch& batch, VkCommandBuffer cb, const Image& image, const std::vector<UploadLevel>& upload,
                      std::string& error);
    bool display(Batch& batch, VkCommandBuffer cb, std::string& error);
    void finish(Batch& batch, bool submitted);
    void publish(Batch& batch);
    bool acquire(asagiri_target& target);
    bool release(const asagiri_target& target);

private:
    VkDevice device_{};
    const VulkanLoader* vk_ = nullptr;
    asagiri_callbacks callbacks_{};
    void* user_ = nullptr;
    asagiri_objects::Cache* objects_ = nullptr;
    std::mutex invalid_mutex_;
    std::vector<Span> invalid_;
    TextureCache textures_;
    asagiri_vk::ShaderCache shaders_;
    asagiri_vk::ShaderRef scale_shader_;
    Buffer feedback_counters_;
    asagiri_vk::GraphicsPipelineCache pipelines_;
    std::mutex present_mutex_;
    std::list<Present> presents_;

    bool pin(Batch& batch, asagiri_objects::Identity id, std::string& error);
    static uint32_t feedback_stride(const asagiri_op::BindProgram&);
    bool prepare_feedback(Batch&, QueueState&, Work&, const asagiri_op::TransformFeedback&, std::string&);
    bool prepare_capture(Batch&, Work&, const State&, std::string&);
    bool record_feedback(Batch&, VkCommandBuffer, const Work&, const asagiri_op::TransformFeedback&, std::string&);
    bool capture_draw(VkCommandBuffer, State&, const Op&, uint32_t mask, std::string&);
    void feedback_barrier(VkCommandBuffer);
    bool prepare_vertex(Batch& batch, const asagiri_vk::VertexLayoutKey& layout, uint32_t mask,
                        const asagiri_vk::BufferBinding& binding, std::string& error);
    bool scale_vertex(Batch& batch, VkCommandBuffer cb, asagiri_vk::VertexScale scale, VkDeviceSize size,
                      VkBuffer& vertex, VkDeviceSize& offset, std::string& error);
    bool prepare_stage(Batch& batch, Work& work, const State& state, uint32_t stage, const asagiri_op::Draw* draw,
                       std::string& error);
    bool prepare_indexed(Batch&, Stage&, const State&, const std::function<uint32_t(uint32_t, uint64_t)>& word,
                         std::string& error);
    bool bind_indexed(Batch&, Stage&, VkCommandBuffer, const Image& depth, bool& read_only,
                      std::vector<VkDescriptorImageInfo>& colors, std::vector<VkDescriptorImageInfo>& shadows,
                      std::string& error);
    bool prepare_texel(Batch&, Descriptor&, const asagiri_tex::DecodedTic&, uint32_t flags, std::string& error);
    bool bind_texel(Batch&, Descriptor&, VkCommandBuffer, VkBufferView& out, std::string& error);
    bool bind_storage(Batch&, Descriptor&, uint32_t flags, VkCommandBuffer, std::string& error);
    bool prepare_texture(Batch& batch, const State& state, Sample& sample, uint32_t handle, uint32_t flags,
                         std::string& error, bool storage = false);
    bool allocate_pool(Batch& batch, std::string& error);
    bool bind_sets(Batch& batch, Work& work, VkCommandBuffer cb, VkPipelineLayout layout, bool compute,
                   const Image& depth, bool& read_only, std::string& error);
    bool sampled(Batch& batch, VkCommandBuffer cb, Sample& sample, const Image& depth, bool& read_only,
                 VkDescriptorImageInfo& out, std::string& error);
    bool render(Batch& batch, Work& work, VkCommandBuffer cb, State& state, const Op& op,
                asagiri_vk::PushState& push, std::string& error);
    bool transfer(Batch& batch, VkCommandBuffer cb, const Op& op, std::string& error);
    Image texture(Batch& batch, asagiri_objects::Identity id, std::string& error);
    bool move(Batch& batch, VkCommandBuffer cb, const Image& image, const ImageViewKey& view,
              VkImageLayout layout, std::string& error);
};

} // namespace asagiri_res
