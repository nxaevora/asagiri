// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#pragma once

#include <set>

#include "asagiri/asagiri.h"
#include "descriptor_decode.h"
#include "image_layout.h"
#include "vk_memory.h"

#include <compare>
#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace asagiri_res {

struct ImageViewKey {
    VkImageViewType view_type = VK_IMAGE_VIEW_TYPE_2D;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    uint8_t swizzle[4] = {};
    uint32_t base_mip = 0;
    uint32_t mip_count = 1;
    uint32_t base_layer = 0;
    uint32_t layer_count = 1;
    bool is_storage = false;
    bool is_attachment = false;

    auto operator<=>(const ImageViewKey&) const = default;
};

ImageViewKey sampled_range(const asagiri_tex::DecodedTic& tic, uint32_t base_layer, uint32_t levels);

struct TextureImage {
    uint32_t pinned_slot_mask = 0;
    uint64_t pinned_serial = 0, touched_serial = 0; // Recorder only.
    uint64_t layout_rev = 1; // Recorder only.
    TextureImage() = default;
    ~TextureImage();
    TextureImage(const TextureImage&) = delete;
    TextureImage& operator=(const TextureImage&) = delete;

    VkImage image = VK_NULL_HANDLE;
    asagiri_tex::FormatInfo format;
    VkImageType type = VK_IMAGE_TYPE_2D;
    VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
    VkImageUsageFlags usage = 0;
    VkImageCreateFlags flags = 0;
    uint32_t width = 1, height = 1, depth = 1, levels = 1, array_layers = 1;
    uint32_t scaled_width = 1, scaled_height = 1;
    bool is_scaled = false;
    uint64_t gva = 0, storage_size = 0, layer_stride = 0;
    ImageLayoutTracker layout;

private:
    friend class TextureCache;
    VkDevice device_ = VK_NULL_HANDLE;
    const VulkanLoader* loader_ = nullptr;
    DeviceMemoryAllocator* allocator_ = nullptr;
    std::atomic<uint64_t>* destroy_gen_ = nullptr;
    void evict();
    MemorySlice allocation_;
    std::map<ImageViewKey, VkImageView> views_;
};

struct TextureSampler {
    uint32_t pinned_slot_mask = 0;
    uint64_t pinned_serial = 0;
    TextureSampler() = default;
    ~TextureSampler();
    TextureSampler(const TextureSampler&) = delete;
    TextureSampler& operator=(const TextureSampler&) = delete;

    VkSampler sampler = VK_NULL_HANDLE;

private:
    friend class TextureCache;
    VkDevice device_ = VK_NULL_HANDLE;
    const VulkanLoader* loader_ = nullptr;
    std::atomic<uint64_t>* destroy_gen_ = nullptr;
    uint64_t last_use_ = 0;
};

// Recording thread only. Pin shared resources through fence retirement or target release.
// The device, loader and allocator must outlive all leases.
struct Span;

// Unscaled/Target require the scale state; Preserve reuses any match and PreserveOrTarget scales misses.
enum class ScaleMode { Unscaled, Target, Preserve, PreserveOrTarget };

class TextureCache {
public:
    std::shared_ptr<TextureImage> existing(const asagiri_texture_desc& desc, uint64_t generation);
    void init(VkDevice device, const VulkanLoader* loader, DeviceMemoryAllocator* allocator,
              std::atomic<uint64_t>* destroy_gen = nullptr, float render_scale = 1.0f);
    void shutdown();

    std::shared_ptr<TextureImage> create_private(const asagiri_texture_desc& desc, std::string& error,
                                                 bool scale_target = false);
    std::shared_ptr<TextureImage> create_private_unscaled(const TextureImage& source, std::string& error);
    std::shared_ptr<TextureImage> resolve(const asagiri_texture_desc& desc, std::string& error,
                                          uint64_t generation = 0, ScaleMode mode = ScaleMode::Unscaled);
    std::shared_ptr<TextureImage> resolve(const asagiri_tex::DecodedTic& tic, uint32_t& alias_base_layer,
                                          std::string& error);
    bool initialized(const asagiri_texture_desc& desc, uint64_t generation) const;
    bool initialized(const asagiri_tex::DecodedTic& tic) const;
    void invalidate(uint64_t gva, uint64_t size);
    void invalidate_batch(std::span<const Span> sorted_merged);
    uint64_t generation() const { return generation_; }
    VkImageView view(TextureImage& image, ImageViewKey key, std::string& error);
    std::shared_ptr<TextureSampler> sampler(const asagiri_tex::SamplerKey& key, std::string& error);

    // Record first use outside rendering. On a failed queue submit, invalidate the pending initializations.
    bool null_sampled(VkCommandBuffer cb, VkImageViewType type, bool shadow, VkDescriptorImageInfo& out,
                      std::string& error, std::shared_ptr<TextureSampler>* out_sampler = nullptr);
    void finish_recording(bool submitted);

    std::shared_ptr<TextureImage> fallback(asagiri_tex::FormatKind kind, VkImageViewType type, std::string& error);
    std::shared_ptr<TextureSampler> fallback_sampler(std::string& error);

private:
    friend class TextureInitTracker;
    bool metadata_only_ = false;
    struct Entry {
        uint64_t generation;
        std::shared_ptr<TextureImage> image;
        asagiri_texture_desc descriptor{}; // A TIC-only entry has no NVN format until an object claims it.

        bool matches(const asagiri_texture_desc& desc, uint64_t gen, const asagiri_tex::FormatInfo& format) const;
    };
    std::shared_ptr<TextureImage> find_tic(const asagiri_tex::DecodedTic& tic, const asagiri_tex::FormatInfo& format,
                                           uint32_t& alias_base_layer) const;
    std::shared_ptr<TextureImage> create_image(const asagiri_texture_desc& desc, asagiri_tex::FormatInfo format,
                                               std::string& error, bool scale_target = false);
    VkDevice device_ = VK_NULL_HANDLE;
    const VulkanLoader* loader_ = nullptr;
    DeviceMemoryAllocator* allocator_ = nullptr;
    std::multimap<uint64_t, Entry> by_gva_;
    std::atomic<uint64_t>* destroy_gen_ = nullptr;
    uint64_t max_storage_size_ = 0, generation_ = 0;
    float render_scale_ = 1.0f;
    std::map<std::pair<VkFormat, VkImageType>, std::shared_ptr<TextureImage>> fallbacks_;
    std::map<asagiri_tex::SamplerKey, std::shared_ptr<TextureSampler>> samplers_;
    std::shared_ptr<TextureSampler> default_sampler_, shadow_sampler_;
    std::vector<std::shared_ptr<TextureImage>> pending_fallbacks_;
    uint64_t serial_ = 0;
};

// Submit-side images have dimensions and subresource state but no Vulkan handles.
// Save only the keys and layouts changed during speculative preparation.
class TextureInitTracker : private TextureCache {
    decltype(by_gva_) previous_;
    std::set<uint64_t> saved_;
    std::vector<std::pair<std::shared_ptr<TextureImage>, ImageLayoutTracker>> layouts_;
    void remember(uint64_t address);
public:
    explicit TextureInitTracker(DeviceMemoryAllocator* memory) {
        allocator_ = memory;
        metadata_only_ = true;
    }
    using TextureCache::invalidate;
    using TextureCache::invalidate_batch;
    using TextureCache::generation;
    using TextureCache::initialized;
    using TextureCache::view;
    void set_render_scale(float scale) { render_scale_ = scale; }
    std::shared_ptr<TextureImage> resolve(const asagiri_texture_desc& desc, std::string& error, uint64_t generation,
                                          ScaleMode mode = ScaleMode::Unscaled);
    std::shared_ptr<TextureImage> resolve(const asagiri_tex::DecodedTic& tic, uint32_t& layer, std::string& error);
    void define(const std::shared_ptr<TextureImage>& image, ImageViewKey range);
    void finish(bool accepted) noexcept;
};

} // namespace asagiri_res
