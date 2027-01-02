// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors

#include "backend.h"

#include "blocklinear.h"
#include "guest_memory.h"
#include "texture_decode.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <span>

namespace asagiri_res {
namespace {

using namespace asagiri_tex;
using Words = std::array<uint32_t, 8>;

bool fail(std::string& error, const char* reason) {
    error = reason;
    return false;
}

VkImageViewType shader_view_type(uint32_t flags) {
    constexpr VkImageViewType types[] = {
        VK_IMAGE_VIEW_TYPE_1D, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_VIEW_TYPE_3D, VK_IMAGE_VIEW_TYPE_CUBE,
        VK_IMAGE_VIEW_TYPE_1D_ARRAY, VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_IMAGE_VIEW_TYPE_3D, VK_IMAGE_VIEW_TYPE_CUBE_ARRAY,
    };
    return types[(flags >> 16) & 7];
}

// Combined images have separate Vulkan copy planes. A first-use D24 upload precedes the worker's device
// format probe, so include both possible depth encodings. All staging writes finish before the host flush.
void split_depth(const FormatInfo& format, const uint8_t* src, uint8_t* dst, size_t pixels) {
    const bool d24 = format.bytes_per_block == 4;
    auto* stencil = dst + (d24 ? 8 : 4) * pixels;
    for (size_t i = 0; i < pixels; ++i) {
        if (d24) {
            uint32_t packed;
            std::memcpy(&packed, src, 4);
            const uint32_t z = format.stencil_first ? packed >> 8 : packed & 0xffffff;
            const float value = static_cast<float>(z) / 16777215.0f;
            std::memcpy(dst + 4 * i, &z, 4);
            std::memcpy(dst + 4 * (pixels + i), &value, 4);
            stencil[i] = static_cast<uint8_t>(format.stencil_first ? packed : packed >> 24);
        } else {
            std::memcpy(dst + 4 * i, src, 4);
            stencil[i] = src[4];
        }
        src += format.bytes_per_block;
    }
}

struct GuestImage {
    uint64_t address;
    uint64_t size;
    uint64_t stride;
    uint32_t width, height, depth, levels, layers;
    uint32_t pitch;
    uint8_t tile_y, tile_z;
    FormatInfo format;
};

bool stage_image(const GuestImage& src, const asagiri_callbacks& cb, void* user, StagingRing& ring,
                 uint64_t serial, auto&& append, std::string& error) {
    using namespace asagiri_bl;
    const auto& f = src.format;
    const auto max_dim = std::max({src.width, src.height, src.depth});
    if (!src.address || !src.width || !src.height || !src.depth || !src.layers || !f.bytes_per_block ||
        max_dim > 16384 || src.depth > 2048 || src.layers > 2048 || !src.levels ||
        src.levels > static_cast<uint32_t>(std::bit_width(max_dim)) || (src.pitch && src.levels != 1)) {
        return fail(error, "invalid texture upload dimensions or format");
    }
    const uint64_t rows = ceil_div(src.height, f.block_h);
    const uint64_t stride = src.stride ? src.stride : src.pitch ? uint64_t(src.pitch) * rows * src.depth :
        compute_layer_stride(src.width, src.height, src.depth, src.levels, f.block_w, f.block_h, f.bytes_per_block,
                             src.tile_y, src.tile_z, src.depth > 1);
    if (!stride || stride > (UINT64_MAX - src.address) / src.layers || src.size > UINT64_MAX - src.address) {
        return fail(error, "invalid texture upload range");
    }

    std::vector<uint8_t> tiled, tight;
    const bool split = f.kind == FormatKind::DepthStencil;
    const bool convert = f.is_astc || f.is_etc || f.expand_rgb32 || split;
    for (uint32_t mip = 0; mip < src.levels; ++mip) {
        const auto level = compute_level_layout(src.width, src.height, src.depth, f.block_w, f.block_h,
                                                f.bytes_per_block, src.tile_y, src.tile_z, src.depth > 1, mip);
        const uint64_t row_count = uint64_t(level.block_rows) * level.depth;
        const uint64_t input_size = row_count * level.row_bytes;
        const uint64_t pixels = uint64_t(level.width) * level.height * level.depth;
        uint64_t bytes = input_size;
        if (f.is_astc || f.is_etc) { bytes = pixels * 4; }
        if (f.expand_rgb32) { bytes = pixels * 16; }
        if (split) { bytes = pixels * (f.bytes_per_block == 4 ? 9 : 5); }
        // Match the engine's single-texture upload bound. A malformed header must not allocate a giant scratch buffer.
        constexpr uint64_t max_bytes = 512ull << 20;
        if (!level.size || bytes > max_bytes / src.layers || (!src.pitch && level.size > max_bytes) ||
            (src.pitch && src.pitch < level.row_bytes)) {
            return fail(error, "invalid texture upload pitch or size");
        }
        const uint64_t footprint = src.pitch ? (row_count - 1) * src.pitch + level.row_bytes : level.size;
        if (level.offset > stride || footprint > stride - level.offset) {
            return fail(error, "texture mip exceeds layer stride");
        }
        if (convert) { tight.resize(input_size); }
        for (uint32_t layer = 0; layer < src.layers; ++layer) {
            const auto offset = stride * layer + level.offset;
            if (src.size && (offset > src.size || footprint > src.size - offset)) {
                return fail(error, "texture mip exceeds backing storage");
            }
            const uint64_t address = src.address + offset;
            StagingSlice slice;
            if (!ring.allocate(serial, bytes, 256, slice, error)) { return false; }
            auto* linear = convert ? tight.data() : slice.mapped;
            if (src.pitch) {
                for (uint64_t row = 0; row < row_count; ++row) {
                    if (!asagiri_mem::copy_from_guest_strict(cb, user, address + row * src.pitch,
                                                             linear + row * level.row_bytes, level.row_bytes)) {
                        return fail(error, "unmapped pitch-linear texture");
                    }
                }
            } else {
                tiled.resize(level.size);
                if (!asagiri_mem::copy_from_guest_strict(cb, user, address, tiled.data(), level.size)) {
                    return fail(error, "unmapped block-linear texture");
                }
                untile_level(tiled.data(), tiled.size(), linear, level);
            }
            if (split) {
                split_depth(f, linear, slice.mapped, pixels);
            } else if (f.expand_rgb32) {
                const uint32_t alpha = f.kind == FormatKind::Float ? 0x3f800000 : 1;
                for (uint64_t i = 0; i < pixels; ++i) {
                    std::memcpy(slice.mapped + i * 16, linear + i * 12, 12);
                    std::memcpy(slice.mapped + i * 16 + 12, &alpha, 4);
                }
            } else if (f.is_astc || f.is_etc) {
                const size_t slice_bytes = input_size / level.depth;
                const size_t out_bytes = bytes / level.depth;
                for (uint32_t z = 0; z < level.depth; ++z) {
                    if (!decode_rgba8(f, level.width, level.height, {linear + z * slice_bytes, slice_bytes},
                                      {slice.mapped + z * out_bytes, out_bytes})) {
                        return fail(error, "invalid compressed texture data");
                    }
                }
            }
            append(UploadLevel{slice, {level.width, level.height, level.depth}, mip, layer});
        }
    }
    return true;
}

ImageViewKey sample_view(const Sample& sample, const Image& image, uint32_t base_layer, bool d24s8) {
    const auto& tic = sample.tic;
    ImageViewKey key = sampled_range(tic, base_layer, image->levels);
    if (sample.shader_type != key.view_type) {
        key.view_type = sample.shader_type;
        switch (key.view_type) {
            case VK_IMAGE_VIEW_TYPE_1D:
            case VK_IMAGE_VIEW_TYPE_2D:
            case VK_IMAGE_VIEW_TYPE_3D: key.layer_count = 1; break;
            case VK_IMAGE_VIEW_TYPE_CUBE: key.layer_count = 6; break;
            case VK_IMAGE_VIEW_TYPE_1D_ARRAY:
            case VK_IMAGE_VIEW_TYPE_2D_ARRAY:
                if (base_layer < image->array_layers) {
                    key.layer_count = std::clamp(key.layer_count, 1u, image->array_layers - base_layer);
                }
                break;
            default: break;
        }
    }
    key.aspect = image->format.aspect;
    if (image->format.kind == FormatKind::DepthStencil) {
        key.aspect = tic.reads_stencil ? VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_DEPTH_BIT;
    }
    const auto format = map_tic_format(tic.tic0, sample.srgb, d24s8);
    key.format = sampled_format(image->format.is_bgra ? image->format : format, sample.srgb);
    auto swizzle = tic_swizzle(tic, image->format);
    if (sample.raw && key.aspect == VK_IMAGE_ASPECT_COLOR_BIT && format.block_w == 1 && format.bytes_per_block == 4) {
        key.format = VK_FORMAT_R32_UINT;
        swizzle = {VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_ZERO, VK_COMPONENT_SWIZZLE_ZERO,
                   VK_COMPONENT_SWIZZLE_ONE};
    }
    key.swizzle[0] = swizzle.r;
    key.swizzle[1] = swizzle.g;
    key.swizzle[2] = swizzle.b;
    key.swizzle[3] = swizzle.a;
    return key;
}

} // namespace

bool Backend::prepare_upload(Batch& batch, asagiri_objects::Identity id, Slice<UploadLevel>& out,
                             std::string& error, ScaleMode mode) {
    const auto* payload = pin_payload(batch, id, error);
    if (!payload) { return false; }
    const auto& desc = std::get<asagiri_texture_desc>(*payload);
    auto image = submit_tex_init_.resolve(desc, error, id.generation, mode);
    if (!image) { return false; }
    if (submit_tex_init_.initialized(desc, id.generation)) { return true; }
    ImageViewKey all;
    all.layer_count = image->array_layers;
    all.mip_count = image->levels;
    submit_tex_init_.define(image, all);
    const bool volume = desc.target == 2;
    const bool cube = desc.target == 8 || desc.target == 9;
    const uint32_t layers = volume ? 1 : std::max(cube ? 6u : 1u, desc.depth);
    const GuestImage src{desc.address, desc.storage_size, desc.layer_stride, desc.width,
                         desc.target == 0 || desc.target == 3 ? 1 : desc.height, volume ? desc.depth : 1,
                         std::max(1u, desc.levels), layers, desc.linear_stride, desc.tile_y, desc.tile_z,
                         map_nvn_format(desc.format, true)};
    return stage_image(src, callbacks_, user_, staging, batch.plan.serial,
                       [&](UploadLevel level) { out.append(batch.upload_levels) = level; }, error);
}

uint32_t& PreparedSampleCache::locate(Key key) {
    uint64_t hash = key.texture ^ std::rotl(key.sampler, 19) ^ (uint64_t(key.handle) << 32) ^ key.flags;
    hash ^= (uint64_t(key.texture_generation) << 32) | key.sampler_generation;
    hash ^= uint64_t(key.storage) << 63;
    hash = (hash ^ (hash >> 30)) * 0xbf58476d1ce4e5b9ull;
    hash = (hash ^ (hash >> 27)) * 0x94d049bb133111ebull;
    const auto mask = slots_.size() - 1;
    size_t i = (hash ^ (hash >> 31)) & mask;
    while (slots_[i] && entries_[slots_[i] - 1].key != key) { i = (i + 1) & mask; }
    return slots_[i];
}

PreparedSampleCache::Entry& PreparedSampleCache::lookup(Key key) {
    if (slots_.empty()) { slots_.resize(kMaxPersistSamples * 2); }
    auto& index = locate(key);
    if (index) { return entries_[index - 1]; }
    if (entries_.size() == kMaxPersistSamples) {
        clear();
        return lookup(key);
    }
    auto& slot = entries_.emplace_back();
    index = uint32_t(entries_.size());
    slot.key = key;
    slot.persist_slot_id = index - 1;
    return slot;
}

// A soft miss leaves index invalid. Only an object pin failure rejects the submission here.
bool Backend::validate_persist_sample(Batch& batch, const State& state, uint32_t slot_id, uint32_t& index,
                                      std::string& error) {
    index = UINT32_MAX;
    auto& cached = persist_samples_.at(slot_id);
    if (!cached.valid || cached.tex_gen != submit_tex_init_.generation()) { return true; }
    const auto writes = batch.plan.batch_writes_rev;
    if (cached.validated_serial == batch.plan.serial) {
        if (cached.writes != writes) {
            for (auto span : {cached.tic, cached.tsc, cached.image}) {
                if (span.size && batch.plan.batch_writes.overlaps_gpu_written(span.address, span.size)) { return true; }
            }
            cached.writes = writes;
        }
        index = cached.batch_sample_index;
        return true;
    }
    if (!cached.cross_frame_ok || cached.object_notify_gen != batch.object_notify_gen) { return true; }
    // A notification can race the batch snapshot. Check the pinned pool mapping as well.
    bool changed = false;
    auto pin = [&](const asagiri_op::Pool& pool, uint32_t kind, uint32_t entry, Span span) {
        if (!pool.pool) { return true; }
        auto* payload = pin_payload(batch, {ASAGIRI_OBJECT_POOL, pool.pool, pool.generation}, error);
        if (!payload) { return false; }
        const auto& desc = std::get<asagiri_pool_desc>(*payload);
        const auto offset = uint64_t(entry) * sizeof(Words);
        const bool present = entry < desc.entry_count && offset + sizeof(Words) <= desc.byte_size;
        changed |= desc.pool_kind != kind || present != bool(span.size) ||
                   (present && (!desc.gpu_address || offset > UINT64_MAX - desc.gpu_address ||
                                desc.gpu_address + offset != span.address));
        return true;
    };
    const auto handle = cached.key.handle;
    if (!pin(state.bindings.texture_pool, ASAGIRI_POOL_TEXTURE, handle & 0xfffff, cached.tic) ||
        (cached.tsc.size && !pin(state.bindings.sampler_pool, ASAGIRI_POOL_SAMPLER, handle >> 20, cached.tsc))) {
        return false;
    }
    if (changed) { return true; }
    for (auto span : {cached.tic, cached.tsc, cached.image}) {
        if (span.size && batch.plan.owned.overlaps_gpu_written(span.address, span.size)) { return true; }
    }
    auto unchanged = [&](Span span, const Words& raw) {
        if (!span.size) { return true; }
        Words split;
        const void* host = callbacks_.memory_find(user_, span.address, sizeof(raw));
        if (!host) {
            if (!asagiri_mem::copy_from_guest_strict(callbacks_, user_, span.address, split.data(), sizeof(raw))) {
                return false;
            }
            host = split.data();
        }
        return std::memcmp(host, raw.data(), sizeof(raw)) == 0;
    };
    if (!unchanged(cached.tic, cached.tic_words) || !unchanged(cached.tsc, cached.tsc_words)) { return true; }

    if (batch.desc_samples.size() >= UINT32_MAX) { throw std::bad_alloc(); }
    index = cached.batch_sample_index = uint32_t(batch.desc_samples.size());
    auto& sample = batch.desc_samples.emplace_back(cached.value);
    sample.cache_id = batch.next_sample_id == UINT32_MAX ? 0 : ++batch.next_sample_id;
    cached.validated_serial = batch.plan.serial;
    cached.writes = writes;
    return true;
}

void Sample::classify(bool d24s8) {
    const auto fmt = map_tic_format(tic.tic0, srgb, d24s8);
    const bool integer = fmt.kind == FormatKind::Uint || fmt.kind == FormatKind::Sint;
    const bool raw_uint = raw && fmt.aspect == VK_IMAGE_ASPECT_COLOR_BIT && fmt.block_w == 1 && fmt.bytes_per_block == 4;
    sampled_kind = 0;
    if (tic.gva && tic.tic0 && !shadow && (integer || raw_uint || tic.reads_stencil)) {
        sampled_kind = !raw_uint && !tic.reads_stencil && fmt.kind == FormatKind::Sint ? 2 : 1;
    }
    const auto f = fmt.vk_format;
    const bool half = f == VK_FORMAT_R16G16B16A16_SFLOAT || f == VK_FORMAT_R16G16_SFLOAT || f == VK_FORMAT_R16_SFLOAT;
    fmt_cls = !tic.gva ? 0 : half ? 1 : fmt.bytes_per_block == 4 && !integer ? 2 : 0;
    fmt_bytes = tic.gva && fmt.bytes_per_block ? fmt.bytes_per_block : 4;
}

bool Backend::prepare_texture(Batch& batch, const State& state, Sample& sample, uint32_t handle, uint32_t flags,
                              std::string& error) {
    uint32_t index;
    if (!prepare_texture_index(batch, state, index, handle, flags, error)) { return false; }
    sample = batch.desc_samples[index];
    return true;
}

bool Backend::prepare_texture_index(Batch& batch, const State& state, uint32_t& out_index, uint32_t handle,
                                    uint32_t flags, std::string& error, bool storage, std::vector<Span>* out_spans) {
    BatchTimer timer(batch.plan.profile != nullptr, batch.prof_texture_prepare_ticks);
    const auto& texture = state.bindings.texture_pool;
    const auto& sampler = state.bindings.sampler_pool;
    auto& cached = persist_samples_.lookup({texture.pool, sampler.pool, texture.generation, sampler.generation,
                                         handle, flags, storage});
    auto remember_spans = [&] {
        if (!out_spans) { return; }
        for (auto span : {cached.tic, cached.tsc, cached.image}) {
            if (span.size) { out_spans->push_back(span); }
        }
    };
    if (!validate_persist_sample(batch, state, cached.persist_slot_id, out_index, error)) { return false; }
    if (out_index != UINT32_MAX) {
        remember_spans();
        return true;
    }
    cached.valid = false;
    cached.tic = cached.tsc = cached.image = {};
    Sample sample{};
    auto remember = [&] {
        sample.classify(memory_.d24s8_supported());
        cached.tex_gen = submit_tex_init_.generation();
        cached.validated_serial = batch.plan.serial;
        cached.object_notify_gen = batch.object_notify_gen;
        cached.cross_frame_ok = !sample.upload;
        auto& samples = batch.desc_samples;
        if (samples.size() > UINT32_MAX - (sample.upload ? 2u : 1u)) { throw std::bad_alloc(); }
        out_index = uint32_t(samples.size());
        // Only the first use owns the transfer. Share a separate immutable view thereafter.
        if (sample.upload) {
            samples.push_back(sample);
            sample.upload.reset();
        }
        sample.persist_slot_id = cached.persist_slot_id;
        sample.persist_stamp = ++next_sample_stamp_;
        cached.value = sample;
        sample.cache_id = batch.next_sample_id == UINT32_MAX ? 0 : ++batch.next_sample_id;
        cached.batch_sample_index = uint32_t(samples.size());
        samples.push_back(std::move(sample));
        cached.writes = batch.plan.batch_writes_rev;
        cached.valid = true;
        remember_spans();
        return true;
    };
    sample.shader_type = sample.type = shader_view_type(flags);
    sample.shadow = flags & (1u << 19);
    sample.raw = flags & (1u << 24);
    auto entry = [&](const asagiri_op::Pool& pool, uint32_t kind, uint32_t index, Words& words) {
        if (!pool.pool) { return true; }
        const asagiri_objects::Identity id{ASAGIRI_OBJECT_POOL, pool.pool, pool.generation};
        const auto* payload = pin_payload(batch, id, error);
        if (!payload) { return false; }
        const auto& desc = std::get<asagiri_pool_desc>(*payload);
        if (desc.pool_kind != kind) { return fail(error, "unexpected texture or sampler pool type"); }
        const uint64_t offset = uint64_t(index) * sizeof(words);
        if (index >= desc.entry_count || offset + sizeof(words) > desc.byte_size) { return true; }
        if (!desc.gpu_address || offset > UINT64_MAX - desc.gpu_address ||
            !asagiri_mem::copy_from_guest_strict(callbacks_, user_, desc.gpu_address + offset, words.data(),
                                                  sizeof(words))) {
            return fail(error, "unmapped texture or sampler descriptor");
        }
        auto& source = kind == ASAGIRI_POOL_TEXTURE ? cached.tic : cached.tsc;
        source = {desc.gpu_address + offset, sizeof(words)};
        // Preserve the guest sampler before applying shader-specific shadow overrides.
        (kind == ASAGIRI_POOL_TEXTURE ? cached.tic_words : cached.tsc_words) = words;
        return true;
    };
    Words tic{}, tsc{};
    if (!entry(state.bindings.texture_pool, ASAGIRI_POOL_TEXTURE, handle & 0xfffff, tic)) { return false; }
    sample.tic = decode_tic(tic.data());
    const auto& t = sample.tic;
    if (!t.tic0 || !t.gva) { return remember(); }
    // Storage descriptors have a TIC but no sampler. Buffer TICs use a VkBufferView instead of an image.
    if (storage && t.header_version == 0 && t.tex_type == 6) { return remember(); }
    if (!storage && !entry(state.bindings.sampler_pool, ASAGIRI_POOL_SAMPLER, handle >> 20, tsc)) { return false; }
    sample.type = tic_view_type(t.tex_type);
    const auto format = map_tic_format(t.tic0, t.srgb, true);
    if (sample.type == VK_IMAGE_VIEW_TYPE_MAX_ENUM || t.header_version < 2 || t.header_version > 4 ||
        (t.header_version == 2 && !t.pitch) || !format.bytes_per_block) {
        return fail(error, "unsupported texture header or format");
    }
    if (sample.shadow && !(tsc[0] & (1u << 9))) { tsc[0] = (tsc[0] & ~(7u << 10)) | (3u << 10) | (1u << 9); }
    if (!sample.shadow) { tsc[0] &= ~(1u << 9); }
    sample.srgb = t.srgb && srgb_convert(tsc.data());
    sample.sampler = decode_tsc(tsc.data(), sample.raw || t.reads_stencil ? FormatKind::Uint : format.kind,
                                sample.shadow);
    // Engine anisotropy raises only mipmapped linear 2D samplers and never lowers the guest value.
    if (max_anisotropy_ > 1 && t.levels > 1 && ((tsc[1] >> 6) & 3) >= 2 &&
        (sample.type == VK_IMAGE_VIEW_TYPE_2D || sample.type == VK_IMAGE_VIEW_TYPE_2D_ARRAY) &&
        sample.sampler.min_filter == 1 && sample.sampler.mag_filter == 1 && !sample.sampler.compare_enable &&
        max_anisotropy_ > sample.sampler.max_aniso) {
        sample.sampler.max_aniso = static_cast<uint8_t>(max_anisotropy_);
    }
    uint32_t layer = 0;
    auto image = submit_tex_init_.resolve(t, layer, error);
    if (!image) { return false; }
    if (!storage) {
        const auto key = sample_view(sample, image, layer, memory_.d24s8_supported());
        if (!submit_tex_init_.view(*image, key, error)) {
            // Preserve validation of malformed native views. Only an incompatible
            // shader dimension gets a typed null descriptor.
            if (sample.shader_type == sample.type) { return false; }
            error.clear();
            sample.tic = {};
            return remember();
        }
    }
    cached.image = {image->gva, image->storage_size};
    if (submit_tex_init_.initialized(t)) { return remember(); }
    if (auto it = batch.uploads.find(tic); it != batch.uploads.end()) {
        sample.upload = it->second;
        return remember();
    }
    const bool volume = t.tex_type == 2;
    const GuestImage src{t.gva, 0, 0, t.width, t.height, volume ? t.depth : 1, t.levels, volume ? 1 : t.depth,
                         t.pitch, t.tile_y, t.tile_z, format};
    auto upload = std::make_shared<std::vector<UploadLevel>>();
    if (!stage_image(src, callbacks_, user_, staging, batch.plan.serial,
                     [&](UploadLevel level) { upload->push_back(level); }, error)) { return false; }
    if (layer > image->array_layers || src.layers > image->array_layers - layer || t.levels > image->levels) {
        return fail(error, "texture upload subresource out of range");
    }
    ImageViewKey all;
    all.base_layer = layer;
    all.layer_count = src.layers;
    all.mip_count = t.levels;
    submit_tex_init_.define(image, all);
    sample.upload = upload;
    batch.uploads.emplace(tic, std::move(upload));
    return remember();
}

namespace {

template <typename Transition>
bool record_upload(const VulkanLoader& vk, VkCommandBuffer cb, const Image& image,
                   std::span<const UploadLevel> upload, uint32_t base_layer, Transition transition,
                   std::string& error) {
    constexpr auto layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    for (const auto& level : upload) {
        if (base_layer >= image->array_layers || level.layer >= image->array_layers - base_layer ||
            level.mip >= image->levels || !level.bytes.valid()) {
            return fail(error, "texture upload subresource out of range");
        }
        const uint32_t layer = base_layer + level.layer;
        if (image->layout.state(level.mip, layer)->layout != VK_IMAGE_LAYOUT_UNDEFINED) { continue; }
        ImageViewKey key;
        key.aspect = image->format.aspect;
        key.base_mip = level.mip;
        key.base_layer = layer;
        if (!transition(key)) { return false; }
        VkBufferImageCopy regions[2]{};
        auto& first = regions[0];
        first.bufferOffset = level.bytes.offset;
        first.imageExtent = level.extent;
        first.imageSubresource = {key.aspect, level.mip, layer, 1};
        uint32_t count = 1;
        if (image->format.kind == FormatKind::DepthStencil) {
            const auto plane = uint64_t(level.extent.width) * level.extent.height * level.extent.depth * 4;
            const bool d24 = image->format.bytes_per_block == 4;
            first.imageSubresource.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
            regions[1] = first;
            regions[1].imageSubresource.aspectMask = VK_IMAGE_ASPECT_STENCIL_BIT;
            regions[1].bufferOffset += d24 ? 2 * plane : plane;
            if (d24 && image->format.vk_format == VK_FORMAT_D32_SFLOAT_S8_UINT) { first.bufferOffset += plane; }
            count = 2;
        }
        vk.cmdCopyBufferToImage(cb, level.bytes.buffer, image->image, layout, count, regions);
    }
    return true;
}

} // namespace

bool Backend::upload_levels(Batch& batch, VkCommandBuffer cb, const Image& image,
                            std::span<const UploadLevel> upload, uint32_t base_layer, std::string& error) {
    if (upload.empty()) { return true; }
    if (!image || !image->is_scaled) {
        auto transition = [&](const ImageViewKey& key) {
            return move(batch, cb, image, key, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, error);
        };
        return record_upload(*vk_, cb, image, upload, base_layer, transition, error);
    }
    bool any = false;
    for (const auto& level : upload) {
        if (base_layer >= image->array_layers || level.layer >= image->array_layers - base_layer ||
            level.mip >= image->levels) {
            return fail(error, "texture upload subresource out of range");
        }
        if (image->layout.state(level.mip, base_layer + level.layer)->layout == VK_IMAGE_LAYOUT_UNDEFINED) {
            any = true;
        }
    }
    if (!any) { return true; }
    auto temp = textures_.create_private_unscaled(*image, error);
    if (!temp) { return false; }
    batch.pin(temp);
    auto temp_transition = [&](const ImageViewKey& key) {
        return move(batch, cb, temp, key, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, error);
    };
    if (!record_upload(*vk_, cb, temp, upload, 0, temp_transition, error)) { return false; }
    for (const auto& level : upload) {
        const uint32_t layer = base_layer + level.layer;
        if (image->layout.state(level.mip, layer)->layout != VK_IMAGE_LAYOUT_UNDEFINED) { continue; }
        ImageViewKey key;
        key.aspect = image->format.aspect;
        key.base_mip = level.mip;
        key.mip_count = 1;
        key.layer_count = 1;
        key.base_layer = level.layer;
        if (!move(batch, cb, temp, key, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, error)) { return false; }
        key.base_layer = layer;
        if (!move(batch, cb, image, key, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, error)) { return false; }
        VkImageBlit blit{};
        blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level.mip, level.layer, 1};
        blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level.mip, layer, 1};
        blit.srcOffsets[1] = {static_cast<int32_t>(level.extent.width), static_cast<int32_t>(level.extent.height),
                              static_cast<int32_t>(level.extent.depth)};
        blit.dstOffsets[1] = {static_cast<int32_t>(std::max(1u, image->scaled_width >> level.mip)),
                              static_cast<int32_t>(std::max(1u, image->scaled_height >> level.mip)),
                              static_cast<int32_t>(level.extent.depth)};
        for (auto aspect : {VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_ASPECT_STENCIL_BIT}) {
            if (!(image->format.aspect & aspect)) { continue; }
            blit.srcSubresource.aspectMask = aspect;
            blit.dstSubresource.aspectMask = aspect;
            vk_->cmdBlitImage(cb, temp->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, image->image,
                              VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_NEAREST);
        }
    }
    return true;
}

bool Backend::upload_image(Batch& batch, VkCommandBuffer cb, const Image& image,
                           std::span<const UploadLevel> upload, std::string& error) {
    if (!image) { return fail(error, "missing upload destination"); }
    if (upload.empty()) { return true; }
    batch.pin(image);
    return upload_levels(batch, cb, image, upload, 0, error);
}

bool Backend::hoist_uploads(Batch& batch, VkCommandBuffer cb, std::string& error) {
    for (auto& [words, levels] : batch.uploads) {
        const auto tic = decode_tic(words.data());
        if (batch.was_rendered(tic.gva)) { continue; }
        uint32_t layer = 0;
        auto image = textures_.resolve(tic, layer, error);
        if (!image) { return false; }
        batch.pin(image);
        if (!upload_levels(batch, cb, image, *levels, layer, error)) { return false; }
        auto key = sampled_range(tic, layer, image->levels);
        key.aspect = image->format.aspect;
        if (!move(batch, cb, image, key, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, error)) { return false; }
        levels->clear();
    }
    return true;
}

bool Backend::sampled(Batch& batch, VkCommandBuffer cb, Sample& sample, const Image& depth, bool& read_only,
                      std::span<const Image> attachments, uint8_t& color_general_mask,
                      VkDescriptorImageInfo& out, std::string& error, Image* out_image, Sampler* out_sampler,
                      RecordContext::TrackedView* out_view) {
    auto* cached = sample.cache_id && !sample.upload && batch.storage_images.empty() &&
                   sample.cache_id < record_.resolved_samples.size() ? &record_.resolved_samples[sample.cache_id] : nullptr;
    if (cached && cached->valid && cached->image_layout_rev == cached->image->layout_rev &&
        (cached->is_static || (cached->effect_rev == record_.effect_point_rev &&
         !color_attachment_mask(attachments, cached->raw_image) && (cached->image == depth) == cached->is_depth))) {
        out = cached->info;
        read_only |= cached->is_depth;
        if (out_image) { *out_image = cached->image; }
        if (out_sampler) { *out_sampler = cached->sampler; }
        if (out_view) { *out_view = cached->view; }
        return true;
    }
    const auto& tic = sample.tic;
    if (!tic.gva || !tic.tic0) {
        auto image = textures_.fallback(sample.shadow ? FormatKind::Depth : FormatKind::Unorm, sample.shader_type, error);
        if (!image) { return false; }
        if (image->layout.state(0, 0)->layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
            record_.pass.end(*vk_, cb);
        }
        Sampler sampler;
        if (!textures_.null_sampled(cb, sample.shader_type, sample.shadow, out, error, &sampler)) { return false; }
        // null_sampled transitions the entire fallback image for all command stages.
        const RecordContext::TrackedView view{0, 1, 0, uint16_t(image->array_layers), uint8_t(image->format.aspect),
                                              {out.imageLayout, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                               VK_ACCESS_SHADER_READ_BIT}};
        if (out_view) { *out_view = view; }
        if (cached) {
            *cached = {record_.image_layout_rev, image.get(), out, false, true, true, true, image->layout_rev,
                       record_.effect_point_rev, image, sampler, view};
        }
        if (out_image) { *out_image = image; }
        if (out_sampler) { *out_sampler = sampler; }
        return true;
    }
    uint32_t base_layer = 0;
    auto image = textures_.resolve(tic, base_layer, error);
    if (!image) { return false; }
    batch.pin(image);
    if (sample.upload) {
        if (!upload_levels(batch, cb, image, *sample.upload, base_layer, error)) { return false; }
    }

    const auto key = sample_view(sample, image, base_layer, memory_.d24s8_supported());
    const auto view = textures_.view(*image, key, error);
    if (!view) { return false; }
    auto sampler = textures_.sampler(sample.sampler, error);
    if (!sampler) { return false; }
    batch.pin(sampler);
    // A sampled descriptor can share a resource with a storage descriptor in the same draw.
    const auto mask = color_attachment_mask(attachments, image.get());
    color_general_mask |= mask;
    const bool storage = batch.storage_images.contains(image.get());
    const auto layout = mask || storage ? VK_IMAGE_LAYOUT_GENERAL :
                        image == depth ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
                                       : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    if (image == depth) { read_only = true; }
    if (!move(batch, cb, image, key, layout, error)) { return false; }
    out = {sampler->sampler, view, layout};
    const bool is_static = !mask && image != depth && !storage && !batch.was_layout_mutated(image->gva);
    // Keep the actual selected view, including aliases and shader-type clamping,
    // even if the same sample is first resolved outside a cached stage.
    RecordContext::TrackedView tracked;
    if (key.base_mip <= UINT16_MAX && key.mip_count <= UINT16_MAX && key.base_layer <= UINT16_MAX &&
        key.layer_count <= UINT16_MAX && key.aspect <= UINT8_MAX) {
        tracked = {uint16_t(key.base_mip), uint16_t(key.mip_count), uint16_t(key.base_layer),
                   uint16_t(key.layer_count), uint8_t(key.aspect), sampled_state(layout)};
    }
    if (out_view) { *out_view = tracked; }
    if (cached && !mask) {
        *cached = {record_.image_layout_rev, image.get(), out, image == depth, false, true, is_static,
                   image->layout_rev, record_.effect_point_rev, image, sampler, tracked};
    }
    if (out_image) { *out_image = image; }
    if (out_sampler) { *out_sampler = sampler; }
    return true;
}

} // namespace asagiri_res
