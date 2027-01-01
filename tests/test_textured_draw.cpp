// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "textured_fixture.h"
#include "record_counts.h"

static bool sample_dimension(uint32_t type) {
    Fixture f;
    if (!f.init()) { return false; }
    setup(f);
    auto* tic = f.memory[kTexTable].data() + 32;
    const uint32_t shape[] = {(type << 23) | 1, (1u << 16) | 1};
    std::memcpy(tic + 16, shape, sizeof(shape));
    f.memory[kTexture].resize(6 * 64, 255);
    if (!f.submit(draw(0, kFloat), kTarget)) { return false; }
    if (type != 2) { return verify(f, 0); }
    // A 3D image cannot supply the shader's 2D view. Null alpha fails the alpha test.
    if (f.pixels.size() != kSide * kSide * 4) { return false; }
    constexpr Pixel clear{0, 0, 0, 255};
    for (size_t i = 0; i < f.pixels.size(); i += 4) {
        if (std::memcmp(f.pixels.data() + i, clear.data(), 4)) { return false; }
    }
    return true;
}

namespace {

constexpr uint32_t kAnisotropyOverride = 16;

struct SamplerProbe {
    std::vector<float> max_anisotropy;
    std::vector<VkBool32> anisotropy_enable;
};

PFN_vkCreateSampler original_create_sampler = nullptr;
SamplerProbe* sampler_probe = nullptr;

VkResult VKAPI_CALL capture_sampler(VkDevice device, const VkSamplerCreateInfo* info,
                                    const VkAllocationCallbacks* alloc, VkSampler* sampler) {
    if (sampler_probe) {
        sampler_probe->max_anisotropy.push_back(info->maxAnisotropy);
        sampler_probe->anisotropy_enable.push_back(info->anisotropyEnable);
    }
    return original_create_sampler(device, info, alloc, sampler);
}

void patch_texture(Fixture& f, uint32_t type, uint32_t levels, uint32_t depth) {
    uint32_t tic[8];
    std::memcpy(tic, f.memory[kTexTable].data() + 32, sizeof(tic));
    tic[2] = 3u << 21;               // Block-linear header, GVA high words zero.
    tic[3] = (levels - 1u) << 28;    // Mip count, tile dimensions zero.
    tic[4] = (type << 23) | 1u;      // Two texels wide.
    tic[5] = 1u | ((depth - 1u) << 16);
    tic[7] = (levels - 1u) << 4;     // Select every mip.
    std::memcpy(f.memory[kTexTable].data() + 32, tic, sizeof(tic));
    f.memory[kTexture].resize(65536);
}

void patch_sampler(Fixture& f, uint32_t aniso_index, uint32_t mag, uint32_t min, uint32_t mip) {
    uint32_t tsc[8];
    std::memcpy(tsc, f.memory[kSamplerTable].data() + 32, sizeof(tsc));
    tsc[0] = (tsc[0] & ~(7u << 20)) | ((aniso_index & 7u) << 20);
    tsc[1] = mag | (min << 4) | (mip << 6);
    std::memcpy(f.memory[kSamplerTable].data() + 32, tsc, sizeof(tsc));
}

bool anisotropy_case(const char* name, uint32_t type, uint32_t levels, uint32_t depth,
                     uint32_t aniso_index, uint32_t mag, uint32_t min, uint32_t mip, uint32_t view_type,
                     bool shadow, uint32_t override, float expected) {
    Fixture f;
    f.max_anisotropy = override;
    if (!f.init()) {
        std::fprintf(stderr, "anisotropy %s: init failed\n", name);
        return false;
    }
    if (!f.ctx.samplerAnisotropy) {
        std::fprintf(stderr, "anisotropy %s: device lacks samplerAnisotropy\n", name);
        return false;
    }
    setup(f);
    patch_texture(f, type, levels, depth);
    patch_sampler(f, aniso_index, mag, min, mip);
    Bindings<4> layout = kFs;
    if (view_type != 1 || shadow) {
        layout.entries[1].aux_flags = (view_type << 16) | (shadow ? 1u << 19 : 0u);
        f.shaders[1].binding_layout = &layout;
        f.shaders[1].binding_layout_size = sizeof(layout);
    }
    if (view_type == 2) {
        f.shaders[1].spirv_words = kVolumeFragment;
        f.shaders[1].spirv_word_count = std::size(kVolumeFragment);
    }
    SamplerProbe probe;
    sampler_probe = &probe;
    auto& loader = asagiri_test_loader(f.instance);
    original_create_sampler = loader.createSampler;
    loader.createSampler = capture_sampler;
    const bool submitted = f.submit(draw(0, kFloat), kTarget);
    sampler_probe = nullptr;
    if (!submitted) {
        std::fprintf(stderr, "anisotropy %s: submit failed\n", name);
        return false;
    }
    if (probe.max_anisotropy.size() != 1 || probe.max_anisotropy[0] != expected ||
        probe.anisotropy_enable[0] != (expected > 1.0f ? VK_TRUE : VK_FALSE)) {
        std::fprintf(stderr, "anisotropy %s: samplers %zu, max %.1f enable %u, expected %.1f\n", name,
                     probe.max_anisotropy.size(), probe.max_anisotropy.empty() ? 0.0f : probe.max_anisotropy[0],
                     probe.anisotropy_enable.empty() ? 0u : unsigned(probe.anisotropy_enable[0]), expected);
        return false;
    }
    return true;
}

bool check_anisotropy() {
    // Guest anisotropy indices map to 2, 4, 6, 8, 10, 16 (index 0 maps to 1). Only the first case is
    // eligible for the raise; every other case must keep the guest value.
    return anisotropy_case("mipmapped 2D linear", 1, 2, 1, 1, 2, 2, 2, 1, false, kAnisotropyOverride, 16.0f) &&
           anisotropy_case("nearest", 1, 2, 1, 2, 1, 1, 2, 1, false, kAnisotropyOverride, 4.0f) &&
           anisotropy_case("non-mipmapped", 1, 1, 1, 3, 2, 2, 2, 1, false, kAnisotropyOverride, 6.0f) &&
           anisotropy_case("3D", 2, 2, 2, 4, 2, 2, 2, 2, false, kAnisotropyOverride, 8.0f) &&
           anisotropy_case("depth-compare", 1, 2, 1, 5, 2, 2, 2, 1, true, kAnisotropyOverride, 10.0f) &&
           anisotropy_case("mip-nearest", 1, 2, 1, 1, 2, 2, 1, 1, false, kAnisotropyOverride, 2.0f) &&
           anisotropy_case("never-lower", 1, 2, 1, 7, 2, 2, 2, 1, false, 4, 16.0f);
}

} // namespace

int main() {
    for (auto type : {3u, 5u, 2u}) {
        if (!sample_dimension(type)) {
            std::fprintf(stderr, "2D shader with TIC type %u failed\n", type);
            return 1;
        }
    }
    Fixture fixture;
    if (!fixture.init()) { return 1; }
    setup(fixture);
    for (const auto input : {kFloat, kSnorm, kScaled}) {
        for (uint32_t mode : {0u, 1u}) {
            if (!fixture.submit(draw(mode, input), kTarget) || !verify(fixture, mode)) {
                std::fprintf(stderr, "vertex format 0x%x failed in depth mode %u\n", input.format, mode);
                return 1;
            }
        }
    }
    observe(fixture.instance);
    auto& vk = asagiri_test_loader(fixture.instance);
    count<&RecordCounts::device_buffers>(vk.createBuffer);
    count<&RecordCounts::fills>(vk.cmdFillBuffer);
    constexpr uint32_t address = kUniform + 36;
    auto& guest = fixture.memory[address];
    guest.assign(fixture.memory[kUniform].begin(), fixture.memory[kUniform].begin() + 4);
    const auto short_cb = draw(0, kFloat, address, 4);
    if (!fixture.submit(short_cb, kTarget) || !verify(fixture, 0) || counts.fills) {
        std::fprintf(stderr, "CPU uniform was not padded in staging\n");
        return 1;
    }
    // Keep the guest word stale. The device copy must win both in this draw and the next submission.
    guest.assign(4, 0);
    Words device_cb;
    if (fixture.ctx.transformFeedback) {
        // Reserve the counter slice first. The padded uniform must use a distinct, aligned offset.
        device_cb = {kNvnOpTransformFeedback, 16, 16, 0, 0, 0, 0, 0,
                     kNvnOpTransformFeedback, 16, 16, 0, 1, 0, kUniform + 4096 + 64, 0};
    }
    device_cb.insert(device_cb.end(), short_cb.begin(), short_cb.end());
    Words updated{kNvnOpClearBuffer, 24, 24, 0, address, 0, 4, 0, bits(-0.5f), 0};
    updated.insert(updated.end(), device_cb.begin(), device_cb.end());
    if (!fixture.submit(updated, kTarget) || !verify(fixture, 0) || !counts.fills) {
        std::fprintf(stderr, "pending GPU uniform was not preserved\n");
        return 1;
    }
    const auto created = counts.device_buffers;
    if (!fixture.submit(device_cb, kTarget) || !verify(fixture, 0) || counts.device_buffers != created) {
        std::fprintf(stderr, "warm GPU uniform did not reuse scratch\n");
        return 1;
    }
    if (!check_anisotropy()) { return 1; }
    return 0;
}
