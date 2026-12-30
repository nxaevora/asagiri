// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "vk_memory.h"

#include <cstdio>
#include <set>

namespace {

using namespace asagiri_res;
constexpr auto kBuffer = MemoryPoolKind::DeviceBuffer;
constexpr auto kImage = MemoryPoolKind::DeviceImage;
int failures = 0;

void expect(const char* what, bool ok) {
    if (!ok) {
        std::fprintf(stderr, "%s failed\n", what);
        ++failures;
    }
}

struct Device {
    uint32_t buffer_bits = 0x1b;
    uint32_t image_bits = 0x12;
    VkResult buffer_result = VK_SUCCESS;
    VkResult color_result = VK_SUCCESS;
    VkResult depth_result = VK_SUCCESS;
    VkResult alloc_result = VK_SUCCESS;
    uint32_t buffers = 0;
    uint32_t images = 0;
    uint32_t destroyed_buffers = 0;
    uint32_t destroyed_images = 0;
    uint32_t allocations = 0;
    std::set<VkDeviceMemory> live;
    VkMemoryAllocateInfo last{};

    static Device& get(VkDevice device) { return *reinterpret_cast<Device*>(device); }
    VkDevice handle() { return reinterpret_cast<VkDevice>(this); }
};

VKAPI_ATTR VkResult VKAPI_CALL create_buffer(VkDevice device, const VkBufferCreateInfo* info,
                                              const VkAllocationCallbacks*, VkBuffer* buffer) {
    auto& d = Device::get(device);
    constexpr VkBufferUsageFlags usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                         VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                         VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
    expect("probe buffer", info->size == 4096 && info->usage == usage);
    if (d.buffer_result != VK_SUCCESS) { return d.buffer_result; }
    *buffer = reinterpret_cast<VkBuffer>(static_cast<uintptr_t>(++d.buffers));
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL create_image(VkDevice device, const VkImageCreateInfo* info,
                                             const VkAllocationCallbacks*, VkImage* image) {
    auto& d = Device::get(device);
    const bool depth = info->format == VK_FORMAT_D24_UNORM_S8_UINT;
    const VkImageUsageFlags usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                    VK_IMAGE_USAGE_SAMPLED_BIT | (depth ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
                                                                       : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
    expect("probe image", (depth || info->format == VK_FORMAT_R8G8B8A8_UNORM) && info->extent.width == 64 &&
                              info->extent.height == 64 && info->usage == usage &&
                              info->tiling == VK_IMAGE_TILING_OPTIMAL);
    const VkResult result = depth ? d.depth_result : d.color_result;
    if (result != VK_SUCCESS) { return result; }
    *image = reinterpret_cast<VkImage>(static_cast<uintptr_t>(++d.images));
    return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL allocate_memory(VkDevice device, const VkMemoryAllocateInfo* info,
                                                const VkAllocationCallbacks*, VkDeviceMemory* memory) {
    auto& d = Device::get(device);
    d.last = *info;
    ++d.allocations;
    if (d.alloc_result != VK_SUCCESS) { return d.alloc_result; }
    *memory = reinterpret_cast<VkDeviceMemory>(static_cast<uintptr_t>(d.allocations));
    expect("new memory", d.live.insert(*memory).second);
    return VK_SUCCESS;
}

struct Fixture {
    Device device;
    VulkanLoader loader;
    DeviceMemoryAllocator allocator;
    std::string error;

    explicit Fixture(uint32_t host = 3) {
        loader.createBuffer = create_buffer;
        loader.createImage = create_image;
        loader.allocateMemory = allocate_memory;
        loader.getBufferMemoryRequirements = [](VkDevice d, VkBuffer, VkMemoryRequirements* req) {
            req->memoryTypeBits = Device::get(d).buffer_bits;
        };
        loader.getImageMemoryRequirements = [](VkDevice d, VkImage, VkMemoryRequirements* req) {
            req->memoryTypeBits = Device::get(d).image_bits;
        };
        loader.destroyBuffer = [](VkDevice d, VkBuffer, const VkAllocationCallbacks*) {
            ++Device::get(d).destroyed_buffers;
        };
        loader.destroyImage = [](VkDevice d, VkImage, const VkAllocationCallbacks*) {
            ++Device::get(d).destroyed_images;
        };
        loader.freeMemory = [](VkDevice d, VkDeviceMemory mem, const VkAllocationCallbacks*) {
            expect("free memory exactly once", Device::get(d).live.erase(mem) == 1);
        };
        allocator.init(device.handle(), &loader, host, false);
    }

    ~Fixture() {
        allocator.shutdown();
        expect("all memory freed", device.live.empty());
        expect("all probes destroyed", device.buffers == device.destroyed_buffers &&
                                           device.images == device.destroyed_images);
    }

    MemorySlice take(MemoryPoolKind kind, VkDeviceSize size, VkDeviceSize align = 1, uint32_t bits = 0x1b) {
        MemorySlice slice;
        expect("device allocation", allocator.allocate_device(kind, {size, align, bits}, slice, error));
        expect("valid slice", slice.valid() && slice.size == size && slice.kind == kind && error.empty());
        return slice;
    }
};

void test_types() {
    Fixture f;
    auto& d = f.device;
    auto& a = f.allocator;
    expect("lazy init", !d.buffers && !d.images && a.host_type_index() == 3 && !a.host_coherent());
    VkDeviceMemory host = VK_NULL_HANDLE;
    expect("host incompatible", !a.allocate_host_dedicated({100, 1, 2}, host, f.error) && !host && !d.allocations);
    expect("host compatible", a.allocate_host_dedicated({100, 1, 0x1b}, host, f.error) && host &&
                                  d.last.memoryTypeIndex == 3 && d.last.allocationSize == 100);
    expect("host allocation skips probing", !d.buffers && !d.images);
    a.free_host_dedicated(host);
    expect("host freed", d.live.empty());

    auto first = f.take(kBuffer, 512);
    expect("prefer common type", d.last.memoryTypeIndex == 1 && a.d24s8_supported());
    auto other = f.take(kBuffer, 512, 1, 0x18);
    expect("non-host fallback", d.last.memoryTypeIndex == 4 && other.memory != first.memory);
    f.take(kBuffer, 512, 1, 8);
    expect("host-only fallback", d.last.memoryTypeIndex == 3);
    expect("probe once", d.buffers == 1 && d.images == 2);
    Fixture uma(0);
    uma.device.buffer_bits = uma.device.image_bits = 1;
    uma.device.depth_result = VK_ERROR_FORMAT_NOT_SUPPORTED;
    uma.take(kImage, 64, 4, 1);
    expect("UMA and D24 fallback", uma.device.last.memoryTypeIndex == 0 && !uma.allocator.d24s8_supported());
    Fixture disjoint(2);
    disjoint.device.buffer_bits = 1;
    disjoint.device.image_bits = 2;
    disjoint.take(kBuffer, 64, 1, 5);
    expect("no common type", disjoint.device.last.memoryTypeIndex == 2);
    Fixture invalid(32);
    expect("invalid host index", !invalid.allocator.allocate_host_dedicated({1, 1, UINT32_MAX}, host, f.error));
    invalid.take(kBuffer, 64, 1, 1u << 31);
    expect("last memory type", invalid.device.last.memoryTypeIndex == 31);
}

void test_slabs() {
    Fixture f;
    auto& a = f.allocator;
    auto first = f.take(kBuffer, 100);
    auto second = f.take(kBuffer, 100, 256);
    auto gap = f.take(kBuffer, 120, 16);
    expect("aligned gap", first.memory == second.memory && second.memory == gap.memory &&
                              first.offset == 0 && second.offset == 256 && gap.offset == 112);
    expect("one slab", f.device.allocations == 1 && f.device.last.allocationSize == a.kSlabBytes);
    auto image = f.take(kImage, 64);
    expect("separate optimal pool", image.memory != first.memory);
    a.free_device(gap);
    a.free_device(first);
    a.free_device(second);
    auto merged = f.take(kBuffer, 1024, 512);
    expect("merge both sides", merged.memory == first.memory && merged.offset == 0);
    auto huge_alignment = f.take(kBuffer, 64, VkDeviceSize{1} << 63);
    expect("alignment does not wrap", huge_alignment.memory != first.memory && huge_alignment.offset == 0);
    auto large = f.take(kImage, a.kDedicatedThreshold + 1);
    expect("dedicated", large.block_index == UINT32_MAX && large.offset == 0 &&
                            f.device.last.allocationSize == large.size && large.memory != image.memory);
    a.free_device(large);
    expect("dedicated released", !f.device.live.contains(large.memory));
    f.take(kBuffer, a.kDedicatedThreshold);
    a.shutdown();
    expect("shutdown drains outstanding allocations", f.device.live.empty());
}

void test_failures() {
    Fixture f;
    auto& d = f.device;
    auto& a = f.allocator;
    auto reject = [&](VkMemoryRequirements req, const char* what) {
        MemorySlice out;
        expect(what, !a.allocate_device(kBuffer, req, out, f.error) && !out.valid() && !f.error.empty());
        expect("allocation failure cleanup", d.live.empty());
    };
    reject({0, 1, 1}, "empty size");
    reject({64, 0, 1}, "zero alignment");
    reject({64, 3, 1}, "invalid alignment");
    reject({64, 4, 0}, "no compatible type");
    expect("no probes on malformed input", !d.buffers && !d.images);
    d.buffer_result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
    reject({64, 4, 1}, "buffer probe failure");
    d.buffer_result = VK_SUCCESS;
    d.color_result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
    reject({64, 4, 1}, "image probe failure");
    d.color_result = VK_SUCCESS;
    d.depth_result = VK_ERROR_DEVICE_LOST;
    reject({64, 4, 1}, "depth probe device loss");
    d.depth_result = VK_SUCCESS;
    expect("retry probes", a.ensure_probed(f.error) && a.d24s8_supported());
    d.alloc_result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
    reject({64, 4, 1}, "slab failure");
    reject({a.kSlabBytes, 4, 1}, "dedicated failure");
    VkDeviceMemory host = VK_NULL_HANDLE;
    expect("host failure", !a.allocate_host_dedicated({64, 4, 8}, host, f.error) && !host);
    d.alloc_result = VK_SUCCESS;
    auto retry = f.take(kBuffer, 64);
    expect("failed slab unpublished", retry.block_index == 0);
    a.shutdown();
    reject({64, 4, 1}, "allocation after shutdown");
}

} // namespace

int main() {
    test_types();
    test_slabs();
    test_failures();
    return failures == 0 ? 0 : 1;
}
