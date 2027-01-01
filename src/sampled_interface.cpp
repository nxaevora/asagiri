// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "sampled_interface.h"

#include <map>
#include <utility>

namespace asagiri_vk {
namespace {

using Words = std::vector<uint32_t>;
constexpr uint32_t kMagic = 0x07230203, kMaxBound = 0x3fffff;
constexpr uint32_t kUniformConstant = 0, kBinding = 33, kTextureBase = 34;
enum Opcode : uint32_t {
    TypeInt = 21, TypeFloat = 22, TypeVector = 23, TypeImage = 25, TypeSampledImage = 27, TypePointer = 32,
    Function = 54, FunctionCall = 57, Variable = 59, Load = 61, AccessChain = 65, InBoundsAccessChain = 66,
    PtrAccessChain = 67, InBoundsPtrAccessChain = 70, Decorate = 71, CopyObject = 83, SampledImage = 86,
    SampleImplicit = 87, SampleExplicit = 88, SampleProjImplicit = 91, SampleProjExplicit = 92,
    ImageFetch = 95, ImageGather = 96, ImageRead = 98, Image = 100, Bitcast = 124, Select = 169,
    Phi = 245, ReturnValue = 254, SparseSampleImplicit = 305, SparseDrefGather = 315,
};

struct Resource {
    uint32_t type, scalar, image, sampled;
};

// Type keys contain the opcode and operands without the result ID. Reuse declarations even when
// an existing integer texture or texel type occurs later in the module than the float sampler.
struct Types {
    std::map<uint32_t, Words> by_id;
    std::map<Words, uint32_t> ids;
    Words extra;
    uint32_t bound = 0;

    void add(const uint32_t* p, uint32_t op, uint32_t n) {
        Words t{op};
        t.insert(t.end(), p + 2, p + n);
        by_id.emplace(p[1], t);
        ids.emplace(std::move(t), p[1]);
    }

    const Words* find(uint32_t id, uint32_t op) const {
        const auto it = by_id.find(id);
        return it != by_id.end() && it->second[0] == op ? &it->second : nullptr;
    }

    uint32_t get(const Words& t) {
        auto [it, inserted] = ids.try_emplace(t, bound);
        if (inserted) {
            const uint32_t n = static_cast<uint32_t>(t.size() + 1);
            extra.insert(extra.end(), {(n << 16) | t[0], bound++});
            extra.insert(extra.end(), t.begin() + 1, t.end());
        }
        return it->second;
    }

    bool float32(uint32_t id) const {
        const auto* t = find(id, TypeFloat);
        return t && (*t)[1] == 32;
    }

    bool sampler(uint32_t id, uint32_t sign, Resource& resource) {
        const auto* ptr = find(id, TypePointer);
        if (!ptr || (*ptr)[1] != kUniformConstant) { return false; }
        const auto* sampled = find((*ptr)[2], TypeSampledImage);
        if (!sampled) { return false; }
        const auto* image = find((*sampled)[1], TypeImage);
        // Only ordinary float TEX samplers. Preserve shadow, integer and non-TEX resources.
        if (!image || !float32((*image)[1]) || (*image)[2] > 3 || (*image)[3] != 0 ||
            (*image)[6] != 1 || (*image)[7] != 0) { return false; }
        Words variant = *image;
        resource.scalar = variant[1] = get({TypeInt, 32, sign});
        resource.image = get(variant);
        resource.sampled = get({TypeSampledImage, resource.image});
        resource.type = get({TypePointer, kUniformConstant, resource.sampled});
        return true;
    }

    uint32_t texel(uint32_t id, uint32_t scalar) {
        if (float32(id)) { return scalar; }
        const auto* t = find(id, TypeVector);
        if (!t || !float32((*t)[1]) || (*t)[2] < 2 || (*t)[2] > 4) { return 0; }
        return get({TypeVector, scalar, (*t)[2]});
    }
};

bool fail(std::string& error, const char* message) {
    error = message;
    return false;
}

bool reads_texel(uint32_t op) {
    return op == SampleImplicit || op == SampleExplicit || op == SampleProjImplicit ||
           op == SampleProjExplicit || op == ImageFetch || op == ImageGather || op == ImageRead;
}

} // namespace

bool specialize_sampled(const Words& source, uint32_t integer_mask, uint32_t signed_mask,
                        Words& out, std::string& error) {
    out.clear();
    if (!integer_mask) { return true; }
    if (source.size() < 5 || source[0] != kMagic || !source[3] || source[3] > kMaxBound) {
        return fail(error, "invalid SPIR-V header");
    }
    Types types;
    types.bound = source[3];
    std::map<uint32_t, uint32_t> bindings;
    size_t first_function = source.size();
    for (size_t i = 5; i < source.size();) {
        const auto* p = source.data() + i;
        const uint32_t op = p[0] & 0xffff, n = p[0] >> 16;
        if (!n || n > source.size() - i) { return fail(error, "invalid SPIR-V instruction length"); }
        if (op == Function && first_function == source.size()) { first_function = i; }
        if (op == Decorate && n == 4 && p[2] == kBinding) {
            const uint32_t slot = p[3] - kTextureBase;
            if (slot < 32 && (integer_mask & (1u << slot))) { bindings[p[1]] = (signed_mask >> slot) & 1; }
        }
        if (((op == TypeFloat || op == TypeSampledImage) && n == 3) ||
            ((op == TypeInt || op == TypeVector || op == TypePointer) && n == 4) || (op == TypeImage && n == 9)) {
            types.add(p, op, n);
        }
        i += n;
    }
    if (bindings.empty()) { return true; }
    if (first_function == source.size()) { return fail(error, "SPIR-V module has no function"); }

    // Keep variable IDs for entry points and decorations. Only values derived from a selected
    // variable change type, even if multiple bindings originally shared the same sampler type.
    std::map<uint32_t, Resource> resources;
    Words globals, functions;
    Words module(source.begin(), source.begin() + 5);
    for (size_t i = 5; i < source.size();) {
        const auto* p = source.data() + i;
        const uint32_t op = p[0] & 0xffff, n = p[0] >> 16;
        i += n;
        if (i <= first_function) {
            Resource r{};
            if (op == Variable && n >= 4 && p[3] == kUniformConstant && bindings.contains(p[2]) &&
                types.sampler(p[1], bindings.at(p[2]), r)) {
                if (n != 4) { return fail(error, "unsupported SPIR-V sampler initializer"); }
                resources.emplace(p[2], r);
                globals.insert(globals.end(), {p[0], r.type, p[2], kUniformConstant});
            } else {
                module.insert(module.end(), p, p + n);
            }
            continue;
        }
        if (resources.empty()) { return true; }
        const auto it = n >= 4 ? resources.find(p[3]) : resources.end();
        if (it != resources.end() && (op == Load || op == Image || op == SampledImage || op == CopyObject)) {
            Resource r = it->second;
            if (op == Image) { r.type = r.image; }
            if (op == Load || op == SampledImage) { r.type = r.sampled; }
            resources.emplace(p[2], r);
            functions.insert(functions.end(), {p[0], r.type});
            functions.insert(functions.end(), p + 2, p + n);
        } else if (it != resources.end() && reads_texel(op)) {
            const auto type = types.texel(p[1], it->second.scalar);
            if (!type) { return fail(error, "unsupported SPIR-V texel result type"); }
            // Preserve raw register bits and the original result ID for all downstream operations.
            const auto id = types.bound++;
            functions.insert(functions.end(), {p[0], type, id});
            functions.insert(functions.end(), p + 3, p + n);
            functions.insert(functions.end(), {(4u << 16) | Bitcast, p[1], p[2], id});
        } else {
            // Size, level, sample count and LOD queries retain their declared result type.
            // Reject pointer escapes and unsupported reads rather than emitting a mixed-type graph.
            if (it != resources.end() && ((op > SampleExplicit && op < ImageRead) ||
                (op >= SparseSampleImplicit && op <= SparseDrefGather) || op == AccessChain ||
                op == InBoundsAccessChain || op == PtrAccessChain || op == InBoundsPtrAccessChain)) {
                return fail(error, "unsupported SPIR-V sampler operation");
            }
            if (op == FunctionCall || op == Phi || op == Select || op == ReturnValue) {
                for (uint32_t j = op == ReturnValue ? 1 : op == Phi ? 3 : 4; j < n; ++j) {
                    if (resources.contains(p[j])) { return fail(error, "unsupported SPIR-V sampler use"); }
                }
            }
            functions.insert(functions.end(), p, p + n);
        }
        if (types.bound > kMaxBound) { return fail(error, "SPIR-V sampler ID limit exceeded"); }
    }
    module[3] = types.bound;
    module.insert(module.end(), types.extra.begin(), types.extra.end());
    module.insert(module.end(), globals.begin(), globals.end());
    module.insert(module.end(), functions.begin(), functions.end());
    out = std::move(module);
    return true;
}

} // namespace asagiri_vk
