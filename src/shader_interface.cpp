// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
#include "shader_interface.h"

#include <algorithm>
#include <compare>
#include <map>
#include <set>
#include <utility>

namespace asagiri_vk {
namespace {

using Words = std::vector<uint32_t>;
constexpr uint32_t kMagic = 0x07230203, kMaxBound = 0x3fffff;
constexpr uint32_t kInput = 1, kOutput = 3, kLocation = 30, kIndex = 32;
enum Opcode : uint32_t {
    TypeInt = 21, TypeFloat = 22, TypeVector = 23, TypePointer = 32, Function = 54, FunctionCall = 57,
    Variable = 59, Load = 61, Store = 62, CopyMemory = 63, CopyMemorySized = 64, AccessChain = 65,
    InBoundsAccessChain = 66, PtrAccessChain = 67, InBoundsPtrAccessChain = 70, Decorate = 71,
    CopyObject = 83, Bitcast = 124, Select = 169, Phi = 245,
};

struct Type {
    uint32_t op, a, b;
    auto operator<=>(const Type&) const = default;
};

struct Pointer {
    uint32_t before, after, type, sign;
};

struct Types {
    std::map<uint32_t, Type> by_id;
    std::map<Type, uint32_t> ids;
    Words extra;
    uint32_t bound = 0;

    uint32_t get(Type t) {
        auto [it, inserted] = ids.try_emplace(t, bound);
        if (inserted) { extra.insert(extra.end(), {(4u << 16) | t.op, bound++, t.a, t.b}); }
        return it->second;
    }

    bool convert(uint32_t pointer, uint32_t storage, uint32_t sign, Pointer& result) {
        const auto ptr = by_id.find(pointer);
        if (ptr == by_id.end() || ptr->second.op != TypePointer || ptr->second.a != storage) { return false; }
        const uint32_t before = ptr->second.b;
        auto value = by_id.find(before);
        if (value == by_id.end()) { return false; }
        uint32_t lanes = 1;
        if (value->second.op == TypeVector) {
            lanes = value->second.b;
            value = by_id.find(value->second.a);
            if (lanes < 2 || lanes > 4 || value == by_id.end()) { return false; }
        }
        if ((value->second.op != TypeFloat && value->second.op != TypeInt) || value->second.a != 32) { return false; }
        uint32_t after = get({TypeInt, 32, sign});
        if (lanes != 1) { after = get({TypeVector, after, lanes}); }
        result = {before, after, get({TypePointer, storage, after}), sign};
        return true;
    }
};

bool fail(std::string& error, const char* message) {
    error = message;
    return false;
}

bool derived_pointer(uint32_t op) {
    return op == AccessChain || op == InBoundsAccessChain || op == PtrAccessChain ||
           op == InBoundsPtrAccessChain || op == CopyObject;
}

} // namespace

bool specialize_interface(const Words& source, bool vertex, uint32_t integer_mask, uint32_t signed_mask,
                          Words& out, std::string& error, bool dual_src) {
    out.clear();
    dual_src = dual_src && !vertex;
    if (!integer_mask && !dual_src) { return true; }
    if (source.size() < 5 || source[0] != kMagic || !source[3] || source[3] > kMaxBound) {
        return fail(error, "invalid SPIR-V header");
    }
    const uint32_t storage = vertex ? kInput : kOutput;
    Types types;
    types.bound = source[3];
    std::map<uint32_t, uint32_t> locations;
    std::set<uint32_t> outputs, secondary, indexed;
    size_t first_function = source.size();
    for (size_t i = 5; i < source.size();) {
        const auto* p = source.data() + i;
        const uint32_t op = p[0] & 0xffff, n = p[0] >> 16;
        if (!n || n > source.size() - i) { return fail(error, "invalid SPIR-V instruction length"); }
        if (op == Function && first_function == source.size()) { first_function = i; }
        if (dual_src) {
            if (op == Variable && n >= 4 && p[3] == kOutput) { outputs.insert(p[2]); }
            if (op == Decorate && n == 4) {
                if (p[2] == kLocation && p[3] == 1) { secondary.insert(p[1]); }
                if (p[2] == kIndex) { indexed.insert(p[1]); }
            }
        }
        if (op == Decorate && n == 4 && p[2] == kLocation && p[3] < 32 && (integer_mask & (1u << p[3]))) {
            locations[p[1]] = (signed_mask >> p[3]) & 1;
        }
        if ((op == TypeFloat && n == 3) || ((op == TypeInt || op == TypeVector || op == TypePointer) && n == 4)) {
            const Type t{op, p[2], n == 4 ? p[3] : 0};
            types.by_id.emplace(p[1], t);
            types.ids.emplace(t, p[1]);
        }
        i += n;
    }
    // Decorations precede variables. A varying can share the output's location.
    uint32_t dual_out = 0;
    for (auto id : secondary) {
        if (outputs.contains(id) && !indexed.contains(id)) {
            dual_out = id;
            break;
        }
    }
    if (!dual_out && locations.empty()) { return true; }
    if (first_function == source.size()) { return fail(error, "SPIR-V module has no function"); }

    // Keep every original variable ID for OpEntryPoint, debug names, locations and XFB decorations.
    // Move changed globals after all original types, including any later reusable integer types.
    std::map<uint32_t, Pointer> pointers;
    Words globals, functions;
    Words module(source.begin(), source.begin() + 5);
    for (size_t i = 5; i < source.size();) {
        const auto* p = source.data() + i;
        const uint32_t op = p[0] & 0xffff, n = p[0] >> 16;
        i += n;
        if (dual_out && op == Decorate && n == 4 && p[1] == dual_out && p[2] == kLocation && p[3] == 1) {
            module.insert(module.end(), {p[0], dual_out, kLocation, 0, (4u << 16) | Decorate, dual_out, kIndex, 1});
            continue;
        }
        if (op == Variable && n >= 4 && p[3] == storage && locations.contains(p[2])) {
            Pointer ptr{};
            if (!types.convert(p[1], storage, locations.at(p[2]), ptr)) {
                return fail(error, "unsupported SPIR-V interface variable type");
            }
            if (ptr.before != ptr.after) {
                if (n != 4) { return fail(error, "unsupported SPIR-V interface initializer"); }
                pointers.emplace(p[2], ptr);
                globals.insert(globals.end(), {p[0], ptr.type, p[2], storage});
                continue;
            }
        }
        if (i <= first_function) {
            module.insert(module.end(), p, p + n);
            continue;
        }
        if (pointers.empty()) {
            if (dual_out) {
                module.insert(module.end(), source.begin() + first_function, source.end());
                out = std::move(module);
            }
            return true;
        }
        if (derived_pointer(op) && n >= 4 && pointers.contains(p[3])) {
            Pointer ptr{};
            if (!types.convert(p[1], storage, pointers.at(p[3]).sign, ptr)) {
                return fail(error, "unsupported SPIR-V interface access chain");
            }
            pointers.emplace(p[2], ptr);
            functions.insert(functions.end(), {p[0], ptr.type});
            functions.insert(functions.end(), p + 2, p + n);
        } else if (op == Load && n >= 4 && pointers.contains(p[3])) {
            const auto& ptr = pointers.at(p[3]);
            if (p[1] != ptr.before) { return fail(error, "invalid SPIR-V interface load"); }
            const auto id = types.bound++;
            functions.insert(functions.end(), {p[0], ptr.after, id});
            functions.insert(functions.end(), p + 3, p + n);
            functions.insert(functions.end(), {(4u << 16) | Bitcast, ptr.before, p[2], id});
        } else if (op == Store && n >= 3 && pointers.contains(p[1])) {
            const auto& ptr = pointers.at(p[1]);
            const auto id = types.bound++;
            functions.insert(functions.end(), {(4u << 16) | Bitcast, ptr.after, id, p[2], p[0], p[1], id});
            functions.insert(functions.end(), p + 3, p + n);
        } else {
            // A pointer escaping into another function or merging with an unmodified pointer
            // would require changing other signatures or storage as well.
            const bool copy = op == CopyMemory || op == CopyMemorySized;
            if (copy || op == FunctionCall || op == Phi || op == Select) {
                const uint32_t first = copy ? 1 : op == Phi ? 3 : 4;
                const uint32_t last = copy ? std::min(n, 3u) : n;
                for (uint32_t j = first; j < last; ++j) {
                    if (pointers.contains(p[j])) { return fail(error, "unsupported SPIR-V interface pointer use"); }
                }
            }
            functions.insert(functions.end(), p, p + n);
        }
        if (types.bound > kMaxBound) { return fail(error, "SPIR-V interface ID limit exceeded"); }
    }
    module[3] = types.bound;
    module.insert(module.end(), types.extra.begin(), types.extra.end());
    module.insert(module.end(), globals.begin(), globals.end());
    module.insert(module.end(), functions.begin(), functions.end());
    out = std::move(module);
    return true;
}

} // namespace asagiri_vk
