// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright 2026 the NXAevora contributors
//
// Adapted from ScarletNX engine/tests/support/{astc,etc2}.c, GPL-3.0-or-later.
// Copyright 2026 the ScarletNX contributors
// This port adds checked spans, clips partial edge blocks and only decodes RGBA8 output.
//
// ASTC ported from Eden (src/video_core/textures/astc.cpp, astc.h).
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-FileCopyrightText: Copyright 2018 yuzu Emulator Project
// SPDX-FileCopyrightText: 2016 The University of North Carolina at Chapel Hill
// FasTC's decoder (http://gamma.cs.unc.edu/FasTC/) is under Apache-2.0.

#include "texture_decode.h"

#include "blocklinear.h"

#include <algorithm>
#include <bit>
#include <cstring>

namespace asagiri_tex {
namespace {

using u8 = uint8_t;
using u32 = uint32_t;
using u64 = uint64_t;

// ASTC LDR. Integer interpolation rounds UNORM16 to the nearest byte.
// HDR partitions and invalid block encodings use the LDR profile's error color.
/* a little-endian bit stream over one 16 byte block: bits past the end read as zero */
typedef struct {
    const u8* data;
    u32 pos;
} BitIn;

static u32 bits_read(BitIn* s, u32 n) {
    u32 r = 0, i;
    for (i = 0; i < n; i++, s->pos++)
        if (s->pos < 128) r |= (u32)((s->data[s->pos >> 3] >> (s->pos & 7)) & 1) << i;
    return r;
}

/* writes n bits at the stream's position into a zeroed 16 byte buffer */
static void bits_write(u8* data, u32* pos, u32 v, u32 n) {
    u32 i;
    for (i = 0; i < n && *pos < 128; i++, (*pos)++)
        if ((v >> i) & 1) data[*pos >> 3] |= (u8)(1u << (*pos & 7));
}

enum { ISE_BITS, ISE_QUINT, ISE_TRIT };

/* one value of a bounded integer sequence */
typedef struct {
    u32 encoding, num_bits, bit_value, tq; /* tq: the trit or quint */
} IseValue;

/* enough for 64 weights or 32 color values, and the last trit or quint block's spare values */
constexpr u32 ISE_MAX = 72;

typedef struct {
    IseValue v[ISE_MAX];
    u32 n;
} IseList;

/* the encoding of a sequence whose values are at most max_value */
static IseValue ise_encoding(u32 max_value) {
    IseValue e;
    std::memset(&e, 0, sizeof e);
    while (max_value > 0) {
        u32 check = max_value + 1;
        if (!(check & (check - 1))) {
            e.encoding = ISE_BITS;
            e.num_bits = std::popcount(max_value);
            return e;
        }
        if (check % 3 == 0 && !((check / 3) & ((check / 3) - 1))) {
            e.encoding = ISE_TRIT;
            e.num_bits = std::popcount(check / 3 - 1);
            return e;
        }
        if (check % 5 == 0 && !((check / 5) & ((check / 5) - 1))) {
            e.encoding = ISE_QUINT;
            e.num_bits = std::popcount(check / 5 - 1);
            return e;
        }
        max_value--;
    }
    return e;
}

static u32 ise_bit_length(IseValue e, u32 n) {
    u32 total = e.num_bits * n;
    if (e.encoding == ISE_TRIT)
        total += (n * 8 + 4) / 5;
    else if (e.encoding == ISE_QUINT)
        total += (n * 7 + 2) / 3;
    return total;
}

static void ise_push(IseList* l, u32 encoding, u32 num_bits, u32 bit_value, u32 tq) {
    if (l->n >= ISE_MAX) return;
    l->v[l->n].encoding = encoding;
    l->v[l->n].num_bits = num_bits;
    l->v[l->n].bit_value = bit_value;
    l->v[l->n].tq = tq;
    l->n++;
}

static u32 bit(u32 v, u32 pos) { return (v >> pos) & 1; }
static u32 field(u32 v, u32 start, u32 end) { return (v >> start) & ((1u << (end - start + 1)) - 1); }

/* five values from a trit block (the ASTC specification's integer sequence encoding) */
static void decode_trit_block(BitIn* s, IseList* l, u32 nb) {
    u32 m[5], t[5], T, C, i;
    m[0] = bits_read(s, nb);
    T = bits_read(s, 2);
    m[1] = bits_read(s, nb);
    T |= bits_read(s, 2) << 2;
    m[2] = bits_read(s, nb);
    T |= bits_read(s, 1) << 4;
    m[3] = bits_read(s, nb);
    T |= bits_read(s, 2) << 5;
    m[4] = bits_read(s, nb);
    T |= bits_read(s, 1) << 7;
    if (field(T, 2, 4) == 7) {
        C = (field(T, 5, 7) << 2) | field(T, 0, 1);
        t[4] = t[3] = 2;
    } else {
        C = field(T, 0, 4);
        if (field(T, 5, 6) == 3) {
            t[4] = 2;
            t[3] = bit(T, 7);
        } else {
            t[4] = bit(T, 7);
            t[3] = field(T, 5, 6);
        }
    }
    if (field(C, 0, 1) == 3) {
        t[2] = 2;
        t[1] = bit(C, 4);
        t[0] = (bit(C, 3) << 1) | (bit(C, 2) & ~bit(C, 3) & 1);
    } else if (field(C, 2, 3) == 3) {
        t[2] = 2;
        t[1] = 2;
        t[0] = field(C, 0, 1);
    } else {
        t[2] = bit(C, 4);
        t[1] = field(C, 2, 3);
        t[0] = (bit(C, 1) << 1) | (bit(C, 0) & ~bit(C, 1) & 1);
    }
    for (i = 0; i < 5; i++) ise_push(l, ISE_TRIT, nb, m[i], t[i]);
}

/* three values from a quint block */
static void decode_quint_block(BitIn* s, IseList* l, u32 nb) {
    u32 m[3], q[3], Q, C, i;
    m[0] = bits_read(s, nb);
    Q = bits_read(s, 3);
    m[1] = bits_read(s, nb);
    Q |= bits_read(s, 2) << 3;
    m[2] = bits_read(s, nb);
    Q |= bits_read(s, 2) << 5;
    if (field(Q, 1, 2) == 3 && field(Q, 5, 6) == 0) {
        q[0] = q[1] = 4;
        q[2] = (bit(Q, 0) << 2) | ((bit(Q, 4) & ~bit(Q, 0) & 1) << 1) | (bit(Q, 3) & ~bit(Q, 0) & 1);
    } else {
        if (field(Q, 1, 2) == 3) {
            q[2] = 4;
            C = (field(Q, 3, 4) << 3) | ((~field(Q, 5, 6) & 3) << 1) | bit(Q, 0);
        } else {
            q[2] = field(Q, 5, 6);
            C = field(Q, 0, 4);
        }
        if (field(C, 0, 2) == 5) {
            q[1] = 4;
            q[0] = field(C, 3, 4);
        } else {
            q[1] = field(C, 3, 4);
            q[0] = field(C, 0, 2);
        }
    }
    for (i = 0; i < 3; i++) ise_push(l, ISE_QUINT, nb, m[i], q[i]);
}

static void decode_integer_sequence(IseList* l, BitIn* s, u32 max_range, u32 count) {
    IseValue e = ise_encoding(max_range);
    u32 decoded = 0;
    l->n = 0;
    while (decoded < count) {
        if (e.encoding == ISE_QUINT) {
            decode_quint_block(s, l, e.num_bits);
            decoded += 3;
        } else if (e.encoding == ISE_TRIT) {
            decode_trit_block(s, l, e.num_bits);
            decoded += 5;
        } else {
            ise_push(l, ISE_BITS, e.num_bits, bits_read(s, e.num_bits), 0);
            decoded++;
        }
    }
}

/* the low num_bits of v repeated down from bit to_bit - 1 */
static u32 replicate(u32 v, u32 num_bits, u32 to_bit) {
    u32 res, reslen;
    if (num_bits == 0 || to_bit == 0) return 0;
    v &= (1u << num_bits) - 1;
    res = v;
    reslen = num_bits;
    while (reslen < to_bit) {
        u32 comp = 0;
        if (num_bits > to_bit - reslen) {
            u32 newshift = to_bit - reslen;
            comp = num_bits - newshift;
            num_bits = newshift;
        }
        res = (res << num_bits) | (v >> comp);
        reslen += num_bits;
    }
    return res;
}

typedef struct {
    u32 width, height; /* the weight grid */
    u32 max_weight;
    int dual_plane, error, void_extent_ldr, void_extent_hdr;
} WeightParams;

static u32 weight_count(const WeightParams* p) { return p->width * p->height * (p->dual_plane ? 2 : 1); }

static WeightParams decode_block_info(BitIn* s) {
    static const u32 low_weights[6] = {1, 2, 3, 4, 5, 7}, high_weights[6] = {9, 11, 15, 19, 23, 31};
    WeightParams p;
    u32 mode = bits_read(s, 11), layout, R, A, B;
    std::memset(&p, 0, sizeof p);
    if ((mode & 0x1FF) == 0x1FC) {
        if (mode & 0x200)
            p.void_extent_hdr = 1;
        else
            p.void_extent_ldr = 1;
        /* the two bits after it must be one */
        if (!(mode & 0x400) || !bits_read(s, 1)) p.error = 1;
        return p;
    }
    if ((mode & 0xF) == 0 || ((mode & 0x3) == 0 && (mode & 0x1C0) == 0x1C0)) {
        p.error = 1;
        return p;
    }
    /* the block mode layouts, in the ASTC specification's table order */
    if (mode & 0x3)
        layout = mode & 0x8 ? (mode & 0x4 ? (mode & 0x100 ? 4 : 3) : 2) : (mode & 0x4 ? 1 : 0);
    else
        layout = mode & 0x100 ? (mode & 0x80 ? (mode & 0x20 ? 8 : 7) : 9) : (mode & 0x80 ? 6 : 5);
    R = (mode >> 4) & 1;
    R |= layout < 5 ? (mode & 0x3) << 1 : (mode & 0xC) >> 1;
    A = (mode >> 5) & 0x3;
    B = (mode >> 7) & 0x3;
    switch (layout) {
    case 0:
        p.width = B + 4;
        p.height = A + 2;
        break;
    case 1:
        p.width = B + 8;
        p.height = A + 2;
        break;
    case 2:
        p.width = A + 2;
        p.height = B + 8;
        break;
    case 3:
        p.width = A + 2;
        p.height = (B & 1) + 6;
        break;
    case 4:
        p.width = (B & 1) + 2;
        p.height = A + 2;
        break;
    case 5:
        p.width = 12;
        p.height = A + 2;
        break;
    case 6:
        p.width = A + 2;
        p.height = 12;
        break;
    case 7:
        p.width = 6;
        p.height = 10;
        break;
    case 8:
        p.width = 10;
        p.height = 6;
        break;
    default:
        p.width = A + 6;
        p.height = ((mode >> 9) & 0x3) + 6;
        break;
    }
    p.dual_plane = layout != 9 && (mode & 0x400);
    p.max_weight = layout != 9 && (mode & 0x200) ? high_weights[R - 2] : low_weights[R - 2];
    return p;
}

/* the color values of the block's partitions, unquantized to [0, 255] */
static void decode_color_values(u32 out[32], const u8 data[16], const u32 modes[4], u32 partitions, u32 color_bits) {
    IseList values;
    BitIn s;
    u8 bits[16];
    u32 count = 0, range = 256, out_idx = 0, i;
    for (i = 0; i < partitions; i++) count += ((modes[i] >> 2) + 1) << 1;
    /* the largest range whose values fit, then the smallest range with the same encoding */
    while (--range > 0) {
        IseValue e = ise_encoding(range);
        if (ise_bit_length(e, count) <= color_bits) {
            while (--range > 0) {
                IseValue other = ise_encoding(range);
                if (other.encoding != e.encoding || other.num_bits != e.num_bits) break;
            }
            range++;
            break;
        }
    }
    /* bits past the sequence's length read as zero (the encoder may leave anything there): Eden decodes the
       last trit or quint block's spare values from them, which can change the values that are used */
    std::memcpy(bits, data, sizeof bits);
    for (i = ise_bit_length(ise_encoding(range), count); i < 128; i++) bits[i >> 3] &= (u8)~(1u << (i & 7));
    s.data = bits;
    s.pos = 0;
    decode_integer_sequence(&values, &s, range, count);
    for (i = 0; i < values.n && out_idx < count; i++) {
        const IseValue* v = &values.v[i];
        u32 bitval = v->bit_value, A = (bitval & 1) * 0x1FF, B = 0, C = 0, D = v->tq, T;
        if (v->encoding == ISE_BITS) {
            out[out_idx++] = replicate(bitval, v->num_bits, 8);
            continue;
        }
        if (v->encoding == ISE_TRIT) {
            switch (v->num_bits) {
            case 1:
                C = 204;
                break;
            case 2:
                C = 93;
                T = (bitval >> 1) & 1; /* B = b000b0bb0 */
                B = (T << 8) | (T << 4) | (T << 2) | (T << 1);
                break;
            case 3:
                C = 44;
                T = (bitval >> 1) & 3; /* B = cb000cbcb */
                B = (T << 7) | (T << 2) | T;
                break;
            case 4:
                C = 22;
                T = (bitval >> 1) & 7; /* B = dcb000dcb */
                B = (T << 6) | T;
                break;
            case 5:
                C = 11;
                T = (bitval >> 1) & 0xF; /* B = edcb000ed */
                B = (T << 5) | (T >> 2);
                break;
            case 6:
                C = 5;
                T = (bitval >> 1) & 0x1F; /* B = fedcb000f */
                B = (T << 4) | (T >> 4);
                break;
            }
        } else {
            switch (v->num_bits) {
            case 1:
                C = 113;
                break;
            case 2:
                C = 54;
                T = (bitval >> 1) & 1; /* B = b0000bb00 */
                B = (T << 8) | (T << 3) | (T << 2);
                break;
            case 3:
                C = 26;
                T = (bitval >> 1) & 3; /* B = cb0000cbc */
                B = (T << 7) | (T << 1) | (T >> 1);
                break;
            case 4:
                C = 13;
                T = (bitval >> 1) & 7; /* B = dcb0000dc */
                B = (T << 6) | (T >> 1);
                break;
            case 5:
                C = 6;
                T = (bitval >> 1) & 0xF; /* B = edcb0000e */
                B = (T << 5) | (T >> 3);
                break;
            }
        }
        T = (D * C + B) ^ A;
        out[out_idx++] = (A & 0x80) | (T >> 2);
    }
}

/* a weight to [0, 64] */
static u32 unquantize_weight(const IseValue* v) {
    u32 bitval = v->bit_value, A = (bitval & 1) * 0x7F, B = 0, C = 0, D = v->tq, b, result;
    if (v->encoding == ISE_BITS) {
        result = replicate(bitval, v->num_bits, 6);
    } else if (v->num_bits == 0) {
        static const u32 trits[3] = {0, 32, 63}, quints[5] = {0, 16, 32, 47, 63};
        result = v->encoding == ISE_TRIT ? trits[D] : quints[D];
    } else {
        if (v->encoding == ISE_TRIT) {
            switch (v->num_bits) {
            case 1:
                C = 50;
                break;
            case 2:
                C = 23;
                b = (bitval >> 1) & 1;
                B = (b << 6) | (b << 2) | b;
                break;
            case 3:
                C = 11;
                b = (bitval >> 1) & 3;
                B = (b << 5) | b;
                break;
            }
        } else if (v->num_bits == 1) {
            C = 28;
        } else {
            C = 13;
            b = (bitval >> 1) & 1;
            B = (b << 6) | (b << 1);
        }
        result = (A & 0x20) | (((D * C + B) ^ A) >> 2);
    }
    return result > 32 ? result + 1 : result;
}

/* the weight grid unquantized and infilled to every texel of the block, per plane */
static void unquantize_weights(u32 out[2][144], const IseList* weights, const WeightParams* p, u32 bw, u32 bh) {
    u32 grid[2][64], area = p->width * p->height, planes = p->dual_plane ? 2 : 1, n = 0, i;
    u32 Ds = (1024 + bw / 2) / (bw - 1), Dt = (1024 + bh / 2) / (bh - 1), plane, s, t;
    std::memset(grid, 0, sizeof grid);
    for (i = 0; i + planes <= weights->n && n < area; i += planes, n++) {
        grid[0][n] = unquantize_weight(&weights->v[i]);
        if (planes == 2) grid[1][n] = unquantize_weight(&weights->v[i + 1]);
    }
    for (plane = 0; plane < planes; plane++)
        for (t = 0; t < bh; t++)
            for (s = 0; s < bw; s++) {
                u32 gs = (Ds * s * (p->width - 1) + 32) >> 6, gt = (Dt * t * (p->height - 1) + 32) >> 6;
                u32 js = gs >> 4, fs = gs & 0xF, jt = gt >> 4, ft = gt & 0xF;
                u32 w11 = (fs * ft + 8) >> 4, w10 = ft - w11, w01 = fs - w11, w00 = 16 - fs - ft + w11;
                u32 v0 = js + jt * p->width;
                u32 p00 = v0 < area ? grid[plane][v0] : 0;
                u32 p01 = v0 + 1 < area ? grid[plane][v0 + 1] : 0;
                u32 p10 = v0 + p->width < area ? grid[plane][v0 + p->width] : 0;
                u32 p11 = v0 + p->width + 1 < area ? grid[plane][v0 + p->width + 1] : 0;
                out[plane][t * bw + s] = (p00 * w00 + p01 * w01 + p10 * w10 + p11 * w11 + 8) >> 4;
            }
}

/* moves a bit from b to a, a becoming a signed 6 bit value */
static void bit_transfer_signed(int* a, int* b) {
    *b >>= 1;
    *b |= *a & 0x80;
    *a >>= 1;
    *a &= 0x3F;
    if (*a & 0x20) *a -= 0x40;
}

/* the partition of texel (x, y) */
static u32 select_partition(u32 seed, u32 x, u32 y, u32 count, int small_block) {
    u32 rnum, sd[8], sh1, sh2, a, b, c, d, i;
    if (count == 1) return 0;
    if (small_block) {
        x <<= 1;
        y <<= 1;
    }
    seed += (count - 1) * 1024;
    rnum = seed;
    rnum ^= rnum >> 15;
    rnum -= rnum << 17;
    rnum += rnum << 7;
    rnum += rnum << 4;
    rnum ^= rnum >> 5;
    rnum += rnum << 16;
    rnum ^= rnum >> 7;
    rnum ^= rnum >> 3;
    rnum ^= rnum << 6;
    rnum ^= rnum >> 17;
    for (i = 0; i < 8; i++) {
        sd[i] = (rnum >> (i * 4)) & 0xF;
        sd[i] *= sd[i];
    }
    if (seed & 1) {
        sh1 = seed & 2 ? 4 : 5;
        sh2 = count == 3 ? 6 : 5;
    } else {
        sh1 = count == 3 ? 6 : 5;
        sh2 = seed & 2 ? 4 : 5;
    }
    for (i = 0; i < 8; i++) sd[i] >>= i & 1 ? sh2 : sh1;
    a = (sd[0] * x + sd[1] * y + (rnum >> 14)) & 0x3F;
    b = (sd[2] * x + sd[3] * y + (rnum >> 10)) & 0x3F;
    c = (sd[4] * x + sd[5] * y + (rnum >> 6)) & 0x3F;
    d = (sd[6] * x + sd[7] * y + (rnum >> 2)) & 0x3F;
    if (count < 4) d = 0;
    if (count < 3) c = 0;
    if (a >= b && a >= c && a >= d) return 0;
    if (b >= c && b >= d) return 1;
    if (c >= d) return 2;
    return 3;
}

static int is_hdr_mode(u32 cem) { return cem == 2 || cem == 3 || cem == 7 || cem == 11 || cem == 14 || cem == 15; }

static int clamp_i(int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; }

static void set4(int e[4], int a, int r, int g, int b) {
    e[0] = a;
    e[1] = r;
    e[2] = g;
    e[3] = b;
}

/* blue contraction: more precision for blue */
static void blue_contract(int e[4], int a, int r, int g, int b) { set4(e, a, (r + b) >> 1, (g + b) >> 1, b); }

static void clamp_byte(int e[4]) {
    u32 i;
    for (i = 0; i < 4; i++) e[i] = clamp_i(e[i], 0, 255);
}

/* the two 8 bit endpoints of an LDR partition, in A, R, G, B order. vals advances past the color values the mode
   takes, an HDR mode's too */
static void compute_endpoints(int e0[4], int e1[4], const u32** vals, u32 cem) {
    static const u32 counts[16] = {2, 2, 2, 2, 4, 4, 4, 4, 6, 6, 6, 6, 8, 8, 8, 8};
    u32 u[8], i;
    int v[8];
    for (i = 0; i < counts[cem]; i++) {
        u[i] = (*vals)[i];
        v[i] = (int)u[i];
    }
    *vals += counts[cem];
    switch (cem) {
    case 0:
        set4(e0, 0xFF, v[0], v[0], v[0]);
        set4(e1, 0xFF, v[1], v[1], v[1]);
        break;
    case 1: {
        int l0 = (int)((u[0] >> 2) | (u[1] & 0xC0)), l1 = l0 + (int)(u[1] & 0x3F);
        if (l1 > 0xFF) l1 = 0xFF;
        set4(e0, 0xFF, l0, l0, l0);
        set4(e1, 0xFF, l1, l1, l1);
        break;
    }
    case 4:
        set4(e0, v[2], v[0], v[0], v[0]);
        set4(e1, v[3], v[1], v[1], v[1]);
        break;
    case 5:
        bit_transfer_signed(&v[1], &v[0]);
        bit_transfer_signed(&v[3], &v[2]);
        set4(e0, v[2], v[0], v[0], v[0]);
        set4(e1, v[2] + v[3], v[0] + v[1], v[0] + v[1], v[0] + v[1]);
        clamp_byte(e0);
        clamp_byte(e1);
        break;
    case 6:
        set4(e0, 0xFF, v[0] * v[3] >> 8, v[1] * v[3] >> 8, v[2] * v[3] >> 8);
        set4(e1, 0xFF, v[0], v[1], v[2]);
        break;
    case 8:
        if (v[1] + v[3] + v[5] >= v[0] + v[2] + v[4]) {
            set4(e0, 0xFF, v[0], v[2], v[4]);
            set4(e1, 0xFF, v[1], v[3], v[5]);
        } else {
            blue_contract(e0, 0xFF, v[1], v[3], v[5]);
            blue_contract(e1, 0xFF, v[0], v[2], v[4]);
        }
        break;
    case 9:
        bit_transfer_signed(&v[1], &v[0]);
        bit_transfer_signed(&v[3], &v[2]);
        bit_transfer_signed(&v[5], &v[4]);
        if (v[1] + v[3] + v[5] >= 0) {
            set4(e0, 0xFF, v[0], v[2], v[4]);
            set4(e1, 0xFF, v[0] + v[1], v[2] + v[3], v[4] + v[5]);
        } else {
            blue_contract(e0, 0xFF, v[0] + v[1], v[2] + v[3], v[4] + v[5]);
            blue_contract(e1, 0xFF, v[0], v[2], v[4]);
        }
        clamp_byte(e0);
        clamp_byte(e1);
        break;
    case 10:
        set4(e0, v[4], v[0] * v[3] >> 8, v[1] * v[3] >> 8, v[2] * v[3] >> 8);
        set4(e1, v[5], v[0], v[1], v[2]);
        break;
    case 12:
        if (v[1] + v[3] + v[5] >= v[0] + v[2] + v[4]) {
            set4(e0, v[6], v[0], v[2], v[4]);
            set4(e1, v[7], v[1], v[3], v[5]);
        } else {
            blue_contract(e0, v[7], v[1], v[3], v[5]);
            blue_contract(e1, v[6], v[0], v[2], v[4]);
        }
        break;
    case 13:
        bit_transfer_signed(&v[1], &v[0]);
        bit_transfer_signed(&v[3], &v[2]);
        bit_transfer_signed(&v[5], &v[4]);
        bit_transfer_signed(&v[7], &v[6]);
        if (v[1] + v[3] + v[5] >= 0) {
            set4(e0, v[6], v[0], v[2], v[4]);
            set4(e1, v[7] + v[6], v[0] + v[1], v[2] + v[3], v[4] + v[5]);
        } else {
            blue_contract(e0, v[6] + v[7], v[0] + v[1], v[2] + v[3], v[4] + v[5]);
            blue_contract(e1, v[6], v[0], v[2], v[4]);
        }
        clamp_byte(e0);
        clamp_byte(e1);
        break;
    default:
        /* HDR modes 2, 3, 7, 11, 14 and 15: the error color on the partition's texels, as in the LDR profile */
        break;
    }
}

/* a UNORM16 value to 8 bits, rounded to nearest (astc_decode.glsl's Unorm16To8, which has no division) */
static u32 unorm16_to_8(u32 c) { return (c * 255 + 32767) / 65535; }

static u32 pack(u32 a, u32 r, u32 g, u32 b) { return r | g << 8 | b << 16 | a << 24; }

/* the LDR profile's error color, opaque magenta: illegal blocks, HDR void extents and the texels of HDR
   partitions */
constexpr u32 ERROR_COLOR = 0xFFFF00FFu;

static void fill(u32 out[144], u32 n, u32 rgba) {
    u32 i;
    for (i = 0; i < n; i++) out[i] = rgba;
}

/* one block to bw x bh texels, packed as astc.comp packs them (R in the low byte); errors are ERROR_COLOR.
   srgb selects the specification's sRGB decode mode for R, G and B: the LDR endpoints expand to 16 bits as
   (e << 8) | 0x80 instead of by bit replication, and the top 8 bits of the result are the decoded value (also
   those of a void extent's color). Alpha decodes the same in both modes */
static void decompress_block(const u8 in[16], u32 bw, u32 bh, int srgb, u32 out[144]) {
    BitIn strm;
    WeightParams wp;
    IseList weights;
    u32 partitions, partition_index = 0, cem[4] = {0, 0, 0, 0}, base_cem = 0, base_mode, weight_bits;
    u32 extra_cem_bits = 0, plane_bits, color_bits, plane_idx, color_values[32], i, j, c, pos = 0;
    u32 weight_grid[2][144];
    int remaining, endpoints[4][2][4];
    u8 color_data[16], weight_data[16];
    const u32* vals;

    strm.data = in;
    strm.pos = 0;
    wp = decode_block_info(&strm);
    if (wp.error || wp.void_extent_hdr) {
        fill(out, bw * bh, ERROR_COLOR);
        return;
    }
    if (wp.void_extent_ldr) {
        u32 s_min, s_max, t_min, t_max, r, g, b, a;
        /* the extent's coordinates are not needed, but unless they are all ones the specification requires each
           minimum below its maximum, which Eden does not check */
        strm.pos = 12;
        s_min = bits_read(&strm, 13);
        s_max = bits_read(&strm, 13);
        t_min = bits_read(&strm, 13);
        t_max = bits_read(&strm, 13);
        if ((s_min & s_max & t_min & t_max) != 0x1FFF && (s_min >= s_max || t_min >= t_max)) {
            fill(out, bw * bh, ERROR_COLOR);
            return;
        }
        r = bits_read(&strm, 16);
        g = bits_read(&strm, 16);
        b = bits_read(&strm, 16);
        a = unorm16_to_8(bits_read(&strm, 16));
        if (srgb) {
            r >>= 8;
            g >>= 8;
            b >>= 8;
        } else {
            r = unorm16_to_8(r);
            g = unorm16_to_8(g);
            b = unorm16_to_8(b);
        }
        fill(out, bw * bh, pack(a, r, g, b));
        return;
    }
    if (wp.width > bw || wp.height > bh || weight_count(&wp) > 64) {
        fill(out, bw * bh, ERROR_COLOR);
        return;
    }
    partitions = bits_read(&strm, 2) + 1;
    if (partitions == 4 && wp.dual_plane) {
        fill(out, bw * bh, ERROR_COLOR);
        return;
    }
    if (partitions == 1) {
        cem[0] = bits_read(&strm, 4);
    } else {
        partition_index = bits_read(&strm, 10);
        base_cem = bits_read(&strm, 6);
    }
    base_mode = base_cem & 3;
    weight_bits = ise_bit_length(ise_encoding(wp.max_weight), weight_count(&wp));
    if (weight_bits < 24 || weight_bits > 96) {
        fill(out, bw * bh, ERROR_COLOR);
        return;
    }
    if (base_mode) extra_cem_bits = partitions * 3 - 4; /* 2, 5 or 8 */
    plane_bits = wp.dual_plane ? 2 : 0;
    remaining = 128 - (int)weight_bits - (int)strm.pos - (int)extra_cem_bits - (int)plane_bits;
    if (remaining < 0) {
        /* more weight and mode bits than the block holds: an error, as in astc.comp */
        fill(out, bw * bh, ERROR_COLOR);
        return;
    }
    color_bits = (u32)remaining;
    std::memset(color_data, 0, sizeof color_data);
    for (i = 0; i < color_bits; i += 8) {
        u32 nb = color_bits - i < 8 ? color_bits - i : 8;
        bits_write(color_data, &pos, bits_read(&strm, nb), nb);
    }
    plane_idx = bits_read(&strm, plane_bits);
    if (base_mode) {
        u32 bits = ((bits_read(&strm, extra_cem_bits) << 6) | base_cem) >> 2, C[4], M[4];
        for (i = 0; i < partitions; i++, bits >>= 1) C[i] = bits & 1;
        for (i = 0; i < partitions; i++, bits >>= 2) M[i] = bits & 3;
        for (i = 0; i < partitions; i++) cem[i] = ((base_mode - (C[i] ? 0 : 1)) << 2) | M[i];
    } else if (partitions > 1) {
        for (i = 0; i < partitions; i++) cem[i] = base_cem >> 2;
    }

    /* the specification's illegal encodings that Eden decodes anyway: more than 18 color values, or too few bits
       for them to have at least 6 levels */
    for (i = 0, j = 0; i < partitions; i++) j += ((cem[i] >> 2) + 1) << 1;
    if (j > 18 || ise_bit_length(ise_encoding(5), j) > color_bits) {
        fill(out, bw * bh, ERROR_COLOR);
        return;
    }
    decode_color_values(color_values, color_data, cem, partitions, color_bits);
    vals = color_values;
    for (i = 0; i < partitions; i++) compute_endpoints(endpoints[i][0], endpoints[i][1], &vals, cem[i]);

    /* the weights run from the top of the block down: reverse the bits, then clear those above the weights */
    for (i = 0; i < 16; i++) {
        u32 v = in[15 - i], r = 0, k;
        for (k = 0; k < 8; k++) r |= ((v >> k) & 1) << (7 - k);
        weight_data[i] = (u8)r;
    }
    i = (weight_bits >> 3) + 1;
    weight_data[i - 1] &= (u8)((1u << (weight_bits % 8)) - 1);
    if (i < 16) std::memset(weight_data + i, 0, 16 - i);
    strm.data = weight_data;
    strm.pos = 0;
    decode_integer_sequence(&weights, &strm, wp.max_weight, weight_count(&wp));
    unquantize_weights(weight_grid, &weights, &wp, bw, bh);

    for (j = 0; j < bh; j++)
        for (i = 0; i < bw; i++) {
            u32 part = select_partition(partition_index, i, j, partitions, bw * bh < 32), px[4];
            if (is_hdr_mode(cem[part])) {
                out[j * bw + i] = ERROR_COLOR;
                continue;
            }
            for (c = 0; c < 4; c++) {
                u32 plane = wp.dual_plane && ((plane_idx + 1) & 3) == c;
                u32 w = weight_grid[plane][j * bw + i];
                u32 C0 = (u32)endpoints[part][0][c], C1 = (u32)endpoints[part][1][c];
                if (srgb && c != 0) {
                    px[c] = (((C0 << 8) | 0x80) * (64 - w) + ((C1 << 8) | 0x80) * w + 32) / 64 >> 8;
                } else {
                    px[c] = unorm16_to_8((C0 * 0x101 * (64 - w) + C1 * 0x101 * w + 32) / 64);
                }
            }
            out[j * bw + i] = pack(px[0], px[1], px[2], px[3]);
        }
}

// ETC2 and EAC alpha follow the Khronos Data Format Specification. Selector order is column-major.
/* the ETC1 intensity modifiers, per table codeword, for pixel indices 0 to 3 */
static const int etc1_mod[8][4] = {{2, 8, -2, -8},     {5, 17, -5, -17},   {9, 29, -9, -29},     {13, 42, -13, -42},
                                   {18, 60, -18, -60}, {24, 80, -24, -80}, {33, 106, -33, -106}, {47, 183, -47, -183}};
/* the T and H modes' distances */
static const int etc2_dist[8] = {3, 6, 11, 16, 23, 32, 41, 64};
/* the EAC modifiers, per table index, for pixel indices 0 to 7 */
static const int eac_mod[16][8] = {
    {-3, -6, -9, -15, 2, 5, 8, 14}, {-3, -7, -10, -13, 2, 6, 9, 12}, {-2, -5, -8, -13, 1, 4, 7, 12},
    {-2, -4, -6, -13, 1, 3, 5, 12}, {-3, -6, -8, -12, 2, 5, 7, 11},  {-3, -7, -9, -11, 2, 6, 8, 10},
    {-4, -7, -8, -11, 3, 6, 7, 10}, {-3, -5, -8, -11, 2, 4, 7, 10},  {-2, -6, -8, -10, 1, 5, 7, 9},
    {-2, -5, -8, -10, 1, 4, 7, 9},  {-2, -4, -8, -10, 1, 3, 7, 9},   {-2, -5, -7, -10, 1, 4, 6, 9},
    {-3, -4, -7, -10, 2, 3, 6, 9},  {-1, -2, -3, -10, 0, 1, 2, 9},   {-4, -6, -8, -9, 3, 5, 7, 8},
    {-3, -5, -7, -9, 2, 4, 6, 8}};

static u32 bits(u64 v, int hi, int lo) { return (u32)((v >> lo) & ((1ull << (hi - lo + 1)) - 1)); }
static u64 be64(const u8* p) {
    u64 v = 0;
    for (int i = 0; i < 8; i++) v = v << 8 | p[i];
    return v;
}
static int ext4(u32 v) { return (int)(v << 4 | v); }
static int ext5(u32 v) { return (int)(v << 3 | v >> 2); }
static int ext6(u32 v) { return (int)(v << 2 | v >> 4); }
static int ext7(u32 v) { return (int)(v << 1 | v >> 6); }
static int sext3(u32 v) { return (v & 4) ? (int)v - 8 : (int)v; }

/* the pixel index (0 to 3) of pixel i from the block's low word: its MSB plane, then its LSB plane */
static int etc_index(u32 lo, int i) { return (int)(((lo >> (16 + i)) & 1) << 1 | ((lo >> i) & 1)); }

static void put(u8 out[16][4], int i, int r, int g, int b, int a) {
    out[i][0] = (u8)clamp_i(r, 0, 255);
    out[i][1] = (u8)clamp_i(g, 0, 255);
    out[i][2] = (u8)clamp_i(b, 0, 255);
    out[i][3] = (u8)a;
}

/* an ETC2 RGB block into out[pixel number], alpha 255. punch: ETC2_RGB_PTA, whose differential bit is the opaque bit:
   a block without it has a transparent index 2, and its differential modifiers for index 0 are 0 */
static void etc2_rgb_block(u64 b, int punch, u8 out[16][4]) {
    int diff = (int)bits(b, 33, 33), flip = (int)bits(b, 32, 32);
    int see_through = punch && !diff;
    u32 lo = (u32)b;
    int base[2][3], cw[2] = {(int)bits(b, 39, 37), (int)bits(b, 36, 34)};
    if (!punch && !diff) { /* individual: two 4 bit colors */
        base[0][0] = ext4(bits(b, 63, 60));
        base[1][0] = ext4(bits(b, 59, 56));
        base[0][1] = ext4(bits(b, 55, 52));
        base[1][1] = ext4(bits(b, 51, 48));
        base[0][2] = ext4(bits(b, 47, 44));
        base[1][2] = ext4(bits(b, 43, 40));
    } else { /* differential, unless the second color overflows: then T, H or planar */
        int r = (int)bits(b, 63, 59), g = (int)bits(b, 55, 51), bl = (int)bits(b, 47, 43);
        int dr = sext3(bits(b, 58, 56)), dg = sext3(bits(b, 50, 48)), db = sext3(bits(b, 42, 40));
        if (r + dr < 0 || r + dr > 31) { /* T */
            int c1[3] = {ext4(bits(b, 60, 59) << 2 | bits(b, 57, 56)), ext4(bits(b, 55, 52)), ext4(bits(b, 51, 48))};
            int c2[3] = {ext4(bits(b, 47, 44)), ext4(bits(b, 43, 40)), ext4(bits(b, 39, 36))};
            int d = etc2_dist[bits(b, 35, 34) << 1 | bits(b, 32, 32)];
            for (int i = 0; i < 16; i++) {
                int k = etc_index(lo, i);
                if (see_through && k == 2)
                    put(out, i, 0, 0, 0, 0);
                else if (k == 0)
                    put(out, i, c1[0], c1[1], c1[2], 255);
                else {
                    int m = k == 1 ? d : k == 3 ? -d : 0;
                    put(out, i, c2[0] + m, c2[1] + m, c2[2] + m, 255);
                }
            }
            return;
        }
        if (g + dg < 0 || g + dg > 31) { /* H */
            u32 r1 = bits(b, 62, 59), g1 = bits(b, 58, 56) << 1 | bits(b, 52, 52);
            u32 b1 = bits(b, 51, 51) << 3 | bits(b, 49, 47);
            u32 r2 = bits(b, 46, 43), g2 = bits(b, 42, 39), b2 = bits(b, 38, 35);
            /* the distance index's low bit is which base color is the larger */
            u32 da =
                bits(b, 34, 34) << 2 | bits(b, 32, 32) << 1 | ((r1 << 8 | g1 << 4 | b1) >= (r2 << 8 | g2 << 4 | b2));
            int d = etc2_dist[da];
            int c[2][3] = {{ext4(r1), ext4(g1), ext4(b1)}, {ext4(r2), ext4(g2), ext4(b2)}};
            for (int i = 0; i < 16; i++) {
                int k = etc_index(lo, i);
                if (see_through && k == 2) {
                    put(out, i, 0, 0, 0, 0);
                    continue;
                }
                int m = (k & 1) ? -d : d;
                put(out, i, c[k >> 1][0] + m, c[k >> 1][1] + m, c[k >> 1][2] + m, 255);
            }
            return;
        }
        if (bl + db < 0 || bl + db > 31) { /* planar: three colors at the corners, interpolated; always opaque */
            int o[3] = {ext6(bits(b, 62, 57)), ext7(bits(b, 56, 56) << 6 | bits(b, 54, 49)),
                        ext6(bits(b, 48, 48) << 5 | bits(b, 44, 43) << 3 | bits(b, 41, 39))};
            int h[3] = {ext6(bits(b, 38, 34) << 1 | bits(b, 32, 32)), ext7(bits(b, 31, 25)), ext6(bits(b, 24, 19))};
            int v[3] = {ext6(bits(b, 18, 13)), ext7(bits(b, 12, 6)), ext6(bits(b, 5, 0))};
            for (int x = 0; x < 4; x++)
                for (int y = 0; y < 4; y++) {
                    int px[3];
                    for (int c = 0; c < 3; c++) px[c] = (x * (h[c] - o[c]) + y * (v[c] - o[c]) + 4 * o[c] + 2) >> 2;
                    put(out, x * 4 + y, px[0], px[1], px[2], 255);
                }
            return;
        }
        base[0][0] = ext5((u32)r);
        base[1][0] = ext5((u32)(r + dr));
        base[0][1] = ext5((u32)g);
        base[1][1] = ext5((u32)(g + dg));
        base[0][2] = ext5((u32)bl);
        base[1][2] = ext5((u32)(bl + db));
    }
    for (int x = 0; x < 4; x++)
        for (int y = 0; y < 4; y++) {
            int i = x * 4 + y, k = etc_index(lo, i), s = flip ? y >= 2 : x >= 2;
            if (see_through && k == 2) {
                put(out, i, 0, 0, 0, 0);
                continue;
            }
            int m = see_through && k == 0 ? 0 : etc1_mod[cw[s]][k];
            put(out, i, base[s][0] + m, base[s][1] + m, base[s][2] + m, 255);
        }
}

/* an EAC block's pixel indices (0 to 7) and its fields */
static int eac_index(u64 b, int i) { return (int)((b >> (45 - 3 * i)) & 7); }

/* an 8 bit EAC alpha block (ETC2_RGBA) into out[i][3] */
static void eac_alpha_block(u64 b, u8 out[16][4]) {
    int base = (int)bits(b, 63, 56), mult = (int)bits(b, 55, 52), t = (int)bits(b, 51, 48);
    for (int i = 0; i < 16; i++) out[i][3] = (u8)clamp_i(base + eac_mod[t][eac_index(b, i)] * mult, 0, 255);
}

bool valid_footprint(const FormatInfo& format) {
    if (format.is_astc == format.is_etc) { return false; }
    if (format.is_etc) {
        return format.block_w == 4 && format.block_h == 4 &&
               (format.bytes_per_block == 8 || (format.bytes_per_block == 16 && !format.etc_punchthrough));
    }
    if (format.bytes_per_block != 16) { return false; }
    for (uint32_t code = 0x79; code <= 0x86; ++code) {
        const auto fp = map_nvn_format(code, true);
        if (format.block_w == fp.block_w && format.block_h == fp.block_h) { return true; }
    }
    return false;
}

} // namespace

bool decode_rgba8(const FormatInfo& format, uint32_t width, uint32_t height, std::span<const uint8_t> blocks,
                  std::span<uint8_t> rgba) {
    if (!width || !height || !valid_footprint(format) || uint64_t(width) * height > rgba.size() / 4) { return false; }
    const uint32_t bw = format.block_w, bh = format.block_h;
    const uint32_t cols = asagiri_bl::ceil_div(width, bw), rows = asagiri_bl::ceil_div(height, bh);
    if (uint64_t(cols) * rows > blocks.size() / format.bytes_per_block) { return false; }

    const uint8_t* src = blocks.data();
    for (uint32_t by = 0; by < rows; ++by) {
        for (uint32_t bx = 0; bx < cols; ++bx) {
            uint32_t astc[144];
            uint8_t etc[16][4];
            if (format.is_astc) {
                decompress_block(src, bw, bh, format.kind == FormatKind::Srgb, astc);
            } else {
                const bool alpha = format.bytes_per_block == 16;
                etc2_rgb_block(be64(src + (alpha ? 8 : 0)), format.etc_punchthrough, etc);
                if (alpha) { eac_alpha_block(be64(src), etc); }
            }
            src += format.bytes_per_block;
            const uint32_t w = std::min(bw, width - bx * bw);
            const uint32_t h = std::min(bh, height - by * bh);
            for (uint32_t y = 0; y < h; ++y) {
                auto* out = rgba.data() + 4 * (size_t(by * bh + y) * width + bx * bw);
                if (format.is_astc) {
                    static_assert(std::endian::native == std::endian::little);
                    std::memcpy(out, astc + y * bw, w * 4);
                } else {
                    for (uint32_t x = 0; x < w; ++x) { std::memcpy(out + 4 * x, etc[x * 4 + y], 4); }
                }
            }
        }
    }
    return true;
}

} // namespace asagiri_tex
