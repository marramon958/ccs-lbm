/*
 * cellblock.h: the fixed-step cell block of CCS (design point
 * k = 11, N_C = 0, F = 8) for D2Q9, as host/device code.
 *
 * The nine g_q = h_q / w_q of a cell are integers k_q on the common step
 * 2^-E. The encoder is the hardware form of the constrained rounding
 * (hw/hw_ref.c, hw_enc_round): it is reproduced here bit for bit, with the
 * double-precision first rounding replaced by exact integer arithmetic so
 * that it runs on the CUDA integer units. Tested against hw/hw_ref.c by
 * test_cellblock.cpp (hw_ref.c is read, never modified).
 *
 * Packing of one cell (same bits as hw_pack, LSB first, 166 bits max):
 *   [3:0] w - 4, then k_q at [4 + q w +: w], w = 4..18.
 * The GPU layouts (tiles, typed widths) are in cellblock_tile.h.
 */
#ifndef LBMGPU_CELLBLOCK_H
#define LBMGPU_CELLBLOCK_H

#include "codec.h"

#define CB_Q 9
#define CB_KBITS 18          /* widest element */
#define CB_DIFF_INT 7        /* integer bits of the clamped differences */
#define CB_YI 20             /* integer bits of y */
#define CB_WORDS 6           /* 166-bit packed cell in 32-bit words */

/* D2Q9 in the order of lbm_mx.c; a = 36 w = {16, 4, 1} */
HD int cb_a(int q) { return q == 0 ? 16 : q < 5 ? 4 : 1; }
HD int cb_cx(int q) { return (q == 1 || q == 5 || q == 8) ? 1 : (q == 3 || q == 6 || q == 7) ? -1 : 0; }
HD int cb_cy(int q) { return (q == 2 || q == 5 || q == 6) ? 1 : (q == 4 || q == 7 || q == 8) ? -1 : 0; }

/* y0 = floor(g * 2^s + 1/2), exactly (hw_ref: floor(ldexp((double)g, s) + 0.5)).
   Returns 0 when |y0| >= ylim, or for inf/NaN. */
HD int cb_round_hu(float g, int s, int64_t ylim, int64_t *y0)
{
    uint32_t u = f2u(g);
    int ex = (int)((u >> 23) & 0xFF);
    if (ex == 0xFF) return 0;
    int64_t S = ex ? (int64_t)((u & 0x7FFFFFu) | 0x800000u) : (int64_t)(u & 0x7FFFFFu);
    int e = ex ? ex - 150 : -149;
    if (u >> 31) S = -S;
    int n = e + s + 1;                       /* g 2^(s+1) = S 2^n; y0 = floor((S 2^n + 1) / 2) */
    int64_t y;
    if (S == 0 || n <= -40) y = 0;           /* |g 2^s| < 2^-16: floor(x + 1/2) = 0 */
    else if (n >= 0) {
        if (n > 38) return 0;                /* |S 2^n| >= 2^38 > 2 ylim */
        y = (S * ((int64_t)1 << n) + 1) >> 1;
    } else
        y = (S + ((int64_t)1 << -n)) >> (1 - n);
    if (y >= ylim || y <= -ylim) return 0;
    *y0 = y;
    return 1;
}

HD int64_t cb_clampd(int64_t x, int F)
{
    int64_t m = ((int64_t)1 << (CB_DIFF_INT + F)) - 1;
    return x > m ? m : x < -m ? -m : x;
}

/* Encoder core, as hw_enc_round: 1 if the result fits in 18 bits. NC is a
   template parameter so that the design point (NC = 0) has no search.
   add (optional): integers added to the rounded centres y0 before the
   dither, in units of 2^-(E+F) (the body force in integers). */
template <int NC>
HD int cb_enc_round(const float g[CB_Q], int E, int F, const int32_t t[3], const uint32_t r[CB_Q],
                    int32_t k[CB_Q], const int32_t *add = nullptr)
{
    const int64_t one = (int64_t)1 << F, half = one >> 1;
    const int64_t lim = ((int64_t)1 << (CB_KBITS - 1)) - 1;
    /* floor(0.35 * 2^F + 0.5) without floating point: floor((7 * 2^F + 10) / 20) */
    const int64_t thr = (7 * one + 10) / 20;
    const int64_t ylim = (int64_t)1 << (CB_YI + F - 2);
    int64_t y[CB_Q], rn[5], alt[5], d[5];
    for (int q = 0; q < CB_Q; q++) {
        int64_t y0;
        if (!cb_round_hu(g[q], E + F, ylim, &y0)) return 0;
        if (add) y0 += add[q];
        y[q] = y0 + (int64_t)(r[q] & (uint32_t)(one - 1)) - half;
    }
    int el[5], ne = 0;
    for (int q = 0; q < 5; q++) {
        int64_t fl = y[q] >> F;
        rn[q] = (y[q] + half) >> F;
        alt[q] = rn[q] == fl ? rn[q] + 1 : rn[q] - 1;
        int64_t fr = y[q] - fl * one;
        d[q] = fr > half ? fr - half : half - fr;
        if (NC > 0 && d[q] < thr) el[ne++] = q;
    }
    if (NC > 0)
        for (int a = 1; a < ne; a++)
            for (int b = a; b > 0 && d[el[b]] < d[el[b - 1]]; b--) { int x = el[b]; el[b] = el[b - 1]; el[b - 1] = x; }
    const int nc = ne < NC ? ne : NC;
    int found = 0;
    int64_t best = INT64_MAX;
    for (int mask = 0; mask < (1 << nc); mask++) {
        int64_t kk[CB_Q], R0 = t[0], R1 = t[1], R2 = t[2], cost = 0;
        for (int q = 0; q < 5; q++) kk[q] = rn[q];
        for (int j = 0; j < nc; j++) if (mask >> j & 1) kk[el[j]] = alt[el[j]];
        for (int q = 0; q < 5; q++) {
            R0 -= cb_a(q) * kk[q]; R1 -= cb_a(q) * cb_cx(q) * kk[q]; R2 -= cb_a(q) * cb_cy(q) * kk[q];
            if (NC > 0) { int64_t e = cb_clampd(cb_a(q) * (kk[q] * one - y[q]), F); cost += e * e; }
        }
        int64_t P = (R0 + R1) / 2, Qv = (R0 + R2) / 2, Rr = (R0 - R1) / 2;
        int64_t b[4] = {y[5], Qv * one - y[6], y[7] - (Rr - Qv) * one, P * one - y[8]};
        int64_t p = (b[0] + b[1] + b[2] + b[3] + 2 * one) >> (F + 2);
        if (NC > 0)
            for (int i = 0; i < 4; i++) { int64_t e = cb_clampd(p * one - b[i], F); cost += e * e; }
        kk[5] = p; kk[6] = Qv - p; kk[7] = Rr - Qv + p; kk[8] = P - p;
        int ok = 1;
        for (int q = 0; q < CB_Q; q++) if (kk[q] > lim || kk[q] < -lim) ok = 0;
        if (ok && cost < best) {
            best = cost; found = 1;
            for (int q = 0; q < CB_Q; q++) k[q] = (int32_t)kk[q];
        }
    }
    return found;
}

/* cb_enc_round<0> with the same result, in FP32 and int32.
   - First rounding: x = g 2^(E+F) is exact in FP32, and so are floor(x)
     and x - floor(x); y0 = floor(x) + [x - floor(x) >= 1/2] is hw_ref's
     floor(x + 1/2) (ties up, not to even).
   - Core: the int64 operations of cb_enc_round<0> in int32, after range
     checks that exclude any overflow: |x| < 2^25, |d| < 2^20,
     |t| < 2^21 and, after the first five populations, |R| < 2^19 (then
     every intermediate is below 2^31). The force d (|d| < 2^20) is added
     as cb_enc_round's add[q] = c_x(q) d. F = 8 (the design point) only.
   Returns 1 (encoded) or 0 (does not fit) as cb_enc_round<0>, or -1 when a
   range check fails: the caller then runs cb_enc_round<0> itself. */
/* the same from x = g 2^(E+F), given (F = 8). */
HD int cb_enc0_x(const float xin[CB_Q], const int32_t t[3], const uint32_t r[CB_Q], int32_t k[CB_Q], int32_t d = 0)
{
    const int F = 8;
    const int32_t one = 1 << F, half = one >> 1, lim = (1 << (CB_KBITS - 1)) - 1;
    int32_t y[CB_Q];
    for (int q = 0; q < CB_Q; q++) {
        const float x = xin[q];
        if (!(fabsf(x) < 33554432.0f)) return -1;          /* 2^25; also inf and NaN */
        const float xf = floorf(x);
        int32_t y0 = (int32_t)xf + (x - xf >= 0.5f ? 1 : 0);
        y0 += cb_cx(q) * d;
        y[q] = y0 + (int32_t)(r[q] & (uint32_t)(one - 1)) - half;
    }
    if (d >= (1 << 20) || d <= -(1 << 20)) return -1;
    for (int j = 0; j < 3; j++) if (t[j] >= (1 << 21) || t[j] <= -(1 << 21)) return -1;
    int32_t kk[CB_Q], R0 = t[0], R1 = t[1], R2 = t[2];
    for (int q = 0; q < 5; q++) {
        kk[q] = (y[q] + half) >> F;
        R0 -= cb_a(q) * kk[q]; R1 -= cb_a(q) * cb_cx(q) * kk[q]; R2 -= cb_a(q) * cb_cy(q) * kk[q];
    }
    const int32_t RL = 1 << 19;
    if (R0 >= RL || R0 <= -RL || R1 >= RL || R1 <= -RL || R2 >= RL || R2 <= -RL) return -1;
    const int32_t P = (R0 + R1) / 2, Qv = (R0 + R2) / 2, Rr = (R0 - R1) / 2;
    const int32_t b0 = y[5], b1 = Qv * one - y[6], b2 = y[7] - (Rr - Qv) * one, b3 = P * one - y[8];
    const int32_t p = (b0 + b1 + b2 + b3 + 2 * one) >> (F + 2);
    kk[5] = p; kk[6] = Qv - p; kk[7] = Rr - Qv + p; kk[8] = P - p;
    for (int q = 0; q < CB_Q; q++) if (kk[q] > lim || kk[q] < -lim) return 0;
    for (int q = 0; q < CB_Q; q++) k[q] = kk[q];
    return 1;
}

HD int cb_enc0_fast(const float g[CB_Q], int E, int F, const int32_t t[3], const uint32_t r[CB_Q],
                    int32_t k[CB_Q], int32_t d = 0)
{
    if (F != 8) return -1;                                 /* the ranges in cb_enc0_x assume F = 8 */
    const float sc = pow2f(E + F);
    float x[CB_Q];
    for (int q = 0; q < CB_Q; q++) x[q] = g[q] * sc;
    return cb_enc0_x(x, t, r, k, d);
}

/* cb_enc0_fast, with cb_enc_round<0> when a range check fails. d: the
   body force in units of 2^-(E+F), added to the rounded centres of the
   populations with c_x = +1 and subtracted from those with c_x = -1 (the
   add[] of cb_enc_round, passed as a scalar so that no array goes to
   local memory). */
HD int cb_enc0_any(const float g[CB_Q], int E, int F, const int32_t t[3], const uint32_t r[CB_Q],
                   int32_t k[CB_Q], int32_t d = 0)
{
    const int v = cb_enc0_fast(g, E, F, t, r, k, d);
    if (v >= 0) return v;
    int32_t add[CB_Q];
    for (int q = 0; q < CB_Q; q++) add[q] = cb_cx(q) * d;
    return cb_enc_round<0>(g, E, F, t, r, k, d ? add : nullptr);
}

/* runtime NC (tests); kernels use the template directly */
HD int cb_enc_round_nc(int NC, const float g[CB_Q], int E, int F, const int32_t t[3],
                       const uint32_t r[CB_Q], int32_t k[CB_Q])
{
    switch (NC) {
    case 0: return cb_enc_round<0>(g, E, F, t, r, k);
    case 1: return cb_enc_round<1>(g, E, F, t, r, k);
    case 2: return cb_enc_round<2>(g, E, F, t, r, k);
    default: return cb_enc_round<3>(g, E, F, t, r, k);
    }
}

/* smallest w in [4, 18] with |k| <= 2^(w-1) - 1 for k_q, q in [q0, q1) */
HD int cb_width_range(const int32_t k[CB_Q], int q0, int q1)
{
    uint32_t m = 0;
    for (int q = q0; q < q1; q++) m |= (uint32_t)(k[q] < 0 ? -k[q] : k[q]);
    int w = 32 - clz32(m) + 1;               /* bits of m plus the sign */
    return w < 4 ? 4 : w > CB_KBITS ? CB_KBITS : w;
}
HD int cb_width(const int32_t k[CB_Q]) { return cb_width_range(k, 0, CB_Q); }

/* bit-field access on 32-bit words (fields of at most 32 bits) */
HD void cb_put(uint32_t *w, int pos, int n, uint32_t v)
{
    v &= n == 32 ? 0xFFFFFFFFu : (1u << n) - 1u;
    int i = pos >> 5, o = pos & 31;
    w[i] |= v << o;
    if (o + n > 32) w[i + 1] |= v >> (32 - o);
}
HD uint32_t cb_get(const uint32_t *w, int pos, int n)
{
    int i = pos >> 5, o = pos & 31;
    uint64_t x = (uint64_t)w[i] >> o;
    if (o + n > 32) x |= (uint64_t)w[i + 1] << (32 - o);
    return (uint32_t)x & (n == 32 ? 0xFFFFFFFFu : (1u << n) - 1u);
}
HD int32_t cb_sext(uint32_t v, int n) { return (int32_t)(v << (32 - n)) >> (32 - n); }

/* one cell, hw_pack format; w[] must be zeroed (CB_WORDS words) */
HD void cb_pack(const int32_t k[CB_Q], uint32_t w[CB_WORDS])
{
    int wd = cb_width(k);
    cb_put(w, 0, 4, (uint32_t)(wd - 4));
    for (int q = 0; q < CB_Q; q++) cb_put(w, 4 + q * wd, wd, (uint32_t)k[q]);
}
HD void cb_unpack(const uint32_t w[CB_WORDS], int32_t k[CB_Q])
{
    int wd = (int)cb_get(w, 0, 4) + 4;
    for (int q = 0; q < CB_Q; q++) k[q] = cb_sext(cb_get(w, 4 + q * wd, wd), wd);
}

/* g = k 2^-E (exact: |k| < 2^18) */
HD float cb_to_fp32(int32_t k, int E) { return (float)k * pow2f(-E); }

/* dither word of population q of a cell, F bits (counter-based) */
HD uint32_t cb_dither(uint32_t seed, uint32_t step, int q, uint32_t cell, int F)
{
    return sr_rand(seed, step, (uint32_t)q, cell) >> (32 - F);
}

#endif
