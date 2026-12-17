/*
 * g2b_e0.cu: the cell-block step of lbm_mx (step_m3 at the design
 * point) on the GPU, with the boundaries of the six test flows, and its host
 * emulation from the same code. See g2b_e0.h.
 *
 * One thread per cell, pull streaming, A-B lattices. Fluid cells: 16-bit
 * integers k_q on the step 2^-E, one array per direction. Obstacle cells:
 * doubles (bounce-back copies and the moving-wall term, as lbm_mx).
 *
 * The cell update follows step_m3 and store_cell_m3/store_cons2 of
 * lbm_mx.c operation by operation (exact targets by TwoSum, the FP32 BGK
 * collision with the products and quotients by w in double, the body force
 * of the next step, the width search on the common step with its retries,
 * the hw_ref encoder through cellblock.h). The only intended difference
 * from lbm_mx is the source of the random numbers: here a counter-based
 * hash of (seed, step, draw, cell); g2b_host_step can take lbm_mx's own
 * mxq stream instead, to check the rest bit for bit.
 *
 * Build: make g2b (nvcc -fmad=false; host -ffp-contract=off).
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <type_traits>
#include "d2q9.h"
#include "g2b_e0.h"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

static const int WMIN = 4, WMAX = 18;

HD int g2_opp(int q) { return q == 0 ? 0 : q < 5 ? (q + 1) % 4 + 1 : (q - 3) % 4 + 5; }

/* random numbers: the GPU hash, or a host callback (lbm_mx's mxq stream) */
struct HashRng {
    uint32_t seed, step, cell, j;
    HD double next() { return (double)sr_rand(seed, step, j++, cell) * 2.3283064365386963e-10; }
    HD uint32_t raw(uint32_t k) const { return sr_rand(seed, step, k, cell); }
};
/* sr_rand(seed, step, q, cell) = hash32(cell ^ key_q), with
   key_q = hash32(q ^ hash32(step ^ hash32(seed))) the same for every cell of
   a step. The fast kernel can read the keys from constant memory, written by
   the host before each launch: the same numbers with one hash instead of
   four. On the host, raw() is sr_rand. */
#define G2_NKEY 10
__constant__ uint32_t c_hk[G2_NKEY];
struct KeyRng {
    uint32_t seed, step, cell, j;
    HD uint32_t raw(uint32_t k) const
    {
#ifdef __CUDA_ARCH__
        return hash32(cell ^ c_hk[k]);
#else
        return sr_rand(seed, step, k, cell);
#endif
    }
};
static void g2_keys(uint32_t seed, uint32_t step, uint32_t key[G2_NKEY])
{
    const uint32_t b = hash32(step ^ hash32(seed));
    for (uint32_t q = 0; q < G2_NKEY; q++) key[q] = hash32(q ^ b);
}
struct CbRng {
    g2b_uni_t f;
    void *st;
    HD double next()
    {
#ifdef __CUDA_ARCH__
        return 0.0;           /* host only (the kernels use HashRng) */
#else
        return f(st);
#endif
    }
    HD uint32_t raw(uint32_t) const { return 0; }   /* rng1 needs the hash */
};

HD double sum_exact(const double *v, int n, int *exact)
{
    double s = 0;
    for (int i = 0; i < n; i++) {
        double t = s + v[i], bp = t - s;
        double e = (s - (t - bp)) + (v[i] - bp);
        if (e != 0) *exact = 0;
        s = t;
    }
    return s;
}

/* store_cons2 (hardware form) for one width attempt: 1 if encoded.
   rng1 (HashRng only): attempt att uses the nine hashes
   j = 9 att + q; the dither is their top F bits, the stochastic rounding of
   the targets takes uniforms on 2^-24 from the low 24 bits of hashes 0, 1
   and 2 (three more draws before the dither). */
HD double g2_u24(uint32_t h) { return (double)(h & 0xFFFFFFu) * 5.9604644775390625e-08; }

template <class RNG>
HD int g2_attempt(const double g[CB_Q], const double T[3], int exact_in, int E, int sh, int F, RNG &rng,
                  int rng1, int att, int32_t k[CB_Q], int *offgrid)
{
    double s = ldexp(1.0, -E + sh);
    double t[3] = {T[0] / s, T[1] / s, T[2] / s};
    int exact = exact_in && t[0] == floor(t[0]) && t[1] == floor(t[1]) && t[2] == floor(t[2]);
    uint32_t h[CB_Q];
    if (rng1) for (int q = 0; q < CB_Q; q++) h[q] = rng.raw((uint32_t)(9 * att + q));
    if (!exact) {
        double fl = floor(t[0]);
        t[0] = fl + ((rng1 ? g2_u24(h[0]) : rng.next()) < t[0] - fl ? 1.0 : 0.0);
        double par = fabs(fmod(t[0], 2.0));
        for (int d = 1; d < 3; d++) {
            double x = (t[d] - par) / 2.0, f2 = floor(x);
            t[d] = 2.0 * (f2 + ((rng1 ? g2_u24(h[d]) : rng.next()) < x - f2 ? 1.0 : 0.0)) + par;
        }
        *offgrid = 1;
    }
    float gf[CB_Q];
    uint32_t r[CB_Q];
    int32_t ti[3] = {(int32_t)t[0], (int32_t)t[1], (int32_t)t[2]};
    for (int q = 0; q < CB_Q; q++) {
        gf[q] = (float)g[q];
        r[q] = rng1 ? h[q] >> (32 - F) : (uint32_t)(rng.next() * ldexp(1.0, F));
    }
    return cb_enc_round<0>(gf, E - sh, F, ti, r, k);
}

/* the fluid update with the body force in integers (FAST,
   hash random numbers as rng1). k: the nine incoming integers on 2^-E.
   Attempts 0 .. maxatt-1 use the hashes 9 att + q:
   - force: d = fd_i + [u0 < fd_f 2^-24] in units of 2^-(E+F), added to the
     rounded centres of populations 1, 5, 8 and subtracted from 3, 6, 7
     (mass exact, x momentum + 12 d), when 1 + g_q > (float)Fd for q = 3, 6, 7;
   - targets: mass T0 exact; x: (T1 2^F + 12 d) rounded to the parity of T0
     on 2^-E with u1 (exact integer comparison); y: T2, or T2 -/+ 1 with u2
     when T2 - par is odd; u_j = low 24 bits of hash j;
   - dither: the top F bits of the nine hashes.
   Returns 1 if encoded; 0 if a scale shift is needed (|g| 2^E > 2^17 - 1,
   no attempt made) or every attempt failed (*fails counts them). */
template <class RNG>
HD int g2_fint(const g2b_geom_t &G, const int32_t k[CB_Q], RNG &rng, int maxatt, int32_t kout[CB_Q], int *forced,
               int *offgrid, unsigned *fails)
{
    int32_t T[3];
    float gf[CB_Q], amax = 0;
    cb_targets(k, T);
    collide_g<false>(k, G.E, G.om, gf);
    for (int q = 0; q < CB_Q; q++) amax = fmaxf(amax, fabsf(gf[q]));
    if (G.enc32 ? amax * pow2f(G.E) > 131071.0f                    /* exact either way */
                : ldexp((double)amax, G.E) > ldexp(1.0, WMAX - 1) - 1) return 0;
    const int f = G.Fd != 0.0 && 1.0f + gf[3] > G.fdf && 1.0f + gf[6] > G.fdf && 1.0f + gf[7] > G.fdf;
    *forced = f;
    *offgrid = 0;
    if (amax == 0.0f && !f) { for (int q = 0; q < CB_Q; q++) kout[q] = 0; return 1; }   /* as g2_cell */
    const int F = G.F;
    const int32_t par = T[0] & 1;
    const int h3 = G.h3 && F == 8;
    for (int att = 0; att < maxatt; att++) {
        uint32_t r[CB_Q], u0, u1, u2;                            /* dither; u0, u1, u2 on 2^-24 */
        if (h3) {
            /* three hashes per attempt, 3 att + j. The nine 8-bit
               dither words are the bytes of hashes 0 and 1 and the low byte
               of hash 2; bits 8..16 of hash 2 give u1 (9 bits: the x target
               compares only F + 1 = 9 bits), bit 17 u2 (one bit), bits
               18..31 u0 (14 bits: the force fraction to 2^-14 of 2^-(E+F)). */
            const uint32_t a0 = rng.raw((uint32_t)(3 * att)), a1 = rng.raw((uint32_t)(3 * att + 1)),
                           a2 = rng.raw((uint32_t)(3 * att + 2));
            for (int q = 0; q < 4; q++) { r[q] = (a0 >> (8 * q)) & 0xFFu; r[q + 4] = (a1 >> (8 * q)) & 0xFFu; }
            r[8] = a2 & 0xFFu;
            u1 = ((a2 >> 8) & 0x1FFu) << 15;
            u2 = ((a2 >> 17) & 1u) << 23;
            u0 = (a2 >> 18) << 10;
        } else {
            uint32_t h[CB_Q];
            for (int q = 0; q < CB_Q; q++) { h[q] = rng.raw((uint32_t)(9 * att + q)); r[q] = h[q] >> (32 - F); }
            u0 = h[0] & 0xFFFFFFu; u1 = h[1] & 0xFFFFFFu; u2 = h[2] & 0xFFFFFFu;
        }
        const int32_t d = f ? G.fd_i + (u0 < G.fd_f ? 1 : 0) : 0;
        int32_t ti[3];
        if (G.enc32 && T[1] < (1 << 21) && T[1] > -(1 << 21) && d < (1 << 20) && d > -(1 << 20)) {
            /* the int64 operations below in int32: |T1 2^F + 12 d| < 2^30 */
            const int32_t V = T[1] * (1 << F) + 12 * d - (par << F);
            const int32_t fl = V >> (F + 1);
            const uint32_t fr = (uint32_t)(V - fl * (1 << (F + 1)));
            const int32_t up1 = u1 < (fr << (23 - F)) ? 1 : 0;
            const int32_t V2 = T[2] - par, up2 = (V2 & 1) && u2 < 0x800000u ? 1 : 0;
            ti[0] = T[0]; ti[1] = 2 * (fl + up1) + par; ti[2] = 2 * ((V2 >> 1) + up2) + par;
            *offgrid = fr != 0 || (V2 & 1);
        } else {
            int64_t T1F = ((int64_t)T[1] << F) + 12 * (int64_t)d;
            int64_t V = T1F - ((int64_t)par << F);               /* 2 x in units of 2^-(E+F) */
            int64_t fl = V >> (F + 1);
            uint64_t fr = (uint64_t)(V - (fl << (F + 1)));      /* 0 .. 2^(F+1) - 1 */
            int64_t up1 = (uint64_t)u1 < (fr << (23 - F)) ? 1 : 0;
            int32_t V2 = T[2] - par, up2 = 0;
            if (V2 & 1) up2 = u2 < 0x800000u ? 1 : 0;
            ti[0] = T[0]; ti[1] = (int32_t)(2 * (fl + up1) + par); ti[2] = 2 * ((V2 >> 1) + up2) + par;
            *offgrid = fr != 0 || (V2 & 1);
        }
        if (G.enc32) {
            if (cb_enc0_any(gf, G.E, F, ti, r, kout, d)) return 1;
        } else {
            int32_t add[CB_Q] = {0, d, 0, -d, 0, d, -d, -d, d};      /* c_x(q) d */
            if (cb_enc_round<0>(gf, G.E, F, ti, r, kout, f ? add : nullptr)) return 1;
        }
        (*fails)++;
    }
    return 0;
}

/* plain stochastic rounding on the common step, per
   population, FAST collision (the operations of g2_cell's FAST branch on
   tf = (float)t). y_q = g_q 2^E (+/- d 2^-F), k_q = floor(y_q) + [u_q <
   y_q - floor(y_q)], u_q = top 24 bits of hash q on 2^-24; body force (forced cells): d = fd_i +
   [low 24 bits of hash 9 < fd_f], added to 1, 5, 8 and subtracted from 3,
   6, 7. No targets: mass and momentum are conserved only on average.
   Returns the forced flag; *clamp counts 16-bit clamps. */
template <class RNG>
HD int g2_plain(const g2b_geom_t &G, const float tf[CB_Q], RNG &rng, int32_t kout[CB_Q], unsigned *clamp)
{
    float h[CB_Q], g[CB_Q], dr = 0, jx = 0, jy = 0;
    for (int q = 0; q < CB_Q; q++) {
        h[q] = d2_wf(q) * tf[q];
        dr += h[q]; jx += (float)cb_cx(q) * h[q]; jy += (float)cb_cy(q) * h[q];
    }
    float rho = 1.0f + dr, ux = jx / rho, uy = jy / rho, u2 = ux * ux + uy * uy;
    for (int q = 0; q < CB_Q; q++) {
        float cu = (float)cb_cx(q) * ux + (float)cb_cy(q) * uy;
        float heq = d2_wf(q) * dr + d2_wf(q) * rho * (3.0f * cu + 4.5f * cu * cu - 1.5f * u2);
        float hp = h[q] + G.om * (heq - h[q]);
        g[q] = hp * (36.0f / (float)cb_a(q));
    }
    const int f = G.Fd != 0.0 && 1.0f + g[3] > G.fdf && 1.0f + g[6] > G.fdf && 1.0f + g[7] > G.fdf;
    float dF = 0.0f;
    if (f) dF = (float)(G.fd_i + ((rng.raw(9) & 0xFFFFFFu) < G.fd_f ? 1 : 0)) * pow2f(-G.F);
    const float sc = pow2f(G.E);
    for (int q = 0; q < CB_Q; q++) {
        /* y = g 2^E +/- dF is exact in FP32 (|y| < 2^16, dF on 2^-F), and
           so are n = floor(y) and y - n. k = n + [u < y - n], u on 2^-24:
           unbiased to 2^-24 of the step. (Adding u to y in FP32 before the
           floor rounds the sum to nearest and biases k up by about half an
           ulp of y.) */
        float y = g[q] * sc;
        if (f) { if (q == 1 || q == 5 || q == 8) y += dF; else if (q == 3 || q == 6 || q == 7) y -= dF; }
        float k = floorf(y);
        if ((float)(rng.raw((uint32_t)q) >> 8) < (y - k) * 16777216.0f) k += 1.0f;
        if (k > 32767.0f || k < -32767.0f) { k = k > 0 ? 32767.0f : -32767.0f; (*clamp)++; }
        kout[q] = (int32_t)k;
    }
    return f;
}

/* the FAST collision of collide_g / g2_plain with the
   scalings folded into constants of G. h_q = v_q w_q and out_q = h'_q s_q,
   with (kernel) v = (float)k, w = kw = w_q 2^-E, s = kx = (36 / a_q) 2^(E+F)
   or ky = (36 / a_q) 2^E: a product by a power of two commutes with the
   rounding, so out is collide_g's g times 2^(E+F) (or 2^E), bit for bit.
   FMA = true: 1 / rho once, and the equilibrium and the relaxation with
   explicit fmaf (the same on the host and the GPU), which changes the bits. */
template <bool FMA>
HD void collide_x(const g2b_geom_t &G, const float v[CB_Q], const float w[CB_Q], const float s[CB_Q], float out[CB_Q])
{
    float h[CB_Q], dr = 0, jx = 0, jy = 0;
    for (int q = 0; q < CB_Q; q++) {
        h[q] = v[q] * w[q];
        dr += h[q]; jx += (float)cb_cx(q) * h[q]; jy += (float)cb_cy(q) * h[q];
    }
    const float rho = 1.0f + dr;
    if (FMA) {
        const float ir = 1.0f / rho, ux = jx * ir, uy = jy * ir;
        const float m = -1.5f * fmaf(ux, ux, uy * uy);
        for (int q = 0; q < CB_Q; q++) {
            const float cu = (float)cb_cx(q) * ux + (float)cb_cy(q) * uy;
            const float heq = d2_wf(q) * fmaf(rho, fmaf(cu, fmaf(4.5f, cu, 3.0f), m), dr);
            out[q] = fmaf(G.om, heq - h[q], h[q]) * s[q];
        }
    } else {
        const float ux = jx / rho, uy = jy / rho, u2 = ux * ux + uy * uy;
        for (int q = 0; q < CB_Q; q++) {
            const float cu = (float)cb_cx(q) * ux + (float)cb_cy(q) * uy;
            const float heq = d2_wf(q) * dr + d2_wf(q) * rho * (3.0f * cu + 4.5f * cu * cu - 1.5f * u2);
            const float hp = h[q] + G.om * (heq - h[q]);
            out[q] = hp * s[q];
        }
    }
}

/* g2_fint for --enc32 --h3 with F = 8 (the fast kernel's mode 1), on
   x = g 2^(E+F) from collide_x. Same bits as g2_fint (FMA = false):
   - the scale test |g| 2^E > 2^17 - 1 is |x| > (2^17 - 1) 2^8;
   - the force condition uses g_q = x_q 2^-(E+F) (exact);
   - the encoder is cb_enc0_x, and cb_enc_round<0> on g = x 2^-(E+F) when a
     range check fails. */
template <class RNG, bool FMA>
HD int g2_fint_x(const g2b_geom_t &G, const float v[CB_Q], const float w[CB_Q], const int32_t k[CB_Q], RNG &rng,
                 int maxatt, int32_t kout[CB_Q], int *forced, int *offgrid, unsigned *fails)
{
    int32_t T[3];
    float x[CB_Q], amax = 0;
    cb_targets(k, T);
    collide_x<FMA>(G, v, w, G.kx, x);
    for (int q = 0; q < CB_Q; q++) amax = fmaxf(amax, fabsf(x[q]));
    if (amax > 33554176.0f) return 0;                        /* (2^17 - 1) 2^8, exact */
    const int f = G.Fd != 0.0 && 1.0f + x[3] * G.sx > G.fdf && 1.0f + x[6] * G.sx > G.fdf && 1.0f + x[7] * G.sx > G.fdf;
    *forced = f;
    *offgrid = 0;
    if (amax == 0.0f && !f) { for (int q = 0; q < CB_Q; q++) kout[q] = 0; return 1; }
    const int F = 8;
    const int32_t par = T[0] & 1;
    for (int att = 0; att < maxatt; att++) {
        uint32_t r[CB_Q];
        const uint32_t a0 = rng.raw((uint32_t)(3 * att)), a1 = rng.raw((uint32_t)(3 * att + 1)),
                       a2 = rng.raw((uint32_t)(3 * att + 2));
        for (int q = 0; q < 4; q++) { r[q] = (a0 >> (8 * q)) & 0xFFu; r[q + 4] = (a1 >> (8 * q)) & 0xFFu; }
        r[8] = a2 & 0xFFu;
        const uint32_t u1 = ((a2 >> 8) & 0x1FFu) << 15, u2 = ((a2 >> 17) & 1u) << 23, u0 = (a2 >> 18) << 10;
        const int32_t d = f ? G.fd_i + (u0 < G.fd_f ? 1 : 0) : 0;
        int32_t ti[3];
        if (T[1] < (1 << 21) && T[1] > -(1 << 21) && d < (1 << 20) && d > -(1 << 20)) {
            const int32_t V = T[1] * (1 << F) + 12 * d - (par << F);
            const int32_t fl = V >> (F + 1);
            const uint32_t fr = (uint32_t)(V - fl * (1 << (F + 1)));
            const int32_t up1 = u1 < (fr << (23 - F)) ? 1 : 0;
            const int32_t V2 = T[2] - par, up2 = (V2 & 1) && u2 < 0x800000u ? 1 : 0;
            ti[0] = T[0]; ti[1] = 2 * (fl + up1) + par; ti[2] = 2 * ((V2 >> 1) + up2) + par;
            *offgrid = fr != 0 || (V2 & 1);
        } else {
            int64_t V = ((int64_t)T[1] << F) + 12 * (int64_t)d - ((int64_t)par << F);
            int64_t fl = V >> (F + 1);
            uint64_t fr = (uint64_t)(V - (fl << (F + 1)));
            int64_t up1 = (uint64_t)u1 < (fr << (23 - F)) ? 1 : 0;
            int32_t V2 = T[2] - par, up2 = 0;
            if (V2 & 1) up2 = u2 < 0x800000u ? 1 : 0;
            ti[0] = T[0]; ti[1] = (int32_t)(2 * (fl + up1) + par); ti[2] = 2 * ((V2 >> 1) + up2) + par;
            *offgrid = fr != 0 || (V2 & 1);
        }
        int v2 = cb_enc0_x(x, ti, r, kout, d);
        if (v2 < 0) {
            float g[CB_Q];
            int32_t add[CB_Q];
            for (int q = 0; q < CB_Q; q++) { g[q] = x[q] * G.sx; add[q] = cb_cx(q) * d; }
            v2 = cb_enc_round<0>(g, G.E, F, ti, r, kout, d ? add : nullptr);
        }
        if (v2) return 1;
        (*fails)++;
    }
    return 0;
}

/* g2_plain on y = g 2^E from collide_x (s = ky); same bits as g2_plain
   with FMA = false. */
template <class RNG, bool FMA>
HD int g2_plain_x(const g2b_geom_t &G, const float v[CB_Q], const float w[CB_Q], RNG &rng, int32_t kout[CB_Q],
                  unsigned *clamp)
{
    float y[CB_Q];
    collide_x<FMA>(G, v, w, G.ky, y);
    const int f = G.Fd != 0.0 && 1.0f + y[3] * G.sy > G.fdf && 1.0f + y[6] * G.sy > G.fdf && 1.0f + y[7] * G.sy > G.fdf;
    float dF = 0.0f;
    if (f) dF = (float)(G.fd_i + ((rng.raw(9) & 0xFFFFFFu) < G.fd_f ? 1 : 0)) * pow2f(-G.F);
    for (int q = 0; q < CB_Q; q++) {
        float yq = y[q];
        if (f) { if (q == 1 || q == 5 || q == 8) yq += dF; else if (q == 3 || q == 6 || q == 7) yq -= dF; }
        float kq = floorf(yq);
        if ((float)(rng.raw((uint32_t)q) >> 8) < (yq - kq) * 16777216.0f) kq += 1.0f;
        if (kq > 32767.0f || kq < -32767.0f) { kq = kq > 0 ? 32767.0f : -32767.0f; (*clamp)++; }
        kout[q] = (int32_t)kq;
    }
    return f;
}

extern "C" void g2b_set_consts(g2b_geom_t *g)
{
    for (int q = 0; q < CB_Q; q++) {
        g->kw[q] = d2_wf(q) * pow2f(-g->E);
        g->kx[q] = (36.0f / (float)cb_a(q)) * pow2f(g->E + g->F);
        g->ky[q] = (36.0f / (float)cb_a(q)) * pow2f(g->E);
    }
    g->sx = pow2f(-(g->E + g->F));
    g->sy = pow2f(-g->E);
}

/* The update of one cell. t: the nine streamed values (G). Obstacle cells:
   bounce-back, moving wall, dead populations. Fluid cells: collision, force,
   store. out: the new G; returns the forced flag. */
template <bool REF, class RNG>
HD int g2_cell(const g2b_geom_t &G, int x, int y, int obst, const unsigned char *dead, const double t[CB_Q],
               RNG &rng, double out[CB_Q], unsigned cnt[G2B_NCNT])
{
    if (obst) {
        for (int q = 0; q < CB_Q; q++) out[q] = t[g2_opp(q)];
        if (G.top_moving && y == G.ny - 1 && (G.top_moving == 1 || (x > 0 && x < G.nx - 1))) {
            out[4] = t[2];
            out[7] = t[5] - G.Dw;
            out[8] = t[6] + G.Dw;
        }
        for (int q = 0; q < CB_Q; q++) if (dead[q]) out[q] = 0.0;
        return 0;
    }
    if (G.psr) {                        /* plain SR */
        float tf[CB_Q];
        int32_t ko[CB_Q];
        unsigned cl = 0;
        for (int q = 0; q < CB_Q; q++) tf[q] = (float)t[q];
        float wf[CB_Q];
        for (int q = 0; q < CB_Q; q++) wf[q] = d2_wf(q);
        int fo = G.fma ? g2_plain_x<RNG, true>(G, tf, wf, rng, ko, &cl) : g2_plain(G, tf, rng, ko, &cl);
        cnt[G2B_CLAMP] += cl;
        for (int q = 0; q < CB_Q; q++) out[q] = ldexp((double)ko[q], -G.E);
        return fo;
    }
    if (G.fint) {                       /* inputs on the grid -> integer path */
        int32_t k[CB_Q], ko[CB_Q];
        int on = 1;
        for (int q = 0; q < CB_Q; q++) {
            double K = ldexp(t[q], G.E);
            on &= K == floor(K) && fabs(K) < 131072.0;
            k[q] = on ? (int32_t)K : 0;
        }
        int fo = 0, og = 0;
        unsigned nf = 0;
        float kv[CB_Q];
        for (int q = 0; q < CB_Q; q++) kv[q] = (float)k[q];
        if (on && (G.fma ? g2_fint_x<RNG, true>(G, kv, G.kw, k, rng, 64, ko, &fo, &og, &nf)
                         : g2_fint(G, k, rng, 64, ko, &fo, &og, &nf))) {
            cnt[G2B_FAIL] += nf;
            if (og) cnt[G2B_OFFGRID]++;
            for (int q = 0; q < CB_Q; q++) {
                int32_t K = ko[q];
                if (K > 32767 || K < -32767) { K = K > 0 ? 32767 : -32767; cnt[G2B_CLAMP]++; }
                out[q] = ldexp((double)K, -G.E);
            }
            return fo;
        }
        cnt[G2B_FAIL] += nf;            /* shift, or no attempt fitted: the G5d path below */
    }
    double aG[CB_Q], aGx[CB_Q], aGy[CB_Q];
    for (int q = 0; q < CB_Q; q++) {
        aG[q] = cb_a(q) * t[q]; aGx[q] = cb_cx(q) * aG[q]; aGy[q] = cb_cy(q) * aG[q];
    }
    int exact = 1;
    double T[3] = {sum_exact(aG, CB_Q, &exact), sum_exact(aGx, CB_Q, &exact), sum_exact(aGy, CB_Q, &exact)};
    float h[CB_Q], dr = 0, jx = 0, jy = 0;
    for (int q = 0; q < CB_Q; q++) {
        h[q] = REF ? (float)(d2_wd(q) * t[q]) : d2_wf(q) * (float)t[q];
        dr += h[q]; jx += (float)cb_cx(q) * h[q]; jy += (float)cb_cy(q) * h[q];
    }
    float rho = 1.0f + dr, ux = jx / rho, uy = jy / rho, u2 = ux * ux + uy * uy;
    double g[CB_Q];
    for (int q = 0; q < CB_Q; q++) {
        float cu = (float)cb_cx(q) * ux + (float)cb_cy(q) * uy;
        float heq = d2_wf(q) * dr + d2_wf(q) * rho * (3.0f * cu + 4.5f * cu * cu - 1.5f * u2);
        float hp = h[q] + G.om * (heq - h[q]);
        g[q] = REF ? (double)hp / d2_wd(q) : (double)(hp * (36.0f / (float)cb_a(q)));
    }
    int forced = 0;
    if (G.Fd != 0.0 && 1.0 + g[3] > G.Fd && 1.0 + g[6] > G.Fd && 1.0 + g[7] > G.Fd) {
        g[1] += G.Fd; g[5] += G.Fd; g[8] += G.Fd;
        g[3] -= G.Fd; g[6] -= G.Fd; g[7] -= G.Fd;
        T[1] += 12.0 * G.Fd;
        forced = 1;
    }
    /* store_cell_m3, width search on the common step 2^-E */
    double amax = 0;
    for (int q = 0; q < CB_Q; q++) if (fabs(g[q]) > amax) amax = fabs(g[q]);
    if (amax == 0.0) { for (int q = 0; q < CB_Q; q++) out[q] = 0.0; return forced; }
    double ak = ldexp(amax, G.E);
    int w = WMIN, sh = 0;
    while (w < WMAX && ak > ldexp(1.0, w - 1) - 1) w++;
    while (ak > ldexp(1.0, WMAX - 1) - 1) { ak /= 2; sh++; }
    int32_t k[CB_Q];
    int offgrid = 0;
    for (int att = 0;; att++) {
        if (g2_attempt(g, T, exact, G.E, sh, G.F, rng, G.rng1, att, k, &offgrid)) break;
        cnt[G2B_FAIL]++;
        if (w + 1 <= WMAX) w++; else sh++;
    }
    if (sh) cnt[G2B_SHIFT]++;
    if (offgrid) cnt[G2B_OFFGRID]++;
    for (int q = 0; q < CB_Q; q++) {
        int64_t K = (int64_t)k[q] << sh;                  /* 16-bit store on 2^-E */
        if (K > 32767 || K < -32767) { K = K > 0 ? 32767 : -32767; cnt[G2B_CLAMP]++; }
        out[q] = ldexp((double)K, -G.E);
    }
    return forced;
}

HD void g2_src(const g2b_geom_t &G, int x, int y, int q, int *src)
{
    int xs = x - cb_cx(q), ys = y - cb_cy(q);
    xs += xs < 0 ? G.nx : xs >= G.nx ? -G.nx : 0;
    ys += ys < 0 ? G.ny : ys >= G.ny ? -G.ny : 0;
    *src = ys * G.nx + xs;
}

/* ---------------- host emulation ---------------- */

template <bool REF>
static void host_step_t(const g2b_geom_t *g, double *Gl, double *Gn, unsigned char *forced, uint32_t step,
                        g2b_uni_t uni, void *ust, long cnt[G2B_NCNT])
{
    int n = g->nx * g->ny;
    unsigned c[G2B_NCNT] = {0};
    for (int i = 0; i < n; i++) {
        int x = i % g->nx, y = i / g->nx;
        double t[CB_Q], o[CB_Q];
        for (int q = 0; q < CB_Q; q++) { int s; g2_src(*g, x, y, q, &s); t[q] = Gl[s * CB_Q + q]; }
        int f;
        if (uni) { CbRng r = {uni, ust}; f = g2_cell<REF>(*g, x, y, g->obst[i], g->dead + i * CB_Q, t, r, o, c); }
        else { HashRng r = {g->seed, step, (uint32_t)i, 0}; f = g2_cell<REF>(*g, x, y, g->obst[i], g->dead + i * CB_Q, t, r, o, c); }
        forced[i] = (unsigned char)f;
        for (int q = 0; q < CB_Q; q++) Gn[i * CB_Q + q] = o[q];
    }
    memcpy(Gl, Gn, sizeof(double) * n * CB_Q);
    for (int j = 0; j < G2B_NCNT; j++) cnt[j] += c[j];
}

extern "C" void g2b_host_step(const g2b_geom_t *g, double *G, double *Gn, unsigned char *forced, uint32_t step,
                              g2b_uni_t uni, void *ust, long cnt[G2B_NCNT])
{
    if (g->fast) host_step_t<false>(g, G, Gn, forced, step, uni, ust, cnt);
    else host_step_t<true>(g, G, Gn, forced, step, uni, ust, cnt);
}

/* ---------------- GPU ---------------- */

typedef unsigned long long cnt_t;               /* device counters (cell updates exceed 2^32) */

/* counter += v, aggregated over the active lanes of a warp for v = 1 (a
   64-bit atomic per thread on one address serialises the whole grid) */
__device__ __forceinline__ void cnt_add(cnt_t *p, unsigned v)
{
    unsigned m = __activemask(), b = __ballot_sync(m, v == 1);
    if (b && (int)(threadIdx.x & 31) == __ffs(b) - 1) atomicAdd(p, (cnt_t)__popc(b));
    if (v > 1) atomicAdd(p, (cnt_t)v);
}

struct dlat_t { int16_t *k; double *ob; };       /* k[q * n + i], ob[q * n + i] */

template <bool REF>
__global__ void k_g2b(g2b_geom_t G, dlat_t A, dlat_t B, unsigned char *forced, uint32_t step, cnt_t *cnt)
{
    int n = G.nx * G.ny;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int x = i % G.nx, y = i / G.nx;
    double t[CB_Q], o[CB_Q];
    for (int q = 0; q < CB_Q; q++) {
        int s;
        g2_src(G, x, y, q, &s);
        t[q] = G.obst[s] ? A.ob[q * n + s] : ldexp((double)A.k[q * n + s], -G.E);
    }
    unsigned c[G2B_NCNT] = {0};
    HashRng r = {G.seed, step, (uint32_t)i, 0};
    int ob = G.obst[i];
    forced[i] = (unsigned char)g2_cell<REF>(G, x, y, ob, G.dead + i * CB_Q, t, r, o, c);
    for (int q = 0; q < CB_Q; q++) {
        if (ob) B.ob[q * n + i] = o[q];
        else B.k[q * n + i] = (int16_t)ldexp(o[q], G.E);
    }
    for (int j = 0; j < G2B_NCNT; j++) cnt_add(&cnt[j], c[j]);
}

/* ---------------- GPU in place: Esoteric-Pull, one int16 lattice ----------------
   Slots S[slot * n + cell]; directions in pairs of opposites, e -> q by
   g2_eq (an involution); Esoteric-Pull indices. All cells,
   obstacles included, run the load / update / store of the step. Values
   are integers on 2^-E; the moving-wall term Dw of the lid (not on that
   grid) is left out of the stored lid populations 7 and 8 and added back
   when a fluid cell pulls them (from step 2 on: at step 1 the obstacle
   cells still hold their initial zeros). Dead populations are computed
   from the flags (obst[i] && obst[i + c_q]), as lbm_mx's mark_dead. */

HD int g2_eq(int e) { return e == 2 ? 3 : e == 3 ? 2 : e == 6 ? 7 : e == 7 ? 6 : e; }

HD int g2_nb(const g2b_geom_t &G, int i, int q, int sign)
{
    int x = i % G.nx + sign * cb_cx(q), y = i / G.nx + sign * cb_cy(q);
    x += x < 0 ? G.nx : x >= G.nx ? -G.nx : 0;
    y += y < 0 ? G.ny : y >= G.ny ? -G.ny : 0;
    return y * G.nx + x;
}

HD void g2_ep_load(const g2b_geom_t &G, int i, int e, int t, int *c, int *s)
{
    if (e & 1) { *c = i; *s = t ? e : e + 1; }
    else { *c = g2_nb(G, i, g2_eq(e - 1), 1); *s = t ? e : e - 1; }
}

HD void g2_ep_store(const g2b_geom_t &G, int i, int e, int t, int *c, int *s)
{
    if (e & 1) { *c = g2_nb(G, i, g2_eq(e), 1); *s = t ? e + 1 : e; }
    else { *c = i; *s = t ? e - 1 : e; }
}

HD int g2_lid(const g2b_geom_t &G, const unsigned char *obst, int i)
{
    int x = i % G.nx, y = i / G.nx;
    return G.top_moving && y == G.ny - 1 && obst[i] && (G.top_moving == 1 || (x > 0 && x < G.nx - 1));
}

/* the lid term of a stored population q of cell i: added on read, removed on store */
HD double g2_lid_term(const g2b_geom_t &G, int q) { return q == 7 ? -G.Dw : q == 8 ? G.Dw : 0.0; }

template <bool REF>
__global__ void k_g2b_ep(g2b_geom_t G, int16_t *S, unsigned char *forced, uint32_t step, cnt_t *cnt)
{
    int n = G.nx * G.ny;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int x = i % G.nx, y = i / G.nx, t = step & 1, ob = G.obst[i], c, s;
    double tq[CB_Q], o[CB_Q];
    unsigned char dead[CB_Q];
    tq[0] = ldexp((double)S[i], -G.E);
    for (int e = 1; e < CB_Q; e++) {
        int q = g2_eq(e);
        g2_ep_load(G, i, e, t, &c, &s);
        double v = ldexp((double)S[(size_t)s * n + c], -G.E);
        int src = g2_nb(G, i, q, -1);
        if (step > 1 && !ob && g2_lid(G, G.obst, src)) v += g2_lid_term(G, q);
        tq[q] = v;
    }
    for (int q = 0; q < CB_Q; q++) dead[q] = ob && G.obst[g2_nb(G, i, q, 1)];
    unsigned cc[G2B_NCNT] = {0};
    HashRng r = {G.seed, step, (uint32_t)i, 0};
    int fv = g2_cell<REF>(G, x, y, ob, dead, tq, r, o, cc);
    if (forced) forced[i] = (unsigned char)fv;
    int lid = g2_lid(G, G.obst, i);
    for (int e = 0; e < CB_Q; e++) {
        int q = g2_eq(e);
        double v = o[q];
        if (lid && !dead[q]) v -= g2_lid_term(G, q);
        double K = ldexp(v, G.E);
        if (K != floor(K) || K > 32767 || K < -32767) { cc[G2B_CLAMP]++; K = fmax(-32767.0, fmin(32767.0, nearbyint(K))); }
        if (e == 0) { c = i; s = 0; } else g2_ep_store(G, i, e, t, &c, &s);
        S[(size_t)s * n + c] = (int16_t)K;
    }
    for (int j = 0; j < G2B_NCNT; j++) cnt_add(&cnt[j], cc[j]);
}

/* ---------------- GPU in place, fast ----------------
   Same bits as k_g2b_ep<false> (FAST), in other operations, in two passes.
   Pass 1 (k_g2b_epf), every cell:
   - obstacle cells away from the lid: bounce-back and dead populations on
     the integers k (the in-place kernel does it in double on exact values);
   - fluid cells that pull nothing from the lid: integer targets
     (cb_targets), the FP32 collision (collide_g<false>, the operations of
     g2_cell's FAST branch), the force of the next step and its off-grid x
     target in double exactly as g2_attempt, and one encoder call at
     sh = 0 with the counter-based draws (draw j of HashRng is
     sr_rand(seed, step, j, cell); (uint32_t)(j-th uniform * 2^F) is
     sr_rand >> (32 - F));
   - every other cell (lid cells and the fluid cells that pull from them, a
     scale shift, an encoder failure) stores nothing and is appended to a
     list.
   Pass 2 (k_g2b_epf_general) runs g2_cell itself on the listed cells, with
   a fresh HashRng that replays the draws from j = 0: the same result as the
   in-place kernel, counters included. In Esoteric-Pull the slots a cell reads
   are written by that cell only, so a listed cell still finds its inputs
   intact in pass 2. */

HD void g2_ep_kload(const g2b_geom_t &G, const int16_t *S, int n, int i, int t, int32_t k[CB_Q])
{
    int c, s;
    k[0] = S[i];
    for (int e = 1; e < CB_Q; e++) { g2_ep_load(G, i, e, t, &c, &s); k[g2_eq(e)] = S[(size_t)s * n + c]; }
}

HD void g2_ep_kstore(const g2b_geom_t &G, int16_t *S, int n, int i, int t, const int32_t k[CB_Q])
{
    int c, s;
    S[i] = (int16_t)k[0];
    for (int e = 1; e < CB_Q; e++) { g2_ep_store(G, i, e, t, &c, &s); S[(size_t)s * n + c] = (int16_t)k[g2_eq(e)]; }
}

/* the same indices from (x, y), without the division of
   i by nx (2D launch: x from the block column, y = blockIdx.y). */
HD int g2_nbxy(const g2b_geom_t &G, int x, int y, int q, int sign)
{
    x += sign * cb_cx(q); y += sign * cb_cy(q);
    x += x < 0 ? G.nx : x >= G.nx ? -G.nx : 0;
    y += y < 0 ? G.ny : y >= G.ny ? -G.ny : 0;
    return y * G.nx + x;
}

HD void g2_ep_kload_xy(const g2b_geom_t &G, const int16_t *S, int n, int i, int x, int y, int t, int32_t k[CB_Q])
{
    k[0] = S[i];
    for (int e = 1; e < CB_Q; e++) {
        const int c = (e & 1) ? i : g2_nbxy(G, x, y, g2_eq(e - 1), 1);
        const int s = t ? e : (e & 1) ? e + 1 : e - 1;
        k[g2_eq(e)] = S[(size_t)s * n + c];
    }
}

HD void g2_ep_kstore_xy(const g2b_geom_t &G, int16_t *S, int n, int i, int x, int y, int t, const int32_t k[CB_Q])
{
    S[i] = (int16_t)k[0];
    for (int e = 1; e < CB_Q; e++) {
        const int c = (e & 1) ? g2_nbxy(G, x, y, g2_eq(e), 1) : i;
        const int s = (e & 1) ? (t ? e + 1 : e) : (t ? e - 1 : e);
        S[(size_t)s * n + c] = (int16_t)k[g2_eq(e)];
    }
}

/* the same indices with the wrapped neighbour rows
   and columns computed once per cell, and 32-bit slot offsets (9 n < 2^31),
   instead of one wrap and one 64-bit product per direction. Same slots. */
struct g2_nbr { int r[3], c[3]; };                 /* row offsets y-1, y, y+1 (times nx); columns x-1, x, x+1 */

HD g2_nbr g2_mknbr(const g2b_geom_t &G, int x, int y)
{
    g2_nbr N;
    N.c[0] = x == 0 ? G.nx - 1 : x - 1; N.c[1] = x; N.c[2] = x == G.nx - 1 ? 0 : x + 1;
    const int ym = y == 0 ? G.ny - 1 : y - 1, yp = y == G.ny - 1 ? 0 : y + 1;
    N.r[0] = ym * G.nx; N.r[1] = y * G.nx; N.r[2] = yp * G.nx;
    return N;
}

HD int g2_nbn(const g2_nbr &N, int q, int sign) { return N.r[1 + sign * cb_cy(q)] + N.c[1 + sign * cb_cx(q)]; }

HD void g2_ep_kload_n(const g2_nbr &N, const int16_t *S, int n, int i, int t, int32_t k[CB_Q])
{
    k[0] = S[i];
#pragma unroll
    for (int e = 1; e < CB_Q; e++) {
        const int c = (e & 1) ? i : g2_nbn(N, g2_eq(e - 1), 1);
        const int s = t ? e : (e & 1) ? e + 1 : e - 1;
        k[g2_eq(e)] = S[(unsigned)(s * n + c)];
    }
}

HD void g2_ep_kstore_n(const g2_nbr &N, int16_t *S, int n, int i, int t, const int32_t k[CB_Q])
{
    S[i] = (int16_t)k[0];
#pragma unroll
    for (int e = 1; e < CB_Q; e++) {
        const int c = (e & 1) ? g2_nbn(N, g2_eq(e), 1) : i;
        const int s = (e & 1) ? (t ? e + 1 : e) : (t ? e - 1 : e);
        S[(unsigned)(s * n + c)] = (int16_t)k[g2_eq(e)];
    }
}

/* M = 0, every mode chosen at run time; M = 1, only
   --fint --enc32 --h3 with F = 8 (g2_fint_x); M = 2, only --psr
   (g2_plain_x). HK: hash keys from constant memory. FMA: collide_x<true>. */
#ifndef G2_MINB
#define G2_MINB 10                /* blocks of 128 per SM for M = 1: at most 48 registers */
#endif
template <bool XY, bool HK, int M, bool FMA>
__global__ void __launch_bounds__(128, M == 1 ? G2_MINB : 1) k_g2b_epf(g2b_geom_t G, int16_t *S, unsigned char *forced, uint32_t step,
                                                 cnt_t *cnt, int *list, unsigned *nlist)
{
    const int n = G.nx * G.ny;
    int i, x, y;
    if (XY) {                                             /* 2D launch */
        x = blockIdx.x * blockDim.x + threadIdx.x; y = blockIdx.y;
        if (x >= G.nx) return;
        i = y * G.nx + x;
    } else {
        i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;
        y = i / G.nx; x = i - y * G.nx;
    }
    const int t = step & 1, ob = G.obst[i];
    int32_t k[CB_Q], kout[CB_Q];
    g2_nbr N;
    if (XY) { N = g2_mknbr(G, x, y); g2_ep_kload_n(N, S, n, i, t, k); }
    else g2_ep_kload(G, S, n, i, t, k);
    int f = 0, ok = 1, offgrid = 0, clamp = 0;
    if (G.top_moving && ((ob && y == G.ny - 1 && g2_lid(G, G.obst, i)) ||
                         (!ob && step > 1 && (y == G.ny - 2 || y == 0)))) {
        ok = 0;                                           /* lid cell, or a fluid cell that may pull from it */
        if (!ob) {
            ok = 1;
            for (int q = 1; q < CB_Q; q++) if (g2_lid(G, G.obst, g2_nb(G, i, q, -1))) ok = 0;
        }
    }
    if (!ok) {
    } else if (ob) {
        for (int q = 0; q < CB_Q; q++) kout[q] = G.obst[XY ? g2_nbn(N, q, 1) : g2_nb(G, i, q, 1)] ? 0 : k[g2_opp(q)];
    } else if (M == 1) {                                 /* specialised */
        typename std::conditional<HK, KeyRng, HashRng>::type hr = {G.seed, step, (uint32_t)i, 0};
        unsigned nf = 0;
        float kv[CB_Q];
        for (int q = 0; q < CB_Q; q++) kv[q] = (float)k[q];
        ok = g2_fint_x<decltype(hr), FMA>(G, kv, G.kw, k, hr, 1, kout, &f, &offgrid, &nf);
        if (ok) {                                        /* one range test for the nine, saturate only if one is out */
            uint32_t any = 0;                            /* k + 32767 and k + 32768 both in [0, 2^16) iff |k| <= 32767 */
            for (int q = 0; q < CB_Q; q++) any |= (uint32_t)(kout[q] + 32767) | (uint32_t)(kout[q] + 32768);
            if (any >> 16)
                for (int q = 0; q < CB_Q; q++)
                    if (kout[q] > 32767 || kout[q] < -32767) { kout[q] = kout[q] > 0 ? 32767 : -32767; clamp++; }
        }
    } else if (M == 2) {
        typename std::conditional<HK, KeyRng, HashRng>::type hr = {G.seed, step, (uint32_t)i, 0};
        unsigned cl = 0;
        float kv[CB_Q];
        for (int q = 0; q < CB_Q; q++) kv[q] = (float)k[q];
        f = g2_plain_x<decltype(hr), FMA>(G, kv, G.kw, hr, kout, &cl);
        clamp = (int)cl;
    } else if (M == 0 && G.psr) {                        /* plain SR */
        HashRng hr = {G.seed, step, (uint32_t)i, 0};
        float tf[CB_Q];
        unsigned cl = 0;
        for (int q = 0; q < CB_Q; q++) tf[q] = cb_to_fp32(k[q], G.E);
        f = g2_plain(G, tf, hr, kout, &cl);
        clamp = (int)cl;
    } else if (M == 0 && G.fint) {                       /* one attempt here, the rest in pass 2 */
        HashRng hr = {G.seed, step, (uint32_t)i, 0};
        unsigned nf = 0;
        ok = g2_fint(G, k, hr, 1, kout, &f, &offgrid, &nf);
        if (ok)
            for (int q = 0; q < CB_Q; q++)
                if (kout[q] > 32767 || kout[q] < -32767) { kout[q] = kout[q] > 0 ? 32767 : -32767; clamp++; }
    } else if (M == 0) {
        int32_t T[3];
        float gf[CB_Q];
        cb_targets(k, T);
        collide_g<false>(k, G.E, G.om, gf);
        double g[CB_Q], t1 = (double)T[1];
        for (int q = 0; q < CB_Q; q++) g[q] = (double)gf[q];
        if (G.Fd != 0.0 && 1.0 + g[3] > G.Fd && 1.0 + g[6] > G.Fd && 1.0 + g[7] > G.Fd) {
            g[1] += G.Fd; g[5] += G.Fd; g[8] += G.Fd;
            g[3] -= G.Fd; g[6] -= G.Fd; g[7] -= G.Fd;
            t1 = ldexp(ldexp(t1, -G.E) + 12.0 * G.Fd, G.E);     /* g2_cell: T[1] += 12 Fd; g2_attempt: T[1] / 2^-E */
            f = 1;
        }
        float g2[CB_Q], amax = 0;                          /* (float)g: g2_attempt's gf */
        double damax = 0;
        for (int q = 0; q < CB_Q; q++) g2[q] = (float)g[q];
        if (f) for (int q = 0; q < CB_Q; q++) damax = fmax(damax, fabs(g[q]));
        else { for (int q = 0; q < CB_Q; q++) amax = fmaxf(amax, fabsf(g2[q])); damax = amax; }   /* exact either way */
        if (damax == 0.0) {
            for (int q = 0; q < CB_Q; q++) kout[q] = 0;
        } else if (ldexp(damax, G.E) <= ldexp(1.0, WMAX - 1) - 1) {        /* sh = 0 */
            double tt[3] = {(double)T[0], t1, (double)T[2]};
            uint32_t j = 0, r[CB_Q];
            if (G.rng1)                                                  /* the nine hashes of attempt 0 */
                for (int q = 0; q < CB_Q; q++) r[q] = sr_rand(G.seed, step, (uint32_t)q, (uint32_t)i);
            if (t1 != floor(t1)) {                                       /* g2_attempt: draws 0..2, or rng1 */
                offgrid = 1;
                double fl = floor(tt[0]);
                double u0 = G.rng1 ? g2_u24(r[0]) : (double)sr_rand(G.seed, step, j++, (uint32_t)i) * 2.3283064365386963e-10;
                tt[0] = fl + (u0 < tt[0] - fl ? 1.0 : 0.0);
                double par = fabs(fmod(tt[0], 2.0));
                for (int d = 1; d < 3; d++) {
                    double x = (tt[d] - par) / 2.0, f2 = floor(x);
                    double u = G.rng1 ? g2_u24(r[d]) : (double)sr_rand(G.seed, step, j++, (uint32_t)i) * 2.3283064365386963e-10;
                    tt[d] = 2.0 * (f2 + (u < x - f2 ? 1.0 : 0.0)) + par;
                }
            }
            int32_t ti[3] = {(int32_t)tt[0], (int32_t)tt[1], (int32_t)tt[2]};
            for (int q = 0; q < CB_Q; q++)
                r[q] = (G.rng1 ? r[q] : sr_rand(G.seed, step, j + q, (uint32_t)i)) >> (32 - G.F);
            ok = cb_enc_round<0>(g2, G.E, G.F, ti, r, kout);
            if (ok)
                for (int q = 0; q < CB_Q; q++)
                    if (kout[q] > 32767 || kout[q] < -32767) { kout[q] = kout[q] > 0 ? 32767 : -32767; clamp++; }
        } else
            ok = 0;
    }
    if (!ok) { list[atomicAdd(nlist, 1u)] = i; return; }
    if (forced) forced[i] = (unsigned char)f;
    if (XY) g2_ep_kstore_n(N, S, n, i, t, kout);
    else g2_ep_kstore(G, S, n, i, t, kout);
    cnt_add(&cnt[G2B_OFFGRID], offgrid);
    cnt_add(&cnt[G2B_CLAMP], clamp);
}

__global__ void __launch_bounds__(128) k_g2b_epf_general(g2b_geom_t G, int16_t *S, unsigned char *forced, uint32_t step,
                                                         cnt_t *cnt, const int *list, const unsigned *nlist)
{
    const int n = G.nx * G.ny, t = step & 1;
    const unsigned m = *nlist;
    for (unsigned w = blockIdx.x * blockDim.x + threadIdx.x; w < m; w += gridDim.x * blockDim.x) {
        const int i = list[w], ob = G.obst[i], x = i % G.nx, y = i / G.nx;
        int32_t k[CB_Q], kout[CB_Q];
        g2_ep_kload(G, S, n, i, t, k);
        double tq[CB_Q], o[CB_Q];
        unsigned char dead[CB_Q];
        for (int q = 0; q < CB_Q; q++) {
            tq[q] = ldexp((double)k[q], -G.E);
            if (q && step > 1 && !ob && g2_lid(G, G.obst, g2_nb(G, i, q, -1))) tq[q] += g2_lid_term(G, q);
            dead[q] = ob && G.obst[g2_nb(G, i, q, 1)];
        }
        unsigned cc[G2B_NCNT] = {0};
        HashRng r = {G.seed, step, (uint32_t)i, 0};
        int f = g2_cell<false>(G, x, y, ob, dead, tq, r, o, cc);
        int lid = g2_lid(G, G.obst, i);
        for (int q = 0; q < CB_Q; q++) {
            double v = o[q];
            if (lid && !dead[q]) v -= g2_lid_term(G, q);
            double K = ldexp(v, G.E);
            if (K != floor(K) || K > 32767 || K < -32767) { cc[G2B_CLAMP]++; K = fmax(-32767.0, fmin(32767.0, nearbyint(K))); }
            kout[q] = (int32_t)K;
        }
        if (forced) forced[i] = (unsigned char)f;
        g2_ep_kstore(G, S, n, i, t, kout);
        if (!ob) cc[G2B_SLOW]++;
        for (int j = 0; j < G2B_NCNT; j++) cnt_add(&cnt[j], cc[j]);
    }
}

/* ---------------- Esoteric-Pull in fields of w bits ----------------
   The slots of the in-place lattice (plane p = slot, cell c: S[p * n + c]
   of the int16 layout) hold the same integers k in fields of w bits
   (10 <= w <= 16). Each row of a plane is cut into packets of 32 cells
   (x0 = 32 m .. 32 m + 31; the last one of a row may be partial); a packet
   is w words of 32 bits, field j at bits j w .. j w + w - 1 of the packet.
   Code -2^(w-1) is an escape: the value (any int16) is in a hash table.

   Who writes what. In Esoteric-Pull a cell writes exactly the slots it
   reads, and on a given plane and step all cells read at the same offset
   (0, or one lattice vector). A warp is 32 cells x0 .. x0 + 31 of one row
   (2D launch); on a plane with offset (dx, dy) it reads and writes cells
   x0 + dx .. x0 + 31 + dx of row y + dy. The lanes whose cell falls in the
   packet at x0 of that row (home lanes) are gathered by shuffles into
   field order, and lane m < w assembles word m: a word whose fields are
   all written by this warp is stored as a whole; a word that also holds
   fields of another warp or of a cell that writes nothing in this pass
   (a cell left to pass 2) is changed with atomicAnd / atomicOr on its own
   bits only. The lane whose cell is in the neighbouring packet (dx = +-1;
   one per warp) writes its field with atomicAnd / atomicOr. So no word is
   stored whole while another thread changes part of it.

   Escapes. Table T[s & 1] holds the escapes stored at step s, key
   (s << 32) | slot, open addressing with linear probing. Step s inserts
   into T[s & 1] (claiming entries whose step is not s) and looks up the
   values stored at step s - 1 in T[(s - 1) & 1], which nobody changes
   during step s. A table with no free entry within PW_PROBE probes, or an
   entry not found, counts as an escape error (G2B_EERR).

   The integers are the same as in the int16 layout: same bits as the fast
   kernel, with the same host emulation. */
struct pw_t {
    uint32_t *P;                         /* [plane][row][packet][w] */
    unsigned long long *K[2];            /* escape keys by parity of the storing step */
    int16_t *V[2];
    uint32_t cmask;                      /* table capacity - 1 */
    int w, npk;                          /* field width, packets per row */
};
#define PW_EMPTY 0xFFFFFFFFFFFFFFFFull
#define PW_PROBE 64
#define PW_MISS 0x7fffffff

HD size_t pw_base(const pw_t &W, int ny, int p, int row, int pk) { return (((size_t)p * ny + row) * W.npk + pk) * (size_t)W.w; }

/* plane p at step parity t: the lattice vector d of its offset (0: none),
   the direction a cell loads from it and the one it stores to it */
HD void pw_plane(int p, int t, int *d, int *lq, int *sq)
{
    if (p == 0) { *d = 0; *lq = *sq = 0; return; }
    const int b = (p & 1) ? p : p - 1, partner = (p & 1) ? p + 1 : p - 1;
    *d = ((p & 1) == t) ? 0 : g2_eq(b);
    *lq = t ? g2_eq(p) : g2_eq(partner);
    *sq = t ? g2_eq(partner) : g2_eq(p);
}

HD uint32_t pw_get1(const pw_t &W, int ny, int p, int row, int xc)
{
    const int w = W.w, b = (xc & 31) * w, off = b & 31;
    const size_t a = pw_base(W, ny, p, row, xc >> 5) + (b >> 5);
    uint32_t r = W.P[a] >> off;
    if (off + w > 32) r |= W.P[a + 1] << (32 - off);
    return r & ((1u << w) - 1);
}

__device__ __forceinline__ void pw_put1(const pw_t &W, int ny, int p, int row, int xc, uint32_t code)
{
    const int w = W.w, b = (xc & 31) * w, off = b & 31;
    const uint32_t mask = (1u << w) - 1;
    uint32_t *a = W.P + pw_base(W, ny, p, row, xc >> 5) + (b >> 5);
    atomicAnd(a, ~(mask << off)); atomicOr(a, code << off);
    if (off + w > 32) { atomicAnd(a + 1, ~(mask >> (32 - off))); atomicOr(a + 1, code >> (32 - off)); }
}

__device__ __forceinline__ int pw_lookup(const pw_t &W, uint32_t tag, uint32_t slot)
{
    const unsigned long long key = ((unsigned long long)tag << 32) | slot, *K = W.K[tag & 1];
    uint32_t h = hash32(slot) & W.cmask;
    for (int c = 0; c < PW_PROBE; c++, h = (h + 1) & W.cmask) {
        const unsigned long long e = K[h];
        if (e == key) return W.V[tag & 1][h];
        if ((uint32_t)(e >> 32) != tag) break;
    }
    return PW_MISS;
}

__device__ __forceinline__ int pw_insert(const pw_t &W, uint32_t tag, uint32_t slot, int v)
{
    const unsigned long long key = ((unsigned long long)tag << 32) | slot;
    unsigned long long *K = W.K[tag & 1];
    uint32_t h = hash32(slot) & W.cmask;
    for (int c = 0; c < PW_PROBE; c++, h = (h + 1) & W.cmask) {
        unsigned long long e = K[h];
        while ((uint32_t)(e >> 32) != tag) {
            const unsigned long long o = atomicCAS(&K[h], e, key);
            if (o == e) { W.V[tag & 1][h] = (int16_t)v; return 1; }
            e = o;
        }
    }
    return 0;
}

/* raw field -> k (escape: from the table of the previous step) */
__device__ __forceinline__ int pw_decode(const pw_t &W, uint32_t raw, uint32_t step, uint32_t slot, int *eerr)
{
    const int w = W.w;
    if (raw != 1u << (w - 1)) return (int32_t)(raw << (32 - w)) >> (32 - w);
    const int v = pw_lookup(W, step - 1, slot);
    if (v == PW_MISS) { (*eerr)++; return 0; }
    return v;
}

/* k -> raw field (escape: into the table of this step) */
__device__ __forceinline__ uint32_t pw_encode(const pw_t &W, int v, uint32_t step, uint32_t slot, int *nesc, int *eerr)
{
    const int w = W.w, lim = 1 << (w - 1);
    if (v > -lim && v < lim) return (uint32_t)v & ((1u << w) - 1);
    (*nesc)++;
    if (!pw_insert(W, step, slot, v)) (*eerr)++;
    return (uint32_t)lim;
}

/* the cell update of pass 1 (k_g2b_epf with XY, M = 1 or 2): 0 if the cell
   is left to pass 2 */
template <bool HK, int M, bool FMA>
__device__ __forceinline__ int g2_fastcell(const g2b_geom_t &G, int i, int x, int y, uint32_t step,
                                           const int32_t k[CB_Q], int32_t kout[CB_Q], int *f, int *offgrid, int *clamp)
{
    const int ob = G.obst[i];
    int ok = 1;
    if (G.top_moving && ((ob && y == G.ny - 1 && g2_lid(G, G.obst, i)) ||
                         (!ob && step > 1 && (y == G.ny - 2 || y == 0)))) {
        ok = 0;
        if (!ob) {
            ok = 1;
            for (int q = 1; q < CB_Q; q++) if (g2_lid(G, G.obst, g2_nb(G, i, q, -1))) ok = 0;
        }
    }
    if (!ok) return 0;
    if (ob) {
        for (int q = 0; q < CB_Q; q++) kout[q] = G.obst[g2_nbxy(G, x, y, q, 1)] ? 0 : k[g2_opp(q)];
        return 1;
    }
    typename std::conditional<HK, KeyRng, HashRng>::type hr = {G.seed, step, (uint32_t)i, 0};
    float kv[CB_Q];
    for (int q = 0; q < CB_Q; q++) kv[q] = (float)k[q];
    if (M == 1) {
        unsigned nf = 0;
        ok = g2_fint_x<decltype(hr), FMA>(G, kv, G.kw, k, hr, 1, kout, f, offgrid, &nf);
        if (ok)
            for (int q = 0; q < CB_Q; q++)
                if (kout[q] > 32767 || kout[q] < -32767) { kout[q] = kout[q] > 0 ? 32767 : -32767; (*clamp)++; }
    } else {
        unsigned cl = 0;
        *f = g2_plain_x<decltype(hr), FMA>(G, kv, G.kw, hr, kout, &cl);
        *clamp = (int)cl;
    }
    return ok;
}

/* the plane map of pw_plane at compile time (pass 1 keeps k and kout in registers) */
__host__ __device__ constexpr int pw_eq(int e) { return e == 2 ? 3 : e == 3 ? 2 : e == 6 ? 7 : e == 7 ? 6 : e; }
__host__ __device__ constexpr int pw_cd(int p, int t) { return p == 0 ? 0 : ((p & 1) == t) ? 0 : pw_eq((p & 1) ? p : p - 1); }
__host__ __device__ constexpr int pw_clq(int p, int t) { return p == 0 ? 0 : t ? pw_eq(p) : pw_eq((p & 1) ? p + 1 : p - 1); }
__host__ __device__ constexpr int pw_csq(int p, int t) { return p == 0 ? 0 : t ? pw_eq((p & 1) ? p + 1 : p - 1) : pw_eq(p); }
__host__ __device__ constexpr int pw_ccx(int q) { return (q == 1 || q == 5 || q == 8) ? 1 : (q == 3 || q == 6 || q == 7) ? -1 : 0; }
__host__ __device__ constexpr int pw_ccy(int q) { return (q == 2 || q == 5 || q == 6) ? 1 : (q == 4 || q == 7 || q == 8) ? -1 : 0; }

struct pw_warp {                          /* per-thread constants of pass 1 */
    int lane, x, y, x0, nx, n, act, pk, w, rs, ps, L;
    int ro[3];                            /* word index of the home packet in rows y - 1, y, y + 1 (plane 0) */
    int xx[3];                            /* columns x - 1, x, x + 1 (periodic) */
    int xf[3];                            /* the cell of the neighbouring packet for dx = -1, +1 (or -1: none) */
    uint32_t mask;
    uint32_t *sw;                         /* this warp's words, [CB_Q][PW_SW] in shared memory */
    uint32_t *sd;                         /* this warp's deltas, [CB_Q][PW_SW] */
};
#define PW_SW 18                          /* words 0..w-1: home packet; 16, 17: the neighbour's field */

/* the escape paths, out of line (rare) */
__device__ __noinline__ int pw_esc_get(const pw_t &W, uint32_t step, uint32_t slot, int *eerr)
{
    const int v = pw_lookup(W, step - 1, slot);
    if (v == PW_MISS) { (*eerr)++; return 0; }
    return v;
}
__device__ __noinline__ void pw_esc_put(const pw_t &W, uint32_t step, uint32_t slot, int v, int *eerr)
{
    if (!pw_insert(W, step, slot, v)) (*eerr)++;
}

/* Load of plane P into shared memory: lane m < w word m of the home packet;
   lanes 16 and 17 the (one or two) words holding the field of the
   neighbouring packet that this warp's edge cell reads (dx = +-1). */
template <int P, int T, int WB>
__device__ __forceinline__ uint32_t pw_gload(const pw_t &W, const pw_warp &c)
{
    constexpr int d = pw_cd(P, T), DX = pw_ccx(d), DY = pw_ccy(d);
    const int base = P * c.ps + c.ro[DY + 1];
    if (c.lane < WB) return W.P[base + c.lane];
    if (DX != 0 && (c.lane == 16 || c.lane == 17)) {
        const int xf = c.xf[DX + 1];
        if (xf >= 0) {
            const int b = (xf & 31) * WB, wi = (b >> 5) + (c.lane - 16);
            if (wi < WB) return W.P[base + ((xf >> 5) - c.pk) * WB + wi];
        }
    }
    return 0u;
}

/* this lane's field on plane P: word index in shared memory and bit offset */
template <int P, int T, int WB>
__device__ __forceinline__ void pw_pos(const pw_warp &c, int *i, int *off)
{
    constexpr int DX = pw_ccx(pw_cd(P, T));
    const int jt = c.xx[DX + 1] - c.x0;
    if (jt >= 0 && jt < 32) { const int b = jt * WB; *i = b >> 5; *off = b & 31; }
    else { const int b = (c.xx[DX + 1] & 31) * WB; *i = 16; *off = b & 31; }
}

template <int P, int T, int WB>
__device__ __forceinline__ void pw_take(const g2b_geom_t &G, const pw_t &W, const pw_warp &c, uint32_t step,
                                        int32_t k[CB_Q], int *eerr)
{
    constexpr int d = pw_cd(P, T), lq = pw_clq(P, T), DX = pw_ccx(d), DY = pw_ccy(d);
    int i, off;
    pw_pos<P, T, WB>(c, &i, &off);
    const uint32_t *s = c.sw + P * PW_SW;
    uint32_t r = s[i] >> off;
    if (off + WB > 32) r |= s[i + 1] << (32 - off);
    r &= ((1u << WB) - 1);
    constexpr int w = WB;
    if (r == 1u << (w - 1)) {
        if (c.act) {
            const int row = c.ro[DY + 1] / c.rs, xt = c.xx[DX + 1];
            k[lq] = pw_esc_get(W, step, (uint32_t)(P * c.n + row * c.nx + xt), eerr);
        }
    } else k[lq] = (int32_t)(r << (32 - w)) >> (32 - w);
}

/* the owner lane XORs (old ^ new) of its field into the warp's deltas */
template <int P, int T, int WB>
__device__ __forceinline__ void pw_put(const pw_t &W, const pw_warp &c, uint32_t step, const int32_t kout[CB_Q],
                                       int *nesc, int *eerr)
{
    constexpr int d = pw_cd(P, T), sq = pw_csq(P, T), DX = pw_ccx(d), DY = pw_ccy(d);
    constexpr int w = WB, lim = 1 << (w - 1);
    const int v = kout[sq];
    uint32_t code = (uint32_t)v & ((1u << WB) - 1);
    if (v <= -lim || v >= lim) {
        code = (uint32_t)lim; (*nesc)++;
        const int row = c.ro[DY + 1] / c.rs, xt = c.xx[DX + 1];
        pw_esc_put(W, step, (uint32_t)(P * c.n + row * c.nx + xt), v, eerr);
    }
    int i, off;
    pw_pos<P, T, WB>(c, &i, &off);
    const uint32_t *s = c.sw + P * PW_SW;
    uint32_t old = s[i] >> off;
    if (off + w > 32) old |= s[i + 1] << (32 - off);
    const uint32_t dl = (code ^ old) & ((1u << WB) - 1);
    if (dl) {
        atomicXor(&c.sd[P * PW_SW + i], dl << off);
        if (off + w > 32) atomicXor(&c.sd[P * PW_SW + i + 1], dl >> (32 - off));
    }
}

/* lane m < w stores word m of the home packet: whole when every field of it
   belongs to this warp (regular warp, not the word holding the neighbour's
   field), otherwise its delta by atomicXor; lanes 16, 17 XOR the deltas of
   the neighbour's words */
template <int P, int T, int WB>
__device__ __forceinline__ void pw_wstore(const pw_t &W, const pw_warp &c, int reg)
{
    constexpr int d = pw_cd(P, T), DX = pw_ccx(d), DY = pw_ccy(d);
    const int base = P * c.ps + c.ro[DY + 1];
    if (c.lane < WB) {
        const uint32_t dw = c.sd[P * PW_SW + c.lane];
        uint32_t *a = W.P + base + c.lane;
        const int edge = (DX > 0 && c.lane == 0) || (DX < 0 && c.lane == WB - 1);
        if (reg && !edge) *a = c.sw[P * PW_SW + c.lane] ^ dw;
        else if (dw) atomicXor(a, dw);
    } else if (DX != 0 && (c.lane == 16 || c.lane == 17)) {
        const uint32_t dw = c.sd[P * PW_SW + c.lane];
        const int xf = c.xf[DX + 1];
        if (dw && xf >= 0) {
            const int b = (xf & 31) * WB, wi = (b >> 5) + (c.lane - 16);
            atomicXor(W.P + base + ((xf >> 5) - c.pk) * WB + wi, dw);
        }
    }
}

#define PW_ALL(F, ...) F<0, T, WB>(__VA_ARGS__); F<1, T, WB>(__VA_ARGS__); F<2, T, WB>(__VA_ARGS__); F<3, T, WB>(__VA_ARGS__); \
    F<4, T, WB>(__VA_ARGS__); F<5, T, WB>(__VA_ARGS__); F<6, T, WB>(__VA_ARGS__); F<7, T, WB>(__VA_ARGS__); F<8, T, WB>(__VA_ARGS__)

/* pass 1 on the packed lattice; T = step parity, WB = field width */
template <bool HK, int M, bool FMA, int T, int WB>
__global__ void __launch_bounds__(128) k_g2b_epw(g2b_geom_t G, pw_t W, unsigned char *forced, uint32_t step,
                                                 cnt_t *cnt, int *list, unsigned *nlist)
{
    __shared__ uint32_t smw[4][CB_Q * PW_SW], smd[4][CB_Q * PW_SW];
    pw_warp c;
    c.lane = threadIdx.x & 31; c.x = blockIdx.x * blockDim.x + threadIdx.x; c.y = blockIdx.y; c.x0 = c.x - c.lane;
    if (c.x0 >= G.nx) return;                             /* whole warps only */
    c.nx = G.nx; c.n = c.nx * G.ny; c.act = c.x < c.nx; c.pk = c.x0 >> 5;
    c.L = min(32, c.nx - c.x0);
    c.rs = W.npk * WB; c.ps = G.ny * c.rs;
    {
        const int ym = c.y == 0 ? G.ny - 1 : c.y - 1, yp = c.y == G.ny - 1 ? 0 : c.y + 1;
        c.ro[0] = ym * c.rs + c.pk * WB; c.ro[1] = c.y * c.rs + c.pk * WB; c.ro[2] = yp * c.rs + c.pk * WB;
    }
    c.xx[0] = c.x == 0 ? c.nx - 1 : c.x - 1; c.xx[1] = c.x; c.xx[2] = c.x >= c.nx - 1 ? c.x + 1 - c.nx : c.x + 1;
    {
        const int xm = c.x0 == 0 ? c.nx - 1 : c.x0 - 1, xp = c.x0 + c.L == c.nx ? 0 : c.x0 + c.L;
        c.xf[0] = (xm >> 5) != c.pk ? xm : -1; c.xf[1] = -1; c.xf[2] = (xp >> 5) != c.pk ? xp : -1;
    }
    c.sw = smw[threadIdx.x >> 5]; c.sd = smd[threadIdx.x >> 5];
    const int i = c.y * c.nx + (c.act ? c.x : c.x0);
    {                                                     /* the nine global loads first, then shared memory */
        const uint32_t v0 = pw_gload<0, T, WB>(W, c), v1 = pw_gload<1, T, WB>(W, c), v2 = pw_gload<2, T, WB>(W, c),
                       v3 = pw_gload<3, T, WB>(W, c), v4 = pw_gload<4, T, WB>(W, c), v5 = pw_gload<5, T, WB>(W, c),
                       v6 = pw_gload<6, T, WB>(W, c), v7 = pw_gload<7, T, WB>(W, c), v8 = pw_gload<8, T, WB>(W, c);
        if (c.lane < PW_SW) {
            uint32_t *s = c.sw + c.lane, *z = c.sd + c.lane;
            s[0] = v0; s[PW_SW] = v1; s[2 * PW_SW] = v2; s[3 * PW_SW] = v3; s[4 * PW_SW] = v4;
            s[5 * PW_SW] = v5; s[6 * PW_SW] = v6; s[7 * PW_SW] = v7; s[8 * PW_SW] = v8;
            z[0] = 0; z[PW_SW] = 0; z[2 * PW_SW] = 0; z[3 * PW_SW] = 0; z[4 * PW_SW] = 0;
            z[5 * PW_SW] = 0; z[6 * PW_SW] = 0; z[7 * PW_SW] = 0; z[8 * PW_SW] = 0;
        }
    }
    __syncwarp();
    int32_t k[CB_Q], kout[CB_Q];
    int nesc = 0, eerr = 0;
    PW_ALL(pw_take, G, W, c, step, k, &eerr);
    int f = 0, offgrid = 0, clamp = 0, ok = 0;
    if (c.act) {
        ok = g2_fastcell<HK, M, FMA>(G, i, c.x, c.y, step, k, kout, &f, &offgrid, &clamp);
        if (!ok) list[atomicAdd(nlist, 1u)] = i;
    }
    const int own = c.act && ok;
    if (own) { PW_ALL(pw_put, W, c, step, kout, &nesc, &eerr); }
    const int reg = __all_sync(0xffffffffu, own) && c.L == 32;
    __syncwarp();
    PW_ALL(pw_wstore, W, c, reg);
    if (ok) {
        if (forced) forced[i] = (unsigned char)f;
        cnt_add(&cnt[G2B_OFFGRID], offgrid);
        cnt_add(&cnt[G2B_CLAMP], clamp);
    }
    if (nesc) atomicAdd(&cnt[G2B_ESC], (cnt_t)nesc);
    if (eerr) atomicAdd(&cnt[G2B_EERR], (cnt_t)eerr);
}

/* pass 2 on the packed lattice: k_g2b_epf_general with field loads and
   atomic field stores */
__global__ void __launch_bounds__(128) k_g2b_epw_general(g2b_geom_t G, pw_t W, unsigned char *forced, uint32_t step,
                                                         cnt_t *cnt, const int *list, const unsigned *nlist)
{
    const int n = G.nx * G.ny, t = step & 1;
    const unsigned m = *nlist;
    for (unsigned u = blockIdx.x * blockDim.x + threadIdx.x; u < m; u += gridDim.x * blockDim.x) {
        const int i = list[u], ob = G.obst[i], x = i % G.nx, y = i / G.nx;
        int32_t k[CB_Q];
        int nesc = 0, eerr = 0;
        for (int p = 0; p < CB_Q; p++) {
            int d, lq, sq;
            pw_plane(p, t, &d, &lq, &sq);
            int row = y + cb_cy(d), xt = x + cb_cx(d);
            row += row < 0 ? G.ny : row >= G.ny ? -G.ny : 0;
            xt += xt < 0 ? G.nx : xt >= G.nx ? -G.nx : 0;
            k[lq] = pw_decode(W, pw_get1(W, G.ny, p, row, xt), step, (uint32_t)(p * n + row * G.nx + xt), &eerr);
        }
        double tq[CB_Q], o[CB_Q];
        unsigned char dead[CB_Q];
        for (int q = 0; q < CB_Q; q++) {
            tq[q] = ldexp((double)k[q], -G.E);
            if (q && step > 1 && !ob && g2_lid(G, G.obst, g2_nb(G, i, q, -1))) tq[q] += g2_lid_term(G, q);
            dead[q] = ob && G.obst[g2_nb(G, i, q, 1)];
        }
        unsigned cc[G2B_NCNT] = {0};
        HashRng r = {G.seed, step, (uint32_t)i, 0};
        int f = g2_cell<false>(G, x, y, ob, dead, tq, r, o, cc);
        int lid = g2_lid(G, G.obst, i);
        int32_t kout[CB_Q];
        for (int q = 0; q < CB_Q; q++) {
            double v = o[q];
            if (lid && !dead[q]) v -= g2_lid_term(G, q);
            double K = ldexp(v, G.E);
            if (K != floor(K) || K > 32767 || K < -32767) { cc[G2B_CLAMP]++; K = fmax(-32767.0, fmin(32767.0, nearbyint(K))); }
            kout[q] = (int32_t)K;
        }
        if (forced) forced[i] = (unsigned char)f;
        for (int p = 0; p < CB_Q; p++) {
            int d, lq, sq;
            pw_plane(p, t, &d, &lq, &sq);
            int row = y + cb_cy(d), xt = x + cb_cx(d);
            row += row < 0 ? G.ny : row >= G.ny ? -G.ny : 0;
            xt += xt < 0 ? G.nx : xt >= G.nx ? -G.nx : 0;
            const uint32_t slot = (uint32_t)(p * n + row * G.nx + xt);
            pw_put1(W, G.ny, p, row, xt, pw_encode(W, kout[sq], step, slot, &nesc, &eerr));
        }
        if (!ob) cc[G2B_SLOW]++;
        cc[G2B_ESC] += nesc; cc[G2B_EERR] += eerr;
        for (int j = 0; j < G2B_NCNT; j++) cnt_add(&cnt[j], cc[j]);
    }
}

static struct {
    g2b_geom_t g;            /* device pointers for obst and dead */
    dlat_t A, B;
    int16_t *S;              /* in place */
    uint32_t last;           /* last step run (in place: parity of the stored pattern) */
    std::vector<unsigned char> hobst;
    unsigned char *forced;
    cnt_t *cnt;
    int *list;               /* cells left to the general pass */
    unsigned *nlist;
    pw_t W;                  /* packed lattice (W.P != nullptr) */
    int n;
    char name[320];
} D;

static int check_fixed(double v, int E)
{
    double k = ldexp(v, E);
    return k == floor(k) && fabs(k) <= 32767;
}

/* host side of the escape table (initial state, read-back) */
static int pw_hinsert(std::vector<unsigned long long> &K, std::vector<int16_t> &V, uint32_t cmask, uint32_t tag,
                      uint32_t slot, int v)
{
    uint32_t h = hash32(slot) & cmask;
    for (int c = 0; c < PW_PROBE; c++, h = (h + 1) & cmask)
        if ((uint32_t)(K[h] >> 32) != tag) { K[h] = ((unsigned long long)tag << 32) | slot; V[h] = (int16_t)v; return 1; }
    return 0;
}

static int pw_hlookup(const std::vector<unsigned long long> &K, const std::vector<int16_t> &V, uint32_t cmask,
                      uint32_t tag, uint32_t slot)
{
    const unsigned long long key = ((unsigned long long)tag << 32) | slot;
    uint32_t h = hash32(slot) & cmask;
    for (int c = 0; c < PW_PROBE; c++, h = (h + 1) & cmask) {
        if (K[h] == key) return V[h];
        if ((uint32_t)(K[h] >> 32) != tag) break;
    }
    return PW_MISS;
}

/* the int16 slots S[p * n + c] -> fields of w bits, escapes stored at step 0 */
static int pw_init(const g2b_geom_t *g, const std::vector<int16_t> &S)
{
    const int n = g->nx * g->ny, w = g->pw, lim = 1 << (w - 1);
    pw_t &W = D.W;
    W.w = w; W.npk = (g->nx + 31) / 32;
    int L = g->esc_log2;
    if (L == 0) {   /* auto: about 9n / 2^(w-8) entries, clamped to 2^16..2^30 */
        L = 0;
        while ((1ull << L) < (unsigned long long)CB_Q * n) L++;
        L -= w - 8;
        L = L < 16 ? 16 : L > 30 ? 30 : L;
    }
    long nesc = 0;
    for (size_t s = 0; s < (size_t)CB_Q * n; s++) nesc += S[s] <= -lim || S[s] >= lim;
    if (nesc > (1l << L) / 2) {
        fprintf(stderr, "g2b_gpu_init: %ld of %ld initial values (%.2e) do not fit in %d bits; escape table of 2^%d entries too small (--esc-cap)\n",
                nesc, (long)CB_Q * n, (double)nesc / ((double)CB_Q * n), w, L);
        return 0;
    }
    const uint32_t cap = 1u << L;
    W.cmask = cap - 1;
    const size_t nw = (size_t)CB_Q * g->ny * W.npk * w;
    std::vector<uint32_t> P(nw, 0u);
    std::vector<unsigned long long> K(cap, PW_EMPTY);
    std::vector<int16_t> V(cap, 0);
    for (int p = 0; p < CB_Q; p++)
        for (int row = 0; row < g->ny; row++)
            for (int xc = 0; xc < g->nx; xc++) {
                const uint32_t slot = (uint32_t)(p * n + row * g->nx + xc);
                const int v = S[slot];
                uint32_t code = (uint32_t)v & ((1u << w) - 1);
                if (v <= -lim || v >= lim) {
                    code = (uint32_t)lim;
                    if (!pw_hinsert(K, V, W.cmask, 0, slot, v)) { fprintf(stderr, "g2b_gpu_init: escape table full (2^%d entries; raise --esc-cap)\n", L); return 0; }
                }
                const int b = (xc & 31) * w, off = b & 31;
                const size_t a = pw_base(W, g->ny, p, row, xc >> 5) + (b >> 5);
                P[a] |= code << off;
                if (off + w > 32) P[a + 1] |= code >> (32 - off);
            }
    CK(cudaMalloc(&W.P, sizeof(uint32_t) * nw));
    CK(cudaMemcpy(W.P, P.data(), sizeof(uint32_t) * nw, cudaMemcpyHostToDevice));
    for (int s = 0; s < 2; s++) {
        CK(cudaMalloc(&W.K[s], sizeof(unsigned long long) * cap)); CK(cudaMalloc(&W.V[s], sizeof(int16_t) * cap));
        CK(cudaMemset(W.V[s], 0, sizeof(int16_t) * cap));
    }
    CK(cudaMemcpy(W.K[0], K.data(), sizeof(unsigned long long) * cap, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(W.V[0], V.data(), sizeof(int16_t) * cap, cudaMemcpyHostToDevice));
    CK(cudaMemset(W.K[1], 0xff, sizeof(unsigned long long) * cap));
    return 1;
}

/* fields -> int16 slots, escapes of the last step; returns the entries not found */
static long pw_unpack(std::vector<int16_t> &S)
{
    const int n = D.n, w = D.W.w, ny = D.g.ny, nx = D.g.nx;
    const size_t nw = (size_t)CB_Q * ny * D.W.npk * w;
    const uint32_t cap = D.W.cmask + 1, tag = D.last;
    std::vector<uint32_t> P(nw);
    std::vector<unsigned long long> K(cap);
    std::vector<int16_t> V(cap);
    CK(cudaMemcpy(P.data(), D.W.P, sizeof(uint32_t) * nw, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(K.data(), D.W.K[tag & 1], sizeof(unsigned long long) * cap, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(V.data(), D.W.V[tag & 1], sizeof(int16_t) * cap, cudaMemcpyDeviceToHost));
    pw_t H = D.W;
    H.P = P.data();
    long miss = 0;
    S.assign((size_t)n * CB_Q, 0);
    for (int p = 0; p < CB_Q; p++)
        for (int row = 0; row < ny; row++)
            for (int xc = 0; xc < nx; xc++) {
                const uint32_t slot = (uint32_t)(p * n + row * nx + xc), raw = pw_get1(H, ny, p, row, xc);
                int v = (int32_t)(raw << (32 - w)) >> (32 - w);
                if (raw == 1u << (w - 1)) {
                    v = pw_hlookup(K, V, D.W.cmask, tag, slot);
                    if (v == PW_MISS) { miss++; v = 0; }
                }
                S[slot] = (int16_t)v;
            }
    return miss;
}

extern "C" int g2b_gpu_init(const g2b_geom_t *g, const double *G, const unsigned char *forced)
{
    int n = g->nx * g->ny;
    D.n = n; D.g = *g;
    cudaDeviceProp dp;
    CK(cudaGetDeviceProperties(&dp, 0));
    snprintf(D.name, sizeof D.name, "%s (sm_%d%d)", dp.name, dp.major, dp.minor);
    unsigned char *ob, *dd;
    CK(cudaMalloc(&ob, n)); CK(cudaMalloc(&dd, (size_t)n * CB_Q));
    CK(cudaMemcpy(ob, g->obst, n, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dd, g->dead, (size_t)n * CB_Q, cudaMemcpyHostToDevice));
    D.g.obst = ob; D.g.dead = dd;
    D.last = 0;
    D.hobst.assign(g->obst, g->obst + n);
    CK(cudaMalloc(&D.forced, n)); CK(cudaMalloc(&D.cnt, sizeof(cnt_t) * G2B_NCNT));
    CK(cudaMemset(D.cnt, 0, sizeof(cnt_t) * G2B_NCNT));
    CK(cudaMalloc(&D.list, sizeof(int) * n)); CK(cudaMalloc(&D.nlist, sizeof(unsigned)));
    CK(cudaMemcpy(D.forced, forced, n, cudaMemcpyHostToDevice));
    if (g->inplace) {                       /* initial state with the store pattern of an even step */
        std::vector<int16_t> S((size_t)n * CB_Q, 0);
        for (int i = 0; i < n; i++)
            for (int e = 0; e < CB_Q; e++) {
                int q = g2_eq(e), c = i, sl = 0;
                double v = G[i * CB_Q + q];
                if (!check_fixed(v, g->E)) { fprintf(stderr, "g2b_gpu_init: cell %d q %d not on 2^-%d in 16 bits\n", i, q, g->E); return 0; }
                if (e) g2_ep_store(*g, i, e, 0, &c, &sl);
                S[(size_t)sl * n + c] = (int16_t)ldexp(v, g->E);
            }
        D.W.P = nullptr;
        if (g->pw) return pw_init(g, S);
        CK(cudaMalloc(&D.S, sizeof(int16_t) * n * CB_Q));
        CK(cudaMemcpy(D.S, S.data(), sizeof(int16_t) * n * CB_Q, cudaMemcpyHostToDevice));
        return 1;
    }
    for (dlat_t *L : {&D.A, &D.B}) {
        CK(cudaMalloc(&L->k, sizeof(int16_t) * n * CB_Q));
        CK(cudaMalloc(&L->ob, sizeof(double) * n * CB_Q));
        CK(cudaMemset(L->k, 0, sizeof(int16_t) * n * CB_Q));
        CK(cudaMemset(L->ob, 0, sizeof(double) * n * CB_Q));
    }
    std::vector<int16_t> k((size_t)n * CB_Q, 0);
    std::vector<double> o((size_t)n * CB_Q, 0.0);
    for (int i = 0; i < n; i++)
        for (int q = 0; q < CB_Q; q++) {
            double v = G[i * CB_Q + q];
            if (g->obst[i]) o[(size_t)q * n + i] = v;
            else {
                if (!check_fixed(v, g->E)) { fprintf(stderr, "g2b_gpu_init: cell %d q %d not on 2^-%d in 16 bits\n", i, q, g->E); return 0; }
                k[(size_t)q * n + i] = (int16_t)ldexp(v, g->E);
            }
        }
    CK(cudaMemcpy(D.A.k, k.data(), sizeof(int16_t) * n * CB_Q, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(D.A.ob, o.data(), sizeof(double) * n * CB_Q, cudaMemcpyHostToDevice));
    return 1;
}

/* pass 1 of the fast kernel, specialised by mode */
template <bool HK, bool FMA>
static void g2_launch_m(dim3 g2d, int nb, uint32_t step)
{
    if (D.g.psr && !D.g.fint) k_g2b_epf<false, HK, 2, FMA><<<nb, 128>>>(D.g, D.S, D.forced, step, D.cnt, D.list, D.nlist);
    else k_g2b_epf<true, HK, 1, FMA><<<g2d, 128>>>(D.g, D.S, D.forced, step, D.cnt, D.list, D.nlist);
}

/* pass 1 on the packed lattice */
template <bool HK, bool FMA>
static void g2_launch_w(dim3 g2d, uint32_t step)
{
    const pw_t &W = D.W;
#define PW_L(WB) do { \
        if (D.g.psr) { if (step & 1) k_g2b_epw<HK, 2, FMA, 1, WB><<<g2d, 128>>>(D.g, W, D.forced, step, D.cnt, D.list, D.nlist); \
                       else k_g2b_epw<HK, 2, FMA, 0, WB><<<g2d, 128>>>(D.g, W, D.forced, step, D.cnt, D.list, D.nlist); } \
        else { if (step & 1) k_g2b_epw<HK, 1, FMA, 1, WB><<<g2d, 128>>>(D.g, W, D.forced, step, D.cnt, D.list, D.nlist); \
               else k_g2b_epw<HK, 1, FMA, 0, WB><<<g2d, 128>>>(D.g, W, D.forced, step, D.cnt, D.list, D.nlist); } } while (0)
    switch (W.w) {
    case 12: PW_L(12); break;
    case 13: PW_L(13); break;
    case 14: PW_L(14); break;
    case 15: PW_L(15); break;
    default: PW_L(16); break;
    }
#undef PW_L
}

static void g2_launch_epf(dim3 g2d, int nb, uint32_t step)
{
    if (D.W.P) {
        if (D.g.hkey) {
            uint32_t key[G2_NKEY];
            g2_keys(D.g.seed, step, key);
            CK(cudaMemcpyToSymbolAsync(c_hk, key, sizeof key));
        }
        if (D.g.fma) g2_launch_w<true, true>(g2d, step);       /* --pw implies --hkey */
        else g2_launch_w<true, false>(g2d, step);
        return;
    }
    const int m = D.g.psr ? 2 : D.g.fint && D.g.enc32 && D.g.h3 && D.g.F == 8 ? 1 : 0;
    if (m && (D.g.spec || D.g.hkey || D.g.fma)) {      /* specialised */
        if (D.g.hkey) {
            uint32_t key[G2_NKEY];
            g2_keys(D.g.seed, step, key);
            CK(cudaMemcpyToSymbolAsync(c_hk, key, sizeof key));
        }
        if (D.g.hkey && D.g.fma) g2_launch_m<true, true>(g2d, nb, step);
        else if (D.g.hkey) g2_launch_m<true, false>(g2d, nb, step);
        else if (D.g.fma) g2_launch_m<false, true>(g2d, nb, step);
        else g2_launch_m<false, false>(g2d, nb, step);
    } else if (D.g.enc32)                              /* 2D launch */
        k_g2b_epf<true, false, 0, false><<<g2d, 128>>>(D.g, D.S, D.forced, step, D.cnt, D.list, D.nlist);
    else
        k_g2b_epf<false, false, 0, false><<<nb, 128>>>(D.g, D.S, D.forced, step, D.cnt, D.list, D.nlist);
}

extern "C" int g2b_gpu_steps(uint32_t step0, int nsteps)
{
    int nb = (D.n + 127) / 128;
    for (int s = 0; s < nsteps; s++) {
        D.last = step0 + s;
        if (D.g.inplace) {
            if (D.g.fastk) {
                CK(cudaMemsetAsync(D.nlist, 0, sizeof(unsigned)));
                const dim3 g2d((D.g.nx + 127) / 128, D.g.ny);
                g2_launch_epf(g2d, nb, step0 + s);
                if (D.W.P) k_g2b_epw_general<<<nb < 120 ? nb : 120, 128>>>(D.g, D.W, D.forced, step0 + s, D.cnt, D.list, D.nlist);
                else k_g2b_epf_general<<<nb < 120 ? nb : 120, 128>>>(D.g, D.S, D.forced, step0 + s, D.cnt, D.list, D.nlist);
            }
            else if (D.g.fast) k_g2b_ep<false><<<nb, 128>>>(D.g, D.S, D.forced, step0 + s, D.cnt);
            else k_g2b_ep<true><<<nb, 128>>>(D.g, D.S, D.forced, step0 + s, D.cnt);
            continue;
        }
        if (D.g.fast) k_g2b<false><<<nb, 128>>>(D.g, D.A, D.B, D.forced, step0 + s, D.cnt);
        else k_g2b<true><<<nb, 128>>>(D.g, D.A, D.B, D.forced, step0 + s, D.cnt);
        dlat_t t = D.A; D.A = D.B; D.B = t;
    }
    CK(cudaGetLastError());
    return 1;
}

extern "C" double g2b_gpu_time(uint32_t step0, int nsteps)
{
    unsigned char *fo = D.forced;
    if (D.g.inplace) D.forced = nullptr;    /* the in-place kernels then skip the flag */
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    CK(cudaEventRecord(e0));
    g2b_gpu_steps(step0, nsteps);
    CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
    float ms;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
    D.forced = fo;
    return ms;
}

extern "C" void g2b_gpu_free(void)
{
    cudaFree((void *)D.g.obst); cudaFree((void *)D.g.dead); cudaFree(D.forced); cudaFree(D.cnt); cudaFree(D.list); cudaFree(D.nlist);
    if (D.g.inplace) cudaFree(D.S);
    if (D.W.P) { cudaFree(D.W.P); for (int s = 0; s < 2; s++) { cudaFree(D.W.K[s]); cudaFree(D.W.V[s]); } D.W.P = nullptr; }
    else { cudaFree(D.A.k); cudaFree(D.A.ob); cudaFree(D.B.k); cudaFree(D.B.ob); }
    memset(&D.A, 0, sizeof D.A); memset(&D.B, 0, sizeof D.B); D.S = nullptr;
}

/* in place: the value cell i stored for direction q at the last step, with
   the lid term back (lbm_mx's layout) */
static double ep_value(const int16_t *S, int i, int q)
{
    int n = D.n, t = D.last & 1, e = g2_eq(q), c = i, sl = 0;
    if (e) g2_ep_store(D.g, i, e, t, &c, &sl);
    double v = ldexp((double)S[(size_t)sl * n + c], -D.g.E);
    const unsigned char *ob = D.hobst.data();
    if (D.last >= 1 && g2_lid(D.g, ob, i) && !(ob[i] && ob[g2_nb(D.g, i, q, 1)])) v += g2_lid_term(D.g, q);
    return v;
}

extern "C" int g2b_gpu_get(double *G, unsigned char *forced, long cnt[G2B_NCNT])
{
    int n = D.n;
    if (D.g.inplace) {
        std::vector<int16_t> S((size_t)n * CB_Q);
        long miss = 0;
        if (D.W.P) miss = pw_unpack(S);
        else CK(cudaMemcpy(S.data(), D.S, sizeof(int16_t) * n * CB_Q, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(forced, D.forced, n, cudaMemcpyDeviceToHost));
        for (int i = 0; i < n; i++) for (int q = 0; q < CB_Q; q++) G[i * CB_Q + q] = ep_value(S.data(), i, q);
        cnt_t c[G2B_NCNT];
        CK(cudaMemcpy(c, D.cnt, sizeof c, cudaMemcpyDeviceToHost));
        for (int j = 0; j < G2B_NCNT; j++) cnt[j] = c[j];
        cnt[G2B_EERR] += miss;
        return 1;
    }
    std::vector<int16_t> k((size_t)n * CB_Q);
    std::vector<double> o((size_t)n * CB_Q);
    std::vector<unsigned char> ob(n);
    CK(cudaMemcpy(k.data(), D.A.k, sizeof(int16_t) * n * CB_Q, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o.data(), D.A.ob, sizeof(double) * n * CB_Q, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ob.data(), D.g.obst, n, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(forced, D.forced, n, cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; i++)
        for (int q = 0; q < CB_Q; q++)
            G[i * CB_Q + q] = ob[i] ? o[(size_t)q * n + i] : ldexp((double)k[(size_t)q * n + i], -D.g.E);
    cnt_t c[G2B_NCNT];
    CK(cudaMemcpy(c, D.cnt, sizeof c, cudaMemcpyDeviceToHost));
    for (int j = 0; j < G2B_NCNT; j++) cnt[j] = c[j];
    return 1;
}

extern "C" int g2b_gpu_get_cell(int i, double G9[9], unsigned char *forced)
{
    int n = D.n;
    if (D.g.inplace) {                      /* the nine slots of one cell are scattered: read them one by one */
        int t = D.last & 1;
        CK(cudaMemcpy(forced, D.forced + i, 1, cudaMemcpyDeviceToHost));
        std::vector<int16_t> S;
        if (D.W.P) pw_unpack(S);            /* the whole lattice (diagnostics only) */
        for (int q = 0; q < CB_Q; q++) {
            int e = g2_eq(q), c = i, sl = 0;
            if (e) g2_ep_store(D.g, i, e, t, &c, &sl);
            int16_t k;
            if (D.W.P) k = S[(size_t)sl * n + c];
            else CK(cudaMemcpy(&k, D.S + (size_t)sl * n + c, 2, cudaMemcpyDeviceToHost));
            double v = ldexp((double)k, -D.g.E);
            const unsigned char *ob = D.hobst.data();
            if (D.last >= 1 && g2_lid(D.g, ob, i) && !(ob[i] && ob[g2_nb(D.g, i, q, 1)])) v += g2_lid_term(D.g, q);
            G9[q] = v;
        }
        return 1;
    }
    unsigned char ob;
    CK(cudaMemcpy(&ob, D.g.obst + i, 1, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(forced, D.forced + i, 1, cudaMemcpyDeviceToHost));
    for (int q = 0; q < CB_Q; q++) {
        if (ob) CK(cudaMemcpy(&G9[q], D.A.ob + (size_t)q * n + i, sizeof(double), cudaMemcpyDeviceToHost));
        else {
            int16_t k;
            CK(cudaMemcpy(&k, D.A.k + (size_t)q * n + i, 2, cudaMemcpyDeviceToHost));
            G9[q] = ldexp((double)k, -D.g.E);
        }
    }
    return 1;
}

extern "C" const char *g2b_gpu_name(void) { return D.name; }
