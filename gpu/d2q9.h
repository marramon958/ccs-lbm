/*
 * d2q9.h: the D2Q9 BGK collision of lbm_mx.c in FP32, host and device.
 *
 * collide_h: step32 of lbm_mx.c on the shifted populations h = f - w.
 * collide_g: step_m3 of lbm_mx.c on the cell block: k (step 2^-E) in,
 *            g = h / w out, in the same operations and order, so that it
 *            gives the same bits as lbm_mx (REF = true: the products and
 *            quotients by w in double, as lbm_mx does) or a single-precision
 *            variant (REF = false: no FP64, for GPUs with slow FP64).
 * Bit identity host/device needs no FMA contraction on either side
 * (nvcc -fmad=false, host -ffp-contract=off).
 */
#ifndef LBMGPU_D2Q9_H
#define LBMGPU_D2Q9_H

#include "cellblock.h"

HD double d2_wd(int q) { return q == 0 ? 4.0 / 9 : q < 5 ? 1.0 / 9 : 1.0 / 36; }
HD float d2_wf(int q) { return (float)d2_wd(q); }

HD void collide_h(const float h[CB_Q], float om, float out[CB_Q])
{
    float dr = 0, jx = 0, jy = 0;
    for (int q = 0; q < CB_Q; q++) {
        dr += h[q];
        jx += (float)cb_cx(q) * h[q];
        jy += (float)cb_cy(q) * h[q];
    }
    float rho = 1.0f + dr, ux = jx / rho, uy = jy / rho;
    float u2 = ux * ux + uy * uy;
    for (int q = 0; q < CB_Q; q++) {
        float cu = (float)cb_cx(q) * ux + (float)cb_cy(q) * uy;
        float heq = d2_wf(q) * dr + d2_wf(q) * rho * (3.0f * cu + 4.5f * cu * cu - 1.5f * u2);
        out[q] = h[q] + om * (heq - h[q]);
    }
}

/* moments of a cell in units of the step: t = sum a_q (1, c_q) k_q (exact) */
HD void cb_targets(const int32_t k[CB_Q], int32_t t[3])
{
    int32_t a = 0, b = 0, c = 0;
    for (int q = 0; q < CB_Q; q++) {
        int32_t ak = cb_a(q) * k[q];
        a += ak; b += cb_cx(q) * ak; c += cb_cy(q) * ak;
    }
    t[0] = a; t[1] = b; t[2] = c;
}

template <bool REF>
HD void collide_g(const int32_t k[CB_Q], int E, float om, float g[CB_Q])
{
    float h[CB_Q], dr = 0, jx = 0, jy = 0;
    for (int q = 0; q < CB_Q; q++) {
        if (REF) h[q] = (float)(d2_wd(q) * ((double)k[q] * (double)pow2f(-E)));
        else h[q] = d2_wf(q) * cb_to_fp32(k[q], E);
        dr += h[q]; jx += (float)cb_cx(q) * h[q]; jy += (float)cb_cy(q) * h[q];
    }
    float rho = 1.0f + dr, ux = jx / rho, uy = jy / rho, u2 = ux * ux + uy * uy;
    for (int q = 0; q < CB_Q; q++) {
        float cu = (float)cb_cx(q) * ux + (float)cb_cy(q) * uy;
        float heq = d2_wf(q) * dr + d2_wf(q) * rho * (3.0f * cu + 4.5f * cu * cu - 1.5f * u2);
        float hp = h[q] + om * (heq - h[q]);
        if (REF) g[q] = (float)((double)hp / d2_wd(q));
        else g[q] = hp * (36.0f / (float)cb_a(q));
    }
}

/* the whole cell update of the cell block: incoming k, outgoing k.
   Returns 0 if the encoder cannot encode (then k_out is the nearest
   rounding without the constraint). */
template <bool REF, int NC>
HD int cb_update(const int32_t kin[CB_Q], int E, int F, float om, uint32_t seed, uint32_t step,
                 uint32_t cell, int32_t kout[CB_Q])
{
    int32_t t[3];
    float g[CB_Q];
    uint32_t r[CB_Q];
    cb_targets(kin, t);
    collide_g<REF>(kin, E, om, g);
    for (int q = 0; q < CB_Q; q++) r[q] = cb_dither(seed, step, q, cell, F);
    if (cb_enc_round<NC>(g, E, F, t, r, kout)) return 1;
    const int64_t ylim = (int64_t)1 << (CB_YI + F - 2);
    for (int q = 0; q < CB_Q; q++) {
        int64_t y = 0;
        cb_round_hu(g[q], E, ylim, &y);
        int64_t lim = ((int64_t)1 << (CB_KBITS - 1)) - 1;
        kout[q] = (int32_t)(y > lim ? lim : y < -lim ? -lim : y);
    }
    return 0;
}

/* initial state: Taylor-Green vortex at rest density, velocity u0 */
HD void d2_init_h(int x, int y, int nx, int ny, float u0, float h[CB_Q])
{
    const float tp = 6.28318530718f;
    float ux = -u0 * cosf(tp * x / nx) * sinf(tp * y / ny);
    float uy = u0 * sinf(tp * x / nx) * cosf(tp * y / ny);
    float u2 = ux * ux + uy * uy;
    for (int q = 0; q < CB_Q; q++) {
        float cu = (float)cb_cx(q) * ux + (float)cb_cy(q) * uy;
        h[q] = d2_wf(q) * (3.0f * cu + 4.5f * cu * cu - 1.5f * u2);
    }
}

HD void d2_init_k(int x, int y, int nx, int ny, float u0, int E, int32_t k[CB_Q])
{
    float h[CB_Q];
    d2_init_h(x, y, nx, ny, u0, h);
    for (int q = 0; q < CB_Q; q++) {
        int64_t v = 0;
        cb_round_hu(h[q] * (36.0f / (float)cb_a(q)), E, (int64_t)1 << 40, &v);
        k[q] = (int32_t)v;
    }
}

#endif
