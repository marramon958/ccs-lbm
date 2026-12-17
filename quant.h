/*
 * Storage formats for the shifted populations h_q = f_q - w_q (rho_ref = 1)
 * (the baseline formats of the paper), with a plain reference quantiser
 * that the codec tests compare mxq against.
 *
 * Formats:
 *   FLOAT     per value, P bits of significand (implicit one included), E bits
 *             of exponent, given bias, gradual underflow, saturation.
 *   BFP_CELL  one shared exponent per cell (block of the 9 populations),
 *             signed m-bit integer elements. "g" variant: elements are
 *             g_q = h_q / w_q (normalised by the weight); "h" variant: h_q.
 *   BFP_DIR   one shared exponent per 32 consecutive cells of a row and one
 *             population direction (SoA layout, the MX block shape).
 *   MX_DIR    OCP MX v1.0: k = 32 along x, E8M0 scale 2^(floor(log2 max) -
 *             emax_elem), elements INT8 or FP8/FP6/FP4 with saturation.
 *   MX_CELL_G the same elements with a per-cell block of the g_q.
 *
 * Rounding is round to nearest even everywhere (nearbyint, default mode);
 * the divisions by powers of two are exact.
 */
#ifndef QUANT_H
#define QUANT_H

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "mxq.h"

enum { F_FLOAT, F_BFP_CELL_G, F_BFP_CELL_H, F_BFP_DIR, F_MX_DIR, F_MX_CELL_G };

typedef struct {
    const char *name;
    int kind;
    int m; /* BFP: element bits (sign included); minifloat: mantissa bits */
    int e; /* exponent bits (FLOAT, minifloat elements) */
    int bias;
    double maxv;   /* largest finite element / value */
    int emax_elem; /* MX: exponent of the largest element power of two */
    int is_int;    /* MX element is INT8 */
    double bits;   /* stored bits per population */
} fmt_t;

static double ieee_max(int mbits, int ebits, int bias)
{
    int emaxexp = (1 << ebits) - 2 - bias;
    return (2.0 - ldexp(1.0, -mbits)) * ldexp(1.0, emaxexp);
}

static int nflags_sat, nflags_flush;

/* minifloat / float rounding of x: mbits explicit mantissa bits */
static double q_float(double x, int mbits, int bias, double maxv)
{
    if (x == 0.0) return 0.0;
    double a = fabs(x);
    int ex;
    frexp(a, &ex);
    int e = ex - 1, emin = 1 - bias;
    if (e < emin) e = emin;
    double step = ldexp(1.0, e - mbits);
    double r = nearbyint(a / step) * step;
    if (r > maxv) {
        r = maxv;
        nflags_sat++;
    }
    if (r == 0.0) nflags_flush++;
    return x < 0 ? -r : r;
}

static int floor_log2(double a)
{
    int ex;
    frexp(a, &ex);
    return ex - 1;
}

/* quantise n values sharing one block exponent */
__attribute__((unused)) static void q_block(const fmt_t *F, const double *v, double *o, int n)
{
    double mx = 0;
    for (int i = 0; i < n; i++)
        if (fabs(v[i]) > mx) mx = fabs(v[i]);
    if (mx == 0.0) {
        for (int i = 0; i < n; i++) o[i] = 0.0;
        return;
    }
    int E = floor_log2(mx);
    if (F->kind == F_MX_DIR || F->kind == F_MX_CELL_G) {
        int X = E - F->emax_elem;
        if (X < -127) X = -127;
        if (X > 127) X = 127;
        double s = ldexp(1.0, X);
        for (int i = 0; i < n; i++) {
            double y = v[i] / s, r;
            if (F->is_int) {
                double k = nearbyint(y * 64.0);
                if (k > 127) {
                    k = 127;
                    nflags_sat++;
                }
                if (k < -127) {
                    k = -127;
                    nflags_sat++;
                }
                r = k / 64.0;
                if (r == 0.0 && v[i] != 0.0) nflags_flush++;
            } else {
                r = (y == 0.0) ? 0.0 : q_float(y, F->m, F->bias, F->maxv);
            }
            o[i] = r * s;
        }
        return;
    }
    /* BFP: signed m-bit integers, step 2^(E - (m - 2)) */
    double step = ldexp(1.0, E - (F->m - 2));
    double lim = ldexp(1.0, F->m - 1) - 1;
    for (int i = 0; i < n; i++) {
        double k = nearbyint(v[i] / step);
        if (k > lim) {
            k = lim;
            nflags_sat++;
        }
        if (k < -lim) {
            k = -lim;
            nflags_sat++;
        }
        o[i] = k * step;
        if (o[i] == 0.0 && v[i] != 0.0) nflags_flush++;
    }
}

#define NFMT_MAX 64
static fmt_t FMTS[NFMT_MAX];
static int NFMT;

static void add_float(const char *name, int P, int E, int bias)
{
    fmt_t F = {0};
    F.name = name;
    F.kind = F_FLOAT;
    F.m = P - 1;
    F.e = E;
    F.bias = bias;
    F.maxv = ieee_max(P - 1, E, bias);
    F.bits = 1 + E + P - 1;
    FMTS[NFMT++] = F;
}

static void add_bfp(int kind, int m)
{
    static char names[3][8][32];
    int k = kind == F_BFP_CELL_G ? 0 : kind == F_BFP_CELL_H ? 1 : 2;
    int j = (m - 6) / 2;
    snprintf(names[k][j], 32, "%s_m%d", k == 0 ? "bfp_cell_g" : k == 1 ? "bfp_cell_h" : "bfp_dir32", m);
    fmt_t F = {0};
    F.name = names[k][j];
    F.kind = kind;
    F.m = m;
    F.bits = m + (kind == F_BFP_DIR ? 8.0 / 32 : 8.0 / 9);
    FMTS[NFMT++] = F;
}

static void add_mx(const char *name, int kind, int is_int, int ebits, int mbits, int bias, double maxv,
                   int emax_elem, int elem_bits)
{
    fmt_t F = {0};
    F.name = name;
    F.kind = kind;
    F.is_int = is_int;
    F.e = ebits;
    F.m = mbits;
    F.bias = bias;
    F.maxv = maxv;
    F.emax_elem = emax_elem;
    F.bits = elem_bits + (kind == F_MX_DIR ? 8.0 / 32 : 8.0 / 9);
    FMTS[NFMT++] = F;
}

static void formats_init(void)
{
    if (NFMT) return;
    add_float("fp32", 24, 8, 127);
    add_float("p24e5", 24, 5, 15);
    add_float("p16e5", 16, 5, 15);
    add_float("p12e5", 12, 5, 15);
    add_float("fp16", 11, 5, 15);
    add_float("fp16s", 11, 5, 30); /* Lehmann et al. FP16S: bias 30 */
    /* Lehmann et al. FP16C: 1-4-11, bias 15, no Inf/NaN, so the top
       exponent is a normal one and the range is +-(2 - 2^-11) */
    add_float("fp16c", 12, 4, 15);
    FMTS[NFMT - 1].maxv = 2.0 - ldexp(1.0, -11);
    for (int m = 6; m <= 16; m += 2) add_bfp(F_BFP_CELL_G, m);
    for (int m = 6; m <= 16; m += 2) add_bfp(F_BFP_CELL_H, m);
    for (int m = 6; m <= 16; m += 2) add_bfp(F_BFP_DIR, m);
    /* OCP MX v1.0 elements: INT8, E4M3 (max 448), E5M2 (max 57344),
       E2M3 (max 7.5), E3M2 (max 28), E2M1 (max 6) */
    add_mx("mxint8", F_MX_DIR, 1, 0, 0, 0, 0, 0, 8);
    add_mx("mxfp8_e4m3", F_MX_DIR, 0, 4, 3, 7, 448.0, 8, 8);
    add_mx("mxfp8_e5m2", F_MX_DIR, 0, 5, 2, 15, 57344.0, 15, 8);
    add_mx("mxfp6_e2m3", F_MX_DIR, 0, 2, 3, 1, 7.5, 2, 6);
    add_mx("mxfp6_e3m2", F_MX_DIR, 0, 3, 2, 3, 28.0, 4, 6);
    add_mx("mxfp4_e2m1", F_MX_DIR, 0, 2, 1, 1, 6.0, 2, 4);
    add_mx("cell_g_int8", F_MX_CELL_G, 1, 0, 0, 0, 0, 0, 8);
    add_mx("cell_g_e4m3", F_MX_CELL_G, 0, 4, 3, 7, 448.0, 8, 8);
}

/* The mxq element of a format. */
static mxq_elem_t elem_of(const fmt_t *F)
{
    if (F->kind == F_FLOAT) return mxq_fp(F->e, F->m, F->bias, 1, 0);
    if (F->kind == F_BFP_CELL_G || F->kind == F_BFP_CELL_H || F->kind == F_BFP_DIR) return mxq_int(F->m);
    if (F->is_int) return MXQ_INT8;
    if (F->e == 4) return MXQ_E4M3;
    if (F->e == 5) return MXQ_E5M2;
    if (F->e == 3) return MXQ_E3M2;
    return F->m == 3 ? MXQ_E2M3 : MXQ_E2M1;
}

#endif
