/* Bit-exact reference of the CCS hardware encoder and decoder; see hw_ref.h. */
#include "hw_ref.h"
#include <math.h>
#include <string.h>

static const int A36[HW_Q] = {16, 4, 4, 4, 4, 1, 1, 1, 1};
static const int CX[HW_Q] = {0, 1, 0, -1, 0, 1, -1, -1, 1};
static const int CY[HW_Q] = {0, 0, 1, 0, -1, 1, 1, -1, -1};

static int64_t clampd(int64_t x, int F)
{
    int64_t m = ((int64_t)1 << (HW_DIFF_INT + F)) - 1;
    return x > m ? m : x < -m ? -m : x;
}

/* sig != NULL: tile reference (lbm_mx --ref): the same
   rounding on y - sig 2^F with the targets t - T(sig), so the result is the
   residual hw_enc_round(g, t) - sig whenever both fit. */
int hw_enc_round_off(const float g[HW_Q], int E, int F, int NC, const int32_t t_in[3], const uint32_t r[HW_Q],
                     const int32_t *sig, int32_t k[HW_Q])
{
    int64_t t[3] = {t_in[0], t_in[1], t_in[2]};
    const int64_t one = (int64_t)1 << F, half = one >> 1;
    const int64_t lim = ((int64_t)1 << (HW_KBITS - 1)) - 1;
    /* flip candidates: populations whose fraction lies within 0.35 of 1/2
       (0.15 to 0.85), where rounding the other way costs little */
    const int64_t thr = (int64_t)floor(0.35 * (double)one + 0.5);
    int64_t y[HW_Q], rn[5], alt[5], d[5];
    const double ylim = ldexp(1.0, HW_YI + F - 2);
    for (int q = 0; q < HW_Q; q++) {
        double y0 = floor(ldexp((double)g[q], E + F) + 0.5);
        if (y0 >= ylim || y0 <= -ylim) return 0; /* input out of range */
        y[q] = (int64_t)y0 + (int64_t)(r[q] & (uint32_t)(one - 1)) - half;
        if (sig) {
            y[q] -= (int64_t)sig[q] * one;
            t[0] -= (int64_t)A36[q] * sig[q];
            t[1] -= (int64_t)A36[q] * CX[q] * sig[q];
            t[2] -= (int64_t)A36[q] * CY[q] * sig[q];
        }
    }
    int el[5], ne = 0;
    for (int q = 0; q < 5; q++) {
        int64_t fl = y[q] >> F; /* arithmetic: floor */
        rn[q] = (y[q] + half) >> F;
        alt[q] = rn[q] == fl ? rn[q] + 1 : rn[q] - 1;
        int64_t fr = y[q] - fl * one;
        d[q] = fr > half ? fr - half : half - fr;
        if (d[q] < thr) el[ne++] = q;
    }
    for (int a = 1; a < ne; a++)
        for (int b = a; b > 0 && d[el[b]] < d[el[b - 1]]; b--) {
            int x = el[b];
            el[b] = el[b - 1];
            el[b - 1] = x;
        }
    int nc = ne < NC ? ne : NC, found = 0;
    int64_t best = INT64_MAX;
    for (int mask = 0; mask < (1 << nc); mask++) {
        int64_t kk[HW_Q], R0 = t[0], R1 = t[1], R2 = t[2], cost = 0;
        for (int q = 0; q < 5; q++) kk[q] = rn[q];
        for (int j = 0; j < nc; j++)
            if (mask >> j & 1) kk[el[j]] = alt[el[j]];
        for (int q = 0; q < 5; q++) {
            R0 -= A36[q] * kk[q];
            R1 -= A36[q] * CX[q] * kk[q];
            R2 -= A36[q] * CY[q] * kk[q];
            int64_t e = clampd(A36[q] * (kk[q] * one - y[q]), F);
            cost += e * e;
        }
        /* R0, R1, R2: mass and momentum the four diagonals must still carry.
           k5..k8 meet them for every p: k5 = p, k6 = Qv - p, k7 = Rr - Qv + p,
           k8 = P - p; p is the nearest fit to the four targets b. */
        int64_t P = (R0 + R1) / 2, Qv = (R0 + R2) / 2, Rr = (R0 - R1) / 2; /* exact (parity) */
        int64_t b[4] = {y[5], Qv * one - y[6], y[7] - (Rr - Qv) * one, P * one - y[8]};
        int64_t p = (b[0] + b[1] + b[2] + b[3] + 2 * one) >> (F + 2);
        for (int i = 0; i < 4; i++) {
            int64_t e = clampd(p * one - b[i], F);
            cost += e * e;
        }
        kk[5] = p;
        kk[6] = Qv - p;
        kk[7] = Rr - Qv + p;
        kk[8] = P - p;
        int ok = 1;
        for (int q = 0; q < HW_Q; q++)
            if (kk[q] > lim || kk[q] < -lim) ok = 0;
        if (ok && cost < best) {
            best = cost;
            found = 1;
            for (int q = 0; q < HW_Q; q++) k[q] = (int32_t)kk[q];
        }
    }
    return found;
}

int hw_enc_round(const float g[HW_Q], int E, int F, int NC, const int32_t t[3], const uint32_t r[HW_Q],
                 int32_t k[HW_Q])
{
    return hw_enc_round_off(g, E, F, NC, t, r, NULL, k);
}

int hw_width(const int32_t k[HW_Q])
{
    int32_t m = 0;
    for (int q = 0; q < HW_Q; q++) {
        int32_t a = k[q] < 0 ? -k[q] : k[q];
        if (a > m) m = a;
    }
    int w = 4;
    while (w < HW_KBITS && m > (1 << (w - 1)) - 1) w++;
    return w;
}

static void put(hw_word_t *wd, int pos, int n, uint64_t v)
{
    for (int i = 0; i < n; i++)
        if (v >> i & 1) wd->w[(pos + i) / 64] |= (uint64_t)1 << ((pos + i) % 64);
}

static uint64_t get(hw_word_t wd, int pos, int n)
{
    uint64_t v = 0;
    for (int i = 0; i < n; i++) v |= (wd.w[(pos + i) / 64] >> ((pos + i) % 64) & 1) << i;
    return v;
}

hw_word_t hw_pack(const int32_t k[HW_Q])
{
    hw_word_t wd;
    memset(&wd, 0, sizeof wd);
    int w = hw_width(k);
    put(&wd, 0, 4, (uint64_t)(w - 4));
    for (int q = 0; q < HW_Q; q++)
        put(&wd, 4 + q * w, w, (uint64_t)(uint32_t)k[q] & (((uint64_t)1 << w) - 1));
    return wd;
}

void hw_unpack(hw_word_t wd, int32_t k[HW_Q])
{
    int w = (int)get(wd, 0, 4) + 4;
    for (int q = 0; q < HW_Q; q++) {
        uint64_t v = get(wd, 4 + q * w, w);
        k[q] = (int32_t)(v & ((uint64_t)1 << (w - 1)) ? (int64_t)v - ((int64_t)1 << w) : (int64_t)v);
    }
}

void hw_to_fp32(const int32_t k[HW_Q], int E, float g[HW_Q])
{
    for (int q = 0; q < HW_Q; q++) g[q] = (float)ldexp((double)k[q], -E);
}
