/* mxq: bit-exact block and minifloat codec. See mxq.h. */
#include "mxq.h"

#include <math.h>

mxq_elem_t mxq_int(int bits)
{
    mxq_elem_t e = {0};
    e.is_int = 1;
    e.bits = bits;
    return e;
}

mxq_elem_t mxq_fp(int ebits, int mbits, int bias, int has_infnan, int e4m3_nan)
{
    mxq_elem_t e = {0};
    e.bits = 1 + ebits + mbits;
    e.ebits = ebits;
    e.mbits = mbits;
    e.bias = bias;
    e.has_infnan = has_infnan;
    e.e4m3_nan = e4m3_nan;
    return e;
}

/* OCP MX v1.0 elements */
const mxq_elem_t MXQ_E4M3 = {0, 8, 4, 3, 7, 0, 1};
const mxq_elem_t MXQ_E5M2 = {0, 8, 5, 2, 15, 1, 0};
const mxq_elem_t MXQ_E3M2 = {0, 6, 3, 2, 3, 0, 0};
const mxq_elem_t MXQ_E2M3 = {0, 6, 2, 3, 1, 0, 0};
const mxq_elem_t MXQ_E2M1 = {0, 4, 2, 1, 1, 0, 0};
const mxq_elem_t MXQ_INT8 = {1, 8, 0, 0, 0, 0, 0};
/* per-value formats; P = mbits + 1 */
const mxq_elem_t MXQ_FP32 = {0, 32, 8, 23, 127, 1, 0};
const mxq_elem_t MXQ_FP16 = {0, 16, 5, 10, 15, 1, 0};
const mxq_elem_t MXQ_FP16S = {0, 16, 5, 10, 30, 1, 0}; /* Lehmann et al. */
const mxq_elem_t MXQ_P24E5 = {0, 29, 5, 23, 15, 1, 0};
const mxq_elem_t MXQ_P16E5 = {0, 21, 5, 15, 15, 1, 0};
const mxq_elem_t MXQ_P12E5 = {0, 17, 5, 11, 15, 1, 0};

static int floor_log2(double a)
{
    int ex;
    frexp(a, &ex);
    return ex - 1;
}

double mxq_uniform(uint64_t *s)
{
    uint64_t x = *s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return (double)((x * 0x2545F4914F6CDD1DULL) >> 11) * 0x1.0p-53;
}

static double round_mag(double t, mxq_round_t r, uint64_t *rng)
{
    if (r == MXQ_RNE) return nearbyint(t);
    double fl = floor(t), frac = t - fl; /* both exact */
    return fl + (mxq_uniform(rng) < frac ? 1.0 : 0.0);
}

static int top_field(const mxq_elem_t *e) { return (1 << e->ebits) - 1 - (e->has_infnan ? 1 : 0); }

static uint32_t max_mant(const mxq_elem_t *e)
{
    uint32_t all = (1u << e->mbits) - 1;
    return e->e4m3_nan ? all - 1 : all;
}

double mxq_max(const mxq_elem_t *e)
{
    if (e->is_int) return ldexp((double)((1 << (e->bits - 1)) - 1), -(e->bits - 2));
    return ldexp((double)((1u << e->mbits) + max_mant(e)), top_field(e) - e->bias - e->mbits);
}

int mxq_emax(const mxq_elem_t *e) { return floor_log2(mxq_max(e)); }

uint32_t mxq_encode1(const mxq_elem_t *e, double x, mxq_round_t r, uint64_t *rng, mxq_stats_t *st)
{
    double a = fabs(x);
    int neg = x < 0;
    if (a == 0.0) return 0;
    if (e->is_int) {
        double lim = (double)((1 << (e->bits - 1)) - 1);
        double k = round_mag(ldexp(a, e->bits - 2), r, rng);
        if (k > lim) {
            k = lim;
            if (st) st->n_sat++;
        }
        if (k == 0) {
            if (st) st->n_flush++;
            return 0;
        }
        int32_t s = neg ? -(int32_t)k : (int32_t)k;
        return (uint32_t)s & ((e->bits == 32) ? 0xFFFFFFFFu : ((1u << e->bits) - 1));
    }
    const int emin = 1 - e->bias;
    const uint32_t sign = (uint32_t)neg << (e->ebits + e->mbits);
    const uint32_t one = 1u << e->mbits;
    int ex = floor_log2(a);
    if (ex < emin) ex = emin;
    if (ex > top_field(e) - e->bias + 1) ex = top_field(e) - e->bias + 1; /* far above max */
    double k = round_mag(ldexp(a, e->mbits - ex), r, rng);
    if (k == 0) {
        if (st) st->n_flush++;
        return 0;
    }
    if (k >= 2.0 * one) {
        k /= 2;
        ex++;
    }                                         /* carry into the exponent */
    int field = (k < one) ? 0 : ex + e->bias; /* k < one only when ex == emin */
    uint32_t mant;
    if (field > top_field(e) || (field == top_field(e) && k - one > max_mant(e))) {
        if (st) st->n_sat++;
        field = top_field(e);
        mant = max_mant(e);
    } else
        mant = (uint32_t)k - (field ? one : 0);
    return sign | ((uint32_t)field << e->mbits) | mant;
}

double mxq_decode1(const mxq_elem_t *e, uint32_t code)
{
    if (e->is_int) {
        int sh = 32 - e->bits;
        int32_t k = (int32_t)(code << sh) >> sh; /* sign extension */
        return ldexp((double)k, -(e->bits - 2));
    }
    uint32_t mant = code & ((1u << e->mbits) - 1);
    int field = (code >> e->mbits) & ((1 << e->ebits) - 1);
    int neg = (code >> (e->ebits + e->mbits)) & 1;
    double v;
    if (e->has_infnan && field == (1 << e->ebits) - 1)
        v = mant ? NAN : INFINITY;
    else if (e->e4m3_nan && field == (1 << e->ebits) - 1 && mant == (1u << e->mbits) - 1)
        v = NAN;
    else if (field == 0)
        v = ldexp((double)mant, 1 - e->bias - e->mbits);
    else
        v = ldexp((double)((1u << e->mbits) + mant), field - e->bias - e->mbits);
    return neg ? -v : v;
}

uint8_t mxq_encode_block(const mxq_elem_t *e, const double *v, int n, uint32_t *codes, mxq_round_t r,
                         uint64_t *rng, mxq_stats_t *st)
{
    double amax = 0;
    for (int i = 0; i < n; i++)
        if (fabs(v[i]) > amax) amax = fabs(v[i]);
    if (amax == 0.0) {
        for (int i = 0; i < n; i++) codes[i] = 0;
        return 0; /* X = -127 */
    }
    int X = floor_log2(amax) - mxq_emax(e);
    if (X < -127) X = -127;
    if (X > 127) X = 127;
    for (int i = 0; i < n; i++) codes[i] = mxq_encode1(e, ldexp(v[i], -X), r, rng, st);
    return (uint8_t)(X + 127);
}

void mxq_decode_block(const mxq_elem_t *e, uint8_t scale, const uint32_t *codes, int n, double *out)
{
    for (int i = 0; i < n; i++)
        out[i] = (scale == 0xFF) ? NAN : ldexp(mxq_decode1(e, codes[i]), (int)scale - 127);
}
