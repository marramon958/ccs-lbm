/*
 * Host tests of codec.h against the lbm-mx reference codec (../mxq.c, used
 * read-only) and against independent double-precision models.
 *
 * Build and run: make host-test
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "codec.h"
extern "C" {
#include "../mxq.h"
}

static long n_checks, n_fail;
#define CHECK(cond, ...)                                              \
    do {                                                              \
        n_checks++;                                                   \
        if (!(cond)) {                                                \
            if (n_fail++ < 20) { printf("FAIL %s:%d: ", __FILE__, __LINE__); \
                                 printf(__VA_ARGS__); printf("\n"); } \
        }                                                             \
    } while (0)

/* deterministic test RNG (not the one under test) */
static uint64_t rs = 0x9E3779B97F4A7C15ull;
static uint32_t rnd32(void)
{
    rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17;
    return (uint32_t)(rs >> 32);
}
static double rndu(void) { return rnd32() * 0x1.0p-32; }

/* a random float: sign, magnitude 2^[lo, hi) with a random 24-bit significand */
static float rnd_float(int lo, int hi)
{
    double m = 1.0 + (rnd32() & 0x7FFFFF) * 0x1.0p-23;
    int e = lo + (int)(rnd32() % (uint32_t)(hi - lo));
    float x = (float)ldexp(m, e);
    return (rnd32() & 1) ? -x : x;
}

/* ---------- 1. round_scaled against a double model ---------- */
static void test_round_scaled(void)
{
    long ties = 0;
    for (int it = 0; it < 2000000; it++) {
        float x;
        int t = (int)(rnd32() % 60) - 10;
        if (it % 4 == 0) {                       /* exact ties: (k + 1/2) * 2^-t */
            uint32_t k = rnd32() & 0xFFF;
            x = (float)ldexp(k + 0.5, -t);
            if (x == 0.0f || fabsf(x) < 0x1.0p-149f) continue;
        } else if (it % 4 == 1) {                 /* subnormal floats */
            x = u2f(rnd32() & 0x807FFFFFu);
        } else
            x = rnd_float(-40, 4);
        double y = ldexp(fabs((double)x), t);    /* exact */
        if (y >= 4294967295.0) continue;
        double fl = floor(y), fr = y - fl;
        uint32_t r = rnd32();
        uint32_t cap = 0xFFFFFFFFu;
        /* RNE */
        double rne = nearbyint(y);
        CHECK(round_scaled(x, t, RM_RNE, 0, cap) == (uint32_t)rne,
              "RNE x=%a t=%d got %u want %.0f", x, t, round_scaled(x, t, RM_RNE, 0, cap), rne);
        /* HALFUP */
        double hu = fl + (fr >= 0.5 ? 1 : 0);
        CHECK(round_scaled(x, t, RM_HALFUP, 0, cap) == (uint32_t)hu, "HALFUP x=%a t=%d", x, t);
        /* SR: up iff r < floor(frac * 2^32) */
        double f32 = floor(ldexp(fr, 32));
        double sr = fl + ((double)r < f32 ? 1 : 0);
        CHECK(round_scaled(x, t, RM_SR, r, cap) == (uint32_t)sr, "SR x=%a t=%d r=%u", x, t, r);
        if (f32 > 0) {                           /* the SR boundary r = f32 */
            uint32_t b = (uint32_t)f32;
            CHECK(round_scaled(x, t, RM_SR, b, cap) == (uint32_t)fl, "SR r=f32 rounds down");
            CHECK(round_scaled(x, t, RM_SR, b - 1, cap) == (uint32_t)fl + 1, "SR r=f32-1 rounds up");
        }
        if (fr == 0.5) ties++;
    }
    CHECK(ties > 100000, "too few ties generated: %ld", ties);
    /* cap */
    CHECK(round_scaled(1.0f, 40, RM_RNE, 0, 1000) == 1000, "cap");
    CHECK(round_scaled(1.9999f, 2, RM_RNE, 0, 7) == 7, "cap after rounding");
}

/* ---------- 2. minifloats against mxq ---------- */
static void test_minifloat(const char *name, mf_t f, mxq_elem_t e, int nbits)
{
    /* every code: decode equals mxq, and decode -> encode is the identity */
    for (uint32_t c = 0; c < (1u << nbits); c++) {
        int field = (int)((c >> f.mbits) & ((1u << f.ebits) - 1));
        if (f.ebits == 5 && field == 31) continue;          /* IEEE inf/NaN */
        float v = mf_decode(f, c);
        CHECK(v == (float)mxq_decode1(&e, c), "%s decode %04x", name, c);
        uint32_t back = mf_encode(f, v, RM_RNE, 0);
        uint32_t want = (c == (1u << (nbits - 1))) ? 0 : c;  /* -0 encodes as +0 */
        CHECK(back == want, "%s round trip %04x -> %04x", name, c, back);
    }
    /* random floats, including ties, subnormals and saturation: RNE = mxq */
    for (int it = 0; it < 1000000; it++) {
        float x;
        if (it % 3 == 0) {                        /* midpoints between codes */
            uint32_t c = rnd32() & ((1u << (nbits - 1)) - 1);
            int field = (int)(c >> f.mbits);
            if (f.ebits == 5 && field >= 30) continue;
            double a = mxq_decode1(&e, c), b = mxq_decode1(&e, c + 1);
            x = (float)(0.5 * (a + b));
            if ((double)x != 0.5 * (a + b)) continue;
            if (rnd32() & 1) x = -x;
        } else if (it % 3 == 1)
            x = rnd_float(-50, 20);
        else
            x = u2f(rnd32() & 0x807FFFFFu);
        uint32_t got = mf_encode(f, x, RM_RNE, 0);
        uint32_t want = mxq_encode1(&e, (double)x, MXQ_RNE, NULL, NULL);
        CHECK(got == want, "%s encode %a got %04x want %04x", name, x, got, want);
    }
}

/* FP16C ties: FluidX3D rounds ties away from zero (in magnitude). */
static void test_fp16c_halfup(void)
{
    mf_t f = mf_fp16c();
    float one_ulp = 0x1.0p-11f;                   /* ulp at 1.0 */
    CHECK(mf_encode(f, 1.0f + 0.5f * one_ulp, RM_HALFUP, 0) == mf_encode(f, 1.0f + one_ulp, RM_RNE, 0),
          "FP16C tie at 1 rounds up");
    CHECK(mf_encode(f, 1.0f + 0.5f * one_ulp, RM_RNE, 0) == mf_encode(f, 1.0f, RM_RNE, 0),
          "RNE tie at 1 rounds to even");
    CHECK(mf_encode(f, -(1.0f + 0.5f * one_ulp), RM_HALFUP, 0) == mf_encode(f, -(1.0f + one_ulp), RM_RNE, 0),
          "FP16C negative tie away from zero");
}

/* ---------- 3. block integers against mxq ---------- */
static void test_block(int m, int nblocks)
{
    mxq_elem_t e = mxq_int(m);
    float v[32];
    double vd[32], dec[32];
    uint32_t want[32];
    long sat_seen = 0;
    for (int b = 0; b < nblocks; b++) {
        int kind = b % 8;
        int base = (int)(rnd32() % 44) - 40;      /* block magnitude 2^base */
        for (int l = 0; l < 32; l++) {
            if (kind == 0) v[l] = 0.0f;
            else if (kind == 1) v[l] = u2f(rnd32() & 0x807FFFFFu);  /* subnormal block */
            else if (kind == 2) {                  /* near the top: saturation */
                float top = (float)ldexp(2.0 - ldexp(1.0, -(m - 1)) * rndu(), base);
                v[l] = (l == 5) ? top : rnd_float(base - 20, base);
            } else {
                v[l] = (rndu() < 0.1) ? 0.0f : rnd_float(base - (int)(rnd32() % 24), base + 1);
            }
            vd[l] = v[l];
        }
        mxq_stats_t st = {0, 0};
        uint8_t ws = mxq_encode_block(&e, vd, 32, want, MXQ_RNE, NULL, &st);
        sat_seen += st.n_sat;
        float amax = 0;
        for (int l = 0; l < 32; l++) amax = fmaxf(amax, fabsf(v[l]));
        uint8_t gs = blk_scale_byte(amax);
        CHECK(gs == ws, "m=%d block %d scale %u want %u", m, b, gs, ws);
        int X = blk_X(amax);
        mxq_decode_block(&e, ws, want, 32, dec);
        for (int l = 0; l < 32; l++) {
            uint32_t c = blk_encode(m, X, v[l], RM_RNE, 0);
            CHECK(c == (want[l] & ((1u << m) - 1u)), "m=%d block %d lane %d v=%a code %x want %x",
                  m, b, l, v[l], c, want[l]);
            CHECK(blk_decode(m, gs, c) == (float)dec[l], "m=%d decode block %d lane %d", m, b, l);
        }
    }
    CHECK(sat_seen > 0, "m=%d: saturation never exercised", m);
}

/* ---------- 4. packing ---------- */
static void test_packing(void)
{
    for (int m = 8; m <= 16; m++)
        for (int it = 0; it < 2000; it++) {
            uint32_t w[17] = {0}, c[32];
            for (int l = 0; l < 32; l++) {
                c[l] = rnd32() & ((1u << m) - 1u);
                psep_put(w, m, l, c[l]);
            }
            for (int l = 0; l < 32; l++) CHECK(psep_get(w, m, l) == c[l], "psep m=%d lane %d", m, l);
            for (int i = m; i < 17; i++) CHECK(w[i] == 0, "psep m=%d spills into word %d", m, i);
        }
    /* P-rec: 15-bit elements fill words 0..14 exactly; scale in word 15 */
    uint32_t w[16] = {0};
    for (int l = 0; l < 32; l++) psep_put(w, PREC_M, l, 0x7FFFu);
    for (int i = 0; i < 15; i++) CHECK(w[i] == 0xFFFFFFFFu, "prec word %d", i);
    CHECK(w[15] == 0, "prec elements spill into the scale word");
    w[15] = 0xABu << 24;
    CHECK(prec_scale(w) == 0xAB, "prec scale");
}

/* ---------- 5. counter-based SR ---------- */
static void test_sr(void)
{
    double s = 0;
    const int N = 1000000;
    for (int i = 0; i < N; i++) {
        double u = sr_rand(7, 3, (uint32_t)i % 19, (uint32_t)i / 19) * 0x1.0p-32;
        s += u;
    }
    double mean = s / N;
    CHECK(fabs(mean - 0.5) < 5 * sqrt(1.0 / 12 / N), "hash mean %f", mean);
    /* unbiased rounding of block elements */
    const float x = 0.3f;                  /* in a block with X = -2, m = 12 */
    const int m = 12, X = -2;
    double y = ldexp((double)x, m - 2 - X), acc = 0;
    for (int i = 0; i < N; i++) {
        uint32_t c = blk_encode(m, X, x, RM_SR, sr_rand(1, (uint32_t)i, 0, 0));
        acc += (int32_t)(c << (32 - m)) >> (32 - m);
    }
    double fr = y - floor(y);
    CHECK(fabs(acc / N - y) < 5 * sqrt(fr * (1 - fr) / N), "SR mean %f want %f", acc / N, y);
}

int main(void)
{
    test_round_scaled();
    test_minifloat("FP16", mf_fp16(), MXQ_FP16, 16);
    test_minifloat("FP16S", mf_fp16s(), MXQ_FP16S, 16);
    test_minifloat("FP16C", mf_fp16c(), mxq_fp(4, 11, 15, 0, 0), 16);
    test_fp16c_halfup();
    for (int m = 8; m <= 16; m++) test_block(m, 40000);
    test_packing();
    test_sr();
    printf("%ld checks, %ld failures\n", n_checks, n_fail);
    return n_fail != 0;
}
