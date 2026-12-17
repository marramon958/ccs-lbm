/* Unit tests of the mxq codec. Build and run: make test */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../mxq.h"
#include "../quant.h" /* reference quantiser, for the agreement test */

static int fails, checks;

#define CHECK(cond, ...)                                                                                     \
    do {                                                                                                     \
        checks++;                                                                                            \
        if (!(cond)) {                                                                                       \
            fails++;                                                                                         \
            if (fails <= 30) {                                                                               \
                printf("FAIL %s:%d: ", __FILE__, __LINE__);                                                  \
                printf(__VA_ARGS__);                                                                         \
                printf("\n");                                                                                \
            }                                                                                                \
        }                                                                                                    \
    } while (0)

typedef struct {
    const char *name;
    const mxq_elem_t *e;
} named_t;

static void code_is(const char *fmt, const mxq_elem_t *e, double x, uint32_t want)
{
    mxq_stats_t st = {0};
    uint32_t c = mxq_encode1(e, x, MXQ_RNE, NULL, &st);
    CHECK(c == want, "%s encode(%.17g) = 0x%X, want 0x%X", fmt, x, c, want);
}

/* 1. Codes of known values, from the format definitions. */
static void t_known(void)
{
    code_is("fp16", &MXQ_FP16, 1.0, 0x3C00);
    code_is("fp16", &MXQ_FP16, 65504.0, 0x7BFF);
    code_is("fp16", &MXQ_FP16, 70000.0, 0x7BFF); /* saturates */
    code_is("fp16", &MXQ_FP16, ldexp(1, -24), 0x0001);
    code_is("fp16", &MXQ_FP16, ldexp(1, -14), 0x0400);
    code_is("fp16", &MXQ_FP16, -2.0, 0xC000);
    code_is("fp16", &MXQ_FP16, ldexp(1, -26), 0x0000);   /* flushed */
    code_is("fp16s", &MXQ_FP16S, ldexp(1, -15), 0x3C00); /* bias 30 */
    code_is("fp32", &MXQ_FP32, 1.0, 0x3F800000);
    code_is("fp32", &MXQ_FP32, ldexp(1, -149), 0x00000001);
    code_is("fp32", &MXQ_FP32, 0.1, 0x3DCCCCCD);
    code_is("e4m3", &MXQ_E4M3, 448.0, 0x7E);
    code_is("e4m3", &MXQ_E4M3, 500.0, 0x7E);
    code_is("e4m3", &MXQ_E4M3, ldexp(1, -9), 0x01);
    code_is("e4m3", &MXQ_E4M3, ldexp(1, -6), 0x08);
    code_is("e4m3", &MXQ_E4M3, 1.0, 0x38);
    code_is("e5m2", &MXQ_E5M2, 57344.0, 0x7B);
    code_is("e5m2", &MXQ_E5M2, 1.0, 0x3C);
    code_is("e5m2", &MXQ_E5M2, ldexp(1, -16), 0x01);
    code_is("e3m2", &MXQ_E3M2, 28.0, 0x1F);
    code_is("e3m2", &MXQ_E3M2, 1.0, 0x0C);
    code_is("e3m2", &MXQ_E3M2, 0.0625, 0x01);
    code_is("e2m3", &MXQ_E2M3, 7.5, 0x1F);
    code_is("e2m3", &MXQ_E2M3, 1.0, 0x08);
    code_is("e2m3", &MXQ_E2M3, 0.125, 0x01);
    code_is("e2m1", &MXQ_E2M1, 6.0, 0x7);
    code_is("e2m1", &MXQ_E2M1, 0.5, 0x1);
    code_is("e2m1", &MXQ_E2M1, 1.0, 0x2);
    code_is("e2m1", &MXQ_E2M1, 1.5, 0x3);
    code_is("e2m1", &MXQ_E2M1, 3.0, 0x5);
    code_is("e2m1", &MXQ_E2M1, -6.0, 0xF);
    code_is("int8", &MXQ_INT8, 1.0, 0x40);
    code_is("int8", &MXQ_INT8, -1.0, 0xC0);
    code_is("int8", &MXQ_INT8, 1.984375, 0x7F);
    code_is("int8", &MXQ_INT8, -2.0, 0x81); /* symmetric clamp */
    CHECK(mxq_max(&MXQ_E4M3) == 448 && mxq_max(&MXQ_E5M2) == 57344 && mxq_max(&MXQ_E3M2) == 28 &&
              mxq_max(&MXQ_E2M3) == 7.5 && mxq_max(&MXQ_E2M1) == 6 && mxq_max(&MXQ_INT8) == 1.984375,
          "largest finite values");
    CHECK(mxq_emax(&MXQ_E4M3) == 8 && mxq_emax(&MXQ_E5M2) == 15 && mxq_emax(&MXQ_E3M2) == 4 &&
              mxq_emax(&MXQ_E2M3) == 2 && mxq_emax(&MXQ_E2M1) == 2 && mxq_emax(&MXQ_INT8) == 0,
          "emax_elem of OCP MX v1.0");
}

static int special(const mxq_elem_t *e, uint32_t c)
{
    if (e->is_int) return c == (1u << (e->bits - 1)); /* -2^(m-1) */
    if (c == 1u << (e->ebits + e->mbits)) return 1;   /* -0 */
    return !isfinite(mxq_decode1(e, c));
}

/* 2. Every code decodes to a value that encodes back to the same code. */
static void t_roundtrip_values(void)
{
    mxq_elem_t ints[] = {mxq_int(4), mxq_int(6), mxq_int(8), mxq_int(12), mxq_int(16)};
    const mxq_elem_t *all[] = {&MXQ_E4M3,  &MXQ_E5M2,  &MXQ_E3M2, &MXQ_E2M3, &MXQ_E2M1, &MXQ_FP16, &MXQ_FP16S,
                               &MXQ_P16E5, &MXQ_P12E5, &ints[0],  &ints[1],  &ints[2],  &ints[3],  &ints[4]};
    for (size_t f = 0; f < sizeof all / sizeof *all; f++) {
        const mxq_elem_t *e = all[f];
        int bad = 0;
        double prev = -1;
        for (uint32_t c = 0; c < (1u << e->bits); c++) {
            if (special(e, c)) continue;
            double v = mxq_decode1(e, c);
            mxq_stats_t st = {0};
            uint32_t back = mxq_encode1(e, v, MXQ_RNE, NULL, &st);
            if (back != c || st.n_sat || st.n_flush) bad++;
            /* positive codes of a minifloat are ordered */
            if (!e->is_int && !(c >> (e->ebits + e->mbits))) {
                if (!(v > prev)) bad++;
                prev = v;
            }
        }
        CHECK(bad == 0, "format %d (%d bits): %d codes fail the round trip", (int)f, e->bits, bad);
    }
}

/* 3. The same inside a block, at several scales. */
static void t_roundtrip_block(void)
{
    mxq_elem_t i12 = mxq_int(12);
    const mxq_elem_t *all[] = {&MXQ_E4M3, &MXQ_E5M2, &MXQ_E3M2, &MXQ_E2M3, &MXQ_E2M1, &MXQ_INT8, &i12};
    int Xs[] = {-127, -40, 0, 7, 127};
    for (size_t f = 0; f < sizeof all / sizeof *all; f++)
        for (size_t xi = 0; xi < 5; xi++) {
            const mxq_elem_t *e = all[f];
            int X = Xs[xi], bad = 0;
            for (uint32_t c = 0; c < (1u << e->bits); c++) {
                if (special(e, c)) continue;
                double v[2] = {ldexp(mxq_max(e), X), ldexp(mxq_decode1(e, c), X)}, o[2];
                uint32_t codes[2];
                mxq_stats_t st = {0};
                uint8_t s = mxq_encode_block(e, v, 2, codes, MXQ_RNE, NULL, &st);
                mxq_decode_block(e, s, codes, 2, o);
                if (s != X + 127 || codes[1] != c || o[0] != v[0] || o[1] != v[1] || st.n_sat) bad++;
            }
            CHECK(bad == 0, "block format %d, X = %d: %d codes fail", (int)f, X, bad);
        }
}

/* 4. Zero blocks and the limits of the scale. */
static void t_limits(void)
{
    double z[32] = {0}, o[32];
    uint32_t c[32];
    mxq_stats_t st = {0};
    uint8_t s = mxq_encode_block(&MXQ_E4M3, z, 32, c, MXQ_RNE, NULL, &st);
    mxq_decode_block(&MXQ_E4M3, s, c, 32, o);
    int nz = 0;
    for (int i = 0; i < 32; i++) nz += c[i] != 0 || o[i] != 0;
    CHECK(s == 0 && nz == 0 && st.n_flush == 0, "all-zero block: scale %d, %d non-zero", s, nz);

    double big[2] = {ldexp(1, 200), 1.0};
    memset(&st, 0, sizeof st);
    s = mxq_encode_block(&MXQ_INT8, big, 2, c, MXQ_RNE, NULL, &st);
    CHECK(s == 254 && st.n_sat == 1 && c[0] == 0x7F, "scale clamped at 2^127: scale %d sat %ld", s, st.n_sat);

    double tiny[2] = {ldexp(1, -200), -ldexp(1, -201)};
    memset(&st, 0, sizeof st);
    s = mxq_encode_block(&MXQ_E4M3, tiny, 2, c, MXQ_RNE, NULL, &st);
    CHECK(s == 0 && st.n_flush == 2 && c[0] == 0 && c[1] == 0, "scale clamped at 2^-127: flush %ld",
          st.n_flush);

    /* rounding up past the largest element saturates */
    double v[1] = {1.9999};
    memset(&st, 0, sizeof st);
    s = mxq_encode_block(&MXQ_INT8, v, 1, c, MXQ_RNE, NULL, &st);
    CHECK(c[0] == 0x7F && st.n_sat == 1, "INT8 1.9999 -> 0x%X sat %ld", c[0], st.n_sat);
    v[0] = 1.99 * 256; /* E4M3 block: element 509 > 448 */
    memset(&st, 0, sizeof st);
    s = mxq_encode_block(&MXQ_E4M3, v, 1, c, MXQ_RNE, NULL, &st);
    CHECK(s == 127 && c[0] == 0x7E && st.n_sat == 1, "E4M3 509 -> 0x%X sat %ld", c[0], st.n_sat);
    /* NaN scale byte decodes to NaN */
    c[0] = 0x38;
    mxq_decode_block(&MXQ_E4M3, 0xFF, c, 1, o);
    CHECK(isnan(o[0]), "scale 0xFF decodes to NaN");
}

/* 5. Ties go to even. */
static void t_ties(void)
{
    code_is("e2m1 tie", &MXQ_E2M1, 1.25, 0x2); /* 1.0 | 1.5 -> 1.0 */
    code_is("e2m1 tie", &MXQ_E2M1, 1.75, 0x4); /* 1.5 | 2.0 -> 2.0 */
    code_is("e2m1 tie", &MXQ_E2M1, 0.25, 0x0); /* 0 | 0.5 -> 0 */
    code_is("e2m1 tie", &MXQ_E2M1, 5.0, 0x6);  /* 4 | 6 -> 4 */
    code_is("int8 tie", &MXQ_INT8, 0.5 / 64, 0x00);
    code_is("int8 tie", &MXQ_INT8, 1.5 / 64, 0x02);
    code_is("int8 tie", &MXQ_INT8, -2.5 / 64, (uint32_t)(-2) & 0xFF);
    code_is("fp16 tie", &MXQ_FP16, 1.0 + ldexp(1, -11), 0x3C00);
    code_is("fp16 tie", &MXQ_FP16, 1.0 + 3 * ldexp(1, -11), 0x3C02);
    code_is("fp16 carry", &MXQ_FP16, 2.0 - ldexp(1, -12), 0x4000);
}

/* 6. Stochastic rounding: neighbours only, unbiased, exact values kept. */
static void t_stochastic(void)
{
    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    const int N = 200000;
    double sum = 0;
    int other = 0;
    for (int i = 0; i < N; i++) {
        double y = mxq_decode1(&MXQ_E2M1, mxq_encode1(&MXQ_E2M1, 1.3, MXQ_SR, &rng, NULL));
        if (y != 1.0 && y != 1.5) other++;
        sum += y;
    }
    double mean = sum / N, sd = sqrt(0.6 * 0.4) * 0.5 / sqrt(N);
    CHECK(other == 0 && fabs(mean - 1.3) < 5 * sd, "SR E2M1 1.3: mean %.6f (sd %.1e), %d off", mean, sd,
          other);
    sum = 0;
    for (int i = 0; i < N; i++)
        sum += mxq_decode1(&MXQ_INT8, mxq_encode1(&MXQ_INT8, -0.3 / 64, MXQ_SR, &rng, NULL));
    mean = sum / N;
    sd = sqrt(0.3 * 0.7) / 64 / sqrt(N);
    CHECK(fabs(mean + 0.3 / 64) < 5 * sd, "SR INT8 -0.3 lsb: mean %.3e", mean * 64);
    int moved = 0;
    for (int i = 0; i < 1000; i++)
        moved += mxq_decode1(&MXQ_FP16, mxq_encode1(&MXQ_FP16, 1.5, MXQ_SR, &rng, NULL)) != 1.5;
    CHECK(moved == 0, "SR keeps representable values (%d moved)", moved);
}

/* 7. Agreement with the reference quantiser (quant.h) on random blocks. */
static double rnd_val(uint64_t *s)
{
    double u = mxq_uniform(s);
    if (u < 0.05) return 0.0;
    double mag = ldexp(1.0 + mxq_uniform(s), (int)(mxq_uniform(s) * 24) - 30);
    return mxq_uniform(s) < 0.5 ? -mag : mag;
}

static void t_agree_ref(void)
{
    formats_init();
    uint64_t s = 12345;
    int bad = 0, tested = 0;
    for (int k = 0; k < NFMT; k++) {
        const fmt_t *F = &FMTS[k];
        mxq_elem_t e;
        if (F->kind == F_FLOAT)
            e = mxq_fp(F->e, F->m, F->bias, 1, 0);
        else if (F->kind == F_BFP_CELL_G || F->kind == F_BFP_CELL_H || F->kind == F_BFP_DIR)
            e = mxq_int(F->m);
        else if (F->is_int)
            e = MXQ_INT8;
        else if (F->e == 4)
            e = MXQ_E4M3;
        else if (F->e == 5)
            e = MXQ_E5M2;
        else if (F->e == 3)
            e = MXQ_E3M2;
        else if (F->m == 3)
            e = MXQ_E2M3;
        else
            e = MXQ_E2M1;
        for (int trial = 0; trial < 2000; trial++) {
            double v[32], ref[32], got[32];
            uint32_t c[32];
            int n = (F->kind == F_BFP_CELL_G || F->kind == F_BFP_CELL_H || F->kind == F_MX_CELL_G) ? 9 : 32;
            for (int i = 0; i < n; i++) v[i] = rnd_val(&s);
            if (F->kind == F_FLOAT) {
                for (int i = 0; i < n; i++) {
                    ref[i] = q_float(v[i], F->m, F->bias, F->maxv);
                    got[i] = mxq_decode1(&e, mxq_encode1(&e, v[i], MXQ_RNE, NULL, NULL));
                }
            } else {
                q_block(F, v, ref, n);
                mxq_decode_block(&e, mxq_encode_block(&e, v, n, c, MXQ_RNE, NULL, NULL), c, n, got);
            }
            for (int i = 0; i < n; i++) {
                tested++;
                if (ref[i] != got[i] && !(ref[i] == 0 && got[i] == 0)) bad++;
            }
        }
    }
    CHECK(bad == 0, "reference quantiser and mxq differ in %d of %d values", bad, tested);
}

int main(void)
{
    t_known();
    t_roundtrip_values();
    t_roundtrip_block();
    t_limits();
    t_ties();
    t_stochastic();
    t_agree_ref();
    printf("%d checks, %d failures\n", checks, fails);
    return fails != 0;
}
