/*
 * Host tests of cellblock.h and cellblock_tile.h against the bit-exact
 * reference of CCS (../hw/hw_ref.c, used read-only).
 *
 *   test_cellblock [DUMP...]
 *
 * DUMP: files written by lbm_mx with LBMX_DUMP=path:N (inputs of real
 * encoder calls: E F NC g[9] t[3] r[9]); every line is re-encoded here and
 * by hw_ref and the results must be identical.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

#include "cellblock.h"
#include "cellblock_tile.h"
extern "C" {
#include "../hw/hw_ref.h"
}

static long n_checks, n_fail;
#define CHECK(cond, ...) do { n_checks++; if (!(cond)) { if (n_fail++ < 20) { \
    printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } } while (0)

static uint64_t rs = 0x243F6A8885A308D3ull;
static uint32_t rnd32(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint32_t)(rs >> 32); }
static double rndu(void) { return rnd32() * 0x1.0p-32; }

/* ---------- 1. first rounding: floor(g 2^s + 1/2) ---------- */
static void test_round_hu(void)
{
    for (int it = 0; it < 4000000; it++) {
        float g;
        int s = (int)(rnd32() % 100) - 40;
        int kind = it % 4;
        if (kind == 0) g = (float)ldexp((double)(int)(rnd32() % 4001) - 2000 + 0.5, -s);   /* ties */
        else if (kind == 1) { uint32_t u = rnd32(); g = u2f(u & 0x807FFFFFu); }           /* subnormals */
        else { uint32_t u = rnd32(); g = u2f(u & 0xBFFFFFFFu); if (isnan(g) || isinf(g)) continue; }
        int F = 8;
        int64_t ylim = (int64_t)1 << (CB_YI + F - 2);
        double ref = floor(ldexp((double)g, s) + 0.5);
        int ref_ok = !(ref >= (double)ylim || ref <= -(double)ylim);
        int64_t y = 0;
        int ok = cb_round_hu(g, s, ylim, &y);
        CHECK(ok == ref_ok, "round_hu ok g=%a s=%d", g, s);
        if (ok && ref_ok) CHECK(y == (int64_t)ref, "round_hu g=%a s=%d got %lld want %.0f", g, s, (long long)y, ref);
    }
}

/* ---------- 2. encoder against hw_enc_round ---------- */
static void moments(const int64_t *k, int32_t t[3])
{
    int64_t a = 0, b = 0, c = 0;
    for (int q = 0; q < CB_Q; q++) { a += cb_a(q) * k[q]; b += cb_a(q) * cb_cx(q) * k[q]; c += cb_a(q) * cb_cy(q) * k[q]; }
    t[0] = (int32_t)a; t[1] = (int32_t)b; t[2] = (int32_t)c;
}

static void one_enc(int E, int F, int NC, const float *g, const int32_t *t, const uint32_t *r, long *nok)
{
    int32_t kr[CB_Q] = {0}, kc[CB_Q] = {0};
    int okr = hw_enc_round(g, E, F, NC, t, r, kr);
    int okc = cb_enc_round_nc(NC, g, E, F, t, r, kc);
    CHECK(okr == okc, "enc ok E=%d F=%d NC=%d: ref %d got %d", E, F, NC, okr, okc);
    if (okr && okc) {
        *nok += 1;
        int same = 1;
        for (int q = 0; q < CB_Q; q++) same &= kr[q] == kc[q];
        CHECK(same, "enc E=%d F=%d NC=%d g0=%a k0 %d/%d", E, F, NC, g[0], kr[0], kc[0]);
        /* moments are exact */
        int64_t kk[CB_Q]; int32_t tt[3];
        for (int q = 0; q < CB_Q; q++) kk[q] = kc[q];
        moments(kk, tt);
        CHECK(tt[0] == t[0] && tt[1] == t[1] && tt[2] == t[2], "moments not exact");
        /* packing: same bits as hw_pack, and back */
        hw_word_t hw = hw_pack(kc);
        uint32_t w[CB_WORDS + 1] = {0};
        cb_pack(kc, w);
        for (int i = 0; i < CB_WORDS; i++)
            CHECK(w[i] == (uint32_t)(hw.w[i / 2] >> (32 * (i % 2))), "pack word %d", i);
        int32_t ku[CB_Q];
        cb_unpack(w, ku);
        for (int q = 0; q < CB_Q; q++) CHECK(ku[q] == kc[q], "unpack q=%d", q);
        CHECK(cb_width(kc) == hw_width(kc), "width");
        float gr[CB_Q];
        hw_to_fp32(kc, E, gr);
        for (int q = 0; q < CB_Q; q++) CHECK(cb_to_fp32(kc[q], E) == gr[q], "to_fp32");
    }
}

static void test_encoder(void)
{
    long nok = 0, ncalls = 0;
    const int Fs[] = {8, 8, 8, 4, 6, 10};
    for (int it = 0; it < 1500000; it++) {
        int E = 8 + (int)(rnd32() % 16);
        int F = Fs[rnd32() % 6];
        int NC = (int)(rnd32() % 3);
        int mag = (int)(rnd32() % 20);              /* |k| ~ 2^mag: most fit, some do not */
        int64_t k0[CB_Q];
        for (int q = 0; q < CB_Q; q++) {
            int64_t m = (int64_t)1 << mag;
            k0[q] = (int64_t)(rndu() * 2 * m) - m;
            if (rnd32() % 16 == 0) k0[q] = 0;
        }
        int32_t t[3];
        moments(k0, t);
        float g[CB_Q];
        uint32_t r[CB_Q];
        int dither = rnd32() & 1;
        double noise = (it % 5 == 0) ? 4.0 : 1.5;
        for (int q = 0; q < CB_Q; q++) {
            double x;
            if (it % 7 == 0)                       /* exact ties on the 2^-(E+F) grid */
                x = ldexp((double)(k0[q] * 256 + (int)(rnd32() % 512) - 256) + 0.5, -(E + 8));
            else
                x = ldexp((double)k0[q] + noise * (2 * rndu() - 1), -E);
            g[q] = (float)x;
            if (it % 11 == 0 && q == 3) g[q] = u2f(rnd32() & 0x807FFFFFu);   /* subnormal */
            r[q] = dither ? rnd32() : (1u << (F - 1));
        }
        one_enc(E, F, NC, g, t, r, &nok);
        ncalls++;
    }
    CHECK(nok > ncalls / 2, "too few encodable cells: %ld of %ld", nok, ncalls);
    printf("encoder: %ld random cells, %ld encodable\n", ncalls, nok);
}

/* ---------- 2b. cb_enc0_fast / cb_enc0_any against cb_enc_round<0> ---------- */
static void test_enc0_fast(void)
{
    long nfast = 0, ncalls = 0, nenc = 0;
    for (int it = 0; it < 4000000; it++) {
        const int E = 8 + (int)(rnd32() % 16), F = 8;
        const int mag = (int)(rnd32() % 20);
        int64_t k0[CB_Q];
        for (int q = 0; q < CB_Q; q++) {
            int64_t m = (int64_t)1 << mag;
            k0[q] = (int64_t)(rndu() * 2 * m) - m;
            if (rnd32() % 16 == 0) k0[q] = 0;
        }
        int32_t t[3];
        moments(k0, t);
        if (it % 13 == 0) t[rnd32() % 3] += (int32_t)(rnd32() % 2000001) - 1000000;   /* targets far off */
        if (it % 17 == 0) t[rnd32() % 3] = (int32_t)rnd32();                          /* any int32 */
        float g[CB_Q];
        uint32_t r[CB_Q];
        int32_t add[CB_Q];
        const int useadd = rnd32() & 1;
        const int32_t d = (it % 19 == 0) ? (int32_t)rnd32() : (int32_t)(rnd32() % 4001) - 2000;
        for (int q = 0; q < CB_Q; q++) {
            double x;
            if (it % 7 == 0)
                x = ldexp((double)(k0[q] * 256 + (int)(rnd32() % 512) - 256) + 0.5, -(E + 8));
            else
                x = ldexp((double)k0[q] + 1.5 * (2 * rndu() - 1), -E);
            g[q] = (float)x;
            if (it % 11 == 0 && q == 3) g[q] = u2f(rnd32() & 0x807FFFFFu);           /* subnormal */
            if (it % 23 == 0 && q == 4) g[q] = u2f(rnd32());                         /* any float, NaN/inf too */
            r[q] = rnd32();
            add[q] = cb_cx(q) * d;
        }
        int32_t ka[CB_Q] = {0}, kb[CB_Q] = {0};
        const int32_t *ap = useadd ? add : nullptr;
        const int va = cb_enc0_any(g, E, F, t, r, ka, useadd ? d : 0);
        const int vb = cb_enc_round<0>(g, E, F, t, r, kb, ap);
        nfast += cb_enc0_fast(g, E, F, t, r, ka, useadd ? d : 0) >= 0;
        CHECK(va == vb && !memcmp(ka, kb, sizeof ka), "enc0_fast it %d: %d vs %d", it, va, vb);
        nenc += vb;
        ncalls++;
    }
    printf("enc0_fast: %ld random cells, %ld encodable, %ld within the int32 ranges\n", ncalls, nenc, nfast);
}

static void test_dump(const char *path)
{
    FILE *f = fopen(path, "r");
    if (!f) { printf("cannot open %s\n", path); n_fail++; return; }
    long n = 0, nok = 0;
    int E, F, NC;
    while (fscanf(f, "%d %d %d", &E, &F, &NC) == 3) {
        float g[CB_Q];
        int32_t t[3];
        uint32_t r[CB_Q];
        for (int q = 0; q < CB_Q; q++) { unsigned u; if (fscanf(f, "%x", &u) != 1) goto bad; g[q] = u2f(u); }
        for (int i = 0; i < 3; i++) if (fscanf(f, "%d", &t[i]) != 1) goto bad;
        for (int q = 0; q < CB_Q; q++) { unsigned u; if (fscanf(f, "%u", &u) != 1) goto bad; r[q] = u; }
        one_enc(E, F, NC, g, t, r, &nok);
        n++;
    }
    fclose(f);
    printf("dump %s: %ld cells, %ld encodable\n", path, n, nok);
    CHECK(n > 0, "empty dump %s", path);
    return;
bad:
    fclose(f);
    CHECK(0, "malformed dump %s", path);
}

/* ---------- 3. tile layouts ---------- */
template <int MODE>
static void test_tile(int iters)
{
    for (int it = 0; it < iters; it++) {
        int32_t k[CBT_CELLS][CB_Q];
        int base = 4 + (int)(rnd32() % 15);
        for (int l = 0; l < CBT_CELLS; l++)
            for (int q = 0; q < CB_Q; q++) {
                int b = base - (int)(rnd32() % 4) - (q == 0 ? 0 : q < 5 ? 1 : 3);
                if (b < 1) b = 1;
                if (b > 17) b = 17;
                int32_t m = (1 << (b - 1)) - 1;
                k[l][q] = m ? (int32_t)(rnd32() % (2 * m + 1)) - m : 0;
            }
        uint32_t rec[CBT_CAP_WORDS + 1];
        memset(rec, 0, sizeof rec);
        int nw = cbt_pack_tile<MODE>(k, rec);
        CHECK(nw <= CBT_CAP_WORDS, "tile too big: %d", nw);
        CHECK(nw == cbt_tile_words<MODE>(rec), "tile size from header");
        for (int i = nw; i <= CBT_CAP_WORDS; i++) CHECK(rec[i] == 0, "tile spills past its size");
        int off[CBT_CELLS];
        cbt_offsets<MODE>(rec, off);
        for (int l = 0; l < CBT_CELLS; l++)
            for (int q = 0; q < CB_Q; q++)
                CHECK(cbt_get<MODE>(rec, off, l, q) == k[l][q], "tile mode %d cell %d q %d", MODE, l, q);
    }
}

int main(int argc, char **argv)
{
    test_round_hu();
    test_encoder();
    test_enc0_fast();
    for (int a = 1; a < argc; a++) test_dump(argv[a]);
    test_tile<CBT_CELL>(20000);
    test_tile<CBT_G2X2T3>(20000);
    printf("%ld checks, %ld failures\n", n_checks, n_fail);
    return n_fail != 0;
}
