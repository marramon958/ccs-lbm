// Bit-exact check of lbmx_enc / lbmx_dec against hw/hw_ref.c.
//   tb [VECTOR_FILE ...]  : random vectors, then every line of the files
#include "Vtb_top.h"
#include "verilated.h"
#include "../hw_ref.h"   // hw_ref.c is compiled as C++ here
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

#ifndef TB_F
#define TB_F 8
#endif
#ifndef TB_NC
#define TB_NC 2
#endif
#ifndef TB_PIPE
#define TB_PIPE 0
#endif
static const int A36[9] = {16, 4, 4, 4, 4, 1, 1, 1, 1};
static const int CX[9] = {0, 1, 0, -1, 0, 1, -1, -1, 1};
static const int CY[9] = {0, 0, 1, 0, -1, 1, 1, -1, -1};

template <class W> static void setb(W &w, int pos, int n, uint64_t v) {
    for (int i = 0; i < n; i++) {
        uint32_t &word = w[(pos + i) / 32];
        uint32_t m = 1u << ((pos + i) % 32);
        word = (v >> i & 1) ? (word | m) : (word & ~m);
    }
}
static void setb(uint64_t &w, int pos, int n, uint64_t v) {   /* ports of <= 64 bits */
    for (int i = 0; i < n; i++) w = (v >> i & 1) ? (w | 1ULL << (pos + i)) : (w & ~(1ULL << (pos + i)));
}
template <class W> static uint64_t getb(const W &w, int pos, int n) {
    uint64_t v = 0;
    for (int i = 0; i < n; i++) v |= (uint64_t)(w[(pos + i) / 32] >> ((pos + i) % 32) & 1) << i;
    return v;
}
static int64_t sext(uint64_t v, int n) { return (int64_t)(v << (64 - n)) >> (64 - n); }

static Vtb_top *top;
static long n_enc = 0, n_ok = 0, n_bad = 0, n_dec = 0;

static void tick() { for (int i = 0; i < 14 + TB_PIPE; i++) { top->clk = 0; top->eval(); top->clk = 1; top->eval(); } top->clk = 0; top->eval(); }

static void check_enc(const float g[9], int E, const int32_t t[3], const uint32_t r[9], const char *src) {
    for (int q = 0; q < 9; q++) { uint32_t u; memcpy(&u, &g[q], 4); setb(top->g, q * 32, 32, u); }
    top->E = E;
    for (int i = 0; i < 3; i++) setb(top->t, i * 28, 28, (uint64_t)(uint32_t)t[i]);
    for (int q = 0; q < 9; q++) setb(top->r, q * TB_F, TB_F, r[q]);
    top->eval();
    tick();
    int32_t k[9];
    int ok = hw_enc_round(g, E, TB_F, TB_NC, t, r, k);
    n_enc++;
    int bad = (int)top->enc_ok != ok;
    if (ok && !bad) {
        n_ok++;
        hw_word_t w = hw_pack(k);
        for (int q = 0; q < 9; q++) if (sext(getb(top->enc_k, q * 18, 18), 18) != k[q]) bad = 1;
        for (int i = 0; i < 166; i++)
            if ((int)getb(top->enc_word, i, 1) != (int)(w.w[i / 64] >> (i % 64) & 1)) bad = 1;
    }
    if (bad && n_bad++ < 10) {
        printf("ENC MISMATCH (%s) E=%d ok rtl %d ref %d\n  ref k:", src, E, (int)top->enc_ok, ok);
        for (int q = 0; q < 9; q++) printf(" %d", k[q]);
        printf("\n  rtl k:");
        for (int q = 0; q < 9; q++) printf(" %lld", (long long)sext(getb(top->enc_k, q * 18, 18), 18));
        printf("\n");
    }
}

static void check_dec(const int32_t k[9], int E) {
    hw_word_t w = hw_pack(k);
    for (int i = 0; i < 166; i++) setb(top->dec_in, i, 1, w.w[i / 64] >> (i % 64) & 1);
    top->dec_E = E;
    top->eval();
    tick();
    int32_t k2[9];
    float f[9];
    hw_unpack(w, k2);
    hw_to_fp32(k2, E, f);
    n_dec++;
    int bad = 0;
    for (int q = 0; q < 9; q++) {
        uint32_t u;
        memcpy(&u, &f[q], 4);
        if (k2[q] != k[q] || sext(getb(top->dec_k, q * 18, 18), 18) != k[q] || getb(top->dec_f, q * 32, 32) != u) bad = 1;
    }
    if (bad && n_bad++ < 10) printf("DEC MISMATCH E=%d k0=%d\n", E, k[0]);
}

int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);
    top = new Vtb_top;
    std::mt19937_64 rng(12345);
    auto U = [&](double a, double b) { return std::uniform_real_distribution<double>(a, b)(rng); };
    auto I = [&](long a, long b) { return std::uniform_int_distribution<long>(a, b)(rng); };
    /* random encoder vectors near the LBM regime, plus some far out of range */
    for (long it = 0; it < 300000; it++) {
        int E = (int)I(6, 30), wb = (int)I(2, 17);
        long km = (1L << (wb - 1)) - 1;
        float g[9];
        int32_t kt[9], t[3] = {0, 0, 0};
        uint32_t r[9];
        for (int q = 0; q < 9; q++) {
            kt[q] = (int32_t)I(-km, km);
            double v = kt[q] + U(-1.5, 1.5);
            if (it % 997 == 0) v *= 1e3;                  /* out of range */
            g[q] = (float)ldexp(v, -E);
            r[q] = (uint32_t)I(0, (1 << TB_F) - 1);
        }
        int pert = it % 4;          /* targets on, near, far from the sum (far: clamps) */
        for (int q = 0; q < 9; q++) {
            int32_t k = kt[q] + (pert == 3 ? (int32_t)I(-300, 300) : pert ? (int32_t)I(-2, 2) : 0);
            t[0] += A36[q] * k; t[1] += A36[q] * CX[q] * k; t[2] += A36[q] * CY[q] * k;
        }
        check_enc(g, E, t, r, "random");
    }
    /* decoder: every width, random elements */
    for (long it = 0; it < 200000; it++) {
        int wb = (int)I(4, 18), E = (int)I(0, 63);
        long km = (1L << (wb - 1)) - 1;
        int32_t k[9];
        for (int q = 0; q < 9; q++) k[q] = (int32_t)I(-km, km);
        if (it % 50 == 0) for (int q = 0; q < 9; q++) k[q] = 0;
        check_dec(k, E);
    }
    /* vectors dumped from lbm_mx runs */
    for (int a = 1; a < argc; a++) {
        if (argv[a][0] == '+') continue;
        FILE *fp = fopen(argv[a], "r");
        if (!fp) { perror(argv[a]); return 2; }
        int E, F, NC;
        long nv = 0;
        while (fscanf(fp, "%d %d %d", &E, &F, &NC) == 3) {
            float g[9];
            int32_t t[3];
            uint32_t r[9];
            for (int q = 0; q < 9; q++) { uint32_t u; if (fscanf(fp, "%x", &u) != 1) return 2; memcpy(&g[q], &u, 4); }
            for (int i = 0; i < 3; i++) if (fscanf(fp, "%d", &t[i]) != 1) return 2;
            for (int q = 0; q < 9; q++) if (fscanf(fp, "%u", &r[q]) != 1) return 2;
            if (F != TB_F || NC != TB_NC) { fprintf(stderr, "vector file is F=%d NC=%d\n", F, NC); return 2; }
            check_enc(g, E, t, r, argv[a]);
            int32_t k[9];
            if (hw_enc_round(g, E, F, NC, t, r, k)) check_dec(k, E);
            nv++;
        }
        fclose(fp);
        printf("%s: %ld vectors\n", argv[a], nv);
    }
    printf("F=%d NC=%d PIPE=%d: encoder %ld vectors (%ld encodable), decoder %ld, mismatches %ld\n",
           TB_F, TB_NC, TB_PIPE, n_enc, n_ok, n_dec, n_bad);
    delete top;
    return n_bad ? 1 : 0;
}
