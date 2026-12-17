// Bit-exact check of the reference codecs against mxq (FP16S, INT14 block).
#include "Vtb_base_top.h"
#include "verilated.h"
#include "../../mxq.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

template <class W> static void setb(W &w, int pos, int n, uint64_t v) {
    for (int i = 0; i < n; i++) {
        uint32_t &word = w[(pos + i) / 32];
        uint32_t m = 1u << ((pos + i) % 32);
        word = (v >> i & 1) ? (word | m) : (word & ~m);
    }
}
template <class W> static uint64_t getb(const W &w, int pos, int n) {
    uint64_t v = 0;
    for (int i = 0; i < n; i++) v |= (uint64_t)(w[(pos + i) / 32] >> ((pos + i) % 32) & 1) << i;
    return v;
}
static uint32_t fbits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

int main(int argc, char **argv) {
    Verilated::commandArgs(argc, argv);
    Vtb_base_top *top = new Vtb_base_top;
    std::mt19937_64 rng(777);
    auto U = [&](double a, double b) { return std::uniform_real_distribution<double>(a, b)(rng); };
    auto I = [&](long a, long b) { return std::uniform_int_distribution<long>(a, b)(rng); };
    const mxq_elem_t i14 = mxq_int(14);
    long bad_h = 0, bad_m = 0, bad_hd = 0, bad_md = 0, n = 0;
    for (long it = 0; it < 400000; it++) {
        float f[9];
        int oct = (int)I(-60, 4);                       /* magnitudes 2^-60 .. 2^4 */
        for (int q = 0; q < 9; q++) {
            double v = ldexp(U(0.5, 1.0), oct - (int)I(0, it % 2 ? 30 : 3));
            if (I(0, 1)) v = -v;
            if (I(0, 20) == 0) v = 0;
            if (it % 101 == 0) v = ldexp((double)I(-8191, 8191), oct);   /* ties and exact values */
            f[q] = (float)v;
            setb(top->f_in, q * 32, 32, fbits(f[q]));
        }
        top->eval();
        for (int c = 0; c < 4; c++) { top->clk = 1; top->eval(); top->clk = 0; top->eval(); }
        double vd[9];
        uint32_t cm[9];
        for (int q = 0; q < 9; q++) vd[q] = f[q];
        uint8_t s = mxq_encode_block(&i14, vd, 9, cm, MXQ_RNE, nullptr, nullptr);
        int all0 = 1;
        for (int q = 0; q < 9; q++) if (f[q] != 0) all0 = 0;
        if (!all0 && (uint8_t)top->m_scale != s) bad_m++;
        for (int q = 0; q < 9; q++) {
            uint32_t ch = mxq_encode1(&MXQ_FP16S, f[q], MXQ_RNE, nullptr, nullptr);
            if (getb(top->h_code, q * 16, 16) != ch) { if (bad_h++ < 5) printf("FP16S enc %a: rtl %04llx ref %04x\n", f[q], (unsigned long long)getb(top->h_code, q * 16, 16), ch); }
            if (!all0 && getb(top->m_code, q * 14, 14) != (cm[q] & 0x3FFF)) { if (bad_m++ < 5) printf("MX enc %a: rtl %04llx ref %04x\n", f[q], (unsigned long long)getb(top->m_code, q * 14, 14), cm[q]); }
        }
        n++;
    }
    /* decoders: every FP16S code but the Inf/NaN field; random INT14 blocks */
    for (uint32_t c = 0; c < 65536; c += 9) {
        for (int q = 0; q < 9; q++) {
            uint32_t cc = (c + q) & 0xFFFF;
            if (((cc >> 10) & 31) == 31) cc = 0;
            setb(top->h_in, q * 16, 16, cc);
        }
        top->eval();
        for (int q = 0; q < 9; q++) {
            uint32_t cc = (uint32_t)getb(top->h_in, q * 16, 16);
            if (getb(top->h_out, q * 32, 32) != fbits((float)mxq_decode1(&MXQ_FP16S, cc))) bad_hd++;
        }
    }
    for (long it = 0; it < 200000; it++) {
        uint8_t s = (uint8_t)I(20, 240);
        uint32_t c[9];
        double o[9];
        for (int q = 0; q < 9; q++) { c[q] = (uint32_t)I(-8191, 8191) & 0x3FFF; setb(top->m_cin, q * 14, 14, c[q]); }
        top->m_sin = s;
        top->eval();
        mxq_decode_block(&i14, s, c, 9, o);
        for (int q = 0; q < 9; q++) if (getb(top->m_out, q * 32, 32) != fbits((float)o[q])) bad_md++;
    }
    printf("reference codecs: %ld encoder cells; mismatches FP16S enc %ld dec %ld, MX INT14 enc %ld dec %ld\n",
           n, bad_h, bad_hd, bad_m, bad_md);
    delete top;
    return (bad_h || bad_hd || bad_m || bad_md) ? 1 : 0;
}
