// Random and directed tests of fp_add/fp_mul/fp_div against the host's IEEE
// float and _Float16 arithmetic (round to nearest even, no flush to zero).
#include "Vtb_fp.h"
#include "verilated.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <deque>
#include <random>

static uint32_t fb(float f) { uint32_t b; memcpy(&b, &f, 4); return b; }
static float bf(uint32_t b) { float f; memcpy(&f, &b, 4); return f; }
static uint16_t hb(_Float16 f) { uint16_t b; memcpy(&b, &f, 2); return b; }
static _Float16 bh(uint16_t b) { _Float16 f; memcpy(&f, &b, 2); return f; }

static bool same32(uint32_t x, uint32_t y)
{
    bool nx = (x & 0x7f800000) == 0x7f800000 && (x & 0x7fffff);
    bool ny = (y & 0x7f800000) == 0x7f800000 && (y & 0x7fffff);
    return nx || ny ? nx && ny : x == y;
}
static bool same16(uint16_t x, uint16_t y)
{
    bool nx = (x & 0x7c00) == 0x7c00 && (x & 0x3ff);
    bool ny = (y & 0x7c00) == 0x7c00 && (y & 0x3ff);
    return nx || ny ? nx && ny : x == y;
}

struct Exp { uint32_t a32, b32, add32, mul32, div32; uint16_t a16, b16, add16, mul16, div16; };

int main(int argc, char **argv)
{
    Verilated::commandArgs(argc, argv);
    long n = argc > 1 ? atol(argv[1]) : 2000000;
    Vtb_fp *t = new Vtb_fp;
    std::mt19937_64 rng(12345);
    // latencies: add 9, mul 8, div 1 + (MW+4) + 4
    const int LA = 9 + (getenv("MUTATE") ? 1 : 0), LM = 8, LD32 = 1 + 27 + 4, LD16 = 1 + 14 + 4;
    const int LMAX = LD32;
    std::deque<Exp> pipe;
    long errs[6] = {0}, checked = 0;
    auto rnd32 = [&](uint32_t other) -> uint32_t {
        uint64_t r = rng();
        switch (r % 8) {
        case 0: return (uint32_t)(r >> 8);                          // any bits
        case 1: return (uint32_t)(r >> 8) & 0x807fffff;             // subnormal / zero
        case 2: return (other & 0xff800000) ^ ((uint32_t)(r >> 8) & 0x807fffff) ^ ((uint32_t)(r >> 40) % 3 << 23); // near exponent
        case 3: return other ^ ((uint32_t)(r >> 8) & 0x8000000f);   // nearly equal: cancellation
        case 4: { static const uint32_t sp[] = {0, 0x80000000, 0x7f800000, 0xff800000, 0x7fc00000, 0x3f800000, 0x7f7fffff, 0x00800000, 0x00000001, 0x007fffff};
                  return sp[(r >> 8) % 10]; }
        default: { float f = (float)((int64_t)(r >> 11) % 2000000 - 1000000) * 1e-7f; return fb(f); } // LBM-like values
        }
    };
    auto rnd16 = [&](uint16_t other) -> uint16_t {
        uint64_t r = rng();
        switch (r % 6) {
        case 0: return (uint16_t)(r >> 8);
        case 1: return (uint16_t)(r >> 8) & 0x83ff;
        case 2: return (other & 0xfc00) ^ ((uint16_t)(r >> 8) & 0x83ff) ^ (uint16_t)(((r >> 40) % 3) << 10);
        case 3: return other ^ ((uint16_t)(r >> 8) & 0x8003);
        default: { static const uint16_t sp[] = {0, 0x8000, 0x7c00, 0xfc00, 0x7e00, 0x3c00, 0x7bff, 0x0400, 0x0001, 0x03ff};
                   return sp[(r >> 8) % 10]; }
        }
    };
    uint32_t prev32 = 0x3f800000; uint16_t prev16 = 0x3c00;
    for (long i = 0; i < n + LMAX; i++) {
        Exp e;
        e.a32 = rnd32(prev32); e.b32 = rnd32(e.a32); prev32 = e.b32;
        e.a16 = rnd16(prev16); e.b16 = rnd16(e.a16); prev16 = e.b16;
        bool s32 = rng() & 1, s16 = rng() & 1;
        float A = bf(e.a32), B = bf(e.b32);
        e.add32 = fb(s32 ? A - B : A + B); e.mul32 = fb(A * B); e.div32 = fb(A / B);
        _Float16 Ah = bh(e.a16), Bh = bh(e.b16);
        e.add16 = hb(s16 ? (_Float16)(Ah - Bh) : (_Float16)(Ah + Bh));
        e.mul16 = hb((_Float16)(Ah * Bh)); e.div16 = hb((_Float16)(Ah / Bh));
        t->a32 = e.a32; t->b32 = e.b32; t->sub32 = s32;
        t->a16 = e.a16; t->b16 = e.b16; t->sub16 = s16;
        pipe.push_front(e);
        t->clk = 0; t->eval(); t->clk = 1; t->eval();
        // after this edge, output of an L-cycle unit belongs to pipe[L-1]
        if ((long)pipe.size() > LMAX) {
            auto chk = [&](int k, int L, uint32_t got, bool is32, int which) {
                const Exp &x = pipe[L - 1];
                uint32_t exp = 0, a = is32 ? x.a32 : x.a16, b = is32 ? x.b32 : x.b16;
                switch (which % 3) {
                case 0: exp = is32 ? x.add32 : x.add16; break;
                case 1: exp = is32 ? x.mul32 : x.mul16; break;
                case 2: exp = is32 ? x.div32 : x.div16; break;
                }
                bool ok = is32 ? same32(got, exp) : same16(got, exp);
                if (!ok && errs[k]++ < 5)
                    printf("MISMATCH %s%s a=%08x b=%08x got=%08x exp=%08x\n",
                           (const char *[]){"add", "mul", "div"}[which % 3], is32 ? "32" : "16", a, b, got, exp);
            };
            // note: the sub flag of an add is not kept; the expected value uses it already
            chk(0, LA, t->add32, true, 0);
            chk(1, LM, t->mul32, true, 1);
            chk(2, LD32, t->div32, true, 2);
            chk(3, LA, t->add16, false, 3);
            chk(4, LM, t->mul16, false, 4);
            chk(5, LD16, t->div16, false, 5);
            checked++;
            pipe.pop_back();
        }
    }
    printf("checked %ld vectors per unit; errors add32 %ld mul32 %ld div32 %ld add16 %ld mul16 %ld div16 %ld\n",
           checked, errs[0], errs[1], errs[2], errs[3], errs[4], errs[5]);
    long tot = 0; for (long x : errs) tot += x;
    printf(tot ? "FAIL\n" : "PASS\n");
    delete t;
    return tot ? 1 : 0;
}
