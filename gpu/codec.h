/*
 * codec.h: scalar storage codecs for LBM populations, usable on the host
 * (C++) and in CUDA device code. FP32 in, codes out; no double arithmetic.
 *
 * Formats (all on shifted populations h = f - w):
 *   - minifloats: sign, E exponent bits, M mantissa bits, bias, gradual
 *     underflow, no inf/NaN produced, overflow saturates to the largest
 *     finite value. Instances: FP16 (5/10, bias 15), FP16S (5/10, bias 30,
 *     Lehmann et al. 2022), FP16C (4/11, bias 15, FluidX3D).
 *   - block integers (MX-like / BFP): one power-of-two scale X per block,
 *     stored as the byte X + 127 (E8M0 / UE8M0); signed m-bit elements
 *     k with value k * 2^(X - (m - 2)); X = floor(log2(max|v|)) clamped to
 *     [-127, 127]; all-zero block -> byte 0; |k| clamped to 2^(m-1) - 1.
 *     These are the semantics of mxq_encode_block(mxq_int(m)) in ../mxq.c,
 *     which is the reference in the tests (bit-exact for RNE).
 *
 * Rounding: RNE (ties to even); SR (round up iff r < frac * 2^32, r a
 * uniform 32-bit integer, frac the exact discarded fraction truncated to
 * 32 bits); HALFUP (ties away from zero in magnitude, the rule of
 * FluidX3D's FP16C encoder).
 *
 * Every scaling is by a power of two and every rounding is done once, on
 * the exact integer significand, so host and device give the same bits.
 */
#ifndef LBMGPU_CODEC_H
#define LBMGPU_CODEC_H

#include <stdint.h>

#ifdef __CUDACC__
#define HD __host__ __device__ __forceinline__
#else
#define HD static inline
#include <string.h>
#endif

enum { RM_RNE = 0, RM_SR = 1, RM_HALFUP = 2 };

HD uint32_t f2u(float x)
{
#ifdef __CUDA_ARCH__
    return __float_as_uint(x);
#else
    uint32_t u; memcpy(&u, &x, 4); return u;
#endif
}

HD float u2f(uint32_t u)
{
#ifdef __CUDA_ARCH__
    return __uint_as_float(u);
#else
    float x; memcpy(&x, &u, 4); return x;
#endif
}

HD int clz32(uint32_t x)
{
#ifdef __CUDA_ARCH__
    return __clz(x);
#else
    return x ? __builtin_clz(x) : 32;
#endif
}

/* 2^e as a float, e in [-149, 127]. */
HD float pow2f(int e)
{
    return e >= -126 ? u2f((uint32_t)(e + 127) << 23) : u2f(1u << (e + 149));
}

/* floor(log2(a)) for a finite float a > 0. */
HD int flog2f(float a)
{
    uint32_t b = f2u(a) & 0x7FFFFFFFu;
    int E = (int)(b >> 23);
    if (E) return E - 127;
    return (31 - clz32(b)) - 149;
}

/* Integer significand S and exponent of its last bit: |x| = S * 2^lsb. */
HD void split(float x, uint32_t *S, int *lsb)
{
    uint32_t b = f2u(x) & 0x7FFFFFFFu;
    int E = (int)(b >> 23);
    *S = E ? ((b & 0x7FFFFFu) | 0x800000u) : (b & 0x7FFFFFu);
    *lsb = E ? E - 150 : -149;
}

/* round(|x| * 2^t) as an unsigned integer, capped at cap (no overflow).
 * r is the 32-bit random number for SR (ignored otherwise). */
HD uint32_t round_scaled(float x, int t, int mode, uint32_t r, uint32_t cap)
{
    uint32_t S; int lsb;
    split(x, &S, &lsb);
    if (S == 0) return 0;
    int sh = -(lsb + t);                    /* right shift of S */
    if (sh <= 0) {
        if (-sh >= 32 || (S > (cap >> -sh))) return cap;
        uint32_t k = S << -sh;
        return k > cap ? cap : k;
    }
    uint32_t k, f32;                        /* integer part, fraction * 2^32 */
    int halfup_or_up;
    if (sh >= 64) { k = 0; f32 = 0; }
    else if (sh >= 32) {
        k = 0;
        f32 = (uint32_t)(((uint64_t)S << 32) >> sh);   /* S < 2^24, exact shift */
    } else {
        k = S >> sh;
        uint32_t rem = S & ((1u << sh) - 1u);
        f32 = (uint32_t)(((uint64_t)rem << 32) >> sh);
    }
    /* f32 is exact for sh <= 32 (S has 24 bits); for sh > 32 the value is
     * below 2^-9, so the bits lost below f32 never decide a tie. */
    if (mode == RM_SR) halfup_or_up = r < f32;
    else if (f32 > 0x80000000u) halfup_or_up = 1;
    else if (f32 == 0x80000000u) halfup_or_up = (mode == RM_HALFUP) ? 1 : (int)(k & 1u);
    else halfup_or_up = 0;
    k += (uint32_t)halfup_or_up;
    return k > cap ? cap : k;
}

/* ---------------- minifloats ---------------- */

typedef struct { int ebits, mbits, bias; } mf_t;

HD mf_t mf_fp16(void)  { mf_t f = {5, 10, 15}; return f; }
HD mf_t mf_fp16s(void) { mf_t f = {5, 10, 30}; return f; }
HD mf_t mf_fp16c(void) { mf_t f = {4, 11, 15}; return f; }

/* Largest exponent field: FP16/FP16S reserve the top field (IEEE inf/NaN),
 * FP16C does not (FluidX3D uses all 16 exponent values). */
HD int mf_topfield(mf_t f) { return (1 << f.ebits) - 1 - (f.ebits == 5 ? 1 : 0); }

HD uint32_t mf_encode(mf_t f, float x, int mode, uint32_t r)
{
    const uint32_t one = 1u << f.mbits;
    const int emin = 1 - f.bias, top = mf_topfield(f);
    const uint32_t sign = (f2u(x) >> 31) << (f.ebits + f.mbits);
    if ((f2u(x) & 0x7FFFFFFFu) == 0) return 0;
    int ex = flog2f(x);
    if (ex < emin) ex = emin;
    if (ex > top - f.bias + 1) ex = top - f.bias + 1;
    uint32_t k = round_scaled(x, f.mbits - ex, mode, r, 0xFFFFFFFFu);
    if (k == 0) return 0;
    if (k >= 2 * one) { k >>= 1; ex++; }   /* k was exactly 2*one: exact */
    int field = (k < one) ? 0 : ex + f.bias;
    uint32_t mant;
    if (field > top || (field == top && k - one > one - 1)) {
        field = top; mant = one - 1;        /* saturate */
    } else
        mant = k - (field ? one : 0);
    return sign | ((uint32_t)field << f.mbits) | mant;
}

HD float mf_decode(mf_t f, uint32_t c)
{
    uint32_t mant = c & ((1u << f.mbits) - 1);
    int field = (int)((c >> f.mbits) & ((1u << f.ebits) - 1));
    float v = field ? (float)((1u << f.mbits) + mant) * pow2f(field - f.bias - f.mbits)
                    : (float)mant * pow2f(1 - f.bias - f.mbits);
    return ((c >> (f.ebits + f.mbits)) & 1u) ? -v : v;
}

/* ---------------- block integers ---------------- */

/* Scale exponent X for a block whose max magnitude is amax. */
HD int blk_X(float amax)
{
    if (amax == 0.0f) return -127;
    int X = flog2f(amax);                   /* emax of an integer element is 0 */
    return X < -127 ? -127 : (X > 127 ? 127 : X);
}

HD uint8_t blk_scale_byte(float amax) { return amax == 0.0f ? 0 : (uint8_t)(blk_X(amax) + 127); }

/* m-bit two's-complement code of v in a block with scale exponent X. */
HD uint32_t blk_encode(int m, int X, float v, int mode, uint32_t r)
{
    const uint32_t lim = (1u << (m - 1)) - 1u;
    uint32_t k = round_scaled(v, m - 2 - X, mode, r, lim);
    int32_t s = (f2u(v) >> 31) ? -(int32_t)k : (int32_t)k;
    return (uint32_t)s & ((1u << m) - 1u);
}

HD float blk_decode(int m, uint8_t scale, uint32_t c)
{
    int32_t k = (int32_t)(c << (32 - m)) >> (32 - m);
    return (float)k * pow2f((int)scale - 127 - (m - 2));
}

/* ---------------- packing of a 32-element block ---------------- */

/* P-sep: 32 codes of m bits in m words, element l at bit l*m. */
HD uint32_t psep_get(const uint32_t *w, int m, int l)
{
    int bit = l * m, i = bit >> 5, off = bit & 31;
    uint32_t v = w[i] >> off;
    if (off + m > 32) v |= w[i + 1] << (32 - off);
    return v & ((1u << m) - 1u);
}

HD void psep_put(uint32_t *w, int m, int l, uint32_t c)
{
    int bit = l * m, i = bit >> 5, off = bit & 31;
    w[i] |= c << off;
    if (off + m > 32) w[i + 1] |= c >> (32 - off);
}

/* P-rec: a 64-byte record, 32 elements of 15 bits at bit l*15 (words
 * 0..14), bits 480..503 zero, scale byte in bits 504..511 (word 15). */
#define PREC_M 15
HD uint8_t prec_scale(const uint32_t *w) { return (uint8_t)(w[15] >> 24); }

/* ---------------- counter-based random numbers for SR ---------------- */

/* lowbias32 (C. Wellons), a 32-bit integer hash. */
HD uint32_t hash32(uint32_t x)
{
    x ^= x >> 16; x *= 0x7feb352dU;
    x ^= x >> 15; x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}

HD uint32_t sr_rand(uint32_t seed, uint32_t step, uint32_t q, uint32_t cell)
{
    return hash32(cell ^ hash32(q ^ hash32(step ^ hash32(seed))));
}

#endif
