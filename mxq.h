/*
 * mxq: bit-exact encoder and decoder for the storage formats of lbm-mx.
 *
 * Two families:
 *   - per-value minifloats (FP32, FP16, FP16S, P16/E5, ...): sign, E exponent
 *     bits with a bias, M explicit mantissa bits, gradual underflow;
 *   - block formats: one E8M0 scale per block of n values and one element
 *     code per value. Elements are signed integers (BFP; m = 8 is OCP MXINT8)
 *     or OCP MX minifloats (E4M3, E5M2, E3M2, E2M3, E2M1).
 *
 * Block scale (OCP MX v1.0): X = floor(log2(max|v|)) - emax_elem, clamped to
 * [-127, 127]; stored as the byte X + 127 (0xFF, NaN, is never produced).
 * An all-zero block stores X = -127 and zero codes.
 *
 * Conversion choices (OCP leaves them to the implementation):
 *   - rounding to nearest even, or stochastic rounding (round up with
 *     probability equal to the discarded fraction);
 *   - overflow saturates to the largest finite element (also for E5M2,
 *     which has infinities); counted in the stats;
 *   - integer elements are clamped symmetrically to +-(2^(m-1) - 1); the
 *     code -2^(m-1) is never produced (the decoder accepts it);
 *   - zero is encoded with the sign bit clear; NaN and infinite inputs are
 *     not supported (LBM populations are finite).
 * Every scaling is by a power of two, so the arithmetic in double is exact.
 */
#ifndef MXQ_H
#define MXQ_H

#include <stdint.h>

typedef enum { MXQ_RNE = 0, MXQ_SR = 1 } mxq_round_t;

typedef struct {
    int is_int;       /* 1: signed integer element, value = k * 2^-(bits-2) */
    int bits;         /* total element / value width */
    int ebits, mbits; /* minifloat fields (sign is the remaining bit) */
    int bias;
    int has_infnan; /* IEEE-like: top exponent reserved (FP16, FP32, E5M2) */
    int e4m3_nan;   /* E4M3: only S.1111.111 is NaN */
} mxq_elem_t;

typedef struct {
    long n_sat;   /* values saturated to the largest finite code */
    long n_flush; /* non-zero values encoded as zero */
} mxq_stats_t;

/* Predefined element / value formats. */
mxq_elem_t mxq_int(int bits); /* BFP integer, 2..24 bits */
mxq_elem_t mxq_fp(int ebits, int mbits, int bias, int has_infnan, int e4m3_nan);
extern const mxq_elem_t MXQ_E4M3, MXQ_E5M2, MXQ_E3M2, MXQ_E2M3, MXQ_E2M1, MXQ_INT8;
extern const mxq_elem_t MXQ_FP32, MXQ_FP16, MXQ_FP16S, MXQ_P16E5, MXQ_P12E5, MXQ_P24E5;

double mxq_max(const mxq_elem_t *e); /* largest finite value */
int mxq_emax(const mxq_elem_t *e);   /* floor(log2(mxq_max)) */

/* Per-value codec (no shared scale). */
uint32_t mxq_encode1(const mxq_elem_t *e, double x, mxq_round_t r, uint64_t *rng, mxq_stats_t *st);
double mxq_decode1(const mxq_elem_t *e, uint32_t code);

/* Block codec: n values share one E8M0 scale byte. */
uint8_t mxq_encode_block(const mxq_elem_t *e, const double *v, int n, uint32_t *codes, mxq_round_t r,
                         uint64_t *rng, mxq_stats_t *st);
void mxq_decode_block(const mxq_elem_t *e, uint8_t scale, const uint32_t *codes, int n, double *out);

/* Uniform double in [0, 1) from a xorshift64* state (deterministic). */
double mxq_uniform(uint64_t *state);

#endif
