/* Bit-exact reference of the CCS hardware encoder and decoder (integers only).
 *
 * Cell format of CCS (the "fixed-step cell block"): the nine g_q = h_q / w_q of
 * a cell are integers k_q on the common step 2^-E. Packed word, LSB first:
 *   [3:0]            tag = w - 4, w = 4..18 (15 is reserved)
 *   [4 + q*w +: w]   k_q, two's complement, q = 0..8
 * w is the smallest width with |k_q| <= 2^(w-1) - 1 for all q.
 *
 * Encoder (constrained rounding, hardware form):
 *   y_q = round_half_up(g_q * 2^(E+F)) + r_q - 2^(F-1)    (F fractional bits,
 *         r_q an F-bit dither word; dither off: r_q = 2^(F-1))
 *   then the rounding of lbm_mx.c constrained_round_hw on y / 2^F with the
 *   targets t (integers, the exact moments 36*rho', 36*jx, 36*jy in units
 *   of the step; t0, t1, t2 of equal parity).
 * Range: an input with |round(g 2^(E+F))| >= 2^(HW_YI+F-2) gives 0 (not encoded).
 * Saturations: |p - b_i| and |a_q (k_q - y_q)| are clamped to 2^(DIFF_INT)
 * before squaring (never reached in the LBM runs; it bounds the datapath).
 */
#ifndef HW_REF_H
#define HW_REF_H
#include <stdint.h>

#define HW_Q 9
#define HW_KBITS 18                        /* widest element */
#define HW_DIFF_INT 7                      /* integer bits of the clamped differences */
#define HW_YI 20                           /* integer bits of y (|y| < 2^(HW_YI-2) at input) */
#define HW_WORD_BITS (4 + HW_Q * HW_KBITS) /* 166 */

typedef struct {
    uint64_t w[3];
} hw_word_t; /* 166-bit packed cell */

/* encoder core: 1 if the result fits in 18 bits (else k is undefined) */
int hw_enc_round(const float g[HW_Q], int E, int F, int NC, const int32_t t[3], const uint32_t r[HW_Q],
                 int32_t k[HW_Q]);
/* the same with an integer offset sig per population (tile reference): returns
   the residuals k - sig, with the targets moved by the moments of sig */
int hw_enc_round_off(const float g[HW_Q], int E, int F, int NC, const int32_t t[3], const uint32_t r[HW_Q],
                     const int32_t *sig, int32_t k[HW_Q]);
int hw_width(const int32_t k[HW_Q]);
hw_word_t hw_pack(const int32_t k[HW_Q]);
/* decoder: integers and the FP32 values k * 2^-E */
void hw_unpack(hw_word_t wd, int32_t k[HW_Q]);
void hw_to_fp32(const int32_t k[HW_Q], int E, float g[HW_Q]);

#endif
