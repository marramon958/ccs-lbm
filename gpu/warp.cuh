/*
 * warp.cuh: device storage of populations, one format per template.
 *
 * Layout (one array per direction q, SoA, x fastest):
 *   F32    float per cell
 *   F16S   uint16 per cell (codec.h FP16S; fast path through __float2half_rn)
 *   F16C   uint16 per cell (codec.h FP16C, ties away from zero as FluidX3D)
 *   PSEP<M> blocks of 32 cells along x: M words of packed elements per block,
 *          plus one scale byte per block in a separate array
 *   PREC   blocks of 32 cells along x in a 64-byte record: 32 x 15-bit
 *          elements (words 0..14) and the scale byte in bits 24..31 of word 15
 *
 * Loads are per lane and may address any cell (pull streaming reads shifted
 * cells; for blocks the shifted cell may sit in the neighbouring block).
 * Stores of block formats are warp-collective: the 32 lanes of a warp must
 * be active and hold the 32 cells of one aligned block, in lane order.
 */
#ifndef LBMGPU_WARP_CUH
#define LBMGPU_WARP_CUH

#include <cuda_fp16.h>
#include "codec.h"

#define FULL 0xFFFFFFFFu

enum fmt_t { F32 = 0, F16S = 1, F16C = 2, PSEP = 3, PREC = 4 };

/* max of a non-negative float over the warp (bit pattern order = value order) */
__device__ __forceinline__ uint32_t warp_max_u32(uint32_t v)
{
#if __CUDA_ARCH__ >= 800
    return __reduce_max_sync(FULL, v);
#else
    for (int o = 16; o > 0; o >>= 1) v = max(v, __shfl_xor_sync(FULL, v, o));
    return v;
#endif
}

/* Word w (lane w < M) of a packed block of 32 M-bit codes, one per lane. */
template <int M>
__device__ __forceinline__ uint32_t warp_pack_word(uint32_t code)
{
    const int lane = threadIdx.x & 31;
    const int w = lane < M ? lane : 0;
    const int lo = (32 * w) / M;
    uint32_t word = 0;
#pragma unroll
    for (int j = 0; j < 32 / M + 2; j++) {
        int src = lo + j;
        uint32_t c = __shfl_sync(FULL, code, src > 31 ? 31 : src);
        int b = src * M - 32 * w;               /* bit offset of element src in word w */
        if (src <= 31 && b < 32 && b > -M) word |= b >= 0 ? (c << b) : (c >> -b);
    }
    return word;
}

/* Scale exponent of the warp's block and its byte. */
__device__ __forceinline__ int warp_block_X(float v, uint8_t *byte)
{
    float amax = u2f(warp_max_u32(f2u(v) & 0x7FFFFFFFu));
    *byte = blk_scale_byte(amax);
    return blk_X(amax);
}

/* ---- P-sep ---- */

template <int M>
__device__ __forceinline__ float load_psep(const uint32_t *__restrict__ W,
                                           const uint8_t *__restrict__ SC, size_t blk, int e)
{
    const uint32_t *w = W + blk * M;
    int bit = e * M, i = bit >> 5, off = bit & 31;
    /* W is padded by one word so that w[i + 1] is always readable */
    uint32_t c = __funnelshift_r(__ldg(w + i), __ldg(w + i + 1), off) & ((1u << M) - 1u);
    return blk_decode(M, __ldg(SC + blk), c);
}

template <int M>
__device__ __forceinline__ void store_psep(uint32_t *__restrict__ W, uint8_t *__restrict__ SC,
                                           size_t blk, float v, int mode, uint32_t r)
{
    const int lane = threadIdx.x & 31;
    uint8_t byte;
    int X = warp_block_X(v, &byte);
    uint32_t word = warp_pack_word<M>(blk_encode(M, X, v, mode, r));
    if (lane < M) W[blk * M + lane] = word;
    if (lane == 0) SC[blk] = byte;
}

/* ---- P-rec (64-byte record, 15-bit elements) ---- */

__device__ __forceinline__ float load_prec(const uint32_t *__restrict__ W, size_t blk, int e)
{
    const uint32_t *w = W + blk * 16;
    int bit = e * PREC_M, i = bit >> 5, off = bit & 31;
    uint32_t c = __funnelshift_r(__ldg(w + i), __ldg(w + i + 1), off) & 0x7FFFu;
    return blk_decode(PREC_M, (uint8_t)(__ldg(w + 15) >> 24), c);
}

__device__ __forceinline__ void store_prec(uint32_t *__restrict__ W, size_t blk, float v,
                                           int mode, uint32_t r)
{
    const int lane = threadIdx.x & 31;
    uint8_t byte;
    int X = warp_block_X(v, &byte);
    uint32_t word = warp_pack_word<PREC_M>(blk_encode(PREC_M, X, v, mode, r));
    if (lane == 15) word = (uint32_t)byte << 24;
    if (lane < 16) W[blk * 16 + lane] = word;
}

/* ---- 16-bit per value ---- */

/* FP16S fast path: half(x * 2^15) with RNE in hardware, clamped so that
 * overflow saturates like codec.h. SR goes through the generic encoder. */
__device__ __forceinline__ uint16_t enc_fp16s(float x, int mode, uint32_t r)
{
    if (mode == RM_RNE) {
        float y = fminf(fmaxf(x * 32768.0f, -65504.0f), 65504.0f);
        uint16_t h = __half_as_ushort(__float2half_rn(y));
        return h == 0x8000u ? 0 : h;             /* -0 -> +0, as codec.h */
    }
    return (uint16_t)mf_encode(mf_fp16s(), x, mode, r);
}

__device__ __forceinline__ float dec_fp16s(uint16_t h)
{
    return __half2float(__ushort_as_half(h)) * 0x1.0p-15f;
}

#endif
