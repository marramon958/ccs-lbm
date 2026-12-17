/*
 * Device tests of warp.cuh: the GPU stores and loads must give the same
 * bits as the host codec (codec.h, itself tested against mxq), for RNE and
 * for SR with the same counter-based random numbers.
 *
 * Build and run: make gpu-test ARCH=sm_70|sm_80|sm_90
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <vector>

#include "warp.cuh"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(2); } } while (0)

static long n_checks, n_fail;
#define CHECK(cond, ...) do { n_checks++; if (!(cond)) { if (n_fail++ < 20) { \
    printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } } while (0)

static const int NB = 1 << 14;      /* blocks of 32 values */
static const uint32_t SEED = 12345;

/* ---- kernels: warp i encodes block i ---- */

template <int M>
__global__ void k_store_psep(const float *v, uint32_t *W, uint8_t *SC, int mode)
{
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t blk = gid >> 5;
    store_psep<M>(W, SC, blk, v[gid], mode, sr_rand(SEED, 0, 0, gid));
}

template <int M>
__global__ void k_load_psep(const uint32_t *W, const uint8_t *SC, const int *idx, float *out)
{
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    out[gid] = load_psep<M>(W, SC, (size_t)(idx[gid] >> 5), idx[gid] & 31);
}

__global__ void k_store_prec(const float *v, uint32_t *W, int mode)
{
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    store_prec(W, gid >> 5, v[gid], mode, sr_rand(SEED, 0, 0, gid));
}

__global__ void k_load_prec(const uint32_t *W, const int *idx, float *out)
{
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    out[gid] = load_prec(W, (size_t)(idx[gid] >> 5), idx[gid] & 31);
}

__global__ void k_fp16(const float *v, uint16_t *s_fast, uint16_t *c, float *ds, float *dc, int mode)
{
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t r = sr_rand(SEED, 0, 0, gid);
    s_fast[gid] = enc_fp16s(v[gid], mode, r);
    c[gid] = (uint16_t)mf_encode(mf_fp16c(), v[gid], mode == RM_RNE ? RM_HALFUP : mode, r);
    ds[gid] = dec_fp16s(s_fast[gid]);
    dc[gid] = mf_decode(mf_fp16c(), c[gid]);
}

/* ---- host data ---- */

static uint64_t rs = 0x2545F4914F6CDD1Dull;
static uint32_t rnd32(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint32_t)(rs >> 32); }

static std::vector<float> make_values(void)
{
    std::vector<float> v((size_t)NB * 32);
    for (int b = 0; b < NB; b++) {
        int base = (int)(rnd32() % 40) - 36, kind = b % 6;
        for (int l = 0; l < 32; l++) {
            float x;
            if (kind == 0) x = 0.0f;
            else if (kind == 1) x = u2f(rnd32() & 0x807FFFFFu);                 /* subnormals */
            else {
                double m = 1.0 + (rnd32() & 0x7FFFFF) * 0x1.0p-23;
                x = (float)ldexp(m, base - (int)(rnd32() % 20));
                if (rnd32() % 10 == 0) x = 0.0f;
            }
            v[(size_t)b * 32 + l] = (rnd32() & 1) ? -x : x;
        }
    }
    return v;
}

template <typename T>
static T *dev(const std::vector<T> &h)
{
    T *d; CK(cudaMalloc(&d, h.size() * sizeof(T) + 64));
    CK(cudaMemset(d, 0, h.size() * sizeof(T) + 64));
    CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

template <typename T>
static std::vector<T> host(const T *d, size_t n)
{
    std::vector<T> h(n);
    CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

/* host reference of one block: scale byte and packed words */
static void ref_block(const float *v, int m, int mode, size_t blk, uint32_t *w, uint8_t *byte)
{
    float amax = 0;
    for (int l = 0; l < 32; l++) amax = fmaxf(amax, fabsf(v[l]));
    *byte = blk_scale_byte(amax);
    int X = blk_X(amax);
    for (int l = 0; l < 32; l++)
        psep_put(w, m, l, blk_encode(m, X, v[l], mode, sr_rand(SEED, 0, 0, (uint32_t)(blk * 32 + l))));
}

template <int M>
static void test_psep(const std::vector<float> &v, const std::vector<int> &idx, int mode)
{
    float *dv = dev(v);
    uint32_t *W; uint8_t *SC; int *di = dev(idx); float *dout;
    CK(cudaMalloc(&W, ((size_t)NB * M + 1) * 4)); CK(cudaMemset(W, 0, ((size_t)NB * M + 1) * 4));
    CK(cudaMalloc(&SC, NB));
    CK(cudaMalloc(&dout, idx.size() * 4));
    k_store_psep<M><<<NB * 32 / 256, 256>>>(dv, W, SC, mode);
    k_load_psep<M><<<(int)idx.size() / 256, 256>>>(W, SC, di, dout);
    CK(cudaDeviceSynchronize());
    std::vector<uint32_t> hw = host(W, (size_t)NB * M);
    std::vector<uint8_t> hs = host(SC, NB);
    std::vector<float> ho = host(dout, idx.size());
    for (int b = 0; b < NB; b++) {
        uint32_t w[17] = {0}; uint8_t byte;
        ref_block(&v[(size_t)b * 32], M, mode, b, w, &byte);
        CHECK(hs[b] == byte, "psep M=%d mode %d block %d scale", M, mode, b);
        for (int i = 0; i < M; i++)
            CHECK(hw[(size_t)b * M + i] == w[i], "psep M=%d mode %d block %d word %d", M, mode, b, i);
    }
    for (size_t i = 0; i < idx.size(); i++) {
        int b = idx[i] >> 5, e = idx[i] & 31;
        float want = blk_decode(M, hs[b], psep_get(&hw[(size_t)b * M], M, e));
        CHECK(ho[i] == want, "psep M=%d load %zu", M, i);
    }
    cudaFree(dv); cudaFree(W); cudaFree(SC); cudaFree(di); cudaFree(dout);
}

static void test_prec(const std::vector<float> &v, const std::vector<int> &idx, int mode)
{
    float *dv = dev(v);
    uint32_t *W; int *di = dev(idx); float *dout;
    CK(cudaMalloc(&W, ((size_t)NB * 16 + 1) * 4));
    CK(cudaMalloc(&dout, idx.size() * 4));
    k_store_prec<<<NB * 32 / 256, 256>>>(dv, W, mode);
    k_load_prec<<<(int)idx.size() / 256, 256>>>(W, di, dout);
    CK(cudaDeviceSynchronize());
    std::vector<uint32_t> hw = host(W, (size_t)NB * 16);
    std::vector<float> ho = host(dout, idx.size());
    for (int b = 0; b < NB; b++) {
        uint32_t w[17] = {0}; uint8_t byte;
        ref_block(&v[(size_t)b * 32], PREC_M, mode, b, w, &byte);
        w[15] = (uint32_t)byte << 24;
        for (int i = 0; i < 16; i++)
            CHECK(hw[(size_t)b * 16 + i] == w[i], "prec mode %d block %d word %d", mode, b, i);
    }
    for (size_t i = 0; i < idx.size(); i++) {
        const uint32_t *w = &hw[(size_t)(idx[i] >> 5) * 16];
        float want = blk_decode(PREC_M, prec_scale(w), psep_get(w, PREC_M, idx[i] & 31));
        CHECK(ho[i] == want, "prec load %zu", i);
    }
    cudaFree(dv); cudaFree(W); cudaFree(di); cudaFree(dout);
}

static void test_fp16(const std::vector<float> &v, int mode)
{
    size_t n = v.size();
    float *dv = dev(v), *ds, *dc;
    uint16_t *s, *c;
    CK(cudaMalloc(&s, n * 2)); CK(cudaMalloc(&c, n * 2));
    CK(cudaMalloc(&ds, n * 4)); CK(cudaMalloc(&dc, n * 4));
    k_fp16<<<(int)(n / 256), 256>>>(dv, s, c, ds, dc, mode);
    CK(cudaDeviceSynchronize());
    std::vector<uint16_t> hs = host(s, n), hc = host(c, n);
    std::vector<float> hds = host(ds, n), hdc = host(dc, n);
    for (size_t i = 0; i < n; i++) {
        uint32_t r = sr_rand(SEED, 0, 0, (uint32_t)i);
        uint32_t ws = mf_encode(mf_fp16s(), v[i], mode, r);
        uint32_t wc = mf_encode(mf_fp16c(), v[i], mode == RM_RNE ? RM_HALFUP : mode, r);
        CHECK(hs[i] == ws, "FP16S mode %d value %a got %04x want %04x", mode, v[i], hs[i], ws);
        CHECK(hc[i] == wc, "FP16C mode %d value %a", mode, v[i]);
        CHECK(hds[i] == mf_decode(mf_fp16s(), hs[i]), "FP16S decode %04x", hs[i]);
        CHECK(hdc[i] == mf_decode(mf_fp16c(), hc[i]), "FP16C decode %04x", hc[i]);
    }
    cudaFree(dv); cudaFree(s); cudaFree(c); cudaFree(ds); cudaFree(dc);
}

int main(void)
{
    cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
    printf("device: %s (sm_%d%d)\n", p.name, p.major, p.minor);
    std::vector<float> v = make_values();
    std::vector<int> idx((size_t)NB * 32);
    for (size_t i = 0; i < idx.size(); i++) idx[i] = (int)(rnd32() % (NB * 32));
    for (int mode = RM_RNE; mode <= RM_SR; mode++) {
        test_psep<12>(v, idx, mode);
        test_psep<14>(v, idx, mode);
        test_psep<16>(v, idx, mode);
        test_prec(v, idx, mode);
        test_fp16(v, mode);
    }
    printf("%ld checks, %ld failures\n", n_checks, n_fail);
    return n_fail != 0;
}
