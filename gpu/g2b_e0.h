/*
 * g2b_e0.h: C interface of the GPU cell-block step (g2b_e0.cu) for the
 * driver g2b_main.c.
 *
 * The step is step_m3 of lbm_mx.c at the design point (common step
 * 2^-E, widths 4..18, constrained rounding of hw_ref with N_C = 0 and F
 * dither bits), with the boundaries of lbm_mx's cases. Fluid cells are
 * stored as 16-bit integers k_q on the step 2^-E (the fixw16 layout of
 * bench_d2q9: no width tag); obstacle cells hold their populations in
 * double, as lbm_mx does (copies of fluid values plus the moving-wall
 * term, not block-stored).
 *
 * Lattice layout in this interface: G[cell * 9 + q], doubles, as lbm_mx's
 * L.f in step_m3 (g = h / w).
 */
#ifndef LBMGPU_G2B_E0_H
#define LBMGPU_G2B_E0_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int nx, ny, E, F, top_moving, fast;
    int inplace;                 /* GPU: one lattice, Esoteric-Pull, every cell in 16 bits */
    int fastk;                   /* with inplace and fast: the fast kernel (same bits) */
    int rng1;                    /* target draws from the dither hashes (hash random numbers only) */
    int fint;                    /* the body force in integers (FAST, with rng1) */
    int32_t fd_i;                /* Fd 2^(E+F) = fd_i + fd_f 2^-24 */
    uint32_t fd_f;
    float fdf;                   /* (float)Fd, for the force condition */
    int psr;                     /* plain SR on 2^-E per population (FAST; no targets) */
    int enc32;                   /* fint encoder in FP32/int32, same bits */
    int h3;                      /* fint with three hashes per attempt (F = 8) */
    int hkey;                    /* fast kernel takes the per-step hash keys from the host, same bits */
    int spec;                    /* fast kernel specialised to the mode (--psr, or --fint --enc32 --h3), same bits */
    int fma;                     /* FP32 collision of the fast modes with explicit FMA and one
                                    reciprocal (host emulation the same; changes the bits) */
    float kw[9];                 /* w_q 2^-E (k -> h in one product, same bits) */
    float kx[9], ky[9];          /* (36 / a_q) 2^(E+F) and (36 / a_q) 2^E (h' -> x or y in one product) */
    float sx, sy;                /* 2^-(E+F), 2^-E */
    int pw;                      /* in-place lattice in fields of pw bits (12..16),
                                    packed per warp, escapes in a hash table; 0: int16 slots */
    int esc_log2;                /* log2 of the capacity of each escape table (0: auto) */
    float om;                    /* (float)omega, as step_m3 */
    double Fd, Dw;               /* dyadic(force), dyadic(6 top_ux) */
    uint32_t seed;
    const unsigned char *obst;   /* [cell] */
    const unsigned char *dead;   /* [cell * 9 + q] */
} g2b_geom_t;

/* counters: encoder attempts that failed, 16-bit clamps, scale shifts
   (step 2^(-E+sh), sh > 0), cells with targets off the grid; fluid
   cell updates of the fast kernel that took the general path; packed fields:
   values stored as escapes, escape errors (table full or entry missing) */
enum { G2B_FAIL, G2B_CLAMP, G2B_SHIFT, G2B_OFFGRID, G2B_SLOW, G2B_ESC, G2B_EERR, G2B_NCNT };

typedef double (*g2b_uni_t)(void *);

/* One step on the host, the same cell code as the kernel. G in/out
   (lbm_mx layout), Gn scratch of the same size, forced[cell] out.
   uni == NULL: the GPU random numbers (counter-based hash of seed, step,
   cell and draw); otherwise uni(ust) in lbm_mx's order of draws (fluid
   cells in index order), which reproduces lbm_mx's mxq stream. */
void g2b_host_step(const g2b_geom_t *g, double *G, double *Gn, unsigned char *forced, uint32_t step,
                   g2b_uni_t uni, void *ust, long cnt[G2B_NCNT]);

/* GPU: upload the state (fluid values must be multiples of 2^-E within
   16 bits), run steps step0 .. step0 + n - 1, read back (in lbm_mx's
   layout, also for the in-place lattice). With inplace, obstacle cells are
   16-bit too: the moving-wall term is not stored but added when a fluid
   cell pulls from the lid, which gives the same values as lbm_mx. */
/* fill kw, kx, ky, sx, sy of g from E and F */
void g2b_set_consts(g2b_geom_t *g);
int g2b_gpu_init(const g2b_geom_t *g, const double *G, const unsigned char *forced);
int g2b_gpu_steps(uint32_t step0, int n);
/* timing: n steps from step0 with the forced flags not written (only
   the diagnostics read them); returns the elapsed milliseconds */
double g2b_gpu_time(uint32_t step0, int n);
void g2b_gpu_free(void);
int g2b_gpu_get(double *G, unsigned char *forced, long cnt[G2B_NCNT]);
int g2b_gpu_get_cell(int cell, double G9[9], unsigned char *forced);
const char *g2b_gpu_name(void);

#ifdef __cplusplus
}
#endif
#endif
