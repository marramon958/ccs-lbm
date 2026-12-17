/*
 * lbm_mx: a D2Q9 lattice Boltzmann solver that runs a reduced storage
 * format of the populations in lockstep with an FP64 run of the same
 * scheme, and compares the two.
 *
 * Time step (the same in both runs):
 *   1. body force as a population transfer (F/9 on axes, F/36 on diagonals),
 *      skipped in a cell if a population would not stay above the transfer;
 *   2. pull streaming, periodic in x and y;
 *   3. obstacle cells take the reversed populations of what streamed in;
 *   4. moving walls overwrite three populations of the wall cells;
 *   5. BGK collision on fluid cells.
 *
 * Usage: lbm_mx CASE OUTDIR [OPTIONS]
 *
 * CASE: the six flows of the paper, poiseuille couette taylor_green cavity
 *   cyl1 cyl2c; and poiseuille_u05 couette_u05 (the channels at U = 0.05),
 *   tg_long (10^6 steps, mass drift), cavity1000 (Re 1000), cyl2 (a shorter
 *   tandem whose wake does not settle) and lehmannW (the channel of Lehmann
 *   et al., W cells wide).
 *
 * Case options, applied in the order given:
 *   --refine R      the case on a grid refined R times (diffusive scaling)
 *   --steps N       number of steps
 *
 * Run modes (at most one; without any, a plain FP64 run):
 *   --store FORMAT  FP32 arithmetic on h = f - w, h stored in FORMAT: a name
 *                   of quant.h (fp16s, bfp_dir32_m12, ...) or, built with
 *                   make ZFP=1, zfpR / zfpRu (ZFP at R bits per value).
 *                   Writes m2.csv.
 *   --m3 plain|cons|cons2 --bits M
 *                   the g_q = h_q / w_q of each cell as one block, an E8M0
 *                   scale and M-bit integers: plain rounding, rounding then
 *                   correction of the moments (cons), or rounding constrained
 *                   to keep the moments exactly (cons2). Writes m3.csv.
 *     --step E [--widths MIN:STEP:MAX]
 *                   CCS: integers on the common step 2^-E with a width per
 *                   cell (default 4:1:18); also m4_hist.csv, m6_groups.csv
 *     --dither      cons2 rounds y + U(-1/2, 1/2)
 *     --hw NC:F     hardware form of cons2 (F fractional bits, NC flip
 *                   candidates), bit-exact with hw/hw_ref.c
 *     --ref eq|rand tile reference (with --step and --hw): the stored
 *                   integers are offset by the equilibrium of their tile in
 *                   integers (eq) or by pseudo-random integers (rand, a
 *                   neutrality test); also state_hash.csv
 *     --ref-tile B  tiles of B x B cells (4)
 *     --ref-every K the reference is updated every K steps (4)
 *     --neq         (with --step) f - f^eq stored on the step, with the
 *                   exact moments
 *     --dump-vectors PATH:N
 *                   (with --hw) the encoder inputs of the first N cells, as
 *                   test vectors for hw/tb
 *   --fp64rev       FP64 against FP64 with the moments summed in the reverse
 *                   order of q
 *   --dref          FP64 against FP64 on the grid refined twice: the
 *                   discretisation difference d of u, f - f^eq and the wall
 *                   shear, dref.csv
 *
 * Other options:
 *   --sr            stochastic rounding (with --store or --m3)
 *   --verify        (with --store or --m3) full-grid comparison with FP64:
 *                   verify.csv, onestep.csv, forces.csv, maps/
 *   --snaps N       number of snapshots (20)
 *   --seed N        random stream N > 0 for dither and SR (default stream
 *                   otherwise)
 *   --fields        (plain FP64 run) u and rho at each snapshot, in
 *                   OUTDIR/fields/iter_N/{ux_final,uy_final,
 *                   rho_final_validation}.csv, as error_control/compare.py
 *                   reads them
 *
 * The cylinder cases also write the transverse velocity at a probe behind
 * the cylinders: probe.csv (and probe_ref.csv for the FP64 run).
 */
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "quant.h"
#include "hw/hw_ref.h"

#define Q 9
static const int CX[Q] = {0, 1, 0, -1, 0, 1, -1, -1, 1};
static const int CY[Q] = {0, 0, 1, 0, -1, 1, 1, -1, -1};
static const int OPP[Q] = {0, 3, 4, 1, 2, 7, 8, 5, 6};
static const double W[Q] = {4.0 / 9,  1.0 / 9,  1.0 / 9,  1.0 / 9, 1.0 / 9,
                            1.0 / 36, 1.0 / 36, 1.0 / 36, 1.0 / 36};

typedef struct {
    const char *name;
    int nx, ny, steps;
    double omega, force;
    int kind;       /* 0 rest, 1 TG, 2 channel parabola */
    double u0;      /* TG amplitude or parabola u_max */
    int top_moving; /* 0 none, 1 whole top row, 2 cavity lid */
    double top_ux;
    int ncyl;
    double cyl[2][3];
    int probe_x, probe_y;   /* wake probe, -1 if none */
    int probe_x0, probe_y0; /* the probe of the unrefined case */
    /* refinement (--refine, --dref): r x r fine cells per case cell,
       diffusive scaling; trim = rows dropped at each end in y */
    int r, trim, nx0, ny0;
    int lid_x0, lid_x1; /* moving-wall cells of the cavity lid, [x0, x1) */
} case_t;

static double nu_from_omega(double om) { return (1.0 / om - 0.5) / 3.0; }
static double omega_from_nu(double nu) { return 1.0 / (3.0 * nu + 0.5); }

/* Body-force factor of cyl2c: Re_D = 100 */
#define CYL2C_DRAG 4.22

static int make_case(const char *name, case_t *c)
{
    memset(c, 0, sizeof(*c));
    c->name = name;
    c->probe_x = c->probe_y = -1;
    if (!strncmp(name, "poiseuille", 10) || !strncmp(name, "couette", 7)) {
        /* "_u05" suffix: the same channel at U = 0.05 instead of 0.01, to
           check that the stagnation of FP16S with RNE is not an artefact of
           the low Mach number */
        double U = strstr(name, "_u05") ? 0.05 : 0.01;
        if (strcmp(name, "poiseuille") && strcmp(name, "couette") && strcmp(name, "poiseuille_u05") &&
            strcmp(name, "couette_u05"))
            return 0;
        c->nx = 16;
        c->ny = 60;
        c->omega = 1.0;
        double nu = nu_from_omega(1.0), h = c->ny - 2;
        c->steps = (int)(2 * h * h / nu) / 1000 * 1000;
        if (!strncmp(name, "poiseuille", 10))
            c->force = 3.0 * 8.0 * nu * U / (h * h);
        else {
            c->top_moving = 1;
            c->top_ux = U;
        }
    } else if (!strncmp(name, "lehmann", 7)) {
        /* "lehmannW": the 2D channel in the regime of Lehmann et al. 2022,
           sec. 4.1: u_max = 0.1, Re = u_max W / nu = 10 for a
           channel W = 2R cells wide, body force, analytic profile */
        int w = atoi(name + 7);
        if (w < 4) return 0;
        double U = 0.1, h = w, nu = U * h / 10.0;
        c->nx = 16;
        c->ny = w + 2;
        c->omega = omega_from_nu(nu);
        c->steps = (int)(20 * h * h / nu) / 1000 * 1000 + 1000;
        c->force = 3.0 * 8.0 * nu * U / (h * h);
    } else if (!strcmp(name, "taylor_green")) {
        c->nx = c->ny = 128;
        c->omega = 1.0;
        c->steps = 1000;
        c->kind = 1;
        c->u0 = 0.01;
    } else if (!strcmp(name, "tg_long")) {
        /* drift test: periodic, no walls, no force; 10^6 steps */
        c->nx = c->ny = 64;
        c->omega = 1.95;
        c->steps = 1000000;
        c->kind = 1;
        c->u0 = 0.02;
    } else if (!strcmp(name, "cavity")) {
        c->nx = c->ny = 80;
        c->steps = 50000;
        c->omega = omega_from_nu(0.1 * (80 - 2) / 100.0);
        c->top_moving = 2;
        c->top_ux = 0.1;
    } else if (!strcmp(name, "cavity1000")) {
        /* Re 1000, against Ghia et al.; 128 fluid cells, lid 0.1,
           nu = 0.1 * 128 / 1000 = 0.0128 (omega ~ 1.86) */
        c->nx = c->ny = 130;
        c->steps = 130000;
        c->omega = omega_from_nu(0.1 * (130 - 2) / 1000.0);
        c->top_moving = 2;
        c->top_ux = 0.1;
    } else if (!strcmp(name, "cyl2c")) {
        /* Two cylinders in tandem: L/D = 5 (centres 95 cells apart, D = 19)
           on nx = 800, Re_D = 100. The wake of the second cylinder re-enters
           through the periodic x boundary; on nx = 800 the flow settles to a
           limit cycle (period spread over windows of 2 * 10^4 steps 0.05 %
           after 2 * 10^5 steps, 0.025 % after 3 * 10^5), so the run is a
           spin-up of 2 * 10^5 steps and 6 * 10^4 steps of measurement. On
           nx = 640 and 960 it does not settle at Re_D 100 (0.5-1 %); the
           tandem cyl2, L/D 3.2 on nx 320, amplifies perturbations. */
        c->nx = 800;
        c->ny = 80;
        c->steps = 260000;
        double h = c->ny - 2, nu = 0.04 * 19 / 100.0, drag = CYL2C_DRAG;
        c->omega = omega_from_nu(nu);
        c->force = drag * 3.0 * 12.0 * nu * 0.04 / (h * h);
        c->kind = 2;
        c->u0 = 1.5 * 0.04;
        c->ncyl = 2;
        c->cyl[0][0] = 90;
        c->cyl[0][1] = 40;
        c->cyl[0][2] = 9;
        c->cyl[1][0] = 185;
        c->cyl[1][1] = 40;
        c->cyl[1][2] = 9;
        c->probe_x = 245;
        c->probe_y = 44;
    } else if (!strcmp(name, "cyl1") || !strcmp(name, "cyl2")) {
        int two = !strcmp(name, "cyl2");
        c->nx = two ? 320 : 240;
        c->ny = two ? 80 : 60;
        c->steps = 40000;
        double r = two ? 9 : 8, d = 2 * r + 1, h = c->ny - 2;
        double nu = 0.04 * d / 100.0, drag = two ? 8.0 : 5.5;
        c->omega = omega_from_nu(nu);
        c->force = drag * 3.0 * 12.0 * nu * 0.04 / (h * h);
        c->kind = 2;
        c->u0 = 1.5 * 0.04;
        if (two) {
            c->ncyl = 2;
            c->cyl[0][0] = 90;
            c->cyl[0][1] = 40;
            c->cyl[0][2] = 9;
            c->cyl[1][0] = 150;
            c->cyl[1][1] = 40;
            c->cyl[1][2] = 9;
            c->probe_x = 210;
            c->probe_y = 44;
        } else {
            c->ncyl = 1;
            c->cyl[0][0] = 60;
            c->cyl[0][1] = 30;
            c->cyl[0][2] = 8;
            c->probe_x = 110;
            c->probe_y = 34;
        }
    } else
        return 0;
    c->r = 1;
    c->nx0 = c->nx;
    c->ny0 = c->ny;
    c->probe_x0 = c->probe_x;
    c->probe_y0 = c->probe_y;
    c->lid_x0 = 1;
    c->lid_x1 = c->nx - 1;
    return 1;
}

/* Case at refinement r with diffusive scaling:
   r x r fine cells per cell, r^2 steps per step, omega unchanged, lattice
   velocities / r, body force / r^3. Cases with a moving wall keep one-cell
   walls in y (the outer r - 1 fine rows of each wall are dropped). */
static void refine_case(case_t *c, int r)
{
    int rt = c->r * r; /* refinements compose */
    c->r = rt;
    c->trim = c->top_moving ? rt - 1 : 0;
    c->nx = c->nx0 * rt;
    c->ny = c->ny0 * rt - 2 * c->trim;
    c->steps *= r * r;
    c->force /= (double)r * r * r;
    c->top_ux /= r;
    c->lid_x0 = rt;
    c->lid_x1 = rt * (c->nx0 - 1);
    /* the probe at fine cell r * x0 + r / 2 of its coarse cell (the formula
       of the refined runs in the paper); cases with a probe have no trimmed
       rows */
    if (c->probe_x0 >= 0 && !c->trim) {
        c->probe_x = c->probe_x0 * rt + rt / 2;
        c->probe_y = c->probe_y0 * rt + rt / 2;
    } else
        c->probe_x = c->probe_y = -1;
}

/* obstacle cell of the unrefined case */
static int obst0(const case_t *c, int x, int y)
{
    if (c->kind != 1 && (y == 0 || y == c->ny0 - 1)) return 1;
    if (c->top_moving == 2 && (x == 0 || x == c->nx0 - 1)) return 1;
    for (int k = 0; k < c->ncyl; k++) {
        double cx = c->cyl[k][0], cy = c->cyl[k][1], r = c->cyl[k][2];
        if (y >= (int)(cy - r - 1) && y < (int)(cy + r + 2) && x >= (int)(cx - r - 1) &&
            x < (int)(cx + r + 2) && (x - cx) * (x - cx) + (y - cy) * (y - cy) <= r * r)
            return 1;
    }
    return 0;
}

typedef struct {
    int nx, ny;
    double *f, *t; /* [cell*Q + q] */
    unsigned char *obst;
    unsigned char *dead; /* [cell*Q + q]: obstacle population that streams
                              into another obstacle cell, never to the fluid */
} lat_t;

/* Populations of obstacle cells whose next streaming target is an obstacle
   cell only travel between obstacle cells (the rebound sends them back to an
   obstacle cell too), so they never reach the fluid. At the lid corners of
   the cavity such a loop also passes through the moving-wall condition and
   grows without bound (-cx every second step), which does not change the
   fluid in FP64 but would set the shared exponent of a block. They are set
   to zero (h = 0, f = w) and are not stored. */
static void mark_dead(lat_t *L)
{
    int nx = L->nx, ny = L->ny;
    L->dead = calloc((size_t)nx * ny * Q, 1);
    for (int y = 0; y < ny; y++)
        for (int x = 0; x < nx; x++) {
            if (!L->obst[y * nx + x]) continue;
            for (int q = 0; q < Q; q++) {
                int xd = (x + CX[q] + nx) % nx, yd = (y + CY[q] + ny) % ny;
                L->dead[(y * nx + x) * Q + q] = L->obst[yd * nx + xd];
            }
        }
}

static void feq(double rho, double ux, double uy, double *out)
{
    double u2 = ux * ux + uy * uy;
    for (int q = 0; q < Q; q++) {
        double cu = CX[q] * ux + CY[q] * uy;
        out[q] = rho * W[q] * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * u2);
    }
}

/* g_rev: sum the moments in the reverse order of q (FP64-versus-FP64 run
   that only changes the rounding of the sums, --fp64rev) */
static int g_rev;

static void moments(const double *f, double *rho, double *ux, double *uy)
{
    double r = 0, jx = 0, jy = 0;
    if (g_rev)
        for (int q = Q - 1; q >= 0; q--) {
            r += f[q];
            jx += CX[q] * f[q];
            jy += CY[q] * f[q];
        }
    else
        for (int q = 0; q < Q; q++) {
            r += f[q];
            jx += CX[q] * f[q];
            jy += CY[q] * f[q];
        }
    *rho = r;
    *ux = jx / r;
    *uy = jy / r;
}

static void init(const case_t *c, lat_t *L)
{
    int nx = c->nx, ny = c->ny;
    L->nx = nx;
    L->ny = ny;
    L->f = calloc((size_t)nx * ny * Q, sizeof(double));
    L->t = calloc((size_t)nx * ny * Q, sizeof(double));
    L->obst = calloc((size_t)nx * ny, 1);
    for (int y = 0; y < ny; y++)
        for (int x = 0; x < nx; x++) L->obst[y * nx + x] = obst0(c, x / c->r, (y + c->trim) / c->r);
    mark_dead(L);
    /* coordinates of the unrefined case at the fine cell centres */
    const double off = (c->r - 1) / 2.0, sc = 1.0 / c->r;
    const int nx0 = c->nx0, ny0 = c->ny0;
    for (int y = 0; y < ny; y++)
        for (int x = 0; x < nx; x++) {
            int i = y * nx + x;
            double ux = 0, uy = 0;
            for (int q = 0; q < Q; q++) L->f[i * Q + q] = W[q];
            if (L->obst[i]) continue;
            double X = (x - off) / c->r, Y = (y - off + c->trim) / c->r;
            if (c->kind == 1) {
                ux = sc * (-c->u0 * cos(2 * M_PI * X / nx0) * sin(2 * M_PI * Y / ny0));
                uy = sc * (c->u0 * sin(2 * M_PI * X / nx0) * cos(2 * M_PI * Y / ny0));
            } else if (c->kind == 2) {
                double h = ny0 - 2;
                ux = sc * (c->u0 * 4 * (Y - 0.5) * (ny0 - 1 - 0.5 - Y) / (h * h));
                uy = sc * (0.001 * sin(2 * M_PI * X / nx0));
            }
            feq(1.0, ux, uy, &L->f[i * Q]);
        }
}

static void force_cell(double *f, double fx)
{
    double w1 = fx / 9.0, w2 = fx / 36.0; /* density = 1, fx > 0 */
    if (!(f[3] > w1 && f[6] > w2 && f[7] > w2)) return;
    f[1] += w1;
    f[5] += w2;
    f[8] += w2;
    f[3] -= w1;
    f[6] -= w2;
    f[7] -= w2;
}

static void step(const case_t *c, lat_t *L)
{
    int nx = L->nx, ny = L->ny;
    double om = c->omega;
    if (c->force != 0.0)
        for (int i = 0; i < nx * ny; i++)
            if (!L->obst[i]) force_cell(&L->f[i * Q], c->force);
    for (int y = 0; y < ny; y++)
        for (int x = 0; x < nx; x++) {
            int i = y * nx + x;
            for (int q = 0; q < Q; q++) {
                int xs = (x - CX[q] + nx) % nx, ys = (y - CY[q] + ny) % ny;
                L->t[i * Q + q] = L->f[(ys * nx + xs) * Q + q];
            }
        }
    for (int i = 0; i < nx * ny; i++)
        if (L->obst[i])
            for (int q = 0; q < Q; q++) L->f[i * Q + q] = L->t[i * Q + OPP[q]];
    /* moving walls: bottom wall at rest (no change), top wall at top_ux */
    if (c->top_moving) {
        int y = ny - 1;
        double cx = c->top_ux / 6.0;
        for (int x = 0; x < nx; x++) {
            int i = y * nx + x;
            if (!L->obst[i]) continue;
            if (c->top_moving == 2 && !(x >= c->lid_x0 && x < c->lid_x1)) continue;
            const double *t = &L->t[i * Q];
            L->f[i * Q + 4] = t[2];
            L->f[i * Q + 7] = t[5] - cx;
            L->f[i * Q + 8] = t[6] + cx;
        }
        /* bottom wall: moving wall with u = 0, same as plain rebound */
    }
    for (int i = 0; i < nx * ny * Q; i++)
        if (L->dead[i]) L->f[i] = W[i % Q];
    for (int i = 0; i < nx * ny; i++) {
        if (L->obst[i]) continue;
        const double *t = &L->t[i * Q];
        double rho, ux, uy, e[Q];
        moments(t, &rho, &ux, &uy);
        feq(rho, ux, uy, e);
        for (int q = 0; q < Q; q++) L->f[i * Q + q] = t[q] + om * (e[q] - t[q]);
    }
}

static void write_grid(const char *path, const double *v, int nx, int ny)
{
    FILE *fp = fopen(path, "w");
    if (!fp) {
        perror(path);
        exit(1);
    }
    for (int y = 0; y < ny; y++)
        for (int x = 0; x < nx; x++) fprintf(fp, "%.17g%c", v[y * nx + x], x == nx - 1 ? '\n' : ',');
    fclose(fp);
}

static void dump_fields(const char *out, int it, const lat_t *L)
{
    char d[1024], p[1200];
    int n = L->nx * L->ny;
    double *r = calloc(n, sizeof(double)), *ux = calloc(n, sizeof(double)), *uy = calloc(n, sizeof(double));
    for (int i = 0; i < n; i++)
        if (!L->obst[i]) moments(&L->f[i * Q], &r[i], &ux[i], &uy[i]);
    snprintf(d, sizeof d, "%s/fields", out);
    mkdir(d, 0755);
    snprintf(d, sizeof d, "%s/fields/iter_%08d", out, it);
    mkdir(d, 0755);
    snprintf(p, sizeof p, "%s/ux_final.csv", d);
    write_grid(p, ux, L->nx, L->ny);
    snprintf(p, sizeof p, "%s/uy_final.csv", d);
    write_grid(p, uy, L->nx, L->ny);
    snprintf(p, sizeof p, "%s/rho_final_validation.csv", d);
    write_grid(p, r, L->nx, L->ny);
    free(r);
    free(ux);
    free(uy);
}

#include "verify.inc"

/* options that reach deep into the run modes */
static int g_verify;                               /* --verify */
static long g_seed;                                /* --seed N */
static int g_ref, g_ref_tile = 4, g_ref_every = 4; /* --ref, --ref-tile, --ref-every */
static const char *g_dump_path;                    /* --dump-vectors PATH:N */
static long g_dump_n;

/* ------------------------------------------------------------------------
 * --store: compute in FP32 on shifted populations h = f - w (rho_ref = 1), store
 * h through a storage format (mxq) after every step. The FP64 reference runs
 * in lockstep in the same process.
 * ---------------------------------------------------------------------- */
typedef struct {
    const fmt_t *F;
    mxq_elem_t e;
    mxq_round_t rnd;
    uint64_t rng;
    mxq_stats_t st;
    double zfp_rate; /* > 0: store through ZFP at this fixed rate */
    int zfp_align;   /* blocks aligned to 64-bit words (zfpR) or not (zfpRu) */
} store_t;

#ifdef LBM_ZFP
#include <zfp.h>
/* ZFP baseline: each direction q is one 2D FP32 field
   of nx x ny values, compressed in fixed-rate mode with aligned blocks, so
   every 4 x 4 block takes exactly 16 R bits and can be read on its own
   (random access), then decompressed. Aligned blocks (zfpR) round 16 R up
   to a multiple of 64 bits, so in 2D only R = 4, 8, 12, 16, ... exist;
   zfpRu keeps any R, each block still at a fixed bit offset. Every cell is stored, obstacle cells
   included, as in the direction blocks. ZFP has no stochastic rounding. */
static void store_zfp(double rate, int align, int nx, int ny, double *h)
{
    float *a = malloc((size_t)nx * ny * sizeof(float));
    zfp_field *fld = zfp_field_2d(a, zfp_type_float, (size_t)nx, (size_t)ny);
    zfp_stream *zs = zfp_stream_open(NULL);
    zfp_stream_set_rate(zs, rate, zfp_type_float, 2, align ? zfp_true : zfp_false);
    size_t cap = zfp_stream_maximum_size(zs, fld);
    void *buf = malloc(cap);
    bitstream *bs = stream_open(buf, cap);
    zfp_stream_set_bit_stream(zs, bs);
    for (int q = 0; q < Q; q++) {
        for (int i = 0; i < nx * ny; i++) a[i] = (float)h[i * Q + q];
        zfp_stream_rewind(zs);
        if (!zfp_compress(zs, fld)) {
            fprintf(stderr, "zfp_compress failed\n");
            exit(1);
        }
        zfp_stream_rewind(zs);
        if (!zfp_decompress(zs, fld)) {
            fprintf(stderr, "zfp_decompress failed\n");
            exit(1);
        }
        for (int i = 0; i < nx * ny; i++) h[i * Q + q] = a[i];
    }
    stream_close(bs);
    zfp_stream_close(zs);
    zfp_field_free(fld);
    free(buf);
    free(a);
}
#endif

static void store_lattice(store_t *S, int nx, int ny, double *h)
{
    const fmt_t *F = S->F;
    int n = nx * ny;
#ifdef LBM_ZFP
    if (S->zfp_rate > 0) {
        store_zfp(S->zfp_rate, S->zfp_align, nx, ny, h);
        return;
    }
#endif
    uint32_t c[32];
    double v[32], o[32];
    if (F->kind == F_FLOAT) {
        for (int i = 0; i < n * Q; i++)
            h[i] = mxq_decode1(&S->e, mxq_encode1(&S->e, h[i], S->rnd, &S->rng, &S->st));
    } else if (F->kind == F_BFP_CELL_G || F->kind == F_BFP_CELL_H || F->kind == F_MX_CELL_G) {
        int norm = F->kind != F_BFP_CELL_H;
        for (int i = 0; i < n; i++) {
            for (int q = 0; q < Q; q++) v[q] = norm ? h[i * Q + q] / W[q] : h[i * Q + q];
            uint8_t s = mxq_encode_block(&S->e, v, Q, c, S->rnd, &S->rng, &S->st);
            mxq_decode_block(&S->e, s, c, Q, o);
            for (int q = 0; q < Q; q++) h[i * Q + q] = norm ? o[q] * W[q] : o[q];
        }
    } else {
        /* 32 consecutive cells of a row, one direction; every cell is
           stored, obstacle cells included (they hold populations too) */
        for (int y = 0; y < ny; y++)
            for (int x0 = 0; x0 < nx; x0 += 32) {
                int k = (nx - x0 < 32) ? nx - x0 : 32;
                for (int q = 0; q < Q; q++) {
                    for (int j = 0; j < k; j++) v[j] = h[(y * nx + x0 + j) * Q + q];
                    uint8_t s = mxq_encode_block(&S->e, v, k, c, S->rnd, &S->rng, &S->st);
                    mxq_decode_block(&S->e, s, c, k, o);
                    for (int j = 0; j < k; j++) h[(y * nx + x0 + j) * Q + q] = o[j];
                }
            }
    }
}

/* One step in FP32. L->f holds h (shifted), every value representable in the
   storage format; L->t is scratch. */
static void step32(const case_t *c, lat_t *L, store_t *S)
{
    int nx = L->nx, ny = L->ny;
    const float om = (float)c->omega;
    float Wf[Q];
    for (int q = 0; q < Q; q++) Wf[q] = (float)W[q];
    if (c->force != 0.0) {
        const float w1 = (float)(c->force / 9.0), w2 = (float)(c->force / 36.0);
        for (int i = 0; i < nx * ny; i++) {
            if (L->obst[i]) continue;
            double *h = &L->f[i * Q];
            float h1 = (float)h[1], h3 = (float)h[3], h5 = (float)h[5], h6 = (float)h[6], h7 = (float)h[7],
                  h8 = (float)h[8];
            if (!(Wf[3] + h3 > w1 && Wf[6] + h6 > w2 && Wf[7] + h7 > w2)) continue;
            h[1] = h1 + w1;
            h[5] = h5 + w2;
            h[8] = h8 + w2;
            h[3] = h3 - w1;
            h[6] = h6 - w2;
            h[7] = h7 - w2;
        }
    }
    for (int y = 0; y < ny; y++)
        for (int x = 0; x < nx; x++) {
            int i = y * nx + x;
            for (int q = 0; q < Q; q++) {
                int xs = (x - CX[q] + nx) % nx, ys = (y - CY[q] + ny) % ny;
                L->t[i * Q + q] = L->f[(ys * nx + xs) * Q + q];
            }
        }
    for (int i = 0; i < nx * ny; i++)
        if (L->obst[i])
            for (int q = 0; q < Q; q++) L->f[i * Q + q] = L->t[i * Q + OPP[q]];
    if (c->top_moving) {
        int y = ny - 1;
        const float cx = (float)(c->top_ux / 6.0);
        for (int x = 0; x < nx; x++) {
            int i = y * nx + x;
            if (!L->obst[i]) continue;
            if (c->top_moving == 2 && !(x >= c->lid_x0 && x < c->lid_x1)) continue;
            const double *t = &L->t[i * Q];
            L->f[i * Q + 4] = (float)t[2];
            L->f[i * Q + 7] = (float)t[5] - cx;
            L->f[i * Q + 8] = (float)t[6] + cx;
        }
    }
    for (int i = 0; i < nx * ny * Q; i++)
        if (L->dead[i]) L->f[i] = 0.0;
    for (int i = 0; i < nx * ny; i++) {
        if (L->obst[i]) continue;
        const double *t = &L->t[i * Q];
        float h[Q], dr = 0, jx = 0, jy = 0;
        for (int q = 0; q < Q; q++) {
            h[q] = (float)t[q];
            dr += h[q];
            jx += (float)CX[q] * h[q];
            jy += (float)CY[q] * h[q];
        }
        float rho = 1.0f + dr, ux = jx / rho, uy = jy / rho;
        float u2 = ux * ux + uy * uy;
        for (int q = 0; q < Q; q++) {
            float cu = (float)CX[q] * ux + (float)CY[q] * uy;
            float heq = Wf[q] * dr + Wf[q] * rho * (3.0f * cu + 4.5f * cu * cu - 1.5f * u2);
            L->f[i * Q + q] = h[q] + om * (heq - h[q]);
        }
    }
    store_lattice(S, nx, ny, L->f);
}

static void mom_shifted(const double *h, double *rho, double *ux, double *uy)
{
    double dr = 0, jx = 0, jy = 0;
    for (int q = 0; q < Q; q++) {
        dr += h[q];
        jx += CX[q] * h[q];
        jy += CY[q] * h[q];
    }
    *rho = 1.0 + dr;
    *ux = jx / *rho;
    *uy = jy / *rho;
}

static void cell_m2(const void *ctx, int i, double *f)
{
    const double *h = &((const lat_t *)ctx)->f[i * Q];
    for (int q = 0; q < Q; q++) f[q] = W[q] + h[q];
}

/* Random stream: the default state, or a different one per --seed n
   (n > 0; without it, or 0, the default stream). */
static uint64_t rng_seed(void)
{
    uint64_t z = 0x9E3779B97F4A7C15ULL;
    long n = g_seed;
    if (n <= 0) return z;
    z += (uint64_t)n * 0xBF58476D1CE4E5B9ULL; /* splitmix64 finaliser */
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static int run_m2(const case_t *c, const char *out, const char *fmt, int sr, int snaps)
{
    formats_init();
    store_t S = {0};
    for (int k = 0; k < NFMT; k++)
        if (!strcmp(FMTS[k].name, fmt)) S.F = &FMTS[k];
    if (!strncmp(fmt, "zfp", 3)) { /* zfpR: ZFP at R bits per value */
#ifdef LBM_ZFP
        S.zfp_rate = atof(fmt + 3);
        S.zfp_align = fmt[strlen(fmt) - 1] != 'u';
        for (int k = 0; k < NFMT; k++)
            if (!strcmp(FMTS[k].name, "fp32")) S.F = &FMTS[k];
        if (S.zfp_rate <= 0) S.F = NULL;
#else
        fprintf(stderr, "%s: build with make ZFP=1\n", fmt);
        return 2;
#endif
    }
    if (!S.F) {
        fprintf(stderr, "unknown format %s\n", fmt);
        return 2;
    }
    S.e = elem_of(S.F);
    S.rnd = sr ? MXQ_SR : MXQ_RNE;
    S.rng = rng_seed();
    lat_t R, L;
    init(c, &R);
    init(c, &L);
    int n = L.nx * L.ny;
    for (int i = 0; i < n * Q; i++) L.f[i] -= W[i % Q];
    store_lattice(&S, L.nx, L.ny, L.f);
    char p[1200];
    snprintf(p, sizeof p, "%s/m2.csv", out);
    FILE *fo = fopen(p, "w");
    FILE *pr = NULL, *pm = NULL;
    if (c->probe_x >= 0) {
        snprintf(p, sizeof p, "%s/probe_ref.csv", out);
        pr = fopen(p, "w");
        snprintf(p, sizeof p, "%s/probe.csv", out);
        pm = fopen(p, "w");
        fprintf(pr, "iter,ux,uy\n");
        fprintf(pm, "iter,ux,uy\n");
    }
    fprintf(fo, "iter,e_u_l2,e_u_max,e_rho_max,mass_drift,mass_drift_ref,sat,flush\n");
    double mass0 = 0, mass0r = 0;
    /* total mass of the lattice, obstacle cells included (they hold
       populations in this bounce-back scheme): conserved exactly in FP64 */
    for (int i = 0; i < n * Q; i++) {
        mass0 += L.f[i];
        mass0r += R.f[i] - W[i % Q];
    }
    int every = c->steps / snaps;
    ver_t V = {0};
    if (g_verify) ver_init(&V, c, &L, out);
    for (int it = 1; it <= c->steps; it++) {
        step(c, &R);
        step32(c, &L, &S);
        if (V.on && it % 10 == 0) ver_log_forces(&V, it, cell_f64, &R, cell_m2, &L);
        if (V.on && (it % every == 0 || it == c->steps)) {
            lat_t L1 = L; /* one more step of the scheme, on a copy */
            store_t S1 = S;
            L1.f = malloc(sizeof(double) * n * Q);
            L1.t = malloc(sizeof(double) * n * Q);
            memcpy(L1.f, L.f, sizeof(double) * n * Q);
            step32(c, &L1, &S1);
            ver_snapshot(&V, it, cell_f64, &R, cell_m2, &L, cell_m2, &L1);
            free(L1.f);
            free(L1.t);
        }
        if (pm && it % 10 == 0) {
            int i = c->probe_y * L.nx + c->probe_x;
            double r, ux, uy;
            moments(&R.f[i * Q], &r, &ux, &uy);
            fprintf(pr, "%d,%.17g,%.17g\n", it, ux, uy);
            mom_shifted(&L.f[i * Q], &r, &ux, &uy);
            fprintf(pm, "%d,%.17g,%.17g\n", it, ux, uy);
        }
        if (it % every == 0 || it == c->steps) {
            double num = 0, den = 0, dmax = 0, umax = 0, drho = 0, rho0 = 0, m = 0, mr = 0;
            int nf = 0;
            for (int i = 0; i < n; i++) {
                if (L.obst[i]) continue;
                double r0, ux0, uy0, r1, ux1, uy1;
                moments(&R.f[i * Q], &r0, &ux0, &uy0);
                mom_shifted(&L.f[i * Q], &r1, &ux1, &uy1);
                double e2 = (ux1 - ux0) * (ux1 - ux0) + (uy1 - uy0) * (uy1 - uy0);
                double u2 = ux0 * ux0 + uy0 * uy0;
                num += e2;
                den += u2;
                if (e2 > dmax) dmax = e2;
                if (u2 > umax) umax = u2;
                if (fabs(r1 - r0) > drho) drho = fabs(r1 - r0);
                rho0 += r0;
                nf++;
            }
            for (int i = 0; i < n * Q; i++) {
                m += L.f[i];
                mr += R.f[i] - W[i % Q];
            }
            rho0 /= nf;
            fprintf(fo, "%d,%.4e,%.4e,%.4e,%.4e,%.4e,%ld,%ld\n", it, den > 0 ? sqrt(num / den) : 0.0,
                    umax > 0 ? sqrt(dmax / umax) : 0.0, drho / rho0, m - mass0, mr - mass0r, S.st.n_sat,
                    S.st.n_flush);
            fflush(fo);
            if (!isfinite(num)) {
                fprintf(stderr, "diverged at %d\n", it);
                break;
            }
        }
    }
    fclose(fo);
    if (pr) {
        fclose(pr);
        fclose(pm);
    }
    if (!strncmp(c->name, "lehmann", 7)) {
        /* final ux across the channel at x = 0: FP64 and the stored format */
        snprintf(p, sizeof p, "%s/profile.csv", out);
        FILE *fp = fopen(p, "w");
        fprintf(fp, "y,ux_fp64,ux\n");
        for (int y = 0; y < L.ny; y++) {
            int i = y * L.nx;
            if (L.obst[i]) continue;
            double r, u0, u1, v;
            moments(&R.f[i * Q], &r, &u0, &v);
            mom_shifted(&L.f[i * Q], &r, &u1, &v);
            fprintf(fp, "%d,%.17g,%.17g\n", y, u0, u1);
        }
        fclose(fp);
    }
    ver_close(&V);
    printf("%s %s%s done\n", c->name, fmt, sr ? " SR" : "");
    return 0;
}

/* ------------------------------------------------------------------------
 * --m3: cell blocks in g-space (g = h/w) with an exact integer correction of
 * mass and momentum. The lattice holds G = stored g, exact dyadic doubles.
 * Fluid cells are stored as one block per cell: E8M0 scale and m-bit
 * integers k_q, G_q = k_q * s, s = 2^(X - (m - 2)). With a_q = 36 w_q
 * (16, 4, 1), 36 rho' = sum a_q G_q and 36 j = sum a_q c_q G_q, so in units
 * of s the moments of a cell are integers.
 * Correction: the targets are the moments that entered the cell (exact
 * sums of the streamed G), plus the momentum the body force adds. When they
 * are integers in units of the new s, the stored cell gets exactly these
 * moments; otherwise (a source block finer than the new one, or a
 * non-dyadic wall or force term) the target is rounded first.
 * Obstacle cells are not block-stored: their values are copies of fluid
 * values (bounce-back) plus the moving-wall term.
 * ---------------------------------------------------------------------- */
static const int A36[Q] = {16, 4, 4, 4, 4, 1, 1, 1, 1};

typedef struct {
    int m, cons;
    mxq_round_t rnd;
    uint64_t rng;
    mxq_elem_t e;
    mxq_stats_t st;
    long n_cells, n_exact, n_rounded, n_fail;
    double sum_corr;
    unsigned char *forced;
    /* --step: width per block on a common absolute step 2^-dexp */
    int wsel, dexp, wmin, wmax, wstep, dither, hw_nc, hw_f;
    long hist[33], n_shift;
    int neq; /* --neq: store f - f^eq on the step 2^-dexp */
    /* --ref: tile reference of the shift. The stored integers are n_q = k_q - sig_q(T), T the B x B tile
       of the cell; the encoder is equivariant under integer offsets, so k
       (and the run) does not change, only the widths. ref = 1: equilibrium
       of the tile in integers; 2: pseudo-random sig (neutrality test). */
    int ref, ref_B, ref_K, ref_ntx, ref_nt, nx, cur_i;
    long ref_t;
    int32_t *sig_cur, *sig_nxt; /* stored with / for the next store */
} m3_t;

static double dyadic(double x) { return ldexp(nearbyint(ldexp(x, 40)), -40); }

static inline int ref_tile(const m3_t *M, int i)
{
    return (i / M->nx / M->ref_B) * M->ref_ntx + (i % M->nx) / M->ref_B;
}

/* offset of population q of cell i in units of the step (0 without reference) */
static inline double ref_sig(const m3_t *M, const int32_t *sig, int i, int q)
{
    return M->ref ? (double)sig[9 * ref_tile(M, i) + q] : 0.0;
}

static uint32_t lowbias32(uint32_t x)
{
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return x;
}

/* sig_nxt from the stored lattice f (integers k = f 2^dexp) after store t, as
   mx_ref_update of fpga/model/lbmref.c: S0, S1, S2 the sums of 36 k, 36 c k
   over the fluid cells of the tile, D = S0 / 36 nf, J = S / 36 nf (C
   division), sig_q = D + 3 c.J + ((9 (c.J)^2 - 3 J.J) >> (E + 1)), i.e.
   (f_eq / w - 1) 2^E with 1 / rho = 1; 0 in a tile without fluid. Refreshed
   every ref_K stores, kept otherwise. */
static void ref_update(m3_t *M, const double *f, const unsigned char *obst, int n, long t)
{
    if (t % M->ref_K) {
        memcpy(M->sig_nxt, M->sig_cur, 9 * (size_t)M->ref_nt * sizeof(int32_t));
        return;
    }
    if (M->ref == 2) {
        uint32_t st = lowbias32((uint32_t)(t / M->ref_K) * 0x2545f491U ^ 0x5bd1e995U);
        for (long j = 0; j < 9L * M->ref_nt; j++)
            M->sig_nxt[j] = (int32_t)(lowbias32(st ^ (uint32_t)j) & 2047) - 1024;
        return;
    }
    static const int AI[Q] = {16, 4, 4, 4, 4, 1, 1, 1, 1};
    int64_t *S = calloc(4 * (size_t)M->ref_nt, sizeof(int64_t));
    for (int i = 0; i < n; i++) {
        if (obst[i]) continue;
        int64_t *a = &S[4 * ref_tile(M, i)];
        for (int q = 0; q < Q; q++) {
            int64_t k = (int64_t)llround(ldexp(f[i * Q + q], M->dexp));
            a[0] += AI[q] * k;
            a[1] += AI[q] * CX[q] * k;
            a[2] += AI[q] * CY[q] * k;
        }
        a[3]++;
    }
    for (int T = 0; T < M->ref_nt; T++) {
        int64_t *a = &S[4 * T], nf = a[3];
        int32_t *sg = &M->sig_nxt[9 * T];
        if (!nf) {
            for (int q = 0; q < Q; q++) sg[q] = 0;
            continue;
        }
        int64_t D = a[0] / (36 * nf), Jx = a[1] / (36 * nf), Jy = a[2] / (36 * nf);
        for (int q = 0; q < Q; q++) {
            int64_t cj = CX[q] * Jx + CY[q] * Jy;
            sg[q] = (int32_t)(D + 3 * cj + ((9 * cj * cj - 3 * (Jx * Jx + Jy * Jy)) >> (M->dexp + 1)));
        }
    }
    free(S);
}

/* sum with an exactness flag (TwoSum error term) */
static double sum_exact(const double *v, int n, int *exact)
{
    double s = 0;
    for (int i = 0; i < n; i++) {
        double t = s + v[i], bp = t - s;
        double e = (s - (t - bp)) + (v[i] - bp);
        if (e != 0) *exact = 0;
        s = t;
    }
    return s;
}

/* Neumaier sum for the diagnostics */
static double sum_acc(const double *v, long n)
{
    double s = 0, c = 0;
    for (long i = 0; i < n; i++) {
        double t = s + v[i];
        c += fabs(s) >= fabs(v[i]) ? (s - t) + v[i] : (v[i] - t) + s;
        s = t;
    }
    return s + c;
}

static double rnd_int(m3_t *M, double x)
{
    if (M->rnd == MXQ_RNE) return nearbyint(x);
    double fl = floor(x);
    return fl + (mxq_uniform(&M->rng) < x - fl ? 1.0 : 0.0);
}

/* round x to an integer of the given parity (0 or 1) */
static double rnd_parity(m3_t *M, double x, double par) { return 2.0 * rnd_int(M, (x - par) / 2.0) + par; }

static int force_ok(const double *g, double F) { return 1.0 + g[3] > F && 1.0 + g[6] > F && 1.0 + g[7] > F; }

static void apply_force(double *g, double F)
{
    g[1] += F;
    g[5] += F;
    g[8] += F;
    g[3] -= F;
    g[6] -= F;
    g[7] -= F;
}

/* Quantise the nine g of a cell into its block, with the correction.
   The block exponent is X = floor(log2 max|g|) as in mxq (clamped to E8M0);
   if the correction would push an element out of range, the cell is
   quantised again with X + 1 (one retry), then left uncorrected. */
static int quant_cell(m3_t *M, const double *g, int X, double *k, double *s)
{
    double lim = ldexp(1.0, M->m - 1) - 1;
    *s = ldexp(1.0, X - (M->m - 2));
    for (int q = 0; q < Q; q++) {
        double y = g[q] / *s;
        double r = rnd_int(M, y);
        if (r > lim) {
            r = lim;
            M->st.n_sat++;
        }
        if (r < -lim) {
            r = -lim;
            M->st.n_sat++;
        }
        if (r == 0 && g[q] != 0) M->st.n_flush++;
        k[q] = r;
    }
    return 0;
}

static int correct_cell(m3_t *M, double *k, double s, const double T[3], int exact_in, int *exact_out)
{
    double lim = ldexp(1.0, M->m - 1) - 1;
    double t[3] = {T[0] / s, T[1] / s, T[2] / s};
    int exact = exact_in && t[0] == floor(t[0]) && t[1] == floor(t[1]) && t[2] == floor(t[2]);
    if (!exact) {
        t[0] = rnd_int(M, t[0]);
        double par = fabs(fmod(t[0], 2.0));
        t[1] = rnd_parity(M, t[1], par);
        t[2] = rnd_parity(M, t[2], par);
    }
    *exact_out = exact;
    double cur[3] = {0, 0, 0};
    for (int q = 0; q < Q; q++) {
        cur[0] += A36[q] * k[q];
        cur[1] += A36[q] * CX[q] * k[q];
        cur[2] += A36[q] * CY[q] * k[q];
    }
    double d[3] = {t[0] - cur[0], t[1] - cur[1], t[2] - cur[2]};
    double kn[Q];
    for (int q = 0; q < Q; q++)
        kn[q] = k[q] + nearbyint(A36[q] * (d[0] / 324.0 + CX[q] * d[1] / 36.0 + CY[q] * d[2] / 36.0));
    double r[3] = {t[0], t[1], t[2]};
    for (int q = 0; q < Q; q++) {
        r[0] -= A36[q] * kn[q];
        r[1] -= A36[q] * CX[q] * kn[q];
        r[2] -= A36[q] * CY[q] * kn[q];
    }
    /* remainder with the diagonals (unit weights): n5 + n8 = A1,
       n5 + n6 = B1, n6 + n7 = C1; n5 chosen for the smallest change */
    double A1 = (r[0] + r[1]) / 2, B1 = (r[0] + r[2]) / 2, C1 = (r[0] - r[1]) / 2;
    double best = 1e300, bn5 = 0;
    for (int n5 = -40; n5 <= 40; n5++) {
        double n6 = B1 - n5, n7 = C1 - n6, n8 = A1 - n5;
        double cost = fabs((double)n5) + fabs(n6) + fabs(n7) + fabs(n8);
        if (cost < best) {
            best = cost;
            bn5 = n5;
        }
    }
    double n5 = bn5, n6 = B1 - n5, n7 = C1 - n6, n8 = A1 - n5;
    kn[5] += n5;
    kn[6] += n6;
    kn[7] += n7;
    kn[8] += n8;
    for (int q = 0; q < Q; q++)
        if (fabs(kn[q]) > lim) return 0;
    for (int q = 0; q < Q; q++) {
        M->sum_corr += fabs(kn[q] - k[q]);
        k[q] = kn[q];
    }
    return 1;
}

/* Constrained rounding (cons = 2): integers k near y = g / s with the
   exact moments t (A k = t), minimising the error in h, sum (a_q (k_q -
   y_q))^2 with a = 36 w. The rest and axis populations take floor or ceil
   (both only when the fraction is within 0.35 of 1/2); for each choice the
   four diagonals solve the remaining three equations with one free
   parameter, set at the minimum of their quadratic cost. */
static int constrained_round(m3_t *M, const double *y, const double t[3], double *kbest)
{
    double lim = ldexp(1.0, M->m - 1) - 1;
    double cand[5][2];
    int nc[5];
    for (int q = 0; q < 5; q++) {
        double r = nearbyint(y[q]), fr = y[q] - floor(y[q]);
        cand[q][0] = r;
        nc[q] = 1;
        if (fabs(fr - 0.5) < 0.35) {
            cand[q][1] = (r == floor(y[q])) ? r + 1 : r - 1;
            nc[q] = 2;
        }
    }
    double best = 1e300;
    int found = 0;
    int idx[5];
    for (idx[0] = 0; idx[0] < nc[0]; idx[0]++)
        for (idx[1] = 0; idx[1] < nc[1]; idx[1]++)
            for (idx[2] = 0; idx[2] < nc[2]; idx[2]++)
                for (idx[3] = 0; idx[3] < nc[3]; idx[3]++)
                    for (idx[4] = 0; idx[4] < nc[4]; idx[4]++) {
                        double k[Q], R[3] = {t[0], t[1], t[2]}, cost = 0;
                        for (int q = 0; q < 5; q++) {
                            k[q] = cand[q][idx[q]];
                            R[0] -= A36[q] * k[q];
                            R[1] -= A36[q] * CX[q] * k[q];
                            R[2] -= A36[q] * CY[q] * k[q];
                            cost += (A36[q] * (k[q] - y[q])) * (A36[q] * (k[q] - y[q]));
                        }
                        double P = (R[0] + R[1]) / 2, Qv = (R[0] + R[2]) / 2, Rr = (R[0] - R[1]) / 2;
                        if (P != floor(P) || Qv != floor(Qv)) continue; /* parity (cannot happen) */
                        double ps = nearbyint((y[5] - y[6] + y[7] - y[8] + 2 * Qv - Rr + P) / 4);
                        for (int dp = -1; dp <= 1; dp++) {
                            double p5 = ps + dp, k6 = Qv - p5, k7 = Rr - k6, k8 = P - p5;
                            double c = cost + (p5 - y[5]) * (p5 - y[5]) + (k6 - y[6]) * (k6 - y[6]) +
                                       (k7 - y[7]) * (k7 - y[7]) + (k8 - y[8]) * (k8 - y[8]);
                            if (c < best && fabs(p5) <= lim && fabs(k6) <= lim && fabs(k7) <= lim &&
                                fabs(k8) <= lim) {
                                int okr = 1;
                                for (int q = 0; q < 5; q++)
                                    if (fabs(k[q]) > lim) okr = 0;
                                if (!okr) continue;
                                best = c;
                                found = 1;
                                for (int q = 0; q < 5; q++) kbest[q] = k[q];
                                kbest[5] = p5;
                                kbest[6] = k6;
                                kbest[7] = k7;
                                kbest[8] = k8;
                            }
                        }
                    }
    return found;
}

/* Hardware form of the constrained rounding (--hw). y is first cut to F
   fractional bits (round half up). The rest and axis populations take their
   nearest integer (half up); of those whose fraction is within 0.35 of 1/2,
   the nc closest to 1/2 may also take the other neighbour (2^nc
   combinations). For each combination the diagonals are k5 = p,
   k6 = Qv - p, k7 = Rr - Qv + p, k8 = P - p: their cost sum (p - b_i)^2 is
   a parabola in p, minimised by p = round_half_up(mean b_i). The combination
   with the smallest total cost wins (first one on ties). Any combination
   meets the three moments exactly, so nc = 0 still conserves. */
static double rhu(double x) { return floor(x + 0.5); }

static int constrained_round_hw(m3_t *M, const double *yin, const double t[3], double *kbest)
{
    double lim = ldexp(1.0, M->m - 1) - 1, sc = ldexp(1.0, M->hw_f);
    double y[Q], r[5], alt[5], d[5];
    for (int q = 0; q < Q; q++) y[q] = rhu(yin[q] * sc) / sc;
    int el[5], ne = 0;
    for (int q = 0; q < 5; q++) {
        r[q] = rhu(y[q]);
        double fr = y[q] - floor(y[q]);
        alt[q] = (r[q] == floor(y[q])) ? r[q] + 1 : r[q] - 1;
        d[q] = fabs(fr - 0.5);
        if (d[q] < rhu(0.35 * sc) / sc) el[ne++] = q;
    }
    for (int a = 1; a < ne; a++) /* sort the eligible by d (stable) */
        for (int b = a; b > 0 && d[el[b]] < d[el[b - 1]]; b--) {
            int x = el[b];
            el[b] = el[b - 1];
            el[b - 1] = x;
        }
    int nc = ne < M->hw_nc ? ne : M->hw_nc;
    double best = 1e300;
    int found = 0;
    for (int mask = 0; mask < (1 << nc); mask++) {
        double k[Q], R[3] = {t[0], t[1], t[2]}, cost = 0;
        for (int q = 0; q < 5; q++) k[q] = r[q];
        for (int j = 0; j < nc; j++)
            if (mask >> j & 1) k[el[j]] = alt[el[j]];
        for (int q = 0; q < 5; q++) {
            R[0] -= A36[q] * k[q];
            R[1] -= A36[q] * CX[q] * k[q];
            R[2] -= A36[q] * CY[q] * k[q];
            cost += (A36[q] * (k[q] - y[q])) * (A36[q] * (k[q] - y[q]));
        }
        double P = (R[0] + R[1]) / 2, Qv = (R[0] + R[2]) / 2, Rr = (R[0] - R[1]) / 2;
        double bb[4] = {y[5], Qv - y[6], y[7] - Rr + Qv, P - y[8]};
        double p = rhu((bb[0] + bb[1] + bb[2] + bb[3]) / 4);
        for (int i = 0; i < 4; i++) cost += (p - bb[i]) * (p - bb[i]);
        k[5] = p;
        k[6] = Qv - p;
        k[7] = Rr - Qv + p;
        k[8] = P - p;
        int ok = 1;
        for (int q = 0; q < Q; q++)
            if (fabs(k[q]) > lim) ok = 0;
        if (ok && cost < best) {
            best = cost;
            found = 1;
            for (int q = 0; q < Q; q++) kbest[q] = k[q];
        }
    }
    return found;
}

static double rnd_sr(m3_t *M, double x)
{
    double fl = floor(x);
    return fl + (mxq_uniform(&M->rng) < x - fl ? 1.0 : 0.0);
}

static int store_cons2(m3_t *M, const double *g, int X, const double T[3], int exact_in, double *k, double *s,
                       int *exact_out)
{
    *s = ldexp(1.0, X - (M->m - 2));
    double y[Q], t[3] = {T[0] / *s, T[1] / *s, T[2] / *s};
    for (int q = 0; q < Q; q++) y[q] = g[q] / *s;
    if (M->hw_f) { /* the bit-exact hardware encoder (hw/hw_ref.c) */
        int exact = exact_in && t[0] == floor(t[0]) && t[1] == floor(t[1]) && t[2] == floor(t[2]);
        if (!exact) {
            t[0] = rnd_sr(M, t[0]);
            double par = fabs(fmod(t[0], 2.0));
            t[1] = 2.0 * rnd_sr(M, (t[1] - par) / 2.0) + par;
            t[2] = 2.0 * rnd_sr(M, (t[2] - par) / 2.0) + par;
        }
        *exact_out = exact;
        float gf[Q];
        uint32_t r[Q];
        int32_t ti[3] = {(int32_t)t[0], (int32_t)t[1], (int32_t)t[2]}, ki[Q];
        for (int q = 0; q < Q; q++) {
            gf[q] = (float)g[q];
            r[q] = M->dither ? (uint32_t)(mxq_uniform(&M->rng) * ldexp(1.0, M->hw_f)) : 1u << (M->hw_f - 1);
        }
        static FILE *dump = NULL;
        static long ndump = -1;
        if (ndump < 0) { /* --dump-vectors PATH:N: inputs of the first N calls */
            ndump = 0;
            if (g_dump_path) {
                if (!(dump = fopen(g_dump_path, "w"))) {
                    perror(g_dump_path);
                    exit(1);
                }
                ndump = g_dump_n;
            }
        }
        if (dump && ndump > 0) {
            int Ec = -(X - (M->m - 2));
            fprintf(dump, "%d %d %d", Ec, M->hw_f, M->hw_nc);
            for (int q = 0; q < Q; q++) {
                uint32_t u;
                memcpy(&u, &gf[q], 4);
                fprintf(dump, " %08x", u);
            }
            fprintf(dump, " %d %d %d", ti[0], ti[1], ti[2]);
            for (int q = 0; q < Q; q++) fprintf(dump, " %u", r[q]);
            fprintf(dump, "\n");
            if (--ndump == 0) {
                fclose(dump);
                dump = NULL;
            }
        }
        const int32_t *sg = M->ref ? &M->sig_nxt[9 * ref_tile(M, M->cur_i)] : NULL;
        if (!hw_enc_round_off(gf, -(X - (M->m - 2)), M->hw_f, M->hw_nc, ti, r, sg, ki)) return 0;
        for (int q = 0; q < Q; q++) { /* k = residual + sig, in integers */
            k[q] = sg ? (double)((int64_t)ki[q] + sg[q]) : ki[q];
            M->sum_corr += fabs(k[q] - nearbyint(y[q]));
        }
        return 1;
    }
    if (M->dither) /* dithered constrained rounding: unbiased like SR */
        for (int q = 0; q < Q; q++) y[q] += mxq_uniform(&M->rng) - 0.5;
    int exact = exact_in && t[0] == floor(t[0]) && t[1] == floor(t[1]) && t[2] == floor(t[2]);
    if (!exact) { /* targets off the grid: unbiased (stochastic) rounding */
        t[0] = rnd_sr(M, t[0]);
        double par = fabs(fmod(t[0], 2.0));
        t[1] = 2.0 * rnd_sr(M, (t[1] - par) / 2.0) + par;
        t[2] = 2.0 * rnd_sr(M, (t[2] - par) / 2.0) + par;
    }
    *exact_out = exact;
    if (!(M->hw_f ? constrained_round_hw(M, y, t, k) : constrained_round(M, y, t, k))) return 0;
    for (int q = 0; q < Q; q++) M->sum_corr += fabs(k[q] - nearbyint(y[q]));
    return 1;
}

/* --neq: f - f^eq on its own scale. The cell keeps its moments t = T / s
   (integers on the common step s = 2^-dexp, exact as in cons2) and the
   non-equilibrium part: g = s (ke + kn), where ke is g^eq(rho, u) of the
   moments rounded to the step (a fixed function of t, so a decoder that
   reads t rebuilds it bit for bit) and kn the constrained rounding of
   g / s - ke with the remaining moments t - A ke. Mass and momentum stay
   exact; only kn and t are stored (kn6..kn8 follow from the moments). */
static void geq_grid(const double t[3], double s, double *ke)
{
    double dr = t[0] * s / 36.0, rho = 1.0 + dr, ux = t[1] * s / 36.0 / rho, uy = t[2] * s / 36.0 / rho;
    double u2 = ux * ux + uy * uy;
    for (int q = 0; q < Q; q++) {
        double cu = CX[q] * ux + CY[q] * uy;
        ke[q] = nearbyint((dr + rho * (3.0 * cu + 4.5 * cu * cu - 1.5 * u2)) / s);
    }
}

static int width_int(double a, int wmin)
{
    int w = wmin;
    while (a > ldexp(1.0, w - 1) - 1) w++;
    return w;
}

static void store_cell_neq(m3_t *M, double *g, const double T[3], int exact_in)
{
    double s = ldexp(1.0, -M->dexp), t[3] = {T[0] / s, T[1] / s, T[2] / s};
    int exact = exact_in && t[0] == floor(t[0]) && t[1] == floor(t[1]) && t[2] == floor(t[2]);
    if (!exact) { /* targets off the grid (force, moving wall): SR as cons2 */
        t[0] = rnd_sr(M, t[0]);
        double par = fabs(fmod(t[0], 2.0));
        t[1] = 2.0 * rnd_sr(M, (t[1] - par) / 2.0) + par;
        t[2] = 2.0 * rnd_sr(M, (t[2] - par) / 2.0) + par;
    }
    double ke[Q], tn[3] = {t[0], t[1], t[2]}, y[Q], k[Q], amax = 0;
    geq_grid(t, s, ke);
    for (int q = 0; q < Q; q++) {
        tn[0] -= A36[q] * ke[q];
        tn[1] -= A36[q] * CX[q] * ke[q];
        tn[2] -= A36[q] * CY[q] * ke[q];
        y[q] = g[q] / s - ke[q];
        if (M->dither) y[q] += mxq_uniform(&M->rng) - 0.5;
        if (fabs(y[q]) > amax) amax = fabs(y[q]);
    }
    int w = width_int(nearbyint(amax), 1);
    for (;; w++) {
        if (w > 32) {
            fprintf(stderr, "neq: no rounding up to 32 bits\n");
            exit(1);
        }
        M->m = w;
        if (M->hw_f ? constrained_round_hw(M, y, tn, k) : constrained_round(M, y, tn, k)) break;
    }
    M->n_cells++;
    if (exact)
        M->n_exact++;
    else
        M->n_rounded++;
    M->hist[w]++;
    for (int q = 0; q < Q; q++) {
        M->sum_corr += fabs(k[q] - nearbyint(y[q]));
        g[q] = (ke[q] + k[q]) * s;
    }
}

static void store_cell_m3(m3_t *M, double *g, int have_target, double T[3], int exact_in)
{
    if (M->neq && have_target) {
        store_cell_neq(M, g, T, exact_in);
        return;
    }
    double amax = 0, k[Q], s;
    for (int q = 0; q < Q; q++)
        if (fabs(g[q]) > amax) amax = fabs(g[q]);
    if (amax == 0.0) {
        for (int q = 0; q < Q; q++) g[q] = 0.0;
        if (have_target) {
            M->n_cells++;
            M->n_exact++;
        }
        return;
    }
    int ex;
    frexp(amax, &ex);
    int X = ex - 1;
    if (X < -127) X = -127;
    if (X > 127) X = 127;
    if (have_target) M->n_cells++;
    if (M->wsel) {
        /* smallest width of the set that holds max|g| on the step 2^-dexp;
           wider on failure; past wmax the step doubles (escape code) */
        double ak = ldexp(amax, M->dexp);
        int w = M->wmin, sh = 0;
        while (w < M->wmax && ak > ldexp(1.0, w - 1) - 1) w += M->wstep;
        while (ak > ldexp(1.0, M->wmax - 1) - 1) {
            ak /= 2;
            sh++;
        }
        for (;;) {
            M->m = w;
            int Xw = -M->dexp + sh + w - 2, ok = 1, exact = 0;
            if (M->cons == 2 && have_target)
                ok = store_cons2(M, g, Xw, T, exact_in, k, &s, &exact);
            else
                quant_cell(M, g, Xw, k, &s);
            if (ok) {
                if (have_target) {
                    if (M->cons == 2) {
                        if (exact)
                            M->n_exact++;
                        else
                            M->n_rounded++;
                    }
                    if (M->ref) { /* width of the stored residual */
                        double ar = 0;
                        for (int q = 0; q < Q; q++) {
                            double v = fabs(k[q] - ref_sig(M, M->sig_nxt, M->cur_i, q));
                            if (v > ar) ar = v;
                        }
                        w = M->wmin;
                        while (w < M->wmax && ar > ldexp(1.0, w - 1) - 1) w += M->wstep;
                    }
                    M->hist[w]++;
                    if (sh) M->n_shift++;
                }
                break;
            }
            if (w + M->wstep <= M->wmax)
                w += M->wstep;
            else
                sh++;
        }
        for (int q = 0; q < Q; q++) g[q] = k[q] * s;
        return;
    }
    if (M->cons == 2 && have_target) {
        int exact;
        if (!store_cons2(M, g, X, T, exact_in, k, &s, &exact)) {
            if (X >= 127 || !store_cons2(M, g, X + 1, T, exact_in, k, &s, &exact)) {
                quant_cell(M, g, X, k, &s);
                M->n_fail++;
                exact = 0;
            }
        }
        if (exact)
            M->n_exact++;
        else
            M->n_rounded++;
        for (int q = 0; q < Q; q++) g[q] = k[q] * s;
        return;
    }
    quant_cell(M, g, X, k, &s);
    if (M->cons && have_target) {
        int exact;
        if (!correct_cell(M, k, s, T, exact_in, &exact) && X < 127) {
            quant_cell(M, g, X + 1, k, &s); /* retry with a coarser scale */
            if (!correct_cell(M, k, s, T, exact_in, &exact)) {
                M->n_fail++;
                exact = 0;
            }
        }
        if (exact)
            M->n_exact++;
        else
            M->n_rounded++;
    }
    for (int q = 0; q < Q; q++) g[q] = k[q] * s;
}

static void step_m3(const case_t *c, lat_t *L, m3_t *M)
{
    int nx = L->nx, ny = L->ny;
    const float om = (float)c->omega;
    const double Fd = dyadic(c->force), Dw = dyadic(6.0 * c->top_ux);
    float Wf[Q];
    for (int q = 0; q < Q; q++) Wf[q] = (float)W[q];
    for (int y = 0; y < ny; y++)
        for (int x = 0; x < nx; x++) {
            int i = y * nx + x;
            for (int q = 0; q < Q; q++) {
                int xs = (x - CX[q] + nx) % nx, ys = (y - CY[q] + ny) % ny;
                L->t[i * Q + q] = L->f[(ys * nx + xs) * Q + q];
            }
        }
    for (int i = 0; i < nx * ny; i++)
        if (L->obst[i])
            for (int q = 0; q < Q; q++) L->f[i * Q + q] = L->t[i * Q + OPP[q]];
    if (c->top_moving) { /* g7 = g5 - 36 cx, g8 = g6 + 36 cx (w5 = w7) */
        int y = ny - 1;
        for (int x = 0; x < nx; x++) {
            int i = y * nx + x;
            if (!L->obst[i]) continue;
            if (c->top_moving == 2 && !(x >= c->lid_x0 && x < c->lid_x1)) continue;
            const double *t = &L->t[i * Q];
            L->f[i * Q + 4] = t[2];
            L->f[i * Q + 7] = t[5] - Dw;
            L->f[i * Q + 8] = t[6] + Dw;
        }
    }
    for (int i = 0; i < nx * ny * Q; i++)
        if (L->dead[i]) L->f[i] = 0.0;
    for (int i = 0; i < nx * ny; i++) {
        if (L->obst[i]) continue;
        const double *G = &L->t[i * Q];
        double aG[Q], aGx[Q], aGy[Q];
        for (int q = 0; q < Q; q++) {
            aG[q] = A36[q] * G[q];
            aGx[q] = CX[q] * aG[q];
            aGy[q] = CY[q] * aG[q];
        }
        int exact = 1;
        double T[3] = {sum_exact(aG, Q, &exact), sum_exact(aGx, Q, &exact), sum_exact(aGy, Q, &exact)};
        float h[Q], dr = 0, jx = 0, jy = 0;
        for (int q = 0; q < Q; q++) {
            h[q] = (float)(W[q] * G[q]);
            dr += h[q];
            jx += (float)CX[q] * h[q];
            jy += (float)CY[q] * h[q];
        }
        float rho = 1.0f + dr, ux = jx / rho, uy = jy / rho, u2 = ux * ux + uy * uy;
        double g[Q];
        for (int q = 0; q < Q; q++) {
            float cu = (float)CX[q] * ux + (float)CY[q] * uy;
            float heq = Wf[q] * dr + Wf[q] * rho * (3.0f * cu + 4.5f * cu * cu - 1.5f * u2);
            g[q] = (double)(h[q] + om * (heq - h[q])) / W[q];
        }
        M->forced[i] = 0;
        if (Fd != 0.0 && force_ok(g, Fd)) { /* the force of the next step */
            apply_force(g, Fd);
            T[1] += 12.0 * Fd;
            M->forced[i] = 1;
        }
        M->cur_i = i;
        store_cell_m3(M, g, 1, T, exact);
        for (int q = 0; q < Q; q++) L->f[i * Q + q] = g[q];
    }
    if (M->ref) { /* sig_cur: what L->f was stored with */
        int32_t *ts = M->sig_cur;
        M->sig_cur = M->sig_nxt;
        M->sig_nxt = ts;
        ref_update(M, L->f, L->obst, nx * ny, ++M->ref_t);
    }
}

/* moments of a cell from G, without the force already applied for the next
   step (so that they compare with the reference after its collision) */
static void mom_g(const double *G, int forced, double Fd, double *rho, double *ux, double *uy)
{
    double h[Q];
    for (int q = 0; q < Q; q++) h[q] = W[q] * G[q];
    mom_shifted(h, rho, ux, uy);
    if (forced) *ux -= (Fd / 3.0) / *rho;
}

/* Accounting of the stored lattice (--step) (fluid cells; obstacle cells are
   bounce-back copies that a fused kernel derives instead of storing).
   A cell costs 9 w + M4_TAG bits; w is the width a packer would pick from
   the stored values. Cells are packed in 8x8 tiles, each tile read in
   whole 512-bit bursts (64-byte DRAM bursts) and found through a 32-bit
   offset. Storage allocates each tile at its largest size seen so far. */
#define M4_TAG 4
#define M4_TILE 8
#define M4_BURST 512.0
typedef struct {
    double bits, burst, store;
} m4acc_t;

static int width_of(const m3_t *M, const double *G, int i, int *sh)
{
    double ak = 0;
    for (int q = 0; q < Q; q++) {
        double v = fabs(ldexp(G[q], M->dexp) - ref_sig(M, M->sig_cur, i, q));
        if (v > ak) ak = v;
    }
    int w = M->wmin;
    *sh = 0;
    while (w < M->wmax && ak > ldexp(1.0, w - 1) - 1) w += M->wstep;
    while (ak > ldexp(1.0, M->wmax - 1) - 1) {
        ak /= 2;
        (*sh)++;
    }
    return w;
}

/* --neq: bits of a stored cell in the f - f^eq form: the three moments
   with one 5-bit width tag and kn0..kn5 with a 4-bit one (kn6..kn8 follow
   from the moments). *wn, *wm: the two widths. */
static double neq_cell_bits(const m3_t *M, const double *G, int *wn, int *wm)
{
    double s = ldexp(1.0, -M->dexp), t[3] = {0, 0, 0}, ke[Q], an = 0, am = 0;
    for (int q = 0; q < Q; q++) {
        double k = G[q] / s;
        t[0] += A36[q] * k;
        t[1] += A36[q] * CX[q] * k;
        t[2] += A36[q] * CY[q] * k;
    }
    geq_grid(t, s, ke);
    for (int q = 0; q < 6; q++)
        if (fabs(G[q] / s - ke[q]) > an) an = fabs(G[q] / s - ke[q]);
    for (int d = 0; d < 3; d++)
        if (fabs(t[d]) > am) am = fabs(t[d]);
    *wn = width_int(an, 1);
    *wm = width_int(am, 1);
    return 6.0 * *wn + 3.0 * *wm + M4_TAG + 5;
}

static m4acc_t m4_account(const m3_t *M, const lat_t *L, double *tile_max)
{
    int nx = L->nx, ny = L->ny, tx = (nx + M4_TILE - 1) / M4_TILE, ty = (ny + M4_TILE - 1) / M4_TILE;
    double tot = 0, bur = 0, sto = 0;
    long nf = 0;
    for (int by = 0; by < ty; by++)
        for (int bx = 0; bx < tx; bx++) {
            double tb = 0;
            for (int y = by * M4_TILE; y < ny && y < (by + 1) * M4_TILE; y++)
                for (int x = bx * M4_TILE; x < nx && x < (bx + 1) * M4_TILE; x++) {
                    int i = y * nx + x, sh;
                    if (L->obst[i]) continue;
                    if (M->neq) {
                        int wn, wm;
                        tb += neq_cell_bits(M, &L->f[i * Q], &wn, &wm);
                    } else
                        tb += 9.0 * width_of(M, &L->f[i * Q], i, &sh) + M4_TAG;
                    nf++;
                }
            if (tb == 0) continue;
            double b = ceil((tb + 32) / M4_BURST) * M4_BURST;
            tot += tb;
            bur += b;
            int t = by * tx + bx;
            if (b > tile_max[t]) tile_max[t] = b;
            sto += tile_max[t];
        }
    m4acc_t a = {tot / (9.0 * nf), bur / (9.0 * nf), sto / (9.0 * nf)};
    return a;
}

/* Size of the group that shares the width tag (m6_groups.csv). The stored values (and so
   the accuracy) do not depend on it; only the cost does. A group of gx x gy
   cells inside the 8x8 tile takes the widest of its fluid cells; "typed"
   groups carry three tags (rest, axis, diagonal populations), each with its
   own width. Same tile, burst and allocation model as m4_account. */
#define M6_NV 11
/* gx = gy = 0: adaptive. qt: quadtree per tile (1 flag bit per node above a
   single cell: leaf or split; the cheapest partition, found bottom up);
   qtt: the same with three tags per leaf; mode: 2 bits per tile choose the
   cheapest of the uniform groupings 1x1, 2x2, 4x4, 8x8. */
static const struct {
    const char *name;
    int gx, gy, typed, adapt;
} M6V[M6_NV] = {{"1x1", 1, 1, 0, 0}, {"1x1t", 1, 1, 1, 0}, {"2x2", 2, 2, 0, 0}, {"2x2t", 2, 2, 1, 0},
                {"4x4", 4, 4, 0, 0}, {"8x1", 8, 1, 0, 0},  {"1x8", 1, 8, 0, 0}, {"8x8", 8, 8, 0, 0},
                {"qt", 0, 0, 0, 1},  {"qtt", 0, 0, 1, 1},  {"mode", 0, 0, 0, 2}};
static const int M6_QLO[3] = {0, 1, 5}, M6_QHI[3] = {1, 5, 9};

static int width_sub(const m3_t *M, const double *G, int i, int qlo, int qhi)
{
    double ak = 0;
    for (int q = qlo; q < qhi; q++) {
        double v = fabs(ldexp(G[q], M->dexp) - ref_sig(M, M->sig_cur, i, q));
        if (v > ak) ak = v;
    }
    int w = M->wmin;
    while (w < M->wmax && ak > ldexp(1.0, w - 1) - 1) w += M->wstep;
    return w;
}

/* bits of one group of gx x gy cells at (x0, y0) sharing its tag(s); 0 if no fluid */
static double group_bits(const m3_t *M, const lat_t *L, int x0, int y0, int gx, int gy, int typed)
{
    int nx = L->nx, ny = L->ny, nt = typed ? 3 : 1, wg[3] = {0, 0, 0}, nfl = 0;
    for (int y = y0; y < y0 + gy && y < ny; y++)
        for (int x = x0; x < x0 + gx && x < nx; x++) {
            int i = y * nx + x;
            if (L->obst[i]) continue;
            nfl++;
            for (int t = 0; t < nt; t++) {
                int w = typed ? width_sub(M, &L->f[i * Q], i, M6_QLO[t], M6_QHI[t])
                              : width_sub(M, &L->f[i * Q], i, 0, Q);
                if (w > wg[t]) wg[t] = w;
            }
        }
    if (!nfl) return 0;
    double per = typed ? 1.0 * wg[0] + 4.0 * wg[1] + 4.0 * wg[2] : 9.0 * wg[0];
    return per * nfl + M4_TAG * nt;
}

static double qt_bits(const m3_t *M, const lat_t *L, int x0, int y0, int sz, int typed)
{
    double leaf = group_bits(M, L, x0, y0, sz, sz, typed);
    if (sz == 1) return leaf;
    int h = sz / 2;
    double split = qt_bits(M, L, x0, y0, h, typed) + qt_bits(M, L, x0 + h, y0, h, typed) +
                   qt_bits(M, L, x0, y0 + h, h, typed) + qt_bits(M, L, x0 + h, y0 + h, h, typed);
    return 1 + (leaf < split ? leaf : split);
}

static m4acc_t m6_account(const m3_t *M, const lat_t *L, int v, double *tile_max)
{
    int nx = L->nx, ny = L->ny, tx = (nx + M4_TILE - 1) / M4_TILE, ty = (ny + M4_TILE - 1) / M4_TILE;
    int gx = M6V[v].gx, gy = M6V[v].gy, typed = M6V[v].typed, adapt = M6V[v].adapt;
    double tot = 0, bur = 0, sto = 0;
    long nf = 0;
    for (int by = 0; by < ty; by++)
        for (int bx = 0; bx < tx; bx++) {
            int X = bx * M4_TILE, Y = by * M4_TILE, nfl = 0;
            for (int y = Y; y < ny && y < Y + M4_TILE; y++)
                for (int x = X; x < nx && x < X + M4_TILE; x++) nfl += !L->obst[y * nx + x];
            if (!nfl) continue;
            double tb = 0;
            if (adapt == 1)
                tb = qt_bits(M, L, X, Y, M4_TILE, typed);
            else if (adapt == 2) {
                tb = -1;
                for (int g = 1; g <= M4_TILE; g *= 2) {
                    double b = 2;
                    for (int y0 = Y; y0 < ny && y0 < Y + M4_TILE; y0 += g)
                        for (int x0 = X; x0 < nx && x0 < X + M4_TILE; x0 += g)
                            b += group_bits(M, L, x0, y0, g, g, 0);
                    if (tb < 0 || b < tb) tb = b;
                }
            } else
                for (int y0 = Y; y0 < ny && y0 < Y + M4_TILE; y0 += gy)
                    for (int x0 = X; x0 < nx && x0 < X + M4_TILE; x0 += gx)
                        tb += group_bits(M, L, x0, y0, gx, gy, typed);
            nf += nfl;
            double b = ceil((tb + 32) / M4_BURST) * M4_BURST;
            tot += tb;
            bur += b;
            int t = by * tx + bx;
            if (b > tile_max[t]) tile_max[t] = b;
            sto += tile_max[t];
        }
    m4acc_t a = {tot / (9.0 * nf), bur / (9.0 * nf), sto / (9.0 * nf)};
    return a;
}

typedef struct {
    const lat_t *L;
    const unsigned char *forced;
    double Fd;
} m3cell_t;

/* f of a cell of the --m3 lattice, without the force of the next step */
static void cell_m3(const void *ctx, int i, double *f)
{
    const m3cell_t *k = ctx;
    double g[Q];
    memcpy(g, &k->L->f[i * Q], sizeof g);
    if (k->forced[i]) apply_force(g, -k->Fd);
    for (int q = 0; q < Q; q++) f[q] = W[q] * (1.0 + g[q]);
}

static int run_m3(const case_t *c, const char *out, int m, int sr, int cons, int snaps, const m3_t *wcfg)
{
    m3_t M = {0};
    M.dither = wcfg ? wcfg->dither : 0;
    if (wcfg) {
        M.hw_nc = wcfg->hw_nc;
        M.hw_f = wcfg->hw_f;
    }
    if (wcfg) M.neq = wcfg->neq;
    if (wcfg && wcfg->wsel) {
        M.wsel = 1;
        M.dexp = wcfg->dexp;
        M.wmin = wcfg->wmin;
        M.wmax = wcfg->wmax;
        M.wstep = wcfg->wstep;
    }
    M.m = m;
    M.cons = cons;
    M.rnd = sr ? MXQ_SR : MXQ_RNE;
    M.rng = rng_seed();
    M.e = mxq_int(m);
    lat_t R, L;
    init(c, &R);
    init(c, &L);
    int n = L.nx * L.ny;
    M.forced = calloc(n, 1);
    const double Fd = dyadic(c->force);
    /* initial state in g-space; the force of step 1 applied (the reference
       applies it at the start of step 1) */
    for (int i = 0; i < n; i++) {
        double *g = &L.f[i * Q];
        for (int q = 0; q < Q; q++) g[q] = (g[q] - W[q]) / W[q];
        if (L.obst[i]) continue;
        if (Fd != 0.0 && force_ok(g, Fd)) {
            apply_force(g, Fd);
            M.forced[i] = 1;
        }
        store_cell_m3(&M, g, 0, NULL, 0);
    }
    M.n_cells = 0;
    /* --ref eq | rand (1 | 2), --ref-tile B, --ref-every K */
    M.ref = g_ref;
    if (M.ref) {
        if (!M.wsel || !M.hw_f || cons != 2 || M.neq || g_verify) {
            fprintf(stderr, "--ref needs --m3 cons2 --step --hw, without --neq and --verify\n");
            return 2;
        }
        M.ref_B = g_ref_tile;
        M.ref_K = g_ref_every;
        M.nx = L.nx;
        M.ref_ntx = (L.nx + M.ref_B - 1) / M.ref_B;
        M.ref_nt = M.ref_ntx * ((L.ny + M.ref_B - 1) / M.ref_B);
        M.sig_cur = calloc(9 * (size_t)M.ref_nt, sizeof(int32_t));
        M.sig_nxt = calloc(9 * (size_t)M.ref_nt, sizeof(int32_t));
        ref_update(&M, L.f, L.obst, n, 0);
    }
    char p[1200];
    snprintf(p, sizeof p, "%s/m3.csv", out);
    FILE *fo = fopen(p, "w");
    FILE *pr = NULL, *pm = NULL;
    if (c->probe_x >= 0) {
        snprintf(p, sizeof p, "%s/probe_ref.csv", out);
        pr = fopen(p, "w");
        snprintf(p, sizeof p, "%s/probe.csv", out);
        pm = fopen(p, "w");
        fprintf(pr, "iter,ux,uy\n");
        fprintf(pm, "iter,ux,uy\n");
    }
    fprintf(fo,
            "iter,e_u_l2,e_u_max,e_rho_max,mass_drift,mass_drift_ref,jx_drift,jy_drift,"
            "jx_drift_ref,jy_drift_ref,frac_exact,frac_rounded,n_fail,sat,mean_corr%s\n",
            M.wsel ? ",mean_w,bits_pop,burst_pop,store_pop,frac_shift" : "");
    double *tile_max = calloc((L.nx / M4_TILE + 1) * (L.ny / M4_TILE + 1), sizeof(double));
    double *tile_m6 = calloc((size_t)M6_NV * (L.nx / M4_TILE + 1) * (L.ny / M4_TILE + 1), sizeof(double));
    FILE *fg = NULL;
    if (M.wsel) {
        snprintf(p, sizeof p, "%s/m6_groups.csv", out);
        fg = fopen(p, "w");
        fprintf(fg, "iter,group,bits_pop,burst_pop,store_pop\n");
    }
    FILE *fh = NULL;
    if (M.wsel && M.hw_f) {
        snprintf(p, sizeof p, "%s/state_hash.csv", out);
        fh = fopen(p, "w");
        fprintf(fh, "iter,hash\n");
    }
    double *buf = malloc(sizeof(double) * n * Q);
    double tot0[3], tot0r[3];
    for (int k = 0; k < 2; k++) { /* totals: 36 * (mass, jx, jy) deviations */
        for (int d = 0; d < 3; d++) {
            for (int i = 0; i < n * Q; i++) {
                int q = i % Q;
                double G = k ? (R.f[i] - W[q]) / W[q] : L.f[i];
                buf[i] = A36[q] * G * (d == 0 ? 1 : d == 1 ? CX[q] : CY[q]);
            }
            (k ? tot0r : tot0)[d] = sum_acc(buf, (long)n * Q);
        }
    }
    int every = c->steps / snaps;
    ver_t V = {0};
    if (g_verify) ver_init(&V, c, &L, out);
    m3cell_t cm = {&L, M.forced, Fd};
    for (int it = 1; it <= c->steps; it++) {
        step(c, &R);
        step_m3(c, &L, &M);
        if (V.on && it % 10 == 0) ver_log_forces(&V, it, cell_f64, &R, cell_m3, &cm);
        if (V.on && (it % every == 0 || it == c->steps)) {
            lat_t L1 = L; /* one more step of the scheme, on a copy */
            m3_t M1 = M;
            L1.f = malloc(sizeof(double) * n * Q);
            L1.t = malloc(sizeof(double) * n * Q);
            M1.forced = calloc(n, 1);
            memcpy(L1.f, L.f, sizeof(double) * n * Q);
            step_m3(c, &L1, &M1);
            m3cell_t c1 = {&L1, M1.forced, Fd};
            ver_snapshot(&V, it, cell_f64, &R, cell_m3, &cm, cell_m3, &c1);
            free(L1.f);
            free(L1.t);
            free(M1.forced);
        }
        if (pm && it % 10 == 0) {
            int i = c->probe_y * L.nx + c->probe_x;
            double r, ux, uy;
            moments(&R.f[i * Q], &r, &ux, &uy);
            fprintf(pr, "%d,%.17g,%.17g\n", it, ux, uy);
            mom_g(&L.f[i * Q], M.forced[i], Fd, &r, &ux, &uy);
            fprintf(pm, "%d,%.17g,%.17g\n", it, ux, uy);
        }
        if (it % every == 0 || it == c->steps) {
            double num = 0, den = 0, dmax = 0, umax = 0, drho = 0, rho0 = 0;
            int nf = 0;
            for (int i = 0; i < n; i++) {
                if (L.obst[i]) continue;
                double r0, ux0, uy0, r1, ux1, uy1;
                moments(&R.f[i * Q], &r0, &ux0, &uy0);
                mom_g(&L.f[i * Q], M.forced[i], Fd, &r1, &ux1, &uy1);
                double e2 = (ux1 - ux0) * (ux1 - ux0) + (uy1 - uy0) * (uy1 - uy0);
                double u2 = ux0 * ux0 + uy0 * uy0;
                num += e2;
                den += u2;
                if (e2 > dmax) dmax = e2;
                if (u2 > umax) umax = u2;
                if (fabs(r1 - r0) > drho) drho = fabs(r1 - r0);
                rho0 += r0;
                nf++;
            }
            rho0 /= nf;
            double tot[3], totr[3];
            for (int k = 0; k < 2; k++)
                for (int d = 0; d < 3; d++) {
                    for (int i = 0; i < n * Q; i++) {
                        int q = i % Q;
                        double G = k ? (R.f[i] - W[q]) / W[q] : L.f[i];
                        buf[i] = A36[q] * G * (d == 0 ? 1 : d == 1 ? CX[q] : CY[q]);
                    }
                    (k ? totr : tot)[d] = sum_acc(buf, (long)n * Q);
                }
            double nc = M.n_cells ? (double)M.n_cells : 1.0;
            fprintf(fo, "%d,%.4e,%.4e,%.4e,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e,%.6f,%.6f,%ld,%ld,%.4f", it,
                    den > 0 ? sqrt(num / den) : 0.0, umax > 0 ? sqrt(dmax / umax) : 0.0, drho / rho0,
                    (tot[0] - tot0[0]) / 36, (totr[0] - tot0r[0]) / 36, (tot[1] - tot0[1]) / 36,
                    (tot[2] - tot0[2]) / 36, (totr[1] - tot0r[1]) / 36, (totr[2] - tot0r[2]) / 36,
                    M.n_exact / nc, M.n_rounded / nc, M.n_fail, M.st.n_sat, M.sum_corr / nc);
            if (M.wsel) {
                double sw = 0, sn = 0;
                for (int w = 0; w <= 32; w++) {
                    sw += (double)w * M.hist[w];
                    sn += M.hist[w];
                }
                m4acc_t a = m4_account(&M, &L, tile_max);
                fprintf(fo, ",%.4f,%.4f,%.4f,%.4f,%.3e", sn ? sw / sn : 0.0, a.bits, a.burst, a.store,
                        sn ? M.n_shift / sn : 0.0);
                size_t ntile = (size_t)(L.nx / M4_TILE + 1) * (L.ny / M4_TILE + 1);
                for (int v = 0; v < M6_NV && !M.neq; v++) {
                    m4acc_t g = m6_account(&M, &L, v, tile_m6 + v * ntile);
                    fprintf(fg, "%d,%s,%.4f,%.4f,%.4f\n", it, M6V[v].name, g.bits, g.burst, g.store);
                }
                fflush(fg);
            }
            fprintf(fo, "\n");
            fflush(fo);
            if (fh) { /* hash of the integers k of the stored lattice */
                uint64_t hs = 1469598103934665603ULL;
                for (int i = 0; i < n * Q; i++) {
                    int64_t k = (int64_t)llround(ldexp(L.f[i], M.dexp));
                    for (int b = 0; b < 8; b++) {
                        hs ^= (uint64_t)(k >> (8 * b)) & 0xff;
                        hs *= 1099511628211ULL;
                    }
                }
                fprintf(fh, "%d,%016llx\n", it, (unsigned long long)hs);
                fflush(fh);
            }
            if (!isfinite(num)) {
                fprintf(stderr, "diverged at %d\n", it);
                break;
            }
        }
    }
    fclose(fo);
    if (pr) {
        fclose(pr);
        fclose(pm);
    }
    if (!strncmp(c->name, "lehmann", 7)) {
        /* final ux across the channel at x = 0, as run_m2 */
        snprintf(p, sizeof p, "%s/profile.csv", out);
        FILE *fp = fopen(p, "w");
        fprintf(fp, "y,ux_fp64,ux\n");
        for (int y = 0; y < L.ny; y++) {
            int i = y * L.nx;
            if (L.obst[i]) continue;
            double r, u0, u1, v;
            moments(&R.f[i * Q], &r, &u0, &v);
            mom_g(&L.f[i * Q], M.forced[i], Fd, &r, &u1, &v);
            fprintf(fp, "%d,%.17g,%.17g\n", y, u0, u1);
        }
        fclose(fp);
    }
    ver_close(&V);
    free(buf);
    free(tile_max);
    free(tile_m6);
    if (fg) fclose(fg);
    if (fh) fclose(fh);
    if (M.wsel) {
        snprintf(p, sizeof p, "%s/m4_hist.csv", out);
        FILE *fh = fopen(p, "w");
        fprintf(fh, "width,updates\n");
        for (int w = 0; w <= 32; w++)
            if (M.hist[w]) fprintf(fh, "%d,%ld\n", w, M.hist[w]);
        fclose(fh);
    }
    printf("%s m3 m=%d %s %s done\n", c->name, m,
           cons == 2 ? "cons2"
           : cons    ? "cons"
                     : "plain",
           sr ? "SR" : "RNE");
    return 0;
}

/* FP64 against FP64 with the moments summed in the reverse order of q:
   the only difference is the rounding of the sums (wake phase drift). */
static int run_rev(const case_t *c, const char *out, int snaps)
{
    lat_t R, T;
    init(c, &R);
    init(c, &T);
    int n = T.nx * T.ny;
    char p[1200];
    FILE *pr = NULL, *pm = NULL;
    if (c->probe_x >= 0) {
        snprintf(p, sizeof p, "%s/probe_ref.csv", out);
        pr = fopen(p, "w");
        snprintf(p, sizeof p, "%s/probe.csv", out);
        pm = fopen(p, "w");
        fprintf(pr, "iter,ux,uy\n");
        fprintf(pm, "iter,ux,uy\n");
    }
    ver_t V;
    ver_init(&V, c, &T, out);
    int every = c->steps / snaps;
    for (int it = 1; it <= c->steps; it++) {
        step(c, &R);
        g_rev = 1;
        step(c, &T);
        g_rev = 0;
        if (pm && it % 10 == 0) {
            int i = c->probe_y * T.nx + c->probe_x;
            double r, ux, uy;
            moments(&R.f[i * Q], &r, &ux, &uy);
            fprintf(pr, "%d,%.17g,%.17g\n", it, ux, uy);
            moments(&T.f[i * Q], &r, &ux, &uy);
            fprintf(pm, "%d,%.17g,%.17g\n", it, ux, uy);
        }
        if (it % 10 == 0) ver_log_forces(&V, it, cell_f64, &R, cell_f64, &T);
        if (it % every == 0 || it == c->steps) {
            lat_t T1 = T;
            T1.f = malloc(sizeof(double) * n * Q);
            T1.t = malloc(sizeof(double) * n * Q);
            memcpy(T1.f, T.f, sizeof(double) * n * Q);
            g_rev = 1;
            step(c, &T1);
            g_rev = 0;
            ver_snapshot(&V, it, cell_f64, &R, cell_f64, &T, cell_f64, &T1);
            free(T1.f);
            free(T1.t);
        }
    }
    if (pr) {
        fclose(pr);
        fclose(pm);
    }
    ver_close(&V);
    printf("%s fp64rev done\n", c->name);
    return 0;
}

/* ------------------------------------------------------------------------
 * --dref: discretisation difference d of the quantities of verify.inc,
 * FP64 on grid N against FP64 on grid 2N (refine_case),
 * both advancing in the same process (2^2 fine steps per step). At each
 * snapshot the fine values are averaged over the 2 x 2 block of each cell
 * and scaled back: u by r, f - f^eq and the wall shear by r^2 (both scale
 * like a velocity gradient). The wall shear of a cell next to a wall is
 * compared with the mean over the fine cells of its block that are next to
 * a wall. Writes OUTDIR/dref.csv: iter,qty,num,den,linf,linf_ref (relative
 * L2 = sqrt(num/den), reference = grid 2N), qty u, fneq, tau.
 * ---------------------------------------------------------------------- */
static int run_dref(const case_t *c, const char *out, int snaps)
{
    const int r = 2;
    case_t cf = *c;
    refine_case(&cf, r);
    lat_t C, Fn;
    init(c, &C);
    init(&cf, &Fn);
    ver_t VC, VF;
    ver_geom(&VC, c, &C);
    ver_geom(&VF, &cf, &Fn);
    int nx = C.nx, ny = C.ny, n = nx * ny, nf = Fn.nx * Fn.ny;
    int *fw = malloc(sizeof(int) * nf); /* fine cell -> wall index */
    for (int i = 0; i < nf; i++) fw[i] = -1;
    for (int w = 0; w < VF.nwl; w++) fw[VF.wl[w].i] = w;
    double *FC = malloc(sizeof(double) * n * Q), *PC = malloc(sizeof(double) * n * Q);
    double *FF = malloc(sizeof(double) * nf * Q), *PF = malloc(sizeof(double) * nf * Q);
    char p[1200];
    snprintf(p, sizeof p, "%s/dref.csv", out);
    FILE *fo = fopen(p, "w");
    if (!fo) {
        perror(p);
        return 1;
    }
    fprintf(fo, "iter,qty,num,den,linf,linf_ref\n");
    int every = c->steps / snaps, nowall = 0;
    for (int it = 1; it <= c->steps; it++) {
        step(c, &C);
        for (int k = 0; k < r * r; k++) step(&cf, &Fn);
        if (it % every && it != c->steps) continue;
        ver_arrays(&VC, cell_f64, &C, FC, PC);
        ver_arrays(&VF, cell_f64, &Fn, FF, PF);
        vacc_t a[3];
        memset(a, 0, sizeof a);
        double nc[Q], nb[Q], tmp[Q];
        for (int y = 0; y < ny; y++)
            for (int x = 0; x < nx; x++) {
                int i = y * nx + x;
                if (C.obst[i]) continue;
                double rc, uxc, uyc, ux = 0, uy = 0;
                moments(&FC[i * Q], &rc, &uxc, &uyc);
                neq_of(&PC[i * Q], nc);
                memset(nb, 0, sizeof nb);
                int m = 0;
                for (int b = 0; b < r; b++)
                    for (int e = 0; e < r; e++) {
                        int yf = r * (y + c->trim) + b - cf.trim, j = yf * Fn.nx + r * x + e;
                        if (yf < 0 || yf >= Fn.ny) continue;
                        double rf, uxf, uyf;
                        moments(&FF[j * Q], &rf, &uxf, &uyf);
                        ux += uxf;
                        uy += uyf;
                        neq_of(&PF[j * Q], tmp);
                        for (int q = 0; q < Q; q++) nb[q] += tmp[q];
                        m++;
                    }
                ux *= (double)r / m;
                uy *= (double)r / m;
                double du2 = (uxc - ux) * (uxc - ux) + (uyc - uy) * (uyc - uy), u2 = ux * ux + uy * uy;
                vacc_add(&a[0], du2, u2, sqrt(du2), sqrt(u2), x, y);
                for (int q = 0; q < Q; q++) {
                    nb[q] *= (double)r * r / m;
                    double d = nc[q] - nb[q];
                    vacc_add(&a[1], d * d, nb[q] * nb[q], fabs(d), fabs(nb[q]), x, y);
                }
            }
        for (int w = 0; w < VC.nwl; w++) {
            const vwall_t *wl = &VC.wl[w];
            int x = wl->i % nx, y = wl->i / nx, m = 0;
            double tf = 0;
            for (int b = 0; b < r; b++)
                for (int e = 0; e < r; e++) {
                    int yf = r * (y + c->trim) + b - cf.trim, j = yf * Fn.nx + r * x + e;
                    if (yf < 0 || yf >= Fn.ny || fw[j] < 0) continue;
                    neq_of(&PF[j * Q], tmp);
                    tf += wall_tau(&VF, &VF.wl[fw[j]], tmp);
                    m++;
                }
            if (!m) {
                nowall++;
                continue;
            }
            tf *= (double)r * r / m;
            neq_of(&PC[wl->i * Q], nc);
            double tc = wall_tau(&VC, wl, nc), d = tc - tf;
            vacc_add(&a[2], d * d, tf * tf, fabs(d), fabs(tf), x, y);
        }
        static const char *nm[3] = {"u", "fneq", "tau"};
        for (int k = 0; k < 3; k++)
            if (a[k].den > 0)
                fprintf(fo, "%d,%s,%.17g,%.17g,%.17g,%.17g\n", it, nm[k], a[k].num, a[k].den, a[k].linf,
                        a[k].lref);
        fflush(fo);
    }
    fclose(fo);
    printf("%s dref done (grid %dx%d against %dx%d, %d wall cells without a fine wall cell)\n", c->name, nx,
           ny, Fn.nx, Fn.ny, nowall / (snaps ? snaps : 1));
    free(fw);
    free(FC);
    free(PC);
    free(FF);
    free(PF);
    return 0;
}

/* mkdir -p */
static int make_dirs(const char *path)
{
    char d[1024];
    if (snprintf(d, sizeof d, "%s", path) >= (int)sizeof d) return -1;
    for (char *p = d + 1; *p; p++) {
        if (*p != '/') continue;
        *p = 0;
        if (mkdir(d, 0755) && errno != EEXIST) return -1;
        *p = '/';
    }
    return mkdir(d, 0755) && errno != EEXIST ? -1 : 0;
}

static int usage(const char *prog)
{
    fprintf(stderr, "usage: %s CASE OUTDIR [OPTIONS] (see the top of lbm_mx.c)\n", prog);
    return 2;
}

/* integer argument of option argv[a]; exits on a missing or bad value */
static long int_arg(int argc, char **argv, int a, long min)
{
    char *end;
    if (a + 1 >= argc) {
        fprintf(stderr, "%s needs a value\n", argv[a]);
        exit(2);
    }
    long v = strtol(argv[a + 1], &end, 10);
    if (*end || end == argv[a + 1] || v < min) {
        fprintf(stderr, "%s: bad value %s\n", argv[a], argv[a + 1]);
        exit(2);
    }
    return v;
}

/* string argument of option argv[a]; exits if missing */
static const char *str_arg(int argc, char **argv, int a)
{
    if (a + 1 >= argc) {
        fprintf(stderr, "%s needs a value\n", argv[a]);
        exit(2);
    }
    return argv[a + 1];
}

/* plain FP64 run: the probe and, with --fields, the fields of each snapshot */
static int run_fp64(const case_t *c, const char *out, int snaps, int fields)
{
    lat_t L;
    init(c, &L);
    FILE *fpr = NULL;
    if (c->probe_x >= 0) {
        char p[1200];
        snprintf(p, sizeof p, "%s/probe.csv", out);
        fpr = fopen(p, "w");
        if (!fpr) {
            perror(p);
            return 1;
        }
        fprintf(fpr, "iter,ux,uy\n");
    }
    int every = c->steps / snaps;
    for (int it = 1; it <= c->steps; it++) {
        step(c, &L);
        if (fpr && it % (10 * c->r * c->r) == 0) {
            double r, ux, uy;
            moments(&L.f[(c->probe_y * L.nx + c->probe_x) * Q], &r, &ux, &uy);
            fprintf(fpr, "%d,%.17g,%.17g\n", it, ux, uy);
        }
        if (fields && (it % every == 0 || it == c->steps)) dump_fields(out, it, &L);
    }
    if (fpr) fclose(fpr);
    printf("%s: nx %d ny %d steps %d omega %.6f force %.4e\n", c->name, c->nx, c->ny, c->steps, c->omega,
           c->force);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc < 3 || argv[1][0] == '-' || argv[2][0] == '-') return usage(argv[0]);
    case_t c;
    if (!make_case(argv[1], &c)) {
        fprintf(stderr, "unknown case %s\n", argv[1]);
        return 2;
    }
    const char *out = argv[2];
    m3_t wcfg = {0};
    wcfg.wmin = 4;
    wcfg.wstep = 1;
    wcfg.wmax = 18;
    int fields = 0, snaps = 20, sr = 0, rev = 0, dref = 0, bits = 14;
    const char *store = NULL, *m3mode = NULL;
    for (int a = 3; a < argc; a++) {
        const char *o = argv[a];
        if (!strcmp(o, "--fields"))
            fields = 1;
        else if (!strcmp(o, "--snaps"))
            snaps = int_arg(argc, argv, a++, 1);
        else if (!strcmp(o, "--store"))
            store = str_arg(argc, argv, a++);
        else if (!strcmp(o, "--sr"))
            sr = 1;
        else if (!strcmp(o, "--m3"))
            m3mode = str_arg(argc, argv, a++);
        else if (!strcmp(o, "--bits"))
            bits = int_arg(argc, argv, a++, 2);
        else if (!strcmp(o, "--step")) {
            wcfg.dexp = int_arg(argc, argv, a++, -1000);
            wcfg.wsel = 1;
        } else if (!strcmp(o, "--dither"))
            wcfg.dither = 1;
        else if (!strcmp(o, "--neq"))
            wcfg.neq = 1;
        else if (!strcmp(o, "--verify"))
            g_verify = 1;
        else if (!strcmp(o, "--fp64rev"))
            rev = 1;
        else if (!strcmp(o, "--dref"))
            dref = 1;
        else if (!strcmp(o, "--refine"))
            refine_case(&c, int_arg(argc, argv, a++, 1));
        else if (!strcmp(o, "--steps"))
            c.steps = int_arg(argc, argv, a++, 1);
        else if (!strcmp(o, "--seed"))
            g_seed = int_arg(argc, argv, a++, 0);
        else if (!strcmp(o, "--ref")) {
            const char *v = str_arg(argc, argv, a++);
            if (!strcmp(v, "eq"))
                g_ref = 1;
            else if (!strcmp(v, "rand"))
                g_ref = 2;
            else {
                fprintf(stderr, "--ref eq or --ref rand\n");
                return 2;
            }
        } else if (!strcmp(o, "--ref-tile"))
            g_ref_tile = int_arg(argc, argv, a++, 1);
        else if (!strcmp(o, "--ref-every"))
            g_ref_every = int_arg(argc, argv, a++, 1);
        else if (!strcmp(o, "--hw")) {
            const char *v = str_arg(argc, argv, a++);
            if (sscanf(v, "%d:%d", &wcfg.hw_nc, &wcfg.hw_f) != 2 || wcfg.hw_f < 1 || wcfg.hw_nc < 0) {
                fprintf(stderr, "--hw NC:F with F >= 1\n");
                return 2;
            }
        } else if (!strcmp(o, "--widths")) {
            const char *v = str_arg(argc, argv, a++);
            if (sscanf(v, "%d:%d:%d", &wcfg.wmin, &wcfg.wstep, &wcfg.wmax) != 3 || wcfg.wstep < 1 ||
                wcfg.wmin > wcfg.wmax) {
                fprintf(stderr, "--widths MIN:STEP:MAX\n");
                return 2;
            }
        } else if (!strcmp(o, "--dump-vectors")) {
            static char path[1024];
            const char *v = str_arg(argc, argv, a++);
            if (sscanf(v, "%1023[^:]:%ld", path, &g_dump_n) != 2 || g_dump_n < 1) {
                fprintf(stderr, "--dump-vectors PATH:N\n");
                return 2;
            }
            g_dump_path = path;
        } else {
            fprintf(stderr, "unknown option %s\n", o);
            return usage(argv[0]);
        }
    }
    if ((store != NULL) + (m3mode != NULL) + rev + dref > 1) {
        fprintf(stderr, "--store, --m3, --fp64rev and --dref exclude each other\n");
        return 2;
    }
    if (m3mode && strcmp(m3mode, "plain") && strcmp(m3mode, "cons") && strcmp(m3mode, "cons2")) {
        fprintf(stderr, "--m3 plain, cons or cons2\n");
        return 2;
    }
    if (wcfg.neq && !(m3mode && wcfg.wsel && !strcmp(m3mode, "cons2"))) {
        fprintf(stderr, "--neq needs --m3 cons2 --step E\n");
        return 2;
    }
    if ((g_ref || wcfg.wsel || wcfg.dither || wcfg.hw_f || wcfg.neq || g_dump_path) && !m3mode) {
        fprintf(stderr, "--step, --dither, --hw, --ref, --neq and --dump-vectors need --m3\n");
        return 2;
    }
    if (g_dump_path && !wcfg.hw_f) {
        fprintf(stderr, "--dump-vectors needs --hw\n");
        return 2;
    }
    if ((g_verify || sr) && !store && !m3mode) {
        fprintf(stderr, "--verify and --sr need --store or --m3\n");
        return 2;
    }
    if (fields && (store || m3mode || rev || dref)) {
        fprintf(stderr, "--fields is for the plain FP64 run\n");
        return 2;
    }
    if (snaps > c.steps) snaps = c.steps;
    if (make_dirs(out)) {
        perror(out);
        return 1;
    }
    if (rev) return run_rev(&c, out, snaps);
    if (dref) return run_dref(&c, out, snaps);
    if (m3mode)
        return run_m3(&c, out, bits, sr,
                      !strcmp(m3mode, "cons")    ? 1
                      : !strcmp(m3mode, "cons2") ? 2
                                                 : 0,
                      snaps, &wcfg);
    if (store) return run_m2(&c, out, store, sr, snaps);
    return run_fp64(&c, out, snaps, fields);
}
