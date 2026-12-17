/*
 * lbmref: bit-exact reference model of the LBM accelerator datapath.
 *
 * One kernel for D2Q9 and D3Q19, BGK with Guo forcing, pull streaming,
 * halfway bounce-back with moving walls, periodic otherwise. Every arithmetic
 * operation of the collision is written explicitly and rounded with R() to
 * the compute format; every stored population is rounded with S() to the
 * storage format. The order of operations is the specification the RTL must
 * follow to be bit-identical.
 *
 * The program runs two simulations of the same case in lockstep: a reference
 * (FP64 compute, FP64 storage) and a test (compute and storage formats from
 * the command line), and prints the error of the test against the reference
 * at regular steps.
 *
 *   lbmref CASE STORAGE SHIFT [COMPUTE] [STEPS]
 *     CASE    poiseuille couette taylor_green cavity cyl1 cyl2
 *             poiseuille3d taylor_green3d cavity3d
 *     STORAGE fp64 fp32 fp16s fp16c p16e5 bf16
 *     SHIFT   1 = store f - w (DDF shifting, rho0 = 1), 0 = store f
 *     COMPUTE fp64 fp32 (default fp32)
 *
 * Export for the RTL testbench (fpga/tb): with LBM_EXPORT=DIR only the test
 * simulation runs and DIR gets init.bin, consts.txt and final.bin (memory
 * images before and after STEPS steps); LBM_EXPORT_FROM=k starts it at
 * step k. With the tile reference (LBM_MX_REF) DIR also gets sig.bin (the
 * tables of sig, export_sig). LBM_IMPORT=DIR starts from an exported image
 * (import_image). LBM_TG_N=N runs taylor_green on an N x N grid (energy runs).
 *
 * Rounding: double rounding through FP64 is exact for + - * / when the
 * target has at most 24 significand bits (53 >= 2*24 + 2), so R() for FP32
 * is (double)(float)x.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "mx/hw_ref.h"

/* ---------------------------------------------------------------- formats */
typedef struct {
    const char *name;
    int ebits, mbits, bias, scale; /* stored value = x * 2^scale */
    int ieee;                      /* 1: top exponent reserved (Inf/NaN) */
    int bits;
} fmt_t;

static const fmt_t FMTS[] = {
    {"fp64", 11, 52, 1023, 0, 1, 64},
    {"fp32", 8, 23, 127, 0, 1, 32},
    /* Lehmann et al. 2022: IEEE half layout with bias 30 (= half of x*2^15) */
    {"fp16s", 5, 10, 15, 15, 1, 16},
    /* Lehmann et al. 2022: 1-4-11, no Inf/NaN, range about +-2 */
    {"fp16c", 4, 11, 15, 0, 0, 16},
    /* the simulator's LOW level, P16/E5 (21 bits) */
    {"p16e5", 5, 15, 15, 0, 1, 21},
    {"bf16", 8, 7, 127, 0, 1, 16},
    /* cell block of CCS: integers on 2^-E, width per cell, D2Q9 */
    {"mx", 0, 0, 0, 0, 0, 0},
};

static const fmt_t *find_fmt(const char *n)
{
    for (size_t i = 0; i < sizeof FMTS / sizeof FMTS[0]; i++)
        if (!strcmp(FMTS[i].name, n)) return &FMTS[i];
    fprintf(stderr, "unknown format %s\n", n);
    exit(2);
}

/* Round x to format f, round to nearest even, gradual underflow,
 * saturation at the largest finite value. */
static double round_fmt(double x, const fmt_t *f)
{
    if (f->mbits == 52 || x == 0.0 || !isfinite(x)) return x;
    double y = ldexp(x, f->scale);
    int emin = 1 - f->bias;
    int emax = (1 << f->ebits) - 1 - f->bias - (f->ieee ? 1 : 0);
    int e;
    frexp(y, &e);                 /* |y| in [2^(e-1), 2^e) */
    int ey = e - 1;
    if (ey < emin) ey = emin;
    double q = ldexp(1.0, ey - f->mbits);
    double r = nearbyint(y / q) * q;
    double maxv = ldexp(2.0 - ldexp(1.0, -f->mbits), emax);
    if (r > maxv) r = maxv;
    if (r < -maxv) r = -maxv;
    return ldexp(r, -f->scale);
}

/* ---------------------------------------------------------------- lattices */
#define QMAX 19
typedef struct {
    int Q, d;
    int c[QMAX][3];
    double w[QMAX];
    int opp[QMAX];
} lattice_t;

static void make_d2q9(lattice_t *L)
{
    static const int c[9][2] = {{0,0},{1,0},{0,1},{-1,0},{0,-1},{1,1},{-1,1},{-1,-1},{1,-1}};
    L->Q = 9; L->d = 2;
    for (int q = 0; q < 9; q++) {
        L->c[q][0] = c[q][0]; L->c[q][1] = c[q][1]; L->c[q][2] = 0;
        L->w[q] = q == 0 ? 4.0 / 9 : (q < 5 ? 1.0 / 9 : 1.0 / 36);
    }
}

static void make_d3q19(lattice_t *L)
{
    static const int c[19][3] = {{0,0,0},
        {1,0,0},{-1,0,0},{0,1,0},{0,-1,0},{0,0,1},{0,0,-1},
        {1,1,0},{-1,-1,0},{1,-1,0},{-1,1,0},{1,0,1},{-1,0,-1},
        {1,0,-1},{-1,0,1},{0,1,1},{0,-1,-1},{0,1,-1},{0,-1,1}};
    L->Q = 19; L->d = 3;
    for (int q = 0; q < 19; q++) {
        for (int k = 0; k < 3; k++) L->c[q][k] = c[q][k];
        L->w[q] = q == 0 ? 1.0 / 3 : (q < 7 ? 1.0 / 18 : 1.0 / 36);
    }
}

static void finish_lattice(lattice_t *L)
{
    for (int q = 0; q < L->Q; q++)
        for (int p = 0; p < L->Q; p++)
            if (L->c[p][0] == -L->c[q][0] && L->c[p][1] == -L->c[q][1] &&
                L->c[p][2] == -L->c[q][2])
                L->opp[q] = p;
}

/* ---------------------------------------------------------------- cases */
typedef struct {
    const char *name;
    int nx, ny, nz, d3;
    double omega, F[3];
    long steps;
    int probe[3], has_probe, wake;
    unsigned char *solid; /* nx*ny*nz */
    double *uw;           /* wall velocity of solid cells, 3 per cell */
    double U0;            /* initial amplitude or lid speed */
    int kind;
    double *init3;        /* LBM_SETUP: rho, ux, uy per cell (NULL: built in) */
} case_t;

enum { K_POIS, K_COUE, K_TG, K_CAV, K_CYL, K_POIS3, K_TG3, K_CAV3 };

static double nu_of(double om) { return (1.0 / om - 0.5) / 3.0; }
static double om_of(double nu) { return 1.0 / (3.0 * nu + 0.5); }

#define IDX(C, x, y, z) (((long)(z) * (C)->ny + (y)) * (C)->nx + (x))

static void setup_case(case_t *C, const char *name)
{
    memset(C, 0, sizeof *C);
    C->name = name;
    C->nz = 1;
    C->omega = 1.0;
    int cyl = 0, ncyl = 0;
    double cx[2], cy[2], cr = 0;
    if (!strcmp(name, "poiseuille")) { C->kind = K_POIS; C->nx = 16; C->ny = 60; C->steps = 40000; C->U0 = 0.01; }
    else if (!strcmp(name, "couette")) { C->kind = K_COUE; C->nx = 16; C->ny = 60; C->steps = 40000; C->U0 = 0.01; }
    else if (!strcmp(name, "taylor_green")) { C->kind = K_TG; C->nx = C->ny = 128; C->steps = 1000; C->U0 = 0.01; }
    else if (!strcmp(name, "cavity")) { C->kind = K_CAV; C->nx = C->ny = 80; C->steps = 50000; C->U0 = 0.1; C->omega = om_of(0.1 * 78 / 100.0); }
    else if (!strcmp(name, "cyl1")) { C->kind = K_CYL; C->nx = 240; C->ny = 60; ncyl = 1; cx[0] = 60; cy[0] = 30; cr = 8; C->probe[0] = 110; C->probe[1] = 34; cyl = 1; }
    else if (!strcmp(name, "cyl2")) { C->kind = K_CYL; C->nx = 320; C->ny = 80; ncyl = 2; cx[0] = 90; cx[1] = 150; cy[0] = cy[1] = 40; cr = 9; C->probe[0] = 210; C->probe[1] = 44; cyl = 1; }
    else if (!strcmp(name, "poiseuille3d")) { C->kind = K_POIS3; C->d3 = 1; C->nx = 8; C->ny = 60; C->nz = 8; C->steps = 40000; C->U0 = 0.01; }
    else if (!strcmp(name, "taylor_green3d")) { C->kind = K_TG3; C->d3 = 1; C->nx = C->ny = C->nz = 64; C->steps = 500; C->U0 = 0.01; }
    else if (!strcmp(name, "cavity3d")) { C->kind = K_CAV3; C->d3 = 1; C->nx = C->ny = C->nz = 48; C->steps = 20000; C->U0 = 0.1; C->omega = om_of(0.1 * 46 / 100.0); }
    else { fprintf(stderr, "unknown case %s\n", name); exit(2); }

    if (getenv("LBM_U0")) C->U0 = atof(getenv("LBM_U0")); /* tests only */
    /* energy runs: Taylor-Green on a larger periodic grid, N x N */
    if (C->kind == K_TG && getenv("LBM_TG_N")) C->nx = C->ny = atoi(getenv("LBM_TG_N"));
    long n = (long)C->nx * C->ny * C->nz;
    C->solid = calloc(n, 1);
    C->uw = calloc(3 * n, sizeof(double));
    double nu = nu_of(C->omega);
    for (int z = 0; z < C->nz; z++)
        for (int y = 0; y < C->ny; y++)
            for (int x = 0; x < C->nx; x++) {
                long i = IDX(C, x, y, z);
                int wall_y = (y == 0 || y == C->ny - 1);
                switch (C->kind) {
                case K_POIS: case K_COUE: case K_POIS3:
                    C->solid[i] = wall_y;
                    if (C->kind == K_COUE && y == C->ny - 1) C->uw[3 * i] = C->U0;
                    break;
                case K_CAV:
                    C->solid[i] = wall_y || x == 0 || x == C->nx - 1;
                    if (y == C->ny - 1 && x > 0 && x < C->nx - 1) C->uw[3 * i] = C->U0;
                    break;
                case K_CAV3:
                    C->solid[i] = wall_y || x == 0 || x == C->nx - 1 || z == 0 || z == C->nz - 1;
                    if (y == C->ny - 1 && x > 0 && x < C->nx - 1 && z > 0 && z < C->nz - 1) C->uw[3 * i] = C->U0;
                    break;
                case K_CYL:
                    C->solid[i] = wall_y;
                    for (int k = 0; k < ncyl; k++)
                        if ((x - cx[k]) * (x - cx[k]) + (y - cy[k]) * (y - cy[k]) <= cr * cr)
                            C->solid[i] = 1;
                    break;
                default: break;
                }
            }
    double H = C->ny - 2;
    if (C->kind == K_POIS || C->kind == K_POIS3) C->F[0] = 8.0 * nu * C->U0 / (H * H);
    if (cyl) {
        /* channel at Re_D = 100 with u_mean = 0.04 */
        double D = 2 * cr + 1;
        C->omega = om_of(0.04 * D / 100.0);
        nu = nu_of(C->omega);
        C->F[0] = 12.0 * nu * 0.04 / (H * H);
        C->U0 = 0.04;
        C->steps = 30000;
        C->has_probe = 1;
        C->wake = 1;
    }
}

/* LBM_SETUP=DIR: replace the geometry, parameters and initial state of a 2D
 * case by those written by e0/e0_check.py setup() from e0/cases.py, at any
 * refinement: setup.txt (key value), obst.bin (one byte per cell, row-major),
 * wall.bin (moving-wall cells of the top row, speed top_ux) and init.bin
 * (rho, ux, uy as doubles per cell; absent: rest). The case name still sets
 * the velocity scale U of the mx step. Marcos's force_x is added as
 * force_x/9 and force_x/36 to the populations, a momentum of force_x/3 per
 * step; here it is the body force F = force_x/3 (Guo forcing, density 1). */
static void *read_bin(const char *dir, const char *name, size_t n, int need)
{
    char path[1024];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *fp = fopen(path, "rb");
    if (!fp) { if (need) { perror(path); exit(2); } return NULL; }
    void *b = malloc(n);
    if (fread(b, 1, n, fp) != n) { fprintf(stderr, "%s: short\n", path); exit(2); }
    fclose(fp);
    return b;
}

static void load_setup(case_t *C, const char *dir)
{
    char path[1024], k[64];
    snprintf(path, sizeof path, "%s/setup.txt", dir);
    FILE *fp = fopen(path, "r");
    if (!fp) { perror(path); exit(2); }
    double v, top_ux = 0, density = 1.0, fx = 0;
    int top = 0;
    C->has_probe = 0;
    while (fscanf(fp, "%63s %lf", k, &v) == 2) {
        if (!strcmp(k, "nx")) C->nx = (int)v;
        else if (!strcmp(k, "ny")) C->ny = (int)v;
        else if (!strcmp(k, "iters")) C->steps = (long)v;
        else if (!strcmp(k, "omega")) C->omega = v;
        else if (!strcmp(k, "density")) density = v;
        else if (!strcmp(k, "force_x")) fx = v;
        else if (!strcmp(k, "top_wall")) top = (int)v;
        else if (!strcmp(k, "top_ux")) top_ux = v;
        else if (!strcmp(k, "probe_x")) { C->probe[0] = (int)v; C->has_probe = 1; }
        else if (!strcmp(k, "probe_y")) C->probe[1] = (int)v;
        else { fprintf(stderr, "%s: unknown key %s\n", path, k); exit(2); }
    }
    fclose(fp);
    if (C->d3 || density != 1.0) { fprintf(stderr, "LBM_SETUP: 2D, density 1 only\n"); exit(2); }
    long n = (long)C->nx * C->ny;
    free(C->solid); free(C->uw);
    C->solid = read_bin(dir, "obst.bin", n, 1);
    C->uw = calloc(3 * n, sizeof(double));
    unsigned char *wall = read_bin(dir, "wall.bin", n, 0);
    if (top && !wall) { fprintf(stderr, "LBM_SETUP: top_wall without wall.bin\n"); exit(2); }
    for (long i = 0; i < n; i++)
        if (wall && wall[i]) C->uw[3 * i] = top_ux;
    free(wall);
    C->init3 = read_bin(dir, "init.bin", n * 3 * sizeof(double), 0);
    C->F[0] = fx / 3.0; C->F[1] = C->F[2] = 0;
    C->wake = C->has_probe;
}

/* initial macroscopic state (rho, u) at a fluid cell */
static void initial(const case_t *C, int x, int y, int z, double *rho, double u[3])
{
    *rho = 1.0;
    u[0] = u[1] = u[2] = 0.0;
    if (C->init3) {
        const double *v = &C->init3[3 * IDX(C, x, y, z)];
        *rho = v[0]; u[0] = v[1]; u[1] = v[2];
        return;
    }
    double H = C->ny - 2;
    if (C->kind == K_TG) {
        double k = 2 * M_PI / C->nx, U = C->U0;
        u[0] = -U * cos(k * x) * sin(k * y);
        u[1] = U * sin(k * x) * cos(k * y);
        *rho = 1.0 - 3.0 * U * U / 4.0 * (cos(2 * k * x) + cos(2 * k * y));
    } else if (C->kind == K_TG3) {
        double k = 2 * M_PI / C->nx, U = C->U0;
        u[0] = U * sin(k * x) * cos(k * y) * cos(k * z);
        u[1] = -U * cos(k * x) * sin(k * y) * cos(k * z);
        *rho = 1.0 + 3.0 * U * U / 16.0 * (cos(2 * k * x) + cos(2 * k * y)) * (cos(2 * k * z) + 2);
    } else if (C->kind == K_CYL) {
        double um = 1.5 * C->U0;
        u[0] = um * 4 * (y - 0.5) * (H + 0.5 - y) / (H * H);
        u[1] = 0.001 * sin(2 * M_PI * x / C->nx);
    }
}

/* ---------------------------------------------------------------- simulation */
typedef struct {
    const case_t *C;
    const lattice_t *L;
    const fmt_t *st, *cp;
    int shift;
    long n;
    double *f, *g;          /* stored populations, Q*n each (src, dst) */
    double *rho, *u;        /* macroscopic of the last step: n, 3n */
    double cF[QMAX], halfF[3], Fc[3]; /* constants in compute format */
    double *mw;             /* moving-wall term per (q, solid cell) */
    /* storage "mx": cell block of CCS, D2Q9 shifted only */
    int mx, E;
    int32_t *k, *kn;        /* stored integers, Q*n each (src, dst) */
    int32_t *mwk;           /* moving-wall term in units of 2^-E, per (q, solid cell) */
    uint64_t Fx18, Fy18;    /* 18 F 2^E with 24 fractional bits (momentum target) */
    long nfail, wh[HW_KBITS + 1];
    /* tile reference (LBM_MX_REF, see mx_ref_update): s->k holds the
     * residuals k - sig of the tile of the cell; sig_cur encoded them,
     * sig_nxt encodes the next store */
    int ref, ref_B, ref_K, ref_ntx;
    int32_t *sig_cur, *sig_nxt;   /* 9 per tile */
    long sig_over20;              /* sig computed outside 20-bit two's complement */
    int64_t sig_maxabs;           /* largest |sig| computed */
    int fw_init;
} sim_t;

static const fmt_t *g_cp;
static void mx_init(sim_t *s);
static inline double R(double x) { return g_cp->mbits == 52 ? x : (double)(float)x; }

static void sim_init(sim_t *s, const case_t *C, const lattice_t *L,
                     const fmt_t *st, const fmt_t *cp, int shift)
{
    memset(s, 0, sizeof *s);
    s->C = C; s->L = L; s->st = st; s->cp = cp; s->shift = shift;
    s->n = (long)C->nx * C->ny * C->nz;
    int Q = L->Q;
    s->f = calloc(Q * s->n, sizeof(double));
    s->g = calloc(Q * s->n, sizeof(double));
    s->rho = calloc(s->n, sizeof(double));
    s->u = calloc(3 * s->n, sizeof(double));
    s->mw = calloc(Q * s->n, sizeof(double));
    g_cp = cp;
    for (int q = 0; q < Q; q++)
        s->cF[q] = R(L->c[q][0] * C->F[0] + L->c[q][1] * C->F[1] + L->c[q][2] * C->F[2]);
    for (int k = 0; k < 3; k++) { s->halfF[k] = R(0.5 * C->F[k]); s->Fc[k] = R(C->F[k]); }
    for (int z = 0; z < C->nz; z++)
        for (int y = 0; y < C->ny; y++)
            for (int x = 0; x < C->nx; x++) {
                long i = IDX(C, x, y, z);
                if (C->solid[i]) {
                    for (int q = 0; q < Q; q++) {
                        const double *uw = &C->uw[3 * i];
                        double cu = L->c[q][0] * uw[0] + L->c[q][1] * uw[1] + L->c[q][2] * uw[2];
                        s->mw[q * s->n + i] = R(6.0 * L->w[q] * cu);
                    }
                    continue;
                }
                double rho, u[3];
                initial(C, x, y, z, &rho, u);
                double usq = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
                for (int q = 0; q < Q; q++) {
                    double cu = L->c[q][0] * u[0] + L->c[q][1] * u[1] + L->c[q][2] * u[2];
                    double feq = L->w[q] * rho * (1 + 3 * cu + 4.5 * cu * cu - 1.5 * usq);
                    if (shift) feq -= L->w[q];
                    s->f[q * s->n + i] = st->bits ? round_fmt(feq, st) : feq;
                }
                s->rho[i] = rho;
                for (int k = 0; k < 3; k++) s->u[3 * i + k] = u[k];
            }
    if (!strcmp(st->name, "mx")) mx_init(s);
}

/* Collision of fluid cell i from its streamed populations g (shifted or
 * not, compute format); out gets the post-collision populations in the
 * compute format, s->rho and s->u the macroscopic values. */
static void collide(sim_t *s, long i, const double *g, double *out)
{
    const case_t *C = s->C;
    const lattice_t *L = s->L;
    const int Q = L->Q;
    const double om = R(C->omega), cs = R(1.0 - 0.5 * C->omega);
    /* moments, in a fixed order */
    /* Sums start from +0 (0 + x and 0 - x are rounded adds,
     * so -0 becomes +0); only the D components exist. */
    const int D = L->d;
    double m0 = 0, j[3] = {0, 0, 0}, u[3] = {0, 0, 0};
    for (int q = 0; q < Q; q++) {
        m0 = R(m0 + g[q]);
        for (int k = 0; k < D; k++)
            if (L->c[q][k]) j[k] = R(L->c[q][k] > 0 ? j[k] + g[q] : j[k] - g[q]);
    }
    double drho, rho;
    if (s->shift) { drho = m0; rho = R(1.0 + drho); }
    else { rho = m0; drho = R(m0 - 1.0); }
    for (int k = 0; k < D; k++) u[k] = R(R(j[k] + s->halfF[k]) / rho);
    double usq = R(u[0] * u[0]);
    for (int k = 1; k < D; k++) usq = R(usq + R(u[k] * u[k]));
    double t3 = R(1.5 * usq);
    double uF = R(u[0] * s->Fc[0]);
    for (int k = 1; k < D; k++) uF = R(uF + R(u[k] * s->Fc[k]));
    double ux = u[0], uy = u[1], uz = u[2];
    s->rho[i] = rho;
    s->u[3 * i] = ux; s->u[3 * i + 1] = uy; s->u[3 * i + 2] = uz;
    for (int q = 0; q < Q; q++) {
        double cu = 0;
        for (int k = 0; k < D; k++)
            if (L->c[q][k]) cu = R(L->c[q][k] > 0 ? cu + u[k] : cu - u[k]);
        double w = L->w[q];
        double poly = R(R(R(3.0 * cu) + R(4.5 * R(cu * cu))) - t3);
        double eq;
        if (s->shift)
            eq = R(R(R(w) * drho) + R(R(R(w) * rho) * poly));
        else
            eq = R(R(R(w) * rho) * R(1.0 + poly));
        double S = R(R(w) * R(R(3.0 * R(s->cF[q] - uF)) + R(9.0 * R(cu * s->cF[q]))));
        out[q] = R(R(g[q] - R(om * R(g[q] - eq))) + R(cs * S));
    }
}

/* One time step: pull from s->f, collide, store into s->g, swap. */
/* LBM_FULLWAY=1 (FP64, no shifting, 2D; a check only, not the hardware):
 * the walls of Marcos's code and of ref/lbm_ref.c. A solid cell keeps the
 * populations it received, reversed, plus the moving-wall term where they
 * go into the fluid; the fluid pulls them one step later (fullway
 * bounce-back). Solid cells start at w_q. */
static int fullway = -1;

static void sim_step_fullway(sim_t *s)
{
    const case_t *C = s->C;
    const lattice_t *L = s->L;
    const int Q = L->Q;
    const long n = s->n;
    for (int y = 0; y < C->ny; y++)
        for (int x = 0; x < C->nx; x++) {
            long i = IDX(C, x, y, 0);
            if (C->solid[i]) {
                for (int q = 0; q < Q; q++) {
                    int dx = (x + L->c[q][0] + C->nx) % C->nx, dy = (y + L->c[q][1] + C->ny) % C->ny;
                    long j = IDX(C, dx, dy, 0);
                    s->g[q * n + i] = s->f[L->opp[q] * n + j] + (C->solid[j] ? 0.0 : s->mw[q * n + i]);
                }
                continue;
            }
            double g[QMAX];
            for (int q = 0; q < Q; q++) {
                int sx = (x - L->c[q][0] + C->nx) % C->nx, sy = (y - L->c[q][1] + C->ny) % C->ny;
                g[q] = s->f[q * n + IDX(C, sx, sy, 0)];
            }
            double out[QMAX];
            collide(s, i, g, out);
            for (int q = 0; q < Q; q++) s->g[q * n + i] = out[q];
        }
    double *t = s->f; s->f = s->g; s->g = t;
}

static void sim_step(sim_t *s)
{
    const case_t *C = s->C;
    const lattice_t *L = s->L;
    const int Q = L->Q;
    const long n = s->n;
    g_cp = s->cp;
    if (fullway < 0) fullway = getenv("LBM_FULLWAY") != NULL;
    if (fullway) {
        if (s->shift || s->cp->mbits != 52 || s->st->mbits != 52 || C->d3) { fprintf(stderr, "LBM_FULLWAY: fp64, no shift, 2D\n"); exit(2); }
        if (!s->fw_init) {
            for (long i = 0; i < n; i++)
                if (C->solid[i]) for (int q = 0; q < Q; q++) s->f[q * n + i] = L->w[q];
            s->fw_init = 1;
        }
        sim_step_fullway(s);
        return;
    }
    for (int z = 0; z < C->nz; z++)
        for (int y = 0; y < C->ny; y++)
            for (int x = 0; x < C->nx; x++) {
                long i = IDX(C, x, y, z);
                if (C->solid[i]) continue;
                double g[QMAX];
                /* streaming (pull) with halfway bounce-back */
                for (int q = 0; q < Q; q++) {
                    int sx = (x - L->c[q][0] + C->nx) % C->nx;
                    int sy = (y - L->c[q][1] + C->ny) % C->ny;
                    int sz = (z - L->c[q][2] + C->nz) % C->nz;
                    long j = IDX(C, sx, sy, sz);
                    if (C->solid[j])
                        g[q] = R(s->f[L->opp[q] * n + i] + s->mw[q * n + j]);
                    else
                        g[q] = s->f[q * n + j];
                }
                double out[QMAX];
                collide(s, i, g, out);
                for (int q = 0; q < Q; q++) s->g[q * n + i] = round_fmt(out[q], s->st);
            }
    double *t = s->f; s->f = s->g; s->g = t;
}

/* ---------------------------------------------------------------- storage mx */
/* The cell block of CCS with its hardware encoder (mx/hw_ref.c). A fluid cell is stored as nine
 * integers k_q on the common step 2^-E, k_q = g_q 2^E with g_q = h_q / w_q
 * (h the shifted population), packed with a width tag (166 bits at most).
 *
 * Step of a fluid cell, all in integers up to the collision:
 *  - streaming: kin_q = k_q of the source cell, or, from a solid source,
 *    k_opp of the cell itself plus the moving-wall term mwk_q (6 c.uw 2^E,
 *    rounded to nearest once, at set-up);
 *  - targets: t0 = sum a_q kin_q, t1 = sum a_q cx_q kin_q, t2 likewise
 *    (a_q = 36 w_q), exact; the body force adds 36 F 2^E to the momentum
 *    targets, as 2 x (18 F 2^E) rounded stochastically (24-bit fraction, so
 *    the parity of t0, t1, t2 stays equal);
 *  - decode: h_q = R(kin_q 2^-E * R(w_q)), then the FP32 collision as for
 *    every other format;
 *  - encode: g_q = R(out_q * (1 / w_q)) (2.25, 9, 36: exact constants) and
 *    hw_enc_round with the targets, F fractional bits, NC flip candidates
 *    and the dither words r_q. Mass and momentum of the stored cell are
 *    the targets exactly.
 * Random bits: 96 per cell and step from a counter-based hash of the step
 * number (1 for the first step) and the cell index, so that any split of
 * the lattice gives the same bits: r_q = bits 8q..8q+7 (F = 8), the force
 * fraction = bits 72..95.
 * Environment: LBM_MX_K (bits of the step below the velocity scale U,
 * default 11: E = round(K - log2 U)), LBM_MX_F (8), LBM_MX_NC (0),
 * LBM_MX_SEED (0, see mx_t). */
static const int A36[9] = {16, 4, 4, 4, 4, 1, 1, 1, 1};
static const double INVW[9] = {2.25, 9, 9, 9, 9, 36, 36, 36, 36};
static int mx_F = 8, mx_NC = 0;

static uint32_t lowbias32(uint32_t x)
{
    x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16;
    return x;
}

static void mx_rand(long t, long cell, uint32_t r[3])
{
    uint32_t st = lowbias32((uint32_t)t ^ 0x9e3779b9U);
    for (int j = 0; j < 3; j++) r[j] = lowbias32(st ^ (uint32_t)(3 * cell + j));
}

static double mx_scale_U(const case_t *C)
{
    return C->kind == K_CYL ? 1.5 * C->U0 : C->U0;   /* peak speed (as lbm_mx) */
}

/* steps done by the mx simulation; the first step is mx_t + 1. LBM_MX_SEED=s
 * starts it at s 2^24: another stream of random bits, which the hardware
 * reproduces through its first-step register (0x0A4) with no change. */
static long mx_t;

static void mx_ref_update(sim_t *s, long t);

static void mx_init(sim_t *s)
{
    mx_t = getenv("LBM_MX_SEED") ? atol(getenv("LBM_MX_SEED")) << 24 : 0;
    const case_t *C = s->C;
    const lattice_t *L = s->L;
    if (L->Q != 9 || !s->shift) { fprintf(stderr, "storage mx: D2Q9 with shifting only\n"); exit(2); }
    int K = getenv("LBM_MX_K") ? atoi(getenv("LBM_MX_K")) : 11;
    if (getenv("LBM_MX_F")) mx_F = atoi(getenv("LBM_MX_F"));
    if (getenv("LBM_MX_NC")) mx_NC = atoi(getenv("LBM_MX_NC"));
    s->mx = 1;
    s->E = (int)lround(K - log2(mx_scale_U(C)));
    long n = s->n;
    s->k = calloc(9 * n, sizeof(int32_t));
    s->kn = calloc(9 * n, sizeof(int32_t));
    s->mwk = calloc(9 * n, sizeof(int32_t));
    double sc = ldexp(1.0, s->E);
    for (long i = 0; i < n; i++) {
        if (C->solid[i]) {
            const double *uw = &C->uw[3 * i];
            for (int q = 0; q < 9; q++)
                s->mwk[q * n + i] = (int32_t)nearbyint(6.0 * (L->c[q][0] * uw[0] + L->c[q][1] * uw[1]) * sc);
        } else {
            for (int q = 0; q < 9; q++) s->k[q * n + i] = (int32_t)nearbyint(s->f[q * n + i] * INVW[q] * sc);
        }
    }
    s->Fx18 = (uint64_t)llround(18.0 * C->F[0] * sc * 16777216.0);
    s->Fy18 = (uint64_t)llround(18.0 * C->F[1] * sc * 16777216.0);
    s->ref = getenv("LBM_MX_REF") ? atoi(getenv("LBM_MX_REF")) : 0;
    if (s->ref) {
        if (C->d3 || s->ref < 0 || s->ref > 2) { fprintf(stderr, "LBM_MX_REF: 1 or 2, 2D only\n"); exit(2); }
        s->ref_B = getenv("LBM_MX_REF_TILE") ? atoi(getenv("LBM_MX_REF_TILE")) : 4;
        s->ref_K = getenv("LBM_MX_REF_EVERY") ? atoi(getenv("LBM_MX_REF_EVERY")) : 4;
        if (s->ref_B < 1 || s->ref_K < 1) { fprintf(stderr, "LBM_MX_REF_TILE, _EVERY >= 1\n"); exit(2); }
        s->ref_ntx = (C->nx + s->ref_B - 1) / s->ref_B;
        long nt = (long)s->ref_ntx * ((C->ny + s->ref_B - 1) / s->ref_B);
        s->sig_cur = calloc(9 * nt, sizeof(int32_t));   /* the initial store: sig = 0 */
        s->sig_nxt = calloc(9 * nt, sizeof(int32_t));
        mx_ref_update(s, 0);
    }
}

/* ---- tile reference (LBM_MX_REF) ----
 * The stored integer of slot q of fluid cell i is n_q = k_q - sig_q(T), T
 * the tile (LBM_MX_REF_TILE = B, default 4) of cell i. sig is any integer:
 * the encoder rounds y - sig with the targets t - T(sig), which is the same
 * rounding shifted by sig (hw_enc_round_off), so the lattice of k is the
 * same for every sig and only the widths change. sig is taken from the
 * stored state after a store and used from the next one, refreshed after
 * every LBM_MX_REF_EVERY-th store (default 4):
 *   LBM_MX_REF=1  equilibrium of the tile, integers only: S0, S1, S2 the
 *                 sums of the cell targets (36 rho', 36 j 2^E) over the
 *                 fluid cells of the tile, nf of them; D = S0 / 36 nf,
 *                 J = S / 36 nf (C division); per direction
 *                 sig_q = D + 3 c.J + ((9 (c.J)^2 - 3 J.J) >> (E + 1)),
 *                 i.e. (f_eq / w - 1) 2^E with 1 / rho = 1; 0 if nf = 0.
 *   LBM_MX_REF=2  pseudo-random integers in [-1024, 1023] per tile,
 *                 direction and refresh: a test of the neutrality only. */
static inline long mx_tile(const sim_t *s, long i)
{
    long x = i % s->C->nx, y = i / s->C->nx;
    return (y / s->ref_B) * s->ref_ntx + x / s->ref_B;
}

static int mx_ref_nty(const sim_t *s) { return (s->C->ny + s->ref_B - 1) / s->ref_B; }

static inline int64_t mx_kfull(const sim_t *s, int q, long i)
{
    int64_t v = s->k[q * s->n + i];
    return s->ref ? v + s->sig_cur[9 * mx_tile(s, i) + q] : v;
}

/* The RTL keeps sig in 20 bits. Count the
 * sig of a refresh that do not fit in [-2^19, 2^19 - 1] (SUMMARY sig_over20)
 * and the largest |sig| (sig_max). */
static void mx_ref_count(sim_t *s, long nt)
{
    for (long j = 0; j < 9 * nt; j++) {
        int64_t v = s->sig_nxt[j];
        if (v < -(1 << 19) || v > (1 << 19) - 1) s->sig_over20++;
        if (llabs(v) > s->sig_maxabs) s->sig_maxabs = llabs(v);
    }
}

/* sig_nxt after store t (t = 0: the initial state), from s->k and sig_cur */
static void mx_ref_update(sim_t *s, long t)
{
    const case_t *C = s->C;
    const lattice_t *L = s->L;
    long nt = (long)s->ref_ntx * ((C->ny + s->ref_B - 1) / s->ref_B);
    if (t % s->ref_K) { memcpy(s->sig_nxt, s->sig_cur, 9 * nt * sizeof(int32_t)); return; }
    if (s->ref == 2) {
        uint32_t st = lowbias32((uint32_t)(t / s->ref_K) * 0x2545f491U ^ 0x5bd1e995U);
        for (long j = 0; j < 9 * nt; j++)
            s->sig_nxt[j] = (int32_t)(lowbias32(st ^ (uint32_t)j) & 2047) - 1024;
        mx_ref_count(s, nt);
        return;
    }
    int64_t *S = calloc(4 * nt, sizeof(int64_t));
    for (long i = 0; i < s->n; i++) {
        if (C->solid[i]) continue;
        int64_t *a = &S[4 * mx_tile(s, i)];
        for (int q = 0; q < 9; q++) {
            int64_t k = mx_kfull(s, q, i);
            a[0] += A36[q] * k; a[1] += A36[q] * L->c[q][0] * k; a[2] += A36[q] * L->c[q][1] * k;
        }
        a[3]++;
    }
    for (long T = 0; T < nt; T++) {
        int64_t *a = &S[4 * T], nf = a[3];
        int32_t *sg = &s->sig_nxt[9 * T];
        if (!nf) { for (int q = 0; q < 9; q++) sg[q] = 0; continue; }
        int64_t D = a[0] / (36 * nf), Jx = a[1] / (36 * nf), Jy = a[2] / (36 * nf);
        for (int q = 0; q < 9; q++) {
            int64_t cj = L->c[q][0] * Jx + L->c[q][1] * Jy;
            sg[q] = (int32_t)(D + 3 * cj + ((9 * cj * cj - 3 * (Jx * Jx + Jy * Jy)) >> (s->E + 1)));
        }
    }
    free(S);
    mx_ref_count(s, nt);
}

/* hw_enc_round (mx/hw_ref.c, unchanged there) with an integer offset sig:
 * the same code on y - sig 2^F with the targets t - T(sig), so that the
 * result is hw_enc_round(g, t) - sig whenever both fit (the hardware
 * subtracts sig after the conversion to fixed point). Returns residuals. */
static int hw_enc_round_off(const float g[HW_Q], int E, int F, int NC, const int32_t t[3],
                            const uint32_t r[HW_Q], const int32_t sig[HW_Q], int32_t k[HW_Q])
{
    static const int CXH[HW_Q] = {0, 1, 0, -1, 0, 1, -1, -1, 1};
    static const int CYH[HW_Q] = {0, 0, 1, 0, -1, 1, 1, -1, -1};
    const int64_t one = (int64_t)1 << F, half = one >> 1;
    const int64_t lim = ((int64_t)1 << (HW_KBITS - 1)) - 1;
    const int64_t thr = (int64_t)floor(0.35 * (double)one + 0.5);
    const int64_t dm = ((int64_t)1 << (HW_DIFF_INT + F)) - 1;
#define CLAMPD(x) ((x) > dm ? dm : (x) < -dm ? -dm : (x))
    int64_t y[HW_Q], rn[5], alt[5], d[5], tt[3] = {t[0], t[1], t[2]};
    const double ylim = ldexp(1.0, HW_YI + F - 2);
    for (int q = 0; q < HW_Q; q++) {
        double y0 = floor(ldexp((double)g[q], E + F) + 0.5);
        if (y0 >= ylim || y0 <= -ylim) return 0;
        y[q] = (int64_t)y0 + (int64_t)(r[q] & (uint32_t)(one - 1)) - half - (int64_t)sig[q] * one;
        tt[0] -= A36[q] * (int64_t)sig[q];
        tt[1] -= A36[q] * CXH[q] * (int64_t)sig[q];
        tt[2] -= A36[q] * CYH[q] * (int64_t)sig[q];
    }
    int el[5], ne = 0;
    for (int q = 0; q < 5; q++) {
        int64_t fl = y[q] >> F;
        rn[q] = (y[q] + half) >> F;
        alt[q] = rn[q] == fl ? rn[q] + 1 : rn[q] - 1;
        int64_t fr = y[q] - fl * one;
        d[q] = fr > half ? fr - half : half - fr;
        if (d[q] < thr) el[ne++] = q;
    }
    for (int a = 1; a < ne; a++)
        for (int b = a; b > 0 && d[el[b]] < d[el[b - 1]]; b--) { int x = el[b]; el[b] = el[b - 1]; el[b - 1] = x; }
    int nc = ne < NC ? ne : NC, found = 0;
    int64_t best = INT64_MAX;
    for (int mask = 0; mask < (1 << nc); mask++) {
        int64_t kk[HW_Q], R0 = tt[0], R1 = tt[1], R2 = tt[2], cost = 0;
        for (int q = 0; q < 5; q++) kk[q] = rn[q];
        for (int j = 0; j < nc; j++) if (mask >> j & 1) kk[el[j]] = alt[el[j]];
        for (int q = 0; q < 5; q++) {
            R0 -= A36[q] * kk[q]; R1 -= A36[q] * CXH[q] * kk[q]; R2 -= A36[q] * CYH[q] * kk[q];
            int64_t e = A36[q] * (kk[q] * one - y[q]); e = CLAMPD(e);
            cost += e * e;
        }
        int64_t P = (R0 + R1) / 2, Qv = (R0 + R2) / 2, Rr = (R0 - R1) / 2;
        int64_t b[4] = {y[5], Qv * one - y[6], y[7] - (Rr - Qv) * one, P * one - y[8]};
        int64_t p = (b[0] + b[1] + b[2] + b[3] + 2 * one) >> (F + 2);
        for (int i = 0; i < 4; i++) { int64_t e = p * one - b[i]; e = CLAMPD(e); cost += e * e; }
        kk[5] = p; kk[6] = Qv - p; kk[7] = Rr - Qv + p; kk[8] = P - p;
        int ok = 1;
        for (int q = 0; q < HW_Q; q++) if (kk[q] > lim || kk[q] < -lim) ok = 0;
        if (ok && cost < best) {
            best = cost; found = 1;
            for (int q = 0; q < HW_Q; q++) k[q] = (int32_t)kk[q];
        }
    }
#undef CLAMPD
    return found;
}


static int64_t mx_force(uint64_t f18, uint32_t frac24)
{
    int64_t v = (int64_t)f18;
    return 2 * ((v >> 24) + (frac24 < (uint32_t)(v & 0xffffff) ? 1 : 0));
}


static void sim_step_mx(sim_t *s)
{
    const case_t *C = s->C;
    const lattice_t *L = s->L;
    const long n = s->n;
    g_cp = s->cp;
    long t = ++mx_t;
    for (int y = 0; y < C->ny; y++)
        for (int x = 0; x < C->nx; x++) {
            long i = IDX(C, x, y, 0);
            if (C->solid[i]) continue;
            int64_t kin[9], T[3] = {0, 0, 0};
            for (int q = 0; q < 9; q++) {
                int sx = (x - L->c[q][0] + C->nx) % C->nx;
                int sy = (y - L->c[q][1] + C->ny) % C->ny;
                long j = IDX(C, sx, sy, 0);
                kin[q] = C->solid[j] ? mx_kfull(s, L->opp[q], i) + s->mwk[q * n + j]
                                     : mx_kfull(s, q, j);
                T[0] += A36[q] * kin[q];
                T[1] += A36[q] * L->c[q][0] * kin[q];
                T[2] += A36[q] * L->c[q][1] * kin[q];
            }
            uint32_t rb[3], r[9];
            mx_rand(t, i, rb);
            for (int q = 0; q < 9; q++) r[q] = (rb[q / 4] >> (8 * (q % 4))) & 0xff;
            uint32_t frac = rb[2] >> 8;
            T[1] += mx_force(s->Fx18, frac);
            T[2] += mx_force(s->Fy18, frac);
            double g[QMAX], out[QMAX];
            for (int q = 0; q < 9; q++) g[q] = R(ldexp((double)kin[q], -s->E) * R(L->w[q]));
            collide(s, i, g, out);
            float gf[9];
            int32_t t3[3] = {(int32_t)T[0], (int32_t)T[1], (int32_t)T[2]}, kk[9];
            for (int q = 0; q < 9; q++) gf[q] = (float)R(out[q] * INVW[q]);
            static long dbg = -2;   /* LBM_MX_DEBUG=cell: the encoder inputs of that cell */
            if (dbg == -2) dbg = getenv("LBM_MX_DEBUG") ? atol(getenv("LBM_MX_DEBUG")) : -1;
            if (i == dbg) {
                printf("M cidx %ld kin", i);
                for (int q = 0; q < 9; q++) printf(" %lld", (long long)kin[q]);
                printf(" t %d %d %d g", t3[0], t3[1], t3[2]);
                for (int q = 0; q < 9; q++) { uint32_t u; memcpy(&u, &gf[q], 4); printf(" %08x", u); }
                printf(" r");
                for (int q = 8; q >= 0; q--) printf("%02x", r[q]);
                printf("\n");
            }
            const int32_t *sg = s->ref ? &s->sig_nxt[9 * mx_tile(s, i)] : NULL;
            if (!(sg ? hw_enc_round_off(gf, s->E, mx_F, mx_NC, t3, r, sg, kk)
                     : hw_enc_round(gf, s->E, mx_F, mx_NC, t3, r, kk))) {
                s->nfail++;   /* not encodable: keep the nearest integers (no conservation) */
                for (int q = 0; q < 9; q++) kk[q] = (int32_t)nearbyint(ldexp((double)gf[q], s->E)) - (sg ? sg[q] : 0);
            }
            s->wh[hw_width(kk)]++;
            for (int q = 0; q < 9; q++) s->kn[q * n + i] = kk[q];
        }
    int32_t *tk = s->k; s->k = s->kn; s->kn = tk;
    if (s->ref) {
        int32_t *ts = s->sig_cur; s->sig_cur = s->sig_nxt; s->sig_nxt = ts;   /* what s->k was stored with */
        mx_ref_update(s, t);
    }
}

static int64_t mx_mass(const sim_t *s)
{
    int64_t m = 0;
    for (long i = 0; i < s->n; i++)
        if (!s->C->solid[i])
            for (int q = 0; q < 9; q++) m += A36[q] * mx_kfull(s, q, i);
    return m;
}

static double mass(const sim_t *s)
{
    double m = 0;
    for (long i = 0; i < s->n; i++)
        if (!s->C->solid[i]) m += s->rho[i];
    return m;
}


/* ---------------------------------------------------------------- packing */
/* LBM_MX_PACK=1: storage mx with each row of
 * the lattice as one continuous bit stream, LSB first, cell after cell in x
 * order:
 *   fluid cell: the hw_pack word cut to its 4 + 9 w bits (tag = w - 4, then
 *               k_0..k_8 of w bits each);
 *   solid cell: tag 15 (reserved in CCS) and the wall id in 2 bits.
 * A row keeps a region of PACK_RB(nx) = ceil(166 nx / 256) beats (the worst
 * case) and uses the first ceil(bits / 256) of them: its length, kept in a
 * table of one entry per row. After every step the model packs each row of
 * the new lattice, unpacks it again and checks that the integers come back
 * unchanged; it counts the beats each step reads and writes. */
/* LBM_FP32_PACK=1: storage fp32, D2Q9,
 * with dense rows: every cell takes Q*32 + 1 = 289 bits, the nine FP32
 * words of its record (populations of a fluid cell, moving-wall terms of a
 * solid one) and the solid flag, LSB first, cell after cell in x order. All
 * rows have the same length, kept in the same table as for mx. */
static long pack_cw(const sim_t *s) { return s->mx ? HW_WORD_BITS : (long)s->L->Q * 32 + 1; }
#define PACK_RB(s) (((long)(s)->C->nx * pack_cw(s) + 255) / 256)
static int mx_pack = -1, fp32_pack = -1;
static struct {
    long steps, mismatch, max_beats;
    double beats, bits;        /* sums over the steps of the rows written */
    long beats0, last;         /* beats of the image before the first step, of the last one */
} pk;

/* n <= 32 bits at bit pos of b (the bits there must be zero) */
static void bput(uint64_t *b, long pos, int n, uint64_t v)
{
    v &= ((uint64_t)1 << n) - 1;
    int o = (int)(pos % 64);
    b[pos / 64] |= v << o;
    if (o + n > 64) b[pos / 64 + 1] |= v >> (64 - o);
}

static uint64_t bget(const uint64_t *b, long pos, int n)
{
    int o = (int)(pos % 64);
    uint64_t v = b[pos / 64] >> o;
    if (o + n > 64) v |= b[pos / 64 + 1] << (64 - o);
    return v & (((uint64_t)1 << n) - 1);
}

static int wall_id(const sim_t *s, long i)
{
    const double *uw = &s->C->uw[3 * i];
    return uw[0] != 0 || uw[1] != 0 || uw[2] != 0;
}

/* row y of the integers k into b (4 PACK_RB words of 64 bits, cleared by the
 * caller); returns the bits used */
static long pack_row(const sim_t *s, const int32_t *k, int y, uint64_t *b)
{
    const case_t *C = s->C;
    long pos = 0;
    for (int x = 0; x < C->nx; x++) {
        long i = IDX(C, x, y, 0);
        if (C->solid[i]) {
            bput(b, pos, 4, 15);
            bput(b, pos + 4, 2, (uint64_t)wall_id(s, i));
            pos += 6;
            continue;
        }
        int32_t kk[9];
        for (int q = 0; q < 9; q++) kk[q] = k[q * s->n + i];
        int w = hw_width(kk);
        bput(b, pos, 4, (uint64_t)(w - 4));
        for (int q = 0; q < 9; q++) bput(b, pos + 4 + q * w, w, (uint64_t)(uint32_t)kk[q] & (((uint64_t)1 << w) - 1));
        pos += 4 + 9 * w;
    }
    return pos;
}

/* the inverse: row y of b into k (fluid cells); returns the bits read, or -1
 * if a solid cell or its wall id does not match the case */
static long unpack_row(const sim_t *s, const uint64_t *b, int y, int32_t *k)
{
    const case_t *C = s->C;
    long pos = 0;
    for (int x = 0; x < C->nx; x++) {
        long i = IDX(C, x, y, 0);
        int tag = (int)bget(b, pos, 4);
        if (tag == 15) {
            if (!C->solid[i] || (int)bget(b, pos + 4, 2) != wall_id(s, i)) return -1;
            pos += 6;
            continue;
        }
        if (C->solid[i]) return -1;
        int w = tag + 4;
        for (int q = 0; q < 9; q++) {
            uint64_t v = bget(b, pos + 4 + q * w, w);
            k[q * s->n + i] = (int32_t)(v & ((uint64_t)1 << (w - 1)) ? (int64_t)v - ((int64_t)1 << w) : (int64_t)v);
        }
        pos += 4 + 9 * w;
    }
    return pos;
}

static uint32_t f32bits(double v);

/* storage fp32 (LBM_FP32_PACK): row y into b, 289 bits a cell; with
 * check, every word is read back and compared. Returns the bits used. */
static long pack_row_fp32(const sim_t *s, int y, uint64_t *b, int check)
{
    const case_t *C = s->C;
    const int Q = s->L->Q;
    long pos = 0;
    for (int x = 0; x < C->nx; x++) {
        long i = IDX(C, x, y, 0);
        const double *v = C->solid[i] ? s->mw : s->f;
        for (int q = 0; q < Q; q++) {
            uint32_t w = f32bits(v[q * s->n + i]);
            bput(b, pos + 32 * q, 32, w);
            if (check && bget(b, pos + 32 * q, 32) != w) { fprintf(stderr, "pack fp32: row %d cell %d\n", y, x); exit(2); }
        }
        bput(b, pos + 32 * Q, 1, C->solid[i] ? 1 : 0);
        pos += 32 * Q + 1;
    }
    return pos;
}

/* after a step of storage fp32 with LBM_FP32_PACK=1: every row has the
 * same length, so only the counts change */
static void pack_step_fp32(sim_t *s)
{
    long rb = PACK_RB(s), beats = rb * s->C->ny;
    if (pk.steps == 0) pk.beats0 = beats;
    pk.steps++;
    pk.last = beats;
    pk.max_beats = rb;
    pk.beats += beats;
    pk.bits += (double)s->n * pack_cw(s);
}

/* pack every row of s->k, unpack into s->kn and compare; beats per row in len
 * (may be NULL); returns the beats of the whole lattice */
static long pack_check(sim_t *s, long *len, double *bits)
{
    const case_t *C = s->C;
    const long RB = PACK_RB(s);
    uint64_t *b = malloc(RB * 4 * sizeof(uint64_t));
    long beats = 0;
    *bits = 0;
    memcpy(s->kn, s->k, 9 * s->n * sizeof(int32_t));
    for (int y = 0; y < C->ny; y++) {
        memset(b, 0, RB * 4 * sizeof(uint64_t));
        long nb = pack_row(s, s->k, y, b);
        long rb = (nb + 255) / 256;
        if (rb > RB) { fprintf(stderr, "pack: row %d needs %ld beats > %ld\n", y, rb, RB); exit(2); }
        if (unpack_row(s, b, y, s->kn) != nb) pk.mismatch++;
        if (len) len[y] = rb;
        if (rb > pk.max_beats) pk.max_beats = rb;
        beats += rb;
        *bits += nb;
    }
    if (memcmp(s->kn, s->k, 9 * s->n * sizeof(int32_t))) pk.mismatch++;
    free(b);
    return beats;
}

/* after a step of storage mx with LBM_MX_PACK=1 */
static void pack_step(sim_t *s)
{
    double bits;
    long beats = pack_check(s, NULL, &bits);
    pk.steps++;
    pk.last = beats;
    /* the next step reads the unpacked copy, so the run goes through the
     * packed image and not around it */
    int32_t *t = s->k; s->k = s->kn; s->kn = t;
    pk.beats += beats;
    pk.bits += bits;
}

static int pack_on(const sim_t *s)
{
    if (mx_pack < 0) mx_pack = getenv("LBM_MX_PACK") && atoi(getenv("LBM_MX_PACK"));
    if (fp32_pack < 0) fp32_pack = getenv("LBM_FP32_PACK") && atoi(getenv("LBM_FP32_PACK"));
    return s->mx ? mx_pack : fp32_pack && s->L->Q == 9 && s->C->nz == 1;
}

/* " pack_..." fields of the SUMMARY line. Bytes per update: the beats
 * read (the image before each step) plus those written, 32 bytes a beat,
 * over all cells (solid ones included, as the hardware updates them). */
static void pack_summary(const sim_t *s)
{
    if (!pack_on(s) || !pk.steps) return;
    double n = (double)s->n * pk.steps;
    double rd = pk.beats0 + pk.beats - pk.last;
    printf(" pack_mismatch=%ld pack_bits_per_cell=%.2f pack_bytes_per_update=%.2f pack_max_row_beats=%ld/%ld",
           pk.mismatch, pk.bits / n, 32.0 * (rd + pk.beats) / n, pk.max_beats, PACK_RB(s));
}

/* ---------------------------------------------------------------- export */
/* Memory image of a lattice as the hardware stores it: one record per cell
 * in x-fastest order, RW 32-bit words: the Q populations and a solid flag,
 * rounded up to whole 256-bit beats (16 words for D2Q9, 24 for D3Q19).
 * Fluid cell: words 0..Q-1 = populations (FP32 bits). Solid cell: words
 * 0..Q-1 = moving-wall term of direction q, bit 0 of word Q = 1. */
static int rec_words(const lattice_t *L) { return (L->Q * 32 + 1 + 255) / 256 * 8; }
/* Storage mx: one 256-bit beat per cell. Fluid: the packed cell word
 * (hw_pack, 166 bits) in bits 165..0, bit 255 = 0. Solid: bit 255 = 1 and
 * the wall id in bits 1..0 (0 at rest, 1 moving with the case's wall
 * velocity; its terms mwk1_q go in consts.txt). */
static int srec_words(const sim_t *s) { return s->mx ? 8 : rec_words(s->L); }

static uint32_t f32bits(double v)
{
    float f = (float)v;
    uint32_t b;
    memcpy(&b, &f, 4);
    return b;
}

/* LBM_MX_PACK=1: the image is ny row regions of PACK_RB(nx) beats (8 words
 * each), the row's stream in its first beats and zeros after; the lengths
 * in beats, one per row, go to PATH.len (text, one per line). */
static void export_packed(const sim_t *s, const char *path)
{
    const case_t *C = s->C;
    const long RB = PACK_RB(s);
    char lp[1100];
    snprintf(lp, sizeof lp, "%s.len", path);
    FILE *fp = fopen(path, "wb"), *fl = fopen(lp, "w");
    if (!fp || !fl) { perror(path); exit(1); }
    uint64_t *b = malloc(RB * 4 * sizeof(uint64_t));
    for (int y = 0; y < C->ny; y++) {
        memset(b, 0, RB * 4 * sizeof(uint64_t));
        long nb = s->mx ? pack_row(s, s->k, y, b) : pack_row_fp32(s, y, b, 1);
        fprintf(fl, "%ld\n", (nb + 255) / 256);
        for (long w = 0; w < RB * 8; w++) {
            uint32_t v = (uint32_t)(b[w / 2] >> (32 * (w % 2)));
            fwrite(&v, 4, 1, fp);
        }
    }
    free(b);
    fclose(fp);
    fclose(fl);
}

static void export_image(const sim_t *s, const char *path)
{
    if (pack_on(s)) { export_packed(s, path); return; }
    const int RW = srec_words(s), Q = s->L->Q;
    FILE *fp = fopen(path, "wb");
    if (!fp) { perror(path); exit(1); }
    uint32_t *rec = malloc(RW * 4);
    for (long i = 0; i < s->n; i++) {
        memset(rec, 0, RW * 4);
        if (s->mx) {
            if (s->C->solid[i]) {
                const double *uw = &s->C->uw[3 * i];
                rec[0] = uw[0] != 0 || uw[1] != 0 || uw[2] != 0;
                rec[7] = 1u << 31;
            } else {
                int32_t k[9];
                for (int q = 0; q < 9; q++) k[q] = s->k[q * s->n + i];
                hw_word_t wd = hw_pack(k);
                for (int w = 0; w < 6; w++) rec[w] = (uint32_t)(wd.w[w / 2] >> (32 * (w % 2)));
            }
        } else if (s->C->solid[i]) {
            for (int q = 0; q < Q; q++) rec[q] = f32bits(s->mw[q * s->n + i]);
            rec[Q] = 1;
        } else {
            for (int q = 0; q < Q; q++) rec[q] = f32bits(s->f[q * s->n + i]);
        }
        fwrite(rec, 4, RW, fp);
    }
    free(rec);
    fclose(fp);
}

static void export_consts(const sim_t *s, const char *path, long steps)
{
    FILE *fp = fopen(path, "w");
    if (!fp) { perror(path); exit(1); }
    const case_t *C = s->C;
    g_cp = s->cp;
    fprintf(fp, "nx %d\nny %d\nnz %d\nQ %d\nrecord_words %d\nshift %d\nsteps %ld\n",
            C->nx, C->ny, C->nz, s->L->Q, srec_words(s), s->shift, steps);
    if (pack_on(s)) fprintf(fp, "pack 1\nrow_beats %ld\n", PACK_RB(s));
    if (s->mx) {
                fprintf(fp, "mx 1\nE %d\nmxF %d\nmxNC %d\nstep0 %ld\nFx18 %lld\nFy18 %lld\n", s->E, mx_F, mx_NC,
                mx_t, (long long)s->Fx18, (long long)s->Fy18);
        long w1 = -1;             /* the moving wall (one velocity per case) */
        for (long i = 0; i < s->n; i++) {
            if (!C->solid[i]) continue;
            const double *uw = &C->uw[3 * i];
            if (uw[0] == 0 && uw[1] == 0 && uw[2] == 0) continue;
            if (w1 < 0) w1 = i;
            else if (memcmp(uw, &C->uw[3 * w1], 3 * sizeof(double))) { fprintf(stderr, "mx: more than one wall velocity\n"); exit(2); }
        }
        for (int q = 0; q < 9; q++) fprintf(fp, "mwk1_%d %d\n", q, w1 < 0 ? 0 : s->mwk[q * s->n + w1]);
        if (s->ref)     /* tile reference: sig.bin, see export_sig */
            fprintf(fp, "ref %d\nref_tile %d\nref_every %d\nref_tiles_x %d\nref_tiles_y %d\n", s->ref,
                    s->ref_B, s->ref_K, s->ref_ntx, mx_ref_nty(s));
    }
    fprintf(fp, "omega 0x%08x\ncs 0x%08x\n", f32bits(R(C->omega)), f32bits(R(1.0 - 0.5 * C->omega)));
    for (int k = 0; k < 3; k++)
        fprintf(fp, "halfF%d 0x%08x\nF%d 0x%08x\n", k, f32bits(s->halfF[k]), k, f32bits(s->Fc[k]));
    for (int q = 0; q < s->L->Q; q++)
        fprintf(fp, "cF%d 0x%08x\n", q, f32bits(s->cF[q]));
    fclose(fp);
}

/* Tile reference: sig.bin holds four
 * tables, in this order:
 *   1. sig_dec of the start state (the sig init.bin was written with),
 *   2. sig_enc of the start state (the sig the first store encodes with),
 *   3. sig_dec of the final state (final.bin was written with it),
 *   4. sig_enc of the final state (for the store after the last one).
 * A table is ref_tiles_x * ref_tiles_y tiles (consts.txt), tile (tx, ty) at
 * index ty * ref_tiles_x + tx (row-major, x fastest, as the cells), and a
 * tile is nine int32 little endian, q = 0..8 in the order of the D2Q9
 * lattice: 36 bytes per tile, no padding and no header. Every value fits
 * in 20 bits two's complement when the SUMMARY reports sig_over20=0; the
 * 32-bit words are sign-extended. The decode of a record of cell (x, y)
 * adds table sig_dec[tile(x / B, y / B)][q]. */

static void export_sig(const sim_t *s, FILE *fp)
{
    long nt = (long)s->ref_ntx * mx_ref_nty(s);
    if (fwrite(s->sig_cur, 4, 9 * nt, fp) != (size_t)(9 * nt) ||
        fwrite(s->sig_nxt, 4, 9 * nt, fp) != (size_t)(9 * nt)) { perror("sig.bin"); exit(1); }
}

/* LBM_IMPORT=DIR: start the test simulation from an exported image
 * instead of the initial state; mx storage only. LBM_IMPORT_IMAGE=final
 * (default) takes final.bin and tables 3-4 of sig.bin, with the first step
 * step0 + steps + 1; =init takes init.bin and tables 1-2, first step
 * step0 + 1. The image must be in the format of this run (packed or not,
 * the same E, F, NC, tile reference, B and refresh period). Only the stored
 * state is read: the integers k, the two tables of sig and the step
 * counter. */
static void import_image(sim_t *s, const char *dir)
{
    const case_t *C = s->C;
    const char *which = getenv("LBM_IMPORT_IMAGE") ? getenv("LBM_IMPORT_IMAGE") : "final";
    int fin = !strcmp(which, "final");
    if (!fin && strcmp(which, "init")) { fprintf(stderr, "LBM_IMPORT_IMAGE: init or final\n"); exit(2); }
    if (!s->mx) { fprintf(stderr, "LBM_IMPORT: storage mx only\n"); exit(2); }
    char path[1100], key[64], val[64];
    snprintf(path, sizeof path, "%s/consts.txt", dir);
    FILE *fp = fopen(path, "r");
    if (!fp) { perror(path); exit(2); }
    long nx = -1, ny = -1, E = -1, F = -1, NC = -1, step0 = -1, steps = -1, pack = 0, ref = 0, rB = 0, rK = 0;
    while (fscanf(fp, "%63s %63s", key, val) == 2) {
        long v = strtol(val, NULL, 0);
        if (!strcmp(key, "nx")) nx = v; else if (!strcmp(key, "ny")) ny = v;
        else if (!strcmp(key, "E")) E = v; else if (!strcmp(key, "mxF")) F = v;
        else if (!strcmp(key, "mxNC")) NC = v; else if (!strcmp(key, "step0")) step0 = v;
        else if (!strcmp(key, "steps")) steps = v; else if (!strcmp(key, "pack")) pack = v;
        else if (!strcmp(key, "ref")) ref = v; else if (!strcmp(key, "ref_tile")) rB = v;
        else if (!strcmp(key, "ref_every")) rK = v;
    }
    fclose(fp);
    if (nx != C->nx || ny != C->ny || C->nz != 1 || E != s->E || F != mx_F || NC != mx_NC ||
        pack != pack_on(s) || ref != s->ref || (ref && (rB != s->ref_B || rK != s->ref_K)) || step0 < 0 || steps < 0) {
        fprintf(stderr, "LBM_IMPORT: %s does not match this run\n", path);
        exit(2);
    }
    const char *img = fin ? "final.bin" : "init.bin";
    long bad = 0;
    if (pack) {
        const long RB = PACK_RB(s);
        uint64_t *b = read_bin(dir, img, RB * 32 * C->ny, 1);
        snprintf(path, sizeof path, "%s/%s.len", dir, img);
        FILE *fl = fopen(path, "r");
        if (!fl) { perror(path); exit(2); }
        for (int y = 0; y < C->ny; y++) {
            long len = -1;
            if (fscanf(fl, "%ld", &len) != 1) { fprintf(stderr, "%s: short\n", path); exit(2); }
            long nb = unpack_row(s, b + y * RB * 4, y, s->k);
            if (nb < 0 || (nb + 255) / 256 != len) bad++;
        }
        fclose(fl);
        free(b);
    } else {
        uint32_t *r = read_bin(dir, img, (size_t)s->n * 32, 1);
        for (long i = 0; i < s->n; i++) {
            const uint32_t *rec = r + 8 * i;
            int solid = rec[7] >> 31;
            if (solid != (C->solid[i] != 0)) { bad++; continue; }
            if (solid) { if ((int)(rec[0] & 3) != wall_id(s, i)) bad++; continue; }
            hw_word_t wd;
            for (int w = 0; w < 3; w++) wd.w[w] = (uint64_t)rec[2 * w] | (uint64_t)rec[2 * w + 1] << 32;
            int32_t k[9];
            hw_unpack(wd, k);
            for (int q = 0; q < 9; q++) s->k[q * s->n + i] = k[q];
        }
        free(r);
    }
    if (bad) { fprintf(stderr, "LBM_IMPORT: %s/%s: %ld rows or cells do not match the case\n", dir, img, bad); exit(2); }
    if (s->ref) {
        long nt = (long)s->ref_ntx * mx_ref_nty(s);
        int32_t *t = read_bin(dir, "sig.bin", 4 * 9 * nt * 4, 1);
        memcpy(s->sig_cur, t + (fin ? 2 : 0) * 9 * nt, 9 * nt * 4);
        memcpy(s->sig_nxt, t + (fin ? 3 : 1) * 9 * nt, 9 * nt * 4);
        free(t);
    }
    mx_t = step0 + (fin ? steps : 0);
}

/* ---------------------------------------------------------------- analysis */
static void errors(const sim_t *a, const sim_t *r, double *l2, double *mx)
{
    double num = 0, den = 0, emax = 0, umax = 0;
    for (long i = 0; i < a->n; i++) {
        if (a->C->solid[i]) continue;
        double e2 = 0, u2 = 0;
        for (int k = 0; k < 3; k++) {
            double d = a->u[3 * i + k] - r->u[3 * i + k];
            e2 += d * d;
            u2 += r->u[3 * i + k] * r->u[3 * i + k];
        }
        num += e2; den += u2;
        if (e2 > emax) emax = e2;
        if (u2 > umax) umax = u2;
    }
    *l2 = den > 0 ? sqrt(num / den) : NAN;
    *mx = umax > 0 ? sqrt(emax / umax) : NAN;
}

/* error of the reference against the analytical solution, where there is one */
static double analytic_error(const sim_t *r, long t)
{
    const case_t *C = r->C;
    double nu = nu_of(C->omega), H = C->ny - 2, num = 0, den = 0;
    if (C->kind == K_CAV || C->kind == K_CAV3 || C->kind == K_CYL) return NAN;
    for (int z = 0; z < C->nz; z++)
        for (int y = 0; y < C->ny; y++)
            for (int x = 0; x < C->nx; x++) {
                long i = IDX(C, x, y, z);
                if (C->solid[i]) continue;
                double ua[3] = {0, 0, 0};
                if (C->kind == K_POIS || C->kind == K_POIS3)
                    ua[0] = C->F[0] / (2 * nu) * (y - 0.5) * (H + 0.5 - y);
                else if (C->kind == K_COUE)
                    ua[0] = C->U0 * (y - 0.5) / H;
                else if (C->kind == K_TG) {
                    double k = 2 * M_PI / C->nx, d = exp(-2 * nu * k * k * t);
                    ua[0] = -C->U0 * d * cos(k * x) * sin(k * y);
                    ua[1] = C->U0 * d * sin(k * x) * cos(k * y);
                } else if (C->kind == K_TG3) {
                    double k = 2 * M_PI / C->nx, d = exp(-3 * nu * k * k * t);
                    ua[0] = C->U0 * d * sin(k * x) * cos(k * y) * cos(k * z);
                    ua[1] = -C->U0 * d * cos(k * x) * sin(k * y) * cos(k * z);
                }
                for (int k = 0; k < 3; k++) {
                    double d = r->u[3 * i + k] - ua[k];
                    num += d * d;
                    den += ua[k] * ua[k];
                }
            }
    return sqrt(num / den);
}

/* Period and half peak-to-peak amplitude over the second half of a signal.
 * Upward crossings use hysteresis (below m - a/3, then above m + a/3) so
 * that rounding noise near the mean does not add crossings. */
static void wave(const double *v, long n, double *per, double *amp)
{
    long h = n / 2;
    double m = 0, lo = 1e300, hi = -1e300;
    for (long k = h; k < n; k++) { m += v[k]; if (v[k] < lo) lo = v[k]; if (v[k] > hi) hi = v[k]; }
    m /= (n - h);
    *amp = (hi - lo) / 2;
    double band = *amp / 3, first = -1, last = -1;
    int cnt = 0, armed = 0;
    for (long k = h + 1; k < n; k++) {
        if (v[k] < m - band) armed = 1;
        if (armed && v[k - 1] < m + band && v[k] >= m + band) {
            double t = (k - 1) + (m + band - v[k - 1]) / (v[k] - v[k - 1]);
            if (first < 0) first = t;
            last = t;
            cnt++;
            armed = 0;
        }
    }
    *per = cnt > 1 ? (last - first) / (cnt - 1) : NAN;
}

/* LBM_OUT=DIR: snapshots and probe of the test run in the format of
 * error_control (compare.py): DIR/fields/iter_XXXXXXXX/{rho_final_validation,
 * ux_final,uy_final}.csv every LBM_FIELDS_EVERY steps (rows y, columns x,
 * 0 on solid cells) and DIR/probe.csv (iter,ux,uy) every LBM_PROBE_EVERY
 * steps. u is the velocity of the collision (with half the body force). */
static void write_snapshot(const sim_t *s, const char *out, long it)
{
    const case_t *C = s->C;
    char d[1024], path[1100];
    snprintf(d, sizeof d, "%s/fields", out); mkdir(d, 0777);
    snprintf(d, sizeof d, "%s/fields/iter_%08ld", out, it); mkdir(d, 0777);
    const char *names[3] = {"rho_final_validation.csv", "ux_final.csv", "uy_final.csv"};
    for (int w = 0; w < 3; w++) {
        snprintf(path, sizeof path, "%s/%s", d, names[w]);
        FILE *fp = fopen(path, "w");
        if (!fp) { perror(path); exit(1); }
        for (int y = 0; y < C->ny; y++) {
            for (int x = 0; x < C->nx; x++) {
                long i = IDX(C, x, y, 0);
                double v = C->solid[i] ? 0.0 : w == 0 ? s->rho[i] : s->u[3 * i + w - 1];
                fprintf(fp, "%.17g%s", v, x + 1 < C->nx ? "," : "");
            }
            fputc('\n', fp);
        }
        fclose(fp);
    }
}

static void step(sim_t *s)
{
    if (!s->mx) {
        sim_step(s);
        if (pack_on(s)) pack_step_fp32(s);
        return;
    }
    if (pack_on(s) && pk.steps == 0) {
        double b0;
        pk.beats0 = pack_check(s, NULL, &b0);
    }
    sim_step_mx(s);
    if (pack_on(s)) pack_step(s);
}

int main(int argc, char **argv)
{
    if (argc < 4) {
        fprintf(stderr, "usage: %s CASE STORAGE SHIFT [COMPUTE] [STEPS]\n", argv[0]);
        return 2;
    }
    case_t C;
    setup_case(&C, argv[1]);
    if (getenv("LBM_SETUP")) load_setup(&C, getenv("LBM_SETUP"));
    const fmt_t *st = find_fmt(argv[2]);
    int shift = atoi(argv[3]);
    const fmt_t *cp = find_fmt(argc > 4 ? argv[4] : "fp32");
    if (argc > 5) C.steps = atol(argv[5]);
    lattice_t L;
    if (C.d3) make_d3q19(&L); else make_d2q9(&L);
    finish_lattice(&L);

    sim_t ref, tst;
    const fmt_t *f64 = find_fmt("fp64");
    sim_init(&ref, &C, &L, f64, f64, shift);
    sim_init(&tst, &C, &L, st, cp, shift);
    const char *exp_dir = getenv("LBM_EXPORT");
    if (getenv("LBM_IMPORT")) {
        if (!exp_dir && !getenv("LBM_OUT")) { fprintf(stderr, "LBM_IMPORT: with LBM_EXPORT or LBM_OUT only\n"); return 2; }
        import_image(&tst, getenv("LBM_IMPORT"));
    }
    if (exp_dir) {
        /* export mode: the test simulation only, images before and after */
        char path[1024];
        /* LBM_EXPORT_FROM=k: start the exported run from step k */
        long from = getenv("LBM_EXPORT_FROM") ? atol(getenv("LBM_EXPORT_FROM")) : 0;
        for (long t = 1; t <= from; t++) step(&tst);
        snprintf(path, sizeof path, "%s/init.bin", exp_dir); export_image(&tst, path);
        snprintf(path, sizeof path, "%s/consts.txt", exp_dir); export_consts(&tst, path, C.steps);
        FILE *sf = NULL;
        if (tst.ref) {      /* tables 1-2 now, 3-4 after the run (export_sig) */
            snprintf(path, sizeof path, "%s/sig.bin", exp_dir);
            if (!(sf = fopen(path, "wb"))) { perror(path); return 1; }
            export_sig(&tst, sf);
        }
        for (long t = 1; t <= C.steps; t++) step(&tst);
        snprintf(path, sizeof path, "%s/final.bin", exp_dir); export_image(&tst, path);
        if (sf) { export_sig(&tst, sf); fclose(sf); }
        printf("exported %s after %ld steps", exp_dir, C.steps);
        if (tst.ref) printf(" mx_ref=%d sig_over20=%ld sig_max=%lld enc_fail=%ld", tst.ref, tst.sig_over20,
                            (long long)tst.sig_maxabs, tst.nfail);
        printf("\n");
        return 0;
    }
    const char *out = getenv("LBM_OUT");
    if (out) {
        /* error_control run: the test simulation only */
        long fe = getenv("LBM_FIELDS_EVERY") ? atol(getenv("LBM_FIELDS_EVERY")) : C.steps / 20;
        long pe = getenv("LBM_PROBE_EVERY") ? atol(getenv("LBM_PROBE_EVERY")) : 10;
        mkdir(out, 0777);
        FILE *probe = NULL;
        char p[1100];
        if (C.has_probe) {
            snprintf(p, sizeof p, "%s/probe.csv", out);
            probe = fopen(p, "w");
            fprintf(probe, "iter,ux,uy\n");
        }
        int64_t mi = tst.mx ? mx_mass(&tst) : 0;
        for (long t = 1; t <= C.steps; t++) {
            step(&tst);
            if (fe > 0 && t % fe == 0) write_snapshot(&tst, out, t);
            if (probe && t % pe == 0) {
                long i = IDX(&C, C.probe[0], C.probe[1], 0);
                fprintf(probe, "%ld,%.17g,%.17g\n", t, tst.u[3 * i], tst.u[3 * i + 1]);
            }
        }
        if (probe) fclose(probe);
        printf("SUMMARY case=%s storage=%s compute=%s shift=%d nx=%d ny=%d steps=%ld",
               C.name, st->name, cp->name, shift, C.nx, C.ny, C.steps);
        if (tst.mx) {
            double wb = 0, nc = 0;
            for (int w = 0; w <= HW_KBITS; w++) { wb += (double)w * tst.wh[w]; nc += tst.wh[w]; }
            printf(" mx_E=%d mass_int_drift=%lld enc_fail=%ld mx_ref=%d ref_tile=%d ref_every=%d"
                   " mean_width=%.4f bits_per_pop=%.4f", tst.E,
                   (long long)(mx_mass(&tst) - mi), tst.nfail, tst.ref, tst.ref_B, tst.ref_K,
                   nc ? wb / nc : 0, nc ? (4 + 9 * wb / nc) / 9 : 0);
            if (tst.ref) printf(" sig_over20=%ld sig_max=%lld", tst.sig_over20, (long long)tst.sig_maxabs);
        }
        pack_summary(&tst);
        printf("\n");
        return 0;
    }
    double m0r = mass(&ref), m0t = mass(&tst);
    int64_t mi0 = tst.mx ? mx_mass(&tst) : 0;
    long every = C.steps / 20 > 0 ? C.steps / 20 : 1;
    double *pr = NULL, *pt = NULL;
    if (C.has_probe) {
        pr = malloc(C.steps * sizeof(double));
        pt = malloc(C.steps * sizeof(double));
    }
    printf("# case %s lattice D%dQ%d %dx%dx%d omega %.6f nu %.6f F %.4e steps %ld\n",
           C.name, L.d, L.Q, C.nx, C.ny, C.nz, C.omega, nu_of(C.omega), C.F[0], C.steps);
    printf("# storage %s (%d bits) compute %s shift %d\n", st->name, st->bits, cp->name, shift);
    printf("# step e_u_l2 e_u_max mass_drift_ref mass_drift_test e_ref_analytic\n");
    double l2 = 0, mx = 0, l2max = 0;
    for (long t = 1; t <= C.steps; t++) {
        sim_step(&ref);
        step(&tst);
        if (C.has_probe) {
            long p = IDX(&C, C.probe[0], C.probe[1], 0);
            pr[t - 1] = ref.u[3 * p + 1];
            pt[t - 1] = tst.u[3 * p + 1];
        }
        if (t % every == 0 || t == C.steps) {
            errors(&tst, &ref, &l2, &mx);
            if (l2 > l2max) l2max = l2;
            printf("%ld %.4e %.4e %.3e %.3e %.4e\n", t, l2, mx,
                   (mass(&ref) - m0r) / m0r, (mass(&tst) - m0t) / m0t,
                   analytic_error(&ref, t));
            fflush(stdout);
        }
    }
    printf("SUMMARY case=%s storage=%s compute=%s shift=%d bits=%d e_u_l2_final=%.4e e_u_l2_max=%.4e e_u_max_final=%.4e e_ref_analytic=%.4e mass_drift_test=%.3e",
           C.name, st->name, cp->name, shift, st->bits, l2, l2max, mx,
           analytic_error(&ref, C.steps), (mass(&tst) - m0t) / m0t);
    if (tst.mx) {
        double wb = 0, nc = 0;
        for (int w = 0; w <= HW_KBITS; w++) { wb += (double)w * tst.wh[w]; nc += tst.wh[w]; }
        printf(" mx_E=%d mx_F=%d mx_NC=%d mass_int_drift=%lld enc_fail=%ld mean_width=%.3f",
               tst.E, mx_F, mx_NC, (long long)(mx_mass(&tst) - mi0), tst.nfail, nc ? wb / nc : 0);
        if (tst.ref) printf(" mx_ref=%d sig_over20=%ld sig_max=%lld", tst.ref, tst.sig_over20, (long long)tst.sig_maxabs);
    }
    if (C.has_probe) {
        double pa, aa, pb, ab;
        wave(pr, C.steps, &pa, &aa);
        wave(pt, C.steps, &pb, &ab);
        if (getenv("LBM_PROBE_OUT")) {
            FILE *pf = fopen(getenv("LBM_PROBE_OUT"), "w");
            if (pf) {
                fprintf(pf, "step,uy_ref,uy_test\n");
                for (long k = 0; k < C.steps; k++)
                    fprintf(pf, "%ld,%.9e,%.9e\n", k + 1, pr[k], pt[k]);
                fclose(pf);
            }
        }
        printf(" period_ref=%.2f period_test=%.2f amp_ref=%.4e amp_test=%.4e e_period=%.3e e_amp=%.3e",
               pa, pb, aa, ab, fabs(pb - pa) / pa, fabs(ab - aa) / aa);
    }
    pack_summary(&tst);
    printf("\n");
    return 0;
}
