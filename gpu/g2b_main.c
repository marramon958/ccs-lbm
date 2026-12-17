/*
 * g2b_main.c: the six test flows with the GPU cell-block step (g2b_e0.cu)
 * against lbm_mx's FP64 reference.
 *
 *   g2b CASE OUTDIR [--fast] [--E e] [--seed s]
 *       run the case on the GPU; OUTDIR/m2.csv (iter, e_u_l2, ..., mass
 *       drift, encoder counters) and probe.csv / probe_ref.csv for the
 *       wakes, in the format of lbm_mx --store, for gpu/g2_eval.py
 *   --inplace: one lattice in place (Esoteric-Pull), every cell in 16 bits
 *      ; without it two lattices, obstacles in double
 *   --fastk (with --fast --inplace): the fast in-place kernel, the
 *       same bits as the in-place kernel
 *   --rng1: target draws from the dither hashes: a
 *       different random stream from lbm_mx's
 *   --fint (with --fast; implies --rng1): the body force in integers, a
 *       different rounding of the force
 *   --psr (with --fast): plain stochastic rounding on the common step per
 *       population, k = 12 (E one more than the design point unless --E),
 *       no targets
 *   --psr-k11: the same at the design point's E (k = 11)
 *   --enc32 (with --fint): the encoder and the targets in FP32/int32, same
 *       bits as --fint
 *   --spec (with --psr, or --fint --enc32 --h3): pass 1 of the fast kernel
 *     compiled for that mode only, with the scalings by 2^E folded into
 *     constants (same bits); --hkey and --fma imply it
 *   --hkey (fast kernel): the three inner hashes of each random number,
 *     which depend on seed, step and draw only, computed once per step on
 *     the host (same bits). On by default with --fastk and
 *     --psr or --fint --enc32 --h3; --no-hkey turns it off
 *   --fma (with --psr, or --fint --enc32 --h3): the FP32 collision with
 *     explicit FMA and one reciprocal, on the host and the GPU (changes
 *     the bits)
 *   --pw W (fast kernel, with --psr or --fint --enc32 --h3): the in-place
 *     lattice in fields of W bits (12..16) packed per warp, values outside
 *     W bits as escapes in a hash table (same bits)
 *   --esc-cap L (with --pw): 2^L entries per escape table (default:
 *     about 9 nx ny / 2^(W-8), at least 2^16)
 *   --h3 (with --fint): three hashes per encoder attempt instead of nine
 *       (changes the random stream)
 *   --steps N (run): number of steps instead of the case's
 *   g2b CASE OUTDIR --check N [--fast] [--inplace] [--fastk] [--rng1] [--fint] [--psr]
 *       N steps three ways and bit comparisons:
 *       (1) lbm_mx's step_m3 (design point) against the host emulation
 *           of g2b_e0.cu fed with lbm_mx's own mxq random stream (REF only);
 *       (2) the host emulation with the GPU hash against the GPU, every step.
 *
 *   g2b CASE - --bench R [RX] [--steps N] [--fast] [--inplace] [--fastk]
 *       timing: the case scaled by R (fluid width and length, walls
 *       of one cell, cylinders scaled; Poiseuille and Couette: length x RX
 *       instead), same lattice velocity and omega (body force / R^2);
 *       10 warm-up steps, then --reps (3) windows of N timed steps (default
 *       1000), forced flags not written; one CSV line per window.
 *       Couette and the cavity start from a moving state (see bench()).
 *
 * lbm_mx.c is included unchanged (read only). Design point:
 * --m3 cons2 --step E --dither --hw 0:8, widths 4..18, E = round(11 - log2 U)
 * (18 for Poiseuille, Couette, Taylor-Green; 14 cavity; 15 cylinders).
 */
#include <sys/time.h>
#include "g2b_e0.h"

#define main lbm_mx_main
#include "../lbm_mx.c"
#undef main

static const int HW_F = 8;

static double uni_mxq(void *st) { return mxq_uniform((uint64_t *)st); }

static int default_E(const char *c)
{
    if (!strcmp(c, "cavity")) return 14;
    if (!strcmp(c, "cyl1") || !strcmp(c, "cyl2")) return 15;
    return 18;
}

/* run_m3's set-up: the reference R, the scheme's lattice L (G = h / w) and
   its state M, the initial store and the force of step 1 */
static void setup(const case_t *c, int E, m3_t *M, lat_t *R, lat_t *L)
{
    memset(M, 0, sizeof *M);
    M->dither = 1; M->hw_nc = 0; M->hw_f = HW_F;
    M->wsel = 1; M->dexp = E; M->wmin = 4; M->wstep = 1; M->wmax = 18;
    M->m = 16; M->cons = 2; M->rnd = MXQ_RNE;
    M->rng = 0x9E3779B97F4A7C15ULL;
    M->e = mxq_int(16);
    init(c, R);
    init(c, L);
    int n = L->nx * L->ny;
    M->forced = calloc(n, 1);
    const double Fd = dyadic(c->force);
    for (int i = 0; i < n; i++) {
        double *g = &L->f[i * Q];
        for (int q = 0; q < Q; q++) g[q] = (g[q] - W[q]) / W[q];
        if (L->obst[i]) continue;
        if (Fd != 0.0 && force_ok(g, Fd)) { apply_force(g, Fd); M->forced[i] = 1; }
        store_cell_m3(M, g, 0, NULL, 0);
    }
}

static int g_inplace, g_fastk, g_rng1, g_fint, g_psr, g_k11, g_enc32, g_h3, g_hkey = -1, g_fma, g_spec, g_pw, g_esc;

static g2b_geom_t geom(const case_t *c, const lat_t *L, int E, int fast, uint32_t seed)
{
    g2b_geom_t g;
    memset(&g, 0, sizeof g);
    g.nx = L->nx; g.ny = L->ny; g.E = E; g.F = HW_F; g.top_moving = c->top_moving; g.fast = fast;
    g.om = (float)c->omega; g.Fd = dyadic(c->force); g.Dw = dyadic(6.0 * c->top_ux);
    g.seed = seed; g.obst = L->obst; g.dead = L->dead; g.inplace = g_inplace; g.fastk = g_fastk; g.rng1 = g_rng1;
    g.fint = g_fint; g.psr = g_psr; g.enc32 = g_enc32; g.h3 = g_h3; g.hkey = g_hkey;
    if (g_fint || g_psr) {                            /* Fd 2^(E+F) = fd_i + fd_f 2^-24 */
        double D = ldexp(g.Fd, E + HW_F), fl = floor(D);
        double fr = floor((D - fl) * 16777216.0 + 0.5);
        if (fr >= 16777216.0) { fl += 1; fr = 0; }
        g.fd_i = (int32_t)fl; g.fd_f = (uint32_t)fr; g.fdf = (float)g.Fd;
    }
    g.fma = g_fma; g.spec = g_spec; g.pw = g_pw; g.esc_log2 = g_esc;
    g2b_set_consts(&g);
    return g;
}

/* values that differ; with z, also the bit differences that are only the
   sign of a zero (16-bit integer storage has no -0; lbm_mx's initial store
   can give k = -0.0) are counted in *z instead */
static long ndiff(const double *a, const double *b, long n, long *z)
{
    long d = 0;
    for (long i = 0; i < n; i++)
        if (memcmp(&a[i], &b[i], sizeof(double))) {
            if (z && a[i] == 0.0 && b[i] == 0.0) (*z)++;
            else d++;
        }
    return d;
}

static int check(const case_t *c, int E, int fast, uint32_t seed, int N)
{
    m3_t M;
    lat_t R, L;
    setup(c, E, &M, &R, &L);
    int n = L.nx * L.ny;
    g2b_geom_t g = geom(c, &L, E, fast, seed);
    size_t sz = sizeof(double) * n * Q;
    double *G0 = malloc(sz), *Gb = malloc(sz), *Gc = malloc(sz), *Gd = malloc(sz), *Gn = malloc(sz);
    unsigned char *f0 = malloc(n), *fb = malloc(n), *fc = malloc(n), *fd = malloc(n);
    memcpy(G0, L.f, sz); memcpy(f0, M.forced, n);
    long cnt[G2B_NCNT] = {0}, cntd[G2B_NCNT];
    int bad = 0;
    if (!fast && !g_rng1) { /* (1) lbm_mx step_m3 vs host emulation with the mxq stream */
        uint64_t rng = M.rng;
        long dmax = 0, fmax = 0;
        memcpy(Gb, G0, sz);
        for (int it = 1; it <= N; it++) {
            step_m3(c, &L, &M);
            g2b_host_step(&g, Gb, Gn, fb, (uint32_t)it, uni_mxq, &rng, cnt);
            long d = ndiff(L.f, Gb, (long)n * Q, NULL), df = 0;
            for (int i = 0; i < n; i++) df += !L.obst[i] && fb[i] != M.forced[i];
            if (d > dmax) dmax = d;
            if (df > fmax) fmax = df;
        }
        printf("check %-12s lbm_mx vs host (mxq stream): %d steps, %ld of %ld values differ (worst step), "
               "forced flags %ld, rng %s\n", c->name, N, dmax, (long)n * Q, fmax, rng == M.rng ? "in step" : "OUT OF STEP");
        bad |= dmax || fmax || rng != M.rng;
    }
    /* (2) host emulation with the hash vs GPU, every step */
    char slowbuf[100];
    long nfluid = 0;
    for (int i = 0; i < n; i++) nfluid += !L.obst[i];
    memcpy(Gc, G0, sz); memcpy(fc, f0, n);
    if (!g2b_gpu_init(&g, G0, f0)) return 1;
    long dmax = 0, fmax = 0, zmax = 0;
    memset(cnt, 0, sizeof cnt);
    for (int it = 1; it <= N; it++) {
        g2b_host_step(&g, Gc, Gn, fc, (uint32_t)it, NULL, NULL, cnt);
        g2b_gpu_steps((uint32_t)it, 1);
        g2b_gpu_get(Gd, fd, cntd);
        long z = 0, d = ndiff(Gc, Gd, (long)n * Q, &z), df = 0;
        if (z > zmax) zmax = z;
        for (int i = 0; i < n; i++) df += fc[i] != fd[i];
        if (d > dmax) dmax = d;
        if (df > fmax) fmax = df;
        for (long j = 0, shown = 0; j < (long)n * Q && shown < 4 && getenv("G2B_SHOW"); j++)
            if (Gc[j] != Gd[j]) {
                int i = (int)(j / Q);
                printf("  step %d cell %d (x %d y %d) q %ld obst %d dead %d: host %.17g gpu %.17g\n", it, i, i % L.nx,
                       i / L.nx, j % Q, L.obst[i], L.dead[j], Gc[j], Gd[j]);
                shown++;
            }
    }
    printf("check %-12s %s host vs GPU%s%s%s (hash): %d steps, %ld of %ld values differ (worst step), signed zeros %ld, "
           "forced flags %ld; GPU counters fail %ld clamp %ld shift %ld offgrid %ld (host %ld %ld %ld %ld)%s\n",
           c->name, fast ? "FAST" : "REF ", g_inplace ? (g_fastk ? (g_psr ? " in place, fast kernel, psr" : g_fint ? " in place, fast kernel, fint" : g_rng1 ? " in place, fast kernel, rng1" : " in place, fast kernel") : (g_psr ? " in place, psr" : g_fint ? " in place, fint" : g_rng1 ? " in place, rng1" : " in place")) : g_psr ? ", psr" : g_fint ? ", fint" : g_rng1 ? ", rng1" : "", g_h3 ? (g_enc32 ? ", enc32, h3" : ", h3") : g_enc32 ? ", enc32" : "", g_hkey ? (g_fma ? ", hkey, fma" : ", hkey") : g_fma ? ", fma" : g_spec ? ", spec" : "", N, dmax,
           (long)n * Q, zmax, fmax, cntd[0], cntd[1], cntd[2], cntd[3], cnt[0], cnt[1], cnt[2], cnt[3],
           g_fastk ? (snprintf(slowbuf, sizeof slowbuf, "; general path %ld of %ld fluid updates", cntd[G2B_SLOW], nfluid * N), slowbuf) : "");
    if (g_pw) printf("  packed %d bits: %ld values stored as escapes in %d steps, escape errors %ld\n", g_pw, cntd[G2B_ESC], N, cntd[G2B_EERR]);
    bad |= dmax || fmax || (g_pw && cntd[G2B_EERR]);
    return bad;
}

static void totals(const lat_t *L, const double *G, int ref, double *buf, double tot[3])
{
    int n = L->nx * L->ny;
    for (int d = 0; d < 3; d++) {
        for (int i = 0; i < n * Q; i++) {
            int q = i % Q;
            double g = ref ? (L->f[i] - W[q]) / W[q] : G[i];
            buf[i] = A36[q] * g * (d == 0 ? 1 : d == 1 ? CX[q] : CY[q]);
        }
        tot[d] = sum_acc(buf, (long)n * Q);
    }
}

static int run(const case_t *c, const char *out, int E, int fast, uint32_t seed)
{
    m3_t M;
    lat_t R, L;
    setup(c, E, &M, &R, &L);
    int n = L.nx * L.ny;
    g2b_geom_t g = geom(c, &L, E, fast, seed);
    const double Fd = g.Fd;
    double *G = malloc(sizeof(double) * n * Q), *buf = malloc(sizeof(double) * n * Q);
    unsigned char *forced = malloc(n);
    memcpy(G, L.f, sizeof(double) * n * Q);
    if (!g2b_gpu_init(&g, G, M.forced)) return 1;
    double *hoff = NULL;                    /* diagnostic: per (row, q) mean of the initial k, rounded */
    if (getenv("G2B_HIST") && atoi(getenv("G2B_HIST")) == 2) {
        hoff = calloc((size_t)L.ny * Q, sizeof(double));
        for (int y = 0; y < L.ny; y++)
            for (int q = 0; q < Q; q++) {
                double m = 0;
                for (int x = 0; x < L.nx; x++) m += ldexp(G[(y * L.nx + x) * Q + q], E);
                hoff[y * Q + q] = nearbyint(m / L.nx);
            }
    }
    mkdir(out, 0755);
    char p[1200];
    snprintf(p, sizeof p, "%s/m2.csv", out);
    FILE *fo = fopen(p, "w");
    if (!fo) { perror(p); return 1; }
    fprintf(fo, "iter,e_u_l2,e_u_max,e_rho_max,mass_drift,mass_drift_ref,jx_drift,jy_drift,fail,clamp,shift,offgrid\n");
    FILE *pr = NULL, *pm = NULL;
    if (c->probe_x >= 0) {
        snprintf(p, sizeof p, "%s/probe_ref.csv", out); pr = fopen(p, "w");
        snprintf(p, sizeof p, "%s/probe.csv", out); pm = fopen(p, "w");
        fprintf(pr, "iter,ux,uy\n"); fprintf(pm, "iter,ux,uy\n");
    }
    double tot0[3], tot0r[3], tot[3], totr[3];
    totals(&L, G, 0, buf, tot0);
    totals(&R, NULL, 1, buf, tot0r);
    int every = c->steps / 20;
    long cnt[G2B_NCNT] = {0};
    for (int it = 1; it <= c->steps; it++) {
        g2b_gpu_steps((uint32_t)it, 1);         /* asynchronous; the reference runs meanwhile */
        step(c, &R);
        if (pm && it % 10 == 0) {
            int i = c->probe_y * L.nx + c->probe_x;
            double r, ux, uy, G9[9];
            unsigned char fo1;
            moments(&R.f[i * Q], &r, &ux, &uy);
            fprintf(pr, "%d,%.17g,%.17g\n", it, ux, uy);
            g2b_gpu_get_cell(i, G9, &fo1);
            mom_g(G9, fo1, Fd, &r, &ux, &uy);
            fprintf(pm, "%d,%.17g,%.17g\n", it, ux, uy);
        }
        if (it % every == 0 || it == c->steps) {
            g2b_gpu_get(G, forced, cnt);
            double num = 0, den = 0, dmax = 0, umax = 0, drho = 0, rho0 = 0;
            int nf = 0;
            for (int i = 0; i < n; i++) {
                if (L.obst[i]) continue;
                double r0, ux0, uy0, r1, ux1, uy1;
                moments(&R.f[i * Q], &r0, &ux0, &uy0);
                mom_g(&G[i * Q], forced[i], Fd, &r1, &ux1, &uy1);
                double e2 = (ux1 - ux0) * (ux1 - ux0) + (uy1 - uy0) * (uy1 - uy0);
                double u2 = ux0 * ux0 + uy0 * uy0;
                num += e2; den += u2;
                if (e2 > dmax) dmax = e2;
                if (u2 > umax) umax = u2;
                if (fabs(r1 - r0) > drho) drho = fabs(r1 - r0);
                rho0 += r0; nf++;
            }
            rho0 /= nf;
            totals(&L, G, 0, buf, tot);
            totals(&R, NULL, 1, buf, totr);
            fprintf(fo, "%d,%.4e,%.4e,%.4e,%.6e,%.6e,%.6e,%.6e,%ld,%ld,%ld,%ld\n", it,
                    den > 0 ? sqrt(num / den) : 0.0, umax > 0 ? sqrt(dmax / umax) : 0.0, drho / rho0,
                    (tot[0] - tot0[0]) / 36, (totr[0] - tot0r[0]) / 36,
                    (tot[1] - tot0[1]) / 36, (tot[2] - tot0[2]) / 36, cnt[0], cnt[1], cnt[2], cnt[3]);
            fflush(fo);
            if (!isfinite(num)) { fprintf(stderr, "diverged at %d\n", it); break; }
        }
    }
    fclose(fo);
    if (pr) { fclose(pr); fclose(pm); }
    if (getenv("G2B_HIST")) {               /* width each stored value needs, per direction, at the end */
        long h[Q][18];
        memset(h, 0, sizeof h);
        for (int i = 0; i < n; i++)
            for (int q = 0; q < Q; q++) {
                double k = fabs(ldexp(G[i * Q + q], E) - (hoff ? hoff[(i / L.nx) * Q + q] : 0.0));
                int w = 1;
                while (w < 17 && k >= ldexp(1.0, w - 1)) w++;
                h[q][w]++;
            }
        for (int q = 0; q < Q; q++) {
            printf("width q%d:", q);
            for (int w = 10; w <= 16; w++) {
                long m = 0;
                for (int v = w + 1; v < 18; v++) m += h[q][v];
                printf(" >%d %.2e", w, (double)m / n);
            }
            printf("\n");
        }
    }
    printf("%s g2b %s%s E=%d on %s done: fail %ld clamp %ld shift %ld offgrid %ld", c->name, fast ? "FAST" : "REF",
           g_inplace ? " in place" : "", E, g2b_gpu_name(), cnt[0], cnt[1], cnt[2], cnt[3]);
    if (g_pw) printf(" escapes %ld escape errors %ld (%d bits)", cnt[G2B_ESC], cnt[G2B_EERR], g_pw);
    printf("\n");
    return 0;
}

/* the case scaled by r (and rx along x for the channels) */
static void scale_case(case_t *c, int r, int rx)
{
    if (c->kind == 1) { c->nx *= r; c->ny *= r; return; }       /* Taylor-Green */
    double h = c->ny - 2;
    c->force /= (double)r * r;
    if (c->top_moving == 2) { c->nx = c->ny = (int)h * r + 2; return; }   /* cavity */
    c->ny = (int)h * r + 2;
    if (!c->ncyl) { c->nx *= rx; return; }                    /* Poiseuille, Couette */
    c->nx *= r;
    for (int k = 0; k < c->ncyl; k++) {
        c->cyl[k][0] *= r;
        c->cyl[k][1] = (c->cyl[k][1] - 1) * r + 1;
        c->cyl[k][2] *= r;
    }
    c->probe_x = -1; c->probe_y = -1;
}

static int bench(case_t *c, int r, int rx, int steps, int reps, int E, int fast, uint32_t seed)
{
    scale_case(c, r, rx);
    m3_t M;
    lat_t L;
    memset(&M, 0, sizeof M);
    M.dither = 1; M.hw_nc = 0; M.hw_f = HW_F;
    M.wsel = 1; M.dexp = E; M.wmin = 4; M.wstep = 1; M.wmax = 18;
    M.m = 16; M.cons = 2; M.rnd = MXQ_RNE; M.rng = 0x9E3779B97F4A7C15ULL; M.e = mxq_int(16);
    init(c, &L);
    free(L.t);
    long n = (long)L.nx * L.ny, nfluid = 0;
    /* Couette and cavity start at rest in the test flows, where the cells stay at zero
       (a shortcut of the update) until the wall's momentum reaches them:
       timed from a moving state instead (Couette: the steady profile;
       cavity: one smooth vortex at the lid speed) */
    if (c->top_moving)
        for (long i = 0; i < n; i++) {
            if (L.obst[i]) continue;
            int x = (int)(i % L.nx), y = (int)(i / L.nx);
            double U = c->top_ux, ux, uy;
            if (c->top_moving == 1) { ux = U * (y - 0.5) / (L.ny - 2); uy = 0; }
            else {
                ux = -U * sin(M_PI * x / L.nx) * cos(M_PI * y / L.ny);
                uy = U * cos(M_PI * x / L.nx) * sin(M_PI * y / L.ny);
            }
            feq(1.0, ux, uy, &L.f[i * Q]);
        }
    M.forced = calloc(n, 1);
    const double Fd = dyadic(c->force);
    for (long i = 0; i < n; i++) {
        double *g = &L.f[i * Q];
        for (int q = 0; q < Q; q++) g[q] = (g[q] - W[q]) / W[q];
        if (L.obst[i]) continue;
        nfluid++;
        if (Fd != 0.0 && force_ok(g, Fd)) { apply_force(g, Fd); M.forced[i] = 1; }
        store_cell_m3(&M, g, 0, NULL, 0);
    }
    g2b_geom_t g = geom(c, &L, E, fast, seed);
    if (!g2b_gpu_init(&g, L.f, M.forced)) return 1;
    g2b_gpu_steps(1, 10);
    long c0[G2B_NCNT], c1[G2B_NCNT];
    unsigned char fo;
    double G9[9];
    g2b_gpu_get_cell(0, G9, &fo);           /* synchronises */
    double *Gb = L.f;                       /* on the GPU now: reused as the read-back buffer */
    unsigned char *fb = malloc(n);
    g2b_gpu_get(Gb, fb, c0);
    for (int rep = 0; rep < reps; rep++) {
        struct timeval tv0, tv1;
        gettimeofday(&tv0, NULL);
        double ms = g2b_gpu_time((uint32_t)(11 + rep * steps), steps);
        gettimeofday(&tv1, NULL);
        if (getenv("G2B_MARKS"))           /* epoch-ms marks of the timed window (energy, as F6) */
            printf("MARK %s %s T0=%lld T1=%lld\n", c->name, g_pw ? "pw" : "16", (long long)tv0.tv_sec * 1000 + tv0.tv_usec / 1000,
                   (long long)tv1.tv_sec * 1000 + tv1.tv_usec / 1000);
        g2b_gpu_get(Gb, fb, c1);
        double mlups = (double)n * steps / (ms * 1e-3) / 1e6;
        char pwbuf[40];
        const char *kern = !g_inplace ? "ab" : g_fastk ? (g_k11 ? "ep_fast_kernel_psr_k11" : g_psr ? "ep_fast_kernel_psr" : g_fint ? (g_h3 ? (g_enc32 ? "ep_fast_kernel_fint_e32_h3" : "ep_fast_kernel_fint_h3") : g_enc32 ? "ep_fast_kernel_fint_e32" : "ep_fast_kernel_fint") : g_rng1 ? "ep_fast_kernel_rng1" : "ep_fast_kernel")
                                                  : (g_rng1 ? "ep_general_rng1" : "ep_general");
        /* device,case,nx,ny,fluid_fraction,kernel,mode,E,steps,ms,MLUPS,general_path_per_fluid_update,fail,clamp,shift,offgrid_per_fluid_update */
        printf("%s,%s,%d,%d,%.4f,%s%s,%s,%d,%d,%.1f,%.1f,%.3e,%ld,%ld,%ld,%.3e\n", g2b_gpu_name(), c->name, L.nx, L.ny,
               (double)nfluid / n, kern, g_pw ? (snprintf(pwbuf, sizeof pwbuf, "%s_pw%d", g_hkey ? (g_fma ? "_hk_fma" : "_hk") : g_fma ? "_fma" : "", g_pw), pwbuf) : g_hkey ? (g_fma ? "_hk_fma" : "_hk") : g_fma ? "_fma" : g_spec ? "_spec" : "", fast ? "fast" : "ref", E, steps, ms, mlups,
               (double)(c1[G2B_SLOW] - c0[G2B_SLOW]) / ((double)nfluid * steps), c1[0] - c0[0], c1[1] - c0[1], c1[2] - c0[2],
               (double)(c1[G2B_OFFGRID] - c0[G2B_OFFGRID]) / ((double)nfluid * steps));
        if (g_pw)                          /* one more line, escapes per stored value and escape errors */
            printf("%s,%s,%d,%d,pw%d,escapes_per_value,%.3e,escape_errors,%ld\n", g2b_gpu_name(), c->name, L.nx, L.ny, g_pw,
                   (double)(c1[G2B_ESC] - c0[G2B_ESC]) / ((double)n * Q * steps), c1[G2B_EERR] - c0[G2B_EERR]);
        memcpy(c0, c1, sizeof c0);
    }
    fflush(stdout);
    g2b_gpu_free();
    free(fb); free(L.f); free(L.obst); free(L.dead); free(M.forced);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc < 3) {
        fprintf(stderr, "usage: %s CASE OUTDIR [--fast] [--inplace] [--fastk] [--rng1] [--fint [--enc32] [--h3]] [--psr | --psr-k11] [--spec] [--hkey | --no-hkey] [--fma] [--pw W [--esc-cap L]] [--E e] [--seed s] [--check N] [--bench R [RX] --steps N]\n", argv[0]);
        return 2;
    }
    case_t c;
    if (!make_case(argv[1], &c)) { fprintf(stderr, "unknown case %s\n", argv[1]); return 2; }
    int E = default_E(argv[1]), fast = 0, N = 0, R = 0, RX = 1, steps = 1000, reps = 3, Egiven = 0, sgiven = 0;
    uint32_t seed = 12345;
    for (int a = 3; a < argc; a++) {
        if (!strcmp(argv[a], "--fast")) fast = 1;
        else if (!strcmp(argv[a], "--inplace")) g_inplace = 1;
        else if (!strcmp(argv[a], "--fastk")) g_fastk = 1;
        else if (!strcmp(argv[a], "--rng1")) g_rng1 = 1;
        else if (!strcmp(argv[a], "--fint")) g_fint = g_rng1 = 1;
        else if (!strcmp(argv[a], "--psr")) g_psr = 1;
        else if (!strcmp(argv[a], "--psr-k11")) g_psr = g_k11 = 1;
        else if (!strcmp(argv[a], "--enc32")) g_enc32 = 1;
        else if (!strcmp(argv[a], "--h3")) g_h3 = 1;
        else if (!strcmp(argv[a], "--hkey")) g_hkey = 1;
        else if (!strcmp(argv[a], "--no-hkey")) g_hkey = 0;
        else if (!strcmp(argv[a], "--fma")) g_fma = 1;
        else if (!strcmp(argv[a], "--spec")) g_spec = 1;
        else if (!strcmp(argv[a], "--pw") && a + 1 < argc) g_pw = atoi(argv[++a]);
        else if (!strcmp(argv[a], "--esc-cap") && a + 1 < argc) g_esc = atoi(argv[++a]);
        else if (!strcmp(argv[a], "--bench") && a + 1 < argc) {
            R = atoi(argv[++a]);
            if (a + 1 < argc && argv[a + 1][0] != '-') RX = atoi(argv[++a]);
        }
        else if (!strcmp(argv[a], "--steps") && a + 1 < argc) { steps = atoi(argv[++a]); sgiven = 1; }
        else if (!strcmp(argv[a], "--reps") && a + 1 < argc) reps = atoi(argv[++a]);
        else if (!strcmp(argv[a], "--E") && a + 1 < argc) { E = atoi(argv[++a]); Egiven = 1; }
        else if (!strcmp(argv[a], "--seed") && a + 1 < argc) seed = (uint32_t)strtoul(argv[++a], NULL, 10);
        else if (!strcmp(argv[a], "--check") && a + 1 < argc) N = atoi(argv[++a]);
        else { fprintf(stderr, "unknown option %s\n", argv[a]); return 2; }
    }
    if (g_fastk && !(fast && g_inplace)) { fprintf(stderr, "--fastk needs --fast --inplace\n"); return 2; }
    if (g_fint && !fast) { fprintf(stderr, "--fint needs --fast\n"); return 2; }
    if (g_psr && !fast) { fprintf(stderr, "--psr needs --fast\n"); return 2; }
    if ((g_enc32 || g_h3) && !g_fint) { fprintf(stderr, "--enc32 and --h3 need --fint\n"); return 2; }
    if ((g_hkey > 0 || g_spec) && !g_psr && !(g_fint && g_enc32 && g_h3)) { fprintf(stderr, "--hkey and --spec need --psr or --fint --enc32 --h3\n"); return 2; }
    if (g_fma && !g_psr && !(g_fint && g_enc32 && g_h3)) { fprintf(stderr, "--fma needs --psr or --fint --enc32 --h3\n"); return 2; }
    if (g_psr && g_fint) { fprintf(stderr, "--psr and --fint exclude each other\n"); return 2; }
    if (g_pw && (g_pw < 12 || g_pw > 16 || !g_fastk || (!g_psr && !(g_fint && g_enc32 && g_h3)) || g_k11 || g_hkey == 0)) {
        fprintf(stderr, "--pw needs 12..16 and --fastk with --psr or --fint --enc32 --h3 (and the hash keys)\n"); return 2;
    }
    if (g_esc && (g_esc < 8 || g_esc > 30)) { fprintf(stderr, "--esc-cap needs 8..30\n"); return 2; }
    if (g_hkey < 0) g_hkey = g_fastk && (g_psr || (g_fint && g_enc32 && g_h3));   /* default on */
    if (g_psr && !Egiven && !g_k11) E += 1;              /* k = 12: one bit more than the design point */
    if (sgiven && !R) c.steps = steps;         /* run / check: a longer or shorter run */
    if (R) return bench(&c, R, RX, steps, reps, E, fast, seed);
    if (N) return check(&c, E, fast, seed, N);
    return run(&c, argv[2], E, fast, seed);
}
