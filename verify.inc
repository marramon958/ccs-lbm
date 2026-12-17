/* ------------------------------------------------------------------------
 * Verification against FP64 (--verify). Included by lbm_mx.c.
 *
 * At every snapshot, a test run (a storage format, or FP64 with another
 * summation order) is compared cell by cell with the FP64 run that advances
 * in lockstep in the same process. Both states are taken in f-space after
 * the collision and before the body force of the next step.
 *   rho   density, absolute (rho0 = 1)
 *   u     velocity vector, relative to |u| of FP64
 *   pop   populations, relative to h = f - w of FP64
 *   fneq  f - f^eq(rho, u) before the next collision (force and streaming
 *         of the stored state), each run with its own moments
 *   tau   wall shear stress t . sigma . n at the fluid cells next to a wall
 *         or cylinder, sigma = -(1 - omega/2) sum_q c c f^neq, n the unit
 *         normal into the fluid (minus the sum of the c_q that point into
 *         an obstacle cell), t = (-n_y, n_x)
 * For each quantity and snapshot verify.csv holds sum of squared errors,
 * sum of squared reference values, the largest error, the largest
 * reference value and where the largest error is.
 * forces.csv: drag and lift on each cylinder every 10 steps, by momentum
 * exchange, sum over the links into the cylinder of 2 c_q f_q (f_q after
 * the body force, i.e. as it streams into the cylinder).
 * onestep.csv: at each snapshot, one step of the test scheme and one FP64
 * step, both from the test state, against each other (error the scheme
 * adds in one step), next to the accumulated error of the test state.
 * rho, u and pop are taken after the collision.
 * maps/: |du|, |u| of FP64 and the norm over q of d f^neq at the middle
 * and at the end of the run ("nan" in obstacle cells).
 * ---------------------------------------------------------------------- */
typedef void (*cellf_t)(const void *ctx, int i, double *f);

typedef struct {
    int i, q, k;
} vlink_t;
typedef struct {
    int i;
    double nx, ny;
} vwall_t;

enum { VQ_RHO, VQ_U, VQ_POP, VQ_NEQ, VQ_TAU, VQ_N };
static const char *VQ_NAME[VQ_N] = {"rho", "u", "pop", "fneq", "tau"};

typedef struct {
    int on;
    const case_t *c;
    const lat_t *L;
    vlink_t *lk;
    int nlk;
    vwall_t *wl;
    int nwl;
    FILE *fv, *f1, *ff;
    char out[1024];
    int map_it[2];
} ver_t;

/* links into the cylinders and fluid cells next to a wall (no files) */
static void ver_geom(ver_t *V, const case_t *c, const lat_t *L)
{
    int nx = L->nx, ny = L->ny, n = nx * ny;
    memset(V, 0, sizeof(*V));
    V->c = c;
    V->L = L;
    int *cyl = malloc(sizeof(int) * n);
    for (int y = 0; y < ny; y++)
        for (int x = 0; x < nx; x++) {
            int j = y * nx + x;
            cyl[j] = -1;
            if (!L->obst[j]) continue;
            int x0 = x / c->r, y0 = (y + c->trim) / c->r; /* unrefined cell */
            for (int k = 0; k < c->ncyl; k++) {
                double dx = x0 - c->cyl[k][0], dy = y0 - c->cyl[k][1], r = c->cyl[k][2];
                if (dx * dx + dy * dy <= r * r) cyl[j] = k;
            }
        }
    V->lk = malloc(sizeof(vlink_t) * n * Q);
    V->wl = malloc(sizeof(vwall_t) * n);
    for (int y = 0; y < ny; y++)
        for (int x = 0; x < nx; x++) {
            int i = y * nx + x;
            if (L->obst[i]) continue;
            double sx = 0, sy = 0;
            for (int q = 1; q < Q; q++) {
                int j = ((y + CY[q] + ny) % ny) * nx + (x + CX[q] + nx) % nx;
                if (!L->obst[j]) continue;
                sx -= CX[q];
                sy -= CY[q];
                if (cyl[j] >= 0) V->lk[V->nlk++] = (vlink_t){i, q, cyl[j]};
            }
            double nn = sqrt(sx * sx + sy * sy);
            if (nn > 0) V->wl[V->nwl++] = (vwall_t){i, sx / nn, sy / nn};
        }
    free(cyl);
}

static void ver_init(ver_t *V, const case_t *c, const lat_t *L, const char *out)
{
    ver_geom(V, c, L);
    V->on = 1;
    snprintf(V->out, sizeof V->out, "%s", out);
    char p[1200];
    snprintf(p, sizeof p, "%s/verify.csv", out);
    V->fv = fopen(p, "w");
    snprintf(p, sizeof p, "%s/onestep.csv", out);
    V->f1 = fopen(p, "w");
    fprintf(V->fv, "iter,qty,num,den,linf,linf_ref,x,y\n");
    fprintf(V->f1, "iter,qty,one_num,acc_num,den\n");
    if (c->ncyl) {
        snprintf(p, sizeof p, "%s/forces.csv", out);
        V->ff = fopen(p, "w");
        fprintf(V->ff, "iter,cyl,fx_ref,fy_ref,fx,fy\n");
    }
    snprintf(p, sizeof p, "%s/maps", out);
    mkdir(p, 0755);
    V->map_it[0] = c->steps / 2;
    V->map_it[1] = c->steps;
}

static void ver_close(ver_t *V)
{
    if (!V->on) return;
    fclose(V->fv);
    fclose(V->f1);
    if (V->ff) fclose(V->ff);
    free(V->lk);
    free(V->wl);
}

/* drag and lift on each cylinder from the f of the link cells */
static void ver_forces(const ver_t *V, cellf_t get, const void *ctx, double F[2][2])
{
    memset(F, 0, sizeof(double) * 4);
    int last = -1;
    double f[Q];
    for (int l = 0; l < V->nlk; l++) {
        const vlink_t *k = &V->lk[l];
        if (k->i != last) {
            get(ctx, k->i, f);
            if (V->c->force != 0.0) force_cell(f, V->c->force);
            last = k->i;
        }
        F[k->k][0] += 2.0 * CX[k->q] * f[k->q];
        F[k->k][1] += 2.0 * CY[k->q] * f[k->q];
    }
}

static void ver_log_forces(const ver_t *V, int it, cellf_t gr, const void *cr, cellf_t gt, const void *ct)
{
    if (!V->ff) return;
    double Fr[2][2], Ft[2][2];
    ver_forces(V, gr, cr, Fr);
    ver_forces(V, gt, ct, Ft);
    for (int k = 0; k < V->c->ncyl; k++)
        fprintf(V->ff, "%d,%d,%.17g,%.17g,%.17g,%.17g\n", it, k, Fr[k][0], Fr[k][1], Ft[k][0], Ft[k][1]);
}

static double wall_tau(const ver_t *V, const vwall_t *w, const double *neq)
{
    double pxx = 0, pxy = 0, pyy = 0;
    for (int q = 0; q < Q; q++) {
        pxx += CX[q] * CX[q] * neq[q];
        pxy += CX[q] * CY[q] * neq[q];
        pyy += CY[q] * CY[q] * neq[q];
    }
    double k = -(1.0 - V->c->omega / 2.0), tx = -w->ny, ty = w->nx;
    return k * (tx * (pxx * w->nx + pxy * w->ny) + ty * (pxy * w->nx + pyy * w->ny));
}

typedef struct {
    double num, den, linf, lref;
    int x, y;
} vacc_t;

static void vacc_add(vacc_t *a, double d2, double r2, double d, double r, int x, int y)
{
    a->num += d2;
    a->den += r2;
    if (d > a->linf) {
        a->linf = d;
        a->x = x;
        a->y = y;
    }
    if (r > a->lref) a->lref = r;
}

static void write_map(const char *path, const ver_t *V, const double *v)
{
    int nx = V->L->nx, ny = V->L->ny;
    FILE *fp = fopen(path, "w");
    if (!fp) {
        perror(path);
        exit(1);
    }
    for (int y = 0; y < ny; y++)
        for (int x = 0; x < nx; x++) {
            int i = y * nx + x;
            if (V->L->obst[i])
                fprintf(fp, "nan");
            else
                fprintf(fp, "%.6e", v[i]);
            fputc(x == nx - 1 ? '\n' : ',', fp);
        }
    fclose(fp);
}

/* Full f-space lattice of a state (after collision), and the
   pre-collision populations it leads to: body force and streaming in FP64
   (exact copies, no rounding beyond the force). f^neq and the wall stress
   are taken before the collision: after it, f^neq = (1 - omega) times the
   pre-collision value, which is zero at omega = 1. */
static void ver_arrays(const ver_t *V, cellf_t g, const void *ctx, double *F, double *P)
{
    const lat_t *L = V->L;
    int nx = L->nx, ny = L->ny, n = nx * ny;
    for (int i = 0; i < n; i++) g(ctx, i, &F[i * Q]);
    double *G = malloc(sizeof(double) * n * Q);
    memcpy(G, F, sizeof(double) * n * Q);
    if (V->c->force != 0.0)
        for (int i = 0; i < n; i++)
            if (!L->obst[i]) force_cell(&G[i * Q], V->c->force);
    for (int y = 0; y < ny; y++)
        for (int x = 0; x < nx; x++)
            for (int q = 0; q < Q; q++) {
                int xs = (x - CX[q] + nx) % nx, ys = (y - CY[q] + ny) % ny;
                P[(y * nx + x) * Q + q] = G[(ys * nx + xs) * Q + q];
            }
    free(G);
}

static void neq_of(const double *t, double *neq)
{
    double r, ux, uy, e[Q];
    moments(t, &r, &ux, &uy);
    feq(r, ux, uy, e);
    for (int q = 0; q < Q; q++) neq[q] = t[q] - e[q];
}

/* Field comparison of two states a and b; ref gives the normalisation.
   rho and u after the collision (as the criterion of the suite), pop
   after the collision, fneq and tau before the next collision. */
static void ver_compare(const ver_t *V, cellf_t ga, const void *ca, cellf_t gb, const void *cb, cellf_t gr,
                        const void *cr, vacc_t acc[VQ_N], double *mu, double *mn)
{
    const lat_t *L = V->L;
    int nx = L->nx, n = nx * L->ny;
    size_t sz = sizeof(double) * n * Q;
    double *Fa = malloc(sz), *Fb = malloc(sz), *Fr = malloc(sz), *Pa = malloc(sz), *Pb = malloc(sz),
           *Pr = malloc(sz);
    ver_arrays(V, ga, ca, Fa, Pa);
    ver_arrays(V, gb, cb, Fb, Pb);
    ver_arrays(V, gr, cr, Fr, Pr);
    memset(acc, 0, sizeof(vacc_t) * VQ_N);
    acc[VQ_RHO].lref = 1.0;
    double na[Q], nb[Q], nr[Q];
    for (int i = 0; i < n; i++) {
        if (L->obst[i]) continue;
        int x = i % nx, y = i / nx;
        const double *fa = &Fa[i * Q], *fb = &Fb[i * Q], *fr = &Fr[i * Q];
        double ra, uxa, uya, rb, uxb, uyb, rr, uxr, uyr;
        moments(fa, &ra, &uxa, &uya);
        moments(fb, &rb, &uxb, &uyb);
        moments(fr, &rr, &uxr, &uyr);
        double dr = fabs(rb - ra);
        vacc_add(&acc[VQ_RHO], dr * dr, 1.0, dr, 1.0, x, y);
        double du2 = (uxb - uxa) * (uxb - uxa) + (uyb - uya) * (uyb - uya), ur2 = uxr * uxr + uyr * uyr;
        vacc_add(&acc[VQ_U], du2, ur2, sqrt(du2), sqrt(ur2), x, y);
        if (mu) mu[i] = sqrt(du2);
        neq_of(&Pa[i * Q], na);
        neq_of(&Pb[i * Q], nb);
        neq_of(&Pr[i * Q], nr);
        double sn = 0;
        for (int q = 0; q < Q; q++) {
            double d = fb[q] - fa[q], h = fr[q] - W[q];
            vacc_add(&acc[VQ_POP], d * d, h * h, fabs(d), fabs(h), x, y);
            double dn = nb[q] - na[q];
            vacc_add(&acc[VQ_NEQ], dn * dn, nr[q] * nr[q], fabs(dn), fabs(nr[q]), x, y);
            sn += dn * dn;
        }
        if (mn) mn[i] = sqrt(sn);
    }
    for (int w = 0; w < V->nwl; w++) {
        const vwall_t *wl = &V->wl[w];
        neq_of(&Pa[wl->i * Q], na);
        neq_of(&Pb[wl->i * Q], nb);
        neq_of(&Pr[wl->i * Q], nr);
        double ta = wall_tau(V, wl, na), tb = wall_tau(V, wl, nb), tr = wall_tau(V, wl, nr);
        vacc_add(&acc[VQ_TAU], (tb - ta) * (tb - ta), tr * tr, fabs(tb - ta), fabs(tr), wl->i % nx,
                 wl->i / nx);
    }
    free(Fa);
    free(Fb);
    free(Fr);
    free(Pa);
    free(Pb);
    free(Pr);
}

static void cell_f64(const void *ctx, int i, double *f)
{
    memcpy(f, &((const lat_t *)ctx)->f[i * Q], sizeof(double) * Q);
}

/* Snapshot: accumulated error of the test state (gt) against FP64 (gr),
   and the one-step error: one1 (one test step from the test state, via
   gt1) against one FP64 step from the test state. */
static void ver_snapshot(ver_t *V, int it, cellf_t gr, const void *cr, cellf_t gt, const void *ct,
                         cellf_t gt1, const void *ct1)
{
    const lat_t *L = V->L;
    int n = L->nx * L->ny;
    vacc_t acc[VQ_N], one[VQ_N];
    int map = it == V->map_it[0] || it == V->map_it[1];
    double *mu = map ? calloc(n, sizeof(double)) : NULL, *mn = map ? calloc(n, sizeof(double)) : NULL;
    ver_compare(V, gr, cr, gt, ct, gr, cr, acc, mu, mn);
    for (int k = 0; k < (V->nwl ? VQ_N : VQ_TAU); k++)
        fprintf(V->fv, "%d,%s,%.6e,%.6e,%.6e,%.6e,%d,%d\n", it, VQ_NAME[k], acc[k].num, acc[k].den,
                acc[k].linf, acc[k].lref, acc[k].x, acc[k].y);
    fflush(V->fv);
    if (map) {
        char p[1200];
        double *ur = calloc(n, sizeof(double)), f[Q], r, ux, uy;
        for (int i = 0; i < n; i++)
            if (!L->obst[i]) {
                gr(cr, i, f);
                moments(f, &r, &ux, &uy);
                ur[i] = sqrt(ux * ux + uy * uy);
            }
        snprintf(p, sizeof p, "%s/maps/du_%d.csv", V->out, it);
        write_map(p, V, mu);
        snprintf(p, sizeof p, "%s/maps/uref_%d.csv", V->out, it);
        write_map(p, V, ur);
        snprintf(p, sizeof p, "%s/maps/dfneq_%d.csv", V->out, it);
        write_map(p, V, mn);
        free(ur);
        free(mu);
        free(mn);
    }
    if (gt1) {
        /* one FP64 step from the test state */
        lat_t T = *L;
        T.f = malloc(sizeof(double) * n * Q);
        T.t = malloc(sizeof(double) * n * Q);
        for (int i = 0; i < n; i++) gt(ct, i, &T.f[i * Q]);
        step(V->c, &T);
        ver_compare(V, cell_f64, &T, gt1, ct1, gr, cr, one, NULL, NULL);
        fprintf(V->f1, "%d,u,%.6e,%.6e,%.6e\n", it, one[VQ_U].num, acc[VQ_U].num, acc[VQ_U].den);
        fprintf(V->f1, "%d,pop,%.6e,%.6e,%.6e\n", it, one[VQ_POP].num, acc[VQ_POP].num, acc[VQ_POP].den);
        fprintf(V->f1, "%d,fneq,%.6e,%.6e,%.6e\n", it, one[VQ_NEQ].num, acc[VQ_NEQ].num, acc[VQ_NEQ].den);
        fflush(V->f1);
        free(T.f);
        free(T.t);
    }
}
