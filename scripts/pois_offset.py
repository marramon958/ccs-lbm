#!/usr/bin/env python3
"""Why FP64 Poiseuille differs from the analytic profile by ~1e-4 while the
suite's d (grid N against 2N) is ~1e-11.

    pois_offset.py N_FIELDS 2N_FIELDS

N_FIELDS, 2N_FIELDS: lbm_mx poiseuille runs with --fields, on the case grid
and with --refine 2 (diffusive scaling). Uses the
last snapshot (steady state). Plain Python, no numpy.
"""

import math, os, sys


def profile(d):
    its = sorted(x for x in os.listdir(os.path.join(d, "fields")) if x.startswith("iter_"))
    g = [
        [float(v) for v in l.split(",")]
        for l in open(os.path.join(d, "fields", its[-1], "ux_final.csv"))
        if l.strip()
    ]
    return [sum(r) / len(r) for r in g], int(its[-1][5:])


def rel_l2(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)) / sum(y * y for y in b))


def solve3(A, b):
    """Gaussian elimination, 3x3"""
    M = [A[i][:] + [b[i]] for i in range(3)]
    for i in range(3):
        p = max(range(i, 3), key=lambda k: abs(M[k][i]))
        M[i], M[p] = M[p], M[i]
        for k in range(i + 1, 3):
            f = M[k][i] / M[i][i]
            M[k] = [x - f * y for x, y in zip(M[k], M[i])]
    x = [0.0] * 3
    for i in (2, 1, 0):
        x[i] = (M[i][3] - sum(M[i][k] * x[k] for k in range(i + 1, 3))) / M[i][i]
    return x


uN, itN = profile(sys.argv[1])
u2, it2 = profile(sys.argv[2])
ny, r = len(uN), 2
h = ny - 2  # coarse channel width (walls at 0.5, ny - 1.5)
nu = 1.0 / 6.0  # omega = 1
umax = 0.01
g = 8 * nu * umax / h**2  # acceleration per step (F / 3)
# coarse cells: fluid rows 1..ny-2, centre Y = y
N = [(y, uN[y]) for y in range(1, ny - 1)]
# fine cells: fluid rows r..r*ny-r-1, centre in coarse units Y = (j - (r-1)/2) / r, u scaled by r
F = [((j - (r - 1) / 2.0) / r, r * u2[j]) for j in range(r, r * ny - r)]
ana = lambda Y: umax * 4 * (Y - 0.5) * (h - (Y - 0.5)) / h**2
eN = rel_l2([u for _, u in N], [ana(Y) for Y, _ in N])
eF = rel_l2([u for _, u in F], [ana(Y) for Y, _ in F])
sN = N[0][1] - ana(N[0][0])
sF = F[0][1] - ana(F[0][0])
print("steady state: N at step %d, 2N at step %d" % (itN, it2))
print(
    "N  against the analytic profile: relative L2 %.3e, offset %.4e (constant to %.1e)"
    % (eN, sN, max(abs(u - ana(Y) - sN) for Y, u in N))
)
print("2N against the analytic profile: relative L2 %.3e, offset %.4e (in N units)" % (eF, sF))
print("ratio N/2N of the error: %.3f (second order: 4)" % (eN / eF))
# d as the suite measures it: 2N averaged over the r x r block, times r
blk = [sum(F[r * k + b][1] for b in range(r)) / r for k in range(ny - 2)]
d_blk = rel_l2([u for _, u in N], blk)
shift = -g / (32 * nu)  # mean of a parabola over Y +- 1/4 minus its centre value
print("d, block average (as error_control/compare.py): %.3e" % d_blk)
print(
    "  offset(N) - offset(2N) = %.4e; block average of a parabola shifts it by -g/(32 nu) = %.4e"
    % (sN - sF, shift)
)
# d with 2N evaluated at the coarse cell centres (least-squares parabola, exact here)
S = [[sum(Y ** (i + k) for Y, _ in F) for k in range(3)] for i in range(3)]
c = solve3(S, [sum(u * Y**i for Y, u in F) for i in range(3)])
fit = lambda Y: c[0] + c[1] * Y + c[2] * Y * Y
res = max(abs(u - fit(Y)) for Y, u in F)
d_pt = rel_l2([u for _, u in N], [fit(Y) for Y, _ in N])
print("d, 2N evaluated at the coarse cell centres (parabola fit, residual %.1e): %.3e" % (res, d_pt))
