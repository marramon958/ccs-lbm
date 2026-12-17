#!/usr/bin/env python3
"""Error of a run against a reference run, over time.

    compare.py fields RUN REF [--obst RUN/obst.txt]
    compare.py probe  RUN/probe.csv REF/probe.csv

RUN and REF hold field snapshots (LB_FIELD_OUTDIR/iter_XXXXXXXX/ux_final.csv,
uy_final.csv, rho_final_validation.csv). REF may be the same grid or a grid
refined by an integer factor r (found from the field sizes): its r x r blocks
are averaged, its velocities multiplied by r and its iteration numbers
divided by r^2 (diffusive scaling).

fields: one line per snapshot common to both runs:
    iter  e_u_l2  e_u_max  e_rho_max
  e_u_l2  = ||u - u_ref||_2 / ||u_ref||_2 over the fluid cells,
  e_u_max = max |u - u_ref| / max |u_ref|,
  e_rho_max = max |rho - rho_ref| / rho0 (rho0 = mean of rho_ref).
probe: period and amplitude of u_y at the probe over the second half of the
run, for both, and their relative differences.

Plain Python (no numpy), so that it runs anywhere.
"""

import csv, math, os, sys


def read_grid(path):
    with open(path) as f:
        return [[float(v) for v in line.split(",")] for line in f if line.strip()]


def snapshots(run):
    d = run
    for sub in ("fields",):
        if os.path.isdir(os.path.join(run, sub)):
            d = os.path.join(run, sub)
    out = {}
    for name in os.listdir(d):
        if name.startswith("iter_"):
            out[int(name[5:])] = os.path.join(d, name)
    return out


def read_obst(path):
    solid = set()
    if not path or not os.path.exists(path):
        return solid
    with open(path) as f:
        rows = [l.split() for l in f if l.strip() and not l.lstrip().startswith("#")]
    for p in rows[1:]:
        solid.add((int(p[0]), int(p[1])))
    return solid


def coarsen(g, r, scale, ny, nx, trim):
    """Average r x r blocks; the fine grid may lack `trim` rows at each end
    in y (cases with one-cell moving walls). Blocks that fall partly outside
    are averaged over the rows present (they are wall rows)."""
    out = []
    for j in range(ny):
        row = []
        for i in range(nx):
            s = n = 0
            for b in range(r):
                yf = r * j + b - trim
                if 0 <= yf < len(g):
                    for a in range(r):
                        s += g[yf][r * i + a]
                        n += 1
            row.append(scale * s / n if n else 0.0)
        out.append(row)
    return out


def load(snap, r=1, ny=None, nx=None):
    ux = read_grid(os.path.join(snap, "ux_final.csv"))
    uy = read_grid(os.path.join(snap, "uy_final.csv"))
    rho = read_grid(os.path.join(snap, "rho_final_validation.csv"))
    if r > 1:
        trim = (r * ny - len(ux)) // 2
        ux, uy, rho = (
            coarsen(ux, r, r, ny, nx, trim),
            coarsen(uy, r, r, ny, nx, trim),
            coarsen(rho, r, 1.0, ny, nx, trim),
        )
        # density deviations scale like u^2: rho - rho0 grows by r^2
        vals = [v for row in rho for v in row if v != 0.0]
        rho0 = sum(vals) / len(vals)
        rho = [[rho0 + r * r * (v - rho0) if v != 0.0 else 0.0 for v in row] for row in rho]
    return ux, uy, rho


def fields(run, ref, obst=None):
    a, b = snapshots(run), snapshots(ref)
    if not a or not b:
        sys.exit("no snapshots in %s or %s" % (run, ref))
    ga = read_grid(os.path.join(a[min(a)], "ux_final.csv"))
    gb = read_grid(os.path.join(b[min(b)], "ux_final.csv"))
    r = len(gb[0]) // len(ga[0])
    if r < 1 or len(gb[0]) != r * len(ga[0]) or not (r * len(ga) - 2 * (r - 1) <= len(gb) <= r * len(ga)):
        sys.exit("grids %dx%d and %dx%d are not a refinement" % (len(ga[0]), len(ga), len(gb[0]), len(gb)))
    solid = read_obst(obst or os.path.join(run, "obst.txt"))
    rows = []
    for it in sorted(a):
        if it * r * r not in b:
            continue
        ux, uy, rho = load(a[it])
        rx, ry, rr = load(b[it * r * r], r, len(ux), len(ux[0]))
        num = den = dmax = umax = drho = 0.0
        rho0 = n = 0.0
        for j in range(len(ux)):
            for i in range(len(ux[0])):
                if (i, j) in solid:
                    continue
                ex, ey = ux[j][i] - rx[j][i], uy[j][i] - ry[j][i]
                e2, u2 = ex * ex + ey * ey, rx[j][i] ** 2 + ry[j][i] ** 2
                num += e2
                den += u2
                dmax = max(dmax, e2)
                umax = max(umax, u2)
                drho = max(drho, abs(rho[j][i] - rr[j][i]))
                rho0 += rr[j][i]
                n += 1
        rho0 /= max(n, 1)
        rows.append(
            (
                it,
                math.sqrt(num / den) if den else float("nan"),
                math.sqrt(dmax / umax) if umax else float("nan"),
                drho / rho0 if rho0 else float("nan"),
            )
        )
    return r, rows


def read_probe(path, tscale=1.0, uscale=1.0):
    t, u = [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            t.append(float(row["iter"]) * tscale)
            u.append(float(row["uy"]) * uscale)
    return t, u


def wave(t, u):
    """Period (mean spacing of upward zero crossings) and half peak-to-peak
    amplitude of u over the second half of the signal."""
    h = len(u) // 2
    t, u = t[h:], u[h:]
    m = sum(u) / len(u)
    ups = []
    for k in range(1, len(u)):
        a, b = u[k - 1] - m, u[k] - m
        if a < 0 <= b:
            ups.append(t[k - 1] + (t[k] - t[k - 1]) * (-a) / (b - a))
    per = (ups[-1] - ups[0]) / (len(ups) - 1) if len(ups) > 2 else float("nan")
    return per, (max(u) - min(u)) / 2.0, len(ups) - 1


def probe(run_csv, ref_csv, r=None):
    t, u = read_probe(run_csv)
    if r is None:
        # refinement from the iteration range of both probes
        with open(ref_csv) as f:
            last = list(csv.DictReader(f))[-1]
        r = int(round(math.sqrt(float(last["iter"]) / t[-1])))
    tr, ur = read_probe(ref_csv, 1.0 / (r * r), float(r))
    pa, aa, na = wave(t, u)
    pb, ab, nb = wave(tr, ur)
    return dict(
        r=r,
        period=pa,
        amp=aa,
        cycles=na,
        ref_period=pb,
        ref_amp=ab,
        ref_cycles=nb,
        e_period=abs(pa - pb) / pb,
        e_amp=abs(aa - ab) / ab,
    )


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    if sys.argv[1] == "fields":
        r, rows = fields(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None)
        print("# refinement %d\n# iter e_u_l2 e_u_max e_rho_max" % r)
        for row in rows:
            print("%d %.4e %.4e %.4e" % row)
    elif sys.argv[1] == "probe":
        p = probe(sys.argv[2], sys.argv[3])
        print(" ".join("%s=%.6g" % kv for kv in p.items()))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
