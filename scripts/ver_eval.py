#!/usr/bin/env python3
"""Evaluation of the verification sweep.

    ver_eval.py WORK FP64_FIELDS OUT_DIR

WORK: output of scripts/ver_sweep.sh (verify.csv, onestep.csv, forces.csv,
maps/, probes). FP64_FIELDS: plain FP64 runs with --fields (lbm_mx CASE DIR
--fields), for the check of FP64 against analytic and benchmark solutions.
OUT_DIR receives ver_tables.md and the figure data and images for the paper.
Plain Python, no numpy.
"""

import csv, math, os, re, struct, sys, zlib

import wake_period

work, f64, out = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(out, exist_ok=True)
CASES = ["poiseuille", "couette", "taylor_green", "cavity", "cyl1", "cyl2c"]
SHORT = {
    "poiseuille": "Pois.",
    "couette": "Couette",
    "taylor_green": "TG",
    "cavity": "Cavity",
    "cyl1": "Cyl1",
    "cyl2c": "Cyl2",
}
VARS = ["design", "bfp_dir32_m14_sr", "fp16s_sr"]
VNAME = {
    "design": "fixed-step cell block, k = 11 (design point)",
    "bfp_dir32_m14_sr": "direction block, 14-bit elements, SR",
    "fp16s_sr": "FP16 shifted, SR",
    "fp64rev": "FP64, moments summed in reverse order",
}
QTY = ["u", "rho", "pop", "fneq", "tau"]
QNAME = {"u": "u", "rho": "rho (abs.)", "pop": "populations", "fneq": "f - f^eq", "tau": "wall shear"}
EPS = 1e-3
WAKE = ("cyl1", "cyl2c")
# CASES=a,b (environment): only these cases
SEL = [x for x in re.split(r"[,\s]+", os.environ.get("CASES", "")) if x]
if SEL:
    CASES = [c for c in CASES if c in SEL]
    WAKE = tuple(c for c in WAKE if c in SEL)
lines = []


def P(s=""):
    lines.append(s)


def read(path):
    return list(csv.DictReader(open(path)))


# ---------------------------------------------------------------- field errors
def field_errors(case, var):
    rows = [r for r in read(os.path.join(work, case, var, "verify.csv")) if int(r["iter"]) > 0]
    res = {}
    for q in QTY:
        rq = [r for r in rows if r["qty"] == q]
        if not rq:
            continue
        num = sum(float(r["num"]) for r in rq)
        den = sum(float(r["den"]) for r in rq)
        worst = max(rq, key=lambda r: float(r["linf"]))
        lref = max(float(r["linf_ref"]) for r in rq)
        snap = max(math.sqrt(float(r["num"]) / float(r["den"])) for r in rq if float(r["den"]) > 0)
        res[q] = dict(
            l2=math.sqrt(num / den) if den > 0 else float("nan"),
            linf=float(worst["linf"]) / lref if lref > 0 else float("nan"),
            at=(int(worst["iter"]), int(worst["x"]), int(worst["y"])),
            snap=snap,
        )
    return res


def g(x):
    if x != x:
        return "-"
    if x == 0:
        return "0"
    return "%.1e" % x


FE = {(c, v): field_errors(c, v) for c in CASES for v in VARS + ["fp64rev"]}

P("# Verification against FP64")
P()
P(
    "Relative L2 over all fluid cells and the 20 snapshots, and relative "
    "L-infinity (largest error over cells and snapshots divided by the largest "
    "FP64 value). rho is absolute (rho0 = 1). Location of the largest error as "
    "iteration (x, y). Cases with walls only for the wall shear."
)
for v in VARS + ["fp64rev"]:
    P()
    P("### %s" % VNAME[v])
    P()
    P("| Case | " + " | ".join("%s L2 | %s Linf" % (QNAME[q], QNAME[q]) for q in QTY) + " |")
    P("|---|" + "---|---|" * len(QTY))
    for c in CASES:
        e = FE[(c, v)]
        P(
            "| %s | " % SHORT[c]
            + " | ".join(("%s | %s" % (g(e[q]["l2"]), g(e[q]["linf"]))) if q in e else "- | -" for q in QTY)
            + " |"
        )
    P()
    P(
        "Where the largest error is: "
        + "; ".join(
            "%s %s at %d (%d, %d)" % (SHORT[c], q, *FE[(c, v)][q]["at"])
            for c in CASES
            for q in ("u", "fneq", "tau")
            if q in FE[(c, v)]
        )
    )

# compact table for the paper: worst-snapshot L2 of u, overall L2 of the rest
P()
P("### Ratio to the 1e-3 floor (relative L2 over cells and snapshots)")
P()
P("| Case | Variant | u (worst snapshot) | populations | f - f^eq | wall shear |")
P("|---|---|---|---|---|---|")
for c in CASES:
    for v in VARS:
        e = FE[(c, v)]
        P(
            "| %s | %s | %s | %s | %s | %s |"
            % (
                SHORT[c],
                v,
                g(e["u"]["snap"] / EPS),
                g(e["pop"]["l2"] / EPS),
                g(e["fneq"]["l2"] / EPS),
                g(e["tau"]["l2"] / EPS) if "tau" in e else "-",
            )
        )


# ---------------------------------------------------------------- wakes
def wave_hyst(t, u, hyst=0.2):
    h = len(u) // 2
    t, u = t[h:], u[h:]
    m = sum(u) / len(u)
    a = (max(u) - min(u)) / 2
    ups, armed = [], True
    for k in range(1, len(u)):
        if u[k] - m < -hyst * a:
            armed = True
        if armed and u[k - 1] - m < 0 <= u[k] - m:
            x0, x1 = u[k - 1] - m, u[k] - m
            ups.append(t[k - 1] + (t[k] - t[k - 1]) * (-x0) / (x1 - x0))
            armed = False
    per = (ups[-1] - ups[0]) / (len(ups) - 1) if len(ups) > 2 else float("nan")
    return per, a


def probe(case, var, name):
    return wake_period.read(os.path.join(work, case, var, name), case)


def forces(case, var):
    r = read(os.path.join(work, case, var, "forces.csv"))
    out = {}
    for x in r:
        k = int(x["cyl"])
        d = out.setdefault(k, dict(t=[], fx=[], fy=[], fxr=[], fyr=[]))
        d["t"].append(int(x["iter"]))
        for a, b in (("fx", "fx"), ("fy", "fy"), ("fxr", "fx_ref"), ("fyr", "fy_ref")):
            d[a].append(float(x[b]))
    if case in wake_period.WINDOW:  # second half = the window of the case
        for d in out.values():
            t0 = 2 * wake_period.WINDOW[case] - d["t"][-1]
            k = next(i for i, x in enumerate(d["t"]) if x >= t0)
            for a in d:
                d[a] = d[a][k:]
    return out


def series_err(a, b):
    num = sum((x - y) ** 2 for x, y in zip(a, b))
    den = sum(y * y for y in b)
    return math.sqrt(num / den), max(abs(x - y) for x, y in zip(a, b)) / max(abs(y) for y in b)


P()
P("## Wakes")
P()
P(
    "Probe u_y (period with a 20 % hysteresis, amplitude, second half of the run) "
    "and forces on each cylinder (time series every 10 steps; mean drag and "
    "lift amplitude and lift period over the second half)."
)
P()
P(
    "| Case | Variant | probe period | probe amp. | drag L2 (series) | lift L2 (series) | lift Linf (series) | mean drag | lift amp. | lift period |"
)
P("|---|---|---|---|---|---|---|---|---|---|")
WK = {}
for c in WAKE:
    for v in VARS + ["fp64rev"]:
        t, u = probe(c, v, "probe.csv")
        tr, ur = probe(c, v, "probe_ref.csv")
        (p, a), (pr, ar) = wave_hyst(t, u), wave_hyst(tr, ur)
        F = forces(c, v)
        for k in sorted(F):
            d = F[k]
            h = len(d["t"]) // 2
            ex, _ = series_err(d["fx"], d["fxr"])
            ey, eyi = series_err(d["fy"], d["fyr"])
            md, mdr = sum(d["fx"][h:]) / (len(d["t"]) - h), sum(d["fxr"][h:]) / (len(d["t"]) - h)
            lp, la = wave_hyst(d["t"], d["fy"])
            lpr, lar = wave_hyst(d["t"], d["fyr"])
            row = dict(
                per=abs(p - pr) / pr,
                amp=abs(a - ar) / ar,
                dl2=ex,
                ll2=ey,
                lli=eyi,
                md=abs(md - mdr) / abs(mdr),
                la=abs(la - lar) / lar,
                lp=abs(lp - lpr) / lpr,
                St=None,
            )
            WK[(c, v, k)] = row
            P(
                "| %s cyl %d | %s | %s | %s | %s | %s | %s | %s | %s | %s |"
                % (
                    SHORT[c],
                    k + 1,
                    v,
                    g(row["per"]),
                    g(row["amp"]),
                    g(ex),
                    g(ey),
                    g(eyi),
                    g(row["md"]),
                    g(row["la"]),
                    g(row["lp"]),
                )
            )

# drift of the pointwise field error in the wakes, for a figure
with open(os.path.join(out, "wake_drift.csv"), "w") as fo:
    fo.write("case,variant,iter,e_u\n")
    for c in WAKE:
        for v in VARS + ["fp64rev"]:
            for r in read(os.path.join(work, c, v, "verify.csv")):
                if r["qty"] == "u" and int(r["iter"]) > 0:
                    fo.write(
                        "%s,%s,%s,%.4e\n" % (c, v, r["iter"], math.sqrt(float(r["num"]) / float(r["den"])))
                    )

# ---------------------------------------------------------------- one step
P()
P("## One step against accumulated")
P()
P(
    "At each snapshot: one step of the scheme and one FP64 step from the same "
    "(test) state, against each other, and the accumulated error of the test "
    "state against FP64. Relative L2, mean over the snapshots; ratio = "
    "accumulated / one step."
)
P()
P(
    "| Case | Variant | u one step | u accum. | pop one step | pop accum. | ratio | fneq one step | fneq accum. | ratio |"
)
P("|---|---|---|---|---|---|---|---|---|---|")
OS = {}
for c in CASES:
    for v in VARS + ["fp64rev"]:
        rows = read(os.path.join(work, c, v, "onestep.csv"))
        st = {}
        for q in ("u", "pop", "fneq"):
            rq = [r for r in rows if r["qty"] == q and float(r["den"]) > 0]
            one = [math.sqrt(float(r["one_num"]) / float(r["den"])) for r in rq]
            acc = [math.sqrt(float(r["acc_num"]) / float(r["den"])) for r in rq]
            st[q] = (sum(one) / len(one), sum(acc) / len(acc), [int(r["iter"]) for r in rq], one, acc)
        OS[(c, v)] = st
        rat = lambda q: st[q][1] / st[q][0] if st[q][0] > 0 else float("inf")
        P(
            "| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |"
            % (
                SHORT[c],
                v,
                g(st["u"][0]),
                g(st["u"][1]),
                g(st["pop"][0]),
                g(st["pop"][1]),
                "%.1f" % rat("pop"),
                g(st["fneq"][0]),
                g(st["fneq"][1]),
                "%.1f" % rat("fneq"),
            )
        )
with open(os.path.join(out, "onestep.csv"), "w") as fo:
    fo.write("case,variant,qty,iter,one,acc\n")
    for (c, v), st in OS.items():
        for q in ("u", "pop", "fneq"):
            for it, o, a in zip(st[q][2], st[q][3], st[q][4]):
                fo.write("%s,%s,%s,%d,%.4e,%.4e\n" % (c, v, q, it, o, a))


# ---------------------------------------------------------------- maps
def read_map(path):
    return [[float(x) for x in line.split(",")] for line in open(path) if line.strip()]


def viridis(t):
    pts = [
        (0.267, 0.005, 0.329),
        (0.283, 0.141, 0.458),
        (0.254, 0.265, 0.530),
        (0.207, 0.372, 0.553),
        (0.164, 0.471, 0.558),
        (0.128, 0.567, 0.551),
        (0.135, 0.659, 0.518),
        (0.267, 0.749, 0.441),
        (0.478, 0.821, 0.318),
        (0.741, 0.873, 0.150),
        (0.993, 0.906, 0.144),
    ]
    t = min(max(t, 0.0), 1.0) * (len(pts) - 1)
    i = min(int(t), len(pts) - 2)
    f = t - i
    return tuple(int(255 * (pts[i][j] * (1 - f) + pts[i + 1][j] * f)) for j in range(3))


def write_png(path, grid, lo, hi, scale):
    """log10 colour map, y up, obstacle cells grey; each cell scale x scale px"""
    ny, nx = len(grid), len(grid[0])
    raw = bytearray()
    for y in range(ny - 1, -1, -1):
        row = bytearray()
        for x in range(nx):
            v = grid[y][x]
            if v != v:
                px = (150, 150, 150)
            else:
                lv = math.log10(v) if v > 0 else lo
                px = viridis((lv - lo) / (hi - lo))
            row += bytes(px) * scale
        for _ in range(scale):
            raw += b"\x00" + row

    def chunk(t, d):
        c = struct.pack(">I", len(d)) + t + d
        return c + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n" + chunk(
        b"IHDR", struct.pack(">IIBBBBB", nx * scale, ny * scale, 8, 2, 0, 0, 0)
    )
    png += chunk(b"IDAT", zlib.compress(bytes(raw), 9)) + chunk(b"IEND", b"")
    open(path, "wb").write(png)


MAPS = [(c, it) for c, it in (("cavity", 50000), ("cyl1", 20000)) if c in CASES]
P()
P("## Error maps")
P()
for c, it in MAPS:
    allv = []
    grids = {}
    for v in VARS:
        for kind in ("du", "dfneq"):
            gr = read_map(os.path.join(work, c, v, "maps", "%s_%d.csv" % (kind, it)))
            grids[(v, kind)] = gr
    ur = read_map(os.path.join(work, c, VARS[0], "maps", "uref_%d.csv" % it))
    umax = max(x for r in ur for x in r if x == x)
    for kind in ("du", "dfneq"):
        vals = [x for v in VARS for r in grids[(v, kind)] for x in r if x == x and x > 0]
        hi = math.ceil(math.log10(max(vals)))
        lo = hi - 4
        for v in VARS:
            gr = grids[(v, kind)]
            if kind == "du":
                gr = [[x / umax if x == x else x for x in r] for r in gr]
            write_png(
                os.path.join(out, "map_%s_%s_%s.png" % (c, kind, v)),
                gr,
                lo - (math.log10(umax) if kind == "du" else 0),
                hi - (math.log10(umax) if kind == "du" else 0),
                4 if c != "cyl1" else 2,
            )
        P(
            "- %s at %d, %s: colour range 1e%d to 1e%d%s"
            % (
                c,
                it,
                kind,
                lo - (round(math.log10(umax)) if kind == "du" else 0),
                hi - (round(math.log10(umax)) if kind == "du" else 0),
                " (relative to max |u|)" if kind == "du" else "",
            )
        )
with open(os.path.join(out, "map_ranges.csv"), "w") as fo:
    fo.write("case,iter,kind,lo,hi\n")
    for c, it in MAPS:
        ur = read_map(os.path.join(work, c, VARS[0], "maps", "uref_%d.csv" % it))
        umax = max(x for r in ur for x in r if x == x)
        for kind in ("du", "dfneq"):
            vals = [
                x
                for v in VARS
                for r in read_map(os.path.join(work, c, v, "maps", "%s_%d.csv" % (kind, it)))
                for x in r
                if x == x and x > 0
            ]
            hi = math.ceil(math.log10(max(vals)))
            sh = math.log10(umax) if kind == "du" else 0
            fo.write("%s,%d,%s,%.4f,%.4f\n" % (c, it, kind, hi - 4 - sh, hi - sh))


# ---------------------------------------------------------------- FP64 itself
def fld(case, name, it):
    d = os.path.join(f64, case, "fields", "iter_%08d" % it)
    return read_map(os.path.join(d, name))


def last_iter(case):
    its = sorted(int(x[5:]) for x in os.listdir(os.path.join(f64, case, "fields")))
    return its[-1]


def rel_l2(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)) / sum(y * y for y in b))


def fp64_checks():
    """FP64 against analytic and benchmark solutions (needs all six flows)."""
    P()
    P("## FP64 against analytic and benchmark solutions")
    P()
    V64 = {}
    for c, umax in (("poiseuille", 0.01), ("couette", 0.01)):
        it = last_iter(c)
        ux = fld(c, "ux_final.csv", it)
        ny = len(ux)
        h = ny - 2
        num, ana = [], []
        for y in range(1, ny - 1):
            yy = y - 0.5  # halfway bounce-back: walls at y = 0.5 and ny - 1.5
            a = umax * 4 * yy * (h - yy) / h**2 if c == "poiseuille" else umax * yy / h
            num.append(sum(ux[y]) / len(ux[y]))
            ana.append(a)
        V64[c] = rel_l2(num, ana)
        P("- %s: relative L2 of u_x against the analytic profile at step %d: %.1e" % (c, it, V64[c]))

    # Taylor-Green: amplitude decays as exp(-2 nu k^2 t), nu = 1/6 at omega = 1
    it = last_iter("taylor_green")
    ux, uy = fld("taylor_green", "ux_final.csv", it), fld("taylor_green", "uy_final.csv", it)
    n = len(ux)
    nu, k = (1 / 1.0 - 0.5) / 3, 2 * math.pi / n
    dec = 0.01 * math.exp(-2 * nu * k * k * it)
    num, ana = [], []
    for y in range(n):
        for x in range(n):
            num += [ux[y][x], uy[y][x]]
            ana += [-dec * math.cos(k * x) * math.sin(k * y), dec * math.sin(k * x) * math.cos(k * y)]
    V64["taylor_green"] = rel_l2(num, ana)
    P(
        "- Taylor-Green: relative L2 of u against the decaying analytic field at step %d: %.1e"
        % (it, V64["taylor_green"])
    )

    # Cavity: u on the vertical centre line against Ghia et al. (1982), Re = 100
    GHIA = [
        (1.0000, 1.0),
        (0.9766, 0.84123),
        (0.9688, 0.78871),
        (0.9609, 0.73722),
        (0.9531, 0.68717),
        (0.8516, 0.23151),
        (0.7344, 0.00332),
        (0.6172, -0.13641),
        (0.5000, -0.20581),
        (0.4531, -0.21090),
        (0.2813, -0.15662),
        (0.1719, -0.10150),
        (0.1016, -0.06434),
        (0.0703, -0.04775),
        (0.0625, -0.04192),
        (0.0547, -0.03717),
        (0.0000, 0.0),
    ]
    it = last_iter("cavity")
    ux = fld("cavity", "ux_final.csv", it)
    ny, nx = len(ux), len(ux[0])
    L = nx - 2
    xc = (nx - 1) / 2.0  # centre line between the two middle columns
    prof = []
    for y in range(1, ny - 1):
        a, b = ux[y][int(math.floor(xc))], ux[y][int(math.ceil(xc))]
        prof.append(((y - 0.5) / L, 0.5 * (a + b) / 0.1))
    prof = [(0.0, 0.0)] + prof + [(1.0, 1.0)]
    dev = 0
    for yg, ug in GHIA:
        for (y0, u0), (y1, u1) in zip(prof, prof[1:]):
            if y0 <= yg <= y1:
                ui = u0 + (u1 - u0) * (yg - y0) / (y1 - y0) if y1 > y0 else u0
                dev = max(dev, abs(ui - ug))
                break
    V64["cavity"] = dev
    P(
        "- Cavity: largest deviation of u/U_lid on the vertical centre line from Ghia et al. (Re 100), "
        "17 points, at step %d: %.3f" % (it, dev)
    )
    with open(os.path.join(out, "cavity_ghia.csv"), "w") as fo:
        fo.write("y,u\n")
        for y, u in prof:
            fo.write("%.5f,%.5f\n" % (y, u))

    # Cylinder: Strouhal number St = f D / u_mean, u_mean from the flux at the inlet column
    for c, r in (("cyl1", 8), ("cyl2c", 9)):
        it = last_iter(c)
        ux = fld(c, "ux_final.csv", it)
        ny = len(ux)
        um = sum(ux[y][0] for y in range(1, ny - 1)) / (ny - 2)
        t, u = probe(c, "fp64rev", "probe_ref.csv")
        per, _ = wave_hyst(t, u)
        D = 2 * r + 1
        St = D / (per * um)
        V64[c] = (St, um, per, D / (ny - 2))
        P(
            "- %s: u_mean %.4f, Re_D %.0f, period %.0f steps, St = %.3f, blockage D/H = %.2f"
            % (
                c,
                um,
                um
                * D
                / (
                    (
                        1 / float(open(os.path.join(f64, c + ".log")).read().split("omega ")[1].split()[0])
                        - 0.5
                    )
                    / 3
                ),
                per,
                St,
                D / (ny - 2),
            )
        )


if len(CASES) == 6:
    fp64_checks()

open(os.path.join(out, "ver_tables.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))


# ---------------------------------------------------------------- LaTeX tables
def tx(x):
    if x != x:
        return "--"
    if x == 0:
        return "0"
    m, e = ("%.1e" % x).split("e")
    return "$%s{\\cdot}10^{%d}$" % (m, int(e))


VT = {"design": "design", "bfp_dir32_m14_sr": "dir.\\ 14b", "fp16s_sr": "FP16S"}
with open(os.path.join(out, "ver_fields.tex"), "w") as fo:
    for c in CASES:
        for j, v in enumerate(VARS):
            e = FE[(c, v)]
            cells = []
            for q in ("u", "rho", "pop", "fneq", "tau"):
                if q in e:
                    cells += [tx(e[q]["l2"]), tx(e[q]["linf"])]
                else:
                    cells += ["--", "--"]
            name = (
                (
                    "\\multirow{3}{*}{%s}"
                    % {
                        "poiseuille": "Poiseuille",
                        "couette": "Couette",
                        "taylor_green": "Taylor--Green",
                        "cavity": "Cavity",
                        "cyl1": "Cylinder",
                        "cyl2c": "2 cylinders",
                    }[c]
                )
                if j == 0
                else ""
            )
            fo.write("%s & %s & %s \\\\\n" % (name, VT[v], " & ".join(cells)))
        if c != CASES[-1]:
            fo.write("\\midrule\n")
with open(os.path.join(out, "ver_forces.tex"), "w") as fo:
    for c in WAKE:
        for v in VARS + ["fp64rev"]:
            for k in (0, 1):
                if (c, v, k) not in WK:
                    continue
                r = WK[(c, v, k)]
                nm = {"cyl1": "single", "cyl2c": "tandem %d" % (k + 1)}[c]
                fo.write(
                    "%s & %s & %s & %s & %s & %s & %s \\\\\n"
                    % (
                        nm,
                        VT.get(v, "FP64 rev."),
                        tx(r["md"]),
                        tx(r["la"]),
                        tx(r["lp"]),
                        tx(r["dl2"]),
                        tx(r["ll2"]),
                    )
                )
        if c == "cyl1":
            fo.write("\\midrule\n")

# wide tables for pgfplots
KEY = {"design": "des", "bfp_dir32_m14_sr": "dir", "fp16s_sr": "fp16s", "fp64rev": "rev"}
for c in [x for x in ("cavity", "cyl2c") if x in CASES]:
    cols, its = {}, None
    for v in VARS + ["fp64rev"]:
        for q in ("u", "pop", "fneq"):
            its, one, acc = OS[(c, v)][q][2], OS[(c, v)][q][3], OS[(c, v)][q][4]
            cols["%s_%s_one" % (KEY[v], q)] = one
            cols["%s_%s_acc" % (KEY[v], q)] = acc
    with open(os.path.join(out, "onestep_%s.csv" % c), "w") as fo:
        fo.write("iter," + ",".join(cols) + "\n")
        for j, it in enumerate(its):
            fo.write("%d," % it + ",".join("%.4e" % max(cols[k][j], 1e-17) for k in cols) + "\n")
for c in WAKE:
    cols = {}
    for v in VARS + ["fp64rev"]:
        rows = [
            r for r in read(os.path.join(work, c, v, "verify.csv")) if r["qty"] == "u" and int(r["iter"]) > 0
        ]
        its = [int(r["iter"]) for r in rows]
        cols[KEY[v]] = [math.sqrt(float(r["num"]) / float(r["den"])) for r in rows]
    with open(os.path.join(out, "wake_u_%s.csv" % c), "w") as fo:
        fo.write("iter," + ",".join(cols) + "\n")
        for j, it in enumerate(its):
            fo.write("%d," % it + ",".join("%.4e" % cols[k][j] for k in cols) + "\n")
