#!/usr/bin/env python3
"""f - f^eq on its own scale: accuracy against
eps = max(0.1 d, 1e-3) and bits per population.

    neq_eval.py DREF WORK OUT.md

DREF: output of scripts/dref_sweep.sh (CASE/dref.csv, d per snapshot);
WORK: output of scripts/neq_sweep.sh (CASE/VARIANT/verify.csv, m3.csv,
probe*.csv). Steady flows: worst e / eps over the snapshots for u, f - f^eq
and the wall shear, with the d of each snapshot. Wakes: relative error of the
probe period and amplitude (second half, 20 % hysteresis, as ver_eval.py)
against eps = 1e-3. Bits: mean over the snapshots of the packed, burst and
allocated bits per population written in m3.csv. Plain Python.
"""

import csv, math, os, re, sys

import wake_period

dref, work, outp = sys.argv[1:4]
STEADY = ["poiseuille", "couette", "taylor_green", "cavity"]
WAKE = ["cyl1", "cyl2c"]
# CASES=a,b (environment): only these cases
SEL = [x for x in re.split(r"[,\s]+", os.environ.get("CASES", "")) if x]
if SEL:
    STEADY = [c for c in STEADY if c in SEL]
    WAKE = [c for c in WAKE if c in SEL]
SHORT = {
    "poiseuille": "Pois.",
    "couette": "Couette",
    "taylor_green": "TG",
    "cavity": "Cavity",
    "cyl1": "Cyl1",
    "cyl2c": "Cyl2",
}
ESTEP = {"poiseuille": 18, "couette": 18, "taylor_green": 18, "cavity": 14, "cyl1": 15, "cyl2c": 15}
VARS = (
    ["design", "design_nd"]
    + ["neq_d%d" % d for d in (0, 2, 4, 5, 6, 7, 8)]
    + ["neq_nd%d" % d for d in (0, 4, 6, 8)]
)
FLOOR = 1e-3
L = []


def rel(r):
    return math.sqrt(float(r["num"]) / float(r["den"])) if float(r["den"]) > 0 else float("nan")


def series(path, q):
    return dict(
        (int(r["iter"]), rel(r)) for r in csv.DictReader(open(path)) if r["qty"] == q and int(r["iter"]) > 0
    )


def worst(c, v, q):
    p = os.path.join(work, c, v, "verify.csv")
    if not os.path.exists(p):
        return float("nan")
    e, d = series(p, q), D[c][q]
    w = float("nan")
    for it, ev in e.items():
        if it in d and ev == ev:
            x = ev / max(0.1 * d[it], FLOOR)
            w = x if w != w else max(w, x)
    return w


def wave(t, u, hyst=0.2):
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
    return ((ups[-1] - ups[0]) / (len(ups) - 1) if len(ups) > 2 else float("nan")), a


def probe(c, v, name):
    return wake_period.read(os.path.join(work, c, v, name), c)


def wake_err(c, v):
    try:
        (p, a), (pr, ar) = wave(*probe(c, v, "probe.csv")), wave(*probe(c, v, "probe_ref.csv"))
    except (OSError, ValueError):
        return float("nan"), float("nan")
    return abs(p - pr) / pr / wake_period.eps_period(c, FLOOR), abs(a - ar) / ar / FLOOR


def bits(c, v):
    p = os.path.join(work, c, v, "m3.csv")
    if not os.path.exists(p):
        return [float("nan")] * 3
    r = list(csv.DictReader(open(p)))
    return [sum(float(x[k]) for x in r) / len(r) for k in ("bits_pop", "burst_pop", "store_pop")]


def mass(c, v):
    p = os.path.join(work, c, v, "m3.csv")
    if not os.path.exists(p):
        return float("nan")
    return max(abs(float(x["mass_drift"])) for x in csv.DictReader(open(p)))


def f2(x):
    return "--" if x != x else ("**%.2f**" % x if x <= 1 else "%.2f" % x)


def vname(v):
    if v == "design":
        return "design point (E, dither)"
    if v == "design_nd":
        return "design point (E, no dither)"
    nd = v.startswith("neq_nd")
    return "f - f^eq, E + %s%s" % (v[6:] if nd else v[5:], ", no dither" if nd else ", dither")


D = {
    c: {q: series(os.path.join(dref, c, "dref.csv"), q) for q in ("u", "fneq", "tau")} for c in STEADY + WAKE
}

L.append(
    "Step 2^-E with E = %s; bold: e / eps <= 1."
    % ", ".join("%d (%s)" % (ESTEP[c], SHORT[c]) for c in STEADY + WAKE)
)
L.append("")
for q, qn in (("u", "u"), ("fneq", "f - f^eq"), ("tau", "wall shear")):
    cs = STEADY if q != "tau" else ["poiseuille", "couette", "cavity"]
    if q == "u":
        cs = STEADY + WAKE
    L.append("### e / eps of %s, eps = max(0.1 d, 1e-3), worst snapshot" % qn)
    L.append("")
    L.append("| Variant | " + " | ".join(SHORT[c] for c in cs) + " |")
    L.append("|---|" + "---|" * len(cs))
    for v in VARS:
        L.append("| %s | %s |" % (vname(v), " | ".join(f2(worst(c, v, q)) for c in cs)))
    L.append("")

L.append("### Wakes: probe period and amplitude, relative error / 1e-3")
L.append("")
L.append("| Variant | " + " | ".join("%s period | %s amp." % (SHORT[c], SHORT[c]) for c in WAKE) + " |")
L.append("|---|" + "---|" * (2 * len(WAKE)))
for v in VARS:
    cells = []
    for c in WAKE:
        cells += [f2(x) for x in wake_err(c, v)]
    L.append("| %s | %s |" % (vname(v), " | ".join(cells)))
L.append("")

for k, title in (
    (0, "packed (fields + tags)"),
    (1, "read in 512-bit bursts per 8x8 tile"),
    (2, "allocated (largest burst count per tile)"),
):
    L.append("### Bits per population, %s, mean over the snapshots (FP16: 16)" % title)
    L.append("")
    L.append("| Variant | " + " | ".join(SHORT[c] for c in STEADY + WAKE) + " |")
    L.append("|---|" + "---|" * len(STEADY + WAKE))
    for v in VARS:
        L.append("| %s | %s |" % (vname(v), " | ".join("%.2f" % bits(c, v)[k] for c in STEADY + WAKE)))
    L.append("")

L.append("### Largest |mass drift| (sum over the grid, lattice units)")
L.append("")
L.append("| Variant | " + " | ".join(SHORT[c] for c in STEADY + WAKE) + " |")
L.append("|---|" + "---|" * len(STEADY + WAKE))
for v in VARS:
    L.append("| %s | %s |" % (vname(v), " | ".join("%.1e" % mass(c, v) for c in STEADY + WAKE)))
L.append("")
open(outp, "w").write("\n".join(L) + "\n")
