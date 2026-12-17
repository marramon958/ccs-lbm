#!/usr/bin/env python3
"""M4 evaluation: verdict against the tolerances (as m3_eval.py) and the
cost in bits per population of the width-per-block runs: packed (9 w + tag
per cell), read in 512-bit bursts per 8x8 tile, and allocated at each tile's
largest size.

    m4_eval.py WORK ERROR_CONTROL_DIR [--runs R1,R2,...]
"""

import csv, math, os, sys

work, e0 = sys.argv[1], sys.argv[2]
sys.path.insert(0, e0)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare
import wake_period

EPS_U, EPS_P, EPS_A = 1e-3, 1e-3, 1e-2
CASES = ["poiseuille", "couette", "taylor_green", "cavity", "cyl1", "cyl2c"]
SHORT = {
    "poiseuille": "Pois.",
    "couette": "Couette",
    "taylor_green": "TG",
    "cavity": "Cavity",
    "cyl1": "Cyl1",
    "cyl2c": "Cyl2",
}
RUNS = (
    ["cons2_k%d" % k for k in (8, 9, 10, 11, 12)]
    + ["cons2d_k%d" % k for k in (9, 10)]
    + ["plain_k%d_sr" % k for k in (9, 10, 11, 12)]
)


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
    return (ups[-1] - ups[0]) / (len(ups) - 1) if len(ups) > 2 else float("nan")


def verdict(case, run):
    d = os.path.join(work, case, run)
    if not os.path.exists(os.path.join(d, "done")):
        return None
    rows = list(csv.DictReader(open(os.path.join(d, "m3.csv"))))
    last = rows[-1]
    info = dict(
        mass=float(last["mass_drift"]),
        exact=float(last["frac_exact"]),
        bits=sum(float(r["bits_pop"]) for r in rows) / len(rows),
        burst=sum(float(r["burst_pop"]) for r in rows) / len(rows),
        store=float(last["store_pop"]),
        shift=float(last["frac_shift"]),
        hist={
            int(r["width"]): int(r["updates"]) for r in csv.DictReader(open(os.path.join(d, "m4_hist.csv")))
        },
    )
    if case in ("cyl1", "cyl2c"):
        t, u = wake_period.read(os.path.join(d, "probe.csv"), case)
        tr, ur = wake_period.read(os.path.join(d, "probe_ref.csv"), case)
        p = wake_period.probe(os.path.join(d, "probe.csv"), os.path.join(d, "probe_ref.csv"), case, compare)
        ep = abs(wave_hyst(t, u) - wave_hyst(tr, ur)) / wave_hyst(tr, ur)
        w = max(ep / wake_period.eps_period(case, EPS_P), p["e_amp"] / EPS_A)
        return (w if w == w else float("inf")), info
    w = max(float(r["e_u_l2"]) for r in rows if int(r["iter"]) > 0) / EPS_U
    return (w if w == w else float("inf")), info


if "--runs" in sys.argv:  # e.g. --runs hw0_f8,hw1_f8 (M5a)
    RUNS = sys.argv[sys.argv.index("--runs") + 1].split(",")
res = {(c, r): verdict(c, r) for c in CASES for r in RUNS}


def cell(v, f):
    if v is None:
        return "-"
    s = f(v)
    return "**%s**" % s if v[0] <= 1 else s


def g(x):
    return "%.2g" % x


def uniform_burst(bits_cell, cells=64):
    """uniform cell format in the same 8x8 tile, 512-bit bursts.  A fixed-size
    format needs no per-tile offset (the tile address is computed), so none is
    charged; only the variable-width runs carry the 32-bit offset."""
    return math.ceil(bits_cell * cells / 512) * 512 / (9 * cells)


print("### e / eps (bold: passes)\n")
print("| Run | " + " | ".join(SHORT[c] for c in CASES) + " | all pass |")
print("|---|" + "---|" * (len(CASES) + 1))
for r in RUNS:
    vs = [res[(c, r)] for c in CASES]
    ok = all(v and v[0] <= 1 for v in vs)
    print(
        "| %s | " % r
        + " | ".join(cell(v, lambda v: g(v[0])) for v in vs)
        + " | %s |" % ("yes" if ok else "no")
    )

for key, title in (
    ("bits", "packed bits per population (9 w + 4 per cell), mean over the snapshots"),
    ("burst", "bits per population read in 512-bit bursts per 8x8 tile, mean over the snapshots"),
    ("store", "bits per population allocated (each tile at its largest size), end of run"),
):
    print("\n### %s\n" % title.capitalize())
    print("| Run | " + " | ".join(SHORT[c] for c in CASES) + " |")
    print("|---|" + "---|" * len(CASES))
    for r in RUNS:
        print(
            "| %s | " % r + " | ".join(cell(res[(c, r)], lambda v: "%.2f" % v[1][key]) for c in CASES) + " |"
        )

print(
    "\n### Mass drift at the end; share of exact updates (cons2); share of escaped (coarser step) updates\n"
)
print("| Run | " + " | ".join(SHORT[c] for c in CASES) + " |")
print("|---|" + "---|" * len(CASES))
for r in RUNS:
    print(
        "| %s | " % r
        + " | ".join(
            "-"
            if not res[(c, r)]
            else "%.1e / %.3f / %.0e"
            % (res[(c, r)][1]["mass"], res[(c, r)][1]["exact"], res[(c, r)][1]["shift"])
            for c in CASES
        )
        + " |"
    )

print("\n### Cheapest passing run per case\n")
print("| Case | run | e/eps | packed | burst | allocated |")
print("|---|---|---|---|---|---|")
for c in CASES:
    for pref in ("cons2_", "cons2d", "plain"):
        best = None
        for r in RUNS:
            v = res[(c, r)]
            if (
                r.startswith(pref)
                and v
                and v[0] <= 1
                and (best is None or v[1]["burst"] < best[1][1]["burst"])
            ):
                best = (r, v)
        if best:
            r, v = best
            print(
                "| %s | %s | %.2g | %.2f | %.2f | %.2f |"
                % (SHORT[c], r, v[0], v[1]["bits"], v[1]["burst"], v[1]["store"])
            )

print("\n### Uniform references in the same layout (8x8 tile, 512-bit bursts)\n")
print("| Format | packed | burst |")
print("|---|---|---|")
for name, bc in (
    ("cell block m14 + E8M0 (M3 cons2)", 9 * 14 + 8),
    ("cell block m16 + E8M0", 9 * 16 + 8),
    ("direction block m14 (M2, 32 cells)", 9 * 14 + 9 * 8 / 32),
    ("FP16", 9 * 16),
    ("P16/E5 (21 bits)", 9 * 21),
    ("FP32", 9 * 32),
):
    print("| %s | %.2f | %.2f |" % (name, bc / 9, uniform_burst(bc)))
