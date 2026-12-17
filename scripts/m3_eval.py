#!/usr/bin/env python3
"""M3 evaluation: verdict against the tolerances (as m2_eval.py), mass
and momentum drift, share of exact corrections.

    m3_eval.py WORK ERROR_CONTROL_DIR
"""

import csv, os, sys

work, e0 = sys.argv[1], sys.argv[2]
sys.path.insert(0, e0)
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
RUNS = [
    r
    for m in (12, 14, 16)
    for r in ["%s_m%d%s" % (mode, m, sr) for mode in ("plain", "cons") for sr in ("", "_sr")]
    + ["cons2_m%d" % m]
]


def wave_hyst(t, u, hyst=0.2):
    """period with a hysteresis on the crossings (robust to SR noise)"""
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
        mass=float(last["mass_drift"]), exact=float(last["frac_exact"]), corr=float(last["mean_corr"])
    )
    if case in ("cyl1", "cyl2c"):
        t, u = wake_period.read(os.path.join(d, "probe.csv"), case)
        tr, ur = wake_period.read(os.path.join(d, "probe_ref.csv"), case)
        p = wake_period.probe(os.path.join(d, "probe.csv"), os.path.join(d, "probe_ref.csv"), case, compare)
        ph, prh = wave_hyst(t, u), wave_hyst(tr, ur)
        ep = abs(ph - prh) / prh
        w = max(ep / wake_period.eps_period(case, EPS_P), p["e_amp"] / EPS_A)
        info["detail"] = "per %.1e (compare.py %.1e) amp %.1e" % (ep, p["e_period"], p["e_amp"])
        return (w if w == w else float("inf")), info
    w = max(float(r["e_u_l2"]) for r in rows if int(r["iter"]) > 0) / EPS_U
    return (w if w == w else float("inf")), info


res = {(c, r): verdict(c, r) for c in CASES for r in RUNS}


def cell(v):
    if v is None:
        return "-"
    s = "%.2g" % v[0] if v[0] < 1e3 else ">1e3"
    return ("**%s**" % s) if v[0] <= 1 else s


print("\n### e / eps (bold: passes); wake period with hysteresis\n")
print("| Run | bits | " + " | ".join(SHORT[c] for c in CASES) + " | all pass |")
print("|---|---|" + "---|" * (len(CASES) + 1))
for r in RUNS:
    m = int(r.split("_m")[1].split("_")[0])
    vs = [res[(c, r)] for c in CASES]
    ok = all(v and v[0] <= 1 for v in vs)
    print(
        "| %s | %.2f | " % (r, m + 8 / 9)
        + " | ".join(cell(v) for v in vs)
        + " | %s |" % ("yes" if ok else "no")
    )

print("\n### Total mass drift at the end (sum of h over the lattice)\n")
print("| Run | " + " | ".join(SHORT[c] for c in CASES) + " |")
print("|---|" + "---|" * len(CASES))
for r in RUNS:
    print(
        "| %s | " % r
        + " | ".join("%.1e" % res[(c, r)][1]["mass"] if res[(c, r)] else "-" for c in CASES)
        + " |"
    )

print(
    "\n### Share of cell updates with an exact correction; mean |change| of the elements per cell (units)\n"
)
print("| Run | " + " | ".join(SHORT[c] for c in CASES) + " |")
print("|---|" + "---|" * len(CASES))
for r in RUNS:
    if not r.startswith("cons"):
        continue
    print(
        "| %s | " % r
        + " | ".join(
            "%.3f / %.1f" % (res[(c, r)][1]["exact"], res[(c, r)][1]["corr"]) if res[(c, r)] else "-"
            for c in CASES
        )
        + " |"
    )

print("\n### Wakes\n")
print("| Run | Cyl1 | Cyl2 |\n|---|---|---|")
for r in RUNS:
    a, b = res[("cyl1", r)], res[("cyl2c", r)]
    print("| %s | %s | %s |" % (r, a[1]["detail"] if a else "-", b[1]["detail"] if b else "-"))

print("\n### tg_long (64x64, omega 1.95, 10^6 steps): drift of the lattice totals\n")
print(
    "| Run | iter | mass | jx | jy | FP64 mass | FP64 jx | exact share |\n|---|---|---|---|---|---|---|---|"
)
for r in sorted(
    os.listdir(os.path.join(work, "tg_long")) if os.path.isdir(os.path.join(work, "tg_long")) else []
):
    f = os.path.join(work, "tg_long", r, "m3.csv")
    if not os.path.exists(f):
        continue
    rows = list(csv.DictReader(open(f)))
    for row in (rows[len(rows) // 2 - 1], rows[-1]):
        print(
            "| %s | %s | %.2e | %.2e | %.2e | %.2e | %.2e | %.4f |"
            % (
                r,
                row["iter"],
                float(row["mass_drift"]),
                float(row["jx_drift"]),
                float(row["jy_drift"]),
                float(row["mass_drift_ref"]),
                float(row["jx_drift_ref"]),
                float(row["frac_exact"]),
            )
        )
