#!/usr/bin/env python3
"""M2 evaluation against the tolerances.

    m2_eval.py WORK ERROR_CONTROL_DIR

ERROR_CONTROL_DIR holds error_control/compare.py (for the wake period and amplitude,
the algorithm the paper uses). Tolerances: every case is at the
floor, eps = 1e-3 for the relative L2 error of u (worst snapshot after 0),
1e-3 for the wake period and 1e-2 for the wake amplitude.
"""

import csv, os, re, sys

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
WAKE = {"cyl1", "cyl2c"}
FORMATS = (
    ["fp32", "p24e5", "p16e5", "p12e5", "fp16", "fp16s"]
    + ["bfp_dir32_m%d" % m for m in (8, 10, 12, 14, 16)]
    + ["bfp_cell_g_m%d" % m for m in (10, 12, 14, 16)]
    + ["mxint8", "mxfp8_e4m3", "mxfp6_e2m3"]
)
BITS = {
    "fp32": 32,
    "p24e5": 29,
    "p16e5": 21,
    "p12e5": 17,
    "fp16": 16,
    "fp16s": 16,
    "mxint8": 8.25,
    "mxfp8_e4m3": 8.25,
    "mxfp6_e2m3": 6.25,
}
if os.environ.get("FORMATS"):  # as in m2_sweep.py
    FORMATS = [x for x in re.split(r"[,\s]+", os.environ["FORMATS"]) if x]
for f in FORMATS:
    if f.startswith("zfp"):  # fixed rate, aligned 4 x 4 blocks
        BITS[f] = float(f[3:].rstrip("u"))
for m in (8, 10, 12, 14, 16):
    BITS["bfp_dir32_m%d" % m] = m + 0.25
    BITS["bfp_cell_g_m%d" % m] = m + 8 / 9


def verdict(case, run):
    d = os.path.join(work, case, run)
    if not os.path.exists(os.path.join(d, "done")):
        return None
    rows = list(csv.DictReader(open(os.path.join(d, "m2.csv"))))
    last = rows[-1]
    drift = float(last["mass_drift"])
    if case in WAKE:
        p = wake_period.probe(os.path.join(d, "probe.csv"), os.path.join(d, "probe_ref.csv"), case, compare)
        w = max(p["e_period"] / wake_period.eps_period(case, EPS_P), p["e_amp"] / EPS_A)
        if w != w:  # no shedding detected
            w = float("inf")
        return w, "per %.1e amp %.1e" % (p["e_period"], p["e_amp"]), drift
    w = max(float(r["e_u_l2"]) for r in rows if int(r["iter"]) > 0) / EPS_U
    if w != w:
        w = float("inf")
    return w, "", drift


res = {}
for c in CASES:
    for f in FORMATS:
        for sr in ("", "_sr"):
            v = verdict(c, f + sr)
            if v:
                res[(c, f + sr)] = v


def cell(v):
    if v is None:
        return "-"
    w = v[0]
    s = "%.2g" % w if w < 1e3 else ">1e3"
    return ("**%s**" % s) if w <= 1.0 else s


for sr, title in (("", "nearest even"), ("_sr", "stochastic rounding")):
    print("\n### e / eps, %s (bold: passes, <= 1)\n" % title)
    print("| Format | bits | " + " | ".join(SHORT[c] for c in CASES) + " | all pass |")
    print("|---|---|" + "---|" * (len(CASES) + 1))
    for f in FORMATS:
        if sr and f == "fp32":
            continue
        vs = [res.get((c, f + sr)) for c in CASES]
        ok = all(v and v[0] <= 1 for v in vs)
        print(
            "| %s | %.2f | " % (f, BITS[f])
            + " | ".join(cell(v) for v in vs)
            + " | %s |" % ("yes" if ok else "no")
        )

print("\n### Wakes: relative error of period and amplitude against FP64\n")
print("| Run | Cyl1 | Cyl2 |\n|---|---|---|")
for f in FORMATS:
    for sr in ("", "_sr"):
        a, b = res.get(("cyl1", f + sr)), res.get(("cyl2c", f + sr))
        if a or b:
            print("| %s%s | %s | %s |" % (f, " SR" if sr else "", a[1] if a else "-", b[1] if b else "-"))

print("\n### Total mass drift at the end of the run (lattice sum of h; FP64 reference ~1e-9)\n")
print("| Run | " + " | ".join(SHORT[c] for c in CASES) + " |")
print("|---|" + "---|" * len(CASES))
for f in FORMATS:
    for sr in ("", "_sr"):
        vs = [res.get((c, f + sr)) for c in CASES]
        if any(vs):
            print(
                "| %s%s | " % (f, " SR" if sr else "")
                + " | ".join("%.1e" % v[2] if v else "-" for v in vs)
                + " |"
            )
