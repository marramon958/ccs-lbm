#!/usr/bin/env python3
"""Verdicts of the GPU runs of g2b_sweep.sh against the tolerances of the
paper, as scripts/m2_eval.py does it for the CPU runs.

    g2_eval.py WORK REPO_ROOT RUN:LABEL:BITS ...

REPO_ROOT holds error_control/compare.py. Tolerances: relative L2 error of
u 1e-3 (worst snapshot after 0), wake period 1e-3, wake amplitude 1e-2;
e/eps <= 1 passes.
"""
import csv, os, sys

if len(sys.argv) < 4:
    sys.exit(__doc__)
work, e0 = sys.argv[1], sys.argv[2]
sys.path.insert(0, os.path.join(e0, "error_control"))
sys.path.insert(0, e0)
import compare

EPS_U, EPS_P, EPS_A = 1e-3, 1e-3, 1e-2
CASES = ["poiseuille", "couette", "taylor_green", "cavity", "cyl1", "cyl2"]
SHORT = {"poiseuille": "Pois.", "couette": "Couette", "taylor_green": "TG",
         "cavity": "Cavity", "cyl1": "Cyl1", "cyl2": "Cyl2"}
WAKE = {"cyl1", "cyl2"}
RUNS = [(a.split(":")[0], a.split(":")[1], float(a.split(":")[2])) for a in sys.argv[3:]]


def verdict(case, run):
    d = os.path.join(work, case, run)
    if not os.path.exists(os.path.join(d, "done")):
        return None
    rows = list(csv.DictReader(open(os.path.join(d, "m2.csv"))))
    drift = float(rows[-1]["mass_drift"])
    if case in WAKE:
        p = compare.probe(os.path.join(d, "probe.csv"), os.path.join(d, "probe_ref.csv"), 1)
        w = max(p["e_period"] / EPS_P, p["e_amp"] / EPS_A)
        return (float("inf") if w != w else w), "per %.1e amp %.1e" % (p["e_period"], p["e_amp"]), drift
    w = max(float(r["e_u_l2"]) for r in rows if int(r["iter"]) > 0) / EPS_U
    return (float("inf") if w != w else w), "", drift


def cell(v):
    if v is None:
        return "-"
    s = "%.2g" % v[0] if v[0] < 1e3 else ">1e3"
    return ("**%s**" % s) if v[0] <= 1.0 else s


res = {(c, r): verdict(c, r) for c in CASES for r, _, _ in RUNS}
print("### e / eps per case (bold: passes, <= 1)\n")
print("| Format | bits | " + " | ".join(SHORT[c] for c in CASES) + " | all pass |")
print("|---|---|" + "---|" * (len(CASES) + 1))
for r, name, bits in RUNS:
    vs = [res[(c, r)] for c in CASES]
    ok = all(v and v[0] <= 1 for v in vs)
    print("| %s | %g | " % (name, bits) + " | ".join(cell(v) for v in vs) + " | %s |" % ("yes" if ok else "no"))
print("\n### Wakes: relative error of period and amplitude against FP64\n")
print("| Run | Cyl1 | Cyl2 |\n|---|---|---|")
for r, name, _ in RUNS:
    a, b = res[("cyl1", r)], res[("cyl2", r)]
    print("| %s | %s | %s |" % (name, a[1] if a else "-", b[1] if b else "-"))
print("\n### Total mass drift at the end of the run\n")
print("| Run | " + " | ".join(SHORT[c] for c in CASES) + " |")
print("|---|" + "---|" * len(CASES))
for r, name, _ in RUNS:
    print("| %s | " % name + " | ".join("%.1e" % res[(c, r)][2] if res[(c, r)] else "-" for c in CASES) + " |")
