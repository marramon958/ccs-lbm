#!/usr/bin/env python3
"""d (FP64 grid N against 2N) of u, f - f^eq and the wall shear, against the
1e-3 floor and the errors of the formats measured by ver_sweep.sh.

    dref_eval.py DREF VER OUT.md

DREF: output of scripts/dref_sweep.sh (CASE/dref.csv); VER: output of
scripts/ver_sweep.sh (CASE/VARIANT/verify.csv). Both have the same
snapshots (every steps/20). For each snapshot eps = max(0.1 d, floor) with
the d of that snapshot, as for u. Plain Python.
"""

import csv, math, os, sys

dref, ver, outp = sys.argv[1:4]
CASES = ["poiseuille", "couette", "taylor_green", "cavity", "cyl1", "cyl2c"]
SHORT = {
    "poiseuille": "Pois.",
    "couette": "Couette",
    "taylor_green": "TG",
    "cavity": "Cavity",
    "cyl1": "Cyl1",
    "cyl2c": "Cyl2",
}
VARS = [
    ("design", "design point (k = 11, N_C = 0)"),
    ("bfp_dir32_m14_sr", "direction block, 14-bit, SR"),
    ("fp16s_sr", "FP16 shifted, SR"),
]
QTY = [("u", "u"), ("fneq", "f - f^eq"), ("tau", "wall shear")]
FLOOR = 1e-3
L = []


def rel(r):
    return math.sqrt(float(r["num"]) / float(r["den"])) if float(r["den"]) > 0 else float("nan")


def series(path, q):
    return dict(
        (int(r["iter"]), rel(r)) for r in csv.DictReader(open(path)) if r["qty"] == q and int(r["iter"]) > 0
    )


def f(x):
    return "--" if x != x else "%.1e" % x


D = {c: {q: series(os.path.join(dref, c, "dref.csv"), q) for q, _ in QTY} for c in CASES}

L.append("## d = FP64 grid N against 2N (relative L2), over the 20 snapshots")
L.append("")
L.append("| Quantity | " + " | ".join(SHORT[c] for c in CASES) + " |")
L.append("|---|" + "---|" * len(CASES))
for q, qn in QTY:
    cells = []
    for c in CASES:
        v = list(D[c][q].values())
        cells.append(
            "%s – %s (end %s)" % (f(min(v)), f(max(v)), f(D[c][q][max(D[c][q])])) if v else "no walls"
        )
    L.append("| %s | %s |" % (qn, " | ".join(cells)))
L.append("")
L.append("0.1 d against the floor: the floor sets eps where 0.1 d < 1e-3.")
L.append("")

for tag, title, use_floor in (
    ("eps", "e / eps, eps = max(0.1 d, 1e-3) per snapshot (worst snapshot)", True),
    ("d", "e / (0.1 d) without the floor (worst snapshot)", False),
):
    L.append("## " + title)
    L.append("")
    L.append("| Variant | Quantity | " + " | ".join(SHORT[c] for c in CASES) + " |")
    L.append("|---|---|" + "---|" * len(CASES))
    for v, vn in VARS:
        for q, qn in QTY:
            cells = []
            for c in CASES:
                e = series(os.path.join(ver, c, v, "verify.csv"), q)
                d = D[c][q]
                worst = float("nan")
                for it, ev in e.items():
                    if it not in d or ev != ev:
                        continue
                    eps = max(0.1 * d[it], FLOOR) if use_floor else 0.1 * d[it]
                    if eps > 0:
                        x = ev / eps
                        worst = x if worst != worst else max(worst, x)
                cells.append("%.2f" % worst if worst == worst else "--")
            L.append("| %s | %s | %s |" % (vn, qn, " | ".join(cells)))
    L.append("")

open(outp, "w").write("\n".join(L) + "\n")
print("\n".join(L))
