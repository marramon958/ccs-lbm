#!/usr/bin/env python3
"""M6 tables: cost of each width-group shape (m6_groups.csv of each case).

    m6_eval.py WORK [REF_WORK]

bits and burst: mean over the snapshots; store: at the end of the run.
REF_WORK (optional): directory of the M5a runs, to check that the m3.csv of
the same configuration (hw0_f8_k11) is identical (same stored values).
"""

import csv, os, re, sys

work = sys.argv[1]
CASES = ["poiseuille", "couette", "taylor_green", "cavity", "cyl1", "cyl2c"]
# CASES=a,b (environment): only these cases
SEL = [x for x in re.split(r"[,\s]+", os.environ.get("CASES", "")) if x]
if SEL:
    CASES = [c for c in CASES if c in SEL]
SHORT = {
    "poiseuille": "Pois.",
    "couette": "Couette",
    "taylor_green": "TG",
    "cavity": "Cavity",
    "cyl1": "Cyl1",
    "cyl2c": "Cyl2",
}
DESC = {
    "1x1": "one cell (M4/M5)",
    "1x1t": "one cell, 3 tags (rest, axis, diagonal)",
    "2x2": "2x2 cells",
    "2x2t": "2x2 cells, 3 tags",
    "4x4": "4x4 cells",
    "8x1": "8 cells along x",
    "1x8": "8 cells along y",
    "8x8": "whole 8x8 tile",
    "qt": "adaptive: quadtree per tile",
    "qtt": "adaptive: quadtree, 3 tags per leaf",
    "mode": "adaptive: best uniform grouping per tile (2 bits)",
}
data = {}
for c in CASES:
    rows = list(csv.DictReader(open(os.path.join(work, c, "m6_groups.csv"))))
    for g in DESC:
        r = [x for x in rows if x["group"] == g]
        data[c, g] = (
            sum(float(x["bits_pop"]) for x in r) / len(r),
            sum(float(x["burst_pop"]) for x in r) / len(r),
            float(r[-1]["store_pop"]),
        )
for k, title in [
    (0, "Packed bits per population (mean over the snapshots)"),
    (1, "Bits per population read in 512-bit bursts per 8x8 tile (mean over the snapshots)"),
    (2, "Bits per population allocated (each tile at its largest size), end of run"),
]:
    print("### %s\n" % title)
    print("| Group | " + " | ".join(SHORT[c] for c in CASES) + " | mean | vs one cell |")
    print("|---" * (len(CASES) + 3) + "|")
    base = sum(data[c, "1x1"][k] for c in CASES) / len(CASES)
    for g in DESC:
        v = [data[c, g][k] for c in CASES]
        m = sum(v) / len(v)
        print(
            "| %s | " % DESC[g]
            + " | ".join("%.2f" % x for x in v)
            + " | **%.2f** | %+.1f %% |" % (m, 100 * (m / base - 1))
        )
    print()
if len(sys.argv) > 2:
    same = all(
        open(os.path.join(work, c, "m3.csv")).read()
        == open(os.path.join(sys.argv[2], c, "hw0_f8_k11", "m3.csv")).read()
        for c in CASES
    )
    print("m3.csv identical to the M5a run hw0_f8_k11 in all cases: %s" % ("yes" if same else "NO"))
