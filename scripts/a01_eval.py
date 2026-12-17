#!/usr/bin/env python3
"""e/eps against FP64 (eps = 1e-3, max over time of the L2 error
of u, as M2) and the L2 error of the final profile against the analytic
parabola (walls half way, u = 4 U (y - 1/2)(W + 1/2 - y) / W^2).

    a01_eval.py WORK
"""

import csv, math, os, sys

work = sys.argv[1]
print("| Channel | Format | e/eps vs FP64 | L2 vs analytic | FP64 vs analytic |")
print("|---|---|---|---|---|")
for c in ("lehmann31", "lehmann63"):
    W = int(c[7:])
    for f in ("fp32", "fp16", "fp16_sr", "fp16s", "fp16s_sr", "design"):
        d = os.path.join(work, c, f)
        m = (
            os.path.join(d, "m2.csv")
            if os.path.exists(os.path.join(d, "m2.csv"))
            else os.path.join(d, "m3.csv")
        )
        if not os.path.exists(m):
            continue
        rows = list(csv.DictReader(open(m)))
        e = max(float(r["e_u_l2"]) for r in rows if int(r["iter"]) > 0)
        prof = os.path.join(d, "profile.csv")
        a = a0 = float("nan")
        if os.path.exists(prof):
            P = list(csv.DictReader(open(prof)))
            ua = [4 * 0.1 * (int(r["y"]) - 0.5) * (W + 0.5 - int(r["y"])) / W**2 for r in P]
            n = math.sqrt(sum(u * u for u in ua))
            a = math.sqrt(sum((float(r["ux"]) - u) ** 2 for r, u in zip(P, ua))) / n
            a0 = math.sqrt(sum((float(r["ux_fp64"]) - u) ** 2 for r, u in zip(P, ua))) / n
        print("| %s | %s | %.3g | %.3g | %.3g |" % (c, f, e / 1e-3, a, a0))
