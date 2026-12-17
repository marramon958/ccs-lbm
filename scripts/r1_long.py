#!/usr/bin/env python3
"""Stationarity of the wake period in the long runs of r1_sweep.py: period of
the FP64 reference and the e/eps of the run in consecutive windows.

    r1_long.py RUN_DIR [RUN_DIR ...]   (dirs with probe.csv and probe_ref.csv)
"""

import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "error_control"))
import compare
from wake_period import wave_hyst, period_spec

EPS_P, EPS_A = 1e-3, 1e-2
dirs = sys.argv[1:]


def amp(u):
    return (max(u) - min(u)) / 2


WIN = [(20000, 40000), (40000, 60000), (60000, 80000), (80000, 100000), (100000, 120000)]
print(
    "| Run | window | ref period hy | ref period sp | e period hy | e period sp | e amp | e/eps hy | e/eps sp |"
)
print("|---|---|---|---|---|---|---|---|---|")
for d in dirs:
    t, u = compare.read_probe(os.path.join(d, "probe.csv"))
    tr, ur = compare.read_probe(os.path.join(d, "probe_ref.csv"))
    for a, b in WIN:
        if t[-1] < b:
            continue
        # period functions use the second half of what they get: pass [a - (b - a), b]
        s = [i for i, x in enumerate(t) if a - (b - a) < x <= b]
        sr = [i for i, x in enumerate(tr) if a - (b - a) < x <= b]
        tt, uu = [t[i] for i in s], [u[i] for i in s]
        ttr, uur = [tr[i] for i in sr], [ur[i] for i in sr]
        ph, phr = wave_hyst(tt, uu), wave_hyst(ttr, uur)
        ps, psr = period_spec(tt, uu, phr), period_spec(ttr, uur, phr)
        h = len(uu) // 2
        ea = abs(amp(uu[h:]) - amp(uur[h:])) / amp(uur[h:])
        eh, es = abs(ph - phr) / phr, abs(ps - psr) / psr
        print(
            "| %s | %d-%d | %.1f | %.1f | %.1e | %.1e | %.1e | %.2g | %.2g |"
            % (d, a, b, phr, psr, eh, es, ea, max(eh / EPS_P, ea / EPS_A), max(es / EPS_P, ea / EPS_A))
        )
