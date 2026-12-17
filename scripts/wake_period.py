"""Wake period measures shared by the evaluation scripts."""

import csv
import math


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


def period_spec(t, u, guess):
    """Period at the peak of the DFT power of the second half, searched in
    [0.6, 1.6] x guess, then refined by ternary search."""
    h = len(u) // 2
    t, u = t[h:], u[h:]
    m = sum(u) / len(u)
    x = [v - m for v in u]

    def pw(P):
        w = 2 * math.pi / P
        c = sum(v * math.cos(w * s) for v, s in zip(x, t))
        s_ = sum(v * math.sin(w * s) for v, s in zip(x, t))
        return c * c + s_ * s_

    lo, hi = 0.6 * guess, 1.6 * guess
    n = 200
    best = max((pw(lo + (hi - lo) * i / n), lo + (hi - lo) * i / n) for i in range(n + 1))
    step = (hi - lo) / n
    a, b = best[1] - step, best[1] + step
    for _ in range(40):
        p, q = a + (b - a) / 3, b - (b - a) / 3
        if pw(p) < pw(q):
            a = p
        else:
            b = q
    return (a + b) / 2


# Measurement window per wake case. Every measure here and in
# error_control/compare.py takes the second half of the signal; a case listed
# in WINDOW is measured instead from step T0 to the end, after its spin-up.
WINDOW = {"cyl2c": 200000}
# Wake period tolerance per case: eps = max(0.1 d, 1e-3), d from FP64 on N
# against 2N over the same window (cyl2c: d = 1.69e-2).
EPS_PERIOD = {"cyl2c": 1.69e-3}


def eps_period(case, floor=1e-3):
    return EPS_PERIOD.get(case, floor)


def read(path, case, tscale=1.0, uscale=1.0):
    """Probe (iter, uy) of a run, cut so that its second half is the window
    of the case: samples from 2 T0 - t_end on (uniform sampling)."""
    t, u = [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            t.append(float(row["iter"]) * tscale)
            u.append(float(row["uy"]) * uscale)
    if case in WINDOW and t:
        t0 = 2 * WINDOW[case] - t[-1]  # t in steps of grid N
        k = next(i for i, x in enumerate(t) if x >= t0)
        t, u = t[k:], u[k:]
    return t, u


def probe(run_csv, ref_csv, case, compare, r=1):
    """error_control/compare.probe over the window of the case."""
    t, u = read(run_csv, case)
    tr, ur = read(ref_csv, case, 1.0 / (r * r), float(r))
    pa, aa, na = compare.wave(t, u)
    pb, ab, nb = compare.wave(tr, ur)
    return dict(
        r=r,
        period=pa,
        amp=aa,
        cycles=na,
        ref_period=pb,
        ref_amp=ab,
        ref_cycles=nb,
        e_period=abs(pa - pb) / pb,
        e_amp=abs(aa - ab) / ab,
    )
