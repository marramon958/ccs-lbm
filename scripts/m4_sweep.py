#!/usr/bin/env python3
"""M4 sweep: cell blocks on a common absolute step 2^-E with a width per
block (4..18 bits, tag of 4 bits, no scale byte). E is set from the
velocity scale U of the case: E = round(k - log2 U), k = bits of the step
below U. cons2 (exact conservation) for k = 8..12, plain SR for k = 9..12, cons2 with
dither (cons2d) for k = 9, 10.

    m4_sweep.py LBM_MX WORK [-j N]
"""

import math, os, subprocess, sys, time, re
from concurrent.futures import ThreadPoolExecutor

exe, work = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
nproc = int(sys.argv[sys.argv.index("-j") + 1]) if "-j" in sys.argv else 8
U = {
    "poiseuille": 0.01,
    "couette": 0.01,
    "taylor_green": 0.01,
    "cavity": 0.1,
    "cyl1": 0.06,
    "cyl2": 0.06,
    "cyl2c": 0.06,
}
COST = {
    "cyl2c": 2.5,
    "cyl2": 1.0,
    "cyl1": 0.56,
    "cavity": 0.31,
    "poiseuille": 0.04,
    "couette": 0.04,
    "taylor_green": 0.01,
}
# CASES=a,b (environment): only these cases; by default the six flows of the
# paper (cyl2: the earlier tandem, robustness section only)
PAPER = ["poiseuille", "couette", "taylor_green", "cavity", "cyl1", "cyl2c"]
SEL = [x for x in re.split(r"[,\s]+", os.environ.get("CASES", "")) if x] or PAPER
if SEL:
    U = {c: U[c] for c in SEL}
WIDTHS = "4:1:18"
jobs = []
for c in U:
    for k in (8, 9, 10, 11, 12):
        jobs.append((COST[c] * 1.5, c, "cons2", False, k))
    for k in (9, 10, 11, 12):
        jobs.append((COST[c], c, "plain", True, k))
    for k in (9, 10):
        jobs.append((COST[c] * 1.5, c, "cons2d", False, k))
jobs.sort(key=lambda j: -j[0])
os.makedirs(work, exist_ok=True)
log = open(os.path.join(work, "sweep.log"), "a")
done = [0]


def one(job):
    _, c, mode, sr, k = job
    E = round(k - math.log2(U[c]))
    d = os.path.join(work, c, "%s_k%d%s" % (mode, k, "_sr" if sr else ""))
    if os.path.exists(os.path.join(d, "done")):
        return
    os.makedirs(d, exist_ok=True)
    t0 = time.time()
    rc = subprocess.run(
        [
            exe,
            c,
            d,
            "--m3",
            "cons2" if mode == "cons2d" else mode,
            "--bits",
            "16",
            "--step",
            str(E),
            "--widths",
            WIDTHS,
        ]
        + (["--sr"] if sr else [])
        + (["--dither"] if mode == "cons2d" else []),
        stdout=subprocess.DEVNULL,
        stderr=open(os.path.join(d, "err.log"), "w"),
    ).returncode
    if rc == 0:
        open(os.path.join(d, "done"), "w").close()
    done[0] += 1
    log.write(
        "%s %3d/%d %-13s %-5s k%d E%d %s rc=%d %.0fs\n"
        % (
            time.strftime("%H:%M:%S"),
            done[0],
            len(jobs),
            c,
            mode,
            k,
            E,
            "SR " if sr else "RNE",
            rc,
            time.time() - t0,
        )
    )
    log.flush()


with ThreadPoolExecutor(nproc) as ex:
    list(ex.map(one, jobs))
log.write("sweep finished\n")
