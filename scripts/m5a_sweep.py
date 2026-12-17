#!/usr/bin/env python3
"""M5a sweep: hardware form of the constrained rounding (--hw NC:F) at the
M4 rule (common step U*2^-k, dither): k = 10 with NC = 0, 1, 2 flip
candidates and F = 8 fractional bits, and NC = 2 with F = 4; k = 11 with
NC = 0 and 2, F = 8.

    m5a_sweep.py LBM_MX WORK [-j N]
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
HW = [(0, 8, 10), (1, 8, 10), (2, 8, 10), (2, 4, 10), (0, 8, 11), (2, 8, 11)]
jobs = sorted(((COST[c], c, nc, f, k) for c in U for (nc, f, k) in HW), key=lambda j: -j[0])
os.makedirs(work, exist_ok=True)
log = open(os.path.join(work, "sweep.log"), "a")
done = [0]


def one(job):
    _, c, nc, f, k = job
    E = round(k - math.log2(U[c]))
    d = os.path.join(work, c, "hw%d_f%d%s" % (nc, f, "" if k == 10 else "_k%d" % k))
    if os.path.exists(os.path.join(d, "done")):
        return
    os.makedirs(d, exist_ok=True)
    t0 = time.time()
    rc = subprocess.run(
        [exe, c, d, "--m3", "cons2", "--bits", "16", "--step", str(E), "--dither", "--hw", "%d:%d" % (nc, f)],
        stdout=subprocess.DEVNULL,
        stderr=open(os.path.join(d, "err.log"), "w"),
    ).returncode
    if rc == 0:
        open(os.path.join(d, "done"), "w").close()
    done[0] += 1
    log.write(
        "%s %3d/%d %-13s hw%d f%d k%d rc=%d %.0fs\n"
        % (time.strftime("%H:%M:%S"), done[0], len(jobs), c, nc, f, k, rc, time.time() - t0)
    )
    log.flush()


with ThreadPoolExecutor(nproc) as ex:
    list(ex.map(one, jobs))
log.write("sweep finished\n")
