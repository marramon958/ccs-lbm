#!/usr/bin/env python3
"""Tile reference of the shift in lbm_mx. The design
point (cons2, --hw 0:8, dither) at k = 11 and 12, with the reference off,
on (B = 4, refresh every 4 stores), refreshed every store, B = 2, and with
pseudo-random sig (neutrality test only).

    ref_sweep.py LBM_MX WORK [-j N]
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
VAR = {  # name: (k, reference: 0 none, 1 --ref eq, 2 --ref rand; tile B, every K)
    "k11_off": (11, 0, 4, 4),
    "k11_ref": (11, 1, 4, 4),
    "k11_ref_k1": (11, 1, 4, 1),
    "k11_ref_b2": (11, 1, 2, 4),
    "k11_ref_rand": (11, 2, 4, 4),
    "k12_off": (12, 0, 4, 4),
    "k12_ref": (12, 1, 4, 4),
}
jobs = sorted(((COST[c], c, v) for c in U for v in VAR), key=lambda j: -j[0])
os.makedirs(work, exist_ok=True)
log = open(os.path.join(work, "sweep.log"), "a")
done = [0]


def one(job):
    _, c, v = job
    k, ref, B, K = VAR[v]
    d = os.path.join(work, c, v)
    if os.path.exists(os.path.join(d, "done")):
        return
    os.makedirs(d, exist_ok=True)
    E = round(k - math.log2(U[c]))
    t0 = time.time()
    refa = ["--ref", "eq" if ref == 1 else "rand", "--ref-tile", str(B), "--ref-every", str(K)] if ref else []
    rc = subprocess.run(
        [exe, c, d, "--m3", "cons2", "--bits", "16", "--step", str(E), "--dither", "--hw", "0:8"] + refa,
        stdout=subprocess.DEVNULL,
        stderr=open(os.path.join(d, "err.log"), "w"),
    ).returncode
    if rc == 0:
        open(os.path.join(d, "done"), "w").close()
    done[0] += 1
    log.write(
        "%s %3d/%d %-13s %-13s rc=%d %.0fs\n"
        % (time.strftime("%H:%M:%S"), done[0], len(jobs), c, v, rc, time.time() - t0)
    )
    log.flush()


with ThreadPoolExecutor(nproc) as ex:
    list(ex.map(one, jobs))
log.write("sweep finished\n")
