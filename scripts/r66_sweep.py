#!/usr/bin/env python3
"""Sweep: resolution series and the cavity at Re 1000.

res     the six flows refined r = 2 (all) and r = 4 (channels,
        Taylor-Green, cavity; the single-cylinder wake for the design point
        and FP32 only, the tandem wake not at r = 4: 256x the r = 1 updates,
        about a day of CPU per run), diffusive scaling
        (--refine). Formats: the design point (cons2, hardware form N_C = 0,
        F = 8, dither, k = 11, the step from U / r), FP32, FP16S and FP16C
        with RNE (M2 store).
re1000  the cavity at Re 1000 (130^2, 1.3e5 steps) with the same formats,
        FP64 fields for Ghia, and d (FP64 grid N against 2N).
dref2   d at r = 2 (grid 2N against 4N) for the channels, Taylor-Green and
        the cavity, to check that the floor still sets eps.

  r66_sweep.py LBM_MX WORK [-j N]
"""

import math, os, subprocess, sys, time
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
    "cavity1000": 0.1,
}
# cost of one r = 1 run, relative to cyl2 (updates)
COST = {
    "cyl2": 1.0,
    "cyl1": 0.56,
    "cavity": 0.31,
    "poiseuille": 0.04,
    "couette": 0.04,
    "taylor_green": 0.016,
    "cavity1000": 2.1,
}
SIX = ["poiseuille", "couette", "taylor_green", "cavity", "cyl1", "cyl2"]
FMTS = ["design", "fp32", "fp16s", "fp16c"]


def args(c, f, r):
    a = ["--refine", str(r)] if r > 1 else []
    if f == "design":
        e = round(11 - math.log2(U[c] / r))
        return a + ["--m3", "cons2", "--bits", "16", "--step", str(e), "--dither", "--hw", "0:8"]
    return a + ["--store", f]


jobs = []  # (cost, case, run dir, args)
for c in SIX:
    for f in FMTS:
        jobs.append((COST[c] * 16, c, "r2/" + f, args(c, f, 2)))
for c in ("poiseuille", "couette", "taylor_green", "cavity"):
    for f in FMTS:
        jobs.append((COST[c] * 256, c, "r4/" + f, args(c, f, 4)))
for f in ("design", "fp32"):
    jobs.append((COST["cyl1"] * 256, "cyl1", "r4/" + f, args("cyl1", f, 4)))
for f in FMTS:
    jobs.append((COST["cavity1000"], "cavity1000", "r1/" + f, args("cavity1000", f, 1)))
jobs.append((COST["cavity1000"] * 0.5, "cavity1000", "r1/fields", ["--fields", "--snaps", "13"]))
jobs.append((COST["cavity1000"] * 6, "cavity1000", "r1/dref", ["--dref"]))
for c in ("poiseuille", "couette", "taylor_green", "cavity"):
    jobs.append((COST[c] * 16 * 6, c, "r2/dref", ["--refine", "2", "--dref"]))
jobs.sort(key=lambda j: -j[0])
os.makedirs(work, exist_ok=True)
log = open(os.path.join(work, "sweep.log"), "a")
done = [0]


def one(job):
    _, c, run, a = job
    d = os.path.join(work, run.split("/")[0], c, run.split("/")[1])
    if os.path.exists(os.path.join(d, "done")):
        return
    os.makedirs(d, exist_ok=True)
    t0 = time.time()
    log.write("%s start %-13s %-10s %s\n" % (time.strftime("%H:%M:%S"), c, run, " ".join(a)))
    log.flush()
    rc = subprocess.run(
        [exe, c, d] + a,
        stdout=open(os.path.join(d, "out.log"), "w"),
        stderr=open(os.path.join(d, "err.log"), "w"),
    ).returncode
    if rc == 0:
        open(os.path.join(d, "done"), "w").close()
    done[0] += 1
    log.write(
        "%s %3d/%d %-13s %-10s rc=%d %.0fs\n"
        % (time.strftime("%H:%M:%S"), done[0], len(jobs), c, run, rc, time.time() - t0)
    )
    log.flush()


log.write("%s sweep: %d jobs, -j %d\n" % (time.strftime("%H:%M:%S"), len(jobs), nproc))
log.flush()
with ThreadPoolExecutor(nproc) as ex:
    list(ex.map(one, jobs))
log.write("%s all done\n" % time.strftime("%H:%M:%S"))
