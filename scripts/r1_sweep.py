#!/usr/bin/env python3
"""R1 sweep: numbers the paper needs.

seeds  random streams 1..7 (--seed) for the design point (cons2,
       hardware form N_C = 0, F = 8, dither, k = 11) and for plain SR on the
       same common step (k = 11); stream 0 is the default, already in
       runs/m5a (hw0_f8_k11) and runs/m4 (plain_k11_sr).
table5 cons2 with dither at k = 8, 11, 12 (k = 9, 10 are in runs/m4), so
       Table V has every k with and without dither.
u05    Poiseuille and Couette at U = 0.05: FP32, FP16 and FP16S with RNE
       and SR (M2 store), the design point, plain SR k = 11, and d.

  r1_sweep.py LBM_MX WORK [-j N]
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
    "poiseuille_u05": 0.05,
    "couette_u05": 0.05,
}
COST = {
    "cyl2c": 2.5,
    "cyl2": 1.0,
    "cyl1": 0.56,
    "cavity": 0.31,
    "poiseuille": 0.04,
    "couette": 0.04,
    "taylor_green": 0.01,
    "poiseuille_u05": 0.04,
    "couette_u05": 0.04,
}
PAPER = ["poiseuille", "couette", "taylor_green", "cavity", "cyl1", "cyl2c"]
SIX = list(PAPER)
U05 = ["poiseuille_u05", "couette_u05"]
# CASES=a,b (environment): only these cases; by default the six flows of the
# paper (cyl2: the earlier tandem, robustness section only)
SEL = [x for x in re.split(r"[,\s]+", os.environ.get("CASES", "")) if x] or PAPER + U05
if SEL:
    SIX, U05 = [c for c in SEL if c not in U05], [c for c in SEL if c in U05]
W = ["--widths", "4:1:18"]


def step(c, k):
    return ["--step", str(round(k - math.log2(U[c])))]


def design(c, k=11):
    return ["--m3", "cons2", "--bits", "16"] + step(c, k) + ["--dither", "--hw", "0:8"]


def plain(c, k=11):
    return ["--m3", "plain", "--bits", "16"] + step(c, k) + W + ["--sr"]


jobs = []  # (cost, case, run dir, args, seed)
for c in SIX:
    for s in range(1, 8):
        jobs.append((COST[c], c, "seeds/design_s%d" % s, design(c), s))
        jobs.append((COST[c], c, "seeds/plain_k11_sr_s%d" % s, plain(c), s))
    for k in (8, 11, 12):
        jobs.append(
            (
                COST[c] * 1.5,
                c,
                "table5/cons2d_k%d" % k,
                ["--m3", "cons2", "--bits", "16"] + step(c, k) + W + ["--dither"],
                0,
            )
        )
for c in U05:
    for f in ("fp32", "fp16", "fp16s"):
        jobs.append((COST[c], c, "u05/" + f, ["--store", f], 0))
        if f != "fp32":
            jobs.append((COST[c], c, "u05/%s_sr" % f, ["--store", f, "--sr"], 0))
    jobs.append((COST[c], c, "u05/hw0_f8_k11", design(c), 0))
    jobs.append((COST[c], c, "u05/plain_k11_sr", plain(c), 0))
    jobs.append((COST[c] * 8, c, "u05/dref", ["--dref"], 0))
jobs.sort(key=lambda j: -j[0])
os.makedirs(work, exist_ok=True)
log = open(os.path.join(work, "sweep.log"), "a")
done = [0]


def one(job):
    _, c, run, args, seed = job
    grp, name = run.split("/")
    d = os.path.join(work, grp, c, name)
    if os.path.exists(os.path.join(d, "done")):
        return
    os.makedirs(d, exist_ok=True)
    t0 = time.time()
    rc = subprocess.run(
        [exe, c, d] + args + (["--seed", str(seed)] if seed else []),
        stdout=open(os.path.join(d, "out.log"), "w"),
        stderr=open(os.path.join(d, "err.log"), "w"),
    ).returncode
    if rc == 0:
        open(os.path.join(d, "done"), "w").close()
    done[0] += 1
    log.write(
        "%s %3d/%d %-15s %-22s rc=%d %.0fs\n"
        % (time.strftime("%H:%M:%S"), done[0], len(jobs), c, run, rc, time.time() - t0)
    )
    log.flush()


with ThreadPoolExecutor(nproc) as ex:
    list(ex.map(one, jobs))
log.write("sweep finished\n")
