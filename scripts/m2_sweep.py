#!/usr/bin/env python3
"""M2 sweep: every storage format, nearest-even and stochastic rounding, on
the six flows. Runs lbm_mx --store in parallel; skips finished runs.

    m2_sweep.py LBM_MX WORK [-j N]
"""

import os, subprocess, sys, time, re
from concurrent.futures import ThreadPoolExecutor

exe, work = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
nproc = int(sys.argv[sys.argv.index("-j") + 1]) if "-j" in sys.argv else 9
CASES = {
    "cyl2c": 2.5,
    "cyl2": 1.0,
    "cyl1": 0.56,
    "cavity": 0.31,
    "poiseuille": 0.04,
    "couette": 0.04,
    "taylor_green": 0.01,
}  # relative cost
# CASES=a,b (environment): only these cases; by default the six flows of the
# paper (cyl2: the earlier tandem, robustness section only)
PAPER = ["poiseuille", "couette", "taylor_green", "cavity", "cyl1", "cyl2c"]
SEL = [x for x in re.split(r"[,\s]+", os.environ.get("CASES", "")) if x] or PAPER
if SEL:
    CASES = {c: CASES[c] for c in SEL}
FORMATS = (
    ["fp32", "p24e5", "p16e5", "p12e5", "fp16", "fp16s"]
    + ["bfp_dir32_m%d" % m for m in (8, 10, 12, 14, 16)]
    + ["bfp_cell_g_m%d" % m for m in (10, 12, 14, 16)]
    + ["mxint8", "mxfp8_e4m3", "mxfp6_e2m3"]
)
# FORMATS=a,b (environment): only these formats; zfpR is the ZFP baseline
# (lbm_mx built with make ZFP=1), deterministic, so it runs without --sr
if os.environ.get("FORMATS"):
    FORMATS = [x for x in re.split(r"[,\s]+", os.environ["FORMATS"]) if x]
jobs = []
for c, cost in CASES.items():
    for f in FORMATS:
        for sr in (False, True):
            if sr and (f == "fp32" or f.startswith("zfp")):
                continue
            jobs.append((cost, c, f, sr))
jobs.sort(key=lambda j: -j[0])
os.makedirs(work, exist_ok=True)
log = open(os.path.join(work, "sweep.log"), "a")
done = [0]


def one(job):
    _, c, f, sr = job
    d = os.path.join(work, c, f + ("_sr" if sr else ""))
    if os.path.exists(os.path.join(d, "done")):
        return
    os.makedirs(d, exist_ok=True)
    t0 = time.time()
    rc = subprocess.run(
        [exe, c, d, "--store", f] + (["--sr"] if sr else []),
        stdout=subprocess.DEVNULL,
        stderr=open(os.path.join(d, "err.log"), "w"),
    ).returncode
    if rc == 0:
        open(os.path.join(d, "done"), "w").close()
    done[0] += 1
    log.write(
        "%s %3d/%d %-13s %-16s %s rc=%d %.0fs\n"
        % (time.strftime("%H:%M:%S"), done[0], len(jobs), c, f, "SR " if sr else "RNE", rc, time.time() - t0)
    )
    log.flush()


os.makedirs(work, exist_ok=True)
with ThreadPoolExecutor(nproc) as ex:
    list(ex.map(one, jobs))
log.write("sweep finished\n")
