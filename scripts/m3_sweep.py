#!/usr/bin/env python3
"""M3 sweep: cell blocks of g with 12/14/16-bit integers, without (plain) and
with (cons: round then correct; cons2: constrained rounding) the exact
moment correction, nearest-even and stochastic
rounding, on the six flows; plus the 10^6-step drift test (tg_long).

    m3_sweep.py LBM_MX WORK [-j N]
"""

import os, subprocess, sys, time, re
from concurrent.futures import ThreadPoolExecutor

exe, work = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
nproc = int(sys.argv[sys.argv.index("-j") + 1]) if "-j" in sys.argv else 8
CASES = {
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
SEL = [x for x in re.split(r"[,\s]+", os.environ.get("CASES", "")) if x] or PAPER + ["tg_long"]
if SEL:
    CASES = {c: CASES[c] for c in SEL if c != "tg_long"}
jobs = []
for mode, sr, m in [
    ("plain", True, 14),
    ("cons", False, 14),
    ("cons", True, 14),
    ("cons", True, 12),
    ("cons2", False, 14),
    ("cons2", False, 12),
]:
    if SEL and "tg_long" not in SEL:
        break
    jobs.append((4.0, "tg_long", mode, sr, m))
for c, cost in CASES.items():
    for m in (12, 14, 16):
        for mode in ("plain", "cons"):
            for sr in (False, True):
                jobs.append((cost, c, mode, sr, m))
        jobs.append((cost * 1.5, c, "cons2", False, m))
jobs.sort(key=lambda j: -j[0])
os.makedirs(work, exist_ok=True)
log = open(os.path.join(work, "sweep.log"), "a")
done = [0]


def one(job):
    _, c, mode, sr, m = job
    d = os.path.join(work, c, "%s_m%d%s" % (mode, m, "_sr" if sr else ""))
    if os.path.exists(os.path.join(d, "done")):
        return
    os.makedirs(d, exist_ok=True)
    t0 = time.time()
    rc = subprocess.run(
        [exe, c, d, "--m3", mode, "--bits", str(m)] + (["--sr"] if sr else []),
        stdout=subprocess.DEVNULL,
        stderr=open(os.path.join(d, "err.log"), "w"),
    ).returncode
    if rc == 0:
        open(os.path.join(d, "done"), "w").close()
    done[0] += 1
    log.write(
        "%s %3d/%d %-13s %-5s m%d %s rc=%d %.0fs\n"
        % (
            time.strftime("%H:%M:%S"),
            done[0],
            len(jobs),
            c,
            mode,
            m,
            "SR " if sr else "RNE",
            rc,
            time.time() - t0,
        )
    )
    log.flush()


with ThreadPoolExecutor(nproc) as ex:
    list(ex.map(one, jobs))
log.write("sweep finished\n")
