#!/usr/bin/env python3
"""The rate and energy columns of the paper's GPU table from the output of
g6c_analyze.py on the two same-job runs (results/{v100,a100}_same.txt).

    gpu_table.py [RESULTS_DIR]

Each value is the mean of the two rounds (the second runs the
configurations in reverse order). FluidX3D runs one timed window per round;
our kernels run two, and the second (window 1) is used.
"""

import os
import sys

ROWS = [
    ("fx32", "FluidX3D FP32", 0),
    ("fx16s", "FluidX3D FP16S", 0),
    ("fx16c", "FluidX3D FP16C", 0),
    ("c16", "CCS, 16 bits", 1),
    ("c14", "CCS, 14 bits", 1),
]


def load(path):
    v = {}
    for line in open(path):
        a = line.split()
        if len(a) == 9 and a[2].isdigit() and "_" in a[0]:
            tag, rnd = a[0].rsplit("_", 1)
            v[(tag, rnd, int(a[2]))] = (float(a[3]), float(a[7]))
    return v


d = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "results")
gpus = {g: load(os.path.join(d, g + "_same.txt")) for g in ("v100", "a100")}
print("%-16s %9s %6s %9s %6s" % ("Storage", "V100 MLUPS", "nJ", "A100 MLUPS", "nJ"))
for tag, name, win in ROWS:
    out = []
    for g in ("v100", "a100"):
        r = [gpus[g][(tag, k, win)] for k in ("1", "2")]
        out += [sum(x[0] for x in r) / 2, sum(x[1] for x in r) / 2]
    print("%-16s %9.0f %6.1f %9.0f %6.1f" % (name, *out))
