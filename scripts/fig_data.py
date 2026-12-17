#!/usr/bin/env python3
"""Write the three data files of the paper's figures that come straight from
run outputs of lbm_mx, with no evaluation in between.

  widths  RUN_NOREF... -- RUN_REF...  -> data/figures/widths.csv
      Fig. "Width of the stored cells": fraction of all updates stored at
      each width w = 4..18, mean of the six flows, at the design point
      (k = 11) without and with the tile reference. Each RUN is a run
      directory holding m4_hist.csv (width,updates), one per flow.

  drift   PLAIN CONS2 [STEPS]         -> data/figures/drift_tglong.csv
      Fig. "Total mass drift": periodic Taylor-Green over 1e6 steps, 14-bit
      cell block with a scale per cell. PLAIN and CONS2 are the run
      directories of plain stochastic rounding and constrained rounding;
      each holds m3.csv. Columns: the magnitude of the mass drift of each run
      and, as `ref`, that of the FP64 reference (mass_drift_ref, the same in
      both).

  probe   RUN [SAMPLES]               -> data/figures/probe_cyl2c.csv
      Fig. "Transverse velocity at the probe": last SAMPLES (default 1000)
      probe samples, one every 10 steps, of the two-cylinder flow at the
      design point. RUN holds probe_ref.csv (FP64) and probe.csv (stored
      format), both iter,ux,uy; the figure uses uy.

Options: -o FILE writes elsewhere than the default path.
"""

import argparse
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "figures")
WIDTHS = range(4, 19)


def read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def width_fractions(run):
    """Fraction of the updates of one run at each width."""
    counts = {int(r["width"]): int(r["updates"]) for r in read_rows(os.path.join(run, "m4_hist.csv"))}
    total = sum(counts.values())
    if total == 0:
        sys.exit("%s: m4_hist.csv has no updates" % run)
    outside = sorted(w for w in counts if w not in WIDTHS and counts[w])
    if outside:
        sys.exit("%s: widths outside 4..18: %s" % (run, outside))
    return [counts.get(w, 0) / total for w in WIDTHS]


def mean_fractions(runs):
    per_run = [width_fractions(r) for r in runs]
    return [sum(col) / len(per_run) for col in zip(*per_run)]


def cmd_widths(args):
    if "--" not in args.runs:
        sys.exit("widths: give the runs without the tile reference, then --, then the runs with it")
    cut = args.runs.index("--")
    noref, ref = args.runs[:cut], args.runs[cut + 1 :]
    if not noref or len(noref) != len(ref):
        sys.exit("widths: the same number of runs (one per flow) on each side")
    a, b = mean_fractions(noref), mean_fractions(ref)
    with open(args.out or os.path.join(DATA, "widths.csv"), "w") as f:
        f.write("w,noref,ref\n")
        for w, x, y in zip(WIDTHS, a, b):
            f.write("%d,%.4f,%.4f\n" % (w, x, y))


def cmd_drift(args):
    plain = read_rows(os.path.join(args.plain, "m3.csv"))
    cons2 = read_rows(os.path.join(args.cons2, "m3.csv"))
    if [r["iter"] for r in plain] != [r["iter"] for r in cons2]:
        sys.exit("drift: the two runs have different snapshot steps")
    with open(args.out or os.path.join(DATA, "drift_tglong.csv"), "w") as f:
        f.write("iter plain cons2 ref\n")
        for p, c in zip(plain, cons2):
            # The figure has a log axis: magnitudes, in the %.6e of m3.csv.
            f.write(
                "%s %.6e %.6e %.6e\n"
                % (
                    p["iter"],
                    abs(float(p["mass_drift"])),
                    abs(float(c["mass_drift"])),
                    abs(float(p["mass_drift_ref"])),
                )
            )


def cmd_probe(args):
    ref = read_rows(os.path.join(args.run, "probe_ref.csv"))
    fmt = read_rows(os.path.join(args.run, "probe.csv"))
    if [r["iter"] for r in ref] != [r["iter"] for r in fmt]:
        sys.exit("probe: probe_ref.csv and probe.csv differ in their steps")
    tail = list(zip(ref, fmt))[-args.samples :]
    with open(args.out or os.path.join(DATA, "probe_cyl2c.csv"), "w") as f:
        f.write("iter ref fixed\n")
        for r, m in tail:
            # lbm_mx prints the probe with %.17g: copied unchanged.
            f.write("%s %s %s\n" % (r["iter"], r["uy"], m["uy"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("widths")
    w.add_argument("runs", nargs=argparse.REMAINDER)
    d = sub.add_parser("drift")
    d.add_argument("plain")
    d.add_argument("cons2")
    p = sub.add_parser("probe")
    p.add_argument("run")
    p.add_argument("samples", nargs="?", type=int, default=1000)
    for s in (w, d, p):
        s.add_argument("-o", dest="out")
    args = ap.parse_args()
    {"widths": cmd_widths, "drift": cmd_drift, "probe": cmd_probe}[args.cmd](args)


if __name__ == "__main__":
    main()
