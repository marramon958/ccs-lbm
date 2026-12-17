#!/bin/bash
# M6 sweep: the M5 design point (cons2, dither, --hw 0:8, step k = 11) on the
# six cases, with the width-group accounting of m6_groups.csv.
#   m6_sweep.sh LBM_MX WORK
exe=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
work=$2
mkdir -p "$work"
u_of() { case $1 in cavity) echo 0.1 ;; cyl1 | cyl2 | cyl2c) echo 0.06 ;; *) echo 0.01 ;; esac; }
# CASES="a b" or a,b (environment): only these cases; by default the six flows
# of the paper (cyl2: the earlier tandem, robustness section only)
CASES=${CASES:-cyl2c cyl1 cavity poiseuille couette taylor_green}
for c in ${CASES//,/ }; do
  E=$(python3 -c "import math;print(round(11-math.log2($(u_of $c))))")
  d=$work/$c
  mkdir -p "$d"
  (
    t0=$(date +%s)
    "$exe" $c "$d" --m3 cons2 --bits 16 --step $E --dither --hw 0:8 >/dev/null 2>"$d/err.log"
    echo "$(date +%T) $c rc=$? $(($(date +%s) - t0))s" >>"$work/sweep.log"
  ) &
done
wait
echo "sweep finished" >>"$work/sweep.log"
