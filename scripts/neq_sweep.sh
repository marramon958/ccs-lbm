#!/bin/bash
# f - f^eq on its own scale: the design point and the
# --neq variant at the step 2^-(E + D), with and without dither, in the six
# cases, with --verify.
#   scripts/neq_sweep.sh LBM_MX WORK [JOBS]
# Variants: design / design_nd (E, dither / none), neq_dD / neq_ndD (E + D).
set -u
exe=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
work=$2
jobs=${3:-8}
mkdir -p "$work"
estep() { # E = round(11 - log2 U), as scripts/ver_sweep.sh
  case $1 in poiseuille | couette | taylor_green) echo 18 ;; cavity) echo 14 ;; cyl1 | cyl2 | cyl2c) echo 15 ;; esac
}
one() {
  c=$1
  v=$2
  d=$work/$c/$v
  E=$(estep $c)
  [ -f "$d/done" ] && return
  mkdir -p "$d"
  case $v in
    design) args="--step $E --dither" ;;
    design_nd) args="--step $E" ;;
    neq_d*) args="--step $((E + ${v#neq_d})) --dither --neq" ;;
    neq_nd*) args="--step $((E + ${v#neq_nd})) --neq" ;;
  esac
  t0=$(date +%s)
  "$exe" "$c" "$d" --m3 cons2 --bits 16 $args --hw 0:8 --verify >/dev/null 2>"$d/err.log" && touch "$d/done"
  echo "$(date +%H:%M:%S) $c $v rc=$? $(($(date +%s) - t0))s" >>"$work/sweep.log"
}
export -f one estep
export exe work
# CASES="a b" or a,b (environment): only these cases; by default the six flows
# of the paper (cyl2: the earlier tandem, robustness section only)
CASES=${CASES:-cyl2c cyl1 cavity poiseuille couette taylor_green}
for c in ${CASES//,/ }; do
  for v in design design_nd neq_d0 neq_d2 neq_d4 neq_d5 neq_d6 neq_d7 neq_d8 neq_nd0 neq_nd4 neq_nd6 neq_nd8; do
    echo "$c $v"
  done
done | xargs -P "$jobs" -n 2 bash -c 'one "$0" "$1"'
echo "sweep finished" >>"$work/sweep.log"
