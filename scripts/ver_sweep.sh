#!/bin/bash
# Verification sweep: full-grid comparison with FP64
# for the design point (cons2, hardware form NC=0 F=8, k=11), FP16 shifted
# with SR, the 32-cell direction block with 14-bit elements and SR, and FP64
# against FP64 with the moments summed in the reverse order.
#   scripts/ver_sweep.sh LBM_MX WORK [JOBS]
set -u
exe=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
work=$2
jobs=${3:-8}
mkdir -p "$work"
estep() { # E = round(11 - log2 U)
  case $1 in poiseuille | couette | taylor_green) echo 18 ;; cavity) echo 14 ;; cyl1 | cyl2 | cyl2c) echo 15 ;; esac
}
one() {
  c=$1
  v=$2
  d=$work/$c/$v
  [ -f "$d/done" ] && return
  mkdir -p "$d"
  case $v in
    design) args="--m3 cons2 --bits 16 --step $(estep $c) --dither --hw 0:8 --verify" ;;
    fp16s_sr) args="--store fp16s --sr --verify" ;;
    bfp_dir32_m14_sr) args="--store bfp_dir32_m14 --sr --verify" ;;
    fp64rev) args="--fp64rev" ;;
  esac
  t0=$(date +%s)
  "$exe" "$c" "$d" $args >/dev/null 2>"$d/err.log" && touch "$d/done"
  echo "$(date +%H:%M:%S) $c $v rc=$? $(($(date +%s) - t0))s" >>"$work/sweep.log"
}
export -f one estep
export exe work
# CASES="a b" or a,b (environment): only these cases; by default the six flows
# of the paper (cyl2: the earlier tandem, robustness section only)
CASES=${CASES:-cyl2c cyl1 cavity poiseuille couette taylor_green}
for c in ${CASES//,/ }; do
  for v in design fp16s_sr bfp_dir32_m14_sr fp64rev; do echo "$c $v"; done
done | xargs -P "$jobs" -n 2 bash -c 'one "$0" "$1"'
echo "sweep finished" >>"$work/sweep.log"
