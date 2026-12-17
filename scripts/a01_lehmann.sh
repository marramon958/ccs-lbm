#!/bin/bash
# The 2D channel in the regime of Lehmann et al. 2022 (u_max 0.1,
# Re 10, W = 2R = 31 and 63), FP32, FP16, FP16S (RNE and SR) and the design
# point (k = 11: step round(11 - log2 0.1) = 14), against FP64 and the
# analytic profile (scripts/a01_eval.py).
#   a01_lehmann.sh LBM_MX WORK
EXE=$1
WORK=$2
mkdir -p "$WORK"
for c in lehmann31 lehmann63; do
  mkdir -p "$WORK/$c"
  for f in fp32 fp16 fp16s; do
    "$EXE" $c "$WORK/$c/$f" --store $f >/dev/null &
    "$EXE" $c "$WORK/$c/${f}_sr" --store $f --sr >/dev/null &
  done
  "$EXE" $c "$WORK/$c/design" --m3 cons2 --bits 16 --step 14 --dither --hw 0:8 >/dev/null &
done
wait
