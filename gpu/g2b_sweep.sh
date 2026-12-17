#!/bin/sh
# The six test flows with the GPU kernel of the paper's table, on one GPU node,
# from gpu/ after make g2b:
#   SEED=s sh g2b_sweep.sh WORK [c16|c14]
# c16 (default): the 16-bit lattice in place, fast kernel, integer body force,
#   FP32 encoder, three hashes per attempt, host hash keys, FMA collision;
# c14: the same in 14-bit fields with escapes (the same bits as c16).
# Runs go to WORK/CASE/g2b_epf7_fast_s<s>/ (c16) or g2b_epw14_fast_s<s>/ (c14);
# a file `done` marks a finished run. The runs share the GPU; the FP64
# reference runs on the CPU in each process. Then:
#   python3 g2_eval.py WORK .. g2b_epf7_fast_s1:"CCS 16 bits, seed 1":16 ...
WORK=${1:?work dir}
IP="--inplace --fastk --fint --enc32 --h3 --hkey --fma"
TAG=g2b_epf7
[ "$2" = c14 ] && {
  IP="$IP --pw 14"
  TAG=g2b_epw14
}
SUF=
[ -n "$SEED" ] && {
  IP="$IP --seed $SEED"
  SUF=_s$SEED
}
EXE=$(cd "$(dirname "$0")" && pwd)/g2b
mkdir -p "$WORK"
for c in cyl2 cyl1 cavity poiseuille couette taylor_green; do
  d=$WORK/$c/${TAG}_fast$SUF
  [ -f "$d/done" ] && continue
  mkdir -p "$d"
  (
    "$EXE" $c "$d" $IP --fast >"$d/out.log" 2>"$d/err.log" && touch "$d/done"
    echo "$(date +%H:%M:%S) $c $IP rc=$?"
  ) &
done
wait
