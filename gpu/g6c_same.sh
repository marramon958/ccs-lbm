#!/bin/sh
# FluidX3D 0497562 (the builds of fluidx3d/, FP32/FP16S/FP16C) and the
# 16-bit and 14-bit formats in one job, Taylor-Green 4096^2, same power log.
# Two rounds, the second in reverse order, so warm-up does not favour either.
# Run on a GPU node from gpu/: sh g6c_same.sh $PWD OUTDIR [F6DIR]
# then: python3 g6c_analyze.py OUTDIR
cd "$1" || exit 1
OUT=${2:?out dir}; F6=${3:-$HOME/f6}; mkdir -p "$OUT"
hostname > "$OUT/host.txt"; nvidia-smi --query-gpu=name,driver_version,power.limit --format=csv,noheader >> "$OUT/host.txt"
nvidia-smi --query-gpu=timestamp,power.draw,clocks.sm,clocks.mem,temperature.gpu,utilization.gpu \
  --format=csv,noheader,nounits -lms 50 > "$OUT/power.csv" &
SMI=$!
sleep 2
echo "IDLE0=$(date +%s%3N)" > "$OUT/marks.txt"; sleep 10; echo "IDLE1=$(date +%s%3N)" >> "$OUT/marks.txt"
fx() {   # tag variant: one 20 s window after 200 warm-up steps (fluidx3d/ set-up)
  echo "== $1" >> "$OUT/bench.log"
  ( cd "$F6/b_$2" && F6_NX=4096 F6_NY=4096 F6_SECONDS=20 ./bin/FluidX3D ) 2>&1 | tr "\r" "\n" \
    | grep -o -E "F6 NX=.*|Error.*|error.*" | sed "s/^/$1 /" >> "$OUT/bench.log"
  sleep 5
}
us() {   # tag steps options...: two windows, the first a warm-up
  tag=$1 st=$2; shift 2
  echo "== $tag" >> "$OUT/bench.log"
  G2B_MARKS=1 ./g2b taylor_green - --bench 32 --steps $st --reps 2 --fast --inplace --fastk "$@" | sed "s/^/$tag /" >> "$OUT/bench.log"
  sleep 5
}
R16=${R16:-20000}; RPW=${RPW:-8000}
for r in 1 2; do
  if [ $r = 1 ]; then L="fp32 fp16s fp16c c16 psr16 c14"; else L="c14 psr16 c16 fp16c fp16s fp32"; fi
  for c in $L; do
    case $c in
      fp*)   fx fx${c#fp}_$r $c ;;
      c16)   us c16_$r $R16 --fint --enc32 --h3 --fma ;;
      psr16) us psr16_$r $R16 --psr --fma ;;
      c14)   us c14_$r $RPW --fint --enc32 --h3 --fma --pw 14 ;;
    esac
  done
done
sleep 2
kill $SMI
