#!/bin/sh
# lbm_top (NCU units, 2*NCU ports, slabs with halos through the neighbours'
# buffers) against the reference model, to the bit, with 1..4 units and
# shifting on and off. Slabs are uneven when the slab axis does not divide.
# One line per run in $OUT/top.log.
#   run_top.sh [OUT] [JOBS] [LATTICES] [UNITS]
# MX=1: the cell-block storage of CCS (D2Q9, shifting on only).
# PACK=1 (with MX=1): packed rows (the model exports with LBM_MX_PACK=1).
# PACK=1 with MX=0: dense FP32 rows (D2Q9, shifting on; LBM_FP32_PACK=1).
# REF=1 or 2 (with MX=1 PACK=1): the tile reference (the model exports with
# LBM_MX_REF=REF; the testbench is built with lbm_top REF = 1). RTLREF=1 with REF=0
# builds REF = 1 and runs it with mode 0 (sigma = 0) on the images without the reference.
set -e
cd "$(dirname "$0")/.."
OUT=${1:-build/top}
JOBS=${2:-8}
LATS=${3:-d2q9 d3q19}
UNITS=${4:-1 2 3 4}
MX=${MX:-0}
PACK=${PACK:-0}
REF=${REF:-0}
RTLREF=${RTLREF:-0}
[ "$REF" != 0 ] && RTLREF=1
SHIFTS="1 0"; ST=fp32; TAG=
if [ "$MX" = 1 ]; then LATS=d2q9; SHIFTS=1; ST=mx; TAG=_mx; fi
if [ "$PACK" = 1 ] && [ "$MX" = 1 ]; then TAG=_pk; export LBM_MX_PACK=1; fi
if [ "$PACK" = 1 ] && [ "$MX" = 0 ]; then LATS=d2q9; SHIFTS=1; TAG=_fpk; export LBM_FP32_PACK=1; fi
if [ "$REF" != 0 ]; then TAG=${TAG}_ref; export LBM_MX_REF=$REF; elif [ "$RTLREF" = 1 ]; then TAG=${TAG}_ref; fi
export ST TAG PACK RTLREF
mkdir -p "$OUT"
(cd model && cc -O2 -ffp-contract=off -fno-fast-math -Wall -o lbmref lbmref.c mx/hw_ref.c -lm)
for L in $LATS; do for sh in $SHIFTS; do for n in $UNITS; do
  echo "$L $sh $n"; done; done; done | xargs -P 4 -L 1 sh -c 'tb/build_top.sh $0 $1 $2 build/top_$0_s$1_n$2$TAG $MX $PACK $RTLREF'
: > "$OUT/top.log"
# lattice case shift from steps seed, then units
{
for n in $UNITS; do for sh in $SHIFTS; do
  case " $LATS " in *" d3q19 "*)
    echo "d3q19 taylor_green3d $sh 0 8 21 $n"
    echo "d3q19 cavity3d $sh 19000 10 23 $n"
    echo "d3q19 poiseuille3d $sh 39000 60 25 $n";;
  esac
  case " $LATS " in *" d2q9 "*)
    echo "d2q9 poiseuille $sh 39000 300 2 $n"; echo "d2q9 couette $sh 0 300 1 $n"
    echo "d2q9 taylor_green $sh 0 100 3 $n"
    echo "d2q9 cavity $sh 0 300 4 $n"; echo "d2q9 cavity $sh 49000 200 5 $n"
    echo "d2q9 cyl1 $sh 25000 150 7 $n"; echo "d2q9 cyl2 $sh 25000 100 9 $n";;
  esac
done; done
} | xargs -P "$JOBS" -L 1 sh -c '
  d="$0/$2_s$3_from$4_n$5_u$7"; mkdir -p "$d"
  LBM_EXPORT="$d" LBM_EXPORT_FROM=$4 model/lbmref "$2" $ST "$3" fp32 "$5" > "$d/export.log" 2>&1
  build/top_$1_s$3_n$7$TAG/Vlbm_top "$d" "$6" > "$d/tb.log" 2>&1 || true
  echo "$2 shift=$3 from=$4 steps=$5 units=$7: $(tail -2 "$d/tb.log" | tr "\n" " ")" >> "$0/top.log"
' "$OUT"
echo "ALL DONE" >> "$OUT/top.log"
