#!/bin/sh
# Host program (host/lbm_board.py) against the board testbench over TCP, to
# the bit against the model, for one lattice, shifting and unit count:
#   run_board.sh LATTICE SHIFT NCU PORT CASE_DIR...   (MX=1: cell-block storage;
# PACK=1 with MX=1: packed rows, cases exported with LBM_MX_PACK=1; PACK=1 with
# MX=0: dense FP32 rows, cases exported with LBM_FP32_PACK=1; REF=1: the tile
# reference, with MX=1 PACK=1, cases exported with LBM_MX_REF=1 or 2)
set -e
cd "$(dirname "$0")/.."
L=$1; SH=$2; N=$3; PORT=$4; shift 4
MX=${MX:-0}; PACK=${PACK:-0}
B=build/board_${L}_s${SH}_n${N}
[ "$MX" = 1 ] && B=${B}_mx
[ "$PACK" = 1 ] && { [ "$MX" = 1 ] && B=${B}_pk || B=${B}_fpk; }
[ -n "$MAXBEATS" ] && [ "$MAXBEATS" != 16 ] && B=${B}_b$MAXBEATS
[ "${REF:-0}" = 1 ] && B=${B}_ref
[ -x $B/Vlbm_board ] || tb/build_board.sh $L $SH $N $B 4 $MX $PACK
$B/Vlbm_board $PORT > $B.tb.log 2>&1 &
sleep 1
python3 -u host/lbm_board.py --tcp 127.0.0.1:$PORT "$@"
wait
cat $B.tb.log
