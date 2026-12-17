#!/bin/sh
# Build the board testbench (lbm_board: lbm_top + uart_host, UART over TCP):
#   build_board.sh LATTICE SHIFT NCU OUTDIR [DIV [MX [PACK]]]   (binary OUTDIR/Vlbm_board)
# MX = 1: cell-block storage (D2Q9, SHIFT 1), one lane per unit
# PACK = 1: packed rows (MX = 1) or dense FP32 rows (MX = 0), one lane
# MAXBEATS (environment, default 16): beats per burst of each unit
# REF (environment, default 0): 1 = the tile reference (MX = 1, PACK = 1)
set -e
cd "$(dirname "$0")/.."
L=$1; SH=$2; N=$3; OUT=$4; DIV=${5:-4}; MX=${6:-0}; PK=${7:-0}
python3 gen/gen_collide.py --lattice "$L" --shift "$SH" --out "$OUT/gen" > /dev/null
NL=$(( $(sed -n 's/.*RECW *= *\([0-9]*\).*/\1/p' "$OUT/gen/lbm_lat_pkg.sv") / 256 ))
{ [ "$MX" = 1 ] || [ "$PK" = 1 ]; } && NL=1
verilator --cc --exe --build -j 8 -O3 -Wno-fatal --top-module lbm_board -GNCU=$N -GMX=$MX -GPACK=$PK -GMAXBEATS=${MAXBEATS:-16} -GREF=${REF:-0} -Irtl/mx -GMAX_NX=512 -GMAX_NY=128 \
  -GDIV=$DIV -GTIMEOUT=2000000 -Mdir "$OUT" -CFLAGS "-O2 -std=c++17 -DNCU=$N -DNL=$NL -DDIV=$DIV" \
  "$OUT/gen/lbm_lat_pkg.sv" rtl/delay.sv rtl/fp_round_p.sv \
  rtl/fp_add.sv rtl/fp_mul.sv rtl/fp_div.sv rtl/sync_fifo.sv rtl/pf_fifo.sv "$OUT/gen/lbm_dp.sv" \
  rtl/mx/lbmx_enc.sv rtl/mx/lbmx_dec.sv rtl/lbmx_enc_off.sv rtl/lbm_mx_dp.sv rtl/lbm_ref.sv rtl/lbm_cu.sv rtl/reg_slice.sv rtl/i2c_byte.sv rtl/lbm_top.sv synth/vcu128/uart_host.sv synth/vcu128/lbm_board.sv \
  tb/tb_board.cpp > "$OUT.build.log" 2>&1
