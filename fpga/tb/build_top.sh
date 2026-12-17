#!/bin/sh
# Build the multi-unit testbench for a lattice, shifting and unit count:
#   build_top.sh LATTICE SHIFT NCU OUTDIR [MX] [PACK] [REF]   (Verilator binary OUTDIR/Vlbm_top)
# MX = 1: cell-block storage of CCS (D2Q9, SHIFT 1); PACK = 1 packed rows; REF = 1 the tile
# reference (MX = 1, PACK = 1). VFLAGS goes to
# Verilator: VFLAGS=+define+MX_DEBUG=c prints the encoder inputs of cell c
# (as LBM_MX_DEBUG=c does in model/lbmref).
set -e
cd "$(dirname "$0")/.."
L=$1; SH=$2; N=$3; OUT=$4; MX=${5:-0}; PK=${6:-0}; RF=${7:-0}
python3 gen/gen_collide.py --lattice "$L" --shift "$SH" --out "$OUT/gen" > /dev/null
verilator $VFLAGS --cc --exe --build -j 8 -O3 -Wno-fatal --top-module lbm_top -GNCU=$N -GMX=$MX -GPACK=$PK -GREF=$RF -Irtl/mx -GMAX_NX=512 -GMAX_NY=128 \
  -Mdir "$OUT" -CFLAGS "-O2 -std=c++17" "$OUT/gen/lbm_lat_pkg.sv" rtl/delay.sv rtl/fp_round_p.sv \
  rtl/fp_add.sv rtl/fp_mul.sv rtl/fp_div.sv rtl/sync_fifo.sv rtl/pf_fifo.sv "$OUT/gen/lbm_dp.sv" \
  rtl/mx/lbmx_enc.sv rtl/mx/lbmx_dec.sv rtl/lbmx_enc_off.sv rtl/lbm_mx_dp.sv rtl/lbm_ref.sv rtl/lbm_cu.sv rtl/reg_slice.sv rtl/lbm_top.sv tb/tb_top.cpp > "$OUT.build.log" 2>&1
