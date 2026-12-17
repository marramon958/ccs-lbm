#!/bin/sh
# One design on the VCU128: the eight cases to the bit against the model,
# then the two energy runs (Taylor-Green 1024^2 for 20 000 steps, the
# two-cylinder wake for 10^6 steps). Run from fpga/ with the bitstream
# programmed by Vivado and the cases exported by model/lbmref (README.md):
#   sh host/board_run.sh BITSTREAM CASES_DIR TAG
# writes logs/TAG.log (the bit-exact runs) and logs/energy_TAG.log.
cd "$(dirname "$0")/.." || exit 1
B=$1
C=$2
mkdir -p logs
L=logs/$3.log
E=logs/energy_$3.log
: >"$L"
vivado -mode batch -nojournal -nolog -source synth/vcu128/program.tcl -tclargs "$B" >"logs/program_$3.log" 2>&1 || {
  echo PROGRAM FAILED >>"$L"
  exit 1
}
echo "programmed $B" >>"$L"
for c in couette_s1_from0_n300 poiseuille_s1_from39000_n300 taylor_green_s1_from0_n100 cavity_s1_from0_n300 cavity_s1_from49000_n200 cyl1_s1_from25000_n150 cyl2_s1_from25000_n100 tg1024_n100; do
  echo "== $c" >>"$L"
  timeout 3600 python3 -u host/lbm_board.py --baud 12e6 --mhz 240 "$C/$c" >>"$L" 2>&1
done
echo ALL DONE >>"$L"
: >"$E"
P="python3 -u host/lbm_board.py --baud 12e6 --mhz 240 --power --idle 10"
echo "== $3 tg1024 20k" >>"$E"
$P --steps 20000 "$C/tg1024_n100" >>"$E" 2>&1
echo "== $3 cyl2 1M" >>"$E"
$P --steps 1000000 "$C/cyl2_s1_from25000_n100" >>"$E" 2>&1
echo ALL DONE >>"$E"
