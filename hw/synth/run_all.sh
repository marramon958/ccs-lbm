#!/bin/bash
# run_all.sh: every hardware block, one after another (on the Vivado host).
# PIPE=1 everywhere: the last combinational stage ends in a register.
cd "$(dirname "$0")/.."
ONLY="${1:-}" # optional: run only the tags that start with this prefix
source /opt/Xilinx/Vivado/2022.2/settings64.sh
mkdir -p out
[ -f out/summary.csv ] || echo "tag,top,generics,period_ns,wns_ns,fmax_mhz,lut,ff,dsp" >out/summary.csv
run() {
  [[ -n "$ONLY" && "$4" != "$ONLY"* ]] && return
  echo "=== $(date +%T) $4"
  vivado -mode batch -nojournal -nolog -source synth/synth_one.tcl -tclargs "$@" >out/$4.log 2>&1
  tail -1 out/summary.csv
}
run wrap_lbmx_dec 3.0 "PIPE=1" lbmx_dec
run wrap_fp16s_enc 3.0 "PIPE=1" fp16s_enc
run wrap_fp16s_dec 3.0 "PIPE=1" fp16s_dec
run wrap_mxc_enc 3.0 "PIPE=1" mxc_enc
run wrap_mxc_dec 3.0 "PIPE=1" mxc_dec
run wrap_lbmx_enc 3.0 "F=8 NC=0 PIPE=1" lbmx_enc_nc0
run wrap_lbmx_enc 3.0 "F=8 NC=1 PIPE=1" lbmx_enc_nc1
run wrap_lbmx_enc 3.0 "F=8 NC=2 PIPE=1" lbmx_enc_nc2
echo "=== done $(date +%T)"
