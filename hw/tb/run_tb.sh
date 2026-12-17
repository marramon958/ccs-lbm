#!/bin/sh
# run_tb.sh F NC PIPE [VECTOR_FILES...]: build and run the bit-exact check
set -e
F=$1
NC=$2
PIPE=$3; shift 3
D=obj_F${F}_NC${NC}_P${PIPE}
rm -rf "$(dirname "$0")/$D" # always rebuild from the current sources
cd "$(dirname "$0")"
verilator --cc --exe --build -O2 -Wno-WIDTH -Wno-UNUSEDSIGNAL -Wno-UNSIGNED --Mdir $D --top-module tb_top \
  -GF=$F -GNC=$NC -GPIPE=$PIPE -CFLAGS "-O2 -DTB_F=$F -DTB_NC=$NC -DTB_PIPE=$PIPE" \
  -I../rtl tb_top.sv ../rtl/lbmx_enc.sv ../rtl/lbmx_dec.sv tb_main.cpp ../hw_ref.c >$D.build.log 2>&1 || {
    tail -30 $D.build.log; exit 1
  }
./$D/Vtb_top "$@"
