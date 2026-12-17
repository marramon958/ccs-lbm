#!/bin/bash
# Builds and runs tb/tb_i2c.cpp (rtl/i2c_byte.sv with Q = 8, TMO = 20000).
set -e
cd "$(dirname "$0")/.."
verilator --cc --exe --build -j 8 -O2 -Wall -Wno-fatal --top-module i2c_byte -GQ=8 -GTMO=20000 \
  --Mdir build/obj_i2c rtl/i2c_byte.sv tb/tb_i2c.cpp -o tb_i2c >build/i2c_build.log 2>&1 || { tail -30 build/i2c_build.log; exit 1; }
grep -i -E "%Warning" build/i2c_build.log | head -20 || true
build/obj_i2c/tb_i2c
