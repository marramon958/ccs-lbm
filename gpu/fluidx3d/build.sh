#!/bin/bash
# Builds the FluidX3D D2Q9 benchmark in three storage variants: fp32, fp16s, fp16c,
# as DIR/b_fp32, DIR/b_fp16s and DIR/b_fp16c (the F6DIR of ../g6c_same.sh).
#   bash build.sh DIR      (DIR/FluidX3D: a checkout of FluidX3D at 0497562)
set -e
SETUP=$(cd "$(dirname "$0")" && pwd)/bench_setup.cpp
cd "${1:?directory with a FluidX3D 0497562 checkout in FluidX3D/}"
for v in fp32 fp16s fp16c; do
  rm -rf "b_$v"; cp -r FluidX3D "b_$v"; cd "b_$v"
  python3 - "$v" "$SETUP" <<'PY'
import sys,re
v=sys.argv[1]; p='src/defines.hpp'; s=open(p).read()
s=s.replace('//#define D2Q9','#define D2Q9',1).replace('\n#define D3Q19','\n//#define D3Q19',1)
s=s.replace('\n#define FP16S','\n//#define FP16S',1)
if v=='fp16s': s=s.replace('//#define FP16S','#define FP16S',1)
if v=='fp16c': s=s.replace('//#define FP16C','#define FP16C',1)
open(p,'w').write(s)
p='src/setup.cpp'; s=open(p).read()
a=s.index('#ifdef BENCHMARK'); b=s.index('#endif // BENCHMARK')+len('#endif // BENCHMARK')
s=s[:a]+open(sys.argv[2]).read()+s[b:]
open(p,'w').write(s)
PY
  grep -E "^#define (D2Q9|D3Q19|FP16S|FP16C|BENCHMARK|SRT)" src/defines.hpp | tr '\n' ' '; echo
  make Linux -j"$(nproc)" >build.log 2>&1 || { tail -20 build.log; exit 1; }
  cd ..
done
ls -l b_*/bin/FluidX3D
