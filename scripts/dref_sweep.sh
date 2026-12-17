#!/bin/bash
# d (FP64 grid N against 2N) of u, f - f^eq and the wall shear for the six
# cases. Usage: scripts/dref_sweep.sh [OUT] [JOBS]
set -e
cd "$(dirname "$0")/.."
OUT=${1:-runs/dref}
J=${2:-6}
mkdir -p "$OUT"
make -s lbm_mx
printf '%s\n' cyl2 cyl1 cavity taylor_green poiseuille couette |
  xargs -P "$J" -I{} sh -c 'S=$(date +%s); ./lbm_mx {} "'"$OUT"'/{}" --dref > "'"$OUT"'/{}.log" 2>&1;
    echo "$(date +%H:%M:%S) {} rc=$? $(( $(date +%s) - S ))s"'
echo "dref sweep finished"
