# The CCS kernels on GPUs (Section VI-B of the paper)

CUDA kernels that run the update of `lbm_mx.c` with CCS storage on a GPU,
in place (Esoteric-Pull): every population is an integer on the common step
of its cell, in a 16-bit field, or in a 14-bit field packed per warp with an
escape table for the values that do not fit. A host emulation compiled from
the same code checks the GPU to the bit. This is the code the GPU rows of the
paper were measured with, and their logs.

## Contents

| Path | Content |
|---|---|
| `g2b_e0.cu`, `g2b_e0.h` | the kernels and their host emulation |
| `g2b_main.c` | the driver: the six test flows on the GPU against the FP64 reference of `../lbm_mx.c` (included unchanged), the bit checks against the host emulation (`--check`) and the timing runs (`--bench`) |
| `cellblock.h`, `cellblock_tile.h`, `codec.h`, `d2q9.h`, `warp.cuh` | the CCS encoder and decoder of a cell, the D2Q9 lattice and the warp-level packing |
| `test_codec.cpp`, `test_cellblock.cpp`, `test_warp.cu` | unit tests: the encoder against `../mxq.c` and `../hw/hw_ref.c`, the warp packing on the GPU |
| `g2b_sweep.sh`, `g2_eval.py` | the six flows with three random streams, and their verdicts |
| `g6c_same.sh`, `g6c_analyze.py`, `gpu_table.py` | rate and energy against FluidX3D in one job, and the table |
| `fluidx3d/` | the FluidX3D builds of the comparison: `build.sh` and the benchmark set-up `bench_setup.cpp` |
| `results/` | logs of the paper (below) |

The options of `g2b` are listed at the top of `g2b_main.c`. The kernel of
the paper is `--inplace --fastk --fint --enc32 --h3 --hkey --fma` with
`--fast`, and `--pw 14` for the 14-bit fields.

## Requirements

The CUDA toolkit (nvcc) and an NVIDIA GPU; the paper used a V100-PCIE-32GB
(`ARCH=sm_70`) and an A100-PCIE-40GB (`ARCH=sm_80`), both with a 250 W
limit. The host tests need only a C++17 compiler. The FluidX3D comparison
needs a checkout of FluidX3D at commit 0497562
(<https://github.com/ProjectPhysX/FluidX3D>) and OpenCL.

## Build and test

From `gpu/`:

```
make host-test                 # encoder and cell block on the CPU
make ARCH=sm_80 gpu-test       # warp packing on the GPU
make ARCH=sm_80 g2b
./g2b poiseuille - --check 30 --fast --inplace --fastk --fint --enc32 --h3 --hkey --fma
./g2b poiseuille - --check 30 --fast --inplace --fastk --fint --enc32 --h3 --hkey --fma --pw 14
```

`--check N` runs N steps on the GPU and in the host emulation and compares
every stored value; `results/{v100,a100}_packed_checks.log` hold these
checks for the six flows.

## The six flows

```
for s in 1 2 3; do SEED=$s sh g2b_sweep.sh WORK c16; done
python3 g2_eval.py WORK .. g2b_epf7_fast_s1:"CCS 16 bits, seed 1":16 \
  g2b_epf7_fast_s2:"CCS 16 bits, seed 2":16 g2b_epf7_fast_s3:"CCS 16 bits, seed 3":16
```

`c14` instead of `c16` runs the 14-bit fields; their `m2.csv` and
`probe*.csv` are the same, byte for byte, as those of `c16`, and those of the
A100 the same as those of the V100.

## Rate and energy

```
bash fluidx3d/build.sh F6DIR          # F6DIR/FluidX3D: the checkout
sh g6c_same.sh $PWD OUT F6DIR
python3 g6c_analyze.py OUT > OUT/same.txt
python3 gpu_table.py OUT
```

`g6c_same.sh` logs whole-board power with nvidia-smi every 50 ms, idles
10 s, then runs FluidX3D FP32, FP16S and FP16C and the 16- and 14-bit kernels
on Taylor–Green at 4096², in two rounds of opposite order. The `F6_*`
environment variables and the `F6` tag in the FluidX3D output are the names
the benchmark set-up was written with. Power is the median over
[T0 + 1 s, T1] of each timed window.

## Results and the paper

| Paper | File |
|---|---|
| Table "D2Q9 on GPUs": MLUPS and nJ | `results/{v100,a100}_same.txt`, through `gpu_table.py` (mean of the two rounds; three cells differ by 1 MLUPS from the paper, which used the unrounded values) |
| Table "D2Q9 on GPUs": passes, CCS rows; worst e/ε 0.63 with three streams | `results/e0_verdicts.md` (`g2_eval.py`) |
| Table "D2Q9 on GPUs": passes, FluidX3D rows | the CPU runs of FP32, FP16S and FP16C storage in `../lbm_mx.c` (main README) |
| The host emulation reproduces the GPU to the bit | `results/{v100,a100}_packed_checks.log` |
| 14-bit escape tables, 84 MB at 4096² | 2 tables × 2²² entries × 10 B, the default `--esc-cap` at 14 bits |

The verdicts in `results/e0_verdicts.md` were run with the cylinder of the
second wake flow as it was before the paper's final geometry (`cyl2` in
`../lbm_mx.c`).
