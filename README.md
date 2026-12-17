# CCS: exactly conservative sub-16-bit storage for the lattice Boltzmann method

Code and data for the paper

> M. Ramos and J. Flich, "Fewer Bits, Conserved Mass: CCS, Exactly
> Conservative Sub-16-Bit Storage for the Lattice Boltzmann Method",
> *IEEE Transactions on Parallel and Distributed Systems*, submitted.

Repository: https://github.com/marramon958/ccs-lbm. Archived release: **TODO: DOI (Zenodo), at acceptance**.

CCS stores the populations of a D2Q9 lattice Boltzmann solver as integers on
one step common to the whole domain, with a 4-bit width tag per cell, and
rounds each cell so that its mass and momentum are kept exactly, bit for bit
(in flows without a moving wall). This repository holds everything needed to
check the paper's results:

- the software solver `lbm_mx`, which runs every storage format of the paper
  in lockstep with an FP64 reference of the same scheme;
- the bit-exact encoder and decoder of CCS, as a C model and as RTL, with the
  Verilator testbenches and the synthesis scripts;
- the reference validation model of the FPGA solver, with the CCS RTL inside,
  and the board logs;
- the CUDA kernels and logs behind the GPU measurements;
- the scripts that run every sweep and regenerate every table and figure,
  with summaries of their outputs.

## Contents

| Path | Content |
|---|---|
| `lbm_mx.c`, `verify.inc` | the solver: test flows, time step, storage formats, comparison with FP64 |
| `mxq.c`, `mxq.h`, `quant.h` | bit-exact codecs of the baseline formats (per-value floats, block floating point, OCP MX) |
| `hw/hw_ref.[ch]` | bit-exact C model of the CCS encoder and decoder (hardware form) |
| `hw/rtl/`, `hw/tb/`, `hw/synth/` | RTL of the encoder and decoder, Verilator testbenches, synthesis scripts |
| `tests/` | codec tests (`make test`) |
| `scripts/` | sweeps and evaluations, one pair per group of tables (see below) |
| `error_control/compare.py` | period and amplitude of a wake probe, used by the evaluations |
| `data/figures/` | data of the figures that plot run outputs (written by `fig_data.py`) |
| `data/verification/` | tables, maps and data of the verification against FP64 (written by `ver_eval.py`) |
| `fpga/` | the FPGA solver of Section VI: its reference validation model, RTL, testbenches, board scripts and the logs of the board runs (`fpga/README.md`) |
| `gpu/` | the CUDA kernels of Section VI-B, their host emulation and tests, the FluidX3D comparison and its logs (`gpu/README.md`) |

## Requirements

- A C11 compiler (gcc or clang) and `make`.
- Python 3.7 or later. The evaluation scripts use only the standard library.
- For the ZFP baseline only: libzfp 1.0.1.
- For `hw/` and `fpga/`: Verilator (testbenches) and AMD Vivado (synthesis);
  for the board runs, an AMD VCU128.
- For `gpu/`: the CUDA toolkit and an NVIDIA GPU (the paper used a V100
  and an A100); for the comparison, FluidX3D at commit 0497562.

## Build

```
make && make test
```

The `Makefile` compiles with `-ffp-contract=off`. Compilers that fuse
`a*b + c` into one instruction by default (clang on arm64, for example)
would otherwise give other bits than gcc on x86-64, and the runs would not
reproduce across machines.

The C sources are formatted with clang-format (`.clang-format`), the
Python scripts with ruff (`ruff.toml`) and the shell scripts with shfmt
(`.editorconfig`). The files in `fpga/` and `gpu/` keep the layout they had
when the board and GPU runs were made.

## A first run

The decaying Taylor–Green vortex (128², 1000 steps), stored in CCS at the
design point (step 11 bits below the characteristic velocity U = 0.01,
dither, hardware form of the rounding), against FP64 in lockstep. It takes
a few seconds:

```
./lbm_mx taylor_green out/tg --m3 cons2 --bits 16 --step 18 --dither --hw 0:8
```

`out/tg/m3.csv` has one row per snapshot. Among its columns: the relative
L2 error of the velocity against FP64 (`e_u_l2`, 2.7e-4 at the end), the
drift of mass and momentum (`mass_drift`, `jx_drift`, `jy_drift`, exactly
zero) and the bits per population read (`bits_pop`, 13.25).

With the tile reference, each 4 × 4 tile of cells stores its values as
offsets from the equilibrium of the tile. The run is the same, bit for bit,
and the stored values are narrower:

```
./lbm_mx taylor_green out/tg_ref --m3 cons2 --bits 16 --step 18 --dither --hw 0:8 --ref eq
```

Here `e_u_l2` is the same and `bits_pop` is 9.50. The comment at the top of
`lbm_mx.c` lists every case and option.

## Reproducing the paper

Each group of results has a sweep, which runs `lbm_mx` once per flow and
format, and an evaluation, which reads the run outputs and writes Markdown
tables. The tables of the paper were copied from those. The evaluations
take the directory `error_control/` as their second argument. Every sweep
takes `-j N` (or a JOBS argument) for parallel runs, and skips the runs
that are already done.

Every run is one thread. The times below are core-hours on an AMD EPYC
7282 node. The two-cylinder flow (800 × 80 cells, 2.6·10⁵ steps) takes 4–6
hours per run and dominates every sweep; a run of the other five flows
takes a few minutes. We ran the sweeps on a SLURM cluster.

| Paper | Sweep | Evaluation | Core-hours |
|---|---|---|---|
| Table "Summary" (main), Fig. "Cost and accuracy" | `r1_sweep.py`, `m2_sweep.py`, `m5a_sweep.py` | `r1_eval.py`, `m2_eval.py` | ~290 |
| ZFP points of the same table and figure | `FORMATS=zfp8,...,zfp16 m2_sweep.py` (build with `make ZFP=1`) | `m2_eval.py` | ~60 |
| Table "Uniform storage formats" (S) | `m2_sweep.py` | `m2_eval.py` | (above) |
| Table "Cell block with a scale per cell" (S), Fig. "Total mass drift" (S) | `m3_sweep.py` | `m3_eval.py`; `fig_data.py drift` | ~70 |
| Tables "CCS per flow" and "Constrained rounding on the common step" (S) | `m4_sweep.py` | `m4_eval.py`, `r1_eval.py` | ~65 |
| Table "Grouping of width tags" (S) | `m6_sweep.sh` | `m6_eval.py` | ~4 |
| Table "Tile reference" (S), Fig. "Width of the stored cells" (S) | `ref_sweep.py` | `ref_eval.py`; `fig_data.py widths` | ~40 |
| Table "Storing f − f^eq on its own scale" (S) | `neq_sweep.sh` | `neq_eval.py` | ~70 |
| Tables "Discretisation error d" (S) | `dref_sweep.sh` | `dref_eval.py`, `pois_offset.py` | TODO |
| Tables "Verification against FP64" and "Forces" (S), Figs. "Error maps", "One step", "Wake" (S) | `ver_sweep.sh` | `ver_eval.py` (writes `data/verification/`) | ~13 |
| Fig. "Probe behind two cylinders" (S) | (the design-point run of `m5a_sweep.py`) | `fig_data.py probe` | (above) |
| Discussion: cavity at Re 1000, grids refined r = 2 and 4 | `r66_sweep.py` | `r66_eval.py` | ~155 |
| Lehmann et al.'s channel regime | `a01_lehmann.sh` | `a01_eval.py` | < 1 |

(S): in the supplement.

Three figures plot run outputs directly, with no evaluation in between;
`scripts/fig_data.py` writes their data files in `data/figures/` from the run
directories of the sweeps above:

```
python3 scripts/fig_data.py widths \
    runs/ref/{poiseuille,couette,taylor_green,cavity,cyl1,cyl2c}/k11_off -- \
    runs/ref/{poiseuille,couette,taylor_green,cavity,cyl1,cyl2c}/k11_ref
python3 scripts/fig_data.py drift runs/m3/tg_long/plain_m14_sr runs/m3/tg_long/cons2_m14
python3 scripts/fig_data.py probe runs/m5a/cyl2c/hw0_f8_k11
```

`widths` takes the six flows without the tile reference, then `--`, then
the six with it, and averages the fractions of the flows; `drift` writes the
magnitudes of the mass drift (the figure has a log axis); `probe` writes the
last 1000 samples of the transverse velocity. With `-o FILE` each writes
elsewhere.

For example, the uniform formats:

```
python3 scripts/m2_sweep.py ./lbm_mx runs/m2 -j 8
python3 scripts/m2_eval.py runs/m2 error_control
```

The ZFP baseline needs libzfp (1.0.1 in the paper) and `make ZFP=1`
(`ZFP_DIR` points to its installation, `~/.local` by default). Its formats
are `zfpR`, ZFP at a fixed rate of R bits per value with blocks aligned to
64-bit words (so R is rounded up to a multiple of 4), and `zfpRu`, without
that alignment. These are the runs of the paper:

```
make ZFP=1
FORMATS=zfp6,zfp8,zfp9,zfp10,zfp11,zfp12,zfp13,zfp14,zfp16 \
    python3 scripts/m2_sweep.py ./lbm_mx runs/m2 -j 8
FORMATS=zfp9u,zfp10u,zfp11u,zfp13u,zfp14u,zfp15u \
    python3 scripts/m2_sweep.py ./lbm_mx runs/m2 -j 8
```

TODO: pending before release. The run-output summaries are not yet in
`runs/`.

## Hardware

TODO: Verilator testbenches (`hw/tb/run_tb.sh`) and out-of-context synthesis
on a Kintex UltraScale KU115 (`hw/synth/run_all.sh`).

The FPGA solver on the VCU128 (Section VI) is in `fpga/`; `fpga/README.md`
builds the model and runs the acceptance test, the testbenches and the board
runs, and maps every number of the section to its log:

| Paper | Files |
|---|---|
| Table "The same FPGA solver on one DDR4 channel" | `fpga/results/ddr4_bursts/energy_b128.log`, `fpga/results/tile_reference/board/energy_n4b.log` |
| Burst series (512 B to 4 KB) | `fpga/results/ddr4_bursts/energy_b{16,32,64,128}.log` |
| (a) bit-exact on the board and under Verilator | `fpga/results/ddr4_bursts/board/`, `fpga/results/tile_reference/board/`, `fpga/results/verilator/` |
| (b) acceptance test of the CCS model, eight streams | `fpga/model/results/e0/summary.txt` (`fpga/model/e0/e0_check.py`) |
| LUTs per unit, timing, power estimate | `fpga/results/*/builds/` |

The GPU kernels (Section VI-B) are in `gpu/`; `gpu/README.md` builds and
checks them, runs the six flows and the comparison with FluidX3D, and maps
the GPU table to its logs:

| Paper | Files |
|---|---|
| Table "D2Q9 on GPUs": MLUPS and nJ | `gpu/results/{v100,a100}_same.txt` (`gpu/gpu_table.py`) |
| Table "D2Q9 on GPUs": passes, CCS rows | `gpu/results/e0_verdicts.md` (`gpu/g2_eval.py`) |
| The host emulation reproduces the GPU to the bit | `gpu/results/{v100,a100}_packed_checks.log` |

## License

- Code, RTL and scripts: BSD 3-Clause License, in `LICENSE`.
- Data (`runs/`, `data/`, `fpga/results/`, `fpga/model/results/`, `gpu/results/`): Creative Commons Attribution
  4.0 International (CC BY 4.0), in `LICENSE-data`.

Copyright (c) 2026, Universitat Politècnica de València.

## Citation

TODO: BibTeX entry of the paper once it has a DOI.
