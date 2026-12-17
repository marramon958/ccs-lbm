# The FPGA solver on the VCU128 (Section VI of the paper)

D2Q9 solver with four units at 240 MHz on an AMD VCU128 (XCVU37P), one
DDR4 channel, in three designs that differ only in how a cell is stored:
FP32 in dense rows, CCS in packed rows, and CCS with the tile reference.
This is the code the board runs of the paper were made with, and their
logs.

## Contents

| Path | Content |
|---|---|
| `model/lbmref.c` | the reference validation model: a bit-exact C model of the solver (FP32 collision, every storage of the three designs, packed rows, tile reference) with an FP64 run in lockstep |
| `model/mx/hw_ref.[ch]` | the CCS encoder and decoder of the model: the version of `hw/hw_ref.[ch]` the model was validated with (`lbmref.c` adds the tile reference) |
| `model/e0/` | the acceptance test of the paper applied to the model (`e0_check.py`, `ref_check.py`) and the reference cases and error measure it uses (`cases.py`, `compare.py`) |
| `model/results/e0/summary.txt` | its result: e/ε of every flow and run |
| `rtl/` | the solver in SystemVerilog: `lbm_top.sv` (units, slabs, register bus), `lbm_cu.sv` (one unit: streaming, row packing, memory traffic), `lbm_mx_dp.sv` (the CCS datapath), `lbm_ref.sv` and `lbmx_enc_off.sv` (the tile reference), `mx/` (the CCS encoder and decoder of `hw/rtl/` as the solver was validated with), FP32 arithmetic, FIFOs |
| `gen/gen_collide.py` | generator of the streaming and collision datapath (`lbm_dp.sv`, `lbm_lat_pkg.sv`), in the operation order of the model |
| `tb/` | Verilator testbenches: the solver against the model (`run_top.sh`) and the board's top level against the host program (`run_board.sh`) |
| `synth/vcu128/` | top level, constraints and Vivado scripts of the board (`build.tcl`, `program.tcl`) |
| `host/` | the host program (`lbm_board.py`: loads a case, runs it, compares it with the model to the bit), the board power readout (`board_power.py`) and the board runs (`board_run.sh`) |
| `results/` | logs and reports of the paper (below) |

The RTL keeps the HBM back-end and the D3Q19 lattice of the solver; the
paper uses neither.

## Requirements

A C11 compiler, Python 3, Verilator 5 for the testbenches, AMD Vivado 2023.2
for the bitstreams (any Vivado that knows the part programs the board), and
the VCU128 on the USB UART of the host.

## The model and the acceptance test

```
cd fpga/model
cc -O2 -ffp-contract=off -fno-fast-math -Wall -o lbmref lbmref.c mx/hw_ref.c -lm
python3 e0/e0_check.py gen  WORK
python3 e0/e0_check.py run  WORK -j 8
python3 e0/e0_check.py summary WORK
```

`summary` prints e/ε for every flow and run: FP64 on the grid and on the
grid refined twice (the discretisation error d), FP32 storage, and CCS with
the default random stream and seven others (`mx`, `mx_s1` to `mx_s7`).

## The solver against the model under Verilator

From `fpga/`:

```
MX=1 PACK=1 sh tb/run_top.sh build/pk 8         # CCS, packed rows
MX=0 PACK=1 sh tb/run_top.sh build/fpk 8        # FP32, dense rows
MX=1 PACK=1 REF=1 sh tb/run_top.sh build/ref1 8 # CCS with the tile reference
```

Each exports the seven test runs of the six flows from the model, with 1
to 4 units, and checks every word of the final lattice and every row length.
`TB_DDR=2` shares one memory channel between all ports, as on DDR4, and
`TB_WSTALL=500,2000` also stops the write channel 500 cycles out of every
2000.

## On the board

Build a bitstream (from `fpga/`). The arguments after the output directory
are the largest slab (1024 x 256 cells), the units per SLR, Vivado's
directive, then `MX PACK MEM REF`; the burst length is `LBM_MAXBEATS`, in
32-byte beats:

```
python3 gen/gen_collide.py --lattice d2q9 --shift 1 --out build/gen_d2q9
LBM_MAXBEATS=128 vivado -mode batch -source synth/vcu128/build.tcl \
    -tclargs build/gen_d2q9 4 240 out/pk 1024 256 2 default 1 1 ddr 0
```

FP32 in dense rows is `... 0 1 ddr 0`, CCS with the tile reference
`... 1 1 ddr 1` (the paper's build used `explore` for it).

Export the cases with the model (`LBM_EXPORT`), with the storage of the
design (`LBM_MX_PACK=1` for CCS, `LBM_FP32_PACK=1` for FP32, and
`LBM_MX_PACK=1 LBM_MX_REF=1` for the tile reference):

```
mkdir -p cases_pk/cavity_s1_from49000_n200 cases_pk/tg1024_n100
LBM_MX_PACK=1 LBM_EXPORT=cases_pk/cavity_s1_from49000_n200 LBM_EXPORT_FROM=49000 \
    model/lbmref cavity mx 1 fp32 200
LBM_MX_PACK=1 LBM_TG_N=1024 LBM_EXPORT=cases_pk/tg1024_n100 \
    model/lbmref taylor_green mx 1 fp32 100
```

(the other cases as in `tb/run_top.sh`), then run the eight cases to the
bit and the two energy runs:

```
sh host/board_run.sh out/pk/lbm.bit cases_pk pk
```

## Results (`results/`)

| Paper | Files |
|---|---|
| Table "The same FPGA solver on one DDR4 channel": FP32 dense and CCS rows | `ddr4_bursts/energy_b128.log` |
| the same table, CCS with the tile reference | `tile_reference/board/energy_n4.log`, `energy_n4b.log` (the paper's design: `n4b`, built with Vivado's explore directive) |
| Burst series 512 B, 1, 2 and 4 KB (239.5, 304.0, 399.8, 469.4 MLUPS), two units against four, FP32 in plain records | `ddr4_bursts/energy_b16.log`, `energy_b32.log`, `energy_b64.log`, `energy_b128.log` |
| (a) all three designs match their model to the bit on the board | `ddr4_bursts/board/board_{fpk,pk}_n4_240b*.log` (FP32 dense, CCS; one log per burst length), `tile_reference/board/n4.log`, `n4b.log` |
| (a) the same under Verilator, 1 to 4 units, with and without the shared channel | `verilator/verilator_{fpk,fpk_ddr,fpk_ws,pk_ws}.log`, `verilator/verilator_ref{1,1_ddr,2}.log` |
| (b) the CCS model passes the acceptance test with eight streams (worst e/ε 0.60, cavity) | `../model/results/e0/summary.txt` |
| LUTs, DSPs and UltraRAMs per unit, timing at 240 MHz, power estimate | `*/builds/*/util_impl.rpt`, `util_impl_hier.rpt`, `timing_check.txt`, `power.rpt` |

Board logs: `pk` is CCS in packed rows, `fpk` FP32 in dense rows, `fp` FP32
in plain records (one 256-bit beat per cell); `n4`/`n2` the number of
units; `b16` to `b128` the burst length in beats. The energy logs give the
rate (MLUPS), the bytes moved per update, the mean power of every board
rail, idle and running, and the energy per update; the paper quotes the
regulator outputs. The host name in the Vivado reports is removed.
