# Verification against FP64 (issue 10)

Relative L2 over all fluid cells and the 20 snapshots, and relative L-infinity (largest error over cells and snapshots divided by the largest FP64 value). rho is absolute (rho0 = 1). Location of the largest error as iteration (x, y). Cases with walls only for the wall shear.

### fixed-step cell block, k = 11 (design point)

| Case | u L2 | u Linf | rho (abs.) L2 | rho (abs.) Linf | populations L2 | populations Linf | f - f^eq L2 | f - f^eq Linf | wall shear L2 | wall shear Linf |
|---|---|---|---|---|---|---|---|---|---|---|
| Pois. | 1.2e-04 | 2.7e-04 | 1.2e-06 | 5.3e-06 | 3.2e-04 | 9.8e-04 | 1.3e-02 | 4.0e-02 | 1.7e-03 | 5.6e-03 |
| Couette | 1.5e-04 | 3.0e-04 | 1.2e-06 | 4.8e-06 | 4.0e-04 | 9.7e-04 | 3.0e-02 | 8.5e-02 | 5.9e-03 | 9.4e-03 |
| TG | 1.8e-04 | 3.1e-04 | 1.2e-06 | 5.5e-06 | 4.7e-04 | 1.1e-03 | 7.8e-03 | 1.7e-02 | - | - |
| Cavity | 5.9e-04 | 5.2e-04 | 2.1e-05 | 9.2e-05 | 1.5e-03 | 1.6e-03 | 1.6e-02 | 3.0e-03 | 1.6e-03 | 1.2e-03 |
| Cyl1 | 6.4e-04 | 2.1e-03 | 2.7e-05 | 1.3e-04 | 1.1e-03 | 2.5e-03 | 2.6e-02 | 7.1e-03 | 3.6e-03 | 2.0e-03 |
| Cyl2 | 8.8e-04 | 4.4e-03 | 2.6e-05 | 1.2e-04 | 1.3e-03 | 4.5e-03 | 3.9e-02 | 8.9e-03 | 4.8e-03 | 2.2e-03 |

Where the largest error is: Pois. u at 24000 (15, 18); Pois. fneq at 4000 (9, 10); Pois. tau at 40000 (2, 58); Couette u at 36000 (4, 22); Couette fneq at 22000 (7, 17); Couette tau at 10000 (10, 58); TG u at 100 (67, 35); TG fneq at 700 (60, 54); Cavity u at 37500 (7, 31); Cavity fneq at 32500 (12, 15); Cavity tau at 22500 (78, 29); Cyl1 u at 10000 (118, 43); Cyl1 fneq at 32000 (87, 8); Cyl1 tau at 12000 (23, 1); Cyl2 u at 34000 (195, 15); Cyl2 fneq at 28000 (219, 52); Cyl2 tau at 40000 (141, 43)

### direction block, 14-bit elements, SR

| Case | u L2 | u Linf | rho (abs.) L2 | rho (abs.) Linf | populations L2 | populations Linf | f - f^eq L2 | f - f^eq Linf | wall shear L2 | wall shear Linf |
|---|---|---|---|---|---|---|---|---|---|---|
| Pois. | 9.2e-05 | 3.4e-04 | 9.4e-07 | 3.3e-06 | 1.7e-04 | 4.1e-04 | 3.9e-03 | 1.1e-02 | 1.1e-04 | 3.2e-04 |
| Couette | 9.1e-05 | 2.6e-04 | 6.7e-07 | 2.6e-06 | 1.6e-04 | 3.2e-04 | 7.3e-03 | 2.7e-02 | 1.7e-03 | 3.9e-03 |
| TG | 1.1e-04 | 2.7e-04 | 5.4e-07 | 3.1e-06 | 1.7e-04 | 3.4e-04 | 2.4e-03 | 6.2e-03 | - | - |
| Cavity | 1.2e-04 | 2.0e-04 | 3.6e-06 | 3.0e-05 | 2.0e-04 | 3.8e-04 | 1.6e-03 | 7.1e-04 | 3.1e-04 | 3.3e-04 |
| Cyl1 | 1.9e-02 | 6.2e-02 | 6.0e-05 | 4.0e-04 | 1.9e-02 | 6.1e-02 | 4.5e-02 | 1.9e-02 | 1.5e-02 | 1.5e-02 |
| Cyl2 | 2.2e-01 | 7.8e-01 | 8.5e-04 | 1.5e-02 | 2.2e-01 | 7.7e-01 | 5.4e-01 | 6.6e-01 | 2.6e-01 | 6.2e-01 |

Where the largest error is: Pois. u at 12000 (8, 23); Pois. fneq at 40000 (7, 15); Pois. tau at 8000 (5, 58); Couette u at 36000 (14, 43); Couette fneq at 16000 (4, 38); Couette tau at 8000 (2, 58); TG u at 250 (35, 72); TG fneq at 200 (49, 20); Cavity u at 37500 (45, 78); Cavity fneq at 5000 (77, 78); Cavity tau at 25000 (35, 78); Cyl1 u at 38000 (105, 23); Cyl1 fneq at 38000 (106, 18); Cyl1 tau at 38000 (68, 28); Cyl2 u at 34000 (224, 45); Cyl2 fneq at 38000 (145, 48); Cyl2 tau at 38000 (145, 48)

### FP16 shifted, SR

| Case | u L2 | u Linf | rho (abs.) L2 | rho (abs.) Linf | populations L2 | populations Linf | f - f^eq L2 | f - f^eq Linf | wall shear L2 | wall shear Linf |
|---|---|---|---|---|---|---|---|---|---|---|
| Pois. | 3.4e-04 | 1.0e-03 | 6.6e-06 | 1.7e-05 | 1.0e-03 | 2.1e-03 | 1.6e-02 | 4.9e-02 | 4.1e-04 | 1.1e-03 |
| Couette | 3.8e-04 | 9.3e-04 | 4.1e-06 | 1.4e-05 | 8.4e-04 | 1.6e-03 | 2.9e-02 | 1.0e-01 | 7.2e-03 | 1.6e-02 |
| TG | 3.3e-04 | 9.3e-04 | 1.6e-06 | 9.5e-06 | 5.0e-04 | 1.3e-03 | 7.0e-03 | 2.2e-02 | - | - |
| Cavity | 3.6e-04 | 8.0e-04 | 1.2e-05 | 9.7e-05 | 6.2e-04 | 1.3e-03 | 4.7e-03 | 2.1e-03 | 1.0e-03 | 1.1e-03 |
| Cyl1 | 1.7e-02 | 6.0e-02 | 7.2e-05 | 4.2e-04 | 1.7e-02 | 5.9e-02 | 4.9e-02 | 1.8e-02 | 1.4e-02 | 1.4e-02 |
| Cyl2 | 2.3e-01 | 8.0e-01 | 8.8e-04 | 1.5e-02 | 2.3e-01 | 7.9e-01 | 5.6e-01 | 6.8e-01 | 2.7e-01 | 6.5e-01 |

Where the largest error is: Pois. u at 10000 (10, 43); Pois. fneq at 34000 (0, 46); Pois. tau at 24000 (1, 1); Couette u at 6000 (4, 40); Couette fneq at 10000 (12, 46); Couette tau at 32000 (8, 58); TG u at 350 (26, 55); TG fneq at 300 (122, 37); Cavity u at 45000 (42, 77); Cavity fneq at 25000 (46, 78); Cavity tau at 5000 (57, 78); Cyl1 u at 38000 (106, 25); Cyl1 fneq at 36000 (110, 37); Cyl1 tau at 38000 (68, 28); Cyl2 u at 40000 (196, 29); Cyl2 fneq at 40000 (158, 45); Cyl2 tau at 40000 (158, 45)

### FP64, moments summed in reverse order

| Case | u L2 | u Linf | rho (abs.) L2 | rho (abs.) Linf | populations L2 | populations Linf | f - f^eq L2 | f - f^eq Linf | wall shear L2 | wall shear Linf |
|---|---|---|---|---|---|---|---|---|---|---|
| Pois. | 2.1e-13 | 3.8e-13 | 2.0e-13 | 3.3e-13 | 2.8e-11 | 4.4e-11 | 1.5e-12 | 4.9e-12 | 7.1e-14 | 1.5e-13 |
| Couette | 2.4e-13 | 3.3e-13 | 2.0e-13 | 3.3e-13 | 3.5e-11 | 4.4e-11 | 3.2e-12 | 1.1e-11 | 2.5e-13 | 4.7e-13 |
| TG | 1.6e-14 | 3.0e-14 | 2.1e-16 | 1.1e-15 | 4.0e-14 | 1.0e-13 | 7.5e-13 | 2.1e-12 | - | - |
| Cavity | 8.2e-15 | 1.3e-14 | 1.0e-15 | 3.7e-15 | 3.9e-14 | 3.9e-14 | 1.2e-13 | 3.4e-14 | 8.5e-15 | 7.4e-15 |
| Cyl1 | 9.6e-14 | 2.5e-13 | 1.2e-15 | 5.3e-15 | 9.9e-14 | 2.5e-13 | 4.8e-13 | 1.2e-13 | 9.6e-14 | 6.0e-14 |
| Cyl2 | 5.2e-14 | 3.0e-13 | 1.2e-15 | 5.6e-15 | 5.8e-14 | 2.8e-13 | 6.3e-13 | 1.5e-13 | 1.0e-13 | 1.2e-13 |

Where the largest error is: Pois. u at 40000 (0, 34); Pois. fneq at 14000 (0, 22); Pois. tau at 16000 (0, 1); Couette u at 40000 (0, 58); Couette fneq at 16000 (0, 17); Couette tau at 26000 (0, 58); TG u at 200 (36, 19); TG fneq at 100 (96, 59); Cavity u at 50000 (24, 37); Cavity fneq at 15000 (17, 33); Cavity tau at 50000 (26, 78); Cyl1 u at 16000 (104, 33); Cyl1 fneq at 12000 (232, 21); Cyl1 tau at 34000 (68, 27); Cyl2 u at 32000 (196, 16); Cyl2 fneq at 40000 (82, 35); Cyl2 tau at 40000 (82, 35)

### Ratio to the 1e-3 floor (relative L2 over cells and snapshots)

| Case | Variant | u (worst snapshot) | populations | f - f^eq | wall shear |
|---|---|---|---|---|---|
| Pois. | design | 1.9e-01 | 3.2e-01 | 1.3e+01 | 1.7e+00 |
| Pois. | bfp_dir32_m14_sr | 1.6e-01 | 1.7e-01 | 3.9e+00 | 1.1e-01 |
| Pois. | fp16s_sr | 5.3e-01 | 1.0e+00 | 1.6e+01 | 4.1e-01 |
| Couette | design | 1.9e-01 | 4.0e-01 | 3.0e+01 | 5.9e+00 |
| Couette | bfp_dir32_m14_sr | 1.4e-01 | 1.6e-01 | 7.3e+00 | 1.7e+00 |
| Couette | fp16s_sr | 4.6e-01 | 8.4e-01 | 2.9e+01 | 7.2e+00 |
| TG | design | 2.7e-01 | 4.7e-01 | 7.8e+00 | - |
| TG | bfp_dir32_m14_sr | 1.3e-01 | 1.7e-01 | 2.4e+00 | - |
| TG | fp16s_sr | 3.6e-01 | 5.0e-01 | 7.0e+00 | - |
| Cavity | design | 6.1e-01 | 1.5e+00 | 1.6e+01 | 1.6e+00 |
| Cavity | bfp_dir32_m14_sr | 1.3e-01 | 2.0e-01 | 1.6e+00 | 3.1e-01 |
| Cavity | fp16s_sr | 3.8e-01 | 6.2e-01 | 4.7e+00 | 1.0e+00 |
| Cyl1 | design | 9.9e-01 | 1.1e+00 | 2.6e+01 | 3.6e+00 |
| Cyl1 | bfp_dir32_m14_sr | 2.9e+01 | 1.9e+01 | 4.5e+01 | 1.5e+01 |
| Cyl1 | fp16s_sr | 2.7e+01 | 1.7e+01 | 4.9e+01 | 1.4e+01 |
| Cyl2 | design | 1.5e+00 | 1.3e+00 | 3.9e+01 | 4.8e+00 |
| Cyl2 | bfp_dir32_m14_sr | 3.4e+02 | 2.2e+02 | 5.4e+02 | 2.6e+02 |
| Cyl2 | fp16s_sr | 3.6e+02 | 2.3e+02 | 5.6e+02 | 2.7e+02 |

## Wakes

Probe u_y (period with a 20 % hysteresis, amplitude, second half of the run) and forces on each cylinder (time series every 10 steps; mean drag and lift amplitude and lift period over the second half).

| Case | Variant | probe period | probe amp. | drag L2 (series) | lift L2 (series) | lift Linf (series) | mean drag | lift amp. | lift period |
|---|---|---|---|---|---|---|---|---|---|
| Cyl1 cyl 1 | design | 3.4e-06 | 3.3e-04 | 2.3e-03 | 4.3e-03 | 8.9e-03 | 5.2e-05 | 3.0e-04 | 8.2e-06 |
| Cyl1 cyl 1 | bfp_dir32_m14_sr | 3.2e-04 | 9.6e-04 | 5.3e-03 | 5.1e-02 | 7.3e-02 | 7.4e-04 | 3.2e-03 | 3.2e-04 |
| Cyl1 cyl 1 | fp16s_sr | 3.0e-04 | 1.1e-03 | 6.3e-03 | 4.7e-02 | 7.2e-02 | 6.5e-04 | 4.2e-03 | 2.5e-04 |
| Cyl1 cyl 1 | fp64rev | 0 | 3.5e-15 | 1.1e-13 | 3.2e-13 | 6.4e-13 | 1.4e-16 | 4.5e-14 | 1.7e-16 |
| Cyl2 cyl 1 | design | 1.3e-05 | 8.0e-04 | 2.4e-03 | 5.4e-03 | 1.4e-02 | 2.1e-05 | 5.9e-03 | 1.4e-06 |
| Cyl2 cyl 2 | design | 1.3e-05 | 8.0e-04 | 2.8e-03 | 3.2e-03 | 1.0e-02 | 1.2e-05 | 3.9e-03 | 6.9e-06 |
| Cyl2 cyl 1 | bfp_dir32_m14_sr | 1.1e-03 | 1.1e-03 | 5.7e-02 | 8.7e-01 | 1.0e+00 | 2.9e-03 | 5.0e-03 | 1.1e-03 |
| Cyl2 cyl 2 | bfp_dir32_m14_sr | 1.1e-03 | 1.1e-03 | 3.5e-01 | 8.8e-01 | 1.3e+00 | 1.2e-03 | 3.9e-03 | 1.1e-03 |
| Cyl2 cyl 1 | fp16s_sr | 1.1e-03 | 2.9e-03 | 5.8e-02 | 9.1e-01 | 1.1e+00 | 3.1e-03 | 1.5e-02 | 1.1e-03 |
| Cyl2 cyl 2 | fp16s_sr | 1.1e-03 | 2.9e-03 | 3.6e-01 | 9.2e-01 | 1.4e+00 | 1.1e-03 | 9.6e-03 | 1.2e-03 |
| Cyl2 cyl 1 | fp64rev | 0 | 1.8e-14 | 1.2e-13 | 3.0e-13 | 8.0e-13 | 7.9e-16 | 5.7e-14 | 5.8e-16 |
| Cyl2 cyl 2 | fp64rev | 0 | 1.8e-14 | 1.3e-13 | 1.6e-13 | 4.8e-13 | 3.2e-15 | 1.2e-13 | 1.4e-15 |

## One step against accumulated

At each snapshot: one step of the scheme and one FP64 step from the same (test) state, against each other, and the accumulated error of the test state against FP64. Relative L2, mean over the snapshots; ratio = accumulated / one step.

| Case | Variant | u one step | u accum. | pop one step | pop accum. | ratio | fneq one step | fneq accum. | ratio |
|---|---|---|---|---|---|---|---|---|---|
| Pois. | design | 1.4e-05 | 1.2e-04 | 2.4e-04 | 3.2e-04 | 1.3 | 1.1e-02 | 1.4e-02 | 1.3 |
| Pois. | bfp_dir32_m14_sr | 3.4e-05 | 9.0e-05 | 6.5e-05 | 1.6e-04 | 2.5 | 3.0e-03 | 3.9e-03 | 1.3 |
| Pois. | fp16s_sr | 1.4e-04 | 3.3e-04 | 2.6e-04 | 9.4e-04 | 3.6 | 1.2e-02 | 1.6e-02 | 1.3 |
| Pois. | fp64rev | 1.8e-15 | 1.9e-13 | 1.4e-14 | 2.4e-11 | 1759.5 | 7.2e-13 | 1.5e-12 | 2.2 |
| Couette | design | 2.4e-06 | 1.5e-04 | 3.0e-04 | 4.0e-04 | 1.3 | 2.4e-02 | 3.0e-02 | 1.3 |
| Couette | bfp_dir32_m14_sr | 3.6e-05 | 8.9e-05 | 6.8e-05 | 1.5e-04 | 2.2 | 5.6e-03 | 7.3e-03 | 1.3 |
| Couette | fp16s_sr | 1.4e-04 | 3.8e-04 | 2.7e-04 | 8.0e-04 | 3.0 | 2.2e-02 | 2.9e-02 | 1.3 |
| Couette | fp64rev | 2.3e-15 | 2.3e-13 | 1.7e-14 | 3.0e-11 | 1784.7 | 1.5e-12 | 3.2e-12 | 2.1 |
| TG | design | 6.1e-15 | 1.9e-04 | 3.9e-04 | 5.1e-04 | 1.3 | 6.7e-03 | 8.4e-03 | 1.3 |
| TG | bfp_dir32_m14_sr | 5.3e-05 | 1.1e-04 | 1.0e-04 | 1.7e-04 | 1.7 | 1.8e-03 | 2.4e-03 | 1.3 |
| TG | fp16s_sr | 1.5e-04 | 3.3e-04 | 2.9e-04 | 5.0e-04 | 1.7 | 5.3e-03 | 6.9e-03 | 1.3 |
| TG | fp64rev | 2.8e-15 | 1.7e-14 | 2.8e-14 | 4.4e-14 | 1.5 | 6.3e-13 | 8.1e-13 | 1.3 |
| Cavity | design | 7.2e-06 | 5.9e-04 | 1.1e-03 | 1.5e-03 | 1.4 | 1.2e-02 | 1.6e-02 | 1.4 |
| Cavity | bfp_dir32_m14_sr | 5.2e-05 | 1.2e-04 | 1.0e-04 | 2.0e-04 | 2.0 | 1.1e-03 | 1.6e-03 | 1.4 |
| Cavity | fp16s_sr | 1.5e-04 | 3.6e-04 | 2.9e-04 | 6.1e-04 | 2.1 | 3.2e-03 | 4.7e-03 | 1.4 |
| Cavity | fp64rev | 8.8e-16 | 7.3e-15 | 6.8e-15 | 3.7e-14 | 5.5 | 8.3e-14 | 1.2e-13 | 1.5 |
| Cyl1 | design | 1.2e-05 | 6.2e-04 | 2.9e-04 | 1.1e-03 | 3.9 | 8.0e-03 | 2.7e-02 | 3.3 |
| Cyl1 | bfp_dir32_m14_sr | 4.8e-05 | 1.7e-02 | 9.1e-05 | 1.7e-02 | 186.1 | 2.7e-03 | 4.0e-02 | 15.0 |
| Cyl1 | fp16s_sr | 1.6e-04 | 1.5e-02 | 2.9e-04 | 1.5e-02 | 52.4 | 8.7e-03 | 4.7e-02 | 5.5 |
| Cyl1 | fp64rev | 7.5e-16 | 9.2e-14 | 5.1e-15 | 9.6e-14 | 18.8 | 1.5e-13 | 4.8e-13 | 3.3 |
| Cyl2 | design | 1.8e-05 | 8.4e-04 | 3.0e-04 | 1.3e-03 | 4.2 | 1.2e-02 | 3.9e-02 | 3.2 |
| Cyl2 | bfp_dir32_m14_sr | 4.6e-05 | 1.9e-01 | 8.6e-05 | 2.0e-01 | 2259.1 | 3.7e-03 | 4.9e-01 | 131.4 |
| Cyl2 | fp16s_sr | 1.6e-04 | 2.0e-01 | 3.0e-04 | 2.0e-01 | 680.5 | 1.3e-02 | 5.0e-01 | 39.9 |
| Cyl2 | fp64rev | 7.8e-16 | 4.9e-14 | 5.3e-15 | 5.6e-14 | 10.5 | 2.2e-13 | 6.3e-13 | 2.8 |

## Error maps

- cavity at 50000, du: colour range 1e-7 to 1e-3 (relative to max |u|)
- cavity at 50000, dfneq: colour range 1e-8 to 1e-4
- cyl1 at 20000, du: colour range 1e-5 to 1e-1 (relative to max |u|)
- cyl1 at 20000, dfneq: colour range 1e-7 to 1e-3

## FP64 against analytic and benchmark solutions

- poiseuille: relative L2 of u_x against the analytic profile at step 40000: 1.4e-04
- couette: relative L2 of u_x against the analytic profile at step 40000: 2.5e-09
- Taylor-Green: relative L2 of u against the decaying analytic field at step 1000: 4.2e-04
- Cavity: largest deviation of u/U_lid on the vertical centre line from Ghia et al. (Re 100), 17 points, at step 50000: 0.005
- cyl1: u_mean 0.0407, Re_D 102, period 1333 steps, St = 0.314, blockage D/H = 0.29
- cyl2: u_mean 0.0381, Re_D 95, period 1858 steps, St = 0.268, blockage D/H = 0.24

