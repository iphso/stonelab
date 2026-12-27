# Cold-plate validation baseline

Re-run every rung with `bash baseline.sh` (about 1.5 h on one GPU, run sequentially). Logs are in `baseline/<date>/`.
"Previous" means the value recorded in that rung's README, or from the last run before the GPU-SST
g-form and Spalding wall-function changes. Wall times are noisy because the GPU is shared.

## 2026-12-26: laminar time averages accumulate over the couplings

An unsteady laminar plate used to draw a fresh 300-step mean every coupling, starting from the previous
mean. Two such means differ by 4-6 K at single points, so the coupling test (0.01 K) was never met: every
run went to the 12-coupling cap and reported its last window as if it were all of them. Now the flow steps
on from its instantaneous state, the mean accumulates, and the run stops on the rms temperature change
(`ChtOptions.unsteadyAverage`). Demo plates (`plate_demo/run_plate.ts`), old and new run at the same time on
a busy machine; the reference is the new method run to 3900 steps:

| Case | Old | New | Reference |
|---|---|---|---|
| U 0.3 L/min: R (mK/W) / spread / time | 138.8 / 15.9% / 377 s | 139.1 / 18.7% / 121 s | 139.2 / 19.7% |
| Z 0.3 L/min | 144.0 / 93.2% / 395 s | 143.4 / 88.8% / 179 s | 143.5 / 90.2% |
| U 1 L/min | 86.8 / - / 779 s | 87.0 / 31.9% / 376 s | not run |

- Z at 0.3 L/min is unsteady (fluctuation 0.2-0.5 of max |u| over 3900 steps). The steady state recorded
  below came from restarting each coupling from the mean, which damps the unsteadiness.
- I at 0.3 L/min is steady and does not use this path (R 143.5).
- URANS means stop on the same rms test (they already accumulated, but were judged by the largest change at
  any point). SST U plate, 0.3 L/min: R 140.4, as on 2026-12-12.

## 2026-12-12: linear upwind is the momentum default (full rerun, `baseline/2026-12-12/`)

Run from 6216737 (the default switch). The steps from `boutin_0.18` on picked up 0af0a60, the GPU
divergence backoff, and the `plate_sst_U1` and later steps also picked up 77747f0 and c43d292. None of
these changes affects a converging run. `qm2002` in `index.txt` (exit 137) is the run on 6216737 that I
killed: Re 1454 diverged from rest and fell back to time-averaging for 50 min. The rerun on 0af0a60 is
`qm2002_0af0a60.log`. `plate_sst_U0.3_avg.log` is the rerun on 8111559 (URANS mean by default).

- **Unchanged within 0.5%:**
  - BFS Gartling, finest grid: 6.011 / 4.776 / 10.400 vs 6.014 / 4.779 / 10.398.
  - Qu 2006: Δp −0.1 / −0.6%.
  - Qu & Mudawar, all six cases: within 0.02 °C.
  - SST channels (bit-identical).
  - Driver BFS reattachment: 6.262.
  - Heated channels: van Leer vs linear upwind within 0.2%. The gap to the README table is the 12-07 thermal-default change.
  - Pipe: cut-cell fRe −3.65 / −0.67 / −0.17%.
  - SST demo plate at 1 L/min: R 77.8 vs 77.9 mK/W.
- **Better:**
  - Boutin laminar, channel 1 vs the authors' CFD: −0.103 (was −0.152).
  - Boutin turbulent, RMS vs PIV: 0.251 / 0.252 at scales 1 / 1.5 (was 0.268 / 0.261).
- **Demo plates (laminar, no reference data):** the header jets no longer settle.
  - Port D_h is 4 mm, so port Re is about 1200 at 0.3 L/min and 4100 at 1 L/min. Plane jets at that Re are unstable; van Leer's limiter had been damping them.
  - At 1 L/min all three plates are now time-averaged, with fluctuation 0.12-0.24 of max |u|. R is 1.4-2.6% lower (Z 94.7, U 86.8, I 94.6 mK/W).
  - At 0.3 L/min: Z reaches its steady state by time-stepping (R 144.0); U is unsteady (R 138.8); I is steady (R 143.5).
  - Imported U plate: R 138.5 vs 139.0. Channel flow spread 44.9% vs 37.7%.
  - Cost: 2-7x the wall time of the steady solve.
- **Laminar cylinder, Re 40, apertures:** Cd 1.521 / 1.524 at D/h 16 / 32 (was 1.528 / 1.526; Dennis & Chang 1.522). Pins (Stokes) and pipe unchanged.
- **Regression, open: rung 17 Ames pin fins (Re_D 10 000, apertures).**
  - Under linear upwind the time-stepped SST no longer settles. The flow sheds (fluctuation 0.9 of max |u|), and the URANS mean gives f 0.066 (−30%), Nu_av 30.3. Van Leer settled steadily at f 0.094 (−1%), Nu 31.4.
  - At D/h 24: 0.074 (−22%), fluctuation 0.35, so it moves towards the data with the grid.
  - Stair-stepped pins under linear upwind: URANS f 0.0894, next to Code_Saturne's URANS SST (0.0883). Van Leer steady there gives 0.132 (stair blockage).
  - The unsteadiness is time-resolved: a 4x smaller step cuts the per-step change 3.5x. It is not a time-step instability.
  - Tried without effect:
    - a central or upwind face value wherever a partial aperture enters the linear-upwind stencil;
    - the k wall function;
    - CV fluid-volume inertia instead of the face aperture.
  - Open: why smooth (aperture) pins shed so much harder than stair-stepped ones under the same scheme.
  - `SCHEME=vanleer run_pinfin.ts` reproduces the recorded numbers.
  - **Diagnosed (2026-12-12, later): grid resolution on smooth pins, shared with OpenFOAM; not a cut-cell bug.**
    - Grid trend under linear upwind: f 0.066 / 0.074 / **0.084** at D/h 16 / 24 / 32. Fluctuation 0.92 / 0.35 / 0.26. At D/h 32 that is −11% vs the experiment and −5% vs Code_Saturne URANS SST (0.0883). Per row: 0.176 0.108 0.085 0.088 0.078 0.078 0.079 0.114. Log: `pinfin_ames/run_2026-12-12_lu_ap_s2.log`.
    - The same signature as OpenFOAM: on snapped (smooth) pins with `linearUpwind` it gave 0.048 / 0.055 at D/h 16 / 32 (rows 3-7 lowest), and 0.0996 only at D/h 64.
    - So the low f is under-resolved separation on smooth curved walls with a low-dissipation scheme. The earlier van Leer 0.094 at D/h 16 was right partly because the limiter's dissipation steadied the wakes.
    - The differences between grids grow (0.008, then 0.010), so these grids are not yet in the asymptotic range. D/h 48 (7.4M cells) was not run.
    - Ruled out:
      - The half-pitch symmetry domain: one full pitch with periodic sides (`PER=1`) gives 0.0651 vs 0.0662 at D/h 16 (`run_2026-12-12_lu_ap_per_s1.log`).
      - Cut-cell walls in unsteady separated flow. On the laminar cylinder at Re 100 (`geometry_import/run_cylinder_shed.ts`), apertures give Cd 1.380 / 1.350 and St 0.167 / 0.167 at D/h 16 / 32. Stair-stepped walls give 1.373 / 1.353 and St 0.164 / 0.166. References: Cd 1.33-1.35, St 0.164-0.165 unconfined; the 1/30 blockage adds ~2-3% to Cd. The momentum balance's dM/dt is below 2e-7 q. Log: `geometry_import/run_2026-12-12_shed_re100.log`.
    - Status: no solver fix. What remains is a resolution requirement on turbulent smooth curved walls, roughly D/h ≥ 32 for drag. A candidate for a grid-adequacy warning in the app.
- **Fixed along the way:**
  - Steady GPU and CPU SIMPLEC back off on divergence: they restore the start and relax momentum ×0.7. Qu & Mudawar Re 1454 had diverged from rest at alphaU 0.8; now 13 s. Test: `gpu/backoff.test.ts`.
  - `solveChtGpu` now passes `flow.scheme` to the GPU solver.
  - Time-stepped SST averages by default (`sstAverage` 100). The 0.3 L/min SST plate had kept a snapshot (R 143.0); the URANS mean gives R 140.4.

## 2026-12-07 notes (not a full rerun)

- **Rung 21, 90° square bend, laminar Re 790** (new; `bend90/README.md`, NASA CR-3367):
  - The bend's curved walls are cut cells. Converged RMS of U/V_b over 400 LDV points is 0.070, with K = 1.053.
  - Body-fitted OpenFOAM gives 0.067 and K = 1.053. The two codes agree on the converged answer.
  - Coarse grids: at 20 cells across D, K is +17% (OpenFOAM +4%); at 40 cells it is +2.7%.
  - Speed: 1.6x faster on one GPU than OpenFOAM on 8 cores, although 73% of the cells are solid.
  - GPU buffers above the device limit now throw (`checkedStorageBuffer`). Before, the run silently "converged" on its initial field.
  - **Turbulent Re 40 000:** at 40 cells across D, OpenFOAM SST gets velocity RMS 0.073, Cp RMS 0.030 and K 0.22.
    - First run: ours 0.135, 0.164 and 0.37.
    - Now 0.102, 0.082 and 0.274. At 20 cells, 0.090, 0.081 and 0.269 (OpenFOAM 0.161, 0.073, 0.260).
    - Cause 1, the van Leer momentum limiter dissipating through the turn. Fix: new `scheme: "linearUpwind"`, central beside closed faces; free-vortex test `vortex_power.test.ts`.
    - Cause 2, Spalding's law in cut cells (+10-25% friction in a channel with cut walls). Fix: the k-based wall function.
    - Both are the bend's turbulent defaults (opt-in elsewhere until a baseline rerun). The remaining gap: K 0.27 against 0.22 at 40 cells (`bend90/README.md`).
  - New `FlowSolver.potentialInit` (potential-flow start): the turbulent bend diverged from rest.

- **Rung 20, round impinging jet** (new; `impinging_jet/README.md`, ERCOFTAC case 025, Re 23 000):
  - RMS error in Nu(r/D) is 14.3% at H/D 2 and 21.9% at H/D 6. OpenFOAM SST on a converged wedge gives 16.1% and 28.9%.
  - Both codes show SST's stagnation over-prediction. This solver is closer to the data through r/D 2.
  - New total-pressure openings (`totalPressure`, CPU and GPU), and `SstOptions.ambientK`.
  - **Thermal defaults changed:**
    - `thermalWallFunction: "auto"` and `prt: "kays"`. The Kader cap had put the resolved wall jet's Nu 16% low.
    - Heated channel: within 7% of Gnielinski as before (`sst_channel/README.md`). Rung 17 Nu_av unchanged.
    - SST demo plate R: 76.2 -> 77.9 mK/W at 1 L/min, 140.0 -> 140.7 at 0.3 L/min.
- **Rung 19, square duct vs DNS** (new; `square_duct/README.md`, Pirozzoli et al. 2018):
  - Linear SST Cf at Re*_tau 519 converges slowly with the grid: −10.0%, −6.9% and −4.9% on 32², 64² and 128². Richardson extrapolation gives −1.7%.
  - OpenFOAM kOmegaSST on the same duct gives −12.1%, −6.4% and −3.8%, with the same extrapolated value.
  - **SST + QCR2000** (new `SstOptions.qcr`, CPU and GPU) produces the corner secondary flow:
    - Diagonal velocity 0.0097 U_b vs the DNS's 0.0117.
    - The RMS error of the bisector profile is halved.
    - Cf −2.9% at 128².
  - Stock OpenFOAM has no SST-QCR. Its non-linear k-ε and Reynolds-stress models on wall-function grids get the secondary flow 2-6x too weak or 3-4x too strong.
- **Periodic boundaries** (`FlowProblem.periodic`, OpenFOAM's cyclic) and streamwise-periodic driving (`drive`, a
  mass-flow-held body force), CPU and GPU, through flow, pressure (AMG / GPU MG wrap links), energy (Patankar-Liu-Sparrow
  rise per period), conduction and SST. New rung 18 (`periodic_array/`): Stokes drag of a square cylinder array on one
  periodic cell, cut cells, c 0.05-0.5: within ~1% of body-fitted OpenFOAM at n 128 (extrapolated ~0.5%); the dilute
  Sangani-Acrivos series fails above c 0.1. SST channel (rung `sst_channel/run_periodic.ts`): one periodic cell gives Cf
  5.409e-3 vs the developed reference 5.408e-3 in 56 s GPU / 94 s CPU (the developing run: 607 s).
- **Porous zones** (`FlowProblem.porous`, Darcy-Forchheimer, OpenFOAM's explicitPorositySource): exact plug flow, Brinkman
  channel within 0.05%; GPU = CPU.
- **BDF2** time stepping on the GPU SIMPLEC (`timeScheme: "bdf2"`): Taylor-Green 45x lower time error than implicit Euler.
- **Transient energy** (`solveEnergy({ transient })`, `Material.rhoCp`): power pulses on a frozen flow; slab under a flux
  exact to 0.04% (BDF2), stored heat = input to 1e-9.
- **Rung 17 at Re 30 000**: resolved OpenFOAM (D/h 64 at the pins) gives f 0.0849 vs this solver's 0.0890 (+4.8%); the
  20% excess over the reference SST is shared with OpenFOAM, closed as a model gap.

## 2026-12-06 notes (not a full rerun)

- **Cut-cell apertures** (FAVOR; `geometry.ts cutCellApertures`, opt-in `cutCells: "apertures"`): the pin-fin f gap
  was stair-step blockage (OpenFOAM on castellated pins = this solver's stairs). Rung 17 now f 0.0952 at Re 10 000
  (exp 0.095), grid-converged; OpenFOAM refined to D/h 64 at the pins gives 0.0996 (its D/h 32 gave 0.055).
  Re 3 000 f 0.1117 (exp 0.111). Re 30 000 f 0.090 vs ref. SST 0.074: open. Cylinder Re 40 Cd 1.526 at D/h 8-32;
  pipe fRe within 0.9%, Nu_T 0.4% at D/h 32.
- **Rung 16 vs OpenFOAM on TMR's grid**: reattachment 6.42 vs this solver's 6.40; CFL3D 6.54 on the same grid is
  the SST variant (vorticity vs strain in the nu_t limiter).

- **OpenFOAM cross-checks** (official v2412 container; case generators in each rung's `openfoam/`):
  - Boutin rung 14 (laminar): OpenFOAM and this solver agree to <= 0.01 in channels 3-15, 0.06-0.11 in the jet channels.
  - Boutin rung 15 (SST): OpenFOAM's SST reproduces this solver's split (<= 0.07 in the starved channels 5-8, both
    0.24-0.41 against PIV 0.04-0.14), on two grids and with a developed inflow. Rung 15 closed as a shared RANS-vs-PIV
    gap, not a solver error.
- **Rung 17, pin-fin array** (new; `pinfin_ames/README.md`, ERCOFTAC UFR 4-18, Ames et al.): endwall Nu_av 33.7-35.2
  (Re_D 10 000) and 73.1 (30 000) matches the reference Code_Saturne SST (33.1, 72; both ~35% under the experiment, the
  known linear-EVM failure). Array f is 28-80% high, still falling with the grid and nearly Re-independent: separation on
  the pins under wall functions (OpenFOAM body-fitted SST with wall functions is 42% low). Open.
- **Laminar cylinder** (`run_cylinder.ts`, new): Cd 1.528 at Re 40 with cut cells (D/h 16 and 32) against Dennis & Chang
  1.522; pressure drag on cut-cell curved walls is right.
- **Public data survey**: `DATA_SOURCES.md` (impinging jet, square-duct DNS, bends, ribbed channels).
- **Rung 16, turbulent backward-facing step** (new; `bfs_driver/README.md`, NASA TMR 2DBFS, Driver & Seegmiller, Re_H 36 000):
  reattachment 6.262 / 6.324 / 6.351 on scales 1 / 1.5 / 2, Richardson 6.40 (GCI 1.0%) against the measured 6.26 +- 0.10
  and NASA CFL3D's SST 6.54. Velocity profiles within 0.015 Uref of CFL3D; Cp RMS 0.023 against the taps.
- **SST k-omega relaxation** goes from 0.7 to 0.95 after the start-up transient (time-stepped SST in `cht.ts`): the step
  settles in 1600 updates instead of > 3000.
- **URANS running mean** (`cht.ts`, sstAverage): SST U plate at 1 L/min in 4 couplings and 223 s instead of 12 (cap) and 966 s;
  R 76.2 mK/W, dp 1.59 kPa, spread 20.4% (same as before to the printed digits, except spread 20.8 -> 20.4%).
- **Kato-Launder production** (option): Boutin rung 15 unchanged (RMS 0.266 vs 0.268); the stagnation-point anomaly is ruled out there.

## 2026-12-05 notes (not a full rerun)

- **Pin array** (`run_pins.ts`, new baseline step): cut cells match Sangani & Acrivos within 0.3% at c ≤ 0.1 from about 16 cells per pin diameter. Table in `geometry_import/README.md`.
- **Pressure solve: aggregation AMG** (`stencil/amg.ts`) replaces geometric MG-PCG in `flow.project` and the CPU SIMPLEC.
  - The f64 projection now takes 19–32 iterations and 0.2–0.3 s per coupling, down from 150–230 iterations and 2–3 s.
  - Laminar demo plates at 0.3 L/min:

    | Plate | Before | After |
    |---|---|---|
    | Z | 26.1 s | 19.3 s |
    | U | 33.3 s | 24.6 s |
    | I | 22.1 s | 14.2 s |

  - R, dp, heater temperatures and outlet temperatures are unchanged to every printed digit.
  - Energy closure on U is −4.3e-10, against 2.2e-12 before. Mass after projection is 5e-13 of the inflow; the difference comes from where the final energy solve stops inside its tolerance.
- **Browser app** (`apps/coldplate`): the default U plate reproduces the numbers above in the browser.
- **SST heat transfer** (new baseline step `run_heated.ts`; details and tables in `sst_channel/README.md`):
  - Turbulent wall heat transfer was 2.9x too high for water on wall-function grids (Nu_Dh 729 against Gnielinski 255 at a first-cell y+ of 23).
  - The cause: the cell-centre k + rho cp nu_t / Pr_t was applied across the conductive sublayer.
  - It is now Kader's thermal law of the wall, capped at the model's own conductivity, and Nu is within 6% (resolved grids) or 11% (first cell at y+ 13-190) of Gnielinski for Re_Dh 10^4-2·10^5.
  - Demo-plate effect:

    | Case | Before | Now | Notes |
    |---|---|---|---|
    | SST U plate, 1 L/min, R | 70.4 mK/W | 76.2 mK/W | Laminar answer at this flow is 89.1. dp (1.60 kPa) and flow spread (20.8%) unchanged. Still hits the 12-coupling cap; 966 s. |
    | SST U plate, 0.3 L/min, R | | 140.0 mK/W | Laminar answer 139.5. dp 0.21 kPa. |

  - SST now starts from the inflow nu_t instead of 0. That removes the chance NaN divergences on coarse grids at high Re; converged answers are unchanged.
  - Boutin rung 15, scale 1: RMS 0.266, against 0.268 before; still open.

## 2026-12-04, commit a7fdcbd + geometry import (multigrid `sp`, pcg guard, laminar time-stepping fallback)

Every step exited 0. `tsc` is clean. CPU tests (27) passed in 60 s, GPU tests (10) in 246 s.

**Unchanged to every printed digit** from 2026-12-03: BFS (all three grids), Qu 2006 (both Re), Qu & Mudawar 2002 (all six cases),
Boutin laminar and turbulent (both scales), the SST channel (all four grids), and the Z and I demo plates.
So the multigrid and CG changes do not move converged answers; they only change what happens where the solve used to fail.

Changes, all on the demonstration plate:

| Case | 2026-12-03 R / dp / spread | 2026-12-04 R / dp / spread | Why |
|---|---|---|---|
| U laminar 0.3 | 139.5 / 0.10 / 15.7% | 139.5 / **0.21** / 15.7% | dp metric averaged in the outlet (fixed) |
| U laminar 1 | 88.4 / 0.70 / 14.1% | **89.1 / 1.39 / 22.2%** | dp metric; and the old run never converged |
| U SST 0.3 | 139.7 / 0.11 / 20.5% | 139.7 / **0.21** / 20.5% | dp metric |
| U SST + avg 1 | 70.4 / 0.80 / 20.8% | 70.4 / **1.60** / 20.7% | dp metric; still hits the 12-coupling cap |
| I laminar 1 | 95.9 / 0.79 / 40.3% | same | now settles by time-stepping (900 steps) instead of 4 non-converged couplings |

The 2026-12-03 laminar U plate at 1 L/min stalled in all 12 couplings (steady SIMPLEC "conv false", temperature still moving 3–5 K per coupling); its 88.4 mK/W and 14.1% spread were a snapshot of a stalled iteration.
With the fallback it time-steps to a steady state (fluctuation 2.4e-4 of max |u|) in 7 couplings and 206 s.

All demo-plate flow splits are **under-resolved on the hand-built grid** (see `geometry_import/README.md`, grid study): at 0.3 L/min the U-plate spread goes 18 → 20 → 24% from scale 1 to 2, and a uniform imported grid converges at about 35%.

### Geometry import (new)

| Case | Result | Time |
|---|---|---|
| U plate from STL, 0.3 L/min, 0.5 mm cells, 20 mm stubs | R 139.0 mK/W, dp 0.19 kPa, spread 37.7%; steady state reached by time-stepping (2400 steps, fluctuation 7.6e-4); outlet flow 1.000000, closure −1.7e-12 | 168 s |
| Stepped round pipe, Re 100, D/h 8 / 16 / 32 | dp/dx −8.6% / −5.8% / −1.0% against Hagen–Poiseuille | 15 s |

Since 2026-12-05 the pipe step is `run_pipe.ts` (cut cells against stair steps, fRe and Nu_T; table in `geometry_import/README.md`). Cut cells give fRe −3.6 / −0.7 / −0.2% at D/h 8 / 16 / 32.

## 2026-12-03, commit d1493aa

Every step exited 0. `tsc` is clean. The CPU tests (`test/stencil`, `test/coldplate`) passed in 48 s and the GPU tests in 94 s.

### Rung 8: backward-facing step, Re 800 (Gartling 1990)

Reference: lower reattachment 6.10, upper separation 4.85, upper reattachment 10.48 (x/h).

| Grid | Lower reattach | Upper sep | Upper reattach | Time |
|---|---|---|---|---|
| 120x20 | 5.345 | 4.164 | 9.740 | 6 s |
| 240x40 | 5.829 | 4.608 | 10.286 | 32 s |
| 480x80 | 6.014 | 4.779 | 10.398 | 305 s |

These match the README exactly.

### Rung 12: Qu et al. 2006 adiabatic microchannel, scale 1

| Re | dp (bar) | Measured | Outer iterations |
|---|---|---|---|
| 196 | 0.1726 | 0.186 | 452 (converged) |
| 1021 | 0.9693 | 0.964 | 257 (converged) |

These match the README exactly.

### Rung 13: Qu & Mudawar 2002 heated heat sink, scale 1, slot 2 mm

E = simulated − measured at the four thermocouples (°C); the percentage is of the rise above the 15 °C inlet. Energy closure is about 1e-11 in every case; each case has 71 440 cells and takes 6–10 s.

| q (W/cm²) | Re | E (°C) | % of rise | dp_ch (bar) |
|---|---|---|---|---|
| 100 | 226 | −1.0 +0.2 −1.0 −0.9 | | 0.0541 |
| 100 | 890 | +2.2 +3.5 +3.3 +2.8 | +7…12 | 0.3298 |
| 100 | 1454 | +3.1 +4.6 +4.6 +4.4 | +14…20 | 0.6182 |
| 200 | 442 | +4.4 +5.7 +4.6 +5.3 | | 0.0982 |
| 200 | 864 | +6.6 +8.0 +6.3 +7.1 | | 0.2524 |
| 200 | 1220 | +6.2 +7.4 +7.3 +8.0 | | 0.4061 |

These are about 0.5–1 °C above the README's two-grid Richardson values, as expected at scale 1. The rung is **still open at Re ≥ 864**.

### Rung 14: Boutin 2016 laminar manifold, 0.18 L/min, 6 mm pitch, scale 2

Channel-flow RMS error is 0.095 (1.73 M cells, 145 s). This matches the README.

### Rung 15: Boutin 2016 turbulent manifold, 1.8 L/min, SST with URANS averaging

| Scale | RMS | ch1 | Time |
|---|---|---|---|
| 1 | 0.268 | 3.255 | 142 s |
| 1.5 | 0.261 | | 265 s |

For comparison, the authors' own k-ε RMS is 0.167. The values are unchanged from before, and the rung is **still open**.

### SST plane channel, Re 20 000: Cf from dp/dx against Dean

| Cells across h | Wall treatment | E | Time |
|---|---|---|---|
| 60 (β 1.08) | resolved | +0.2% | 254 s |
| 12 | wall function | +6.2% | 198 s |
| 6 | wall function | −2.6% | 179 s |
| 4 | wall function | −6.4% | 153 s |

The per-x/h "Cf" lines in these logs used laminar μ at the wall cell, so they read low on wall-function grids (−23% at ny 12). `run_channel.ts` now uses `muWall`. The dp/dx numbers above are not affected.

### Demonstration plate (no reference data)

Geometry: 10 copper channels, each 1×3×50 mm, 6 mm headers, 200 W heater. R is heater max minus inlet, divided by power. Spread is the channel-flow (max − min) / mean.

| Ports | Model | Q (L/min) | R (mK/W) | dp (kPa) | Spread | Previous R / dp |
|---|---|---|---|---|---|---|
| Z | laminar | 0.3 | 144.3 | 0.22 | 89.8% | 144.7 / 0.23 |
| U | laminar | 0.3 | 139.5 | 0.10 | 15.7% | same |
| I | laminar | 0.3 | 143.7 | 0.13 | 24.7% | 144.3 / 0.15 |
| Z | laminar | 1 | 96.0 | 1.56 | 128.3% | |
| U | laminar | 1 | 88.4 | 0.70 | 14.1% | |
| I | laminar | 1 | 95.9 | 0.79 | 40.3% | |
| U | SST | 0.3 | 139.7 | 0.11 | 20.5% | 140.2 (pre g-form/Spalding) |
| U | SST + avg 300 | 1 | 70.4 | 0.80 | 20.8% | 74.2 / 0.77 (CPU SST, 3674 s) |

The SST U plate at 1 L/min stopped at the 12-coupling cap (2220 s). Its last temperature changes were still about 0.3 K, because the URANS-averaged flow keeps moving between couplings.
Treat its R as ±1–2 mK/W, not as a converged number. The −5% shift from the CPU-SST value comes from the g-form/Spalding changes together with that noise.
Making this case converge to a steady answer is open work.
