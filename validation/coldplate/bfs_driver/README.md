# Rung 16: turbulent backward-facing step (Driver & Seegmiller 1985, NASA TMR 2DBFS)

The first turbulent rung with a complete public geometry, measured data with stated uncertainty, and
a reference RANS solution from another code on the same case. Source: the NASA Turbulence Modeling
Resource (TMR) validation case "2DBFS" (mirror at tmbwg.github.io/turbmodels/backstep_val.html; the
turbmodels.larc.nasa.gov host currently serves a certificate for another name). Files here, as
downloaded 2026-12-06:

- `cf.exp.dat`, `cp.expnew.dat`, `profiles.exp.dat`: Driver & Seegmiller (AIAA J. 23(2), 1985),
  lower-wall skin friction with per-point uncertainty, wall pressure (shifted to 0 at x/H 40),
  u profiles at x/H -4, 1, 4, 6, 10. Measured reattachment: x/H = 6.26 +- 0.10.
- `backstep_cfl3d_*_sst.dat`: NASA CFL3D with SST (TMR's "SSTm": Menter 1994, nu_t limiter on the
  vorticity, P = mu_t S^2), second-finest TMR grid. TMR quotes reattachment near 6.50; the Cf file
  crosses zero at 6.54.

Case: Re_H = 36 000 (Uref at the channel centre at x/H -4), upstream channel 8 H tall from x/H -130
(TMR's inflow length, chosen so the lower-wall boundary layer reaches ~1.5 H at the step), step at
x = 0, downstream channel 9 H to x/H 50, both walls no-slip. TMR runs compressible codes at M 0.128;
this is incompressible.

Model: `run_bfs_turb.ts`, 2-D (one cell, symmetry in z), GPU SIMPLEC time-stepped (dt 0.05 H/U, 5
steps per SST update) + GPU SST (OpenFOAM's kOmegaSST, Menter 2003: nu_t limiter on the strain rate,
production limiter 10, g = omega^-1/2 form, Spalding wall function, which is the laminar law at the
y+ ~ 1 used here). Tanh-stretched Cartesian grid, scale 1 = 320 x 144 (first cell 2e-3 H, dx 0.01 H
at the step corner); scale s multiplies every count and divides both spacings by s.

**Initial field.** At TMR's inflow turbulence (Tu 0.061%, nu_t / nu 0.009), and also at Tu 1% /
nu_t / nu 1, this solver's lower-wall boundary layer stays laminar over the whole 130 H (SST has a
stable laminar state at low freestream turbulence; CFL3D's run transitions early), the laminar
separation sheds and nothing compares. The runner therefore starts the interior turbulent (Tu 3%,
nu_t / nu 100, OpenFOAM's `internalField` practice; env INITNUT) with the TMR values at the inflow.
The turbulent layer then sustains itself and the initial freestream turbulence washes out.

**Settling.** Residual-type measures (max nu_t change and max velocity change per step ~1e-6) stop
falling long before the outputs do: at scale 2, Cf at x/H 36 rose from 1.68e-3 to 1.84e-3 between
2000 and 5000 SST updates. A larger time step (0.2 H/U) does not shorten this, so the slow mode is in
the segregated k-omega / flow iteration, not physical time. The runner now stops on the outputs:
reattachment and Cf(30) changed by < 0.005 H and < 0.2% over the last 500 updates.

## Results

Runs 2026-12-06, `run_bfs_turb.ts <scale>` with DT=0.05 EVERY=5 (logs `run_2026-12-06_scale*.log`,
full output `result_scale*.json`). Wall times on a shared GPU.

| Grid | Cells | SST updates | Time | Reattachment x/H |
|---|---|---|---|---|
| scale 1 | 320 x 144 = 46k | 1600 | 646 s | 6.262 |
| scale 1.5 | 480 x 216 = 104k | 1900 | 910 s | 6.324 |
| scale 2 | 640 x 288 = 184k | 2500 | 1359 s | 6.351 |
| Richardson (observed order 1.44) | | | | **6.40**, GCI 1.0% (+-0.07) |
| experiment (oil-flow interferometry) | | | | 6.26 +- 0.10 |
| CFL3D SSTm (TMR, 2nd-finest grid) | | | | 6.54 |

Lower-wall skin friction, Cf x 1e3 (`cf.exp.dat` points):

| x/H | scale 1 | scale 1.5 | scale 2 | experiment (+-) | CFL3D |
|---|---|---|---|---|---|
| -3.96 | 2.930 | 2.908 | 2.895 | 2.88 (0.20) | 2.934 |
| -1.80 | 3.024 | 2.999 | 2.985 | 2.85 (0.17) | 3.026 |
| -0.80 | 3.130 | 3.102 | 3.086 | 3.11 (0.31) | 3.139 |
| 0.48 | 0.027 | 0.027 | 0.026 | 0.09 (0.01) | 0.028 |
| 1.80 | -0.594 | -0.542 | -0.518 | -0.11 (0.02) | -0.366 |
| 2.80 | -1.219 | -1.175 | -1.155 | -0.52 (0.11) | -1.054 |
| 3.80 | -1.386 | -1.372 | -1.368 | -1.02 (0.16) | -1.429 |
| 4.80 | -1.007 | -1.022 | -1.031 | -0.82 (0.12) | -1.203 |
| 5.88 | -0.266 | -0.303 | -0.319 | -0.22 (0.06) | -0.482 |
| 7.09 | 0.506 | 0.461 | 0.442 | 0.45 (0.17) | 0.355 |
| 7.98 | 0.908 | 0.864 | 0.845 | 1.02 (0.12) | 0.796 |
| 9.20 | 1.260 | 1.218 | 1.200 | 1.18 (0.11) | 1.207 |
| 11.20 | 1.545 | 1.506 | 1.489 | 1.54 (0.12) | 1.521 |
| 13.20 | 1.673 | 1.636 | 1.620 | 1.73 (0.12) | 1.662 |
| 16.20 | 1.767 | 1.732 | 1.716 | 1.91 (0.13) | 1.765 |
| 20.20 | 1.827 | 1.796 | 1.783 | 2.02 (0.14) | 1.838 |
| 24.14 | 1.866 | 1.838 | 1.826 | 2.04 (0.14) | 1.883 |
| 28.13 | 1.900 | 1.873 | 1.861 | 2.05 (0.20) | 1.921 |
| 32.20 | 1.930 | 1.905 | 1.893 | 2.12 (0.15) | 1.954 |
| 35.99 | 1.956 | 1.931 | 1.919 | 2.30 (0.18) | 1.977 |

Downstream of the step, Cf is within the measured uncertainty at 5 of 17 points on the fine grid
(7 on scale 1); CFL3D's SST is within it at 5. Both under-predict the recovery beyond x/H 16, by
10-17% (this solver) and 8-14% (CFL3D), the known SST behaviour on this case.

Wall pressure (Cp shifted to 0 at x/H 40), RMS against the 52 taps: 0.023-0.024 on every grid; minimum
Cp -0.20 (measured -0.19). Mean velocity u/Uref, RMS against the measured profiles (scale 2; scale 1
within 0.005 of these):

| x/H | this solver vs experiment | CFL3D vs experiment | this solver vs CFL3D |
|---|---|---|---|
| -4 | 0.022 | 0.016 | 0.014 |
| 1 | 0.041 | 0.037 | 0.014 |
| 4 | 0.048 | 0.044 | 0.015 |
| 6 | 0.068 | 0.072 | 0.015 |
| 10 | 0.062 | 0.057 | 0.014 |


## Status

**Passed.** On a public turbulent separated-flow benchmark the GPU SST reproduces the measured
reattachment length to 0.14 H (grid-converged 6.40 +- 0.07 against 6.26 +- 0.10, the bands touch)
and sits closer to it than NASA's CFL3D SST (6.54); the wall pressure, the velocity profiles (within
0.015 Uref of CFL3D everywhere) and the skin friction match the reference code as closely as the two
codes' SST variants allow (CFL3D runs Menter 1994 with the vorticity in the nu_t limiter; this solver
runs the 2003 form with the strain rate, as OpenFOAM does; that difference, not verified here, is the
likely cause of the ~0.15 H gap between the two codes). Upstream of the step, where the boundary layer
is attached, Cf agrees with CFL3D to 0.1-1.7%.

Two practical findings, now built in: the turbulent initial field (above), and the k-omega
relaxation, which goes from 0.7 to 0.95 once the start-up transient is over (flow change < 1e-3 of
max |u| per step; also `cht.ts` for time-stepped SST). At 0.7 the scale-1 outputs had not settled
after 3000 updates (Cf(30) still +0.4% per 500); with the switch they settle in 1600. Starting at
0.95 diverges on the scale-1.5 grid.


## OpenFOAM cross-check on TMR's own grid (2026-12-06)

`openfoam/make_case.py` + `run_case.sh`: OpenFOAM v2412 (`opencfd/openfoam-default:2412`) kOmegaSST on
TMR's `backstep5_1levdn` grid (the second-finest of the family: the grid TMR's CFL3D SST files were
computed on), same inflow and turbulent initial field as `run_bfs_turb.ts`, wall functions that are the
laminar laws at the grid's y+ ~ 1, steady SIMPLE; `openfoam/bfs_post.py` reads its lower-wall shear.
SIMPLE needed heavy relaxation and ~15 000 iterations: the reattachment went 6.99 (5 000) -> 6.15
(8 000) -> 6.29 (11 000) -> 6.40 (14 000) -> 6.422 (16 500, still +0.002 per 500).

| | reattachment x/H | Cf x 1e3 at -3.96 | 1.80 | 3.80 | 5.88 | 9.20 | 16.20 | 35.99 |
|---|---|---|---|---|---|---|---|---|
| this solver, scale 2 | 6.35 (6.40 +- 0.07 extrapolated) | 2.895 | -0.518 | -1.368 | -0.319 | 1.200 | 1.716 | 1.919 |
| OpenFOAM SST, TMR grid | 6.42 | 2.842 | -0.437 | -1.375 | -0.364 | 1.156 | 1.669 | 1.882 |
| CFL3D SST (TMR), same grid | 6.54 | 2.934 | -0.366 | -1.429 | -0.482 | 1.207 | 1.765 | 1.977 |
| experiment | 6.26 +- 0.10 | 2.88 | -0.11 | -1.02 | -0.22 | 1.18 | 1.91 | 2.30 |

OpenFOAM's SST, an independent implementation of the same model variant (Menter 2003, strain rate in
the nu_t limiter), lands with this solver: reattachment 6.42 against 6.40 +- 0.07, and Cf within 2-3%
of this solver's along the whole wall (OpenFOAM slightly lower in the recovery, as it is upstream).
CFL3D on the identical grid gives 6.54, so the 0.14 H between this solver and CFL3D is the SST variant
(CFL3D's SSTm uses the vorticity), not a defect of either -- the question left open above is closed.
