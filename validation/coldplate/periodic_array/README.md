# Rung 18: periodic cells -- Stokes flow across a square cylinder array

Verification of periodic (cyclic) boundaries and streamwise-periodic driving (`FlowProblem.periodic`,
`FlowProblem.drive`: the mass flow held by a uniform body force, OpenFOAM's `meanVelocityForce`) on
the classic porous-media cell: one cylinder in a doubly periodic square cell, Stokes flow, drag per
cylinder F = G L^2 (G the driving gradient) as F / (mu U_s), U_s the superficial velocity.

`run_array.ts [c,...] [n,...]`, `MODES=stair,apert`, `PLACE=centre,corner`: n cells per cell side, the
cylinder cut-cell (apertures, `cutCellApertures`) or stair-stepped, at the cell centre or on its
corners (four quarters cut by both wraps -- the same array).

## References

- **OpenFOAM v2412, body-fitted** (`openfoam/make_case.py`): an O-grid of four blockMesh blocks with
  arc edges between the cylinder and the cell sides, cyclic x and y, laminar simpleFoam with
  meanVelocityForce (Ubar = U_s / (1 - c), the fluid-volume mean). Results `openfoam/results_2026-12-07.txt`.
- **Dilute series** (Sangani & Acrivos 1982, Int. J. Multiphase Flow 8:193, in the permeability form of
  Drummond & Tahir 1984, Int. J. Multiphase Flow 10:515): K / a^2 = (-ln c - 1.476 + 2 c - 1.774 c^2 +
  4.076 c^3) / (8 c). The coefficients are quoted from memory and could not be checked against a
  readable copy of either paper (a 2024 IMA J. Appl. Math. paper confirms the form only); the
  OpenFOAM runs agree with it to 0.3% at c 0.05-0.1, and show it fails at c >= 0.3 (truncation).

## Results (2026-12-07)

F / (mu U_s):

| c | a / h at n 128 | OpenFOAM n 32 / 64 / 128 | this solver, apertures, n 32 / 64 / 128 | n 128 vs OpenFOAM 128 | series |
|---|---|---|---|---|---|
| 0.05 | 16.1 | 15.638 / 15.613 / 15.589 | 15.068 / 15.325 / 15.435 | -1.0% | 15.554 |
| 0.1 | 22.8 | 24.984 / 24.931 / 24.888 | 24.279 / 24.465 / 24.649 | -1.0% | 24.812 |
| 0.3 | 39.5 | 103.25 / 103.23 / 103.10 | 98.54 / 101.03 / 102.20 | -0.9% | 90.29 (-12%) |
| 0.5 | 51.0 | 530.05 / 532.88 / 533.08 | 500.92 / 520.17 / 526.19 | -1.3% | 88.8 (invalid) |

The cut-cell drag converges monotonically from below, about first order (extrapolated 15.52 / 24.8 /
103.3 / 529: within ~0.5% of OpenFOAM's finest). Stair-stepped cylinders do not converge monotonically
(e.g. c 0.1: 23.5 / 26.7 / 24.4 / 25.0), as for the pin fins (rung 17). OpenFOAM's own body-fitted
values still drift by ~0.15% per refinement at low c.

**Wrap check:** the cylinder on the cell corners, cut by both periodic sides, gives the centre
placement's drag to all printed digits (c 0.1, n 32: 24.2789 both, stair 26.7327 both). GPU (gpuSimplec)
= CPU to 3e-5 (`test/coldplate/gpu/periodic.test.ts`).

Wall times (CPU f64, one core): n 128 is 23-140 s; n 32 is 0.2-3 s.

**Status: passed** -- periodic boundaries, drive and cut-cell curved walls agree with body-fitted
OpenFOAM to ~1% at a/h 16-51, over solid fractions 0.05-0.5.

## Other periodic checks (unit tests and rung READMEs)

- Plane Poiseuille, periodic, fixed mass flow: dp/dx within 0.5% (stretched 24 cells); GPU = CPU 3e-6.
- Heated channel, uniform flux both walls (Patankar-Liu-Sparrow rise per period): Nu 8.2409 vs 8.2353,
  energy closure 0, rise per period Q / (m cp) exact.
- Conjugate square duct in a conducting wall (H1), one periodic segment: fRe 14.145 (14.227), Nu_H1
  3.6054 (3.608).
- SST channel, Re 20 000 (`../sst_channel/run_periodic.ts`): one periodic cell gives Cf 5.409e-3 (CPU, 94 s)
  and 5.4087e-3 (GPU, 56 s) against the Python developed model's 5.408e-3, where the developing-flow run
  needs 240 h of channel (607 s on the GPU).

## Homogenisation: unit cell -> porous zone (`run_homog.ts`, 2026-12-07)

The array's Darcy-Forchheimer coefficients from its periodic cell, then the array as a porous zone
(`FlowProblem.porous`) against the resolved array. c 0.3, n 32 per pitch (L = 1 mm, water), cell at
Re_L 0.1 / 2 / 10 / 30: least-squares fit G = mu d U + rho f U^2 / 2 gives d 9.78e7 1/m^2 (K 1.02e-8
m^2), f 910 1/m, within 1% of every point. Channel of 8 resolved rows (symmetry sides, inlet, outlet) at
Re_L 30 vs the same channel with the porous zone:

| dp | resolved | porous zone | difference |
|---|---|---|---|
| rows 3-6 (developed) | 13.416 Pa | 13.378 Pa | -0.3% |
| whole array (+- half a pitch) | 28.198 Pa | 26.756 Pa | -5.1% |

The developed rows are the periodic cell's, as they must be; the 5% over the whole array is the entry
and exit loss of the first and last rows, which a porous zone does not carry. At Re_L 100 the resolved
array did not settle to a steady state (vortex shedding), so the comparison stops at 30. Log
`homog_c0.3_n32.log`.
