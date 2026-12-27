# Rungs 14-15: flow distribution in a 15-channel Z-type manifold (Boutin et al., HEFAT 2016)

Source: G. Boutin, G. Biotteau, M. Wei, Y. Fan, L. Luo, N. Lefevre, "Experimental measurement of flow
distribution in a parallel mini-channel fluidic network using PIV technique", HEFAT 2016 (open PDF,
University of Pretoria repository; URL in `fig6a.json`). This is the first rung on a whole manifold +
channel network rather than a unit cell: the quantity is how the flow divides among the channels.

Device (paper Sec. "Measurement of flow-rate distribution", Fig. 5): PMMA, uniform depth 2 mm; inlet
tube 5 x 50 mm, distributor 13 x 90 mm, 15 channels 2 mm wide and 60 mm long, collector 13 x 90 mm,
outlet tube 5 x 100 mm, tubes at diagonally opposite corners (Z type). Water at ambient temperature,
0.18 L/min (inlet-tube Re 850, mean channel Re 100, laminar). Per-channel flow measured by multi-plane
2-D PIV, uncertainty up to 13.1% (pre-test against a flowmeter). Data: `fig6a.json` (PIV and the
authors' Fluent results, digitized; method inside).

Model: `src/coldplate/cases/boutin2016.ts`, steady laminar, isothermal, half depth with a symmetry plane,
GPU SIMPLEC (f32) + f64 projection (mass residual 4e-14). Corner fillets (R 1 mm) not modelled.
Run: `run_boutin.ts <L/min> <pitch mm> <scale>` (2026-11-27).

**Channel pitch.** The text says the channels are "evenly spaced at 4 mm between the axis of one and
another"; the drawing, which is to scale in its overall dimensions, shows the 15 channels spanning ~86
of the 90 mm (6 mm pitch, 4 mm walls, 2 mm end margins), and the PIV streamline plot (Fig. 7) shows
openings ~6 mm apart. Both were run: a 4 mm pitch (channels centred) gives sigma_1 = 0.68 against the
measured 2.72 and the wrong shape everywhere, so the 6 mm reading is the device; "4 mm" is the wall.

Grid (6 mm pitch): scale 1 / 1.5 / 2 = 216k / 729k / 1.73M cells (99k / 333k / 789k fluid), 8 / 40 /
146 s on the GPU. Channels 3-15 change by <= 0.012 between scales 1.5 and 2; channels 1-2, which the
inlet jet hits head-on, by 0.008 and 0.019 (they moved 0.06-0.13 from scale 1 to 1.5). U_num is taken as
the scale 1.5 -> 2 change (no extrapolation: the jet channels do not converge monotonically).

| ch | PIV | this solver (scale 2) | E | U_val | authors' Fluent E |
|---|---|---|---|---|---|
| 1 | 2.72 | 2.678 | -0.04 | 0.36 | +0.11 |
| 2 | 1.64 | 1.892 | **+0.25** | 0.22 | +0.19 |
| 3 | 0.57 | 0.495 | -0.08 | 0.08 | **-0.09** |
| 4 | 0.54 | 0.447 | **-0.09** | 0.08 | **-0.10** |
| 5 | 0.56 | 0.480 | -0.08 | 0.08 | -0.08 |
| 6 | 0.64 | 0.533 | **-0.11** | 0.09 | **-0.10** |
| 7 | 0.67 | 0.603 | -0.07 | 0.09 | -0.09 |
| 8 | 0.72 | 0.672 | -0.05 | 0.10 | -0.07 |
| 9 | 0.71 | 0.738 | +0.03 | 0.10 | +0.01 |
| 10 | 0.74 | 0.812 | +0.07 | 0.10 | +0.06 |
| 11 | 0.85 | 0.902 | +0.05 | 0.12 | +0.04 |
| 12 | 0.90 | 1.011 | +0.11 | 0.12 | +0.10 |
| 13 | 1.04 | 1.133 | +0.09 | 0.14 | +0.08 |
| 14 | 1.25 | 1.257 | +0.01 | 0.17 | 0.00 |
| 15 | 1.39 | 1.347 | -0.04 | 0.19 | -0.06 |

U_val = RSS of PIV (13.1% of the value), digitizing (0.03) and U_num. RMS E: 0.095 (authors' Fluent
model, with fillets, 0.090). This solver against the authors' model: RMS 0.044, channels 3-15 within
0.023.

**Status: passed (with the shared-gap note).** 12 of 15 channels within U_val, the same count as the
authors' model; the misses (channels 2, 4, 6) exceed U_val by 0.015-0.03 and the authors' model misses
channels 3, 4, 6 by similar margins, so they are a shared model/data gap in the low-flow channels next
to the inlet jet, not a solver error. The V shape, the minimum at channel 4 and the recovery toward the
far end are reproduced. The jet channels (1-2) are the most geometry-sensitive (fillets at the inlet
corner, which are not modelled here, sit exactly there).

**Convection scheme (2026-12-08).** `SCHEME=linearUpwind run_boutin.ts 0.18 6 <scale>` against the
default van Leer, every grid (`run_2026-12-08_<scheme>_s<scale>.log`):

| Scheme | scale 1 (216k) | scale 1.5 (729k) | scale 2 (1.73M) | outer its (scale 1) |
|---|---|---|---|---|
| van Leer: RMS vs PIV / vs the scale-2 mean of both | 0.074 / 0.032 | 0.098 / 0.010 | 0.095 / 0.006 | 680 |
| linear upwind: same | 0.086 / 0.023 | 0.103 / 0.013 | 0.093 / 0.006 | 3390 |

At scale 2 the schemes differ by RMS 0.012 (channel 1: 2.678 / 2.720). On the coarse grid linear upwind
is the nearer to the converged answer; van Leer's coarse split is nearer PIV only through grid error
(channel 2 low by 0.11). Linear upwind also took 5x the outer iterations on the coarse grid.

Since 2026-12-12 linear upwind is the solver default and the GPU regression test pins its scale-1 split
(2.770 1.851 0.491 ...); `SCHEME=vanleer` reproduces the earlier numbers.

# Rung 15: the same manifold at 1.8 L/min (inlet-tube Re 8500, mean channel Re 1000)

Data: Fig. 6(b), `fig6b.json` (digitized 2026-11-29; five PIV markers are partly or fully hidden
behind the CFD symbols, +-0.05 there). The measured split is a deep U: channel 1 takes 4.0x the mean,
channels 5-8 almost nothing (0.04-0.14). The authors' Fluent k-epsilon model gets the ends but puts
0.24-0.33 in channels 5-8; their text calls these "noticeable discrepancies". RMS against PIV: 0.167.

Runs 2026-11-29, `run_boutin_turb.ts <mode> <scale> 2e-4`, logs `run18_2026-11-29_{a,b}.log`:

| Model | Grid | ch 1 | ch 5-8 | ch 15 | RMS vs PIV | Notes |
|---|---|---|---|---|---|---|
| PIV | | 4.00 | 0.04-0.14 | 1.67 | | |
| Fluent k-epsilon (authors) | 5 cells/mm | 3.62 | 0.24-0.33 | 1.62 | 0.167 | |
| laminar, steady | scale 1 | 4.27 | 0.32-0.43 | 1.45 | 0.295 | stalls at the f32 floor |
| laminar, time-averaged | scale 1 | 4.26 | 0.32-0.45 | 1.42 | 0.295 | 0.3 s spin-up + 0.3 s average; snapshots vary by <= 0.02, so on this grid the laminar flow is steady |
| SST, pseudo-transient | scale 1 (216k) | 3.01 | 0.32-0.47 | 1.65 | 0.331 | nu_t max 48 nu |
| SST, pseudo-transient | scale 1.5 (729k) | 3.33 | 0.25-0.36 | 1.59 | 0.224 | nu_t max 53 nu |
| SST, pseudo-transient | scale 2 (1.73M) | 3.39 | 0.27-0.35 | 1.53 | 0.218 | nu_t max 62 nu; 700 updates, 6844 s (`_c.log`) |
| SST + wall function | scale 1 (216k) | 3.32 | 0.25-0.33 | 1.57 | 0.231 | not settled (change 8e-3 at 600 updates); `_wf.log` |
| SST + wall function | scale 1.5 (729k) | 3.37 | 0.25-0.41 | 1.47 | 0.231 | change 2e-4; `_wf.log` |
| laminar, steady, full depth | scale 1 (432k) | 4.29 | 0.35-0.45 | 1.45 | 0.295 | `_full.log` |
| SST + wf, URANS average, half depth | scale 1 (216k) | 3.34 | 0.27-0.41 | 1.49 | 0.241 | 0.4 s spin-up + 0.3 s average; snapshot sd <= 0.02; `_urans.log` |
| SST + wf, URANS average, full depth | scale 1 (432k) | 3.34 | 0.26-0.40 | 1.51 | 0.232 | same; snapshot sd <= 0.02 |

**Status: open.** No model reproduces the starved channels 5-8, the authors' included. SST on the grid: scale 1 to 1.5 moves channel 1 by +0.32 and
channel 2 by +0.33; scale 1.5 to 2 moves every channel by <= 0.14 (channel 2 +0.12, channel 15 -0.06,
channels 5-8 <= 0.02) and RMS only 0.224 -> 0.218. So the remaining gap to PIV in channels 5-8
(+0.16 to +0.23) is model, not grid: the converged SST answer starves them no better than k-epsilon. The momentum wall function (commit 54fc0d7) removes most of the
coarse-grid error: at scale 1 it takes RMS from 0.331 to 0.231 and channel 1 from 3.01 to 3.32, close to
the scale-2 resolved answer. It does not change channels 5-8 (0.25-0.41 at either scale), so laminar wall
shear in the inlet tube was not the cause of the starvation gap. Two more candidates are now ruled out on this grid:
the half-depth symmetry plane (full depth changes no channel by more than 0.02, laminar or SST) and
resolved unsteadiness (time-accurate SST at dt 0.2 ms varies by <= 0.02 between snapshots, and its
average matches the pseudo-transient result). A first full-depth SST run that ended with the usual
steady SIMPLEC finish came out with reversed flow in channels 4-6; the URANS run shows that was the
unconverged steady finish (it stalls at the f32 floor) drifting, not physics, so pseudo-transient runs
here should report the time-stepped state, not a steady finish. Still open: the unmodelled 1 mm corner
fillets, the inlet condition (uniform plug at the 50 mm tube entry; the rig's upstream piping is not
described), and the PIV itself in the near-zero channels.

### Rung 15 with the GPU k-omega update, g form and Spalding wall function (2026-12-02)

`run_boutin_turb.ts sst <scale> 2e-4`, URANS_AVG=150, SST=600 (time-stepped, then averaged; no steady
finish). The GPU update makes these ~2-4 min instead of ~2 h (`run18_2026-12-02_*.log`):

| Near-wall treatment | Grid | ch 1 | ch 5-8 | ch 15 | RMS vs PIV |
|---|---|---|---|---|---|
| g form + Spalding (new default) | scale 1 | 3.26 | 0.30-0.44 | 1.52 | 0.268 |
| g form + Spalding (new default) | scale 1.5 | 3.27 | 0.31-0.42 | 1.50 | 0.261 |
| g form + k-based wall function | scale 1 | 3.31 | 0.29-0.43 | 1.51 | 0.256 |
| omega form + k-based wall function | scale 1 | 3.29 | 0.28-0.42 | 1.49 | 0.253 |

The near-wall fixes that take the channel C_f from -12% to +0.2% (sst_channel) move this manifold's
split by at most 0.05 per channel, and slightly away from PIV (RMS 0.241 -> 0.253-0.268 against the
earlier settled half-depth URANS run). The scale 1 -> 1.5 change is <= 0.13 (channel 2). So the
starved channels 5-8 are not a wall-treatment or wall-grid effect either; the status stays open, with
the fillets, the inlet condition and the PIV in near-zero channels the remaining candidates, plus the
two-equation model's treatment of the impinging inlet jet (k-epsilon and SST both miss it).

An intermediate version of the g form (Picard linearisation of the g sources) settled into a period-2
oscillation at the inlet face cells here (nu_t change stuck at 5% per update); the committed form
Newton-linearises beta/(2g) and -g^3 B+/2, which converges (change 1e-4) to the same channel results.

### Kato-Launder production (2026-12-06): the stagnation-point anomaly is not the cause

Two-equation models over-produce k where a jet stagnates (production nu_t S^2 is large in
irrotational strain), which could diffuse the inlet jet and feed the middle channels. The standard
remedy, Kato & Launder's S Omega production (`SstOptions.katoLaunder`, env `KL=1`; it is Fluent's
option of the same name), was run at scale 1 (`run18_2026-12-06_kato_launder_s1.log`):

| Production | ch 1 | ch 2 | ch 5-8 | ch 15 | RMS vs PIV |
|---|---|---|---|---|---|
| S^2 (default, rerun 2026-12-06) | 3.26 | 2.46 | 0.30-0.44 | 1.52 | 0.268 |
| S Omega (Kato-Launder) | 3.27 | 2.46 | 0.30-0.44 | 1.52 | 0.266 |

No channel moves by more than 0.01, so spurious stagnation k is not what fills channels 5-8. With the
wall treatment, grid, depth symmetry, unsteadiness and now stagnation production ruled out, the
remaining candidates are outside the turbulence closure: the inlet condition, the fillets, and the
PIV in the near-zero channels (where the authors' Fluent model misses by the same amount). The rung
stays open; no further closure changes are planned for it.

### OpenFOAM cross-check (2026-12-06): an independent code gives the same split

The same geometry (6 mm pitch, square corners, half depth + symmetry plane) run in OpenFOAM v2412
(official `opencfd/openfoam-default:2412` container; `openfoam/make_case.py` writes the case,
`openfoam/run_case.sh` meshes it with blockMesh + topoSet + subsetMesh and runs simpleFoam,
`openfoam/fractions.py` reads the per-channel flows from faceZones at mid-length). Uniform cubes of
0.25 mm / s; SIMPLEC (`consistent yes`), linearUpwind momentum, limitedLinear k / omega, kOmegaSST with
nutUSpaldingWallFunction + omegaWallFunction, inflow 5% intensity, l = 0.07 x 2 mm.

Laminar, 0.18 L/min (rung 14):

| ch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PIV | 2.72 | 1.64 | 0.57 | 0.54 | 0.56 | 0.64 | 0.67 | 0.72 | 0.71 | 0.74 | 0.85 | 0.90 | 1.04 | 1.25 | 1.39 |
| OpenFOAM s1 (313k) | 2.789 | 1.802 | 0.518 | 0.468 | 0.502 | 0.547 | 0.597 | 0.655 | 0.722 | 0.801 | 0.893 | 1.000 | 1.121 | 1.246 | 1.338 |
| OpenFOAM s2 (2.5M) | 2.784 | 1.831 | 0.486 | 0.453 | 0.485 | 0.538 | 0.605 | 0.670 | 0.737 | 0.808 | 0.893 | 1.001 | 1.125 | 1.249 | 1.337 |
| this solver s2 | 2.678 | 1.892 | 0.495 | 0.447 | 0.480 | 0.533 | 0.603 | 0.672 | 0.738 | 0.812 | 0.902 | 1.011 | 1.133 | 1.257 | 1.347 |

Channels 3-15 agree to <= 0.01, channel 2 to 0.06, channel 1 (the jet channel) to 0.11 (4%).

SST, 1.8 L/min (rung 15):

| Model | ch 1 | ch 2 | ch 5-8 | ch 15 | RMS vs PIV |
|---|---|---|---|---|---|
| PIV | 4.00 | 2.64 | 0.04-0.14 | 1.67 | |
| OpenFOAM SST, s1 (313k) | 3.48 | 2.87 | 0.25-0.36 | 1.49 | 0.217 |
| OpenFOAM SST, s1, inlet tube 250 mm (developed inflow) | 3.33 | 2.91 | 0.26-0.37 | 1.50 | 0.245 |
| OpenFOAM SST, s2 (2.5M; 1500 iterations, split spread 0.05) | 3.27 | 2.81 | 0.24-0.36 | 1.57 | 0.241 |
| this solver, SST g form + Spalding (default), s2 (1.73M; 1916 s) | 3.30 | 2.64 | 0.31-0.41 | 1.49 | 0.250 |
| Fluent k-epsilon (authors) | 3.62 | 2.58 | 0.24-0.33 | 1.62 | 0.167 |

(This solver: s1.5 -> s2 changes every channel by <= 0.05, `boutin_s2` run 2026-12-06.) Three codes
and two turbulence models put 0.24-0.41 in channels 5-8 where the PIV has 0.04-0.14; OpenFOAM's SST
and this solver's agree to <= 0.17 in every channel (channel 2) and <= 0.07 in channels 5-8. A five-
times longer inlet tube (developed instead of plug inflow) moves channel 1 by -0.15 and nothing else.
So the rung-15 gap is not in this solver's SST implementation, its wall treatment, the grid or the
inlet condition: an independent implementation of the same model reproduces it. What remains is
either physics that steady two-equation RANS cannot carry (a coherent, possibly unsteady, jet along
a 2 mm-deep distributor) or the PIV in the near-zero channels. Rung 15 is closed as "matches
OpenFOAM; RANS-vs-PIV gap shared by every model tried"; resolving it would need scale-resolving
simulation (LES), which is outside this solver.
