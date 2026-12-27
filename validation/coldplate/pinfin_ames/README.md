# Rung 17: staggered pin-fin array, endwall heat transfer and pressure loss (Ames et al.; ERCOFTAC UFR 4-18)

The closest public match to a pin-fin cold plate: a rectangular channel crossed by 8 staggered rows of
pins, a uniform-flux heated endwall, measured array pressure loss and endwall Nusselt number, plus the
SIG15 workshop's reference computations (Code_Saturne: wall-resolved LES, k-omega SST, phi-model,
EB-RSM) on the same domain. Source: ERCOFTAC Knowledge Base wiki, UFR 4-18 (Ames et al., ASME
Turbo Expo 2004-2007; Benhamadouche et al. 2012), pages "Test Case" and "Evaluation", fetched
2026-12-06; experimental values from the page's `Headloss.xls` and `Nusselt_average.xls`.

Case: D = 25.4 mm, S/D = X/D = 2.5, H/D = 2, air (Pr 0.71), Re_D on the gap bulk velocity
V_BG = P/(P-D) V0 = 3000 / 10000 / 30000, inlet turbulence ~1.4% (URANS inflow 5% as the workshop).
Definitions (workshop): f = dp / (2 rho V_BG^2 N_rows), dp between X/D -5 and 22.5; Nu = q D /
(lambda (Tw - Tref(X))), Tref the bulk temperature from the heat added upstream; Nu_av over the endwall
for -2.5 <= X/D <= 20. Experimental uncertainty: Re +-3%, local Nu +-9-12% (95%).

Model: `run_pinfin.ts <Re> <scale>`, GPU SIMPLEC + GPU SST through `solveChtGpu` (Spalding / Kader wall
functions), cut-cell pins, one half pitch between symmetry planes through the pin centres (the workshop
used two pitches with periodic sides; equivalent for a steady mean flow, and the SST solution here is
steady: flow change per step 1e-5), heat flux into a thin board under the air. D/h = 16 s uniform over
the array.

| Re_D | grid | cells | time | f | Nu_av |
|---|---|---|---|---|---|
| 10 000 | D/h 16 | 282k | 197 s | 0.135 (+43%) | 35.2 (-35%) |
| 10 000 | D/h 24 | 932k | 528 s | 0.129 (+35%) | 35.1 (-35%) |
| 10 000 | D/h 32 | 2.19M | 1996 s | 0.122 (+28%) | 33.7 (-38%) |
| experiment | | | | 0.095 | 54.1 |
| 30 000 | D/h 24 (URANS: unsteady, fluctuation 0.18) | 932k | 1191 s | 0.126 (+80%) | 73.1 (-34%) |
| experiment (30 000) | | | | 0.070 | 111.5 |
| Code_Saturne SST (30 000) | | | | 0.0744 (+6%) | 72 (-35%) |
| Code_Saturne SST (wall-resolved, URANS) | | | | 0.0883 (-7%) | 33.1 (-39%) |
| Code_Saturne LES | | | | 0.0939 | 48.6 |
| OpenFOAM v2412 SST, body-fitted (snappyHexMesh), wall functions, D/h 16 (`openfoam/`) | | 502k | | 0.055 (-42%)* | (isothermal) |

\* steady SIMPLE does not converge there (momentum residual ~7e-3, rows fluctuate); the array f holds
at 0.055-0.056 over iterations 400-1800.

Per-row f (D/h 32, rows 1-8): 0.206 0.162 0.126 0.124 0.114 0.113 0.112 0.154 (the last includes the
exit). Endwall Nu along the array (D/h 16): ~42 between rows, ~20-28 at the leading rows' upstream gaps.

**Heat transfer: matches the reference SST.** Nu_av 33.7-35.2 against Code_Saturne's 33.1, both 35-39%
below the experiment, steady across grids. This is the documented failure of linear eddy-viscosity
models on this flow (the workshop: SST and phi "inapt for predicting the physics"; only LES and EB-RSM
reach the measured Nu_av); it is a model limit shared with the reference code, not a solver error.
For a user it means: SST pin-fin endwall heat transfer at these Re is conservative by about a third.

**Pressure loss: model- and near-wall-limited, not yet grid-converged.** f falls 0.135 -> 0.129 ->
0.122 with D/h 16 -> 24 -> 32, not yet in the asymptotic range, still 28% above the experiment, while
the body-fitted OpenFOAM SST with the same kind of wall functions is 42% below and the wall-resolved
Code_Saturne SST 7% below. Pin drag here is pressure drag set by where the pin boundary layers
separate, which a wall function on a curved, separating wall does not represent (here f hardly changes
with Re, 0.129 at 10 000 and 0.126 at 30 000, where the measured f falls 26%: the separation is
early and nearly fixed); the three SST
answers bracket the data by +-40% according to the near-wall treatment. The cut-cell geometry is not
the cause: laminar flow past one cylinder (`../geometry_import/run_cylinder.ts`, Re 40, separated)
gives Cd 1.528 at D/h 16 and 32 with cut cells (1.541 / 1.533 stair-stepped) against Dennis & Chang's
1.522 (0.4%, inside the 1/60 blockage effect).

**Status (before 2026-12-06): open (f).** Superseded below.

## Cut-cell apertures close the friction gap (2026-12-06)

**Diagnosis.** Two OpenFOAM runs (`openfoam/make_case.py`, same domain and inflow, SST with the same wall
functions) separate the causes:

| Re_D 10 000, f | rows 1-8 | array f |
|---|---|---|
| OpenFOAM, pins snapped (body-fitted), D/h 32 at the pins | 0.120 0.098 0.065 0.048 0.071 0.015 0.038 0.089 | 0.055 |
| OpenFOAM, pins castellated (`--nosnap`: stair-stepped), D/h 32 at the pins | 0.209 0.145 0.109 0.113 0.105 0.104 0.102 0.140 | 0.112 |
| this solver, stair-stepped cells + cut-cell wall distances, D/h 16 | 0.208 0.168 0.128 0.131 0.120 0.131 0.125 0.172 | 0.132 |

On the same stair-stepped pins the two codes agree (row 1 within 1%); body-fitting the pins halves
OpenFOAM's f. So the excess was the stair steps themselves: at Re 10 000 their corners trip
separation from the pins, a blockage effect the cut-cell wall distances (which only move the wall
shear) cannot remove. The wall treatment is not the cause: Spalding, OpenFOAM's k-based wall function
and no wall function at all give f 0.1316 / 0.1319 / 0.1319. At low Re the stairs do not matter
(laminar, both codes, body-fitted vs stepped: Re 100 f 0.2267 vs 0.2275).

**Fix: cut-cell apertures** (`geometry.ts cutCellApertures`, `FlowProblem.apert`, FAVOR): every velocity
face carries its open fraction and every cell its fluid fraction, sampled from the mesh on 8 x 8 lines
per cell section; cells that are partly coolant become flow cells. Mass fluxes, the pressure force on a
face and diffusion through partly blocked control-volume faces scale with the open fractions; the
blocked part of a control-volume face is a wall at the distance from the node's open part (A h / 2),
and the node's position in the cross diffusion moves to the centre of its open part. The energy
equation advects with the same open fluxes (closure stays at round-off); the SST sees the walls of cut
cells at the same distances. CPU (`flow.ts`) and GPU (`gpuSimplec.ts`) agree to f32 accuracy.
`run_pinfin.ts` with `CUT=ap`.

Laminar code-to-code (OpenFOAM body-fitted, steady), f:

| Re_D | OpenFOAM | apertures D/h 16 | apertures D/h 32 | cut-cell walls D/h 16 | cut-cell walls D/h 32 |
|---|---|---|---|---|---|
| 50 | 0.3271 | 0.3329 | 0.3296 (+0.8%) | 0.3333 | 0.3287 (+0.5%) |
| 100 | 0.2267 | 0.2358 | 0.2280 (+0.6%) | 0.2338 | 0.2255 (-0.5%) |

Turbulent (SST, Spalding / Kader wall functions), apertures:

| Re_D | grid | cells | time | f | Nu_av |
|---|---|---|---|---|---|
| 3 000 | D/h 24 | 932k | 134 s (steady) | 0.1117 (exp 0.111, +0.6%; LES 0.1076) | 13.5 (exp 22.1, LES 21.6) |
| 10 000 | D/h 16 | 282k | 60 s (steady) | 0.0940 | 31.3 |
| 10 000 | D/h 24 | 932k | 299 s | 0.0955 | 32.1 |
| 10 000 | D/h 32 | 2.19M | 2606 s | **0.0952** (exp 0.095; ref. SST 0.0883, +8%) | 31.5 (ref. SST 33.1, -5%) |
| 30 000 | D/h 24 | 932k | 311 s (URANS, fluct. 3%) | 0.0890 (exp 0.070, +27%; ref. SST 0.0744, +20%) | 67.3 (ref. SST 72, -7%) |

(8 x 8 samples per cell section; Re 3 000 with 4 x 4. With 4 x 4 the Re 10 000 grids gave 0.0917 / 0.0949.)

Per-row f, D/h 32: 0.181 0.122 0.097 0.098 0.089 0.088 0.087 0.126.

**OpenFOAM, refined at the pins** (`openfoam/make_case.py --level L`, steady SIMPLE, same wall functions):

| snappyHexMesh level at the pins | D/h at the wall | cells | f | rows 1-8 |
|---|---|---|---|---|
| 0 | 16 | 409k | 0.048 | |
| 1 | 32 | 502k | 0.055 (also as URANS over 50 D/V_BG) | 0.119 0.096 0.060 0.048 0.065 0.026 0.057 0.064 |
| 2 | 64 | 874k | **0.0996** (converged steady) | 0.206 0.122 0.098 0.098 0.090 0.090 0.085 0.124 |
| 2, Re 30 000 | 64 | 874k | **0.0849** (steady, constant over the last 700 of 1430 iterations) | 0.188 0.113 0.083 0.082 0.075 0.076 0.073 0.105 |

OpenFOAM's earlier 0.055 was its own under-resolution of the pin surfaces (separation on the snapped
pins at D/h <= 32). Resolved, it lands with this solver: f 0.0996 vs 0.0952 (-4.4%), rows 2-8 within
1-3%; only row 1 differs (0.206 vs 0.181). This solver reaches it at D/h 24-32 on a Cartesian grid.

**Re 30 000 (2026-12-07):** resolved OpenFOAM (level 2, same SST and wall functions) gives f 0.0849
against this solver's 0.0890 (+4.8%; at Re 10 000 it was -4.4%). Both sit far above the experiment
(0.070) and the reference Code_Saturne SST (0.0744), so the Re 30 000 excess is the model and
wall-treatment's (wall-function SST), shared with OpenFOAM, as for rung 15 -- not a solver error. The
one difference left is the Re trend: from Re 10 000 to 30 000 OpenFOAM's f falls 15%, this solver's 6.5%
(experiment 26%).

**Status: passed at Re 3 000 and 10 000** (f within 1% of the experiment, within 4.4% of resolved
OpenFOAM and 8% of the reference SST; Nu_av the reference SST's, -5%). **Re 30 000: matches resolved
OpenFOAM to 4.8%**; the 20% excess over the reference SST is shared with OpenFOAM (closed as a model gap).


**Linear-upwind default (2026-12-12).**

Under the linear-upwind momentum default, the apertures case is URANS, and the wakes shed. The friction factor f converges from below as the grid is refined:

| D/h | f | Fluctuation |
|---|---|---|
| 16 | 0.066 | 0.92 |
| 24 | 0.074 | 0.35 |
| 32 | 0.084 | 0.26 |

At D/h 32, f is −11% against the experiment and −5% against Code_Saturne's URANS SST (0.0883). Per-row f at D/h 32: 0.176 0.108 0.085 0.088 0.078 0.078 0.079 0.114.

This is the same trend OpenFOAM's `linearUpwind` showed on snapped pins: 0.048 and 0.055 at D/h 16 and 32, and 0.0996 at D/h 64. The cause is under-resolved separation on smooth curved walls with a low-dissipation scheme. It is not a cut-cell error:

- The laminar Re 100 shedding cylinder (`../geometry_import/run_cylinder_shed.ts`) gives the reference Cd and St with apertures.
- A full-pitch periodic domain (`PER=1`) gives the same f as the half-pitch symmetry domain (0.0651 vs 0.0662 at D/h 16).

`SCHEME=vanleer` reproduces the steady table above.

Logs:
- `run_2026-12-12_lu_ap_s2.log`
- `run_2026-12-12_lu_ap_per_s1.log`

Grid-adequacy warning (2026-12-14): the Cold Plate Lab app flags turbulent (SST) solves whose round
pins are under 32 cells across (`packages/physics/src/coldplate/resolution.ts`, `bluffBodies`), from the
D/h trend above: the pressure drop may read 10-30% low, and the note suggests a cell size that would
resolve the pins. Sharp-edged posts and fins along the flow are not flagged.

Closed-face convection (2026-12-16, rung 22: convection reads a face closed by a cut wall as its open
neighbours, not 0): f 0.0689 at D/h 16 (was 0.066) and 0.0726 at D/h 24 (was 0.074), Nu_av 34.0 and 32.2
(`run_2026-12-16_closedconv_s*.log`). The pins barely move; the grid-adequacy warning stands.
