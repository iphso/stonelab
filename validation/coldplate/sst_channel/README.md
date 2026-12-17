# SST verification: developed turbulent plane channel, Re 20 000

Code-to-code verification of the TS k-omega SST (`packages/physics/src/turbulence/sst.ts` closure,
`packages/physics/src/coldplate/rans.ts` transport) against StoneLab's Python SST
(`src/stonelab/spray_sst.developed_pipe_sst`, the model the water-capture tube runs on), on identical
wall-normal grids. Both implement Menter 2003 / OpenFOAM-10 kOmegaSST with k = 0 and the omega
wall blend at resolved walls.

Case: half channel h = 10 mm, symmetry at the centre plane, bulk U = 1 m/s, Re = U 2h / nu = 20 000,
water-like rho 1000. TS: developing flow from a uniform inlet (5% intensity, l = 0.1 h) over L = 240 h,
400 x 60 cells, wall-clustered (beta 1.08, first cell centre y+ ~ 2.4), GPU SIMPLEC with an SST update
every 20 outer iterations. Sampled at x = 0.9 L. Python: the fully developed 1-D problem on the
same 60 faces (`faces_ny60_b1.08.json`). Python reference made planar by swapping the axisymmetric
areas (`python_reference.py`).

Run 2026-11-29 (commit 3ea7a15 + SST-in-CHT work), `run_channel.ts 20000 60 1.08 240 400`,
ITERS 2500: 607 s. Log `run_2026-11-29.log`, profile `profile_Re20000_ny60.json`
(columns y+, u+, nu_t/nu, k/u_tau^2).

| Quantity | Python (developed) | TS / GPU (x = 0.9 L) | Difference |
|---|---|---|---|
| C_f (wall cell shear) | 5.408e-3 | 5.403e-3 | -0.09% |
| C_f (from dp/dx) | | 5.409e-3 | +0.02% |
| U_c / U_b | 1.1144 | 1.1144 | 0 |
| centreline nu_t / nu | 70.6 | 70.6 | 0 |

The TS skin friction is unchanged (5.403-5.404e-3) from x = 168 h to 228 h, so the section is
developed. Development needs more than 120 h: a 120 h run sits 3% low on dp/dx C_f and 12% low on
centreline nu_t.

**Status: verified** (TS twin matches the Python model to 0.1%). This comparison is of the omega
form (`omegaForm: "omega"`), the Python model's; the default is now the g form (below). Re-run
2026-12-02 on the GPU k-omega update (gpuSst.ts): C_f 5.406e-3 (-11.9% vs Dean), U_c/U_b 1.1144,
centreline nu_t/nu 70.6 -- the same (`run_2026-12-02_omega_ny60.log`).

## Against experiment: model and wall-grid error

Both codes sit 12% below Dean's correlation (C_f = 0.073 Re^-0.25 = 6.14e-3) on this grid. With
100 cells (first cell y+ ~ 1.5) the Python model gives -10.9%, and an earlier y+ ~ 0.2 run gave
-3.7%. The error is the low-Re SST wall treatment on a wall grid with y+ ~ 1-2, and it is shared by both
codes. Not a validation pass: cold-plate channels need either a first cell at y+ < 0.5 or a better
omega wall treatment (next step).

## Momentum wall function (2026-11-29)

`SstOptions.wallFunction` (default on): wall-adjacent cells above y+ = 11.53 take OpenFOAM's
nutkWallFunction wall shear, mu_w = mu y+ kappa / ln(E y+) with y+ from k (`turbulence/sst.ts`
`wallViscosity`, applied through `FlowSolver.muWall` on CPU and GPU), k is zero-flux there, and the
wall-cell production uses that shear. Below y+ 11.53 the sublayer is resolved as before.

Same channel (Re 20 000, L = 240 h, 300 cells along), uniform wall-normal cells, 2500 SST updates:

| cells across h | first cell y+ | wall function | C_f vs Dean |
|---|---|---|---|
| 60 (stretched) | 2.4 | (inactive) | -12.0% |
| 12 | 13.6 | off | -17.4% |
| 12 | 13.6 | on | -9.6% (dp/dx; not converged at 1500 updates) |
| 6 | 29 | on | -12.7% |
| 4 | 46 | on | -11.3% |
| 4 | 46 | off | -66.7% |

With the wall function, C_f stays within ~1.5% of the y+ 2.4 resolved value from y+ 13 to 46, where
without it the error grows to -67%. Not yet explained: why both sit near -12% when the Python model
on a y+ ~ 0.2 grid gives -3.7%. Candidates are the sublayer resolution at y+ ~ 2 and the log-law
constants (E 9.8) against Dean's correlation. Not a validation pass for C_f.

## Near-wall omega: the g form (2026-12-02)

The -12% at y+ ~ 2 is a near-wall discretisation error of the omega equation, not the model. In the
viscous sublayer omega = 6 nu / (beta1 y^2): a linear difference between the pinned wall cell and the
next one overstates the diffusion flux ~1.8x, and beta omega^2 varies ~4x across the second cell, so
omega in cells 2-4 comes out too high (+46% at y+ 6), nu_t in the buffer layer 25-70% too low, and
the bulk velocity needs less wall shear. Feeding the fine-grid nu_t into the coarse-grid momentum
equation alone gives C_f within 2%; it is the k-omega near-wall solution.

`wall_form_1d.py` (1-D developed channel, same closure, first cell placed at a given y+, 5% growth up
to h/100; `wall_form_1d_2026-12-02.log`), C_f vs Dean:

| omega treatment | y+ 0.05 | 0.2 | 0.5 | 1 | 2 | 4 | 8 |
|---|---|---|---|---|---|---|---|
| omega equation, wall cell pinned (OpenFOAM, Python reference) | -1.5% | -3.4% | -6.3% | -9.4% | -11.8% | -6.9% | -9.9% |
| same, diffusion flux in psi = omega^-1/2 | -1.0% | -1.9% | -3.4% | -5.1% | -6.4% | -3.1% | -9.5% |
| omega = 60 nu / (beta1 d^2) on the wall face (Menter) | -1.4% | -3.1% | -5.7% | -8.3% | -9.9% | -4.2% | -13.4% |
| equation for g = omega^-1/2, g = 0 on the wall | -0.7% | -0.6% | -0.3% | +0.6% | +1.5% | +5.3% | -11.2% |
| **g equation, wall cell pinned to omegaWall^-1/2** | **-0.7%** | **-0.6%** | **-0.3%** | **+0.6%** | **+0.3%** | **+2.4%** | -8.0% |

g = omega^-1/2 (Kalitzin, Gould & Benton, AIAA 96-0327) is linear in the sublayer, so cell-centred
differences and quadrature are accurate there. Same continuum equations:
rho Dg/Dt = div(G grad g) + rho beta / (2g) + rho g^3 B- / 2 - 3 G |grad g|^2 / g - rho g^3 B+ / 2,
B+ = gamma GbyNu + max((1 - F1) CD, 0), B- = max(-(1 - F1) CD, 0). This is now the default
(`SstOptions.omegaForm: "g"`, CPU and GPU). The k = 0 versus zero-flux k wall condition makes no
difference (< 0.1%). The B- term is an explicit source ~ g^3 (the omega form has it as a Patankar
sink), which let a Picard update run away on a 6-cell channel early on; g may change by at most a
factor 2 per update (`G_RATIO`), inactive at convergence.

The converged resolved value (-0.7% vs Dean) is +3% vs DNS (Lee & Moser, Re_tau 544: C_f ~ 5.92e-3,
-3.6% vs Dean): that remaining gap is the SST model itself.

3-D (GPU SIMPLEC + GPU k-omega), same channel, 2500 updates:

| cells across h | first cell y+ | omega form, k-based wall function | g form, k-based wall function | **g form, Spalding wall function** |
|---|---|---|---|---|
| 60 (stretched 1.08) | 2.4 | -11.9% | +0.1% | **+0.2%** |
| 12 | 13.6 | -9.6% (2026-11-29) | -8.1% | +6.1% |
| 6 | 29 | -12.7% (2026-11-29) | -12.6% | **-2.6%** |
| 4 | 46 | -11.3% (2026-11-29) | -11.9% | **-6.4%** |

Logs `run_2026-12-02_{omega_ny60,g_kwf_ny*,g_spalding_ny*}.log`.

**Wall function.** With the g form the resolved grid is right, and the remaining wall-function error
came from the k-based wall shear (nutkWallFunction: u_tau = Cmu^1/4 sqrt k), which assumes log-layer
equilibrium k = u_tau^2 / sqrt(Cmu); SST's k in a channel peaks at ~2.7-3.0 u_tau^2, so the wall
shear came out 5-10% low. The default is now Spalding's law from the cell speed (OpenFOAM's
nutUSpaldingWallFunction; `turbulence/sst.ts` spaldingViscosity, `wallFunction: "spalding"`), which
is the laminar shear in the sublayer and the log law above, needs no k, and applies to every wall
cell. Worst case over y+ 2-46 is now 6.4% (was 12.6%). With OpenFOAM's E = 9.8 (B = 5.57) an exact
log law gives ~ -4% vs Dean (+1% vs DNS) on its own, so -2.6% and -6.4% at y+ 29 and 46 (+1.0% and
-2.9% vs DNS; 4 cells across h is also a coarse bulk) are about what the law of the wall allows.
The buffer-layer grid (y+ 13.6) is the worst, +6.1%: first cells at y+ 5-30 are the region every wall
treatment handles worst.

**Status: C_f validated** against Dean's correlation within 0.2% on a resolved wall grid (y+ ~ 2)
and within 6.5% with first cells from y+ 13 to 46.

## Turbulent heat transfer: heated channel, water (2026-12-05)

`run_heated.ts <Re_2h> <Pr> <ny> <beta>`: the same half channel (80 h long, symmetry at the centre
plane) over a 0.5 mm copper wall heated at uniform flux, through `solveChtGpu` with SST. Developed
Nu_Dh (Dh = 4h, both walls heated) at x/h 56 against Gnielinski. The correlation is for round pipes
and is good to about ±10%; symmetric parallel plates sit at or a little above it. Log `heated_2026-12-05.log`.

**What was wrong.** The coolant's conductivity was k + rho cp nu_t / Pr_t at the cell centre, also
across the wall cell's half towards the wall. On a wall-function grid that takes the log-layer nu_t
straight across the conductive sublayer. For water, where the sublayer holds most of the
temperature drop, Nu came out 2.9x Gnielinski at a first-cell y+ of 23 (729 against 255), and 25%
high for Pr 0.71. Every turbulent cold-plate run inherited that: the SST demo plate at 1 L/min had
R 70.4 mK/W, now 76.2.

**Thermal wall function** (`turbulence/sst.ts`; `thermalWallFunction`, on with the momentum wall function):
- The wall face of each wall cell conducts with Kader's (1981) temperature law of the wall. The
  law runs from the conductive sublayer to the log layer and was fitted for Pr 0.007-170; Fluent's
  enhanced wall treatment uses the same blend.
- Every cell within y+ 60 of a wall conducts with the slope of Kader's law, averaged over the cell
  (a wall cell: over its outer half). In the log layer that slope equals nu_t = kappa y+ nu with
  Pr_t 0.87, so it blends into the model's value between y+ 30 and 60.
- The velocity scale is the momentum wall shear's u_tau in the sublayer and buffer layer, and
  Cmu^1/4 sqrt k above y+ 11.5 (finite at impingement). k in the buffer layer is above its
  equilibrium value, so the k-based scale alone reads 1.5x high at y+ 7.
- Both are capped at the model's own k + rho cp nu_t / Pr_t. The wall laws assume a turbulent wall
  layer, and laminar regions (where SST has no nu_t) must conduct as laminar. Without the cap the
  0.3 L/min SST plate, which is laminar in its channels, gave R 116 instead of 140.

Pr 6, Nu_Dh against Gnielinski (first-cell y+ in brackets):

| Re_Dh | 6 cells | 12 cells | 100 cells, resolved |
|---|---|---|---|
| 10 000 | +10.8% (14) | +38.7% (7) | +5.3% (0.4) |
| 20 000 | -5.3% (25) | +9.5% (13) | -0.1% (0.8) |
| 40 000 | -7.7% (46) | -7.6% (23) | -3.2% (1.5) |
| 100 000 | -8.8% (103) | -8.9% (51) | -5.9% (3.3) |
| 200 000 | -8.7% (189) | -9.6% (94) | +11.6% (6.0, buffer) |

Pr 0.71, Re_Dh 40 000: -8.6% (12 cells), +1.3% (resolved). Before, 12 cells at Pr 6 and Re_Dh
40 000 gave +186%, and the resolved grid +12% (constant Pr_t 0.85 in the sublayer, now capped by
Kader there).

**Status: Nu validated** within 6% of Gnielinski on resolved grids (y+ <= 3.3, Re_Dh 10^4 to 10^5)
and within 11% with first cells from y+ 13 to 190. A first cell in the buffer layer at low Re (y+
6-7) is still 12-39% high. There the momentum side is off too: C_f is +31% at y+ 7, Re_2h 5000.
Keep the first cell below y+ 1-3 or above 12.

**Thermal defaults changed (2026-12-07): `thermalWallFunction: "auto"`, `prt: "kays"`.**

**What was wrong.** The Kader law is an equilibrium wall layer, and it was applied on resolved grids as well.
- In the round impinging jet (rung 20, `impinging_jet/`), the wall jet is non-equilibrium: its near-wall turbulence comes from the jet's shear layer.
- Capping the model's heat transport at Kader's slope put wall-jet Nu 16% below Baughn's data and below OpenFOAM's SST.
- With the cap off, the result was +2-5%.
- On this channel, though, the cap was what kept resolved grids right. Constant Pr_t 0.85 in the buffer layer over-predicts by 12% at both Pr 6 and Pr 0.71.

**What replaces it:**
- **"auto"** applies the thermal wall function only where the wall cell sits above the conductive sublayer: no cap at a wall-cell centre y+ of 2 or below, the full cap from y+ 5. Wall-function grids are unchanged.
- **Kays' (1994) local Pr_t** = 0.85 + 0.7 / Pe_t, with Pe_t = (nu_t / nu) Pr, handles the resolved sublayer. Pr_t rises where nu_t is small next to the wall. It needs no equilibrium assumption.

Nu_Dh vs Gnielinski on the same grids (`heated_thermal_options_2026-12-07.log`; first-cell y+ in brackets):

| Option | Pr 6, Re_Dh 20k (0.8) | 40k (1.5) | 100k (3.3) | Pr 0.71, 40k (1.5) | Pr 6, 40k, 12 cells (13) | 6 cells (27) |
|---|---|---|---|---|---|---|
| Kader everywhere, Pr_t 0.85 (old default) | -0.1% | -3.2% | -5.9% | +1.3% | +6.5% | -7.4% |
| auto, Pr_t 0.85 | +13.2% | +12.4% | -0.9% | +12.4% | +6.5% | -7.4% |
| **auto, Kays (new default)** | **+3.4%** | **+2.2%** | **-6.6%** | **+0.4%** | **+5.8%** | **-7.9%** |
| Kader everywhere, Kays | -2.5% | -3.5% | -10.3% | -1.8% | +5.8% | -7.9% |

The new default:
- On this equilibrium channel it is within 7% of Gnielinski, about as before.
- In the impinging jet's wall jet it is 5-9% low, instead of 16% low.

Effect elsewhere:
- Rung 17 (pin-fin endwall Nu_av, wall-function grid): unchanged at 35.2.
- SST demo plate: R 76.2 -> 77.9 mK/W at 1 L/min, and 140.0 -> 140.7 at 0.3 L/min.

**Two-layer momentum (opt-in, `nearWall: true`).** The same treatment for the momentum eddy
viscosity: the slope of Spalding's law within y+ 60, capped at SST's nu_t. It takes that C_f from
+31% to +11%. It is off by default, for two reasons:
- It moves the Re_2h 20 000 wall-function grids further from DNS: ny 12 goes +6.2 -> +9.5% and
  ny 6 goes -2.6 -> +4.7% vs Dean (ny 4: -6.4 -> -1.1%).
- On the 0.3 L/min SST demo plate the stepped flow stops settling once mu(T) varies.

**Start-up divergence (fixed).** SST started from nu_t = 0. The SIMPLEC iterations before the
first update were therefore a laminar solve at the full Re, and on coarse grids at Re 1e5 they
went to NaN before turbulence was ever applied. Whether a run survived came down to chance (the
under-relaxation): Re_2h 10 000 at ny 12 and 20 000 at ny 6 failed at one setting and passed at the
other. nu_t now starts at the inflow k / omega, as OpenFOAM initialises it. Converged answers are
unchanged to every printed digit.
