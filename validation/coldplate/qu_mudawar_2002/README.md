# Rung 13: Qu & Mudawar (2002) heated microchannel heat sink

Source: W. Qu, I. Mudawar, IJHMT 45 (2002) 2549-2565 (open PDF). Copper, 21 channels 231 x 713 um,
L = 44.764 mm, water at 15 C, 100 and 200 W/cm^2 on the planform. Model: the paper's unit cell
(`packages/physics/src/coldplate/cases/quMudawar2002.ts`), steady laminar CHT with mu(T), van Leer
deferred correction for momentum and energy, 94 x 20 x 38 cells (grid-converged: scale 1 -> 1.5 -> 2
moves TC values by <= 0.7 C). Solver run 2026-11-24, commit 1d52944, flow f64 CPU, energy GPU-assisted
(f64-refined). Energy closure 1e-11 in every case.

Data: `fig7.json` (24 thermocouple points digitized from Fig. 7, method and uncertainty inside). The
authors' own model curves were digitized from the same figure for a CFD-to-CFD check.
Full table: `comparison.json`. E = S - D, U_val = RSS of thermocouple (0.3), digitizing (0.4),
thermocouple position (0.2 mm in the copper gradient), slot depth (not given in the paper; 0-3 mm
sweep), flow rate (4%), power (0.5%) and numerical (grid) terms.

## Current result (2026-11-27, after the variable-viscosity momentum fix, commit 32f147d)

**Correction of 2026-11-26.** The section below ("Pressure drop and geometry sensitivity") concluded
that the paper's pressure data were 20-30% inconsistent with laminar theory. That was wrong on both
sides. (1) The solver's cross-stream viscous flux used each velocity node's own-row viscosity, which
is not conservative where mu varies; with heated water (mu halves between the bulk and the hot wall)
it overpredicted the channel pressure drop by ~30%. Fixed in 32f147d, with an exact test
(variable-viscosity Poiseuille, mu 5x across: the old scheme did not converge, 3.6% error at 32 cells;
the new one is second order). (2) The "textbook" check used the bulk viscosity; heated laminar liquid
flow needs the property correction f/f_iso ~ (mu_wall / mu_bulk)^0.58 (Deissler), ~0.72 here, which
takes the 864/200 value from 0.357 to ~0.257 bar.

Two grids (94 x 20 x 38, 188 x 40 x 76), Richardson p = 2 (`grid_study_2026-11-27.json`):

| Case | E at TC1-TC4 (C) | E / measured rise | channel dp (bar) | measured total dp (bar) |
|---|---|---|---|---|
| 100 W/cm^2, Re 226 | -1.6 -0.5 -1.7 -1.7 | -1 to -4% | 0.055 | 0.047 |
| 100 W/cm^2, Re 890 | +1.6 +2.9 +2.8 +2.2 | +6 to +10% | 0.336 | 0.306 |
| 100 W/cm^2, Re 1454 | +2.6 +4.1 +4.1 +3.8 | +12 to +17% | 0.630 | 0.699 |
| 200 W/cm^2, Re 442 | +3.2 +4.5 +3.4 +4.0 | +4 to +6% | 0.100 | 0.101 |
| 200 W/cm^2, Re 864 | +5.5 +7.0 +5.1 +5.9 | +8 to +13% | 0.256 | 0.263 |
| 200 W/cm^2, Re 1220 | +5.1 +6.4 +6.2 +6.9 | +10 to +13% | 0.413 | 0.456 |

**Pressure drop: consistent with the data.** The measured total exceeds the computed channel drop by
-0.03 to +0.07 bar, growing with the inlet dynamic pressure as the contraction/expansion losses
(not modelled; paper Eqs. 19-22) should (rho u_in^2 = 0.02 to 0.22 bar); the one outlier is Re 890,
measured 9% below the channel-only value.

**Temperatures: still not passed at Re >= 864.** The fix lowered the thermocouples by 0.5-1.5 C, and
the low-Re cases and Re 442/200 are within U_val; at Re >= 864 the model still overpredicts the rise
by 8-17%, growing with Re. With the hydraulics now confirmed, the open candidates are the ones listed
under the 2026-11-25 result (a device-level heat path the unit cell lacks, inlet-driven enhancement);
the geometry/flow-rate sweep below (done with the old momentum) still shows no single input moving
the TCs the right way at plausible tolerances.

## Earlier result (2026-11-25, commit b6333eb; superseded by the momentum fix)

Model as above plus water k(T); flow on the GPU (f32 SIMPLEC + f64 projection; identical TCs to the
f64 CPU flow to 0.01 C). Two grids, 94 x 20 x 38 and 188 x 40 x 76 (571k cells, 50-80 s per coupled
case); Richardson-extrapolated with p = 2 (`grid_study_2026-11-25.json`). Scale 1 -> 2 moves the TCs
by 0.35-0.54 C at 100 W/cm^2 and 0.7-0.94 C at 200 W/cm^2 (always downward).

| Case | E at TC1-TC4, extrapolated (C) | E / measured rise above T_in |
|---|---|---|
| 100 W/cm^2, Re 226 | -1.0 -0.1 -1.5 -1.5 | -2% |
| 100 W/cm^2, Re 890 | +2.2 +3.5 +3.3 +2.7 | +9 to +12% |
| 100 W/cm^2, Re 1454 | +3.1 +4.7 +4.6 +4.4 | +14 to +17% |
| 200 W/cm^2, Re 442 | +5.0 +5.8 +4.3 +4.7 | +5 to +9% |
| 200 W/cm^2, Re 864 | +7.2 +8.5 +6.5 +7.2 | +9 to +13% |
| 200 W/cm^2, Re 1220 | +6.7 +8.0 +7.8 +8.3 | +10 to +14% |

**Status: still not passed**, but the picture is now consistent across both heat fluxes: within
U_val at low Re; at Re >= 864 a 9-17% over-prediction of the temperature rise that grows with Re and
is the same fraction at 100 and 200 W/cm^2 (so it is not a property-variation effect). The authors'
own model shows the same trend. A Re-growing, flux-proportional excess points at the convective /
conduction resistance between the heater and the water in the real device being ~10-15% lower than
in the unit cell (e.g. heat spreading in the full block, or the thermocouple-to-channel distance),
not at the flow solution: grid, inlet/plenum, mu(T), k(T), entry physics and solver error are each
ruled out above. Without the device drawings, which the paper does not give, this cannot be closed
from public data; the record stays "not passed" with this diagnosis.

## Pressure drop and geometry sensitivity (2026-11-26; its pressure conclusion is RETRACTED, see the 2026-11-27 correction above)

Fig. 4(b) gives the measured total pressure drop (deep inlet plenum to deep outlet plenum) and the
authors' prediction at the same six conditions (`fig4b.json`). Three independent predictions of the
*channel* pressure drop alone (which excludes the contraction and expansion losses the measurement also
contains, so it is a lower bound on the measured total):

| Re / q | measured total | Shah & London, fRe 17.21 + K(inf) 1.18, mu at mean bulk T | this solver, channel only | authors' model, total |
|---|---|---|---|---|
| 226 / 100 | 0.047 | 0.069 | 0.068 | 0.065 |
| 442 / 200 | 0.101 | 0.139 | 0.137 | 0.131 |
| 864 / 200 | 0.263 | 0.357 | 0.340 | 0.297 |
| 890 / 100 | 0.306 | 0.414 | 0.396 | 0.375 |
| 1220 / 200 | 0.456 | 0.565 | 0.532 | 0.490 |
| 1454 / 100 | 0.699 | 0.759 | 0.721 | 0.740 |

The solver agrees with the textbook developing-laminar value to 2-6% (it includes mu(T) at the wall,
the hand calculation uses the bulk mean). The measured *total* is 28%, 27%, 26%, 23%, 14% and 3% below
even the channel-only lower bound at the six conditions, far outside the stated 4% flow and 3.5% pressure
uncertainties. No physical combination fits: a fit measured = c x channel + K x (rho u^2 / 2) needs c 0.38
and K 3.4; a fit c x channel + offset gives c 0.92 and offset -0.041 bar (rms 0.028 bar). An offset in
the difference of the two absolute transducers (3.5% of a ~1-2 bar absolute reading is 0.04-0.07 bar)
is the most plausible reading. The paper's statement that the pressure data agree with the model holds
only because the authors' model is itself low (its total is below the textbook channel-only value at
Re >= 864). Consequence: the pressure data cannot discriminate between hypotheses. They give no sign of
transition or inlet turbulence, which would raise dp above laminar, but given their own bias that is
weak evidence.

Geometry and flow-rate sensitivity (scale 1, `geom` option in the case: pitch and copper top fixed,
volumetric flow fixed at the measured value; `run_sensitivity.ts`, output `sensitivity_2026-11-26.log`):

| Change | dp_ch | TC shift, Re 226 / 100 | TC shift, Re 1454 / 100 | TC shift, Re 864 / 200 |
|---|---|---|---|---|
| width +10% (+23 um) | -21 to -23% | +1.9 to +2.4 C | +0.9 to +1.6 | +2.1 to +3.4 |
| depth +5% (+36 um) | -6% | -0.9 to -1.1 | -0.4 to -0.7 | -1.0 to -1.6 |
| depth +10% (+71 um) | -11 to -13% | -1.8 to -2.1 | -0.8 to -1.4 | -1.9 to -3.1 |
| flow -4% | -5% | +0.6 to +1.5 | +0.3 to +0.4 | +0.6 to +1.1 |
| flow +4% | +5% | -0.6 to -1.4 | -0.3 to -0.4 | -0.6 to -1.0 |

Wider channels lower dp but warm the thermocouples; deeper channels cool them, but most at low Re,
where the model already matches. A width + depth change that matches the low-Re pressure drop leaves
the TCs nearly unchanged. Flow rate within its 4% uncertainty moves the TCs by at most 1.5 C. None of
the stated geometric or flow inputs, at plausible tolerances, produces the Re-growing temperature
excess.

**Status at the time (retracted 2026-11-27): inconclusive (data inconsistent at the 20-30% level), not passed.** The thermal gap (+9 to
+17% of the rise at Re >= 864) is smaller than the demonstrated inconsistency between this paper's
pressure data and laminar theory for its stated geometry. The solver itself is pinned by textbook
pressure drop, rungs 1-8 and the grid study. Two candidates remain open, and neither can be tested
from public information: an unreported device difference, and inlet-driven enhancement that the
pressure data neither confirm nor exclude. This rung is closed as a sanity check (within ~20% on
thermocouple rise and pressure drop). Tighter validation needs a dataset with complete geometry.

## Earlier result (2026-11-24, before k(T); kept for the record)

| Case | E at TC1-TC4 (C) | U_val (C) | Authors' model E (C) |
|---|---|---|---|
| 100 W/cm^2, Re 226 | +0.5 +1.9 +1.0 +1.3 | 1.4-1.8 | -0.5 +1.9 +1.5 +2.5 |
| 100 W/cm^2, Re 890 | +2.9 +4.5 +4.5 +4.1 | 1.2-1.3 | +1.8 +4.2 +4.4 +4.1 |
| 100 W/cm^2, Re 1454 | +3.7 +5.5 +5.6 +5.5 | 1.1-1.2 | +1.4 +4.0 +4.6 +4.9 |
| 200 W/cm^2, Re 442 | +7.9 +9.6 +9.1 +10.1 | 2.3-2.8 | -0.4 +3.4 +3.3 +4.7 |
| 200 W/cm^2, Re 864 | +9.2 +11.2 +9.9 +11.1 | 2.1-2.5 | +1.2 +5.3 +5.4 +6.3 |
| 200 W/cm^2, Re 1220 | +8.4 +10.3 +10.7 +11.6 | 2.1-2.4 | +1.3 +4.8 +6.1 +7.9 |

**Status: not passed.** Agreement within U_val only at Re 226 (3 of 4 points; TC2 +1.9 vs 1.5, where
the authors' model is also +1.9). At 100 W/cm^2 and Re >= 890 this solver and the authors' model agree
with each other to ~1-2 C at TC2-4 and both over-predict the measured temperature rise by 10-23%: a
shared model-form gap, not a solver error. At 200 W/cm^2 this solver is a further 4-8 C above the
authors' model, which is closer to the data; this solver is linear in heat flux (TC rise ratio 1.97
for 2x flux at Re 442) while the authors' model is sub-linear (~1.8-1.9) and the data lie between.

Ruled out: grid resolution (converged), energy-solver error (CPU and GPU paths agree to 1e-7 K),
basic thermal-entry physics (rung 4, Graetz, within 1%), entrance/outlet pressure (rung 6 after the
outlet fix), viscosity coupling (active: freezing mu raises TC by 2-4 C).

Open candidates, in order of what to test next:
1. Water k(T) -- TESTED (commit after 111cbce; `water15k`, IAPWS fit): TC change Re 226/100: -1.0 -1.4
   -1.8 -2.0 (now -0.4 +0.6 -0.8 -0.8 vs data: all four inside U_val); Re 1454/100: -0.2 -0.3 -0.4
   -0.5; Re 442/200: -1.9 -2.8 -3.6 -4.2; Re 864/200: -1.1 -1.7 -2.3 -2.8. Real and kept as the default
   for water, but it closes only about a third of the 200 W/cm^2 gap and little at high Re.
2. Inlet condition -- TESTED 2026-11-25, ruled out. `plenum: {up, down}` in the case adds shallow
   plenums (fluid slabs of the channel's depth across the full unit-cell width, 3 mm each side, over
   a G-7 floor), so the abrupt contraction at the blunt fin leading edges, the separation behind it
   and the expansion are resolved. TC change vs the same case without plenums (both with k(T)):
   Re 226/100: +0.07 0.00 -0.04 -0.15; Re 1454/100: -0.04 -0.05 -0.04 -0.16; Re 864/200: +0.19
   +0.04 -0.04 -0.28 C. The inlet flow structure does not reach the thermocouples through 2.5 mm of
   copper; it is not the gap. (The plenum is not dimensioned in the paper; a deeper plenum would add
   a contraction in z as well, but the mechanism is the same and the effect this small.)
3. Slot geometry and thermocouple placement (not fully specified in the paper).
4. The authors' numerical scheme (2002 SIMPLE, scheme not stated) may carry numerical diffusion that
   rises with Re; their model is therefore a check, not a reference.
