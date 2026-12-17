# Manufacturing: FDM record

Source-reading status: FT = full text read by a research agent, ABS = abstract only, MEM = from memory. None of the papers were read by the author of this file; DOIs and numbers come from that survey (2026-11-29).

## Code
`packages/physics/src/manufacturing/program.ts` (process-independent), `fdm/` (gcode, motion, beads, deposit, thermal), `src/solid/voxel.ts` (anisotropic elasticity). Reuses `coldplate/{grid,conduction,pcg,mg}`. All CPU, f64.

## Decisions
| Choice | Reason | Source |
|---|---|---|
| Voxel activation, convection + radiation on evolving faces | published, experimentally compared | Luberto 2023 10.1089/3dp.2022.0282 FT; Ramos 2023 10.1016/j.jmapro.2023.03.030 FT |
| Deposit temperature is not the set point, and how far below is unknown | Published PLA exit drops at 7.5 mm^3/s, 210 C: 8 K (Zhang 2021, IR), 27 K (Badarinath 2022, IR), 46 K (Hutchinson 2024, CFD). Ramos 2023's 175 C is a thermocouple under the new road (a contact reading), not the extrudate | `fdm/melt.ts`: `deposit(..., { melt })`, default the set point. See "Deposit temperature" below |
| h is calibrated once, then held | published values span 1-75 W/m2K | survey |
| Planner and bead formulas reimplemented | slicers and firmware are GPL/AGPL: formats and formulas only | -- |
| T4F3: equations only | paper CC BY 4.0 (10.1007/s40964-022-00271-0); no public source or licence found | survey |

## Assumptions
Constant k and cp; a voxel's polymer arrives at its first deposit; stair-step surface area (`areaFactor`); stadium beads; no pressure advance, input shaping, homing or heat-up time.

## Verification (exact solutions): `test/manufacturing`, `test/solid`

## Slicer comparison (PrusaSlicer files from xyz-tools/gcode-preview, MIT repo, not vendored)
Print time +0.9 to +3.3 % against the slicer's estimate, always long, cause not isolated.

## GPU elasticity: `src/solid/gpuVoxel.ts`
Same assembly as the CPU reference; f32 CG inside f64 refinement; CG vector kernels imported from `coldplate/gpuConduction.ts` (exports added there, code unchanged). Plain block-Jacobi f32 CG DIVERGED on an 80 x 12 x 4.8 mm cantilever at 0.3 mm (6000 iterations, residual growing); the rigid-body block coarse space plus difference-form operator takes about 150. Tests (`npm run test:gpu:solid`): displacement against CPU f64 to 1e-6 (observed 1e-9), a slender beam included. A small relative residual is not a small error on a slender part: the old solver showed 1.07 N/mm for a beam that is 1.91. With the new one, stiffness is the same to 4 decimals from tol 1e-4 to 1e-8. Grid, 0.3 -> 0.2 -> 0.15 mm: 1.976 / 1.940 / 1.964 (solid lengthwise; beam theory 1.944), 1.620 / 1.531 / 1.585 (40 % infill +-45): 3-6 %, not monotone.
128k voxels 1.5 s, 1.4M voxels 15 s (RTX 5000 Ada, CPU assembly included).

## Demo: `apps/print` (`npm run dev:print`)
Six coupon programs (`fdm/coupon.ts`, ours) or dropped-in G-code; design / program / as printed; time scrub; stress, displacement; ranking under six scenarios (weld stiffness 0.5-1, printed thickness +-8 % with plastic conserved, spread taken from the FDMProperties coupons: post hoc) plus a 6 % grid margin. Pairs are called only if the order survives all. Only prints with the same outer size are compared. Not yet: STL import, thermal view, export, feasibility profiles in the page, published hosting.

## Validation
### Coogan & Kazmer HIPS bonds (10.17632/z3yfkxvkz5.2, CC BY 4.0): `validation/fdm/coogan_bond.py`
Models, calibration condition and scores fixed before reading outcomes; one calibration condition, 13 held out, 2 dropped because the survey had quoted them. Script sha256 at first run 2384e02e....
- Bond width from the ideal slicer bead (w-h): rel RMS 37 %, bias -36 %, rho +0.82. Ranks conditions, badly low in size. A constant beats it in RMS (16 %). FAILED.
- Strength = s0 x measured bond / w: rel RMS 34 % against 36 % for a constant. FAILED: contact alone does not predict strength.
- Why (read after scoring, so a hypothesis): at one speed (1000 mm/min; conditions 7 and 14), bond width barely changes from 250 to 180 C (0.401 -> 0.378 mm) while strength falls 14.96 -> 2.79 MPa. Condition 14's reported spread is 0.00, so it may be one specimen. At 250 C and up, contact-only is within about 7 % RMS against 14 % for a constant (8 conditions, post hoc).
- Consequence: healing cannot be a small correction on contact. A weld model with thermal history is required, and its material data for this HIPS is not in hand.
### Weld strength from thermal history: Coogan & Kazmer again (2026-12-01): `validation/fdm/coogan_healing.py`, `src/manufacturing/fdm/weld.ts`
NOT BLIND: every strength had been printed by `coogan_bond.py` before this model was written. Model and protocol are in the script's header, hashed (`coogan_healing_frozen.sha256`; first line as first run; the later lines add a grid-refinement switch and the export to the TS chain, no change to the model).
- Physics: non-isothermal reptation healing, D = min(1, (integral of dt / t_r(T))^(1/4)), polystyrene WLF (C1 13.7, C2 50 K, Tg 100 C). Strength = s_inf x measured bond / w x D. Interface history from a 2D section of the single-road wall (the in-line melt temperature lands every P/v on a wall standing on the 80 C bed, enclosure air measured; contact only across the measured bond width). The data's `Tbuild` is the bed (Coogan's J. Rheology paper: bed 80 C, matching Tbuild); the previous layer's temperature is modelled.
- Two numbers calibrated (s_inf and t_r(200 C), on conditions 1 and 12); 12 held out.

| Model | Held-out rel RMS | rho |
|---|---|---|
| constant | 35 % | -- |
| contact only (measured bond) | 32 % | 0.83 |
| contact x healing | **9.9 %** | **0.94** |

- Robust to what is not known: box perimeter 100 / 200 / 400 mm and h 10 / 30 W/m2K all give 9.9-10.1 %. Converged: 4, 8, 16 cells per layer give the same t_r and predictions.
- Holds the collapse: 180 C predicted 3.2 MPa against 2.8 measured (contact only: 14.7); 190 C 6.3 against 8.6.
- Misses: 225 C at 1000 mm/min, predicted fully healed (15.3) against 13.1; and the seen 200 C, w 0.35 condition, 7.2 against 2.2 (thin roads at low temperature are weaker than this predicts).
- t_r(200 C) comes out 0.1-6 ms depending on the perimeter assumed, far below HIPS's reptation time (order 0.1 s from viscosity over plateau modulus). It is an effective constant: interfaces in the model peak near 130 C at the 200 C conditions, and WLF carried from there to 200 C sets the scale. Not a material property; it transfers only through the same landing model.
- The product chain (`weld.ts`): a converged 1D landing model (road at melt on its substrate, 32 cells per road height, verified against the isothermal and equal-half-space solutions) given the substrate temperature from the 2D model reproduces it: t_r 0.573 ms against 0.533, predictions within 0.01 MPa, held-out 9.9 % (`packages/physics/scripts/coogan-healing.test.ts`, `coogan_heal_calibrated.json`). In a part, `solveThermal` records each bead-to-bead face's substrate temperature when the second bead lands (`landing`), `healField` reads the landing model off a table, and `breakField(..., { heal })` scales each element's between-bead and between-layer strength by D and their fracture energy by D^2.
- PLA (`PLA_HEAL`) is by corresponding states from HIPS (same t_r at the same T - Tg). Not calibrated on PLA, and on a part it says nothing: the standing hook (`apps/print/scripts/heal-run.test.ts`, 0.3 mm voxels, 15.5 min print) heals every one of its 158k layer welds fully at 190, 210 and 230 C with the fan, and at 210 C without it (landing on 64-109 C), so all four break at the same 142 N. PLA is printed 130-170 K above its Tg against HIPS's 80-150, and PLA prints are known to lose z-strength at low nozzle temperature, so corresponding states is wrong for PLA, not the part. Not used by the pages until PLA is calibrated. Wanted: a PLA data set with interlayer strength and nozzle temperature or layer time varied, with replicates (Sci Rep 13:6800 was checked: one print per run, normalized strengths only, no interlayer test). The part-scale thermal solve now runs on the GPU (next section).

### Print thermal on the GPU

`fdm/gpuThermal.ts`, `solveThermalGpu`: the same discretization as `solveThermal` step for step, in f32, the whole time loop on the GPU. Two choices make it fast:

- **Only printed cells are solved.** Cells are stored in deposit order, so the cells present at a step are a prefix of the arrays, and neighbours come from an index table. On the hook the solve ends at 200k cells of a 777k grid.
- **No reductions or readbacks inside the loop.** Each step's system is solved by Chebyshev-accelerated Jacobi with a fixed iteration count. The count comes from a bound on the Jacobi spectral radius, rho <= max over cells of sum g / (sum g + C/dt + bed); the operator is symmetric, so K iterations leave at most 1/T_K(1/rho) of the warm start's error. At the hook's dt = 1 s, rho is 0.92 and K is 30 for tol 1e-5. A step is then 1 + K dispatches.

A first version used Jacobi-preconditioned CG with GPU-side scalars and a convergence flag. It took 16-20 s on the hook, dominated by about 100k dispatches (four per iteration, plus encoded no-ops); it measured on GPUs shared with other jobs. Chebyshev took 0.26-0.31 s on the same shared GPUs.

| Hook, 15.5 min print, dt 1 s | Time | Landing temperatures vs CPU (157,968 faces) |
|---|---|---|
| `solveThermal` (CPU, f64, SGS-PCG to 1e-10) | 342 s | reference |
| `solveThermalGpu` | 0.26-0.31 s (4.7-5.2 s when the shared GPU was saturated) | max 0.0009 K, mean 0.0003 K; final field max 0.0009 K |

- Tests (`npm run test:gpu:manufacturing`): a two-road block with partial voxels, a hole, the bed, radiation and a fan step. It checks the active set, the final field, peaks and every landing temperature against the CPU to 1e-4 K, and that a tighter tol moves closer to the CPU.
- Not ported: the CPU reference's energy audit and the `interfaceRate` integral.
- The healing tables also got faster. `landing` takes `Jmax` and stops once J passes it; `healField` passes 16 t_r, past which D is 1 anyway. A table dropped from 0.3-1.0 s to 22-95 ms with identical D on PLA and HIPS at 190-230 C (`healField` on the hook went from 1.0 s to under 0.1 s).
- The healing chain on the hook is now reconstruct 0.8 s + thermal 0.3 s + heal under 0.1 s, then the breaks (`apps/print/scripts/heal-run.test.ts`; `apps/print/scripts/thermal-prof.test.ts` times either solver and compares landings with a saved CPU run).
### Deposit temperature (2026-12-03): `fdm/melt.ts`, `validation/fdm/coogan_melt_posthoc.py`
The plastic leaves the nozzle below the set point, more so at high flow. Published PLA values at 7.5 mm^3/s and 210 C (the hook's flow): Zhang 2021 (10.1089/3dp.2020.0339, E3D v6, 1 mm nozzle, IR on the fresh road) 8 K; Badarinath 2022 (10.3390/ma15020618, IR below a 0.6 mm nozzle, response surface) 27 K, of which about 23 K is there at any flow; Hutchinson 2024 (10.1007/s42452-024-05884-4, CFD of an E3D v6 validated against IR) 46 K, from 6 K at 2 mm^3/s. Ramos 2023's 175 C is a thermocouple under the new road: a contact reading, not the extrudate. Seppala 2016 (ABS, IR) has the fresh road about 25 K below a 230 C set point at 100 mm/s.

- `deposit(b, g, { melt })` / `reconstruct(..., { melt })` take the drop at each bead's own flow (volume over duration). Default the set point; the three sources as `ZHANG21`, `BADARINATH22`, `HUTCHINSON24`, each flat outside its flow range.
- The level does not matter, the slope does. Coogan & Kazmer's in-line melt reading is within 3 K of set at 2-8 mm^3/s (it reads the wall). Recalibrating the HIPS healing with each model in place of that reading moves t_r(200 C) from 5.4e-4 s to 5.0e-4 (Zhang), 1.9e-5 (Badarinath), 2.7e-4 (Hutchinson), and the held-out score stays 9.9 / 9.9 / 10.6 / 10.0 %: the data cannot tell them apart (the fast conditions are at 225-250 C, which heal anyway), and t_r absorbs any constant offset. A melt model and its t_r go together.
- On the hook (HIPS healing, 230 C, fan, t_r recalibrated per model; `apps/print/scripts/heal-run.test.ts` MELT, TREF_SCALE): set point 140 N, Zhang 136 N, Badarinath 138 N, Hutchinson 58 N (median layer D 1.00 / 1.00 / 1.00 / 0.49). The hook prints at 3.5x the calibration's slowest flow, so a steep drop with flow halves it. With PLA_HEAL every weld heals whatever the model.
- So: two IR measurements say the drop barely grows with flow; a CFD says it grows 8x from 2 to 8 mm^3/s on a hot end that also under-extruded 40 % there. Set point stays the default. Settling it needs the exit temperature at a few flows on the hot end in question: one thermocouple or IR spot, the first measurement a printer should make.

### Bead shape and voids (2026-12-03): `fdm/section.ts`, `scripts/section-validate.test.ts`
A 2D cross-section of parallel roads at D/80: each road keeps its G-code area, lands on the mean height of the layers below under the nozzle, takes Serdeczny 2018's bead height for that gap (Fig. 9, figure-read) as a stadium, and plastic landing on plastic flows to the nearest empty space, lowest first, never above the nozzle face. Literature: `docs/notes/bead-shape-literature.md`. Nothing fitted, but the height table (their CFD, not their measured single strands) and the spill rule were chosen after comparing four variants with these numbers.

| Case (D = 0.4 mm, A = nozzle area) | measured voids | commanded stadium | this (CFD heights) | this (measured heights) |
|---|---|---|---|---|
| Serdeczny 2019, t/D 1, s/D 1, aligned | 0.15 +- 0.03 | 0.22 | 0.09 | 0.04 |
| t/D 0.8, s/D 1.2, aligned | 0.10 +- 0.02 | 0.18 | 0.18 | 0.14 |
| t/D 1, s/D 1, skewed | 0.06 +- 0.01 | 0.22 | 0.06 | 0.02 |
| t/D 1, s/D 1.15, skewed | 0.11 +- 0.03 | 0.32 | 0.10 | 0.07 |
| FDMProperties test 1 (ABS, 0.4 mm) | 0.22; 1.71-1.82 mm thick | 0.22; 2.00 mm | 0.09; 1.74 mm | 0.04; 1.63 mm |
| FDMProperties test 2 (0.36 mm) | 0.09; 2.19-2.46 mm | 0.10; 2.16 mm | 0.03; 2.15 mm | 0.00; 2.10 mm |

- RMS void error over the five consistent cases: commanded 0.125, this 0.054. Both skewed cases are within the measured error, and the commanded stadium misses them by 3-5 times (it cannot nest roads). The aligned cases are off by -0.06 and +0.08.
- Thickness: the stack falls behind the nozzle (layer pitch 0.75-0.89 D against 1 commanded), which is what the coupons show (A: 1.75 mm against 2.00).
- FDMProperties test 1 is internally inconsistent by volume: 22 % voids at 5 x 0.1257 mm^2 per 0.4 mm needs 2.01 mm, and the coupons measure 1.71-1.82. No model that keeps the plastic can match both; this one matches the thickness.
- Single strands measured on a bed are 0.75-0.8 D tall; stacked at that height, volume leaves almost no voids. Serdeczny's CFD (0.9 D) matched their stacked porosities, so in a stack roads stay taller than on the bed. A measured bead height on our printer would settle which.
- Bond lengths from the grid are not reliable yet (redistributed cells fragment the interfaces, values above 1), so FDMProperties b3 (0.36 / 0.59) is not scored.
- Not wired into `deposit.ts` (its voxel is one layer tall). Next: give the deposit the section's layer pitch and voids per print setting (`stiffnessField`'s `stretch` and void fraction), then re-score the FDMProperties moduli post hoc.

### PLA welds: Orellana-Barrasa 2025 single joints (2026-12-03): `scripts/orellana-pla.test.ts`
One 4043D road crossing one road on the bed (10.3390/polym17233106, CC BY; Table 3: 16 nozzle x measured-bed conditions, n 12-60). Landing: road on a road on the bed (`landing`'s new `depth`), single road, 0.2 mm layers assumed, fan off and on. Protocol fixed first: calibrate on the 180 C nozzle rows, predict 190/30, 190/45, 200/30, 210/30; the five rows where no joint broke should come out >= 47 MPa.

| Model | tRef | held-out RMS | no-break rows >= 47 |
|---|---|---|---|
| constant (180 C mean, 41 MPa) | -- | 7.5 % | 0/5 |
| published rheology, nothing fitted (Dorgan WLF 11.9/44.9, 0.02 s at 195 C) | 0.02 s | 42 % | 0/5 |
| Dorgan WLF, tRef fitted | 7e-4 s at 195 C | 7.1-7.3 % | 0/5 |
| HIPS WLF by corresponding states, tRef fitted | 1e-3 s at 160 C | 5.4 % | 0/5 |

- FAILED: no healing model beats a constant by more than noise, and none predicts the joints that never broke.
- Why, model-free: strength is not a monotone function of the healing integral J. 200 C nozzle on a 30 C bed: J 6.5e-4, 46 MPa; 180 C on a 90 C bed: J 5.6e-3, 43 MPa. Fitting S = c J^n on the 180 C row gives n = 0.045 and 12.8 % held out (post hoc).
- With the physical reptation time the interface on a cold bed (peak 105 C, 0.7 s above Tg) heals only partly (D 0.3), so "PLA heals everything" is not right on cold substrates, but the measured rise with bed temperature (33 -> 47 MPa) is far gentler than diffusion predicts, and the nozzle effect far stronger.
- Reading: in these joints, nozzle temperature acts mainly through contact formation (viscosity at landing: how far the road wets and squeezes into the one below), not through interdiffusion. This matches Moetazedian 2021 (bulk strength on the measured bond area). The ATS is censored (only joints that broke first), which flattens the top, but cannot reverse the 200/30 vs 180/90 order.
- Consequence: PLA_HEAL stays out of the pages. The next physics is a contact-width model driven by melt viscosity (Coogan & Kazmer 2019 intimate contact, paywalled), and the cheapest decisive measurement is the joint width beside the strength, on our printer.

### FDMProperties ABS coupons, tensile modulus (hackaday.io/project/12439; no licence found, so not vendored)
G-code -> deposit -> Rodriguez lamina -> voxel FE of the clamped coupon. `packages/physics/scripts/fdmproperties-predict.ts`, `validation/fdm/fdmproperties_{score,posthoc}.py`, frozen hashes and predictions beside them. Chord modulus 0.05-0.25 % strain, unannealed, scale calibrated on A (0 deg), D G N45 N60 N90 held out; 3 coupons each (N90: 5). Seen before freezing: 10 deg like 0 deg, annealing leaves modulus alone, void fractions 0.22 / 0.09.

| Model (frozen) | Held-out RMS | Pairs in order (of 10 separated by > 2 SE) |
|---|---|---|
| constant | 80 % | none (no ranking) |
| mass only | 84 % | 7 |
| closed-form Rodriguez | 45 % | 8 |
| same, G12 as printed | 44 % | 7 |
| full pipeline | 45 % | 8 |
| full pipeline, G12 as printed | 43 % | 7 |

- FAILED in size, and one pair better than mass only is not evidence of ranking (pairs are not independent). The full pipeline matches the closed form, as it should for a uniform coupon; it adds nothing here.
- Worst: 90 deg at zero air gap, +86 %. Both misordered pairs compare A with the 0.36 mm series.
- Post hoc (hypotheses): printed geometry is not the commanded geometry. A is 1.75 mm thick against 2.00 commanded; N90 and N60 are 2.35 and 2.36 against 2.16, N45 2.19. Closed form on the measured envelope: errors +8, +67, -2, -15, -12 % (D, G, N45, N60, N90), and microscopy voids give +19, +88, +6, +4, +9 %. The 90 deg zero-gap error survives both, which is what poor bonding between barely touching beads would look like.
- Consequence: as-manufactured thickness must be measured or modelled (it changes calibration and voids), and perfect bonding is wrong at zero gap. The report's own section 5.1 says zero gap printed inconsistently.
### Next candidates
Ramos PLA thermocouples (digitise), Adisa PC (10.1002/pen.26495) weld/strength, Armillotta ABS warpage (10.1016/j.rcim.2017.09.007, tabulated), Serdeczny beads and porosity (10.1016/j.addma.2018.09.022, 2019.05.024).

## Breaking a part
`solid/gpuFracture.ts`: explicit dynamics, one-point hexes, St Venant-Kirchhoff, hourglass control, three crack planes per element (across the bead, between beads, between layers), linear softening with the crack-band scaling. No earlier fracture or explicit solid solver existed in StoneLab to reuse. 1.0 G element-steps/s on an RTX 5000 Ada; a 50k-element hook takes 2-5 s. `fdm/failure.ts` builds the part from a deposit, `fdm/slice.ts` makes G-code from an implicit shape, `apps/print/break.html` shows it.

Checks (`test/solid/gpu/fracture.test.ts`): rigid rotation stress free; cantilever within 2 % / 1.3 % of Timoshenko at 4 / 8 elements deep; strength within 1 %, fracture energy within 2 % and the same at two grids; off-axis strength on the criterion.

- **Load introduction.** Nodes driven directly are a bonded corner and tear out at a load that falls with the grid (solid hook 444 N at 0.6 mm cells, 295 N at 0.3 mm). Pads there do not crack (`breakModel`'s `pad`). A pin driven through two rows of nodes stops the saddle turning and carries 737 N where one row carries 391-415 N; beam theory for the shank gives first cracking near 390-465 N.
- **Speed.** Hook peak load moves 1-2 % between 0.5x and 0.05x of 1.2 mm/ms.
- **Grid.** Programs shown: 0.6 against 0.3 mm in-plane cells differ by up to 13 % at weld 0.6; 207 re-runs of search candidates differ by 7 % (median), 19 % (90th percentile), 48 % at worst (sparse infill, one skin). Anything closer than 15 % is not called, and search claims need both grids.

**FDMProperties ABS strength** (`validation/fdm/fdmproperties_strength*`; predictions, script and solver hashed before any breaking stress was read; afterwards one division by zero in the closed-form baseline was guarded, nothing else). Scale calibrated on A (0 deg), weld ratio on G (90 deg, same voids); D, N45, N60, N90 held out. Held-out RMS error: constant 48 %, mass 77 %, closed-form criterion 52 %, fracture 51 %. Resolved pairs in order: constant 0/12, mass 6/12, closed 12/12, fracture 12/12. So the order is right, the strengths are 18-62 % low, and on uniform bars the solver adds nothing over the closed form. Why (post hoc): weld 0.25 fitted at 21 % voids; the 2-3 % void series need about 0.6. One weld strength does not transfer between overlaps; a contact model is the next physics.

**Search** (`apps/print/scripts/break-store.test.ts`): 200 hook programs x 3 weld strengths, the 69 near the front re-run on the finer grid. The coarse winner (3 walls, 33 %, one skin: 285 N against 226 N for the same plastic) did not clear 15 % on both grids; no candidate is called better than 2 walls / 33 % at equal plastic.

## Designing a part with the print in the loop
`solid/topopt.ts` (cone filter, projection, Langelaar build filter, SIMP; stiffness, a print-frame crack index, or both; MMA; adjoint derivatives checked against differences), `solid/gpuTopo.ts` (its solver: geometric multigrid CG on the GPU, 40-58 ms where the general `gpuVoxel.ts` takes about 430 ms on 80 x 40 x 12), `apps/print/src/design/` (cases, judge, loop, page `design.html`). Crushing (70 MPa per axis, then 5 % stiffness) was added to `gpuFracture.ts` for this: without it an optimizer thins whatever is pushed, for free.

Cases: a bracket box with symmetric mounts (a standard SIMP bracket layout at half size), 18 g of PLA, pin pulled along the wall, or along it and sideways; and a bridge: the same box standing on two feet (one slides, both turn, neither lifts), pushed straight down at the top. Loop: grow, slice to 18 g, rebuild from the G-code, break at weld 0.4/0.6/0.8, raise the crack-index weight where the print cracked, 12 more steps. The optimizer sees where it cracked, never the load. 13 rounds; best score re-run at half the in-plane cell. Runs: `scripts/design-{run,loop,eval}.test.ts`, `design-pack.mjs`.

Ranges over three weld strengths and two grids:

| | bridge | shelf | knocked sideways |
|---|---|---|---|
| stiffest shape: flat +-55 over standing +-45 | +41..98 % | +52..124 % | +29..94 % |
| loop's shape over stiffest, both flat +-55 | +16..27 % | +7..17 % | -10..+36 % |
| loop that breaks the print over loop that breaks solid plastic | +5..35 % | +5..21 % | -6..+31 % |

The first clears 15 % everywhere; the second only on the bridge (4 walls there, 2 on the others: best of 24 flat programs each). The bridge breaks by its tie snapping in tension (crush limit on or off makes no difference). Pads must not crush either: until they were exempt, the feet crushed under their line of contact and the bridge came out 22 % lower on the fine grid; the shelf and sideways runs, made before that fix, move by under 1 % with it (checked at 0.4/0.6/0.8, coarse). Also found: a linear crack-index objective alone is no better than stiffness (shelf 4.4 against 5.7 kN); all-wall fills broke near half the load of two walls with +-45 fill on the shelf (3.1 against 5.7 kN), from gaps where walls meet; the loop is noisy round to round (about 10 %), so its best is partly luck. The asymmetric bracket case is not shown: the optimizer abandons one mount, which a connectivity rule would reject; a connectivity requirement is the next step. Page shapes are rounded to 64 levels; live breaks differ from stored ones by 1-2 % (shelf) and 9 % (sideways winner).

### The page: own bracket, force, live stages, saved runs (2026-12-01)
Force direction, place and feet are settings; "Your own" also sets height (30-60 mm), thickness (10-20), feet, plastic and floor/wall (`setBox`), and the live loop designs for it. Live view: shape with strokes along the larger in-plane principal stress of the optimizer's last solve, print replayed bead by bead, break. Saved runs (`src/design/store.ts`): the artifact's database on claude.ai, or Cloudflare KV on https://iph.so/bracket (Worker `stonelab-bracket`, `apps/print/site/`; public, unlinked, noindex; deployed 2026-12-01). Read them all with `scripts/bracket-runs.mjs`. Shapes are saved at 64 levels, so a reopened run is re-sliced and can break up to ~10 % away from its number.

## Shape then print, or both together? (2026-12-02)
`apps/print/scripts/coopt.test.ts` (arms), `coopt-surrogates.test.ts` (cheap predictors), `coopt-report.mjs` (tables); data in `~/runs/print/coopt-2026-12-01/` (`report.md` has every table). 18 g, judged at weld 0.4/0.6/0.8; budget counted in printed judges. Programs: flat or standing x 1/2/4 walls x +-45, 0/90, +-55, solid fill (18).

Arms: **seq** stiffest shape in plain plastic, then best of 18 programs (18 judges); **solid-seq** the shape loop judged on unprinted plastic, then best of 18; **model-flat/-standing** the print-frame gradient shapes, best of 18; **ps** seq's program fixed, 18 loop rounds where the print cracked (36); **joint** the same loop, at rounds 4/8/12 the current program and two more from seq's ranking are printed and the best kept, 12 rounds (36). ps and joint twice each (seed 1: free densities perturbed +-5 %).

Ranges over three welds and two grids (called only if all six clear 15 %):

| | bridge | shelf | knocked sideways |
|---|---|---|---|
| joint over ps (seeds 0 / 1) | -12..+3 / -2..+7 % | 0..0 / 0..+1 % | -23..+14 / -21..+11 % |
| ps over seq | +8..22 / +5..24 % | +13..21 / +13..22 % | -4..+39 / +2..68 % |
| solid-seq over seq | +4..13 % | -11..-3 % | -7..+28 % |
| model-flat over seq | -10..+11 % | -11..-4 % | +14..15 % |

Nothing is called. Over all 8 shapes x 18 programs, log break load splits into program 77-96 %, shape 1-6 %, interaction 2-17 % (rms 5-10 %, about the loop's round-to-round noise). Every shape's best program is flat (flat beats standing by 1.5-1.8x on every shape); seq's program, kept for every later shape, costs 0-5 %. Joint did switch (bridge 45 -> 55 deg once, knock 2 -> 4 walls) but only among programs within ~5 % of each other. So in this program space print and shape separate: choose the program on the first shape, then reshape with the print in the loop; reshaping is worth about +5..+25 % (shelf just short of called), joint adds nothing measurable. The space has only global settings; bead paths and walls that vary across the part are where an interaction could still be.

Surrogates against the judge (Spearman over all 144 rows; per shape choosing the program, per program choosing the shape; regret = load lost by trusting the pick):

| | all | program: corr. / regret | shape: corr. / regret |
|---|---|---|---|
| stiffness, solid-first, solid-pnorm, solid-break (program-blind) | -0.14..0.27 | n/a | -0.21..0.46 / 5-22 % |
| print-first, print-pnorm (pose-aware, linear) | 0.79-0.83 | 0.75-0.85 / 11-24 % | 0.15-0.62 / 4-10 % |
| judge at weld 0.6 only (a third of the cost) | 0.99-1.00 | 0.96-1.00 / 0-1 % | 0.94-0.97 / 0 % |

The print-frame index gets the pose right and nothing finer (walls, fill angle); for choosing among optimized shapes no cheap predictor is useful, stiffness least of all. One weld strength instead of three ranks as the full judge does; that is the cheaper oracle to use first. A learned surrogate would have to beat 5-10 % regret on shapes to be worth training, against data that is mostly program.

## A print that varies across the part (2026-12-03)
`packages/physics/src/manufacturing/fdm/slice.ts` takes `dir(x, y, z)` (deg) and `dirStep`: the fill is cut into regions of one bead direction each, `dirStep` deg apart, each filled with straight lines along its own direction (like per-region modifier meshes). `apps/print/src/design/align.ts` gives the direction: the shape is cut at 0.5, solved once in the print frame, and each cell's larger in-plane principal stress is smoothed as a doubled angle weighted by |sigma| (reach 2 cells). Flat pose only. Experiment `apps/print/scripts/coalign.test.ts`, tables `coalign-report.mjs`, seam check `seams.test.ts`; data in `~/runs/print/coalign-2026-12-03/` (`report.md`, `*-seams.log`). The loops are judged at weld 0.6 only, on the coarse grid.

On the stiffest shape, coarse grid, weld 0.6: beads along the stress beat the best uniform program G by 10-12 % in all three cases (bridge 5899 vs 5369 N, shelf 6654 vs 5930, knocked sideways 1588 vs 1418). The best recipe is 1 wall (2 for knocked sideways) with no offset between layers; +-30 deg costs up to 35 %, and the same print turned 90 deg loses 20-37 %. So the direction matters a great deal.

Does a shape want its own field? Over 5 shapes x 5 stress fields, log load splits shape / field / interaction as bridge 100 / 0 / 0 %, shelf 69 / 2 / 29 %, knocked sideways 68 / 7 / 25 %; a shape's own field beats the others' by 0-16 % (most for a loop shape on knocked sideways). Arms, 18 rounds, two seeds: **ps** (G fixed, reshape), **ps+R** (then print ps's shape along its own stress), **frozen** (reshape under the stiffest shape's field), **joint** (every round print along the current shape's own stress). Under the six-range rule nothing is called: joint vs ps+R -23..+14 %, joint vs frozen -19..+9 %, joint vs ps -25..+29 %. Printing a finished shape along its stress afterwards (ps+R vs ps) gives -17..+37 %.

The coarse grid flatters these prints. Broken on the fine grid (plane 1), G loses 1 %, the aligned recipe 4 % (bridge), 11 % (knocked sideways), 38 % (shelf). Seam check, same shape, weld 0.6, coarse -> fine:

| regions / smoothing | bridge | shelf | knocked sideways |
|---|---|---|---|
| G (uniform) | 5369 -> 5296 | 5930 -> 5853 | 1418 -> 1407 |
| 15 deg, reach 2 (the recipe) | 5899 -> 5653 | 6654 -> 4114 | 1588 -> 1406 |
| 30 deg, reach 2 | 5954 -> 5550 | 5124 -> 3354 | 1530 -> 1429 |
| 45 deg, reach 2 | 5224 -> 5200 | 6660 -> 5912 | 1595 -> 1356 |
| 90 deg (two regions) | 3581 -> 3494 | 2504 -> 1407 | 986 -> 837 |
| 15 deg, reach 4 | 5692 -> 5178 | 4918 -> 4130 | 1499 -> 1382 |
| 45 deg, reach 4 | 5224 -> 5198 | 6684 -> 5750 | 1319 -> 1110 |

On the fine grid the best aligned print beats G by 7 % (bridge), 1 % (shelf), 2 % (knocked sideways): not called. Fewer, larger regions close much of the shelf's gap (-38 -> -11 %), so region seams are part of the loss, but not all of it. Conclusions: (1) spatially varying prints must be judged on the fine grid, or the loop optimizes a grid artifact (the coarse 0.6 surrogate that ranked uniform programs at 0.94-1.00 does not carry over); (2) straight-line regions with seams give at most a few percent over the best uniform program; the place left to look is continuous bead paths that follow the stress without seams (streamline toolpaths), judged fine; (3) joint vs sequential is still not distinguishable with this print family.

### Streamline beads (2026-12-03): `slice.ts` `paths: "stream"`
Beads that follow the stress with no seams: evenly spaced streamlines of the direction field (Jobard-Lefer), each line stopped at 0.75 spacing from the others, seeded first along the most-loaded places (`dirRank`, the smoothed |sigma| from `align.ts`) so the main load paths become unbroken lines, every other layer seeded halfway between the lines below (half-spacing stagger, per direction offset). Bead width varies with the local gap (0.5-1.8 x, like Arachne), so the fill is full and the same plastic: a ring test in `break.test.ts` holds commanded volume to 0.95-1.03 of the ring and the beads within 10 deg of its tangent. Constant-width streamlines were 15 % light and lost badly.

On the stiffest shapes (weld 0.6, coarse -> fine), against G above: bridge 5239 -> 5382, shelf 6240 -> 4859, knocked sideways 1529 -> 1401. Plies on the streamlines (`seams.test.ts` `ONLY=plies`, data `*-sling.log`, `*-angle.log`): 0/90, 0/0/90, 0/+-45, 0/+-30 about the stress do not lift the shelf (4030-5031 fine); +-30, +-45, +-55 about the stress lose 25-50 % on all three. On a shape grown for a uniform print, beads along its stress are no better than G on the fine grid. Crack maps (`peek-crack.test.ts`): G's shelf breaks along an arm and at a foot; the streamline shelf breaks where arm beads end against the pin pad.

## Print-aware designs over a family of brackets (2026-12-03)
`apps/print/scripts/family.test.ts`, cases from `src/design/family.ts` (a candidate generator: two wall mounts, a pin anywhere along the top, a load at any angle with some out of plane) plus the named cases; report `family-report.mjs`, shape-or-print control `family-cross.test.ts`; data `~/runs/print/family-2026-12-03/`. Per case, all at 18 g:
- **base**: the stiffest shape, with the best of 9 flat uniform programs (1/2/4 walls x 45/-45, 0/90, 55/-55).
- **model+B**: the gradient model that knows the print (crack index in the bead frame), with base's program.
- **stiff+S**, **model+S**: two phases, the shape then streamline beads along its own stress (1 or 2 walls, the better).
- **loop**: from the better +S, 8 rounds of the break loop, the streamline print re-laid along the current shape's stress every round, each round judged on the fine grid at weld 0.6; the best round is kept.
- **loop+B**: control. The loop's shape printed with base's uniform program: is the gain the shape or the print?

Over base, the lowest and highest of the six readings (3 welds x coarse, fine); called when the lowest is past +15 %:

| case | load direction | base (fine, 0.6, N) | model+B | stiff+S | model+S | loop | loop+B |
|---|---|---|---|---|---|---|---|
| bridge | 0.00, -1.00, 0.00 | 5296 | -10..+11 | -3..+16 | -13..+9 | +8..+29 | -0..+19 |
| shelf | -1.00, 0.00, 0.00 | 5853 | -11..-4 | -18..+9 | -24..-2 | +3..+25 | -2..+5 |
| knocked sideways | -0.80, 0.00, 0.60 | 1407 | +14..+15 | -1..+8 | +10..+31 | +9..+38 | +2..+10 |
| f0 | -0.99, -0.14, 0.06 | 2352 | -1..+18 | -15..+16 | +1..+18 | +2..+26 | -25..-2 |
| f1 | -0.89, -0.46, 0.09 | 4885 | -0..+6 | -13..+12 | -13..+22 | **+30..+40** | +1..+6 |
| f2 | -0.69, -0.72, 0.13 | 5739 | -6..+5 | +5..+15 | +7..+20 | -1..+17 | -12..+2 |
| f3 | -0.41, -0.91, 0.16 | 4830 | -13..+0 | -6..+4 | -21..+11 | +8..+19 | -7..+13 |
| f4 | -0.09, -1.00, 0.19 | 4633 | -21..-17 | -7..+9 | -5..+12 | +7..+17 | -12..-6 |
| f5 | 0.24, -0.97, 0.23 | 4417 | -22..-13 | -5..+12 | -14..+4 | +7..+31 | -7..+4 |
| f6 | 0.55, -0.83, 0.26 | 3118 | -11..+7 | +2..+59 | -9..+10 | +2..+59 | +0..+0 |
| f7 | 0.80, -0.61, 0.29 | 3224 | -17..-2 | -4..+11 | -12..+2 | -6..+8 | -3..+8 |
| f8 | 0.95, -0.31, 0.32 | 2261 | +6..+14 | -8..+17 | +0..+24 | -2..+49 | **+18..+43** |
| f9 | 1.00, 0.02, 0.36 | 2029 | +7..+8 | -4..+20 | -1..+22 | +9..+30 | +14..+20 |
| f10 | 0.94, 0.35, 0.39 | 1684 | +13..+14 | -12..+10 | +4..+27 | -1..+27 | +13..+17 |
| f11 | 0.77, 0.64, 0.42 | 1534 | +12..+13 | -14..+8 | +9..+15 | **+17..+37** | +11..+24 |
| f12 | 0.52, 0.85, 0.46 | 1493 | +9..+12 | -16..-2 | -6..+14 | -3..+8 | +12..+13 |
| f13 | 0.21, 0.98, 0.49 | 1373 | -17..-11 | -11..+7 | -25..-19 | -14..+23 | -11..+17 |
| f14 | -0.13, 0.99, 0.52 | 1913 | -6..+4 | +2..+16 | -6..+13 | **+34..+52** | **+20..+31** |
| f15 | -0.45, 0.90, 0.56 | 1398 | +0..+28 | -14..+4 | +12..+39 | **+29..+66** | +8..+37 |
| f16 | -0.72, 0.70, 0.59 | 1216 | -25..-21 | -5..+15 | -38..-22 | -1..+41 | -19..+29 |
| f17 | -0.91, 0.42, -0.58 | 1443 | -17..+5 | +2..+13 | +7..+23 | +1..+26 | -24..+12 |

Over 21 cases (bold: called):

| arm | all six readings above base | called | median of the lowest reading | median at fine 0.6 |
|---|---|---|---|---|
| model+B | 7 | 0 | -6 % | +5 % |
| stiff+S | 4 | 0 | -6 % | +1 % |
| model+S | 8 | 0 | -6 % | +5 % |
| loop | 14 | 4 | +3 % | +26 % |
| loop+B (control) | 9 | 2 | 0 % | +10 % |

The loop is the only arm that is called (f1, f11, f14, f15: +17..+66 % at every reading) and it beats base at all six readings in two thirds of the cases. No two-phase arm is called anywhere: the shapes that are best for a uniform print gain little from streamline beads, so picking the shape first does not find these designs. The control splits the loop's gain: its shape printed uniformly is worth a median +10 % at fine 0.6, the same shape printed along its own stress +26 %, so by the medians about 60 % of the gain needs the shape and its print together. The split varies: for loads pushing the pin down or along the wall (bridge, shelf, f0-f5) the loop's shapes printed uniformly are about base (-19..+11 % at fine 0.6) and the gain is all in the shape with its print; for loads pulling the pin up and out (f8-f15) the loop's shapes are better even printed uniformly, and in f8 the uniform print does better on them than the streamlines. Caveats: the loop's best round is picked on the fine weld-0.6 reading, so that reading is flattered (the lowest of the six is the honest one); the loop spends 8 more breaks than base.

Bug found on the way: `GpuTopo` built its support mask from the first problem it solved and kept it, so a script reusing one solver across cases designed every later case for the first case's mounts (bridge's base fell to 705 N). `GpuTopo.solve` now throws on other supports; `family.test.ts` makes one solver per case. Earlier experiments ran one case per process and are unaffected; the shared-solver results are kept in `invalid-shared-solver/`.

### 24 sampled brackets, and a first surrogate (2026-12-04)

`familyCase(i)` seeds its LCG with a linear function of i, and the first LCG draws are linear in the seed too, so f0..f17 are a sweep (load angle about +19 degrees per case, the pin sliding left) rather than a sample; the load-direction story above rests on that sweep. `sampledCase(i)` (ids `h<i>`) hashes the seed first and draws from the same distribution; `caseById` resolves named, f and h ids. `family.test.ts` now also writes every judged shape to `<id>-shapes.f32` (row `shape` indexes it) and runs the loop+B control itself. Run h0..h23, four processes on two GPUs, about 2.8 h (`~/runs/print/sampled-2026-12-03`):

| arm | all six readings above base | called | median of the lowest reading | median at fine 0.6 |
|---|---|---|---|---|
| model+B | 8 | 2 (h0, h12) | -4 % | +5 % |
| stiff+S | 5 | 0 | -6 % | +3 % |
| model+S | 8 | 2 | -3 % | +7 % |
| loop | 21 | 7 (h0, h2, h4, h8, h12, h13, h23) | +8 % | +30 % |
| loop+B (control) | 11 | 3 (h12, h13, h18) | -1 % | +12 % |

The sample confirms the family result and is stronger: the loop beats base at every reading in 21 of 24 and is called in 7, the two-phase arms are called only where the loop is too (h0, h12) and by less. The control again puts more than half of the median gain in shape and print together; in h1, h5, h15, h21 the loop's shape printed uniformly is at or below base at every reading while with its own streamlines it is +7..+39 %, the cleanest print-aware designs so far. Load direction alone does not sort the cases once they are sampled.

`scripts/surrogate.py DIR`: every streamline-printed shape judged fine at weld 0.6 (288 from 24 cases) -> log(score / base fine 0.6), cross-validated by case. Case features alone (load direction, pin, mounts) give R2 +0.28 (MAE 10.7 % vs 12.8 % for the mean); adding the shape (20 x 10 pooled density, PCA 12) gives nothing (ridge overfits to R2 -1.9, boosted +0.13). Within a case it cannot rank the loop's rounds (Spearman +0.1; picking by it loses 7.6 % against the best round vs 9.2 % at random). So the judge cannot yet be replaced: rounds differ in thin features a pooled density does not see. What the case features can do is say roughly how much the loop will pay before running it.

### Where the time goes, how noisy the judge is, and restarting the loop (2026-12-04)

Time (h0, one process per GPU): a fine streamline judge is a 15 s GPU break (555 k elements, 26.6 k explicit steps at 541 us, about 1.5x off the memory-bandwidth floor) plus 2.7 s slice and 2.3 s rebuild; a loop round adds 6.7 s for 12 optimizer steps (1.7 s of it in the solve, the rest in `TopoOpt.evaluate` in JS) and 1.2 s for the stress field. Finals are 52 % of a run, the loop 28 %. Two processes on one GPU give no throughput. Exact speedups left are small: `evaluate` no longer allocates per element (`topopt.ts`, bit-identical, `scripts/golden.test.ts`, about 10 % on growing), a GPU port of it would save about 15 % of a round. Faster loading (k = 1) halves a break but moves peaks -2..+5 %, so it is not used. `restarts.test.ts` reuses a finished run instead of measuring anything again.

Noise (`scripts/repro.test.ts`): changing the stress solve's tolerance (3e-4 .. 3e-6) turns the beads by under a degree and moves the peak about 2 % sd, up to 6 % range (h12 loop 3259..3446 N). GpuTopo's coarse preconditioner is rebuilt every 10th call, so a shape depends a little on what the solver did before. Picking the best of 9 rounds on one reading inflates it by about 3 %, and ranking rounds within a case sits near this noise, which is part of why the surrogate cannot rank them.

Restarts (`scripts/restarts.test.ts`, `~/runs/print/restarts-2026-12-04`, 24 cases, about 3 h on two GPUs): restart 1 is the original loop, restart 2 starts from the other two-phase shape (stiff <-> model), restart 3 from the better one with gain 3. Each restart's best round (picked on fine 0.6) gets all six readings. Lowest reading over base:

| | median | called | all six above base |
|---|---|---|---|
| restart 1 (original) | +8.1 % | 7 | 21 |
| restart 2 (other start) | +8.7 % | 7 | 19 |
| restart 3 (gain 3) | +7.6 % | 7 | 19 |
| best of 3, picked on fine 0.6 | +11.9 % | 9 | 21 |
| best of 3, picked on the lowest reading | +13.5 % | 10 | 24 |

No setting is better than another, but within a case the restarts differ by a median 11 points (up to 25: h8 +24 / +17 / +39), far more than the judge noise: the loop is a local search whose result depends on where it starts. Picking among restarts on fine 0.6 beats the original in 9 cases and loses in 7 (h0: restart 2 is +39 % at fine 0.6 and +12.5 % at its lowest, against +18 %), so picking on one reading overfits to it; picking on the lowest reading needs the six readings for every candidate (+11 judges each). The loop+B control for the 16 new champions is +0.9 % against +12.9 % for the same shapes with their own streamlines, so the multi-start gain is print-aware too. Every judge also saved its crack map (`<id>-cracks.f32`, about 430 maps), for a crack-map surrogate.

### A crack-map surrogate, first test (2026-12-05)

The loop reinforces where the last print cracked, so the judge's crack map (`crackMap`) is what steers it. Can it be predicted? `scripts/crack-features.test.ts` gives every mapped shape of the restart run (432, 24 cases, 7 s per case) the static physics the loop already has: density, solid, pads, clamps, load, `TopoOpt.index` (the optimizer's crack index, beads along the local principal stress, welds 0.6), the six stresses and the streamline bead field exactly as `stressField` smooths it. `scripts/crack_surrogate.py` trains a small 3D U-Net (3 levels, width 24, mirror augmentation) to the map, cross-validated by case (6 folds of 4 unseen cases, about 5 min on one GPU). Pearson r per map, overlap of the hottest 5 % of cells, distance between the hottest cells:

| predictor | r | top-5 % Jaccard | hottest cells apart (median) |
|---|---|---|---|
| mean map of the other cases | 0.20 | 0.06 | 32 mm |
| optimizer's crack index, spread like `crackMap` | 0.40 | 0.12 | 27 mm |
| surrogate, physics only | 0.49 | 0.22 | 19 mm |
| previous round's real map (what the loop uses now) | 0.58 | 0.34 | 15 mm |
| surrogate, physics + previous map | 0.58 | 0.27 | 20 mm |
| the judge against itself (`repro.test.ts SAVE=`, sub-degree bead changes, 6 shapes x 7) | 0.84 | 0.58 | 3 mm |

The surrogate learns something the static index does not (0.49 against 0.40), but not yet more than the round before tells: with the previous map as input it ties it on r (beats it in 16 of 24 cases) and is worse on the hottest cells. Trained on 6, 12 and 20 cases it gives 0.45, 0.48, 0.49, so more cases of the same kind will not close the gap to 0.84; what is missing is information, not data. The judge's map depends on the printed beads (seams, bead ends, where streamlines meet), which a voxel field at 1.25 mm does not carry; the reproducibility test shows how sensitive that is (the hottest spot moves 15..60 mm in h4, h8, h16 under sub-degree bead changes). A side finding: within a loop, rounds whose real map has more crack at the peak are stronger (Spearman +0.45; the predicted map +0.22 with the previous map, 0.00 without): spreading damage before the peak carries load.

### Bead-layout inputs for the crack-map surrogate (2026-12-05)

`scripts/crack-beads.test.ts` reprints every mapped shape exactly as the judge printed it: its streamline program from its own stress field, the row's iso, fine grid, weld 0.6. Every mass matches the judged one to within 0.03 g. It sums the judge's break field (0.3 mm elements) into the 1.25 mm design cells: occupancy, fill and void, the printed bead direction and its coherence (low where streamlines cross or meet), bead starts and ends, the weakest across-bead strength, and a *print index*. The print index puts the design cell's stress on each element's own bead axes and lamina strengths. It is the optimizer's index with the beads it assumes replaced by the beads printed. That takes 11 s per shape, about half a judge. `crack_surrogate.py --beads` adds these 14 channels:

| predictor | r | top-5 % Jaccard | hottest cells apart (median) |
|---|---|---|---|
| bead ends alone, spread | 0.34 | 0.09 | 32 mm |
| optimizer's crack index | 0.40 | 0.12 | 27 mm |
| print index (no learning) | 0.44 | 0.17 | 25 mm |
| surrogate, physics only (seeds 0, 1) | 0.49, 0.48 | 0.22 | 19..24 mm |
| surrogate, physics + beads (seeds 0, 1) | 0.50, 0.52 | 0.24, 0.25 | 23..25 mm |
| surrogate, physics + beads + previous map | 0.56 | 0.27 | 23 mm |
| previous round's real map | 0.58 | 0.34 | 15 mm |

The printed beads help a little and consistently (+0.02..0.04 r over two seeds; within-loop Spearman of total predicted crack against score +0.16..0.18, against 0.00..0.10 without). Without learning, the print index beats the optimizer's index (0.44 against 0.40). Neither comes near the previous round's real map, though. So the missing information is not the static bead layout. The map is set by how fracture progresses: of several places near failure, which goes first and where the load moves after. A linear stress field on any inputs does not have that. The previous map has it because consecutive shapes are nearly the same part. The surrogate stays a diagnostic. The loop keeps the real judge.


### The optimizer on the printed beads (2026-12-06): worse

What the bead-layout test suggested: the print index places cracks better than the optimizer's own index (0.44 against 0.40). So the loop's steps were given the beads the last print actually laid. `TopoOpt.printed` gives each design cell a few laminae: bead angle, strengths along, across and between layers, and share of the cell. `printed.ts` builds them from the judge's own fine break field, grouping each cell's elements by direction (15° bins) and lamina and keeping the largest 4. The crack index and its p-norm run over those laminae, with the same adjoint (derivatives checked against differences in `test/solid/topopt.test.ts`). Cells the print did not reach keep the assumed beads. `reinforce({ printed })` refreshes them from each round's print. `scripts/printed-loop.test.ts` reruns restarts 1 and 2 of the restart run (same starts, same gain 1.5, 8 rounds) with this alone changed, 48 loops, `~/runs/print/printed-2026-12-05`:

| | assumed beads (restart run) | printed beads |
|---|---|---|
| lowest of six vs base, median | +8.4 % | +1.8 % |
| called (> +15 % at all six) | 7 + 7 | 4 + 1 |
| above base at all six | 40 / 48 | 25 / 48 |
| fine weld 0.6 vs base, median | +30.0 % | +12.5 % |
| best round over start, median after 8 rounds | +26.5 % | +8.1 % |

Paired, printed is worse by 10.5 points at the lowest reading (better in 7 of 48, Wilcoxon p < 0.001). Its rounds do not climb: the median round stays at 0.95..0.98 of the start, while on assumed beads it reaches 1.16 by round 2. Why, on h4, h12 and h5 at their starts: on the printed beads the worst index is 3..4x higher. Its hottest 2 % of cells are 65..87 % on the surface, in partly filled cells whose across-bead strength is low (median 15..19 MPa against 24..25). They overlap the assumed index's hottest cells by only 5..18 %. The p-norm (p = 8) puts the steps on those few surface cells. The next print is re-laid for the new shape and puts its weak surface cells somewhere else, so the steps chase a print that is gone by the time they are judged. The assumed beads follow the shape and are smooth, and those are what steer. The option is kept (off by default). A variant to try: printed directions on nominal strengths.

Found on the way, about the judge: the streamline print depends on the stress solve's history. `stressField` warm-starts one solver per case at tolerance 3e-4, so the same shape gets slightly different bead angles depending on what was solved before. On h4's model start the judge reads 2224 N solved fresh, 2567 N warm from the stiff start, 2348 N converged to 1e-6: ±8 % around the converged value. That is deterministic for a given history, and larger than the 2 % sd measured with sub-degree perturbations. Both arms above used the same protocol.

### A history-free judge (2026-12-06)

The cause of the history dependence: `GpuTopo` rebuilds its coarse multigrid level only on every tenth change of densities (it is only a preconditioner). CG starts from zero, but stopped at 3e-4 its answer still depends on how stale the preconditioner is, so on everything the solver did before, the optimizer's steps included. `GpuTopo.fresh(tol = 1e-6)` is a solve that rebuilds the coarse level for the problem in hand and runs CG to 1e-6 (up to 4000 iterations, and it throws if it stops short). It also makes the next plain solve rebuild, so the optimizer gets the same preconditioner whatever the judge solved. The judge's stress field now uses it (`stressField(k, rho, g.fresh())` in family, restarts, printed-loop and crack-beads). It costs about 1 s a judge, against 0.3 s.

On h4's model start, the reading is now 2411 N with a new solver, after the stiff start, and after five other solves: the same bead angles to 0.000°. The old warm path read 2489 N, with single cells' bead angles 55° apart.

What remains is the slicer, not the solver. Fully converged fields that differ by at most 0.003° in bead angle (tol 8e-7..1.2e-6 and 3e-7 land on different CG iterates) lay different streamlines, and the reading moves (four shapes, six tolerances each, a throwaway check):

| shape | mean | sd | range |
|---|---|---|---|
| h4 model start | 2384 N | 1.2 % | 2.3 % |
| h12 loop | 3392 N | 1.7 % | 4.3 % |
| h5 stiff start | 4836 N | 0.9 % | 2.4 % |
| h9 loop | 7163 N | 0.4 % | 1.0 % |

Across tol 1e-7..1e-5 on h4 the range was 2254..2556 N. So the judge is now a function of the shape alone, but a jumpy one: about 1..2 % sd, up to ±6 %, from discrete streamline seeding. A real print of the same G-code would carry the same jump. Results before this commit were judged on the warm path; the comparisons within each run are fair (same protocol in both arms), but absolute readings can shift by up to ±8 % when judged again.

The spike is on hold here until there is a physical testing setup to check the judge against.
