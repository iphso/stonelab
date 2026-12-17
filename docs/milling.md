# Manufacturing: milling record (started 2026-12-03)

Same shape as the FDM oracle: an evaluator that ranks NC programs for one nominal part, an optimizer kept apart from it, and every optimized program re-evaluated from its rewritten G-code.

## Status (2026-12-06)
Trusted (checked against exact solutions or held-out measured data, details below):
- Removal, engagement, mean forces, planner timing: exact checks within 1-5 %.
- Mean cutting force (NIST, 6061): fitted coefficients predict held-out passes within 9-12 %.
- Tool life (NASA): life ~ 1 / mean edge load, 22 % held out against a 14 % replicate floor.
- Wear feeding back into force (PHM): static force against life fraction, 7-14 % on the held-out cutter.
- Ball and bull-nose cutters, end-face cutting, runout: exact identities (power = Ktc x removal rate); runout's size and once-per-revolution line match PHM.

FLAGGED (kept in the code, not to be relied on):
- Runout's twice-per-revolution line on PHM is not reproduced (residual 2.5-2.9 on Fx); a fit with fixture gains needs implausible gains, and its fresh Ktc varies 1700-3600 across folds.
- PHM tooth-period waveform: held-out Fx residual 46-60 %, fresh coefficients not identified; not caused by runout. Waveform shape is not validated.
- Force against measured VB (16-51 % held out) is worse than against life fraction; use life fraction.
- Speed exponent n of the life law is an estimate: no open data varies speed.
- Textbook coefficients used blind on another alloy are 13-28 % off; fit per material.
- Ball-cutter waveforms are not validated (the PHM fixture resonates under the tooth harmonics).

## Code: `packages/physics/src/manufacturing/cnc/`
| File | What |
|---|---|
| `nc.ts` | 3-axis NC parser (G0-G3, G17 arcs IJK/R, G20/21, G90/91, F S M3/4/5 T M6 G4). Unknown words counted in `unmodelled`. Stand-alone comments become `section` (CAM operation names); FreeCAD's `(begin operation: X)` ... `(finish operation: X)` brackets win over comments inside them. The start position is unknown until X, Y and Z are all named; moves before that are not simulated (one warning). Produces a planner-compatible program so timing reuses `fdm/motion.ts` (trapezoid + junction deviation; ESTIMATE). `SMALL_VMC` = spec-sheet magnitudes of a small VMC. |
| `stock.ts` | z-height field (one dexel per cell). Exact for 3-axis top-down removal; no undercuts. |
| `tool.ts` | Carbide end mills: flat, ball, bull-nose (`cornerRadius`); work materials with linear edge-force coefficients and a tool-life law: T = Tref (V/Vref)^(-1/n) (Fe/Fref)^(-m), Fe the mean tangential force per edge, to VB = 0.3 mm; `flankWear(D)` turns the life fraction into VB; `wearEdge` (Kte, Kre rise at one life) feeds wear back into force. Al7050 K: Altintas textbook, recalled (MEM). 1045 K: EST. NASA cast iron / steel: K split and life FIT (below); the speed exponent n is EST everywhere. |
| `mill.ts` | Level 0-1 evaluator: engagement map per sample (immersion bins x height), Altintas mechanistic forces over one tooth period with helix lag, torque/power, cantilever deflection and bending-stress margin, wear (life fraction at the sample's mean edge load and load-weighted cutting speed) accumulated on every engaged height, ball and bull-nose corners (below), runout (per-flute radial offsets), end-face cutting while feeding down (ramps, plunges), machine-limit and crash events, per-section stats (including planned time). Tool changes: pass a function from T number to cutter; wear and peak load are kept per tool. |
| `feeds.ts` | Feed scheduler: rewrites F per line toward the section force limit and a chip-thickness cap, damped, iterated against the evaluator. Plunges and steep ramps keep their feed (their load is mostly axial thrust, which the limits do not cover). |
| `pocket.ts` | Our own pocket programs: zigzag, inside-out offsets, constant-engagement spiral; same finishing contour. |

Tests: `test/manufacturing/cnc.test.ts`. Comparison run: `npx vitest run -c vitest.scripts.config.ts scripts/mill-compare.test.ts` (OUT=dir) writes the NC files and `mill.json` for `apps/mill/index.html` (static page; `mill.json` is generated, copy it next to the page).

## Verification (exact solutions)
- Removed volume: slot D ap L + half disk, and all three pockets (rectangle with R corners): within 1 %.
- Engaged arc and mean forces (tool frame) against Altintas' closed-form averages: slotting, side cuts ae = 1, 2.5, 5 mm: within 5 % of |F|.
- Planner: long feed = L/v + v/a.
- Mean power = Ktc x removal rate (edge forces off) holds for any edge shape: the chip area integrated over the engaged edge is the volume each tooth sweeps. Flat, ball and bull-nose (D10, rc 2) in slots ap 1, 3, 7 mm, a 1:10 ramp and a straight plunge: within 1 % (0.1 % in slots). A ball slot's floor is the ball's circle to 0.01 mm. A flat face plunging pushes back by Krc fz R per tooth (exact). Bull-nose with rc 0.05 matches the flat cutter.
- Engagement is probed half a cell outside the edge. At R itself the sides of the arc aliased (0.91 pi measured for a slot at h = R/100). The cost is a false sliver (about sqrt(h/R) rad) where a finished wall sits exactly at R. Samples count as cutting only if they remove material.

## First comparison (2026-12-03): 40 x 30 x 9 mm pocket, AISI 1045, D10 3-flute, 5000 rpm, hex 0.05
| Program | Cycle s | Peak N | Finish peak N / deflection um | Life used (load law) |
|---|---|---|---|---|
| zigzag | 101 | 2909 | 2909 / 228 | 6.1 % |
| zigzag, scheduled | 53 | 1205 | 562 / 44 | 5.2 % |
| offset | 74 | 2926 | 2926 / 229 | 5.8 % |
| offset, scheduled | 40 | 1196 | 562 / 44 | 5.0 % |
| spiral (ae 1.5, full depth) | 149 | 2909 | 2909 / 228 | 6.8 % |
| spiral, scheduled | 57 | 1223 | 562 / 44 | 5.5 % |

Limits: rough 1200 N, finish 350 N, hex <= 0.08 mm, feed factor 0.2-2 per round, 4 rounds.
- The peak load in every program is the finishing pass in the pocket corners: the corner material the roughing leaves widens the engaged arc to about 98 deg, at a feed chip-thinned for a 0.2 mm straight wall.
- The finish cannot reach 350 N by feed alone. Edge (rubbing) force on 9 mm of flute is about that size. The fix is geometric: a corner pre-clean or a smaller allowance.
- Much of the 2x cycle-time gain comes from the conservative baseline (hex 0.05, under the 0.08 cap). It is not a claim against tuned CAM.
- Wear (life column re-run with the load law, 2026-12-03; it was 0.25-0.30 % under the old EST Taylor law): wear now follows cutting energy, so faster scheduled feeds wear less (thicker chips, less rubbing per mm3). Offset and zigzag wear only the bottom 3 mm of flute; the spiral spreads wear over 9 mm.
- In this model the spiral is slower than offset and wears most. The wear law has no temperature or engagement-shock term, so it does not reward what constant engagement is for (heat, spread wear, chatter margin); this ranking is not evidence against adaptive clearing.

## Measured forces (2026-12-03): NIST/ORNL mds2-3121
Makino a51nx, Kistler 9257B under an Al 6061-T6 block, 12.7 mm 3-flute carbide end mill, 74.96 mm stickout, down milling, ap 6.35 mm. 18 passes: ae 3.175 or 6.35 mm, fz 0.025-0.152 mm, 2500 or 5000 rpm. Pass 12 in the archive is a byte copy of pass 11, so 17 are used.

Pipeline: `scripts/nist-prep.py <Cutting data dir> out.json` (mean force over the steady middle 60 % of each pass, and the force folded over one tooth period); `NIST_FORCES=out.json npx vitest run -c vitest.scripts.config.ts scripts/nist-forces.test.ts`. The reduced means are in `test/manufacturing/fixtures/nist-mds2-3121.json` and guarded by three tests in `cnc.test.ts`.

| rms error, mean xy force (peak of tooth-period force) | blind: textbook Al7050 K | fitted on passes 1-6 |
|---|---|---|
| passes 1-6 (2500 rpm, ae 3.175), calibration | 28 % (37 %) | 1.7 % (10 %) |
| ae 6.35, held out | 13 % (13 %) | 12 % (3 %) |
| 5000 rpm, held out | 17 % (32 %) | 9 % (10 %) |

- Fit: Ktc 900, Krc 375, Kac 199 MPa; Kte 16.5, Kre 13.5, Kae ~0 N/mm (`AL6061`). Helix not documented; fitted 40 deg from the shape of the tooth-period force (shape rms 17 N, against 31 N at 35 and 23 N at 45).
- Textbook 7050 coefficients overpredict 6061 at light immersion by about 30 %, mostly Fy (radial). Order of magnitude right, not good enough for absolute limits; one calibration cut per material fixes most of it.
- Held out, the linear edge-force model misses the immersion trend: at ae 6.35 it underpredicts Fy by 12-17 % and overpredicts Fx. Coefficients that depend on mean chip thickness (or a power law) are the known fix.
- Axial force is small (2-72 N) and poorly predicted held out (32 %, 75 %). The model only reports it.
- Peaks are dynamometer-distorted: its X and Y FTFs resonate at about 1.3 and 1.6 kHz (gain 4-6), the 5th-6th tooth harmonic at 5000 rpm. Mean forces are not affected (FTF ~1 below 500 Hz). Runout is small: per-tooth peaks within about 5 %.
- Bug found by the data, worth remembering: the first run put the material on the wrong side (ae 9.5 simulated for 3.175); the blind prediction then matched only the passes where the error cancelled.

## A real CAM program (2026-12-03): FreeCAD 26.3
`scripts/freecad/make_part.py` builds an 80 x 60 x 20 mm Al part and a CAM job headless (`freecadcmd`, from the extracted x86_64 AppImage; opencamlib is inside it) and posts it with the LinuxCNC legacy post. Six operation types, two tools: Face, Adaptive, Profile (D10 3fl, 8000 rpm, fz 0.05) and Pocket (offset, round an island), Helix, 3D Surface on a 45 deg chamfer (D6 3fl, 10000 rpm, fz 0.03). The output with 0.25 mm surface sampling is `test/manufacturing/fixtures/freecad-part/` (three regression tests). `scripts/freecad-job.test.ts` (FC_DIR, OUT, SCHED=1) evaluates it, compares the machined top with the design's exact top, and runs the feed scheduler.

| Op | FreeCAD est. s | ours s | peak N | defl um | straight plunges |
|---|---|---|---|---|---|
| Face | 43 | 44 | 104 | 17 | 1 |
| Adaptive | 25 | 27 | 483 | 62 | 0 |
| Profile | 51 | 52 | 388 | 46 | 3 |
| Pocket | 28 | 28 | 254 | 111 | 4 |
| Helix | 44 | 45 | 194 | 93 | 0 |
| Surface | 180 | 180 | 79 | 42 | 0 |

- Whole job 376 s; the scheduler (limits 400-500 N rough T1, 200 N T2, 80 N surface) gives 213 s. Evaluation 2.7 s on one core at 0.1 mm.
- FreeCAD's default 3D Surface sample interval (1 mm) gouges the top edge by 0.5 mm where the chamfer meets the side walls: one 1.1 mm climb between drop-cutter points, interpolated linearly. At 0.25 mm the worst is 43 um.
- The 30 x 20 pocket has R4 corners and was cleared with an R5 cutter; the island pocket has sharp corners (R3 cutter): 81 mm3 left at full depth, no CAM warning.
- A flat cutter stair-steps the chamfer (steps up to 0.85 mm, one stepover). 48 s of the surface pass's 180 s cuts anything; the rest re-traces the faced top.
- Eight straight plunges (Pocket into solid with D6, 4.5 mm; Profile full depth beside the part). They exposed a scheduler bug: plunges have no force sample, so they were sped up as "air". Fixed.
- FreeCAD API notes: Adaptive uses `StepOverPercent`, Pocket `ClearingPattern`; ops must reference `job.Model.Group[0]` (3D Surface throws a TypeError on the source part).

## Ball and bull-nose cutters, end-face cutting (2026-12-03)
- Corner radius rc (0 flat, R ball). Axial disks below rc are probed round the whole circle at the edge radius of each disk boundary, and the engaged part of the disk is the linear crossing between the two. One probe per disk at its centre radius missed the crescent a ball cuts ahead of itself: power was 26 % low at ap 1 mm, and exact integration made it worse (39 % low) before the probes were fixed.
- Chip h = (feed per tooth) . (edge normal) = fz sin(phi) sin(k) - fv cos(k), fv the vertical feed per tooth (Lee & Altintas 1996 for the ball; helix lag as a constant lead). Ramping down, the back half of a ball cuts; ramping up, the front of the tip does not. Corner integrals (edge length, chip area, moment) are exact per disk, so power does not depend on disk size.
- End face (r < R - rc) cuts only while feeding down, h = -fv. Ramp power for a flat cutter was 21 % low without it. Plunges now carry thrust (Fa, positive pulling the tool out of the holder, so thrust is negative) and torque; they are still flagged.
- Wear on a ball runs at the load-weighted cutting speed: at ap 1 mm in a D10 ball slot it is 0.41 of the nominal V.
- FreeCAD 3D Surface with a D6 ball on the 45 deg chamfer (`make_part.py`, `SURF_TOOL=ball`): the op's FinalDepth defaults to the bottom of the selected face (z 14), and the drop-cutter clamps the ball's tip there, so the last 1 mm of the chamfer is never touched (0.35 mm left; the tip needs z 13.7). With `SURF_FINAL=12` the chamfer is within the scallop: 0.09 mm worst in z against 0.097 analytic for a 0.9 mm stepover, no gouge. Flat cutter on the same pass: 0.85 mm stair steps. Fixture `test/manufacturing/fixtures/freecad-ball/`.

## Measured tool wear (2026-12-03): NASA Ames milling set
Agogino & Goebel, `mill.zip` from data.nasa.gov ("Milling Wear"). Matsuura MC-510V, face mill with 6 KC710 inserts (called 70 mm; 200 m/min at 826 rpm implies a 77 mm cutting diameter, used), cast iron and steel "J45", ap 0.75 / 1.5 mm, 0.25 / 0.5 mm/rev, each condition twice with fresh inserts; flank wear VB measured between runs. 16 cases, 15 reach VB 0.3 (case 6 has one measurement). Toolpath and lead angle undocumented: modelled as a full-immersion pass of a flat cutter, the same for every case. `time` taken as minutes in cut.

Pipeline: `scripts/nasa-mill-prep.py mill.mat out.json` (one row per run, spindle DC current idle and in-cut levels; the channel clips at 9.995 V) -> `test/manufacturing/fixtures/nasa-mill.json`; `src/manufacturing/cnc/nasa.ts` (analysis, shared with four tests in `cnc.test.ts`); `scripts/nasa-wear.test.ts` prints it and writes `apps/mill/nasa.json`.

| Life to VB 0.3, held out by condition (both runs) | constants | rms error |
|---|---|---|
| load law, life ~ 1/Fe (adopted) | 2 | 22 % |
| load law, exponent fitted (0.92) | 3 | 24 % |
| regression on feed and depth | 4 | 34 % |
| previous law: Taylor in chip thickness per height (a/n = 1.2) | 2 | 61 % |
| two runs of the same condition | - | 14 % |

- Measured life ~ feed^-0.36 ap^-0.98 (pooled). The old law gave feed^-1.2 and no depth effect at all: wear was local to each height of the edge, so a deeper cut only spread it. Depth is the largest effect in the data.
- Life ~ 1 / mean edge load is a fixed wear energy per edge at one speed: Tref 13.0 min (iron), 4.7 min (steel) at 100 N, 200 m/min. The speed exponent cannot be tested here (one speed) and stays EST (n = 0.25).
- Force split from the fresh-tool spindle current (intercept of current against VB, ratios only): I/ap = s (hbar + Kte/Ktc) fits within 2-3 %; Kte/Ktc = 0.070 mm (iron), 0.014 mm (steel); Ktc iron / steel = 0.31. Steel Ktc 2100 MPa is EST, so iron Ktc 650, Kte 46 N/mm; steel Kte 30 N/mm. The large edge share in iron is why feed matters less there; the load law gets both materials with the same exponent.
- Flank wear curve: one three-stage curve VB(t / life) pooled over both materials (`FLANK_WEAR`). With held-out life: 0.053 mm rms up to VB 0.3, 0.13 mm over all 145 points (the accelerating stage varies). The curve shape is fitted on all cases, the lives held out.
- Spindle current rises with VB about equally at both depths (iron 10.2 / 11.5 V per mm, steel 5.9 / 5.2). Flank rubbing across the whole engaged edge would scale with ap; the land is probably concentrated near the insert corner. As an edge-coefficient rise at one life (below): iron 102 / 61 N/mm at ap 0.75 / 1.5, steel 62 / 21 (one case at 1.5).
- Bug found by the integration test: the per-height wear bins were weighted by the engaged fraction of each bin, which counted depth twice (life ratio 4 for a depth ratio 2 with 1.75 mm bins). Every engaged point now wears at the full rate.

## Wear feeding back into force (2026-12-04): PHM 2010 ball cutters
PHM Society 2010 data challenge, raw records (Kaggle copy): Röders RFM760, 6 mm 3-flute carbide ball end mill, stainless HRC52, 10400 rpm, 1555 mm/min, radial 0.125 mm, axial 0.2 mm, one 108 mm pass per cut, 315 cuts per cutter, Kistler dynamometer at 50 kHz, flank wear of each flute after each cut. c1, c4, c6 carry wear labels.

Pipeline: `scripts/phm-means.py <root> out.json` (static mean force per cut, zeroed on the tool out of the cut; the charge amplifiers drift) -> `test/manufacturing/fixtures/phm-means.json` (575 cuts: c4 313, c1 135, c6 127; the rest have no air to zero on); `src/manufacturing/cnc/phm.ts` (analysis, shared with two tests in `cnc.test.ts`); `scripts/phm-wear.test.ts` prints it. `scripts/phm-prep.py` reduces the tooth-period waveforms (below).

- Static force rises 10-15 fold over a life (Fx about 1.7 N fresh, 20 N at the end), the same on all three cutters cut for cut (Fx 4.4-4.9 N at cut 50, 16.7-17.2 N at cut 250), though their measured wear differs: at cut 250, c6's mean flank wear is 30 % above c4's and its fitted life 30 % shorter. The published wear is also one repeated value over c4 cuts 159-197 and c1 cuts 78-100 while the force keeps rising.
- Fit on two cutters, third held out, cuts <= 260 (after ~270 the force levels off and on c4 falls): force linear in the life fraction D (time in cut / life to VB 0.3 under the shared flank-wear curve, 52.9 min pooled): 7-14 % rms of the force. Linear in the model's VB(D): 11-22 %. Linear in measured VB: 16-51 %. Force follows accumulated cutting; flank wear as measured is a noisy proxy for it.
- Direction of the rise: the model's mean force per unit Kte and Kre on this pass (previous pass on either side), under every axis and sign assignment, two non-negative amplitudes against three components: 12 % residual (previous pass right of the feed; 21 % left). Kte rises 116 N/mm and Kre 60 N/mm at D = 1, Kre / Kte 0.52. The dynamometer's x is the feed.
- Model (`mill.ts`, `WorkMaterial.wearEdge`): disk iz cuts with Kte + wearEdge.Kte D(iz) and Kre + wearEdge.Kre D(iz). Life is still charged at the fresh-edge load (the life law and flank-wear curve were fitted on fresh loads and already contain the accelerating stage). `initialWear` starts a program with a worn tool; `wearForces: false` turns the feedback off.
- Constants (`tool.ts` WEAR_EDGE): Kte rise from the NASA spindle current against t / life, mean over cases: iron 81.5, steel 53.4 N/mm; Kre = 0.5 Kte from PHM. 1045 takes the NASA steel values (EST). Aluminium: none (no data).
- Limits: on NASA the fitted Kte rise at ap 1.5 is 0.6 (iron) and 0.3 (steel, one case) of that at ap 0.75, so the total rubbing force barely grows with depth, where rubbing per unit edge length doubles it. PHM is one depth and cannot test this. The rubbing is charged on every engaged height at that height's own D, so it scales with the engaged length; for deep side cuts this may over-predict. PHM's own coefficients for HRC52 are not a material in `tool.ts` (its fresh cutting coefficients are unknown).

### PHM tooth-period waveforms
Fitting the model's tooth-period force (six coefficients, both previous-pass sides, all axis maps, free phase) to fresh-cutter harmonics leaves 41-54 % of the signal (ball) and 71-74 % (flat control), with unphysical coefficients. The dynamometer and fixture resonate at 0.5-1.5 kHz (Fy 0.8-1.5, Fz 0.5-1, all axes about 4 kHz; seen in the noise floor), under the first three tooth harmonics (520, 1040, 1560 Hz).

Fixture-cancelling fit (2026-12-05, `scripts/phm-prep.py` harmonics referenced to Fz's tooth fundamental; fit script not kept in the repo): the fixture's response is the same in every cut while wear changes the input, so one complex gain per axis and harmonic plus the model over the whole life (cuts 3-260, harmonics 1-3), two cutters fitted, third held out. The gains agree across the three hold-outs: |G| about 5 on Fy at 1040 Hz and 2-3 on Fz at 520 Hz, where the noise floor shows the modes. The wear rise comes out at Kte 119-134, Kre 53-61 N/mm, agreeing with the static fit. The fresh coefficients are not identified (Ktc goes to 0; bounded to plausible values they sit on the bounds and the fit worsens), and the held-out Fx residual is 46-60 %; a free linear-in-D model per line, fitted on the held-out cutter itself, still leaves 27 % on Fx. The waveform shape is not validated.

### Runout (2026-12-05)
`mill.ts` `runout` (per-flute radial offsets; `axisRunout(offset, angle, flutes)`): flute j's in-plane chip is min over k of k fz sin(phi) + r_j - r_(j-k) (Kline & DeVor), a flute with no chip leaves the cut (its edge rubbing included), and forces are sampled over a revolution. Tests: zero runout is the nominal cutter; small runout gives a once-per-revolution line linear in the offset (within 5 %; flutes leave the cut near the slot's ends) with mean force and tooth line within 2 %; a flute set back by more than the feed cuts nothing, the next takes a double chip, and power = Ktc x removal rate still holds.

PHM spindle-order lines (every cut; 173 and 347 Hz, below the tooth fundamental): Fx at 1x revolution 2-7 N and Fy at 2x 1-6 N, phase-locked to the spindle (coherence about 1), constant over runs of about 19 cuts and jumping between runs (16-17 runs per cutter), while the tooth harmonics change smoothly. The air before a cut is too short (< 0.06 s) to check that they vanish out of the cut. They do not follow the measured flute-to-flute wear difference (|r| < 0.4). The runs are consistent with runout that changes when the tool is re-clamped (the cause is not documented).

In the model, the runout lines at this cut's tiny chip (in-plane chip under 25 um) come mostly from rubbing: a flute set back by a few um leaves the cut over part of its short arc (27 deg), and its edge force goes with it. Fit (runout offset and angle per run, fresh coefficients global with the wear rise fixed at 116 / 60 N/mm, lines referenced to Fz at 1x, two cutters fitted, third held out with only its per-run runout refitted):
- 1x alone: held-out residual Fx 0.09-0.17, Fy 0.41-0.55, Fz 0.09-0.17 (a constant per run leaves 0.05-0.18). Runout 4-13 um (median 6.5-9.6 per cutter), a plausible range, but 1x is only five numbers per cut against two per run.
- 1x and 2x together: Fx at 2x fails (residual 2.5-2.9). The model's rubbing pulse is short, so its 1x and 2x lines along the feed are about equal, where the measured 2x is a quarter of the 1x on Fx and larger than the 1x on Fy. Fixture gains fitted per axis and order bring it to Fx 0.13-0.22 / 0.75-0.79, Fy 0.28-0.49 / 0.20-0.31, Fz 0.22-0.26 / 0.35-0.57, but only with |G| 0.18 on Fx and 4.7-6.9 on Fy at 347 Hz. The noise floor shows a y/z mode near 347 Hz, but not one that strong (2-3x the 173 Hz floor), so the gains are also absorbing a model shape error. The fresh Ktc is not consistent across folds (1700-3600).
- Runout moves the model's tooth harmonics by about 5 % at 5 um, so it does not explain the Fx tooth-harmonic misfit.
Verdict: PHM shows runout of a few um that changes between runs; the model gives it the right size and the right 1x line, but not the 2x pattern. The 2x line is not explained.

## Not yet
Wear at more than one cutting speed: no open set found (2026-12-03). PHM 2010 and QIT-CEMC (Ti6Al4V, figshare 27323346) are single-speed; Mondragon MU-TCM (316L and GG30, 50-200 m/min, doi 10.48764/3hdp-gf23) varies speed but measures VB once per test after unmeasured roughing, with edges reused across speeds; the Hannover cast-iron set (Mendeley zpxs87bjt8) keeps parameters fixed. n stays EST. Chip-thickness-dependent coefficients (the immersion trend above). Inverse filtering of the dynamometer FTF before comparing peaks. Measured waveforms for a ball cutter (the PHM set is behind fixture resonances; the geometry is checked against exact identities and the direction of the wear force only). Runout's 2x line on PHM (above), chatter (frequency response, stability lobes), thin-wall workpiece compliance through `solid/gpuVoxel.ts`, GPU stock. Fusion 360 output (only FreeCAD so far). Center-cutting limits (a plunge with a non-center-cutting flat is not flagged as such).
