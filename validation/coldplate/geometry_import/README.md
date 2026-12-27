# Geometry import: cold plates from STL / OBJ / GLB

`packages/physics/src/coldplate/geometry.ts` turns triangle meshes into a conjugate heat-transfer problem (`ChtProblem`).
The input is one mesh per part: metal body, coolant volume, lid, and so on.
The output goes to the same `solveChtGpu` as the built-in cases.
The mesh readers in `src/mesh/io.ts` are shared with the fire solver.

```ts
const p = importPlate({
  parts: [{ name: "body", mesh: body, material: 0 }, { name: "coolant", mesh: fluid, material: 1 }],
  units: "mm", materials: [{ name: "copper", k: 390 }, { name: "water", k: 0.6 }], fluidMaterial: 1,
  coolant: water, Tin: 298.15,
  ports: [{ side: "y-", near: [6, 4.5], kind: "inlet", flowRate: 5e-6 }, { side: "y-", near: [62, 4.5], kind: "outlet" }],
  heaters: [{ side: "z-", rect: [19, 49, 0, 25], power: 200 }],
  cellSize: 0.5e-3,
});
const r = await solveChtGpu(device, p, {});
const m = importedMetrics(p, r.flow.vel, r.flow.p, r.T); // dp, heater max/mean, R, outlet flows
```

## How it works

### Grid

Every plane that carries an axis-normal face of the mesh becomes a grid face. Each gap between planes gets cells of about `cellSize`, with at least `minCells` per gap.
On machined plates this makes walls, fins, floors and lids body-fitted, as in the hand-built cases.
Curved and oblique surfaces (pins, bends, fillets) cut cells; see Cut cells below.
Planes closer than `mergeGap` are merged so that no sliver cells form.

### Cells

Each part is filled by casting a ray along x through every column of cell centres. A cell is inside when the part's winding number at its centre is positive.
- Overlapping shells, such as a union exported as separate bodies, still come out as a union.
- Inverted normals are detected from the signed volume.
- Columns where the winding number does not return to zero are counted as leaks in `diagnostics.leaks`; a leak means the mesh is not closed.

Parts are painted in order, so later parts overwrite earlier ones.

### Ports

Where the coolant reaches the parts' bounding box it is open.
- Each port picks one opening by its side, plus `near` when a side has more than one.
- The opening is extruded outward as a straight stub of length `extend`.
- An inlet gets velocity = flow / opening area as it is on the grid, so the mass flow is exact.
- An outlet gets a fixed pressure.
- Openings that are not ports are closed off by the surroundings.

### Cut cells

A cell is coolant or solid by its centre, so a curved wall is stair-stepped at the cell level. Each
fluid cell whose neighbour along an axis is solid also records where the mesh surface crosses the
line between their centres (`cutCellWalls`, one ray per line of cell centres and axis, against every
triangle). With that distance:
- the flow's wall shear on the velocity nodes beside the wall uses the true wall distance
  (Shortley-Weller), on the GPU and CPU solvers alike;
- the conduction between the coolant cell and the solid cell splits its series resistance at the
  true interface instead of the shared face.

Walls that lie on a grid face get no entry, so body-fitted plates are unchanged to the last digit.
Face areas and cell volumes are still those of whole cells. `cutCells: false` turns it off.

`cutCells: "apertures"` (2026-12-06) adds partial areas for the flow (`cutCellApertures`, FAVOR):
each velocity face gets its open fraction and each cell its coolant fraction, sampled on 8 x 8 lines
per cell section along each axis (layered parts resolved per sample: the last part containing a point
decides). Cells that are partly coolant are flow cells; mass fluxes, the pressure force and diffusion
through partly blocked faces scale with the open fractions, and the blocked part of a control-volume
face is a wall at the distance from the node's open part. The coolant then flows around the curved
surface instead of around whole blocked cells, which matters once separation from a curved wall sets
the losses: on the turbulent pin-fin array (`../pinfin_ames`) stair-stepped pins trip early separation
(f 43% high, in OpenFOAM too on castellated pins) and apertures bring f to within 4% of the reference
SST. Cells keep their material by centre for conduction (with the cut-cell wall distances), and inlets
get velocity = flow / open area. For laminar wall friction the wall distances alone are slightly more
accurate (round pipe below), so they stay the default.

### Heaters

A heater is a flux footprint on a side of the box, spread over the solid faces it covers.

## Validation (`run_import.ts`)

| Check | Result |
|---|---|
| Hand-built Z, U and I plates: each painted box voxelised onto the plate's own grid (unit test) | identical materials, cell for cell |
| U plate meshes (mm), `importPlate` (unit test) | coolant volume exact to 1e-9; 2 openings found; inlet velocity = Q / port area; heater area exact |
| U plate, 0.3 L/min, 5 mm stubs: STL files written, read back and solved | see the grid study below |

### Curved walls: round pipe, stair-stepped against cut cells (`run_pipe.ts`, 2026-12-05)

Laminar pipe at Re 10, Pr 10, 20 D long, in a block held at fixed temperature that conducts across
but not along the pipe (an isothermal wall). Developed Fanning fRe against 16 and Nu_T at x/D 16
against 3.657, at two alignments of the grid against the pipe.

| D/h | Offset | fRe stepped | fRe cut cells | Nu_T stepped | Nu_T cut cells |
|---|---|---|---|---|---|
| 8 | 0 | −8.67% | −3.65% | +0.99% | +0.12% |
| 8 | 0.37 h | +6.31% | −1.64% | +2.64% | −1.62% |
| 16 | 0 | −5.80% | −0.67% | +0.44% | −0.16% |
| 16 | 0.37 h | +2.26% | −0.41% | +0.76% | −0.39% |
| 32 | 0 | −1.04% | −0.17% | +0.13% | −0.03% |
| 32 | 0.37 h | +0.93% | −0.12% | +0.18% | −0.08% |

Stair steps give errors whose sign and size depend on how the grid happens to fall on the wall.
With cut cells the friction error has one sign and falls about fourfold per refinement (second
order), and is under 1% from 16 cells across. The rest, at D/h 8, is the flow area: whole voxel
cells carry the flow, and their area differs from πR² by a few percent. Area fractions on faces
(the FAVOR approach) would remove it and are the next refinement.

The GPU flow solver gives the same dp/dx as the CPU one to every printed digit (test/coldplate/gpu/cutcell.test.ts).

With apertures (`MODES=apert`, 2026-12-06; 8 x 8 samples per cell section):

| D/h | Offset | fRe apertures | Nu_T apertures |
|---|---|---|---|
| 8 | 0 | +0.07% | −1.21% |
| 8 | 0.37 h | +2.53% | −2.28% |
| 16 | 0 | +1.66% | −0.87% |
| 16 | 0.37 h | +1.57% | −0.88% |
| 32 | 0 | +0.54% | −0.27% |
| 32 | 0.37 h | +0.92% | −0.41% |

The flow area is now exact up to sampling (with 4 x 4 samples the D/h 8 offset-0.37 error was +4.7%),
but the wall shear in cut cells comes from estimated distances (A h / 2 from each node's open part)
rather than the exact crossings, so the friction error falls only about first order and from D/h 16
on is larger than with the wall distances alone. Heat transfer is barely affected by the coolant that
now passes through cut cells whose centre is in the block (those cells keep the block's single
temperature).

Laminar cylinder, Re 40, Cd (`run_cylinder.ts`, GPU; Dennis & Chang 1.522, Fornberg 1.498; the domain
is 60 D across): stair-stepped 1.565 / 1.541 / 1.533 at D/h 8 / 16 / 32, cut-cell wall distances
1.551 / 1.528 / 1.527, apertures 1.526 / 1.528 / 1.526 -- grid-independent from D/h 8.

### Vortex shedding past a cut-cell cylinder, Re 100 (`run_cylinder_shed.ts`, 2026-12-12)

This is a 2-D laminar case, time-stepped with GPU BDF2 at dt = 0.4 h/U under the linear-upwind default. Statistics are taken over t = 90-150 D/U. Cd comes from the x-momentum balance over the domain, corrected by the domain's dM/dt, which stays below 2e-7 q.

| D/h | Walls | Cd | Pressure / viscous | St |
|---|---|---|---|---|
| 16 | stair-stepped | 1.373 | 1.085 / 0.289 | 0.164 |
| 16 | apertures | 1.380 | 1.062 / 0.318 | 0.167 |
| 32 | stair-stepped | 1.353 | 1.041 / 0.312 | 0.166 |
| 32 | apertures | 1.350 | 1.021 / 0.329 | 0.167 |

References for the unconfined cylinder: Cd 1.33-1.35 and St 0.164-0.165 (Williamson; Park, Kwon & Choi; Henderson). The domain is 30 D across, which adds about 2-3% to Cd.

Cut-cell walls carry unsteady separated flow correctly. This case cleared them in the Ames pin-fin diagnosis (`../pinfin_ames/README.md`). Log: `run_2026-12-12_shed_re100.log`.

### Curved walls in cross flow: square pin array (`run_pins.ts`, 2026-12-05)

Pins are the case cut cells exist for, and there the flow crosses the curved walls instead of running
along them. The setup:
- creeping flow (Re ~1e-4) through a square array of round pins at solid fraction c;
- six pins in a row between two symmetry planes, uniform inflow, nz = 1;
- the pressure drop per pitch over the middle two pins gives the permeability k = μ U P / Δp.

The reference is the Sangani & Acrivos (1982) dilute expansion for transverse flow through a square
array, k / a² = (−ln c − 1.476 + 2c − 1.774c² + 4.076c³) / 8c. Two caveats:
- The series stops at c³. The next term is ~0.1% or less at c ≤ 0.1, but could be ~2% at c 0.2.
- The coefficients are as later papers cite them; they were not read from the 1982 original.

Each grid was run at two alignments of the grid against the pins. Cells per pin diameter (D/h) are given in the first column.

| c | D/h | Offset | k stepped | k cut cells |
|---|---|---|---|---|
| 0.05 | 8.1 | 0 | +0.07% | +0.84% |
| 0.05 | 8.1 | 0.37 h | −1.39% | −0.26% |
| 0.05 | 16.1 | 0 | −0.84% | −0.31% |
| 0.05 | 16.1 | 0.37 h | −0.29% | −0.03% |
| 0.1 | 11.4 | 0 | −7.18% | −3.20% |
| 0.1 | 11.4 | 0.37 h | −2.56% | −0.34% |
| 0.1 | 22.8 | 0 | +1.80% | +0.06% |
| 0.1 | 22.8 | 0.37 h | +0.97% | −0.18% |
| 0.2 | 16.1 | 0 | −2.88% | −1.62% |
| 0.2 | 16.1 | 0.37 h | −1.88% | −1.07% |
| 0.2 | 32.3 | 0 | −2.29% | −1.75% |
| 0.2 | 32.3 | 0.37 h | −1.74% | −1.57% |

**Where the reference is exact (c ≤ 0.1):**
- Cut cells are within 0.3% from about 16 cells per diameter, at both alignments.
- Stair steps are off by up to 1.8% at 23 cells per diameter, with a sign that depends on alignment.
- At 11 cells per diameter, the c 0.1 offset-0 case is the worst: −3.2% with cut cells and −7.2% stepped. That remainder is the flow area through the gaps between pins, which whole cells quantise, the same as in the pipe.

**At c 0.2:** both wall treatments converge to the same −1.6 to −1.75%. That matches the size of the missing c⁴ term, so it measures the reference rather than the solver.

### Grid study: U plate, 0.3 L/min, 5 mm stubs (2026-12-04)

| Grid | Cells | dp (kPa) | R (mK/W) | Flow spread | Time |
|---|---|---|---|---|---|
| Hand-built, scale 1 | 173k | 0.18 | 140.0 | 18.2% | 25 s |
| Hand-built, scale 1.5 | 562k | 0.19 | 139.2 | 20.2% | 208 s |
| Hand-built, scale 2 | 1.25M | 0.19 | 139.0 | 23.8% | 392 s |
| Imported, 0.5 mm | 168k | 0.17 | 139.4 | 33.4% | 18 s |
| Imported, 0.33 mm | 590k | 0.19 | 133.9 | 35.1% | 94 s |
| Imported, 0.25 mm (time-averaged) | ~1.2M | 0.19 | 133.8 | 35.1% | 467 s |

The imported grids converge: 0.33 and 0.25 mm agree on dp, R and spread.
The hand-built family has not converged in flow split by scale 2; its spread is still rising (18 → 20 → 24%).
- Its header cells cluster toward the channels and coarsen toward the end walls, which is where the port jet crosses the header.
- The uniform imported grid resolves that jet, and gets about 35% maldistribution and an R about 4% lower.

So the baseline's demo-plate flow splits are under-resolved, not wrong in the importer.

At the finest imported grid the steady solve stalled. The new laminar time-averaging fallback took over (fluctuation 2.9% of max |u|) and agrees with the steady 0.33 mm result.

## Findings while building this

1. **Multigrid coarsening dropped port outflow** (`stencil/mg.ts`). This is now fixed.
   - Energy assembly stored advective outflow through the outlet in the boundary conductance `gb`. Coarsening puts `gb` in series with half a cell of conduction, which reduced the outflow on coarse levels to almost nothing. Coarse rows at the outlet then lost diagonal dominance: a margin of −655 on level 3 of the imported plate, and −48 on the hand-built plate.
   - The f32 GPU V-cycle diverged (residual 1 → 1e13 on the first solve) on the imported plate. The hand-built plates happened to survive it.
   - The k-ω equations (`rans.ts`, and `unpackLevel` for the GPU SST) had the same problem, also with their source, relaxation and penalty terms.
   - These terms now live in `Level.sp` and are summed onto coarse cells. Every level's worst margin is now round-off, and the upwind energy solve converges in 10 passes of 4–9 iterations each.
2. **`plateMetrics` dp was wrong for U ports.** It averaged pressure over every coolant cell on the inlet's side, and for U ports that side includes the outlet. The U-plate dp values in BASELINE.md (0.10 and 0.70 kPa) were therefore about half the true value. It now averages over the inlet patch only.
3. **Long outlet stubs at port Re ≈ 1250 stall steady SIMPLEC.**
   - With 20 mm stubs, the imported U plate's steady solve stalls with a mass residual of about 3e-2.
   - The hand-built plate converges at scale 1, but every coupling stalls at scale 1.5 and 2.
   - A steady state does exist. Time-stepping reaches it: the fluctuation about the mean fell from 12% to 1e-4 of max |u| over 10 couplings. So this is SIMPLEC stalling, not unsteady flow.
   - `solveChtGpu` now falls back to stepping in time and averaging (`unsteadyAverage`, on by default for laminar flow), and returns to steady solves once the fluctuation is below 1e-3.
   - The result reports `unsteady: { steps, fluctuation }`. Above about 1e-3 the outputs are time-averages of a genuinely unsteady flow.
   - 20 mm stubs: R 139.0 mK/W, dp 0.19 kPa, spread 37.7%, consistent with the 5 mm stub runs above; it reaches a steady state (fluctuation 7.6e-4) in 168 s.
   - The same fallback now rescues the hand-built laminar U plate at 1 L/min, which stalled in all 12 couplings in the 2026-12-03 baseline.
4. **The f64 projection of an averaged field diverged** (`flow.project`, `stencil/krylov.ts`).
   - An averaged field is already nearly conservative (right side about 1e-10). The fixed relative tolerance of 1e-12 then sat below round-off, and MG-preconditioned CG broke down; velocities reached 1e11, and NaN in one run.
   - The projection tolerance is now what the energy equation needs (imbalance about 1e-14 of the inflow).
   - `pcg` now returns its best iterate if it diverges, and reports the true final residual. Before, it returned the residual measured before its last inner loop.
