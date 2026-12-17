# Blanket thermal-hydraulics: reduced-order model and verification

`@stonelab/physics/blanket-thermal`: steady thermal-hydraulics of a FLiBe
immersion blanket's double-walled vacuum vessel (W 1 cm | Inconel 718 1 cm | FLiBe
channel 2 cm | Be 1 cm | Inconel 718 3 cm) and its cooling channel. Pure TypeScript on
the CPU. It takes ~1.8 ms per evaluation (Node 20, 48 stations per branch), so a UI edit
can re-run it live. The default design is StoneLab's example vessel (`EXAMPLE_SHAPE`, `EXAMPLE_LAYERS`,
`EXAMPLE_HEATING_MW` in `model.ts`): round numbers of our own, not a model of any device.

## Layout: generic core, thin blanket wiring

| Module | What it is | Fusion-specific? |
|---|---|---|
| `src/thermal/materials.ts` | k(T) polynomials with Kirchhoff transforms (W, Inconel 718, Be). FLiBe property sets: Romatoski 2017, ORNL-4658, Sorbom Table 5 | no |
| `src/thermal/slab.ts` | Steady 1-D multilayer conduction: k(T), uniform or exponential q''', contact resistance, flux/temperature/convective faces, interior peaks, profile sampling | no |
| `src/thermal/convection.ts` | Dittus-Boelter, Gnielinski, Petukhov friction, laminar plates, Hartmann/Stuart | no |
| `src/thermal/channel.ts` | Coolant energy balance and pressure drop along a duct, with the wall model supplied as a callback | no |
| `src/blanket-thermal/geometry.ts` | Miller-D contour, poloidal stations, offset-layer volumes | Miller shape |
| `src/blanket-thermal/model.ts` | Design type, defaults, `evaluate()` | yes (thin) |
| `src/blanket-thermal/assumptions.ts` | `ASSUMPTIONS`, every assumption as a string for the demo | yes |

Reuse check: Heat3D/`HeatSolver` (the GPU explicit 3-D diffusion with constant per-cell
k) solves a different problem: transient, grid-based, no T-dependent k, no convection.
webgpu-compute-kit and wasm-compute-kit (FFT, Poisson, multifrontal LU, collide) have
no steady 1-D conduction, property or correlation code. The model has no linear system
to solve, so there was nothing to reuse. The generic pieces are new in `src/thermal/`.

## Method

For each poloidal station (48 per branch at segment midpoints, plus each branch outlet):

* **Inner stack** (W + inner VV). The plasma-side flux q_s is given. The far face is a
  film at the local bulk temperature. The heat flux q(x) is known in closed form (q_s
  plus the cumulative generation), and the Kirchhoff transform Θ(T) = ∫k dT turns the
  temperature into Θ(T(x)) = Θ(T_wall) + ∫_x^L q dx. One Newton inversion of Θ per point
  gives an exact result: there is no mesh.
* **Outer stack** (Be + outer VV). Film to the channel on one side, film to the bulk
  blanket on the other. A secant iteration on the split of the heat converges in 3-6
  steps.
* **Channel**. The pump inlet is at the top. Two branches (outboard and inboard) run
  to the bottom. T_out = T_in + Q/(ṁ c_p) per segment. Properties are taken at the
  segment-midpoint bulk temperature. The flow split is set by equal branch Δp. Velocity
  is ṁ/(ρ·2πR·gap), so it varies around the loop.
* **Per-region heating** (MW) is spread as P·f(θ)/A_fw per unit first-wall area. The
  default f = 1 (poloidally uniform). The depth shape is exp(−depth/λ) within each
  layer, normalised so the layer total is exact.

## Verification

| Check | Result |
|---|---|
| Single layer, uniform q''', flux + film (closed form) | max rel. error 3.7e-16 |
| 3 layers + contact resistance, T + film (secant path) | 2.1e-16 |
| Exponential q''' (closed form) | 6.2e-16 |
| Linear k(T) (exact quadratic Kirchhoff) | 2.1e-16 |
| Two convective faces (outer-stack configuration) | 2.2e-16 |
| W cubic k + Inconel linear k + exponential q''' vs an independent finite-volume solve (Picard) | 8.0e-4 / 2.0e-4 / 5.0e-5 / 1.3e-5 K at 100/200/400/800 cells: 2nd-order convergence to the Kirchhoff solution |
| Interior peak (zero-flux point) vs brute-force max over 20 001 points | +3.5e-8 K |
| Global energy balance (surface + all layers = to channel + to bulk) | rel. residual ≤ 4.5e-16 |
| Stations per branch 48 vs 384: peak Inconel, channel outlet | within 0.05 K, 1 mK (`model.test.ts`) |
| Hand-calculated Dittus-Boelter, Gnielinski, Petukhov values | within 1e-3 |

## Timing (Node 20, this machine)

| Configuration | ms per evaluation |
|---|---|
| Default: equal-Δp split, 48 stations/branch | 1.8 |
| Equal-mass split | 0.52 |
| Equal-Δp, 96 stations/branch | 3.7 |

## Assumptions and limitations

The full list is `ASSUMPTIONS` in `src/blanket-thermal/assumptions.ts`. The ones that matter most:

* **Heating shape.** The exponential-in-depth profile (λ = 10 cm) and the poloidal
  uniformity are assumptions; OpenMC gives region totals only. The depth shape is
  worth ±3 K. A poloidal peaking is worth tens of K.
* **Property provenance.** ORNL-4658 Table 8.1 (FLiBe μ, k, c_p, ρ, σ, freezing point)
  was verified from the local copy. The Romatoski 2017, Special Metals 718, ITER W and
  CRC Be values were recalled, not re-read. The FLiBe values agree with ORNL and with
  Sorbom Table 5 at 950 K.
* **Steady, planar, unirradiated, perfectly bonded.** The model has no transients, no
  curvature in conduction and no irradiated conductivity. The W tile is perfectly
  bonded by default.
* **Channel.** Toroidally continuous, with no ribs or support columns. Flow is fully
  developed and both walls share one h. There is no wall-viscosity correction
  (conservative). MHD is diagnosed only (Hartmann and Stuart numbers, Re/Ha).
* **Limits.** Inconel 718 at 923 K (650 °C) is a long-term γ'' stability limit, not a
  code allowable. W recrystallisation is set at 1473 K. Thermal stress, creep-fatigue,
  corrosion and tritium are out of scope.

## 2-D (R, Z) field: `evaluate2D` (field2d.ts)

The 2-D field is a steady axisymmetric conduction solve through the two solid bands:
W + inner Inconel, and Be + outer Inconel. Each band is a poloidally periodic ring of
normal offsets from the Miller first wall. It is driven by the transport's (R, Z)
heating map and cooled by the 1-D channel model. The map is an input argument: a plain
typed array plus `{r0, z0, h, nr, nz}` in cm, stride 2 for the raw `GpuTallies.map`. No
neutron-module import is needed. The tests run it on an analytic example map
(`test/blanket-thermal/fixtures/example_map.*`, written by `make-example-map.ts`).

**Core: `src/thermal/axisym.ts`** (generic). Finite volumes on a curvilinear
logically rectangular band in (R, Z):
* volume and face areas of revolution (2πR), two-point fluxes;
* k(T) by Picard iteration;
* mixed flux / film boundary per face;
* optional periodic direction, and `offsetBand` to build a band from a curve plus depths.

The linear solves go to StoneLab's existing `GridSolver` (`ehd/linsolve.ts`): a
nested-dissection multifrontal LU on the grid layout, with the periodic direction cut
twice. Later Picard steps reuse the previous factors as a GMRES preconditioner. It runs
on wasm-compute-kit's `Multifrontal` whenever a frontal engine is installed. I tried
`HeatSolver`/apps/heat first and did not use it. It is explicit GPU time-stepping on a
uniform grid with fixed per-cell k: it cannot represent 1-cm curved layers, and a
steady state would need ~10^5 steps.

**Coupling.** Poloidal cells line up one-to-one with the 1-D stations. The loop:
1. The 1-D model, run with the map's poloidal shape, gives bulk T and film h.
2. Both bands are solved with those films.
3. The channel is re-marched with the heat the 2-D walls actually deliver.
4. Steps 2-3 repeat until the bulk temperatures move by less than 1 mK. This takes 2
   iterations.

**Sub-grid rule (assumption D2).** The map's 2 cm cells are coarser than the 1 cm layers.
So the map sets only each layer's poloidal distribution:
* Each map cell's heat is split among layers by depth overlap along the wall normal.
* The cell's volume counts only its non-plasma part, so first-wall dilution cancels.
* Heat and volume are binned by nearest first-wall point and box-filtered poloidally
  (±10 cm).

Layer totals come from the per-layer tallies. The depth profile within a layer is the
exp(−depth/λ) of H3.

### Verification

| Check | Result |
|---|---|
| Manufactured axisymmetric solution: curvilinear periodic band, Inconel k(T), film + flux faces | max error 0.063 / 0.016 / 0.0042 / 0.0011 K at 4×32 … 32×256 cells: second order |
| Planar, poloidally uniform limit vs the 1-D model, station by station (geometry ×1000) | max diff 0.21 K (4 cells/cm) → 0.05 K (16 cells/cm) |
| Same comparison at ×100 / ×10 / ×1 (real curvature) | 0.08 / 0.48 / 6.6 K: the curvature effect grows as the geometry shrinks |
| Energy balance (sources + plasma flux = to channel + to bulk) | ≤ 1e-14 |
| Mesh: 96 → 384 stations per branch, 2 → 8 radial cells per cm | peak Inconel within 0.1 K and 0.7 K |

**Timing** (Node 20, warm; the first call also pays JIT and the symbolic analysis, ~0.2-0.4 s):

| Configuration | ms |
|---|---|
| 96 stations/branch, 4 cells/cm (4608 unknowns), with the 0.5 cm field export | 68 |
| Same, no export | 61 |
| 48 stations/branch | 30 |

**Field export.** `result.field` follows the MapGrid convention:
* `{grid: {r0, z0, h, nr, nz} cm, T: Float32Array, region: Int8Array}`.
* `T[j*nr + i]` is in K at the cell centre, NaN outside the vessel.
* Region codes: 1 fw, 2 vv_in, 3 channel (bulk T), 4 be, 5 vv_out.
* The default grid is 0.5 cm over the vessel's bounding box (488×868). Pass
  `exportGrid` (e.g. the transport's own grid) to match the page's map, or null to skip.
* `result.stations` gives per-station bulk T, h, W-face and inner-Inconel peak along
  the first wall. `result.shape` gives the per-layer poloidal heating shape used.

### Zero-thickness layers

A layer of zero thickness is absent in both the 1-D model and the 2-D field (for
example, the library's "No Be multiplier"). It contributes no conduction and no contact
resistance.
* **Heat it still carries** (only with `heating.mode: "total"`) goes in as a surface
  source where the layer sits. This is the thin-layer limit.
* **2-D mesh.** The layer drops out of the mesh. A layer thinner than two cells gets one
  cell instead of two, so there are no sliver cells.
* **A whole band can vanish.** Without fw and vv_in, the plasma flux goes straight
  through the film into the channel. Without be and vv_out, the channel exchanges with
  the bulk blanket through the two films in series.
* **Peaks** of absent layers are NaN, and absent layers drop out of the margins.

`test/blanket-thermal/zero-layers.test.ts` covers be = 0, W = 0, vv_in = 0 and each band
gone, in both heating modes. It checks the 1-D and 2-D energy balances, and that a
1e-4 cm layer matches the zero case: peaks within 0.05 K in 1-D and 0.1 K in 2-D. A
channel of zero thickness is rejected with a clear error.
