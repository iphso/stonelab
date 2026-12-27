# Rung 21: flow through a 90° square bend (NASA CR-3367), laminar and turbulent

Serpentine cold plates turn their channels through bends. A bend's centrifugal pressure gradient drives a pair of Dean vortices. These move the fast core toward the outer wall and pile slow fluid against the inner wall, and that sets the heat transfer and pressure loss downstream of every turn. This rung tests two things together:
- the three-dimensional secondary flow;
- the cut-cell treatment of curved walls on the Cartesian grid. The bend's inner and outer walls are the first curved channel walls in the ladder; the pins of rung 17 are bodies in a flow, not channel walls.

**Reference data.** Taylor, Whitelaw & Yianneskis, *Curved ducts with strong secondary motion: velocity measurements of developing laminar and turbulent flow*, NASA CR-3367 (1981); also J. Fluids Eng. 104 (1982) 350. The report is public on NTRS (19810007898).
- **Geometry:** a 90° bend of square section, D = 40 mm, mean radius 92 mm (r_i = 72, r_o = 112 mm; radius ratio 2.3), with straight ducts up- and downstream.
- **Flow:** water at 20 °C, Re 790 (V_b = 19.8 mm/s, Dean number 368). The flow enters the bend still developing: the boundary layers at x_H = −0.25 are a quarter of D thick.
- **Measurements:** streamwise velocity by LDV on a 5 × 10 grid over the half cross-section, at 8 stations from x_H = −0.5 (0.5 D upstream of the bend) through θ = 30°, 60° and 77.5° to x_H = +2.5 downstream.
- **Uncertainty:** < 1% (up to 3% in steep gradients); V_b ±0.8%.
- **Transcription:** Table I is in `data/laminar_re790_U.json`, read from the scanned report and checked value by value against the page images.

**Set-up** (`run_bend.ts`, GPU SIMPLEC):
- **Domain:** half the span (symmetry plane z = 0). The bend lies in the x-y plane, with the straight ducts' walls on grid faces.
- **Curved walls:** the bend's two curved walls cut the Cartesian cells, as apertures and volume fractions from a swept-square coolant mesh (`cutCellApertures`, `fluidInside`).
- **Inflow:** uniform velocity at 400 mm (10 D) upstream of the bend. That length is the one fitted input: it reproduces the measured profile at x_H = −0.5 (RMS 0.05 V_b). Lengths of 200, 300 and 600 mm fit that station worse.
- **Outflow:** static pressure 5 D downstream.
- **Grids:** uniform h = 2, 1 and 0.67 mm in the bend and cross-section (20, 40 and 60 cells across D), with 2h streamwise cells along the straight ducts.

**OpenFOAM v2412 reference** (`openfoam/`):
- The same domain, inlet and outlet, on a body-fitted blockMesh with arc edges and the same cross-section and bend spacing: 44k, 356k and 1.2M cells.
- simpleFoam (SIMPLEC, `consistent yes`), laminar, linearUpwind, run on 8 MPI ranks.
- Velocities are probed with cellPoint interpolation at the same 400 points.

## Results (`run_2026-12-07_h*.log`, `openfoam/results_2026-12-07.txt`)

RMS of U/V_b over the 400 measured points, and the loss coefficient K = Δp / (½ρV_b²) between x_H = −0.5 and +2.5:

| h (cells across D) | This solver (cut cells): RMS | This solver: K | OpenFOAM (body-fitted): RMS | OpenFOAM: K |
|---|---|---|---|---|
| 2 mm (20) | 0.101 | 1.228 | 0.091 | 1.091 |
| 1 mm (40) | 0.072 | 1.082 | 0.070 | 1.061 |
| 0.67 mm (60) | **0.070** | **1.053** | **0.067** | **1.053** |

**Agreement with OpenFOAM.** On the finest grid the two codes agree to 0.003 V_b RMS against the data and to 0.1% in K. Each station's RMS also agrees to within 0.011. The comparison was made after both solvers had converged.

**Agreement with the measurements.** The error left over is the same in both codes, so it comes from the experiment's inflow, not from the discretisation.
- At the most downstream bend stations it is 0.05-0.08 V_b, the same size as the 0.05 already present at the inlet station x_H = −0.5.
- The uniform-inlet entrance flow is close to, but not exactly, the tunnel's.
- The profiles match feature by feature: the core moving outward, the low-speed region against the inner wall growing from θ = 60° and bulging toward the symmetry plane, and the side-wall jets at x_H = +0.25.
- At every station, the sum of the measured values over the 50 points is within ±3% of the computed sum (the flow-rate check in the logs).

**Coarse grids.** At 20 cells across D the stair-free cut-cell walls still cost accuracy: K is +17% from its converged value, against OpenFOAM's +4% on its body-fitted mesh. At 40 cells it is +2.7% (OpenFOAM +0.8%), and at 60 the difference is gone.

**Cost.** To a momentum residual of 1e-6 (the same answers as 1e-8):
- This solver, one GPU: 14 s at 40 cells, 98 s at 60 cells.
- OpenFOAM, 8 CPU cores, at residualControl p 1e-5 / U 1e-6 (unchanged answers): 22 s and 157 s.

This is even though 73% of this solver's Cartesian cells are solid: the bounding box of an L-shaped duct. Skipping inactive blocks would remove most of that cost.

## Turbulent Re 40 000 (`run_2026-12-07_re40000_lu_h*.log`, `openfoam/results_re40000_2026-12-07.txt`)

**Data and set-up**
- Data: the same bend at V_b = 1.0 m/s, De 18 700, with LDV at 6 stations (371 points, to 0.95 of the half span) and 24 wall-pressure taps. These are Tables II and III, transcribed into `data/turbulent_re40000.json` and checked against the page images.
- Model: SST with the k-based wall function (OpenFOAM's nutkWallFunction), linear-upwind convection (`RE=40000`; both are the turbulent defaults).
- Inflow: uniform, with 3% intensity and a 0.1 D length scale, at the same 400 mm upstream.
- OpenFOAM reference: kOmegaSST, nutkWallFunction, linearUpwind, the same inflow, on the body-fitted mesh.

| h (cells across D) | Ours: velocity RMS (U/V_b) | Ours: Cp RMS | Ours: K | OpenFOAM: velocity RMS | OpenFOAM: Cp RMS | OpenFOAM: K |
|---|---|---|---|---|---|---|
| 2 mm (20) | **0.090** | 0.081 | 0.269 | 0.161 | 0.073 | 0.260 |
| 1 mm (40) | 0.102* | 0.082* | 0.274* | **0.073** | **0.030** | **0.221** |
| before (1 mm, van Leer, Spalding) | 0.135 | 0.164 | 0.365 | | | |

\* SST settles to a small cycle (dNut 4e-5) and stops at its 1500-update limit (7 min); OpenFOAM's 6000 iterations (19 min on 8 cores) also stop short of its residual target.

**What agrees.** Through θ = 71° the wall pressures follow the data tap by tap (within 0.03 at 0° and 45°, 0.06-0.1 at 71°), and the velocity profiles to 0.04-0.10 V_b. At 20 cells across D this solver's velocities are closer to the data than OpenFOAM's (0.090 against 0.161) and its loss is OpenFOAM's (0.269 against 0.260).

**What does not, yet.** At 40 cells OpenFOAM's loss falls to 0.22 and its 90° wall pressures to within 0.02 of the data; ours stays at 0.27, with the 90° taps 0.1-0.2 low. The measured loss is "about one fifth of the velocity head" (report, conclusions). Our 20- and 40-cell answers are the same, so this is not a grid effect.

### How the gap was found (2026-12-07)

This rung first gave K 0.37 against OpenFOAM's 0.22 at 40 cells. Each candidate was tested in isolation:

1. **Not the eddy viscosity.** OpenFOAM's ν_t field, frozen into this solver (`FROZEN=` in `run_bend.ts`), left the loss unchanged (K 0.426 against 0.432 at 2 mm). Streamwise bins of total pressure (`BINS=1`, and `openfoam/` fields) showed both codes losing at the same rate in the straight duct and this solver losing twice as fast through the turn, steadily from θ = 6°.
2. **Not the laminar wall shear.** Stokes flow round the bend's annulus (`annulus.ts`, exact solution, walls cut at every angle): the flow rate is within 2.3% at 20 cells and 1.4% at 40.
3. **Not spurious pressure forces.** A body force held against an oblique cut wall gives velocities at round-off (`tilted_channel.ts STILL=`).
4. **The convection scheme.** The exact free vortex u_θ = Γ/r between the bend's radii, put into the discrete momentum equations with μ = 0 (`annulus.ts VORTEX=1`), measures the scheme's spurious power. Central differencing does no work. The van Leer limiter does (−2.7 ρU³A round the annulus): it clips to first-order upwind wherever a Cartesian velocity component has an extremum, which in a turning flow is everywhere. Next to the cut walls it also used a closed face's 0 as the upwind value, and that part did not fall with the grid. Linear upwind (OpenFOAM's), central beside a closed face, brings this to 1e-3 (`vortex_power.test.ts`). The bend's K went from 0.365 to 0.298 at 40 cells.
5. **The wall function in cut cells.** A plane channel whose walls cut the cells at a fraction of a cell (`tilted_channel.ts`, aligned walls, OFF = 0.25-0.9) had 10% (half cells) to 25% (10% cells) more friction than the same channel with its walls on grid faces, with Spalding's law. A cut cell's node sits in the buffer layer or the sublayer, where the SST's own velocity follows the log law. The k-based wall function holds −3% to −10% for cut fractions to 0.75. The bend's K went from 0.296 to 0.269 at 20 cells.

Tried and reverted:
- per-axis wall-function force scaling;
- the partial-wall shear distance;
- the SST wall distance in small cut cells;
- Spalding's law taken one cell off the wall (−11% to −15% in the channel);
- stair-stepped cells with Shortley-Weller wall distances (K 0.63).

**Open.** The remaining 0.05 in K at 40 cells, and very small cut cells under the k-based wall function (+18% friction at a 10% cut), are the next items for turbulent turns on Cartesian cut cells.

### Closed-face convection (2026-12-16)

Rung 22's energy budget traced the remaining turbulent loss to momentum convection reading a face closed by
a cut wall as the wall's 0: fluid sliding past each stair of a curved wall lost its streamwise momentum and
the pressure put it back (an inviscid bend lost 0.1 of a velocity head at 20 cells, independent of the
grid). Convection now reads a closed face as its open neighbours (`FlowSolver.closedFaceConvection`; see
`../ubend180/README.md`). Re 40 000 (`run_2026-12-16_re40000_h*.log`):

| Cells across D | Velocity RMS | Wall Cp RMS | K |
|---|---|---|---|
| 20, before | 0.090 | 0.081 | 0.269 |
| **20, now** | **0.082** | **0.054** | **0.239** |
| 40, before | 0.102 | 0.082 | 0.274 |
| 40, now | 0.100 | 0.069 | 0.262 |
| OpenFOAM, 20 | 0.161 | 0.073 | 0.260 |
| OpenFOAM, 40 | 0.073 | 0.030 | 0.221 |

At 20 cells this solver now beats OpenFOAM's 20-cell answer on all three. What still separates it from
OpenFOAM's 40-cell answer is a low-speed region on the inner wall just after the turn (x_H = +0.25: 0.133
at 20 cells, 0.167 at 40) that neither the data nor OpenFOAM has. It is the eddy viscosity's: with
OpenFOAM's ν_t (40 cells) frozen in, the 20-cell solve gives 0.065 overall and 0.069 at that station
(`FROZEN=`). Through a turn this solver's SST gives less ν_t than OpenFOAM's (25-35% less in the U-bend at 40
cells, rung 22); that is the next item.
An intermediate version of the fix (a closed face read as its neighbours along its own axis only) scored
better here at 20 cells (0.063 / 0.035 / 0.225) because the stair loss it left (0.03 of a head, again
independent of the grid) happened to offset the low ν_t; it was not kept.

### Laminar channel at 45° to the grid (2026-12-08)

`tilted_channel.ts <h> 45 100` with `STILL=<f> TANG=1 INIT=1` (`tilted_2026-12-08_re1060.log`; its `lux=cut`/`cutup` rows are the reverted variants): a plane channel (H = 40 mm) at 45°, cut walls (OFF 0.25), periodic in x and y, driven by a uniform body force along it and started from the exact Poiseuille field. The table gives the friction error against Poiseuille at Re_H 1060 (f = 0.2 Pa/m), where convection across a cell is ~900x the viscous force at h = 4 mm:

| h (cells across H) | Stokes (wall error alone) | van Leer | linear upwind | central |
|---|---|---|---|---|
| 4 mm (10) | −17% | +166% | +17% | −14% |
| 2 mm (20) | −13% | +27% | −7% | −1% |

- Van Leer's error in a laminar flow skewed to the grid is large and slow to fall. Linear upwind is 10x smaller. This adds to the case for switching the default (rung 14 shows its coarse-grid flow split is also the nearer to converged).
- Exact-field residuals (`RESID=3`) put all of linear upwind's error in the first two face layers at each wall: in the interior its −h²φ''/4 face error cancels cell by cell, and beside a closed or cut face it switches to central (error +h²φ''/4), which does not.
  - Quadratic extrapolation of the missing far node, plus central at cut nodes, cleared the residual to central's and gave −16% at 10 cells. It made the laminar and turbulent bend diverge on the GPU, so it was reverted.
- h = 1 mm is not usable here. At Re_H 1060 and above, a 2D wave state with cross-stream velocity 4-10% of the core grew from the exact start on fine grids (at Re_H 5300 also at 2 mm), so those runs measure a transition, not the scheme.
- Earlier runs driven by the mass flow (no `STILL`) did not converge on either CPU or GPU, which is why they disagreed with each other. The periodic seam was cleared: seam apertures match whenever the wall does not pass through a grid corner (`SEAM=1`).
- The cut-wall viscous error converges unevenly at this angle (Stokes: −17%, −13%, −4.6% at 10, 20, 40 cells), unlike the annulus (2.3%, 1.4%). Open.

## What this rung changed

**GPU buffer limits fail loudly** (`stencil/gpuStencil.ts` `checkedStorageBuffer`, used by GpuSimplec, GpuSst, GpuConduction and the stencil solver).
- The 4.5M-cell grid needs a 310 MB coefficient buffer, above WebGPU's default 256 MB.
- WebGPU reported this as an uncaptured error and returned an invalid buffer. Every submission then did nothing, and the solver "converged" in 10 iterations on its initial field.
- Buffer creation now throws with the fix in the message: request the device with `raiseLimits` `maxBufferSize` and `maxStorageBufferBindingSize`, as `run_bend.ts` does.

**Potential-flow start** (`FlowSolver.potentialInit`, OpenFOAM's potentialFoam).
- From rest, the Re 40 000 bend diverged within a few SIMPLEC iterations at α_u 0.7. At 0.5 it also diverged once the inlet was 800 mm or more upstream.
- Starting from the irrotational field that carries the inflow converges at α_u 0.7 for every inlet length tried. `run_bend.ts` uses it for the turbulent case.
- Test: `potential.test.ts` (an L-shaped duct: divergence-free, the outlet carries the inflow, zero circulation).
- `GpuSimplec.solve` now skips the f64 projection when the field has diverged. Before, the projection's geometric-multigrid fallback tried to factor a coarse level the size of the whole problem and ran out of memory.

## Reproduce

    npx vite-node run_bend.ts 1 400          # h = 1 mm, inlet 400 mm upstream (SHOW=1 prints every profile)
    npx vite-node run_bend.ts 0.6667 400
    RE=40000 npx vite-node run_bend.ts 1 400                     # turbulent (SST, k wall function, linear upwind, potential-flow start)
    npx vite-node annulus.ts 2                                   # Stokes annulus; VORTEX=1 CENTRAL=lu|1 for the vortex power
    OFF=0.5 npx vite-node tilted_channel.ts 2 0 40000            # turbulent channel with cut walls (WF=k)
    python3 openfoam/make_case.py <dir> --h 1 --re 40000          # kOmegaSST reference
    python3 openfoam/make_case.py <dir> --h 1 --lup 400     # then the docker line in its header
    python3 openfoam/post.py <dir>
