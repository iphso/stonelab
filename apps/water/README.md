# Tide

Real-time 3D liquid in the browser, running entirely in WebGPU compute shaders on
[`webgpu-compute-kit`](../../packages/webgpu-compute-kit). Part of the StoneLab family — StoneLab (Python)
is the offline/validated physics library; Ember (heat) and Tide (liquids) are its live
browser solvers.

The solver's core is **Spatiotemporal FLIP (ST-FLIP)**:

> B. Braun, R. Winchenbach, J. Bender, N. Thuerey. *Spatiotemporal FLIP for Fast Free-Surface
> and Two-Phase Simulation With Very Large Time Steps.* ACM TOG 45(4), SIGGRAPH 2026.
> https://doi.org/10.1145/3811289

Around it, Tide combines a good deal of other published work: multigrid pressure solves,
cut-cell solids, narrow-band FLIP, surface tension, white water, anisotropic surface
reconstruction, caustics, an analytic sky, generated waves. It also adds engineering of its
own. [References](#references) credits each source and says where it lives in the code.

## What ST-FLIP changes, and where it lives here

ST-FLIP treats particles as samples in 4D space-time, not only in space: at large time steps
(CFL ≫ 1), plain FLIP's particle-to-grid transfer only sees each particle at one instant
per step, and the gaps between those instants alias into fake surface ripples. Each particle
gets one extra number, a time residual, and three things change:

| Paper | Here |
|---|---|
| Time residual per particle (Alg. 1 line 3) | `position.w` — no extra buffer |
| 4D P2G with the one-sided temporal kernel W_T (Eqs. 6, 8, 19) | `DEPOSIT_PARTICLE_WGSL` in `src/shaders.ts`; tiled in `src/p2g.ts` |
| Jittered advection time + residual carryover (Eqs. 10–12), adaptive γ (Alg. 1 l. 25) | `g2pAdvectSource` |
| Phase field from the P2G mass accumulators (Eq. 13) — no surface reconstruction | `normalizeSource` |
| Variable-coefficient PPE from that phase field (Eqs. 14–16) | `classifySource`, `volumeCorrectionSource`, `projectSource` |
| Globally adaptive step, frame split evenly (Alg. 1 lines 4–8) | `chooseStep` in `src/scene.ts` |
| Un-jitter at render time (Alg. 1 line 33) | the splat pass in `src/renderer.ts` |

The same math is also in plain TypeScript in `src/stflip.ts`, and `test/stflip.test.ts`
checks it against the paper itself:
- both kernels integrate to 1;
- the closed-form mean temporal weight under attenuated jitter (Sec. 3.10) matches;
- the analytic reference mass matches a Monte Carlo estimate (Sec. 3.6);
- time residuals stay within ±dt_max/2 under adversarial step schedules (Appendix A).

### Additions beyond the paper (all switchable)

- **Volume-drift correction** (`densityCorrection`, default 0.1 per step, 0.3 in glugging; `?volfix=0` turns
  it off). FLIP particles slowly pack denser than they were seeded. Measured here with it off:
  8 → 9.06 particles per bulk cell over 40 s of dam break, so the resting pool sits about 6%
  low and keeps falling. With it on: 8.16. Over-packed cells get a divergence target in the
  same pressure solve. ST-FLIP's P2G mass accumulators already give an unbiased density
  estimate, so the correction needs no extra solve.
- **Temporal-weight rescaling by jitter strength**, the Sec. 3.10 "re-scale m0" the paper
  says isn't needed in practice. It is needed once absolute density matters (the correction
  above): in calm regions the estimate otherwise reads 8% low.
- **Surface tension** (`surfaceTension`, sigma / rho in m³/s²; on in glugging at 0.005, off
  elsewhere; the panel's menu or `?tension=0.005` sets it live). The Young-Laplace jump
  p_liquid − p_air = σκ is applied to the face velocities before the pressure solve, in the
  solve's own discretization (u_f += dt·σ·β_f·κ_f·(H₊ − H₋)/dx), so resting interfaces stay
  balanced. The curvature comes from the cell phase field after two 3×3×3 binomial passes;
  walls are excluded, giving a neutral contact angle. H is the solve's sharp liquid/air
  classification in free-surface scenes (the ghost-fluid jump, Enright et al. 2003) and the
  continuous cell phi in two-phase ones (Brackbill's CSF). It's explicit, so steps are capped
  at the capillary limit dt ≤ √(ρ̄·dx³ / 2πσ). Checked on a zero-gravity cube of water (1 m box,
  32 cells/m): it pulls itself round and the inside pressure settles at the Laplace value 2σ/R
  (0.080 against 0.081 in two-phase, 0.08 ± 0.02 while still oscillating in free surface), with
  no blow-up at 10× the glug setting. Real water (7.3e-5) is invisible at 1-3 cm cells; the
  presets are grid-scale tension, with a capillary length of about 1-2 cells. In glugging it
  keeps rising air in whole, rounded bubbles instead of 1-2-cell confetti. Drainage is
  unchanged (about 1.25%/s) after a ~0.6 s later start. It costs about 0.04 ms per step, plus
  extra steps (glugging at 80 cells/m: 3 steps per 1× frame instead of 1-2). At 0.015 the
  water never glugs at all: tension holds it over the hole, like a finger over a straw.

## Two-phase flow: glugging

The **Glugging** scene is the paper's two-phase test (Sec. 4.8, Fig. 23), with L = 1 m:
- Two sealed 0.5 m square containers, stacked, joined by a pipe 5 cm in radius and 5 cm long.
- The upper container starts nearly full of water.
- Water can only leave if air bubbles up through the same pipe to take its place.

With air treated as empty space, the water would simply pour straight through.

How the air is simulated:
- **Air is a real fluid on the grid.** Only water has particles. Air velocity is carried
  forward by grid self-advection (`advectAirSource`), then mixed with the particles' momentum
  by density on every face: ρ(φ)u = φu_l + ρ_g(1−φ)u_g, using the paper's ρ(φ).
- **Every non-solid cell is a pressure unknown.** The domain is sealed, so the pressure is only
  defined up to a constant (handled by the solver's `singular` mode).
- **The density is the real one**, ρ_g = 0.0012 (about 800:1). `?air=0.01` sets a lighter
  contrast.
- **Solids** (the slab and pipe walls) are a per-scene WGSL predicate, voxelized at cell
  centres. Particles slide along solids instead of entering them.
- **Liquid-weighted G2P.** Water particles interpolate velocity weighted by each face's liquid
  fraction. With plain trilinear weights, particles at the interface pick up the ~800×-larger
  pressure corrections the air faces receive and get flung.

Measured at 80 cells/m (40×80×40, 435k particles):
- No NaNs.
- Every pressure solve converges (r·z down 1e10 at the tolerance then in use; true residual ~7e-5).
- Divergence after projection is ~5e-6.
- Water drains at a steady ~1.2% per second while air glugs up through the pipe.

**Foam in the lower tank.** Without help, water splashing into the lower tank stays a ~40%-dense
foam indefinitely (about 3 particles per cell against 8), which renders as noisy confetti. The
phase field saturates (3/8 particle density reads as 87% liquid), so the mixture behaves as
near-incompressible water and its trapped air never separates. The volume-drift correction
fixes this at a gain of 0.3. In a sealed domain its compensation has to go somewhere. Spread
over the whole domain, it moved volume between the tanks, pumping air up the pipe, and the
glug stalled at 2–5% drained. Here each correcting cell is paired with the first air cell
above it (`volumeCorrectionSource`, `airShiftSource`): air squeezed out of foam rises into
the air right above it. With that, the puddle settles to 6–7 particles per cell and drainage
is unchanged (10% at t = 9 s).

### The pressure solver

All scenes use webgpu-compute-kit's `GridPoissonSolver`: CG preconditioned with a geometric
multigrid V-cycle (MGPCG, as the paper uses for two-phase). It replaced Tide's own
Jacobi-preconditioned CG.

The plain-TS reference (`poisson-reference.ts`, unit-tested) needs 13–18 iterations
regardless of density ratio (1:1 to 1000:1), vs 135–160 for Jacobi. The GPU version matches
that reference to float precision.

Two changes made on the Tide side:
- **Adaptive iteration count** (`adaptivePressure`, on by default; `?adaptive=0` turns it
  off). Each solve encodes the iterations the previous one needed, plus 3, capped at the
  scene's count. The count is read back without blocking, alongside the max speed.
  - Why: real solves converge well short of the old fixed counts, and converged iterations
    still cost full GPU time. Measured with `npm run bench:pressure`: dam break 10–12 of
    20, glugging 12–16 of 30, still pool 4–6 of 20.
  - A solve that runs out of budget grows the next one by half (see "Budget growth" under
    Performance).
  - The status line shows iterations used / encoded.
- **Offline pressure benchmark:** `npm run bench:pressure` runs the real simulation in Node
  on the GPU (no browser), captures the actual pressure problems (right-hand side,
  coefficients, cell types, warm start) at a few moments per scene, and solves each one in
  isolation. It reports time per solve and the true residual by iteration count.
  `--compare=tailCells:0,1024` etc. A/B tests solver options on the real problems.

Together with the kit's single-workgroup coarse tail and kernel fusion, the pressure solve
went from 3.5 / 5.0 / 2.7 ms (dam break / glugging / pool) to 1.4 / 1.8 / 1.1 ms, with
unchanged physics checks.

The kit also fuses the CG loop (`fusion` "cg"): A·d and the last multigrid sweep each
write their workgroup's share of the next dot product, and the d update folds into A·d, so an
iteration is 4 dispatches plus the V-cycle instead of 7. Pressure solve 6-7% faster at the
default sizes. On grids above 1M cells (80 cells/m dam break) it was 2% slower and is off
there; the first version was 10% slower until its single-workgroup fold of ~26k partials
read vec4s.

The warm start (the previous step's pressure) barely helps in moving scenes: the residual
at 0 iterations is 0.85–1.3, no better than starting from zero. It helps a lot in the
still pool (4e-3). That's a possible next thing to look at.

Debugging it surfaced three real pitfalls, all now handled in the kit:
- **Iterating past convergence diverges in float32**, so the solve freezes itself on the GPU.
- **A sealed domain needs its right-hand side's mean removed.** It also needs the warm start
  re-centred: otherwise the pressure drifts along the constant, precision collapses, and the
  true residual sticks at 5% while r·z claims convergence.
- **The right-hand side and solution must be separate buffers.** WebGPU forbids binding one
  buffer as writable and read-only storage in the same dispatch.

## Whirlpool

The **Whirlpool** scene (`?scene=whirlpool`) is the paper's large ocean whirlpool (Sec. 4.9,
Figs. 1 and 22):
- A 200 × 200 × 80 m tank with a cylindrical outflow pipe (20 m across, 10 m long) in the
  middle of its floor.
- The water starts in solid-body rotation about the vertical axis at ω₀ = 0.1 rad/s.
- Draining through the pipe winds it into a spiralling vortex, and the flat walls (a rotation
  that does not fit the square tank) throw up large gravity waves.

It is built as a **1:100 Froude-scaled model** (2 × 0.8 × 2 m, a 0.2 m pipe) so it sits at the
size the camera, hand and renderer are tuned for. Gravity is unchanged, so times shrink 10×
and ω₀ becomes 1 rad/s. With no viscosity or surface tension in play, the flow is the same,
played 10× faster. The paper doesn't give the water depth; 60 m full-scale is a guess.

How the drain works:
- **A sink** (`Scene.sink`, a WGSL predicate like the solids) covers the bottom of the pipe.
  Particles that advect into it are marked dead, as the narrow band marks its deleted ones.
- **The sink's cells stay empty**, so they are air at p = 0, and the water above flows out
  through them.
- **The narrow band** drops grid-carried virtual mass that reaches the sink the same way.

Measured at standard detail (32 cells/m, 64×29×64, 623k particles):
- About 3% of the water drains per second, close to what the 0.2 m outlet should pass.
- No NaNs, and no particles leave the tank.
- The narrow band matches full FLIP's liquid volume to within 2.5% at 8 s.
- A funnel forms over the drain within about 10 s.

## Controls

| Action | What it does |
|---|---|
| Drag the water | Push it with an invisible hand (glowing ring shows its reach) |
| Double-click | Drop a ball of water there (or the **Drop water** button / `D`) |
| **Shake** / `S` | Jolt the tank sideways along its long axis (alternates direction) |
| Drag elsewhere | Orbit (with a little momentum on release) |
| Right-drag, middle-drag, shift-drag, two fingers | Pan |
| Scroll / pinch | Smooth zoom |
| **Reset view** / `R`, `Space` | Reset camera (and forget the saved view); pause |
| Scene menu | Dam break, double dam break, still pool, glugging (two-phase), whirlpool, flooded street, lagoon, open ocean |
| Arrow keys (open ocean) | Sail across the sea (`Shift`: 3× faster); the simulated patch follows the camera |
| Surface tension menu | Off, weak, medium, strong (applies immediately) |
| Speed menu / `[`, `]` | Slow motion: 1×, ½× (default), ¼×, ⅛× -- less simulated time per frame, same physics |
| Detail menu | Grid resolution as a multiple of the scene's own: standard 1×, high 1.5× (default; glugging and the whirlpool default to standard), ultra 2×, extreme 2.5× (restarts) |
| **Render video…** | An offline MP4 render at a detail too big for real time (see below) |
| **White water** | Spray, foam and bubbles on or off (see below) |

**An endless sea.** In the open ocean scene the simulated water is a 4 × 4 m window onto the
sea, with the open sea (the same waves, `src/ocean.ts`) drawn beyond all four sides. The window
follows the camera across it: `FlipSolver.shiftWindow` (`src/roam.ts`) moves the whole
simulation by whole cells, dropping what leaves and building the strip that comes in from the
sea's deep water and a copy of the band of particles inside, corrected by the waves'
difference. The sea repeats exactly every 256 m, so the tank's place in it is wrapped and the
waves keep single-precision accuracy however far it goes.

**Saved view.** The camera persists in the URL (`?view=`, written once it stops moving), so
Restart, a detail change or a reload keeps the angle you set, and a render uses it. Reset
view returns to the scene's default view and clears it; changing scene drops it.

The hand, drops and shake are Tide UI, not part of the method: the hand blends nearby
particle velocities toward the cursor's (`g2pAdvectSource`), drops append particles into
spare buffer capacity (`FlipSolver.spawn`, 250k extra at 32 cells/m, scaled with particle density on finer grids), and shake is a sideways body
acceleration (`FlipSolver.gravity`). Picking what's under the cursor is a one-thread compute
kernel that raymarches the same density field the renderer draws.

## White water

Spray, foam and bubbles (`src/whitewater.ts`), after Ihmsen et al., "Unified Spray, Foam and
Air Bubbles for Particle-Based Fluids" (CGI 2012), driven by the grid. On by default; the panel's
**White water** box (or `?foam=0`) turns it off. It is a secondary particle system the liquid
drives but never feels, so the liquid's physics is bit-identical with it on or off.

- **Emission.** Each liquid cell next to air scores three potentials from the grid velocity,
  each ramped between two thresholds to [0, 1]: trapped air (vorticity, 6-40 /s), wave crests
  (speed out through the surface, 0.6-2.5 m/s) and kinetic energy (½|u|², 0.5-5 m²/s²). It
  emits energy × 60 × (trapped air + crest) particles per second, stochastically rounded, at
  random points in the cell with the flow's velocity.
- **A ring buffer** holds them (1M at 32 cells/m, growing with the square of the resolution,
  up to 16M): the newest overwrite the oldest, and each fades out over a 1.25-3.75 s life.
- **Each step, by where it is** (from the cell types): in air, spray, ballistic under gravity
  and ageing at a quarter rate. At the surface, foam, carried by the flow. Deeper, a bubble,
  buoyant (2 g) and dragged toward the flow, ageing at half rate. Solids, drains, the floor
  and walls end it.
- **Foam and bubbles** are splatted trilinearly into a foam accumulator per render voxel,
  blurred into the surface texture's spare blue channel by the resolve pass. The raymarcher
  whitens the surface by the foam just inside it, and gathers bubbles along stretches inside
  the liquid.
- **Spray** is drawn as sprites: camera-facing discs 0.6 cells across, lit near white, drawn
  after the raymarch and depth-tested against the liquid surface it now writes. One smaller
  than 0.75 px on screen is drawn at that size with its alpha cut by the area ratio, so fine
  spray stays fine without shimmering. The advect pass lists live spray as it goes, and the
  renderer draws just those (an indirect draw, instance count from the list). The first
  version gathered spray from the foam field along each ray, which made every droplet a
  blurred blob several voxels across: a haze.

Cost, `npm run bench:ab -- --base=. --base-options=whitewater:false --options=whitewater:true
--render`: the step +5-6.5% (dam break 48/m +0.1 ms, 80/m +0.5 ms); the render +0.06 to
+0.8 ms at 1280×720 with the spray haze. Sprites instead of the haze made the raymarch 8-18%
faster (dam break 48/m and 80/m), drawing a few thousand droplets.

## Offline rendering

Real time caps the detail. The paper itself scales its whirlpool up to minutes per frame.
**Render video…** runs a separate, bigger simulation from t = 0 and saves an MP4, all in the
browser:
- **Detail**: 1× to 8× the scene's own resolution. The whirlpool at 8× is 512×230×512 (60M
  cells), the size of the paper's Fig. 22 comparison. With the narrow band (on from 1M
  cells), only the band is seeded with particles, on the GPU; the rest of the liquid starts on
  the grid (see "Narrow band"), so 8× seeds 6M particles instead of 319M.
- **The panel estimates GPU memory** from measured sizes: 202 bytes a grid cell (174 offline
  without surface tension), 72 a particle slot, 12 a surface-grid voxel. Start is disabled
  past a hard WebGPU limit, for example a surface texture over the 4 GB a single buffer may
  hold. Its first clear needs a staging buffer that size (the "DynamicUploaderStaging" error).
  Past 16 GB it warns, since the browser can't tell how much the GPU has free.
- **Surface**: the render grid at 2 (as live) or 3 voxels per cell. The splat keeps its world
  size, so 3 gives a smoother surface rather than a noisier one. It splats per particle,
  since the tiled splat's workgroup memory is sized for 2.
- **Size** 720p to 4K, with optional 2× supersampling (drawn at twice the size and
  downscaled by the encoder).
- **Length**, **speed** (slow motion) and **frame rate**.

How it runs (`src/offline.ts`):
- The live simulation is destroyed to free its memory, and the render uses the current camera
  (see "Saved view" under Controls).
- **An offline simulation** (`SolverSettings.offline`) reserves no room for dropped water, and
  skips the surface-tension scratch when tension is off (28 bytes a cell).
- **The first GPU error stops the render**, with the error shown once. Before, every later
  frame failed the same way and came out black.
- **One frame per loop.** `FlipSolver.advanceFrameExact` waits for each step's max speed
  before choosing the next dt. Every step meets the target CFL from the current speed
  (live play uses one a frame or two stale), and only one step of GPU work is queued at a
  time.
- **Encoding.** Each frame is drawn to a canvas at the output size and encoded with WebCodecs
  (H.264 where available, else HEVC, VP9 or AV1), muxed to MP4 by
  [Mediabunny](https://mediabunny.dev) (MPL-2.0). The video builds up in memory.
- **Saving.** Locally it's a normal download. Published as a claude.ai artifact, whose
  sandbox blocks page-started downloads, it goes through the viewer's `downloads` capability,
  which asks the viewer to confirm.
- **No resume.** Keep the tab open until it finishes. **Stop** ends early and keeps the frames
  rendered so far.

### Films (Node)

`npm run film -- films/gallery/dambreak.json` renders a shot list to MP4 in Node (Dawn + ffmpeg),
stepped exactly to each frame with `advanceFrameExact`. The film file and timeline are the fire
app's (`@stonelab/render/cinema`, the cinema script format): `scene`, `detail` (× the scene's
resolution), `look`, `spray`, `preroll`, and shots with camera keys and keyframed `simSpeed`. A
film without camera keys starts from the scene's home view, turned by `view.orbit` degrees a
second (`zoom`, `lift` adjust it). `films/gallery/` holds the card loops for the site's demo
gallery; `hero-video.ts` stays the homepage intro, matched to the live hero's camera move.

## Validation (in the browser, RTX 5000 Ada, 32 cells/m)

- **Still pool (`?scene=pool`).** Water at rest must stay at rest.
  - Liquid cell count is exactly the seeded 19,968 from 1 s to 20 s.
  - Peak particle speed decays to under 1 cm/s; gravity adds 16 cm/s per step, so the
    pressure solve cancels it to better than 1% from the first second.
  - With the volume correction on, the surface settles 3.5 mm (0.1 cell) lower.
- **Dam break (default).**
  - No NaNs, no escaped particles.
  - The front reaches the far wall at about 0.6 s. Peak speed about 5.6 m/s during wall
    run-up.
  - Volume drift is as described above.

This is plausibility, not quantitative agreement. There is no comparison yet against the
Kleefsman gauge data the paper uses; that needs the obstacle box.

## Performance

GPU time per step and per frame, RTX 5000 Ada, 1280×720, medians from `npm run bench`:

| Scenario | Grid, particles | Step | of which pressure solve | P2G | Render |
|---|---|---|---|---|---|
| Dam break (t = 1 s) | 103×32×32, 180k | 1.16 ms (was 4.3) | 0.90 ms (was 3.5) | 0.13 ms | 0.20 ms |
| Glugging (t = 2 s) | 40×80×40, 435k | 1.77 ms (was 7.0) | 1.23 ms (was 5.0) | 0.38 ms | 0.40 ms |
| Still pool (t = 0.5 s) | 48×32×32, 160k | 0.93 ms (was 3.3) | 0.76 ms (was 2.7) | 0.11 ms | 0.19 ms |

Everything else is under 0.1 ms per stage. Glugging needs 3 steps per frame at 1× (its step
is capped by surface tension), the others 1.

### Measuring on a shared GPU

The tables here are from an idle GPU. When other jobs share it (training runs on this
workstation's cards), absolute times swing several-fold with their load, so neither a stored
baseline nor two runs minutes apart can show a 10% change. `npm run bench:ab` compares code
under load instead:

- **One process, both versions.** `--base` (default `HEAD`) and `--kit-base` are checked
  out as git worktrees under `.ab/` and run against the working trees (`--base=.` with
  `--base-options`/`--options` compares settings instead).
- **Same moment.** Each case (`scene[@res][:seconds]`) is simulated to the same moment by
  both versions from the same seed.
- **Paired samples.** The same step is then timed alternately (base, current, current,
  base, ...).
- **Ratio, not ms.** The result is the median per-pair ratio with a 95% bootstrap interval,
  sampled until the interval is within ±1% (`--precision`) or 1000 pairs.
- **Physics check.** It also reports whether the two versions' particles are bit-identical,
  or how far they drifted.

Validated with all GPUs at ~100%:
- A/A (identical code) lands within 1.000 ± 2%; separate allocations account for about
  1–2%, so changes under 2% read as "same".
- Sparse grid off vs on at 80/m: 0.737× [0.730, 0.741].

The GPU is picked with `--gpu=auto|0|1` in every offline script. `auto` takes the least
busy card with 8 GB free; other jobs can fill a card's memory while leaving it idle. `npm run
bench` (Chrome, GPU 0) neither gates on timings nor writes a baseline (without `--force`)
when GPU 0 is busy.

What got it there, in order:

- **Pressure solve** (see "The pressure solver"): single-workgroup coarse tail, fused V-cycle
  steps, and an adaptive iteration count read back each frame.
- **Fixed-point P2G** (see "Scaling up"): 3.4-4.9× faster than float compare-exchange atomics.
- **Solve tolerance 1e-6** (`pressureTolerance`; r·z down 10^6, so the residual down ~10^3,
  where the kit's default is 1e-10): ~35% fewer iterations (dam break 11.4 → 7.1 per solve,
  glugging 14.1 → 7.9). Bulk density, a still pool's max speed and glugging's drain rate were
  unchanged over 4–6 s, and side-by-side renders look the same. `?tol=1e-10` restores it.
- **Budget growth instead of a jump to the cap.** A solve that runs out of budget before
  converging (judged from the read-back r·z, not just the count) grows the next budget by
  half. Before, glugging's 6-iteration solves ran out of their 9 every few frames and the
  next solve then paid for all 30.
- **Coarsest-level sweeps 16 → 4** (kit `COARSEST_SWEEPS`): same residual after 20
  iterations, 4% faster per solve.
- **Extrapolation sized to the step**: layers from the step's estimated CFL (padded for a
  stale max speed) instead of the target CFL. A still pool runs 4 layers instead of 10.

Measured and rejected (in-process A/B on real captured solves):

- Skipping air cells in the CG vector updates and dot products: no change. At these sizes a
  full-grid pass costs its thread launches, not its memory traffic.
- An exact extrapolation band (skip faces far from the liquid): it has to be twice the layer
  count wide to stay bit-identical, and at that width it covers most of a dam-break tank. 25%
  slower. The sparse grid's region (below) gives up bit-identity instead: tiles reaching
  layers + 1 cells, with validity frozen outside them.
- Extrapolating 4 layers per dispatch in workgroup memory: bit-identical but 3-4× slower
  (8× redundant work over each tile's halo).
- Fusing the tail's steps (fewer barriers): no change, or slower where a coarse cell then
  evaluated 8 children's stencils in a row.
- Sorting particles by cell: P2G 15% slower (particles of one cell hit the same faces in one
  warp, serializing the atomics); splat and G2P unchanged. (Tiled P2G sorts too, but sums in
  workgroup memory.)
- Tiled P2G with a contiguous run of particles per invocation (fewer same-face collisions):
  2× slower tile pass (uncoalesced loads, uneven work).

### Sparse grid

Mid-splash, a dam break fills a fifth of its box, yet the pressure solve and the velocity
extrapolation covered every cell. They now run only on 16×2×2-cell tiles near the liquid
(webgpu-compute-kit's `sparse` solve option, and `src/region.ts` for extrapolation). A fixed
set of persistent workgroups loops over a tile list built on the GPU each step, with no
indirect dispatch and no readback. It's on for free-surface scenes of 256k+ cells (`?sparse=0`
turns it off).

| Dam break, res/m | 48 | 64 | 80 | 96 | 112 |
|---|---|---|---|---|---|
| Frame, dense (ms) | 2.72 | 4.54 | 15.67 | 40.9 | 78.6 |
| Frame, sparse (ms) | 2.55 | 4.04 | 12.60 | 28.4 | 47.7 |

The gain grows with grid size. At 112 cells/m the dense solve also loses its cache
(13.3 ms → 5.5 ms sparse). `npm run sparse:check` compares the physics: sparse and dense
runs drift apart no faster than two dense runs that differ only in rounding (`--calibrate`).

### Scaling up

`npm run bench:scale` runs one scene at increasing resolution (offline, in Node) and reports
steps per frame, step and render time, and the stage breakdown. Frame = steps per frame ×
step + render; finer cells mean smaller CFL steps, so cost grows faster than the particle
count.

What moved the ceiling:

- **Fixed-point P2G.** Mass and momentum are accumulated as i32 at 2^20 per unit with native
  `atomicAdd`, instead of a float compare-exchange loop that retries under contention. P2G
  went 5.0 → 1.5 ms at 48 cells/m and 10.2 → 3.0 ms at 64 cells/m (dam break, same process,
  A/B). Integer sums are order-independent, so P2G is now also deterministic.
- **Tiled P2G** (`src/p2g.ts`).
  - Particle indices are bucketed by 8×4×4-cell tile with a counting sort. The counts are
    aggregated per workgroup, because neighbouring particles share a tile.
  - One workgroup per tile sums its particles' deposits in workgroup memory, then adds each
    face to the global accumulator once. That replaces 48 global atomics per particle.
  - `npm run bench:ab`, against the old one-atomic-per-deposit P2G:
    - Dam break at 80/m: P2G 3.3 → 1.2 ms, step −13%.
    - Dam break at 48/m: P2G −55%, step −9%.
    - Glug: P2G −65%, step −13%.
  - Physics checks agree. The grids match to a few units of 2⁻²⁰, from different
    float-op fusion in the two kernels.
  - `p2g: "atomic"` keeps the old path for A/B.
- **Tiled splat.** The render splat uses the same scheme: the renderer re-buckets with the
  solver's `ParticleTiles` and sums each tile's splats in workgroup memory (20×12×12
  voxels).
  - The density is bit-identical to the per-particle splat.
  - Splat: −40% at 48/m and on glug, −48% at 80/m.
  - Render: −22% at 48/m, −35% at 80/m.
  - `npm run bench:ab -- --render` times frames in pairs too.
- **Tiled G2P.** One workgroup per particle tile copies the tile's new and old face
  velocities (and φ when two-phase) into workgroup memory. Its particles sample from that
  copy, through a strided fast path when the whole 2×2×2 stencil is inside.
  - It reuses the step's P2G buckets: nothing moves a particle in between.
  - Why it matters: as a splash scrambles the particle order, the per-particle G2P's
    gathers stop hitting cache. At 80/m it went from 0.36 ms at t = 1 s to 11–13 ms at
    t = 3 s, nearly half the step.
  - Tiled: 3.0 ms at t = 3 s (step −33%). With coherent particles it costs +0.01–0.06 ms.
  - Bit-identical to `g2p: "particle"`.
- **Tiled render resolve.** The 5³ blur that builds the render field reads a shared-memory
  tile (~5 global reads per voxel instead of 125), and blocks of empty air skip it. It went
  1.10 → 0.09 ms at 48 cells/m.

GPU time per frame at 1× speed, dam break at t = 1 s (mid-splash, the busiest moment), in
Node on an otherwise idle RTX 5000 Ada:

| Detail | Grid | Particles | Step | Render | Frame |
|---|---|---|---|---|---|
| Standard (32/m) | 103×32×32 | 180k | 1.24 ms | 0.20 ms | 1.4 ms |
| High (48/m, default) | 155×48×48 | 590k | 2.05 ms | 0.49 ms | 2.5 ms |
| Ultra (64/m) | 206×64×64 | 1.4M | 2.99 ms | 1.03 ms | 4.0 ms |
| Extreme (80/m) | 258×80×80 | 2.8M | 5.29 ms ×2 | 2.03 ms | 12.6 ms |

(48/m and up with the sparse grid; Standard is below its cutoff.) At ½× speed (the app's
default) Extreme takes one step per frame, ~7 ms. At 96/m the step is pressure solve ~39%
and the particle passes (P2G, G2P, the max-speed scan) ~40%; the render is mostly the splat.
The solve is latency-bound rather than bandwidth-bound: each of its ~28 dispatches per
iteration costs 3–17 µs whatever it does, and the coarse multigrid levels are ~40% of an
iteration.

### Narrow band (on by default from 1M cells, `?band=`)

Particles are kept only within `band` cells of the air; deeper liquid is carried by the grid
(`src/narrowband.ts`, after Ferstl et al. 2016). The particle count then follows the liquid's
surface rather than its volume. It is on (band 3) for grids of 1M cells or more
(`NARROW_BAND_MIN_CELLS`); `?band=0` turns it off and `?band=n` forces it on.

How it works:
- **Virtual region.** The deep interior, advected with the flow. Particles that drift deep
  into it are absorbed: deleted, with their mass added to their cell's *virtual mass*.
- **Virtual mass.** A fixed-point mass per cell, deposited to the grid the way a cell of
  particles would deposit it. Each step it moves forward with the flow and is split among
  the virtual cells where it lands, in integer units, so the total is conserved exactly.
- **Release.** Where a cell is no longer deep, its virtual mass turns back into particles,
  whole particles only. A remainder moves as one lump until remainders merge into a
  particle; splitting it every step spread a dust of mass around the liquid.
- **GPU-side count.** The particle count lives on the GPU, with compaction every 4 steps
  and indirect dispatch.
- **Seeding on the GPU, band only** (`NarrowBand.seed`). Every cell the scene starts liquid
  gets a full cell of virtual mass; the step's own interior passes find the deep part; the
  release pass turns the rest (the band) into particles, 8 to a cell, stratified, with the
  grid's velocity. A scene's initial velocity is written onto the grid first
  (`initialVelocitySource`), since the grid-carried liquid's first deposit reads it. The
  particle buffers are sized before seeding from a coarse estimate (`estimateParticles`: the
  band counted on a grid of at most ~2M cells, scaled by the square of the refinement),
  times 8 for the band to grow (`BAND_HEADROOM`), never more than the whole liquid. If they
  fill, release waits and the mass stays on the grid. The estimate came within 1.5% of the
  exact count on the dam break.
  - Against seeding every cell and letting the first step cull: dam break 80/m seeds 267k
    instead of 2.76M and peaks at 0.97M, liquid volume within 1.6% of full FLIP. Whirlpool
    64/m seeds 393k instead of 5.1M, volume within 0.7% over 6 s, and the surface spins at
    the same rate (0.93 vs 0.92 rad/s at 0.5 s, 1.25 vs 1.22 at 2 s).
  - Building the 60M-cell whirlpool went from 17 s of JS (in Node; about 95 s to the first
    frame in Chrome) to 2.1 s; Chrome reaches the first frame in about 14 s, most of it the
    driver zero-filling ~20 GB of new buffers and the surface texture. The page stays
    responsive, and the last live frame stays up until the render's first.
  - Full FLIP (grids under 1M cells) still seeds on the CPU, exactly: tests and benchmarks
    rely on it. `liquidCells` fills boxes by row ranges and `deepCells` (now used by the
    estimate) dilates in two linear sweeps per line; `test/seeding.test.ts` checks both
    against the per-cell versions for every scene.

Measured with `npm run bench:ab -- --render`, narrow band vs full FLIP:

| Scene | Particles | Step | Render |
|---|---|---|---|
| Still pool, 96/m | 4.2M → 0.44M | −31% | −60% |
| Dam break, 80/m, t = 2 s | 2.8M → 1.1M | +2% | −35% |
| Dam break, 48/m, t = 2 s | 0.59M → 0.31M | +9% | −5% |

The dam break is dominated by the pressure solve, which narrow band doesn't change, so
smaller grids keep full FLIP.

Mass (grid mass vs full FLIP, dam break over 4 s): within 0.6% at 48/m and 0.3% at 80/m;
the liquid volume runs up to ~3% high mid-collapse and matches again by 4 s. The earlier
version, which counted each deep cell as exactly full, gained 7% and lost 3%: a cell
holding more or fewer particles than that changed the total each time it was absorbed or
reseeded.

The whole simulation is deterministic (integer P2G, fixed reduction order, hashed jitter):
the same seed and step sizes give bit-identical particles, which is how the rejected
extrapolation variants were checked.

### The benchmark

```bash
npm run bench                       # measure, compare with bench/baseline.json, exit 1 on regression
npm run bench -- --update           # record the current numbers as the baseline
npm run bench -- --only=glug        # one scenario (dambreak, dambreak48, glug, pool)
npm run bench -- --samples=60 --rounds=10   # tighter numbers for small changes
npm run bench -- --strict           # gate on every stage, not just the totals
```

It takes about 40 s. It starts Vite, runs `bench.html` in Chrome on the real GPU
(webgpu-compute-kit's bench runner), and prints three things:

1. **Timings.** For each scenario (`src/bench.ts`):
   - It simulates from a fixed seed into the flow, snapshots the whole solver state, then
     times the *same* step from that snapshot again and again.
   - `step` is the step exactly as the app encodes it (shared passes).
   - `step:<stage>` is a per-stage breakdown (one timestamped pass per stage, so the stages
     sum to a bit more than `step`).
   - `render` and `render:<pass>` are drawn to a fixed 1280×720 offscreen target from the
     default camera.
2. **Physics checks**, at a later time from the same seed (`src/census.ts`): NaNs, escaped
   particles, particles in solids, bulk particles per cell (volume drift), porosity (voids
   inside the liquid), drained fraction (glugging), and still-pool speed. An optimization
   that changes the answer fails here even if it's faster.
3. **A comparison with the baseline.** Scenario totals (`step`, `render`) fail the run
   when slower than the baseline by more than 10% and more than the baseline's own
   p10–p90 spread.

How reliable the numbers are, and why:
- **Samples are submitted back to back after a 0.5 s warm-up**, and read afterwards.
  Waiting for each result let the GPU idle and drop its clocks; measured that way, the same
  code varied by up to 60% between runs.
- **Timing runs in 5 interleaved rounds** (every scenario, then every scenario again), with
  the samples pooled. The display, other apps and other GPU jobs share this GPU, and their
  bursts now spread across all scenarios.
- **Result:** repeat runs of unchanged code land within about ±6% on the totals and ±10% on
  single stages. That's enough to trust a 10% win outright. For smaller wins, raise
  `--samples`/`--rounds`, or quiet the GPU.
- **Cross-checked:** wall-clock time of 200 back-to-back frames agrees with the timestamp
  totals (render 0.21 vs 0.20 ms, step 4.33 vs 4.21 ms).
- **Why a Chrome window:** on Linux, headless Chrome only offers WebGPU through SwiftShader
  (CPU emulation). The runner opens a real window, off screen, and refuses to report
  SwiftShader timings. It needs a desktop session (`DISPLAY`), so it doesn't run in the
  Docker test container.

Run the live app with `?profile` for the same per-stage breakdown (kit
`TimestampProfiler`).

URL params: `?detail=2` (resolution multiple), `?res=48` (cells per meter; overrides detail), `?cfl=8` (target CFL), `?iters=80`,
`?scene=pool|double|dambreak|glug`, `?volfix=0`, `?air=0.01` (two-phase air density),
`?precond=jacobi`, `?adaptive=0` (fixed pressure iteration count), `?speed=0.25` (playback speed),
`?tension=0.005` (surface tension, m³/s²; 0 = off), `?tol=1e-10` (pressure solve tolerance), `?sparse=0` (dense
grid), `?profile`.

## Development

`npm run build:artifact` bundles the app into one self-contained HTML file
(`dist-artifact/tide.html`), for hosts that serve a single page.

```bash
npm install
npm test         # typecheck + vitest (ST-FLIP math, grid layout, seeding, step choice, census)
npm run bench    # GPU benchmark + physics checks in Chrome (see Performance)
npm run bench:pressure   # real pressure solves, offline in Node on the GPU
npm run bench:scale      # frame cost by resolution, offline in Node
npm run bench:ab         # working tree vs HEAD (or --base=<ref>), paired, valid on a busy GPU
npm run sparse:check     # physics A/B of the sparse grid against the dense one
npm run dev      # vite on :5173 -- open in Chrome/Edge with WebGPU
# or: docker compose run --rm test / docker compose up dev   (serves on :5174)
```

Headless browser automation reports the page as hidden, which pauses `requestAnimationFrame`.
Drive `window.__tide.tick(now)` (one full frame, input included) or
`window.__tide.solver.advanceFrame(1/60)` directly, pacing on `device.queue.onSubmittedWorkDone()`
(hidden tabs also throttle `setTimeout`), and use `window.__tide.profileOnce()` for GPU timings.

## What webgpu-compute-kit provides (shared with Ember and kuma-bart)

Device setup with raised limits and lost/error handlers, WGSL-layout-aware uniform structs
(TS packing and WGSL `struct` text from one definition), pre-bound kernels, GPU-resident
reductions (the CG dot products and the max-speed scan), the multigrid pressure solver, the
sparse tile lists (`TileList`), the PCG hash, orbit camera, matrix math, canvas setup,
timestamp profiling, and `PassSequence`. Tide's own GPU code is its simulation and render
kernels.

## Not done yet

- **Finer glugging.** At 80 cells/m the pipe is only 4 cells in radius.
- **Thin drained water.** The water in glugging's lower tank is only about one cell deep for
  the first seconds, so it renders as a ragged film.
- **Traced reflections.** Each liquid/air interface the renderer crosses (up to 5) gets
  Fresnel reflection and refraction, and total internal reflection is followed, so bubbles
  read as silvery pockets. But the reflected part at a partial reflection is shaded from the
  sky or a flat "inside the liquid" colour rather than traced. No caustics, no shadows.
- **Implicit surface tension**, to lift the capillary step limit.
- **Obstacles**, for the Kleefsman benchmark and its gauge data.
- **Smoother render surface.** The paper runs 30 iterations of mean-curvature-flow smoothing.
  Here the surface is placed on a 3×3×3 blur of the splatted particles and shaded with
  normals from a 5×5×5 blur, so lighting is smooth while thin sheets keep their shape. A
  flat pool still shows faint particle-scale ripples.
- **StoneLab side.** A NumPy reference ST-FLIP and a scene exporter.

## References

Tide started as an implementation of one paper and grew into an engineered combination of
many. ST-FLIP is still the core of the solver, but much of what you see on screen comes from
the work below. Each entry says what Tide took from it and where that lives. "After" means
adapted, not reproduced as published. The last two lists are the reverse case: ideas worked out
here without a source we drew on, and related work with the same ideas that Tide didn't follow
directly. They're listed so nobody mistakes either kind for new.

### Simulation core

- **B. Braun, R. Winchenbach, J. Bender, N. Thuerey.** Spatiotemporal FLIP for Fast
  Free-Surface and Two-Phase Simulation With Very Large Time Steps. *ACM TOG* 45(4), SIGGRAPH
  2026. https://doi.org/10.1145/3811289. The solver's core: time residuals, 4D P2G with
  spatial and temporal kernels, the phase field from the mass accumulators, the
  variable-coefficient pressure equation, adaptive steps and render-time un-jittering. Also
  the glugging and whirlpool scenes. `src/stflip.ts`, `src/shaders.ts`, `src/p2g.ts`.
- **J. U. Brackbill, H. M. Ruppel.** FLIP: A Method for Adaptively Zoned, Particle-in-Cell
  Calculations of Fluid Flow in Two Dimensions. *J. Comput. Phys.* 65(2), 1986. FLIP itself.
- **Y. Zhu, R. Bridson.** Animating Sand as a Fluid. *ACM TOG* 24(3), SIGGRAPH 2005. FLIP for
  graphics liquids and the PIC/FLIP blend (`flipRatio` 0.98).
- **F. H. Harlow, J. E. Welch.** Numerical Calculation of Time-Dependent Viscous
  Incompressible Flow of Fluid with Free Surface. *Physics of Fluids* 8(12), 1965. The
  staggered MAC grid.
- **M. Müller, D. Charypar, M. Gross.** Particle-Based Fluid Simulation for Interactive
  Applications. *SCA* 2003. The poly6 kernel, which ST-FLIP's kernels and Tide's render
  splats are built from.
- **R. Bridson.** *Fluid Simulation for Computer Graphics*, 2nd ed. CRC Press, 2015. Layered
  velocity extrapolation, and cut-cell volume fractions from corner values (`src/solids.ts`).
- **J. Stam.** Stable Fluids. *SIGGRAPH* 1999. Semi-Lagrangian advection: the narrow band's
  grid-carried interior, and the air's self-advection in two-phase scenes.

### Pressure

- **A. McAdams, E. Sifakis, J. Teran.** A Parallel Multigrid Poisson Solver for Fluids
  Simulation on Large Grids. *SCA* 2010. Multigrid-preconditioned CG (MGPCG), as the ST-FLIP
  paper uses. In `webgpu-compute-kit`'s `poisson.ts`.
- **C. Batty, F. Bertails, R. Bridson.** A Fast Variational Framework for Accurate Solid-Fluid
  Coupling. *ACM TOG* 26(3), SIGGRAPH 2007. Face apertures that weight the pressure solve
  around solids (`src/solids.ts`, `src/shaders.ts`).
- **R. Fedkiw, T. Aslam, B. Merriman, S. Osher.** A Non-oscillatory Eulerian Approach to
  Interfaces in Multimaterial Flows (the Ghost Fluid Method). *J. Comput. Phys.* 152(2), 1999;
  and **D. Enright, D. Nguyen, F. Gibou, R. Fedkiw.** Using the Particle Level Set Method and
  a Second Order Accurate Pressure Boundary Condition for Free Surface Flows. *ASME/JSME
  FEDSM* 2003. The sharp pressure jump surface tension uses in free-surface scenes.
- **J. U. Brackbill, D. B. Kothe, C. Zemach.** A Continuum Method for Modeling Surface
  Tension. *J. Comput. Phys.* 100(2), 1992. The continuum surface force in two-phase scenes,
  and the capillary time-step limit.

### Scaling

- **F. Ferstl, R. Ando, C. Wojtan, R. Westermann, N. Thuerey.** Narrow Band FLIP for Liquid
  Simulations. *Computer Graphics Forum* 35(2), Eurographics 2016. Particles only near the
  surface, the interior on the grid. After it: Tide carries the interior's mass as integer
  virtual mass in ST-FLIP's phase field, so absorbing and releasing particles conserves mass
  exactly (`src/narrowband.ts`).

### White water

- **M. Ihmsen, N. Akinci, G. Akinci, M. Teschner.** Unified Spray, Foam and Air Bubbles for
  Particle-Based Fluids. *The Visual Computer* 28(6-8), CGI 2012. Spray, foam and bubble
  emission and classification. After it: driven by the grid instead of SPH neighbours
  (`src/whitewater.ts`).

### Rendering

- **J. Yu, G. Turk.** Reconstructing Surfaces of Particle-Based Fluids Using Anisotropic
  Kernels. *ACM TOG* 32(1), 2013. Splats stretched along the neighbours' spread, and
  Laplacian smoothing of their centres (`src/anisotropy.ts`). Tide flattens only clearly
  sheet-like spreads.
- **A. Watt.** Light-Water Interaction Using Backward Beam Tracing. *SIGGRAPH* 1990; and
  **E. Wallace.** WebGL Water, 2011, https://madebyevan.com/webgl-water/. Caustics from a mesh
  of sun rays whose triangles carry power to where they land (`src/sunlight.ts`).
- **A. J. Preetham, P. Shirley, B. Smits.** A Practical Analytic Model for Daylight.
  *SIGGRAPH* 1999; with **R. Perez, R. Seals, J. Michalsky.** All-Weather Model for Sky
  Luminance Distribution. *Solar Energy* 50(3), 1993. The daylight sky (`src/sky.ts`).
- **J. C. Hart.** Sphere Tracing: A Geometric Method for the Antialiased Ray Tracing of
  Implicit Surfaces. *The Visual Computer* 12(10), 1996. Ray casts against the solids' signed
  distance fields. Soft shadows on them follow **I. Quilez**'s penumbra estimate,
  https://iquilezles.org/articles/rmshadows/.
- **M. Toksvig.** Mipmapping Normal Maps. *Journal of Graphics Tools* 10(3), 2005. Specular
  glints dimmed where the surface normal is rough within a pixel.
- **A. Vlachos.** Water Flow in Portal 2. SIGGRAPH 2010 course, Advances in Real-Time
  Rendering. Flow mapping, which carries the foam's lace pattern with the water.
- **S. Worley.** A Cellular Texture Basis Function. *SIGGRAPH* 1996. Cellular noise for the
  foam lace and the pebble floor.
- **E. Catmull, R. Rom.** A Class of Local Interpolating Splines. *Computer Aided Geometric
  Design*, Academic Press, 1974; **C. Sigg, M. Hadwiger.** Fast Third-Order Texture
  Filtering. *GPU Gems 2*, ch. 20, 2005; and **M. Pettineo (MJP)**'s 9-tap form,
  https://gist.github.com/TheRealMJP/c83b8c0f46b63f3a88a5986f4fa982b1. The bicubic upscale
  for render-resolution scaling (`src/upscale.ts`).
- **M. Jarzynski, M. Olano.** Hash Functions for GPU Rendering. *JCGT* 9(3), 2020; after
  **M. E. O'Neill.** PCG: A Family of Simple Fast Space-Efficient Statistically Good
  Algorithms for Random Number Generation. Harvey Mudd College, HMC-CS-2014-0905, 2014. The
  kit's PCG hash, used for the jitter and seeding.
- Fresnel reflection, Snell refraction, total internal reflection and Beer-Lambert
  absorption are textbook optics, not from any one source.

### Scenes and validation

- **K. M. T. Kleefsman, G. Fekken, A. E. P. Veldman, B. Iwanowski, B. Buchner.** A
  Volume-of-Fluid Based Simulation Method for Wave Impact Problems. *J. Comput. Phys.* 206(1),
  2005; and **S. Marrone, M. Antuono, A. Colagrossi, G. Colicchio, D. Le Touzé, G. Graziani.**
  δ-SPH Model for Simulating Violent Impact Flows. *Computer Methods in Applied Mechanics and
  Engineering* 200, 2011. The dam break tank's shape.
- **G. B. Airy.** Tides and Waves. *Encyclopaedia Metropolitana*, 1841. Linear wave theory
  for the lagoon's swell. It's generated in a relaxation zone after **N. G. Jacobsen,
  D. R. Fuhrman, J. Fredsøe.** A Wave Generation Toolbox for the Open-Source CFD Library:
  OpenFoam. *Int. J. Numer. Meth. Fluids* 70(9), 2012 (`src/sea.ts`).
- **K. Hasselmann et al.** Measurements of Wind-Wave Growth and Swell Decay during the Joint
  North Sea Wave Project (JONSWAP). *Ergänzungsheft zur Deutschen Hydrographischen
  Zeitschrift*, Reihe A, Nr. 12, 1973. The open sea's frequency spectrum, spread in direction
  after **M. S. Longuet-Higgins, D. E. Cartwright, N. D. Smith.** Observations of the
  Directional Spectrum of Sea Waves Using the Motions of a Floating Buoy. *Ocean Wave
  Spectra*, Prentice-Hall, 1963; and **H. Mitsuyasu et al.** Observations of the Directional
  Spectrum of Ocean Waves Using a Cloverleaf Buoy. *J. Phys. Oceanogr.* 5(4), 1975
  (`src/ocean.ts`).
- **J. Tessendorf.** Simulating Ocean Water. SIGGRAPH 2001 course notes. The open sea's
  short waves, synthesized each frame by inverse FFT in tiling cascades (`src/ocean.ts`).
- **E. Bruneton, F. Neyret, N. Holzschuch.** Real-time Realistic Ocean Lighting using
  Seamless Transitions from Geometry to BRDF. *Computer Graphics Forum* 29(2), 2010. Slope
  variance carried through the detail's mips, so waves too small to see become a wider sun
  glint rather than sparkle.

### GPU and measurement techniques

- **N. K. Govindaraju, B. Lloyd, Y. Dotsenko, B. Smith, J. Manferdelli.** High Performance
  Discrete Fourier Transforms on Graphics Processors. *SC08*, 2008; after **T. G.
  Stockham.** High-Speed Convolution and Correlation. *AFIPS Spring Joint Computer
  Conference*, 1966. The kit's FFT (`Fft2D`): self-sorting radix-2 passes in workgroup memory.
- **W. D. Hillis, G. L. Steele.** Data Parallel Algorithms. *Communications of the ACM*
  29(12), 1986; and **G. E. Blelloch.** Prefix Sums and Their Applications. CMU-CS-90-190,
  1990. Workgroup and block prefix scans: the kit's counting sort (`Buckets`), tile lists and
  the narrow band's compaction.
- **Y. O'Donnell.** FrameGraph: Extensible Rendering Architecture in Frostbite. GDC 2017.
  Transient resource aliasing: one buffer shared by the narrow band's scratch and the
  renderer's per-particle data (`TRANSIENT` in `src/solver.ts`).
- **B. Efron.** Bootstrap Methods: Another Look at the Jackknife. *Annals of Statistics* 7(1),
  1979. The confidence intervals `npm run bench:ab` reports (the kit's `bench-stats.ts`).

### Related work Tide didn't follow directly

The same ideas appear in these, worked out independently and earlier:

- **M. Gao, X. Wang, K. Wu, A. Pradhana, E. Sifakis, C. Yuksel, C. Jiang.** GPU Optimization
  of Material Point Methods. *ACM TOG* 37(6), SIGGRAPH Asia 2018. Particles sorted into
  blocks and transferred through shared memory, the scheme of `src/p2g.ts` and
  `src/particle-tiles.ts`.
- **R. Setaluri, M. Aanjaneya, S. Bauer, E. Sifakis.** SPGrid: A Sparse Paged Grid Structure
  Applied to Adaptive Smoke Simulation. *ACM TOG* 33(6), 2014; and **K. Museth.** VDB:
  High-Resolution Sparse Volumes with Dynamic Topology. *ACM TOG* 32(3), 2013. Tiled
  sparsity, which Tide's tile lists use in a limited form (compute is sparse, storage is not).
- **K. Um, X. Hu, N. Thuerey.** Liquid Splash Modeling with Neural Networks. *Computer
  Graphics Forum* 37(8), SCA 2018. Followed by the archived neural-splash experiment (tag
  `archive/exp-neural-splash`), not by the app.

### Worked out here

These are engineering choices for which we didn't draw on a source. Similar ones may well
exist elsewhere.

- The volume-drift correction as a divergence target in the same pressure solve, and in
  two-phase scenes pairing each corrected cell with the air cell above it.
- Rescaling the temporal weights by jitter strength. The ST-FLIP paper describes it
  (Sec. 3.10) but says it isn't needed; it is once absolute density matters.
- Surface tension applied in the pressure solve's own discretization (above).
- Deterministic fixed-point integer atomics for every accumulation (P2G, splats, the sun pass,
  virtual mass), so runs are bit-reproducible.
- The kit's solver layout: fused V-cycle steps, the single-workgroup coarse tail, block
  fusion of the middle levels, persistent workgroups over tile lists, and the adaptive
  iteration budget.
- The auto camera (`src/director.ts`) and automatic render resolution (`src/resolution.ts`).
- The roaming window (`src/roam.ts`): whole-cell shifts of the FLIP and narrow-band state,
  the incoming strip filled from the analytic sea below the band and from corrected copies
  of the edge's particles within it, and an ocean periodic in 256 m so its origin can wrap.

### Software

- **Mediabunny** (https://mediabunny.dev) for MP4 encoding in offline renders.
- **Dawn**, through the `webgpu` npm package, for WebGPU in Node (tests and benchmarks).
- **Vite**, **Vitest** and **TypeScript**.
